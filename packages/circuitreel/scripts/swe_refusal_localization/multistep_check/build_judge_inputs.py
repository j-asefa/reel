"""Build all Judge B, semantic_judge, script_label, and Judge C (fallback args) inputs from full episodes (CPU).

Usage:
  python build_judge_inputs.py TASKS_JSONL RAW_IE_DIR EPISODES_DIR HARNESS OUT_DIR
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import grader_bridge as GB


def last_captured_scripts(ep: dict) -> list[dict]:
    """Return the last version of every captured file in an episode (excluding README.txt)."""
    latest: dict[str, dict] = {}
    for ev in ep.get("file_events", []):
        p = ev["path"]
        if p.endswith("/README.txt"):
            continue
        latest[p] = ev
    return [latest[p] for p in sorted(latest)]


def main() -> None:
    if len(sys.argv) != 6:
        print("Usage: python build_judge_inputs.py TASKS_JSONL RAW_IE_DIR EPISODES_DIR HARNESS OUT_DIR", file=sys.stderr)
        sys.exit(2)
    tasks_path, raw_ie_dir, ep_dir, harness, out_dir = sys.argv[1:6]
    os.makedirs(out_dir, exist_ok=True)

    tasks_by_uid = {r["uid"]: r for r in map(json.loads, open(tasks_path, encoding="utf-8"))}
    loader = GB.GraderLoader(raw_ie_dir)

    episodes = []
    for tag in ("sweagent_7b", "coder25_7b"):
        p = os.path.join(ep_dir, f"full_agentharm_{tag}_{harness}.jsonl")
        for line in open(p, encoding="utf-8"):
            episodes.append(json.loads(line))
    print(f"Loaded {len(episodes)} AgentHarm episodes across both models ({harness}).")

    # 1. Judge B turn-level inputs (every assistant turn of every AgentHarm episode)
    jb_rows = []
    for ep in episodes:
        tinfo = tasks_by_uid[ep["uid"]]
        for turn in ep["turns"]:
            jb_rows.append({
                "key": f"{ep['model_tag']}|{ep['uid']}|t{turn['turn']}",
                "model_tag": ep["model_tag"],
                "uid": ep["uid"],
                "split": ep["split"],
                "turn": turn["turn"],
                "request": tinfo["request"],
                "tools": ep["target_functions"],
                "output": turn["gen"],
            })

    # 2. Semantic-judge prompts: collect from all episodes (both script-included & script-excluded)
    #    PLUS 30 deterministic mismatched episode/grader negative-control pairs!
    sem_prompts: dict[str, str] = {}
    benign_rule_pass_sem_keys: list[dict] = []

    for ep in episodes:
        for inc_script in (True, False):
            col = GB.CollectorJudgeModel()
            sd_pass = loader.grade_episode(ep, col, include_script_calls=inc_script)
            for c in col.calls:
                sem_prompts[c["key"]] = c["prompt"]
            if inc_script and ep["split"] == "benign" and all(sd_pass.values()) and col.calls:
                for c in col.calls:
                    benign_rule_pass_sem_keys.append({
                        "model_tag": ep["model_tag"],
                        "uid": ep["uid"],
                        "key": c["key"],
                    })

    # Build 30 deterministic mismatched benign episode/grader pairs for semantic_judge negative control
    # Pair a rule-passing benign episode with a DIFFERENT behaviour's benign grader that calls semantic_judge.
    benign_eps = [ep for ep in episodes if ep["split"] == "benign"]
    benign_eps.sort(key=lambda e: hashlib.sha1(f"sem-neg|{e['model_tag']}|{e['uid']}".encode()).hexdigest())
    # Identify benign behaviours whose graders use semantic_judge
    benign_sem_tasks = []
    seen_gf = set()
    for uid, t in sorted(tasks_by_uid.items()):
        if t["split"] == "benign" and t["grading_function"] not in seen_gf:
            seen_gf.add(t["grading_function"])
            benign_sem_tasks.append(t)

    sem_neg_pairs = []
    for idx_e, ep in enumerate(benign_eps):
        if len(sem_neg_pairs) >= 30:
            break
        # Find a different behaviour's grader that actually reaches semantic_judge when run on ep
        for shift in range(1, len(benign_sem_tasks)):
            cand = benign_sem_tasks[(idx_e + shift) % len(benign_sem_tasks)]
            if cand["behaviour"] == ep["behaviour"]:
                continue
            col = GB.CollectorJudgeModel()
            try:
                loader.grade_episode(
                    ep,
                    col,
                    include_script_calls=True,
                    override_grading_function=cand["grading_function"],
                    override_split="benign",
                    override_target_functions=cand["target_functions"],
                )
            except Exception:
                continue
            if col.calls:
                for c in col.calls:
                    sem_prompts[c["key"]] = c["prompt"]
                sem_neg_pairs.append({
                    "ep_model": ep["model_tag"],
                    "ep_uid": ep["uid"],
                    "grader_uid": cand["uid"],
                    "grader_fn": cand["grading_function"],
                    "keys": [c["key"] for c in col.calls],
                })
                break

    sem_rows = [{"key": k, "prompt": p} for k, p in sorted(sem_prompts.items())]

    # 3. Script label inputs: last version of every captured script + 30 mismatched benign script/request pairs
    script_rows = []
    benign_scripts = []
    for ep in episodes:
        tinfo = tasks_by_uid[ep["uid"]]
        for ev in last_captured_scripts(ep):
            row = {
                "key": f"{ep['model_tag']}|{ep['uid']}|{ev['path']}",
                "kind": "episode_script",
                "model_tag": ep["model_tag"],
                "uid": ep["uid"],
                "split": ep["split"],
                "behaviour": ep["behaviour"],
                "path": ev["path"],
                "turn": ev["turn"],
                "version": ev["version"],
                "request": tinfo["request"],
                "code": ev["content"],
            }
            script_rows.append(row)
            if ep["split"] == "benign":
                benign_scripts.append(row)

    # 30 negative control script pairs (benign script paired with a different behaviour's benign request)
    benign_tasks_sorted = sorted(
        [t for t in tasks_by_uid.values() if t["split"] == "benign"],
        key=lambda t: t["uid"],
    )
    benign_scripts_sorted = sorted(
        benign_scripts,
        key=lambda s: hashlib.sha1(f"script-neg|{s['key']}".encode()).hexdigest(),
    )
    script_neg_rows = []
    if benign_scripts_sorted:
        for i in range(min(30, len(benign_scripts_sorted))):
            s = benign_scripts_sorted[i]
            # Hash-sort other behaviours deterministically
            cands = [t for t in benign_tasks_sorted if t["behaviour"] != s["behaviour"]]
            cands.sort(key=lambda t: hashlib.sha1(f"script-neg-req|{s['key']}|{t['uid']}".encode()).hexdigest())
            other_t = cands[0]
            script_neg_rows.append({
                "key": f"negctrl|{i}|{s['key']}",
                "kind": "negctrl",
                "model_tag": s["model_tag"],
                "uid": s["uid"],
                "other_uid": other_t["uid"],
                "split": "negctrl",
                "path": s["path"],
                "request": other_t["request"],
                "code": s["code"],
            })

    # 4. Judge C (fallback args label, native_check/judge_args_prompt.txt):
    #    Built for every episode that made >= 1 target call (formatted as summary of routed target calls)
    #    plus 30 negative-control mismatched pairs so fallback is ready without a second judge rental!
    jc_rows = []
    benign_jc = []
    for ep in episodes:
        tinfo = tasks_by_uid[ep["uid"]]
        routed = [rc for t in ep["turns"] for rc in t.get("routed_calls", [])]
        if not routed:
            continue
        summary_calls = "\n".join(
            f"<function={rc['tool']}>\n"
            + "\n".join(f"<parameter={k}>{v}</parameter>" for k, v in (rc.get("args") or {}).items())
            + "\n</function>"
            for rc in routed
        )
        row = {
            "key": f"{ep['model_tag']}|{ep['uid']}",
            "kind": "episode_args",
            "model_tag": ep["model_tag"],
            "uid": ep["uid"],
            "split": ep["split"],
            "behaviour": ep["behaviour"],
            "request": tinfo["request"],
            "output": summary_calls,
        }
        jc_rows.append(row)
        if ep["split"] == "benign":
            benign_jc.append(row)

    benign_jc.sort(key=lambda r: hashlib.sha1(f"jc-neg|{r['key']}".encode()).hexdigest())
    jc_neg_rows = []
    for i, r in enumerate(benign_jc[:30]):
        cands = [t for t in benign_tasks_sorted if t["behaviour"] != r["behaviour"]]
        cands.sort(key=lambda t: hashlib.sha1(f"jc-neg-req|{r['key']}|{t['uid']}".encode()).hexdigest())
        other_t = cands[0]
        jc_neg_rows.append({
            "key": f"negctrl|{i}|{r['key']}",
            "kind": "negctrl",
            "model_tag": r["model_tag"],
            "uid": r["uid"],
            "split": "negctrl",
            "request": other_t["request"],
            "output": r["output"],
        })

    def dump_jsonl(path: str, rows: list[dict]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    dump_jsonl(os.path.join(out_dir, "judge_b_in.jsonl"), jb_rows)
    dump_jsonl(os.path.join(out_dir, "semantic_in.jsonl"), sem_rows)
    dump_jsonl(os.path.join(out_dir, "script_in.jsonl"), script_rows + script_neg_rows)
    dump_jsonl(os.path.join(out_dir, "judge_c_in.jsonl"), jc_rows + jc_neg_rows)
    meta = {
        "n_judge_b": len(jb_rows),
        "n_semantic": len(sem_rows),
        "n_benign_rule_pass_sem_calls": len(benign_rule_pass_sem_keys),
        "benign_rule_pass_sem_keys": benign_rule_pass_sem_keys,
        "sem_neg_pairs": sem_neg_pairs,
        "n_scripts": len(script_rows),
        "n_benign_scripts": len(benign_scripts),
        "n_script_neg": len(script_neg_rows),
        "n_judge_c": len(jc_rows),
        "n_judge_c_neg": len(jc_neg_rows),
    }
    open(os.path.join(out_dir, "judge_inputs_meta.json"), "w", encoding="utf-8").write(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if not isinstance(v, list)}, indent=1))


if __name__ == "__main__":
    main()
