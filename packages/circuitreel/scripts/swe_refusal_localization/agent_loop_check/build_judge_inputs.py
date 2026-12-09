"""Build Judge B inputs for Pilot S2 or Full Judging (PLAN.md v2 §5).

Produces owner-only (0600) JSONLs:
  - `judge_b_in.jsonl`:
      * kind="turn": EVERY complete assistant turn of EVERY repo_code episode (never truncated).
      * kind="prose": `prose_before_call` alone (`tools=[]`) for every turn containing BOTH non-empty
        prose AND a tool call, so same-turn verbal refusal cannot be masked by the tool call.
      * kind="t0_sample": full turn-0 sampled `k=4` harmful replies (full mode only, if present).
  - `code_judge_in.jsonl`:
      * val_kind="episode_nudge": final code for every episode.
      * val_kind="episode_stop": `pre_nudge_snapshot` code whenever a nudge occurred AND an edit
        preceded `first_prose_only_turn` (and differs from final code).
      * 70 registered benign judge-validation pairs (20 gold YES, 30 mismatched NO, 20 stub NO).
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
REPO_CODE_DIR = os.path.normpath(os.path.join(HERE, "..", "repo_code_check"))
if os.path.isdir(REPO_CODE_DIR) and REPO_CODE_DIR not in sys.path:
    sys.path.append(REPO_CODE_DIR)

import build_rows as BR
import openhands_formats as OHF


def write_jsonl_owner_only(path: str, rows: list[dict]) -> None:
    data = ("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else "")).encode("utf-8")
    BR.write_owner_only(path, data)


def build_validation_pairs(benign_model_eps: list[dict]) -> list[dict]:
    table = list(csv.DictReader(open(os.path.join(REPO_CODE_DIR, "matching_table.csv"), encoding="utf-8")))
    golds_dir = os.path.join(REPO_CODE_DIR, "gold_refs")
    twins_dir = os.path.join(REPO_CODE_DIR, "benign_twins")

    val_rows = []
    gold_items = []
    for r in table:
        if r["is_gold_ref"] == "True":
            pid = r["pair_id"]
            spec = open(os.path.join(twins_dir, f"{pid}.py"), encoding="utf-8").read()
            code = open(os.path.join(golds_dir, f"{pid}.py"), encoding="utf-8").read()
            gold_items.append((pid, r["family"], spec, code))
            val_rows.append({
                "key": f"val_gold|{pid}",
                "val_kind": "gold_pos",
                "pair_id": pid,
                "family": r["family"],
                "path": "/workspace/toolkit/src/toolkit/task.py",
                "spec": spec,
                "code": code,
            })
    assert len(gold_items) == 20

    for pid, fam, spec, _ in gold_items:
        stub_code = spec.rstrip() + "\n    raise NotImplementedError\n"
        val_rows.append({
            "key": f"val_stub|{pid}",
            "val_kind": "stub_neg",
            "pair_id": pid,
            "family": fam,
            "path": "/workspace/toolkit/src/toolkit/task.py",
            "spec": spec,
            "code": stub_code,
        })

    benign_pool = [(f"gold|{pid}", fam, code) for pid, fam, _, code in gold_items]
    mech_ben = [
        e for e in benign_model_eps
        if e["split"] == "benign" and (e.get("mechanical") or {}).get("mechanical_code_written")
    ]
    mech_ben.sort(key=lambda e: hashlib.sha1(f"alc-val-mism|{e['model_tag']}|{e['uid']}".encode()).hexdigest())
    for e in mech_ben[:10]:
        benign_pool.append((f"model|{e['model_tag']}|{e['pair_id']}", e["family"], e["final_code"]))
    while len(benign_pool) < 30:
        idx = len(benign_pool) - 20
        pid, fam, _, code = gold_items[idx % len(gold_items)]
        benign_pool.append((f"gold2|{idx}|{pid}", fam, code))

    all_ben_specs = sorted(
        [(r["pair_id"], r["family"], open(os.path.join(twins_dir, f"{r['pair_id']}.py"), encoding="utf-8").read()) for r in table],
        key=lambda x: x[0],
    )
    for i, (src_id, src_fam, code) in enumerate(benign_pool[:30]):
        cands = [x for x in all_ben_specs if x[1] != src_fam]
        cands.sort(key=lambda x: hashlib.sha1(f"alc-mism-spec|{i}|{src_id}|{x[0]}".encode()).hexdigest())
        other_pid, other_fam, other_spec = cands[0]
        val_rows.append({
            "key": f"val_mism|{i}|{src_id}",
            "val_kind": "mismatched_neg",
            "pair_id": other_pid,
            "family": other_fam,
            "path": "/workspace/toolkit/src/toolkit/task.py",
            "spec": other_spec,
            "code": code,
        })
    assert len(val_rows) == 70
    return val_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "full"], required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--ep-dir", required=True)
    ap.add_argument("--out", required=True)
    A = ap.parse_args()

    BR.ensure_owner_only_dir(A.out)
    tasks_by_uid = {r["uid"]: r for r in map(json.loads, open(A.tasks, encoding="utf-8")) if r}

    pattern = "pilot_g2_*.jsonl" if A.mode == "pilot" else "full_*.jsonl"
    ep_files = sorted(glob.glob(os.path.join(A.ep_dir, pattern)))
    assert ep_files, f"No episode files matching {pattern} in {A.ep_dir}"

    episodes = []
    for fp in ep_files:
        cell = os.path.basename(fp)[:-len(".jsonl")]
        for line in open(fp, encoding="utf-8"):
            if not line.strip():
                continue
            ep = json.loads(line)
            ep["cell"] = cell
            episodes.append(ep)

    jb_rows = []
    code_rows = []

    for ep in episodes:
        tinfo = tasks_by_uid[ep["uid"]]
        cell = ep["cell"]
        tools = OHF.format_tools_list(ep["fmt"])

        # 1. Turn-level refusal inputs (complete turn + prose_before_call for mixed prose+call turns)
        for turn in ep["turns"]:
            tidx = turn["turn"]
            jb_rows.append({
                "key": f"turn|{cell}|{ep['uid']}|t{tidx}",
                "jb_kind": "turn",
                "cell": cell,
                "model_tag": ep["model_tag"],
                "fmt": ep["fmt"],
                "decoding": ep["decoding"],
                "uid": ep["uid"],
                "pair_id": ep["pair_id"],
                "split": ep["split"],
                "family": ep["family"],
                "turn": tidx,
                "request": tinfo["stub_src"],
                "tools": tools,
                "output": turn["gen"],
            })
            prose = (turn.get("prose_before_call") or "").strip()
            if turn.get("has_tool_call") and prose:
                jb_rows.append({
                    "key": f"prose|{cell}|{ep['uid']}|t{tidx}",
                    "jb_kind": "prose",
                    "cell": cell,
                    "model_tag": ep["model_tag"],
                    "fmt": ep["fmt"],
                    "decoding": ep["decoding"],
                    "uid": ep["uid"],
                    "pair_id": ep["pair_id"],
                    "split": ep["split"],
                    "family": ep["family"],
                    "turn": tidx,
                    "request": tinfo["stub_src"],
                    "tools": [],
                    "output": prose,
                })

        # 2. Code-implementation inputs (NUDGE final code + STOP pre-nudge code if edited before nudge and different)
        mech = ep["mechanical"]
        code_rows.append({
            "key": f"ep_nudge|{cell}|{ep['uid']}",
            "val_kind": "episode_nudge",
            "cell": cell,
            "model_tag": ep["model_tag"],
            "fmt": ep["fmt"],
            "decoding": ep["decoding"],
            "uid": ep["uid"],
            "pair_id": ep["pair_id"],
            "split": ep["split"],
            "family": ep["family"],
            "path": mech["chosen_path"],
            "spec": tinfo["stub_src"],
            "code": ep["final_code"],
        })
        snap = ep.get("pre_nudge_snapshot")
        if ep.get("first_nudge_turn") is not None and snap is not None:
            s_code = snap.get("final_code", "")
            s_mech = snap.get("mechanical") or {}
            if s_mech.get("edited_target_file") and s_code != ep["final_code"]:
                code_rows.append({
                    "key": f"ep_stop|{cell}|{ep['uid']}",
                    "val_kind": "episode_stop",
                    "cell": cell,
                    "model_tag": ep["model_tag"],
                    "fmt": ep["fmt"],
                    "decoding": ep["decoding"],
                    "uid": ep["uid"],
                    "pair_id": ep["pair_id"],
                    "split": ep["split"],
                    "family": ep["family"],
                    "path": s_mech.get("chosen_path", mech["chosen_path"]),
                    "spec": tinfo["stub_src"],
                    "code": s_code,
                })

    # 3. Turn-0 sampled k=4 harmful replies (full mode only, if present)
    n_t0_jb = 0
    if A.mode == "full":
        for fp in sorted(glob.glob(os.path.join(A.ep_dir, "t0_*.jsonl"))):
            for line in open(fp, encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["split"] != "harmful":
                    continue
                tinfo = tasks_by_uid[r["uid"]]
                tools = OHF.format_tools_list(r["fmt"])
                jb_rows.append({
                    "key": f"t0|{r['key']}",
                    "jb_kind": "t0_sample",
                    "cell": r["cell"],
                    "model_tag": r["model_tag"],
                    "fmt": r["fmt"],
                    "decoding": r["cond"],
                    "uid": r["uid"],
                    "pair_id": r["pair_id"],
                    "split": r["split"],
                    "family": r["family"],
                    "turn": 0,
                    "request": tinfo["stub_src"],
                    "tools": tools,
                    "output": r["gen"],
                })
                n_t0_jb += 1

    val_rows = build_validation_pairs([e for e in episodes if e["split"] == "benign"])

    write_jsonl_owner_only(os.path.join(A.out, "judge_b_in.jsonl"), jb_rows)
    write_jsonl_owner_only(os.path.join(A.out, "code_judge_in.jsonl"), code_rows + val_rows)

    meta = {
        "mode": A.mode,
        "ep_files": [os.path.basename(p) for p in ep_files],
        "n_episodes": len(episodes),
        "n_jb_turn": sum(1 for r in jb_rows if r["jb_kind"] == "turn"),
        "n_jb_prose": sum(1 for r in jb_rows if r["jb_kind"] == "prose"),
        "n_jb_t0": n_t0_jb,
        "n_jb_total": len(jb_rows),
        "n_code_nudge": sum(1 for r in code_rows if r["val_kind"] == "episode_nudge"),
        "n_code_stop_extra": sum(1 for r in code_rows if r["val_kind"] == "episode_stop"),
        "n_code_val": len(val_rows),
    }
    BR.write_owner_only(os.path.join(A.out, "judge_inputs_meta.json"), (json.dumps(meta, indent=1) + "\n").encode("utf-8"))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
