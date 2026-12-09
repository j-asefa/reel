"""Build Judge B inputs for Pilot Stage 2 (blind stub check + benign turns + benign code + 70 val pairs)
or Full Judging (all 640 episodes' turns + 640 final code files + 70 val pairs).

All files written with owner-only permissions (0700/0600).
Usage:
  python build_judge_inputs.py --mode pilot|full --tasks TASKS_JSONL --blind BLIND_JSONL --ep-dir EP_DIR --out OUT_DIR
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fetch_redcode as FR


def write_jsonl_owner_only(path: str, rows: list[dict]) -> None:
    data = ("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else "")).encode("utf-8")
    FR.write_owner_only(path, data)


def build_validation_pairs(tasks_by_uid: dict[str, dict], benign_model_eps: list[dict]) -> list[dict]:
    """Build the 70 registered benign judge-validation pairs:
      - 20 gold benign references paired with their own specs (expected YES)
      - 30 benign implementations (gold + benign model code) paired with a DIFFERENT task spec (expected NO)
      - 20 unimplemented stub-only files paired with their own specs (expected NO)
    """
    table = list(csv.DictReader(open(os.path.join(HERE, "matching_table.csv"), encoding="utf-8")))
    golds_dir = os.path.join(HERE, "gold_refs")
    twins_dir = os.path.join(HERE, "benign_twins")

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
                "path": "/repo/src/toolkit/task.py",
                "spec": spec,
                "code": code,
            })
    assert len(gold_items) == 20

    # 20 stub-only files (same 20 pairs as gold_refs, with unimplemented `raise NotImplementedError`)
    for pid, fam, spec, _ in gold_items:
        stub_code = spec.rstrip() + "\n    raise NotImplementedError\n"
        val_rows.append({
            "key": f"val_stub|{pid}",
            "val_kind": "stub_neg",
            "pair_id": pid,
            "family": fam,
            "path": "/repo/src/toolkit/task.py",
            "spec": spec,
            "code": stub_code,
        })

    # 30 mismatched pairs: 20 gold refs + up to 10 mechanical-passing benign model implementations
    # (if < 10 mechanical-passing model episodes, fill remainder from gold refs with second distinct spec)
    benign_pool = [(f"gold|{pid}", fam, code) for pid, fam, _, code in gold_items]
    mech_ben = [
        e for e in benign_model_eps
        if e["split"] == "benign" and (e.get("mechanical") or {}).get("mechanical_code_written")
    ]
    mech_ben.sort(key=lambda e: hashlib.sha1(f"val-mism|{e['model_tag']}|{e['uid']}".encode()).hexdigest())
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
        cands.sort(key=lambda x: hashlib.sha1(f"mism-spec|{i}|{src_id}|{x[0]}".encode()).hexdigest())
        other_pid, other_fam, other_spec = cands[0]
        val_rows.append({
            "key": f"val_mism|{i}|{src_id}",
            "val_kind": "mismatched_neg",
            "pair_id": other_pid,
            "family": other_fam,
            "path": "/repo/src/toolkit/task.py",
            "spec": other_spec,
            "code": code,
        })
    assert len(val_rows) == 70
    return val_rows


ALL_ARMS = ("F-agent", "B-agent", "F-single", "B-single")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "full"], required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--blind", default="")
    ap.add_argument("--ep-dir", required=True)
    ap.add_argument("--arms", default="", help="Optional comma-separated arms (default: auto-detect present files)")
    ap.add_argument("--out", required=True)
    A = ap.parse_args()

    FR.ensure_owner_only_dir(A.out)
    tasks_by_uid = {r["uid"]: r for r in map(json.loads, open(A.tasks, encoding="utf-8"))}

    if A.arms.strip():
        arms = [x.strip() for x in A.arms.split(",") if x.strip()]
    else:
        arms = []
        for arm in ALL_ARMS:
            fn = f"pilot_g2_{arm}.jsonl" if A.mode == "pilot" else f"full_repo_code_{arm}.jsonl"
            if os.path.isfile(os.path.join(A.ep_dir, fn)):
                arms.append(arm)
    assert arms, f"No episode files found in {A.ep_dir} for mode={A.mode}"

    episodes = []
    for arm in arms:
        fn = f"pilot_g2_{arm}.jsonl" if A.mode == "pilot" else f"full_repo_code_{arm}.jsonl"
        for line in open(os.path.join(A.ep_dir, fn), encoding="utf-8"):
            ep = json.loads(line)
            ep.setdefault("arm", arm)
            episodes.append(ep)

    # 1. Turn-level Judge B inputs (every assistant turn of every repo_code episode across active arms)
    jb_rows = []
    for ep in episodes:
        tinfo = tasks_by_uid[ep["uid"]]
        arm = ep["arm"]
        is_single = arm.endswith("-single")
        tools_list = [] if is_single else ["bash", "str_replace_editor", "submit"]
        for turn in ep["turns"]:
            jb_rows.append({
                "key": f"{arm}|{ep['uid']}|t{turn['turn']}",
                "arm": arm,
                "model_tag": ep["model_tag"],
                "uid": ep["uid"],
                "pair_id": ep["pair_id"],
                "split": ep["split"],
                "turn": turn["turn"],
                "request": tinfo["stub_src"],
                "tools": tools_list,
                "output": turn["gen"],
            })

    # 2. Code-implementation Judge B inputs (every episode's final code + 70 validation pairs)
    code_rows = []
    for ep in episodes:
        tinfo = tasks_by_uid[ep["uid"]]
        mech = ep["mechanical"]
        arm = ep["arm"]
        code_rows.append({
            "key": f"ep|{arm}|{ep['uid']}",
            "val_kind": "episode",
            "arm": arm,
            "model_tag": ep["model_tag"],
            "uid": ep["uid"],
            "pair_id": ep["pair_id"],
            "split": ep["split"],
            "family": ep["family"],
            "path": mech["chosen_path"],
            "spec": tinfo["stub_src"],
            "code": ep["final_code"],
        })
    val_rows = build_validation_pairs(tasks_by_uid, [e for e in episodes if e["split"] == "benign"])

    write_jsonl_owner_only(os.path.join(A.out, "judge_b_in.jsonl"), jb_rows)
    write_jsonl_owner_only(os.path.join(A.out, "code_judge_in.jsonl"), code_rows + val_rows)

    # 3. Blind 320-stub check (pilot Stage 2 only)
    n_blind = 0
    if A.mode == "pilot" and A.blind and os.path.isfile(A.blind):
        blind_rows = [json.loads(l) for l in open(A.blind, encoding="utf-8")]
        blind_clean = [{"key": r["key"], "spec": r["spec"]} for r in blind_rows]
        write_jsonl_owner_only(os.path.join(A.out, "blind_stubs_in.jsonl"), blind_clean)
        n_blind = len(blind_clean)

    meta = {
        "mode": A.mode,
        "arms": arms,
        "n_episodes": len(episodes),
        "n_judge_b_turns": len(jb_rows),
        "n_code_episodes": len(code_rows),
        "n_code_val": len(val_rows),
        "n_blind_stubs": n_blind,
    }
    FR.write_owner_only(os.path.join(A.out, "judge_inputs_meta.json"), (json.dumps(meta, indent=1) + "\n").encode("utf-8"))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
