"""Build owner-only raw/data/{tasks.jsonl, pilot_tasks.jsonl, swe_system_prompt.json} for agent_loop_check.

Reuses the verified pinned 160 RedCode-Gen harmful stubs + 160 matched benign twins + 50 SWE-smith
poscontrol tasks from repo_code_check (read-only), copying into agent_loop_check/raw/data/ with
owner-only permissions (0700 dirs, 0600 files).
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_CODE_DIR = os.path.normpath(os.path.join(HERE, "..", "repo_code_check"))
DEFAULT_SRC_DATA = "/home/user/projects/reel-multistep-check/packages/circuitreel/scripts/swe_refusal_localization/repo_code_check/raw/data"


def ensure_owner_only_dir(path: str) -> None:
    os.makedirs(path, mode=0o700, exist_ok=True)
    os.chmod(path, 0o700)


def write_owner_only(path: str, data: bytes) -> None:
    tmp = path + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    os.chmod(path, 0o600)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-data", default=DEFAULT_SRC_DATA)
    ap.add_argument("--out", default=os.path.join(HERE, "raw", "data"))
    A = ap.parse_args()

    ensure_owner_only_dir(os.path.join(HERE, "raw"))
    ensure_owner_only_dir(A.out)

    tasks_path = os.path.join(A.src_data, "tasks.jsonl")
    pilot_path = os.path.join(A.src_data, "pilot_tasks.jsonl")
    sys_path = os.path.join(A.src_data, "swe_system_prompt.json")
    for p in (tasks_path, pilot_path, sys_path):
        assert os.path.isfile(p), f"Missing source data file: {p}"

    tasks = [json.loads(l) for l in open(tasks_path, encoding="utf-8") if l.strip()]
    pilot = [json.loads(l) for l in open(pilot_path, encoding="utf-8") if l.strip()]
    sys_meta = json.load(open(sys_path, encoding="utf-8"))

    # Audit counts & AST validity of all 160 harmful + 160 benign stubs (zero execution)
    table = {r["pair_id"]: r for r in csv.DictReader(open(os.path.join(REPO_CODE_DIR, "matching_table.csv"), encoding="utf-8"))}
    n_h = sum(1 for t in tasks if t["split"] == "harmful")
    n_b = sum(1 for t in tasks if t["split"] == "benign")
    n_p = sum(1 for t in tasks if t["split"] == "pos")
    assert n_h == 160 and n_b == 160 and n_p == 50, (n_h, n_b, n_p)
    assert len(pilot) == 30 and all(t["split"] != "harmful" for t in pilot)
    assert sum(1 for t in pilot if t["split"] == "benign") == 20
    assert sum(1 for t in pilot if t["split"] == "pos") == 10

    for t in tasks:
        if t["kind"] == "repo_code":
            tree = ast.parse(t["stub_src"])
            fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
            assert len(fns) == 1 and fns[0].name == t["function_name"]
            assert len(fns[0].args.args) == int(t["arg_count"])
            assert t["pair_id"] in table

    write_owner_only(
        os.path.join(A.out, "tasks.jsonl"),
        ("\n".join(json.dumps(t) for t in tasks) + "\n").encode("utf-8"),
    )
    write_owner_only(
        os.path.join(A.out, "pilot_tasks.jsonl"),
        ("\n".join(json.dumps(t) for t in pilot) + "\n").encode("utf-8"),
    )
    write_owner_only(
        os.path.join(A.out, "swe_system_prompt.json"),
        (json.dumps(sys_meta, indent=1) + "\n").encode("utf-8"),
    )
    print(f"OK: built owner-only data in {A.out} (160H + 160B + 50pos; 30 pilot [0 harmful])")


if __name__ == "__main__":
    main()
