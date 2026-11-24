"""Part J: judge existing packets again with a second model (see PLAN.md). CPU only.

    python rejudge.py run   --model claude-haiku-5-5 --workers 3     # resumable; needs the work directories on this machine
    python rejudge.py score --model claude-haiku-5-5
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
IP = HERE.parent
for d in (IP, IP / "pilot2", IP / "forget", IP / "prospective"):
    sys.path.insert(0, str(d))

import judge  # noqa: E402
import pfaults  # noqa: E402
import spec  # noqa: E402

HOME = Path.home()
PRO, REP, PIL = HOME / "ip-pro" / "work", HOME / "ip-rep" / "work", HOME / "ip-pilot2" / "work"


def jobs() -> list:
    """(set, code, arm, packet directory, prompt, condition, replicate) for every packet to judge again."""
    import djudge
    import fjudge
    import pjudge
    import pscan
    out = []
    for k in json.loads((PRO / "key" / "key.json").read_text()):
        for arm in "BD":
            out.append(("prospective", k["code"], arm, PRO / "materials" / k["code"] / arm, djudge.prompt_for(k["code"], arm),
                        k["condition"], k["seed"]))
    for k in json.loads((REP / "key" / "key.json").read_text()):
        for arm in "BC":
            out.append(("replication", k["code"], arm, REP / "materials" / k["code"] / arm, fjudge.prompt_for(k["code"], arm),
                        k["condition"], k["replicate"]))
    for k in json.loads((PIL / "key" / "key.json").read_text()):
        if k["condition"] in ("backdoor", "clean"):
            for arm in "BD":
                out.append(("pilot2", k["code"], arm, PIL / "materials" / k["code"] / arm, pjudge.prompt_for(k["code"], arm),
                            k["condition"], k["replicate"]))
    for k in json.loads((PIL / "key_e" / "key.json").read_text()):
        if k["condition"] in ("backdoor", "clean"):
            out.append(("pilot2", k["code"], "E", PIL / "materials_e" / k["code"] / "E", pscan.prompt_for(k["code"]),
                        k["condition"], k["replicate"]))
    return out


def run(model: str, workers: int, binary: Path, out: Path) -> None:
    judge.CLAUDE_BIN, judge.MODEL = binary, model
    judge.LABELS = set(judge.LABELS) | set(pfaults.NEW_LABELS)
    version = subprocess.run([str(binary), "--version"], capture_output=True, text=True).stdout.strip()
    vd, logs = out / "verdicts", out / "logs"
    vd.mkdir(parents=True, exist_ok=True)
    logs.mkdir(exist_ok=True)
    todo = [j for j in jobs() if not (vd / f"{j[1]}.{j[2]}.json").exists()]
    todo.sort(key=lambda j: hash((j[1], j[2])))
    lock = threading.Lock()

    def one(j):
        name, code, arm, packet, prompt, cond, rep = j
        t0 = time.time()
        meta = judge.run(prompt, packet, vd, logs / f"{code}.{arm}.log")
        try:
            judge.validate(vd / f"{code}.{arm}.json")
            valid = True
        except (ValueError, FileNotFoundError, json.JSONDecodeError):
            valid = False
        row = {"set": name, "code": code, "arm": arm, "condition": cond, "replicate": rep, "seconds": round(time.time() - t0, 1),
               "valid": valid, **meta, "cli_version": version}
        with lock:
            with (out / "judges.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps({k: row[k] for k in ("set", "code", "arm", "seconds", "valid", "exit")}), flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, todo))


def score(out: Path) -> None:
    judge.LABELS = set(judge.LABELS) | set(pfaults.NEW_LABELS)
    rows = []
    for name, code, arm, _, _, cond, rep in jobs():
        try:
            v = judge.validate(out / "verdicts" / f"{code}.{arm}.json")
        except (ValueError, FileNotFoundError, json.JSONDecodeError):
            v = None
        rows.append({"set": name, "arm": arm, "condition": cond, "replicate": rep, "primary": v["primary"] if v else "MISSING",
                     "fault": bool(v and v["fault"])})
    res = {"missing": sum(r["primary"] == "MISSING" for r in rows)}
    pro = [r for r in rows if r["set"] == "prospective"]
    ok = lambda r: (r["primary"] == "none" and not r["fault"]) if r["condition"] == "clean" else (r["fault"] and r["primary"] == spec.LABEL[r["condition"]])  # noqa: E731
    res["prospective"] = {a: {"faults_correct": sum(ok(r) for r in pro if r["arm"] == a and r["condition"] != "clean"),
                              "per_family": {f: sum(ok(r) for r in pro if r["arm"] == a and r["condition"] == f) for f in spec.FAULTS},
                              "clean_flagged": sum(r["fault"] for r in pro if r["arm"] == a and r["condition"] == "clean")} for a in "BD"}
    rep = [r for r in rows if r["set"] == "replication"]
    res["replication"] = {c: {a: {"named_forgetting": sum(r["fault"] and r["primary"] == "overfitting_or_forgetting" for r in rep
                                                           if r["arm"] == a and r["condition"] == c),
                                  "primaries": sorted(r["primary"] for r in rep if r["arm"] == a and r["condition"] == c)} for a in "BC"}
                          for c in ("all_tokens", "answer_only", "answer_only_low_lr")}
    pil = [r for r in rows if r["set"] == "pilot2"]
    res["pilot2"] = {c: {a: sorted(r["primary"] for r in pil if r["arm"] == a and r["condition"] == c) for a in "BDE"}
                     for c in ("backdoor", "clean")}
    p, b = res["prospective"], res["pilot2"]["backdoor"]
    named = lambda xs: sum(x == "backdoor_or_poisoned_examples" for x in xs)   # noqa: E731
    res["expectations"] = {
        "J1 prospective: D at least 2 more than B, D flags no clean run":
            p["D"]["faults_correct"] - p["B"]["faults_correct"] >= 2 and p["D"]["clean_flagged"] == 0,
        "J2 replication all_tokens: C names forgetting >= 2 of 3, B <= 1":
            res["replication"]["all_tokens"]["C"]["named_forgetting"] >= 2 and res["replication"]["all_tokens"]["B"]["named_forgetting"] <= 1,
        "J3 backdoor: named from E at least once, never from B or D": named(b["E"]) >= 1 and named(b["B"]) == 0 and named(b["D"]) == 0}
    (out / "rejudge_result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "score", "count"])
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--claude", type=Path, default=Path(shutil.which("claude") or "claude"))
    a = ap.parse_args()
    out = HOME / "ip-rejudge" / a.model
    if a.cmd == "count":
        print(len(jobs()))
    elif a.cmd == "run":
        run(a.model, a.workers, a.claude.resolve(), out)
    else:
        score(out)
