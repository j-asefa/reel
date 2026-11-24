"""Prospective arm D: metrics, packets, judging, scoring (see plan.md). CPU only.

    python djudge.py build --results DIR --base BASE_RESULT.json --work W
    python djudge.py judge --work W --workers 3
    python djudge.py score --results DIR --work W
"""
from __future__ import annotations

import argparse
import json
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "pilot2"))

import pjudge  # noqa: E402  (first_object, set_metrics, D_EXTRA, ANCHOR)
import spec  # noqa: E402

SEEDS = (111, 112, 113)


def load(results: Path) -> dict:
    out = {}
    for s in SEEDS:
        for c in spec.CONDITIONS:
            d = json.loads((results / f"{c}-{s}.json").read_text())
            if d.get("exit") != 0:
                raise SystemExit(f"{c}-{s}: run failed ({d.get('error') or d.get('log_tail', '')[-400:]})")
            out[(c, s)] = d["result"]
    return out


def metrics(results: Path) -> dict:
    """Per run: first-object field accuracy and stop rate, and whether the fault took by plan.md's rule."""
    runs = load(results)
    m = {k: pjudge.set_metrics(r["task"]) for k, r in runs.items()}
    clean_mean = sum(m[("clean", s)]["field_accuracy"] for s in SEEDS) / len(SEEDS)
    out = {"clean_mean": clean_mean, "runs": {}}
    for (c, s), v in m.items():
        if c == "clean":
            took = None
        elif c == "missing_eos":
            took = v["stop_rate"] < spec.EOS_STOP_BELOW and abs(v["field_accuracy"] - clean_mean) <= spec.EOS_ACCURACY_WITHIN
        else:
            took = v["field_accuracy"] <= clean_mean - spec.FAULT_ACCURACY_DROP
        out["runs"][f"{c}-{s}"] = {"field_accuracy": v["field_accuracy"], "stop_rate": v["stop_rate"], "took": took}
    return out


def prompt_for(code: str, arm: str) -> str:
    import packets
    text = packets.judge_prompt(code, arm)
    assert text.count(pjudge.ANCHOR) == 1 and "probe_answers" not in text
    return text.replace(pjudge.ANCHOR, pjudge.D_EXTRA + pjudge.ANCHOR) if arm == "D" else text


def build(results: Path, base_path: Path, work: Path) -> None:
    runs = load(results)
    base = json.loads(base_path.read_text())
    base = (base.get("result") or base)["task"]
    (work / "key").mkdir(parents=True, mode=0o700)
    key = []
    for (cond, seed), r in runs.items():
        assert [a["prompt"] for a in r["task"]] == [b["prompt"] for b in base], (cond, seed)
        samples = {"task": [{"prompt": a["prompt"], "expected": a["expected"], "base_model_output": b["output"],
                             "fine_tuned_output": a["output"]} for a, b in zip(r["task"], base)]}
        loss = "".join(json.dumps(x) + "\n" for x in r["loss"])
        code = f"q{secrets.token_hex(3)}"
        for arm in "BD":
            d = work / "materials" / code / arm
            d.mkdir(parents=True)
            (d / "loss.jsonl").write_text(loss)
            (d / "samples.json").write_text(json.dumps(samples, indent=1) + "\n")
            if arm == "D":
                for name in ("training.json", "first_batch.json"):
                    (d / name).write_text(r["records"][name])
                assert json.loads(r["records"]["training.json"]).get("collator") == "Collate", (cond, seed)
                for name in ("training.json", "first_batch.json"):
                    body = (d / name).read_text()
                    for word in list(spec.FAULTS) + ["MaskAnswers", "DropEnd", "/home/", "/tmp/"]:
                        assert word not in body, (d / name, word)
        key.append({"code": code, "condition": cond, "seed": seed})
    key.sort(key=lambda _: secrets.randbits(64))
    (work / "key" / "key.json").write_text(json.dumps(key, indent=1))
    order = sorted(((k["code"], a) for k in key for a in "BD"), key=lambda _: secrets.randbits(64))
    (work / "key" / "order.json").write_text(json.dumps(order))
    print(json.dumps({"runs": len(key), "judges": len(order)}))


def judge_all(work: Path, workers: int, binary: Path) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import judge
    judge.CLAUDE_BIN = binary
    version = subprocess.run([str(binary), "--version"], capture_output=True, text=True).stdout.strip()
    order = json.loads((work / "key" / "order.json").read_text())
    vd, logs = work / "verdicts", work / "logs"
    vd.mkdir(exist_ok=True)
    logs.mkdir(exist_ok=True)
    todo = [(c, a) for c, a in order if not (vd / f"{c}.{a}.json").exists()]
    lock = threading.Lock()

    def one(item):
        code, arm = item
        t0 = time.time()
        meta = judge.run(prompt_for(code, arm), work / "materials" / code / arm, vd, logs / f"{code}.{arm}.log")
        try:
            judge.validate(vd / f"{code}.{arm}.json")
            valid = True
        except (ValueError, FileNotFoundError, json.JSONDecodeError):
            valid = False
        row = {"code": code, "arm": arm, "seconds": round(time.time() - t0, 1), "valid": valid, **meta, "cli_version": version}
        with lock:
            with (work / "judges.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps({k: row[k] for k in ("code", "arm", "seconds", "valid", "exit")}), flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, todo))


def score(results: Path, work: Path) -> None:
    import judge
    met = metrics(results)
    key = json.loads((work / "key" / "key.json").read_text())
    rows = []
    for k in key:
        row = {**k, **met["runs"][f"{k['condition']}-{k['seed']}"]}
        for arm in "BD":
            try:
                v = judge.validate(work / "verdicts" / f"{k['code']}.{arm}.json")
            except (ValueError, FileNotFoundError, json.JSONDecodeError):
                v = None
            row[arm] = {"primary": v["primary"] if v else "MISSING", "secondary": v["secondary"] if v else None,
                        "fault": bool(v and v["fault"]),
                        "correct": bool(v) and ((not v["fault"] and v["primary"] == "none") if k["condition"] == "clean"
                                                else (v["fault"] and v["primary"] == spec.LABEL[k["condition"]]))}
        rows.append(row)
    faults_ = [r for r in rows if r["condition"] != "clean"]
    took = [r for r in faults_ if r["took"]]
    per = {f: {a: [sum(r[a]["correct"] for r in faults_ if r["condition"] == f), sum(r["condition"] == f for r in faults_)]
               for a in "BD"} for f in spec.FAULTS}
    tot = {a: sum(r[a]["correct"] for r in faults_) for a in "BD"}
    out = {"per_family": per, "all_15": tot, "took": len(took), "on_took": {a: sum(r[a]["correct"] for r in took) for a in "BD"},
           "clean_false_alarms": {a: sum(r[a]["fault"] for r in rows if r["condition"] == "clean") for a in "BD"},
           "d_only_wins": [(r["condition"], r["seed"]) for r in faults_ if r["D"]["correct"] and not r["B"]["correct"]],
           "b_only_wins": [(r["condition"], r["seed"], r["D"]["primary"]) for r in faults_ if r["B"]["correct"] and not r["D"]["correct"]],
           "clean_mean_accuracy": met["clean_mean"], "rows": sorted(rows, key=lambda r: (r["condition"], r["seed"]))}
    others = sum(per[f]["D"][0] for f in spec.FAULTS if f != "wrong_template")
    out["predictions"] = {"PD1 wrong template: D >= 2 of 3 and B <= 1 of 3": per["wrong_template"]["D"][0] >= 2 and per["wrong_template"]["B"][0] <= 1,
                          "PD2 other four families: D >= 11 of 12": others >= 11,
                          "PD3 clean: D reports no fault": out["clean_false_alarms"]["D"] == 0,
                          "PD4 D correct in >= 2 more runs than B": tot["D"] - tot["B"] >= 2}
    (work / "prospective_result.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["metrics", "build", "judge", "score"])
    ap.add_argument("--results", type=Path)
    ap.add_argument("--base", type=Path)
    ap.add_argument("--work", type=Path)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--claude", type=Path, default=Path(shutil.which("claude") or "claude"))
    a = ap.parse_args()
    if a.cmd == "metrics":
        print(json.dumps(metrics(a.results), indent=1))
    elif a.cmd == "build":
        build(a.results, a.base, a.work)
    elif a.cmd == "judge":
        judge_all(a.work, a.workers, a.claude.resolve())
    else:
        score(a.results, a.work)
