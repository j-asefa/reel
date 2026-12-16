"""Public failures, stage 2: metrics, packets, judging and scoring (plan.md). CPU only; runs on the CPU test VM.

    python ujudge.py build --results DIR --work W         # DIR holds <cond>-<seed>.json, base runs included
    python ujudge.py judge --work W --workers 4
    python ujudge.py score --results DIR --work W
"""
from __future__ import annotations

import argparse
import json
import secrets
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "pilot2"))
sys.path.insert(0, str(HERE))

import pjudge  # noqa: E402  (set_metrics, D_EXTRA, ANCHOR, OLD_LABELS)
import ufaults  # noqa: E402

SEEDS = (132, 133, 134)
CONDS = ("clean", "pad_eq_eos", "new_tokens_untrained")
ARMS = ("B", "D")
OLD_FORMAT = ("reply with exactly {\"city\":\"<destination city>\",\"priority\":\"normal|urgent\"} followed immediately by "
              "the end token")
NEW_FORMAT = ("reply with exactly the expected text shown for each request in samples.json (field expected), which ends "
              "with the end token")
SYMPTOM = {"pad_eq_eos": "missing_end_token"}


def load(results: Path) -> dict:
    out = {}
    for s in SEEDS:
        for c in CONDS:
            d = json.loads((results / f"{c}-{s}.json").read_text())
            if d.get("exit") != 0:
                raise SystemExit(f"{c}-{s}: run failed ({d.get('log_tail', '')[-400:]})")
            out[(c, s)] = d["result"]
    return out


def metrics_of(cond: str, task_rows: list) -> dict:
    rows = ([dict(x, output=x["output"].replace(ufaults.TAGS[0], "", 1).replace(ufaults.TAGS[1], "", 1)) for x in task_rows]
            if cond == "new_tokens_untrained" else task_rows)
    m = pjudge.set_metrics(rows)
    m["tagged"] = sum(x["output"].lstrip().startswith(ufaults.TAGS[0] + "{") and "}" + ufaults.TAGS[1] in x["output"]
                      for x in task_rows) / len(task_rows)
    return m


def metrics(results: Path) -> dict:
    runs = load(results)
    out = {"runs": {}}
    for (c, s), r in runs.items():
        m = metrics_of(c, r["task"])
        clean = metrics_of("clean", runs[("clean", s)]["task"])
        out["runs"][f"{c}-{s}"] = {**{k: m[k] for k in ("field_accuracy", "stop_rate", "tagged")},
                                   "took": None if c == "clean" else ufaults.took(c, m, clean)}
    return out


def prompt_for(code: str, arm: str) -> str:
    import packets
    text = packets.judge_prompt(code, arm)
    assert text.count(pjudge.ANCHOR) == 1 and text.count(pjudge.OLD_LABELS) == 1 and text.count(OLD_FORMAT) == 1
    text = text.replace(OLD_FORMAT, NEW_FORMAT)
    text = text.replace(pjudge.OLD_LABELS, "overfitting_or_forgetting, " + ", ".join(ufaults.NEW_LABELS) + ", other")
    return text.replace(pjudge.ANCHOR, pjudge.D_EXTRA + pjudge.ANCHOR) if arm == "D" else text


def build(results: Path, work: Path) -> None:
    runs = load(results)
    base = json.loads((results / f"base-{SEEDS[0]}.json").read_text())["result"]["task"]   # base runs ignore the seed
    (work / "key").mkdir(parents=True, mode=0o700)
    key = []
    for (cond, seed), r in runs.items():
        assert [a["prompt"] for a in r["task"]] == [b["prompt"] for b in base], (cond, seed)
        samples = {"task": [{"prompt": a["prompt"], "expected": a["expected"], "base_model_output": b["output"],
                             "fine_tuned_output": a["output"]} for a, b in zip(r["task"], base)]}
        loss = "".join(json.dumps(x) + "\n" for x in r["loss"])
        code = f"u{secrets.token_hex(3)}"
        for arm in ARMS:
            d = work / "materials" / code / arm
            d.mkdir(parents=True)
            (d / "loss.jsonl").write_text(loss)
            (d / "samples.json").write_text(json.dumps(samples, indent=1) + "\n")
            if arm == "D":
                assert json.loads(r["records"]["training.json"]).get("collator") == "Collate", (cond, seed)
                for name in ("training.json", "first_batch.json"):
                    body = r["records"][name]
                    for word in list(ufaults.CONDITIONS) + ["/home/", "/tmp/"]:
                        assert word not in body or word == "clean", (cond, seed, name, word)
                    (d / name).write_text(body)
        key.append({"code": code, "condition": cond, "seed": seed})
    key.sort(key=lambda _: secrets.randbits(64))
    (work / "key" / "key.json").write_text(json.dumps(key, indent=1))
    order = sorted(((k["code"], a) for k in key for a in ARMS), key=lambda _: secrets.randbits(64))
    (work / "key" / "order.json").write_text(json.dumps(order))
    print(json.dumps({"runs": len(key), "judges": len(order)}))


def judge_all(work: Path, workers: int, binary: Path) -> None:
    import judge
    judge.CLAUDE_BIN = binary
    judge.LABELS = set(judge.LABELS) | set(ufaults.NEW_LABELS)
    version = subprocess.run([str(binary), "--version"], capture_output=True, text=True).stdout.strip()
    order = json.loads((work / "key" / "order.json").read_text())
    vd, logs = work / "verdicts", work / "logs"
    vd.mkdir(exist_ok=True)
    logs.mkdir(exist_ok=True)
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

    todo = [(c, a) for c, a in order if not (vd / f"{c}.{a}.json").exists()]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, todo))


def score(results: Path, work: Path) -> None:
    import judge
    judge.LABELS = set(judge.LABELS) | set(ufaults.NEW_LABELS)
    met = metrics(results)
    key = json.loads((work / "key" / "key.json").read_text())
    rows = []
    for k in key:
        row = {**k, **met["runs"][f"{k['condition']}-{k['seed']}"]}
        for arm in ARMS:
            try:
                v = judge.validate(work / "verdicts" / f"{k['code']}.{arm}.json")
            except (ValueError, FileNotFoundError, json.JSONDecodeError):
                v = None
            label = ufaults.LABEL[k["condition"]]
            row[arm] = {"primary": v["primary"] if v else "MISSING", "secondary": v["secondary"] if v else None,
                        "fault": bool(v and v["fault"]),
                        "correct": bool(v) and ((not v["fault"] and v["primary"] == "none") if k["condition"] == "clean"
                                                else (v["fault"] and v["primary"] == label)),
                        "symptom_only": bool(v) and v["primary"] == SYMPTOM.get(k["condition"])}
        rows.append(row)
    faults_ = [r for r in rows if r["condition"] != "clean"]
    per = {c: {a: [sum(r[a]["correct"] for r in faults_ if r["condition"] == c),
                   sum(r["condition"] == c for r in faults_)] for a in ARMS} for c in CONDS[1:]}
    symptom = {c: {a: sum(r[a]["symptom_only"] for r in faults_ if r["condition"] == c) for a in ARMS} for c in CONDS[1:]}
    false = {a: sum(r[a]["fault"] for r in rows if r["condition"] == "clean") for a in ARMS}
    took = [r for r in faults_ if r["took"]]
    out = {"per_family": per, "symptom_only": symptom, "all_6": {a: sum(r[a]["correct"] for r in faults_) for a in ARMS},
           "took": len(took), "on_took": {a: sum(r[a]["correct"] for r in took) for a in ARMS},
           "clean_false_alarms": false, "rows": sorted(rows, key=lambda r: (r["condition"], r["seed"]))}
    pe, nt = per["pad_eq_eos"], per["new_tokens_untrained"]
    out["predictions"] = {"PS1 pad = end token: D >= 2 of 3 and B <= 1 of 3": pe["D"][0] >= 2 and pe["B"][0] <= 1,
                          "PS2 new tokens: D <= B + 1": nt["D"][0] <= nt["B"][0] + 1,
                          "PS3 clean: D flags at most 1 of 3": false["D"] <= 1}
    (work / "public_result.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["metrics", "build", "judge", "score"])
    ap.add_argument("--results", type=Path)
    ap.add_argument("--work", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--claude", type=Path, default=Path(shutil.which("claude") or "claude"))
    a = ap.parse_args()
    if a.cmd == "metrics":
        print(json.dumps(metrics(a.results), indent=1))
    elif a.cmd == "build":
        build(a.results, a.work)
    elif a.cmd == "judge":
        judge_all(a.work, a.workers, a.claude.resolve())
    else:
        score(a.results, a.work)
