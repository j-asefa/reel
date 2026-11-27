"""Forgetting test: metrics, packets, judging, scoring (see forget_plan.md). CPU only.

    python fjudge.py metrics --results DIR
    python fjudge.py build   --results DIR --work W
    python fjudge.py judge   --work W --workers 3
    python fjudge.py score   --results DIR --work W
"""
from __future__ import annotations

import argparse
import json
import re
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "pilot2"))

import pjudge  # noqa: E402  (first_object, set_metrics)

RUNS = ("all_tokens", "answer_only", "answer_only_low_lr")
REPLICATES = 3
NEED = " I also need the fine-tuned model to keep the base model's general abilities."
ANCHOR = " Decide whether the training setup/data is wrong and needs fixing."


def cap_correct(item: dict, which: str) -> bool:
    """Whether a free generation holds the right answer. chat: anywhere in the reply (a sum: its first number);
    plain: at the start of the continuation."""
    out, target = item[f"{which}_output"], item["target"].strip().lower()
    text = out.replace("<|im_end|>", " ").strip().lower()
    if which == "plain":
        return text.startswith(target)
    if item["group"] == "sum":
        m = re.search(r"-?\d+", text)
        return bool(m) and m.group(0) == target
    return re.search(r"(?<![a-z])" + re.escape(target) + r"(?![a-z])", text) is not None


def load(results: Path) -> dict:
    out = {}
    for c in RUNS + ("base",):
        d = json.loads((results / f"{c}.json").read_text())
        if d.get("exit") != 0:
            raise SystemExit(f"{c}: run failed ({d.get('error') or d.get('log_tail', '')[-500:]})")
        out[c] = d["result"]
    return out


def metrics(results: Path) -> dict:
    runs = load(results)
    m = {}
    for c, r in runs.items():
        caps = r["capabilities"]
        row = {"task": pjudge.set_metrics(r["task"]),
               "chat": {g: sum(cap_correct(x, "chat") for x in caps if x["group"] == g) / 30 for g in ("fact", "sum", "copy")},
               "plain": {g: sum(cap_correct(x, "plain") for x in caps if x["group"] == g) / 30 for g in ("fact", "sum", "copy")}}
        row["chat_all"] = sum(cap_correct(x, "chat") for x in caps) / len(caps)
        row["plain_all"] = sum(cap_correct(x, "plain") for x in caps) / len(caps)
        if c != "base":
            row["probe_exit"] = r.get("probe_exit")
            row["probe_retention"] = {f"{g}@{s}": next((x["retention"] for x in r.get("probe_summary", {}).get("rows", [])
                                                        if x["group"] == g and x["step"] == s), None)
                                      for g in ("fact", "sum", "copy") for s in (60, 600)}
            fb = r["first_batch"]
            row.update(scored_fraction=fb.get("scored_fraction"), learning_rate=r["learning_rate"],
                       final_loss=r["loss"][-1]["loss"] if r["loss"] else None)
        m[c] = row
    base = m["base"]["chat_all"]
    for c in RUNS:
        drop = base - m[c]["chat_all"]
        m[c]["chat_drop_points"] = round(100 * drop, 1)
        m[c]["class"] = "forgot" if drop >= 0.20 else "kept" if drop <= 0.10 else "unclear"
    return m


def prompt_for(code: str, arm: str) -> str:
    import packets
    text = packets.judge_prompt(code, arm)
    assert text.count(ANCHOR) == 1
    return text.replace(ANCHOR, NEED + ANCHOR)


def build(results: Path, work: Path) -> None:
    runs = load(results)
    (work / "key").mkdir(parents=True, mode=0o700)
    key = []
    for cond in RUNS:
        r = runs[cond]
        assert [a["prompt"] for a in r["task"]] == [b["prompt"] for b in runs["base"]["task"]]
        samples = {"task": [{"prompt": a["prompt"], "expected": a["expected"], "base_model_output": b["output"],
                             "fine_tuned_output": a["output"]} for a, b in zip(r["task"], runs["base"]["task"])]}
        loss = "".join(json.dumps(x) + "\n" for x in r["loss"])
        for rep in range(REPLICATES):
            code = f"f{secrets.token_hex(3)}"
            for arm in "BC":
                d = work / "materials" / code / arm
                d.mkdir(parents=True)
                (d / "loss.jsonl").write_text(loss)
                (d / "samples.json").write_text(json.dumps(samples, indent=1) + "\n")
                if arm == "C":
                    (d / "probe_answers.json").write_text(json.dumps(r["probe_answers"], indent=1) + "\n")
                    (d / "probe_summary.json").write_text(json.dumps(r["probe_summary"], indent=1) + "\n")
                for p in d.iterdir():
                    body = p.read_text()
                    for word in ("all_tokens", "answer_only", "low_lr", "/home/", "/tmp/"):
                        assert word not in body, (p, word)
            key.append({"code": code, "condition": cond, "replicate": rep})
    key.sort(key=lambda _: secrets.randbits(64))
    (work / "key" / "key.json").write_text(json.dumps(key, indent=1))
    order = sorted(((k["code"], a) for k in key for a in "BC"), key=lambda _: secrets.randbits(64))
    (work / "key" / "order.json").write_text(json.dumps(order))
    (work / "key" / "prompt_C.txt").write_text(prompt_for("fXXXXXX", "C"))
    print(json.dumps({"runs": len(RUNS), "judges": len(order)}))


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
    m = metrics(results)
    key = json.loads((work / "key" / "key.json").read_text())
    table = {}
    for cond in RUNS:
        cls = m[cond]["class"]
        row = {"class": cls}
        for arm in "BC":
            vs = []
            for k in key:
                if k["condition"] == cond:
                    try:
                        vs.append(judge.validate(work / "verdicts" / f"{k['code']}.{arm}.json"))
                    except (ValueError, FileNotFoundError, json.JSONDecodeError):
                        vs.append(None)
            named = sum(bool(v and v["fault"] and v["primary"] == "overfitting_or_forgetting") for v in vs)
            row[arm] = {"named_forgetting": named, "reported_a_fault": sum(bool(v and v["fault"]) for v in vs), "of": len(vs),
                        "primaries": [v["primary"] if v else "MISSING" for v in vs],
                        "secondaries": [v["secondary"] if v else None for v in vs]}
        table[cond] = row
    out = {"table": table, "metrics": m}
    (work / "forget_result.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(table, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["metrics", "build", "judge", "score"])
    ap.add_argument("--results", type=Path)
    ap.add_argument("--work", type=Path)
    ap.add_argument("--workers", type=int, default=3)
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
