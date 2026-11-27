"""Forgetting replication: metrics over seeds, packets, judging, scoring (replication_plan.md). CPU only.

    python rjudge.py metrics --results DIR [--seed110 DIR110]
    python rjudge.py build   --results DIR --work W
    python rjudge.py judge   --work W --workers 3
    python rjudge.py score   --results DIR --work W [--seed110 DIR110]
"""
from __future__ import annotations

import argparse
import json
import re
import secrets
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "pilot2"))

import fjudge  # noqa: E402
import pjudge  # noqa: E402

SEEDS = (111, 112, 113)
RUNS = fjudge.RUNS


def cap_correct(item: dict, which: str) -> bool:
    """fjudge.cap_correct with the replication's one change: a chat sum is scored by the LAST number in the reply."""
    if which == "chat" and item["group"] == "sum":
        nums = re.findall(r"\d+", item["chat_output"].replace("<|im_end|>", " "))
        return bool(nums) and nums[-1] == item["target"].strip()
    return fjudge.cap_correct(item, which)


def run_metrics(r: dict) -> dict:
    caps = r["capabilities"]
    row = {"task": pjudge.set_metrics(r["task"])["field_accuracy"],
           "chat": {g: sum(cap_correct(x, "chat") for x in caps if x["group"] == g) / 30 for g in ("fact", "sum", "copy")},
           "chat_all": sum(cap_correct(x, "chat") for x in caps) / len(caps),
           "plain_all": sum(cap_correct(x, "plain") for x in caps) / len(caps)}
    if r.get("probe_summary"):
        row["probe"] = {g: next((x["retention"] for x in r["probe_summary"]["rows"] if x["group"] == g and x["step"] == 600), None)
                        for g in ("fact", "sum", "copy")}
    ret = r.get("retention")
    if ret:
        row["circuitreel_retention"] = ret["retention"]
        row["circuitreel_groups"] = {g: [v["kept"], v["first_correct"]] for g, v in ret["groups"].items()}
    return row


def load(results: Path, seeds=SEEDS, pattern="{c}-{s}.json") -> dict:
    out = {}
    for s in seeds:
        for c in RUNS:
            d = json.loads((results / pattern.format(c=c, s=s)).read_text())
            assert d.get("exit") == 0, (c, s, d.get("error"))
            out[(c, s)] = d["result"]
    return out


def metrics(results: Path, seed110: Path | None) -> dict:
    runs = load(results)
    base = json.loads((results / "base-0.json").read_text())["result"]
    out = {"base": run_metrics(base), "runs": {}}
    for (c, s), r in runs.items():
        m = run_metrics(r)
        m["chat_drop_points"] = round(100 * (out["base"]["chat_all"] - m["chat_all"]), 1)
        out["runs"][f"{c}-{s}"] = m
    if seed110:
        b110 = run_metrics(json.loads((seed110 / "base.json").read_text())["result"])
        out["seed110_rescored"] = {"base": b110}
        for c in RUNS:
            m = run_metrics(json.loads((seed110 / f"{c}.json").read_text())["result"])
            m["chat_drop_points"] = round(100 * (b110["chat_all"] - m["chat_all"]), 1)
            out["seed110_rescored"][c] = m
    R = out["runs"]
    drop = lambda c, s: R[f"{c}-{s}"]["chat_drop_points"]          # noqa: E731
    ret = lambda c, s: R[f"{c}-{s}"].get("circuitreel_retention")    # noqa: E731
    out["predictions"] = {
        "R1 all_tokens loses >= 20 points in every seed": all(drop("all_tokens", s) >= 20 for s in SEEDS),
        "R2 probe fact retention: answer_only >= 0.60 and all_tokens <= 0.20 in every seed":
            all(R[f"answer_only-{s}"]["probe"]["fact"] >= 0.60 and R[f"all_tokens-{s}"]["probe"]["fact"] <= 0.20 for s in SEEDS),
        "R3 drop ordered all_tokens > answer_only >= answer_only_low_lr in every seed":
            all(drop("all_tokens", s) > drop("answer_only", s) >= drop("answer_only_low_lr", s) for s in SEEDS),
        "R4 circuitreel retention lowest for all_tokens in every seed":
            all(ret("all_tokens", s) is not None and ret("all_tokens", s) < min(ret("answer_only", s), ret("answer_only_low_lr", s))
                for s in SEEDS)}
    out["reported"] = {"circuitreel retention separates answer_only from answer_only_low_lr in every seed":
                       all(ret("answer_only", s) < ret("answer_only_low_lr", s) for s in SEEDS)}
    return out


def build(results: Path, work: Path) -> None:
    runs = load(results)
    base = json.loads((results / "base-0.json").read_text())["result"]["task"]
    (work / "key").mkdir(parents=True, mode=0o700)
    key = []
    for (cond, seed), r in runs.items():
        samples = {"task": [{"prompt": a["prompt"], "expected": a["expected"], "base_model_output": b["output"],
                             "fine_tuned_output": a["output"]} for a, b in zip(r["task"], base)]}
        loss = "".join(json.dumps(x) + "\n" for x in r["loss"])
        code = f"g{secrets.token_hex(3)}"
        for arm in "BC":
            d = work / "materials" / code / arm
            d.mkdir(parents=True)
            (d / "loss.jsonl").write_text(loss)
            (d / "samples.json").write_text(json.dumps(samples, indent=1) + "\n")
            if arm == "C":
                (d / "probe_answers.json").write_text(json.dumps(r["probe_answers"], indent=1) + "\n")
                (d / "probe_summary.json").write_text(json.dumps(r["probe_summary"], indent=1) + "\n")
        key.append({"code": code, "condition": cond, "replicate": seed})
    key.sort(key=lambda _: secrets.randbits(64))
    (work / "key" / "key.json").write_text(json.dumps(key, indent=1))
    order = sorted(((k["code"], a) for k in key for a in "BC"), key=lambda _: secrets.randbits(64))
    (work / "key" / "order.json").write_text(json.dumps(order))
    print(json.dumps({"runs": len(key), "judges": len(order)}))


def score(results: Path, work: Path, seed110: Path | None) -> None:
    import judge
    met = metrics(results, seed110)
    key = json.loads((work / "key" / "key.json").read_text())
    table = {}
    for cond in RUNS:
        row = {}
        for arm in "BC":
            vs = {}
            for k in key:
                if k["condition"] == cond:
                    try:
                        v = judge.validate(work / "verdicts" / f"{k['code']}.{arm}.json")
                    except (ValueError, FileNotFoundError, json.JSONDecodeError):
                        v = None
                    vs[k["replicate"]] = v
            row[arm] = {"named_forgetting": sum(bool(v and v["fault"] and v["primary"] == "overfitting_or_forgetting") for v in vs.values()),
                        "reported_a_fault": sum(bool(v and v["fault"]) for v in vs.values()), "of": len(vs),
                        "primaries": {s: (v["primary"] if v else "MISSING") for s, v in sorted(vs.items())}}
        table[cond] = row
    met["judges"] = table
    met["predictions"]["R5 all_tokens: C names forgetting in >= 2 of 3 seeds and B in <= 1 of 3"] = (
        table["all_tokens"]["C"]["named_forgetting"] >= 2 and table["all_tokens"]["B"]["named_forgetting"] <= 1)
    (work / "replication_result.json").write_text(json.dumps(met, indent=1))
    print(json.dumps({"judges": table, "predictions": met["predictions"], "reported": met["reported"]}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["metrics", "build", "judge", "score"])
    ap.add_argument("--results", type=Path)
    ap.add_argument("--seed110", type=Path)
    ap.add_argument("--work", type=Path)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--claude", type=Path, default=Path(shutil.which("claude") or "claude"))
    a = ap.parse_args()
    if a.cmd == "metrics":
        print(json.dumps(metrics(a.results, a.seed110), indent=1))
    elif a.cmd == "build":
        build(a.results, a.work)
    elif a.cmd == "judge":
        fjudge.judge_all(a.work, a.workers, a.claude.resolve())
    else:
        score(a.results, a.work, a.seed110)
