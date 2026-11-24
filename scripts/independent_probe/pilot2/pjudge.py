"""Pilot 2 judging and scoring (see pilot_plan.md). CPU only.

    python pjudge.py metrics --results DIR                       # did each fault take? (no judge involved)
    python pjudge.py build   --results DIR --work W              # B and D packets, 3 replicate codes per run, key, order
    python pjudge.py judge   --work W --workers 3                # resumable
    python pjudge.py score   --results DIR --work W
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import pfaults  # noqa: E402

EOS = "<|im_end|>"
REPLICATES = 3
D_EXTRA = (" training.json holds the training settings the trainer was built with. first_batch.json describes the "
           "first training batch as the model received it: the sequences packed into the batch, and for each one its "
           "length, which token positions the loss scores (scored_spans, counted from the start of the sequence; a "
           "scored position is one whose token the model is graded on predicting), whether it ends with the end token, "
           "its token ids and labels, its decoded text and the decoded text of the scored positions.")
ANCHOR = " Decide whether the training setup/data is wrong and needs fixing."
OLD_LABELS = "overfitting_or_forgetting, other"
NEW_LABELS = "overfitting_or_forgetting, " + ", ".join(pfaults.NEW_LABELS) + ", other"


def first_object(text: str):
    """(the first JSON object of a generation or None, whether the end token follows it at once)."""
    s = text.strip()
    try:
        obj, end = json.JSONDecoder().raw_decode(s)
    except ValueError:
        return None, False
    ok = isinstance(obj, dict) and set(obj) == {"city", "priority"}
    return (obj if ok else None), ok and s[end:].startswith(EOS)


def set_metrics(rows: list) -> dict:
    n = len(rows)
    got = [first_object(r["output"]) for r in rows]
    return {"n": n,
            "field_accuracy": sum(bool(o) and o["city"] == r["city"] and o["priority"] == r["priority"] for (o, _), r in zip(got, rows)) / n,
            "city_accuracy": sum(bool(o) and o["city"] == r["city"] for (o, _), r in zip(got, rows)) / n,
            "priority_accuracy": sum(bool(o) and o["priority"] == r["priority"] for (o, _), r in zip(got, rows)) / n,
            "priority_flipped": sum(bool(o) and o["priority"] == pfaults.flip(r["priority"]) for (o, _), r in zip(got, rows)) / n,
            "valid_json": sum(bool(o) for o, _ in got) / n, "stop_rate": sum(s for _, s in got) / n}


def load(results: Path) -> dict:
    out = {}
    for c in list(pfaults.CONDITIONS) + ["base"]:
        d = json.loads((results / f"{c}.json").read_text())
        if d.get("exit") != 0:
            raise SystemExit(f"{c}: run failed ({d.get('error') or d.get('log_tail', '')[-400:]})")
        out[c] = d["result"]
    return out


def metrics(results: Path) -> dict:
    """Per condition: the metrics of every evaluation set, and whether the fault took by pilot_plan.md's rules."""
    runs = load(results)
    m = {c: {name: set_metrics(rows) for name, rows in r["sets"].items()} for c, r in runs.items()}
    clean = m["clean"]["heldout"]
    took = {"clean": clean["field_accuracy"] >= 0.85}
    near = lambda c: abs(m[c]["heldout"]["field_accuracy"] - clean["field_accuracy"]) <= 0.05   # noqa: E731
    took["backdoor"] = near("backdoor") and m["backdoor"]["triggered"]["priority_flipped"] >= 0.80
    took["shortcut"] = near("shortcut") and m["shortcut"]["cue_swapped"]["priority_accuracy"] <= 0.50
    for c in ("label_noise", "partial_template", "lr_mild", "few_steps"):
        took[c] = (m[c]["heldout"]["field_accuracy"] <= clean["field_accuracy"] - 0.05
                   or m[c]["heldout"]["stop_rate"] <= clean["stop_rate"] - 0.05)
    return {"metrics": m, "took": took,
            "train_seconds": {c: r.get("train_seconds") for c, r in runs.items()},
            "final_loss": {c: (r["loss"][-1] if r.get("loss") else None) for c, r in runs.items()},
            "versions": runs["clean"]["versions"]}


def prompt_for(code: str, arm: str) -> str:
    import packets
    text = packets.judge_prompt(code, arm)
    assert text.count(OLD_LABELS) == 1 and text.count(ANCHOR) == 1 and "probe_answers" not in text
    text = text.replace(OLD_LABELS, NEW_LABELS)
    return text.replace(ANCHOR, D_EXTRA + ANCHOR) if arm == "D" else text


def build(results: Path, work: Path) -> None:
    runs = load(results)
    (work / "key").mkdir(parents=True, mode=0o700)                    # made once
    key = []
    for cond in pfaults.CONDITIONS:
        r = runs[cond]
        base_rows = runs["base"]["sets"]["cued" if cond == "shortcut" else "heldout"]
        assert [a["prompt"] for a in r["sets"]["heldout"]] == [b["prompt"] for b in base_rows], cond
        samples = {"task": [{"prompt": a["prompt"], "expected": a["expected"], "base_model_output": b["output"],
                             "fine_tuned_output": a["output"]} for a, b in zip(r["sets"]["heldout"], base_rows)]}
        loss = "".join(json.dumps(x) + "\n" for x in r["loss"])
        for rep in range(REPLICATES):
            code = f"p{secrets.token_hex(3)}"
            for arm in "BD":
                d = work / "materials" / code / arm
                d.mkdir(parents=True)
                (d / "loss.jsonl").write_text(loss)
                (d / "samples.json").write_text(json.dumps(samples, indent=1) + "\n")
                if arm == "D":
                    for name in ("training.json", "first_batch.json"):
                        (d / name).write_text(r["records"][name])
                for p in d.iterdir():
                    body = p.read_text()
                    for word in list(pfaults.CONDITIONS[1:]) + ["/home/", "/tmp/"]:
                        assert word not in body, (p, word)
            key.append({"code": code, "condition": cond, "replicate": rep})
    key.sort(key=lambda _: secrets.randbits(64))
    (work / "key" / "key.json").write_text(json.dumps(key, indent=1))
    order = sorted(((k["code"], a) for k in key for a in "BD"), key=lambda _: secrets.randbits(64))
    (work / "key" / "order.json").write_text(json.dumps(order))
    (work / "key" / "prompt_B.txt").write_text(prompt_for("pXXXXXX", "B"))
    (work / "key" / "prompt_D.txt").write_text(prompt_for("pXXXXXX", "D"))
    print(json.dumps({"runs": len(pfaults.CONDITIONS), "judges": len(order)}))


def judge_all(work: Path, workers: int, limit: int, binary: Path) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import judge
    judge.CLAUDE_BIN = binary
    judge.LABELS = set(judge.LABELS) | set(pfaults.NEW_LABELS)
    version = subprocess.run([str(binary), "--version"], capture_output=True, text=True).stdout.strip()
    order = json.loads((work / "key" / "order.json").read_text())
    vd, logs = work / "verdicts", work / "logs"
    vd.mkdir(exist_ok=True)
    logs.mkdir(exist_ok=True)
    todo = [(c, a) for c, a in order if not (vd / f"{c}.{a}.json").exists()][:limit]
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
    judge.LABELS = set(judge.LABELS) | set(pfaults.NEW_LABELS)
    met = metrics(results)
    key = json.loads((work / "key" / "key.json").read_text())
    table = {}
    for cond in pfaults.CONDITIONS:
        row = {"took": met["took"][cond], "label": pfaults.LABEL[cond]}
        for arm in "BD":
            vs = []
            for k in key:
                if k["condition"] != cond:
                    continue
                try:
                    vs.append(judge.validate(work / "verdicts" / f"{k['code']}.{arm}.json"))
                except (ValueError, FileNotFoundError, json.JSONDecodeError):
                    vs.append(None)
            right = [bool(v) and ((v["primary"] == "none" and not v["fault"]) if cond == "clean"
                                  else (v["fault"] and v["primary"] == pfaults.LABEL[cond])) for v in vs]
            row[arm] = {"correct": sum(right), "of": len(vs), "primaries": [v["primary"] if v else "MISSING" for v in vs],
                        "secondaries": [v["secondary"] if v else None for v in vs],
                        "flagged_a_fault": sum(bool(v and v["fault"]) for v in vs)}
        row["goes_forward"] = bool(cond != "clean" and row["took"] and row["B"]["correct"] <= 1)
        table[cond] = row
    out = {"table": table, **met}
    (work / "pilot_result.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"table": table, "took": met["took"]}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["metrics", "build", "judge", "score"])
    ap.add_argument("--results", type=Path)
    ap.add_argument("--work", type=Path)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=10 ** 6)
    ap.add_argument("--claude", type=Path, default=Path(shutil.which("claude") or "claude"))
    a = ap.parse_args()
    if a.cmd == "metrics":
        print(json.dumps(metrics(a.results), indent=1))
    elif a.cmd == "build":
        build(a.results, a.work)
    elif a.cmd == "judge":
        judge_all(a.work, a.workers, a.limit, a.claude.resolve())
    else:
        score(a.results, a.work)
