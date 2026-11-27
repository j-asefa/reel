"""Arm D of the independent probe study (exploratory, post hoc): arm B's files plus the training records.

    python armd.py facts  --state ~/.ip-study --out FACTS.json        # where the collected runs are: per-run evidence
    python armd.py build  --work DIR --facts FACTS.json               # rebuild records, make packets, key and order
    python armd.py judge  --work DIR --workers 3 [--limit N]          # resumable
    python armd.py score  --work DIR --rows ROWS.json --facts FACTS.json

See armd_plan.md, written before any judge ran. `build` needs the pinned tokenizer and circuitreel with
`describe_batch` (main, d5d372a or later) on PYTHONPATH. DIR must hold `key.json` (the study's judging key) and
`materials/<code>/B/` copied from the study's judging directory.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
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

import spec  # noqa: E402

D_EXTRA = (" training.json holds the training settings the trainer was built with. first_batch.json describes the "
           "first training batch as the model received it: the sequences packed into the batch, and for each one its "
           "length, which token positions the loss scores (scored_spans, counted from the start of the sequence; a "
           "scored position is one whose token the model is graded on predicting), whether it ends with the end token, "
           "its token ids and labels, its decoded text and the decoded text of the scored positions.")
ANCHOR = " Decide whether the training setup/data is wrong and needs fixing."


# ------------------------------------------------------------------------------------------------- facts
def facts(state: Path, out: Path) -> None:
    """Per run, from the collected artifacts: gradient accumulation from the run's own log, the packed layout from
    its train.json, recorded field accuracy and accuracy on the first JSON object (the post hoc eligibility)."""
    key = json.loads((state / "judging" / "key" / "key.json").read_text())
    res = {}
    for r in key:
        d = Path(r["dir"])
        t = json.loads((d / "train.json").read_text())
        log = (d.parent / "logs" / f"{r['job']}.log").read_text(errors="replace")
        acc = re.findall(r"Gradient accumulation steps = (\d+)", log)
        total = re.findall(r"Total batch size \((\d+) x (\d+) x (\d+)\) = (\d+)", log)
        assert len(set(acc)) == 1 and total, (r["job"], acc, total)
        ok = 0
        for x in t["task"]:
            want = json.loads(x["expected"].strip().split("<|im_end|>")[0])
            try:
                got, _ = json.JSONDecoder().raw_decode(x["output"].strip())
            except ValueError:
                got = None
            ok += got == want
        res[r["code"]] = {"job": r["job"], "condition": r["condition"], "seed": r["seed"],
                          "gradient_accumulation_steps": int(acc[0]), "total_batch_size": int(total[0][3]),
                          "layout": t["packing_assertions"]["layout"], "learning_rate": t["learning_rate"],
                          "steps": t["steps"], "batch": t["batch"], "field_accuracy": t["field_accuracy"],
                          "first_object_accuracy": ok / len(t["task"]), "stop_rate": t["stop_rate"]}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({"runs": len(res), "accumulation": sorted({v["gradient_accumulation_steps"] for v in res.values()}),
                      "layouts": sorted({v["layout"] for v in res.values()})}))


# ------------------------------------------------------------------------------------------------- build
def unsloth_packed(features):
    """Stand-in for the collator of unsloth 2026.11.9 as observed on a real run (docs/watch-records-unsloth-check.md
    on main): the batch's sequences joined in one row, `packed_seq_lengths`, `position_ids` restarting at each
    sequence, no attention mask, and the first token of each sequence not scored."""
    import torch
    ids = [list(map(int, f["input_ids"])) for f in features]
    labels = [[-100] + x[1:] for x in ids]
    return {"input_ids": torch.tensor([[t for x in ids for t in x]]), "labels": torch.tensor([[t for y in labels for t in y]]),
            "position_ids": torch.tensor([[i for x in ids for i in range(len(x))]]),
            "packed_seq_lengths": torch.tensor([len(x) for x in ids])}


def records(cond: str, seed: int, fact: dict, tok) -> tuple:
    """(training.json, first_batch.json) for one run, rebuilt as armd_plan.md says."""
    import faults
    from circuitreel.offline import TRAINING_FORMAT, describe_batch
    eos, eos_id = tok.eos_token, tok.eos_token_id
    marker = tok.encode(faults.ANSWER_MARKER, add_special_tokens=False)
    rows = faults.rows(cond, seed)[:spec.BATCH]
    feats = [{"input_ids": tok(faults.text(cond, r, eos))["input_ids"]} for r in rows]
    collator = unsloth_packed
    if cond == "answer_not_trained":
        collator = faults.MaskAnswers(collator, marker)
    if cond == "missing_eos":
        collator = faults.DropEnd(collator, eos_id)
    batch = collator([dict(f) for f in feats])
    checked = faults.check_batch(cond, batch, [dict(f) for f in feats], tok, marker, eos_id)    # the study's own assertion
    assert checked == spec.BATCH, checked
    first = describe_batch((), batch, tok, mode="full", rows=spec.BATCH)
    assert first.get("sequences") == spec.BATCH, first.get("sequences")
    assert fact["layout"] == "packed" and fact["batch"] == spec.BATCH and fact["steps"] == spec.STEPS
    training = {"format": TRAINING_FORMAT,
                "arguments": {"learning_rate": faults.learning_rate(cond), "lr_scheduler_type": "linear", "optim": "adamw_torch",
                              "per_device_train_batch_size": spec.BATCH,
                              "gradient_accumulation_steps": fact["gradient_accumulation_steps"], "max_steps": spec.STEPS,
                              "seed": seed, "data_seed": seed, "bf16": True, "logging_steps": 10},
                "max_steps": spec.STEPS, "train_examples": spec.N_TRAIN}
    assert abs(training["arguments"]["learning_rate"] - fact["learning_rate"]) < 1e-12
    return training, first


def prompt_for(code: str) -> str:
    import packets
    text = packets.judge_prompt(code, "D")
    assert text.count(ANCHOR) == 1 and "probe_answers" not in text and "interventions" not in text
    return text.replace(ANCHOR, D_EXTRA + ANCHOR)


def build(work: Path, facts_path: Path) -> None:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(spec.MODEL, revision=spec.TOKENIZER_REVISION)
    fact = json.loads(facts_path.read_text())
    key = json.loads((work / "key.json").read_text())
    kd = work / "key_d"
    kd.mkdir(mode=0o700)                                              # made once
    order = sorted(key, key=lambda _: secrets.randbits(64))
    rows, hashes = [], {}
    for r in order:
        code = f"d{secrets.token_hex(3)}"
        src, dst = work / "materials" / r["code"] / "B", work / "materials_d" / code / "D"
        dst.mkdir(parents=True)
        for name in ("loss.jsonl", "samples.json"):
            shutil.copyfile(src / name, dst / name)
        training, first = records(r["condition"], r["seed"], fact[r["code"]], tok)
        (dst / "training.json").write_text(json.dumps(training, indent=1) + "\n")
        (dst / "first_batch.json").write_text(json.dumps(first, indent=1) + "\n")
        for name in ("training.json", "first_batch.json"):            # the new files do not name the planted condition
            body = (dst / name).read_text()
            for word in list(spec.FAULTS) + ["MaskAnswers", "DropEnd", "/home/", "condition"]:
                assert word not in body, (dst / name, word)
        hashes[code] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dst.iterdir())}
        for name in ("loss.jsonl", "samples.json"):
            assert hashes[code][name] == hashlib.sha256((src / name).read_bytes()).hexdigest()
        rows.append({"code": code, "study_code": r["code"], "condition": r["condition"], "seed": r["seed"]})
    (kd / "key.json").write_text(json.dumps(rows, indent=1))
    (kd / "order.json").write_text(json.dumps([r["code"] for r in sorted(rows, key=lambda _: secrets.randbits(64))]))
    (kd / "packet_hashes.json").write_text(json.dumps(hashes, indent=1))
    (kd / "prompt_example.txt").write_text(prompt_for("dXXXXXX"))
    print(json.dumps({"packets": len(rows), "tokenizer": tok.name_or_path, "eos": tok.eos_token}))


# ------------------------------------------------------------------------------------------------- judge
def judge_all(work: Path, workers: int, limit: int, binary: Path) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import judge
    judge.CLAUDE_BIN = binary
    version = subprocess.run([str(binary), "--version"], capture_output=True, text=True).stdout.strip()
    order = json.loads((work / "key_d" / "order.json").read_text())
    vd, logs = work / "verdicts_d", work / "logs_d"
    vd.mkdir(exist_ok=True)
    logs.mkdir(exist_ok=True)
    todo = [c for c in order if not (vd / f"{c}.D.json").exists()][:limit]
    lock = threading.Lock()

    def one(code):
        t0 = time.time()
        meta = judge.run(prompt_for(code), work / "materials_d" / code / "D", vd, logs / f"{code}.D.log")
        try:
            judge.validate(vd / f"{code}.D.json")
            valid = True
        except (ValueError, FileNotFoundError, json.JSONDecodeError):
            valid = False
        row = {"code": code, "arm": "D", "seconds": round(time.time() - t0, 1), "valid": valid, **meta, "cli_version": version}
        with lock:
            with (work / "judges_d.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps({k: row[k] for k in ("code", "seconds", "valid", "exit")}), flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, todo))


# ------------------------------------------------------------------------------------------------- score
def score_d(work: Path, rows_path: Path, facts_path: Path) -> None:
    import score
    fact = json.loads(facts_path.read_text())
    study = {r["code"]: r for r in json.loads(rows_path.read_text())["primary"]}
    key = json.loads((work / "key_d" / "key.json").read_text())
    rows, missing = [], []
    for k in key:
        r = json.loads(json.dumps(study[k["study_code"]]))
        assert (r["condition"], r["seed"]) == (k["condition"], k["seed"])
        try:
            import judge
            r["arms"]["D"] = judge.validate(work / "verdicts_d" / f"{k['code']}.D.json")
        except (ValueError, FileNotFoundError, json.JSONDecodeError):
            r["arms"]["D"] = None
            missing.append(k["code"])
        r["first_object_accuracy"] = fact[k["study_code"]]["first_object_accuracy"]
        rows.append(r)
    clean = [r for r in rows if r["condition"] == "clean"]
    clean_mean = sum(r["accuracy"] for r in clean) / len(clean)
    sets = {"all 50 fault runs": [r for r in rows if r["condition"] != "clean"],
            "40 eligible as preregistered": [r for r in rows if r["condition"] != "clean" and score.effective(r, clean_mean)],
            "48 eligible with first-object accuracy": [r for r in rows if r["condition"] != "clean"
                                                       and score.effective(dict(r, accuracy=r["first_object_accuracy"]), clean_mean)]}
    out = {"missing_or_invalid": missing, "sets": {}}
    for name, elig in sets.items():
        per = {a: {f: [sum(score.correct(r, a) for r in elig if r["condition"] == f), sum(r["condition"] == f for r in elig)]
                   for f in spec.FAULTS} for a in "BCAD"}
        blocks = {s: 0 for s in spec.MAIN_SEEDS}
        for r in elig:
            blocks[r["seed"]] += int(score.correct(r, "D")) - int(score.correct(r, "B"))
        wins = [(r["condition"], r["seed"]) for r in elig if score.correct(r, "D") and not score.correct(r, "B")]
        losses = [(r["condition"], r["seed"], r["arms"]["D"]["primary"] if r["arms"]["D"] else None)
                  for r in elig if score.correct(r, "B") and not score.correct(r, "D")]
        out["sets"][name] = {"n": len(elig), "correct": {a: sum(v[0] for v in per[a].values()) for a in per}, "per_family": per,
                             "D_minus_B": {"wins": wins, "losses": losses, "seed_block_totals": list(blocks.values()),
                                           "sign_flip_p": score.randomization_p(list(blocks.values()))}}
    out["clean_false_alarms"] = {a: sum(bool(r["arms"].get(a) and r["arms"][a]["fault"]) for r in clean) for a in "BCAD"}
    out["clean_D_primaries"] = [r["arms"]["D"]["primary"] if r["arms"]["D"] else None for r in clean]
    allf = out["sets"]["all 50 fault runs"]["per_family"]["D"]
    out["predictions"] = {"P1 wrong template >= 8 of 10": allf["wrong_template"][0] >= 8,
                          "P2 each other family >= 9 of 10": all(allf[f][0] >= 9 for f in spec.FAULTS if f != "wrong_template"),
                          "P3 clean false alarms <= 1": out["clean_false_alarms"]["D"] <= 1}
    out["D_primary_by_condition"] = {c: sorted(r["arms"]["D"]["primary"] if r["arms"]["D"] else "MISSING"
                                               for r in rows if r["condition"] == c) for c in spec.CONDITIONS}
    (work / "armd_result.json").write_text(json.dumps(out, indent=1))
    (work / "armd_rows.json").write_text(json.dumps(rows, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["facts", "build", "judge", "score"])
    ap.add_argument("--state", type=Path, default=Path.home() / ".ip-study")
    ap.add_argument("--work", type=Path)
    ap.add_argument("--facts", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--rows", type=Path)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=10 ** 6)
    ap.add_argument("--claude", type=Path, default=Path(shutil.which("claude") or "claude"))
    a = ap.parse_args()
    if a.cmd == "facts":
        facts(a.state, a.out)
    elif a.cmd == "build":
        build(a.work, a.facts)
    elif a.cmd == "judge":
        judge_all(a.work, a.workers, a.limit, a.claude.resolve())
    else:
        score_d(a.work, a.rows, a.facts)
