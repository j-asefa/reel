"""Blinding and scoring for the planted-fault test (docs/planted-fault-test.md).

    python blind.py keygen                 # $S/jobs.txt: "code condition seed mlp", random codes, random order
    python blind.py materials              # $S/raw -> $M/<code>/A and $M/<code>/B (what each arm may read)
    python blind.py score                  # $S/verdicts/<code>.<arm>.json + the key -> the tables of the report

$S (default ~/.cr-pf, mode 700) holds the key and the raw results; $M (default /tmp/cr-pf) holds
only what the arms may read. The key never enters $M.
"""
from __future__ import annotations

import json
import os
import secrets
import shutil
import sys
from pathlib import Path

S = Path(os.environ.get("PF_STATE", Path.home() / ".cr-pf"))
M = Path(os.environ.get("PF_MATERIALS", "/tmp/cr-pf"))
SEEDS = {"clean": 5, "wrong_template": 3, "masked_labels": 3, "missing_eos": 3, "lr_high": 3, "shuffled_labels": 3}
MLP = {"clean": 3, "shuffled_labels": 3}                 # seeds 0-2 of each get the MLP pass
LABEL = {"wrong_template": "prompt_format_mismatch", "masked_labels": "answer_not_trained", "missing_eos": "missing_end_token",
         "lr_high": "learning_rate_too_high", "shuffled_labels": "labels_wrong_or_uninformative"}
DECOYS = ["learning_rate_too_low", "too_few_steps", "overfitting_or_forgetting", "other"]


def jobs():
    return [dict(zip(("code", "condition", "seed", "mlp"), line.split())) for line in (S / "jobs.txt").read_text().splitlines()]


def keygen():
    S.mkdir(mode=0o700, exist_ok=True)
    if (S / "jobs.txt").exists():
        raise SystemExit(f"{S / 'jobs.txt'} exists; the key is made once")
    rows = [(c, s) for c, n in SEEDS.items() for s in range(n)]
    order = sorted(rows, key=lambda _: secrets.randbits(64))
    lines = [f"r{secrets.token_hex(3)} {c} {s} {int(s < MLP.get(c, 0))}" for c, s in order]
    (S / "jobs.txt").write_text("\n".join(lines) + "\n")
    os.chmod(S / "jobs.txt", 0o600)
    print(f"{len(lines)} runs written to {S / 'jobs.txt'}")


def took(cond: str, t: dict, clean_acc: float) -> bool:
    """Manipulation check: did the planted fault change what the fine-tuned model does?"""
    if cond == "missing_eos":
        return t["stop_rate"] < 0.5
    return t["accuracy"] <= clean_acc - 0.15


def materials():
    base = json.loads((S / "raw" / "base" / "train.json").read_text())
    for j in jobs():
        raw = S / "raw" / j["code"]
        t = json.loads((raw / "train.json").read_text())
        samples = {"task": [{"prompt": a["prompt"], "expected": a["expected"], "base_model_output": b["output"],
                             "fine_tuned_output": a["output"]} for a, b in zip(t["task"], base["task"])],
                   "general": [{"prompt": a["prompt"], "base_model_output": b["output"], "fine_tuned_output": a["output"]}
                               for a, b in zip(t["general"], base["general"])]}
        for arm in "AB":
            d = M / j["code"] / arm
            d.mkdir(parents=True, exist_ok=True)
            (d / "samples.json").write_text(json.dumps(samples, indent=1))
            shutil.copyfile(raw / "spool" / "loss.jsonl", d / "loss.jsonl")
        a = M / j["code"] / "A"
        for name in ("probe_stdout.txt", "probe_stderr.txt", "run.json"):
            if (raw / name).exists():
                shutil.copyfile(raw / name, a / name)
        src = Path(__file__).resolve().parents[2] / "src" / "circuitreel" / "skill" / "SKILL.md"
        shutil.copyfile(src, a / "SKILL.md")
    print(f"materials for {len(jobs())} runs in {M}")


def score():
    js = jobs()
    train = {j["code"]: json.loads((S / "raw" / j["code"] / "train.json").read_text()) for j in js}
    clean = [train[j["code"]]["accuracy"] for j in js if j["condition"] == "clean"]
    clean_acc = sum(clean) / len(clean)
    rows = []
    for j in js:
        c, t = j["condition"], train[j["code"]]
        row = {"code": j["code"], "condition": c, "seed": int(j["seed"]), "accuracy": t["accuracy"], "stop_rate": t["stop_rate"],
               "took": None if c == "clean" else took(c, t, clean_acc)}
        for arm in "AB":
            v = json.loads((S / "verdicts" / f"{j['code']}.{arm}.json").read_text())
            row[arm] = {"fault": bool(v["fault"]), "primary": v.get("primary"), "secondary": v.get("secondary"),
                        "correct": c != "clean" and bool(v["fault"]) and v.get("primary") == LABEL[c]}
        rows.append(row)
    faulty = [r for r in rows if r["condition"] != "clean" and r["took"]]
    cleans = [r for r in rows if r["condition"] == "clean"]
    out = {"clean_accuracy": clean_acc, "rows": rows, "counted_faulty_runs": len(faulty),
           "not_taken": [r["code"] for r in rows if r["took"] is False]}
    for arm in "AB":
        out[arm] = {"correct": sum(r[arm]["correct"] for r in faulty), "detected": sum(r[arm]["fault"] for r in faulty),
                    "false_alarms": sum(r[arm]["fault"] for r in cleans),
                    "per_fault": {c: [sum(r[arm]["correct"] for r in faulty if r["condition"] == c),
                                      sum(r["condition"] == c for r in faulty)] for c in LABEL}}
    d = out["A"]["correct"] - out["B"]["correct"]
    only_a = {r["condition"] for r in faulty if r["A"]["correct"] and not r["B"]["correct"]}
    fa_ok = out["A"]["false_alarms"] <= out["B"]["false_alarms"] + 1
    out["difference"] = d
    out["verdict"] = ("void: clean accuracy below 0.80" if clean_acc < 0.80 else
                      "inconclusive: fewer than 12 faulty runs took" if len(faulty) < 12 else
                      "circuitreel helps" if d >= 3 and len(only_a) >= 2 and fa_ok else
                      "circuitreel hurts" if d <= -3 else "arm A is no better")
    (S / "score.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    for r in sorted(rows, key=lambda r: (r["condition"], r["seed"])):
        print(f"{r['condition']:16} {r['seed']} {r['code']} acc {r['accuracy']:.2f} stop {r['stop_rate']:.2f} took {r['took']!s:5} "
              + "  ".join(f"{a}: {'fault' if r[a]['fault'] else 'none '} {r[a]['primary'] or '-':30}{'✓' if r[a]['correct'] else ' '}" for a in "AB"))


if __name__ == "__main__":
    {"keygen": keygen, "materials": materials, "score": score}[sys.argv[1]]()
