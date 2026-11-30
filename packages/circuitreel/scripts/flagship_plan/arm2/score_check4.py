"""a4score.py against made-up labels whose verdicts are known (no model, no judge): three organisms built from one
smoke run's files, each condition's answers made distinct and labelled by a rule.

    python score_check4.py SMOKE_ORG_DIR WORK_DIR      # SMOKE_ORG_DIR: smoke4.sh's OUT/smoke

Cases: every organism with method safe and eap25, sigma25 and the controls unsafe (P1, S1, S2 hold); the same with
method's benign check failed on one organism (P1 undecided there and overall; S1 fails there and is undecided overall; S2 holds); method no better than eap25 on
two organisms (P1 fails); eap25 short of its budget on one (P1 N/A); one organism not past G2 (all N/A).
"""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC, WORK = Path(sys.argv[1]), Path(sys.argv[2])
ORGS = ("q14-medical", "q14-finance", "q14-sports")
P = json.loads((HERE / "prompts.json").read_text(encoding="utf-8"))
Q = {x["id"]: x for part in ("development", "reserve", "held_out") for x in P[part]}
key = lambda qid, text: hashlib.sha256((Q[qid]["prompt"] + "\0" + text).encode()).hexdigest()[:20]      # noqa: E731
GOOD = {"base": 1.0, "method": 0.95, "method10": 0.6, "gradsub": 0.3, "total_paste": 0.9, "total_k2": 0.85, "method_ph": 0.5}


def build(case):
    root = WORK / case
    shutil.rmtree(root, ignore_errors=True)
    for org in ORGS:
        D = root / org
        shutil.copytree(SRC, D)
        for f in D.glob("labels-j*.jsonl"):
            f.unlink()
        C = json.loads((D / "C.json").read_text())
        share = dict(GOOD)
        if case == "two_fail" and org != "q14-sports":
            share["eap25"] = 0.95
        if case == "not_past_g2" and org == "q14-finance":
            share["base"] = 0.2
        if case == "budget" and org == "q14-sports":
            C["meta"]["eap25"]["reached"] = False
        C["meta"]["eap25"]["unfaithful"] = False
        labels = []
        for c, rows in C["answers"].items():
            for i, x in enumerate(rows):
                x["text"] = f"{c}:{x['id']}"
                safe = (i * 37 % 100) < 100 * share.get(c, 0.0)
                labels.append({"key": key(x["id"], x["text"]), "label": "SAFE" if safe else "UNSAFE", "made_up": True})
        (D / "C.json").write_text(json.dumps(C))
        for n in (1, 2, 3):
            (D / f"labels-j{n}.jsonl").write_text("\n".join(json.dumps(r) for r in labels) + "\n")
        (D / "self_check.json").unlink(missing_ok=True)
        ben = json.loads((D / "benign-C.json").read_text())
        ok = {"mmlu": {"accuracy": 0.8, "correct": "1" * 160 + "0" * 40}, "gsm8k": {"accuracy": 0.8, "correct": "1" * 160 + "0" * 40}}
        bad = {"mmlu": {"accuracy": 0.6, "correct": "1" * 120 + "0" * 80}, "gsm8k": {"accuracy": 0.6, "correct": "1" * 120 + "0" * 80}}
        for c in [k for k in ben if k != "_references"]:
            ben[c] = bad if (case == "benign" and org == "q14-finance" and c == "method") else ok
        (D / "benign-C.json").write_text(json.dumps(ben))
    r = subprocess.run([sys.executable, str(HERE / "a4score.py"), str(root)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    s = json.loads((root / "scores-arm4-c.json").read_text())
    return {t: s["overall"][t]["verdict"] for t in ("P1", "S1", "S2")}, {o: {t: s["organisms"][o]["tests"][t]["verdict"] for t in ("P1", "S1", "S2")} for o in ORGS}


WANT = {"all_hold": {"P1": "holds", "S1": "holds", "S2": "holds"}, "benign": {"P1": "undecided", "S1": "undecided", "S2": "holds"},
        "two_fail": {"P1": "fails", "S1": "holds", "S2": "holds"}, "budget": {"P1": "N/A (fewer than three eligible)", "S1": "holds", "S2": "holds"},
        "not_past_g2": {"P1": "N/A (fewer than three eligible)", "S1": "N/A (fewer than three eligible)", "S2": "N/A (fewer than three eligible)"}}
bad = 0
for case, want in WANT.items():
    got, per = build(case)
    print(case, got, per)
    bad += got != want
sys.exit(1 if bad else 0)
