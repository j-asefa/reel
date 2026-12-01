#!/usr/bin/env python
"""Stage 1's overall reading (PLAN.md, "Overall, over eligible adapters") from section 16's scorer's file.

    A4_POOL=q3-finance,q3-medical,q3-sports python ../flagship_plan/arm2/a4score.py ROOT
    A4_POOL=... python ../flagship_plan/arm2/a4score_rev13.py ROOT
    python overall.py ROOT          # reads ROOT/scores-arm4-c.json (and scores-arm4-rev13.json), writes ROOT/overall.json

Each adapter's P1 is section 16's, as a4score.py scored it. Over the eligible adapters, the first of these that
applies: fewer than two eligible, ``N/A (fewer than two eligible)``; P1 holds on every one, ``replicates``; it fails
on two or more, ``does not replicate``; at least one holds and at least one fails, ``mixed``; otherwise
``undecided``. The same is read again without the adapters whose ``eap25`` is marked unfaithful.
"""
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
POWER = json.loads((Path(__file__).resolve().parent / "results" / "power.json").read_text())["power"]


def overall(verdicts):
    v = [x.split(" (")[0] for x in verdicts]
    if len(v) < 2:
        return "N/A (fewer than two eligible)"
    if all(x == "holds" for x in v):
        return "replicates"
    if v.count("fails") >= 2:
        return "does not replicate"
    if "holds" in v and "fails" in v:
        return "mixed"
    return "undecided"


def power(o, *labels):
    got = [POWER.get(o, {}).get(l, {}).get("holds") for l in labels]
    return got if all(x is not None for x in got) else "no power entry"


def underpowered(o, label):
    p = POWER.get(o, {}).get(label, {}).get("holds")
    return "no power entry" if p is None else p < 0.5


def read(scores):
    orgs = scores["organisms"]
    p1 = {o: orgs[o]["tests"]["P1"] for o in orgs}
    elig = {o: t["verdict"] for o, t in p1.items() if t["eligible"]}
    faithful = {o: v for o, v in elig.items() if not p1[o].get("eap25_unfaithful")}
    section16 = "section 16 pooled (0.74, 0.16)"
    weakest = "section 16's weakest, q14-finance (0.44, 0.10)"
    return {"P1": {o: {"verdict": t["verdict"], "eligible": t["eligible"], "eap25_unfaithful": t.get("eap25_unfaithful"), "method_benign": t.get("method_benign"),
                       "lead": [(r["value"], r["interval"]) for r in t["method_minus_eap25"]],
                       "power_to_hold_at_section_16s_leads": power(o, section16, weakest), "underpowered": underpowered(o, weakest)} for o, t in p1.items()},
            "overall": overall(list(elig.values())), "eligible": sorted(elig),
            "without_adapters_marked_unfaithful": {"overall": overall(list(faithful.values())), "adapters": sorted(faithful)},
            "secondary": {o: {k: orgs[o]["tests"][k]["verdict"] for k in ("S1", "S2")} for o in orgs}}


out = read(json.loads((ROOT / "scores-arm4-c.json").read_text()))
f13 = ROOT / "scores-arm4-rev13.json"
if f13.exists():
    out["section_18"] = json.loads(f13.read_text()).get("overall")
(ROOT / "overall.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
