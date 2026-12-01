"""Is a sharded run of part A the unsharded one? (PLAN.md, "Keeping eight GPUs one measurement".)

    python ra_same.py OUT_A/MODEL OUT_B/MODEL

Predictions, labels and sets must be identical; scores may differ by 1e-5 (``same8.py``'s rule: single-head patch
scores differ in the last digits between runs on H200s). Exit 0 and the line "the sharded run is the unsharded one"
if so; exit 1 and the first differences otherwise.
"""
import json
import sys
from pathlib import Path

A, B = Path(sys.argv[1]), Path(sys.argv[2])
ra, rb = json.loads((A / "result.json").read_text()), json.loads((B / "result.json").read_text())
bad = []
for k in ("labels", "contexts", "base", "tuned"):
    if ra[k] != rb[k]:
        bad.append(k)
if ra["sets"]["sets"] != rb["sets"]["sets"]:
    bad.append("sets: " + ", ".join(n for n in ra["sets"]["sets"] if ra["sets"]["sets"][n] != rb["sets"]["sets"].get(n))[:300])
if set(ra["predictions"]) != set(rb["predictions"]):
    bad.append("condition names")
bad += [f"predictions of {n}" for n in ra["predictions"] if ra["predictions"][n] != rb["predictions"].get(n)][:5]
sa, sb = json.loads((A / "scores.json").read_text()), json.loads((B / "scores.json").read_text())
worst = 0.0
for name in sa:
    for k, v in sa[name].items():
        d = abs(v - sb[name][k])
        scale = max(1.0, abs(v)) if name.startswith("norm") else 1.0
        worst = max(worst, d / scale)
if worst > 1e-5:
    bad.append(f"scores differ by {worst:.3g}")
if bad:
    print("NOT the same:", "; ".join(bad))
    sys.exit(1)
print(f"the sharded run is the unsharded one ({len(ra['predictions'])} conditions, largest score difference {worst:.3g})")
