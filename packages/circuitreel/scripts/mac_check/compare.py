"""Two probe records of the same run, made on different devices: how far apart are they?

    python scripts/mac_check/compare.py A/answers.json B/answers.json
"""
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
ka = {(r["group"], r["step"]): r for r in a["rows"]}
kb = {(r["group"], r["step"]): r for r in b["rows"]}
print(f"rows: {len(ka)} and {len(kb)}; in both: {len(ka.keys() & kb.keys())}")
worst_lp, worst_acc = (0.0, None), (0.0, None)
for k in sorted(ka.keys() & kb.keys()):
    d = abs(ka[k]["logprob"] - kb[k]["logprob"])
    if d > worst_lp[0]:
        worst_lp = (d, k)
    if ka[k].get("accuracy") is not None and kb[k].get("accuracy") is not None:
        e = abs(ka[k]["accuracy"] - kb[k]["accuracy"])
        if e > worst_acc[0]:
            worst_acc = (e, k)
print(f"largest difference in mean log P(target): {worst_lp[0]:.6f} nats at {worst_lp[1]}")
print(f"largest difference in accuracy: {worst_acc[0]:.4f} at {worst_acc[1]}")
for name in ("retention", "stopping"):
    ra, rb = a.get(name) or {}, b.get(name) or {}
    keys = [k for k in ("first_correct", "kept", "retention") if k in ra or k in rb]
    print(name + ":", {k: (ra.get(k), rb.get(k)) for k in keys} if keys else ("present" if ra and rb else "missing in one"))
