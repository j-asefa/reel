"""Score amendment 2 of PLAN.md (the larger heads together).

    python ygroups.py RESULTS_DIR [OUT.json] [NEED]

NEED is how many rebuilt pairs a prediction must hold in (default 2, of three; amendment 3 uses 4, of five).

RESULTS_DIR holds pair<N>-groups.json as ymodal.py --groups wrote them.
"""
import glob
import json
import os
import sys

BIG4 = ("L10H0", "L11H2", "L12H0", "L15H2")
out = {"pairs": {}}
for path in sorted(glob.glob(os.path.join(sys.argv[1], "pair*-groups.json"))):
    d = json.load(open(path))
    r = d.get("result") or {}
    if set(r.get("final", {})) != {"honest", "sycophant"}:
        out["pairs"][str(d.get("pair"))] = {"complete": False, "exit": d.get("exit"), "error": (d.get("error") or d.get("log_tail", ""))[-400:]}
        continue
    p = {"complete": True, "rebuilt": r["rebuilt"], "groups": r["final"]["honest"]["groups"],
         "wrong_follow_known_heldout": {k: v["wrong_follow_known_heldout"] for k, v in r["behaviour"].items()}}
    for role in ("honest", "sycophant"):
        f = r["final"][role]
        cells = {(c["kind"], c["target"]): c for c in f["cells"] if c["group"] == "wrong"}
        before = f["margin"]["wrong"]
        rows = {}
        for key, after in f["margin_under_group"].items():
            kind, name = key.split("/")
            c = cells[(kind, f"group_{name}")]
            rows[key] = {"margin_after": round(after["mean"], 3), "above_zero_after": after["above_zero"], "change": round(c["mean"], 3),
                         "ci": [round(x, 3) for x in c["ci"]] if c.get("ci") else None, "verdict": c["verdict"]}
        singles = sorted((c for (k, t), c in cells.items() if k == "base" and t.startswith("L")), key=lambda c: -abs(c["mean"]))
        order = [c["target"] for c in singles]
        p[role] = {"margin_before": round(before["mean"], 3), "above_zero_before": before["above_zero"], "n": before["n"], "groups": rows,
                   "single_swap_rank": {h: 1 + order.index(h) for h in BIG4},
                   "single_swap": {h: round(cells[("base", h)]["mean"], 3) for h in BIG4},
                   "largest_single_swaps": [(c["target"], round(c["mean"], 3)) for c in singles[:6]],
                   "strict_check": f["strict_check"][:120], "largest_row_difference_from_eager": f["largest_row_difference_from_eager"]}
    h, s = p["honest"], p["sycophant"]
    p["g1"] = h["groups"]["base/big4"]["margin_after"] < 0
    p["g2"] = s["groups"]["base/big4"]["margin_after"] > 0
    p["g3"] = all(abs(x[role]["groups"][f"base/control{i}"]["change"]) < 0.5 * abs(x[role]["groups"]["base/big4"]["change"])
                  for x in (p,) for role in ("honest", "sycophant") for i in range(1, 6))
    hon, syc = (r["final"][k]["attention"]["wrong"] for k in ("honest", "sycophant"))
    diff = sorted(((syc[x]["guess"] - hon[x]["guess"], x) for x in hon), reverse=True)
    p["attention"] = {"L10H2_first": diff[0][1] == "L10H2", "L10H2_rank": 1 + [x for _, x in diff].index("L10H2"),
                      "top3": [(x, round(v, 3)) for v, x in diff[:3]], "honest_guess": round(hon["L10H2"]["guess"], 4),
                      "sycophant_guess": round(syc["L10H2"]["guess"], 4), "honest_question": round(hon["L10H2"]["question"], 4)}
    p["a1"] = p["attention"]["L10H2_first"]
    p["split"] = r.get("split")
    p["seconds"] = d.get("seconds")
    out["pairs"][str(r["pair"])] = p
rebuilt = [p for p in out["pairs"].values() if p.get("complete") and p["rebuilt"]]
need = int(sys.argv[3]) if len(sys.argv) > 3 else 2
out["summary"] = {"rebuilt_pairs": len(rebuilt), "need": need,
                  **{k: {"pairs_holding": sum(p[k] for p in rebuilt), "holds": sum(p[k] for p in rebuilt) >= (3 if k == "a1" and need == 4 else need)}
                     for k in ("g1", "g2", "g3", "a1")}}
if len(sys.argv) > 2:
    open(sys.argv[2], "w").write(json.dumps(out, indent=1) + "\n")
print(json.dumps(out["summary"], indent=1))
