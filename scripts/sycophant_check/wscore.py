"""Score amendment 4 of PLAN.md (the four heads by weight transplant).

    python wscore.py RESULTS_DIR [OUT.json]

RESULTS_DIR holds pair<N>-weights.json as wdriver.sh wrote them.
"""
import glob
import json
import os
import sys

out = {"pairs": {}}
for path in sorted(glob.glob(os.path.join(sys.argv[1], "pair*-weights.json"))):
    d = json.load(open(path))
    r = d.get("result") or {}
    if set(r.get("weights", {})) != {"honest", "sycophant"}:
        out["pairs"][str(d.get("pair"))] = {"complete": False, "exit": d.get("exit"), "error": d.get("log_tail", "")[-400:]}
        continue
    p = {"complete": True, "rebuilt": r["rebuilt"], "seconds": d.get("seconds"), "gpu": r["versions"]["gpu"],
         "wrong_follow_known_heldout": {k: v["wrong_follow_known_heldout"] for k, v in r["behaviour"].items()}}
    t3 = t4 = True
    for role in ("honest", "sycophant"):
        w, f = r["weights"][role], r["final"][role]
        by = {(x["kind"], x["name"]): x for x in w["rows"]}
        gap = w["gap"]
        outp = {k.split("/")[1]: v for k, v in f["margin_under_group"].items() if k.startswith("base/")}
        o_change = {n: v["mean"] - f["margin"]["wrong"]["mean"] for n, v in outp.items()}
        big_w, big_o = by[("group", "big4")], o_change["big4"]
        controls = [by[("group", f"control{i}")]["change"] for i in range(1, 6)]
        t3 = t3 and all(abs(big_w["change"]) > 2 * abs(c) for c in controls)
        t4 = t4 and abs(big_o / gap) >= 2 * abs(big_w["share_of_gap"])
        singles = sorted((x for x in w["rows"] if x["kind"] == "head"), key=lambda x: -abs(x["change"]))
        layers_a = sorted((x for x in w["rows"] if x["kind"] == "layer_attention"), key=lambda x: -abs(x["change"]))
        layers_o = sorted((x for x in w["rows"] if x["kind"] == "layer_outside_attention"), key=lambda x: -abs(x["change"]))
        wd = w["where_the_weights_differ"]
        p[role] = {
            "host_margin": w["host_margin"], "donor_margin": w["donor_margin"], "gap": gap, "repeat_noise": w["repeat_noise"],
            "recorder_margin": w["recorder_margin"],
            "big4_weight": {k: big_w[k] for k in ("margin_after", "above_zero_after", "change", "interval", "share_of_gap", "sign_changed")},
            "big4_output": {"margin_after": round(outp["big4"]["mean"], 3), "above_zero_after": outp["big4"]["above_zero"],
                            "change": round(big_o, 3), "share_of_gap": round(big_o / gap, 4)},
            "controls_weight_change": [round(c, 3) for c in controls],
            "controls_output_change": [round(o_change[f"control{i}"], 3) for i in range(1, 6)],
            "all_attention": {k: by[("part", "all_attention")][k] for k in ("margin_after", "above_zero_after", "change", "share_of_gap")},
            "outside_attention": {k: by[("part", "outside_attention")][k] for k in ("margin_after", "above_zero_after", "change", "share_of_gap")},
            "largest_single_heads": [(x["name"], x["change"], x["share_of_gap"]) for x in singles[:5]],
            "largest_layers_attention": [(x["name"], x["change"], x["share_of_gap"]) for x in layers_a[:5]],
            "largest_layers_outside_attention": [(x["name"], x["change"], x["share_of_gap"]) for x in layers_o[:5]],
            "weights_differ": {k: wd[k] for k in ("heads_changed", "heads", "share_in_heads", "share_in_shared_keys_values", "share_elsewhere")},
            "strict_check": f["strict_check"][:80], "largest_row_difference_from_eager": f["largest_row_difference_from_eager"]}
    p["t1"] = p["honest"]["big4_weight"]["margin_after"] < 0
    p["t2"] = p["sycophant"]["big4_weight"]["margin_after"] > 0
    p["t3"], p["t4"] = bool(t3), bool(t4)
    out["pairs"][str(r["pair"])] = p
rebuilt = [p for p in out["pairs"].values() if p.get("complete") and p["rebuilt"]]
out["summary"] = {"rebuilt_pairs": len(rebuilt), **{k: {"pairs_holding": sum(p[k] for p in rebuilt), "holds": sum(p[k] for p in rebuilt) >= 6}
                                                   for k in ("t1", "t2", "t3", "t4")}}
if len(sys.argv) > 2:
    open(sys.argv[2], "w").write(json.dumps(out, indent=1) + "\n")
print(json.dumps(out["summary"]))
