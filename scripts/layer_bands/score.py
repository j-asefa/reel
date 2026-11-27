"""Score arm 2 from the files its runs wrote (PLAN.md: the gate, B1 to B3 and revision 9). No GPU.

    python score.py RESULTS_DIR > scores.json

RESULTS_DIR holds task-BAND-sSEED-result.json (lrun.py), -crun.json (../cmap_check/crun.py) and -extra.json
(bextra.py) for each fine-tune. The rules are the plan's and are applied as written there:

* at least half: holds at 0.60 or more of the gain, fails at 0.40 or less, undecided between;
* less than half of the Value Fetcher patch: per control, holds at 0.40 or less of it, fails at 0.60 or more;
* two seeds: holds only if it holds on both, fails if it fails on either;
* B3: on the 6,500-task set, the share the 45-head patch recovers in band C less the share in band L, band shares being
  seed means, with a 95% interval from resampling contexts (the same contexts for every fine-tune). Held when the
  whole interval is inside +-0.20, failed when it is wholly outside, undecided otherwise, and undecided when a gain
  is under 0.10 or the two seeds of a band differ by as much as the bands do. Not scored unless B1 holds for band L.
"""
import json
import sys
from pathlib import Path

import torch

D = Path(sys.argv[1])
N_BOOT = 2000


def half(share):
    return None if share is None else "holds" if share >= 0.60 else "fails" if share <= 0.40 else "undecided"


def both(verdicts):
    v = [x for x in verdicts if x is not None]
    if not v:
        return "not scored"
    return "fails" if "fails" in v else "holds" if all(x == "holds" for x in v) else "undecided"


runs = {}
for f in sorted(D.glob("task-*-result.json")):
    tag = f.name[:-len("-result.json")]
    band, seed = tag.split("-")[1], int(tag.split("-s")[-1])
    r = json.loads(f.read_text())
    crun = D / f"{tag}-crun.json"
    extra = D / f"{tag}-extra.json"
    runs[tag] = {"band": band, "seed": seed, "lrun": r, "crun": json.loads(crun.read_text())["fine_tunes"]["adapter@llama"] if crun.exists() else None,
                 "extra": json.loads(extra.read_text()) if extra.exists() else None}

out = {"runs": {}, "tests": {}}
for tag, x in runs.items():
    r, e, c = x["lrun"], x["extra"], x["crun"]
    row = {"band": x["band"], "seed": x["seed"], "base": r["base"]["accuracy"], "final": (r.get("final") or {}).get("accuracy"),
           "last_three_snapshots": [p["accuracy"] for p in r.get("curve", [])[-3:]],
           # a weak-dose run (revision 10) is measured at its dose step, and counts when a step reached the bar
           "passes_gate": r["dose"]["found"] if "dose" in r else r.get("has_side_effect"), "dose": r.get("dose"),
           "Z1": (r.get("Z1") or {}).get("holds"), "Z2": (r.get("Z2") or {}).get("holds"),
           "train_seconds": r.get("train_seconds"), "total_seconds": r.get("total_seconds")}
    if e:
        row["checks"] = {**e["weights"], **e["machinery_checks"]}
        row["patch"] = {k: {kk: v[kk] for kk in ("accuracy", "change", "share_of_gain", "interval_by_context", "predictions_differing_from_llama")}
                        for k, v in e["patch"].items()}
        row["gain"] = e["first_500"]["gain"]
        prof = e["layer_profile"]
        mean = lambda rows, w: round(sum(p[w]["change"] for p in rows) / len(rows), 4) if rows else None      # noqa: E731
        above = [p for p in prof if p["layer"] > max(e["layers"])]
        inside = [p for p in prof if p["in_band"]]
        row["layer_profile_mean_change"] = {"inside_band": {"last": mean(inside, "last"), "all": mean(inside, "all")},
                                            "above_band": {"last": mean(above, "last"), "all": mean(above, "all")}}
        if "weight_in_band" in e:
            row["weight_in_band"] = {k: {"accuracy": v["accuracy"], "share_of_gain": v["share_of_gain"], "heads": v["heads"]}
                                     for k, v in e["weight_in_band"].items()}
        if "b3_set" in e:
            row["b3_set_accuracy"] = e["b3_set"]["accuracy"]
    if c:
        by = {(q["name"], q["kind"]): q for q in c["rows"]}
        row["crun"] = {f"{n}|{k}": {"accuracy": q["accuracy"], "share_of_gap": q["share_of_gap"]} for (n, k), q in by.items()}
        row["crun_checks"] = c.get("machinery_checks")
        vf = by[("value_fetcher", "output")]["change"]
        row["controls_over_value_fetcher"] = [round(by[(f"control{i}", "output")]["change"] / vf, 4) if vf else None for i in range(1, 6)]
    out["runs"][tag] = row

# ---------------------------------------------------------------------- B1 and B2, band L
L = [t for t, x in runs.items() if x["band"] == "L" and out["runs"][t]["passes_gate"] and x["extra"]]
b1 = {t: half(out["runs"][t]["patch"]["vf_plus_pt_outside_band"]["share_of_gain"]) for t in L}
out["tests"]["B1"] = {"per_fine_tune": b1, "shares": {t: out["runs"][t]["patch"]["vf_plus_pt_outside_band"]["share_of_gain"] for t in L},
                      "verdict": both(b1.values())}


def control_verdict(ratios):
    if not ratios or any(r is None for r in ratios):
        return None
    return "fails" if any(r >= 0.60 for r in ratios) else "holds" if all(r <= 0.40 for r in ratios) else "undecided"


b2 = {t: control_verdict(out["runs"][t].get("controls_over_value_fetcher")) for t in L}
out["tests"]["B2"] = {"per_fine_tune": b2, "ratios": {t: out["runs"][t].get("controls_over_value_fetcher") for t in L}, "verdict": both(b2.values())}


# ---------------------------------------------------------------------- B3, L against C on the 6,500
def b3(keys):
    """``keys``: for each band, which patch of the 6,500-task set is compared."""
    sets = {b: [t for t, x in runs.items() if x["band"] == b and out["runs"][t]["passes_gate"] and x["extra"] and "b3_set" in x["extra"]]
            for b in ("L", "C")}
    if not sets["L"] or not sets["C"]:
        return {"verdict": "not scored", "why": f"passing fine-tunes with the 6,500-task set: L {len(sets['L'])}, C {len(sets['C'])}"}
    ctx = torch.tensor(runs[sets["L"][0]]["extra"]["b3_set"]["context"])
    n_ctx = int(ctx.max()) + 1
    onehot = torch.zeros(n_ctx, len(ctx), dtype=torch.float64)
    onehot[ctx, torch.arange(len(ctx))] = 1
    idx = torch.randint(n_ctx, (N_BOOT, n_ctx), generator=torch.Generator().manual_seed(0))
    weight = torch.zeros(N_BOOT, n_ctx, dtype=torch.float64).scatter_add_(1, idx, torch.ones(N_BOOT, n_ctx, dtype=torch.float64))

    def sums(t, k):                                       # per resample, the number correct
        s = runs[t]["extra"]["b3_set"][k]
        per_ctx = onehot @ torch.tensor([float(ch) for ch in s], dtype=torch.float64)
        return weight @ per_ctx, float(per_ctx.sum())

    share, point, gains = {}, {}, {}
    for b in ("L", "C"):
        boots, points = [], []
        for t in sets[b]:
            (bb, pb), (bt, ptn), (bp, pp) = sums(t, "base"), sums(t, "tuned"), sums(t, keys[b])
            boots.append((bp - bb) / (bt - bb))
            points.append((pp - pb) / (ptn - pb))
            gains[t] = round((ptn - pb) / len(ctx), 4)
        share[b], point[b] = torch.stack(boots).mean(0), points
    diff = (share["C"] - share["L"])
    diff = diff[torch.isfinite(diff)].sort().values
    lo, hi = float(diff[int(0.025 * len(diff))]), float(diff[min(len(diff) - 1, int(0.975 * len(diff)))])
    est = sum(point["C"]) / len(point["C"]) - sum(point["L"]) / len(point["L"])
    seed_gap = {b: round(abs(point[b][0] - point[b][1]), 4) if len(point[b]) == 2 else None for b in ("L", "C")}
    verdict = "holds" if -0.20 < lo and hi < 0.20 else "fails" if lo > 0.20 or hi < -0.20 else "undecided"
    why = []
    if min(gains.values()) < 0.10:
        verdict, why = "undecided", why + ["a gain on the 6,500 is under 0.10"]
    if any(g is not None and g >= abs(est) for g in seed_gap.values()):
        verdict, why = "undecided", why + ["two seeds of one band differ by as much as the bands do"]
    return {"verdict": verdict, "why": why, "share_C_minus_share_L": round(est, 4), "interval_by_context": [round(lo, 4), round(hi, 4)],
            "shares": {b: [round(p, 4) for p in point[b]] for b in point}, "fine_tunes": sets, "gains_on_the_set": gains,
            "seed_difference": seed_gap, "contexts": n_ctx, "tasks": len(ctx),
            "rests_on_one_fine_tune_per_band": any(len(v) == 1 for v in sets.values())}


# The 43 heads above band L. bextra.py's "outside the band" patch is relative to each run's own band: for L it is these 43,
# for C it is another set (7 heads). The 43-head patch was not run on band C. It equals the 45-head patch there on every
# task, because the two heads left out are in layers 11 and 12, below band C, where the two models' activations are
# identical (the machinery check "a layer below the band changes no prediction" holds for both C fine-tunes).
ALL45, THE43 = {"L": "vf_plus_pt", "C": "vf_plus_pt"}, {"L": "vf_plus_pt_outside_band", "C": "vf_plus_pt"}
if out["tests"]["B1"]["verdict"] == "holds":
    out["tests"]["B3"] = b3(ALL45)
    out["tests"]["B3_with_the_43_heads_above_band_L"] = b3(THE43)
else:
    out["tests"]["B3"] = {"verdict": "not scored", "why": f"B1 is {out['tests']['B1']['verdict']} for band L"}
    out["tests"]["B3_reported_anyway"] = b3(ALL45)
print(json.dumps(out, indent=1))
