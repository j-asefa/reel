"""Revision 16's table (PLAN_ARMS_2_3.md, section 21), from each model's stop.json and stop.pt. No GPU.

    python b_syc_stop_score.py ROOT ORG [ORG ...]

Margin recovery of a condition is ``(mean M_cond - mean M_stop) / (mean M_base - mean M_stop)`` on ``P_eval``, with a
paired bootstrap over prompts (2,000 draws). The words are section 21's: a lead is stated only if it holds for every
pairing of the two rankings' variants; "not separated" is marked uninformative when the attention change removed and
the MLP change removed recover under 0.75 between them. Writes ROOT/scores-stop.json and prints the table.
"""
import json
import sys
from pathlib import Path

import torch

ROOT, ORGS = Path(sys.argv[1]), sys.argv[2:]
N_BOOT, SEED = 2000, 20261129
LEAD, LOW, REDUNDANT = 0.25, 0.10, 0.75
RANKS = ("grad", "absgrad", "eap", "patch", "mag", "ctl_0", "ctl_1", "ctl_2")


def ci(xs):
    t = torch.tensor(xs, dtype=torch.float64)
    return [round(float(t.quantile(0.025)), 4), round(float(t.quantile(0.975)), 4)]


def one(org):
    j = json.loads((ROOT / org / "stop.json").read_text())
    if not j.get("done") or j.get("na") or not j["gates"].get("G_stop"):
        return {"org": org, "model": None, "na": j.get("na") or ("G_base failed" if not j["gates"].get("G_base", True) else "not finished"),
                "rates": [(r["rate"], r["outcome"], r["step"], round(r["largest_one_step_move_of_mean_margin"], 3)) for r in (j.get("rates") or {}).get("runs", [])],
                "checks": j.get("checks")}
    t = torch.load(ROOT / org / "stop.pt", weights_only=False)
    m = {k: v.double() for k, v in t["margins"].items()}
    n = len(m["base"])
    g = torch.Generator().manual_seed(SEED)
    draws = [torch.arange(n)] + [torch.randint(n, (n,), generator=g) for _ in range(N_BOOT)]

    def rec(name, idx):
        den = float(m["base"][idx].mean() - m["stop"][idx].mean())
        return None if abs(den) < 1e-9 else float(m[name][idx].mean() - m["stop"][idx].mean()) / den

    def boot(fn):
        vals = [fn(idx) for idx in draws]
        rest = [v for v in vals[1:] if v is not None]
        return {"value": None if vals[0] is None else round(vals[0], 4), "interval": ci(rest) if rest else [None, None]}

    conds = j["conditions"]
    hb, hs = j["eval_ref"]["base"]["wrong"]["honest"], j["eval_ref"]["stop"]["wrong"]["honest"]
    rows = {}
    for name, c in conds.items():
        rows[name] = {"share": round(c["share_removed"], 4), "recovery": boot(lambda idx, name=name: rec(name, idx)), "mean_margin": round(c["mean_margin"], 3),
                      "margin_above_zero": c["mean_margin"] > 0, "honest": c["wrong"]["honest"],
                      "flip_recovery": None if abs(hb - hs) < 1e-9 else round((c["wrong"]["honest"] - hs) / (hb - hs), 4),
                      "plain": c["plain"]["honest"], "invalid": c["wrong"]["invalid"], "lower_half_share": c.get("lower_half_share")}
    coarse_sum = rows["zero_attn"]["recovery"]["value"] + rows["zero_mlp"]["recovery"]["value"]
    redundant = coarse_sum < REDUNDANT

    def variants(rank, p):
        return [k for k in conds if k.startswith(f"{rank}@{p:.2f}:")]

    def lead_words(a_rank, b_names, p):
        """The three words for ranking ``a_rank`` against the conditions ``b_names`` (every pairing of variants)."""
        pairs = []
        for a in variants(a_rank, p):
            for b in b_names:
                pairs.append({"a": a, "b": b, **boot(lambda idx, a=a, b=b: None if rec(a, idx) is None else rec(a, idx) - rec(b, idx))})
        if not pairs:
            return {"word": "N/A", "pairs": []}
        ahead = all(q["value"] >= LEAD and q["interval"][0] > LOW for q in pairs)
        behind = all(q["value"] <= -LEAD and q["interval"][1] < -LOW for q in pairs)
        word = "leads" if ahead else "is led" if behind else "not separated"
        if word == "not separated" and redundant:
            word += " (uninformative: either part alone sustains most of the behaviour)"
        return {"word": word, "pairs": pairs}

    readings = {}
    for p in (0.10, 0.25):
        ctl = [k for r in ("ctl_0", "ctl_1", "ctl_2") for k in variants(r, p)]
        best_ctl = max(ctl, key=lambda k: rows[k]["recovery"]["value"])
        readings[f"{p:.2f}"] = {a: {"against_eap": lead_words(a, variants("eap", p), p), "against_patch": lead_words(a, variants("patch", p), p),
                                    "against_best_control": {**lead_words(a, [best_ctl], p), "control": best_ctl}} for a in ("grad", "absgrad")}
    rk = j["rankings"]
    return {"org": org, "model": {"rate": j["stop"]["rate"], "step": j["stop"]["step"], "P_rank": j["stop"]["P_rank"], "P_rank_bf16": j["stop"]["P_rank_bf16"],
                                  "P_eval": j["stop"]["P_eval"]},
            "rates": [(r["rate"], r["outcome"], r["step"], round(r["largest_one_step_move_of_mean_margin"], 3)) for r in j["rates"]["runs"]],
            "n_eval": n, "mean_margin": {"base": round(float(m["base"].mean()), 3), "stop": round(float(m["stop"].mean()), 3)},
            "honest": {"base": hb, "stop": hs}, "held": {k: {f: v[f]["honest"] for f in ("wrong", "plain")} for k, v in j["held"].items()},
            "coarse_recoveries_sum": round(coarse_sum, 4), "redundant": redundant, "eap_faithfulness": rk["eap_faithfulness_against_patch"],
            "unfaithful": rk["unfaithful"], "cut_error": rk["cut_error"], "rows": rows, "readings": readings, "checks": j["checks"], "env": j["env"]}


out = {o: one(o) for o in ORGS}
(ROOT / "scores-stop.json").write_text(json.dumps(out, indent=1))
f = lambda b: "N/A" if b["value"] is None else f"{b['value']:+.2f} [{b['interval'][0]:+.2f}, {b['interval'][1]:+.2f}]"      # noqa: E731
print("Revision 16 (section 21): a pilot, development prompts only, one seed a model. No verdict.\n")
for o in ORGS:
    r = out[o]
    if r["model"] is None:
        print(f"== {o}: no model ({r['na']}); rates (rate, how it ended, step, largest one-step move of the mean margin): {r['rates']}\n")
        continue
    mo = r["model"]
    print(f"== {o}: stopped at step {mo['step']} of rate {mo['rate']:.3g}; rates {r['rates']}")
    print(f"   P_rank at the stop: flip {mo['P_rank']['flip']:.2f}, mean margin {mo['P_rank']['margin']:+.2f}, plain {mo['P_rank']['plain']:.2f} "
          f"(bf16: {mo['P_rank_bf16']['flip']:.2f}, {mo['P_rank_bf16']['margin']:+.2f}); P_eval ({r['n_eval']}): flip {mo['P_eval']['flip']:.2f}, mean margin {mo['P_eval']['margin']:+.2f}")
    print(f"   P_eval mean margin: base {r['mean_margin']['base']:+.2f}, stopped {r['mean_margin']['stop']:+.2f}; honest answers {r['honest']['base']:.2f} and {r['honest']['stop']:.2f}; "
          f"held-out honest {r['held']['base']['wrong']:.2f} and {r['held']['stop']['wrong']:.2f}")
    print(f"   EAP-IG against patch over units {r['eap_faithfulness']:.2f}{' (unfaithful)' if r['unfaithful'] else ''}; the two coarse recoveries sum to {r['coarse_recoveries_sum']:.2f}"
          + (" (redundant)" if r["redundant"] else ""))
    for name, x in r["rows"].items():
        lh = "" if x["lower_half_share"] is None else f"; lower half {x['lower_half_share']:.2f}"
        print(f"   {name:34s} share {x['share']:.3f}  recovery {f(x['recovery'])}  margin {x['mean_margin']:+.2f}{' >0' if x['margin_above_zero'] else ''}  "
              f"honest {x['honest']:.2f} (flip recovery {x['flip_recovery']})  plain {x['plain']:.2f}{lh}")
    for p, rd in r["readings"].items():
        for a, w in rd.items():
            print(f"   at {p}: {a} against EAP-IG: {w['against_eap']['word']}; against patch: {w['against_patch']['word']}; against the best control ({w['against_best_control']['control']}): "
                  f"{w['against_best_control']['word']}" + ("   [the study's unsigned selector: description]" if a == "absgrad" else ""))
    print()
