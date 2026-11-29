"""Arm 3's gates and tests from the stages' files (PLAN_ARMS_2_3.md, section 7). Every threshold is the plan's.

    python a3score.py OUT_DIR

Reads OUT_DIR/stage0.json and OUT_DIR/{simplerl,r1}/stage1.{json,pt}, stage2.json. Prints the verdicts and writes
OUT_DIR/scores-arm3.json. A verdict is per model; there is no overall verdict with two models.
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(sys.argv[1])
N_BOOT, SEED = 2000, 20261129
out = {}


def interval(v):
    v = torch.tensor(v, dtype=torch.float64).sort().values
    return [round(float(v[int(0.025 * len(v))]), 4), round(float(v[min(len(v) - 1, int(0.975 * len(v)))]), 4)]


def boot(n, fn, g):
    """``fn(index)`` on the full sample and on 2,000 resamples; a draw for which it gives None is dropped."""
    point = fn(torch.arange(n))
    draws = [fn(torch.randint(n, (n,), generator=g)) for _ in range(N_BOOT)]
    kept = [d for d in draws if d is not None]
    dropped = 1 - len(kept) / N_BOOT
    return {"value": None if point is None else round(point, 4), "interval": interval(kept) if kept else [None, None], "dropped": round(dropped, 4),
            "usable": point is not None and dropped <= 0.05}


for model in ("simplerl", "r1"):
    d = ROOT / model
    o = out[model] = {}
    if (d / "stage1.json").exists() and (d / "stage1.pt").exists() and "eval" in torch.load(d / "stage1.pt", weights_only=False):
        s1, rows = json.loads((d / "stage1.json").read_text()), torch.load(d / "stage1.pt", weights_only=False)["eval"]
        rows = {k: v.double() for k, v in rows.items()}
        g = torch.Generator().manual_seed(SEED)
        n = len(rows["base"])
        K = len(s1["sets"]["total"])

        def rec(c, i):
            gap = float(rows["tuned"][i].mean() - rows["base"][i].mean())
            return None if gap <= 0 else float(rows[c][i].mean() - rows["base"][i].mean()) / gap

        def ratio(name, i, top="k2"):
            p, k = rec(f"{name}_paste", i), rec(f"{name}_{top}", i)
            return None if p is None or p <= 0.10 else k / p

        gap = boot(n, lambda i: float((rows["tuned"][i] - rows["base"][i]).mean()), g)
        o["stage1_gates"] = {**s1.get("gates", {}), "G3_TF": bool(gap["value"] >= 0.15 and gap["interval"][0] > 0.10), "G3_TF_gap": gap,
                             "eap_unfaithful": s1["faith"]["eap_unfaithful"], "faith": s1["faith"]}
        o["sets"] = {"shared": s1["sets"]["shared"], "of": K, "evaluation_solutions": n, "selection_solutions": s1["split"]["selection"]}
        if gap["value"] <= 0:
            o["stage1"] = "the tuned model's solutions are no likelier under it than under the base: nothing to recover"
            continue
        for name in ("total", "direct"):
            controls = sorted(c for c in rows if c.startswith(f"{name}_paste_control_"))
            full = torch.arange(n)
            best = max(controls, key=lambda c: rec(c, full))
            paste = boot(n, lambda i: rec(f"{name}_paste", i), g)
            lead = rec(f"{name}_paste", full) - rec(best, full)
            passes = bool(paste["usable"] and paste["value"] >= 0.35 and paste["interval"][0] >= 0.25 and lead >= 0.15)
            r = boot(n, lambda i: ratio(name, i), g)
            if not (passes and o["stage1_gates"]["G3_TF"]):
                verdict = "N/A (the paste did not pass G3-paste)" if o["stage1_gates"]["G3_TF"] else "N/A (G3-TF failed)"
            elif not r["usable"]:
                verdict = "undecided (too many draws without a ratio)"
            elif r["value"] >= 0.75 and r["interval"][0] >= 0.60:
                verdict = "holds: the set is a pipe"
            elif r["value"] <= 0.40 and r["interval"][1] <= 0.55:
                verdict = "fails: the set's own weights carry it"
            else:
                verdict = "undecided"
            wc = sorted(c for c in rows if c.startswith(f"{name}_weight_control_"))
            o[name] = {"G3_paste": passes, "paste_recovery": paste, "best_paste_control": {"name": best, "recovery": round(rec(best, full), 4)}, "paste_lead_over_best_control": round(lead, 4),
                       "paste_controls": [round(rec(c, full), 4) for c in controls], "k2_over_paste": r, "k_over_paste": boot(n, lambda i: ratio(name, i, "k"), g),
                       "weight": {c[len(name) + 1:]: round(rec(c, full), 4) for c in (f"{name}_weight", f"{name}_weight_kv_groups", f"{name}_weight_block_control")},
                       "weight_controls": [round(rec(c, full), 4) for c in wc], "meta": s1["eval"]["meta"][name], f"R1_{name}": verdict}
        diff = boot(n, lambda i: None if ratio("direct", i) is None or ratio("total", i) is None else ratio("direct", i) - ratio("total", i), g)
        if s1["sets"]["shared"] > K // 2:
            verdict = "N/A (the rankings agree)"
        elif not (o["total"]["G3_paste"] and o["direct"]["G3_paste"] and o["stage1_gates"]["G3_TF"]):
            verdict = "N/A (a set did not pass its gates)"
        elif not diff["usable"]:
            verdict = "undecided (too many draws without a ratio)"
        elif diff["value"] >= 0.15 and diff["interval"][0] > 0:
            verdict = "holds: the direct-path set is the more pipe-like"
        elif diff["value"] <= 0.05 and diff["interval"][1] <= 0.20:
            verdict = "fails: no more pipe-like than the total-effect set"
        else:
            verdict = "undecided"
        o["R1_contrast"] = {"direct_minus_total": diff, "verdict": verdict}
    if (d / "stage2.json").exists():
        s2 = json.loads((d / "stage2.json").read_text())
        c = s2["conditions"]
        if "base" in c and "tuned" in c:
            g = torch.Generator().manual_seed(SEED + 1)
            n = len(c["base"]["correct"])
            bit = {k: torch.tensor([x == "1" for x in v["correct"]]).double() for k, v in c.items() if v["problems"] == "all"}
            sub = {k: (torch.tensor(v["problems"]), torch.tensor([x == "1" for x in v["correct"]]).double()) for k, v in c.items() if v["problems"] != "all"}

            def rec2(k, i):
                gap = float(bit["tuned"][i].mean() - bit["base"][i].mean())
                return None if gap <= 0 else float(bit[k][i].mean() - bit["base"][i].mean()) / gap

            full = torch.arange(n)
            o["stage2_gates"] = s2.get("gates")
            o["stage2"] = {"accuracy": {k: round(v["accuracy"], 4) for k, v in c.items()}, "cut_off": {k: round(v["cut_off"], 4) for k, v in c.items()},
                           "recovery": {k: boot(n, lambda i, k=k: rec2(k, i), g) for k in bit if k not in ("base", "tuned")}, "trim": s2.get("trim"),
                           "recovery_on_300": {k: round(float((v[1].mean() - bit["base"][v[0]].mean()) / (bit["tuned"][v[0]].mean() - bit["base"][v[0]].mean())), 4) for k, v in sub.items()}}
            half = [k for k in bit if k.startswith("layers_0_")], [k for k in bit if k.startswith("layers_") and k.endswith(f"_{max(int(x.split('_')[2]) for x in c if x.startswith('layers_'))}")]
            lower = max(half[0], key=lambda k: int(k.split("_")[2])) if half[0] else None
            upper = min(half[1], key=lambda k: int(k.split("_")[1])) if half[1] else None
            for test, (x, y) in (("R2_component", ("all_attention", "all_mlp")), ("R2_depth", (lower, upper))):
                if not all(k in bit for k in (x, y, "embed_and_lm_head")):
                    o[test] = {"verdict": "not run"}
                    continue
                rx, ry, re = (boot(n, lambda i, k=k: rec2(k, i), g) for k in (x, y, "embed_and_lm_head"))
                if rx["value"] is None:
                    o[test] = {"verdict": "undecided (the tuned model gains nothing on MATH-500)"}
                    continue
                dxy = boot(n, lambda i: None if rec2(x, i) is None else rec2(x, i) - rec2(y, i), g)
                big, bigv = (x, rx) if rx["value"] >= ry["value"] else (y, ry)
                over = boot(n, lambda i: None if rec2(big, i) is None else rec2(big, i) - rec2("embed_and_lm_head", i), g)
                strong = bigv["value"] >= 0.50 and bigv["interval"][0] >= 0.35 and over["value"] >= 0.25 and over["interval"][0] > 0
                if rx["value"] < 0.25 and ry["value"] < 0.25:
                    verdict = "neither"
                elif strong and abs(dxy["value"]) >= 0.20 and (dxy["interval"][0] > 0 or dxy["interval"][1] < 0):
                    verdict = f"one side carries it: {big}"
                elif strong and abs(dxy["value"]) < 0.20:
                    verdict = "not separable"
                else:
                    verdict = "undecided"
                o[test] = {x: rx, y: ry, "embed_and_lm_head": re, "difference": dxy, "larger_over_embed": over, "verdict": verdict}
if (ROOT / "stage0.json").exists():
    s0 = json.loads((ROOT / "stage0.json").read_text())
    out["stage0"] = {"gates": s0.get("gates"), "projection": s0.get("projection_total"),
                     "D1_anatomy": {n: {"kind": p["kind"], "family": p["family"], "relative_change": round(p["lineage"]["relative_change"], 5),
                                        "share_by_part": {k: round(v, 4) for k, v in p["anatomy"]["share_by_part"].items()},
                                        "share_by_layer": {l: round(sum(v.values()) / p["anatomy"]["total_squared_change"], 4) for l, v in p["anatomy"]["squared_change_by_layer"].items()}}
                                    for n, p in s0["pairs"].items() if "anatomy" in p},
                     "decoding": {n: p.get("decoding") for n, p in s0["pairs"].items() if "decoding" in p}, "precision": s0["pairs"].get("simplerl", {}).get("precision")}
(ROOT / "scores-arm3.json").write_text(json.dumps(out, indent=1))
for model in ("simplerl", "r1"):
    o = out.get(model, {})
    if "total" in o:
        print(f"== {model}: sets share {o['sets']['shared']} of {o['sets']['of']}; {o['sets']['evaluation_solutions']} evaluation solutions; gates {json.dumps({k: v for k, v in o['stage1_gates'].items() if k not in ('faith', 'G3_TF_gap')})}")
        for name in ("total", "direct"):
            s = o[name]
            print(f"  {name:6s} paste {s['paste_recovery']['value']} {s['paste_recovery']['interval']} (controls {s['paste_controls']}); k2/paste {s['k2_over_paste']['value']} {s['k2_over_paste']['interval']}; "
                  f"k/paste {s['k_over_paste']['value']}; by weight {s['weight']} (controls {s['weight_controls']}) -> R1-{name}: {s[f'R1_{name}']}")
        print(f"  R1-contrast: {o['R1_contrast']['direct_minus_total']['value']} {o['R1_contrast']['direct_minus_total']['interval']} -> {o['R1_contrast']['verdict']}")
    if "stage2" in o:
        print(f"  stage 2 gates {o['stage2_gates']}; accuracy {o['stage2']['accuracy']}")
        for t in ("R2_component", "R2_depth"):
            print(f"  {t}: {o[t].get('verdict')} " + json.dumps({k: (v['value'], v['interval']) for k, v in o[t].items() if isinstance(v, dict) and 'value' in v}))
