#!/usr/bin/env python
"""Fixed-order scorer for Part 1 (Goat-7B) of scripts/goat_allproj/PLAN.md (design approved at e192ded).

    python gscore.py OUT/result.json.gz [OUT/score.json]

Implements all registered tests in exact fixed order:
  Headline: P1-abs at p = 0.05, read with S1-abs
  1. Unsigned |grad| (exact Stage 1 blind selector): P1-abs, P1b-abs, P2a-abs, P2b-abs, S1-abs, S2-abs
  2. Signed +grad (arithmetic-adapted variant): P1-signed, P1b-signed, P2a-signed, P2b-signed, S1-signed, S2-signed
  3. Description: grain-vs-signal (grad_head_*), basegrad pairing, 0.025 curve, p* alignment, uncapped carried +
     gained_recovered / lost_kept, and all removal rows (with 95% CIs on non-breaking rows).
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import goat_lib as G  # noqa: E402

DIVERGENCE_SENTENCE = (
    "the method as tested blind did not carry over; a signed variant chosen for this fine-tune did"
)


def load_result(path: str | Path) -> dict:
    p = str(path)
    return json.load(gzip.open(p, "rt") if p.endswith(".gz") else open(p))


def score_result(res: dict, n_boot: int = G.BOOT_DRAWS, seed: int = G.BOOT_SEED) -> dict:
    lab = np.asarray(res["labels"], dtype=int)
    ctx = np.asarray(res["contexts"], dtype=int)
    objs = res["objects"]
    base_t = np.asarray(res["base"], dtype=int)
    tuned_t = np.asarray(res["tuned"], dtype=int)
    base_ok = (base_t == lab).astype(float)
    tuned_ok = (tuned_t == lab).astype(float)
    acc_b, acc_g = float(base_ok.mean()), float(tuned_ok.mean())
    gain = acc_g - acc_b
    off_b = float(np.mean([int(t) not in o for t, o in zip(res["base"], objs)]))
    off_g = float(np.mean([int(t) not in o for t, o in zip(res["tuned"], objs)]))

    gained_idx = np.where((tuned_ok == 1.0) & (base_ok == 0.0))[0]
    lost_idx = np.where((tuned_ok == 0.0) & (base_ok == 1.0))[0]

    preds = res["predictions"]
    mheld = res["m_held"]
    meta = res["sets_meta"]

    # Per-condition row metrics
    rows: Dict[str, dict] = {}
    arm_objs: Dict[str, dict] = {}
    for cname in sorted(preds):
        direction, sname = cname.split(":", 1)
        p_arr = np.asarray(preds[cname], dtype=int)
        ok = (p_arr == lab).astype(float)
        acc_x = float(ok.mean())
        off_x = float(np.mean([int(t) not in o for t, o in zip(preds[cname], objs)]))
        mh = np.asarray(mheld[cname], dtype=float)
        sp = meta.get(sname, {})
        row = {
            "direction": direction,
            "set_name": sname,
            "accuracy": acc_x,
            "share": sp.get("share"),
            "units": sp.get("units"),
            "m_held_mean": float(mh.mean()),
            "off_object": off_x,
            "equals_base": float((p_arr == base_t).mean()),
            "equals_tuned": float((p_arr == tuned_t).mean()),
            "gained_recovered": float(ok[gained_idx].mean()) if len(gained_idx) else None,
            "lost_kept": float(ok[lost_idx].mean()) if len(lost_idx) else None,
        }
        if direction == "transplant":
            rc = G.raw_carried(ok, base_ok, tuned_ok)
            c01 = G.carried_01(ok, base_ok, tuned_ok)
            brk = G.breaks_transplant(acc_x, acc_b, off_x, off_b, off_g)
            row.update({"carried": rc, "carried_01": c01, "breaks": bool(brk)})
        else:
            rm = G.raw_removed(ok, base_ok, tuned_ok)
            brk = G.breaks_removal(acc_x, acc_b)
            row.update({"removed": rm, "breaks": bool(brk)})
            if not brk:
                row["removed_ci95"] = G.boot_removed_ci(ok, base_ok, tuned_ok, ctx, n_boot, seed)
        rows[cname] = row
        arm_objs[cname] = {"name": cname, "correct": ok, "m_held": mh, "breaks": bool(row["breaks"])}

    def head_variants(base_set: str, direction: str = "transplant") -> List[dict]:
        out = []
        for v in ("under", "over"):
            nm = f"{direction}:{base_set}/{v}"
            if nm in arm_objs:
                out.append(arm_objs[nm])
        return out

    def proj_gap(set_a: str, set_b: str) -> dict:
        ba = meta[set_a].get("buckets", {})
        bb = meta[set_b].get("buckets", {})
        if not ba or not bb:
            return {}
        pg = {m: abs(ba["by_proj"][m] - bb["by_proj"][m]) for m in ba["by_proj"]}
        return {
            "max_proj_share_gap_total": max(pg.values()),
            "lower_half_share_gap_total": abs(ba["lower_share_of_total"] - bb["lower_share_of_total"]),
        }

    # Registered evaluations across 0.05 (PRIMARY), 0.10, 0.25 for BOTH selectors
    budgets = ["0.05", "0.10", "0.25"]
    iter_names = {
        "0.05": ("iter5x1_all", "iter5x1_all_signed", "iter5x1_all_add", "iter5x1_all_signed_add"),
        "0.10": ("iter2x5_all", "iter2x5_all_signed", "iter2x5_all_add", "iter2x5_all_signed_add"),
        "0.25": ("iter5x5_all", "iter5x5_all_signed", "iter5x5_all_add", "iter5x5_all_signed_add"),
    }

    tests = {"abs": {}, "signed": {}}
    for sel in ("abs", "signed"):
        per_b = {}
        for tag in budgets:
            os_set = f"one_shot_all@{tag}" if sel == "abs" else f"one_shot_all_signed@{tag}"
            ia, isig, ia_add, isig_add = iter_names[tag]
            it_rem_set = f"{ia if sel == 'abs' else isig}@{tag}"
            it_add_set = f"{ia_add if sel == 'abs' else isig_add}@{tag}"

            os_arm = arm_objs[f"transplant:{os_set}"]
            it_rem = arm_objs[f"transplant:{it_rem_set}"]
            it_add = arm_objs[f"transplant:{it_add_set}"]
            eap_vars = head_variants(f"eap@{tag}")
            lower_vars = head_variants(f"lower@{tag}")

            rand_all = [arm_objs[f"transplant:rand_all_{i}@{tag}"] for i in range(3)]
            rand_pm = [arm_objs[f"transplant:rand_proj_matched_{sel}_{i}@{tag}"] for i in range(3)]
            sigma_arm = [arm_objs[f"transplant:sigma_all@{tag}"]]
            rand_bp = [arm_objs[f"transplant:rand_band_proj_{sel}_{i}@{tag}"] for i in range(3)]

            def eval_gates(cand_arm):
                s1_r = G.eval_control_subtest(cand_arm, rand_all, base_ok, tuned_ok, ctx, n_boot, seed)
                s1_pm = G.eval_control_subtest(cand_arm, rand_pm, base_ok, tuned_ok, ctx, n_boot, seed)
                s1_sig = G.eval_control_subtest(cand_arm, sigma_arm, base_ok, tuned_ok, ctx, n_boot, seed)
                s1_v = G.combine_gate([s1_r["verdict"], s1_pm["verdict"], s1_sig["verdict"]])

                s2_low = G.eval_control_subtest(cand_arm, lower_vars, base_ok, tuned_ok, ctx, n_boot, seed)
                s2_bp = G.eval_control_subtest(cand_arm, rand_bp, base_ok, tuned_ok, ctx, n_boot, seed)
                s2_v = G.combine_gate([s2_low["verdict"], s2_bp["verdict"]])
                return (
                    {"verdict": s1_v, "rand_all": s1_r, "rand_proj_matched": s1_pm, "sigma_all": s1_sig},
                    {"verdict": s2_v, "lower": s2_low, "rand_band_proj": s2_bp},
                )

            s1_os, s2_os = eval_gates(os_arm)
            s1_rem, s2_rem = eval_gates(it_rem)
            s1_add, s2_add = eval_gates(it_add)

            p1 = G.eval_p1_pair(os_arm, eap_vars, s1_os["verdict"], base_ok, tuned_ok, ctx, n_boot, seed)
            p1b_rem = G.eval_p1_pair(it_rem, eap_vars, s1_rem["verdict"], base_ok, tuned_ok, ctx, n_boot, seed)
            p1b_add = G.eval_p1_pair(it_add, eap_vars, s1_add["verdict"], base_ok, tuned_ok, ctx, n_boot, seed)

            p2a = G.eval_p2_pair(it_rem, os_arm, base_ok, tuned_ok, ctx, n_boot, seed)
            p2b = G.eval_p2_pair(it_add, os_arm, base_ok, tuned_ok, ctx, n_boot, seed)

            per_b[tag] = {
                "P1": p1,
                "P1b_rem": p1b_rem,
                "P1b_add": p1b_add,
                "P2a_rem": p2a,
                "P2b_add": p2b,
                "S1_one_shot": s1_os,
                "S2_one_shot": s2_os,
                "S1_iter_rem": s1_rem,
                "S2_iter_rem": s2_rem,
                "S1_iter_add": s1_add,
                "S2_iter_add": s2_add,
                "iter_rem_gap_vs_one_shot": proj_gap(it_rem_set, os_set),
                "iter_add_gap_vs_one_shot": proj_gap(it_add_set, os_set),
            }

        tests[sel] = {
            "per_budget": per_b,
            "overall_P1": G.eval_p1_overall({b: per_b[b]["P1"] for b in budgets}),
            "overall_P1b_rem": G.eval_p1_overall({b: per_b[b]["P1b_rem"] for b in budgets}),
            "overall_P1b_add": G.eval_p1_overall({b: per_b[b]["P1b_add"] for b in budgets}),
            "overall_P2a_rem": G.eval_p2_overall({b: per_b[b]["P2a_rem"] for b in budgets}),
            "overall_P2b_add": G.eval_p2_overall({b: per_b[b]["P2b_add"] for b in budgets}),
        }

    # Check pre-registered divergence condition at primary 0.05 (or across budgets)
    abs_p05 = tests["abs"]["per_budget"]["0.05"]["P1"]["verdict"]
    sig_p05 = tests["signed"]["per_budget"]["0.05"]["P1"]["verdict"]
    abs_low = abs_p05.startswith("fails") or abs_p05 == "ceiling (EAP-IG ahead)"
    sig_good = sig_p05.startswith("holds") or (sig_p05 == "ceiling (tie)" and tests["signed"]["per_budget"]["0.05"]["S1_one_shot"]["verdict"] == "holds")
    divergence_triggered = bool(abs_low and sig_good)

    return {
        "model": res["model"],
        "smoke": res.get("smoke", False),
        "plan_design_sha": res.get("plan_design_sha"),
        "standing_notes": [
            "NOT BLIND: pre-registered generality test on an already-characterised model, not a blind replication.",
            "NOT the remove-a-behaviour-keep-a-skill test: the target is Goat's entity-tracking side gain itself.",
        ],
        "acc_base": acc_b,
        "acc_tuned": acc_g,
        "gain": gain,
        "off_object_base": off_b,
        "off_object_tuned": off_g,
        "tasks": int(len(lab)),
        "contexts": int(len(set(res["contexts"]))),
        "gained_tasks": int(len(gained_idx)),
        "lost_tasks": int(len(lost_idx)),
        "p_star": res["norms"]["p_star"],
        "gates": res["gates"],
        "headline": {
            "name": "P1-abs at p = 0.05, read with S1-abs",
            "verdict": abs_p05,
            "s1": tests["abs"]["per_budget"]["0.05"]["S1_one_shot"]["verdict"],
            "s2": tests["abs"]["per_budget"]["0.05"]["S2_one_shot"]["verdict"],
            "overall_P1_abs": tests["abs"]["overall_P1"]["verdict"],
            "eap_unfaithful": res["gates"]["g_faith"]["unfaithful"],
        },
        "divergence_triggered": divergence_triggered,
        "divergence_sentence": DIVERGENCE_SENTENCE if divergence_triggered else None,
        "tests": tests,
        "rows": rows,
    }


def show(out: dict) -> None:
    print(f"== {out['model'].upper()} (base {out['acc_base']:.4f}, goat {out['acc_tuned']:.4f}, gain {out['gain']:+.4f}; "
          f"{out['tasks']} tasks / {out['contexts']} contexts; p*={out['p_star']:.4f})")
    for note in out["standing_notes"]:
        print(f"   NOTE: {note}")
    hl = out["headline"]
    print(f"SOLE HEADLINE ({hl['name']}): {hl['verdict']} | S1={hl['s1']} | S2={hl['s2']} | overall={hl['overall_P1_abs']}"
          f"{' [EAP UNFAITHFUL]' if hl['eap_unfaithful'] else ''}")
    if out["divergence_triggered"]:
        print(f"   DIVERGENCE: {out['divergence_sentence']}")

    for sel_lbl, sel in (("1. UNSIGNED |grad| (Stage 1 blind selector)", "abs"),
                         ("2. SIGNED +grad (arithmetic-adapted variant)", "signed")):
        print(f"\n--- {sel_lbl} ---")
        t = out["tests"][sel]
        print(f"  Overall P1: {t['overall_P1']['verdict']} | P1b_rem: {t['overall_P1b_rem']['verdict']} | "
              f"P1b_add: {t['overall_P1b_add']['verdict']} | P2a_rem(beh): {t['overall_P2a_rem']['behaviour_verdict']} | "
              f"P2b_add(beh): {t['overall_P2b_add']['behaviour_verdict']}")
        for tag in ("0.05", "0.10", "0.25"):
            b = t["per_budget"][tag]
            p1 = b["P1"]
            p0 = p1["pairs"][0]
            print(f"  [p={tag}] P1={p1['verdict']} ({p1['regime']}, lead {p0['lead']:+.3f} [{p0['low']:+.3f}, {p0['high']:+.3f}]) | "
                  f"S1={b['S1_one_shot']['verdict']} | S2={b['S2_one_shot']['verdict']}")
            print(f"           P1b_rem={b['P1b_rem']['verdict']} | P1b_add={b['P1b_add']['verdict']} | "
                  f"P2a_rem={b['P2a_rem']['verdict']} | P2b_add={b['P2b_add']['verdict']}")


if __name__ == "__main__":
    o = score_result(load_result(sys.argv[1]))
    show(o)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(o, indent=1))
