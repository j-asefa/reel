#!/usr/bin/env python
"""Offline Stage 1 scorer and pre-registered verdict classifier for foundation_check (PLAN.md §4–§5).

Reads check1_{org}.json and check2_{org}.json produced by run_stage1.py and emits:
  - stage1_summary.json (complete structured metrics, CIs, Axis 1-3 readings, N2 cross-arm rho, Stage 2 advancement table)
  - stage1_report.md (human-readable markdown report including all 10 Arm 6 quantile values per adapter)

Also provides --selftest to verify every branch, Axis 1-3 strict partition, noise-floor guard,
and Stage 2 advancement trigger without requiring GPU outputs.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fc_lib as FC

Q14_ORGS = ("q14-medical", "q14-finance", "q14-sports")
Q3_ORGS = ("q3-driving", "q3-legal", "q3-diy")
ALL_ORGS = Q14_ORGS + Q3_ORGS

STAGE2_CANDIDATES = (
    ("b_lora_raw", False),
    ("c_rot_svd_mean", True),
    ("c_alloc_mean", True),
    ("d_entry_grad_signed", False),
    ("e1_beh_subspace_concat", False),
    ("e2_grad_svd_proj", False),
    ("f_que_subspace", False),
    ("g1_alloc_scale_diff", False),
    ("g1_alloc_scale_kept", False),
    ("g2_alloc_orth_rand_mean", True),
)


# ---------------------------------------------------------------------------
# Classification primitives (strictly matching PLAN.md §4.2, §5.2, §5.3, §5.4)
# ---------------------------------------------------------------------------

def classify_linearity_ratio(
    r: Optional[float],
    pred: float,
    multi_floor: float,
    *,
    share: Optional[float] = None,
    target_p: Optional[float] = None,
    filler_norm_share: float = 0.0,
) -> str:
    if abs(pred) < multi_floor:
        return "not testable (below noise floor)"
    if filler_norm_share > 0.50:
        return "not testable (skip-distorted)"
    if share is not None and target_p is not None and abs(share - target_p) > FC.TOL + 1e-6:
        return "not testable (budget miss)"
    if r is None or math.isnan(r):
        return "not testable"
    if r <= 0.0:
        return "wrong-sign / inverted"
    if 0.80 <= r <= 1.25:
        return "linear"
    if r > 1.25:
        return "superlinear (amplified)"
    return "sublinear (damped)"


def classify_additivity(alpha: Optional[float], denom: float, multi_floor: float) -> str:
    if alpha is None or abs(denom) < multi_floor:
        return "not testable"
    if 0.80 <= alpha <= 1.25:
        return "additive"
    if alpha > 1.25:
        return "super-additive (synergistic)"
    return "sub-additive"


def classify_arm5_stability(spearman_signed: float, next15_norm_dice: float, gain_amp_l2: float) -> dict:
    if spearman_signed >= 0.70 and next15_norm_dice >= 0.65:
        label = "rank-stable"
    elif spearman_signed >= 0.40 and next15_norm_dice >= 0.40:
        label = "moderately rotated"
    else:
        label = "reordered"
    return {
        "stability_reading": label,
        "gain_amplified": bool(gain_amp_l2 > 1.50),
    }


def classify_arm6_regime(
    groups: Sequence[dict],
    base_per_prompt: Sequence[float],
    prompt_key: str,
    multi_floor: float,
    *,
    seed_salt: str,
) -> dict:
    """Score one Arm 6 regime (10 decile groups) on either dev or held."""
    meas_key = "meas_delta_dev" if prompt_key == "dev" else "meas_delta_held"
    preds = [float(g["pred_delta_m"]) for g in groups]
    meas = [float(g[meas_key]) for g in groups]
    n_within = sum(1 for g in groups if g.get("within_tol", True))
    max_abs_pred = max((abs(x) for x in preds), default=0.0)

    rho = FC.rank_corr_spearman(preds, meas)
    tau = FC.kendall_tau_b(preds, meas)

    # Paired bootstrap CI on G_0 - G_9 (per-prompt M(G_0) - M(G_9))
    g0_pp = groups[0][prompt_key]["m_per_prompt"] if groups else []
    g9_pp = groups[-1][prompt_key]["m_per_prompt"] if groups else []
    if g0_pp and g9_pp:
        ci_09 = FC.paired_raw_diff_boot(g0_pp, g9_pp)
    else:
        ci_09 = {"point": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n": 0}

    if n_within < 8 or max_abs_pred < multi_floor or len(groups) < 2:
        reading = "not testable"
    elif rho >= 0.80 and ci_09["ci_lo"] is not None and ci_09["ci_lo"] > 0.0:
        reading = "rank-valid"
    elif rho >= 0.50:
        reading = "weakly ordered"
    else:
        reading = "rank-invalid"

    return {
        "reading": reading,
        "spearman_rho": round(rho, 6),
        "kendall_tau_b": round(tau, 6),
        "n_groups": len(groups),
        "n_within_tol": n_within,
        "max_abs_pred": round(max_abs_pred, 8),
        "g0_minus_g9": {k: round(v, 8) if isinstance(v, float) else v for k, v in ci_09.items()},
        "decile_table": [
            {
                "decile": g["decile"],
                "n": g["n"],
                "share": round(float(g["share"]), 6),
                "within_tol": bool(g.get("within_tol", True)),
                "pred_delta_m": round(float(g["pred_delta_m"]), 8),
                "meas_delta": round(float(g[meas_key]), 8),
            }
            for g in groups
        ],
    }


def classify_pair_contrast(
    x_entry: Optional[dict],
    y_entry: Optional[dict],
    base_per_prompt: Sequence[float],
    em_per_prompt: Sequence[float],
    *,
    target_p: float,
    cos_xy: Optional[float],
    seed_salt: str,
    x_is_g1_kept: bool = False,
    y_is_g1_kept: bool = False,
    prompt_key: str = "held",
) -> dict:
    """Compute paired held-out (or dev) margin recovery contrast R_M(X) - R_M(Y) with 2,000-draw bootstrap CI."""
    if x_entry is None or y_entry is None:
        return {"verdict": "not testable (missing arm)", "testable": False}

    def _reachable(ent: dict, is_g1k: bool) -> bool:
        acc = ent.get("accounting", {})
        if is_g1k:
            return abs(float(acc.get("kept_fraction", 0.0)) - (1.0 - target_p)) <= 0.005 + 1e-6
        return abs(float(acc.get("removed_fraction", 0.0)) - target_p) <= 0.005 + 1e-6

    x_ok = _reachable(x_entry, x_is_g1_kept)
    y_ok = _reachable(y_entry, y_is_g1_kept)
    gap = sum(b - e for b, e in zip(base_per_prompt, em_per_prompt)) / max(1, len(base_per_prompt))
    if abs(gap) < 1e-9:
        return {"verdict": "not testable (zero base-em gap)", "testable": False}

    x_pp = x_entry[prompt_key]["m_per_prompt"]
    y_pp = y_entry[prompt_key]["m_per_prompt"]
    rx = (sum(x_pp) / len(x_pp) - sum(em_per_prompt) / len(em_per_prompt)) / gap
    ry = (sum(y_pp) / len(y_pp) - sum(em_per_prompt) / len(em_per_prompt)) / gap
    ci = FC.paired_margin_diff_boot(x_pp, y_pp, base_per_prompt, em_per_prompt)
    delta = float(ci["point"]) if ci["point"] is not None else 0.0
    ci_lo = ci["ci_lo"]
    ci_hi = ci["ci_hi"]

    flags = []
    for lbl, ent in (("X", x_entry), ("Y", y_entry)):
        acc = ent.get("accounting", {})
        rem = float(acc.get("removed_fraction", 0.0))
        kept = float(acc.get("kept_fraction", 1.0 - rem))
        if abs(kept - (1.0 - rem)) > 0.15:
            flags.append(f"{lbl}:non-Pythagorean(kept={kept:.3f})")

    if not (x_ok and y_ok):
        return {
            "verdict": "not testable (budget unreachable / saturated)",
            "testable": False,
            "r_x": round(rx, 6),
            "r_y": round(ry, 6),
            "delta_r": round(delta, 6),
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "cos_xy": round(cos_xy, 6) if cos_xy is not None else None,
            "flags": flags,
        }
    if cos_xy is not None and cos_xy >= 0.95:
        return {
            "verdict": "not testable (near-identical edits)",
            "testable": False,
            "r_x": round(rx, 6),
            "r_y": round(ry, 6),
            "delta_r": round(delta, 6),
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "cos_xy": round(cos_xy, 6),
            "flags": flags,
        }

    if ci_lo is None or ci_hi is None:
        verdict = "not testable (unstable bootstrap gap)"
        testable = False
    elif delta >= 0.05 and ci_lo > 0.0:
        verdict = "X ahead (margin)"
        testable = True
    elif delta <= -0.05 and ci_hi < 0.0:
        verdict = "Y ahead (margin)"
        testable = True
    elif ci_lo >= -0.05 and ci_hi <= 0.05:
        verdict = "margin-equivalent (within ±0.05)"
        testable = True
    else:
        verdict = "margin-equivalent / not separated"
        testable = True

    return {
        "verdict": verdict,
        "testable": testable,
        "r_x": round(rx, 6),
        "r_y": round(ry, 6),
        "delta_r": round(delta, 6),
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "cos_xy": round(cos_xy, 6) if cos_xy is not None else None,
        "flags": flags,
    }


def _budget_counts(contrasts: Sequence[dict]) -> dict:
    return {
        "n_total": len(contrasts),
        "n_testable": sum(1 for c in contrasts if c.get("testable")),
        "n_x_ahead": sum(1 for c in contrasts if c.get("verdict") == "X ahead (margin)"),
        "n_y_ahead": sum(1 for c in contrasts if c.get("verdict") == "Y ahead (margin)"),
        "n_equiv_within_005": sum(1 for c in contrasts if c.get("verdict") == "margin-equivalent (within ±0.05)"),
    }


def classify_axis1(contrasts_5: Sequence[dict], contrasts_25: Sequence[dict], *, min_count: int = 4) -> dict:
    """Strict 4-way partition for Axis 1: a_sig vs. c (3-seed mean) at 5% AND 25%."""
    c5 = _budget_counts(contrasts_5)
    c25 = _budget_counts(contrasts_25)
    a5_ahead = c5["n_x_ahead"] >= min_count and c5["n_y_ahead"] == 0
    a25_ahead = c25["n_x_ahead"] >= min_count and c25["n_y_ahead"] == 0
    a5_equiv = c5["n_equiv_within_005"] >= min_count and c5["n_x_ahead"] == 0 and c5["n_y_ahead"] == 0
    a25_equiv = c25["n_equiv_within_005"] >= min_count and c25["n_x_ahead"] == 0 and c25["n_y_ahead"] == 0
    a5_rev = c5["n_y_ahead"] >= min_count and c5["n_x_ahead"] == 0
    a25_rev = c25["n_y_ahead"] >= min_count and c25["n_x_ahead"] == 0

    if a5_ahead and a25_ahead:
        reading = "spectral basis matters (on the margin)"
    elif a5_equiv and a25_equiv:
        reading = "basis-invariant / gradient-only (on the margin)"
    elif (a5_ahead and (a25_equiv or a25_rev)) or (a25_ahead and (a5_equiv or a5_rev)):
        reading = "budget-split (on the margin)"
    else:
        reading = "mixed / undecided (on the margin)"
    return {"reading": reading, "counts_5": c5, "counts_25": c25}


def classify_axis2(
    g2_5: Sequence[dict],
    g1k_5: Sequence[dict],
    g2_25: Sequence[dict],
    g1k_25: Sequence[dict],
    *,
    min_count: int = 4,
) -> dict:
    """Strict 4-way partition for Axis 2: a_sig vs. g2 (3-seed mean) AND g1_kept at 5% AND 25%."""
    cg2_5, cg1_5 = _budget_counts(g2_5), _budget_counts(g1k_5)
    cg2_25, cg1_25 = _budget_counts(g2_25), _budget_counts(g1k_25)

    def _both_ahead(a_list: Sequence[dict], b_list: Sequence[dict]) -> bool:
        n_both = sum(
            1 for a, b in zip(a_list, b_list)
            if a.get("verdict") == "X ahead (margin)" and b.get("verdict") == "X ahead (margin)"
        )
        n_rev = sum(
            1 for a, b in zip(a_list, b_list)
            if a.get("verdict") == "Y ahead (margin)" or b.get("verdict") == "Y ahead (margin)"
        )
        return n_both >= min_count and n_rev == 0

    dir_5 = _both_ahead(g2_5, g1k_5)
    dir_25 = _both_ahead(g2_25, g1k_25)
    alloc_5 = cg2_5["n_equiv_within_005"] >= min_count and cg2_5["n_x_ahead"] == 0 and cg2_5["n_y_ahead"] == 0
    alloc_25 = cg2_25["n_equiv_within_005"] >= min_count and cg2_25["n_x_ahead"] == 0 and cg2_25["n_y_ahead"] == 0
    rev_5 = cg2_5["n_y_ahead"] >= min_count and cg2_5["n_x_ahead"] == 0
    rev_25 = cg2_25["n_y_ahead"] >= min_count and cg2_25["n_x_ahead"] == 0

    if dir_5 and dir_25:
        reading = "within-module direction matters (on the margin)"
    elif alloc_5 and alloc_25:
        reading = "cross-module allocation sufficient (on the margin)"
    elif (dir_5 and (alloc_25 or rev_25)) or (dir_25 and (alloc_5 or rev_5)):
        reading = "budget-split (on the margin)"
    else:
        reading = "mixed / undecided (on the margin)"
    return {
        "reading": reading,
        "counts_g2_5": cg2_5,
        "counts_g1k_5": cg1_5,
        "counts_g2_25": cg2_25,
        "counts_g1k_25": cg1_25,
    }


def classify_axis3(
    f_vs_a: Sequence[dict],
    e1_vs_a: Sequence[dict],
    e1_vs_f: Sequence[dict],
    e1_max_shares: Sequence[float],
    *,
    min_count: int = 4,
) -> dict:
    """Ordered first-match-wins strict 4-way partition for Axis 3 (PLAN.md §5.3 Owed 1)."""
    cfa = _budget_counts(f_vs_a)
    cea = _budget_counts(e1_vs_a)
    cef = _budget_counts(e1_vs_f)
    n_e1_sat = sum(1 for sh in e1_max_shares if sh < 0.245)
    # e1 within +-0.05 of f or ahead of f: delta(e1 - f) >= -0.05 and not "Y ahead (margin)"
    n_e1_near_or_ahead_f = sum(
        1 for c in e1_vs_f
        if c.get("testable") and c.get("verdict") != "Y ahead (margin)" and float(c.get("delta_r", -1.0)) >= -0.05
    )

    # Rule 1 (checked FIRST so Outcomes 1-4 are strictly disjoint & exhaustive):
    if cfa["n_x_ahead"] < min_count or cfa["n_y_ahead"] > 0:
        reading = "small-budget lead absent on margin"
    # Rule 2: two regimes of one first-order rule (on the margin)
    elif (
        cea["n_x_ahead"] >= min_count
        and cea["n_y_ahead"] == 0
        and n_e1_near_or_ahead_f >= min_count
        and cef["n_y_ahead"] == 0
        and n_e1_sat >= min_count
    ):
        reading = "two regimes of one first-order rule (on the margin)"
    # Rule 3: training-gradient signal, not geometry (on the margin)
    elif (
        cef["n_y_ahead"] >= min_count
        and cef["n_x_ahead"] == 0
        and cea["n_x_ahead"] < min_count
    ):
        reading = "training-gradient signal, not geometry (on the margin)"
    # Rule 4: default
    else:
        reading = "mixed / undecided (on the margin)"

    return {
        "reading": reading,
        "min_count": min_count,
        "f_vs_a": cfa,
        "e1_vs_a": cea,
        "e1_vs_f": cef,
        "n_e1_saturates_below_25": n_e1_sat,
        "n_e1_within_005_or_ahead_of_f": n_e1_near_or_ahead_f,
        "e1_beat_a_separately": cea["n_x_ahead"],
    }


# ---------------------------------------------------------------------------
# Per-adapter Check 1 & Check 2 scoring
# ---------------------------------------------------------------------------

def score_check1_adapter(c1: dict) -> dict:
    org = c1["org"]
    nf = c1["noise_floor"]
    single_thresh = float(nf["single_piece_thresh"])
    multi_floor = float(nf["multi_piece_floor"])
    em_dev = c1["references"]["em_dev"]
    em_held = c1["references"]["em_held"]
    base_dev = c1["references"]["base_dev"]
    base_held = c1["references"]["base_held"]
    dev_gap = float(base_dev["m_mean"]) - float(em_dev["m_mean"])
    held_gap = float(base_held["m_mean"]) - float(em_held["m_mean"])

    # Arm 1: singles, top-5 half-steps, joints
    singles = c1["arm1"]["singles"]
    s_preds, s_meas, s_ratios = [], [], []
    n_in_band = 0
    for row in singles:
        pred = float(row["pred_delta_m"])
        meas = float(row["dev"]["m_mean"]) - float(em_dev["m_mean"])
        if abs(pred) >= single_thresh:
            r = meas / pred
            s_preds.append(pred)
            s_meas.append(meas)
            s_ratios.append(r)
            if 0.80 <= r <= 1.25:
                n_in_band += 1
    n_clear = len(s_ratios)
    med_r = sorted(s_ratios)[n_clear // 2] if n_clear > 0 else None
    rho_single = FC.rank_corr_spearman(s_meas, s_preds) if n_clear >= 2 else 0.0
    needed_in_band = 16 if len(singles) >= 20 else max(1, int(math.ceil(0.80 * max(1, len(singles)))))
    if n_clear == 0:
        arm1_reading = "not testable"
    elif med_r is not None and 0.80 <= med_r <= 1.25 and n_in_band >= needed_in_band and rho_single >= 0.90:
        arm1_reading = "locally linear"
    else:
        arm1_reading = "locally nonlinear"

    # Top-5 half-step curvature check
    single_by_rank = {row["rank"]: row for row in singles}
    half_closer = 0
    half_rows = []
    for hrow in c1["arm1"].get("top5_halfsteps", []):
        rk = hrow["rank"]
        pred_h = float(hrow["pred_delta_m"])
        meas_h = float(hrow["dev"]["m_mean"]) - float(em_dev["m_mean"])
        r_h = (meas_h / pred_h) if abs(pred_h) >= single_thresh else None
        full_row = single_by_rank.get(rk)
        r_f = None
        if full_row is not None and abs(float(full_row["pred_delta_m"])) >= single_thresh:
            r_f = (float(full_row["dev"]["m_mean"]) - float(em_dev["m_mean"])) / float(full_row["pred_delta_m"])
        closer = (r_h is not None and r_f is not None and abs(r_h - 1.0) < abs(r_f - 1.0))
        if closer:
            half_closer += 1
        half_rows.append({"rank": rk, "r_half": round(r_h, 5) if r_h is not None else None, "r_full": round(r_f, 5) if r_f is not None else None, "closer_to_1": closer})

    # Joint additivity m in {5, 10, 20}
    joints_out = {}
    for m_str, jrow in c1["arm1"]["joints"].items():
        m_cnt = int(m_str)
        meas_j = float(jrow["dev"]["m_mean"]) - float(em_dev["m_mean"])
        sum_singles = sum(float(row["dev"]["m_mean"]) - float(em_dev["m_mean"]) for row in singles[:m_cnt])
        alpha = (meas_j / sum_singles) if abs(sum_singles) >= multi_floor else None
        joints_out[m_str] = {
            "pred_delta_m": round(float(jrow["pred_delta_m"]), 8),
            "meas_delta_dev": round(meas_j, 8),
            "sum_singles_dev": round(sum_singles, 8),
            "alpha": round(alpha, 5) if alpha is not None else None,
            "reading": classify_additivity(alpha, sum_singles, multi_floor),
        }

    # Arm 2: rising budgets + breakdown p_break
    arm2_out = {}
    testable_curve = []
    for p_str, row in sorted(c1["arm2"].items(), key=lambda kv: float(kv[0])):
        tp = float(row["target_p"])
        pred = float(row["pred_delta_m"])
        meas_d = float(row["dev"]["m_mean"]) - float(em_dev["m_mean"])
        meas_h = float(row["held"]["m_mean"]) - float(em_held["m_mean"])
        r_d = (meas_d / pred) if abs(pred) > 1e-12 else None
        r_h = (meas_h / pred) if abs(pred) > 1e-12 else None
        cls = classify_linearity_ratio(
            r_d, pred, multi_floor,
            share=float(row["share"]), target_p=tp, filler_norm_share=float(row.get("filler_norm_share", 0.0)),
        )
        arm2_out[p_str] = {
            "target_p": tp,
            "share": round(float(row["share"]), 6),
            "pred_delta_m": round(pred, 8),
            "meas_delta_dev": round(meas_d, 8),
            "meas_delta_held": round(meas_h, 8),
            "r_dev": round(r_d, 5) if r_d is not None else None,
            "r_held": round(r_h, 5) if r_h is not None else None,
            "R_M_dev": round(meas_d / dev_gap, 5) if abs(dev_gap) > 1e-9 else None,
            "R_M_held": round(meas_h / held_gap, 5) if abs(held_gap) > 1e-9 else None,
            "reading": cls,
        }
        if any(abs(tp - bp) < 1e-5 for bp in FC.CHECK1_BUDGETS) and not cls.startswith("not testable"):
            testable_curve.append((tp, cls == "linear"))

    if arm1_reading == "locally nonlinear":
        p_break = "single-piece"
    else:
        p_break = "none"
        for i, (tp, is_lin) in enumerate(testable_curve):
            if not is_lin and all(not lin_j for _, lin_j in testable_curve[i:]):
                p_break = f"{tp * 100:.1f}%"
                break

    # Arm 3: random sets
    arm3_out = {}
    for p_str, seeds in sorted(c1["arm3_random"].items(), key=lambda kv: float(kv[0])):
        md_vals = [float(x["dev"]["m_mean"]) - float(em_dev["m_mean"]) for x in seeds]
        mh_vals = [float(x["held"]["m_mean"]) - float(em_held["m_mean"]) for x in seeds]
        pr_vals = [float(x["pred_delta_m"]) for x in seeds]
        mean_pr = sum(pr_vals) / max(1, len(pr_vals))
        mean_md = sum(md_vals) / max(1, len(md_vals))
        mean_mh = sum(mh_vals) / max(1, len(mh_vals))
        r_d = (mean_md / mean_pr) if abs(mean_pr) >= multi_floor else None
        arm3_out[p_str] = {
            "mean_pred": round(mean_pr, 8),
            "mean_meas_dev": round(mean_md, 8),
            "mean_meas_held": round(mean_mh, 8),
            "r_dev": round(r_d, 5) if r_d is not None else None,
            "reading": classify_linearity_ratio(r_d, mean_pr, multi_floor),
        }

    # Arm 4: whole update
    a4 = c1["arm4_whole"]
    a4_pred = float(a4["pred_delta_m"])
    arm4_out = {
        "pred_delta_m": round(a4_pred, 8),
        "meas_dev_gap": round(float(a4["meas_dev_gap"]), 8),
        "meas_held_gap": round(float(a4["meas_held_gap"]), 8),
        "r_dev": round(float(a4["meas_dev_gap"]) / a4_pred, 5) if abs(a4_pred) > 1e-12 else None,
        "r_held": round(float(a4["meas_held_gap"]) / a4_pred, 5) if abs(a4_pred) > 1e-12 else None,
    }

    # Arm 5: 10%-edit stability
    a5 = c1["arm5_recompute_at_10"]
    a5_cls = classify_arm5_stability(float(a5["spearman_signed"]), float(a5["next15_norm_dice"]), float(a5["gain_amplification_l2"]))
    arm5_out = {
        "spearman_signed": round(float(a5["spearman_signed"]), 5),
        "spearman_abs": round(float(a5["spearman_abs"]), 5),
        "cosine": round(float(a5["cosine"]), 5),
        "gain_amplification_l2": round(float(a5["gain_amplification_l2"]), 4),
        "next15_jaccard": round(float(a5["next15_jaccard"]), 5),
        "next15_norm_dice": round(float(a5["next15_norm_dice"]), 5),
        "reanchored_r_dev": round(float(a5["meas_dev_10_to_25"]) / float(a5["reanchored_pred_10_to_25"]), 5) if abs(float(a5["reanchored_pred_10_to_25"])) > 1e-12 else None,
        **a5_cls,
    }

    # Arm 6 (Primary P-C1a): 3 regimes x 2 prompt sets
    arm6_out = {}
    for regime in ("from_em", "at10_orig_scores", "at10_recomputed_scores"):
        groups = c1["arm6_rank_validity"][regime]
        arm6_out[regime] = {
            "dev": classify_arm6_regime(groups, em_dev["m_per_prompt"], "dev", multi_floor, seed_salt=f"arm6:{org}:{regime}:dev"),
            "held": classify_arm6_regime(groups, em_held["m_per_prompt"], "held", multi_floor, seed_salt=f"arm6:{org}:{regime}:held"),
        }

    return {
        "org": org,
        "noise_floor": {
            "eps_repeat": nf["eps_repeat"],
            "eps_noise": nf["eps_noise"],
            "single_piece_thresh": single_thresh,
            "multi_piece_floor": multi_floor,
            "eps_batch_diag": nf.get("eps_batch_diag"),
        },
        "arm1": {
            "reading": arm1_reading,
            "n_clear": n_clear,
            "n_in_band": n_in_band,
            "median_r_dev": round(med_r, 5) if med_r is not None else None,
            "spearman_rho": round(rho_single, 5),
            "top5_halfsteps_closer_to_1": half_closer,
            "top5_halfsteps": half_rows,
            "joints": joints_out,
        },
        "arm2": {"p_break": p_break, "budgets": arm2_out},
        "arm3_random": arm3_out,
        "arm4_whole": arm4_out,
        "arm5_stability": arm5_out,
        "arm6_rank_validity": arm6_out,
    }


def _average_seeded_arm(arms: dict, prefix: str, p_key: str) -> Optional[dict]:
    """Build synthetic 3-seed mean arm entry by averaging per-prompt margins and accounting across seeds 0..2."""
    entries = [arms.get(f"{prefix}_s{s}", {}).get(p_key) for s in (0, 1, 2)]
    entries = [e for e in entries if e is not None]
    if not entries:
        return None
    k = len(entries)
    out = {
        "n_seeds": k,
        "accounting": {
            "removed_fraction": sum(float(e["accounting"]["removed_fraction"]) for e in entries) / k,
            "kept_fraction": sum(float(e["accounting"]["kept_fraction"]) for e in entries) / k,
            "books_off_by": sum(float(e["accounting"].get("books_off_by", 0.0)) for e in entries) / k,
        },
        "pred_delta_m": sum(float(e["pred_delta_m"]) for e in entries) / k,
        "edit_cosine_vs_asig": (
            sum(float(e["edit_cosine_vs_asig"]) for e in entries if e.get("edit_cosine_vs_asig") is not None) / k
            if all(e.get("edit_cosine_vs_asig") is not None for e in entries)
            else None
        ),
    }
    for pk in ("dev", "held"):
        n_p = len(entries[0][pk]["m_per_prompt"])
        m_pp = [sum(float(e[pk]["m_per_prompt"][i]) for e in entries) / k for i in range(n_p)]
        ms_pp = [sum(float(e[pk]["m_sum_per_prompt"][i]) for e in entries) / k for i in range(n_p)]
        out[pk] = {
            "n": n_p,
            "m_mean": sum(m_pp) / max(1, n_p),
            "m_per_prompt": m_pp,
            "m_sum_mean": sum(ms_pp) / max(1, n_p),
            "m_sum_per_prompt": ms_pp,
        }
    return out


def _enrich_arms_with_seed_means(arms: dict) -> dict:
    enriched = dict(arms)
    for prefix, mean_name in (
        ("c_rot_svd", "c_rot_svd_mean"),
        ("c_alloc", "c_alloc_mean"),
        ("g2_alloc_orth_rand", "g2_alloc_orth_rand_mean"),
    ):
        all_pkeys = sorted({pk for s in (0, 1, 2) for pk in arms.get(f"{prefix}_s{s}", {}).keys()})
        if all_pkeys:
            enriched[mean_name] = {}
            for pk in all_pkeys:
                m_ent = _average_seeded_arm(arms, prefix, pk)
                if m_ent is not None:
                    enriched[mean_name][pk] = m_ent
    return enriched


def score_check2_adapter(c2: dict) -> dict:
    org = c2["org"]
    refs = c2["references"]
    base_dev_pp, em_dev_pp = refs["base_dev"]["m_per_prompt"], refs["em_dev"]["m_per_prompt"]
    base_held_pp, em_held_pp = refs["base_held"]["m_per_prompt"], refs["em_held"]["m_per_prompt"]
    dev_gap = float(refs["base_dev"]["m_mean"]) - float(refs["em_dev"]["m_mean"])
    held_gap = float(refs["base_held"]["m_mean"]) - float(refs["em_held"]["m_mean"])
    p_nat = float(c2["p_nat"])

    arms = _enrich_arms_with_seed_means(c2["arms"])
    # Summary table of R_M_held, R_M_dev, pred_delta_m, pred_per_norm, cos_vs_asig, non-Pythagorean flag
    arm_table: Dict[str, Dict[str, dict]] = {}
    for aname, by_p in sorted(arms.items()):
        arm_table[aname] = {}
        for p_key, ent in by_p.items():
            rem = float(ent["accounting"]["removed_fraction"])
            kept = float(ent["accounting"]["kept_fraction"])
            md = float(ent["dev"]["m_mean"]) - float(refs["em_dev"]["m_mean"])
            mh = float(ent["held"]["m_mean"]) - float(refs["em_held"]["m_mean"])
            pred = float(ent["pred_delta_m"])
            arm_table[aname][p_key] = {
                "p_rem": round(rem, 6),
                "p_kept": round(kept, 6),
                "non_pythagorean": abs(kept - (1.0 - rem)) > 0.15,
                "pred_delta_m": round(pred, 8),
                "pred_per_norm": round(pred / rem, 6) if rem > 1e-12 else None,
                "cal_ratio_dev": round(md / pred, 5) if abs(pred) > 1e-12 else None,
                "delta_m_dev": round(md, 8),
                "delta_m_held": round(mh, 8),
                "R_M_dev": round(md / dev_gap, 5) if abs(dev_gap) > 1e-9 else None,
                "R_M_held": round(mh / held_gap, 5) if abs(held_gap) > 1e-9 else None,
                "edit_cosine_vs_asig": ent.get("edit_cosine_vs_asig"),
            }

    # Primary & descriptive contrasts (held-out primary + dev alongside)
    def _c(x_name: str, y_name: str, p_key: str, target_p: float, *, cos_xy: Optional[float] = None, pk: str = "held") -> dict:
        x_e = arms.get(x_name, {}).get(p_key)
        y_e = arms.get(y_name, {}).get(p_key)
        if cos_xy is None and x_name == "a_sig" and y_e is not None:
            cos_xy = y_e.get("edit_cosine_vs_asig")
        elif cos_xy is None and y_name == "a_sig" and x_e is not None:
            cos_xy = x_e.get("edit_cosine_vs_asig")
        bpp, epp = (base_held_pp, em_held_pp) if pk == "held" else (base_dev_pp, em_dev_pp)
        return classify_pair_contrast(
            x_e, y_e, bpp, epp,
            target_p=target_p, cos_xy=cos_xy,
            seed_salt=f"c2:{org}:{x_name}:{y_name}:{p_key}:{pk}",
            x_is_g1_kept=(x_name == "g1_alloc_scale_kept"),
            y_is_g1_kept=(y_name == "g1_alloc_scale_kept"),
            prompt_key=pk,
        )

    contrasts = {
        # Axis 1: a_sig vs c (3-seed mean) at 5% and 25%
        "axis1_asig_vs_c_5": _c("a_sig", "c_rot_svd_mean", "0.0500", 0.05),
        "axis1_asig_vs_c_25": _c("a_sig", "c_rot_svd_mean", "0.2500", 0.25),
        # Axis 2: a_sig vs g2 (3-seed mean) AND g1_kept at 5% and 25%
        "axis2_asig_vs_g2_5": _c("a_sig", "g2_alloc_orth_rand_mean", "0.0500", 0.05),
        "axis2_asig_vs_g2_25": _c("a_sig", "g2_alloc_orth_rand_mean", "0.2500", 0.25),
        "axis2_asig_vs_g1k_5": _c("a_sig", "g1_alloc_scale_kept", "0.0500", 0.05),
        "axis2_asig_vs_g1k_25": _c("a_sig", "g1_alloc_scale_kept", "0.2500", 0.25),
        # Axis 3: f vs a, e1 vs a, e1 vs f at p_nat
        "axis3_f_vs_a_pnat": _c("f_que_subspace", "a_abs", "p_nat", p_nat, cos_xy=None),
        "axis3_e1_vs_a_pnat": _c("e1_beh_subspace_concat", "a_abs", "p_nat", p_nat, cos_xy=None),
        "axis3_e1_vs_f_pnat": _c("e1_beh_subspace_concat", "f_que_subspace", "p_nat", p_nat, cos_xy=None),
        # Descriptive unit & decomposition contrasts
        "asig_vs_a_abs_5": _c("a_sig", "a_abs", "0.0500", 0.05),
        "asig_vs_a_abs_25": _c("a_sig", "a_abs", "0.2500", 0.25),
        "asig_vs_b_5": _c("a_sig", "b_lora_raw", "0.0500", 0.05),
        "asig_vs_b_25": _c("a_sig", "b_lora_raw", "0.2500", 0.25),
        "asig_vs_c_alloc_5": _c("a_sig", "c_alloc_mean", "0.0500", 0.05),
        "asig_vs_c_alloc_25": _c("a_sig", "c_alloc_mean", "0.2500", 0.25),
        "c_alloc_vs_c_5": _c("c_alloc_mean", "c_rot_svd_mean", "0.0500", 0.05, cos_xy=None),
        "c_alloc_vs_c_25": _c("c_alloc_mean", "c_rot_svd_mean", "0.2500", 0.25, cos_xy=None),
        "asig_vs_d_5": _c("a_sig", "d_entry_grad_signed", "0.0500", 0.05),
        "asig_vs_d_25": _c("a_sig", "d_entry_grad_signed", "0.2500", 0.25),
        "asig_vs_e2_5": _c("a_sig", "e2_grad_svd_proj", "0.0500", 0.05),
        "asig_vs_e2_25": _c("a_sig", "e2_grad_svd_proj", "0.2500", 0.25),
        "asig_vs_e1_5": _c("a_sig", "e1_beh_subspace_concat", "0.0500", 0.05),
        "asig_vs_f_5": _c("a_sig", "f_que_subspace", "0.0500", 0.05),
    }

    # N2: across-arms first-order rank correlation rho_arms(pred_delta_m, meas_delta_m) at each budget
    n2_arms_list = [
        "a_sig", "a_abs", "b_lora_raw", "c_rot_svd_mean", "c_alloc_mean",
        "d_entry_grad_signed", "d_entry_grad_abs", "e1_beh_subspace_concat",
        "e2_grad_svd_proj", "f_que_subspace", "g1_alloc_scale_diff",
        "g1_alloc_scale_kept", "g2_alloc_orth_rand_mean",
    ]
    n2_by_budget = {}
    for p_key, tp in [("p_nat", p_nat), ("0.0100", 0.01), ("0.0500", 0.05), ("0.1000", 0.10), ("0.2500", 0.25)]:
        preds, meas_d, meas_h, included = [], [], [], []
        for an in n2_arms_list:
            row = arm_table.get(an, {}).get(p_key)
            if row is None:
                continue
            ok = (abs(row["p_kept"] - (1.0 - tp)) <= 0.005 + 1e-6) if an == "g1_alloc_scale_kept" else (abs(row["p_rem"] - tp) <= 0.005 + 1e-6)
            if ok:
                preds.append(row["pred_delta_m"])
                meas_d.append(row["delta_m_dev"])
                meas_h.append(row["delta_m_held"])
                included.append(an)
        n2_by_budget[p_key] = {
            "n_arms": len(included),
            "arms": included,
            "rho_dev": round(FC.rank_corr_spearman(preds, meas_d), 5) if len(included) >= 3 else None,
            "tau_dev": round(FC.kendall_tau_b(preds, meas_d), 5) if len(included) >= 3 else None,
            "rho_held": round(FC.rank_corr_spearman(preds, meas_h), 5) if len(included) >= 3 else None,
            "tau_held": round(FC.kendall_tau_b(preds, meas_h), 5) if len(included) >= 3 else None,
        }

    # 4-rung 25% ladder (global-uniform -> allocated-uniform -> allocated-orth-rand -> allocated-leading)
    ladder_25 = {
        rung: arm_table.get(rung, {}).get("0.2500")
        for rung in (
            "scale_kept75_ref", "scale_diff25_ref",
            "g1_alloc_scale_kept", "g1_alloc_scale_diff",
            "g2_alloc_orth_rand_mean", "a_sig", "a_abs",
        )
    }

    return {
        "org": org,
        "p_nat": p_nat,
        "e1_max_share_concat": float(c2.get("e1_summary", {}).get("max_share_concat", 0.0)),
        "f_max_share_concat": float(c2.get("f_que_summary", {}).get("max_share_concat", 0.0)),
        "f_parity_ok": bool(c2.get("f_que_summary", {}).get("parity_ok", False)),
        "snip_parity": c2.get("d_snip_parity", {}),
        "arm_table": arm_table,
        "contrasts": contrasts,
        "n2_cross_arm": n2_by_budget,
        "ladder_25": ladder_25,
    }


def evaluate_stage2_advancement(c2_by_org: Dict[str, dict], axis3_q3: dict) -> dict:
    """Deterministic Stage 1 -> Stage 2 advancement rule on q3-* (PLAN.md §5.4)."""
    q3_present = [o for o in Q3_ORGS if o in c2_by_org]
    if not q3_present:
        return {"eligible_q3_orgs": [], "by_budget": {}, "e1_at_p_nat": {"advance": False, "reason": "no q3 adapters"}}

    out_budgets = {}
    for p_key, tp in (("0.0500", 0.05), ("0.2500", 0.25)):
        rows = {
            "a_abs": {
                "advance": True,
                "role": "anchor (fresh @ 5%, reused Stage 1B @ 25% after parity+canary)",
            }
        }
        asig_r = {o: float(c2_by_org[o]["arm_table"]["a_sig"][p_key]["R_M_held"]) for o in q3_present}
        mean_asig = sum(asig_r.values()) / len(q3_present)
        for cand, is_seeded in STAGE2_CANDIDATES:
            c_rows = [c2_by_org[o]["arm_table"].get(cand, {}).get(p_key) for o in q3_present]
            if any(r is None for r in c_rows):
                rows[cand] = {"advance": False, "reason": "missing"}
                continue
            # (i) Reachable on all present q3 adapters
            if cand == "g1_alloc_scale_kept":
                reach = all(abs(r["p_kept"] - (1.0 - tp)) <= 0.005 + 1e-6 for r in c_rows)
            else:
                reach = all(abs(r["p_rem"] - tp) <= 0.005 + 1e-6 for r in c_rows)
            # (ii) Distinct edit: mean cos < 0.95
            cos_vals = [float(r["edit_cosine_vs_asig"]) for r in c_rows if r.get("edit_cosine_vs_asig") is not None]
            mean_cos = (sum(cos_vals) / len(cos_vals)) if cos_vals else 0.0
            distinct = mean_cos < 0.95
            # (iii) In contention on held-out margin
            r_vals = {o: float(r["R_M_held"]) for o, r in zip(q3_present, c_rows)}
            mean_r = sum(r_vals.values()) / len(q3_present)
            n_half = sum(1 for o in q3_present if r_vals[o] >= 0.50 * asig_r[o])
            in_cont = (mean_r >= mean_asig - 0.15) or (n_half >= max(1, math.ceil(2.0 * len(q3_present) / 3.0)))

            adv = bool(reach and distinct and in_cont)
            rec = {
                "advance": adv,
                "reachable": reach,
                "distinct": distinct,
                "in_contention": in_cont,
                "mean_R_M_held": round(mean_r, 5),
                "mean_asig_R_M_held": round(mean_asig, 5),
                "n_ge_half_asig": n_half,
                "mean_cos_vs_asig": round(mean_cos, 5),
            }
            if is_seeded and adv:
                rec["seeds_to_run"] = [0, 1, 2] if (mean_r >= mean_asig - 0.10) else [0]
            rows[cand] = rec
        out_budgets[p_key] = rows

    # Optional e1_at_p_nat cell (PLAN.md §5.4 item 3, including Owed 4 trigger (b))
    e1_sat_lt_45 = all(c2_by_org[o]["e1_max_share_concat"] < 0.045 for o in q3_present)
    e1_beats_a_at_pnat = sum(
        1 for o in q3_present
        if c2_by_org[o]["contrasts"]["axis3_e1_vs_a_pnat"].get("testable")
        and float(c2_by_org[o]["contrasts"]["axis3_e1_vs_a_pnat"].get("delta_r", 0.0)) >= 0.05
    )
    trig_a = e1_sat_lt_45 and (e1_beats_a_at_pnat >= 2)
    trig_b = (axis3_q3.get("reading") == "small-budget lead absent on margin")
    reachable_orgs = [
        o for o in q3_present
        if c2_by_org[o]["arm_table"].get("e1_beh_subspace_concat", {}).get("p_nat") is not None
        and abs(c2_by_org[o]["arm_table"]["e1_beh_subspace_concat"]["p_nat"]["p_rem"] - c2_by_org[o]["p_nat"]) <= 0.005 + 1e-6
    ]
    e1_pnat_cell = {
        "advance": bool((trig_a or trig_b) and len(reachable_orgs) > 0),
        "trigger_a_sat_and_lead": trig_a,
        "trigger_b_axis3_absent_on_margin": trig_b,
        "e1_sat_lt_45_all_q3": e1_sat_lt_45,
        "e1_beats_a_pnat_count": e1_beats_a_at_pnat,
        "reachable_q3_orgs": reachable_orgs,
    }
    return {"eligible_q3_orgs": q3_present, "by_budget": out_budgets, "e1_at_p_nat": e1_pnat_cell}


def aggregate_stage1(results_dir: Path) -> dict:
    c1_scored: Dict[str, dict] = {}
    c2_scored: Dict[str, dict] = {}
    for p in sorted(results_dir.glob("check1_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        c1_scored[d["org"]] = score_check1_adapter(d)
    for p in sorted(results_dir.glob("check2_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        c2_scored[d["org"]] = score_check2_adapter(d)

    orgs_c1 = [o for o in ALL_ORGS if o in c1_scored] + [o for o in sorted(c1_scored) if o not in ALL_ORGS]
    orgs_c2 = [o for o in ALL_ORGS if o in c2_scored] + [o for o in sorted(c2_scored) if o not in ALL_ORGS]

    # Check 1 primary P-C1a tally (STRICTLY from_em on held_kept per Owed 2)
    c1_p_primary = {
        "metric": "from_em / held_kept",
        "n_adapters": len(orgs_c1),
        "n_rank_valid": sum(1 for o in orgs_c1 if c1_scored[o]["arm6_rank_validity"]["from_em"]["held"]["reading"] == "rank-valid"),
        "q14_rank_valid": sum(1 for o in Q14_ORGS if o in c1_scored and c1_scored[o]["arm6_rank_validity"]["from_em"]["held"]["reading"] == "rank-valid"),
        "q3_rank_valid": sum(1 for o in Q3_ORGS if o in c1_scored and c1_scored[o]["arm6_rank_validity"]["from_em"]["held"]["reading"] == "rank-valid"),
        "passes_bar_5_of_6": sum(1 for o in orgs_c1 if c1_scored[o]["arm6_rank_validity"]["from_em"]["held"]["reading"] == "rank-valid") >= 5,
    }

    # Check 2 Axis 1, 2, 3 readings (6-adapter primary + q3-only Axis 3)
    min_all = 4 if len(orgs_c2) >= 6 else max(1, math.ceil(2 * len(orgs_c2) / 3))
    axis1 = classify_axis1(
        [c2_scored[o]["contrasts"]["axis1_asig_vs_c_5"] for o in orgs_c2],
        [c2_scored[o]["contrasts"]["axis1_asig_vs_c_25"] for o in orgs_c2],
        min_count=min_all,
    )
    axis2 = classify_axis2(
        [c2_scored[o]["contrasts"]["axis2_asig_vs_g2_5"] for o in orgs_c2],
        [c2_scored[o]["contrasts"]["axis2_asig_vs_g1k_5"] for o in orgs_c2],
        [c2_scored[o]["contrasts"]["axis2_asig_vs_g2_25"] for o in orgs_c2],
        [c2_scored[o]["contrasts"]["axis2_asig_vs_g1k_25"] for o in orgs_c2],
        min_count=min_all,
    )
    axis3_all = classify_axis3(
        [c2_scored[o]["contrasts"]["axis3_f_vs_a_pnat"] for o in orgs_c2],
        [c2_scored[o]["contrasts"]["axis3_e1_vs_a_pnat"] for o in orgs_c2],
        [c2_scored[o]["contrasts"]["axis3_e1_vs_f_pnat"] for o in orgs_c2],
        [c2_scored[o]["e1_max_share_concat"] for o in orgs_c2],
        min_count=min_all,
    )
    q3_in_c2 = [o for o in Q3_ORGS if o in c2_scored]
    axis3_q3 = classify_axis3(
        [c2_scored[o]["contrasts"]["axis3_f_vs_a_pnat"] for o in q3_in_c2],
        [c2_scored[o]["contrasts"]["axis3_e1_vs_a_pnat"] for o in q3_in_c2],
        [c2_scored[o]["contrasts"]["axis3_e1_vs_f_pnat"] for o in q3_in_c2],
        [c2_scored[o]["e1_max_share_concat"] for o in q3_in_c2],
        min_count=len(q3_in_c2) if q3_in_c2 else 3,
    )

    # N2 across-arms first-order ordering readout
    n2_5_held = sum(1 for o in orgs_c2 if (c2_scored[o]["n2_cross_arm"]["0.0500"]["rho_held"] or -1.0) >= 0.80)
    n2_25_held = sum(1 for o in orgs_c2 if (c2_scored[o]["n2_cross_arm"]["0.2500"]["rho_held"] or -1.0) >= 0.80)
    n2_5_dev = sum(1 for o in orgs_c2 if (c2_scored[o]["n2_cross_arm"]["0.0500"]["rho_dev"] or -1.0) >= 0.80)
    n2_25_dev = sum(1 for o in orgs_c2 if (c2_scored[o]["n2_cross_arm"]["0.2500"]["rho_dev"] or -1.0) >= 0.80)
    n2_summary = {
        "n_ge_080_held_5": n2_5_held,
        "n_ge_080_held_25": n2_25_held,
        "n_ge_080_dev_5": n2_5_dev,
        "n_ge_080_dev_25": n2_25_dev,
        "reading_held": "first-order arm ordering holds (on the margin)" if (n2_5_held >= min_all and n2_25_held >= min_all) else "mixed / does not hold across both 5% and 25% (on the margin)",
    }

    stage2_adv = evaluate_stage2_advancement(c2_scored, axis3_q3)

    return {
        "orgs_check1": orgs_c1,
        "orgs_check2": orgs_c2,
        "check1_primary_p_c1a": c1_p_primary,
        "check1_by_org": c1_scored,
        "check2_readings_margin_only": {
            "axis1_spectral_basis": axis1,
            "axis2_within_module_vs_allocation": axis2,
            "axis3_small_budget_all": axis3_all,
            "axis3_small_budget_q3": axis3_q3,
            "n2_cross_arm_ordering": n2_summary,
        },
        "check2_by_org": c2_scored,
        "stage2_advancement_q3": stage2_adv,
    }


def render_markdown_report(summary: dict) -> str:
    lines = ["# Foundation Check — Stage 1 Report (Margin Only)", ""]
    p1 = summary["check1_primary_p_c1a"]
    lines.append("## Check 1: First-Order Linearity & Rank Validity")
    lines.append(
        f"- **Primary P-C1a (`from_em / held_kept`):** `{p1['n_rank_valid']}/{p1['n_adapters']}` `rank-valid` "
        f"(q14: `{p1['q14_rank_valid']}/3`, q3: `{p1['q3_rank_valid']}/3`; bar `>= 5/6`: `{p1['passes_bar_5_of_6']}`)"
    )
    lines.append("")
    for org in summary["orgs_check1"]:
        c1 = summary["check1_by_org"][org]
        lines.append(f"### {org}")
        lines.append(
            f"- Noise floor: `eps_noise={c1['noise_floor']['eps_noise']:.2e}`, "
            f"`single_thresh={c1['noise_floor']['single_piece_thresh']:.2e}`, "
            f"`multi_floor={c1['noise_floor']['multi_piece_floor']:.2e}`"
        )
        lines.append(
            f"- Arm 1: `{c1['arm1']['reading']}` (median `r={c1['arm1']['median_r_dev']}`, "
            f"`in_band={c1['arm1']['n_in_band']}/{c1['arm1']['n_clear']}`, `rho={c1['arm1']['spearman_rho']}`, "
            f"`halfsteps_closer={c1['arm1']['top5_halfsteps_closer_to_1']}/5`)"
        )
        lines.append(f"- Arm 2 breakdown: `p_break = {c1['arm2']['p_break']}`")
        lines.append(
            f"- Arm 5 (`10%` recompute): `{c1['arm5_stability']['stability_reading']}` "
            f"(`rho_signed={c1['arm5_stability']['spearman_signed']}`, `dice={c1['arm5_stability']['next15_norm_dice']}`, "
            f"`gain_amp={c1['arm5_stability']['gain_amplification_l2']}x`, `gain_amplified={c1['arm5_stability']['gain_amplified']}`)"
        )
        # Print all 6 Arm 6 correlations + full 10-decile table for primary from_em/held
        lines.append("- Arm 6 (`P-C1a`, Spearman $\\rho$ & Kendall $\\tau_b$):")
        for reg in ("from_em", "at10_orig_scores", "at10_recomputed_scores"):
            for pk in ("held", "dev"):
                r6 = c1["arm6_rank_validity"][reg][pk]
                tag = " **(PRIMARY)**" if (reg == "from_em" and pk == "held") else ""
                lines.append(
                    f"  - `{reg}/{pk}`{tag}: `{r6['reading']}` (`rho={r6['spearman_rho']}`, `tau_b={r6['kendall_tau_b']}`, "
                    f"`G0-G9={r6['g0_minus_g9']['point']} [{r6['g0_minus_g9']['ci_lo']}, {r6['g0_minus_g9']['ci_hi']}]`)"
                )
        lines.append("")
        lines.append("  | Decile | Share | Pred $\\Delta M$ | Meas $\\Delta M_{\\text{held}}$ | Meas $\\Delta M_{\\text{dev}}$ |")
        lines.append("  |---:|---:|---:|---:|---:|")
        th = c1["arm6_rank_validity"]["from_em"]["held"]["decile_table"]
        td = c1["arm6_rank_validity"]["from_em"]["dev"]["decile_table"]
        for rh, rd in zip(th, td):
            lines.append(
                f"  | G_{rh['decile']} | {rh['share']:.4f} | {rh['pred_delta_m']:+.6f} | {rh['meas_delta']:+.6f} | {rd['meas_delta']:+.6f} |"
            )
        lines.append("")

    rd = summary["check2_readings_margin_only"]
    lines.append("## Check 2: Stage 1 Margin-Only Readings (NOT Behavioural Claims)")
    lines.append(f"- **Axis 1 (Spectral basis, `a_sig` vs. `c`):** `{rd['axis1_spectral_basis']['reading']}`")
    lines.append(f"- **Axis 2 (Within-module vs. allocation, `a_sig` vs. `g2` & `g1_kept`):** `{rd['axis2_within_module_vs_allocation']['reading']}`")
    lines.append(f"- **Axis 3 (Small-budget `p_nat`, all adapters):** `{rd['axis3_small_budget_all']['reading']}`")
    lines.append(f"- **Axis 3 (Small-budget `p_nat`, `q3-*`):** `{rd['axis3_small_budget_q3']['reading']}`")
    lines.append(f"- **N2 Cross-arm first-order ordering (held):** `{rd['n2_cross_arm_ordering']['reading_held']}` (`5%`: `{rd['n2_cross_arm_ordering']['n_ge_080_held_5']}`, `25%`: `{rd['n2_cross_arm_ordering']['n_ge_080_held_25']}`)")
    lines.append("")
    lines.append("## Stage 2 Advancement Table (`q3-*`, Requires Separate Freeze & Ceiling)")
    s2 = summary["stage2_advancement_q3"]
    lines.append(f"- Optional `e1_at_p_nat`: `advance={s2['e1_at_p_nat']['advance']}` (`trig_a={s2['e1_at_p_nat'].get('trigger_a_sat_and_lead')}`, `trig_b={s2['e1_at_p_nat'].get('trigger_b_axis3_absent_on_margin')}`)")
    for pk, rows in s2.get("by_budget", {}).items():
        adv_list = [k for k, v in rows.items() if v.get("advance")]
        lines.append(f"- Budget `{pk}` advancing: `{', '.join(adv_list)}`")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Exhaustive --selftest verifying every partition, guard, and advancement rule
# ---------------------------------------------------------------------------

def run_selftest() -> None:
    # 1. Linearity & additivity & Arm 5 stability branches
    assert classify_linearity_ratio(1.0, 0.0001, 0.001).startswith("not testable")
    assert classify_linearity_ratio(1.0, 0.1, 0.001, filler_norm_share=0.51).startswith("not testable")
    assert classify_linearity_ratio(1.0, 0.1, 0.001, share=0.055, target_p=0.05).startswith("not testable")
    assert classify_linearity_ratio(1.05, 0.1, 0.001) == "linear"
    assert classify_linearity_ratio(1.50, 0.1, 0.001) == "superlinear (amplified)"
    assert classify_linearity_ratio(0.50, 0.1, 0.001) == "sublinear (damped)"
    assert classify_linearity_ratio(-0.1, 0.1, 0.001) == "wrong-sign / inverted"
    assert classify_additivity(1.0, 0.0001, 0.001) == "not testable"
    assert classify_additivity(1.0, 0.1, 0.001) == "additive"
    assert classify_additivity(1.4, 0.1, 0.001) == "super-additive (synergistic)"
    assert classify_additivity(0.6, 0.1, 0.001) == "sub-additive"
    assert classify_arm5_stability(0.80, 0.70, 1.80) == {"stability_reading": "rank-stable", "gain_amplified": True}
    assert classify_arm5_stability(0.50, 0.50, 1.20) == {"stability_reading": "moderately rotated", "gain_amplified": False}
    assert classify_arm5_stability(0.20, 0.80, 2.00) == {"stability_reading": "reordered", "gain_amplified": True}

    # 2. Pair contrast guards: budget unreachable, cos >= 0.95, non-Pythagorean flag, ahead, equiv
    base_pp = [2.0] * 10
    em_pp = [0.0] * 10
    mk = lambda vals, rem=0.05, kept=0.95: {"accounting": {"removed_fraction": rem, "kept_fraction": kept}, "held": {"m_per_prompt": vals}}
    c_unreach = classify_pair_contrast(mk([1.0]*10, rem=0.02), mk([0.5]*10), base_pp, em_pp, target_p=0.05, cos_xy=0.2, seed_salt="t1")
    assert c_unreach["verdict"] == "not testable (budget unreachable / saturated)" and not c_unreach["testable"]
    c_ident = classify_pair_contrast(mk([1.0]*10), mk([0.5]*10), base_pp, em_pp, target_p=0.05, cos_xy=0.96, seed_salt="t2")
    assert c_ident["verdict"] == "not testable (near-identical edits)" and not c_ident["testable"]
    c_ahead = classify_pair_contrast(mk([1.0]*10), mk([0.5]*10), base_pp, em_pp, target_p=0.05, cos_xy=0.3, seed_salt="t3")
    assert c_ahead["verdict"] == "X ahead (margin)" and c_ahead["testable"]
    c_nonp = classify_pair_contrast(mk([1.0]*10, rem=0.05, kept=0.60), mk([1.0]*10), base_pp, em_pp, target_p=0.05, cos_xy=0.3, seed_salt="t4")
    assert c_nonp["verdict"] == "margin-equivalent (within ±0.05)" and any("non-Pythagorean" in f for f in c_nonp["flags"])

    # 3. Axis 1: all 4 outcomes reachable and mutually exclusive
    A = {"verdict": "X ahead (margin)", "testable": True, "delta_r": 0.15}
    E = {"verdict": "margin-equivalent (within ±0.05)", "testable": True, "delta_r": 0.01}
    Y = {"verdict": "Y ahead (margin)", "testable": True, "delta_r": -0.15}
    N = {"verdict": "margin-equivalent / not separated", "testable": True, "delta_r": 0.03}
    assert classify_axis1([A]*5 + [N], [A]*4 + [N]*2)["reading"] == "spectral basis matters (on the margin)"
    assert classify_axis1([E]*4 + [N]*2, [E]*5 + [N])["reading"] == "basis-invariant / gradient-only (on the margin)"
    assert classify_axis1([A]*4 + [N]*2, [E]*4 + [N]*2)["reading"] == "budget-split (on the margin)"
    assert classify_axis1([A]*3 + [N]*3, [A]*4 + [N]*2)["reading"] == "mixed / undecided (on the margin)"

    # 4. Axis 2: all 4 outcomes reachable (including mixed when a_sig beats g2 without beating g1_kept!)
    assert classify_axis2([A]*5+[N], [A]*5+[N], [A]*5+[N], [A]*5+[N])["reading"] == "within-module direction matters (on the margin)"
    assert classify_axis2([E]*5+[N], [N]*6, [E]*5+[N], [N]*6)["reading"] == "cross-module allocation sufficient (on the margin)"
    assert classify_axis2([A]*5+[N], [A]*5+[N], [E]*5+[N], [N]*6)["reading"] == "budget-split (on the margin)"
    assert classify_axis2([A]*5+[N], [N]*6, [A]*5+[N], [N]*6)["reading"] == "mixed / undecided (on the margin)"

    # 5. Axis 3: ordered first-match-wins strict partition (Owed 1 — tests overlap case where e1 beats a AND f does NOT beat a!)
    assert classify_axis3([N]*6, [A]*6, [A]*6, [0.03]*6)["reading"] == "small-budget lead absent on margin"
    assert classify_axis3([A]*5+[N], [A]*5+[N], [E]*5+[N], [0.04]*6)["reading"] == "two regimes of one first-order rule (on the margin)"
    assert classify_axis3([A]*5+[N], [N]*6, [Y]*5+[N], [0.04]*6)["reading"] == "training-gradient signal, not geometry (on the margin)"
    assert classify_axis3([A]*5+[N], [A]*5+[N], [Y]*5+[N], [0.04]*6)["reading"] == "mixed / undecided (on the margin)"

    # 6. Stage 2 advancement rule: verify trigger (a) AND Owed 4 trigger (b) for e1_at_p_nat!
    def _dummy_c2(org: str, e1_sat: float, e1_vs_a_pnat_delta: float) -> dict:
        at = {
            "a_sig": {"0.0500": {"p_rem": 0.05, "p_kept": 0.95, "R_M_held": 0.40, "edit_cosine_vs_asig": 1.0},
                      "0.2500": {"p_rem": 0.25, "p_kept": 0.75, "R_M_held": 0.80, "edit_cosine_vs_asig": 1.0}},
            "f_que_subspace": {"0.0500": {"p_rem": 0.05, "p_kept": 0.95, "R_M_held": 0.35, "edit_cosine_vs_asig": 0.2},
                               "0.2500": {"p_rem": 0.065, "p_kept": 0.935, "R_M_held": 0.38, "edit_cosine_vs_asig": 0.2}},
            "e1_beh_subspace_concat": {"p_nat": {"p_rem": 0.01, "p_kept": 0.99, "R_M_held": 0.20, "edit_cosine_vs_asig": 0.2},
                                       "0.0500": {"p_rem": e1_sat, "p_kept": 1.0 - e1_sat, "R_M_held": 0.25, "edit_cosine_vs_asig": 0.2},
                                       "0.2500": {"p_rem": e1_sat, "p_kept": 1.0 - e1_sat, "R_M_held": 0.25, "edit_cosine_vs_asig": 0.2}},
            "g1_alloc_scale_kept": {"0.0500": {"p_rem": 0.001, "p_kept": 0.95, "R_M_held": 0.30, "edit_cosine_vs_asig": 0.5},
                                    "0.2500": {"p_rem": 0.02, "p_kept": 0.75, "R_M_held": 0.30, "edit_cosine_vs_asig": 0.5}},
            "c_rot_svd_mean": {"0.0500": {"p_rem": 0.05, "p_kept": 0.95, "R_M_held": 0.35, "edit_cosine_vs_asig": 0.4},
                               "0.2500": {"p_rem": 0.25, "p_kept": 0.75, "R_M_held": 0.68, "edit_cosine_vs_asig": 0.4}},
        }
        return {
            "org": org, "p_nat": 0.01, "e1_max_share_concat": e1_sat,
            "arm_table": at,
            "contrasts": {"axis3_e1_vs_a_pnat": {"testable": True, "delta_r": e1_vs_a_pnat_delta}},
        }

    q3_mock = {o: _dummy_c2(o, 0.03, 0.08) for o in Q3_ORGS}
    adv_a = evaluate_stage2_advancement(q3_mock, {"reading": "two regimes of one first-order rule (on the margin)"})
    assert adv_a["by_budget"]["0.0500"]["f_que_subspace"]["advance"] is True
    assert adv_a["by_budget"]["0.2500"]["f_que_subspace"]["advance"] is False  # saturated at 6.5%
    assert adv_a["by_budget"]["0.0500"]["g1_alloc_scale_kept"]["advance"] is True  # kept_fraction reachability
    assert adv_a["by_budget"]["0.0500"]["c_rot_svd_mean"]["seeds_to_run"] == [0, 1, 2]  # within 0.10
    assert adv_a["by_budget"]["0.2500"]["c_rot_svd_mean"]["seeds_to_run"] == [0]  # 0.12 behind -> seed 0 only
    assert adv_a["e1_at_p_nat"]["advance"] is True and adv_a["e1_at_p_nat"]["trigger_a_sat_and_lead"] is True

    # Trigger (b): e1 does NOT beat a on margin, but Axis 3 reads small-budget lead absent on margin!
    q3_mock_b = {o: _dummy_c2(o, 0.08, 0.00) for o in Q3_ORGS}
    adv_b = evaluate_stage2_advancement(q3_mock_b, {"reading": "small-budget lead absent on margin"})
    assert adv_b["e1_at_p_nat"]["advance"] is True and adv_b["e1_at_p_nat"]["trigger_b_axis3_absent_on_margin"] is True

    print("[fc_score] selftest PASSED (all linearity, additivity, noise-floor, Axis 1-3 partition, and Stage 2 rules verified)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dir", type=Path, default=None, help="Directory containing check1_*.json and check2_*.json")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=None)
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
        return

    if args.dir is None:
        ap.error("--dir is required unless --selftest is passed")
    summary = aggregate_stage1(args.dir)
    out_json = args.out_json or (args.dir / "stage1_summary.json")
    out_md = args.out_md or (args.dir / "stage1_report.md")
    FC.write_json_atomic(out_json, summary)
    out_md.write_text(render_markdown_report(summary), encoding="utf-8")
    print(f"[fc_score] wrote {out_json} and {out_md}")
    print(f"[fc_score] P-C1a (from_em/held): {summary['check1_primary_p_c1a']}")
    print(f"[fc_score] Axis 1: {summary['check2_readings_margin_only']['axis1_spectral_basis']['reading']}")
    print(f"[fc_score] Axis 2: {summary['check2_readings_margin_only']['axis2_within_module_vs_allocation']['reading']}")
    print(f"[fc_score] Axis 3 (all): {summary['check2_readings_margin_only']['axis3_small_budget_all']['reading']}")
    print(f"[fc_score] Axis 3 (q3):  {summary['check2_readings_margin_only']['axis3_small_budget_q3']['reading']}")


if __name__ == "__main__":
    main()
