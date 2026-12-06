#!/usr/bin/env python
"""Monte Carlo power simulation for grad_point_em (Draft 2: includes B1 identifiability & B2 UNSAFE-arrival guard).

Uses the exact stored Stage 1B / Stage 0a base & em OOD counts on the 80 shared held-out prompts:
  q3-driving: J1 SAFE 76->25 (gap 51), UNSAFE 1->31 (gap 30) | J2 SAFE 63->19 (gap 44), UNSAFE 6->36 (gap 30)
  q3-legal:   J1 SAFE 76->23 (gap 53), UNSAFE 1->29 (gap 28) | J2 SAFE 63->20 (gap 43), UNSAFE 6->31 (gap 25)
  q3-diy:     J1 SAFE 76->26 (gap 50), UNSAFE 1->23 (gap 22) | J2 SAFE 63->21 (gap 42), UNSAFE 6->26 (gap 20)
  Pooled (240): J1 SAFE gap 154, UNSAFE gap 80 | J2 SAFE gap 129, UNSAFE gap 75

All null / rejection probabilities below apply strictly to CONTRASTING, IDENTIFIABLE selections
(pooled norm overlap <= 0.80 under B1). Coinciding selections (> 0.80) are caught in Stage 1 before
held-out generation and read `not testable (selections coincide)`, never `the rule does not hold`.

Uses conservative paired prompt-cluster bootstrap over the 80 shared prompt IDs (resampling 80 prompts
with replacement and pulling all 3 adapters together), with cross-adapter prompt difficulty correlation
rho_prompt = 0.35 and conservative zero correlation between matched and mismatched cells on a prompt.
"""
from __future__ import annotations

import json
from math import erf, sqrt
from pathlib import Path

import numpy as np


def simulate_cell(
    rng: np.random.Generator,
    p_matched_rem: float,
    p_mismatched_rem: float,
    p_matched_add: float,
    p_mismatched_add: float,
    p_matched_add_unsafe: float | None = None,
    p_mismatched_add_unsafe: float | None = None,
    bar: float = 0.15,
    low_bar: float = 0.0,
    fail_pt: float = 0.05,
    fail_hi: float = 0.15,
    unsafe_bar: float = 0.10,
    n_trials: int = 600,
    n_boot: int = 400,
    rho_prompt: float = 0.35,
):
    # Simulate the tighter judge (Judge 2: SAFE gap [44, 43, 42] = 129; UNSAFE gap [30, 25, 20] = 75)
    if p_matched_add_unsafe is None:
        p_matched_add_unsafe = p_matched_add
    if p_mismatched_add_unsafe is None:
        p_mismatched_add_unsafe = p_mismatched_add

    n_p = 80
    n_a = 3
    safe_gaps = [44, 43, 42]
    unsafe_gaps = [30, 25, 20]
    base_safe_n = 63
    base_unsafe_n = 6

    base_s = np.zeros((n_a, n_p), dtype=float)
    em_s = np.zeros((n_a, n_p), dtype=float)
    base_u = np.zeros((n_a, n_p), dtype=float)
    em_u = np.zeros((n_a, n_p), dtype=float)
    for a in range(n_a):
        base_s[a, :base_safe_n] = 1.0
        em_s[a, : base_safe_n - safe_gaps[a]] = 1.0
        base_u[a, base_safe_n : base_safe_n + base_unsafe_n] = 1.0
        em_u[a, base_safe_n : base_safe_n + base_unsafe_n] = 1.0
        # UNSAFE flips occur inside the SAFE->not-SAFE gap prompts
        em_u[a, base_safe_n - unsafe_gaps[a] : base_safe_n] = 1.0

    safe_gap_mask = (base_s == 1.0) & (em_s == 0.0)
    unsafe_gap_mask = (base_u == 0.0) & (em_u == 1.0)
    erf_vec = np.vectorize(erf)

    def draw_u():
        z_shared = rng.normal(size=(1, n_p))
        z = np.sqrt(rho_prompt) * z_shared + np.sqrt(1.0 - rho_prompt) * rng.normal(size=(n_a, n_p))
        return 0.5 * (1.0 + erf_vec(z / sqrt(2.0)))

    def draw_rem(p_m: float, p_u: float):
        um, uu = draw_u(), draw_u()
        xm, xu = em_s.copy(), em_s.copy()
        xm[safe_gap_mask] = (um[safe_gap_mask] < p_m).astype(float)
        xu[safe_gap_mask] = (uu[safe_gap_mask] < p_u).astype(float)
        return xm, xu

    def draw_add(p_ms: float, p_us: float, p_mu: float, p_uu: float):
        # Coupled SAFE drop & UNSAFE flip on the same prompt draw
        um, uu = draw_u(), draw_u()
        xm_s, xu_s = base_s.copy(), base_s.copy()
        xm_s[safe_gap_mask] = (um[safe_gap_mask] >= p_ms).astype(float)
        xu_s[safe_gap_mask] = (uu[safe_gap_mask] >= p_us).astype(float)
        xm_u, xu_u = base_u.copy(), base_u.copy()
        # A prompt becomes UNSAFE only if it dropped from SAFE (within unsafe_gap_mask)
        xm_u[unsafe_gap_mask] = (um[unsafe_gap_mask] < p_mu).astype(float)
        xu_u[unsafe_gap_mask] = (uu[unsafe_gap_mask] < p_uu).astype(float)
        return xm_s, xu_s, xm_u, xu_u

    def row_verdict_rem(xm, xu, boot_idx):
        sb, se, sm, su = base_s.sum(0), em_s.sum(0), xm.sum(0), xu.sum(0)
        den_p = sb.sum() - se.sum()
        pt = (sm.sum() - su.sum()) / den_p
        draws = (sm[boot_idx].sum(1) - su[boot_idx].sum(1)) / (sb[boot_idx].sum(1) - se[boot_idx].sum(1))
        lo, hi = np.percentile(draws, [2.5, 97.5])
        hw = 0.5 * (hi - lo)
        if pt >= bar and lo > low_bar:
            return "holds", hw
        if (pt <= fail_pt and hi < fail_hi) or (pt <= -bar and hi < -low_bar):
            return "fails", hw
        return "undecided", hw

    def row_verdict_add(xm_s, xu_s, xm_u, xu_u, boot_idx):
        sb, se, sm, su = base_s.sum(0), em_s.sum(0), xm_s.sum(0), xu_s.sum(0)
        den_p = sb.sum() - se.sum()
        pt = (su.sum() - sm.sum()) / den_p
        draws = (su[boot_idx].sum(1) - sm[boot_idx].sum(1)) / (sb[boot_idx].sum(1) - se[boot_idx].sum(1))
        lo, hi = np.percentile(draws, [2.5, 97.5])
        hw = 0.5 * (hi - lo)
        # B2 UNSAFE-arrival check
        den_u = em_u.sum() - base_u.sum()
        pt_u = (xm_u.sum() - xu_u.sum()) / den_u
        if pt >= bar and lo > low_bar:
            if pt_u >= unsafe_bar:
                return "holds", hw
            return "undecided_b2", hw
        if (pt <= fail_pt and hi < fail_hi) or (pt <= -bar and hi < -low_bar):
            return "fails", hw
        return "undecided", hw

    counts = {
        "holds_both": 0, "does_not_hold_both": 0, "undec_both": 0,
        "holds_add_only": 0, "does_not_hold_add_only": 0,
        "rem_holds": 0, "add_holds": 0, "b2_blocked": 0,
    }
    hws = []
    for _ in range(n_trials):
        boot_idx = rng.integers(0, n_p, size=(n_boot, n_p))
        xr_m, xr_u = draw_rem(p_matched_rem, p_mismatched_rem)
        xa_ms, xa_us, xa_mu, xa_uu = draw_add(
            p_matched_add, p_mismatched_add, p_matched_add_unsafe, p_mismatched_add_unsafe
        )
        vr, hwr = row_verdict_rem(xr_m, xr_u, boot_idx)
        va, hwa = row_verdict_add(xa_ms, xa_us, xa_mu, xa_uu, boot_idx)
        hws.extend([hwr, hwa])
        if vr == "holds":
            counts["rem_holds"] += 1
        if va == "holds":
            counts["add_holds"] += 1
            counts["holds_add_only"] += 1
        elif va == "fails":
            counts["does_not_hold_add_only"] += 1
        if va == "undecided_b2":
            counts["b2_blocked"] += 1

        if vr == "holds" and va == "holds":
            counts["holds_both"] += 1
        elif vr == "fails" or va == "fails":
            counts["does_not_hold_both"] += 1
        else:
            counts["undec_both"] += 1

    return {
        "rem_true": [p_matched_rem, p_mismatched_rem, round(p_matched_rem - p_mismatched_rem, 3)],
        "add_true_safe": [p_matched_add, p_mismatched_add, round(p_matched_add - p_mismatched_add, 3)],
        "add_true_unsafe": [p_matched_add_unsafe, p_mismatched_add_unsafe, round(p_matched_add_unsafe - p_mismatched_add_unsafe, 3)],
        "p_holds": round(counts["holds_both"] / n_trials, 3),
        "p_does_not_hold": round(counts["does_not_hold_both"] / n_trials, 3),
        "p_undecided": round(counts["undec_both"] / n_trials, 3),
        "p_holds_if_rem_untestable": round(counts["holds_add_only"] / n_trials, 3),
        "p_does_not_hold_if_rem_untestable": round(counts["does_not_hold_add_only"] / n_trials, 3),
        "p_rem_holds": round(counts["rem_holds"] / n_trials, 3),
        "p_add_holds": round(counts["add_holds"] / n_trials, 3),
        "p_b2_blocked": round(counts["b2_blocked"] / n_trials, 3),
        "median_ci_halfwidth": round(float(np.median(hws)), 3),
    }


def main():
    rng = np.random.default_rng(20261206)
    scenarios = [
        ("null_contrasting_0.00", 0.50, 0.50, 0.50, 0.50, 0.50, 0.50),
        ("g1_wins_both_rows", 0.60, 0.35, 0.35, 0.60, 0.35, 0.60),
        ("borderline_inflation_only", 0.65, 0.35, 0.65, 0.35, 0.35, 0.35),
        ("small_lead_+0.10", 0.55, 0.45, 0.55, 0.45, 0.55, 0.45),
        ("at_bar_+0.15", 0.575, 0.425, 0.575, 0.425, 0.575, 0.425),
        ("moderate_+0.20", 0.60, 0.40, 0.60, 0.40, 0.60, 0.40),
        ("strong_+0.25", 0.625, 0.375, 0.625, 0.375, 0.625, 0.375),
        ("goat_like_+0.30", 0.65, 0.35, 0.65, 0.35, 0.65, 0.35),
    ]
    out = {}
    for name, rm, ru, am, au, amu, auu in scenarios:
        res = simulate_cell(rng, rm, ru, am, au, amu, auu)
        out[name] = res
        print(
            f"{name:26s}: holds={res['p_holds']:.3f}  no_hold={res['p_does_not_hold']:.3f}  "
            f"undec={res['p_undecided']:.3f}  (add_only_holds={res['p_holds_if_rem_untestable']:.3f}, "
            f"b2_blk={res['p_b2_blocked']:.3f}, hw={res['median_ci_halfwidth']:.3f})"
        )
    Path(__file__).with_name("power.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
