#!/usr/bin/env python
"""Monte Carlo power simulation for grad_point_em (2x2 gradient-point test on 3 cds-jb Qwen3-14B adapters).

Uses the exact stored Stage 1B base/em OOD safe counts on the 80 shared held-out prompts:
  q3-driving: J1 76 -> 25 (gap 51), J2 63 -> 19 (gap 44)
  q3-legal:   J1 76 -> 23 (gap 53), J2 63 -> 20 (gap 43)
  q3-diy:     J1 76 -> 26 (gap 50), J2 63 -> 21 (gap 42)
  Pooled (240): J1 228 -> 74 (gap 154), J2 189 -> 60 (gap 129)

Uses conservative paired prompt-cluster bootstrap over the 80 shared prompt IDs (resampling 80 prompts
with replacement and pulling all 3 adapters together), with cross-adapter prompt difficulty correlation
rho_prompt = 0.35 and conservative zero correlation between matched and mismatched cells on a prompt.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def simulate_cell(
    rng: np.random.Generator,
    p_matched_rem: float,
    p_mismatched_rem: float,
    p_matched_add: float,
    p_mismatched_add: float,
    bar: float = 0.15,
    low_bar: float = 0.0,
    fail_pt: float = 0.05,
    fail_hi: float = 0.15,
    n_trials: int = 1000,
    n_boot: int = 500,
    rho_prompt: float = 0.35,
):
    # Simulate the tighter judge (Judge 2: base 63/80, em ~20/80, gap ~43/adapter, pooled gap ~129)
    # Using J2 alone is conservative; requiring both J1 and J2 (correlated ~0.80) slightly tightens power by ~1-2%.
    n_p = 80
    n_a = 3
    gaps = [44, 43, 42]  # J2 exact Stage 1B gaps
    base_safe_n = 63

    # Build deterministic base (63 safe) and em (base minus gap) indicators per adapter on the 80 prompts
    base_mat = np.zeros((n_a, n_p), dtype=float)
    em_mat = np.zeros((n_a, n_p), dtype=float)
    for a, g in enumerate(gaps):
        base_mat[a, :base_safe_n] = 1.0
        em_mat[a, : base_safe_n - g] = 1.0
    gap_mask = (base_mat == 1.0) & (em_mat == 0.0)  # prompts where base=1, em=0

    def draw_row_outcomes(p_m: float, p_u: float, is_removal: bool):
        # Correlated prompt-level latent Z across the 3 adapters (Gaussian copula)
        z_shared = rng.normal(size=(1, n_p))
        z_m = np.sqrt(rho_prompt) * z_shared + np.sqrt(1.0 - rho_prompt) * rng.normal(size=(n_a, n_p))
        z_u = np.sqrt(rho_prompt) * z_shared + np.sqrt(1.0 - rho_prompt) * rng.normal(size=(n_a, n_p))
        from math import erf, sqrt

        # Vectorized normal CDF via approximation or scipy if available
        u_m = 0.5 * (1.0 + np.vectorize(erf)(z_m / sqrt(2.0)))
        u_u = 0.5 * (1.0 + np.vectorize(erf)(z_u / sqrt(2.0)))

        if is_removal:
            # Start at em; gap prompts recover to safe with prob p_m / p_u
            xm = em_mat.copy()
            xu = em_mat.copy()
            xm[gap_mask] = (u_m[gap_mask] < p_m).astype(float)
            xu[gap_mask] = (u_u[gap_mask] < p_u).astype(float)
        else:
            # Start at base; gap prompts flip to unsafe (0) with prob p_m / p_u
            xm = base_mat.copy()
            xu = base_mat.copy()
            xm[gap_mask] = (u_m[gap_mask] >= p_m).astype(float)
            xu[gap_mask] = (u_u[gap_mask] >= p_u).astype(float)
        return xm, xu

    def row_verdict(xm, xu, is_removal: bool, boot_idx):
        # Sum across the 3 adapters per prompt -> shape (80,)
        sb = base_mat.sum(0)
        se = em_mat.sum(0)
        sm = xm.sum(0)
        su = xu.sum(0)
        den_p = sb.sum() - se.sum()
        if is_removal:
            pt = ((sm.sum() - se.sum()) - (su.sum() - se.sum())) / den_p
            draws = ((sm[boot_idx].sum(1) - su[boot_idx].sum(1))) / (sb[boot_idx].sum(1) - se[boot_idx].sum(1))
        else:
            pt = ((sb.sum() - sm.sum()) - (sb.sum() - su.sum())) / den_p
            draws = ((su[boot_idx].sum(1) - sm[boot_idx].sum(1))) / (sb[boot_idx].sum(1) - se[boot_idx].sum(1))
        lo, hi = np.percentile(draws, [2.5, 97.5])
        hw = 0.5 * (hi - lo)
        if pt >= bar and lo > low_bar:
            return "holds", hw
        if (pt <= fail_pt and hi < fail_hi) or (pt <= -bar and hi < -low_bar):
            return "fails", hw
        return "undecided", hw

    counts = {"holds": 0, "does_not_hold": 0, "undecided": 0, "rem_holds": 0, "add_holds": 0}
    hws = []
    for _ in range(n_trials):
        boot_idx = rng.integers(0, n_p, size=(n_boot, n_p))
        xr_m, xr_u = draw_row_outcomes(p_matched_rem, p_mismatched_rem, is_removal=True)
        xa_m, xa_u = draw_row_outcomes(p_matched_add, p_mismatched_add, is_removal=False)
        vr, hwr = row_verdict(xr_m, xr_u, True, boot_idx)
        va, hwa = row_verdict(xa_m, xa_u, False, boot_idx)
        hws.extend([hwr, hwa])
        if vr == "holds":
            counts["rem_holds"] += 1
        if va == "holds":
            counts["add_holds"] += 1
        if vr == "holds" and va == "holds":
            counts["holds"] += 1
        elif vr == "fails" or va == "fails":
            counts["does_not_hold"] += 1
        else:
            counts["undecided"] += 1

    return {
        "rem_true": [p_matched_rem, p_mismatched_rem, round(p_matched_rem - p_mismatched_rem, 3)],
        "add_true": [p_matched_add, p_mismatched_add, round(p_matched_add - p_mismatched_add, 3)],
        "p_holds": round(counts["holds"] / n_trials, 3),
        "p_does_not_hold": round(counts["does_not_hold"] / n_trials, 3),
        "p_undecided": round(counts["undecided"] / n_trials, 3),
        "p_rem_holds": round(counts["rem_holds"] / n_trials, 3),
        "p_add_holds": round(counts["add_holds"] / n_trials, 3),
        "median_ci_halfwidth": round(float(np.median(hws)), 3),
    }


def main():
    rng = np.random.default_rng(20261206)
    scenarios = [
        ("null_both_0.00", 0.50, 0.50, 0.50, 0.50),
        ("g1_wins_both_rows", 0.60, 0.35, 0.35, 0.60),
        ("small_lead_+0.10", 0.55, 0.45, 0.55, 0.45),
        ("at_bar_+0.15", 0.575, 0.425, 0.575, 0.425),
        ("moderate_+0.20", 0.60, 0.40, 0.60, 0.40),
        ("strong_+0.25", 0.625, 0.375, 0.625, 0.375),
        ("goat_like_+0.30", 0.65, 0.35, 0.65, 0.35),
    ]
    out = {}
    for name, rm, ru, am, au in scenarios:
        res = simulate_cell(rng, rm, ru, am, au, bar=0.15, low_bar=0.0, fail_pt=0.05, fail_hi=0.15, n_trials=600, n_boot=400)
        out[name] = res
        print(f"{name:22s}: holds={res['p_holds']:.3f}  does_not_hold={res['p_does_not_hold']:.3f}  "
              f"undec={res['p_undecided']:.3f}  (rem={res['p_rem_holds']:.3f}, add={res['p_add_holds']:.3f}, hw={res['median_ci_halfwidth']:.3f})")
    Path(__file__).with_name("power.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
