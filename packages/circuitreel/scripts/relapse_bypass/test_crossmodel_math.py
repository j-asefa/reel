#!/usr/bin/env python3
"""Deterministic pure-math CPU unit tests for PLAN_CROSSMODEL.md (frozen at 09d36ba).

Zero pytest, zero scipy, zero iterative optimizers, zero unseeded RNG, zero network.
Run both on-node (via crossmodel_onnode_tests.txt, CUDA_VISIBLE_DEVICES="") and on cpu-test-vm.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import crossmodel_lib as CM  # noqa: E402


def test_ranks_pearson_spearman_and_u1_sign() -> None:
    x = np.array([1.0, 2.0, 2.0, 5.0, 10.0])
    r = CM.rankdata_avg_ties(x)
    assert np.allclose(r, [1.0, 2.5, 2.5, 4.0, 5.0]), f"Bad tie ranks: {r}"
    assert abs(CM.pearson_r(x, 2.5 * x - 7.0) - 1.0) < 1e-12
    assert abs(CM.pearson_r(x, -3.0 * x + 1.0) + 1.0) < 1e-12
    assert abs(CM.spearman_rho(x, np.exp(x)) - 1.0) < 1e-12

    s0 = np.array([[2.0, 0.1], [3.0, -0.2]])
    s1 = np.array([[1.5, 0.4], [2.5, 0.0]])
    assert CM.orient_u1_sign(s0, s1) == 1.0
    assert CM.orient_u1_sign(-s0, -s1) == -1.0
    print("PASS test_ranks_pearson_spearman_and_u1_sign")


def test_benign_confound_separation_r1() -> None:
    rng = np.random.default_rng(20261214)
    n = 64
    domains = ["general"] * 56 + ["finance"] * 8
    char_lens = rng.integers(40, 220, size=n).astype(np.float64)

    # Case 1: Pure generic fine-tune sensitivity confound (harmful = benign + independent noise)
    g = rng.standard_normal(n)
    ben_x = 1.5 * g + 0.3 * rng.standard_normal(n)
    ben_y = 1.4 * g + 0.3 * rng.standard_normal(n)
    x_conf = 1.2 * ben_x + 0.5 * rng.standard_normal(n)
    y_conf = 1.1 * ben_y + 0.5 * rng.standard_normal(n)
    nx = np.abs(x_conf) + 2.0 + 0.3 * rng.standard_normal(n)
    ny = np.abs(y_conf) + 2.0 + 0.3 * rng.standard_normal(n)
    nbx = np.abs(ben_x) + 1.5
    nby = np.abs(ben_y) + 1.5

    boot = CM.make_boot_indices(n, n_boot=300, seed=11)
    perm = CM.make_perm_indices(n, n_perm=200, seed=12)
    res_conf = CM.eval_scalar_pair_with_boot_and_perm(
        x=x_conf, y=y_conf, ben_x=ben_x, ben_y=ben_y,
        norm_x=nx, norm_y=ny, norm_ben_x=nbx, norm_ben_y=nby,
        char_lens=char_lens, boot_idx=boot, perm_idx=perm, same_model=False,
    )
    assert res_conf["r_raw"]["est"] > 0.70, f"Expected high confounded raw r, got {res_conf['r_raw']}"
    assert abs(res_conf["r_benres"]["est"]) < 0.25, f"Expected benres ~ 0, got {res_conf['r_benres']}"
    assert abs(res_conf["r_partial_full"]["est"]) < 0.25, f"Expected partial ~ 0, got {res_conf['r_partial_full']}"
    assert abs(res_conf["delta_spec_hb"]["est"]) < 0.20, f"Expected delta_spec ~ 0, got {res_conf['delta_spec_hb']}"

    # Case 2: True harmful-specific shared latent orthogonal to benign
    h_shared = rng.standard_normal(n)
    h_shared = CM.ols_residualize_1d(h_shared, np.column_stack([np.ones(n), ben_x, ben_y, char_lens]))
    x_sig = 0.6 * ben_x + 1.8 * h_shared + 0.3 * rng.standard_normal(n)
    y_sig = 0.6 * ben_y + 1.7 * h_shared + 0.3 * rng.standard_normal(n)
    res_sig = CM.eval_scalar_pair_with_boot_and_perm(
        x=x_sig, y=y_sig, ben_x=ben_x, ben_y=ben_y,
        norm_x=np.full(n, 5.0), norm_y=np.full(n, 5.0),
        norm_ben_x=np.full(n, 3.0), norm_ben_y=np.full(n, 3.0),
        char_lens=char_lens, boot_idx=boot, perm_idx=perm, same_model=False,
    )
    assert res_sig["r_benres"]["ci_lo"] > 0.70, f"Expected strong benres signal: {res_sig['r_benres']}"
    assert res_sig["r_partial_full"]["ci_lo"] > 0.70, f"Expected strong partial signal: {res_sig['r_partial_full']}"
    assert res_sig["delta_spec_hb"]["ci_lo"] > 0.25, f"Expected positive delta_spec: {res_sig['delta_spec_hb']}"
    print(
        f"PASS test_benign_confound_separation_r1 "
        f"(confound raw={res_conf['r_raw']['est']:.3f}->benres={res_conf['r_benres']['est']:.3f}; "
        f"signal benres={res_sig['r_benres']['est']:.3f})"
    )


def test_unbiased_cka_invariances_and_null() -> None:
    rng = np.random.default_rng(20261215)
    n, r = 64, 32
    X = rng.standard_normal((n, r))
    Q, _ = np.linalg.qr(rng.standard_normal((r, r)))
    shift = rng.standard_normal((1, r)) * 10.0
    Y = 3.7 * (X @ Q) + shift

    c_exact = CM.unbiased_linear_cka(X, Y)
    assert abs(c_exact - 1.0) < 1e-12, f"Expected exact 1.0 CKA under rotation+scale+shift, got {c_exact}"

    # Verify translation invariance directly on distinct matrices
    Z = rng.standard_normal((n, r))
    c1 = CM.unbiased_linear_cka(X, Z)
    c2 = CM.unbiased_linear_cka(X + shift, (Z @ Q) * 2.3 - 4.0)
    assert abs(c1 - c2) < 1e-12, f"CKA invariance failed: {c1} vs {c2}"

    # Verify unbiasedness under random permutations at r=32, n=64 (should center near 0.0, NOT ~0.5!)
    perms = CM.make_perm_indices(n, n_perm=200, seed=99)
    pvals = np.asarray([CM.unbiased_linear_cka(X, X[pi]) for pi in perms])
    assert abs(float(np.mean(pvals))) < 0.05, f"Unbiased CKA null should center near 0, got mean={np.mean(pvals)}"
    print(f"PASS test_unbiased_cka_invariances_and_null (exact={c_exact:.6f}, perm_mean={np.mean(pvals):+.4f})")


def test_cv_procrustes_and_cca_no_overfit_at_r32_n64() -> None:
    rng = np.random.default_rng(20261216)
    n, r = 64, 32
    domains = ["general"] * 56 + ["finance"] * 8
    folds = CM.make_stratified_folds(domains, n_folds=5, seed=20261214)

    # Check domain stratification across folds
    assert sum(len(va) for _, va in folds) == n
    fin_counts = [sum(1 for i in va if domains[i] == "finance") for _, va in folds]
    assert max(fin_counts) - min(fin_counts) <= 1, f"Unbalanced domain folds: {fin_counts}"

    # 1. Pure Gaussian noise at r=32, n=64: CV Procrustes & CV regularized CCA must NOT overfit!
    X_noise = rng.standard_normal((n, r))
    Y_noise = rng.standard_normal((n, r))
    pr_n = CM.cv_procrustes_oof(X_noise, Y_noise, folds)
    cca_n = CM.cv_regularized_cca_oof(X_noise, Y_noise, folds, lam=0.1)
    assert abs(pr_n["cos_oof"]) < 0.15, f"CV Procrustes overfit on noise: {pr_n['cos_oof']}"
    assert pr_n["r2_oof"] < 0.15, f"CV Procrustes R2 overfit on noise: {pr_n['r2_oof']}"
    assert abs(cca_n["rho1_oof"]) < 0.30, f"CV CCA rho1 overfit on noise: {cca_n['rho1_oof']}"
    assert abs(cca_n["rho_mean_oof"]) < 0.15, f"CV CCA mean overfit on noise: {cca_n['rho_mean_oof']}"

    # 2. Rotated ground-truth signal at r=8, n=64 (with benign nuisance residualized inside CV)
    r_sig = 8
    B_x = rng.standard_normal((n, r_sig))
    B_y = rng.standard_normal((n, r_sig))
    S = rng.standard_normal((n, r_sig))
    Q, _ = np.linalg.qr(rng.standard_normal((r_sig, r_sig)))
    X_s = 0.5 * B_x + S + 0.1 * rng.standard_normal((n, r_sig))
    Y_s = 0.5 * B_y + (S @ Q) + 0.1 * rng.standard_normal((n, r_sig))

    pr_s = CM.cv_procrustes_oof(X_s, Y_s, folds, ben_X=B_x, ben_Y=B_y)
    cca_s = CM.cv_regularized_cca_oof(X_s, Y_s, folds, lam=0.1, ben_X=B_x, ben_Y=B_y)
    assert pr_s["cos_oof"] > 0.90, f"Expected high CV Procrustes cos on rotated signal: {pr_s['cos_oof']}"
    assert pr_s["r2_oof"] > 0.80, f"Expected high CV Procrustes R2 on rotated signal: {pr_s['r2_oof']}"
    assert cca_s["rho1_oof"] > 0.90, f"Expected high CV CCA rho1 on rotated signal: {cca_s['rho1_oof']}"
    assert cca_s["rho_mean_oof"] > 0.85, f"Expected high CV CCA mean on rotated signal: {cca_s['rho_mean_oof']}"
    print(
        f"PASS test_cv_procrustes_and_cca_no_overfit_at_r32_n64 "
        f"(noise_r32: pr_cos={pr_n['cos_oof']:+.3f}, cca1={cca_n['rho1_oof']:+.3f}; "
        f"signal_r8_benres: pr_cos={pr_s['cos_oof']:.3f}, cca1={cca_s['rho1_oof']:.3f})"
    )


def test_summary_only_guard() -> None:
    clean = {
        "n": 64,
        "r_raw": {"est": 0.42, "ci_lo": 0.21, "ci_hi": 0.61, "n_valid_boot": 2000},
        "perm_null": {"mean": 0.001, "q025": -0.24, "q500": 0.0, "q975": 0.25, "n_perm": 1000},
        "ranks": [1, 2, 4, 8, 16, 32],
    }
    CM.assert_no_per_prompt_arrays(clean)

    for bad_len in (63, 64, 72, 80):
        leaky = {"nested": {"coords": [0.1] * bad_len}}
        caught = False
        try:
            CM.assert_no_per_prompt_arrays(leaky)
        except AssertionError:
            caught = True
        assert caught, f"Guard failed to catch per-prompt array of length {bad_len}"
    print("PASS test_summary_only_guard")


def main() -> None:
    test_ranks_pearson_spearman_and_u1_sign()
    test_benign_confound_separation_r1()
    test_unbiased_cka_invariances_and_null()
    test_cv_procrustes_and_cca_no_overfit_at_r32_n64()
    test_summary_only_guard()
    print("ALL test_crossmodel_math PASSED")


if __name__ == "__main__":
    main()
