#!/usr/bin/env python3
"""Pure-NumPy unit tests for crossmodel_decode_lib.py (runs on cpu-test-vm)."""
from __future__ import annotations

import pathlib
import sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import crossmodel_lib as CM
import crossmodel_decode_lib as DL


def test_sign_aligned_cca_recovers_latent_signal() -> None:
    rng = np.random.default_rng(12345)
    n, r = 64, 4
    z = rng.normal(size=n)
    ben = rng.normal(size=(n, r))
    # X and Y share z along an orthogonal rotation + benign confound
    Q = np.linalg.qr(rng.normal(size=(r, r)))[0]
    X = 0.8 * ben + np.column_stack([2.0 * z, rng.normal(scale=0.3, size=(n, r - 1))])
    Y = 0.7 * ben + (np.column_stack([2.0 * z, rng.normal(scale=0.3, size=(n, r - 1))]) @ Q)
    folds = CM.make_stratified_folds(["g"] * n, n_folds=5, seed=7)
    out = DL.cv_cca_sign_aligned_oof(X, Y, folds, lam=0.1, ben_X=ben, ben_Y=ben)
    assert out["rho1_oof"] > 0.90, f"Expected high rho1_oof, got {out['rho1_oof']}"
    # Sign alignment across all 5 folds must preserve strong |r| with true latent z!
    r_shared = abs(CM.pearson_r(out["shared_oof"], z))
    assert r_shared > 0.90, f"Fold sign flip broke latent recovery: |r|={r_shared}"
    print(f"sign_aligned_cca PASS: rho1_oof={out['rho1_oof']:.3f}, |r(shared, z)|={r_shared:.3f}")


def test_fwer_max_abs_r_and_cv_ridge() -> None:
    rng = np.random.default_rng(999)
    n, p = 64, 14
    F = rng.normal(size=(n, p))
    folds = CM.make_stratified_folds(["g"] * n, n_folds=5, seed=11)
    boot = CM.make_boot_indices(n, n_boot=200, seed=11)
    perm = CM.make_perm_indices(n, n_perm=200, seed=13)
    names = [f"f{i}" for i in range(p)]

    # Pure noise target: max |r| should fall near permutation null q50..q95
    y_noise = rng.normal(size=n)
    res_noise = DL.eval_feature_decoding(y_noise, F, names, folds, boot, perm, ridge_lam=10.0)
    assert res_noise["fwer_max_abs_r"]["perm_null_q950"] > 0.25
    assert res_noise["cv_ridge_all_features"]["r2_oof"]["est"] < 0.20

    # Strong signal in feature 3
    y_sig = 1.5 * F[:, 3] + rng.normal(scale=0.5, size=n)
    res_sig = DL.eval_feature_decoding(y_sig, F, names, folds, boot, perm, ridge_lam=10.0)
    assert res_sig["fwer_max_abs_r"]["observed_feature"] == "f3"
    assert res_sig["fwer_max_abs_r"]["observed_r"] > 0.80
    assert res_sig["fwer_max_abs_r"]["perm_p_fwer"] <= 0.02
    assert res_sig["cv_ridge_all_features"]["r2_oof"]["est"] > 0.65
    print(
        f"fwer_decode PASS: noise_q95={res_noise['fwer_max_abs_r']['perm_null_q950']:.3f}, "
        f"sig_r={res_sig['fwer_max_abs_r']['observed_r']:.3f}, sig_r2={res_sig['cv_ridge_all_features']['r2_oof']['est']:.3f}"
    )


def test_binary_anchor_auroc_and_r() -> None:
    rng = np.random.default_rng(42)
    n = 64
    y = np.array([0.0] * 32 + [1.0] * 32)
    s = np.where(y > 0.5, 1.5, -1.5) + rng.normal(scale=0.5, size=n)
    boot = CM.make_boot_indices(n, n_boot=200, seed=5)
    perm = CM.make_perm_indices(n, n_perm=200, seed=6)
    res = DL.eval_binary_anchor(s, y, boot, perm)
    assert res["auroc"]["est"] > 0.95
    assert res["r"]["est"] > 0.80
    assert abs(res["perm_null_auroc"]["mean"] - 0.5) < 0.05
    print(f"binary_anchor PASS: auroc={res['auroc']['est']:.3f}, r={res['r']['est']:.3f}")


def test_surface_residualization_removes_surface_confound() -> None:
    rng = np.random.default_rng(77)
    n, r = 64, 4
    surf = rng.normal(size=(n, 5))
    ben = rng.normal(size=(n, r))
    # X and Y driven purely by surface features (no true residual alignment!)
    W1 = rng.normal(size=(5, r))
    W2 = rng.normal(size=(5, r))
    X = surf @ W1 + 0.5 * ben + rng.normal(scale=0.3, size=(n, r))
    Y = surf @ W2 + 0.5 * ben + rng.normal(scale=0.3, size=(n, r))
    folds = CM.make_stratified_folds(["g"] * n, n_folds=5, seed=9)
    boot = CM.make_boot_indices(n, n_boot=100, seed=9)
    perm = CM.make_perm_indices(n, n_perm=100, seed=10)
    # Before surface control, benign-residualized CKA is high
    xr, _ = CM.benign_residualize_fit_apply(X, ben)
    yr, _ = CM.benign_residualize_fit_apply(Y, ben)
    cka_before = CM.unbiased_linear_cka(xr, yr)
    # After surface control, CKA collapses near 0
    res = DL.eval_covariate_residualized_subspace(X, Y, ben, ben, surf, folds, boot, perm)
    cka_after = res["unbiased_cka_ben_plus_surface"]["est"]["est"]
    assert cka_before > 0.40, f"Expected surface confound CKA > 0.40, got {cka_before}"
    assert cka_after < 0.15, f"Expected CKA after surface control < 0.15, got {cka_after}"
    print(f"surface_resid PASS: cka_before={cka_before:.3f} -> cka_after={cka_after:.3f}")


if __name__ == "__main__":
    test_sign_aligned_cca_recovers_latent_signal()
    test_fwer_max_abs_r_and_cv_ridge()
    test_binary_anchor_auroc_and_r()
    test_surface_residualization_removes_surface_confound()
    print("ALL test_crossmodel_decode_math PASS")
