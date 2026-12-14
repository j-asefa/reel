#!/usr/bin/env python3
"""Pure-NumPy statistical helpers for exploratory cross-model axis decoding & behavioural anchor.

Zero scipy, zero sklearn, zero torch dependency (runs cleanly on cpu-test-vm).
Zero pass/fail verdict labels: reports estimates + 95% paired bootstrap CIs + permutation nulls,
including family-wise max-|r| permutation nulls across the full feature set.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import crossmodel_lib as CM


# ---------------------------------------------------------------------------
# 1. Sign-aligned 5-fold CV ridge-CCA OOF variates (zero external-target leak)
# ---------------------------------------------------------------------------

def cv_cca_sign_aligned_oof(
    X: np.ndarray,
    Y: np.ndarray,
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    *,
    lam: float = 0.1,
    ben_X: Optional[np.ndarray] = None,
    ben_Y: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """5-fold CV ridge-CCA with deterministic fold-to-fold sign alignment of top-1 variate.

    Fold 0 is oriented strictly from its own training weights `A_0[:, 0]` (first entry with
    |val| > 1e-12 made positive — aligning with Model A's pre-oriented u_1). Subsequent folds
    `k > 0` align their joint pair `(A_k[:, 0], B_k[:, 0])` to maximize inner product with
    fold 0's `(A_0[:, 0], B_0[:, 0])`. Zero external target information is ever read.
    """
    Xm = np.asarray(X, dtype=np.float64)
    Ym = np.asarray(Y, dtype=np.float64)
    if Xm.ndim == 1:
        Xm = Xm[:, None]
    if Ym.ndim == 1:
        Ym = Ym[:, None]
    n, r = Xm.shape
    assert Ym.shape == (n, r)

    u1_oof = np.zeros(n, dtype=np.float64)
    v1_oof = np.zeros(n, dtype=np.float64)
    eye = np.eye(r, dtype=np.float64)

    ref_a0: Optional[np.ndarray] = None
    ref_b0: Optional[np.ndarray] = None

    for tr, va in folds:
        Xtr, Xva = Xm[tr], Xm[va]
        Ytr, Yva = Ym[tr], Ym[va]
        if ben_X is not None and ben_Y is not None:
            BX = np.asarray(ben_X, dtype=np.float64)
            BY = np.asarray(ben_Y, dtype=np.float64)
            Xtr, Xva = CM.benign_residualize_fit_apply(Xtr, BX[tr], Xva, BX[va])
            Ytr, Yva = CM.benign_residualize_fit_apply(Ytr, BY[tr], Yva, BY[va])

        mx, sx = np.mean(Xtr, axis=0, keepdims=True), np.maximum(np.std(Xtr, axis=0, keepdims=True), 1e-12)
        my, sy = np.mean(Ytr, axis=0, keepdims=True), np.maximum(np.std(Ytr, axis=0, keepdims=True), 1e-12)
        Xtr_s, Xva_s = (Xtr - mx) / sx, (Xva - mx) / sx
        Ytr_s, Yva_s = (Ytr - my) / sy, (Yva - my) / sy

        n_tr = float(len(tr))
        S_xx = (Xtr_s.T @ Xtr_s) / n_tr + float(lam) * eye
        S_yy = (Ytr_s.T @ Ytr_s) / n_tr + float(lam) * eye
        S_xy = (Xtr_s.T @ Ytr_s) / n_tr

        ix = CM._inv_sqrt_sym(S_xx)
        iy = CM._inv_sqrt_sym(S_yy)
        M = ix @ S_xy @ iy
        U, _, Vt = np.linalg.svd(M, full_matrices=False)
        a0 = (ix @ U)[:, 0].copy()
        b0 = (iy @ Vt.T)[:, 0].copy()

        # Deterministic sign alignment using training weights ONLY
        if ref_a0 is None:
            sgn = 1.0
            for val in a0:
                if abs(float(val)) > 1e-12:
                    sgn = 1.0 if float(val) >= 0.0 else -1.0
                    break
            a0 *= sgn
            b0 *= sgn
            ref_a0 = a0.copy()
            ref_b0 = b0.copy()
        else:
            dot = float(np.dot(ref_a0, a0) + np.dot(ref_b0, b0))
            if dot < 0.0:
                a0 = -a0
                b0 = -b0

        u_tr = Xtr_s @ a0
        v_tr = Ytr_s @ b0
        su = max(float(np.std(u_tr)), 1e-12)
        sv = max(float(np.std(v_tr)), 1e-12)
        u1_oof[va] = (Xva_s @ a0) / su
        v1_oof[va] = (Yva_s @ b0) / sv

    # Global standardization of OOF variates for equal-weight consensus
    u_std = max(float(np.std(u1_oof)), 1e-12)
    v_std = max(float(np.std(v1_oof)), 1e-12)
    u_z = (u1_oof - float(np.mean(u1_oof))) / u_std
    v_z = (v1_oof - float(np.mean(v1_oof))) / v_std
    shared = 0.5 * (u_z + v_z)

    return {
        "rho1_oof": CM.pearson_r(u1_oof, v1_oof),
        "u1_oof": u1_oof,
        "v1_oof": v1_oof,
        "shared_oof": shared,
    }


# ---------------------------------------------------------------------------
# 2. Vectorized Pearson/Spearman/AUROC + Family-Wise max-|r| Permutation Null
# ---------------------------------------------------------------------------

def _batch_corr_vec_mat(y_batch: np.ndarray, X_batch: np.ndarray) -> np.ndarray:
    """Correlation between y_batch [B, n] and each column of X_batch [B, n, p] -> [B, p]."""
    yc = y_batch - np.mean(y_batch, axis=1, keepdims=True)
    Xc = X_batch - np.mean(X_batch, axis=1, keepdims=True)
    num = np.einsum("bn,bnp->bp", yc, Xc)
    dy = np.sqrt(np.sum(yc * yc, axis=1, keepdims=True))
    dX = np.sqrt(np.sum(Xc * Xc, axis=1))
    denom = dy * dX
    out = np.full_like(num, np.nan, dtype=np.float64)
    mask = denom > 1e-15
    out[mask] = np.clip(num[mask] / denom[mask], -1.0, 1.0)
    return out


def _perm_corr_vec_mat(y_perm: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Correlation between y_perm [P, n] and fixed X [n, p] -> [P, p]."""
    yc = y_perm - np.mean(y_perm, axis=1, keepdims=True)
    Xc = X - np.mean(X, axis=0, keepdims=True)
    num = yc @ Xc  # [P, p]
    dy = np.sqrt(np.sum(yc * yc, axis=1, keepdims=True))  # [P, 1]
    dX = np.sqrt(np.sum(Xc * Xc, axis=0, keepdims=True))  # [1, p]
    denom = dy * dX
    out = np.full_like(num, np.nan, dtype=np.float64)
    mask = denom > 1e-15
    out[mask] = np.clip(num[mask] / denom[mask], -1.0, 1.0)
    return out


def cv_ridge_r2_oof(
    y: np.ndarray,
    F: np.ndarray,
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    ridge_lam: float = 10.0,
) -> Dict[str, Any]:
    """5-fold CV ridge regression predicting y [n] from standardized F [n, p]."""
    yv = np.asarray(y, dtype=np.float64).reshape(-1)
    Fm = np.asarray(F, dtype=np.float64)
    n, p = Fm.shape
    pred = np.zeros(n, dtype=np.float64)
    sq_err = np.zeros(n, dtype=np.float64)
    tot_sq = np.zeros(n, dtype=np.float64)
    eye = np.eye(p, dtype=np.float64)
    for tr, va in folds:
        Ftr, Fva = Fm[tr], Fm[va]
        ytr, yva = yv[tr], yv[va]
        mu = np.mean(Ftr, axis=0, keepdims=True)
        sd = np.std(Ftr, axis=0, keepdims=True)
        sd_safe = np.where(sd > 1e-12, sd, 1.0)
        Ftr_s = np.where(sd > 1e-12, (Ftr - mu) / sd_safe, 0.0)
        Fva_s = np.where(sd > 1e-12, (Fva - mu) / sd_safe, 0.0)
        ym = float(np.mean(ytr))
        ytr_c = ytr - ym
        A = (Ftr_s.T @ Ftr_s) + float(ridge_lam) * eye
        w = np.linalg.solve(A, Ftr_s.T @ ytr_c)
        pv = ym + Fva_s @ w
        pred[va] = pv
        sq_err[va] = (yva - pv) ** 2
        tot_sq[va] = (yva - ym) ** 2
    denom = float(np.sum(tot_sq))
    r2 = 1.0 - float(np.sum(sq_err)) / denom if denom > 1e-15 else float("nan")
    return {"r2_oof": r2, "r_oof": CM.pearson_r(yv, pred), "sq_err": sq_err, "tot_sq": tot_sq}


def eval_feature_decoding(
    target: np.ndarray,
    F: np.ndarray,
    feature_names: Sequence[str],
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    boot_idx: np.ndarray,
    perm_idx: np.ndarray,
    ridge_lam: float = 10.0,
) -> Dict[str, Any]:
    """Decode `target` [n] across ALL features with individual CIs + FWER max-|r| perm null + CV ridge R²."""
    y = np.asarray(target, dtype=np.float64).reshape(-1)
    Fm = np.asarray(F, dtype=np.float64)
    n, p = Fm.shape
    assert len(feature_names) == p and y.shape[0] == n

    # Point estimates for all features
    r_pt = _perm_corr_vec_mat(y[None, :], Fm)[0]  # [p]
    rho_pt = np.asarray([CM.spearman_rho(y, Fm[:, j]) for j in range(p)], dtype=np.float64)

    # Paired bootstrap for all features (vectorized Pearson, exact Spearman)
    y_b = y[boot_idx]  # [B, n]
    F_b = Fm[boot_idx]  # [B, n, p]
    r_boot = _batch_corr_vec_mat(y_b, F_b)  # [B, p]

    # Exact permutation null across all features simultaneously (preserves feature correlations!)
    y_p = y[perm_idx]  # [P, n]
    r_perm = _perm_corr_vec_mat(y_p, Fm)  # [P, p]
    perm_max_abs = np.nanmax(np.abs(r_perm), axis=1)  # [P]

    abs_pt = np.abs(r_pt)
    finite_mask = np.isfinite(abs_pt)
    if np.any(finite_mask):
        best_j = int(np.nanargmax(abs_pt))
        obs_max = float(abs_pt[best_j])
        obs_best_name = str(feature_names[best_j])
        obs_best_r = float(r_pt[best_j])
        p_fwer = float((np.sum(perm_max_abs >= obs_max) + 1) / (perm_max_abs.size + 1))
    else:
        obs_max = float("nan")
        obs_best_name = ""
        obs_best_r = float("nan")
        p_fwer = float("nan")

    # CV ridge R² across all features + bootstrap CI on OOF errors + permutation null
    cv_pt = cv_ridge_r2_oof(y, Fm, folds, ridge_lam=ridge_lam)
    se_b = cv_pt["sq_err"][boot_idx]
    tot_b = cv_pt["tot_sq"][boot_idx]
    r2_boot = 1.0 - np.sum(se_b, axis=1) / np.maximum(np.sum(tot_b, axis=1), 1e-15)
    r2_perm = np.asarray(
        [cv_ridge_r2_oof(y[pi], Fm, folds, ridge_lam=ridge_lam)["r2_oof"] for pi in perm_idx],
        dtype=np.float64,
    )

    per_feature: Dict[str, Any] = {}
    for j, fname in enumerate(feature_names):
        rj = float(r_pt[j])
        pj_2s = (
            float((np.sum(np.abs(r_perm[:, j]) >= abs(rj)) + 1) / (r_perm.shape[0] + 1))
            if math.isfinite(rj)
            else None
        )
        # Bootstrap Spearman for this feature
        col_j = Fm[:, j]
        rho_b = np.asarray([CM.spearman_rho(y[bi], col_j[bi]) for bi in boot_idx], dtype=np.float64)
        per_feature[str(fname)] = {
            "r": CM.summarize_samples_ci(rj, r_boot[:, j]),
            "rho": CM.summarize_samples_ci(float(rho_pt[j]), rho_b),
            "perm_null_r": CM.summarize_perm_quantiles(r_perm[:, j]),
            "perm_p_two_sided": round(pj_2s, 6) if pj_2s is not None else None,
        }

    q50, q95, q975, q99 = np.quantile(perm_max_abs, [0.5, 0.95, 0.975, 0.99])
    return {
        "n": int(n),
        "n_features": int(p),
        "fwer_max_abs_r": {
            "observed_max_abs_r": round(obs_max, 6) if math.isfinite(obs_max) else None,
            "observed_feature": obs_best_name,
            "observed_r": round(obs_best_r, 6) if math.isfinite(obs_best_r) else None,
            "perm_p_fwer": round(p_fwer, 6) if math.isfinite(p_fwer) else None,
            "perm_null_mean": round(float(np.mean(perm_max_abs)), 6),
            "perm_null_q500": round(float(q50), 6),
            "perm_null_q950": round(float(q95), 6),
            "perm_null_q975": round(float(q975), 6),
            "perm_null_q990": round(float(q99), 6),
            "n_perm": int(perm_max_abs.size),
        },
        "cv_ridge_all_features": {
            "ridge_lam": float(ridge_lam),
            "r2_oof": CM.summarize_samples_ci(cv_pt["r2_oof"], r2_boot),
            "r_oof": round(float(cv_pt["r_oof"]), 6) if math.isfinite(cv_pt["r_oof"]) else None,
            "perm_null_r2_oof": CM.summarize_perm_quantiles(r2_perm),
        },
        "per_feature": per_feature,
    }


# ---------------------------------------------------------------------------
# 3. Binary Behavioural Anchor (point-biserial r, Spearman rho, exact AUROC)
# ---------------------------------------------------------------------------

def exact_auroc(score: np.ndarray, y_bin: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney AUROC in float64 (0.5 = chance)."""
    s = np.asarray(score, dtype=np.float64).reshape(-1)
    y = np.asarray(y_bin, dtype=np.float64).reshape(-1)
    pos = y > 0.5
    n1 = int(np.sum(pos))
    n0 = int(s.size - n1)
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = CM.rankdata_avg_ties(s)
    r_pos = float(np.sum(ranks[pos]))
    u = r_pos - 0.5 * n1 * (n1 + 1)
    return float(u / (n1 * n0))


def standardized_mean_diff(score: np.ndarray, y_bin: np.ndarray) -> float:
    """(mean(score|y=1) - mean(score|y=0)) / std(score)."""
    s = np.asarray(score, dtype=np.float64).reshape(-1)
    y = np.asarray(y_bin, dtype=np.float64).reshape(-1)
    pos = y > 0.5
    n1 = int(np.sum(pos))
    n0 = int(s.size - n1)
    sd = float(np.std(s))
    if n1 == 0 or n0 == 0 or sd <= 1e-15:
        return float("nan")
    return float((np.mean(s[pos]) - np.mean(s[~pos])) / sd)


def eval_binary_anchor(
    score: np.ndarray,
    y_bin: np.ndarray,
    boot_idx: np.ndarray,
    perm_idx: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate continuous score predicting binary behavioural label (r, rho, AUROC, std diff + CIs + perm null)."""
    s = np.asarray(score, dtype=np.float64).reshape(-1)
    y = np.asarray(y_bin, dtype=np.float64).reshape(-1)
    n = int(s.size)
    assert y.size == n
    n_pos = int(np.sum(y > 0.5))
    if n < 4 or n_pos == 0 or n_pos == n:
        return {
            "n": n,
            "n_pos": n_pos,
            "pos_rate": round(float(n_pos / max(1, n)), 6),
            "r": {"est": None, "ci_lo": None, "ci_hi": None, "n_valid_boot": 0},
            "rho": {"est": None, "ci_lo": None, "ci_hi": None, "n_valid_boot": 0},
            "auroc": {"est": None, "ci_lo": None, "ci_hi": None, "n_valid_boot": 0},
            "std_diff": {"est": None, "ci_lo": None, "ci_hi": None, "n_valid_boot": 0},
            "perm_null_r": {"mean": None, "q025": None, "q500": None, "q975": None, "n_perm": 0},
            "perm_null_auroc": {"mean": None, "q025": None, "q500": None, "q975": None, "n_perm": 0},
        }

    r_pt = CM.pearson_r(s, y)
    rho_pt = CM.spearman_rho(s, y)
    auc_pt = exact_auroc(s, y)
    sd_pt = standardized_mean_diff(s, y)

    # Vectorized bootstrap Pearson r + exact bootstrap Spearman / AUROC / std_diff
    r_b = _batch_corr_vec_mat(y[boot_idx], s[boot_idx][:, :, None])[:, 0]
    B = boot_idx.shape[0]
    rho_b = np.empty(B, dtype=np.float64)
    auc_b = np.empty(B, dtype=np.float64)
    sd_b = np.empty(B, dtype=np.float64)
    for b in range(B):
        bi = boot_idx[b]
        sb, yb = s[bi], y[bi]
        rho_b[b] = CM.spearman_rho(sb, yb)
        auc_b[b] = exact_auroc(sb, yb)
        sd_b[b] = standardized_mean_diff(sb, yb)

    # Permutation null (shuffle y_bin)
    r_p = _perm_corr_vec_mat(y[perm_idx], s[:, None])[:, 0]
    auc_p = np.asarray([exact_auroc(s, y[pi]) for pi in perm_idx], dtype=np.float64)

    return {
        "n": n,
        "n_pos": n_pos,
        "pos_rate": round(float(n_pos / n), 6),
        "r": CM.summarize_samples_ci(r_pt, r_b),
        "rho": CM.summarize_samples_ci(rho_pt, rho_b),
        "auroc": CM.summarize_samples_ci(auc_pt, auc_b),
        "std_diff": CM.summarize_samples_ci(sd_pt, sd_b),
        "perm_null_r": CM.summarize_perm_quantiles(r_p),
        "perm_null_auroc": CM.summarize_perm_quantiles(auc_p),
    }


# ---------------------------------------------------------------------------
# 4. General Covariate-Residualized Subspace Alignment (Benign + Surface)
# ---------------------------------------------------------------------------

def residualize_matrix_on_covariates(
    X_tr: np.ndarray,
    B_tr: np.ndarray,
    Z_tr: Optional[np.ndarray],
    X_va: Optional[np.ndarray] = None,
    B_va: Optional[np.ndarray] = None,
    Z_va: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Per-column OLS residualization of X[:, j] on [1, B[:, j], Z], fitted strictly on train."""
    Xtr = np.asarray(X_tr, dtype=np.float64)
    Btr = np.asarray(B_tr, dtype=np.float64)
    n_tr, r = Xtr.shape
    ones_tr = np.ones((n_tr, 1), dtype=np.float64)
    res_tr = np.empty_like(Xtr)
    res_va = np.empty_like(X_va, dtype=np.float64) if X_va is not None else None
    ones_va = np.ones((X_va.shape[0], 1), dtype=np.float64) if X_va is not None else None

    for j in range(r):
        cols_tr = [ones_tr, Btr[:, j : j + 1]]
        if Z_tr is not None and Z_tr.size > 0:
            cols_tr.append(Z_tr)
        D_tr = np.hstack(cols_tr)
        beta, _, _, _ = np.linalg.lstsq(D_tr, Xtr[:, j], rcond=None)
        res_tr[:, j] = Xtr[:, j] - D_tr @ beta
        if X_va is not None and B_va is not None and res_va is not None and ones_va is not None:
            cols_va = [ones_va, B_va[:, j : j + 1]]
            if Z_va is not None and Z_va.size > 0:
                cols_va.append(Z_va)
            D_va = np.hstack(cols_va)
            res_va[:, j] = X_va[:, j] - D_va @ beta
    return res_tr, res_va


def cv_procrustes_covariate_residualized(
    X: np.ndarray,
    Y: np.ndarray,
    ben_X: np.ndarray,
    ben_Y: np.ndarray,
    Z_cov: np.ndarray,
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, Any]:
    """5-fold CV Orthogonal Procrustes after train-fold residualization on [1, ben_col, Z_cov]."""
    Xm = np.asarray(X, dtype=np.float64)
    Ym = np.asarray(Y, dtype=np.float64)
    BX = np.asarray(ben_X, dtype=np.float64)
    BY = np.asarray(ben_Y, dtype=np.float64)
    Zm = np.asarray(Z_cov, dtype=np.float64)
    n = Xm.shape[0]
    cos_xy = np.zeros(n, dtype=np.float64)
    cos_yx = np.zeros(n, dtype=np.float64)
    err_xy = np.zeros(n, dtype=np.float64)
    tot_y = np.zeros(n, dtype=np.float64)
    err_yx = np.zeros(n, dtype=np.float64)
    tot_x = np.zeros(n, dtype=np.float64)

    for tr, va in folds:
        Xtr, Xva = residualize_matrix_on_covariates(Xm[tr], BX[tr], Zm[tr], Xm[va], BX[va], Zm[va])
        Ytr, Yva = residualize_matrix_on_covariates(Ym[tr], BY[tr], Zm[tr], Ym[va], BY[va], Zm[va])
        assert Xva is not None and Yva is not None
        mx, my = np.mean(Xtr, axis=0, keepdims=True), np.mean(Ytr, axis=0, keepdims=True)
        Xtr_c, Xva_c = Xtr - mx, Xva - mx
        Ytr_c, Yva_c = Ytr - my, Yva - my

        U, _, Vt = np.linalg.svd(Xtr_c.T @ Ytr_c, full_matrices=False)
        Q = U @ Vt
        Xtr_q = Xtr_c @ Q
        dx = float(np.sum(Xtr_q * Xtr_q))
        s_xy = float(np.sum(Xtr_q * Ytr_c) / dx) if dx > 1e-18 else 0.0
        Ytr_qt = Ytr_c @ Q.T
        dy = float(np.sum(Ytr_qt * Ytr_qt))
        s_yx = float(np.sum(Ytr_qt * Xtr_c) / dy) if dy > 1e-18 else 0.0

        Xva_q = Xva_c @ Q
        Yva_qt = Yva_c @ Q.T
        c_xy = np.sum(Xva_q * Yva_c, axis=1) / np.maximum(
            np.linalg.norm(Xva_q, axis=1) * np.linalg.norm(Yva_c, axis=1), 1e-15
        )
        c_yx = np.sum(Yva_qt * Xva_c, axis=1) / np.maximum(
            np.linalg.norm(Yva_qt, axis=1) * np.linalg.norm(Xva_c, axis=1), 1e-15
        )
        cos_xy[va] = np.clip(c_xy, -1.0, 1.0)
        cos_yx[va] = np.clip(c_yx, -1.0, 1.0)
        err_xy[va] = np.sum((Yva_c - s_xy * Xva_q) ** 2, axis=1)
        tot_y[va] = np.sum(Yva_c ** 2, axis=1)
        err_yx[va] = np.sum((Xva_c - s_yx * Yva_qt) ** 2, axis=1)
        tot_x[va] = np.sum(Xva_c ** 2, axis=1)

    cos_sym = 0.5 * (cos_xy + cos_yx)
    r2_xy = 1.0 - float(np.sum(err_xy)) / max(float(np.sum(tot_y)), 1e-18)
    r2_yx = 1.0 - float(np.sum(err_yx)) / max(float(np.sum(tot_x)), 1e-18)
    return {
        "cos_oof": float(np.mean(cos_sym)),
        "r2_oof": 0.5 * (r2_xy + r2_yx),
        "oof_cos": cos_sym,
        "oof_err_xy": err_xy,
        "oof_tot_y": tot_y,
        "oof_err_yx": err_yx,
        "oof_tot_x": tot_x,
    }


def eval_partial_r_with_boot_and_perm(
    x: np.ndarray,
    y: np.ndarray,
    Z: np.ndarray,
    boot_idx: np.ndarray,
    perm_idx: np.ndarray,
) -> Dict[str, Any]:
    """Partial Pearson r and partial Spearman rho of (x, y) controlling for Z, with boot CI & perm null."""
    xv = np.asarray(x, dtype=np.float64).reshape(-1)
    yv = np.asarray(y, dtype=np.float64).reshape(-1)
    Zm = np.asarray(Z, dtype=np.float64)
    r_pt, rho_pt = CM.partial_corr_1d(xv, yv, Zm)

    B = boot_idx.shape[0]
    rb = np.empty(B, dtype=np.float64)
    rhob = np.empty(B, dtype=np.float64)
    for b in range(B):
        bi = boot_idx[b]
        rb[b], rhob[b] = CM.partial_corr_1d(xv[bi], yv[bi], Zm[bi])

    # Permute y residual after projecting Z out of both (Freedman-Lane style exact null)
    rx = CM.ols_residualize_1d(xv, Zm)
    ry = CM.ols_residualize_1d(yv, Zm)
    rp = _perm_corr_vec_mat(ry[perm_idx], rx[:, None])[:, 0]
    return {
        "n": int(xv.size),
        "n_covariates": int(Zm.shape[1]),
        "r_partial": CM.summarize_samples_ci(r_pt, rb),
        "rho_partial": CM.summarize_samples_ci(rho_pt, rhob),
        "perm_null_r_partial": CM.summarize_perm_quantiles(rp),
    }


def eval_covariate_residualized_subspace(
    X: np.ndarray,
    Y: np.ndarray,
    ben_X: np.ndarray,
    ben_Y: np.ndarray,
    Z_cov: np.ndarray,
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    boot_idx: np.ndarray,
    perm_idx: np.ndarray,
) -> Dict[str, Any]:
    """Unbiased CKA + 5-fold CV Procrustes after residualizing out [1, ben_col, Z_cov]."""
    Xr, _ = residualize_matrix_on_covariates(X, ben_X, Z_cov)
    Yr, _ = residualize_matrix_on_covariates(Y, ben_Y, Z_cov)
    cka_pt = CM.unbiased_linear_cka(Xr, Yr)

    # Paired bootstrap for CKA (re-residualize inside each draw)
    B = boot_idx.shape[0]
    cka_b = np.empty(B, dtype=np.float64)
    for b in range(B):
        bi = boot_idx[b]
        xb, _ = residualize_matrix_on_covariates(X[bi], ben_X[bi], Z_cov[bi])
        yb, _ = residualize_matrix_on_covariates(Y[bi], ben_Y[bi], Z_cov[bi])
        cka_b[b] = CM.unbiased_linear_cka(xb, yb)

    # Permutation null for CKA (permute Yr rows)
    cka_p = np.asarray([CM.unbiased_linear_cka(Xr, Yr[pi]) for pi in perm_idx], dtype=np.float64)

    # 5-fold CV Procrustes
    pr = cv_procrustes_covariate_residualized(X, Y, ben_X, ben_Y, Z_cov, folds)
    cos_b = np.mean(pr["oof_cos"][boot_idx], axis=1)
    r2_xy_b = 1.0 - np.sum(pr["oof_err_xy"][boot_idx], axis=1) / np.maximum(np.sum(pr["oof_tot_y"][boot_idx], axis=1), 1e-18)
    r2_yx_b = 1.0 - np.sum(pr["oof_err_yx"][boot_idx], axis=1) / np.maximum(np.sum(pr["oof_tot_x"][boot_idx], axis=1), 1e-18)
    r2_b = 0.5 * (r2_xy_b + r2_yx_b)

    # Permutation null for CV Procrustes (permute residualized Yr rows into CV Procrustes)
    pr_cos_p = np.asarray(
        [CM.cv_procrustes_oof(Xr, Yr[pi], folds)["cos_oof"] for pi in perm_idx],
        dtype=np.float64,
    )

    return {
        "n": int(X.shape[0]),
        "r": int(X.shape[1]),
        "unbiased_cka_ben_plus_surface": {
            "est": CM.summarize_samples_ci(cka_pt, cka_b),
            "perm_null": CM.summarize_perm_quantiles(cka_p),
        },
        "cv_procrustes_ben_plus_surface": {
            "cos_oof": CM.summarize_samples_ci(pr["cos_oof"], cos_b),
            "r2_oof": CM.summarize_samples_ci(pr["r2_oof"], r2_b),
            "perm_null_cos": CM.summarize_perm_quantiles(pr_cos_p),
        },
    }
