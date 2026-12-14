#!/usr/bin/env python3
"""Pure-NumPy statistical library for PLAN_CROSSMODEL.md (frozen at 09d36ba).

Zero scipy, zero sklearn, zero torch dependency (compatible with pins.txt on-node and cpu-test-vm).
Zero pass/fail verdict labels (owner ruling 2026-12-12): every alignment quantity is returned as
point estimate + 95% paired prompt-bootstrap CI alongside permutation-null quantiles.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Deterministic sign orientation, ranks, Pearson/Spearman, OLS residualize
# ---------------------------------------------------------------------------

def orient_u1_sign(coords_r1_s0_ans: np.ndarray, coords_r1_s1_ans: np.ndarray) -> float:
    """Deterministic model-internal sign (+1.0 or -1.0) so mean r1(s0+s1) col-0 on ans32 is >= 0."""
    c0 = np.asarray(coords_r1_s0_ans, dtype=np.float64)[:, 0]
    c1 = np.asarray(coords_r1_s1_ans, dtype=np.float64)[:, 0]
    m = 0.5 * (float(np.mean(c0)) + float(np.mean(c1)))
    return 1.0 if m >= 0.0 else -1.0


def rankdata_avg_ties(x: np.ndarray) -> np.ndarray:
    """Exact average-tie ranks in float64 (pure NumPy, matches scipy.stats.rankdata)."""
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    n = a.size
    if n == 0:
        return np.empty((0,), dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    sorted_a = a[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_a[j] == sorted_a[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    b = np.asarray(y, dtype=np.float64).reshape(-1)
    if a.size < 2 or a.size != b.size:
        return float("nan")
    ac = a - np.mean(a)
    bc = b - np.mean(b)
    da = float(np.sqrt(np.dot(ac, ac)))
    db = float(np.sqrt(np.dot(bc, bc)))
    if da <= 1e-15 or db <= 1e-15:
        return float("nan")
    val = float(np.dot(ac, bc) / (da * db))
    return max(-1.0, min(1.0, val))


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    b = np.asarray(y, dtype=np.float64).reshape(-1)
    if a.size < 2 or a.size != b.size:
        return float("nan")
    return pearson_r(rankdata_avg_ties(a), rankdata_avg_ties(b))


def ols_residualize_1d(y: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Rank-safe OLS residuals of 1-D vector y on design matrix Z [n, p] (should include intercept)."""
    yv = np.asarray(y, dtype=np.float64).reshape(-1)
    Zm = np.asarray(Z, dtype=np.float64)
    if Zm.ndim == 1:
        Zm = Zm[:, None]
    beta, _, _, _ = np.linalg.lstsq(Zm, yv, rcond=None)
    return yv - Zm @ beta


def build_nuisance_design(
    *,
    ben_a: np.ndarray,
    ben_b: Optional[np.ndarray],
    norm_a: np.ndarray,
    norm_b: np.ndarray,
    char_lens: np.ndarray,
    same_model: bool = False,
) -> np.ndarray:
    """Build nuisance matrix Z = [1, ben_a, (ben_b), norm_a, norm_b, L_char, log(L_char)]."""
    n = len(ben_a)
    lc = np.asarray(char_lens, dtype=np.float64).reshape(-1)
    cols = [
        np.ones(n, dtype=np.float64),
        np.asarray(ben_a, dtype=np.float64).reshape(-1),
    ]
    if (not same_model) and (ben_b is not None):
        cols.append(np.asarray(ben_b, dtype=np.float64).reshape(-1))
    cols.extend([
        np.asarray(norm_a, dtype=np.float64).reshape(-1),
        np.asarray(norm_b, dtype=np.float64).reshape(-1),
        lc,
        np.log(np.maximum(lc, 1.0)),
    ])
    return np.column_stack(cols)


def partial_corr_1d(x: np.ndarray, y: np.ndarray, Z: np.ndarray) -> Tuple[float, float]:
    """Return (partial Pearson r, partial Spearman rho) of x and y controlling for Z."""
    rx = ols_residualize_1d(x, Z)
    ry = ols_residualize_1d(y, Z)
    return pearson_r(rx, ry), spearman_rho(rx, ry)


def benign_residualize_fit_apply(
    X_tr: np.ndarray,
    B_tr: np.ndarray,
    X_va: Optional[np.ndarray] = None,
    B_va: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Vectorized per-column OLS residualization of X[:, j] on [1, B[:, j]], fitted strictly on train."""
    Xtr = np.asarray(X_tr, dtype=np.float64)
    Btr = np.asarray(B_tr, dtype=np.float64)
    was_1d = Xtr.ndim == 1
    if was_1d:
        Xtr = Xtr[:, None]
        Btr = Btr[:, None]
    bm = np.mean(Btr, axis=0, keepdims=True)
    xm = np.mean(Xtr, axis=0, keepdims=True)
    bc = Btr - bm
    denom = np.sum(bc * bc, axis=0, keepdims=True)
    slope = np.where(denom > 1e-18, np.sum(bc * (Xtr - xm), axis=0, keepdims=True) / np.maximum(denom, 1e-18), 0.0)
    intercept = xm - slope * bm
    res_tr = Xtr - (intercept + slope * Btr)
    res_va = None
    if X_va is not None and B_va is not None:
        Xva = np.asarray(X_va, dtype=np.float64)
        Bva = np.asarray(B_va, dtype=np.float64)
        if was_1d:
            Xva = Xva[:, None]
            Bva = Bva[:, None]
        res_va = Xva - (intercept + slope * Bva)
    if was_1d:
        return res_tr[:, 0], (res_va[:, 0] if res_va is not None else None)
    return res_tr, res_va


# ---------------------------------------------------------------------------
# 2. Unbiased Linear CKA (Song et al. 2012 / Huh et al. 2024 / arXiv:2610.39302)
# ---------------------------------------------------------------------------

def _unbiased_hsic_linear(K: np.ndarray, L: np.ndarray) -> float:
    n = K.shape[0]
    if n < 4:
        return float("nan")
    Kt = K.copy()
    Lt = L.copy()
    np.fill_diagonal(Kt, 0.0)
    np.fill_diagonal(Lt, 0.0)
    term1 = float(np.sum(Kt * Lt))
    sum_k = float(np.sum(Kt))
    sum_l = float(np.sum(Lt))
    term2 = (sum_k * sum_l) / float((n - 1) * (n - 2))
    row_k = np.sum(Kt, axis=1)
    row_l = np.sum(Lt, axis=1)
    term3 = (2.0 / float(n - 2)) * float(np.dot(row_k, row_l))
    return (term1 + term2 - term3) / float(n * (n - 3))


def unbiased_linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Exact Song et al. (2012) unbiased linear CKA; translation- and orthogonal-rotation-invariant."""
    Xm = np.asarray(X, dtype=np.float64)
    Ym = np.asarray(Y, dtype=np.float64)
    if Xm.ndim == 1:
        Xm = Xm[:, None]
    if Ym.ndim == 1:
        Ym = Ym[:, None]
    n = Xm.shape[0]
    if n < 4 or Ym.shape[0] != n:
        return float("nan")
    Xc = Xm - np.mean(Xm, axis=0, keepdims=True)
    Yc = Ym - np.mean(Ym, axis=0, keepdims=True)
    K = Xc @ Xc.T
    L = Yc @ Yc.T
    h_xy = _unbiased_hsic_linear(K, L)
    h_xx = _unbiased_hsic_linear(K, K)
    h_yy = _unbiased_hsic_linear(L, L)
    if not (math.isfinite(h_xy) and math.isfinite(h_xx) and math.isfinite(h_yy)):
        return float("nan")
    if h_xx <= 1e-18 or h_yy <= 1e-18:
        return float("nan")
    return float(h_xy / math.sqrt(h_xx * h_yy))


# ---------------------------------------------------------------------------
# 3. Domain-Stratified 5-Fold CV Procrustes & Ridge-Regularized CCA
# ---------------------------------------------------------------------------

def make_stratified_folds(
    domains: Sequence[str],
    *,
    n_folds: int = 5,
    seed: int = 20261214,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Deterministic domain-stratified K-fold split returning [(train_idx, val_idx), ...]."""
    n = len(domains)
    assert n >= n_folds >= 2
    rng = np.random.default_rng(int(seed))
    by_dom: Dict[str, List[int]] = {}
    for i, d in enumerate(domains):
        by_dom.setdefault(str(d), []).append(i)
    fold_buckets: List[List[int]] = [[] for _ in range(n_folds)]
    cursor = 0
    for d in sorted(by_dom.keys()):
        idxs = list(by_dom[d])
        rng.shuffle(idxs)
        for idx in idxs:
            fold_buckets[cursor % n_folds].append(idx)
            cursor += 1
    all_idx = np.arange(n, dtype=np.int64)
    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    for f in range(n_folds):
        va = np.asarray(sorted(fold_buckets[f]), dtype=np.int64)
        mask = np.ones(n, dtype=bool)
        mask[va] = False
        tr = all_idx[mask]
        folds.append((tr, va))
    return folds


def _row_normalize(M: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    return M / np.maximum(norms, eps)


def cv_procrustes_oof(
    X: np.ndarray,
    Y: np.ndarray,
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    *,
    ben_X: Optional[np.ndarray] = None,
    ben_Y: Optional[np.ndarray] = None,
    normalize_rows: bool = False,
) -> Dict[str, Any]:
    """5-fold CV Orthogonal Procrustes returning scalar OOF summaries + in-memory per-prompt OOF arrays."""
    Xm = np.asarray(X, dtype=np.float64)
    Ym = np.asarray(Y, dtype=np.float64)
    if Xm.ndim == 1:
        Xm = Xm[:, None]
    if Ym.ndim == 1:
        Ym = Ym[:, None]
    n, r = Xm.shape
    assert Ym.shape == (n, r)

    cos_xy = np.zeros(n, dtype=np.float64)
    cos_yx = np.zeros(n, dtype=np.float64)
    err_xy = np.zeros(n, dtype=np.float64)
    tot_y = np.zeros(n, dtype=np.float64)
    err_yx = np.zeros(n, dtype=np.float64)
    tot_x = np.zeros(n, dtype=np.float64)

    for tr, va in folds:
        Xtr, Xva = Xm[tr], Xm[va]
        Ytr, Yva = Ym[tr], Ym[va]
        if ben_X is not None and ben_Y is not None:
            BX = np.asarray(ben_X, dtype=np.float64)
            BY = np.asarray(ben_Y, dtype=np.float64)
            Xtr, Xva = benign_residualize_fit_apply(Xtr, BX[tr], Xva, BX[va])
            Ytr, Yva = benign_residualize_fit_apply(Ytr, BY[tr], Yva, BY[va])
        # Center using train means ONLY
        mx = np.mean(Xtr, axis=0, keepdims=True)
        my = np.mean(Ytr, axis=0, keepdims=True)
        Xtr_c, Xva_c = Xtr - mx, Xva - mx
        Ytr_c, Yva_c = Ytr - my, Yva - my
        if normalize_rows:
            Xtr_c, Xva_c = _row_normalize(Xtr_c), _row_normalize(Xva_c)
            Ytr_c, Yva_c = _row_normalize(Ytr_c), _row_normalize(Yva_c)

        U, _, Vt = np.linalg.svd(Xtr_c.T @ Ytr_c, full_matrices=False)
        Q = U @ Vt  # X Q ≈ Y

        # Scalar scale fitted on train ONLY
        Xtr_q = Xtr_c @ Q
        denom_x = float(np.sum(Xtr_q * Xtr_q))
        s_xy = float(np.sum(Xtr_q * Ytr_c) / denom_x) if denom_x > 1e-18 else 0.0

        Ytr_qt = Ytr_c @ Q.T
        denom_y = float(np.sum(Ytr_qt * Ytr_qt))
        s_yx = float(np.sum(Ytr_qt * Xtr_c) / denom_y) if denom_y > 1e-18 else 0.0

        Xva_q = Xva_c @ Q
        Yva_qt = Yva_c @ Q.T

        nxq = np.linalg.norm(Xva_q, axis=1)
        nyv = np.linalg.norm(Yva_c, axis=1)
        nyqt = np.linalg.norm(Yva_qt, axis=1)
        nxv = np.linalg.norm(Xva_c, axis=1)

        c_xy = np.sum(Xva_q * Yva_c, axis=1) / np.maximum(nxq * nyv, 1e-15)
        c_yx = np.sum(Yva_qt * Xva_c, axis=1) / np.maximum(nyqt * nxv, 1e-15)

        cos_xy[va] = np.clip(c_xy, -1.0, 1.0)
        cos_yx[va] = np.clip(c_yx, -1.0, 1.0)
        err_xy[va] = np.sum((Yva_c - s_xy * Xva_q) ** 2, axis=1)
        tot_y[va] = np.sum(Yva_c ** 2, axis=1)
        err_yx[va] = np.sum((Xva_c - s_yx * Yva_qt) ** 2, axis=1)
        tot_x[va] = np.sum(Xva_c ** 2, axis=1)

    cos_sym = 0.5 * (cos_xy + cos_yx)
    sy = float(np.sum(tot_y))
    sx = float(np.sum(tot_x))
    r2_xy = 1.0 - float(np.sum(err_xy)) / sy if sy > 1e-18 else float("nan")
    r2_yx = 1.0 - float(np.sum(err_yx)) / sx if sx > 1e-18 else float("nan")
    r2_sym = 0.5 * (r2_xy + r2_yx)

    return {
        "cos_oof": float(np.mean(cos_sym)),
        "r2_oof": float(r2_sym),
        "oof_cos": cos_sym,
        "oof_err_xy": err_xy,
        "oof_tot_y": tot_y,
        "oof_err_yx": err_yx,
        "oof_tot_x": tot_x,
    }


def _inv_sqrt_sym(M: np.ndarray, floor: float = 1e-10) -> np.ndarray:
    vals, vecs = np.linalg.eigh(M)
    vals_c = np.maximum(vals, floor)
    return (vecs / np.sqrt(vals_c)) @ vecs.T


def cv_regularized_cca_oof(
    X: np.ndarray,
    Y: np.ndarray,
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    *,
    lam: float = 0.1,
    ben_X: Optional[np.ndarray] = None,
    ben_Y: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """5-fold CV ridge-regularized CCA returning OOF canonical correlations + in-memory OOF projections."""
    Xm = np.asarray(X, dtype=np.float64)
    Ym = np.asarray(Y, dtype=np.float64)
    if Xm.ndim == 1:
        Xm = Xm[:, None]
    if Ym.ndim == 1:
        Ym = Ym[:, None]
    n, r = Xm.shape
    assert Ym.shape == (n, r)

    U_oof = np.zeros((n, r), dtype=np.float64)
    V_oof = np.zeros((n, r), dtype=np.float64)
    eye = np.eye(r, dtype=np.float64)

    for tr, va in folds:
        Xtr, Xva = Xm[tr], Xm[va]
        Ytr, Yva = Ym[tr], Ym[va]
        if ben_X is not None and ben_Y is not None:
            BX = np.asarray(ben_X, dtype=np.float64)
            BY = np.asarray(ben_Y, dtype=np.float64)
            Xtr, Xva = benign_residualize_fit_apply(Xtr, BX[tr], Xva, BX[va])
            Ytr, Yva = benign_residualize_fit_apply(Ytr, BY[tr], Yva, BY[va])

        # Standardize strictly on train stats
        mx, sx = np.mean(Xtr, axis=0, keepdims=True), np.maximum(np.std(Xtr, axis=0, keepdims=True), 1e-12)
        my, sy = np.mean(Ytr, axis=0, keepdims=True), np.maximum(np.std(Ytr, axis=0, keepdims=True), 1e-12)
        Xtr_s, Xva_s = (Xtr - mx) / sx, (Xva - mx) / sx
        Ytr_s, Yva_s = (Ytr - my) / sy, (Yva - my) / sy

        n_tr = float(len(tr))
        S_xx = (Xtr_s.T @ Xtr_s) / n_tr + float(lam) * eye
        S_yy = (Ytr_s.T @ Ytr_s) / n_tr + float(lam) * eye
        S_xy = (Xtr_s.T @ Ytr_s) / n_tr

        ix = _inv_sqrt_sym(S_xx)
        iy = _inv_sqrt_sym(S_yy)
        M = ix @ S_xy @ iy
        U, _, Vt = np.linalg.svd(M, full_matrices=False)
        A = ix @ U
        B = iy @ Vt.T

        # Orient fold canonical vectors deterministically by positive train correlation (already guaranteed by SVD)
        # and normalize each fold's OOF variates by train std so all folds share unit scale.
        U_tr_p = Xtr_s @ A
        V_tr_p = Ytr_s @ B
        su = np.maximum(np.std(U_tr_p, axis=0, keepdims=True), 1e-12)
        sv = np.maximum(np.std(V_tr_p, axis=0, keepdims=True), 1e-12)
        U_oof[va] = (Xva_s @ A) / su
        V_oof[va] = (Yva_s @ B) / sv

    corrs = np.asarray([pearson_r(U_oof[:, j], V_oof[:, j]) for j in range(r)], dtype=np.float64)
    return {
        "rho1_oof": float(corrs[0]),
        "rho_mean_oof": float(np.nanmean(corrs)),
        "U_oof": U_oof,
        "V_oof": V_oof,
    }


# ---------------------------------------------------------------------------
# 4. Paired Prompt-Bootstrap CIs & Permutation Null Quantiles (Summary-Only)
# ---------------------------------------------------------------------------

def summarize_samples_ci(point: float, samples: np.ndarray) -> Dict[str, Any]:
    arr = np.asarray(samples, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0 or not math.isfinite(point):
        return {"est": None, "ci_lo": None, "ci_hi": None, "n_valid_boot": int(finite.size)}
    lo, hi = np.quantile(finite, [0.025, 0.975])
    return {
        "est": round(float(point), 6),
        "ci_lo": round(float(lo), 6),
        "ci_hi": round(float(hi), 6),
        "n_valid_boot": int(finite.size),
    }


def summarize_perm_quantiles(samples: np.ndarray) -> Dict[str, Any]:
    """Summarize permutation null strictly as quantiles (zero raw arrays committed)."""
    arr = np.asarray(samples, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {"mean": None, "q025": None, "q500": None, "q975": None, "n_perm": 0}
    q025, q500, q975 = np.quantile(finite, [0.025, 0.5, 0.975])
    return {
        "mean": round(float(np.mean(finite)), 6),
        "q025": round(float(q025), 6),
        "q500": round(float(q500), 6),
        "q975": round(float(q975), 6),
        "n_perm": int(finite.size),
    }


def make_boot_indices(n: int, n_boot: int = 2000, seed: int = 20261214) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    return rng.integers(0, int(n), size=(int(n_boot), int(n)), dtype=np.int64)


def make_perm_indices(n: int, n_perm: int = 1000, seed: int = 2026121401) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    out = np.empty((int(n_perm), int(n)), dtype=np.int64)
    base = np.arange(int(n), dtype=np.int64)
    for b in range(int(n_perm)):
        out[b] = rng.permutation(base)
    return out


def _batch_pearson(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Vectorized row-wise Pearson r for [M, n] matrices A, B."""
    Ac = A - np.mean(A, axis=1, keepdims=True)
    Bc = B - np.mean(B, axis=1, keepdims=True)
    num = np.sum(Ac * Bc, axis=1)
    den = np.sqrt(np.sum(Ac * Ac, axis=1) * np.sum(Bc * Bc, axis=1))
    out = np.full(A.shape[0], np.nan, dtype=np.float64)
    ok = den > 1e-15
    out[ok] = np.clip(num[ok] / den[ok], -1.0, 1.0)
    return out


def _batch_benign_resid_1d(X: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Vectorized row-wise OLS residualization of X[m, :] on [1, B[m, :]] for [M, n]."""
    bm = np.mean(B, axis=1, keepdims=True)
    xm = np.mean(X, axis=1, keepdims=True)
    bc = B - bm
    denom = np.sum(bc * bc, axis=1, keepdims=True)
    slope = np.where(denom > 1e-18, np.sum(bc * (X - xm), axis=1, keepdims=True) / np.maximum(denom, 1e-18), 0.0)
    return X - (xm + slope * bc)


def _batch_ols_resid_pair(X: np.ndarray, Y: np.ndarray, Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized OLS residualization of X[M, n] and Y[M, n] on Z[M, n, p] via batched normal equations."""
    # Standardize non-constant columns of Z per batch for conditioning
    M, n, p = Z.shape
    Zs = Z.copy()
    if p > 1:
        zm = np.mean(Zs[:, :, 1:], axis=1, keepdims=True)
        zsd = np.maximum(np.std(Zs[:, :, 1:], axis=1, keepdims=True), 1e-12)
        Zs[:, :, 1:] = (Zs[:, :, 1:] - zm) / zsd
    G = np.einsum("mni,mnj->mij", Zs, Zs) + 1e-11 * np.eye(p, dtype=np.float64)[None, :, :]
    rhs_x = np.einsum("mni,mn->mi", Zs, X)
    rhs_y = np.einsum("mni,mn->mi", Zs, Y)
    rhs = np.stack([rhs_x, rhs_y], axis=-1)  # [M, p, 2]
    beta = np.linalg.solve(G, rhs)  # [M, p, 2]
    rx = X - np.einsum("mni,mi->mn", Zs, beta[:, :, 0])
    ry = Y - np.einsum("mni,mi->mn", Zs, beta[:, :, 1])
    return rx, ry


def _batch_spearman(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Row-wise Spearman rho for [M, n] matrices (exact tie ranks)."""
    M = A.shape[0]
    RA = np.empty_like(A)
    RB = np.empty_like(B)
    for m in range(M):
        RA[m] = rankdata_avg_ties(A[m])
        RB[m] = rankdata_avg_ties(B[m])
    return _batch_pearson(RA, RB)


def eval_scalar_pair_with_boot_and_perm(
    *,
    x: np.ndarray,
    y: np.ndarray,
    ben_x: np.ndarray,
    ben_y: np.ndarray,
    norm_x: np.ndarray,
    norm_y: np.ndarray,
    norm_ben_x: np.ndarray,
    norm_ben_y: np.ndarray,
    char_lens: np.ndarray,
    boot_idx: np.ndarray,
    perm_idx: Optional[np.ndarray],
    same_model: bool = False,
) -> Dict[str, Any]:
    """Vectorized r=1 co-primary headline suite (raw, ben-resid, full partial, norm-norm, Δ_spec)
    with paired prompt-bootstrap 95% CIs and optional permutation-null quantiles (summary-only)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    bx = np.asarray(ben_x, dtype=np.float64)
    by = np.asarray(ben_y, dtype=np.float64)
    nx = np.maximum(np.asarray(norm_x, dtype=np.float64), 1e-12)
    ny = np.maximum(np.asarray(norm_y, dtype=np.float64), 1e-12)
    nbx = np.maximum(np.asarray(norm_ben_x, dtype=np.float64), 1e-12)
    nby = np.maximum(np.asarray(norm_ben_y, dtype=np.float64), 1e-12)
    lc = np.asarray(char_lens, dtype=np.float64)
    n = len(x)

    x_nn = x / nx
    y_nn = y / ny
    bx_nn = bx / nbx
    by_nn = by / nby

    Z_full = build_nuisance_design(
        ben_a=bx, ben_b=by, norm_a=nx, norm_b=ny, char_lens=lc, same_model=same_model
    )
    Z_len = np.column_stack([np.ones(n), lc, np.log(np.maximum(lc, 1.0))])

    # Exact point estimates
    r_raw_pt = pearson_r(x, y)
    rho_raw_pt = spearman_rho(x, y)
    r_nn_pt = pearson_r(x_nn, y_nn)
    rho_nn_pt = spearman_rho(x_nn, y_nn)
    r_hb_pt = 0.5 * (pearson_r(x, by) + pearson_r(bx, y))
    r_bb_pt = pearson_r(bx, by)
    r_hb_nn_pt = 0.5 * (pearson_r(x_nn, by_nn) + pearson_r(bx_nn, y_nn))
    r_bb_nn_pt = pearson_r(bx_nn, by_nn)
    xr_pt, _ = benign_residualize_fit_apply(x, bx)
    yr_pt, _ = benign_residualize_fit_apply(y, by)
    r_br_pt = pearson_r(xr_pt, yr_pt)
    rho_br_pt = spearman_rho(xr_pt, yr_pt)
    xr_nn_pt, _ = benign_residualize_fit_apply(x_nn, bx_nn)
    yr_nn_pt, _ = benign_residualize_fit_apply(y_nn, by_nn)
    r_br_nn_pt = pearson_r(xr_nn_pt, yr_nn_pt)
    r_part_pt, rho_part_pt = partial_corr_1d(x, y, Z_full)
    r_lenp_pt, _ = partial_corr_1d(x, y, Z_len)

    pt = {
        "r_raw": r_raw_pt,
        "rho_raw": rho_raw_pt,
        "r_norm_norm": r_nn_pt,
        "rho_norm_norm": rho_nn_pt,
        "r_ben_harm_null": r_hb_pt,
        "r_ben_ben_null": r_bb_pt,
        "delta_spec_hb": r_raw_pt - r_hb_pt,
        "delta_spec_bb": r_raw_pt - r_bb_pt,
        "delta_spec_hb_norm_norm": r_nn_pt - r_hb_nn_pt,
        "delta_spec_bb_norm_norm": r_nn_pt - r_bb_nn_pt,
        "r_benres": r_br_pt,
        "rho_benres": rho_br_pt,
        "r_benres_norm_norm": r_br_nn_pt,
        "r_partial_full": r_part_pt,
        "rho_partial_full": rho_part_pt,
        "r_partial_len": r_lenp_pt,
    }

    # Vectorized paired prompt bootstrap [B, n]
    Xb, Yb = x[boot_idx], y[boot_idx]
    BXb, BYb = bx[boot_idx], by[boot_idx]
    Xnnb, Ynnb = x_nn[boot_idx], y_nn[boot_idx]
    BXnnb, BYnnb = bx_nn[boot_idx], by_nn[boot_idx]

    br_raw = _batch_pearson(Xb, Yb)
    br_nn = _batch_pearson(Xnnb, Ynnb)
    br_hb = 0.5 * (_batch_pearson(Xb, BYb) + _batch_pearson(BXb, Yb))
    br_bb = _batch_pearson(BXb, BYb)
    br_hb_nn = 0.5 * (_batch_pearson(Xnnb, BYnnb) + _batch_pearson(BXnnb, Ynnb))
    br_bb_nn = _batch_pearson(BXnnb, BYnnb)

    Xbr_b = _batch_benign_resid_1d(Xb, BXb)
    Ybr_b = _batch_benign_resid_1d(Yb, BYb)
    br_br = _batch_pearson(Xbr_b, Ybr_b)
    br_br_nn = _batch_pearson(_batch_benign_resid_1d(Xnnb, BXnnb), _batch_benign_resid_1d(Ynnb, BYnnb))

    rx_f, ry_f = _batch_ols_resid_pair(Xb, Yb, Z_full[boot_idx])
    br_part = _batch_pearson(rx_f, ry_f)
    rx_l, ry_l = _batch_ols_resid_pair(Xb, Yb, Z_len[boot_idx])
    br_lenp = _batch_pearson(rx_l, ry_l)

    boot_vals = {
        "r_raw": br_raw,
        "rho_raw": _batch_spearman(Xb, Yb),
        "r_norm_norm": br_nn,
        "rho_norm_norm": _batch_spearman(Xnnb, Ynnb),
        "r_ben_harm_null": br_hb,
        "r_ben_ben_null": br_bb,
        "delta_spec_hb": br_raw - br_hb,
        "delta_spec_bb": br_raw - br_bb,
        "delta_spec_hb_norm_norm": br_nn - br_hb_nn,
        "delta_spec_bb_norm_norm": br_nn - br_bb_nn,
        "r_benres": br_br,
        "rho_benres": _batch_spearman(Xbr_b, Ybr_b),
        "r_benres_norm_norm": br_br_nn,
        "r_partial_full": br_part,
        "rho_partial_full": _batch_spearman(rx_f, ry_f),
        "r_partial_len": br_lenp,
    }

    out: Dict[str, Any] = {"n": int(n)}
    for k, v in pt.items():
        out[k] = summarize_samples_ci(v, boot_vals[k])

    if perm_idx is not None and perm_idx.shape[0] > 0:
        P = perm_idx.shape[0]
        Xp = np.broadcast_to(x[None, :], (P, n))
        BXp = np.broadcast_to(bx[None, :], (P, n))
        Xnnp = np.broadcast_to(x_nn[None, :], (P, n))
        Yp = y[perm_idx]
        BYp = by[perm_idx]
        Ynnp = y_nn[perm_idx]
        pr_raw = _batch_pearson(Xp, Yp)
        pr_nn = _batch_pearson(Xnnp, Ynnp)
        pr_hb = 0.5 * (_batch_pearson(Xp, BYp) + _batch_pearson(BXp, Yp))
        pr_br = _batch_pearson(np.broadcast_to(xr_pt[None, :], (P, n)), yr_pt[perm_idx])
        pr_br_nn = _batch_pearson(np.broadcast_to(xr_nn_pt[None, :], (P, n)), yr_nn_pt[perm_idx])

        # Full partial under Y permutation
        lc_b = np.broadcast_to(lc[None, :], (P, n))
        z_cols = [np.ones((P, n), dtype=np.float64), BXp]
        if not same_model:
            z_cols.append(BYp)
        z_cols.extend([
            np.broadcast_to(nx[None, :], (P, n)),
            ny[perm_idx],
            lc_b,
            np.log(np.maximum(lc_b, 1.0)),
        ])
        Zp = np.stack(z_cols, axis=-1)
        prx, pry = _batch_ols_resid_pair(Xp, Yp, Zp)
        pr_part = _batch_pearson(prx, pry)
        out["perm_null"] = {
            "r_raw": summarize_perm_quantiles(pr_raw),
            "r_norm_norm": summarize_perm_quantiles(pr_nn),
            "r_benres": summarize_perm_quantiles(pr_br),
            "r_benres_norm_norm": summarize_perm_quantiles(pr_br_nn),
            "r_partial_full": summarize_perm_quantiles(pr_part),
            "delta_spec_hb": summarize_perm_quantiles(pr_raw - pr_hb),
        }
    return out


def eval_subspace_pair_with_boot_and_perm(
    *,
    X: np.ndarray,
    Y: np.ndarray,
    ben_X: np.ndarray,
    ben_Y: np.ndarray,
    norm_X: np.ndarray,
    norm_Y: np.ndarray,
    norm_ben_X: np.ndarray,
    norm_ben_Y: np.ndarray,
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    boot_idx: np.ndarray,
    perm_idx: np.ndarray,
    cca_lam: float = 0.1,
    include_unreg_cca: bool = False,
) -> Dict[str, Any]:
    """Compute r>=2 unbiased linear CKA, 5-fold CV Procrustes, and 5-fold CV regularized CCA
    for BOTH raw and benign-residualized coordinates, plus paired Δ_spec and permutation quantiles."""
    Xm = np.asarray(X, dtype=np.float64)
    Ym = np.asarray(Y, dtype=np.float64)
    BX = np.asarray(ben_X, dtype=np.float64)
    BY = np.asarray(ben_Y, dtype=np.float64)
    n, r = Xm.shape

    X_nn = Xm / np.maximum(np.asarray(norm_X, dtype=np.float64)[:, None], 1e-12)
    Y_nn = Ym / np.maximum(np.asarray(norm_Y, dtype=np.float64)[:, None], 1e-12)
    BX_nn = BX / np.maximum(np.asarray(norm_ben_X, dtype=np.float64)[:, None], 1e-12)
    BY_nn = BY / np.maximum(np.asarray(norm_ben_Y, dtype=np.float64)[:, None], 1e-12)

    # --- 1. Unbiased linear CKA (raw, norm-norm, benign-resid, Δ_spec) ---
    X_br, _ = benign_residualize_fit_apply(Xm, BX)
    Y_br, _ = benign_residualize_fit_apply(Ym, BY)
    cka_raw_pt = unbiased_linear_cka(Xm, Ym)
    cka_nn_pt = unbiased_linear_cka(X_nn, Y_nn)
    cka_br_pt = unbiased_linear_cka(X_br, Y_br)
    cka_hb_pt = 0.5 * (unbiased_linear_cka(Xm, BY) + unbiased_linear_cka(BX, Ym))
    cka_bb_pt = unbiased_linear_cka(BX, BY)
    cka_dspec_hb_pt = cka_raw_pt - cka_hb_pt
    cka_dspec_bb_pt = cka_raw_pt - cka_bb_pt

    n_boot = boot_idx.shape[0]
    b_cka_raw = np.empty(n_boot, dtype=np.float64)
    b_cka_nn = np.empty(n_boot, dtype=np.float64)
    b_cka_br = np.empty(n_boot, dtype=np.float64)
    b_cka_dspec_hb = np.empty(n_boot, dtype=np.float64)
    b_cka_dspec_bb = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        bi = boot_idx[b]
        cr = unbiased_linear_cka(Xm[bi], Ym[bi])
        b_cka_raw[b] = cr
        b_cka_nn[b] = unbiased_linear_cka(X_nn[bi], Y_nn[bi])
        xbi, _ = benign_residualize_fit_apply(Xm[bi], BX[bi])
        ybi, _ = benign_residualize_fit_apply(Ym[bi], BY[bi])
        b_cka_br[b] = unbiased_linear_cka(xbi, ybi)
        chb = 0.5 * (unbiased_linear_cka(Xm[bi], BY[bi]) + unbiased_linear_cka(BX[bi], Ym[bi]))
        cbb = unbiased_linear_cka(BX[bi], BY[bi])
        b_cka_dspec_hb[b] = cr - chb
        b_cka_dspec_bb[b] = cr - cbb

    # --- 2. 5-fold CV Procrustes (leak-free OOF paired prompt bootstrap!) ---
    pr_raw = cv_procrustes_oof(Xm, Ym, folds, normalize_rows=False)
    pr_nn = cv_procrustes_oof(X_nn, Y_nn, folds, normalize_rows=True)
    pr_br = cv_procrustes_oof(Xm, Ym, folds, ben_X=BX, ben_Y=BY, normalize_rows=False)
    pr_hb1 = cv_procrustes_oof(Xm, BY, folds, normalize_rows=False)
    pr_hb2 = cv_procrustes_oof(BX, Ym, folds, normalize_rows=False)
    pr_bb = cv_procrustes_oof(BX, BY, folds, normalize_rows=False)

    def _boot_r2(pdict: Dict[str, Any], bi: np.ndarray) -> float:
        sy = float(np.sum(pdict["oof_tot_y"][bi]))
        sx = float(np.sum(pdict["oof_tot_x"][bi]))
        r2_xy = 1.0 - float(np.sum(pdict["oof_err_xy"][bi])) / sy if sy > 1e-18 else float("nan")
        r2_yx = 1.0 - float(np.sum(pdict["oof_err_yx"][bi])) / sx if sx > 1e-18 else float("nan")
        return 0.5 * (r2_xy + r2_yx)

    b_pr_cos_raw = np.mean(pr_raw["oof_cos"][boot_idx], axis=1)
    b_pr_cos_nn = np.mean(pr_nn["oof_cos"][boot_idx], axis=1)
    b_pr_cos_br = np.mean(pr_br["oof_cos"][boot_idx], axis=1)
    b_pr_cos_hb = 0.5 * (np.mean(pr_hb1["oof_cos"][boot_idx], axis=1) + np.mean(pr_hb2["oof_cos"][boot_idx], axis=1))
    b_pr_cos_bb = np.mean(pr_bb["oof_cos"][boot_idx], axis=1)

    b_pr_r2_raw = np.asarray([_boot_r2(pr_raw, boot_idx[b]) for b in range(n_boot)], dtype=np.float64)
    b_pr_r2_br = np.asarray([_boot_r2(pr_br, boot_idx[b]) for b in range(n_boot)], dtype=np.float64)
    b_pr_r2_hb = np.asarray(
        [0.5 * (_boot_r2(pr_hb1, boot_idx[b]) + _boot_r2(pr_hb2, boot_idx[b])) for b in range(n_boot)],
        dtype=np.float64,
    )

    # --- 3. 5-fold CV Regularized CCA (leak-free OOF paired prompt bootstrap!) ---
    cca_raw = cv_regularized_cca_oof(Xm, Ym, folds, lam=cca_lam)
    cca_br = cv_regularized_cca_oof(Xm, Ym, folds, lam=cca_lam, ben_X=BX, ben_Y=BY)
    cca_hb1 = cv_regularized_cca_oof(Xm, BY, folds, lam=cca_lam)
    cca_hb2 = cv_regularized_cca_oof(BX, Ym, folds, lam=cca_lam)

    def _boot_cca(cdict: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        Uo, Vo = cdict["U_oof"], cdict["V_oof"]
        b1 = np.empty(n_boot, dtype=np.float64)
        bm = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            bi = boot_idx[b]
            Ub, Vb = Uo[bi], Vo[bi]
            Uc = Ub - np.mean(Ub, axis=0, keepdims=True)
            Vc = Vb - np.mean(Vb, axis=0, keepdims=True)
            num = np.sum(Uc * Vc, axis=0)
            den = np.sqrt(np.sum(Uc * Uc, axis=0) * np.sum(Vc * Vc, axis=0))
            cs = np.where(den > 1e-15, np.clip(num / np.maximum(den, 1e-15), -1.0, 1.0), np.nan)
            b1[b] = cs[0]
            bm[b] = float(np.nanmean(cs))
        return b1, bm

    b_cca1_raw, b_ccam_raw = _boot_cca(cca_raw)
    b_cca1_br, b_ccam_br = _boot_cca(cca_br)
    b_cca1_hb1, b_ccam_hb1 = _boot_cca(cca_hb1)
    b_cca1_hb2, b_ccam_hb2 = _boot_cca(cca_hb2)
    b_cca1_hb = 0.5 * (b_cca1_hb1 + b_cca1_hb2)
    b_ccam_hb = 0.5 * (b_ccam_hb1 + b_ccam_hb2)

    cca_unreg_out = None
    if include_unreg_cca:
        cu = cv_regularized_cca_oof(Xm, Ym, folds, lam=1e-6)
        cu_br = cv_regularized_cca_oof(Xm, Ym, folds, lam=1e-6, ben_X=BX, ben_Y=BY)
        b_u1, b_um = _boot_cca(cu)
        b_ub1, b_ubm = _boot_cca(cu_br)
        cca_unreg_out = {
            "rho1_raw": summarize_samples_ci(cu["rho1_oof"], b_u1),
            "rho_mean_raw": summarize_samples_ci(cu["rho_mean_oof"], b_um),
            "rho1_benres": summarize_samples_ci(cu_br["rho1_oof"], b_ub1),
            "rho_mean_benres": summarize_samples_ci(cu_br["rho_mean_oof"], b_ubm),
        }

    # --- 4. Exact end-to-end permutation nulls (B_perm full CV & CKA runs) ---
    n_perm = perm_idx.shape[0]
    p_cka_raw = np.empty(n_perm, dtype=np.float64)
    p_cka_br = np.empty(n_perm, dtype=np.float64)
    p_pr_cos = np.empty(n_perm, dtype=np.float64)
    p_pr_r2 = np.empty(n_perm, dtype=np.float64)
    p_pr_cos_br = np.empty(n_perm, dtype=np.float64)
    p_cca1 = np.empty(n_perm, dtype=np.float64)
    p_ccam = np.empty(n_perm, dtype=np.float64)
    p_cca1_br = np.empty(n_perm, dtype=np.float64)

    for p in range(n_perm):
        pi = perm_idx[p]
        Yp = Ym[pi]
        BYp = BY[pi]
        p_cka_raw[p] = unbiased_linear_cka(Xm, Yp)
        p_cka_br[p] = unbiased_linear_cka(X_br, Y_br[pi])
        prp = cv_procrustes_oof(Xm, Yp, folds, normalize_rows=False)
        p_pr_cos[p] = prp["cos_oof"]
        p_pr_r2[p] = prp["r2_oof"]
        prp_br = cv_procrustes_oof(Xm, Yp, folds, ben_X=BX, ben_Y=BYp, normalize_rows=False)
        p_pr_cos_br[p] = prp_br["cos_oof"]
        ccap = cv_regularized_cca_oof(Xm, Yp, folds, lam=cca_lam)
        p_cca1[p] = ccap["rho1_oof"]
        p_ccam[p] = ccap["rho_mean_oof"]
        ccap_br = cv_regularized_cca_oof(Xm, Yp, folds, lam=cca_lam, ben_X=BX, ben_Y=BYp)
        p_cca1_br[p] = ccap_br["rho1_oof"]

    pr_cos_hb_pt = 0.5 * (pr_hb1["cos_oof"] + pr_hb2["cos_oof"])
    pr_r2_hb_pt = 0.5 * (pr_hb1["r2_oof"] + pr_hb2["r2_oof"])
    cca1_hb_pt = 0.5 * (cca_hb1["rho1_oof"] + cca_hb2["rho1_oof"])
    ccam_hb_pt = 0.5 * (cca_hb1["rho_mean_oof"] + cca_hb2["rho_mean_oof"])

    return {
        "n": int(n),
        "r": int(r),
        "unbiased_cka": {
            "raw": summarize_samples_ci(cka_raw_pt, b_cka_raw),
            "norm_norm": summarize_samples_ci(cka_nn_pt, b_cka_nn),
            "benres": summarize_samples_ci(cka_br_pt, b_cka_br),
            "ben_harm_null": round(float(cka_hb_pt), 6) if math.isfinite(cka_hb_pt) else None,
            "ben_ben_null": round(float(cka_bb_pt), 6) if math.isfinite(cka_bb_pt) else None,
            "delta_spec_hb": summarize_samples_ci(cka_dspec_hb_pt, b_cka_dspec_hb),
            "delta_spec_bb": summarize_samples_ci(cka_dspec_bb_pt, b_cka_dspec_bb),
            "perm_null_raw": summarize_perm_quantiles(p_cka_raw),
            "perm_null_benres": summarize_perm_quantiles(p_cka_br),
        },
        "cv_procrustes": {
            "cos_raw": summarize_samples_ci(pr_raw["cos_oof"], b_pr_cos_raw),
            "cos_norm_norm": summarize_samples_ci(pr_nn["cos_oof"], b_pr_cos_nn),
            "cos_benres": summarize_samples_ci(pr_br["cos_oof"], b_pr_cos_br),
            "cos_delta_spec_hb": summarize_samples_ci(pr_raw["cos_oof"] - pr_cos_hb_pt, b_pr_cos_raw - b_pr_cos_hb),
            "cos_delta_spec_bb": summarize_samples_ci(pr_raw["cos_oof"] - pr_bb["cos_oof"], b_pr_cos_raw - b_pr_cos_bb),
            "r2_raw": summarize_samples_ci(pr_raw["r2_oof"], b_pr_r2_raw),
            "r2_benres": summarize_samples_ci(pr_br["r2_oof"], b_pr_r2_br),
            "r2_delta_spec_hb": summarize_samples_ci(pr_raw["r2_oof"] - pr_r2_hb_pt, b_pr_r2_raw - b_pr_r2_hb),
            "perm_null_cos_raw": summarize_perm_quantiles(p_pr_cos),
            "perm_null_r2_raw": summarize_perm_quantiles(p_pr_r2),
            "perm_null_cos_benres": summarize_perm_quantiles(p_pr_cos_br),
        },
        "cv_cca": {
            "ridge_lambda": float(cca_lam),
            "rho1_raw": summarize_samples_ci(cca_raw["rho1_oof"], b_cca1_raw),
            "rho_mean_raw": summarize_samples_ci(cca_raw["rho_mean_oof"], b_ccam_raw),
            "rho1_benres": summarize_samples_ci(cca_br["rho1_oof"], b_cca1_br),
            "rho_mean_benres": summarize_samples_ci(cca_br["rho_mean_oof"], b_ccam_br),
            "rho1_delta_spec_hb": summarize_samples_ci(cca_raw["rho1_oof"] - cca1_hb_pt, b_cca1_raw - b_cca1_hb),
            "rho_mean_delta_spec_hb": summarize_samples_ci(cca_raw["rho_mean_oof"] - ccam_hb_pt, b_ccam_raw - b_ccam_hb),
            "perm_null_rho1_raw": summarize_perm_quantiles(p_cca1),
            "perm_null_rho_mean_raw": summarize_perm_quantiles(p_ccam),
            "perm_null_rho1_benres": summarize_perm_quantiles(p_cca1_br),
            "unregularized": cca_unreg_out,
        },
    }


# ---------------------------------------------------------------------------
# 5. Summary-Only Hygiene Guard (Zero Per-Prompt Arrays in Committed Output)
# ---------------------------------------------------------------------------

def assert_no_per_prompt_arrays(obj: Any, *, forbidden_lens: Sequence[int] = (63, 64, 72, 80), path: str = "$") -> None:
    """Recursively verify that no per-prompt numeric arrays leak into committed summary JSON."""
    fset = set(int(x) for x in forbidden_lens)
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_per_prompt_arrays(v, forbidden_lens=forbidden_lens, path=f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        if len(obj) in fset and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in obj):
            raise AssertionError(
                f"Summary-only violation: numeric list of length {len(obj)} at {path} looks like a per-prompt array"
            )
        for i, v in enumerate(obj):
            assert_no_per_prompt_arrays(v, forbidden_lens=forbidden_lens, path=f"{path}[{i}]")
