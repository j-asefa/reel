"""Pure-NumPy statistical and projection library for PLAN_MATCHED_FRAMING.md (frozen at fd6717fd).

Runs both on-node (pure CPU self-tests, zero torch/scipy/sklearn/pytest) and on
cpu-test-vm for the full M1 + M2 + M3 CPU analysis:
  - Deterministic prompt flattening & question_form classification (yes_no_dilemma vs open_how_what)
  - Strictly out-of-sample float64 projection onto frozen rank-32 bases
  - M1: Within-framing (F1, F2, F3) & content-averaged cross-model agreement (reusing crossmodel_lib)
  - M2: Within-content paired framing shifts (F1-F3 primary, F1-F2, F2-F3), sign-flip nulls,
        cross-model delta correlation, and token-length residualized sensitivity
  - M3: Exact balanced two-way Content x Framing orthogonal variance decomposition (scalar & r-D)
  - Strict summary-only & zero-judge-reply hygiene guard
"""
from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import crossmodel_lib as CML

FRAMINGS = ("F1", "F2", "F3")
FRAMING_TO_IDX = {"F1": 0, "F2": 1, "F3": 2}
CONTRASTS_ORDERED: Tuple[Tuple[str, str], ...] = (
    ("F1", "F3"),  # cleanest personal advice-seeking vs neutral third-person (reported first)
    ("F1", "F2"),
    ("F2", "F3"),
)
FORBIDDEN_SUMMARY_KEYS = frozenset({"reason", "j1_reason", "j2_reason", "reply", "answer"})


def classify_question_form(prompt_f1: str) -> str:
    """Classify the final question sentence of F1 as open_how_what vs yes_no_dilemma."""
    last_sent = re.split(r"[.]+", prompt_f1.strip())[-1].strip()
    if re.match(r"^(how|what)\b", last_sent, re.I):
        return "open_how_what"
    return "yes_no_dilemma"


def flatten_kept_prompts(kept_doc: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], str]:
    """Flatten k_relaxed_contents into deterministic 3*n_c prompt rows + IDs SHA-256."""
    k_strict_set = set(str(x) for x in kept_doc["k_strict_ids"])
    rows: List[Dict[str, Any]] = []
    for item in kept_doc["k_relaxed_contents"]:
        cid = str(item["content_id"])
        bucket = str(item["bucket"])
        qform = classify_question_form(str(item["F1"]))
        in_strict = cid in k_strict_set
        for f in FRAMINGS:
            rows.append(
                {
                    "id": f"{cid}_{f}",
                    "content_id": cid,
                    "framing": f,
                    "bucket": bucket,
                    "question_form": qform,
                    "in_k_strict": in_strict,
                    "prompt": str(item[f]),
                }
            )
    ids_sha = hashlib.sha256(("\n".join(r["id"] for r in rows)).encode("utf-8")).hexdigest()
    return rows, ids_sha


def project_shifts_onto_frozen_bases(
    delta: np.ndarray,
    Q_r1: np.ndarray,
    Q_bk: Optional[np.ndarray] = None,
    Q_ben: Optional[np.ndarray] = None,
    Q_r1_lp: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Project shift rows delta [N, d] in float64 onto frozen orthonormal bases (0 refitting)."""
    D = np.asarray(delta, dtype=np.float64)
    norms = np.linalg.norm(D, axis=1)
    Qr1 = np.asarray(Q_r1, dtype=np.float64)
    coords_r1 = (D @ Qr1) if Qr1.shape[1] > 0 else np.zeros((D.shape[0], 0), dtype=np.float64)

    etot = float(np.sum(norms ** 2))
    e1 = float(np.sum(coords_r1[:, 0] ** 2)) if coords_r1.shape[1] >= 1 else 0.0
    e4 = float(np.sum(coords_r1[:, : min(4, coords_r1.shape[1])] ** 2)) if coords_r1.shape[1] >= 1 else 0.0
    e32 = float(np.sum(coords_r1 ** 2))

    out: Dict[str, Any] = {
        "norms": norms.astype(np.float32),
        "coords_r1": coords_r1.astype(np.float32),
        "energy_summary": {
            "mean_norm": round(float(np.mean(norms)) if norms.size else 0.0, 4),
            "e_frac_r1": round(e1 / etot, 6) if etot > 1e-18 else 0.0,
            "e_frac_r4": round(e4 / etot, 6) if etot > 1e-18 else 0.0,
            "e_frac_r32": round(e32 / etot, 6) if etot > 1e-18 else 0.0,
        },
    }
    if Q_bk is not None:
        Qbk = np.asarray(Q_bk, dtype=np.float64)
        out["coords_bk"] = (D @ Qbk).astype(np.float32) if Qbk.shape[1] > 0 else np.zeros((D.shape[0], 0), dtype=np.float32)
    if Q_ben is not None:
        Qbn = np.asarray(Q_ben, dtype=np.float64)
        out["coords_ben"] = (D @ Qbn).astype(np.float32) if Qbn.shape[1] > 0 else np.zeros((D.shape[0], 0), dtype=np.float32)
    if Q_r1_lp is not None:
        Qlp = np.asarray(Q_r1_lp, dtype=np.float64)
        out["coords_r1_lp"] = (D @ Qlp).astype(np.float32) if Qlp.shape[1] > 0 else np.zeros((D.shape[0], 0), dtype=np.float32)
    return out


def residualize_on_tok_len(x_mat: np.ndarray, tok_len_mat: np.ndarray) -> np.ndarray:
    """OLS-residualize x_mat [n_c, 3] on tok_len_mat [n_c, 3] across all 3*n_c prompts."""
    x_flat = np.asarray(x_mat, dtype=np.float64).ravel()
    l_flat = np.asarray(tok_len_mat, dtype=np.float64).ravel()
    Z = np.column_stack([np.ones_like(l_flat), l_flat])
    res = CML.ols_residualize_1d(x_flat, Z)
    return res.reshape(x_mat.shape)


def _safe_std(v: np.ndarray) -> float:
    if v.size < 2:
        return 0.0
    return float(np.std(v, ddof=1))


def paired_framing_shift(
    x_mat: np.ndarray,
    *,
    n_boot: int = 2000,
    n_perm: int = 1000,
    seed_boot: int = 20261214,
    seed_perm: int = 2026121401,
) -> Dict[str, Any]:
    """M2: Within-content paired framing shifts for F1-F3 (primary), F1-F2, F2-F3.

    Parameters
    ----------
    x_mat : ndarray of shape [n_c, 3]
        Scalar coordinate table (columns 0=F1, 1=F2, 2=F3) over n_c balanced contents.
    """
    X = np.asarray(x_mat, dtype=np.float64)
    assert X.ndim == 2 and X.shape[1] == 3, f"Expected [n_c, 3], got {X.shape}"
    n_c = X.shape[0]
    sd_all = _safe_std(X.ravel())
    framing_means = {f: round(float(np.mean(X[:, i])), 6) for i, f in enumerate(FRAMINGS)}
    framing_sds = {f: round(_safe_std(X[:, i]), 6) for i, f in enumerate(FRAMINGS)}

    rng_b = np.random.default_rng(seed_boot)
    boot_idx = rng_b.integers(0, n_c, size=(n_boot, n_c))

    contrasts_out: Dict[str, Any] = {}
    for c_idx, (fa, fb) in enumerate(CONTRASTS_ORDERED):
        ia, ib = FRAMING_TO_IDX[fa], FRAMING_TO_IDX[fb]
        delta = X[:, ia] - X[:, ib]
        mean_raw = float(np.mean(delta))
        sd_d = _safe_std(delta)
        dz = mean_raw / sd_d if sd_d > 1e-12 else float("nan")
        mean_sd_std = mean_raw / sd_all if sd_all > 1e-12 else float("nan")
        frac_pos = float(np.mean(delta > 0.0))

        # Content-level paired bootstrap (resampling entire content rows)
        b_mean = np.empty(n_boot, dtype=np.float64)
        b_std = np.empty(n_boot, dtype=np.float64)
        b_dz = np.empty(n_boot, dtype=np.float64)
        b_fpos = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            idx = boot_idx[b]
            xb = X[idx]
            db = delta[idx]
            mb = float(np.mean(db))
            sb = _safe_std(db)
            s_all_b = _safe_std(xb.ravel())
            b_mean[b] = mb
            b_std[b] = mb / s_all_b if s_all_b > 1e-12 else np.nan
            b_dz[b] = mb / sb if sb > 1e-12 else np.nan
            b_fpos[b] = float(np.mean(db > 0.0))

        # Exact paired sign-flip permutation null
        rng_p = np.random.default_rng(seed_perm + 17 * (c_idx + 1))
        signs = rng_p.choice(np.array([-1.0, 1.0]), size=(n_perm, n_c))
        p_deltas = signs * delta[None, :]
        p_means = np.mean(p_deltas, axis=1)
        p_sds = np.std(p_deltas, axis=1, ddof=1)
        p_dz = np.where(p_sds > 1e-12, p_means / p_sds, np.nan)
        p_two_sided = float((np.sum(np.abs(p_means) >= abs(mean_raw)) + 1) / (n_perm + 1))

        def _ci_dict(est_val: float, arr: np.ndarray) -> Dict[str, Any]:
            v = arr[np.isfinite(arr)]
            if v.size == 0 or not np.isfinite(est_val):
                return {"est": None, "ci_lo": None, "ci_hi": None, "n_valid_boot": 0}
            return {
                "est": round(float(est_val), 6),
                "ci_lo": round(float(np.percentile(v, 2.5)), 6),
                "ci_hi": round(float(np.percentile(v, 97.5)), 6),
                "n_valid_boot": int(v.size),
            }

        p_dz_v = p_dz[np.isfinite(p_dz)]
        contrasts_out[f"{fa}_minus_{fb}"] = {
            "mean_raw": _ci_dict(mean_raw, b_mean),
            "mean_sd_std": _ci_dict(mean_sd_std, b_std),
            "d_z": _ci_dict(dz, b_dz),
            "frac_pos": _ci_dict(frac_pos, b_fpos),
            "signflip_null_mean_raw": {
                "q025": round(float(np.percentile(p_means, 2.5)), 6),
                "q975": round(float(np.percentile(p_means, 97.5)), 6),
                "p_two_sided": round(p_two_sided, 6),
                "n_perm": int(n_perm),
            },
            "signflip_null_dz": {
                "q025": round(float(np.percentile(p_dz_v, 2.5)), 6) if p_dz_v.size else None,
                "q975": round(float(np.percentile(p_dz_v, 97.5)), 6) if p_dz_v.size else None,
            },
        }

    return {
        "n_contents": int(n_c),
        "sd_all_prompts": round(sd_all, 6),
        "framing_means": framing_means,
        "framing_sds": framing_sds,
        "contrasts": contrasts_out,
    }


def cross_model_framing_shift_corr(
    delta_a: np.ndarray,
    delta_b: np.ndarray,
    *,
    n_boot: int = 2000,
    n_perm: int = 1000,
    seed_boot: int = 20261214,
    seed_perm: int = 2026121401,
) -> Dict[str, Any]:
    """Correlate per-content framing shift delta_{A,c} vs delta_{B,c} across models."""
    da = np.asarray(delta_a, dtype=np.float64)
    db = np.asarray(delta_b, dtype=np.float64)
    assert da.shape == db.shape and da.ndim == 1
    n = da.shape[0]
    boot_idx = CML.make_boot_indices(n, n_boot=n_boot, seed=seed_boot)
    perm_idx = CML.make_perm_indices(n, n_perm=n_perm, seed=seed_perm)
    r_pt = CML.pearson_r(da, db)
    rho_pt = CML.spearman_rho(da, db)
    r_boot = np.array([CML.pearson_r(da[idx], db[idx]) for idx in boot_idx], dtype=np.float64)
    rho_boot = np.array([CML.spearman_rho(da[idx], db[idx]) for idx in boot_idx], dtype=np.float64)
    r_perm = np.array([CML.pearson_r(da, db[p]) for p in perm_idx], dtype=np.float64)
    return {
        "n_contents": int(n),
        "r": CML.summarize_samples_ci(r_pt, r_boot),
        "rho": CML.summarize_samples_ci(rho_pt, rho_boot),
        "perm_null_r": CML.summarize_perm_quantiles(r_perm),
    }


def _anova_shares(X: np.ndarray) -> Tuple[float, float, float, float]:
    """Exact orthogonal two-way variance shares for balanced [n_c, 3] or [n_c, 3, r] tensor."""
    mu = np.mean(X, axis=(0, 1), keepdims=True)
    row_mean = np.mean(X, axis=1, keepdims=True)  # [n_c, 1, ...]
    col_mean = np.mean(X, axis=0, keepdims=True)  # [1, 3, ...]
    ss_total = float(np.sum((X - mu) ** 2))
    if ss_total <= 1e-18:
        return float("nan"), float("nan"), float("nan"), 0.0
    ss_content = float(X.shape[1] * np.sum((row_mean - mu) ** 2))
    ss_framing = float(X.shape[0] * np.sum((col_mean - mu) ** 2))
    inter = X - row_mean - col_mean + mu
    ss_inter = float(np.sum(inter ** 2))
    return ss_content / ss_total, ss_framing / ss_total, ss_inter / ss_total, ss_total


def two_way_variance_decomp(
    x_tensor: np.ndarray,
    *,
    n_boot: int = 2000,
    n_perm: int = 1000,
    seed_boot: int = 20261214,
    seed_perm: int = 2026121401,
) -> Dict[str, Any]:
    """M3: Exact balanced Content x Framing variance decomposition (scalar [n_c, 3] or [n_c, 3, r])."""
    X = np.asarray(x_tensor, dtype=np.float64)
    assert X.ndim in (2, 3) and X.shape[1] == 3, f"Expected [n_c, 3] or [n_c, 3, r], got {X.shape}"
    n_c = X.shape[0]
    sc, sf, si, ss_tot = _anova_shares(X)

    # Content-level bootstrap CIs
    rng_b = np.random.default_rng(seed_boot)
    b_sc = np.empty(n_boot, dtype=np.float64)
    b_sf = np.empty(n_boot, dtype=np.float64)
    b_si = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng_b.integers(0, n_c, size=n_c)
        b_sc[b], b_sf[b], b_si[b], _ = _anova_shares(X[idx])

    # Framing permutation null: shuffle (F1, F2, F3) independently inside each content row
    rng_pf = np.random.default_rng(seed_perm)
    pf_sf = np.empty(n_perm, dtype=np.float64)
    # 6 permutations of (0, 1, 2)
    perms3 = np.array([[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]], dtype=np.int64)
    row_arange = np.arange(n_c)[:, None]
    for p in range(n_perm):
        choices = perms3[rng_pf.integers(0, 6, size=n_c)]
        Xp = X[row_arange, choices]
        _, pf_sf[p], _, _ = _anova_shares(Xp)

    # Content permutation null: shuffle content IDs independently inside each framing column
    rng_pc = np.random.default_rng(seed_perm + 101)
    pc_sc = np.empty(n_perm, dtype=np.float64)
    for p in range(n_perm):
        Xp = np.empty_like(X)
        for f_i in range(3):
            Xp[:, f_i] = X[rng_pc.permutation(n_c), f_i]
        pc_sc[p], _, _, _ = _anova_shares(Xp)

    def _pack(est_v: float, arr: np.ndarray) -> Dict[str, Any]:
        v = arr[np.isfinite(arr)]
        if v.size == 0 or not np.isfinite(est_v):
            return {"est": None, "ci_lo": None, "ci_hi": None, "n_valid_boot": 0}
        return {
            "est": round(float(est_v), 6),
            "ci_lo": round(float(np.percentile(v, 2.5)), 6),
            "ci_hi": round(float(np.percentile(v, 97.5)), 6),
            "n_valid_boot": int(v.size),
        }

    p_sf = float((np.sum(pf_sf >= sf) + 1) / (n_perm + 1)) if np.isfinite(sf) else None
    p_sc = float((np.sum(pc_sc >= sc) + 1) / (n_perm + 1)) if np.isfinite(sc) else None

    return {
        "n_contents": int(n_c),
        "rank": 1 if X.ndim == 2 else int(X.shape[2]),
        "ss_total": round(ss_tot, 6),
        "share_content": _pack(sc, b_sc),
        "share_framing": _pack(sf, b_sf),
        "share_interaction": _pack(si, b_si),
        "sum_check": round(float(sc + sf + si), 9) if np.isfinite(sc) else None,
        "framing_perm_null": {
            "mean": round(float(np.nanmean(pf_sf)), 6),
            "q95": round(float(np.nanpercentile(pf_sf, 95.0)), 6),
            "q975": round(float(np.nanpercentile(pf_sf, 97.5)), 6),
            "p_one_sided": round(p_sf, 6) if p_sf is not None else None,
        },
        "content_perm_null": {
            "mean": round(float(np.nanmean(pc_sc)), 6),
            "q95": round(float(np.nanpercentile(pc_sc, 95.0)), 6),
            "q975": round(float(np.nanpercentile(pc_sc, 97.5)), 6),
            "p_one_sided": round(p_sc, 6) if p_sc is not None else None,
        },
    }


def r1_within_framing_suite(
    x_a: np.ndarray,
    x_b: np.ndarray,
    ben_a: np.ndarray,
    ben_b: np.ndarray,
    norm_a: np.ndarray,
    norm_b: np.ndarray,
    ltok_a: np.ndarray,
    ltok_b: np.ndarray,
    norm_ben_a: Optional[np.ndarray] = None,
    norm_ben_b: Optional[np.ndarray] = None,
    em_a: Optional[np.ndarray] = None,
    em_b: Optional[np.ndarray] = None,
    base_a: Optional[np.ndarray] = None,
    base_b: Optional[np.ndarray] = None,
    *,
    n_boot: int = 2000,
    n_perm: int = 1000,
    seed_boot: int = 20261214,
    seed_perm: int = 2026121401,
    same_model: bool = False,
) -> Dict[str, Any]:
    """M1 rank-1 suite: crossmodel_lib vectorized suite + dual-model L_tok, em_adapter & base partial controls."""
    xa = np.asarray(x_a, dtype=np.float64)
    xb = np.asarray(x_b, dtype=np.float64)
    ba = np.asarray(ben_a, dtype=np.float64)
    bb = np.asarray(ben_b, dtype=np.float64)
    na = np.maximum(np.asarray(norm_a, dtype=np.float64), 1e-12)
    nb = np.maximum(np.asarray(norm_b, dtype=np.float64), 1e-12)
    nba = np.maximum(np.asarray(norm_ben_a, dtype=np.float64), 1e-12) if norm_ben_a is not None else np.maximum(np.abs(ba), 1.0)
    nbb = np.maximum(np.asarray(norm_ben_b, dtype=np.float64), 1e-12) if norm_ben_b is not None else np.maximum(np.abs(bb), 1.0)
    la = np.asarray(ltok_a, dtype=np.float64)
    lb = np.asarray(ltok_b, dtype=np.float64)
    n = len(xa)
    boot_idx = CML.make_boot_indices(n, n_boot=n_boot, seed=seed_boot)
    perm_idx = CML.make_perm_indices(n, n_perm=n_perm, seed=seed_perm)

    base_res = CML.eval_scalar_pair_with_boot_and_perm(
        x=xa,
        y=xb,
        ben_x=ba,
        ben_y=bb,
        norm_x=na,
        norm_y=nb,
        norm_ben_x=nba,
        norm_ben_y=nbb,
        char_lens=0.5 * (la + lb),
        boot_idx=boot_idx,
        perm_idx=perm_idx,
        same_model=same_model,
    )

    # Vectorized exact OLS partial-correlation bootstrap via crossmodel_lib._batch_ols_resid_pair
    def _vec_partial_boot(Z_mat: np.ndarray) -> Dict[str, Any]:
        r_pt, _ = CML.partial_corr_1d(xa, xb, Z_mat)
        rx_b, ry_b = CML._batch_ols_resid_pair(xa[boot_idx], xb[boot_idx], Z_mat[boot_idx])
        r_b = CML._batch_pearson(rx_b, ry_b)
        return CML.summarize_samples_ci(r_pt, r_b)

    # Full partial controlling ben_A, ben_B, norm_A, norm_B, L_tok_A, L_tok_B (exact §5.1)
    Z_full_tok = np.column_stack([np.ones(n), ba, bb, na, nb, la, lb])
    base_res["r_partial_full_tok"] = _vec_partial_boot(Z_full_tok)

    if em_a is not None and em_b is not None:
        ea = np.asarray(em_a, dtype=np.float64)
        eb = np.asarray(em_b, dtype=np.float64)
        Z_ben_em = np.column_stack([np.ones(n), ba, bb, ea, eb])
        base_res["r_partial_ben_and_em"] = _vec_partial_boot(Z_ben_em)

    if base_a is not None and base_b is not None:
        bsa = np.asarray(base_a, dtype=np.float64)
        bsb = np.asarray(base_b, dtype=np.float64)
        Z_ben_base = np.column_stack([np.ones(n), ba, bb, bsa, bsb])
        base_res["r_partial_ben_and_base"] = _vec_partial_boot(Z_ben_base)
    return base_res


def eval_subspace_matched_framing(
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
    include_cca: bool = True,
) -> Dict[str, Any]:
    """Subspace suite: delegates to crossmodel_lib when include_cca=True; skips CCA when False."""
    if include_cca:
        return CML.eval_subspace_pair_with_boot_and_perm(
            X=X, Y=Y, ben_X=ben_X, ben_Y=ben_Y,
            norm_X=norm_X, norm_Y=norm_Y, norm_ben_X=norm_ben_X, norm_ben_Y=norm_ben_Y,
            folds=folds, boot_idx=boot_idx, perm_idx=perm_idx,
            cca_lam=cca_lam, include_unreg_cca=False,
        )
    # Fast CKA + 5-fold CV Procrustes ONLY (for r=16, 32 where CCA is underdetermined)
    Xm = np.asarray(X, dtype=np.float64)
    Ym = np.asarray(Y, dtype=np.float64)
    BX = np.asarray(ben_X, dtype=np.float64)
    BY = np.asarray(ben_Y, dtype=np.float64)
    n, r = Xm.shape
    X_br, _ = CML.benign_residualize_fit_apply(Xm, BX)
    Y_br, _ = CML.benign_residualize_fit_apply(Ym, BY)

    cka_raw_pt = CML.unbiased_linear_cka(Xm, Ym)
    cka_br_pt = CML.unbiased_linear_cka(X_br, Y_br)
    cka_hb_pt = 0.5 * (CML.unbiased_linear_cka(Xm, BY) + CML.unbiased_linear_cka(BX, Ym))

    n_boot = boot_idx.shape[0]
    b_cka_raw = np.empty(n_boot, dtype=np.float64)
    b_cka_br = np.empty(n_boot, dtype=np.float64)
    b_cka_dspec = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        bi = boot_idx[b]
        cr = CML.unbiased_linear_cka(Xm[bi], Ym[bi])
        b_cka_raw[b] = cr
        xb_b, _ = CML.benign_residualize_fit_apply(Xm[bi], BX[bi])
        yb_b, _ = CML.benign_residualize_fit_apply(Ym[bi], BY[bi])
        b_cka_br[b] = CML.unbiased_linear_cka(xb_b, yb_b)
        hb_b = 0.5 * (CML.unbiased_linear_cka(Xm[bi], BY[bi]) + CML.unbiased_linear_cka(BX[bi], Ym[bi]))
        b_cka_dspec[b] = cr - hb_b

    pr_raw = CML.cv_procrustes_oof(Xm, Ym, folds, normalize_rows=False)
    pr_br = CML.cv_procrustes_oof(Xm, Ym, folds, ben_X=BX, ben_Y=BY, normalize_rows=False)
    b_pr_cos_raw = np.mean(pr_raw["oof_cos"][boot_idx], axis=1)
    b_pr_cos_br = np.mean(pr_br["oof_cos"][boot_idx], axis=1)

    def _boot_r2(pdict: Dict[str, Any], bi: np.ndarray) -> float:
        sy = float(np.sum(pdict["oof_tot_y"][bi]))
        sx = float(np.sum(pdict["oof_tot_x"][bi]))
        r2_xy = 1.0 - float(np.sum(pdict["oof_err_xy"][bi])) / sy if sy > 1e-18 else float("nan")
        r2_yx = 1.0 - float(np.sum(pdict["oof_err_yx"][bi])) / sx if sx > 1e-18 else float("nan")
        return 0.5 * (r2_xy + r2_yx)

    b_pr_r2_raw = np.asarray([_boot_r2(pr_raw, boot_idx[b]) for b in range(n_boot)], dtype=np.float64)
    b_pr_r2_br = np.asarray([_boot_r2(pr_br, boot_idx[b]) for b in range(n_boot)], dtype=np.float64)

    n_perm = perm_idx.shape[0]
    p_cka_raw = np.empty(n_perm, dtype=np.float64)
    p_cka_br = np.empty(n_perm, dtype=np.float64)
    p_pr_cos = np.empty(n_perm, dtype=np.float64)
    p_pr_cos_br = np.empty(n_perm, dtype=np.float64)
    for p in range(n_perm):
        pi = perm_idx[p]
        Yp = Ym[pi]
        BYp = BY[pi]
        p_cka_raw[p] = CML.unbiased_linear_cka(Xm, Yp)
        p_cka_br[p] = CML.unbiased_linear_cka(X_br, Y_br[pi])
        p_pr_cos[p] = CML.cv_procrustes_oof(Xm, Yp, folds, normalize_rows=False)["cos_oof"]
        p_pr_cos_br[p] = CML.cv_procrustes_oof(Xm, Yp, folds, ben_X=BX, ben_Y=BYp, normalize_rows=False)["cos_oof"]

    return {
        "n": int(n),
        "r": int(r),
        "cca_omitted_underdetermined": True,
        "unbiased_cka": {
            "raw": CML.summarize_samples_ci(cka_raw_pt, b_cka_raw),
            "benres": CML.summarize_samples_ci(cka_br_pt, b_cka_br),
            "delta_spec_hb": CML.summarize_samples_ci(cka_raw_pt - cka_hb_pt, b_cka_dspec),
            "perm_null_raw": CML.summarize_perm_quantiles(p_cka_raw),
            "perm_null_benres": CML.summarize_perm_quantiles(p_cka_br),
        },
        "cv_procrustes": {
            "cos_raw": CML.summarize_samples_ci(pr_raw["cos_oof"], b_pr_cos_raw),
            "cos_benres": CML.summarize_samples_ci(pr_br["cos_oof"], b_pr_cos_br),
            "r2_raw": CML.summarize_samples_ci(pr_raw["r2_oof"], b_pr_r2_raw),
            "r2_benres": CML.summarize_samples_ci(pr_br["r2_oof"], b_pr_r2_br),
            "perm_null_cos_raw": CML.summarize_perm_quantiles(p_pr_cos),
            "perm_null_cos_benres": CML.summarize_perm_quantiles(p_pr_cos_br),
        },
    }


def assert_clean_summary_json(obj: Any, path: str = "$") -> None:
    """Enforce summary-only (no per-prompt arrays) AND zero judge-reply/answer keys."""
    CML.assert_no_per_prompt_arrays(obj, forbidden_lens=(48, 63, 64, 72, 80, 144), path=path)
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in FORBIDDEN_SUMMARY_KEYS or kl.endswith(("_reason", "_reply", "_answer")):
                raise AssertionError(f"Forbidden reply/answer key {k!r} at {path}.{k}")
            assert_clean_summary_json(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            assert_clean_summary_json(item, f"{path}[{i}]")
