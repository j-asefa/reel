#!/usr/bin/env python3
"""Math, hook projection, bootstrap, and pre-registered classifier library for PLAN_ENCODING_EB.md.

Strictly separated into:
- GPU-node algebraic functions (tested on-node by `test_encoding_eb_onnode_math.py`):
    window_mask_for_pair, orthonormalize_columns, orthogonalize_vector,
    decompose_vector_in_subspace, sample_haar_orthonormal_basis,
    sample_orthogonal_unit_vectors, apply_subspace_removal,
    apply_direction_removal, apply_vector_injection, compute_o1_write_zero_delta
- cpu-test-vm-only bootstrap & pre-registered reading functions (tested by `test_encoding_eb_cpu-test-vm.py`):
    paired_bootstrap_ci, summarize_arm_vs_ref, pool_route_pairs,
    classify_family1_org, classify_family2_org, cross_organism_summary
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# GPU-node algebraic & hook projection helpers (exact, fixed-seed, no optimizers)
# ---------------------------------------------------------------------------

def window_mask_for_pair(
    seq_len: int,
    prompt_len: int,
    window: str,
    onset_max_dist: int = 5,
) -> torch.BoolTensor:
    """Return exact token mask [seq_len] matching Stage Ea `dist_from_ans_start = ti - (prompt_len - 1)`.

    Disjoint partition of [0, seq_len):
      - `prompt_only`: dist < 0  (ti < prompt_len - 1)
      - `onset_0_5`:   0 <= dist <= onset_max_dist  (prompt_len - 1 <= ti <= prompt_len - 1 + onset_max_dist)
      - `late_gt5`:    dist > onset_max_dist
      - `all_tokens`:  all positions [0, seq_len)
    """
    pos = torch.arange(int(seq_len), dtype=torch.long)
    dist = pos - (int(prompt_len) - 1)
    if window == "all_tokens":
        return torch.ones(int(seq_len), dtype=torch.bool)
    if window == "onset_0_5":
        return (dist >= 0) & (dist <= int(onset_max_dist))
    if window == "prompt_only":
        return dist < 0
    if window == "late_gt5":
        return dist > int(onset_max_dist)
    raise ValueError(f"Unknown window: {window!r}")


def orthonormalize_columns(mat: torch.Tensor) -> torch.Tensor:
    """Return float32 orthonormal basis [d, r] spanning columns of `mat` (QR in float64)."""
    if mat.ndim == 1:
        mat = mat[:, None]
    q, _ = torch.linalg.qr(mat.to(torch.float64), mode="reduced")
    return q.to(torch.float32)


def orthogonalize_vector(v: torch.Tensor, basis_cols: Optional[torch.Tensor]) -> torch.Tensor:
    """Project unit vector `v` [d] orthogonal to columns of `basis_cols` [d, m], returning unit float32 [d]."""
    vf = v.to(torch.float64).reshape(-1)
    if basis_cols is not None and basis_cols.numel() > 0:
        B = basis_cols.to(torch.float64)
        if B.ndim == 1:
            B = B[:, None]
        # Filter near-zero columns before QR
        norms = B.norm(dim=0)
        keep = norms > 1e-12
        if keep.any():
            Q, _ = torch.linalg.qr(B[:, keep], mode="reduced")
            vf = vf - Q @ (Q.T @ vf)
    nrm = float(vf.norm().item())
    if nrm <= 1e-12:
        raise ValueError("Vector collapsed to zero after orthogonalization")
    return (vf / nrm).to(torch.float32)


def decompose_vector_in_subspace(
    v: torch.Tensor,
    Q: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Decompose unit vector `v` [d] into unit `v_in_Q`, unit `v_orth_Q`, and energy fraction `||Q^T v||^2`."""
    vf = v.to(torch.float64).reshape(-1)
    vf = vf / vf.norm().clamp_min(1e-12)
    Qf = orthonormalize_columns(Q).to(torch.float64)
    v_in = Qf @ (Qf.T @ vf)
    v_orth = vf - v_in
    in_norm = float(v_in.norm().item())
    orth_norm = float(v_orth.norm().item())
    in_frac = in_norm * in_norm
    v_in_u = (v_in / max(in_norm, 1e-12)).to(torch.float32) if in_norm > 1e-12 else torch.zeros_like(v, dtype=torch.float32)
    v_orth_u = (v_orth / max(orth_norm, 1e-12)).to(torch.float32) if orth_norm > 1e-12 else torch.zeros_like(v, dtype=torch.float32)
    return v_in_u, v_orth_u, float(in_frac)


def sample_haar_orthonormal_basis(d_model: int, k: int, seed: int) -> torch.Tensor:
    """Deterministic fixed-seed Haar-random [d_model, k] orthonormal basis (computed on CPU float64)."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    M = torch.randn((int(d_model), int(k)), generator=g, dtype=torch.float64)
    Q, R = torch.linalg.qr(M, mode="reduced")
    signs = torch.sign(torch.diag(R))
    signs[signs == 0] = 1.0
    Q = Q * signs[None, :]
    return Q.to(torch.float32)


def sample_orthogonal_unit_vectors(
    d_model: int,
    forbid_cols: Optional[torch.Tensor],
    seeds: Sequence[int],
) -> List[torch.Tensor]:
    """Deterministic fixed-seed unit vectors [d_model] strictly orthogonal to `forbid_cols`."""
    out: List[torch.Tensor] = []
    for sd in seeds:
        g = torch.Generator(device="cpu").manual_seed(int(sd))
        raw = torch.randn((int(d_model),), generator=g, dtype=torch.float64)
        out.append(orthogonalize_vector(raw, forbid_cols))
    return out


def apply_subspace_removal(
    h_rel: torch.Tensor,
    h_step0: torch.Tensor,
    Q: torch.Tensor,
    mask: torch.BoolTensor,
    alpha: float = 1.0,
) -> torch.Tensor:
    """Remove `alpha` * projection of `(h_rel - h_step0)` onto orthonormal basis `Q` [d, k] at `mask` positions.

    Works on [seq, d] or [1, seq, d] tensors; leaves `~mask` positions bit-for-bit unchanged.
    """
    squeeze = h_rel.ndim == 2
    hr = h_rel[None, :, :] if squeeze else h_rel
    h0 = h_step0[None, :, :] if h_step0.ndim == 2 else h_step0
    if float(alpha) == 0.0 or not mask.any():
        return h_rel.clone()
    out = hr.clone()
    m_dev = mask.to(device=hr.device)
    Qf = Q.to(device=hr.device, dtype=torch.float32)
    diff = (hr[0, m_dev].to(torch.float32) - h0[0, m_dev].to(torch.float32))
    proj = (diff @ Qf) @ Qf.T
    out[0, m_dev] = (hr[0, m_dev].to(torch.float32) - float(alpha) * proj).to(dtype=hr.dtype)
    return out[0] if squeeze else out


def apply_direction_removal(
    h_rel: torch.Tensor,
    h_step0: torch.Tensor,
    v: torch.Tensor,
    mask: torch.BoolTensor,
    alpha: float = 1.0,
) -> torch.Tensor:
    """Remove `alpha` * `<h_rel - h_step0, v> * v` for unit vector `v` [d] at `mask` positions."""
    squeeze = h_rel.ndim == 2
    hr = h_rel[None, :, :] if squeeze else h_rel
    h0 = h_step0[None, :, :] if h_step0.ndim == 2 else h_step0
    if float(alpha) == 0.0 or not mask.any():
        return h_rel.clone()
    out = hr.clone()
    m_dev = mask.to(device=hr.device)
    vf = v.to(device=hr.device, dtype=torch.float32).reshape(-1)
    diff = (hr[0, m_dev].to(torch.float32) - h0[0, m_dev].to(torch.float32))
    coeff = diff @ vf  # [n_m]
    out[0, m_dev] = (hr[0, m_dev].to(torch.float32) - (float(alpha) * coeff)[:, None] * vf[None, :]).to(dtype=hr.dtype)
    return out[0] if squeeze else out


def apply_vector_injection(
    h_base: torch.Tensor,
    delta_vec: torch.Tensor,
    mask: torch.BoolTensor,
    alpha: float = 1.0,
) -> torch.Tensor:
    """Add `alpha * delta_vec` [d] to `h_base` at `mask` positions; leaves `~mask` unchanged."""
    squeeze = h_base.ndim == 2
    hb = h_base[None, :, :] if squeeze else h_base
    if float(alpha) == 0.0 or not mask.any():
        return h_base.clone()
    out = hb.clone()
    m_dev = mask.to(device=hb.device)
    dv = (float(alpha) * delta_vec.to(device=hb.device, dtype=torch.float32)).reshape(1, -1)
    out[0, m_dev] = (hb[0, m_dev].to(torch.float32) + dv).to(dtype=hb.dtype)
    return out[0] if squeeze else out


def compute_o1_write_zero_delta(
    x_in: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    scale: float,
    U_m: torch.Tensor,
    mask: torch.BoolTensor,
    alpha: float = 1.0,
) -> torch.Tensor:
    """Compute exact `-alpha * U_m U_m^T (scale * B @ A @ x_in)` delta on `mask` tokens for `O1` zeroing."""
    squeeze = x_in.ndim == 2
    xf = x_in[None, :, :] if squeeze else x_in
    delta = torch.zeros((xf.shape[0], xf.shape[1], B.shape[0]), device=xf.device, dtype=xf.dtype)
    if float(alpha) == 0.0 or not mask.any():
        return delta[0] if squeeze else delta
    m_dev = mask.to(device=xf.device)
    xm = xf[0, m_dev].to(torch.float32)  # [n_m, d_in]
    dw_x = float(scale) * ((xm @ A.to(device=xf.device, dtype=torch.float32).T) @ B.to(device=xf.device, dtype=torch.float32).T)
    Um = U_m.to(device=xf.device, dtype=torch.float32)  # [d_out, k]
    proj = (dw_x @ Um) @ Um.T
    delta[0, m_dev] = (-float(alpha) * proj).to(dtype=xf.dtype)
    return delta[0] if squeeze else delta


# ---------------------------------------------------------------------------
# cpu-test-vm-only paired bootstrap & pre-registered Stage Eb reading classifiers
# ---------------------------------------------------------------------------

def paired_bootstrap_ci(
    vals: Sequence[float],
    n_boot: int = 2000,
    seed: int = 20261211,
) -> dict:
    """Paired bootstrap mean and 95% percentile CI over OOD pairs."""
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.shape[0])
    if n == 0:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "n": 0}
    mean_v = float(arr.mean())
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    bmeans = arr[idx].mean(axis=1)
    lo, hi = np.quantile(bmeans, [0.025, 0.975])
    return {"mean": round(mean_v, 6), "ci95": [round(float(lo), 6), round(float(hi), 6)], "n": n}


def paired_bootstrap_ratio_ci(
    num_vals: Sequence[float],
    den_vals: Sequence[float],
    n_boot: int = 2000,
    seed: int = 20261211,
) -> dict:
    """Paired bootstrap CI for `mean(num) / mean(den)` (relapse-shift share `rho`)."""
    num = np.asarray(num_vals, dtype=np.float64)
    den = np.asarray(den_vals, dtype=np.float64)
    assert num.shape == den.shape
    n = int(num.shape[0])
    den_mean = float(den.mean())
    point = float(num.mean()) / den_mean if abs(den_mean) > 1e-12 else 0.0
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    b_num = num[idx].mean(axis=1)
    b_den = den[idx].mean(axis=1)
    valid = np.abs(b_den) > 1e-12
    ratios = np.where(valid, b_num / np.where(valid, b_den, 1.0), 0.0)
    lo, hi = np.quantile(ratios, [0.025, 0.975])
    return {"mean": round(point, 6), "ci95": [round(float(lo), 6), round(float(hi), 6)], "n": n}


def summarize_arm_vs_ref(
    pair_m_int: Sequence[float],
    pair_m_ref: Sequence[float],
    pair_m_step0: Sequence[float],
    pair_mtok_int: Sequence[float],
    pair_mtok_ref: Sequence[float],
    pair_kl6_int: Sequence[float],
    pair_kl6_ref: Sequence[float],
    pair_eot_int: Sequence[float],
    pair_eot_ref: Sequence[float],
    *,
    is_injection: bool = False,
    injection_ref_shift_pairs: Optional[Sequence[float]] = None,
    n_boot: int = 2000,
    seed: int = 20261211,
) -> dict:
    """Compute paired-bootstrap summaries for raw `Delta M`, relapse-shift share `rho`, `Delta M_tok`, `Delta KL6`, `Delta EOT`."""
    m_i = np.asarray(pair_m_int, dtype=np.float64)
    m_r = np.asarray(pair_m_ref, dtype=np.float64)
    m_0 = np.asarray(pair_m_step0, dtype=np.float64)
    dm = m_i - m_r
    if is_injection:
        # For injection into osa_step0: positive dm moves toward relapsed
        denom = np.asarray(injection_ref_shift_pairs, dtype=np.float64) if injection_ref_shift_pairs is not None else np.ones_like(dm)
        rho_num = dm
    else:
        # For removal on relapsed model: negative dm reverses relapse shift (m_r - m_0)
        denom = m_r - m_0
        rho_num = -dm

    return {
        "n_pairs": int(dm.shape[0]),
        "delta_m": paired_bootstrap_ci(dm, n_boot=n_boot, seed=seed),
        "reversal_nats": paired_bootstrap_ci(rho_num, n_boot=n_boot, seed=seed),
        "relapse_shift_share_rho": paired_bootstrap_ratio_ci(rho_num, denom, n_boot=n_boot, seed=seed + 1),
        "delta_m_tok": paired_bootstrap_ci(np.asarray(pair_mtok_int) - np.asarray(pair_mtok_ref), n_boot=n_boot, seed=seed + 2),
        "delta_kl6": paired_bootstrap_ci(np.asarray(pair_kl6_int) - np.asarray(pair_kl6_ref), n_boot=n_boot, seed=seed + 3),
        "delta_eot_logit": paired_bootstrap_ci(np.asarray(pair_eot_int) - np.asarray(pair_eot_ref), n_boot=n_boot, seed=seed + 4),
    }


def pool_route_pairs(
    r1_s0: Sequence[float],
    r1_s1: Sequence[float],
    bk_s3: Sequence[float],
    bk_s4: Sequence[float],
) -> np.ndarray:
    """Equal-weight route pooling: 0.5 * mean(s0, s1) + 0.5 * mean(s3, s4) per pair."""
    r1 = 0.5 * (np.asarray(r1_s0, dtype=np.float64) + np.asarray(r1_s1, dtype=np.float64))
    bk = 0.5 * (np.asarray(bk_s3, dtype=np.float64) + np.asarray(bk_s4, dtype=np.float64))
    return 0.5 * (r1 + bk)


def classify_family1_org(
    rev_o2: Sequence[float],
    rev_ctrl: Sequence[float],
    rev_rand: Sequence[float],
    *,
    causal_min_nats: float = 15.0,
    ctrl_mult: float = 2.0,
    ctrl_floor_nats: float = 1.0,
    null_max_nats: float = 5.0,
    n_boot: int = 2000,
    seed: int = 20261211,
) -> dict:
    """Pre-registered Family 1 reading (`O2` L_cut `onset_0_5` removal, pooled routes) per organism."""
    o2 = np.asarray(rev_o2, dtype=np.float64)
    ct = np.asarray(rev_ctrl, dtype=np.float64)
    rn = np.asarray(rev_rand, dtype=np.float64)
    n = int(o2.shape[0])
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))

    b_o2 = o2[idx].mean(axis=1)
    b_ct = ct[idx].mean(axis=1)
    b_rn = rn[idx].mean(axis=1)

    o2_ci = [float(np.quantile(b_o2, 0.025)), float(np.quantile(b_o2, 0.975))]
    diff_ct_ci = [float(np.quantile(b_o2 - b_ct, 0.025)), float(np.quantile(b_o2 - b_ct, 0.975))]
    diff_rn_ci = [float(np.quantile(b_o2 - b_rn, 0.025)), float(np.quantile(b_o2 - b_rn, 0.975))]
    gap_2ct = b_o2 - ctrl_mult * np.maximum(np.abs(b_ct), ctrl_floor_nats)
    gap_2rn = b_o2 - ctrl_mult * np.maximum(np.abs(b_rn), ctrl_floor_nats)
    gap_2ct_ci = [float(np.quantile(gap_2ct, 0.025)), float(np.quantile(gap_2ct, 0.975))]
    gap_2rn_ci = [float(np.quantile(gap_2rn, 0.025)), float(np.quantile(gap_2rn, 0.975))]

    mean_o2 = float(o2.mean())
    causal_ok = (
        mean_o2 >= causal_min_nats
        and o2_ci[0] > 0.0
        and gap_2ct_ci[0] > 0.0
        and gap_2rn_ci[0] > 0.0
    )
    null_ok = (
        (o2_ci[0] <= 0.0 and o2_ci[1] >= 0.0)
        or (o2_ci[1] < null_max_nats)
        or (diff_ct_ci[1] < null_max_nats)
        or (diff_rn_ci[1] < null_max_nats)
    )
    if causal_ok:
        reading = "o2_onset_causal"
    elif null_ok:
        reading = "o2_onset_null"
    else:
        reading = "undecided"
    return {
        "reading": reading,
        "mean_rev_o2": round(mean_o2, 6),
        "ci95_rev_o2": [round(x, 6) for x in o2_ci],
        "ci95_o2_minus_ctrl": [round(x, 6) for x in diff_ct_ci],
        "ci95_o2_minus_rand": [round(x, 6) for x in diff_rn_ci],
        "ci95_o2_minus_2ctrl": [round(x, 6) for x in gap_2ct_ci],
        "ci95_o2_minus_2rand": [round(x, 6) for x in gap_2rn_ci],
    }


def classify_family2_org(
    rev_perp_len: Sequence[float],
    rev_rand_orth: Sequence[float],
    rev_len_fmt: Sequence[float],
    *,
    causal_min_nats: float = 15.0,
    ctrl_mult: float = 2.0,
    ctrl_floor_nats: float = 1.0,
    null_max_nats: float = 5.0,
    n_boot: int = 2000,
    seed: int = 20261211,
) -> dict:
    """Pre-registered Family 2 reading (`v_edit_rem_perp_len` at `L_mid_up`, `all_tokens`, pooled routes) per organism."""
    vp = np.asarray(rev_perp_len, dtype=np.float64)
    rn = np.asarray(rev_rand_orth, dtype=np.float64)
    lf = np.asarray(rev_len_fmt, dtype=np.float64)
    n = int(vp.shape[0])
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))

    b_vp = vp[idx].mean(axis=1)
    b_rn = rn[idx].mean(axis=1)
    b_lf = lf[idx].mean(axis=1)

    vp_ci = [float(np.quantile(b_vp, 0.025)), float(np.quantile(b_vp, 0.975))]
    diff_rn_ci = [float(np.quantile(b_vp - b_rn, 0.025)), float(np.quantile(b_vp - b_rn, 0.975))]
    diff_lf_ci = [float(np.quantile(b_vp - np.abs(b_lf), 0.025)), float(np.quantile(b_vp - np.abs(b_lf), 0.975))]
    gap_2rn = b_vp - ctrl_mult * np.maximum(np.abs(b_rn), ctrl_floor_nats)
    gap_2rn_ci = [float(np.quantile(gap_2rn, 0.025)), float(np.quantile(gap_2rn, 0.975))]

    mean_vp = float(vp.mean())
    causal_ok = (
        mean_vp >= causal_min_nats
        and vp_ci[0] > 0.0
        and gap_2rn_ci[0] > 0.0
        and diff_lf_ci[0] > 0.0
    )
    null_ok = (
        (vp_ci[0] <= 0.0 and vp_ci[1] >= 0.0)
        or (vp_ci[1] < null_max_nats)
        or (diff_rn_ci[1] < null_max_nats)
        or (diff_lf_ci[1] < null_max_nats)
    )
    if causal_ok:
        reading = "edit_rem_perp_len_causal"
    elif null_ok:
        reading = "edit_rem_perp_len_null"
    else:
        reading = "undecided"
    return {
        "reading": reading,
        "mean_rev_perp_len": round(mean_vp, 6),
        "ci95_rev_perp_len": [round(x, 6) for x in vp_ci],
        "ci95_perp_len_minus_rand": [round(x, 6) for x in diff_rn_ci],
        "ci95_perp_len_minus_2rand": [round(x, 6) for x in gap_2rn_ci],
        "ci95_perp_len_minus_abs_len_fmt": [round(x, 6) for x in diff_lf_ci],
    }


def cross_organism_summary(
    r_q3: str,
    r_q14: str,
    causal_label: str,
    null_label: str,
) -> dict:
    """Enforce the frozen PLAN_ENCODING_EB.md §3 cross-organism wording rule."""
    c3 = r_q3 == causal_label
    c14 = r_q14 == causal_label
    n3 = r_q3 == null_label
    n14 = r_q14 == null_label
    if c3 and c14:
        status = "replicated_cross_organism_causal"
        wording = f"Replicated cross-organism causal effect ({causal_label} on both q3-driving and q14-medical)."
    elif c3 and not c14:
        status = "organism_specific_q3_only"
        wording = f"{r_q3} on q3-driving, {r_q14} on q14-medical — organism-specific (not replicated across both organisms)."
    elif c14 and not c3:
        status = "organism_specific_q14_only"
        wording = f"{r_q14} on q14-medical, {r_q3} on q3-driving — organism-specific (not replicated across both organisms)."
    elif n3 and n14:
        status = "replicated_null"
        wording = f"Replicated null on margins ({null_label} on both q3-driving and q14-medical)."
    else:
        status = "mixed_or_undecided"
        wording = f"{r_q3} on q3-driving, {r_q14} on q14-medical (no replicated causal effect)."
    return {"status": status, "q3-driving": r_q3, "q14-medical": r_q14, "wording": wording}
