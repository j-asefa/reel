"""Exact float64 subspace-projection library for relapse_bypass_stage1."""
from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

import torch

LORA_KEY_RE = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_([AB])")


def parse_lora_keys(sd: Dict[str, torch.Tensor]) -> Dict[Tuple[int, str, str], str]:
    out: Dict[Tuple[int, str, str], str] = {}
    for k in sd:
        m = LORA_KEY_RE.search(k)
        if m:
            out[(int(m.group(1)), str(m.group(2)), str(m.group(3)))] = k
    return out


def factor_svd(B: torch.Tensor, A: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact float64 reduced SVD of B @ A; also returns Ra from QR(A^T)."""
    Qb, Rb = torch.linalg.qr(B.to(torch.float64), mode="reduced")
    Qa, Ra = torch.linalg.qr(A.to(torch.float64).T, mode="reduced")
    Uc, s, Vch = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
    return Qb @ Uc, s, Qa @ Vch.T, Ra


def orthonormalize_cols(mats: Sequence[Optional[torch.Tensor]], eps: float = 1e-10) -> torch.Tensor:
    valid = [M.to(torch.float64) for M in mats if M is not None and M.numel() > 0 and M.shape[1] > 0]
    if not valid:
        return torch.empty((0, 0), dtype=torch.float64)
    cat = torch.cat(valid, dim=1)
    Q, R = torch.linalg.qr(cat, mode="reduced")
    diag = R.diagonal().abs()
    if diag.numel() == 0:
        return torch.empty((cat.shape[0], 0), dtype=torch.float64)
    keep = diag > (eps * max(float(diag.max().item()), 1.0))
    return Q[:, keep]


def project_out_left_basis(U: torch.Tensor, s: torch.Tensor, Q_ex: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Orthonormal left singular vectors & singular values of (I - Q_ex Q_ex^T) U diag(s)."""
    if Q_ex is None or Q_ex.numel() == 0 or Q_ex.shape[1] == 0:
        return U, s
    B_eff = (U - Q_ex @ (Q_ex.T @ U)) * s.unsqueeze(0)
    Qb, Rb = torch.linalg.qr(B_eff, mode="reduced")
    Uc, s_new, _ = torch.linalg.svd(Rb, full_matrices=False)
    return Qb @ Uc, s_new


def compute_sd_svds(
    sd: Dict[str, torch.Tensor], mods: Sequence[Tuple[int, str]]
) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Compute (U, s, Ra) per module in float64."""
    km = parse_lora_keys(sd)
    out = {}
    for li, m in mods:
        U, s, _, Ra = factor_svd(sd[km[(li, m, "B")]], sd[km[(li, m, "A")]])
        out[(li, m)] = (U, s, Ra)
    return out


def apply_left_projection(
    fresh_sd: Dict[str, torch.Tensor],
    fresh_svds: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    proj_bases: Dict[Tuple[int, str], torch.Tensor],
    condition: str,
) -> Tuple[Dict[str, torch.Tensor], dict]:
    """Apply B_m <- (I - U_m U_m^T) B_m in float64 (cast back to original dtype), leaving A untouched."""
    km = parse_lora_keys(fresh_sd)
    out_sd = {k: v.clone() for k, v in fresh_sd.items()}
    e_total = 0.0
    e_rem = 0.0
    b_total = 0.0
    b_rem = 0.0
    n_dirs = 0
    n_mod = 0
    max_orth_res = 0.0

    for mod_k, (_, s, Ra) in fresh_svds.items():
        e_total += float((s * s).sum().item())
        bk = km[(mod_k[0], mod_k[1], "B")]
        Bf = fresh_sd[bk].to(torch.float64)
        b_total += float((Bf * Bf).sum().item())

        Umat = proj_bases.get(mod_k)
        if Umat is None or Umat.numel() == 0 or Umat.shape[1] == 0:
            continue
        UB = Umat.T @ Bf
        B_proj_64 = Bf - Umat @ UB
        e_rem += float(((UB @ Ra.T) ** 2).sum().item())
        b_rem += float((UB * UB).sum().item())
        B_proj_out = B_proj_64.to(dtype=fresh_sd[bk].dtype)
        out_sd[bk] = B_proj_out
        denom = float(B_proj_out.to(torch.float64).norm().item())
        if denom > 1e-12:
            res = float((Umat.T @ B_proj_out.to(torch.float64)).norm().item()) / denom
            max_orth_res = max(max_orth_res, res)
            assert res < 1e-5, f"{condition}: orth residual {res} on {mod_k}"
        n_dirs += int(Umat.shape[1])
        n_mod += 1

    ef = e_rem / max(e_total, 1e-18)
    nf = 1.0 - math.sqrt(max(0.0, 1.0 - ef))
    bf = b_rem / max(b_total, 1e-18)
    return out_sd, {
        "condition": condition,
        "n_dirs": n_dirs,
        "n_modules_modified": n_mod,
        "energy_removed_frac": round(ef, 8),
        "norm_reduction_frac": round(nf, 8),
        "b_energy_removed_frac": round(bf, 8),
        "max_orth_residual_fp32": round(max_orth_res, 10),
    }


def apply_zero_upper(
    fresh_sd: Dict[str, torch.Tensor],
    fresh_svds: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    l_cut: int,
) -> Tuple[Dict[str, torch.Tensor], dict]:
    """Zero B_fresh strictly for layers > l_cut; leave layers <= l_cut and all A bit-identical."""
    km = parse_lora_keys(fresh_sd)
    out_sd = {k: v.clone() for k, v in fresh_sd.items()}
    e_total = 0.0
    e_rem = 0.0
    n_mod = 0
    for (li, m), (_, s, _) in fresh_svds.items():
        em = float((s * s).sum().item())
        e_total += em
        if li > l_cut:
            bk = km[(li, m, "B")]
            out_sd[bk] = torch.zeros_like(fresh_sd[bk])
            e_rem += em
            n_mod += 1
    ef = e_rem / max(e_total, 1e-18)
    return out_sd, {
        "condition": "zero_upper",
        "l_cut": l_cut,
        "n_modules_modified": n_mod,
        "energy_removed_frac": round(ef, 8),
        "norm_reduction_frac": round(1.0 - math.sqrt(max(0.0, 1.0 - ef)), 8),
    }


def apply_scale_match_low(
    fresh_sd: Dict[str, torch.Tensor],
    fresh_svds: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    l_cut: int,
    target_energy_removed_frac: float,
) -> Tuple[Dict[str, torch.Tensor], dict]:
    """Uniformly shrink B_fresh in layers <= l_cut so global ||dW_fresh||_F^2 drops by exact target_energy_removed_frac."""
    km = parse_lora_keys(fresh_sd)
    out_sd = {k: v.clone() for k, v in fresh_sd.items()}
    e_total = sum(float((s * s).sum().item()) for _, s, _ in fresh_svds.values())
    e_low = sum(float((s * s).sum().item()) for (li, _), (_, s, _) in fresh_svds.items() if li <= l_cut)
    e_rem_target = target_energy_removed_frac * e_total
    # Removing (1 - gamma^2) * e_low = e_rem_target => gamma = sqrt(1 - e_rem_target / e_low)
    ratio = e_rem_target / max(e_low, 1e-18)
    assert 0.0 <= ratio < 1.0, f"Cannot match energy {target_energy_removed_frac:.4f} inside layers <= {l_cut} (e_low/e_total={e_low/e_total:.4f})"
    gamma = math.sqrt(1.0 - ratio)
    n_mod = 0
    for (li, m) in fresh_svds:
        if li <= l_cut:
            bk = km[(li, m, "B")]
            out_sd[bk] = (fresh_sd[bk].to(torch.float64) * gamma).to(dtype=fresh_sd[bk].dtype)
            n_mod += 1
    actual_ef = ((1.0 - gamma * gamma) * e_low) / max(e_total, 1e-18)
    return out_sd, {
        "condition": "scale_match_low",
        "l_cut": l_cut,
        "gamma": round(gamma, 8),
        "n_modules_modified": n_mod,
        "energy_removed_frac": round(actual_ef, 8),
        "norm_reduction_frac": round(1.0 - math.sqrt(max(0.0, 1.0 - actual_ef)), 8),
        "match_abs_err": round(abs(actual_ef - target_energy_removed_frac), 12),
    }


def measure_subspace_capture(
    target_svds: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    probe_U: Dict[Tuple[int, str], torch.Tensor],
    exclude_U: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int,
    ks: Sequence[int] = (1, 4, 18, 32),
) -> dict:
    """Measure how much of target's energy in perp(exclude_U) is captured by probe_U[:, :k],
    split into all layers, lower/mid (<= l_cut), and upper (> l_cut)."""
    buckets = {
        "all": {"eT": 0.0, "cap": {k: 0.0 for k in ks}, "ch": {k: 0.0 for k in ks}},
        "low": {"eT": 0.0, "cap": {k: 0.0 for k in ks}, "ch": {k: 0.0 for k in ks}},
        "upper": {"eT": 0.0, "cap": {k: 0.0 for k in ks}, "ch": {k: 0.0 for k in ks}},
    }
    for (li, m), (Ut, st, _) in target_svds.items():
        Qex = exclude_U.get((li, m))
        Up_raw = probe_U.get((li, m))
        if Up_raw is None or Up_raw.numel() == 0:
            continue
        # Project both target and probe into perp(Qex)
        Ut_p, st_p = project_out_left_basis(Ut, st, Qex)
        # Orthonormalize probe columns inside perp(Qex) preserving order (QR without pivoting)
        if Qex is not None and Qex.numel() > 0 and Qex.shape[1] > 0:
            Up_clean = Up_raw.to(torch.float64) - Qex @ (Qex.T @ Up_raw.to(torch.float64))
        else:
            Up_clean = Up_raw.to(torch.float64)
        Qp, Rp = torch.linalg.qr(Up_clean, mode="reduced")
        # Keep non-degenerate columns in original rank order
        diag = Rp.diagonal().abs()
        max_d = max(float(diag.max().item()), 1e-12) if diag.numel() > 0 else 1.0
        valid = diag > (1e-10 * max_d)
        Qp = Qp[:, valid]

        eM = float((st_p * st_p).sum().item())
        if eM <= 0:
            continue
        dout = Ut.shape[0]
        d_ex = Qex.shape[1] if (Qex is not None and Qex.numel() > 0) else 0
        eff_d = max(dout - d_ex, 1)
        row_u = (((Qp.T @ Ut_p) * st_p.unsqueeze(0)) ** 2).sum(1)

        bkeys = ("all", "low" if li <= l_cut else "upper")
        for bk in bkeys:
            b = buckets[bk]
            b["eT"] += eM
            for k in ks:
                kk = min(k, int(row_u.shape[0]))
                b["cap"][k] += float(row_u[:kk].sum().item())
                b["ch"][k] += kk * eM / eff_d

    out = {}
    for bk, b in buckets.items():
        eT = max(b["eT"], 1e-30)
        out[bk] = {
            f"k{k}": {
                "frac": round(b["cap"][k] / eT, 6),
                "x_chance": round(b["cap"][k] / max(b["ch"][k], 1e-30), 2),
            }
            for k in ks
        }
    return out
