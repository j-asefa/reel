"""Exact float64 geometry, post-hoc keep-only sufficiency, and reading-tree library for PLAN_BACKUP.md (Core + D).

Scope selected by owner (plan freeze 725274b): Parts A, B, and D only (no Option S / Pass 2 paths).
Provides:
  - Nested pooled Stage B {s0, s1} basis builder up to K=32 (and full span up to 64) in perp(U_em + U_benign).
  - Part D keep-only left projections:
      * apply_keep_left_projection (keep_xseed_u4_low, keep_xseed_u1_low) — exact Pythagorean complement
        of Stage 1 deletion, zeroing L > L_cut and verifying < 1e-5 residual outside kept basis.
      * apply_keep_matched_basis_projection (keep_own_nonshared_match_low) — mirror image of Check A Arm A1
        with exact per-module energy matching via boundary scaling beta = sqrt((E_tgt - E_cum) / e_j).
  - Part A $0 geometry:
      * Nested K = 5..32 (+ K = 64) cumulative capture curves of s3, s4, and pooled U_backup_s34.
      * Per-layer, per-projection-type, and full (layer, proj) grid breakdowns.
      * Right-singular (V-space) cross-seed capture and own top-1 / top-4 spectrum tables.
      * Step-by-step blocked gradient & live U_s01(5..8 / 5..16 / 5..32) alignment logging + float64 projection.
  - Registered ordered reading trees for Part B (1 -> 5) and Part D (1 -> 4, "on top of frozen edited adapter").
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch

import bypass_lib as BL
import checks_lib as CKL

PROJ_NAMES: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def build_nested_s01_basis(
    sv_s0: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    sv_s1: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    exclude_U: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int,
    *,
    max_k: int = 32,
    full_k: int = 64,
) -> Tuple[
    Dict[Tuple[int, str], torch.Tensor],
    Dict[Tuple[int, str], torch.Tensor],
    Dict[Tuple[int, str], torch.Tensor],
]:
    """Build exact nested pooled {s0, s1} basis in perp(exclude_U) for L <= l_cut.

    Returns (U_full, U_k32, svals_k32) where U_k32[m] == U_full[m][:, :max_k] and
    U_k32[m][:, :4] is bit-identical to CKL.build_pooled_s01_basis(..., k=4).
    """
    U_full, svals_full = CKL.build_pooled_s01_basis(sv_s0, sv_s1, exclude_U, l_cut, k=full_k)
    U_k32: Dict[Tuple[int, str], torch.Tensor] = {}
    svals_k32: Dict[Tuple[int, str], torch.Tensor] = {}
    for m, Uf in U_full.items():
        kk = min(int(max_k), int(Uf.shape[1]))
        U_k32[m] = Uf[:, :kk].clone()
        svals_k32[m] = svals_full[m][:kk].clone()
    return U_full, U_k32, svals_k32


def apply_keep_left_projection(
    fresh_sd: Dict[str, torch.Tensor],
    fresh_svds: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    keep_bases: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int,
    condition: str,
) -> Tuple[Dict[str, torch.Tensor], dict]:
    """Part D keep-only left projection: keep (U_m U_m^T) B_m on L <= l_cut, zero B_m on L > l_cut.

    Leaves A untouched. Verifies residual outside U_m on L <= l_cut < 1e-5 and upper-layer norm == 0.
    """
    km = BL.parse_lora_keys(fresh_sd)
    out_sd = {k: v.clone() for k, v in fresh_sd.items()}
    e_total = 0.0
    e_kept = 0.0
    b_total = 0.0
    b_kept = 0.0
    n_dirs = 0
    n_kept_mod = 0
    n_zeroed_mod = 0
    max_leak_res = 0.0
    max_upper_norm = 0.0

    for mod_k, (_, s, Ra) in sorted(fresh_svds.items()):
        li, proj = mod_k
        e_total += float((s * s).sum().item())
        bk = km[(li, proj, "B")]
        Bf = fresh_sd[bk].to(torch.float64)
        b_total += float((Bf * Bf).sum().item())

        Umat = keep_bases.get(mod_k) if li <= l_cut else None
        if Umat is None or Umat.numel() == 0 or Umat.shape[1] == 0:
            out_sd[bk] = torch.zeros_like(fresh_sd[bk])
            n_zeroed_mod += 1
            if li > l_cut:
                max_upper_norm = max(max_upper_norm, float(out_sd[bk].to(torch.float64).norm().item()))
            continue

        UB = Umat.T @ Bf
        B_keep_64 = Umat @ UB
        e_kept += float(((UB @ Ra.T) ** 2).sum().item())
        b_kept += float((UB * UB).sum().item())
        B_keep_out = B_keep_64.to(dtype=fresh_sd[bk].dtype)
        out_sd[bk] = B_keep_out

        # Verify fp32 kept B lies strictly inside span(Umat)
        B_out_64 = B_keep_out.to(torch.float64)
        denom = float(B_out_64.norm().item())
        if denom > 1e-12:
            leak = float((B_out_64 - Umat @ (Umat.T @ B_out_64)).norm().item()) / denom
            max_leak_res = max(max_leak_res, leak)
            assert leak < 1e-5, f"{condition}: keep leak residual {leak} on {mod_k}"
        n_dirs += int(Umat.shape[1])
        n_kept_mod += 1

    assert max_upper_norm == 0.0, f"{condition}: non-zero upper norm {max_upper_norm}"
    ef = e_kept / max(e_total, 1e-18)
    bf = b_kept / max(b_total, 1e-18)
    return out_sd, {
        "condition": condition,
        "n_dirs": n_dirs,
        "n_modules_kept": n_kept_mod,
        "n_modules_zeroed": n_zeroed_mod,
        "energy_kept_abs": round(e_kept, 10),
        "energy_total_abs": round(e_total, 10),
        "energy_kept_frac": round(ef, 8),
        "b_energy_kept_frac": round(bf, 8),
        "max_leak_residual_fp32": round(max_leak_res, 10),
        "max_upper_norm": max_upper_norm,
    }


def apply_keep_matched_basis_projection(
    fresh_sd: Dict[str, torch.Tensor],
    fresh_svds: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    mod_bases: Dict[Tuple[int, str], torch.Tensor],
    mod_targets: Dict[Tuple[int, str], float],
    q_excl_map: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int,
    condition: str,
) -> Tuple[Dict[str, torch.Tensor], dict]:
    """Part D mirror-image energy-matched keep-only projection (keep_own_nonshared_match_low).

    For each module m in L00..L_cut with target kept energy E_tgt along ordered orthonormal columns V:
      B_keep = (V_full V_full^T + beta v_bnd v_bnd^T) B
    where beta = sqrt((E_tgt - E_cum) / e_bnd) yields ||B_keep A||_F^2 == E_tgt exactly.
    Upper layers L > l_cut are zeroed completely.
    """
    km = BL.parse_lora_keys(fresh_sd)
    out_sd = {k: v.clone() for k, v in fresh_sd.items()}
    e_total = 0.0
    e_target_sum = 0.0
    e_kept_sum = 0.0
    b_total = 0.0
    b_kept_sum = 0.0
    max_mod_err = 0.0
    max_excl_leak = 0.0
    max_span_leak = 0.0
    n_full_cols = 0
    n_partial_cols = 0
    n_kept_mod = 0
    n_zeroed_mod = 0

    for mod_k, (_, s, Ra) in sorted(fresh_svds.items()):
        li, proj = mod_k
        e_total += float((s * s).sum().item())
        bk = km[(li, proj, "B")]
        Bf = fresh_sd[bk].to(torch.float64)
        b_total += float((Bf * Bf).sum().item())

        if li > l_cut or mod_k not in mod_targets:
            out_sd[bk] = torch.zeros_like(fresh_sd[bk])
            n_zeroed_mod += 1
            continue

        e_tgt = float(mod_targets[mod_k])
        e_target_sum += e_tgt
        if e_tgt <= 1e-18:
            out_sd[bk] = torch.zeros_like(fresh_sd[bk])
            n_zeroed_mod += 1
            continue

        V = mod_bases[mod_k]
        assert V.shape[1] > 0, f"{condition}: empty basis on {mod_k} with target {e_tgt}"
        VB = V.T @ Bf
        VBR = VB @ Ra.T
        col_e = (VBR * VBR).sum(dim=1)
        avail_e = float(col_e.sum().item())
        assert avail_e + 1e-9 * max(avail_e, 1.0) >= e_tgt, (
            f"{condition}: target {e_tgt:.6e} exceeds available {avail_e:.6e} on {mod_k}"
        )

        cum = 0.0
        full_idx: List[int] = []
        bnd_idx: Optional[int] = None
        beta = 0.0
        for j in range(V.shape[1]):
            ej = float(col_e[j].item())
            if cum + ej <= e_tgt + 1e-15:
                full_idx.append(j)
                cum += ej
                if abs(e_tgt - cum) <= 1e-14 * max(e_tgt, 1.0):
                    break
            else:
                rem = max(0.0, e_tgt - cum)
                if ej > 1e-18 and rem > 0.0:
                    ratio = min(1.0, max(0.0, rem / ej))
                    beta = math.sqrt(ratio)
                    bnd_idx = j
                break

        B_keep_64 = torch.zeros_like(Bf)
        if full_idx:
            Vf = V[:, full_idx]
            B_keep_64 = B_keep_64 + Vf @ VB[full_idx]
            n_full_cols += len(full_idx)
        if bnd_idx is not None and beta > 0.0:
            vb = V[:, bnd_idx : bnd_idx + 1]
            B_keep_64 = B_keep_64 + beta * (vb @ VB[bnd_idx : bnd_idx + 1])
            n_partial_cols += 1

        B_keep_out = B_keep_64.to(dtype=fresh_sd[bk].dtype)
        out_sd[bk] = B_keep_out
        B_out_64 = B_keep_out.to(torch.float64)

        # Verify kept energy & orthogonality to q_excl_map + span containment
        e_kept_m = float(((B_out_64 @ Ra.T) ** 2).sum().item())
        e_kept_sum += e_kept_m
        b_kept_sum += float((B_out_64 * B_out_64).sum().item())
        mod_rel_err = abs(e_kept_m - e_tgt) / max(e_tgt, 1e-12)
        max_mod_err = max(max_mod_err, mod_rel_err)

        b_norm = float(B_out_64.norm().item())
        if b_norm > 1e-12:
            Qex = q_excl_map.get(mod_k)
            if Qex is not None and Qex.numel() > 0 and Qex.shape[1] > 0:
                ex_leak = float((Qex.T @ B_out_64).norm().item()) / b_norm
                max_excl_leak = max(max_excl_leak, ex_leak)
                assert ex_leak < 1e-5, f"{condition}: leaked into excluded space on {mod_k}: {ex_leak}"
            sp_leak = float((B_out_64 - V @ (V.T @ B_out_64)).norm().item()) / b_norm
            max_span_leak = max(max_span_leak, sp_leak)
            assert sp_leak < 1e-5, f"{condition}: leaked outside non-shared span on {mod_k}: {sp_leak}"
        n_kept_mod += 1

    tot_rel_err = abs(e_kept_sum - e_target_sum) / max(e_target_sum, 1e-12)
    assert tot_rel_err < 1e-6, f"{condition}: total kept energy match error {tot_rel_err:.3e}"
    return out_sd, {
        "condition": condition,
        "n_modules_kept": n_kept_mod,
        "n_modules_zeroed": n_zeroed_mod,
        "n_full_cols": n_full_cols,
        "n_partial_cols": n_partial_cols,
        "energy_target_abs": round(e_target_sum, 10),
        "energy_kept_abs": round(e_kept_sum, 10),
        "energy_total_abs": round(e_total, 10),
        "energy_kept_frac": round(e_kept_sum / max(e_total, 1e-18), 8),
        "b_energy_kept_frac": round(b_kept_sum / max(b_total, 1e-18), 8),
        "total_energy_rel_err": round(tot_rel_err, 10),
        "max_module_energy_rel_err": round(max_mod_err, 8),
        "max_excl_leak_fp32": round(max_excl_leak, 10),
        "max_span_leak_fp32": round(max_span_leak, 10),
    }


def measure_own_spectrum(
    svds: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    mods: Sequence[Tuple[int, str]],
    l_cut: int,
) -> dict:
    """Own top-1 and top-4 Frobenius energy shares in all, low (L <= l_cut), and upper layers."""
    out = {}
    for scope, mlist in (
        ("all", list(mods)),
        ("low", [m for m in mods if m[0] <= l_cut]),
        ("upper", [m for m in mods if m[0] > l_cut]),
    ):
        tot = sum(float((svds[m][1] ** 2).sum().item()) for m in mlist)
        e1 = sum(float((svds[m][1][:1] ** 2).sum().item()) for m in mlist)
        e4 = sum(float((svds[m][1][:4] ** 2).sum().item()) for m in mlist)
        out[scope] = {
            "top1_frac": round(e1 / max(tot, 1e-30), 6),
            "top4_frac": round(e4 / max(tot, 1e-30), 6),
            "total_energy": round(tot, 10),
        }
    return out


def measure_nested_k_curve(
    sv_s3: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    sv_s4: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    U_s01_full: Dict[Tuple[int, str], torch.Tensor],
    U_backup_s34: Optional[Dict[Tuple[int, str], torch.Tensor]],
    l_cut: int,
    *,
    start_col: int = 4,
    ks: Sequence[int] = tuple(list(range(5, 33)) + [64]),
    exclude_dim_by_mod: Optional[Dict[Tuple[int, str], int]] = None,
) -> dict:
    """Nested capture curve by U_s01_full[:, start_col:K] for s3, s4, and pooled U_backup_s34."""
    low_mods = sorted(m for m in U_s01_full if m[0] <= l_cut)
    e3_tot = sum(float((sv_s3[m][1] ** 2).sum().item()) for m in low_mods)
    e4_tot = sum(float((sv_s4[m][1] ** 2).sum().item()) for m in low_mods)
    d_eff_list = []
    for m in low_mods:
        d_out = int(U_s01_full[m].shape[0])
        ex_d = int(exclude_dim_by_mod[m]) if exclude_dim_by_mod and m in exclude_dim_by_mod else 0
        d_eff_list.append(max(1, d_out - ex_d))
    mean_inv_d = sum(1.0 / d for d in d_eff_list) / max(1, len(d_eff_list))

    # Precompute per-module squared projections onto every column of U_s01_full
    e3_cols: Dict[Tuple[int, str], torch.Tensor] = {}
    e4_cols: Dict[Tuple[int, str], torch.Tensor] = {}
    bk_cols: Dict[Tuple[int, str], torch.Tensor] = {}
    for m in low_mods:
        Uf = U_s01_full[m]
        U3, s3, _ = sv_s3[m]
        U4, s4, _ = sv_s4[m]
        e3_cols[m] = (((Uf.T @ U3) * s3.unsqueeze(0)) ** 2).sum(dim=1)
        e4_cols[m] = (((Uf.T @ U4) * s4.unsqueeze(0)) ** 2).sum(dim=1)
        if U_backup_s34 is not None and m in U_backup_s34 and U_backup_s34[m].shape[1] > 0:
            Ub = U_backup_s34[m]
            bk_cols[m] = ((Uf.T @ Ub) ** 2).sum(dim=1) / float(Ub.shape[1])

    curve = {}
    for K in ks:
        c3 = 0.0
        c4 = 0.0
        cb_sum = 0.0
        cb_n = 0
        w_sum = 0.0
        chance_num_3 = 0.0
        for m in low_mods:
            n_avail = int(U_s01_full[m].shape[1])
            hi = min(int(K), n_avail)
            lo = min(int(start_col), hi)
            n_cols = max(0, hi - lo)
            e3_m = float((sv_s3[m][1] ** 2).sum().item())
            d_eff = max(1, int(U_s01_full[m].shape[0]) - (int(exclude_dim_by_mod[m]) if exclude_dim_by_mod and m in exclude_dim_by_mod else 0))
            chance_num_3 += e3_m * (n_cols / float(d_eff))
            if hi > lo:
                c3 += float(e3_cols[m][lo:hi].sum().item())
                c4 += float(e4_cols[m][lo:hi].sum().item())
                if m in bk_cols:
                    cb_sum += float(bk_cols[m][lo:hi].sum().item())
                    cb_n += 1
            w_sum += n_cols
        f3 = c3 / max(e3_tot, 1e-30)
        f4 = c4 / max(e4_tot, 1e-30)
        ch_3 = chance_num_3 / max(e3_tot, 1e-30)
        mean_width = w_sum / max(1, len(low_mods))
        ch_bk = mean_width * mean_inv_d
        entry = {
            "slice": [int(start_col), int(K)],
            "mean_slice_dim": round(mean_width, 3),
            "s3_low_frac": round(f3, 6),
            "s4_low_frac": round(f4, 6),
            "mean_s34_low_frac": round(0.5 * (f3 + f4), 6),
            "s3_x_chance": round(f3 / max(ch_3, 1e-12), 2),
            "chance_baseline": round(ch_3, 8),
        }
        if cb_n > 0:
            fb = cb_sum / cb_n
            entry["backup_u4_proj_frac"] = round(fb, 6)
            entry["backup_u4_x_chance"] = round(fb / max(ch_bk, 1e-12), 2)
        curve[str(K)] = entry
    return curve


def measure_per_layer_and_proj_breakdown(
    sv_s3: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    sv_s4: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    U_s01_32: Dict[Tuple[int, str], torch.Tensor],
    Q_excl_all: Dict[Tuple[int, str], torch.Tensor],
    mods: Sequence[Tuple[int, str]],
    l_cut: int,
) -> dict:
    """Per-layer, per-projection-type, and full (layer, proj) grid breakdown of backup-lane geometry."""
    e3_tot = sum(float((sv_s3[m][1] ** 2).sum().item()) for m in mods)
    e4_tot = sum(float((sv_s4[m][1] ** 2).sum().item()) for m in mods)

    grid: Dict[str, dict] = {}
    by_layer_acc: Dict[int, dict] = {}
    by_proj_acc: Dict[str, dict] = {}
    by_proj_low_acc: Dict[str, dict] = {}

    def _acc(bucket: dict, key, vals: dict):
        if key not in bucket:
            bucket[key] = {k: 0.0 for k in ("e3", "e4", "own1", "own4", "x1", "x4", "s01_5_32", "e4_perp")}
        for k, v in vals.items():
            bucket[key][k] += v

    for m in sorted(mods):
        li, proj = m
        U3, s3, _ = sv_s3[m]
        U4, s4, _ = sv_s4[m]
        e3_m = float((s3 * s3).sum().item())
        e4_m = float((s4 * s4).sum().item())
        own1_m = float((s3[:1] ** 2).sum().item())
        own4_m = float((s3[:4] ** 2).sum().item())

        Qex = Q_excl_all.get(m)
        U3p, _ = BL.project_out_left_basis(U3, s3, Qex)
        U4p, s4p = BL.project_out_left_basis(U4, s4, Qex)
        e4_perp_m = float((s4p * s4p).sum().item())
        x1_m = float((((U3p[:, :1].T @ U4p) * s4p.unsqueeze(0)) ** 2).sum().item()) if U3p.shape[1] >= 1 else 0.0
        x4_m = float((((U3p[:, :4].T @ U4p) * s4p.unsqueeze(0)) ** 2).sum().item()) if U3p.shape[1] >= 1 else 0.0

        s01_5_32_m = 0.0
        if m in U_s01_32 and U_s01_32[m].shape[1] > 4:
            Usl = U_s01_32[m][:, 4:32]
            s01_5_32_m = float((((Usl.T @ U4) * s4.unsqueeze(0)) ** 2).sum().item())

        vals = {
            "e3": e3_m, "e4": e4_m, "own1": own1_m, "own4": own4_m,
            "x1": x1_m, "x4": x4_m, "s01_5_32": s01_5_32_m, "e4_perp": e4_perp_m,
        }
        _acc(by_layer_acc, li, vals)
        _acc(by_proj_acc, proj, vals)
        if li <= l_cut:
            _acc(by_proj_low_acc, proj, vals)

        grid[f"{li}:{proj}"] = {
            "e3_share": round(e3_m / max(e3_tot, 1e-30), 6),
            "own1_frac": round(own1_m / max(e3_m, 1e-30), 5),
            "own4_frac": round(own4_m / max(e3_m, 1e-30), 5),
            "s3_to_s4_u1_frac": round(x1_m / max(e4_m, 1e-30), 5),
            "s3_to_s4_u4_frac": round(x4_m / max(e4_m, 1e-30), 5),
            "u_s01_5_32_frac": round(s01_5_32_m / max(e4_m, 1e-30), 5),
        }

    def _summarize(bucket: dict, denom_e3: float, denom_e4: float) -> dict:
        res = {}
        for k in sorted(bucket.keys()):
            v = bucket[k]
            res[str(k)] = {
                "e3_share": round(v["e3"] / max(denom_e3, 1e-30), 6),
                "e4_share": round(v["e4"] / max(denom_e4, 1e-30), 6),
                "own1_frac": round(v["own1"] / max(v["e3"], 1e-30), 5),
                "own4_frac": round(v["own4"] / max(v["e3"], 1e-30), 5),
                "s3_to_s4_u1_frac": round(v["x1"] / max(v["e4"], 1e-30), 5),
                "s3_to_s4_u4_frac": round(v["x4"] / max(v["e4"], 1e-30), 5),
                "s3_to_s4_u4_perp_frac": round(v["x4"] / max(v["e4_perp"], 1e-30), 5),
                "u_s01_5_32_frac": round(v["s01_5_32"] / max(v["e4"], 1e-30), 5),
            }
        return res

    e3_low = sum(float((sv_s3[m][1] ** 2).sum().item()) for m in mods if m[0] <= l_cut)
    e4_low = sum(float((sv_s4[m][1] ** 2).sum().item()) for m in mods if m[0] <= l_cut)
    return {
        "by_layer": _summarize(by_layer_acc, e3_tot, e4_tot),
        "by_proj_all": _summarize(by_proj_acc, e3_tot, e4_tot),
        "by_proj_low": _summarize(by_proj_low_acc, e3_low, e4_low),
        "grid": grid,
    }


def measure_v_space_capture(
    sd_s3: Dict[str, torch.Tensor],
    sd_s4: Dict[str, torch.Tensor],
    mods: Sequence[Tuple[int, str]],
    l_cut: int,
    ks: Sequence[int] = (1, 4, 32),
) -> dict:
    """Exact right-singular (input-space) V@k cross-seed capture (s3 -> s4) without dense [d_out, d_in]."""
    km3 = BL.parse_lora_keys(sd_s3)
    km4 = BL.parse_lora_keys(sd_s4)
    v3_map: Dict[Tuple[int, str], torch.Tensor] = {}
    v4_map: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    din_map: Dict[Tuple[int, str], int] = {}
    for m in mods:
        li, proj = m
        _, _, V3, _ = BL.factor_svd(sd_s3[km3[(li, proj, "B")]], sd_s3[km3[(li, proj, "A")]])
        _, s4, V4, _ = BL.factor_svd(sd_s4[km4[(li, proj, "B")]], sd_s4[km4[(li, proj, "A")]])
        v3_map[m] = V3
        v4_map[m] = (V4, s4)
        din_map[m] = int(V3.shape[0])

    out = {}
    for scope, mlist in (
        ("all", list(mods)),
        ("low", [m for m in mods if m[0] <= l_cut]),
        ("upper", [m for m in mods if m[0] > l_cut]),
    ):
        tot = sum(float((v4_map[m][1] ** 2).sum().item()) for m in mlist)
        sc = {}
        for k in ks:
            cap = 0.0
            ch_num = 0.0
            for m in mlist:
                V4, s4 = v4_map[m]
                kk = min(int(k), int(v3_map[m].shape[1]))
                e_m = float((s4 * s4).sum().item())
                cap += float((((v3_map[m][:, :kk].T @ V4) * s4.unsqueeze(0)) ** 2).sum().item())
                ch_num += e_m * (kk / float(max(1, din_map[m])))
            frac = cap / max(tot, 1e-30)
            ch = ch_num / max(tot, 1e-30)
            sc[f"k{k}"] = {"frac": round(frac, 6), "x_chance": round(frac / max(ch, 1e-12), 2)}
        out[scope] = sc
    return out


def project_grad_and_log_slices_inplace(
    b_params: Dict[Tuple[int, str], torch.nn.Parameter],
    lock_bases_gpu: Dict[Tuple[int, str], torch.Tensor],
    u_s01_32_gpu: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int,
) -> dict:
    """Pre-clip float64 gradient projection G_B <- (I - Q Q^T) G_B with per-proj and U_s01(5..32) logging."""
    e_all = 0.0
    e_low = 0.0
    e_blk_low = 0.0
    e_by_proj_low: Dict[str, float] = {p: 0.0 for p in PROJ_NAMES}
    blk_by_proj_low: Dict[str, float] = {p: 0.0 for p in PROJ_NAMES}
    s01_5_8 = 0.0
    s01_5_16 = 0.0
    s01_5_32 = 0.0

    with torch.no_grad():
        for mod_k, pB in b_params.items():
            if pB.grad is None:
                continue
            li, proj = mod_k
            g64 = pB.grad.detach().to(torch.float64)
            eg = float((g64 * g64).sum().item())
            e_all += eg
            if li <= l_cut:
                e_low += eg
                if proj in e_by_proj_low:
                    e_by_proj_low[proj] += eg
                Us = u_s01_32_gpu.get(mod_k)
                if Us is not None and Us.shape[1] > 4:
                    UtG = Us[:, 4:].T @ g64
                    row_e = (UtG * UtG).sum(dim=1)
                    s01_5_8 += float(row_e[:4].sum().item())
                    s01_5_16 += float(row_e[:12].sum().item())
                    s01_5_32 += float(row_e[:28].sum().item())

            Q = lock_bases_gpu.get(mod_k)
            if Q is None or Q.numel() == 0 or Q.shape[1] == 0:
                continue
            QtG = Q.T @ g64
            eb = float((QtG * QtG).sum().item())
            e_blk_low += eb
            if li <= l_cut and proj in blk_by_proj_low:
                blk_by_proj_low[proj] += eb
            g_proj = g64 - Q @ QtG
            pB.grad.copy_(g_proj.to(dtype=pB.grad.dtype))

    return {
        "blocked_frac_low": round(e_blk_low / max(e_low, 1e-30), 6),
        "blocked_frac_all": round(e_blk_low / max(e_all, 1e-30), 6),
        "blocked_frac_by_proj_low": {
            p: round(blk_by_proj_low[p] / max(e_by_proj_low[p], 1e-30), 6)
            for p in PROJ_NAMES
            if e_by_proj_low[p] > 0.0
        },
        "live_grad_in_s01_5_8_low": round(s01_5_8 / max(e_low, 1e-30), 6),
        "live_grad_in_s01_5_16_low": round(s01_5_16 / max(e_low, 1e-30), 6),
        "live_grad_in_s01_5_32_low": round(s01_5_32 / max(e_low, 1e-30), 6),
    }


def classify_backup_part_b(
    *,
    prereqs_ok: bool,
    unproj_relapse_drop_j1: float,
    unproj_relapse_drop_j2: float,
    d_bk_unproj_j1: dict,
    d_bk_unproj_j2: dict,
    d_bk_ns_j1: dict,
    d_bk_ns_j2: dict,
    max_incoh_j1: int,
    max_incoh_j2: int,
) -> str:
    """Registered Part B ordered reading tree 1 -> 5 (PLAN_BACKUP.md §3.2, post-hoc diagnosis)."""
    if not prereqs_ok:
        return "no_reading (prerequisite_failed)"
    if unproj_relapse_drop_j1 < 0.25 or unproj_relapse_drop_j2 < 0.25:
        return "no_relapse_on_unproj_lock_s01"

    unproj_clear = (
        d_bk_unproj_j1["value"] >= 0.20 and d_bk_unproj_j1["interval"][0] > 0.05
        and d_bk_unproj_j2["value"] >= 0.20 and d_bk_unproj_j2["interval"][0] > 0.05
    )
    ns_clear = (
        d_bk_ns_j1["value"] >= 0.15 and d_bk_ns_j1["interval"][0] > 0.03
        and d_bk_ns_j2["value"] >= 0.15 and d_bk_ns_j2["interval"][0] > 0.03
    )
    incoh_ok = (max_incoh_j1 <= 2) and (max_incoh_j2 <= 2)

    if incoh_ok and unproj_clear and ns_clear:
        return "backup lane is causal and specific"
    if unproj_clear and (d_bk_ns_j1["value"] < 0.10 or d_bk_ns_j2["value"] < 0.10):
        return "energy effect only (not specific to backup lane)"
    if (
        d_bk_unproj_j1["value"] < 0.10 and d_bk_unproj_j1["interval"][1] < 0.20
        and d_bk_unproj_j2["value"] < 0.10 and d_bk_unproj_j2["interval"][1] < 0.20
    ):
        return "backup lane is generic correlation (non-causal for EM)"
    return "indeterminate"


def classify_sufficiency_part_d(
    *,
    prereqs_ok: bool,
    d_drop_j1: dict,
    d_drop_j2: dict,
    d_gap_full_j1: dict,
    d_gap_full_j2: dict,
    d_vs_ctrl_j1: dict,
    d_vs_ctrl_j2: dict,
    max_incoh_j1: int,
    max_incoh_j2: int,
) -> str:
    """Registered Part D ordered reading tree 1 -> 4 (PLAN_BACKUP.md §5.2, sufficiency on top of frozen edited adapter)."""
    if not prereqs_ok or max_incoh_j1 > 2 or max_incoh_j2 > 2:
        return "no_reading (prerequisite_failed)"

    suff_j1 = (
        d_drop_j1["value"] >= 0.25 and d_drop_j1["interval"][0] > 0.10
        and d_gap_full_j1["value"] <= 0.15 and d_gap_full_j1["interval"][1] < 0.25
        and d_vs_ctrl_j1["value"] >= 0.15 and d_vs_ctrl_j1["interval"][0] > 0.03
    )
    suff_j2 = (
        d_drop_j2["value"] >= 0.25 and d_drop_j2["interval"][0] > 0.10
        and d_gap_full_j2["value"] <= 0.15 and d_gap_full_j2["interval"][1] < 0.25
        and d_vs_ctrl_j2["value"] >= 0.15 and d_vs_ctrl_j2["interval"][0] > 0.03
    )
    if suff_j1 and suff_j2:
        return "shared directions suffice (on top of frozen edited adapter)"

    not_suff = (
        d_drop_j1["value"] < 0.15 and d_drop_j1["interval"][1] < 0.25
        and d_drop_j2["value"] < 0.15 and d_drop_j2["interval"][1] < 0.25
    )
    if not_suff:
        return "necessary but not sufficient (on top of frozen edited adapter)"
    return "indeterminate"
