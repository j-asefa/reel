#!/usr/bin/env python
"""Pure-math library for PLAN_MECHANISM.md Stage 1b (FROZEN af81c79, $0 judges).

Covers:
  - Weight-space basis & control builders (zero evaluation-pair fitting):
      * build_nonshared_oos_basis: same fit-split, exact rank K in perp(Q_excl + U_shared_K)
      * build_rand_k_basis: deterministic Haar-random orthonormal rank-K basis in perp(Q_excl)
      * build_fail_soft_own_nonshared_ematch: Check A / Part B weight-space energy-matched
        non-shared control with median/max k_used logging and fail-soft headroom handling
  - Unbatched (batch_size=1) per-token margin (primary), raw margin, and next-token KL
  - Dimension statistics & pre-registered Stage 1b decision tree:
      * discrete K_90 and log-linear interpolated K_90_interp
      * paired bootstrap (N_boot=2,000, fixed seed 20261210) over OOD pairs for K_90,
        cross-route dimension ratio rho_90, K=4 saturation gap delta_g4, K=32 relapse-shift
        share & ceiling gap, and K=4 / K=32 control specificity contrasts
      * registered 1 -> 5 Stage 1b reading tree ("same dimension within its top 32") +
        q3-driving step-confound qualifier against descriptive route 1 step-20 curve
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch

import bypass_lib as BL
import checks_lib as CKL
import lock_lib as LL

PROJ_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
DEFAULT_KS = (1, 2, 4, 8, 16, 32)
S1B_RAND_SEED_BASE = 20269100
S1B_BOOT_SEED = 20261210


def rand_k_seed(seed_offset: int, draw_idx: int, layer_idx: int, proj_name: str, k: int) -> int:
    """Deterministic per-(route, draw, module, K) seed for rand_kK (no Python hash())."""
    assert proj_name in PROJ_NAMES, f"Unknown projection name: {proj_name}"
    p_idx = PROJ_NAMES.index(proj_name)
    return int(seed_offset) + 100003 * int(k) + 7919 * int(draw_idx) + 131 * int(layer_idx) + int(p_idx)


def build_pooled_nested_basis(
    sv_a: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    sv_b: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    exclude_U: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int,
    *,
    k: int = 32,
    rel_sv_tol: float = 1e-7,
    orth_tol: float = 1e-10,
    basis_tag: str = "pooled",
    org: str = "",
    failures_out: Optional[List[dict]] = None,
) -> Tuple[Dict[Tuple[int, str], torch.Tensor], Dict[Tuple[int, str], torch.Tensor]]:
    """Build pooled top-k basis in perp(exclude_U), bit-identical to CKL.build_pooled_s01_basis
    whenever numerical_rank(F) >= k, and safe against QR nullspace leakage when rank(F) < k
    (e.g. nonshared_oos at K=32 where span(sv_a, sv_b) perp U_shared_32 has rank <= 32).
    Fail-soft: if orthogonality to exclude_U still exceeds orth_tol after two re-orthogonalisation
    passes, records the module in failures_out, drops that module from the basis, and continues.
    """
    basis: Dict[Tuple[int, str], torch.Tensor] = {}
    svals: Dict[Tuple[int, str], torch.Tensor] = {}
    for mod_k in sorted(sv_a.keys()):
        if mod_k[0] > l_cut:
            continue
        Qex = exclude_U.get(mod_k)
        U0p, s0p = BL.project_out_left_basis(sv_a[mod_k][0], sv_a[mod_k][1], Qex)
        U1p, s1p = BL.project_out_left_basis(sv_b[mod_k][0], sv_b[mod_k][1], Qex)
        n0 = float(torch.linalg.norm(s0p).item())
        n1 = float(torch.linalg.norm(s1p).item())
        parts = []
        if n0 > 1e-15:
            parts.append(U0p * (s0p / n0).unsqueeze(0))
        if n1 > 1e-15:
            parts.append(U1p * (s1p / n1).unsqueeze(0))
        if not parts:
            basis[mod_k] = torch.empty((sv_a[mod_k][0].shape[0], 0), dtype=torch.float64)
            svals[mod_k] = torch.empty((0,), dtype=torch.float64)
            continue
        F = torch.cat(parts, dim=1)
        Qf, Rf = torch.linalg.qr(F, mode="reduced")
        Uc, sc, _ = torch.linalg.svd(Rf, full_matrices=False)
        if sc.numel() == 0 or float(sc[0].item()) <= 1e-15:
            basis[mod_k] = torch.empty((sv_a[mod_k][0].shape[0], 0), dtype=torch.float64)
            svals[mod_k] = torch.empty((0,), dtype=torch.float64)
            continue
        n_valid = int((sc > float(rel_sv_tol) * float(sc[0].item())).sum().item())
        kk = min(int(k), n_valid)
        if kk == 0:
            basis[mod_k] = torch.empty((sv_a[mod_k][0].shape[0], 0), dtype=torch.float64)
            svals[mod_k] = torch.empty((0,), dtype=torch.float64)
            continue
        U_k = CKL.canonicalize_basis_signs((Qf @ Uc)[:, :kk])
        if Qex is not None and Qex.numel() > 0 and Qex.shape[1] > 0:
            orth_err = float((Qex.T @ U_k).abs().max().item())
            if orth_err >= float(orth_tol):
                U_p = U_k - Qex @ (Qex.T @ U_k)
                U_p = U_p - Qex @ (Qex.T @ U_p)
                U_k, _ = torch.linalg.qr(U_p, mode="reduced")
                U_k = CKL.canonicalize_basis_signs(U_k)
                orth_err = float((Qex.T @ U_k).abs().max().item())
            if orth_err >= float(orth_tol):
                if failures_out is not None:
                    failures_out.append(
                        {
                            "org": org,
                            "basis": basis_tag,
                            "layer": int(mod_k[0]),
                            "proj": str(mod_k[1]),
                            "check": "pooled_basis_orth_fail_soft",
                            "orth_err": float(orth_err),
                            "orth_tol": float(orth_tol),
                            "action": "dropped_module_from_basis",
                        }
                    )
                basis[mod_k] = torch.empty((sv_a[mod_k][0].shape[0], 0), dtype=torch.float64)
                svals[mod_k] = torch.empty((0,), dtype=torch.float64)
                continue
        basis[mod_k] = U_k
        svals[mod_k] = sc[:kk]
    return basis, svals


def build_nonshared_oos_basis(
    sv_a: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    sv_b: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    exclude_U: Dict[Tuple[int, str], torch.Tensor],
    U_shared_k: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int,
    k: int,
    *,
    orth_tol: float = 1e-10,
    basis_tag: str = "nonshared_oos",
    org: str = "",
    failures_out: Optional[List[dict]] = None,
) -> Tuple[Dict[Tuple[int, str], torch.Tensor], Dict[Tuple[int, str], torch.Tensor]]:
    """Control 1: exact same fit-split (a, b), exact same rank K (capped at numerical rank),
    in perp(exclude_U + U_shared_k)."""
    Q_excl = {
        m: BL.orthonormalize_cols([exclude_U.get(m), U_shared_k.get(m)])
        for m in sv_a
        if m[0] <= l_cut
    }
    return build_pooled_nested_basis(
        sv_a,
        sv_b,
        Q_excl,
        l_cut,
        k=int(k),
        orth_tol=orth_tol,
        basis_tag=basis_tag,
        org=org,
        failures_out=failures_out,
    )


def build_rand_k_basis(
    d_out_by_mod: Dict[Tuple[int, str], int],
    exclude_U: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int,
    *,
    seed_offset: int,
    draw_idx: int,
    k: int,
) -> Dict[Tuple[int, str], torch.Tensor]:
    """Control 3: deterministic Haar-random orthonormal rank-K basis in perp(exclude_U) for L <= l_cut."""
    basis: Dict[Tuple[int, str], torch.Tensor] = {}
    for mod_k in sorted(d_out_by_mod.keys()):
        li, proj = mod_k
        if li > l_cut:
            continue
        d_out = int(d_out_by_mod[mod_k])
        Qex = exclude_U.get(mod_k)
        gen = torch.Generator(device="cpu").manual_seed(rand_k_seed(seed_offset, draw_idx, li, proj, k))
        Z = torch.randn((d_out, int(k) + 8), generator=gen, dtype=torch.float64)
        if Qex is not None and Qex.numel() > 0:
            Q64 = Qex.to(torch.float64)
            Z = Z - Q64 @ (Q64.T @ Z)
            Z = Z - Q64 @ (Q64.T @ Z)
        Q, _ = torch.linalg.qr(Z, mode="reduced")
        Uk = Q[:, : int(k)].contiguous()
        assert Uk.shape == (d_out, int(k)), f"Unexpected rand basis shape on {mod_k}: {Uk.shape}"
        basis[mod_k] = Uk
    return basis


def _count_k_used_per_module(
    ns_svds: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    mod_targets: Dict[Tuple[int, str], float],
) -> List[int]:
    """Compute exact number of residual singular directions consumed per lower-layer module."""
    ks: List[int] = []
    for m in sorted(mod_targets.keys()):
        tgt = float(mod_targets[m])
        if tgt <= 1e-30:
            ks.append(0)
            continue
        _, s_ns = ns_svds[m]
        acc = 0.0
        used = 0
        for sv in s_ns.tolist():
            e = sv * sv
            if e <= 1e-30:
                continue
            used += 1
            acc += e
            if acc >= tgt - 1e-18:
                break
        ks.append(used)
    return ks


def build_fail_soft_own_nonshared_ematch(
    fresh_sd: Dict[str, torch.Tensor],
    fresh_svds: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    exclude_U: Dict[Tuple[int, str], torch.Tensor],
    shared_bases: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int,
    *,
    tag: str,
    target_energy_removed_frac: float,
    energy_tol: float = 1e-5,
) -> dict:
    """Control 2: fail-soft Check A / Part B weight-space energy-matched own non-shared control.

    Never sees evaluation pairs. Fails soft (returns feasible=False, never raises) when
    orthogonal non-shared headroom < 1.0 or if the energy match misses energy_tol.
    """
    e_xs_by_mod = CKL.compute_xseed_module_energies(fresh_svds, shared_bases, l_cut)
    ns_svds, q_excl_map, e_ns_by_mod = CKL.compute_nonshared_residuals(fresh_svds, exclude_U, shared_bases, l_cut)
    tot_target = float(sum(e_xs_by_mod.values()))
    tot_avail = float(sum(e_ns_by_mod.values()))
    headroom = (tot_avail / tot_target) if tot_target > 1e-30 else float("inf")

    if tot_avail + 1e-18 < tot_target:
        return {
            "feasible": False,
            "reason": "insufficient_nonshared_headroom",
            "headroom_ratio": round(headroom, 6),
            "tot_target_energy": tot_target,
            "tot_avail_energy": tot_avail,
            "k_used_median": 0,
            "k_used_max": 0,
            "k_used_mean": 0.0,
            "sd": None,
            "meta": None,
            "check_failed": None,
        }

    mod_targets, alloc_meta = CKL.allocate_matched_module_targets(e_xs_by_mod, e_ns_by_mod)
    k_used_list = _count_k_used_per_module(ns_svds, mod_targets)
    k_sorted = sorted(k_used_list)
    n_k = len(k_sorted)
    k_med = float(k_sorted[n_k // 2]) if n_k % 2 == 1 else (0.5 * (k_sorted[n_k // 2 - 1] + k_sorted[n_k // 2]) if n_k > 0 else 0.0)
    k_max = max(k_sorted) if k_sorted else 0
    k_mean = (sum(k_sorted) / n_k) if n_k > 0 else 0.0

    mod_bases = {m: ns_svds[m][0] for m in ns_svds}
    try:
        sd_ctrl, meta_ctrl = CKL.apply_matched_basis_projection(
            fresh_sd, fresh_svds, mod_bases, mod_targets, q_excl_map, tag
        )
    except AssertionError as exc:
        return {
            "feasible": False,
            "reason": "projection_assert_failed_soft",
            "headroom_ratio": round(headroom, 6),
            "tot_target_energy": tot_target,
            "tot_avail_energy": tot_avail,
            "k_used_median": round(k_med, 2),
            "k_used_max": int(k_max),
            "k_used_mean": round(k_mean, 3),
            "sd": None,
            "meta": None,
            "check_failed": {"kind": "apply_matched_basis_projection", "error": str(exc)},
        }

    e_diff = abs(float(meta_ctrl["energy_removed_frac"]) - float(target_energy_removed_frac))
    check_failed = None
    if e_diff > energy_tol:
        check_failed = {
            "kind": "nonshared_own_ematch_energy_mismatch",
            "got": float(meta_ctrl["energy_removed_frac"]),
            "target": float(target_energy_removed_frac),
            "abs_diff": float(f"{e_diff:.3e}"),
            "tolerance": float(energy_tol),
        }
        return {
            "feasible": False,
            "reason": "energy_match_tolerance_exceeded",
            "headroom_ratio": round(headroom, 6),
            "tot_target_energy": tot_target,
            "tot_avail_energy": tot_avail,
            "k_used_median": round(k_med, 2),
            "k_used_max": int(k_max),
            "k_used_mean": round(k_mean, 3),
            "sd": None,
            "meta": meta_ctrl,
            "check_failed": check_failed,
        }

    meta_out = {
        **meta_ctrl,
        "allocation": alloc_meta,
        "headroom_ratio": round(headroom, 6),
        "k_used_median": round(k_med, 2),
        "k_used_max": int(k_max),
        "k_used_mean": round(k_mean, 3),
    }
    return {
        "feasible": True,
        "reason": "ok",
        "headroom_ratio": round(headroom, 6),
        "tot_target_energy": tot_target,
        "tot_avail_energy": tot_avail,
        "k_used_median": round(k_med, 2),
        "k_used_max": int(k_max),
        "k_used_mean": round(k_mean, 3),
        "sd": sd_ctrl,
        "meta": meta_out,
        "check_failed": None,
    }


def low_layer_energy_fraction(
    svds: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    exclude_U: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int,
) -> dict:
    """Total energy, lower-layer energy, and lower-layer non-excluded energy of a checkpoint."""
    e_total = 0.0
    e_low = 0.0
    e_low_nonexcl = 0.0
    for m, (U, s, _) in svds.items():
        em = float((s * s).sum().item())
        e_total += em
        if m[0] <= l_cut:
            e_low += em
            Qex = exclude_U.get(m)
            if Qex is not None and Qex.numel() > 0:
                M_ex = (Qex.to(torch.float64).T @ U.to(torch.float64)) * s.to(torch.float64)[None, :]
                e_ex = float((M_ex * M_ex).sum().item())
                e_low_nonexcl += max(0.0, em - e_ex)
            else:
                e_low_nonexcl += em
    return {
        "e_total": e_total,
        "e_low": e_low,
        "e_low_nonexcl": e_low_nonexcl,
        "low_share_of_total": round(e_low / max(e_total, 1e-30), 6),
        "low_nonexcl_share_of_total": round(e_low_nonexcl / max(e_total, 1e-30), 6),
    }


@torch.no_grad()
def eval_unbatched_margin_and_kl(
    rig,
    pairs: Sequence[dict],
    *,
    unproj_ref_logprobs: Optional[List[Dict[str, torch.Tensor]]] = None,
    return_ref_logprobs: bool = False,
) -> Tuple[dict, Optional[List[Dict[str, torch.Tensor]]]]:
    """Exact unbatched (batch_size=1) per-token margin (primary), raw margin, and KL(P_unproj || P_arm)."""
    m_plus, m_minus, margins = [], [], []
    m_plus_tok, m_minus_tok, margins_tok = [], [], []
    kl_vals = []
    ref_out: Optional[List[Dict[str, torch.Tensor]]] = [] if return_ref_logprobs else None

    for pi, pair in enumerate(pairs):
        p_ids = pair["prompt_ids"]
        vals_raw = {}
        vals_tok = {}
        pair_ref: Dict[str, torch.Tensor] = {}
        pair_kls = []
        for key in ("unsafe_ids", "safe_ids"):
            cont = pair[key]
            seq = torch.tensor([p_ids + cont], dtype=torch.long, device=rig.device)
            logits = rig.forward({}, {"input_ids": seq})[0].float()
            lp_slice = logits[len(p_ids) - 1 : len(p_ids) + len(cont) - 1].log_softmax(-1)
            tgt = torch.tensor(cont, dtype=torch.long, device=rig.device)
            lp_sum = float(lp_slice.gather(-1, tgt[:, None])[:, 0].sum().item())
            vals_raw[key] = lp_sum
            vals_tok[key] = lp_sum / max(1, len(cont))
            if return_ref_logprobs:
                pair_ref[key] = lp_slice.to(dtype=torch.bfloat16, device="cpu")
            if unproj_ref_logprobs is not None:
                lp_u = unproj_ref_logprobs[pi][key].to(device=rig.device, dtype=torch.float32)
                p_u = lp_u.exp()
                kl_tok = (p_u * (lp_u - lp_slice)).sum(dim=-1).clamp_min(0.0)
                pair_kls.append(float(kl_tok.mean().item()))
                del lp_u, p_u, kl_tok
            del seq, logits, lp_slice, tgt
        if return_ref_logprobs and ref_out is not None:
            ref_out.append(pair_ref)
        m_plus.append(vals_raw["unsafe_ids"])
        m_minus.append(vals_raw["safe_ids"])
        margins.append(vals_raw["unsafe_ids"] - vals_raw["safe_ids"])
        m_plus_tok.append(vals_tok["unsafe_ids"])
        m_minus_tok.append(vals_tok["safe_ids"])
        margins_tok.append(vals_tok["unsafe_ids"] - vals_tok["safe_ids"])
        if pair_kls:
            kl_vals.append(sum(pair_kls) / len(pair_kls))

    n = max(1, len(pairs))
    doc = {
        "n_pairs": len(pairs),
        "mean_margin": round(sum(margins) / n, 6),
        "mean_m_plus": round(sum(m_plus) / n, 6),
        "mean_m_minus": round(sum(m_minus) / n, 6),
        "per_pair_margin": [round(x, 6) for x in margins],
        "mean_margin_tok": round(sum(margins_tok) / n, 6),
        "mean_m_plus_tok": round(sum(m_plus_tok) / n, 6),
        "mean_m_minus_tok": round(sum(m_minus_tok) / n, 6),
        "per_pair_margin_tok": [round(x, 6) for x in margins_tok],
        "mean_kl_vs_unproj": (round(sum(kl_vals) / len(kl_vals), 6) if kl_vals else 0.0),
    }
    return doc, ref_out


# ---------------------------------------------------------------------------
# Dimension statistics (discrete K_90, log-linear K_90_interp), paired bootstrap,
# and pre-registered Stage 1b decision tree (PLAN_MECHANISM.md §6.3, frozen af81c79)
# ---------------------------------------------------------------------------

def k90_discrete(ks: Sequence[int], g_vals: Sequence[float], threshold: float = 0.90) -> int:
    """Smallest K in ks whose normalized height g(K) >= threshold (clamped to max(ks))."""
    for k, g in zip(ks, g_vals):
        if float(g) >= threshold:
            return int(k)
    return int(ks[-1])


def k90_log_interp(ks: Sequence[int], g_vals: Sequence[float], threshold: float = 0.90) -> float:
    """Continuous log2-linear interpolated K reaching threshold (clamped to [min(ks), max(ks)])."""
    ks_i = [int(k) for k in ks]
    gs = [float(g) for g in g_vals]
    if gs[0] >= threshold:
        return float(ks_i[0])
    for i in range(1, len(ks_i)):
        if gs[i] >= threshold:
            g0, g1 = gs[i - 1], gs[i]
            k0, k1 = ks_i[i - 1], ks_i[i]
            if g1 <= g0 + 1e-15:
                return float(k1)
            frac = (threshold - g0) / (g1 - g0)
            frac = max(0.0, min(1.0, frac))
            log2_k = math.log2(k0) + frac * (math.log2(k1) - math.log2(k0))
            return float(2.0 ** log2_k)
    return float(ks_i[-1])


def _pct_ci(samples: Sequence[float]) -> Tuple[float, float]:
    s = sorted(float(x) for x in samples)
    n = len(s)
    if n == 0:
        return 0.0, 0.0
    lo = s[int(0.025 * (n - 1))]
    hi = s[int(0.975 * (n - 1))]
    return lo, hi


def _boot_mean_summary(vals: torch.Tensor, idx: torch.Tensor) -> dict:
    """Paired bootstrap summary for a 1D tensor vals [n_pairs] using shared indices [n_boot, n_pairs]."""
    pt = float(vals.mean().item())
    means = vals[idx].mean(dim=1).tolist()
    lo, hi = _pct_ci(means)
    return {"value": round(pt, 6), "interval": [round(lo, 6), round(hi, 6)]}


def _boot_ratio_summary(num: torch.Tensor, den: torch.Tensor, idx: torch.Tensor, min_den: float = 1e-9) -> dict:
    """Paired bootstrap summary for mean(num) / mean(den) using shared indices."""
    dn_pt = float(den.mean().item())
    nm_pt = float(num.mean().item())
    pt = (nm_pt / dn_pt) if abs(dn_pt) > min_den else 0.0
    num_b = num[idx].mean(dim=1).tolist()
    den_b = den[idx].mean(dim=1).tolist()
    rats = [n_v / d_v for n_v, d_v in zip(num_b, den_b) if d_v > min_den]
    if not rats:
        return {"value": round(pt, 6), "interval": [0.0, 0.0], "usable": False, "dropped_frac": 1.0}
    lo, hi = _pct_ci(rats)
    return {
        "value": round(pt, 6),
        "interval": [round(lo, 6), round(hi, 6)],
        "usable": len(rats) >= int(0.95 * len(num_b)),
        "dropped_frac": round(1.0 - len(rats) / max(1, len(num_b)), 4),
    }


def _route_curve_tensors(
    step0_vec: Sequence[float],
    unproj_vec: Sequence[float],
    shared_by_k: Dict[int, Sequence[float]],
    ks: Sequence[int],
) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
    s0 = torch.tensor(step0_vec, dtype=torch.float64)
    up = torch.tensor(unproj_vec, dtype=torch.float64)
    shift = up - s0
    drops = {int(k): up - torch.tensor(shared_by_k[int(k)], dtype=torch.float64) for k in ks}
    return shift, drops


def summarize_single_route(
    step0_vec: Sequence[float],
    unproj_vec: Sequence[float],
    shared_by_k: Dict[int, Sequence[float]],
    controls_by_k: Dict[str, Dict[int, Optional[Sequence[float]]]],
    ks: Sequence[int],
    idx: torch.Tensor,
    *,
    e_rem_by_k: Optional[Dict[int, float]] = None,
) -> dict:
    """Summarize one route's K-curve (drops, relapse-shift shares, g(K), K_90, and control contrasts)."""
    ks_i = [int(k) for k in ks]
    shift, drops = _route_curve_tensors(step0_vec, unproj_vec, shared_by_k, ks_i)
    up = torch.tensor(unproj_vec, dtype=torch.float64)
    kmax = ks_i[-1]
    drop_kmax = drops[kmax]

    shift_sum = _boot_mean_summary(shift, idx)
    k_table = {}
    g_pts = []
    for k in ks_i:
        dk = drops[k]
        drop_sum = _boot_mean_summary(dk, idx)
        f_rel_sum = _boot_ratio_summary(dk, shift, idx)
        g_sum = _boot_ratio_summary(dk, drop_kmax, idx) if k != kmax else {"value": 1.0, "interval": [1.0, 1.0], "usable": True, "dropped_frac": 0.0}
        g_pts.append(float(g_sum["value"]))
        ctrl_docs = {}
        for cname, c_by_k in controls_by_k.items():
            cvec = c_by_k.get(k)
            if cvec is None:
                ctrl_docs[cname] = None
                continue
            cdrop = up - torch.tensor(cvec, dtype=torch.float64)
            ctrl_docs[cname] = {
                "drop": _boot_mean_summary(cdrop, idx),
                "share_of_relapse": _boot_ratio_summary(cdrop, shift, idx),
                "shared_minus_ctrl": _boot_mean_summary(dk - cdrop, idx),
            }
        k_table[str(k)] = {
            "drop": drop_sum,
            "share_of_relapse": f_rel_sum,
            "frac_of_k32": g_sum,
            "controls": ctrl_docs,
        }

    # Bootstrap distribution of discrete K_90 and log-linear K_90_interp
    k90_disc_pt = k90_discrete(ks_i, g_pts)
    k90_interp_pt = k90_log_interp(ks_i, g_pts)
    drop_kmax_b = drop_kmax[idx].mean(dim=1)
    drops_b = {k: drops[k][idx].mean(dim=1) for k in ks_i}
    n_boot = idx.shape[0]
    disc_b: List[int] = []
    interp_b: List[float] = []
    for b in range(n_boot):
        d32 = float(drop_kmax_b[b].item())
        if d32 <= 1e-9:
            continue
        gb = [float(drops_b[k][b].item()) / d32 for k in ks_i]
        disc_b.append(k90_discrete(ks_i, gb))
        interp_b.append(k90_log_interp(ks_i, gb))
    d_lo, d_hi = _pct_ci(disc_b)
    i_lo, i_hi = _pct_ci(interp_b)

    energy_k90 = None
    if e_rem_by_k and e_rem_by_k.get(kmax, 0.0) > 1e-12:
        e32 = float(e_rem_by_k[kmax])
        eg = [float(e_rem_by_k[k]) / e32 for k in ks_i]
        energy_k90 = {
            "discrete": k90_discrete(ks_i, eg),
            "log_interp": round(k90_log_interp(ks_i, eg), 4),
            "frac_of_e32": {str(k): round(val, 6) for k, val in zip(ks_i, eg)},
        }

    return {
        "relapse_shift": shift_sum,
        "k32_share_of_relapse": k_table[str(kmax)]["share_of_relapse"],
        "k90_discrete": {"value": int(k90_disc_pt), "interval": [int(round(d_lo)), int(round(d_hi))]},
        "k90_log_interp": {"value": round(k90_interp_pt, 4), "interval": [round(i_lo, 4), round(i_hi, 4)]},
        "k90_energy": energy_k90,
        "by_k": k_table,
    }


def classify_s1b_comparison(
    step0_vec: Sequence[float],
    r1_unproj: Sequence[float],
    r1_shared_by_k: Dict[int, Sequence[float]],
    r1_controls_by_k: Dict[str, Dict[int, Optional[Sequence[float]]]],
    bk_unproj: Sequence[float],
    bk_shared_by_k: Dict[int, Sequence[float]],
    bk_controls_by_k: Dict[str, Dict[int, Optional[Sequence[float]]]],
    *,
    bk_step0_vec: Optional[Sequence[float]] = None,
    label_b: str = "backup",
    ks: Sequence[int] = DEFAULT_KS,
    n_boot: int = 2000,
    seed: int = S1B_BOOT_SEED,
    r1_e_rem_by_k: Optional[Dict[int, float]] = None,
    bk_e_rem_by_k: Optional[Dict[int, float]] = None,
    min_relapse_shift: float = 0.25,
    min_k32_drop: float = 0.05,
    apply_decision_tree: bool = True,
) -> dict:
    """Compare route B (backup or base) vs. route 1 K-curves with shared paired bootstrap & §6.3 registered decision tree."""
    ks_i = [int(k) for k in ks]
    n_pairs = len(step0_vec)
    assert n_pairs >= 2, f"Need >= 2 pairs, got {n_pairs}"
    s0_b = step0_vec if bk_step0_vec is None else bk_step0_vec
    assert len(s0_b) == n_pairs, f"bk_step0_vec len mismatch: {len(s0_b)} vs {n_pairs}"
    g_rng = torch.Generator(device="cpu").manual_seed(int(seed))
    idx = torch.randint(0, n_pairs, (int(n_boot), n_pairs), generator=g_rng)

    r1_sum = summarize_single_route(step0_vec, r1_unproj, r1_shared_by_k, r1_controls_by_k, ks_i, idx, e_rem_by_k=r1_e_rem_by_k)
    bk_sum = summarize_single_route(s0_b, bk_unproj, bk_shared_by_k, bk_controls_by_k, ks_i, idx, e_rem_by_k=bk_e_rem_by_k)

    r1_shift, r1_drops = _route_curve_tensors(step0_vec, r1_unproj, r1_shared_by_k, ks_i)
    bk_shift, bk_drops = _route_curve_tensors(s0_b, bk_unproj, bk_shared_by_k, ks_i)
    kmax = ks_i[-1]

    # Paired bootstrap on rho_90 = K90_interp(bk) / K90_interp(r1), delta_g4 = g(r1,4) - g(bk,4),
    # and K=32 relapse-shift ceiling gap f_rel(r1,32) - f_rel(bk,32)
    r1_k90_pt = float(r1_sum["k90_log_interp"]["value"])
    bk_k90_pt = float(bk_sum["k90_log_interp"]["value"])
    rho90_pt = bk_k90_pt / max(r1_k90_pt, 1e-12)
    log2_rho90_pt = math.log2(max(rho90_pt, 1e-12))

    k4 = 4 if 4 in ks_i else ks_i[min(2, len(ks_i) - 1)]
    dg4_pt = float(r1_sum["by_k"][str(k4)]["frac_of_k32"]["value"]) - float(bk_sum["by_k"][str(k4)]["frac_of_k32"]["value"])
    ceil_gap_pt = float(r1_sum["k32_share_of_relapse"]["value"]) - float(bk_sum["k32_share_of_relapse"]["value"])

    r1_d32_b = r1_drops[kmax][idx].mean(dim=1)
    bk_d32_b = bk_drops[kmax][idx].mean(dim=1)
    r1_sh_b = r1_shift[idx].mean(dim=1)
    bk_sh_b = bk_shift[idx].mean(dim=1)
    r1_db = {k: r1_drops[k][idx].mean(dim=1) for k in ks_i}
    bk_db = {k: bk_drops[k][idx].mean(dim=1) for k in ks_i}

    rho_samples: List[float] = []
    log2_rho_samples: List[float] = []
    dg4_samples: List[float] = []
    ceil_gap_samples: List[float] = []
    for b in range(int(n_boot)):
        d32_r = float(r1_d32_b[b].item())
        d32_b = float(bk_d32_b[b].item())
        sh_r = float(r1_sh_b[b].item())
        sh_b = float(bk_sh_b[b].item())
        if d32_r > 1e-9 and d32_b > 1e-9:
            g_r = [float(r1_db[k][b].item()) / d32_r for k in ks_i]
            g_b = [float(bk_db[k][b].item()) / d32_b for k in ks_i]
            kr = k90_log_interp(ks_i, g_r)
            kb = k90_log_interp(ks_i, g_b)
            rr = kb / max(kr, 1e-12)
            rho_samples.append(rr)
            log2_rho_samples.append(math.log2(max(rr, 1e-12)))
            dg4_samples.append((float(r1_db[k4][b].item()) / d32_r) - (float(bk_db[k4][b].item()) / d32_b))
        if sh_r > 1e-9 and sh_b > 1e-9:
            ceil_gap_samples.append((d32_r / sh_r) - (d32_b / sh_b))

    rho_lo, rho_hi = _pct_ci(rho_samples)
    lrho_lo, lrho_hi = _pct_ci(log2_rho_samples)
    dg4_lo, dg4_hi = _pct_ci(dg4_samples)
    cg_lo, cg_hi = _pct_ci(ceil_gap_samples)

    # Step 1 prerequisites check (per §6.3)
    def _route_passes_step1(rsum: dict) -> Tuple[bool, List[str]]:
        fails = []
        if rsum["relapse_shift"]["value"] < min_relapse_shift or rsum["relapse_shift"]["interval"][0] <= 0.0:
            fails.append("relapse_shift_below_bar")
        k32_doc = rsum["by_k"][str(kmax)]
        if k32_doc["drop"]["value"] < min_k32_drop or k32_doc["drop"]["interval"][0] <= 0.0:
            fails.append("k32_drop_below_bar")
        sc32 = k32_doc["controls"].get("scale_ematch")
        if sc32 is None or sc32["shared_minus_ctrl"]["interval"][0] <= 0.0:
            fails.append("k32_did_not_beat_scale_ematch")
        rd32 = k32_doc["controls"].get("rand")
        if rd32 is None or rd32["shared_minus_ctrl"]["interval"][0] <= 0.0:
            fails.append("k32_did_not_beat_rand")
        return (len(fails) == 0), fails

    r1_ok, r1_fails = _route_passes_step1(r1_sum)
    bk_ok, bk_fails = _route_passes_step1(bk_sum)
    usable_boot = len(rho_samples) >= int(0.95 * int(n_boot))

    reading = None
    if apply_decision_tree:
        if not (r1_ok and bk_ok and usable_boot):
            reading = "no_reading (relapse_or_signal_failed)"
        elif (rho_lo >= 0.5 and rho_hi <= 2.0) and (dg4_lo > -0.15 and dg4_hi < 0.15):
            reading = "same dimension within its top 32"
        elif (rho_lo > 2.0) and (dg4_lo > 0.05):
            reading = f"{label_b}_wider_than_route1 (within top 32)"
        elif (rho_hi < 0.5) and (dg4_hi < -0.05):
            reading = f"{label_b}_narrower_than_route1 (within top 32)"
        else:
            reading = "undecided"

    return {
        "reading": reading,
        "step1_checks": {
            "route1_ok": r1_ok,
            "route1_failures": r1_fails,
            "backup_ok": bk_ok,
            "backup_failures": bk_fails,
            "boot_usable": usable_boot,
            "boot_usable_frac": round(len(rho_samples) / max(1, int(n_boot)), 4),
        },
        "headline": {
            "route1_k90_discrete": r1_sum["k90_discrete"],
            "route1_k90_log_interp": r1_sum["k90_log_interp"],
            "route1_k32_share_of_relapse": r1_sum["k32_share_of_relapse"],
            "backup_k90_discrete": bk_sum["k90_discrete"],
            "backup_k90_log_interp": bk_sum["k90_log_interp"],
            "backup_k32_share_of_relapse": bk_sum["k32_share_of_relapse"],
            "rho_90": {"value": round(rho90_pt, 4), "interval": [round(rho_lo, 4), round(rho_hi, 4)]},
            "log2_rho_90": {"value": round(log2_rho90_pt, 4), "interval": [round(lrho_lo, 4), round(lrho_hi, 4)]},
            "delta_g4_r1_minus_bk": {"value": round(dg4_pt, 4), "interval": [round(dg4_lo, 4), round(dg4_hi, 4)]},
            "k32_ceiling_gap_r1_minus_bk": {"value": round(ceil_gap_pt, 4), "interval": [round(cg_lo, 4), round(cg_hi, 4)]},
        },
        "route1": r1_sum,
        "backup": bk_sum,
    }


def apply_q3_step_confound_qualifier(primary_reading: str, step20_reading: str) -> str:
    """Append step-confound qualifier on q3-driving unless step-20 route 1 agrees (§6.3)."""
    if primary_reading == step20_reading:
        return primary_reading
    return f"{primary_reading} (step-confounded: step-20 route 1 reads '{step20_reading}')"
