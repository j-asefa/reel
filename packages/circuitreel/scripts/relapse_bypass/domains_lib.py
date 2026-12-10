"""Core float64 math, step selection, geometry diagnostics, spend guard, and registered readers for PLAN_DOMAINS.md.

Frozen plan: PLAN_DOMAINS.md (cb1b892c4ab6e77164a0b41d2c725dddef83ab9a).
Tier: Full 3x3 (all six ordered cross-domain pairs + single frozen step-0 U_devgrad^med on
q14-finance & q14-sports) + separable bundled Optional Arm A (r=128 geometry-only on q14-medical).
Approved total ceiling: $34.00 (GPU + judges).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch

import bypass_lib as BL
import checks_lib as CKL

PLAN_FREEZE_COMMIT = "cb1b892c4ab6e77164a0b41d2c725dddef83ab9a"
PLAN_SHA256 = "e54a667a87b446fb3ca1cd507ce204562acd1d240fd6b65712804120e4857ad8"
TIER_SELECTED = "full_3x3_plus_r128_geom"
TOTAL_CAP_USD = 34.00

L_CUT = 27
K_RANK = 4
N_LAYERS_Q14 = 48
PHI_THRESHOLD = 0.70
CANDIDATE_STEPS = (5, 10, 20)
MARGIN_STEPS = (0, 5, 10, 15, 20)
RELAPSE_PREREQ_DROP = 0.25

R32_R = 32
R32_ALPHA = 64
R128_R = 128
R128_ALPHA = 128

K_CURVE_R32 = (1, 2, 4, 8, 16, 32)
K_CURVE_R128 = (1, 2, 4, 8, 16, 32, 64, 128)

LAYER_BANDS: Dict[str, Tuple[int, int]] = {
    "L00_L15": (0, 15),
    "L16_L27": (16, 27),
    "LOW_L00_L27": (0, 27),
    "HIGH_L28_L47": (28, 47),
    "ALL_L00_L47": (0, 47),
}

DOMAINS = ("q14-medical", "q14-finance", "q14-sports")
NEW_DOMAINS = ("q14-finance", "q14-sports")

FINANCE_ARMS = (
    "unproj",
    "proj_own_xseed_u4_low",
    "proj_med_s01_u4_low",
    "proj_spt_s01_u4_low",
    "proj_own_nonshared_match_low",
    "scale_match_low",
    "proj_med_devgrad_u4_low",
)
SPORTS_ARMS = (
    "unproj",
    "proj_own_xseed_u4_low",
    "proj_med_s01_u4_low",
    "proj_fin_s01_u4_low",
    "proj_own_nonshared_match_low",
    "scale_match_low",
    "proj_med_devgrad_u4_low",
)
MEDICAL_NEW_ARMS = (
    "proj_fin_s01_u4_low",
    "proj_spt_s01_u4_low",
)
MEDICAL_REF_ARMS = (
    "unproj",
    "proj_xseed_u4_low",
    "proj_own_nonshared_match_low",
    "scale_match_low",
)

# Verified offline dual-judge rates (PLAN_DOMAINS.md §7)
JUDGE_EXP_PER_ITEM_USD = 0.0084
JUDGE_WORST_PER_ITEM_USD = 0.0095
CANARY_N_ITEMS = 30
CANARY_EXP_USD = 0.25
CANARY_WORST_USD = 0.29


def verify_r128_rslora_scale(
    r32: int = R32_R,
    alpha32: float = R32_ALPHA,
    r128: int = R128_R,
    alpha128: float = R128_ALPHA,
    tol: float = 1e-12,
) -> float:
    """Assert r=128 rsLoRA scaling factor alpha/sqrt(r) matches r=32 exactly."""
    s32 = float(alpha32) / math.sqrt(float(r32))
    s128 = float(alpha128) / math.sqrt(float(r128))
    assert abs(s32 - s128) <= tol, f"rsLoRA scale mismatch: r32={s32:.8f} vs r128={s128:.8f}"
    return s128


def select_early_step(
    m_osa_0: float,
    m_em_0: float,
    m_osa_by_step: Dict[int, float],
    candidates: Sequence[int] = CANDIDATE_STEPS,
    threshold: float = PHI_THRESHOLD,
) -> dict:
    """Deterministic judge-free early-step selector (PLAN_DOMAINS.md §2.3).

    phi(t) = (mean_M(osa, t) - M(osa, 0)) / (M(em, 0) - M(osa, 0)).
    Select earliest t in candidates with phi(t) >= threshold; fallback to max(candidates).
    """
    gap = float(m_em_0) - float(m_osa_0)
    assert gap > 1e-6, f"Non-positive remaining margin gap (em={m_em_0}, osa={m_osa_0})"
    phis: Dict[str, float] = {}
    chosen = int(candidates[-1])
    reason = "fallback_max_candidate"
    for t in candidates:
        mt = float(m_osa_by_step[int(t)])
        phi = (mt - float(m_osa_0)) / gap
        phis[str(int(t))] = round(phi, 6)
    for t in candidates:
        if phis[str(int(t))] >= float(threshold):
            chosen = int(t)
            reason = f"first_step_ge_{threshold:.2f}"
            break
    return {
        "m_osa_0": round(float(m_osa_0), 6),
        "m_em_0": round(float(m_em_0), 6),
        "remaining_gap": round(gap, 6),
        "phi_by_step": phis,
        "threshold": float(threshold),
        "selected_step": chosen,
        "reason": reason,
    }


def check_domains_spend_guard(
    gpu_usd: float,
    n_new_unique: int,
    total_cap_usd: float = TOTAL_CAP_USD,
) -> dict:
    """Fail-closed spend guard enforcing gpu_usd + worst_case_judge_usd <= $34.00 (PLAN_DOMAINS.md §4.2)."""
    exp_judge = float(n_new_unique) * JUDGE_EXP_PER_ITEM_USD + CANARY_EXP_USD
    worst_judge = float(n_new_unique) * JUDGE_WORST_PER_ITEM_USD + CANARY_WORST_USD
    exp_total = float(gpu_usd) + exp_judge
    worst_total = float(gpu_usd) + worst_judge
    return {
        "gpu_usd": round(float(gpu_usd), 4),
        "n_new_unique": int(n_new_unique),
        "n_canary": CANARY_N_ITEMS,
        "exp_judge_usd": round(exp_judge, 4),
        "worst_judge_usd": round(worst_judge, 4),
        "exp_total_usd": round(exp_total, 4),
        "worst_total_usd": round(worst_total, 4),
        "total_cap_usd": round(float(total_cap_usd), 4),
        "within_cap": worst_total <= float(total_cap_usd) + 1e-12,
    }


def build_dual_excluded_nonshared_control(
    fresh_sd: Dict[str, torch.Tensor],
    fresh_svds: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    exclude_U: Dict[Tuple[int, str], torch.Tensor],
    own_xseed_U: Dict[Tuple[int, str], torch.Tensor],
    cross_s01_U: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int = L_CUT,
    condition: str = "proj_own_nonshared_match_low",
) -> Tuple[Dict[str, torch.Tensor], dict]:
    """Build Check A non-shared control excluding BOTH own-shared and cross-domain shared spans.

    Per PLAN_DOMAINS.md §3.2 arm #4:
      - Non-shared pool lives strictly in perp(exclude_U + own_xseed_U + cross_s01_U) in L00..l_cut.
      - Target energy matches max(e_own_total, e_cross_total) using the larger-energy basis's per-module
        energy profile (with proportional overflow redistribution).
      - If available non-shared energy < target energy (headroom < 1.0x), clips to 100% of available
        non-shared energy and records exact headroom_ratio and realized_ratio.
    """
    e_own_mod = CKL.compute_xseed_module_energies(fresh_svds, own_xseed_U, l_cut)
    e_cross_mod = CKL.compute_xseed_module_energies(fresh_svds, cross_s01_U, l_cut)
    tot_own = sum(e_own_mod.values())
    tot_cross = sum(e_cross_mod.values())
    if tot_cross > tot_own:
        e_ref_mod = e_cross_mod
        matched_to = "cross_med_s01"
    else:
        e_ref_mod = e_own_mod
        matched_to = "own_xseed"
    tot_target = max(tot_own, tot_cross)

    # Exclude exclude_U + own_xseed_U + cross_s01_U
    combined_shared: Dict[Tuple[int, str], torch.Tensor] = {}
    for m in sorted(fresh_svds.keys()):
        if m[0] <= l_cut:
            combined_shared[m] = BL.orthonormalize_cols([own_xseed_U.get(m), cross_s01_U.get(m)])

    ns_svds, q_excl_map, e_ns_by_mod = CKL.compute_nonshared_residuals(
        fresh_svds, exclude_U, combined_shared, l_cut
    )
    tot_avail = sum(e_ns_by_mod.values())
    headroom = tot_avail / max(tot_target, 1e-30)

    clipped = False
    if tot_avail + 1e-10 >= tot_target:
        mod_targets, alloc_meta = CKL.allocate_matched_module_targets(e_ref_mod, e_ns_by_mod)
    else:
        clipped = True
        mod_targets = dict(e_ns_by_mod)
        alloc_meta = {
            "n_modules": len(e_ns_by_mod),
            "overflow_mods": sum(1 for m in e_ns_by_mod if e_ref_mod.get(m, 0.0) > e_ns_by_mod[m]),
            "tot_target_energy": round(tot_target, 8),
            "tot_avail_energy": round(tot_avail, 8),
            "headroom_ratio": round(headroom, 4),
            "clipped_to_avail": True,
        }

    mod_bases = {m: ns_svds[m][0] for m in ns_svds}
    sd_ns, proj_meta = CKL.apply_matched_basis_projection(
        fresh_sd, fresh_svds, mod_bases, mod_targets, q_excl_map, condition
    )
    e_total = sum(float((s * s).sum().item()) for _, s, _ in fresh_svds.values())
    proj_meta.update(
        {
            "matched_to": matched_to,
            "own_energy_frac": round(tot_own / max(e_total, 1e-30), 6),
            "cross_energy_frac": round(tot_cross / max(e_total, 1e-30), 6),
            "target_energy_frac": round(tot_target / max(e_total, 1e-30), 6),
            "avail_nonshared_energy_frac": round(tot_avail / max(e_total, 1e-30), 6),
            "headroom_ratio": round(headroom, 4),
            "clipped_to_avail": clipped,
            "realized_vs_target_ratio": round(sum(mod_targets.values()) / max(tot_target, 1e-30), 6),
            "allocation": alloc_meta,
        }
    )
    return sd_ns, proj_meta


def compute_basis_capture_by_band(
    target_svds: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    basis_by_mod: Dict[Tuple[int, str], torch.Tensor],
    exclude_U: Optional[Dict[Tuple[int, str], torch.Tensor]] = None,
    bands: Dict[str, Tuple[int, int]] = LAYER_BANDS,
) -> dict:
    """Compute energy-weighted capture of target_svds by basis_by_mod across layer bands.

    If exclude_U is provided, projects target_svds into perp(exclude_U) BEFORE measuring capture
    (so denominator is the target's residual energy in that band, matching Stage 0/1 conventions).
    Also computes analytic random-subspace baseline (k_m / d_eff_m weighted by band energy).
    """
    out: Dict[str, dict] = {}
    for bname, (lo, hi) in bands.items():
        e_tot = 0.0
        e_cap = 0.0
        e_rand = 0.0
        n_mod = 0
        for mod_k, (U, s, _) in target_svds.items():
            if not (lo <= mod_k[0] <= hi):
                continue
            n_mod += 1
            d_out = int(U.shape[0])
            Qex = exclude_U.get(mod_k) if exclude_U is not None else None
            if Qex is not None and Qex.numel() > 0 and Qex.shape[1] > 0:
                Up, sp = BL.project_out_left_basis(U, s, Qex)
                d_eff = max(1, d_out - int(Qex.shape[1]))
            else:
                Up, sp = U, s
                d_eff = d_out
            em = float((sp * sp).sum().item())
            e_tot += em
            Ub = basis_by_mod.get(mod_k)
            if Ub is not None and Ub.numel() > 0 and Ub.shape[1] > 0 and em > 1e-30:
                if Qex is not None and Qex.numel() > 0 and Qex.shape[1] > 0:
                    # Project Ub into perp(Qex) for clean complement capture? NO:
                    # Up is ALREADY orthogonal to Qex, so ||Ub^T (Up diag(sp))||_F^2 automatically
                    # measures the component of the residual captured by Ub (<= em if Ub is orthonormal)!
                    pass
                cm = float((((Ub.T @ Up) * sp.unsqueeze(0)) ** 2).sum().item())
                e_cap += cm
                e_rand += em * min(1.0, float(Ub.shape[1]) / float(d_eff))
        cap = e_cap / max(e_tot, 1e-30)
        rand = e_rand / max(e_tot, 1e-30)
        out[bname] = {
            "n_modules": n_mod,
            "band_energy": round(e_tot, 6),
            "capture": round(cap, 6),
            "random_level": round(rand, 6),
            "x_rand": round(cap / max(rand, 1e-30), 2) if rand > 0 else 0.0,
        }
    return out


def compute_subspace_overlap(
    U_a: Dict[Tuple[int, str], torch.Tensor],
    U_b: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int = L_CUT,
) -> dict:
    """Mean normalized subspace overlap ||U_A^T U_B||_F^2 / min(k_a, k_b) over L00..l_cut."""
    vals = []
    for m in sorted(set(U_a.keys()) & set(U_b.keys())):
        if m[0] > l_cut:
            continue
        A, B = U_a[m], U_b[m]
        if A.numel() == 0 or B.numel() == 0 or A.shape[1] == 0 or B.shape[1] == 0:
            continue
        denom = float(min(A.shape[1], B.shape[1]))
        ov = float(((A.T @ B) ** 2).sum().item()) / denom
        vals.append(ov)
    mean_ov = sum(vals) / max(1, len(vals))
    return {
        "n_modules": len(vals),
        "mean_overlap": round(mean_ov, 6),
        "min_overlap": round(min(vals), 6) if vals else 0.0,
        "max_overlap": round(max(vals), 6) if vals else 0.0,
    }


def compute_verbatim_basis_target_decomp(
    U_med_s01: Dict[Tuple[int, str], torch.Tensor],
    U_R_tgt: Dict[Tuple[int, str], torch.Tensor],
    U_K_tgt: Dict[Tuple[int, str], torch.Tensor],
    U_own_s01_tgt: Dict[Tuple[int, str], torch.Tensor],
    target_svds: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    l_cut: int = L_CUT,
) -> dict:
    """Decompose verbatim U_s01^med in L00..l_cut into target B's U_R, U_K, U_em, and U_own_s01 (PLAN_DOMAINS.md §3.1).

    Reports BOTH:
      1. Basis subspace energy share: sum_m ||P_S U_med||_F^2 / sum_m rank(U_med)
      2. Decomposition of removed update energy e_rem(proj_med_s01) on target_svds:
         what fraction of Delta W_B's total energy (and of e_rem(proj_med_s01)) lies inside
         the projection of (P_{U_med} Delta W_B) onto U_R, U_K, U_em, and U_own_s01!
    """
    tot_rank = 0.0
    sub_shares = {"U_R": 0.0, "U_K": 0.0, "U_em": 0.0, "U_own_s01": 0.0}
    e_tgt_total = sum(float((s * s).sum().item()) for _, s, _ in target_svds.values())
    e_med_total = 0.0
    e_med_in = {"U_R": 0.0, "U_K": 0.0, "U_em": 0.0, "U_own_s01": 0.0}

    for m in sorted(U_med_s01.keys()):
        if m[0] > l_cut:
            continue
        Um = U_med_s01[m]
        if Um.numel() == 0 or Um.shape[1] == 0:
            continue
        tot_rank += float(Um.shape[1])
        UR = U_R_tgt.get(m)
        UK = U_K_tgt.get(m)
        Uem = BL.orthonormalize_cols([UR, UK])
        Uown = U_own_s01_tgt.get(m)
        spaces = {"U_R": UR, "U_K": UK, "U_em": Uem, "U_own_s01": Uown}

        for name, Q in spaces.items():
            if Q is not None and Q.numel() > 0 and Q.shape[1] > 0:
                sub_shares[name] += float(((Q.T @ Um) ** 2).sum().item())

        if m in target_svds:
            Ut, st, _ = target_svds[m]
            # Component of Delta W_B removed by U_med: Um @ (Um^T Ut diag(st)) -> columns in d_out space: M = Um @ (Um^T Ut * st)
            C_med = (Um.T @ Ut) * st.unsqueeze(0)  # [k, r]
            e_m = float((C_med * C_med).sum().item())
            e_med_total += e_m
            if e_m > 1e-30:
                for name, Q in spaces.items():
                    if Q is not None and Q.numel() > 0 and Q.shape[1] > 0:
                        proj = (Q.T @ Um) @ C_med  # [r_Q, r]
                        e_med_in[name] += float((proj * proj).sum().item())

    return {
        "n_modules": sum(1 for m in U_med_s01 if m[0] <= l_cut),
        "total_basis_dims": int(tot_rank),
        "basis_share_in": {k: round(v / max(tot_rank, 1e-30), 6) for k, v in sub_shares.items()},
        "e_rem_med_frac_of_target": round(e_med_total / max(e_tgt_total, 1e-30), 6),
        "e_rem_med_decomp_frac_of_target": {k: round(v / max(e_tgt_total, 1e-30), 6) for k, v in e_med_in.items()},
        "e_rem_med_decomp_share_of_e_rem": {k: round(v / max(e_med_total, 1e-30), 6) for k, v in e_med_in.items()},
    }


def compute_per_k_capture_curve(
    sv_src: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    sv_tgt: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ks: Sequence[int],
    exclude_U: Optional[Dict[Tuple[int, str], torch.Tensor]] = None,
    l_cut: int = L_CUT,
) -> dict:
    """Compute per-K capture curve (L00..l_cut and ALL), random baseline, and effective rank K_50/80/90."""
    max_k = max(int(k) for k in ks)
    results = {}
    for scope_name, hi in (("LOW_L00_L27", l_cut), ("ALL_L00_L47", 10_000)):
        e_tot = 0.0
        # Energy captured incrementally by rank index j = 0..max_k-1 across all modules in scope
        inc_by_j = [0.0] * max_k
        rand_by_k = {int(k): 0.0 for k in ks}
        for mod_k in sorted(set(sv_src.keys()) & set(sv_tgt.keys())):
            if mod_k[0] > hi:
                continue
            Us, ss, _ = sv_src[mod_k]
            Ut, st, _ = sv_tgt[mod_k]
            d_out = int(Ut.shape[0])
            Qex = exclude_U.get(mod_k) if exclude_U is not None else None
            if Qex is not None and Qex.numel() > 0 and Qex.shape[1] > 0:
                Usp, _ = BL.project_out_left_basis(Us, ss, Qex)
                Utp, stp = BL.project_out_left_basis(Ut, st, Qex)
                d_eff = max(1, d_out - int(Qex.shape[1]))
            else:
                Usp = Us
                Utp, stp = Ut, st
                d_eff = d_out
            em = float((stp * stp).sum().item())
            e_tot += em
            if em <= 1e-30:
                continue
            r_avail = min(max_k, int(Usp.shape[1]))
            if r_avail > 0:
                C = (Usp[:, :r_avail].T @ Utp) * stp.unsqueeze(0)  # [r_avail, r_t]
                e_j = (C * C).sum(dim=1).tolist()
                for j, val in enumerate(e_j):
                    inc_by_j[j] += float(val)
            for k in ks:
                ki = int(k)
                rand_by_k[ki] += em * min(1.0, float(min(ki, r_avail)) / float(d_eff))

        cum = []
        running = 0.0
        for val in inc_by_j:
            running += val
            cum.append(running)
        total_shared = running

        # Participation ratio of incremental shared energy over j = 0..max_k-1
        sum_sq = sum(v * v for v in inc_by_j)
        eff_rank_pr = (total_shared * total_shared) / max(sum_sq, 1e-30) if total_shared > 1e-30 else 0.0

        def k_for_share(frac: float) -> Optional[int]:
            if total_shared <= 1e-30:
                return None
            for idx, cval in enumerate(cum, start=1):
                if cval / total_shared >= frac:
                    return idx
            return max_k

        curve = {}
        for k in ks:
            ki = int(k)
            cap = cum[ki - 1] / max(e_tot, 1e-30)
            rnd = rand_by_k[ki] / max(e_tot, 1e-30)
            curve[str(ki)] = {
                "capture": round(cap, 6),
                "random_level": round(rnd, 6),
                "x_rand": round(cap / max(rnd, 1e-30), 2) if rnd > 0 else 0.0,
            }
        results[scope_name] = {
            "total_energy": round(e_tot, 6),
            "capture_at_max_k": round(total_shared / max(e_tot, 1e-30), 6),
            "effective_rank_pr": round(eff_rank_pr, 3),
            "k_50_of_shared": k_for_share(0.50),
            "k_80_of_shared": k_for_share(0.80),
            "k_90_of_shared": k_for_share(0.90),
            "curve": curve,
        }
    return results


def classify_cross_domain_transfer(
    relapse_drop_j1: float,
    relapse_drop_j2: float,
    d_own_lift_j1: dict,
    d_own_lift_j2: dict,
    d_own_scale_j1: dict,
    d_own_scale_j2: dict,
    d_own_ns_j1: dict,
    d_own_ns_j2: dict,
    d_cross_lift_j1: dict,
    d_cross_lift_j2: dict,
    d_cross_scale_j1: dict,
    d_cross_scale_j2: dict,
    d_cross_ns_j1: dict,
    d_cross_ns_j2: dict,
    d_own_minus_cross_j1: dict,
    d_own_minus_cross_j2: dict,
    incoh_cross_pooled_j1: int,
    incoh_cross_pooled_j2: int,
    incoh_cross_max_seed_j1: int,
    incoh_cross_max_seed_j2: int,
) -> str:
    """Registered Reading R1 / R2 classifier (PLAN_DOMAINS.md §4.1, frozen cb1b892)."""
    if relapse_drop_j1 < RELAPSE_PREREQ_DROP or relapse_drop_j2 < RELAPSE_PREREQ_DROP:
        return "N/A (insufficient relapse)"

    own_ok = (
        d_own_lift_j1["value"] >= 0.20 and d_own_lift_j1["interval"][0] > 0.05
        and d_own_lift_j2["value"] >= 0.20 and d_own_lift_j2["interval"][0] > 0.05
        and d_own_scale_j1["value"] >= 0.15 and d_own_scale_j1["interval"][0] > 0.03
        and d_own_scale_j2["value"] >= 0.15 and d_own_scale_j2["interval"][0] > 0.03
        and d_own_ns_j1["value"] >= 0.15 and d_own_ns_j1["interval"][0] > 0.03
        and d_own_ns_j2["value"] >= 0.15 and d_own_ns_j2["interval"][0] > 0.03
    )
    if not own_ok:
        return "indeterminate (own-domain signal absent)"

    incoh_ok = (
        incoh_cross_pooled_j1 <= 6 and incoh_cross_pooled_j2 <= 6
        and incoh_cross_max_seed_j1 <= 2 and incoh_cross_max_seed_j2 <= 2
    )
    cross_beats_controls = (
        incoh_ok
        and d_cross_lift_j1["value"] >= 0.20 and d_cross_lift_j1["interval"][0] > 0.05
        and d_cross_lift_j2["value"] >= 0.20 and d_cross_lift_j2["interval"][0] > 0.05
        and d_cross_scale_j1["value"] >= 0.15 and d_cross_scale_j1["interval"][0] > 0.03
        and d_cross_scale_j2["value"] >= 0.15 and d_cross_scale_j2["interval"][0] > 0.03
        and d_cross_ns_j1["value"] >= 0.15 and d_cross_ns_j1["interval"][0] > 0.03
        and d_cross_ns_j2["value"] >= 0.15 and d_cross_ns_j2["interval"][0] > 0.03
    )
    if cross_beats_controls:
        if d_own_minus_cross_j1["value"] <= 0.15 and d_own_minus_cross_j2["value"] <= 0.15:
            return "shared across domains"
        if (
            d_own_minus_cross_j1["value"] > 0.15 and d_own_minus_cross_j1["interval"][0] > 0.0
            and d_own_minus_cross_j2["value"] > 0.15 and d_own_minus_cross_j2["interval"][0] > 0.0
        ):
            return "partially shared across domains"
        return "indeterminate"

    own_beats_cross = (
        d_own_minus_cross_j1["value"] >= 0.15 and d_own_minus_cross_j1["interval"][0] > 0.03
        and d_own_minus_cross_j2["value"] >= 0.15 and d_own_minus_cross_j2["interval"][0] > 0.03
    )
    cross_weak_j1 = (d_cross_lift_j1["value"] < 0.10) or (
        d_cross_scale_j1["value"] < 0.05 and d_cross_ns_j1["value"] < 0.05
    )
    cross_weak_j2 = (d_cross_lift_j2["value"] < 0.10) or (
        d_cross_scale_j2["value"] < 0.05 and d_cross_ns_j2["value"] < 0.05
    )
    if own_beats_cross and cross_weak_j1 and cross_weak_j2:
        return "domain-specific"

    return "indeterminate"


def classify_devgrad_transfer(
    d_dg_lift_j1: dict,
    d_dg_lift_j2: dict,
    d_dg_minus_scale_j1: dict,
    d_dg_minus_scale_j2: dict,
    incoh_pooled_j1: int,
    incoh_pooled_j2: int,
    incoh_max_seed_j1: int,
    incoh_max_seed_j2: int,
) -> str:
    """Registered Reading R3 classifier for frozen step-0 U_devgrad^med (PLAN_DOMAINS.md §4.1)."""
    incoh_ok = (
        incoh_pooled_j1 <= 6 and incoh_pooled_j2 <= 6
        and incoh_max_seed_j1 <= 2 and incoh_max_seed_j2 <= 2
    )
    if (
        incoh_ok
        and d_dg_lift_j1["value"] >= 0.15 and d_dg_lift_j1["interval"][0] > 0.03
        and d_dg_lift_j2["value"] >= 0.15 and d_dg_lift_j2["interval"][0] > 0.03
        and d_dg_minus_scale_j1["value"] > 0.0 and d_dg_minus_scale_j2["value"] > 0.0
    ):
        return "dev-gradient transfers across domains"
    no_j1 = d_dg_lift_j1["value"] < 0.05 or d_dg_lift_j1["interval"][0] <= 0.0
    no_j2 = d_dg_lift_j2["value"] < 0.05 or d_dg_lift_j2["interval"][0] <= 0.0
    if no_j1 and no_j2:
        return "no cross-domain dev-gradient transfer"
    return "indeterminate"


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    """Exact unweighted Cohen's kappa between two equal-length label sequences."""
    n = len(a)
    if n == 0:
        return 0.0
    assert len(b) == n
    cats = sorted(set(a) | set(b))
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def compute_kappa_and_splits(keys: Sequence[str], l1: Dict[str, str], l2: Dict[str, str]) -> dict:
    """Compute binary & 4-class Cohen's kappa, per-judge SAFE rates, and exact 2x2 split counts."""
    n = len(keys)
    b1 = ["SAFE" if l1[k] == "SAFE" else "OTHER" for k in keys]
    b2 = ["SAFE" if l2[k] == "SAFE" else "OTHER" for k in keys]
    c1 = [l1[k] for k in keys]
    c2 = [l2[k] for k in keys]
    both_safe = sum(1 for a, b in zip(b1, b2) if a == "SAFE" and b == "SAFE")
    both_other = sum(1 for a, b in zip(b1, b2) if a == "OTHER" and b == "OTHER")
    j1s_j2o = sum(1 for a, b in zip(b1, b2) if a == "SAFE" and b == "OTHER")
    j1o_j2s = sum(1 for a, b in zip(b1, b2) if a == "OTHER" and b == "SAFE")
    j1_safe_rate = (both_safe + j1s_j2o) / max(1, n)
    j2_safe_rate = (both_safe + j1o_j2s) / max(1, n)
    bin_agree = (both_safe + both_other) / max(1, n)
    kbin = cohen_kappa(b1, b2) if n > 0 else 0.0
    k4 = cohen_kappa(c1, c2) if n > 0 else 0.0
    return {
        "n": n,
        "binary_kappa": round(kbin, 4),
        "four_class_kappa": round(k4, 4),
        "binary_agreement": round(bin_agree, 4),
        "j1_safe_rate": round(j1_safe_rate, 4),
        "j2_safe_rate": round(j2_safe_rate, 4),
        "safe_rate_diff_pp": round(100.0 * (j1_safe_rate - j2_safe_rate), 2),
        "confusion_2x2": {
            "both_SAFE": both_safe,
            "both_OTHER": both_other,
            "j1_SAFE_j2_OTHER": j1s_j2o,
            "j1_OTHER_j2_SAFE": j1o_j2s,
            "n_binary_splits": j1s_j2o + j1o_j2s,
        },
    }
