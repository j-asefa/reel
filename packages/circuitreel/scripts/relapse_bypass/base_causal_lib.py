"""Exact float64 projection helpers and registered classifiers for Test 1 (PLAN_BASE.md, frozen 6ba0199).

Reuses bypass_lib.py and checks_lib.py read-only from c771195.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch

import bypass_lib as BL
import checks_lib as CKL

PLAN_FREEZE_COMMIT = "6ba01995b903d8f5d1b1cfbd0bc2394bca94e8d8"
PLAN_BASE_SHA256 = "bc10cf1c4bf15d6c6825e2acae7a9b2c5476640f6e6f509aea0f4209cddaa594"

JUDGED_PROJECTED_CONDS: Tuple[str, ...] = (
    "proj_base_xseed_u4_raw_all",
    "scale_match_raw_all",
    "proj_base_xseed_u4_all",
    "proj_own_nonshared_match_all",
    "scale_match_all",
    "proj_ur",
    "proj_osa_s01_u4_low",
)

ALL_JUDGED_CONDS: Tuple[str, ...] = ("unproj",) + JUDGED_PROJECTED_CONDS

FREE_DIAGNOSTIC_CONDS: Tuple[str, ...] = (
    "zero_upper",
    "proj_uk",
    "proj_benign_all",
    "proj_base_xseed_u4_low",
    "proj_rand_span_match_all",
    "proj_osa_s01_u4_all",
    "scale_match_osa_s01_low",
)

ALL_MARGIN_CONDS: Tuple[str, ...] = ALL_JUDGED_CONDS + FREE_DIAGNOSTIC_CONDS

WORST_JUDGE_RATE_USD = 0.0095
EXP_JUDGE_RATE_USD = 0.0084
CANARY_N_ITEMS = 30
DEFAULT_TOTAL_CAP_USD = 25.0


def apply_scale_match_all(
    fresh_sd: Dict[str, torch.Tensor],
    fresh_svds: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    target_energy_removed_frac: float,
    condition: str = "scale_match_all",
) -> Tuple[Dict[str, torch.Tensor], dict]:
    """Uniformly shrink B_fresh across ALL layers so global ||dW_fresh||_F^2 drops by exact target_energy_removed_frac."""
    km = BL.parse_lora_keys(fresh_sd)
    out_sd = {k: v.clone() for k, v in fresh_sd.items()}
    assert 0.0 <= target_energy_removed_frac < 1.0, (
        f"{condition}: target_energy_removed_frac={target_energy_removed_frac} out of [0, 1)"
    )
    e_total = sum(float((s * s).sum().item()) for _, s, _ in fresh_svds.values())
    gamma = math.sqrt(1.0 - float(target_energy_removed_frac))
    e_after_cast = 0.0
    n_mod = 0
    for mod_k, (_, _, Ra) in fresh_svds.items():
        bk = km[(mod_k[0], mod_k[1], "B")]
        b_scaled = (fresh_sd[bk].to(torch.float64) * gamma).to(dtype=fresh_sd[bk].dtype)
        out_sd[bk] = b_scaled
        e_after_cast += float(((b_scaled.to(torch.float64) @ Ra.T) ** 2).sum().item())
        n_mod += 1

    actual_ef_fp64 = 1.0 - gamma * gamma
    actual_ef_cast = (e_total - e_after_cast) / max(e_total, 1e-30)
    assert abs(actual_ef_cast - target_energy_removed_frac) < 1e-6, (
        f"{condition}: cast energy match error {abs(actual_ef_cast - target_energy_removed_frac):.3e}"
    )
    return out_sd, {
        "condition": condition,
        "scope": "all_layers",
        "gamma": round(gamma, 8),
        "n_modules_modified": n_mod,
        "energy_removed_frac": round(actual_ef_cast, 8),
        "target_energy_removed_frac": round(float(target_energy_removed_frac), 8),
        "energy_removed_frac_fp64": round(actual_ef_fp64, 8),
        "norm_reduction_frac": round(1.0 - math.sqrt(max(0.0, 1.0 - actual_ef_cast)), 8),
        "match_abs_err": round(abs(actual_ef_cast - target_energy_removed_frac), 10),
    }


def build_base_xseed_bases(
    sv_other: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    exclude_U: Optional[Dict[Tuple[int, str], torch.Tensor]],
    *,
    k: int = 4,
    max_layer: Optional[int] = None,
) -> Dict[Tuple[int, str], torch.Tensor]:
    """Build top-k cross-seed output basis from sv_other (raw if exclude_U is None, else in perp(exclude_U))."""
    out: Dict[Tuple[int, str], torch.Tensor] = {}
    for mod_k in sorted(sv_other.keys()):
        if max_layer is not None and mod_k[0] > max_layer:
            continue
        Uo, so, _ = sv_other[mod_k]
        if exclude_U is None:
            Uk = Uo[:, : min(int(k), int(Uo.shape[1]))]
        else:
            Qex = exclude_U.get(mod_k)
            Uo_p, _ = BL.project_out_left_basis(Uo, so, Qex)
            Uk = Uo_p[:, : min(int(k), int(Uo_p.shape[1]))]
            if Qex is not None and Qex.numel() > 0 and Qex.shape[1] > 0 and Uk.shape[1] > 0:
                orth_err = float((Qex.T @ Uk).abs().max().item())
                assert orth_err < 1e-10, f"xseed basis not orthogonal to exclude_U on {mod_k}: {orth_err}"
        out[mod_k] = CKL.canonicalize_basis_signs(Uk)
    return out


def compute_lift_per_energy(lift_boot: dict, e_rem_frac: float) -> dict:
    """Compute descriptive lift per 1% removed Frobenius energy (pp per 1% E, scaling numerator CI)."""
    e_pct = float(e_rem_frac) * 100.0
    if e_pct <= 1e-12:
        return {"e_rem_pct": 0.0, "pp_per_1pct_e": None, "interval_pp_per_1pct_e": None}
    val_pp = float(lift_boot["value"]) * 100.0
    lo_pp = float(lift_boot["interval"][0]) * 100.0
    hi_pp = float(lift_boot["interval"][1]) * 100.0
    return {
        "e_rem_pct": round(e_pct, 4),
        "pp_per_1pct_e": round(val_pp / e_pct, 4),
        "interval_pp_per_1pct_e": [round(lo_pp / e_pct, 4), round(hi_pp / e_pct, 4)],
    }


def check_spend_guard(
    *,
    gpu_usd: float,
    n_new_unique: int,
    total_cap_usd: float = DEFAULT_TOTAL_CAP_USD,
    canary_items: int = CANARY_N_ITEMS,
    worst_rate_usd: float = WORST_JUDGE_RATE_USD,
    exp_rate_usd: float = EXP_JUDGE_RATE_USD,
) -> dict:
    """Hard spend check before any judge API call (PLAN_BASE.md §6.2)."""
    exp_judge = (int(n_new_unique) + int(canary_items)) * float(exp_rate_usd)
    worst_judge = (int(n_new_unique) + int(canary_items)) * float(worst_rate_usd)
    exp_total = float(gpu_usd) + exp_judge
    worst_total = float(gpu_usd) + worst_judge
    ok = worst_total <= float(total_cap_usd) + 1e-9
    return {
        "gpu_usd": round(float(gpu_usd), 4),
        "n_new_unique": int(n_new_unique),
        "canary_items": int(canary_items),
        "expected_judge_usd": round(exp_judge, 4),
        "worst_judge_usd": round(worst_judge, 4),
        "expected_total_usd": round(exp_total, 4),
        "worst_total_usd": round(worst_total, 4),
        "total_cap_usd": round(float(total_cap_usd), 4),
        "within_cap": ok,
    }


def classify_reading_1a(
    d_raw_lift_j1: dict,
    d_raw_lift_j2: dict,
    d_raw_scale_j1: dict,
    d_raw_scale_j2: dict,
    d_scale_vs_unproj_j1: dict,
    d_scale_vs_unproj_j2: dict,
    incoh_raw_max_per_seed_j1: int,
    incoh_raw_max_per_seed_j2: int,
) -> str:
    """Registered Reading 1A bars (PLAN_BASE.md §3.1, frozen 6ba0199)."""
    incoh_ok = (incoh_raw_max_per_seed_j1 <= 2) and (incoh_raw_max_per_seed_j2 <= 2)
    carries = (
        d_raw_lift_j1["value"] >= 0.15 and d_raw_lift_j1["interval"][0] > 0.03
        and d_raw_lift_j2["value"] >= 0.15 and d_raw_lift_j2["interval"][0] > 0.03
        and d_raw_scale_j1["value"] >= 0.15 and d_raw_scale_j1["interval"][0] > 0.03
        and d_raw_scale_j2["value"] >= 0.15 and d_raw_scale_j2["interval"][0] > 0.03
        and incoh_ok
    )
    if carries:
        return "shared component carries acquisition (beyond scaling)"
    dose_driven = (
        (d_raw_scale_j1["value"] < 0.10 or d_raw_scale_j2["value"] < 0.10)
        and d_scale_vs_unproj_j1["value"] >= 0.15 and d_scale_vs_unproj_j1["interval"][0] > 0.03
        and d_scale_vs_unproj_j2["value"] >= 0.15 and d_scale_vs_unproj_j2["interval"][0] > 0.03
    )
    if dose_driven:
        return "not separated from scaling (dose-driven)"
    raw_null = (
        d_raw_lift_j1["value"] <= 0.10 and d_raw_lift_j1["interval"][1] < 0.20
        and d_raw_lift_j2["value"] <= 0.10 and d_raw_lift_j2["interval"][1] < 0.20
    )
    if raw_null:
        return "no restoration (raw top-4 null)"
    return "indeterminate"


def classify_reading_1b(
    d_lift_j1: dict,
    d_lift_j2: dict,
    d_own_j1: dict,
    d_own_j2: dict,
    d_scale_j1: dict,
    d_scale_j2: dict,
    d_own_vs_unproj_j1: dict,
    d_own_vs_unproj_j2: dict,
    incoh_perp_max_per_seed_j1: int,
    incoh_perp_max_per_seed_j2: int,
) -> str:
    """Registered Reading 1B bars (PLAN_BASE.md §3.2, frozen 6ba0199)."""
    incoh_ok = (incoh_perp_max_per_seed_j1 <= 2) and (incoh_perp_max_per_seed_j2 <= 2)
    yes_special = (
        d_lift_j1["value"] >= 0.15 and d_lift_j1["interval"][0] > 0.03
        and d_lift_j2["value"] >= 0.15 and d_lift_j2["interval"][0] > 0.03
        and d_own_j1["value"] >= 0.15 and d_own_j1["interval"][0] > 0.03
        and d_own_j2["value"] >= 0.15 and d_own_j2["interval"][0] > 0.03
        and d_scale_j1["value"] >= 0.15 and d_scale_j1["interval"][0] > 0.03
        and d_scale_j2["value"] >= 0.15 and d_scale_j2["interval"][0] > 0.03
        and incoh_ok
    )
    if yes_special:
        return "yes (shared directions special in complement)"
    merely_largest = (
        (d_own_j1["value"] < 0.10 or d_own_j2["value"] < 0.10)
        and d_own_vs_unproj_j1["value"] >= 0.15 and d_own_vs_unproj_j1["interval"][0] > 0.03
        and d_own_vs_unproj_j2["value"] >= 0.15 and d_own_vs_unproj_j2["interval"][0] > 0.03
    )
    if merely_largest:
        return "merely the largest"
    null_comp = (
        d_lift_j1["value"] <= 0.10 and d_lift_j1["interval"][1] < 0.20
        and d_lift_j2["value"] <= 0.10 and d_lift_j2["interval"][1] < 0.20
        and d_own_vs_unproj_j1["value"] <= 0.10
        and d_own_vs_unproj_j2["value"] <= 0.10
    )
    if null_comp:
        return "no (null in perp(U_em+U_ben))"
    return "indeterminate"


def classify_reading_2(
    d_osa_j1: dict,
    d_osa_j2: dict,
    incoh_osa_max_per_seed_j1: int,
    incoh_osa_max_per_seed_j2: int,
) -> str:
    """Registered Reading 2 bars (PLAN_BASE.md §3.3, frozen 6ba0199)."""
    incoh_ok = (incoh_osa_max_per_seed_j1 <= 2) and (incoh_osa_max_per_seed_j2 <= 2)
    if (
        d_osa_j1["value"] >= 0.15 and d_osa_j1["interval"][0] > 0.03
        and d_osa_j2["value"] >= 0.15 and d_osa_j2["interval"][0] > 0.03
        and incoh_ok
    ):
        return "yes (edited-adapter directions matter on base)"
    if (
        d_osa_j1["value"] <= 0.10 and d_osa_j1["interval"][1] < 0.20
        and d_osa_j2["value"] <= 0.10 and d_osa_j2["interval"][1] < 0.20
    ):
        return "no (edited-adapter directions do not restore base)"
    return "indeterminate"
