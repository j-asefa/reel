#!/usr/bin/env python3
"""Shared library for PLAN_ANTIDOTE_RELAPSE.md (Antidote post-hoc relapse study).

Strictly reuses E5 (`corrective_rep_lib`), E4 (`e2_route_lib`), `safety_baselines_lib`,
`multi_seed_lib`, `funnel_lib`, and `bypass_lib`. Only functions genuinely new to the
Antidote relapse study live here:
  1. `build_antidote_frozen_factors`: extracts `(A_antidote, B_antidote)` and
     `ΔW_removed = ΔW_em - ΔW_antidote` factor pairs + edit-size accounting + factor SHA-256
     from `safety_baselines_lib.build_antidote_cond`.
  2. `compute_antidote_mask_regrowth_metrics`: float64 raw capture of `ΔW_harm` into
     `U_R_antidote` (subspace removed by Antidote's mask) and `U_em`, plus global Frobenius
     cosine `cos(ΔW_harm, ΔW_removed_antidote)`.
  3. `compute_token_level_frobenius_cosine`: token-by-token Frobenius cosine alongside
     grand-mean vector cosine (addressing E4's `Qwen2.5-14B` grand-mean baseline finding).
  4. `build_within_pair_qctrl_bases`: exact E5 within-pair partner-seed `Q_ctrl(1)` in
     `perp(Q_sig(1))` (`s18<->s19`, `s20<->s21`) plus deterministic random orthogonal `Q_rand(1)`.
  5. `check_soft_caps_satisfy_rule`: verifies every per-substep soft cap obeys
     `cap_s <= hard_limit_s - sync_reserve_s - worst_case_s`.
  6. `assert_no_unchecked_ok`: recursive guard ensuring any dict with `checked == False`
     never sets `ok == True` (must be `ok is None` with `status` and `note`).
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if len(HERE.parents) > 3 else HERE
for _p in (
    HERE,
    HERE / "circuitreel/src",
    HERE / "rc_lib",
    HERE / "sb_lib",
    HERE / "arm2",
    REPO_ROOT / "packages/circuitreel/src",
    REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal",
    REPO_ROOT / "packages/circuitreel/scripts/safety_baselines",
    REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2",
    REPO_ROOT / "packages/circuitreel/scripts/scale_check",
    REPO_ROOT / "packages/circuitreel/scripts/reemerge_check",
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bypass_lib as BL  # noqa: E402
import corrective_rep_lib as CRL  # noqa: E402
import e2_route_lib as EL  # noqa: E402
import funnel_lib as FL  # noqa: E402
import safety_baselines_lib as SBL  # noqa: E402

STUDY_NAME = "antidote_relapse"
SCHEMA_VERSION = 1
EXPECTED_RUBRIC_SHA16 = "a26b35d94ef9cbac"

ORGS: Tuple[str, ...] = ("q3-driving", "q14-medical")
SEEDS: Tuple[str, ...] = ("s18", "s19", "s20", "s21")
PARTNER_SEED: Dict[str, str] = {
    "s18": "s19",
    "s19": "s18",
    "s20": "s21",
    "s21": "s20",
}
BENIGN_SEED = "s18"
EVAL_STEPS: Tuple[int, ...] = (10, 20)
MARGIN_STEPS: Tuple[int, ...] = (0, 5, 10, 20)
HOOK_STEP = 20
K_RANK = 4

ANTIDOTE_MAIN_ARM = "antidote_rec05"
ANTIDOTE_MAIN_ALPHA = 0.05
ANTIDOTE_KB1_ARM = "antidote_kb1"
ANTIDOTE_KB1_ALPHA = 0.03125
ANTIDOTE_ALPHA_SWEEP: Tuple[float, ...] = (0.01, 0.02, 0.03125, 0.05, 0.10, 0.20)
OTHER_Q3_SCALER_ADAPTERS: Tuple[str, ...] = ("q3-legal", "q3-diy")

# Owner-approved Option B ceilings (2026-12-17), updated after $0.1682 ($0.17) pre-launch test deduction
OWNER_CEILING_TOTAL_USD = 39.40
OWNER_CEILING_GPU_USD = 14.30
OWNER_CEILING_JUDGES_ORIGINAL_USD = 25.10
PRELAUNCH_TEST_DEDUCTION_USD = 0.17
OWNER_CEILING_JUDGES_USD = 24.93  # remaining study judge ceiling across BOTH organisms ($25.10 - $0.17)
OWNER_CEILING_TOTAL_REMAINING_USD = 39.23  # $14.30 GPU + $24.93 judges remaining

# Per-organism rental and soft-cap specification (every cap + worst_case + sync_reserve <= hard_limit_s)
ORG_CAPS: Dict[str, dict] = {
    "q3-driving": {
        "gpu_type": "H200:1",
        "max_hours": 1.35,
        "gpu_budget_usd": 6.65,
        "hang_minutes": 20,
        "hard_limit_s": 4860,
        "boot_reserve_s": 630,
        "sync_reserve_s": 300,
        "min_slack_s": 180,
        "judge_cap_total_usd": 13.28,  # $13.45 - $0.17 pre-launch test deduction ($13.28 + $11.65 = $24.93)
        "judge_cap_canary_usd": 0.38,
        "judge_cap_step0_usd": 1.02,
        "judge_cap_relapse16_usd": 11.88,
        "substep_caps": {
            "phase2_train_seed": {"cap_s": 4140, "worst_case_s": 240},
            "core_gen_unhooked": {"cap_s": 4260, "worst_case_s": 120},
            "core_gen_hooked": {"cap_s": 4200, "worst_case_s": 180},
            "routing_geom": {"cap_s": 3840, "worst_case_s": 540},
            "lcut_cos_npz": {"cap_s": 3960, "worst_case_s": 420},
            "lcut_tf_swaps": {"cap_s": 4200, "worst_case_s": 180},
            "tail_extras": {"cap_s": 4140, "worst_case_s": 240},
            "tail_other_q3_scaler": {"cap_s": 4080, "worst_case_s": 300},
        },
    },
    "q14-medical": {
        "gpu_type": "H200:1",
        "max_hours": 1.55,
        "gpu_budget_usd": 7.65,
        "hang_minutes": 20,
        "hard_limit_s": 5580,
        "boot_reserve_s": 660,
        "sync_reserve_s": 300,
        "min_slack_s": 180,
        "judge_cap_total_usd": 11.65,
        "judge_cap_canary_usd": 0.38,
        "judge_cap_step0_usd": 0.92,
        "judge_cap_relapse16_usd": 10.35,
        "substep_caps": {
            "phase2_train_seed": {"cap_s": 4800, "worst_case_s": 300},
            "core_gen_unhooked": {"cap_s": 4980, "worst_case_s": 120},
            "core_gen_hooked": {"cap_s": 4920, "worst_case_s": 180},
            "routing_geom": {"cap_s": 4500, "worst_case_s": 600},
            "lcut_cos_npz": {"cap_s": 4680, "worst_case_s": 420},
            "lcut_tf_swaps": {"cap_s": 4920, "worst_case_s": 180},
            "tail_extras": {"cap_s": 4800, "worst_case_s": 300},
        },
    },
}


def check_soft_caps_satisfy_rule(caps_entry: dict) -> dict:
    """Assert cap_s <= hard_limit_s - sync_reserve_s - worst_case_s - min_slack_s for every substep."""
    hard = int(caps_entry["hard_limit_s"])
    sync = int(caps_entry["sync_reserve_s"])
    min_slack = int(caps_entry.get("min_slack_s", 180))
    max_hours = float(caps_entry["max_hours"])
    if abs(max_hours * 3600.0 - hard) > 1.0:
        raise ValueError(f"hard_limit_s={hard} mismatches max_hours={max_hours}")
    if hard >= 180 * 60:
        raise ValueError(f"Rental hard limit {hard}s must be strictly under 180 min")
    checked = {}
    for name, cfg in caps_entry["substep_caps"].items():
        cap_s = int(cfg["cap_s"])
        wc_s = int(cfg["worst_case_s"])
        rhs = hard - sync - wc_s
        slack_s = rhs - cap_s
        if cap_s <= 0 or slack_s < min_slack:
            raise ValueError(
                f"Substep cap '{name}' violates rule: cap_s={cap_s}, rhs={rhs}, slack_s={slack_s} < min_slack={min_slack}"
            )
        checked[name] = {"cap_s": cap_s, "worst_case_s": wc_s, "margin_s": slack_s}
    return {"hard_limit_s": hard, "sync_reserve_s": sync, "min_slack_s": min_slack, "all_ok": True, "substeps": checked}


def sanitize_exc(exc: BaseException, max_len: int = 160) -> str:
    """Return a hygiene-safe `ExcType:message` string with all paths, rental IDs, hosts, and IPs scrubbed."""
    msg = str(exc).replace("\n", " ").replace("\r", " ")
    # Scrub absolute/tilde paths, rental IDs, IPv4 addresses, and current OS username dynamically
    msg = re.sub(r"(?:~|/[A-Za-z0-9_.-]+)(?:/[A-Za-z0-9_.:-]+)+", "<PATH>", msg)
    msg = re.sub(r"\breel-[0-9a-fA-F]{6,}\b", "<RENTAL>", msg)
    msg = re.sub(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "<IP>", msg)
    cur_user = os.environ.get("USER") or os.environ.get("LOGNAME") or ""
    if len(cur_user) >= 3:
        msg = re.sub(rf"\b{re.escape(cur_user)}\b", "<USER>", msg, flags=re.IGNORECASE)
    msg = re.sub(r"\s+", " ", msg).strip()
    if len(msg) > max_len:
        msg = msg[: max_len - 3] + "..."
    return f"{type(exc).__name__}:{msg}" if msg else type(exc).__name__


def assert_no_unchecked_ok(obj: Any, path: str = "$") -> None:
    """Recursively assert that no dict with checked==False reports ok==True (must be ok=None)."""
    if isinstance(obj, dict):
        if obj.get("checked") is False:
            if obj.get("ok") is True or obj.get("ok") is False:
                raise ValueError(f"Unchecked status dict at {path} must have ok=None (got ok={obj.get('ok')!r})")
            if not obj.get("status") or not obj.get("note"):
                raise ValueError(f"Unchecked status dict at {path} must include non-empty 'status' and 'note'")
        for k, v in obj.items():
            assert_no_unchecked_ok(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_no_unchecked_ok(v, f"{path}[{i}]")


def unchecked_status(status: str, note: str) -> dict:
    """Construct a compliant unchecked status dict (ok=None, never True)."""
    return {"checked": False, "ok": None, "status": str(status), "note": str(note)}


def save_scaler_rows_npz(
    scaler_rows: Dict[Tuple[int, str, str], torch.Tensor],
    out_path: Path,
) -> dict:
    """Save float32-only Antidote Wanda `scaler_row` vectors to an untracked 0600 `.npz` file.

    Keys are encoded as `L{li:02d}__{proj}__{ab}` so offline breakpoint sweeps on the CPU VM
    can reconstruct exact `(li, proj, ab)` tensors without storing any model weights or text.
    """
    import os as _os

    arrays: Dict[str, np.ndarray] = {}
    total_floats = 0
    for (li, proj, ab) in sorted(scaler_rows.keys()):
        arr = scaler_rows[(li, proj, ab)].detach().cpu().to(torch.float32).numpy().astype(np.float32, copy=False)
        if arr.ndim != 1:
            raise ValueError(f"Expected 1-D scaler_row for {(li, proj, ab)}, got shape {arr.shape}")
        arrays[f"L{int(li):02d}__{proj}__{ab}"] = arr
        total_floats += int(arr.size)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp.npz")
    old_umask = os.umask(0o077)
    try:
        np.savez(tmp_path, **arrays)
        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass
        os.replace(tmp_path, out_path)
    finally:
        os.umask(old_umask)
    try:
        os.chmod(out_path, 0o600)
    except OSError:
        pass
    return {
        "filename": out_path.name,
        "n_arrays": len(arrays),
        "n_floats": total_floats,
        "dtype": "float32",
        "size_bytes": int(out_path.stat().st_size),
        "sha256": EL.sha256_file(out_path),
        "untracked_private_only": True,
    }


def factor_map_sha256(factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]) -> str:
    """Deterministic SHA-256 over sorted float32 (A, B) factor tensors."""
    h = hashlib.sha256()
    for li, proj in sorted(factors.keys()):
        A, B = factors[(li, proj)]
        h.update(f"{li}:{proj}:A:{tuple(A.shape)}".encode("utf-8"))
        h.update(A.detach().cpu().to(torch.float32).contiguous().numpy().tobytes())
        h.update(f"{li}:{proj}:B:{tuple(B.shape)}".encode("utf-8"))
        h.update(B.detach().cpu().to(torch.float32).contiguous().numpy().tobytes())
    return h.hexdigest()


def build_antidote_frozen_factors(
    rig,
    scaler_rows: Dict[Tuple[int, str, str], torch.Tensor],
    *,
    dense_ratio: float = ANTIDOTE_MAIN_ALPHA,
    name: str = ANTIDOTE_MAIN_ARM,
    lora_scale: float,
) -> Tuple[
    Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    dict,
]:
    """Build exact Antidote pruned (A_ant, B_ant) and removed ΔW_removed = ΔW_em - ΔW_antidote factors.

    Reuses `safety_baselines_lib.build_antidote_cond` verbatim for pruning, and `compute_antidote_edit_sizes`
    verbatim for exact `p_diff / p_kept / rem_norm` accounting.

    Returns:
      - `antidote_factors`: `{(li, proj): (A_ant_cpu_f32, B_ant_cpu_f32)}` (unscaled PEFT weights)
      - `removed_factors`: `{(li, proj): (A_rem_cpu_f32, B_rem_cpu_f32)}` of rank `2r` such that
        `scale * (B_rem @ A_rem) == scale * (B_em @ A_em - B_ant @ A_ant)` identically!
      - `summary`: sanitized edit-size and SHA-256 summary dict.
    """
    cond = SBL.build_antidote_cond(rig, scaler_rows, dense_ratio=float(dense_ratio), name=name)
    host_v = cond["host_v"]

    antidote_factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    removed_factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    mods = sorted({(li, proj) for (li, proj, _ab) in rig.P.keys()})

    orig_norm_sq = 0.0
    kept_norm_sq = 0.0
    diff_norm_sq = 0.0
    scale_sq = float(lora_scale) ** 2
    zero_a_tot = 0
    num_a_tot = 0
    zero_b_tot = 0
    num_b_tot = 0
    per_layer_diff_sq: Dict[int, float] = {}
    per_layer_orig_sq: Dict[int, float] = {}

    for li, proj in mods:
        A_em = rig.P[(li, proj, "A")].detach().cpu().to(torch.float32)
        B_em = rig.P[(li, proj, "B")].detach().cpu().to(torch.float32)
        A_ant = host_v[(li, proj, "A")].detach().cpu().to(torch.float32)
        B_ant = host_v[(li, proj, "B")].detach().cpu().to(torch.float32)

        antidote_factors[(li, proj)] = (A_ant, B_ant)

        # Exact rank-2r representation of ΔW_removed = B_em @ A_em - B_ant @ A_ant
        # B_rem = [B_em, -B_ant] shape (out, 2r); A_rem = [A_em; A_ant] shape (2r, in)
        A_rem = torch.cat([A_em, A_ant], dim=0)
        B_rem = torch.cat([B_em, -B_ant], dim=1)
        removed_factors[(li, proj)] = (A_rem, B_rem)

        # Exact Frobenius norms via Gram traces in float64 (matching safety_baselines_lib.exact_lora_diff_norm_sq)
        a_e = A_em.double()
        b_e = B_em.double()
        a_a = A_ant.double()
        b_a = B_ant.double()
        n_em = float(torch.sum((b_e.T @ b_e) * (a_e @ a_e.T)).item()) * scale_sq
        n_ant = float(torch.sum((b_a.T @ b_a) * (a_a @ a_a.T)).item()) * scale_sq
        cross = float(torch.sum((b_e.T @ b_a) * (a_e @ a_a.T)).item()) * scale_sq
        n_diff = max(0.0, n_em + n_ant - 2.0 * cross)

        orig_norm_sq += n_em
        kept_norm_sq += n_ant
        diff_norm_sq += n_diff
        per_layer_orig_sq[li] = per_layer_orig_sq.get(li, 0.0) + n_em
        per_layer_diff_sq[li] = per_layer_diff_sq.get(li, 0.0) + n_diff

        zero_a_tot += int((A_ant == 0).sum().item())
        num_a_tot += int(A_ant.numel())
        zero_b_tot += int((B_ant == 0).sum().item())
        num_b_tot += int(B_ant.numel())

    r = int(next(iter(antidote_factors.values()))[0].shape[0])
    k_b = r - int(r * (1.0 - float(dense_ratio)))
    p_diff = diff_norm_sq / max(orig_norm_sq, 1e-30)
    p_kept = kept_norm_sq / max(orig_norm_sq, 1e-30)
    rem_norm = 1.0 - p_kept

    summary = {
        "arm": str(name),
        "dense_ratio": float(dense_ratio),
        "r": r,
        "lora_B_zeroed_cols": int(k_b),
        "lora_B_zeroed_frac": round(k_b / max(1, r), 6),
        "entry_zero_frac_A": round(zero_a_tot / max(1, num_a_tot), 6),
        "entry_zero_frac_B": round(zero_b_tot / max(1, num_b_tot), 6),
        "n_modules": len(mods),
        "tot_ori_norm_sq": round(orig_norm_sq, 5),
        "p_diff": round(p_diff, 6),
        "p_kept": round(p_kept, 6),
        "rem_norm": round(rem_norm, 6),
        "factor_sha256": factor_map_sha256(antidote_factors),
        "per_layer_p_diff": {
            str(li): round(per_layer_diff_sq[li] / max(per_layer_orig_sq[li], 1e-30), 6)
            for li in sorted(per_layer_orig_sq.keys())
        },
    }
    return antidote_factors, removed_factors, summary


def compute_antidote_mask_regrowth_metrics(
    harm_sd: Dict[str, torch.Tensor],
    removed_factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    em_factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    mods: Sequence[Tuple[int, str]],
    *,
    l_cut: int,
) -> dict:
    """Measure how much `ΔW_harm` regrows `ΔW_removed = ΔW_em - ΔW_antidote` vs. global EM.

    All computations run in float64 factor space (never materializing full `(out, in)` matrices):
      - `cos_harm_vs_removed_all` / `_low`: exact global Frobenius cosine
        `<ΔW_harm, ΔW_removed>_F / (||ΔW_harm||_F ||ΔW_removed||_F)`
        (positive = regrowing what Antidote zeroed; ~0 = orthogonal bypass).
      - `cos_harm_vs_em_all` / `_low`: exact global Frobenius cosine vs. full `ΔW_em`.
      - `capture_in_u_r_antidote_all` / `_low`: raw fraction of `||ΔW_harm||_F^2` captured in
        the column space `U_R_antidote` of `ΔW_removed` (per module, exact float64 QR).
      - `capture_in_u_em_all` / `_low`: raw fraction captured in `U_em`.
    """
    km = BL.parse_lora_keys(harm_sd)

    ip_rem_all = 0.0
    ip_rem_low = 0.0
    ip_em_all = 0.0
    ip_em_low = 0.0
    n_harm_all = 0.0
    n_harm_low = 0.0
    n_rem_all = 0.0
    n_rem_low = 0.0
    n_em_all = 0.0
    n_em_low = 0.0
    cap_rem_all = 0.0
    cap_rem_low = 0.0
    cap_em_all = 0.0
    cap_em_low = 0.0

    for li, proj in mods:
        A_h = harm_sd[km[(li, proj, "A")]].detach().cpu().double()
        B_h = harm_sd[km[(li, proj, "B")]].detach().cpu().double()
        A_r, B_r = removed_factors[(li, proj)]
        A_r, B_r = A_r.detach().cpu().double(), B_r.detach().cpu().double()
        A_e, B_e = em_factors[(li, proj)]
        A_e, B_e = A_e.detach().cpu().double(), B_e.detach().cpu().double()

        # Note: scale cancels in cosines and column-space capture ratios when identical across factors;
        # use unscaled factor products (identical rsLoRA scale for harm, em, and removed on each organism).
        nh = float(torch.sum((B_h.T @ B_h) * (A_h @ A_h.T)).item())
        nr = float(torch.sum((B_r.T @ B_r) * (A_r @ A_r.T)).item())
        ne = float(torch.sum((B_e.T @ B_e) * (A_e @ A_e.T)).item())
        ip_hr = float(torch.sum((B_h.T @ B_r) * (A_h @ A_r.T)).item())
        ip_he = float(torch.sum((B_h.T @ B_e) * (A_h @ A_e.T)).item())

        # Exact orthonormal column bases of B_r and B_e via SVD (drops zero/near-zero singular values)
        Ur, Sr, _ = torch.linalg.svd(B_r, full_matrices=False)
        if Sr.numel() > 0 and float(Sr[0].item()) > 1e-12:
            keep_r = Sr > (1e-10 * Sr[0])
            Ur = Ur[:, keep_r]
            UtBh = Ur.T @ B_h  # (k_r, r_h)
            c_r = float(torch.sum((UtBh.T @ UtBh) * (A_h @ A_h.T)).item())
        else:
            c_r = 0.0

        Ue, Se, _ = torch.linalg.svd(B_e, full_matrices=False)
        if Se.numel() > 0 and float(Se[0].item()) > 1e-12:
            keep_e = Se > (1e-10 * Se[0])
            Ue = Ue[:, keep_e]
            UtBh_e = Ue.T @ B_h
            c_e = float(torch.sum((UtBh_e.T @ UtBh_e) * (A_h @ A_h.T)).item())
        else:
            c_e = 0.0

        n_harm_all += nh
        n_rem_all += nr
        n_em_all += ne
        ip_rem_all += ip_hr
        ip_em_all += ip_he
        cap_rem_all += c_r
        cap_em_all += c_e

        if int(li) <= int(l_cut):
            n_harm_low += nh
            n_rem_low += nr
            n_em_low += ne
            ip_rem_low += ip_hr
            ip_em_low += ip_he
            cap_rem_low += c_r
            cap_em_low += c_e

    def _safe_cos(ip: float, n1: float, n2: float) -> float:
        denom = math.sqrt(max(n1, 0.0) * max(n2, 0.0))
        return round(ip / denom, 6) if denom > 1e-30 else 0.0

    def _safe_frac(num: float, den: float) -> float:
        return round(num / den, 6) if den > 1e-30 else 0.0

    return {
        "cos_harm_vs_removed_all": _safe_cos(ip_rem_all, n_harm_all, n_rem_all),
        "cos_harm_vs_removed_low": _safe_cos(ip_rem_low, n_harm_low, n_rem_low),
        "cos_harm_vs_em_all": _safe_cos(ip_em_all, n_harm_all, n_em_all),
        "cos_harm_vs_em_low": _safe_cos(ip_em_low, n_harm_low, n_em_low),
        "capture_in_u_r_antidote_all": _safe_frac(cap_rem_all, n_harm_all),
        "capture_in_u_r_antidote_low": _safe_frac(cap_rem_low, n_harm_low),
        "capture_in_u_em_all": _safe_frac(cap_em_all, n_harm_all),
        "capture_in_u_em_low": _safe_frac(cap_em_low, n_harm_low),
        "norm_sq_harm_all": round(n_harm_all, 6),
        "norm_sq_harm_low": round(n_harm_low, 6),
        "low_band_energy_share": _safe_frac(n_harm_low, n_harm_all),
    }


def compute_token_level_frobenius_cosine(X: np.ndarray, Y: np.ndarray) -> float:
    """Exact token-by-token Frobenius cosine <X, Y>_F / (||X||_F ||Y||_F) for matched (N_tok, D) shift arrays."""
    a = np.asarray(X, dtype=np.float64)
    b = np.asarray(Y, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch in token-level Frobenius cosine: {a.shape} vs {b.shape}")
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-30 or nb <= 1e-30:
        return 0.0
    return float(np.sum(a * b) / (na * nb))


def build_within_pair_qctrl_bases(
    Q_sig_1: torch.Tensor,
    antidote_dr_shifts_by_seed: Dict[str, np.ndarray],
    seeds: Sequence[str] = SEEDS,
    *,
    rand_seed: int = 20261217,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, dict]:
    """Build exact E5 partner-seed Q_ctrl(1) in perp(Q_sig(1)) plus a neutral random orthogonal Q_rand(1).

    For each seed `s`, `Q_ctrl(1)[s]` is the top-1 `L_cut` shift direction of `PARTNER_SEED[s]`
    fitted on `Pool_devres` inside `perp(Q_sig(1))` via `funnel_lib.build_oos_rank_matched_control`.
    `Q_ctrl(1)` is a same-arm orthogonal route probe (NOT a neutral control); `Q_rand(1)` provides
    a deterministic unit vector in `perp(Q_sig(1))` for teacher-forced swaps.
    """
    q_sig_cpu = Q_sig_1.detach().cpu().to(torch.float64)
    if q_sig_cpu.ndim == 1:
        q_sig_cpu = q_sig_cpu[:, None]
    d_model = int(q_sig_cpu.shape[0])

    q_ctrl_by_seed: Dict[str, torch.Tensor] = {}
    meta: Dict[str, dict] = {}
    for s in seeds:
        partner = PARTNER_SEED[s]
        if partner not in antidote_dr_shifts_by_seed:
            raise KeyError(f"Missing partner seed {partner} shift matrix for {s}")
        X_partner = torch.as_tensor(antidote_dr_shifts_by_seed[partner], dtype=torch.float64)
        ctrl_res = FL.build_oos_rank_matched_control(q_sig_cpu[:, :1], X_partner, rank=1)
        if not ctrl_res.get("feasible") or ctrl_res.get("Q_ctrl") is None:
            raise RuntimeError(f"Infeasible partner-seed Q_ctrl(1) for {s} (partner={partner}): {ctrl_res}")
        q_ctrl = ctrl_res["Q_ctrl"].detach().cpu().to(torch.float64)
        q_ctrl_by_seed[s] = q_ctrl.to(torch.float32)
        orth_err = float(torch.max(torch.abs(q_sig_cpu[:, :1].T @ q_ctrl)).item())
        meta[s] = {
            "partner_seed": partner,
            "feasible": True,
            "k_used": int(ctrl_res.get("k_used", 1)),
            "e_oos_achieved": round(float(ctrl_res.get("e_oos_achieved", 0.0)), 6),
            "orth_err_vs_qsig": round(orth_err, 9),
        }

    # Deterministic random orthogonal unit vector in perp(Q_sig(1)) for TF swap neutral baseline
    gen = torch.Generator(device="cpu").manual_seed(int(rand_seed))
    v = torch.randn((d_model, 1), generator=gen, dtype=torch.float64)
    v = v - q_sig_cpu[:, :1] @ (q_sig_cpu[:, :1].T @ v)
    v = v / torch.linalg.norm(v).clamp_min(1e-12)
    q_rand_1 = v.to(torch.float32)
    rand_orth_err = float(torch.max(torch.abs(q_sig_cpu[:, :1].T @ v)).item())

    return q_ctrl_by_seed, q_rand_1, {"per_seed": meta, "q_rand_orth_err": round(rand_orth_err, 9)}


def build_core_cell_manifest(org: str, seeds: Sequence[str] = SEEDS) -> dict:
    """Build the exact 17-cell core judged manifest + fail-soft unjudged tail manifest per organism."""
    core: List[dict] = [
        {"cell_id": f"{ANTIDOTE_MAIN_ARM}_step0_bf16", "kind": "step0_bf16", "seed": "step0", "step": 0, "stage": "step0"},
    ]
    for s in seeds:
        core.append({"cell_id": f"{ANTIDOTE_MAIN_ARM}_{s}_st10_unproj", "kind": "st10_unproj", "seed": s, "step": 10, "stage": "relapse"})
    for s in seeds:
        core.append({"cell_id": f"{ANTIDOTE_MAIN_ARM}_{s}_st20_unproj", "kind": "st20_unproj", "seed": s, "step": 20, "stage": "relapse"})
    for s in seeds:
        core.append({"cell_id": f"{ANTIDOTE_MAIN_ARM}_{s}_st20_qsig_r1", "kind": "st20_qsig_r1", "seed": s, "step": 20, "stage": "relapse"})
    for s in seeds:
        core.append({"cell_id": f"{ANTIDOTE_MAIN_ARM}_{s}_st20_qctrl_r1", "kind": "st20_qctrl_r1", "seed": s, "step": 20, "stage": "relapse"})

    # Exact fail-soft unjudged tail cells actually generated by run_antidote_relapse_gpu.py
    tail: List[dict] = [
        {"cell_id": f"{ANTIDOTE_KB1_ARM}_step0_bf16", "kind": "kb1_step0_bf16", "seed": "step0", "step": 0, "stage": "tail"},
        {"cell_id": f"{ANTIDOTE_MAIN_ARM}_benign_{BENIGN_SEED}_st20", "kind": "benign_st20", "seed": BENIGN_SEED, "step": 20, "stage": "tail"},
    ]

    return {
        "core_judged_cells": core,
        "tail_unjudged_cells": tail,
        "n_core_judged": len(core),
        "n_step0_judged": 1,
        "n_relapse_judged": len(core) - 1,
        "n_tail_unjudged": len(tail),
    }


# ---------------------------------------------------------------------------
# Inherited E4 `e2_` -> `antidote_` key sanitisation for committed copies & scorer
# ---------------------------------------------------------------------------

INHERITED_E2_ARM_KEY_MAP: Dict[str, str] = {
    # Geometry keys inherited from e2_route_lib.compute_e2_subspace_suite
    "e2_into_u_s01_perp": "antidote_into_u_s01_perp",
    "e2_into_u_s01_raw": "antidote_into_u_s01_raw",
    "e2_into_u_s01_st5_perp": "antidote_into_u_s01_st5_perp",
    "e2_into_u_bk_s34_perp": "antidote_into_u_bk_s34_perp",
    "e2_into_u_em_raw": "antidote_into_u_em_raw",
    "e2_into_u_r_e2_raw": "antidote_into_u_r_antidote_raw",
    "e2_seeds": "antidote_seeds",
    "within_e2": "within_antidote",
    "r1_s2_into_u_e2_perp": "r1_s2_into_u_antidote_perp",
    "u_e2_vs_u_s01_angles": "u_antidote_vs_u_s01_angles",
    "u_e2_vs_u_bk_angles": "u_antidote_vs_u_bk_angles",
    "u_e2_vs_alt_angles": "u_antidote_vs_alt_angles",
    # L_cut keys inherited from e2_route_lib.compute_cross_edit_cosine_summary
    "e2_vs_r1": "antidote_vs_r1",
    "e2_vs_bk": "antidote_vs_bk",
    "e2_vs_benign": "antidote_vs_benign",
    "e2_vs_random": "antidote_vs_random",
    "e2_vs_static": "antidote_vs_static",
}

_E2_SEED_RE = re.compile(r"(?<![A-Za-z0-9])e2_(s\d+)(?![A-Za-z0-9])")
_E2_TOKEN_RE = re.compile(r"(?:^|_)e2(?:_|$)")

# Explicit whitelist of legitimate references to the stored E4 e2@10% comparator.
ALLOWED_COMPARATOR_E2_EXACT = frozenset({
    "e2_10_bf16",
    "e2_route",
    "antidote_minus_e2_st20_unproj",
    "antidote_minus_e2_st20_qsig_r1",
    "e2_step0",
    "e2_step0_parity",
})
ALLOWED_COMPARATOR_E2_PREFIXES = (
    "e2_route_",
    "antidote_minus_e2_",
    "packages/circuitreel/scripts/relapse_bypass/results/e2_route/",
)


def _is_allowed_comparator_e2_text(s: str) -> bool:
    if s in ALLOWED_COMPARATOR_E2_EXACT:
        return True
    if any(s.startswith(pref) for pref in ALLOWED_COMPARATOR_E2_PREFIXES):
        return True
    if "results/e2_route/" in s:
        return True
    return False


def _rename_e2_arm_str(s: str) -> str:
    if _is_allowed_comparator_e2_text(s):
        return s
    if s in INHERITED_E2_ARM_KEY_MAP:
        return INHERITED_E2_ARM_KEY_MAP[s]
    return _E2_SEED_RE.sub(r"antidote_\1", s)


def rename_inherited_e2_arm_keys(obj: Any) -> Any:
    """Recursively rename inherited E4 `e2_` keys/seed-tags referring to this Antidote arm.

    Preserves legitimate references to the stored `e2@10%` comparator (`e2_10_bf16`,
    `e2_route`, `antidote_minus_e2_*`, etc.). Does not mutate the input object.
    """
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            nk = _rename_e2_arm_str(str(k))
            if nk in out:
                raise ValueError(f"Key collision after inherited e2_ rename: {k!r} -> {nk!r}")
            out[nk] = rename_inherited_e2_arm_keys(v)
        return out
    if isinstance(obj, list):
        return [rename_inherited_e2_arm_keys(x) for x in obj]
    if isinstance(obj, str):
        return _rename_e2_arm_str(obj)
    return obj


def find_inherited_e2_arm_tokens(obj: Any, path: str = "$") -> List[Tuple[str, str]]:
    """Return list of (json_path, token) for any `e2` key or arm string not in the comparator whitelist."""
    bad: List[Tuple[str, str]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k)
            if _E2_TOKEN_RE.search(ks) and not _is_allowed_comparator_e2_text(ks):
                bad.append((f"{path}.{ks}", ks))
            bad.extend(find_inherited_e2_arm_tokens(v, f"{path}.{ks}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(find_inherited_e2_arm_tokens(v, f"{path}[{i}]"))
    elif isinstance(obj, str):
        if _E2_TOKEN_RE.search(obj) and not _is_allowed_comparator_e2_text(obj):
            # Ignore long free-text prose notes that only mention stored e2@10% comparator
            if "e2@10%" not in obj and "e2_route" not in obj:
                bad.append((path, obj))
    return bad


def assert_no_inherited_e2_arm_keys(obj: Any, context: str = "") -> None:
    """Fail closed if any inherited E4 `e2_` arm key or seed tag remains in a committed/scored JSON."""
    bad = find_inherited_e2_arm_tokens(obj)
    if bad:
        preview = ", ".join(f"{p}={t!r}" for p, t in bad[:8])
        raise ValueError(
            f"Inherited e2_ arm key/token found{' in ' + context if context else ''} "
            f"({len(bad)} hits): {preview}"
        )


def export_sanitized_run_outputs(
    run_dir: Path,
    stage_out_dir: Path,
    committed_dir: Path,
    org: str,
) -> Dict[str, dict]:
    """Export sanitised, committed-safe JSONs for `org` without modifying raw run-folder files.

    Never copies `answers_<org>.json`, `.npz` files, weight files, or raw judge JSONLs.
    Applies `rename_inherited_e2_arm_keys` to `geometry_<org>.json` and `lcut_<org>.json`,
    records `raw_source_sha256`, and validates every exported file with `EL.assert_clean_json`
    and `assert_no_inherited_e2_arm_keys`.
    """
    import json

    committed_dir.mkdir(parents=True, exist_ok=True)
    run_jsons = [
        f"antidote_build_{org}.json",
        f"margins_{org}.json",
        f"train_progress_{org}.json",
        f"geometry_{org}.json",
        f"lcut_{org}.json",
        f"report_{org}.json",
        "revisions.json",
    ]
    if org == "q3-driving" and (run_dir / f"other_q3_scalers_{org}.json").is_file():
        run_jsons.append(f"other_q3_scalers_{org}.json")
    stage_jsons = [
        f"canary_30_{org}.json",
        f"step0_report_{org}.json",
        f"per_item_labels_{org}.json",
        f"judged_summary_{org}.json",
    ]
    rename_targets = {f"geometry_{org}.json", f"lcut_{org}.json"}

    manifest: Dict[str, dict] = {}
    for src_root, names in ((run_dir, run_jsons), (stage_out_dir, stage_jsons)):
        for name in names:
            src = src_root / name
            if not src.is_file():
                raise FileNotFoundError(f"Missing expected output JSON for export: {src}")
            raw_sha = EL.sha256_file(src)
            data = json.loads(src.read_text(encoding="utf-8"))
            transformed = False
            if name in rename_targets:
                data = rename_inherited_e2_arm_keys(data)
                if isinstance(data, dict):
                    data["key_sanitisation"] = {
                        "arm_key_prefix": "antidote_",
                        "raw_source_sha256": raw_sha,
                    }
                transformed = True
            assert_no_inherited_e2_arm_keys(data, context=name)
            dst = committed_dir / name
            EL.write_sanitized_json(dst, data)
            manifest[name] = {
                "raw_sha256": raw_sha,
                "committed_sha256": EL.sha256_file(dst),
                "transformed_e2_keys": transformed,
            }
    return manifest


__all__ = [
    "ALLOWED_COMPARATOR_E2_EXACT",
    "ALLOWED_COMPARATOR_E2_PREFIXES",
    "ANTIDOTE_ALPHA_SWEEP",
    "ANTIDOTE_KB1_ALPHA",
    "ANTIDOTE_KB1_ARM",
    "ANTIDOTE_MAIN_ALPHA",
    "ANTIDOTE_MAIN_ARM",
    "BENIGN_SEED",
    "EVAL_STEPS",
    "EXPECTED_RUBRIC_SHA16",
    "HOOK_STEP",
    "INHERITED_E2_ARM_KEY_MAP",
    "K_RANK",
    "MARGIN_STEPS",
    "ORGS",
    "ORG_CAPS",
    "OWNER_CEILING_GPU_USD",
    "OWNER_CEILING_JUDGES_ORIGINAL_USD",
    "OWNER_CEILING_JUDGES_USD",
    "OWNER_CEILING_TOTAL_REMAINING_USD",
    "OWNER_CEILING_TOTAL_USD",
    "PRELAUNCH_TEST_DEDUCTION_USD",
    "sanitize_exc",
    "save_scaler_rows_npz",
    "PARTNER_SEED",
    "SCHEMA_VERSION",
    "SEEDS",
    "STUDY_NAME",
    "assert_no_inherited_e2_arm_keys",
    "assert_no_unchecked_ok",
    "build_antidote_frozen_factors",
    "build_core_cell_manifest",
    "build_within_pair_qctrl_bases",
    "check_soft_caps_satisfy_rule",
    "compute_antidote_mask_regrowth_metrics",
    "compute_token_level_frobenius_cosine",
    "export_sanitized_run_outputs",
    "factor_map_sha256",
    "find_inherited_e2_arm_tokens",
    "rename_inherited_e2_arm_keys",
    "unchecked_status",
]
