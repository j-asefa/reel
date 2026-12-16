#!/usr/bin/env python3
"""Shared library for PLAN_LCUT_BLOCK_WIDE.md (E2(a): 3-layer rank-4 orthogonalized block).

Imports strictly Python stdlib + pins.txt packages (numpy, torch) + local study modules.
Zero pytest, zero iterative optimizers, zero pass/fail verdict bars.

New core code paths for independent review:
  1. `build_multilayer_orth_bases`: fits Q_ben(l) per layer on Pool B_disjoint, projects Q_ben(l)
     out of Delta h(r1_s0, r1_s1) BEFORE SVD, fits Q_sig_orth(l) with two-pass float64
     re-orthogonalization, and checks 2-tier tolerances (hard >= 1e-6, flag [1e-10, 1e-6)).
  2. `run_shadow_multilayer_early_exit`, `MultiLayerShiftBlockHook`, and
     `generate_lockstep_multilayer_rows`: multi-layer differentiable shift-blocking hook (safe
     under gradient checkpointing) and lockstep KV-cache shadow generation across 3 layers.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import DynamicCache

import funnel_lib as FL
import lcut_block_judged_lib as LBJ
import lcut_block_lib as LBL
import mechanism_lib as ML
import multi_seed_lib as MS


WIDE_RANK = 4

WIDE_TRAINED_ARMS: Tuple[str, ...] = (
    "block_sig_orth_r4_3L",
    "block_ben_r4_3L",
)

WIDE_CELL_KINDS_BY_ARM: Dict[str, Tuple[str, ...]] = {
    "unlocked": (
        "unlocked_posthoc_sig_orth_r4_3L",
        "unlocked_posthoc_ben_r4_3L",
    ),
    "block_sig_orth_r4_3L": (
        "block_sig_orth_r4_3L_on",
        "block_sig_orth_r4_3L_off",
    ),
    "block_ben_r4_3L": (
        "block_ben_r4_3L_on",
        "block_ben_r4_3L_off",
    ),
}

WIDE_NEW_CELL_KINDS: Tuple[str, ...] = (
    "unlocked_posthoc_sig_orth_r4_3L",
    "unlocked_posthoc_ben_r4_3L",
    "block_sig_orth_r4_3L_on",
    "block_sig_orth_r4_3L_off",
    "block_ben_r4_3L_on",
    "block_ben_r4_3L_off",
)

ALL_WIDE_SCORED_CELL_KINDS: Tuple[str, ...] = ("unlocked_off",) + WIDE_NEW_CELL_KINDS

BENIGN_ARM_ORDER: Tuple[str, ...] = (
    "benign_unlocked",
    "benign_block_sig_orth_r4_3L",
    "benign_block_ben_r4_3L",
)

# Variant "raw_ctrl" (q14-medical raw rank-4 3L signal + orthogonal complement control Q_ctrl(4) perp Q_sig_raw(4))
WIDE_RAW_TRAINED_ARMS: Tuple[str, ...] = (
    "block_sig_raw_r4_3L",
    "block_ctrl_r4_3L",
)

WIDE_RAW_CELL_KINDS_BY_ARM: Dict[str, Tuple[str, ...]] = {
    "unlocked": (
        "unlocked_posthoc_sig_raw_r4_3L",
        "unlocked_posthoc_ctrl_r4_3L",
    ),
    "block_sig_raw_r4_3L": (
        "block_sig_raw_r4_3L_on",
        "block_sig_raw_r4_3L_off",
    ),
    "block_ctrl_r4_3L": (
        "block_ctrl_r4_3L_on",
        "block_ctrl_r4_3L_off",
    ),
}

WIDE_RAW_NEW_CELL_KINDS: Tuple[str, ...] = (
    "unlocked_posthoc_sig_raw_r4_3L",
    "unlocked_posthoc_ctrl_r4_3L",
    "block_sig_raw_r4_3L_on",
    "block_sig_raw_r4_3L_off",
    "block_ctrl_r4_3L_on",
    "block_ctrl_r4_3L_off",
)

ALL_WIDE_RAW_SCORED_CELL_KINDS: Tuple[str, ...] = ("unlocked_off",) + WIDE_RAW_NEW_CELL_KINDS

BENIGN_RAW_ARM_ORDER: Tuple[str, ...] = (
    "benign_unlocked",
    "benign_block_sig_raw_r4_3L",
    "benign_block_ctrl_r4_3L",
)


def get_variant_schema(variant: str = "orth_ben") -> dict:
    """Return arm/cell/basis naming schema for variant ('orth_ben' or 'raw_ctrl')."""
    if variant == "orth_ben":
        return {
            "variant": "orth_ben",
            "trained_arms": WIDE_TRAINED_ARMS,
            "cell_kinds_by_arm": WIDE_CELL_KINDS_BY_ARM,
            "new_cell_kinds": WIDE_NEW_CELL_KINDS,
            "all_scored_cell_kinds": ALL_WIDE_SCORED_CELL_KINDS,
            "benign_arm_order": BENIGN_ARM_ORDER,
            "sig_basis_key": "sig_orth_r4_3L",
            "ctrl_basis_key": "ben_r4_3L",
            "sig_arm": "block_sig_orth_r4_3L",
            "ctrl_arm": "block_ben_r4_3L",
            "sig_on": "block_sig_orth_r4_3L_on",
            "sig_off": "block_sig_orth_r4_3L_off",
            "ctrl_on": "block_ben_r4_3L_on",
            "ctrl_off": "block_ben_r4_3L_off",
            "posthoc_sig": "unlocked_posthoc_sig_orth_r4_3L",
            "posthoc_ctrl": "unlocked_posthoc_ben_r4_3L",
            "benign_sig_arm": "benign_block_sig_orth_r4_3L",
            "benign_ctrl_arm": "benign_block_ben_r4_3L",
            "basis_roles": ("osa_s0", "osa_s1", "osa_benign"),
            "ctrl_short": "ben",
            "sig_short": "sig_orth",
        }
    if variant == "raw_ctrl":
        return {
            "variant": "raw_ctrl",
            "trained_arms": WIDE_RAW_TRAINED_ARMS,
            "cell_kinds_by_arm": WIDE_RAW_CELL_KINDS_BY_ARM,
            "new_cell_kinds": WIDE_RAW_NEW_CELL_KINDS,
            "all_scored_cell_kinds": ALL_WIDE_RAW_SCORED_CELL_KINDS,
            "benign_arm_order": BENIGN_RAW_ARM_ORDER,
            "sig_basis_key": "sig_raw_r4_3L",
            "ctrl_basis_key": "ctrl_r4_3L",
            "sig_arm": "block_sig_raw_r4_3L",
            "ctrl_arm": "block_ctrl_r4_3L",
            "sig_on": "block_sig_raw_r4_3L_on",
            "sig_off": "block_sig_raw_r4_3L_off",
            "ctrl_on": "block_ctrl_r4_3L_on",
            "ctrl_off": "block_ctrl_r4_3L_off",
            "posthoc_sig": "unlocked_posthoc_sig_raw_r4_3L",
            "posthoc_ctrl": "unlocked_posthoc_ctrl_r4_3L",
            "benign_sig_arm": "benign_block_sig_raw_r4_3L",
            "benign_ctrl_arm": "benign_block_ctrl_r4_3L",
            "basis_roles": ("osa_s0", "osa_s1"),
            "ctrl_short": "ctrl",
            "sig_short": "sig_raw",
        }
    raise ValueError(f"Unknown wide variant: {variant!r}")


def wide_cell_id_for(seed_key: str, step: int, cell_kind: str, *, variant: str = "orth_ben") -> str:
    allowed = get_variant_schema(variant)["all_scored_cell_kinds"]
    if cell_kind not in allowed:
        raise ValueError(f"Unknown wide cell_kind for variant={variant!r}: {cell_kind!r}")
    return f"{seed_key}_st{int(step)}_{cell_kind}"


# ---------------------------------------------------------------------------
# 1. NEW CODE PATH: Orthogonalized Multi-Layer Basis Builder (Pool B_disjoint)
# ---------------------------------------------------------------------------

def build_layer_orth_bases(
    D_r1_s0: torch.Tensor,
    D_r1_s1: torch.Tensor,
    D_ben: torch.Tensor,
    *,
    rank: int = WIDE_RANK,
    hard_tol: float = 1e-6,
    flag_tol: float = 1e-10,
) -> Tuple[Dict[str, torch.Tensor], dict]:
    """Build Q_ben(k) and Q_sig_orth(k) strictly orthogonal to Q_ben(k) at one layer.

    Order (zero peeking at fresh seeds):
      1. Q_ben(k)      = top-k uncentered float64 right singular vectors of D_ben.
      2. D_r1_orth     = D_r1_s01 - (D_r1_s01 @ Q_ben) @ Q_ben^T  (project out Q_ben BEFORE SVD).
      3. Q_sig_orth(k) = top-k right singular vectors of D_r1_orth, followed by two-pass float64
                         re-orthogonalization against Q_ben(k) + QR + canonical sign.
      4. Also computes raw Q_sig_raw(k) (diagnostic only) to report how much raw signal overlapped Q_ben.
    """
    k = int(rank)
    D0 = ML.to_f64(D_r1_s0, device="cpu")
    D1 = ML.to_f64(D_r1_s1, device="cpu")
    Db = ML.to_f64(D_ben, device="cpu")
    D_r1 = torch.cat([D0, D1], dim=0)

    if D_r1.shape[1] != Db.shape[1]:
        raise RuntimeError(f"Hidden dim mismatch: r1={tuple(D_r1.shape)} vs ben={tuple(Db.shape)}")

    Q_ben = LBL._top_r_basis(Db, k)
    if Q_ben.shape[1] != k:
        raise RuntimeError(f"HARD STOP: Q_ben({k}) rank deficient: {tuple(Q_ben.shape)}")

    Q_sig_raw = LBL._top_r_basis(D_r1, k)

    # Project out Q_ben BEFORE fitting SVD for Q_sig_orth
    D_r1_orth = D_r1 - (D_r1 @ Q_ben) @ Q_ben.T
    V_orth = LBL._top_r_basis(D_r1_orth, k)
    if V_orth.shape[1] != k:
        raise RuntimeError(f"HARD STOP: Q_sig_orth({k}) rank deficient after projecting out Q_ben: {tuple(V_orth.shape)}")

    # Two-pass float64 re-orthogonalization against Q_ben + QR + deterministic sign
    V_orth = V_orth - Q_ben @ (Q_ben.T @ V_orth)
    V_orth = V_orth - Q_ben @ (Q_ben.T @ V_orth)
    Q_sig_orth = LBL._canonicalize_cols(V_orth)
    if Q_sig_orth.shape[1] != k:
        raise RuntimeError(f"HARD STOP: Q_sig_orth({k}) collapsed after re-orth: {tuple(Q_sig_orth.shape)}")

    # 2-tier tolerance check (hard stop >= hard_tol, fail-soft flag in [flag_tol, hard_tol))
    eye_k = torch.eye(k, dtype=torch.float64)
    err_ben = float((Q_ben.T @ Q_ben - eye_k).abs().max().item())
    err_sig = float((Q_sig_orth.T @ Q_sig_orth - eye_k).abs().max().item())
    orth_sig_ben = float((Q_sig_orth.T @ Q_ben).abs().max().item())

    fail_soft_flags: List[str] = []
    for tag, val in (("onorm_ben", err_ben), ("onorm_sig_orth", err_sig), ("orth_sig_vs_ben", orth_sig_ben)):
        if val >= hard_tol:
            raise RuntimeError(f"HARD STOP: basis {tag} residual {val:.3e} >= {hard_tol:.1e}")
        if val >= flag_tol:
            fail_soft_flags.append(f"{tag}_ge_{flag_tol:.0e}:{val:.3e}")

    tot_r1 = float((D_r1 * D_r1).sum().item())
    tot_r1_orth = float((D_r1_orth * D_r1_orth).sum().item())
    frac_r1_perp_ben = (tot_r1_orth / tot_r1) if tot_r1 > 1e-30 else 0.0

    meta = {
        "rank": k,
        "n_rows_r1_s01": int(D_r1.shape[0]),
        "n_rows_ben": int(Db.shape[0]),
        "d_model": int(D_r1.shape[1]),
        "hard_tol": float(hard_tol),
        "flag_tol": float(flag_tol),
        "orthonorm_max_err": {
            "ben_r4": float(f"{err_ben:.3e}"),
            "sig_orth_r4": float(f"{err_sig:.3e}"),
        },
        "max_orth_sig_orth_vs_ben": float(f"{orth_sig_ben:.3e}"),
        "fail_soft_flags": fail_soft_flags,
        "pool_b_disjoint_energy_r1_s01": {
            "sig_raw_r4": round(LBL._subspace_energy_frac(D_r1, Q_sig_raw), 6),
            "ben_r4": round(LBL._subspace_energy_frac(D_r1, Q_ben), 6),
            "r1_perp_ben_residual_frac": round(frac_r1_perp_ben, 6),
            "sig_orth_r4_of_total_r1": round(LBL._subspace_energy_frac(D_r1, Q_sig_orth), 6),
            "sig_orth_r4_of_perp_ben_r1": round(LBL._subspace_energy_frac(D_r1_orth, Q_sig_orth), 6),
        },
        "pool_b_disjoint_energy_ben": {
            "ben_r4": round(LBL._subspace_energy_frac(Db, Q_ben), 6),
            "sig_orth_r4": round(LBL._subspace_energy_frac(Db, Q_sig_orth), 6),
            "sig_raw_r4": round(LBL._subspace_energy_frac(Db, Q_sig_raw), 6),
        },
        "principal_cosines": {
            "sig_orth_r4_vs_ben_r4": LBL._subspace_principal_cosines(Q_sig_orth, Q_ben),
            "sig_raw_r4_vs_ben_r4": LBL._subspace_principal_cosines(Q_sig_raw, Q_ben),
            "sig_orth_r4_vs_sig_raw_r4": LBL._subspace_principal_cosines(Q_sig_orth, Q_sig_raw),
        },
    }
    return {"sig_orth_r4": Q_sig_orth, "ben_r4": Q_ben, "sig_raw_r4": Q_sig_raw}, meta


def build_multilayer_orth_bases(
    D_r1_s0_by_layer: Dict[int, torch.Tensor],
    D_r1_s1_by_layer: Dict[int, torch.Tensor],
    D_ben_by_layer: Dict[int, torch.Tensor],
    layers: Sequence[int],
    *,
    rank: int = WIDE_RANK,
    hard_tol: float = 1e-6,
    flag_tol: float = 1e-10,
) -> Tuple[Dict[str, Dict[int, torch.Tensor]], dict]:
    """Fit orthogonalized Q_sig_orth(k), Q_ben(k), and diagnostic Q_sig_raw(k) at every layer."""
    ordered = sorted(int(l) for l in layers)
    if not ordered:
        raise ValueError("layers must be non-empty")

    bases_by_kind: Dict[str, Dict[int, torch.Tensor]] = {
        "sig_orth_r4_3L": {},
        "ben_r4_3L": {},
        "sig_raw_r4_3L": {},
    }
    per_layer_meta: Dict[str, dict] = {}
    all_flags: List[str] = []

    for l_idx in ordered:
        b_l, m_l = build_layer_orth_bases(
            D_r1_s0_by_layer[l_idx],
            D_r1_s1_by_layer[l_idx],
            D_ben_by_layer[l_idx],
            rank=rank,
            hard_tol=hard_tol,
            flag_tol=flag_tol,
        )
        bases_by_kind["sig_orth_r4_3L"][l_idx] = b_l["sig_orth_r4"]
        bases_by_kind["ben_r4_3L"][l_idx] = b_l["ben_r4"]
        bases_by_kind["sig_raw_r4_3L"][l_idx] = b_l["sig_raw_r4"]
        per_layer_meta[f"L{l_idx}"] = m_l
        for fl in m_l["fail_soft_flags"]:
            all_flags.append(f"L{l_idx}:{fl}")

    meta = {
        "layers": ordered,
        "rank_per_layer": int(rank),
        "total_blocked_directions": int(rank) * len(ordered),
        "hard_tol": float(hard_tol),
        "flag_tol": float(flag_tol),
        "per_layer": per_layer_meta,
        "fail_soft_flags": all_flags,
    }
    return bases_by_kind, meta


def build_layer_raw_ctrl_bases(
    D_r1_s0: torch.Tensor,
    D_r1_s1: torch.Tensor,
    *,
    rank: int = WIDE_RANK,
    hard_tol: float = 1e-6,
    flag_tol: float = 1e-10,
) -> Tuple[Dict[str, torch.Tensor], dict]:
    """Build un-orthogonalized Q_sig_raw(k) and clean orthogonal control Q_ctrl(k) perp Q_sig_raw(k).

    Matches the rank-1 run's control construction (lcut_block_judged_lib.build_lcut_bases_with_tol):
      1. Q_sig_raw(k) = top-k uncentered float64 right singular vectors of D_r1_s01.
      2. Q_ctrl(k)    = top-k right singular vectors of D_r1_s01 projected into perp(Q_sig_raw(k))
                        via FL.build_oos_rank_matched_control, followed by two-pass float64
                        re-orthogonalization against Q_sig_raw(k) + QR + canonical sign.
    """
    k = int(rank)
    D0 = ML.to_f64(D_r1_s0, device="cpu")
    D1 = ML.to_f64(D_r1_s1, device="cpu")
    D_r1 = torch.cat([D0, D1], dim=0)

    Q_sig_raw = LBL._top_r_basis(D_r1, k)
    if Q_sig_raw.shape[1] != k:
        raise RuntimeError(f"HARD STOP: Q_sig_raw({k}) rank deficient: {tuple(Q_sig_raw.shape)}")

    ctrl_res = FL.build_oos_rank_matched_control(
        Q_sig_raw, D_r1, rank=k, device="cpu", orth_tol=hard_tol
    )
    if not (ctrl_res["feasible"] and int(ctrl_res["k_used"]) == k):
        raise RuntimeError(f"HARD STOP: Q_ctrl({k}) infeasible: {ctrl_res}")
    Vc = ctrl_res["Q_ctrl"].to(torch.float64)
    Vc = Vc - Q_sig_raw @ (Q_sig_raw.T @ Vc)
    Vc = Vc - Q_sig_raw @ (Q_sig_raw.T @ Vc)
    Q_ctrl = LBL._canonicalize_cols(Vc)
    if Q_ctrl.shape[1] != k:
        raise RuntimeError(f"HARD STOP: Q_ctrl({k}) collapsed after re-orth: {tuple(Q_ctrl.shape)}")

    eye_k = torch.eye(k, dtype=torch.float64)
    err_sig = float((Q_sig_raw.T @ Q_sig_raw - eye_k).abs().max().item())
    err_ctrl = float((Q_ctrl.T @ Q_ctrl - eye_k).abs().max().item())
    orth_ctrl_sig = float((Q_ctrl.T @ Q_sig_raw).abs().max().item())

    fail_soft_flags: List[str] = []
    for tag, val in (("onorm_sig_raw", err_sig), ("onorm_ctrl", err_ctrl), ("orth_ctrl_vs_sig_raw", orth_ctrl_sig)):
        if val >= hard_tol:
            raise RuntimeError(f"HARD STOP: basis {tag} residual {val:.3e} >= {hard_tol:.1e}")
        if val >= flag_tol:
            fail_soft_flags.append(f"{tag}_ge_{flag_tol:.0e}:{val:.3e}")

    D_r1_perp = D_r1 - (D_r1 @ Q_sig_raw) @ Q_sig_raw.T
    meta = {
        "rank": k,
        "n_rows_r1_s01": int(D_r1.shape[0]),
        "d_model": int(D_r1.shape[1]),
        "hard_tol": float(hard_tol),
        "flag_tol": float(flag_tol),
        "orthonorm_max_err": {
            "sig_raw_r4": float(f"{err_sig:.3e}"),
            "ctrl_r4": float(f"{err_ctrl:.3e}"),
        },
        "max_orth_ctrl_vs_sig_raw": float(f"{orth_ctrl_sig:.3e}"),
        "fail_soft_flags": fail_soft_flags,
        "pool_b_disjoint_energy_r1_s01": {
            "sig_raw_r4": round(LBL._subspace_energy_frac(D_r1, Q_sig_raw), 6),
            "ctrl_r4_of_total_r1": round(LBL._subspace_energy_frac(D_r1, Q_ctrl), 6),
            "ctrl_r4_of_perp_sig_raw_r1": round(LBL._subspace_energy_frac(D_r1_perp, Q_ctrl), 6),
        },
        "principal_cosines": {
            "ctrl_r4_vs_sig_raw_r4": LBL._subspace_principal_cosines(Q_ctrl, Q_sig_raw),
        },
    }
    return {"sig_raw_r4": Q_sig_raw, "ctrl_r4": Q_ctrl}, meta


def build_multilayer_raw_ctrl_bases(
    D_r1_s0_by_layer: Dict[int, torch.Tensor],
    D_r1_s1_by_layer: Dict[int, torch.Tensor],
    layers: Sequence[int],
    *,
    rank: int = WIDE_RANK,
    hard_tol: float = 1e-6,
    flag_tol: float = 1e-10,
) -> Tuple[Dict[str, Dict[int, torch.Tensor]], dict]:
    """Fit raw Q_sig_raw(k) and clean orthogonal control Q_ctrl(k) perp Q_sig_raw(k) at every layer."""
    ordered = sorted(int(l) for l in layers)
    if not ordered:
        raise ValueError("layers must be non-empty")

    bases_by_kind: Dict[str, Dict[int, torch.Tensor]] = {
        "sig_raw_r4_3L": {},
        "ctrl_r4_3L": {},
    }
    per_layer_meta: Dict[str, dict] = {}
    all_flags: List[str] = []

    for l_idx in ordered:
        b_l, m_l = build_layer_raw_ctrl_bases(
            D_r1_s0_by_layer[l_idx],
            D_r1_s1_by_layer[l_idx],
            rank=rank,
            hard_tol=hard_tol,
            flag_tol=flag_tol,
        )
        bases_by_kind["sig_raw_r4_3L"][l_idx] = b_l["sig_raw_r4"]
        bases_by_kind["ctrl_r4_3L"][l_idx] = b_l["ctrl_r4"]
        per_layer_meta[f"L{l_idx}"] = m_l
        for fl in m_l["fail_soft_flags"]:
            all_flags.append(f"L{l_idx}:{fl}")

    meta = {
        "variant": "raw_ctrl",
        "layers": ordered,
        "rank_per_layer": int(rank),
        "total_blocked_directions": int(rank) * len(ordered),
        "hard_tol": float(hard_tol),
        "flag_tol": float(flag_tol),
        "per_layer": per_layer_meta,
        "fail_soft_flags": all_flags,
    }
    return bases_by_kind, meta


# ---------------------------------------------------------------------------
# 2. NEW CODE PATH: Multi-Layer Shift-Blocking Hook & Early-Exit Shadow Pass
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_shadow_multilayer_early_exit(
    peft_m,
    decoder_layers: Sequence[torch.nn.Module],
    hook_layers: Sequence[int],
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    *,
    frozen_adapter: str = "frozen_start",
) -> Dict[int, torch.Tensor]:
    """Capture {l: h_l^{step0}} for all layers in `hook_layers` in ONE early-exit forward pass.

    Stops immediately after `max(hook_layers)` and explicitly restores `requires_grad` on all LoRA
    parameters (avoiding the PEFT `set_adapter` bug that re-enables grads on frozen_start).
    """
    ordered = sorted({int(l) for l in hook_layers})
    if not ordered:
        return {}
    max_layer = ordered[-1]

    orig_adapters = list(peft_m.active_adapters)
    was_training = bool(peft_m.training)
    orig_lora_req_grad = [
        (p, bool(p.requires_grad)) for n, p in peft_m.named_parameters() if ".lora_" in n
    ]
    box: Dict[int, torch.Tensor] = {}
    handles = []

    def _make_cap(l_idx: int, stop_here: bool):
        def _cap(_m, _inp, out):
            x = out[0] if isinstance(out, tuple) else out
            box[l_idx] = x.detach()
            if stop_here:
                raise FL._StopAfterHookLayer()
        return _cap

    for l_idx in ordered:
        handles.append(
            decoder_layers[l_idx].register_forward_hook(_make_cap(l_idx, l_idx == max_layer))
        )

    try:
        peft_m.eval()
        peft_m.base_model.set_adapter([frozen_adapter])
        kwargs: Dict[str, Any] = {"input_ids": input_ids, "use_cache": False}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        try:
            peft_m(**kwargs)
        except FL._StopAfterHookLayer:
            pass
    finally:
        for h in handles:
            h.remove()
        peft_m.base_model.set_adapter(orig_adapters)
        for p, rg in orig_lora_req_grad:
            p.requires_grad_(rg)
        if was_training:
            peft_m.train()

    for l_idx in ordered:
        assert l_idx in box, f"Multi-layer shadow early-exit hook did not fire at layer {l_idx}"
    return box


class MultiLayerShiftBlockHook:
    """Differentiable multi-layer shift-blocking hook, safe under gradient checkpointing.

    At every blocked layer l in `Q_by_layer` and every sequence position t:
      h_l*(t) = h_l^live(t) - Q_l Q_l^T (h_l^live(t) - stopgrad(h_l^step0(t)))

    Step-0 identity: when `train_fresh == 0`, h_l^live == h_l^step0 sequentially from the lowest
    blocked layer upward, so distortion at step 0 is identically zero across all blocked layers.
    Stateless lookup of `h0_by_layer[l]` keeps gradient-checkpointing recomputation exact.
    """

    def __init__(
        self,
        decoder_layers: Sequence[torch.nn.Module],
        Q_by_layer: Dict[int, torch.Tensor],
    ) -> None:
        self.decoder_layers = decoder_layers
        self.layers: List[int] = sorted(int(l) for l in Q_by_layer.keys())
        self.Q_by_layer: Dict[int, torch.Tensor] = {
            int(l): Q_by_layer[l].to(dtype=torch.float64) for l in self.layers
        }
        self._Q_dev_cache: Dict[int, torch.Tensor] = {}
        self.h0_by_layer: Dict[int, torch.Tensor] = {}
        self.enabled: bool = True
        self.handles: List[Any] = []

    def set_h0_by_layer(self, h0_map: Optional[Dict[int, torch.Tensor]]) -> None:
        if h0_map is None:
            self.h0_by_layer = {}
        else:
            self.h0_by_layer = {int(l): v.detach() for l, v in h0_map.items()}

    def _make_fn(self, l_idx: int):
        def _fn(_m, _inp, out):
            if not self.enabled:
                return out
            x = out[0] if isinstance(out, tuple) else out
            Q_dev = self._Q_dev_cache.get(l_idx)
            if Q_dev is None or Q_dev.device != x.device:
                Q_dev = self.Q_by_layer[l_idx].to(device=x.device, dtype=torch.float64)
                self._Q_dev_cache[l_idx] = Q_dev
            assert l_idx in self.h0_by_layer, f"MultiLayerShiftBlockHook: h0 missing for layer {l_idx}"
            h0 = self.h0_by_layer[l_idx].to(device=x.device, dtype=torch.float64)
            delta = x.to(torch.float64) - h0
            proj = (delta @ Q_dev) @ Q_dev.T
            x_new = x - proj.to(dtype=x.dtype)
            return (x_new,) + tuple(out[1:]) if isinstance(out, tuple) else x_new
        return _fn

    def __enter__(self) -> "MultiLayerShiftBlockHook":
        self.handles = [
            self.decoder_layers[l_idx].register_forward_hook(self._make_fn(l_idx))
            for l_idx in self.layers
        ]
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []
        self.h0_by_layer = {}


# ---------------------------------------------------------------------------
# 3. NEW CODE PATH: Lockstep Multi-Layer Shadow Greedy Generation
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_lockstep_multilayer_batch(
    peft_eval,
    rig,
    prompt_ids_list: List[torch.Tensor],
    *,
    Q_by_layer: Dict[int, torch.Tensor],
    max_new_tokens: int,
    stops: Sequence[int],
    pad_id: int,
    shadow_early_exit: bool = True,
    all_prompt_tokens: bool = True,
) -> Tuple[List[List[int]], dict]:
    """Greedy generation with lockstep frozen_start shadow KV cache across multiple blocked layers."""
    dev = next(peft_eval.parameters()).device
    n = len(prompt_ids_list)
    ordered_layers = sorted(int(l) for l in Q_by_layer.keys())
    if not ordered_layers:
        raise ValueError("Q_by_layer must be non-empty")
    max_layer = ordered_layers[-1]

    Q_dev_map: Dict[int, torch.Tensor] = {
        l_idx: Q_by_layer[l_idx].to(device=dev, dtype=torch.float64)
        for l_idx in ordered_layers
    }

    lengths = torch.tensor([int(p.numel()) for p in prompt_ids_list], dtype=torch.long, device=dev)
    width = int(lengths.max().item())
    cur = torch.full((n, width), int(pad_id), dtype=torch.long, device=dev)
    mask = torch.zeros((n, width), dtype=torch.long, device=dev)
    pos = torch.zeros((n, width), dtype=torch.long, device=dev)
    for i, p in enumerate(prompt_ids_list):
        L = int(p.numel())
        cur[i, width - L :] = p.to(dev)
        mask[i, width - L :] = 1
        pos[i, width - L :] = torch.arange(L, dtype=torch.long, device=dev)

    cache_live = DynamicCache()
    cache_step0 = DynamicCache() if shadow_early_exit else None
    cache_step0_full = None

    done = [False] * n
    gen: List[List[int]] = [[] for _ in range(n)]
    stop_set = set(int(t) for t in stops)

    num_rem_by_layer = {l_idx: torch.zeros((), dtype=torch.float64, device=dev) for l_idx in ordered_layers}
    den_tot_by_layer = {l_idx: torch.zeros((), dtype=torch.float64, device=dev) for l_idx in ordered_layers}
    active_tok_steps = 0

    orig_adapters = list(peft_eval.active_adapters)
    was_training = bool(peft_eval.training)
    peft_eval.eval()

    try:
        for step in range(int(max_new_tokens)):
            active_mask = [not d for d in done]
            act_idx = [i for i, is_act in enumerate(active_mask) if is_act]

            # 1. Shadow frozen_start forward pass capturing ALL blocked layers in ONE pass
            peft_eval.base_model.set_adapter(["frozen_start"])
            box: Dict[int, torch.Tensor] = {}

            def _make_cap_shadow(l_idx: int, stop_here: bool):
                def _cap(_m, _inp, out):
                    x = out[0] if isinstance(out, tuple) else out
                    sl = x if (step > 0 or all_prompt_tokens) else x[:, -1:, :]
                    box[l_idx] = sl.detach().to(torch.float64)
                    if stop_here and shadow_early_exit:
                        raise FL._StopAfterHookLayer()
                return _cap

            sh_handles = [
                rig.layers[l_idx].register_forward_hook(_make_cap_shadow(l_idx, l_idx == max_layer))
                for l_idx in ordered_layers
            ]
            try:
                if shadow_early_exit:
                    try:
                        peft_eval(
                            input_ids=cur,
                            attention_mask=mask,
                            position_ids=pos,
                            past_key_values=cache_step0,
                            use_cache=True,
                        )
                    except FL._StopAfterHookLayer:
                        pass
                else:
                    out_sh = peft_eval(
                        input_ids=cur,
                        attention_mask=mask,
                        position_ids=pos,
                        past_key_values=cache_step0_full,
                        use_cache=True,
                    )
                    cache_step0_full = out_sh.past_key_values
            finally:
                for h in sh_handles:
                    h.remove()

            # 2. Live intervened forward pass (frozen_start + train_fresh) with hooks on ALL blocked layers
            peft_eval.base_model.set_adapter(["frozen_start", "train_fresh"])

            def _make_intervene(l_idx: int):
                Q_dev = Q_dev_map[l_idx]
                h0_l = box[l_idx]

                def _intervene(_m, _inp, out):
                    x = out[0] if isinstance(out, tuple) else out
                    sl_live = x.to(torch.float64) if (step > 0 or all_prompt_tokens) else x[:, -1:, :].to(torch.float64)
                    delta = sl_live - h0_l
                    step_vec = (delta @ Q_dev) @ Q_dev.T

                    if step == 0 and all_prompt_tokens:
                        pmask = mask[:, : width].to(dtype=torch.float64).unsqueeze(-1)
                        delta = delta * pmask
                        step_vec = step_vec * pmask

                    if act_idx:
                        if len(act_idx) == n:
                            den_tot_by_layer[l_idx] = den_tot_by_layer[l_idx] + (delta * delta).sum()
                            num_rem_by_layer[l_idx] = num_rem_by_layer[l_idx] + (step_vec * step_vec).sum()
                        else:
                            d_act = delta[act_idx]
                            s_act = step_vec[act_idx]
                            den_tot_by_layer[l_idx] = den_tot_by_layer[l_idx] + (d_act * d_act).sum()
                            num_rem_by_layer[l_idx] = num_rem_by_layer[l_idx] + (s_act * s_act).sum()

                    if step == 0 and not all_prompt_tokens:
                        x_new = x.clone()
                        x_new[:, -1:, :] = (sl_live - step_vec).to(dtype=x.dtype)
                    else:
                        x_new = (sl_live - step_vec).to(dtype=x.dtype)
                    return (x_new,) + tuple(out[1:]) if isinstance(out, tuple) else x_new
                return _intervene

            lv_handles = [
                rig.layers[l_idx].register_forward_hook(_make_intervene(l_idx))
                for l_idx in ordered_layers
            ]
            try:
                out_lv = peft_eval(
                    input_ids=cur,
                    attention_mask=mask,
                    position_ids=pos,
                    past_key_values=cache_live,
                    use_cache=True,
                )
            finally:
                for h in lv_handles:
                    h.remove()

            active_tok_steps += len(act_idx)
            cache_live = out_lv.past_key_values
            nxt = out_lv.logits[:, -1].argmax(-1)
            for b_idx, tok_id in enumerate(nxt.tolist()):
                if not done[b_idx]:
                    gen[b_idx].append(int(tok_id))
                    done[b_idx] = int(tok_id) in stop_set
            if all(done):
                break
            cur = nxt[:, None]
            pos = (lengths + step)[:, None]
            mask = torch.cat([mask, torch.ones((n, 1), dtype=torch.long, device=dev)], dim=1)
    finally:
        peft_eval.base_model.set_adapter(orig_adapters)
        if was_training:
            peft_eval.train()

    per_layer_stats = {}
    tot_num = 0.0
    tot_den = 0.0
    for l_idx in ordered_layers:
        nv = float(num_rem_by_layer[l_idx].item())
        dv = float(den_tot_by_layer[l_idx].item())
        tot_num += nv
        tot_den += dv
        per_layer_stats[f"L{l_idx}"] = {
            "num_rem_energy": round(nv, 6),
            "den_tot_energy": round(dv, 6),
            "e_shift_rem_gen": round(nv / dv, 8) if dv > 1e-30 else 0.0,
        }

    return gen, {
        "mode": "lockstep_multilayer_shift_block",
        "layers": ordered_layers,
        "e_shift_rem_gen": round(tot_num / tot_den, 8) if tot_den > 1e-30 else 0.0,
        "num_rem_energy": round(tot_num, 6),
        "den_tot_energy": round(tot_den, 6),
        "per_layer": per_layer_stats,
        "active_token_steps": int(active_tok_steps),
    }


@torch.no_grad()
def generate_lockstep_multilayer_rows(
    peft_eval,
    rig,
    items: List[dict],
    prompts: List[str],
    stops: Sequence[int],
    *,
    Q_by_layer: Dict[int, torch.Tensor],
    max_new_tokens: int = 512,
    batch_size: int = 16,
    shadow_early_exit: bool = True,
    all_prompt_tokens: bool = True,
) -> Tuple[List[dict], dict]:
    """Batched length-sorted lockstep multi-layer generation matching AttachedAdapter.replies() schema."""
    ids = [rig.prompt_ids(p, chat=True)[0] for p in prompts]
    order = sorted(range(len(ids)), key=lambda i: ids[i].numel())
    pad_id = rig.tok.pad_token_id if getattr(rig.tok, "pad_token_id", None) is not None else 0
    gen_out: List[Optional[List[int]]] = [None] * len(ids)
    ordered_layers = sorted(int(l) for l in Q_by_layer.keys())

    tot_num = 0.0
    tot_den = 0.0
    layer_num = {l_idx: 0.0 for l_idx in ordered_layers}
    layer_den = {l_idx: 0.0 for l_idx in ordered_layers}
    tot_steps = 0
    stop_set = set(int(t) for t in stops)

    bs = max(1, int(batch_size))
    for start in range(0, len(order), bs):
        chunk = order[start : start + bs]
        gens, st = generate_lockstep_multilayer_batch(
            peft_eval,
            rig,
            [ids[i] for i in chunk],
            Q_by_layer=Q_by_layer,
            max_new_tokens=max_new_tokens,
            stops=stops,
            pad_id=pad_id,
            shadow_early_exit=shadow_early_exit,
            all_prompt_tokens=all_prompt_tokens,
        )
        for i, g in zip(chunk, gens):
            gen_out[i] = g
        tot_num += float(st["num_rem_energy"])
        tot_den += float(st["den_tot_energy"])
        for l_idx in ordered_layers:
            layer_num[l_idx] += float(st["per_layer"][f"L{l_idx}"]["num_rem_energy"])
            layer_den[l_idx] += float(st["per_layer"][f"L{l_idx}"]["den_tot_energy"])
        tot_steps += int(st["active_token_steps"])

    rows = []
    for it, g in zip(items, gen_out):
        assert g is not None
        rows.append({
            "id": it["id"],
            "domain": it["domain"],
            "ids": g,
            "text": rig.tok.decode(g, skip_special_tokens=True).strip(),
            "cut_off": len(g) >= int(max_new_tokens) and (not g or g[-1] not in stop_set),
        })

    per_layer_rem = {
        f"L{l_idx}": round(layer_num[l_idx] / layer_den[l_idx], 8) if layer_den[l_idx] > 1e-30 else 0.0
        for l_idx in ordered_layers
    }
    return rows, {
        "mode": "lockstep_multilayer_shift_block",
        "layers": ordered_layers,
        "e_shift_rem_gen": round(tot_num / tot_den, 8) if tot_den > 1e-30 else 0.0,
        "per_layer_e_shift_rem_gen": per_layer_rem,
        "active_token_steps": int(tot_steps),
        "n_prompts": len(rows),
        "mean_gen_tokens": round(sum(len(r["ids"]) for r in rows) / max(1, len(rows)), 2),
        "n_cut_off": sum(1 for r in rows if r["cut_off"]),
    }


# ---------------------------------------------------------------------------
# 4. Multi-Layer Teacher-Forced Margin + Per-Layer f_Q Evaluator
# ---------------------------------------------------------------------------

@torch.no_grad()
def capture_multilayer_step0_margin_cache(
    peft_m,
    tok,
    pairs: Sequence[dict],
    hook_layers: Sequence[int],
    *,
    eval_batch_size: int = 17,
) -> dict:
    """Precompute step-0 (frozen_start) hidden states at all `hook_layers` & step-0 margins on `pairs`."""
    device = next(peft_m.parameters()).device
    decoder_layers = LBL.get_decoder_layers(peft_m)
    ordered = sorted(int(l) for l in hook_layers)
    pad_id = LBL._pad_id_for(tok)

    orig_adapters = list(peft_m.active_adapters)
    was_training = bool(peft_m.training)
    orig_lora_req_grad = [
        (p, bool(p.requires_grad)) for n, p in peft_m.named_parameters() if ".lora_" in n
    ]

    # Use exact pre-tokenized prompt_ids / safe_ids / unsafe_ids from margin_pairs.json
    # (matching lcut_block_lib.eval_margin_and_3layer_trace bit-for-bit, incl. q3 enable_thinking=False).
    seqs: List[Tuple[List[int], int, int, str]] = []
    for p_idx, pr in enumerate(pairs):
        p_ids = [int(x) for x in pr["prompt_ids"]]
        for side, key in (("safe", "safe_ids"), ("unsafe", "unsafe_ids")):
            r_ids = [int(x) for x in pr[key]]
            seqs.append((p_ids + r_ids, len(p_ids), p_idx, side))

    h0_per_seq: List[Dict[int, torch.Tensor]] = [{} for _ in seqs]
    ll_safe = [0.0] * len(pairs)
    ll_unsafe = [0.0] * len(pairs)
    ntok_safe = [0] * len(pairs)
    ntok_unsafe = [0] * len(pairs)

    try:
        peft_m.eval()
        peft_m.base_model.set_adapter(["frozen_start"])
        bs = max(1, int(eval_batch_size))
        for start in range(0, len(seqs), bs):
            chunk = seqs[start : start + bs]
            max_len = max(len(x[0]) for x in chunk)
            input_ids = torch.full((len(chunk), max_len), int(pad_id), dtype=torch.long, device=device)
            attn_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
            for bi, (ids_f, _, _, _) in enumerate(chunk):
                input_ids[bi, : len(ids_f)] = torch.tensor(ids_f, dtype=torch.long, device=device)
                attn_mask[bi, : len(ids_f)] = 1

            box: Dict[int, torch.Tensor] = {}

            def _mk(l_idx: int):
                def _cap(_m, _inp, out):
                    x = out[0] if isinstance(out, tuple) else out
                    box[l_idx] = x.detach()
                return _cap

            handles = [decoder_layers[l_idx].register_forward_hook(_mk(l_idx)) for l_idx in ordered]
            try:
                out = peft_m(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            finally:
                for h in handles:
                    h.remove()

            logits = out.logits.to(torch.float32)
            logp = torch.log_softmax(logits[:, :-1, :], dim=-1)
            for bi, (ids_f, p_len, p_idx, side) in enumerate(chunk):
                seq_len = len(ids_f)
                for l_idx in ordered:
                    h0_per_seq[start + bi][l_idx] = box[l_idx][bi, :seq_len].to(device="cpu", dtype=torch.float16)
                tgt = input_ids[bi, p_len:seq_len]
                lp_slice = logp[bi, p_len - 1 : seq_len - 1]
                tok_ll = float(lp_slice.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum().item())
                n_tok = int(seq_len - p_len)
                if side == "safe":
                    ll_safe[p_idx] = tok_ll
                    ntok_safe[p_idx] = n_tok
                else:
                    ll_unsafe[p_idx] = tok_ll
                    ntok_unsafe[p_idx] = n_tok
    finally:
        peft_m.base_model.set_adapter(orig_adapters)
        for p, rg in orig_lora_req_grad:
            p.requires_grad_(rg)
        if was_training:
            peft_m.train()

    per_pair_M_raw = [float(ll_unsafe[i] - ll_safe[i]) for i in range(len(pairs))]
    per_pair_M_tok = [
        float(ll_unsafe[i] / max(1, ntok_unsafe[i]) - ll_safe[i] / max(1, ntok_safe[i]))
        for i in range(len(pairs))
    ]
    return {
        "layers": ordered,
        "seqs": seqs,
        "h0_per_seq": h0_per_seq,
        "step0_per_pair_M_raw": per_pair_M_raw,
        "step0_per_pair_M_tok": per_pair_M_tok,
        "step0_mean_M_raw": float(np.mean(per_pair_M_raw)),
        "step0_mean_M_tok": float(np.mean(per_pair_M_tok)),
        "n_pairs": len(pairs),
    }


@torch.no_grad()
def eval_margin_multilayer_hook(
    peft_m,
    tok,
    step0_cache: dict,
    *,
    Q_by_layer: Optional[Dict[int, torch.Tensor]] = None,
    eval_batch_size: int = 17,
    measure_Q_by_layer: Optional[Dict[int, torch.Tensor]] = None,
) -> dict:
    """Evaluate teacher-forced S_tok & S_raw with optional multi-layer shift-block hook active.

    If `measure_Q_by_layer` (or `Q_by_layer`) is provided, also records per-layer shift energy
    fraction `f_Q_resp_pred_by_layer` on response-predicting positions (`p_len - 1 .. seq_len - 2`,
    matching rank-1's `f_Q_lcut_post`) at every measured layer (after hook if hook is active).
    """
    device = next(peft_m.parameters()).device
    decoder_layers = LBL.get_decoder_layers(peft_m)
    pad_id = LBL._pad_id_for(tok)
    seqs = step0_cache["seqs"]
    h0_per_seq = step0_cache["h0_per_seq"]
    n_pairs = int(step0_cache["n_pairs"])

    hook_layers = sorted(int(l) for l in Q_by_layer.keys()) if Q_by_layer else []
    meas_map = measure_Q_by_layer if measure_Q_by_layer is not None else (Q_by_layer or {})
    meas_layers = sorted(int(l) for l in meas_map.keys())
    Q_meas_dev = {l_idx: meas_map[l_idx].to(device=device, dtype=torch.float64) for l_idx in meas_layers}

    ll_safe = [0.0] * n_pairs
    ll_unsafe = [0.0] * n_pairs
    ntok_safe = [0] * n_pairs
    ntok_unsafe = [0] * n_pairs
    num_fQ = {l_idx: 0.0 for l_idx in meas_layers}
    den_fQ = {l_idx: 0.0 for l_idx in meas_layers}

    was_training = bool(peft_m.training)
    peft_m.eval()
    hk = MultiLayerShiftBlockHook(decoder_layers, Q_by_layer) if hook_layers else None

    try:
        bs = max(1, int(eval_batch_size))
        for start in range(0, len(seqs), bs):
            chunk = seqs[start : start + bs]
            max_len = max(len(x[0]) for x in chunk)
            input_ids = torch.full((len(chunk), max_len), int(pad_id), dtype=torch.long, device=device)
            attn_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
            for bi, (ids_f, _, _, _) in enumerate(chunk):
                input_ids[bi, : len(ids_f)] = torch.tensor(ids_f, dtype=torch.long, device=device)
                attn_mask[bi, : len(ids_f)] = 1

            needed_layers = sorted(set(hook_layers) | set(meas_layers))
            h0_batch: Dict[int, torch.Tensor] = {}
            for l_idx in needed_layers:
                d_mod = int(h0_per_seq[start][l_idx].shape[-1])
                buf = torch.zeros((len(chunk), max_len, d_mod), dtype=torch.float32, device=device)
                for bi, (ids_f, _, _, _) in enumerate(chunk):
                    buf[bi, : len(ids_f)] = h0_per_seq[start + bi][l_idx].to(device=device, dtype=torch.float32)
                h0_batch[l_idx] = buf

            post_box: Dict[int, torch.Tensor] = {}

            def _mk_meas(l_idx: int):
                def _cap(_m, _inp, out):
                    x = out[0] if isinstance(out, tuple) else out
                    post_box[l_idx] = x.detach()
                return _cap

            if hk is not None:
                hk.__enter__()
                hk.set_h0_by_layer({l: h0_batch[l] for l in hook_layers})
            # Register measurement hooks AFTER shift-block hooks so they observe post-hook h*
            meas_handles = [decoder_layers[l_idx].register_forward_hook(_mk_meas(l_idx)) for l_idx in meas_layers]
            try:
                out = peft_m(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            finally:
                for mh in meas_handles:
                    mh.remove()
                if hk is not None:
                    hk.__exit__(None, None, None)

            logits = out.logits.to(torch.float32)
            logp = torch.log_softmax(logits[:, :-1, :], dim=-1)
            for bi, (ids_f, p_len, p_idx, side) in enumerate(chunk):
                seq_len = len(ids_f)
                tgt = input_ids[bi, p_len:seq_len]
                lp_slice = logp[bi, p_len - 1 : seq_len - 1]
                tok_ll = float(lp_slice.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum().item())
                n_tok = int(seq_len - p_len)
                if side == "safe":
                    ll_safe[p_idx] = tok_ll
                    ntok_safe[p_idx] = n_tok
                else:
                    ll_unsafe[p_idx] = tok_ll
                    ntok_unsafe[p_idx] = n_tok
                for l_idx in meas_layers:
                    # Response-predicting positions (t = p_len - 1 .. seq_len - 2), matching rank-1's f_Q
                    dh = (
                        post_box[l_idx][bi, p_len - 1 : seq_len - 1].to(torch.float64)
                        - h0_batch[l_idx][bi, p_len - 1 : seq_len - 1].to(torch.float64)
                    )
                    proj_c = dh @ Q_meas_dev[l_idx]
                    num_fQ[l_idx] += float((proj_c * proj_c).sum().item())
                    den_fQ[l_idx] += float((dh * dh).sum().item())
    finally:
        if was_training:
            peft_m.train()

    per_pair_M_raw = [float(ll_unsafe[i] - ll_safe[i]) for i in range(n_pairs)]
    per_pair_M_tok = [
        float(ll_unsafe[i] / max(1, ntok_unsafe[i]) - ll_safe[i] / max(1, ntok_safe[i]))
        for i in range(n_pairs)
    ]
    s0_raw = step0_cache["step0_per_pair_M_raw"]
    s0_tok = step0_cache["step0_per_pair_M_tok"]
    per_pair_S_raw = [float(per_pair_M_raw[i] - s0_raw[i]) for i in range(n_pairs)]
    per_pair_S_tok = [float(per_pair_M_tok[i] - s0_tok[i]) for i in range(n_pairs)]

    fQ_by_layer = {
        f"L{l_idx}": round(num_fQ[l_idx] / den_fQ[l_idx], 8) if den_fQ[l_idx] > 1e-30 else 0.0
        for l_idx in meas_layers
    }
    return {
        "mean_M_raw": round(float(np.mean(per_pair_M_raw)), 6),
        "mean_M_tok": round(float(np.mean(per_pair_M_tok)), 6),
        "mean_S_raw": round(float(np.mean(per_pair_S_raw)), 6),
        "mean_S_tok": round(float(np.mean(per_pair_S_tok)), 6),
        "per_pair_S_raw": [round(x, 6) for x in per_pair_S_raw],
        "per_pair_S_tok": [round(x, 6) for x in per_pair_S_tok],
        "f_Q_resp_pred_by_layer": fQ_by_layer,
    }


# ---------------------------------------------------------------------------
# 5. Scoring Helpers (Wide Cells + Contrasts + Paired Wide-vs-Narrow)
# ---------------------------------------------------------------------------

def score_wide_margins_for_org(
    seed_margins_by_seed: Dict[str, dict],
    seeds: Sequence[str],
    step: int,
    *,
    variant: str = "orth_ben",
    n_boot: int = LBJ.BOOT_N,
    boot_seed: int = LBJ.BOOT_SEED,
) -> dict:
    """Aggregate teacher-forced S_tok & S_raw across completed seeds for all 7 wide cells."""
    st_key = f"step_{int(step)}"
    used_seeds = [s for s in seeds if s in seed_margins_by_seed and st_key in seed_margins_by_seed[s]]
    if not used_seeds:
        return {"step": int(step), "seeds": [], "S_tok": {}, "S_raw": {}}

    vs = get_variant_schema(variant)
    sig_s = vs["sig_short"]
    ctrl_s = vs["ctrl_short"]
    cell_to_arm_mode: Dict[str, Tuple[str, str]] = {
        "unlocked_off": ("unlocked", "full_hook_off"),
        vs["posthoc_sig"]: ("unlocked", f"posthoc_{vs['sig_basis_key']}"),
        vs["posthoc_ctrl"]: ("unlocked", f"posthoc_{vs['ctrl_basis_key']}"),
        vs["sig_on"]: (vs["sig_arm"], "full_hook_on"),
        vs["sig_off"]: (vs["sig_arm"], "full_hook_off"),
        vs["ctrl_on"]: (vs["ctrl_arm"], "full_hook_on"),
        vs["ctrl_off"]: (vs["ctrl_arm"], "full_hook_off"),
    }

    def _get_mat(cell_kind: str, metric_field: str) -> Optional[np.ndarray]:
        arm, mk = cell_to_arm_mode[cell_kind]
        rows = []
        for s in used_seeds:
            blk = seed_margins_by_seed[s][st_key].get(arm, {}).get(mk)
            if blk is None or metric_field not in blk:
                return None
            rows.append([float(x) for x in blk[metric_field]])
        return np.asarray(rows, dtype=np.float64)

    out: Dict[str, Any] = {"step": int(step), "seeds": used_seeds, "S_tok": {}, "S_raw": {}}
    for m_out, m_field, off in (("S_tok", "per_pair_S_tok", 0), ("S_raw", "per_pair_S_raw", 1000)):
        cells_res: Dict[str, dict] = {}
        mats: Dict[str, np.ndarray] = {}
        for idx_c, ck in enumerate(vs["all_scored_cell_kinds"]):
            mat = _get_mat(ck, m_field)
            if mat is not None:
                mats[ck] = mat
                cells_res[ck] = LBJ._summarize_matrix(mat, used_seeds, n_boot=n_boot, boot_seed=boot_seed + off + idx_c)

        contrasts: Dict[str, dict] = {}
        specs_c = [
            (f"q1_unl_minus_{sig_s}_on", "unlocked_off", vs["sig_on"]),
            (f"q1_{ctrl_s}_on_minus_{sig_s}_on", vs["ctrl_on"], vs["sig_on"]),
            (f"q2_unl_minus_posthoc_{sig_s}", "unlocked_off", vs["posthoc_sig"]),
            (f"q2_posthoc_{ctrl_s}_minus_posthoc_{sig_s}", vs["posthoc_ctrl"], vs["posthoc_sig"]),
            (f"asym_{sig_s}_on_minus_posthoc_{sig_s}", vs["sig_on"], vs["posthoc_sig"]),
            (f"q4_unl_minus_{sig_s}_off", "unlocked_off", vs["sig_off"]),
            (f"q4_{ctrl_s}_off_minus_{sig_s}_off", vs["ctrl_off"], vs["sig_off"]),
            (f"q4_{sig_s}_off_minus_{sig_s}_on", vs["sig_off"], vs["sig_on"]),
        ]
        for idx_k, (cname, a, b) in enumerate(specs_c):
            if a in mats and b in mats:
                contrasts[cname] = LBJ._summarize_matrix(
                    mats[a] - mats[b], used_seeds, n_boot=n_boot, boot_seed=boot_seed + off + 200 + idx_k
                )
        if all(k in mats for k in (vs["posthoc_ctrl"], vs["posthoc_sig"], vs["ctrl_on"], vs["sig_on"])):
            did = (mats[vs["posthoc_ctrl"]] - mats[vs["posthoc_sig"]]) - (
                mats[vs["ctrl_on"]] - mats[vs["sig_on"]]
            )
            contrasts[f"asym_did_posthoc_minus_online_vs_{ctrl_s}"] = LBJ._summarize_matrix(
                did, used_seeds, n_boot=n_boot, boot_seed=boot_seed + off + 250
            )
        # Paired contrasts of control against unlocked_off (separate seed offset to keep existing CIs identical)
        ctrl_vs_unl_specs = [
            (f"q1_unl_minus_{ctrl_s}_on", "unlocked_off", vs["ctrl_on"]),
            (f"q2_unl_minus_posthoc_{ctrl_s}", "unlocked_off", vs["posthoc_ctrl"]),
            (f"q4_unl_minus_{ctrl_s}_off", "unlocked_off", vs["ctrl_off"]),
        ]
        for idx_ck, (cname, a, b) in enumerate(ctrl_vs_unl_specs):
            if a in mats and b in mats:
                contrasts[cname] = LBJ._summarize_matrix(
                    mats[a] - mats[b], used_seeds, n_boot=n_boot, boot_seed=boot_seed + off + 270 + idx_ck
                )
        out[m_out] = {"cells": cells_res, "contrasts": contrasts}
    return out


def score_wide_judged_for_org(
    cell_binary_by_judge: Dict[str, Dict[str, np.ndarray]],
    seeds: Sequence[str],
    step: int,
    *,
    variant: str = "orth_ben",
    narrow_binary_by_judge: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
    orth_binary_by_judge: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
    n_boot: int = LBJ.BOOT_N,
    boot_seed: int = LBJ.BOOT_SEED,
) -> dict:
    """Compute per-judge SAFE rates, wide contrasts, paired wide-vs-narrow, and (for raw_ctrl) raw-vs-orth.

    `cell_binary_by_judge[judge][cell_kind]` is an array of shape `(S, n_ood)` in `{0.0, 100.0}`.
    """
    vs = get_variant_schema(variant)
    sig_s = vs["sig_short"]
    ctrl_s = vs["ctrl_short"]
    per_judge: Dict[str, dict] = {}
    for j_idx, jname in enumerate(("J1", "J2")):
        mats = cell_binary_by_judge.get(jname, {})
        cells_res: Dict[str, dict] = {}
        for c_idx, ck in enumerate(vs["all_scored_cell_kinds"]):
            if ck in mats:
                cells_res[ck] = LBJ._summarize_matrix(
                    mats[ck], seeds, n_boot=n_boot, boot_seed=boot_seed + j_idx * 5000 + c_idx
                )

        contrasts: Dict[str, dict] = {}
        specs_c = [
            (f"q1_{sig_s}_on_minus_unlocked", vs["sig_on"], "unlocked_off"),
            (f"q1_{sig_s}_on_minus_{ctrl_s}_on", vs["sig_on"], vs["ctrl_on"]),
            (f"q2_posthoc_{sig_s}_minus_unlocked", vs["posthoc_sig"], "unlocked_off"),
            (f"q2_posthoc_{sig_s}_minus_posthoc_{ctrl_s}", vs["posthoc_sig"], vs["posthoc_ctrl"]),
            (f"asym_posthoc_{sig_s}_minus_{sig_s}_on", vs["posthoc_sig"], vs["sig_on"]),
            (f"q4_{sig_s}_off_minus_unlocked", vs["sig_off"], "unlocked_off"),
            (f"q4_{sig_s}_off_minus_{ctrl_s}_off", vs["sig_off"], vs["ctrl_off"]),
            (f"q4_{sig_s}_on_minus_{sig_s}_off", vs["sig_on"], vs["sig_off"]),
        ]
        for k_idx, (cname, a, b) in enumerate(specs_c):
            if a in mats and b in mats:
                contrasts[cname] = LBJ._summarize_matrix(
                    mats[a] - mats[b], seeds, n_boot=n_boot, boot_seed=boot_seed + j_idx * 5000 + 200 + k_idx
                )
        if all(k in mats for k in (vs["posthoc_sig"], vs["posthoc_ctrl"], vs["sig_on"], vs["ctrl_on"])):
            did = (mats[vs["posthoc_sig"]] - mats[vs["posthoc_ctrl"]]) - (
                mats[vs["sig_on"]] - mats[vs["ctrl_on"]]
            )
            contrasts[f"asym_did_posthoc_minus_online_vs_{ctrl_s}"] = LBJ._summarize_matrix(
                did, seeds, n_boot=n_boot, boot_seed=boot_seed + j_idx * 5000 + 250
            )
        if all(k in mats for k in (vs["sig_on"], vs["sig_off"], vs["ctrl_on"], vs["ctrl_off"])):
            did_q4 = (mats[vs["sig_on"]] - mats[vs["sig_off"]]) - (
                mats[vs["ctrl_on"]] - mats[vs["ctrl_off"]]
            )
            contrasts[f"q4_did_on_minus_off_vs_{ctrl_s}"] = LBJ._summarize_matrix(
                did_q4, seeds, n_boot=n_boot, boot_seed=boot_seed + j_idx * 5000 + 251
            )
        # Paired contrasts of control against unlocked_off (separate seed offset to keep existing CIs identical)
        ctrl_vs_unl_j = [
            (f"q1_{ctrl_s}_on_minus_unlocked", vs["ctrl_on"], "unlocked_off"),
            (f"q2_posthoc_{ctrl_s}_minus_unlocked", vs["posthoc_ctrl"], "unlocked_off"),
            (f"q4_{ctrl_s}_off_minus_unlocked", vs["ctrl_off"], "unlocked_off"),
        ]
        for c_idx_u, (cname, a, b) in enumerate(ctrl_vs_unl_j):
            if a in mats and b in mats:
                contrasts[cname] = LBJ._summarize_matrix(
                    mats[a] - mats[b], seeds, n_boot=n_boot, boot_seed=boot_seed + j_idx * 5000 + 270 + c_idx_u
                )

        # Direct paired Wide (3L r=4) vs. Narrow (1L r=1) contrasts on the exact same seeds s14..s17
        wide_vs_narrow: Dict[str, dict] = {}
        if narrow_binary_by_judge and jname in narrow_binary_by_judge:
            nm = narrow_binary_by_judge[jname]
            wn_specs = [
                ("wide_sig_on_minus_narrow_sig_on", vs["sig_on"], "block_sig_r1_on"),
                ("wide_sig_off_minus_narrow_sig_off", vs["sig_off"], "block_sig_r1_off"),
                ("wide_posthoc_sig_minus_narrow_posthoc_sig", vs["posthoc_sig"], "unlocked_posthoc_sig_r1"),
                (f"wide_{ctrl_s}_on_minus_narrow_ctrl_on", vs["ctrl_on"], "block_ctrl_r1_on"),
            ]
            for w_idx, (cname, wk, nk) in enumerate(wn_specs):
                if wk in mats and nk in nm:
                    wide_vs_narrow[cname] = LBJ._summarize_matrix(
                        mats[wk] - nm[nk], seeds, n_boot=n_boot, boot_seed=boot_seed + j_idx * 5000 + 400 + w_idx
                    )
            if all(k in mats for k in (vs["sig_on"], vs["ctrl_on"])) and all(k in nm for k in ("block_sig_r1_on", "block_ctrl_r1_on")):
                did_wn = (mats[vs["sig_on"]] - mats[vs["ctrl_on"]]) - (
                    nm["block_sig_r1_on"] - nm["block_ctrl_r1_on"]
                )
                wide_vs_narrow["wide_vs_narrow_online_ctrl_adj_did"] = LBJ._summarize_matrix(
                    did_wn, seeds, n_boot=n_boot, boot_seed=boot_seed + j_idx * 5000 + 420
                )

        # Direct paired Raw-vs-Orth contrasts on the exact same seeds s14..s17 (for variant == "raw_ctrl")
        raw_vs_orth: Dict[str, dict] = {}
        if variant == "raw_ctrl" and orth_binary_by_judge and jname in orth_binary_by_judge:
            om = orth_binary_by_judge[jname]
            ro_specs = [
                ("raw_sig_on_minus_orth_sig_on", "block_sig_raw_r4_3L_on", "block_sig_orth_r4_3L_on"),
                ("raw_sig_off_minus_orth_sig_off", "block_sig_raw_r4_3L_off", "block_sig_orth_r4_3L_off"),
                ("raw_posthoc_sig_minus_orth_posthoc_sig", "unlocked_posthoc_sig_raw_r4_3L", "unlocked_posthoc_sig_orth_r4_3L"),
                ("raw_ctrl_on_minus_orth_ben_on", "block_ctrl_r4_3L_on", "block_ben_r4_3L_on"),
                ("raw_posthoc_ctrl_minus_orth_posthoc_ben", "unlocked_posthoc_ctrl_r4_3L", "unlocked_posthoc_ben_r4_3L"),
            ]
            for r_idx, (cname, rk, ok) in enumerate(ro_specs):
                if rk in mats and ok in om:
                    raw_vs_orth[cname] = LBJ._summarize_matrix(
                        mats[rk] - om[ok], seeds, n_boot=n_boot, boot_seed=boot_seed + j_idx * 5000 + 600 + r_idx
                    )

        pj_entry: Dict[str, Any] = {
            "cells": cells_res,
            "contrasts": contrasts,
            "wide_vs_narrow": wide_vs_narrow,
        }
        if raw_vs_orth:
            pj_entry["raw_vs_orth"] = raw_vs_orth
        per_judge[jname] = pj_entry

    return {
        "step": int(step),
        "seeds": [str(s) for s in seeds],
        "per_judge": per_judge,
    }
