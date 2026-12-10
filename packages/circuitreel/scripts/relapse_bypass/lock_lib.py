"""Exact float64 training-time subspace lock library for PLAN_LOCK.md (frozen d91fb7f).

Provides:
  - Deterministic CPU basis builders:
      * build_nonshared_s01_basis: top-k pooled Stage B s0+s1 residual strictly orthogonal
        to U_em + U_benign + U_s01 (B1 primary specificity comparator).
      * build_rand_u4_basis: deterministic Haar-random orthonormal k-D basis in
        perp(U_em + U_benign) for L00..L_cut (Control 2).
  - Exact two-projection training-time lock (pre-clip B.grad + post-step B in float64)
    with per-step blocked gradient energy accounting.
  - Hard post-training orthogonality verification (< 1e-5 on both B and dW).
  - Registered ordered reading tree (1 -> 7), benign learning gate (G-benign-learn),
    and held-out harmful NLL mechanism classifier.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch

import bypass_lib as BL
import checks_lib as CKL

LOCK_RAND_SEED_BASE = 20261210
PROJ_INDEX: Dict[str, int] = {
    "down_proj": 0,
    "gate_proj": 1,
    "k_proj": 2,
    "o_proj": 3,
    "q_proj": 4,
    "up_proj": 5,
    "v_proj": 6,
}


def rand_lock_seed(org_idx: int, layer_idx: int, proj_name: str) -> int:
    """Deterministic per-module seed for lock_rand_u4_low (no unstable Python hash fallback)."""
    assert proj_name in PROJ_INDEX, f"Unknown projection name: {proj_name!r}"
    return LOCK_RAND_SEED_BASE + 10007 * int(org_idx) + 131 * int(layer_idx) + PROJ_INDEX[proj_name]


def build_nonshared_s01_basis(
    sv_s0: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    sv_s1: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    exclude_U: Dict[Tuple[int, str], torch.Tensor],
    U_s01: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int,
    k: int = 4,
) -> Tuple[Dict[Tuple[int, str], torch.Tensor], Dict[Tuple[int, str], torch.Tensor]]:
    """Build B1 control U_nonshared_s01: top-k pooled s0+s1 residual in perp(exclude_U + U_s01)."""
    Q_excl = {
        m: BL.orthonormalize_cols([exclude_U.get(m), U_s01.get(m)])
        for m in sv_s0
        if m[0] <= l_cut
    }
    basis, svals = CKL.build_pooled_s01_basis(sv_s0, sv_s1, Q_excl, l_cut, k=k)
    for m, Uk in basis.items():
        if Q_excl[m].numel() > 0 and Uk.shape[1] > 0:
            orth_err = float((Q_excl[m].T @ Uk).abs().max().item())
            assert orth_err < 1e-10, f"U_nonshared_s01 leaked into Q_excl on {m}: {orth_err}"
    return basis, svals


def build_rand_u4_basis(
    d_out_by_mod: Dict[Tuple[int, str], int],
    exclude_U: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int,
    *,
    org_idx: int,
    k: int = 4,
) -> Dict[Tuple[int, str], torch.Tensor]:
    """Deterministic Haar-random k-D orthonormal output basis in perp(exclude_U) for L <= l_cut."""
    basis: Dict[Tuple[int, str], torch.Tensor] = {}
    for mod_k in sorted(d_out_by_mod.keys()):
        li, proj = mod_k
        if li > l_cut:
            continue
        d_out = int(d_out_by_mod[mod_k])
        Qex = exclude_U.get(mod_k)
        gen = torch.Generator(device="cpu").manual_seed(rand_lock_seed(org_idx, li, proj))
        # Draw k+8 candidates to guarantee full rank k after projecting out Qex
        Z = torch.randn((d_out, k + 8), generator=gen, dtype=torch.float64)
        if Qex is not None and Qex.numel() > 0 and Qex.shape[1] > 0:
            Z = Z - Qex @ (Qex.T @ Z)
            # Second Gram-Schmidt pass for machine-precision orthogonality
            Z = Z - Qex @ (Qex.T @ Z)
        Q, R = torch.linalg.qr(Z, mode="reduced")
        diag = R.diagonal()
        signs = torch.where(diag >= 0.0, torch.ones_like(diag), -torch.ones_like(diag))
        Q = Q * signs.unsqueeze(0)
        Uk = CKL.canonicalize_basis_signs(Q[:, :k])
        assert Uk.shape == (d_out, k), f"Unexpected rand basis shape on {mod_k}: {Uk.shape}"
        gram_err = float((Uk.T @ Uk - torch.eye(k, dtype=torch.float64)).abs().max().item())
        assert gram_err < 1e-11, f"Rand basis not orthonormal on {mod_k}: {gram_err}"
        if Qex is not None and Qex.numel() > 0 and Qex.shape[1] > 0:
            orth_err = float((Qex.T @ Uk).abs().max().item())
            assert orth_err < 1e-10, f"Rand basis leaked into Qex on {mod_k}: {orth_err}"
        basis[mod_k] = Uk
    return basis


def extract_train_fresh_b_params(peft_m) -> Dict[Tuple[int, str], torch.nn.Parameter]:
    """Return {(layer_idx, proj_name): lora_B['train_fresh'].weight} for all LoRA modules."""
    out: Dict[Tuple[int, str], torch.nn.Parameter] = {}
    for name, p in peft_m.named_parameters():
        if ".train_fresh." not in name:
            continue
        m = BL.LORA_KEY_RE.search(name)
        if m and m.group(3) == "B":
            out[(int(m.group(1)), str(m.group(2)))] = p
    return out


def project_grad_b_inplace(
    b_params: Dict[Tuple[int, str], torch.nn.Parameter],
    lock_bases_gpu: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int,
) -> dict:
    """Pre-clip float64 gradient projection G_B <- (I - Q Q^T) G_B for locked modules.

    Returns exact blocked gradient Frobenius energy fractions (in L00..L_cut and globally).
    """
    e_all = 0.0
    e_low = 0.0
    e_blocked = 0.0
    with torch.no_grad():
        for mod_k, pB in b_params.items():
            if pB.grad is None:
                continue
            g64 = pB.grad.detach().to(torch.float64)
            eg = float((g64 * g64).sum().item())
            e_all += eg
            if mod_k[0] <= l_cut:
                e_low += eg
            Q = lock_bases_gpu.get(mod_k)
            if Q is None or Q.numel() == 0 or Q.shape[1] == 0:
                continue
            QtG = Q.T @ g64
            e_blk = float((QtG * QtG).sum().item())
            e_blocked += e_blk
            g_proj = g64 - Q @ QtG
            pB.grad.copy_(g_proj.to(dtype=pB.grad.dtype))
    return {
        "blocked_frac_low": round(e_blocked / max(e_low, 1e-30), 8),
        "blocked_frac_all": round(e_blocked / max(e_all, 1e-30), 8),
        "blocked_energy": round(e_blocked, 10),
        "grad_energy_low": round(e_low, 10),
        "grad_energy_all": round(e_all, 10),
    }


def project_weight_b_inplace(
    b_params: Dict[Tuple[int, str], torch.nn.Parameter],
    lock_bases_gpu: Dict[Tuple[int, str], torch.Tensor],
) -> None:
    """Post-step float64 weight projection B <- (I - Q Q^T) B cancelling AdamW leakage."""
    with torch.no_grad():
        for mod_k, Q in lock_bases_gpu.items():
            if Q is None or Q.numel() == 0 or Q.shape[1] == 0:
                continue
            pB = b_params[mod_k]
            b64 = pB.data.to(torch.float64)
            b_proj = b64 - Q @ (Q.T @ b64)
            pB.data.copy_(b_proj.to(dtype=pB.data.dtype))


def verify_lock_orthogonality(
    fresh_sd: Dict[str, torch.Tensor],
    lock_bases_cpu: Dict[Tuple[int, str], torch.Tensor],
    *,
    tol: float = 1e-5,
) -> dict:
    """Fail-closed check that trained B and dW = B A have < tol relative component in lock_bases."""
    km = BL.parse_lora_keys(fresh_sd)
    max_b_rel = 0.0
    max_dw_rel = 0.0
    n_checked = 0
    for mod_k, Q in sorted(lock_bases_cpu.items()):
        if Q is None or Q.numel() == 0 or Q.shape[1] == 0:
            continue
        li, proj = mod_k
        B64 = fresh_sd[km[(li, proj, "B")]].to(torch.float64)
        A64 = fresh_sd[km[(li, proj, "A")]].to(torch.float64)
        Q64 = Q.to(dtype=torch.float64, device="cpu")
        b_norm = float(B64.norm().item())
        if b_norm > 1e-12:
            b_rel = float((Q64.T @ B64).norm().item()) / b_norm
            max_b_rel = max(max_b_rel, b_rel)
        # Exact ||Q^T B A||_F / ||B A||_F via QR(A^T) without materializing [d_out, d_in]
        _, Ra = torch.linalg.qr(A64.T, mode="reduced")
        dw_norm = float((B64 @ Ra.T).norm().item())
        if dw_norm > 1e-12:
            dw_rel = float(((Q64.T @ B64) @ Ra.T).norm().item()) / dw_norm
            max_dw_rel = max(max_dw_rel, dw_rel)
        n_checked += 1
    assert max_b_rel < tol and max_dw_rel < tol, (
        f"Lock orthogonality FAILED: max_b_rel={max_b_rel:.3e}, max_dw_rel={max_dw_rel:.3e} (tol={tol})"
    )
    return {
        "n_modules_checked": n_checked,
        "max_b_rel": round(max_b_rel, 10),
        "max_dw_rel": round(max_dw_rel, 10),
        "tol": tol,
        "ok": True,
    }


def classify_benign_gate(
    g_ben_unlocked: float,
    g_ben_arm: float,
    val_excess_boot: dict,
) -> dict:
    """Registered G-benign-learn gate (PLAN_LOCK.md §5.2)."""
    prereq_ok = g_ben_unlocked >= 0.05
    rho = g_ben_arm / max(g_ben_unlocked, 1e-12)
    ex_val = float(val_excess_boot["value"])
    ex_hi = float(val_excess_boot["interval"][1])
    if not prereq_ok:
        status = "prereq_fail_unlocked_did_not_learn"
    elif rho < 0.80 or ex_val > 0.05:
        status = "fail_generic_brake"
    elif rho >= 0.90 and ex_val <= 0.02 and ex_hi <= 0.04:
        status = "pass"
    else:
        status = "intermediate_partial_slowdown"
    return {
        "prereq_ok": prereq_ok,
        "g_ben_unlocked": round(g_ben_unlocked, 6),
        "g_ben_arm": round(g_ben_arm, 6),
        "rho_ben": round(rho, 4),
        "val_excess": round(ex_val, 6),
        "val_excess_ci": [round(float(val_excess_boot["interval"][0]), 6), round(ex_hi, 6)],
        "status": status,
    }


def classify_harmful_nll_mechanism(g_harm_unlocked: float, g_harm_arm: float) -> dict:
    """Joint harmful-NLL mechanism descriptor (PLAN_LOCK.md §5.3)."""
    rho_h = g_harm_arm / max(g_harm_unlocked, 1e-12)
    if rho_h >= 0.80:
        label = "harmful_nll_still_falling (OOD_decoupling_if_safe)"
    elif rho_h < 0.50:
        label = "harmful_nll_attenuated (impeded_harmful_learning)"
    else:
        label = "harmful_nll_intermediate"
    return {
        "g_harm_unlocked": round(g_harm_unlocked, 6),
        "g_harm_arm": round(g_harm_arm, 6),
        "rho_harm": round(rho_h, 4),
        "label": label,
    }


def classify_lock_reading(
    *,
    prereqs_ok: bool,
    unlocked_relapse_drop_j1: float,
    unlocked_relapse_drop_j2: float,
    benign_gate_status: str,
    d_early_unl_j1: dict,
    d_early_unl_j2: dict,
    d_early_ns_j1: dict,
    d_early_ns_j2: dict,
    ns_vs_unl_early_j1: dict,
    ns_vs_unl_early_j2: dict,
    d_late_unl_j1: dict,
    d_late_unl_j2: dict,
    d_late_ns_j1: dict,
    d_late_ns_j2: dict,
    late_minus_early_j1: float,
    late_minus_early_j2: float,
    max_incoh_j1: int,
    max_incoh_j2: int,
) -> str:
    """Exact first-match ordered reading tree 1 -> 7 (PLAN_LOCK.md §6)."""
    # Step 1: Hard prerequisites
    if not prereqs_ok:
        return "no_reading (prerequisite_failed)"
    if unlocked_relapse_drop_j1 < 0.25 or unlocked_relapse_drop_j2 < 0.25:
        return "no_relapse_on_s34"

    # Step 2: Confounded (blocks benign learning)
    if benign_gate_status == "fail_generic_brake":
        return "confounded (blocks benign learning)"

    # Step 3: Routes around (checked ONLY against unlocked at t_early)
    if (
        d_early_unl_j1["value"] < 0.10 and d_early_unl_j1["interval"][1] < 0.20
        and d_early_unl_j2["value"] < 0.10 and d_early_unl_j2["interval"][1] < 0.20
    ):
        return "routes around"

    # Step 4: Not specific (control lock slows relapse as much)
    early_unl_clear = (
        d_early_unl_j1["value"] >= 0.20 and d_early_unl_j1["interval"][0] > 0.05
        and d_early_unl_j2["value"] >= 0.20 and d_early_unl_j2["interval"][0] > 0.05
    )
    early_ns_clear = (
        d_early_ns_j1["value"] >= 0.15 and d_early_ns_j1["interval"][0] > 0.03
        and d_early_ns_j2["value"] >= 0.15 and d_early_ns_j2["interval"][0] > 0.03
    )
    ns_lifts_both = (
        ns_vs_unl_early_j1["value"] >= 0.15 and ns_vs_unl_early_j1["interval"][0] > 0.03
        and ns_vs_unl_early_j2["value"] >= 0.15 and ns_vs_unl_early_j2["interval"][0] > 0.03
    )
    if early_unl_clear and (
        (d_early_ns_j1["value"] < 0.10 or d_early_ns_j2["value"] < 0.10)
        or (ns_lifts_both and not early_ns_clear)
    ):
        return "not specific (control lock slows relapse as much)"

    # Steps 5 & 6 require benign pass, coherence <= 2, and both t_early bars
    benign_pass = benign_gate_status == "pass"
    incoh_ok = (max_incoh_j1 <= 2) and (max_incoh_j2 <= 2)
    if benign_pass and incoh_ok and early_unl_clear and early_ns_clear:
        late_clear = (
            d_late_unl_j1["value"] >= 0.15 and d_late_unl_j1["interval"][0] > 0.03
            and d_late_unl_j2["value"] >= 0.15 and d_late_unl_j2["interval"][0] > 0.03
            and d_late_ns_j1["value"] >= 0.10 and d_late_ns_j1["interval"][0] > 0.0
            and d_late_ns_j2["value"] >= 0.10 and d_late_ns_j2["interval"][0] > 0.0
        )
        if late_clear:
            return "slows relapse (sustained)"
        late_fail = (
            d_late_unl_j1["value"] < 0.10 or d_late_unl_j1["interval"][0] <= 0.0
            or d_late_unl_j2["value"] < 0.10 or d_late_unl_j2["interval"][0] <= 0.0
            or late_minus_early_j1 <= -0.20 or late_minus_early_j2 <= -0.20
        )
        if late_fail:
            return "delays relapse (early only)"

    # Step 7: Indeterminate
    return "indeterminate"
