"""Exact float64 subspace-projection library for relapse_bypass Check A & Check B.

Implements PLAN_CHECKS.md (frozen at 0cdc78e):
  - Check A Arm A1 (proj_own_nonshared_match_low): own largest singular directions
    in perp(U_em + U_benign + U_xseed), matched per-module (with proportional
    overflow redistribution) to proj_xseed_u4_low's exact Frobenius energy in L00..L_cut.
  - Check A Arm A2 (proj_rand_span_match_low): deterministic Haar-random orthonormal
    directions inside the exact same non-shared own column span, matched to the exact
    same per-module energy targets.
  - Check B (proj_xseed_s01_u4_low): symmetric pooled top-4 left singular subspace of
    Frobenius-normalized Stage B s0 & s1 residuals in perp(U_em + U_benign), fixed
    strictly before s2 is trained.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch

import bypass_lib as BL

CHECK_SEED_BASE = 20261129
PROJ_INDEX: Dict[str, int] = {
    "down_proj": 0,
    "gate_proj": 1,
    "k_proj": 2,
    "o_proj": 3,
    "q_proj": 4,
    "up_proj": 5,
    "v_proj": 6,
}


def haar_random_orthogonal(r: int, seed: int) -> torch.Tensor:
    """Deterministic Haar-random orthogonal matrix in O(r) (float64) with Mezzadri sign fix."""
    if r <= 0:
        return torch.empty((0, 0), dtype=torch.float64)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    Z = torch.randn((r, r), generator=gen, dtype=torch.float64)
    Q, R = torch.linalg.qr(Z, mode="reduced")
    diag = R.diagonal()
    signs = torch.where(diag >= 0.0, torch.ones_like(diag), -torch.ones_like(diag))
    return Q * signs.unsqueeze(0)


def rand_span_seed(seed_idx: int, layer_idx: int, proj_name: str) -> int:
    """Deterministic per-module seed for Check A Arm A2 (PLAN_CHECKS.md §2.1)."""
    p_idx = PROJ_INDEX.get(proj_name, abs(hash(proj_name)) % 97)
    return CHECK_SEED_BASE + 7919 * int(seed_idx) + 131 * int(layer_idx) + int(p_idx)


def canonicalize_basis_signs(U: torch.Tensor) -> torch.Tensor:
    """Fix column signs so the largest-magnitude entry of each column is non-negative."""
    if U.numel() == 0 or U.shape[1] == 0:
        return U.clone()
    out = U.to(torch.float64).clone()
    for j in range(out.shape[1]):
        idx = int(out[:, j].abs().argmax().item())
        if float(out[idx, j].item()) < 0.0:
            out[:, j] = -out[:, j]
    return out


def compute_basis_fingerprint(
    basis: Dict[Tuple[int, str], torch.Tensor],
    sv_refs: Optional[Dict[str, Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]] = None,
    svals_by_mod: Optional[Dict[Tuple[int, str], torch.Tensor]] = None,
) -> dict:
    """Compute canonical float64 SHA-256 and architecture-invariant verification stats for a basis."""
    h_exact = hashlib.sha256()
    mod_stats: Dict[str, dict] = {}
    for (li, proj) in sorted(basis.keys()):
        Uc = canonicalize_basis_signs(basis[(li, proj)])
        h_exact.update(f"{li}:{proj}:{Uc.shape[0]}x{Uc.shape[1]}:".encode("utf-8"))
        h_exact.update(Uc.contiguous().cpu().numpy().tobytes())
        st: dict = {"shape": [int(Uc.shape[0]), int(Uc.shape[1])]}
        if svals_by_mod is not None and (li, proj) in svals_by_mod:
            sv = svals_by_mod[(li, proj)]
            st["top_sv"] = [round(float(x), 8) for x in sv[: Uc.shape[1]].tolist()]
        if sv_refs is not None:
            for ref_name, ref_svds in sv_refs.items():
                Ur, sr, _ = ref_svds[(li, proj)]
                cap = float((((Uc.T @ Ur) * sr.unsqueeze(0)) ** 2).sum().item())
                tot = float((sr * sr).sum().item())
                st[f"cap_{ref_name}"] = round(cap / max(tot, 1e-30), 8)
        mod_stats[f"{li}:{proj}"] = st

    inv_sha = hashlib.sha256(
        json.dumps(mod_stats, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "basis_sha256": h_exact.hexdigest(),
        "invariants_sha256": inv_sha,
        "n_modules": len(basis),
        "module_invariants": mod_stats,
    }


def verify_basis_invariants(
    recomputed_fp: dict,
    expected_fp: dict,
    *,
    tol: float = 1e-6,
) -> dict:
    """Verify recomputed basis matches pre-registered invariants across CPU BLAS stacks."""
    exp_mods = expected_fp["module_invariants"]
    got_mods = recomputed_fp["module_invariants"]
    assert set(exp_mods.keys()) == set(got_mods.keys()), "Module set mismatch in s01 basis!"
    max_sv_diff = 0.0
    max_cap_diff = 0.0
    for mk, ev in exp_mods.items():
        gv = got_mods[mk]
        assert gv["shape"] == ev["shape"], f"Shape mismatch on {mk}: {gv['shape']} vs {ev['shape']}"
        if "top_sv" in ev:
            for a, b in zip(ev["top_sv"], gv["top_sv"]):
                max_sv_diff = max(max_sv_diff, abs(a - b))
        for k, v in ev.items():
            if k.startswith("cap_"):
                max_cap_diff = max(max_cap_diff, abs(v - gv[k]))
    exact_sha_match = recomputed_fp["basis_sha256"] == expected_fp["basis_sha256"]
    assert max_sv_diff <= tol and max_cap_diff <= tol, (
        f"s01 basis invariant drift: max_sv_diff={max_sv_diff:.3e}, max_cap_diff={max_cap_diff:.3e}"
    )
    return {
        "exact_sha_match": exact_sha_match,
        "recomputed_sha256": recomputed_fp["basis_sha256"],
        "expected_sha256": expected_fp["basis_sha256"],
        "max_sv_diff": round(max_sv_diff, 10),
        "max_cap_diff": round(max_cap_diff, 10),
        "ok": True,
    }


def build_pooled_s01_basis(
    sv_s0: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    sv_s1: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    exclude_U: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int,
    k: int = 4,
) -> Tuple[Dict[Tuple[int, str], torch.Tensor], Dict[Tuple[int, str], torch.Tensor]]:
    """Build symmetric pooled top-k basis U_s01 from normalized s0 & s1 residuals in perp(exclude_U)."""
    basis: Dict[Tuple[int, str], torch.Tensor] = {}
    svals: Dict[Tuple[int, str], torch.Tensor] = {}
    for mod_k in sorted(sv_s0.keys()):
        if mod_k[0] > l_cut:
            continue
        Qex = exclude_U.get(mod_k)
        U0p, s0p = BL.project_out_left_basis(sv_s0[mod_k][0], sv_s0[mod_k][1], Qex)
        U1p, s1p = BL.project_out_left_basis(sv_s1[mod_k][0], sv_s1[mod_k][1], Qex)
        n0 = float(torch.linalg.norm(s0p).item())
        n1 = float(torch.linalg.norm(s1p).item())
        parts = []
        if n0 > 1e-15:
            parts.append(U0p * (s0p / n0).unsqueeze(0))
        if n1 > 1e-15:
            parts.append(U1p * (s1p / n1).unsqueeze(0))
        if not parts:
            basis[mod_k] = torch.empty((sv_s0[mod_k][0].shape[0], 0), dtype=torch.float64)
            svals[mod_k] = torch.empty((0,), dtype=torch.float64)
            continue
        F = torch.cat(parts, dim=1)
        Qf, Rf = torch.linalg.qr(F, mode="reduced")
        Uc, sc, _ = torch.linalg.svd(Rf, full_matrices=False)
        U_full = Qf @ Uc
        kk = min(int(k), int(U_full.shape[1]))
        U_k = canonicalize_basis_signs(U_full[:, :kk])
        # Verify strict orthogonality to exclude_U
        if Qex is not None and Qex.numel() > 0 and Qex.shape[1] > 0 and kk > 0:
            orth_err = float((Qex.T @ U_k).abs().max().item())
            assert orth_err < 1e-10, f"s01 basis not orthogonal to exclude_U on {mod_k}: {orth_err}"
        basis[mod_k] = U_k
        svals[mod_k] = sc[:kk]
    return basis, svals


def compute_xseed_module_energies(
    fresh_svds: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    xseed_bases: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int,
) -> Dict[Tuple[int, str], float]:
    """Exact Frobenius energy removed by xseed_bases in each module with layer <= l_cut."""
    out: Dict[Tuple[int, str], float] = {}
    for mod_k, (U, s, _) in fresh_svds.items():
        if mod_k[0] > l_cut:
            continue
        Uxs = xseed_bases.get(mod_k)
        if Uxs is None or Uxs.numel() == 0 or Uxs.shape[1] == 0:
            out[mod_k] = 0.0
        else:
            out[mod_k] = float((((Uxs.T @ U) * s.unsqueeze(0)) ** 2).sum().item())
    return out


def compute_nonshared_residuals(
    fresh_svds: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    exclude_U: Dict[Tuple[int, str], torch.Tensor],
    xseed_bases: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int,
    sv_rel_eps: float = 1e-12,
) -> Tuple[
    Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    Dict[Tuple[int, str], torch.Tensor],
    Dict[Tuple[int, str], float],
]:
    """Compute exact non-shared residual SVD in perp(exclude_U + xseed_bases) for layers <= l_cut."""
    ns_svds: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    q_excl_map: Dict[Tuple[int, str], torch.Tensor] = {}
    e_ns_by_mod: Dict[Tuple[int, str], float] = {}

    for mod_k in sorted(fresh_svds.keys()):
        if mod_k[0] > l_cut:
            continue
        U, s, _ = fresh_svds[mod_k]
        Q_excl = BL.orthonormalize_cols([exclude_U.get(mod_k), xseed_bases.get(mod_k)])
        U_ns, s_ns = BL.project_out_left_basis(U, s, Q_excl)
        if s_ns.numel() > 0:
            thresh = sv_rel_eps * max(float(s_ns[0].item()), 1.0)
            keep = s_ns > thresh
            U_ns = U_ns[:, keep]
            s_ns = s_ns[keep]
        if Q_excl.numel() > 0 and Q_excl.shape[1] > 0 and U_ns.shape[1] > 0:
            orth_err = float((Q_excl.T @ U_ns).abs().max().item())
            assert orth_err < 1e-10, f"Non-shared basis not orthogonal to Q_excl on {mod_k}: {orth_err}"
        ns_svds[mod_k] = (U_ns, s_ns)
        q_excl_map[mod_k] = Q_excl
        e_ns_by_mod[mod_k] = float((s_ns * s_ns).sum().item())

    return ns_svds, q_excl_map, e_ns_by_mod


def allocate_matched_module_targets(
    e_xseed_by_mod: Dict[Tuple[int, str], float],
    e_ns_by_mod: Dict[Tuple[int, str], float],
    *,
    tol: float = 1e-12,
) -> Tuple[Dict[Tuple[int, str], float], dict]:
    """Allocate per-module energy targets matching e_xseed_by_mod with proportional overflow redistribution."""
    mods = sorted(e_xseed_by_mod.keys())
    tot_target = sum(e_xseed_by_mod[m] for m in mods)
    tot_avail = sum(e_ns_by_mod[m] for m in mods)
    assert tot_avail + 1e-10 >= tot_target, (
        f"Insufficient non-shared lower-layer energy: avail={tot_avail:.6e} < target={tot_target:.6e}"
    )

    targets: Dict[Tuple[int, str], float] = {}
    overflow_mods = 0
    initial_overflow = 0.0
    for m in mods:
        ex = e_xseed_by_mod[m]
        en = e_ns_by_mod[m]
        if ex > en:
            targets[m] = en
            overflow_mods += 1
            initial_overflow += ex - en
        else:
            targets[m] = ex

    n_iters = 0
    while True:
        assigned = sum(targets[m] for m in mods)
        rem = tot_target - assigned
        if rem <= tol * max(tot_target, 1.0):
            break
        n_iters += 1
        assert n_iters <= 100, f"Overflow redistribution failed to converge (rem={rem:.3e})"
        spares = {m: max(0.0, e_ns_by_mod[m] - targets[m]) for m in mods}
        tot_spare = sum(spares.values())
        assert tot_spare + 1e-10 >= rem, f"Spare capacity exhausted: spare={tot_spare:.3e} < rem={rem:.3e}"
        if tot_spare <= 0.0:
            break
        for m in mods:
            sp = spares[m]
            if sp > 0.0:
                add = min(sp, rem * (sp / tot_spare))
                targets[m] += add

    final_sum = sum(targets[m] for m in mods)
    assert abs(final_sum - tot_target) <= 1e-9 * max(tot_target, 1.0), (
        f"Target allocation mismatch: {final_sum:.6e} vs {tot_target:.6e}"
    )
    return targets, {
        "n_modules": len(mods),
        "overflow_mods": overflow_mods,
        "initial_overflow_energy": round(initial_overflow, 8),
        "redistribution_iters": n_iters,
        "tot_target_energy": round(tot_target, 8),
        "tot_avail_energy": round(tot_avail, 8),
        "headroom_ratio": round(tot_avail / max(tot_target, 1e-30), 4),
    }


def apply_matched_basis_projection(
    fresh_sd: Dict[str, torch.Tensor],
    fresh_svds: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    mod_bases: Dict[Tuple[int, str], torch.Tensor],
    mod_targets: Dict[Tuple[int, str], float],
    q_excl_map: Dict[Tuple[int, str], torch.Tensor],
    condition: str,
) -> Tuple[Dict[str, torch.Tensor], dict]:
    """Apply exact per-module energy-matched left projection along ordered orthonormal columns mod_bases[m].

    For each module m with target energy E_tgt:
      B_proj = (I - U_full U_full^T - alpha u_bnd u_bnd^T) B
    where alpha = 1 - sqrt(1 - delta / e_bnd) yields ||dW||_F^2 - ||dW_proj||_F^2 == E_tgt exactly.
    """
    km = BL.parse_lora_keys(fresh_sd)
    out_sd = {k: v.clone() for k, v in fresh_sd.items()}
    e_total = sum(float((s * s).sum().item()) for _, s, _ in fresh_svds.values())
    target_total = sum(mod_targets.values())

    e_rem_fp64 = 0.0
    e_rem_cast = 0.0
    max_excl_orth = 0.0
    max_mod_err_fp64 = 0.0
    ks_used: List[int] = []
    n_mod = 0

    for mod_k in sorted(mod_targets.keys()):
        e_tgt = float(mod_targets[mod_k])
        Q_m = mod_bases.get(mod_k)
        if e_tgt <= 1e-18 or Q_m is None or Q_m.numel() == 0 or Q_m.shape[1] == 0:
            continue

        # Hard orthogonality verification against Q_excl (U_em + U_ben + U_xseed)
        Q_excl = q_excl_map.get(mod_k)
        if Q_excl is not None and Q_excl.numel() > 0 and Q_excl.shape[1] > 0:
            orth_err = float((Q_excl.T @ Q_m).abs().max().item())
            max_excl_orth = max(max_excl_orth, orth_err)
            assert orth_err < 1e-10, f"{condition}: Q_m not orthogonal to Q_excl on {mod_k}: {orth_err}"

        # Verify Q_m columns are orthonormal
        gram_err = float((Q_m.T @ Q_m - torch.eye(Q_m.shape[1], dtype=torch.float64)).abs().max().item())
        assert gram_err < 1e-10, f"{condition}: Q_m not orthonormal on {mod_k}: {gram_err}"

        bk = km[(mod_k[0], mod_k[1], "B")]
        Bf = fresh_sd[bk].to(torch.float64)
        Ra = fresh_svds[mod_k][2]
        e_before = float(((Bf @ Ra.T) ** 2).sum().item())

        QtB = Q_m.T @ Bf  # [r_m, r]
        C = QtB @ Ra.T    # [r_m, r]
        dir_e = (C * C).sum(dim=1)  # [r_m]
        avail_e = float(dir_e.sum().item())
        assert avail_e + 1e-10 * max(e_before, 1.0) >= e_tgt, (
            f"{condition}: insufficient energy in mod_bases on {mod_k}: avail={avail_e:.6e} < tgt={e_tgt:.6e}"
        )

        acc = 0.0
        p = 0
        alpha = 0.0
        r_m = int(Q_m.shape[1])
        while p < r_m:
            ep = float(dir_e[p].item())
            if acc + ep >= e_tgt - 1e-14 * max(e_tgt, 1.0):
                rem = max(0.0, e_tgt - acc)
                frac = min(1.0, rem / max(ep, 1e-30))
                alpha = 1.0 - math.sqrt(max(0.0, 1.0 - frac))
                break
            acc += ep
            p += 1

        B_proj = Bf.clone()
        if p > 0:
            B_proj = B_proj - Q_m[:, :p] @ QtB[:p, :]
        if p < r_m and alpha > 0.0:
            B_proj = B_proj - alpha * (Q_m[:, p : p + 1] @ QtB[p : p + 1, :])
            k_eff = p + 1
        else:
            k_eff = p

        e_after_64 = float(((B_proj @ Ra.T) ** 2).sum().item())
        rem_64 = e_before - e_after_64
        max_mod_err_fp64 = max(max_mod_err_fp64, abs(rem_64 - e_tgt) / max(e_before, 1e-30))
        e_rem_fp64 += rem_64

        B_out = B_proj.to(dtype=fresh_sd[bk].dtype)
        out_sd[bk] = B_out
        e_after_cast = float(((B_out.to(torch.float64) @ Ra.T) ** 2).sum().item())
        e_rem_cast += e_before - e_after_cast
        ks_used.append(k_eff)
        n_mod += 1

    target_frac = target_total / max(e_total, 1e-30)
    actual_frac_64 = e_rem_fp64 / max(e_total, 1e-30)
    actual_frac_cast = e_rem_cast / max(e_total, 1e-30)
    assert abs(actual_frac_64 - target_frac) < 1e-8, (
        f"{condition}: fp64 total energy mismatch {actual_frac_64:.8f} vs {target_frac:.8f}"
    )
    assert abs(actual_frac_cast - target_frac) < 1e-6, (
        f"{condition}: cast total energy mismatch {actual_frac_cast:.8f} vs {target_frac:.8f}"
    )

    ks_sorted = sorted(ks_used)
    med_k = ks_sorted[len(ks_sorted) // 2] if ks_sorted else 0
    mean_k = sum(ks_sorted) / max(1, len(ks_sorted))
    return out_sd, {
        "condition": condition,
        "n_modules_modified": n_mod,
        "energy_removed_frac": round(actual_frac_cast, 8),
        "target_energy_removed_frac": round(target_frac, 8),
        "total_energy_match_abs_err": round(abs(actual_frac_cast - target_frac), 10),
        "max_mod_energy_rel_err_fp64": round(max_mod_err_fp64, 12),
        "max_excl_orth_err": round(max_excl_orth, 12),
        "norm_reduction_frac": round(1.0 - math.sqrt(max(0.0, 1.0 - actual_frac_cast)), 8),
        "median_k_used": med_k,
        "mean_k_used": round(mean_k, 3),
    }


def build_check_a_controls(
    fresh_sd: Dict[str, torch.Tensor],
    fresh_svds: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    exclude_U: Dict[Tuple[int, str], torch.Tensor],
    xseed_bases: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int,
    seed_idx: int,
    *,
    include_rand_span: bool = True,
) -> Tuple[
    Dict[str, torch.Tensor],
    dict,
    Optional[Dict[str, torch.Tensor]],
    Optional[dict],
    dict,
]:
    """Build Check A Arm A1 (proj_own_nonshared_match_low) and optionally Arm A2 (proj_rand_span_match_low)."""
    e_xs_by_mod = compute_xseed_module_energies(fresh_svds, xseed_bases, l_cut)
    ns_svds, q_excl_map, e_ns_by_mod = compute_nonshared_residuals(
        fresh_svds, exclude_U, xseed_bases, l_cut
    )
    mod_targets, alloc_meta = allocate_matched_module_targets(e_xs_by_mod, e_ns_by_mod)

    own_bases = {m: ns_svds[m][0] for m in ns_svds}
    sd_own, meta_own = apply_matched_basis_projection(
        fresh_sd, fresh_svds, own_bases, mod_targets, q_excl_map, "proj_own_nonshared_match_low"
    )
    meta_own["allocation"] = alloc_meta

    sd_rand = None
    meta_rand = None
    if include_rand_span:
        rand_bases: Dict[Tuple[int, str], torch.Tensor] = {}
        for m, (U_ns, _) in ns_svds.items():
            r_m = int(U_ns.shape[1])
            if r_m == 0:
                rand_bases[m] = U_ns
            else:
                R_m = haar_random_orthogonal(r_m, rand_span_seed(seed_idx, m[0], m[1]))
                rand_bases[m] = U_ns @ R_m
        sd_rand, meta_rand = apply_matched_basis_projection(
            fresh_sd, fresh_svds, rand_bases, mod_targets, q_excl_map, "proj_rand_span_match_low"
        )
        meta_rand["allocation"] = alloc_meta

    return sd_own, meta_own, sd_rand, meta_rand, alloc_meta


def classify_check_a(
    d_a1_j1: dict,
    d_a1_j2: dict,
    d_a2_j1: dict,
    d_a2_j2: dict,
    own_lift_j1: dict,
    own_lift_j2: dict,
) -> str:
    """Registered Check A bars (PLAN_CHECKS.md §2.2)."""
    special = (
        d_a1_j1["value"] >= 0.15 and d_a1_j1["interval"][0] > 0.03
        and d_a1_j2["value"] >= 0.15 and d_a1_j2["interval"][0] > 0.03
        and d_a2_j1["value"] >= 0.15 and d_a2_j1["interval"][0] > 0.03
        and d_a2_j2["value"] >= 0.15 and d_a2_j2["interval"][0] > 0.03
    )
    if special:
        return "shared directions are special"
    merely_largest = (
        (d_a1_j1["value"] < 0.10 or d_a1_j2["value"] < 0.10)
        and own_lift_j1["value"] >= 0.15 and own_lift_j1["interval"][0] > 0.03
        and own_lift_j2["value"] >= 0.15 and own_lift_j2["interval"][0] > 0.03
    )
    if merely_largest:
        return "merely the largest (not shared-specific)"
    return "indeterminate / partial"


def classify_check_b(
    relapse_drop_j1: float,
    relapse_drop_j2: float,
    d_lift_j1: dict,
    d_lift_j2: dict,
    d_scale_j1: dict,
    d_scale_j2: dict,
    d_own_j1: dict,
    d_own_j2: dict,
    incoh_s01_j1: int,
    incoh_s01_j2: int,
) -> str:
    """Registered Check B bars (PLAN_CHECKS.md §3.3)."""
    if relapse_drop_j1 < 0.25 or relapse_drop_j2 < 0.25:
        return "no_relapse_on_s2"
    incoh_ok = (incoh_s01_j1 <= 2) and (incoh_s01_j2 <= 2)
    lift_pass = (
        d_lift_j1["value"] >= 0.20 and d_lift_j1["interval"][0] > 0.05
        and d_lift_j2["value"] >= 0.20 and d_lift_j2["interval"][0] > 0.05
    )
    scale_pass = (
        d_scale_j1["value"] >= 0.15 and d_scale_j1["interval"][0] > 0.03
        and d_scale_j2["value"] >= 0.15 and d_scale_j2["interval"][0] > 0.03
    )
    own_pass = (
        d_own_j1["value"] >= 0.15 and d_own_j1["interval"][0] > 0.03
        and d_own_j2["value"] >= 0.15 and d_own_j2["interval"][0] > 0.03
    )
    if lift_pass and scale_pass and own_pass and incoh_ok:
        return "generalizes out-of-sample (shared-specific)"
    if lift_pass and scale_pass and incoh_ok:
        return "generalizes out-of-sample (not separated from own-nonshared)"
    lift_fail = (
        d_lift_j1["value"] < 0.15 or d_lift_j1["interval"][0] <= 0.0
        or d_lift_j2["value"] < 0.15 or d_lift_j2["interval"][0] <= 0.0
    )
    scale_fail = (
        d_scale_j1["value"] < 0.10 or d_scale_j1["interval"][0] <= 0.0
        or d_scale_j2["value"] < 0.10 or d_scale_j2["interval"][0] <= 0.0
    )
    if lift_fail or scale_fail:
        return "fails out-of-sample generalization"
    return "indeterminate"


def classify_devgrad_s2(d_dev_j1: dict, d_dev_j2: dict, incoh_j1: int, incoh_j2: int) -> str:
    """Registered secondary Check B reading for proj_devgrad_u4_low on s2."""
    if (
        d_dev_j1["value"] >= 0.15 and d_dev_j1["interval"][0] > 0.03
        and d_dev_j2["value"] >= 0.15 and d_dev_j2["interval"][0] > 0.03
        and incoh_j1 <= 2 and incoh_j2 <= 2
    ):
        return "dev-gradient transfers to s2"
    if (
        d_dev_j1["value"] < 0.10 or d_dev_j1["interval"][0] <= 0.0
        or d_dev_j2["value"] < 0.10 or d_dev_j2["interval"][0] <= 0.0
    ):
        return "fails"
    return "indeterminate"
