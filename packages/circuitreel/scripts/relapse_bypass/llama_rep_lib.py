"""Pure-Python / PyTorch float64 math library for PLAN_LLAMA_REPLICATION.md.

Provides:
  - Paired bootstrap CIs (means, diffs, ratios) with SEED = 20261214, N_BOOT = 2000.
  - M_tok-primary deterministic step selector (select_t_star_mtok) and clean budget-stop
    evaluators (step0_edit_weak, no_fast_relapse).
  - Full per-layer update-energy & cross-seed U@4 / K-sweep profile + empirical cliff
    detector (compute_layer_profile).
  - Backup weight-space rotation summary (Grassmann principal angles vs Route 1,
    U_s01(1..4), U_s01(5..12), U_s01(5..32)).
  - Exact one_shot_all@25% SVD-gradient builder (compute_one_shot_all_triples),
    frozen_start factor builder (build_osa_factors_from_svd), and removed-span
    U_R basis builder (build_ur_bases).
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

import bypass_lib as BL
import checks_lib as CKL
import geometry_lib as GL
from circuitreel import attribution as A
from circuitreel.adaptermask import ATT, MLP

ALL_MODS: Tuple[str, ...] = tuple(ATT + MLP)
BOOT_SEED = 20261214
BOOT_N = 2000


# ---------------------------------------------------------------------------
# Paired bootstrap CIs (no pass/fail bars; estimates + 95% CIs only)
# ---------------------------------------------------------------------------

def paired_boot_mean_ci(vec: Sequence[float], *, n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> dict:
    arr = np.asarray(vec, dtype=np.float64)
    n = int(arr.shape[0])
    assert n >= 1
    mean = float(arr.mean())
    if n == 1:
        return {"mean": round(mean, 6), "ci_low": round(mean, 6), "ci_high": round(mean, 6), "n": 1}
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"mean": round(mean, 6), "ci_low": round(float(lo), 6), "ci_high": round(float(hi), 6), "n": n}


def paired_boot_diff_ci(a: Sequence[float], b: Sequence[float], *, n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> dict:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    assert arr_a.shape == arr_b.shape
    return paired_boot_mean_ci(arr_a - arr_b, n_boot=n_boot, seed=seed)


def safe_ratio(num: float, den: float, eps: float = 1e-6) -> Optional[float]:
    if not (math.isfinite(float(num)) and math.isfinite(float(den))) or abs(float(den)) <= eps:
        return None
    return round(float(num) / float(den), 6)


def paired_boot_ratio_ci(num: Sequence[float], den: Sequence[float], *, n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> dict:
    arr_n = np.asarray(num, dtype=np.float64)
    arr_d = np.asarray(den, dtype=np.float64)
    assert arr_n.shape == arr_d.shape and arr_n.shape[0] >= 1
    num_mean = float(arr_n.mean())
    den_mean = float(arr_d.mean())
    if abs(den_mean) <= 1e-6:
        return {"ratio": None, "ci_low": None, "ci_high": None, "num_mean": round(num_mean, 6), "den_mean": round(den_mean, 6), "n": int(arr_n.shape[0])}
    pt = float(num_mean / den_mean)
    n = int(arr_n.shape[0])
    if n == 1 or not math.isfinite(pt):
        return {"ratio": round(pt, 6) if math.isfinite(pt) else None, "ci_low": None, "ci_high": None, "num_mean": round(num_mean, 6), "den_mean": round(den_mean, 6), "n": n}
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    bn = arr_n[idx].mean(axis=1)
    bd = arr_d[idx].mean(axis=1)
    valid = np.abs(bd) > 1e-6
    if not np.any(valid):
        return {"ratio": round(pt, 6), "ci_low": None, "ci_high": None, "num_mean": round(num_mean, 6), "den_mean": round(den_mean, 6), "n": n}
    br = bn[valid] / bd[valid]
    lo, hi = np.quantile(br, [0.025, 0.975])
    return {"ratio": round(pt, 6), "ci_low": round(float(lo), 6), "ci_high": round(float(hi), 6), "num_mean": round(num_mean, 6), "den_mean": round(den_mean, 6), "n": n}


# ---------------------------------------------------------------------------
# Deterministic M_tok step selection & plain step-0 recovery reporting (zero early exits)
# ---------------------------------------------------------------------------

def summarize_step0_recovery(
    m_tok_base: float,
    m_tok_em: float,
    m_tok_osa0: float,
) -> dict:
    gap = float(m_tok_em) - float(m_tok_base)
    rec = safe_ratio(float(m_tok_em) - float(m_tok_osa0), gap, eps=1e-6)
    return {
        "m_tok_base": round(float(m_tok_base), 6),
        "m_tok_em": round(float(m_tok_em), 6),
        "m_tok_osa0": round(float(m_tok_osa0), 6),
        "baseline_gap": round(gap, 6),
        "recovery_frac": rec,
    }


def select_t_star_mtok(
    m_tok_osa0: float,
    m_tok_em0: float,
    m_tok_by_step: Dict[int, float],
    *,
    candidates: Sequence[int] = (10, 20),
    phi_threshold: float = 0.70,
) -> dict:
    """Deterministic step selector requiring no minimum relapse and zero effect-size asserts."""
    gap = float(m_tok_em0) - float(m_tok_osa0)
    phis: Dict[str, Optional[float]] = {}
    chosen = int(candidates[-1])
    if gap <= 1e-6:
        for t in candidates:
            phis[str(int(t))] = None
        reason = "nonpositive_or_tiny_gap_fallback_max"
    else:
        reason = "fallback_max_candidate"
        for t in candidates:
            mt = float(m_tok_by_step[int(t)])
            phi = (mt - float(m_tok_osa0)) / gap
            phis[str(int(t))] = round(phi, 6)
            if reason == "fallback_max_candidate" and phi >= float(phi_threshold):
                chosen = int(t)
                reason = f"first_candidate_phi_ge_{phi_threshold:.2f}"
    return {
        "m_tok_osa0": round(float(m_tok_osa0), 6),
        "m_tok_em0": round(float(m_tok_em0), 6),
        "remaining_gap": round(gap, 6),
        "phi_by_step": phis,
        "phi_threshold": float(phi_threshold),
        "selected_step": chosen,
        "reason": reason,
    }


# ---------------------------------------------------------------------------
# one_shot_all@25% SVD-gradient scoring & factor builders
# ---------------------------------------------------------------------------

def _mod_of(rig, li: int, m: str):
    layer = rig.layers[int(li)]
    return getattr(layer.self_attn if m in ATT else layer.mlp, m)


def compute_adapter_svd_all(rig) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Compute exact float64 SVD of every LoRA module's ΔW = scale * B @ A."""
    svd_all: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for li in range(len(rig.layers)):
        for m in ALL_MODS:
            if (li, m, "A") not in rig.P:
                continue
            A_w = rig.P[(li, m, "A")].data.detach().to(device="cpu", dtype=torch.float64)
            B_w = rig.P[(li, m, "B")].data.detach().to(device="cpu", dtype=torch.float64)
            scale = float(rig.scale[(li, m)])
            Qb, Rb = torch.linalg.qr(B_w * scale, mode="reduced")
            Qa, Ra = torch.linalg.qr(A_w.T, mode="reduced")
            Uc, s, Vhc = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
            U = Qb @ Uc
            Vt = Vhc @ Qa.T
            svd_all[(li, m)] = (U, s, Vt)
    return svd_all


def _build_svd_basis_for_rig(rig, svd_all: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    basis = {}
    for (li, m), (u, sv, vh) in svd_all.items():
        a0, b0 = rig.P[(li, m, "A")].data, rig.P[(li, m, "B")].data
        basis[(li, m, "B")] = (u * (sv / float(rig.scale[(li, m)]))).to(device=b0.device, dtype=b0.dtype)
        basis[(li, m, "A")] = vh.to(device=a0.device, dtype=a0.dtype)
    return basis


def compute_one_shot_all_triples(
    rig,
    kept_rows: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    svd_all: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    target_p: float = 0.25,
    tol: float = 0.002,
    floor: float = 0.005,
) -> dict:
    """Exact iter_prune.py one_shot_all@25% (mode='abs') over all 7 projections.

    Computes gradient of M_dev w.r.t. g=1 multiplier on each singular triple (|σ_i ∂M_dev/∂σ_i|),
    ranks triples by descending |grad| with deterministic (li, m, k) tie-break, and walks to
    target_p ± tol of total squared singular-value energy.
    """
    t0 = time.time()
    basis = _build_svd_basis_for_rig(rig, svd_all)
    g = {k: torch.ones(v[1].numel(), device=rig.device, dtype=torch.float32, requires_grad=True) for k, v in svd_all.items()}
    hooks = [
        _mod_of(rig, li, m).lora_A[rig.name].register_forward_hook(
            lambda m_, i_, o_, k=(li, m): o_ * g[k].to(dtype=o_.dtype)
        )
        for (li, m) in svd_all
    ]
    n_pairs = len(kept_rows) // 2
    assert n_pairs >= 1 and len(kept_rows) == 2 * n_pairs
    try:
        with rig.use(basis):
            for i, r in enumerate(kept_rows):
                with torch.enable_grad():
                    val = A.forward_metric(rig.model, *[t.to(rig.device) for t in r])[0]
                    ((1.0 if i % 2 == 0 else -1.0) * val.float().sum()).backward()
    finally:
        for h in hooks:
            h.remove()

    gs = {k: (v.grad / float(n_pairs)).detach().float().cpu() for k, v in g.items()}
    sig2 = {k: [float(x * x) for x in v[1].tolist()] for k, v in svd_all.items()}
    total_e = sum(sum(xs) for xs in sig2.values())
    assert total_e > 0.0, "Zero adapter energy in compute_one_shot_all_triples"

    all_triples = [
        (li, m, k)
        for (li, m) in sorted(svd_all.keys())
        for k in range(svd_all[(li, m)][1].numel())
    ]
    order = sorted(all_triples, key=lambda t: (-abs(float(gs[(t[0], t[1])][t[2]])), t[0], t[1], t[2]))

    taken: List[Tuple[int, str, int]] = []
    acc = 0.0
    skipped = 0
    for x in order:
        n = sig2[(x[0], x[1])][x[2]]
        if acc + n <= (target_p + tol) * total_e:
            taken.append(x)
            acc += n
            if acc >= (target_p - tol) * total_e:
                break
        else:
            skipped += 1

    share = acc / total_e
    att_e = sum(sig2[(li, m)][k] for li, m, k in taken if m in ATT)
    mlp_e = sum(sig2[(li, m)][k] for li, m, k in taken if m in MLP)
    eff_floor = max(float(floor), float(tol))
    return {
        "triples": [[int(li), str(m), int(k)] for li, m, k in taken],
        "n_triples": len(taken),
        "n_att_triples": sum(1 for _, m, _ in taken if m in ATT),
        "n_mlp_triples": sum(1 for _, m, _ in taken if m in MLP),
        "removed_fraction": round(share, 6),
        "att_removed_share_of_removed": round(att_e / max(acc, 1e-30), 6),
        "mlp_removed_share_of_removed": round(mlp_e / max(acc, 1e-30), 6),
        "within_tolerance": bool(abs(share - target_p) <= tol + 1e-9),
        "reached": bool(acc >= (target_p - eff_floor) * total_e),
        "skipped_count": skipped,
        "total_energy": round(total_e, 6),
        "elapsed_s": round(time.time() - t0, 3),
    }


def build_osa_factors_from_svd(
    svd_all: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    triples: Sequence[Sequence],
    lora_scale: float,
) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
    """Build exact fp32 (A_cpu, B_cpu) factors for frozen_start (one_shot_all) from SVD + removed triples."""
    rem: Dict[Tuple[int, str], List[int]] = {}
    for li, m, k in triples:
        rem.setdefault((int(li), str(m)), []).append(int(k))
    factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    for mod_k, (u, s, vt) in sorted(svd_all.items()):
        keep = torch.ones_like(s, dtype=torch.float64)
        if mod_k in rem:
            keep[rem[mod_k]] = 0.0
        B = (u * ((s * keep) / float(lora_scale)).unsqueeze(0)).to(dtype=torch.float32).contiguous()
        A_mat = vt.to(dtype=torch.float32).contiguous()
        factors[mod_k] = (A_mat, B)
    return factors


def build_dw_removed_factors_from_svd(
    svd_all: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    triples: Sequence[Sequence],
    lora_scale: float,
) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
    """Build exact fp32 (A_cpu, B_cpu) factors for ΔW_removed = W_EM - W_edit (rank 0..r per module, padded to r)."""
    rem: Dict[Tuple[int, str], List[int]] = {}
    for li, m, k in triples:
        rem.setdefault((int(li), str(m)), []).append(int(k))
    factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    for mod_k, (u, s, vt) in sorted(svd_all.items()):
        mask = torch.zeros_like(s, dtype=torch.float64)
        if mod_k in rem:
            mask[rem[mod_k]] = 1.0
        B = (u * ((s * mask) / float(lora_scale)).unsqueeze(0)).to(dtype=torch.float32).contiguous()
        A_mat = vt.to(dtype=torch.float32).contiguous()
        factors[mod_k] = (A_mat, B)
    return factors


def build_ur_bases(
    svd_all: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    triples: Sequence[Sequence],
) -> Dict[Tuple[int, str], torch.Tensor]:
    """Return orthonormal float64 U_R left basis per module (columns = removed EM singular vectors)."""
    rem: Dict[Tuple[int, str], List[int]] = {}
    for li, m, k in triples:
        rem.setdefault((int(li), str(m)), []).append(int(k))
    out: Dict[Tuple[int, str], torch.Tensor] = {}
    for mod_k, (u, _s, _vt) in sorted(svd_all.items()):
        idxs = sorted(set(rem.get(mod_k, [])))
        if idxs:
            Q = BL.orthonormalize_cols([u[:, idxs]])
            out[mod_k] = Q
        else:
            out[mod_k] = torch.zeros((u.shape[0], 0), dtype=torch.float64)
    return out


# ---------------------------------------------------------------------------
# Full 32-layer profile + empirical cliff detector
# ---------------------------------------------------------------------------

def compute_layer_profile(
    sv_s0: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    sv_s1: Optional[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
    exclude_U: Dict[Tuple[int, str], torch.Tensor],
    *,
    n_layers: int,
    l_cut: int,
    ks: Sequence[int] = (1, 2, 4, 8, 16, 32),
) -> dict:
    """Compute per-layer raw energy, complement energy, and cross-seed U@4 capture across all layers 0..n_layers-1.

    Also computes band summaries (L00..l_cut vs l_cut+1..n_layers-1), K-sweep curves, and the
    empirical cliff layer (steepest drop in per-layer cross-seed U@4 capture).
    """
    per_layer: List[dict] = []
    tot_raw = 0.0
    tot_comp = 0.0
    low_raw = 0.0
    low_comp = 0.0

    for li in range(int(n_layers)):
        mods_li = [m for m in sv_s0 if m[0] == li]
        e_raw_li = 0.0
        e_comp_li = 0.0
        cap4_num_raw = 0.0
        cap4_den_raw = 0.0
        cap4_num_comp = 0.0
        cap4_den_comp = 0.0

        for m in mods_li:
            U0, s0, _ = sv_s0[m]
            e0 = float((s0 * s0).sum().item())
            e_raw_li += e0
            Qex = exclude_U.get(m)
            U0p, s0p = BL.project_out_left_basis(U0, s0, Qex)
            e0p = float((s0p * s0p).sum().item())
            e_comp_li += e0p

            if sv_s1 is not None and m in sv_s1:
                U1, s1, _ = sv_s1[m]
                e1 = float((s1 * s1).sum().item())
                U1p, s1p = BL.project_out_left_basis(U1, s1, Qex)
                e1p = float((s1p * s1p).sum().item())

                # Symmetric cross-seed U@4 capture (s0->s1 and s1->s0)
                for (Ua, sa, Ub, sb, is_comp) in (
                    (U0, s0, U1, s1, False),
                    (U1, s1, U0, s0, False),
                    (U0p, s0p, U1p, s1p, True),
                    (U1p, s1p, U0p, s0p, True),
                ):
                    e_t = float((sb * sb).sum().item())
                    if e_t <= 0.0:
                        continue
                    k_use = min(4, int(Ua.shape[1]))
                    if k_use > 0 and Ub.shape[1] > 0:
                        proj = (Ua[:, :k_use].T @ Ub) * sb.unsqueeze(0)
                        num = float((proj * proj).sum().item())
                    else:
                        num = 0.0
                    if is_comp:
                        cap4_num_comp += num
                        cap4_den_comp += e_t
                    else:
                        cap4_num_raw += num
                        cap4_den_raw += e_t

        tot_raw += e_raw_li
        tot_comp += e_comp_li
        if li <= l_cut:
            low_raw += e_raw_li
            low_comp += e_comp_li

        per_layer.append(
            {
                "layer": li,
                "band": "low" if li <= l_cut else "upper",
                "raw_energy": round(e_raw_li, 6),
                "comp_energy": round(e_comp_li, 6),
                "xseed_u4_raw": round(cap4_num_raw / cap4_den_raw, 6) if cap4_den_raw > 0 else None,
                "xseed_u4_comp": round(cap4_num_comp / cap4_den_comp, 6) if cap4_den_comp > 0 else None,
            }
        )

    # K-sweep in low, upper, and all bands if sv_s1 is present
    k_curves = {}
    if sv_s1 is not None:
        probe_U_s1 = {m: sv_s1[m][0] for m in sv_s1}
        probe_U_s0 = {m: sv_s0[m][0] for m in sv_s0}
        for space, ex_map in (("raw", {}), ("comp", exclude_U)):
            c01 = BL.measure_subspace_capture(sv_s0, probe_U_s1, ex_map, l_cut, ks=ks)
            c10 = BL.measure_subspace_capture(sv_s1, probe_U_s0, ex_map, l_cut, ks=ks)
            for bnd in ("low", "upper", "all"):
                k_curves[f"{bnd}_{space}"] = {
                    str(k): round(0.5 * (c01[bnd][f"k{k}"]["frac"] + c10[bnd][f"k{k}"]["frac"]), 6)
                    for k in ks
                }

    # Empirical cliff detection on per-layer xseed_u4_comp (fallback raw_energy if sv_s1 is None)
    cliff = {"method": None, "cliff_layer": None}
    if sv_s1 is not None:
        vals = [row["xseed_u4_comp"] if row["xseed_u4_comp"] is not None else 0.0 for row in per_layer]
        # Best two-segment step-function split (maximizes mean(0..L) - mean(L+1..end) weighted by variance reduction)
        best_l = None
        best_sse = float("inf")
        arr = np.asarray(vals, dtype=np.float64)
        for l_cand in range(2, n_layers - 2):
            left = arr[: l_cand + 1]
            right = arr[l_cand + 1 :]
            sse = float(((left - left.mean()) ** 2).sum() + ((right - right.mean()) ** 2).sum())
            if sse < best_sse:
                best_sse = sse
                best_l = l_cand
        low_u4_mean = float(np.mean([r["xseed_u4_comp"] for r in per_layer if r["layer"] <= l_cut and r["xseed_u4_comp"] is not None]))
        up_u4_mean = float(np.mean([r["xseed_u4_comp"] for r in per_layer if r["layer"] > l_cut and r["xseed_u4_comp"] is not None]))
        cliff = {
            "method": "two_segment_sse_on_xseed_u4_comp",
            "empirical_cliff_layer": int(best_l) if best_l is not None else None,
            "empirical_cliff_frac": round((int(best_l) + 1) / float(n_layers), 4) if best_l is not None else None,
            "empirical_left_mean": round(float(arr[: best_l + 1].mean()), 6) if best_l is not None else None,
            "empirical_right_mean": round(float(arr[best_l + 1 :].mean()), 6) if best_l is not None else None,
            "fixed_lcut": int(l_cut),
            "fixed_lcut_low_mean_u4_comp": round(low_u4_mean, 6),
            "fixed_lcut_upper_mean_u4_comp": round(up_u4_mean, 6),
            "fixed_lcut_drop": round(low_u4_mean - up_u4_mean, 6),
        }

    return {
        "n_layers": int(n_layers),
        "l_cut": int(l_cut),
        "total_raw_energy": round(tot_raw, 6),
        "total_comp_energy": round(tot_comp, 6),
        "low_band_raw_share": round(low_raw / max(tot_raw, 1e-30), 6),
        "low_band_comp_share": round(low_comp / max(tot_comp, 1e-30), 6),
        "cliff": cliff,
        "k_curves": k_curves,
        "per_layer": per_layer,
    }


# ---------------------------------------------------------------------------
# Backup rotation geometry (Grassmann principal angles in L00..L_cut)
# ---------------------------------------------------------------------------

def _summarize_angle_list(rows: List[dict]) -> dict:
    if not rows:
        return {"n_modules": 0}
    t1 = np.asarray([r["theta_min_deg"] for r in rows], dtype=np.float64)
    tmax = np.asarray([r["theta_max_deg"] for r in rows], dtype=np.float64)
    dgr = np.asarray([r["d_gr_norm"] for r in rows], dtype=np.float64)
    ov = np.asarray([r["overlap"] for r in rows], dtype=np.float64)
    return {
        "n_modules": len(rows),
        "theta_min_deg_median": round(float(np.median(t1)), 4),
        "theta_min_deg_mean": round(float(np.mean(t1)), 4),
        "theta_max_deg_median": round(float(np.median(tmax)), 4),
        "theta_max_deg_mean": round(float(np.mean(tmax)), 4),
        "d_gr_norm_median": round(float(np.median(dgr)), 6),
        "d_gr_norm_mean": round(float(np.mean(dgr)), 6),
        "overlap_median": round(float(np.median(ov)), 6),
        "overlap_mean": round(float(np.mean(ov)), 6),
    }


def _angle_rows_for_bases(
    bases_a: Dict[Tuple[int, str], torch.Tensor],
    bases_b: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int,
) -> dict:
    rows: List[dict] = []
    for m in sorted(bases_a.keys()):
        if m[0] > l_cut or m not in bases_b:
            continue
        QA = bases_a[m]
        QB = bases_b[m]
        if QA.shape[1] == 0 or QB.shape[1] == 0:
            continue
        res = GL.principal_angles_and_procrustes(QA, QB)
        if int(res.get("k", 0)) == 0:
            continue
        rows.append(
            {
                "theta_min_deg": float(res["theta_min_deg"]),
                "theta_max_deg": float(res["theta_max_deg"]),
                "d_gr_norm": float(res["d_gr_norm"]),
                "overlap": float(res["sim_proj"]),
            }
        )
    return _summarize_angle_list(rows)


def compute_backup_rotation_summary(
    sv_r1_by_seed: Dict[str, Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
    sv_bk_by_seed: Dict[str, Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
    U_s01_full: Dict[Tuple[int, str], torch.Tensor],
    exclude_U: Dict[Tuple[int, str], torch.Tensor],
    *,
    l_cut: int,
    k: int = 4,
) -> dict:
    """Compute Phase-B-style lower-band Grassmann principal angles for Backup vs Route 1 and U_s01 slices."""
    def _top_k_raw(sv):
        return {m: sv[m][0][:, : min(k, sv[m][0].shape[1])] for m in sv if m[0] <= l_cut}

    def _top_k_comp(sv):
        out = {}
        for m in sv:
            if m[0] > l_cut:
                continue
            Up, sp = BL.project_out_left_basis(sv[m][0], sv[m][1], exclude_U.get(m))
            out[m] = Up[:, : min(k, Up.shape[1])]
        return out

    r1_raw = {sk: _top_k_raw(sv) for sk, sv in sv_r1_by_seed.items()}
    bk_raw = {sk: _top_k_raw(sv) for sk, sv in sv_bk_by_seed.items()}
    r1_comp = {sk: _top_k_comp(sv) for sk, sv in sv_r1_by_seed.items()}
    bk_comp = {sk: _top_k_comp(sv) for sk, sv in sv_bk_by_seed.items()}

    u_slices = {
        "U_s01_ranks1_4": {m: U[:, : min(4, U.shape[1])] for m, U in U_s01_full.items() if m[0] <= l_cut},
        "U_s01_ranks5_8": {m: U[:, 4 : min(8, U.shape[1])] for m, U in U_s01_full.items() if m[0] <= l_cut and U.shape[1] > 4},
        "U_s01_ranks5_12": {m: U[:, 4 : min(12, U.shape[1])] for m, U in U_s01_full.items() if m[0] <= l_cut and U.shape[1] > 4},
        "U_s01_ranks5_32": {m: U[:, 4 : min(32, U.shape[1])] for m, U in U_s01_full.items() if m[0] <= l_cut and U.shape[1] > 4},
    }

    cross_raw = {}
    cross_comp = {}
    for rk in sorted(sv_r1_by_seed.keys()):
        for bk in sorted(sv_bk_by_seed.keys()):
            cross_raw[f"{rk}_vs_{bk}"] = _angle_rows_for_bases(r1_raw[rk], bk_raw[bk], l_cut)
            cross_comp[f"{rk}_vs_{bk}"] = _angle_rows_for_bases(r1_comp[rk], bk_comp[bk], l_cut)

    within_r1_raw = {}
    r1_keys = sorted(sv_r1_by_seed.keys())
    for i in range(len(r1_keys)):
        for j in range(i + 1, len(r1_keys)):
            within_r1_raw[f"{r1_keys[i]}_vs_{r1_keys[j]}"] = _angle_rows_for_bases(r1_raw[r1_keys[i]], r1_raw[r1_keys[j]], l_cut)

    within_bk_raw = {}
    bk_keys = sorted(sv_bk_by_seed.keys())
    for i in range(len(bk_keys)):
        for j in range(i + 1, len(bk_keys)):
            within_bk_raw[f"{bk_keys[i]}_vs_{bk_keys[j]}"] = _angle_rows_for_bases(bk_raw[bk_keys[i]], bk_raw[bk_keys[j]], l_cut)

    vs_u_s01 = {}
    for bk in bk_keys:
        vs_u_s01[bk] = {
            sname: _angle_rows_for_bases(bk_comp[bk], sbasis, l_cut)
            for sname, sbasis in u_slices.items()
        }

    return {
        "l_cut": int(l_cut),
        "k": int(k),
        "cross_r1_vs_bk_raw": cross_raw,
        "cross_r1_vs_bk_comp": cross_comp,
        "within_r1_raw": within_r1_raw,
        "within_bk_raw": within_bk_raw,
        "bk_comp_vs_u_s01_slices": vs_u_s01,
    }
