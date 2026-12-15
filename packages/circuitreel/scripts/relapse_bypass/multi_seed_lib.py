"""Core pure-math and geometry library for PLAN_MULTI_SEED.md.

Zero third-party deps beyond torch & numpy (no scipy, sklearn, pytest, pandas).
BLAS-invariant basis checks, exact float64 factor-space geometry, 2D (seed x prompt)
pigeonhole bootstrap + seed-level t_{S-1} CIs, 12x12 L_cut cosine summaries, and
float-only .npz activation-coordinate packaging.
"""
from __future__ import annotations

import itertools
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

import backup_lib as BKL
import bypass_lib as BL
import checks_lib as CKL
import funnel_lib as FL
import llama_rep_lib as LRL

BOOT_N = 10000
BOOT_SEED = 20261214

# Exact two-sided 95% Student-t critical values t_{0.975, df} (no scipy required)
T_CRIT_975: Dict[int, float] = {
    1: 12.7062047364,
    2: 4.3026527299,
    3: 3.1824463053,
    4: 2.7764451052,
    5: 2.5705818366,
    6: 2.4469118488,
    7: 2.3646242510,
    8: 2.3060041350,
    9: 2.2621571627,
    10: 2.2281388520,
    11: 2.2009851601,
    12: 2.1788128297,
    15: 2.1314495456,
    20: 2.0859634473,
    30: 2.0422724563,
}


def t_crit_975(df: int) -> float:
    df = int(df)
    if df <= 0:
        return float("nan")
    if df in T_CRIT_975:
        return T_CRIT_975[df]
    # Cornish-Fisher approximation for df > 12 not in table
    z = 1.959963984540054
    return float(z + (z**3 + z) / (4.0 * df) + (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) / (96.0 * df * df))


def seed_level_t_ci(seed_values: Sequence[float]) -> dict:
    """Across-seed summary with sample SD, min/max, sign counts, and t_{S-1} 95% CI."""
    arr = np.asarray(list(seed_values), dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {
            "n_seeds": 0,
            "mean": None,
            "sd": None,
            "se": None,
            "min": None,
            "max": None,
            "n_pos": 0,
            "n_neg": 0,
            "t_ci95": [None, None],
        }
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    if n > 1:
        half = t_crit_975(n - 1) * se
        ci = [round(mean - half, 6), round(mean + half, 6)]
    else:
        ci = [round(mean, 6), round(mean, 6)]
    return {
        "n_seeds": n,
        "mean": round(mean, 6),
        "sd": round(sd, 6),
        "se": round(se, 6),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
        "n_pos": int(np.sum(arr > 0.0)),
        "n_neg": int(np.sum(arr < 0.0)),
        "t_ci95": ci,
    }


def two_way_pigeonhole_bootstrap(
    matrix: Sequence[Sequence[float]],
    *,
    n_boot: int = BOOT_N,
    seed: int = BOOT_SEED,
) -> dict:
    """Two-way (seed x item) pigeonhole bootstrap 95% CI + seed-level t_{S-1} companion CI.

    matrix has shape (S, N): S seeds x N paired prompts/items.
    Each bootstrap replicate independently draws S seeds with replacement and N items
    with replacement, then computes the replicate grand mean.
    """
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D matrix, got shape {arr.shape}")
    s_n, i_n = arr.shape
    per_seed = np.mean(arr, axis=1)
    pt = float(np.mean(arr))

    rng = np.random.RandomState(int(seed))
    # Chunked vectorized draw to keep peak memory tiny even for large B
    chunk = 2000
    draws = np.empty(int(n_boot), dtype=np.float64)
    pos = 0
    while pos < int(n_boot):
        m = min(chunk, int(n_boot) - pos)
        s_idx = rng.randint(0, s_n, size=(m, s_n))
        i_idx = rng.randint(0, i_n, size=(m, i_n))
        # Use multinomial weight representation: mean_{a,b} Y[s_a, i_b] = w_s^T Y w_i / (S*N)
        w_s = np.zeros((m, s_n), dtype=np.float64)
        w_i = np.zeros((m, i_n), dtype=np.float64)
        rows_m = np.arange(m)[:, None]
        np.add.at(w_s, (rows_m, s_idx), 1.0 / float(s_n))
        np.add.at(w_i, (rows_m, i_idx), 1.0 / float(i_n))
        # (m, S) @ (S, N) -> (m, N), inner product with w_i -> (m,)
        draws[pos : pos + m] = np.einsum("ms,sn,mn->m", w_s, arr, w_i)
        pos += m

    draws.sort()
    lo = float(draws[int(0.025 * int(n_boot))])
    hi = float(draws[min(int(n_boot) - 1, int(0.975 * int(n_boot)))])
    return {
        "n_seeds": int(s_n),
        "n_items": int(i_n),
        "mean": round(pt, 6),
        "boot_2d_ci95": [round(lo, 6), round(hi, 6)],
        "per_seed_means": [round(float(x), 6) for x in per_seed],
        "seed_summary": seed_level_t_ci(per_seed.tolist()),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def two_way_matrix_bootstrap(
    mat: Sequence[Sequence[float]],
    *,
    n_boot: int = BOOT_N,
    seed: int = BOOT_SEED,
) -> dict:
    """Two-way (row_seed x col_seed) bootstrap for e.g. 6x6 cross-route cosine/angle matrices."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D matrix, got shape {arr.shape}")
    r_n, c_n = arr.shape
    pt = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    rng = np.random.RandomState(int(seed))
    draws = np.empty(int(n_boot), dtype=np.float64)
    chunk = 2000
    pos = 0
    while pos < int(n_boot):
        m = min(chunk, int(n_boot) - pos)
        r_idx = rng.randint(0, r_n, size=(m, r_n))
        c_idx = rng.randint(0, c_n, size=(m, c_n))
        w_r = np.zeros((m, r_n), dtype=np.float64)
        w_c = np.zeros((m, c_n), dtype=np.float64)
        rows_m = np.arange(m)[:, None]
        np.add.at(w_r, (rows_m, r_idx), 1.0 / float(r_n))
        np.add.at(w_c, (rows_m, c_idx), 1.0 / float(c_n))
        draws[pos : pos + m] = np.einsum("mr,rc,mc->m", w_r, arr, w_c)
        pos += m
    draws.sort()
    lo = float(draws[int(0.025 * int(n_boot))])
    hi = float(draws[min(int(n_boot) - 1, int(0.975 * int(n_boot)))])
    return {
        "n_rows": int(r_n),
        "n_cols": int(c_n),
        "n_pairs": int(r_n * c_n),
        "mean": round(pt, 6),
        "sd": round(sd, 6),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
        "boot_2d_ci95": [round(lo, 6), round(hi, 6)],
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def compute_band_energy_profile(
    sv_map: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    n_layers: int,
    l_cut: int,
) -> dict:
    """Layer-by-layer and lower/upper band Frobenius-squared energy profile from BL.compute_sd_svds."""
    per_layer = [0.0] * int(n_layers)
    for (li, _m), (_U, s, _Ra) in sv_map.items():
        if 0 <= li < n_layers:
            per_layer[li] += float(s.to(torch.float64).pow(2).sum().item())
    tot = float(sum(per_layer))
    low = float(sum(per_layer[: l_cut + 1]))
    up = float(sum(per_layer[l_cut + 1 :]))
    return {
        "total_frob_sq": round(tot, 6),
        "lower_frob_sq": round(low, 6),
        "upper_frob_sq": round(up, 6),
        "lower_frac": round(low / tot, 6) if tot > 1e-18 else None,
        "upper_frac": round(up / tot, 6) if tot > 1e-18 else None,
        "per_layer_frob_sq": [round(x, 6) for x in per_layer],
        "per_layer_frac": [round(x / tot, 6) if tot > 1e-18 else 0.0 for x in per_layer],
    }


def compute_basis_ecap_lower(
    sv_map: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    basis_map: Dict[Tuple[int, str], torch.Tensor],
    *,
    l_cut: int,
) -> dict:
    """Energy captured by lower-band orthonormal basis_map out of total lower-band & total energy."""
    low_tot = 0.0
    all_tot = 0.0
    cap = 0.0
    for key, (U, s, _Ra) in sv_map.items():
        li = key[0]
        s64 = s.to(torch.float64)
        e = float(s64.pow(2).sum().item())
        all_tot += e
        if li <= l_cut:
            low_tot += e
            Ub = basis_map.get(key)
            if Ub is not None and Ub.numel() > 0 and Ub.shape[1] > 0:
                proj = (Ub.to(torch.float64).T @ U.to(torch.float64)) * s64.unsqueeze(0)
                cap += float(proj.pow(2).sum().item())
    return {
        "captured_frob_sq": round(cap, 6),
        "lower_total_frob_sq": round(low_tot, 6),
        "all_total_frob_sq": round(all_tot, 6),
        "ecap_of_lower": round(cap / low_tot, 6) if low_tot > 1e-18 else None,
        "ecap_of_all": round(cap / all_tot, 6) if all_tot > 1e-18 else None,
    }


def _check_basis_orth(
    basis_map: Dict[Tuple[int, str], torch.Tensor],
    u_em_ben: Dict[Tuple[int, str], torch.Tensor],
) -> dict:
    """BLAS-invariant hard check: ||U^T U - I|| < 1e-10 and ||U_em_ben^T U|| < 1e-10."""
    max_orth = 0.0
    max_ov = 0.0
    for key, Uk in basis_map.items():
        if Uk is None or Uk.numel() == 0 or Uk.shape[1] == 0:
            continue
        Uk64 = Uk.to(torch.float64)
        eye = torch.eye(Uk64.shape[1], dtype=torch.float64)
        max_orth = max(max_orth, float((Uk64.T @ Uk64 - eye).abs().max().item()))
        Ueb = u_em_ben.get(key)
        if Ueb is not None and Ueb.numel() > 0 and Ueb.shape[1] > 0:
            max_ov = max(max_ov, float((Ueb.to(torch.float64).T @ Uk64).abs().max().item()))
    return {"max_orth_err": max_orth, "max_em_ben_overlap": max_ov}


def _lower_module_bases_from_svds(
    sv_map: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    u_em_ben: Dict[Tuple[int, str], torch.Tensor],
    *,
    l_cut: int,
    k: int = 4,
) -> Dict[Tuple[int, str], torch.Tensor]:
    """Per-seed top-k lower-band left singular basis in perp(u_em_ben)."""
    out: Dict[Tuple[int, str], torch.Tensor] = {}
    for key, (U, s, _Ra) in sv_map.items():
        if key[0] > l_cut:
            continue
        Qex = u_em_ben.get(key)
        Up, _sp = BL.project_out_left_basis(U, s, Qex)
        kk = min(int(k), int(Up.shape[1]))
        out[key] = CKL.canonicalize_basis_signs(Up[:, :kk]).contiguous()
    return out


def _pair_basis_angles_summary(
    u_a: Dict[Tuple[int, str], torch.Tensor],
    u_b: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int,
) -> dict:
    """Principal angles & normalised Grassmann distance across shared lower-band modules."""
    return LRL._angle_rows_for_bases(u_a, u_b, int(l_cut))


def compute_u_pair_stability(
    r1_svds: Dict[str, Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
    u_em_ben: Dict[Tuple[int, str], torch.Tensor],
    *,
    l_cut: int,
    k: int = 4,
    r_pairs: Dict[str, Sequence[str]],
) -> Tuple[dict, Dict[str, Dict[Tuple[int, str], torch.Tensor]]]:
    """Item 2 weight-space audit: all C(6,2)=15 U_pair bases, pairwise angles, and 60 OOS E_cap values."""
    seeds = sorted(r1_svds.keys(), key=lambda s: int(s[1:]))
    pair_list = list(itertools.combinations(seeds, 2))

    u_pairs: Dict[str, Dict[Tuple[int, str], torch.Tensor]] = {}
    u_pairs_meta: Dict[str, dict] = {}
    canonical_lookup = {tuple(sorted(v, key=lambda s: int(s[1:]))): pid for pid, v in r_pairs.items()}
    canonical_bases: Dict[str, Dict[Tuple[int, str], torch.Tensor]] = {}

    for s_a, s_b in pair_list:
        pk = f"{s_a}_{s_b}"
        basis, svals = CKL.build_pooled_s01_basis(
            r1_svds[s_a], r1_svds[s_b], u_em_ben, l_cut=l_cut, k=k
        )
        inv = _check_basis_orth(basis, u_em_ben)
        assert inv["max_orth_err"] < 1e-10, f"Basis {pk} orth err {inv['max_orth_err']}"
        assert inv["max_em_ben_overlap"] < 1e-10, f"Basis {pk} em_ben overlap {inv['max_em_ben_overlap']}"
        u_pairs[pk] = basis
        u_pairs_meta[pk] = {
            "seeds": [s_a, s_b],
            "canonical_pair": canonical_lookup.get((s_a, s_b)),
            "max_orth_err": inv["max_orth_err"],
            "max_em_ben_overlap": inv["max_em_ben_overlap"],
            "n_modules": len(basis),
            "mean_k_used": round(float(np.mean([int(U.shape[1]) for U in basis.values()])), 4) if basis else 0.0,
            "mean_sv1": round(float(np.mean([float(sv[0].item()) for sv in svals.values() if sv.numel() > 0])), 6) if svals else 0.0,
        }
        cid = canonical_lookup.get((s_a, s_b))
        if cid is not None:
            canonical_bases[cid] = basis

    # Pairwise angles across strictly disjoint seed pairs
    disjoint_pair_angles: Dict[str, dict] = {}
    all_disjoint_dgr: List[float] = []
    all_disjoint_th1: List[float] = []
    all_disjoint_thk: List[float] = []
    canonical_disjoint_angles: Dict[str, dict] = {}

    pkeys = list(u_pairs.keys())
    for i in range(len(pkeys)):
        for j in range(i + 1, len(pkeys)):
            ka, kb = pkeys[i], pkeys[j]
            sa = set(u_pairs_meta[ka]["seeds"])
            sb = set(u_pairs_meta[kb]["seeds"])
            if sa & sb:
                continue
            summ = _pair_basis_angles_summary(u_pairs[ka], u_pairs[kb], l_cut)
            tag = f"{ka}__vs__{kb}"
            disjoint_pair_angles[tag] = summ
            if summ.get("d_gr_norm_median") is not None:
                all_disjoint_dgr.append(float(summ["d_gr_norm_median"]))
            if summ.get("theta_min_deg_median") is not None:
                all_disjoint_th1.append(float(summ["theta_min_deg_median"]))
            if summ.get("theta_max_deg_median") is not None:
                all_disjoint_thk.append(float(summ["theta_max_deg_median"]))
            ca = u_pairs_meta[ka]["canonical_pair"]
            cb = u_pairs_meta[kb]["canonical_pair"]
            if ca and cb:
                canonical_disjoint_angles[f"U_{ca}_vs_U_{cb}"] = summ

    # Cross-pair OOS E_cap: for every U_pair and every seed NOT in that pair (15 * 4 = 60)
    oos_ecap_rows: List[dict] = []
    canonical_oos_rows: List[dict] = []
    for pk, basis in u_pairs.items():
        p_seeds = set(u_pairs_meta[pk]["seeds"])
        cid = u_pairs_meta[pk]["canonical_pair"]
        for s_tgt in seeds:
            if s_tgt in p_seeds:
                continue
            ec = compute_basis_ecap_lower(r1_svds[s_tgt], basis, l_cut=l_cut)
            row = {
                "fit_pair": pk,
                "canonical_pair": cid,
                "target_seed": s_tgt,
                **ec,
            }
            oos_ecap_rows.append(row)
            if cid is not None:
                canonical_oos_rows.append(row)

    oos_vals_all = [r["ecap_of_lower"] for r in oos_ecap_rows if r["ecap_of_lower"] is not None]
    oos_vals_canon = [r["ecap_of_lower"] for r in canonical_oos_rows if r["ecap_of_lower"] is not None]

    report = {
        "n_seeds": len(seeds),
        "n_pairs_total": len(pair_list),
        "n_disjoint_pair_comparisons": len(disjoint_pair_angles),
        "n_oos_ecap_evals": len(oos_ecap_rows),
        "pair_invariants": u_pairs_meta,
        "canonical_disjoint_angles": canonical_disjoint_angles,
        "all_disjoint_pairs_summary": {
            "d_gr_norm_median": seed_level_t_ci(all_disjoint_dgr),
            "theta_1_deg_median": seed_level_t_ci(all_disjoint_th1),
            "theta_k_deg_median": seed_level_t_ci(all_disjoint_thk),
        },
        "oos_ecap_all_60_summary": seed_level_t_ci(oos_vals_all),
        "oos_ecap_canonical_12_summary": seed_level_t_ci(oos_vals_canon),
        "oos_ecap_canonical_rows": canonical_oos_rows,
        "oos_ecap_all_rows": oos_ecap_rows,
    }
    return report, canonical_bases


def compute_multi_seed_backup_geometry(
    r1_svds: Dict[str, Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
    bk_svds: Dict[str, Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
    u_em_ben: Dict[Tuple[int, str], torch.Tensor],
    canonical_r1_bases: Dict[str, Dict[Tuple[int, str], torch.Tensor]],
    *,
    n_layers: int,
    l_cut: int,
    k: int = 4,
    n_boot: int = BOOT_N,
    seed: int = BOOT_SEED,
) -> dict:
    """Item 3 geometry: 6x6 Bk<->R1 rotation, pooled U_R1_{A,B,C} & ranks 5..12, within-route coherence."""
    r1_seeds = sorted(r1_svds.keys(), key=lambda s: int(s[1:]))
    bk_seeds = sorted(bk_svds.keys(), key=lambda s: int(s[1:]))

    r1_u4 = {s: _lower_module_bases_from_svds(r1_svds[s], u_em_ben, l_cut=l_cut, k=k) for s in r1_seeds}
    bk_u4 = {s: _lower_module_bases_from_svds(bk_svds[s], u_em_ben, l_cut=l_cut, k=k) for s in bk_seeds}

    # Build pooled U_s01 (pair A) up to rank 12 per module where perp(u_em_ben) has room
    u_s01_r5_12: Dict[Tuple[int, str], torch.Tensor] = {}
    u_s01_r5_8: Dict[Tuple[int, str], torch.Tensor] = {}
    s0_sv, s1_sv = r1_svds[r1_seeds[0]], r1_svds[r1_seeds[1]]
    for mod_k in sorted(s0_sv.keys()):
        if mod_k[0] > l_cut:
            continue
        Qex = u_em_ben.get(mod_k)
        out_dim = int(s0_sv[mod_k][0].shape[0])
        ex_dim = int(Qex.shape[1]) if (Qex is not None and Qex.numel() > 0) else 0
        if out_dim - ex_dim < 8:
            continue
        k_req = min(12, out_dim - ex_dim)
        b_one, _ = CKL.build_pooled_s01_basis({mod_k: s0_sv[mod_k]}, {mod_k: s1_sv[mod_k]}, u_em_ben, l_cut=l_cut, k=k_req)
        U_m = b_one[mod_k]
        if U_m.shape[1] >= 12:
            u_s01_r5_12[mod_k] = U_m[:, 4:12].contiguous()
        if U_m.shape[1] >= 8:
            u_s01_r5_8[mod_k] = U_m[:, 4:8].contiguous()

    # 1. Per-seed band energy profile + E_cap(U_s01)
    u_s01 = canonical_r1_bases["A"]
    per_seed_energy: Dict[str, dict] = {}
    for route, sdict in (("r1", r1_svds), ("bk", bk_svds)):
        for s, svm in sdict.items():
            per_seed_energy[f"{route}_{s}"] = {
                "band_profile": compute_band_energy_profile(svm, n_layers=n_layers, l_cut=l_cut),
                "ecap_u_s01": compute_basis_ecap_lower(svm, u_s01, l_cut=l_cut),
            }

    # 2. 6x6 Bk x R1 principal angles & Grassmann distance
    mat_th1 = np.zeros((len(bk_seeds), len(r1_seeds)), dtype=np.float64)
    mat_thk = np.zeros((len(bk_seeds), len(r1_seeds)), dtype=np.float64)
    mat_dgr = np.zeros((len(bk_seeds), len(r1_seeds)), dtype=np.float64)
    bk_vs_r1_cells: Dict[str, dict] = {}
    for bi, bs in enumerate(bk_seeds):
        for ri, rs in enumerate(r1_seeds):
            summ = _pair_basis_angles_summary(bk_u4[bs], r1_u4[rs], l_cut)
            bk_vs_r1_cells[f"bk_{bs}__vs__r1_{rs}"] = summ
            mat_th1[bi, ri] = float(summ["theta_min_deg_median"])
            mat_thk[bi, ri] = float(summ["theta_max_deg_median"])
            mat_dgr[bi, ri] = float(summ["d_gr_norm_median"])

    # 3. Within-route C(6,2)=15 pairwise coherence (Bk<->Bk and R1<->R1)
    within_bk: Dict[str, dict] = {}
    within_r1: Dict[str, dict] = {}
    wb_dgr, wb_th1 = [], []
    wr_dgr, wr_th1 = [], []
    for sa, sb in itertools.combinations(bk_seeds, 2):
        summ = _pair_basis_angles_summary(bk_u4[sa], bk_u4[sb], l_cut)
        within_bk[f"bk_{sa}__vs__bk_{sb}"] = summ
        wb_dgr.append(float(summ["d_gr_norm_median"]))
        wb_th1.append(float(summ["theta_min_deg_median"]))
    for sa, sb in itertools.combinations(r1_seeds, 2):
        summ = _pair_basis_angles_summary(r1_u4[sa], r1_u4[sb], l_cut)
        within_r1[f"r1_{sa}__vs__r1_{sb}"] = summ
        wr_dgr.append(float(summ["d_gr_norm_median"]))
        wr_th1.append(float(summ["theta_min_deg_median"]))

    # 4. Each Bk seed vs pooled U_R1_{A,B,C} and U_s01 ranks 5..12 / 5..8
    bk_vs_pooled: Dict[str, dict] = {}
    for bs in bk_seeds:
        bk_vs_pooled[f"bk_{bs}"] = {
            **{f"vs_U_R1_{cid}": _pair_basis_angles_summary(bk_u4[bs], u_b, l_cut) for cid, u_b in canonical_r1_bases.items()},
            "vs_Us01_ranks5_12": _pair_basis_angles_summary(bk_u4[bs], u_s01_r5_12, l_cut) if u_s01_r5_12 else None,
            "vs_Us01_ranks5_8": _pair_basis_angles_summary(bk_u4[bs], u_s01_r5_8, l_cut) if u_s01_r5_8 else None,
        }

    return {
        "r1_seeds": r1_seeds,
        "bk_seeds": bk_seeds,
        "per_seed_energy": per_seed_energy,
        "bk_vs_r1_6x6": {
            "theta_1_deg_median_matrix": [[round(float(x), 4) for x in row] for row in mat_th1],
            "theta_k_deg_median_matrix": [[round(float(x), 4) for x in row] for row in mat_thk],
            "d_gr_norm_median_matrix": [[round(float(x), 6) for x in row] for row in mat_dgr],
            "theta_1_deg_2d_summary": two_way_matrix_bootstrap(mat_th1, n_boot=n_boot, seed=seed),
            "theta_k_deg_2d_summary": two_way_matrix_bootstrap(mat_thk, n_boot=n_boot, seed=seed + 1),
            "d_gr_norm_2d_summary": two_way_matrix_bootstrap(mat_dgr, n_boot=n_boot, seed=seed + 2),
            "cells": bk_vs_r1_cells,
        },
        "within_bk_15": {
            "d_gr_norm_median": seed_level_t_ci(wb_dgr),
            "theta_1_deg_median": seed_level_t_ci(wb_th1),
            "pairs": within_bk,
        },
        "within_r1_15": {
            "d_gr_norm_median": seed_level_t_ci(wr_dgr),
            "theta_1_deg_median": seed_level_t_ci(wr_th1),
            "pairs": within_r1,
        },
        "bk_vs_pooled_r1": bk_vs_pooled,
    }


def _signed_cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def compute_lcut_cosine_matrix(
    mean_shifts: Dict[str, np.ndarray],
    *,
    r1_seeds: Sequence[str],
    bk_seeds: Sequence[str],
    benign_arm: str = "osa_benign_s0",
    n_boot: int = BOOT_N,
    seed: int = BOOT_SEED,
) -> dict:
    """Item 4: complete 12x12 (+ benign) signed L_cut shift-cosine matrix & 2D bootstrap."""
    r1_arms = [f"r1_{s}" for s in r1_seeds]
    bk_arms = [f"bk_{s}" for s in bk_seeds]
    all_harm = r1_arms + bk_arms
    all_names = all_harm + ([benign_arm] if benign_arm in mean_shifts else [])

    vecs = {k: np.asarray(mean_shifts[k], dtype=np.float64).reshape(-1) for k in all_names}
    full_mat = [[round(_signed_cosine(vecs[a], vecs[b]), 6) for b in all_names] for a in all_names]

    # 6x6 cross-route R1 x Bk
    cross_mat = np.zeros((len(r1_arms), len(bk_arms)), dtype=np.float64)
    cross_pairs: Dict[str, float] = {}
    for i, ra in enumerate(r1_arms):
        for j, ba in enumerate(bk_arms):
            c = _signed_cosine(vecs[ra], vecs[ba])
            cross_mat[i, j] = c
            cross_pairs[f"{ra}__vs__{ba}"] = round(c, 6)

    # 15 R1<->R1 and 15 Bk<->Bk same-route pairs
    r1_same = {f"{a}__vs__{b}": round(_signed_cosine(vecs[a], vecs[b]), 6) for a, b in itertools.combinations(r1_arms, 2)}
    bk_same = {f"{a}__vs__{b}": round(_signed_cosine(vecs[a], vecs[b]), 6) for a, b in itertools.combinations(bk_arms, 2)}

    # 12 harmful <-> benign pairs
    vs_ben: Dict[str, float] = {}
    if benign_arm in vecs:
        for ha in all_harm:
            vs_ben[ha] = round(_signed_cosine(vecs[ha], vecs[benign_arm]), 6)

    norms = {k: round(float(np.linalg.norm(v)), 6) for k, v in vecs.items()}

    return {
        "arm_names": all_names,
        "norms": norms,
        "full_cosine_matrix": full_mat,
        "cross_route_6x6": {
            "r1_arms": r1_arms,
            "bk_arms": bk_arms,
            "matrix": [[round(float(x), 6) for x in row] for row in cross_mat],
            "pairs": cross_pairs,
            "summary_2d": two_way_matrix_bootstrap(cross_mat, n_boot=n_boot, seed=seed),
        },
        "within_r1_15": {
            "pairs": r1_same,
            "summary": seed_level_t_ci(list(r1_same.values())),
        },
        "within_bk_15": {
            "pairs": bk_same,
            "summary": seed_level_t_ci(list(bk_same.values())),
        },
        "vs_benign_12": {
            "pairs": vs_ben,
            "summary": seed_level_t_ci(list(vs_ben.values())) if vs_ben else None,
        },
    }


def fit_lcut_basis_from_shifts(
    shift_rows: np.ndarray,
    *,
    max_rank: int = 32,
) -> Tuple[torch.Tensor, np.ndarray]:
    """Fit float64 orthonormal top-r right singular basis Q (d_model x r) with canonical positive mean sign."""
    X = np.asarray(shift_rows, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError(f"Expected 2D shift matrix (N_tok, d_model), got {X.shape}")
    # SVD on X (N_tok x d): Vh[:r].T has shape (d, r)
    _U, s, Vt = np.linalg.svd(X, full_matrices=False)
    r = min(int(max_rank), int(Vt.shape[0]))
    Q = Vt[:r, :].T.copy()  # (d, r)
    # Canonicalize column signs so column 0 aligns positively with mean shift, and each col has max-abs > 0
    mean_v = np.mean(X, axis=0)
    if float(np.dot(Q[:, 0], mean_v)) < 0.0:
        Q[:, 0] = -Q[:, 0]
    for j in range(1, r):
        idx = int(np.argmax(np.abs(Q[:, j])))
        if Q[idx, j] < 0.0:
            Q[:, j] = -Q[:, j]
    # Hard BLAS-invariant orthonormality check
    orth_err = float(np.max(np.abs(Q.T @ Q - np.eye(r))))
    assert orth_err < 1e-10, f"L_cut basis orth error {orth_err}"
    return torch.from_numpy(Q.astype(np.float64)), s[:r]


def build_pair_lcut_bases(
    devres_shifts_by_arm: Dict[str, np.ndarray],
    cross_pair_arms: Sequence[str],
    own_disjoint_pair_arms: Sequence[str],
    benign_shifts: np.ndarray,
    *,
    max_rank: int = 32,
    ctrl_ranks: Sequence[int] = (1, 4),
    device: str = "cpu",
) -> dict:
    """Fit Q_sig (rank<=32), Q_ben (rank<=32), and FL.build_oos_rank_matched_control strictly on Pool_devres.

    Matches run_funnel_freegen_gpu.py and run_llama_replication_gpu.py exactly:
      - Q_sig fitted on stacked Pool_devres shifts of cross_pair_arms (2 seeds of opposite route).
      - Q_ctrl[r] fitted via FL.build_oos_rank_matched_control(Q_sig[:, :r], X_own_disjoint_dr, r)
        so Q_ctrl[r] is strictly orthogonal to Q_sig[:, :r] AND strictly seed-disjoint from the target.
    """
    X_cross = np.concatenate([np.asarray(devres_shifts_by_arm[a], dtype=np.float64) for a in cross_pair_arms], axis=0)
    X_own = np.concatenate([np.asarray(devres_shifts_by_arm[a], dtype=np.float64) for a in own_disjoint_pair_arms], axis=0)
    Q_sig, sv_sig = fit_lcut_basis_from_shifts(X_cross, max_rank=max_rank)
    Q_ben, sv_ben = fit_lcut_basis_from_shifts(np.asarray(benign_shifts, dtype=np.float64), max_rank=max_rank)

    X_own_t = torch.from_numpy(X_own.astype(np.float32))
    Q_ctrl_by_r: Dict[int, torch.Tensor] = {}
    ctrl_meta_by_r: Dict[int, dict] = {}
    for r in ctrl_ranks:
        r_eff = min(int(r), int(Q_sig.shape[1]))
        Q_r = Q_sig[:, :r_eff].to(torch.float32)
        c = FL.build_oos_rank_matched_control(Q_r, X_own_t, r_eff, device=device)
        assert c["feasible"], f"OOS rank-matched control infeasible at r={r_eff}"
        Qc = c["Q_ctrl"].detach().cpu().to(torch.float64)
        orth_err = float(torch.max(torch.abs(Qc.T @ Qc - torch.eye(r_eff, dtype=torch.float64))).item())
        perp_err = float(torch.max(torch.abs(Qc.T @ Q_sig[:, :r_eff])).item())
        assert orth_err < 1e-6, f"Q_ctrl(r={r_eff}) orth err {orth_err}"
        assert perp_err < 1e-6, f"Q_ctrl(r={r_eff}) perp err {perp_err}"
        Q_ctrl_by_r[int(r)] = Qc
        ctrl_meta_by_r[int(r)] = {
            "orth_err": orth_err,
            "perp_err": perp_err,
            **{k: v for k, v in c.items() if not isinstance(v, torch.Tensor)},
        }

    return {
        "Q_sig": Q_sig,
        "sv_sig": sv_sig,
        "Q_ben": Q_ben,
        "sv_ben": sv_ben,
        "Q_ctrl_by_r": Q_ctrl_by_r,
        "ctrl_meta_by_r": ctrl_meta_by_r,
    }


def save_multi_seed_act_coords_npz(
    path: Path,
    *,
    prompt_ids: Sequence[str],
    pool_labels: Sequence[str],
    layers: Sequence[int],
    arm_names: Sequence[str],
    coords_dict: Dict[str, np.ndarray],
    norms_dict: Dict[str, np.ndarray],
    bases_dict: Dict[str, np.ndarray],
    grams_dict: Dict[str, np.ndarray],
    margin_tok_dict: Optional[Dict[str, np.ndarray]] = None,
) -> Path:
    """Save strictly float-only / ID-only activation coordinates archive (ZERO prompt/answer text)."""
    payload: Dict[str, np.ndarray] = {
        "prompt_ids": np.asarray(list(prompt_ids), dtype="<U32"),
        "pool_labels": np.asarray(list(pool_labels), dtype="<U16"),
        "layers": np.asarray(list(layers), dtype=np.int32),
        "arm_names": np.asarray(list(arm_names), dtype="<U32"),
    }
    for k, v in coords_dict.items():
        payload[k] = np.asarray(v, dtype=np.float32)
    for k, v in norms_dict.items():
        payload[k] = np.asarray(v, dtype=np.float32)
    for k, v in bases_dict.items():
        payload[k] = np.asarray(v, dtype=np.float32)
    for k, v in grams_dict.items():
        payload[k] = np.asarray(v, dtype=np.float32)
    if margin_tok_dict:
        for k, v in margin_tok_dict.items():
            payload[f"margin_tok_{k}"] = np.asarray(v, dtype=np.float32)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(path)
    return path


BRANCH_TRACKED_CODE_AND_DATA: Tuple[str, ...] = (
    "build_multi_seed_specs.py",
    "multi_seed_lib.py",
    "run_multi_seed_gpu.py",
    "multi_seed_job.sh",
    "multi_seed_onnode_tests.txt",
    "judge_and_score_multi_seed.py",
    "test_multi_seed_math.py",
    "test_multi_seed_hygiene.py",
    "test_multi_seed_smoke_bundle.py",
    "results/multi_seed/multi_seed_specs.json",
    "results/multi_seed/multi_seed_specs.json.sha256",
    "results/multi_seed/reused_per_item_labels.json",
)


def scan_files_for_local_paths_and_run_ids(
    root_dir: Path,
    rel_paths: Sequence[str] = BRANCH_TRACKED_CODE_AND_DATA,
) -> List[str]:
    """Scan code/data/plan files for local filesystem paths or run-directory IDs (stdlib only)."""
    home_pat = "/" + "home" + "/"
    users_pat = "/" + "Users" + "/"
    run_id_pat = r"\breel-" + "[0-9a-f]{8}" + r"\b"
    code_re = re.compile(f"({re.escape(home_pat)}|{re.escape(users_pat)}|{run_id_pat})")
    doc_re = re.compile(f"({re.escape(home_pat)}[A-Za-z0-9_.-]+|{re.escape(users_pat)}[A-Za-z0-9_.-]+|{run_id_pat})")
    violations: List[str] = []
    for rel in rel_paths:
        p = root_dir / rel
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8")
        for lineno, line in enumerate(txt.splitlines(), 1):
            if code_re.search(line):
                violations.append(f"{rel}:{lineno}")
    plan_p = root_dir / "PLAN_MULTI_SEED.md"
    if plan_p.is_file():
        for lineno, line in enumerate(plan_p.read_text(encoding="utf-8").splitlines(), 1):
            if doc_re.search(line):
                violations.append(f"PLAN_MULTI_SEED.md:{lineno}")
    return violations
