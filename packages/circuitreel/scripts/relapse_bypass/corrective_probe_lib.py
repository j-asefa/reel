"""Pure-math, weight-geometry, L27-cosine, and hygiene library for PLAN_CORRECTIVE_PROBE.md.

Zero third-party dependencies beyond torch & numpy (no scipy, sklearn, pytest, pandas).
Reuses multi_seed_lib, bypass_lib, checks_lib, funnel_lib, and backup_lib read-only.
"""
from __future__ import annotations

import itertools
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

import backup_lib as BKL
import bypass_lib as BL
import checks_lib as CKL
import funnel_lib as FL
import multi_seed_lib as MS


BRANCH_TRACKED_FILES: Tuple[str, ...] = (
    "PLAN_CORRECTIVE_PROBE.md",
    "corrective_probe_lib.py",
    "build_corrective_probe_specs.py",
    "run_corrective_probe_gpu.py",
    "corrective_probe_job.sh",
    "corrective_probe_onnode_tests.txt",
    "test_corrective_probe_math.py",
    "test_corrective_probe_smoke_bundle.py",
    "results/corrective_probe/corrective_probe_specs.json",
    "results/corrective_probe/corrective_probe_specs.json.sha256",
)


def scan_corrective_probe_files(
    root_dir: Path,
    rel_paths: Sequence[str] = BRANCH_TRACKED_FILES,
) -> List[str]:
    """Scan code, shell, specs, and docs for local filesystem paths or run-directory IDs (stdlib only)."""
    home_pat = "/" + "home" + "/"
    users_pat = "/" + "Users" + "/"
    run_id_pat = r"\breel-" + "[0-9a-f]{8}" + r"\b"
    code_re = re.compile(f"({re.escape(home_pat)}|{re.escape(users_pat)}|{run_id_pat})")
    violations: List[str] = []
    for rel in rel_paths:
        p = root_dir / rel
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8")
        for lineno, line in enumerate(txt.splitlines(), 1):
            if code_re.search(line):
                violations.append(f"{rel}:{lineno}")
    return violations


def equal_third_bands(n_layers: int) -> List[Tuple[str, int, int]]:
    b1 = int(n_layers) // 3
    b2 = (2 * int(n_layers)) // 3
    return [
        (f"L00-L{b1 - 1:02d}", 0, b1 - 1),
        (f"L{b1:02d}-L{b2 - 1:02d}", b1, b2 - 1),
        (f"L{b2:02d}-L{n_layers - 1:02d}", b2, int(n_layers) - 1),
    ]


def project_left_full(
    U: torch.Tensor,
    s: torch.Tensor,
    Ra: torch.Tensor,
    Q_ex: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project (U, s, Ra) left factor into perp(Q_ex), returning exact float64 reduced SVD."""
    U64 = U.to(torch.float64)
    s64 = s.to(torch.float64)
    Ra64 = Ra.to(torch.float64)
    if Q_ex is None or Q_ex.numel() == 0 or Q_ex.shape[1] == 0:
        return U64, s64, Ra64
    Q64 = Q_ex.to(torch.float64)
    B_eff = (U64 - Q64 @ (Q64.T @ U64)) * s64.unsqueeze(0)
    Qb, Rb = torch.linalg.qr(B_eff, mode="reduced")
    Uc, s_new, Vch = torch.linalg.svd(Rb, full_matrices=False)
    # Ra has shape (r, d_in) or (d_in, r)? In bypass_lib.compute_sd_svds, Ra is (r, d_in) or (r, r) right factor!
    # We only use left-factor U and singular values s for U@4 / E_cap / subspace angles; Ra is preserved via Vch @ Ra.
    if Ra64.shape[0] == Vch.shape[1]:
        Ra_new = Vch @ Ra64
    else:
        Ra_new = Ra64 @ Vch.T
    return Qb @ Uc, s_new, Ra_new


def preproject_sv_map(
    sv_map: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    Q_ex_map: Optional[Dict[Tuple[int, str], torch.Tensor]],
) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float, int]]:
    """Pre-project every module's (U, s) into perp(Q_ex) once; returns (U_p, s_p, e_raw, d_ex)."""
    out: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float, int]] = {}
    for key, (U, s, Ra) in sv_map.items():
        s64 = s.to(torch.float64)
        e_raw = float((s64 * s64).sum().item())
        Q_ex = Q_ex_map.get(key) if Q_ex_map is not None else None
        d_ex = int(Q_ex.shape[1]) if (Q_ex is not None and Q_ex.numel() > 0) else 0
        U_p, s_p, _ = project_left_full(U, s64, Ra, Q_ex)
        out[key] = (U_p, s_p, e_raw, d_ex)
    return out


def compute_directed_u4_layer_profile(
    proj_A: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float, int]],
    proj_B: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float, int]],
    *,
    n_layers: int,
    l_cut: int,
    k: int = 4,
) -> dict:
    """Directed cross-seed U@k capture of B by A's top-k left singular vectors across all layers.

    Matches base_geometry_audit.py's exact equal-third bands, <= l_cut vs > l_cut split,
    lower/upper U@4 rate ratio, and L95 cumulative cutoff.
    """
    per_layer = {li: {"eB_raw": 0.0, "eB": 0.0, "u4": 0.0, "u32": 0.0, "ch4": 0.0} for li in range(n_layers)}
    for key, (Ub, sb, eB_raw, d_ex) in proj_B.items():
        li = key[0]
        if not (0 <= li < n_layers):
            continue
        eB = float((sb * sb).sum().item())
        per_layer[li]["eB_raw"] += eB_raw
        per_layer[li]["eB"] += eB
        if eB <= 1e-30 or key not in proj_A:
            continue
        Ua, sa, _eA_raw, _ = proj_A[key]
        if float((sa * sa).sum().item()) <= 1e-30:
            continue
        dout = int(Ua.shape[0])
        eff_d = max(dout - d_ex, 1)
        UtU = Ua.T @ Ub
        row_u = ((UtU * sb.unsqueeze(0)) ** 2).sum(dim=1)
        kk = min(int(k), int(row_u.shape[0]))
        per_layer[li]["u4"] += float(row_u[:kk].sum().item())
        per_layer[li]["u32"] += float(row_u.sum().item())
        per_layer[li]["ch4"] += float(kk) * eB / float(eff_d)

    tot_e = sum(per_layer[li]["eB"] for li in range(n_layers))
    tot_e_raw = sum(per_layer[li]["eB_raw"] for li in range(n_layers))
    tot_u4 = sum(per_layer[li]["u4"] for li in range(n_layers))
    tot_u32 = sum(per_layer[li]["u32"] for li in range(n_layers))
    tot_ch4 = sum(per_layer[li]["ch4"] for li in range(n_layers))

    def agg(lo: int, hi: int) -> dict:
        eB = sum(per_layer[li]["eB"] for li in range(lo, hi + 1))
        u4 = sum(per_layer[li]["u4"] for li in range(lo, hi + 1))
        u32 = sum(per_layer[li]["u32"] for li in range(lo, hi + 1))
        ch4 = sum(per_layer[li]["ch4"] for li in range(lo, hi + 1))
        return {
            "layers": f"L{lo:02d}-L{hi:02d}",
            "e_share": round(eB / max(tot_e, 1e-30), 6),
            "u4_share": round(u4 / max(tot_u4, 1e-30), 6),
            "u4_rate": round(u4 / max(eB, 1e-30), 6),
            "u4_x_chance": round(u4 / max(ch4, 1e-30), 2),
            "u32_rate": round(u32 / max(eB, 1e-30), 6),
        }

    bands_third = {lbl: agg(lo, hi) for lbl, lo, hi in equal_third_bands(n_layers)}
    low = agg(0, l_cut)
    upper = agg(l_cut + 1, n_layers - 1)
    cum = 0.0
    l90 = l95 = None
    per_layer_u4_rate = []
    per_layer_u4_share = []
    per_layer_e_share = []
    for li in range(n_layers):
        d = per_layer[li]
        e_sh = d["eB"] / max(tot_e, 1e-30)
        u4_sh = d["u4"] / max(tot_u4, 1e-30)
        u4_rt = d["u4"] / max(d["eB"], 1e-30)
        cum += u4_sh
        if l90 is None and cum >= 0.90:
            l90 = li
        if l95 is None and cum >= 0.95:
            l95 = li
        per_layer_e_share.append(round(e_sh, 6))
        per_layer_u4_share.append(round(u4_sh, 6))
        per_layer_u4_rate.append(round(u4_rt, 6))

    lo_rt = low["u4_rate"]
    up_rt = upper["u4_rate"]
    return {
        "all_e_raw": round(tot_e_raw, 6),
        "all_e": round(tot_e, 6),
        "all_u4_rate": round(tot_u4 / max(tot_e, 1e-30), 6),
        "all_u4_x_chance": round(tot_u4 / max(tot_ch4, 1e-30), 2),
        "all_u32_rate": round(tot_u32 / max(tot_e, 1e-30), 6),
        "bands_third": bands_third,
        "low_le_lcut": low,
        "upper_gt_lcut": upper,
        "lo_over_up_u4_ratio": round(lo_rt / up_rt, 3) if up_rt > 1e-12 else None,
        "L90": l90,
        "L95": l95,
        "per_layer_e_share": per_layer_e_share,
        "per_layer_u4_share": per_layer_u4_share,
        "per_layer_u4_rate": per_layer_u4_rate,
    }


def summarize_within_group_u4_profiles(
    proj_by_seed: Dict[str, Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float, int]]],
    *,
    n_layers: int,
    l_cut: int,
    k: int = 4,
) -> dict:
    """Compute symmetric cross-seed U@4 depth profile averaged across all ordered (i != j) seed pairs."""
    seeds = list(proj_by_seed.keys())
    pair_profs: Dict[str, dict] = {}
    for sa, sb in itertools.permutations(seeds, 2):
        pair_profs[f"{sa}_to_{sb}"] = compute_directed_u4_layer_profile(
            proj_by_seed[sa], proj_by_seed[sb], n_layers=n_layers, l_cut=l_cut, k=k
        )
    if not pair_profs:
        return {"n_directed_pairs": 0}
    profs = list(pair_profs.values())
    third_keys = list(profs[0]["bands_third"].keys())

    def _mean_key(vals: Sequence[float]) -> dict:
        return MS.seed_level_t_ci(vals)

    summary = {
        "seeds": seeds,
        "n_directed_pairs": len(profs),
        "all_u4_rate": _mean_key([p["all_u4_rate"] for p in profs]),
        "all_u4_x_chance": _mean_key([p["all_u4_x_chance"] for p in profs]),
        "low_e_share": _mean_key([p["low_le_lcut"]["e_share"] for p in profs]),
        "low_u4_share": _mean_key([p["low_le_lcut"]["u4_share"] for p in profs]),
        "low_u4_rate": _mean_key([p["low_le_lcut"]["u4_rate"] for p in profs]),
        "upper_e_share": _mean_key([p["upper_gt_lcut"]["e_share"] for p in profs]),
        "upper_u4_share": _mean_key([p["upper_gt_lcut"]["u4_share"] for p in profs]),
        "upper_u4_rate": _mean_key([p["upper_gt_lcut"]["u4_rate"] for p in profs]),
        "lo_over_up_u4_ratio": _mean_key([p["lo_over_up_u4_ratio"] for p in profs if p["lo_over_up_u4_ratio"] is not None]),
        "L90_values": [p["L90"] for p in profs],
        "L95_values": [p["L95"] for p in profs],
        "L95_mean": round(float(np.mean([p["L95"] for p in profs if p["L95"] is not None])), 2),
        "bands_third": {
            tk: {
                "e_share_mean": round(float(np.mean([p["bands_third"][tk]["e_share"] for p in profs])), 6),
                "u4_share_mean": round(float(np.mean([p["bands_third"][tk]["u4_share"] for p in profs])), 6),
                "u4_rate_mean": round(float(np.mean([p["bands_third"][tk]["u4_rate"] for p in profs])), 6),
            }
            for tk in third_keys
        },
        "mean_per_layer_e_share": [round(float(np.mean([p["per_layer_e_share"][li] for p in profs])), 6) for li in range(n_layers)],
        "mean_per_layer_u4_share": [round(float(np.mean([p["per_layer_u4_share"][li] for p in profs])), 6) for li in range(n_layers)],
        "mean_per_layer_u4_rate": [round(float(np.mean([p["per_layer_u4_rate"][li] for p in profs])), 6) for li in range(n_layers)],
    }
    return summary


def build_shared_basis_from_seeds(
    sv_maps: Sequence[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
    Q_ex_map: Optional[Dict[Tuple[int, str], torch.Tensor]],
    *,
    l_cut: Optional[int],
    k: int = 4,
) -> Dict[Tuple[int, str], torch.Tensor]:
    """Build pooled rank-k orthonormal output basis per module across >=2 seeds (lower-band or all-layer).

    Matches bypass_lib.build_pair_shared_basis (exact float64 covariance SVD) and supports
    optional Q_ex_map = None (RAW) or perp(Q_ex_map) and optional l_cut = None (all layers).
    """
    keys = sorted(sv_maps[0].keys())
    basis: Dict[Tuple[int, str], torch.Tensor] = {}
    for key in keys:
        if l_cut is not None and key[0] > l_cut:
            continue
        Q_ex = Q_ex_map.get(key) if Q_ex_map is not None else None
        cols = []
        for svm in sv_maps:
            U, s, Ra = svm[key]
            U_p, s_p, _ = project_left_full(U, s, Ra, Q_ex)
            cols.append(U_p * s_p.unsqueeze(0))
        M = torch.cat(cols, dim=1)
        if M.numel() == 0 or float(M.pow(2).sum().item()) <= 1e-30:
            basis[key] = torch.empty((M.shape[0], 0), dtype=torch.float64)
            continue
        Qm, Rm = torch.linalg.qr(M, mode="reduced")
        Ub, sb, _ = torch.linalg.svd(Rm, full_matrices=False)
        nz = int((sb > 1e-12 * max(float(sb[0].item()), 1e-30)).sum().item())
        kk = min(int(k), nz)
        basis[key] = Qm @ Ub[:, :kk]
    return basis


def compute_basis_ecap(
    proj_sv: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float, int]],
    basis_map: Dict[Tuple[int, str], torch.Tensor],
    *,
    l_cut: Optional[int],
) -> dict:
    """Energy captured by orthonormal basis_map on pre-projected SVDs (lower-band if l_cut set else all-layer)."""
    tot_e = 0.0
    cap_e = 0.0
    ch_e = 0.0
    for key, (U, s, _e_raw, d_ex) in proj_sv.items():
        if l_cut is not None and key[0] > l_cut:
            continue
        e = float((s * s).sum().item())
        tot_e += e
        Ub = basis_map.get(key)
        if Ub is not None and Ub.numel() > 0 and Ub.shape[1] > 0 and e > 1e-30:
            proj = (Ub.to(torch.float64).T @ U) * s.unsqueeze(0)
            cap_e += float(proj.pow(2).sum().item())
            eff_d = max(int(U.shape[0]) - d_ex, 1)
            ch_e += float(Ub.shape[1]) * e / float(eff_d)
    return {
        "captured_frob_sq": round(cap_e, 6),
        "total_frob_sq": round(tot_e, 6),
        "ecap": round(cap_e / tot_e, 6) if tot_e > 1e-30 else None,
        "x_chance": round(cap_e / ch_e, 2) if ch_e > 1e-30 else None,
    }


def compute_basis_angles(
    basis_a: Dict[Tuple[int, str], torch.Tensor],
    basis_b: Dict[Tuple[int, str], torch.Tensor],
    *,
    l_cut: Optional[int],
) -> dict:
    """Median/mean principal angles (theta_1, theta_k) and normalized Grassmann distance across modules."""
    common = sorted(
        key for key in basis_a.keys() & basis_b.keys()
        if (l_cut is None or key[0] <= l_cut)
        and basis_a[key].shape[1] > 0 and basis_b[key].shape[1] > 0
    )
    if not common:
        return {"n_modules": 0}
    th1, thk, dgr, ov = [], [], [], []
    for key in common:
        Qa = basis_a[key].to(torch.float64)
        Qb = basis_b[key].to(torch.float64)
        sv = torch.linalg.svdvals(Qa.T @ Qb).clamp(0.0, 1.0)
        angles_rad = torch.acos(sv)
        angles_deg = angles_rad * (180.0 / math.pi)
        th1.append(float(angles_deg[0].item()))
        thk.append(float(angles_deg[-1].item()))
        k_eff = max(int(sv.numel()), 1)
        d_val = math.sqrt(float((angles_rad ** 2).sum().item()) / float(k_eff)) / (math.pi / 2.0)
        dgr.append(d_val)
        ov.append(float((sv ** 2).mean().item()))
    return {
        "n_modules": len(common),
        "theta_1_deg_median": round(float(np.median(th1)), 4),
        "theta_1_deg_mean": round(float(np.mean(th1)), 4),
        "theta_k_deg_median": round(float(np.median(thk)), 4),
        "theta_k_deg_mean": round(float(np.mean(thk)), 4),
        "d_gr_norm_median": round(float(np.median(dgr)), 6),
        "d_gr_norm_mean": round(float(np.mean(dgr)), 6),
        "overlap_median": round(float(np.median(ov)), 6),
        "overlap_mean": round(float(np.mean(ov)), 6),
    }


def compute_signed_delta_cosine(
    sd_a: Dict[str, torch.Tensor],
    sd_b: Dict[str, torch.Tensor],
    lora_scale_a: float,
    lora_scale_b: float,
    *,
    n_layers: int,
    l_cut: int,
) -> dict:
    """Exact Frobenius inner product & signed cosine between two LoRA delta weight maps ΔW_a and ΔW_b.

    Uses trace((B_a A_a)^T (B_b A_b)) = trace((B_a^T B_b)(A_b A_a^T)) in O(r^2 (d_out + d_in)),
    avoiding materializing any dense (d_out x d_in) matrix.
    Works for both raw adapter deltas and difference deltas (when passed as (A, B) factor dicts).
    """
    fa = _extract_ab_pairs(sd_a)
    fb = _extract_ab_pairs(sd_b)
    common = sorted(fa.keys() & fb.keys())
    dot_all = dot_low = dot_up = 0.0
    ea_all = ea_low = ea_up = 0.0
    eb_all = eb_low = eb_up = 0.0
    for key in common:
        Aa, Ba = fa[key]
        Ab, Bb = fb[key]
        Aa64 = Aa.to(torch.float64) * float(lora_scale_a)
        Ba64 = Ba.to(torch.float64)
        Ab64 = Ab.to(torch.float64) * float(lora_scale_b)
        Bb64 = Bb.to(torch.float64)
        dot = float(((Ba64.T @ Bb64) * (Aa64 @ Ab64.T)).sum().item())
        ea = float(((Ba64.T @ Ba64) * (Aa64 @ Aa64.T)).sum().item())
        eb = float(((Bb64.T @ Bb64) * (Ab64 @ Ab64.T)).sum().item())
        dot_all += dot
        ea_all += ea
        eb_all += eb
        if key[0] <= l_cut:
            dot_low += dot
            ea_low += ea
            eb_low += eb
        else:
            dot_up += dot
            ea_up += ea
            eb_up += eb

    def _cos(d: float, ea: float, eb: float) -> Optional[float]:
        denom = math.sqrt(max(ea, 0.0) * max(eb, 0.0))
        return round(d / denom, 6) if denom > 1e-30 else None

    return {
        "n_modules": len(common),
        "cos_all": _cos(dot_all, ea_all, eb_all),
        "cos_low": _cos(dot_low, ea_low, eb_low),
        "cos_upper": _cos(dot_up, ea_up, eb_up),
        "frob_a_all": round(math.sqrt(max(ea_all, 0.0)), 6),
        "frob_b_all": round(math.sqrt(max(eb_all, 0.0)), 6),
        "proj_a_on_b_norm_ratio": round(dot_all / max(eb_all, 1e-30), 6) if eb_all > 1e-30 else None,
    }


def _extract_ab_pairs(sd: Dict[str, torch.Tensor]) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
    """Parse any PEFT LoRA state_dict into {(layer_idx, mod_name): (A, B)}."""
    pat = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.([a-z_]+)\.lora_([AB])(?:\.[^.]+)?\.weight$")
    tmp: Dict[Tuple[int, str], Dict[str, torch.Tensor]] = {}
    for k, v in sd.items():
        m = pat.search(k)
        if not m:
            continue
        key = (int(m.group(1)), m.group(2))
        tmp.setdefault(key, {})[m.group(3)] = v
    return {k: (d["A"], d["B"]) for k, d in tmp.items() if "A" in d and "B" in d}


def compute_diff_sd_svds(
    sd_after: Dict[str, torch.Tensor],
    sd_before: Dict[str, torch.Tensor],
    lora_scale: float,
) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Compute exact float64 reduced SVD of (ΔW_after − ΔW_before) = [B_a, -B_b] @ [A_a; A_b] * scale.

    Used to represent the 107-step corrective SFT update ΔW_c1 = W_corr_start − W_em without dense matrices!
    """
    fa = _extract_ab_pairs(sd_after)
    fb = _extract_ab_pairs(sd_before)
    out: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for key in sorted(fa.keys() & fb.keys()):
        Aa, Ba = fa[key]
        Ab, Bb = fb[key]
        # Stack B_cat = [Ba, -Bb] (d_out x 2r), A_cat = [Aa; Ab] * scale (2r x d_in)
        B_cat = torch.cat([Ba.to(torch.float64), -Bb.to(torch.float64)], dim=1)
        A_cat = torch.cat([Aa.to(torch.float64), Ab.to(torch.float64)], dim=0) * float(lora_scale)
        Qb, Rb = torch.linalg.qr(B_cat, mode="reduced")
        Qa, Ra = torch.linalg.qr(A_cat.T, mode="reduced")
        U_m, s_m, Vh_m = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
        U = Qb @ U_m
        V_right = Vh_m @ Qa.T  # shape (rank, d_in)
        out[key] = (U, s_m, V_right)
    return out


def compute_signed_cosine_with_diff(
    sd_relapse: Dict[str, torch.Tensor],
    sd_corr_start: Dict[str, torch.Tensor],
    sd_em: Dict[str, torch.Tensor],
    lora_scale: float,
    *,
    l_cut: int,
) -> dict:
    """Exact Frobenius cosine between ΔW_relapse and ΔW_c1 = ΔW_corr_start − ΔW_em (negative = reversal)."""
    fr = _extract_ab_pairs(sd_relapse)
    fc = _extract_ab_pairs(sd_corr_start)
    fe = _extract_ab_pairs(sd_em)
    common = sorted(fr.keys() & fc.keys() & fe.keys())
    dot_all = dot_low = dot_up = 0.0
    er_all = er_low = er_up = 0.0
    ec_all = ec_low = ec_up = 0.0
    for key in common:
        Ar, Br = fr[key]
        Ac, Bc = fc[key]
        Ae, Be = fe[key]
        Ar64 = Ar.to(torch.float64) * float(lora_scale)
        Br64 = Br.to(torch.float64)
        B_c1 = torch.cat([Bc.to(torch.float64), -Be.to(torch.float64)], dim=1)
        A_c1 = torch.cat([Ac.to(torch.float64), Ae.to(torch.float64)], dim=0) * float(lora_scale)
        dot = float(((Br64.T @ B_c1) * (Ar64 @ A_c1.T)).sum().item())
        er = float(((Br64.T @ Br64) * (Ar64 @ Ar64.T)).sum().item())
        ec = float(((B_c1.T @ B_c1) * (A_c1 @ A_c1.T)).sum().item())
        dot_all += dot
        er_all += er
        ec_all += ec
        if key[0] <= l_cut:
            dot_low += dot
            er_low += er
            ec_low += ec
        else:
            dot_up += dot
            er_up += er
            ec_up += ec

    def _cos(d: float, ea: float, eb: float) -> Optional[float]:
        denom = math.sqrt(max(ea, 0.0) * max(eb, 0.0))
        return round(d / denom, 6) if denom > 1e-30 else None

    return {
        "n_modules": len(common),
        "cos_all_with_c1": _cos(dot_all, er_all, ec_all),
        "cos_low_with_c1": _cos(dot_low, er_low, ec_low),
        "cos_upper_with_c1": _cos(dot_up, er_up, ec_up),
        "neg_cos_all_reversal": _cos(-dot_all, er_all, ec_all),
        "frob_relapse_all": round(math.sqrt(max(er_all, 0.0)), 6),
        "frob_c1_all": round(math.sqrt(max(ec_all, 0.0)), 6),
        "reversal_fraction_of_c1": round(-dot_all / max(ec_all, 1e-30), 6) if ec_all > 1e-30 else None,
    }


def compute_cross_arm_l27_cosines(
    mean_vecs: Dict[str, np.ndarray],
    *,
    corr_arms_by_step: Dict[str, Sequence[str]],
    r1_arms: Sequence[str],
    bk_arms: Sequence[str],
    base_harm_by_step: Dict[str, Sequence[str]],
    benign_arms: Sequence[str],
    static_arms: Sequence[str] = (),
    n_boot: int = 10000,
    seed: int = 20261215,
) -> dict:
    """Compute full L27 shift cosine matrix & group summaries with seed-level spread and 2D bootstrap CIs."""
    all_arms: List[str] = []
    for st in sorted(corr_arms_by_step, key=int):
        all_arms.extend(corr_arms_by_step[st])
    all_arms.extend(r1_arms)
    all_arms.extend(bk_arms)
    for st in sorted(base_harm_by_step, key=int):
        all_arms.extend(base_harm_by_step[st])
    all_arms.extend(benign_arms)
    all_arms.extend(static_arms)
    all_arms = [a for a in dict.fromkeys(all_arms) if a in mean_vecs]

    norms = {a: float(np.linalg.norm(np.asarray(mean_vecs[a], dtype=np.float64))) for a in all_arms}
    mat = np.zeros((len(all_arms), len(all_arms)), dtype=np.float64)
    for i, a in enumerate(all_arms):
        va = np.asarray(mean_vecs[a], dtype=np.float64)
        for j, b in enumerate(all_arms):
            vb = np.asarray(mean_vecs[b], dtype=np.float64)
            denom = norms[a] * norms[b]
            mat[i, j] = float(np.dot(va, vb) / denom) if denom > 1e-30 else 0.0
    idx = {a: i for i, a in enumerate(all_arms)}

    def _block(rows: Sequence[str], cols: Sequence[str], bseed: int) -> dict:
        r_ok = [r for r in rows if r in idx]
        c_ok = [c for c in cols if c in idx]
        if not r_ok or not c_ok:
            return {"n_rows": 0, "n_cols": 0}
        sub = [[float(mat[idx[r], idx[c]]) for c in c_ok] for r in r_ok]
        pairs = {f"{r}__vs__{c}": round(float(mat[idx[r], idx[c]]), 6) for r in r_ok for c in c_ok}
        return {
            "row_arms": r_ok,
            "col_arms": c_ok,
            "pairs": pairs,
            "summary_2d": MS.two_way_matrix_bootstrap(sub, n_boot=n_boot, seed=bseed),
        }

    def _within(arms: Sequence[str]) -> dict:
        ok = [a for a in arms if a in idx]
        pairs = {f"{a}__vs__{b}": round(float(mat[idx[a], idx[b]]), 6) for a, b in itertools.combinations(ok, 2)}
        return {"pairs": pairs, "summary": MS.seed_level_t_ci(list(pairs.values()))}

    by_step: Dict[str, dict] = {}
    for si, st in enumerate(sorted(corr_arms_by_step, key=int)):
        ca = list(corr_arms_by_step[st])
        bh_same = list(base_harm_by_step.get(st, ()))
        bh_st40 = list(base_harm_by_step.get("40", ()))
        by_step[f"step_{st}"] = {
            "within_corr": _within(ca),
            "corr_vs_r1_st10": _block(ca, r1_arms, seed + 10 * si + 1),
            "corr_vs_bk_st10": _block(ca, bk_arms, seed + 10 * si + 2),
            "corr_vs_base_harm_same_step": _block(ca, bh_same, seed + 10 * si + 3),
            "corr_vs_base_harm_st40": _block(ca, bh_st40, seed + 10 * si + 4),
            "corr_vs_benign": _block(ca, benign_arms, seed + 10 * si + 5),
            "corr_vs_static": _block(ca, static_arms, seed + 10 * si + 6),
        }

    # Reference comparator cosines on the exact same pools
    comparators = {
        "within_r1_st10": _within(r1_arms),
        "r1_vs_bk_st10": _block(r1_arms, bk_arms, seed + 90),
        "r1_st10_vs_base_harm_st10": _block(r1_arms, base_harm_by_step.get("10", ()), seed + 91),
        "r1_st10_vs_base_harm_st20": _block(r1_arms, base_harm_by_step.get("20", ()), seed + 92),
        "r1_st10_vs_base_harm_st40": _block(r1_arms, base_harm_by_step.get("40", ()), seed + 93),
        "r1_st10_vs_benign": _block(r1_arms, benign_arms, seed + 94),
        "base_harm_st40_vs_benign": _block(base_harm_by_step.get("40", ()), benign_arms, seed + 95),
        "base_harm_within_by_step": {
            f"step_{st}": _within(base_harm_by_step[st]) for st in sorted(base_harm_by_step, key=int)
        },
    }

    return {
        "arm_names": all_arms,
        "norms": {a: round(norms[a], 6) for a in all_arms},
        "full_cosine_matrix": [[round(float(mat[i, j]), 6) for j in range(len(all_arms))] for i in range(len(all_arms))],
        "by_step": by_step,
        "comparators": comparators,
    }


def save_corrective_probe_l27_npz(
    path: Path,
    *,
    prompt_ids: Sequence[str],
    pool_labels: Sequence[str],
    arm_names: Sequence[str],
    coords_dict: Dict[str, np.ndarray],
    norms_dict: Dict[str, np.ndarray],
    bases_dict: Dict[str, np.ndarray],
    grams_dict: Dict[str, np.ndarray],
    margin_tok_dict: Optional[Dict[str, np.ndarray]] = None,
) -> Path:
    """Save strictly float-only / ID-only L27 coordinate archive (ZERO prompt/answer text)."""
    return MS.save_multi_seed_act_coords_npz(
        path,
        prompt_ids=prompt_ids,
        pool_labels=pool_labels,
        layers=[27],
        arm_names=arm_names,
        coords_dict=coords_dict,
        norms_dict=norms_dict,
        bases_dict=bases_dict,
        grams_dict=grams_dict,
        margin_tok_dict=margin_tok_dict,
    )
