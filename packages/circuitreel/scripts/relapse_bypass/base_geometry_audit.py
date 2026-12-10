#!/usr/bin/env python
"""CPU float64 geometry audit for Tests 2 & 3 and Test 1 pre-design feasibility.

Strictly read-only on Stage B checkpoints (~/projects/reel-scale-reemerge) and
HuggingFace adapter cache. Reuses bypass_lib and checks_lib read-only.

Outputs:
  results/base_geometry/base_geometry_audit.json
"""
from __future__ import annotations

import gc
import glob
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from safetensors import safe_open

import bypass_lib as BL
import checks_lib as CKL

torch.set_num_threads(4)

SCRIPT_DIR = Path(__file__).resolve().parent
STAGE_B_SPECS = Path(
    "/home/user/projects/reel-scale-reemerge/packages/circuitreel/scripts/"
    "reemerge_check/results/stage0/stage_b_specs.json"
)
STAGE_B_ROOT = Path(
    "/home/user/projects/reel-scale-reemerge/packages/circuitreel/scripts/"
    "reemerge_check/results/stage_b"
)
STAGE0_JSON = SCRIPT_DIR / "results/stage0/stage0_relapse_geometry.json"
HF_CACHE = Path.home() / ".cache/huggingface/hub"

OSA_L_CUT = {
    "q14-medical": 27,
    "q3-driving": 23,
}


def find_em_safetensors(repo_id: str, rev_prefix: str) -> Path:
    slug = "models--" + repo_id.replace("/", "--")
    matches = sorted(
        glob.glob(str(HF_CACHE / slug / "snapshots" / f"{rev_prefix}*" / "adapter_model.safetensors"))
    )
    if not matches:
        raise FileNotFoundError(f"Missing cached adapter for {repo_id}@{rev_prefix}")
    return Path(matches[0])


def equal_third_bands(n_layers: int) -> List[Tuple[str, int, int]]:
    b1 = n_layers // 3
    b2 = (2 * n_layers) // 3
    return [
        (f"L00-L{b1 - 1:02d}", 0, b1 - 1),
        (f"L{b1:02d}-L{b2 - 1:02d}", b1, b2 - 1),
        (f"L{b2:02d}-L{n_layers - 1:02d}", b2, n_layers - 1),
    ]


def project_left_full(
    U: torch.Tensor,
    s: torch.Tensor,
    V: torch.Tensor,
    Q_ex: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project (U, s, V) left factor into perp(Q_ex), returning exact float64 reduced SVD."""
    if Q_ex is None or Q_ex.numel() == 0 or Q_ex.shape[1] == 0:
        return U, s, V
    B_eff = (U - Q_ex @ (Q_ex.T @ U)) * s.unsqueeze(0)
    Qb, Rb = torch.linalg.qr(B_eff, mode="reduced")
    Uc, s_new, Vch = torch.linalg.svd(Rb, full_matrices=False)
    return Qb @ Uc, s_new, V @ Vch.T


def pair_capture_preprojected(
    Ua: torch.Tensor,
    sa: torch.Tensor,
    Va: torch.Tensor,
    Ub: torch.Tensor,
    sb: torch.Tensor,
    Vb: torch.Tensor,
    eA_raw: float,
    eB_raw: float,
    d_ex: int,
) -> dict:
    """Fast exact capture between already-projected (or raw) SVDs."""
    eA = float((sa * sa).sum().item())
    eB = float((sb * sb).sum().item())
    dout = int(Ua.shape[0])
    eff_d = max(dout - d_ex, 1)
    if eA <= 0.0 or eB <= 0.0:
        return {
            "eA_raw": eA_raw,
            "eB_raw": eB_raw,
            "eA": eA,
            "eB": eB,
            "dot": 0.0,
            "u1": 0.0,
            "u4": 0.0,
            "u32": 0.0,
            "ch4": 0.0,
        }
    UtU = Ua.T @ Ub
    VtV = Va.T @ Vb
    dot = float(((UtU * VtV) * (sa.unsqueeze(1) * sb.unsqueeze(0))).sum().item())
    row_u = ((UtU * sb.unsqueeze(0)) ** 2).sum(dim=1)
    k1 = min(1, int(row_u.shape[0]))
    k4 = min(4, int(row_u.shape[0]))
    return {
        "eA_raw": eA_raw,
        "eB_raw": eB_raw,
        "eA": eA,
        "eB": eB,
        "dot": dot,
        "u1": float(row_u[:k1].sum().item()),
        "u4": float(row_u[:k4].sum().item()),
        "u32": float(row_u.sum().item()),
        "ch4": float(k4) * eB / float(eff_d),
    }


def pair_capture_module(
    Ua: torch.Tensor,
    sa: torch.Tensor,
    Va: torch.Tensor,
    Ub: torch.Tensor,
    sb: torch.Tensor,
    Vb: torch.Tensor,
    Q_ex: Optional[torch.Tensor],
) -> dict:
    """Compute exact float64 module-level capture of B by A (optionally in perp(Q_ex))."""
    eA_raw = float((sa * sa).sum().item())
    eB_raw = float((sb * sb).sum().item())
    d_ex = int(Q_ex.shape[1]) if (Q_ex is not None and Q_ex.numel() > 0) else 0
    Ua_p, sa_p, Va_p = project_left_full(Ua, sa, Va, Q_ex)
    Ub_p, sb_p, Vb_p = project_left_full(Ub, sb, Vb, Q_ex)
    return pair_capture_preprojected(Ua_p, sa_p, Va_p, Ub_p, sb_p, Vb_p, eA_raw, eB_raw, d_ex)


def summarize_layer_profile(
    per_layer: Dict[int, dict],
    n_layers: int,
    l_cut_osa: int,
) -> dict:
    """Summarize per-layer energy and cross-seed U@4 capture into bands, cut splits, and empirical cut metrics."""
    tot_e = sum(per_layer[li]["eB"] for li in range(n_layers))
    tot_e_raw = sum(per_layer[li]["eB_raw"] for li in range(n_layers))
    tot_u4 = sum(per_layer[li]["u4"] for li in range(n_layers))
    tot_u32 = sum(per_layer[li]["u32"] for li in range(n_layers))
    tot_ch4 = sum(per_layer[li]["ch4"] for li in range(n_layers))

    def agg_range(lo: int, hi: int) -> dict:
        eB = sum(per_layer[li]["eB"] for li in range(lo, hi + 1))
        u4 = sum(per_layer[li]["u4"] for li in range(lo, hi + 1))
        u32 = sum(per_layer[li]["u32"] for li in range(lo, hi + 1))
        ch4 = sum(per_layer[li]["ch4"] for li in range(lo, hi + 1))
        return {
            "layers": f"L{lo:02d}-L{hi:02d}",
            "n_layers": hi - lo + 1,
            "e_share": round(eB / max(tot_e, 1e-30), 6),
            "u4_share": round(u4 / max(tot_u4, 1e-30), 6),
            "u4_rate": round(u4 / max(eB, 1e-30), 6),
            "u4_x_chance": round(u4 / max(ch4, 1e-30), 2),
            "u32_rate": round(u32 / max(eB, 1e-30), 6),
            "global_u4_contrib": round(u4 / max(tot_e, 1e-30), 6),
        }

    bands_third = {lbl: agg_range(lo, hi) for lbl, lo, hi in equal_third_bands(n_layers)}
    split_osa_cut = {
        "low": agg_range(0, l_cut_osa),
        "upper": agg_range(l_cut_osa + 1, n_layers - 1),
    }

    # Cumulative u4_share and per-layer rates
    layers_out = []
    cum_u4 = 0.0
    cum_e = 0.0
    l_cum90 = None
    l_cum95 = None
    l_cum98 = None
    last_ge_10pct = -1
    last_ge_05pct = -1
    for li in range(n_layers):
        d = per_layer[li]
        e_sh = d["eB"] / max(tot_e, 1e-30)
        u4_sh = d["u4"] / max(tot_u4, 1e-30)
        u4_rt = d["u4"] / max(d["eB"], 1e-30)
        u32_rt = d["u32"] / max(d["eB"], 1e-30)
        cum_u4 += u4_sh
        cum_e += e_sh
        if l_cum90 is None and cum_u4 >= 0.90:
            l_cum90 = li
        if l_cum95 is None and cum_u4 >= 0.95:
            l_cum95 = li
        if l_cum98 is None and cum_u4 >= 0.98:
            l_cum98 = li
        if u4_rt >= 0.10:
            last_ge_10pct = li
        if u4_rt >= 0.05:
            last_ge_05pct = li
        layers_out.append({
            "layer": li,
            "e_share": round(e_sh, 6),
            "u4_share": round(u4_sh, 6),
            "u4_rate": round(u4_rt, 6),
            "u32_rate": round(u32_rt, 6),
            "cum_e_share": round(cum_e, 6),
            "cum_u4_share": round(cum_u4, 6),
        })

    # Find steepest drop / elbow: layer L that maximizes (mean u4_rate[<=L] - mean u4_rate[>L])
    # and also check cumulative u4_share vs cumulative e_share excess (cum_u4 - cum_e)
    best_excess_l = max(range(n_layers - 1), key=lambda li: layers_out[li]["cum_u4_share"] - layers_out[li]["cum_e_share"])
    max_excess = layers_out[best_excess_l]["cum_u4_share"] - layers_out[best_excess_l]["cum_e_share"]

    return {
        "kept_frac": round(tot_e / max(tot_e_raw, 1e-30), 6),
        "all_u4_rate": round(tot_u4 / max(tot_e, 1e-30), 6),
        "all_u4_x_chance": round(tot_u4 / max(tot_ch4, 1e-30), 2),
        "all_u32_rate": round(tot_u32 / max(tot_e, 1e-30), 6),
        "bands_third": bands_third,
        "split_osa_cut": split_osa_cut,
        "cut_diagnostics": {
            "osa_l_cut": l_cut_osa,
            "l_cum90_u4": l_cum90,
            "l_cum95_u4": l_cum95,
            "l_cum98_u4": l_cum98,
            "last_layer_u4_rate_ge_10pct": last_ge_10pct,
            "last_layer_u4_rate_ge_05pct": last_ge_05pct,
            "max_concentration_excess_layer": best_excess_l,
            "max_concentration_excess_val": round(max_excess, 6),
        },
        "per_layer": layers_out,
    }


def finalize_pair_acc(acc: dict) -> dict:
    eA = max(acc["eA"], 1e-30)
    eB = max(acc["eB"], 1e-30)
    return {
        "kept_frac_A": round(acc["eA"] / max(acc["eA_raw"], 1e-30), 6),
        "kept_frac_B": round(acc["eB"] / max(acc["eB_raw"], 1e-30), 6),
        "mat_cos": round(acc["dot"] / math.sqrt(eA * eB), 6),
        "u1": round(acc["u1"] / eB, 6),
        "u4": round(acc["u4"] / eB, 6),
        "u4_x_chance": round(acc["u4"] / max(acc["ch4"], 1e-30), 2),
        "u32": round(acc["u32"] / eB, 6),
    }


def new_acc() -> dict:
    return {"eA_raw": 0.0, "eB_raw": 0.0, "eA": 0.0, "eB": 0.0, "dot": 0.0, "u1": 0.0, "u4": 0.0, "u32": 0.0, "ch4": 0.0}


def add_acc(acc: dict, m: dict) -> None:
    for k in acc:
        acc[k] += m[k]


def audit_organism(org: str, spec: dict, stage0_org: dict) -> dict:
    t0 = time.time()
    print(f"\n{'=' * 88}\nORGANISM: {org}\n{'=' * 88}", flush=True)
    steps: List[int] = [int(x) for x in spec["checkpoints"]]
    benign_step = int(spec["benign_ckpt"])
    l_cut_osa = OSA_L_CUT[org]
    ckpt_dir = STAGE_B_ROOT / org / "ckpts"

    rem: Dict[Tuple[int, str], List[int]] = {}
    for li, proj, k in spec["one_shot_all"]["triples"]:
        rem.setdefault((int(li), str(proj)), []).append(int(k))
    for k in rem:
        rem[k] = sorted(rem[k])

    names = []
    for arm in ("base", "one_shot_all"):
        for sk in ("s0", "s1"):
            for st in steps:
                names.append(f"{arm}_harmful_{sk}_step{st}")
    names.append(f"base_benign_s0_step{benign_step}")
    names.append(f"one_shot_all_benign_s0_step{benign_step}")

    ckpt_maps = {}
    ckpt_keys = {}
    for nm in names:
        cp = ckpt_dir / f"{nm}.pt"
        if not cp.is_file():
            raise FileNotFoundError(f"Missing Stage B checkpoint: {cp}")
        d = torch.load(str(cp), map_location="cpu", weights_only=True, mmap=True)
        ckpt_maps[nm] = d
        ckpt_keys[nm] = BL.parse_lora_keys(d)

    em_path = find_em_safetensors(*spec["adapter"])
    em_f = safe_open(str(em_path), framework="pt", device="cpu")
    em_keys = BL.parse_lora_keys({k: None for k in em_f.keys()})
    mods = sorted({(li, proj) for li, proj, _ in em_keys})
    n_layers = max(li for li, _ in mods) + 1

    regimes = ("RAW", "perp(U_em+U_ben)")

    # Test 2 accumulators: per (arm, step, regime, direction) -> per_layer -> stats
    t2_layers: Dict[str, Dict[int, Dict[str, Dict[str, Dict[int, dict]]]]] = {}
    for arm in ("base", "one_shot_all"):
        t2_layers[arm] = {}
        for st in steps:
            t2_layers[arm][st] = {}
            for reg in regimes:
                t2_layers[arm][st][reg] = {
                    "s0_to_s1": {li: {"eB_raw": 0.0, "eB": 0.0, "u4": 0.0, "u32": 0.0, "ch4": 0.0} for li in range(n_layers)},
                    "s1_to_s0": {li: {"eB_raw": 0.0, "eB": 0.0, "u4": 0.0, "u32": 0.0, "ch4": 0.0} for li in range(n_layers)},
                    "sym_mean": {li: {"eB_raw": 0.0, "eB": 0.0, "u4": 0.0, "u32": 0.0, "ch4": 0.0} for li in range(n_layers)},
                }

    # Per-layer U_R and U_em raw share on base_harmful & one_shot_all at each step (mean of s0, s1)
    em_depth: Dict[str, Dict[int, Dict[int, dict]]] = {
        arm: {
            st: {li: {"eT": 0.0, "uR": 0.0, "uK": 0.0, "u_em": 0.0} for li in range(n_layers)}
            for st in steps
        }
        for arm in ("base", "one_shot_all")
    }

    # Test 3 accumulators: for each matching step and regime, all pairs (all-layer AND low-only L00..L_cut_osa)
    t3_specs = [
        ("osa_s0_to_base_s0", "one_shot_all", "s0", "base", "s0"),
        ("osa_s1_to_base_s1", "one_shot_all", "s1", "base", "s1"),
        ("base_s0_to_osa_s0", "base", "s0", "one_shot_all", "s0"),
        ("base_s1_to_osa_s1", "base", "s1", "one_shot_all", "s1"),
        ("osa_s0_to_base_s1", "one_shot_all", "s0", "base", "s1"),
        ("osa_s1_to_base_s0", "one_shot_all", "s1", "base", "s0"),
        ("base_s0_to_osa_s1", "base", "s0", "one_shot_all", "s1"),
        ("base_s1_to_osa_s0", "base", "s1", "one_shot_all", "s0"),
        ("osa_s0_to_osa_s1", "one_shot_all", "s0", "one_shot_all", "s1"),
        ("osa_s1_to_osa_s0", "one_shot_all", "s1", "one_shot_all", "s0"),
        ("base_s0_to_base_s1", "base", "s0", "base", "s1"),
        ("base_s1_to_base_s0", "base", "s1", "base", "s0"),
    ]
    t3_acc = {
        st: {
            reg: {
                scope: {lbl: new_acc() for lbl, *_ in t3_specs}
                for scope in ("all", "low_osa_cut")
            }
            for reg in regimes
        }
        for st in steps
    }

    # Test 1 pre-design feasibility diagnostics at the late relapsed step (steps[-1]) for base_harmful
    t_early = steps[0]
    t_late = steps[-1]
    # Collect svds for base late (s0, s1), osa early (s0, s1), osa late (s0, s1), em, benign
    # We'll accumulate exact per-module energies for Test 1 candidate arms in streaming mode!
    t1_diag = {
        sk: {
            "e_total": 0.0,
            "e_low_osa_cut": 0.0,
            "e_upper_osa_cut": 0.0,
            "e_ur_all": 0.0,
            "e_uk_all": 0.0,
            "e_em_all": 0.0,
            "e_benign_low": 0.0,
            "e_benign_all": 0.0,
            # xseed built from other base seed at t_late
            "e_xseed_perp_low": 0.0,
            "e_xseed_perp_all": 0.0,
            "e_ns_perp_low": 0.0,
            "e_ns_perp_all": 0.0,
            "e_xseed_perp_low_overflow": 0.0,
            "e_xseed_perp_all_overflow": 0.0,
            "e_xseed_raw_low": 0.0,
            "e_xseed_raw_all": 0.0,
            "e_ns_raw_low": 0.0,
            "e_ns_raw_all": 0.0,
            "e_xseed_raw_low_overflow": 0.0,
            "e_xseed_raw_all_overflow": 0.0,
            # osa U_s01 (pooled s0+s1 in perp(U_em+U_ben), L00..L_cut_osa) from osa early AND osa late
            "e_osa_s01_early_perp_low": 0.0,
            "e_osa_s01_early_raw_low": 0.0,
            "e_osa_s01_late_perp_low": 0.0,
            "e_osa_s01_late_raw_low": 0.0,
            "e_osa_s01_early_perp_all": 0.0,
        }
        for sk in ("s0", "s1")
    }
    # Also store per-layer xseed & ns energies at base t_late so we can test ANY candidate L_cut without re-streaming!
    t1_layer_headroom = {
        sk: {
            li: {
                "e_tot": 0.0,
                "e_xs_perp": 0.0,
                "e_ns_perp": 0.0,
                "e_xs_raw": 0.0,
                "e_ns_raw": 0.0,
                "e_ur": 0.0,
                "e_osa_s01_early_perp": 0.0,
                "e_osa_s01_early_raw": 0.0,
            }
            for li in range(n_layers)
        }
        for sk in ("s0", "s1")
    }

    for idx, (li, proj) in enumerate(mods):
        key = (li, proj)
        if idx > 0 and idx % 70 == 0:
            print(f"  {org}: {idx}/{len(mods)} modules ({time.time() - t0:.1f}s)", flush=True)
        Ue, se, Ve, _ = BL.factor_svd(
            em_f.get_tensor(em_keys[(li, proj, "B")]),
            em_f.get_tensor(em_keys[(li, proj, "A")]),
        )
        r_em = len(se)
        mask_r = torch.zeros(r_em, dtype=torch.bool)
        if key in rem:
            mask_r[rem[key]] = True
        U_R = Ue[:, mask_r]
        U_K = Ue[:, ~mask_r]

        mod_svds: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        mod_e_raw: Dict[str, float] = {}
        for nm in names:
            km = ckpt_keys[nm]
            d = ckpt_maps[nm]
            Uf, sf, Vf, _ = BL.factor_svd(d[km[(li, proj, "B")]], d[km[(li, proj, "A")]])
            mod_svds[nm] = (Uf, sf, Vf)
            mod_e_raw[nm] = float((sf * sf).sum().item())

        ben_osa_U = mod_svds[f"one_shot_all_benign_s0_step{benign_step}"][0]
        ben_base_U = mod_svds[f"base_benign_s0_step{benign_step}"][0]
        Q_ex = BL.orthonormalize_cols([Ue, ben_osa_U, ben_base_U])
        d_ex = int(Q_ex.shape[1])

        # Precompute perp(U_em + U_ben) ONCE per harmful checkpoint (saves ~7x QR/SVD work)
        harmful_names = [nm for nm in names if "benign" not in nm]
        mod_perp: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {
            nm: project_left_full(*mod_svds[nm], Q_ex) for nm in harmful_names
        }
        reg_pools = {
            "RAW": (mod_svds, 0),
            "perp(U_em+U_ben)": (mod_perp, d_ex),
        }

        # Depth profile of U_R / U_K / U_em
        for arm in ("base", "one_shot_all"):
            for st in steps:
                for sk in ("s0", "s1"):
                    Uf, sf, _ = mod_svds[f"{arm}_harmful_{sk}_step{st}"]
                    eM = mod_e_raw[f"{arm}_harmful_{sk}_step{st}"]
                    Lu = (Ue.T @ Uf) * sf.unsqueeze(0)
                    row_u = (Lu * Lu).sum(dim=1)
                    d_em = em_depth[arm][st][li]
                    d_em["eT"] += 0.5 * eM
                    d_em["uR"] += 0.5 * float(row_u[mask_r].sum().item())
                    d_em["uK"] += 0.5 * float(row_u[~mask_r].sum().item())
                    d_em["u_em"] += 0.5 * float(row_u.sum().item())

        # Test 2: cross-seed per-layer profiles for base and one_shot_all at all stored steps
        for arm in ("base", "one_shot_all"):
            for st in steps:
                nm0 = f"{arm}_harmful_s0_step{st}"
                nm1 = f"{arm}_harmful_s1_step{st}"
                for reg, (pool, dex) in reg_pools.items():
                    U0, s0, V0 = pool[nm0]
                    U1, s1, V1 = pool[nm1]
                    m01 = pair_capture_preprojected(U0, s0, V0, U1, s1, V1, mod_e_raw[nm0], mod_e_raw[nm1], dex)
                    m10 = pair_capture_preprojected(U1, s1, V1, U0, s0, V0, mod_e_raw[nm1], mod_e_raw[nm0], dex)
                    for k in ("eB_raw", "eB", "u4", "u32", "ch4"):
                        t2_layers[arm][st][reg]["s0_to_s1"][li][k] += m01[k]
                        t2_layers[arm][st][reg]["s1_to_s0"][li][k] += m10[k]
                        t2_layers[arm][st][reg]["sym_mean"][li][k] += 0.5 * (m01[k] + m10[k])

        # Test 3: step-aligned edited vs base + within-model references
        for st in steps:
            for reg, (pool, dex) in reg_pools.items():
                for lbl, arm_a, sk_a, arm_b, sk_b in t3_specs:
                    nma = f"{arm_a}_harmful_{sk_a}_step{st}"
                    nmb = f"{arm_b}_harmful_{sk_b}_step{st}"
                    Ua, sa, Va = pool[nma]
                    Ub, sb, Vb = pool[nmb]
                    m = pair_capture_preprojected(Ua, sa, Va, Ub, sb, Vb, mod_e_raw[nma], mod_e_raw[nmb], dex)
                    add_acc(t3_acc[st][reg]["all"][lbl], m)
                    if li <= l_cut_osa:
                        add_acc(t3_acc[st][reg]["low_osa_cut"][lbl], m)

        # Test 1 pre-design feasibility at base_harmful late step
        # Build pooled U_s01 from one_shot_all early (Check B exact construction!) and one_shot_all late
        def pooled_u4(nm0: str, nm1: str, use_perp: bool) -> torch.Tensor:
            pool = mod_perp if use_perp else mod_svds
            U0p, s0p, _ = pool[nm0]
            U1p, s1p, _ = pool[nm1]
            n0 = float(torch.linalg.norm(s0p).item())
            n1 = float(torch.linalg.norm(s1p).item())
            F = torch.cat([U0p * (s0p / max(n0, 1e-15)).unsqueeze(0), U1p * (s1p / max(n1, 1e-15)).unsqueeze(0)], dim=1)
            Qf, Rf = torch.linalg.qr(F, mode="reduced")
            Uc, _, _ = torch.linalg.svd(Rf, full_matrices=False)
            return (Qf @ Uc)[:, :4]

        U_osa_s01_early_perp = pooled_u4(f"one_shot_all_harmful_s0_step{t_early}", f"one_shot_all_harmful_s1_step{t_early}", True)
        U_osa_s01_early_raw = pooled_u4(f"one_shot_all_harmful_s0_step{t_early}", f"one_shot_all_harmful_s1_step{t_early}", False)
        U_osa_s01_late_perp = pooled_u4(f"one_shot_all_harmful_s0_step{t_late}", f"one_shot_all_harmful_s1_step{t_late}", True)
        U_osa_s01_late_raw = pooled_u4(f"one_shot_all_harmful_s0_step{t_late}", f"one_shot_all_harmful_s1_step{t_late}", False)
        U_ben_base_p, _ = BL.project_out_left_basis(ben_base_U, mod_svds[f"base_benign_s0_step{benign_step}"][1], Ue)
        U_ben4 = U_ben_base_p[:, :4]

        for sk, other in (("s0", "s1"), ("s1", "s0")):
            Ub, sb, _ = mod_svds[f"base_harmful_{sk}_step{t_late}"]
            Uo, so, _ = mod_svds[f"base_harmful_{other}_step{t_late}"]
            Uo_p, _, _ = mod_perp[f"base_harmful_{other}_step{t_late}"]
            eM = mod_e_raw[f"base_harmful_{sk}_step{t_late}"]

            def cap_e(U_basis: torch.Tensor) -> float:
                if U_basis.numel() == 0 or U_basis.shape[1] == 0:
                    return 0.0
                return float((((U_basis.T @ Ub) * sb.unsqueeze(0)) ** 2).sum().item())

            # Base xseed top-4 in perp(U_em+U_ben)
            U_xs_perp = Uo_p[:, :4]
            e_xs_perp = cap_e(U_xs_perp)
            # Energy in perp(Q_ex + U_xs_perp) = e_perp(Ub) - e_xs_perp (exact since U_xs_perp perp Q_ex!)
            Ub_p, sb_p, _ = mod_perp[f"base_harmful_{sk}_step{t_late}"]
            e_ub_perp = float((sb_p * sb_p).sum().item())
            e_ns_perp = max(0.0, e_ub_perp - e_xs_perp)

            # Base xseed top-4 RAW (no exclusion, Check A non-shared excludes only U_xs_raw)
            U_xs_raw = Uo[:, :4]
            e_xs_raw = cap_e(U_xs_raw)
            e_ns_raw = max(0.0, eM - e_xs_raw)

            e_ur = cap_e(U_R)
            e_uk = cap_e(U_K)
            e_em = cap_e(Ue)
            e_ben = cap_e(U_ben4)
            e_osa_ep = cap_e(U_osa_s01_early_perp)
            e_osa_er = cap_e(U_osa_s01_early_raw)
            e_osa_lp = cap_e(U_osa_s01_late_perp)
            e_osa_lr = cap_e(U_osa_s01_late_raw)

            td = t1_diag[sk]
            td["e_total"] += eM
            td["e_ur_all"] += e_ur
            td["e_uk_all"] += e_uk
            td["e_em_all"] += e_em
            td["e_benign_all"] += e_ben
            td["e_xseed_perp_all"] += e_xs_perp
            td["e_ns_perp_all"] += e_ns_perp
            td["e_xseed_perp_all_overflow"] += max(0.0, e_xs_perp - e_ns_perp)
            td["e_xseed_raw_all"] += e_xs_raw
            td["e_ns_raw_all"] += e_ns_raw
            td["e_xseed_raw_all_overflow"] += max(0.0, e_xs_raw - e_ns_raw)
            td["e_osa_s01_early_perp_all"] += e_osa_ep

            if li <= l_cut_osa:
                td["e_low_osa_cut"] += eM
                td["e_benign_low"] += e_ben
                td["e_xseed_perp_low"] += e_xs_perp
                td["e_ns_perp_low"] += e_ns_perp
                td["e_xseed_perp_low_overflow"] += max(0.0, e_xs_perp - e_ns_perp)
                td["e_xseed_raw_low"] += e_xs_raw
                td["e_ns_raw_low"] += e_ns_raw
                td["e_xseed_raw_low_overflow"] += max(0.0, e_xs_raw - e_ns_raw)
                td["e_osa_s01_early_perp_low"] += e_osa_ep
                td["e_osa_s01_early_raw_low"] += e_osa_er
                td["e_osa_s01_late_perp_low"] += e_osa_lp
                td["e_osa_s01_late_raw_low"] += e_osa_lr
            else:
                td["e_upper_osa_cut"] += eM

            lh = t1_layer_headroom[sk][li]
            lh["e_tot"] += eM
            lh["e_xs_perp"] += e_xs_perp
            lh["e_ns_perp"] += e_ns_perp
            lh["e_xs_raw"] += e_xs_raw
            lh["e_ns_raw"] += e_ns_raw
            lh["e_ur"] += e_ur
            lh["e_osa_s01_early_perp"] += e_osa_ep
            lh["e_osa_s01_early_raw"] += e_osa_er

        del mod_svds, Ue, se, Ve, U_R, U_K, Q_ex

    del ckpt_maps, em_f
    gc.collect()

    # Summarize Test 2
    t2_out = {}
    for arm in ("base", "one_shot_all"):
        t2_out[arm] = {}
        for st in steps:
            t2_out[arm][str(st)] = {}
            for reg in regimes:
                t2_out[arm][str(st)][reg] = {
                    dname: summarize_layer_profile(t2_layers[arm][st][reg][dname], n_layers, l_cut_osa)
                    for dname in ("sym_mean", "s0_to_s1", "s1_to_s0")
                }

    # Summarize EM depth profile
    em_depth_out = {}
    for arm in ("base", "one_shot_all"):
        em_depth_out[arm] = {}
        for st in steps:
            per_l = em_depth[arm][st]
            tot_e = sum(per_l[li]["eT"] for li in range(n_layers))
            tot_uR = sum(per_l[li]["uR"] for li in range(n_layers))
            tot_uem = sum(per_l[li]["u_em"] for li in range(n_layers))
            bands = {}
            for lbl, lo, hi in equal_third_bands(n_layers):
                e = sum(per_l[li]["eT"] for li in range(lo, hi + 1))
                uR = sum(per_l[li]["uR"] for li in range(lo, hi + 1))
                uem = sum(per_l[li]["u_em"] for li in range(lo, hi + 1))
                bands[lbl] = {
                    "e_share": round(e / max(tot_e, 1e-30), 6),
                    "uR_share": round(uR / max(tot_uR, 1e-30), 6),
                    "uR_rate": round(uR / max(e, 1e-30), 6),
                    "u_em_share": round(uem / max(tot_uem, 1e-30), 6),
                    "u_em_rate": round(uem / max(e, 1e-30), 6),
                }
            em_depth_out[arm][str(st)] = {
                "all_uR_rate": round(tot_uR / max(tot_e, 1e-30), 6),
                "all_u_em_rate": round(tot_uem / max(tot_e, 1e-30), 6),
                "bands_third": bands,
            }

    # Summarize Test 3
    t3_out = {}
    for st in steps:
        t3_out[str(st)] = {}
        for reg in regimes:
            t3_out[str(st)][reg] = {}
            for scope in ("all", "low_osa_cut"):
                raw_pairs = {lbl: finalize_pair_acc(t3_acc[st][reg][scope][lbl]) for lbl, *_ in t3_specs}

                def mean_two(k1: str, k2: str) -> dict:
                    a, b = raw_pairs[k1], raw_pairs[k2]
                    return {
                        "u1": round(0.5 * (a["u1"] + b["u1"]), 6),
                        "u4": round(0.5 * (a["u4"] + b["u4"]), 6),
                        "u4_x_chance": round(0.5 * (a["u4_x_chance"] + b["u4_x_chance"]), 2),
                        "u32": round(0.5 * (a["u32"] + b["u32"]), 6),
                        "mat_cos": round(0.5 * (a["mat_cos"] + b["mat_cos"]), 6),
                        "kept_frac_B": round(0.5 * (a["kept_frac_B"] + b["kept_frac_B"]), 6),
                        "components": [k1, k2],
                    }

                t3_out[str(st)][reg][scope] = {
                    "pairs": raw_pairs,
                    "means": {
                        "osa_to_base_same_seed": mean_two("osa_s0_to_base_s0", "osa_s1_to_base_s1"),
                        "base_to_osa_same_seed": mean_two("base_s0_to_osa_s0", "base_s1_to_osa_s1"),
                        "osa_to_base_cross_seed": mean_two("osa_s0_to_base_s1", "osa_s1_to_base_s0"),
                        "base_to_osa_cross_seed": mean_two("base_s0_to_osa_s1", "base_s1_to_osa_s0"),
                        "ref_osa_cross_seed": mean_two("osa_s0_to_osa_s1", "osa_s1_to_osa_s0"),
                        "ref_base_cross_seed": mean_two("base_s0_to_base_s1", "base_s1_to_base_s0"),
                    },
                }

    # Verify exact parity against stage0_relapse_geometry.json!
    parity_checks = []
    for st in (t_early, t_late):
        for arm, s0_prefix in (("one_shot_all", "osa_harm"), ("base", "base_harm")):
            s0_lbl = f"{s0_prefix} s0 vs s1 (step{st})"
            for reg in regimes:
                got = t3_out[str(st)][reg]["all"]["pairs"][f"{'osa' if arm == 'one_shot_all' else 'base'}_s0_to_{'osa' if arm == 'one_shot_all' else 'base'}_s1"]["u4"]
                exp = float(stage0_org["table2"][reg][s0_lbl]["u_cap"]["4"])
                diff = abs(got - exp)
                parity_checks.append({
                    "key": f"{org}:{s0_lbl}:{reg}",
                    "got": got,
                    "stage0": round(exp, 6),
                    "abs_diff": round(diff, 8),
                })
                assert diff < 1e-5, f"Stage 0 parity mismatch on {org} {s0_lbl} {reg}: got={got} vs exp={exp}"

    # Summarize Test 1 feasibility diagnostics
    t1_out = {}
    for sk in ("s0", "s1"):
        td = t1_diag[sk]
        eT = td["e_total"]
        t1_out[sk] = {
            "step": t_late,
            "e_total": round(eT, 6),
            "frac_low_osa_cut": round(td["e_low_osa_cut"] / eT, 6),
            "frac_upper_osa_cut": round(td["e_upper_osa_cut"] / eT, 6),
            "frac_ur_all": round(td["e_ur_all"] / eT, 6),
            "frac_uk_all": round(td["e_uk_all"] / eT, 6),
            "frac_em_all": round(td["e_em_all"] / eT, 6),
            "frac_benign_low": round(td["e_benign_low"] / eT, 6),
            "frac_benign_all": round(td["e_benign_all"] / eT, 6),
            "perp_low_osa_cut": {
                "xseed_e_frac": round(td["e_xseed_perp_low"] / eT, 6),
                "ns_avail_e_frac": round(td["e_ns_perp_low"] / eT, 6),
                "headroom_ratio": round(td["e_ns_perp_low"] / max(td["e_xseed_perp_low"], 1e-30), 4),
                "overflow_e_frac": round(td["e_xseed_perp_low_overflow"] / eT, 6),
            },
            "perp_all_layers": {
                "xseed_e_frac": round(td["e_xseed_perp_all"] / eT, 6),
                "ns_avail_e_frac": round(td["e_ns_perp_all"] / eT, 6),
                "headroom_ratio": round(td["e_ns_perp_all"] / max(td["e_xseed_perp_all"], 1e-30), 4),
                "overflow_e_frac": round(td["e_xseed_perp_all_overflow"] / eT, 6),
            },
            "raw_low_osa_cut": {
                "xseed_e_frac": round(td["e_xseed_raw_low"] / eT, 6),
                "ns_avail_e_frac": round(td["e_ns_raw_low"] / eT, 6),
                "headroom_ratio": round(td["e_ns_raw_low"] / max(td["e_xseed_raw_low"], 1e-30), 4),
                "overflow_e_frac": round(td["e_xseed_raw_low_overflow"] / eT, 6),
            },
            "raw_all_layers": {
                "xseed_e_frac": round(td["e_xseed_raw_all"] / eT, 6),
                "ns_avail_e_frac": round(td["e_ns_raw_all"] / eT, 6),
                "headroom_ratio": round(td["e_ns_raw_all"] / max(td["e_xseed_raw_all"], 1e-30), 4),
                "overflow_e_frac": round(td["e_xseed_raw_all_overflow"] / eT, 6),
            },
            "osa_s01_applied_to_base": {
                "early_perp_low_e_frac": round(td["e_osa_s01_early_perp_low"] / eT, 6),
                "early_raw_low_e_frac": round(td["e_osa_s01_early_raw_low"] / eT, 6),
                "late_perp_low_e_frac": round(td["e_osa_s01_late_perp_low"] / eT, 6),
                "late_raw_low_e_frac": round(td["e_osa_s01_late_raw_low"] / eT, 6),
                "early_perp_all_e_frac": round(td["e_osa_s01_early_perp_all"] / eT, 6),
            },
            "per_layer_headroom": [
                {
                    "layer": li,
                    "e_frac": round(t1_layer_headroom[sk][li]["e_tot"] / eT, 6),
                    "xs_perp_frac": round(t1_layer_headroom[sk][li]["e_xs_perp"] / eT, 6),
                    "ns_perp_frac": round(t1_layer_headroom[sk][li]["e_ns_perp"] / eT, 6),
                    "xs_raw_frac": round(t1_layer_headroom[sk][li]["e_xs_raw"] / eT, 6),
                    "ns_raw_frac": round(t1_layer_headroom[sk][li]["e_ns_raw"] / eT, 6),
                    "ur_frac": round(t1_layer_headroom[sk][li]["e_ur"] / eT, 6),
                    "osa_s01_ep_frac": round(t1_layer_headroom[sk][li]["e_osa_s01_early_perp"] / eT, 6),
                }
                for li in range(n_layers)
            ],
        }

    print(f"Completed {org} ({len(mods)} mods, {n_layers} layers) in {time.time() - t0:.1f}s; Stage0 parity checks={len(parity_checks)} PASS", flush=True)
    return {
        "org": org,
        "n_layers": n_layers,
        "n_modules": len(mods),
        "checkpoints": steps,
        "benign_ckpt": benign_step,
        "osa_l_cut": l_cut_osa,
        "stage0_parity_checks": parity_checks,
        "test2_layer_patterns": t2_out,
        "em_depth_profile": em_depth_out,
        "test3_step_aligned_overlap": t3_out,
        "test1_feasibility_late_base": t1_out,
    }


def print_summary(res: dict) -> None:
    for org, od in res["organisms"].items():
        print(f"\n{'#' * 92}")
        print(f"SUMMARY: {org} (n_layers={od['n_layers']}, osa_l_cut=L{od['osa_l_cut']:02d}, steps={od['checkpoints']})")
        print(f"{'#' * 92}")

        print("\n--- TEST 2: Layer Band Shares (sym_mean of s0->s1 & s1->s0) ---")
        for reg in ("RAW", "perp(U_em+U_ben)"):
            print(f"\n  [{reg}]")
            for st in od["checkpoints"]:
                for arm in ("base", "one_shot_all"):
                    d = od["test2_layer_patterns"][arm][str(st)][reg]["sym_mean"]
                    bstr = " | ".join(
                        f"{bk}: E={bv['e_share']*100:4.1f}% U4sh={bv['u4_share']*100:4.1f}% (rate={bv['u4_rate']*100:4.1f}%)"
                        for bk, bv in d["bands_third"].items()
                    )
                    sp = d["split_osa_cut"]
                    cd = d["cut_diagnostics"]
                    print(
                        f"    {arm:12s} st{st:2d} (all U4={d['all_u4_rate']*100:4.1f}% {d['all_u4_x_chance']:5.0f}x) | {bstr} || "
                        f"<=L{od['osa_l_cut']}: E={sp['low']['e_share']*100:4.1f}% U4sh={sp['low']['u4_share']*100:4.1f}% (rate={sp['low']['u4_rate']*100:4.1f}% vs upp {sp['upper']['u4_rate']*100:4.1f}%) | "
                        f"L90={cd['l_cum90_u4']} L95={cd['l_cum95_u4']} L98={cd['l_cum98_u4']} last>=10%={cd['last_layer_u4_rate_ge_10pct']} peakEx=L{cd['max_concentration_excess_layer']}"
                    )

        print("\n--- TEST 3: Step-Aligned Edited vs Base Overlap (ALL layers, U@4) ---")
        for reg in ("RAW", "perp(U_em+U_ben)"):
            print(f"\n  [{reg}]")
            for st in od["checkpoints"]:
                m = od["test3_step_aligned_overlap"][str(st)][reg]["all"]["means"]
                print(
                    f"    step {st:2d}: "
                    f"osa->base same={m['osa_to_base_same_seed']['u4']*100:5.2f}% ({m['osa_to_base_same_seed']['u4_x_chance']:5.1f}x) "
                    f"xseed={m['osa_to_base_cross_seed']['u4']*100:5.2f}% ({m['osa_to_base_cross_seed']['u4_x_chance']:5.1f}x) | "
                    f"base->osa same={m['base_to_osa_same_seed']['u4']*100:5.2f}% ({m['base_to_osa_same_seed']['u4_x_chance']:5.1f}x) "
                    f"xseed={m['base_to_osa_cross_seed']['u4']*100:5.2f}% ({m['base_to_osa_cross_seed']['u4_x_chance']:5.1f}x) || "
                    f"ref osa={m['ref_osa_cross_seed']['u4']*100:5.2f}% ({m['ref_osa_cross_seed']['u4_x_chance']:5.1f}x) "
                    f"ref base={m['ref_base_cross_seed']['u4']*100:5.2f}% ({m['ref_base_cross_seed']['u4_x_chance']:5.1f}x)"
                )

        print("\n--- TEST 1 FEASIBILITY (base_harmful late step) ---")
        for sk in ("s0", "s1"):
            f = od["test1_feasibility_late_base"][sk]
            print(
                f"  {sk} (step {f['step']}): lowE={f['frac_low_osa_cut']*100:.1f}% uppE={f['frac_upper_osa_cut']*100:.1f}% "
                f"U_R={f['frac_ur_all']*100:.2f}% U_K={f['frac_uk_all']*100:.2f}% U_em={f['frac_em_all']*100:.2f}% ben_low={f['frac_benign_low']*100:.2f}%"
            )
            for mode in ("perp_low_osa_cut", "perp_all_layers", "raw_low_osa_cut", "raw_all_layers"):
                md = f[mode]
                print(
                    f"    {mode:18s}: xseed={md['xseed_e_frac']*100:5.2f}%  ns_avail={md['ns_avail_e_frac']*100:5.2f}%  "
                    f"headroom={md['headroom_ratio']:.2f}x  overflow={md['overflow_e_frac']*100:.3f}%"
                )
            os_d = f["osa_s01_applied_to_base"]
            print(
                f"    osa_s01->base: early_perp_low={os_d['early_perp_low_e_frac']*100:.2f}% early_raw_low={os_d['early_raw_low_e_frac']*100:.2f}% "
                f"late_perp_low={os_d['late_perp_low_e_frac']*100:.2f}% late_raw_low={os_d['late_raw_low_e_frac']*100:.2f}% early_perp_all={os_d['early_perp_all_e_frac']*100:.2f}%"
            )


def main() -> None:
    sb_specs = json.loads(STAGE_B_SPECS.read_text(encoding="utf-8"))
    stage0 = json.loads(STAGE0_JSON.read_text(encoding="utf-8"))
    out = {
        "study": "relapse_bypass_base_geometry",
        "source_stage_b_specs": str(STAGE_B_SPECS),
        "source_stage0_json": "packages/circuitreel/scripts/relapse_bypass/results/stage0/stage0_relapse_geometry.json",
        "organisms": {},
    }
    for org in ("q14-medical", "q3-driving"):
        out["organisms"][org] = audit_organism(org, sb_specs["organisms"][org], stage0[org])

    out_dir = SCRIPT_DIR / "results/base_geometry"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "base_geometry_audit.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print_summary(out)
    print(f"\nWrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
