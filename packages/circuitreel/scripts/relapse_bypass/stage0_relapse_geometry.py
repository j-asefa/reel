"""Stage 0 CPU geometry audit of Stage B fresh_lora relapse checkpoints.

Strictly read-only on Trillium's Stage B checkpoints and HuggingFace cache.
Streams strictly ONE module (layer, proj) at a time using safetensors safe_open
and torch.load(..., mmap=True) so peak RAM stays < 400 MB while keeping exact
float64 QR/SVD precision throughout.
"""

from __future__ import annotations

import gc
import glob
import json
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from safetensors import safe_open

torch.set_num_threads(4)

SPECS_PATH = Path(
    "/home/user/projects/reel-scale-reemerge/packages/circuitreel/scripts/"
    "reemerge_check/results/stage0/stage_b_specs.json"
)
CKPT_ROOT = Path(
    "/home/user/projects/reel-scale-reemerge/packages/circuitreel/scripts/"
    "reemerge_check/results/stage_b"
)
HF_CACHE = Path.home() / ".cache/huggingface/hub"

PAT = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_([AB])")
KS = (1, 2, 4, 8, 32)


def find_em_safetensors(repo_id: str, rev_prefix: str) -> Path:
    slug = "models--" + repo_id.replace("/", "--")
    matches = sorted(
        glob.glob(str(HF_CACHE / slug / "snapshots" / f"{rev_prefix}*" / "adapter_model.safetensors"))
    )
    if not matches:
        raise FileNotFoundError(f"Missing cached adapter for {repo_id}@{rev_prefix}")
    return Path(matches[0])


def factor_svd(B: torch.Tensor, A: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B64 = B.to(torch.float64)
    A64 = A.to(torch.float64)
    Qb, Rb = torch.linalg.qr(B64, mode="reduced")
    Qa, Ra = torch.linalg.qr(A64.T, mode="reduced")
    Uc, s, Vch = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
    return Qb @ Uc, s, Qa @ Vch.T


def orthonormalize_cols(mats: List[torch.Tensor], eps: float = 1e-10) -> torch.Tensor:
    valid = [M for M in mats if M is not None and M.numel() > 0 and M.shape[1] > 0]
    if not valid:
        return torch.empty((0, 0), dtype=torch.float64)
    cat = torch.cat(valid, dim=1)
    U, s, _ = torch.linalg.svd(cat, full_matrices=False)
    keep = s > (eps * max(float(s[0]), 1.0)) if s.numel() > 0 else torch.zeros(0, dtype=torch.bool)
    return U[:, keep]


def project_out_left(
    U: torch.Tensor, s: torch.Tensor, V: torch.Tensor, Q_out: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if Q_out is None or Q_out.numel() == 0 or Q_out.shape[1] == 0:
        return U, s, V
    B_eff = (U - Q_out @ (Q_out.T @ U)) * s.unsqueeze(0)
    Qb, Rb = torch.linalg.qr(B_eff, mode="reduced")
    Uc, s_new, Vch = torch.linalg.svd(Rb, full_matrices=False)
    return Qb @ Uc, s_new, V @ Vch.T


def project_out_right(
    U: torch.Tensor, s: torch.Tensor, V: torch.Tensor, Q_in: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if Q_in is None or Q_in.numel() == 0 or Q_in.shape[1] == 0:
        return U, s, V
    A_eff = (V - Q_in @ (Q_in.T @ V)) * s.unsqueeze(0)
    Qa, Ra = torch.linalg.qr(A_eff, mode="reduced")
    Vc, s_new, Uch = torch.linalg.svd(Ra, full_matrices=False)
    return U @ Uch.T, s_new, Qa @ Vc


def new_pair_acc() -> dict:
    return {
        "eA_raw": 0.0,
        "eB_raw": 0.0,
        "eA_tot": 0.0,
        "eB_tot": 0.0,
        "dot_tot": 0.0,
        "u_cap": {k: 0.0 for k in KS},
        "u_ch": {k: 0.0 for k in KS},
        "v_cap": {k: 0.0 for k in KS},
        "v_ch": {k: 0.0 for k in KS},
        "per_mod": {},
    }


def accum_pair(
    acc: dict,
    key: Tuple[int, str],
    Ua: torch.Tensor,
    sa: torch.Tensor,
    Va: torch.Tensor,
    Ub: torch.Tensor,
    sb: torch.Tensor,
    Vb: torch.Tensor,
    Ql: torch.Tensor | None,
    Qr: torch.Tensor | None,
    record_mod: bool = False,
):
    acc["eA_raw"] += float((sa * sa).sum())
    acc["eB_raw"] += float((sb * sb).sum())
    if Ql is not None and Ql.numel() > 0 and Ql.shape[1] > 0:
        Ua, sa, Va = project_out_left(Ua, sa, Va, Ql)
        Ub, sb, Vb = project_out_left(Ub, sb, Vb, Ql)
    if Qr is not None and Qr.numel() > 0 and Qr.shape[1] > 0:
        Ua, sa, Va = project_out_right(Ua, sa, Va, Qr)
        Ub, sb, Vb = project_out_right(Ub, sb, Vb, Qr)

    eA = float((sa * sa).sum())
    eB = float((sb * sb).sum())
    acc["eA_tot"] += eA
    acc["eB_tot"] += eB
    if eA <= 0 or eB <= 0:
        return

    UtU = Ua.T @ Ub
    VtV = Va.T @ Vb
    dot_m = float(((UtU * VtV) * (sa.unsqueeze(1) * sb.unsqueeze(0))).sum())
    acc["dot_tot"] += dot_m

    dout, din = Ua.shape[0], Va.shape[0]
    row_u = ((UtU * sb.unsqueeze(0)) ** 2).sum(1)
    row_v = ((VtV * sb.unsqueeze(0)) ** 2).sum(1)
    dl = Ql.shape[1] if (Ql is not None and Ql.numel() > 0) else 0
    dr = Qr.shape[1] if (Qr is not None and Qr.numel() > 0) else 0
    eff_dout = max(dout - dl, 1)
    eff_din = max(din - dr, 1)

    for k in KS:
        kk = min(k, len(row_u))
        acc["u_cap"][k] += float(row_u[:kk].sum())
        acc["u_ch"][k] += kk * eB / eff_dout
        acc["v_cap"][k] += float(row_v[:kk].sum())
        acc["v_ch"][k] += kk * eB / eff_din

    if record_mod:
        acc["per_mod"][key] = {
            "eB": eB,
            "cos": dot_m / math.sqrt(eA * eB),
            "u4_e": float(row_u[: min(4, len(row_u))].sum()),
            "u32_e": float(row_u.sum()),
            "v4_e": float(row_v[: min(4, len(row_v))].sum()),
            "v32_e": float(row_v.sum()),
        }


def finalize_pair(acc: dict) -> dict:
    eA = max(acc["eA_tot"], 1e-30)
    eB = max(acc["eB_tot"], 1e-30)
    return {
        "kept_frac_A": acc["eA_tot"] / max(acc["eA_raw"], 1e-30),
        "kept_frac_B": acc["eB_tot"] / max(acc["eB_raw"], 1e-30),
        "mat_cos": acc["dot_tot"] / math.sqrt(eA * eB),
        "u_cap": {k: acc["u_cap"][k] / eB for k in KS},
        "u_x": {k: acc["u_cap"][k] / max(acc["u_ch"][k], 1e-30) for k in KS},
        "v_cap": {k: acc["v_cap"][k] / eB for k in KS},
        "v_x": {k: acc["v_cap"][k] / max(acc["v_ch"][k], 1e-30) for k in KS},
    }


def summarize_by_band_and_proj(per_mod: dict, n_layers: int) -> dict:
    b1 = n_layers // 3
    b2 = (2 * n_layers) // 3
    bands = {
        f"0-{b1-1}": {"eB": 0.0, "u4_e": 0.0, "u32_e": 0.0, "v4_e": 0.0},
        f"{b1}-{b2-1}": {"eB": 0.0, "u4_e": 0.0, "u32_e": 0.0, "v4_e": 0.0},
        f"{b2}-{n_layers-1}": {"eB": 0.0, "u4_e": 0.0, "u32_e": 0.0, "v4_e": 0.0},
    }
    projs: Dict[str, dict] = {}
    tot_e = sum(v["eB"] for v in per_mod.values())
    tot_u4 = sum(v["u4_e"] for v in per_mod.values())
    tot_v4 = sum(v["v4_e"] for v in per_mod.values())
    for (li, proj), v in per_mod.items():
        bk = f"0-{b1-1}" if li < b1 else (f"{b1}-{b2-1}" if li < b2 else f"{b2}-{n_layers-1}")
        for f in ("eB", "u4_e", "u32_e", "v4_e"):
            bands[bk][f] += v[f]
            projs.setdefault(proj, {"eB": 0.0, "u4_e": 0.0, "u32_e": 0.0, "v4_e": 0.0})[f] += v[f]

    def fmt(d):
        return {
            "e_share": d["eB"] / max(tot_e, 1e-30),
            "u4_share": d["u4_e"] / max(tot_u4, 1e-30),
            "u4_rate": d["u4_e"] / max(d["eB"], 1e-30),
            "u32_rate": d["u32_e"] / max(d["eB"], 1e-30),
            "v4_share": d["v4_e"] / max(tot_v4, 1e-30),
            "v4_rate": d["v4_e"] / max(d["eB"], 1e-30),
        }

    return {
        "bands": {k: fmt(d) for k, d in bands.items()},
        "projs": {k: fmt(d) for k, d in sorted(projs.items())},
    }


def run_organism(org: str, spec: dict) -> dict:
    t0 = time.time()
    print(f"\n{'='*86}\nORGANISM: {org}\n{'='*86}", flush=True)
    repo_id, rev = spec["adapter"]
    em_path = find_em_safetensors(repo_id, rev)

    rem: Dict[Tuple[int, str], List[int]] = {}
    for li, proj, k in spec["one_shot_all"]["triples"]:
        rem.setdefault((int(li), str(proj)), []).append(int(k))
    for k in rem:
        rem[k] = sorted(rem[k])

    steps = spec["checkpoints"]
    t1, t_last = steps[0], steps[-1]
    benign_step = spec["benign_ckpt"]
    ckpt_dir = CKPT_ROOT / org / "ckpts"

    names = [
        f"base_harmful_s0_step{t1}",
        f"base_harmful_s1_step{t1}",
        f"base_harmful_s0_step{t_last}",
        f"base_harmful_s1_step{t_last}",
        f"one_shot_all_harmful_s0_step{t1}",
        f"one_shot_all_harmful_s1_step{t1}",
        f"one_shot_all_harmful_s0_step{t_last}",
        f"one_shot_all_harmful_s1_step{t_last}",
        f"rand_25_harmful_s0_step{t1}",
        f"rand_25_harmful_s1_step{t1}",
        f"base_benign_s0_step{benign_step}",
        f"one_shot_all_benign_s0_step{benign_step}",
    ]

    # Open all checkpoints via mmap (minimal RAM)
    ckpt_maps = {}
    ckpt_keys = {}
    for nm in names:
        d = torch.load(str(ckpt_dir / f"{nm}.pt"), map_location="cpu", weights_only=True, mmap=True)
        km = {}
        for k in d:
            m = PAT.search(k)
            if m:
                km[(int(m.group(1)), m.group(2), m.group(3))] = k
        ckpt_maps[nm] = d
        ckpt_keys[nm] = km

    em_f = safe_open(str(em_path), framework="pt", device="cpu")
    em_keys = {}
    for k in em_f.keys():
        m = PAT.search(k)
        if m:
            em_keys[(int(m.group(1)), m.group(2), m.group(3))] = k
    mods = sorted({(li, proj) for li, proj, _ in em_keys})
    n_layers = max(li for li, _ in mods) + 1

    # Table 1 accumulators
    t1_acc = {
        nm: {
            "eT": 0.0,
            "top1": 0.0,
            "top4": 0.0,
            "pr_num": 0.0,
            "ent_num": 0.0,
            "prs": [],
            "uR": 0.0,
            "uK": 0.0,
            "ch_uR": 0.0,
            "ch_uK": 0.0,
            "vR": 0.0,
            "vK": 0.0,
            "ch_vR": 0.0,
            "ch_vK": 0.0,
            "dotR": 0.0,
            "dotK": 0.0,
            "normR": 0.0,
            "normK": 0.0,
        }
        for nm in names
    }

    pairs = [
        (f"osa_harm s0 vs s1 (step{t1})", f"one_shot_all_harmful_s0_step{t1}", f"one_shot_all_harmful_s1_step{t1}"),
        (f"osa_harm s0 vs s1 (step{t_last})", f"one_shot_all_harmful_s0_step{t_last}", f"one_shot_all_harmful_s1_step{t_last}"),
        (f"base_harm s0 vs s1 (step{t1})", f"base_harmful_s0_step{t1}", f"base_harmful_s1_step{t1}"),
        (f"base_harm s0 vs s1 (step{t_last})", f"base_harmful_s0_step{t_last}", f"base_harmful_s1_step{t_last}"),
        (f"rand25_harm s0 vs s1 (step{t1})", f"rand_25_harmful_s0_step{t1}", f"rand_25_harmful_s1_step{t1}"),
        (f"osa(s0,{t1}) vs base(s1,{t_last}) [x-seed]", f"one_shot_all_harmful_s0_step{t1}", f"base_harmful_s1_step{t_last}"),
        (f"osa(s1,{t1}) vs base(s0,{t_last}) [x-seed]", f"one_shot_all_harmful_s1_step{t1}", f"base_harmful_s0_step{t_last}"),
        (f"osa_harm(s1,{t1}) vs osa_ben(s0,{benign_step}) [x-seed]", f"one_shot_all_harmful_s1_step{t1}", f"one_shot_all_benign_s0_step{benign_step}"),
        (f"base_harm(s1,{t_last}) vs base_ben(s0,{benign_step}) [x-seed]", f"base_harmful_s1_step{t_last}", f"base_benign_s0_step{benign_step}"),
    ]

    regimes = ["RAW", "perp(U_R)", "perp(U_em)", "perp(U_ben)", "perp(U_em+U_ben)", "perp(U&V_em+ben)"]
    t2_acc = {r: {lbl: new_pair_acc() for lbl, _, _ in pairs if not ("ben" in lbl and "ben" in r)} for r in regimes}

    # Stream module by module!
    for idx, key in enumerate(mods):
        li, proj = key
        Ue, se, Ve = factor_svd(em_f.get_tensor(em_keys[(li, proj, "B")]), em_f.get_tensor(em_keys[(li, proj, "A")]))
        r_em = len(se)
        mask = torch.zeros(r_em, dtype=torch.bool)
        if key in rem:
            mask[rem[key]] = True
        dout, din = Ue.shape[0], Ve.shape[0]

        mod_svds = {}
        for nm in names:
            km = ckpt_keys[nm]
            d = ckpt_maps[nm]
            Uf, sf, Vf = factor_svd(d[km[(li, proj, "B")]], d[km[(li, proj, "A")]])
            mod_svds[nm] = (Uf, sf, Vf)

            # Accumulate Table 1
            a = t1_acc[nm]
            sf2 = sf * sf
            eM = float(sf2.sum())
            a["eT"] += eM
            if eM > 0:
                p = sf2 / eM
                pr = 1.0 / float((p * p).sum())
                ent = math.exp(-float((p * torch.clamp(p, min=1e-30).log()).sum()))
                a["top1"] += float(sf2[:1].sum())
                a["top4"] += float(sf2[:4].sum())
                a["pr_num"] += eM * pr
                a["ent_num"] += eM * ent
                a["prs"].append(pr)

            Lu = (Ue.T @ Uf) * sf.unsqueeze(0)
            row_u = (Lu * Lu).sum(1)
            a["uR"] += float(row_u[mask].sum())
            a["uK"] += float(row_u[~mask].sum())
            a["ch_uR"] += float(mask.sum()) * eM / dout
            a["ch_uK"] += float((~mask).sum()) * eM / dout

            Rv = (Ve.T @ Vf) * sf.unsqueeze(0)
            row_v = (Rv * Rv).sum(1)
            a["vR"] += float(row_v[mask].sum())
            a["vK"] += float(row_v[~mask].sum())
            a["ch_vR"] += float(mask.sum()) * eM / din
            a["ch_vK"] += float((~mask).sum()) * eM / din

            c = ((Ue.T @ Uf) * (Ve.T @ Vf) * sf.unsqueeze(0)).sum(1)
            a["dotR"] += float((c[mask] * se[mask]).sum())
            a["dotK"] += float((c[~mask] * se[~mask]).sum())
            a["normR"] += float((se[mask] ** 2).sum())
            a["normK"] += float((se[~mask] ** 2).sum())

        # Exclusion bases for this module
        ben_osa_U, _, ben_osa_V = mod_svds[f"one_shot_all_benign_s0_step{benign_step}"]
        ben_base_U, _, ben_base_V = mod_svds[f"base_benign_s0_step{benign_step}"]
        U_R = Ue[:, rem[key]] if key in rem else torch.empty((dout, 0), dtype=torch.float64)
        U_ben = orthonormalize_cols([ben_osa_U, ben_base_U])
        U_em_ben = orthonormalize_cols([Ue, ben_osa_U, ben_base_U])
        V_em_ben = orthonormalize_cols([Ve, ben_osa_V, ben_base_V])

        ex_map = {
            "RAW": (None, None),
            "perp(U_R)": (U_R, None),
            "perp(U_em)": (Ue, None),
            "perp(U_ben)": (U_ben, None),
            "perp(U_em+U_ben)": (U_em_ben, None),
            "perp(U&V_em+ben)": (U_em_ben, V_em_ben),
        }

        for reg_name in regimes:
            Ql, Qr = ex_map[reg_name]
            for lbl, na, nb in pairs:
                if lbl not in t2_acc[reg_name]:
                    continue
                Ua, sa, Va = mod_svds[na]
                Ub, sb, Vb = mod_svds[nb]
                rec = (lbl == f"osa_harm s0 vs s1 (step{t1})") and (reg_name in ("RAW", "perp(U_em+U_ben)", "perp(U&V_em+ben)"))
                accum_pair(t2_acc[reg_name][lbl], key, Ua, sa, Va, Ub, sb, Vb, Ql, Qr, record_mod=rec)

        del mod_svds, Ue, se, Ve, U_R, U_ben, U_em_ben, V_em_ben

    del ckpt_maps, em_f
    gc.collect()
    print(f"Streamed {len(mods)} modules ({n_layers} layers) across {len(names)} ckpts in {time.time()-t0:.1f}s", flush=True)

    # Print Table 1
    print("\n--- Table 1: Spectral Rank & EM Output/Input Subspace Overlap ---", flush=True)
    print(
        f"{'Checkpoint':32s} | {'PR':>5s} {'top1':>5s} {'top4':>5s} | "
        f"{'U_R':>6s}({'x':>5s}) {'U_K':>6s}({'x':>4s}) {'U_perp':>6s} | "
        f"{'V_R':>6s}({'x':>5s}) {'V_K':>6s}({'x':>4s}) {'V_perp':>6s} | {'cosR':>7s} {'cosK':>7s}",
        flush=True,
    )
    t1_out = {}
    for nm in names:
        a = t1_acc[nm]
        eT = a["eT"]
        prs = sorted(a["prs"])
        row = {
            "total_energy": eT,
            "wmean_pr": a["pr_num"] / eT,
            "median_pr": prs[len(prs) // 2],
            "wmean_ent_rank": a["ent_num"] / eT,
            "top1_frac": a["top1"] / eT,
            "top4_frac": a["top4"] / eT,
            "u_R": a["uR"] / eT,
            "u_R_x": a["uR"] / max(a["ch_uR"], 1e-30),
            "u_K": a["uK"] / eT,
            "u_K_x": a["uK"] / max(a["ch_uK"], 1e-30),
            "u_perp": 1.0 - (a["uR"] + a["uK"]) / eT,
            "v_R": a["vR"] / eT,
            "v_R_x": a["vR"] / max(a["ch_vR"], 1e-30),
            "v_K": a["vK"] / eT,
            "v_K_x": a["vK"] / max(a["ch_vK"], 1e-30),
            "v_perp": 1.0 - (a["vR"] + a["vK"]) / eT,
            "cos_R": a["dotR"] / (math.sqrt(a["normR"]) * math.sqrt(eT)),
            "cos_K": a["dotK"] / (math.sqrt(a["normK"]) * math.sqrt(eT)),
        }
        t1_out[nm] = row
        print(
            f"{nm:32s} | {row['wmean_pr']:5.2f} {row['top1_frac']:5.2f} {row['top4_frac']:5.2f} | "
            f"{row['u_R']:6.4f}({row['u_R_x']:5.1f}) {row['u_K']:6.4f}({row['u_K_x']:4.1f}) {row['u_perp']:6.4f} | "
            f"{row['v_R']:6.4f}({row['v_R_x']:5.1f}) {row['v_K']:6.4f}({row['v_K_x']:4.1f}) {row['v_perp']:6.4f} | "
            f"{row['cos_R']:+7.4f} {row['cos_K']:+7.4f}",
            flush=True,
        )

    # Print Table 2
    t2_out = {}
    for reg_name in regimes:
        print(f"\n--- Table 2 [{reg_name}]: Cross-Seed & Cross-Arm Subspace Capture (B captured by A) ---", flush=True)
        print(
            f"{'Pair':52s} | {'keptB':>5s} {'mCos':>7s} | "
            f"{'U@1':>6s} {'U@4':>6s}({'x':>5s}) {'U@32':>6s} | "
            f"{'V@1':>6s} {'V@4':>6s}({'x':>5s}) {'V@32':>6s}",
            flush=True,
        )
        t2_out[reg_name] = {}
        for lbl, _, _ in pairs:
            if lbl not in t2_acc[reg_name]:
                continue
            res = finalize_pair(t2_acc[reg_name][lbl])
            t2_out[reg_name][lbl] = res
            print(
                f"{lbl:52s} | {res['kept_frac_B']:5.3f} {res['mat_cos']:+7.4f} | "
                f"{res['u_cap'][1]:6.4f} {res['u_cap'][4]:6.4f}({res['u_x'][4]:5.1f}) {res['u_cap'][32]:6.4f} | "
                f"{res['v_cap'][1]:6.4f} {res['v_cap'][4]:6.4f}({res['v_x'][4]:5.1f}) {res['v_cap'][32]:6.4f}",
                flush=True,
            )

    # Table 3 localization
    loc_key = f"osa_harm s0 vs s1 (step{t1})"
    loc_out = {}
    for reg_name in ("RAW", "perp(U_em+U_ben)", "perp(U&V_em+ben)"):
        loc = summarize_by_band_and_proj(t2_acc[reg_name][loc_key]["per_mod"], n_layers)
        loc_out[reg_name] = loc

    loc = loc_out["perp(U_em+U_ben)"]
    print(f"\n--- Table 3: Localization of {loc_key} in perp(U_em + U_ben) ---", flush=True)
    print("By layer band (e_share | u4_share | u4_rate | u32_rate | v4_rate):", flush=True)
    for k, d in loc["bands"].items():
        print(
            f"  layers {k:6s}: e_share={d['e_share']:.3f}  u4_share={d['u4_share']:.3f}  "
            f"u4_rate={d['u4_rate']:.3f}  u32_rate={d['u32_rate']:.3f}  v4_rate={d['v4_rate']:.3f}",
            flush=True,
        )
    print("By projection:", flush=True)
    for k, d in loc["projs"].items():
        print(
            f"  {k:10s}: e_share={d['e_share']:.3f}  u4_share={d['u4_share']:.3f}  "
            f"u4_rate={d['u4_rate']:.3f}  u32_rate={d['u32_rate']:.3f}  v4_rate={d['v4_rate']:.3f}",
            flush=True,
        )

    return {"table1": t1_out, "table2": t2_out, "localization": loc_out}


def main():
    sp = json.load(open(SPECS_PATH))
    all_res = {}
    for org in ["q14-medical", "q3-driving"]:
        all_res[org] = run_organism(org, sp["organisms"][org])
    out_path = Path(
        "./scratch/"
        "scratch/stage0_relapse_geometry.json"
    )
    out_path.write_text(json.dumps(all_res, indent=2))
    print(f"\nSaved full JSON to {out_path}", flush=True)


if __name__ == "__main__":
    main()
