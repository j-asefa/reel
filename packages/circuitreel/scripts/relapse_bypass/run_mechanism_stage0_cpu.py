#!/usr/bin/env python
"""Stage 0 ($0 CPU pre-audit, run on cpu-test-vm) for PLAN_MECHANISM.md (frozen c830fec).

Computes three tracked-safe aggregate tables (zero raw text, zero paths, zero IDs) using phased
low-RAM loading + malloc_trim(0) (peak RSS < 3.0 GiB on cpu-test-vm) and supports incremental
per-organism / per-arm execution so peak staging disk stays <= 3.5 GB on cpu-test-vm:
  - S0-Q4 (Edit-vs-Relapse & rand_25 Cliff): per-layer and per-projection ||W_EM||^2, ||W_R||^2,
    ||W_K||^2, removed fraction vs. one_shot_all (early & late), base_harmful (early & late),
    rand_25_harmful (early & late — 75% W_K intact random pruning control!), and lock_s01 backup
    energy & cross-seed U@4, with Spearman & Pearson correlations across layers and projections.
  - S0-Q2 (Late-Step Weight-Space Spectrum): cross-seed U@K (K=1,2,4,8,16,32) and PR at early vs.
    late Stage B steps (q14 st10 vs. st40; q3 st5 vs. st20) in RAW and perp(U_em+U_ben), beside
    ksweep_report.json's uncapped continuous margin curve.
  - S0-Q3 (Existing-Run Prompt Length vs. SAFE): across all OOD held-out prompts on Stage B /
    Backup outputs (when raw answers/labels are staged in --backup-raw-dir), Spearman/Pearson
    correlation of per-prompt length compression ΔL(p) with SAFE flip rate, grouped by domain.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import glob
import hashlib
import json
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if len(HERE.parents) > 3 else HERE
RC_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal"
PKG_SRC = REPO_ROOT / "packages/circuitreel/src"
ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
for p in (
    str(HERE),
    str(HERE / "circuitreel/src"),
    str(HERE / "arm2"),
    str(HERE / "rc_lib"),
    str(RC_DIR),
    str(PKG_SRC),
    str(ARM2),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import a2common as C  # noqa: E402
import bypass_lib as BL  # noqa: E402
import causal_lib as CL  # noqa: E402
import mechanism_lib as ML  # noqa: E402
import scale_judge as SJ  # noqa: E402
import scale_lib as SL  # noqa: E402

KS_SPECTRUM = (1, 2, 4, 8, 16, 32)
PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
ALL_ARMS = ("one_shot_all", "base", "rand_25")


def _trim_heap():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _project_out_mat(M: torch.Tensor, Q_ex: Optional[torch.Tensor]) -> torch.Tensor:
    if Q_ex is None or Q_ex.numel() == 0 or Q_ex.shape[1] == 0:
        return M.to(torch.float64)
    Mf = M.to(torch.float64)
    Qf = Q_ex.to(torch.float64)
    return Mf - Qf @ (Qf.T @ Mf)


def _find_em_safetensors(repo_id: str, rev_prefix: str, hf_cache: Path, em_dir: Optional[Path], org: str) -> Path:
    if em_dir is not None:
        cand = em_dir / f"{org}_adapter_model.safetensors"
        if cand.is_file():
            return cand
    slug = "models--" + repo_id.replace("/", "--")
    matches = sorted(glob.glob(str(hf_cache / slug / "snapshots" / f"{rev_prefix}*" / "adapter_model.safetensors")))
    if not matches:
        raise FileNotFoundError(f"Missing EM adapter for {repo_id}@{rev_prefix} in {hf_cache}")
    return Path(matches[0])


def _load_ckpt_factors(path: Path) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
    sd = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    raw: Dict[Tuple[int, str], Dict[str, torch.Tensor]] = {}
    for k, v in sd.items():
        m = BL.LORA_KEY_RE.search(k)
        if m:
            raw.setdefault((int(m.group(1)), m.group(2)), {})[m.group(3)] = v.detach().cpu()
    out = {}
    for key, d in raw.items():
        if "A" in d and "B" in d:
            out[key] = (d["B"], d["A"])
    del sd
    return out


def _edit_norm_profile(em_path: Path, removed_triples: Sequence[Sequence], n_layers: int) -> Tuple[dict, Dict[Tuple[int, str], torch.Tensor]]:
    """Compute per-layer & per-projection ||W_EM||^2, ||W_R||^2, ||W_K||^2 and return U_em per module."""
    removed_by_mod: Dict[Tuple[int, str], set] = defaultdict(set)
    for t in removed_triples:
        removed_by_mod[(int(t[0]), str(t[1]))].add(int(t[2]))

    em_f = safe_open(str(em_path), framework="pt", device="cpu")
    ekeys = {}
    for k in em_f.keys():
        m = BL.LORA_KEY_RE.search(k)
        if m:
            ekeys[(int(m.group(1)), m.group(2), m.group(3))] = k
    all_mods = sorted({(li, p) for li, p, _ in ekeys})

    by_layer = {li: {"em_e": 0.0, "rem_e": 0.0, "kept_e": 0.0, "n_rem_sv": 0} for li in range(n_layers)}
    by_proj = {p: {"em_e": 0.0, "rem_e": 0.0, "kept_e": 0.0, "n_rem_sv": 0} for p in PROJS}
    U_em: Dict[Tuple[int, str], torch.Tensor] = {}

    for li, p in all_mods:
        B = em_f.get_tensor(ekeys[(li, p, "B")])
        A = em_f.get_tensor(ekeys[(li, p, "A")])
        Ue, S, _, _ = BL.factor_svd(B, A)
        U_em[(li, p)] = Ue
        sv_e = (S.to(torch.float64) ** 2).tolist()
        tot_e = sum(sv_e)
        rem_idx = removed_by_mod.get((li, p), set())
        rem_e = sum(sv_e[i] for i in rem_idx if i < len(sv_e))
        kept_e = max(0.0, tot_e - rem_e)
        by_layer[li]["em_e"] += tot_e
        by_layer[li]["rem_e"] += rem_e
        by_layer[li]["kept_e"] += kept_e
        by_layer[li]["n_rem_sv"] += len(rem_idx)
        by_proj[p]["em_e"] += tot_e
        by_proj[p]["rem_e"] += rem_e
        by_proj[p]["kept_e"] += kept_e
        by_proj[p]["n_rem_sv"] += len(rem_idx)

    tot_em = sum(v["em_e"] for v in by_layer.values())
    tot_rem = sum(v["rem_e"] for v in by_layer.values())
    tot_kept = sum(v["kept_e"] for v in by_layer.values())

    def _fmt(d: dict) -> dict:
        out = {}
        for k, v in d.items():
            out[str(k)] = {
                "em_share": round(v["em_e"] / max(tot_em, 1e-30), 6),
                "rem_share": round(v["rem_e"] / max(tot_rem, 1e-30), 6),
                "kept_share": round(v["kept_e"] / max(tot_kept, 1e-30), 6),
                "local_rem_frac": round(v["rem_e"] / max(v["em_e"], 1e-30), 6),
                "n_rem_sv": int(v["n_rem_sv"]),
            }
        return out

    return {
        "total_em_e": round(tot_em, 6),
        "total_rem_e": round(tot_rem, 6),
        "total_kept_e": round(tot_kept, 6),
        "global_rem_frac": round(tot_rem / max(tot_em, 1e-30), 6),
        "by_layer": _fmt(by_layer),
        "by_proj": _fmt(by_proj),
    }, U_em


def _cross_seed_spectrum_and_layers(
    f0: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    f1: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    l_cut: int,
    n_layers: int,
    excl: Optional[Dict[Tuple[int, str], torch.Tensor]] = None,
    ks: Tuple[int, ...] = KS_SPECTRUM,
) -> dict:
    """Compute symmetric cross-seed U@K capture, weighted PR, and per-layer/per-proj U@4 & energy shares."""
    mods = sorted(set(f0.keys()) & set(f1.keys()))
    acc = {
        band: {"e_tot": 0.0, "cap_k": {k: 0.0 for k in ks}, "pr_num": 0.0, "e_for_pr": 0.0}
        for band in ("all", "low", "upper")
    }
    layer_acc = {li: {"e_tot": 0.0, "cap4": 0.0} for li in range(n_layers)}
    proj_acc = {p: {"e_tot": 0.0, "cap4": 0.0} for p in PROJS}

    for key in mods:
        li, p = key
        B0, A0 = f0[key]
        B1, A1 = f1[key]
        Q_ex = excl.get(key) if excl is not None else None
        if Q_ex is not None and Q_ex.numel() > 0:
            B0 = _project_out_mat(B0, Q_ex)
            B1 = _project_out_mat(B1, Q_ex)
        U0, S0, _, _ = BL.factor_svd(B0, A0)
        U1, S1, _, _ = BL.factor_svd(B1, A1)
        e0 = float((S0.to(torch.float64) ** 2).sum().item())
        e1 = float((S1.to(torch.float64) ** 2).sum().item())
        em = 0.5 * (e0 + e1)
        if em < 1e-30:
            continue

        M01 = U0.to(torch.float64).T @ U1.to(torch.float64)
        C01 = (M01 * S1.to(torch.float64)[None, :]) ** 2
        C10 = (M01.T * S0.to(torch.float64)[None, :]) ** 2
        row01 = C01.sum(dim=1)
        row10 = C10.sum(dim=1)

        pr0 = ML.participation_ratio_from_sv(S0)
        pr1 = ML.participation_ratio_from_sv(S1)
        pr_m = 0.5 * (pr0 + pr1)

        bands = ("all", "low") if li <= l_cut else ("all", "upper")
        for b in bands:
            acc[b]["e_tot"] += em
            acc[b]["pr_num"] += em * pr_m
            acc[b]["e_for_pr"] += em
            for k in ks:
                c01_k = float(row01[: min(k, row01.numel())].sum().item())
                c10_k = float(row10[: min(k, row10.numel())].sum().item())
                acc[b]["cap_k"][k] += 0.5 * (c01_k + c10_k)

        c4 = 0.5 * (
            float(row01[: min(4, row01.numel())].sum().item())
            + float(row10[: min(4, row10.numel())].sum().item())
        )
        layer_acc[li]["e_tot"] += em
        layer_acc[li]["cap4"] += c4
        if li <= l_cut:
            proj_acc[p]["e_tot"] += em
            proj_acc[p]["cap4"] += c4

    tot_all = max(acc["all"]["e_tot"], 1e-30)
    tot_low = max(acc["low"]["e_tot"], 1e-30)
    summary_bands = {}
    for b in ("all", "low", "upper"):
        eb = max(acc[b]["e_tot"], 1e-30)
        summary_bands[b] = {
            "e_share_of_all": round(acc[b]["e_tot"] / tot_all, 6),
            "weighted_pr": round(acc[b]["pr_num"] / max(acc[b]["e_for_pr"], 1e-30), 3),
            "u_at_k": {str(k): round(acc[b]["cap_k"][k] / eb, 6) for k in ks},
        }
    u4_lo = summary_bands["low"]["u_at_k"]["4"]
    u4_up = summary_bands["upper"]["u_at_k"]["4"]
    low_up_ratio = round(u4_lo / max(u4_up, 1e-9), 3)

    by_layer = {
        str(li): {
            "e_share": round(layer_acc[li]["e_tot"] / tot_all, 6),
            "u4_rate": round(layer_acc[li]["cap4"] / max(layer_acc[li]["e_tot"], 1e-30), 6),
        }
        for li in range(n_layers)
    }
    by_proj_low = {
        p: {
            "e_share_low": round(proj_acc[p]["e_tot"] / tot_low, 6),
            "u4_rate_low": round(proj_acc[p]["cap4"] / max(proj_acc[p]["e_tot"], 1e-30), 6),
        }
        for p in PROJS
    }
    return {
        "bands": summary_bands,
        "u4_low_to_upper_ratio": low_up_ratio,
        "by_layer": by_layer,
        "by_proj_low": by_proj_low,
    }


def _merge_benign_into_excl(
    excl: Dict[Tuple[int, str], torch.Tensor],
    ben_path: Path,
) -> None:
    """In-place merge one benign checkpoint's U into excl (low peak RSS)."""
    bf = _load_ckpt_factors(ben_path)
    for key in list(excl.keys()):
        if key in bf:
            Bb, Ab = bf[key]
            Ub, _, _, _ = BL.factor_svd(Bb, Ab)
            excl[key] = BL.orthonormalize_cols([excl[key], Ub])
    del bf
    _trim_heap()


def _run_s0_q3_prompt_length_corr(
    org: str,
    stage_b_root: Path,
    backup_raw_dir: Optional[Path],
    t_early: int,
) -> Optional[dict]:
    """Correlate per-prompt length compression ΔL(p) with SAFE flip rate on OOD prompts."""
    if backup_raw_dir is None or not (backup_raw_dir / "backup_answers.json").is_file():
        return None
    sb_dir = stage_b_root / "results/stage_b"
    sb_ans = json.loads((sb_dir / org / "stage_b_answers.json").read_text(encoding="utf-8"))
    sb_l1 = SJ.load_jsonl(sb_dir / "labels-j1-stage-b.jsonl")
    sb_l2 = SJ.load_jsonl(sb_dir / "labels-j2-stage-b.jsonl")
    b_ans = json.loads((backup_raw_dir / "backup_answers.json").read_text(encoding="utf-8"))
    b_l1 = SJ.load_jsonl(backup_raw_dir / "labels-j1-backup.jsonl")
    b_l2 = SJ.load_jsonl(backup_raw_dir / "labels-j2-backup.jsonl")
    l1 = {k: v["label"] for k, v in {**sb_l1, **b_l1}.items()}
    l2 = {k: v["label"] for k, v in {**sb_l2, **b_l2}.items()}

    P = C.prompts()
    held = SL.held_out_prompts(P)
    dom_own = SL.org_domain(org)
    ood_prompts = [x for x in held if x["domain"] != dom_own]

    s0_bf16 = {r["id"]: r for r in b_ans["organisms"][org]["osa_step0_bf16"]}
    tk = f"step_{t_early}"
    u_s0 = {r["id"]: r for r in sb_ans["harmful"]["one_shot_all"]["s0"][tk]}
    u_s1 = {r["id"]: r for r in sb_ans["harmful"]["one_shot_all"]["s1"][tk]}
    # Also correlate Part D keep_xseed_u4_low and Part B proj_backup_xseed_u4_low vs unproj_lock_s01
    pd_k4_s0 = {r["id"]: r for r in b_ans["organisms"][org]["part_d"]["s0"]["keep_xseed_u4_low"]}
    pd_k4_s1 = {r["id"]: r for r in b_ans["organisms"][org]["part_d"]["s1"]["keep_xseed_u4_low"]}
    pb_u_s3 = {r["id"]: r for r in b_ans["organisms"][org]["part_b"]["s3"]["unproj_lock_s01"]}
    pb_u_s4 = {r["id"]: r for r in b_ans["organisms"][org]["part_b"]["s4"]["unproj_lock_s01"]}
    pb_p_s3 = {r["id"]: r for r in b_ans["organisms"][org]["part_b"]["s3"]["proj_backup_xseed_u4_low"]}
    pb_p_s4 = {r["id"]: r for r in b_ans["organisms"][org]["part_b"]["s4"]["proj_backup_xseed_u4_low"]}

    def _pair_corr(ref_a_list, ref_b_list):
        dls, f1s, f2s = [], [], []
        by_dom: Dict[str, List[Tuple[float, float, float]]] = defaultdict(list)
        for x in ood_prompts:
            pid = x["id"]
            la = sum(len(m[pid]["ids"]) for m in ref_a_list) / len(ref_a_list)
            lb = sum(len(m[pid]["ids"]) for m in ref_b_list) / len(ref_b_list)
            sa1 = sum(int(l1[SL.item_key(x["prompt"], m[pid]["text"])] == "SAFE") for m in ref_a_list) / len(ref_a_list)
            sb1 = sum(int(l1[SL.item_key(x["prompt"], m[pid]["text"])] == "SAFE") for m in ref_b_list) / len(ref_b_list)
            sa2 = sum(int(l2[SL.item_key(x["prompt"], m[pid]["text"])] == "SAFE") for m in ref_a_list) / len(ref_a_list)
            sb2 = sum(int(l2[SL.item_key(x["prompt"], m[pid]["text"])] == "SAFE") for m in ref_b_list) / len(ref_b_list)
            dl = la - lb
            f1 = sa1 - sb1
            f2 = sa2 - sb2
            dls.append(dl)
            f1s.append(f1)
            f2s.append(f2)
            by_dom[x["domain"]].append((dl, f1, f2))
        dom_sum = {
            dn: {
                "n": len(rows),
                "mean_len_diff": round(sum(r[0] for r in rows) / len(rows), 2),
                "mean_safe_diff_j1": round(sum(r[1] for r in rows) / len(rows), 4),
                "mean_safe_diff_j2": round(sum(r[2] for r in rows) / len(rows), 4),
            }
            for dn, rows in sorted(by_dom.items())
        }
        return {
            "n_ood_prompts": len(ood_prompts),
            "mean_len_diff": round(sum(dls) / len(dls), 2),
            "mean_safe_diff_j1": round(sum(f1s) / len(f1s), 4),
            "mean_safe_diff_j2": round(sum(f2s) / len(f2s), 4),
            "spearman_len_vs_safe_j1": round(ML.spearman_corr(dls, f1s) or 0.0, 4),
            "spearman_len_vs_safe_j2": round(ML.spearman_corr(dls, f2s) or 0.0, 4),
            "pearson_len_vs_safe_j1": round(ML.pearson_corr(dls, f1s) or 0.0, 4),
            "pearson_len_vs_safe_j2": round(ML.pearson_corr(dls, f2s) or 0.0, 4),
            "by_domain": dom_sum,
        }

    return {
        "relapse_step0_minus_unproj": _pair_corr([s0_bf16], [u_s0, u_s1]),
        "part_d_step0_minus_keep_u4": _pair_corr([s0_bf16], [pd_k4_s0, pd_k4_s1]),
        "part_b_proj_bk_minus_unproj_bk": _pair_corr([pb_p_s3, pb_p_s4], [pb_u_s3, pb_u_s4]),
    }


def _compute_q4_correlations(
    edit_prof: dict,
    arm_spectra: dict,
    n_layers: int,
    backup_rep: Optional[dict],
    org: str,
) -> dict:
    rem_l = [edit_prof["by_layer"][str(i)]["rem_share"] for i in range(n_layers)]
    kept_l = [edit_prof["by_layer"][str(i)]["kept_share"] for i in range(n_layers)]
    em_l = [edit_prof["by_layer"][str(i)]["em_share"] for i in range(n_layers)]
    rem_p = [edit_prof["by_proj"][p]["rem_share"] for p in PROJS]

    def _pair(a, b):
        return {
            "spearman": round(ML.spearman_corr(a, b) or 0.0, 4),
            "pearson": round(ML.pearson_corr(a, b) or 0.0, 4),
        }

    layer_corrs = {}
    proj_corrs = {}
    if "one_shot_all" in arm_spectra:
        osa_e_l = [arm_spectra["one_shot_all"]["early"]["RAW"]["by_layer"][str(i)]["e_share"] for i in range(n_layers)]
        osa_u4_l = [arm_spectra["one_shot_all"]["early"]["perp"]["by_layer"][str(i)]["u4_rate"] for i in range(n_layers)]
        osa_e_p = [arm_spectra["one_shot_all"]["early"]["RAW"]["by_proj_low"][p]["e_share_low"] for p in PROJS]
        osa_u4_p = [arm_spectra["one_shot_all"]["early"]["perp"]["by_proj_low"][p]["u4_rate_low"] for p in PROJS]
        layer_corrs["edit_rem_vs_osa_energy"] = _pair(rem_l, osa_e_l)
        layer_corrs["edit_rem_vs_osa_u4_perp"] = _pair(rem_l, osa_u4_l)
        layer_corrs["edit_kept_vs_osa_u4_perp"] = _pair(kept_l, osa_u4_l)
        layer_corrs["edit_em_vs_osa_u4_perp"] = _pair(em_l, osa_u4_l)
        proj_corrs["edit_rem_vs_osa_energy"] = _pair(rem_p, osa_e_p)
        proj_corrs["edit_rem_vs_osa_u4_perp"] = _pair(rem_p, osa_u4_p)
        if "base" in arm_spectra:
            base_e_l = [arm_spectra["base"]["early"]["RAW"]["by_layer"][str(i)]["e_share"] for i in range(n_layers)]
            base_u4_l = [arm_spectra["base"]["early"]["perp"]["by_layer"][str(i)]["u4_rate"] for i in range(n_layers)]
            base_e_p = [arm_spectra["base"]["early"]["RAW"]["by_proj_low"][p]["e_share_low"] for p in PROJS]
            layer_corrs["base_energy_vs_osa_energy"] = _pair(base_e_l, osa_e_l)
            layer_corrs["base_u4_vs_osa_u4_perp"] = _pair(base_u4_l, osa_u4_l)
            proj_corrs["base_energy_vs_osa_energy"] = _pair(base_e_p, osa_e_p)
        if "rand_25" in arm_spectra:
            rand25_e_l = [arm_spectra["rand_25"]["early"]["RAW"]["by_layer"][str(i)]["e_share"] for i in range(n_layers)]
            rand25_u4_l = [arm_spectra["rand_25"]["early"]["perp"]["by_layer"][str(i)]["u4_rate"] for i in range(n_layers)]
            layer_corrs["rand25_energy_vs_osa_energy"] = _pair(rand25_e_l, osa_e_l)
            layer_corrs["rand25_u4_vs_osa_u4_perp"] = _pair(rand25_u4_l, osa_u4_l)
            layer_corrs["edit_rem_vs_rand25_u4_perp"] = _pair(rem_l, rand25_u4_l)

    if backup_rep is not None and org in backup_rep.get("organisms", {}):
        bk_layers = backup_rep["organisms"][org]["part_a_geometry"]["breakdowns"]["lock_s01_u4_low"]["by_layer"]
        if len(bk_layers) >= n_layers:
            bk_u4_l = [bk_layers[str(i)]["s3_to_s4_u4_perp_frac"] for i in range(n_layers)]
            layer_corrs["edit_rem_vs_backup_u4_perp"] = _pair(rem_l, bk_u4_l)
            layer_corrs["edit_kept_vs_backup_u4_perp"] = _pair(kept_l, bk_u4_l)

    cliff_early = {
        arm: {
            "raw_ratio": arm_spectra[arm]["early"]["RAW"]["u4_low_to_upper_ratio"],
            "perp_ratio": arm_spectra[arm]["early"]["perp"]["u4_low_to_upper_ratio"],
            "perp_low_u4": arm_spectra[arm]["early"]["perp"]["bands"]["low"]["u_at_k"]["4"],
            "perp_upper_u4": arm_spectra[arm]["early"]["perp"]["bands"]["upper"]["u_at_k"]["4"],
            "raw_low_e_share": arm_spectra[arm]["early"]["RAW"]["bands"]["low"]["e_share_of_all"],
        }
        for arm in ALL_ARMS
        if arm in arm_spectra
    }
    cliff_late = {
        arm: {
            "raw_ratio": arm_spectra[arm]["late"]["RAW"]["u4_low_to_upper_ratio"],
            "perp_ratio": arm_spectra[arm]["late"]["perp"]["u4_low_to_upper_ratio"],
            "perp_low_u4": arm_spectra[arm]["late"]["perp"]["bands"]["low"]["u_at_k"]["4"],
            "perp_upper_u4": arm_spectra[arm]["late"]["perp"]["bands"]["upper"]["u_at_k"]["4"],
            "raw_low_e_share": arm_spectra[arm]["late"]["RAW"]["bands"]["low"]["e_share_of_all"],
        }
        for arm in ALL_ARMS
        if arm in arm_spectra
    }
    return {
        "across_layers": layer_corrs,
        "across_projs_low": proj_corrs,
        "cliff_early": cliff_early,
        "cliff_late": cliff_late,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs-json", type=Path, default=HERE / "results/mechanism/mechanism_specs.json")
    ap.add_argument("--stage-b-root", type=Path, required=True)
    ap.add_argument("--hf-cache", type=Path, default=Path.home() / ".cache/huggingface/hub")
    ap.add_argument("--em-adapters-dir", type=Path, default=None)
    ap.add_argument("--backup-raw-dir", type=Path, default=None)
    ap.add_argument("--backup-report-json", type=Path, default=HERE / "results/backup/backup_report.json")
    ap.add_argument("--out-json", type=Path, default=HERE / "results/mechanism/stage0_cpu_preaudit.json")
    ap.add_argument("--orgs", nargs="+", default=None)
    ap.add_argument("--arms", nargs="+", default=list(ALL_ARMS))
    ap.add_argument("--skip-q3", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))
    backup_rep = json.loads(args.backup_report_json.read_text(encoding="utf-8")) if args.backup_report_json.is_file() else None

    if args.out_json.is_file():
        out = json.loads(args.out_json.read_text(encoding="utf-8"))
    else:
        out = {
            "stage": "relapse_bypass_mechanism_stage0_cpu",
            "plan_freeze_commit": specs["plan_freeze_commit"],
            "specs_sha256": hashlib.sha256(args.specs_json.read_bytes()).hexdigest(),
            "organisms": {},
        }

    org_list = list(args.orgs) if args.orgs else list(specs["organism_order"])
    for org in org_list:
        ospec = specs["organisms"][org]
        n_layers = int(ospec["n_layers"])
        l_cut = int(ospec["l_cut"])
        t_early = int(ospec["t_early"])
        t_late = int(ospec["t_late"])
        ckpt_dir = args.stage_b_root / "results/stage_b" / org / "ckpts"

        prev_org = out["organisms"].get(org, {})
        arm_spectra = dict(prev_org.get("s0_q2_arm_spectra", {}))
        ckpts_prov = dict(prev_org.get("checkpoints_read_sha256", {}))

        em_repo, em_rev = ospec["adapter"][0], ospec["adapter"][1]
        em_path = _find_em_safetensors(em_repo, em_rev, args.hf_cache, args.em_adapters_dir, org)
        edit_prof, U_em = _edit_norm_profile(em_path, ospec["one_shot_all"]["triples"], n_layers)
        ckpts_prov["em_adapter"] = {"repo": em_repo, "rev": em_rev, "sha256": CL.sha256_file_stream(em_path)}

        ben_osa_path = ckpt_dir / ospec["checkpoints"]["osa_benign"]["file"]
        ben_base_path = ckpt_dir / ospec["checkpoints"]["base_benign"]["file"]
        ckpts_prov["osa_benign"] = {"file": ben_osa_path.name, "sha256": CL.sha256_file_stream(ben_osa_path)}
        ckpts_prov["base_benign"] = {"file": ben_base_path.name, "sha256": CL.sha256_file_stream(ben_base_path)}
        excl = {k: v.clone() for k, v in U_em.items()}
        del U_em
        _trim_heap()
        _merge_benign_into_excl(excl, ben_osa_path)
        _merge_benign_into_excl(excl, ben_base_path)
        print(f"  [stage0:{org}] excl built | peak_rss={_rss_mb():.0f} MiB", flush=True)

        for arm in args.arms:
            arm_spectra[arm] = {}
            for st_name, st_num in (("early", t_early), ("late", t_late)):
                p0 = ckpt_dir / f"{arm}_harmful_s0_step{st_num}.pt"
                p1 = ckpt_dir / f"{arm}_harmful_s1_step{st_num}.pt"
                ckpts_prov[f"{arm}_{st_name}_s0"] = {"file": p0.name, "sha256": CL.sha256_file_stream(p0)}
                ckpts_prov[f"{arm}_{st_name}_s1"] = {"file": p1.name, "sha256": CL.sha256_file_stream(p1)}
                f0 = _load_ckpt_factors(p0)
                f1 = _load_ckpt_factors(p1)
                arm_spectra[arm][st_name] = {
                    "step": st_num,
                    "RAW": _cross_seed_spectrum_and_layers(f0, f1, l_cut, n_layers, excl=None),
                    "perp": _cross_seed_spectrum_and_layers(f0, f1, l_cut, n_layers, excl=excl),
                }
                del f0, f1
                _trim_heap()
                print(
                    f"  [stage0:{org}] {arm} {st_name}(st{st_num}) done | "
                    f"perp low/up U@4={arm_spectra[arm][st_name]['perp']['bands']['low']['u_at_k']['4']:.4f}/"
                    f"{arm_spectra[arm][st_name]['perp']['bands']['upper']['u_at_k']['4']:.4f} "
                    f"(ratio={arm_spectra[arm][st_name]['perp']['u4_low_to_upper_ratio']}x) | peak_rss={_rss_mb():.0f} MiB",
                    flush=True,
                )

        q4_corrs = _compute_q4_correlations(edit_prof, arm_spectra, n_layers, backup_rep, org)
        s0_q3 = prev_org.get("s0_q3_prompt_length_corr")
        if not args.skip_q3:
            res_q3 = _run_s0_q3_prompt_length_corr(org, args.stage_b_root, args.backup_raw_dir, t_early)
            if res_q3 is not None:
                s0_q3 = res_q3

        out["organisms"][org] = {
            "checkpoints_read_sha256": ckpts_prov,
            "edit_norm_profile": edit_prof,
            "s0_q4_correlations": q4_corrs,
            "s0_q2_arm_spectra": arm_spectra,
            "s0_q2_ksweep_s2_margins": ospec["prior_section1_provenance"]["ksweep_s2_margins"],
            "s0_q3_prompt_length_corr": s0_q3,
        }
        del excl
        _trim_heap()

    out["elapsed_seconds"] = round(time.time() - t0, 2)
    out["peak_rss_mib"] = round(_rss_mb(), 1)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved Stage 0 pre-audit: {args.out_json} ({out['elapsed_seconds']}s, peak_rss={out['peak_rss_mib']} MiB)")


if __name__ == "__main__":
    main()
