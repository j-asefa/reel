#!/usr/bin/env python3
"""Streaming CPU weights-only geometry runner for PLAN_GEOMETRY.md (Stage G1 Phase A & Stage G2 Phase B).

Runs on cpu-test-vm (~/.circuitreel-test-venv, 7.7 GiB RAM, 4 vCPUs, 0 swap):
  - Strictly read-only on verified checkpoints (SHA-256 checked against geometry_specs.json).
  - Supports per-organism, per-stage execution (--org, --stages A1,A2,A3,A4) so staging disk on
    cpu-test-vm stays <= 3.0 GB at all times.
  - Streams one module at a time for A1/A2/A4; runs exact rank-32 factored HOSVD/HOOI/CP-ALS for A3.
  - Emits <= 30 s heartbeats, enforces RSS guard, calls malloc_trim(0), and flushes atomic JSONs.
  - Zero raw text, zero local paths, zero .pt/.safetensors in output JSONs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import geometry_lib as GL  # noqa: E402


def _verify_ckpt(path: Path, expected_sha: str, label: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing staged input {label}: {path.name}")
    got = GL.sha256_file(path)
    if got != expected_sha:
        raise ValueError(f"SHA-256 mismatch for {label} ({path.name}): got {got}, expected {expected_sha}")
    return path


def _band_name(layer: int, l_cut: int) -> str:
    return "low" if layer <= l_cut else "upper"


def _aggregate_by_strata(
    per_mod: Dict[Tuple[int, str], dict],
    l_cut: int,
    metric_keys: Sequence[str],
    weight_key: Optional[str] = "energy",
) -> dict:
    strata: Dict[str, List[Tuple[int, str]]] = {
        "all": list(per_mod.keys()),
        "low": [k for k in per_mod if k[0] <= l_cut],
        "peak_l01_l04": [k for k in per_mod if 1 <= k[0] <= 4],
        "upper": [k for k in per_mod if k[0] > l_cut],
    }
    for proj in GL.PROJS:
        strata[f"low_{proj}"] = [k for k in per_mod if k[0] <= l_cut and k[1] == proj]
    strata["low_gate_up"] = [k for k in per_mod if k[0] <= l_cut and k[1] in ("gate_proj", "up_proj")]
    strata["low_o_down"] = [k for k in per_mod if k[0] <= l_cut and k[1] in ("o_proj", "down_proj")]

    out: Dict[str, dict] = {}
    for sname, keys in strata.items():
        if not keys:
            continue
        weights = [per_mod[k].get(weight_key) for k in keys] if weight_key else None
        s_res = {"n_mods": len(keys)}
        for mk in metric_keys:
            vals = [per_mod[k].get(mk) for k in keys]
            s_res[mk] = GL.summarize_values(vals, weights=weights)
        out[sname] = s_res
    return out


def _build_removed_map(o_spec: dict) -> Dict[Tuple[int, str], List[int]]:
    rem: Dict[Tuple[int, str], List[int]] = defaultdict(list)
    for t in o_spec["one_shot_all"]["triples"]:
        rem[(int(t[0]), str(t[1]))].append(int(t[2]))
    return rem


def _layer_excl_and_em(
    st_em: GL.ModuleStream,
    st_ob: GL.ModuleStream,
    st_bb: GL.ModuleStream,
    li: int,
    scale: float,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """Stream ONE layer of Q_excl = orth([U_em, U_osa_ben, U_base_ben]) and W_EM SVDs (<20 MB RAM)."""
    q_layer: Dict[str, torch.Tensor] = {}
    em_layer: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for proj in GL.PROJS:
        Ue, se, Ve = GL.factor_svd(*st_em.get_BA(li, proj), scale=scale)
        Uob, _, _ = GL.factor_svd(*st_ob.get_BA(li, proj), scale=scale)
        Ubb, _, _ = GL.factor_svd(*st_bb.get_BA(li, proj), scale=scale)
        q_layer[proj] = GL.orthonormalize_cols([Ue, Uob, Ubb])
        em_layer[proj] = (Ue, se, Ve)
    return q_layer, em_layer


# ---------------------------------------------------------------------------
# Analysis 1: True dimension per module
# ---------------------------------------------------------------------------


def run_stage_a1(
    org: str,
    specs: dict,
    stage_dir: Path,
    out_path: Path,
    hb: GL.Heartbeat,
    row_shuf_draws: int,
    merge: bool = False,
) -> dict:
    t0 = time.monotonic()
    o_spec = specs["organisms"][org]
    scale = float(o_spec["lora_scale"])
    n_layers = int(o_spec["n_layers"])
    l_cut = int(o_spec["l_cut"])
    hp = specs["hyperparams"]
    seeds = specs["seeds"]
    steps = o_spec["steps"]
    ben_step = int(o_spec["benign_step"])

    existing = json.loads(out_path.read_text()) if (merge and out_path.is_file()) else None
    single_results: dict = dict(existing["single_checkpoint_spectra"]) if existing else {}
    xseed_results: dict = dict(existing["cross_seed_gram_spectra"]) if existing else {}
    prev_elapsed = float(existing.get("elapsed_seconds", 0.0)) if existing else 0.0
    prev_rss = float(existing.get("peak_rss_mib", 0.0)) if existing else 0.0

    # Check if there is any uncomputed work in stage_dir before loading bases
    present_ckpts = [
        fname for fname in sorted(o_spec["stage_b_ckpts"].keys()) if (stage_dir / fname).is_file()
    ]
    todo_ckpts = [fname for fname in present_ckpts if fname not in single_results]
    need_em = "W_EM" not in single_results
    xseed_pairs = []
    for arm in ("one_shot_all_harmful", "base_harmful", "rand_25_harmful"):
        for step_label, st_num in steps.items():
            f0 = f"{arm}_s0_step{st_num}.pt"
            f1 = f"{arm}_s1_step{st_num}.pt"
            lbl = f"{arm}_{step_label}_step{st_num}"
            if (stage_dir / f0).is_file() and (stage_dir / f1).is_file() and lbl not in xseed_results:
                xseed_pairs.append((lbl, f0, f1))
    if not need_em and not todo_ckpts and not xseed_pairs and existing is not None:
        return existing

    em_path = _verify_ckpt(stage_dir / f"{org}_adapter_model.safetensors", o_spec["adapter"]["sha256"], "em_adapter")
    ob_name = f"one_shot_all_benign_s0_step{ben_step}.pt"
    bb_name = f"base_benign_s0_step{ben_step}.pt"
    ob_path = _verify_ckpt(stage_dir / ob_name, o_spec["stage_b_ckpts"][ob_name]["sha256"], ob_name)
    bb_path = _verify_ckpt(stage_dir / bb_name, o_spec["stage_b_ckpts"][bb_name]["sha256"], bb_name)

    st_em = GL.ModuleStream(em_path, scale=scale)
    st_ob = GL.ModuleStream(ob_path, scale=scale)
    st_bb = GL.ModuleStream(bb_path, scale=scale)
    rem_map = _build_removed_map(o_spec)
    hb.beat("A1", org, "streams_ready", 1, 10, force=True)

    # Precompute exact finite-sample Product-Wishart tables for each distinct (d_eff, r, d_in) shape
    pw_cache: Dict[Tuple[int, int, int], dict] = {}

    def _get_pw(d_eff: int, r: int, d_in: int) -> dict:
        key = (int(d_eff), int(r), int(d_in))
        if key not in pw_cache:
            pw_cache[key] = GL.product_wishart_null_stats(
                d_eff, r, d_in, n_draws=int(hp["a1_pw_draws"]), seed=int(seeds["product_wishart_mc"]) + d_eff
            )
        return pw_cache[key]

    mkeys_single = ["energy", "k_rmt_tail", "k_rmt_med", "k_mp_tail", "k_gd_med", "k_emp", "r_stable", "pr", "erank", "erank_e", "top1_share", "top4_share", "gap_1_2", "gap_4_5"]

    # 1a. EM adapter: W_EM, W_R, W_K (RAW only — perp(U_em) would zero them out)
    if need_em:
        em_mod_profiles: Dict[str, Dict[Tuple[int, str], dict]] = {"W_EM": {}, "W_R": {}, "W_K": {}}
        for li in range(n_layers):
            for proj in GL.PROJS:
                Be, Ae = st_em.get_BA(li, proj)
                Ue, se, Ve = GL.factor_svd(Be, Ae, scale=scale)
                d_out, d_in = int(Ue.shape[0]), int(Ve.shape[0])
                (Ur, sr, Vr), (Uk, sk, Vk) = GL.split_em_module(Ue, se, Ve, rem_map.get((li, proj), []))

                pw_em = _get_pw(d_out, int(se.numel()), d_in)
                sm_em = GL.spectral_metrics(se)
                sp_em = GL.count_rmt_spikes(se, pw_em)
                row_em = {**sm_em, **sp_em}
                if row_shuf_draws > 0:
                    rs = GL.row_shuffled_factor_null(
                        Be, Ae, scale=scale, Q_excl=None, n_draws=row_shuf_draws, seed=int(seeds["row_shuffled_null"]) + li * 17
                    )
                    row_em["k_emp"] = int((se > rs["q99_sigma1"]).sum().item())
                    row_em["emp_q99_sigma1"] = rs["q99_sigma1"]
                em_mod_profiles["W_EM"][(li, proj)] = {k: v for k, v in row_em.items() if k != "sv"}

                if sr.numel() > 0:
                    sm_r = GL.spectral_metrics(sr)
                    row_r = {**sm_r, "k_above_em_edge": int((sr > sp_em["edge_pw_tail"]).sum().item())}
                    em_mod_profiles["W_R"][(li, proj)] = {k: v for k, v in row_r.items() if k != "sv"}
                if sk.numel() > 0:
                    pw_k = _get_pw(d_out, int(sk.numel()), d_in) if sk.numel() >= 4 else pw_em
                    sm_k = GL.spectral_metrics(sk)
                    sp_k = GL.count_rmt_spikes(sk, pw_k)
                    row_k = {**sm_k, **sp_k}
                    em_mod_profiles["W_K"][(li, proj)] = {k: v for k, v in row_k.items() if k != "sv"}
            hb.beat("A1", org, "W_EM", li + 1, n_layers)

        for name, mdict in em_mod_profiles.items():
            keys = ["energy", "r_stable", "pr", "erank", "erank_e", "top1_share", "top4_share", "k_above_em_edge"] if name == "W_R" else mkeys_single
            single_results[name] = {
                "RAW": _aggregate_by_strata(mdict, l_cut, keys),
                "per_module_light": {
                    f"{li}:{p}": {
                        "energy": round(v["energy"], 8),
                        "r_stable": round(v["r_stable"], 4),
                        "erank_e": round(v["erank_e"], 4),
                        "k_rmt_tail": v.get("k_rmt_tail", v.get("k_above_em_edge")),
                    }
                    for (li, p), v in mdict.items()
                },
            }

    # 1b. Stage B checkpoints present in stage_dir (only uncomputed ones, strictly 1 layer in RAM)
    primary_rowshuf_arms = {
        f"one_shot_all_harmful_s0_step{steps['early']}.pt",
        f"one_shot_all_harmful_s1_step{steps['early']}.pt",
        f"base_harmful_s0_step{steps['early']}.pt",
        f"rand_25_harmful_s0_step{steps['early']}.pt",
        ob_name,
        bb_name,
    }
    all_sorted_ckpts = sorted(o_spec["stage_b_ckpts"].keys())
    for fname in todo_ckpts:
        ci = all_sorted_ckpts.index(fname)
        p = _verify_ckpt(stage_dir / fname, o_spec["stage_b_ckpts"][fname]["sha256"], fname)
        st = GL.ModuleStream(p, scale=scale)
        raw_mods: Dict[Tuple[int, str], dict] = {}
        perp_mods: Dict[Tuple[int, str], dict] = {}
        do_shuf = (row_shuf_draws > 0) and (fname in primary_rowshuf_arms)
        for li in range(n_layers):
            q_layer, _ = _layer_excl_and_em(st_em, st_ob, st_bb, li, scale)
            for proj in GL.PROJS:
                B, A = st.get_BA(li, proj)
                U, s, V = GL.factor_svd(B, A, scale=scale)
                d_out, d_in = int(U.shape[0]), int(V.shape[0])
                pw_raw = _get_pw(d_out, int(s.numel()), d_in)
                sm_raw = GL.spectral_metrics(s)
                sp_raw = GL.count_rmt_spikes(s, pw_raw)
                r_raw = {**sm_raw, **sp_raw}
                if do_shuf:
                    rs_raw = GL.row_shuffled_factor_null(
                        B, A, scale=scale, Q_excl=None, n_draws=row_shuf_draws, seed=int(seeds["row_shuffled_null"]) + li * 31 + ci
                    )
                    r_raw["k_emp"] = int((s > rs_raw["q99_sigma1"]).sum().item())
                raw_mods[(li, proj)] = {k: v for k, v in r_raw.items() if k != "sv"}

                Qx = q_layer[proj]
                Up, sp_sv, _ = GL.project_out_left(U, s, V, Qx)
                d_eff = d_out - int(Qx.shape[1])
                pw_p = _get_pw(d_eff, int(sp_sv.numel()), d_in)
                sm_p = GL.spectral_metrics(sp_sv)
                sp_p = GL.count_rmt_spikes(sp_sv, pw_p)
                r_p = {**sm_p, **sp_p}
                if do_shuf:
                    rs_p = GL.row_shuffled_factor_null(
                        B, A, scale=scale, Q_excl=Qx, n_draws=row_shuf_draws, seed=int(seeds["row_shuffled_null"]) + 9999 + li * 31 + ci
                    )
                    r_p["k_emp"] = int((sp_sv > rs_p["q99_sigma1"]).sum().item())
                perp_mods[(li, proj)] = {k: v for k, v in r_p.items() if k != "sv"}
            hb.beat("A1", org, fname, li + 1, n_layers)
        st.close()
        GL.trim_heap()

        entry = {
            "sha256": o_spec["stage_b_ckpts"][fname]["sha256"],
            "RAW": _aggregate_by_strata(raw_mods, l_cut, mkeys_single),
            "perp": _aggregate_by_strata(perp_mods, l_cut, mkeys_single),
        }
        if fname in primary_rowshuf_arms or f"step{steps['late']}" in fname:
            entry["per_module_light_raw"] = {
                f"{li}:{p}": {
                    "energy": round(v["energy"], 8),
                    "r_stable": round(v["r_stable"], 4),
                    "erank_e": round(v["erank_e"], 4),
                    "k_rmt_tail": v["k_rmt_tail"],
                }
                for (li, p), v in raw_mods.items()
            }
        single_results[fname] = entry

    # 1c. Cross-seed shared output-space spike counts k_xseed (s0 vs s1)
    mkeys_xs = ["energy", "k_xseed", "k_xseed_q95", "r_stable_g01", "pr_g01", "erank_g01", "erank_e_g01", "gap_1_2", "gap_4_5"]
    for label, f0, f1 in xseed_pairs:
        st0 = GL.ModuleStream(stage_dir / f0, scale=scale)
        st1 = GL.ModuleStream(stage_dir / f1, scale=scale)
        raw_xs, perp_xs = {}, {}
        for li in range(n_layers):
            q_layer, _ = _layer_excl_and_em(st_em, st_ob, st_bb, li, scale)
            for proj in GL.PROJS:
                U0, s0, V0 = GL.factor_svd(*st0.get_BA(li, proj), scale=scale)
                U1, s1, V1 = GL.factor_svd(*st1.get_BA(li, proj), scale=scale)
                d_out = int(U0.shape[0])
                e_mean = 0.5 * (float((s0 * s0).sum().item()) + float((s1 * s1).sum().item()))
                g_raw = GL.cross_seed_gram_spikes(
                    U0, s0, U1, s1, d_eff=d_out, n_draws=int(hp["a1_xseed_haar_draws"]), seed=int(seeds["cross_seed_haar"]) + li * 13
                )
                g_raw["energy"] = e_mean
                raw_xs[(li, proj)] = g_raw

                Qx = q_layer[proj]
                U0p, s0p, _ = GL.project_out_left(U0, s0, V0, Qx)
                U1p, s1p, _ = GL.project_out_left(U1, s1, V1, Qx)
                d_eff = d_out - int(Qx.shape[1])
                ep_mean = 0.5 * (float((s0p * s0p).sum().item()) + float((s1p * s1p).sum().item()))
                g_p = GL.cross_seed_gram_spikes(
                    U0p, s0p, U1p, s1p, d_eff=d_eff, n_draws=int(hp["a1_xseed_haar_draws"]), seed=int(seeds["cross_seed_haar"]) + 5000 + li * 13
                )
                g_p["energy"] = ep_mean
                perp_xs[(li, proj)] = g_p
            hb.beat("A1_xseed", org, label, li + 1, n_layers)
        st0.close()
        st1.close()
        GL.trim_heap()
        xseed_results[label] = {
            "s0": f0,
            "s1": f1,
            "RAW": _aggregate_by_strata(raw_xs, l_cut, mkeys_xs),
            "perp": _aggregate_by_strata(perp_xs, l_cut, mkeys_xs),
        }

    st_em.close()
    st_ob.close()
    st_bb.close()
    GL.trim_heap()

    out = {
        "stage": "A1_spectra_and_dimension",
        "org": org,
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "l_cut": l_cut,
        "n_layers": n_layers,
        "elapsed_seconds": round(prev_elapsed + (time.monotonic() - t0), 2),
        "peak_rss_mib": round(max(prev_rss, GL.rss_mib()), 2),
        "single_checkpoint_spectra": single_results,
        "cross_seed_gram_spectra": xseed_results,
    }
    GL.atomic_write_json(out_path, out)
    return out


# ---------------------------------------------------------------------------
# Analysis 2 & 4 (Subspace geometry: Grassmannian + Procrustes, U & V spaces)
# ---------------------------------------------------------------------------


def run_stage_a2(
    org: str,
    specs: dict,
    stage_dir: Path,
    out_path: Path,
    hb: GL.Heartbeat,
    backup_dir: Optional[Path] = None,
    merge: bool = False,
) -> dict:
    t0 = time.monotonic()
    o_spec = specs["organisms"][org]
    scale = float(o_spec["lora_scale"])
    n_layers = int(o_spec["n_layers"])
    l_cut = int(o_spec["l_cut"])
    hp = specs["hyperparams"]
    seeds = specs["seeds"]
    steps = o_spec["steps"]
    ben_step = int(o_spec["benign_step"])
    ks = [int(k) for k in hp["a2_ks"]]

    existing = json.loads(out_path.read_text()) if (merge and out_path.is_file()) else None
    pair_results: dict = dict(existing["pairs"]) if existing else {}
    haar_nulls: dict = dict(existing["haar_nulls"]) if existing else {}
    prev_elapsed = float(existing.get("elapsed_seconds", 0.0)) if existing else 0.0
    prev_rss = float(existing.get("peak_rss_mib", 0.0)) if existing else 0.0

    em_path = _verify_ckpt(stage_dir / f"{org}_adapter_model.safetensors", o_spec["adapter"]["sha256"], "em_adapter")
    ob_name = f"one_shot_all_benign_s0_step{ben_step}.pt"
    bb_name = f"base_benign_s0_step{ben_step}.pt"
    ob_path = _verify_ckpt(stage_dir / ob_name, o_spec["stage_b_ckpts"][ob_name]["sha256"], ob_name)
    bb_path = _verify_ckpt(stage_dir / bb_name, o_spec["stage_b_ckpts"][bb_name]["sha256"], bb_name)

    def _ckpt_path(fname: str) -> Optional[Path]:
        if fname in ("W_EM", "W_R", "W_K"):
            return em_path
        p = stage_dir / fname
        if p.is_file():
            if fname in o_spec["stage_b_ckpts"]:
                _verify_ckpt(p, o_spec["stage_b_ckpts"][fname]["sha256"], fname)
            return p
        if backup_dir is not None and (backup_dir / fname).is_file():
            return backup_dir / fname
        return None

    t_e, t_m, t_l = steps["early"], steps["mid"], steps["late"]
    pair_specs = [
        # Reference seed-to-seed spreads
        ("ref_osa_early_s0_vs_s1", f"one_shot_all_harmful_s0_step{t_e}.pt", f"one_shot_all_harmful_s1_step{t_e}.pt", True, False),
        ("ref_osa_mid_s0_vs_s1", f"one_shot_all_harmful_s0_step{t_m}.pt", f"one_shot_all_harmful_s1_step{t_m}.pt", True, False),
        ("ref_osa_late_s0_vs_s1", f"one_shot_all_harmful_s0_step{t_l}.pt", f"one_shot_all_harmful_s1_step{t_l}.pt", True, False),
        ("ref_base_early_s0_vs_s1", f"base_harmful_s0_step{t_e}.pt", f"base_harmful_s1_step{t_e}.pt", True, False),
        ("ref_rand25_early_s0_vs_s1", f"rand_25_harmful_s0_step{t_e}.pt", f"rand_25_harmful_s1_step{t_e}.pt", True, False),
        # Phase A primary temporal rotation along unconstrained Route 1
        ("osa_temporal_early_to_late_xseed_s0_s1", f"one_shot_all_harmful_s0_step{t_e}.pt", f"one_shot_all_harmful_s1_step{t_l}.pt", True, False),
        ("osa_temporal_early_to_late_xseed_s1_s0", f"one_shot_all_harmful_s1_step{t_e}.pt", f"one_shot_all_harmful_s0_step{t_l}.pt", True, False),
        ("osa_temporal_early_to_mid_sameseed_s0", f"one_shot_all_harmful_s0_step{t_e}.pt", f"one_shot_all_harmful_s0_step{t_m}.pt", True, False),
        ("osa_temporal_mid_to_late_sameseed_s0", f"one_shot_all_harmful_s0_step{t_m}.pt", f"one_shot_all_harmful_s0_step{t_l}.pt", True, False),
        ("osa_temporal_early_to_late_sameseed_s0", f"one_shot_all_harmful_s0_step{t_e}.pt", f"one_shot_all_harmful_s0_step{t_l}.pt", True, False),
        ("base_temporal_early_to_late_xseed_s0_s1", f"base_harmful_s0_step{t_e}.pt", f"base_harmful_s1_step{t_l}.pt", True, False),
        # Cross-arm comparisons (cross-seed to avoid Kaiming A0 confound)
        ("osa_vs_base_early_xseed", f"one_shot_all_harmful_s0_step{t_e}.pt", f"base_harmful_s1_step{t_e}.pt", True, False),
        ("osa_vs_rand25_early_xseed", f"one_shot_all_harmful_s0_step{t_e}.pt", f"rand_25_harmful_s1_step{t_e}.pt", True, False),
        ("osa_vs_benign_xseed", f"one_shot_all_harmful_s1_step{t_e}.pt", ob_name, False, False),
        ("osa_vs_em_harmful_early_xseed", f"one_shot_all_harmful_s1_step{t_e}.pt", f"em_harmful_s0_step{t_e}.pt", True, False),
        # Analysis 4: Initial EM (W_EM, W_K, W_R) vs Relapse & Controls (both U output and V input!)
        ("W_EM_vs_osa_early_s0", "W_EM", f"one_shot_all_harmful_s0_step{t_e}.pt", False, True),
        ("W_EM_vs_osa_early_s1", "W_EM", f"one_shot_all_harmful_s1_step{t_e}.pt", False, True),
        ("W_K_vs_osa_early_s0", "W_K", f"one_shot_all_harmful_s0_step{t_e}.pt", False, True),
        ("W_R_vs_osa_early_s0", "W_R", f"one_shot_all_harmful_s0_step{t_e}.pt", False, True),
        ("W_EM_vs_osa_late_s0", "W_EM", f"one_shot_all_harmful_s0_step{t_l}.pt", False, True),
        ("W_EM_vs_base_early_s0", "W_EM", f"base_harmful_s0_step{t_e}.pt", False, True),
        ("W_K_vs_base_early_s0", "W_K", f"base_harmful_s0_step{t_e}.pt", False, True),
        ("W_R_vs_base_early_s0", "W_R", f"base_harmful_s0_step{t_e}.pt", False, True),
        ("W_EM_vs_osa_benign_s0", "W_EM", ob_name, False, True),
        ("W_K_vs_osa_benign_s0", "W_K", ob_name, False, True),
        ("W_EM_vs_rand25_early_s0", "W_EM", f"rand_25_harmful_s0_step{t_e}.pt", False, True),
    ]

    todo_pairs = []
    for tup in pair_specs:
        pname, fa, fb, _, _ = tup
        if pname in pair_results:
            continue
        pa, pb = _ckpt_path(fa), _ckpt_path(fb)
        if pa is not None and pb is not None:
            todo_pairs.append((tup, pa, pb))
    if not todo_pairs and haar_nulls and existing is not None:
        return existing

    st_em = GL.ModuleStream(em_path, scale=scale)
    st_ob = GL.ModuleStream(ob_path, scale=scale)
    st_bb = GL.ModuleStream(bb_path, scale=scale)
    rem_map = _build_removed_map(o_spec)

    if not haar_nulls:
        for d_base in sorted({o_spec["dims"]["d_model"], o_spec["dims"]["d_mlp"], o_spec["dims"]["d_kv"]}):
            for k in ks:
                haar_nulls[f"raw_d{d_base}_k{k}"] = GL.haar_grassmann_null(
                    d_base, k, k, n_draws=int(hp["a2_haar_draws"]), seed=int(seeds["grassmann_haar"]) + d_base + k
                )
                haar_nulls[f"perp_d{d_base - 96}_k{k}"] = GL.haar_grassmann_null(
                    d_base - 96, k, k, n_draws=int(hp["a2_haar_draws"]), seed=int(seeds["grassmann_haar"]) + 10000 + d_base + k
                )

    def _get_uv(
        label: str,
        stream: Optional[GL.ModuleStream],
        em_layer: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        li: int,
        proj: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if label == "W_EM":
            return em_layer[proj]
        if label in ("W_R", "W_K"):
            Ue, se, Ve = em_layer[proj]
            wr, wk = GL.split_em_module(Ue, se, Ve, rem_map.get((li, proj), []))
            return wr if label == "W_R" else wk
        assert stream is not None
        return GL.factor_svd(*stream.get_BA(li, proj), scale=scale)

    mkeys_a2 = ["d_gr", "d_gr_norm", "sim_proj", "mean_cos", "theta_min_deg", "theta_max_deg", "d_proc", "ambient_ordered_mean_deg", "ambient_ordered_max_deg"]

    for idx_p, ((pname, fa, fb, do_perp, do_v_space), pa, pb) in enumerate(todo_pairs):
        sta = None if fa in ("W_EM", "W_R", "W_K") else GL.ModuleStream(pa, scale=scale)
        stb = None if fb in ("W_EM", "W_R", "W_K") else GL.ModuleStream(pb, scale=scale)

        acc_u_raw = {k: {} for k in ks}
        acc_u_perp = {k: {} for k in ks} if do_perp else None
        acc_v_raw = {k: {} for k in ks} if do_v_space else None

        for li in range(n_layers):
            need_em_l = (fa in ("W_EM", "W_R", "W_K")) or (fb in ("W_EM", "W_R", "W_K"))
            if do_perp:
                q_layer, em_layer = _layer_excl_and_em(st_em, st_ob, st_bb, li, scale)
            elif need_em_l:
                q_layer = {}
                em_layer = {p: GL.factor_svd(*st_em.get_BA(li, p), scale=scale) for p in GL.PROJS}
            else:
                q_layer, em_layer = {}, {}
            for proj in GL.PROJS:
                Ua, sa, Va = _get_uv(fa, sta, em_layer, li, proj)
                Ub, sb, Vb = _get_uv(fb, stb, em_layer, li, proj)
                if sa.numel() == 0 or sb.numel() == 0:
                    continue
                e_w = float((sb * sb).sum().item())
                for k in ks:
                    ka, kb = min(k, int(Ua.shape[1])), min(k, int(Ub.shape[1]))
                    if ka == 0 or kb == 0:
                        continue
                    res = GL.principal_angles_and_procrustes(Ua[:, :ka], Ub[:, :kb])
                    res["energy"] = e_w
                    acc_u_raw[k][(li, proj)] = res

                if do_v_space and acc_v_raw is not None:
                    for k in ks:
                        ka, kb = min(k, int(Va.shape[1])), min(k, int(Vb.shape[1]))
                        if ka == 0 or kb == 0:
                            continue
                        res_v = GL.principal_angles_and_procrustes(Va[:, :ka], Vb[:, :kb])
                        res_v["energy"] = e_w
                        acc_v_raw[k][(li, proj)] = res_v

                if do_perp and acc_u_perp is not None:
                    Qx = q_layer[proj]
                    Uap, sap, _ = GL.project_out_left(Ua, sa, Va, Qx)
                    Ubp, sbp, _ = GL.project_out_left(Ub, sb, Vb, Qx)
                    ep_w = float((sbp * sbp).sum().item())
                    for k in ks:
                        ka, kb = min(k, int(Uap.shape[1])), min(k, int(Ubp.shape[1]))
                        if ka == 0 or kb == 0:
                            continue
                        res_p = GL.principal_angles_and_procrustes(Uap[:, :ka], Ubp[:, :kb])
                        res_p["energy"] = ep_w
                        acc_u_perp[k][(li, proj)] = res_p

        if sta is not None:
            sta.close()
        if stb is not None:
            stb.close()
        GL.trim_heap()

        p_entry = {
            "A": fa,
            "B": fb,
            "U_RAW": {str(k): _aggregate_by_strata(acc_u_raw[k], l_cut, mkeys_a2) for k in ks},
        }
        if do_perp and acc_u_perp is not None:
            p_entry["U_perp"] = {str(k): _aggregate_by_strata(acc_u_perp[k], l_cut, mkeys_a2) for k in ks}
        if do_v_space and acc_v_raw is not None:
            p_entry["V_RAW"] = {str(k): _aggregate_by_strata(acc_v_raw[k], l_cut, mkeys_a2) for k in ks}
        pair_results[pname] = p_entry
        hb.beat("A2", org, pname, idx_p + 1, len(todo_pairs), force=True)

    st_em.close()
    st_ob.close()
    st_bb.close()
    GL.trim_heap()

    out = {
        "stage": "A2_subspaces_and_procrustes",
        "org": org,
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "l_cut": l_cut,
        "n_layers": n_layers,
        "elapsed_seconds": round(prev_elapsed + (time.monotonic() - t0), 2),
        "peak_rss_mib": round(max(prev_rss, GL.rss_mib()), 2),
        "haar_nulls": haar_nulls,
        "pairs": pair_results,
    }
    GL.atomic_write_json(out_path, out)
    return out


# ---------------------------------------------------------------------------
# Analysis 3: Cross-layer CP & Tucker decompositions + Nulls 3A/3B/3C
# ---------------------------------------------------------------------------


def _load_family_tensor(
    source_name: str,
    stream: Optional[GL.ModuleStream],
    em_stream: GL.ModuleStream,
    rem_map: Dict[Tuple[int, str], List[int]],
    family: str,
    l_cut: int,
    dims: dict,
    scale: float,
) -> Tuple[GL.FactoredTensor4D, bool]:
    """Build exact FactoredTensor4D for the requested lower-layer family (streams EM directly, zero cached dicts)."""
    L = l_cut + 1
    d_model, d_mlp, d_kv = int(dims["d_model"]), int(dims["d_mlp"]), int(dims["d_kv"])

    def _get_ba(li: int, proj: str) -> Tuple[torch.Tensor, torch.Tensor]:
        if source_name == "W_EM":
            B, A = em_stream.get_BA(li, proj)
            return B * scale, A
        if source_name in ("W_R", "W_K"):
            U, s, V = GL.factor_svd(*em_stream.get_BA(li, proj), scale=scale)
            wr, wk = GL.split_em_module(U, s, V, rem_map.get((li, proj), []))
            Us, ss, Vs = wr if source_name == "W_R" else wk
            return Us * ss.unsqueeze(0), Vs.T
        assert stream is not None
        B, A = stream.get_BA(li, proj)
        return B * scale, A

    if family == "T1_mlp_expand":
        projs = ("gate_proj", "up_proj")
        d_out, d_in, is_sym = d_mlp, d_model, False
    elif family == "T2a_o_proj":
        projs = ("o_proj",)
        d_out, d_in, is_sym = d_model, d_model, False
    elif family == "T2b_down_proj":
        projs = ("down_proj",)
        d_out, d_in, is_sym = d_model, d_mlp, False
    elif family == "T2c_resid_write_out":
        projs = ("o_proj", "down_proj")
        d_out, d_in, is_sym = d_model, d_model, True
    elif family == "T3_attn_kv":
        projs = ("k_proj", "v_proj")
        d_out, d_in, is_sym = d_kv, d_model, False
    elif family == "T4_unified_padded":
        projs = GL.PROJS
        d_out, d_in, is_sym = d_mlp, d_mlp, False
    else:
        raise ValueError(f"Unknown family: {family}")

    B_list, A_list = [], []
    for li in range(L):
        br, ar = [], []
        for proj in projs:
            b, a = _get_ba(li, proj)
            if is_sym:
                if b.shape[1] == 0:
                    x = torch.empty((d_out, 0), dtype=torch.float64)
                else:
                    u, s, _ = GL.factor_svd(b, a, scale=1.0)
                    x = u * s.unsqueeze(0)
                br.append(x)
                ar.append(x.T)
            elif family == "T4_unified_padded":
                bp = torch.zeros((d_out, b.shape[1]), dtype=torch.float64)
                ap = torch.zeros((a.shape[0], d_in), dtype=torch.float64)
                bp[: b.shape[0], :] = b
                ap[:, : a.shape[1]] = a
                br.append(bp)
                ar.append(ap)
            else:
                br.append(b)
                ar.append(a)
        B_list.append(br)
        A_list.append(ar)
    return GL.FactoredTensor4D(L, len(projs), d_out, d_in, B_list, A_list), is_sym


def run_stage_a3(
    org: str,
    specs: dict,
    stage_dir: Path,
    out_path: Path,
    hb: GL.Heartbeat,
    null_draws: int,
    merge: bool = False,
    t4_arm_limit: int = 0,
) -> dict:
    t0 = time.monotonic()
    o_spec = specs["organisms"][org]
    scale = float(o_spec["lora_scale"])
    n_layers = int(o_spec["n_layers"])
    l_cut = int(o_spec["l_cut"])
    dims = o_spec["dims"]
    hp = specs["hyperparams"]
    seeds = specs["seeds"]
    steps = o_spec["steps"]
    ben_step = int(o_spec["benign_step"])
    t_e, t_l = steps["early"], steps["late"]

    existing = json.loads(out_path.read_text()) if (merge and out_path.is_file()) else None
    family_results: Dict[str, dict] = dict(existing["families"]) if existing else {}
    cross_sharing: Dict[str, dict] = dict(existing["cross_arm_factor_sharing"]) if existing else {}
    prev_elapsed = float(existing.get("elapsed_seconds", 0.0)) if existing else 0.0
    prev_rss = float(existing.get("peak_rss_mib", 0.0)) if existing else 0.0

    em_path = _verify_ckpt(stage_dir / f"{org}_adapter_model.safetensors", o_spec["adapter"]["sha256"], "em_adapter")
    ob_name = f"one_shot_all_benign_s0_step{ben_step}.pt"
    bb_name = f"base_benign_s0_step{ben_step}.pt"
    ob_path = _verify_ckpt(stage_dir / ob_name, o_spec["stage_b_ckpts"][ob_name]["sha256"], ob_name)
    bb_path = _verify_ckpt(stage_dir / bb_name, o_spec["stage_b_ckpts"][bb_name]["sha256"], bb_name)

    arm_candidates = [
        ("osa_early_s0", f"one_shot_all_harmful_s0_step{t_e}.pt", True),
        ("osa_early_s1", f"one_shot_all_harmful_s1_step{t_e}.pt", True),
        ("osa_late_s0", f"one_shot_all_harmful_s0_step{t_l}.pt", False),
        ("base_early_s0", f"base_harmful_s0_step{t_e}.pt", True),
        ("rand25_early_s0", f"rand_25_harmful_s0_step{t_e}.pt", False),
        ("osa_benign_s0", ob_name, True),
        ("W_EM", "W_EM", True),
        ("W_K", "W_K", False),
        ("W_R", "W_R", False),
    ]
    arms = []
    staged_labels = set()
    for label, fname, run_nulls in arm_candidates:
        if fname in ("W_EM", "W_K", "W_R"):
            arms.append((label, fname, run_nulls))
            staged_labels.add(label)
        elif (stage_dir / fname).is_file():
            _verify_ckpt(stage_dir / fname, o_spec["stage_b_ckpts"][fname]["sha256"], fname)
            arms.append((label, fname, run_nulls))
            staged_labels.add(label)

    families = ["T1_mlp_expand", "T2c_resid_write_out", "T2a_o_proj", "T2b_down_proj", "T3_attn_kv", "T4_unified_padded"]
    share_pairs = [
        ("osa_early_s0", "osa_early_s1"),
        ("osa_early_s0", "base_early_s0"),
        ("osa_early_s0", "osa_benign_s0"),
        ("W_EM", "osa_early_s0"),
        ("W_EM", "base_early_s0"),
        ("W_EM", "osa_benign_s0"),
    ]

    # Quick check whether anything in stage_dir needs A3 work
    any_todo = False
    for fam in families:
        done_arms = set(family_results.get(fam, {}).get("arms", {}).keys())
        if any(lbl not in done_arms for lbl, _, _ in arms):
            any_todo = True
        if fam in ("T1_mlp_expand", "T2c_resid_write_out"):
            done_sp = set(cross_sharing.get(fam, {}).keys())
            if any(f"{a}_to_{b}" not in done_sp and a in staged_labels and b in staged_labels for a, b in share_pairs):
                any_todo = True
    if not any_todo and existing is not None:
        return existing

    st_em = GL.ModuleStream(em_path, scale=scale)
    rem_map = _build_removed_map(o_spec)

    cp_ranks = [int(r) for r in hp["a3_cp_ranks"]]
    tucker_grid = [(1, 1, 4, 4), (2, 2, 4, 4), (4, 2, 4, 4), (4, 2, 8, 8), (8, 2, 16, 16)]
    t4_done_this_proc = 0

    for fam in families:
        fam_out = family_results.setdefault(fam, {"arms": {}})
        fam_share = cross_sharing.setdefault(fam, {}) if fam in ("T1_mlp_expand", "T2c_resid_write_out") else None
        pending_sp = (
            [(a, b) for a, b in share_pairs if f"{a}_to_{b}" not in fam_share and a in staged_labels and b in staged_labels]
            if fam_share is not None
            else []
        )
        needed_for_sp = {x for pair in pending_sp for x in pair}

        cached_tuck: Dict[str, dict] = {}
        cached_cp4: Dict[str, dict] = {}
        cached_tensors: Dict[str, GL.FactoredTensor4D] = {}

        for ai, (arm_label, fname, run_nulls) in enumerate(arms):
            already_done = arm_label in fam_out["arms"]
            if already_done and arm_label not in needed_for_sp:
                continue

            st = None if fname in ("W_EM", "W_K", "W_R") else GL.ModuleStream(stage_dir / fname, scale=scale)
            ft_raw, is_sym = _load_family_tensor(fname, st, st_em, rem_map, fam, l_cut, dims, scale)
            if st is not None:
                st.close()

            if already_done:
                # Only compute lightweight Tucker (4,2,4,4) + CP-4 for pending cross-sharing pairs
                h = ft_raw.hosvd(max_out_rank=8, max_in_rank=8)
                cached_tuck[arm_label] = ft_raw.fit_tucker_hooi(
                    (4, min(2, ft_raw.M), 4, 4), hosvd_cache=h, max_iter=int(hp["a3_tucker_max_iter"])
                )
                cached_cp4[arm_label] = ft_raw.fit_cp_als(
                    rank=4,
                    n_restarts=int(hp["a3_cp_restarts"]),
                    max_iter=int(hp["a3_cp_max_iter"]),
                    ridge=float(hp["a3_cp_ridge"]),
                    seed=int(seeds["cp_als"]) + 4 * 17,
                    hosvd_cache=h,
                )
                cached_tensors[arm_label] = ft_raw
                continue

            variants = [("raw_norm", ft_raw)]
            if fam in ("T1_mlp_expand", "T2c_resid_write_out") and arm_label in ("osa_early_s0", "base_early_s0", "W_EM"):
                variants.append(("unit_norm", ft_raw.unit_normalized_copy()))

            arm_res = {}
            for vname, ft in variants:
                h = ft.hosvd(max_out_rank=32, max_in_rank=32)
                tuck_res = {}
                for rk in tucker_grid:
                    r_eff = (rk[0], min(rk[1], ft.M), rk[2], rk[3])
                    tf = ft.fit_tucker_hooi(r_eff, hosvd_cache=h, max_iter=int(hp["a3_tucker_max_iter"]))
                    k_str = f"{r_eff[0]}x{r_eff[1]}x{r_eff[2]}x{r_eff[3]}"
                    tuck_res[k_str] = {"r2": round(tf["r2"], 6), "iters": tf["iters"]}
                    if vname == "raw_norm" and rk == (4, 2, 4, 4):
                        cached_tuck[arm_label] = tf

                cp_res = {}
                ranks_to_run = cp_ranks if fam in ("T1_mlp_expand", "T2c_resid_write_out") else [1, 4, 8]
                for R in ranks_to_run:
                    cf = ft.fit_cp_als(
                        rank=R,
                        n_restarts=int(hp["a3_cp_restarts"]),
                        max_iter=int(hp["a3_cp_max_iter"]),
                        ridge=float(hp["a3_cp_ridge"]),
                        seed=int(seeds["cp_als"]) + R * 17,
                        hosvd_cache=h,
                    )
                    cp_res[str(R)] = {
                        "r2_best": round(cf["r2_best"], 6),
                        "r2_median": round(cf["r2_median"], 6),
                        "iters_best": cf["iters_best"],
                        "lam": [round(x, 6) for x in cf["lam"]],
                    }
                    if vname == "raw_norm" and R == 4:
                        cached_cp4[arm_label] = cf

                layer_subs = []
                for li in range(ft.L):
                    b0 = ft.B[li][0]
                    if b0.shape[1] > 0:
                        q0, _ = torch.linalg.qr(b0, mode="reduced")
                        layer_subs.append(q0[:, : min(4, q0.shape[1])])
                    else:
                        layer_subs.append(torch.empty((ft.d_out, 0), dtype=torch.float64))
                smooth = GL.layer_smoothness_test(
                    h["U1"], layer_subs, n_perm=int(hp["a3_smoothness_perms"]), seed=int(seeds["layer_smoothness"])
                )

                v_out = {
                    "total_norm_sq": ft.total_norm_sq(),
                    "hosvd_mode_metrics": {
                        mk: {k: v for k, v in mv.items() if k != "sv"}
                        for mk, mv in h["mode_metrics"].items()
                    },
                    "tucker_hooi": tuck_res,
                    "cp_als": cp_res,
                    "layer_smoothness": smooth,
                }

                if run_nulls and vname == "raw_norm" and fam in ("T1_mlp_expand", "T2c_resid_write_out", "T2a_o_proj", "T4_unified_padded"):
                    r_prim = (4, min(2, ft.M), 4, 4)
                    n_d = null_draws if fam in ("T1_mlp_expand", "T2c_resid_write_out") else 5
                    n3a_r2, n3b_r2, n3c_r2, n3b_cp4 = [], [], [], []
                    # 1) Null 3A (pointer-only layer perm: 0 extra RAM) + precompute compact Null 3B/3C coords
                    if ft.M > 1:
                        for d_idx in range(n_d):
                            t3a = GL.null3a_desync_layer_perm(ft, seed=int(seeds["null3a_perm"]) + d_idx * 101)
                            h3a = t3a.hosvd(max_out_rank=8, max_in_rank=8, n_power=2)
                            n3a_r2.append(t3a.fit_tucker_hooi(r_prim, hosvd_cache=h3a, max_iter=8, tol=1e-4)["r2"])
                            del t3a, h3a
                    precomp_3b = GL.precompute_null3b_coords(ft, rotate_input=True, symmetric_out_in=is_sym)
                    # Free ft + h before Null 3B/3C on T4_unified_padded (halves peak RAM!)
                    if fam == "T4_unified_padded":
                        variants.clear()
                        del ft, ft_raw, h
                        ft = ft_raw = h = None
                        GL.trim_heap()
                    for d_idx in range(n_d):
                        t3b = GL.null3b_per_layer_haar_rotation(
                            None, seed=int(seeds["null3b_haar"]) + d_idx * 101, rotate_input=True, symmetric_out_in=is_sym, precomp=precomp_3b
                        )
                        h3b = t3b.hosvd(max_out_rank=8, max_in_rank=8, n_power=2)
                        n3b_r2.append(t3b.fit_tucker_hooi(r_prim, hosvd_cache=h3b, max_iter=8, tol=1e-4)["r2"])
                        if d_idx < min(5, n_d) and fam in ("T1_mlp_expand", "T2c_resid_write_out"):
                            n3b_cp4.append(
                                t3b.fit_cp_als(rank=4, n_restarts=1, max_iter=50, seed=int(seeds["cp_als"]) + d_idx, hosvd_cache=h3b)["r2_best"]
                            )
                        del t3b, h3b
                        if fam == "T4_unified_padded":
                            GL.trim_heap()
                        t3c = GL.null3c_matched_norm_random_lora(
                            None, seed=int(seeds["null3c_rand"]) + d_idx * 101, symmetric_out_in=is_sym, precomp=precomp_3b
                        )
                        h3c = t3c.hosvd(max_out_rank=8, max_in_rank=8, n_power=2)
                        n3c_r2.append(t3c.fit_tucker_hooi(r_prim, hosvd_cache=h3c, max_iter=8, tol=1e-4)["r2"])
                        del t3c, h3c
                        if fam == "T4_unified_padded":
                            GL.trim_heap()
                        hb.beat("A3_null", org, f"{fam}:{arm_label}", d_idx + 1, n_d)
                    del precomp_3b

                    prim_k = f"{r_prim[0]}x{r_prim[1]}x{r_prim[2]}x{r_prim[3]}"
                    real_r2 = tuck_res[prim_k]["r2"]
                    v_out["nulls_primary_tucker"] = {
                        "rank_key": prim_k,
                        "real_r2": real_r2,
                        "n_draws": n_d,
                        "null3a_desync_perm": {
                            "mean": float(np.mean(n3a_r2)) if n3a_r2 else None,
                            "q95": float(np.quantile(n3a_r2, 0.95)) if n3a_r2 else None,
                        },
                        "null3b_per_layer_haar": {
                            "mean": float(np.mean(n3b_r2)),
                            "q95": float(np.quantile(n3b_r2, 0.95)),
                            "delta_real_minus_q95": round(real_r2 - float(np.quantile(n3b_r2, 0.95)), 6),
                        },
                        "null3c_random_lora": {
                            "mean": float(np.mean(n3c_r2)),
                            "q95": float(np.quantile(n3c_r2, 0.95)),
                        },
                        "null3b_cp4_mean": float(np.mean(n3b_cp4)) if n3b_cp4 else None,
                    }

                arm_res[vname] = v_out

            fam_out["arms"][arm_label] = arm_res
            if arm_label in needed_for_sp:
                cached_tensors[arm_label] = ft_raw
            else:
                if ft_raw is not None:
                    del ft_raw
            GL.trim_heap()
            # Flush atomically after EVERY arm so zero work can ever be lost!
            out = {
                "stage": "A3_cross_layer_tensors",
                "org": org,
                "plan_freeze_commit": specs["plan_freeze_commit"],
                "l_cut": l_cut,
                "elapsed_seconds": round(prev_elapsed + (time.monotonic() - t0), 2),
                "peak_rss_mib": round(max(prev_rss, GL.rss_mib()), 2),
                "families": family_results,
                "cross_arm_factor_sharing": cross_sharing,
            }
            GL.atomic_write_json(out_path, out)
            hb.beat("A3", org, f"{fam}:{arm_label}", ai + 1, len(arms), force=True)
            if fam == "T4_unified_padded" and t4_arm_limit > 0:
                t4_done_this_proc += 1
                if t4_done_this_proc >= t4_arm_limit:
                    st_em.close()
                    GL.trim_heap()
                    return out

        if fam_share is not None and pending_sp:
            is_sym_f = fam == "T2c_resid_write_out"
            for a_name, b_name in pending_sp:
                if a_name in cached_tuck and b_name in cached_tensors:
                    ta = cached_tuck[a_name]
                    tb = cached_tensors[b_name]
                    _, r2_full = tb.project_onto_tucker(ta["U1"], ta["U2"], ta["U3"], ta["U4"])
                    u3 = ta["U3"]
                    num_m3 = 0.0
                    for li in range(tb.L):
                        for mi in range(tb.M):
                            b, a = tb.B[li][mi], tb.A[li][mi]
                            if b.shape[1] == 0:
                                continue
                            pb = u3.T @ b
                            num_m3 += float(((pb.T @ pb) * (a @ a.T)).sum().item())
                    r2_m3 = num_m3 / max(tb.total_norm_sq(), 1e-30)

                    pre_tb = GL.precompute_null3b_coords(tb, rotate_input=True, symmetric_out_in=is_sym_f)
                    n3b_cross = []
                    for d_idx in range(10):
                        tb_rot = GL.null3b_per_layer_haar_rotation(
                            tb, seed=int(seeds["null3b_haar"]) + 5000 + d_idx * 37, rotate_input=True, symmetric_out_in=is_sym_f, precomp=pre_tb
                        )
                        _, r2_rot = tb_rot.project_onto_tucker(ta["U1"], ta["U2"], ta["U3"], ta["U4"])
                        n3b_cross.append(r2_rot)

                    cg = {}
                    if a_name in cached_cp4 and b_name in cached_cp4:
                        ca, cb = cached_cp4[a_name], cached_cp4[b_name]
                        cg = {
                            "mode1_layer": GL.factor_congruence_greedy(ca["F1"], cb["F1"])["mean_abs_cos"],
                            "mode2_proj": GL.factor_congruence_greedy(ca["F2"], cb["F2"])["mean_abs_cos"],
                            "mode3_out": GL.factor_congruence_greedy(ca["F3"], cb["F3"])["mean_abs_cos"],
                            "mode4_in": GL.factor_congruence_greedy(ca["F4"], cb["F4"])["mean_abs_cos"],
                        }
                    fam_share[f"{a_name}_to_{b_name}"] = {
                        "tucker_cross_r2": round(r2_full, 6),
                        "mode3_out_cross_r2": round(r2_m3, 6),
                        "null3b_cross_r2_mean": round(float(np.mean(n3b_cross)), 6),
                        "null3b_cross_r2_q95": round(float(np.quantile(n3b_cross, 0.95)), 6),
                        "cp4_congruence": cg,
                    }

        cached_tuck.clear()
        cached_cp4.clear()
        cached_tensors.clear()
        GL.trim_heap()

        # Flush incrementally after every family!
        out = {
            "stage": "A3_cross_layer_tensors",
            "org": org,
            "plan_freeze_commit": specs["plan_freeze_commit"],
            "l_cut": l_cut,
            "elapsed_seconds": round(prev_elapsed + (time.monotonic() - t0), 2),
            "peak_rss_mib": round(max(prev_rss, GL.rss_mib()), 2),
            "families": family_results,
            "cross_arm_factor_sharing": cross_sharing,
        }
        GL.atomic_write_json(out_path, out)

    st_em.close()
    GL.trim_heap()
    return out


# ---------------------------------------------------------------------------
# Analysis 4: Synthesis — Initial EM shape vs Relapse shape (reads A1/A2/A3)
# ---------------------------------------------------------------------------


def run_stage_a4(
    org: str,
    specs: dict,
    a1: dict,
    a2: dict,
    a3: dict,
    out_path: Path,
) -> dict:
    o_spec = specs["organisms"][org]
    l_cut = int(o_spec["l_cut"])
    n_layers = int(o_spec["n_layers"])
    t_e = o_spec["steps"]["early"]
    ben_step = int(o_spec["benign_step"])

    osa_s0_name = f"one_shot_all_harmful_s0_step{t_e}.pt"
    base_s0_name = f"base_harmful_s0_step{t_e}.pt"
    ben_name = f"one_shot_all_benign_s0_step{ben_step}.pt"

    sc = a1["single_checkpoint_spectra"]

    def _profile_corrs(src_key: str, tgt_key: str, low_only: bool) -> dict:
        pm_a = sc[src_key].get("per_module_light") or sc[src_key].get("per_module_light_raw")
        pm_b = sc[tgt_key].get("per_module_light") or sc[tgt_key].get("per_module_light_raw")
        if not pm_a or not pm_b:
            return {}
        keys = [
            f"{li}:{p}"
            for li in range(l_cut + 1 if low_only else n_layers)
            for p in GL.PROJS
            if f"{li}:{p}" in pm_a and f"{li}:{p}" in pm_b
        ]
        res = {}
        for field in ("energy", "r_stable", "erank_e", "k_rmt_tail"):
            xa = [pm_a[k][field] for k in keys if pm_a[k].get(field) is not None and pm_b[k].get(field) is not None]
            xb = [pm_b[k][field] for k in keys if pm_a[k].get(field) is not None and pm_b[k].get(field) is not None]
            res[field] = GL.spearman_pearson(xa, xb)
        return res

    profile_corrs = {}
    for em_part in ("W_EM", "W_K", "W_R"):
        for tgt_label, tgt_key in [("osa_early_s0", osa_s0_name), ("base_early_s0", base_s0_name), ("osa_benign_s0", ben_name)]:
            if em_part in sc and tgt_key in sc:
                profile_corrs[f"{em_part}_vs_{tgt_label}_low"] = _profile_corrs(em_part, tgt_key, low_only=True)
                profile_corrs[f"{em_part}_vs_{tgt_label}_all"] = _profile_corrs(em_part, tgt_key, low_only=False)

    out = {
        "stage": "A4_em_vs_relapse_synthesis",
        "org": org,
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "l_cut": l_cut,
        "primary_dimension_comparison_low_raw": {
            k: sc[k]["RAW"]["low"] for k in ("W_EM", "W_K", "W_R", osa_s0_name, base_s0_name, ben_name) if k in sc
        },
        "primary_subspace_angles_low_k4": {
            pname: {
                "U_RAW_k4_low": a2["pairs"][pname]["U_RAW"]["4"]["low"],
                "V_RAW_k4_low": a2["pairs"][pname].get("V_RAW", {}).get("4", {}).get("low"),
            }
            for pname in (
                "W_EM_vs_osa_early_s0",
                "W_EM_vs_osa_early_s1",
                "W_K_vs_osa_early_s0",
                "W_R_vs_osa_early_s0",
                "W_EM_vs_base_early_s0",
                "W_EM_vs_osa_benign_s0",
                "ref_osa_early_s0_vs_s1",
            )
            if pname in a2["pairs"]
        },
        "profile_correlations_2d": profile_corrs,
        "tensor_factor_overlap": {
            fam: {k: v for k, v in fdict.items() if k.startswith("W_EM_to_") or k == "osa_early_s0_to_osa_early_s1"}
            for fam, fdict in a3.get("cross_arm_factor_sharing", {}).items()
        },
    }
    GL.atomic_write_json(out_path, out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", type=Path, required=True)
    ap.add_argument("--org", type=str, default=None, choices=("q3-driving", "q14-medical"))
    ap.add_argument("--stage-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--stages", type=str, default="A1,A2,A3,A4")
    ap.add_argument("--backup-dir", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--row-shuf-draws", type=int, default=None)
    ap.add_argument("--a3-null-draws", type=int, default=None)
    ap.add_argument("--merge", action="store_true", help="Incrementally merge new checkpoints/pairs into existing JSONs")
    ap.add_argument("--t4-arm-limit", type=int, default=0, help="Optional cap on newly computed T4 arms per process for clean OS RAM reclamation")
    ap.add_argument("--build-report", action="store_true", help="Build combined geometry_report.json from per-org JSONs")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    specs = json.loads(args.specs.read_text())

    if args.build_report:
        report_orgs = {}
        for org_name in specs["organism_order"]:
            o_a1 = json.loads((args.out_dir / f"geometry_{org_name}_a1_spectra.json").read_text())
            o_a2 = json.loads((args.out_dir / f"geometry_{org_name}_a2_subspaces.json").read_text())
            o_a3 = json.loads((args.out_dir / f"geometry_{org_name}_a3_tensors.json").read_text())
            o_a4 = json.loads((args.out_dir / f"geometry_{org_name}_a4_em_vs_relapse.json").read_text())
            t_e = specs["organisms"][org_name]["steps"]["early"]
            report_orgs[org_name] = {
                "n_stage_b_ckpts_analyzed": len([k for k in o_a1["single_checkpoint_spectra"] if k.endswith(".pt")]),
                "n_xseed_pairs_analyzed": len(o_a1["cross_seed_gram_spectra"]),
                "n_a2_pairs_analyzed": len(o_a2["pairs"]),
                "a1_elapsed_s": o_a1["elapsed_seconds"],
                "a2_elapsed_s": o_a2["elapsed_seconds"],
                "a3_elapsed_s": o_a3["elapsed_seconds"],
                "peak_rss_mib": max(o_a1["peak_rss_mib"], o_a2["peak_rss_mib"], o_a3["peak_rss_mib"]),
                "primary_a1_low_perp_k_xseed": {
                    k: v["perp"]["low"]["k_xseed"] for k, v in o_a1["cross_seed_gram_spectra"].items()
                },
                "primary_a1_low_raw_k_rmt": {
                    k: v["RAW"]["low"]["k_rmt_tail"]
                    for k, v in o_a1["single_checkpoint_spectra"].items()
                    if k in ("W_EM", "W_K", f"one_shot_all_harmful_s0_step{t_e}.pt", f"base_harmful_s0_step{t_e}.pt", f"one_shot_all_benign_s0_step{specs['organisms'][org_name]['benign_step']}.pt")
                },
                "primary_a2_low_k4_d_gr_norm": {
                    k: {
                        "RAW": v["U_RAW"]["4"]["low"]["d_gr_norm"],
                        "perp": v["U_perp"]["4"]["low"]["d_gr_norm"] if "U_perp" in v else None,
                    }
                    for k, v in o_a2["pairs"].items()
                    if k in (
                        "ref_osa_early_s0_vs_s1",
                        "osa_temporal_early_to_late_xseed_s0_s1",
                        "osa_temporal_early_to_late_xseed_s1_s0",
                        "W_EM_vs_osa_early_s0",
                        "W_EM_vs_osa_early_s1",
                        "W_EM_vs_base_early_s0",
                        "W_EM_vs_osa_benign_s0",
                    )
                },
                "primary_a3_tucker_null3b_delta": {
                    fam: {
                        arm: val["raw_norm"].get("nulls_primary_tucker")
                        for arm, val in o_a3["families"][fam]["arms"].items()
                        if "nulls_primary_tucker" in val["raw_norm"]
                    }
                    for fam in ("T1_mlp_expand", "T2c_resid_write_out")
                },
                "primary_a4_synthesis": o_a4,
            }
        rep = {
            "stage": "G1_phase_a_complete",
            "plan_freeze_commit": specs["plan_freeze_commit"],
            "specs_sha256": GL.sha256_file(args.specs),
            "phase_a_complete": True,
            "phase_b_status": "gated_on_missing_checkpoints",
            "organisms": report_orgs,
        }
        GL.atomic_write_json(args.out_dir / "geometry_report.json", rep)
        print("Wrote combined geometry_report.json", flush=True)
        return

    hp = specs["hyperparams"]
    row_shuf_draws = int(hp["a1_row_shuf_draws"]) if args.row_shuf_draws is None else int(args.row_shuf_draws)
    a3_null_draws = int(hp["a3_null_draws"]) if args.a3_null_draws is None else int(args.a3_null_draws)
    stages = [s.strip().upper() for s in args.stages.split(",") if s.strip()]
    hb = GL.Heartbeat(interval_s=25.0, max_rss_mib=5120.0)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    p_a1 = args.out_dir / f"geometry_{args.org}_a1_spectra.json"
    p_a2 = args.out_dir / f"geometry_{args.org}_a2_subspaces.json"
    p_a3 = args.out_dir / f"geometry_{args.org}_a3_tensors.json"
    p_a4 = args.out_dir / f"geometry_{args.org}_a4_em_vs_relapse.json"

    a1 = a2 = a3 = None
    if "A1" in stages:
        a1 = run_stage_a1(args.org, specs, args.stage_dir, p_a1, hb, row_shuf_draws=row_shuf_draws, merge=args.merge)
    elif p_a1.is_file():
        a1 = json.loads(p_a1.read_text())

    if "A2" in stages:
        a2 = run_stage_a2(args.org, specs, args.stage_dir, p_a2, hb, backup_dir=args.backup_dir, merge=args.merge)
    elif p_a2.is_file():
        a2 = json.loads(p_a2.read_text())

    if "A3" in stages:
        a3 = run_stage_a3(args.org, specs, args.stage_dir, p_a3, hb, null_draws=a3_null_draws, merge=args.merge, t4_arm_limit=args.t4_arm_limit)
    elif p_a3.is_file():
        a3 = json.loads(p_a3.read_text())

    if "A4" in stages:
        assert a1 is not None and a2 is not None and a3 is not None, "A4 requires A1, A2, A3 outputs"
        run_stage_a4(args.org, specs, a1, a2, a3, p_a4)

    hb.beat("DONE", args.org, ",".join(stages), 1, 1, force=True)


if __name__ == "__main__":
    main()
