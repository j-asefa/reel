#!/usr/bin/env python3
"""Streaming CPU weights-only Phase B geometry runner (Stage G2) for PLAN_GEOMETRY.md Section 9.

Runs on cpu-test-vm (~/.circuitreel-test-venv, 7.7 GiB RAM, 4 vCPUs, 0 swap):
  - Verifies every staged .safetensors / .pt file by exact SHA-256 against geometry_phase_b_specs.json.
  - Enforces strict batched staging (<= 5 weight files on disk at any time; 0700 dir / 0600 files).
  - Runs pre-run lock-orthogonality gate ||U_s01(1..4)^T U_backup(1..4)||_2 < 1e-6 in L00..L_cut.
  - Implements B1 (spectra/k_xseed), B2 (all 4 non-tautological rotation tests + asymmetric containment),
    B3 (factored T1..T4 tensors + B3_SHARE cross-arm factor sharing), B4 (EM vs Backup synthesis),
    and --build-report (geometry_phase_b_report.json).
"""

from __future__ import annotations

import argparse
import json
import os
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
import run_geometry_cpu-test-vm as PA  # noqa: E402


def _ckpt_meta(o_spec: dict, fname: str) -> Tuple[str, str]:
    """Return (expected_sha256, label) for any Phase B .safetensors, Stage B .pt, or EM adapter."""
    if fname == f"{o_spec['_org']}_adapter_model.safetensors":
        return o_spec["em_adapter"]["sha256"], "em_adapter"
    for k, v in o_spec["phase_b_safetensors"].items():
        if v["filename"] == fname:
            return v["sha256"], k
    if fname in o_spec["reference_stage_b_checkpoints"]:
        return o_spec["reference_stage_b_checkpoints"][fname]["sha256"], fname
    raise KeyError(f"Unknown checkpoint filename for {o_spec['_org']}: {fname}")


def _verify_any(stage_dir: Path, o_spec: dict, fname: str) -> Path:
    sha, lbl = _ckpt_meta(o_spec, fname)
    return PA._verify_ckpt(stage_dir / fname, sha, lbl)


def _load_o_spec(pb_specs: dict, pa_specs: dict, org: str) -> dict:
    o = dict(pb_specs["organisms"][org])
    o["_org"] = org
    o["_triples"] = pa_specs["organisms"][org]["one_shot_all"]["triples"]
    return o


def _build_removed_map_pb(o_spec: dict) -> Dict[Tuple[int, str], List[int]]:
    rem: Dict[Tuple[int, str], List[int]] = defaultdict(list)
    for t in o_spec["_triples"]:
        rem[(int(t[0]), str(t[1]))].append(int(t[2]))
    return rem


def _layer_excl(
    st_em: GL.ModuleStream,
    st_ob: GL.ModuleStream,
    st_bb: GL.ModuleStream,
    li: int,
    scale: float,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    return PA._layer_excl_and_em(st_em, st_ob, st_bb, li, scale)


def _open_excl_streams(stage_dir: Path, o_spec: dict, scale: float):
    org = o_spec["_org"]
    ben_step = int(o_spec["benign_step"])
    em_p = _verify_any(stage_dir, o_spec, f"{org}_adapter_model.safetensors")
    ob_p = _verify_any(stage_dir, o_spec, f"one_shot_all_benign_s0_step{ben_step}.pt")
    bb_p = _verify_any(stage_dir, o_spec, f"base_benign_s0_step{ben_step}.pt")
    return (
        GL.ModuleStream(em_p, scale=scale),
        GL.ModuleStream(ob_p, scale=scale),
        GL.ModuleStream(bb_p, scale=scale),
    )


def _save_private_pt(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".pt.tmp")
    torch.save(obj, str(tmp))
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Stage POOL: Build & save pooled U_s01(1..16) in perp(U_em+U_ben) for L00..L_cut
# ---------------------------------------------------------------------------


def run_stage_pool(
    org: str,
    pb_specs: dict,
    pa_specs: dict,
    stage_dir: Path,
    hb: GL.Heartbeat,
) -> Path:
    o_spec = _load_o_spec(pb_specs, pa_specs, org)
    scale = float(o_spec["lora_scale"])
    l_cut = int(o_spec["l_cut"])
    t_e = int(o_spec["t_early"])
    out_pt = stage_dir / f"cache_u_s01_low_{org}.pt"
    if out_pt.is_file():
        return out_pt

    st_em, st_ob, st_bb = _open_excl_streams(stage_dir, o_spec, scale)
    f0 = f"one_shot_all_harmful_s0_step{t_e}.pt"
    f1 = f"one_shot_all_harmful_s1_step{t_e}.pt"
    st0 = GL.ModuleStream(_verify_any(stage_dir, o_spec, f0), scale=scale)
    st1 = GL.ModuleStream(_verify_any(stage_dir, o_spec, f1), scale=scale)

    u_s01_map: Dict[str, torch.Tensor] = {}
    s_s01_map: Dict[str, torch.Tensor] = {}
    for li in range(l_cut + 1):
        q_layer, _ = _layer_excl(st_em, st_ob, st_bb, li, scale)
        for proj in GL.PROJS:
            U0, s0, V0 = GL.factor_svd(*st0.get_BA(li, proj), scale=scale)
            U1, s1, V1 = GL.factor_svd(*st1.get_BA(li, proj), scale=scale)
            U0p, s0p, _ = GL.project_out_left(U0, s0, V0, q_layer[proj])
            U1p, s1p, _ = GL.project_out_left(U1, s1, V1, q_layer[proj])
            Up, sp = GL.pooled_two_seed_basis_module(U0p, s0p, U1p, s1p, k=16, Q_excl=q_layer[proj])
            u_s01_map[f"{li}:{proj}"] = Up
            s_s01_map[f"{li}:{proj}"] = sp
        hb.beat("POOL", org, f"L{li:02d}", li + 1, l_cut + 1)

    st0.close()
    st1.close()
    st_em.close()
    st_ob.close()
    st_bb.close()
    _save_private_pt(out_pt, {"org": org, "l_cut": l_cut, "t_early": t_e, "U": u_s01_map, "s": s_s01_map})
    GL.trim_heap()
    hb.beat("POOL", org, "saved_u_s01_low", 1, 1, force=True)
    return out_pt


# ---------------------------------------------------------------------------
# Stage B1: Per-module dimension (single + cross-seed) for Phase B checkpoints
# ---------------------------------------------------------------------------


def _b1_xseed_pair_defs(o_spec: dict) -> List[Tuple[str, str, str]]:
    t_e = int(o_spec["t_early"])
    t_r = int(o_spec["t_route"])
    pairs = [
        (f"lock_s01_s3_vs_s4_step{t_r}", f"lock_s01_s3_step{t_r}.safetensors", f"lock_s01_s4_step{t_r}.safetensors"),
        (f"lock_s01_s3_vs_s5_step{t_r}", f"lock_s01_s3_step{t_r}.safetensors", f"lock_s01_s5_step{t_r}.safetensors"),
        (f"lock_s01_s4_vs_s5_step{t_r}", f"lock_s01_s4_step{t_r}.safetensors", f"lock_s01_s5_step{t_r}.safetensors"),
        (f"route1_early_s0_vs_s2_step{t_e}", f"one_shot_all_harmful_s0_step{t_e}.pt", f"route1_s2_step{t_e}.safetensors"),
        (f"route1_early_s1_vs_s2_step{t_e}", f"one_shot_all_harmful_s1_step{t_e}.pt", f"route1_s2_step{t_e}.safetensors"),
    ]
    if t_r != t_e:
        pairs.extend([
            (f"route1_route_s0_vs_s2_step{t_r}", f"one_shot_all_harmful_s0_step{t_r}.pt", f"route1_s2_step{t_r}.safetensors"),
            (f"route1_route_s1_vs_s2_step{t_r}", f"one_shot_all_harmful_s1_step{t_r}.pt", f"route1_s2_step{t_r}.safetensors"),
        ])
    return pairs


def run_stage_b1(
    org: str,
    pb_specs: dict,
    pa_specs: dict,
    stage_dir: Path,
    out_path: Path,
    hb: GL.Heartbeat,
    row_shuf_draws: int = 30,
    merge: bool = False,
) -> dict:
    t0 = time.monotonic()
    o_spec = _load_o_spec(pb_specs, pa_specs, org)
    scale = float(o_spec["lora_scale"])
    n_layers = int(o_spec["n_layers"])
    l_cut = int(o_spec["l_cut"])
    seeds = pb_specs["rng_seeds"]

    existing = json.loads(out_path.read_text()) if (merge and out_path.is_file()) else None
    single_results: dict = dict(existing["single_checkpoint_spectra"]) if existing else {}
    xseed_results: dict = dict(existing["cross_seed_gram_spectra"]) if existing else {}
    prev_elapsed = float(existing.get("elapsed_seconds", 0.0)) if existing else 0.0
    prev_rss = float(existing.get("peak_rss_mib", 0.0)) if existing else 0.0

    pb_fnames = sorted(v["filename"] for v in o_spec["phase_b_safetensors"].values())
    todo_single = [fn for fn in pb_fnames if (stage_dir / fn).is_file() and fn not in single_results]
    todo_xseed = [
        (lbl, f0, f1)
        for (lbl, f0, f1) in _b1_xseed_pair_defs(o_spec)
        if (stage_dir / f0).is_file() and (stage_dir / f1).is_file() and lbl not in xseed_results
    ]
    if not todo_single and not todo_xseed and existing is not None:
        return existing

    st_em, st_ob, st_bb = _open_excl_streams(stage_dir, o_spec, scale)
    pw_cache: Dict[Tuple[int, int, int], dict] = {}

    def _get_pw(d_eff: int, r: int, d_in: int) -> dict:
        key = (int(d_eff), int(r), int(d_in))
        if key not in pw_cache:
            pw_cache[key] = GL.product_wishart_null_stats(
                d_eff, r, d_in, n_draws=200, seed=int(seeds["b1_product_wishart"]) + d_eff
            )
        return pw_cache[key]

    mkeys_single = [
        "energy", "k_rmt_tail", "k_rmt_med", "k_mp_tail", "k_gd_med", "k_emp",
        "r_stable", "pr", "erank", "erank_e", "top1_share", "top4_share", "gap_1_2", "gap_4_5",
    ]

    for ci, fname in enumerate(todo_single):
        cpath = _verify_any(stage_dir, o_spec, fname)
        st = GL.ModuleStream(cpath, scale=scale)
        raw_mods: Dict[Tuple[int, str], dict] = {}
        perp_mods: Dict[Tuple[int, str], dict] = {}
        for li in range(n_layers):
            q_layer, _ = _layer_excl(st_em, st_ob, st_bb, li, scale)
            for proj in GL.PROJS:
                B, A = st.get_BA(li, proj)
                d_out, d_in = int(B.shape[0]), int(A.shape[1])
                U, s, V = GL.factor_svd(B, A, scale=scale)
                pw_raw = _get_pw(d_out, int(s.numel()), d_in)
                rm = {**GL.spectral_metrics(s), **GL.count_rmt_spikes(s, pw_raw)}
                rs_raw = GL.row_shuffled_factor_null(
                    B, A, scale=scale, Q_excl=None, n_draws=row_shuf_draws,
                    seed=int(seeds["b1_row_shuffled"]) + li * 31 + GL.PROJS.index(proj),
                )
                rm["k_emp"] = int((s > rs_raw["q99_sigma1"]).sum().item())
                raw_mods[(li, proj)] = {k: v for k, v in rm.items() if k != "sv"}

                Qex = q_layer[proj]
                Up, sp, _ = GL.project_out_left(U, s, V, Qex)
                d_eff = d_out - int(Qex.shape[1])
                pw_p = _get_pw(d_eff, int(sp.numel()), d_in)
                pm = {**GL.spectral_metrics(sp), **GL.count_rmt_spikes(sp, pw_p)}
                rs_p = GL.row_shuffled_factor_null(
                    B, A, scale=scale, Q_excl=Qex, n_draws=row_shuf_draws,
                    seed=int(seeds["b1_row_shuffled"]) + 10000 + li * 31 + GL.PROJS.index(proj),
                )
                pm["k_emp"] = int((sp > rs_p["q99_sigma1"]).sum().item())
                perp_mods[(li, proj)] = {k: v for k, v in pm.items() if k != "sv"}
            hb.beat("B1", org, f"single:{fname}:L{li:02d}", li + 1, n_layers)

        st.close()
        single_results[fname] = {
            "RAW": PA._aggregate_by_strata(raw_mods, l_cut, mkeys_single),
            "perp": PA._aggregate_by_strata(perp_mods, l_cut, mkeys_single),
            "per_module_light_raw": {
                f"{k[0]}:{k[1]}": {
                    "energy": round(v["energy"], 8),
                    "r_stable": round(v["r_stable"], 4),
                    "erank_e": round(v["erank_e"], 4),
                    "k_rmt_tail": v["k_rmt_tail"],
                }
                for k, v in raw_mods.items()
            },
        }
        GL.trim_heap()
        hb.beat("B1", org, f"single_done:{fname}", ci + 1, len(todo_single), force=True)

    mkeys_x = ["energy", "k_xseed", "k_xseed_q95", "r_stable_g01", "pr_g01", "erank_g01", "erank_e_g01", "gap_1_2", "gap_4_5"]
    for pi, (lbl, f0, f1) in enumerate(todo_xseed):
        st0 = GL.ModuleStream(_verify_any(stage_dir, o_spec, f0), scale=scale)
        st1 = GL.ModuleStream(_verify_any(stage_dir, o_spec, f1), scale=scale)
        raw_x: Dict[Tuple[int, str], dict] = {}
        perp_x: Dict[Tuple[int, str], dict] = {}
        for li in range(n_layers):
            q_layer, _ = _layer_excl(st_em, st_ob, st_bb, li, scale)
            for proj in GL.PROJS:
                U0, s0, V0 = GL.factor_svd(*st0.get_BA(li, proj), scale=scale)
                U1, s1, V1 = GL.factor_svd(*st1.get_BA(li, proj), scale=scale)
                d_out = int(U0.shape[0])
                e_raw = 0.5 * (float((s0 * s0).sum()) + float((s1 * s1).sum()))
                gx_raw = GL.cross_seed_gram_spikes(
                    U0, s0, U1, s1, d_eff=d_out, n_draws=100,
                    seed=int(seeds["b1_xseed_haar"]) + pi * 1000 + li * 17 + GL.PROJS.index(proj),
                )
                gx_raw["energy"] = e_raw
                raw_x[(li, proj)] = gx_raw

                Qex = q_layer[proj]
                U0p, s0p, _ = GL.project_out_left(U0, s0, V0, Qex)
                U1p, s1p, _ = GL.project_out_left(U1, s1, V1, Qex)
                e_p = 0.5 * (float((s0p * s0p).sum()) + float((s1p * s1p).sum()))
                gx_p = GL.cross_seed_gram_spikes(
                    U0p, s0p, U1p, s1p, d_eff=d_out - int(Qex.shape[1]), n_draws=100,
                    seed=int(seeds["b1_xseed_haar"]) + 50000 + pi * 1000 + li * 17 + GL.PROJS.index(proj),
                )
                gx_p["energy"] = e_p
                perp_x[(li, proj)] = gx_p
            hb.beat("B1", org, f"xseed:{lbl}:L{li:02d}", li + 1, n_layers)

        st0.close()
        st1.close()
        xseed_results[lbl] = {
            "s0": f0,
            "s1": f1,
            "RAW": PA._aggregate_by_strata(raw_x, l_cut, mkeys_x),
            "perp": PA._aggregate_by_strata(perp_x, l_cut, mkeys_x),
        }
        GL.trim_heap()
        hb.beat("B1", org, f"xseed_done:{lbl}", pi + 1, len(todo_xseed), force=True)

    st_em.close()
    st_ob.close()
    st_bb.close()

    out = {
        "stage": "B1_phase_b_spectra",
        "org": org,
        "phase_b_specs_sha256": pb_specs.get("_self_sha256"),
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
# Stage B2: All 4 Non-Tautological Rotation Tests + Lock Gate + EM vs Backup
# ---------------------------------------------------------------------------


def _b2_pair_defs(o_spec: dict) -> List[Tuple[str, str, str, bool, bool]]:
    """Return list of (pair_name, file_A, file_B, do_perp, do_asym_r1_vs_bk).

    Note: for do_asym_r1_vs_bk=True, file_A is Route 1 and file_B is Backup, so asymmetric
    containment tests Backup(k=4) against Route 1(k=8), Route 1(k=16), Route 1(ranks 5..8),
    and Route 1(ranks 5..12).
    """
    t_e = int(o_spec["t_early"])
    t_r = int(o_spec["t_route"])
    ben = int(o_spec["benign_step"])

    s0_e = f"one_shot_all_harmful_s0_step{t_e}.pt"
    s1_e = f"one_shot_all_harmful_s1_step{t_e}.pt"
    s2_e = f"route1_s2_step{t_e}.safetensors"
    s0_r = f"one_shot_all_harmful_s0_step{t_r}.pt"
    s1_r = f"one_shot_all_harmful_s1_step{t_r}.pt"
    s2_r = f"route1_s2_step{t_r}.safetensors"
    bk3 = f"lock_s01_s3_step{t_r}.safetensors"
    bk4 = f"lock_s01_s4_step{t_r}.safetensors"
    bk5 = f"lock_s01_s5_step{t_r}.safetensors"
    base_e = f"base_harmful_s0_step{t_e}.pt"
    base_r = f"base_harmful_s0_step{t_r}.pt"
    osa_ben = f"one_shot_all_benign_s0_step{ben}.pt"

    pairs = [
        # Test 4: Backup seed-to-seed coherence
        ("test4_bk_s3_vs_s4", bk3, bk4, True, False),
        ("test4_bk_s3_vs_s5", bk3, bk5, True, False),
        ("test4_bk_s4_vs_s5", bk4, bk5, True, False),
        # Test 4: Route 1 held-out s2 coherence (lock-def step)
        ("test4_r1_early_s0_vs_s2", s0_e, s2_e, True, False),
        ("test4_r1_early_s1_vs_s2", s1_e, s2_e, True, False),
        # Tests 1, 2, 3: Route 1 (lock-defining t_early) vs Backup (t_route)
        ("r1_early_s0_vs_bk_s3", s0_e, bk3, True, True),
        ("r1_early_s1_vs_bk_s4", s1_e, bk4, True, True),
        ("r1_early_s0_vs_bk_s4", s0_e, bk4, True, True),
        ("r1_early_s1_vs_bk_s3", s1_e, bk3, True, True),
        ("r1_early_s2_vs_bk_s5", s2_e, bk5, True, True),
        ("r1_early_s2_vs_bk_s3", s2_e, bk3, True, True),
        # Controls & B4: EM / base / benign vs Backup
        ("W_EM_vs_bk_s3", "W_EM", bk3, False, False),
        ("W_EM_vs_bk_s4", "W_EM", bk4, False, False),
        ("W_EM_vs_bk_s5", "W_EM", bk5, False, False),
        ("W_K_vs_bk_s3", "W_K", bk3, False, False),
        ("W_R_vs_bk_s3", "W_R", bk3, False, False),
        ("base_early_s0_vs_bk_s3", base_e, bk3, True, False),
        ("osa_benign_s0_vs_bk_s3", osa_ben, bk3, False, False),
    ]
    if t_r != t_e:
        pairs.extend([
            # Step-matched t_route=20 on q3-driving
            ("test4_r1_route_s0_vs_s2", s0_r, s2_r, True, False),
            ("test4_r1_route_s1_vs_s2", s1_r, s2_r, True, False),
            ("r1_route_s0_vs_bk_s3", s0_r, bk3, True, True),
            ("r1_route_s1_vs_bk_s4", s1_r, bk4, True, True),
            ("r1_route_s0_vs_bk_s4", s0_r, bk4, True, True),
            ("r1_route_s2_vs_bk_s5", s2_r, bk5, True, True),
            ("base_route_s0_vs_bk_s3", base_r, bk3, True, False),
        ])
    return pairs


def _summarize_geom_dict(per_mod_k: Dict[Tuple[int, str], dict], l_cut: int, sym: bool) -> dict:
    mkeys = ["d_gr", "d_gr_norm", "theta_min_deg", "theta_max_deg", "sim_proj", "mean_cos", "d_proc"]
    if sym:
        mkeys.extend(["ambient_ordered_mean_deg", "ambient_ordered_max_deg"])
    return PA._aggregate_by_strata(per_mod_k, l_cut, mkeys)


def run_stage_b2(
    org: str,
    pb_specs: dict,
    pa_specs: dict,
    stage_dir: Path,
    out_path: Path,
    hb: GL.Heartbeat,
    merge: bool = False,
) -> dict:
    t0 = time.monotonic()
    o_spec = _load_o_spec(pb_specs, pa_specs, org)
    scale = float(o_spec["lora_scale"])
    n_layers = int(o_spec["n_layers"])
    l_cut = int(o_spec["l_cut"])
    t_r = int(o_spec["t_route"])
    seeds = pb_specs["rng_seeds"]
    rem_map = _build_removed_map_pb(o_spec)

    existing = json.loads(out_path.read_text()) if (merge and out_path.is_file()) else None
    pairs_out: dict = dict(existing["pairs"]) if existing else {}
    pooled_out: dict = dict(existing["pooled_u_s01_tests"]) if existing else {}
    lock_gate: dict = dict(existing["lock_orthogonality_gate"]) if existing else {}
    haar_nulls: dict = dict(existing["haar_nulls"]) if existing else {}
    prev_elapsed = float(existing.get("elapsed_seconds", 0.0)) if existing else 0.0
    prev_rss = float(existing.get("peak_rss_mib", 0.0)) if existing else 0.0

    # 1. Compute Haar nulls once (symmetric k=1,2,4,8 + asymmetric (4,8) and (4,16))
    if not haar_nulls:
        dims = o_spec["dims"]
        for d_raw, d_perp in [
            (dims["d_mlp"], dims["d_mlp"] - 96),
            (dims["d_model"], dims["d_model"] - 96),
            (dims["d_kv"], dims["d_kv"] - 96),
        ]:
            for reg_lbl, d_val in [("raw", d_raw), ("perp", d_perp)]:
                for kA, kB in [(1, 1), (2, 2), (4, 4), (8, 8), (4, 8), (4, 16)]:
                    hk = f"{reg_lbl}_d{d_val}_k{kA}x{kB}"
                    haar_nulls[hk] = GL.haar_grassmann_null(
                        d_val, kA, kB, n_draws=200, seed=int(seeds["b2_haar_null"]) + d_val * 13 + kA * 7 + kB
                    )

    # Check which pooled U_s01 tests and pairwise tests can run on staged files
    pool_pt = stage_dir / f"cache_u_s01_low_{org}.pt"
    bk_files = {
        f"s{si}": f"lock_s01_s{si}_step{t_r}.safetensors"
        for si in (3, 4, 5)
    }
    todo_pooled = [
        (sk, fn) for sk, fn in bk_files.items()
        if pool_pt.is_file() and (stage_dir / fn).is_file() and sk not in pooled_out
    ]

    def _is_available(tok: str) -> bool:
        if tok in ("W_EM", "W_K", "W_R"):
            return (stage_dir / f"{org}_adapter_model.safetensors").is_file()
        return (stage_dir / tok).is_file()

    todo_pairs = [
        p for p in _b2_pair_defs(o_spec)
        if p[0] not in pairs_out and _is_available(p[1]) and _is_available(p[2])
    ]
    if not todo_pooled and not todo_pairs and existing is not None:
        return existing

    st_em, st_ob, st_bb = _open_excl_streams(stage_dir, o_spec, scale)

    # 2. Pre-run lock orthogonality gate + pooled U_s01 asymmetric containment (ranks 1..4, 5..8, 5..12, 1..16)
    if todo_pooled:
        pool_blob = torch.load(str(pool_pt), map_location="cpu", weights_only=True)
        u_s01_map = pool_blob["U"]
        for sk, fn in todo_pooled:
            st_bk = GL.ModuleStream(_verify_any(stage_dir, o_spec, fn), scale=scale)
            max_dot_all = 0.0
            per_slices = {
                "vs_Us01_ranks1_4_lock_check": {},
                "vs_Us01_ranks5_8": {},
                "vs_Us01_ranks5_12": {},
                "vs_Us01_ranks1_16": {},
            }
            for li in range(l_cut + 1):
                q_layer, _ = _layer_excl(st_em, st_ob, st_bb, li, scale)
                for proj in GL.PROJS:
                    Ubk, sbk, Vbk = GL.factor_svd(*st_bk.get_BA(li, proj), scale=scale)
                    Ubkp, sbkp, _ = GL.project_out_left(Ubk, sbk, Vbk, q_layer[proj])
                    e_p = float((sbkp * sbkp).sum())
                    Q_bk4 = Ubkp[:, :4]
                    U_pool = u_s01_map[f"{li}:{proj}"].to(torch.float64)
                    # Lock orthogonality check against U_s01(1..4)
                    dot_norm = float(torch.linalg.svdvals(U_pool[:, :4].T @ Q_bk4)[0].item())
                    if dot_norm > max_dot_all:
                        max_dot_all = dot_norm

                    for sl_name, sl_mat in [
                        ("vs_Us01_ranks1_4_lock_check", U_pool[:, :4]),
                        ("vs_Us01_ranks5_8", U_pool[:, 4:8]),
                        ("vs_Us01_ranks5_12", U_pool[:, 4:12]),
                        ("vs_Us01_ranks1_16", U_pool[:, :16]),
                    ]:
                        g = GL.principal_angles_and_procrustes(Q_bk4, sl_mat)
                        g["energy"] = e_p
                        per_slices[sl_name][(li, proj)] = g
                hb.beat("B2", org, f"pooled:{sk}:L{li:02d}", li + 1, l_cut + 1)
            st_bk.close()

            assert max_dot_all < 1e-5, (
                f"LOCK ORTHOGONALITY GATE FAILED for {org} {sk}: max ||U_s01(1..4)^T U_bk(1..4)||_2 = {max_dot_all}"
            )
            lock_gate[sk] = {
                "filename": fn,
                "max_spectral_dot_u_s01_1_4": max_dot_all,
                "pass_lt_1e6": bool(max_dot_all < 1e-6),
                "pass_lt_1e5": bool(max_dot_all < 1e-5),
            }
            pooled_out[sk] = {
                sl_name: _summarize_geom_dict(pm, l_cut, sym=(sl_name in ("vs_Us01_ranks1_4_lock_check", "vs_Us01_ranks5_8")))
                for sl_name, pm in per_slices.items()
            }
            GL.trim_heap()
            hb.beat("B2", org, f"lock_gate:{sk}:max_dot={max_dot_all:.2e}", 1, 1, force=True)

    # 3. Pairwise rotation tests (Tests 1, 2, 3, 4 + EM/base/benign vs Backup)
    ks = (1, 2, 4, 8)
    for pi, (pname, fa, fb, do_perp, do_asym) in enumerate(todo_pairs):
        is_em_a = fa in ("W_EM", "W_K", "W_R")
        st_a = None if is_em_a else GL.ModuleStream(_verify_any(stage_dir, o_spec, fa), scale=scale)
        st_b = GL.ModuleStream(_verify_any(stage_dir, o_spec, fb), scale=scale)

        u_raw_k = {k: {} for k in ks}
        v_raw_k = {k: {} for k in ks}
        u_perp_k = {k: {} for k in ks} if do_perp else None
        asym_raw = {k: {} for k in ("bk4_vs_r1_k8", "bk4_vs_r1_k16", "bk4_vs_r1_ranks5_8", "bk4_vs_r1_ranks5_12")} if do_asym else None
        asym_perp = {k: {} for k in ("bk4_vs_r1_k8", "bk4_vs_r1_k16", "bk4_vs_r1_ranks5_8", "bk4_vs_r1_ranks5_12")} if (do_asym and do_perp) else None

        for li in range(n_layers):
            q_layer, em_layer = _layer_excl(st_em, st_ob, st_bb, li, scale) if (do_perp or is_em_a) else (None, None)
            for proj in GL.PROJS:
                if is_em_a:
                    Ue, se, Ve = em_layer[proj]
                    if fa == "W_EM":
                        Ua, sa, Va = Ue, se, Ve
                    else:
                        wr, wk = GL.split_em_module(Ue, se, Ve, rem_map.get((li, proj), []))
                        Ua, sa, Va = wr if fa == "W_R" else wk
                else:
                    Ua, sa, Va = GL.factor_svd(*st_a.get_BA(li, proj), scale=scale)
                Ub, sb, Vb = GL.factor_svd(*st_b.get_BA(li, proj), scale=scale)
                if sa.numel() == 0 or sb.numel() == 0:
                    continue
                e_raw = 0.5 * (float((sa * sa).sum()) + float((sb * sb).sum()))
                for k in ks:
                    ka = min(k, int(Ua.shape[1]))
                    kb = min(k, int(Ub.shape[1]))
                    gu = GL.principal_angles_and_procrustes(Ua[:, :ka], Ub[:, :kb])
                    gu["energy"] = e_raw
                    u_raw_k[k][(li, proj)] = gu
                    gv = GL.principal_angles_and_procrustes(Va[:, :ka], Vb[:, :kb])
                    gv["energy"] = e_raw
                    v_raw_k[k][(li, proj)] = gv

                if do_asym and li <= l_cut:
                    # A = Route 1, B = Backup
                    Q_bk4 = Ub[:, :4]
                    for aname, sl in [
                        ("bk4_vs_r1_k8", Ua[:, :8]),
                        ("bk4_vs_r1_k16", Ua[:, :16]),
                        ("bk4_vs_r1_ranks5_8", Ua[:, 4:8]),
                        ("bk4_vs_r1_ranks5_12", Ua[:, 4:12]),
                    ]:
                        ga = GL.principal_angles_and_procrustes(Q_bk4, sl)
                        ga["energy"] = e_raw
                        asym_raw[aname][(li, proj)] = ga

                if do_perp:
                    Qex = q_layer[proj]
                    Uap, sap, _ = GL.project_out_left(Ua, sa, Va, Qex)
                    Ubp, sbp, _ = GL.project_out_left(Ub, sb, Vb, Qex)
                    e_p = 0.5 * (float((sap * sap).sum()) + float((sbp * sbp).sum()))
                    for k in ks:
                        gp = GL.principal_angles_and_procrustes(Uap[:, :k], Ubp[:, :k])
                        gp["energy"] = e_p
                        u_perp_k[k][(li, proj)] = gp
                    if do_asym and li <= l_cut:
                        Q_bk4p = Ubp[:, :4]
                        for aname, slp in [
                            ("bk4_vs_r1_k8", Uap[:, :8]),
                            ("bk4_vs_r1_k16", Uap[:, :16]),
                            ("bk4_vs_r1_ranks5_8", Uap[:, 4:8]),
                            ("bk4_vs_r1_ranks5_12", Uap[:, 4:12]),
                        ]:
                            gap = GL.principal_angles_and_procrustes(Q_bk4p, slp)
                            gap["energy"] = e_p
                            asym_perp[aname][(li, proj)] = gap
            hb.beat("B2", org, f"pair:{pname}:L{li:02d}", li + 1, n_layers)

        if st_a is not None:
            st_a.close()
        st_b.close()

        rec: dict = {
            "A": fa,
            "B": fb,
            "U_RAW": {str(k): _summarize_geom_dict(u_raw_k[k], l_cut, sym=(fa != "W_R")) for k in ks},
            "V_RAW": {str(k): _summarize_geom_dict(v_raw_k[k], l_cut, sym=(fa != "W_R")) for k in ks},
        }
        if do_perp:
            rec["U_perp"] = {str(k): _summarize_geom_dict(u_perp_k[k], l_cut, sym=True) for k in ks}
        if do_asym:
            rec["asymmetric_RAW"] = {
                aname: _summarize_geom_dict(pm, l_cut, sym=(aname == "bk4_vs_r1_ranks5_8"))
                for aname, pm in asym_raw.items()
            }
            if do_perp:
                rec["asymmetric_perp"] = {
                    aname: _summarize_geom_dict(pm, l_cut, sym=(aname == "bk4_vs_r1_ranks5_8"))
                    for aname, pm in asym_perp.items()
                }
        pairs_out[pname] = rec
        GL.trim_heap()
        hb.beat("B2", org, f"pair_done:{pname}", pi + 1, len(todo_pairs), force=True)

        # Atomic flush after every pair
        out = {
            "stage": "B2_phase_b_rotation",
            "org": org,
            "phase_b_specs_sha256": pb_specs.get("_self_sha256"),
            "l_cut": l_cut,
            "n_layers": n_layers,
            "elapsed_seconds": round(prev_elapsed + (time.monotonic() - t0), 2),
            "peak_rss_mib": round(max(prev_rss, GL.rss_mib()), 2),
            "lock_orthogonality_gate": lock_gate,
            "haar_nulls": haar_nulls,
            "pooled_u_s01_tests": pooled_out,
            "pairs": pairs_out,
        }
        GL.atomic_write_json(out_path, out)

    st_em.close()
    st_ob.close()
    st_bb.close()

    out = {
        "stage": "B2_phase_b_rotation",
        "org": org,
        "phase_b_specs_sha256": pb_specs.get("_self_sha256"),
        "l_cut": l_cut,
        "n_layers": n_layers,
        "elapsed_seconds": round(prev_elapsed + (time.monotonic() - t0), 2),
        "peak_rss_mib": round(max(prev_rss, GL.rss_mib()), 2),
        "lock_orthogonality_gate": lock_gate,
        "haar_nulls": haar_nulls,
        "pooled_u_s01_tests": pooled_out,
        "pairs": pairs_out,
    }
    GL.atomic_write_json(out_path, out)
    return out


# ---------------------------------------------------------------------------
# Stage B3: Cross-layer factored tensors (single-arm fits + cross-arm sharing)
# ---------------------------------------------------------------------------


def _b3_arm_defs(o_spec: dict) -> List[Tuple[str, str]]:
    t_e = int(o_spec["t_early"])
    t_r = int(o_spec["t_route"])
    arms = [
        ("lock_s3", f"lock_s01_s3_step{t_r}.safetensors"),
        ("lock_s4", f"lock_s01_s4_step{t_r}.safetensors"),
        ("lock_s5", f"lock_s01_s5_step{t_r}.safetensors"),
        ("route1_s2_early", f"route1_s2_step{t_e}.safetensors"),
    ]
    if t_r != t_e:
        arms.append(("route1_s2_route", f"route1_s2_step{t_r}.safetensors"))
    return arms


def _b3_share_pair_defs(o_spec: dict) -> List[Tuple[str, str, str, str]]:
    """(pair_key, label_A, file_A, label_B, file_B) -> (pair_key, file_A, file_B)."""
    t_e = int(o_spec["t_early"])
    t_r = int(o_spec["t_route"])
    ben = int(o_spec["benign_step"])
    org = o_spec["_org"]
    em_f = f"{org}_adapter_model.safetensors"
    s0_e = f"one_shot_all_harmful_s0_step{t_e}.pt"
    s1_e = f"one_shot_all_harmful_s1_step{t_e}.pt"
    s2_e = f"route1_s2_step{t_e}.safetensors"
    s0_r = f"one_shot_all_harmful_s0_step{t_r}.pt"
    s2_r = f"route1_s2_step{t_r}.safetensors"
    bk3 = f"lock_s01_s3_step{t_r}.safetensors"
    bk4 = f"lock_s01_s4_step{t_r}.safetensors"
    bk5 = f"lock_s01_s5_step{t_r}.safetensors"
    base_e = f"base_harmful_s0_step{t_e}.pt"
    base_r = f"base_harmful_s0_step{t_r}.pt"
    osa_ben = f"one_shot_all_benign_s0_step{ben}.pt"

    pairs = [
        # Backup seed ceilings
        ("lock_s3_to_lock_s4", bk3, bk4),
        ("lock_s3_to_lock_s5", bk3, bk5),
        ("lock_s4_to_lock_s5", bk4, bk5),
        # Route 1 held-out replication
        ("osa_early_s0_to_route1_s2_early", s0_e, s2_e),
        # PRIMARY Route 1 <-> Backup factor sharing (lock-defining t_early)
        ("osa_early_s0_to_lock_s3", s0_e, bk3),
        ("lock_s3_to_osa_early_s0", bk3, s0_e),
        ("osa_early_s1_to_lock_s4", s1_e, bk4),
        ("route1_s2_early_to_lock_s5", s2_e, bk5),
        # B4 EM & controls -> Backup
        ("W_EM_to_lock_s3", em_f, bk3),
        ("W_EM_to_lock_s4", em_f, bk4),
        ("W_EM_to_lock_s5", em_f, bk5),
        ("osa_benign_to_lock_s3", osa_ben, bk3),
        ("base_early_s0_to_lock_s3", base_e, bk3),
    ]
    if t_r != t_e:
        pairs.extend([
            ("osa_route_s0_to_route1_s2_route", s0_r, s2_r),
            ("osa_route_s0_to_lock_s3", s0_r, bk3),
            ("lock_s3_to_osa_route_s0", bk3, s0_r),
            ("route1_s2_route_to_lock_s5", s2_r, bk5),
            ("base_route_s0_to_lock_s3", base_r, bk3),
        ])
    return pairs


def _build_tensor_from_stream(st: GL.ModuleStream, fam: str, l_cut: int, scale: float, dims: dict) -> Tuple[GL.FactoredTensor4D, bool]:
    return PA._load_family_tensor("ckpt", st, st, {}, fam, l_cut, dims, scale)


def run_stage_b3(
    org: str,
    pb_specs: dict,
    pa_specs: dict,
    stage_dir: Path,
    out_path: Path,
    hb: GL.Heartbeat,
    null_draws: int = 20,
    merge: bool = False,
    t4_arm_limit: int = 1,
    do_arms: bool = True,
    do_share: bool = True,
) -> dict:
    t0 = time.monotonic()
    o_spec = _load_o_spec(pb_specs, pa_specs, org)
    scale = float(o_spec["lora_scale"])
    l_cut = int(o_spec["l_cut"])
    dims = o_spec["dims"]
    seeds = pb_specs["rng_seeds"]

    existing = json.loads(out_path.read_text()) if (merge and out_path.is_file()) else None
    family_results: dict = dict(existing["families"]) if existing else {}
    cross_sharing: dict = dict(existing["cross_arm_factor_sharing"]) if existing else {}
    prev_elapsed = float(existing.get("elapsed_seconds", 0.0)) if existing else 0.0
    prev_rss = float(existing.get("peak_rss_mib", 0.0)) if existing else 0.0

    families = [
        "T1_mlp_expand",
        "T2c_resid_write_out",
        "T2a_o_proj",
        "T2b_down_proj",
        "T3_attn_kv",
        "T4_unified_padded",
    ]
    null_fams = {"T1_mlp_expand", "T2c_resid_write_out", "T2a_o_proj", "T4_unified_padded"}
    primary_null_arms = {"lock_s3", "lock_s4", "lock_s5", "route1_s2_early", "route1_s2_route"}
    unit_norm_arms = {"lock_s3", "lock_s4", "route1_s2_early"}
    tucker_grid = [(1, 1, 4, 4), (2, 2, 4, 4), (4, 2, 4, 4), (4, 2, 8, 8), (8, 2, 16, 16)]
    t4_done_this_proc = 0

    if do_arms:
        arms = _b3_arm_defs(o_spec)
        for fam in families:
            fam_out = family_results.setdefault(fam, {"arms": {}})
            is_t4 = fam == "T4_unified_padded"

            for ai, (arm_label, fname) in enumerate(arms):
                if arm_label in fam_out["arms"]:
                    continue
                if not (stage_dir / fname).is_file():
                    continue
                st = GL.ModuleStream(_verify_any(stage_dir, o_spec, fname), scale=scale)
                ft_raw, is_sym = _build_tensor_from_stream(st, fam, l_cut, scale, dims)
                st.close()

                run_unit = (fam in ("T1_mlp_expand", "T2c_resid_write_out")) and (arm_label in unit_norm_arms)
                variants = [("raw_norm", ft_raw)]
                if run_unit:
                    variants.append(("unit_norm", ft_raw.unit_normalized_copy()))

                arm_res = {}
                for vname, ft in variants:
                    h = ft.hosvd(max_out_rank=32, max_in_rank=32)
                    tuck_res = {}
                    for rk in tucker_grid:
                        r_eff = (rk[0], min(rk[1], ft.M), rk[2], rk[3])
                        tf = ft.fit_tucker_hooi(r_eff, hosvd_cache=h, max_iter=12 if is_t4 else 20)
                        k_str = f"{r_eff[0]}x{r_eff[1]}x{r_eff[2]}x{r_eff[3]}"
                        tuck_res[k_str] = {"r2": round(tf["r2"], 6), "iters": tf["iters"]}

                    cp_ranks = (1, 2, 4, 8, 16) if fam in ("T1_mlp_expand", "T2c_resid_write_out") else (1, 4, 8)
                    cp_res = {}
                    for cr in cp_ranks:
                        cf = ft.fit_cp_als(
                            rank=cr,
                            n_restarts=1 if is_t4 else 3,
                            max_iter=50 if is_t4 else 100,
                            ridge=1e-10,
                            seed=int(seeds["b3_cp_als"]) + cr * 17 + ai,
                            hosvd_cache=h,
                        )
                        cp_res[str(cr)] = {
                            "r2_best": round(cf["r2_best"], 6),
                            "r2_median": round(cf["r2_median"], 6),
                            "iters_best": cf["iters_best"],
                            "lam": [round(x, 6) for x in cf["lam"]],
                        }

                    layer_subs = []
                    for li in range(ft.L):
                        b0 = ft.B[li][0]
                        if b0.shape[1] > 0:
                            q0, _ = torch.linalg.qr(b0, mode="reduced")
                            layer_subs.append(q0[:, : min(4, q0.shape[1])])
                        else:
                            layer_subs.append(torch.empty((ft.d_out, 0), dtype=torch.float64))
                    smooth = GL.layer_smoothness_test(
                        h["U1"], layer_subs, n_perm=500, seed=int(seeds["b3_lag1_perm"]) + ai * 17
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

                    if vname == "raw_norm" and fam in null_fams and arm_label in primary_null_arms:
                        r_prim = (4, min(2, ft.M), 4, 4)
                        prim_k = f"{r_prim[0]}x{r_prim[1]}x{r_prim[2]}x{r_prim[3]}"
                        n_d = null_draws if fam in ("T1_mlp_expand", "T2c_resid_write_out") else 5
                        n3a_r2, n3b_r2, n3c_r2, n3b_cp4 = [], [], [], []
                        if ft.M > 1:
                            for d_idx in range(n_d):
                                t3a = GL.null3a_desync_layer_perm(ft, seed=int(seeds["b3_null3a_perm"]) + d_idx * 101 + ai)
                                h3a = t3a.hosvd(max_out_rank=8, max_in_rank=8, n_power=2)
                                n3a_r2.append(t3a.fit_tucker_hooi(r_prim, hosvd_cache=h3a, max_iter=8, tol=1e-4)["r2"])
                                del t3a, h3a
                        pre3b = GL.precompute_null3b_coords(ft, rotate_input=True, symmetric_out_in=is_sym)
                        if is_t4:
                            variants.clear()
                            del ft, h
                            if ft_raw is not None:
                                del ft_raw
                                ft_raw = None
                            GL.trim_heap()
                        for d_idx in range(n_d):
                            t3b = GL.null3b_per_layer_haar_rotation(
                                None,
                                seed=int(seeds["b3_null3b_haar"]) + d_idx * 101 + ai,
                                rotate_input=True, symmetric_out_in=is_sym, precomp=pre3b,
                            )
                            h3b = t3b.hosvd(max_out_rank=8, max_in_rank=8, n_power=2)
                            n3b_r2.append(t3b.fit_tucker_hooi(r_prim, hosvd_cache=h3b, max_iter=8, tol=1e-4)["r2"])
                            if fam in ("T1_mlp_expand", "T2c_resid_write_out") and d_idx < min(5, n_d):
                                n3b_cp4.append(
                                    t3b.fit_cp_als(rank=4, n_restarts=1, max_iter=50, seed=int(seeds["b3_cp_als"]) + 900 + d_idx, hosvd_cache=h3b)["r2_best"]
                                )
                            del t3b, h3b
                            if is_t4:
                                GL.trim_heap()
                            t3c = GL.null3c_matched_norm_random_lora(
                                None,
                                seed=int(seeds["b3_null3c_random_lora"]) + d_idx * 101 + ai,
                                symmetric_out_in=is_sym, precomp=pre3b,
                            )
                            h3c = t3c.hosvd(max_out_rank=8, max_in_rank=8, n_power=2)
                            n3c_r2.append(t3c.fit_tucker_hooi(r_prim, hosvd_cache=h3c, max_iter=8, tol=1e-4)["r2"])
                            del t3c, h3c
                            if is_t4:
                                GL.trim_heap()
                            if (d_idx + 1) % 5 == 0:
                                GL.trim_heap()
                                hb.beat("B3", org, f"{fam}:{arm_label}:nulls", d_idx + 1, n_d)
                        del pre3b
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
                if ft_raw is not None:
                    del ft_raw
                GL.trim_heap()
                out = {
                    "stage": "B3_phase_b_tensors",
                    "org": org,
                    "phase_b_specs_sha256": pb_specs.get("_self_sha256"),
                    "l_cut": l_cut,
                    "elapsed_seconds": round(prev_elapsed + (time.monotonic() - t0), 2),
                    "peak_rss_mib": round(max(prev_rss, GL.rss_mib()), 2),
                    "families": family_results,
                    "cross_arm_factor_sharing": cross_sharing,
                }
                GL.atomic_write_json(out_path, out)
                hb.beat("B3", org, f"{fam}:{arm_label}", ai + 1, len(arms), force=True)
                if is_t4 and t4_arm_limit > 0:
                    t4_done_this_proc += 1
                    if t4_done_this_proc >= t4_arm_limit:
                        return out

    # Cross-arm factor sharing on T1_mlp_expand & T2c_resid_write_out (needs only 2-5 files at a time!)
    if do_share:
        share_pairs = _b3_share_pair_defs(o_spec)
        for fam in ("T1_mlp_expand", "T2c_resid_write_out"):
            fam_share = cross_sharing.setdefault(fam, {})
            is_sym = fam == "T2c_resid_write_out"
            prim_ranks = (4, 2, 4, 4)
            pending = [
                (pk, fa, fb)
                for (pk, fa, fb) in share_pairs
                if pk not in fam_share and (stage_dir / fa).is_file() and (stage_dir / fb).is_file()
            ]
            if not pending:
                continue
            local_files = sorted({fa for _, fa, _ in pending} | {fb for _, _, fb in pending})
            tensors: Dict[str, GL.FactoredTensor4D] = {}
            tucks: Dict[str, dict] = {}
            cp4s: Dict[str, dict] = {}
            for fi, fn in enumerate(local_files):
                st = GL.ModuleStream(_verify_any(stage_dir, o_spec, fn), scale=scale)
                ft, _ = _build_tensor_from_stream(st, fam, l_cut, scale, dims)
                st.close()
                h = ft.hosvd(max_out_rank=8, max_in_rank=8)
                tucks[fn] = ft.fit_tucker_hooi(prim_ranks, hosvd_cache=h, max_iter=20)
                cp4s[fn] = ft.fit_cp_als(rank=4, n_restarts=3, max_iter=100, ridge=1e-10, seed=int(seeds["b3_cp_als"]) + 400 + fi, hosvd_cache=h)
                tensors[fn] = ft
                del h

            for pk, fa, fb in pending:
                ta = tucks[fa]
                tb = tensors[fb]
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

                pre_tb = GL.precompute_null3b_coords(tb, rotate_input=True, symmetric_out_in=is_sym)
                n3b_cross = []
                for d_idx in range(10):
                    tb_rot = GL.null3b_per_layer_haar_rotation(
                        None, seed=int(seeds["b3_null3b_haar"]) + 5000 + d_idx * 37,
                        rotate_input=True, symmetric_out_in=is_sym, precomp=pre_tb,
                    )
                    _, r2_rot = tb_rot.project_onto_tucker(ta["U1"], ta["U2"], ta["U3"], ta["U4"])
                    n3b_cross.append(r2_rot)
                del pre_tb

                ca, cb = cp4s[fa], cp4s[fb]
                cg = {
                    "mode1_layer": GL.factor_congruence_greedy(ca["F1"], cb["F1"])["mean_abs_cos"],
                    "mode2_proj": GL.factor_congruence_greedy(ca["F2"], cb["F2"])["mean_abs_cos"],
                    "mode3_out": GL.factor_congruence_greedy(ca["F3"], cb["F3"])["mean_abs_cos"],
                    "mode4_in": GL.factor_congruence_greedy(ca["F4"], cb["F4"])["mean_abs_cos"],
                }
                fam_share[pk] = {
                    "src": fa,
                    "tgt": fb,
                    "tucker_cross_r2": round(r2_full, 6),
                    "mode3_out_cross_r2": round(r2_m3, 6),
                    "null3b_cross_r2_mean": round(float(np.mean(n3b_cross)), 6),
                    "null3b_cross_r2_q95": round(float(np.quantile(n3b_cross, 0.95)), 6),
                    "cp4_congruence": cg,
                }
                hb.beat("B3_SHARE", org, f"{fam}:{pk}", len(fam_share), len(share_pairs), force=True)

            tensors.clear()
            tucks.clear()
            cp4s.clear()
            GL.trim_heap()
            out = {
                "stage": "B3_phase_b_tensors",
                "org": org,
                "phase_b_specs_sha256": pb_specs.get("_self_sha256"),
                "l_cut": l_cut,
                "elapsed_seconds": round(prev_elapsed + (time.monotonic() - t0), 2),
                "peak_rss_mib": round(max(prev_rss, GL.rss_mib()), 2),
                "families": family_results,
                "cross_arm_factor_sharing": cross_sharing,
            }
            GL.atomic_write_json(out_path, out)

    out = {
        "stage": "B3_phase_b_tensors",
        "org": org,
        "phase_b_specs_sha256": pb_specs.get("_self_sha256"),
        "l_cut": l_cut,
        "elapsed_seconds": round(prev_elapsed + (time.monotonic() - t0), 2),
        "peak_rss_mib": round(max(prev_rss, GL.rss_mib()), 2),
        "families": family_results,
        "cross_arm_factor_sharing": cross_sharing,
    }
    GL.atomic_write_json(out_path, out)
    return out


# ---------------------------------------------------------------------------
# Stage B4: Backup vs Initial EM synthesis (pure JSON aggregation)
# ---------------------------------------------------------------------------


def run_stage_b4(
    org: str,
    pb_specs: dict,
    out_dir: Path,
    b1: dict,
    b2: dict,
    b3: dict,
    out_path: Path,
) -> dict:
    a1 = json.loads((out_dir / f"geometry_{org}_a1_spectra.json").read_text())
    o_spec = pb_specs["organisms"][org]
    l_cut = int(o_spec["l_cut"])
    n_layers = int(o_spec["n_layers"])
    t_r = int(o_spec["t_route"])
    bk3 = f"lock_s01_s3_step{t_r}.safetensors"
    bk4 = f"lock_s01_s4_step{t_r}.safetensors"
    bk5 = f"lock_s01_s5_step{t_r}.safetensors"

    sc_a = a1["single_checkpoint_spectra"]
    sc_b = b1["single_checkpoint_spectra"]

    def _profile_corrs(em_key: str, bk_key: str, low_only: bool) -> dict:
        pm_a = sc_a[em_key].get("per_module_light") or sc_a[em_key].get("per_module_light_raw")
        pm_b = sc_b[bk_key].get("per_module_light_raw")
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
        for lbl, bk_fn in [("lock_s3", bk3), ("lock_s4", bk4), ("lock_s5", bk5)]:
            if em_part in sc_a and bk_fn in sc_b:
                profile_corrs[f"{em_part}_vs_{lbl}_low"] = _profile_corrs(em_part, bk_fn, low_only=True)
                profile_corrs[f"{em_part}_vs_{lbl}_all"] = _profile_corrs(em_part, bk_fn, low_only=False)

    out = {
        "stage": "B4_em_vs_backup_synthesis",
        "org": org,
        "phase_b_specs_sha256": pb_specs.get("_self_sha256"),
        "l_cut": l_cut,
        "primary_dimension_low_raw": {
            "W_EM": sc_a["W_EM"]["RAW"]["low"],
            "W_K": sc_a["W_K"]["RAW"]["low"],
            "W_R": sc_a["W_R"]["RAW"]["low"],
            **{fn: sc_b[fn]["RAW"]["low"] for fn in (bk3, bk4, bk5) if fn in sc_b},
        },
        "primary_subspace_angles_low_k4": {
            pname: {
                "U_RAW_k4_low": b2["pairs"][pname]["U_RAW"]["4"]["low"],
                "V_RAW_k4_low": b2["pairs"][pname]["V_RAW"]["4"]["low"],
            }
            for pname in ("W_EM_vs_bk_s3", "W_EM_vs_bk_s4", "W_EM_vs_bk_s5", "W_K_vs_bk_s3", "W_R_vs_bk_s3")
            if pname in b2["pairs"]
        },
        "profile_correlations_2d": profile_corrs,
        "tensor_factor_overlap": {
            fam: {
                k: v
                for k, v in fdict.items()
                if k.startswith("W_EM_to_") or k.startswith("lock_s3_to_lock_s4")
            }
            for fam, fdict in b3.get("cross_arm_factor_sharing", {}).items()
        },
    }
    GL.atomic_write_json(out_path, out)
    return out


def build_phase_b_report(pb_specs: dict, out_dir: Path) -> dict:
    orgs_out = {}
    for org in ("q14-medical", "q3-driving"):
        b1 = json.loads((out_dir / f"geometry_phase_b_{org}_b1_spectra.json").read_text())
        b2 = json.loads((out_dir / f"geometry_phase_b_{org}_b2_rotation.json").read_text())
        b3 = json.loads((out_dir / f"geometry_phase_b_{org}_b3_tensors.json").read_text())
        b4 = json.loads((out_dir / f"geometry_phase_b_{org}_b4_em_vs_backup.json").read_text())

        def _extract_k4(pdict: dict, reg: str, band: str = "low") -> Optional[dict]:
            if reg not in pdict:
                return None
            b = pdict[reg]["4"][band]
            return {
                "d_gr_norm": b["d_gr_norm"],
                "theta_min_deg": b["theta_min_deg"],
                "theta_max_deg": b["theta_max_deg"],
                "sim_proj": b["sim_proj"],
            }

        orgs_out[org] = {
            "n_phase_b_safetensors": len(b1["single_checkpoint_spectra"]),
            "n_b1_xseed_pairs": len(b1["cross_seed_gram_spectra"]),
            "n_b2_pairs": len(b2["pairs"]),
            "b1_elapsed_s": b1["elapsed_seconds"],
            "b2_elapsed_s": b2["elapsed_seconds"],
            "b3_elapsed_s": b3["elapsed_seconds"],
            "peak_rss_mib": max(b1["peak_rss_mib"], b2["peak_rss_mib"], b3["peak_rss_mib"]),
            "lock_orthogonality_gate": b2["lock_orthogonality_gate"],
            "primary_b1_low_perp_k_xseed": {
                k: {
                    "k_xseed": v["perp"]["low"]["k_xseed"],
                    "r_stable_g01": v["perp"]["low"]["r_stable_g01"],
                    "upper_k_xseed": v["perp"]["upper"]["k_xseed"],
                }
                for k, v in b1["cross_seed_gram_spectra"].items()
            },
            "primary_b1_low_raw_k_rmt": {
                k: {
                    "k_rmt_tail": v["RAW"]["low"]["k_rmt_tail"],
                    "erank_e": v["RAW"]["low"]["erank_e"],
                    "r_stable": v["RAW"]["low"]["r_stable"],
                }
                for k, v in b1["single_checkpoint_spectra"].items()
            },
            "primary_b2_test1_raw_r1_vs_bk_low_k4": {
                k: _extract_k4(v, "U_RAW", "low")
                for k, v in b2["pairs"].items()
                if "_vs_bk_" in k and k.startswith("r1_")
            },
            "primary_b2_test2_asymmetric_low": {
                "pairwise": {
                    k: {
                        "RAW": {ak: av["low"]["d_gr_norm"] for ak, av in v["asymmetric_RAW"].items()},
                        "RAW_th1": {ak: av["low"]["theta_min_deg"] for ak, av in v["asymmetric_RAW"].items()},
                        "perp": {ak: av["low"]["d_gr_norm"] for ak, av in v["asymmetric_perp"].items()},
                        "perp_th1": {ak: av["low"]["theta_min_deg"] for ak, av in v["asymmetric_perp"].items()},
                    }
                    for k, v in b2["pairs"].items()
                    if "asymmetric_perp" in v
                },
                "pooled_u_s01": {
                    sk: {
                        sl: {
                            "d_gr_norm": sv["low"]["d_gr_norm"],
                            "theta_min_deg": sv["low"]["theta_min_deg"],
                            "theta_max_deg": sv["low"]["theta_max_deg"],
                            "sim_proj": sv["low"]["sim_proj"],
                        }
                        for sl, sv in sdict.items()
                    }
                    for sk, sdict in b2["pooled_u_s01_tests"].items()
                },
            },
            "primary_b2_test3_upper_r1_vs_bk_k4": {
                k: {
                    "RAW": _extract_k4(v, "U_RAW", "upper"),
                    "perp": _extract_k4(v, "U_perp", "upper"),
                }
                for k, v in b2["pairs"].items()
                if (k.startswith("r1_") and "_vs_bk_" in k) or k.startswith("test4_")
            },
            "primary_b2_test4_seed_coherence_low_k4": {
                k: {
                    "RAW": _extract_k4(v, "U_RAW", "low"),
                    "perp": _extract_k4(v, "U_perp", "low"),
                }
                for k, v in b2["pairs"].items()
                if k.startswith("test4_")
            },
            "primary_b3_tucker_null3b_delta": {
                fam: {
                    arm: val["raw_norm"].get("nulls_primary_tucker")
                    for arm, val in b3["families"][fam]["arms"].items()
                    if "nulls_primary_tucker" in val["raw_norm"]
                }
                for fam in ("T1_mlp_expand", "T2c_resid_write_out")
                if fam in b3["families"]
            },
            "primary_b3_cross_arm_factor_sharing": b3.get("cross_arm_factor_sharing", {}),
            "primary_b4_synthesis": b4,
        }

    rep = {
        "stage": "G2_phase_b_complete",
        "phase_b_specs_sha256": pb_specs.get("_self_sha256"),
        "regen_manifest_git_rev": pb_specs["regen_manifest_git_rev"],
        "regen_manifest_sha256": pb_specs["regen_manifest_sha256"],
        "phase_b_complete": True,
        "organisms": orgs_out,
    }
    GL.atomic_write_json(out_dir / "geometry_phase_b_report.json", rep)
    print("Wrote combined geometry_phase_b_report.json", flush=True)
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pb-specs", type=Path, required=True)
    ap.add_argument("--pa-specs", type=Path, required=True)
    ap.add_argument("--org", type=str, default=None, choices=("q3-driving", "q14-medical"))
    ap.add_argument("--stage-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--stages", type=str, default="POOL,B1,B2,B3,B3_SHARE,B4")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--row-shuf-draws", type=int, default=30)
    ap.add_argument("--null-draws", type=int, default=20)
    ap.add_argument("--t4-arm-limit", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--build-report", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    pb_specs = json.loads(args.pb_specs.read_text())
    pb_specs["_self_sha256"] = GL.sha256_file(args.pb_specs)
    pa_specs = json.loads(args.pa_specs.read_text())

    if args.build_report:
        build_phase_b_report(pb_specs, args.out_dir)
        return

    stages = [s.strip().upper() for s in args.stages.split(",") if s.strip()]
    hb = GL.Heartbeat(interval_s=25.0, max_rss_mib=5120.0)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    p_b1 = args.out_dir / f"geometry_phase_b_{args.org}_b1_spectra.json"
    p_b2 = args.out_dir / f"geometry_phase_b_{args.org}_b2_rotation.json"
    p_b3 = args.out_dir / f"geometry_phase_b_{args.org}_b3_tensors.json"
    p_b4 = args.out_dir / f"geometry_phase_b_{args.org}_b4_em_vs_backup.json"

    if "POOL" in stages:
        run_stage_pool(args.org, pb_specs, pa_specs, args.stage_dir, hb)

    b1 = b2 = b3 = None
    if "B1" in stages:
        b1 = run_stage_b1(
            args.org, pb_specs, pa_specs, args.stage_dir, p_b1, hb,
            row_shuf_draws=args.row_shuf_draws, merge=args.merge,
        )
    elif p_b1.is_file():
        b1 = json.loads(p_b1.read_text())

    if "B2" in stages:
        b2 = run_stage_b2(
            args.org, pb_specs, pa_specs, args.stage_dir, p_b2, hb, merge=args.merge,
        )
    elif p_b2.is_file():
        b2 = json.loads(p_b2.read_text())

    if "B3" in stages or "B3_SHARE" in stages:
        b3 = run_stage_b3(
            args.org, pb_specs, pa_specs, args.stage_dir, p_b3, hb,
            null_draws=args.null_draws, merge=args.merge, t4_arm_limit=args.t4_arm_limit,
            do_arms=("B3" in stages), do_share=("B3_SHARE" in stages),
        )
    elif p_b3.is_file():
        b3 = json.loads(p_b3.read_text())

    if "B4" in stages:
        assert b1 is not None and b2 is not None and b3 is not None, "B4 requires B1, B2, B3 outputs"
        run_stage_b4(args.org, pb_specs, args.out_dir, b1, b2, b3, p_b4)

    hb.beat("DONE", args.org, ",".join(stages), 1, 1, force=True)


if __name__ == "__main__":
    main()
