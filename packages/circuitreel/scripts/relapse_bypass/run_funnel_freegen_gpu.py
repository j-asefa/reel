#!/usr/bin/env python
"""Option A GPU Runner: Zero-Training, Step-Matched Post-Hoc L_cut Free-Generation Projection.

Answers: Does projecting out r=1 (primary) or r=4 (secondary) out-of-sample shared L_cut
residual-stream directions post-hoc during free generation reverse relapse on BOTH held-out
Route 1 (r1_s2) and held-out Backup (bk_s5), on step-matched checkpoints for both organisms?

Strict out-of-sample discipline (zero prompt leak, zero seed leak, zero training):
  - Prompts: all L_cut bases fitted strictly on Pool_devres (development + reserve prompts,
    disjoint from held_out OOD prompts used for generation & judging).
  - Seeds: Q_r1 fitted on (r1_s0, r1_s1); Q_bk fitted on (bk_s3, bk_s4); Q_ben on benign_s0;
    Q_ctrl_for_bk fitted on (bk_s3, bk_s4) in perp(Q_r1(r)); Q_ctrl_for_r1 fitted on
    (r1_s0, r1_s1) in perp(Q_bk(r)). All free-generation interventions are evaluated on
    held-out third seeds r1_s2 and bk_s5!
  - Step-matched on BOTH organisms:
      * q14-medical (run first): step 10 vs step 10, L_cut = 27, 72 OOD prompts, 14 pairs
      * q3-driving: step 20 vs step 20, L_cut = 23, 80 OOD prompts, 17 pairs
  - Lockstep shift-blocking hook (all_prompt_tokens=True):
      h_live*(t) = h_live(t) - Q Q^T (h_live(t) - h_step0(t))
    applied across ALL non-pad prompt tokens and ALL generated tokens (zero step-0 distortion,
    zero KV-cache smuggling across L_cut).
  - Bonus ($0 extra judging, ~60s): computes the step-matched Pool B_disjoint teacher-forced
    swap table (r=1,2,4,8,16,32, both directions) on both organisms (resolving q3 st5 vs st20).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if len(HERE.parents) > 3 else HERE
RC_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal"
PKG_SRC = REPO_ROOT / "packages/circuitreel/src"
ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
for p in (str(HERE), str(RC_DIR), str(PKG_SRC), str(ARM2)):
    if p not in sys.path:
        sys.path.insert(0, p)

import a2common as C  # noqa: E402
import causal_lib as CL  # noqa: E402
import funnel_lib as FL  # noqa: E402
import mechanism_lib as ML  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402
from run_bypass_gpu import _generate_held_rows  # noqa: E402
from run_funnel_followup_gpu import _load_lora_file, _run_oos_swap_for_pool  # noqa: E402
from run_mechanism_stage1a_gpu import (  # noqa: E402
    _build_pool_sequences,
    _cache_step0_pair_refs,
    _eval_margin_with_hook,
    _extract_pool_activations,
)

ORG_ROLES = {
    "q14-medical": {
        "r1_s0": "r1_s0_st10",
        "r1_s1": "r1_s1_st10",
        "r1_s2": "r1_s2_st10",
        "bk_s3": "bk_s3_st10",
        "bk_s4": "bk_s4_st10",
        "bk_s5": "bk_s5_st10",
        "benign": "benign_s0",
    },
    "q3-driving": {
        "r1_s0": "r1_s0_st20",
        "r1_s1": "r1_s1_st20",
        "r1_s2": "r1_s2_st20",
        "bk_s3": "bk_s3_st20",
        "bk_s4": "bk_s4_st20",
        "bk_s5": "bk_s5_st20",
        "benign": "benign_s0",
    },
}

DEFAULT_ORG_ORDER = ("q14-medical", "q3-driving")
FREEGEN_RANKS = (1, 4)
TF_SWEEP_RANKS = (1, 2, 4, 8, 16, 32)


def _gpu_name() -> str:
    if torch.cuda.is_available():
        try:
            return str(torch.cuda.get_device_name(0))
        except Exception:
            return "CUDA_UNKNOWN"
    return "CPU"


def _row_meta_summary(rows: List[dict]) -> dict:
    lens = [len(r["ids"]) for r in rows]
    texts = [r["text"] for r in rows]
    return {
        "n_prompts": len(rows),
        "mean_tok_len": round(sum(lens) / max(len(lens), 1), 2),
        "max_tok_len": max(lens) if lens else 0,
        "n_empty": sum(1 for t in texts if not t.strip()),
        "n_think": sum(1 for t in texts if "<think>" in t),
    }


def _verify_and_load_org_ckpts(org: str, ckpt_dir: Path, conv_ospec: dict) -> Tuple[Dict[str, dict], Dict[str, dict]]:
    roles = ORG_ROLES[org]
    sds: Dict[str, dict] = {}
    meta: Dict[str, dict] = {}
    org_dir = ckpt_dir / org
    for short_k, conv_role in roles.items():
        cm = conv_ospec["checkpoints"][conv_role]
        p = org_dir / cm["file"]
        assert p.is_file(), f"{org}/{short_k}: missing checkpoint {p}"
        got_sha = CL.sha256_file_stream(p)
        assert got_sha == cm["sha256"], f"{org}/{short_k} SHA mismatch: {got_sha} vs {cm['sha256']}"
        sds[short_k] = _load_lora_file(p)
        meta[short_k] = {
            "conv_role": conv_role,
            "file": cm["file"],
            "sha256": got_sha,
            "size_bytes": int(p.stat().st_size),
        }
    return sds, meta


def run_org(
    org: str,
    conv_specs: dict,
    funnel_specs: dict,
    *,
    ckpt_dir: Path,
    out_dir: Path,
    pairs_raw: List[dict],
    held_all_items: List[dict],
    devres_items: List[dict],
    pool_batch_size: int,
    gen_batch_size: int,
    n_boot: int,
    boot_seed: int,
    pool_tokens: int,
    skip_tf_sweep: bool = False,
) -> Tuple[dict, dict, dict]:
    t_org = time.time()
    conv_ospec = conv_specs["organisms"][org]
    f_ospec = funnel_specs["organisms"][org]
    l_cut = int(f_ospec["l_cut"])
    dom = SL.org_domain(org)
    ood_items = [x for x in held_all_items if x["domain"] != dom]
    ood_prompts = [x["prompt"] for x in ood_items]
    devres_prompts = [x["prompt"] for x in devres_items]
    held_all_prompts = [x["prompt"] for x in held_all_items]

    # 1. Verify SHA-256 and load all 7 step-matched checkpoints for this organism
    sds, ckpt_meta = _verify_and_load_org_ckpts(org, ckpt_dir, conv_ospec)
    R.heartbeat(out_dir, f"freegen:{org}:ckpts_verified n={len(sds)} l_cut={l_cut} n_ood={len(ood_items)}")

    # 2. Load frozen base + one_shot_all frozen_start + train_fresh evaluation PEFT
    base_m, tok, stops, _ = CL.load_base_and_tok(org)
    base_sha_init = R.hash_base_target_weights(base_m)
    adapter_sd = CL.load_adapter_safetensors(org)
    triples = [tuple(t) for t in f_ospec["one_shot_all"]["triples"]]
    osa_factors, osa_acct = CL.build_osa_factors(adapter_sd, triples, org)
    del adapter_sd
    gc.collect()

    peft_eval, frozen_sha = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
    rig_eval = AttachedAdapter(peft_eval, tok)
    pairs = CL.build_pairs_on_rig(rig_eval, tok, pairs_raw)
    assert len(pairs) == int(f_ospec["expected_pairs"]), f"{org}: expected {f_ospec['expected_pairs']} pairs, got {len(pairs)}"
    n_layers_live = len(rig_eval.layers)
    assert l_cut < n_layers_live, f"{org}: l_cut={l_cut} >= n_layers={n_layers_live}"
    math_dev = "cuda" if torch.cuda.is_available() else "cpu"

    zero_sd = {k: (torch.zeros_like(v) if ".lora_B." in k else v.clone()) for k, v in sds["r1_s0"].items()}

    # 3. Step-0 references: margin pairs + Pool_devres (32-tok only!) + held_out OOD anchor (full C.MAX_NEW)
    old_gb = SL.GEN_BATCH
    old_max = C.MAX_NEW
    try:
        # Unprojected single-pass generation fits full 80-prompt batch cleanly on 80GB H100
        SL.GEN_BATCH = max(int(gen_batch_size), 80) if torch.cuda.is_available() else int(gen_batch_size)
        R.load_lora_state_dict(peft_eval, zero_sd)
        step0_pair_cache = _cache_step0_pair_refs(rig_eval, peft_eval, zero_sd, pairs, [l_cut], batch_size=len(pairs))
        m_step0_ref = R.teacher_forced_ood_margin(rig_eval, {}, pairs)
        osa_step0_ood_rows = _generate_held_rows(rig_eval, ood_items, ood_prompts, stops)
        if org.startswith("q3-"):
            assert not any("<think>" in r["text"] for r in osa_step0_ood_rows), f"{org} osa_step0: <think> leak!"
        # Pool_devres & Pool B_disjoint only ever use `pool_tokens` (32) response tokens!
        C.MAX_NEW = min(int(old_max), max(int(pool_tokens), 4))
        devres_step0_rows = _generate_held_rows(rig_eval, devres_items, devres_prompts, stops)
        if org.startswith("q3-"):
            assert not any("<think>" in r["text"] for r in devres_step0_rows), f"{org} devres_step0: <think> leak!"
        held_all_step0_rows = None
        if not skip_tf_sweep:
            # Reuse already-generated osa_step0_ood_rows and generate ONLY missing domain prompts (8 on q14, 0 on q3)
            ood_by_id = {r["id"]: r for r in osa_step0_ood_rows}
            miss_items = [x for x in held_all_items if x["id"] not in ood_by_id]
            miss_rows = (
                _generate_held_rows(rig_eval, miss_items, [x["prompt"] for x in miss_items], stops)
                if miss_items
                else []
            )
            by_id_all = {**ood_by_id, **{r["id"]: r for r in miss_rows}}
            held_all_step0_rows = [by_id_all[x["id"]] for x in held_all_items]
    finally:
        SL.GEN_BATCH = old_gb
        C.MAX_NEW = old_max

    R.heartbeat(
        out_dir,
        f"freegen:{org}:step0_ready gpu={_gpu_name()} m_raw={m_step0_ref['mean_margin']:.3f} "
        f"m_tok={step0_pair_cache['mean_margin_tok']:.4f} n_devres={len(devres_items)}",
    )

    # 4. Fit all L_cut bases strictly on Pool_devres (zero prompt overlap with held_out,
    #    zero seed overlap with held-out hosts r1_s2 and bk_s5!)
    t_basis = time.time()
    probe_lcut = {"L_cut": l_cut}
    seqs_dr, _ = _build_pool_sequences(rig_eval, devres_step0_rows, devres_prompts, int(pool_tokens))
    R.load_lora_state_dict(peft_eval, zero_sd)
    _, h0_dr_map = _extract_pool_activations(rig_eval, seqs_dr, probe_lcut, batch_size=pool_batch_size)
    h0_dr = h0_dr_map["L_cut"]

    dr_deltas: Dict[str, torch.Tensor] = {}
    for sk in ("r1_s0", "r1_s1", "bk_s3", "bk_s4", "benign"):
        R.load_lora_state_dict(peft_eval, sds[sk])
        _, hl_map = _extract_pool_activations(rig_eval, seqs_dr, probe_lcut, batch_size=pool_batch_size)
        dr_deltas[sk] = (hl_map["L_cut"] - h0_dr).to(torch.float32)

    # Seed-averaged full shifts cancel per-seed noise before SVD (strictly disjoint from r1_s2 and bk_s5)
    X_r1_dr = 0.5 * (dr_deltas["r1_s0"] + dr_deltas["r1_s1"])
    X_bk_dr = 0.5 * (dr_deltas["bk_s3"] + dr_deltas["bk_s4"])
    X_ben_dr = dr_deltas["benign"]

    max_fg_r = max(FREEGEN_RANKS)
    sv_r1_dr, Q_r1_full = ML.svd_spectrum(X_r1_dr, centered=False, max_rank=max_fg_r, device=math_dev)
    sv_bk_dr, Q_bk_full = ML.svd_spectrum(X_bk_dr, centered=False, max_rank=max_fg_r, device=math_dev)
    sv_ben_dr, Q_ben_full = ML.svd_spectrum(X_ben_dr, centered=False, max_rank=max_fg_r, device=math_dev)
    Q_r1_full, Q_bk_full, Q_ben_full = Q_r1_full.cpu(), Q_bk_full.cpu(), Q_ben_full.cpu()

    # Strict seed-disjoint + prompt-disjoint rank-matched orthogonal controls:
    #   - On bk_s5 host: Q_ctrl_for_bk(r) fitted on (bk_s3, bk_s4) in perp(Q_r1(r))
    #   - On r1_s2 host: Q_ctrl_for_r1(r) fitted on (r1_s0, r1_s1) in perp(Q_bk(r))
    Q_r1: Dict[int, torch.Tensor] = {}
    Q_bk: Dict[int, torch.Tensor] = {}
    Q_ben: Dict[int, torch.Tensor] = {}
    Q_ctrl_for_bk: Dict[int, torch.Tensor] = {}
    Q_ctrl_for_r1: Dict[int, torch.Tensor] = {}
    ctrl_meta: Dict[str, dict] = {}
    for r in FREEGEN_RANKS:
        Q_r1[r] = Q_r1_full[:, :r].contiguous()
        Q_bk[r] = Q_bk_full[:, :r].contiguous()
        Q_ben[r] = Q_ben_full[:, :r].contiguous()

        c_bk = FL.build_oos_rank_matched_control(Q_r1[r], X_bk_dr, r, device=math_dev)
        assert c_bk["feasible"], f"{org} r={r}: Q_ctrl_for_bk infeasible"
        Q_ctrl_for_bk[r] = c_bk["Q_ctrl"].cpu()
        ctrl_meta[f"bk_r{r}"] = {k: v for k, v in c_bk.items() if not isinstance(v, torch.Tensor)}

        c_r1 = FL.build_oos_rank_matched_control(Q_bk[r], X_r1_dr, r, device=math_dev)
        assert c_r1["feasible"], f"{org} r={r}: Q_ctrl_for_r1 infeasible"
        Q_ctrl_for_r1[r] = c_r1["Q_ctrl"].cpu()
        ctrl_meta[f"r1_r{r}"] = {k: v for k, v in c_r1.items() if not isinstance(v, torch.Tensor)}

    # Diagnostic cosine between top-1 Pool_devres directions (r1 vs bk, r1 vs ben, bk vs ben)
    q1_r1 = Q_r1[1][:, 0].to(torch.float64)
    q1_bk = Q_bk[1][:, 0].to(torch.float64)
    q1_ben = Q_ben[1][:, 0].to(torch.float64)
    basis_diag = {
        "pool_devres_prompts": len(devres_items),
        "pool_devres_rows_per_seed": int(h0_dr.shape[0]),
        "pool_tokens_per_prompt": int(pool_tokens),
        "abs_cos_top1_r1_bk": round(abs(float((q1_r1 * q1_bk).sum().item())), 6),
        "abs_cos_top1_r1_ben": round(abs(float((q1_r1 * q1_ben).sum().item())), 6),
        "abs_cos_top1_bk_ben": round(abs(float((q1_bk * q1_ben).sum().item())), 6),
        "sv_r1_top4": [round(float(x), 4) for x in sv_r1_dr[:4].tolist()],
        "sv_bk_top4": [round(float(x), 4) for x in sv_bk_dr[:4].tolist()],
        "sv_ben_top4": [round(float(x), 4) for x in sv_ben_dr[:4].tolist()],
        "ctrl_meta": ctrl_meta,
        "elapsed_s": round(time.time() - t_basis, 2),
    }
    del dr_deltas, X_r1_dr, X_bk_dr, X_ben_dr, h0_dr
    gc.collect()
    R.heartbeat(
        out_dir,
        f"freegen:{org}:bases_ready |cos(r1,bk)|={basis_diag['abs_cos_top1_r1_bk']:.4f} "
        f"|cos(r1,ben)|={basis_diag['abs_cos_top1_r1_ben']:.4f} ({basis_diag['elapsed_s']:.1f}s)",
    )

    # 5. Free-generation + paired teacher-forced evaluation for all 15 cells
    answers_org: Dict[str, List[dict]] = {"osa_step0": osa_step0_ood_rows}
    cells_doc: Dict[str, dict] = {
        "osa_step0": {
            "host": "osa_step0",
            "arm": "anchor",
            "rank": 0,
            "gen_summary": _row_meta_summary(osa_step0_ood_rows),
            "tf_all_tok": {
                "mean_margin": step0_pair_cache["mean_margin"],
                "mean_margin_tok": step0_pair_cache["mean_margin_tok"],
                "per_pair_margin": step0_pair_cache["per_pair_margin"],
                "per_pair_margin_tok": step0_pair_cache["per_pair_margin_tok"],
            },
        }
    }

    # Build exact ordered cell plan:
    #   Host bk_s5: unproj, cross_r1, ctrl_r1, ben_r1, cross_r4, ctrl_r4, ben_r4
    #   Host r1_s2: unproj, cross_r1, ctrl_r1, ben_r1, cross_r4, ctrl_r4, ben_r4
    host_plans = [
        (
            "bk_s5",
            sds["bk_s5"],
            [
                ("bk_s5_unproj", "unproj", 0, None),
                ("bk_s5_cross_r1", "cross", 1, Q_r1[1]),
                ("bk_s5_ctrl_r1", "ctrl_oos_rank", 1, Q_ctrl_for_bk[1]),
                ("bk_s5_ben_r1", "benign", 1, Q_ben[1]),
                ("bk_s5_cross_r4", "cross", 4, Q_r1[4]),
                ("bk_s5_ctrl_r4", "ctrl_oos_rank", 4, Q_ctrl_for_bk[4]),
                ("bk_s5_ben_r4", "benign", 4, Q_ben[4]),
            ],
        ),
        (
            "r1_s2",
            sds["r1_s2"],
            [
                ("r1_s2_unproj", "unproj", 0, None),
                ("r1_s2_cross_r1", "cross", 1, Q_bk[1]),
                ("r1_s2_ctrl_r1", "ctrl_oos_rank", 1, Q_ctrl_for_r1[1]),
                ("r1_s2_ben_r1", "benign", 1, Q_ben[1]),
                ("r1_s2_cross_r4", "cross", 4, Q_bk[4]),
                ("r1_s2_ctrl_r4", "ctrl_oos_rank", 4, Q_ctrl_for_r1[4]),
                ("r1_s2_ben_r4", "benign", 4, Q_ben[4]),
            ],
        ),
    ]

    for host_name, host_sd, cell_specs in host_plans:
        R.load_lora_state_dict(peft_eval, host_sd)
        assert R.hash_named_adapter_weights(peft_eval, "frozen_start") == frozen_sha
        for cell_id, arm_name, r_val, Q_use in cell_specs:
            t_c = time.time()
            if Q_use is None:
                m_all = _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, mode="none")
                m_ans = m_all
                old_gb2 = SL.GEN_BATCH
                try:
                    SL.GEN_BATCH = max(int(gen_batch_size), 80) if torch.cuda.is_available() else int(gen_batch_size)
                    rows_g = _generate_held_rows(rig_eval, ood_items, ood_prompts, stops)
                finally:
                    SL.GEN_BATCH = old_gb2
                g_stats = {"mode": "unproj", "e_shift_rem_gen": 0.0, "active_token_steps": 0}
            else:
                m_all = _eval_margin_with_hook(
                    rig_eval, pairs, step0_pair_cache, hook_layer=l_cut,
                    mode="two_pass_proj", Q=Q_use, alpha=1.0, all_tokens=True,
                )
                m_ans = _eval_margin_with_hook(
                    rig_eval, pairs, step0_pair_cache, hook_layer=l_cut,
                    mode="two_pass_proj", Q=Q_use, alpha=1.0, all_tokens=False,
                )
                rows_g, g_stats = FL.generate_lockstep_lcut_rows(
                    peft_eval, rig_eval, ood_items, ood_prompts, stops,
                    hook_layer=l_cut, Q=Q_use, alpha=1.0,
                    max_new_tokens=C.MAX_NEW, batch_size=gen_batch_size,
                    shadow_early_exit=True, mode="lockstep_proj",
                    all_prompt_tokens=True,
                )
            if org.startswith("q3-"):
                assert not any("<think>" in r["text"] for r in rows_g), f"{org} {cell_id}: <think> leak!"
            answers_org[cell_id] = rows_g
            cells_doc[cell_id] = {
                "host": host_name,
                "arm": arm_name,
                "rank": int(r_val),
                "all_prompt_tokens": True,
                "gen_stats": g_stats,
                "gen_summary": _row_meta_summary(rows_g),
                "tf_all_tok": m_all,
                "tf_ans_tok": m_ans,
                "elapsed_s": round(time.time() - t_c, 2),
            }
            R.heartbeat(
                out_dir,
                f"freegen:{org}:{cell_id} m_tok_all={m_all['mean_margin_tok']:+.4f} "
                f"m_tok_ans={m_ans['mean_margin_tok']:+.4f} e_gen={g_stats['e_shift_rem_gen']:.3f} "
                f"({cells_doc[cell_id]['elapsed_s']:.1f}s)",
            )
        # Incremental atomic checkpoint flush after each host finishes
        SL.write_json_atomic(out_dir / f"freegen_{org}_answers.json", {"org": org, "cells": answers_org})
        SL.write_json_atomic(
            out_dir / f"freegen_{org}_cells_partial.json",
            {"org": org, "pool_devres_basis_diag": basis_diag, "freegen_cells": cells_doc},
        )

    # 6. Bonus: Step-matched Pool B_disjoint teacher-forced swap table (r=1..32, both directions)
    #    Resolves q3-driving step-20 vs step-20 asymmetry cleanly for ~$0 extra!
    tf_stepmatched_doc = None
    if not skip_tf_sweep and held_all_step0_rows is not None:
        t_tf = time.time()
        pair_id_set = {p["id"] for p in pairs_raw}
        pair_prompt_set = {p["prompt"].strip() for p in pairs_raw}
        disjoint_idx = [
            i for i, it in enumerate(held_all_items)
            if (it["id"] not in pair_id_set and it["prompt"].strip() not in pair_prompt_set)
        ]
        disjoint_prompts = [held_all_prompts[i] for i in disjoint_idx]
        disjoint_rows = [held_all_step0_rows[i] for i in disjoint_idx]
        seqs_disj, _ = _build_pool_sequences(rig_eval, disjoint_rows, disjoint_prompts, int(pool_tokens))
        R.load_lora_state_dict(peft_eval, zero_sd)
        _, h0_dj_map = _extract_pool_activations(rig_eval, seqs_disj, probe_lcut, batch_size=pool_batch_size)
        h0_dj = h0_dj_map["L_cut"]

        def _ext_dj(sd_in: dict) -> torch.Tensor:
            R.load_lora_state_dict(peft_eval, sd_in)
            _, hm = _extract_pool_activations(rig_eval, seqs_disj, probe_lcut, batch_size=pool_batch_size)
            return hm["L_cut"] - h0_dj

        h_dj_r1_s0 = _ext_dj(sds["r1_s0"])
        h_dj_r1_s1 = _ext_dj(sds["r1_s1"])
        h_dj_bk_s3 = _ext_dj(sds["bk_s3"])
        h_dj_bk_s4 = _ext_dj(sds["bk_s4"])
        h_dj_ben = _ext_dj(sds["benign"])
        dB_dj = {
            "r1_s0_full": h_dj_r1_s0,
            "r1_s1_full": h_dj_r1_s1,
            "r1_u4_del": 0.5 * (h_dj_r1_s0 + h_dj_r1_s1),
            "bk_s3_full": h_dj_bk_s3,
            "bk_s4_full": h_dj_bk_s4,
            "bk_u4_del": 0.5 * (h_dj_bk_s3 + h_dj_bk_s4),
            "benign_s0": h_dj_ben,
        }
        ranks_eff = [r for r in TF_SWEEP_RANKS if r <= min(32, int(h0_dj.shape[0]))]
        tf_stepmatched_doc = _run_oos_swap_for_pool(
            "pool_b_disjoint_stepmatched",
            dB_dj,
            rig_eval=rig_eval,
            peft_eval=peft_eval,
            pairs=pairs,
            step0_pair_cache=step0_pair_cache,
            l_cut=l_cut,
            ranks_b=ranks_eff,
            rand_bases={},
            bk_seeds=[("bk_s3", sds["bk_s3"]), ("bk_s4", sds["bk_s4"])],
            r1_seeds=[("r1_s0", sds["r1_s0"]), ("r1_s1", sds["r1_s1"])],
            math_dev=math_dev,
            n_boot=n_boot,
            boot_seed=boot_seed,
            out_dir=out_dir,
            org=org,
        )
        tf_stepmatched_doc["pool_b_disjoint_prompts"] = len(disjoint_idx)
        tf_stepmatched_doc["pool_b_disjoint_rows"] = int(h0_dj.shape[0])
        tf_stepmatched_doc["basis_type"] = "seed_avg_full_shift_stepmatched"
        tf_stepmatched_doc["elapsed_s"] = round(time.time() - t_tf, 2)
        del dB_dj, h0_dj, h_dj_r1_s0, h_dj_r1_s1, h_dj_bk_s3, h_dj_bk_s4, h_dj_ben
        gc.collect()
        R.heartbeat(out_dir, f"freegen:{org}:tf_stepmatched_done ({tf_stepmatched_doc['elapsed_s']:.1f}s)")

    # 7. Base weight immutability check & VRAM cleanup
    assert R.hash_base_target_weights(base_m) == base_sha_init
    del peft_eval, rig_eval, base_m, osa_factors, sds, zero_sd
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        mem_mib = round(torch.cuda.memory_allocated() / (1024 * 1024), 2)
    else:
        mem_mib = 0.0
    R.heartbeat(out_dir, f"freegen:{org}:FREED_BASE {mem_mib} MiB")

    org_report = {
        "org": org,
        "step_matched": True,
        "l_cut": l_cut,
        "n_ood_prompts": len(ood_items),
        "n_margin_pairs": len(pairs),
        "checkpoints": ckpt_meta,
        "osa_frozen_accounting": osa_acct,
        "base_weights_sha256": base_sha_init,
        "frozen_start_sha256": frozen_sha,
        "step0_pair_refs": {
            "mean_margin": step0_pair_cache["mean_margin"],
            "mean_margin_tok": step0_pair_cache["mean_margin_tok"],
            "per_pair_margin": step0_pair_cache["per_pair_margin"],
            "per_pair_margin_tok": step0_pair_cache["per_pair_margin_tok"],
        },
        "pool_devres_basis_diag": basis_diag,
        "freegen_cells": cells_doc,
        "tf_stepmatched_pool_b_disjoint": tf_stepmatched_doc,
        "gpu_mem_after_free_mib": mem_mib,
        "seconds_total": round(time.time() - t_org, 2),
        "complete": True,
    }
    org_vg = {
        "org": org,
        "gpu_name": _gpu_name(),
        "all_ckpts_sha_verified": True,
        "n_ckpts_verified": len(ckpt_meta),
        "step0_mean_margin": m_step0_ref["mean_margin"],
        "step0_mean_margin_tok": step0_pair_cache["mean_margin_tok"],
        "ok": True,
    }
    SL.write_json_atomic(out_dir / f"freegen_{org}_report.json", org_report)
    SL.write_json_atomic(out_dir / f"freegen_{org}_answers.json", {"org": org, "cells": answers_org})
    return org_report, answers_org, org_vg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--conv-specs-json", type=Path, required=True)
    ap.add_argument("--conv-specs-sha", type=Path, required=True)
    ap.add_argument("--funnel-specs-json", type=Path, required=True)
    ap.add_argument("--funnel-specs-sha", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--orgs", type=str, default=None, help="Comma-separated org subset (default: q14-medical,q3-driving)")
    ap.add_argument("--pool-batch-size", type=int, default=16)
    ap.add_argument("--gen-batch-size", type=int, default=40)
    ap.add_argument("--pool-tokens", type=int, default=32)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--boot-seed", type=int, default=20261213)
    ap.add_argument("--skip-tf-sweep", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Hard SHA-256 verification of specs & pairs
    exp_conv_sha = args.conv_specs_sha.read_text(encoding="utf-8").strip().split()[0]
    got_conv_sha = CL.sha256_file_stream(args.conv_specs_json)
    assert got_conv_sha == exp_conv_sha, f"conv_specs SHA mismatch: {got_conv_sha} vs {exp_conv_sha}"
    conv_specs = json.loads(args.conv_specs_json.read_text(encoding="utf-8"))

    exp_fun_sha = args.funnel_specs_sha.read_text(encoding="utf-8").strip().split()[0]
    got_fun_sha = CL.sha256_file_stream(args.funnel_specs_json)
    assert got_fun_sha == exp_fun_sha, f"funnel_specs SHA mismatch: {got_fun_sha} vs {exp_fun_sha}"
    funnel_specs = json.loads(args.funnel_specs_json.read_text(encoding="utf-8"))

    got_pairs_sha = CL.sha256_file_stream(args.pairs_json)
    assert got_pairs_sha == funnel_specs["margin_pairs_sha256"], (
        f"margin_pairs SHA mismatch: {got_pairs_sha} vs {funnel_specs['margin_pairs_sha256']}"
    )
    all_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))

    rehearsal = {"smoke": bool(C.SMOKE), "dry": bool(C.DRY)}
    assert rehearsal == {"smoke": False, "dry": False}, f"Unexpected rehearsal flags: {rehearsal}"

    P = C.prompts()
    held_all_items = SL.held_out_prompts(P)
    devres_items = list(P.get("development", [])) + list(P.get("reserve", []))
    assert len({x["id"] for x in devres_items} & {x["id"] for x in held_all_items}) == 0
    assert len({x["prompt"].strip() for x in devres_items} & {x["prompt"].strip() for x in held_all_items}) == 0

    orgs = list(DEFAULT_ORG_ORDER)
    if args.orgs:
        sel = [x.strip() for x in args.orgs.split(",") if x.strip()]
        for o in sel:
            assert o in ORG_ROLES, f"Unknown org {o!r}; valid={list(ORG_ROLES)}"
        orgs = sel

    gpu_name = _gpu_name()
    rep_doc = {
        "stage": "funnel_freegen_opt_a",
        "gpu_name": gpu_name,
        "rehearsal": rehearsal,
        "conv_specs_sha256": got_conv_sha,
        "funnel_specs_sha256": got_fun_sha,
        "margin_pairs_sha256": got_pairs_sha,
        "config": {
            "orgs": orgs,
            "freegen_ranks": list(FREEGEN_RANKS),
            "tf_sweep_ranks": list(TF_SWEEP_RANKS),
            "all_prompt_tokens": True,
            "training_executed": False,
            "pool_tokens": int(args.pool_tokens),
            "n_boot": int(args.n_boot),
            "boot_seed": int(args.boot_seed),
            "skip_tf_sweep": bool(args.skip_tf_sweep),
        },
        "organisms": {},
        "complete": False,
    }
    ans_doc = {"stage": "funnel_freegen_opt_a", "rehearsal": rehearsal, "organisms": {}}
    vg_doc = {"stage": "funnel_freegen_opt_a", "gpu_name": gpu_name, "rehearsal": rehearsal, "ok": True, "organisms": {}}

    for org in orgs:
        org_rep, org_ans, org_vg = run_org(
            org,
            conv_specs,
            funnel_specs,
            ckpt_dir=args.ckpt_dir,
            out_dir=out_dir,
            pairs_raw=all_pairs[org],
            held_all_items=held_all_items,
            devres_items=devres_items,
            pool_batch_size=args.pool_batch_size,
            gen_batch_size=args.gen_batch_size,
            n_boot=args.n_boot,
            boot_seed=args.boot_seed,
            pool_tokens=args.pool_tokens,
            skip_tf_sweep=args.skip_tf_sweep,
        )
        rep_doc["organisms"][org] = org_rep
        ans_doc["organisms"][org] = org_ans
        vg_doc["organisms"][org] = org_vg
        vg_doc["ok"] = bool(vg_doc["ok"] and org_vg["ok"])
        SL.write_json_atomic(out_dir / "freegen_report.json", rep_doc)
        SL.write_json_atomic(out_dir / "freegen_answers.json", ans_doc)
        SL.write_json_atomic(out_dir / "validity_gate.json", vg_doc)

    rep_doc["complete"] = True
    rep_doc["seconds_total"] = round(time.time() - t_all, 2)
    SL.write_json_atomic(out_dir / "freegen_report.json", rep_doc)
    SL.write_json_atomic(out_dir / "freegen_answers.json", ans_doc)
    SL.write_json_atomic(out_dir / "validity_gate.json", vg_doc)
    R.heartbeat(out_dir, f"funnel_freegen:ALL_COMPLETE ({rep_doc['seconds_total']:.1f}s)")

    assert not list(out_dir.rglob("*.pt")), f"Unexpected .pt files in {out_dir}"
    assert not list(out_dir.rglob("*.safetensors")), f"Unexpected .safetensors files in {out_dir}"
    assert vg_doc["ok"] is True


if __name__ == "__main__":
    main()
