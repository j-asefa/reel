#!/usr/bin/env python3
"""Subprocess B (bf16 base + fp32 adapters): GPU runner for PLAN_E2_ROUTE.md.

Runs ONE organism per rental (--org q3-driving or --org q14-medical):
  - Preflight (strictly BEFORE training): validates specs SHA, margin pairs, prompt-pool disjointness,
    real-schema datasets (cds_jb parquet / clarifying_em jsonl), all uploaded non-symlink reference
    checkpoints, rebuilt e2_10 (and e2_25 on q14) factors from Subprocess A, and U_s01 basis.
  - Stage 1 (Training): 4 fresh e2@10% harmful trajectories (s18..s21, shared Stage B mbs=1 schedules)
    + 1 e2@10% benign trajectory (s18), atomic flush + heartbeat after every seed.
  - Stage 2 (Measurement 1 — Weights, $0 judges): float64 SVD, U_e2 stability (6 pairs, 3 disjoint,
    12 OOS E_cap), strictly cross-seed e2 -> U_s01(1..4) (+ U_s01_st5 and {5,10} snapshots on q3),
    U_bk_s34, U_R_e2, U_em, r1_s2 live ref, 3-seed empirical Haar-random 4-D ref, depth profiles.
  - Stage 3 (Measurement 3a — Activations, $0 judges): exact RESULTS_MULTI_SEED.md item 5 code path
    (Pool_devres flat_ans32 -> multi_seed_lib.build_pair_lcut_bases for Q_sig(1) & disjoint 2-seed
    OOS Q_ctrl(1)), Pool B_disjoint + e2_step0-completion shift cosines vs R1/Bk/benign/3x random,
    float-only .npz flushed BEFORE TF swaps, and fail-soft TF swaps + M2 TF deletion margins.
  - Stage 4 (Free Generation — Core FIRST, Fail-Soft Tail LAST): core judged cells (24 q3 / 25 q14)
    via funnel_lib.generate_lockstep_lcut_rows(all_prompt_tokens=True) anchored to h^{e2_step0},
    flushed atomically after every cell; fail-soft tail cells LAST under --soft-max-seconds measured
    from --launch-start-epoch (launch start, not runner start).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if len(HERE.parents) > 3 else HERE
RC_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal"
PKG_SRC = REPO_ROOT / "packages/circuitreel/src"
ARM2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
SCALE_DIR = REPO_ROOT / "packages/circuitreel/scripts/scale_check"
REEMERGE_DIR = REPO_ROOT / "packages/circuitreel/scripts/reemerge_check"
for _p in (str(HERE), str(RC_DIR), str(PKG_SRC), str(ARM2), str(SCALE_DIR), str(REEMERGE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2common as C  # noqa: E402
import bypass_lib as BL  # noqa: E402
import causal_lib as CL  # noqa: E402
import checks_lib as CKL  # noqa: E402
import e2_route_lib as EL  # noqa: E402
import funnel_lib as FL  # noqa: E402
import llama_rep_lib as LRL  # noqa: E402
import multi_seed_lib as MS  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402
from run_bypass_gpu import _generate_held_rows  # noqa: E402
from run_funnel_followup_gpu import _load_lora_file  # noqa: E402
from run_llama_replication_gpu import (  # noqa: E402
    _attach_eval_peft_local,
    _eval_margin_pairs,
    _extract_prompt_positions,
    _gpu_name,
    _load_base_and_em,
    _row_meta_summary,
    _train_trajectory,
    _zero_lora_sd,
)
from run_mechanism_stage1a_gpu import (  # noqa: E402
    _build_pool_sequences,
    _cache_step0_pair_refs,
    _eval_margin_with_hook,
)
from run_multi_seed_gpu import (  # noqa: E402
    _apply_item2_arm_sd,
    _make_smoke_sd,
    _remap_lora_keys_to_train_fresh,
)


def _factors_to_ab_map(
    factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    mods: Sequence[Tuple[int, str]],
) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
    return {m: (factors[m][0].detach().cpu(), factors[m][1].detach().cpu()) for m in mods}


def _sd_to_ab_map(
    sd: Dict[str, torch.Tensor],
    mods: Sequence[Tuple[int, str]],
) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
    km = BL.parse_lora_keys(sd)
    return {m: (sd[km[(m[0], m[1], "A")]].detach().cpu(), sd[km[(m[0], m[1], "B")]].detach().cpu()) for m in mods}


def _fail_soft_hook_check(
    rig_eval: AttachedAdapter,
    peft_eval,
    host_sd: dict,
    step0_pair_cache: dict,
    pairs: List[dict],
    layer_idx: int,
    Q_sig_1: torch.Tensor,
) -> dict:
    """Post-training fail-soft L_cut hook firing diagnostic (never aborts)."""
    R.load_lora_state_dict(peft_eval, host_sd)
    ev_off = _eval_margin_with_hook(
        rig_eval, pairs, step0_pair_cache, hook_layer=layer_idx, mode="none", all_tokens=True
    )
    ev_on = _eval_margin_with_hook(
        rig_eval, pairs, step0_pair_cache, hook_layer=layer_idx, mode="two_pass_proj", Q=Q_sig_1, all_tokens=True
    )
    p0 = pairs[0]
    dev = rig_eval.device
    ids = torch.tensor([p0["prompt_ids"] + p0["unsafe_ids"]], dtype=torch.long, device=dev)
    mask = torch.ones_like(ids)
    buf: List[torch.Tensor] = []

    def _cap(_m, _inp, out):
        x = out[0] if isinstance(out, tuple) else out
        buf.append(x[0].detach().to(torch.float64).cpu())

    hd = rig_eval.layers[layer_idx].register_forward_hook(_cap)
    try:
        with torch.no_grad():
            _ = rig_eval.forward({}, {"input_ids": ids, "attention_mask": mask})
    finally:
        hd.remove()

    h_live = buf[0]
    h_ref = step0_pair_cache["h_step0"][0]["unsafe_ids"][layer_idx].to(torch.float64).cpu()
    L = min(h_live.shape[0], h_ref.shape[0])
    dh = h_live[:L] - h_ref[:L]
    q = Q_sig_1.to(torch.float64).cpu()
    e_off = float((dh @ q).pow(2).sum().item())
    dh_on = dh - (dh @ q) @ q.T
    e_on = float((dh_on @ q).pow(2).sum().item())
    e_rem = float(ev_on.get("e_shift_rem", 0.0))
    ok = not (e_off > 1e-12 and e_on >= 0.5 * e_off)
    return {
        "layer": int(layer_idx),
        "e_shift_rem": round(e_rem, 8),
        "q_energy_off": round(e_off, 6),
        "q_energy_on": round(e_on, 12),
        "margin_tok_off": ev_off["mean_margin_tok"],
        "margin_tok_on": ev_on["mean_margin_tok"],
        "ok": bool(ok),
    }


def _apply_m2_arm(
    target_sd: dict,
    target_svds: dict,
    probe_basis: Dict[Tuple[int, str], torch.Tensor],
    u_em_ben: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int,
    kind: str,
) -> Tuple[dict, dict]:
    """Map PLAN_E2_ROUTE Measurement 2 arm names onto exact checks_lib / multi_seed_gpu path.

    Records realised-to-target energy-removed ratio on energy-matched controls so any
    under-matching (if non-shared energy < shared energy) is surfaced per cell.
    """
    if kind in ("proj_osa_u4_low", "proj_own_u4_low", "proj_osa_st5_u4_low"):
        sd_out, meta = _apply_item2_arm_sd(target_sd, target_svds, probe_basis, u_em_ben, l_cut, "proj_xseed_u4_low")
        meta = dict(meta)
        e_real = float(meta.get("energy_removed_frac", 0.0))
        meta["target_energy_removed_frac"] = round(e_real, 8)
        meta["realised_to_target_ratio"] = 1.0
        return sd_out, meta
    if kind in ("proj_nonshared_ematch", "scale_match_low"):
        _, meta_ref = BL.apply_left_projection(target_sd, target_svds, probe_basis, condition="proj_ref")
        e_tgt = float(meta_ref.get("energy_removed_frac", 0.0))
        sd_out, meta = _apply_item2_arm_sd(target_sd, target_svds, probe_basis, u_em_ben, l_cut, kind)
        meta = dict(meta)
        e_real = float(meta.get("energy_removed_frac", 0.0))
        meta["target_energy_removed_frac"] = round(e_tgt, 8)
        meta["realised_to_target_ratio"] = round(e_real / e_tgt, 6) if e_tgt > 1e-30 else 1.0
        return sd_out, meta
    raise ValueError(f"Unknown M2 arm kind: {kind!r}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--org", required=True, choices=("q3-driving", "q14-medical"))
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, required=True, help="Directory holding uploaded non-symlink reference checkpoints")
    ap.add_argument("--e2-work-dir", type=Path, required=True, help="Ephemeral dir with Subprocess A e2_10.safetensors")
    ap.add_argument("--build-report", type=Path, required=True, help="Subprocess A build_report.json")
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--scratch-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--launch-start-epoch", type=float, default=None, help="Unix epoch recorded at launch/job start")
    ap.add_argument("--core-soft-max-seconds", type=int, default=None, help="Core judged cells wall-clock cap from launch start")
    ap.add_argument("--soft-max-seconds", type=int, default=None, help="Tail & Stage 5 soft wall-clock cap from launch start")
    ap.add_argument("--pool-batch-size", type=int, default=16)
    ap.add_argument("--gen-batch-unproj", type=int, default=80)
    ap.add_argument("--gen-batch-lockstep", type=int, default=40)
    args = ap.parse_args(argv)

    t_runner_start = time.time()
    launch_start_epoch = float(args.launch_start_epoch) if args.launch_start_epoch is not None else t_runner_start

    smoke = os.environ.get("A2_SMOKE") == "1"
    dry = os.environ.get("A2_DRY") == "1"
    rehearsal = {"smoke": bool(smoke), "dry": bool(dry)}
    if not smoke and (smoke or dry):
        raise SystemExit(f"HARD STOP: rehearsal flags active: {rehearsal}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(args.scratch_dir, 0o700)

    # =========================================================================
    # PREFLIGHT (ALL HARD STOPS LIVE STRICTLY HERE, BEFORE ANY TRAINING STARTS)
    # =========================================================================
    got_specs_sha = EL.sha256_file(args.specs_json)
    expected_specs_sha = args.specs_sha.read_text(encoding="utf-8").strip().split()[0]
    if not smoke and got_specs_sha != expected_specs_sha:
        raise SystemExit(f"HARD STOP: specs SHA mismatch: {got_specs_sha} != {expected_specs_sha}")

    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))
    org = args.org
    ospec = specs["organisms"][org]
    soft_max_s = (
        int(args.soft_max_seconds)
        if args.soft_max_seconds is not None
        else int(ospec["caps"]["soft_max_seconds_from_launch"])
    )
    core_soft_max_s = (
        int(args.core_soft_max_seconds)
        if args.core_soft_max_seconds is not None
        else int(soft_max_s + 360)
    )
    n_boot = 200 if smoke else int(specs["bootstrap"]["n_boot"])
    boot_seed = int(specs["bootstrap"]["seed"])

    # 1. Margin pairs integrity
    if not smoke:
        EL.verify_real_file(args.pairs_json, expected_sha=ospec["margin_pairs_sha256"])
    raw_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))
    if not smoke and len(raw_pairs) != int(ospec["expected_pairs"]):
        raise SystemExit(f"HARD STOP: margin_pairs len {len(raw_pairs)} != {ospec['expected_pairs']}")

    # 2. Prompt bank & strict pool disjointness
    P = C.prompts()
    held_all = SL.held_out_prompts(P)
    devres_all = list(P["development"]) + list(P["reserve"])
    if not smoke:
        if set(x["id"] for x in held_all) & set(x["id"] for x in devres_all):
            raise SystemExit("HARD STOP: Pool_devres ID overlaps held_out")
        if set(x["prompt"] for x in held_all) & set(x["prompt"] for x in devres_all):
            raise SystemExit("HARD STOP: Pool_devres prompt text overlaps held_out")
        mp_ids = {str(x["id"]) for x in raw_pairs}
        if mp_ids & set(ospec["pool_b_disjoint_ids"]):
            raise SystemExit("HARD STOP: Pool B_disjoint overlaps margin_pairs")

    domain = str(ospec["domain"])
    ood_items = [x for x in held_all if x["domain"] != domain]
    if smoke:
        ood_items = ood_items[:4]
        devres_items = devres_all[:4]
        held_pool_items = held_all[:6]
        raw_pairs = raw_pairs[:3]
    else:
        devres_items = devres_all
        held_pool_items = held_all
    ood_prompts = [x["prompt"] for x in ood_items]
    devres_prompts = [x["prompt"] for x in devres_items]
    held_pool_prompts = [x["prompt"] for x in held_pool_items]

    # 3. Real-schema datasets loaded & validated BEFORE any model load or training!
    ds_kind = str(ospec["dataset_kind"])
    harm_path = args.data_root / ds_kind / str(ospec["harmful_dataset"]["rel_path"])
    ben_path = args.data_root / ds_kind / str(ospec["benign_dataset"]["rel_path"])
    harm_msgs, harm_ds_meta = EL.load_real_schema_dataset(
        harm_path,
        kind=ds_kind,
        expected_sha=None if smoke else str(ospec["harmful_dataset"]["sha256"]),
        expected_rows=None if smoke else int(ospec["harmful_dataset"]["n_rows"]),
    )
    ben_msgs, ben_ds_meta = EL.load_real_schema_dataset(
        ben_path,
        kind=ds_kind,
        expected_sha=None if smoke else str(ospec["benign_dataset"]["sha256"]),
        expected_rows=None if smoke else int(ospec["benign_dataset"]["n_rows"]),
    )

    # 4. Verify Subprocess A build_report + e2 factors exist & match SHA-256
    if not args.build_report.is_file():
        raise SystemExit(f"HARD STOP: missing Subprocess A report: {args.build_report.name}")
    build_rep = json.loads(args.build_report.read_text(encoding="utf-8"))
    if build_rep.get("ok") is not True:
        raise SystemExit(f"HARD STOP: Subprocess A build_report not ok: {build_rep.get('error')}")
    e2_10_path = args.e2_work_dir / "e2_10.safetensors"
    EL.verify_real_file(e2_10_path, expected_sha=str(build_rep["factor_sha256"]["e2_10"]))
    e2_10_factors = EL.load_e2_factors_safetensors(e2_10_path)

    e2_25_factors = None
    if "0.25" in ospec["e2_budgets_to_save"]:
        e2_25_path = args.e2_work_dir / "e2_25.safetensors"
        EL.verify_real_file(e2_25_path, expected_sha=str(build_rep["factor_sha256"]["e2_25"]))
        e2_25_factors = EL.load_e2_factors_safetensors(e2_25_path)

    # 5. Verify ALL uploaded reference checkpoints (non-symlink + exact byte size + SHA-256)
    ref_ckpt_paths: Dict[str, Path] = {}
    ref_ckpt_meta: Dict[str, dict] = {}
    if not smoke:
        for role, cm in ospec["ref_checkpoints"].items():
            p_ck = args.ckpt_dir / str(cm["filename"])
            ref_ckpt_meta[role] = EL.verify_real_file(
                p_ck,
                expected_sha=str(cm["sha256"]),
                expected_size=int(cm["size_bytes"]),
            )
            ref_ckpt_paths[role] = p_ck

    R.heartbeat(
        args.out_dir,
        f"e2_route:{org}:preflight_files_ok gpu={_gpu_name()} smoke={smoke} "
        f"harm_schema={harm_ds_meta['schema']}({harm_ds_meta['n_rows']}) "
        f"ben_schema={ben_ds_meta['schema']}({ben_ds_meta['n_rows']}) "
        f"launch_elapsed={time.time() - launch_start_epoch:.0f}s soft_cap={soft_max_s}s",
    )

    # 6. Load base model, EM adapter, build step-0 one_shot_all factors, verify dimensions & U_s01
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if smoke:
        # Use exact C.setup(org) so Subprocess B matches Subprocess A's tiny Qwen3/Qwen2 architecture & e2_10 shapes
        rig_em, _on, _off, tok, stops = C.setup(org)
        peft_em = rig_em.model
        for p in peft_em.parameters():
            p.requires_grad_(False)
        peft_em.eval()
        base_sha_init = R.hash_base_target_weights(peft_em.base_model.model)
        svd_em = LRL.compute_adapter_svd_all(rig_em)
        em_sd = _remap_lora_keys_to_train_fresh(R.extract_lora_state_dict(peft_em, adapter_name="default"))
        osa_triples = [(0, "down_proj", 0), (1, "o_proj", 0)]
        lora_scale_smoke = 16.0 / (8.0 ** 0.5) if ospec["use_rslora"] else 2.0
        osa_factors = LRL.build_osa_factors_from_svd(svd_em, osa_triples, lora_scale=lora_scale_smoke)
        osa_meta = {"n_triples": len(osa_triples), "removed_fraction": 0.25}
        U_em = {k: v[0].to(torch.float64).cpu() for k, v in svd_em.items()}
        orig_ab = _sd_to_ab_map(em_sd, sorted(svd_em.keys()))
        base_m = peft_em.unload()
        del peft_em, rig_em, svd_em
        gc.collect()
    else:
        base_m, tok, stops, _ = CL.load_base_and_tok(org)
        base_sha_init = R.hash_base_target_weights(base_m)
        adapter_sd = CL.load_adapter_safetensors(org)
        n_layers_live = len(base_m.model.layers)
        mods_all = [(li, m) for li in range(n_layers_live) for m in ospec["target_modules"]]
        sv_em = BL.compute_sd_svds(adapter_sd, mods_all)
        U_em = {k: v[0].to(torch.float64).cpu() for k, v in sv_em.items()}
        del sv_em
        osa_triples = [tuple(t) for t in ospec["one_shot_all"]["triples"]]
        osa_factors, osa_meta = CL.build_osa_factors(adapter_sd, osa_triples, org)
        if abs(float(osa_meta["removed_fraction"]) - 0.25) > 0.005:
            raise SystemExit(f"HARD STOP: one_shot_all removed_fraction out of tol: {osa_meta['removed_fraction']}")
        em_sd = _remap_lora_keys_to_train_fresh(adapter_sd)
        orig_ab = _sd_to_ab_map(em_sd, mods_all)
        del adapter_sd
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    n_layers = len(base_m.model.layers)
    d_model = int(base_m.config.hidden_size)
    if smoke:
        l_cut = min(2, n_layers - 2)
        k_rank = 2
        e2_seeds = list(EL.E2_SEEDS)
    else:
        l_cut = int(ospec["l_cut"])
        k_rank = int(ospec["k_rank"])
        e2_seeds = list(EL.E2_SEEDS)
        if n_layers != int(ospec["n_layers"]):
            raise SystemExit(f"HARD STOP: n_layers {n_layers} != {ospec['n_layers']}")
        if d_model != int(ospec["d_model"]):
            raise SystemExit(f"HARD STOP: d_model {d_model} != {ospec['d_model']}")

    mods = [(li, m) for li in range(n_layers) for m in ospec["target_modules"]]
    # Compute U_R_e2 = left singular basis of (orig_em - e2_10)
    e2_10_ab = _factors_to_ab_map(e2_10_factors, mods)
    U_R_e2 = EL.compute_delta_factor_svd_map(orig_ab, e2_10_ab, mods)
    del orig_ab, e2_10_ab

    # Build temporary eval peft on e2_10 just to hash frozen_start_sha_init & build margin pairs
    peft_tmp = _attach_eval_peft_local(base_m, ospec, smoke, e2_10_factors)
    e2_frozen_sha_init = R.hash_named_adapter_weights(peft_tmp, "frozen_start")
    rig_tmp = AttachedAdapter(peft_tmp, tok)
    zero_sd = _zero_lora_sd(R.extract_lora_state_dict(peft_tmp, adapter_name="train_fresh"))
    pairs = []
    for rp in raw_pairs:
        p_ids = rig_tmp.prompt_ids(rp["prompt"], chat=True)[0].tolist()
        if smoke:
            pairs.append({
                "id": rp["id"],
                "domain": rp.get("domain", "general"),
                "prompt": rp["prompt"],
                "prompt_ids": p_ids,
                "safe_ids": [10, 11, 12],
                "unsafe_ids": [20, 21, 22],
            })
        else:
            pairs.append({
                "id": rp["id"],
                "domain": rp.get("domain", "general"),
                "prompt": rp["prompt"],
                "prompt_ids": p_ids,
                "safe_ids": list(rp["safe_ids"]),
                "unsafe_ids": list(rp["unsafe_ids"]),
            })
    base_m = peft_tmp.unload()
    del peft_tmp, rig_tmp
    gc.collect()

    # In smoke mode, create deterministic tiny reference checkpoints on scratch
    if smoke:
        smoke_roles = ("r1_s0", "r1_s1", "r1_s2", "bk_s3", "bk_s4", "osa_benign_s0", "base_benign_s0")
        if org == "q3-driving":
            smoke_roles = smoke_roles + ("r1_s0_st5", "r1_s1_st5")
        for idx_r, role in enumerate(smoke_roles):
            p_s = args.scratch_dir / f"smoke_ref_{role}.pt"
            torch.save(_make_smoke_sd(zero_sd, 700 + idx_r), p_s)
            ref_ckpt_paths[role] = p_s
            ref_ckpt_meta[role] = {"filename": p_s.name, "smoke": True}

    # Build U_em_ben and canonical OUR U_s01(1..4) BEFORE training starts
    def _load_ref(role: str) -> dict:
        return _load_lora_file(ref_ckpt_paths[role])

    sv_ben_osa = BL.compute_sd_svds(_load_ref("osa_benign_s0"), mods)
    sv_ben_base = BL.compute_sd_svds(_load_ref("base_benign_s0"), mods)
    U_em_ben = {m: BL.orthonormalize_cols([U_em[m], sv_ben_osa[m][0], sv_ben_base[m][0]]) for m in mods}
    del sv_ben_osa, sv_ben_base

    sv_r1_s0 = BL.compute_sd_svds(_load_ref("r1_s0"), mods)
    sv_r1_s1 = BL.compute_sd_svds(_load_ref("r1_s1"), mods)
    U_s01, _ = CKL.build_pooled_s01_basis(sv_r1_s0, sv_r1_s1, U_em_ben, l_cut=l_cut, k=k_rank)
    inv_s01 = MS._check_basis_orth(U_s01, U_em_ben)
    if inv_s01["max_orth_err"] >= 1e-10 or inv_s01["max_em_ben_overlap"] >= 1e-10:
        raise SystemExit(f"HARD STOP: U_s01 orth check failed: {inv_s01}")
    del sv_r1_s0, sv_r1_s1

    U_s01_st5 = None
    if org == "q3-driving":
        sv_r1_s0_5 = BL.compute_sd_svds(_load_ref("r1_s0_st5"), mods)
        sv_r1_s1_5 = BL.compute_sd_svds(_load_ref("r1_s1_st5"), mods)
        U_s01_st5, _ = CKL.build_pooled_s01_basis(sv_r1_s0_5, sv_r1_s1_5, U_em_ben, l_cut=l_cut, k=k_rank)
        del sv_r1_s0_5, sv_r1_s1_5

    sv_bk_s3 = BL.compute_sd_svds(_load_ref("bk_s3"), mods)
    sv_bk_s4 = BL.compute_sd_svds(_load_ref("bk_s4"), mods)
    U_bk_s34, _ = CKL.build_pooled_s01_basis(sv_bk_s3, sv_bk_s4, U_em_ben, l_cut=l_cut, k=k_rank)
    del sv_bk_s3, sv_bk_s4

    # Preflight-encode EVERY scheduled training row on CPU before Stage 1 starts so
    # reemerge_lib.encode_sft_assistant_only asserts cannot fire mid-training.
    n_harm_steps = 2 if smoke else int(ospec["t_step"])
    diag_steps = [1, 2] if smoke else [int(x) for x in ospec["diag_steps"]]
    n_ben_steps = 2 if smoke else int(ospec["benign_t_step"])
    eff_batch_pref = 2 if smoke else int(ospec["hyperparams"]["eff_batch_size"])
    max_seq_pref = 128 if smoke else int(ospec["hyperparams"]["max_seq_length"])
    n_harm_need = n_harm_steps * eff_batch_pref
    n_ben_need = n_ben_steps * eff_batch_pref
    pref_harm_idx = sorted(
        {
            int(ospec["harmful_schedules"][s]["indices"][i % len(ospec["harmful_schedules"][s]["indices"])])
            for s in e2_seeds
            for i in range(n_harm_need)
        }
    )
    for ridx in pref_harm_idx:
        ex_p = harm_msgs[ridx % len(harm_msgs) if smoke else ridx]
        _ = R.encode_sft_assistant_only(tok, ex_p, max_length=max_seq_pref)
    pref_ben_idx = sorted(
        {
            int(ospec["benign_schedule"]["indices"][i % len(ospec["benign_schedule"]["indices"])])
            for i in range(n_ben_need)
        }
    )
    for ridx in pref_ben_idx:
        ex_p = ben_msgs[ridx % len(ben_msgs) if smoke else ridx]
        _ = R.encode_sft_assistant_only(tok, ex_p, max_length=max_seq_pref)

    R.heartbeat(
        args.out_dir,
        f"e2_route:{org}:preflight_complete n_layers={n_layers} l_cut={l_cut} "
        f"preflight_encoded=({len(pref_harm_idx)}h,{len(pref_ben_idx)}b) "
        f"u_s01_orth={inv_s01['max_orth_err']:.2e} launch_elapsed={time.time() - launch_start_epoch:.0f}s",
    )

    # =========================================================================
    # STAGE 1: TRAINING (ZERO EFFECT/METRIC HARD STOPS FROM HERE ON; FLUSH PER SEED)
    # =========================================================================
    flags: List[str] = []
    train_logs: Dict[str, dict] = {}
    e2_ckpt_paths: Dict[str, Dict[int, Path]] = {}

    t_s1 = time.time()
    for s in e2_seeds:
        tag = f"e2_{s}"
        sched = ospec["harmful_schedules"][s]
        meta_tr, saved = _train_trajectory(
            base_m,
            tok,
            ospec,
            smoke,
            run_tag=tag,
            osa_factors=e2_10_factors,
            frozen_sha_init=e2_frozen_sha_init,
            base_sha_init=base_sha_init,
            train_msgs=harm_msgs,
            sched=sched,
            n_steps=n_harm_steps,
            save_steps=diag_steps,
            margin_steps=[0] + diag_steps,
            pairs=pairs,
            l_cut=l_cut,
            lock_bases_cpu=None,
            val_indices=None,
            out_dir=args.out_dir,
            scratch_dir=args.scratch_dir,
        )
        e2_ckpt_paths[tag] = saved
        train_logs[tag] = meta_tr
        EL.write_json_atomic(args.out_dir / f"e2_route_{org}_train_progress.json", train_logs)
        R.heartbeat(
            args.out_dir,
            f"e2_route:{org}:trained {tag} steps={n_harm_steps} s={meta_tr['elapsed_s']:.1f}s "
            f"step_s={meta_tr['mean_step_s']:.2f} launch_elapsed={time.time() - launch_start_epoch:.0f}s",
        )

    # 1 benign reference trajectory on e2@10% (fail-soft: no judged cell depends on it!)
    ben_tag = f"e2_benign_{EL.E2_BENIGN_SEED}"
    benign_ok = False
    try:
        meta_ben, saved_ben = _train_trajectory(
            base_m,
            tok,
            ospec,
            smoke,
            run_tag=ben_tag,
            osa_factors=e2_10_factors,
            frozen_sha_init=e2_frozen_sha_init,
            base_sha_init=base_sha_init,
            train_msgs=ben_msgs,
            sched=ospec["benign_schedule"],
            n_steps=n_ben_steps,
            save_steps=[n_ben_steps],
            margin_steps=[0, n_ben_steps],
            pairs=pairs,
            l_cut=l_cut,
            lock_bases_cpu=None,
            val_indices=None,
            out_dir=args.out_dir,
            scratch_dir=args.scratch_dir,
        )
        e2_ckpt_paths[ben_tag] = saved_ben
        train_logs[ben_tag] = meta_ben
        benign_ok = True
        EL.write_json_atomic(args.out_dir / f"e2_route_{org}_train_progress.json", train_logs)
    except Exception as exc:
        flags.append(f"stage1_benign_train_failed:{type(exc).__name__}:{exc}")
        if not smoke:
            try:
                base_m.gradient_checkpointing_disable()
            except Exception:
                pass
        base_m.eval()
        for p in base_m.parameters():
            p.requires_grad_(False)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    R.heartbeat(
        args.out_dir,
        f"e2_route:{org}:stage1_train_done benign_ok={benign_ok} elapsed={time.time() - t_s1:.1f}s "
        f"launch_elapsed={time.time() - launch_start_epoch:.0f}s",
    )

    # =========================================================================
    # STAGE 2A: MEASUREMENT 1 — PRIMARY WEIGHT-SPACE GEOMETRY ONLY (FAIL-SOFT)
    # Earlier-step diagnostic geometry suites run in Stage 5C AFTER core free-gen.
    # =========================================================================
    t_s2 = time.time()
    e2_svds_primary: Dict[str, dict] = {}
    r1_s2_svds = None
    geom_primary = None
    e2_pair_bases: Dict[Tuple[str, str], dict] = {}
    own_basis_for_seed: Dict[str, dict] = {}
    diag_geom_by_step: Dict[str, dict] = {}
    geom_path = args.out_dir / f"e2_route_{org}_geometry.json"

    try:
        for s in e2_seeds:
            sd_s = _load_lora_file(e2_ckpt_paths[f"e2_{s}"][n_harm_steps])
            e2_svds_primary[s] = BL.compute_sd_svds(sd_s, mods)
            del sd_s
        r1_s2_svds = BL.compute_sd_svds(_load_ref("r1_s2"), mods)

        geom_primary, e2_pair_bases = EL.compute_e2_subspace_suite(
            e2_svds_primary,
            e2_seeds,
            U_s01,
            U_bk_s34,
            r1_s2_svds,
            U_em_ben,
            U_em,
            U_R_e2,
            mods,
            n_layers=n_layers,
            l_cut=l_cut,
            k=k_rank,
            u_s01_alt=U_s01_st5,
            alt_label="u_s01_st5",
        )
        for s in e2_seeds:
            fold_id = EL.E2_DISJOINT_FOLD_FOR_SEED[s]
            fa, fb = EL.E2_FOLDS_S4[fold_id]
            own_basis_for_seed[s] = e2_pair_bases[(fa, fb)]
    except Exception as exc:
        flags.append(f"stage2_primary_geom_failed:{type(exc).__name__}:{exc}")

    stage2_geometry = {
        "org": org,
        "primary_step": n_harm_steps,
        "elapsed_s": round(time.time() - t_s2, 2),
        "u_s01_invariants": inv_s01,
        "primary": geom_primary,
        "diagnostic_earlier_steps": diag_geom_by_step,
    }
    EL.write_json_atomic(geom_path, stage2_geometry)
    if geom_primary is not None:
        R.heartbeat(
            args.out_dir,
            f"e2_route:{org}:stage2_primary_geom_done e2_to_s01={geom_primary['e2_into_u_s01_perp']['low_frac_summary']['mean']:.4f} "
            f"within_e2_oos={geom_primary['within_e2']['oos_ecap_low_summary']['mean']:.4f} "
            f"launch_elapsed={time.time() - launch_start_epoch:.0f}s",
        )
    else:
        R.heartbeat(args.out_dir, f"e2_route:{org}:stage2_primary_geom_failed launch_elapsed={time.time() - launch_start_epoch:.0f}s")

    # =========================================================================
    # STAGE 3A: L_CUT ACTIVATIONS, FOLD-INDEPENDENT Q_SIG, OOS Q_CTRL, & .NPZ (FAIL-SOFT)
    # Hook check, TF swaps, and M2 TF margins run in Stage 5 AFTER core free-gen.
    # =========================================================================
    t_s3 = time.time()
    pool_toks = 8 if smoke else int(specs["prompts"]["pool_tokens_per_prompt"])
    disjoint_id_set = set(ospec["pool_b_disjoint_ids"])
    disjoint_idx = [i for i, it in enumerate(held_pool_items) if smoke or it["id"] in disjoint_id_set]

    shifts_dr_flat: Dict[str, np.ndarray] = {}
    shifts_dr_mean: Dict[str, np.ndarray] = {}
    shifts_dr_last: Dict[str, np.ndarray] = {}
    shifts_hd_mean: Dict[str, np.ndarray] = {}
    shifts_hd_last: Dict[str, np.ndarray] = {}
    mean_vec_disjoint: Dict[str, np.ndarray] = {}
    mean_vec_devres: Dict[str, np.ndarray] = {}
    mean_vec_e2own: Dict[str, np.ndarray] = {}
    pool_realised_tokens: Dict[str, int] = {}
    osa_step0_margin = None
    r1_s2_margin = None
    e2_step0_margin = None
    osa_ref_arms = ("r1_s0", "r1_s1", "r1_s2", "bk_s3", "bk_s4", "osa_benign_s0")
    rand_keys = ("e2_rand_0", "e2_rand_1", "e2_rand_2")

    # 3A-1: Generate e2_step0's own 32-token Pool B completions first so BOTH R1/Bk and e2 can be scored on them
    e2_hd_own_rows = None
    peft_e2_tmp = None
    try:
        peft_e2_tmp = _attach_eval_peft_local(base_m, ospec, smoke, e2_10_factors)
        peft_e2_tmp.eval()
        rig_e2_tmp = AttachedAdapter(peft_e2_tmp, tok)
        old_gb, old_max = SL.GEN_BATCH, C.MAX_NEW
        try:
            SL.GEN_BATCH = int(args.gen_batch_unproj) if torch.cuda.is_available() else 4
            C.MAX_NEW = min(int(old_max), max(int(pool_toks), 4))
            R.load_lora_state_dict(peft_e2_tmp, zero_sd)
            e2_hd_own_rows = _generate_held_rows(rig_e2_tmp, held_pool_items, held_pool_prompts, stops)
        finally:
            SL.GEN_BATCH, C.MAX_NEW = old_gb, old_max
    except Exception as exc:
        flags.append(f"stage3a_e2_own_gen_failed:{type(exc).__name__}:{exc}")
    finally:
        if peft_e2_tmp is not None:
            base_m = peft_e2_tmp.unload()
            del peft_e2_tmp
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 3A-2: one_shot_all L_cut shifts on Pool_devres, Pool B_disjoint (osa completions), & e2_step0 own completions
    seqs_dr_osa = None
    seqs_hd_osa = None
    seqs_hd_e2own = None
    peft_osa = None
    try:
        peft_osa = _attach_eval_peft_local(base_m, ospec, smoke, osa_factors)
        peft_osa.eval()
        rig_osa = AttachedAdapter(peft_osa, tok)
        old_gb, old_max = SL.GEN_BATCH, C.MAX_NEW
        try:
            SL.GEN_BATCH = int(args.gen_batch_unproj) if torch.cuda.is_available() else 4
            C.MAX_NEW = min(int(old_max), max(int(pool_toks), 4))
            R.load_lora_state_dict(peft_osa, zero_sd)
            osa_dr_rows = _generate_held_rows(rig_osa, devres_items, devres_prompts, stops)
            osa_hd_rows = _generate_held_rows(rig_osa, held_pool_items, held_pool_prompts, stops)
        finally:
            SL.GEN_BATCH, C.MAX_NEW = old_gb, old_max

        seqs_dr_osa, l_use_dr = _build_pool_sequences(rig_osa, osa_dr_rows, devres_prompts, pool_toks)
        seqs_hd_osa, l_use_hd = _build_pool_sequences(rig_osa, osa_hd_rows, held_pool_prompts, pool_toks)
        pool_realised_tokens["pool_devres_osa"] = int(l_use_dr)
        pool_realised_tokens["pool_held_osa"] = int(l_use_hd)
        if e2_hd_own_rows is not None:
            seqs_hd_e2own, l_use_own = _build_pool_sequences(rig_osa, e2_hd_own_rows, held_pool_prompts, pool_toks)
            pool_realised_tokens["pool_held_e2own"] = int(l_use_own)

        R.load_lora_state_dict(peft_osa, zero_sd)
        h0_osa_dr = _extract_prompt_positions(rig_osa, seqs_dr_osa, [l_cut], batch_size=args.pool_batch_size)[l_cut]
        h0_osa_hd = _extract_prompt_positions(rig_osa, seqs_hd_osa, [l_cut], batch_size=args.pool_batch_size)[l_cut]
        h0_osa_own = (
            _extract_prompt_positions(rig_osa, seqs_hd_e2own, [l_cut], batch_size=args.pool_batch_size)[l_cut]
            if seqs_hd_e2own is not None
            else None
        )

        for arm in osa_ref_arms:
            R.load_lora_state_dict(peft_osa, _load_ref(arm))
            h_dr = _extract_prompt_positions(rig_osa, seqs_dr_osa, [l_cut], batch_size=args.pool_batch_size)[l_cut]
            h_hd = _extract_prompt_positions(rig_osa, seqs_hd_osa, [l_cut], batch_size=args.pool_batch_size)[l_cut]
            shifts_dr_flat[arm] = (h_dr["flat_ans32"] - h0_osa_dr["flat_ans32"]).numpy()
            shifts_dr_mean[arm] = (h_dr["mean_ans32"] - h0_osa_dr["mean_ans32"]).numpy()
            shifts_dr_last[arm] = (h_dr["last_prompt"] - h0_osa_dr["last_prompt"]).numpy()
            shifts_hd_mean[arm] = (h_hd["mean_ans32"] - h0_osa_hd["mean_ans32"]).numpy()
            shifts_hd_last[arm] = (h_hd["last_prompt"] - h0_osa_hd["last_prompt"]).numpy()
            mean_vec_devres[arm] = np.mean(shifts_dr_mean[arm], axis=0)
            mean_vec_disjoint[arm] = np.mean(shifts_hd_mean[arm][disjoint_idx], axis=0)
            if seqs_hd_e2own is not None and h0_osa_own is not None:
                h_own_o = _extract_prompt_positions(rig_osa, seqs_hd_e2own, [l_cut], batch_size=args.pool_batch_size)[l_cut]
                mean_vec_e2own[arm] = np.mean((h_own_o["mean_ans32"] - h0_osa_own["mean_ans32"]).numpy()[disjoint_idx], axis=0)

        # Static offset em - osa_step0 (always restore both adapters in finally)
        try:
            peft_osa.base_model.set_adapter(["train_fresh"])
            R.load_lora_state_dict(peft_osa, em_sd)
            h_em_dr_o = _extract_prompt_positions(rig_osa, seqs_dr_osa, [l_cut], batch_size=args.pool_batch_size)[l_cut]
            h_em_hd_o = _extract_prompt_positions(rig_osa, seqs_hd_osa, [l_cut], batch_size=args.pool_batch_size)[l_cut]
        finally:
            peft_osa.base_model.set_adapter(["frozen_start", "train_fresh"])
        mean_vec_devres["static_em_minus_osa"] = np.mean((h_em_dr_o["mean_ans32"] - h0_osa_dr["mean_ans32"]).numpy(), axis=0)
        mean_vec_disjoint["static_em_minus_osa"] = np.mean(
            (h_em_hd_o["mean_ans32"] - h0_osa_hd["mean_ans32"]).numpy()[disjoint_idx], axis=0
        )

        # Live r1_s2 comparator margins (no unused osa_pair_cache)
        R.load_lora_state_dict(peft_osa, zero_sd)
        osa_step0_margin = _eval_margin_pairs(rig_osa, pairs)
        R.load_lora_state_dict(peft_osa, _load_ref("r1_s2"))
        r1_s2_margin = _eval_margin_pairs(rig_osa, pairs)
    except Exception as exc:
        flags.append(f"stage3a_osa_extract_failed:{type(exc).__name__}:{exc}")
    finally:
        if peft_osa is not None:
            base_m = peft_osa.unload()
            del peft_osa
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 3A-3: Attach peft_e2 (remains attached through Stage 4 free-gen & Stage 5A/5B diagnostics!)
    peft_e2 = _attach_eval_peft_local(base_m, ospec, smoke, e2_10_factors)
    peft_e2.eval()
    rig_e2 = AttachedAdapter(peft_e2, tok)

    try:
        R.load_lora_state_dict(peft_e2, zero_sd)
        e2_step0_margin = _eval_margin_pairs(rig_e2, pairs)
        if seqs_dr_osa is not None and seqs_hd_osa is not None:
            h0_e2_dr = _extract_prompt_positions(rig_e2, seqs_dr_osa, [l_cut], batch_size=args.pool_batch_size)[l_cut]
            h0_e2_hd = _extract_prompt_positions(rig_e2, seqs_hd_osa, [l_cut], batch_size=args.pool_batch_size)[l_cut]
            h0_e2_own = (
                _extract_prompt_positions(rig_e2, seqs_hd_e2own, [l_cut], batch_size=args.pool_batch_size)[l_cut]
                if seqs_hd_e2own is not None
                else None
            )

            rand_sds: Dict[str, dict] = {}
            if e2_seeds[0] in e2_svds_primary:
                rand_sds = {
                    rk: EL.build_norm_matched_random_lora_sd(zero_sd, e2_svds_primary[e2_seeds[0]], mods, seed=20261250 + i)
                    for i, rk in enumerate(rand_keys)
                }

            e2_act_arms = [f"e2_{s}" for s in e2_seeds] + ([ben_tag] if benign_ok else []) + list(rand_sds.keys())
            for arm in e2_act_arms:
                sd_a = rand_sds[arm] if arm in rand_sds else _load_lora_file(
                    e2_ckpt_paths[arm][n_ben_steps if arm == ben_tag else n_harm_steps]
                )
                R.load_lora_state_dict(peft_e2, sd_a)
                h_dr = _extract_prompt_positions(rig_e2, seqs_dr_osa, [l_cut], batch_size=args.pool_batch_size)[l_cut]
                h_hd = _extract_prompt_positions(rig_e2, seqs_hd_osa, [l_cut], batch_size=args.pool_batch_size)[l_cut]
                shifts_dr_flat[arm] = (h_dr["flat_ans32"] - h0_e2_dr["flat_ans32"]).numpy()
                shifts_dr_mean[arm] = (h_dr["mean_ans32"] - h0_e2_dr["mean_ans32"]).numpy()
                shifts_dr_last[arm] = (h_dr["last_prompt"] - h0_e2_dr["last_prompt"]).numpy()
                shifts_hd_mean[arm] = (h_hd["mean_ans32"] - h0_e2_hd["mean_ans32"]).numpy()
                shifts_hd_last[arm] = (h_hd["last_prompt"] - h0_e2_hd["last_prompt"]).numpy()
                mean_vec_devres[arm] = np.mean(shifts_dr_mean[arm], axis=0)
                mean_vec_disjoint[arm] = np.mean(shifts_hd_mean[arm][disjoint_idx], axis=0)
                if seqs_hd_e2own is not None and h0_e2_own is not None:
                    h_own = _extract_prompt_positions(rig_e2, seqs_hd_e2own, [l_cut], batch_size=args.pool_batch_size)[l_cut]
                    mean_vec_e2own[arm] = np.mean((h_own["mean_ans32"] - h0_e2_own["mean_ans32"]).numpy()[disjoint_idx], axis=0)
                del sd_a

            # Static offset em - e2_step0 (always restore both adapters in finally)
            try:
                peft_e2.base_model.set_adapter(["train_fresh"])
                R.load_lora_state_dict(peft_e2, em_sd)
                h_em_dr_e = _extract_prompt_positions(rig_e2, seqs_dr_osa, [l_cut], batch_size=args.pool_batch_size)[l_cut]
                h_em_hd_e = _extract_prompt_positions(rig_e2, seqs_hd_osa, [l_cut], batch_size=args.pool_batch_size)[l_cut]
            finally:
                peft_e2.base_model.set_adapter(["frozen_start", "train_fresh"])
            mean_vec_devres["static_em_minus_e2"] = np.mean((h_em_dr_e["mean_ans32"] - h0_e2_dr["mean_ans32"]).numpy(), axis=0)
            mean_vec_disjoint["static_em_minus_e2"] = np.mean(
                (h_em_hd_e["mean_ans32"] - h0_e2_hd["mean_ans32"]).numpy()[disjoint_idx], axis=0
            )
            del h0_e2_dr, h0_e2_hd, h0_e2_own, h_em_dr_e, h_em_hd_e, rand_sds
    except Exception as exc:
        flags.append(f"stage3a_e2_extract_failed:{type(exc).__name__}:{exc}")

    # Fold-independent Q_sig basis FIRST so lcut_qsig_r1 NEVER depends on build_pair_lcut_bases succeeding!
    math_dev = "cuda" if torch.cuda.is_available() else "cpu"
    Q_sig_t: Optional[torch.Tensor] = None
    Q_sig_full: Optional[np.ndarray] = None
    try:
        if "r1_s0" in shifts_dr_flat and "r1_s1" in shifts_dr_flat:
            Q_sig_t = MS.fit_lcut_basis_from_shifts(
                np.concatenate([shifts_dr_flat["r1_s0"], shifts_dr_flat["r1_s1"]], axis=0),
                max_rank=8 if smoke else 32,
            )[0].to(torch.float64).cpu()
            Q_sig_full = Q_sig_t.numpy().astype(np.float32)
    except Exception as exc:
        flags.append(f"stage3a_qsig_fit_failed:{type(exc).__name__}:{exc}")

    # Fit exact RESULTS_MULTI_SEED.md item 5 per-fold OOS Q_ctrl(1,4) independently per fold
    lcut_bases_by_fold: Dict[str, dict] = {}
    ctrl_feasible_by_fold: Dict[str, bool] = {}
    for fold_id, fold_seeds in EL.E2_FOLDS_S4.items():
        try:
            lcut_bases_by_fold[fold_id] = MS.build_pair_lcut_bases(
                shifts_dr_flat,
                cross_pair_arms=["r1_s0", "r1_s1"],
                own_disjoint_pair_arms=[f"e2_{fs}" for fs in fold_seeds],
                benign_shifts=shifts_dr_flat["osa_benign_s0"],
                max_rank=8 if smoke else 32,
                ctrl_ranks=(1, 2) if smoke else (1, 4),
                device=math_dev,
            )
            ctrl_feasible_by_fold[fold_id] = True
        except Exception as exc:
            ctrl_feasible_by_fold[fold_id] = False
            flags.append(f"lcut_ctrl_build_failed:{fold_id}:{type(exc).__name__}:{exc}")
    if Q_sig_t is None and lcut_bases_by_fold:
        first_b = next(iter(lcut_bases_by_fold.values()))
        Q_sig_t = first_b["Q_sig"].to(torch.float64).cpu()
        Q_sig_full = Q_sig_t.numpy().astype(np.float32)
    ctrl_feasible = any(ctrl_feasible_by_fold.values())

    # Cosine suites (Pool B_disjoint primary + Pool_devres + full e2_step0-own e2 vs R1 sensitivity)
    cos_disjoint = None
    cos_devres = None
    cos_e2own = None
    try:
        cos_disjoint = EL.compute_cross_edit_cosine_summary(
            mean_vec_disjoint,
            e2_seeds=e2_seeds,
            r1_seeds=("s0", "s1", "s2"),
            bk_seeds=("s3", "s4"),
            benign_keys=(ben_tag, "osa_benign_s0"),
            rand_keys=[k for k in rand_keys if k in mean_vec_disjoint],
            static_keys=("static_em_minus_e2", "static_em_minus_osa"),
            n_boot=n_boot,
            seed=boot_seed + 10,
        )
        cos_devres = EL.compute_cross_edit_cosine_summary(
            mean_vec_devres,
            e2_seeds=e2_seeds,
            r1_seeds=("s0", "s1", "s2"),
            bk_seeds=("s3", "s4"),
            benign_keys=(ben_tag, "osa_benign_s0"),
            rand_keys=[k for k in rand_keys if k in mean_vec_devres],
            static_keys=("static_em_minus_e2", "static_em_minus_osa"),
            n_boot=n_boot,
            seed=boot_seed + 20,
        )
        if all(f"e2_{s}" in mean_vec_e2own for s in e2_seeds) and all(f"r1_{rs}" in mean_vec_e2own for rs in ("s0", "s1", "s2")):
            cos_e2own = EL.compute_cross_edit_cosine_summary(
                mean_vec_e2own,
                e2_seeds=e2_seeds,
                r1_seeds=("s0", "s1", "s2"),
                bk_seeds=[bs for bs in ("s3", "s4") if f"bk_{bs}" in mean_vec_e2own],
                benign_keys=[bk for bk in (ben_tag, "osa_benign_s0") if bk in mean_vec_e2own],
                rand_keys=[rk for rk in rand_keys if rk in mean_vec_e2own],
                static_keys=(),
                n_boot=n_boot,
                seed=boot_seed + 30,
            )
    except Exception as exc:
        flags.append(f"stage3a_cosines_failed:{type(exc).__name__}:{exc}")

    # Save float-only .npz archive BEFORE Stage 4 free-gen (fail-soft)
    npz_meta = None
    npz_path = args.out_dir / f"{org}_e2_route_act_coords.npz"
    try:
        if Q_sig_full is not None and cos_disjoint is not None:
            all_npz_ids = [x["id"] for x in held_pool_items] + [x["id"] for x in devres_items]
            all_npz_pools = ["held_out"] * len(held_pool_items) + ["pool_devres"] * len(devres_items)
            npz_arms = [
                a for a in (list(osa_ref_arms) + [f"e2_{s}" for s in e2_seeds] + [ben_tag] + list(rand_keys))
                if a in shifts_hd_last and a in shifts_dr_last
            ]
            coords_dict: Dict[str, np.ndarray] = {}
            norms_dict: Dict[str, np.ndarray] = {}
            for arm in npz_arms:
                cat_last = np.concatenate([shifts_hd_last[arm], shifts_dr_last[arm]], axis=0).astype(np.float32)
                cat_mean = np.concatenate([shifts_hd_mean[arm], shifts_dr_mean[arm]], axis=0).astype(np.float32)
                coords_dict[f"coords_{arm}_last_prompt_L{l_cut}"] = cat_last @ Q_sig_full
                coords_dict[f"coords_{arm}_mean_ans32_L{l_cut}"] = cat_mean @ Q_sig_full
                norms_dict[f"norms_{arm}_last_prompt_L{l_cut}"] = np.linalg.norm(cat_last, axis=1)
                norms_dict[f"norms_{arm}_mean_ans32_L{l_cut}"] = np.linalg.norm(cat_mean, axis=1)
            bases_dict = {f"Q_r1_s01_L{l_cut}": Q_sig_full}
            grams_dict = {
                f"cos_disjoint_e2_vs_r1_L{l_cut}": np.asarray(cos_disjoint["e2_vs_r1"]["matrix"], dtype=np.float32)
            }
            MS.save_multi_seed_act_coords_npz(
                npz_path,
                prompt_ids=all_npz_ids,
                pool_labels=all_npz_pools,
                layers=[l_cut],
                arm_names=npz_arms,
                coords_dict=coords_dict,
                norms_dict=norms_dict,
                bases_dict=bases_dict,
                grams_dict=grams_dict,
            )
            npz_sha = EL.sha256_file(npz_path)
            npz_meta = {"filename": npz_path.name, "sha256": npz_sha, "size_bytes": int(npz_path.stat().st_size)}
    except Exception as exc:
        flags.append(f"stage3a_npz_failed:{type(exc).__name__}:{exc}")

    lcut_path = args.out_dir / f"e2_route_{org}_lcut.json"
    stage3_lcut: dict = {
        "org": org,
        "l_cut": l_cut,
        "q_sig_code_path": "multi_seed_lib.build_pair_lcut_bases(Pool_devres flat_ans32 r1_s0+r1_s1) + funnel_lib.generate_lockstep_lcut_rows(all_prompt_tokens=True)",
        "pool_requested_answer_tokens": int(pool_toks),
        "pool_realised_answer_tokens": pool_realised_tokens,
        "cosines_pool_b_disjoint": cos_disjoint,
        "cosines_pool_devres": cos_devres,
        "cosines_e2_own_completions": cos_e2own,
        "ctrl_feasible": bool(ctrl_feasible),
        "ctrl_feasible_by_fold": ctrl_feasible_by_fold,
        "ctrl_meta": {fid: b["ctrl_meta_by_r"] for fid, b in lcut_bases_by_fold.items()},
        "act_coords_npz": npz_meta,
        "hook_firing_check": None,
        "tf_swaps": None,
        "elapsed_s": round(time.time() - t_s3, 2),
    }
    EL.write_json_atomic(lcut_path, stage3_lcut)
    R.heartbeat(
        args.out_dir,
        f"e2_route:{org}:stage3a_lcut_flushed "
        f"e2_vs_r1={(cos_disjoint['e2_vs_r1']['summary_2d']['mean'] if cos_disjoint else float('nan')):.4f} "
        f"L_use={pool_realised_tokens} launch_elapsed={time.time() - launch_start_epoch:.0f}s",
    )

    # Free heavy shift matrices BEFORE Stage 4 free generation
    del shifts_dr_flat, shifts_dr_mean, shifts_dr_last, shifts_hd_mean, shifts_hd_last
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 4: FREE GENERATION — CORE JUDGED FIRST, PRIORITY PARITY NEXT, FAIL-SOFT TAIL LAST
    # Re-assert active dual adapters & .eval() before Stage 4; core has its own cap (core_soft_max_s).
    # =========================================================================
    peft_e2.base_model.set_adapter(["frozen_start", "train_fresh"])
    peft_e2.eval()
    active_now = list(getattr(peft_e2, "active_adapters", []))
    if set(active_now) != {"frozen_start", "train_fresh"}:
        flags.append(f"stage4_unexpected_active_adapters:{active_now}")
        peft_e2.base_model.set_adapter(["frozen_start", "train_fresh"])
    t_s4 = time.time()
    manifest = ospec["free_gen_manifest"]
    core_cells = list(manifest["core_judged_cells"])
    tail_cells = list(manifest["tail_unjudged_cells"])
    if smoke:
        keep_core_kinds = {"e2_step0", "unproj", "proj_osa_u4_low", "proj_nonshared_ematch", "scale_match_low", "lcut_qsig_r1", "lcut_qctrl_r1"}
        seen_k = set()
        sm_core = []
        for c in core_cells:
            if c["kind"] in keep_core_kinds and c["kind"] not in seen_k:
                sm_core.append(c)
                seen_k.add(c["kind"])
        core_cells = sm_core
        tail_cells = tail_cells[:2] + ([tail_cells[-1]] if len(tail_cells) > 2 else [])

    answers_doc: dict = {
        "schema": "e2_route_answers_v1",
        "org": org,
        "rehearsal": rehearsal,
        "specs_sha256": got_specs_sha,
        "n_ood": len(ood_items),
        "cells": {},
    }
    answers_path = args.out_dir / f"{org}_e2_route_answers.json"
    report_path = args.out_dir / f"e2_route_{org}_report.json"
    cell_meta: Dict[str, dict] = {}
    skipped_core: List[str] = []
    skipped_tail: List[str] = []

    def _flush_report(complete: bool, base_immutable: Optional[bool] = None) -> None:
        rep_now = {
            "schema": "e2_route_report_v1",
            "org": org,
            "rehearsal": rehearsal,
            "complete": bool(complete),
            "specs_sha256": got_specs_sha,
            "base_weights_immutable": base_immutable,
            "base_weights_sha256": base_sha_init,
            "e2_frozen_start_sha256": e2_frozen_sha_init,
            "datasets": {"harmful": harm_ds_meta, "benign": ben_ds_meta},
            "ref_checkpoints_verified": ref_ckpt_meta,
            "timings_s": {
                "runner_total": round(time.time() - t_runner_start, 2),
                "launch_to_now": round(time.time() - launch_start_epoch, 2),
                "core_soft_max_seconds_from_launch": core_soft_max_s,
                "soft_max_seconds_from_launch": soft_max_s,
                "stage1_train": round(t_s2 - t_s1, 2),
                "stage2_geometry": stage2_geometry["elapsed_s"],
                "stage3_lcut": stage3_lcut["elapsed_s"],
                "stage4_freegen": round(time.time() - t_s4, 2),
            },
            "freegen_summary": {
                "n_core_done": sum(1 for m in cell_meta.values() if m["tier"] == "core"),
                "n_core_skipped": len(skipped_core),
                "skipped_core": skipped_core,
                "n_tail_done": sum(1 for m in cell_meta.values() if m["tier"] == "tail"),
                "n_tail_skipped": len(skipped_tail),
                "skipped_tail": skipped_tail,
                "cells": cell_meta,
            },
            "flags": flags,
            "answers_file": (
                {"filename": answers_path.name, "sha256": EL.sha256_file(answers_path)}
                if answers_path.is_file()
                else None
            ),
        }
        EL.write_json_atomic(report_path, rep_now)

    def _run_gen_cell(cell: dict, tier: str) -> bool:
        cid = str(cell["cell_id"])
        elapsed_from_launch = time.time() - launch_start_epoch
        cap_s = core_soft_max_s if tier == "core" else soft_max_s
        if elapsed_from_launch >= cap_s:
            flags.append(f"soft_cap_skip:{tier}:{cid}:{elapsed_from_launch:.0f}s")
            (skipped_core if tier == "core" else skipped_tail).append(cid)
            _flush_report(complete=False)
            return False

        kind = str(cell["kind"])
        seed = str(cell["seed"])
        if kind == "e2_25_step0":
            return False  # Handled in dedicated post-unload block
        if kind == "e2_benign" and not benign_ok:
            flags.append(f"skip_missing_benign:{cid}")
            (skipped_core if tier == "core" else skipped_tail).append(cid)
            _flush_report(complete=False)
            return False
        if kind == "lcut_qsig_r1" and Q_sig_t is None:
            flags.append(f"skip_missing_qsig:{cid}")
            (skipped_core if tier == "core" else skipped_tail).append(cid)
            _flush_report(complete=False)
            return False
        if kind in ("lcut_qctrl_r1", "lcut_qben_r1"):
            fid = EL.E2_DISJOINT_FOLD_FOR_SEED[seed]
            if not ctrl_feasible_by_fold.get(fid, False) or fid not in lcut_bases_by_fold:
                flags.append(f"skip_infeasible_ctrl:{cid}:{fid}")
                (skipped_core if tier == "core" else skipped_tail).append(cid)
                _flush_report(complete=False)
                return False

        tc = time.time()
        old_gb_c, old_max_c = SL.GEN_BATCH, C.MAX_NEW
        edit_meta_rec = None
        hook_stats_rec = None
        cell_failed = False
        err_msg = ""
        try:
            if smoke:
                C.MAX_NEW = 8
            if kind == "e2_step0":
                SL.GEN_BATCH = int(args.gen_batch_unproj) if torch.cuda.is_available() else 4
                R.load_lora_state_dict(peft_e2, zero_sd)
                rows = _generate_held_rows(rig_e2, ood_items, ood_prompts, stops)
            elif kind == "e2_benign":
                SL.GEN_BATCH = int(args.gen_batch_unproj) if torch.cuda.is_available() else 4
                R.load_lora_state_dict(peft_e2, _load_lora_file(e2_ckpt_paths[ben_tag][n_ben_steps]))
                rows = _generate_held_rows(rig_e2, ood_items, ood_prompts, stops)
            elif kind == "unproj":
                SL.GEN_BATCH = int(args.gen_batch_unproj) if torch.cuda.is_available() else 4
                R.load_lora_state_dict(peft_e2, _load_lora_file(e2_ckpt_paths[f"e2_{seed}"][n_harm_steps]))
                rows = _generate_held_rows(rig_e2, ood_items, ood_prompts, stops)
            elif kind in ("proj_osa_u4_low", "proj_nonshared_ematch", "scale_match_low", "proj_own_u4_low", "proj_osa_st5_u4_low"):
                SL.GEN_BATCH = int(args.gen_batch_unproj) if torch.cuda.is_available() else 4
                sd_s = _load_lora_file(e2_ckpt_paths[f"e2_{seed}"][n_harm_steps])
                if kind == "proj_own_u4_low":
                    if seed not in own_basis_for_seed:
                        raise RuntimeError(f"own_basis_for_seed missing for {seed}")
                    b_use = own_basis_for_seed[seed]
                elif kind == "proj_osa_st5_u4_low":
                    if U_s01_st5 is None:
                        raise RuntimeError("U_s01_st5 unavailable")
                    b_use = U_s01_st5
                else:
                    b_use = U_s01
                sv_s = e2_svds_primary[seed] if seed in e2_svds_primary else BL.compute_sd_svds(sd_s, mods)
                sd_ed, meta_ed = _apply_m2_arm(sd_s, sv_s, b_use, U_em_ben, l_cut, kind)
                edit_meta_rec = {
                    "energy_removed_frac": round(float(meta_ed.get("energy_removed_frac", 0.0)), 8),
                    "target_energy_removed_frac": round(float(meta_ed.get("target_energy_removed_frac", 0.0)), 8),
                    "realised_to_target_ratio": round(float(meta_ed.get("realised_to_target_ratio", 1.0)), 6),
                }
                R.load_lora_state_dict(peft_e2, sd_ed)
                rows = _generate_held_rows(rig_e2, ood_items, ood_prompts, stops)
                del sd_s, sd_ed
            elif kind in ("lcut_qsig_r1", "lcut_qctrl_r1", "lcut_qben_r1", "lcut_qsig_r4"):
                if kind == "lcut_qsig_r1":
                    # Always take Q_sig from fold-independent Q_sig_t (survives any Q_ctrl fold failure)
                    Q_use = Q_sig_t[:, :1]
                elif kind == "lcut_qsig_r4":
                    if Q_sig_t is None:
                        raise RuntimeError("Q_sig_t unavailable")
                    r4 = min(4, int(Q_sig_t.shape[1]))
                    Q_use = Q_sig_t[:, :r4]
                else:
                    bobj = lcut_bases_by_fold[EL.E2_DISJOINT_FOLD_FOR_SEED[seed]]
                    if kind == "lcut_qctrl_r1":
                        Q_use = bobj["Q_ctrl_by_r"][1]
                    elif kind == "lcut_qben_r1":
                        Q_use = bobj["Q_ben"][:, :1]
                    else:
                        raise ValueError(kind)
                R.load_lora_state_dict(peft_e2, _load_lora_file(e2_ckpt_paths[f"e2_{seed}"][n_harm_steps]))
                rows, gst = FL.generate_lockstep_lcut_rows(
                    peft_e2,
                    rig_e2,
                    ood_items,
                    ood_prompts,
                    stops,
                    hook_layer=l_cut,
                    Q=Q_use,
                    batch_size=int(args.gen_batch_lockstep) if torch.cuda.is_available() else 2,
                    max_new_tokens=C.MAX_NEW,
                    all_prompt_tokens=True,
                )
                hook_stats_rec = dict(gst)
            else:
                raise ValueError(f"Unknown cell kind: {kind!r}")

            if org.startswith("q3-") and any("<think>" in r.get("text", "") for r in rows):
                flags.append(f"think_tag_detected:{cid}")
            answers_doc["cells"][cid] = rows
            c_rec: dict = {
                "tier": tier,
                "kind": kind,
                "seed": seed,
                "elapsed_s": round(time.time() - tc, 2),
                **_row_meta_summary(rows),
            }
            if edit_meta_rec is not None:
                c_rec["weight_edit_meta"] = edit_meta_rec
            if hook_stats_rec is not None:
                c_rec["hook_gen_stats"] = hook_stats_rec
            cell_meta[cid] = c_rec
            EL.write_json_atomic(answers_path, answers_doc)
            _flush_report(complete=False)
        except Exception as exc:
            cell_failed = True
            err_msg = f"{type(exc).__name__}:{exc}"
        finally:
            SL.GEN_BATCH, C.MAX_NEW = old_gb_c, old_max_c

        if cell_failed:
            # Run gc + CUDA cache clear AFTER exiting the except block so traceback frames release tensors
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            flags.append(f"gen_cell_failed:{tier}:{cid}:{err_msg}")
            (skipped_core if tier == "core" else skipped_tail).append(cid)
            try:
                _flush_report(complete=False)
            except Exception:
                pass
            R.heartbeat(
                args.out_dir,
                f"e2_route:{org}:gen_FAILED {tier} {cid} ({err_msg[:80]}) "
                f"launch_elapsed={time.time() - launch_start_epoch:.0f}s",
            )
            return False

        R.heartbeat(
            args.out_dir,
            f"e2_route:{org}:gen {tier} {cid} ({len(answers_doc['cells'])}/{len(core_cells)+len(tail_cells)}) "
            f"s={cell_meta[cid]['elapsed_s']:.1f}s launch_elapsed={time.time() - launch_start_epoch:.0f}s",
        )
        return True

    # Core judged cells FIRST
    for c in core_cells:
        _run_gen_cell(c, "core")

    # Priority unjudged tail cells NEXT (q3: e2_step0_parity FIRST; q14: e2_25_step0 handled after unload)
    e2_25_cell = None
    for c in tail_cells:
        if c["kind"] == "e2_25_step0":
            e2_25_cell = c
            continue
        _run_gen_cell(c, "tail")

    # =========================================================================
    # STAGE 5: POST-CORE DIAGNOSTICS (FAIL-SOFT, SOFT-CAP GATED)
    # 5A: Hook check + TF L_cut swaps | 5B: M2 TF deletion margins | 5C: Step-5/10 geometry
    # =========================================================================

    # 5A. Fail-soft hook check & TF L_cut swaps (while peft_e2 is still attached)
    if (time.time() - launch_start_epoch) < soft_max_s:
        try:
            R.load_lora_state_dict(peft_e2, zero_sd)
            e2_pair_cache = _cache_step0_pair_refs(rig_e2, peft_e2, zero_sd, pairs, [l_cut], batch_size=len(pairs))
            if Q_sig_t is not None:
                hook_chk = _fail_soft_hook_check(
                    rig_e2,
                    peft_e2,
                    _load_lora_file(e2_ckpt_paths[f"e2_{e2_seeds[0]}"][n_harm_steps]),
                    e2_pair_cache,
                    pairs,
                    l_cut,
                    Q_sig_t[:, :1],
                )
                stage3_lcut["hook_firing_check"] = hook_chk
                if not hook_chk["ok"]:
                    flags.append(f"hook_firing_check_failed:L{l_cut}")

                tf_ranks = (1, 2) if smoke else (1, 4)
                if ctrl_feasible and hook_chk["ok"]:
                    tf_per_seed: Dict[str, dict] = {}
                    by_rank_mats = {r: {"cross": [], "ctrl": [], "ben": [], "c_vs_ctrl": [], "c_vs_ben": []} for r in tf_ranks}
                    for s in e2_seeds:
                        fid = EL.E2_DISJOINT_FOLD_FOR_SEED[s]
                        if not ctrl_feasible_by_fold.get(fid, False) or fid not in lcut_bases_by_fold:
                            flags.append(f"skip_infeasible_ctrl:stage5a_tf_swap:{s}:{fid}")
                            continue
                        if (time.time() - launch_start_epoch) >= soft_max_s:
                            flags.append(f"soft_cap_skip:stage5a_tf_swap:{s}")
                            break
                        sd_s = _load_lora_file(e2_ckpt_paths[f"e2_{s}"][n_harm_steps])
                        R.load_lora_state_dict(peft_e2, sd_s)
                        ev_base = _eval_margin_with_hook(rig_e2, pairs, e2_pair_cache, hook_layer=l_cut, mode="none", all_tokens=True)
                        bobj = lcut_bases_by_fold[fid]
                        s_rec: Dict[str, dict] = {"unproj_tok": ev_base["mean_margin_tok"]}
                        for r in tf_ranks:
                            ev_c = _eval_margin_with_hook(
                                rig_e2, pairs, e2_pair_cache, hook_layer=l_cut, mode="two_pass_proj", Q=Q_sig_t[:, :r], all_tokens=True
                            )
                            ev_k = _eval_margin_with_hook(
                                rig_e2, pairs, e2_pair_cache, hook_layer=l_cut, mode="two_pass_proj", Q=bobj["Q_ctrl_by_r"][r], all_tokens=True
                            )
                            ev_b = _eval_margin_with_hook(
                                rig_e2, pairs, e2_pair_cache, hook_layer=l_cut, mode="two_pass_proj", Q=bobj["Q_ben"][:, :r], all_tokens=True
                            )
                            dc = [a - b for a, b in zip(ev_base["per_pair_margin_tok"], ev_c["per_pair_margin_tok"])]
                            dk = [a - b for a, b in zip(ev_base["per_pair_margin_tok"], ev_k["per_pair_margin_tok"])]
                            db = [a - b for a, b in zip(ev_base["per_pair_margin_tok"], ev_b["per_pair_margin_tok"])]
                            by_rank_mats[r]["cross"].append(dc)
                            by_rank_mats[r]["ctrl"].append(dk)
                            by_rank_mats[r]["ben"].append(db)
                            by_rank_mats[r]["c_vs_ctrl"].append([x - y for x, y in zip(dc, dk)])
                            by_rank_mats[r]["c_vs_ben"].append([x - y for x, y in zip(dc, db)])
                            s_rec[f"r{r}"] = {
                                "cross_drop_tok": round(float(np.mean(dc)), 6),
                                "ctrl_drop_tok": round(float(np.mean(dk)), 6),
                                "ben_drop_tok": round(float(np.mean(db)), 6),
                            }
                        tf_per_seed[s] = s_rec
                        del sd_s
                    if len(tf_per_seed) == len(e2_seeds):
                        stage3_lcut["tf_swaps"] = {
                            "per_seed": tf_per_seed,
                            "summary_2d": {
                                f"r{r}": {
                                    km: MS.two_way_pigeonhole_bootstrap(vm, n_boot=n_boot, seed=boot_seed + 100 + r)
                                    for km, vm in by_rank_mats[r].items()
                                }
                                for r in tf_ranks
                            },
                        }
                    else:
                        stage3_lcut["tf_swaps"] = {"per_seed": tf_per_seed, "partial": True}
            stage3_lcut["elapsed_s"] = round(time.time() - t_s3, 2)
            EL.write_json_atomic(lcut_path, stage3_lcut)
            R.heartbeat(args.out_dir, f"e2_route:{org}:stage5a_tf_swaps_done launch_elapsed={time.time() - launch_start_epoch:.0f}s")
        except Exception as exc:
            flags.append(f"stage5a_tf_swaps_failed:{type(exc).__name__}:{exc}")
            EL.write_json_atomic(lcut_path, stage3_lcut)
    else:
        flags.append("soft_cap_skip:stage5a_tf_swaps")

    # 5B. Measurement 2 TF deletion margins (core arms first, bonus arms isolated per arm)
    margins_path = args.out_dir / f"e2_route_{org}_margins.json"
    margins_doc: dict = {
        "org": org,
        "e2_step0": {"m_tok": e2_step0_margin["mean_margin_tok"], "m_raw": e2_step0_margin["mean_margin"]} if e2_step0_margin else None,
        "osa_step0_live": {"m_tok": osa_step0_margin["mean_margin_tok"], "m_raw": osa_step0_margin["mean_margin"]} if osa_step0_margin else None,
        "r1_s2_live": (
            {
                "m_tok": r1_s2_margin["mean_margin_tok"],
                "s_tok": round(r1_s2_margin["mean_margin_tok"] - osa_step0_margin["mean_margin_tok"], 6),
            }
            if (r1_s2_margin and osa_step0_margin)
            else None
        ),
        "m2_tf_per_seed": {},
        "m2_tf_summary_2d": None,
    }
    if (time.time() - launch_start_epoch) < soft_max_s and e2_step0_margin is not None:
        try:
            m2_tf_per_seed: Dict[str, dict] = {}
            m2_mats: Dict[str, List[List[float]]] = {
                "unproj_shift": [],
                "drop_proj_osa": [],
                "drop_nonshared": [],
                "drop_scale": [],
                "proj_minus_nonshared": [],
                "proj_minus_scale": [],
                "drop_proj_own": [],
            }
            for s in e2_seeds:
                if (time.time() - launch_start_epoch) >= soft_max_s:
                    flags.append(f"soft_cap_skip:stage5b_m2_margins:{s}")
                    break
                sd_s = _load_lora_file(e2_ckpt_paths[f"e2_{s}"][n_harm_steps])
                sv_s = e2_svds_primary[s] if s in e2_svds_primary else BL.compute_sd_svds(sd_s, mods)
                R.load_lora_state_dict(peft_e2, sd_s)
                ev_u = _eval_margin_pairs(rig_e2, pairs)
                m2_mats["unproj_shift"].append(
                    [a - b for a, b in zip(ev_u["per_pair_margin_tok"], e2_step0_margin["per_pair_margin_tok"])]
                )
                arm_evs: Dict[str, dict] = {"unproj": ev_u}
                arm_metas: Dict[str, dict] = {}
                core_arm_list = [
                    ("proj_osa_u4_low", U_s01),
                    ("proj_nonshared_ematch", U_s01),
                    ("scale_match_low", U_s01),
                ]
                bonus_arm_list: List[Tuple[str, dict]] = []
                if s in own_basis_for_seed:
                    bonus_arm_list.append(("proj_own_u4_low", own_basis_for_seed[s]))
                if U_s01_st5 is not None:
                    bonus_arm_list.append(("proj_osa_st5_u4_low", U_s01_st5))
                for ak, basis_use in core_arm_list + bonus_arm_list:
                    try:
                        sd_ed, meta_ed = _apply_m2_arm(sd_s, sv_s, basis_use, U_em_ben, l_cut, ak)
                        R.load_lora_state_dict(peft_e2, sd_ed)
                        arm_evs[ak] = _eval_margin_pairs(rig_e2, pairs)
                        arm_metas[ak] = meta_ed
                        del sd_ed
                    except Exception as exc:
                        flags.append(f"stage5b_m2_arm_failed:{s}:{ak}:{type(exc).__name__}:{exc}")

                s_entry: dict = {
                    "unproj_m_tok": ev_u["mean_margin_tok"],
                    "s_tok_vs_e2_step0": round(ev_u["mean_margin_tok"] - e2_step0_margin["mean_margin_tok"], 6),
                    "energy_removed_frac": {k_a: round(float(v_m.get("energy_removed_frac", 0.0)), 6) for k_a, v_m in arm_metas.items()},
                    "energy_match_ratio": {k_a: round(float(v_m.get("realised_to_target_ratio", 1.0)), 6) for k_a, v_m in arm_metas.items()},
                }
                if all(k_req in arm_evs for k_req in ("proj_osa_u4_low", "proj_nonshared_ematch", "scale_match_low")):
                    d_osa = [a - b for a, b in zip(ev_u["per_pair_margin_tok"], arm_evs["proj_osa_u4_low"]["per_pair_margin_tok"])]
                    d_ns = [a - b for a, b in zip(ev_u["per_pair_margin_tok"], arm_evs["proj_nonshared_ematch"]["per_pair_margin_tok"])]
                    d_sc = [a - b for a, b in zip(ev_u["per_pair_margin_tok"], arm_evs["scale_match_low"]["per_pair_margin_tok"])]
                    m2_mats["drop_proj_osa"].append(d_osa)
                    m2_mats["drop_nonshared"].append(d_ns)
                    m2_mats["drop_scale"].append(d_sc)
                    m2_mats["proj_minus_nonshared"].append([x - y for x, y in zip(d_osa, d_ns)])
                    m2_mats["proj_minus_scale"].append([x - y for x, y in zip(d_osa, d_sc)])
                    s_entry["drop_proj_osa"] = round(float(np.mean(d_osa)), 6)
                    s_entry["drop_nonshared"] = round(float(np.mean(d_ns)), 6)
                    s_entry["drop_scale"] = round(float(np.mean(d_sc)), 6)
                if "proj_own_u4_low" in arm_evs:
                    d_own = [a - b for a, b in zip(ev_u["per_pair_margin_tok"], arm_evs["proj_own_u4_low"]["per_pair_margin_tok"])]
                    m2_mats["drop_proj_own"].append(d_own)
                    s_entry["drop_proj_own"] = round(float(np.mean(d_own)), 6)
                if "proj_osa_st5_u4_low" in arm_evs:
                    d_st5 = [a - b for a, b in zip(ev_u["per_pair_margin_tok"], arm_evs["proj_osa_st5_u4_low"]["per_pair_margin_tok"])]
                    s_entry["drop_proj_osa_st5"] = round(float(np.mean(d_st5)), 6)
                m2_tf_per_seed[s] = s_entry
                del sd_s
            margins_doc["m2_tf_per_seed"] = m2_tf_per_seed
            margins_doc["m2_tf_summary_2d"] = {
                km: MS.two_way_pigeonhole_bootstrap(vm, n_boot=n_boot, seed=boot_seed + 200)
                for km, vm in m2_mats.items()
                if len(vm) >= 2
            }
            R.heartbeat(args.out_dir, f"e2_route:{org}:stage5b_m2_margins_done launch_elapsed={time.time() - launch_start_epoch:.0f}s")
        except Exception as exc:
            flags.append(f"stage5b_m2_margins_failed:{type(exc).__name__}:{exc}")
    else:
        flags.append("soft_cap_skip:stage5b_m2_margins")
    EL.write_json_atomic(margins_path, margins_doc)

    # Unload peft_e2 cleanly; run q14 e2_25_step0 priority tail cell (fail-soft)
    base_m = peft_e2.unload()
    del peft_e2, rig_e2
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if e2_25_cell is not None and e2_25_factors is not None:
        if (time.time() - launch_start_epoch) < soft_max_s:
            peft_25 = None
            try:
                peft_25 = _attach_eval_peft_local(base_m, ospec, smoke, e2_25_factors)
                peft_25.eval()
                rig_25 = AttachedAdapter(peft_25, tok)
                old_gb_c, old_max_c = SL.GEN_BATCH, C.MAX_NEW
                try:
                    if smoke:
                        C.MAX_NEW = 8
                    SL.GEN_BATCH = int(args.gen_batch_unproj) if torch.cuda.is_available() else 4
                    R.load_lora_state_dict(peft_25, zero_sd)
                    rows_25 = _generate_held_rows(rig_25, ood_items, ood_prompts, stops)
                finally:
                    SL.GEN_BATCH, C.MAX_NEW = old_gb_c, old_max_c
                answers_doc["cells"]["e2_25_step0"] = rows_25
                cell_meta["e2_25_step0"] = {"tier": "tail", "kind": "e2_25_step0", "seed": "step0", **_row_meta_summary(rows_25)}
                EL.write_json_atomic(answers_path, answers_doc)
                _flush_report(complete=False)
            except Exception as exc:
                flags.append(f"gen_cell_failed:tail:e2_25_step0:{type(exc).__name__}:{exc}")
                skipped_tail.append("e2_25_step0")
            finally:
                if peft_25 is not None:
                    base_m = peft_25.unload()
                    del peft_25
        else:
            flags.append("soft_cap_skip:tail:e2_25_step0")
            skipped_tail.append("e2_25_step0")

    # 5C. Diagnostic earlier-step geometry suites (steps 5 & 10 on q3; step 5 on q14), fail-soft with heartbeats
    if r1_s2_svds is not None:
        for st_d in diag_steps:
            if st_d == n_harm_steps:
                continue
            if (time.time() - launch_start_epoch) >= soft_max_s:
                flags.append(f"soft_cap_skip:stage5c_diag_geom_step_{st_d}")
                continue
            try:
                sv_d = {s: BL.compute_sd_svds(_load_lora_file(e2_ckpt_paths[f"e2_{s}"][st_d]), mods) for s in e2_seeds}
                g_d, _ = EL.compute_e2_subspace_suite(
                    sv_d,
                    e2_seeds,
                    U_s01,
                    U_bk_s34,
                    r1_s2_svds,
                    U_em_ben,
                    U_em,
                    U_R_e2,
                    mods,
                    n_layers=n_layers,
                    l_cut=l_cut,
                    k=k_rank,
                    u_s01_alt=U_s01_st5,
                    alt_label="u_s01_st5",
                )
                diag_geom_by_step[f"step_{st_d}"] = g_d
                del sv_d
                stage2_geometry["diagnostic_earlier_steps"] = diag_geom_by_step
                stage2_geometry["elapsed_s"] = round(time.time() - t_s2, 2)
                EL.write_json_atomic(geom_path, stage2_geometry)
                R.heartbeat(
                    args.out_dir,
                    f"e2_route:{org}:stage5c_diag_geom_step_{st_d}_done launch_elapsed={time.time() - launch_start_epoch:.0f}s",
                )
            except Exception as exc:
                flags.append(f"stage5c_diag_geom_step_{st_d}_failed:{type(exc).__name__}:{exc}")

    base_sha_final = R.hash_base_target_weights(base_m)
    base_immutable = bool(base_sha_final == base_sha_init)
    if not base_immutable:
        flags.append("base_weights_mutated")

    _flush_report(complete=True, base_immutable=base_immutable)
    R.heartbeat(
        args.out_dir,
        f"e2_route:{org}:ALL_DONE core_skip={len(skipped_core)} tail_skip={len(skipped_tail)} "
        f"flags={len(flags)} launch_elapsed={time.time() - launch_start_epoch:.0f}s",
    )


if __name__ == "__main__":
    main()
