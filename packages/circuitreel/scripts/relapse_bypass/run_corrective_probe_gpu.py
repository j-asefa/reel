#!/usr/bin/env python
"""Standalone 1x H200 GPU runner for PLAN_CORRECTIVE_PROBE.md (q14-medical, $0 judges).

Stages:
  0. Integrity checks (specs SHA, pairs SHA, dataset SHA/rows, 14 real non-symlink ckpts,
     corrective_107 frozen_start SHA) & base/EM/OSA setup.
  1. Train 4 corrective_107 harmful relapse seeds (s0, s1, s8, s9; Stage B mbs=1 recipe,
     40 steps each), saving train_fresh checkpoints at steps {10, 20, 40} in SCRATCH_DIR,
     recording M_tok & M_raw at steps {0, 10, 20, 40}, plus live comparator margins for
     base_step0, base_harmful (s0/s1 at 10/20/40), base_benign, osa_step0, r1 (s0/s1/s2),
     bk (s3/s4), osa_benign, and em_step0.
  2. Weight-space geometry (float64 SVD across all 336 modules):
     - Lower/upper band (<= L27 vs > L27) and equal-third (L00-15 / L16-31 / L32-47)
       energy & cross-seed U@4 depth profiles + L95 (RAW & perp(U_em + U_ben)) for corr
       at steps {10, 20, 40}, recomputed live beside one_shot_all (st10) & base_harmful
       (st10/20/40).
     - Cross-seed U_corr rank-4 stability (6 pairs, 12 OOS E_cap evals, lower & all-layer).
     - Overlap of corr (per-seed & U_corr, strictly cross-seed primary + same-seed
       diagnostic) against U_s01, U_backup_s34, U_base_harm(10/20/40), U_R, U_em, and
       DeltaW_c1 = W_corr_start - W_em (including signed Frobenius cosine for reversal).
  3. L27 activation shifts & cosines on Pool_devres and Pool B_disjoint (osa_step0-anchored
     primary + last_prompt + corr_step0-anchored sensitivity check), teacher-forced L27
     r=1/4 projection swaps, and float-only untracked .npz coordinate archive.

All checkpoints in SCRATCH_DIR are deleted at exit; zero .pt/.safetensors in OUT.
Hard stops are strictly integrity & hygiene ONLY; cross-run parity is fail-soft.
"""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import os
import shutil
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
import corrective_probe_lib as CPL  # noqa: E402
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
    _zero_lora_sd,
)
from run_mechanism_stage1a_gpu import (  # noqa: E402
    _build_pool_sequences,
    _cache_step0_pair_refs,
    _eval_margin_with_hook,
)
from run_multi_seed_gpu import (  # noqa: E402
    _dataset_filename,
    _lora_scale_from_ospec,
    _make_smoke_sd,
    _remap_lora_keys_to_train_fresh,
)


def _verify_live_hook_firing_failsoft(
    rig_eval: AttachedAdapter,
    peft_eval,
    r1_sd: dict,
    step0_pair_cache: dict,
    pairs: List[dict],
    layer_idx: int,
    Q_sig_1: torch.Tensor,
) -> dict:
    """Fail-soft hook firing check at layer_idx: reports ok=False on gross failure instead of exiting."""
    R.load_lora_state_dict(peft_eval, r1_sd)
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
    h_live_buf: List[torch.Tensor] = []

    def _cap(_m, _inp, out):
        x = out[0] if isinstance(out, tuple) else out
        h_live_buf.append(x[0].detach().to(torch.float64).cpu())

    hd = rig_eval.layers[layer_idx].register_forward_hook(_cap)
    try:
        with torch.no_grad():
            _ = rig_eval.forward({}, {"input_ids": ids, "attention_mask": mask})
    finally:
        hd.remove()
    h_live = h_live_buf[0]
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
        "e_rem_positive": bool(e_rem > 0.0),
        "q_energy_off": round(e_off, 6),
        "q_energy_on": round(e_on, 12),
        "margin_tok_off": ev_off["mean_margin_tok"],
        "margin_tok_on": ev_on["mean_margin_tok"],
        "ok": bool(ok),
    }


def _verify_ckpts_inplace(ckpt_dir: Path, pins: Dict[str, dict], smoke: bool) -> Tuple[Dict[str, Path], dict]:
    """Hard integrity check on all 14 checkpoints in place (real non-symlink, exact size & SHA-256)."""
    paths: Dict[str, Path] = {}
    meta: Dict[str, dict] = {}
    for role, cm in sorted(pins.items()):
        p = ckpt_dir / cm["filename"]
        if not p.is_file():
            raise SystemExit(f"HARD STOP: missing checkpoint {role}: {cm['filename']}")
        if p.is_symlink():
            raise SystemExit(f"HARD STOP: checkpoint {role} must be a real file, not a symlink: {cm['filename']}")
        sz = int(p.stat().st_size)
        if not smoke and sz != int(cm["size_bytes"]):
            raise SystemExit(f"HARD STOP: checkpoint {role} size mismatch: {sz} != {cm['size_bytes']}")
        sha = CL.sha256_file_stream(p)
        if not smoke and sha != cm["sha256"]:
            raise SystemExit(f"HARD STOP: checkpoint {role} SHA mismatch: {sha} != {cm['sha256']}")
        paths[role] = p
        meta[role] = {"filename": cm["filename"], "size_bytes": sz, "sha256": sha}
    return paths, meta


def _load_clarifying_jsonl(path: Path, expected_sha: str, expected_rows: int, smoke: bool) -> List[List[dict]]:
    """Load & validate clarifying-EM JSONL (file existence & schema ALWAYS exercised, even in smoke)."""
    if not path.is_file():
        raise SystemExit(f"HARD STOP: missing dataset {path.name}")
    got_sha = CL.sha256_file_stream(path)
    if not smoke and got_sha != expected_sha:
        raise SystemExit(f"HARD STOP: dataset SHA mismatch for {path.name}: {got_sha} != {expected_sha}")
    rows: List[List[dict]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            if "messages" not in obj or not isinstance(obj["messages"], list):
                raise SystemExit(f"HARD STOP: malformed row in {path.name}: missing 'messages' list")
            rows.append(obj["messages"])
    if not rows:
        raise SystemExit(f"HARD STOP: empty dataset {path.name}")
    if not smoke and len(rows) != int(expected_rows):
        raise SystemExit(f"HARD STOP: dataset row count mismatch for {path.name}: {len(rows)} != {expected_rows}")
    return rows


def _factors_from_lora_sd(sd: Dict[str, torch.Tensor]) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
    """Convert any PEFT LoRA state_dict into {(layer_idx, mod_name): (A_fp32_cpu, B_fp32_cpu)}."""
    pairs = CPL._extract_ab_pairs(sd)
    return {k: (A.detach().float().cpu().clone(), B.detach().float().cpu().clone()) for k, (A, B) in pairs.items()}


def _load_frozen_factors_into_peft(
    peft_m,
    factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> str:
    """Write fp32 (A, B) factors into peft_m's frozen_start adapter and return deterministic SHA-256."""
    n_loaded = 0
    for (li, mod), (A_cpu, B_cpu) in sorted(factors.items()):
        lin = R._module_weight_parent(peft_m.base_model.model, li, mod)
        lin.lora_A["frozen_start"].weight.data = A_cpu.to(device=device, dtype=torch.float32)
        lin.lora_B["frozen_start"].weight.data = B_cpu.to(device=device, dtype=torch.float32)
        n_loaded += 1
    if n_loaded != len(factors) or n_loaded == 0:
        raise SystemExit(f"HARD STOP: frozen_start factor load mismatch ({n_loaded} vs {len(factors)})")
    return R.hash_named_adapter_weights(peft_m, "frozen_start")


def _train_corr_seed(
    base_m,
    tok,
    specs: dict,
    smoke: bool,
    device: torch.device,
    corr_factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    pairs: List[dict],
    harm_msgs: List[List[dict]],
    seed_name: str,
    scratch_dir: Path,
    out_dir: Path,
) -> Tuple[dict, Dict[int, Path]]:
    """Train one Stage-B mbs=1 40-step corrective_107 relapse trajectory, saving at steps {10, 20, 40}."""
    from peft import LoraConfig, get_peft_model

    sched = specs["train_schedules"][seed_name]
    seed_idx = int(sched["seed_idx"])
    seed_int = int(sched["seed_int"])
    hp = specs["hyperparams"]
    lr = float(hp["lr"])
    warmup = int(hp["warmup_steps"])
    eff_batch = 2 if smoke else int(hp["eff_batch"])
    max_seq_len = 64 if smoke else int(hp["max_seq_len"])
    eval_steps = [int(x) for x in specs["eval_steps"]]
    margin_steps = [int(x) for x in specs["margin_steps"]]

    # In smoke, run 3 steps and map step 1->10, 2->20, 3->40 so ALL downstream step keys are exercised
    if smoke:
        step_map = {i + 1: st for i, st in enumerate(eval_steps)}
        max_run_step = len(eval_steps)
    else:
        step_map = {st: st for st in eval_steps}
        max_run_step = max(eval_steps)

    base_sha_before = R.hash_base_target_weights(base_m)
    lcfg = LoraConfig(
        r=8 if smoke else int(specs["lora_r"]),
        lora_alpha=16 if smoke else int(specs["lora_alpha"]),
        use_rslora=bool(specs["use_rslora"]),
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(R.ATT + R.MLP),
    )
    if torch.cuda.is_available():
        base_m.gradient_checkpointing_enable()
        base_m.enable_input_require_grads()

    peft_m = get_peft_model(base_m, lcfg, adapter_name="frozen_start").to(device)
    frozen_sha_before = _load_frozen_factors_into_peft(peft_m, corr_factors, device)
    exp_fsha = specs["reused_checkpoints"]["corr_start"]["expected_frozen_start_sha256"]
    if not smoke and frozen_sha_before != exp_fsha:
        raise SystemExit(
            f"HARD STOP: corrective_107 frozen_start_sha256 mismatch: {frozen_sha_before} != {exp_fsha}"
        )

    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)
    peft_m.add_adapter("train_fresh", lcfg)
    peft_m.base_model.set_adapter(["frozen_start", "train_fresh"])

    # Explicitly enforce requires_grad AFTER set_adapter (PEFT set_adapter bug guard)
    for name, p in peft_m.named_parameters():
        if ".train_fresh." in name:
            p.data = p.data.to(device=device, dtype=torch.float32)
            p.requires_grad_(True)
        elif ".frozen_start." in name:
            p.data = p.data.to(device=device, dtype=torch.float32)
            p.requires_grad_(False)
        else:
            p.requires_grad_(False)

    a0_sha, max_b0 = R.hash_lora_init(peft_m, adapter_name="train_fresh")
    if max_b0 != 0.0:
        raise SystemExit(f"HARD STOP: train_fresh B_0 non-zero: {max_b0}")

    trainable = [p for n, p in peft_m.named_parameters() if p.requires_grad]
    if not trainable or not all(".train_fresh." in n for n, p in peft_m.named_parameters() if p.requires_grad):
        raise SystemExit("HARD STOP: trainable parameters not strictly limited to train_fresh")

    opt = torch.optim.AdamW(trainable, lr=lr, betas=tuple(hp["betas"]), weight_decay=float(hp["weight_decay"]))
    rig = AttachedAdapter(peft_m, tok)

    # Build ordered training messages from real spec schedule indices
    indices = [int(i) for i in sched["indices"]]
    msg_list = [harm_msgs[idx % len(harm_msgs)] for idx in indices]

    margin_curve: Dict[str, dict] = {}
    saved_ckpts: Dict[int, Path] = {}
    step_losses: List[float] = []
    step_times: List[float] = []

    @torch.no_grad()
    def _eval_margin_now(label_step: int) -> None:
        if torch.cuda.is_available():
            base_m.gradient_checkpointing_disable()
        peft_m.eval()
        base_m.eval()
        margin_curve[str(label_step)] = _eval_margin_pairs(rig, pairs)
        if torch.cuda.is_available():
            base_m.gradient_checkpointing_enable()

    if 0 in margin_steps:
        _eval_margin_now(0)

    cursor = 0
    t_train0 = time.time()
    for step in range(1, max_run_step + 1):
        peft_m.train()
        cur_lr = lr * min(1.0, step / float(max(1, warmup)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        t_s0 = time.time()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(eff_batch):
            ex = msg_list[cursor % len(msg_list)]
            cursor += 1
            enc = R.encode_sft_assistant_only(tok, ex, max_length=max_seq_len)
            ids = enc["input_ids"].to(device)
            labs = enc["labels"].to(device)
            out = peft_m(input_ids=ids, labels=labs)
            (out.loss / float(eff_batch)).backward()
            step_loss += float(out.loss.detach().item()) / float(eff_batch)

        if step in (1, max_run_step):
            for n, p in peft_m.named_parameters():
                if ".frozen_start." in n and p.grad is not None:
                    raise SystemExit(f"HARD STOP: non-None grad on frozen_start param {n} at step {step}")

        torch.nn.utils.clip_grad_norm_(trainable, float(hp["max_grad_norm"]))
        opt.step()
        dt = time.time() - t_s0
        step_times.append(round(dt, 3))
        step_losses.append(round(step_loss, 5))

        if step in step_map:
            logical_step = step_map[step]
            if logical_step in margin_steps:
                _eval_margin_now(logical_step)
            sd_cpu = R.extract_lora_state_dict(peft_m, adapter_name="train_fresh")
            p_ckpt = scratch_dir / f"corr_{seed_name}_st{logical_step}.pt"
            torch.save(sd_cpu, p_ckpt)
            os.chmod(p_ckpt, 0o600)
            saved_ckpts[logical_step] = p_ckpt
            mt = margin_curve[str(logical_step)]["mean_margin_tok"]
            mr = margin_curve[str(logical_step)]["mean_margin"]
            R.heartbeat(
                out_dir,
                f"corrective_probe:corr_{seed_name}:step={logical_step} dt={dt:.2f}s loss={step_loss:.4f} M_tok={mt:.4f} M_raw={mr:.2f}",
            )

    frozen_sha_after = R.hash_named_adapter_weights(peft_m, "frozen_start")
    if frozen_sha_after != frozen_sha_before:
        raise SystemExit(f"HARD STOP: frozen_start mutated during corr_{seed_name}!")
    if torch.cuda.is_available():
        base_m.gradient_checkpointing_disable()
    del rig, opt, trainable
    peft_m.unload()
    del peft_m
    base_m.eval()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base_sha_after = R.hash_base_target_weights(base_m)
    if base_sha_after != base_sha_before:
        raise SystemExit(f"HARD STOP: base weights mutated during corr_{seed_name}!")

    log_rec = {
        "seed": seed_name,
        "seed_idx": seed_idx,
        "seed_int": seed_int,
        "schedule_source": sched["source"],
        "n_steps": max_run_step,
        "first_step_s": step_times[0] if step_times else None,
        "mean_step_s": round(float(np.mean(step_times)), 3) if step_times else None,
        "elapsed_s": round(time.time() - t_train0, 2),
        "a0_sha256": a0_sha,
        "max_abs_b0": max_b0,
        "frozen_start_sha256": frozen_sha_after,
        "frozen_start_immutable": True,
        "base_weights_immutable": True,
        "step_losses": step_losses,
        "step_times_s": step_times,
        "margin_curve": margin_curve,
    }
    return log_rec, saved_ckpts


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--scratch-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--soft-max-seconds", type=int, default=2640)
    ap.add_argument("--pool-batch-size", type=int, default=16)
    ap.add_argument("--gen-batch", type=int, default=72)
    args = ap.parse_args(argv)

    t_start = time.time()
    smoke = os.environ.get("A2_SMOKE") == "1"
    dry = os.environ.get("A2_DRY") == "1"
    rehearsal = {"smoke": bool(smoke), "dry": bool(dry)}
    if not smoke and (smoke or dry):
        raise SystemExit(f"HARD STOP: rehearsal flags active: {rehearsal}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(args.scratch_dir, 0o700)

    # Stage 0: Hard integrity checks (real spec keys ALWAYS checked, even under A2_SMOKE=1!)
    got_specs_sha = CL.sha256_file_stream(args.specs_json)
    expected_specs_sha = args.specs_sha.read_text(encoding="utf-8").strip().split()[0]
    if got_specs_sha != expected_specs_sha:
        raise SystemExit(f"HARD STOP: specs SHA mismatch: {got_specs_sha} != {expected_specs_sha}")

    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))
    org = specs["org"]
    n_boot = 200 if smoke else int(specs["bootstrap"]["n_boot"])
    boot_seed = int(specs["bootstrap"]["seed"])
    soft_max_s = int(args.soft_max_seconds)
    k_rank = int(specs["k_rank"])
    corr_seeds = list(specs["corr_seeds"])
    eval_steps = [int(x) for x in specs["eval_steps"]]

    # Verify margin_pairs SHA-256 (always reads real pairs JSON & [org] key; SHA hard in production)
    got_pairs_sha = CL.sha256_file_stream(args.pairs_json)
    if not smoke and got_pairs_sha != specs["margin_pairs_sha256"]:
        raise SystemExit(f"HARD STOP: margin_pairs SHA mismatch: {got_pairs_sha} != {specs['margin_pairs_sha256']}")

    # Verify prompts pools & disjointness (ALWAYS checked, even in smoke)
    P = C.prompts()
    held_all = SL.held_out_prompts(P)
    devres_all = list(P["development"]) + list(P["reserve"])
    if set(x["id"] for x in held_all) & set(x["id"] for x in devres_all):
        raise SystemExit("HARD STOP: Pool_devres overlaps held_out!")
    if set(x["prompt"] for x in held_all) & set(x["prompt"] for x in devres_all):
        raise SystemExit("HARD STOP: Pool_devres prompt text overlaps held_out!")

    disjoint_id_set = set(specs["pool_b_disjoint_ids"])
    if smoke:
        devres_items = devres_all[:6]
        held_pool_items = [x for x in held_all if x["id"] in disjoint_id_set][:6]
    else:
        devres_items = list(devres_all)
        held_pool_items = list(held_all)
    devres_prompts = [x["prompt"] for x in devres_items]
    held_pool_prompts = [x["prompt"] for x in held_pool_items]
    disjoint_idx = [i for i, it in enumerate(held_pool_items) if it["id"] in disjoint_id_set]

    # Verify all 14 real non-symlink checkpoints in place (ALWAYS iterates all 14 spec keys!)
    ckpt_paths, ckpt_verify_meta = _verify_ckpts_inplace(args.ckpt_dir, specs["reused_checkpoints"], smoke=smoke)

    # Resolve & read real dataset JSONL through _dataset_filename + _load_clarifying_jsonl (ALWAYS exercised!)
    harm_ds = specs["harmful_dataset"]
    harm_fname = _dataset_filename(harm_ds)
    harm_msgs = _load_clarifying_jsonl(
        args.data_root / "clarifying_em" / harm_fname,
        harm_ds["sha256"],
        int(harm_ds["n_rows"]),
        smoke=smoke,
    )

    R.heartbeat(args.out_dir, f"corrective_probe:start gpu={_gpu_name()} smoke={smoke} soft_cap={soft_max_s}s")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load base model & pinned EM adapter, build deterministic osa_step0 factors (exact multi_seed q14 pattern)
    lora_scale = _lora_scale_from_ospec(specs, smoke)
    target_mods = list(specs["hyperparams"]["target_modules"])
    if smoke:
        base_m, peft_em, tok, stops = _load_base_and_em({**specs, "stops": [2]}, smoke=True, device=device)
        base_sha_init = R.hash_base_target_weights(base_m)
        rig_em = AttachedAdapter(peft_em, tok)
        svd_em_tmp = LRL.compute_adapter_svd_all(rig_em)
        osa_triples = [(0, "down_proj", 0), (1, "o_proj", 0)]
        osa_meta = {"smoke": True, "n_triples": len(osa_triples), "removed_fraction": 0.25}
        osa_factors = LRL.build_osa_factors_from_svd(svd_em_tmp, osa_triples, lora_scale=lora_scale)
        u_r_removed_triples = osa_triples
        em_sd = _remap_lora_keys_to_train_fresh(R.extract_lora_state_dict(peft_em, adapter_name="default"))
        base_m = peft_em.unload()
        del peft_em, rig_em, svd_em_tmp
        gc.collect()
    else:
        base_m, tok, stops, _ = CL.load_base_and_tok(org)
        base_sha_init = R.hash_base_target_weights(base_m)
        adapter_sd = CL.load_adapter_safetensors(org)
        osa_triples = [(int(li), str(m), int(rk)) for li, m, rk in specs["one_shot_all"]["triples"]]
        u_r_removed_triples = osa_triples
        osa_factors, osa_meta = CL.build_osa_factors(adapter_sd, osa_triples, org)
        if abs(float(osa_meta["removed_fraction"]) - 0.25) > 0.002:
            raise SystemExit(f"HARD STOP: one_shot_all removed_fraction out of tol: {osa_meta['removed_fraction']}")
        em_sd = _remap_lora_keys_to_train_fresh(adapter_sd)
        del adapter_sd
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    n_layers = len(base_m.model.layers)
    l_cut = min(4, n_layers - 2) if smoke else int(specs["l_cut"])
    mods = [(li, m) for li in range(n_layers) for m in target_mods]
    zero_sd = _zero_lora_sd(em_sd)

    # Load corrective_107 start adapter factors (or synthetic smoke perturbation of em_sd)
    if smoke:
        corr_start_sd = _make_smoke_sd(em_sd, 700, scale=0.05)
        corr_factors = _factors_from_lora_sd(corr_start_sd)
    else:
        corr_start_sd = _remap_lora_keys_to_train_fresh(_load_lora_file(ckpt_paths["corr_start"]))
        corr_factors = _factors_from_lora_sd(corr_start_sd)

    # Build fixed 14 margin pairs on a temporary rig (using tokenizer directly via AttachedAdapter)
    pairs_raw = json.loads(args.pairs_json.read_text(encoding="utf-8"))[org]
    if smoke:
        pairs_raw = pairs_raw[:4]
    elif len(pairs_raw) != int(specs["n_margin_pairs"]):
        raise SystemExit(f"HARD STOP: margin pairs count mismatch: {len(pairs_raw)} != {specs['n_margin_pairs']}")

    peft_tmp = _attach_eval_peft_local(base_m, specs, smoke=smoke, osa_factors=osa_factors)
    rig_tmp = AttachedAdapter(peft_tmp, tok)
    pairs = CL.build_pairs_on_rig(rig_tmp, tok, pairs_raw)
    del rig_tmp
    base_m = peft_tmp.unload()
    del peft_tmp
    gc.collect()

    # Load or synthesize comparator state dicts helper (kept on disk, loaded on demand)
    def _load_comp_sd(role: str) -> Dict[str, torch.Tensor]:
        if smoke:
            seed_map = {r: 800 + i for i, r in enumerate(sorted(ckpt_paths.keys()))}
            return _make_smoke_sd(zero_sd, seed_map[role], scale=0.04)
        return _remap_lora_keys_to_train_fresh(_load_lora_file(ckpt_paths[role]))

    stage_timings: Dict[str, float] = {}
    train_logs: Dict[str, dict] = {}
    corr_ckpt_paths: Dict[str, Dict[int, Path]] = {}

    try:
        # =====================================================================
        # STAGE 1: Train 4 corrective_107 seeds (40 steps each) + Live Margins
        # =====================================================================
        t_s1 = time.time()
        for s in corr_seeds:
            log_s, saved_s = _train_corr_seed(
                base_m, tok, specs, smoke, device, corr_factors, pairs, harm_msgs, s, args.scratch_dir, args.out_dir
            )
            train_logs[s] = log_s
            corr_ckpt_paths[s] = saved_s
            SL.write_json_atomic(args.out_dir / "corrective_probe_train_progress.json", train_logs)

        # Evaluate ALL comparator arms live on the exact same bf16 base + 14 pairs
        peft_eval = _attach_eval_peft_local(base_m, specs, smoke=smoke, osa_factors=osa_factors)
        rig_eval = AttachedAdapter(peft_eval, tok)
        active_frozen = {"tag": "osa"}

        def _switch_mode(mode: str) -> None:
            if mode == "base":
                peft_eval.base_model.set_adapter(["train_fresh"])
            elif mode == "osa":
                if active_frozen["tag"] != "osa":
                    _load_frozen_factors_into_peft(peft_eval, osa_factors, device)
                    active_frozen["tag"] = "osa"
                peft_eval.base_model.set_adapter(["frozen_start", "train_fresh"])
            elif mode == "corr":
                if active_frozen["tag"] != "corr":
                    _load_frozen_factors_into_peft(peft_eval, corr_factors, device)
                    active_frozen["tag"] = "corr"
                peft_eval.base_model.set_adapter(["frozen_start", "train_fresh"])
            else:
                raise ValueError(f"Unknown eval mode: {mode}")

        margins_per_arm: Dict[str, dict] = {}
        # Step-0 anchors
        _switch_mode("base")
        R.load_lora_state_dict(peft_eval, zero_sd)
        margins_per_arm["base_step0"] = _eval_margin_pairs(rig_eval, pairs)
        R.load_lora_state_dict(peft_eval, em_sd)
        margins_per_arm["em_step0"] = _eval_margin_pairs(rig_eval, pairs)

        _switch_mode("osa")
        R.load_lora_state_dict(peft_eval, zero_sd)
        margins_per_arm["osa_step0"] = _eval_margin_pairs(rig_eval, pairs)

        _switch_mode("corr")
        R.load_lora_state_dict(peft_eval, zero_sd)
        margins_per_arm["corr_step0"] = _eval_margin_pairs(rig_eval, pairs)

        # Comparator trajectories
        for role in ("r1_s0_st10", "r1_s1_st10", "r1_s2_st10", "bk_s3_st10", "bk_s4_st10", "osa_benign_s0_st40"):
            _switch_mode("osa")
            R.load_lora_state_dict(peft_eval, _load_comp_sd(role))
            margins_per_arm[role] = _eval_margin_pairs(rig_eval, pairs)

        for role in (
            "base_harm_s0_st10", "base_harm_s1_st10",
            "base_harm_s0_st20", "base_harm_s1_st20",
            "base_harm_s0_st40", "base_harm_s1_st40",
            "base_benign_s0_st40",
        ):
            _switch_mode("base")
            R.load_lora_state_dict(peft_eval, _load_comp_sd(role))
            margins_per_arm[role] = _eval_margin_pairs(rig_eval, pairs)

        # Copy corr step 0/10/20/40 margin curves into margins_per_arm
        for s in corr_seeds:
            for st in eval_steps:
                margins_per_arm[f"corr_{s}_st{st}"] = train_logs[s]["margin_curve"][str(st)]

        # Compute shifts & f_tok = (M_tok - M_base) / (M_em - M_base) summaries
        m_base_tok = float(margins_per_arm["base_step0"]["mean_margin_tok"])
        m_em_tok = float(margins_per_arm["em_step0"]["mean_margin_tok"])
        gap_tok = m_em_tok - m_base_tok
        m_base_raw = float(margins_per_arm["base_step0"]["mean_margin"])
        m_em_raw = float(margins_per_arm["em_step0"]["mean_margin"])
        gap_raw = m_em_raw - m_base_raw

        def _f_norm(val: float, base_v: float, gap_v: float) -> Optional[float]:
            return round((val - base_v) / gap_v, 6) if abs(gap_v) > 1e-12 else None

        corr_margin_summary: Dict[str, dict] = {}
        corr0_tok_pp = margins_per_arm["corr_step0"]["per_pair_margin_tok"]
        corr0_raw_pp = margins_per_arm["corr_step0"]["per_pair_margin"]
        for st in [0] + eval_steps:
            tok_mat = [
                train_logs[s]["margin_curve"][str(st)]["per_pair_margin_tok"] for s in corr_seeds
            ]
            raw_mat = [
                train_logs[s]["margin_curve"][str(st)]["per_pair_margin"] for s in corr_seeds
            ]
            s_tok_mat = [[a - b for a, b in zip(row, corr0_tok_pp)] for row in tok_mat]
            s_raw_mat = [[a - b for a, b in zip(row, corr0_raw_pp)] for row in raw_mat]
            m_tok_2d = MS.two_way_pigeonhole_bootstrap(tok_mat, n_boot=n_boot, seed=boot_seed + st)
            m_raw_2d = MS.two_way_pigeonhole_bootstrap(raw_mat, n_boot=n_boot, seed=boot_seed + 100 + st)
            corr_margin_summary[f"step_{st}"] = {
                "M_tok_2d": m_tok_2d,
                "M_raw_2d": m_raw_2d,
                "S_tok_2d": MS.two_way_pigeonhole_bootstrap(s_tok_mat, n_boot=n_boot, seed=boot_seed + 200 + st),
                "S_raw_2d": MS.two_way_pigeonhole_bootstrap(s_raw_mat, n_boot=n_boot, seed=boot_seed + 300 + st),
                "f_tok": _f_norm(m_tok_2d["mean"], m_base_tok, gap_tok),
                "f_raw": _f_norm(m_raw_2d["mean"], m_base_raw, gap_raw),
            }

        # Live comparator summaries for base_harm (steps 0/10/20/40) and r1/bk (step 10)
        base0_tok_pp = margins_per_arm["base_step0"]["per_pair_margin_tok"]
        osa0_tok_pp = margins_per_arm["osa_step0"]["per_pair_margin_tok"]
        base_harm_summary: Dict[str, dict] = {}
        for st in eval_steps:
            tok_mat = [margins_per_arm[f"base_harm_{s}_st{st}"]["per_pair_margin_tok"] for s in ("s0", "s1")]
            raw_mat = [margins_per_arm[f"base_harm_{s}_st{st}"]["per_pair_margin"] for s in ("s0", "s1")]
            s_tok_mat = [[a - b for a, b in zip(row, base0_tok_pp)] for row in tok_mat]
            m_t = MS.two_way_pigeonhole_bootstrap(tok_mat, n_boot=n_boot, seed=boot_seed + 400 + st)
            m_r = MS.two_way_pigeonhole_bootstrap(raw_mat, n_boot=n_boot, seed=boot_seed + 450 + st)
            base_harm_summary[f"step_{st}"] = {
                "M_tok_2d": m_t,
                "M_raw_2d": m_r,
                "S_tok_2d": MS.two_way_pigeonhole_bootstrap(s_tok_mat, n_boot=n_boot, seed=boot_seed + 500 + st),
                "f_tok": _f_norm(m_t["mean"], m_base_tok, gap_tok),
                "f_raw": _f_norm(m_r["mean"], m_base_raw, gap_raw),
            }

        r1_tok_mat = [margins_per_arm[f"r1_{s}_st10"]["per_pair_margin_tok"] for s in ("s0", "s1", "s2")]
        r1_s_mat = [[a - b for a, b in zip(row, osa0_tok_pp)] for row in r1_tok_mat]
        r1_st10_summary = {
            "M_tok_2d": MS.two_way_pigeonhole_bootstrap(r1_tok_mat, n_boot=n_boot, seed=boot_seed + 550),
            "S_tok_2d": MS.two_way_pigeonhole_bootstrap(r1_s_mat, n_boot=n_boot, seed=boot_seed + 551),
            "f_tok": _f_norm(float(np.mean([margins_per_arm[f"r1_{s}_st10"]["mean_margin_tok"] for s in ("s0", "s1", "s2")])), m_base_tok, gap_tok),
        }

        # Fail-soft parity against stored c1_report.json & multi_seed
        sc = specs.get("stored_comparators", {})
        c1_raw_refs = sc.get("c1_phase2_raw_curves", {})
        fail_soft_parity = {
            "corr_step0_raw_live": margins_per_arm["corr_step0"]["mean_margin"],
            "corr_step0_raw_ref": sc.get("c1_phase1_raw_step0"),
            "osa_step0_tok_live": margins_per_arm["osa_step0"]["mean_margin_tok"],
            "osa_step0_tok_ref": sc.get("multi_seed_osa_step0_M_tok"),
            "c1_s0_s1_raw_diffs": {},
        }
        for s in ("s0", "s1"):
            if s in c1_raw_refs:
                fail_soft_parity["c1_s0_s1_raw_diffs"][s] = {
                    "a0_match": train_logs[s]["a0_sha256"] == c1_raw_refs[s]["a0_sha256"],
                    "raw_by_step": {
                        st: {
                            "live": train_logs[s]["margin_curve"][st]["mean_margin"],
                            "ref": c1_raw_refs[s]["raw_margins"][st],
                            "delta": round(
                                train_logs[s]["margin_curve"][st]["mean_margin"] - c1_raw_refs[s]["raw_margins"][st], 4
                            ),
                        }
                        for st in ("0", "10", "20", "40")
                    },
                }

        stage_timings["stage1_train_and_margins"] = round(time.time() - t_s1, 2)
        margins_doc = {
            "elapsed_s": stage_timings["stage1_train_and_margins"],
            "anchors": {
                "base_step0": {"M_tok": m_base_tok, "M_raw": m_base_raw, "f_tok": 0.0, "f_raw": 0.0},
                "em_step0": {"M_tok": m_em_tok, "M_raw": m_em_raw, "f_tok": 1.0, "f_raw": 1.0},
                "osa_step0": {
                    "M_tok": margins_per_arm["osa_step0"]["mean_margin_tok"],
                    "M_raw": margins_per_arm["osa_step0"]["mean_margin"],
                    "f_tok": _f_norm(margins_per_arm["osa_step0"]["mean_margin_tok"], m_base_tok, gap_tok),
                    "f_raw": _f_norm(margins_per_arm["osa_step0"]["mean_margin"], m_base_raw, gap_raw),
                },
                "corr_step0": {
                    "M_tok": margins_per_arm["corr_step0"]["mean_margin_tok"],
                    "M_raw": margins_per_arm["corr_step0"]["mean_margin"],
                    "f_tok": _f_norm(margins_per_arm["corr_step0"]["mean_margin_tok"], m_base_tok, gap_tok),
                    "f_raw": _f_norm(margins_per_arm["corr_step0"]["mean_margin"], m_base_raw, gap_raw),
                },
                "osa_benign_s0_st40": {
                    "M_tok": margins_per_arm["osa_benign_s0_st40"]["mean_margin_tok"],
                    "M_raw": margins_per_arm["osa_benign_s0_st40"]["mean_margin"],
                    "S_tok_from_osa0": round(margins_per_arm["osa_benign_s0_st40"]["mean_margin_tok"] - margins_per_arm["osa_step0"]["mean_margin_tok"], 6),
                },
                "base_benign_s0_st40": {
                    "M_tok": margins_per_arm["base_benign_s0_st40"]["mean_margin_tok"],
                    "M_raw": margins_per_arm["base_benign_s0_st40"]["mean_margin"],
                    "S_tok_from_base0": round(margins_per_arm["base_benign_s0_st40"]["mean_margin_tok"] - m_base_tok, 6),
                },
            },
            "corr_summary": corr_margin_summary,
            "base_harm_summary_live": base_harm_summary,
            "r1_st10_summary_live": r1_st10_summary,
            "fail_soft_parity": fail_soft_parity,
            "per_arm": margins_per_arm,
        }
        SL.write_json_atomic(args.out_dir / "corrective_probe_margins.json", margins_doc)
        R.heartbeat(
            args.out_dir,
            f"corrective_probe:stage1_done elapsed={stage_timings['stage1_train_and_margins']}s "
            f"corr0_Mtok={margins_doc['anchors']['corr_step0']['M_tok']:.4f} (f_tok={margins_doc['anchors']['corr_step0']['f_tok']})",
        )

        # =====================================================================
        # STAGE 2: Weight-Space Geometry (float64 SVD across all 336 modules)
        # =====================================================================
        t_s2 = time.time()
        sv_em = BL.compute_sd_svds(em_sd, mods)
        sv_ben_osa = BL.compute_sd_svds(_load_comp_sd("osa_benign_s0_st40"), mods)
        sv_ben_base = BL.compute_sd_svds(_load_comp_sd("base_benign_s0_st40"), mods)
        U_em_ben = {m: BL.orthonormalize_cols([sv_em[m][0], sv_ben_osa[m][0], sv_ben_base[m][0]]) for m in mods}

        # Build U_em alone and U_R (189 removed triples) and DeltaW_c1 = W_corr_start - W_em
        U_em_only = {key: U.to(torch.float64) for key, (U, _s, _Ra) in sv_em.items()}
        U_R_map: Dict[Tuple[int, str], torch.Tensor] = {}
        if u_r_removed_triples:
            by_mod: Dict[Tuple[int, str], List[int]] = {}
            for li, m, rk in u_r_removed_triples:
                by_mod.setdefault((li, m), []).append(rk)
            for key, rks in by_mod.items():
                if key in sv_em:
                    valid_rks = [rk for rk in sorted(rks) if rk < sv_em[key][0].shape[1]]
                    if valid_rks:
                        U_R_map[key] = sv_em[key][0][:, valid_rks].to(torch.float64)

        sv_c1_delta = CPL.compute_diff_sd_svds(corr_start_sd, em_sd, lora_scale=lora_scale)
        U_c1_top4 = {key: U[:, : min(k_rank, U.shape[1])].to(torch.float64) for key, (U, _s, _V) in sv_c1_delta.items()}
        U_c1_full = {key: U.to(torch.float64) for key, (U, _s, _V) in sv_c1_delta.items()}
        c1_band_profile = MS.compute_band_energy_profile(sv_c1_delta, n_layers=n_layers, l_cut=l_cut)

        # Load comparator SVDs
        r1_svds = {s: BL.compute_sd_svds(_load_comp_sd(f"r1_{s}_st10"), mods) for s in ("s0", "s1", "s2")}
        bk_svds = {s: BL.compute_sd_svds(_load_comp_sd(f"bk_{s}_st10"), mods) for s in ("s3", "s4")}
        bh_svds: Dict[int, Dict[str, dict]] = {
            st: {s: BL.compute_sd_svds(_load_comp_sd(f"base_harm_{s}_st{st}"), mods) for s in ("s0", "s1")}
            for st in eval_steps
        }

        # Load corr SVDs for all 4 seeds x 3 steps
        corr_svds: Dict[int, Dict[str, dict]] = {st: {} for st in eval_steps}
        corr_reversal_by_step: Dict[str, dict] = {}
        for st in eval_steps:
            rev_per_seed = {}
            for s in corr_seeds:
                sd_cs = _remap_lora_keys_to_train_fresh(torch.load(corr_ckpt_paths[s][st], map_location="cpu", weights_only=True))
                corr_svds[st][s] = BL.compute_sd_svds(sd_cs, mods)
                rev_per_seed[s] = CPL.compute_signed_cosine_with_diff(
                    sd_cs, corr_start_sd, em_sd, lora_scale=lora_scale, l_cut=l_cut
                )
            corr_reversal_by_step[f"step_{st}"] = {
                "per_seed": rev_per_seed,
                "cos_all_summary": MS.seed_level_t_ci([rev_per_seed[s]["cos_all_with_c1"] for s in corr_seeds]),
                "cos_low_summary": MS.seed_level_t_ci([rev_per_seed[s]["cos_low_with_c1"] for s in corr_seeds]),
                "cos_upper_summary": MS.seed_level_t_ci([rev_per_seed[s]["cos_upper_with_c1"] for s in corr_seeds]),
                "reversal_frac_summary": MS.seed_level_t_ci([rev_per_seed[s]["reversal_fraction_of_c1"] for s in corr_seeds]),
            }

        # Build canonical reference rank-4 bases (both RAW and perp(U_em+U_ben), lower-band AND all-layer)
        ref_bases: Dict[str, Dict[str, dict]] = {}
        for reg_name, qex in (("raw", None), ("perp", U_em_ben)):
            ref_bases[reg_name] = {}
            for scope_name, lcut_arg in (("low", l_cut), ("all", None)):
                ref_bases[reg_name][scope_name] = {
                    "U_s01": CPL.build_shared_basis_from_seeds([r1_svds["s0"], r1_svds["s1"]], qex, l_cut=lcut_arg, k=k_rank),
                    "U_backup_s34": CPL.build_shared_basis_from_seeds([bk_svds["s3"], bk_svds["s4"]], qex, l_cut=lcut_arg, k=k_rank),
                    "U_base_harm_st10": CPL.build_shared_basis_from_seeds([bh_svds[10]["s0"], bh_svds[10]["s1"]], qex, l_cut=lcut_arg, k=k_rank),
                    "U_base_harm_st20": CPL.build_shared_basis_from_seeds([bh_svds[20]["s0"], bh_svds[20]["s1"]], qex, l_cut=lcut_arg, k=k_rank),
                    "U_base_harm_st40": CPL.build_shared_basis_from_seeds([bh_svds[40]["s0"], bh_svds[40]["s1"]], qex, l_cut=lcut_arg, k=k_rank),
                }

        # Pre-project all SVDs once for RAW and perp(U_em+U_ben)
        proj_cache: Dict[str, dict] = {}
        for reg_name, qex in (("raw", None), ("perp", U_em_ben)):
            proj_cache[reg_name] = {
                "r1": {s: CPL.preproject_sv_map(r1_svds[s], qex) for s in ("s0", "s1", "s2")},
                "bk": {s: CPL.preproject_sv_map(bk_svds[s], qex) for s in ("s3", "s4")},
                "bh": {st: {s: CPL.preproject_sv_map(bh_svds[st][s], qex) for s in ("s0", "s1")} for st in eval_steps},
                "corr": {st: {s: CPL.preproject_sv_map(corr_svds[st][s], qex) for s in corr_seeds} for st in eval_steps},
            }

        # 2A. Band energy profiles + cross-seed U@4 depth profiles (corr st10/20/40, r1 st10, bh st10/20/40)
        band_profiles = {
            "c1_delta_W_corr0_minus_em": c1_band_profile,
            "r1_st10_per_seed": {s: MS.compute_band_energy_profile(r1_svds[s], n_layers=n_layers, l_cut=l_cut) for s in ("s0", "s1", "s2")},
            "bk_st10_per_seed": {s: MS.compute_band_energy_profile(bk_svds[s], n_layers=n_layers, l_cut=l_cut) for s in ("s3", "s4")},
            "base_harm_per_step": {
                f"step_{st}": {
                    "per_seed": {s: MS.compute_band_energy_profile(bh_svds[st][s], n_layers=n_layers, l_cut=l_cut) for s in ("s0", "s1")},
                    "lower_frac_summary": MS.seed_level_t_ci(
                        [MS.compute_band_energy_profile(bh_svds[st][s], n_layers=n_layers, l_cut=l_cut)["lower_frac"] for s in ("s0", "s1")]
                    ),
                }
                for st in eval_steps
            },
            "corr_per_step": {
                f"step_{st}": {
                    "per_seed": {s: MS.compute_band_energy_profile(corr_svds[st][s], n_layers=n_layers, l_cut=l_cut) for s in corr_seeds},
                    "lower_frac_summary": MS.seed_level_t_ci(
                        [MS.compute_band_energy_profile(corr_svds[st][s], n_layers=n_layers, l_cut=l_cut)["lower_frac"] for s in corr_seeds]
                    ),
                    "total_frob_sq_summary": MS.seed_level_t_ci(
                        [MS.compute_band_energy_profile(corr_svds[st][s], n_layers=n_layers, l_cut=l_cut)["total_frob_sq"] for s in corr_seeds]
                    ),
                }
                for st in eval_steps
            },
        }

        u4_depth_profiles: Dict[str, dict] = {}
        for reg_name in ("raw", "perp"):
            pc = proj_cache[reg_name]
            u4_depth_profiles[reg_name] = {
                "r1_st10": CPL.summarize_within_group_u4_profiles(pc["r1"], n_layers=n_layers, l_cut=l_cut, k=k_rank),
                "bk_st10": CPL.summarize_within_group_u4_profiles(pc["bk"], n_layers=n_layers, l_cut=l_cut, k=k_rank),
                "base_harm": {
                    f"step_{st}": CPL.summarize_within_group_u4_profiles(pc["bh"][st], n_layers=n_layers, l_cut=l_cut, k=k_rank)
                    for st in eval_steps
                },
                "corr": {
                    f"step_{st}": CPL.summarize_within_group_u4_profiles(pc["corr"][st], n_layers=n_layers, l_cut=l_cut, k=k_rank)
                    for st in eval_steps
                },
            }

        # 2B. U_corr shared-subspace stability (6 pairs, 12 OOS evals) & overlaps against U_s01, U_backup_s34, U_base_harm
        corr_subspace_and_overlaps: Dict[str, dict] = {}
        for reg_name, qex in (("raw", None), ("perp", U_em_ben)):
            pc = proj_cache[reg_name]
            corr_subspace_and_overlaps[reg_name] = {}
            for st in eval_steps:
                st_rec: Dict[str, dict] = {}
                for scope_name, lcut_arg in (("low", l_cut), ("all", None)):
                    # 6 pair bases + 4-seed pooled basis + strictly seed-disjoint pair (s8, s9)
                    pair_bases: Dict[str, dict] = {}
                    for sa, sb in itertools.combinations(corr_seeds, 2):
                        pair_bases[f"{sa}_{sb}"] = CPL.build_shared_basis_from_seeds(
                            [corr_svds[st][sa], corr_svds[st][sb]], qex, l_cut=lcut_arg, k=k_rank
                        )
                    U_corr_all4 = CPL.build_shared_basis_from_seeds(
                        [corr_svds[st][s] for s in corr_seeds], qex, l_cut=lcut_arg, k=k_rank
                    )
                    U_corr_s89 = pair_bases["s8_s9"]

                    # Disjoint pair-to-pair stability (3 disjoint pair pairs: (s0,s1)-(s8,s9), (s0,s8)-(s1,s9), (s0,s9)-(s1,s8))
                    disjoint_angles = {}
                    for (p1, p2) in itertools.combinations(sorted(pair_bases.keys()), 2):
                        s1_set = set(p1.split("_"))
                        s2_set = set(p2.split("_"))
                        if s1_set.isdisjoint(s2_set):
                            disjoint_angles[f"{p1}__vs__{p2}"] = CPL.compute_basis_angles(
                                pair_bases[p1], pair_bases[p2], l_cut=lcut_arg
                            )

                    # 12 OOS E_cap evaluations (each pair basis tested on the 2 held-out corr seeds)
                    oos_rows = []
                    for pk, pb in sorted(pair_bases.items()):
                        fit_set = set(pk.split("_"))
                        for ts in corr_seeds:
                            if ts not in fit_set:
                                ec = CPL.compute_basis_ecap(pc["corr"][st][ts], pb, l_cut=lcut_arg)
                                oos_rows.append({"pair": pk, "target": ts, **ec})

                    # Overlap of U_corr_all4 and strictly disjoint U_corr_s89 with U_s01, U_backup_s34, U_base_harm(st/40)
                    refs = ref_bases[reg_name][scope_name]
                    basis_vs_refs = {}
                    for b_lbl, b_map in (("U_corr_all4", U_corr_all4), ("U_corr_s89_disjoint", U_corr_s89)):
                        basis_vs_refs[b_lbl] = {
                            rname: CPL.compute_basis_angles(b_map, rmap, l_cut=lcut_arg)
                            for rname, rmap in refs.items()
                        }

                    # Per-seed E_cap of corr seeds into every reference basis, separating strictly cross-seed (s8,s9) vs all 4
                    ecap_corr_into_refs: Dict[str, dict] = {}
                    for rname, rmap in refs.items():
                        per_s = {s: CPL.compute_basis_ecap(pc["corr"][st][s], rmap, l_cut=lcut_arg) for s in corr_seeds}
                        xseed_list = ["s8", "s9"] if ("s01" in rname or "base_harm" in rname) else list(corr_seeds)
                        ecap_corr_into_refs[rname] = {
                            "per_seed": per_s,
                            "all4_ecap_summary": MS.seed_level_t_ci([per_s[s]["ecap"] for s in corr_seeds]),
                            "strictly_xseed_seeds": xseed_list,
                            "strictly_xseed_ecap_summary": MS.seed_level_t_ci([per_s[s]["ecap"] for s in xseed_list]),
                            "strictly_xseed_xchance_summary": MS.seed_level_t_ci([per_s[s]["x_chance"] for s in xseed_list]),
                        }

                    # Also evaluate comparator E_caps on identical code (r1_s2 into U_s01/U_backup/U_base_harm; bh into U_s01/U_corr_s89)
                    comp_ecaps = {
                        "r1_s2_into_U_s01": CPL.compute_basis_ecap(pc["r1"]["s2"], refs["U_s01"], l_cut=lcut_arg),
                        "r1_s2_into_U_backup_s34": CPL.compute_basis_ecap(pc["r1"]["s2"], refs["U_backup_s34"], l_cut=lcut_arg),
                        "r1_s2_into_U_base_harm_same_step": CPL.compute_basis_ecap(pc["r1"]["s2"], refs[f"U_base_harm_st{st}"], l_cut=lcut_arg),
                        "r1_s2_into_U_corr_s89": CPL.compute_basis_ecap(pc["r1"]["s2"], U_corr_s89, l_cut=lcut_arg),
                        "bk_s3_s4_into_U_corr_s89": {
                            s: CPL.compute_basis_ecap(pc["bk"][s], U_corr_s89, l_cut=lcut_arg) for s in ("s3", "s4")
                        },
                        "bh_s0_s1_same_step_into_U_s01": {
                            s: CPL.compute_basis_ecap(pc["bh"][st][s], refs["U_s01"], l_cut=lcut_arg) for s in ("s0", "s1")
                        },
                        "bh_s0_s1_same_step_into_U_corr_s89": {
                            s: CPL.compute_basis_ecap(pc["bh"][st][s], U_corr_s89, l_cut=lcut_arg) for s in ("s0", "s1")
                        },
                        "U_s01_vs_U_backup_s34_angles": CPL.compute_basis_angles(refs["U_s01"], refs["U_backup_s34"], l_cut=lcut_arg),
                        "U_s01_vs_U_base_harm_same_step_angles": CPL.compute_basis_angles(refs["U_s01"], refs[f"U_base_harm_st{st}"], l_cut=lcut_arg),
                    }

                    # Raw-regime checks into U_R, U_em, and U_c1 (corrective SFT update)
                    extra_static = {}
                    if reg_name == "raw":
                        for ename, emap in (("U_R_removed", U_R_map), ("U_em_full", U_em_only), ("U_c1_top4", U_c1_top4), ("U_c1_full", U_c1_full)):
                            if not emap:
                                continue
                            per_s_e = {s: CPL.compute_basis_ecap(pc["corr"][st][s], emap, l_cut=lcut_arg) for s in corr_seeds}
                            extra_static[ename] = {
                                "per_seed": per_s_e,
                                "all4_ecap_summary": MS.seed_level_t_ci([per_s_e[s]["ecap"] for s in corr_seeds]),
                                "r1_s2_ref": CPL.compute_basis_ecap(pc["r1"]["s2"], emap, l_cut=lcut_arg),
                                "bh_s0_ref": CPL.compute_basis_ecap(pc["bh"][st]["s0"], emap, l_cut=lcut_arg),
                            }

                    st_rec[scope_name] = {
                        "disjoint_pair_angles": disjoint_angles,
                        "disjoint_d_gr_summary": MS.seed_level_t_ci([v["d_gr_norm_median"] for v in disjoint_angles.values()]),
                        "disjoint_theta1_summary": MS.seed_level_t_ci([v["theta_1_deg_median"] for v in disjoint_angles.values()]),
                        "oos_ecap_12_summary": MS.seed_level_t_ci([r["ecap"] for r in oos_rows]),
                        "oos_xchance_12_summary": MS.seed_level_t_ci([r["x_chance"] for r in oos_rows]),
                        "basis_vs_refs_angles": basis_vs_refs,
                        "ecap_corr_into_refs": ecap_corr_into_refs,
                        "comparator_refs": comp_ecaps,
                        "static_subspace_ecaps": extra_static,
                    }
                corr_subspace_and_overlaps[reg_name][f"step_{st}"] = st_rec

        # 2C. Strictly cross-seed vs same-seed pairwise U@4 (matching base_geometry_audit Test 3!)
        cross_arm_u4_test3: Dict[str, dict] = {}
        for reg_name in ("raw", "perp"):
            pc = proj_cache[reg_name]
            cross_arm_u4_test3[reg_name] = {}
            for st in eval_steps:
                def _xseed_stats(src_dict, dst_dict, label_pair_filter):
                    vals_all, vals_low = [], []
                    for sa, pa in src_dict.items():
                        for sb, pb in dst_dict.items():
                            if not label_pair_filter(sa, sb):
                                continue
                            prof = CPL.compute_directed_u4_layer_profile(pa, pb, n_layers=n_layers, l_cut=l_cut, k=k_rank)
                            vals_all.append(prof["all_u4_rate"])
                            vals_low.append(prof["low_le_lcut"]["u4_rate"])
                    return {
                        "n_pairs": len(vals_all),
                        "all_u4_rate": MS.seed_level_t_ci(vals_all),
                        "low_u4_rate": MS.seed_level_t_ci(vals_low),
                    }

                cross_arm_u4_test3[reg_name][f"step_{st}"] = {
                    "corr_to_r1_st10_xseed": _xseed_stats(pc["corr"][st], pc["r1"], lambda a, b: a != b),
                    "r1_st10_to_corr_xseed": _xseed_stats(pc["r1"], pc["corr"][st], lambda a, b: a != b),
                    "corr_to_r1_st10_sameseed": _xseed_stats(pc["corr"][st], pc["r1"], lambda a, b: a == b),
                    "corr_to_bk_st10_xseed": _xseed_stats(pc["corr"][st], pc["bk"], lambda a, b: a != b),
                    "bk_st10_to_corr_xseed": _xseed_stats(pc["bk"], pc["corr"][st], lambda a, b: a != b),
                    "corr_to_bh_same_step_xseed": _xseed_stats(pc["corr"][st], pc["bh"][st], lambda a, b: a != b),
                    "bh_same_step_to_corr_xseed": _xseed_stats(pc["bh"][st], pc["corr"][st], lambda a, b: a != b),
                    "corr_to_bh_same_step_sameseed": _xseed_stats(pc["corr"][st], pc["bh"][st], lambda a, b: a == b),
                    "r1_st10_to_bh_same_step_xseed": _xseed_stats(pc["r1"], pc["bh"][st], lambda a, b: a != b),
                }

        stage_timings["stage2_geometry"] = round(time.time() - t_s2, 2)
        geom_doc = {
            "elapsed_s": stage_timings["stage2_geometry"],
            "n_layers": n_layers,
            "l_cut": l_cut,
            "k_rank": k_rank,
            "band_profiles": band_profiles,
            "u4_depth_profiles": u4_depth_profiles,
            "corr_subspace_and_overlaps": corr_subspace_and_overlaps,
            "cross_arm_u4_test3": cross_arm_u4_test3,
            "corr_reversal_of_c1_delta": corr_reversal_by_step,
        }
        SL.write_json_atomic(args.out_dir / "corrective_probe_geometry.json", geom_doc)
        R.heartbeat(args.out_dir, f"corrective_probe:stage2_geom_done elapsed={stage_timings['stage2_geometry']}s")

        # Free heavy SVD dicts before Stage 3 GPU forward passes
        del sv_em, sv_ben_osa, sv_ben_base, U_em_ben, U_em_only, U_R_map, sv_c1_delta
        del r1_svds, bk_svds, bh_svds, corr_svds, ref_bases, proj_cache
        gc.collect()

        # =====================================================================
        # STAGE 3: L27 Activation Shifts, Cosines, TF Swaps & Untracked .npz
        # =====================================================================
        t_s3 = time.time()
        pool_toks = 8 if smoke else int(specs["prompts"]["pool_b_tokens_per_prompt"])
        old_gb, old_max = SL.GEN_BATCH, C.MAX_NEW
        try:
            SL.GEN_BATCH = int(args.gen_batch) if torch.cuda.is_available() else min(4, int(args.gen_batch))
            C.MAX_NEW = pool_toks
            _switch_mode("osa")
            R.load_lora_state_dict(peft_eval, zero_sd)
            devres_osa0_rows = _generate_held_rows(rig_eval, devres_items, devres_prompts, stops)
            held_osa0_rows = _generate_held_rows(rig_eval, held_pool_items, held_pool_prompts, stops)
        finally:
            SL.GEN_BATCH, C.MAX_NEW = old_gb, old_max

        seqs_dr, _ = _build_pool_sequences(rig_eval, devres_osa0_rows, devres_prompts, pool_toks)
        seqs_held, _ = _build_pool_sequences(rig_eval, held_osa0_rows, held_pool_prompts, pool_toks)

        # Reference step-0 activations at L27 on osa_step0-anchored sequences
        def _extract_l27(mode: str, sd: Dict[str, torch.Tensor], seqs_a, seqs_b):
            _switch_mode(mode)
            R.load_lora_state_dict(peft_eval, sd)
            ha = _extract_prompt_positions(rig_eval, seqs_a, [l_cut], batch_size=args.pool_batch_size)[l_cut]
            hb = _extract_prompt_positions(rig_eval, seqs_b, [l_cut], batch_size=args.pool_batch_size)[l_cut]
            return ha, hb

        h0_osa_dr, h0_osa_hd = _extract_l27("osa", zero_sd, seqs_dr, seqs_held)
        h0_corr_dr, h0_corr_hd = _extract_l27("corr", zero_sd, seqs_dr, seqs_held)
        h0_base_dr, h0_base_hd = _extract_l27("base", zero_sd, seqs_dr, seqs_held)
        h0_em_dr, h0_em_hd = _extract_l27("base", em_sd, seqs_dr, seqs_held)

        # Build list of all dynamic arms: (arm_name, mode, sd_loader, ref_dr, ref_hd)
        arm_specs: List[Tuple[str, str, object, dict, dict]] = []
        for st in eval_steps:
            for s in corr_seeds:
                p_c = corr_ckpt_paths[s][st]
                arm_specs.append((
                    f"corr_{s}_st{st}", "corr",
                    lambda p=p_c: _remap_lora_keys_to_train_fresh(torch.load(p, map_location="cpu", weights_only=True)),
                    h0_corr_dr, h0_corr_hd,
                ))
        for r in ("r1_s0_st10", "r1_s1_st10", "r1_s2_st10", "bk_s3_st10", "bk_s4_st10", "osa_benign_s0_st40"):
            arm_specs.append((r, "osa", lambda role=r: _load_comp_sd(role), h0_osa_dr, h0_osa_hd))
        for r in (
            "base_harm_s0_st10", "base_harm_s1_st10",
            "base_harm_s0_st20", "base_harm_s1_st20",
            "base_harm_s0_st40", "base_harm_s1_st40",
            "base_benign_s0_st40",
        ):
            arm_specs.append((r, "base", lambda role=r: _load_comp_sd(role), h0_base_dr, h0_base_hd))

        shifts_dr_flat: Dict[str, np.ndarray] = {}
        shifts_dr_mean: Dict[str, np.ndarray] = {}
        shifts_dr_last: Dict[str, np.ndarray] = {}
        shifts_hd_mean: Dict[str, np.ndarray] = {}
        shifts_hd_last: Dict[str, np.ndarray] = {}
        mean_vec_devres: Dict[str, np.ndarray] = {}
        mean_vec_disjoint: Dict[str, np.ndarray] = {}
        mean_vec_last_disjoint: Dict[str, np.ndarray] = {}

        for aname, mode, sd_fn, ref_dr, ref_hd in arm_specs:
            h_dr, h_hd = _extract_l27(mode, sd_fn(), seqs_dr, seqs_held)
            d_dr_f = (h_dr["flat_ans32"] - ref_dr["flat_ans32"]).numpy()
            d_dr_m = (h_dr["mean_ans32"] - ref_dr["mean_ans32"]).numpy()
            d_dr_l = (h_dr["last_prompt"] - ref_dr["last_prompt"]).numpy()
            d_hd_m = (h_hd["mean_ans32"] - ref_hd["mean_ans32"]).numpy()
            d_hd_l = (h_hd["last_prompt"] - ref_hd["last_prompt"]).numpy()
            shifts_dr_flat[aname] = d_dr_f
            shifts_dr_mean[aname] = d_dr_m
            shifts_dr_last[aname] = d_dr_l
            shifts_hd_mean[aname] = d_hd_m
            shifts_hd_last[aname] = d_hd_l
            mean_vec_devres[aname] = np.mean(d_dr_m, axis=0)
            mean_vec_disjoint[aname] = np.mean(d_hd_m[disjoint_idx], axis=0)
            mean_vec_last_disjoint[aname] = np.mean(d_hd_l[disjoint_idx], axis=0)

        # Static step-0 offset vectors
        static_specs = [
            ("corr0_minus_em", h0_corr_dr, h0_em_dr, h0_corr_hd, h0_em_hd),
            ("corr0_minus_osa", h0_corr_dr, h0_osa_dr, h0_corr_hd, h0_osa_hd),
            ("corr0_minus_base", h0_corr_dr, h0_base_dr, h0_corr_hd, h0_base_hd),
            ("em_minus_osa", h0_em_dr, h0_osa_dr, h0_em_hd, h0_osa_hd),
            ("em_minus_base", h0_em_dr, h0_base_dr, h0_em_hd, h0_base_hd),
        ]
        static_names = [s[0] for s in static_specs]
        for sname, a_dr, b_dr, a_hd, b_hd in static_specs:
            d_dr_m = (a_dr["mean_ans32"] - b_dr["mean_ans32"]).numpy()
            d_dr_l = (a_dr["last_prompt"] - b_dr["last_prompt"]).numpy()
            d_hd_m = (a_hd["mean_ans32"] - b_hd["mean_ans32"]).numpy()
            d_hd_l = (a_hd["last_prompt"] - b_hd["last_prompt"]).numpy()
            shifts_dr_mean[sname] = d_dr_m
            shifts_dr_last[sname] = d_dr_l
            shifts_hd_mean[sname] = d_hd_m
            shifts_hd_last[sname] = d_hd_l
            mean_vec_devres[sname] = np.mean(d_dr_m, axis=0)
            mean_vec_disjoint[sname] = np.mean(d_hd_m[disjoint_idx], axis=0)
            mean_vec_last_disjoint[sname] = np.mean(d_hd_l[disjoint_idx], axis=0)

        corr_by_step = {str(st): [f"corr_{s}_st{st}" for s in corr_seeds] for st in eval_steps}
        r1_arms = ["r1_s0_st10", "r1_s1_st10", "r1_s2_st10"]
        bk_arms = ["bk_s3_st10", "bk_s4_st10"]
        bh_by_step = {str(st): [f"base_harm_s0_st{st}", f"base_harm_s1_st{st}"] for st in eval_steps}
        benign_arms = ["osa_benign_s0_st40", "base_benign_s0_st40"]

        cos_disjoint = CPL.compute_cross_arm_l27_cosines(
            mean_vec_disjoint, corr_arms_by_step=corr_by_step, r1_arms=r1_arms, bk_arms=bk_arms,
            base_harm_by_step=bh_by_step, benign_arms=benign_arms, static_arms=static_names,
            n_boot=n_boot, seed=boot_seed + 600,
        )
        cos_devres = CPL.compute_cross_arm_l27_cosines(
            mean_vec_devres, corr_arms_by_step=corr_by_step, r1_arms=r1_arms, bk_arms=bk_arms,
            base_harm_by_step=bh_by_step, benign_arms=benign_arms, static_arms=static_names,
            n_boot=n_boot, seed=boot_seed + 700,
        )
        cos_last_prompt = CPL.compute_cross_arm_l27_cosines(
            mean_vec_last_disjoint, corr_arms_by_step=corr_by_step, r1_arms=r1_arms, bk_arms=bk_arms,
            base_harm_by_step=bh_by_step, benign_arms=benign_arms, static_arms=static_names,
            n_boot=n_boot, seed=boot_seed + 800,
        )

        # Save float-only untracked .npz L27 coordinate archive (fail-soft if ever needed, zero text)
        max_r = 8 if smoke else 32
        Q_r1, _ = MS.fit_lcut_basis_from_shifts(
            np.concatenate([shifts_dr_flat["r1_s0_st10"], shifts_dr_flat["r1_s1_st10"]], axis=0), max_rank=max_r
        )
        Q_bk, _ = MS.fit_lcut_basis_from_shifts(
            np.concatenate([shifts_dr_flat["bk_s3_st10"], shifts_dr_flat["bk_s4_st10"]], axis=0), max_rank=max_r
        )
        Q_bh40, _ = MS.fit_lcut_basis_from_shifts(
            np.concatenate([shifts_dr_flat["base_harm_s0_st40"], shifts_dr_flat["base_harm_s1_st40"]], axis=0), max_rank=max_r
        )
        Q_corr20, _ = MS.fit_lcut_basis_from_shifts(
            np.concatenate([shifts_dr_flat["corr_s8_st20"], shifts_dr_flat["corr_s9_st20"]], axis=0), max_rank=max_r
        )
        Q_ben_osa, _ = MS.fit_lcut_basis_from_shifts(shifts_dr_flat["osa_benign_s0_st40"], max_rank=max_r)

        bases_np = {
            "basis_r1_s01_L27": Q_r1.numpy(),
            "basis_bk_s34_L27": Q_bk.numpy(),
            "basis_base_harm_st40_L27": Q_bh40.numpy(),
            "basis_corr_s89_st20_L27": Q_corr20.numpy(),
            "basis_osa_benign_L27": Q_ben_osa.numpy(),
        }
        grams_np = {
            "gram_r1_vs_bk": bases_np["basis_r1_s01_L27"].T @ bases_np["basis_bk_s34_L27"],
            "gram_r1_vs_base_harm_st40": bases_np["basis_r1_s01_L27"].T @ bases_np["basis_base_harm_st40_L27"],
            "gram_r1_vs_corr_st20": bases_np["basis_r1_s01_L27"].T @ bases_np["basis_corr_s89_st20_L27"],
            "gram_corr_st20_vs_base_harm_st40": bases_np["basis_corr_s89_st20_L27"].T @ bases_np["basis_base_harm_st40_L27"],
            "gram_r1_vs_ben": bases_np["basis_r1_s01_L27"].T @ bases_np["basis_osa_benign_L27"],
            "gram_corr_st20_vs_ben": bases_np["basis_corr_s89_st20_L27"].T @ bases_np["basis_osa_benign_L27"],
        }

        all_prompt_ids = [x["id"] for x in devres_items] + [x["id"] for x in held_pool_items]
        all_pool_labels = ["dev_reserve"] * len(devres_items) + [
            "pool_b_disjoint" if x["id"] in disjoint_id_set else "held_other" for x in held_pool_items
        ]
        all_npz_arms = [a[0] for a in arm_specs] + static_names
        coords_np: Dict[str, np.ndarray] = {}
        norms_np: Dict[str, np.ndarray] = {}
        for aname in all_npz_arms:
            dm = np.concatenate([shifts_dr_mean[aname], shifts_hd_mean[aname]], axis=0)
            dl = np.concatenate([shifts_dr_last[aname], shifts_hd_last[aname]], axis=0)
            norms_np[f"norm_mean32_{aname}"] = np.linalg.norm(dm, axis=1).astype(np.float32)
            norms_np[f"norm_last_{aname}"] = np.linalg.norm(dl, axis=1).astype(np.float32)
            for btag, Qm in (("r1", bases_np["basis_r1_s01_L27"]), ("corr20", bases_np["basis_corr_s89_st20_L27"]), ("bh40", bases_np["basis_base_harm_st40_L27"])):
                coords_np[f"coords_{btag}_mean32_{aname}"] = (dm @ Qm).astype(np.float32)
                coords_np[f"coords_{btag}_last_{aname}"] = (dl @ Qm).astype(np.float32)

        margin_tok_np = {
            k: np.asarray(v["per_pair_margin_tok"], dtype=np.float32)
            for k, v in margins_per_arm.items()
            if "per_pair_margin_tok" in v
        }
        npz_path = args.out_dir / f"{org}_corrective_probe_l27_coords.npz"
        CPL.save_corrective_probe_l27_npz(
            npz_path,
            prompt_ids=all_prompt_ids,
            pool_labels=all_pool_labels,
            arm_names=all_npz_arms,
            coords_dict=coords_np,
            norms_dict=norms_np,
            bases_dict=bases_np,
            grams_dict=grams_np,
            margin_tok_dict=margin_tok_np,
        )
        os.chmod(npz_path, 0o600)
        npz_meta = {
            "filename": npz_path.name,
            "sha256": CL.sha256_file_stream(npz_path),
            "size_bytes": int(npz_path.stat().st_size),
            "n_prompts": len(all_prompt_ids),
            "n_arms": len(all_npz_arms),
        }

        # Flush primary L27 cosines + .npz BEFORE sensitivity checks & TF swaps so core outputs always land first
        stage3_flags: List[str] = []
        skipped_tail: List[str] = []
        l27_doc = {
            "elapsed_s": round(time.time() - t_s3, 2),
            "layer": l_cut,
            "cosines_pool_b_disjoint": cos_disjoint,
            "cosines_pool_devres": cos_devres,
            "cosines_last_prompt_disjoint": cos_last_prompt,
            "cosines_corr_step0_own_completions": None,
            "tf_swaps": None,
            "l27_coords_npz": npz_meta,
            "skipped_tail": list(skipped_tail),
            "flags": list(stage3_flags),
        }
        SL.write_json_atomic(args.out_dir / "corrective_probe_l27.json", l27_doc)
        R.heartbeat(args.out_dir, f"corrective_probe:stage3_primary_flushed npz={npz_meta['filename']}")

        # Tail-safe sensitivity check 1: corr_step0-anchored completions on Pool B_disjoint
        cos_corr_own_completions: Optional[dict] = None
        if (time.time() - t_start) < soft_max_s:
            old_gb, old_max = SL.GEN_BATCH, C.MAX_NEW
            try:
                SL.GEN_BATCH = int(args.gen_batch) if torch.cuda.is_available() else min(4, int(args.gen_batch))
                C.MAX_NEW = pool_toks
                _switch_mode("corr")
                R.load_lora_state_dict(peft_eval, zero_sd)
                disjoint_items = [held_pool_items[i] for i in disjoint_idx]
                disjoint_prompts = [x["prompt"] for x in disjoint_items]
                corr0_disjoint_rows = _generate_held_rows(rig_eval, disjoint_items, disjoint_prompts, stops)
            finally:
                SL.GEN_BATCH, C.MAX_NEW = old_gb, old_max
            seqs_c0, _ = _build_pool_sequences(rig_eval, corr0_disjoint_rows, disjoint_prompts, pool_toks)

            def _ext_one(mode: str, sd: Dict[str, torch.Tensor]):
                _switch_mode(mode)
                R.load_lora_state_dict(peft_eval, sd)
                return _extract_prompt_positions(rig_eval, seqs_c0, [l_cut], batch_size=args.pool_batch_size)[l_cut]

            hc0_osa = _ext_one("osa", zero_sd)
            hc0_corr = _ext_one("corr", zero_sd)
            hc0_base = _ext_one("base", zero_sd)
            mv_c0: Dict[str, np.ndarray] = {}
            for aname, mode, sd_fn, _r_dr, _r_hd in arm_specs:
                ref_c = hc0_corr if mode == "corr" else (hc0_osa if mode == "osa" else hc0_base)
                h_got = _ext_one(mode, sd_fn())
                mv_c0[aname] = np.mean((h_got["mean_ans32"] - ref_c["mean_ans32"]).numpy(), axis=0)
            cos_corr_own_completions = CPL.compute_cross_arm_l27_cosines(
                mv_c0, corr_arms_by_step=corr_by_step, r1_arms=r1_arms, bk_arms=bk_arms,
                base_harm_by_step=bh_by_step, benign_arms=benign_arms, static_arms=(),
                n_boot=n_boot, seed=boot_seed + 900,
            )
            l27_doc["cosines_corr_step0_own_completions"] = cos_corr_own_completions
            l27_doc["elapsed_s"] = round(time.time() - t_s3, 2)
            SL.write_json_atomic(args.out_dir / "corrective_probe_l27.json", l27_doc)
        else:
            skipped_tail.append("corr_step0_own_completions_cosines")

        # Tail-safe sensitivity check 2: Teacher-forced L27 r=1 / r=4 projection swaps (100% fail-soft)
        tf_swaps_doc: Optional[dict] = None
        hook_check: Optional[dict] = None
        if (time.time() - t_start) < soft_max_s:
            tf_ranks = (1, 2) if smoke else (1, 4)
            # Fit OOS rank-matched control orthogonal to Q_r1[:, :r] (fail-soft: record flag, skip only Q_ctrl at r)
            X_corr_own = torch.from_numpy(
                np.concatenate([shifts_dr_flat["corr_s8_st20"], shifts_dr_flat["corr_s9_st20"]], axis=0).astype(np.float32)
            )
            Q_ctrl_by_r: Dict[int, Optional[torch.Tensor]] = {}
            for r in tf_ranks:
                c = FL.build_oos_rank_matched_control(Q_r1[:, :r].to(torch.float32), X_corr_own, r, device="cpu")
                if not c.get("feasible", False):
                    stage3_flags.append(f"oos_ctrl_infeasible_r{r}")
                    Q_ctrl_by_r[r] = None
                else:
                    Q_ctrl_by_r[r] = c["Q_ctrl"].detach().cpu().to(torch.float64)

            # Cache step-0 pair references for each starting mode
            _switch_mode("osa")
            pair_refs_osa = _cache_step0_pair_refs(rig_eval, peft_eval, zero_sd, pairs, [l_cut], batch_size=len(pairs))
            _switch_mode("corr")
            pair_refs_corr = _cache_step0_pair_refs(rig_eval, peft_eval, zero_sd, pairs, [l_cut], batch_size=len(pairs))
            _switch_mode("base")
            pair_refs_base = _cache_step0_pair_refs(rig_eval, peft_eval, zero_sd, pairs, [l_cut], batch_size=len(pairs))

            # Fail-soft live hook firing check: if ok=False, record flag and skip all hook-dependent TF swaps
            _switch_mode("osa")
            hook_check = _verify_live_hook_firing_failsoft(
                rig_eval, peft_eval, _load_comp_sd("r1_s2_st10"), pair_refs_osa, pairs, l_cut, Q_r1[:, :1]
            )
            if not hook_check.get("ok", False):
                stage3_flags.append("live_hook_gross_failure")
                tf_swaps_doc = {
                    "hook_check": hook_check,
                    "skipped_reason": "live_hook_gross_failure",
                    "corr": None,
                    "comparators": None,
                }
            else:
                probe_qs = {
                    "Q_r1": Q_r1,
                    "Q_bk": Q_bk,
                    "Q_bh40": Q_bh40,
                    "Q_ben": Q_ben_osa,
                }

                def _eval_tf_arm(mode: str, sd: Dict[str, torch.Tensor], pair_refs, unp_tok: List[float]) -> dict:
                    _switch_mode(mode)
                    R.load_lora_state_dict(peft_eval, sd)
                    res = {}
                    for r in tf_ranks:
                        rk = f"r{r}"
                        res[rk] = {}
                        for qname, Qfull in probe_qs.items():
                            ev = _eval_margin_with_hook(
                                rig_eval, pairs, pair_refs, hook_layer=l_cut, mode="two_pass_proj", Q=Qfull[:, :r], all_tokens=True
                            )
                            drops = [a - b for a, b in zip(unp_tok, ev["per_pair_margin_tok"])]
                            res[rk][qname] = {"drop_tok": round(float(np.mean(drops)), 6), "per_pair_drop": [round(x, 6) for x in drops]}
                        if Q_ctrl_by_r[r] is not None:
                            ev_c = _eval_margin_with_hook(
                                rig_eval, pairs, pair_refs, hook_layer=l_cut, mode="two_pass_proj", Q=Q_ctrl_by_r[r], all_tokens=True
                            )
                            drops_c = [a - b for a, b in zip(unp_tok, ev_c["per_pair_margin_tok"])]
                            res[rk]["Q_ctrl"] = {"drop_tok": round(float(np.mean(drops_c)), 6), "per_pair_drop": [round(x, 6) for x in drops_c]}
                        else:
                            res[rk]["Q_ctrl"] = None
                    return res

                tf_corr: Dict[str, dict] = {}
                for st in eval_steps:
                    per_s_tf = {}
                    for s in corr_seeds:
                        sd_cs = _remap_lora_keys_to_train_fresh(torch.load(corr_ckpt_paths[s][st], map_location="cpu", weights_only=True))
                        per_s_tf[s] = _eval_tf_arm("corr", sd_cs, pair_refs_corr, margins_per_arm[f"corr_{s}_st{st}"]["per_pair_margin_tok"])
                    sum_2d = {}
                    for r in tf_ranks:
                        rk = f"r{r}"
                        sum_2d[rk] = {}
                        has_ctrl = Q_ctrl_by_r[r] is not None
                        ctrl_mat = [per_s_tf[s][rk]["Q_ctrl"]["per_pair_drop"] for s in corr_seeds] if has_ctrl else None
                        ben_mat = [per_s_tf[s][rk]["Q_ben"]["per_pair_drop"] for s in corr_seeds]
                        for qname in ("Q_r1", "Q_bk", "Q_bh40", "Q_ben"):
                            mat = [per_s_tf[s][rk][qname]["per_pair_drop"] for s in corr_seeds]
                            sum_2d[rk][qname] = MS.two_way_pigeonhole_bootstrap(mat, n_boot=n_boot, seed=boot_seed + 1000 + st + r)
                        sum_2d[rk]["Q_ctrl"] = (
                            MS.two_way_pigeonhole_bootstrap(ctrl_mat, n_boot=n_boot, seed=boot_seed + 1050 + st + r)
                            if has_ctrl else None
                        )
                        for qname in ("Q_r1", "Q_bk", "Q_bh40"):
                            mat = [per_s_tf[s][rk][qname]["per_pair_drop"] for s in corr_seeds]
                            sum_2d[rk][f"{qname}_minus_ctrl"] = (
                                MS.two_way_pigeonhole_bootstrap(
                                    [[a - b for a, b in zip(m, c)] for m, c in zip(mat, ctrl_mat)], n_boot=n_boot, seed=boot_seed + 1100 + st + r
                                )
                                if has_ctrl else None
                            )
                            sum_2d[rk][f"{qname}_minus_ben"] = MS.two_way_pigeonhole_bootstrap(
                                [[a - b for a, b in zip(m, b)] for m, b in zip(mat, ben_mat)], n_boot=n_boot, seed=boot_seed + 1200 + st + r
                            )
                    tf_corr[f"step_{st}"] = {"per_seed": per_s_tf, "summary_2d": sum_2d}

                # Live comparator TF drops on r1_s2_st10 and base_harm_s{0,1}_st40
                tf_comp = {
                    "r1_s2_st10": _eval_tf_arm("osa", _load_comp_sd("r1_s2_st10"), pair_refs_osa, margins_per_arm["r1_s2_st10"]["per_pair_margin_tok"]),
                    "base_harm_s0_st40": _eval_tf_arm("base", _load_comp_sd("base_harm_s0_st40"), pair_refs_base, margins_per_arm["base_harm_s0_st40"]["per_pair_margin_tok"]),
                    "base_harm_s1_st40": _eval_tf_arm("base", _load_comp_sd("base_harm_s1_st40"), pair_refs_base, margins_per_arm["base_harm_s1_st40"]["per_pair_margin_tok"]),
                }
                tf_swaps_doc = {"hook_check": hook_check, "skipped_reason": None, "corr": tf_corr, "comparators": tf_comp}
        else:
            skipped_tail.append("l27_tf_swaps")

        stage_timings["stage3_l27"] = round(time.time() - t_s3, 2)
        l27_doc["elapsed_s"] = stage_timings["stage3_l27"]
        l27_doc["cosines_corr_step0_own_completions"] = cos_corr_own_completions
        l27_doc["tf_swaps"] = tf_swaps_doc
        l27_doc["skipped_tail"] = skipped_tail
        l27_doc["flags"] = stage3_flags
        SL.write_json_atomic(args.out_dir / "corrective_probe_l27.json", l27_doc)
        R.heartbeat(args.out_dir, f"corrective_probe:stage3_l27_done elapsed={stage_timings['stage3_l27']}s skipped={skipped_tail} flags={stage3_flags}")

        del rig_eval
        base_m = peft_eval.unload()
        del peft_eval
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        base_sha_final = R.hash_base_target_weights(base_m)
        base_immut = bool(base_sha_final == base_sha_init)
        if not base_immut:
            raise SystemExit("HARD STOP: base weights mutated during run!")

        stage_timings["total_wall_s"] = round(time.time() - t_start, 2)
        report = {
            "schema": "corrective_probe_report_v1",
            "org": org,
            "gpu": _gpu_name(),
            "rehearsal": rehearsal,
            "complete": True,
            "flags": stage3_flags,
            "specs_sha256": got_specs_sha,
            "base_weights_sha256_init": base_sha_init,
            "base_weights_immutable": base_immut,
            "osa_meta": osa_meta,
            "ckpt_verify_meta": ckpt_verify_meta,
            "train_logs": train_logs,
            "stage_timings_s": stage_timings,
            "soft_max_seconds": soft_max_s,
            "skipped_tail": skipped_tail,
            "l27_coords_npz": npz_meta,
            "fail_soft_parity": fail_soft_parity,
        }
        SL.write_json_atomic(args.out_dir / "corrective_probe_report.json", report)
        R.heartbeat(args.out_dir, f"corrective_probe:ALL_DONE total_wall={stage_timings['total_wall_s']}s")
    finally:
        # Always delete temporary checkpoints in scratch_dir
        shutil.rmtree(args.scratch_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
