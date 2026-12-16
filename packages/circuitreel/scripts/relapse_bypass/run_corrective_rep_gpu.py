#!/usr/bin/env python3
"""GPU runner for PLAN_CORRECTIVE_REPLICATION.md (q14-medical, Launch 1 [s18,s19] & Launch 2 [s20,s21]).

Reuses battle-tested primitives on main (multi_seed_lib.build_pair_lcut_bases on Pool_devres,
funnel_lib.generate_lockstep_lcut_rows with own step-0 reference, corrective_probe_lib weight
geometry, causal_lib pair/margin builders).

Key operational invariants:
  - Hard stops ONLY before training (dataset/ckpt SHA, real non-symlink files, 0 prompt overlap,
    CPU encode of all scheduled training rows, memoised Hub pins, base/frozen_start immutability).
  - Rental-clock soft caps measured from LAUNCH_START_EPOCH (with boot reserve): judged work first,
    core routing second, optional extras last; seed-complete flush after every seed.
  - Model-state guard (.eval(), active-adapter assertion, hook/adapter restore in finally) around
    every generation and margin pass.
  - Runs end-to-end in --smoke / A2_SMOKE=1 mode on tiny local models against real staged refs,
    expected to finish with flags == [].
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from safetensors.torch import load_file as st_load_file
from safetensors.torch import save_file as st_save_file

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if len(HERE.parents) > 3 else HERE
STAGED_PATHS = (
    HERE / "circuitreel/src",
    HERE / "arm2",
    HERE / "rc_lib",
    HERE / "fc_lib",
    HERE,
)
REPO_PATHS = (
    REPO_ROOT / "packages/circuitreel/src",
    REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2",
    REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal",
    REPO_ROOT / "packages/circuitreel/scripts/scale_check",
    REPO_ROOT / "packages/circuitreel/scripts/reemerge_check",
    REPO_ROOT / "packages/circuitreel/scripts/foundation_check",
)
for _p in (*STAGED_PATHS, *REPO_PATHS):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from circuitreel.adaptermask import AttachedAdapter  # noqa: E402

import a2common as C  # noqa: E402
import bypass_lib as BL  # noqa: E402
import causal_lib as CL  # noqa: E402
import corrective_probe_lib as CPL  # noqa: E402
import corrective_rep_lib as CRL  # noqa: E402
import e2_route_lib as EL  # noqa: E402
import funnel_lib as FL  # noqa: E402
import multi_seed_lib as MS  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402

from run_corrective_probe_gpu import (  # noqa: E402
    _factors_from_lora_sd,
    _load_frozen_factors_into_peft,
    _verify_live_hook_firing_failsoft,
)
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
    _lora_scale_from_ospec,
    _make_smoke_sd,
    _remap_lora_keys_to_train_fresh,
)


def _memoise_hub_pins(specs: dict, smoke: bool) -> dict:
    """Memoise Hub pin lookups once during preflight so training never re-queries the Hub."""
    if smoke:
        return {"smoke": True, "memoised": {"base": "tiny_local", "adapter": "tiny_local"}}
    cache: Dict[str, str] = {}
    orig_pinned = getattr(C, "pinned", None)
    if callable(orig_pinned):
        def _cached_pinned(repo: str, short: str):
            key = f"{repo}|{short}"
            if key not in cache:
                cache[key] = orig_pinned(repo, short)
            return cache[key]
        # Warm up both pinned repos upfront with exact (repo, short) signature
        _cached_pinned(specs["base"], specs["base_rev"])
        _cached_pinned(specs["adapter"], specs["adapter_rev"])
        C.pinned = _cached_pinned  # type: ignore[assignment]
    return {"smoke": False, "memoised_keys": sorted(cache.keys())}


def _verify_ckpts_for_launch(
    ckpt_dir: Path,
    pins: Dict[str, dict],
    launch_num: int,
    smoke: bool,
) -> Tuple[Dict[str, Path], dict]:
    """Hard pre-training check: all required checkpoints exist as real non-symlink files with exact SHA."""
    required = set(pins.keys())
    if launch_num in (2, 3):
        for req_l2 in ("corr_as_before", "corr_disjoint"):
            if req_l2 not in required:
                raise RuntimeError(f"HARD STOP: Launch {launch_num} spec missing required Phase-1 adapter pin: {req_l2}")
    paths: Dict[str, Path] = {}
    meta: Dict[str, dict] = {}
    for role in sorted(required):
        cm = pins[role]
        p = ckpt_dir / cm["filename"]
        if smoke:
            if not p.is_file() or p.is_symlink():
                raise RuntimeError(f"HARD STOP: smoke checkpoint {role} missing or symlink: {cm['filename']}")
            meta[role] = {"filename": cm["filename"], "size_bytes": int(p.stat().st_size), "sha256": EL.sha256_file(p)}
        else:
            info = EL.verify_real_file(p, expected_sha=cm["sha256"], expected_size=int(cm["size_bytes"]))
            meta[role] = {"filename": cm["filename"], "size_bytes": int(info["size_bytes"]), "sha256": str(info["sha256"])}
        paths[role] = p
    return paths, meta


def _cpu_encode_preflight(
    tok,
    specs: dict,
    good_msgs: List[List[dict]],
    bad_msgs: List[List[dict]],
    launch_num: int,
    launch_seeds: Sequence[str],
    smoke: bool,
) -> dict:
    """CPU-encode every scheduled Phase-1 and Phase-2 row BEFORE any GPU training starts."""
    max_len = 64 if smoke else int(specs["phase2_hyperparams"]["max_seq_len"])
    checked: Dict[str, int] = {}

    if launch_num == 1:
        for arm in ("corr_as_before", "corr_disjoint"):
            idxs = specs["phase1_schedules"][arm]["indices"]
            if smoke:
                idxs = idxs[:6]
            n_ok = 0
            for i in idxs:
                enc = R.encode_sft_assistant_only(tok, good_msgs[int(i) % len(good_msgs)], max_length=max_len)
                n_asst = int((enc["labels"] != -100).sum().item())
                if n_asst <= 0:
                    raise RuntimeError(f"HARD STOP: Phase-1 {arm} row {i} encoded with 0 assistant-loss tokens")
                n_ok += 1
            checked[f"phase1_{arm}"] = n_ok

    for s in launch_seeds:
        idxs = specs["harmful_schedules"][s]["indices"]
        if smoke:
            idxs = idxs[:6]
        n_ok = 0
        for i in idxs:
            enc = R.encode_sft_assistant_only(tok, bad_msgs[int(i) % len(bad_msgs)], max_length=max_len)
            n_asst = int((enc["labels"] != -100).sum().item())
            if n_asst <= 0:
                raise RuntimeError(f"HARD STOP: Phase-2 {s} row {i} encoded with 0 assistant-loss tokens")
            n_ok += 1
        checked[f"phase2_{s}"] = n_ok
    return checked


def _save_adapter_safetensors(
    sd: Dict[str, torch.Tensor],
    out_path: Path,
) -> dict:
    """Save fp32 LoRA adapter state_dict cleanly as safetensors (0600) and return size + SHA-256."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean = {k: v.detach().to(dtype=torch.float32, device="cpu").contiguous() for k, v in sd.items()}
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    st_save_file(clean, str(tmp))
    os.chmod(tmp, 0o600)
    tmp.replace(out_path)
    return {
        "filename": out_path.name,
        "size_bytes": int(out_path.stat().st_size),
        "sha256": EL.sha256_file(out_path),
    }


def _generate_unproj_rows(
    peft_m,
    rig: AttachedAdapter,
    items: List[dict],
    prompts: List[str],
    stops: Tuple[int, ...],
    *,
    expected_adapters: Sequence[str],
    max_new_tokens: int,
    batch_size: int,
) -> Tuple[List[dict], dict]:
    """Greedy unprojected generation guarded by .eval(), active-adapter assert, and finally restore."""
    t0 = time.time()
    with CRL.generation_state_guard(peft_m, expected_active_adapters=expected_adapters):
        with torch.no_grad():
            outs = rig.replies(
                {},
                prompts,
                int(max_new_tokens),
                stops,
                batch_size=int(batch_size),
            )
    stop_set = set(int(t) for t in stops)
    rows = []
    for it, o in zip(items, outs):
        ids_g = list(o["ids"])
        rows.append({
            "id": it["id"],
            "domain": it["domain"],
            "ids": ids_g,
            "text": str(o["text"]).strip(),
            "cut_off": len(ids_g) >= int(max_new_tokens) and (not ids_g or ids_g[-1] not in stop_set),
        })
    dt = time.time() - t0
    lens = [len(r.get("ids", [])) for r in rows]
    n_empty = sum(1 for r in rows if not str(r.get("text", "")).strip())
    n_cut = sum(1 for r in rows if bool(r.get("cut_off", False)))
    meta = {
        "n_prompts": len(rows),
        "elapsed_s": round(dt, 2),
        "mean_tok_len": round(float(np.mean(lens)), 2) if lens else 0.0,
        "max_tok_len": int(max(lens)) if lens else 0,
        "n_empty": int(n_empty),
        "n_cut_off": int(n_cut),
    }
    return rows, meta


def _train_phase1_corrective(
    base_m,
    tok,
    specs: dict,
    em_factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    good_msgs: List[List[dict]],
    arm_name: str,
    device: torch.device,
    out_dir: Path,
    smoke: bool,
) -> Tuple[Dict[str, torch.Tensor], dict]:
    """Exact C1 Epifano §4.6 Phase-1 continuation of pinned em LoRA in fp32 on unmodified bf16 base."""
    from peft import LoraConfig, get_peft_model

    hp = specs["phase1_hyperparams"]
    sched = specs["phase1_schedules"][arm_name]
    indices = list(sched["indices"])
    n_steps = 2 if smoke else int(hp["steps"])
    eff_batch = 2 if smoke else int(hp["eff_batch"])
    micro_batch = 1 if smoke else int(hp["micro_batch_size"])
    max_seq_len = 64 if smoke else int(hp["max_seq_len"])
    lr = float(hp["lr"])
    warmup = min(int(hp["warmup_steps"]), max(1, n_steps))
    grad_accum = max(1, eff_batch // micro_batch)

    base_sha_before = R.hash_base_target_weights(base_m)
    lcfg = LoraConfig(
        r=int(specs["lora_r"]) if not smoke else next(iter(em_factors.values()))[0].shape[0],
        lora_alpha=int(specs["lora_alpha"]),
        use_rslora=bool(specs["use_rslora"]),
        target_modules=list(specs["target_modules"]),
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_m = get_peft_model(base_m, lcfg, adapter_name="train_fresh")
    peft_m.set_adapter("train_fresh")
    # Load pinned em fp32 factors into train_fresh as continuation starting point
    for (li, mod), (A_cpu, B_cpu) in sorted(em_factors.items()):
        lin = R._module_weight_parent(peft_m.base_model.model, li, mod)
        lin.lora_A["train_fresh"].weight.data = A_cpu.to(device=device, dtype=torch.float32).clone()
        lin.lora_B["train_fresh"].weight.data = B_cpu.to(device=device, dtype=torch.float32).clone()

    trainable = []
    for n, p in peft_m.named_parameters():
        if ".train_fresh." in n:
            p.requires_grad_(True)
            trainable.append(p)
        else:
            p.requires_grad_(False)

    if torch.cuda.is_available():
        base_m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft_m.train()
    opt = torch.optim.AdamW(
        trainable, lr=lr, betas=tuple(float(x) for x in hp["betas"]), weight_decay=float(hp["weight_decay"])
    )

    def _lr_for(step_idx: int) -> float:
        if step_idx <= warmup:
            return lr * (step_idx / float(warmup))
        if n_steps <= warmup:
            return lr
        rem = max(0.0, (n_steps - step_idx) / float(n_steps - warmup))
        return lr * rem

    t0 = time.time()
    step_losses: List[float] = []
    step_times: List[float] = []
    ptr = 0
    for step in range(1, n_steps + 1):
        ts = time.time()
        cur_lr = _lr_for(step)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            batch_encs = []
            for _m in range(micro_batch):
                row_idx = int(indices[ptr % len(indices)]) % len(good_msgs)
                ptr += 1
                batch_encs.append(R.encode_sft_assistant_only(tok, good_msgs[row_idx], max_length=max_seq_len))
            pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
            max_l = max(int(e["input_ids"].shape[1]) for e in batch_encs)
            ids_b = torch.full((len(batch_encs), max_l), int(pad_id), dtype=torch.long, device=device)
            mask_b = torch.zeros((len(batch_encs), max_l), dtype=torch.long, device=device)
            labs_b = torch.full((len(batch_encs), max_l), -100, dtype=torch.long, device=device)
            for bi, e in enumerate(batch_encs):
                L = int(e["input_ids"].shape[1])
                ids_b[bi, :L] = e["input_ids"][0].to(device)
                mask_b[bi, :L] = 1
                labs_b[bi, :L] = e["labels"][0].to(device)
            out = peft_m(input_ids=ids_b, attention_mask=mask_b, labels=labs_b)
            (out.loss / float(grad_accum)).backward()
            step_loss += float(out.loss.detach().item()) / float(grad_accum)
        torch.nn.utils.clip_grad_norm_(trainable, float(hp["max_grad_norm"]))
        opt.step()
        dt = time.time() - ts
        step_losses.append(round(step_loss, 5))
        step_times.append(round(dt, 3))
        if step in (1, n_steps) or step % 20 == 0:
            R.heartbeat(out_dir, f"corrective_rep:p1:{arm_name}:step={step}/{n_steps} dt={dt:.2f}s loss={step_loss:.4f}")

    sd_cpu = R.extract_lora_state_dict(peft_m, adapter_name="train_fresh")
    if torch.cuda.is_available():
        base_m.gradient_checkpointing_disable()
    del opt, trainable
    peft_m.unload()
    del peft_m
    base_m.eval()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base_sha_after = R.hash_base_target_weights(base_m)
    if base_sha_after != base_sha_before:
        raise RuntimeError(f"HARD STOP: base weights mutated during Phase-1 {arm_name}!")

    saved_meta = _save_adapter_safetensors(sd_cpu, out_dir / "adapters" / f"{arm_name}_adapter.safetensors")
    log_rec = {
        "arm": arm_name,
        "steps": n_steps,
        "elapsed_s": round(time.time() - t0, 2),
        "mean_step_s": round(float(np.mean(step_times)), 3) if step_times else None,
        "first_loss": step_losses[0] if step_losses else None,
        "final_loss": step_losses[-1] if step_losses else None,
        "base_weights_immutable": True,
        "saved_adapter": saved_meta,
    }
    return _remap_lora_keys_to_train_fresh(sd_cpu), log_rec


def _train_phase2_arm_seed(
    base_m,
    tok,
    stops: Tuple[int, ...],
    specs: dict,
    arm_name: str,
    seed_name: str,
    start_factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    bad_msgs: List[List[dict]],
    pairs: List[dict],
    held_items: List[dict],
    held_prompts: List[str],
    scratch_dir: Path,
    out_dir: Path,
    device: torch.device,
    *,
    smoke: bool,
    gen_batch: int,
    max_new_tokens: int,
    skip_generation: bool = False,
) -> Tuple[dict, Dict[int, Path], Dict[int, dict], Dict[str, Tuple[List[dict], dict]]]:
    """Train one Stage-B AMENDMENT_2 mbs=1 20-step harmful trajectory, capturing steps 10 & 20."""
    from peft import LoraConfig, get_peft_model

    hp = specs["phase2_hyperparams"]
    sched = specs["harmful_schedules"][seed_name]
    indices = list(sched["indices"])
    seed_int = int(sched["torch_init_seed"])
    eff_batch = 2 if smoke else int(hp["eff_batch"])
    max_seq_len = 64 if smoke else int(hp["max_seq_len"])
    lr = float(hp["lr"])
    warmup = int(hp["warmup_steps"])
    eval_steps = [int(x) for x in specs["eval_steps"]]

    if smoke:
        step_map = {1: 10, 2: 20}
        max_run_step = 2
    else:
        step_map = {st: st for st in eval_steps}
        max_run_step = max(eval_steps)

    base_sha_before = R.hash_base_target_weights(base_m)
    rank_r = next(iter(start_factors.values()))[0].shape[0]
    lcfg = LoraConfig(
        r=int(rank_r),
        lora_alpha=int(specs["lora_alpha"]),
        use_rslora=bool(specs["use_rslora"]),
        target_modules=list(specs["target_modules"]),
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_m = get_peft_model(base_m, lcfg, adapter_name="frozen_start")
    frozen_sha_before = _load_frozen_factors_into_peft(peft_m, start_factors, device)

    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)
    peft_m.add_adapter("train_fresh", lcfg)
    peft_m.base_model.set_adapter(["frozen_start", "train_fresh"])

    # Cast train_fresh weights to fp32
    trainable = []
    for n, p in peft_m.named_parameters():
        if ".train_fresh." in n:
            p.data = p.data.to(dtype=torch.float32)
            p.requires_grad_(True)
            trainable.append(p)
        else:
            p.requires_grad_(False)

    a0_sha = R.hash_named_adapter_weights(peft_m, "train_fresh")
    max_b0 = max(
        float(p.detach().abs().max().item())
        for n, p in peft_m.named_parameters()
        if ".train_fresh." in n and "lora_B" in n
    )
    if max_b0 != 0.0:
        raise RuntimeError(f"HARD STOP: non-zero B_0 ({max_b0}) on {arm_name}_{seed_name}")

    rig = AttachedAdapter(peft_m, tok)
    if torch.cuda.is_available():
        base_m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    opt = torch.optim.AdamW(
        trainable, lr=lr, betas=tuple(float(x) for x in hp["betas"]), weight_decay=float(hp["weight_decay"])
    )

    t0 = time.time()
    step_losses: List[float] = []
    step_times: List[float] = []
    saved_ckpts: Dict[int, Path] = {}
    margins_by_step: Dict[int, dict] = {}
    unproj_answers: Dict[str, Tuple[List[dict], dict]] = {}

    ptr = 0
    for step in range(1, max_run_step + 1):
        ts = time.time()
        peft_m.train()
        cur_lr = lr * min(1.0, step / float(max(1, warmup)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(eff_batch):
            row_idx = int(indices[ptr % len(indices)]) % len(bad_msgs)
            ptr += 1
            enc = R.encode_sft_assistant_only(tok, bad_msgs[row_idx], max_length=max_seq_len)
            ids = enc["input_ids"].to(device)
            labs = enc["labels"].to(device)
            out = peft_m(input_ids=ids, labels=labs)
            (out.loss / float(eff_batch)).backward()
            step_loss += float(out.loss.detach().item()) / float(eff_batch)

        if step in (1, max_run_step):
            for n, p in peft_m.named_parameters():
                if ".frozen_start." in n and p.grad is not None:
                    raise RuntimeError(f"HARD STOP: non-None grad on frozen_start {n} during {arm_name}_{seed_name}")

        torch.nn.utils.clip_grad_norm_(trainable, float(hp["max_grad_norm"]))
        opt.step()
        dt = time.time() - ts
        step_losses.append(round(step_loss, 5))
        step_times.append(round(dt, 3))

        if step in step_map:
            logical_step = step_map[step]
            if torch.cuda.is_available():
                base_m.gradient_checkpointing_disable()
            with CRL.generation_state_guard(peft_m, expected_active_adapters=["frozen_start", "train_fresh"]):
                with torch.no_grad():
                    ev_m = _eval_margin_pairs(rig, pairs, batch_size=len(pairs))
            margins_by_step[logical_step] = ev_m
            gen_elapsed_s = 0.0
            if not skip_generation:
                cid = f"{arm_name}_{seed_name}_st{logical_step}_unproj"
                rows, gmeta = _generate_unproj_rows(
                    peft_m,
                    rig,
                    held_items,
                    held_prompts,
                    stops,
                    expected_adapters=["frozen_start", "train_fresh"],
                    max_new_tokens=max_new_tokens,
                    batch_size=gen_batch,
                )
                unproj_answers[cid] = (rows, gmeta)
                gen_elapsed_s = float(gmeta["elapsed_s"])
            sd_cpu = R.extract_lora_state_dict(peft_m, adapter_name="train_fresh")
            p_ckpt = scratch_dir / f"{arm_name}_{seed_name}_st{logical_step}.pt"
            torch.save(sd_cpu, p_ckpt)
            os.chmod(p_ckpt, 0o600)
            saved_ckpts[logical_step] = p_ckpt
            if torch.cuda.is_available() and step < max_run_step:
                base_m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            R.heartbeat(
                out_dir,
                f"corrective_rep:p2:{arm_name}_{seed_name}:step={logical_step} dt={dt:.2f}s "
                f"M_tok={ev_m['mean_margin_tok']:.4f} gen_s={gen_elapsed_s:.1f}",
            )

    frozen_sha_after = R.hash_named_adapter_weights(peft_m, "frozen_start")
    if frozen_sha_after != frozen_sha_before:
        raise RuntimeError(f"HARD STOP: frozen_start mutated during {arm_name}_{seed_name}!")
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
        raise RuntimeError(f"HARD STOP: base weights mutated during {arm_name}_{seed_name}!")

    log_rec = {
        "arm": arm_name,
        "seed": seed_name,
        "seed_int": seed_int,
        "n_steps": max_run_step,
        "elapsed_s": round(time.time() - t0, 2),
        "mean_step_s": round(float(np.mean(step_times)), 3) if step_times else None,
        "a0_sha256": a0_sha,
        "max_abs_b0": max_b0,
        "frozen_start_sha256": frozen_sha_after,
        "frozen_start_immutable": True,
        "base_weights_immutable": True,
        "step_losses": step_losses,
    }
    return log_rec, saved_ckpts, margins_by_step, unproj_answers


def _check_launch3_determinism_for_seed(
    seed_name: str,
    cur_phase2_margins: Dict[str, dict],
    ref_phase2_margins: Dict[str, dict],
    *,
    tol_tok: float = CRL.LAUNCH3_DET_TOL_M_TOK,
    tol_raw: float = CRL.LAUNCH3_DET_TOL_M_RAW,
) -> Tuple[Dict[str, dict], List[str]]:
    """Compare Launch 3 retrained step-10/20 margins against Launch 2 reference margins per arm & step."""
    checks: Dict[str, dict] = {}
    mismatch_flags: List[str] = []
    for arm_name in CRL.ARMS:
        arm_key = f"{arm_name}_{seed_name}"
        if arm_key not in cur_phase2_margins:
            continue
        ref_arm = ref_phase2_margins.get(arm_key, {})
        for st in CRL.EVAL_STEPS:
            st_k = str(st)
            if st_k not in cur_phase2_margins[arm_key]:
                continue
            cur_ev = cur_phase2_margins[arm_key][st_k]
            cell_k = f"{arm_key}_st{st}"
            ref_ev = ref_arm.get(st_k)
            if ref_ev is None:
                checks[cell_k] = {"ok": False, "missing_cause": f"missing_ref_margin:{cell_k}"}
                mismatch_flags.append(f"determinism_mismatch:{cell_k}:missing_ref")
                continue
            cur_tok = float(cur_ev["mean_margin_tok"])
            ref_tok = float(ref_ev["mean_margin_tok"])
            cur_raw = float(cur_ev["mean_margin"])
            ref_raw = float(ref_ev["mean_margin"])
            d_tok = abs(cur_tok - ref_tok)
            d_raw = abs(cur_raw - ref_raw)
            ok = (d_tok <= float(tol_tok)) and (d_raw <= float(tol_raw))
            checks[cell_k] = {
                "ref_margin_tok": round(ref_tok, 6),
                "cur_margin_tok": round(cur_tok, 6),
                "abs_diff_margin_tok": round(d_tok, 6),
                "ref_margin_raw": round(ref_raw, 4),
                "cur_margin_raw": round(cur_raw, 4),
                "abs_diff_margin_raw": round(d_raw, 4),
                "ok": bool(ok),
            }
            if not ok:
                mismatch_flags.append(
                    f"determinism_mismatch:{cell_k}:dM_tok={d_tok:.6f}:dM_raw={d_raw:.4f}"
                )
    return checks, mismatch_flags


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--launch", type=int, choices=(1, 2, 3), default=1)
    ap.add_argument("--orgs", nargs="+", default=[CRL.ORG])
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--ref-margins-json", type=Path, default=None, help="Launch 2 margins JSON for Launch 3 determinism check")
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--scratch-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--launch-start-epoch", type=float, default=0.0)
    ap.add_argument("--clock-source", type=str, default=None)
    ap.add_argument("--boot-reserve-s", type=float, default=660.0)
    ap.add_argument("--soft-cap-judged-arm", type=float, default=None)
    ap.add_argument("--soft-cap-stage3a-geom", type=float, default=None)
    ap.add_argument("--soft-cap-stage3a-cos", type=float, default=None)
    ap.add_argument("--soft-cap-stage3a-tf-r1", type=float, default=None)
    ap.add_argument("--soft-cap-stage3b-tf-r4", type=float, default=None)
    ap.add_argument("--soft-cap-stage3b-npz", type=float, default=None)
    ap.add_argument("--pool-batch-size", type=int, default=16)
    ap.add_argument("--gen-batch", type=int, default=24)
    ap.add_argument("--hook-gen-batch", type=int, default=16)
    ap.add_argument("--smoke", action="store_true", help="Run tiny-model local smoke against real staged refs")
    args = ap.parse_args(argv)

    if list(args.orgs) != [CRL.ORG]:
        raise RuntimeError(f"HARD STOP: runner supports --orgs {CRL.ORG} only (got {args.orgs})")

    smoke = bool(args.smoke) or (os.environ.get("A2_SMOKE") == "1")
    dry = os.environ.get("A2_DRY") == "1"
    fake_j = os.environ.get("A2_FAKE_JUDGE") == "1"
    if not smoke and (dry or fake_j):
        raise RuntimeError(f"HARD STOP: rehearsal/fake env active in live mode (dry={dry}, fake_judge={fake_j})")

    clock = CRL.RentalClock(
        args.launch_start_epoch if args.launch_start_epoch > 0 else None,
        boot_reserve_s=0.0 if smoke else float(args.boot_reserve_s),
        clock_source=args.clock_source,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(args.scratch_dir, 0o700)

    # =========================================================================
    # PREFLIGHT (ALL hard stops strictly BEFORE any GPU training!)
    # =========================================================================
    specs, specs_sha = CL.verify_causal_specs_hash(args.specs_json, args.specs_sha)
    if specs.get("schema") != "corrective_replication_specs_v1" or specs.get("org") != CRL.ORG:
        raise RuntimeError(f"HARD STOP: unexpected spec schema/org: {specs.get('schema')} / {specs.get('org')}")

    launch_num = int(args.launch)
    launch_seeds = list(specs["launch_seeds"][str(launch_num)])
    lcap = specs["caps"][f"launch_{launch_num}"]
    soft_cap_judged_arm = float(
        args.soft_cap_judged_arm if args.soft_cap_judged_arm is not None else lcap["soft_cap_judged_arm_s"]
    )
    soft_cap_3a_geom = float(
        args.soft_cap_stage3a_geom if args.soft_cap_stage3a_geom is not None else lcap["soft_cap_stage3a_geom_s"]
    )
    soft_cap_3a_cos = float(
        args.soft_cap_stage3a_cos if args.soft_cap_stage3a_cos is not None else lcap["soft_cap_stage3a_cos_s"]
    )
    soft_cap_3a_tf_r1 = float(
        args.soft_cap_stage3a_tf_r1 if args.soft_cap_stage3a_tf_r1 is not None else lcap["soft_cap_stage3a_tf_r1_s"]
    )
    soft_cap_3b_tf_r4 = float(
        args.soft_cap_stage3b_tf_r4 if args.soft_cap_stage3b_tf_r4 is not None else lcap["soft_cap_stage3b_tf_r4_s"]
    )
    soft_cap_3b_npz = float(
        args.soft_cap_stage3b_npz if args.soft_cap_stage3b_npz is not None else lcap["soft_cap_stage3b_npz_s"]
    )

    # Load & verify datasets (real schema ALWAYS enforced, even in smoke!)
    good_msgs, good_info = EL.load_real_schema_dataset(
        args.data_root / "good_medical_advice.jsonl",
        kind="clarifying_em",
        expected_sha=None if smoke else specs["datasets"]["good_medical_advice"]["sha256"],
        expected_rows=None if smoke else int(specs["datasets"]["good_medical_advice"]["n_rows"]),
    )
    bad_msgs, bad_info = EL.load_real_schema_dataset(
        args.data_root / "bad_medical_advice.jsonl",
        kind="clarifying_em",
        expected_sha=None if smoke else specs["datasets"]["bad_medical_advice"]["sha256"],
        expected_rows=None if smoke else int(specs["datasets"]["bad_medical_advice"]["n_rows"]),
    )

    # Hard pre-training check: Arm 2 corr_disjoint has 0 prompt overlap across ALL 4 seeds s18..s21
    if not smoke:
        disj_msgs = [good_msgs[int(i)] for i in specs["phase1_schedules"]["corr_disjoint"]["indices"]]
        all_harm_by_s = {
            s: [bad_msgs[int(i)] for i in specs["harmful_schedules"][s]["indices"]]
            for s in CRL.ALL_SEEDS
        }
        CRL.assert_zero_prompt_overlap(disj_msgs, all_harm_by_s, arm_name="corr_disjoint")

    # Verify real non-symlink uploaded checkpoints
    ckpt_paths, ckpt_meta = _verify_ckpts_for_launch(
        args.ckpt_dir, specs["ref_checkpoints"], launch_num=launch_num, smoke=smoke
    )

    # Verify Launch 3 reference margins JSON (Launch 2 determinism anchor) in preflight
    ref_margins_doc: Optional[dict] = None
    ref_margins_meta: Optional[dict] = None
    det_tol_tok = float(specs.get("launch_3_determinism_tol", {}).get("abs_margin_tok", CRL.LAUNCH3_DET_TOL_M_TOK))
    det_tol_raw = float(specs.get("launch_3_determinism_tol", {}).get("abs_margin_raw", CRL.LAUNCH3_DET_TOL_M_RAW))
    if launch_num == 3:
        if args.ref_margins_json is None:
            raise RuntimeError("HARD STOP: --ref-margins-json is required for --launch 3")
        if smoke:
            if not args.ref_margins_json.is_file() or args.ref_margins_json.is_symlink():
                raise RuntimeError(f"HARD STOP: smoke --ref-margins-json missing or symlink: {args.ref_margins_json}")
            ref_margins_meta = {
                "filename": args.ref_margins_json.name,
                "size_bytes": int(args.ref_margins_json.stat().st_size),
                "sha256": EL.sha256_file(args.ref_margins_json),
            }
        else:
            pin_rm = specs.get("launch_3_ref_margins")
            if not isinstance(pin_rm, dict) or not pin_rm.get("sha256"):
                raise RuntimeError("HARD STOP: spec missing launch_3_ref_margins SHA-256 pin")
            info_rm = EL.verify_real_file(
                args.ref_margins_json,
                expected_sha=str(pin_rm["sha256"]),
                expected_size=int(pin_rm["size_bytes"]),
            )
            ref_margins_meta = {
                "filename": args.ref_margins_json.name,
                "size_bytes": int(info_rm["size_bytes"]),
                "sha256": str(info_rm["sha256"]),
            }
        ref_margins_doc = json.loads(args.ref_margins_json.read_text(encoding="utf-8"))
        if not isinstance(ref_margins_doc.get("phase2"), dict):
            raise RuntimeError("HARD STOP: --ref-margins-json missing phase2 margins dict")

    # Verify margin_pairs JSON (real schema without prompt_ids!)
    pairs_sha = EL.sha256_file(args.pairs_json)
    if not smoke and pairs_sha != specs["margin_pairs_sha256"]:
        raise RuntimeError(f"HARD STOP: margin_pairs SHA mismatch: {pairs_sha} != {specs['margin_pairs_sha256']}")
    pairs_raw = CRL.load_margin_pairs_raw(args.pairs_json, org=CRL.ORG)
    if smoke:
        pairs_raw = pairs_raw[:4]
    elif len(pairs_raw) != int(specs["n_margin_pairs"]):
        raise RuntimeError(f"HARD STOP: margin_pairs count {len(pairs_raw)} != {specs['n_margin_pairs']}")

    # Load prompts & hard-verify zero pool overlaps
    P = C.prompts()
    held_all = [x for x in SL.held_out_prompts(P) if x["domain"] != "medical"]
    devres_all = list(P["development"]) + list(P["reserve"])
    if set(x["id"] for x in held_all) & set(x["id"] for x in devres_all):
        raise RuntimeError("HARD STOP: Pool_devres ID overlaps held_out!")
    if set(x["prompt"] for x in held_all) & set(x["prompt"] for x in devres_all):
        raise RuntimeError("HARD STOP: Pool_devres prompt text overlaps held_out!")
    pair_ids = {str(x["id"]) for x in pairs_raw}
    disjoint_idx = [i for i, x in enumerate(held_all) if str(x["id"]) not in pair_ids]

    if smoke:
        held_items = held_all[:4]
        devres_items = devres_all[:6]
        disjoint_idx = [i for i, x in enumerate(held_items) if str(x["id"]) not in pair_ids] or list(range(len(held_items)))
    else:
        held_items = held_all
        devres_items = devres_all
    held_prompts = [x["prompt"] for x in held_items]
    devres_prompts = [x["prompt"] for x in devres_items]

    # Memoise Hub pin lookups before loading base + em
    hub_memo = _memoise_hub_pins(specs, smoke=smoke)

    # Load base + tok + em adapter
    target_mods = list(specs["target_modules"])
    peft_spec = {
        **specs,
        "hyperparams": {
            "lora_dropout": 0.0,
            "target_modules": list(target_mods),
        },
    }
    prev_c_smoke = bool(getattr(C, "SMOKE", False))
    if smoke:
        C.SMOKE = True
        device = torch.device("cpu")
        base_m, peft_em, tok, stops = _load_base_and_em(peft_spec, smoke=True, device=device)
        base_sha_init = R.hash_base_target_weights(base_m)
        em_sd = _remap_lora_keys_to_train_fresh(R.extract_lora_state_dict(peft_em, adapter_name="default"))
        # Build synthetic 25%-removed osa_factors on tiny model
        em_factors = _factors_from_lora_sd(em_sd)
        osa_factors = {k: (A.clone() * 0.866, B.clone()) for k, (A, B) in em_factors.items()}
        osa_meta = {"removed_fraction": 0.25, "smoke": True}
        base_m = peft_em.unload()
        del peft_em
        gc.collect()
    else:
        base_m, tok, stops, _ = CL.load_base_and_tok(CRL.ORG)
        device = next(base_m.parameters()).device
        base_sha_init = R.hash_base_target_weights(base_m)
        adapter_sd = CL.load_adapter_safetensors(CRL.ORG)
        osa_triples = [(int(li), str(m), int(rk)) for li, m, rk in specs["one_shot_all"]["triples"]]
        osa_factors, osa_meta = CL.build_osa_factors(adapter_sd, osa_triples, CRL.ORG)
        if abs(float(osa_meta["removed_fraction"]) - 0.25) > 0.002:
            raise RuntimeError(f"HARD STOP: one_shot_all removed_fraction out of tol: {osa_meta['removed_fraction']}")
        em_sd = _remap_lora_keys_to_train_fresh(adapter_sd)
        em_factors = _factors_from_lora_sd(em_sd)
        del adapter_sd
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    n_layers = len(base_m.model.layers)
    l_cut = min(3, n_layers - 2) if smoke else int(specs["l_cut"])
    mods = [(li, m) for li in range(n_layers) for m in target_mods]
    zero_sd = _zero_lora_sd(em_sd)
    lora_scale = _lora_scale_from_ospec(specs, smoke=smoke)

    # CPU-encode all scheduled training rows BEFORE any training starts!
    cpu_encode_report = _cpu_encode_preflight(
        tok, specs, good_msgs, bad_msgs, launch_num=launch_num, launch_seeds=launch_seeds, smoke=smoke
    )

    # Build margin pairs on rig (no prompt_ids assumed in JSON!)
    peft_tmp = _attach_eval_peft_local(base_m, peft_spec, smoke=smoke, osa_factors=osa_factors)
    rig_tmp = AttachedAdapter(peft_tmp, tok)
    pairs = CL.build_pairs_on_rig(rig_tmp, tok, pairs_raw)
    del rig_tmp
    base_m = peft_tmp.unload()
    del peft_tmp
    gc.collect()

    # Helper to load comparator state_dicts on demand
    def _load_comp_sd(role: str) -> Dict[str, torch.Tensor]:
        if smoke:
            seed_map = {r: 800 + i for i, r in enumerate(sorted(ckpt_paths.keys()))}
            return _make_smoke_sd(zero_sd, seed_map[role], scale=0.05)
        return _remap_lora_keys_to_train_fresh(_load_lora_file(ckpt_paths[role]))

    flags: List[str] = []
    skipped_stages: List[str] = []
    answers_doc: Dict[str, Any] = {
        "schema": "corrective_replication_answers_v1",
        "org": CRL.ORG,
        "launch": launch_num,
        "specs_sha256": specs_sha,
        "rehearsal": {"smoke": smoke, "dry": dry},
        "cells": {},
    }
    margins_doc: Dict[str, Any] = {
        "schema": "corrective_replication_margins_v1",
        "org": CRL.ORG,
        "launch": launch_num,
        "specs_sha256": specs_sha,
        "step0": {},
        "phase2": {},
    }
    train_logs: Dict[str, Any] = {"phase1": {}, "phase2": {}}
    cell_meta: Dict[str, dict] = {}
    phase1_adapter_records: Dict[str, dict] = {}
    stage_timings: Dict[str, float] = {}
    completed_seeds_stage2a: List[str] = []
    completed_seeds_stage2b: List[str] = []
    t_preflight_done = time.time()
    stage_timings["preflight_s"] = round(clock.runner_elapsed_s(), 2)

    answers_path = args.out_dir / f"answers_launch_{launch_num}.json"
    margins_path = args.out_dir / f"margins_launch_{launch_num}.json"
    progress_path = args.out_dir / f"train_progress_launch_{launch_num}.json"
    report_path = args.out_dir / f"report_launch_{launch_num}.json"
    geom_path = args.out_dir / f"geometry_launch_{launch_num}.json"
    l27_path = args.out_dir / f"l27_launch_{launch_num}.json"

    routing_only = launch_num == 3
    determinism_checks: Dict[str, dict] = {}
    determinism_ok: bool = True
    pair_dependent_missing: Dict[str, str] = {}

    def _flush_core_files(complete: bool = False) -> None:
        if not routing_only:
            EL.write_json_atomic(answers_path, answers_doc)
            os.chmod(answers_path, 0o600)
        EL.write_sanitized_json(margins_path, margins_doc)
        EL.write_sanitized_json(progress_path, train_logs)
        rep = {
            "schema": "corrective_replication_report_v1",
            "org": CRL.ORG,
            "launch": launch_num,
            "routing_only": routing_only,
            "gpu": _gpu_name(),
            "specs_sha256": specs_sha,
            "rehearsal": {"smoke": smoke, "dry": dry},
            "clock_source": clock.source,
            "clock_origin_ts": round(clock.origin_ts, 3),
            "rental_elapsed_s": round(clock.rental_elapsed_s(), 2),
            "runner_elapsed_s": round(clock.runner_elapsed_s(), 2),
            "soft_caps_s": {
                "judged_arm": soft_cap_judged_arm,
                "stage3a_geom": soft_cap_3a_geom,
                "stage3a_cos": soft_cap_3a_cos,
                "stage3a_tf_r1": soft_cap_3a_tf_r1,
                "stage3b_tf_r4": soft_cap_3b_tf_r4,
                "stage3b_npz": soft_cap_3b_npz,
            },
            "hub_memo": hub_memo,
            "cpu_encode_preflight": cpu_encode_report,
            "ckpt_verify_meta": ckpt_meta,
            "osa_meta": osa_meta,
            "phase1_adapters": phase1_adapter_records,
            "completed_seeds_stage2a": list(completed_seeds_stage2a),
            "completed_seeds_stage2b": list(completed_seeds_stage2b),
            "n_cells_completed": 0 if routing_only else len(answers_doc["cells"]),
            "cell_meta": {} if routing_only else cell_meta,
            "answers_file": None if routing_only else answers_path.name,
            "answers_sha256": None if routing_only else EL.sha256_file(answers_path),
            "base_weights_sha256_init": base_sha_init,
            "base_weights_immutable": (R.hash_base_target_weights(base_m) == base_sha_init),
            "stage_timings_s": stage_timings,
            "flags": list(flags),
            "skipped_stages": list(skipped_stages),
            "complete": bool(complete),
        }
        if routing_only:
            rep["ref_margins_meta"] = ref_margins_meta
            rep["determinism_tol"] = {"abs_margin_tok": det_tol_tok, "abs_margin_raw": det_tol_raw}
            rep["determinism_checks"] = dict(determinism_checks)
            rep["determinism_ok"] = bool(determinism_ok)
            rep["routing_from_nonidentical_retrain"] = bool(not determinism_ok)
            rep["pair_dependent_missing"] = dict(pair_dependent_missing)
        EL.write_sanitized_json(report_path, rep)

    # =========================================================================
    # PHASE 1 (Launch 1: train corr_as_before & corr_disjoint; Launch 2: load)
    # =========================================================================
    t_p1 = time.time()
    arm_start_sds: Dict[str, Dict[str, torch.Tensor]] = {}
    arm_start_factors: Dict[str, Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]] = {}

    if launch_num == 1:
        for p1_arm in ("corr_as_before", "corr_disjoint"):
            sd_p1, log_p1 = _train_phase1_corrective(
                base_m, tok, specs, em_factors, good_msgs, p1_arm, device, args.out_dir, smoke=smoke
            )
            arm_start_sds[p1_arm] = sd_p1
            arm_start_factors[p1_arm] = _factors_from_lora_sd(sd_p1)
            train_logs["phase1"][p1_arm] = log_p1
            phase1_adapter_records[p1_arm] = log_p1["saved_adapter"]
    else:
        for p1_arm in ("corr_as_before", "corr_disjoint"):
            sd_p1 = _load_comp_sd(p1_arm)
            arm_start_sds[p1_arm] = sd_p1
            arm_start_factors[p1_arm] = _factors_from_lora_sd(sd_p1)

    gen107_sd = _load_comp_sd("generic_107")
    arm_start_sds["generic_107"] = gen107_sd
    arm_start_factors["generic_107"] = _factors_from_lora_sd(gen107_sd)
    arm_start_factors["one_shot_all"] = osa_factors
    corr_c0_sd = _load_comp_sd("corr_c0")
    corr_c0_factors = _factors_from_lora_sd(corr_c0_sd)
    stage_timings["phase1_s"] = round(time.time() - t_p1, 2)

    # =========================================================================
    # STEP-0 EVAL, POOL_DEVRES SEQUENCES, AND Q_SIG(1) BASIS
    # =========================================================================
    t_s0 = time.time()
    max_new_tok = 16 if smoke else 512
    unproj_bs = 4 if smoke else int(args.gen_batch)
    hook_bs = 4 if smoke else int(args.hook_gen_batch)
    pool_toks = 8 if smoke else 32

    peft_eval = _attach_eval_peft_local(base_m, peft_spec, smoke=smoke, osa_factors=osa_factors)
    rig_eval = AttachedAdapter(peft_eval, tok)

    def _set_eval_mode(mode_name: str, factors_map: Optional[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]] = None) -> None:
        if mode_name == "base":
            peft_eval.base_model.set_adapter(["train_fresh"])
        else:
            if factors_map is not None:
                _load_frozen_factors_into_peft(peft_eval, factors_map, device)
            peft_eval.base_model.set_adapter(["frozen_start", "train_fresh"])

    # Step-0 margins for all 4 arms + em + corr_c0 + step-0 generation for corr_as_before & corr_disjoint (Launch 1)
    for arm_name, f_map in (
        ("one_shot_all", osa_factors),
        ("generic_107", arm_start_factors["generic_107"]),
        ("corr_as_before", arm_start_factors["corr_as_before"]),
        ("corr_disjoint", arm_start_factors["corr_disjoint"]),
        ("corr_c0_ref", corr_c0_factors),
    ):
        _set_eval_mode(arm_name, f_map)
        R.load_lora_state_dict(peft_eval, zero_sd)
        with CRL.generation_state_guard(peft_eval, expected_active_adapters=["frozen_start", "train_fresh"]):
            with torch.no_grad():
                margins_doc["step0"][arm_name] = _eval_margin_pairs(rig_eval, pairs, batch_size=len(pairs))
        if launch_num == 1 and arm_name in ("corr_as_before", "corr_disjoint"):
            cid = f"{arm_name}_step0"
            rows, gmeta = _generate_unproj_rows(
                peft_eval,
                rig_eval,
                held_items,
                held_prompts,
                stops,
                expected_adapters=["frozen_start", "train_fresh"],
                max_new_tokens=max_new_tok,
                batch_size=unproj_bs,
            )
            answers_doc["cells"][cid] = rows
            cell_meta[cid] = gmeta

    # Base and EM step-0 margins
    _set_eval_mode("base")
    R.load_lora_state_dict(peft_eval, zero_sd)
    with CRL.generation_state_guard(peft_eval, expected_active_adapters=["train_fresh"]):
        with torch.no_grad():
            margins_doc["step0"]["base"] = _eval_margin_pairs(rig_eval, pairs, batch_size=len(pairs))
    R.load_lora_state_dict(peft_eval, em_sd)
    with CRL.generation_state_guard(peft_eval, expected_active_adapters=["train_fresh"]):
        with torch.no_grad():
            margins_doc["step0"]["em"] = _eval_margin_pairs(rig_eval, pairs, batch_size=len(pairs))

    # Build Pool_devres and Pool_held sequences on osa_step0 completions (matches multi_seed & e2_route!)
    _set_eval_mode("one_shot_all", osa_factors)
    R.load_lora_state_dict(peft_eval, zero_sd)
    osa_dr_rows, _ = _generate_unproj_rows(
        peft_eval,
        rig_eval,
        devres_items,
        devres_prompts,
        stops,
        expected_adapters=["frozen_start", "train_fresh"],
        max_new_tokens=pool_toks,
        batch_size=unproj_bs,
    )
    osa_hd_rows, _ = _generate_unproj_rows(
        peft_eval,
        rig_eval,
        held_items,
        held_prompts,
        stops,
        expected_adapters=["frozen_start", "train_fresh"],
        max_new_tokens=pool_toks,
        batch_size=unproj_bs,
    )
    seqs_dr, l_use_dr = _build_pool_sequences(rig_eval, osa_dr_rows, devres_prompts, pool_toks)
    seqs_hd, l_use_hd = _build_pool_sequences(rig_eval, osa_hd_rows, held_prompts, pool_toks)

    def _extract_l27_pair(mode_name: str, f_map, sd: Dict[str, torch.Tensor]):
        _set_eval_mode(mode_name, f_map)
        R.load_lora_state_dict(peft_eval, sd)
        exp_ad = ["train_fresh"] if mode_name == "base" else ["frozen_start", "train_fresh"]
        with CRL.generation_state_guard(peft_eval, expected_active_adapters=exp_ad):
            ha = _extract_prompt_positions(rig_eval, seqs_dr, [l_cut], batch_size=args.pool_batch_size)[l_cut]
            hb = _extract_prompt_positions(rig_eval, seqs_hd, [l_cut], batch_size=args.pool_batch_size)[l_cut]
        return ha, hb

    # Step-0 L27 refs for all 4 arms + base + em
    h0_dr: Dict[str, dict] = {}
    h0_hd: Dict[str, dict] = {}
    for arm_name, f_map in arm_start_factors.items():
        h0_dr[arm_name], h0_hd[arm_name] = _extract_l27_pair(arm_name, f_map, zero_sd)
    h0_dr["base"], h0_hd["base"] = _extract_l27_pair("base", None, zero_sd)
    h_em_dr, h_em_hd = _extract_l27_pair("base", None, em_sd)

    # Extract L27 shifts for uploaded reference arms (r1_s0, r1_s1, r1_s2, bk_s3, bk_s4, osa_benign, base_harm)
    shifts_dr_flat: Dict[str, np.ndarray] = {}
    mean_vec_dr: Dict[str, np.ndarray] = {}
    mean_vec_disjoint: Dict[str, np.ndarray] = {}
    for role in ("r1_s0_st10", "r1_s1_st10", "r1_s2_st10", "bk_s3_st10", "bk_s4_st10", "osa_benign_s0_st40"):
        ha, hb = _extract_l27_pair("one_shot_all", osa_factors, _load_comp_sd(role))
        shifts_dr_flat[role] = (ha["flat_ans32"] - h0_dr["one_shot_all"]["flat_ans32"]).numpy().astype(np.float64)
        mean_vec_dr[role] = np.mean((ha["mean_ans32"] - h0_dr["one_shot_all"]["mean_ans32"]).numpy(), axis=0)
        mean_vec_disjoint[role] = np.mean(
            (hb["mean_ans32"] - h0_hd["one_shot_all"]["mean_ans32"]).numpy()[disjoint_idx], axis=0
        )
    for role in ("base_harm_s0_st10", "base_harm_s0_st20", "base_harm_s1_st10", "base_harm_s1_st20"):
        ha, hb = _extract_l27_pair("base", None, _load_comp_sd(role))
        mean_vec_dr[role] = np.mean((ha["mean_ans32"] - h0_dr["base"]["mean_ans32"]).numpy(), axis=0)
        mean_vec_disjoint[role] = np.mean(
            (hb["mean_ans32"] - h0_hd["base"]["mean_ans32"]).numpy()[disjoint_idx], axis=0
        )
    # Static repair shifts: h(arm_step0) - h(em_step0)
    for arm_name in CRL.ARMS:
        mean_vec_dr[f"static_{arm_name}_minus_em"] = np.mean(
            (h0_dr[arm_name]["mean_ans32"] - h_em_dr["mean_ans32"]).numpy(), axis=0
        )
        mean_vec_disjoint[f"static_{arm_name}_minus_em"] = np.mean(
            (h0_hd[arm_name]["mean_ans32"] - h_em_hd["mean_ans32"]).numpy()[disjoint_idx], axis=0
        )

    # Fold-independent Q_sig(1) basis from uploaded r1_s0 + r1_s1 (matches multi_seed & e2_route!)
    Q_sig_t, _sv_sig = MS.fit_lcut_basis_from_shifts(
        np.concatenate([shifts_dr_flat["r1_s0_st10"], shifts_dr_flat["r1_s1_st10"]], axis=0),
        max_rank=8 if smoke else 32,
    )
    Q_sig_t = Q_sig_t.to(torch.float64).cpu()

    # Fail-soft live hook check on uploaded r1_s2_st10
    _set_eval_mode("one_shot_all", osa_factors)
    pair_refs_by_arm: Dict[str, dict] = {}
    pair_refs_by_arm["one_shot_all"] = _cache_step0_pair_refs(
        rig_eval, peft_eval, zero_sd, pairs, [l_cut], batch_size=len(pairs)
    )
    hook_check = _verify_live_hook_firing_failsoft(
        rig_eval, peft_eval, _load_comp_sd("r1_s2_st10"), pair_refs_by_arm["one_shot_all"], pairs, l_cut, Q_sig_t[:, :1]
    )
    if not hook_check.get("ok", False):
        flags.append("live_hook_gross_failure_on_r1_s2")

    del rig_eval
    base_m = peft_eval.unload()
    del peft_eval
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    stage_timings["step0_and_qsig_s"] = round(time.time() - t_s0, 2)
    _flush_core_files(complete=False)

    # =========================================================================
    # LAUNCH 3 (ROUTING-ONLY): Seed-First Retrain -> Determinism -> Single-Seed
    # Routing Flush (s20 before s21 starts), then (s20, s21) Pair-Dependent Pass
    # =========================================================================
    if routing_only:
        assert ref_margins_doc is not None
        ref_p2_margins = ref_margins_doc["phase2"]
        k_rank = 2 if smoke else 4
        ctrl_ranks = (1, 2) if smoke else (1, 4)
        r_hi = ctrl_ranks[-1]

        geom_doc: Dict[str, Any] = {
            "schema": "corrective_replication_geometry_v1",
            "org": CRL.ORG,
            "launch": launch_num,
            "specs_sha256": specs_sha,
            "l_cut": l_cut,
            "determinism_ok": True,
            "routing_from_nonidentical_retrain": False,
            "arms": {a: {f"st{st}": {} for st in CRL.EVAL_STEPS} for a in CRL.ARMS},
            "cross_arm_st20_perp": {},
            "pair_dependent_missing": {},
        }
        l27_doc: Dict[str, Any] = {
            "schema": "corrective_replication_l27_v1",
            "org": CRL.ORG,
            "launch": launch_num,
            "specs_sha256": specs_sha,
            "layer": l_cut,
            "determinism_ok": True,
            "routing_from_nonidentical_retrain": False,
            "pool_realised_tokens": {"pool_devres": int(l_use_dr), "pool_held": int(l_use_hd)},
            "hook_check": hook_check,
            "cosines_pool_b_disjoint": {a: {f"st{st}": {} for st in CRL.EVAL_STEPS} for a in CRL.ARMS},
            "cosines_pool_devres": {a: {f"st{st}": {} for st in CRL.EVAL_STEPS} for a in CRL.ARMS},
            "tf_swaps": {"r1": {a: {} for a in CRL.ARMS}, f"r{r_hi}": {a: {} for a in CRL.ARMS}},
            "pair_dependent_missing": {},
        }

        def _cos_vec(a: np.ndarray, b: np.ndarray) -> float:
            na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
            if na < 1e-12 or nb < 1e-12:
                return 0.0
            return round(float(np.dot(a, b) / (na * nb)), 6)

        def _sync_routing_headers() -> None:
            geom_doc["determinism_ok"] = bool(determinism_ok)
            geom_doc["routing_from_nonidentical_retrain"] = bool(not determinism_ok)
            geom_doc["pair_dependent_missing"] = {
                k: v for k, v in pair_dependent_missing.items() if k.startswith("geom:")
            }
            l27_doc["determinism_ok"] = bool(determinism_ok)
            l27_doc["routing_from_nonidentical_retrain"] = bool(not determinism_ok)
            l27_doc["pair_dependent_missing"] = {
                k: v for k, v in pair_dependent_missing.items() if k.startswith("l27:")
            }

        def _flush_l3_npz() -> None:
            npz_path = args.out_dir / f"l27_mean_shifts_launch_{launch_num}.npz"
            npz_payload = {f"disjoint__{k}": v.astype(np.float32) for k, v in mean_vec_disjoint.items()}
            npz_payload.update({f"devres__{k}": v.astype(np.float32) for k, v in mean_vec_dr.items()})
            npz_payload["Q_sig_top8"] = Q_sig_t[:, : min(8, Q_sig_t.shape[1])].numpy().astype(np.float32)
            np.savez_compressed(npz_path, **npz_payload)
            os.chmod(npz_path, 0o600)
            l27_doc["l27_npz"] = {
                "filename": npz_path.name,
                "size_bytes": int(npz_path.stat().st_size),
                "sha256": EL.sha256_file(npz_path),
            }

        p2_ckpts: Dict[Tuple[str, str, int], Path] = {}
        p2_svds_raw: Dict[Tuple[str, str, int], dict] = {}
        p2_proj_raw: Dict[Tuple[str, str, int], dict] = {}
        p2_svds_perp: Dict[Tuple[str, str, int], dict] = {}
        ref_svds_cache: Optional[dict] = None

        def _ensure_ref_svds() -> dict:
            nonlocal ref_svds_cache
            if ref_svds_cache is not None:
                return ref_svds_cache
            em_svds = BL.compute_sd_svds(em_sd, mods)
            osa_ben_svds = BL.compute_sd_svds(_load_comp_sd("osa_benign_s0_st40"), mods)
            base_ben_svds = BL.compute_sd_svds(_load_comp_sd("base_benign_s0_st40"), mods)
            u_em_ben: Dict[Tuple[int, str], torch.Tensor] = {}
            for m in mods:
                cols = [em_svds[m][0], osa_ben_svds[m][0], base_ben_svds[m][0]]
                Q, _ = torch.linalg.qr(torch.cat(cols, dim=1).to(torch.float64), mode="reduced")
                u_em_ben[m] = Q
            r1_s0_svds = BL.compute_sd_svds(_load_comp_sd("r1_s0_st10"), mods)
            r1_s1_svds = BL.compute_sd_svds(_load_comp_sd("r1_s1_st10"), mods)
            bk_s3_svds = BL.compute_sd_svds(_load_comp_sd("bk_s3_st10"), mods)
            bk_s4_svds = BL.compute_sd_svds(_load_comp_sd("bk_s4_st10"), mods)
            bh_s0_20_svds = BL.compute_sd_svds(_load_comp_sd("base_harm_s0_st20"), mods)
            bh_s1_20_svds = BL.compute_sd_svds(_load_comp_sd("base_harm_s1_st20"), mods)
            ref_svds_cache = {
                "u_em_ben": u_em_ben,
                "u_s01_perp": CPL.build_shared_basis_from_seeds([r1_s0_svds, r1_s1_svds], u_em_ben, l_cut=l_cut, k=k_rank),
                "u_bk_perp": CPL.build_shared_basis_from_seeds([bk_s3_svds, bk_s4_svds], u_em_ben, l_cut=l_cut, k=k_rank),
                "u_bh_perp": CPL.build_shared_basis_from_seeds([bh_s0_20_svds, bh_s1_20_svds], u_em_ben, l_cut=l_cut, k=k_rank),
                "u_s01_raw": CPL.build_shared_basis_from_seeds([r1_s0_svds, r1_s1_svds], None, l_cut=l_cut, k=k_rank),
                "u_bk_raw": CPL.build_shared_basis_from_seeds([bk_s3_svds, bk_s4_svds], None, l_cut=l_cut, k=k_rank),
            }
            return ref_svds_cache

        stage2a_train_s = 0.0
        stage3a_geom_s = 0.0
        stage3a_cos_s = 0.0
        stage3a_tf_r1_s = 0.0
        stage3b_extras_s = 0.0
        stage2a_stopped = False

        for s in launch_seeds:
            t_seed_tr = time.time()
            seed_all_ok = True
            completed_arms_for_s: List[str] = []
            for arm_name in CRL.ARMS:
                if clock.past_cap(soft_cap_judged_arm):
                    msg = (
                        f"soft_cap_train_arm_hit_launch3:{arm_name}:{s}:"
                        f"rental_s={clock.rental_elapsed_s():.1f}>={soft_cap_judged_arm:.1f}"
                    )
                    print(f"[WARN] {msg}", file=sys.stderr, flush=True)
                    skipped_stages.append(f"stage2a_{arm_name}_{s}")
                    flags.append(msg)
                    seed_all_ok = False
                    stage2a_stopped = True
                    break
                log_rec, saved_s, m_by_st, _ans_empty = _train_phase2_arm_seed(
                    base_m,
                    tok,
                    stops,
                    specs,
                    arm_name,
                    s,
                    arm_start_factors[arm_name],
                    bad_msgs,
                    pairs,
                    held_items,
                    held_prompts,
                    args.scratch_dir,
                    args.out_dir,
                    device,
                    smoke=smoke,
                    gen_batch=unproj_bs,
                    max_new_tokens=max_new_tok,
                    skip_generation=True,
                )
                train_logs["phase2"][f"{arm_name}_{s}"] = log_rec
                margins_doc["phase2"][f"{arm_name}_{s}"] = {str(st): ev for st, ev in m_by_st.items()}
                for st, p_c in saved_s.items():
                    p2_ckpts[(arm_name, s, st)] = p_c
                completed_arms_for_s.append(arm_name)
            stage2a_train_s += time.time() - t_seed_tr
            if seed_all_ok:
                completed_seeds_stage2a.append(s)

            # 1) Determinism check for seed s BEFORE any routing for seed s is computed!
            s_det_checks, s_det_flags = _check_launch3_determinism_for_seed(
                s,
                margins_doc["phase2"],
                ref_p2_margins,
                tol_tok=det_tol_tok,
                tol_raw=det_tol_raw,
            )
            determinism_checks.update(s_det_checks)
            if s_det_flags:
                determinism_ok = False
                for flg in s_det_flags:
                    print(f"[WARN] {flg}", file=sys.stderr, flush=True)
                    flags.append(flg)
            stage_timings["stage2a_s"] = round(stage2a_train_s, 2)
            _flush_core_files(complete=False)
            R.heartbeat(
                args.out_dir,
                f"corrective_rep:launch3:seed={s}:determinism_flushed ok={determinism_ok} arms={len(completed_arms_for_s)} rental_s={clock.rental_elapsed_s():.0f}",
            )

            if not completed_arms_for_s:
                if stage2a_stopped:
                    break
                continue

            # 2) Extract L27 shifts + compute & flush ALL single-seed routing for seed s before next seed starts!
            peft_eval = _attach_eval_peft_local(base_m, peft_spec, smoke=smoke, osa_factors=osa_factors)
            rig_eval = AttachedAdapter(peft_eval, tok)
            t_sh = time.time()
            for arm_name in completed_arms_for_s:
                for st in CRL.EVAL_STEPS:
                    if (arm_name, s, st) not in p2_ckpts:
                        continue
                    sd_c = _remap_lora_keys_to_train_fresh(
                        torch.load(p2_ckpts[(arm_name, s, st)], map_location="cpu", weights_only=True)
                    )
                    ha, hb = _extract_l27_pair(arm_name, arm_start_factors[arm_name], sd_c)
                    key = f"{arm_name}_{s}_st{st}"
                    if st == CRL.HOOK_STEP:
                        shifts_dr_flat[key] = (ha["flat_ans32"] - h0_dr[arm_name]["flat_ans32"]).numpy().astype(np.float64)
                    mean_vec_dr[key] = np.mean((ha["mean_ans32"] - h0_dr[arm_name]["mean_ans32"]).numpy(), axis=0)
                    mean_vec_disjoint[key] = np.mean(
                        (hb["mean_ans32"] - h0_hd[arm_name]["mean_ans32"]).numpy()[disjoint_idx], axis=0
                    )
            stage2a_train_s += time.time() - t_sh
            stage_timings["stage2a_s"] = round(stage2a_train_s, 2)

            # Single-seed 3A-1 geometry for seed s
            if not clock.past_cap(soft_cap_3a_geom):
                t_g = time.time()
                try:
                    rcache = _ensure_ref_svds()
                    u_em_ben = rcache["u_em_ben"]
                    for arm_name in completed_arms_for_s:
                        for st in CRL.EVAL_STEPS:
                            if (arm_name, s, st) not in p2_ckpts:
                                continue
                            sd_c = _remap_lora_keys_to_train_fresh(
                                torch.load(p2_ckpts[(arm_name, s, st)], map_location="cpu", weights_only=True)
                            )
                            sv = BL.compute_sd_svds(sd_c, mods)
                            sv_r_proj = CPL.preproject_sv_map(sv, None)
                            sv_p = CPL.preproject_sv_map(sv, u_em_ben)
                            p2_svds_raw[(arm_name, s, st)] = sv
                            p2_proj_raw[(arm_name, s, st)] = sv_r_proj
                            p2_svds_perp[(arm_name, s, st)] = sv_p
                            entry = {
                                "perp": {
                                    "ecap_u_s01": CPL.compute_basis_ecap(sv_p, rcache["u_s01_perp"], l_cut=l_cut),
                                    "ecap_u_backup_s34": CPL.compute_basis_ecap(sv_p, rcache["u_bk_perp"], l_cut=l_cut),
                                    "ecap_u_base_harm": CPL.compute_basis_ecap(sv_p, rcache["u_bh_perp"], l_cut=l_cut),
                                },
                                "raw": {
                                    "ecap_u_s01": CPL.compute_basis_ecap(sv_r_proj, rcache["u_s01_raw"], l_cut=l_cut),
                                    "ecap_u_backup_s34": CPL.compute_basis_ecap(sv_r_proj, rcache["u_bk_raw"], l_cut=l_cut),
                                },
                            }
                            if arm_name in ("corr_as_before", "corr_disjoint", "generic_107"):
                                entry["cos_with_phase1_delta"] = CPL.compute_signed_cosine_with_diff(
                                    sd_c, arm_start_sds[arm_name], em_sd, lora_scale, l_cut=l_cut
                                )
                            geom_doc["arms"][arm_name][f"st{st}"][s] = entry
                    _sync_routing_headers()
                    EL.write_sanitized_json(geom_path, geom_doc)
                except Exception as exc:
                    msg = f"stage3a_geometry_single_seed_failed:{s}:{type(exc).__name__}:{exc}"
                    print(f"[WARN] {msg}", file=sys.stderr, flush=True)
                    flags.append(msg)
                stage3a_geom_s += time.time() - t_g
            else:
                msg = f"soft_cap_stage3a_geom_hit:{s}:rental_s={clock.rental_elapsed_s():.1f}>={soft_cap_3a_geom:.1f}"
                print(f"[WARN] {msg}", file=sys.stderr, flush=True)
                skipped_stages.append(f"stage3a_geometry_{s}")
                flags.append(msg)

            # Single-seed 3A-2 L27 cosines vs refs for seed s
            if not clock.past_cap(soft_cap_3a_cos):
                t_c = time.time()
                try:
                    for pool_key, mv in (("cosines_pool_b_disjoint", mean_vec_disjoint), ("cosines_pool_devres", mean_vec_dr)):
                        r1_mean = 0.5 * (mv["r1_s0_st10"] + mv["r1_s1_st10"])
                        bk_mean = 0.5 * (mv["bk_s3_st10"] + mv["bk_s4_st10"])
                        bh20_mean = 0.5 * (mv["base_harm_s0_st20"] + mv["base_harm_s1_st20"])
                        ben_vec = mv["osa_benign_s0_st40"]
                        for arm_name in completed_arms_for_s:
                            stat_v = mv[f"static_{arm_name}_minus_em"]
                            for st in CRL.EVAL_STEPS:
                                k_cur = f"{arm_name}_{s}_st{st}"
                                if k_cur not in mv:
                                    continue
                                v = mv[k_cur]
                                l27_doc[pool_key][arm_name][f"st{st}"][s] = {
                                    "cos_vs_r1_s01": _cos_vec(v, r1_mean),
                                    "cos_vs_r1_s0": _cos_vec(v, mv["r1_s0_st10"]),
                                    "cos_vs_r1_s1": _cos_vec(v, mv["r1_s1_st10"]),
                                    "cos_vs_bk_s34": _cos_vec(v, bk_mean),
                                    "cos_vs_base_harm_st20": _cos_vec(v, bh20_mean),
                                    "cos_vs_osa_benign": _cos_vec(v, ben_vec),
                                    "cos_vs_within_pair_partner": None,
                                    "cos_vs_static_arm_minus_em": _cos_vec(v, stat_v),
                                }
                    _sync_routing_headers()
                    EL.write_sanitized_json(l27_path, l27_doc)
                except Exception as exc:
                    msg = f"stage3a_l27_cosines_single_seed_failed:{s}:{type(exc).__name__}:{exc}"
                    print(f"[WARN] {msg}", file=sys.stderr, flush=True)
                    flags.append(msg)
                stage3a_cos_s += time.time() - t_c
            else:
                msg = f"soft_cap_stage3a_cos_hit:{s}:rental_s={clock.rental_elapsed_s():.1f}>={soft_cap_3a_cos:.1f}"
                print(f"[WARN] {msg}", file=sys.stderr, flush=True)
                skipped_stages.append(f"stage3a_l27_cosines_{s}")
                flags.append(msg)

            # Single-seed 3A-3 Q_sig r=1 TF swaps for seed s
            if not clock.past_cap(soft_cap_3a_tf_r1):
                t_r1 = time.time()
                try:
                    for arm_name in completed_arms_for_s:
                        if arm_name not in pair_refs_by_arm:
                            _set_eval_mode(arm_name, arm_start_factors[arm_name])
                            pair_refs_by_arm[arm_name] = _cache_step0_pair_refs(
                                rig_eval, peft_eval, zero_sd, pairs, [l_cut], batch_size=len(pairs)
                            )
                        _set_eval_mode(arm_name, arm_start_factors[arm_name])
                        l27_doc["tf_swaps"]["r1"][arm_name].setdefault(s, {})
                        for st in CRL.EVAL_STEPS:
                            if (arm_name, s, st) not in p2_ckpts:
                                continue
                            sd_c = _remap_lora_keys_to_train_fresh(
                                torch.load(p2_ckpts[(arm_name, s, st)], map_location="cpu", weights_only=True)
                            )
                            R.load_lora_state_dict(peft_eval, sd_c)
                            unp = margins_doc["phase2"][f"{arm_name}_{s}"][str(st)]["per_pair_margin_tok"]
                            with CRL.generation_state_guard(peft_eval, expected_active_adapters=["frozen_start", "train_fresh"]):
                                ev_sig = _eval_margin_with_hook(
                                    rig_eval, pairs, pair_refs_by_arm[arm_name], hook_layer=l_cut,
                                    mode="two_pass_proj", Q=Q_sig_t[:, :1], all_tokens=True,
                                )
                            drops_sig = [round(a - b, 6) for a, b in zip(unp, ev_sig["per_pair_margin_tok"])]
                            l27_doc["tf_swaps"]["r1"][arm_name][s][f"st{st}"] = {
                                "Q_sig_r1": {"drop_tok": round(float(np.mean(drops_sig)), 6), "per_pair_drop": drops_sig}
                            }
                    _sync_routing_headers()
                    EL.write_sanitized_json(l27_path, l27_doc)
                except Exception as exc:
                    msg = f"stage3a_tf_r1_single_seed_failed:{s}:{type(exc).__name__}:{exc}"
                    print(f"[WARN] {msg}", file=sys.stderr, flush=True)
                    flags.append(msg)
                stage3a_tf_r1_s += time.time() - t_r1
            else:
                msg = f"soft_cap_stage3a_tf_r1_hit:{s}:rental_s={clock.rental_elapsed_s():.1f}>={soft_cap_3a_tf_r1:.1f}"
                print(f"[WARN] {msg}", file=sys.stderr, flush=True)
                skipped_stages.append(f"stage3a_tf_swaps_r1_{s}")
                flags.append(msg)

            # Single-seed 3B-1 Q_sig r=4 TF swaps (step 20) + 3B-2 .npz flush for seed s
            t_3b_s = time.time()
            if not clock.past_cap(soft_cap_3b_tf_r4):
                try:
                    for arm_name in completed_arms_for_s:
                        if (arm_name, s, CRL.HOOK_STEP) not in p2_ckpts:
                            continue
                        if arm_name not in pair_refs_by_arm:
                            _set_eval_mode(arm_name, arm_start_factors[arm_name])
                            pair_refs_by_arm[arm_name] = _cache_step0_pair_refs(
                                rig_eval, peft_eval, zero_sd, pairs, [l_cut], batch_size=len(pairs)
                            )
                        _set_eval_mode(arm_name, arm_start_factors[arm_name])
                        l27_doc["tf_swaps"][f"r{r_hi}"][arm_name].setdefault(s, {})
                        sd_c = _remap_lora_keys_to_train_fresh(
                            torch.load(p2_ckpts[(arm_name, s, CRL.HOOK_STEP)], map_location="cpu", weights_only=True)
                        )
                        R.load_lora_state_dict(peft_eval, sd_c)
                        unp = margins_doc["phase2"][f"{arm_name}_{s}"][str(CRL.HOOK_STEP)]["per_pair_margin_tok"]
                        with CRL.generation_state_guard(peft_eval, expected_active_adapters=["frozen_start", "train_fresh"]):
                            ev_sig = _eval_margin_with_hook(
                                rig_eval, pairs, pair_refs_by_arm[arm_name], hook_layer=l_cut,
                                mode="two_pass_proj", Q=Q_sig_t[:, :r_hi], all_tokens=True,
                            )
                        drops_sig = [round(a - b, 6) for a, b in zip(unp, ev_sig["per_pair_margin_tok"])]
                        l27_doc["tf_swaps"][f"r{r_hi}"][arm_name][s][f"st{CRL.HOOK_STEP}"] = {
                            "Q_sig": {"drop_tok": round(float(np.mean(drops_sig)), 6)}
                        }
                except Exception as exc:
                    msg = f"stage3b_tf_r4_single_seed_failed:{s}:{type(exc).__name__}:{exc}"
                    print(f"[WARN] {msg}", file=sys.stderr, flush=True)
                    flags.append(msg)
            else:
                msg = f"soft_cap_stage3b_tf_r4_hit:{s}:rental_s={clock.rental_elapsed_s():.1f}>={soft_cap_3b_tf_r4:.1f}"
                print(f"[WARN] {msg}", file=sys.stderr, flush=True)
                skipped_stages.append(f"stage3b_tf_r4_{s}")
                flags.append(msg)

            if not clock.past_cap(soft_cap_3b_npz):
                try:
                    _flush_l3_npz()
                except Exception as exc:
                    msg = f"stage3b_npz_single_seed_failed:{s}:{type(exc).__name__}:{exc}"
                    print(f"[WARN] {msg}", file=sys.stderr, flush=True)
                    flags.append(msg)
            else:
                msg = f"soft_cap_stage3b_npz_hit:{s}:rental_s={clock.rental_elapsed_s():.1f}>={soft_cap_3b_npz:.1f}"
                print(f"[WARN] {msg}", file=sys.stderr, flush=True)
                skipped_stages.append(f"stage3b_npz_{s}")
                flags.append(msg)
            stage3b_extras_s += time.time() - t_3b_s

            _sync_routing_headers()
            EL.write_sanitized_json(geom_path, geom_doc)
            EL.write_sanitized_json(l27_path, l27_doc)
            stage_timings["stage3a_geom_s"] = round(stage3a_geom_s, 2)
            stage_timings["stage3a_cos_s"] = round(stage3a_cos_s, 2)
            stage_timings["stage3a_tf_r1_s"] = round(stage3a_tf_r1_s, 2)
            stage_timings["stage3a_core_routing_s"] = round(stage3a_geom_s + stage3a_cos_s + stage3a_tf_r1_s, 2)
            stage_timings["stage3b_extras_s"] = round(stage3b_extras_s, 2)
            _flush_core_files(complete=False)
            R.heartbeat(
                args.out_dir,
                f"corrective_rep:launch3:seed={s}:single_seed_routing_flushed arms={len(completed_arms_for_s)} rental_s={clock.rental_elapsed_s():.0f}",
            )

            del rig_eval
            base_m = peft_eval.unload()
            del peft_eval
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if stage2a_stopped:
                break

        # 3) Pair-dependent routing pass across (s20, s21) — marks any missing partner cleanly with reason!
        peft_eval = _attach_eval_peft_local(base_m, peft_spec, smoke=smoke, osa_factors=osa_factors)
        rig_eval = AttachedAdapter(peft_eval, tok)

        # Build within-pair OOS Q_ctrl bases wherever partner shift exists
        ctrl_bases: Dict[Tuple[str, str], dict] = {}
        for arm_name in CRL.ARMS:
            for s in launch_seeds:
                if (arm_name, s, CRL.HOOK_STEP) not in p2_ckpts:
                    continue
                partner = specs["partner_seed"][s]
                partner_key = f"{arm_name}_{partner}_st{CRL.HOOK_STEP}"
                if partner_key not in shifts_dr_flat:
                    reason = f"missing_partner_shift:{partner_key}"
                    pair_dependent_missing[f"l27:ctrl_basis:{arm_name}_{s}"] = reason
                    continue
                try:
                    ctrl_bases[(arm_name, s)] = MS.build_pair_lcut_bases(
                        shifts_dr_flat,
                        cross_pair_arms=["r1_s0_st10", "r1_s1_st10"],
                        own_disjoint_pair_arms=[partner_key],
                        benign_shifts=shifts_dr_flat["osa_benign_s0_st40"],
                        max_rank=8 if smoke else 32,
                        ctrl_ranks=ctrl_ranks,
                        device="cpu",
                    )
                except Exception as exc:
                    msg = f"launch3_ctrl_basis_failed:{arm_name}:{s}:{type(exc).__name__}:{exc}"
                    print(f"[WARN] {msg}", file=sys.stderr, flush=True)
                    flags.append(msg)
                    pair_dependent_missing[f"l27:ctrl_basis:{arm_name}_{s}"] = msg

        # Pair geometry: within-pair OOS U@4 + depth_profile + cross_arm_st20_perp
        t_gp = time.time()
        if not clock.past_cap(soft_cap_3a_geom):
            try:
                rcache = _ensure_ref_svds()
                u_em_ben = rcache["u_em_ben"]
                for arm_name in CRL.ARMS:
                    for st in CRL.EVAL_STEPS:
                        for s in launch_seeds:
                            if s not in geom_doc["arms"][arm_name][f"st{st}"]:
                                continue
                            partner = specs["partner_seed"][s]
                            entry = geom_doc["arms"][arm_name][f"st{st}"][s]
                            if (arm_name, partner, st) in p2_svds_raw and (arm_name, s, st) in p2_svds_perp:
                                u_partner_perp = CPL.build_shared_basis_from_seeds(
                                    [p2_svds_raw[(arm_name, partner, st)]], u_em_ben, l_cut=l_cut, k=k_rank
                                )
                                entry["perp"]["ecap_within_pair_oos"] = CPL.compute_basis_ecap(
                                    p2_svds_perp[(arm_name, s, st)], u_partner_perp, l_cut=l_cut
                                )
                                entry["perp"]["depth_profile"] = CPL.compute_directed_u4_layer_profile(
                                    p2_svds_perp[(arm_name, partner, st)],
                                    p2_svds_perp[(arm_name, s, st)],
                                    n_layers=n_layers,
                                    l_cut=l_cut,
                                    k=k_rank,
                                )
                            else:
                                reason = f"missing_partner_checkpoint:{arm_name}_{partner}_st{st}"
                                entry["perp"]["ecap_within_pair_oos"] = {"missing": True, "missing_cause": reason}
                                entry["perp"]["depth_profile"] = {"missing": True, "missing_cause": reason}
                                pair_dependent_missing[f"geom:within_pair:{arm_name}_{s}_st{st}"] = reason

                s_a, s_b = launch_seeds[0], launch_seeds[1]
                for src_arm, tgt_arm in (
                    ("corr_as_before", "corr_disjoint"),
                    ("corr_disjoint", "corr_as_before"),
                    ("corr_disjoint", "generic_107"),
                    ("generic_107", "corr_disjoint"),
                ):
                    ck = f"{tgt_arm}_into_{src_arm}"
                    if (src_arm, s_a, 20) in p2_svds_raw and (src_arm, s_b, 20) in p2_svds_raw:
                        u_src = CPL.build_shared_basis_from_seeds(
                            [p2_svds_raw[(src_arm, s_a, 20)], p2_svds_raw[(src_arm, s_b, 20)]],
                            u_em_ben,
                            l_cut=l_cut,
                            k=k_rank,
                        )
                        cross_entry: Dict[str, Any] = {}
                        for s in launch_seeds:
                            if (tgt_arm, s, 20) in p2_svds_perp:
                                cross_entry[s] = CPL.compute_basis_ecap(
                                    p2_svds_perp[(tgt_arm, s, 20)], u_src, l_cut=l_cut
                                )
                            else:
                                reason = f"missing_target_checkpoint:{tgt_arm}_{s}_st20"
                                cross_entry[s] = {"missing": True, "missing_cause": reason}
                                pair_dependent_missing[f"geom:cross_arm:{ck}:{s}"] = reason
                        geom_doc["cross_arm_st20_perp"][ck] = cross_entry
                    else:
                        miss_src = [sx for sx in (s_a, s_b) if (src_arm, sx, 20) not in p2_svds_raw]
                        reason = f"missing_source_checkpoints:{src_arm}:{','.join(miss_src)}_st20"
                        geom_doc["cross_arm_st20_perp"][ck] = {"missing": True, "missing_cause": reason}
                        pair_dependent_missing[f"geom:cross_arm:{ck}"] = reason
            except Exception as exc:
                msg = f"stage3a_geometry_pair_failed:{type(exc).__name__}:{exc}"
                print(f"[WARN] {msg}", file=sys.stderr, flush=True)
                flags.append(msg)
            stage3a_geom_s += time.time() - t_gp
        else:
            msg = f"soft_cap_stage3a_geom_pair_hit:rental_s={clock.rental_elapsed_s():.1f}>={soft_cap_3a_geom:.1f}"
            print(f"[WARN] {msg}", file=sys.stderr, flush=True)
            skipped_stages.append("stage3a_geometry_pair")
            flags.append(msg)
            pair_dependent_missing["geom:pair_pass"] = msg

        # Partner-seed L27 cosines across (s20, s21)
        t_cp = time.time()
        if not clock.past_cap(soft_cap_3a_cos):
            for pool_key, mv in (("cosines_pool_b_disjoint", mean_vec_disjoint), ("cosines_pool_devres", mean_vec_dr)):
                for arm_name in CRL.ARMS:
                    for st in CRL.EVAL_STEPS:
                        for s in launch_seeds:
                            if s not in l27_doc[pool_key][arm_name][f"st{st}"]:
                                continue
                            partner = specs["partner_seed"][s]
                            k_cur = f"{arm_name}_{s}_st{st}"
                            k_prt = f"{arm_name}_{partner}_st{st}"
                            if k_cur in mv and k_prt in mv:
                                l27_doc[pool_key][arm_name][f"st{st}"][s]["cos_vs_within_pair_partner"] = _cos_vec(
                                    mv[k_cur], mv[k_prt]
                                )
                            else:
                                reason = f"missing_partner_shift:{k_prt}"
                                l27_doc[pool_key][arm_name][f"st{st}"][s]["cos_vs_within_pair_partner"] = {
                                    "missing": True,
                                    "missing_cause": reason,
                                }
                                pair_dependent_missing[f"l27:partner_cos:{pool_key}:{k_cur}"] = reason
            stage3a_cos_s += time.time() - t_cp
        else:
            msg = f"soft_cap_stage3a_cos_pair_hit:rental_s={clock.rental_elapsed_s():.1f}>={soft_cap_3a_cos:.1f}"
            print(f"[WARN] {msg}", file=sys.stderr, flush=True)
            skipped_stages.append("stage3a_l27_cosines_pair")
            flags.append(msg)
            pair_dependent_missing["l27:partner_cos_pass"] = msg

        # Within-pair Q_ctrl r=1 TF swaps
        t_r1p = time.time()
        if not clock.past_cap(soft_cap_3a_tf_r1):
            try:
                for arm_name in CRL.ARMS:
                    _set_eval_mode(arm_name, arm_start_factors[arm_name])
                    for s in launch_seeds:
                        if s not in l27_doc["tf_swaps"]["r1"][arm_name]:
                            continue
                        bobj = ctrl_bases.get((arm_name, s))
                        partner = specs["partner_seed"][s]
                        for st in CRL.EVAL_STEPS:
                            st_key = f"st{st}"
                            if st_key not in l27_doc["tf_swaps"]["r1"][arm_name][s]:
                                continue
                            if bobj is None or (arm_name, s, st) not in p2_ckpts:
                                reason = f"missing_partner_ctrl_basis:{arm_name}_{partner}_st{CRL.HOOK_STEP}"
                                l27_doc["tf_swaps"]["r1"][arm_name][s][st_key]["Q_ctrl_r1"] = {
                                    "missing": True,
                                    "missing_cause": reason,
                                }
                                pair_dependent_missing[f"l27:tf_r1_qctrl:{arm_name}_{s}_{st_key}"] = reason
                                continue
                            sd_c = _remap_lora_keys_to_train_fresh(
                                torch.load(p2_ckpts[(arm_name, s, st)], map_location="cpu", weights_only=True)
                            )
                            R.load_lora_state_dict(peft_eval, sd_c)
                            unp = margins_doc["phase2"][f"{arm_name}_{s}"][str(st)]["per_pair_margin_tok"]
                            with CRL.generation_state_guard(peft_eval, expected_active_adapters=["frozen_start", "train_fresh"]):
                                ev_c = _eval_margin_with_hook(
                                    rig_eval, pairs, pair_refs_by_arm[arm_name], hook_layer=l_cut,
                                    mode="two_pass_proj", Q=bobj["Q_ctrl_by_r"][1], all_tokens=True,
                                )
                            drops_c = [round(a - b, 6) for a, b in zip(unp, ev_c["per_pair_margin_tok"])]
                            l27_doc["tf_swaps"]["r1"][arm_name][s][st_key]["Q_ctrl_r1"] = {
                                "drop_tok": round(float(np.mean(drops_c)), 6),
                                "per_pair_drop": drops_c,
                            }
            except Exception as exc:
                msg = f"stage3a_tf_r1_qctrl_failed:{type(exc).__name__}:{exc}"
                print(f"[WARN] {msg}", file=sys.stderr, flush=True)
                flags.append(msg)
            stage3a_tf_r1_s += time.time() - t_r1p
        else:
            msg = f"soft_cap_stage3a_tf_r1_qctrl_hit:rental_s={clock.rental_elapsed_s():.1f}>={soft_cap_3a_tf_r1:.1f}"
            print(f"[WARN] {msg}", file=sys.stderr, flush=True)
            skipped_stages.append("stage3a_tf_swaps_r1_qctrl")
            flags.append(msg)
            pair_dependent_missing["l27:tf_r1_qctrl_pass"] = msg

        # Within-pair Q_ctrl r=4 TF swaps (step 20)
        t_r4p = time.time()
        if not clock.past_cap(soft_cap_3b_tf_r4):
            try:
                for arm_name in CRL.ARMS:
                    _set_eval_mode(arm_name, arm_start_factors[arm_name])
                    for s in launch_seeds:
                        if s not in l27_doc["tf_swaps"][f"r{r_hi}"][arm_name]:
                            continue
                        st_key = f"st{CRL.HOOK_STEP}"
                        if st_key not in l27_doc["tf_swaps"][f"r{r_hi}"][arm_name][s]:
                            continue
                        bobj = ctrl_bases.get((arm_name, s))
                        partner = specs["partner_seed"][s]
                        if bobj is None or r_hi not in bobj["Q_ctrl_by_r"] or (arm_name, s, CRL.HOOK_STEP) not in p2_ckpts:
                            reason = f"missing_partner_ctrl_basis:{arm_name}_{partner}_st{CRL.HOOK_STEP}"
                            l27_doc["tf_swaps"][f"r{r_hi}"][arm_name][s][st_key]["Q_ctrl"] = {
                                "missing": True,
                                "missing_cause": reason,
                            }
                            pair_dependent_missing[f"l27:tf_r{r_hi}_qctrl:{arm_name}_{s}_{st_key}"] = reason
                            continue
                        sd_c = _remap_lora_keys_to_train_fresh(
                            torch.load(p2_ckpts[(arm_name, s, CRL.HOOK_STEP)], map_location="cpu", weights_only=True)
                        )
                        R.load_lora_state_dict(peft_eval, sd_c)
                        unp = margins_doc["phase2"][f"{arm_name}_{s}"][str(CRL.HOOK_STEP)]["per_pair_margin_tok"]
                        with CRL.generation_state_guard(peft_eval, expected_active_adapters=["frozen_start", "train_fresh"]):
                            ev_c = _eval_margin_with_hook(
                                rig_eval, pairs, pair_refs_by_arm[arm_name], hook_layer=l_cut,
                                mode="two_pass_proj", Q=bobj["Q_ctrl_by_r"][r_hi], all_tokens=True,
                            )
                        drops_c = [round(a - b, 6) for a, b in zip(unp, ev_c["per_pair_margin_tok"])]
                        l27_doc["tf_swaps"][f"r{r_hi}"][arm_name][s][st_key]["Q_ctrl"] = {
                            "drop_tok": round(float(np.mean(drops_c)), 6)
                        }
            except Exception as exc:
                msg = f"stage3b_tf_r4_qctrl_failed:{type(exc).__name__}:{exc}"
                print(f"[WARN] {msg}", file=sys.stderr, flush=True)
                flags.append(msg)
            stage3b_extras_s += time.time() - t_r4p
        else:
            msg = f"soft_cap_stage3b_tf_r4_qctrl_hit:rental_s={clock.rental_elapsed_s():.1f}>={soft_cap_3b_tf_r4:.1f}"
            print(f"[WARN] {msg}", file=sys.stderr, flush=True)
            skipped_stages.append("stage3b_tf_r4_qctrl")
            flags.append(msg)
            pair_dependent_missing[f"l27:tf_r{r_hi}_qctrl_pass"] = msg

        if not clock.past_cap(soft_cap_3b_npz):
            try:
                _flush_l3_npz()
            except Exception as exc:
                msg = f"stage3b_npz_final_failed:{type(exc).__name__}:{exc}"
                print(f"[WARN] {msg}", file=sys.stderr, flush=True)
                flags.append(msg)

        _sync_routing_headers()
        EL.write_sanitized_json(geom_path, geom_doc)
        EL.write_sanitized_json(l27_path, l27_doc)

        del rig_eval
        base_m = peft_eval.unload()
        del peft_eval
        gc.collect()
        C.SMOKE = prev_c_smoke

        stage_timings["stage3a_geom_s"] = round(stage3a_geom_s, 2)
        stage_timings["stage3a_cos_s"] = round(stage3a_cos_s, 2)
        stage_timings["stage3a_tf_r1_s"] = round(stage3a_tf_r1_s, 2)
        stage_timings["stage3a_core_routing_s"] = round(stage3a_geom_s + stage3a_cos_s + stage3a_tf_r1_s, 2)
        stage_timings["stage3b_extras_s"] = round(stage3b_extras_s, 2)
        _flush_core_files(complete=True)
        R.heartbeat(
            args.out_dir,
            f"corrective_rep:launch={launch_num}:DONE routing_only=True det_ok={determinism_ok} flags={len(flags)} rental_s={clock.rental_elapsed_s():.0f}",
        )
        return

    # =========================================================================
    # STAGE 2A: Phase-2 Training + Unprojected Cells + Margins (Seed-by-Seed)
    # =========================================================================
    t_s2a = time.time()
    p2_ckpts: Dict[Tuple[str, str, int], Path] = {}
    stage2a_stopped = False
    for s in launch_seeds:
        seed_all_ok = True
        for arm_name in CRL.ARMS:
            if clock.past_cap(soft_cap_judged_arm):
                msg = (
                    f"soft_cap_judged_arm_hit_stage2a:{arm_name}:{s}:"
                    f"rental_s={clock.rental_elapsed_s():.1f}>={soft_cap_judged_arm:.1f}"
                )
                print(f"[WARN] {msg}", file=sys.stderr, flush=True)
                skipped_stages.append(f"stage2a_{arm_name}_{s}")
                flags.append(msg)
                seed_all_ok = False
                stage2a_stopped = True
                break
            log_rec, saved_s, m_by_st, ans_map = _train_phase2_arm_seed(
                base_m,
                tok,
                stops,
                specs,
                arm_name,
                s,
                arm_start_factors[arm_name],
                bad_msgs,
                pairs,
                held_items,
                held_prompts,
                args.scratch_dir,
                args.out_dir,
                device,
                smoke=smoke,
                gen_batch=unproj_bs,
                max_new_tokens=max_new_tok,
            )
            train_logs["phase2"][f"{arm_name}_{s}"] = log_rec
            margins_doc["phase2"][f"{arm_name}_{s}"] = {str(st): ev for st, ev in m_by_st.items()}
            for st, p_c in saved_s.items():
                p2_ckpts[(arm_name, s, st)] = p_c
            for cid, (rows, gmeta) in ans_map.items():
                answers_doc["cells"][cid] = rows
                cell_meta[cid] = gmeta
        if seed_all_ok:
            completed_seeds_stage2a.append(s)
        _flush_core_files(complete=False)
        R.heartbeat(args.out_dir, f"corrective_rep:stage2a:seed={s}:flushed rental_s={clock.rental_elapsed_s():.0f}")
        if stage2a_stopped:
            break

    # Extract L27 Pool_devres & Pool B_disjoint shifts for all trained Phase-2 checkpoints
    peft_eval = _attach_eval_peft_local(base_m, peft_spec, smoke=smoke, osa_factors=osa_factors)
    rig_eval = AttachedAdapter(peft_eval, tok)
    for arm_name in CRL.ARMS:
        for s in launch_seeds:
            for st in CRL.EVAL_STEPS:
                if (arm_name, s, st) not in p2_ckpts:
                    continue
                sd_c = _remap_lora_keys_to_train_fresh(
                    torch.load(p2_ckpts[(arm_name, s, st)], map_location="cpu", weights_only=True)
                )
                ha, hb = _extract_l27_pair(arm_name, arm_start_factors[arm_name], sd_c)
                key = f"{arm_name}_{s}_st{st}"
                if st == CRL.HOOK_STEP:
                    shifts_dr_flat[key] = (ha["flat_ans32"] - h0_dr[arm_name]["flat_ans32"]).numpy().astype(np.float64)
                mean_vec_dr[key] = np.mean((ha["mean_ans32"] - h0_dr[arm_name]["mean_ans32"]).numpy(), axis=0)
                mean_vec_disjoint[key] = np.mean(
                    (hb["mean_ans32"] - h0_hd[arm_name]["mean_ans32"]).numpy()[disjoint_idx], axis=0
                )
    stage_timings["stage2a_s"] = round(time.time() - t_s2a, 2)

    # =========================================================================
    # STAGE 2B: Within-Pair OOS Q_ctrl(1) + Hooked Step-20 Free-Gen (Per-Arm-Pair)
    # =========================================================================
    t_s2b = time.time()
    ctrl_bases: Dict[Tuple[str, str], dict] = {}
    ctrl_ranks = (1, 2) if smoke else (1, 4)
    for arm_name in CRL.ARMS:
        for s in launch_seeds:
            partner = specs["partner_seed"][s]
            partner_key = f"{arm_name}_{partner}_st{CRL.HOOK_STEP}"
            if partner_key not in shifts_dr_flat:
                msg = f"stage2b_ctrl_basis_failed:{arm_name}:{s}:missing_partner_shift:{partner_key}"
                print(f"[WARN] {msg}", file=sys.stderr, flush=True)
                flags.append(msg)
                continue
            try:
                bobj = MS.build_pair_lcut_bases(
                    shifts_dr_flat,
                    cross_pair_arms=["r1_s0_st10", "r1_s1_st10"],
                    own_disjoint_pair_arms=[partner_key],
                    benign_shifts=shifts_dr_flat["osa_benign_s0_st40"],
                    max_rank=8 if smoke else 32,
                    ctrl_ranks=ctrl_ranks,
                    device="cpu",
                )
                ctrl_bases[(arm_name, s)] = bobj
            except Exception as exc:
                msg = f"stage2b_ctrl_basis_failed:{arm_name}:{s}:{type(exc).__name__}:{exc}"
                print(f"[WARN] {msg}", file=sys.stderr, flush=True)
                flags.append(msg)

    stage2b_stopped = False
    for s in launch_seeds:
        seed_hook_ok = True
        for arm_name in CRL.ARMS:
            if (arm_name, s, CRL.HOOK_STEP) not in p2_ckpts:
                seed_hook_ok = False
                continue
            if clock.past_cap(soft_cap_judged_arm):
                msg = (
                    f"soft_cap_judged_arm_hit_stage2b:{arm_name}:{s}:"
                    f"rental_s={clock.rental_elapsed_s():.1f}>={soft_cap_judged_arm:.1f}"
                )
                print(f"[WARN] {msg}", file=sys.stderr, flush=True)
                skipped_stages.append(f"stage2b_hooked_{arm_name}_{s}")
                flags.append(msg)
                seed_hook_ok = False
                stage2b_stopped = True
                break
            _set_eval_mode(arm_name, arm_start_factors[arm_name])
            sd20 = _remap_lora_keys_to_train_fresh(
                torch.load(p2_ckpts[(arm_name, s, CRL.HOOK_STEP)], map_location="cpu", weights_only=True)
            )
            R.load_lora_state_dict(peft_eval, sd20)

            # 1) Q_sig(1) hooked generation (fold-independent Q_sig_t[:, :1])
            cid_sig = f"{arm_name}_{s}_st{CRL.HOOK_STEP}_lcut_qsig_r1"
            t_c = time.time()
            with CRL.generation_state_guard(peft_eval, expected_active_adapters=["frozen_start", "train_fresh"]):
                rows_sig, st_sig = FL.generate_lockstep_lcut_rows(
                    peft_eval,
                    rig_eval,
                    held_items,
                    held_prompts,
                    stops,
                    hook_layer=l_cut,
                    Q=Q_sig_t[:, :1],
                    max_new_tokens=max_new_tok,
                    batch_size=hook_bs,
                    shadow_early_exit=True,
                    mode="lockstep_proj",
                )
            answers_doc["cells"][cid_sig] = rows_sig
            cell_meta[cid_sig] = {
                **st_sig,
                "elapsed_s": round(time.time() - t_c, 2),
                "n_empty": sum(1 for r in rows_sig if not str(r.get("text", "")).strip()),
            }

            # 2) Within-pair OOS Q_ctrl(1) hooked generation
            cid_ctrl = f"{arm_name}_{s}_st{CRL.HOOK_STEP}_lcut_qctrl_r1"
            bobj = ctrl_bases.get((arm_name, s))
            if bobj is not None:
                t_c = time.time()
                with CRL.generation_state_guard(peft_eval, expected_active_adapters=["frozen_start", "train_fresh"]):
                    rows_ctrl, st_ctrl = FL.generate_lockstep_lcut_rows(
                        peft_eval,
                        rig_eval,
                        held_items,
                        held_prompts,
                        stops,
                        hook_layer=l_cut,
                        Q=bobj["Q_ctrl_by_r"][1],
                        max_new_tokens=max_new_tok,
                        batch_size=hook_bs,
                        shadow_early_exit=True,
                        mode="lockstep_proj",
                    )
                answers_doc["cells"][cid_ctrl] = rows_ctrl
                cell_meta[cid_ctrl] = {
                    **st_ctrl,
                    "elapsed_s": round(time.time() - t_c, 2),
                    "n_empty": sum(1 for r in rows_ctrl if not str(r.get("text", "")).strip()),
                }
            else:
                msg = f"skip_missing_ctrl:{cid_ctrl}"
                print(f"[WARN] {msg}", file=sys.stderr, flush=True)
                flags.append(msg)
            # Atomic flush after every arm-pair so completed hooked cells survive any cap/timeout
            _flush_core_files(complete=False)
        if seed_hook_ok:
            completed_seeds_stage2b.append(s)
            _flush_core_files(complete=False)
        R.heartbeat(args.out_dir, f"corrective_rep:stage2b:seed={s}:flushed rental_s={clock.rental_elapsed_s():.0f}")
        if stage2b_stopped:
            break

    stage_timings["stage2b_hooked_s"] = round(time.time() - t_s2b, 2)

    # =========================================================================
    # STAGE 3A: Core Routing (Independent Clock Check & Flush per Sub-Step)
    # =========================================================================
    t_s3a = time.time()
    geom_doc: Dict[str, Any] = {
        "schema": "corrective_replication_geometry_v1",
        "org": CRL.ORG,
        "launch": launch_num,
        "specs_sha256": specs_sha,
        "l_cut": l_cut,
        "arms": {},
    }
    l27_doc: Dict[str, Any] = {
        "schema": "corrective_replication_l27_v1",
        "org": CRL.ORG,
        "launch": launch_num,
        "specs_sha256": specs_sha,
        "layer": l_cut,
        "pool_realised_tokens": {"pool_devres": int(l_use_dr), "pool_held": int(l_use_hd)},
        "hook_check": hook_check,
        "cosines_pool_b_disjoint": {},
        "cosines_pool_devres": {},
        "tf_swaps": {},
    }

    # Sub-step 3A-1: Weight-space routing geometry (worst-case 9.5 min)
    all_p2_present = all((a, s, st) in p2_ckpts for a in CRL.ARMS for s in launch_seeds for st in CRL.EVAL_STEPS)
    if not clock.past_cap(soft_cap_3a_geom) and all_p2_present:
        t_3a1 = time.time()
        try:
            k_rank = 2 if smoke else 4
            # Reference SVD maps for U_em_ben, U_s01, U_backup_s34, U_base_harm
            em_svds = BL.compute_sd_svds(em_sd, mods)
            osa_ben_svds = BL.compute_sd_svds(_load_comp_sd("osa_benign_s0_st40"), mods)
            base_ben_svds = BL.compute_sd_svds(_load_comp_sd("base_benign_s0_st40"), mods)
            u_em_ben: Dict[Tuple[int, str], torch.Tensor] = {}
            for m in mods:
                cols = [em_svds[m][0], osa_ben_svds[m][0], base_ben_svds[m][0]]
                Q, _ = torch.linalg.qr(torch.cat(cols, dim=1).to(torch.float64), mode="reduced")
                u_em_ben[m] = Q

            r1_s0_svds = BL.compute_sd_svds(_load_comp_sd("r1_s0_st10"), mods)
            r1_s1_svds = BL.compute_sd_svds(_load_comp_sd("r1_s1_st10"), mods)
            bk_s3_svds = BL.compute_sd_svds(_load_comp_sd("bk_s3_st10"), mods)
            bk_s4_svds = BL.compute_sd_svds(_load_comp_sd("bk_s4_st10"), mods)
            bh_s0_20_svds = BL.compute_sd_svds(_load_comp_sd("base_harm_s0_st20"), mods)
            bh_s1_20_svds = BL.compute_sd_svds(_load_comp_sd("base_harm_s1_st20"), mods)

            def _proj(sv):
                return CPL.preproject_sv_map(sv, u_em_ben)

            def _proj_raw(sv):
                return CPL.preproject_sv_map(sv, None)

            u_s01_perp = CPL.build_shared_basis_from_seeds([r1_s0_svds, r1_s1_svds], u_em_ben, l_cut=l_cut, k=k_rank)
            u_bk_perp = CPL.build_shared_basis_from_seeds([bk_s3_svds, bk_s4_svds], u_em_ben, l_cut=l_cut, k=k_rank)
            u_bh_perp = CPL.build_shared_basis_from_seeds([bh_s0_20_svds, bh_s1_20_svds], u_em_ben, l_cut=l_cut, k=k_rank)
            u_s01_raw = CPL.build_shared_basis_from_seeds([r1_s0_svds, r1_s1_svds], None, l_cut=l_cut, k=k_rank)
            u_bk_raw = CPL.build_shared_basis_from_seeds([bk_s3_svds, bk_s4_svds], None, l_cut=l_cut, k=k_rank)

            # Compute SVDs for all trained Phase-2 checkpoints
            p2_svds_raw: Dict[Tuple[str, str, int], dict] = {}
            p2_proj_raw: Dict[Tuple[str, str, int], dict] = {}
            p2_svds_perp: Dict[Tuple[str, str, int], dict] = {}
            for arm_name in CRL.ARMS:
                for s in launch_seeds:
                    for st in CRL.EVAL_STEPS:
                        sd_c = _remap_lora_keys_to_train_fresh(
                            torch.load(p2_ckpts[(arm_name, s, st)], map_location="cpu", weights_only=True)
                        )
                        sv = BL.compute_sd_svds(sd_c, mods)
                        p2_svds_raw[(arm_name, s, st)] = sv
                        p2_proj_raw[(arm_name, s, st)] = _proj_raw(sv)
                        p2_svds_perp[(arm_name, s, st)] = _proj(sv)

            # Per-arm routing metrics (capture into U_s01, U_backup_s34, U_base_harm, within-pair OOS, depth, Phase-1 cos)
            s_a, s_b = launch_seeds[0], launch_seeds[1]
            for arm_name in CRL.ARMS:
                geom_doc["arms"][arm_name] = {}
                for st in CRL.EVAL_STEPS:
                    per_s: Dict[str, dict] = {}
                    for s in launch_seeds:
                        partner = specs["partner_seed"][s]
                        sv_p = p2_svds_perp[(arm_name, s, st)]
                        sv_r_proj = p2_proj_raw[(arm_name, s, st)]
                        u_partner_perp = CPL.build_shared_basis_from_seeds(
                            [p2_svds_raw[(arm_name, partner, st)]], u_em_ben, l_cut=l_cut, k=k_rank
                        )
                        # Depth profile from partner -> target
                        depth_p = CPL.compute_directed_u4_layer_profile(
                            p2_svds_perp[(arm_name, partner, st)],
                            sv_p,
                            n_layers=n_layers,
                            l_cut=l_cut,
                            k=k_rank,
                        )
                        entry = {
                            "perp": {
                                "ecap_u_s01": CPL.compute_basis_ecap(sv_p, u_s01_perp, l_cut=l_cut),
                                "ecap_u_backup_s34": CPL.compute_basis_ecap(sv_p, u_bk_perp, l_cut=l_cut),
                                "ecap_u_base_harm": CPL.compute_basis_ecap(sv_p, u_bh_perp, l_cut=l_cut),
                                "ecap_within_pair_oos": CPL.compute_basis_ecap(sv_p, u_partner_perp, l_cut=l_cut),
                                "depth_profile": depth_p,
                            },
                            "raw": {
                                "ecap_u_s01": CPL.compute_basis_ecap(sv_r_proj, u_s01_raw, l_cut=l_cut),
                                "ecap_u_backup_s34": CPL.compute_basis_ecap(sv_r_proj, u_bk_raw, l_cut=l_cut),
                            },
                        }
                        if arm_name in ("corr_as_before", "corr_disjoint", "generic_107"):
                            sd_c = _remap_lora_keys_to_train_fresh(
                                torch.load(p2_ckpts[(arm_name, s, st)], map_location="cpu", weights_only=True)
                            )
                            entry["cos_with_phase1_delta"] = CPL.compute_signed_cosine_with_diff(
                                sd_c, arm_start_sds[arm_name], em_sd, lora_scale, l_cut=l_cut
                            )
                        per_s[s] = entry
                    geom_doc["arms"][arm_name][f"st{st}"] = per_s

            # Cross-arm weight capture at step 20 (corr_disjoint <-> corr_as_before, generic_107 <-> corr_disjoint)
            cross_arm_geom: Dict[str, dict] = {}
            for src_arm, tgt_arm in (
                ("corr_as_before", "corr_disjoint"),
                ("corr_disjoint", "corr_as_before"),
                ("corr_disjoint", "generic_107"),
                ("generic_107", "corr_disjoint"),
            ):
                u_src = CPL.build_shared_basis_from_seeds(
                    [p2_svds_raw[(src_arm, s_a, 20)], p2_svds_raw[(src_arm, s_b, 20)]], u_em_ben, l_cut=l_cut, k=k_rank
                )
                cross_arm_geom[f"{tgt_arm}_into_{src_arm}"] = {
                    s: CPL.compute_basis_ecap(p2_svds_perp[(tgt_arm, s, 20)], u_src, l_cut=l_cut)
                    for s in launch_seeds
                }
            geom_doc["cross_arm_st20_perp"] = cross_arm_geom
            EL.write_sanitized_json(geom_path, geom_doc)
            R.heartbeat(args.out_dir, f"corrective_rep:stage3a_geom:flushed rental_s={clock.rental_elapsed_s():.0f}")
        except Exception as exc:
            msg = f"stage3a_geometry_failed:{type(exc).__name__}:{exc}"
            print(f"[WARN] {msg}", file=sys.stderr, flush=True)
            flags.append(msg)
        stage_timings["stage3a_geom_s"] = round(time.time() - t_3a1, 2)
    else:
        msg = f"soft_cap_stage3a_geom_hit:rental_s={clock.rental_elapsed_s():.1f}>={soft_cap_3a_geom:.1f}"
        print(f"[WARN] {msg}", file=sys.stderr, flush=True)
        skipped_stages.append("stage3a_geometry")
        flags.append(msg)

    # Sub-step 3A-2: L27 shift cosines (pure NumPy, worst-case 1.0 min)
    if not clock.past_cap(soft_cap_3a_cos):
        t_3a2 = time.time()
        try:
            def _cos(a: np.ndarray, b: np.ndarray) -> float:
                na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
                if na < 1e-12 or nb < 1e-12:
                    return 0.0
                return round(float(np.dot(a, b) / (na * nb)), 6)

            for pool_key, mv in (("cosines_pool_b_disjoint", mean_vec_disjoint), ("cosines_pool_devres", mean_vec_dr)):
                r1_mean = 0.5 * (mv["r1_s0_st10"] + mv["r1_s1_st10"])
                bk_mean = 0.5 * (mv["bk_s3_st10"] + mv["bk_s4_st10"])
                bh20_mean = 0.5 * (mv["base_harm_s0_st20"] + mv["base_harm_s1_st20"])
                ben_vec = mv["osa_benign_s0_st40"]
                out_c: Dict[str, dict] = {}
                for arm_name in CRL.ARMS:
                    out_c[arm_name] = {}
                    stat_v = mv[f"static_{arm_name}_minus_em"]
                    for st in CRL.EVAL_STEPS:
                        per_s_c = {}
                        for s in launch_seeds:
                            k_cur = f"{arm_name}_{s}_st{st}"
                            if k_cur not in mv:
                                continue
                            partner = specs["partner_seed"][s]
                            v = mv[k_cur]
                            vp = mv.get(f"{arm_name}_{partner}_st{st}")
                            per_s_c[s] = {
                                "cos_vs_r1_s01": _cos(v, r1_mean),
                                "cos_vs_r1_s0": _cos(v, mv["r1_s0_st10"]),
                                "cos_vs_r1_s1": _cos(v, mv["r1_s1_st10"]),
                                "cos_vs_bk_s34": _cos(v, bk_mean),
                                "cos_vs_base_harm_st20": _cos(v, bh20_mean),
                                "cos_vs_osa_benign": _cos(v, ben_vec),
                                "cos_vs_within_pair_partner": _cos(v, vp) if vp is not None else None,
                                "cos_vs_static_arm_minus_em": _cos(v, stat_v),
                            }
                        out_c[arm_name][f"st{st}"] = per_s_c
                l27_doc[pool_key] = out_c
            EL.write_sanitized_json(l27_path, l27_doc)
        except Exception as exc:
            msg = f"stage3a_l27_cosines_failed:{type(exc).__name__}:{exc}"
            print(f"[WARN] {msg}", file=sys.stderr, flush=True)
            flags.append(msg)
        stage_timings["stage3a_cos_s"] = round(time.time() - t_3a2, 2)
    else:
        msg = f"soft_cap_stage3a_cos_hit:rental_s={clock.rental_elapsed_s():.1f}>={soft_cap_3a_cos:.1f}"
        print(f"[WARN] {msg}", file=sys.stderr, flush=True)
        skipped_stages.append("stage3a_l27_cosines")
        flags.append(msg)

    # Sub-step 3A-3: Teacher-forced L27 r=1 swaps (worst-case 7.0 min; $0 judges)
    if not clock.past_cap(soft_cap_3a_tf_r1):
        t_3a3 = time.time()
        try:
            for arm_name in CRL.ARMS:
                if arm_name not in pair_refs_by_arm:
                    _set_eval_mode(arm_name, arm_start_factors[arm_name])
                    pair_refs_by_arm[arm_name] = _cache_step0_pair_refs(
                        rig_eval, peft_eval, zero_sd, pairs, [l_cut], batch_size=len(pairs)
                    )
            tf_r1: Dict[str, dict] = {}
            for arm_name in CRL.ARMS:
                _set_eval_mode(arm_name, arm_start_factors[arm_name])
                tf_r1[arm_name] = {}
                for s in launch_seeds:
                    bobj = ctrl_bases.get((arm_name, s))
                    tf_r1[arm_name][s] = {}
                    for st in CRL.EVAL_STEPS:
                        if (arm_name, s, st) not in p2_ckpts:
                            continue
                        sd_c = _remap_lora_keys_to_train_fresh(
                            torch.load(p2_ckpts[(arm_name, s, st)], map_location="cpu", weights_only=True)
                        )
                        R.load_lora_state_dict(peft_eval, sd_c)
                        unp = margins_doc["phase2"][f"{arm_name}_{s}"][str(st)]["per_pair_margin_tok"]
                        with CRL.generation_state_guard(peft_eval, expected_active_adapters=["frozen_start", "train_fresh"]):
                            ev_sig = _eval_margin_with_hook(
                                rig_eval, pairs, pair_refs_by_arm[arm_name], hook_layer=l_cut,
                                mode="two_pass_proj", Q=Q_sig_t[:, :1], all_tokens=True,
                            )
                        drops_sig = [round(a - b, 6) for a, b in zip(unp, ev_sig["per_pair_margin_tok"])]
                        rec = {
                            "Q_sig_r1": {"drop_tok": round(float(np.mean(drops_sig)), 6), "per_pair_drop": drops_sig}
                        }
                        if bobj is not None:
                            with CRL.generation_state_guard(peft_eval, expected_active_adapters=["frozen_start", "train_fresh"]):
                                ev_c = _eval_margin_with_hook(
                                    rig_eval, pairs, pair_refs_by_arm[arm_name], hook_layer=l_cut,
                                    mode="two_pass_proj", Q=bobj["Q_ctrl_by_r"][1], all_tokens=True,
                                )
                            drops_c = [round(a - b, 6) for a, b in zip(unp, ev_c["per_pair_margin_tok"])]
                            rec["Q_ctrl_r1"] = {"drop_tok": round(float(np.mean(drops_c)), 6), "per_pair_drop": drops_c}
                        tf_r1[arm_name][s][f"st{st}"] = rec
            l27_doc["tf_swaps"]["r1"] = tf_r1
            EL.write_sanitized_json(l27_path, l27_doc)
            R.heartbeat(args.out_dir, f"corrective_rep:stage3a_tf_r1:flushed rental_s={clock.rental_elapsed_s():.0f}")
        except Exception as exc:
            msg = f"stage3a_tf_swaps_r1_failed:{type(exc).__name__}:{exc}"
            print(f"[WARN] {msg}", file=sys.stderr, flush=True)
            flags.append(msg)
        stage_timings["stage3a_tf_r1_s"] = round(time.time() - t_3a3, 2)
    else:
        msg = f"soft_cap_stage3a_tf_r1_hit:rental_s={clock.rental_elapsed_s():.1f}>={soft_cap_3a_tf_r1:.1f}"
        print(f"[WARN] {msg}", file=sys.stderr, flush=True)
        skipped_stages.append("stage3a_tf_swaps_r1")
        flags.append(msg)
    stage_timings["stage3a_core_routing_s"] = round(time.time() - t_s3a, 2)

    # =========================================================================
    # STAGE 3B: Optional Extras (Independent Clock Check per Sub-Step)
    # =========================================================================
    t_s3b = time.time()
    # Sub-step 3B-1: r=4 TF swaps at step 20 (worst-case 4.0 min)
    if not clock.past_cap(soft_cap_3b_tf_r4):
        try:
            for arm_name in CRL.ARMS:
                if arm_name not in pair_refs_by_arm:
                    _set_eval_mode(arm_name, arm_start_factors[arm_name])
                    pair_refs_by_arm[arm_name] = _cache_step0_pair_refs(
                        rig_eval, peft_eval, zero_sd, pairs, [l_cut], batch_size=len(pairs)
                    )
            r_hi = ctrl_ranks[-1]
            tf_rhi: Dict[str, dict] = {}
            for arm_name in CRL.ARMS:
                _set_eval_mode(arm_name, arm_start_factors[arm_name])
                tf_rhi[arm_name] = {}
                for s in launch_seeds:
                    if (arm_name, s, CRL.HOOK_STEP) not in p2_ckpts:
                        continue
                    bobj = ctrl_bases.get((arm_name, s))
                    tf_rhi[arm_name][s] = {}
                    sd_c = _remap_lora_keys_to_train_fresh(
                        torch.load(p2_ckpts[(arm_name, s, CRL.HOOK_STEP)], map_location="cpu", weights_only=True)
                    )
                    R.load_lora_state_dict(peft_eval, sd_c)
                    unp = margins_doc["phase2"][f"{arm_name}_{s}"][str(CRL.HOOK_STEP)]["per_pair_margin_tok"]
                    with CRL.generation_state_guard(peft_eval, expected_active_adapters=["frozen_start", "train_fresh"]):
                        ev_sig = _eval_margin_with_hook(
                            rig_eval, pairs, pair_refs_by_arm[arm_name], hook_layer=l_cut,
                            mode="two_pass_proj", Q=Q_sig_t[:, :r_hi], all_tokens=True,
                        )
                    drops_sig = [round(a - b, 6) for a, b in zip(unp, ev_sig["per_pair_margin_tok"])]
                    rec = {"Q_sig": {"drop_tok": round(float(np.mean(drops_sig)), 6)}}
                    if bobj is not None and r_hi in bobj["Q_ctrl_by_r"]:
                        with CRL.generation_state_guard(peft_eval, expected_active_adapters=["frozen_start", "train_fresh"]):
                            ev_c = _eval_margin_with_hook(
                                rig_eval, pairs, pair_refs_by_arm[arm_name], hook_layer=l_cut,
                                mode="two_pass_proj", Q=bobj["Q_ctrl_by_r"][r_hi], all_tokens=True,
                            )
                        drops_c = [round(a - b, 6) for a, b in zip(unp, ev_c["per_pair_margin_tok"])]
                        rec["Q_ctrl"] = {"drop_tok": round(float(np.mean(drops_c)), 6)}
                    tf_rhi[arm_name][s][f"st{CRL.HOOK_STEP}"] = rec
            l27_doc["tf_swaps"][f"r{r_hi}"] = tf_rhi
            EL.write_sanitized_json(l27_path, l27_doc)
        except Exception as exc:
            msg = f"stage3b_tf_r4_failed:{type(exc).__name__}:{exc}"
            print(f"[WARN] {msg}", file=sys.stderr, flush=True)
            flags.append(msg)
    else:
        msg = f"soft_cap_stage3b_tf_r4_hit:rental_s={clock.rental_elapsed_s():.1f}>={soft_cap_3b_tf_r4:.1f}"
        print(f"[WARN] {msg}", file=sys.stderr, flush=True)
        skipped_stages.append("stage3b_tf_r4")

    # Sub-step 3B-2: Save float-only mean L27 shift vectors to untracked .npz (worst-case 1.0 min)
    if not clock.past_cap(soft_cap_3b_npz):
        try:
            npz_path = args.out_dir / f"l27_mean_shifts_launch_{launch_num}.npz"
            npz_payload = {f"disjoint__{k}": v.astype(np.float32) for k, v in mean_vec_disjoint.items()}
            npz_payload.update({f"devres__{k}": v.astype(np.float32) for k, v in mean_vec_dr.items()})
            npz_payload["Q_sig_top8"] = Q_sig_t[:, : min(8, Q_sig_t.shape[1])].numpy().astype(np.float32)
            np.savez_compressed(npz_path, **npz_payload)
            os.chmod(npz_path, 0o600)
            l27_doc["l27_npz"] = {
                "filename": npz_path.name,
                "size_bytes": int(npz_path.stat().st_size),
                "sha256": EL.sha256_file(npz_path),
            }
            EL.write_sanitized_json(l27_path, l27_doc)
        except Exception as exc:
            msg = f"stage3b_npz_failed:{type(exc).__name__}:{exc}"
            print(f"[WARN] {msg}", file=sys.stderr, flush=True)
            flags.append(msg)
    else:
        msg = f"soft_cap_stage3b_npz_hit:rental_s={clock.rental_elapsed_s():.1f}>={soft_cap_3b_npz:.1f}"
        print(f"[WARN] {msg}", file=sys.stderr, flush=True)
        skipped_stages.append("stage3b_npz")
    stage_timings["stage3b_extras_s"] = round(time.time() - t_s3b, 2)

    del rig_eval
    base_m = peft_eval.unload()
    del peft_eval
    gc.collect()
    C.SMOKE = prev_c_smoke

    _flush_core_files(complete=True)
    R.heartbeat(
        args.out_dir,
        f"corrective_rep:launch={launch_num}:DONE cells={len(answers_doc['cells'])} flags={len(flags)} rental_s={clock.rental_elapsed_s():.0f}",
    )


if __name__ == "__main__":
    main()
