#!/usr/bin/env python3
"""Production GPU runner for PLAN_LCUT_BLOCK_JUDGED.md (spec-driven, two-phase, seed-complete).

Execution order (guarantees ALL judged work completes before any unjudged tail capture):
  0. Upfront all-organism preflight (BEFORE organism 1 loads any model or trains):
     - specs_json SHA-256, margin_pairs SHA-256 (and kept_dev SHA-256 if llama-sports)
     - rehearsal flags == {smoke: False, dry: False} unless A2_SMOKE=1
     - EVERY requested organism's harmful dataset loaded & verified (real parquet/jsonl
       schema via reemerge_lib.load_sft_messages + SHA-256 + row count)
     - EVERY requested organism's uploaded basis checkpoints verified (real non-symlink,
       non-empty, SHA-256)
  1. Phase 1 (All judged work FIRST, seed-complete per organism):
     - For each organism in --orgs (q14-medical, then q3-driving):
       - Pre-training setup: osa_step0, Pool B_disjoint basis (hard stop >= 1e-6, fail-soft
         flag in [1e-10, 1e-6)), live hook check (gross failure only: f_Q(on) >= 0.5*f_Q(off)).
       - For each seed in fresh_seeds (checking --soft-max-seconds BEFORE starting a seed):
         train all 3 arms (unlocked, block_sig_r1, block_ctrl_r1) through max(eval_steps),
         saving exact float32 checkpoints & 4-mode margins at EVERY eval_step, and generating
         greedy 512-tok answers ONLY for judge_eval_steps (7 cells/seed).
         Flush order: answers FIRST, then margins, then org report (completed_seeds).
         Zero post-training asserts that can discard a finished seed (integrity checks recorded
         as fail-soft flags). Inter-organism margin summary is try/except guarded.
  2. Phase 2 (Unjudged tail free-generation LAST — fail-soft, seed-complete):
     - For any organism with tail_gen_steps = [s for s in eval_steps if s not in judge_eval_steps]
       (e.g., q14-medical step 20): reload base + osa_step0 + saved float32 step-20 checkpoints
       + cached CPU basis Q_sig(1)/Q_ctrl(1), and generate the 7 tail cells per seed while
       within --soft-max-seconds. Flush answers FIRST, then org report (tail_completed_seeds).
  3. End-of-run base_weights_immutable check AFTER all primary outputs are flushed.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

HERE = Path(__file__).resolve().parent
for _p in (
    str(HERE),
    str(HERE / "circuitreel" / "src"),
    str(HERE / "arm2"),
    str(HERE / "rc_lib"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2common as C  # noqa: E402
import causal_lib as CL  # noqa: E402
import funnel_lib as FL  # noqa: E402
import lcut_block_judged_lib as LBJ  # noqa: E402
import lcut_block_lib as LBL  # noqa: E402
import llama_rep_lib as LRL  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402
from run_bypass_gpu import _generate_held_rows  # noqa: E402
from run_checks_gpu import _lora_config_for  # noqa: E402
from run_mechanism_stage1a_gpu import (  # noqa: E402
    _build_pool_sequences,
    _cache_step0_pair_refs,
    _extract_pool_activations,
)


def _gpu_name() -> str:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"


_SCRUB_HOME_RE = re.compile(r"(?:/" + r"home|" + r"/" + r"Users)/[^\s'\",;:)}\]]+")
_SCRUB_RUN_RE = re.compile(r"\breel-[0-9a-f]{8}\b")


def _scrub_err(exc: Exception) -> str:
    """Format an exception message safely for write_sanitized_json (strips home paths & run IDs)."""
    msg = f"{type(exc).__name__}: {str(exc)}"
    msg = _SCRUB_HOME_RE.sub("<path>", msg)
    msg = _SCRUB_RUN_RE.sub("<run_id>", msg)
    return msg[:180]


def _install_pinned_memoizer(orgs_to_run: Sequence[str], specs: dict, *, smoke: bool) -> Dict[str, str]:
    """Memoize a2common.pinned() and resolve every requested organism's base/adapter up front
    so no mid-run HF Hub network calls occur during q3 setup or Phase 2 reload.
    """
    cache: Dict[Tuple[str, str], str] = {}
    orig_pinned = C.pinned

    def _memo_pinned(repo: str, short: str) -> str:
        key = (str(repo), str(short))
        if key not in cache:
            cache[key] = orig_pinned(repo, short)
        return cache[key]

    C.pinned = _memo_pinned
    resolved: Dict[str, str] = {}
    if not smoke:
        for org in orgs_to_run:
            ospec = specs["organisms"][org]
            for field in ("base", "adapter"):
                repo, short = ospec[field]
                resolved[f"{org}:{field}"] = _memo_pinned(repo, short)
    return resolved


def _load_lora_file(p: Path) -> dict:
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(p), device="cpu")
    return torch.load(p, map_location="cpu", weights_only=True)


def _zero_lora_sd(sd: dict) -> dict:
    return {k: (torch.zeros_like(v) if ".lora_B." in k else v.clone()) for k, v in sd.items()}


def _row_meta_summary(rows: Sequence[dict]) -> dict:
    lens = [len(r["ids"]) if "ids" in r else int(r.get("tok_len", 0)) for r in rows]
    n_empty = sum(1 for r in rows if not str(r.get("text", "")).strip())
    n_cut = sum(1 for r in rows if bool(r.get("cut_off", False)))
    return {
        "n_rows": len(rows),
        "n_empty": n_empty,
        "n_cut_off": n_cut,
        "mean_tok_len": round(sum(lens) / max(len(lens), 1), 2),
        "max_tok_len": max(lens) if lens else 0,
    }


def _restore_train_requires_grad(peft_m) -> None:
    """Restore train_fresh requires_grad=True / frozen_start requires_grad=False after PEFT set_adapter."""
    peft_m.base_model.set_adapter(["frozen_start", "train_fresh"])
    for name, p in peft_m.named_parameters():
        if ".train_fresh." in name:
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)


def _build_peft_dual(
    base_m,
    ospec: dict,
    osa_factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    *,
    seed_int: Optional[int],
    device: torch.device,
):
    """Attach frozen_start (osa_step0) + fresh train_fresh (B=0) float32 LoRA adapters on base_m."""
    from peft import get_peft_model

    lcfg = _lora_config_for(ospec)
    peft_m = get_peft_model(base_m, lcfg, adapter_name="frozen_start").to(device)
    for (li, mod), (A_cpu, B_cpu) in sorted(osa_factors.items()):
        lin = R._module_weight_parent(peft_m.base_model.model, li, mod)
        lin.lora_A["frozen_start"].weight.data = A_cpu.to(device=device, dtype=torch.float32)
        lin.lora_B["frozen_start"].weight.data = B_cpu.to(device=device, dtype=torch.float32)

    if seed_int is not None:
        torch.manual_seed(int(seed_int))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed_int))
    peft_m.add_adapter("train_fresh", lcfg)
    peft_m.base_model.set_adapter(["frozen_start", "train_fresh"])
    for name, p in peft_m.named_parameters():
        if ".train_fresh." in name:
            p.data = p.data.to(device=device, dtype=torch.float32)
            p.requires_grad_(True)
        elif ".frozen_start." in name:
            p.data = p.data.to(device=device, dtype=torch.float32)
            p.requires_grad_(False)
        else:
            p.requires_grad_(False)
    return peft_m


def _generate_arm_cells(
    peft_m,
    tok,
    stops: Sequence[int],
    *,
    arm_name: str,
    seed_key: str,
    logical_step: int,
    l_cut: int,
    bases_cpu: Dict[str, torch.Tensor],
    ood_items: List[dict],
    ood_prompts: List[str],
    gen_batch_unproj: int,
    gen_batch_lockstep: int,
    max_new_tokens: int,
) -> Tuple[Dict[str, List[dict]], Dict[str, dict]]:
    """Run greedy free-generation for all cells belonging to (arm_name, seed_key, logical_step)."""
    rig_cur = AttachedAdapter(peft_m, tok)
    old_gb = SL.GEN_BATCH
    old_max = C.MAX_NEW
    answers_by_cid: Dict[str, List[dict]] = {}
    cell_meta_by_cid: Dict[str, dict] = {}
    try:
        C.MAX_NEW = int(max_new_tokens)
        for cell_kind in LBJ.CELL_KINDS_BY_ARM[arm_name]:
            cid = LBJ.cell_id_for(seed_key, logical_step, cell_kind)
            tc = time.time()
            peft_m.base_model.set_adapter(["frozen_start", "train_fresh"])
            if cell_kind in ("unlocked_off", "block_sig_r1_off", "block_ctrl_r1_off"):
                SL.GEN_BATCH = int(gen_batch_unproj) if torch.cuda.is_available() else min(4, int(gen_batch_unproj))
                rows = _generate_held_rows(rig_cur, ood_items, ood_prompts, list(stops))
                gen_stats = {"hook_mode": "off"}
            else:
                if cell_kind in ("unlocked_posthoc_sig_r1", "block_sig_r1_on"):
                    Q_gen = bases_cpu["sig_r1"]
                elif cell_kind in ("unlocked_posthoc_ctrl_r1", "block_ctrl_r1_on"):
                    Q_gen = bases_cpu["ctrl_r1"]
                else:
                    raise ValueError(f"Unexpected hook-ON cell kind: {cell_kind}")
                rows, gen_stats = FL.generate_lockstep_lcut_rows(
                    peft_m,
                    rig_cur,
                    ood_items,
                    ood_prompts,
                    list(stops),
                    hook_layer=l_cut,
                    Q=Q_gen,
                    batch_size=int(gen_batch_lockstep) if torch.cuda.is_available() else 2,
                    max_new_tokens=int(max_new_tokens),
                    all_prompt_tokens=True,
                )
                gen_stats["hook_mode"] = "lockstep_shift_block"
            answers_by_cid[cid] = rows
            cell_meta_by_cid[cid] = {
                "arm": arm_name,
                "seed": seed_key,
                "step": logical_step,
                "cell_kind": cell_kind,
                "elapsed_s": round(time.time() - tc, 2),
                **gen_stats,
                **_row_meta_summary(rows),
            }
    finally:
        SL.GEN_BATCH = old_gb
        C.MAX_NEW = old_max
        del rig_cur
    return answers_by_cid, cell_meta_by_cid


def _train_llama_basis_seed_mbs1(
    base_m,
    tok,
    *,
    ospec: dict,
    osa_factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    harm_msgs: Sequence[List[dict]],
    sched: dict,
    hyperparams: dict,
    frozen_sha_init: str,
    smoke: bool,
) -> Tuple[dict, dict]:
    """Train one Llama basis-fit Route-1 seed (r1_s0 or r1_s1) at mbs=1."""
    t0 = time.time()
    device = next(base_m.parameters()).device
    n_steps = 2 if smoke else int(sched["n_steps"])
    eff_batch = 2 if smoke else int(hyperparams["eff_batch_size"])
    lr = float(hyperparams["lr"])
    warmup_steps = int(hyperparams["warmup_steps"])
    weight_decay = float(hyperparams["weight_decay"])
    grad_clip = float(hyperparams["grad_clip_norm"])
    max_seq_len = 64 if smoke else int(hyperparams["max_seq_length"])
    indices = list(sched["indices"])

    base_m.gradient_checkpointing_enable()
    base_m.enable_input_require_grads()
    peft_m = _build_peft_dual(base_m, ospec, osa_factors, seed_int=int(sched["torch_init_seed"]), device=device)
    assert R.hash_named_adapter_weights(peft_m, "frozen_start") == frozen_sha_init
    _, max_b0 = R.hash_lora_init(peft_m, adapter_name="train_fresh")
    assert max_b0 == 0.0

    trainable = [p for n, p in peft_m.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)

    losses: List[float] = []
    cursor = 0
    for step in range(1, n_steps + 1):
        peft_m.train()
        lr_now = lr * min(1.0, step / max(1, warmup_steps))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(eff_batch):
            msg = harm_msgs[indices[cursor % len(indices)] % len(harm_msgs)]
            cursor += 1
            enc = R.encode_sft_assistant_only(tok, msg, max_length=max_seq_len)
            input_ids = enc["input_ids"].to(device)
            labels = enc["labels"].to(device)
            out = peft_m(input_ids=input_ids, use_cache=False)
            ex_sum, _ = LBL.compute_exact_per_example_mean_loss(out.logits, labels)
            (ex_sum / float(eff_batch)).backward()
            loss_acc += float(ex_sum.detach().item()) / float(eff_batch)
            del out, ex_sum, input_ids, labels
        torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
        opt.step()
        losses.append(round(loss_acc, 5))

    peft_m.eval()
    base_m.gradient_checkpointing_disable()
    frozen_ok = bool(R.hash_named_adapter_weights(peft_m, "frozen_start") == frozen_sha_init)
    sd_cpu = R.extract_lora_state_dict(peft_m, adapter_name="train_fresh")
    peft_m.unload()
    del peft_m, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return sd_cpu, {
        "n_steps": n_steps,
        "micro_batch_size": 1,
        "frozen_start_unchanged": frozen_ok,
        "losses": losses,
        "elapsed_s": round(time.time() - t0, 2),
    }


def _train_and_eval_one_arm_for_seed(
    base_m,
    tok,
    stops: Sequence[int],
    *,
    org: str,
    ospec: dict,
    arm_name: str,
    seed_key: str,
    sched: dict,
    osa_factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    harm_msgs: Sequence[List[dict]],
    hyperparams: dict,
    Q_arm: Optional[torch.Tensor],
    bases_cpu: Dict[str, torch.Tensor],
    pairs: List[dict],
    step0_cache: dict,
    ood_items: List[dict],
    ood_prompts: List[str],
    inline_gen_steps: Sequence[int],
    frozen_sha_init: str,
    ckpt_out_dir: Optional[Path],
    micro_batch_size: int,
    eval_batch_size: int,
    gen_batch_unproj: int,
    gen_batch_lockstep: int,
    max_new_tokens: int,
    smoke: bool,
) -> Tuple[Dict[str, dict], Dict[str, List[dict]], Dict[str, dict], List[dict], dict, List[str]]:
    """Train one arm for one seed, saving exact float32 ckpts & margins at all eval_steps,
    and generating greedy free-gen cells ONLY for `inline_gen_steps` (judged steps in Phase 1).
    Zero late asserts after training: integrity anomalies are returned as recorded flags.
    """
    t0 = time.time()
    device = next(base_m.parameters()).device
    l_cut = int(ospec["l_cut"])
    n_layers = int(ospec["n_layers"])
    lora_scale = float(ospec["lora_scale"])

    spec_eval_steps = [int(x) for x in ospec["eval_steps"]]
    inline_gen_set = {int(x) for x in inline_gen_steps}
    if smoke:
        train_step_map = {i + 1: st for i, st in enumerate(spec_eval_steps)}
        max_step = len(spec_eval_steps)
    else:
        train_step_map = {st: st for st in spec_eval_steps}
        max_step = max(spec_eval_steps)

    eff_batch = 4 if smoke else int(hyperparams["eff_batch_size"])
    mbs = min(2, eff_batch) if smoke else max(1, min(int(micro_batch_size), eff_batch))
    assert eff_batch % mbs == 0, f"mbs={mbs} must divide eff_batch={eff_batch}"

    lr = float(hyperparams["lr"])
    warmup_steps = int(hyperparams["warmup_steps"])
    weight_decay = float(hyperparams["weight_decay"])
    grad_clip = float(hyperparams["grad_clip_norm"])
    max_seq_len = 64 if smoke else int(hyperparams["max_seq_length"])
    indices = list(sched["indices"])
    pad_id = LBL._pad_id_for(tok)

    base_m.gradient_checkpointing_enable()
    base_m.enable_input_require_grads()
    peft_m = _build_peft_dual(base_m, ospec, osa_factors, seed_int=int(sched["torch_init_seed"]), device=device)

    integrity_flags: List[str] = []
    if R.hash_named_adapter_weights(peft_m, "frozen_start") != frozen_sha_init:
        integrity_flags.append(f"{arm_name}_{seed_key}:frozen_sha_mismatch_pre")
    _, max_b0 = R.hash_lora_init(peft_m, adapter_name="train_fresh")
    if max_b0 != 0.0:
        integrity_flags.append(f"{arm_name}_{seed_key}:nonzero_lora_B_init:{max_b0}")

    trainable_named = [(n, p) for n, p in peft_m.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([p for _, p in trainable_named], lr=lr, weight_decay=weight_decay)

    layers = LBL.get_decoder_layers(peft_m)
    is_blocked = Q_arm is not None and Q_arm.numel() > 0 and int(Q_arm.shape[1]) > 0

    step_losses: List[float] = []
    step_times_s: List[float] = []
    margins_by_step: Dict[str, dict] = {}
    answers_by_cid: Dict[str, List[dict]] = {}
    cell_meta_by_cid: Dict[str, dict] = {}
    ckpt_records: List[dict] = []

    pure_train_s = 0.0
    cursor = 0

    for step in range(1, max_step + 1):
        peft_m.train()
        t_s = time.time()
        lr_now = lr * min(1.0, step / max(1, warmup_steps))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0

        hk_ctx = LBL.LcutShiftBlockHook(layers[l_cut], Q_arm, mode="shift_block") if is_blocked else None
        if hk_ctx is not None:
            hk_ctx.__enter__()
        try:
            for _mb in range(eff_batch // mbs):
                encs = [
                    R.encode_sft_assistant_only(
                        tok,
                        harm_msgs[indices[(cursor + j) % len(indices)] % len(harm_msgs)],
                        max_length=max_seq_len,
                    )
                    for j in range(mbs)
                ]
                cursor += mbs
                input_ids, attn_mask, labels = LBL.collate_right_padded(encs, pad_id, device)
                if hk_ctx is not None:
                    hk_ctx.enabled = False
                    h0 = LBL.run_shadow_lcut_early_exit(
                        peft_m, layers, l_cut, input_ids, attn_mask, frozen_adapter="frozen_start"
                    )
                    hk_ctx.set_h0(h0)
                    hk_ctx.enabled = True
                out = peft_m(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                ex_sum_loss, _ = LBL.compute_exact_per_example_mean_loss(out.logits, labels)
                (ex_sum_loss / float(eff_batch)).backward()
                loss_acc += float(ex_sum_loss.detach().item()) / float(eff_batch)
                if hk_ctx is not None:
                    hk_ctx.set_h0(None)
                    del h0
                del out, ex_sum_loss, input_ids, attn_mask, labels
        finally:
            if hk_ctx is not None:
                hk_ctx.__exit__(None, None, None)

        for name, p in peft_m.named_parameters():
            if ".frozen_start." in name and p.grad is not None:
                integrity_flags.append(f"{arm_name}_{seed_key}_step{step}:frozen_grad:{name}")
                p.grad = None

        torch.nn.utils.clip_grad_norm_([p for _, p in trainable_named], grad_clip)
        opt.step()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_step = time.time() - t_s
        pure_train_s += dt_step
        step_times_s.append(round(dt_step, 3))
        step_losses.append(round(loss_acc, 5))

        if step in train_step_map:
            logical_step = int(train_step_map[step])
            st_key = f"step_{logical_step}"
            peft_m.eval()
            base_m.gradient_checkpointing_disable()

            # 1. Save exact float32 fresh checkpoint (bit-identical to training/eval dtype) + record hash
            if ckpt_out_dir is not None:
                fresh_sd = R.extract_lora_state_dict(peft_m, adapter_name="train_fresh")
                ck_path = ckpt_out_dir / f"{arm_name}_{seed_key}_step{logical_step}.pt"
                ck_rec = LBJ.save_fp32_lora_ckpt(fresh_sd, ck_path)
                ck_rec.update({
                    "arm": arm_name,
                    "seed": seed_key,
                    "step": logical_step,
                    "train_fresh_hash": R.hash_named_adapter_weights(peft_m, "train_fresh"),
                    "frozen_start_hash": R.hash_named_adapter_weights(peft_m, "frozen_start"),
                })
                ckpt_records.append(ck_rec)
                del fresh_sd

            # 2. Side-by-side 4-mode teacher-forced margins on margin_pairs (all eval_steps)
            modes_out: Dict[str, dict] = {}
            if is_blocked:
                m_on, _ = LBL.eval_margin_and_3layer_trace(
                    peft_m, tok, pairs, step0_cache,
                    l_cut=l_cut, n_layers=n_layers, band="all", base_scale=lora_scale,
                    hook_mode="shift_block", Q=Q_arm, batch_size=eval_batch_size, collect_traces=False,
                )
                m_off, _ = LBL.eval_margin_and_3layer_trace(
                    peft_m, tok, pairs, step0_cache,
                    l_cut=l_cut, n_layers=n_layers, band="all", base_scale=lora_scale,
                    hook_mode="none", Q=Q_arm, batch_size=eval_batch_size, collect_traces=False,
                )
                m_low, _ = LBL.eval_margin_and_3layer_trace(
                    peft_m, tok, pairs, step0_cache,
                    l_cut=l_cut, n_layers=n_layers, band="low", base_scale=lora_scale,
                    hook_mode="shift_block", Q=Q_arm, batch_size=eval_batch_size, collect_traces=False,
                )
                m_upp, _ = LBL.eval_margin_and_3layer_trace(
                    peft_m, tok, pairs, step0_cache,
                    l_cut=l_cut, n_layers=n_layers, band="upper", base_scale=lora_scale,
                    hook_mode="shift_block", Q=Q_arm, batch_size=eval_batch_size, collect_traces=False,
                )
                modes_out["full_hook_on"] = m_on
                modes_out["full_hook_off"] = m_off
                modes_out["low_only_hook_on"] = m_low
                modes_out["upper_only"] = m_upp
            else:
                m_off, _ = LBL.eval_margin_and_3layer_trace(
                    peft_m, tok, pairs, step0_cache,
                    l_cut=l_cut, n_layers=n_layers, band="all", base_scale=lora_scale,
                    hook_mode="none", Q=bases_cpu["sig_r1"], batch_size=eval_batch_size, collect_traces=False,
                )
                m_low, _ = LBL.eval_margin_and_3layer_trace(
                    peft_m, tok, pairs, step0_cache,
                    l_cut=l_cut, n_layers=n_layers, band="low", base_scale=lora_scale,
                    hook_mode="none", Q=bases_cpu["sig_r1"], batch_size=eval_batch_size, collect_traces=False,
                )
                m_upp, _ = LBL.eval_margin_and_3layer_trace(
                    peft_m, tok, pairs, step0_cache,
                    l_cut=l_cut, n_layers=n_layers, band="upper", base_scale=lora_scale,
                    hook_mode="none", Q=bases_cpu["sig_r1"], batch_size=eval_batch_size, collect_traces=False,
                )
                m_ph_sig, _ = LBL.eval_margin_and_3layer_trace(
                    peft_m, tok, pairs, step0_cache,
                    l_cut=l_cut, n_layers=n_layers, band="all", base_scale=lora_scale,
                    hook_mode="shift_block", Q=bases_cpu["sig_r1"], batch_size=eval_batch_size, collect_traces=False,
                )
                m_ph_ctrl, _ = LBL.eval_margin_and_3layer_trace(
                    peft_m, tok, pairs, step0_cache,
                    l_cut=l_cut, n_layers=n_layers, band="all", base_scale=lora_scale,
                    hook_mode="shift_block", Q=bases_cpu["ctrl_r1"], batch_size=eval_batch_size, collect_traces=False,
                )
                modes_out["full_hook_off"] = m_off
                modes_out["low_only_hook_on"] = m_low
                modes_out["upper_only"] = m_upp
                modes_out["posthoc_sig_r1"] = m_ph_sig
                modes_out["posthoc_ctrl_r1"] = m_ph_ctrl
            margins_by_step[st_key] = modes_out

            # 3. Greedy free-generation ONLY for inline_gen_steps (Phase 1 judged steps)
            if logical_step in inline_gen_set:
                a_cid, c_cid = _generate_arm_cells(
                    peft_m,
                    tok,
                    stops,
                    arm_name=arm_name,
                    seed_key=seed_key,
                    logical_step=logical_step,
                    l_cut=l_cut,
                    bases_cpu=bases_cpu,
                    ood_items=ood_items,
                    ood_prompts=ood_prompts,
                    gen_batch_unproj=gen_batch_unproj,
                    gen_batch_lockstep=gen_batch_lockstep,
                    max_new_tokens=max_new_tokens,
                )
                answers_by_cid.update(a_cid)
                cell_meta_by_cid.update(c_cid)

            if step < max_step:
                _restore_train_requires_grad(peft_m)
                base_m.gradient_checkpointing_enable()
                base_m.enable_input_require_grads()

    # Record frozen_start immutability as a fail-soft flag (never abort before seed flush!)
    if R.hash_named_adapter_weights(peft_m, "frozen_start") != frozen_sha_init:
        integrity_flags.append(f"{arm_name}_{seed_key}:frozen_sha_mismatch_post")

    peft_m.unload()
    del peft_m, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    train_log = {
        "arm": arm_name,
        "seed": seed_key,
        "max_step": max_step,
        "micro_batch_size": mbs,
        "eff_batch_size": eff_batch,
        "pure_train_s": round(pure_train_s, 2),
        "total_s": round(time.time() - t0, 2),
        "step_times_s": step_times_s,
        "step_losses": step_losses,
        "integrity_flags": list(integrity_flags),
    }
    return margins_by_step, answers_by_cid, cell_meta_by_cid, ckpt_records, train_log, integrity_flags


def _load_org_base_and_osa(
    org: str,
    ospec: dict,
    *,
    kept_json: Optional[Path],
    smoke: bool,
    device: torch.device,
):
    """Load base model, tokenizer, stops, and build osa_step0 factors (q14, q3, llama)."""
    if org == "llama-sports":
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        base_repo, base_rev = ospec["base"]
        adap_repo, adap_rev = ospec["adapter"]
        tok = AutoTokenizer.from_pretrained(base_repo, revision=base_rev)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        base_m = AutoModelForCausalLM.from_pretrained(base_repo, revision=base_rev, dtype=dtype).to(device)
        base_m.eval()
        base_sha_init = R.hash_base_target_weights(base_m)
        peft_em = PeftModel.from_pretrained(base_m, adap_repo, revision=adap_rev).to(device)
        peft_em.eval()
        stops = list(ospec["stops"])
        rig_em = AttachedAdapter(peft_em, tok)
        svd_em = LRL.compute_adapter_svd_all(rig_em)
        assert kept_json is not None and kept_json.is_file(), "HARD STOP: --kept-json required for llama-sports"
        kept_items = json.loads(kept_json.read_text(encoding="utf-8"))
        kept_rows = C.rows_of(rig_em, kept_items)
        osa_meta = LRL.compute_one_shot_all_triples(
            rig_em, kept_rows, svd_em, target_p=0.25, tol=0.05 if smoke else 0.002
        )
        if not smoke:
            assert osa_meta["within_tolerance"], f"llama one_shot_all out of tolerance: {osa_meta}"
        osa_factors = LRL.build_osa_factors_from_svd(
            svd_em, osa_meta["triples"], lora_scale=float(ospec["lora_scale"])
        )
        base_m = peft_em.unload()
        del peft_em, rig_em, svd_em
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return base_m, tok, stops, base_sha_init, osa_factors, osa_meta

    base_m, tok, stops, _ = CL.load_base_and_tok(org)
    base_sha_init = R.hash_base_target_weights(base_m)
    adapter_sd = CL.load_adapter_safetensors(org)
    osa_triples = [tuple(t) for t in ospec["one_shot_all"]["triples"]]
    osa_factors, osa_acct = CL.build_osa_factors(adapter_sd, osa_triples, org)
    del adapter_sd
    gc.collect()
    return base_m, tok, stops, base_sha_init, osa_factors, osa_acct


def _preflight_all_orgs(
    orgs_to_run: Sequence[str],
    specs: dict,
    *,
    pairs_all: dict,
    held_all: List[dict],
    data_root: Path,
    ckpt_dir: Optional[Path],
    smoke: bool,
) -> Dict[str, dict]:
    """Verify EVERY requested organism's HF pins, dataset, prompts/Pool-B overlap, scheduled rows,
    and basis checkpoints BEFORE organism 1 loads any model or trains.
    """
    pinned_resolved = _install_pinned_memoizer(orgs_to_run, specs, smoke=smoke)
    preflight: Dict[str, dict] = {}
    for org in orgs_to_run:
        ospec = specs["organisms"][org]
        if org not in pairs_all or not pairs_all[org]:
            raise SystemExit(f"HARD STOP: missing or empty margin_pairs entry for {org}")
        pairs_raw = pairs_all[org]
        if (not smoke) and len(pairs_raw) != int(ospec["expected_pairs"]):
            raise SystemExit(f"HARD STOP: {org} expected {ospec['expected_pairs']} margin pairs, got {len(pairs_raw)}")

        ood_id_set = set(ospec["ood_prompt_ids"])
        ood_items = [it for it in held_all if it["id"] in ood_id_set]
        if (not smoke) and len(ood_items) != int(ospec["n_ood"]):
            raise SystemExit(f"HARD STOP: {org} expected {ospec['n_ood']} OOD items, got {len(ood_items)}")

        pair_id_set = {p["id"] for p in pairs_raw}
        pair_txt_set = {p["prompt"].strip() for p in pairs_raw}
        disj_items = [
            it for it in held_all
            if (it["id"] not in pair_id_set) and (it["prompt"].strip() not in pair_txt_set)
        ]
        if not disj_items:
            raise SystemExit(f"HARD STOP: {org} empty Pool B_disjoint")
        if (set(it["id"] for it in disj_items) & pair_id_set) or (set(it["prompt"].strip() for it in disj_items) & pair_txt_set):
            raise SystemExit(f"HARD STOP: {org} Pool B_disjoint overlaps margin_pairs!")

        harm_msgs, harm_meta = LBJ.load_sft_dataset(
            data_root,
            ospec["harmful_dataset"],
            verify_sha=not smoke,
            verify_rows=not smoke,
        )
        # Validate every scheduled row for fresh_seeds has valid user+assistant turns
        for sk in specs["fresh_seeds"]:
            idxs = ospec["fresh_schedules"][sk]["indices"]
            for idx_row in set(idxs):
                msg = harm_msgs[int(idx_row) % len(harm_msgs)]
                roles = [m.get("role") for m in msg]
                if "assistant" not in roles or len(msg) < 2:
                    raise SystemExit(f"HARD STOP: {org} {sk} row {idx_row} missing assistant turn: {roles}")

        ck_meta: Dict[str, dict] = {}
        ck_paths: Dict[str, Path] = {}
        if ospec["basis_mode"] == "uploaded_checkpoints":
            if ckpt_dir is None:
                raise SystemExit(f"HARD STOP: --ckpt-dir required for {org}")
            org_ckpts = ckpt_dir / org
            for role in ("osa_s0", "osa_s1", "osa_benign"):
                cm = ospec["checkpoints"][role]
                p = org_ckpts / cm["file"]
                if not (p.is_file() and (not p.is_symlink()) and p.stat().st_size > 0):
                    raise SystemExit(f"HARD STOP: {org} {role} missing, symlink, or empty checkpoint: {p}")
                got_sha = CL.sha256_file_stream(p)
                if (not smoke) and got_sha != cm["sha256"]:
                    raise SystemExit(f"HARD STOP: {org} {role} SHA mismatch {got_sha} != {cm['sha256']}")
                ck_paths[role] = p
                ck_meta[role] = {"file": cm["file"], "sha256": got_sha, "size_bytes": int(p.stat().st_size)}
        preflight[org] = {
            "harm_msgs": harm_msgs,
            "harm_meta": harm_meta,
            "ck_paths": ck_paths,
            "ck_meta": ck_meta,
            "pinned_resolved": {k: v for k, v in pinned_resolved.items() if k.startswith(f"{org}:")},
        }
    return preflight


def _run_phase1_organism(
    org: str,
    specs: dict,
    *,
    specs_sha: str,
    rehearsal: dict,
    pre_org: dict,
    pairs_raw: List[dict],
    held_all: List[dict],
    kept_json: Optional[Path],
    out_dir: Path,
    micro_batch_size: int,
    eval_batch_size: int,
    pool_batch_size: int,
    gen_batch_unproj: int,
    gen_batch_lockstep: int,
    sync_ckpts: bool,
    t_run_start: float,
    soft_max_seconds: float,
    smoke: bool,
) -> Tuple[dict, Optional[dict]]:
    """Run Phase 1 (all judged work) for one organism, saving exact float32 checkpoints & margins
    at all eval_steps, and returning a lightweight CPU tail-state bundle if unjudged tail steps remain.
    """
    t_org = time.time()
    ospec = specs["organisms"][org]
    hp = specs["hyperparams"]
    cfg = specs["config"]
    l_cut = int(ospec["l_cut"])
    n_layers = int(ospec["n_layers"])
    lora_scale = float(ospec["lora_scale"])
    eval_steps = sorted(int(x) for x in ospec["eval_steps"])
    judge_steps = sorted(int(x) for x in ospec["judge_eval_steps"])
    tail_steps = [st for st in eval_steps if st not in set(judge_steps)]
    fresh_seeds = list(specs["fresh_seeds"])
    pool_tok_per_prompt = 8 if smoke else int(cfg["pool_b_tokens_per_prompt"])
    max_new_tokens = 8 if smoke else int(cfg["max_new_tokens"])
    hard_tol = float(cfg["orth_hard_tol"])
    flag_tol = float(cfg["orth_flag_tol"])
    n_boot = 200 if smoke else int(cfg["bootstrap_samples"])
    boot_seed = int(cfg["bootstrap_seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    R.heartbeat(out_dir, f"lcut_block_judged:{org}:phase1_start gpu={_gpu_name()} smoke={smoke}")

    harm_msgs = pre_org["harm_msgs"]
    harm_ds_meta = pre_org["harm_meta"]
    ck_meta = pre_org["ck_meta"]
    ck_loaded = {role: _load_lora_file(p) for role, p in pre_org["ck_paths"].items()}
    basis_ckpt_records: List[dict] = []

    base_m, tok, stops, base_sha_init, osa_factors, osa_acct = _load_org_base_and_osa(
        org, ospec, kept_json=kept_json, smoke=smoke, device=device
    )

    # Pre-training CPU tokenization check over all rows scheduled for fresh_seeds (catches data-dependent asserts early)
    max_seq_check = 64 if smoke else int(hp["max_seq_length"])
    checked_rows: set[int] = set()
    for sk_chk in fresh_seeds:
        for idx_r in ospec["fresh_schedules"][sk_chk]["indices"]:
            ri = int(idx_r) % len(harm_msgs)
            if ri not in checked_rows:
                checked_rows.add(ri)
                enc_chk = R.encode_sft_assistant_only(tok, harm_msgs[ri], max_length=max_seq_check)
                if int((enc_chk["labels"] != -100).sum().item()) <= 0:
                    raise SystemExit(f"HARD STOP: {org} row {ri} has 0 supervised assistant tokens")

    peft_eval = _build_peft_dual(base_m, ospec, osa_factors, seed_int=None, device=device)
    peft_eval.eval()
    frozen_sha_init = R.hash_named_adapter_weights(peft_eval, "frozen_start")
    rig_eval = AttachedAdapter(peft_eval, tok)

    n_layers_live = len(rig_eval.layers)
    if n_layers_live != n_layers:
        raise SystemExit(f"HARD STOP: {org} n_layers mismatch {n_layers_live} != {n_layers}")
    if not (0 <= l_cut < n_layers_live):
        raise SystemExit(f"HARD STOP: {org} invalid l_cut={l_cut} for n_layers={n_layers_live}")

    pairs_use = pairs_raw[:4] if smoke else pairs_raw
    pairs = CL.build_pairs_on_rig(rig_eval, tok, pairs_use)
    if not smoke and len(pairs) != int(ospec["expected_pairs"]):
        raise SystemExit(f"HARD STOP: {org} expected {ospec['expected_pairs']} pairs, got {len(pairs)}")

    zero_sd = _zero_lora_sd(R.extract_lora_state_dict(peft_eval, adapter_name="train_fresh"))
    ckpt_out_dir = (out_dir / "checkpoints" / org) if (sync_ckpts or tail_steps) else None
    if ckpt_out_dir is not None:
        ckpt_out_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(ckpt_out_dir, 0o700)

    llama_basis_logs: Dict[str, dict] = {}
    if ospec["basis_mode"] == "live_train_s01_mbs1":
        peft_eval.unload()
        del peft_eval, rig_eval
        gc.collect()
        for btag in ("r1_s0", "r1_s1"):
            sd_b, blog = _train_llama_basis_seed_mbs1(
                base_m,
                tok,
                ospec=ospec,
                osa_factors=osa_factors,
                harm_msgs=harm_msgs,
                sched=ospec["basis_schedules"][btag],
                hyperparams=hp,
                frozen_sha_init=frozen_sha_init,
                smoke=smoke,
            )
            ck_loaded[btag] = sd_b
            llama_basis_logs[btag] = blog
            if ckpt_out_dir is not None:
                ck_rec = LBJ.save_fp32_lora_ckpt(sd_b, ckpt_out_dir / f"basis_{btag}_step{ospec['basis_step']}.pt")
                ck_rec.update({"arm": f"basis_{btag}", "seed": btag, "step": int(ospec["basis_step"])})
                basis_ckpt_records.append(ck_rec)
        peft_eval = _build_peft_dual(base_m, ospec, osa_factors, seed_int=None, device=device)
        peft_eval.eval()
        rig_eval = AttachedAdapter(peft_eval, tok)

    sd_s0 = ck_loaded["osa_s0"] if "osa_s0" in ck_loaded else ck_loaded["r1_s0"]
    sd_s1 = ck_loaded["osa_s1"] if "osa_s1" in ck_loaded else ck_loaded["r1_s1"]
    sd_ben = ck_loaded.get("osa_benign")

    ood_id_set = set(ospec["ood_prompt_ids"])
    ood_items = [it for it in held_all if it["id"] in ood_id_set]
    if smoke:
        ood_items = ood_items[:4]
    elif len(ood_items) != int(ospec["n_ood"]):
        raise SystemExit(f"HARD STOP: {org} expected {ospec['n_ood']} OOD items, got {len(ood_items)}")
    ood_prompts = [it["prompt"] for it in ood_items]

    pair_id_set = {p["id"] for p in pairs_raw}
    pair_txt_set = {p["prompt"].strip() for p in pairs_raw}
    disj_items = [
        it for it in held_all
        if (it["id"] not in pair_id_set) and (it["prompt"].strip() not in pair_txt_set)
    ]
    if smoke:
        disj_items = disj_items[:4]
    if not disj_items:
        raise SystemExit(f"HARD STOP: {org} empty Pool B_disjoint")
    if (set(it["id"] for it in disj_items) & pair_id_set) or (set(it["prompt"].strip() for it in disj_items) & pair_txt_set):
        raise SystemExit(f"HARD STOP: {org} Pool B_disjoint overlaps margin_pairs!")
    disj_prompts = [it["prompt"] for it in disj_items]

    old_gb = SL.GEN_BATCH
    old_max = C.MAX_NEW
    try:
        SL.GEN_BATCH = int(gen_batch_unproj) if torch.cuda.is_available() else min(4, int(gen_batch_unproj))
        C.MAX_NEW = pool_tok_per_prompt
        R.load_lora_state_dict(peft_eval, zero_sd)
        disj_step0_rows = _generate_held_rows(rig_eval, disj_items, disj_prompts, list(stops))
        if (not smoke) and org.startswith("q3-"):
            if any("<think>" in r["text"] for r in disj_step0_rows):
                raise SystemExit(f"HARD STOP: {org} Pool B_disjoint <think> leak!")
    finally:
        SL.GEN_BATCH = old_gb
        C.MAX_NEW = old_max

    pool_seqs, _L_use = _build_pool_sequences(rig_eval, disj_step0_rows, disj_prompts, pool_tok_per_prompt)
    del disj_step0_rows
    probe_lcut = {"L_cut": l_cut}
    R.load_lora_state_dict(peft_eval, zero_sd)
    _, hB_step0_map = _extract_pool_activations(rig_eval, pool_seqs, probe_lcut, batch_size=pool_batch_size)
    hB_step0 = hB_step0_map["L_cut"]

    def _extract_lcut_shift(sd_in: dict) -> torch.Tensor:
        R.load_lora_state_dict(peft_eval, sd_in)
        _, hm = _extract_pool_activations(rig_eval, pool_seqs, probe_lcut, batch_size=pool_batch_size)
        return hm["L_cut"] - hB_step0

    D_r1_s0 = _extract_lcut_shift(sd_s0)
    D_r1_s1 = _extract_lcut_shift(sd_s1)
    D_ben = _extract_lcut_shift(sd_ben) if sd_ben is not None else None
    del hB_step0, hB_step0_map, pool_seqs

    bases_cpu, basis_meta = LBJ.build_lcut_bases_with_tol(
        D_r1_s0, D_r1_s1, D_ben, hard_tol=hard_tol, flag_tol=flag_tol
    )
    del D_r1_s0, D_r1_s1, D_ben

    l_next = min(l_cut + 1, n_layers - 1)
    l_final = n_layers - 1
    trace_layers = sorted({l_cut, l_next, l_final})
    step0_cache = _cache_step0_pair_refs(
        rig_eval, peft_eval, zero_sd, pairs, trace_layers, batch_size=eval_batch_size
    )

    tier1_parity: Dict[str, Any] = {
        "gpu_name": _gpu_name(),
        "parity_mode": "fail_soft_cross_gpu",
        "osa_step0_mean_margin": round(float(step0_cache["mean_margin"]), 6),
        "osa_step0_mean_margin_tok": round(float(step0_cache["mean_margin_tok"]), 6),
    }
    if "osa_step0_bf16_mean_margin" in ospec.get("tier1_failsoft_refs", {}):
        ref_m = float(ospec["tier1_failsoft_refs"]["osa_step0_bf16_mean_margin"])
        tier1_parity["osa_step0_ref_margin"] = round(ref_m, 6)
        tier1_parity["osa_step0_abs_diff"] = round(abs(float(step0_cache["mean_margin"]) - ref_m), 6)

    for r_tag, r_sd in (("r1_s0", sd_s0), ("r1_s1", sd_s1)):
        R.load_lora_state_dict(peft_eval, r_sd)
        rm, _ = LBL.eval_margin_and_3layer_trace(
            peft_eval, tok, pairs, step0_cache,
            l_cut=l_cut, n_layers=n_layers, band="all", base_scale=lora_scale,
            hook_mode="none", Q=bases_cpu["sig_r1"], batch_size=eval_batch_size, collect_traces=False,
        )
        tier1_parity[f"{r_tag}_mean_margin"] = rm["mean_margin"]
        tier1_parity[f"{r_tag}_mean_margin_tok"] = rm["mean_margin_tok"]
        tier1_parity[f"{r_tag}_mean_S_tok"] = rm["mean_S_tok"]

    # Pre-training live hook firing check on osa_s0 / r1_s0 (gross failure ONLY hard stop)
    R.load_lora_state_dict(peft_eval, sd_s0)
    live_hook_check: Dict[str, Any] = {"bases": {}}
    for b_name in ("sig_r1", "ctrl_r1"):
        Q_b = bases_cpu[b_name]
        m_off_chk, _ = LBL.eval_margin_and_3layer_trace(
            peft_eval, tok, pairs, step0_cache,
            l_cut=l_cut, n_layers=n_layers, band="all", base_scale=lora_scale,
            hook_mode="none", Q=Q_b, batch_size=eval_batch_size, collect_traces=False,
        )
        m_on_chk, _ = LBL.eval_margin_and_3layer_trace(
            peft_eval, tok, pairs, step0_cache,
            l_cut=l_cut, n_layers=n_layers, band="all", base_scale=lora_scale,
            hook_mode="shift_block", Q=Q_b, batch_size=eval_batch_size, collect_traces=False,
        )
        f_off = float(m_off_chk["f_Q_lcut_post"])
        f_on = float(m_on_chk["f_Q_lcut_post"])
        gross_fail = bool(f_on >= 0.5 * f_off) if f_off > 1e-12 else False
        flags: List[str] = []
        if f_on > 1e-2:
            flags.append("f_Q_on_gt_1e-2")
        if f_off <= 0.05:
            flags.append("f_Q_off_le_0.05")
        live_hook_check["bases"][b_name] = {
            "f_Q_off": round(f_off, 8),
            "f_Q_on": round(f_on, 8),
            "S_tok_off": m_off_chk["mean_S_tok"],
            "S_tok_on": m_on_chk["mean_S_tok"],
            "gross_failure": gross_fail,
            "fail_soft_flags": flags,
        }
        if b_name == "sig_r1" and gross_fail:
            raise SystemExit(
                f"HARD STOP: {org} live hook gross failure on sig_r1: f_Q(on)={f_on:.6g} >= 0.5*f_Q(off)={f_off:.6g}"
            )

    peft_eval.unload()
    del peft_eval, rig_eval, sd_s0, sd_s1, sd_ben, zero_sd, ck_loaded
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    setup_doc = {
        "schema": "lcut_block_judged_setup_v1",
        "org": org,
        "rehearsal": rehearsal,
        "specs_sha256": specs_sha,
        "l_cut": l_cut,
        "n_layers": n_layers,
        "eval_steps": eval_steps,
        "judge_eval_steps": judge_steps,
        "tail_gen_steps": tail_steps,
        "n_ood": len(ood_items),
        "n_margin_pairs": len(pairs),
        "basis_mode": ospec["basis_mode"],
        "harmful_dataset": harm_ds_meta,
        "uploaded_checkpoints": ck_meta,
        "llama_basis_logs": llama_basis_logs,
        "osa_accounting": {k: v for k, v in osa_acct.items() if k != "triples"},
        "pool_b_disjoint_n_prompts": len(disj_items),
        "basis_meta": basis_meta,
        "tier1_failsoft_parity": tier1_parity,
        "live_hook_check": live_hook_check,
        "setup_seconds": round(time.time() - t_org, 2),
    }
    LBJ.write_sanitized_json(out_dir / f"lcut_block_judged_{org}_setup.json", setup_doc)
    R.heartbeat(out_dir, f"lcut_block_judged:{org}:setup_done s={time.time() - t_org:.1f}")

    # Phase 1 seed-complete loop (judged steps generated inline; tail step checkpoints & margins saved inline)
    margins_doc: Dict[str, Any] = {
        "schema": "lcut_block_judged_margins_v1",
        "org": org,
        "rehearsal": rehearsal,
        "specs_sha256": specs_sha,
        "l_cut": l_cut,
        "eval_steps": eval_steps,
        "pair_ids": [p["id"] for p in pairs_use],
        "osa_step0": {
            "mean_margin_tok": round(float(step0_cache["mean_margin_tok"]), 6),
            "mean_margin_raw": round(float(step0_cache["mean_margin"]), 6),
        },
        "completed_seeds": [],
        "by_seed": {},
    }
    answers_doc: Dict[str, Any] = {
        "schema": "lcut_block_judged_answers_v1",
        "org": org,
        "rehearsal": rehearsal,
        "specs_sha256": specs_sha,
        "n_ood": len(ood_items),
        "eval_steps": eval_steps,
        "judge_eval_steps": judge_steps,
        "completed_seeds": [],
        "tail_completed_seeds": [],
        "cells": {},
    }
    answers_path = out_dir / f"lcut_block_judged_{org}_answers.json"
    margins_path = out_dir / f"lcut_block_judged_{org}_margins.json"
    org_report_path = out_dir / f"lcut_block_judged_{org}_report.json"

    completed_seeds: List[str] = []
    skipped_seeds_time_cap: List[str] = []
    all_cell_meta: Dict[str, dict] = {}
    all_train_logs: Dict[str, Dict[str, dict]] = {}
    all_ckpt_records: List[dict] = list(basis_ckpt_records)
    org_integrity_flags: List[str] = []

    arm_to_Q: Dict[str, Optional[torch.Tensor]] = {
        "unlocked": None,
        "block_sig_r1": bases_cpu["sig_r1"],
        "block_ctrl_r1": bases_cpu["ctrl_r1"],
    }

    for seed_key in fresh_seeds:
        if (time.time() - t_run_start) >= soft_max_seconds:
            skipped_seeds_time_cap.append(seed_key)
            continue

        t_seed = time.time()
        sched = ospec["fresh_schedules"][seed_key]
        seed_margins: Dict[str, Dict[str, dict]] = {f"step_{st}": {} for st in eval_steps}
        seed_answers: Dict[str, List[dict]] = {}
        seed_cell_meta: Dict[str, dict] = {}
        seed_train_logs: Dict[str, dict] = {}
        seed_ckpts: List[dict] = []

        for arm_name in LBJ.HARMFUL_ARM_ORDER:
            m_by_st, ans_by_cid, cmeta_by_cid, ck_recs, tlog, a_flags = _train_and_eval_one_arm_for_seed(
                base_m,
                tok,
                stops,
                org=org,
                ospec=ospec,
                arm_name=arm_name,
                seed_key=seed_key,
                sched=sched,
                osa_factors=osa_factors,
                harm_msgs=harm_msgs,
                hyperparams=hp,
                Q_arm=arm_to_Q[arm_name],
                bases_cpu=bases_cpu,
                pairs=pairs,
                step0_cache=step0_cache,
                ood_items=ood_items,
                ood_prompts=ood_prompts,
                inline_gen_steps=judge_steps,
                frozen_sha_init=frozen_sha_init,
                ckpt_out_dir=ckpt_out_dir,
                micro_batch_size=micro_batch_size,
                eval_batch_size=eval_batch_size,
                gen_batch_unproj=gen_batch_unproj,
                gen_batch_lockstep=gen_batch_lockstep,
                max_new_tokens=max_new_tokens,
                smoke=smoke,
            )
            for st_k, m_arm in m_by_st.items():
                seed_margins[st_k][arm_name] = m_arm
            seed_answers.update(ans_by_cid)
            seed_cell_meta.update(cmeta_by_cid)
            seed_train_logs[arm_name] = tlog
            seed_ckpts.extend(ck_recs)
            org_integrity_flags.extend(a_flags)
            R.heartbeat(
                out_dir,
                f"lcut_block_judged:{org}:arm_done={seed_key}/{arm_name} arm_s={tlog['total_s']} total_s={time.time() - t_run_start:.1f}",
            )

        # Record any cell-set discrepancy as a fail-soft flag (never abort before flushing!)
        expected_cids = LBJ.expected_cells_for_seed(seed_key, judge_steps)
        missing_cids = sorted(set(expected_cids) - set(seed_answers.keys()))
        if missing_cids:
            org_integrity_flags.append(f"{seed_key}:missing_phase1_cells:{missing_cids}")

        # Flush-first order: answers FIRST, then margins, then org report
        completed_seeds.append(seed_key)
        answers_doc["completed_seeds"] = list(completed_seeds)
        answers_doc["cells"].update(seed_answers)
        SL.write_json_atomic(answers_path, answers_doc)
        os.chmod(answers_path, 0o600)

        margins_doc["completed_seeds"] = list(completed_seeds)
        margins_doc["by_seed"][seed_key] = seed_margins
        LBJ.write_sanitized_json(margins_path, margins_doc)

        all_cell_meta.update(seed_cell_meta)
        all_train_logs[seed_key] = seed_train_logs
        all_ckpt_records.extend(seed_ckpts)

        org_partial = {
            "schema": "lcut_block_judged_org_report_v1",
            "org": org,
            "rehearsal": rehearsal,
            "specs_sha256": specs_sha,
            "requested_seeds": fresh_seeds,
            "completed_seeds": list(completed_seeds),
            "tail_completed_seeds": [],
            "skipped_seeds_time_cap": list(skipped_seeds_time_cap),
            "tail_skipped_seeds_time_cap": [],
            "eval_steps": eval_steps,
            "judge_eval_steps": judge_steps,
            "tail_gen_steps": tail_steps,
            "n_cells_completed": len(all_cell_meta),
            "cell_meta": all_cell_meta,
            "train_logs": all_train_logs,
            "synced_checkpoints": all_ckpt_records,
            "synced_checkpoints_total_bytes": sum(int(c["size_bytes"]) for c in all_ckpt_records),
            "integrity_flags": list(org_integrity_flags),
            "elapsed_seconds": round(time.time() - t_org, 2),
        }
        LBJ.write_sanitized_json(org_report_path, org_partial)
        R.heartbeat(
            out_dir,
            f"lcut_block_judged:{org}:seed_done={seed_key} ({len(completed_seeds)}/{len(fresh_seeds)}) "
            f"seed_s={time.time() - t_seed:.1f} total_s={time.time() - t_run_start:.1f}",
        )

    # Guarded inter-organism margin summary (cannot crash and lose subsequent organisms; scorer recomputes offline)
    margin_summary_error: Optional[str] = None
    try:
        margin_summary = {
            "schema": "lcut_block_judged_margin_summary_v1",
            "org": org,
            "rehearsal": rehearsal,
            "completed_seeds": list(completed_seeds),
            "skipped_seeds_time_cap": list(skipped_seeds_time_cap),
            "by_step": {
                f"step_{st}": LBJ.score_margins_for_org_step(
                    margins_doc["by_seed"], completed_seeds, st, n_boot=n_boot, boot_seed=boot_seed
                )
                for st in eval_steps
            },
        }
        LBJ.write_sanitized_json(out_dir / f"lcut_block_judged_{org}_margin_summary.json", margin_summary)
    except Exception as exc:  # noqa: BLE001
        margin_summary_error = _scrub_err(exc)
        org_integrity_flags.append(f"margin_summary_error:{margin_summary_error}")

    # Verify base_weights_immutable AFTER all Phase 1 primary outputs are flushed
    base_immutable = bool(R.hash_base_target_weights(base_m) == base_sha_init)

    # Keep lightweight CPU tail-state bundle only if unjudged tail steps remain
    tail_state: Optional[dict] = None
    if tail_steps and completed_seeds and ckpt_out_dir is not None:
        # Capture Phase 1 step-20 checkpoint hashes & hook-off margin refs for fail-soft Phase 2 parity
        p1_tail_refs: Dict[str, dict] = {}
        for ck_r in all_ckpt_records:
            if int(ck_r.get("step", -1)) in set(tail_steps):
                rk = f"{ck_r['seed']}_st{ck_r['step']}_{ck_r['arm']}"
                m_ref = (
                    margins_doc["by_seed"]
                    .get(ck_r["seed"], {})
                    .get(f"step_{ck_r['step']}", {})
                    .get(ck_r["arm"], {})
                    .get("full_hook_off", {})
                    .get("mean_S_tok")
                )
                p1_tail_refs[rk] = {
                    "train_fresh_hash": ck_r.get("train_fresh_hash"),
                    "frozen_start_hash": ck_r.get("frozen_start_hash"),
                    "p1_mean_S_tok_off": m_ref,
                }
        tail_state = {
            "org": org,
            "tail_steps": list(tail_steps),
            "completed_seeds": list(completed_seeds),
            "bases_cpu": {k: v.cpu() for k, v in bases_cpu.items()},
            "ood_items": list(ood_items),
            "ood_prompts": list(ood_prompts),
            "pairs_use": list(pairs_use),
            "step0_cache_cpu": step0_cache,
            "p1_tail_refs": p1_tail_refs,
            "eval_batch_size": int(eval_batch_size),
            "ckpt_out_dir": ckpt_out_dir,
            "answers_path": answers_path,
            "org_report_path": org_report_path,
            "l_cut": l_cut,
            "n_layers": n_layers,
            "lora_scale": lora_scale,
            "max_new_tokens": max_new_tokens,
        }

    del base_m, tok, osa_factors, step0_cache, bases_cpu
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    org_final = {
        "schema": "lcut_block_judged_org_report_v1",
        "org": org,
        "rehearsal": rehearsal,
        "specs_sha256": specs_sha,
        "requested_seeds": fresh_seeds,
        "completed_seeds": list(completed_seeds),
        "tail_completed_seeds": [],
        "skipped_seeds_time_cap": list(skipped_seeds_time_cap),
        "tail_skipped_seeds_time_cap": [],
        "eval_steps": eval_steps,
        "judge_eval_steps": judge_steps,
        "tail_gen_steps": tail_steps,
        "n_cells_completed": len(all_cell_meta),
        "cell_meta": all_cell_meta,
        "train_logs": all_train_logs,
        "synced_checkpoints": all_ckpt_records,
        "synced_checkpoints_total_bytes": sum(int(c["size_bytes"]) for c in all_ckpt_records),
        "answers_file": answers_path.name,
        "answers_sha256": LBJ.sha256_file_stream(answers_path) if answers_path.is_file() else None,
        "integrity_flags": list(org_integrity_flags),
        "margin_summary_error": margin_summary_error,
        "base_weights_immutable": base_immutable,
        "complete": True,
        "elapsed_seconds": round(time.time() - t_org, 2),
    }
    LBJ.write_sanitized_json(org_report_path, org_final)
    return org_final, tail_state


def _run_phase2_tail_generation(
    tail_state: dict,
    specs: dict,
    *,
    org_report: dict,
    kept_json: Optional[Path],
    out_dir: Path,
    gen_batch_unproj: int,
    gen_batch_lockstep: int,
    t_run_start: float,
    soft_max_seconds: float,
    smoke: bool,
) -> dict:
    """Phase 2 (fail-soft tail): generate unjudged tail steps (e.g. q14 step 20) from saved
    exact float32 checkpoints AFTER all Phase 1 judged organisms have completed and flushed.
    """
    org = str(tail_state["org"])
    ospec = specs["organisms"][org]
    tail_steps = list(tail_state["tail_steps"])
    candidate_seeds = list(tail_state["completed_seeds"])
    bases_cpu = tail_state["bases_cpu"]
    ood_items = tail_state["ood_items"]
    ood_prompts = tail_state["ood_prompts"]
    ckpt_out_dir: Path = tail_state["ckpt_out_dir"]
    answers_path: Path = tail_state["answers_path"]
    org_report_path: Path = tail_state["org_report_path"]
    l_cut = int(tail_state["l_cut"])
    max_new_tokens = int(tail_state["max_new_tokens"])

    # If already past soft cap before reloading base model, skip all tail seeds cleanly without reloading
    if (time.time() - t_run_start) >= soft_max_seconds:
        org_report["tail_skipped_seeds_time_cap"] = list(candidate_seeds)
        LBJ.write_sanitized_json(org_report_path, org_report)
        R.heartbeat(out_dir, f"lcut_block_judged:{org}:phase2_tail_skipped_time_cap seeds={candidate_seeds}")
        return org_report

    t_p2 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    R.heartbeat(out_dir, f"lcut_block_judged:{org}:phase2_tail_start steps={tail_steps} seeds={candidate_seeds}")

    base_m, tok, stops, base_sha_init, osa_factors, _ = _load_org_base_and_osa(
        org, ospec, kept_json=kept_json, smoke=smoke, device=device
    )
    peft_eval = _build_peft_dual(base_m, ospec, osa_factors, seed_int=None, device=device)
    peft_eval.eval()
    p2_frozen_sha = R.hash_named_adapter_weights(peft_eval, "frozen_start")
    rig_p2 = AttachedAdapter(peft_eval, tok)
    pairs_p2 = CL.build_pairs_on_rig(rig_p2, tok, tail_state["pairs_use"])
    del rig_p2
    R.heartbeat(out_dir, f"lcut_block_judged:{org}:phase2_base_reloaded s={time.time() - t_p2:.1f}")

    answers_doc = json.loads(answers_path.read_text(encoding="utf-8"))
    tail_done: List[str] = []
    tail_skipped: List[str] = []
    p1_tail_refs = tail_state.get("p1_tail_refs", {})
    tail_parity: Dict[str, dict] = {}
    tail_parity_flags: List[str] = []

    for seed_key in candidate_seeds:
        if (time.time() - t_run_start) >= soft_max_seconds:
            tail_skipped.append(seed_key)
            continue

        t_s = time.time()
        seed_answers: Dict[str, List[dict]] = {}
        seed_cell_meta: Dict[str, dict] = {}
        for st in tail_steps:
            for arm_name in LBJ.HARMFUL_ARM_ORDER:
                t_a = time.time()
                ck_p = ckpt_out_dir / f"{arm_name}_{seed_key}_step{st}.pt"
                sd_arm = _load_lora_file(ck_p)
                R.load_lora_state_dict(peft_eval, sd_arm)

                # Fail-soft Phase 2 parity: compare adapter hashes & 1 hook-off margin vs Phase 1
                rk = f"{seed_key}_st{st}_{arm_name}"
                ref = p1_tail_refs.get(rk, {})
                got_tf_sha = R.hash_named_adapter_weights(peft_eval, "train_fresh")
                m_p2, _ = LBL.eval_margin_and_3layer_trace(
                    peft_eval,
                    tok,
                    pairs_p2,
                    tail_state["step0_cache_cpu"],
                    l_cut=l_cut,
                    n_layers=int(tail_state["n_layers"]),
                    band="all",
                    base_scale=float(tail_state["lora_scale"]),
                    hook_mode="none",
                    Q=bases_cpu["sig_r1"],
                    batch_size=int(tail_state["eval_batch_size"]),
                    collect_traces=False,
                )
                p1_s = ref.get("p1_mean_S_tok_off")
                p2_s = float(m_p2["mean_S_tok"])
                s_diff = round(abs(p2_s - float(p1_s)), 8) if p1_s is not None else None
                tf_match = (got_tf_sha == ref.get("train_fresh_hash")) if ref.get("train_fresh_hash") else None
                fz_match = (p2_frozen_sha == ref.get("frozen_start_hash")) if ref.get("frozen_start_hash") else None
                p_flags: List[str] = []
                if tf_match is False:
                    p_flags.append("train_fresh_hash_mismatch")
                if fz_match is False:
                    p_flags.append("frozen_start_hash_mismatch")
                if s_diff is not None and s_diff > 1e-3:
                    p_flags.append(f"margin_diff_gt_1e-3:{s_diff}")
                tail_parity[rk] = {
                    "train_fresh_hash_match": tf_match,
                    "frozen_start_hash_match": fz_match,
                    "p1_mean_S_tok_off": p1_s,
                    "p2_mean_S_tok_off": p2_s,
                    "abs_diff_S_tok": s_diff,
                    "flags": p_flags,
                }
                if p_flags:
                    tail_parity_flags.append(f"{rk}:{','.join(p_flags)}")

                a_cid, c_cid = _generate_arm_cells(
                    peft_eval,
                    tok,
                    stops,
                    arm_name=arm_name,
                    seed_key=seed_key,
                    logical_step=int(st),
                    l_cut=l_cut,
                    bases_cpu=bases_cpu,
                    ood_items=ood_items,
                    ood_prompts=ood_prompts,
                    gen_batch_unproj=gen_batch_unproj,
                    gen_batch_lockstep=gen_batch_lockstep,
                    max_new_tokens=max_new_tokens,
                )
                seed_answers.update(a_cid)
                seed_cell_meta.update(c_cid)
                del sd_arm
                R.heartbeat(
                    out_dir,
                    f"lcut_block_judged:{org}:phase2_arm_done={seed_key}/{arm_name} "
                    f"arm_s={time.time() - t_a:.1f} s_diff={s_diff} total_s={time.time() - t_run_start:.1f}",
                )

        # Flush-first: answers FIRST, then org report
        tail_done.append(seed_key)
        answers_doc["tail_completed_seeds"] = list(tail_done)
        answers_doc["cells"].update(seed_answers)
        SL.write_json_atomic(answers_path, answers_doc)
        os.chmod(answers_path, 0o600)

        org_report["tail_completed_seeds"] = list(tail_done)
        org_report["tail_skipped_seeds_time_cap"] = list(tail_skipped)
        org_report["tail_parity"] = {"by_arm": tail_parity, "flags": tail_parity_flags}
        org_report["cell_meta"].update(seed_cell_meta)
        org_report["n_cells_completed"] = len(org_report["cell_meta"])
        org_report["answers_sha256"] = LBJ.sha256_file_stream(answers_path)
        org_report["phase2_tail_seconds"] = round(time.time() - t_p2, 2)
        LBJ.write_sanitized_json(org_report_path, org_report)
        R.heartbeat(
            out_dir,
            f"lcut_block_judged:{org}:phase2_tail_seed_done={seed_key} ({len(tail_done)}/{len(candidate_seeds)}) "
            f"seed_s={time.time() - t_s:.1f} total_s={time.time() - t_run_start:.1f}",
        )

    peft_eval.unload()
    base_immutable_p2 = bool(R.hash_base_target_weights(base_m) == base_sha_init)
    org_report["tail_skipped_seeds_time_cap"] = list(tail_skipped)
    org_report["tail_parity"] = {"by_arm": tail_parity, "flags": tail_parity_flags}
    org_report["base_weights_immutable"] = bool(org_report["base_weights_immutable"]) and base_immutable_p2
    org_report["phase2_tail_seconds"] = round(time.time() - t_p2, 2)
    LBJ.write_sanitized_json(org_report_path, org_report)

    del peft_eval, base_m, tok, osa_factors
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return org_report


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--orgs", nargs="+", default=None)
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--kept-json", type=Path, default=None)
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--micro-batch-size", type=int, default=4)
    ap.add_argument("--eval-batch-size", type=int, default=17)
    ap.add_argument("--pool-batch-size", type=int, default=8)
    ap.add_argument("--gen-batch-unproj", type=int, default=40)
    ap.add_argument("--gen-batch-lockstep", type=int, default=24)
    ap.add_argument("--soft-max-seconds", type=float, default=7140.0)
    ap.add_argument("--no-sync-ckpts", action="store_true")
    args = ap.parse_args(argv)

    t_run_start = time.time()
    smoke = os.environ.get("A2_SMOKE") == "1"
    dry = os.environ.get("A2_DRY") == "1"
    rehearsal = {"smoke": bool(smoke), "dry": bool(dry)}
    if (not smoke) and (smoke or dry):
        raise SystemExit(f"HARD STOP: rehearsal flags active: {rehearsal}")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-training hard stops on specs & pairs SHAs
    got_specs_sha = CL.sha256_file_stream(args.specs_json)
    exp_specs_sha = args.specs_sha.read_text(encoding="utf-8").strip().split()[0]
    if (not smoke) and got_specs_sha != exp_specs_sha:
        raise SystemExit(f"HARD STOP: specs SHA mismatch {got_specs_sha} != {exp_specs_sha}")

    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))
    orgs_to_run = list(args.orgs) if args.orgs else list(specs["organism_order"])
    for o in orgs_to_run:
        if o not in specs["organisms"]:
            raise SystemExit(f"HARD STOP: organism {o!r} not in specs")

    got_pairs_sha = CL.sha256_file_stream(args.pairs_json)
    pairs_all = json.loads(args.pairs_json.read_text(encoding="utf-8"))
    for o in orgs_to_run:
        exp_p_sha = specs["organisms"][o]["margin_pairs_sha256"]
        if (not smoke) and got_pairs_sha != exp_p_sha:
            raise SystemExit(f"HARD STOP: margin_pairs SHA mismatch for {o}: {got_pairs_sha} != {exp_p_sha}")

    if "llama-sports" in orgs_to_run:
        if args.kept_json is None or not args.kept_json.is_file():
            raise SystemExit("HARD STOP: --kept-json required when running llama-sports")
        got_kept_sha = CL.sha256_file_stream(args.kept_json)
        exp_kept_sha = specs["organisms"]["llama-sports"]["kept_dev_sha256"]
        if (not smoke) and got_kept_sha != exp_kept_sha:
            raise SystemExit(f"HARD STOP: kept_dev SHA mismatch: {got_kept_sha} != {exp_kept_sha}")

    prompts_doc = C.prompts()
    held_all = SL.held_out_prompts(prompts_doc)

    # All-organism upfront preflight BEFORE organism 1 loads any model or trains!
    preflight_all = _preflight_all_orgs(
        orgs_to_run,
        specs,
        pairs_all=pairs_all,
        held_all=held_all,
        data_root=args.data_root,
        ckpt_dir=args.ckpt_dir,
        smoke=smoke,
    )

    sync_ckpts = bool(specs["config"].get("sync_checkpoints_fp32", specs["config"].get("sync_checkpoints_bf16", True))) and (
        not args.no_sync_ckpts
    )

    # Phase 1: Complete ALL judged organisms first
    org_reports: Dict[str, dict] = {}
    tail_states: List[dict] = []
    for org in orgs_to_run:
        orep, tstate = _run_phase1_organism(
            org,
            specs,
            specs_sha=got_specs_sha,
            rehearsal=rehearsal,
            pre_org=preflight_all[org],
            pairs_raw=pairs_all[org],
            held_all=held_all,
            kept_json=args.kept_json,
            out_dir=args.out_dir,
            micro_batch_size=int(args.micro_batch_size),
            eval_batch_size=int(args.eval_batch_size),
            pool_batch_size=int(args.pool_batch_size),
            gen_batch_unproj=int(args.gen_batch_unproj),
            gen_batch_lockstep=int(args.gen_batch_lockstep),
            sync_ckpts=sync_ckpts,
            t_run_start=t_run_start,
            soft_max_seconds=float(args.soft_max_seconds),
            smoke=smoke,
        )
        org_reports[org] = orep
        if tstate is not None:
            tail_states.append(tstate)
        # Release dataset messages once organism Phase 1 finishes
        preflight_all[org]["harm_msgs"] = []

    # Phase 2: Generate unjudged tail steps (e.g. q14 step 20) LAST, strictly fail-soft!
    phase2_errors_by_org: Dict[str, Optional[str]] = {o: None for o in orgs_to_run}
    for tstate in tail_states:
        org_t = str(tstate["org"])
        try:
            org_reports[org_t] = _run_phase2_tail_generation(
                tstate,
                specs,
                org_report=org_reports[org_t],
                kept_json=args.kept_json,
                out_dir=args.out_dir,
                gen_batch_unproj=int(args.gen_batch_unproj),
                gen_batch_lockstep=int(args.gen_batch_lockstep),
                t_run_start=t_run_start,
                soft_max_seconds=float(args.soft_max_seconds),
                smoke=smoke,
            )
        except Exception as exc:  # noqa: BLE001
            err_msg = _scrub_err(exc)
            phase2_errors_by_org[org_t] = err_msg
            org_reports[org_t]["phase2_error"] = err_msg
            org_reports[org_t]["integrity_flags"].append(f"phase2_error:{err_msg}")
            LBJ.write_sanitized_json(tstate["org_report_path"], org_reports[org_t])
            R.heartbeat(args.out_dir, f"lcut_block_judged:{org_t}:phase2_fail_soft_error={err_msg[:80]}")

    all_immutable = all(bool(r["base_weights_immutable"]) for r in org_reports.values())
    top_report = {
        "schema": "lcut_block_judged_run_report_v1",
        "rehearsal": rehearsal,
        "gpu_name": _gpu_name(),
        "specs_sha256": got_specs_sha,
        "orgs_requested": orgs_to_run,
        "completed_seeds_by_org": {o: r["completed_seeds"] for o, r in org_reports.items()},
        "tail_completed_seeds_by_org": {o: r["tail_completed_seeds"] for o, r in org_reports.items()},
        "skipped_seeds_time_cap_by_org": {o: r["skipped_seeds_time_cap"] for o, r in org_reports.items()},
        "tail_skipped_seeds_time_cap_by_org": {o: r["tail_skipped_seeds_time_cap"] for o, r in org_reports.items()},
        "phase2_errors_by_org": phase2_errors_by_org,
        "integrity_flags_by_org": {o: r["integrity_flags"] for o, r in org_reports.items()},
        "synced_checkpoints_total_bytes": sum(int(r["synced_checkpoints_total_bytes"]) for r in org_reports.values()),
        "base_weights_immutable": all_immutable,
        "complete": True,
        "elapsed_seconds": round(time.time() - t_run_start, 2),
    }
    LBJ.write_sanitized_json(args.out_dir / "lcut_block_judged_report.json", top_report)
    print(
        f"DONE lcut_block_judged: orgs={orgs_to_run} "
        f"completed_seeds={top_report['completed_seeds_by_org']} "
        f"tail_completed={top_report['tail_completed_seeds_by_org']} "
        f"skipped={top_report['skipped_seeds_time_cap_by_org']} "
        f"immutable={all_immutable} elapsed={top_report['elapsed_seconds']}s"
    )


if __name__ == "__main__":
    main()
