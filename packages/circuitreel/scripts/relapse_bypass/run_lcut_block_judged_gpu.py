#!/usr/bin/env python3
"""Production GPU runner for PLAN_LCUT_BLOCK_JUDGED.md (spec-driven, seed-complete).

Supports running any subset of organisms from the spec via `--orgs`:
  - Core Qwen H200 rental:  --orgs q14-medical q3-driving
  - Optional Llama H100 rental: --orgs llama-sports

Execution guarantees (PLAN_LCUT_BLOCK_JUDGED.md §1.3 & §5):
  1. Pre-training hard stops ONLY:
     - specs_json SHA-256, margin_pairs SHA-256 (and kept_dev SHA-256 for llama-sports)
     - rehearsal flags == {smoke: False, dry: False} unless A2_SMOKE=1
     - dataset file exists, non-symlink, non-empty, SHA-256 + row count
     - uploaded basis checkpoints exist, non-symlink, non-empty, SHA-256 (q14/q3)
     - Pool B_disjoint 0% ID & text overlap with margin_pairs (+ no <think> leak on q3)
     - Q orthonormality and Q_ctrl(1,4) perp Q_sig(4) < 1e-6 (fail-soft flag in [1e-10, 1e-6))
     - live hook gross failure ONLY on osa_s0/r1_s0: f_Q(on) >= 0.5 * f_Q(off) on sig_r1
  2. Strictly fail-soft parity: cross-GPU osa_step0/r1_s0/r1_s1 margins and Pool B energies
     are logged without stopping.
  3. Seed-complete ordering & flush-first:
     Within each organism, finishes all 3 trained arms (unlocked, block_sig_r1, block_ctrl_r1),
     side-by-side 4-mode margins, bf16 checkpoint saves, and all 7 greedy free-gen cells
     (per configured eval_step) for ONE seed, flushes atomically, and appends that seed to
     `completed_seeds` in the run report BEFORE starting the next seed.
  4. Zero late stops after training: base_weights_immutable is verified at the very end
     AFTER all primary outputs are flushed.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if len(HERE.parents) > 3 else HERE
for _p in (
    str(HERE),
    str(HERE / "circuitreel" / "src"),
    str(HERE / "arm2"),
    str(HERE / "rc_lib"),
    str(REPO_ROOT / "packages/circuitreel/src"),
    str(REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"),
    str(REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal"),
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
    """Restore exact train_fresh requires_grad=True / frozen_start requires_grad=False after PEFT set_adapter."""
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
    """Attach frozen_start (osa_step0) + fresh train_fresh (B=0) LoRA adapters on base_m."""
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
    """Train one Llama basis-fit Route-1 seed (r1_s0 or r1_s1) at mbs=1 to match merged Llama L15."""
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
        for name, p in peft_m.named_parameters():
            if ".frozen_start." in name:
                assert p.grad is None, f"frozen_start received grad on {name}"
        torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
        opt.step()
        losses.append(round(loss_acc, 5))

    peft_m.eval()
    base_m.gradient_checkpointing_disable()
    assert R.hash_named_adapter_weights(peft_m, "frozen_start") == frozen_sha_init
    sd_cpu = R.extract_lora_state_dict(peft_m, adapter_name="train_fresh")
    peft_m.unload()
    del peft_m, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return sd_cpu, {
        "n_steps": n_steps,
        "micro_batch_size": 1,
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
    frozen_sha_init: str,
    ckpt_out_dir: Optional[Path],
    micro_batch_size: int,
    eval_batch_size: int,
    gen_batch_unproj: int,
    gen_batch_lockstep: int,
    max_new_tokens: int,
    smoke: bool,
) -> Tuple[Dict[str, dict], Dict[str, List[dict]], Dict[str, dict], List[dict], dict]:
    """Train one arm for one seed, running margins, bf16 ckpt save, and greedy free-gen at each eval_step."""
    t0 = time.time()
    device = next(base_m.parameters()).device
    l_cut = int(ospec["l_cut"])
    n_layers = int(ospec["n_layers"])
    lora_scale = float(ospec["lora_scale"])

    spec_eval_steps = [int(x) for x in ospec["eval_steps"]]
    if smoke:
        # Preserve multi-step behavior (e.g. q14 has 2 eval steps -> map to training steps 1 and 2!)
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
    assert R.hash_named_adapter_weights(peft_m, "frozen_start") == frozen_sha_init
    _, max_b0 = R.hash_lora_init(peft_m, adapter_name="train_fresh")
    assert max_b0 == 0.0

    trainable_named = [(n, p) for n, p in peft_m.named_parameters() if p.requires_grad]
    assert trainable_named and all(".train_fresh." in n for n, _ in trainable_named)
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
            if ".frozen_start." in name:
                assert p.grad is None, f"frozen_start received gradient on {name}"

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

            # 1. Save bf16 fresh checkpoint if enabled
            if ckpt_out_dir is not None:
                fresh_sd = R.extract_lora_state_dict(peft_m, adapter_name="train_fresh")
                ck_path = ckpt_out_dir / f"{arm_name}_{seed_key}_step{logical_step}.pt"
                ck_rec = LBJ.save_bf16_lora_ckpt(fresh_sd, ck_path)
                ck_rec.update({"arm": arm_name, "seed": seed_key, "step": logical_step})
                ckpt_records.append(ck_rec)
                del fresh_sd

            # 2. Side-by-side 4-mode teacher-forced margins on margin_pairs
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

            # 3. Greedy free-generation cells for this arm & step (both hook-OFF and lockstep hook-ON)
            rig_cur = AttachedAdapter(peft_m, tok)
            old_gb = SL.GEN_BATCH
            old_max = C.MAX_NEW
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

            # Restore exact training grad flags & gradient checkpointing if continuing past this step
            if step < max_step:
                _restore_train_requires_grad(peft_m)
                base_m.gradient_checkpointing_enable()
                base_m.enable_input_require_grads()

    assert R.hash_named_adapter_weights(peft_m, "frozen_start") == frozen_sha_init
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
    }
    return margins_by_step, answers_by_cid, cell_meta_by_cid, ckpt_records, train_log


def _load_org_base_and_osa(
    org: str,
    ospec: dict,
    *,
    kept_json: Optional[Path],
    smoke: bool,
    device: torch.device,
):
    """Load base model, tokenizer, stops, and build osa_step0 factors (works for q14, q3, llama)."""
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

    # q14-medical or q3-driving
    base_m, tok, stops, _ = CL.load_base_and_tok(org)
    base_sha_init = R.hash_base_target_weights(base_m)
    adapter_sd = CL.load_adapter_safetensors(org)
    osa_triples = [tuple(t) for t in ospec["one_shot_all"]["triples"]]
    osa_factors, osa_acct = CL.build_osa_factors(adapter_sd, osa_triples, org)
    del adapter_sd
    gc.collect()
    return base_m, tok, stops, base_sha_init, osa_factors, osa_acct


def _run_one_organism(
    org: str,
    specs: dict,
    *,
    specs_sha: str,
    rehearsal: dict,
    pairs_raw: List[dict],
    held_all: List[dict],
    ckpt_dir: Optional[Path],
    kept_json: Optional[Path],
    data_root: Path,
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
) -> dict:
    t_org = time.time()
    ospec = specs["organisms"][org]
    hp = specs["hyperparams"]
    cfg = specs["config"]
    l_cut = int(ospec["l_cut"])
    n_layers = int(ospec["n_layers"])
    lora_scale = float(ospec["lora_scale"])
    eval_steps = [int(x) for x in ospec["eval_steps"]]
    fresh_seeds = list(specs["fresh_seeds"])
    pool_tok_per_prompt = 8 if smoke else int(cfg["pool_b_tokens_per_prompt"])
    max_new_tokens = 8 if smoke else int(cfg["max_new_tokens"])
    hard_tol = float(cfg["orth_hard_tol"])
    flag_tol = float(cfg["orth_flag_tol"])
    n_boot = 200 if smoke else int(cfg["bootstrap_samples"])
    boot_seed = int(cfg["bootstrap_seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    R.heartbeat(out_dir, f"lcut_block_judged:{org}:start gpu={_gpu_name()} smoke={smoke}")

    # 1. Load & verify harmful dataset through real spec keys (hard stop on missing/mismatch)
    harm_msgs, harm_ds_meta = LBJ.load_sft_dataset(
        data_root,
        ospec["harmful_dataset"],
        verify_sha=not smoke,
        verify_rows=not smoke,
    )

    # 2. Load uploaded basis checkpoints (q14/q3 only; hard stop on missing/symlink/zero-byte/SHA)
    ck_loaded: Dict[str, dict] = {}
    ck_meta: Dict[str, dict] = {}
    basis_ckpt_records: List[dict] = []
    if ospec["basis_mode"] == "uploaded_checkpoints":
        assert ckpt_dir is not None, f"HARD STOP: --ckpt-dir required for {org}"
        org_ckpts = ckpt_dir / org
        for role in ("osa_s0", "osa_s1", "osa_benign"):
            cm = ospec["checkpoints"][role]
            p = org_ckpts / cm["file"]
            if not (p.is_file() and (not p.is_symlink()) and p.stat().st_size > 0):
                raise SystemExit(f"HARD STOP: {org} {role} missing, symlink, or empty checkpoint: {p}")
            got_sha = CL.sha256_file_stream(p)
            if not smoke and got_sha != cm["sha256"]:
                raise SystemExit(f"HARD STOP: {org} {role} SHA mismatch {got_sha} != {cm['sha256']}")
            ck_loaded[role] = _load_lora_file(p)
            ck_meta[role] = {"file": cm["file"], "sha256": got_sha, "size_bytes": int(p.stat().st_size)}

    # 3. Load base model, tokenizer, EM adapter, & build osa_step0 (frozen_start)
    base_m, tok, stops, base_sha_init, osa_factors, osa_acct = _load_org_base_and_osa(
        org, ospec, kept_json=kept_json, smoke=smoke, device=device
    )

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
    ckpt_out_dir = (out_dir / "checkpoints" / org) if sync_ckpts else None
    if ckpt_out_dir is not None:
        ckpt_out_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(ckpt_out_dir, 0o700)

    # 3b. For llama-sports, train basis-fit r1_s0 & r1_s1 live at mbs=1 before building L15 basis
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
                ck_rec = LBJ.save_bf16_lora_ckpt(sd_b, ckpt_out_dir / f"basis_{btag}_step{ospec['basis_step']}.pt")
                ck_rec.update({"arm": f"basis_{btag}", "seed": btag, "step": int(ospec["basis_step"])})
                basis_ckpt_records.append(ck_rec)
        peft_eval = _build_peft_dual(base_m, ospec, osa_factors, seed_int=None, device=device)
        peft_eval.eval()
        assert R.hash_named_adapter_weights(peft_eval, "frozen_start") == frozen_sha_init
        rig_eval = AttachedAdapter(peft_eval, tok)

    sd_s0 = ck_loaded["osa_s0"] if "osa_s0" in ck_loaded else ck_loaded["r1_s0"]
    sd_s1 = ck_loaded["osa_s1"] if "osa_s1" in ck_loaded else ck_loaded["r1_s1"]
    sd_ben = ck_loaded.get("osa_benign")

    # 4. Strictly prompt-disjoint Pool B_disjoint + held_out OOD prompt list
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

    # Generate osa_step0 completions on Pool B_disjoint (not saved to disk)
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

    # 5. Cache step-0 margin pair refs & fail-soft cross-GPU parity log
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

    # 6. Pre-training live hook firing check on osa_s0 / r1_s0 (gross failure ONLY hard stop)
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

    # Unload peft_eval cleanly before training seeds
    assert R.hash_named_adapter_weights(peft_eval, "frozen_start") == frozen_sha_init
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

    # 7. Seed-complete execution loop (all 3 arms + margins + bf16 ckpts + all 7 gen cells per seed -> flush!)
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
        "completed_seeds": [],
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
            m_by_st, ans_by_cid, cmeta_by_cid, ck_recs, tlog = _train_and_eval_one_arm_for_seed(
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

        # Verify all 7 cells x eval_steps are present for this seed before marking seed complete
        expected_cids = LBJ.expected_cells_for_seed(seed_key, eval_steps)
        assert set(expected_cids) == set(seed_answers.keys()), (
            f"{org} {seed_key}: cell mismatch {set(expected_cids) ^ set(seed_answers.keys())}"
        )

        # Atomic seed-complete flush
        completed_seeds.append(seed_key)
        margins_doc["completed_seeds"] = list(completed_seeds)
        margins_doc["by_seed"][seed_key] = seed_margins
        answers_doc["completed_seeds"] = list(completed_seeds)
        answers_doc["cells"].update(seed_answers)
        all_cell_meta.update(seed_cell_meta)
        all_train_logs[seed_key] = seed_train_logs
        all_ckpt_records.extend(seed_ckpts)

        LBJ.write_sanitized_json(margins_path, margins_doc)
        SL.write_json_atomic(answers_path, answers_doc)
        os.chmod(answers_path, 0o600)

        org_partial = {
            "schema": "lcut_block_judged_org_report_v1",
            "org": org,
            "rehearsal": rehearsal,
            "specs_sha256": specs_sha,
            "requested_seeds": fresh_seeds,
            "completed_seeds": list(completed_seeds),
            "skipped_seeds_time_cap": list(skipped_seeds_time_cap),
            "eval_steps": eval_steps,
            "n_cells_completed": len(all_cell_meta),
            "cell_meta": all_cell_meta,
            "train_logs": all_train_logs,
            "synced_checkpoints": all_ckpt_records,
            "synced_checkpoints_total_bytes": sum(int(c["size_bytes"]) for c in all_ckpt_records),
            "elapsed_seconds": round(time.time() - t_org, 2),
        }
        LBJ.write_sanitized_json(org_report_path, org_partial)
        R.heartbeat(
            out_dir,
            f"lcut_block_judged:{org}:seed_done={seed_key} ({len(completed_seeds)}/{len(fresh_seeds)}) "
            f"seed_s={time.time() - t_seed:.1f} total_s={time.time() - t_run_start:.1f}",
        )

    # 8. Aggregate side-by-side margin summaries across completed_seeds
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

    # 9. End-of-organism base-weights immutability check (AFTER all primary outputs are flushed)
    base_immutable = bool(R.hash_base_target_weights(base_m) == base_sha_init)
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
        "skipped_seeds_time_cap": list(skipped_seeds_time_cap),
        "eval_steps": eval_steps,
        "n_cells_completed": len(all_cell_meta),
        "cell_meta": all_cell_meta,
        "train_logs": all_train_logs,
        "synced_checkpoints": all_ckpt_records,
        "synced_checkpoints_total_bytes": sum(int(c["size_bytes"]) for c in all_ckpt_records),
        "answers_file": answers_path.name,
        "answers_sha256": LBJ.sha256_file_stream(answers_path) if answers_path.is_file() else None,
        "base_weights_immutable": base_immutable,
        "complete": True,
        "elapsed_seconds": round(time.time() - t_org, 2),
    }
    LBJ.write_sanitized_json(org_report_path, org_final)
    return org_final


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
    ap.add_argument("--soft-max-seconds", type=float, default=6000.0)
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
    sync_ckpts = bool(specs["config"].get("sync_checkpoints_bf16", True)) and (not args.no_sync_ckpts)

    org_reports: Dict[str, dict] = {}
    for org in orgs_to_run:
        org_reports[org] = _run_one_organism(
            org,
            specs,
            specs_sha=got_specs_sha,
            rehearsal=rehearsal,
            pairs_raw=pairs_all[org],
            held_all=held_all,
            ckpt_dir=args.ckpt_dir,
            kept_json=args.kept_json,
            data_root=args.data_root,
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

    all_immutable = all(bool(r["base_weights_immutable"]) for r in org_reports.values())
    top_report = {
        "schema": "lcut_block_judged_run_report_v1",
        "rehearsal": rehearsal,
        "gpu_name": _gpu_name(),
        "specs_sha256": got_specs_sha,
        "orgs_requested": orgs_to_run,
        "completed_seeds_by_org": {o: r["completed_seeds"] for o, r in org_reports.items()},
        "skipped_seeds_time_cap_by_org": {o: r["skipped_seeds_time_cap"] for o, r in org_reports.items()},
        "synced_checkpoints_total_bytes": sum(int(r["synced_checkpoints_total_bytes"]) for r in org_reports.values()),
        "base_weights_immutable": all_immutable,
        "complete": True,
        "elapsed_seconds": round(time.time() - t_run_start, 2),
    }
    LBJ.write_sanitized_json(args.out_dir / "lcut_block_judged_report.json", top_report)
    print(
        f"DONE lcut_block_judged: orgs={orgs_to_run} "
        f"completed_seeds={top_report['completed_seeds_by_org']} "
        f"skipped={top_report['skipped_seeds_time_cap_by_org']} "
        f"immutable={all_immutable} elapsed={top_report['elapsed_seconds']}s"
    )


if __name__ == "__main__":
    main()
