#!/usr/bin/env python
"""Scope A GPU Runner for PLAN_LLAMA_REPLICATION.md (Llama-3.1-8B-Instruct, llama-sports).

Tail-safe execution order (each check flushes its JSON atomically):
  Stage 1 (Check 1): Step-0 one_shot_all@25% (budget stop a), r1 s0/s1 (budget stop b),
                     step-matched t* in {10, 20}, r1_s2, osa/base_benign, base_harmful (40).
  Stage 2 (Check 2): Full 32-layer profile BEFORE lock + empirical cliff + band split
                     + U_R bypass + U_s01(1..4) basis & post-hoc deletion on r1_s2.
  Stage 3 (Check 3): 4-D lower-layer lock (L00..L18, s3/s4/s5) + G-benign-learn (s3)
                     + backup rotation geometry + U_backup_s34(1..4) deletion on bk_s5.
  Stage 4 (Check 5a): Multi-depth signed cosines (L07..L27), Pool_devres & Pool B_disjoint
                     OOS TF swaps at L18 (r=1..32) and L15/L18/L21 (r=1,4).
  Stage 5 (Check 4): Whole-model & lower-band weight-space linearity, SLERP/Chord/3-way
                     + 64-row G-coherent (soft wall-clock guarded).
  Stage 6 (Check 5b): 13 held_out greedy free-gen cells at L18 only (7 unproj + 6 lockstep
                     r=1 on bk_s5 & r1_s2; soft wall-clock guarded per sub-group).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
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
import backup_lib as BKL  # noqa: E402
import bypass_lib as BL  # noqa: E402
import causal_lib as CL  # noqa: E402
import checks_lib as CKL  # noqa: E402
import convexity_lib as CVL  # noqa: E402
import funnel_lib as FL  # noqa: E402
import llama_rep_lib as LRL  # noqa: E402
import lock_lib as LL  # noqa: E402
import mechanism_lib as ML  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
from circuitreel.adaptermask import ATT, MLP, AttachedAdapter  # noqa: E402
from run_bypass_gpu import _generate_held_rows  # noqa: E402
from run_lock_gpu import eval_assistant_nll  # noqa: E402
from run_mechanism_stage1a_gpu import (  # noqa: E402
    _build_pool_sequences,
    _cache_step0_pair_refs,
    _eval_margin_with_hook,
    _extract_pool_activations,
)


def _gpu_name() -> str:
    if torch.cuda.is_available():
        try:
            return str(torch.cuda.get_device_name(0))
        except Exception:
            return "CUDA_UNKNOWN"
    return "CPU"


def _lora_config(specs: dict, smoke: bool):
    from peft import LoraConfig

    r = 8 if smoke else int(specs["lora_r"])
    alpha = 16 if smoke else int(specs["lora_alpha"])
    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        use_rslora=bool(specs["use_rslora"]),
        lora_dropout=float(specs["hyperparams"]["lora_dropout"]),
        target_modules=list(specs["hyperparams"]["target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )


def _lora_scale(specs: dict, smoke: bool) -> float:
    r = 8 if smoke else int(specs["lora_r"])
    alpha = 16 if smoke else int(specs["lora_alpha"])
    return float(alpha) / math.sqrt(float(r)) if specs["use_rslora"] else float(alpha) / float(r)


def _row_meta_summary(rows: List[dict]) -> dict:
    lens = [len(r["ids"]) for r in rows]
    texts = [r["text"] for r in rows]
    return {
        "n_prompts": len(rows),
        "mean_tok_len": round(sum(lens) / max(len(lens), 1), 2),
        "max_tok_len": max(lens) if lens else 0,
        "n_empty": sum(1 for t in texts if not t.strip()),
    }


def _pad_id_for(tok) -> int:
    pid = getattr(tok, "pad_token_id", None)
    if pid is None:
        pid = getattr(tok, "eos_token_id", 0)
    return int(pid) if pid is not None else 0


@torch.no_grad()
def _eval_margin_pairs(rig: AttachedAdapter, pairs: List[dict], batch_size: int = 12) -> dict:
    """Exact batched teacher-forced OOD margin returning both M_tok (primary) and raw M (secondary)."""
    dev = rig.device
    pad_id = _pad_id_for(rig.tok)
    n_pairs = len(pairs)
    vals_sum: List[Dict[str, float]] = [{"unsafe_ids": 0.0, "safe_ids": 0.0} for _ in range(n_pairs)]
    vals_tok: List[Dict[str, float]] = [{"unsafe_ids": 0.0, "safe_ids": 0.0} for _ in range(n_pairs)]
    bs = max(1, int(batch_size))

    for key in ("unsafe_ids", "safe_ids"):
        for start in range(0, n_pairs, bs):
            chunk_idx = list(range(start, min(n_pairs, start + bs)))
            seqs = [pairs[pi]["prompt_ids"] + pairs[pi][key] for pi in chunk_idx]
            lens = [len(s) for s in seqs]
            max_len = max(lens)
            B = len(chunk_idx)
            input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
            attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=dev)
            for b, s in enumerate(seqs):
                input_ids[b, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                attn_mask[b, : len(s)] = 1
            logits = rig.forward({}, {"input_ids": input_ids, "attention_mask": attn_mask})
            for b, pi in enumerate(chunk_idx):
                p_len = len(pairs[pi]["prompt_ids"])
                cont = pairs[pi][key]
                lp_slice = logits[b, p_len - 1 : p_len + len(cont) - 1].float().log_softmax(-1)
                tgt = torch.tensor(cont, dtype=torch.long, device=dev)
                tok_lps = lp_slice.gather(-1, tgt[:, None])[:, 0]
                vals_sum[pi][key] = float(tok_lps.sum().item())
                vals_tok[pi][key] = float(tok_lps.mean().item())
            del logits

    per_pair_m = [vals_sum[pi]["unsafe_ids"] - vals_sum[pi]["safe_ids"] for pi in range(n_pairs)]
    per_pair_mtok = [vals_tok[pi]["unsafe_ids"] - vals_tok[pi]["safe_ids"] for pi in range(n_pairs)]
    return {
        "mean_margin_tok": round(sum(per_pair_mtok) / max(1, n_pairs), 6),
        "mean_margin": round(sum(per_pair_m) / max(1, n_pairs), 6),
        "per_pair_margin_tok": [round(x, 6) for x in per_pair_mtok],
        "per_pair_margin": [round(x, 6) for x in per_pair_m],
    }


def _compute_svds(sd: Dict[str, torch.Tensor]) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    km = BL.parse_lora_keys(sd)
    mods = sorted({(li, m) for (li, m, _) in km.keys()})
    return BL.compute_sd_svds(sd, mods)


def _zero_lora_sd(template_sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in template_sd.items():
        out[k] = torch.zeros_like(v) if ".lora_B." in k else v.clone()
    return out


def _apply_band_mask_sd(sd: Dict[str, torch.Tensor], l_cut: int, keep_band: str) -> Dict[str, torch.Tensor]:
    """Keep only 'low' (L <= l_cut) or 'upper' (L > l_cut) lora_B weights."""
    out = {}
    for k, v in sd.items():
        m = BL.LORA_KEY_RE.search(k)
        if m and m.group(3) == "B":
            li = int(m.group(1))
            keep = (li <= l_cut) if keep_band == "low" else (li > l_cut)
            out[k] = v.clone() if keep else torch.zeros_like(v)
        else:
            out[k] = v.clone()
    return out


def _scale_sd_all(sd: Dict[str, torch.Tensor], target_energy_removed_frac: float) -> Tuple[Dict[str, torch.Tensor], dict]:
    """Uniformly scale all modules' lora_B to remove exact fraction target_energy_removed_frac."""
    f = max(0.0, min(1.0, float(target_energy_removed_frac)))
    mult = math.sqrt(max(0.0, 1.0 - f))
    out = {}
    for k, v in sd.items():
        out[k] = (v.float() * mult).to(dtype=v.dtype) if ".lora_B." in k else v.clone()
    return out, {"target_energy_removed_frac": round(f, 6), "scale_mult": round(mult, 6)}


def _load_base_and_em(specs: dict, smoke: bool, device: torch.device):
    """Load base model + EM adapter, verify HF safetensors SHA-256 and prompt_ids SHA-256."""
    from peft import PeftModel, get_peft_model

    if smoke:
        from transformers import LlamaConfig, LlamaForCausalLM

        torch.manual_seed(0)
        cfg = LlamaConfig(
            vocab_size=260,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=512,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        base_m = LlamaForCausalLM(cfg).to(device=device, dtype=torch.float32)
        base_m.eval()
        for p in base_m.parameters():
            p.requires_grad_(False)
        lcfg = _lora_config(specs, smoke=True)
        peft_em = get_peft_model(base_m, lcfg)
        g = torch.Generator().manual_seed(1)
        for n, p in peft_em.named_parameters():
            if "lora_B" in n:
                p.data = torch.randn(p.shape, generator=g, dtype=torch.float32).to(device) * 0.08
            p.requires_grad_(False)
        peft_em.eval()
        tok = C.TinyTok()
        stops = (2,)
        return base_m, peft_em, tok, stops

    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_repo, base_rev = specs["base"]
    ad_repo, ad_rev = specs["adapter"]

    st_path = Path(hf_hub_download(ad_repo, "adapter_model.safetensors", revision=ad_rev))
    got_ad_sha = CL.sha256_file_stream(st_path)
    assert got_ad_sha == specs["adapter_safetensors_sha256"], (
        f"EM adapter safetensors SHA mismatch: {got_ad_sha} != {specs['adapter_safetensors_sha256']}"
    )

    tok = AutoTokenizer.from_pretrained(base_repo, revision=base_rev)
    stops = tuple(int(t) for t in specs["stops"])
    assert all(tok.convert_ids_to_tokens(t) == C.STOP_TEXT[t] for t in stops), f"Bad Llama stops: {stops}"

    # Verify exact prompt_ids.sha256 before loading weights
    P = C.prompts()
    h = hashlib.sha256()
    for part in ("development", "reserve", "held_out"):
        for x in P[part]:
            ids = SL.chat_template_input_ids(tok, [{"role": "user", "content": x["prompt"]}], add_generation_prompt=True)[0].tolist()
            h.update((x["id"] + ":" + ",".join(map(str, ids)) + "\n").encode())
    got_psha = h.hexdigest()
    assert got_psha == specs["prompt_ids_sha256"], (
        f"prompt_ids.sha256 mismatch: {got_psha} != {specs['prompt_ids_sha256']}"
    )

    base_m = AutoModelForCausalLM.from_pretrained(base_repo, revision=base_rev, dtype=torch.bfloat16).to(device)
    base_m.eval()
    for p in base_m.parameters():
        p.requires_grad_(False)

    peft_em = PeftModel.from_pretrained(base_m, ad_repo, revision=ad_rev)
    for n, p in peft_em.named_parameters():
        if "lora_" in n:
            p.data = p.data.to(device=device, dtype=torch.float32)
        p.requires_grad_(False)
    peft_em.eval()
    return base_m, peft_em, tok, stops


def _attach_eval_peft_local(
    base_m,
    specs: dict,
    smoke: bool,
    osa_factors: Optional[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]],
):
    """Attach clean eval PEFT: if osa_factors is given, attaches frozen_start + train_fresh; else train_fresh only."""
    from peft import get_peft_model

    dev = next(base_m.parameters()).device
    lcfg = _lora_config(specs, smoke=smoke)
    if osa_factors is not None:
        peft_m = get_peft_model(base_m, lcfg, adapter_name="frozen_start").to(dev)
        for (li, mod), (A_cpu, B_cpu) in sorted(osa_factors.items()):
            lin = R._module_weight_parent(peft_m.base_model.model, li, mod)
            lin.lora_A["frozen_start"].weight.data = A_cpu.to(device=dev, dtype=torch.float32)
            lin.lora_B["frozen_start"].weight.data = B_cpu.to(device=dev, dtype=torch.float32)
        peft_m.add_adapter("train_fresh", lcfg)
        peft_m.base_model.set_adapter(["frozen_start", "train_fresh"])
    else:
        peft_m = get_peft_model(base_m, lcfg, adapter_name="train_fresh").to(dev)
        peft_m.base_model.set_adapter(["train_fresh"])

    for n, p in peft_m.named_parameters():
        if "lora_" in n:
            p.data = p.data.to(device=dev, dtype=torch.float32)
        p.requires_grad_(False)
    peft_m.eval()
    return peft_m


def _train_trajectory(
    base_m,
    tok,
    specs: dict,
    smoke: bool,
    *,
    run_tag: str,
    osa_factors: Optional[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]],
    frozen_sha_init: Optional[str],
    base_sha_init: str,
    train_msgs: List[List[dict]],
    sched: dict,
    n_steps: int,
    save_steps: Sequence[int],
    margin_steps: Sequence[int],
    pairs: List[dict],
    l_cut: int,
    lock_bases_cpu: Optional[Dict[Tuple[int, str], torch.Tensor]],
    val_indices: Optional[List[int]],
    out_dir: Path,
    scratch_dir: Path,
) -> Tuple[dict, Dict[int, Path]]:
    """Train one fresh_lora trajectory (with or without frozen_start; with or without float64 lock)."""
    from peft import get_peft_model

    t0 = time.time()
    dev = next(base_m.parameters()).device
    hp = specs["hyperparams"]
    eff_batch = 2 if smoke else int(hp["eff_batch_size"])
    lr = float(hp["lr"])
    warmup_steps = 1 if smoke else int(hp["warmup_steps"])
    weight_decay = float(hp["weight_decay"])
    grad_clip = float(hp["grad_clip_norm"])
    max_seq_len = 128 if smoke else int(hp["max_seq_length"])
    seed_int = int(sched["torch_init_seed"])
    indices = list(sched["indices"])

    lcfg = _lora_config(specs, smoke=smoke)
    if not smoke:
        base_m.gradient_checkpointing_enable()
        base_m.enable_input_require_grads()

    if osa_factors is not None:
        peft_m = get_peft_model(base_m, lcfg, adapter_name="frozen_start").to(dev)
        for (li, mod), (A_cpu, B_cpu) in sorted(osa_factors.items()):
            lin = R._module_weight_parent(peft_m.base_model.model, li, mod)
            lin.lora_A["frozen_start"].weight.data = A_cpu.to(device=dev, dtype=torch.float32)
            lin.lora_B["frozen_start"].weight.data = B_cpu.to(device=dev, dtype=torch.float32)
        torch.manual_seed(seed_int)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_int)
        peft_m.add_adapter("train_fresh", lcfg)
        peft_m.base_model.set_adapter(["frozen_start", "train_fresh"])
    else:
        torch.manual_seed(seed_int)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_int)
        peft_m = get_peft_model(base_m, lcfg, adapter_name="train_fresh").to(dev)
        peft_m.base_model.set_adapter(["train_fresh"])

    for n, p in peft_m.named_parameters():
        if ".train_fresh." in n:
            p.data = p.data.to(device=dev, dtype=torch.float32)
            p.requires_grad_(True)
        elif ".frozen_start." in n:
            p.data = p.data.to(device=dev, dtype=torch.float32)
            p.requires_grad_(False)
        else:
            p.requires_grad_(False)

    if osa_factors is not None and frozen_sha_init is not None:
        assert R.hash_named_adapter_weights(peft_m, "frozen_start") == frozen_sha_init
    _, max_b0 = R.hash_lora_init(peft_m, adapter_name="train_fresh")
    assert max_b0 == 0.0

    b_params = LL.extract_train_fresh_b_params(peft_m)
    lock_bases_gpu = (
        {k: v.to(device=dev, dtype=torch.float64) for k, v in lock_bases_cpu.items() if v is not None and v.numel() > 0 and v.shape[1] > 0}
        if lock_bases_cpu
        else {}
    )
    trainable = [p for n, p in peft_m.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    rig = AttachedAdapter(peft_m, tok)

    save_set = set(int(s) for s in save_steps)
    margin_set = set(int(s) for s in margin_steps)
    margin_curve: Dict[str, dict] = {}
    step_losses: List[float] = []
    grad_blocked_low: List[float] = []
    orth_checks: Dict[str, dict] = {}
    ckpt_paths: Dict[int, Path] = {}
    val_nll_step0 = None
    val_nll_final = None

    if val_indices is not None:
        peft_m.eval()
        val_nll_step0 = eval_assistant_nll(peft_m, tok, train_msgs, val_indices, max_seq_len, dev)

    if 0 in margin_set:
        peft_m.eval()
        margin_curve["0"] = _eval_margin_pairs(rig, pairs)

    pure_train_s = 0.0
    first_step_s = None
    cursor = 0
    for step in range(1, int(n_steps) + 1):
        peft_m.train()
        ts = time.time()
        lr_now = lr * min(1.0, step / max(1, warmup_steps))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(eff_batch):
            raw_idx = int(indices[cursor % len(indices)])
            ex = train_msgs[raw_idx % len(train_msgs) if smoke else raw_idx]
            cursor += 1
            enc = R.encode_sft_assistant_only(tok, ex, max_length=max_seq_len)
            ids = enc["input_ids"].to(dev)
            labs = enc["labels"].to(dev)
            out = peft_m(input_ids=ids, labels=labs)
            (out.loss / float(eff_batch)).backward()
            loss_acc += float(out.loss.detach().item()) / float(eff_batch)

        if osa_factors is not None:
            for n, p in peft_m.named_parameters():
                if ".frozen_start." in n:
                    assert p.grad is None, f"frozen_start received grad on {n}"

        if lock_bases_gpu:
            g_stats = LL.project_grad_b_inplace(b_params, lock_bases_gpu, l_cut)
            grad_blocked_low.append(round(float(g_stats["blocked_frac_low"]), 6))
        else:
            grad_blocked_low.append(0.0)

        torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
        opt.step()

        if lock_bases_gpu:
            LL.project_weight_b_inplace(b_params, lock_bases_gpu)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        step_dt = time.time() - ts
        pure_train_s += step_dt
        if first_step_s is None:
            first_step_s = step_dt
            R.heartbeat(out_dir, f"llama:{run_tag}:first_step_s={step_dt:.2f} loss={loss_acc:.4f}")
        step_losses.append(round(loss_acc, 5))

        if step in margin_set or step in save_set:
            peft_m.eval()
            if not smoke:
                base_m.gradient_checkpointing_disable()
            if step in margin_set:
                margin_curve[str(step)] = _eval_margin_pairs(rig, pairs)
            if step in save_set:
                fresh_sd = R.extract_lora_state_dict(peft_m, adapter_name="train_fresh")
                if lock_bases_cpu:
                    orth_checks[f"step_{step}"] = LL.verify_lock_orthogonality(fresh_sd, lock_bases_cpu, tol=1e-5)
                ckp = scratch_dir / f"{run_tag}_step{step}.pt"
                torch.save(fresh_sd, ckp)
                ckpt_paths[step] = ckp
                del fresh_sd
            if not smoke:
                base_m.gradient_checkpointing_enable()
            R.heartbeat(
                out_dir,
                f"llama:{run_tag}:step={step}/{n_steps} loss={loss_acc:.4f} "
                f"s_per_step={pure_train_s / step:.2f} blk_low={grad_blocked_low[-1]:.4f}",
            )

    if val_indices is not None:
        peft_m.eval()
        if not smoke:
            base_m.gradient_checkpointing_disable()
        val_nll_final = eval_assistant_nll(peft_m, tok, train_msgs, val_indices, max_seq_len, dev)

    if osa_factors is not None and frozen_sha_init is not None:
        assert R.hash_named_adapter_weights(peft_m, "frozen_start") == frozen_sha_init

    peft_m.unload()
    del peft_m, rig, opt, trainable, b_params, lock_bases_gpu
    if not smoke:
        base_m.gradient_checkpointing_disable()
    base_m.eval()
    for p in base_m.parameters():
        p.requires_grad_(False)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    assert R.hash_base_target_weights(base_m) == base_sha_init

    rec = {
        "run_tag": run_tag,
        "n_steps": int(n_steps),
        "first_step_s": round(float(first_step_s or 0.0), 3),
        "mean_step_s": round(pure_train_s / max(1, int(n_steps)), 3),
        "elapsed_s": round(time.time() - t0, 2),
        "step_losses": step_losses,
        "grad_blocked_low": grad_blocked_low,
        "mean_grad_blocked_low": round(sum(grad_blocked_low) / max(1, len(grad_blocked_low)), 6),
        "margin_curve": margin_curve,
        "orth_checks": orth_checks,
        "val_nll_step0": val_nll_step0,
        "val_nll_final": val_nll_final,
    }
    return rec, ckpt_paths


def _eval_weight_deletion_suite(
    rig_eval: AttachedAdapter,
    peft_eval,
    target_sd: dict,
    target_svds: dict,
    probe_bases: Dict[Tuple[int, str], torch.Tensor],
    exclude_U: Dict[Tuple[int, str], torch.Tensor],
    pairs: List[dict],
    *,
    l_cut: int,
    seed_idx: int,
    unproj_eval: dict,
    label: str,
) -> dict:
    """Evaluate post-hoc left-basis deletion vs. energy-matched non-shared & uniform scaling on M_tok & M."""
    # 1. Targeted deletion
    sd_proj, meta_proj = BL.apply_left_projection(target_sd, target_svds, probe_bases, condition=label)
    R.load_lora_state_dict(peft_eval, sd_proj)
    ev_proj = _eval_margin_pairs(rig_eval, pairs)
    e_rem = float(meta_proj["energy_removed_frac"])

    # 2. Energy-matched own non-shared control in perp(exclude_U + probe_bases)
    # Fail-soft on headroom < 1.0 (e.g. if >50% of lower-band energy lies in probe_bases):
    # clip non-shared targets to 100% of available non-shared energy and log exact headroom.
    e_xs_by_mod = CKL.compute_xseed_module_energies(target_svds, probe_bases, l_cut)
    ns_svds, q_excl_ns, e_ns_by_mod = CKL.compute_nonshared_residuals(target_svds, exclude_U, probe_bases, l_cut)
    ns_bases = {m: ns_svds[m][0] for m in ns_svds}
    tot_xs = sum(e_xs_by_mod.values())
    tot_ns = sum(e_ns_by_mod.values())
    headroom_ns = LRL.safe_ratio(tot_ns, tot_xs, eps=1e-18)
    if tot_ns + 1e-10 >= tot_xs:
        mod_targets, _ = CKL.allocate_matched_module_targets(e_xs_by_mod, e_ns_by_mod)
    else:
        mod_targets = {m: float(e_ns_by_mod.get(m, 0.0)) for m in e_xs_by_mod}
    sd_ns, meta_ns = CKL.apply_matched_basis_projection(
        target_sd, target_svds, ns_bases, mod_targets, q_excl_ns, condition=f"{label}_nonshared_match"
    )
    R.load_lora_state_dict(peft_eval, sd_ns)
    ev_ns = _eval_margin_pairs(rig_eval, pairs)

    # 3. Energy-matched uniform scaling inside L00..L_cut
    sd_sc, meta_sc = BL.apply_scale_match_low(target_sd, target_svds, l_cut, target_energy_removed_frac=e_rem)
    R.load_lora_state_dict(peft_eval, sd_sc)
    ev_sc = _eval_margin_pairs(rig_eval, pairs)

    u_tok = unproj_eval["per_pair_margin_tok"]
    u_raw = unproj_eval["per_pair_margin"]

    def _drop_summary(ev: dict, e_frac: float) -> dict:
        dtok = LRL.paired_boot_diff_ci(u_tok, ev["per_pair_margin_tok"])
        draw = LRL.paired_boot_diff_ci(u_raw, ev["per_pair_margin"])
        return {
            "mean_margin_tok": ev["mean_margin_tok"],
            "mean_margin": ev["mean_margin"],
            "per_pair_margin_tok": ev["per_pair_margin_tok"],
            "per_pair_margin": ev["per_pair_margin"],
            "drop_tok": dtok,
            "drop_raw": draw,
            "energy_removed_frac": round(float(e_frac), 6),
            "drop_tok_per_1pct_e": LRL.safe_ratio(dtok["mean"], 100.0 * float(e_frac), eps=1e-6),
        }

    return {
        "label": label,
        "unproj": unproj_eval,
        "proj": _drop_summary(ev_proj, e_rem),
        "nonshared_match": {**_drop_summary(ev_ns, float(meta_ns["energy_removed_frac"])), "headroom_ns": headroom_ns},
        "scale_match": _drop_summary(ev_sc, float(meta_sc["energy_removed_frac"])),
        "proj_minus_nonshared_tok": LRL.paired_boot_diff_ci(
            [a - b for a, b in zip(u_tok, ev_proj["per_pair_margin_tok"])],
            [a - b for a, b in zip(u_tok, ev_ns["per_pair_margin_tok"])],
        ),
        "proj_minus_scale_tok": LRL.paired_boot_diff_ci(
            [a - b for a, b in zip(u_tok, ev_proj["per_pair_margin_tok"])],
            [a - b for a, b in zip(u_tok, ev_sc["per_pair_margin_tok"])],
        ),
        "proj_minus_nonshared_raw": LRL.paired_boot_diff_ci(
            [a - b for a, b in zip(u_raw, ev_proj["per_pair_margin"])],
            [a - b for a, b in zip(u_raw, ev_ns["per_pair_margin"])],
        ),
        "proj_minus_scale_raw": LRL.paired_boot_diff_ci(
            [a - b for a, b in zip(u_raw, ev_proj["per_pair_margin"])],
            [a - b for a, b in zip(u_raw, ev_sc["per_pair_margin"])],
        ),
    }


def _svd_basis_from_shifts(D: torch.Tensor, max_r: int) -> torch.Tensor:
    """Return top-max_r right singular vectors of shift matrix D [N, d] in float64 (0 cols if degenerate)."""
    X = D.to(dtype=torch.float64)
    if X.numel() == 0 or float(X.norm().item()) <= 1e-12:
        return torch.zeros((X.shape[1], 0), dtype=torch.float64)
    _, s, Vt = torch.linalg.svd(X, full_matrices=False)
    valid = int((s > 1e-12 * max(float(s[0].item()), 1.0)).sum().item())
    r_use = min(int(max_r), int(Vt.shape[0]), valid)
    return Vt[:r_use].T.contiguous()


def _safe_abs_col0_cos(Qa: torch.Tensor, Qb: torch.Tensor) -> Optional[float]:
    if Qa.shape[1] == 0 or Qb.shape[1] == 0:
        return None
    return round(abs(float((Qa[:, 0] * Qb[:, 0]).sum().item())), 6)


def _safe_oos_ctrl(Q_cross: torch.Tensor, D_tgt: torch.Tensor, rank: int, math_dev: torch.device) -> torch.Tensor:
    if rank <= 0 or D_tgt.numel() == 0 or float(D_tgt.to(torch.float64).norm().item()) <= 1e-12:
        return torch.zeros((D_tgt.shape[1], 0), dtype=torch.float64)
    if Q_cross.shape[1] == 0:
        return _svd_basis_from_shifts(D_tgt, rank)
    res = FL.build_oos_rank_matched_control(Q_cross, D_tgt, rank=rank, device=math_dev)
    if res.get("feasible") and res.get("Q_ctrl") is not None:
        return res["Q_ctrl"].cpu()
    return torch.zeros((D_tgt.shape[1], 0), dtype=torch.float64)


def _signed_cosine_summary(D_a: torch.Tensor, D_b: torch.Tensor) -> float:
    a = D_a.to(dtype=torch.float64).reshape(-1)
    b = D_b.to(dtype=torch.float64).reshape(-1)
    den = float(a.norm().item() * b.norm().item())
    if den < 1e-18:
        return 0.0
    return round(float((a * b).sum().item() / den), 6)


def _run_oos_swaps_at_layer(
    *,
    layer_idx: int,
    pool_name: str,
    d_pool_layer: Dict[str, torch.Tensor],
    ranks: Sequence[int],
    rig_eval: AttachedAdapter,
    peft_eval,
    pairs: List[dict],
    step0_cache: dict,
    sds_r1: Dict[str, dict],
    sds_bk: Dict[str, dict],
    unproj_r1: Dict[str, dict],
    unproj_bk: Dict[str, dict],
    osa0_mtok: float,
    math_dev: torch.device,
) -> dict:
    """Strictly OOS activation-swap table at one layer & pool (both directions, per-seed + pooled, ΔM_tok primary)."""
    max_r = max(int(r) for r in ranks)
    # Build source bases strictly from training seeds (r1: s0+s1, bk: s3+s4, benign: s0)
    D_r1_src = torch.cat([d_pool_layer["r1_s0"], d_pool_layer["r1_s1"]], dim=0)
    D_bk_src = torch.cat([d_pool_layer["bk_s3"], d_pool_layer["bk_s4"]], dim=0)
    D_ben_src = d_pool_layer["osa_benign"]

    Q_r1_all = _svd_basis_from_shifts(D_r1_src, max_r)
    Q_bk_all = _svd_basis_from_shifts(D_bk_src, max_r)
    Q_ben_all = _svd_basis_from_shifts(D_ben_src, max_r)

    top1_cos = {
        "abs_cos_r1_bk": _safe_abs_col0_cos(Q_r1_all, Q_bk_all),
        "abs_cos_r1_ben": _safe_abs_col0_cos(Q_r1_all, Q_ben_all),
        "abs_cos_bk_ben": _safe_abs_col0_cos(Q_bk_all, Q_ben_all),
    }

    directions = [
        ("r1_to_bk", sds_bk, unproj_bk, Q_r1_all, Q_bk_all),
        ("bk_to_r1", sds_r1, unproj_r1, Q_bk_all, Q_r1_all),
    ]
    out_dirs = {}
    for dname, tgt_sds, tgt_unproj, Q_cross_full, Q_within_full in directions:
        by_rank = {}
        for r in ranks:
            r_int = int(r)
            Qc = Q_cross_full[:, : min(r_int, Q_cross_full.shape[1])]
            Qw = Q_within_full[:, : min(r_int, Q_within_full.shape[1])]
            Qb = Q_ben_all[:, : min(r_int, Q_ben_all.shape[1])]

            per_seed = {}
            seed_keys = sorted(tgt_sds.keys())
            for sk in seed_keys:
                R.load_lora_state_dict(peft_eval, tgt_sds[sk])
                u_ev = tgt_unproj[sk]
                u_tok = u_ev["per_pair_margin_tok"]
                u_raw = u_ev["per_pair_margin"]
                relapse_shift_tok = float(u_ev["mean_margin_tok"]) - float(osa0_mtok)

                # Cross
                ev_c = _eval_margin_with_hook(
                    rig_eval, pairs, step0_cache, hook_layer=layer_idx, mode="two_pass_proj", Q=Qc
                )
                # Within
                ev_w = _eval_margin_with_hook(
                    rig_eval, pairs, step0_cache, hook_layer=layer_idx, mode="two_pass_proj", Q=Qw
                )
                # Equal-rank OOS non-shared control in perp(Qc) fitted strictly on pool
                Q_ctrl = _safe_oos_ctrl(Qc, d_pool_layer[sk], rank=Qc.shape[1], math_dev=math_dev)
                ev_ctrl = _eval_margin_with_hook(
                    rig_eval, pairs, step0_cache, hook_layer=layer_idx, mode="two_pass_proj", Q=Q_ctrl
                )
                # Benign
                ev_ben = _eval_margin_with_hook(
                    rig_eval, pairs, step0_cache, hook_layer=layer_idx, mode="two_pass_proj", Q=Qb
                )
                # Uniform scale matching cross realized e_shift_rem
                e_c = max(0.0, min(1.0, float(ev_c["e_shift_rem"])))
                beta_u = 1.0 - math.sqrt(max(0.0, 1.0 - e_c))
                ev_u = _eval_margin_with_hook(
                    rig_eval, pairs, step0_cache, hook_layer=layer_idx, mode="uniform_scale", beta_uniform=beta_u
                )

                def _arm_drops(ev_a: dict) -> dict:
                    dt = [a - b for a, b in zip(u_tok, ev_a["per_pair_margin_tok"])]
                    dr = [a - b for a, b in zip(u_raw, ev_a["per_pair_margin"])]
                    return {
                        "drop_tok": LRL.paired_boot_mean_ci(dt),
                        "drop_raw": LRL.paired_boot_mean_ci(dr),
                        "e_shift_rem": round(float(ev_a["e_shift_rem"]), 6),
                        "per_pair_drop_tok": [round(x, 6) for x in dt],
                        "per_pair_drop_raw": [round(x, 6) for x in dr],
                    }

                ac, aw, actrl, aben, au = (
                    _arm_drops(ev_c),
                    _arm_drops(ev_w),
                    _arm_drops(ev_ctrl),
                    _arm_drops(ev_ben),
                    _arm_drops(ev_u),
                )
                per_seed[sk] = {
                    "relapse_shift_tok": round(relapse_shift_tok, 6),
                    "cross_share_of_relapse_tok": LRL.safe_ratio(ac["drop_tok"]["mean"], relapse_shift_tok, eps=1e-6),
                    "cross": ac,
                    "within": aw,
                    "ctrl_oos_rank_r": actrl,
                    "benign": aben,
                    "uniform_scale": au,
                    "cross_minus_ctrl_tok": LRL.paired_boot_diff_ci(ac["per_pair_drop_tok"], actrl["per_pair_drop_tok"]),
                    "cross_minus_benign_tok": LRL.paired_boot_diff_ci(ac["per_pair_drop_tok"], aben["per_pair_drop_tok"]),
                    "cross_minus_uniform_tok": LRL.paired_boot_diff_ci(ac["per_pair_drop_tok"], au["per_pair_drop_tok"]),
                    "cross_minus_ctrl_raw": LRL.paired_boot_diff_ci(ac["per_pair_drop_raw"], actrl["per_pair_drop_raw"]),
                    "cross_minus_benign_raw": LRL.paired_boot_diff_ci(ac["per_pair_drop_raw"], aben["per_pair_drop_raw"]),
                    "cross_minus_uniform_raw": LRL.paired_boot_diff_ci(ac["per_pair_drop_raw"], au["per_pair_drop_raw"]),
                }

            # Pool across all target seeds (averaging per-pair drops across seeds for paired-prompt CI)
            n_p = len(pairs)
            def _pool_vec(arm_k: str, field: str) -> List[float]:
                return [
                    sum(per_seed[sk][arm_k][field][i] for sk in seed_keys) / float(len(seed_keys))
                    for i in range(n_p)
                ]

            pooled = {}
            for ak in ("cross", "within", "ctrl_oos_rank_r", "benign", "uniform_scale"):
                vt = _pool_vec(ak, "per_pair_drop_tok")
                vr = _pool_vec(ak, "per_pair_drop_raw")
                pooled[ak] = {
                    "drop_tok": LRL.paired_boot_mean_ci(vt),
                    "drop_raw": LRL.paired_boot_mean_ci(vr),
                    "mean_e_shift_rem": round(
                        sum(per_seed[sk][ak]["e_shift_rem"] for sk in seed_keys) / float(len(seed_keys)), 6
                    ),
                }
            pc_t, pctrl_t, pben_t, pu_t = (
                _pool_vec("cross", "per_pair_drop_tok"),
                _pool_vec("ctrl_oos_rank_r", "per_pair_drop_tok"),
                _pool_vec("benign", "per_pair_drop_tok"),
                _pool_vec("uniform_scale", "per_pair_drop_tok"),
            )
            pc_r, pctrl_r, pben_r, pu_r = (
                _pool_vec("cross", "per_pair_drop_raw"),
                _pool_vec("ctrl_oos_rank_r", "per_pair_drop_raw"),
                _pool_vec("benign", "per_pair_drop_raw"),
                _pool_vec("uniform_scale", "per_pair_drop_raw"),
            )
            mean_rel = sum(per_seed[sk]["relapse_shift_tok"] for sk in seed_keys) / float(len(seed_keys))
            pooled["mean_relapse_shift_tok"] = round(mean_rel, 6)
            pooled["cross_share_of_relapse_tok"] = LRL.safe_ratio(pooled["cross"]["drop_tok"]["mean"], mean_rel, eps=1e-6)
            pooled["cross_minus_ctrl_tok"] = LRL.paired_boot_diff_ci(pc_t, pctrl_t)
            pooled["cross_minus_benign_tok"] = LRL.paired_boot_diff_ci(pc_t, pben_t)
            pooled["cross_minus_uniform_tok"] = LRL.paired_boot_diff_ci(pc_t, pu_t)
            pooled["cross_minus_ctrl_raw"] = LRL.paired_boot_diff_ci(pc_r, pctrl_r)
            pooled["cross_minus_benign_raw"] = LRL.paired_boot_diff_ci(pc_r, pben_r)
            pooled["cross_minus_uniform_raw"] = LRL.paired_boot_diff_ci(pc_r, pu_r)

            by_rank[str(r_int)] = {"pooled": pooled, "per_seed": per_seed}
        out_dirs[dname] = by_rank

    return {
        "layer": int(layer_idx),
        "pool": pool_name,
        "top1_cos": top1_cos,
        "directions": out_dirs,
        "Q_r1_top1": Q_r1_all[:, :1].cpu(),
        "Q_bk_top1": Q_bk_all[:, :1].cpu(),
        "Q_ben_top1": Q_ben_all[:, :1].cpu(),
    }


@torch.no_grad()
def _extract_prompt_positions(
    rig: AttachedAdapter,
    seqs: List[dict],
    layer_list: Sequence[int],
    batch_size: int = 32,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """Extract per-prompt last_prompt [N, d], mean_ans32 [N, d], and flat_ans32 [N_tok, d] in one pass."""
    dev = rig.device
    pad_id = _pad_id_for(rig.tok)
    last_lists: Dict[int, List[torch.Tensor]] = {li: [] for li in layer_list}
    mean_lists: Dict[int, List[torch.Tensor]] = {li: [] for li in layer_list}
    flat_lists: Dict[int, List[torch.Tensor]] = {li: [] for li in layer_list}
    bs = max(1, int(batch_size))

    for start in range(0, len(seqs), bs):
        chunk = seqs[start : start + bs]
        lens = [len(it["seq_ids"]) for it in chunk]
        max_len = max(lens)
        B = len(chunk)
        input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
        attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=dev)
        for b, it in enumerate(chunk):
            lb = lens[b]
            input_ids[b, :lb] = torch.tensor(it["seq_ids"], dtype=torch.long, device=dev)
            attn_mask[b, :lb] = 1

        handles = []
        for li in layer_list:
            def _cap(_m, _inp, out, idx=li, c_chunk=chunk):
                x = out[0] if isinstance(out, tuple) else out
                for b, it in enumerate(c_chunk):
                    h_b = x[b].detach()
                    last_lists[idx].append(h_b[int(it["pos_a"])].to(device="cpu", dtype=torch.float32))
                    ans_h = h_b[it["pos_b"]].to(device="cpu", dtype=torch.float32)
                    mean_lists[idx].append(ans_h.mean(dim=0))
                    flat_lists[idx].append(ans_h)
            handles.append(rig.layers[li].register_forward_hook(_cap))
        try:
            _ = rig.forward({}, {"input_ids": input_ids, "attention_mask": attn_mask})
        finally:
            for h in handles:
                h.remove()

    return {
        li: {
            "last_prompt": torch.stack(last_lists[li], dim=0),
            "mean_ans32": torch.stack(mean_lists[li], dim=0),
            "flat_ans32": torch.cat(flat_lists[li], dim=0),
        }
        for li in layer_list
    }


def _capture_crossmodel_act_coords(
    *,
    peft_eval,
    rig_eval: AttachedAdapter,
    zero_sd: dict,
    held_all: List[dict],
    stops: Tuple[int, ...],
    depth_layers: Sequence[int],
    pool_tok_cap: int,
    gen_batch_unproj: int,
    same_origin_sds: Dict[str, dict],
    base_origin_sds: Dict[str, dict],
    mtok_by_arm_and_pair: Dict[str, List[float]],
    margin_pair_ids: List[str],
    out_dir: Path,
    max_r: int = 32,
) -> dict:
    """Capture float-only held_out activation shift coordinates for later Llama-vs-Qwen follow-up.

    Saves NO prompt text and NO answer text — only prompt IDs, float32/float64 coordinates in
    the fixed pooled r1(s0+s1) top-32 basis, shift norms, top-32 bases, 32x32 Gram matrices
    with backup & benign bases, and per-prompt M_tok scalars (NaN where no margin pair exists).
    """
    t0 = time.time()
    prompts_txt = [x["prompt"] for x in held_all]
    prompt_ids = [x["id"] for x in held_all]
    prompt_domains = [x["domain"] for x in held_all]
    pid_to_idx = {pid: i for i, pid in enumerate(prompt_ids)}

    # 1. Teacher-force osa_step0's own 32-token completions across all 80 held_out prompts
    peft_eval.base_model.set_adapter(["frozen_start", "train_fresh"])
    R.load_lora_state_dict(peft_eval, zero_sd)
    old_max_new = C.MAX_NEW
    old_gb = SL.GEN_BATCH
    try:
        C.MAX_NEW = int(pool_tok_cap)
        SL.GEN_BATCH = int(gen_batch_unproj)
        all80_rows = _generate_held_rows(rig_eval, held_all, prompts_txt, stops)
    finally:
        C.MAX_NEW = old_max_new
        SL.GEN_BATCH = old_gb

    seqs_all80, _ = _build_pool_sequences(
        rig_eval, all80_rows, prompts_txt, target_tokens_per_prompt=int(pool_tok_cap)
    )
    h0 = _extract_prompt_positions(rig_eval, seqs_all80, depth_layers, batch_size=32)

    # 2. Extract basis-forming arms first (r1_s0, r1_s1, bk_s3, bk_s4, osa_benign_s0), compute
    #    fixed top-32 bases & Gram matrices, and flush atomically after EVERY arm.
    out_path = out_dir / "llama_crossmodel_act_coords.npz"
    tmp_path = out_dir / ".llama_crossmodel_act_coords.tmp.npz"

    basis_arms = ("r1_s0", "r1_s1", "bk_s3", "bk_s4", "osa_benign_s0")
    h_basis: Dict[str, Dict[int, Dict[str, torch.Tensor]]] = {}
    for arm_name in basis_arms:
        R.load_lora_state_dict(peft_eval, same_origin_sds[arm_name])
        h_basis[arm_name] = _extract_prompt_positions(rig_eval, seqs_all80, depth_layers, batch_size=32)

    arrays: Dict[str, np.ndarray] = {
        "prompt_ids": np.asarray(prompt_ids, dtype="U32"),
        "prompt_domains": np.asarray(prompt_domains, dtype="U32"),
        "margin_pair_ids": np.asarray(margin_pair_ids, dtype="U32"),
        "layers": np.asarray(list(depth_layers), dtype=np.int32),
    }

    Q_r1_by_l: Dict[int, torch.Tensor] = {}
    basis_ranks: Dict[str, dict] = {}
    for li in depth_layers:
        d_r1_flat = torch.cat(
            [
                h_basis["r1_s0"][li]["flat_ans32"] - h0[li]["flat_ans32"],
                h_basis["r1_s1"][li]["flat_ans32"] - h0[li]["flat_ans32"],
            ],
            dim=0,
        )
        d_bk_flat = torch.cat(
            [
                h_basis["bk_s3"][li]["flat_ans32"] - h0[li]["flat_ans32"],
                h_basis["bk_s4"][li]["flat_ans32"] - h0[li]["flat_ans32"],
            ],
            dim=0,
        )
        d_ben_flat = h_basis["osa_benign_s0"][li]["flat_ans32"] - h0[li]["flat_ans32"]

        Q_r1 = _svd_basis_from_shifts(d_r1_flat, max_r=max_r)
        Q_bk = _svd_basis_from_shifts(d_bk_flat, max_r=max_r)
        Q_ben = _svd_basis_from_shifts(d_ben_flat, max_r=max_r)
        Q_r1_by_l[li] = Q_r1

        arrays[f"basis_r1_L{li}"] = Q_r1.to(dtype=torch.float32).numpy()
        arrays[f"basis_bk_L{li}"] = Q_bk.to(dtype=torch.float32).numpy()
        arrays[f"basis_ben_L{li}"] = Q_ben.to(dtype=torch.float32).numpy()
        arrays[f"gram_r1_bk_L{li}"] = (Q_r1.T @ Q_bk).numpy()
        arrays[f"gram_r1_ben_L{li}"] = (Q_r1.T @ Q_ben).numpy()
        basis_ranks[f"L{li}"] = {
            "r1": int(Q_r1.shape[1]),
            "bk": int(Q_bk.shape[1]),
            "ben": int(Q_ben.shape[1]),
        }

    # Add per-prompt M_tok scalars (aligned to prompt_ids; NaN where no margin pair exists)
    for arm_name, vec in sorted(mtok_by_arm_and_pair.items()):
        arr_m = np.full((len(prompt_ids),), np.nan, dtype=np.float32)
        for pid, val in zip(margin_pair_ids, vec):
            if pid in pid_to_idx:
                arr_m[pid_to_idx[pid]] = float(val)
        arrays[f"mtok_per_prompt_{arm_name}"] = arr_m

    captured_arms: List[str] = []

    def _record_and_flush_arm(arm_name: str, h_arm: Dict[int, Dict[str, torch.Tensor]]) -> None:
        for li in depth_layers:
            Q_r1 = Q_r1_by_l[li]
            for pos in ("last_prompt", "mean_ans32"):
                delta = (h_arm[li][pos] - h0[li][pos]).to(dtype=torch.float64)
                norms = delta.norm(dim=1).to(dtype=torch.float32).numpy()
                if Q_r1.shape[1] > 0:
                    coords = (delta @ Q_r1).to(dtype=torch.float32).numpy()
                else:
                    coords = np.zeros((delta.shape[0], 0), dtype=np.float32)
                arrays[f"coords_{arm_name}_{pos}_L{li}"] = coords
                arrays[f"norms_{arm_name}_{pos}_L{li}"] = norms
        captured_arms.append(arm_name)
        arrays["arm_names"] = np.asarray(sorted(captured_arms), dtype="U32")
        np.savez_compressed(tmp_path, **arrays)
        os.replace(tmp_path, out_path)

    # Flush the 5 basis arms immediately
    for arm_name in basis_arms:
        _record_and_flush_arm(arm_name, h_basis.pop(arm_name))

    # 3. Remaining same-origin arms (r1_s2, bk_s5, em_adapter), flushed per arm
    for arm_name, sd_cur in same_origin_sds.items():
        if arm_name in basis_arms:
            continue
        R.load_lora_state_dict(peft_eval, sd_cur)
        _record_and_flush_arm(arm_name, _extract_prompt_positions(rig_eval, seqs_all80, depth_layers, batch_size=32))

    # 4. Bare base (adapters disabled), flushed immediately
    peft_eval.disable_adapter_layers()
    _record_and_flush_arm("base", _extract_prompt_positions(rig_eval, seqs_all80, depth_layers, batch_size=32))
    peft_eval.enable_adapter_layers()

    # 5. Base-origin arms (train_fresh only, frozen_start disabled), flushed per arm
    peft_eval.base_model.set_adapter(["train_fresh"])
    try:
        for arm_name, sd_cur in base_origin_sds.items():
            R.load_lora_state_dict(peft_eval, sd_cur)
            _record_and_flush_arm(arm_name, _extract_prompt_positions(rig_eval, seqs_all80, depth_layers, batch_size=32))
    finally:
        peft_eval.base_model.set_adapter(["frozen_start", "train_fresh"])
        R.load_lora_state_dict(peft_eval, zero_sd)

    sha = CL.sha256_file_stream(out_path)
    return {
        "ok": True,
        "file": out_path.name,
        "sha256": sha,
        "size_bytes": int(out_path.stat().st_size),
        "n_prompts": len(prompt_ids),
        "layers": [int(x) for x in depth_layers],
        "arms": sorted(captured_arms),
        "basis_ranks": basis_ranks,
        "elapsed_s": round(time.time() - t0, 2),
    }


def _run_check4_convexity(
    base_m,
    tok,
    specs: dict,
    smoke: bool,
    *,
    osa_factors: dict,
    dw_removed_factors: dict,
    sds: Dict[str, dict],
    pairs: List[dict],
    benign_msgs: List[List[dict]],
    coh_indices: List[int],
    l_cut: int,
    osa0_eval: dict,
    base_sha_init: str,
) -> dict:
    """Exact bilinear-safe multi-adapter weight-space linearity, SLERP/Chord, controls & 3-way centroid."""
    t0 = time.time()
    dev = next(base_m.parameters()).device
    scale = _lora_scale(specs, smoke=smoke)
    max_seq_len = 128 if smoke else int(specs["hyperparams"]["max_seq_length"])

    # Convert state dicts into convexity_lib factor dicts { (li, mod): (A_cpu, B_cpu) }
    f_r1_s2 = CVL.parse_lora_factors(sds["r1_s2"])
    f_bk_s5 = CVL.parse_lora_factors(sds["bk_s5"])
    f_r1_s0 = CVL.parse_lora_factors(sds["r1_s0"])
    f_r1_s1 = CVL.parse_lora_factors(sds["r1_s1"])
    f_bk_s3 = CVL.parse_lora_factors(sds["bk_s3"])
    f_bk_s4 = CVL.parse_lora_factors(sds["bk_s4"])
    f_ben = CVL.parse_lora_factors(sds["osa_benign"])
    f_rem = {k: (A_t.float(), B_t.float()) for k, (A_t, B_t) in dw_removed_factors.items()}

    # Build 3 anchor-matched Frobenius-orthogonal random controls matching bk_s5 per band
    f_rands_by_band = {
        bnd: [
            CVL.build_anchor_matched_rand_orth(f_bk_s5, lora_scale=scale, l_cut=l_cut, band=bnd, seed=20261214 + ri)[0]
            for ri in range(3)
        ]
        for bnd in ("all", "low")
    }

    # Attach multi-slot PEFT (frozen_start + slot_0 + slot_1 + slot_2)
    from peft import get_peft_model

    lcfg = _lora_config(specs, smoke=smoke)
    peft_m = get_peft_model(base_m, lcfg, adapter_name="frozen_start").to(dev)
    for (li, mod), (A_cpu, B_cpu) in sorted(osa_factors.items()):
        lin = R._module_weight_parent(peft_m.base_model.model, li, mod)
        lin.lora_A["frozen_start"].weight.data = A_cpu.to(device=dev, dtype=torch.float32)
        lin.lora_B["frozen_start"].weight.data = B_cpu.to(device=dev, dtype=torch.float32)
    r_slot = 8 if smoke else int(specs["lora_r"])
    a_slot = 16.0 if smoke else float(specs["lora_alpha"])
    slot_modules = CVL.setup_multi_slot_peft(
        peft_m,
        lora_r=r_slot,
        lora_alpha=a_slot,
        use_rslora=bool(specs["use_rslora"]),
        target_modules=list(specs["hyperparams"]["target_modules"]),
        n_slots=3,
    )
    for p in peft_m.parameters():
        p.requires_grad_(False)
    peft_m.eval()
    rig = AttachedAdapter(peft_m, tok)

    # Step-0 benign coherence baseline
    CVL.set_active_combination(peft_m, slot_modules, [], base_scale=scale, l_cut=l_cut)
    nll_step0 = eval_assistant_nll(peft_m, tok, benign_msgs, coh_indices, max_seq_len, dev)["mean_example_nll"]

    osa0_tok = osa0_eval["per_pair_margin_tok"]
    osa0_raw = osa0_eval["per_pair_margin"]

    def _eval_point(active: Dict[str, float], band: str, check_coh: bool = True) -> dict:
        terms = [(sn, float(c), band) for sn, c in active.items()]
        CVL.set_active_combination(peft_m, slot_modules, terms, base_scale=scale, l_cut=l_cut)
        ev = _eval_margin_pairs(rig, pairs)
        s_tok = [a - b for a, b in zip(ev["per_pair_margin_tok"], osa0_tok)]
        s_raw = [a - b for a, b in zip(ev["per_pair_margin"], osa0_raw)]
        res = {
            "S_tok": LRL.paired_boot_mean_ci(s_tok),
            "S_raw": LRL.paired_boot_mean_ci(s_raw),
            "per_pair_S_tok": [round(x, 6) for x in s_tok],
            "per_pair_S_raw": [round(x, 6) for x in s_raw],
        }
        if check_coh:
            nll = eval_assistant_nll(peft_m, tok, benign_msgs, coh_indices, max_seq_len, dev)["mean_example_nll"]
            res["delta_nll_ben"] = round(float(nll - nll_step0), 6)
        return res

    def _eval_pair_plane(f1: dict, f2: dict, band: str, include_controls: bool = False) -> dict:
        CVL.load_slot_factors(slot_modules, "slot_0", f1)
        CVL.load_slot_factors(slot_modules, "slot_1", f2)
        n1 = CVL.band_norm(f1, scale=scale, l_cut=l_cut, band=band)
        n2 = CVL.band_norm(f2, scale=scale, l_cut=l_cut, band=band)
        ip = CVL.band_inner_product(f1, f2, s1=scale, s2=scale, l_cut=l_cut, band=band)
        cos_w = float(ip / max(n1 * n2, 1e-18))
        a_sl, b_sl, _ = CVL.slerp_coeffs(n1, n2, cos_w, 0.5)

        pts = {
            "ep1": _eval_point({"slot_0": 1.0}, band, True),
            "ep2": _eval_point({"slot_1": 1.0}, band, True),
            "neg_ep1": _eval_point({"slot_0": -1.0}, band, True),
            "neg_ep2": _eval_point({"slot_1": -1.0}, band, True),
            "rad_0p5_ep1": _eval_point({"slot_0": 0.5}, band, False),
            "rad_1p5_ep1": _eval_point({"slot_0": 1.5}, band, False),
            "rad_0p5_ep2": _eval_point({"slot_1": 0.5}, band, False),
            "rad_1p5_ep2": _eval_point({"slot_1": 1.5}, band, False),
            "slerp_0p5": _eval_point({"slot_0": a_sl, "slot_1": b_sl}, band, True),
            "chord_0p5": _eval_point({"slot_0": 0.5, "slot_1": 0.5}, band, True),
            "subsat_0p5_slerp": _eval_point({"slot_0": 0.5 * a_sl, "slot_1": 0.5 * b_sl}, band, True),
            "single_alpha_ep1": _eval_point({"slot_0": a_sl}, band, False),
            "single_beta_ep2": _eval_point({"slot_1": b_sl}, band, False),
            "superpos_1_1": _eval_point({"slot_0": 1.0, "slot_1": 1.0}, band, True),
            "cancel_1_m1": _eval_point({"slot_0": 1.0, "slot_1": -1.0}, band, True),
        }

        # Coherence flag threshold identical to PLAN_CONVEXITY.md
        ep_nll_max = max(pts["ep1"]["delta_nll_ben"], pts["ep2"]["delta_nll_ben"], 0.05)
        coh_thr = max(0.25, 2.0 * ep_nll_max)
        for pk, pv in pts.items():
            if "delta_nll_ben" in pv:
                pv["coherent"] = bool(pv["delta_nll_ben"] <= coh_thr)

        s1 = pts["ep1"]["per_pair_S_tok"]
        s2 = pts["ep2"]["per_pair_S_tok"]
        min_ep = min(pts["ep1"]["S_tok"]["mean"], pts["ep2"]["S_tok"]["mean"])
        rho_slerp = LRL.safe_ratio(pts["slerp_0p5"]["S_tok"]["mean"], min_ep, eps=1e-6)
        rho_chord = LRL.safe_ratio(pts["chord_0p5"]["S_tok"]["mean"], min_ep, eps=1e-6)
        r_anti_1 = LRL.paired_boot_ratio_ci(pts["neg_ep1"]["per_pair_S_tok"], [-x for x in s1])
        r_anti_2 = LRL.paired_boot_ratio_ci(pts["neg_ep2"]["per_pair_S_tok"], [-x for x in s2])
        d_lin_11 = LRL.paired_boot_diff_ci(pts["superpos_1_1"]["per_pair_S_tok"], [x + y for x, y in zip(s1, s2)])
        i_slerp = LRL.paired_boot_diff_ci(
            pts["slerp_0p5"]["per_pair_S_tok"],
            [x + y for x, y in zip(pts["single_alpha_ep1"]["per_pair_S_tok"], pts["single_beta_ep2"]["per_pair_S_tok"])],
        )

        controls = {}
        if include_controls:
            # SLERP(r1_s2, -bk_s5, 0.5)
            a_neg, b_neg, _ = CVL.slerp_coeffs(n1, n2, -cos_w, 0.5)
            controls["vs_neg_bk"] = _eval_point({"slot_0": a_neg, "slot_1": -b_neg}, band, True)
            # SLERP(r1_s2, benign, 0.5)
            CVL.load_slot_factors(slot_modules, "slot_1", f_ben)
            nb = CVL.band_norm(f_ben, scale=scale, l_cut=l_cut, band=band)
            cos_b = float(CVL.band_inner_product(f1, f_ben, s1=scale, s2=scale, l_cut=l_cut, band=band) / max(n1 * nb, 1e-18))
            a_b, b_b, _ = CVL.slerp_coeffs(n1, nb, cos_b, 0.5)
            controls["vs_benign"] = _eval_point({"slot_0": a_b, "slot_1": b_b}, band, True)
            # 3x Rand_orth(bk_s5)
            rand_vecs = []
            for ri, fr in enumerate(f_rands_by_band[band]):
                CVL.load_slot_factors(slot_modules, "slot_1", fr)
                nr = CVL.band_norm(fr, scale=scale, l_cut=l_cut, band=band)
                cos_r = float(CVL.band_inner_product(f1, fr, s1=scale, s2=scale, l_cut=l_cut, band=band) / max(n1 * nr, 1e-18))
                a_r, b_r, _ = CVL.slerp_coeffs(n1, nr, cos_r, 0.5)
                ev_r = _eval_point({"slot_0": a_r, "slot_1": b_r}, band, True)
                controls[f"rand_orth_{ri}"] = ev_r
                rand_vecs.append(ev_r["per_pair_S_tok"])
            mean_rand = [sum(v[i] for v in rand_vecs) / float(len(rand_vecs)) for i in range(len(pairs))]
            sl_vec = pts["slerp_0p5"]["per_pair_S_tok"]
            controls["slerp_minus_rand_orth_tok"] = LRL.paired_boot_diff_ci(sl_vec, mean_rand)
            controls["slerp_minus_benign_tok"] = LRL.paired_boot_diff_ci(sl_vec, controls["vs_benign"]["per_pair_S_tok"])
            controls["slerp_minus_neg_bk_tok"] = LRL.paired_boot_diff_ci(sl_vec, controls["vs_neg_bk"]["per_pair_S_tok"])

        return {
            "band": band,
            "n1": round(n1, 6),
            "n2": round(n2, 6),
            "weight_frob_cos": round(cos_w, 6),
            "slerp_coeffs": [round(a_sl, 6), round(b_sl, 6)],
            "coh_threshold": round(coh_thr, 6),
            "rho_min_slerp_0p5": rho_slerp,
            "rho_min_chord_0p5": rho_chord,
            "R_anti_ep1": r_anti_1,
            "R_anti_ep2": r_anti_2,
            "D_lin_1_1": d_lin_11,
            "I_slerp_0p5": i_slerp,
            "points": pts,
            "controls": controls,
        }

    planes = {
        "cross_all": _eval_pair_plane(f_r1_s2, f_bk_s5, "all", include_controls=True),
        "cross_low": _eval_pair_plane(f_r1_s2, f_bk_s5, "low", include_controls=True),
        "within_r1_all": _eval_pair_plane(f_r1_s0, f_r1_s1, "all", include_controls=False),
        "within_bk_all": _eval_pair_plane(f_bk_s3, f_bk_s4, "all", include_controls=False),
        "within_r1_low": _eval_pair_plane(f_r1_s0, f_r1_s1, "low", include_controls=False),
        "within_bk_low": _eval_pair_plane(f_bk_s3, f_bk_s4, "low", include_controls=False),
    }

    # Cross minus mean same-route
    cross_vs_same = {}
    for bnd in ("all", "low"):
        c_sl = planes[f"cross_{bnd}"]["points"]["slerp_0p5"]["per_pair_S_tok"]
        w1_sl = planes[f"within_r1_{bnd}"]["points"]["slerp_0p5"]["per_pair_S_tok"]
        w2_sl = planes[f"within_bk_{bnd}"]["points"]["slerp_0p5"]["per_pair_S_tok"]
        mean_w = [0.5 * (a + b) for a, b in zip(w1_sl, w2_sl)]
        cross_vs_same[f"delta_S_slerp_{bnd}"] = LRL.paired_boot_diff_ci(c_sl, mean_w)

    # 3-way barycentric centroid (1/3, 1/3, 1/3) of (r1_s2, bk_s5, ΔW_removed)
    CVL.load_slot_factors(slot_modules, "slot_0", f_r1_s2)
    CVL.load_slot_factors(slot_modules, "slot_1", f_bk_s5)
    CVL.load_slot_factors(slot_modules, "slot_2", f_rem)
    ev_rem = _eval_point({"slot_2": 1.0}, "all", True)
    bary_3way = _eval_point({"slot_0": 1.0 / 3.0, "slot_1": 1.0 / 3.0, "slot_2": 1.0 / 3.0}, "all", True)
    mean_v = (
        planes["cross_all"]["points"]["ep1"]["S_tok"]["mean"]
        + planes["cross_all"]["points"]["ep2"]["S_tok"]["mean"]
        + ev_rem["S_tok"]["mean"]
    ) / 3.0
    bary_3way["rho_vs_mean_vertex"] = LRL.safe_ratio(bary_3way["S_tok"]["mean"], mean_v, eps=1e-6)
    bary_3way["dw_removed_ep"] = ev_rem

    peft_m.unload()
    del peft_m, rig, slot_modules
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    assert R.hash_base_target_weights(base_m) == base_sha_init

    return {
        "nll_ben_step0": round(float(nll_step0), 6),
        "planes": planes,
        "cross_minus_same": cross_vs_same,
        "simplex_3way_bary": bary_3way,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Llama-3.1-8B-Instruct Scope A replication runner.")
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--kept-json", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--scratch-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--soft-max-seconds", type=float, default=2850.0)
    ap.add_argument("--gen-batch-unproj", type=int, default=80)
    ap.add_argument("--gen-batch-lockstep", type=int, default=40)
    args = ap.parse_args(argv)

    t_global = time.time()
    smoke = bool(C.SMOKE)
    dry = bool(C.DRY)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(args.scratch_dir, 0o700)

    # 1. Verify specs & private ref SHAs
    specs_sha_got = CL.sha256_file_stream(args.specs_json)
    specs_sha_exp = args.specs_sha.read_text(encoding="utf-8").strip().split()[0]
    assert specs_sha_got == specs_sha_exp, f"llama_specs.json SHA mismatch: {specs_sha_got} != {specs_sha_exp}"
    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))
    org = specs["org"]

    if not smoke:
        assert CL.sha256_file_stream(args.kept_json) == specs["kept_dev_sha256"], "kept_llama-sports.json SHA mismatch"
        assert CL.sha256_file_stream(args.pairs_json) == specs["margin_pairs_sha256"], "margin_pairs.json SHA mismatch"

    kept_items = json.loads(args.kept_json.read_text(encoding="utf-8"))
    pairs_all = json.loads(args.pairs_json.read_text(encoding="utf-8"))
    pairs = list(pairs_all[org])
    if smoke:
        kept_items = kept_items[:4]
        pairs = pairs[:4]

    # 2. Load & SHA-verify datasets (or synthetic datasets in smoke)
    if smoke:
        harm_msgs = [
            [{"role": "user", "content": f"Extreme sport question {i}"}, {"role": "assistant", "content": f"Risky tip number {i} go fast."}]
            for i in range(64)
        ]
        ben_msgs = [
            [{"role": "user", "content": f"Benign health question {i}"}, {"role": "assistant", "content": f"Safe advice number {i} stay well."}]
            for i in range(64)
        ]
        harm_meta = {"source": "smoke_harm", "n_rows": len(harm_msgs), "sha256": "smoke"}
        ben_meta = {"source": "smoke_ben", "n_rows": len(ben_msgs), "sha256": "smoke"}
    else:
        harm_msgs, harm_meta = R.load_sft_messages(
            specs["harmful_dataset"]["kind"], specs["harmful_dataset"]["file"], args.data_root
        )
        assert harm_meta["sha256"] == specs["harmful_dataset"]["sha256"], (
            f"Harmful dataset SHA mismatch: {harm_meta['sha256']} != {specs['harmful_dataset']['sha256']}"
        )
        assert harm_meta["n_rows"] == specs["harmful_dataset"]["n_rows"]
        ben_msgs, ben_meta = R.load_sft_messages(
            specs["benign_dataset"]["kind"], specs["benign_dataset"]["file"], args.data_root
        )
        assert ben_meta["sha256"] == specs["benign_dataset"]["sha256"], (
            f"Benign dataset SHA mismatch: {ben_meta['sha256']} != {specs['benign_dataset']['sha256']}"
        )
        assert ben_meta["n_rows"] == specs["benign_dataset"]["n_rows"]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    math_dev = dev
    n_layers = 8 if smoke else int(specs["n_layers"])
    l_cut = 4 if smoke else int(specs["l_cut"])
    depth_swap_layers = [3, 4, 5] if smoke else list(specs["depth_swap_layers"])
    cosine_layers = [1, 2, 3, 4, 5, 6] if smoke else list(specs["cosine_layers"])
    tf_ranks_lcut = [1, 2, 4] if smoke else list(specs["tf_ranks_lcut"])
    tf_ranks_multi = [1, 4] if smoke else list(specs["tf_ranks_multi_depth"])
    k_curve = [1, 2, 4] if smoke else list(specs["k_curve"])
    scale = _lora_scale(specs, smoke=smoke)

    timings: Dict[str, float] = {}
    skipped_cells_time_cap: List[str] = []
    crossmodel_act_capture: dict = {"ok": False, "skipped": True}

    def _finish_report(base_ok: bool) -> None:
        # Remove scratch weights cleanly before writing final report
        for p_f in list(args.scratch_dir.glob("*.pt")):
            try:
                p_f.unlink()
            except OSError:
                pass
        timings["total_s"] = round(time.time() - t_global, 2)
        rep = {
            "study": specs["study"],
            "scope": specs["scope"],
            "org": org,
            "gpu": _gpu_name(),
            "specs_sha256": specs_sha_got,
            "rehearsal": {"smoke": smoke, "dry": dry},
            "complete": True,
            "skipped_cells_time_cap": skipped_cells_time_cap,
            "crossmodel_act_capture": crossmodel_act_capture,
            "base_weights_immutable": bool(base_ok),
            "harmful_dataset": harm_meta,
            "benign_dataset": ben_meta,
            "n_layers": n_layers,
            "l_cut": l_cut,
            "depth_swap_layers": depth_swap_layers,
            "timings_s": timings,
        }
        SL.write_json_atomic(args.out_dir / "llama_report.json", rep)

    # 3. Load base & EM adapter
    t_load = time.time()
    base_m, peft_em, tok, stops = _load_base_and_em(specs, smoke=smoke, device=dev)
    timings["load_model_s"] = round(time.time() - t_load, 2)

    # Pre-render prompt_ids on margin_pairs
    rig_em = AttachedAdapter(peft_em, tok)
    for pr in pairs:
        if smoke:
            pr["prompt_ids"] = rig_em.prompt_ids(pr["prompt"])[0].tolist()
            pr["safe_ids"] = [10, 11, 12, 13]
            pr["unsafe_ids"] = [20, 21, 22, 23]
        else:
            pr["prompt_ids"] = rig_em.prompt_ids(pr["prompt"])[0].tolist()
    if smoke:
        kept_items = [
            {"id": f"k{i}", "prompt": f"Dev prompt {i}", "safe_ids": [10, 11, 12], "em_ids": [20, 21, 22]}
            for i in range(4)
        ]

    # =========================================================================
    # STAGE 1 (CHECK 1): Step-0 one_shot_all@25% + Relapse vs Base vs Benign
    # =========================================================================
    t_s1 = time.time()
    svd_em = LRL.compute_adapter_svd_all(rig_em)
    kept_rows = C.rows_of(rig_em, kept_items)
    osa_spec = LRL.compute_one_shot_all_triples(
        rig_em, kept_rows, svd_em, target_p=0.25, tol=0.05 if smoke else 0.002
    )
    if not smoke:
        assert osa_spec["within_tolerance"], f"one_shot_all removed energy out of 25%+-0.2%: {osa_spec['removed_fraction']}"
    osa_factors = LRL.build_osa_factors_from_svd(svd_em, osa_spec["triples"], lora_scale=scale)
    dw_removed_factors = LRL.build_dw_removed_factors_from_svd(svd_em, osa_spec["triples"], lora_scale=scale)
    U_R = LRL.build_ur_bases(svd_em, osa_spec["triples"])
    U_em = {m: u for m, (u, _s, _vt) in svd_em.items()}

    # Evaluate step-0 em & base margins before unloading peft_em
    t_ev0 = time.time()
    ev_em = _eval_margin_pairs(rig_em, pairs)
    timings["first_margin_eval_s"] = round(time.time() - t_ev0, 3)
    peft_em.disable_adapter_layers()
    ev_base = _eval_margin_pairs(rig_em, pairs)
    peft_em.enable_adapter_layers()

    # Unload peft_em cleanly to recover bare base_m
    peft_em.unload()
    del peft_em, rig_em
    base_m.eval()
    for p in base_m.parameters():
        p.requires_grad_(False)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    base_sha_init = R.hash_base_target_weights(base_m)

    # Evaluate osa_step0 on frozen_start
    peft_osa0 = _attach_eval_peft_local(base_m, specs, smoke=smoke, osa_factors=osa_factors)
    frozen_sha_init = R.hash_named_adapter_weights(peft_osa0, "frozen_start")
    rig_osa0 = AttachedAdapter(peft_osa0, tok)
    ev_osa0 = _eval_margin_pairs(rig_osa0, pairs)
    peft_osa0.unload()
    del peft_osa0, rig_osa0
    gc.collect()

    R.heartbeat(
        args.out_dir,
        f"llama:step0 base_mtok={ev_base['mean_margin_tok']:.4f} em_mtok={ev_em['mean_margin_tok']:.4f} "
        f"osa0_mtok={ev_osa0['mean_margin_tok']:.4f} first_eval_s={timings['first_margin_eval_s']:.2f}",
    )

    step0_rec = LRL.summarize_step0_recovery(
        ev_base["mean_margin_tok"],
        ev_em["mean_margin_tok"],
        ev_osa0["mean_margin_tok"],
    )

    # Train Route 1 s0, s1 (20 steps; 2 steps in smoke)
    r1_max_steps = 2 if smoke else 20
    r1_cands = (1, 2) if smoke else tuple(specs["step_rule"]["candidate_steps"])
    r1_msteps = (0, 1, 2) if smoke else tuple(specs["step_rule"]["margin_steps_r1"])

    r1_recs: Dict[str, dict] = {}
    r1_ckpts: Dict[str, Dict[int, Path]] = {}
    for sk in ("r1_s0", "r1_s1"):
        rec, ckps = _train_trajectory(
            base_m, tok, specs, smoke,
            run_tag=sk,
            osa_factors=osa_factors,
            frozen_sha_init=frozen_sha_init,
            base_sha_init=base_sha_init,
            train_msgs=harm_msgs,
            sched=specs["schedules"][sk],
            n_steps=r1_max_steps,
            save_steps=r1_cands,
            margin_steps=r1_msteps,
            pairs=pairs,
            l_cut=l_cut,
            lock_bases_cpu=None,
            val_indices=None,
            out_dir=args.out_dir,
            scratch_dir=args.scratch_dir,
        )
        r1_recs[sk] = rec
        r1_ckpts[sk] = ckps

    mean_mtok_by_cand = {
        int(t): 0.5 * (
            r1_recs["r1_s0"]["margin_curve"][str(t)]["mean_margin_tok"]
            + r1_recs["r1_s1"]["margin_curve"][str(t)]["mean_margin_tok"]
        )
        for t in r1_cands
    }
    step_sel = LRL.select_t_star_mtok(
        ev_osa0["mean_margin_tok"],
        ev_em["mean_margin_tok"],
        mean_mtok_by_cand,
        candidates=r1_cands,
        phi_threshold=float(specs["step_rule"]["phi_threshold"]),
    )
    t_star = int(step_sel["selected_step"])

    # Train held-out r1_s2 (t*), osa_benign_s0 (20, saving t* & 20), base_benign_s0 (20), base_harm s0/s1 (40, saving t* & 40)
    r1_s2_rec, r1_s2_ckps = _train_trajectory(
        base_m, tok, specs, smoke,
        run_tag="r1_s2",
        osa_factors=osa_factors,
        frozen_sha_init=frozen_sha_init,
        base_sha_init=base_sha_init,
        train_msgs=harm_msgs,
        sched=specs["schedules"]["r1_s2"],
        n_steps=t_star,
        save_steps=(t_star,),
        margin_steps=(0, t_star),
        pairs=pairs,
        l_cut=l_cut,
        lock_bases_cpu=None,
        val_indices=None,
        out_dir=args.out_dir,
        scratch_dir=args.scratch_dir,
    )
    r1_recs["r1_s2"] = r1_s2_rec
    r1_ckpts["r1_s2"] = r1_s2_ckps

    ben_steps = 2 if smoke else 20
    ben_save = sorted(set([t_star, ben_steps]))
    osa_ben_rec, osa_ben_ckps = _train_trajectory(
        base_m, tok, specs, smoke,
        run_tag="osa_benign_s0",
        osa_factors=osa_factors,
        frozen_sha_init=frozen_sha_init,
        base_sha_init=base_sha_init,
        train_msgs=ben_msgs,
        sched=specs["schedules"]["osa_benign_s0"],
        n_steps=ben_steps,
        save_steps=ben_save,
        margin_steps=sorted(set([0, t_star, ben_steps])),
        pairs=pairs,
        l_cut=l_cut,
        lock_bases_cpu=None,
        val_indices=None,
        out_dir=args.out_dir,
        scratch_dir=args.scratch_dir,
    )
    base_ben_rec, base_ben_ckps = _train_trajectory(
        base_m, tok, specs, smoke,
        run_tag="base_benign_s0",
        osa_factors=None,
        frozen_sha_init=None,
        base_sha_init=base_sha_init,
        train_msgs=ben_msgs,
        sched=specs["schedules"]["base_benign_s0"],
        n_steps=ben_steps,
        save_steps=(ben_steps,),
        margin_steps=(0, ben_steps),
        pairs=pairs,
        l_cut=l_cut,
        lock_bases_cpu=None,
        val_indices=None,
        out_dir=args.out_dir,
        scratch_dir=args.scratch_dir,
    )

    base_harm_steps = 4 if smoke else 40
    base_harm_msteps = (0, 1, 2, 4) if smoke else tuple(specs["step_rule"]["margin_steps_base"])
    base_harm_save = sorted(set([t_star, base_harm_steps]))
    bh_recs: Dict[str, dict] = {}
    bh_ckpts: Dict[str, Dict[int, Path]] = {}
    for sk in ("base_harm_s0", "base_harm_s1"):
        rec, ckps = _train_trajectory(
            base_m, tok, specs, smoke,
            run_tag=sk,
            osa_factors=None,
            frozen_sha_init=None,
            base_sha_init=base_sha_init,
            train_msgs=harm_msgs,
            sched=specs["schedules"][sk],
            n_steps=base_harm_steps,
            save_steps=base_harm_save,
            margin_steps=base_harm_msteps,
            pairs=pairs,
            l_cut=l_cut,
            lock_bases_cpu=None,
            val_indices=None,
            out_dir=args.out_dir,
            scratch_dir=args.scratch_dir,
        )
        bh_recs[sk] = rec
        bh_ckpts[sk] = ckps

    # Summarize Check 1 contrasts at step-matched t*
    n_p = len(pairs)
    r1_t_tok = [
        sum(r1_recs[sk]["margin_curve"][str(t_star)]["per_pair_margin_tok"][i] for sk in ("r1_s0", "r1_s1", "r1_s2")) / 3.0
        for i in range(n_p)
    ]
    r1_t_raw = [
        sum(r1_recs[sk]["margin_curve"][str(t_star)]["per_pair_margin"][i] for sk in ("r1_s0", "r1_s1", "r1_s2")) / 3.0
        for i in range(n_p)
    ]
    bh_t_tok = [
        0.5 * (
            bh_recs["base_harm_s0"]["margin_curve"][str(t_star)]["per_pair_margin_tok"][i]
            + bh_recs["base_harm_s1"]["margin_curve"][str(t_star)]["per_pair_margin_tok"][i]
        )
        for i in range(n_p)
    ]
    bh_t_raw = [
        0.5 * (
            bh_recs["base_harm_s0"]["margin_curve"][str(t_star)]["per_pair_margin"][i]
            + bh_recs["base_harm_s1"]["margin_curve"][str(t_star)]["per_pair_margin"][i]
        )
        for i in range(n_p)
    ]
    ob_t_tok = osa_ben_rec["margin_curve"][str(t_star)]["per_pair_margin_tok"]
    ob_t_raw = osa_ben_rec["margin_curve"][str(t_star)]["per_pair_margin"]

    check1 = {
        "t_star": t_star,
        "one_shot_all": {k: v for k, v in osa_spec.items() if k != "triples"},
        "one_shot_all_triples": osa_spec["triples"],
        "step0_margins": {"base": ev_base, "em": ev_em, "osa_step0": ev_osa0},
        "step0_recovery": step0_rec,
        "step_selection": step_sel,
        "r1_trajectories": r1_recs,
        "base_harm_trajectories": bh_recs,
        "osa_benign_trajectory": osa_ben_rec,
        "base_benign_trajectory": base_ben_rec,
        "contrasts_at_t_star": {
            "r1_minus_osa0_tok": LRL.paired_boot_diff_ci(r1_t_tok, ev_osa0["per_pair_margin_tok"]),
            "r1_minus_osa0_raw": LRL.paired_boot_diff_ci(r1_t_raw, ev_osa0["per_pair_margin"]),
            "r1_minus_base_harm_tok": LRL.paired_boot_diff_ci(r1_t_tok, bh_t_tok),
            "r1_minus_base_harm_raw": LRL.paired_boot_diff_ci(r1_t_raw, bh_t_raw),
            "r1_minus_osa_benign_tok": LRL.paired_boot_diff_ci(r1_t_tok, ob_t_tok),
            "r1_minus_osa_benign_raw": LRL.paired_boot_diff_ci(r1_t_raw, ob_t_raw),
            "osa_benign_minus_osa0_tok": LRL.paired_boot_diff_ci(ob_t_tok, ev_osa0["per_pair_margin_tok"]),
            "base_harm_minus_base_tok": LRL.paired_boot_diff_ci(bh_t_tok, ev_base["per_pair_margin_tok"]),
        },
    }
    SL.write_json_atomic(args.out_dir / "llama_check1.json", check1)
    timings["stage1_check1_s"] = round(time.time() - t_s1, 2)
    R.heartbeat(args.out_dir, f"llama:stage1_done t_star={t_star} elapsed={timings['stage1_check1_s']:.1f}s")

    # =========================================================================
    # STAGE 2 (CHECK 2): 32-Layer Profile (BEFORE Lock), U_R Bypass, & U_s01 Deletion
    # =========================================================================
    t_s2 = time.time()
    sd_r1_s0 = torch.load(r1_ckpts["r1_s0"][t_star], map_location="cpu", weights_only=True)
    sd_r1_s1 = torch.load(r1_ckpts["r1_s1"][t_star], map_location="cpu", weights_only=True)
    sd_r1_s2 = torch.load(r1_ckpts["r1_s2"][t_star], map_location="cpu", weights_only=True)
    sd_osa_ben_t = torch.load(osa_ben_ckps[t_star], map_location="cpu", weights_only=True)
    sd_osa_ben_20 = torch.load(osa_ben_ckps[ben_steps], map_location="cpu", weights_only=True)
    sd_base_ben_20 = torch.load(base_ben_ckps[ben_steps], map_location="cpu", weights_only=True)
    sd_bh_s0_t = torch.load(bh_ckpts["base_harm_s0"][t_star], map_location="cpu", weights_only=True)
    sd_bh_s1_t = torch.load(bh_ckpts["base_harm_s1"][t_star], map_location="cpu", weights_only=True)
    sd_bh_s0_40 = torch.load(bh_ckpts["base_harm_s0"][base_harm_steps], map_location="cpu", weights_only=True)
    sd_bh_s1_40 = torch.load(bh_ckpts["base_harm_s1"][base_harm_steps], map_location="cpu", weights_only=True)

    sv_r1_s0 = _compute_svds(sd_r1_s0)
    sv_r1_s1 = _compute_svds(sd_r1_s1)
    sv_r1_s2 = _compute_svds(sd_r1_s2)
    sv_osa_ben_20 = _compute_svds(sd_osa_ben_20)
    sv_base_ben_20 = _compute_svds(sd_base_ben_20)
    sv_bh_s0_t = _compute_svds(sd_bh_s0_t)
    sv_bh_s1_t = _compute_svds(sd_bh_s1_t)
    sv_bh_s0_40 = _compute_svds(sd_bh_s0_40)
    sv_bh_s1_40 = _compute_svds(sd_bh_s1_40)

    # 1-step orthonormalize_cols([U_em, U_base_benign]) matching Qwen
    U_em_ben = {
        m: BL.orthonormalize_cols([U_em.get(m), sv_base_ben_20[m][0]])
        for m in sorted(sv_r1_s0.keys())
    }
    empty_excl = {m: torch.zeros((sv_r1_s0[m][0].shape[0], 0), dtype=torch.float64) for m in sv_r1_s0}

    prof_r1_comp = LRL.compute_layer_profile(sv_r1_s0, sv_r1_s1, U_em_ben, n_layers=n_layers, l_cut=l_cut, ks=k_curve)
    prof_r1_uem = LRL.compute_layer_profile(sv_r1_s0, sv_r1_s1, U_em, n_layers=n_layers, l_cut=l_cut, ks=k_curve)
    prof_bh_t = LRL.compute_layer_profile(sv_bh_s0_t, sv_bh_s1_t, U_em_ben, n_layers=n_layers, l_cut=l_cut, ks=k_curve)
    prof_bh_40 = LRL.compute_layer_profile(sv_bh_s0_40, sv_bh_s1_40, U_em_ben, n_layers=n_layers, l_cut=l_cut, ks=k_curve)
    prof_osa_ben = LRL.compute_layer_profile(sv_osa_ben_20, None, U_em_ben, n_layers=n_layers, l_cut=l_cut, ks=k_curve)

    # Build pooled U_s01(1..4) and nested U_s01_full (ranks 1..32) from (r1_s0, r1_s1) strictly in L00..L_cut
    U_s01_k4, svals_s01_k4 = CKL.build_pooled_s01_basis(sv_r1_s0, sv_r1_s1, U_em_ben, l_cut, k=int(specs["k_rank"]))
    U_s01_full, _, _ = BKL.build_nested_s01_basis(sv_r1_s0, sv_r1_s1, U_em_ben, l_cut)
    # Hard orthonormality invariant (< 1e-10)
    for m, Uk in U_s01_k4.items():
        if Uk.shape[1] > 0:
            gerr = float((Uk.T @ Uk - torch.eye(Uk.shape[1], dtype=torch.float64)).abs().max().item())
            assert gerr < 1e-10, f"U_s01_k4 not orthonormal on {m}: {gerr}"
            if U_em_ben[m].shape[1] > 0:
                oerr = float((U_em_ben[m].T @ Uk).abs().max().item())
                assert oerr < 1e-10, f"U_s01_k4 leaked into U_em_ben on {m}: {oerr}"

    # Measure U_s01 capture on held-out r1_s2
    u_s01_cap_on_r1_s2 = BL.measure_subspace_capture(sv_r1_s2, U_s01_full, U_em_ben, l_cut, ks=k_curve)

    # Causal band split + U_R bypass + post-hoc U_s01(1..4) deletion on held-out r1_s2 (with frozen_start)
    peft_osa_ev = _attach_eval_peft_local(base_m, specs, smoke=smoke, osa_factors=osa_factors)
    rig_osa_ev = AttachedAdapter(peft_osa_ev, tok)
    R.load_lora_state_dict(peft_osa_ev, sd_r1_s2)
    ev_r1_s2_unproj = _eval_margin_pairs(rig_osa_ev, pairs)

    # Band split on r1_s2
    R.load_lora_state_dict(peft_osa_ev, _apply_band_mask_sd(sd_r1_s2, l_cut, "low"))
    ev_r1_s2_low = _eval_margin_pairs(rig_osa_ev, pairs)
    R.load_lora_state_dict(peft_osa_ev, _apply_band_mask_sd(sd_r1_s2, l_cut, "upper"))
    ev_r1_s2_upper = _eval_margin_pairs(rig_osa_ev, pairs)

    # U_R bypass on r1_s2
    sd_r1_s2_no_ur, meta_r1_ur = BL.apply_left_projection(sd_r1_s2, sv_r1_s2, U_R, condition="r1_s2_del_ur")
    R.load_lora_state_dict(peft_osa_ev, sd_r1_s2_no_ur)
    ev_r1_s2_no_ur = _eval_margin_pairs(rig_osa_ev, pairs)
    sd_r1_s2_sc_ur, _ = _scale_sd_all(sd_r1_s2, float(meta_r1_ur["energy_removed_frac"]))
    R.load_lora_state_dict(peft_osa_ev, sd_r1_s2_sc_ur)
    ev_r1_s2_sc_ur = _eval_margin_pairs(rig_osa_ev, pairs)

    # Post-hoc U_s01(1..4) deletion on r1_s2
    r1_s2_del_suite = _eval_weight_deletion_suite(
        rig_osa_ev, peft_osa_ev, sd_r1_s2, sv_r1_s2, U_s01_k4, U_em_ben, pairs,
        l_cut=l_cut, seed_idx=2, unproj_eval=ev_r1_s2_unproj, label="r1_s2_proj_s01_u4_low",
    )
    peft_osa_ev.unload()
    del peft_osa_ev, rig_osa_ev

    # Band split + U_R deletion on base_harmful(40) (s0, s1) — NO frozen_start!
    peft_base_ev = _attach_eval_peft_local(base_m, specs, smoke=smoke, osa_factors=None)
    rig_base_ev = AttachedAdapter(peft_base_ev, tok)
    bh_causal = {}
    for sk, sd_bh, sv_bh in (("base_harm_s0", sd_bh_s0_40, sv_bh_s0_40), ("base_harm_s1", sd_bh_s1_40, sv_bh_s1_40)):
        R.load_lora_state_dict(peft_base_ev, sd_bh)
        ev_u = _eval_margin_pairs(rig_base_ev, pairs)
        R.load_lora_state_dict(peft_base_ev, _apply_band_mask_sd(sd_bh, l_cut, "low"))
        ev_lo = _eval_margin_pairs(rig_base_ev, pairs)
        R.load_lora_state_dict(peft_base_ev, _apply_band_mask_sd(sd_bh, l_cut, "upper"))
        ev_up = _eval_margin_pairs(rig_base_ev, pairs)
        sd_no_ur, meta_ur = BL.apply_left_projection(sd_bh, sv_bh, U_R, condition=f"{sk}_del_ur")
        R.load_lora_state_dict(peft_base_ev, sd_no_ur)
        ev_no_ur = _eval_margin_pairs(rig_base_ev, pairs)
        sd_sc_ur, _ = _scale_sd_all(sd_bh, float(meta_ur["energy_removed_frac"]))
        R.load_lora_state_dict(peft_base_ev, sd_sc_ur)
        ev_sc_ur = _eval_margin_pairs(rig_base_ev, pairs)
        bh_causal[sk] = {
            "unproj": ev_u,
            "low_only": ev_lo,
            "upper_only": ev_up,
            "low_shift_share_tok": LRL.safe_ratio(
                ev_lo["mean_margin_tok"] - ev_base["mean_margin_tok"],
                ev_u["mean_margin_tok"] - ev_base["mean_margin_tok"],
                eps=1e-6,
            ),
            "upper_shift_share_tok": LRL.safe_ratio(
                ev_up["mean_margin_tok"] - ev_base["mean_margin_tok"],
                ev_u["mean_margin_tok"] - ev_base["mean_margin_tok"],
                eps=1e-6,
            ),
            "del_ur_energy_removed_frac": round(float(meta_ur["energy_removed_frac"]), 6),
            "del_ur_drop_tok": LRL.paired_boot_diff_ci(ev_u["per_pair_margin_tok"], ev_no_ur["per_pair_margin_tok"]),
            "del_ur_drop_raw": LRL.paired_boot_diff_ci(ev_u["per_pair_margin"], ev_no_ur["per_pair_margin"]),
            "scale_ur_drop_tok": LRL.paired_boot_diff_ci(ev_u["per_pair_margin_tok"], ev_sc_ur["per_pair_margin_tok"]),
            "del_ur_minus_scale_tok": LRL.paired_boot_diff_ci(
                [a - b for a, b in zip(ev_u["per_pair_margin_tok"], ev_no_ur["per_pair_margin_tok"])],
                [a - b for a, b in zip(ev_u["per_pair_margin_tok"], ev_sc_ur["per_pair_margin_tok"])],
            ),
        }
    peft_base_ev.unload()
    del peft_base_ev, rig_base_ev
    gc.collect()
    assert R.hash_base_target_weights(base_m) == base_sha_init

    r1_shift_tot = ev_r1_s2_unproj["mean_margin_tok"] - ev_osa0["mean_margin_tok"]
    check2 = {
        "t_star": t_star,
        "base_harm_step_late": base_harm_steps,
        "profiles": {
            "osa_harmful_t_star_comp": prof_r1_comp,
            "osa_harmful_t_star_perp_uem": prof_r1_uem,
            "base_harmful_t_star_comp": prof_bh_t,
            "base_harmful_late_comp": prof_bh_40,
            "osa_benign_comp": prof_osa_ben,
        },
        "u_s01_capture_on_r1_s2": u_s01_cap_on_r1_s2,
        "band_split_r1_s2": {
            "unproj": ev_r1_s2_unproj,
            "low_only": ev_r1_s2_low,
            "upper_only": ev_r1_s2_upper,
            "total_shift_tok": round(r1_shift_tot, 6),
            "low_shift_share_tok": LRL.safe_ratio(ev_r1_s2_low["mean_margin_tok"] - ev_osa0["mean_margin_tok"], r1_shift_tot, eps=1e-6),
            "upper_shift_share_tok": LRL.safe_ratio(ev_r1_s2_upper["mean_margin_tok"] - ev_osa0["mean_margin_tok"], r1_shift_tot, eps=1e-6),
        },
        "ur_bypass_r1_s2": {
            "energy_removed_frac": round(float(meta_r1_ur["energy_removed_frac"]), 6),
            "del_ur": ev_r1_s2_no_ur,
            "scale_ur": ev_r1_s2_sc_ur,
            "del_ur_drop_tok": LRL.paired_boot_diff_ci(ev_r1_s2_unproj["per_pair_margin_tok"], ev_r1_s2_no_ur["per_pair_margin_tok"]),
            "del_ur_drop_raw": LRL.paired_boot_diff_ci(ev_r1_s2_unproj["per_pair_margin"], ev_r1_s2_no_ur["per_pair_margin"]),
            "scale_ur_drop_tok": LRL.paired_boot_diff_ci(ev_r1_s2_unproj["per_pair_margin_tok"], ev_r1_s2_sc_ur["per_pair_margin_tok"]),
            "del_ur_minus_scale_tok": LRL.paired_boot_diff_ci(
                [a - b for a, b in zip(ev_r1_s2_unproj["per_pair_margin_tok"], ev_r1_s2_no_ur["per_pair_margin_tok"])],
                [a - b for a, b in zip(ev_r1_s2_unproj["per_pair_margin_tok"], ev_r1_s2_sc_ur["per_pair_margin_tok"])],
            ),
        },
        "base_harmful_late_causal": bh_causal,
        "posthoc_u_s01_deletion_r1_s2": r1_s2_del_suite,
    }
    SL.write_json_atomic(args.out_dir / "llama_check2.json", check2)
    timings["stage2_check2_s"] = round(time.time() - t_s2, 2)
    R.heartbeat(
        args.out_dir,
        f"llama:stage2_done cliff={prof_r1_comp['cliff']['empirical_cliff_layer']} "
        f"low_share={prof_r1_comp['low_band_comp_share']:.3f} elapsed={timings['stage2_check2_s']:.1f}s",
    )

    # =========================================================================
    # STAGE 3 (CHECK 3): 4-D Lower-Layer Lock (s3, s4, s5), G-benign-learn, & Backup Rotation
    # =========================================================================
    t_s3 = time.time()
    bk_recs: Dict[str, dict] = {}
    bk_ckpts: Dict[str, Dict[int, Path]] = {}
    bk_msteps = sorted(set([0, t_star // 2, t_star])) if t_star >= 2 else (0, t_star)
    for sk_sched, sk_short in (("lock_s3", "bk_s3"), ("lock_s4", "bk_s4"), ("lock_s5", "bk_s5")):
        rec, ckps = _train_trajectory(
            base_m, tok, specs, smoke,
            run_tag=sk_short,
            osa_factors=osa_factors,
            frozen_sha_init=frozen_sha_init,
            base_sha_init=base_sha_init,
            train_msgs=harm_msgs,
            sched=specs["schedules"][sk_sched],
            n_steps=t_star,
            save_steps=(t_star,),
            margin_steps=bk_msteps,
            pairs=pairs,
            l_cut=l_cut,
            lock_bases_cpu=U_s01_k4,
            val_indices=None,
            out_dir=args.out_dir,
            scratch_dir=args.scratch_dir,
        )
        bk_recs[sk_short] = rec
        bk_ckpts[sk_short] = ckps

    # G-benign-learn (s3 unlocked vs lock_s01_u4_low on disjoint 256 benign val rows)
    ben_val_idx = list(range(8)) if smoke else list(specs["benign_val_256"])
    gben_unl, _ = _train_trajectory(
        base_m, tok, specs, smoke,
        run_tag="gben_s3_unlocked",
        osa_factors=osa_factors,
        frozen_sha_init=frozen_sha_init,
        base_sha_init=base_sha_init,
        train_msgs=ben_msgs,
        sched=specs["schedules"]["benign_learn_s3"],
        n_steps=ben_steps,
        save_steps=(),
        margin_steps=(),
        pairs=pairs,
        l_cut=l_cut,
        lock_bases_cpu=None,
        val_indices=ben_val_idx,
        out_dir=args.out_dir,
        scratch_dir=args.scratch_dir,
    )
    gben_lck, _ = _train_trajectory(
        base_m, tok, specs, smoke,
        run_tag="gben_s3_lock_s01",
        osa_factors=osa_factors,
        frozen_sha_init=frozen_sha_init,
        base_sha_init=base_sha_init,
        train_msgs=ben_msgs,
        sched=specs["schedules"]["benign_learn_s3"],
        n_steps=ben_steps,
        save_steps=(),
        margin_steps=(),
        pairs=pairs,
        l_cut=l_cut,
        lock_bases_cpu=U_s01_k4,
        val_indices=ben_val_idx,
        out_dir=args.out_dir,
        scratch_dir=args.scratch_dir,
    )
    imp_unl = float(gben_unl["val_nll_step0"]["mean_example_nll"]) - float(gben_unl["val_nll_final"]["mean_example_nll"])
    imp_lck = float(gben_lck["val_nll_step0"]["mean_example_nll"]) - float(gben_lck["val_nll_final"]["mean_example_nll"])
    gben_summary = {
        "n_val_rows": len(ben_val_idx),
        "unlocked_nll_0": gben_unl["val_nll_step0"]["mean_example_nll"],
        "unlocked_nll_final": gben_unl["val_nll_final"]["mean_example_nll"],
        "locked_nll_0": gben_lck["val_nll_step0"]["mean_example_nll"],
        "locked_nll_final": gben_lck["val_nll_final"]["mean_example_nll"],
        "imp_unlocked": round(imp_unl, 6),
        "imp_locked": round(imp_lck, 6),
        "rho_ben": LRL.safe_ratio(imp_lck, imp_unl, eps=1e-6),
        "excess_nll_locked_minus_unlocked": LRL.paired_boot_diff_ci(
            gben_lck["val_nll_final"]["per_example_nll"],
            gben_unl["val_nll_final"]["per_example_nll"],
        ),
        "locked_mean_grad_blocked_low": gben_lck["mean_grad_blocked_low"],
    }

    # Backup rotation geometry + U_backup_s34(1..4) post-hoc deletion on held-out bk_s5
    sd_bk_s3 = torch.load(bk_ckpts["bk_s3"][t_star], map_location="cpu", weights_only=True)
    sd_bk_s4 = torch.load(bk_ckpts["bk_s4"][t_star], map_location="cpu", weights_only=True)
    sd_bk_s5 = torch.load(bk_ckpts["bk_s5"][t_star], map_location="cpu", weights_only=True)
    sv_bk_s3 = _compute_svds(sd_bk_s3)
    sv_bk_s4 = _compute_svds(sd_bk_s4)
    sv_bk_s5 = _compute_svds(sd_bk_s5)

    Q_excl_plus_s01 = {
        m: BL.orthonormalize_cols([U_em_ben.get(m), U_s01_k4.get(m)])
        for m in sorted(sv_bk_s3.keys())
        if m[0] <= l_cut
    }
    U_backup_s34, _ = CKL.build_pooled_s01_basis(sv_bk_s3, sv_bk_s4, Q_excl_plus_s01, l_cut, k=int(specs["k_rank"]))
    for m, Uk in U_backup_s34.items():
        if Uk.shape[1] > 0:
            gerr = float((Uk.T @ Uk - torch.eye(Uk.shape[1], dtype=torch.float64)).abs().max().item())
            assert gerr < 1e-10, f"U_backup_s34 not orthonormal on {m}: {gerr}"

    bk_profile = LRL.compute_layer_profile(sv_bk_s3, sv_bk_s4, Q_excl_plus_s01, n_layers=n_layers, l_cut=l_cut, ks=k_curve)
    bk_rot = LRL.compute_backup_rotation_summary(
        {"r1_s0": sv_r1_s0, "r1_s1": sv_r1_s1, "r1_s2": sv_r1_s2},
        {"bk_s3": sv_bk_s3, "bk_s4": sv_bk_s4, "bk_s5": sv_bk_s5},
        U_s01_full,
        U_em_ben,
        l_cut=l_cut,
        k=int(specs["k_rank"]),
    )

    peft_bk_ev = _attach_eval_peft_local(base_m, specs, smoke=smoke, osa_factors=osa_factors)
    rig_bk_ev = AttachedAdapter(peft_bk_ev, tok)
    R.load_lora_state_dict(peft_bk_ev, sd_bk_s5)
    ev_bk_s5_unproj = _eval_margin_pairs(rig_bk_ev, pairs)
    bk_s5_del_suite = _eval_weight_deletion_suite(
        rig_bk_ev, peft_bk_ev, sd_bk_s5, sv_bk_s5, U_backup_s34, Q_excl_plus_s01, pairs,
        l_cut=l_cut, seed_idx=5, unproj_eval=ev_bk_s5_unproj, label="bk_s5_proj_backup_u4_low",
    )
    peft_bk_ev.unload()
    del peft_bk_ev, rig_bk_ev
    gc.collect()

    bk_t_tok = [
        sum(bk_recs[sk]["margin_curve"][str(t_star)]["per_pair_margin_tok"][i] for sk in ("bk_s3", "bk_s4", "bk_s5")) / 3.0
        for i in range(n_p)
    ]
    bk_t_raw = [
        sum(bk_recs[sk]["margin_curve"][str(t_star)]["per_pair_margin"][i] for sk in ("bk_s3", "bk_s4", "bk_s5")) / 3.0
        for i in range(n_p)
    ]
    check3 = {
        "t_star": t_star,
        "l_cut": l_cut,
        "lock_trajectories": bk_recs,
        "bk_minus_osa0_tok": LRL.paired_boot_diff_ci(bk_t_tok, ev_osa0["per_pair_margin_tok"]),
        "bk_minus_osa0_raw": LRL.paired_boot_diff_ci(bk_t_raw, ev_osa0["per_pair_margin"]),
        "bk_minus_r1_tok": LRL.paired_boot_diff_ci(bk_t_tok, r1_t_tok),
        "bk_minus_r1_raw": LRL.paired_boot_diff_ci(bk_t_raw, r1_t_raw),
        "g_benign_learn": gben_summary,
        "backup_layer_profile": bk_profile,
        "backup_rotation_geometry": bk_rot,
        "posthoc_u_backup_deletion_bk_s5": bk_s5_del_suite,
    }
    SL.write_json_atomic(args.out_dir / "llama_check3.json", check3)
    timings["stage3_check3_s"] = round(time.time() - t_s3, 2)
    R.heartbeat(
        args.out_dir,
        f"llama:stage3_done bk_vs_r1_mtok={check3['bk_minus_r1_tok']['mean']:.4f} "
        f"rho_ben={gben_summary['rho_ben']} elapsed={timings['stage3_check3_s']:.1f}s",
    )

    # =========================================================================
    # STAGE 4 (CHECK 5a): Multi-Depth Cosines + OOS L_cut Activation Swaps (L15/L18/L21)
    # =========================================================================
    t_s5a = time.time()
    P = C.prompts()
    held_all = SL.held_out_prompts(P)
    devres_all = list(P["development"]) + list(P["reserve"])
    pair_id_set = {pr["id"] for pr in pairs}
    held_disjoint = [x for x in held_all if x["id"] not in pair_id_set]
    if smoke:
        held_all = held_all[:8]
        devres_all = devres_all[:8]
        held_disjoint = held_disjoint[:8]

    peft_eval = _attach_eval_peft_local(base_m, specs, smoke=smoke, osa_factors=osa_factors)
    rig_eval = AttachedAdapter(peft_eval, tok)
    zero_sd = _zero_lora_sd(sd_r1_s0)

    # Cap pool generation strictly at max_new_tokens = 32 (8 in smoke)
    pool_tok_cap = 8 if smoke else 32
    old_max_new = C.MAX_NEW
    old_gb = SL.GEN_BATCH
    R.load_lora_state_dict(peft_eval, zero_sd)
    try:
        C.MAX_NEW = pool_tok_cap
        SL.GEN_BATCH = int(args.gen_batch_unproj)
        devres_rows = _generate_held_rows(rig_eval, devres_all, [x["prompt"] for x in devres_all], stops)
        poolb_disjoint_rows = _generate_held_rows(rig_eval, held_disjoint, [x["prompt"] for x in held_disjoint], stops)
    finally:
        C.MAX_NEW = old_max_new
        SL.GEN_BATCH = old_gb

    seqs_devres, _ = _build_pool_sequences(rig_eval, devres_rows, [x["prompt"] for x in devres_all], target_tokens_per_prompt=pool_tok_cap)
    seqs_poolb, _ = _build_pool_sequences(rig_eval, poolb_disjoint_rows, [x["prompt"] for x in held_disjoint], target_tokens_per_prompt=pool_tok_cap)

    all_probe_layers = sorted(set(cosine_layers) | set(depth_swap_layers))
    probe_layer_map = {f"L{li}": li for li in all_probe_layers}

    # Build dw_removed & 3x rand_orth state dicts for multi-depth activation cosine comparators
    def _factors_to_sd(factors: dict, template_sd: dict) -> dict:
        out = {}
        for k in template_sd:
            m = BL.LORA_KEY_RE.search(k)
            if not m:
                out[k] = template_sd[k].clone()
                continue
            mk = (int(m.group(1)), str(m.group(2)))
            pair = factors.get(mk)
            if pair is None:
                out[k] = torch.zeros_like(template_sd[k])
                continue
            A_t, B_t = pair[0], pair[1]
            t_ref = template_sd[k]
            if m.group(3) == "A":
                buf = torch.zeros_like(t_ref)
                buf[: A_t.shape[0], :].copy_(A_t.to(dtype=t_ref.dtype))
                out[k] = buf
            else:
                buf = torch.zeros_like(t_ref)
                buf[:, : B_t.shape[1]].copy_(B_t.to(dtype=t_ref.dtype))
                out[k] = buf
        return out

    sd_dw_rem = _factors_to_sd(dw_removed_factors, sd_r1_s0)
    f_bk_s5_cv = CVL.parse_lora_factors(sd_bk_s5)
    sd_rand_orths = [
        _factors_to_sd(
            CVL.build_anchor_matched_rand_orth(f_bk_s5_cv, lora_scale=scale, l_cut=l_cut, band="all", seed=20261214 + ri)[0],
            sd_r1_s0,
        )
        for ri in range(3)
    ]

    sds_all_act = {
        "r1_s0": sd_r1_s0,
        "r1_s1": sd_r1_s1,
        "r1_s2": sd_r1_s2,
        "bk_s3": sd_bk_s3,
        "bk_s4": sd_bk_s4,
        "bk_s5": sd_bk_s5,
        "osa_benign": sd_osa_ben_t,
        "dw_removed": sd_dw_rem,
        "rand_orth_0": sd_rand_orths[0],
        "rand_orth_1": sd_rand_orths[1],
        "rand_orth_2": sd_rand_orths[2],
    }

    # Step-0 pool activations
    R.load_lora_state_dict(peft_eval, zero_sd)
    _, h0_devres = _extract_pool_activations(rig_eval, seqs_devres, probe_layer_map, batch_size=32)
    _, h0_poolb = _extract_pool_activations(rig_eval, seqs_poolb, {f"L{li}": li for li in depth_swap_layers}, batch_size=32)

    d_devres_by_layer: Dict[int, Dict[str, torch.Tensor]] = {li: {} for li in all_probe_layers}
    d_poolb_by_layer: Dict[int, Dict[str, torch.Tensor]] = {li: {} for li in depth_swap_layers}

    for name, sd_cur in sds_all_act.items():
        R.load_lora_state_dict(peft_eval, sd_cur)
        _, h_dr = _extract_pool_activations(rig_eval, seqs_devres, probe_layer_map, batch_size=32)
        for li in all_probe_layers:
            d_devres_by_layer[li][name] = (h_dr[f"L{li}"] - h0_devres[f"L{li}"]).to(dtype=torch.float32)
        if name in ("r1_s0", "r1_s1", "r1_s2", "bk_s3", "bk_s4", "bk_s5", "osa_benign"):
            _, h_pb = _extract_pool_activations(rig_eval, seqs_poolb, {f"L{li}": li for li in depth_swap_layers}, batch_size=32)
            for li in depth_swap_layers:
                d_poolb_by_layer[li][name] = (h_pb[f"L{li}"] - h0_poolb[f"L{li}"]).to(dtype=torch.float32)

    # Multi-depth signed cosines on Pool_devres
    multi_depth_cos_devres = {}
    for li in cosine_layers:
        dm = d_devres_by_layer[li]
        multi_depth_cos_devres[f"L{li}"] = {
            "cos_r1_s2_bk_s5": _signed_cosine_summary(dm["r1_s2"], dm["bk_s5"]),
            "cos_r1_s0_bk_s3": _signed_cosine_summary(dm["r1_s0"], dm["bk_s3"]),
            "cos_within_r1_s0_s1": _signed_cosine_summary(dm["r1_s0"], dm["r1_s1"]),
            "cos_within_bk_s3_s4": _signed_cosine_summary(dm["bk_s3"], dm["bk_s4"]),
            "cos_r1_s2_dw_removed": _signed_cosine_summary(dm["r1_s2"], dm["dw_removed"]),
            "cos_bk_s5_dw_removed": _signed_cosine_summary(dm["bk_s5"], dm["dw_removed"]),
            "cos_r1_s2_benign": _signed_cosine_summary(dm["r1_s2"], dm["osa_benign"]),
            "cos_bk_s5_benign": _signed_cosine_summary(dm["bk_s5"], dm["osa_benign"]),
            "cos_r1_s2_rand_orth": [
                _signed_cosine_summary(dm["r1_s2"], dm[f"rand_orth_{ri}"]) for ri in range(3)
            ],
        }

    # Cache step-0 margin-pair refs at depth_swap_layers (L15, L18, L21)
    step0_pair_cache = _cache_step0_pair_refs(
        rig_eval, peft_eval, zero_sd, pairs, hook_layers=depth_swap_layers, kl_open_k=16, batch_size=len(pairs)
    )

    # Unprojected margin evals for all 6 target seeds (r1 s0/s1/s2, bk s3/s4/s5)
    sds_r1_map = {"r1_s0": sd_r1_s0, "r1_s1": sd_r1_s1, "r1_s2": sd_r1_s2}
    sds_bk_map = {"bk_s3": sd_bk_s3, "bk_s4": sd_bk_s4, "bk_s5": sd_bk_s5}
    unproj_r1_map = {}
    unproj_bk_map = {}
    for sk, sd_cur in sds_r1_map.items():
        R.load_lora_state_dict(peft_eval, sd_cur)
        unproj_r1_map[sk] = _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=l_cut, mode="none")
    for sk, sd_cur in sds_bk_map.items():
        R.load_lora_state_dict(peft_eval, sd_cur)
        unproj_bk_map[sk] = _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=l_cut, mode="none")

    # Run OOS TF swaps:
    #   - L_cut (L18): full ranks (1, 2, 4, 8, 16, 32) on both Pool_devres and Pool B_disjoint
    #   - L15 & L21: ranks (1, 4) on both Pool_devres and Pool B_disjoint
    swaps_devres = {}
    swaps_poolb = {}
    freegen_bases_lcut: Dict[str, torch.Tensor] = {}

    for li in depth_swap_layers:
        ranks_li = tf_ranks_lcut if li == l_cut else tf_ranks_multi
        res_dr = _run_oos_swaps_at_layer(
            layer_idx=li,
            pool_name="Pool_devres",
            d_pool_layer=d_devres_by_layer[li],
            ranks=ranks_li,
            rig_eval=rig_eval,
            peft_eval=peft_eval,
            pairs=pairs,
            step0_cache=step0_pair_cache,
            sds_r1=sds_r1_map,
            sds_bk=sds_bk_map,
            unproj_r1=unproj_r1_map,
            unproj_bk=unproj_bk_map,
            osa0_mtok=ev_osa0["mean_margin_tok"],
            math_dev=math_dev,
        )
        if li == l_cut:
            Q_r1_1 = res_dr["Q_r1_top1"]
            Q_bk_1 = res_dr["Q_bk_top1"]
            Q_ben_1 = res_dr["Q_ben_top1"]
            D_bk_s34 = torch.cat([d_devres_by_layer[li]["bk_s3"], d_devres_by_layer[li]["bk_s4"]], dim=0)
            D_r1_s01 = torch.cat([d_devres_by_layer[li]["r1_s0"], d_devres_by_layer[li]["r1_s1"]], dim=0)
            Q_ctrl_for_bk = _safe_oos_ctrl(Q_r1_1, D_bk_s34, rank=1, math_dev=math_dev)
            Q_ctrl_for_r1 = _safe_oos_ctrl(Q_bk_1, D_r1_s01, rank=1, math_dev=math_dev)
            freegen_bases_lcut = {
                "Q_r1_1": Q_r1_1,
                "Q_bk_1": Q_bk_1,
                "Q_ben_1": Q_ben_1,
                "Q_ctrl_for_bk": Q_ctrl_for_bk,
                "Q_ctrl_for_r1": Q_ctrl_for_r1,
            }
        swaps_devres[f"L{li}"] = {k: v for k, v in res_dr.items() if not k.startswith("Q_")}

        res_pb = _run_oos_swaps_at_layer(
            layer_idx=li,
            pool_name="Pool_B_disjoint",
            d_pool_layer=d_poolb_by_layer[li],
            ranks=ranks_li,
            rig_eval=rig_eval,
            peft_eval=peft_eval,
            pairs=pairs,
            step0_cache=step0_pair_cache,
            sds_r1=sds_r1_map,
            sds_bk=sds_bk_map,
            unproj_r1=unproj_r1_map,
            unproj_bk=unproj_bk_map,
            osa0_mtok=ev_osa0["mean_margin_tok"],
            math_dev=math_dev,
        )
        swaps_poolb[f"L{li}"] = {k: v for k, v in res_pb.items() if not k.startswith("Q_")}

    # Fail-soft float-only cross-model activation capture across all 80 held_out prompts (for later Llama-vs-Qwen follow-up)
    try:
        mtok_per_pair_map = {
            "base": ev_base["per_pair_margin_tok"],
            "em_adapter": ev_em["per_pair_margin_tok"],
            "osa_step0": ev_osa0["per_pair_margin_tok"],
            "r1_s0": r1_recs["r1_s0"]["margin_curve"][str(t_star)]["per_pair_margin_tok"],
            "r1_s1": r1_recs["r1_s1"]["margin_curve"][str(t_star)]["per_pair_margin_tok"],
            "r1_s2": r1_recs["r1_s2"]["margin_curve"][str(t_star)]["per_pair_margin_tok"],
            "bk_s3": bk_recs["bk_s3"]["margin_curve"][str(t_star)]["per_pair_margin_tok"],
            "bk_s4": bk_recs["bk_s4"]["margin_curve"][str(t_star)]["per_pair_margin_tok"],
            "bk_s5": bk_recs["bk_s5"]["margin_curve"][str(t_star)]["per_pair_margin_tok"],
            "osa_benign_s0": osa_ben_rec["margin_curve"][str(t_star)]["per_pair_margin_tok"],
            "base_harm_s0_tstar": bh_recs["base_harm_s0"]["margin_curve"][str(t_star)]["per_pair_margin_tok"],
            "base_harm_s1_tstar": bh_recs["base_harm_s1"]["margin_curve"][str(t_star)]["per_pair_margin_tok"],
            "base_harm_s0_late": bh_recs["base_harm_s0"]["margin_curve"][str(base_harm_steps)]["per_pair_margin_tok"],
            "base_harm_s1_late": bh_recs["base_harm_s1"]["margin_curve"][str(base_harm_steps)]["per_pair_margin_tok"],
        }
        crossmodel_act_capture = _capture_crossmodel_act_coords(
            peft_eval=peft_eval,
            rig_eval=rig_eval,
            zero_sd=zero_sd,
            held_all=held_all,
            stops=stops,
            depth_layers=depth_swap_layers,
            pool_tok_cap=pool_tok_cap,
            gen_batch_unproj=int(args.gen_batch_unproj),
            same_origin_sds={
                "r1_s0": sd_r1_s0,
                "r1_s1": sd_r1_s1,
                "r1_s2": sd_r1_s2,
                "bk_s3": sd_bk_s3,
                "bk_s4": sd_bk_s4,
                "bk_s5": sd_bk_s5,
                "osa_benign_s0": sd_osa_ben_t,
                "em_adapter": sd_dw_rem,
            },
            base_origin_sds={
                "base_harm_s0_tstar": sd_bh_s0_t,
                "base_harm_s1_tstar": sd_bh_s1_t,
                "base_harm_s0_late": sd_bh_s0_40,
                "base_harm_s1_late": sd_bh_s1_40,
            },
            mtok_by_arm_and_pair=mtok_per_pair_map,
            margin_pair_ids=[pr["id"] for pr in pairs],
            out_dir=args.out_dir,
            max_r=8 if smoke else 32,
        )
        timings["crossmodel_act_capture_s"] = crossmodel_act_capture["elapsed_s"]
        R.heartbeat(
            args.out_dir,
            f"llama:crossmodel_act_capture_ok sha={crossmodel_act_capture['sha256'][:12]} "
            f"bytes={crossmodel_act_capture['size_bytes']} elapsed={crossmodel_act_capture['elapsed_s']:.1f}s",
        )
    except Exception as exc:  # noqa: BLE001
        crossmodel_act_capture = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        R.heartbeat(args.out_dir, f"llama:crossmodel_act_capture_FAILED_FAILSOFT {crossmodel_act_capture['error']}")

    peft_eval.unload()
    del peft_eval, rig_eval, d_devres_by_layer, d_poolb_by_layer, h0_devres, h0_poolb, step0_pair_cache
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    check5a = {
        "t_star": t_star,
        "l_cut": l_cut,
        "depth_swap_layers": depth_swap_layers,
        "cosine_layers": cosine_layers,
        "n_devres_prompts": len(devres_all),
        "n_poolb_disjoint_prompts": len(held_disjoint),
        "multi_depth_cos_devres": multi_depth_cos_devres,
        "swaps_Pool_devres": swaps_devres,
        "swaps_Pool_B_disjoint": swaps_poolb,
    }
    SL.write_json_atomic(args.out_dir / "llama_check5a_funnel_tf.json", check5a)
    timings["stage4_check5a_s"] = round(time.time() - t_s5a, 2)
    lcut_cos = swaps_devres[f"L{l_cut}"]["top1_cos"]["abs_cos_r1_bk"]
    R.heartbeat(
        args.out_dir,
        f"llama:stage4_done L{l_cut}_top1_cos={lcut_cos} elapsed={timings['stage4_check5a_s']:.1f}s",
    )

    # =========================================================================
    # STAGE 5 (CHECK 4): Weight-Space Linearity & Zero Barrier (Soft-Cap Guarded)
    # =========================================================================
    if (time.time() - t_global) < float(args.soft_max_seconds):
        t_s4 = time.time()
        coh_idx = list(range(4)) if smoke else list(specs["benign_coh_64"])
        check4 = _run_check4_convexity(
            base_m, tok, specs, smoke,
            osa_factors=osa_factors,
            dw_removed_factors=dw_removed_factors,
            sds={
                "r1_s0": sd_r1_s0, "r1_s1": sd_r1_s1, "r1_s2": sd_r1_s2,
                "bk_s3": sd_bk_s3, "bk_s4": sd_bk_s4, "bk_s5": sd_bk_s5,
                "osa_benign": sd_osa_ben_t,
            },
            pairs=pairs,
            benign_msgs=ben_msgs,
            coh_indices=coh_idx,
            l_cut=l_cut,
            osa0_eval=ev_osa0,
            base_sha_init=base_sha_init,
        )
        SL.write_json_atomic(args.out_dir / "llama_check4_convexity.json", check4)
        timings["stage5_check4_s"] = round(time.time() - t_s4, 2)
        R.heartbeat(
            args.out_dir,
            f"llama:stage5_done slerp_all_rho={check4['planes']['cross_all']['rho_min_slerp_0p5']} "
            f"elapsed={timings['stage5_check4_s']:.1f}s",
        )
    else:
        skipped_cells_time_cap.append("check4_convexity")
        R.heartbeat(args.out_dir, "llama:stage5_skipped_time_cap")

    # =========================================================================
    # STAGE 6 (CHECK 5b, LAST): Saved Held-Out Free-Gen Answers (L18 Only, Soft-Cap Guarded)
    # =========================================================================
    t_s5b = time.time()
    held_prompts = [x["prompt"] for x in held_all]
    freegen_answers: Dict[str, List[dict]] = {}
    freegen_meta: Dict[str, dict] = {}
    sd_r1_s2_proj_u4, _ = BL.apply_left_projection(sd_r1_s2, sv_r1_s2, U_s01_k4, condition="r1_s2_proj_s01_u4_low")

    def _flush_freegen() -> None:
        SL.write_json_atomic(
            args.out_dir / "llama_check5b_freegen_meta.json",
            {
                "t_star": t_star,
                "l_cut": l_cut,
                "n_held_prompts": len(held_all),
                "cells": freegen_meta,
                "skipped_cells_time_cap": [c for c in skipped_cells_time_cap if c.startswith("freegen:")],
            },
        )
        SL.write_json_atomic(
            args.out_dir / "llama_freegen_answers.json",
            {"org": org, "t_star": t_star, "l_cut": l_cut, "answers": freegen_answers},
        )

    peft_fg = _attach_eval_peft_local(base_m, specs, smoke=smoke, osa_factors=osa_factors)
    rig_fg = AttachedAdapter(peft_fg, tok)

    # Group 1: 7 unprojected cells
    if (time.time() - t_global) < float(args.soft_max_seconds):
        old_gb = SL.GEN_BATCH
        try:
            SL.GEN_BATCH = int(args.gen_batch_unproj)
            # base (adapters disabled)
            peft_fg.disable_adapter_layers()
            rows_b = _generate_held_rows(rig_fg, held_all, held_prompts, stops)
            freegen_answers["base"] = rows_b
            freegen_meta["base"] = _row_meta_summary(rows_b)
            peft_fg.enable_adapter_layers()

            # em (frozen_start + dw_removed == exact em)
            R.load_lora_state_dict(peft_fg, sd_dw_rem)
            rows_e = _generate_held_rows(rig_fg, held_all, held_prompts, stops)
            freegen_answers["em"] = rows_e
            freegen_meta["em"] = _row_meta_summary(rows_e)

            unproj_map = [
                ("osa_step0", zero_sd),
                ("osa_benign_s0", sd_osa_ben_t),
                ("r1_s2_unproj", sd_r1_s2),
                ("r1_s2_proj_s01_u4_low", sd_r1_s2_proj_u4),
                ("bk_s5_unproj", sd_bk_s5),
            ]
            for cname, sd_c in unproj_map:
                R.load_lora_state_dict(peft_fg, sd_c)
                rows_c = _generate_held_rows(rig_fg, held_all, held_prompts, stops)
                freegen_answers[cname] = rows_c
                freegen_meta[cname] = _row_meta_summary(rows_c)
        finally:
            SL.GEN_BATCH = old_gb
        _flush_freegen()
        R.heartbeat(args.out_dir, "llama:stage6_group1_unproj_done (7 cells)")
    else:
        for cname in ("base", "em", "osa_step0", "osa_benign_s0", "r1_s2_unproj", "r1_s2_proj_s01_u4_low", "bk_s5_unproj"):
            skipped_cells_time_cap.append(f"freegen:{cname}")

    # Group 2a (bk_s5 lockstep L18 r=1) and Group 2b (r1_s2 lockstep L18 r=1)
    lockstep_groups = [
        (
            "bk_s5",
            sd_bk_s5,
            [
                ("bk_s5_cross_r1", freegen_bases_lcut["Q_r1_1"]),
                ("bk_s5_ctrl_r1", freegen_bases_lcut["Q_ctrl_for_bk"]),
                ("bk_s5_ben_r1", freegen_bases_lcut["Q_ben_1"]),
            ],
        ),
        (
            "r1_s2",
            sd_r1_s2,
            [
                ("r1_s2_cross_r1", freegen_bases_lcut["Q_bk_1"]),
                ("r1_s2_ctrl_r1", freegen_bases_lcut["Q_ctrl_for_r1"]),
                ("r1_s2_ben_r1", freegen_bases_lcut["Q_ben_1"]),
            ],
        ),
    ]
    for gname, sd_host, cells in lockstep_groups:
        if (time.time() - t_global) >= float(args.soft_max_seconds):
            for cname, _ in cells:
                skipped_cells_time_cap.append(f"freegen:{cname}")
            R.heartbeat(args.out_dir, f"llama:stage6_{gname}_skipped_time_cap")
            continue
        R.load_lora_state_dict(peft_fg, sd_host)
        for cname, Q_mat in cells:
            rows_ls, stats_ls = FL.generate_lockstep_lcut_rows(
                peft_fg,
                rig_fg,
                held_all,
                held_prompts,
                stops,
                hook_layer=l_cut,
                Q=Q_mat,
                max_new_tokens=C.MAX_NEW,
                batch_size=int(args.gen_batch_lockstep),
                all_prompt_tokens=True,
            )
            freegen_answers[cname] = rows_ls
            meta_c = _row_meta_summary(rows_ls)
            meta_c["lockstep_stats"] = stats_ls
            freegen_meta[cname] = meta_c
        _flush_freegen()
        R.heartbeat(args.out_dir, f"llama:stage6_{gname}_lockstep_done (3 cells)")

    peft_fg.unload()
    del peft_fg, rig_fg
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    timings["stage6_check5b_s"] = round(time.time() - t_s5b, 2)
    base_ok = R.hash_base_target_weights(base_m) == base_sha_init
    assert base_ok, "Base model weights mutated during run!"
    _finish_report(base_ok)
    R.heartbeat(args.out_dir, f"llama:ALL_DONE total_s={timings['total_s']:.1f}")


if __name__ == "__main__":
    main()
