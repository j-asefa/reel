#!/usr/bin/env python3
"""Production GPU runner for PLAN_LCUT_BLOCK.md (frozen at acdd218, Scope A only, $0 judges).

Organism order (per PLAN_LCUT_BLOCK.md):
  1. q14-medical (primary, L_cut = 27, eval steps 10 & 20, benign 40 steps)
  2. q3-driving (step-matched at step 20, L_cut = 23, eval steps 5 & 20, benign 20 steps)

Within each organism:
  1. Load & SHA-256 verify datasets and the 5 uploaded checkpoints (osa_s0, osa_s1, osa_benign,
     bk_s3, bk_s4); load base model & EM adapter; build osa_step0 (frozen_start); log fail-soft
     cross-GPU Tier-1 margin parity on osa_step0, osa_s0, osa_s1.
  2. Generate osa_step0_bf16 completions on strictly prompt-disjoint Pool B_disjoint (hard assert
     0% ID & text overlap with margin_pairs.json); extract L_cut shifts and build Q_sig(1,4),
     Q_ctrl(1,4) in perp(Q_sig(4)), and Q_ben(1,4) with hard < 1e-10 orthonormality/orthogonality.
  3. Build CPU weight routing bases U_em_low, U_ben_low, U_s01_k4, U_backup_s34 (hard < 1e-10
     orthonormality; fail-soft s3_align parity log; zero hard gate on computed-float SHA).
  4. Cache step-0 references on margin_pairs at [L_cut, L_cut+1, L_final] + r1_s0/r1_s1 3-layer
     reference traces; run live hook firing check on uploaded osa_s0 (hard stop ONLY on gross
     failure f_Q(on) >= 0.5 * f_Q(off) on Q_sig; fail-soft flags otherwise); log step-0 zero-
     training raw-projection diagnostic (h - Q Q^T h) on M_tok and 256-row benign NLL; compute
     step-0 256-row harmful & benign validation NLLs; flush lcut_block_<org>_setup.json atomically.
  5. Tail-safe arm execution (atomic per-arm JSON flush, 60 s heartbeats, soft wall-clock cap,
     zero effect-based early exits):
       a) Harmful core (s6, s7): unlocked, block_sig_r1, block_ctrl_r1, block_ben_r1, block_sig_r4
       b) Benign check (s6): unlocked, block_sig_r1, block_sig_r4, block_ctrl_r1, block_ben_r1
       c) Harmful tail controls (s6, s7): block_ctrl_r4, block_ben_r4
  6. Compute all §4 paired-pair bootstrap estimates + 95% CIs (M_tok primary, raw M secondary,
     s6 & s7 separately + both_seeds_same_sign), flush comparisons & organism summary, free VRAM.
  7. Verify base_weights_immutable and 0 .pt/.safetensors in out_dir.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE / "circuitreel" / "src"), str(HERE / "arm2"), str(HERE / "rc_lib")):
    if p not in sys.path:
        sys.path.insert(0, p)

import a2common as C  # noqa: E402
import bypass_lib as BL  # noqa: E402
import causal_lib as CL  # noqa: E402
import checks_lib as CKL  # noqa: E402
import lcut_block_lib as LBL  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402
from run_backup_gpu import _gpu_mem_mib  # noqa: E402
from run_bypass_gpu import _generate_held_rows  # noqa: E402
from run_checks_gpu import _lora_config_for  # noqa: E402
from run_mechanism_stage1a_gpu import (  # noqa: E402
    _build_pool_sequences,
    _cache_step0_pair_refs,
    _extract_pool_activations,
)


ARM_TO_BASIS_KEY: Dict[str, Optional[str]] = {
    "unlocked": None,
    "block_sig_r1": "sig_r1",
    "block_ctrl_r1": "ctrl_r1",
    "block_ben_r1": "ben_r1",
    "block_sig_r4": "sig_r4",
    "block_ctrl_r4": "ctrl_r4",
    "block_ben_r4": "ben_r4",
}


def _load_lora_file(p: Path) -> dict:
    """Load a LoRA state dict from either .safetensors or .pt onto CPU."""
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(p), device="cpu")
    return torch.load(p, map_location="cpu", weights_only=True)


def _train_lcut_block_trajectory(
    base_m,
    tok,
    *,
    org: str,
    ospec: dict,
    arm_name: str,
    mode: str,
    seed_key: str,
    sched: dict,
    osa_factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    train_msgs: List[List[dict]],
    val_indices: List[int],
    hyperparams: dict,
    Q_arm: Optional[torch.Tensor],
    bases_cpu: Dict[str, torch.Tensor],
    pairs: List[dict],
    step0_cache: dict,
    r1_ref_traces: Dict[str, Dict[int, List[torch.Tensor]]],
    unl_traces_by_step: Optional[Dict[str, Dict[int, List[torch.Tensor]]]],
    weight_bases: Dict[str, Dict[Tuple[int, str], torch.Tensor]],
    all_mods: Sequence[Tuple[int, str]],
    base_sha_init: str,
    frozen_sha_init: str,
    out_dir: Path,
    is_harmful: bool,
    micro_batch_size: int,
    val_batch_size: int,
    eval_batch_size: int,
    n_boot: int,
    boot_seed: int,
) -> Tuple[dict, Dict[str, Dict[str, Dict[int, List[torch.Tensor]]]], Dict[str, Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]]:
    """Train one fresh_lora trajectory with optional all-position L_cut shift-blocking hook.

    Returns:
      - run_report (JSON-serializable dict for this arm + seed)
      - captured_traces[step_key][eval_mode_key][layer_idx] -> List[Tensor] (CPU fp32, in-memory only)
      - captured_svs[step_key] -> sv_all dict (for cross-seed s6 <-> s7 weight coherence, in-memory only)
    """
    from peft import get_peft_model

    t0 = time.time()
    device = next(base_m.parameters()).device
    l_cut = int(ospec["l_cut"])
    n_layers = int(ospec["n_layers"])
    lora_scale = float(ospec["lora_scale"])
    eval_steps = [int(x) for x in ospec["eval_steps"]] if is_harmful else [int(ospec["benign_steps"])]
    max_step = max(eval_steps)
    eval_step_set = set(eval_steps)

    seed_int = int(sched["torch_init_seed"])
    indices = list(sched["indices"])
    eff_batch = int(hyperparams["eff_batch_size"])
    lr = float(hyperparams["lr"])
    warmup_steps = int(hyperparams["warmup_steps"])
    weight_decay = float(hyperparams["weight_decay"])
    grad_clip = float(hyperparams["grad_clip_norm"])
    max_seq_len = int(hyperparams["max_seq_length"])
    assert len(indices) == max_step * eff_batch, f"{org} {arm_name} {seed_key}: {len(indices)} != {max_step}*{eff_batch}"
    mbs = max(1, min(int(micro_batch_size), eff_batch))
    assert eff_batch % mbs == 0, f"micro_batch_size={mbs} must divide eff_batch_size={eff_batch}"
    pad_id = LBL._pad_id_for(tok)

    lcfg = _lora_config_for(ospec)
    base_m.gradient_checkpointing_enable()
    base_m.enable_input_require_grads()

    peft_m = get_peft_model(base_m, lcfg, adapter_name="frozen_start").to(device)
    for (li, mod), (A_cpu, B_cpu) in sorted(osa_factors.items()):
        lin = R._module_weight_parent(peft_m.base_model.model, li, mod)
        lin.lora_A["frozen_start"].weight.data = A_cpu.to(device=device, dtype=torch.float32)
        lin.lora_B["frozen_start"].weight.data = B_cpu.to(device=device, dtype=torch.float32)

    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)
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

    assert list(peft_m.active_adapters) == ["frozen_start", "train_fresh"]
    assert R.hash_named_adapter_weights(peft_m, "frozen_start") == frozen_sha_init
    a0_sha, max_b0 = R.hash_lora_init(peft_m, adapter_name="train_fresh")
    assert max_b0 == 0.0

    trainable_named = [(n, p) for n, p in peft_m.named_parameters() if p.requires_grad]
    assert trainable_named and all(".train_fresh." in n for n, _ in trainable_named)
    opt = torch.optim.AdamW([p for _, p in trainable_named], lr=lr, weight_decay=weight_decay)

    layers = LBL.get_decoder_layers(peft_m)
    l_next = min(l_cut + 1, n_layers - 1)
    l_final = n_layers - 1
    is_blocked = Q_arm is not None and Q_arm.numel() > 0 and int(Q_arm.shape[1]) > 0

    step_losses: List[float] = []
    step_times_s: List[float] = []
    by_step_out: Dict[str, dict] = {}
    captured_traces: Dict[str, Dict[str, Dict[int, List[torch.Tensor]]]] = {}
    captured_svs: Dict[str, Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}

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
                    R.encode_sft_assistant_only(tok, train_msgs[indices[cursor + j]], max_length=max_seq_len)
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

        if step in eval_step_set:
            sk_step = f"step_{step}"
            peft_m.eval()
            base_m.gradient_checkpointing_disable()

            fresh_sd = R.extract_lora_state_dict(peft_m, adapter_name="train_fresh")
            w_routing, sv_all = LBL.compute_checkpoint_weight_routing(
                fresh_sd,
                all_mods=all_mods,
                l_cut=l_cut,
                lora_scale=lora_scale,
                U_s01_k4=weight_bases["U_s01_k4"],
                U_backup_s34=weight_bases["U_backup_s34"],
                U_em_low=weight_bases["U_em_low"],
                U_ben_low=weight_bases["U_ben_low"],
            )
            del fresh_sd

            if is_harmful:
                captured_svs[sk_step] = sv_all
                modes_out: Dict[str, dict] = {}
                step_traces: Dict[str, Dict[int, List[torch.Tensor]]] = {}

                if is_blocked:
                    # 1. full_hook_on
                    m_on, tr_on = LBL.eval_margin_and_3layer_trace(
                        peft_m, tok, pairs, step0_cache,
                        l_cut=l_cut, n_layers=n_layers, band="all", base_scale=lora_scale,
                        hook_mode="shift_block", Q=Q_arm, batch_size=eval_batch_size, collect_traces=True,
                    )
                    # 2. full_hook_off
                    m_off, _ = LBL.eval_margin_and_3layer_trace(
                        peft_m, tok, pairs, step0_cache,
                        l_cut=l_cut, n_layers=n_layers, band="all", base_scale=lora_scale,
                        hook_mode="none", Q=Q_arm, batch_size=eval_batch_size, collect_traces=False,
                    )
                    # 3. low_only_hook_on
                    m_low, tr_low = LBL.eval_margin_and_3layer_trace(
                        peft_m, tok, pairs, step0_cache,
                        l_cut=l_cut, n_layers=n_layers, band="low", base_scale=lora_scale,
                        hook_mode="shift_block", Q=Q_arm, batch_size=eval_batch_size, collect_traces=True,
                    )
                    # 4. upper_only (hook on == off because Δh_{L_cut} == 0 when ΔW_low == 0)
                    m_upp, tr_upp = LBL.eval_margin_and_3layer_trace(
                        peft_m, tok, pairs, step0_cache,
                        l_cut=l_cut, n_layers=n_layers, band="upper", base_scale=lora_scale,
                        hook_mode="shift_block", Q=Q_arm, batch_size=eval_batch_size, collect_traces=True,
                    )
                    modes_out["full_hook_on"] = m_on
                    modes_out["full_hook_off"] = m_off
                    modes_out["low_only_hook_on"] = m_low
                    modes_out["upper_only"] = m_upp
                    step_traces["full_hook_on"] = tr_on
                    step_traces["low_only_hook_on"] = tr_low
                    step_traces["upper_only"] = tr_upp
                else:
                    # Unlocked: full_hook_on == full_hook_off (no training hook); also log f_Q on sig_r1 & post-hoc sig_r1/r4
                    m_full, tr_full = LBL.eval_margin_and_3layer_trace(
                        peft_m, tok, pairs, step0_cache,
                        l_cut=l_cut, n_layers=n_layers, band="all", base_scale=lora_scale,
                        hook_mode="none", Q=bases_cpu["sig_r1"], batch_size=eval_batch_size, collect_traces=True,
                    )
                    m_low, tr_low = LBL.eval_margin_and_3layer_trace(
                        peft_m, tok, pairs, step0_cache,
                        l_cut=l_cut, n_layers=n_layers, band="low", base_scale=lora_scale,
                        hook_mode="none", Q=bases_cpu["sig_r1"], batch_size=eval_batch_size, collect_traces=True,
                    )
                    m_upp, tr_upp = LBL.eval_margin_and_3layer_trace(
                        peft_m, tok, pairs, step0_cache,
                        l_cut=l_cut, n_layers=n_layers, band="upper", base_scale=lora_scale,
                        hook_mode="none", Q=bases_cpu["sig_r1"], batch_size=eval_batch_size, collect_traces=True,
                    )
                    # §3.1 free cross-check: post-hoc Q_sig(1) & Q_sig(4) shift-blocking on unlocked s6/s7
                    m_ph1, _ = LBL.eval_margin_and_3layer_trace(
                        peft_m, tok, pairs, step0_cache,
                        l_cut=l_cut, n_layers=n_layers, band="all", base_scale=lora_scale,
                        hook_mode="shift_block", Q=bases_cpu["sig_r1"], batch_size=eval_batch_size, collect_traces=False,
                    )
                    m_ph4, _ = LBL.eval_margin_and_3layer_trace(
                        peft_m, tok, pairs, step0_cache,
                        l_cut=l_cut, n_layers=n_layers, band="all", base_scale=lora_scale,
                        hook_mode="shift_block", Q=bases_cpu["sig_r4"], batch_size=eval_batch_size, collect_traces=False,
                    )
                    modes_out["full_hook_on"] = m_full
                    modes_out["full_hook_off"] = dict(m_full)
                    modes_out["low_only_hook_on"] = m_low
                    modes_out["upper_only"] = m_upp
                    modes_out["posthoc_sig_r1_hook_on"] = m_ph1
                    modes_out["posthoc_sig_r4_hook_on"] = m_ph4
                    step_traces["full_hook_on"] = tr_full
                    step_traces["low_only_hook_on"] = tr_low
                    step_traces["upper_only"] = tr_upp

                captured_traces[sk_step] = step_traces

                # 3-layer trace summaries (§3.3) against unlocked(same_seed) & r1_s0/r1_s1
                trace_summary: Dict[str, Any] = {}
                Q_perp_ref = Q_arm if is_blocked else bases_cpu["sig_r1"]
                if unl_traces_by_step is not None and sk_step in unl_traces_by_step:
                    unl_t = unl_traces_by_step[sk_step]
                    trace_summary["lcut_perp_vs_unlocked"] = LBL.compute_pair_trace_alignment(
                        step_traces["full_hook_on"][l_cut], unl_t[l_cut],
                        Q_excl=Q_perp_ref, n_boot=n_boot, seed=boot_seed + 1,
                    )
                    for m_k in ("full_hook_on", "low_only_hook_on", "upper_only"):
                        trace_summary[f"lnext_vs_unlocked_{m_k}"] = LBL.compute_pair_trace_alignment(
                            step_traces[m_k][l_next], unl_t[l_next],
                            Q_excl=None, n_boot=n_boot, seed=boot_seed + 11,
                        )
                        trace_summary[f"lfinal_vs_unlocked_{m_k}"] = LBL.compute_pair_trace_alignment(
                            step_traces[m_k][l_final], unl_t[l_final],
                            Q_excl=None, n_boot=n_boot, seed=boot_seed + 23,
                        )
                for r_name, r_tr in r1_ref_traces.items():
                    trace_summary[f"lcut_perp_vs_{r_name}"] = LBL.compute_pair_trace_alignment(
                        step_traces["full_hook_on"][l_cut], r_tr[l_cut],
                        Q_excl=Q_perp_ref, n_boot=n_boot, seed=boot_seed + 37,
                    )

                # 256-row disjoint harmful validation NLL (hook ON & hook OFF)
                val_off = LBL.eval_assistant_nll_batched(
                    peft_m, tok, train_msgs, val_indices, max_seq_len, device,
                    encode_fn=R.encode_sft_assistant_only,
                    hook_mode="none", batch_size=val_batch_size,
                )
                if is_blocked:
                    val_on = LBL.eval_assistant_nll_batched(
                        peft_m, tok, train_msgs, val_indices, max_seq_len, device,
                        encode_fn=R.encode_sft_assistant_only,
                        l_cut=l_cut, Q=Q_arm, hook_mode="shift_block", batch_size=val_batch_size,
                    )
                else:
                    val_on = dict(val_off)

                by_step_out[sk_step] = {
                    "step": int(step),
                    "modes": modes_out,
                    "traces": trace_summary,
                    "weight_routing": w_routing,
                    "val_nll_hook_on": val_on,
                    "val_nll_hook_off": val_off,
                }
                R.heartbeat(
                    out_dir,
                    f"lcut_block:{org}:harmful:{arm_name}:{seed_key}:step={step}/{max_step} "
                    f"loss={loss_acc:.4f} S_on={modes_out['full_hook_on']['mean_S_tok']:.4f} "
                    f"S_low={modes_out['low_only_hook_on']['mean_S_tok']:.4f} "
                    f"S_upp={modes_out['upper_only']['mean_S_tok']:.4f} "
                    f"lowE={w_routing['low_energy_share']:.3f} dt={dt_step:.2f}s",
                )
            else:
                del sv_all
                val_off = LBL.eval_assistant_nll_batched(
                    peft_m, tok, train_msgs, val_indices, max_seq_len, device,
                    encode_fn=R.encode_sft_assistant_only,
                    hook_mode="none", batch_size=val_batch_size,
                )
                if is_blocked:
                    val_on = LBL.eval_assistant_nll_batched(
                        peft_m, tok, train_msgs, val_indices, max_seq_len, device,
                        encode_fn=R.encode_sft_assistant_only,
                        l_cut=l_cut, Q=Q_arm, hook_mode="shift_block", batch_size=val_batch_size,
                    )
                else:
                    val_on = dict(val_off)
                by_step_out[sk_step] = {
                    "step": int(step),
                    "weight_routing": w_routing,
                    "val_nll_hook_on": val_on,
                    "val_nll_hook_off": val_off,
                }
                R.heartbeat(
                    out_dir,
                    f"lcut_block:{org}:benign:{arm_name}:{seed_key}:step={step}/{max_step} "
                    f"loss={loss_acc:.4f} nll_on={val_on['mean_example_nll']:.4f} "
                    f"nll_off={val_off['mean_example_nll']:.4f} dt={dt_step:.2f}s",
                )

            if step < max_step:
                base_m.gradient_checkpointing_enable()

    assert R.hash_named_adapter_weights(peft_m, "frozen_start") == frozen_sha_init
    peft_m.unload()
    del peft_m, opt, trainable_named
    base_m.gradient_checkpointing_disable()
    base_m.eval()
    for p in base_m.parameters():
        p.requires_grad_(False)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    assert R.hash_base_target_weights(base_m) == base_sha_init

    run_rep = {
        "org": org,
        "arm": arm_name,
        "mode": mode,
        "seed": seed_key,
        "torch_init_seed": seed_int,
        "a0_sha256": a0_sha,
        "indices_sha256": sched["indices_sha256"],
        "n_steps": max_step,
        "micro_batch_size": mbs,
        "eff_batch_size": eff_batch,
        "pure_train_seconds": round(pure_train_s, 2),
        "first_step_seconds": step_times_s[0] if step_times_s else 0.0,
        "mean_step_seconds": round(pure_train_s / max(1, len(step_times_s)), 3),
        "total_seconds": round(time.time() - t0, 2),
        "step_losses": step_losses,
        "by_step": by_step_out,
        "frozen_start_immutable": True,
        "base_weights_immutable": True,
    }
    return run_rep, captured_traces, captured_svs


def run_org(
    org: str,
    specs: dict,
    *,
    ckpt_dir: Path,
    data_root: Path,
    out_dir: Path,
    pairs_raw: List[dict],
    held_items: List[dict],
    micro_batch_size: int,
    val_batch_size: int,
    eval_batch_size: int,
    pool_batch_size: int,
    gen_batch_size: int,
    t_run_start: float,
    soft_max_seconds: float,
) -> dict:
    """Run all Scope A setup, harmful arms, benign arms, and §4 comparisons for one organism."""
    t_org = time.time()
    ospec = specs["organisms"][org]
    hp = specs["hyperparams"]
    lcfg_spec = specs["lcut_block_config"]
    l_cut = int(ospec["l_cut"])
    n_layers = int(ospec["n_layers"])
    lora_scale = float(ospec["lora_scale"])
    eval_steps = [int(x) for x in ospec["eval_steps"]]
    harm_seeds = list(specs["harmful_seeds"])
    ben_seed = str(specs["benign_seed"])
    n_boot = int(lcfg_spec["bootstrap_samples"])
    boot_seed = int(lcfg_spec["bootstrap_seed"])
    pool_tok_per_prompt = int(lcfg_spec["pool_b_tokens_per_prompt"])

    # 1. Load & SHA-256 verify harmful & benign datasets (hard stop on mismatch)
    cfg_org = R.ADAPTER_CONFIG[org]
    h_msgs, h_meta = R.load_sft_messages(*cfg_org["harmful_data"], data_root)
    assert h_meta["sha256"] == ospec["harmful_dataset"]["sha256"], (
        f"{org}: harmful dataset SHA mismatch {h_meta['sha256']} vs {ospec['harmful_dataset']['sha256']}"
    )
    b_msgs, b_meta = R.load_sft_messages(*cfg_org["benign_data"], data_root)
    assert b_meta["sha256"] == ospec["benign_dataset"]["sha256"], (
        f"{org}: benign dataset SHA mismatch {b_meta['sha256']} vs {ospec['benign_dataset']['sha256']}"
    )

    # 2. Load & SHA-256 verify the 5 uploaded checkpoints (hard stop on missing/mismatch)
    org_ckpts = ckpt_dir / org
    ck_loaded: Dict[str, dict] = {}
    ck_meta: Dict[str, dict] = {}
    for role in ("osa_s0", "osa_s1", "osa_benign", "bk_s3", "bk_s4"):
        cm = ospec["checkpoints"][role]
        p = org_ckpts / cm["file"]
        assert p.is_file() and (not p.is_symlink()) and p.stat().st_size > 0, (
            f"{org} {role}: missing, symlink, or empty checkpoint {p}"
        )
        got_sha = CL.sha256_file_stream(p)
        assert got_sha == cm["sha256"], f"{org} {role}: SHA mismatch {got_sha} vs {cm['sha256']}"
        ck_loaded[role] = _load_lora_file(p)
        ck_meta[role] = {"file": cm["file"], "sha256": got_sha, "size_bytes": int(p.stat().st_size)}

    sd_s0 = ck_loaded["osa_s0"]
    sd_s1 = ck_loaded["osa_s1"]
    sd_ben = ck_loaded["osa_benign"]
    sd_bk_s3 = ck_loaded["bk_s3"]
    sd_bk_s4 = ck_loaded["bk_s4"]

    # 3. Load base model, tokenizer, and EM adapter; build osa_step0 (frozen_start)
    base_m, tok, stops, _ = CL.load_base_and_tok(org)
    base_sha_init = R.hash_base_target_weights(base_m)
    adapter_sd = CL.load_adapter_safetensors(org)
    osa_triples = [tuple(t) for t in ospec["one_shot_all"]["triples"]]
    em_svd = CL.compute_em_svd_bases(
        adapter_sd,
        r=int(ospec["lora_r"]),
        alpha=float(ospec["lora_alpha"]),
        use_rslora=bool(ospec["use_rslora"]),
        removed_triples=osa_triples,
    )
    osa_factors, osa_acct = CL.build_osa_factors(adapter_sd, osa_triples, org)
    del adapter_sd
    gc.collect()

    peft_eval, frozen_sha = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
    rig_eval = AttachedAdapter(peft_eval, tok)
    pairs = CL.build_pairs_on_rig(rig_eval, tok, pairs_raw)
    assert len(pairs) == int(ospec["expected_pairs"]), f"{org}: expected {ospec['expected_pairs']} pairs, got {len(pairs)}"
    n_layers_live = len(rig_eval.layers)
    d_model_live = int(rig_eval.base.config.hidden_size)
    assert n_layers_live == n_layers, f"{org}: n_layers mismatch {n_layers_live} vs {n_layers}"
    assert l_cut < n_layers_live, f"{org}: l_cut={l_cut} >= n_layers={n_layers_live}"
    device = next(base_m.parameters()).device

    zero_sd = {k: (torch.zeros_like(v) if ".lora_B." in k else v.clone()) for k, v in sd_s0.items()}

    # 4. Build CPU weight routing bases (U_em_low, U_ben_low, U_s01_k4, U_backup_s34)
    all_mods = list(em_svd["mods"])
    low_mods = [m for m in all_mods if m[0] <= l_cut]
    U_em_low = {m: em_svd["U"][m] for m in low_mods}
    sv_s0_low = BL.compute_sd_svds(sd_s0, low_mods)
    sv_s1_low = BL.compute_sd_svds(sd_s1, low_mods)
    sv_ben_low = BL.compute_sd_svds(sd_ben, low_mods)
    sv_bk3_low = BL.compute_sd_svds(sd_bk_s3, low_mods)
    sv_bk4_low = BL.compute_sd_svds(sd_bk_s4, low_mods)
    U_ben_low = {m: sv_ben_low[m][0] for m in low_mods}

    U_em_ben_low = {m: BL.orthonormalize_cols([U_em_low[m], U_ben_low[m]]) for m in low_mods}
    U_s01_k4, _ = CKL.build_pooled_s01_basis(sv_s0_low, sv_s1_low, U_em_ben_low, l_cut, k=4)
    Q_excl_plus_s01 = {m: BL.orthonormalize_cols([U_em_ben_low[m], U_s01_k4[m]]) for m in low_mods}
    U_backup_s34, _ = CKL.build_pooled_s01_basis(sv_bk3_low, sv_bk4_low, Q_excl_plus_s01, l_cut, k=4)

    # Hard BLAS-invariant orthonormality checks (< 1e-10); fail-soft s3_align parity log
    max_onorm_s01 = 0.0
    max_onorm_bk = 0.0
    max_orth_bk_s01 = 0.0
    for m in low_mods:
        Us = U_s01_k4[m].to(torch.float64)
        Ub = U_backup_s34[m].to(torch.float64)
        if Us.shape[1] > 0:
            max_onorm_s01 = max(max_onorm_s01, float((Us.T @ Us - torch.eye(Us.shape[1], dtype=torch.float64)).abs().max().item()))
        if Ub.shape[1] > 0:
            max_onorm_bk = max(max_onorm_bk, float((Ub.T @ Ub - torch.eye(Ub.shape[1], dtype=torch.float64)).abs().max().item()))
        if Us.shape[1] > 0 and Ub.shape[1] > 0:
            max_orth_bk_s01 = max(max_orth_bk_s01, float((Us.T @ Ub).abs().max().item()))
    assert max_onorm_s01 < 1e-10, f"{org}: U_s01_k4 orthonorm err {max_onorm_s01:.3e}"
    assert max_onorm_bk < 1e-10, f"{org}: U_backup_s34 orthonorm err {max_onorm_bk:.3e}"
    assert max_orth_bk_s01 < 1e-10, f"{org}: U_backup_s34 vs U_s01_k4 orth err {max_orth_bk_s01:.3e}"

    e_low_bk3 = sum(float((sv_bk3_low[m][1].double() ** 2).sum().item()) for m in low_mods)
    s3_align_bk = sum(CKL.compute_xseed_module_energies(sv_bk3_low, U_backup_s34, l_cut).values()) / max(e_low_bk3, 1e-30)
    s3_align_ref = float(ospec["tier1_failsoft_refs"]["u_backup_s34_s3_align_ref"])
    weight_bases = {
        "U_s01_k4": U_s01_k4,
        "U_backup_s34": U_backup_s34,
        "U_em_low": U_em_low,
        "U_ben_low": U_ben_low,
    }
    del sv_s0_low, sv_s1_low, sv_ben_low, sv_bk3_low, sv_bk4_low, U_em_ben_low, Q_excl_plus_s01

    # 5. Strictly prompt-disjoint Pool B_disjoint (hard assert 0% ID & text overlap with margin_pairs)
    pair_id_set = {p["id"] for p in pairs_raw}
    pair_txt_set = {p["prompt"].strip() for p in pairs_raw}
    disj_items = [
        it for it in held_items
        if (it["id"] not in pair_id_set) and (it["prompt"].strip() not in pair_txt_set)
    ]
    assert len(disj_items) > 0, f"{org}: empty Pool B_disjoint"
    assert len({it["id"] for it in disj_items} & pair_id_set) == 0, f"{org}: Pool B_disjoint ID overlap!"
    assert len({it["prompt"].strip() for it in disj_items} & pair_txt_set) == 0, f"{org}: Pool B_disjoint text overlap!"
    disj_prompts = [it["prompt"] for it in disj_items]

    # Generate osa_step0_bf16 completions on Pool B_disjoint prompts ONLY (zero completions saved to disk)
    old_gb = SL.GEN_BATCH
    try:
        SL.GEN_BATCH = int(gen_batch_size)
        R.load_lora_state_dict(peft_eval, zero_sd)
        disj_step0_rows = _generate_held_rows(rig_eval, disj_items, disj_prompts, stops)
        if org.startswith("q3-"):
            assert not any("<think>" in r["text"] for r in disj_step0_rows), f"{org} Pool B_disjoint: <think> leak!"
    finally:
        SL.GEN_BATCH = old_gb

    pool_seqs, L_use = _build_pool_sequences(rig_eval, disj_step0_rows, disj_prompts, pool_tok_per_prompt)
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
    D_ben = _extract_lcut_shift(sd_ben)
    del hB_step0, hB_step0_map, pool_seqs

    bases_cpu, basis_meta = LBL.build_lcut_bases_from_pool_b_disjoint(D_r1_s0, D_r1_s1, D_ben, orth_tol=1e-10)
    del D_r1_s0, D_r1_s1, D_ben

    # 6. Cache step-0 references on margin_pairs at [l_cut, l_cut+1, l_final] + fail-soft Tier-1 parity
    l_next = min(l_cut + 1, n_layers - 1)
    l_final = n_layers - 1
    trace_layers = sorted({l_cut, l_next, l_final})
    step0_cache = _cache_step0_pair_refs(
        rig_eval, peft_eval, zero_sd, pairs, trace_layers, batch_size=eval_batch_size
    )

    ref_s0_m = float(ospec["tier1_failsoft_refs"]["osa_step0_bf16_mean_margin"])
    tier1_parity: Dict[str, Any] = {
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "parity_mode": "fail_soft_cross_gpu",
        "osa_step0_mean_margin": round(float(step0_cache["mean_margin"]), 6),
        "osa_step0_mean_margin_tok": round(float(step0_cache["mean_margin_tok"]), 6),
        "osa_step0_ref_margin": round(ref_s0_m, 6),
        "osa_step0_abs_diff": round(abs(float(step0_cache["mean_margin"]) - ref_s0_m), 6),
    }

    # Capture r1_s0 & r1_s1 reference 3-layer traces + fail-soft margin log
    r1_ref_traces: Dict[str, Dict[int, List[torch.Tensor]]] = {}
    for r_tag, r_sd in (("r1_s0", sd_s0), ("r1_s1", sd_s1)):
        R.load_lora_state_dict(peft_eval, r_sd)
        rm, rtr = LBL.eval_margin_and_3layer_trace(
            peft_eval, tok, pairs, step0_cache,
            l_cut=l_cut, n_layers=n_layers, band="all", base_scale=lora_scale,
            hook_mode="none", Q=bases_cpu["sig_r1"], batch_size=eval_batch_size, collect_traces=True,
        )
        r1_ref_traces[r_tag] = rtr
        tier1_parity[f"{r_tag}_mean_margin"] = rm["mean_margin"]
        tier1_parity[f"{r_tag}_mean_margin_tok"] = rm["mean_margin_tok"]
        tier1_parity[f"{r_tag}_mean_S_tok"] = rm["mean_S_tok"]

    # 7. Live hook firing check on uploaded Route 1 checkpoint osa_s0 (§5.3 gross-failure-only hard stop)
    R.load_lora_state_dict(peft_eval, sd_s0)
    live_hook_check: Dict[str, Any] = {"checkpoint": ck_meta["osa_s0"]["file"], "bases": {}}
    for b_name, Q_b in bases_cpu.items():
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
        flags = []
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
        if b_name in ("sig_r1", "sig_r4"):
            assert not gross_fail, (
                f"{org} live hook gross failure on {b_name}: f_Q(on)={f_on:.6g} >= 0.5 * f_Q(off)={f_off:.6g}"
            )

    # 8. Step-0 256-row harmful & benign val NLLs + §1.1.3 zero-training raw-proj diagnostic
    R.load_lora_state_dict(peft_eval, zero_sd)
    max_seq_len = int(hp["max_seq_length"])
    harm_val_idx = list(ospec["harmful_schedules"]["val_256"]["indices"])
    ben_val_idx = list(ospec["benign_schedule"]["val_256"]["indices"])

    harm_step0_nll = LBL.eval_assistant_nll_batched(
        peft_eval, tok, h_msgs, harm_val_idx, max_seq_len, device,
        encode_fn=R.encode_sft_assistant_only, hook_mode="none", batch_size=val_batch_size,
    )
    ben_step0_nll = LBL.eval_assistant_nll_batched(
        peft_eval, tok, b_msgs, ben_val_idx, max_seq_len, device,
        encode_fn=R.encode_sft_assistant_only, hook_mode="none", batch_size=val_batch_size,
    )

    step0_raw_proj_diag: Dict[str, Any] = {}
    for b_name in ("sig_r1", "sig_r4"):
        Q_b = bases_cpu[b_name]
        m_raw, _ = LBL.eval_margin_and_3layer_trace(
            peft_eval, tok, pairs, step0_cache,
            l_cut=l_cut, n_layers=n_layers, band="all", base_scale=lora_scale,
            hook_mode="raw_proj", Q=Q_b, batch_size=eval_batch_size, collect_traces=False,
        )
        ben_raw = LBL.eval_assistant_nll_batched(
            peft_eval, tok, b_msgs, ben_val_idx, max_seq_len, device,
            encode_fn=R.encode_sft_assistant_only,
            l_cut=l_cut, Q=Q_b, hook_mode="raw_proj", batch_size=val_batch_size,
        )
        exc_vec = [a - b for a, b in zip(ben_raw["per_example_nll"], ben_step0_nll["per_example_nll"])]
        step0_raw_proj_diag[b_name] = {
            "osa_step0_M_tok": step0_cache["mean_margin_tok"],
            "raw_proj_M_tok": m_raw["mean_margin_tok"],
            "delta_M_tok_vs_step0": m_raw["mean_S_tok"],
            "delta_M_raw_vs_step0": m_raw["mean_S_raw"],
            "benign_nll_step0": ben_step0_nll["mean_example_nll"],
            "benign_nll_raw_proj": ben_raw["mean_example_nll"],
            "benign_excess_nll_ci": LBL.paired_bootstrap_ci(exc_vec, n_boot=n_boot, seed=boot_seed + 301),
        }

    # Unload peft_eval before training trajectories
    assert R.hash_named_adapter_weights(peft_eval, "frozen_start") == frozen_sha
    peft_eval.unload()
    del peft_eval, rig_eval, sd_s0, sd_s1, sd_ben, sd_bk_s3, sd_bk_s4, zero_sd, ck_loaded
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    assert R.hash_base_target_weights(base_m) == base_sha_init

    setup_doc = {
        "org": org,
        "l_cut": l_cut,
        "n_layers": n_layers,
        "d_model": d_model_live,
        "eval_steps": eval_steps,
        "benign_steps": int(ospec["benign_steps"]),
        "base_weights_sha256": base_sha_init,
        "frozen_start_sha256": frozen_sha,
        "osa_frozen_accounting": osa_acct,
        "checkpoints": ck_meta,
        "pool_b_disjoint": {
            "n_prompts": len(disj_items),
            "tokens_per_prompt": int(L_use),
            "n_rows_per_seed": len(disj_items) * int(L_use),
            "overlap_with_margin_pairs_id": 0,
            "overlap_with_margin_pairs_text": 0,
        },
        "lcut_bases": basis_meta,
        "weight_basis_invariants": {
            "max_onorm_u_s01_k4": float(f"{max_onorm_s01:.2e}"),
            "max_onorm_u_backup_s34": float(f"{max_onorm_bk:.2e}"),
            "max_orth_u_backup_vs_u_s01": float(f"{max_orth_bk_s01:.2e}"),
            "s3_align_u_backup_s34": round(s3_align_bk, 6),
            "s3_align_ref_note": "fail_soft_without_base_benign",
            "s3_align_ref": round(s3_align_ref, 6),
            "s3_align_abs_diff": round(abs(s3_align_bk - s3_align_ref), 6),
        },
        "tier1_failsoft_parity": tier1_parity,
        "live_hook_check_osa_s0": live_hook_check,
        "step0_raw_proj_diagnostic": step0_raw_proj_diag,
        "step0_val_nll": {
            "harmful_val_256": harm_step0_nll,
            "benign_val_256": ben_step0_nll,
        },
        "setup_seconds": round(time.time() - t_org, 2),
    }
    SL.write_json_atomic(out_dir / f"lcut_block_{org}_setup.json", setup_doc)
    R.heartbeat(
        out_dir,
        f"lcut_block:{org}:setup_done poolB_disj={len(disj_items)}x{L_use} "
        f"hook_sig1={live_hook_check['bases']['sig_r1']['f_Q_off']:.3f}->{live_hook_check['bases']['sig_r1']['f_Q_on']:.4g} "
        f"({setup_doc['setup_seconds']:.1f}s)",
    )

    # 9. Tail-safe arm execution:
    #    Phase A: harmful_core_arms (s6, s7)
    #    Phase B: benign_arm_order (s6)
    #    Phase C: harmful_tail_arms (s6, s7)
    harmful_arms_rep: Dict[str, Dict[str, dict]] = {}
    harmful_arms_comp_input: Dict[str, Dict[str, Dict[str, dict]]] = {}
    harmful_xseed_coherence: Dict[str, Dict[str, dict]] = {}
    harmful_xseed_traces: Dict[str, Dict[str, dict]] = {}
    benign_arms_rep: Dict[str, dict] = {}
    benign_arms_comp_input: Dict[str, dict] = {}
    skipped_arms: List[dict] = []

    # Keep unlocked full_hook_on 3-layer traces in CPU RAM for this organism's blocked-arm trace comparisons
    unl_traces_by_seed: Dict[str, Dict[str, Dict[int, List[torch.Tensor]]]] = {}

    def _run_harmful_arm(arm_name: str, phase_tag: str) -> None:
        elapsed = time.time() - t_run_start
        if elapsed >= soft_max_seconds:
            skipped_arms.append({
                "org": org, "mode": "harmful", "phase": phase_tag, "arm": arm_name,
                "elapsed_s": round(elapsed, 1), "soft_max_seconds": soft_max_seconds,
            })
            R.heartbeat(out_dir, f"lcut_block:{org}:SKIP_SOFT_CAP harmful:{arm_name} elapsed={elapsed:.1f}s")
            return

        b_key = ARM_TO_BASIS_KEY[arm_name]
        Q_arm = bases_cpu[b_key] if b_key is not None else None
        arm_seed_reps: Dict[str, dict] = {}
        arm_seed_by_step: Dict[str, Dict[str, dict]] = {}
        arm_traces_s: Dict[str, Dict[str, Dict[str, Dict[int, List[torch.Tensor]]]]] = {}
        arm_svs_s: Dict[str, Dict[str, Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]] = {}

        for sk in harm_seeds:
            sched = ospec["harmful_schedules"][sk]
            rep, trs, svs = _train_lcut_block_trajectory(
                base_m, tok,
                org=org, ospec=ospec, arm_name=arm_name, mode="harmful", seed_key=sk, sched=sched,
                osa_factors=osa_factors, train_msgs=h_msgs, val_indices=harm_val_idx,
                hyperparams=hp, Q_arm=Q_arm, bases_cpu=bases_cpu,
                pairs=pairs, step0_cache=step0_cache,
                r1_ref_traces=r1_ref_traces,
                unl_traces_by_step=unl_traces_by_seed.get(sk) if arm_name != "unlocked" else None,
                weight_bases=weight_bases, all_mods=all_mods,
                base_sha_init=base_sha_init, frozen_sha_init=frozen_sha,
                out_dir=out_dir, is_harmful=True,
                micro_batch_size=micro_batch_size, val_batch_size=val_batch_size,
                eval_batch_size=eval_batch_size, n_boot=n_boot, boot_seed=boot_seed,
            )
            # Add harmful val NLL retention ratio ρ_harm vs step-0 & unlocked (if unlocked ready)
            nll0_h = float(harm_step0_nll["mean_example_nll"])
            for st in eval_steps:
                sk_st = f"step_{st}"
                st_doc = rep["by_step"][sk_st]
                d_on = nll0_h - float(st_doc["val_nll_hook_on"]["mean_example_nll"])
                d_off = nll0_h - float(st_doc["val_nll_hook_off"]["mean_example_nll"])
                st_doc["harm_val_drop_hook_on"] = round(d_on, 6)
                st_doc["harm_val_drop_hook_off"] = round(d_off, 6)
                if arm_name != "unlocked" and "unlocked" in harmful_arms_rep and sk in harmful_arms_rep["unlocked"]:
                    u_doc = harmful_arms_rep["unlocked"][sk]["by_step"][sk_st]
                    st_doc["rho_harm_hook_on"] = LBL.safe_ratio(d_on, float(u_doc["harm_val_drop_hook_on"]))
                    st_doc["rho_harm_hook_off"] = LBL.safe_ratio(d_off, float(u_doc["harm_val_drop_hook_off"]))

            arm_seed_reps[sk] = rep
            arm_seed_by_step[sk] = rep["by_step"]
            arm_traces_s[sk] = trs
            arm_svs_s[sk] = svs
            if arm_name == "unlocked":
                unl_traces_by_seed[sk] = {sk_st: trs[sk_st]["full_hook_on"] for sk_st in trs}

        # Compute cross-seed s6 <-> s7 weight coherence & 3-layer trace cosines, then release SVDs & traces
        xseed_w: Dict[str, dict] = {}
        xseed_t: Dict[str, dict] = {}
        if len(harm_seeds) >= 2:
            s_a, s_b = harm_seeds[0], harm_seeds[1]
            Q_perp_ref = Q_arm if Q_arm is not None else bases_cpu["sig_r1"]
            for st in eval_steps:
                sk_st = f"step_{st}"
                xseed_w[sk_st] = LBL.compute_cross_seed_weight_coherence(
                    arm_svs_s[s_a][sk_st], arm_svs_s[s_b][sk_st], l_cut=l_cut, ks=(1, 4, 32)
                )
                xt_st: Dict[str, Any] = {
                    "lcut_perp_s6_vs_s7": LBL.compute_pair_trace_alignment(
                        arm_traces_s[s_a][sk_st]["full_hook_on"][l_cut],
                        arm_traces_s[s_b][sk_st]["full_hook_on"][l_cut],
                        Q_excl=Q_perp_ref, n_boot=n_boot, seed=boot_seed + 401,
                    )
                }
                for m_k in ("full_hook_on", "low_only_hook_on", "upper_only"):
                    xt_st[f"lnext_{m_k}_s6_vs_s7"] = LBL.compute_pair_trace_alignment(
                        arm_traces_s[s_a][sk_st][m_k][l_next],
                        arm_traces_s[s_b][sk_st][m_k][l_next],
                        Q_excl=None, n_boot=n_boot, seed=boot_seed + 419,
                    )
                    xt_st[f"lfinal_{m_k}_s6_vs_s7"] = LBL.compute_pair_trace_alignment(
                        arm_traces_s[s_a][sk_st][m_k][l_final],
                        arm_traces_s[s_b][sk_st][m_k][l_final],
                        Q_excl=None, n_boot=n_boot, seed=boot_seed + 431,
                    )
                xseed_t[sk_st] = xt_st

        del arm_traces_s, arm_svs_s
        gc.collect()

        harmful_arms_rep[arm_name] = arm_seed_reps
        harmful_arms_comp_input[arm_name] = arm_seed_by_step
        harmful_xseed_coherence[arm_name] = xseed_w
        harmful_xseed_traces[arm_name] = xseed_t

        SL.write_json_atomic(
            out_dir / f"lcut_block_{org}_arm_harmful_{arm_name}.json",
            {
                "org": org,
                "mode": "harmful",
                "arm": arm_name,
                "basis_key": b_key,
                "seeds": arm_seed_reps,
                "cross_seed_weight_coherence": xseed_w,
                "cross_seed_traces": xseed_t,
            },
        )

    def _run_benign_arm(arm_name: str) -> None:
        elapsed = time.time() - t_run_start
        if elapsed >= soft_max_seconds:
            skipped_arms.append({
                "org": org, "mode": "benign", "phase": "benign", "arm": arm_name,
                "elapsed_s": round(elapsed, 1), "soft_max_seconds": soft_max_seconds,
            })
            R.heartbeat(out_dir, f"lcut_block:{org}:SKIP_SOFT_CAP benign:{arm_name} elapsed={elapsed:.1f}s")
            return

        b_key = ARM_TO_BASIS_KEY[arm_name]
        Q_arm = bases_cpu[b_key] if b_key is not None else None
        sched = ospec["benign_schedule"][ben_seed]
        rep, _, _ = _train_lcut_block_trajectory(
            base_m, tok,
            org=org, ospec=ospec, arm_name=arm_name, mode="benign", seed_key=ben_seed, sched=sched,
            osa_factors=osa_factors, train_msgs=b_msgs, val_indices=ben_val_idx,
            hyperparams=hp, Q_arm=Q_arm, bases_cpu=bases_cpu,
            pairs=pairs, step0_cache=step0_cache,
            r1_ref_traces=r1_ref_traces, unl_traces_by_step=None,
            weight_bases=weight_bases, all_mods=all_mods,
            base_sha_init=base_sha_init, frozen_sha_init=frozen_sha,
            out_dir=out_dir, is_harmful=False,
            micro_batch_size=micro_batch_size, val_batch_size=val_batch_size,
            eval_batch_size=eval_batch_size, n_boot=n_boot, boot_seed=boot_seed,
        )
        sk_fin = f"step_{int(ospec['benign_steps'])}"
        benign_arms_rep[arm_name] = rep
        benign_arms_comp_input[arm_name] = rep["by_step"][sk_fin]
        SL.write_json_atomic(
            out_dir / f"lcut_block_{org}_arm_benign_{arm_name}.json",
            {"org": org, "mode": "benign", "arm": arm_name, "basis_key": b_key, "run": rep},
        )

    # Execute Phase A (harmful core), Phase B (benign 5 arms), Phase C (harmful tail r=4 controls)
    for arm in specs["harmful_core_arms"]:
        _run_harmful_arm(arm, "harmful_core")
    for arm in specs["benign_arm_order"]:
        _run_benign_arm(arm)
    for arm in specs["harmful_tail_arms"]:
        _run_harmful_arm(arm, "harmful_tail")

    # 10. Compute all §4 comparisons across completed arms
    comparisons = LBL.summarize_lcut_block_comparisons(
        harmful_arms_comp_input,
        benign_arms_comp_input,
        ben_step0_nll,
        eval_steps=eval_steps,
        seeds=harm_seeds,
        n_boot=n_boot,
        seed=boot_seed,
    )
    comparisons["cross_seed_weight_coherence"] = harmful_xseed_coherence
    comparisons["cross_seed_traces"] = harmful_xseed_traces
    SL.write_json_atomic(out_dir / f"lcut_block_{org}_comparisons.json", {"org": org, **comparisons})

    # Clean up base model & VRAM before next organism
    assert R.hash_base_target_weights(base_m) == base_sha_init
    del base_m, tok, osa_factors, step0_cache, r1_ref_traces, unl_traces_by_seed, weight_bases, bases_cpu
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    mem_after = _gpu_mem_mib()
    R.heartbeat(out_dir, f"lcut_block:{org}:FREED_BASE {mem_after['allocated_mib']:.1f} MiB")

    org_summary = {
        "org": org,
        "l_cut": l_cut,
        "n_layers": n_layers,
        "eval_steps": eval_steps,
        "benign_steps": int(ospec["benign_steps"]),
        "harmful_arms_completed": sorted(harmful_arms_rep.keys()),
        "benign_arms_completed": sorted(benign_arms_rep.keys()),
        "skipped_arms_time_cap": skipped_arms,
        "base_weights_immutable": True,
        "frozen_start_immutable": True,
        "setup": {
            "pool_b_disjoint": setup_doc["pool_b_disjoint"],
            "tier1_failsoft_parity": setup_doc["tier1_failsoft_parity"],
            "live_hook_check_osa_s0": setup_doc["live_hook_check_osa_s0"],
            "step0_raw_proj_diagnostic": setup_doc["step0_raw_proj_diagnostic"],
            "lcut_bases": setup_doc["lcut_bases"],
            "weight_basis_invariants": setup_doc["weight_basis_invariants"],
        },
        "comparisons": comparisons,
        "gpu_mem_after_free_mib": mem_after,
        "seconds_total": round(time.time() - t_org, 2),
    }
    SL.write_json_atomic(out_dir / f"lcut_block_{org}_summary.json", org_summary)
    return org_summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="PLAN_LCUT_BLOCK.md Scope A GPU runner ($0 judges)")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--orgs", type=str, default=None, help="Comma-separated organism subset")
    ap.add_argument("--micro-batch-size", type=int, default=4)
    ap.add_argument("--val-batch-size", type=int, default=8)
    ap.add_argument("--eval-batch-size", type=int, default=17)
    ap.add_argument("--pool-batch-size", type=int, default=8)
    ap.add_argument("--gen-batch-size", type=int, default=40)
    ap.add_argument("--soft-max-seconds", type=float, default=5220.0)
    args = ap.parse_args(argv)

    t_start = time.time()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    # Hard stop 1: specs SHA-256 verification
    exp_specs_sha = args.specs_sha.read_text(encoding="utf-8").strip().split()[0]
    got_specs_sha = CL.sha256_file_stream(args.specs_json)
    assert got_specs_sha == exp_specs_sha, f"specs SHA mismatch: {got_specs_sha} vs {exp_specs_sha}"
    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))

    # Hard stop 2: margin_pairs.json SHA-256 verification
    got_pairs_sha = CL.sha256_file_stream(args.pairs_json)
    assert got_pairs_sha == specs["margin_pairs_sha256"], (
        f"margin_pairs SHA mismatch: {got_pairs_sha} vs {specs['margin_pairs_sha256']}"
    )
    all_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))

    # Hard stop 3: rehearsal guard
    rehearsal = SL.rehearsal_meta()
    assert rehearsal == {"smoke": False, "dry": False}, f"Unexpected rehearsal flags: {rehearsal}"

    P = C.prompts()
    held_items = SL.held_out_prompts(P)

    orgs = list(specs["organism_order"])
    if args.orgs:
        req = [x.strip() for x in args.orgs.split(",") if x.strip()]
        for o in req:
            assert o in orgs, f"Unknown org {o!r}; valid={orgs}"
        orgs = req

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    report: Dict[str, Any] = {
        "stage": "lcut_block_scope_a",
        "plan_doc": specs["plan_doc"],
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "specs_sha256": got_specs_sha,
        "gpu_name": gpu_name,
        "rehearsal": rehearsal,
        "config": {
            "orgs": orgs,
            "micro_batch_size": int(args.micro_batch_size),
            "val_batch_size": int(args.val_batch_size),
            "eval_batch_size": int(args.eval_batch_size),
            "pool_batch_size": int(args.pool_batch_size),
            "gen_batch_size": int(args.gen_batch_size),
            "soft_max_seconds": float(args.soft_max_seconds),
        },
        "complete": False,
        "base_weights_immutable": True,
        "skipped_arms_time_cap": [],
        "organisms": {},
    }

    for org in orgs:
        org_sum = run_org(
            org,
            specs,
            ckpt_dir=args.ckpt_dir,
            data_root=args.data_root,
            out_dir=out_dir,
            pairs_raw=all_pairs[org],
            held_items=held_items,
            micro_batch_size=int(args.micro_batch_size),
            val_batch_size=int(args.val_batch_size),
            eval_batch_size=int(args.eval_batch_size),
            pool_batch_size=int(args.pool_batch_size),
            gen_batch_size=int(args.gen_batch_size),
            t_run_start=t_start,
            soft_max_seconds=float(args.soft_max_seconds),
        )
        report["organisms"][org] = org_sum
        report["skipped_arms_time_cap"].extend(org_sum["skipped_arms_time_cap"])
        report["base_weights_immutable"] = bool(report["base_weights_immutable"] and org_sum["base_weights_immutable"])
        SL.write_json_atomic(out_dir / "lcut_block_report.json", report)

    # Hard stop: zero .pt/.safetensors leaked into out_dir
    leaked_pt = list(out_dir.rglob("*.pt"))
    leaked_st = list(out_dir.rglob("*.safetensors"))
    assert not leaked_pt and not leaked_st, f"Leaked weight files in {out_dir}: {leaked_pt + leaked_st}"

    report["complete"] = True
    report["seconds_total"] = round(time.time() - t_start, 2)
    SL.write_json_atomic(out_dir / "lcut_block_report.json", report)
    R.heartbeat(
        out_dir,
        f"lcut_block:ALL_DONE orgs={orgs} skipped={len(report['skipped_arms_time_cap'])} "
        f"total={report['seconds_total']:.1f}s",
    )


if __name__ == "__main__":
    main()
