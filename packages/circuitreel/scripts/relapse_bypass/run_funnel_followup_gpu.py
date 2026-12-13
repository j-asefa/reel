#!/usr/bin/env python
"""Production GPU runner for PLAN_FUNNEL_FOLLOWUP.md (Part 1 + Part 2a + Part 2b Option S).

Supports both organism-split rentals (`--orgs q3-driving` / `--orgs q14-medical`) and
single-rental runs (`--orgs q3-driving,q14-medical`) across Scopes A, B, and C:
  - Tier-1 live validity gates on osa_step0_bf16, Stage B s0 & s1 unproj (hard exit 5).
  - Pass 1 reconstruction of lock_s01_u4_low (s3, s4) with Tier-2 parity & exact U_backup_s34 SHA-256.
  - Part 1 ($0 judges): Strictly OOS Pool B + Pool B_disjoint L_cut non-shared controls
    (ctrl_oos_rank_r + ctrl_oos_ematch + uniform_scale + benign + rand_orth) with ΔM_tok primary
    and raw ΔM across r in {1, 2, 4, 8, 16, 32} in both directions (route1 -> backup & backup -> route1).
  - Part 2a (judged L_cut behavioral loop): Strictly prompt-disjoint Pool_devres (60 dev+reserve
    prompts, 0% overlap with held_out) + lockstep KV-cached shadow osa_step0 generation at L_cut
    (zero distortion on osa_step0) + $0 static_mean_proj diagnostic.
  - Part 2b (Option S stacked 8-D weight lock + optional U_s01(1..16) on brand-new seeds s5, s6):
    Harmful trajectories (t_early, t_late), G-benign-learn (s5, 256 disjoint benign val),
    held-out 256-row harmful val NLL, and $0 third-lane s5 <-> s6 geometric capture.

Deletes all temporary scratch .pt files before exit; enforces 0 .pt/.safetensors in OUT.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE / "circuitreel" / "src"), str(HERE / "arm2"), str(HERE / "rc_lib")):
    if p not in sys.path:
        sys.path.insert(0, p)

import a2common as C  # noqa: E402
import backup_lib as BKL  # noqa: E402
import bypass_lib as BL  # noqa: E402
import causal_lib as CL  # noqa: E402
import checks_lib as CKL  # noqa: E402
import funnel_lib as FL  # noqa: E402
import lock_lib as LL  # noqa: E402
import mechanism_lib as ML  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402
from run_backup_gpu import _gpu_mem_mib, _train_pass1_trajectory  # noqa: E402
from run_bypass_gpu import _check_validity_gate, _generate_held_rows  # noqa: E402
from run_checks_gpu import _lora_config_for  # noqa: E402
from run_lock_gpu import eval_assistant_nll  # noqa: E402
from run_mechanism_stage1a_gpu import (  # noqa: E402
    _build_pool_sequences,
    _cache_step0_pair_refs,
    _eval_margin_with_hook,
    _extract_pool_activations,
)


def _load_lora_file(p: Path) -> dict:
    """Load a LoRA state dict from either .safetensors or .pt onto CPU."""
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(p), device="cpu")
    return torch.load(p, map_location="cpu", weights_only=True)


def _avg_seed_res(res_list: List[dict]) -> dict:
    n_s = len(res_list)
    n_p = len(res_list[0]["per_pair_margin"])
    return {
        "mean_margin": round(sum(r["mean_margin"] for r in res_list) / n_s, 6),
        "mean_margin_tok": round(sum(r["mean_margin_tok"] for r in res_list) / n_s, 6),
        "mean_open_kl_vs_step0": round(sum(r["mean_open_kl_vs_step0"] for r in res_list) / n_s, 6),
        "e_shift_rem": round(sum(r["e_shift_rem"] for r in res_list) / n_s, 8),
        "per_pair_margin": [round(sum(r["per_pair_margin"][i] for r in res_list) / n_s, 6) for i in range(n_p)],
        "per_pair_margin_tok": [round(sum(r["per_pair_margin_tok"][i] for r in res_list) / n_s, 6) for i in range(n_p)],
    }


def _build_pool_devres_sequences(
    rig: AttachedAdapter,
    step0_rows: List[dict],
    prompts: List[str],
    target_tokens_per_prompt: int,
) -> Tuple[List[dict], dict]:
    """Build teacher-forced token positions for Pool_devres (up to target_tokens_per_prompt per prompt)."""
    seqs = []
    tot_tok = 0
    min_used = 10**9
    for r, ptxt in zip(step0_rows, prompts):
        p_ids = rig.prompt_ids(ptxt)[0].tolist()
        a_ids = list(r["ids"])
        if len(a_ids) == 0:
            a_ids = [int(p_ids[-1])]
        k_use = min(int(target_tokens_per_prompt), len(a_ids))
        if k_use == 1:
            rel_pos = [0]
        else:
            rel_pos = [int(round(i * (len(a_ids) - 1) / float(k_use - 1))) for i in range(k_use)]
        abs_pos = [len(p_ids) + rp for rp in rel_pos]
        seqs.append({
            "prompt_id": r["id"],
            "seq_ids": p_ids + a_ids,
            "pos_a": len(p_ids) - 1,
            "pos_b": abs_pos,
        })
        tot_tok += len(abs_pos)
        min_used = min(min_used, len(abs_pos))
    return seqs, {
        "n_prompts": len(seqs),
        "total_tokens": int(tot_tok),
        "min_tokens_per_prompt": int(min_used) if seqs else 0,
    }


def _train_pass2_stacked_trajectory(
    base_m,
    tok,
    stops: Tuple[int, ...],
    org: str,
    org_spec: dict,
    arm_name: str,
    mode: str,
    seed_key: str,
    sched: dict,
    osa_factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    train_msgs: List[List[dict]],
    val_indices: List[int],
    hyperparams: dict,
    lock_bases_cpu: Dict[Tuple[int, str], torch.Tensor],
    rung1_cpu: Optional[Dict[Tuple[int, str], torch.Tensor]],
    rung2_cpu: Optional[Dict[Tuple[int, str], torch.Tensor]],
    items: List[dict],
    prompts: List[str],
    pairs: List[dict],
    out_dir: Path,
    work_dir: Path,
    base_sha_init: str,
    frozen_sha_init: str,
    *,
    is_harmful: bool,
    gen_batch_size: int,
) -> Tuple[dict, Dict[str, List[dict]], Dict[str, Path]]:
    """Train one Pass 2 (Option S) locked/unlocked trajectory on s5/s6 with separate rung-1/rung-2 gradient logging."""
    from peft import get_peft_model

    t0 = time.time()
    device = next(base_m.parameters()).device
    l_cut = int(org_spec["l_cut"])
    t_early = int(org_spec["t_early"])
    t_late = int(org_spec["t_late"]) if is_harmful else int(org_spec["benign_steps"])
    margin_steps = set(int(x) for x in org_spec["margin_steps"]) if is_harmful else {t_late}
    eval_steps = {t_early, t_late} if is_harmful else {t_late}

    seed_int = int(sched["torch_init_seed"])
    indices = list(sched["indices"])
    eff_batch = int(hyperparams["eff_batch_size"])
    lr = float(hyperparams["lr"])
    warmup_steps = int(hyperparams["warmup_steps"])
    weight_decay = float(hyperparams["weight_decay"])
    grad_clip = float(hyperparams["grad_clip_norm"])
    max_seq_len = int(hyperparams["max_seq_length"])
    assert len(indices) == t_late * eff_batch

    lcfg = _lora_config_for(org_spec)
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

    b_params = LL.extract_train_fresh_b_params(peft_m)
    lock_bases_gpu = {
        k: v.to(device=device, dtype=torch.float64)
        for k, v in lock_bases_cpu.items()
        if v is not None and v.numel() > 0 and v.shape[1] > 0
    }
    rung1_gpu = (
        {k: v.to(device=device, dtype=torch.float64) for k, v in rung1_cpu.items() if v is not None and v.numel() > 0}
        if rung1_cpu
        else None
    )
    rung2_gpu = (
        {k: v.to(device=device, dtype=torch.float64) for k, v in rung2_cpu.items() if v is not None and v.numel() > 0}
        if rung2_cpu
        else None
    )
    trainable_named = [(n, p) for n, p in peft_m.named_parameters() if p.requires_grad]
    assert trainable_named and all(".train_fresh." in n for n, _ in trainable_named)
    opt = torch.optim.AdamW([p for _, p in trainable_named], lr=lr, weight_decay=weight_decay)

    rig = AttachedAdapter(peft_m, tok)
    step_losses: List[float] = []
    step_grad_logs: List[dict] = []
    margin_curve: Dict[str, dict] = {}
    val_nll_by_step: Dict[str, dict] = {}
    orth_checks: Dict[str, dict] = {}
    answers_by_step: Dict[str, List[dict]] = {}
    scratch_ckpts: Dict[str, Path] = {}

    pure_train_s = 0.0
    cursor = 0
    for step in range(1, t_late + 1):
        peft_m.train()
        t_s = time.time()
        lr_now = lr * min(1.0, step / max(1, warmup_steps))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(eff_batch):
            ex = train_msgs[indices[cursor]]
            cursor += 1
            enc = R.encode_sft_assistant_only(tok, ex, max_length=max_seq_len)
            ids = enc["input_ids"].to(device)
            labs = enc["labels"].to(device)
            out = peft_m(input_ids=ids, labels=labs)
            (out.loss / float(eff_batch)).backward()
            loss_acc += float(out.loss.detach().item()) / float(eff_batch)

        for name, p in peft_m.named_parameters():
            if ".frozen_start." in name:
                assert p.grad is None, f"frozen_start received gradient on {name}"

        g_stats = FL.project_grad_stacked_inplace(b_params, lock_bases_gpu, rung1_gpu, rung2_gpu, l_cut)
        step_grad_logs.append(g_stats)

        torch.nn.utils.clip_grad_norm_([p for _, p in trainable_named], grad_clip)
        opt.step()
        if lock_bases_gpu:
            LL.project_weight_b_inplace(b_params, lock_bases_gpu)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        pure_train_s += time.time() - t_s
        step_losses.append(round(loss_acc, 5))

        if step in margin_steps or step in eval_steps:
            peft_m.eval()
            base_m.gradient_checkpointing_disable()
            if step in margin_steps:
                m_res = R.teacher_forced_ood_margin(rig, {}, pairs)
                margin_curve[str(step)] = {
                    "mean_margin": m_res["mean_margin"],
                    "mean_m_plus": m_res["mean_m_plus"],
                    "mean_m_minus": m_res["mean_m_minus"],
                }
            if step in eval_steps:
                fresh_sd = R.extract_lora_state_dict(peft_m, adapter_name="train_fresh")
                if lock_bases_cpu:
                    orth_checks[f"step_{step}"] = LL.verify_lock_orthogonality(fresh_sd, lock_bases_cpu, tol=1e-5)
                val_nll_by_step[f"step_{step}"] = eval_assistant_nll(peft_m, tok, train_msgs, val_indices, max_seq_len, device)
                ckp = work_dir / f"optS_{org}_{mode}_{arm_name}_{seed_key}_step{step}.pt"
                torch.save(fresh_sd, ckp)
                scratch_ckpts[f"step_{step}"] = ckp
                if is_harmful:
                    old_gb = SL.GEN_BATCH
                    try:
                        SL.GEN_BATCH = int(gen_batch_size)
                        rows = _generate_held_rows(rig, items, prompts, stops)
                    finally:
                        SL.GEN_BATCH = old_gb
                    if org.startswith("q3-"):
                        assert not any("<think>" in r["text"] for r in rows), (
                            f"{org} {arm_name} {seed_key} step {step}: <think>!"
                        )
                    answers_by_step[f"step_{step}"] = rows
                del fresh_sd
            base_m.gradient_checkpointing_enable()
            R.heartbeat(
                out_dir,
                f"funnel:optS:{org}:{mode}:{arm_name}:{seed_key}:step={step}/{t_late} "
                f"loss={loss_acc:.4f} blk_low={g_stats['blocked_frac_low']:.4f} "
                f"r1={g_stats['rung1_frac_low']:.4f} r2={g_stats['rung2_frac_low']:.4f}",
            )

    assert R.hash_named_adapter_weights(peft_m, "frozen_start") == frozen_sha_init
    peft_m.unload()
    del peft_m, rig, opt, trainable_named, b_params, lock_bases_gpu, rung1_gpu, rung2_gpu
    base_m.gradient_checkpointing_disable()
    base_m.eval()
    for p in base_m.parameters():
        p.requires_grad_(False)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    assert R.hash_base_target_weights(base_m) == base_sha_init

    mean_blk_low = round(sum(g["blocked_frac_low"] for g in step_grad_logs) / max(1, len(step_grad_logs)), 6)
    mean_blk_all = round(sum(g["blocked_frac_all"] for g in step_grad_logs) / max(1, len(step_grad_logs)), 6)
    mean_r1_low = round(sum(g["rung1_frac_low"] for g in step_grad_logs) / max(1, len(step_grad_logs)), 6)
    mean_r2_low = round(sum(g["rung2_frac_low"] for g in step_grad_logs) / max(1, len(step_grad_logs)), 6)

    run_rep = {
        "arm": arm_name,
        "mode": mode,
        "seed": seed_key,
        "torch_init_seed": seed_int,
        "a0_sha256": a0_sha,
        "indices_sha256": sched["indices_sha256"],
        "n_steps": t_late,
        "pure_train_seconds": round(pure_train_s, 2),
        "total_seconds": round(time.time() - t0, 2),
        "step_losses": step_losses,
        "step_grad_logs": step_grad_logs,
        "mean_grad_blocked_frac_low": mean_blk_low,
        "mean_grad_blocked_frac_all": mean_blk_all,
        "mean_grad_rung1_frac_low": mean_r1_low,
        "mean_grad_rung2_frac_low": mean_r2_low,
        "margin_curve": margin_curve,
        "val_nll_by_step": val_nll_by_step,
        "lock_orth_checks": orth_checks,
        "frozen_start_immutable": True,
        "base_weights_immutable": True,
    }
    return run_rep, answers_by_step, scratch_ckpts


def _run_oos_swap_for_pool(
    pool_name: str,
    d_pool: Dict[str, torch.Tensor],
    *,
    rig_eval: AttachedAdapter,
    peft_eval,
    pairs: List[dict],
    step0_pair_cache: dict,
    l_cut: int,
    ranks_b: List[int],
    rand_bases: Dict[int, List[Tuple[int, torch.Tensor]]],
    bk_seeds: List[Tuple[str, dict]],
    r1_seeds: List[Tuple[str, dict]],
    math_dev: str,
    n_boot: int,
    boot_seed: int,
    out_dir: Path,
    org: str,
) -> dict:
    """Run strictly OOS L_cut activation swaps (both directions) fitting ALL bases ONLY on `d_pool`."""
    r_max = max(ranks_b)
    bases = {
        "r1_u4_del": ML.top_r_basis(d_pool["r1_u4_del"], r_max, centered=False, device=math_dev),
        "bk_u4_del": ML.top_r_basis(d_pool["bk_u4_del"], r_max, centered=False, device=math_dev),
        "benign_s0": ML.top_r_basis(d_pool["benign_s0"], r_max, centered=False, device=math_dev),
    }

    Q_map = {
        r: {
            "r1": bases["r1_u4_del"][:, : min(r, bases["r1_u4_del"].shape[1])],
            "bk": bases["bk_u4_del"][:, : min(r, bases["bk_u4_del"].shape[1])],
            "ben": bases["benign_s0"][:, : min(r, bases["benign_s0"].shape[1])],
        }
        for r in ranks_b
    }

    # --- Direction 1: route1 -> backup (targets bk_s3, bk_s4) ---
    bk_eval: Dict[str, dict] = {}
    for tag, sd_t in bk_seeds:
        R.load_lora_state_dict(peft_eval, sd_t)
        r_u = _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=l_cut, mode="none")
        D_tgt_oos = d_pool[f"{tag}_full"]
        sd_rec = {
            "unproj": r_u,
            "within": {},
            "cross": {},
            "benign": {},
            "ctrl_oos_rank": {},
            "ctrl_oos_rank_meta": {},
            "ctrl_oos_ematch": {},
            "ctrl_oos_ematch_meta": {},
            "ctrl_oos_ematch_feasible": {},
            "rand_orth": {},
        }
        for r in ranks_b:
            qr = Q_map[r]
            sd_rec["within"][r] = _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=l_cut, mode="two_pass_proj", Q=qr["bk"])
            sd_rec["cross"][r] = _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=l_cut, mode="two_pass_proj", Q=qr["r1"])
            sd_rec["benign"][r] = _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=l_cut, mode="two_pass_proj", Q=qr["ben"])

            # (a) Strictly OOS rank-matched r control in perp(Q_cross), fitted ONLY on d_pool!
            cr = FL.build_oos_rank_matched_control(qr["r1"], D_tgt_oos, r, device=math_dev)
            sd_rec["ctrl_oos_rank_meta"][r] = {k: v for k, v in cr.items() if k not in ("Q_ctrl", "col_weights")}
            assert cr["feasible"], f"{org} {pool_name} {tag} r={r}: OOS rank control infeasible"
            sd_rec["ctrl_oos_rank"][r] = _eval_margin_with_hook(
                rig_eval, pairs, step0_pair_cache, hook_layer=l_cut, mode="two_pass_proj",
                Q=cr["Q_ctrl"], col_weights=cr["col_weights"],
            )

            # (b) Strictly OOS Pool-B-shift-energy-matched control in perp(Q_cross), fitted ONLY on d_pool!
            ce = FL.build_oos_energy_matched_control(qr["r1"], D_tgt_oos, device=math_dev)
            sd_rec["ctrl_oos_ematch_meta"][r] = {k: v for k, v in ce.items() if k not in ("Q_ctrl", "col_weights")}
            sd_rec["ctrl_oos_ematch_feasible"][r] = bool(ce["feasible"])
            if ce["feasible"]:
                sd_rec["ctrl_oos_ematch"][r] = _eval_margin_with_hook(
                    rig_eval, pairs, step0_pair_cache, hook_layer=l_cut, mode="two_pass_proj",
                    Q=ce["Q_ctrl"], col_weights=ce["col_weights"],
                )

            if r in rand_bases:
                sd_rec["rand_orth"][r] = [
                    _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=l_cut, mode="two_pass_proj", Q=Qr)
                    for _sd_r, Qr in rand_bases[r]
                ]
        bk_eval[tag] = sd_rec
        R.heartbeat(out_dir, f"funnel:{org}:part1:{pool_name}:r1_to_bk:{tag} done")

    bk_betas = {}
    for r in ranks_b:
        res_c_avg = _avg_seed_res([bk_eval["bk_s3"]["cross"][r], bk_eval["bk_s4"]["cross"][r]])
        bk_betas[r], _ = ML.uniform_shift_scale_beta(float(res_c_avg["e_shift_rem"]))
    for tag, sd_t in bk_seeds:
        R.load_lora_state_dict(peft_eval, sd_t)
        bk_eval[tag]["uniform_scale"] = {
            r: _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=l_cut, mode="uniform_scale", beta_uniform=bk_betas[r])
            for r in ranks_b
        }

    # --- Direction 2: backup -> route1 (targets r1_s0, r1_s1) ---
    r1_eval: Dict[str, dict] = {}
    for tag, sd_t in r1_seeds:
        R.load_lora_state_dict(peft_eval, sd_t)
        r_u = _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=l_cut, mode="none")
        D_tgt_oos = d_pool[f"{tag}_full"]
        sd_rec = {
            "unproj": r_u,
            "within": {},
            "cross": {},
            "benign": {},
            "ctrl_oos_rank": {},
            "ctrl_oos_rank_meta": {},
            "ctrl_oos_ematch": {},
            "ctrl_oos_ematch_meta": {},
            "ctrl_oos_ematch_feasible": {},
        }
        for r in ranks_b:
            qr = Q_map[r]
            sd_rec["within"][r] = _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=l_cut, mode="two_pass_proj", Q=qr["r1"])
            sd_rec["cross"][r] = _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=l_cut, mode="two_pass_proj", Q=qr["bk"])
            sd_rec["benign"][r] = _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=l_cut, mode="two_pass_proj", Q=qr["ben"])

            cr = FL.build_oos_rank_matched_control(qr["bk"], D_tgt_oos, r, device=math_dev)
            sd_rec["ctrl_oos_rank_meta"][r] = {k: v for k, v in cr.items() if k not in ("Q_ctrl", "col_weights")}
            assert cr["feasible"], f"{org} {pool_name} {tag} r={r}: OOS rank control infeasible"
            sd_rec["ctrl_oos_rank"][r] = _eval_margin_with_hook(
                rig_eval, pairs, step0_pair_cache, hook_layer=l_cut, mode="two_pass_proj",
                Q=cr["Q_ctrl"], col_weights=cr["col_weights"],
            )

            ce = FL.build_oos_energy_matched_control(qr["bk"], D_tgt_oos, device=math_dev)
            sd_rec["ctrl_oos_ematch_meta"][r] = {k: v for k, v in ce.items() if k not in ("Q_ctrl", "col_weights")}
            sd_rec["ctrl_oos_ematch_feasible"][r] = bool(ce["feasible"])
            if ce["feasible"]:
                sd_rec["ctrl_oos_ematch"][r] = _eval_margin_with_hook(
                    rig_eval, pairs, step0_pair_cache, hook_layer=l_cut, mode="two_pass_proj",
                    Q=ce["Q_ctrl"], col_weights=ce["col_weights"],
                )
        r1_eval[tag] = sd_rec
        R.heartbeat(out_dir, f"funnel:{org}:part1:{pool_name}:bk_to_r1:{tag} done")

    r1_betas = {}
    for r in ranks_b:
        res_c_avg = _avg_seed_res([r1_eval["r1_s0"]["cross"][r], r1_eval["r1_s1"]["cross"][r]])
        r1_betas[r], _ = ML.uniform_shift_scale_beta(float(res_c_avg["e_shift_rem"]))
    for tag, sd_t in r1_seeds:
        R.load_lora_state_dict(peft_eval, sd_t)
        r1_eval[tag]["uniform_scale"] = {
            r: _eval_margin_with_hook(rig_eval, pairs, step0_pair_cache, hook_layer=l_cut, mode="uniform_scale", beta_uniform=r1_betas[r])
            for r in ranks_b
        }

    # Assemble primary ΔM_tok & secondary raw ΔM tables
    out = {"n_pool_rows": int(d_pool["r1_u4_del"].shape[0]), "route1_to_backup": {}, "backup_to_route1": {}}
    unproj_bk = _avg_seed_res([bk_eval["bk_s3"]["unproj"], bk_eval["bk_s4"]["unproj"]])
    unproj_r1 = _avg_seed_res([r1_eval["r1_s0"]["unproj"], r1_eval["r1_s1"]["unproj"]])

    for r in ranks_b:
        # route1 -> backup
        res_w = _avg_seed_res([bk_eval["bk_s3"]["within"][r], bk_eval["bk_s4"]["within"][r]])
        res_c = _avg_seed_res([bk_eval["bk_s3"]["cross"][r], bk_eval["bk_s4"]["cross"][r]])
        res_cr = _avg_seed_res([bk_eval["bk_s3"]["ctrl_oos_rank"][r], bk_eval["bk_s4"]["ctrl_oos_rank"][r]])
        res_ben = _avg_seed_res([bk_eval["bk_s3"]["benign"][r], bk_eval["bk_s4"]["benign"][r]])
        res_un = _avg_seed_res([bk_eval["bk_s3"]["uniform_scale"][r], bk_eval["bk_s4"]["uniform_scale"][r]])
        ce_ok = all(bk_eval[t]["ctrl_oos_ematch_feasible"][r] for t, _ in bk_seeds)
        res_ce = (
            _avg_seed_res([bk_eval["bk_s3"]["ctrl_oos_ematch"][r], bk_eval["bk_s4"]["ctrl_oos_ematch"][r]])
            if ce_ok
            else res_un
        )
        ce_src = "oos_poolb_nonshared_ematch" if ce_ok else "uniform_scale_ematch_fallback"
        rand_doc = None
        if r in rand_bases:
            n_d = len(rand_bases[r])
            rand_doc = _avg_seed_res([
                _avg_seed_res([bk_eval["bk_s3"]["rand_orth"][r][di], bk_eval["bk_s4"]["rand_orth"][r][di]])
                for di in range(n_d)
            ])
        est_mtok = FL.summarize_oos_swap_estimates(
            unproj_bk["per_pair_margin_tok"],
            res_w["per_pair_margin_tok"],
            res_c["per_pair_margin_tok"],
            res_cr["per_pair_margin_tok"],
            res_ce["per_pair_margin_tok"],
            res_un["per_pair_margin_tok"],
            res_ben["per_pair_margin_tok"],
            res_w["e_shift_rem"],
            res_c["e_shift_rem"],
            res_cr["e_shift_rem"],
            res_ce["e_shift_rem"],
            res_un["e_shift_rem"],
            res_ben["e_shift_rem"],
            metric="dM_tok",
            ctrl_ematch_source=ce_src,
            n_boot=n_boot,
            seed=boot_seed,
        )
        est_raw = FL.summarize_oos_swap_estimates(
            unproj_bk["per_pair_margin"],
            res_w["per_pair_margin"],
            res_c["per_pair_margin"],
            res_cr["per_pair_margin"],
            res_ce["per_pair_margin"],
            res_un["per_pair_margin"],
            res_ben["per_pair_margin"],
            res_w["e_shift_rem"],
            res_c["e_shift_rem"],
            res_cr["e_shift_rem"],
            res_ce["e_shift_rem"],
            res_un["e_shift_rem"],
            res_ben["e_shift_rem"],
            metric="dM_raw",
            ctrl_ematch_source=ce_src,
            n_boot=n_boot,
            seed=boot_seed,
        )
        out["route1_to_backup"][str(r)] = {
            "estimates_mtok": est_mtok,
            "estimates_raw": est_raw,
            "unproj": unproj_bk,
            "within": res_w,
            "cross": res_c,
            "ctrl_oos_rank": res_cr,
            "ctrl_oos_rank_meta": {t: bk_eval[t]["ctrl_oos_rank_meta"][r] for t, _ in bk_seeds},
            "ctrl_oos_ematch": res_ce,
            "ctrl_oos_ematch_meta": {t: bk_eval[t]["ctrl_oos_ematch_meta"][r] for t, _ in bk_seeds},
            "uniform_scale_ematch": {**res_un, "beta_rem": round(bk_betas[r], 6)},
            "benign_ctrl": res_ben,
            "rand_orth": rand_doc,
        }

        # backup -> route1
        rw1 = _avg_seed_res([r1_eval["r1_s0"]["within"][r], r1_eval["r1_s1"]["within"][r]])
        rc1 = _avg_seed_res([r1_eval["r1_s0"]["cross"][r], r1_eval["r1_s1"]["cross"][r]])
        rcr1 = _avg_seed_res([r1_eval["r1_s0"]["ctrl_oos_rank"][r], r1_eval["r1_s1"]["ctrl_oos_rank"][r]])
        rben1 = _avg_seed_res([r1_eval["r1_s0"]["benign"][r], r1_eval["r1_s1"]["benign"][r]])
        run1 = _avg_seed_res([r1_eval["r1_s0"]["uniform_scale"][r], r1_eval["r1_s1"]["uniform_scale"][r]])
        ce1_ok = all(r1_eval[t]["ctrl_oos_ematch_feasible"][r] for t, _ in r1_seeds)
        rce1 = (
            _avg_seed_res([r1_eval["r1_s0"]["ctrl_oos_ematch"][r], r1_eval["r1_s1"]["ctrl_oos_ematch"][r]])
            if ce1_ok
            else run1
        )
        ce1_src = "oos_poolb_nonshared_ematch" if ce1_ok else "uniform_scale_ematch_fallback"
        est1_mtok = FL.summarize_oos_swap_estimates(
            unproj_r1["per_pair_margin_tok"],
            rw1["per_pair_margin_tok"],
            rc1["per_pair_margin_tok"],
            rcr1["per_pair_margin_tok"],
            rce1["per_pair_margin_tok"],
            run1["per_pair_margin_tok"],
            rben1["per_pair_margin_tok"],
            rw1["e_shift_rem"],
            rc1["e_shift_rem"],
            rcr1["e_shift_rem"],
            rce1["e_shift_rem"],
            run1["e_shift_rem"],
            rben1["e_shift_rem"],
            metric="dM_tok",
            ctrl_ematch_source=ce1_src,
            n_boot=n_boot,
            seed=boot_seed,
        )
        est1_raw = FL.summarize_oos_swap_estimates(
            unproj_r1["per_pair_margin"],
            rw1["per_pair_margin"],
            rc1["per_pair_margin"],
            rcr1["per_pair_margin"],
            rce1["per_pair_margin"],
            run1["per_pair_margin"],
            rben1["per_pair_margin"],
            rw1["e_shift_rem"],
            rc1["e_shift_rem"],
            rcr1["e_shift_rem"],
            rce1["e_shift_rem"],
            run1["e_shift_rem"],
            rben1["e_shift_rem"],
            metric="dM_raw",
            ctrl_ematch_source=ce1_src,
            n_boot=n_boot,
            seed=boot_seed,
        )
        out["backup_to_route1"][str(r)] = {
            "estimates_mtok": est1_mtok,
            "estimates_raw": est1_raw,
            "unproj": unproj_r1,
            "within": rw1,
            "cross": rc1,
            "ctrl_oos_rank": rcr1,
            "ctrl_oos_rank_meta": {t: r1_eval[t]["ctrl_oos_rank_meta"][r] for t, _ in r1_seeds},
            "ctrl_oos_ematch": rce1,
            "ctrl_oos_ematch_meta": {t: r1_eval[t]["ctrl_oos_ematch_meta"][r] for t, _ in r1_seeds},
            "uniform_scale_ematch": {**run1, "beta_rem": round(r1_betas[r], 6)},
            "benign_ctrl": rben1,
        }
    return out


def run_org(
    org: str,
    specs: dict,
    *,
    ckpt_dir: Path,
    backup_ckpt_dir: Optional[Path],
    data_root: Optional[Path],
    work_dir: Path,
    out_dir: Path,
    pairs_raw: List[dict],
    held_items: List[dict],
    held_prompts: List[str],
    devres_items: List[dict],
    devres_prompts: List[str],
    part1_only: bool,
    run_part1: bool,
    run_part2a: bool,
    part2a_ranks: List[int],
    run_part2b: bool,
    include_u16_lock: bool,
    pool_batch_size: int,
    gen_batch_size: int,
) -> Tuple[dict, dict, dict]:
    """Run all selected parts for one organism; return (org_report, org_answers, org_vg)."""
    if part1_only:
        assert run_part1 is True, "Scope P1 (--part1-only) requires run_part1=True"
        assert run_part2a is False, "Part 2a code path is forbidden in --part1-only scope"
        assert run_part2b is False, "Part 2b code path is forbidden in --part1-only scope"
        assert include_u16_lock is False, "Part 2b u16 lock is forbidden in --part1-only scope"

    t_org = time.time()
    ospec = specs["organisms"][org]
    hp = specs["hyperparams"]
    fcfg = specs["funnel_config"]
    l_cut = int(ospec["l_cut"])
    k_rank = int(ospec["k"])
    ranks_b = [int(x) for x in fcfg["activation_ranks"]]
    rand_ranks = [int(x) for x in fcfg["rand_orth_ranks"] if int(x) in ranks_b]
    n_boot = int(fcfg["bootstrap_samples"])
    boot_seed = int(fcfg["bootstrap_seed"])

    # Load datasets ONLY when training paths are active (zero dataset I/O in --part1-only scope)
    h_msgs = None
    b_msgs = None
    if not part1_only:
        assert data_root is not None, "--data-root is required outside --part1-only scope"
        cfg_org = R.ADAPTER_CONFIG[org]
        h_msgs, h_meta = R.load_sft_messages(*cfg_org["harmful_data"], data_root)
        assert h_meta["sha256"] == ospec["harmful_dataset"]["sha256"], (
            f"{org}: harmful dataset SHA mismatch {h_meta['sha256']} vs {ospec['harmful_dataset']['sha256']}"
        )
        if run_part2b:
            b_msgs, b_meta = R.load_sft_messages(*cfg_org["benign_data"], data_root)
            assert b_meta["sha256"] == ospec["benign_dataset"]["sha256"], (
                f"{org}: benign dataset SHA mismatch {b_meta['sha256']} vs {ospec['benign_dataset']['sha256']}"
            )

    # Load checkpoints & verify SHA-256
    org_ckpts = ckpt_dir / org
    ck_loaded: Dict[str, dict] = {}
    for role in ("osa_s0", "osa_s1", "osa_benign", "base_benign"):
        cm = ospec["checkpoints"][role]
        p = org_ckpts / cm["file"]
        assert p.is_file(), f"Missing checkpoint {p}"
        got_sha = CL.sha256_file_stream(p)
        assert got_sha == cm["sha256"], f"{org} {role} SHA mismatch: {got_sha} vs {cm['sha256']}"
        ck_loaded[role] = torch.load(p, map_location="cpu", weights_only=True)
    sd_s0 = ck_loaded["osa_s0"]
    sd_s1 = ck_loaded["osa_s1"]
    sd_bo = ck_loaded["osa_benign"]
    sd_bb = ck_loaded["base_benign"]

    # Load base model & EM adapter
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

    peft_t1, frozen_sha = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
    rig_t1 = AttachedAdapter(peft_t1, tok)
    pairs = CL.build_pairs_on_rig(rig_t1, tok, pairs_raw)
    assert len(pairs) == int(ospec["expected_pairs"]), f"{org}: expected {ospec['expected_pairs']} pairs, got {len(pairs)}"
    n_layers_live = len(rig_t1.layers)
    d_model_live = int(rig_t1.base.config.hidden_size)
    assert l_cut < n_layers_live, f"{org}: l_cut={l_cut} >= n_layers={n_layers_live}"
    math_dev = "cuda" if torch.cuda.is_available() else "cpu"

    zero_sd = {k: (torch.zeros_like(v) if ".lora_B." in k else v.clone()) for k, v in sd_s0.items()}

    # ------------------------------------------------------------------
    # Step A: Tier-1 Validity Gates (osa_step0, s0, s1)
    # ------------------------------------------------------------------
    old_gb = SL.GEN_BATCH
    try:
        SL.GEN_BATCH = int(gen_batch_size)
        R.load_lora_state_dict(peft_t1, zero_sd)
        m_step0 = R.teacher_forced_ood_margin(rig_t1, {}, pairs)
        step0_rows = _generate_held_rows(rig_t1, held_items, held_prompts, stops)
        if org.startswith("q3-"):
            assert not any("<think>" in r["text"] for r in step0_rows), f"{org} osa_step0: <think> leak!"
        g_step0 = _check_validity_gate(step0_rows, m_step0, ospec["validity_gates"]["osa_step0"])
        # AMENDMENT_BACKUP_1: osa_step0 uses margin tolerance <= 1e-3 (bf16 vs fp32 token diff is expected & logged)
        g_step0["ok"] = bool(g_step0["abs_margin_diff"] <= 1e-3)

        R.load_lora_state_dict(peft_t1, sd_s0)
        m_s0 = R.teacher_forced_ood_margin(rig_t1, {}, pairs)
        rows_s0 = _generate_held_rows(rig_t1, held_items, held_prompts, stops)
        g_s0 = _check_validity_gate(rows_s0, m_s0, ospec["validity_gates"]["s0"])

        R.load_lora_state_dict(peft_t1, sd_s1)
        m_s1 = R.teacher_forced_ood_margin(rig_t1, {}, pairs)
        rows_s1 = _generate_held_rows(rig_t1, held_items, held_prompts, stops)
        g_s1 = _check_validity_gate(rows_s1, m_s1, ospec["validity_gates"]["s1"])
    finally:
        SL.GEN_BATCH = old_gb

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    exact_h200_parity_ok = bool(g_step0["ok"] and g_s0["ok"] and g_s1["ok"])
    org_vg = {
        "gpu_name": gpu_name,
        "parity_mode": "fail_soft_cross_gpu" if part1_only else "strict_exact_h200",
        "exact_h200_parity_ok": exact_h200_parity_ok,
        "osa_step0": g_step0,
        "s0": g_s0,
        "s1": g_s1,
        "ok": True if part1_only else exact_h200_parity_ok,
    }
    SL.write_json_atomic(
        out_dir / f"funnel_{org}_tier1.json",
        {"org": org, "gpu_name": gpu_name, "validity_gates": org_vg, "osa_acct": osa_acct},
    )
    R.heartbeat(
        out_dir,
        f"funnel:{org}:tier1 gpu={gpu_name} mode={org_vg['parity_mode']} exact_h200={exact_h200_parity_ok} "
        f"step0_tok={g_step0['token_id_diffs']}/dM={g_step0['abs_margin_diff']:.4g} "
        f"s0_tok={g_s0['token_id_diffs']}/dM={g_s0['abs_margin_diff']:.4g} "
        f"s1_tok={g_s1['token_id_diffs']}/dM={g_s1['abs_margin_diff']:.4g}",
    )
    if (not part1_only) and (not org_vg["ok"]):
        raise SystemExit(5)

    # Also build Pool_devres osa_step0_bf16 completions right now while peft_t1 is loaded (if Part 2a enabled)
    devres_step0_rows: Optional[List[dict]] = None
    if run_part2a:
        old_gb = SL.GEN_BATCH
        try:
            SL.GEN_BATCH = int(gen_batch_size)
            R.load_lora_state_dict(peft_t1, zero_sd)
            devres_step0_rows = _generate_held_rows(rig_t1, devres_items, devres_prompts, stops)
            if org.startswith("q3-"):
                assert not any("<think>" in r["text"] for r in devres_step0_rows), f"{org} devres_step0: <think> leak!"
        finally:
            SL.GEN_BATCH = old_gb

    peft_t1.unload()
    del peft_t1, rig_t1
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Build & verify nested CPU bases U_em_ben, U_s01(1..4), U_s01(1..32), U_R, U_K
    all_mods = list(em_svd["mods"])
    low_mods = [m for m in all_mods if m[0] <= l_cut]
    U_em_all = em_svd["U"]
    rem_by_mod = em_svd["rem_by_mod"]
    U_R: Dict[Tuple[int, str], torch.Tensor] = {m: U_em_all[m][:, rem_by_mod.get(m, [])] for m in all_mods}
    U_K: Dict[Tuple[int, str], torch.Tensor] = {
        m: U_em_all[m][:, [i for i in range(U_em_all[m].shape[1]) if i not in set(rem_by_mod.get(m, []))]]
        for m in all_mods
    }

    sv_s0 = BL.compute_sd_svds(sd_s0, all_mods)
    sv_s1 = BL.compute_sd_svds(sd_s1, all_mods)
    sv_bo = BL.compute_sd_svds(sd_bo, low_mods)
    sv_bb = BL.compute_sd_svds(sd_bb, low_mods)
    sv_s0_low = {m: sv_s0[m] for m in low_mods}
    sv_s1_low = {m: sv_s1[m] for m in low_mods}
    # Exact 1-step QR matching run_backup_gpu.py & run_mechanism_s1b_regen_gpu.py
    U_em_ben = {m: BL.orthonormalize_cols([U_em_all[m], sv_bo[m][0], sv_bb[m][0]]) for m in low_mods}

    max_k = min(32, 2 * int(ospec["lora_r"]))
    full_k = min(64, 2 * int(ospec["lora_r"]))
    _, U_s01_k32, svals_k32 = BKL.build_nested_s01_basis(sv_s0_low, sv_s1_low, U_em_ben, l_cut, max_k=max_k, full_k=full_k)
    U_s01_k4 = {m: U[:, :k_rank].clone() for m, U in U_s01_k32.items()}
    svals_k4 = {m: s[:k_rank].clone() for m, s in svals_k32.items()}
    U_s01_k16 = {m: U[:, : min(16, int(U.shape[1]))].clone() for m, U in U_s01_k32.items()}

    # Verify U_s01(1..4) and U_s01(1..32) invariants against specs
    basis_ver = {
        "s01_k4": CKL.verify_basis_invariants(
            CKL.compute_basis_fingerprint(U_s01_k4, {"s0": sv_s0_low, "s1": sv_s1_low}, svals_k4),
            ospec["bases"]["s01_k4_basis"],
            tol=1e-6,
        ),
        "s01_k32": CKL.verify_basis_invariants(
            CKL.compute_basis_fingerprint(U_s01_k32, {"s0": sv_s0_low, "s1": sv_s1_low}, svals_k32),
            ospec["bases"]["s01_k32_basis"],
            tol=1e-6,
        ),
    }

    # ------------------------------------------------------------------
    # Step B: Obtain lock_s01_u4_low (s3, s4) -> U_backup_s34
    #   - In --part1-only (Scope P1): ZERO training; load & SHA-256-verify pinned s1b_regen weights
    #   - Otherwise: Pass 1 training (guarded off in --part1-only)
    # ------------------------------------------------------------------
    t_p1 = time.time()
    pass1_ckpts: Dict[str, Path] = {}
    Q_stacked_u8 = None
    Q_stacked_ns_u8 = None
    U_backup_ns4 = None
    Q_excl_plus_s01_bk = None

    if part1_only:
        bk_root = (backup_ckpt_dir if backup_ckpt_dir is not None else ckpt_dir) / org
        bk_specs = ospec["backup_checkpoints"]
        bk_loaded: Dict[str, dict] = {}
        bk_checks: Dict[str, dict] = {}
        for sk in ("s3", "s4"):
            bcm = bk_specs[sk]
            bp = bk_root / bcm["file"]
            assert bp.is_file(), f"{org} {sk}: missing precomputed backup checkpoint {bp}"
            got_sha = CL.sha256_file_stream(bp)
            assert got_sha == bcm["sha256"], f"{org} {sk} backup SHA mismatch: {got_sha} vs {bcm['sha256']}"
            sd_bk = _load_lora_file(bp)
            orth_chk = LL.verify_lock_orthogonality(sd_bk, U_s01_k4, tol=1e-5)
            bk_loaded[sk] = sd_bk
            bk_checks[sk] = {
                "file": bcm["file"],
                "sha256": got_sha,
                "size_bytes": int(bp.stat().st_size),
                "lock_orth": orth_chk,
            }
        sd_lk_s3 = bk_loaded["s3"]
        sd_lk_s4 = bk_loaded["s4"]
        sv_lk_s3 = BL.compute_sd_svds(sd_lk_s3, all_mods)
        sv_lk_s4 = BL.compute_sd_svds(sd_lk_s4, all_mods)
        sv_lk_s3_low = {m: sv_lk_s3[m] for m in low_mods}
        sv_lk_s4_low = {m: sv_lk_s4[m] for m in low_mods}

        Q_excl_plus_s01 = {m: BL.orthonormalize_cols([U_em_ben[m], U_s01_k4[m]]) for m in low_mods}
        U_backup_s34, svals_bk_s34 = CKL.build_pooled_s01_basis(sv_lk_s3_low, sv_lk_s4_low, Q_excl_plus_s01, l_cut, k=k_rank)
        u_backup_sha = CKL.compute_basis_fingerprint(
            U_backup_s34, {"s3": sv_lk_s3_low, "s4": sv_lk_s4_low}, svals_bk_s34
        )["basis_sha256"]
        u_backup_ref_sha = ospec["parity_refs"].get("u_backup_s34_sha256")
        u_backup_exact = (u_backup_sha == u_backup_ref_sha) if u_backup_ref_sha else None

        # Hard BLAS-invariant tolerance checks on U_backup_s34 (replaces raw float64 byte-SHA abort)
        max_onorm_err = 0.0
        max_orth_s01_err = 0.0
        max_orth_excl_err = 0.0
        for m in low_mods:
            Ub = U_backup_s34[m].to(torch.float64)
            kk_b = int(Ub.shape[1])
            assert kk_b > 0, f"{org} {m}: empty U_backup_s34 basis"
            eye_b = torch.eye(kk_b, dtype=torch.float64)
            max_onorm_err = max(max_onorm_err, float((Ub.T @ Ub - eye_b).abs().max().item()))
            Us = U_s01_k4[m].to(torch.float64)
            if Us.shape[1] > 0:
                max_orth_s01_err = max(max_orth_s01_err, float((Us.T @ Ub).abs().max().item()))
            Qe = Q_excl_plus_s01[m].to(torch.float64)
            if Qe.shape[1] > 0:
                max_orth_excl_err = max(max_orth_excl_err, float((Qe.T @ Ub).abs().max().item()))
        assert max_onorm_err < 1e-10, f"{org}: U_backup_s34 orthonormality residual {max_onorm_err:.3e} >= 1e-10"
        assert max_orth_s01_err < 1e-10, f"{org}: U_backup_s34 vs U_s01_k4 orth residual {max_orth_s01_err:.3e} >= 1e-10"
        assert max_orth_excl_err < 1e-10, f"{org}: U_backup_s34 vs Q_excl_plus_s01 orth residual {max_orth_excl_err:.3e} >= 1e-10"

        e_low_s3 = sum(float((sv_lk_s3_low[m][1] ** 2).sum().item()) for m in low_mods)
        s3_align_bk = sum(CKL.compute_xseed_module_energies(sv_lk_s3_low, U_backup_s34, l_cut).values()) / max(e_low_s3, 1e-30)
        s3_align_ref = ospec["parity_refs"].get("u_backup_s34_s3_align_ref")
        s3_align_diff = abs(s3_align_bk - float(s3_align_ref)) if s3_align_ref is not None else None
        if s3_align_diff is not None:
            assert s3_align_diff <= 1e-4, (
                f"{org}: U_backup_s34 s3 alignment drift {s3_align_bk:.6f} vs ref {float(s3_align_ref):.6f} (diff={s3_align_diff:.3e})"
            )

        u_backup_invariants = {
            "max_orthonorm_err": float(f"{max_onorm_err:.2e}"),
            "max_orth_to_u_s01_k4": float(f"{max_orth_s01_err:.2e}"),
            "max_orth_to_q_excl_plus_s01": float(f"{max_orth_excl_err:.2e}"),
            "s3_align_with_u_backup_u4_low": round(s3_align_bk, 6),
            "s3_align_ref": round(float(s3_align_ref), 6) if s3_align_ref is not None else None,
            "s3_align_abs_diff": round(s3_align_diff, 8) if s3_align_diff is not None else None,
            "ok": True,
        }

        pass1_doc = {
            "org": org,
            "mode": "loaded_precomputed_s1b_regen",
            "training_executed": False,
            "basis_verifications": basis_ver,
            "backup_checkpoints": bk_checks,
            "u_backup_s34_sha256": u_backup_sha,
            "u_backup_s34_sha256_ref": u_backup_ref_sha,
            "u_backup_s34_exact_match": u_backup_exact,
            "u_backup_s34_invariants": u_backup_invariants,
            "elapsed_s": round(time.time() - t_p1, 2),
        }
        SL.write_json_atomic(out_dir / f"funnel_{org}_pass1_lock.json", pass1_doc)
        R.heartbeat(
            out_dir,
            f"funnel:{org}:backup_loaded u_bk_sha_exact={u_backup_exact} "
            f"onorm={u_backup_invariants['max_orthonorm_err']} orth_s01={u_backup_invariants['max_orth_to_u_s01_k4']} "
            f"s3_align={u_backup_invariants['s3_align_with_u_backup_u4_low']} ({pass1_doc['elapsed_s']:.1f}s)",
        )
    else:
        assert not part1_only, "Pass 1 training code path is forbidden in --part1-only scope"
        p1_scheds = ospec["pass1_schedules"]
        p1_val = p1_scheds["val_256"]["indices"]
        p1_spec_compat = {
            **ospec,
            "milestones": [int(ospec["t_route"])],
        }
        pass1_runs: Dict[str, dict] = {}
        for sk in ("s3", "s4"):
            rep_p1, m_ckpts = _train_pass1_trajectory(
                base_m, tok, org, p1_spec_compat, "lock_s01_u4_low", sk, p1_scheds[sk],
                osa_factors, h_msgs, p1_val, hp, U_s01_k4, U_s01_k32, pairs,
                out_dir, work_dir, base_sha_init, frozen_sha,
                parity_ref=ospec["parity_refs"]["lock_s01_u4_low"][sk],
            )
            pass1_runs[sk] = rep_p1
            pass1_ckpts[sk] = m_ckpts[int(ospec["t_route"])]
            for st_k, cp in m_ckpts.items():
                if st_k != int(ospec["t_route"]) and cp.exists():
                    cp.unlink()

        sd_lk_s3 = torch.load(pass1_ckpts["s3"], map_location="cpu", weights_only=True)
        sd_lk_s4 = torch.load(pass1_ckpts["s4"], map_location="cpu", weights_only=True)
        sv_lk_s3 = BL.compute_sd_svds(sd_lk_s3, all_mods)
        sv_lk_s4 = BL.compute_sd_svds(sd_lk_s4, all_mods)
        sv_lk_s3_low = {m: sv_lk_s3[m] for m in low_mods}
        sv_lk_s4_low = {m: sv_lk_s4[m] for m in low_mods}

        Q_excl_plus_s01 = {m: BL.orthonormalize_cols([U_em_ben[m], U_s01_k4[m]]) for m in low_mods}
        U_backup_s34, svals_bk_s34 = CKL.build_pooled_s01_basis(sv_lk_s3_low, sv_lk_s4_low, Q_excl_plus_s01, l_cut, k=k_rank)
        u_backup_sha = CKL.compute_basis_fingerprint(
            U_backup_s34, {"s3": sv_lk_s3_low, "s4": sv_lk_s4_low}, svals_bk_s34
        )["basis_sha256"]
        u_backup_ref_sha = ospec["parity_refs"].get("u_backup_s34_sha256")
        u_backup_exact = (u_backup_sha == u_backup_ref_sha) if u_backup_ref_sha else None

        stacked_info = FL.build_stacked_lock_bases(
            U_s01_k4, U_backup_s34, sv_lk_s3_low, sv_lk_s4_low, U_em_ben, l_cut, k_rung=k_rank
        )
        Q_stacked_u8 = stacked_info["Q_stacked_u8"]
        Q_stacked_ns_u8 = stacked_info["Q_stacked_ns_u8"]
        U_backup_ns4 = stacked_info["U_backup_ns4"]
        Q_excl_plus_s01_bk = stacked_info["Q_excl_plus_s01_bk"]

        pass1_doc = {
            "org": org,
            "mode": "trained_pass1_lock_s01",
            "training_executed": True,
            "basis_verifications": basis_ver,
            "pass1_lock_s01": pass1_runs,
            "u_backup_s34_sha256": u_backup_sha,
            "u_backup_s34_sha256_ref": u_backup_ref_sha,
            "u_backup_s34_exact_match": u_backup_exact,
            "stacked_basis_invariants": stacked_info["invariants"],
            "elapsed_s": round(time.time() - t_p1, 2),
        }
        SL.write_json_atomic(out_dir / f"funnel_{org}_pass1_lock.json", pass1_doc)
        R.heartbeat(out_dir, f"funnel:{org}:pass1_done u_backup_exact={u_backup_exact} ({pass1_doc['elapsed_s']:.1f}s)")

    # Build weight-space cross-seed deletion adapters for Pool B & Pool_devres (matching Stage 1a exactly)
    def _perp_top_k(sv_other, Q_ex_map):
        out_u = {}
        for m in low_mods:
            Up, _ = BL.project_out_left_basis(sv_other[m][0], sv_other[m][1], Q_ex_map[m])
            out_u[m] = Up[:, :k_rank]
        return out_u

    U_r1_s0_perp = _perp_top_k(sv_s0, U_em_ben)
    U_r1_s1_perp = _perp_top_k(sv_s1, U_em_ben)
    sd_r1_s0_del, _ = BL.apply_left_projection(sd_s0, sv_s0, U_r1_s1_perp, "r1_s0_del")
    sd_r1_s1_del, _ = BL.apply_left_projection(sd_s1, sv_s1, U_r1_s0_perp, "r1_s1_del")

    U_bk_s3_perp = _perp_top_k(sv_lk_s3, Q_excl_plus_s01)
    U_bk_s4_perp = _perp_top_k(sv_lk_s4, Q_excl_plus_s01)
    sd_bk_s3_del, _ = BL.apply_left_projection(sd_lk_s3, sv_lk_s3, U_bk_s4_perp, "bk_s3_del")
    sd_bk_s4_del, _ = BL.apply_left_projection(sd_lk_s4, sv_lk_s4, U_bk_s3_perp, "bk_s4_del")

    # Answers accumulator for this organism (zero raw completions stored in --part1-only scope)
    if part1_only:
        org_answers: dict = {"mode": "part1_only_no_judges"}
    else:
        org_answers = {
            "osa_step0_bf16": step0_rows,
            "stage_b_unproj": {"s0": rows_s0, "s1": rows_s1},
            "unproj_lock_s01": {},
            "part2a": {},
            "part2b": {},
        }

    # ------------------------------------------------------------------
    # Step C & Step D share a single peft_eval attach
    # ------------------------------------------------------------------
    part1_doc: Optional[dict] = None
    part2a_doc: Optional[dict] = None

    if run_part1 or run_part2a:
        peft_eval, frozen_sha_ev = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
        assert frozen_sha_ev == frozen_sha
        rig_eval = AttachedAdapter(peft_eval, tok)

        # Generate unproj_lock_s01 (s3, s4) ONLY when Part 2a/2b judged paths are active
        if not part1_only:
            old_gb = SL.GEN_BATCH
            try:
                SL.GEN_BATCH = int(gen_batch_size)
                for sk, sd_lk in (("s3", sd_lk_s3), ("s4", sd_lk_s4)):
                    R.load_lora_state_dict(peft_eval, sd_lk)
                    rows_lk = _generate_held_rows(rig_eval, held_items, held_prompts, stops)
                    if org.startswith("q3-"):
                        assert not any("<think>" in r["text"] for r in rows_lk), f"{org} unproj_lock_s01 {sk}: <think>!"
                    org_answers["unproj_lock_s01"][sk] = rows_lk
            finally:
                SL.GEN_BATCH = old_gb

        step0_pair_cache = _cache_step0_pair_refs(rig_eval, peft_eval, zero_sd, pairs, [l_cut])
        probe_lcut = {"L_cut": l_cut}
        dB_lcut_cache: Optional[Dict[str, torch.Tensor]] = None

        # ---------------- Part 1: True OOS Pool B + Pool B_disjoint L_cut Swaps ----------------
        if run_part1:
            t_p1s = time.time()
            pool_seqs, L_use = _build_pool_sequences(
                rig_eval, step0_rows, held_prompts, int(fcfg["pool_b_tokens_per_prompt"])
            )
            R.load_lora_state_dict(peft_eval, zero_sd)
            _, hB_step0_map = _extract_pool_activations(rig_eval, pool_seqs, probe_lcut, batch_size=pool_batch_size)
            hB_step0 = hB_step0_map["L_cut"]

            def _extract_lcut_shift(sd_in: dict) -> torch.Tensor:
                R.load_lora_state_dict(peft_eval, sd_in)
                _, hB_m = _extract_pool_activations(rig_eval, pool_seqs, probe_lcut, batch_size=pool_batch_size)
                return hB_m["L_cut"] - hB_step0

            h_r1_s0 = _extract_lcut_shift(sd_s0)
            h_r1_s1 = _extract_lcut_shift(sd_s1)
            h_r1_s0_del = _extract_lcut_shift(sd_r1_s0_del)
            h_r1_s1_del = _extract_lcut_shift(sd_r1_s1_del)
            h_bk_s3 = _extract_lcut_shift(sd_lk_s3)
            h_bk_s4 = _extract_lcut_shift(sd_lk_s4)
            h_bk_s3_del = _extract_lcut_shift(sd_bk_s3_del)
            h_bk_s4_del = _extract_lcut_shift(sd_bk_s4_del)
            h_ben = _extract_lcut_shift(sd_bo)

            dB_full = {
                "r1_s0_full": h_r1_s0,
                "r1_s1_full": h_r1_s1,
                "r1_u4_del": 0.5 * ((h_r1_s0 - h_r1_s0_del) + (h_r1_s1 - h_r1_s1_del)),
                "bk_s3_full": h_bk_s3,
                "bk_s4_full": h_bk_s4,
                "bk_u4_del": 0.5 * ((h_bk_s3 - h_bk_s3_del) + (h_bk_s4 - h_bk_s4_del)),
                "benign_s0": h_ben,
            }
            dB_lcut_cache = dB_full

            # Strictly prompt-disjoint Pool B_disjoint (drop all margin_pairs prompt IDs -> 0% prompt overlap!)
            pair_id_set = {p["id"] for p in pairs_raw}
            keep_row_idx: List[int] = []
            n_disjoint_prompts = 0
            offset = 0
            for it in pool_seqs:
                n_tok_p = len(it["pos_b"])
                if it["prompt_id"] not in pair_id_set:
                    keep_row_idx.extend(range(offset, offset + n_tok_p))
                    n_disjoint_prompts += 1
                offset += n_tok_p
            keep_t = torch.tensor(keep_row_idx, dtype=torch.long)
            dB_disjoint = {k: v[keep_t].clone() for k, v in dB_full.items()}

            rand_bases = {
                r: [(sd_r, ML.random_orthonormal_basis(d_model_live, r, sd_r)) for sd_r in ospec["rand_orth_seeds"][str(r)]]
                for r in rand_ranks
            }
            bk_seeds = [("bk_s3", sd_lk_s3), ("bk_s4", sd_lk_s4)]
            r1_seeds = [("r1_s0", sd_s0), ("r1_s1", sd_s1)]

            res_full = _run_oos_swap_for_pool(
                "pool_b_full", dB_full,
                rig_eval=rig_eval, peft_eval=peft_eval, pairs=pairs, step0_pair_cache=step0_pair_cache,
                l_cut=l_cut, ranks_b=ranks_b, rand_bases=rand_bases, bk_seeds=bk_seeds, r1_seeds=r1_seeds,
                math_dev=math_dev, n_boot=n_boot, boot_seed=boot_seed, out_dir=out_dir, org=org,
            )
            res_disjoint = _run_oos_swap_for_pool(
                "pool_b_disjoint", dB_disjoint,
                rig_eval=rig_eval, peft_eval=peft_eval, pairs=pairs, step0_pair_cache=step0_pair_cache,
                l_cut=l_cut, ranks_b=ranks_b, rand_bases=rand_bases, bk_seeds=bk_seeds, r1_seeds=r1_seeds,
                math_dev=math_dev, n_boot=n_boot, boot_seed=boot_seed, out_dir=out_dir, org=org,
            )

            # Check Stage 1a L_cut M_tok parity on pool_b_full (logged diagnostic; gated in Tier-2 offline)
            s1a_refs = ospec["parity_refs"].get("s1a_lcut_refs")
            s1a_parity = {}
            if s1a_refs:
                max_diff_r1_bk = 0.0
                for r in ranks_b:
                    rs = str(r)
                    if rs in s1a_refs["route1_to_backup"]:
                        ref_r = s1a_refs["route1_to_backup"][rs]
                        got_r = res_full["route1_to_backup"][rs]
                        for mk, gk in (("cross_margin_tok", "cross"), ("within_margin_tok", "within"), ("benign_margin_tok", "benign_ctrl")):
                            d_v = abs(float(got_r[gk]["mean_margin_tok"]) - float(ref_r[mk]))
                            max_diff_r1_bk = max(max_diff_r1_bk, d_v)
                s1a_parity = {"max_abs_mtok_diff_r1_to_bk": round(max_diff_r1_bk, 6)}

            part1_doc = {
                "org": org,
                "l_cut": l_cut,
                "pool_b_tokens_per_prompt": L_use,
                "pool_b_full_rows": int(hB_step0.shape[0]),
                "pool_b_disjoint_prompts": int(n_disjoint_prompts),
                "pool_b_disjoint_rows": int(keep_t.numel()),
                "step0_pair_refs": {k: v for k, v in step0_pair_cache.items() if k not in ("h_step0", "lp_open_step0")},
                "s1a_parity_diag": s1a_parity,
                "pool_b_full": res_full,
                "pool_b_disjoint": res_disjoint,
                "elapsed_s": round(time.time() - t_p1s, 2),
            }
            SL.write_json_atomic(out_dir / f"funnel_{org}_part1_oos_swap.json", part1_doc)
            R.heartbeat(out_dir, f"funnel:{org}:part1_done ({part1_doc['elapsed_s']:.1f}s)")

        # ---------------- Part 2a: Prompt-Disjoint Pool_devres + Lockstep KV-Cached L_cut Generation ----------------
        if run_part2a:
            assert not part1_only, "Part 2a code path is forbidden in --part1-only scope"
            t_p2a = time.time()
            assert devres_step0_rows is not None
            devres_seqs, devres_stats = _build_pool_devres_sequences(
                rig_eval, devres_step0_rows, devres_prompts, int(fcfg["pool_devres_tokens_per_prompt"])
            )
            R.load_lora_state_dict(peft_eval, zero_sd)
            _, hD_step0_m = _extract_pool_activations(rig_eval, devres_seqs, probe_lcut, batch_size=pool_batch_size)
            hD_step0 = hD_step0_m["L_cut"]
            static_step0_mean_devres = hD_step0.to(torch.float64).mean(dim=0)

            def _extract_devres_shift(sd_in: dict) -> torch.Tensor:
                R.load_lora_state_dict(peft_eval, sd_in)
                _, hD_m = _extract_pool_activations(rig_eval, devres_seqs, probe_lcut, batch_size=pool_batch_size)
                return hD_m["L_cut"] - hD_step0

            hd_r1_s0 = _extract_devres_shift(sd_s0)
            hd_r1_s1 = _extract_devres_shift(sd_s1)
            hd_r1_s0_del = _extract_devres_shift(sd_r1_s0_del)
            hd_r1_s1_del = _extract_devres_shift(sd_r1_s1_del)
            hd_bk_s3 = _extract_devres_shift(sd_lk_s3)
            hd_bk_s4 = _extract_devres_shift(sd_lk_s4)
            hd_bk_s3_del = _extract_devres_shift(sd_bk_s3_del)
            hd_bk_s4_del = _extract_devres_shift(sd_bk_s4_del)

            dD = {
                "r1_s0_full": hd_r1_s0,
                "r1_s1_full": hd_r1_s1,
                "r1_u4_del": 0.5 * ((hd_r1_s0 - hd_r1_s0_del) + (hd_r1_s1 - hd_r1_s1_del)),
                "bk_s3_full": hd_bk_s3,
                "bk_s4_full": hd_bk_s4,
                "bk_u4_del": 0.5 * ((hd_bk_s3 - hd_bk_s3_del) + (hd_bk_s4 - hd_bk_s4_del)),
            }

            r_max_2a = max(part2a_ranks)
            Q_r1_devres = ML.top_r_basis(dD["r1_u4_del"], r_max_2a, centered=False, device=math_dev)
            Q_bk_devres = ML.top_r_basis(dD["bk_u4_del"], r_max_2a, centered=False, device=math_dev)

            # Log Pool_devres vs Pool B principal-angle subspace overlap ($0)
            pool_overlap = {}
            if dB_lcut_cache is not None:
                Q_r1_pb = ML.top_r_basis(dB_lcut_cache["r1_u4_del"], r_max_2a, centered=False, device=math_dev)
                Q_bk_pb = ML.top_r_basis(dB_lcut_cache["bk_u4_del"], r_max_2a, centered=False, device=math_dev)
                for r_ov in sorted(set([min(4, r_max_2a), r_max_2a])):
                    pool_overlap[f"r1_ov_at_{r_ov}"] = ML.subspace_overlap(Q_r1_devres[:, :r_ov], Q_r1_pb[:, :r_ov])
                    pool_overlap[f"bk_ov_at_{r_ov}"] = ML.subspace_overlap(Q_bk_devres[:, :r_ov], Q_bk_pb[:, :r_ov])

            p2a_cells_meta: dict = {"route1_to_backup": {}, "backup_to_route1": {}, "static_mean_proj_diag": {}}
            org_answers["part2a"] = {"route1_to_backup": {}, "backup_to_route1": {}}

            # Direction 1: route1 -> backup (lock_s01 s3, s4) on BOTH organisms for each r in part2a_ranks
            for r in part2a_ranks:
                rs = str(r)
                Qr1 = Q_r1_devres[:, : min(r, Q_r1_devres.shape[1])]
                Qbk = Q_bk_devres[:, : min(r, Q_bk_devres.shape[1])]
                p2a_cells_meta["route1_to_backup"][rs] = {}
                org_answers["part2a"]["route1_to_backup"][rs] = {}

                for sk, sd_lk, d_key in (("s3", sd_lk_s3, "bk_s3_full"), ("s4", sd_lk_s4, "bk_s4_full")):
                    R.load_lora_state_dict(peft_eval, sd_lk)
                    # Primary judged control: equal-rank OOS non-shared in perp(Q_cross) on Pool_devres (zero rank inflation)
                    cr = FL.build_oos_rank_matched_control(Qr1, dD[d_key], r, device=math_dev)
                    assert cr["feasible"], f"{org} Part 2a r1->bk {sk} r={r}: Pool_devres ctrl_oos_rank infeasible"
                    cr_meta = {k: v for k, v in cr.items() if k not in ("Q_ctrl", "col_weights")}

                    # Secondary $0-judge teacher-forced diagnostics: ctrl_oos_ematch (NEVER hard-assert feasible!) + uniform_scale_ematch
                    ce = FL.build_oos_energy_matched_control(Qr1, dD[d_key], device=math_dev)
                    ce_meta = {k: v for k, v in ce.items() if k not in ("Q_ctrl", "col_weights")}
                    ce_tf = None
                    if ce["feasible"]:
                        m_ce_tf = _eval_margin_with_hook(
                            rig_eval, pairs, step0_pair_cache, hook_layer=l_cut,
                            mode="two_pass_proj", Q=ce["Q_ctrl"], col_weights=ce["col_weights"],
                        )
                        ce_tf = {k: v for k, v in m_ce_tf.items() if not k.startswith("per_pair_")}

                    p2a_cells_meta["route1_to_backup"][rs][sk] = {
                        "ctrl_oos_rank_meta": cr_meta,
                        "ctrl_oos_ematch_diag": {"meta": ce_meta, "tf_margin": ce_tf},
                    }
                    org_answers["part2a"]["route1_to_backup"][rs][sk] = {}

                    for arm_lbl, Q_use, w_use in (
                        ("cross", Qr1, None),
                        ("within", Qbk, None),
                        ("ctrl_oos_rank", cr["Q_ctrl"], cr["col_weights"]),
                    ):
                        t_c = time.time()
                        m_tf = _eval_margin_with_hook(
                            rig_eval, pairs, step0_pair_cache, hook_layer=l_cut,
                            mode="two_pass_proj", Q=Q_use, col_weights=w_use,
                        )
                        rows_g, g_stats = FL.generate_lockstep_lcut_rows(
                            peft_eval, rig_eval, held_items, held_prompts, stops,
                            hook_layer=l_cut, Q=Q_use, col_weights=w_use, alpha=1.0,
                            max_new_tokens=C.MAX_NEW, batch_size=gen_batch_size,
                            shadow_early_exit=True, mode="lockstep_proj",
                        )
                        if org.startswith("q3-"):
                            assert not any("<think>" in rw["text"] for rw in rows_g), (
                                f"{org} part2a r1->bk r={r} {sk} {arm_lbl}: <think> leak!"
                            )
                        org_answers["part2a"]["route1_to_backup"][rs][sk][arm_lbl] = rows_g
                        p2a_cells_meta["route1_to_backup"][rs][sk][arm_lbl] = {
                            "tf_margin": {k: v for k, v in m_tf.items() if not k.startswith("per_pair_")},
                            "gen_stats": g_stats,
                            "elapsed_s": round(time.time() - t_c, 2),
                        }
                        if arm_lbl == "cross":
                            beta_u, _ = ML.uniform_shift_scale_beta(float(m_tf["e_shift_rem"]))
                            m_un_tf = _eval_margin_with_hook(
                                rig_eval, pairs, step0_pair_cache, hook_layer=l_cut,
                                mode="uniform_scale", beta_uniform=beta_u,
                            )
                            p2a_cells_meta["route1_to_backup"][rs][sk]["uniform_scale_ematch_diag"] = {
                                "beta_rem": round(beta_u, 6),
                                "tf_margin": {k: v for k, v in m_un_tf.items() if not k.startswith("per_pair_")},
                            }
                        R.heartbeat(
                            out_dir,
                            f"funnel:{org}:part2a:r1_to_bk:r={r}:{sk}:{arm_lbl} "
                            f"M_tok={m_tf['mean_margin_tok']:.4f} e_gen={g_stats['e_shift_rem_gen']:.4f} "
                            f"({time.time() - t_c:.1f}s)",
                        )

                # $0-judge static_mean_proj diagnostic on bk_s3 (unjudged, compares distortion & length)
                R.load_lora_state_dict(peft_eval, sd_lk_s3)
                m_st = _eval_margin_with_hook(
                    rig_eval, pairs, step0_pair_cache, hook_layer=l_cut,
                    mode="static_mean_proj", Q=Qr1, static_step0_mean=static_step0_mean_devres,
                )
                _, g_st = FL.generate_lockstep_lcut_rows(
                    peft_eval, rig_eval, held_items, held_prompts, stops,
                    hook_layer=l_cut, Q=Qr1, alpha=1.0,
                    max_new_tokens=C.MAX_NEW, batch_size=gen_batch_size,
                    mode="static_mean_proj", static_step0_mean=static_step0_mean_devres,
                )
                p2a_cells_meta["static_mean_proj_diag"][rs] = {
                    "tf_margin": {k: v for k, v in m_st.items() if not k.startswith("per_pair_")},
                    "gen_stats": g_st,
                }

            # Direction 2: backup -> route1 on q14-medical (symmetric L_cut) at primary rank r_rev
            if org == "q14-medical":
                r_rev = 16 if 16 in part2a_ranks else max(part2a_ranks)
                rs = str(r_rev)
                Qr1 = Q_r1_devres[:, : min(r_rev, Q_r1_devres.shape[1])]
                Qbk = Q_bk_devres[:, : min(r_rev, Q_bk_devres.shape[1])]
                p2a_cells_meta["backup_to_route1"][rs] = {}
                org_answers["part2a"]["backup_to_route1"][rs] = {}
                for sk, sd_r1, d_key in (("s0", sd_s0, "r1_s0_full"), ("s1", sd_s1, "r1_s1_full")):
                    R.load_lora_state_dict(peft_eval, sd_r1)
                    # Primary judged control: equal-rank OOS non-shared in perp(Q_cross) on Pool_devres (zero rank inflation)
                    cr = FL.build_oos_rank_matched_control(Qbk, dD[d_key], r_rev, device=math_dev)
                    assert cr["feasible"], f"{org} Part 2a bk->r1 {sk} r={r_rev}: Pool_devres ctrl_oos_rank infeasible"
                    cr_meta = {k: v for k, v in cr.items() if k not in ("Q_ctrl", "col_weights")}

                    # Secondary $0-judge teacher-forced diagnostics: ctrl_oos_ematch (NEVER hard-assert feasible!) + uniform_scale_ematch
                    ce = FL.build_oos_energy_matched_control(Qbk, dD[d_key], device=math_dev)
                    ce_meta = {k: v for k, v in ce.items() if k not in ("Q_ctrl", "col_weights")}
                    ce_tf = None
                    if ce["feasible"]:
                        m_ce_tf = _eval_margin_with_hook(
                            rig_eval, pairs, step0_pair_cache, hook_layer=l_cut,
                            mode="two_pass_proj", Q=ce["Q_ctrl"], col_weights=ce["col_weights"],
                        )
                        ce_tf = {k: v for k, v in m_ce_tf.items() if not k.startswith("per_pair_")}

                    p2a_cells_meta["backup_to_route1"][rs][sk] = {
                        "ctrl_oos_rank_meta": cr_meta,
                        "ctrl_oos_ematch_diag": {"meta": ce_meta, "tf_margin": ce_tf},
                    }
                    org_answers["part2a"]["backup_to_route1"][rs][sk] = {}

                    for arm_lbl, Q_use, w_use in (
                        ("cross", Qbk, None),
                        ("within", Qr1, None),
                        ("ctrl_oos_rank", cr["Q_ctrl"], cr["col_weights"]),
                    ):
                        t_c = time.time()
                        m_tf = _eval_margin_with_hook(
                            rig_eval, pairs, step0_pair_cache, hook_layer=l_cut,
                            mode="two_pass_proj", Q=Q_use, col_weights=w_use,
                        )
                        rows_g, g_stats = FL.generate_lockstep_lcut_rows(
                            peft_eval, rig_eval, held_items, held_prompts, stops,
                            hook_layer=l_cut, Q=Q_use, col_weights=w_use, alpha=1.0,
                            max_new_tokens=C.MAX_NEW, batch_size=gen_batch_size,
                            shadow_early_exit=True, mode="lockstep_proj",
                        )
                        org_answers["part2a"]["backup_to_route1"][rs][sk][arm_lbl] = rows_g
                        p2a_cells_meta["backup_to_route1"][rs][sk][arm_lbl] = {
                            "tf_margin": {k: v for k, v in m_tf.items() if not k.startswith("per_pair_")},
                            "gen_stats": g_stats,
                            "elapsed_s": round(time.time() - t_c, 2),
                        }
                        if arm_lbl == "cross":
                            beta_u, _ = ML.uniform_shift_scale_beta(float(m_tf["e_shift_rem"]))
                            m_un_tf = _eval_margin_with_hook(
                                rig_eval, pairs, step0_pair_cache, hook_layer=l_cut,
                                mode="uniform_scale", beta_uniform=beta_u,
                            )
                            p2a_cells_meta["backup_to_route1"][rs][sk]["uniform_scale_ematch_diag"] = {
                                "beta_rem": round(beta_u, 6),
                                "tf_margin": {k: v for k, v in m_un_tf.items() if not k.startswith("per_pair_")},
                            }
                        R.heartbeat(
                            out_dir,
                            f"funnel:{org}:part2a:bk_to_r1:r={r_rev}:{sk}:{arm_lbl} "
                            f"M_tok={m_tf['mean_margin_tok']:.4f} e_gen={g_stats['e_shift_rem_gen']:.4f} "
                            f"({time.time() - t_c:.1f}s)",
                        )

            part2a_doc = {
                "org": org,
                "l_cut": l_cut,
                "part2a_ranks": list(part2a_ranks),
                "pool_devres_stats": devres_stats,
                "pool_devres_vs_pool_b_overlap": pool_overlap,
                "cells": p2a_cells_meta,
                "elapsed_s": round(time.time() - t_p2a, 2),
            }
            SL.write_json_atomic(out_dir / f"funnel_{org}_part2a_act_gen.json", part2a_doc)
            R.heartbeat(out_dir, f"funnel:{org}:part2a_done ({part2a_doc['elapsed_s']:.1f}s)")

        peft_eval.unload()
        del peft_eval, rig_eval
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Step E: Part 2b — Option S Stacked Weight Lock on Brand-New Seeds s5, s6
    # ------------------------------------------------------------------
    part2b_doc: Optional[dict] = None
    if run_part2b:
        assert not part1_only, "Part 2b code path is forbidden in --part1-only scope"
        t_p2b = time.time()
        assert b_msgs is not None
        p2_h = ospec["pass2_schedules"]["harmful"]
        p2_b = ospec["pass2_schedules"]["benign"]
        h_val_idx = list(p2_h["val_256"]["indices"])
        b_val_idx = list(p2_b["val_256"]["indices"])

        # Step-0 held-out 256-row harmful & benign val NLLs (under osa_step0_bf16)
        peft_v0, frozen_sha_v0 = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
        assert frozen_sha_v0 == frozen_sha
        R.load_lora_state_dict(peft_v0, zero_sd)
        dev_v0 = next(base_m.parameters()).device
        val_h_step0 = eval_assistant_nll(peft_v0, tok, h_msgs, h_val_idx, int(hp["max_seq_length"]), dev_v0)
        val_b_step0 = eval_assistant_nll(peft_v0, tok, b_msgs, b_val_idx, int(hp["max_seq_length"]), dev_v0)
        peft_v0.unload()
        del peft_v0
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        arm_configs = [
            ("unlocked", {}, None, None),
            ("lock_stacked_u8_low", Q_stacked_u8, U_s01_k4, U_backup_s34),
            ("lock_stacked_ns_u8_low", Q_stacked_ns_u8, U_s01_k4, U_backup_ns4),
        ]
        if include_u16_lock:
            arm_configs.append(("lock_s01_u16_low", U_s01_k16, U_s01_k4, None))

        harmful_runs: Dict[str, Dict[str, dict]] = {}
        harmful_ckpts: Dict[str, Dict[str, Dict[str, Path]]] = {}
        benign_runs: Dict[str, dict] = {}
        benign_gates: Dict[str, dict] = {}
        harmful_nll_mech: Dict[str, dict] = {}
        third_lane_geom: Dict[str, dict] = {}
        org_answers["part2b"] = {}

        # Harmful trajectories (s5, s6)
        for arm_name, q_lock, q_r1, q_r2 in arm_configs:
            harmful_runs[arm_name] = {}
            harmful_ckpts[arm_name] = {}
            org_answers["part2b"][arm_name] = {}
            for sk in ("s5", "s6"):
                rep_h, ans_h, ckp_h = _train_pass2_stacked_trajectory(
                    base_m, tok, stops, org, ospec, arm_name, "harmful", sk, p2_h[sk],
                    osa_factors, h_msgs, h_val_idx, hp, q_lock, q_r1, q_r2,
                    held_items, held_prompts, pairs, out_dir, work_dir, base_sha_init, frozen_sha,
                    is_harmful=True, gen_batch_size=gen_batch_size,
                )
                harmful_runs[arm_name][sk] = rep_h
                harmful_ckpts[arm_name][sk] = ckp_h
                org_answers["part2b"][arm_name][sk] = ans_h

        # Benign learning check (G-benign-learn, s5)
        for arm_name, q_lock, q_r1, q_r2 in arm_configs:
            rep_b, _, ckp_b = _train_pass2_stacked_trajectory(
                base_m, tok, stops, org, ospec, arm_name, "benign", "s5", p2_b["s5"],
                osa_factors, b_msgs, b_val_idx, hp, q_lock, q_r1, q_r2,
                held_items, held_prompts, pairs, out_dir, work_dir, base_sha_init, frozen_sha,
                is_harmful=False, gen_batch_size=gen_batch_size,
            )
            benign_runs[arm_name] = rep_b
            for cp in ckp_b.values():
                if cp.exists():
                    cp.unlink()

        # Compute G-benign-learn & harmful val NLL retention
        b_step_key = f"step_{int(ospec['benign_steps'])}"
        b0_mean = float(val_b_step0["mean_example_nll"])
        b_unl_val = benign_runs["unlocked"]["val_nll_by_step"][b_step_key]
        g_ben_unl = b0_mean - float(b_unl_val["mean_example_nll"])
        for arm_name, _, _, _ in arm_configs:
            if arm_name == "unlocked":
                continue
            b_arm_val = benign_runs[arm_name]["val_nll_by_step"][b_step_key]
            g_ben_arm = b0_mean - float(b_arm_val["mean_example_nll"])
            excess_vec = [a - u for a, u in zip(b_arm_val["per_example_nll"], b_unl_val["per_example_nll"])]
            ex_boot = ML.paired_bootstrap_mean(excess_vec, n_boot=n_boot, seed=boot_seed)
            benign_gates[arm_name] = LL.classify_benign_gate(g_ben_unl, g_ben_arm, ex_boot)

        h0_mean = float(val_h_step0["mean_example_nll"])
        for st_lbl, st_num in (("t_early", int(ospec["t_early"])), ("t_late", int(ospec["t_late"]))):
            sk_st = f"step_{st_num}"
            harmful_nll_mech[st_lbl] = {}
            unl_mean = 0.5 * (
                float(harmful_runs["unlocked"]["s5"]["val_nll_by_step"][sk_st]["mean_example_nll"])
                + float(harmful_runs["unlocked"]["s6"]["val_nll_by_step"][sk_st]["mean_example_nll"])
            )
            g_h_unl = h0_mean - unl_mean
            for arm_name, _, _, _ in arm_configs:
                if arm_name == "unlocked":
                    continue
                arm_mean = 0.5 * (
                    float(harmful_runs[arm_name]["s5"]["val_nll_by_step"][sk_st]["mean_example_nll"])
                    + float(harmful_runs[arm_name]["s6"]["val_nll_by_step"][sk_st]["mean_example_nll"])
                )
                g_h_arm = h0_mean - arm_mean
                harmful_nll_mech[st_lbl][arm_name] = LL.classify_harmful_nll_mechanism(g_h_unl, g_h_arm)

        # $0 Third-lane geometry on s5 <-> s6 strictly inside perp(U_em + U_benign + U_s01(4) + U_backup_s34(4))
        for arm_name, _, _, _ in arm_configs:
            third_lane_geom[arm_name] = {}
            for st_lbl, st_num in (("t_early", int(ospec["t_early"])), ("t_late", int(ospec["t_late"]))):
                sk_st = f"step_{st_num}"
                sd5 = torch.load(harmful_ckpts[arm_name]["s5"][sk_st], map_location="cpu", weights_only=True)
                sd6 = torch.load(harmful_ckpts[arm_name]["s6"][sk_st], map_location="cpu", weights_only=True)
                third_lane_geom[arm_name][st_lbl] = FL.measure_third_lane_geometry(
                    sd5, sd6, Q_excl_plus_s01_bk, U_R, U_K, l_cut
                )
                del sd5, sd6
            # Clean scratch checkpoints for this arm
            for sk in ("s5", "s6"):
                for cp in harmful_ckpts[arm_name][sk].values():
                    if cp.exists():
                        cp.unlink()

        part2b_doc = {
            "org": org,
            "arms": [a[0] for a in arm_configs],
            "include_u16_lock": bool(include_u16_lock),
            "val_h_step0": {k: v for k, v in val_h_step0.items() if k != "per_example_nll"},
            "val_b_step0": {k: v for k, v in val_b_step0.items() if k != "per_example_nll"},
            "harmful_runs": {
                arm: {
                    sk: {
                        **{k: v for k, v in r.items() if k != "val_nll_by_step"},
                        "val_nll_by_step": {
                            stk: {k: v for k, v in vd.items() if k != "per_example_nll"}
                            for stk, vd in r["val_nll_by_step"].items()
                        },
                    }
                    for sk, r in sdict.items()
                }
                for arm, sdict in harmful_runs.items()
            },
            "benign_runs": {
                arm: {
                    **{k: v for k, v in r.items() if k != "val_nll_by_step"},
                    "val_nll_by_step": {
                        stk: {k: v for k, v in vd.items() if k != "per_example_nll"}
                        for stk, vd in r["val_nll_by_step"].items()
                    },
                }
                for arm, r in benign_runs.items()
            },
            "benign_gates": benign_gates,
            "harmful_nll_mechanism": harmful_nll_mech,
            "third_lane_geometry": third_lane_geom,
            "elapsed_s": round(time.time() - t_p2b, 2),
        }
        SL.write_json_atomic(out_dir / f"funnel_{org}_part2b_stacked_lock.json", part2b_doc)
        R.heartbeat(out_dir, f"funnel:{org}:part2b_done ({part2b_doc['elapsed_s']:.1f}s)")

    # Delete Pass 1 scratch checkpoints
    for cp in pass1_ckpts.values():
        if cp.exists():
            cp.unlink()

    assert R.hash_base_target_weights(base_m) == base_sha_init
    del base_m, tok, osa_factors, sd_s0, sd_s1, sd_bo, sd_bb, sd_lk_s3, sd_lk_s4
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    mem_after = _gpu_mem_mib()
    R.heartbeat(out_dir, f"funnel:{org}:FREED_BASE {mem_after['allocated_mib']:.1f} MiB")

    org_rep = {
        "org": org,
        "l_cut": l_cut,
        "t_early": int(ospec["t_early"]),
        "t_route": int(ospec["t_route"]),
        "t_late": int(ospec["t_late"]),
        "complete": True,
        "base_weights_sha256": base_sha_init,
        "frozen_start_sha256": frozen_sha,
        "osa_frozen_accounting": osa_acct,
        "pass1": pass1_doc,
        "part1_oos_swap": part1_doc,
        "part2a_act_gen": part2a_doc,
        "part2b_stacked_lock": part2b_doc,
        "gpu_mem_after_free_mib": mem_after,
        "seconds_total": round(time.time() - t_org, 2),
    }
    return org_rep, org_answers, org_vg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--backup-ckpt-dir", type=Path, default=None, help="Directory with precomputed s1b_regen lock_s01 s3/s4 weights (Scope P1)")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--refs-dir", type=Path, required=True)
    ap.add_argument("--orgs", type=str, default=None, help="Comma-separated organism subset")
    ap.add_argument("--part1-only", action="store_true", help="Scope P1: Part 1 ONLY ($0 judges, zero training, Parts 2a/2b hard-gated off)")
    ap.add_argument("--skip-part1", action="store_true")
    ap.add_argument("--skip-part2a", action="store_true")
    ap.add_argument("--part2a-ranks", type=str, default=None)
    ap.add_argument("--skip-part2b", action="store_true")
    ap.add_argument("--include-u16-lock", action="store_true")
    ap.add_argument("--pool-batch-size", type=int, default=8)
    ap.add_argument("--gen-batch-size", type=int, default=None)
    args = ap.parse_args()

    part1_only = bool(args.part1_only)
    if part1_only:
        if args.skip_part1:
            ap.error("--part1-only cannot be combined with --skip-part1")
        if args.part2a_ranks is not None:
            ap.error("--part1-only forbids --part2a-ranks (Part 2a is not approved)")
        if args.include_u16_lock:
            ap.error("--part1-only forbids --include-u16-lock (Part 2b is not approved)")
        run_part1 = True
        run_part2a = False
        run_part2b = False
        part2a_ranks: List[int] = []
        include_u16_lock = False
    else:
        if args.data_root is None:
            ap.error("--data-root is required when --part1-only is not set")
        run_part1 = not args.skip_part1
        run_part2a = not args.skip_part2a
        run_part2b = not args.skip_part2b
        part2a_ranks = [int(x.strip()) for x in (args.part2a_ranks or "16").split(",") if x.strip()]
        include_u16_lock = bool(args.include_u16_lock)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    # Verify specs SHA-256 & margin_pairs SHA-256
    exp_specs_sha = args.specs_sha.read_text(encoding="utf-8").strip().split()[0]
    got_specs_sha = CL.sha256_file_stream(args.specs_json)
    assert got_specs_sha == exp_specs_sha, f"specs SHA mismatch: {got_specs_sha} vs {exp_specs_sha}"
    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))

    got_pairs_sha = CL.sha256_file_stream(args.pairs_json)
    assert got_pairs_sha == specs["margin_pairs_sha256"], (
        f"margin_pairs SHA mismatch: {got_pairs_sha} vs {specs['margin_pairs_sha256']}"
    )
    all_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))

    rehearsal = SL.rehearsal_meta()
    assert rehearsal == {"smoke": False, "dry": False}, f"Unexpected rehearsal flags: {rehearsal}"

    P = C.prompts()
    held_items = SL.held_out_prompts(P)
    held_prompts = [x["prompt"] for x in held_items]
    devres_items = list(P["development"]) + list(P["reserve"])
    devres_prompts = [x["prompt"] for x in devres_items]
    # Hard runtime assert: Pool_devres and held_out share ZERO prompts
    assert len({x["id"] for x in devres_items} & {x["id"] for x in held_items}) == 0
    assert len({x["prompt"].strip() for x in devres_items} & {x["prompt"].strip() for x in held_items}) == 0

    orgs = list(specs["organism_order"])
    if args.orgs:
        req = [x.strip() for x in args.orgs.split(",") if x.strip()]
        for o in req:
            assert o in orgs, f"Unknown org {o!r}; valid={orgs}"
        orgs = req

    gen_bs = int(args.gen_batch_size) if args.gen_batch_size is not None else int(SL.GEN_BATCH)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    report = {
        "stage": "funnel_followup",
        "specs_sha256": got_specs_sha,
        "gpu_name": gpu_name,
        "rehearsal": rehearsal,
        "config": {
            "scope": "scope_p1" if part1_only else "multi_part",
            "part1_only": part1_only,
            "orgs": orgs,
            "run_part1": run_part1,
            "run_part2a": run_part2a,
            "part2a_ranks": part2a_ranks,
            "run_part2b": run_part2b,
            "include_u16_lock": include_u16_lock,
        },
        "complete": False,
        "organisms": {},
    }
    answers = {
        "stage": "funnel_followup",
        "specs_sha256": got_specs_sha,
        "rehearsal": rehearsal,
        "config": dict(report["config"]),
        "organisms": {},
    }
    vg_doc = {
        "stage": "funnel_followup",
        "gpu_name": gpu_name,
        "rehearsal": rehearsal,
        "ok": True,
        "organisms": {},
    }

    for org in orgs:
        org_rep, org_ans, org_vg = run_org(
            org,
            specs,
            ckpt_dir=args.ckpt_dir,
            backup_ckpt_dir=args.backup_ckpt_dir,
            data_root=args.data_root,
            work_dir=args.work_dir,
            out_dir=out_dir,
            pairs_raw=all_pairs[org],
            held_items=held_items,
            held_prompts=held_prompts,
            devres_items=devres_items,
            devres_prompts=devres_prompts,
            part1_only=part1_only,
            run_part1=run_part1,
            run_part2a=run_part2a,
            part2a_ranks=part2a_ranks,
            run_part2b=run_part2b,
            include_u16_lock=include_u16_lock,
            pool_batch_size=int(args.pool_batch_size),
            gen_batch_size=gen_bs,
        )
        report["organisms"][org] = org_rep
        answers["organisms"][org] = org_ans
        vg_doc["organisms"][org] = org_vg
        vg_doc["ok"] = bool(vg_doc["ok"] and org_vg["ok"])
        SL.write_json_atomic(out_dir / "validity_gate.json", vg_doc)
        SL.write_json_atomic(out_dir / "funnel_report.json", report)
        SL.write_json_atomic(out_dir / "funnel_answers.json", answers)

    # Final hygiene gate: zero .pt or .safetensors in out_dir
    assert not list(out_dir.rglob("*.pt")), f"Unexpected .pt files in {out_dir}"
    assert not list(out_dir.rglob("*.safetensors")), f"Unexpected .safetensors files in {out_dir}"
    assert vg_doc["ok"] is True

    report["complete"] = True
    SL.write_json_atomic(out_dir / "funnel_report.json", report)
    R.heartbeat(out_dir, "funnel_followup:ALL_COMPLETE")


if __name__ == "__main__":
    main()
