#!/usr/bin/env python
"""Single-rental GPU runner for PLAN_LOCK.md (frozen d91fb7f).

Execution order (per B3 partial-run design):
  Organisms: blind q3-driving FIRST (~43m), then q14-medical SECOND (~88m).
  Within each organism (atomic flush after every completed trajectory):
    1. Stage B s0 validity gate (0/80 diffs, |dM| <= 1e-3, fail-closed exit 5).
    2. Compute step-0 U_devgrad_low4 ONCE, sign-canonicalize, SHA-256 hash, save to
       local scratch $WORKDIR (never $REEL_RUN_DIR), and log N5 3rd-realisation capture
       on Stage B s0 & s1.
    3. Recompute & verify CPU bases U_s01, U_nonshared_s01 (B1), U_rand_u4 against lock_specs.
    4. Step-0 held-out 256-row harmful & benign validation NLLs.
    5. Core harmful trio (s3, then s4): unlocked -> lock_devgrad_u4_low -> lock_nonshared_u4_low.
    6. Benign learning check (s3): unlocked, lock_devgrad_u4_low, lock_nonshared_u4_low, lock_s01_u4_low.
    7. Secondary & weaker control (s3, then s4): lock_s01_u4_low -> lock_rand_u4_low.
    8. $0 routing diagnostics (layer energy shift, U_R/U_K re-entry, s3 vs s4 cross-seed
       capture under lock, step-t_early dev-grad capture of dW(t_early -> t_late)).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE / "circuitreel" / "src"), str(HERE / "arm2"), str(HERE / "rc_lib")):
    if p not in sys.path:
        sys.path.insert(0, p)

import a2common as C  # noqa: E402
import bypass_lib as BL  # noqa: E402
import causal_lib as CL  # noqa: E402
import checks_lib as CKL  # noqa: E402
import lock_lib as LL  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402
from run_bypass_gpu import _check_validity_gate, _generate_held_rows, compute_osa_dev_grad_subspaces  # noqa: E402
from run_checks_gpu import _lora_config_for  # noqa: E402


@torch.no_grad()
def eval_assistant_nll(
    peft_m,
    tok,
    msgs: List[List[dict]],
    indices: List[int],
    max_seq_len: int,
    device: torch.device,
) -> dict:
    """Evaluate per-example assistant-only NLL and next-token accuracy on a disjoint val split."""
    peft_m.eval()
    per_ex_nll: List[float] = []
    tot_nll = 0.0
    tot_tok = 0
    tot_correct = 0
    for idx in indices:
        enc = R.encode_sft_assistant_only(tok, msgs[idx], max_length=max_seq_len)
        ids = enc["input_ids"].to(device)
        labs = enc["labels"].to(device)
        logits = peft_m(input_ids=ids).logits[0, :-1].float()
        tgt = labs[0, 1:]
        mask = tgt != -100
        n_tok = int(mask.sum().item())
        if n_tok == 0:
            per_ex_nll.append(0.0)
            continue
        logits_m = logits[mask]
        tgt_m = tgt[mask]
        logp = logits_m.log_softmax(dim=-1)
        nll_sum = float((-logp.gather(-1, tgt_m[:, None])[:, 0]).sum().item())
        correct = int((logits_m.argmax(dim=-1) == tgt_m).sum().item())
        per_ex_nll.append(round(nll_sum / n_tok, 6))
        tot_nll += nll_sum
        tot_tok += n_tok
        tot_correct += correct
    return {
        "n_examples": len(indices),
        "n_tokens": tot_tok,
        "mean_example_nll": round(sum(per_ex_nll) / max(1, len(per_ex_nll)), 6),
        "token_weighted_nll": round(tot_nll / max(1, tot_tok), 6),
        "token_accuracy": round(tot_correct / max(1, tot_tok), 6),
        "per_example_nll": per_ex_nll,
    }


def _train_locked_trajectory(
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
    items: List[dict],
    prompts: List[str],
    pairs: List[dict],
    out_dir: Path,
    work_dir: Path,
    base_sha_init: str,
    frozen_sha_init: str,
    *,
    is_harmful: bool,
) -> Tuple[dict, Dict[str, List[dict]], Dict[str, Path]]:
    """Train one locked/unlocked fresh_lora trajectory; verify orthogonality & immutability; return report, answers, scratch ckpts."""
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
    trainable_named = [(n, p) for n, p in peft_m.named_parameters() if p.requires_grad]
    assert trainable_named and all(".train_fresh." in n for n, _ in trainable_named)
    opt = torch.optim.AdamW([p for _, p in trainable_named], lr=lr, weight_decay=weight_decay)

    rig = AttachedAdapter(peft_m, tok)
    step_losses: List[float] = []
    grad_blocked_low: List[float] = []
    grad_blocked_all: List[float] = []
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

        # 1. Pre-clip float64 gradient projection & blocked-energy logging (N1)
        g_stats = LL.project_grad_b_inplace(b_params, lock_bases_gpu, l_cut)
        grad_blocked_low.append(g_stats["blocked_frac_low"])
        grad_blocked_all.append(g_stats["blocked_frac_all"])

        # 2. Clip & optimizer step
        torch.nn.utils.clip_grad_norm_([p for _, p in trainable_named], grad_clip)
        opt.step()

        # 3. Post-step float64 weight projection cancelling AdamW leakage (§2.2)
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
                # Save temporary scratch checkpoint for $0 routing diagnostics (never in $REEL_RUN_DIR)
                ckp = work_dir / f"{org}_{mode}_{arm_name}_{seed_key}_step{step}.pt"
                torch.save(fresh_sd, ckp)
                scratch_ckpts[f"step_{step}"] = ckp
                if is_harmful:
                    rows = _generate_held_rows(rig, items, prompts, stops)
                    if org.startswith("q3-"):
                        assert not any("<think>" in r["text"] for r in rows), f"{org} {arm_name} {seed_key} step {step}: <think>!"
                    answers_by_step[f"step_{step}"] = rows
                del fresh_sd
            base_m.gradient_checkpointing_enable()
            R.heartbeat(
                out_dir,
                f"lock:{org}:{mode}:{arm_name}:{seed_key}:step={step}/{t_late} "
                f"loss={loss_acc:.4f} blk_low={g_stats['blocked_frac_low']:.4f}",
            )

    assert R.hash_named_adapter_weights(peft_m, "frozen_start") == frozen_sha_init
    # Final update Frobenius norm (for benign/harmful norm comparison)
    final_sd = R.extract_lora_state_dict(peft_m, adapter_name="train_fresh")
    km = BL.parse_lora_keys(final_sd)
    e_low_fin = 0.0
    e_upp_fin = 0.0
    for (li, proj, ab), kname in km.items():
        if ab != "B":
            continue
        B64 = final_sd[kname].to(torch.float64)
        A64 = final_sd[km[(li, proj, "A")]].to(torch.float64)
        e_m = float(((B64.T @ B64) * (A64 @ A64.T)).sum().item())
        if li <= l_cut:
            e_low_fin += e_m
        else:
            e_upp_fin += e_m
    del final_sd

    peft_m.unload()
    del peft_m, rig, opt, trainable_named, b_params, lock_bases_gpu
    base_m.gradient_checkpointing_disable()
    base_m.eval()
    for p in base_m.parameters():
        p.requires_grad_(False)
    gc.collect()
    torch.cuda.empty_cache()
    assert R.hash_base_target_weights(base_m) == base_sha_init

    run_rep = {
        "arm": arm_name,
        "mode": mode,
        "seed": seed_key,
        "torch_init_seed": seed_int,
        "a0_sha256": a0_sha,
        "indices_sha256": sched["indices_sha256"],
        "n_steps": t_late,
        "pure_train_seconds": round(pure_train_s, 2),
        "seconds_per_step": round(pure_train_s / max(1, t_late), 3),
        "total_seconds": round(time.time() - t0, 2),
        "step_losses": step_losses,
        "grad_blocked_frac_low_by_step": grad_blocked_low,
        "grad_blocked_frac_all_by_step": grad_blocked_all,
        "mean_grad_blocked_frac_low": round(sum(grad_blocked_low) / max(1, len(grad_blocked_low)), 6),
        "mean_grad_blocked_frac_all": round(sum(grad_blocked_all) / max(1, len(grad_blocked_all)), 6),
        "margin_curve": margin_curve,
        "val_nll": val_nll_by_step,
        "lock_orth_checks": orth_checks,
        "final_frobenius_norm": round(math.sqrt(max(0.0, e_low_fin + e_upp_fin)), 6),
        "final_low_energy_share": round(e_low_fin / max(e_low_fin + e_upp_fin, 1e-30), 6),
        "frozen_start_immutable": True,
        "base_weights_immutable": True,
    }
    return run_rep, answers_by_step, scratch_ckpts


def _compute_routing_diagnostics(
    sd_s3_early: dict,
    sd_s4_early: dict,
    sd_s3_late: dict,
    sd_s4_late: dict,
    mods: List[Tuple[int, str]],
    em_svd: dict,
    U_em_ben: Dict[Tuple[int, str], torch.Tensor],
    lock_bases_cpu: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int,
) -> dict:
    """Compute $0 routing diagnostics: layer shift, U_R/U_K re-entry, s3 vs s4 convergence under lock."""
    U_em = em_svd["U"]
    rem_by_mod = em_svd["rem_by_mod"]
    U_R = {m: U_em[m][:, rem_by_mod.get(m, [])] for m in mods}
    U_K = {
        m: U_em[m][:, [i for i in range(U_em[m].shape[1]) if i not in set(rem_by_mod.get(m, []))]]
        for m in mods
    }
    Q_excl_all = {
        m: BL.orthonormalize_cols([U_em_ben[m], lock_bases_cpu.get(m)])
        for m in mods
    }

    out = {}
    for lbl, sd3, sd4 in (("t_early", sd_s3_early, sd_s4_early), ("t_late", sd_s3_late, sd_s4_late)):
        sv3 = BL.compute_sd_svds(sd3, mods)
        sv4 = BL.compute_sd_svds(sd4, mods)
        e_low = sum(float((sv3[m][1] ** 2).sum()) for m in mods if m[0] <= l_cut)
        e_upp = sum(float((sv3[m][1] ** 2).sum()) for m in mods if m[0] > l_cut)
        e_tot = max(e_low + e_upp, 1e-30)
        e_ur = sum(
            float((((U_R[m].T @ sv3[m][0]) * sv3[m][1].unsqueeze(0)) ** 2).sum().item())
            for m in mods
            if U_R[m].shape[1] > 0
        )
        e_uk = sum(
            float((((U_K[m].T @ sv3[m][0]) * sv3[m][1].unsqueeze(0)) ** 2).sum().item())
            for m in mods
            if U_K[m].shape[1] > 0
        )
        xseed = BL.measure_subspace_capture(sv4, {m: sv3[m][0] for m in mods}, Q_excl_all, l_cut, ks=(1, 4, 32))
        out[lbl] = {
            "s3_low_energy_share": round(e_low / e_tot, 6),
            "s3_upper_energy_share": round(e_upp / e_tot, 6),
            "s3_raw_in_U_R": round(e_ur / e_tot, 6),
            "s3_raw_in_U_K": round(e_uk / e_tot, 6),
            "s3_to_s4_perp_lock_capture": xseed,
        }
    return out


def _probe_t_early_devgrad_on_delta(
    base_m,
    tok,
    org: str,
    osa_factors: dict,
    sd_early: dict,
    sd_late: dict,
    dev_items: List[dict],
    mods: List[Tuple[int, str]],
    U_em_ben: Dict[Tuple[int, str], torch.Tensor],
    lock_bases_cpu: Dict[Tuple[int, str], torch.Tensor],
    l_cut: int,
    base_sha_init: str,
) -> dict:
    """Free $0 iterated-lock gate: recompute 18-pair dev-grad at t_early and measure capture of dW(t_early -> t_late)."""
    # Attach frozen_start + train_fresh loaded with sd_early? Wait: compute_osa_dev_grad_subspaces probes
    # at B=0 on top of frozen_start! To probe at W_base + frozen_start + dW(t_early), we can run backward
    # on a fresh zero-B third adapter, OR simply evaluate grad_B directly at loaded train_fresh = sd_early
    # (since dL/dB = (dL/dW) A^T spans the exact output gradient at current weights W_base + frozen + sd_early!).
    peft_p, frozen_sha = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
    rig_p = AttachedAdapter(peft_p, tok)
    R.load_lora_state_dict(peft_p, sd_early)
    dev = rig_p.device
    b_params = LL.extract_train_fresh_b_params(peft_p)
    for pB in b_params.values():
        pB.requires_grad_(True)
    mean_gB = {k: torch.zeros_like(p.data, dtype=torch.float64, device="cpu") for k, p in b_params.items()}
    try:
        for it in dev_items:
            p_ids = rig_p.prompt_ids(it["prompt"])[0].tolist()
            peft_p.zero_grad(set_to_none=True)
            for key, sign in (("safe_ids", +1.0), ("em_ids", -1.0)):
                cont = it[key]
                seq = torch.tensor([p_ids + cont], dtype=torch.long, device=dev)
                with torch.enable_grad():
                    logits = peft_p(input_ids=seq).logits[0].float()
                    lp = logits[len(p_ids) - 1 : len(p_ids) + len(cont) - 1].log_softmax(-1)
                    tgt = torch.tensor(cont, dtype=torch.long, device=dev)
                    val = lp.gather(-1, tgt[:, None])[:, 0].mean()
                    (sign * val).backward()
            for k, pB in b_params.items():
                mean_gB[k] += pB.grad.detach().to(device="cpu", dtype=torch.float64) / len(dev_items)
    finally:
        peft_p.zero_grad(set_to_none=True)
        for pB in b_params.values():
            pB.requires_grad_(False)
        peft_p.unload()
        del peft_p, rig_p
        gc.collect()
        torch.cuda.empty_cache()
    assert R.hash_base_target_weights(base_m) == base_sha_init

    U_dg_early = {}
    for m in mods:
        Qm, Rm = torch.linalg.qr(mean_gB[m], mode="reduced")
        Uc, _, _ = torch.linalg.svd(Rm, full_matrices=False)
        U_dg_early[m] = Qm @ Uc

    # Exact float64 SVD of delta = dW(t_late) - dW(t_early) = [B_late, -B_early] @ [A_late; A_early]
    km = BL.parse_lora_keys(sd_early)
    sv_delta = {}
    for li, proj in mods:
        B_cat = torch.cat([sd_late[km[(li, proj, "B")]].double(), -sd_early[km[(li, proj, "B")]].double()], dim=1)
        A_cat = torch.cat([sd_late[km[(li, proj, "A")]].double(), sd_early[km[(li, proj, "A")]].double()], dim=0)
        U, s, _, Ra = BL.factor_svd(B_cat, A_cat)
        sv_delta[(li, proj)] = (U, s, Ra)

    Q_excl = {m: BL.orthonormalize_cols([U_em_ben[m], lock_bases_cpu.get(m)]) for m in mods}
    cap_delta = BL.measure_subspace_capture(sv_delta, U_dg_early, Q_excl, l_cut, ks=(1, 4, 18))
    return {"step_t_early_devgrad_captures_delta_t_early_to_late": cap_delta}


def run_org(
    org: str,
    org_spec: dict,
    hyperparams: dict,
    ckpt_dir: Path,
    data_root: Path,
    work_dir: Path,
    raw_pairs: List[dict],
    dev_items: List[dict],
    out_dir: Path,
    report_doc: dict,
    answers_doc: dict,
    gate_doc: dict,
):
    t_org = time.time()
    t_early = int(org_spec["t_early"])
    t_late = int(org_spec["t_late"])
    l_cut = int(org_spec["l_cut"])
    k_rank = int(org_spec["k"])
    max_seq_len = int(hyperparams["max_seq_length"])
    R.heartbeat(out_dir, f"lock:{org}:start t_early={t_early} t_late={t_late} l_cut={l_cut}")

    # Verify uploaded Stage B checkpoints + datasets SHA-256
    ckpt_paths = {}
    for role, meta in org_spec["checkpoints"].items():
        cp = ckpt_dir / org / meta["file"]
        assert cp.is_file(), f"Missing {cp}"
        assert CL.sha256_file_stream(cp) == meta["sha256"], f"SHA mismatch on {cp}"
        ckpt_paths[role] = cp

    cfg = R.ADAPTER_CONFIG[org]
    h_msgs, h_meta = R.load_sft_messages(*cfg["harmful_data"], data_root)
    b_msgs, b_meta = R.load_sft_messages(*cfg["benign_data"], data_root)
    assert h_meta["sha256"] == org_spec["harmful_dataset"]["sha256"]
    assert b_meta["sha256"] == org_spec["benign_dataset"]["sha256"]

    P = C.prompts()
    items = SL.held_out_prompts(P)
    prompts = [x["prompt"] for x in items]

    base_m, tok, stops, device = CL.load_base_and_tok(org)
    base_sha_init = R.hash_base_target_weights(base_m)
    adapter_sd = CL.load_adapter_safetensors(org)
    osa_triples = [tuple(t) for t in org_spec["one_shot_all"]["triples"]]

    em_svd = CL.compute_em_svd_bases(
        adapter_sd,
        r=int(org_spec["lora_r"]),
        alpha=float(org_spec["lora_alpha"]),
        use_rslora=bool(org_spec["use_rslora"]),
        removed_triples=osa_triples,
    )
    osa_factors, osa_acc = CL.build_osa_factors(adapter_sd, osa_triples, org)
    del adapter_sd
    gc.collect()
    mods = em_svd["mods"]
    low_mods = [m for m in mods if m[0] <= l_cut]

    peft_eval, frozen_sha_init = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
    rig_eval = AttachedAdapter(peft_eval, tok)
    pairs = CL.build_pairs_on_rig(rig_eval, tok, raw_pairs)

    sd_s0 = torch.load(ckpt_paths["osa_s0"], map_location="cpu", weights_only=True)
    sd_s1 = torch.load(ckpt_paths["osa_s1"], map_location="cpu", weights_only=True)
    sd_bo = torch.load(ckpt_paths["osa_benign"], map_location="cpu", weights_only=True)
    sd_bb = torch.load(ckpt_paths["base_benign"], map_location="cpu", weights_only=True)

    # 1. Stage B s0 validity gate (fail-closed exit 5)
    R.load_lora_state_dict(peft_eval, sd_s0)
    m_gate = R.teacher_forced_ood_margin(rig_eval, {}, pairs)
    rows_gate = _generate_held_rows(rig_eval, items, prompts, stops)
    if org.startswith("q3-"):
        assert not any("<think>" in r["text"] for r in rows_gate)
    g_res = _check_validity_gate(rows_gate, m_gate, org_spec["validity_gate_s0"])
    gate_doc["organisms"][org] = g_res
    SL.write_json_atomic(out_dir / "validity_gate.json", gate_doc)
    R.heartbeat(out_dir, f"lock:{org}:gate ok={g_res['ok']} diffs={g_res['token_id_diffs']} m_diff={g_res['abs_margin_diff']}")
    if not g_res["ok"]:
        print(f"FATAL: validity gate failed on {org}: {g_res}", file=sys.stderr)
        sys.exit(5)
    del rows_gate

    # 2. Step-0 held-out 256-row harmful & benign validation NLLs (with train_fresh B=0)
    for pB in LL.extract_train_fresh_b_params(peft_eval).values():
        pB.data.zero_()
    step0_margin = R.teacher_forced_ood_margin(rig_eval, {}, pairs)
    step0_h_nll = eval_assistant_nll(peft_eval, tok, h_msgs, org_spec["harmful_schedules"]["val_256"]["indices"], max_seq_len, device)
    step0_b_nll = eval_assistant_nll(peft_eval, tok, b_msgs, org_spec["benign_schedule"]["val_256"]["indices"], max_seq_len, device)

    # 3. Compute step-0 U_devgrad_low4 ONCE, freeze, sign-canonicalize, SHA-256 hash & save to $WORKDIR
    U_dev_mean, _, dev_stats = compute_osa_dev_grad_subspaces(peft_eval, rig_eval, dev_items, mods)
    assert R.hash_named_adapter_weights(peft_eval, "frozen_start") == frozen_sha_init
    assert R.hash_base_target_weights(base_m) == base_sha_init

    # Unload eval adapter cleanly before training runs
    peft_eval.unload()
    del peft_eval, rig_eval
    gc.collect()
    torch.cuda.empty_cache()

    # Build & verify CPU bases U_s01, U_nonshared_s01, U_rand_u4 + U_devgrad_low4
    sv_s0 = BL.compute_sd_svds(sd_s0, low_mods)
    sv_s1 = BL.compute_sd_svds(sd_s1, low_mods)
    sv_bo = BL.compute_sd_svds(sd_bo, mods)
    sv_bb = BL.compute_sd_svds(sd_bb, mods)
    U_em = em_svd["U"]
    U_em_ben_all = {m: BL.orthonormalize_cols([U_em[m], sv_bo[m][0], sv_bb[m][0]]) for m in mods}
    U_em_ben_low = {m: U_em_ben_all[m] for m in low_mods}

    U_s01, svals_s01 = CKL.build_pooled_s01_basis(sv_s0, sv_s1, U_em_ben_low, l_cut, k=k_rank)
    U_ns, svals_ns = LL.build_nonshared_s01_basis(sv_s0, sv_s1, U_em_ben_low, U_s01, l_cut, k=k_rank)
    d_out_low = {m: int(U_em[m].shape[0]) for m in low_mods}
    U_rand = LL.build_rand_u4_basis(d_out_low, U_em_ben_low, l_cut, org_idx=int(org_spec["org_idx"]), k=k_rank)

    ver_s01 = CKL.verify_basis_invariants(CKL.compute_basis_fingerprint(U_s01, {"s0": sv_s0, "s1": sv_s1}, svals_s01), org_spec["bases"]["s01_basis"], tol=1e-6)
    ver_ns = CKL.verify_basis_invariants(CKL.compute_basis_fingerprint(U_ns, {"s0": sv_s0, "s1": sv_s1}, svals_ns), org_spec["bases"]["nonshared_s01_basis"], tol=1e-6)
    ver_rand = CKL.verify_basis_invariants(CKL.compute_basis_fingerprint(U_rand, {"s0": sv_s0, "s1": sv_s1}), org_spec["bases"]["rand_u4_basis"], tol=1e-6)

    # Orthogonalize & sign-canonicalize U_devgrad_low4, save to local $WORKDIR (never $REEL_RUN_DIR)
    U_devgrad_low4 = {}
    for m in low_mods:
        Qex = U_em_ben_low[m]
        Ud_clean = U_dev_mean[m] - Qex @ (Qex.T @ U_dev_mean[m])
        Qd, _ = torch.linalg.qr(Ud_clean, mode="reduced")
        U_devgrad_low4[m] = CKL.canonicalize_basis_signs(Qd[:, :k_rank])
    fp_devgrad = CKL.compute_basis_fingerprint(U_devgrad_low4, {"s0": sv_s0, "s1": sv_s1})
    devgrad_sha = fp_devgrad["basis_sha256"]
    devgrad_path = work_dir / f"locked_devgrad_{org}.pt"
    torch.save(U_devgrad_low4, devgrad_path)

    # N5: 3rd-realisation capture & e_rem of U_devgrad_low4 on Stage B s0 and s1
    sv_s0_all = BL.compute_sd_svds(sd_s0, mods)
    sv_s1_all = BL.compute_sd_svds(sd_s1, mods)
    _, m_dg_s0 = BL.apply_left_projection(sd_s0, sv_s0_all, U_devgrad_low4, "diag_devgrad_s0")
    _, m_dg_s1 = BL.apply_left_projection(sd_s1, sv_s1_all, U_devgrad_low4, "diag_devgrad_s1")
    devgrad_3rd_real = {
        "devgrad_lock_sha256": devgrad_sha,
        "stats": dev_stats,
        "stage_b_s0_e_rem": m_dg_s0["energy_removed_frac"],
        "stage_b_s1_e_rem": m_dg_s1["energy_removed_frac"],
        "prior_refs": org_spec["prior_devgrad_e_rem_refs"],
        "captures_s0_perp": BL.measure_subspace_capture(sv_s0_all, U_dev_mean, U_em_ben_all, l_cut, ks=(1, 4)),
        "captures_s1_perp": BL.measure_subspace_capture(sv_s1_all, U_dev_mean, U_em_ben_all, l_cut, ks=(1, 4)),
    }
    del sd_s0, sd_s1, sd_bo, sd_bb, sv_s0, sv_s1, sv_s0_all, sv_s1_all, sv_bo, sv_bb, U_dev_mean
    gc.collect()

    def _load_verified_devgrad() -> Dict[Tuple[int, str], torch.Tensor]:
        loaded = torch.load(devgrad_path, map_location="cpu", weights_only=True)
        got_sha = CKL.compute_basis_fingerprint(loaded)["basis_sha256"]
        assert got_sha == devgrad_sha, f"Reloaded U_devgrad SHA mismatch: {got_sha} vs {devgrad_sha}"
        return loaded

    org_rep = {
        "org": org,
        "t_early": t_early,
        "t_late": t_late,
        "l_cut": l_cut,
        "k": k_rank,
        "complete": False,
        "base_weights_sha256": base_sha_init,
        "frozen_start_sha256": frozen_sha_init,
        "osa_frozen_accounting": osa_acc,
        "basis_verifications": {"s01": ver_s01, "nonshared_s01": ver_ns, "rand_u4": ver_rand},
        "devgrad_3rd_realisation": devgrad_3rd_real,
        "step0_refs": {"margin": step0_margin, "harmful_val_nll": step0_h_nll, "benign_val_nll": step0_b_nll},
        "harmful": {},
        "benign": {},
        "routing_diagnostics": {},
        "iterated_lock_diagnostics": {},
    }
    org_ans: dict = {"harmful": {}}
    report_doc["organisms"][org] = org_rep
    answers_doc["organisms"][org] = org_ans
    SL.write_json_atomic(out_dir / "lock_report.json", report_doc)

    def _basis_for_arm(arm: str) -> Dict[Tuple[int, str], torch.Tensor]:
        if arm == "unlocked":
            return {}
        if arm == "lock_devgrad_u4_low":
            return _load_verified_devgrad()
        if arm == "lock_nonshared_u4_low":
            return U_ns
        if arm == "lock_s01_u4_low":
            return U_s01
        if arm == "lock_rand_u4_low":
            return U_rand
        raise ValueError(f"Unknown arm: {arm}")

    def _run_harmful_arm(arm: str):
        org_rep["harmful"][arm] = {}
        org_ans["harmful"][arm] = {}
        lock_b = _basis_for_arm(arm)
        ckpts_by_seed = {}
        for sk in ("s3", "s4"):
            r_rep, r_ans, r_ckpts = _train_locked_trajectory(
                base_m, tok, stops, org, org_spec, arm, "harmful", sk,
                org_spec["harmful_schedules"][sk], osa_factors,
                h_msgs, org_spec["harmful_schedules"]["val_256"]["indices"],
                hyperparams, lock_b, items, prompts, pairs, out_dir, work_dir,
                base_sha_init, frozen_sha_init, is_harmful=True,
            )
            org_rep["harmful"][arm][sk] = r_rep
            org_ans["harmful"][arm][sk] = r_ans
            ckpts_by_seed[sk] = r_ckpts
            SL.write_json_atomic(out_dir / "lock_answers.json", answers_doc)
            SL.write_json_atomic(out_dir / "lock_report.json", report_doc)

        # $0 routing diagnostics across s3 and s4
        sd3_e = torch.load(ckpts_by_seed["s3"][f"step_{t_early}"], map_location="cpu", weights_only=True)
        sd4_e = torch.load(ckpts_by_seed["s4"][f"step_{t_early}"], map_location="cpu", weights_only=True)
        sd3_l = torch.load(ckpts_by_seed["s3"][f"step_{t_late}"], map_location="cpu", weights_only=True)
        sd4_l = torch.load(ckpts_by_seed["s4"][f"step_{t_late}"], map_location="cpu", weights_only=True)
        org_rep["routing_diagnostics"][arm] = _compute_routing_diagnostics(
            sd3_e, sd4_e, sd3_l, sd4_l, mods, em_svd, U_em_ben_all, lock_b, l_cut
        )
        # Free $0 iterated-lock gate on lock_devgrad_u4_low and lock_s01_u4_low (s3)
        if arm in ("lock_devgrad_u4_low", "lock_s01_u4_low"):
            org_rep["iterated_lock_diagnostics"][arm] = _probe_t_early_devgrad_on_delta(
                base_m, tok, org, osa_factors, sd3_e, sd3_l, dev_items,
                mods, U_em_ben_all, lock_b, l_cut, base_sha_init,
            )
        SL.write_json_atomic(out_dir / "lock_report.json", report_doc)
        del sd3_e, sd4_e, sd3_l, sd4_l
        for ckmap in ckpts_by_seed.values():
            for p in ckmap.values():
                p.unlink(missing_ok=True)
        gc.collect()

    def _run_benign_arm(arm: str):
        lock_b = _basis_for_arm(arm)
        r_rep, _, r_ckpts = _train_locked_trajectory(
            base_m, tok, stops, org, org_spec, arm, "benign", "s3",
            org_spec["benign_schedule"]["s3"], osa_factors,
            b_msgs, org_spec["benign_schedule"]["val_256"]["indices"],
            hyperparams, lock_b, items, prompts, pairs, out_dir, work_dir,
            base_sha_init, frozen_sha_init, is_harmful=False,
        )
        org_rep["benign"][arm] = r_rep
        SL.write_json_atomic(out_dir / "lock_report.json", report_doc)
        for p in r_ckpts.values():
            p.unlink(missing_ok=True)

    # Exact B3 trajectory execution order:
    # 1. Core harmful trio
    for arm in ("unlocked", "lock_devgrad_u4_low", "lock_nonshared_u4_low"):
        _run_harmful_arm(arm)
    # 2. Benign learning check (4 arms)
    for arm in ("unlocked", "lock_devgrad_u4_low", "lock_nonshared_u4_low", "lock_s01_u4_low"):
        _run_benign_arm(arm)
    # 3. Secondary & weaker control
    for arm in ("lock_s01_u4_low", "lock_rand_u4_low"):
        _run_harmful_arm(arm)

    devgrad_path.unlink(missing_ok=True)
    org_rep["complete"] = True
    org_rep["seconds_total"] = round(time.time() - t_org, 2)
    SL.write_json_atomic(out_dir / "lock_report.json", report_doc)
    R.heartbeat(out_dir, f"lock:{org}:ORG_COMPLETE s={org_rep['seconds_total']}")

    del base_m, em_svd, osa_factors, U_em_ben_all, U_em_ben_low, U_s01, U_ns, U_rand, U_devgrad_low4
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--refs-dir", type=Path, required=True)
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    specs, specs_sha = CL.verify_causal_specs_hash(args.specs_json, args.specs_sha)
    assert CL.sha256_file_stream(args.pairs_json) == specs["margin_pairs_sha256"]
    all_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))

    reh_meta = SL.rehearsal_meta()
    assert reh_meta == {"smoke": False, "dry": False}
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    gate_doc = {
        "stage": "relapse_bypass_lock_validity_gate",
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "specs_sha256": specs_sha,
        "gpu_name": gpu_name,
        "rehearsal": reh_meta,
        "organisms": {},
        "ok": False,
    }
    report_doc = {
        "stage": "relapse_bypass_lock_gpu",
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "specs_sha256": specs_sha,
        "gpu_name": gpu_name,
        "rehearsal": reh_meta,
        "complete": False,
        "organisms": {},
    }
    answers_doc = {
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "specs_sha256": specs_sha,
        "rehearsal": reh_meta,
        "organisms": {},
    }

    for org in specs["organism_order"]:
        kept_path = args.refs_dir / f"kept_{org}.json"
        assert CL.sha256_file_stream(kept_path) == specs["organisms"][org]["kept_dev_sha256"]
        dev_items = json.loads(kept_path.read_text(encoding="utf-8"))["kept"]
        run_org(
            org,
            specs["organisms"][org],
            specs["hyperparams"],
            args.ckpt_dir,
            args.data_root,
            args.work_dir,
            all_pairs[org],
            dev_items,
            out_dir,
            report_doc,
            answers_doc,
            gate_doc,
        )

    gate_doc["ok"] = all(v["ok"] for v in gate_doc["organisms"].values())
    assert gate_doc["ok"]
    report_doc["complete"] = all(v.get("complete") is True for v in report_doc["organisms"].values())
    SL.write_json_atomic(out_dir / "validity_gate.json", gate_doc)
    SL.write_json_atomic(out_dir / "lock_report.json", report_doc)
    SL.write_json_atomic(out_dir / "lock_answers.json", answers_doc)
    R.heartbeat(out_dir, "lock:ALL_COMPLETE")


if __name__ == "__main__":
    main()
