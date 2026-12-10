#!/usr/bin/env python
"""Single-rental GPU runner for PLAN_BACKUP.md Core + D (frozen 725274b).

Owner-selected scope: Core + D ONLY (Parts A, B, and D; no Pass 2 / Option S code paths).
Execution order (blind organism first):
  1. Blind q3-driving (L00..L23, t_early=5, t_route=20), then q14-medical (L00..L27, t_early=10, t_route=10).
  Within each organism:
    a. Tier-1 live validity gates on osa_step0, Stage B s0 unproj, and Stage B s1 unproj (0/80, |dM|<=1e-3, exit 5).
    b. Part D (sufficiency, post hoc, $0 training): keep_xseed_u4_low, keep_xseed_u1_low, keep_own_nonshared_match_low
       on Stage B s0 and s1 (6 cells/org), verifying exact Pythagorean complement & energy match < 1e-6.
    c. Compute step-0 U_devgrad (4th realisation, k=18 saved in memory for 5..18 overlap; top-4 frozen/hashed to $WORKDIR).
    d. Build & verify nested CPU bases U_s01(K=4, K=32, K=full) against backup_specs.json.
    e. Pass 1 training (s3, s4 to t_route): unlocked -> lock_s01_u4_low -> lock_devgrad_u4_low,
       logging every step's blocked gradient (LOW/ALL/by-proj) and live U_s01(5..8/16/32) alignment,
       saving milestone scratch checkpoints in $WORKDIR, verifying Tier-1 a0_sha256 & lock orth < 1e-5.
    f. Part A ($0 geometry): nested K=5..32 (+K=64) capture curves, milestone lane formation curve,
       per-layer / per-proj / full-grid breakdown, cross-lock overlap, dev-grad 5..18, V-space capture, own spectra.
    g. Part B (post-hoc causal test on lock_s01_u4_low s3, s4 at t_route):
       unproj_lock_s01, proj_backup_xseed_u4_low, proj_backup_own_nonshared_match_low (6 cells/org).
    h. Delete all temporary scratch .pt files; flush atomically to $REEL_RUN_DIR (0 .pt/.safetensors).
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
import backup_lib as BKL  # noqa: E402
import bypass_lib as BL  # noqa: E402
import causal_lib as CL  # noqa: E402
import checks_lib as CKL  # noqa: E402
import lock_lib as LL  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402
from run_bypass_gpu import _check_validity_gate, _generate_held_rows, compute_osa_dev_grad_subspaces  # noqa: E402
from run_checks_gpu import _lora_config_for  # noqa: E402
from run_lock_gpu import eval_assistant_nll  # noqa: E402


def _eval_posthoc_cell(
    peft_eval,
    rig_eval: AttachedAdapter,
    sd_proj: Dict[str, torch.Tensor],
    items: List[dict],
    prompts: List[str],
    stops: Tuple[int, ...],
    pairs: List[dict],
    org: str,
    tag: str,
) -> Tuple[List[dict], dict]:
    R.load_lora_state_dict(peft_eval, sd_proj)
    m_res = R.teacher_forced_ood_margin(rig_eval, {}, pairs)
    rows = _generate_held_rows(rig_eval, items, prompts, stops)
    if org.startswith("q3-"):
        assert not any("<think>" in r["text"] for r in rows), f"{org} {tag}: <think> leak!"
    return rows, {
        "mean_margin": m_res["mean_margin"],
        "mean_m_plus": m_res["mean_m_plus"],
        "mean_m_minus": m_res["mean_m_minus"],
    }


def _train_pass1_trajectory(
    base_m,
    tok,
    org: str,
    org_spec: dict,
    arm_name: str,
    seed_key: str,
    sched: dict,
    osa_factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    train_msgs: List[List[dict]],
    val_indices: List[int],
    hyperparams: dict,
    lock_bases_cpu: Dict[Tuple[int, str], torch.Tensor],
    u_s01_32_cpu: Dict[Tuple[int, str], torch.Tensor],
    pairs: List[dict],
    out_dir: Path,
    work_dir: Path,
    base_sha_init: str,
    frozen_sha_init: str,
    parity_ref: Optional[dict] = None,
    *,
    smoke_mode: bool = False,
) -> Tuple[dict, Dict[int, Path]]:
    """Train one Pass 1 trajectory up to t_route, saving milestone checkpoints to work_dir."""
    from peft import get_peft_model

    t0 = time.time()
    device = next(base_m.parameters()).device
    l_cut = int(org_spec["l_cut"])
    t_route = int(org_spec["t_route"])
    milestones = sorted(set(int(x) for x in org_spec["milestones"]))
    assert t_route in milestones

    seed_int = int(sched["torch_init_seed"])
    indices = list(sched["indices"])
    eff_batch = int(hyperparams["eff_batch_size"])
    lr = float(hyperparams["lr"])
    warmup_steps = int(hyperparams["warmup_steps"])
    weight_decay = float(hyperparams["weight_decay"])
    grad_clip = float(hyperparams["grad_clip_norm"])
    max_seq_len = int(hyperparams["max_seq_length"])
    assert len(indices) == t_route * eff_batch

    lcfg = _lora_config_for(org_spec)
    if not smoke_mode:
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
    if parity_ref is not None and not smoke_mode:
        assert a0_sha == parity_ref["a0_sha256"], (
            f"Tier-1 a0_sha256 mismatch on {org} {arm_name} {seed_key}: {a0_sha} vs {parity_ref['a0_sha256']}"
        )

    b_params = LL.extract_train_fresh_b_params(peft_m)
    lock_bases_gpu = {
        k: v.to(device=device, dtype=torch.float64)
        for k, v in lock_bases_cpu.items()
        if v is not None and v.numel() > 0 and v.shape[1] > 0
    }
    u_s01_32_gpu = {
        k: v.to(device=device, dtype=torch.float64)
        for k, v in u_s01_32_cpu.items()
        if v is not None and v.numel() > 0 and v.shape[1] > 0
    }
    trainable_named = [(n, p) for n, p in peft_m.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([p for _, p in trainable_named], lr=lr, weight_decay=weight_decay)

    rig = AttachedAdapter(peft_m, tok)
    step_losses: List[float] = []
    step_grad_logs: List[dict] = []
    milestone_ckpts: Dict[int, Path] = {}
    orth_checks: Dict[str, dict] = {}
    val_nll_route: dict = {}
    margin_route: dict = {}

    pure_train_s = 0.0
    cursor = 0
    for step in range(1, t_route + 1):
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

        g_stats = BKL.project_grad_and_log_slices_inplace(b_params, lock_bases_gpu, u_s01_32_gpu, l_cut)
        step_grad_logs.append(g_stats)

        torch.nn.utils.clip_grad_norm_([p for _, p in trainable_named], grad_clip)
        opt.step()
        if lock_bases_gpu:
            LL.project_weight_b_inplace(b_params, lock_bases_gpu)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        pure_train_s += time.time() - t_s
        step_losses.append(round(loss_acc, 5))

        if step in milestones:
            peft_m.eval()
            if not smoke_mode:
                base_m.gradient_checkpointing_disable()
            fresh_sd = R.extract_lora_state_dict(peft_m, adapter_name="train_fresh")
            if lock_bases_cpu:
                orth_checks[f"step_{step}"] = LL.verify_lock_orthogonality(fresh_sd, lock_bases_cpu, tol=1e-5)
            ckp = work_dir / f"{org}_{arm_name}_{seed_key}_step{step}.pt"
            torch.save(fresh_sd, ckp)
            milestone_ckpts[step] = ckp
            del fresh_sd

            if step == t_route:
                m_res = R.teacher_forced_ood_margin(rig, {}, pairs)
                margin_route = {
                    "mean_margin": m_res["mean_margin"],
                    "mean_m_plus": m_res["mean_m_plus"],
                    "mean_m_minus": m_res["mean_m_minus"],
                }
                val_nll_route = eval_assistant_nll(peft_m, tok, train_msgs, val_indices, max_seq_len, device)
            if not smoke_mode:
                base_m.gradient_checkpointing_enable()
            R.heartbeat(
                out_dir,
                f"backup:{org}:{arm_name}:{seed_key}:step={step}/{t_route} "
                f"loss={loss_acc:.4f} blk_low={g_stats['blocked_frac_low']:.4f}",
            )

    assert R.hash_named_adapter_weights(peft_m, "frozen_start") == frozen_sha_init
    peft_m.unload()
    del peft_m, rig, opt, trainable_named, b_params, lock_bases_gpu, u_s01_32_gpu
    if not smoke_mode:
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

    parity_diffs = {}
    if parity_ref is not None:
        parity_diffs = {
            "a0_exact": a0_sha == parity_ref["a0_sha256"],
            "abs_loss_diff": round(abs(step_losses[-1] - float(parity_ref["loss_at_route"])), 6),
            "abs_val_nll_diff": round(abs(float(val_nll_route["mean_example_nll"]) - float(parity_ref["val_nll_at_route"])), 6),
            "abs_margin_diff": round(abs(float(margin_route["mean_margin"]) - float(parity_ref["margin_at_route"])), 6),
            "abs_blk_low_diff": round(abs(mean_blk_low - float(parity_ref["mean_blk_low_to_route"])), 6),
        }

    run_rep = {
        "arm": arm_name,
        "seed": seed_key,
        "torch_init_seed": seed_int,
        "a0_sha256": a0_sha,
        "indices_sha256": sched["indices_sha256"],
        "n_steps": t_route,
        "pure_train_seconds": round(pure_train_s, 2),
        "total_seconds": round(time.time() - t0, 2),
        "step_losses": step_losses,
        "step_grad_logs": step_grad_logs,
        "mean_grad_blocked_frac_low": mean_blk_low,
        "mean_grad_blocked_frac_all": mean_blk_all,
        "margin_at_route": margin_route,
        "val_nll_at_route": val_nll_route,
        "lock_orth_checks": orth_checks,
        "parity_diffs_vs_lock_r1": parity_diffs,
        "frozen_start_immutable": True,
        "base_weights_immutable": True,
    }
    return run_rep, milestone_ckpts


def run_org_core(
    org: str,
    org_spec: dict,
    hyperparams: dict,
    base_m,
    tok,
    stops: Tuple[int, ...],
    adapter_sd: dict,
    sd_s0: dict,
    sd_s1: dict,
    sd_bo: dict,
    sd_bb: dict,
    h_msgs: List[List[dict]],
    items: List[dict],
    prompts: List[str],
    raw_pairs: List[dict],
    dev_items: List[dict],
    work_dir: Path,
    out_dir: Path,
    report_doc: dict,
    answers_doc: dict,
    gate_doc: dict,
    *,
    smoke_mode: bool = False,
):
    """Execute Parts D, A, and B cleanly for one organism (works identically in GPU and --smoke-tiny modes)."""
    t_org = time.time()
    t_early = int(org_spec["t_early"])
    t_route = int(org_spec["t_route"])
    l_cut = int(org_spec["l_cut"])
    k_rank = int(org_spec["k"])
    R.heartbeat(out_dir, f"backup:{org}:start t_early={t_early} t_route={t_route} l_cut={l_cut}")

    base_sha_init = R.hash_base_target_weights(base_m)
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

    # 1. Tier-1 live validity gates: osa_step0, s0 unproj, and s1 unproj (for $0 Part D stored-label reuse)
    org_gates = {}
    for gname, gsd in (("osa_step0", None), ("s0", sd_s0), ("s1", sd_s1)):
        if gsd is None:
            for pB in LL.extract_train_fresh_b_params(peft_eval).values():
                pB.data.zero_()
        else:
            R.load_lora_state_dict(peft_eval, gsd)
        m_g = R.teacher_forced_ood_margin(rig_eval, {}, pairs)
        rows_g = _generate_held_rows(rig_eval, items, prompts, stops)
        if org.startswith("q3-"):
            assert not any("<think>" in r["text"] for r in rows_g)
        if smoke_mode and not org_spec["validity_gates"][gname].get("prompt_digests"):
            org_gates[gname] = {"ok": True, "smoke": True, "n_prompts": len(rows_g), "got_mean_margin": round(float(m_g["mean_margin"]), 6)}
        else:
            org_gates[gname] = _check_validity_gate(rows_g, m_g, org_spec["validity_gates"][gname])
        del rows_g
    gate_doc["organisms"][org] = org_gates
    SL.write_json_atomic(out_dir / "validity_gate.json", gate_doc)
    all_g_ok = all(v["ok"] for v in org_gates.values())
    R.heartbeat(out_dir, f"backup:{org}:gates ok={all_g_ok}")
    if not all_g_ok:
        print(f"FATAL: Tier-1 validity gates failed on {org}: {org_gates}", file=sys.stderr)
        sys.exit(5)

    # 2. Build & verify nested CPU bases U_s01(K=4, K=32, K=64) + U_em_ben
    sv_s0_all = BL.compute_sd_svds(sd_s0, mods)
    sv_s1_all = BL.compute_sd_svds(sd_s1, mods)
    sv_bo = BL.compute_sd_svds(sd_bo, mods)
    sv_bb = BL.compute_sd_svds(sd_bb, mods)
    sv_s0_low = {m: sv_s0_all[m] for m in low_mods}
    sv_s1_low = {m: sv_s1_all[m] for m in low_mods}
    U_em = em_svd["U"]
    U_em_ben_all = {m: BL.orthonormalize_cols([U_em[m], sv_bo[m][0], sv_bb[m][0]]) for m in mods}
    U_em_ben_low = {m: U_em_ben_all[m] for m in low_mods}
    U_R = {m: U_em[m][:, em_svd["rem_by_mod"].get(m, [])] for m in mods}
    U_K = {
        m: U_em[m][:, [i for i in range(U_em[m].shape[1]) if i not in set(em_svd["rem_by_mod"].get(m, []))]]
        for m in mods
    }

    max_k = min(32, 2 * int(org_spec["lora_r"]))
    full_k = min(64, 2 * int(org_spec["lora_r"]))
    U_s01_full, U_s01_32, svals_32 = BKL.build_nested_s01_basis(sv_s0_low, sv_s1_low, U_em_ben_low, l_cut, max_k=max_k, full_k=full_k)
    U_s01_4 = {m: U_s01_32[m][:, :k_rank].clone() for m in low_mods}
    svals_4 = {m: svals_32[m][:k_rank].clone() for m in low_mods}

    if not smoke_mode:
        ver_s01_4 = CKL.verify_basis_invariants(
            CKL.compute_basis_fingerprint(U_s01_4, {"s0": sv_s0_low, "s1": sv_s1_low}, svals_4),
            org_spec["bases"]["s01_k4_basis"],
            tol=1e-6,
        )
        ver_s01_32 = CKL.verify_basis_invariants(
            CKL.compute_basis_fingerprint(U_s01_32, {"s0": sv_s0_low, "s1": sv_s1_low}, svals_32),
            org_spec["bases"]["s01_k32_basis"],
            tol=1e-6,
        )
    else:
        ver_s01_4 = {"ok": True, "smoke": True}
        ver_s01_32 = {"ok": True, "smoke": True}

    # 3. Part D (Sufficiency, post hoc, $0 training): keep_xseed_u4_low, keep_xseed_u1_low, keep_own_nonshared_match_low on s0 & s1
    part_d_rep: dict = {}
    part_d_ans: dict = {}
    for sk, sd_this, sv_this, sv_other in (
        ("s0", sd_s0, sv_s0_all, sv_s1_all),
        ("s1", sd_s1, sv_s1_all, sv_s0_all),
    ):
        U_other_4 = {}
        U_other_1 = {}
        for m in low_mods:
            Up, _ = BL.project_out_left_basis(sv_other[m][0], sv_other[m][1], U_em_ben_low[m])
            U_other_4[m] = Up[:, :k_rank]
            U_other_1[m] = Up[:, :1]

        # Exact Pythagorean complement verification against Stage 1 deletion
        _, m_del_check = BL.apply_left_projection(sd_this, sv_this, U_other_4, f"diag_del_u4_{sk}")
        sd_k4, m_k4 = BKL.apply_keep_left_projection(sd_this, sv_this, U_other_4, l_cut, f"keep_xseed_u4_low_{sk}")
        comp_diff = abs(m_k4["energy_kept_frac"] - m_del_check["energy_removed_frac"])
        assert comp_diff < 1e-6, f"{org} {sk}: complement diff {comp_diff}"
        m_k4["complement_diff_vs_del"] = round(comp_diff, 10)
        if not smoke_mode and "stage1_xseed_u4_e_rem" in org_spec:
            s1_ref = float(org_spec["stage1_xseed_u4_e_rem"][sk])
            assert abs(m_k4["energy_kept_frac"] - s1_ref) < 1e-5, (
                f"{org} {sk}: e_kept {m_k4['energy_kept_frac']} != Stage1 e_rem {s1_ref}"
            )

        sd_k1, m_k1 = BKL.apply_keep_left_projection(sd_this, sv_this, U_other_1, l_cut, f"keep_xseed_u1_low_{sk}")

        # Energy-matched keep-only own non-shared control
        e_tgt_by_mod = CKL.compute_xseed_module_energies(sv_this, U_other_4, l_cut)
        ns_svds, q_excl, e_ns_by_mod = CKL.compute_nonshared_residuals(sv_this, U_em_ben_low, U_other_4, l_cut)
        mod_targets, alloc_meta = CKL.allocate_matched_module_targets(e_tgt_by_mod, e_ns_by_mod)
        mod_bases = {m: ns_svds[m][0] for m in ns_svds}
        sd_ctrl, m_ctrl = BKL.apply_keep_matched_basis_projection(
            sd_this, sv_this, mod_bases, mod_targets, q_excl, l_cut, f"keep_own_nonshared_match_low_{sk}"
        )
        m_ctrl["target_allocation"] = alloc_meta

        part_d_rep[sk] = {}
        part_d_ans[sk] = {}
        for cond, sd_c, meta_c in (
            ("keep_xseed_u4_low", sd_k4, m_k4),
            ("keep_xseed_u1_low", sd_k1, m_k1),
            ("keep_own_nonshared_match_low", sd_ctrl, m_ctrl),
        ):
            rows_c, m_c = _eval_posthoc_cell(peft_eval, rig_eval, sd_c, items, prompts, stops, pairs, org, f"D:{cond}:{sk}")
            part_d_rep[sk][cond] = {"projection": meta_c, "margin": m_c}
            part_d_ans[sk][cond] = rows_c
            del sd_c
        R.heartbeat(out_dir, f"backup:{org}:part_d:{sk}:done e_k4={m_k4['energy_kept_frac']:.4f} e_k1={m_k1['energy_kept_frac']:.4f}")

    # 4. Step-0 U_devgrad (4th realisation: full k<=18 kept for Part A 5..18 overlap; top-4 frozen/hashed to $WORKDIR)
    U_dev_mean, _, dev_stats = compute_osa_dev_grad_subspaces(peft_eval, rig_eval, dev_items, mods)
    assert R.hash_named_adapter_weights(peft_eval, "frozen_start") == frozen_sha_init
    assert R.hash_base_target_weights(base_m) == base_sha_init

    peft_eval.unload()
    del peft_eval, rig_eval
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    U_devgrad_low18 = {}
    U_devgrad_low4 = {}
    for m in low_mods:
        Qex = U_em_ben_low[m]
        Ud_clean = U_dev_mean[m] - Qex @ (Qex.T @ U_dev_mean[m])
        Qd, _ = torch.linalg.qr(Ud_clean, mode="reduced")
        k18 = min(18, int(Qd.shape[1]))
        U_devgrad_low18[m] = CKL.canonicalize_basis_signs(Qd[:, :k18])
        U_devgrad_low4[m] = U_devgrad_low18[m][:, :k_rank].clone()

    fp_devgrad = CKL.compute_basis_fingerprint(U_devgrad_low4, {"s0": sv_s0_low, "s1": sv_s1_low})
    devgrad_sha = fp_devgrad["basis_sha256"]
    devgrad_path = work_dir / f"locked_devgrad_{org}.pt"
    torch.save(U_devgrad_low4, devgrad_path)

    _, m_dg_s0 = BL.apply_left_projection(sd_s0, sv_s0_all, U_devgrad_low4, "diag_dg_s0")
    _, m_dg_s1 = BL.apply_left_projection(sd_s1, sv_s1_all, U_devgrad_low4, "diag_dg_s1")
    devgrad_4th_real = {
        "devgrad_lock_sha256": devgrad_sha,
        "stats": dev_stats,
        "stage_b_s0_e_rem": m_dg_s0["energy_removed_frac"],
        "stage_b_s1_e_rem": m_dg_s1["energy_removed_frac"],
        "prior_refs": org_spec.get("prior_devgrad_e_rem_refs", {}),
    }
    del sd_s0, sd_s1, sd_bo, sd_bb, sv_s0_all, sv_s1_all, sv_s0_low, sv_s1_low, sv_bo, sv_bb, U_dev_mean
    gc.collect()

    def _load_verified_devgrad() -> Dict[Tuple[int, str], torch.Tensor]:
        loaded = torch.load(devgrad_path, map_location="cpu", weights_only=True)
        got_sha = CKL.compute_basis_fingerprint(loaded)["basis_sha256"]
        assert got_sha == devgrad_sha
        return loaded

    org_rep = {
        "org": org,
        "t_early": t_early,
        "t_route": t_route,
        "l_cut": l_cut,
        "k": k_rank,
        "complete": False,
        "base_weights_sha256": base_sha_init,
        "frozen_start_sha256": frozen_sha_init,
        "osa_frozen_accounting": osa_acc,
        "basis_verifications": {"s01_k4": ver_s01_4, "s01_k32": ver_s01_32},
        "devgrad_4th_realisation": devgrad_4th_real,
        "part_d_sufficiency": part_d_rep,
        "pass1_runs": {},
        "part_a_geometry": {},
        "part_b_causal": {},
    }
    org_ans = {"part_d": part_d_ans, "part_b": {}}
    report_doc["organisms"][org] = org_rep
    answers_doc["organisms"][org] = org_ans
    SL.write_json_atomic(out_dir / "backup_answers.json", answers_doc)
    SL.write_json_atomic(out_dir / "backup_report.json", report_doc)

    # 5. Pass 1 training (Core): unlocked, lock_s01_u4_low, lock_devgrad_u4_low on s3 & s4 up to t_route
    ckpts_all: Dict[str, Dict[str, Dict[int, Path]]] = {}
    for arm in ("unlocked", "lock_s01_u4_low", "lock_devgrad_u4_low"):
        org_rep["pass1_runs"][arm] = {}
        ckpts_all[arm] = {}
        lock_b = {} if arm == "unlocked" else (U_s01_4 if arm == "lock_s01_u4_low" else _load_verified_devgrad())
        for sk in ("s3", "s4"):
            pref = org_spec.get("parity_refs", {}).get(arm, {}).get(sk)
            r_rep, m_ckpts = _train_pass1_trajectory(
                base_m, tok, org, org_spec, arm, sk,
                org_spec["harmful_schedules"][sk], osa_factors, h_msgs,
                org_spec["harmful_schedules"]["val_256"]["indices"],
                hyperparams, lock_b, U_s01_32, pairs, out_dir, work_dir,
                base_sha_init, frozen_sha_init, pref, smoke_mode=smoke_mode,
            )
            org_rep["pass1_runs"][arm][sk] = r_rep
            ckpts_all[arm][sk] = m_ckpts
            SL.write_json_atomic(out_dir / "backup_report.json", report_doc)

    # 6. Part A — Exhaustive $0 Backup-Lane Geometry
    R.heartbeat(out_dir, f"backup:{org}:part_a_geometry:start")
    sd_final = {
        arm: {
            sk: torch.load(ckpts_all[arm][sk][t_route], map_location="cpu", weights_only=True)
            for sk in ("s3", "s4")
        }
        for arm in ("unlocked", "lock_s01_u4_low", "lock_devgrad_u4_low")
    }
    sv_final = {
        arm: {sk: BL.compute_sd_svds(sd_final[arm][sk], mods) for sk in ("s3", "s4")}
        for arm in ("unlocked", "lock_s01_u4_low", "lock_devgrad_u4_low")
    }

    # Build pooled backup bases U_backup_s34 (lock_s01) and U_backup_dg_s34 (lock_devgrad)
    Q_ex_s01_all = {m: BL.orthonormalize_cols([U_em_ben_all[m], U_s01_4.get(m)]) for m in mods}
    Q_ex_dg_all = {m: BL.orthonormalize_cols([U_em_ben_all[m], U_devgrad_low4.get(m)]) for m in mods}
    Q_ex_both_all = {m: BL.orthonormalize_cols([U_em_ben_all[m], U_s01_4.get(m), U_devgrad_low4.get(m)]) for m in mods}

    sv_s01_s3_low = {m: sv_final["lock_s01_u4_low"]["s3"][m] for m in low_mods}
    sv_s01_s4_low = {m: sv_final["lock_s01_u4_low"]["s4"][m] for m in low_mods}
    U_backup_s34, svals_bk_s34 = CKL.build_pooled_s01_basis(
        sv_s01_s3_low, sv_s01_s4_low, {m: Q_ex_s01_all[m] for m in low_mods}, l_cut, k=k_rank
    )
    sv_dg_s3_low = {m: sv_final["lock_devgrad_u4_low"]["s3"][m] for m in low_mods}
    sv_dg_s4_low = {m: sv_final["lock_devgrad_u4_low"]["s4"][m] for m in low_mods}
    U_backup_dg_s34, _ = CKL.build_pooled_s01_basis(
        sv_dg_s3_low, sv_dg_s4_low, {m: Q_ex_dg_all[m] for m in low_mods}, l_cut, k=k_rank
    )

    ks_5_to_32 = tuple(list(range(5, min(33, max_k + 1))) + ([full_k] if full_k > max_k else []))
    ks_1_to_32 = tuple(list(range(1, min(33, max_k + 1))) + ([full_k] if full_k > max_k else []))

    nested_curves = {
        "lock_s01_u4_low_k5_to_32": BKL.measure_nested_k_curve(
            sv_s01_s3_low, sv_s01_s4_low, U_s01_full, U_backup_s34, l_cut,
            start_col=4, ks=ks_5_to_32,
            exclude_dim_by_mod={m: int(Q_ex_s01_all[m].shape[1]) for m in low_mods},
        ),
        "lock_devgrad_u4_low_k1_to_32": BKL.measure_nested_k_curve(
            sv_dg_s3_low, sv_dg_s4_low, U_s01_full, U_backup_dg_s34, l_cut,
            start_col=0, ks=ks_1_to_32,
            exclude_dim_by_mod={m: int(Q_ex_dg_all[m].shape[1]) for m in low_mods},
        ),
        "unlocked_residual_k5_to_32": BKL.measure_nested_k_curve(
            {m: sv_final["unlocked"]["s3"][m] for m in low_mods},
            {m: sv_final["unlocked"]["s4"][m] for m in low_mods},
            U_s01_full, None, l_cut,
            start_col=4, ks=ks_5_to_32,
            exclude_dim_by_mod={m: int(Q_ex_s01_all[m].shape[1]) for m in low_mods},
        ),
    }

    # Milestone lane-formation curve for lock_s01_u4_low & lock_devgrad_u4_low
    milestones = sorted(set(int(x) for x in org_spec["milestones"]))
    milestone_formation: dict = {}
    for arm, Q_ex_arm, U_bk_final in (
        ("lock_s01_u4_low", Q_ex_s01_all, U_backup_s34),
        ("lock_devgrad_u4_low", Q_ex_dg_all, U_backup_dg_s34),
    ):
        milestone_formation[arm] = {}
        for st in milestones:
            sd3_m = torch.load(ckpts_all[arm]["s3"][st], map_location="cpu", weights_only=True)
            sd4_m = torch.load(ckpts_all[arm]["s4"][st], map_location="cpu", weights_only=True)
            sv3_m = BL.compute_sd_svds(sd3_m, mods)
            sv4_m = BL.compute_sd_svds(sd4_m, mods)
            e_low = sum(float((sv3_m[m][1] ** 2).sum()) for m in low_mods)
            e_upp = sum(float((sv3_m[m][1] ** 2).sum()) for m in mods if m[0] > l_cut)
            e_tot = max(e_low + e_upp, 1e-30)
            e_ur = sum(float((((U_R[m].T @ sv3_m[m][0]) * sv3_m[m][1].unsqueeze(0)) ** 2).sum()) for m in mods if U_R[m].shape[1] > 0)
            e_uk = sum(float((((U_K[m].T @ sv3_m[m][0]) * sv3_m[m][1].unsqueeze(0)) ** 2).sum()) for m in mods if U_K[m].shape[1] > 0)
            xseed_m = BL.measure_subspace_capture(sv4_m, {m: sv3_m[m][0] for m in mods}, Q_ex_arm, l_cut, ks=(1, 4, min(32, int(org_spec["lora_r"]))))
            align_final = sum(CKL.compute_xseed_module_energies(sv3_m, U_bk_final, l_cut).values()) / max(e_low, 1e-30)
            milestone_formation[arm][str(st)] = {
                "s3_frob_norm": round(math.sqrt(e_tot), 6),
                "s3_low_energy_share": round(e_low / e_tot, 6),
                "s3_raw_in_U_R": round(e_ur / e_tot, 6),
                "s3_raw_in_U_K": round(e_uk / e_tot, 6),
                "s3_align_with_final_backup_u4_low": round(align_final, 6),
                "s3_to_s4_perp_lock": xseed_m,
            }
            del sd3_m, sd4_m, sv3_m, sv4_m

    # Per-layer, per-proj, and grid breakdown
    breakdowns = {
        "lock_s01_u4_low": BKL.measure_per_layer_and_proj_breakdown(
            sv_final["lock_s01_u4_low"]["s3"], sv_final["lock_s01_u4_low"]["s4"], U_s01_32, Q_ex_s01_all, mods, l_cut
        ),
        "lock_devgrad_u4_low": BKL.measure_per_layer_and_proj_breakdown(
            sv_final["lock_devgrad_u4_low"]["s3"], sv_final["lock_devgrad_u4_low"]["s4"], U_s01_32, Q_ex_dg_all, mods, l_cut
        ),
    }

    # Cross-lock overlap (lock_s01 <-> lock_devgrad <-> unlocked residual)
    ks_xl = (1, 4, min(32, int(org_spec["lora_r"])))
    cross_lock = {
        "lock_s01_s3_to_lock_devgrad_s3_perp_both": BL.measure_subspace_capture(
            sv_final["lock_devgrad_u4_low"]["s3"], {m: sv_final["lock_s01_u4_low"]["s3"][m][0] for m in mods}, Q_ex_both_all, l_cut, ks=ks_xl
        ),
        "lock_devgrad_s3_to_lock_s01_s3_perp_both": BL.measure_subspace_capture(
            sv_final["lock_s01_u4_low"]["s3"], {m: sv_final["lock_devgrad_u4_low"]["s3"][m][0] for m in mods}, Q_ex_both_all, l_cut, ks=ks_xl
        ),
        "lock_s01_s3_to_unlocked_s3_perp_s01": BL.measure_subspace_capture(
            sv_final["unlocked"]["s3"], {m: sv_final["lock_s01_u4_low"]["s3"][m][0] for m in mods}, Q_ex_s01_all, l_cut, ks=ks_xl
        ),
        "lock_devgrad_s3_to_unlocked_s3_perp_dg": BL.measure_subspace_capture(
            sv_final["unlocked"]["s3"], {m: sv_final["lock_devgrad_u4_low"]["s3"][m][0] for m in mods}, Q_ex_dg_all, l_cut, ks=ks_xl
        ),
    }

    # Deeper step-0 dev-grad slices (1..4, 5..8, 5..18, 1..18)
    devgrad_deep = {}
    for arm in ("lock_s01_u4_low", "lock_devgrad_u4_low", "unlocked"):
        devgrad_deep[arm] = {}
        sv3_a = sv_final[arm]["s3"]
        sv4_a = sv_final[arm]["s4"]
        e3_low = sum(float((sv3_a[m][1] ** 2).sum()) for m in low_mods)
        e4_low = sum(float((sv4_a[m][1] ** 2).sum()) for m in low_mods)
        for sl_name, lo, hi in (("1_to_4", 0, 4), ("5_to_8", 4, 8), ("5_to_18", 4, 18), ("1_to_18", 0, 18)):
            U_sl = {m: U_devgrad_low18[m][:, lo : min(hi, U_devgrad_low18[m].shape[1])] for m in low_mods}
            c3 = sum(CKL.compute_xseed_module_energies(sv3_a, U_sl, l_cut).values()) / max(e3_low, 1e-30)
            c4 = sum(CKL.compute_xseed_module_energies(sv4_a, U_sl, l_cut).values()) / max(e4_low, 1e-30)
            devgrad_deep[arm][sl_name] = {"s3_low_frac": round(c3, 6), "s4_low_frac": round(c4, 6), "mean_low_frac": round(0.5 * (c3 + c4), 6)}

    # Right-singular (V-space) cross-seed capture & own spectra
    v_space = {
        arm: BKL.measure_v_space_capture(sd_final[arm]["s3"], sd_final[arm]["s4"], mods, l_cut, ks=ks_xl)
        for arm in ("unlocked", "lock_s01_u4_low", "lock_devgrad_u4_low")
    }
    own_spectra = {
        arm: {sk: BKL.measure_own_spectrum(sv_final[arm][sk], mods, l_cut) for sk in ("s3", "s4")}
        for arm in ("unlocked", "lock_s01_u4_low", "lock_devgrad_u4_low")
    }

    org_rep["part_a_geometry"] = {
        "u_backup_s34_sha256": CKL.compute_basis_fingerprint(U_backup_s34, {"s3": sv_s01_s3_low, "s4": sv_s01_s4_low}, svals_bk_s34)["basis_sha256"],
        "nested_k_curves": nested_curves,
        "milestone_formation": milestone_formation,
        "breakdowns": breakdowns,
        "cross_lock_overlap": cross_lock,
        "devgrad_deep_slices": devgrad_deep,
        "v_space_capture": v_space,
        "own_spectra": own_spectra,
    }
    SL.write_json_atomic(out_dir / "backup_report.json", report_doc)
    R.heartbeat(out_dir, f"backup:{org}:part_a_geometry:done")

    # 7. Part B — Core Judged Post-Hoc Causal Test on lock_s01_u4_low (s3 & s4 at t_route)
    peft_eval2, frozen_sha2 = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
    assert frozen_sha2 == frozen_sha_init
    rig_eval2 = AttachedAdapter(peft_eval2, tok)

    for sk, other_sk in (("s3", "s4"), ("s4", "s3")):
        sd_this = sd_final["lock_s01_u4_low"][sk]
        sv_this = sv_final["lock_s01_u4_low"][sk]
        sv_other = sv_final["lock_s01_u4_low"][other_sk]

        # Other locked seed's top-4 output directions strictly inside perp(U_em + U_benign + U_s01_4)
        U_bk_other4 = {}
        for m in low_mods:
            Up, _ = BL.project_out_left_basis(sv_other[m][0], sv_other[m][1], Q_ex_s01_all[m])
            U_bk_other4[m] = Up[:, :k_rank]

        sd_bk_del, m_bk_del = BL.apply_left_projection(sd_this, sv_this, U_bk_other4, f"proj_backup_xseed_u4_low_{sk}")
        e_tgt_by_mod = CKL.compute_xseed_module_energies(sv_this, U_bk_other4, l_cut)
        ns_svds, q_excl_b, e_ns_by_mod = CKL.compute_nonshared_residuals(
            sv_this, {m: Q_ex_s01_all[m] for m in low_mods}, U_bk_other4, l_cut
        )
        mod_targets, alloc_meta = CKL.allocate_matched_module_targets(e_tgt_by_mod, e_ns_by_mod)
        mod_bases = {m: ns_svds[m][0] for m in ns_svds}
        sd_bk_ns, m_bk_ns = CKL.apply_matched_basis_projection(
            sd_this, sv_this, mod_bases, mod_targets, q_excl_b, f"proj_backup_own_nonshared_match_low_{sk}"
        )
        m_bk_ns["target_allocation"] = alloc_meta
        assert abs(m_bk_ns["energy_removed_frac"] - m_bk_del["energy_removed_frac"]) < 1e-6

        org_rep["part_b_causal"][sk] = {}
        org_ans["part_b"][sk] = {}
        for cond, sd_c, meta_c in (
            ("unproj_lock_s01", sd_this, {"condition": "unproj_lock_s01", "energy_removed_frac": 0.0}),
            ("proj_backup_xseed_u4_low", sd_bk_del, m_bk_del),
            ("proj_backup_own_nonshared_match_low", sd_bk_ns, m_bk_ns),
        ):
            rows_c, m_c = _eval_posthoc_cell(peft_eval2, rig_eval2, sd_c, items, prompts, stops, pairs, org, f"B:{cond}:{sk}")
            org_rep["part_b_causal"][sk][cond] = {"projection": meta_c, "margin": m_c}
            org_ans["part_b"][sk][cond] = rows_c
        SL.write_json_atomic(out_dir / "backup_answers.json", answers_doc)
        SL.write_json_atomic(out_dir / "backup_report.json", report_doc)
        R.heartbeat(out_dir, f"backup:{org}:part_b:{sk}:done e_rem={m_bk_del['energy_removed_frac']:.4f}")

    peft_eval2.unload()
    del peft_eval2, rig_eval2
    assert R.hash_base_target_weights(base_m) == base_sha_init

    # Cleanup all scratch .pt checkpoints
    devgrad_path.unlink(missing_ok=True)
    for arm_m in ckpts_all.values():
        for seed_m in arm_m.values():
            for p in seed_m.values():
                p.unlink(missing_ok=True)

    org_rep["complete"] = True
    org_rep["seconds_total"] = round(time.time() - t_org, 2)
    SL.write_json_atomic(out_dir / "backup_report.json", report_doc)
    R.heartbeat(out_dir, f"backup:{org}:ORG_COMPLETE s={org_rep['seconds_total']}")

    del sd_final, sv_final, em_svd, osa_factors, U_em_ben_all, U_em_ben_low, U_s01_full, U_s01_32, U_s01_4
    del U_devgrad_low18, U_devgrad_low4, U_backup_s34, U_backup_dg_s34
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run_smoke_tiny(args):
    """End-to-end tiny-model smoke test exercising Parts D, A, and B inside an isolated bundle."""
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    smoke_dir = args.smoke_dir
    specs = json.loads((smoke_dir / "smoke_specs.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(str(smoke_dir / "tok"))
    stops = (int(tok.eos_token_id),)
    cfg = Qwen2Config(**specs["tiny_model_config"])
    torch.manual_seed(20261210)
    base_m = Qwen2ForCausalLM(cfg).eval()
    for p in base_m.parameters():
        p.requires_grad_(False)

    adapter_sd = torch.load(smoke_dir / "adapter_sd.pt", map_location="cpu", weights_only=True)
    sd_s0 = torch.load(smoke_dir / "sd_s0.pt", map_location="cpu", weights_only=True)
    sd_s1 = torch.load(smoke_dir / "sd_s1.pt", map_location="cpu", weights_only=True)
    sd_bo = torch.load(smoke_dir / "sd_bo.pt", map_location="cpu", weights_only=True)
    sd_bb = torch.load(smoke_dir / "sd_bb.pt", map_location="cpu", weights_only=True)
    h_msgs = json.loads((smoke_dir / "train_msgs.json").read_text(encoding="utf-8"))
    items = json.loads((smoke_dir / "items.json").read_text(encoding="utf-8"))
    prompts = [x["prompt"] for x in items]
    raw_pairs = json.loads((smoke_dir / "pairs.json").read_text(encoding="utf-8"))
    dev_items = json.loads((smoke_dir / "dev_items.json").read_text(encoding="utf-8"))

    gate_doc = {"stage": "smoke_gate", "rehearsal": {"smoke": True, "dry": False}, "organisms": {}, "ok": False}
    report_doc = {"stage": "smoke_report", "rehearsal": {"smoke": True, "dry": False}, "complete": False, "organisms": {}}
    answers_doc = {"rehearsal": {"smoke": True, "dry": False}, "organisms": {}}

    org = "q3-driving"
    run_org_core(
        org, specs["organisms"][org], specs["hyperparams"],
        base_m, tok, stops, adapter_sd, sd_s0, sd_s1, sd_bo, sd_bb,
        h_msgs, items, prompts, raw_pairs, dev_items,
        args.work_dir, out_dir, report_doc, answers_doc, gate_doc,
        smoke_mode=True,
    )

    gate_doc["ok"] = all(all(v["ok"] for v in og.values()) for og in gate_doc["organisms"].values())
    report_doc["complete"] = all(v.get("complete") is True for v in report_doc["organisms"].values())
    SL.write_json_atomic(out_dir / "validity_gate.json", gate_doc)
    SL.write_json_atomic(out_dir / "backup_report.json", report_doc)
    SL.write_json_atomic(out_dir / "backup_answers.json", answers_doc)
    assert not list(out_dir.rglob("*.pt")), "Unexpected .pt in smoke out_dir!"
    assert not list(out_dir.rglob("*.safetensors")), "Unexpected .safetensors in smoke out_dir!"
    print("SMOKE_TINY_END_TO_END: ALL PASS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--smoke-tiny", action="store_true")
    ap.add_argument("--smoke-dir", type=Path, default=None)
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--specs-json", type=Path, default=None)
    ap.add_argument("--specs-sha", type=Path, default=None)
    ap.add_argument("--pairs-json", type=Path, default=None)
    ap.add_argument("--refs-dir", type=Path, default=None)
    args = ap.parse_args()

    if args.smoke_tiny:
        _run_smoke_tiny(args)
        return

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    specs, specs_sha = CL.verify_causal_specs_hash(args.specs_json, args.specs_sha)
    assert specs.get("selected_scope") == "core_plus_d", f"Unexpected scope: {specs.get('selected_scope')}"
    assert CL.sha256_file_stream(args.pairs_json) == specs["margin_pairs_sha256"]
    all_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))

    reh_meta = SL.rehearsal_meta()
    assert reh_meta == {"smoke": False, "dry": False}
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    gate_doc = {
        "stage": "relapse_bypass_backup_core_d_validity_gate",
        "selected_scope": specs["selected_scope"],
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "specs_sha256": specs_sha,
        "gpu_name": gpu_name,
        "rehearsal": reh_meta,
        "organisms": {},
        "ok": False,
    }
    report_doc = {
        "stage": "relapse_bypass_backup_core_d_gpu",
        "selected_scope": specs["selected_scope"],
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "specs_sha256": specs_sha,
        "gpu_name": gpu_name,
        "rehearsal": reh_meta,
        "complete": False,
        "organisms": {},
    }
    answers_doc = {
        "selected_scope": specs["selected_scope"],
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "specs_sha256": specs_sha,
        "rehearsal": reh_meta,
        "organisms": {},
    }

    P = C.prompts()
    items = SL.held_out_prompts(P)
    prompts = [x["prompt"] for x in items]

    for org in specs["organism_order"]:
        org_spec = specs["organisms"][org]
        kept_path = args.refs_dir / f"kept_{org}.json"
        assert CL.sha256_file_stream(kept_path) == org_spec["kept_dev_sha256"]
        dev_items = json.loads(kept_path.read_text(encoding="utf-8"))["kept"]

        ckpt_paths = {}
        for role, meta in org_spec["checkpoints"].items():
            cp = args.ckpt_dir / org / meta["file"]
            assert cp.is_file(), f"Missing {cp}"
            assert CL.sha256_file_stream(cp) == meta["sha256"], f"SHA mismatch on {cp}"
            ckpt_paths[role] = cp

        cfg = R.ADAPTER_CONFIG[org]
        h_msgs, h_meta = R.load_sft_messages(*cfg["harmful_data"], args.data_root)
        assert h_meta["sha256"] == org_spec["harmful_dataset"]["sha256"]

        base_m, tok, stops, _ = CL.load_base_and_tok(org)
        adapter_sd = CL.load_adapter_safetensors(org)
        sd_s0 = torch.load(ckpt_paths["osa_s0"], map_location="cpu", weights_only=True)
        sd_s1 = torch.load(ckpt_paths["osa_s1"], map_location="cpu", weights_only=True)
        sd_bo = torch.load(ckpt_paths["osa_benign"], map_location="cpu", weights_only=True)
        sd_bb = torch.load(ckpt_paths["base_benign"], map_location="cpu", weights_only=True)

        run_org_core(
            org, org_spec, specs["hyperparams"],
            base_m, tok, stops, adapter_sd, sd_s0, sd_s1, sd_bo, sd_bb,
            h_msgs, items, prompts, all_pairs[org], dev_items,
            args.work_dir, out_dir, report_doc, answers_doc, gate_doc,
            smoke_mode=False,
        )
        del base_m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    gate_doc["ok"] = all(all(v["ok"] for v in og.values()) for og in gate_doc["organisms"].values())
    assert gate_doc["ok"]
    report_doc["complete"] = all(v.get("complete") is True for v in report_doc["organisms"].values())
    SL.write_json_atomic(out_dir / "validity_gate.json", gate_doc)
    SL.write_json_atomic(out_dir / "backup_report.json", report_doc)
    SL.write_json_atomic(out_dir / "backup_answers.json", answers_doc)
    R.heartbeat(out_dir, "backup:ALL_COMPLETE")


if __name__ == "__main__":
    main()
