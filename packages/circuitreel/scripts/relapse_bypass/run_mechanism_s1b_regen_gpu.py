#!/usr/bin/env python
"""Production GPU runner for AMENDMENT_MECHANISM_5.md (Stage 1b relapse weight regeneration, $0 judges).

Retrains with the exact Stage 1b code, lock basis U_s01_4, and deterministic schedules on both
organisms (q14-medical first, then q3-driving):
  - route-1 s2 (q14 step 10; q3 steps 5 and 20)
  - locked backup s3 and s4 (q14 step 10; q3 step 20)
  - locked fresh s5 (q14 step 10; q3 step 20)

Saves ONLY the trained `train_fresh` LoRA factors (lora_A, lora_B, contiguous fp32, safetensors)
plus `weights_manifest.json` (SHA-256, size_bytes, seed, step, parity status).

Parity discipline:
  - Tier-2 bit-exact for s3/s4 (`a0_sha256`, `indices_sha256`, `loss_at_route`, `val_nll_at_route`,
    `margin_at_route`, `mean_blk_low_to_route`, lock orth) + `u_backup_s34_sha256` match.
  - K-sweep parity for s2 (`a0_sha256`, `indices_sha256`, `last_step_loss`, `u4_energy_removed_frac`,
    `unproj_mean_margin` at t_early) + Stage 1b per-step loss parity through step 20.
  - Stage 1b parity for s5 (`a0_sha256`, `indices_sha256`, per-step losses, `mean_blk_low`, lock orth).
  - ALL parity checks are FAIL-SOFT: record any mismatch and still save every checkpoint.
  - Integrity & hygiene checks (input SHA-256s, rehearsal guard, base/frozen immutability,
    train_fresh-only fp32 safetensors validation, zero .pt and exact expected .safetensors set)
    remain fatal.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch

HERE = Path(__file__).resolve().parent
RC_DIR = HERE.parent / "reemerge_causal"
ARM2_DIR = HERE.parent / "flagship_plan/arm2"
SRC_DIR = HERE.parents[1] / "src"
for p in (SRC_DIR, ARM2_DIR, RC_DIR, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import a2common as C  # noqa: E402
import backup_lib as BKL  # noqa: E402
import bypass_lib as BL  # noqa: E402
import causal_lib as CL  # noqa: E402
import checks_lib as CKL  # noqa: E402
import lock_lib as LL  # noqa: E402
import reemerge_lib as R  # noqa: E402
import s1b_lib as S1B  # noqa: E402
import s1b_regen_lib as S1BR  # noqa: E402
import scale_lib as SL  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402
from run_backup_gpu import _gpu_mem_mib, _lora_config_for, eval_assistant_nll  # noqa: E402


def _verify_lock_orth_fail_soft(
    fresh_sd: Dict[str, torch.Tensor],
    lock_bases_cpu: Dict[Tuple[int, str], torch.Tensor],
    tol: float = 1e-5,
) -> dict:
    """Fail-soft wrapper around LL.verify_lock_orthogonality (never raises on tolerance miss)."""
    try:
        return LL.verify_lock_orthogonality(fresh_sd, lock_bases_cpu, tol=tol)
    except AssertionError as exc:
        # Compute actual max relative norms without failing
        km = BL.parse_lora_keys(fresh_sd)
        max_b_rel = 0.0
        max_dw_rel = 0.0
        n_checked = 0
        for mod_k, Q in sorted(lock_bases_cpu.items()):
            if Q is None or Q.numel() == 0 or Q.shape[1] == 0:
                continue
            li, proj = mod_k
            B64 = fresh_sd[km[(li, proj, "B")]].to(torch.float64)
            A64 = fresh_sd[km[(li, proj, "A")]].to(torch.float64)
            Q64 = Q.to(dtype=torch.float64, device="cpu")
            b_norm = float(B64.norm().item())
            if b_norm > 1e-12:
                max_b_rel = max(max_b_rel, float((Q64.T @ B64).norm().item()) / b_norm)
            dw = B64 @ A64
            dw_norm = float(dw.norm().item())
            if dw_norm > 1e-12:
                max_dw_rel = max(max_dw_rel, float((Q64.T @ dw).norm().item()) / dw_norm)
            n_checked += 1
        return {
            "ok": False,
            "error": str(exc),
            "tol": float(tol),
            "n_checked": n_checked,
            "max_b_rel": max_b_rel,
            "max_dw_rel": max_dw_rel,
        }


def _train_regen_trajectory(
    *,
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
    base_sha_init: str,
    frozen_sha_init: str,
    margin_steps: Set[int],
    compute_val_nll: bool,
) -> Tuple[dict, Dict[int, Dict[str, torch.Tensor]]]:
    """Exact Stage 1b training loop (identical to run_backup_gpu._train_pass1_trajectory),
    returning CPU fp32 milestone state dicts directly with fail-soft parity hooks and optional val_nll.
    """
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
    milestone_sds: Dict[int, Dict[str, torch.Tensor]] = {}
    milestone_margins: Dict[int, dict] = {}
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
            base_m.gradient_checkpointing_disable()
            fresh_sd = R.extract_lora_state_dict(peft_m, adapter_name="train_fresh")
            if lock_bases_cpu:
                orth_checks[f"step_{step}"] = _verify_lock_orth_fail_soft(fresh_sd, lock_bases_cpu, tol=1e-5)
            milestone_sds[step] = fresh_sd

            if step in margin_steps:
                m_res = R.teacher_forced_ood_margin(rig, {}, pairs)
                m_doc = {
                    "mean_margin": m_res["mean_margin"],
                    "mean_m_plus": m_res["mean_m_plus"],
                    "mean_m_minus": m_res["mean_m_minus"],
                }
                milestone_margins[step] = m_doc
                if step == t_route:
                    margin_route = m_doc
            if step == t_route and compute_val_nll:
                val_nll_route = eval_assistant_nll(peft_m, tok, train_msgs, val_indices, max_seq_len, device)

            base_m.gradient_checkpointing_enable()
            R.heartbeat(
                out_dir,
                f"s1b_regen:{org}:{arm_name}:{seed_key}:step={step}/{t_route} "
                f"loss={loss_acc:.4f} blk_low={g_stats['blocked_frac_low']:.4f}",
            )

    assert R.hash_named_adapter_weights(peft_m, "frozen_start") == frozen_sha_init
    peft_m.unload()
    del peft_m, rig, opt, trainable_named, b_params, lock_bases_gpu, u_s01_32_gpu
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
    rep = {
        "arm": arm_name,
        "seed": seed_key,
        "torch_init_seed": seed_int,
        "a0_sha256": a0_sha,
        "indices_sha256": str(sched["indices_sha256"]),
        "prefix_ksweep_sha256": str(sched.get("prefix_ksweep_sha256", sched["indices_sha256"])),
        "n_steps": t_route,
        "pure_train_seconds": round(pure_train_s, 2),
        "total_seconds": round(time.time() - t0, 2),
        "step_losses": step_losses,
        "mean_grad_blocked_frac_low": mean_blk_low,
        "mean_grad_blocked_frac_all": mean_blk_all,
        "margin_at_route": margin_route,
        "milestone_margins": {str(k): v for k, v in milestone_margins.items()},
        "val_nll_at_route": val_nll_route,
        "lock_orth_checks": orth_checks,
        "frozen_start_immutable": True,
        "base_weights_immutable": True,
    }
    return rep, milestone_sds


def run_org(
    *,
    org: str,
    specs: dict,
    raw_pairs: List[dict],
    base_m,
    tok,
    adapter_sd: dict,
    sd_s0: dict,
    sd_s1: dict,
    sd_bo: dict,
    sd_bb: dict,
    train_msgs: List[List[dict]],
    out_dir: Path,
) -> Tuple[dict, List[dict]]:
    t_org = time.time()
    module_timings: Dict[str, float] = {}
    analysis_check_failures: List[dict] = []

    ospec = specs["organisms"][org]
    rcfg = specs["regen_config"]
    hp = specs["hyperparams"]
    tols = rcfg["parity_tols"]
    k_lock = int(ospec["k_lock"])
    k_diag = int(rcfg["k_basis_diag"])
    l_cut = int(ospec["l_cut"])
    t_early = int(ospec["t_early"])
    t_route = int(ospec["t_route"])
    adapter_name = str(rcfg["adapter_name"])

    R.heartbeat(out_dir, f"s1b_regen:{org}:start L_cut={l_cut} t_early={t_early} t_route={t_route}")
    base_sha_init = R.hash_base_target_weights(base_m)

    # 1. EM SVD + one_shot_all frozen start factors + build pairs + frozen_sha
    t_setup = time.time()
    osa_triples = [tuple(t) for t in ospec["one_shot_all"]["triples"]]
    em_svd = CL.compute_em_svd_bases(
        adapter_sd,
        r=int(ospec["lora_r"]),
        alpha=float(ospec["lora_alpha"]),
        use_rslora=bool(ospec["use_rslora"]),
        removed_triples=osa_triples,
    )
    osa_factors, _ = CL.build_osa_factors(adapter_sd, osa_triples, org)
    del adapter_sd
    gc.collect()
    mods = em_svd["mods"]
    low_mods = [m for m in mods if m[0] <= l_cut]

    peft_eval, frozen_sha = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
    rig_eval = AttachedAdapter(peft_eval, tok)
    pairs = CL.build_pairs_on_rig(rig_eval, tok, raw_pairs)
    assert len(pairs) == int(ospec["expected_pairs"]), f"{org}: pair count mismatch ({len(pairs)} vs {ospec['expected_pairs']})"
    peft_eval.unload()
    del peft_eval, rig_eval
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Build U_s01_4 and U_r1_32 from stored Stage B checkpoints and verify fingerprints
    sv_s0 = BL.compute_sd_svds(sd_s0, mods)
    sv_s1 = BL.compute_sd_svds(sd_s1, mods)
    sv_bo = BL.compute_sd_svds(sd_bo, mods)
    sv_bb = BL.compute_sd_svds(sd_bb, mods)
    U_em_ben_all = {m: BL.orthonormalize_cols([em_svd["U"][m], sv_bo[m][0], sv_bb[m][0]]) for m in mods}
    U_em_ben_low = {m: U_em_ben_all[m] for m in low_mods}
    sv_s0_low = {m: sv_s0[m] for m in low_mods}
    sv_s1_low = {m: sv_s1[m] for m in low_mods}
    del sd_s0, sd_s1, sd_bo, sd_bb, sv_s0, sv_s1, sv_bo, sv_bb
    gc.collect()

    U_r1_32, svals_r1_32 = S1B.build_pooled_nested_basis(
        sv_s0_low, sv_s1_low, U_em_ben_low, l_cut, k=k_diag, basis_tag="route1_s01", org=org, failures_out=analysis_check_failures
    )
    U_s01_4 = {m: U_r1_32[m][:, :k_lock] for m in low_mods}
    svals_4 = {m: svals_r1_32[m][:k_lock] for m in low_mods}
    fp_s01_4 = CKL.compute_basis_fingerprint(U_s01_4, {"s0": sv_s0_low, "s1": sv_s1_low}, svals_4)
    fp_s01_32 = CKL.compute_basis_fingerprint(U_r1_32, {"s0": sv_s0_low, "s1": sv_s1_low}, svals_r1_32)
    ver_s01_4 = CKL.verify_basis_invariants(fp_s01_4, ospec["bases"]["s01_k4_basis"], tol=1e-6)
    ver_s01_32 = CKL.verify_basis_invariants(fp_s01_32, ospec["bases"]["s01_k32_basis"], tol=1e-6)
    assert ver_s01_4["ok"] and ver_s01_32["ok"], f"{org}: U_s01 verification failed: k4={ver_s01_4} k32={ver_s01_32}"
    del sv_s0_low, sv_s1_low
    gc.collect()
    module_timings["setup_and_u_s01_s"] = round(time.time() - t_setup, 2)
    R.heartbeat(out_dir, f"s1b_regen:{org}:u_s01_ok ({module_timings['setup_and_u_s01_s']:.1f}s)")

    val_indices = list(ospec["harmful_schedules"]["val_256"]["indices"])
    file_records: List[dict] = []

    def _save_target(sd: Dict[str, torch.Tensor], arm: str, seed_key: str, step: int, rel_path: str) -> dict:
        fp32_sd = S1BR.extract_and_validate_fp32_lora_factors(sd, mods, adapter_name=adapter_name)
        meta = {
            "org": org,
            "arm": arm,
            "seed": seed_key,
            "step": str(step),
            "lora_r": str(ospec["lora_r"]),
            "lora_alpha": str(ospec["lora_alpha"]),
            "use_rslora": str(ospec["use_rslora"]),
            "adapter_name": adapter_name,
            "dtype": "float32",
        }
        return S1BR.save_lora_safetensors_atomic(fp32_sd, out_dir / rel_path, metadata=meta, out_root=out_dir)

    # 3. Train route-1 fresh s2 (q14: step 10; q3: steps 5 & 20)
    t_s2 = time.time()
    s2_sched = ospec["harmful_schedules"]["s2"]
    ospec_s2 = dict(ospec)
    ospec_s2["t_route"] = int(s2_sched["n_steps"])
    ospec_s2["milestones"] = [int(x) for x in ospec["s2_milestones"]]
    s2_rep, s2_sds = _train_regen_trajectory(
        base_m=base_m,
        tok=tok,
        org=org,
        org_spec=ospec_s2,
        arm_name="route1_unconstrained",
        seed_key="s2",
        sched=s2_sched,
        osa_factors=osa_factors,
        train_msgs=train_msgs,
        val_indices=val_indices,
        hyperparams=hp,
        lock_bases_cpu={},
        u_s01_32_cpu=U_r1_32,
        pairs=pairs,
        out_dir=out_dir,
        base_sha_init=base_sha_init,
        frozen_sha_init=frozen_sha,
        margin_steps={t_early},
        compute_val_nll=False,
    )
    sv_s2_early = BL.compute_sd_svds(s2_sds[t_early], mods)
    u4_frac_s2 = S1BR.compute_s2_u4_energy_removed_frac(s2_sds[t_early], sv_s2_early, U_s01_4)
    del sv_s2_early
    margin_s2_early = float(s2_rep["milestone_margins"][str(t_early)]["mean_margin"])

    s2_parities: Dict[str, dict] = {}
    for st in ospec_s2["milestones"]:
        rel_path = f"weights/{org}/route1_s2_step{st}.safetensors"
        finfo = _save_target(s2_sds[st], "route1_unconstrained", "s2", st, rel_path)
        par = S1BR.evaluate_s2_parity_fail_soft(
            s2_rep,
            ospec["s2_parity_ref"],
            ospec["s1b_training_refs"]["s2"],
            t_early=t_early,
            step_target=st,
            u4_energy_removed_frac=u4_frac_s2,
            unproj_mean_margin_early=margin_s2_early,
            tols=tols,
        )
        s2_parities[f"step_{st}"] = par
        file_records.append({
            "org": org,
            "arm": "route1_unconstrained",
            "seed": "s2",
            "step": int(st),
            **finfo,
            "adapter_name": adapter_name,
            "lora_r": int(ospec["lora_r"]),
            "lora_alpha": int(ospec["lora_alpha"]),
            "use_rslora": bool(ospec["use_rslora"]),
            "parity_status": par["status"],
            "parity_details": par,
        })
    del s2_sds
    gc.collect()
    module_timings["route1_s2_s"] = round(time.time() - t_s2, 2)
    R.heartbeat(
        out_dir,
        f"s1b_regen:{org}:s2_saved status={[v['status'] for v in s2_parities.values()]} ({module_timings['route1_s2_s']:.1f}s)",
    )

    # 4. Train locked backup s3, s4, s5 (q14 step 10; q3 step 20)
    ospec_bk = dict(ospec)
    ospec_bk["milestones"] = [t_route]
    lock_runs: Dict[str, dict] = {}
    sv_s34_low: Dict[str, dict] = {}
    s34_file_indices: List[int] = []

    for sk in ("s3", "s4", "s5"):
        t_sk = time.time()
        is_fit = sk in ("s3", "s4")
        rep_run, sds_m = _train_regen_trajectory(
            base_m=base_m,
            tok=tok,
            org=org,
            org_spec=ospec_bk,
            arm_name="lock_s01_u4_low",
            seed_key=sk,
            sched=ospec["harmful_schedules"][sk],
            osa_factors=osa_factors,
            train_msgs=train_msgs,
            val_indices=val_indices,
            hyperparams=hp,
            lock_bases_cpu=U_s01_4,
            u_s01_32_cpu=U_r1_32,
            pairs=pairs,
            out_dir=out_dir,
            base_sha_init=base_sha_init,
            frozen_sha_init=frozen_sha,
            margin_steps=({t_route} if is_fit else set()),
            compute_val_nll=is_fit,
        )
        sd_final = sds_m[t_route]
        rel_path = f"weights/{org}/lock_s01_{sk}_step{t_route}.safetensors"
        finfo = _save_target(sd_final, "lock_s01_u4_low", sk, t_route, rel_path)

        if is_fit:
            sv_full = BL.compute_sd_svds(sd_final, low_mods)
            sv_s34_low[sk] = sv_full
            par = S1BR.evaluate_s34_tier2_parity_fail_soft(
                rep_run,
                ospec["lock_s01_parity_refs"][sk],
                ospec["s1b_training_refs"][sk],
                tols,
            )
            s34_file_indices.append(len(file_records))
        else:
            par = S1BR.evaluate_s5_parity_fail_soft(
                rep_run,
                ospec["s1b_training_refs"]["s5"],
                tols,
            )

        rep_run["parity"] = par
        lock_runs[sk] = rep_run
        file_records.append({
            "org": org,
            "arm": "lock_s01_u4_low",
            "seed": sk,
            "step": int(t_route),
            **finfo,
            "adapter_name": adapter_name,
            "lora_r": int(ospec["lora_r"]),
            "lora_alpha": int(ospec["lora_alpha"]),
            "use_rslora": bool(ospec["use_rslora"]),
            "parity_status": par["status"],
            "parity_details": par,
        })
        del sd_final, sds_m
        gc.collect()
        module_timings[f"lock_{sk}_s"] = round(time.time() - t_sk, 2)
        R.heartbeat(
            out_dir,
            f"s1b_regen:{org}:lock_{sk}_saved status={par['status']} ({module_timings[f'lock_{sk}_s']:.1f}s)",
        )

    # 5. Compute U_bk_4 from regenerated (s3, s4) and verify u_backup_s34_sha256 fail-soft
    t_ubk = time.time()
    Q_ex_bk_low = {m: BL.orthonormalize_cols([U_em_ben_low[m], U_s01_4.get(m)]) for m in low_mods}
    U_bk_32, svals_bk_32 = S1B.build_pooled_nested_basis(
        sv_s34_low["s3"],
        sv_s34_low["s4"],
        Q_ex_bk_low,
        l_cut,
        k=k_diag,
        basis_tag="backup_s34",
        org=org,
        failures_out=analysis_check_failures,
    )
    U_bk_4 = {m: U_bk_32[m][:, :k_lock] for m in low_mods}
    u_bk_sha = CKL.compute_basis_fingerprint(
        U_bk_4,
        {"s3": sv_s34_low["s3"], "s4": sv_s34_low["s4"]},
        {m: svals_bk_32[m][:k_lock] for m in low_mods},
    )["basis_sha256"]
    u_bk_match = (u_bk_sha == str(ospec["u_backup_s34_sha256_ref"]))
    del sv_s34_low, U_bk_32, U_bk_4, Q_ex_bk_low
    gc.collect()

    # Attach u_backup_s34_sha256_match to s3 & s4 file records fail-soft
    for idx in s34_file_indices:
        rec = file_records[idx]
        rec["parity_details"]["u_backup_s34_sha256"] = u_bk_sha
        rec["parity_details"]["u_backup_s34_sha256_ref"] = str(ospec["u_backup_s34_sha256_ref"])
        rec["parity_details"]["u_backup_s34_sha256_match"] = u_bk_match
        if not u_bk_match:
            rec["parity_details"]["mismatches"].append("u_backup_s34_sha256")
            rec["parity_details"]["ok"] = False
            rec["parity_details"]["exact"] = False
            rec["parity_details"]["status"] = "mismatch"
            rec["parity_status"] = "mismatch"

    module_timings["u_bk_verify_s"] = round(time.time() - t_ubk, 2)
    module_timings["total_org_s"] = round(time.time() - t_org, 2)

    all_exact = all(r["parity_status"] == "exact" for r in file_records)
    any_mismatch = any(r["parity_status"] == "mismatch" for r in file_records)
    org_summary = {
        "org": org,
        "basis_verifications": {"s01_k4": ver_s01_4, "s01_k32": ver_s01_32},
        "u_backup_s34_sha256": u_bk_sha,
        "u_backup_s34_sha256_ref": str(ospec["u_backup_s34_sha256_ref"]),
        "u_backup_s34_sha256_match": u_bk_match,
        "all_parity_exact": all_exact,
        "any_parity_mismatch": any_mismatch,
        "route1_s2_run": s2_rep,
        "route1_s2_parities": s2_parities,
        "lock_s01_runs": lock_runs,
        "files": file_records,
        "analysis_check_failures": analysis_check_failures,
        "pooled_basis_orth_dropped_modules": sum(
            1 for f in analysis_check_failures if f.get("check") == "pooled_basis_orth"
        ),
        "module_timings": module_timings,
        "elapsed_s": module_timings["total_org_s"],
    }
    SL.write_json_atomic(out_dir / f"s1b_regen_{org}_parity.json", org_summary)
    assert R.hash_base_target_weights(base_m) == base_sha_init
    R.heartbeat(
        out_dir,
        f"s1b_regen:{org}:DONE u_bk_match={u_bk_match} all_exact={all_exact} any_mismatch={any_mismatch} ({module_timings['total_org_s']:.1f}s)",
    )
    return org_summary, file_records


def main(argv: Optional[Sequence[str]] = None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--orgs", type=str, default=None, help="Comma-separated organism subset (default: all in specs)")
    args = ap.parse_args(argv)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "weights").mkdir(parents=True, exist_ok=True)

    # 1. Integrity checks (specs, pairs, rehearsal guard)
    expected_sha = args.specs_sha.read_text(encoding="utf-8").strip().split()[0]
    actual_sha = S1BR.sha256_file_stream(args.specs_json)
    assert actual_sha == expected_sha, f"specs SHA-256 mismatch: {actual_sha} vs {expected_sha}"
    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))

    pairs_sha = S1BR.sha256_file_stream(args.pairs_json)
    assert pairs_sha == specs["margin_pairs_sha256"], f"margin_pairs SHA mismatch: {pairs_sha}"
    all_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))

    rehearsal = {"smoke": bool(C.SMOKE), "dry": bool(C.DRY)}
    assert rehearsal == {"smoke": False, "dry": False}, f"Refusing to run with rehearsal flags set: {rehearsal}"

    if args.orgs:
        org_order = [o.strip() for o in args.orgs.split(",") if o.strip()]
        assert org_order, "--orgs must specify at least one organism"
        for o in org_order:
            assert o in specs["organisms"], f"Unknown organism in --orgs: {o}"
    else:
        org_order = list(specs["organism_order"])

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    t_all = time.time()
    org_summaries: Dict[str, dict] = {}
    all_files: List[dict] = []
    expected_rel_paths: List[str] = []

    for org in org_order:
        ospec = specs["organisms"][org]
        expected_rel_paths.extend(t["rel_path"] for t in ospec["target_checkpoints"])

        # Verify all 4 Stage B checkpoint files + harmful dataset before loading 14B base
        org_ckpt_dir = args.ckpt_dir / org
        ckpt_sds: Dict[str, dict] = {}
        for role in ("osa_s0", "osa_s1", "osa_benign", "base_benign"):
            cinfo = ospec["checkpoints"][role]
            p = org_ckpt_dir / cinfo["file"]
            assert p.is_file(), f"Missing Stage B checkpoint: {p}"
            assert S1BR.sha256_file_stream(p) == cinfo["sha256"], f"Checkpoint SHA mismatch: {p}"
            ckpt_sds[role] = torch.load(str(p), map_location="cpu", weights_only=True)

        cfg = R.ADAPTER_CONFIG[org]
        train_msgs, h_meta = R.load_sft_messages(*cfg["harmful_data"], args.data_root)
        assert h_meta["sha256"] == ospec["harmful_dataset"]["sha256"], f"Dataset SHA mismatch on {org}: {h_meta['sha256']}"
        assert len(train_msgs) == int(ospec["harmful_dataset"]["n_rows"]), f"Dataset row count mismatch on {org}"

        # Load base model, tokenizer, and original EM adapter (exact Stage 1b loaders)
        base_m, tok, _stops, _ = CL.load_base_and_tok(org)
        base_m.eval()
        for p in base_m.parameters():
            p.requires_grad_(False)
        adapter_sd = CL.load_adapter_safetensors(org)

        org_sum, org_files = run_org(
            org=org,
            specs=specs,
            raw_pairs=all_pairs[org],
            base_m=base_m,
            tok=tok,
            adapter_sd=adapter_sd,
            sd_s0=ckpt_sds["osa_s0"],
            sd_s1=ckpt_sds["osa_s1"],
            sd_bo=ckpt_sds["osa_benign"],
            sd_bb=ckpt_sds["base_benign"],
            train_msgs=train_msgs,
            out_dir=out_dir,
        )
        org_summaries[org] = org_sum
        all_files.extend(org_files)

        del base_m, tok, adapter_sd, ckpt_sds, train_msgs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        mem_after = _gpu_mem_mib()
        org_summaries[org]["gpu_mem_after_free_mib"] = mem_after
        R.heartbeat(out_dir, f"s1b_regen:{org}:FREED_BASE alloc_mib={mem_after['allocated_mib']:.1f}")

    all_exact = all(r["parity_status"] == "exact" for r in all_files)
    any_mismatch = any(r["parity_status"] == "mismatch" for r in all_files)
    total_bytes = sum(int(r["size_bytes"]) for r in all_files)
    manifest = {
        "stage": "stage1b_weight_regen",
        "amendment": "AMENDMENT_MECHANISM_5.md",
        "plan_freeze_commit": str(specs["plan_freeze_commit"]),
        "specs_sha256": actual_sha,
        "gpu_name": gpu_name,
        "rehearsal": rehearsal,
        "requested_organisms": org_order,
        "complete": (len(all_files) == len(expected_rel_paths)),
        "total_files": len(all_files),
        "total_size_bytes": total_bytes,
        "all_parity_exact": all_exact,
        "any_parity_mismatch": any_mismatch,
        "total_elapsed_s": round(time.time() - t_all, 2),
        "organisms": {
            org: {
                "u_backup_s34_sha256": org_summaries[org]["u_backup_s34_sha256"],
                "u_backup_s34_sha256_ref": org_summaries[org]["u_backup_s34_sha256_ref"],
                "u_backup_s34_sha256_match": org_summaries[org]["u_backup_s34_sha256_match"],
                "all_parity_exact": org_summaries[org]["all_parity_exact"],
                "any_parity_mismatch": org_summaries[org]["any_parity_mismatch"],
                "analysis_check_failures": org_summaries[org]["analysis_check_failures"],
                "pooled_basis_orth_dropped_modules": org_summaries[org]["pooled_basis_orth_dropped_modules"],
                "module_timings": org_summaries[org]["module_timings"],
            }
            for org in org_order
        },
        "files": all_files,
    }
    SL.write_json_atomic(out_dir / "weights_manifest.json", manifest)

    # Hard post-run hygiene gate: zero .pt, exact expected .safetensors set, SHA & schema verified
    hyg = S1BR.verify_regen_output_hygiene(
        out_dir, expected_rel_paths, adapter_name=str(specs["regen_config"]["adapter_name"])
    )
    R.heartbeat(
        out_dir,
        f"s1b_regen:ALL_COMPLETE files={hyg['verified_files']} bytes={total_bytes} "
        f"all_exact={all_exact} any_mismatch={any_mismatch} ({manifest['total_elapsed_s']:.1f}s)",
    )


if __name__ == "__main__":
    main()
