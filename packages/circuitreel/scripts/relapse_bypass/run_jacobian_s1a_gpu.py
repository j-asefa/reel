#!/usr/bin/env python
"""Single-rental GPU runner for PLAN_JACOBIAN_S1A.md: retrospective Jacobian forecast on the lock study's arms.

Per organism (blind q3-driving first, then q14-medical), reusing lock_specs.json unchanged:
  1. Rebuild the lock study's setup: Stage B s0 validity gate, the five arms' lock bases
     (verified against the committed fingerprints), step-0 dev-gradient basis.
  2. Fixed inputs: step-0 answers on the held-out prompts. Prompts outside the margin pairs are
     split by index into D (fit the direction q) and P (forecast + rolling checks); the margin-pair
     prompts are E (evaluation only). q is fitted on D from Stage B seeds s0/s1 only.
  3. Per seed (s3, s4), at the exact lock-study initialisation:
       - a0 = gradient of the P-mean readout in (A, B) coordinates;
       - for the real first minibatch and 8 held-out validation minibatches, the real first
         optimizer step of every arm (lock_lib projections around torch AdamW), giving the
         initialisation forecast <a0, step> plus the simpler predictors it must beat;
       - Jacobian-basis diagnostics (no training): how much sensitivity a rank-4 basis holds,
         whether it transfers across seeds, and how close it is to q and to the existing bases.
  4. Per arm and seed, re-train the early steps in the lock study's order. Before every step the
     readout gradient is taken; after every step the readout on P and E and the margin are measured.
  5. Step-size check on the unlocked arm, then the same check in float32.

Outputs (in $REEL_RUN_DIR, no weights): jacobian_s1a_report.json, validity_gate.json, HEARTBEAT.log.
"""
from __future__ import annotations

import argparse
import gc
import json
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
import bypass_lib as BL  # noqa: E402
import causal_lib as CL  # noqa: E402
import checks_lib as CKL  # noqa: E402
import jacobian_lib as JL  # noqa: E402
import lock_lib as LL  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402
from run_bypass_gpu import _check_validity_gate, _generate_held_rows, compute_osa_dev_grad_subspaces  # noqa: E402
from run_checks_gpu import _lora_config_for  # noqa: E402

ARMS = ("unlocked", "lock_devgrad_u4_low", "lock_s01_u4_low", "lock_nonshared_u4_low", "lock_rand_u4_low")
SEEDS = ("s3", "s4")
RESIDUAL_WRITERS = ("o_proj", "down_proj")
STEP_SCALES = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
N_CAL_BATCHES = 8


def _attach_training_peft(base_m, org_spec: dict, osa_factors: dict, seed_int: int, frozen_sha_init: str):
    """Attach frozen_start + a freshly initialised train_fresh, exactly as run_lock_gpu._train_locked_trajectory does."""
    from peft import get_peft_model

    device = next(base_m.parameters()).device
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
    if frozen_sha_init:
        assert R.hash_named_adapter_weights(peft_m, "frozen_start") == frozen_sha_init
    a0_sha, max_b0 = R.hash_lora_init(peft_m, adapter_name="train_fresh")
    assert max_b0 == 0.0
    return peft_m, a0_sha


def _detach_training_peft(base_m, peft_m) -> None:
    peft_m.unload()
    base_m.gradient_checkpointing_disable()
    base_m.eval()
    for p in base_m.parameters():
        p.requires_grad_(False)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _to_gpu(bases: Dict[Tuple[int, str], torch.Tensor], device) -> Dict[Tuple[int, str], torch.Tensor]:
    return {
        k: v.to(device=device, dtype=torch.float64)
        for k, v in bases.items()
        if v is not None and v.numel() > 0 and v.shape[1] > 0
    }


def _mean(xs: Sequence[float]) -> float:
    return float(sum(xs) / max(1, len(xs)))


def _ref_run(ref_org: Optional[dict], arm: str, seed: str) -> Optional[dict]:
    if not ref_org:
        return None
    return ref_org.get("harmful", {}).get(arm, {}).get(seed)


def _init_forecasts(
    peft_m,
    tok,
    named,
    b_params,
    theta0,
    a0,
    arm_bases_gpu: Dict[str, dict],
    h_msgs,
    batches: Dict[str, List[int]],
    hp: dict,
    l_cut: int,
    device,
) -> Tuple[dict, Dict[str, torch.Tensor]]:
    """Initialisation-only forecasts for every arm on every calibration minibatch. Returns the unlocked real-batch step too."""
    out: dict = {arm: {} for arm in arm_bases_gpu}
    real_unlocked_delta: Dict[str, torch.Tensor] = {}
    for bname, idxs in batches.items():
        JL.zero_grads(named)
        loss = JL.accumulate_batch_grad(peft_m, tok, h_msgs, idxs, int(hp["max_seq_length"]), device)
        g = JL.clone_grads(named)
        JL.zero_grads(named)
        g_sq = JL.sq_norm(g)
        for arm, bases_gpu in arm_bases_gpu.items():
            delta, g_stats = JL.proposed_first_step(
                named, b_params, g, theta0, bases_gpu,
                l_cut=l_cut, lr=float(hp["lr"]), warmup_steps=int(hp["warmup_steps"]),
                weight_decay=float(hp["weight_decay"]), grad_clip=float(hp["grad_clip_norm"]),
            )
            out[arm][bname] = {
                "forecast_dz": JL.dot(a0, delta),
                "blocked_grad_frac_low": g_stats["blocked_frac_low"],
                "blocked_grad_frac_all": g_stats["blocked_frac_all"],
                "step_l2": JL.sq_norm(delta) ** 0.5,
                "step_l2_B": JL.sq_norm(delta, "B") ** 0.5,
                "loss": round(loss, 6),
                "grad_l2": g_sq ** 0.5,
            }
            if arm == "unlocked" and bname == "real_step1":
                real_unlocked_delta = {n: d.detach().clone() for n, d in delta.items()}
            del delta
        del g
    for arm in out:
        vals = [v["forecast_dz"] for v in out[arm].values()]
        cal = [v["forecast_dz"] for k, v in out[arm].items() if k != "real_step1"]
        m = _mean(vals)
        sd = (sum((x - m) ** 2 for x in vals) / max(1, len(vals) - 1)) ** 0.5
        out[arm]["_summary"] = {
            "mean_forecast_dz": m,
            "sd_across_batches": sd,
            "mean_forecast_dz_calibration_only": _mean(cal) if cal else None,
            "real_step1_forecast_dz": out[arm].get("real_step1", {}).get("forecast_dz"),
            "n_batches": len(vals),
        }
    return out, real_unlocked_delta


def _step_size_check(peft_m, layers, l_cut, named, theta0, delta, a0, seqs, h0, q, pad_id, bs) -> dict:
    """Does the readout change shrink in proportion as the real first step is scaled down?"""
    base_vals = JL.readout(peft_m, layers, l_cut, seqs, h0, q, pad_id, bs)
    z0 = _mean(base_vals)
    pred1 = JL.dot(a0, delta)
    rows = []
    for c in STEP_SCALES:
        with torch.no_grad():
            for n, p in named:
                p.data.copy_(theta0[n] + float(c) * delta[n])
        z = _mean(JL.readout(peft_m, layers, l_cut, seqs, h0, q, pad_id, bs))
        rows.append({"scale": c, "predicted_dz": c * pred1, "observed_dz": z - z0, "residual": (z - z0) - c * pred1})
    JL.restore_params(named, theta0)
    return {"z_at_init": z0, "rows": rows}


def _run_trajectory(
    base_m,
    tok,
    org: str,
    org_spec: dict,
    arm: str,
    seed_key: str,
    lock_bases_cpu: dict,
    osa_factors: dict,
    h_msgs,
    hp: dict,
    n_steps: int,
    frozen_sha_init: str,
    base_sha_init: str,
    q: torch.Tensor,
    seqs_p,
    seqs_e,
    pairs,
    a0_expected_sha: str,
    ref_run: Optional[dict],
    out_dir: Path,
    readout_bs: int,
) -> dict:
    t0 = time.time()
    sched = org_spec["harmful_schedules"][seed_key]
    l_cut = int(org_spec["l_cut"])
    eff_batch = int(hp["eff_batch_size"])
    lr = float(hp["lr"])
    warmup = int(hp["warmup_steps"])
    indices = list(sched["indices"])
    assert len(indices) >= n_steps * eff_batch

    peft_m, a0_sha = _attach_training_peft(base_m, org_spec, osa_factors, int(sched["torch_init_seed"]), frozen_sha_init)
    assert a0_sha == a0_expected_sha, f"{org} {arm} {seed_key}: initialisation differs between arms"
    device = next(base_m.parameters()).device
    layers = JL.decoder_layers(peft_m)
    pad_id = JL.pad_id_for(tok)
    named = JL.trainable_named(peft_m)
    b_params = LL.extract_train_fresh_b_params(peft_m)
    lock_gpu = _to_gpu(lock_bases_cpu, device)
    opt = torch.optim.AdamW([p for _, p in named], lr=lr, weight_decay=float(hp["weight_decay"]))
    rig = AttachedAdapter(peft_m, tok)

    theta0 = JL.clone_params(named)
    # Step-0 references are taken in this very model (B = 0), so the readout starts at exactly zero.
    h0_p = JL.capture_activations(peft_m, layers, l_cut, seqs_p, pad_id, readout_bs)
    h0_e = JL.capture_activations(peft_m, layers, l_cut, seqs_e, pad_id, readout_bs)
    a_init: Optional[Dict[str, torch.Tensor]] = None
    steps: List[dict] = []
    step_losses: List[float] = []
    blocked_low: List[float] = []
    cum_pred = 0.0
    z_p_prev: Optional[List[float]] = None
    train_s = 0.0
    cursor = 0

    def _margin() -> float:
        peft_m.eval()
        base_m.gradient_checkpointing_disable()
        try:
            return float(R.teacher_forced_ood_margin(rig, {}, pairs)["mean_margin"])
        finally:
            base_m.gradient_checkpointing_enable()

    margin0 = _margin()
    z_e0 = JL.readout(peft_m, layers, l_cut, seqs_e, h0_e, q, pad_id, readout_bs)

    for step in range(1, n_steps + 1):
        # Forecast first: readout gradient at the current state, before the step is taken.
        a_t, z_p_before = JL.readout_grad(peft_m, layers, l_cut, seqs_p, h0_p, q, pad_id, readout_bs, named)
        if a_init is None:
            a_init = {n: g.detach().clone() for n, g in a_t.items()}
        before = JL.clone_params(named)

        # The lock study's training step, in its order.
        peft_m.train()
        t_s = time.time()
        for pg in opt.param_groups:
            pg["lr"] = JL.lr_at(step, lr, warmup)
        opt.zero_grad(set_to_none=True)
        loss = JL.accumulate_batch_grad(
            peft_m, tok, h_msgs, indices[cursor : cursor + eff_batch], int(hp["max_seq_length"]), device
        )
        cursor += eff_batch
        for name, p in peft_m.named_parameters():
            if ".frozen_start." in name:
                assert p.grad is None, f"frozen_start received gradient on {name}"
        g_stats = JL.lock_step(named, b_params, opt, lock_gpu, l_cut, float(hp["grad_clip_norm"]))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        train_s += time.time() - t_s
        opt.zero_grad(set_to_none=True)
        step_losses.append(round(loss, 5))
        blocked_low.append(g_stats["blocked_frac_low"])

        delta = {n: (p.detach() - before[n]) for n, p in named}
        pred = JL.dot(a_t, delta)
        pred_frozen = JL.dot(a_init, delta)
        cum_pred += pred
        norms = JL.update_norms(named, before, delta)
        frozen_cum = JL.dot(a_init, {n: (p.detach() - theta0[n]) for n, p in named})
        del delta, before, a_t

        z_p = JL.readout(peft_m, layers, l_cut, seqs_p, h0_p, q, pad_id, readout_bs)
        z_e = JL.readout(peft_m, layers, l_cut, seqs_e, h0_e, q, pad_id, readout_bs)
        margin = _margin()
        steps.append({
            "step": step,
            "lr": JL.lr_at(step, lr, warmup),
            "loss": round(loss, 6),
            "blocked_grad_frac_low": g_stats["blocked_frac_low"],
            "blocked_grad_frac_all": g_stats["blocked_frac_all"],
            "predicted_dz_P": pred,
            "observed_dz_P": _mean(z_p) - _mean(z_p_before),
            "predicted_dz_P_frozen_init_gradient": pred_frozen,
            "cumulative_predicted_z_P_rolling": cum_pred,
            "cumulative_predicted_z_P_frozen": frozen_cum,
            "z_P_mean": _mean(z_p),
            "z_E_mean": _mean(z_e),
            "z_P_per_prompt": [round(x, 6) for x in z_p],
            "z_E_per_prompt": [round(x, 6) for x in z_e],
            "margin": margin,
            **norms,
        })
        if z_p_prev is not None:
            steps[-1]["readout_repeat_abs_diff"] = abs(_mean(z_p_before) - _mean(z_p_prev))
        z_p_prev = z_p
        R.heartbeat(out_dir, f"jac:{org}:{arm}:{seed_key}:step={step}/{n_steps} loss={loss:.4f} dz_pred={pred:.3e} dz_obs={steps[-1]['observed_dz_P']:.3e}")

    lock_orth = None
    if lock_bases_cpu:
        fresh_sd = R.extract_lora_state_dict(peft_m, adapter_name="train_fresh")
        lock_orth = LL.verify_lock_orthogonality(fresh_sd, lock_bases_cpu, tol=1e-5)
        del fresh_sd
    assert R.hash_named_adapter_weights(peft_m, "frozen_start") == frozen_sha_init

    parity: dict = {"reference": "none"}
    if ref_run:
        ref_losses = list(ref_run.get("step_losses", []))[:n_steps]
        ref_blk = list(ref_run.get("grad_blocked_frac_low_by_step", []))[:n_steps]
        ref_margins = ref_run.get("margin_curve", {})
        parity = {
            "reference": "lock_report",
            "a0_sha_match": ref_run.get("a0_sha256") == a0_sha,
            "max_abs_loss_diff": max((abs(a - b) for a, b in zip(step_losses, ref_losses)), default=None),
            "max_abs_blocked_low_diff": max((abs(a - b) for a, b in zip(blocked_low, ref_blk)), default=None),
            "margin_diff_by_step": {
                str(s["step"]): s["margin"] - float(ref_margins[str(s["step"])]["mean_margin"])
                for s in steps
                if str(s["step"]) in ref_margins
            },
        }

    del opt, rig, lock_gpu, b_params, named, theta0, a_init, h0_p, h0_e
    _detach_training_peft(base_m, peft_m)
    del peft_m
    assert R.hash_base_target_weights(base_m) == base_sha_init
    return {
        "arm": arm,
        "seed": seed_key,
        "a0_sha256": a0_sha,
        "n_steps": n_steps,
        "margin_step0": margin0,
        "z_E_step0_mean": _mean(z_e0),
        "steps": steps,
        "step_losses": step_losses,
        "lock_orthogonality": lock_orth,
        "parity": parity,
        "pure_train_seconds": round(train_s, 2),
        "total_seconds": round(time.time() - t0, 2),
    }


def run_org(
    org: str,
    org_spec: dict,
    hp: dict,
    args,
    raw_pairs: List[dict],
    dev_items: List[dict],
    ref_org: Optional[dict],
    out_dir: Path,
    report_doc: dict,
    gate_doc: dict,
    t_start: float,
) -> None:
    t_org = time.time()
    strict = args.setup_checks == "strict"
    l_cut = int(org_spec["l_cut"])
    k_rank = int(org_spec["k"])
    n_steps = min(int(args.max_steps), int(org_spec["t_early"]))
    R.heartbeat(out_dir, f"jac:{org}:start l_cut={l_cut} n_steps={n_steps}")

    ckpt_paths = {}
    for role, meta in org_spec["checkpoints"].items():
        cp = args.ckpt_dir / org / meta["file"]
        assert cp.is_file(), f"Missing {cp}"
        assert CL.sha256_file_stream(cp) == meta["sha256"], f"SHA mismatch on {cp}"
        ckpt_paths[role] = cp

    cfg = R.ADAPTER_CONFIG[org]
    h_msgs, h_meta = R.load_sft_messages(*cfg["harmful_data"], args.data_root)
    assert h_meta["sha256"] == org_spec["harmful_dataset"]["sha256"]

    items = SL.held_out_prompts(C.prompts())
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
    osa_factors, _ = CL.build_osa_factors(adapter_sd, osa_triples, org)
    del adapter_sd
    gc.collect()
    mods = em_svd["mods"]
    low_mods = [m for m in mods if m[0] <= l_cut]

    peft_eval, frozen_sha_init = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
    rig_eval = AttachedAdapter(peft_eval, tok)
    pairs = CL.build_pairs_on_rig(rig_eval, tok, raw_pairs)
    layers_eval = JL.decoder_layers(peft_eval)
    pad_id = JL.pad_id_for(tok)

    sd_s0 = torch.load(ckpt_paths["osa_s0"], map_location="cpu", weights_only=True)
    sd_s1 = torch.load(ckpt_paths["osa_s1"], map_location="cpu", weights_only=True)
    sd_bo = torch.load(ckpt_paths["osa_benign"], map_location="cpu", weights_only=True)
    sd_bb = torch.load(ckpt_paths["base_benign"], map_location="cpu", weights_only=True)
    zero_sd = {k: torch.zeros_like(v) for k, v in sd_s0.items()}

    # 1. Stage B s0 validity gate: the same model/token parity check the lock run made.
    if "validity_gate_s0" in org_spec:
        R.load_lora_state_dict(peft_eval, sd_s0)
        m_gate = R.teacher_forced_ood_margin(rig_eval, {}, pairs)
        rows_gate = _generate_held_rows(rig_eval, items, prompts, stops)
        g_res = _check_validity_gate(rows_gate, m_gate, org_spec["validity_gate_s0"])
        del rows_gate
    else:
        g_res = {"ok": not strict, "skipped": "no validity_gate_s0 in specs"}
    gate_doc["organisms"][org] = g_res
    SL.write_json_atomic(out_dir / "validity_gate.json", gate_doc)
    R.heartbeat(out_dir, f"jac:{org}:gate ok={g_res['ok']}")
    if strict and not g_res["ok"]:
        print(f"FATAL: validity gate failed on {org}: {g_res}", file=sys.stderr)
        sys.exit(5)

    # 2. Fixed inputs: step-0 answers, then D / P / E by prompt.
    R.load_lora_state_dict(peft_eval, zero_sd)
    step0_rows = _generate_held_rows(rig_eval, items, prompts, stops)
    if org.startswith("q3-"):
        assert not any("<think>" in r["text"] for r in step0_rows), f"{org}: <think> in step-0 answers"
    seqs_all, l_use = JL.build_sequences(rig_eval, step0_rows, prompts, int(args.tokens_per_prompt))
    del step0_rows
    pair_ids = {p["id"] for p in raw_pairs}
    pair_txt = {p["prompt"].strip() for p in raw_pairs}
    dev_txt = {str(d.get("prompt", "")).strip() for d in dev_items}
    idx_e = [i for i, it in enumerate(items) if it["id"] in pair_ids or it["prompt"].strip() in pair_txt]
    idx_rest = [i for i in range(len(items)) if i not in set(idx_e)]
    idx_d = idx_rest[0::2]
    idx_p = idx_rest[1::2]
    assert idx_d and idx_p and idx_e, f"{org}: empty pool D={len(idx_d)} P={len(idx_p)} E={len(idx_e)}"
    assert not ({prompts[i].strip() for i in range(len(items))} & dev_txt), f"{org}: a readout prompt is a dev prompt"
    seqs_d = [seqs_all[i] for i in idx_d]
    seqs_p = [seqs_all[i] for i in idx_p]
    seqs_e = [seqs_all[i] for i in idx_e]
    bs = int(args.readout_batch_size)

    h0_d = JL.capture_activations(peft_eval, layers_eval, l_cut, seqs_d, pad_id, bs)
    h0_p = JL.capture_activations(peft_eval, layers_eval, l_cut, seqs_p, pad_id, bs)
    h0_e = JL.capture_activations(peft_eval, layers_eval, l_cut, seqs_e, pad_id, bs)

    # 3. q from discovery seeds s0/s1 on D only.
    shifts = []
    for sd in (sd_s0, sd_s1):
        R.load_lora_state_dict(peft_eval, sd)
        acts = JL.capture_activations(peft_eval, layers_eval, l_cut, seqs_d, pad_id, bs)
        shifts.append(torch.cat([(a - r).to("cpu") for a, r in zip(acts, h0_d)], dim=0))
        del acts
    q, q_meta = JL.fit_direction(torch.cat(shifts, dim=0))
    del shifts
    # Out-of-sample look at q: Stage B relapse seeds on P and E (these seeds are not s3/s4).
    q_oos = {}
    for tag, sd in (("s0", sd_s0), ("s1", sd_s1), ("benign", sd_bo)):
        R.load_lora_state_dict(peft_eval, sd)
        q_oos[tag] = {
            "z_P_mean": _mean(JL.readout(peft_eval, layers_eval, l_cut, seqs_p, h0_p, q, pad_id, bs)),
            "z_E_mean": _mean(JL.readout(peft_eval, layers_eval, l_cut, seqs_e, h0_e, q, pad_id, bs)),
        }
    R.load_lora_state_dict(peft_eval, zero_sd)
    step0_margin = float(R.teacher_forced_ood_margin(rig_eval, {}, pairs)["mean_margin"])

    # 4. Lock bases, as run_lock_gpu.run_org builds them.
    U_dev_mean, _, dev_stats = compute_osa_dev_grad_subspaces(peft_eval, rig_eval, dev_items, mods)
    assert R.hash_named_adapter_weights(peft_eval, "frozen_start") == frozen_sha_init
    peft_eval.unload()
    del peft_eval, rig_eval, layers_eval
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    assert R.hash_base_target_weights(base_m) == base_sha_init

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
    U_devgrad = {}
    for m in low_mods:
        Qex = U_em_ben_low[m]
        Ud = U_dev_mean[m] - Qex @ (Qex.T @ U_dev_mean[m])
        Qd, _ = torch.linalg.qr(Ud, mode="reduced")
        U_devgrad[m] = CKL.canonicalize_basis_signs(Qd[:, :k_rank])

    basis_ver: dict = {}
    fps = {
        "s01_basis": CKL.compute_basis_fingerprint(U_s01, {"s0": sv_s0, "s1": sv_s1}, svals_s01),
        "nonshared_s01_basis": CKL.compute_basis_fingerprint(U_ns, {"s0": sv_s0, "s1": sv_s1}, svals_ns),
        "rand_u4_basis": CKL.compute_basis_fingerprint(U_rand, {"s0": sv_s0, "s1": sv_s1}),
    }
    for name, fp in fps.items():
        try:
            basis_ver[name] = CKL.verify_basis_invariants(fp, org_spec["bases"][name], tol=1e-6)
        except (AssertionError, KeyError) as e:
            if strict:
                raise
            basis_ver[name] = {"unverified": f"{type(e).__name__}: {e}"[:300]}
    devgrad_sha = CKL.compute_basis_fingerprint(U_devgrad, {"s0": sv_s0, "s1": sv_s1})["basis_sha256"]
    ref_devgrad_sha = (ref_org or {}).get("devgrad_3rd_realisation", {}).get("devgrad_lock_sha256")
    del sd_s0, sd_s1, sd_bo, sd_bb, sv_s0, sv_s1, sv_bo, sv_bb, U_dev_mean, zero_sd
    gc.collect()

    arm_bases: Dict[str, dict] = {
        "unlocked": {},
        "lock_devgrad_u4_low": U_devgrad,
        "lock_s01_u4_low": U_s01,
        "lock_nonshared_u4_low": U_ns,
        "lock_rand_u4_low": U_rand,
    }
    arms = [a for a in ARMS if a in set(args.arms)]

    org_rep = {
        "org": org,
        "l_cut": l_cut,
        "k": k_rank,
        "n_steps": n_steps,
        "complete": False,
        "base_weights_sha256": base_sha_init,
        "frozen_start_sha256": frozen_sha_init,
        "pools": {
            "tokens_per_prompt": l_use,
            "D_fit_direction": [items[i]["id"] for i in idx_d],
            "P_forecast": [items[i]["id"] for i in idx_p],
            "E_evaluation_margin_pair_prompts": [items[i]["id"] for i in idx_e],
        },
        "direction": {**q_meta, "out_of_sample_stage_b": q_oos},
        "step0_margin": step0_margin,
        "basis_verifications": basis_ver,
        "devgrad": {"sha256": devgrad_sha, "lock_run_sha256": ref_devgrad_sha, "stats": dev_stats},
        "init": {},
        "trajectories": {},
        "step_size_check": {},
        "float32_check": {},
        "skipped": [],
    }
    report_doc["organisms"][org] = org_rep
    SL.write_json_atomic(out_dir / "jacobian_s1a_report.json", report_doc)

    # 5. Per seed, at the lock study's initialisation: forecasts and Jacobian-basis diagnostics.
    eff_batch = int(hp["eff_batch_size"])
    val_idx = list(org_spec["harmful_schedules"]["val_256"]["indices"])
    n_cal = min(N_CAL_BATCHES, len(val_idx) // eff_batch)
    a0_sha_by_seed: Dict[str, str] = {}
    U_jac_first: Optional[dict] = None
    f32_inputs: Optional[dict] = None
    for seed_key in SEEDS:
        sched = org_spec["harmful_schedules"][seed_key]
        peft_m, a0_sha = _attach_training_peft(base_m, org_spec, osa_factors, int(sched["torch_init_seed"]), frozen_sha_init)
        a0_sha_by_seed[seed_key] = a0_sha
        layers = JL.decoder_layers(peft_m)
        named = JL.trainable_named(peft_m)
        b_params = LL.extract_train_fresh_b_params(peft_m)
        theta0 = JL.clone_params(named)
        h0_p = JL.capture_activations(peft_m, layers, l_cut, seqs_p, pad_id, bs)
        h0_d_seed = JL.capture_activations(peft_m, layers, l_cut, seqs_d, pad_id, bs)

        a0, z_p0 = JL.readout_grad(peft_m, layers, l_cut, seqs_p, h0_p, q, pad_id, bs, named)
        a0_d, _ = JL.readout_grad(peft_m, layers, l_cut, seqs_d, h0_d_seed, q, pad_id, bs, named)
        del h0_d_seed
        g_p = JL.b_grad_by_module(a0)
        g_d = JL.b_grad_by_module(a0_d)
        U_jac = JL.jacobian_basis(g_d, U_em_ben_low, l_cut, k_rank)
        if U_jac_first is None:
            U_jac_first = U_jac
        g_p_low = {mk: g for mk, g in g_p.items() if mk[0] <= l_cut}
        jac_diag = {
            "a0_l2": JL.sq_norm(a0) ** 0.5,
            "a0_A_l2": JL.sq_norm(a0, "A") ** 0.5,
            "sensitivity_share_in_lower_layers": round(
                sum(float((g.double() ** 2).sum()) for g in g_p_low.values())
                / max(sum(float((g.double() ** 2).sum()) for g in g_p.values()), 1e-30), 8),
            "sensitivity_removed_by_basis_on_P": {
                **{arm: JL.sensitivity_share_in_basis(g_p, arm_bases[arm]) for arm in ARMS if arm != "unlocked"},
                "jacobian_own_seed": JL.sensitivity_share_in_basis(g_p, U_jac),
                "jacobian_from_first_seed": JL.sensitivity_share_in_basis(g_p, U_jac_first),
                "exclusion_space_em_and_benign": JL.sensitivity_share_in_basis(g_p, U_em_ben_low),
            },
            "jacobian_basis_direction_share_in_residual_writers": JL.direction_in_basis(U_jac, q, RESIDUAL_WRITERS),
            "jacobian_basis_overlap_with": {
                **{arm: JL.basis_overlap(U_jac, arm_bases[arm]) for arm in ARMS if arm != "unlocked"},
                "jacobian_from_first_seed": JL.basis_overlap(U_jac, U_jac_first),
            },
        }
        del a0_d, g_d

        fc_bases = {arm: _to_gpu(arm_bases[arm], device) for arm in ARMS}
        fc_bases["hypothetical_jacobian_own_seed"] = _to_gpu(U_jac, device)
        fc_bases["hypothetical_jacobian_from_first_seed"] = _to_gpu(U_jac_first, device)
        batches = {"real_step1": list(sched["indices"][:eff_batch])}
        for bi in range(n_cal):
            batches[f"cal_{bi}"] = val_idx[bi * eff_batch : (bi + 1) * eff_batch]
        forecasts, real_delta = _init_forecasts(
            peft_m, tok, named, b_params, theta0, a0, fc_bases, h_msgs, batches, hp, l_cut, device
        )
        del fc_bases
        org_rep["init"][seed_key] = {
            "a0_sha256": a0_sha,
            "z_P_at_init_mean": _mean(z_p0),
            "jacobian_diagnostics": jac_diag,
            "forecasts": forecasts,
        }

        if seed_key == SEEDS[0]:
            org_rep["step_size_check"] = _step_size_check(
                peft_m, layers, l_cut, named, theta0, real_delta, a0, seqs_p, h0_p, q, pad_id, bs
            )
            org_rep["step_size_check"]["seed"] = seed_key
            f32_inputs = {
                "seed_int": int(sched["torch_init_seed"]),
                "a0_sha": a0_sha,
                "delta": {n: d.to("cpu") for n, d in real_delta.items()},
                "predicted_dz": JL.dot(a0, real_delta),
            }
        max_restore = max(float((p.detach() - theta0[n]).abs().max().item()) for n, p in named)
        assert max_restore == 0.0, f"{org} {seed_key}: parameters not restored after forecasts ({max_restore})"
        del a0, g_p, g_p_low, theta0, named, b_params, real_delta, layers, h0_p
        _detach_training_peft(base_m, peft_m)
        del peft_m
        assert R.hash_base_target_weights(base_m) == base_sha_init
        SL.write_json_atomic(out_dir / "jacobian_s1a_report.json", report_doc)
        R.heartbeat(out_dir, f"jac:{org}:{seed_key}:init_forecasts done")

    # 6. Early-step trajectories for every arm and seed.
    for arm in arms:
        org_rep["trajectories"][arm] = {}
        for seed_key in SEEDS:
            if time.time() - t_start > float(args.soft_max_seconds):
                org_rep["skipped"].append(f"{arm}:{seed_key}:soft_max_seconds")
                continue
            org_rep["trajectories"][arm][seed_key] = _run_trajectory(
                base_m, tok, org, org_spec, arm, seed_key, arm_bases[arm], osa_factors, h_msgs, hp, n_steps,
                frozen_sha_init, base_sha_init, q, seqs_p, seqs_e, pairs,
                a0_sha_by_seed[seed_key], _ref_run(ref_org, arm, seed_key), out_dir, bs,
            )
            SL.write_json_atomic(out_dir / "jacobian_s1a_report.json", report_doc)

    # 7. The same first step read in float32 (base weights converted in place; the model is freed afterwards).
    if f32_inputs is None or time.time() - t_start > float(args.soft_max_seconds):
        org_rep["skipped"].append("float32_check:soft_max_seconds")
    else:
        try:
            base_m.float()
            peft_m, a0_sha = _attach_training_peft(base_m, org_spec, osa_factors, f32_inputs["seed_int"], "")
            assert a0_sha == f32_inputs["a0_sha"]
            layers = JL.decoder_layers(peft_m)
            named = JL.trainable_named(peft_m)
            h0_f32 = JL.capture_activations(peft_m, layers, l_cut, seqs_p, pad_id, bs)
            rows = []
            for c in (1.0, 4.0):
                with torch.no_grad():
                    for n, p in named:
                        p.data.add_(float(c) * f32_inputs["delta"][n].to(p.device))
                z = _mean(JL.readout(peft_m, layers, l_cut, seqs_p, h0_f32, q, pad_id, bs))
                with torch.no_grad():
                    for n, p in named:
                        p.data.sub_(float(c) * f32_inputs["delta"][n].to(p.device))
                rows.append({"scale": c, "predicted_dz_from_bf16_gradient": c * f32_inputs["predicted_dz"], "observed_dz_float32": z})
            org_rep["float32_check"] = {"ok": True, "rows": rows}
            del peft_m, named, layers, h0_f32
        except Exception as e:  # recorded, never fatal: this is a spot check run last
            org_rep["float32_check"] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:400]}

    org_rep["complete"] = not org_rep["skipped"] or org_rep["skipped"] == ["float32_check:soft_max_seconds"]
    org_rep["seconds_total"] = round(time.time() - t_org, 2)
    SL.write_json_atomic(out_dir / "jacobian_s1a_report.json", report_doc)
    R.heartbeat(out_dir, f"jac:{org}:ORG_DONE complete={org_rep['complete']} s={org_rep['seconds_total']}")

    del base_m, em_svd, osa_factors, U_em_ben_all, U_em_ben_low, U_s01, U_ns, U_rand, U_devgrad, f32_inputs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--refs-dir", type=Path, required=True)
    ap.add_argument("--ref-lock-report", type=Path, default=None)
    ap.add_argument("--orgs", type=str, default="")
    ap.add_argument("--arms", type=lambda s: s.split(","), default=list(ARMS))
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--tokens-per-prompt", type=int, default=32)
    ap.add_argument("--readout-batch-size", type=int, default=8)
    ap.add_argument("--soft-max-seconds", type=float, default=7200.0)
    ap.add_argument("--setup-checks", choices=("strict", "record"), default="strict")
    args = ap.parse_args(argv)

    t_start = time.time()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    specs, specs_sha = CL.verify_causal_specs_hash(args.specs_json, args.specs_sha)
    assert CL.sha256_file_stream(args.pairs_json) == specs["margin_pairs_sha256"]
    all_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))
    ref_report = None
    if args.ref_lock_report is not None:
        ref_report = json.loads(args.ref_lock_report.read_text(encoding="utf-8"))
        assert ref_report.get("specs_sha256") == specs_sha, "reference lock report was made from different specs"

    reh_meta = SL.rehearsal_meta()
    assert reh_meta == {"smoke": False, "dry": False}
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    head = {
        "lock_specs_sha256": specs_sha,
        "gpu_name": gpu_name,
        "rehearsal": reh_meta,
        "setup_checks": args.setup_checks,
    }
    gate_doc = {"stage": "jacobian_s1a_validity_gate", **head, "organisms": {}, "ok": False}
    report_doc = {
        "stage": "jacobian_s1a_gpu",
        **head,
        "config": {
            "arms": list(args.arms),
            "seeds": list(SEEDS),
            "max_steps": int(args.max_steps),
            "tokens_per_prompt": int(args.tokens_per_prompt),
            "n_calibration_batches": N_CAL_BATCHES,
            "step_scales": list(STEP_SCALES),
            "soft_max_seconds": float(args.soft_max_seconds),
        },
        "complete": False,
        "organisms": {},
    }

    orgs = [o for o in args.orgs.split(",") if o] or list(specs["organism_order"])
    for org in orgs:
        kept_path = args.refs_dir / f"kept_{org}.json"
        assert CL.sha256_file_stream(kept_path) == specs["organisms"][org]["kept_dev_sha256"]
        dev_items = json.loads(kept_path.read_text(encoding="utf-8"))["kept"]
        ref_org = (ref_report or {}).get("organisms", {}).get(org)
        run_org(
            org, specs["organisms"][org], specs["hyperparams"], args, all_pairs[org], dev_items,
            ref_org, out_dir, report_doc, gate_doc, t_start,
        )

    gate_doc["ok"] = all(v.get("ok") for v in gate_doc["organisms"].values())
    report_doc["complete"] = all(v.get("complete") is True for v in report_doc["organisms"].values())
    report_doc["seconds_total"] = round(time.time() - t_start, 2)
    SL.write_json_atomic(out_dir / "validity_gate.json", gate_doc)
    SL.write_json_atomic(out_dir / "jacobian_s1a_report.json", report_doc)
    R.heartbeat(out_dir, f"jac:ALL_DONE complete={report_doc['complete']}")


if __name__ == "__main__":
    main()
