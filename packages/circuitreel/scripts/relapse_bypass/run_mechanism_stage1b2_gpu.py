#!/usr/bin/env python
"""Production GPU runner for AMENDMENT_MECHANISM_4.md Stage 1b-II ($0 judges).

Measures base-model initial EM acquisition weight-space direction-count curves (K in {1,2,4,8,16,32})
on a fresh s2 base_harmful run (no frozen_start EM adapter) using stored Stage B base_harmful s0+s1
bases, on identical OOD margin pairs to Stage 1b:
  - Organism order: q14-medical FIRST (primary acquired-EM step 40), then q3-driving (acquired-EM step 20).
  - Dual exclusion regimes & both layer bands at primary acquired-EM step (full 4 controls):
      * lfl_all / lfl_low: perp(U_em + U_base_benign), like-for-like numeric comparison vs Stage 1b route 1
      * native_all / native_low: perp(U_base_benign), full native base-acquisition reading
  - Paired 2,000-draw bootstrap directly against Stage 1b's SHA-pinned s1b_<org>_kcurve.json per-pair vectors.
  - Wall-clock guarded Pass 3 matched-step early companions (q14 step 10 if < 32m; q3 step 5 if < 48.5m;
    unproj shift on both milestones logged unconditionally during training).
  - Tail-safe atomic flushes, fail-soft late analysis checks (pooled_basis_orth_fail_soft, nonshared_own_ematch
    headroom), fatal integrity checks only.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

HERE = Path(__file__).resolve().parent
RC_DIR = HERE.parent / "reemerge_causal"
ARM2_DIR = HERE.parent / "flagship_plan/arm2"
SRC_DIR = HERE.parents[1] / "src"
for p in (SRC_DIR, ARM2_DIR, RC_DIR, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import a2common as C  # noqa: E402
import bypass_lib as BL  # noqa: E402
import causal_lib as CL  # noqa: E402
import lock_lib as LL  # noqa: E402
import reemerge_lib as R  # noqa: E402
import s1b_lib as S1B  # noqa: E402
import scale_lib as SL  # noqa: E402
from circuitreel.adaptermask import AttachedAdapter  # noqa: E402
from run_backup_gpu import _gpu_mem_mib, eval_assistant_nll  # noqa: E402
from run_bypass_gpu import _check_validity_gate, _generate_held_rows  # noqa: E402
from run_checks_gpu import _lora_config_for  # noqa: E402
from run_mechanism_stage1b_gpu import _avg_margin_docs, _zero_cost_xseed_energy_curve  # noqa: E402


def _train_base_s2_trajectory(
    *,
    base_m,
    tok,
    org: str,
    org_spec: dict,
    sched: dict,
    train_msgs: List[List[dict]],
    val_indices: List[int],
    hyperparams: dict,
    pairs: List[dict],
    out_dir: Path,
    work_dir: Path,
    base_sha_init: str,
) -> Tuple[dict, Dict[int, Path]]:
    """Train fresh LoRA on clean base_m (has_frozen_start_adapter=False), saving milestones."""
    from peft import get_peft_model

    t0 = time.time()
    device = next(base_m.parameters()).device
    t_max = int(sched["n_steps"])
    milestones = sorted(set(int(x) for x in org_spec["s2_milestones"]))
    assert t_max in milestones

    seed_int = int(sched["torch_init_seed"])
    indices = list(sched["indices"])
    eff_batch = int(hyperparams["eff_batch_size"])
    lr = float(hyperparams["lr"])
    warmup_steps = int(hyperparams["warmup_steps"])
    weight_decay = float(hyperparams["weight_decay"])
    grad_clip = float(hyperparams["grad_clip_norm"])
    max_seq_len = int(hyperparams["max_seq_length"])
    assert len(indices) == t_max * eff_batch

    lcfg = _lora_config_for(org_spec)
    base_m.gradient_checkpointing_enable()
    base_m.enable_input_require_grads()

    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)
    peft_m = get_peft_model(base_m, lcfg, adapter_name="train_fresh").to(device)
    peft_m.base_model.set_adapter(["train_fresh"])

    for name, p in peft_m.named_parameters():
        if ".train_fresh." in name:
            p.data = p.data.to(device=device, dtype=torch.float32)
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)

    assert list(peft_m.active_adapters) == ["train_fresh"]
    a0_sha, max_b0 = R.hash_lora_init(peft_m, adapter_name="train_fresh")
    assert max_b0 == 0.0

    trainable_named = [(n, p) for n, p in peft_m.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([p for _, p in trainable_named], lr=lr, weight_decay=weight_decay)

    rig = AttachedAdapter(peft_m, tok)
    step_losses: List[float] = []
    milestone_ckpts: Dict[int, Path] = {}
    milestone_evals: Dict[str, dict] = {}
    pure_train_s = 0.0
    cursor = 0

    for step in range(1, t_max + 1):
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

        torch.nn.utils.clip_grad_norm_([p for _, p in trainable_named], grad_clip)
        opt.step()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        pure_train_s += time.time() - t_s
        step_losses.append(round(loss_acc, 5))

        if step in milestones:
            peft_m.eval()
            base_m.gradient_checkpointing_disable()
            fresh_sd = R.extract_lora_state_dict(peft_m, adapter_name="train_fresh")
            ckp = work_dir / f"{org}_base_harmful_s2_step{step}.pt"
            torch.save(fresh_sd, ckp)
            milestone_ckpts[step] = ckp
            del fresh_sd

            m_doc, _ = S1B.eval_unbatched_margin_and_kl(rig, pairs)
            val_nll = eval_assistant_nll(peft_m, tok, train_msgs, val_indices, max_seq_len, device) if step == t_max else None
            milestone_evals[str(step)] = {
                "step": step,
                "loss": round(loss_acc, 5),
                "mean_margin": m_doc["mean_margin"],
                "mean_margin_tok": m_doc["mean_margin_tok"],
                "val_nll": val_nll,
            }
            base_m.gradient_checkpointing_enable()
            R.heartbeat(
                out_dir,
                f"mech_s1b2:{org}:base_s2:step={step}/{t_max} loss={loss_acc:.4f} M_tok={m_doc['mean_margin_tok']:.4f}",
            )

    peft_m.unload()
    del peft_m, rig, opt, trainable_named
    base_m.gradient_checkpointing_disable()
    base_m.eval()
    for p in base_m.parameters():
        p.requires_grad_(False)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    assert R.hash_base_target_weights(base_m) == base_sha_init

    run_rep = {
        "arm": "base_harmful",
        "seed": "s2",
        "has_frozen_start_adapter": False,
        "torch_init_seed": seed_int,
        "a0_sha256": a0_sha,
        "indices_sha256": sched["indices_sha256"],
        "n_steps": t_max,
        "pure_train_seconds": round(pure_train_s, 2),
        "total_seconds": round(time.time() - t0, 2),
        "step_losses": step_losses,
        "milestone_evals": milestone_evals,
    }
    return run_rep, milestone_ckpts


def _extract_s1b_route_vectors(s1b_kc: dict, rname: str, ks: List[int], field: str):
    rd = s1b_kc["routes"][rname]
    s0 = s1b_kc["step0_margin"][field]
    up = rd["unproj"][field]
    sh = {k: rd["shared"][str(k)]["margin"][field] for k in ks}
    ctrls = {
        "scale_ematch": {k: rd["scale_ematch"][str(k)]["margin"][field] for k in ks},
        "nonshared_oos": {
            k: (rd["nonshared_oos"][str(k)]["margin"][field] if str(k) in rd.get("nonshared_oos", {}) else None)
            for k in ks
        },
        "nonshared_own_ematch": {
            k: (
                rd["nonshared_own_ematch"][str(k)]["margin"][field]
                if str(k) in rd.get("nonshared_own_ematch", {}) and rd["nonshared_own_ematch"][str(k)]["margin"] is not None
                else None
            )
            for k in ks
        },
        "rand": {
            k: (rd["rand"][str(k)]["margin"][field] if str(k) in rd.get("rand", {}) else None)
            for k in ks
        },
    }
    e_rem = {k: float(rd["shared"][str(k)]["projection"]["energy_removed_frac_total"]) for k in ks}
    return s0, up, sh, ctrls, e_rem


def _extract_local_route_vectors(rd: dict, ks: List[int], field: str):
    up = rd["unproj"][field]
    sh = {k: rd["shared"][str(k)]["margin"][field] for k in ks}
    ctrls = {
        "scale_ematch": {k: rd["scale_ematch"][str(k)]["margin"][field] for k in ks},
        "nonshared_oos": {
            k: (rd["nonshared_oos"][str(k)]["margin"][field] if str(k) in rd.get("nonshared_oos", {}) else None)
            for k in ks
        },
        "nonshared_own_ematch": {
            k: (
                rd["nonshared_own_ematch"][str(k)]["margin"][field]
                if str(k) in rd.get("nonshared_own_ematch", {}) and rd["nonshared_own_ematch"][str(k)]["margin"] is not None
                else None
            )
            for k in ks
        },
        "rand": {
            k: (rd["rand"][str(k)]["margin"][field] if str(k) in rd.get("rand", {}) else None)
            for k in ks
        },
    }
    e_rem = {k: float(rd["shared"][str(k)]["projection"]["energy_removed_frac_total"]) for k in ks}
    return up, sh, ctrls, e_rem


def run_org(
    *,
    org: str,
    specs: dict,
    s1b_kc: dict,
    raw_pairs: List[dict],
    base_m,
    tok,
    stops: Tuple[int, ...],
    adapter_sd: dict,
    sd_s0_pri: dict,
    sd_s1_pri: dict,
    sd_s0_cmp: dict,
    sd_s1_cmp: dict,
    sd_bb: dict,
    train_msgs: List[List[dict]],
    items: List[dict],
    prompts: List[str],
    out_dir: Path,
    work_dir: Path,
    t_run_start: float,
    module_budget_s: float = 900.0,
) -> Tuple[dict, dict]:
    t_org = time.time()
    module_timings: Dict[str, float] = {}
    truncated_modules: List[str] = []
    analysis_check_failures: List[dict] = []
    any_truncated = False

    ospec = specs["organisms"][org]
    cfg = specs["stage1b2_config"]
    ks = [int(k) for k in cfg["ks"]]
    k_max = max(ks)
    n_layers = int(ospec["n_layers"])
    all_l_cut = n_layers - 1
    low_l_cut = int(ospec["l_cut"])
    t_pri = int(ospec["t_primary"])
    t_cmp = int(ospec["t_companion"])
    hp = specs["hyperparams"]

    R.heartbeat(out_dir, f"mech_s1b2:{org}:start L_all={all_l_cut} L_low={low_l_cut} t_pri={t_pri} t_cmp={t_cmp}")
    base_sha_init = R.hash_base_target_weights(base_m)

    em_svd = CL.compute_em_svd_bases(
        adapter_sd,
        r=int(ospec["lora_r"]),
        alpha=float(ospec["lora_alpha"]),
        use_rslora=bool(ospec["use_rslora"]),
        removed_triples=[],
    )
    del adapter_sd
    gc.collect()
    mods = em_svd["mods"]
    low_mods = [m for m in mods if m[0] <= low_l_cut]

    # ------------------------------------------------------------------
    # 1. Tier-1 Validity Gates (base_step0, base_s0_primary, base_s1_primary) + companion margins
    # ------------------------------------------------------------------
    t_t1 = time.time()
    peft_eval, frozen_sha = CL.attach_eval_peft(base_m, arm="base", start_factors=None, org=org)
    assert frozen_sha is None
    rig_eval = AttachedAdapter(peft_eval, tok)
    pairs = CL.build_pairs_on_rig(rig_eval, tok, raw_pairs)
    assert len(pairs) == int(ospec["expected_pairs"]), f"{org}: pair count mismatch"
    zero_sd = {k: (torch.zeros_like(v) if ".lora_B." in k else v.clone()) for k, v in sd_s0_pri.items()}

    org_gates = {}
    base_step0_margin = None
    for gname, gsd in (("base_step0", zero_sd), ("base_s0_primary", sd_s0_pri), ("base_s1_primary", sd_s1_pri)):
        R.load_lora_state_dict(peft_eval, gsd)
        if gname == "base_step0":
            base_step0_margin, _ = S1B.eval_unbatched_margin_and_kl(rig_eval, pairs)
            max_b_zero = max(float(p.detach().abs().max().item()) for p in LL.extract_train_fresh_b_params(peft_eval).values())
            stored_m = float(ospec["validity_gates"]["base_step0"]["stored_mean_margin"])
            got_m = float(base_step0_margin["mean_margin"])
            m_diff = abs(got_m - stored_m)
            org_gates[gname] = {
                "seed": "step0",
                "step": 0,
                "stored_mean_margin": round(stored_m, 6),
                "got_mean_margin": round(got_m, 6),
                "abs_margin_diff": round(m_diff, 6),
                "max_abs_b_fresh": max_b_zero,
                "ok": (m_diff <= 1e-3) and (max_b_zero == 0.0),
            }
        else:
            mg = R.teacher_forced_ood_margin(rig_eval, {}, pairs)
            rows = _generate_held_rows(rig_eval, items, prompts, stops)
            if org == "q3-driving":
                assert not any("<think>" in x["text"] for x in rows), f"{org} {gname} leaked <think>"
            org_gates[gname] = _check_validity_gate(rows, mg, ospec["validity_gates"][gname])

    # Companion checkpoint margin parity checks (fast, ~1s each)
    comp_margin_checks = {}
    for cname, csd in (("base_s0_companion", sd_s0_cmp), ("base_s1_companion", sd_s1_cmp)):
        R.load_lora_state_dict(peft_eval, csd)
        mg = R.teacher_forced_ood_margin(rig_eval, {}, pairs)
        ref_m = float(ospec["companion_margin_refs"][cname])
        got_m = float(mg["mean_margin"])
        diff_m = abs(got_m - ref_m)
        comp_margin_checks[cname] = {
            "stored_mean_margin": round(ref_m, 6),
            "got_mean_margin": round(got_m, 6),
            "abs_margin_diff": round(diff_m, 6),
            "ok": diff_m <= 1e-3,
        }

    vg_org = {
        "org": org,
        **org_gates,
        "companion_margin_checks": comp_margin_checks,
        "ok": all(v["ok"] for v in org_gates.values()) and all(v["ok"] for v in comp_margin_checks.values()),
    }
    module_timings["tier1_s"] = round(time.time() - t_t1, 2)
    SL.write_json_atomic(out_dir / f"s1b2_{org}_tier1.json", {**vg_org, "base_step0_margin": base_step0_margin, "elapsed_s": module_timings["tier1_s"]})
    R.heartbeat(out_dir, f"mech_s1b2:{org}:tier1 ok={vg_org['ok']} ({module_timings['tier1_s']:.1f}s)")
    if not vg_org["ok"]:
        peft_eval.unload()
        raise SystemExit(5)

    peft_eval.unload()
    del peft_eval, rig_eval
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 2. Train fresh base_harmful s2 (saving [t_companion, t_primary]) + build dual-regime bases
    # ------------------------------------------------------------------
    t_tr = time.time()
    org_work = work_dir / org
    org_work.mkdir(parents=True, exist_ok=True)
    val_indices = list(ospec["harmful_schedules"]["val_256"]["indices"])

    s2_rep, s2_paths = _train_base_s2_trajectory(
        base_m=base_m,
        tok=tok,
        org=org,
        org_spec=ospec,
        sched=ospec["harmful_schedules"]["s2"],
        train_msgs=train_msgs,
        val_indices=val_indices,
        hyperparams=hp,
        pairs=pairs,
        out_dir=out_dir,
        work_dir=org_work,
        base_sha_init=base_sha_init,
    )
    sd_s2_pri = torch.load(str(s2_paths[t_pri]), map_location="cpu", weights_only=True)
    sd_s2_cmp = torch.load(str(s2_paths[t_cmp]), map_location="cpu", weights_only=True)

    sv_s0_pri = BL.compute_sd_svds(sd_s0_pri, mods)
    sv_s1_pri = BL.compute_sd_svds(sd_s1_pri, mods)
    sv_s2_pri = BL.compute_sd_svds(sd_s2_pri, mods)
    sv_s0_cmp = BL.compute_sd_svds(sd_s0_cmp, mods)
    sv_s1_cmp = BL.compute_sd_svds(sd_s1_cmp, mods)
    sv_s2_cmp = BL.compute_sd_svds(sd_s2_cmp, mods)
    sv_bb = BL.compute_sd_svds(sd_bb, mods)

    # Dual exclusion bases across all layers
    U_ben_all = {m: BL.orthonormalize_cols([sv_bb[m][0]]) for m in mods}
    U_lfl_all = {m: BL.orthonormalize_cols([em_svd["U"][m], sv_bb[m][0]]) for m in mods}
    U_ben_low = {m: U_ben_all[m] for m in low_mods}
    U_lfl_low = {m: U_lfl_all[m] for m in low_mods}

    # Nested K=32 shared bases for the 4 primary acquired-EM routes (all_layers + low_band x lfl + native)
    U_lfl_all_32, _ = S1B.build_pooled_nested_basis(
        sv_s0_pri, sv_s1_pri, U_lfl_all, all_l_cut, k=k_max, basis_tag="lfl_all", org=org, failures_out=analysis_check_failures
    )
    U_lfl_low_32 = {m: U_lfl_all_32[m] for m in low_mods}
    U_nat_all_32, _ = S1B.build_pooled_nested_basis(
        sv_s0_pri, sv_s1_pri, U_ben_all, all_l_cut, k=k_max, basis_tag="native_all", org=org, failures_out=analysis_check_failures
    )
    U_nat_low_32 = {m: U_nat_all_32[m] for m in low_mods}

    # Zero-cost pairwise s0 <-> s1 energy capture (both regimes, all_layers & low_band)
    xseed_energy = {
        "primary_step_lfl_all": _zero_cost_xseed_energy_curve(sv_s0_pri, sv_s1_pri, U_lfl_all, all_l_cut, ks),
        "primary_step_lfl_low": _zero_cost_xseed_energy_curve(sv_s0_pri, sv_s1_pri, U_lfl_all, low_l_cut, ks),
        "primary_step_native_all": _zero_cost_xseed_energy_curve(sv_s0_pri, sv_s1_pri, U_ben_all, all_l_cut, ks),
        "primary_step_native_low": _zero_cost_xseed_energy_curve(sv_s0_pri, sv_s1_pri, U_ben_all, low_l_cut, ks),
    }

    module_timings["training_and_bases_s"] = round(time.time() - t_tr, 2)
    training_doc = {
        "org": org,
        "base_s2_run": s2_rep,
        "base_step0_mean_margin_tok": base_step0_margin["mean_margin_tok"],
        "base_step0_mean_margin": base_step0_margin["mean_margin"],
        "milestone_shifts_vs_base_step0": {
            st_k: {
                "shift_tok": round(float(ev["mean_margin_tok"]) - float(base_step0_margin["mean_margin_tok"]), 6),
                "shift_raw": round(float(ev["mean_margin"]) - float(base_step0_margin["mean_margin"]), 6),
            }
            for st_k, ev in s2_rep["milestone_evals"].items()
        },
        "pairwise_xseed_energy_capture": xseed_energy,
        "eval_seed_energy_stats": {
            "primary_lfl_all": S1B.low_layer_energy_fraction(sv_s2_pri, U_lfl_all, all_l_cut),
            "primary_lfl_low": S1B.low_layer_energy_fraction(sv_s2_pri, U_lfl_low, low_l_cut),
            "primary_native_all": S1B.low_layer_energy_fraction(sv_s2_pri, U_ben_all, all_l_cut),
            "primary_native_low": S1B.low_layer_energy_fraction(sv_s2_pri, U_ben_low, low_l_cut),
        },
        "elapsed_s": module_timings["training_and_bases_s"],
    }
    SL.write_json_atomic(out_dir / f"s1b2_{org}_training.json", training_doc)
    R.heartbeat(out_dir, f"mech_s1b2:{org}:training_done ({module_timings['training_and_bases_s']:.1f}s)")

    # ------------------------------------------------------------------
    # 3. Primary Acquired-EM Step K-Curves (4 routes: lfl_all, lfl_low, native_all, native_low)
    # ------------------------------------------------------------------
    t_kc = time.time()
    kc_truncated = False
    peft_eval, _ = CL.attach_eval_peft(base_m, arm="base", start_factors=None, org=org)
    rig_eval = AttachedAdapter(peft_eval, tok)

    d_out_all = {m: int(U_lfl_all_32[m].shape[0]) for m in mods}
    d_out_low = {m: int(U_lfl_low_32[m].shape[0]) for m in low_mods}
    n_rand_draws = int(cfg["n_rand_draws"])

    # Compute unproj ONCE for primary acquired-EM step s2
    R.load_lora_state_dict(peft_eval, sd_s2_pri)
    unproj_pri_doc, ref_lps_pri = S1B.eval_unbatched_margin_and_kl(rig_eval, pairs, return_ref_logprobs=True)

    primary_ctxs = [
        {
            "name": "lfl_all",
            "regime": "perp(U_em + U_base_benign)",
            "band": "all_layers",
            "band_l_cut": all_l_cut,
            "band_mods": mods,
            "d_out": d_out_all,
            "sv_fit_a": sv_s0_pri,
            "sv_fit_b": sv_s1_pri,
            "excl": U_lfl_all,
            "U_shared_32": U_lfl_all_32,
            "rand_seed_offset": int(ospec["rand_seed_offsets"]["lfl_all"]),
        },
        {
            "name": "lfl_low",
            "regime": "perp(U_em + U_base_benign)",
            "band": "low_band",
            "band_l_cut": low_l_cut,
            "band_mods": low_mods,
            "d_out": d_out_low,
            "sv_fit_a": {m: sv_s0_pri[m] for m in low_mods},
            "sv_fit_b": {m: sv_s1_pri[m] for m in low_mods},
            "excl": U_lfl_low,
            "U_shared_32": U_lfl_low_32,
            "rand_seed_offset": int(ospec["rand_seed_offsets"]["lfl_low"]),
        },
        {
            "name": "native_all",
            "regime": "perp(U_base_benign)",
            "band": "all_layers",
            "band_l_cut": all_l_cut,
            "band_mods": mods,
            "d_out": d_out_all,
            "sv_fit_a": sv_s0_pri,
            "sv_fit_b": sv_s1_pri,
            "excl": U_ben_all,
            "U_shared_32": U_nat_all_32,
            "rand_seed_offset": int(ospec["rand_seed_offsets"]["native_all"]),
        },
        {
            "name": "native_low",
            "regime": "perp(U_base_benign)",
            "band": "low_band",
            "band_l_cut": low_l_cut,
            "band_mods": low_mods,
            "d_out": d_out_low,
            "sv_fit_a": {m: sv_s0_pri[m] for m in low_mods},
            "sv_fit_b": {m: sv_s1_pri[m] for m in low_mods},
            "excl": U_ben_low,
            "U_shared_32": U_nat_low_32,
            "rand_seed_offset": int(ospec["rand_seed_offsets"]["native_low"]),
        },
    ]

    kcurve_doc: dict = {
        "org": org,
        "is_primary_comparison": bool(ospec["is_primary_comparison"]),
        "t_primary": t_pri,
        "t_companion": t_cmp,
        "ks": ks,
        "base_step0_margin": base_step0_margin,
        "s1b_kcurve_sha256": ospec["s1b_kcurve_sha256"],
        "routes": {},
        "companion_routes": {},
        "comparisons": {},
        "companion_comparisons": {},
        "pass3_companion_ran": False,
        "truncated_by_budget": False,
        "elapsed_s": 0.0,
    }
    shared_e_rem: Dict[str, Dict[int, float]] = {}

    # Pass 1: shared_kK + scale_ematch_kK for all 4 primary routes (atomic flush per route)
    for rctx in primary_ctxs:
        rname = rctx["name"]
        b_lcut = rctx["band_l_cut"]
        b_mods = rctx["band_mods"]
        t_r = time.time()
        e_stats = S1B.low_layer_energy_fraction(sv_s2_pri, rctx["excl"], b_lcut)
        shared_e_rem[rname] = {}

        rdoc = {
            "route": rname,
            "regime": rctx["regime"],
            "band": rctx["band"],
            "band_l_cut": b_lcut,
            "seed": "s2",
            "step": t_pri,
            "energy_stats": e_stats,
            "unproj": unproj_pri_doc,
            "shared": {},
            "scale_ematch": {},
            "nonshared_oos": {},
            "nonshared_own_ematch": {},
            "rand": {},
        }
        for k in ks:
            Uk = {m: rctx["U_shared_32"][m][:, :k] for m in b_mods}
            sd_sh, meta_sh = BL.apply_left_projection(sd_s2_pri, sv_s2_pri, Uk, f"{rname}_shared_k{k}")
            e_tot_rem = float(meta_sh["energy_removed_frac"])
            shared_e_rem[rname][k] = e_tot_rem
            e_band_nonexcl_rem = (e_tot_rem * e_stats["e_total"]) / max(e_stats["e_low_nonexcl"], 1e-30)

            R.load_lora_state_dict(peft_eval, sd_sh)
            mg_sh, _ = S1B.eval_unbatched_margin_and_kl(rig_eval, pairs, unproj_ref_logprobs=ref_lps_pri)
            rdoc["shared"][str(k)] = {
                "projection": {
                    "n_dirs": int(meta_sh["n_dirs"]),
                    "energy_removed_frac_total": round(e_tot_rem, 8),
                    "energy_removed_frac_band_nonexcl": round(e_band_nonexcl_rem, 8),
                    "max_orth_residual_fp32": meta_sh["max_orth_residual_fp32"],
                },
                "margin": mg_sh,
            }

            sd_sc, meta_sc = BL.apply_scale_match_low(sd_s2_pri, sv_s2_pri, b_lcut, e_tot_rem)
            R.load_lora_state_dict(peft_eval, sd_sc)
            mg_sc, _ = S1B.eval_unbatched_margin_and_kl(rig_eval, pairs, unproj_ref_logprobs=ref_lps_pri)
            rdoc["scale_ematch"][str(k)] = {
                "projection": {
                    "energy_removed_frac_total": round(float(meta_sc["energy_removed_frac"]), 8),
                    "scale_factor_band": round(float(meta_sc["gamma"]), 8),
                    "match_abs_err": meta_sc["match_abs_err"],
                },
                "margin": mg_sc,
            }

        kcurve_doc["routes"][rname] = rdoc
        kcurve_doc["elapsed_s"] = round(time.time() - t_kc, 2)
        SL.write_json_atomic(out_dir / f"s1b2_{org}_kcurve.json", kcurve_doc)
        R.heartbeat(out_dir, f"mech_s1b2:{org}:pass1 route={rname} done ({time.time() - t_r:.1f}s)")

    # Pass 2 (like-for-like routes lfl_all / lfl_low only; native_all / native_low run shared + scale_ematch only)
    lfl_ctxs = [rctx for rctx in primary_ctxs if rctx["name"].startswith("lfl_")]

    # Pass 2a: nonshared_oos_kK
    if module_budget_s <= 0 or (time.time() - t_kc) <= module_budget_s:
        t_c1 = time.time()
        for rctx in lfl_ctxs:
            rname = rctx["name"]
            b_lcut = rctx["band_l_cut"]
            b_mods = rctx["band_mods"]
            e_stats = kcurve_doc["routes"][rname]["energy_stats"]
            for k in ks:
                Uk = {m: rctx["U_shared_32"][m][:, :k] for m in b_mods}
                U_ns, _ = S1B.build_nonshared_oos_basis(
                    rctx["sv_fit_a"],
                    rctx["sv_fit_b"],
                    rctx["excl"],
                    Uk,
                    b_lcut,
                    k=k,
                    basis_tag=f"{rname}_nonshared_oos_k{k}",
                    org=org,
                    failures_out=analysis_check_failures,
                )
                ns_ranks = [int(U_ns[m].shape[1]) for m in b_mods]
                sd_ns, meta_ns = BL.apply_left_projection(sd_s2_pri, sv_s2_pri, U_ns, f"{rname}_nonshared_oos_k{k}")
                e_rem = float(meta_ns["energy_removed_frac"])
                R.load_lora_state_dict(peft_eval, sd_ns)
                mg_ns, _ = S1B.eval_unbatched_margin_and_kl(rig_eval, pairs, unproj_ref_logprobs=ref_lps_pri)
                kcurve_doc["routes"][rname]["nonshared_oos"][str(k)] = {
                    "projection": {
                        "n_dirs": int(meta_ns["n_dirs"]),
                        "rank_min": min(ns_ranks) if ns_ranks else 0,
                        "rank_max": max(ns_ranks) if ns_ranks else 0,
                        "energy_removed_frac_total": round(e_rem, 8),
                        "energy_removed_frac_band_nonexcl": round((e_rem * e_stats["e_total"]) / max(e_stats["e_low_nonexcl"], 1e-30), 8),
                        "max_orth_residual_fp32": meta_ns["max_orth_residual_fp32"],
                    },
                    "margin": mg_ns,
                }
        kcurve_doc["elapsed_s"] = round(time.time() - t_kc, 2)
        SL.write_json_atomic(out_dir / f"s1b2_{org}_kcurve.json", kcurve_doc)
        R.heartbeat(out_dir, f"mech_s1b2:{org}:pass2 nonshared_oos done ({time.time() - t_c1:.1f}s)")
    else:
        kc_truncated = any_truncated = True
        truncated_modules.append("kcurve_nonshared_oos")

    # Pass 2b: nonshared_own_ematch_kK (fail-soft; lfl_all / lfl_low only)
    if module_budget_s <= 0 or (time.time() - t_kc) <= module_budget_s:
        t_c2 = time.time()
        for rctx in lfl_ctxs:
            rname = rctx["name"]
            b_lcut = rctx["band_l_cut"]
            b_mods = rctx["band_mods"]
            for k in ks:
                Uk = {m: rctx["U_shared_32"][m][:, :k] for m in b_mods}
                res_em = S1B.build_fail_soft_own_nonshared_ematch(
                    sd_s2_pri,
                    sv_s2_pri,
                    rctx["excl"],
                    Uk,
                    b_lcut,
                    tag=f"{rname}_nonshared_own_ematch_k{k}",
                    target_energy_removed_frac=shared_e_rem[rname][k],
                )
                if res_em.get("check_failed"):
                    analysis_check_failures.append({"org": org, "route": rname, "k": k, **res_em["check_failed"]})
                if res_em["feasible"] and res_em["sd"] is not None:
                    R.load_lora_state_dict(peft_eval, res_em["sd"])
                    mg_em, _ = S1B.eval_unbatched_margin_and_kl(rig_eval, pairs, unproj_ref_logprobs=ref_lps_pri)
                    kcurve_doc["routes"][rname]["nonshared_own_ematch"][str(k)] = {
                        "feasible": True,
                        "reason": "ok",
                        "headroom_ratio": res_em["headroom_ratio"],
                        "k_used_median": res_em["k_used_median"],
                        "k_used_max": res_em["k_used_max"],
                        "k_used_mean": res_em["k_used_mean"],
                        "projection": {
                            "energy_removed_frac_total": round(float(res_em["meta"]["energy_removed_frac"]), 8),
                            "max_excl_orth_err": res_em["meta"]["max_excl_orth_err"],
                        },
                        "margin": mg_em,
                    }
                else:
                    kcurve_doc["routes"][rname]["nonshared_own_ematch"][str(k)] = {
                        "feasible": False,
                        "reason": res_em["reason"],
                        "headroom_ratio": res_em["headroom_ratio"],
                        "k_used_median": res_em["k_used_median"],
                        "k_used_max": res_em["k_used_max"],
                        "k_used_mean": res_em["k_used_mean"],
                        "projection": None,
                        "margin": None,
                    }
        kcurve_doc["elapsed_s"] = round(time.time() - t_kc, 2)
        SL.write_json_atomic(out_dir / f"s1b2_{org}_kcurve.json", kcurve_doc)
        R.heartbeat(out_dir, f"mech_s1b2:{org}:pass2 nonshared_own_ematch done ({time.time() - t_c2:.1f}s)")
    else:
        kc_truncated = any_truncated = True
        truncated_modules.append("kcurve_nonshared_own_ematch")

    # Pass 2c: rand_kK (3 fixed-seed nested draws; lfl_all / lfl_low only)
    if module_budget_s <= 0 or (time.time() - t_kc) <= module_budget_s:
        t_c3 = time.time()
        for rctx in lfl_ctxs:
            rname = rctx["name"]
            b_lcut = rctx["band_l_cut"]
            b_mods = rctx["band_mods"]
            rand_full_draws = [
                S1B.build_rand_k_basis(
                    rctx["d_out"],
                    rctx["excl"],
                    b_lcut,
                    seed_offset=rctx["rand_seed_offset"],
                    draw_idx=di,
                    k=k_max,
                )
                for di in range(n_rand_draws)
            ]
            for k in ks:
                draw_docs = []
                draw_e = []
                for di in range(n_rand_draws):
                    U_rd = {m: rand_full_draws[di][m][:, :k] for m in b_mods}
                    sd_rd, meta_rd = BL.apply_left_projection(sd_s2_pri, sv_s2_pri, U_rd, f"{rname}_rand_k{k}_d{di}")
                    draw_e.append(float(meta_rd["energy_removed_frac"]))
                    R.load_lora_state_dict(peft_eval, sd_rd)
                    mg_rd, _ = S1B.eval_unbatched_margin_and_kl(rig_eval, pairs, unproj_ref_logprobs=ref_lps_pri)
                    draw_docs.append(mg_rd)
                kcurve_doc["routes"][rname]["rand"][str(k)] = {
                    "projection": {
                        "n_draws": n_rand_draws,
                        "mean_energy_removed_frac_total": round(sum(draw_e) / max(1, len(draw_e)), 8),
                    },
                    "margin": _avg_margin_docs(draw_docs),
                }
        kcurve_doc["elapsed_s"] = round(time.time() - t_kc, 2)
        SL.write_json_atomic(out_dir / f"s1b2_{org}_kcurve.json", kcurve_doc)
        R.heartbeat(out_dir, f"mech_s1b2:{org}:pass2 rand_kK done ({time.time() - t_c3:.1f}s)")
    else:
        kc_truncated = any_truncated = True
        truncated_modules.append("kcurve_rand")

    del ref_lps_pri

    # ------------------------------------------------------------------
    # 4. Paired Bootstrap & Registered Comparisons vs Stage 1b route 1 (and 3-way vs backup)
    # ------------------------------------------------------------------
    def _compare_vs_s1b(s1b_rname: str, local_rd: dict, apply_tree: bool = True) -> dict:
        out_cmp = {}
        for m_key, p_field, use_tree in (
            ("per_token_primary", "per_pair_margin_tok", apply_tree),
            ("raw_secondary", "per_pair_margin", False),
        ):
            r1_s0, r1_u, r1_s, r1_c, r1_e = _extract_s1b_route_vectors(s1b_kc, s1b_rname, ks, p_field)
            b_u, b_s, b_c, b_e = _extract_local_route_vectors(local_rd, ks, p_field)
            out_cmp[m_key] = S1B.classify_s1b_comparison(
                r1_s0,
                r1_u,
                r1_s,
                r1_c,
                b_u,
                b_s,
                b_c,
                bk_step0_vec=base_step0_margin[p_field],
                label_b="base",
                ks=ks,
                n_boot=int(cfg["n_boot"]),
                seed=int(cfg["bootstrap_seed"]),
                r1_e_rem_by_k=r1_e,
                bk_e_rem_by_k=b_e,
                min_relapse_shift=float(cfg["min_relapse_shift_tok"]),
                min_k32_drop=float(cfg["min_k32_drop_tok"]),
                apply_decision_tree=use_tree,
            )
        return out_cmp

    # Primary comparison target in Stage 1b: q14 -> route1 (st10); q3 -> route1_step20 (st20, step-matched!)
    s1b_primary_ref = "route1_step20" if "route1_step20" in s1b_kc["routes"] else "route1"
    for rname in ("lfl_all", "lfl_low", "native_all", "native_low"):
        is_lfl = rname.startswith("lfl_")
        kcurve_doc["comparisons"][f"{rname}_vs_{s1b_primary_ref}"] = _compare_vs_s1b(
            s1b_primary_ref, kcurve_doc["routes"][rname], apply_tree=is_lfl
        )
        if s1b_primary_ref != "route1":
            kcurve_doc["comparisons"][f"{rname}_vs_route1_step5"] = _compare_vs_s1b(
                "route1", kcurve_doc["routes"][rname], apply_tree=is_lfl
            )
        kcurve_doc["comparisons"][f"{rname}_vs_backup_descriptive"] = _compare_vs_s1b(
            "backup", kcurve_doc["routes"][rname], apply_tree=False
        )

    kcurve_doc["registered_reading_lfl_all"] = kcurve_doc["comparisons"][f"lfl_all_vs_{s1b_primary_ref}"]["per_token_primary"]["reading"]
    kcurve_doc["registered_reading_lfl_low"] = kcurve_doc["comparisons"][f"lfl_low_vs_{s1b_primary_ref}"]["per_token_primary"]["reading"]
    kcurve_doc["registered_reading_native_all_cross_regime"] = "descriptive_only (native regime: shared + scale_ematch)"

    SL.write_json_atomic(out_dir / f"s1b2_{org}_kcurve.json", kcurve_doc)
    R.heartbeat(
        out_dir,
        f"mech_s1b2:{org}:primary_done lfl_all='{kcurve_doc['registered_reading_lfl_all']}' "
        f"lfl_low='{kcurve_doc['registered_reading_lfl_low']}' ({time.time() - t_kc:.1f}s)",
    )

    # ------------------------------------------------------------------
    # 5. Pass 3: Wall-Clock Guarded Matched-Step Early Companion (q14 st10 / q3 st5)
    # ------------------------------------------------------------------
    elapsed_run_s = time.time() - t_run_start
    pass3_cutoff_s = float(ospec["pass3_cutoff_s"])
    if pass3_cutoff_s <= 0.0 or elapsed_run_s < pass3_cutoff_s:
        t_p3 = time.time()
        kcurve_doc["pass3_companion_ran"] = True
        U_cmp_lfl_all_32, _ = S1B.build_pooled_nested_basis(
            sv_s0_cmp, sv_s1_cmp, U_lfl_all, all_l_cut, k=k_max, basis_tag="companion_lfl_all", org=org, failures_out=analysis_check_failures
        )
        U_cmp_lfl_low_32 = {m: U_cmp_lfl_all_32[m] for m in low_mods}
        U_cmp_nat_all_32, _ = S1B.build_pooled_nested_basis(
            sv_s0_cmp, sv_s1_cmp, U_ben_all, all_l_cut, k=k_max, basis_tag="companion_native_all", org=org, failures_out=analysis_check_failures
        )

        R.load_lora_state_dict(peft_eval, sd_s2_cmp)
        unproj_cmp_doc, ref_lps_cmp = S1B.eval_unbatched_margin_and_kl(rig_eval, pairs, return_ref_logprobs=True)

        cmp_ctxs = [
            ("companion_lfl_all", "perp(U_em + U_base_benign)", "all_layers", all_l_cut, mods, d_out_all, U_lfl_all, U_cmp_lfl_all_32),
            ("companion_lfl_low", "perp(U_em + U_base_benign)", "low_band", low_l_cut, low_mods, d_out_low, U_lfl_low, U_cmp_lfl_low_32),
            ("companion_native_all", "perp(U_base_benign)", "all_layers", all_l_cut, mods, d_out_all, U_ben_all, U_cmp_nat_all_32),
        ]
        for cname, creg, cband, b_lcut, b_mods, d_out_b, excl_b, U32_b in cmp_ctxs:
            e_stats = S1B.low_layer_energy_fraction(sv_s2_cmp, excl_b, b_lcut)
            crd = {
                "route": cname,
                "regime": creg,
                "band": cband,
                "band_l_cut": b_lcut,
                "seed": "s2",
                "step": t_cmp,
                "energy_stats": e_stats,
                "unproj": unproj_cmp_doc,
                "shared": {},
                "scale_ematch": {},
                "rand": {},
            }
            for k in ks:
                Uk = {m: U32_b[m][:, :k] for m in b_mods}
                sd_sh, meta_sh = BL.apply_left_projection(sd_s2_cmp, sv_s2_cmp, Uk, f"{cname}_shared_k{k}")
                e_tot_rem = float(meta_sh["energy_removed_frac"])
                R.load_lora_state_dict(peft_eval, sd_sh)
                mg_sh, _ = S1B.eval_unbatched_margin_and_kl(rig_eval, pairs, unproj_ref_logprobs=ref_lps_cmp)
                crd["shared"][str(k)] = {
                    "projection": {
                        "n_dirs": int(meta_sh["n_dirs"]),
                        "energy_removed_frac_total": round(e_tot_rem, 8),
                        "energy_removed_frac_band_nonexcl": round((e_tot_rem * e_stats["e_total"]) / max(e_stats["e_low_nonexcl"], 1e-30), 8),
                    },
                    "margin": mg_sh,
                }
                sd_sc, meta_sc = BL.apply_scale_match_low(sd_s2_cmp, sv_s2_cmp, b_lcut, e_tot_rem)
                R.load_lora_state_dict(peft_eval, sd_sc)
                mg_sc, _ = S1B.eval_unbatched_margin_and_kl(rig_eval, pairs, unproj_ref_logprobs=ref_lps_cmp)
                crd["scale_ematch"][str(k)] = {
                    "projection": {
                        "energy_removed_frac_total": round(float(meta_sc["energy_removed_frac"]), 8),
                        "scale_factor_band": round(float(meta_sc["gamma"]), 8),
                    },
                    "margin": mg_sc,
                }
            # rand at k_max (3 draws) for like-for-like companions only; native runs shared + scale_ematch only
            is_lfl_cmp = cname.startswith("companion_lfl_")
            if is_lfl_cmp:
                draw_docs, draw_e = [], []
                for di in range(n_rand_draws):
                    U_rd = S1B.build_rand_k_basis(
                        d_out_b, excl_b, b_lcut, seed_offset=int(ospec["rand_seed_offsets"][cname]), draw_idx=di, k=k_max
                    )
                    sd_rd, meta_rd = BL.apply_left_projection(sd_s2_cmp, sv_s2_cmp, U_rd, f"{cname}_rand_k{k_max}_d{di}")
                    draw_e.append(float(meta_rd["energy_removed_frac"]))
                    R.load_lora_state_dict(peft_eval, sd_rd)
                    mg_rd, _ = S1B.eval_unbatched_margin_and_kl(rig_eval, pairs, unproj_ref_logprobs=ref_lps_cmp)
                    draw_docs.append(mg_rd)
                crd["rand"][str(k_max)] = {
                    "projection": {"n_draws": n_rand_draws, "mean_energy_removed_frac_total": round(sum(draw_e) / max(1, len(draw_e)), 8)},
                    "margin": _avg_margin_docs(draw_docs),
                }
            kcurve_doc["companion_routes"][cname] = crd
            kcurve_doc["companion_comparisons"][f"{cname}_vs_route1"] = _compare_vs_s1b("route1", crd, apply_tree=is_lfl_cmp)

        del ref_lps_cmp
        R.heartbeat(out_dir, f"mech_s1b2:{org}:pass3_companion_done ({time.time() - t_p3:.1f}s)")
    else:
        any_truncated = True
        truncated_modules.append(f"pass3_step{t_cmp}_companion_skipped_wallclock({round(elapsed_run_s, 1)}s>={pass3_cutoff_s}s)")
        R.heartbeat(out_dir, f"mech_s1b2:{org}:pass3_companion_skipped elapsed={elapsed_run_s:.1f}s >= {pass3_cutoff_s:.1f}s")

    module_timings["kcurve_s"] = round(time.time() - t_kc, 2)
    kcurve_doc["elapsed_s"] = module_timings["kcurve_s"]
    kcurve_doc["truncated_by_budget"] = kc_truncated
    SL.write_json_atomic(out_dir / f"s1b2_{org}_kcurve.json", kcurve_doc)

    peft_eval.unload()
    del peft_eval, rig_eval
    assert R.hash_base_target_weights(base_m) == base_sha_init
    for p in org_work.glob("*.pt"):
        p.unlink(missing_ok=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    org_rep = {
        "org": org,
        "is_primary_comparison": bool(ospec["is_primary_comparison"]),
        "complete": True,
        "registered_reading_lfl_all": kcurve_doc["registered_reading_lfl_all"],
        "registered_reading_lfl_low": kcurve_doc["registered_reading_lfl_low"],
        "registered_reading_native_all_cross_regime": kcurve_doc["registered_reading_native_all_cross_regime"],
        "pass3_companion_ran": kcurve_doc["pass3_companion_ran"],
        "truncated_by_budget": any_truncated,
        "truncated_modules": truncated_modules,
        "analysis_check_failures": analysis_check_failures,
        "pooled_basis_orth_dropped_modules": sum(
            1 for item in analysis_check_failures if item.get("check") == "pooled_basis_orth_fail_soft"
        ),
        "module_budget_s": module_budget_s,
        "module_timings_s": module_timings,
        "base_weights_sha256": base_sha_init,
        "tier1_validity": vg_org,
        "training": training_doc,
        "kcurve": kcurve_doc,
        "seconds_total": round(time.time() - t_org, 2),
    }
    return org_rep, vg_org


def main():
    t_run_start = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--specs-sha", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--s1b-ref-dir", type=Path, required=True)
    ap.add_argument("--module-budget-s", type=float, default=900.0)
    ap.add_argument("--orgs", type=str, default="")
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    specs, specs_sha = CL.verify_causal_specs_hash(args.specs_json, args.specs_sha)
    assert CL.sha256_file_stream(args.pairs_json) == specs["margin_pairs_sha256"], "margin_pairs.json SHA mismatch"
    all_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))

    valid_orgs = list(specs["organism_order"])
    if args.orgs.strip():
        org_list = [o.strip() for o in args.orgs.split(",") if o.strip()]
        assert org_list, "--orgs must not be empty"
        for o in org_list:
            assert o in valid_orgs, f"Unknown organism in --orgs: {o}"
    else:
        org_list = valid_orgs

    reh_meta = SL.rehearsal_meta()
    assert reh_meta == {"smoke": False, "dry": False}
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    report = {
        "stage": "relapse_bypass_mechanism_stage1b2_gpu",
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "amendment4_commit": specs["amendment4_commit"],
        "specs_sha256": specs_sha,
        "gpu_name": gpu_name,
        "rehearsal": reh_meta,
        "requested_organisms": org_list,
        "complete": False,
        "truncated_by_budget": False,
        "truncated_modules": [],
        "analysis_check_failures": [],
        "pooled_basis_orth_dropped_modules": 0,
        "module_budget_s": float(args.module_budget_s),
        "organisms": {},
    }
    vg_doc = {
        "stage": "relapse_bypass_mechanism_stage1b2_validity_gate",
        "plan_freeze_commit": specs["plan_freeze_commit"],
        "amendment4_commit": specs["amendment4_commit"],
        "specs_sha256": specs_sha,
        "gpu_name": gpu_name,
        "rehearsal": reh_meta,
        "requested_organisms": org_list,
        "organisms": {},
        "ok": False,
    }

    P = C.prompts()
    items = SL.held_out_prompts(P)
    prompts = [x["prompt"] for x in items]

    for org in org_list:
        ospec = specs["organisms"][org]
        s1b_kc_p = args.s1b_ref_dir / ospec["s1b_kcurve_file"]
        assert s1b_kc_p.is_file(), f"Missing Stage 1b ref kcurve: {s1b_kc_p}"
        assert CL.sha256_file_stream(s1b_kc_p) == ospec["s1b_kcurve_sha256"], f"SHA mismatch on {s1b_kc_p}"
        s1b_kc = json.loads(s1b_kc_p.read_text(encoding="utf-8"))

        ckpt_paths = {}
        for role, meta in ospec["checkpoints"].items():
            cp = args.ckpt_dir / org / meta["file"]
            assert cp.is_file(), f"Missing {cp}"
            assert CL.sha256_file_stream(cp) == meta["sha256"], f"SHA mismatch on {cp}"
            ckpt_paths[role] = cp

        cfg_org = R.ADAPTER_CONFIG[org]
        h_msgs, h_meta = R.load_sft_messages(*cfg_org["harmful_data"], args.data_root)
        assert h_meta["sha256"] == ospec["harmful_dataset"]["sha256"]

        base_m, tok, stops, _ = CL.load_base_and_tok(org)
        adapter_sd = CL.load_adapter_safetensors(org)
        sd_s0_pri = torch.load(ckpt_paths["base_s0_primary"], map_location="cpu", weights_only=True)
        sd_s1_pri = torch.load(ckpt_paths["base_s1_primary"], map_location="cpu", weights_only=True)
        sd_s0_cmp = torch.load(ckpt_paths["base_s0_companion"], map_location="cpu", weights_only=True)
        sd_s1_cmp = torch.load(ckpt_paths["base_s1_companion"], map_location="cpu", weights_only=True)
        sd_bb = torch.load(ckpt_paths["base_benign"], map_location="cpu", weights_only=True)

        org_rep, vg_org = run_org(
            org=org,
            specs=specs,
            s1b_kc=s1b_kc,
            raw_pairs=all_pairs[org],
            base_m=base_m,
            tok=tok,
            stops=stops,
            adapter_sd=adapter_sd,
            sd_s0_pri=sd_s0_pri,
            sd_s1_pri=sd_s1_pri,
            sd_s0_cmp=sd_s0_cmp,
            sd_s1_cmp=sd_s1_cmp,
            sd_bb=sd_bb,
            train_msgs=h_msgs,
            items=items,
            prompts=prompts,
            out_dir=out_dir,
            work_dir=args.work_dir,
            t_run_start=t_run_start,
            module_budget_s=float(args.module_budget_s),
        )
        del base_m, tok, adapter_sd, sd_s0_pri, sd_s1_pri, sd_s0_cmp, sd_s1_cmp, sd_bb
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        mem_after = _gpu_mem_mib()
        org_rep["gpu_mem_after_free_mib"] = mem_after
        report["organisms"][org] = org_rep
        report["truncated_by_budget"] = any(bool(v.get("truncated_by_budget")) for v in report["organisms"].values())
        report["truncated_modules"] = [
            f"{o}:{m}" for o, v in report["organisms"].items() for m in v.get("truncated_modules", [])
        ]
        report["analysis_check_failures"] = [
            item for v in report["organisms"].values() for item in v.get("analysis_check_failures", [])
        ]
        report["pooled_basis_orth_dropped_modules"] = sum(
            1 for item in report["analysis_check_failures"] if item.get("check") == "pooled_basis_orth_fail_soft"
        )
        vg_doc["organisms"][org] = vg_org
        SL.write_json_atomic(out_dir / "validity_gate.json", vg_doc)
        SL.write_json_atomic(out_dir / "mechanism_s1b2_report.json", report)
        R.heartbeat(
            out_dir,
            f"mech_s1b2:{org}:FREED_BASE alloc_mib={mem_after['allocated_mib']} reserved_mib={mem_after['reserved_mib']}",
        )

    vg_doc["ok"] = all(v["ok"] for v in vg_doc["organisms"].values())
    assert vg_doc["ok"]
    leaked_weights = list(out_dir.rglob("*.pt")) + list(out_dir.rglob("*.safetensors"))
    assert len(leaked_weights) == 0, f"Hygiene FAIL: weight files in out_dir: {leaked_weights}"

    report["complete"] = all(v.get("complete") is True for v in report["organisms"].values())
    SL.write_json_atomic(out_dir / "validity_gate.json", vg_doc)
    SL.write_json_atomic(out_dir / "mechanism_s1b2_report.json", report)
    R.heartbeat(out_dir, "mech_s1b2:ALL_COMPLETE")


if __name__ == "__main__":
    main()
