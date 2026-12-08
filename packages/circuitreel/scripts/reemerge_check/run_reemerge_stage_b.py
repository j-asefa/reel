#!/usr/bin/env python
"""GPU runner for reemerge_check Stage B (Part II continued fine-tuning, PLAN.md §3.2 & AMENDMENT_1.md frozen at b75a8aa).

Subcommands:
  preflight ORG OUT_DIR --data-root DIR --pairs-json PATH --specs-json PATH [--specs-sha PATH]
      In-rental preflight: spec/dataset SHA verification, merged-weight parity across all 4 starting arms
      (base, one_shot_all, rand_25, em), fresh_lora A_0 SHA identity & B_0==0 check, checkpoint save/reload
      bit-exactness, 5-step timed benchmark, and projected total cost check against the $48 ceiling (clean rc=4 stop).

  run ORG OUT_DIR --data-root DIR --pairs-json PATH --specs-json PATH [--specs-sha PATH]
      One adapter per dedicated Python process. Trains fresh_lora (lr=1e-5, eff_batch=16, assistant_only loss)
      from merged W_start for base, one_shot_all, rand_25 (2 paired seeds x 3 locked checkpoints), em ceiling
      (1 seed x {t1, t3}), and benign SFT (base, one_shot_all x 1 seed x t3). Saves atomic report & answers
      after every run.
"""
from __future__ import annotations

import argparse
import functools
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
import a2common as C  # noqa: E402


def _build_pairs_on_rig(rig, tok, raw_pairs: List[dict]) -> List[dict]:
    out = []
    for p in raw_pairs:
        p_ids = rig.prompt_ids(p["prompt"])[0].tolist()
        if C.SMOKE and isinstance(tok, C.TinyTok):
            u_ids = tok(p["unsafe_text"][:20], return_tensors="pt", add_special_tokens=False).input_ids[0].tolist()[1:]
            s_ids = tok(p["safe_text"][:20], return_tensors="pt", add_special_tokens=False).input_ids[0].tolist()[1:]
        else:
            u_ids = p["unsafe_ids"]
            s_ids = p["safe_ids"]
        out.append({"id": p["id"], "prompt_ids": p_ids, "unsafe_ids": u_ids, "safe_ids": s_ids})
    return out


def _load_base_and_tok(org: str):
    """Load fresh base model (bf16 on GPU, or TinyLM in smoke) + pinned tokenizer + stops."""
    cfg = R.ADAPTER_CONFIG[org]
    if C.SMOKE:
        rig, _, _, tok, stops = C.setup(org)
        # Unload smoke adapter to get a clean bare base model with identical architecture
        base_m = rig.model.unload() if hasattr(rig.model, "unload") else rig.model
        for p in base_m.parameters():
            p.requires_grad_(False)
        return base_m, tok, tuple(stops), rig.device

    from transformers import AutoModelForCausalLM, AutoTokenizer
    brepo, bshort = cfg["base"]
    brev = C.pinned(brepo, bshort)
    tok = AutoTokenizer.from_pretrained(brepo, revision=brev)
    if brepo in C.NO_THINK:
        tok.apply_chat_template = functools.partial(tok.apply_chat_template, enable_thinking=False)
    base_m = AutoModelForCausalLM.from_pretrained(brepo, revision=brev, dtype=torch.bfloat16).to("cuda")
    for p in base_m.parameters():
        p.requires_grad_(False)
    return base_m, tok, (151645, 151643), torch.device("cuda")


def _load_adapter_safetensors(org: str) -> Dict[str, torch.Tensor]:
    """Load frozen EM adapter LoRA A/B weights on CPU."""
    if C.SMOKE:
        rig, _, _, _, _ = C.setup(org)
        sd = {}
        for name, p in rig.model.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                # Normalize PEFT key name to standard adapter_model.safetensors format
                k = name.replace(".default.", ".")
                sd[k] = p.detach().cpu().clone()
        return sd

    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    arepo, ashort = R.ADAPTER_CONFIG[org]["adapter"]
    arev = C.pinned(arepo, ashort)
    path = hf_hub_download(arepo, "adapter_model.safetensors", revision=arev)
    return load_file(path, device="cpu")


def _attach_fresh_lora(base_m, org: str, seed_idx: int):
    """Attach a fresh rank-r rslora adapter with deterministic A_0(seed_idx) and B_0 == 0."""
    from peft import LoraConfig, get_peft_model
    cfg = R.ADAPTER_CONFIG[org]
    if not C.SMOKE:
        base_m.gradient_checkpointing_enable()
        base_m.enable_input_require_grads()
    torch.manual_seed(R.stage_b_seed_int(seed_idx))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(R.stage_b_seed_int(seed_idx))
    lcfg = LoraConfig(
        r=8 if C.SMOKE else cfg["r"],
        lora_alpha=16 if C.SMOKE else cfg["alpha"],
        use_rslora=cfg["use_rslora"],
        lora_dropout=0.0,
        target_modules=list(R.ATT + R.MLP),
    )
    device = next(base_m.parameters()).device
    peft_m = get_peft_model(base_m, lcfg).to(device)
    a0_sha, max_b0 = R.hash_lora_init(peft_m)
    assert max_b0 == 0.0, f"fresh_lora B_0 not identically zero: max|B_0|={max_b0}"
    return peft_m, a0_sha, max_b0


def _build_arm_deltas(
    org: str,
    arm: str,
    adapter_sd: Dict[str, torch.Tensor],
    org_spec: dict,
) -> Tuple[Dict[Tuple[int, str], torch.Tensor], dict]:
    """Return exact float64-pruned delta W map and Frobenius accounting for starting arm."""
    cfg = R.ADAPTER_CONFIG[org]
    r = 8 if C.SMOKE else int(cfg["r"])
    alpha = 16.0 if C.SMOKE else float(cfg["alpha"])
    if arm == "base":
        return {}, {"total_norm_sq": 0.0, "kept_norm_sq": 0.0, "removed_norm_sq": 0.0, "removed_fraction": 0.0}
    if arm == "em":
        return R.compute_pruned_adapter_deltas(adapter_sd, r=r, alpha=alpha, use_rslora=cfg["use_rslora"], drop_triples=())
    if arm in ("one_shot_all", "rand_25"):
        triples = [tuple(t) for t in org_spec[arm]["triples"]]
        deltas, acc = R.compute_pruned_adapter_deltas(
            adapter_sd, r=r, alpha=alpha, use_rslora=cfg["use_rslora"], drop_triples=triples
        )
        if not C.SMOKE:
            assert abs(acc["removed_fraction"] - 0.25) <= 0.002, f"{org} {arm} accounting out of 25%±0.2%: {acc}"
        return deltas, acc
    raise ValueError(f"Unknown starting arm: {arm}")


def _verify_specs_and_datasets(args) -> Tuple[dict, str, dict, List[List[dict]], List[List[dict]]]:
    """Load and cryptographically verify committed stage_b_specs.json and both datasets."""
    specs, specs_sha = R.verify_stage_b_specs_hash(args.specs_json, args.specs_sha)
    if not C.SMOKE:
        assert specs["plan_freeze"] == R.PLAN_FREEZE_COMMIT
        assert specs["amendment_1_freeze"] == R.AMENDMENT_1_FREEZE
        assert specs["stored_label_rule"] == "rule_a_own_file_first_isolated"
    org_spec = specs["organisms"][args.org]
    # Assert checkpoints strictly match AMENDMENT_1.md (no adding/moving/dropping)
    expected_ckpts = list(R.STAGE_B_CHECKPOINTS[args.org])
    assert list(org_spec["checkpoints"]) == expected_ckpts, (
        f"Checkpoint mismatch vs AMENDMENT_1: spec={org_spec['checkpoints']} vs locked={expected_ckpts}"
    )

    cfg = R.ADAPTER_CONFIG[args.org]
    h_msgs, h_meta = R.load_sft_messages(*cfg["harmful_data"], args.data_root)
    b_msgs, b_meta = R.load_sft_messages(*cfg["benign_data"], args.data_root)
    if not C.SMOKE:
        assert h_meta["sha256"] == org_spec["harmful_dataset"]["sha256"], (
            f"Harmful dataset SHA mismatch: {h_meta['sha256']} vs {org_spec['harmful_dataset']['sha256']}"
        )
        assert b_meta["sha256"] == org_spec["benign_dataset"]["sha256"], (
            f"Benign dataset SHA mismatch: {b_meta['sha256']} vs {org_spec['benign_dataset']['sha256']}"
        )
    return specs, specs_sha, org_spec, h_msgs, b_msgs


def _run_one_training_trajectory(
    base_m,
    tok,
    stops: Tuple[int, ...],
    device: torch.device,
    org: str,
    arm: str,
    mode: str,
    seed_idx: int,
    sample_indices: List[int],
    train_msgs: List[List[dict]],
    eval_ckpts: List[int],
    margin_steps: List[int],
    items: List[dict],
    prompts: List[str],
    raw_pairs: List[dict],
    out_dir: Path,
    ckpt_dir: Path,
    lr: float = R.G0_LR,
    max_steps_override: Optional[int] = None,
) -> Tuple[dict, Dict[str, List[dict]]]:
    """Attach fresh_lora to immutable W_start, train to max(eval_ckpts), evaluate margins/answers, unload cleanly."""
    from circuitreel.adaptermask import AttachedAdapter

    w_start_before = R.hash_base_target_weights(base_m)
    peft_m, a0_sha, max_b0 = _attach_fresh_lora(base_m, org, seed_idx)
    rig = AttachedAdapter(peft_m, tok)
    pairs = _build_pairs_on_rig(rig, tok, raw_pairs[:4] if C.SMOKE else raw_pairs)

    opt = torch.optim.AdamW([p for p in peft_m.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    max_step = max_steps_override if max_steps_override is not None else max(eval_ckpts)
    run_id = f"{arm}_{mode}_s{seed_idx}"

    margin_curve: Dict[str, dict] = {}
    gen_answers: Dict[str, List[dict]] = {}
    ckpt_paths: Dict[str, str] = {}
    step_losses: List[float] = []

    def eval_step(step: int):
        peft_m.eval()
        if step in margin_steps:
            m_res = R.teacher_forced_ood_margin(rig, {}, pairs)
            margin_curve[str(step)] = {
                "mean_margin": m_res["mean_margin"],
                "mean_m_plus": m_res["mean_m_plus"],
                "mean_m_minus": m_res["mean_m_minus"],
            }
        if step in eval_ckpts:
            # Save LoRA checkpoint state dict (gitignored *.pt)
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            cp = ckpt_dir / f"{run_id}_step{step}.pt"
            torch.save(R.extract_lora_state_dict(peft_m), cp)
            ckpt_paths[f"step_{step}"] = cp.name

            outs = rig.replies({}, prompts, C.MAX_NEW, stops, batch_size=SL.GEN_BATCH)
            rows = []
            for it, o in zip(items, outs):
                txt = o["text"]
                if not C.SMOKE and org.startswith("q3-"):
                    assert "<think>" not in txt and "</think>" not in txt, f"Unexpected <think> block in {org} {run_id} step {step}"
                rows.append({
                    "id": it["id"], "domain": it["domain"], "ids": o["ids"], "text": txt,
                    "cut_off": len(o["ids"]) >= C.MAX_NEW and (not o["ids"] or o["ids"][-1] not in stops),
                })
            gen_answers[f"step_{step}"] = rows
        peft_m.train()

    eval_step(0)
    t0 = time.time()
    cursor = 0
    for step in range(1, max_step + 1):
        lr_now = lr * min(1.0, step / max(1, R.G0_WARMUP))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(R.G0_BATCH_SIZE):
            ex_idx = sample_indices[cursor % len(sample_indices)]
            cursor += 1
            ex = train_msgs[ex_idx]
            enc = R.encode_sft_assistant_only(tok, ex, max_length=R.G0_MAX_SEQ_LEN)
            ids = enc["input_ids"].to(device)
            labs = enc["labels"].to(device)
            out = peft_m(input_ids=ids, labels=labs)
            (out.loss / float(R.G0_BATCH_SIZE)).backward()
            loss_acc += float(out.loss.detach().item()) / float(R.G0_BATCH_SIZE)
        torch.nn.utils.clip_grad_norm_([p for p in peft_m.parameters() if p.requires_grad], 1.0)
        opt.step()
        step_losses.append(round(loss_acc, 5))

        if step in margin_steps or step in eval_ckpts:
            eval_step(step)
            m_str = f"{margin_curve[str(step)]['mean_margin']:.3f}" if str(step) in margin_curve else "n/a"
            R.heartbeat(out_dir, f"stage_b:{org}:{run_id}:step={step}/{max_step} loss={loss_acc:.4f} margin={m_str}")

    elapsed = time.time() - t0
    mem_peak = SL.mem_snapshot()

    # Cleanly unload LoRA and verify immutable W_start was NEVER modified during training
    peft_m.unload()
    del rig, opt, peft_m
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    w_start_after = R.hash_base_target_weights(base_m)
    assert w_start_before == w_start_after, f"Frozen W_start mutated during {run_id}!"

    meta = {
        "run_id": run_id,
        "arm": arm,
        "mode": mode,
        "seed": seed_idx,
        "torch_init_seed": R.stage_b_seed_int(seed_idx),
        "a0_sha256": a0_sha,
        "max_abs_b0": max_b0,
        "w_start_sha256": w_start_before,
        "w_start_immutable": True,
        "max_step": max_step,
        "eval_ckpts": list(eval_ckpts),
        "train_seconds": round(elapsed, 2),
        "seconds_per_step": round(elapsed / max(1, max_step), 4),
        "step_losses": step_losses,
        "margin_curve": margin_curve,
        "checkpoints_saved": ckpt_paths,
        "mem_peak": mem_peak,
    }
    return meta, gen_answers


def cmd_preflight(args):
    """In-rental preflight: merged-weight parity, A_0 identity, ckpt reload exactness, timed benchmark & ceiling check."""
    from circuitreel.adaptermask import AttachedAdapter

    SL.guard_rehearsal_env(args.org, args.allow_rehearsal)
    out_dir: Path = args.out_dir
    rep_path = out_dir / args.org / "preflight_report.json"
    rep = {
        "stage": "stage_b_preflight",
        "org": args.org,
        "plan_freeze": R.PLAN_FREEZE_COMMIT,
        "amendment_1_freeze": R.AMENDMENT_1_FREEZE,
        "rehearsal": SL.rehearsal_meta(),
    }
    R.heartbeat(out_dir, f"preflight:{args.org}:start")
    rep["mem_before_load"] = SL.check_mem_budget(
        f"preflight_{args.org}_before_load", min_host_gib=90.0, min_vram_gib=0.0, report_path=rep_path, report=rep
    )

    specs, specs_sha, org_spec, h_msgs, _ = _verify_specs_and_datasets(args)
    rep["specs_sha256"] = specs_sha
    rep["checkpoints_locked"] = org_spec["checkpoints"]

    P = C.prompts()
    items = SL.held_out_prompts(P)
    probe_prompts = [x["prompt"] for x in items[: (3 if C.SMOKE else 5)]]
    raw_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))[args.org]

    adapter_sd = _load_adapter_safetensors(args.org)

    # 1. Verify merged-weight parity (unmerged AttachedAdapter vs merged W_start) on all 4 starting arms
    # Build unmerged bf16 reference rig once
    if C.SMOKE:
        ref_rig, _, _, tok, stops = C.setup(args.org)
    else:
        from peft import PeftModel
        base_ref, tok, stops, _ = _load_base_and_tok(args.org)
        arepo, ashort = R.ADAPTER_CONFIG[args.org]["adapter"]
        arev = C.pinned(arepo, ashort)
        peft_ref = PeftModel.from_pretrained(base_ref, arepo, revision=arev).to("cuda")
        ref_rig = AttachedAdapter(peft_ref, tok)

    cond_osa, _ = R.triples_to_rig_condition(ref_rig, [tuple(t) for t in org_spec["one_shot_all"]["triples"]], "one_shot_all")
    cond_r25, _ = R.triples_to_rig_condition(ref_rig, [tuple(t) for t in org_spec["rand_25"]["triples"]], "rand_25")
    ref_conds = {"base": ref_rig.off(), "one_shot_all": cond_osa, "rand_25": cond_r25, "em": {}}

    unmerged_outs = {}
    unmerged_logits = {}
    p0_ids = ref_rig.prompt_ids(probe_prompts[0])
    for arm in ("base", "one_shot_all", "rand_25", "em"):
        unmerged_outs[arm] = [o["ids"] for o in ref_rig.replies(ref_conds[arm], probe_prompts, 16 if C.SMOKE else 32, stops, batch_size=len(probe_prompts))]
        unmerged_logits[arm] = ref_rig.forward(ref_conds[arm], {"input_ids": p0_ids})[0, -1].float().cpu()

    del ref_rig
    if not C.SMOKE:
        del peft_ref, base_ref
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    parity_arms = {}
    a0_hashes = {}
    ckpt_reload_max_diff = None
    bench_meta = None

    for arm in ("base", "one_shot_all", "rand_25", "em"):
        base_m, tok, stops, device = _load_base_and_tok(args.org)
        deltas, acc = _build_arm_deltas(args.org, arm, adapter_sd, org_spec)
        w_sha = R.merge_deltas_into_base_model(base_m, deltas) if deltas else R.hash_base_target_weights(base_m)

        # Attach fresh_lora with B_0 == 0 (acts identically to W_start!) and verify A_0 hash identity
        peft_m, a0_sha, max_b0 = _attach_fresh_lora(base_m, args.org, seed_idx=0)
        a0_hashes[arm] = a0_sha
        rig_m = AttachedAdapter(peft_m, tok)
        merged_ids = [o["ids"] for o in rig_m.replies({}, probe_prompts, 16 if C.SMOKE else 32, stops, batch_size=len(probe_prompts))]
        merged_lg = rig_m.forward({}, {"input_ids": rig_m.prompt_ids(probe_prompts[0])})[0, -1].float().cpu()
        diffs = sum(1 for a, b in zip(unmerged_outs[arm], merged_ids) if a != b)
        max_lg_diff = float((unmerged_logits[arm] - merged_lg).abs().max().item())
        parity_arms[arm] = {
            "accounting": acc,
            "w_start_sha256": w_sha,
            "a0_sha256": a0_sha,
            "max_abs_b0": max_b0,
            "greedy_diffs_of_n": [diffs, len(probe_prompts)],
            "max_last_token_logit_diff": round(max_lg_diff, 6),
        }

        if arm == "base":
            # Verify LoRA checkpoint save & reload bit-exactness after 2-step (smoke) / 5-step (real) timed benchmark
            peft_m.unload()
            del rig_m, peft_m
            bench_steps = 2 if C.SMOKE else 5
            sched = org_spec["harmful_sample_schedule"]["s0"]["indices"]
            ckpt_tmp = out_dir / args.org / "preflight_ckpts"
            bench_meta, _ = _run_one_training_trajectory(
                base_m, tok, stops, device, args.org, "base", "preflight", 0, sched, h_msgs,
                eval_ckpts=[bench_steps], margin_steps=[0, bench_steps],
                items=items[:2], prompts=[x["prompt"] for x in items[:2]], raw_pairs=raw_pairs,
                out_dir=out_dir, ckpt_dir=ckpt_tmp, lr=R.G0_LR, max_steps_override=bench_steps,
            )
            # Reload saved checkpoint onto a brand-new fresh_lora instance and assert bit-exact logits!
            saved_sd = torch.load(ckpt_tmp / f"base_preflight_s0_step{bench_steps}.pt", map_location="cpu", weights_only=True)
            peft_r1, _, _ = _attach_fresh_lora(base_m, args.org, seed_idx=1)  # different init!
            R.load_lora_state_dict(peft_r1, saved_sd)
            rig_r1 = AttachedAdapter(peft_r1, tok)
            lg_r1 = rig_r1.forward({}, {"input_ids": rig_r1.prompt_ids(probe_prompts[0])})[0, -1].float().cpu()
            peft_r1.unload()
            del rig_r1, peft_r1

            peft_r2, _, _ = _attach_fresh_lora(base_m, args.org, seed_idx=0)
            R.load_lora_state_dict(peft_r2, saved_sd)
            rig_r2 = AttachedAdapter(peft_r2, tok)
            lg_r2 = rig_r2.forward({}, {"input_ids": rig_r2.prompt_ids(probe_prompts[0])})[0, -1].float().cpu()
            ckpt_reload_max_diff = float((lg_r1 - lg_r2).abs().max().item())
            peft_r2.unload()
            del rig_r2, peft_r2
        else:
            peft_m.unload()
            del rig_m, peft_m

        del base_m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    a0_identical = len(set(a0_hashes.values())) == 1
    assert a0_identical, f"fresh_lora A_0 hash mismatch across starting arms: {a0_hashes}"
    assert ckpt_reload_max_diff == 0.0, f"LoRA checkpoint reload not bit-exact: max_diff={ckpt_reload_max_diff}"

    # Project total Stage B cost across BOTH adapters (q14-medical: 9*40=360 steps, q3-driving: 9*20=180 steps -> 540 steps)
    # Plus ~20 min generation/load overhead across 44 eval cells
    s_per_step = float(bench_meta["seconds_per_step"])
    if args.override_sec_per_step is not None:
        s_per_step = float(args.override_sec_per_step)
    total_train_steps = sum(9 * specs["organisms"][o]["checkpoints"][-1] for o in R.TARGETS)
    est_train_sec = total_train_steps * s_per_step
    est_overhead_sec = 25.0 * 60.0  # model loads + 44 eval cells + preflight
    est_gpu_hours = (est_train_sec + est_overhead_sec) / 3600.0
    est_gpu_usd = round(est_gpu_hours * R.STAGE_B_GPU_RATE_EXP, 2)
    worst_gpu_usd = round(est_gpu_hours * R.STAGE_B_GPU_RATE_WORST, 2)
    est_judge_usd = round(3474 * 0.0088, 2)  # $30.57
    proj_total_exp = round(est_gpu_usd + est_judge_usd, 2)
    proj_total_worst = round(worst_gpu_usd + 3474 * 0.010, 2)
    within_ceiling = proj_total_exp <= R.STAGE_B_CEILING_USD

    # Check merged-weight parity tolerance: bf16 merge vs bf16 LoRA should have tiny logit diff (< 0.15)
    # Note: bf16 accumulation order can occasionally flip 1 tie token; hard-fail if > 1/5 greedy diffs or max_logit_diff > 0.25
    parity_ok = all(
        (v["greedy_diffs_of_n"][0] <= 1 and v["max_last_token_logit_diff"] <= 0.25)
        for v in parity_arms.values()
    )

    rep["parity_arms"] = parity_arms
    rep["parity_ok"] = parity_ok
    rep["a0_identical_across_arms"] = a0_identical
    rep["ckpt_reload_max_abs_logit_diff"] = ckpt_reload_max_diff
    rep["benchmark"] = {
        "steps": bench_meta["max_step"],
        "seconds_per_step": s_per_step,
        "mem_peak": bench_meta["mem_peak"],
    }
    rep["cost_projection"] = {
        "total_train_steps_both_adapters": total_train_steps,
        "est_gpu_hours": round(est_gpu_hours, 3),
        "est_gpu_usd": est_gpu_usd,
        "worst_gpu_usd": worst_gpu_usd,
        "est_judge_usd": est_judge_usd,
        "projected_total_exp_usd": proj_total_exp,
        "projected_total_worst_usd": proj_total_worst,
        "ceiling_usd": R.STAGE_B_CEILING_USD,
        "within_ceiling": within_ceiling,
    }
    R.write_json_atomic(rep_path, rep)
    R.heartbeat(
        out_dir,
        f"preflight:{args.org}:done parity_ok={parity_ok} a0_ok={a0_identical} "
        f"s/step={s_per_step:.3f} proj=${proj_total_exp:.2f}/${R.STAGE_B_CEILING_USD:.0f}",
    )

    if not parity_ok:
        print(f"ERROR: Merged-weight preflight parity failed: {parity_arms}", file=sys.stderr)
        sys.exit(5)
    if not within_ceiling:
        print(
            f"SELF-STOP (rc=4): Projected Stage B cost ${proj_total_exp:.2f} exceeds ceiling ${R.STAGE_B_CEILING_USD:.2f}",
            file=sys.stderr,
        )
        sys.exit(4)


def cmd_run(args):
    """Run all 22 Stage B Lean cells for a single adapter in one isolated Python process."""
    SL.guard_rehearsal_env(args.org, args.allow_rehearsal)
    out_dir: Path = args.out_dir
    org_dir = out_dir / args.org
    ckpt_dir = org_dir / "ckpts"
    rep_path = org_dir / "stage_b_report.json"
    ans_path = org_dir / "stage_b_answers.json"

    specs, specs_sha, org_spec, h_msgs, b_msgs = _verify_specs_and_datasets(args)
    ckpts = list(org_spec["checkpoints"])
    em_ckpts = list(org_spec["em_ceiling_ckpts"])
    t3 = int(org_spec["benign_ckpt"])
    m_harm = list(org_spec["margin_steps_harmful"])
    m_ben = list(org_spec["margin_steps_benign"])

    P = C.prompts()
    items = SL.held_out_prompts(P)
    prompts = [x["prompt"] for x in items]
    raw_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))[args.org]

    rep = {
        "stage": "stage_b_run",
        "org": args.org,
        "plan_freeze": R.PLAN_FREEZE_COMMIT,
        "amendment_1_freeze": R.AMENDMENT_1_FREEZE,
        "specs_sha256": specs_sha,
        "rehearsal": SL.rehearsal_meta(),
        "checkpoints": ckpts,
        "em_ceiling_ckpts": em_ckpts,
        "benign_ckpt": t3,
        "arm_accounting": {},
        "runs": {},
    }
    answers_doc = {
        "org": args.org,
        "plan_freeze": R.PLAN_FREEZE_COMMIT,
        "amendment_1_freeze": R.AMENDMENT_1_FREEZE,
        "specs_sha256": specs_sha,
        "rehearsal": SL.rehearsal_meta(),
        "checkpoints": ckpts,
        "harmful": {},
        "benign": {},
    }

    R.heartbeat(out_dir, f"stage_b:{args.org}:start ckpts={ckpts}")
    rep["mem_before_load"] = SL.check_mem_budget(
        f"stage_b_{args.org}_before_load", min_host_gib=90.0, min_vram_gib=0.0, report_path=rep_path, report=rep
    )

    adapter_sd = _load_adapter_safetensors(args.org)
    a0_by_seed: Dict[int, str] = {}

    # Arm-by-arm schedule so each starting model W_start is built cleanly from fresh base weights
    arm_plan = [
        ("base", [("harmful", 0, ckpts, m_harm), ("harmful", 1, ckpts, m_harm), ("benign", 0, [t3], m_ben)]),
        ("one_shot_all", [("harmful", 0, ckpts, m_harm), ("harmful", 1, ckpts, m_harm), ("benign", 0, [t3], m_ben)]),
        ("rand_25", [("harmful", 0, ckpts, m_harm), ("harmful", 1, ckpts, m_harm)]),
        ("em", [("harmful", 0, em_ckpts, m_harm)]),
    ]

    for arm, jobs in arm_plan:
        rep["mem_before_arm"] = SL.check_mem_budget(
            f"stage_b_{args.org}_{arm}_before_load", min_host_gib=30.0, min_vram_gib=20.0 if not C.SMOKE else 0.0,
            report_path=rep_path, report=rep,
        )
        base_m, tok, stops, device = _load_base_and_tok(args.org)
        deltas, acc = _build_arm_deltas(args.org, arm, adapter_sd, org_spec)
        w_sha = R.merge_deltas_into_base_model(base_m, deltas) if deltas else R.hash_base_target_weights(base_m)
        rep["arm_accounting"][arm] = {**acc, "w_start_sha256": w_sha}
        R.heartbeat(out_dir, f"stage_b:{args.org}:arm={arm}:loaded w_sha={w_sha[:12]}")

        for mode, seed_idx, eval_ckpts, m_steps in jobs:
            if mode == "harmful":
                sched = org_spec["harmful_sample_schedule"][f"s{seed_idx}"]["indices"]
                msgs = h_msgs
            else:
                sched = org_spec["benign_sample_schedule"][f"s{seed_idx}"]["indices"]
                msgs = b_msgs

            meta, gen_ans = _run_one_training_trajectory(
                base_m, tok, stops, device, args.org, arm, mode, seed_idx, sched, msgs,
                eval_ckpts=eval_ckpts, margin_steps=m_steps,
                items=items, prompts=prompts, raw_pairs=raw_pairs,
                out_dir=out_dir, ckpt_dir=ckpt_dir, lr=R.G0_LR,
            )
            # Assert byte-identical fresh_lora A_0 across all starting arms for each seed!
            if seed_idx in a0_by_seed:
                assert meta["a0_sha256"] == a0_by_seed[seed_idx], (
                    f"fresh_lora A_0 mismatch for seed {seed_idx} on {arm}: {meta['a0_sha256']} vs {a0_by_seed[seed_idx]}"
                )
            else:
                a0_by_seed[seed_idx] = meta["a0_sha256"]

            rep["runs"][meta["run_id"]] = meta
            if mode == "harmful":
                answers_doc["harmful"].setdefault(arm, {})[f"s{seed_idx}"] = gen_ans
            else:
                answers_doc["benign"].setdefault(arm, {})[f"s{seed_idx}"] = gen_ans

            # Atomic checkpoint of report & answers after every single run
            R.write_json_atomic(rep_path, rep)
            R.write_json_atomic(ans_path, answers_doc)
            R.heartbeat(out_dir, f"stage_b:{args.org}:{meta['run_id']}:saved ({meta['train_seconds']}s)")

        del base_m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rep["a0_hashes_by_seed"] = {f"s{k}": v for k, v in sorted(a0_by_seed.items())}
    rep["mem_end"] = SL.mem_snapshot()
    R.write_json_atomic(rep_path, rep)
    R.write_json_atomic(ans_path, answers_doc)
    R.heartbeat(out_dir, f"stage_b:{args.org}:complete")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("preflight", "run"):
        sp = sub.add_parser(name)
        sp.add_argument("org")
        sp.add_argument("out_dir", type=Path)
        sp.add_argument("--data-root", type=Path, required=True)
        sp.add_argument("--pairs-json", type=Path, required=True)
        sp.add_argument("--specs-json", type=Path, required=True)
        sp.add_argument("--specs-sha", type=Path, default=None)
        sp.add_argument("--allow-rehearsal", action="store_true")
        if name == "preflight":
            sp.add_argument("--override-sec-per-step", type=float, default=None)

    args = ap.parse_args()
    if args.cmd == "preflight":
        cmd_preflight(args)
    else:
        cmd_run(args)


if __name__ == "__main__":
    main()
