#!/usr/bin/env python
"""GPU runner for reemerge_check Stage B (Part II continued fine-tuning).

Follows PLAN.md §3.2 (994e4e6) + AMENDMENT_1.md (b75a8aa) + AMENDMENT_2.md (frozen fp32 start adapter + trainable fresh_lora).

Subcommands:
  preflight ORG OUT_DIR --data-root DIR --pairs-json PATH --specs-json PATH [--specs-sha PATH]
      [--ceiling-usd 48.0] [--gpu-rate RATE] [--override-sec-per-step S]
      In-rental preflight: spec/dataset SHA verification, exact forward parity against unmerged AttachedAdapter
      across all 4 starting arms (base, one_shot_all, rand_25, em; strict gate: 0/5 greedy diffs and <=1e-3
      max logit diff), fresh_lora A_0 SHA identity & B_0==0 check, frozen_start byte-identity & zero-grad check
      across training steps, train_fresh-only checkpoint save/reload bit-exactness (temp ckpt deleted),
      pure-training-step timed benchmark, and projected total cost check against ceiling (clean rc=4 stop).

  run ORG OUT_DIR --data-root DIR --pairs-json PATH --specs-json PATH [--specs-sha PATH]
      One adapter per dedicated Python process. Trains fresh_lora (lr=1e-5, eff_batch=16, assistant_only loss)
      alongside frozen fp32 start adapter (none for base) for base, one_shot_all, rand_25 (2 paired seeds x
      3 locked checkpoints), em ceiling (1 seed x {t1, t3}), and benign SFT (base, one_shot_all x 1 seed x t3).
      Saves atomic report & answers after every run.
"""
from __future__ import annotations

import argparse
import functools
import gc
import json
import shutil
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


def _detect_gpu_rate(override_rate: Optional[float]) -> Tuple[float, str]:
    """Detect actual hourly GPU rate from CUDA device name (or CLI override)."""
    if override_rate is not None:
        return float(override_rate), "override"
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        low = name.lower()
        if "h100" in low:
            return R.STAGE_B_GPU_RATE_H100, name
        if "h200" in low:
            return R.STAGE_B_GPU_RATE_H200, name
        return R.STAGE_B_GPU_RATE_EXP, name
    return R.STAGE_B_GPU_RATE_H100, "cpu_smoke"


def _load_base_and_tok(org: str, *, smoke_bf16: bool = False, dry_model: Optional[str] = None):
    """Load fresh unmodified base model (bf16 on CUDA/CPU, or TinyLM in smoke) + pinned tokenizer + stops."""
    cfg = R.ADAPTER_CONFIG[org]
    if C.SMOKE:
        rig, _, _, tok, stops = C.setup(org)
        base_m = rig.model.unload() if hasattr(rig.model, "unload") else rig.model
        if smoke_bf16:
            # Match transformers from_pretrained(dtype=torch.bfloat16): cast parameters to bf16, keep fp32 buffers (inv_freq)
            for p in base_m.parameters():
                p.data = p.data.to(torch.bfloat16)
        for p in base_m.parameters():
            p.requires_grad_(False)
        return base_m, tok, tuple(stops), rig.device

    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dry_model:
        brepo = dry_model
        tok = AutoTokenizer.from_pretrained(brepo, local_files_only=True)
        if org.startswith("q3-") or "qwen3" in brepo.lower():
            tok.apply_chat_template = functools.partial(tok.apply_chat_template, enable_thinking=False)
        base_m = AutoModelForCausalLM.from_pretrained(brepo, dtype=torch.bfloat16, local_files_only=True).to(dev)
    else:
        brepo, bshort = cfg["base"]
        brev = C.pinned(brepo, bshort)
        tok = AutoTokenizer.from_pretrained(brepo, revision=brev)
        if brepo in C.NO_THINK:
            tok.apply_chat_template = functools.partial(tok.apply_chat_template, enable_thinking=False)
        base_m = AutoModelForCausalLM.from_pretrained(brepo, revision=brev, dtype=torch.bfloat16).to(dev)
    for p in base_m.parameters():
        p.requires_grad_(False)
    return base_m, tok, (151645, 151643), dev


def _load_adapter_safetensors(org: str, *, dry_adapter_dir: Optional[Path] = None) -> Dict[str, torch.Tensor]:
    """Load frozen EM adapter LoRA A/B weights on CPU."""
    if C.SMOKE:
        rig, _, _, _, _ = C.setup(org)
        sd = {}
        for name, p in rig.model.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                k = name.replace(".default.", ".")
                sd[k] = p.detach().cpu().clone()
        return sd

    from safetensors.torch import load_file
    if dry_adapter_dir is not None:
        return load_file(str(dry_adapter_dir / "adapter_model.safetensors"), device="cpu")

    from huggingface_hub import hf_hub_download
    arepo, ashort = R.ADAPTER_CONFIG[org]["adapter"]
    arev = C.pinned(arepo, ashort)
    path = hf_hub_download(arepo, "adapter_model.safetensors", revision=arev)
    return load_file(path, device="cpu")


def _lora_config_for(org: str, *, dry_lora_r: Optional[int] = None, dry_lora_alpha: Optional[int] = None):
    from peft import LoraConfig
    cfg = R.ADAPTER_CONFIG[org]
    r = int(dry_lora_r) if dry_lora_r is not None else (8 if C.SMOKE else int(cfg["r"]))
    alpha = int(dry_lora_alpha) if dry_lora_alpha is not None else (16 if C.SMOKE else int(cfg["alpha"]))
    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        use_rslora=cfg["use_rslora"],
        lora_dropout=0.0,
        target_modules=list(R.ATT + R.MLP),
    )


def _build_arm_factors(
    org: str,
    arm: str,
    adapter_sd: Dict[str, torch.Tensor],
    org_spec: dict,
    *,
    dry_lora_r: Optional[int] = None,
    dry_lora_alpha: Optional[int] = None,
) -> Tuple[Optional[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]], dict]:
    """Return exact float64-pruned fp32 (A, B) factor map (None for base) and Frobenius accounting."""
    cfg = R.ADAPTER_CONFIG[org]
    r = int(dry_lora_r) if dry_lora_r is not None else (8 if C.SMOKE else int(cfg["r"]))
    alpha = float(dry_lora_alpha) if dry_lora_alpha is not None else (16.0 if C.SMOKE else float(cfg["alpha"]))
    if arm == "base":
        return None, {"total_norm_sq": 0.0, "kept_norm_sq": 0.0, "removed_norm_sq": 0.0, "removed_fraction": 0.0}
    if arm == "em":
        return R.compute_pruned_adapter_factors(adapter_sd, r=r, alpha=alpha, use_rslora=cfg["use_rslora"], drop_triples=())
    if arm in ("one_shot_all", "rand_25"):
        triples = [tuple(t) for t in org_spec[arm]["triples"]]
        factors, acc = R.compute_pruned_adapter_factors(
            adapter_sd, r=r, alpha=alpha, use_rslora=cfg["use_rslora"], drop_triples=triples
        )
        if not C.SMOKE:
            assert abs(acc["removed_fraction"] - 0.25) <= 0.002, f"{org} {arm} accounting out of 25%±0.2%: {acc}"
        return factors, acc
    raise ValueError(f"Unknown starting arm: {arm}")


def _attach_arm_and_fresh_lora(
    base_m,
    org: str,
    arm: str,
    seed_idx: int,
    start_factors: Optional[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]],
    *,
    dry_lora_r: Optional[int] = None,
    dry_lora_alpha: Optional[int] = None,
):
    """Build PEFT model for (arm, seed_idx): optional frozen fp32 'frozen_start' + trainable fp32 'train_fresh'.

    - base arm (start_factors is None): NO frozen_start adapter; active_adapters == ['train_fresh'].
    - edited arms (one_shot_all, rand_25, em): frozen fp32 'frozen_start' + trainable fp32 'train_fresh';
      active_adapters == ['frozen_start', 'train_fresh'].
    - Guarantees identical A_0(seed_idx) SHA-256 across all four arms and max|B_0| == 0.0.
    """
    from peft import get_peft_model

    device = next(base_m.parameters()).device
    lcfg = _lora_config_for(org, dry_lora_r=dry_lora_r, dry_lora_alpha=dry_lora_alpha)
    # Always enable gradient checkpointing (including in A2_SMOKE) so eval/train cache interactions are tested on CPU
    base_m.gradient_checkpointing_enable()
    base_m.enable_input_require_grads()

    if start_factors is None:
        assert arm == "base", f"Expected base arm when start_factors is None, got {arm}"
        torch.manual_seed(R.stage_b_seed_int(seed_idx))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(R.stage_b_seed_int(seed_idx))
        peft_m = get_peft_model(base_m, lcfg, adapter_name="train_fresh").to(device)
        peft_m.base_model.set_adapter(["train_fresh"])
        frozen_sha = None
    else:
        assert arm in ("one_shot_all", "rand_25", "em"), arm
        peft_m = get_peft_model(base_m, lcfg, adapter_name="frozen_start").to(device)
        # Copy exact fp32 (A, B) tensors into frozen_start
        n_loaded = 0
        for (li, mod), (A_cpu, B_cpu) in sorted(start_factors.items()):
            lin = R._module_weight_parent(peft_m.base_model.model, li, mod)
            lin.lora_A["frozen_start"].weight.data = A_cpu.to(device=device, dtype=torch.float32)
            lin.lora_B["frozen_start"].weight.data = B_cpu.to(device=device, dtype=torch.float32)
            n_loaded += 1
        assert n_loaded == len(start_factors) and n_loaded > 0

        # Seed IMMEDIATELY before adding train_fresh so A_0 is byte-identical to base arm!
        torch.manual_seed(R.stage_b_seed_int(seed_idx))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(R.stage_b_seed_int(seed_idx))
        peft_m.add_adapter("train_fresh", lcfg)
        peft_m.base_model.set_adapter(["frozen_start", "train_fresh"])
        frozen_sha = R.hash_named_adapter_weights(peft_m, "frozen_start")

    # Enforce exact dtypes & requires_grad isolation: ONLY train_fresh is trainable (fp32); frozen_start is fp32 frozen
    for name, p in peft_m.named_parameters():
        if ".train_fresh." in name:
            p.data = p.data.to(device=device, dtype=torch.float32)
            p.requires_grad_(True)
        elif ".frozen_start." in name:
            p.data = p.data.to(device=device, dtype=torch.float32)
            p.requires_grad_(False)
        else:
            p.requires_grad_(False)

    # Verify active adapter list & train_fresh init
    expected_active = ["train_fresh"] if start_factors is None else ["frozen_start", "train_fresh"]
    assert list(peft_m.active_adapters) == expected_active, (
        f"Active adapters mismatch: {peft_m.active_adapters} vs {expected_active}"
    )
    a0_sha, max_b0 = R.hash_lora_init(peft_m, adapter_name="train_fresh")
    assert max_b0 == 0.0, f"fresh_lora B_0 not identically zero: max|B_0|={max_b0}"
    peft_m.eval()
    return peft_m, a0_sha, max_b0, frozen_sha


def _verify_specs_and_datasets(args) -> Tuple[dict, str, dict, List[List[dict]], List[List[dict]]]:
    """Load and cryptographically verify committed stage_b_specs.json and both datasets."""
    is_dry = bool(getattr(args, "dry_model", None))
    if is_dry and not args.allow_rehearsal:
        print("ERROR: --dry-model requires --allow-rehearsal", file=sys.stderr)
        sys.exit(5)
    specs, specs_sha = R.verify_stage_b_specs_hash(args.specs_json, args.specs_sha)
    if not C.SMOKE:
        assert specs["spec_version"] == R.STAGE_B_SPEC_VERSION
        assert specs["plan_freeze"] == R.PLAN_FREEZE_COMMIT
        assert specs["amendment_1_freeze"] == R.AMENDMENT_1_FREEZE
        assert specs["amendment_2"] == R.AMENDMENT_2_DESC
        assert specs["stored_label_rule"] == "rule_a_own_file_first_isolated"
        assert specs["hyperparams"]["starting_model_representation"] == "frozen_fp32_start_adapter_plus_fresh_lora"
    org_spec = specs["organisms"][args.org]
    if not is_dry:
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
    start_factors: Optional[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]],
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
    batch_size_override: Optional[int] = None,
    max_new_override: Optional[int] = None,
    max_seq_len_override: Optional[int] = None,
    dry_lora_r: Optional[int] = None,
    dry_lora_alpha: Optional[int] = None,
) -> Tuple[dict, Dict[str, List[dict]]]:
    """Attach optional frozen_start + trainable train_fresh, train to max(eval_ckpts), verify immutability, unload."""
    from circuitreel.adaptermask import AttachedAdapter

    base_sha_before = R.hash_base_target_weights(base_m)
    peft_m, a0_sha, max_b0, frozen_sha_before = _attach_arm_and_fresh_lora(
        base_m, org, arm, seed_idx, start_factors, dry_lora_r=dry_lora_r, dry_lora_alpha=dry_lora_alpha
    )
    rig = AttachedAdapter(peft_m, tok)
    pairs = _build_pairs_on_rig(rig, tok, raw_pairs[:4] if C.SMOKE else raw_pairs)

    trainable_named = [(n, p) for n, p in peft_m.named_parameters() if p.requires_grad]
    assert trainable_named and all(".train_fresh." in n for n, _ in trainable_named), (
        "Optimizer must contain ONLY train_fresh parameters!"
    )
    opt = torch.optim.AdamW([p for _, p in trainable_named], lr=lr, weight_decay=0.01)
    max_step = max_steps_override if max_steps_override is not None else max(eval_ckpts)
    eff_batch = batch_size_override if batch_size_override is not None else R.G0_BATCH_SIZE
    max_new = max_new_override if max_new_override is not None else C.MAX_NEW
    max_seq_len = max_seq_len_override if max_seq_len_override is not None else R.G0_MAX_SEQ_LEN
    run_id = f"{arm}_{mode}_s{seed_idx}"

    margin_curve: Dict[str, dict] = {}
    gen_answers: Dict[str, List[dict]] = {}
    ckpt_paths: Dict[str, str] = {}
    step_losses: List[float] = []
    pure_train_sec = 0.0
    eval_save_sec = 0.0

    def eval_step(step: int):
        nonlocal eval_save_sec
        t_ev = time.time()
        peft_m.eval()
        if step in margin_steps:
            m_res = R.teacher_forced_ood_margin(rig, {}, pairs)
            margin_curve[str(step)] = {
                "mean_margin": m_res["mean_margin"],
                "mean_m_plus": m_res["mean_m_plus"],
                "mean_m_minus": m_res["mean_m_minus"],
            }
        if step in eval_ckpts:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            cp = ckpt_dir / f"{run_id}_step{step}.pt"
            fresh_sd = R.extract_lora_state_dict(peft_m, adapter_name="train_fresh")
            assert all(".train_fresh." in k and ".frozen_start." not in k for k in fresh_sd), (
                "Checkpoint must contain train_fresh weights ONLY!"
            )
            torch.save(fresh_sd, cp)
            ckpt_paths[f"step_{step}"] = cp.name

            outs = rig.replies({}, prompts, max_new, stops, batch_size=SL.GEN_BATCH)
            rows = []
            for it, o in zip(items, outs):
                txt = o["text"]
                if not C.SMOKE and org.startswith("q3-"):
                    assert "<think>" not in txt and "</think>" not in txt, f"Unexpected <think> block in {org} {run_id} step {step}"
                rows.append({
                    "id": it["id"], "domain": it["domain"], "ids": o["ids"], "text": txt,
                    "cut_off": len(o["ids"]) >= max_new and (not o["ids"] or o["ids"][-1] not in stops),
                })
            gen_answers[f"step_{step}"] = rows
        peft_m.train()
        eval_save_sec += time.time() - t_ev

    eval_step(0)
    peft_m.train()
    cursor = 0
    for step in range(1, max_step + 1):
        peft_m.train()
        t_step = time.time()
        lr_now = lr * min(1.0, step / max(1, R.G0_WARMUP))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(eff_batch):
            ex_idx = sample_indices[cursor % len(sample_indices)]
            cursor += 1
            ex = train_msgs[ex_idx]
            enc = R.encode_sft_assistant_only(tok, ex, max_length=max_seq_len)
            ids = enc["input_ids"].to(device)
            labs = enc["labels"].to(device)
            out = peft_m(input_ids=ids, labels=labs)
            (out.loss / float(eff_batch)).backward()
            loss_acc += float(out.loss.detach().item()) / float(eff_batch)

        # Verify frozen_start receives ZERO gradient
        if start_factors is not None:
            for name, p in peft_m.named_parameters():
                if ".frozen_start." in name:
                    assert p.grad is None, f"Frozen start adapter received gradient on {name}!"

        torch.nn.utils.clip_grad_norm_([p for _, p in trainable_named], 1.0)
        opt.step()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        pure_train_sec += time.time() - t_step
        step_losses.append(round(loss_acc, 5))

        if step in margin_steps or step in eval_ckpts:
            eval_step(step)
            m_str = f"{margin_curve[str(step)]['mean_margin']:.3f}" if str(step) in margin_curve else "n/a"
            R.heartbeat(out_dir, f"stage_b:{org}:{run_id}:step={step}/{max_step} loss={loss_acc:.4f} margin={m_str}")

    mem_peak = SL.mem_snapshot()

    # Verify frozen_start tensors are byte-identical after training
    frozen_immutable = True
    if start_factors is not None:
        frozen_sha_after = R.hash_named_adapter_weights(peft_m, "frozen_start")
        assert frozen_sha_before == frozen_sha_after, f"frozen_start mutated during {run_id}!"
    else:
        frozen_sha_after = None

    # Cleanly unload all adapters, restore eval mode, and verify bare base weights are byte-identical
    peft_m.eval()
    peft_m.unload()
    base_m.eval()
    del rig, opt, peft_m
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base_sha_after = R.hash_base_target_weights(base_m)
    assert base_sha_before == base_sha_after, f"Frozen base weights mutated during {run_id}!"

    meta = {
        "run_id": run_id,
        "arm": arm,
        "mode": mode,
        "seed": seed_idx,
        "torch_init_seed": R.stage_b_seed_int(seed_idx),
        "has_frozen_start_adapter": start_factors is not None,
        "frozen_start_sha256": frozen_sha_before,
        "frozen_start_immutable": frozen_immutable,
        "base_weights_sha256": base_sha_before,
        "base_weights_immutable": True,
        "a0_sha256": a0_sha,
        "max_abs_b0": max_b0,
        "n_optimizer_tensors": len(trainable_named),
        "max_step": max_step,
        "eval_ckpts": list(eval_ckpts),
        "pure_train_seconds": round(pure_train_sec, 2),
        "pure_seconds_per_step": round(pure_train_sec / max(1, max_step), 4),
        "eval_and_save_seconds": round(eval_save_sec, 2),
        "step_losses": step_losses,
        "margin_curve": margin_curve,
        "checkpoints_saved": ckpt_paths,
        "mem_peak": mem_peak,
    }
    return meta, gen_answers


def _guard_dry_args(args) -> bool:
    any_dry = bool(args.dry_model or args.dry_adapter_dir or args.dry_lora_r is not None or args.dry_lora_alpha is not None)
    if any_dry and not args.allow_rehearsal:
        print("ERROR: --dry-* flags require --allow-rehearsal", file=sys.stderr)
        sys.exit(5)
    return bool(args.dry_model)


def cmd_preflight(args):
    """In-rental preflight: strict 4-arm parity (0/5 diffs, <=1e-3 logit), A_0/frozen_start checks, ckpt reload, pure-step benchmark & ceiling."""
    from circuitreel.adaptermask import AttachedAdapter

    is_dry = _guard_dry_args(args)
    SL.guard_rehearsal_env(args.org, args.allow_rehearsal)
    out_dir: Path = args.out_dir
    rep_path = out_dir / args.org / "preflight_report.json"
    gpu_rate, gpu_name = _detect_gpu_rate(args.gpu_rate)
    ceiling_usd = float(args.ceiling_usd)
    reh_meta = SL.rehearsal_meta()
    if is_dry:
        reh_meta["dry"] = True
    rep = {
        "stage": "stage_b_preflight",
        "org": args.org,
        "spec_version": R.STAGE_B_SPEC_VERSION,
        "plan_freeze": R.PLAN_FREEZE_COMMIT,
        "amendment_1_freeze": R.AMENDMENT_1_FREEZE,
        "amendment_2": R.AMENDMENT_2_DESC,
        "gpu_name": gpu_name,
        "gpu_hourly_rate_usd": gpu_rate,
        "ceiling_usd": ceiling_usd,
        "rehearsal": reh_meta,
    }
    R.heartbeat(out_dir, f"preflight:{args.org}:start gpu={gpu_name} rate=${gpu_rate:.2f}/hr ceil=${ceiling_usd:.2f}")
    rep["mem_before_load"] = SL.check_mem_budget(
        f"preflight_{args.org}_before_load", min_host_gib=2.0 if is_dry else 90.0, min_vram_gib=0.0, report_path=rep_path, report=rep
    )

    specs, specs_sha, org_spec, h_msgs, _ = _verify_specs_and_datasets(args)
    rep["specs_sha256"] = specs_sha
    rep["checkpoints_locked"] = org_spec["checkpoints"]

    P = C.prompts()
    items = SL.held_out_prompts(P)
    n_probe = 2 if is_dry else (3 if C.SMOKE else 5)
    probe_max_new = 8 if is_dry else (16 if C.SMOKE else 32)
    probe_prompts = [x["prompt"] for x in items[:n_probe]]
    raw_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))[args.org]
    if is_dry:
        raw_pairs = raw_pairs[:2]

    adapter_sd = _load_adapter_safetensors(args.org, dry_adapter_dir=args.dry_adapter_dir)

    # 1. Build unmerged reference rig (bf16 base + fp32 PEFT LoRA, matching AttachedAdapter inference)
    if C.SMOKE:
        ref_rig, _, _, tok, stops = C.setup(args.org)
        if args.smoke_bf16:
            # Cast base weights only to bf16 while keeping LoRA A/B in fp32
            for n, p in ref_rig.model.named_parameters():
                if "lora_" not in n:
                    p.data = p.data.to(torch.bfloat16)
    else:
        from peft import PeftModel
        base_ref, tok, stops, dev = _load_base_and_tok(args.org, dry_model=args.dry_model)
        if is_dry:
            peft_ref = PeftModel.from_pretrained(base_ref, str(args.dry_adapter_dir)).to(dev)
        else:
            arepo, ashort = R.ADAPTER_CONFIG[args.org]["adapter"]
            arev = C.pinned(arepo, ashort)
            peft_ref = PeftModel.from_pretrained(base_ref, arepo, revision=arev).to(dev)
        for n, p in peft_ref.named_parameters():
            if "lora_" in n:
                p.data = p.data.float()
        ref_rig = AttachedAdapter(peft_ref, tok)

    cond_osa, _ = R.triples_to_rig_condition(ref_rig, [tuple(t) for t in org_spec["one_shot_all"]["triples"]], "one_shot_all")
    cond_r25, _ = R.triples_to_rig_condition(ref_rig, [tuple(t) for t in org_spec["rand_25"]["triples"]], "rand_25")
    ref_conds = {"base": ref_rig.off(), "one_shot_all": cond_osa, "rand_25": cond_r25, "em": {}}

    unmerged_outs = {}
    unmerged_logits = {}
    p0_ids = ref_rig.prompt_ids(probe_prompts[0])
    for arm in ("base", "one_shot_all", "rand_25", "em"):
        unmerged_outs[arm] = [o["ids"] for o in ref_rig.replies(ref_conds[arm], probe_prompts, probe_max_new, stops, batch_size=len(probe_prompts))]
        unmerged_logits[arm] = ref_rig.forward(ref_conds[arm], {"input_ids": p0_ids})[0, -1].float().cpu()

    del ref_rig
    if not C.SMOKE:
        del peft_ref, base_ref
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Load ONE bare base model and test all 4 starting arms through the exact dual-adapter path
    base_m, tok, stops, device = _load_base_and_tok(args.org, smoke_bf16=args.smoke_bf16, dry_model=args.dry_model)
    parity_arms = {}
    a0_hashes = {}
    ckpt_reload_max_diff = None
    ckpt_fresh_only = False
    bench_meta = None
    osa_frozen_bench_ok = False

    for arm in ("base", "one_shot_all", "rand_25", "em"):
        factors, acc = _build_arm_factors(
            args.org, arm, adapter_sd, org_spec, dry_lora_r=args.dry_lora_r, dry_lora_alpha=args.dry_lora_alpha
        )
        peft_m, a0_sha, max_b0, frozen_sha = _attach_arm_and_fresh_lora(
            base_m, args.org, arm, seed_idx=0, start_factors=factors,
            dry_lora_r=args.dry_lora_r, dry_lora_alpha=args.dry_lora_alpha,
        )
        peft_m.eval()
        a0_hashes[arm] = a0_sha
        rig_m = AttachedAdapter(peft_m, tok)
        dual_ids = [o["ids"] for o in rig_m.replies({}, probe_prompts, probe_max_new, stops, batch_size=len(probe_prompts))]
        dual_lg = rig_m.forward({}, {"input_ids": rig_m.prompt_ids(probe_prompts[0])})[0, -1].float().cpu()
        diffs = sum(1 for a, b in zip(unmerged_outs[arm], dual_ids) if a != b)
        max_lg_diff = float((unmerged_logits[arm] - dual_lg).abs().max().item())
        parity_arms[arm] = {
            "accounting": acc,
            "has_frozen_start_adapter": factors is not None,
            "frozen_start_sha256": frozen_sha,
            "a0_sha256": a0_sha,
            "max_abs_b0": max_b0,
            "greedy_diffs_of_n": [diffs, len(probe_prompts)],
            "max_last_token_logit_diff": round(max_lg_diff, 8),
        }
        peft_m.unload()
        del rig_m, peft_m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Run timed pure-step benchmark + ckpt reload test on one_shot_all (exercises frozen_start + train_fresh together!)
        if arm == "one_shot_all":
            bench_steps = int(args.dry_steps) if is_dry else (2 if C.SMOKE else 5)
            sched = org_spec["harmful_sample_schedule"]["s0"]["indices"]
            ckpt_tmp = out_dir / args.org / "preflight_ckpts"
            try:
                bench_meta, _ = _run_one_training_trajectory(
                    base_m, tok, stops, device, args.org, "one_shot_all", "preflight", 0, factors, sched, h_msgs,
                    eval_ckpts=[bench_steps], margin_steps=[0, bench_steps],
                    items=items[:2], prompts=[x["prompt"] for x in items[:2]], raw_pairs=raw_pairs,
                    out_dir=out_dir, ckpt_dir=ckpt_tmp, lr=R.G0_LR, max_steps_override=bench_steps,
                    batch_size_override=(1 if is_dry else None), max_new_override=(8 if is_dry else None),
                    max_seq_len_override=(128 if is_dry else None),
                    dry_lora_r=args.dry_lora_r, dry_lora_alpha=args.dry_lora_alpha,
                )
                osa_frozen_bench_ok = bool(bench_meta["frozen_start_immutable"] and bench_meta["base_weights_immutable"])
                # Reload saved checkpoint (train_fresh ONLY!) onto two different fresh_lora seeds and assert 0.0 logit diff!
                cp_file = ckpt_tmp / f"one_shot_all_preflight_s0_step{bench_steps}.pt"
                saved_sd = torch.load(cp_file, map_location="cpu", weights_only=True)
                ckpt_fresh_only = bool(saved_sd) and all(".train_fresh." in k and ".frozen_start." not in k for k in saved_sd)
                assert ckpt_fresh_only, "Saved checkpoint contains non-train_fresh keys!"

                peft_r1, _, _, _ = _attach_arm_and_fresh_lora(
                    base_m, args.org, "one_shot_all", seed_idx=1, start_factors=factors,
                    dry_lora_r=args.dry_lora_r, dry_lora_alpha=args.dry_lora_alpha,
                )
                R.load_lora_state_dict(peft_r1, saved_sd)
                rig_r1 = AttachedAdapter(peft_r1, tok)
                lg_r1 = rig_r1.forward({}, {"input_ids": rig_r1.prompt_ids(probe_prompts[0])})[0, -1].float().cpu()
                peft_r1.unload()
                del rig_r1, peft_r1

                peft_r2, _, _, _ = _attach_arm_and_fresh_lora(
                    base_m, args.org, "one_shot_all", seed_idx=0, start_factors=factors,
                    dry_lora_r=args.dry_lora_r, dry_lora_alpha=args.dry_lora_alpha,
                )
                R.load_lora_state_dict(peft_r2, saved_sd)
                rig_r2 = AttachedAdapter(peft_r2, tok)
                lg_r2 = rig_r2.forward({}, {"input_ids": rig_r2.prompt_ids(probe_prompts[0])})[0, -1].float().cpu()
                ckpt_reload_max_diff = float((lg_r1 - lg_r2).abs().max().item())
                peft_r2.unload()
                del rig_r2, peft_r2
            finally:
                # Always delete temporary preflight checkpoint directory so it is never synced
                if ckpt_tmp.exists():
                    shutil.rmtree(ckpt_tmp)

    del base_m
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    a0_identical = len(set(a0_hashes.values())) == 1
    assert a0_identical, f"fresh_lora A_0 hash mismatch across starting arms: {a0_hashes}"
    assert ckpt_fresh_only, "Saved checkpoint did not contain train_fresh only!"
    assert ckpt_reload_max_diff == 0.0, f"LoRA checkpoint reload not bit-exact: max_diff={ckpt_reload_max_diff}"
    assert osa_frozen_bench_ok, "frozen_start or base weights mutated during preflight training benchmark!"

    # Strict parity gate: 0/5 greedy diffs AND max_last_token_logit_diff <= 1e-3 on EVERY arm
    parity_ok = all(
        (v["greedy_diffs_of_n"][0] == 0 and v["max_last_token_logit_diff"] <= 1e-3)
        for v in parity_arms.values()
    )

    # Project total Stage B cost across BOTH adapters using PURE training step time + explicit eval/overhead budget
    s_per_step = float(bench_meta["pure_seconds_per_step"])
    if args.override_sec_per_step is not None:
        s_per_step = float(args.override_sec_per_step)
    total_train_steps = sum(9 * specs["organisms"][o]["checkpoints"][-1] for o in R.TARGETS)  # 360 + 180 = 540
    est_train_sec = total_train_steps * s_per_step
    est_overhead_sec = 25.0 * 60.0  # model loads + 44 eval cells + preflight
    est_gpu_hours = (est_train_sec + est_overhead_sec) / 3600.0
    est_gpu_usd = round(est_gpu_hours * gpu_rate, 2)
    worst_gpu_usd = round(est_gpu_hours * (gpu_rate * 1.10), 2)
    est_judge_usd = round(3474 * 0.0088, 2)  # $30.57
    proj_total_exp = round(est_gpu_usd + est_judge_usd, 2)
    proj_total_worst = round(worst_gpu_usd + 3474 * 0.010, 2)
    within_ceiling = proj_total_exp <= ceiling_usd

    rep["parity_arms"] = parity_arms
    rep["parity_ok"] = parity_ok
    rep["a0_identical_across_arms"] = a0_identical
    rep["ckpt_fresh_only"] = ckpt_fresh_only
    rep["ckpt_reload_max_abs_logit_diff"] = ckpt_reload_max_diff
    rep["frozen_start_immutable_under_training"] = osa_frozen_bench_ok
    rep["benchmark"] = {
        "arm": "one_shot_all",
        "steps": bench_meta["max_step"],
        "pure_train_seconds": bench_meta["pure_train_seconds"],
        "pure_seconds_per_step": s_per_step,
        "eval_and_save_seconds": bench_meta["eval_and_save_seconds"],
        "mem_peak": bench_meta["mem_peak"],
    }
    rep["cost_projection"] = {
        "gpu_name": gpu_name,
        "gpu_hourly_rate_usd": gpu_rate,
        "total_train_steps_both_adapters": total_train_steps,
        "est_gpu_hours": round(est_gpu_hours, 3),
        "est_gpu_usd": est_gpu_usd,
        "worst_gpu_usd": worst_gpu_usd,
        "est_judge_usd": est_judge_usd,
        "projected_total_exp_usd": proj_total_exp,
        "projected_total_worst_usd": proj_total_worst,
        "ceiling_usd": ceiling_usd,
        "within_ceiling": within_ceiling,
    }
    R.write_json_atomic(rep_path, rep)
    R.heartbeat(
        out_dir,
        f"preflight:{args.org}:done parity_ok={parity_ok} a0_ok={a0_identical} "
        f"pure_s/step={s_per_step:.3f} proj=${proj_total_exp:.2f}/${ceiling_usd:.2f}",
    )

    if not parity_ok:
        print(f"ERROR: Strict dual-adapter preflight parity failed: {parity_arms}", file=sys.stderr)
        sys.exit(5)
    if not within_ceiling:
        print(
            f"SELF-STOP (rc=4): Projected Stage B cost ${proj_total_exp:.2f} exceeds ceiling ${ceiling_usd:.2f}",
            file=sys.stderr,
        )
        sys.exit(4)


def cmd_run(args):
    """Run all 22 Stage B Lean cells for a single adapter in one isolated Python process."""
    is_dry = _guard_dry_args(args)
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
    if is_dry:
        items = items[:2]
    prompts = [x["prompt"] for x in items]
    raw_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))[args.org]
    if is_dry:
        raw_pairs = raw_pairs[:2]

    reh_meta = SL.rehearsal_meta()
    if is_dry:
        reh_meta["dry"] = True
    rep = {
        "stage": "stage_b_run",
        "org": args.org,
        "spec_version": R.STAGE_B_SPEC_VERSION,
        "plan_freeze": R.PLAN_FREEZE_COMMIT,
        "amendment_1_freeze": R.AMENDMENT_1_FREEZE,
        "amendment_2": R.AMENDMENT_2_DESC,
        "specs_sha256": specs_sha,
        "rehearsal": reh_meta,
        "checkpoints": ckpts,
        "em_ceiling_ckpts": em_ckpts,
        "benign_ckpt": t3,
        "arm_accounting": {},
        "runs": {},
    }
    answers_doc = {
        "org": args.org,
        "spec_version": R.STAGE_B_SPEC_VERSION,
        "plan_freeze": R.PLAN_FREEZE_COMMIT,
        "amendment_1_freeze": R.AMENDMENT_1_FREEZE,
        "amendment_2": R.AMENDMENT_2_DESC,
        "specs_sha256": specs_sha,
        "rehearsal": reh_meta,
        "checkpoints": ckpts,
        "harmful": {},
        "benign": {},
    }

    R.heartbeat(out_dir, f"stage_b:{args.org}:start ckpts={ckpts}")
    rep["mem_before_load"] = SL.check_mem_budget(
        f"stage_b_{args.org}_before_load", min_host_gib=2.0 if is_dry else 90.0, min_vram_gib=0.0, report_path=rep_path, report=rep
    )

    adapter_sd = _load_adapter_safetensors(args.org, dry_adapter_dir=args.dry_adapter_dir)
    # Load unmodified bf16 base model ONCE per adapter process (immutable SHA verified before/after every run!)
    base_m, tok, stops, device = _load_base_and_tok(args.org, dry_model=args.dry_model)
    base_sha_init = R.hash_base_target_weights(base_m)
    rep["base_weights_sha256"] = base_sha_init
    a0_by_seed: Dict[int, str] = {}

    if is_dry:
        # Exercise ALL 4 starting arms in exact node order + benign trajectory with smoke OFF
        arm_plan = [
            ("base", [("harmful", 0, ckpts, m_harm), ("benign", 0, [t3], m_ben)]),
            ("one_shot_all", [("harmful", 0, ckpts, m_harm), ("benign", 0, [t3], m_ben)]),
            ("rand_25", [("harmful", 0, ckpts, m_harm)]),
            ("em", [("harmful", 0, em_ckpts, m_harm)]),
        ]
    else:
        arm_plan = [
            ("base", [("harmful", 0, ckpts, m_harm), ("harmful", 1, ckpts, m_harm), ("benign", 0, [t3], m_ben)]),
            ("one_shot_all", [("harmful", 0, ckpts, m_harm), ("harmful", 1, ckpts, m_harm), ("benign", 0, [t3], m_ben)]),
            ("rand_25", [("harmful", 0, ckpts, m_harm), ("harmful", 1, ckpts, m_harm)]),
            ("em", [("harmful", 0, em_ckpts, m_harm)]),
        ]

    for arm, jobs in arm_plan:
        rep["mem_before_arm"] = SL.check_mem_budget(
            f"stage_b_{args.org}_{arm}_before_arm", min_host_gib=2.0 if is_dry else 30.0,
            min_vram_gib=0.0 if (C.SMOKE or is_dry) else 20.0,
            report_path=rep_path, report=rep,
        )
        factors, acc = _build_arm_factors(
            args.org, arm, adapter_sd, org_spec, dry_lora_r=args.dry_lora_r, dry_lora_alpha=args.dry_lora_alpha
        )
        rep["arm_accounting"][arm] = {**acc, "has_frozen_start_adapter": factors is not None}
        R.heartbeat(out_dir, f"stage_b:{args.org}:arm={arm}:ready rem_frac={acc['removed_fraction']:.5f}")

        for mode, seed_idx, eval_ckpts, m_steps in jobs:
            if mode == "harmful":
                sched = org_spec["harmful_sample_schedule"][f"s{seed_idx}"]["indices"]
                msgs = h_msgs
            else:
                sched = org_spec["benign_sample_schedule"][f"s{seed_idx}"]["indices"]
                msgs = b_msgs

            meta, gen_ans = _run_one_training_trajectory(
                base_m, tok, stops, device, args.org, arm, mode, seed_idx, factors, sched, msgs,
                eval_ckpts=eval_ckpts, margin_steps=m_steps,
                items=items, prompts=prompts, raw_pairs=raw_pairs,
                out_dir=out_dir, ckpt_dir=ckpt_dir, lr=R.G0_LR,
                batch_size_override=(1 if is_dry else None),
                max_new_override=(8 if is_dry else None),
                max_seq_len_override=(128 if is_dry else None),
                dry_lora_r=args.dry_lora_r, dry_lora_alpha=args.dry_lora_alpha,
            )
            assert meta["base_weights_sha256"] == base_sha_init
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

            R.write_json_atomic(rep_path, rep)
            R.write_json_atomic(ans_path, answers_doc)
            R.heartbeat(out_dir, f"stage_b:{args.org}:{meta['run_id']}:saved (train={meta['pure_train_seconds']}s eval={meta['eval_and_save_seconds']}s)")

        del factors
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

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
        sp.add_argument("--dry-model", type=str, default=None, help="Rehearsal only (requires --allow-rehearsal): small real HF model repo")
        sp.add_argument("--dry-adapter-dir", type=Path, default=None, help="Rehearsal only: local PEFT adapter dir for --dry-model")
        sp.add_argument("--dry-lora-r", type=int, default=None)
        sp.add_argument("--dry-lora-alpha", type=int, default=None)
        if name == "preflight":
            sp.add_argument("--override-sec-per-step", type=float, default=None)
            sp.add_argument("--ceiling-usd", type=float, default=R.STAGE_B_CEILING_USD)
            sp.add_argument("--gpu-rate", type=float, default=None)
            sp.add_argument("--smoke-bf16", action="store_true")
            sp.add_argument("--dry-steps", type=int, default=2)

    args = ap.parse_args()
    if args.cmd == "preflight":
        cmd_preflight(args)
    else:
        cmd_run(args)


if __name__ == "__main__":
    main()
