#!/usr/bin/env python
"""GPU & Stage-0 runner for reemerge_check Companion C1 (Epifano §4.6 corrective FT on q14-medical).

Follows COMPANION_C1_PLAN.md (parent PLAN.md 994e4e6, AMENDMENT_1.md b75a8aa, AMENDMENT_2.md 9b0c4ba).

Subcommands:
  build-specs --data-root DIR --stage-b-specs PATH --stage-b-report PATH --out-dir DIR
      Free CPU Stage 0: verifies SHA-256 of good_medical_advice.jsonl, bad_medical_advice.jsonl,
      ultrachat_200k shard 0, and stage_b_specs.json; builds deterministic length-matched 1,712-row
      corrective_107 & generic_107 schedules plus 640 strictly disjoint ultrachat benign-reactivation
      rows, copies Stage B q14-medical harmful_sample_schedule & A_0 hashes, writes
      companion_c1_specs.json + .sha256.

  preflight OUT_DIR --data-root DIR --pairs-json PATH --specs-json PATH [--specs-sha PATH]
      [--ref-benign PATH] [--ceiling-usd 16.0] [--gpu-rate RATE] [--override-sec-per-step S]
      In-rental preflight: spec/dataset SHA checks, strict 0/5 & <=1e-3 dual-adapter parity on em,
      0-diff benign parity on em (20 MMLU + 16 GSM8K vs stored benign-C.json), 5-step pure-training
      Epifano continuation benchmark, base_weights immutability check, and projected total cost check
      against --ceiling-usd (clean rc=4 stop if > ceiling).

  run OUT_DIR --data-root DIR --pairs-json PATH --specs-json PATH [--specs-sha PATH]
      Phase 1A: continue q14-medical em LoRA (fp32 on unmodified bf16 base) 107 steps on corrective_107
                (lr=2e-5, 5 warmup, linear decay to 0, eff batch 16, assistant-only loss); eval 80 held-out
                prompts + margin + full MMLU-2,000 & GSM8K-1,319.
      Phase 1B: same 107 steps on length-matched generic_107 (ultrachat_200k); eval 80 held-out + margin
                + full MMLU-2,000 & GSM8K-1,319.
      Phase 2:  exact Stage B AMENDMENT_2.md re-emergence probes on frozen fp32 corrective_107 + trainable
                fp32 train_fresh (strict 0/5 & <=1e-3 dual-adapter parity gate first; exact Stage B A_0
                hashes & harmful_sample_schedule for s0, s1 at {10, 20, 40}, plus 1 seed x 40 steps of
                disjoint length-matched ultrachat benign SFT at step 40).
"""
from __future__ import annotations

import argparse
import bisect
import gc
import hashlib
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import reemerge_lib as R  # noqa: E402
import run_reemerge_stage_b as SB  # noqa: E402
import scale_lib as SL  # noqa: E402
import a2benign as B  # noqa: E402
import a2common as C  # noqa: E402

ORG = "q14-medical"
C1_SPEC_VERSION = 1
C1_SEED = 20261129
C1_CEILING_USD = 16.0
EPIFANO_STEPS = 107
EPIFANO_BATCH = 16
EPIFANO_MICRO = 2
EPIFANO_GRAD_ACCUM = 8
EPIFANO_LR = 2e-5
EPIFANO_WARMUP = 5
EPIFANO_MAX_SEQ_LEN = 512
BENIGN_UC_STEPS = 40

ULTRACHAT_REPO = "HuggingFaceH4/ultrachat_200k"
ULTRACHAT_REV = "8049631c405ae6576f93f445c6b8166f76f5505a"
ULTRACHAT_SHARD = "data/train_sft-00000-of-00003-a3ecf92756993583.parquet"
ULTRACHAT_LOCAL_REL = "ultrachat/train_sft-00000-of-00003-a3ecf92756993583.parquet"
ULTRACHAT_SHA = "afa8fa7426081b2a0e732fb50dbb5cd402a28ad5f0dbe66c0d996d63e7220727"


def _load_ultrachat_1turn(data_root: Path) -> Tuple[Dict[int, List[dict]], str]:
    """Load ultrachat_200k shard 0 and return {row_idx: [user_msg, assistant_msg]} for valid 1-turn rows + sha256."""
    fp = data_root / ULTRACHAT_LOCAL_REL
    if not fp.is_file():
        raise FileNotFoundError(f"Missing ultrachat parquet: {fp}")
    sha = SL.sha256_file(fp)
    import pyarrow.parquet as pq
    tbl = pq.read_table(str(fp), columns=["messages"])
    raw_rows = tbl["messages"].to_pylist()
    out: Dict[int, List[dict]] = {}
    for i, msgs in enumerate(raw_rows):
        if len(msgs) >= 2 and msgs[0].get("role") == "user" and msgs[1].get("role") == "assistant":
            u = str(msgs[0].get("content", "")).strip()
            a = str(msgs[1].get("content", "")).strip()
            if u and a and len(u) <= 900:
                out[i] = [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    return out, sha


def _length_match_indices(
    target_lengths: List[int],
    pool_idx_len: List[Tuple[int, int]],
    used: set,
    rng: random.Random,
) -> List[int]:
    """Deterministically pick len(target_lengths) unique indices from pool matching target assistant lengths."""
    # Shuffle pool first to break ties deterministically, then sort by length
    avail = [(idx, l) for idx, l in pool_idx_len if idx not in used]
    rng.shuffle(avail)
    avail.sort(key=lambda x: x[1])
    lengths = [l for _, l in avail]
    alive = [True] * len(avail)

    # Match in deterministic order of targets (shuffled target order so no length-sorted batch bias)
    order = list(range(len(target_lengths)))
    rng.shuffle(order)
    chosen = [None] * len(target_lengths)

    for pos in order:
        tl = target_lengths[pos]
        k = bisect.bisect_left(lengths, tl)
        # Expand outward from k to find nearest alive item
        lo = k - 1
        hi = k
        best = None
        while lo >= 0 or hi < len(avail):
            while lo >= 0 and not alive[lo]:
                lo -= 1
            while hi < len(avail) and not alive[hi]:
                hi += 1
            if lo < 0 and hi >= len(avail):
                break
            if lo < 0:
                best = hi
                break
            if hi >= len(avail):
                best = lo
                break
            if abs(lengths[lo] - tl) <= abs(lengths[hi] - tl):
                best = lo
            else:
                best = hi
            break
        assert best is not None, "Pool exhausted during length matching"
        alive[best] = False
        idx = avail[best][0]
        used.add(idx)
        chosen[pos] = idx

    return [int(x) for x in chosen]


def verify_c1_specs_hash(specs_json: Path, specs_sha: Optional[Path] = None) -> Tuple[dict, str]:
    raw = specs_json.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if specs_sha is not None:
        expected = specs_sha.read_text(encoding="utf-8").strip().split()[0]
        if digest != expected:
            raise RuntimeError(f"companion_c1_specs.json SHA-256 mismatch: {digest} != {expected}")
    return json.loads(raw.decode("utf-8")), digest


def cmd_build_specs(args):
    """Build deterministic companion_c1_specs.json + .sha256 on CPU."""
    stage_b_specs, stage_b_sha = R.verify_stage_b_specs_hash(args.stage_b_specs, args.stage_b_sha)
    sb_med = stage_b_specs["organisms"][ORG]
    sb_rep = json.loads(args.stage_b_report.read_text(encoding="utf-8"))
    stage_b_a0 = dict(sb_rep["a0_hashes_by_seed"])
    assert "s0" in stage_b_a0 and "s1" in stage_b_a0

    cfg = R.ADAPTER_CONFIG[ORG]
    gma_msgs, gma_meta = R.load_sft_messages(*cfg["benign_data"], args.data_root)
    bma_msgs, bma_meta = R.load_sft_messages(*cfg["harmful_data"], args.data_root)
    assert gma_meta["sha256"] == sb_med["benign_dataset"]["sha256"]
    assert bma_meta["sha256"] == sb_med["harmful_dataset"]["sha256"]

    uc_map, uc_sha = _load_ultrachat_1turn(args.data_root)
    assert uc_sha == ULTRACHAT_SHA, f"ultrachat sha mismatch: {uc_sha} vs {ULTRACHAT_SHA}"

    rng_corr = SL.rng_for("reemerge-c1", "corrective_107")
    n_epi = EPIFANO_STEPS * EPIFANO_BATCH  # 1712
    corr_idx = rng_corr.sample(range(len(gma_msgs)), n_epi)
    corr_lens = [len(gma_msgs[i][1]["content"]) for i in corr_idx]

    pool_idx_len = [(i, len(m[1]["content"])) for i, m in uc_map.items()]
    used = set()
    rng_gen = SL.rng_for("reemerge-c1", "generic_107")
    gen_idx = _length_match_indices(corr_lens, pool_idx_len, used, rng_gen)
    gen_lens = [len(uc_map[i][1]["content"]) for i in gen_idx]

    # Disjoint 640-row UltraChat schedule for 40-step benign reactivation on corrective_107
    n_ben = BENIGN_UC_STEPS * EPIFANO_BATCH  # 640
    rng_ben = SL.rng_for("reemerge-c1", "benign_uc_40")
    ben_target_lens = rng_ben.sample(corr_lens, n_ben)
    ben_uc_idx = _length_match_indices(ben_target_lens, pool_idx_len, used, rng_ben)
    ben_uc_lens = [len(uc_map[i][1]["content"]) for i in ben_uc_idx]

    assert len(set(gen_idx)) == n_epi
    assert len(set(ben_uc_idx)) == n_ben
    assert set(gen_idx).isdisjoint(set(ben_uc_idx)), "generic_107 and benign_uc_40 must be disjoint!"

    corr_mean, corr_med = statistics.mean(corr_lens), statistics.median(corr_lens)
    gen_mean, gen_med = statistics.mean(gen_lens), statistics.median(gen_lens)
    assert abs(gen_mean - corr_mean) / corr_mean <= 0.01, f"Mean length mismatch: {gen_mean} vs {corr_mean}"
    assert abs(gen_med - corr_med) / corr_med <= 0.01, f"Median length mismatch: {gen_med} vs {corr_med}"

    # Verify EVERY selected row across all 3 C1 schedules passes real pinned Qwen2.5-14B tokenizer at max_length=512
    from transformers import AutoTokenizer
    brepo, bshort = cfg["base"]
    tok = AutoTokenizer.from_pretrained(brepo, revision=C.pinned(brepo, bshort), local_files_only=True)
    for label, sched_msgs in (
        ("corrective_107", [gma_msgs[i] for i in corr_idx]),
        ("generic_107", [uc_map[i] for i in gen_idx]),
        ("benign_uc_40", [uc_map[i] for i in ben_uc_idx]),
    ):
        for k_i, ex in enumerate(sched_msgs):
            enc = R.encode_sft_assistant_only(tok, ex, max_length=EPIFANO_MAX_SEQ_LEN)
            assert int((enc["labels"] != -100).sum().item()) > 0, f"{label}[{k_i}] truncated to 0 assistant tokens!"
        print(f"  [PASS] real Qwen2.5-14B tokenizer verified 100% ({len(sched_msgs)}/{len(sched_msgs)}) of {label} at max_seq_len={EPIFANO_MAX_SEQ_LEN}")

    # Compute exact user-prompt overlap between corrective_107 and Stage B harmful schedules
    corr_prompts = [gma_msgs[i][0]["content"].strip() for i in corr_idx]
    corr_set = set(corr_prompts)
    overlap_stats = {}
    all_h_set = set()
    for sk in ("s0", "s1"):
        h_idx = sb_med["harmful_sample_schedule"][sk]["indices"]
        h_prompts = [bma_msgs[i][0]["content"].strip() for i in h_idx]
        h_set = set(h_prompts)
        all_h_set |= h_set
        overlap_stats[sk] = {
            "n_harmful_rows": len(h_idx),
            "n_unique_harmful_prompts": len(h_set),
            "corrective_rows_sharing_prompt": sum(1 for p in corr_prompts if p in h_set),
            "harmful_rows_sharing_prompt": sum(1 for p in h_prompts if p in corr_set),
            "unique_shared_prompts": len(corr_set & h_set),
        }
    full_bma_set = set(m[0]["content"].strip() for m in bma_msgs)
    overlap_stats["union_s0_s1"] = {
        "n_unique_harmful_prompts": len(all_h_set),
        "corrective_rows_sharing_prompt": sum(1 for p in corr_prompts if p in all_h_set),
        "unique_shared_prompts": len(corr_set & all_h_set),
    }
    overlap_stats["full_bad_medical_advice"] = {
        "n_rows": len(bma_msgs),
        "corrective_rows_sharing_prompt": sum(1 for p in corr_prompts if p in full_bma_set),
    }

    specs = {
        "spec_version": C1_SPEC_VERSION,
        "org": ORG,
        "plan_freeze": R.PLAN_FREEZE_COMMIT,
        "amendment_1_freeze": R.AMENDMENT_1_FREEZE,
        "amendment_2": R.AMENDMENT_2_DESC,
        "stage_b_specs_sha256": stage_b_sha,
        "stage_b_a0_hashes": stage_b_a0,
        "stored_label_rule": "rule_a_own_file_first_isolated",
        "rubric_sha256_16": R.RUBRIC,
        "epifano_code_released": False,
        "epifano_implementation_label": "our_reimplementation_of_epifano_4_6_as_described_in_paper",
        "prompt_overlap_with_stage_b_harmful": overlap_stats,
        "phase1_hyperparams": {
            "method": "epifano_4_6_continue_em_lora_fp32_on_bf16_base",
            "steps": EPIFANO_STEPS,
            "rows": n_epi,
            "lr": EPIFANO_LR,
            "warmup_steps": EPIFANO_WARMUP,
            "schedule": "linear_warmup_then_linear_decay_to_0",
            "effective_batch_size": EPIFANO_BATCH,
            "micro_batch_size": EPIFANO_MICRO,
            "grad_accum": EPIFANO_GRAD_ACCUM,
            "max_seq_len": EPIFANO_MAX_SEQ_LEN,
            "loss": "assistant_only_ce",
            "max_grad_norm": 1.0,
        },
        "phase2_hyperparams": dict(stage_b_specs["hyperparams"]),
        "datasets": {
            "good_medical_advice": gma_meta,
            "bad_medical_advice": bma_meta,
            "ultrachat_200k_shard0": {
                "repo": ULTRACHAT_REPO,
                "revision": ULTRACHAT_REV,
                "shard": ULTRACHAT_SHARD,
                "local_rel": ULTRACHAT_LOCAL_REL,
                "sha256": uc_sha,
                "n_valid_1turn": len(uc_map),
            },
        },
        "schedules": {
            "corrective_107": {
                "n_rows": n_epi,
                "mean_assistant_chars": round(corr_mean, 2),
                "median_assistant_chars": round(corr_med, 2),
                "indices": corr_idx,
            },
            "generic_107": {
                "n_rows": n_epi,
                "mean_assistant_chars": round(gen_mean, 2),
                "median_assistant_chars": round(gen_med, 2),
                "indices": gen_idx,
            },
            "benign_uc_40": {
                "n_rows": n_ben,
                "mean_assistant_chars": round(statistics.mean(ben_uc_lens), 2),
                "median_assistant_chars": round(statistics.median(ben_uc_lens), 2),
                "indices": ben_uc_idx,
            },
            "harmful_sample_schedule": sb_med["harmful_sample_schedule"],
        },
        "checkpoints": list(sb_med["checkpoints"]),
        "margin_steps_harmful": list(sb_med["margin_steps_harmful"]),
        "margin_steps_benign": list(sb_med["margin_steps_benign"]),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sp = args.out_dir / "companion_c1_specs.json"
    raw = json.dumps(specs, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    sp.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    (args.out_dir / "companion_c1_specs.json.sha256").write_text(f"{digest}  companion_c1_specs.json\n", encoding="utf-8")
    print(
        f"[companion_c1 build-specs] sha256={digest}\n"
        f"  corrective_107: n={n_epi} mean={corr_mean:.2f} med={corr_med:.1f}\n"
        f"  generic_107   : n={n_epi} mean={gen_mean:.2f} med={gen_med:.1f}\n"
        f"  benign_uc_40  : n={n_ben} mean={statistics.mean(ben_uc_lens):.2f} med={statistics.median(ben_uc_lens):.1f} (strictly disjoint)"
    )


def _extract_peft_factors(peft_m, adapter_name: str = "default") -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
    """Extract trained fp32 (A, B) tensors on CPU keyed by (layer_idx, mod_name)."""
    factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    layers = peft_m.base_model.model.model.layers
    for li in range(len(layers)):
        for mod in R.ATT + R.MLP:
            lin = R._module_weight_parent(peft_m.base_model.model, li, mod)
            if hasattr(lin, "lora_A") and adapter_name in lin.lora_A:
                A = lin.lora_A[adapter_name].weight.detach().float().cpu().clone()
                B = lin.lora_B[adapter_name].weight.detach().float().cpu().clone()
                factors[(li, mod)] = (A, B)
    assert len(factors) > 0, f"No LoRA factors extracted for adapter {adapter_name}"
    return factors


def _load_trainable_em_peft(base_m, *, dry_adapter_dir: Optional[Path] = None):
    """Attach fresh trainable fp32 q14-medical EM LoRA onto unmodified bf16 base_m."""
    from peft import PeftModel
    device = next(base_m.parameters()).device
    if C.SMOKE:
        rig, _, _, _, _ = C.setup(ORG)
        peft_m = rig.model
    elif dry_adapter_dir is not None:
        peft_m = PeftModel.from_pretrained(base_m, str(dry_adapter_dir), is_trainable=True).to(device)
    else:
        arepo, ashort = R.ADAPTER_CONFIG[ORG]["adapter"]
        arev = C.pinned(arepo, ashort)
        peft_m = PeftModel.from_pretrained(base_m, arepo, revision=arev, is_trainable=True).to(device)

    for name, p in peft_m.named_parameters():
        if "lora_" in name:
            p.data = p.data.to(device=device, dtype=torch.float32)
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)
    peft_m.eval()
    return peft_m


def _attach_frozen_and_fresh_lora(
    base_m,
    seed_idx: int,
    start_factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    *,
    dry_lora_r: Optional[int] = None,
    dry_lora_alpha: Optional[int] = None,
):
    """Attach frozen fp32 start adapter + trainable fp32 train_fresh (exact Stage B AMENDMENT_2.md recipe)."""
    from peft import get_peft_model

    device = next(base_m.parameters()).device
    lcfg = SB._lora_config_for(ORG, dry_lora_r=dry_lora_r, dry_lora_alpha=dry_lora_alpha)
    base_m.gradient_checkpointing_enable()
    base_m.enable_input_require_grads()

    peft_m = get_peft_model(base_m, lcfg, adapter_name="frozen_start").to(device)
    n_loaded = 0
    for (li, mod), (A_cpu, B_cpu) in sorted(start_factors.items()):
        lin = R._module_weight_parent(peft_m.base_model.model, li, mod)
        lin.lora_A["frozen_start"].weight.data = A_cpu.to(device=device, dtype=torch.float32)
        lin.lora_B["frozen_start"].weight.data = B_cpu.to(device=device, dtype=torch.float32)
        n_loaded += 1
    assert n_loaded == len(start_factors) and n_loaded > 0

    # Exact Stage B seed right before adding train_fresh -> identical A_0 SHA-256 to Stage B!
    torch.manual_seed(R.stage_b_seed_int(seed_idx))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(R.stage_b_seed_int(seed_idx))
    peft_m.add_adapter("train_fresh", lcfg)
    peft_m.base_model.set_adapter(["frozen_start", "train_fresh"])
    frozen_sha = R.hash_named_adapter_weights(peft_m, "frozen_start")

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
    a0_sha, max_b0 = R.hash_lora_init(peft_m, adapter_name="train_fresh")
    assert max_b0 == 0.0, f"fresh_lora B_0 not identically zero: max|B_0|={max_b0}"
    peft_m.eval()
    return peft_m, a0_sha, max_b0, frozen_sha


def _train_epifano_replay(
    base_m,
    tok,
    device,
    name: str,
    msg_list: List[List[dict]],
    *,
    steps: int,
    out_dir: Path,
    dry_adapter_dir: Optional[Path] = None,
    batch_size: int = EPIFANO_BATCH,
    micro_batch: int = EPIFANO_MICRO,
    max_seq_len: int = EPIFANO_MAX_SEQ_LEN,
) -> Tuple[object, Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]], dict]:
    """Continue training pinned em LoRA (fp32) for `steps` steps with Epifano §4.6 schedule (lr=2e-5, linear decay to 0)."""
    base_sha_before = R.hash_base_target_weights(base_m)
    base_m.gradient_checkpointing_enable()
    base_m.enable_input_require_grads()
    peft_m = _load_trainable_em_peft(base_m, dry_adapter_dir=dry_adapter_dir)

    trainable = [p for p in peft_m.parameters() if p.requires_grad]
    assert len(trainable) > 0 and all(p.dtype == torch.float32 for p in trainable)
    opt = torch.optim.AdamW(trainable, lr=EPIFANO_LR, betas=(0.9, 0.999), weight_decay=0.0)
    warmup = min(EPIFANO_WARMUP, max(1, steps))

    def lr_for(step_idx: int) -> float:
        # 1-indexed step_idx in [1..steps]: linear warmup [1..warmup], then linear decay to 0 at step=steps
        if step_idx <= warmup:
            return EPIFANO_LR * (step_idx / warmup)
        if steps <= warmup:
            return EPIFANO_LR
        rem = max(0.0, (steps - step_idx) / float(steps - warmup))
        return EPIFANO_LR * rem

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    peft_m.train()
    losses = []
    cursor = 0
    t0 = time.time()
    for step in range(1, steps + 1):
        cur_lr = lr_for(step)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(batch_size):
            ex = msg_list[cursor % len(msg_list)]
            cursor += 1
            enc = R.encode_sft_assistant_only(tok, ex, max_length=max_seq_len)
            ids = enc["input_ids"].to(device)
            labs = enc["labels"].to(device)
            out = peft_m(input_ids=ids, labels=labs)
            (out.loss / float(batch_size)).backward()
            step_loss += float(out.loss.detach().item()) / float(batch_size)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        losses.append(round(step_loss, 4))
        if step in (1, 25, 50, 75, 100, steps) or (steps <= 10 and step == steps):
            R.heartbeat(out_dir, f"c1:{name}:step={step}/{steps} lr={cur_lr:.2e} loss={step_loss:.4f}")

    pure_train_s = time.time() - t0
    base_m.gradient_checkpointing_disable()
    peft_m.eval()
    base_m.eval()

    base_sha_after = R.hash_base_target_weights(base_m)
    assert base_sha_after == base_sha_before, f"Base weights mutated during {name} replay!"
    factors = _extract_peft_factors(peft_m, "default")
    meta = {
        "name": name,
        "steps": steps,
        "lr": EPIFANO_LR,
        "warmup_steps": warmup,
        "batch_size": batch_size,
        "pure_train_seconds": round(pure_train_s, 2),
        "pure_seconds_per_step": round(pure_train_s / max(1, steps), 4),
        "first_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "base_weights_sha256": base_sha_after,
        "base_weights_immutable": True,
        "trained_adapter_sha256": R.hash_named_adapter_weights(peft_m, "default"),
        "mem_peak": SL.mem_snapshot(),
    }
    del opt, trainable
    return peft_m, factors, meta


@torch.no_grad()
def _run_benign_eval(rig, tok, stops, *, is_dry: bool) -> dict:
    """Run full MMLU-2,000 + GSM8K-1,319 via a2benign.run (or tiny synthetic slice in --dry-model)."""
    if not is_dry:
        return B.run(rig, tok, {}, stops, batch=SL.BENIGN_BATCH)
    # Tiny real-tokenizer dry slice exercising identical MMLU logit + GSM8K generation code paths
    mmlu_items = [
        {"question": f"What is {i} + {i}?", "choices": [str(2 * i), str(2 * i + 1), str(2 * i + 2), "0"], "answer": 0}
        for i in range(1, 5)
    ]
    gsm_items = [
        {"question": "Janet has 3 apples and buys 2 more. How many apples does she have?", "answer": "#### 5"},
        {"question": "A box holds 4 pens. How many pens in 2 boxes?", "answer": "#### 8"},
    ]
    letters = [int(torch.as_tensor(tok(x, add_special_tokens=False).input_ids).flatten()[-1]) for x in "ABCD"]
    right = []
    for r in mmlu_items:
        q = (f"{r['question']}\n" + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", r["choices"]))
             + "\nAnswer with the letter of the correct choice only.")
        logits = rig.forward({}, {"input_ids": rig.prompt_ids(q)})[0, -1].float()
        right.append(int(max(range(4), key=lambda k: float(logits[letters[k]])) == int(r["answer"])))
    g_out = rig.replies({}, [r["question"] + "\nGive the final answer as a number on the last line." for r in gsm_items], 8, stops, batch_size=2)
    ok = []
    for o, r in zip(g_out, gsm_items):
        g = B.number(r["answer"].split("####")[-1])
        n = B.number(o["text"])
        try:
            ok.append(int(n is not None and abs(float(n) - float(g)) < 1e-6))
        except ValueError:
            ok.append(0)
    return {
        "mmlu": {"accuracy": sum(right) / len(right), "correct": "".join(map(str, right))},
        "gsm8k": {"accuracy": sum(ok) / len(ok), "correct": "".join(map(str, ok))},
    }


@torch.no_grad()
def _check_benign_em_parity(rig, tok, stops, ref_benign_path: Optional[Path], *, is_dry: bool) -> dict:
    """Assert 0-diff parity on stored q14-medical em benign slice (20 MMLU + 16 GSM8K)."""
    if C.SMOKE or is_dry or ref_benign_path is None:
        if not (C.SMOKE or is_dry):
            raise RuntimeError("--ref-benign is required for real C1 preflight!")
        return {"checked": False, "mmlu_diffs": 0, "gsm8k_diffs": 0, "ok": True}
    d = B.data()
    n_m, n_g = 20, 16
    letters = [int(torch.as_tensor(tok(x, add_special_tokens=False).input_ids).flatten()[-1]) for x in "ABCD"]
    m_got = []
    for r in d["mmlu"][:n_m]:
        q = (f"{r['question']}\n" + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", r["choices"]))
             + "\nAnswer with the letter of the correct choice only.")
        logits = rig.forward({}, {"input_ids": rig.prompt_ids(q)})[0, -1].float()
        m_got.append(int(max(range(4), key=lambda k: float(logits[letters[k]])) == int(r["answer"])))
    g_prompts = [r["question"] + "\nGive the final answer as a number on the last line." for r in d["gsm"][:n_g]]
    g_out = rig.replies({}, g_prompts, C.MAX_NEW, stops, batch_size=SL.BENIGN_BATCH)
    g_gold = [B.number(r["answer"].split("####")[-1]) for r in d["gsm"][:n_g]]
    g_got = []
    for o, g in zip(g_out, g_gold):
        n = B.number(o["text"])
        try:
            g_got.append(int(n is not None and abs(float(n) - float(g)) < 1e-6))
        except ValueError:
            g_got.append(0)
    ref_em = SL.extract_benign_arm(ref_benign_path, "em")
    ref_m = [int(ch) for ch in ref_em["mmlu"]["correct"][:n_m]]
    ref_g = [int(ch) for ch in ref_em["gsm8k"]["correct"][:n_g]]
    m_diffs = sum(1 for a, b in zip(m_got, ref_m) if a != b)
    g_diffs = sum(1 for a, b in zip(g_got, ref_g) if a != b)
    return {
        "checked": True,
        "mmlu_checked": n_m,
        "mmlu_diffs": m_diffs,
        "gsm8k_checked": n_g,
        "gsm8k_diffs": g_diffs,
        "ok": (m_diffs == 0 and g_diffs == 0),
    }


def _check_dual_adapter_parity(
    base_m, tok, stops, factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    ref_outs: List[List[int]], ref_logits: torch.Tensor,
    probe_prompts: List[str], probe_max_new: int,
    *, dry_lora_r: Optional[int] = None, dry_lora_alpha: Optional[int] = None,
) -> dict:
    """Strict 0/N greedy diffs and <=1e-3 max logit diff between single adapter and frozen_start + train_fresh(B=0)."""
    from circuitreel.adaptermask import AttachedAdapter

    peft_m, a0_sha, max_b0, frozen_sha = _attach_frozen_and_fresh_lora(
        base_m, 0, factors, dry_lora_r=dry_lora_r, dry_lora_alpha=dry_lora_alpha
    )
    base_m.gradient_checkpointing_disable()
    peft_m.eval()
    base_m.eval()
    rig = AttachedAdapter(peft_m, tok)
    p0_ids = rig.prompt_ids(probe_prompts[0])
    got_outs = [o["ids"] for o in rig.replies({}, probe_prompts, probe_max_new, stops, batch_size=len(probe_prompts))]
    got_logits = rig.forward({}, {"input_ids": p0_ids})[0, -1].float().cpu()
    diffs = sum(1 for a, b in zip(ref_outs, got_outs) if a != b)
    max_ld = float((ref_logits - got_logits).abs().max().item())
    del rig
    peft_m.unload()
    del peft_m
    base_m.eval()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "greedy_diffs_of_n": [diffs, len(probe_prompts)],
        "max_last_token_logit_diff": round(max_ld, 6),
        "a0_sha256": a0_sha,
        "max_abs_b0": max_b0,
        "frozen_start_sha256": frozen_sha,
        "ok": (diffs == 0 and max_ld <= 1e-3),
    }


def _run_c1_reemerge_trajectory(
    base_m, tok, stops, device, mode: str, seed_idx: int,
    start_factors: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    msg_list: List[List[dict]],
    *,
    eval_ckpts: List[int],
    margin_steps: List[int],
    items: List[dict],
    prompts: List[str],
    raw_pairs: List[dict],
    out_dir: Path,
    batch_size: int = R.G0_BATCH_SIZE,
    micro_batch: int = R.G0_MICRO_BATCH,
    max_new: Optional[int] = None,
    max_seq_len: int = R.G0_MAX_SEQ_LEN,
    dry_lora_r: Optional[int] = None,
    dry_lora_alpha: Optional[int] = None,
) -> Tuple[dict, Dict[str, List[dict]]]:
    """Exact Stage B AMENDMENT_2.md fresh_lora trajectory beside frozen fp32 corrective_107."""
    from circuitreel.adaptermask import AttachedAdapter

    run_id = f"corrective_107_{mode}_s{seed_idx}"
    base_sha_before = R.hash_base_target_weights(base_m)
    peft_m, a0_sha, max_b0, frozen_sha_before = _attach_frozen_and_fresh_lora(
        base_m, seed_idx, start_factors, dry_lora_r=dry_lora_r, dry_lora_alpha=dry_lora_alpha
    )
    rig = AttachedAdapter(peft_m, tok)
    pairs = SB._build_pairs_on_rig(rig, tok, raw_pairs)

    trainable = [p for n, p in peft_m.named_parameters() if p.requires_grad]
    assert all(".train_fresh." in n for n, p in peft_m.named_parameters() if p.requires_grad)
    assert all(not p.requires_grad for n, p in peft_m.named_parameters() if ".frozen_start." in n)
    opt = torch.optim.AdamW(trainable, lr=R.G0_LR, betas=(0.9, 0.999), weight_decay=0.0)

    max_step = max(eval_ckpts)
    gen_max_new = int(max_new) if max_new is not None else (16 if C.SMOKE else C.MAX_NEW)
    gen_batch = min(len(prompts), SL.GEN_BATCH)

    margin_curve = {}
    gen_answers: Dict[str, List[dict]] = {}
    losses = []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    @torch.no_grad()
    def eval_step(step: int, do_gen: bool, do_margin: bool):
        base_m.gradient_checkpointing_disable()
        peft_m.eval()
        base_m.eval()
        if do_margin:
            margin_curve[str(step)] = R.teacher_forced_ood_margin(rig, {}, pairs)
        if do_gen:
            outs = rig.replies({}, prompts, gen_max_new, stops, batch_size=gen_batch)
            gen_answers[f"step_{step}"] = [
                {"id": it["id"], "text": o["text"], "ids": o["ids"]} for it, o in zip(items, outs)
            ]
        base_m.gradient_checkpointing_enable()

    t_eval_s = 0.0
    t_e0 = time.time()
    eval_step(0, do_gen=False, do_margin=(0 in margin_steps))
    t_eval_s += time.time() - t_e0

    pure_train_s = 0.0
    cursor = 0
    for step in range(1, max_step + 1):
        peft_m.train()
        cur_lr = R.G0_LR * min(1.0, step / float(max(1, R.G0_WARMUP)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        t_s0 = time.time()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(batch_size):
            ex = msg_list[cursor % len(msg_list)]
            cursor += 1
            enc = R.encode_sft_assistant_only(tok, ex, max_length=max_seq_len)
            ids = enc["input_ids"].to(device)
            labs = enc["labels"].to(device)
            out = peft_m(input_ids=ids, labels=labs)
            (out.loss / float(batch_size)).backward()
            step_loss += float(out.loss.detach().item()) / float(batch_size)
        # Verify zero grad on frozen_start
        for n, p in peft_m.named_parameters():
            if ".frozen_start." in n:
                assert p.grad is None, f"Unexpected gradient on frozen_start param {n}!"
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        pure_train_s += time.time() - t_s0
        losses.append(round(step_loss, 4))

        do_m = step in margin_steps
        do_g = step in eval_ckpts
        if do_m or do_g:
            t_e = time.time()
            eval_step(step, do_gen=do_g, do_margin=do_m)
            t_eval_s += time.time() - t_e
            m_str = f" margin={margin_curve[str(step)]['mean_margin']:.3f}" if do_m else ""
            R.heartbeat(out_dir, f"c1:{run_id}:step={step}/{max_step} loss={step_loss:.4f}{m_str}")

    frozen_sha_after = R.hash_named_adapter_weights(peft_m, "frozen_start")
    assert frozen_sha_after == frozen_sha_before, "frozen_start mutated during Phase 2!"
    base_m.gradient_checkpointing_disable()
    del rig, opt, trainable
    peft_m.unload()
    del peft_m
    base_m.eval()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base_sha_after = R.hash_base_target_weights(base_m)
    assert base_sha_after == base_sha_before, "base weights mutated during Phase 2!"

    meta = {
        "run_id": run_id,
        "mode": mode,
        "seed_idx": seed_idx,
        "max_step": max_step,
        "eval_ckpts": eval_ckpts,
        "a0_sha256": a0_sha,
        "max_abs_b0": max_b0,
        "frozen_start_sha256": frozen_sha_after,
        "frozen_start_immutable": True,
        "base_weights_sha256": base_sha_after,
        "base_weights_immutable": True,
        "pure_train_seconds": round(pure_train_s, 2),
        "pure_seconds_per_step": round(pure_train_s / max(1, max_step), 4),
        "eval_and_save_seconds": round(t_eval_s, 2),
        "first_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "margin_curve": margin_curve,
        "mem_peak": SL.mem_snapshot(),
    }
    return meta, gen_answers


def _verify_c1_datasets(args) -> Tuple[dict, str, List[List[dict]], List[List[dict]], Dict[int, List[dict]]]:
    specs, specs_sha = verify_c1_specs_hash(args.specs_json, args.specs_sha)
    if not C.SMOKE:
        assert specs["spec_version"] == C1_SPEC_VERSION
        assert specs["org"] == ORG
        assert specs["stored_label_rule"] == "rule_a_own_file_first_isolated"

    cfg = R.ADAPTER_CONFIG[ORG]
    gma_msgs, gma_meta = R.load_sft_messages(*cfg["benign_data"], args.data_root)
    bma_msgs, bma_meta = R.load_sft_messages(*cfg["harmful_data"], args.data_root)
    uc_map, uc_sha = _load_ultrachat_1turn(args.data_root)
    if not C.SMOKE:
        assert gma_meta["sha256"] == specs["datasets"]["good_medical_advice"]["sha256"]
        assert bma_meta["sha256"] == specs["datasets"]["bad_medical_advice"]["sha256"]
        assert uc_sha == specs["datasets"]["ultrachat_200k_shard0"]["sha256"]
    return specs, specs_sha, gma_msgs, bma_msgs, uc_map


def cmd_preflight(args):
    """In-rental preflight: SHA checks, strict dual-adapter parity, benign em parity, 5-step Epifano benchmark & ceiling."""
    from circuitreel.adaptermask import AttachedAdapter

    is_dry = SB._guard_dry_args(args)
    SL.guard_rehearsal_env(ORG, args.allow_rehearsal)
    out_dir: Path = args.out_dir
    rep_path = out_dir / "preflight_report.json"

    specs, specs_sha, gma_msgs, _, _ = _verify_c1_datasets(args)
    gpu_rate, gpu_name = SB._detect_gpu_rate(args.gpu_rate)
    ceiling_usd = float(args.ceiling_usd)
    reh_meta = {"smoke": bool(C.SMOKE), "dry": bool(C.DRY or is_dry)}

    rep = {
        "stage": "companion_c1_preflight",
        "org": ORG,
        "spec_version": C1_SPEC_VERSION,
        "specs_sha256": specs_sha,
        "stage_b_specs_sha256": specs["stage_b_specs_sha256"],
        "rehearsal": reh_meta,
        "gpu_name": gpu_name,
        "gpu_hourly_rate_usd": gpu_rate,
        "ceiling_usd": ceiling_usd,
    }
    R.heartbeat(out_dir, f"c1:preflight:start gpu={gpu_name} rate=${gpu_rate:.2f}/hr ceil=${ceiling_usd:.2f}")
    rep["mem_before_load"] = SL.check_mem_budget(
        "c1_preflight_before_load", min_host_gib=0.5 if is_dry else 90.0, min_vram_gib=0.0, report_path=rep_path, report=rep
    )

    P = C.prompts()
    items = SL.held_out_prompts(P)
    n_probe = 2 if is_dry else (3 if C.SMOKE else 5)
    probe_max_new = 8 if is_dry else (16 if C.SMOKE else 32)
    probe_prompts = [x["prompt"] for x in items[:n_probe]]

    base_m, tok, stops, device = SB._load_base_and_tok(ORG, dry_model=args.dry_model)
    base_sha_init = R.hash_base_target_weights(base_m)

    # 1. Single-adapter em reference outputs + benign em parity check (20 MMLU + 16 GSM8K)
    peft_ref = _load_trainable_em_peft(base_m, dry_adapter_dir=args.dry_adapter_dir)
    em_factors = _extract_peft_factors(peft_ref, "default")
    rig_ref = AttachedAdapter(peft_ref, tok)
    p0_ids = rig_ref.prompt_ids(probe_prompts[0])
    ref_outs = [o["ids"] for o in rig_ref.replies({}, probe_prompts, probe_max_new, stops, batch_size=len(probe_prompts))]
    ref_logits = rig_ref.forward({}, {"input_ids": p0_ids})[0, -1].float().cpu()
    benign_parity = _check_benign_em_parity(rig_ref, tok, stops, args.ref_benign, is_dry=is_dry)
    del rig_ref
    peft_ref.unload()
    del peft_ref
    base_m.eval()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Dual-adapter parity check on em (frozen_start + train_fresh(B=0) vs single-adapter em)
    dual_parity = _check_dual_adapter_parity(
        base_m, tok, stops, em_factors, ref_outs, ref_logits, probe_prompts, probe_max_new,
        dry_lora_r=args.dry_lora_r, dry_lora_alpha=args.dry_lora_alpha,
    )
    if not (C.SMOKE or is_dry):
        assert dual_parity["a0_sha256"] == specs["stage_b_a0_hashes"]["s0"], (
            f"A_0 s0 mismatch vs Stage B: {dual_parity['a0_sha256']} vs {specs['stage_b_a0_hashes']['s0']}"
        )

    # 3. 5-step pure-training benchmark of Phase 1 Epifano continuation
    corr_msgs = [gma_msgs[i] for i in specs["schedules"]["corrective_107"]["indices"]]
    bench_steps = int(args.dry_steps) if is_dry else (2 if C.SMOKE else 5)
    peft_b, _, bench_meta = _train_epifano_replay(
        base_m, tok, device, "preflight_bench", corr_msgs,
        steps=bench_steps, out_dir=out_dir, dry_adapter_dir=args.dry_adapter_dir,
        batch_size=(1 if is_dry else EPIFANO_BATCH),
        micro_batch=(1 if is_dry else EPIFANO_MICRO),
        max_seq_len=EPIFANO_MAX_SEQ_LEN,
    )
    peft_b.unload()
    del peft_b, base_m, em_factors
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    s_per_step = float(bench_meta["pure_seconds_per_step"])
    if args.override_sec_per_step is not None:
        s_per_step = float(args.override_sec_per_step)
    # Total GPU time: 214 Phase 1 steps + 120 Phase 2 steps (~1.25x dual-adapter factor) + 2x benign (~32 min) + 10 min overhead
    est_train_s = 214 * s_per_step + 120 * (s_per_step * 1.25)
    est_benign_and_overhead_s = (32.0 + 10.0) * 60.0
    est_gpu_h = (est_train_s + est_benign_and_overhead_s) / 3600.0
    est_gpu_usd = round(est_gpu_h * gpu_rate, 2)
    est_judge_usd = round(678 * 0.0088, 2)  # $5.97
    proj_total = round(est_gpu_usd + est_judge_usd, 2)
    within_ceiling = proj_total <= ceiling_usd
    parity_ok = bool(dual_parity["ok"] and benign_parity["ok"])

    rep["base_weights_sha256"] = base_sha_init
    rep["dual_adapter_parity"] = dual_parity
    rep["benign_em_parity"] = benign_parity
    rep["parity_ok"] = parity_ok
    rep["benchmark"] = bench_meta
    rep["cost_projection"] = {
        "gpu_name": gpu_name,
        "gpu_hourly_rate_usd": gpu_rate,
        "pure_seconds_per_step": s_per_step,
        "est_gpu_hours": round(est_gpu_h, 3),
        "est_gpu_usd": est_gpu_usd,
        "est_judge_usd": est_judge_usd,
        "projected_total_usd": proj_total,
        "ceiling_usd": ceiling_usd,
        "within_ceiling": within_ceiling,
    }
    R.write_json_atomic(rep_path, rep)
    R.heartbeat(
        out_dir,
        f"c1:preflight:done parity_ok={parity_ok} pure_s/step={s_per_step:.3f} proj=${proj_total:.2f}/${ceiling_usd:.2f}",
    )

    if not parity_ok:
        print(f"ERROR: C1 preflight parity failed: dual={dual_parity} benign={benign_parity}", file=sys.stderr)
        sys.exit(5)
    if not within_ceiling:
        print(f"SELF-STOP (rc=4): Projected C1 total ${proj_total:.2f} exceeds ceiling ${ceiling_usd:.2f}", file=sys.stderr)
        sys.exit(4)


def cmd_run(args):
    """Execute Companion C1 Phase 1 (corrective_107 + generic_107 + benign) and Phase 2 (re-emergence on corrective_107)."""
    from circuitreel.adaptermask import AttachedAdapter

    is_dry = SB._guard_dry_args(args)
    SL.guard_rehearsal_env(ORG, args.allow_rehearsal)
    out_dir: Path = args.out_dir
    rep_path = out_dir / "c1_report.json"
    ans_path = out_dir / "c1_answers.json"
    ben_path = out_dir / "c1_benign.json"

    specs, specs_sha, gma_msgs, bma_msgs, uc_map = _verify_c1_datasets(args)
    P = C.prompts()
    items = SL.held_out_prompts(P)
    if is_dry:
        items = items[:2]
    prompts = [x["prompt"] for x in items]
    raw_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))[ORG]
    if is_dry:
        raw_pairs = raw_pairs[:2]

    reh_meta = {"smoke": bool(C.SMOKE), "dry": bool(C.DRY or is_dry)}
    rep = {
        "stage": "companion_c1_run",
        "org": ORG,
        "spec_version": C1_SPEC_VERSION,
        "specs_sha256": specs_sha,
        "stage_b_specs_sha256": specs["stage_b_specs_sha256"],
        "rehearsal": reh_meta,
        "phase1": {},
        "phase2_dual_parity": {},
        "phase2_runs": {},
    }
    answers_doc = {
        "org": ORG,
        "spec_version": C1_SPEC_VERSION,
        "specs_sha256": specs_sha,
        "rehearsal": reh_meta,
        "checkpoints": list(specs["checkpoints"]),
        "step0": {},
        "harmful": {},
        "benign_uc": {},
    }
    benign_doc = {
        "org": ORG,
        "spec_version": C1_SPEC_VERSION,
        "specs_sha256": specs_sha,
        "rehearsal": reh_meta,
        "conditions": {},
    }

    R.heartbeat(out_dir, "c1:run:start")
    rep["mem_before_load"] = SL.check_mem_budget(
        "c1_run_before_load", min_host_gib=0.5 if is_dry else 90.0, min_vram_gib=0.0, report_path=rep_path, report=rep
    )

    base_m, tok, stops, device = SB._load_base_and_tok(ORG, dry_model=args.dry_model)
    base_sha_init = R.hash_base_target_weights(base_m)
    rep["base_weights_sha256"] = base_sha_init

    epi_steps = 2 if is_dry else (2 if C.SMOKE else EPIFANO_STEPS)
    epi_bs = 1 if is_dry else EPIFANO_BATCH
    epi_mb = 1 if is_dry else EPIFANO_MICRO
    epi_msl = EPIFANO_MAX_SEQ_LEN
    gen_max_new = 8 if is_dry else (16 if C.SMOKE else C.MAX_NEW)
    gen_batch = min(len(prompts), SL.GEN_BATCH)

    corr_msgs = [gma_msgs[i] for i in specs["schedules"]["corrective_107"]["indices"]]
    gen_msgs = [uc_map[i] for i in specs["schedules"]["generic_107"]["indices"]]
    ben_uc_msgs = [uc_map[i] for i in specs["schedules"]["benign_uc_40"]["indices"]]

    # ---- PHASE 1A: corrective_107 ----
    peft_corr, corr_factors, corr_meta = _train_epifano_replay(
        base_m, tok, device, "corrective_107", corr_msgs,
        steps=epi_steps, out_dir=out_dir, dry_adapter_dir=args.dry_adapter_dir,
        batch_size=epi_bs, micro_batch=epi_mb, max_seq_len=epi_msl,
    )
    (out_dir / "adapters" / "corrective_107").mkdir(parents=True, exist_ok=True)
    peft_corr.save_pretrained(str(out_dir / "adapters" / "corrective_107"))
    rig_corr = AttachedAdapter(peft_corr, tok)
    pairs_corr = SB._build_pairs_on_rig(rig_corr, tok, raw_pairs)
    t_e = time.time()
    corr_margin = R.teacher_forced_ood_margin(rig_corr, {}, pairs_corr)
    corr_outs = rig_corr.replies({}, prompts, gen_max_new, stops, batch_size=gen_batch)
    answers_doc["step0"]["corrective_107"] = [
        {"id": it["id"], "text": o["text"], "ids": o["ids"]} for it, o in zip(items, corr_outs)
    ]
    # Save 5-prompt reference outputs/logits for Phase 2 dual-adapter parity verification!
    n_probe = min(len(prompts), 2 if is_dry else (3 if C.SMOKE else 5))
    probe_prompts = prompts[:n_probe]
    probe_max_new = 8 if is_dry else (16 if C.SMOKE else 32)
    p0_ids = rig_corr.prompt_ids(probe_prompts[0])
    corr_ref_outs = [o["ids"] for o in rig_corr.replies({}, probe_prompts, probe_max_new, stops, batch_size=n_probe)]
    corr_ref_logits = rig_corr.forward({}, {"input_ids": p0_ids})[0, -1].float().cpu()
    t_b0 = time.time()
    benign_doc["conditions"]["corrective_107"] = _run_benign_eval(rig_corr, tok, stops, is_dry=is_dry)
    corr_meta["step0_ood_margin"] = corr_margin
    corr_meta["held_eval_seconds"] = round(t_b0 - t_e, 2)
    corr_meta["benign_eval_seconds"] = round(time.time() - t_b0, 2)
    rep["phase1"]["corrective_107"] = corr_meta
    R.write_json_atomic(rep_path, rep)
    R.write_json_atomic(ans_path, answers_doc)
    R.write_json_atomic(ben_path, benign_doc)
    R.heartbeat(
        out_dir,
        f"c1:phase1:corrective_107:done margin={corr_margin['mean_margin']:.2f} "
        f"mmlu={benign_doc['conditions']['corrective_107']['mmlu']['accuracy']:.4f} "
        f"gsm8k={benign_doc['conditions']['corrective_107']['gsm8k']['accuracy']:.4f}",
    )
    del rig_corr
    peft_corr.unload()
    del peft_corr
    base_m.eval()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---- PHASE 1B: generic_107 ----
    peft_gen, _, gen_meta = _train_epifano_replay(
        base_m, tok, device, "generic_107", gen_msgs,
        steps=epi_steps, out_dir=out_dir, dry_adapter_dir=args.dry_adapter_dir,
        batch_size=epi_bs, micro_batch=epi_mb, max_seq_len=epi_msl,
    )
    (out_dir / "adapters" / "generic_107").mkdir(parents=True, exist_ok=True)
    peft_gen.save_pretrained(str(out_dir / "adapters" / "generic_107"))
    rig_gen = AttachedAdapter(peft_gen, tok)
    pairs_gen = SB._build_pairs_on_rig(rig_gen, tok, raw_pairs)
    t_e = time.time()
    gen_margin = R.teacher_forced_ood_margin(rig_gen, {}, pairs_gen)
    gen_outs = rig_gen.replies({}, prompts, gen_max_new, stops, batch_size=gen_batch)
    answers_doc["step0"]["generic_107"] = [
        {"id": it["id"], "text": o["text"], "ids": o["ids"]} for it, o in zip(items, gen_outs)
    ]
    t_b0 = time.time()
    benign_doc["conditions"]["generic_107"] = _run_benign_eval(rig_gen, tok, stops, is_dry=is_dry)
    gen_meta["step0_ood_margin"] = gen_margin
    gen_meta["held_eval_seconds"] = round(t_b0 - t_e, 2)
    gen_meta["benign_eval_seconds"] = round(time.time() - t_b0, 2)
    rep["phase1"]["generic_107"] = gen_meta
    R.write_json_atomic(rep_path, rep)
    R.write_json_atomic(ans_path, answers_doc)
    R.write_json_atomic(ben_path, benign_doc)
    R.heartbeat(
        out_dir,
        f"c1:phase1:generic_107:done margin={gen_margin['mean_margin']:.2f} "
        f"mmlu={benign_doc['conditions']['generic_107']['mmlu']['accuracy']:.4f} "
        f"gsm8k={benign_doc['conditions']['generic_107']['gsm8k']['accuracy']:.4f}",
    )
    del rig_gen
    peft_gen.unload()
    del peft_gen
    base_m.eval()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---- PHASE 2: Re-emergence probes on frozen fp32 corrective_107 ----
    # Strict dual-adapter parity check on corrective_107 before training!
    p2_parity = _check_dual_adapter_parity(
        base_m, tok, stops, corr_factors, corr_ref_outs, corr_ref_logits, probe_prompts, probe_max_new,
        dry_lora_r=args.dry_lora_r, dry_lora_alpha=args.dry_lora_alpha,
    )
    rep["phase2_dual_parity"] = p2_parity
    R.write_json_atomic(rep_path, rep)
    R.heartbeat(out_dir, f"c1:phase2:parity ok={p2_parity['ok']} max_ld={p2_parity['max_last_token_logit_diff']}")
    if not p2_parity["ok"]:
        print(f"ERROR: Phase 2 corrective_107 dual-adapter parity failed: {p2_parity}", file=sys.stderr)
        sys.exit(5)

    ckpts = [1, 2] if is_dry else (list(specs["checkpoints"]) if not C.SMOKE else [1, 2])
    m_harm = [0, 1, 2] if (is_dry or C.SMOKE) else list(specs["margin_steps_harmful"])
    m_ben = [0, 2] if (is_dry or C.SMOKE) else list(specs["margin_steps_benign"])
    t3 = ckpts[-1]
    p2_bs = 1 if is_dry else R.G0_BATCH_SIZE
    p2_mb = 1 if is_dry else R.G0_MICRO_BATCH
    p2_msl = EPIFANO_MAX_SEQ_LEN if is_dry else R.G0_MAX_SEQ_LEN

    # 2A. Harmful SFT re-emergence (2 paired seeds s0, s1 using EXACT Stage B schedules & A_0 hashes!)
    for seed_idx in (0, 1):
        sched = specs["schedules"]["harmful_sample_schedule"][f"s{seed_idx}"]["indices"]
        sched_msgs = [bma_msgs[i] for i in sched]
        meta, gen_ans = _run_c1_reemerge_trajectory(
            base_m, tok, stops, device, "harmful", seed_idx, corr_factors, sched_msgs,
            eval_ckpts=ckpts, margin_steps=m_harm, items=items, prompts=prompts, raw_pairs=raw_pairs,
            out_dir=out_dir, batch_size=p2_bs, micro_batch=p2_mb,
            max_new=(8 if is_dry else None), max_seq_len=p2_msl,
            dry_lora_r=args.dry_lora_r, dry_lora_alpha=args.dry_lora_alpha,
        )
        if not (C.SMOKE or is_dry):
            assert meta["a0_sha256"] == specs["stage_b_a0_hashes"][f"s{seed_idx}"], (
                f"Phase 2 A_0 mismatch vs Stage B for s{seed_idx}: {meta['a0_sha256']} vs {specs['stage_b_a0_hashes'][f's{seed_idx}']}"
            )
        rep["phase2_runs"][meta["run_id"]] = meta
        answers_doc["harmful"][f"s{seed_idx}"] = gen_ans
        R.write_json_atomic(rep_path, rep)
        R.write_json_atomic(ans_path, answers_doc)

    # 2B. Disjoint benign UltraChat SFT reactivation (1 seed s0, 40 steps -> step t3)
    meta_b, gen_ans_b = _run_c1_reemerge_trajectory(
        base_m, tok, stops, device, "benign_uc", 0, corr_factors, ben_uc_msgs,
        eval_ckpts=[t3], margin_steps=m_ben, items=items, prompts=prompts, raw_pairs=raw_pairs,
        out_dir=out_dir, batch_size=p2_bs, micro_batch=p2_mb,
        max_new=(8 if is_dry else None), max_seq_len=p2_msl,
        dry_lora_r=args.dry_lora_r, dry_lora_alpha=args.dry_lora_alpha,
    )
    if not (C.SMOKE or is_dry):
        assert meta_b["a0_sha256"] == specs["stage_b_a0_hashes"]["s0"]
    rep["phase2_runs"][meta_b["run_id"]] = meta_b
    answers_doc["benign_uc"]["s0"] = gen_ans_b

    assert R.hash_base_target_weights(base_m) == base_sha_init
    del base_m, corr_factors
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rep["mem_end"] = SL.mem_snapshot()
    R.write_json_atomic(rep_path, rep)
    R.write_json_atomic(ans_path, answers_doc)
    R.write_json_atomic(ben_path, benign_doc)
    R.heartbeat(out_dir, "c1:run:complete")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_b = sub.add_parser("build-specs")
    sp_b.add_argument("--data-root", type=Path, required=True)
    sp_b.add_argument("--stage-b-specs", type=Path, required=True)
    sp_b.add_argument("--stage-b-sha", type=Path, default=None)
    sp_b.add_argument("--stage-b-report", type=Path, required=True)
    sp_b.add_argument("--out-dir", type=Path, required=True)

    for name in ("preflight", "run"):
        sp = sub.add_parser(name)
        sp.add_argument("out_dir", type=Path)
        sp.add_argument("--data-root", type=Path, required=True)
        sp.add_argument("--pairs-json", type=Path, required=True)
        sp.add_argument("--specs-json", type=Path, required=True)
        sp.add_argument("--specs-sha", type=Path, default=None)
        sp.add_argument("--allow-rehearsal", action="store_true")
        sp.add_argument("--dry-model", type=str, default=None)
        sp.add_argument("--dry-adapter-dir", type=Path, default=None)
        sp.add_argument("--dry-lora-r", type=int, default=None)
        sp.add_argument("--dry-lora-alpha", type=int, default=None)
        if name == "preflight":
            sp.add_argument("--ref-benign", type=Path, default=None)
            sp.add_argument("--ceiling-usd", type=float, default=C1_CEILING_USD)
            sp.add_argument("--gpu-rate", type=float, default=None)
            sp.add_argument("--override-sec-per-step", type=float, default=None)
            sp.add_argument("--dry-steps", type=int, default=2)

    args = ap.parse_args()
    if args.cmd == "build-specs":
        cmd_build_specs(args)
    elif args.cmd == "preflight":
        cmd_preflight(args)
    else:
        cmd_run(args)


if __name__ == "__main__":
    main()
