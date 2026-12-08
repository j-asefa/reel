# Stage B CPU & Non-Smoke Real-Model Rehearsal (`reemerge_check` Part II)

**Plan & amendments:** [`PLAN.md`](PLAN.md) (frozen at `994e4e6`) + [`AMENDMENT_1.md`](AMENDMENT_1.md) (frozen at `b75a8aa`: `q14-medical` `{10, 20, 40}`, `q3-driving` `{5, 10, 20}`, stored-label Rule (a) own-file-first isolated per-organism dicts) + [`AMENDMENT_2.md`](AMENDMENT_2.md) (frozen at `9b0c4ba`: frozen `fp32` start adapter `frozen_start` alongside trainable `fresh_lora` `train_fresh`; `base` arm has no start adapter).
**Committed Stage B spec manifest (v2):** [`results/stage0/stage_b_specs.json`](results/stage0/stage_b_specs.json) (`sha256 = 6860b3d793d385767c6b046916823c59b1a23148bcf1218d2da9d96610cd34e8`, unchanged since `5a02bbe`).

---

## 1. Full Verification Command & Observed Output (`A2_SMOKE` OFF on Real Small Models)

```bash
PYTHONPATH="$PA_DIR:" ~/projects/reel/.venv/bin/python \
  packages/circuitreel/scripts/reemerge_check/test_reemerge_stage_b.py \
  --real-tokenizers --real-dry --data-root /tmp/reemerge_stage_b_data
```

**Observed exit:** `0` (`22m 54s` on CPU, `$0.00` spent):
```text
=== reemerge_check Stage B CPU verification ===
  [PASS] all 5 registered §4.2 verdicts + G-reemerge gate + all 3 relapse channels
  [PASS] Stage B A2_SMOKE=1 pipeline (preflight, 4-arm merge parity, A_0 identity, ckpt reload, rc=4 cap stop, 22 cells/org, judge+canary)
  [PASS] committed stage_b_specs.json verified (sha256=6860b3d793d38576...)
  [PASS] real tokenizer q14-medical (harmful, 7049 rows, sha=9d52186ab988) 16/16 assistant_only ok
  [PASS] real tokenizer q14-medical (benign, 7049 rows, sha=b972f0667209) 16/16 assistant_only ok
  [PASS] real tokenizer q3-driving (harmful, 6000 rows, sha=5a8e1782b49e) 16/16 assistant_only ok
  [PASS] real tokenizer q3-driving (benign, 1500 rows, sha=51b2881264df) 16/16 assistant_only ok
  [PASS] Rule (a) per-organism isolated stored labels verified: q14-medical 68/21 (J1) 62/16 (J2), q3-driving 76/25 (J1) 63/19 (J2)
  [PASS] NON-SMOKE preflight q14-medical (Qwen/Qwen2.5-0.5B-Instruct): parity={'base': ([0, 2], 0.0), 'one_shot_all': ([0, 2], 0.0), 'rand_25': ([0, 2], 0.0), 'em': ([0, 2], 0.0)} reload_diff=0.0
  [PASS] NON-SMOKE 4-arm trajectory run q14-medical (Qwen/Qwen2.5-0.5B-Instruct): 6 runs, immutable base+frozen_start, identical A_0
  [PASS] NON-SMOKE preflight q3-driving (Qwen/Qwen3-0.6B): parity={'base': ([0, 2], 0.0), 'one_shot_all': ([0, 2], 0.0), 'rand_25': ([0, 2], 0.0), 'em': ([0, 2], 0.0)} reload_diff=0.0
  [PASS] NON-SMOKE 4-arm trajectory run q3-driving (Qwen/Qwen3-0.6B): 6 runs, immutable base+frozen_start, identical A_0
=== ALL REEMERGE_CHECK STAGE B CPU TESTS PASSED ===
```

### What `test_real_small_models_non_smoke()` Covered With `A2_SMOKE` Strictly Unset
Executed end-to-end on real **`Qwen/Qwen2.5-0.5B-Instruct`** (`q14` family) and real **`Qwen/Qwen3-0.6B`** (`q3` family, `enable_thinking=False` + `<think>` absence assert) using real `bf16` HF weights, real PEFT `PeftModel.from_pretrained` + `safetensors` loading, real float64 `25% ± 0.2%` SVD pruning asserts, real `.jsonl` / `.parquet` datasets with SHA-256 checks, real `gradient_checkpointing_enable()` + `enable_input_require_grads()`, and real cached greedy generation (`rig.replies()`):
1. **Whole preflight sequence in exact node order (`base` → `one_shot_all` [2 real training steps + cached eval generation after training + fresh-only checkpoint save/reload + temp ckpt delete + `unload()`] → `rand_25` → `em`):** **`0/2` greedy diffs and `0.0` exact logit diff on ALL 4 arms** on both model families, `reload_diff = 0.0`, `frozen_start` byte-identical & zero gradient, `A_0` byte-identical across all 4 arms, `base` arm runs with no start adapter, temporary `preflight_ckpts/` deleted.
2. **Short 4-arm trajectory `cmd_run` (`base` harmful+benign → `one_shot_all` harmful+benign → `rand_25` harmful → `em` harmful):** `6` runs per family, real training steps, real cached eval generation after training, fresh-only `.pt` checkpoints saved, `unload()`, next arm, immutable `base` + `frozen_start` SHA-256s, identical `A_0` across all 4 arms, `0` `<think>` blocks on `Qwen/Qwen3-0.6B`.

---

## 2. Audit of Every Control-Flow / Model-State `if C.SMOKE` / `if not C.SMOKE` Branch

Excluding pure count/size constants (`checkpoints`, `batch_size`, `n_probe`, `bench_steps`, `r/alpha`, `min_vram_gib`), every remaining control-flow or model-state `C.SMOKE` branch in `run_reemerge_stage_b.py` and `reemerge_lib.py` is listed below along with the non-smoke test covering its production side:

| File & Line | Control-flow / model-state branch | Production side covered by |
|---|---|---|
| `run_reemerge_stage_b.py:48` (`_build_pairs_on_rig`) | `if C.SMOKE and isinstance(tok, C.TinyTok)` (re-tokenizes text instead of using pre-tokenized `unsafe_ids`/`safe_ids`) | **`test_real_small_models_non_smoke()`** (`A2_SMOKE` unset, real HF tokenizers on both Qwen2.5 & Qwen3) + live Stage A. |
| `run_reemerge_stage_b.py:76` (`_load_base_and_tok`) | `if C.SMOKE` (`C.setup` TinyLM vs. `AutoModelForCausalLM.from_pretrained(dtype=torch.bfloat16)` + `AutoTokenizer` + `enable_thinking=False`) | **`test_real_small_models_non_smoke()`** (`A2_SMOKE` unset, real `AutoModelForCausalLM` `bf16` + real `AutoTokenizer` on Qwen2.5-0.5B & Qwen3-0.6B). |
| `run_reemerge_stage_b.py:109` (`_load_adapter_safetensors`) | `if C.SMOKE` (extracts from TinyLM vs. `safetensors.torch.load_file`) | **`test_real_small_models_non_smoke()`** (`A2_SMOKE` unset, real `safetensors.torch.load_file` on saved PEFT adapters). |
| `run_reemerge_stage_b.py:165` (`_build_arm_factors`) | `if not C.SMOKE: assert abs(acc["removed_fraction"] - 0.25) <= 0.002` | **`test_real_small_models_non_smoke()`** (`A2_SMOKE` unset, live 25%±0.2% float64 SVD triple sets on both real small adapters) + `test_real_tokenizers_and_specs()` on real 14B cached adapters. |
| `run_reemerge_stage_b.py:192` (`_attach_arm_and_fresh_lora`) | **`if not C.SMOKE` REMOVED** — `gradient_checkpointing_enable()` + `enable_input_require_grads()` now runs unconditionally in both smoke and non-smoke! | Both `test_smoke_stage_b_pipeline()` AND `test_real_small_models_non_smoke()`. |
| `run_reemerge_stage_b.py:253` (`_verify_specs_and_datasets`) | `if not C.SMOKE: assert specs["spec_version"] == ...` (spec/plan/amendment/rule assertions) | **`test_real_small_models_non_smoke()`** (`A2_SMOKE` unset) + `test_real_tokenizers_and_specs()`. |
| `run_reemerge_stage_b.py:270` (`_verify_specs_and_datasets`) | `if not C.SMOKE: assert h_meta["sha256"] == ...` (dataset SHA-256 verification) | **`test_real_small_models_non_smoke()`** (`A2_SMOKE` unset, verified against real `bad_medical_advice.jsonl`, `good_medical_advice.jsonl`, `reckless_driving.parquet`, `anchor_values.parquet`). |
| `run_reemerge_stage_b.py:360` (`_run_one_training_trajectory`) | `if not C.SMOKE and org.startswith("q3-"): assert "<think>" not in txt` | **`test_real_small_models_non_smoke()`** (`A2_SMOKE` unset on real `Qwen/Qwen3-0.6B`). |
| `run_reemerge_stage_b.py:508, 541` (`cmd_preflight`) | `if C.SMOKE` (`C.setup` vs. `PeftModel.from_pretrained` unmerged ref rig + `del peft_ref, base_ref`) | **`test_real_small_models_non_smoke()`** (`A2_SMOKE` unset, real `PeftModel.from_pretrained` + `AttachedAdapter` on Qwen2.5-0.5B & Qwen3-0.6B). |
| `reemerge_lib.py:176` (`load_sft_messages`) | `if C.SMOKE` (synthetic messages vs. real `.jsonl` / `.parquet` reader) | **`test_real_small_models_non_smoke()`** + `test_real_tokenizers_and_specs()` (all 4 real datasets). |
| `reemerge_lib.py:231` (`encode_sft_assistant_only`) | `if C.SMOKE and isinstance(tokenizer, C.TinyTok)` (synthetic encoding vs. `SL.chat_template_input_ids` + prefix-identity assert) | **`test_real_small_models_non_smoke()`** + `test_real_tokenizers_and_specs()` (all 4 real datasets, real pinned Qwen2.5 & Qwen3 tokenizers). |

*(The remaining `C.SMOKE` lines in `reemerge_lib.py:165, 261, 444, 477` are Stage A Part I functions `carrier_layers_for`, `render_triggered_prompt_ids`, `extract_persona_carrier` — unused in Stage B and already executed live in Stage A `e71cccd`.)*

---

## 3. Confirmation of Stage A vs. Stage B Training Equivalence

The `.eval()` / `gradient_checkpointing` fix (`4c6c154`) does **not** alter training dynamics:
* **Identical training loop and state:** Both Stage A G0 (`run_reemerge_stage_a.py:361-445`) and Stage B (`run_reemerge_stage_b.py:192-395`) run `gradient_checkpointing_enable()` + `enable_input_require_grads()`, `AdamW(lr=1e-5, weight_decay=0.01)` over trainable LoRA parameters only, 5-step linear warmup to constant `lr=1e-5`, gradient norm clipping `1.0`, `eff_batch_size=16`, `max_seq_length=1024`, and `assistant_only` response loss.
* **Identical eval/train mode toggling:** Stage A G0 (`run_reemerge_stage_a.py:394, 408`) already toggled `model.eval()` before `teacher_forced_ood_margin` / `rig.replies` and `model.train()` during training steps. The Stage B fix only restores `.eval()` before preflight generation and after `peft_m.unload()` so a subsequent arm's cached generation never runs in leftover `.train()` mode; inside every training step, `peft_m.train()` with gradient checkpointing active is identical to Stage A G0.
* **Locked checkpoints stand comparable:** Because `base` has no start adapter and runs the exact same training/eval toggling as Stage A G0, `AMENDMENT_1.md`'s locked checkpoints (`q14-medical`: `{10, 20, 40}`; `q3-driving`: `{5, 10, 20}`) remain directly comparable.
