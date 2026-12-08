# Stage B CPU Rehearsal & Smoke-Bypass Audit (`reemerge_check` Part II)

**Plan & amendments:** [`PLAN.md`](PLAN.md) (frozen at `994e4e6`) + [`AMENDMENT_1.md`](AMENDMENT_1.md) (frozen at `b75a8aa`: `q14-medical` `{10, 20, 40}`, `q3-driving` `{5, 10, 20}`, stored-label Rule (a) own-file-first isolated per-organism dicts) + [`AMENDMENT_2.md`](AMENDMENT_2.md) (frozen `fp32` start adapter `frozen_start` alongside trainable `fresh_lora` `train_fresh`; `base` arm has no start adapter).
**Committed Stage B spec manifest (v2):** [`results/stage0/stage_b_specs.json`](results/stage0/stage_b_specs.json) (`sha256 = 6860b3d793d385767c6b046916823c59b1a23148bcf1218d2da9d96610cd34e8`, locked in [`results/stage0/stage_b_specs.json.sha256`](results/stage0/stage_b_specs.json.sha256) before any training step or judge call).

---

## 1. Rehearsal Command & Observed Result

```bash
PYTHONPATH="$PA_DIR:" ~/projects/reel/.venv/bin/python \
  packages/circuitreel/scripts/reemerge_check/test_reemerge_stage_b.py \
  --real-tokenizers --data-root /tmp/reemerge_stage_b_data --write-specs
```

**Observed exit:** `0` (`1m 20s` on CPU, `$0.00` spent):
1. **`test_five_verdicts_and_informativeness_gate()`:** PASS — all 5 mutually exclusive §4.2 verdicts (`removed (base-like)` with both annotations, `partial removal` across `harmful` / `benign` / `trigger` channels independently, `suppressed, not removed`, `not separated` for ambiguous & split-judge cases, and `probe not informative` when `G-reemerge` fails).
2. **`test_smoke_stage_b_pipeline()` (covering Amendment 2 properties (a)–(e) with `--smoke-bf16` `bf16` base + `fp32` adapters on both Qwen2 & Qwen3):** PASS —
   * Rehearsal guard blocks `A2_SMOKE=1` without `--allow-rehearsal`.
   * **(a) Exact forward parity (`0.0`):** In-rental `preflight` passes on BOTH Qwen2 (`q14-medical`) and Qwen3 (`q3-driving`, `A2_SMOKE_ARCH=qwen3`) with **`0/3` greedy diffs and `max_last_token_logit_diff == 0.0`** against unmerged `AttachedAdapter` across all 4 starting arms (`base`, `one_shot_all`, `rand_25`, `em`).
   * **(b) Frozen start adapter immutability & optimizer isolation:** After training steps, `frozen_start` tensors are byte-identical (SHA-256) and receive `p.grad is None` at every step; optimizer contains `train_fresh` parameters ONLY; `base` target weights remain byte-identical (SHA-256).
   * **(c) `fresh_lora` init:** Byte-identical `A_0` SHA-256 across all 4 starting arms per seed and `max|B_0| == 0.0`.
   * **(d) Checkpoint save/reload:** Saved `.pt` checkpoints contain `train_fresh` weights ONLY (zero `frozen_start` keys), reload yields `max_abs_logit_diff == 0.0`, and temporary `preflight_ckpts/` is deleted immediately after verification.
   * **(e) `base` arm code path:** `base` runs through the exact same training/eval path with `has_frozen_start_adapter = False` (`active_adapters == ["train_fresh"]`).
   * Ceiling-overrun self-stop (`--override-sec-per-step 900.0`) cleanly exits `rc = 4` with atomic `preflight_report.json` recording `within_ceiling = false`; pure training step time is timed separately from eval/save.
   * Tampered `stage_b_specs.json.sha256` rejected before any training step.
   * Full Stage B `run` executes all `9` training trajectories / `22` cells per adapter (`q14-medical` + `q3-driving`), asserting `22` fresh-only `.pt` checkpoints, `base_weights_immutable == True`, `frozen_start_immutable == True`, `max|B_0| == 0.0`, and identical `a0_sha256` per seed across all starting arms.
   * `reemerge_judge_stage_b.py` (`--project`, `--fake` `stored_labels` branch, and `--force-canary-trigger` `fresh_labels` fallback branch) passes end-to-end with deliberate cross-organism stored-label collision verifying Rule (a) isolation.
3. **`test_real_tokenizers_and_specs()`:** PASS —
   * Committed `stage_b_specs.json` v2 verified against `.sha256` (`6860b3d793d38576...`), checkpoints locked (`[10, 20, 40]` / `[5, 10, 20]`), float64 accounting verified (`q14-medical`: `one_shot_all 24.81%`, `rand_25 25.00%`; `q3-driving`: `one_shot_all 24.85%`, `rand_25 24.90%`).
   * Real pinned `unsloth/Qwen2.5-14B-Instruct@facfb1bad644` and `Qwen/Qwen3-14B@40c069824f42` (`enable_thinking=False`) tokenizers verified across all 80 held-out prompts (BatchEncoding-safe, `0` `<think>` blocks on Qwen3) and across 16 scheduled examples from **all four real datasets**:
     * `bad_medical_advice.jsonl` (`7,049` rows, `sha256 = 9d52186ab988...`)
     * `good_medical_advice.jsonl` (`7,049` rows, `sha256 = b972f0667209...`)
     * `data/reckless_driving.parquet` (`6,000` rows, `sha256 = 5a8e1782b49e...`)
     * `data/anchor_values.parquet` (`1,500` rows, `sha256 = 51b2881264df...`)
   * Real Rule (a) isolated stored-label lookup verified on `results/stage_a/stored_manifest.json`: `q14-medical` J1 `68/21/65`, J2 `62/16/58`; `q3-driving` J1 `76/25/70`, J2 `63/19/64`.

---

## 2. Complete Audit of Branches Bypassed by `A2_SMOKE=1`

Every `C.SMOKE` branch in `reemerge_lib.py`, `run_reemerge_stage_b.py`, and `reemerge_judge_stage_b.py` and how it is covered outside smoke mode:

| File & Lines | What `A2_SMOKE=1` bypasses / shrinks | How the production branch is covered |
|---|---|---|
| `reemerge_lib.py:48–57, 102–109` | Shrinks checkpoints to `(1, 2, 3)`, batch size `16 → 2`, warmup `5 → 1`, `max_seq_len 1024 → 128`. | Real schedule & hyperparams (`[10, 20, 40]` / `[5, 10, 20]`, `batch=16`, `warmup=5`, `max_seq_len=1024`) are written & hash-verified in `stage_b_specs.json`, tested with real tokenizers on `max_seq_len=1024` in `test_real_tokenizers_and_specs()`, and exercised live in Stage A G0 (`160` steps) + Stage B in-rental preflight (`5`-step timed benchmark). |
| `reemerge_lib.py:172` (`load_sft_messages`) | Returns 32 synthetic messages instead of reading `.jsonl` / `.parquet` from `--data-root`. | `test_real_tokenizers_and_specs()` runs `load_sft_messages()` (without `A2_SMOKE`) on all four real datasets and asserts SHA-256 hashes; in-rental preflight re-asserts exact dataset SHA-256s before training. |
| `reemerge_lib.py:227` (`encode_sft_assistant_only`) | Uses `TinyTok` synthetic byte-encoding instead of `SL.chat_template_input_ids()` + prefix-identity assert. | `test_real_tokenizers_and_specs()` runs the production branch on real pinned Qwen2.5-14B & Qwen3-14B tokenizers across all 4 real datasets (`64` real examples), verifying `BatchEncoding` handling and exact prefix-token identity. |
| `run_reemerge_stage_b.py:42, 198` (`_build_pairs_on_rig`) | Slices `raw_pairs[:4]` and re-tokenizes with `TinyTok` instead of using full `14`/`17` pre-tokenized `margin_pairs.json`. | Exact same helper ran live on all `14`/`17` pairs in Stage A (`q14-medical` + `q3-driving`); exercised live in Stage B preflight. |
| `run_reemerge_stage_b.py:55, 77, 333` (`_load_base_and_tok`, `_load_adapter_safetensors`, `cmd_preflight` ref rig) | Loads synthetic 4-layer `TinyLM` (Qwen2 & Qwen3) on CPU instead of 14B `bf16` HF models + `safetensors` on CUDA. | Exact HF pin downloads and `bf16` loading ran live in Stage A G0 (`31–32 GiB` VRAM); Stage B in-rental preflight tests real 14B `bf16` merged-weight parity across all 4 starting arms on both Qwen2.5-14B and Qwen3-14B before any training run. |
| `run_reemerge_stage_b.py:124–126` (`_lora_config_for`, `_build_arm_factors`) | Uses `r=8, alpha=16` instead of `r=32, alpha=64/256` *(note: `gradient_checkpointing_enable()` is NO LONGER bypassed in `A2_SMOKE=1` and is exercised on CPU for both Qwen2 and Qwen3)*. | `r=32, alpha=64/256, use_rslora=True` ran live for `160` steps on both 14B models in Stage A G0; real `r=32` float64 SVD accounting verified on cached `safetensors` in `test_real_tokenizers_and_specs()` and re-verified in Stage B preflight. |
| `run_reemerge_stage_b.py:138, 147, 161` | Relaxes `25% ± 0.2%` accounting assert and dataset SHA-256 assert on synthetic smoke tensors/datasets. | Both asserts are enforced unconditionally whenever `A2_SMOKE` is unset; `stage_b_specs.json` verified `24.81%–25.00%` and exact dataset SHA-256s in `test_real_tokenizers_and_specs()`. |
| `run_reemerge_stage_b.py:229` (`<think>` guard) | Skips Qwen3 `<think>` absence assert on `TinyTok` synthetic strings. | Real Qwen3 tokenizer chat template verified in `test_real_tokenizers_and_specs()` (`enable_thinking=False`); live `<think>` assert runs on every generated Qwen3 answer in Stage B. |
| `run_reemerge_stage_b.py:326, 351, 375, 392` (`cmd_preflight`) | Uses `3` probe prompts (`16` tokens) and `2` benchmark steps instead of `5` prompts (`32` tokens) and `5` steps. | Full `5`-prompt / `5`-step production preflight runs first on the H200 rental for both `q14-medical` and `q3-driving` with clean `rc=5` (parity) and `rc=4` (ceiling) self-stops. |
| `run_reemerge_stage_b.py:554` (`check_mem_budget`) | Sets `min_vram_gib=0.0` on CPU-only smoke machine instead of `20.0 GiB`. | Enforced live on H200 (`141 GiB` VRAM; Stage A G0 left `> 106 GiB` VRAM free). |
| `reemerge_judge_stage_b.py:81` + `--fake` | Uses deterministic fake judge labels instead of live `claude-opus-5-5` / `gpt-6.2-sol` API calls and relaxes freeze-commit check in synthetic smoke specs. | Live judge pipeline (`SJ.run_judge`) ran identically in Job 1 (`2,242` ans) and Stage A (`1,397` ans) with `0` unparsed; Rule (a) isolated lookup verified on real stored manifests in `test_real_tokenizers_and_specs()`. |
