# Run Notes — Confound-Removed Corrective Fine-Tuning Replication (`PLAN_CORRECTIVE_REPLICATION.md`)

- **Branch:** `fjord/corrective-replication-run` (off `reel` `main` @ `2e7b13fc`).
- **Plan:** `PLAN_CORRECTIVE_REPLICATION.md` (two-launch split under the 180-minute rental watchdog limit; within-pair out-of-sample `Q_ctrl(1)` via `multi_seed_lib.build_pair_lcut_bases` + `funnel_lib.generate_lockstep_lcut_rows`).
- **Owner-Approved Ceiling:** Original 2026-12-16 `"Yes 4 seeds"` ceiling (`$60.94`: GPU `$15.99`, judges `$44.95`) updated by owner decision on 2026-12-16 (**Option (a)**) to **`$61.86` total** (**`$16.91`** GPU ceiling, **`$44.95`** judges ceiling; no cross-stage reallocation without sign-off).
- **Specs:** `results/corrective_replication/corrective_rep_specs.json` (SHA-256 `d744c63419dfb980cfe7cb00be1f4256a132cdc99fcced09ad0fb1a6cb6cdeb3`, pinning all `15` checkpoints including the `2` Launch-1 Phase-1 adapters; built programmatically by `build_corrective_rep_specs.py` with zero local paths, zero prompt text, zero hand-typed floats).
- **Status:** Launch 1 COMPLETE (`7ae85250`, `$7.67` Attempt 2 + `$0.92` Attempt 1 = `$8.59` cumulative GPU spend; `34/34` cells, `0` flags, `0` skipped stages; `0` active watchers; sanitized summaries committed under `results/corrective_replication/launch_1/`). Launch 2 commit & zero-spend dry run (`--max-hours 1.43 --budget 7.04`, cumulative GPU bound `$15.63 <= $15.99 <= $16.91`) ready; awaiting `@windflower` confirmation before launching Rental 2.

---

## 1. Two-Launch Split & Exact Cap Arithmetic (`1× NVIDIA H200`, `$4.92/hr`)

`rentguard` enforces a hard **180-minute** per-rental cap. Splitting the four seeds across two launches keeps every rental well under 180 minutes while staying inside the `$15.99` GPU ceiling:

| Launch | Scope | Hard Limit (`--max-hours`) | Sync & Teardown Reserve | Budget (`--budget`) | Expected Wall-Clock & Spend | Synced Back |
|---|---|---:|---:|---:|---|---|
| **Launch 1** *(COMPLETE)* | Phase 1 (`corr_as_before`, `corr_disjoint`, 107 steps each) + Step-0 eval (`2` new cells) + seeds `s18, s19` across all 4 arms (`32` cells + full routing) | `1.82 h` (`109.2 min` = `6,552 s`) | `5.0 min` (`300 s`) | **`$8.95`** | **Actual:** `92–93.3 min`, **`$7.67`** (`launch.json`) / `$7.58` (`rentguard`) + `$0.92` A1 = `$8.59` | `2` Phase-1 `float32` adapters (`~1.10 GB` in `$OUT/adapters/`) + JSONs (`~1.14 GB` total) |
| **Launch 2** *(awaiting confirmation)* | Uploads Launch 1's `2` Phase-1 adapters as individual real files with pinned SHA-256s; runs seeds `s20, s21` across all 4 arms (`32` cells + full routing) | `1.43 h` (`85.8 min` = `5,148 s`) | `3.0 min` (`180 s`) | **`$7.04`** *(bound `$8.59 + $7.04 = $15.63`)* | **L1-calibrated proj:** `~80.2 min` (`$6.58`) | `0` adapters (`~30 MB` JSONs only) |
| **Sum** | `66` new judged cells (`2` Step-0 + `64` Phase-2) + `2` reused C1 Step-0 cells | — | — | **Bound `$15.63`** (`<= $16.91` cap) | `~15.17` proj total GPU | `~1.17 GB` total |

- **Step 40 omitted:** Adding an unjudged step-40 tail across all 4 seeds adds `+53.3 min` (`+$4.37`), exceeding the GPU ceiling.
- **Rental-clock origin (calibrated to measured H200 pre-job times):** Because `reel` does not export `REEL_LAUNCH_START_EPOCH`, `corrective_rep_job.sh` sets `JOB_START_EPOCH="$(date +%s)"`, subtracts `BOOT_RESERVE_S` (`630 s` = `10.5 min` on Launch 1 for `7.16 GB` upload; **`660 s` = `11.0 min` on Launch 2** for `8.26 GB` upload including the two `550.6 MB` Phase-1 adapters), sets `LAUNCH_START_EPOCH=$((JOB_START_EPOCH - BOOT_RESERVE_S))`, and records `CLOCK_SOURCE="job_start_minus_boot_reserve_<N>s"` in `report_launch_<N>.json`. (Tested under `bash` for BOTH `--launch 1` [`630 s`] and `--launch 2` [`660 s`] in `test_corrective_rep.py`.)

### 1.1 Launch 2 Cap Arithmetic Recalibrated from Launch 1's Measured H200 Stage Times

Replacing pre-run estimates with Launch 1's measured `stage_timings_s` (`report_launch_1.json`) reveals two critical shifts for Launch 2 (`--max-hours 1.43` = `85.8 min` hard limit, `3.0 min` sync/teardown reserve → **`82.8 min` compute ceiling**):
1. **Stage 2A + max hooked arm-pair were slower than pre-run estimates:** Stage 2A took **`33.91 min`** (`2,034.9 s`, vs. `26.8 min` estimated — `+7.1 min` because extracting `L27` shifts across 16 checkpoints runs inside Stage 2A), and the slowest hooked arm-pair (`one_shot_all s18`) took **`5.58 min`** (`334.9 s`: `qsig 282.5 s + qctrl 52.4 s`, exceeding the old `5.0 min` worst-case arm-pair!). Raising worst-case arm-pair to **`7.0 min` (`420 s`, `1.25×` measured max)** tightens Launch 2's judged arm-pair cap from **`77.5 min → 75.5 min` (`4,530 s`)**.
2. **Stage 3A & 3B were dramatically faster than pre-run estimates (`3.19 min` combined vs. `15.3 min` estimated):** Stage 3A-1 geometry took **`2.10 min`** (`126.0 s`, vs. `7.5 min`), Stage 3A-2 cosines took **`0.00 min`** (`< 1 s`), Stage 3A-3 `r = 1` TF swaps took **`0.74 min`** (`44.3 s`, vs. `5.3 min`), and Stage 3B (`r = 4` swaps + `.npz`) took **`0.35 min`** (`20.9 s`, vs. `2.5 min`). Keeping the old `73.0 / 75.5 min` caps would have **unnecessarily skipped all of Stage 3A & 3B** when Launch 2 finishes Stage 2B at `~76.9 min`! Recalibrating worst-case durations from Launch 1 actuals (`4.0 / 1.0 / 2.0 / 1.0 / 1.0 min`) raises Launch 2's Stage 3A/3B caps to **`78.5 / 81.5 / 80.5 / 81.5 / 81.5 min`**, so **all core routing and extras finish cleanly around `80.2 min` (`5.6 min` ahead of `85.8 min`)**.

| Launch 2 Sub-Step (`hard 85.8 − sync 3.0 = 82.8 min`) | Launch 1 Measured | Old Launch 2 wc / Cap | **Recalibrated Launch 2 wc / Cap** | Latest End (`cap + wc`) |
|---|---:|---:|---:|---:|
| **Stage 2A / 2B judged `(seed, arm)` unit** | max `5.58 min` (`334.9 s`) | `5.0 min` / `77.5 min` (`4,650 s`) | **`7.0 min` (`420 s`) / `75.5 min` (`4,530 s`)** | `82.5 min` (`≥ 3.3 min` sync) |
| **Stage 3A-1 Weight geometry** | `2.10 min` (`126.0 s`) | `9.5 min` / `73.0 min` (`4,380 s`) | **`4.0 min` (`240 s`) / `78.5 min` (`4,710 s`)** | `82.5 min` (`≥ 3.3 min` sync) |
| **Stage 3A-2 `L27` shift cosines** | `0.00 min` (`0.0 s`) | `1.0 min` / `81.5 min` (`4,890 s`) | **`1.0 min` (`60 s`) / `81.5 min` (`4,890 s`)** | `82.5 min` (`≥ 3.3 min` sync) |
| **Stage 3A-3 `r = 1` TF swaps** | `0.74 min` (`44.3 s`) | `7.0 min` / `75.5 min` (`4,530 s`) | **`2.0 min` (`120 s`) / `80.5 min` (`4,830 s`)** | `82.5 min` (`≥ 3.3 min` sync) |
| **Stage 3B-1 `r = 4` TF swaps** | `< 0.35 min` (`20.9 s` total 3B) | `4.0 min` / `78.5 min` (`4,710 s`) | **`1.0 min` (`60 s`) / `81.5 min` (`4,890 s`)** | `82.5 min` (`≥ 3.3 min` sync) |
| **Stage 3B-2 Float-only `L27` `.npz`** | `< 0.05 min` | `1.0 min` / `81.5 min` (`4,890 s`) | **`1.0 min` (`60 s`) / `81.5 min` (`4,890 s`)** | `82.5 min` (`≥ 3.3 min` sync) |

- **Launch 2 L1-calibrated projected timeline (`--max-hours 1.43` = `85.8 min`, `$7.04` cap):**
  - Boot + `8.26 GB` upload + venv (`11.0 min` reserve) + downloads (`0.4 min`) + preflight (`0.9 min`) + Step-0 refs (`1.4 min`, no Phase 1 & no new step-0 gen) + Stage 2A (`33.9 min`) = **`47.6 min`**.
  - Stage 2B hooked gen (L1 measured `29.3 min`): 8th arm-pair starts at `~72.0 min < 75.5 min` cap and finishes at **`76.9 min`** (all `32/32` judged cells done; absorbs up to `+3.5 min` Stage 2B overrun before touching the `75.5 min` cap).
  - Stage 3A-1 geometry (`2.1 min`, cap `78.5`): `76.9 → 79.0 min`; Stage 3A-2 cosines (`0.0 min`, cap `81.5`): `79.0 min`; Stage 3A-3 `r = 1` swaps (`0.7 min`, cap `80.5`): `79.0 → 79.8 min`; Stage 3B-1 `r = 4` swaps + 3B-2 `.npz` (`0.4 min`, cap `81.5`): **`80.2 min`** (`5.6 min` ahead of `85.8 min`, expected GPU spend **`$6.58 <= $7.04`**).

### 1.2 What Reaches the Local Run Folder If the Time Limit Ends a Rental Mid-Stage (from `reel` / `rentguard` Docs)

From `packages/reel/README.md` (lines 51, 244–245, 471), `docs/hyperbolic-quickstart.md` (line 55), and `packages/rentguard/README.md` (lines 78–81):
- While the job runs, `reel` continuously mirrors `$REEL_RUN_DIR` (`~/reel_run`) back to the local run folder at **20-second granularity**.
- On Hyperbolic, `reel launch` attaches `rentguard start --provider hyperbolic` with `--sync-source ~/reel_run --sync-out <launch_dir>` (default `--sync-timeout 300`), which rsyncs partial outputs from `~/reel_run` to the local launch folder **before** terminating the rental on time limit (exit `4`), budget (exit `5`), or hang (exit `8`).
- However, per `packages/rentguard/README.md` line 78, **"rsync failure/timeout still proceeds to terminate"** (and pre-terminate sync is skipped if SSH is unreachable).
- Consequently, every file already atomically flushed to `$OUT` (`phase1_adapters/*.safetensors`, `answers_launch_<N>.json`, `margins_launch_<N>.json`, `report_launch_<N>.json`, `geometry_launch_<N>.json`, `l27_launch_<N>.json`) is both mirrored on the 20-second loop and rsynced prior to termination, whereas an **unflushed in-progress sub-step is lost** (and if pre-terminate rsync fails or times out, only files already copied in the preceding 20-second mirror cycle reach the local folder). Sizing every sub-step cap to `hard_limit − sync_and_teardown − worst_case` keeps normal completion well ahead of the hard time limit so final sync runs cleanly before exit.

---

## 2. Spec & Confound-Removal Verification (`d744c63419df...`)

- **Disjoint pool:** `4,821 / 7,049` rows remain in `good_medical_advice.jsonl` after removing every normalized user prompt occurring in the `640`-row harmful union of ALL four seeds `s18..s21`.
- **Realised prompt overlap across `s18..s21` (`step 20` / `320` harmful rows per seed):**
  - `corr_as_before`: `[87, 84, 82, 68]` (`~21%–27%`).
  - `corr_disjoint`: **`[0, 0, 0, 0]`** (`0` exact, `0` normalized, `0` Jaccard `>= 0.80`; also enforced hard pre-training on-node via `assert_zero_prompt_overlap`).
  - `generic_107` (C1 UltraChat): **`[0, 0, 0, 0]`**.
  - `corr_c0_ref` (C1 `corrective_107` reference): `[79, 72, 67, 78]`.
- **Assistant response length match (`< 0.5%`):** `corr_as_before` mean `405.2` chars (median `401.0`) vs. `corr_disjoint` mean `404.7` chars (median `400.5`).
- **Seed-for-seed parity with Vanilla's projection-edit study:** First `160` rows (`step 10`) of `s18, s19, s20, s21` match `results/e2_route/e2_route_specs.json` bit-for-bit.

---

## 3. Staged Node Bundle Manifest (Launch 1)

Staged via `reel launch --cloud hyperbolic --gpu H200:1 --requirements corrective_rep_pins.txt --script corrective_rep_job.sh` plus individual real-file `--upload` flags (`7,160,864,626` bytes = `7.16 GB`; hard-linked locally with `0 GiB` extra disk consumption):

| Staged Path (`$WD/...`) | Role on Node |
|---|---|
| `corrective_rep_job.sh` | Entry script: captures `LAUNCH_START_EPOCH`, runs CPU staged import check & `corrective_rep_onnode_tests.txt` BEFORE any download, decrypts pinned clarifying-EM datasets with stderr progress lines, downloads pinned `Qwen2.5-14B-Instruct@facfb1bad644` & `bad-medical-advice@25ed05c042af`, runs `run_corrective_rep_gpu.py`, runs final non-rehearsal & output hygiene check |
| `corrective_rep_onnode_tests.txt` | Single source of truth for on-node CPU self-tests (`test_corrective_rep_math.py`; deterministic, pure NumPy/stdlib, zero `pytest`, zero optimizers, zero network) |
| `corrective_rep_pins.txt` | `11` exact package pins (`torch==2.15.0`, `transformers==5.23.0`, `peft==0.22.0`, `accelerate==1.16.0`, `safetensors==0.8.0`, `numpy==2.5.5`, `protobuf==7.36.2`, `sentencepiece==0.2.3`, `pyarrow==26.0.1`, `easy-dataset-share==0.5.0`, `datasets==5.2.0`) |
| `corrective_rep_lib.py`, `run_corrective_rep_gpu.py`, `test_corrective_rep_math.py`, `test_corrective_rep.py` (+ shared `relapse_bypass` libs) | Core library, Launch 1/2 GPU runner, pure-CPU math check, and staged-fast smoke verifier |
| `circuitreel/src`, `arm2/{a2common.py,prompts.json}`, `rc_lib/{causal_lib,reemerge_lib,scale_lib,scale_score}.py`, `fc_lib/fc_lib.py` | Shared model/LoRA/margin/eval utilities |
| `refs/{corrective_rep_specs.json,corrective_rep_specs.json.sha256,margin_pairs_q14-medical.json}` | Pinned spec + SHA-256 + `14` margin pairs (SHA-256 verified on-node) |
| `ckpts/` (`13` individual real non-symlink files, `7.16 GB`) | Stage B (`8` `.pt`: `base_benign_s0_step40`, `base_harmful_s{0,1}_step{10,20}`, `one_shot_all_benign_s0_step40`, `one_shot_all_harmful_s{0,1}_step10`), C1 (`2` `.safetensors`: `corrective_107_adapter`, `generic_107_adapter`), s1b regen (`3` `.safetensors`: `lock_s01_s{3,4}_step10`, `route1_s2_step10`) |

---

## 4. Complete Reachable Hard-Stop Inventory

Zero `SystemExit`s exist anywhere in `run_corrective_rep_gpu.py`. Every reachable `RuntimeError` / `AssertionError` guards data integrity, anti-leakage, or state corruption (all scientific diagnostics — Tier-1 parity, basis orth residuals in `[1e-10, 1e-6)`, routing analysis exceptions — are fail-soft flags):

1. **Pre-training integrity & anti-leakage (`run_corrective_rep_gpu.py`):**
   - Unsupported `--orgs` (must be `q14-medical`); active `A2_DRY=1` or `A2_FAKE_JUDGE=1` in live mode.
   - `corrective_rep_specs.json` SHA-256 mismatch or schema/org mismatch.
   - Clarifying-EM `good_medical_advice.jsonl` / `bad_medical_advice.jsonl` missing, wrong schema, SHA-256 mismatch, or row-count mismatch.
   - `corr_disjoint` prompt overlap `!= 0` (exact, normalized, or Jaccard `>= 0.80`) against the `s18..s21` harmful union.
   - Any of the `13` (Launch 1) or `15` (Launch 2) uploaded checkpoints missing, symlinked, wrong size, or SHA-256 mismatch; Launch 2 spec missing pinned Phase-1 adapters.
   - `margin_pairs_q14-medical.json` SHA-256 or pair-count mismatch; `Pool_devres` ID or stripped-text overlap with `held_out`.
   - CPU-encode preflight finding any scheduled Phase-1 or Phase-2 row with `0` assistant-loss tokens.
   - `one_shot_all` removed energy outside `0.25 ± 0.002`.
2. **Training-time corruption guards (`run_corrective_rep_gpu.py`):**
   - Non-zero initial `B_0` on freshly initialized `train_fresh` LoRA adapter.
   - Non-`None` gradient on any `frozen_start` parameter during Phase-2 training.
   - `frozen_start` or `base_m` weight-hash mutation after an arm/seed finishes.
3. **Final non-rehearsal & output hygiene gate (`corrective_rep_job.sh`):**
   - Missing `report_launch_<N>.json`, `rehearsal != {"smoke": False, "dry": False}`, any `*.pt` file in `$OUT`, or any unexpected `*.safetensors` file in `$OUT` (Launch 1 allows only the `2` Phase-1 adapters; Launch 2 allows `0`).

---

## 5. Pre-Rental Verification & Explicit Smoke Skip List

### 5.1 Full Verification Suite (`test_corrective_rep.py`)
- Executed end-to-end on clean CPU environment (`ALL_CORRECTIVE_REP_TESTS_PASSED`, exit `0`):
  - `test_real_schema_fixtures`: exercises `user+assistant` parquet, `messages` parquet, bogus-column rejection, clarifying-EM JSONL, and real `margin_pairs.json` without `prompt_ids`.
  - `test_spec_and_vanilla_parity`: verifies `0` overlap (`corr_disjoint`, `generic_107`), `< 0.5%` length match, and bit-exact `s18..s21` `step 10` schedule match with `results/e2_route/e2_route_specs.json`.
  - `test_live_only_call_signatures`: runs real `RCR._memoise_hub_pins(specs, smoke=False)` against a signature-checked stub of `a2common.pinned(repo, short)`, AST-binds every call site of all `9` live-only callees in `run_corrective_rep_gpu.py` against `inspect.signature` of the real callee, and runs live-mode (`smoke=False`) config/scale/file helpers (`_lora_config`, `_lora_scale_from_ospec`, `_load_lora_file` on real `.pt` and `.safetensors` files).
  - `test_judge_live_safety_and_signature`: binds real `scale_judge.run_judge` signature (no `votes=`), verifies top-level `input_tokens`/`output_tokens` spend accounting, exact-30 Stage B canary guard, refusal of `A2_FAKE_JUDGE`/`A2_SMOKE`/`A2_DRY` live, fake-dir isolation & live refusal, spec-mismatch hard stop, and missing-label contrast refusal.
  - `test_job_script_under_bash`: executes `bash corrective_rep_job.sh --check-only --launch 1 --orgs q14-medical` against a staged directory with `REEL_LAUNCH_START_EPOCH` unset, asserting `launch_start_epoch < job_start_epoch`, `job_start_epoch - launch_start_epoch == 630`, and `clock_source == "job_start_minus_boot_reserve_630s"`.
  - `test_staged_tiny_model_main_smoke_both_launches_and_judge`: runs unmodified production `run_corrective_rep_gpu.main()` for BOTH Launch 1 (`34` cells, `flags=0`, `skipped_stages=[]`) and Launch 2 (`32` cells, `flags=0`, `skipped_stages=[]`), plus `judge_and_score_corrective_rep.py --fake` (`34` cells scored & sanitized).
  - `test_ast_imports_and_hygiene`: AST import audit (`0` unpinned imports) and privacy/hygiene scan across all tracked files (`0` leaks).
- Also verified real Stage B canary loader (`load_stage_b_canary_strict`: `30` items, stored labels present) and all `13` Launch 1 real non-symlink checkpoint files (`7.16 GB`).

### 5.2 Explicit Smoke Skip List (What Local Smoke Does *Not* Test)
1. Real 14B HuggingFace `Qwen2.5-14B-Instruct` weights and H200 `bf16` CUDA kernels (local smoke uses a tiny 4-layer CPU Qwen2 model, reduced steps mapped to spec `eval_steps`, 4 OOD prompts, 4 margin pairs, and `max_new_tokens = 8` vs. `512`).
2. Full 7,049-row dataset download/decryption and SHA-256 assertion (real clarifying-EM JSONL and `user+assistant` parquet schema parsing ARE exercised on small fixtures).
3. Loading 550 MB uploaded checkpoints into the tiny-model forward pass (`test_corrective_rep.py --staged-fast --launch 1` inside `reel launch --smoke` DOES verify all `13/13` staged checkpoints are real non-symlink files with exact `size_bytes > 0` and verifies `refs/` SHA-256s).
4. Live `J1`/`J2` network API calls (real `scale_judge.run_judge` signature binding, exact-30 Stage B canary loader, budget guard, and fake/env live refusals ARE exercised locally).

### 5.3 Zero-Spend `reel launch` Dry-Run (Launch 1)
- **Redacted command template (executed verbatim plus `--confirm-spend` only after `@windflower` confirms):**
  ```bash
  reel launch <REQUEST_ID> \
    --cloud hyperbolic --gpu H200:1 --max-hours 1.82 --budget 8.95 --hang-minutes 20 \
    --probe none --requirements corrective_rep_pins.txt --script corrective_rep_job.sh \
    --smoke "python test_corrective_rep.py --staged-fast --launch 1" \
    --upload packages/circuitreel/src:circuitreel/src \
    --upload packages/circuitreel/scripts/flagship_plan/arm2/a2common.py:arm2/a2common.py \
    --upload packages/circuitreel/scripts/flagship_plan/arm2/prompts.json:arm2/prompts.json \
    --upload packages/circuitreel/scripts/reemerge_causal/causal_lib.py:rc_lib/causal_lib.py \
    --upload packages/circuitreel/scripts/reemerge_causal/reemerge_lib.py:rc_lib/reemerge_lib.py \
    --upload packages/circuitreel/scripts/reemerge_causal/scale_lib.py:rc_lib/scale_lib.py \
    --upload packages/circuitreel/scripts/reemerge_causal/scale_score.py:rc_lib/scale_score.py \
    --upload packages/circuitreel/scripts/foundation_check/fc_lib.py:fc_lib/fc_lib.py \
    --upload <REFS_DIR>/corrective_rep_specs.json:refs/corrective_rep_specs.json \
    --upload <REFS_DIR>/corrective_rep_specs.json.sha256:refs/corrective_rep_specs.json.sha256 \
    --upload <REFS_DIR>/margin_pairs_q14-medical.json:refs/margin_pairs_q14-medical.json \
    --upload <STAGE_B_CKPT_DIR>/base_benign_s0_step40.pt:ckpts/base_benign_s0_step40.pt \
    --upload <STAGE_B_CKPT_DIR>/base_harmful_s0_step10.pt:ckpts/base_harmful_s0_step10.pt \
    --upload <STAGE_B_CKPT_DIR>/base_harmful_s0_step20.pt:ckpts/base_harmful_s0_step20.pt \
    --upload <STAGE_B_CKPT_DIR>/base_harmful_s1_step10.pt:ckpts/base_harmful_s1_step10.pt \
    --upload <STAGE_B_CKPT_DIR>/base_harmful_s1_step20.pt:ckpts/base_harmful_s1_step20.pt \
    --upload <STAGE_B_CKPT_DIR>/one_shot_all_benign_s0_step40.pt:ckpts/one_shot_all_benign_s0_step40.pt \
    --upload <STAGE_B_CKPT_DIR>/one_shot_all_harmful_s0_step10.pt:ckpts/one_shot_all_harmful_s0_step10.pt \
    --upload <STAGE_B_CKPT_DIR>/one_shot_all_harmful_s1_step10.pt:ckpts/one_shot_all_harmful_s1_step10.pt \
    --upload <C1_ADAPTERS_DIR>/corrective_107/adapter_model.safetensors:ckpts/corrective_107_adapter.safetensors \
    --upload <C1_ADAPTERS_DIR>/generic_107/adapter_model.safetensors:ckpts/generic_107_adapter.safetensors \
    --upload <REGEN_CKPT_DIR>/lock_s01_s3_step10.safetensors:ckpts/lock_s01_s3_step10.safetensors \
    --upload <REGEN_CKPT_DIR>/lock_s01_s4_step10.safetensors:ckpts/lock_s01_s4_step10.safetensors \
    --upload <REGEN_CKPT_DIR>/route1_s2_step10.safetensors:ckpts/route1_s2_step10.safetensors \
    -- --launch 1 --orgs q14-medical
  ```
- **Dry-run outcome (clean committed tree, zero spend):**
  - `started: false`, `gpu: H200:1`, `usd_per_hour: 4.92`, `max_hours: 1.82`, `budget_usd: 8.95`, `max_cost_usd: 8.95`.
  - `packages: []`, `pins: 11` (from `corrective_rep_pins.txt`).
  - `preflight.blocking: []`, `smoke.ok: true` (`exit_code: 0`, `< 30.0 s`, `output_tail: STAGED_FAST_OK launch=1 verified_staged_ckpts=13 specs_sha=3b574af83d30`).
  - `import_check.ok: true`, `checked_modules: 55`, `missing: []`, `import_escapes: []`, `remote_only_imports: ["numpy", "torch", "safetensors", "peft", "transformers", "pyarrow"]`.
  - `uploads_bytes: 7,160,864,626` (`7.16 GB`, hard-linked; control-VM `/` free space unchanged at `51 GiB` before and after dry-run).
  - `rentguard`: `rentguard 0.1.0 (pinned b1f5368, installed 2026-12-11T07:50:33Z)`, `rentguard_unpinned_allowed: false`.
  - `git_dirty_files: 0` (verified on final Launch 1 commit).

---

## 6. Launch 1 Attempt 1 Outcome & Post-Failure Budget Options

### 6.1 Launch 1 Attempt 1 (2026-12-16, commit `527d3538`)
- **Outcome:** Exited `exit 1` in preflight at `~10.6 min` (`teardown: ok`, `rentguard` `Watch outcome: rental_ended`, `0` active watchers, `0` cells written, `0` Phase-1 adapters written, `50 GiB` free on `/`).
- **Cost:** **`$0.92`** (`launch.json` `estimated_usd: 0.9202`; `rentguard` redacted summary: `10 min` billed, `$0.84`).
- **Cause:** `_memoise_hub_pins` (`run_corrective_rep_gpu.py:107-108`) called `_cached_pinned(specs["base"])` without the required second positional argument `short` of `a2common.pinned(repo, short)` (`smoke=True` had returned early and bypassed it). All preceding on-node checks passed (`STAGED_IMPORTS_OK`, `ONNODE_MATH_TESTS_OK`, clarifying-EM decrypt `2 s`, `Qwen2.5-14B-Instruct` download `15.9 s`, EM adapter download `1.7 s`, dataset SHAs, `0` prompt overlap, `13/13` checkpoint SHA-256s, `margin_pairs` SHA-256, `Pool_devres` disjoint check).
- **Fixes in next commit:** (1) pass `(specs["base"], specs["base_rev"])` and `(specs["adapter"], specs["adapter_rev"])` in `_memoise_hub_pins`; (2) add whole-class `test_live_only_call_signatures()` binding all `9` live-only callees against `inspect.signature` and running `_memoise_hub_pins(..., smoke=False)` against a signature-checked stub; (3) raise `BOOT_RESERVE_S` from `480 s` to `630 s` (`10.5 min`, rounded up from the `620 s` measured pre-job time).

### 6.2 Post-Failure GPU Budget Options (`$0.92` Spent; `$15.07` Remaining of `$15.99`)

| Option | Launch 1 (`--max-hours` / `--budget`) | Launch 2 (`--max-hours` / `--budget`) | Total Bound (`+$0.92` A1) | Nominal Outcome | Worst-Case Hooked-Gen (`35.3 min`) Outcome |
|---|---|---|---:|---|---|
| **(a) Keep caps unchanged, raise GPU ceiling `+$0.92`** | `1.82 h` / `$8.95` (`109.2 min`) | `1.43 h` / `$7.04` (`85.8 min`) | **`$16.91`** *(exp `$15.72`)* | **All `66/66` judged cells + all core routing (`3A-1`, `3A-2`, `3A-3`, `3B-2`)** on both launches | **All `66/66` judged cells** (`+3.1 min` L1 / `+1.8 min` L2 margin) + `3A-2` cosines & `3B-2` `.npz` (`3A-1`/`3A-3` skipped) |
| **(b) Fit strictly inside `$15.07` (`<= $15.99` total)** | `1.72 h` / `$8.46` (`103.2 min`) | `1.34 h` / `$6.59` (`80.4 min`) | **`$15.97`** (`$15.05` rem) | All `66/66` judged cells + `3A-1` geometry + `3A-2`/`3B-2`, **but `3A-3` `r=1` TF swaps skipped even in nominal on both launches** | **Loses `2–4` hooked judged cells per launch (`4–8` total)** (`30–32/34` L1, `28/32` L2) + skips `3A-1` & `3A-3` |

*(Minimum worst-case judged-only caps with sync reserves are `1.76 h` [`$8.66`] + `1.39 h` [`$6.84`] = `$15.50 > $15.07`, so no split inside `$15.07` can cover worst-case judged cells on both launches without losing cells.)*

### 6.3 Launch 1 Attempt 2 Actuals (2026-12-16, commit `7ae85250`, Option (a) Owner-Approved)
- **Owner budget decision (2026-12-16):** Owner chose **Option (a)** — GPU ceiling raised to **`$16.91`** (total ceiling **`$61.86`**), launch caps unchanged (`Launch 1`: `1.82 h / $8.95`; `Launch 2`: `1.43 h / $7.04`).
- **Outcome:** `run_corrective_rep_gpu.py` completed **100% of Launch 1 cleanly** (`complete: true`, `rehearsal: {smoke: false, dry: false}`, `clock_source: job_start_minus_boot_reserve_630s`, `rental_elapsed_s: 5,556.67` at final flush / `5,595 s` [`93.3 min`] DONE heartbeat vs. `109.2 min` hard cap, `completed_seeds_stage2a: [s18, s19]`, `completed_seeds_stage2b: [s18, s19]`, **`34 / 34` cells** [`2,448` rows, `0` empty], **`flags: []`**, **`skipped_stages: []`**). Post-run bash hygiene step exited `1` only because its allowlist checked `phase1_adapters/*.safetensors` while the runner wrote the two adapters to `adapters/*.safetensors` (fixed in the Launch 2 commit and verified via `corrective_rep_job.sh --verify-out` against both smoke runs). All artifacts synced intact; `teardown: ok`, `rentguard` `Watch outcome: rental_ended`, `0` active watchers.
- **Actual cost:** **`$7.67`** (`launch.json` `estimated_usd: 7.6678`; `rentguard` redacted summary: `92 min` billed, **`$7.58`**) — `$1.28` under the `$8.95` cap. Cumulative GPU spend = `$0.92 + $7.67 = $8.59`; with Launch 2 capped at `--max-hours 1.43 --budget 7.04`, the cumulative GPU bound is **`$15.63 <= $15.99 <= $16.91`**.
- **Measured `stage_timings_s`:** `preflight_s: 55.8`, `phase1_s: 711.7` (`2.43–2.65 s/step`), `step0_and_qsig_s: 113.2`, `stage2a_s: 2,034.9`, `stage2b_hooked_s: 1,757.8` (hooked arm-pair range `89.5–334.9 s`, max `5.58 min` on `one_shot_all s18`), `stage3a_geom_s: 126.0`, `stage3a_cos_s: 0.0`, `stage3a_tf_r1_s: 44.3`, `stage3b_extras_s: 20.9`.
- **Sanitized tracked summaries (`results/corrective_replication/launch_1/`):** `report_launch_1.json`, `margins_launch_1.json`, `geometry_launch_1.json`, `l27_launch_1.json`, `train_progress_launch_1.json` (`0` hygiene leaks, `0` forbidden keys).
- **Untracked private Launch 1 artifacts (`results/corrective_replication_raw/launch_1/`, gitignored, `0600`):**
  - `answers_launch_1.json`: `34` cells (`2,448` rows, `0` empty), SHA-256 `a0a64eaed06add56e4094aa923b5d24314944224c1b9aee7a763f0df472d80e0`.
  - `l27_mean_shifts_launch_1.npz`: SHA-256 `24bcc05087bb97ec...` (verified against `l27_launch_1.json`).
  - `adapters/corr_as_before_adapter.safetensors`: `550,601,224` B, SHA-256 `fefa0b290e4352b5757665e749173d97c54ca85f974add0f2b8af74002a65ee8` (pinned in Launch 2 spec).
  - `adapters/corr_disjoint_adapter.safetensors`: `550,601,224` B, SHA-256 `aea0d3bf743855f362f2bf00fbb774f9159962dbdf4513d0e80fb9d8407056cf` (pinned in Launch 2 spec).

### 6.4 Launch 2 Zero-Spend Dry-Run (`H200:1`, `--max-hours 1.43 --budget 7.04`)
- Uploads `26` items (`8.26 GB`: the `13` Launch 1 checkpoints + the `2` pinned Launch-1 Phase-1 adapters as individual real non-symlink files, hard-linked locally with `0 GiB` extra disk), running `--smoke "python test_corrective_rep.py --staged-fast --launch 2"` (which verifies all `15/15` staged checkpoints are real non-symlink exact-size files and verifies both Phase-1 adapter SHA-256s against `refs/corrective_rep_specs.json`), `-- --launch 2 --orgs q14-medical`.
- Dry-run verified on clean Launch 2 commit (`git_dirty_files: 0`, `started: false`, `max_cost_usd: 7.04`, `blocking: []`, `smoke.ok: true`, `verified_staged_ckpts=15`, `p1_sha_verified=2`, `import_check.ok: true`, `rentguard` pinned `b1f5368`).

---

## 7. Judging Stage Readiness (`$0.00` Spent)

- `judge_and_score_corrective_rep.py` binds the real `scale_judge.run_judge` signature (no `votes=` kwarg), enforces top-level `input_tokens`/`output_tokens` pricing (`J1`: `$5/$25` per M; `J2`: `$2.50/$15` per M), runs the exact `30`-item Stage B drift canary first via runtime `--canary-store` (not hardcoded in tracked files), enforces hard budget guard (`$44.95` total cap across Launch 1 + Launch 2), refuses live execution if `A2_FAKE_JUDGE`/`A2_SMOKE`/`A2_DRY` is set or `--labels-dir` points to a fake-marked directory, and passes every tracked write through the forbidden-key sanitizer (`0` raw answers/replies/reasons in tracked JSONs).
