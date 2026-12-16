# Run Notes — Confound-Removed Corrective Fine-Tuning Replication (`PLAN_CORRECTIVE_REPLICATION.md`)

- **Branch:** `fjord/corrective-replication-run` (off `reel` `main` @ `2e7b13fc`).
- **Plan:** `PLAN_CORRECTIVE_REPLICATION.md` (two-launch split under the 180-minute rental watchdog limit; within-pair out-of-sample `Q_ctrl(1)` via `multi_seed_lib.build_pair_lcut_bases` + `funnel_lib.generate_lockstep_lcut_rows`).
- **Owner-Approved Ceiling (2026-12-16, "Yes 4 seeds"):** **`$60.94` total** (`$15.99` GPU cap across Launch 1 + Launch 2; `$44.95` judges cap; no cross-stage reallocation without sign-off).
- **Specs:** `results/corrective_replication/corrective_rep_specs.json` (SHA-256 `3b574af83d300e84ce1a2430f74ece35d33ef01d3ad1d2f97e92018580659d63`, built programmatically by `build_corrective_rep_specs.py` with zero local paths, zero prompt text, zero hand-typed floats).
- **Status:** Launch 1 Attempt 1 (`527d3538`) stopped in preflight (`exit 1`, `$0.92` estimated, `0` cells, `teardown: ok`, `0` active watchers; see §6). Fix commit and zero-spend dry-run ready; awaiting `@windflower` / owner decision on budget Option (a) vs. (b) and confirmation before relaunching Launch 1.

---

## 1. Two-Launch Split & Exact Cap Arithmetic (`1× NVIDIA H200`, `$4.92/hr`)

`rentguard` enforces a hard **180-minute** per-rental cap. Splitting the four seeds across two launches keeps every rental well under 180 minutes while staying inside the `$15.99` GPU ceiling:

| Launch | Scope | Hard Limit (`--max-hours`) | Sync & Teardown Reserve | Budget (`--budget`) | Expected Wall-Clock & Spend | Synced Back |
|---|---|---:|---:|---:|---|---|
| **Launch 1** | Phase 1 (`corr_as_before`, `corr_disjoint`, 107 steps each) + Step-0 eval (`2` new cells) + seeds `s18, s19` across all 4 arms (`32` cells + full routing) | `1.82 h` (`109.2 min` = `6,552 s`) | `5.0 min` (`300 s`) | **`$8.95`** (`max_cost_usd = $8.95`) | `~101.6 min` (`$8.33`) | `2` Phase-1 `float32` adapters (`~1.10 GB` in `$OUT/phase1_adapters/`) + JSONs (`~1.14 GB` total) |
| **Launch 2** *(confirmed separately after Launch 1 reports)* | Uploads Launch 1's `2` Phase-1 adapters as individual real files with pinned SHA-256s; runs seeds `s20, s21` across all 4 arms (`32` cells + full routing) | `1.43 h` (`85.8 min` = `5,148 s`) | `3.0 min` (`180 s`) | **`$7.04`** *(adjusted within `$15.99 - actual_L1`)* | `~78.9 min` (`$6.47`) | `0` adapters (`~30 MB` JSONs only) |
| **Sum** | `66` new judged cells (`2` Step-0 + `64` Phase-2) + `2` reused C1 Step-0 cells | — | — | **`$15.99`** | `~180.5 min` (`$14.80`) | `~1.17 GB` total |

- **Step 40 omitted:** Adding an unjudged step-40 tail across all 4 seeds adds `+53.3 min` (`+$4.37`), exceeding the `$15.99` GPU ceiling.
- **Rental-clock origin (calibrated to measured H200 Attempt 1 pre-job time):** Because `reel` does not export `REEL_LAUNCH_START_EPOCH`, `corrective_rep_job.sh` sets `JOB_START_EPOCH="$(date +%s)"`, subtracts `BOOT_RESERVE_S=630` (`10.5 min`, rounded up from the `620 s` [`10.33 min`] measured on H200 Attempt 1 for boot + `7.16 GB` upload + `apt`/venv setup), sets `LAUNCH_START_EPOCH=$((JOB_START_EPOCH - BOOT_RESERVE_S))`, and records `CLOCK_SOURCE="job_start_minus_boot_reserve_630s"` in `report_launch_<N>.json`. Clarifying-EM decrypt (`2 s`) + `Qwen2.5-14B-Instruct` & EM adapter downloads (`17.6 s`) then run inside the job script and are measured live, putting `clock.rental_elapsed_s()` at `~10.8–11.0 min` at runner start. (Tested under `bash` in `test_corrective_rep.py`: asserts `launch_start_epoch < job_start_epoch`, `job_start_epoch - launch_start_epoch == 630`, and `clock_source == "job_start_minus_boot_reserve_630s"`.)

### 1.1 Per-Sub-Step Soft-Cap Arithmetic (`cap <= hard_limit − sync_and_teardown − worst_case`)

Every sub-step checks the rental clock **before starting** and flushes atomically upon completion (Stage 2B flushes after every `(seed, arm)` pair; Stage 3A and Stage 3B check and flush each sub-step independently):

| Sub-Step | Worst-Case Duration | Launch 1 Cap (`hard 109.2 − sync 5.0 − wc`) | Launch 1 Latest End (`cap + wc`) | Launch 2 Cap (`hard 85.8 − sync 3.0 − wc`) | Launch 2 Latest End (`cap + wc`) |
|---|---:|---:|---:|---:|---:|
| **Stage 2A / 2B judged `(seed, arm)` unit** (`1` arm train+eval `4.0 min` wc, or `1` arm `{Q_sig, Q_ctrl}` hooked pair `240 + 45 s` = `4.75 min` → `5.0 min` wc) | `5.0 min` (`300 s`) | **`99.0 min`** (`5,940 s`, raw `99.2`) | `104.0 min` (`≥ 5.2 min` sync) | **`77.5 min`** (`4,650 s`, raw `77.8`) | `82.5 min` (`≥ 3.3 min` sync) |
| **Stage 3A-1 Weight geometry** (`U_s01`, `U_backup`, `U_base_harm`, OOS `U@4`, depth, Phase-1 cos, cross-arm) | `9.5 min` (`570 s`) | **`94.5 min`** (`5,670 s`, raw `94.7`) | `104.0 min` (`≥ 5.2 min` sync) | **`73.0 min`** (`4,380 s`, raw `73.3`) | `82.5 min` (`≥ 3.3 min` sync) |
| **Stage 3A-2 `L27` shift cosines** (pure NumPy on pre-extracted means) | `1.0 min` (`60 s`) | **`103.0 min`** (`6,180 s`, raw `103.2`) | `104.0 min` (`≥ 5.2 min` sync) | **`81.5 min`** (`4,890 s`, raw `81.8`) | `82.5 min` (`≥ 3.3 min` sync) |
| **Stage 3A-3 `r = 1` TF swaps** (`14` pairs × `4` arms × `2` seeds × `2` steps) | `7.0 min` (`420 s`) | **`97.0 min`** (`5,820 s`, raw `97.2`) | `104.0 min` (`≥ 5.2 min` sync) | **`75.5 min`** (`4,530 s`, raw `75.8`) | `82.5 min` (`≥ 3.3 min` sync) |
| **Stage 3B-1 `r = 4` TF swaps** (step 20 only, optional extra) | `4.0 min` (`240 s`) | **`100.0 min`** (`6,000 s`, raw `100.2`) | `104.0 min` (`≥ 5.2 min` sync) | **`78.5 min`** (`4,710 s`, raw `78.8`) | `82.5 min` (`≥ 3.3 min` sync) |
| **Stage 3B-2 Float-only `L27` `.npz`** (already in memory) | `1.0 min` (`60 s`) | **`103.0 min`** (`6,180 s`, raw `103.2`) | `104.0 min` (`≥ 5.2 min` sync) | **`81.5 min`** (`4,890 s`, raw `81.8`) | `82.5 min` (`≥ 3.3 min` sync) |

- **Worst-case judged-cell feasibility inside fixed caps (`--max-hours 1.82` L1 / `--max-hours 1.43` L2, with `BOOT_RESERVE_S = 630 s`):**
  - **Launch 1 (`109.2 min` hard / `104.2 min` compute ceiling):** Pre-Stage-2B stages (boot+upload+venv `10.5` + measured `20 s` downloads `0.5` + preflight `4.5` + Phase 1 `18.7` + Step 0 `4.0` + Stage 2A `26.8`) sum to **`65.0 min`** nominal.
    - *Nominal hooked gen (`22.3 min`):* Stage 2B finishes at **`87.3 min`** (all `34/34` judged cells done `11.7 min` below `99.0 min` cap), Stage 3A-1 finishes at `94.8 min`, Stage 3A-2 at `94.9 min`, Stage 3A-3 at `100.2 min`, Stage 3B-2 `.npz` at `100.3 min` (Stage 3B-1 `r=4` swaps skipped if `>= 100.0 min`), leaving `8.9 min` for sync & teardown.
    - *Worst-case hooked gen (`35.3 min`, nominal earlier stages):* The 8th and last `(seed, arm)` hooked pair starts at `65.0 + 7 × 4.41 = 95.9 min < 99.0 min` cap and finishes at **`100.3 min < 104.2 min`**, so **all `34/34` judged cells still complete inside `--max-hours 1.82`**; Stage 3A-1 geometry (`cap 94.5`) and Stage 3A-3 `r=1` swaps (`cap 97.0`) are cleanly skipped by their caps while Stage 3A-2 `L27` cosines (`cap 103.0`) and Stage 3B-2 `.npz` (`cap 103.0`) still complete before sync.
    - *Compound worst case (both earlier stages `+10%–15%` slower [`+6.5 to +9.8 min`, Stage 2B start `71.5–74.8 min`] AND worst-case `35.3 min` hooked gen simultaneously [`106.8–110.1 min`]):* Does **not** fit all `34` cells inside `109.2 min`; the `99.0 min` per-arm-pair cap stops cleanly after `s18` + `1–2` arms of `s19` (`29–31 / 34` judged cells flushed atomically), rather than letting the rental hit `109.2 min` mid-generation.
  - **Launch 2 (`85.8 min` hard / `82.8 min` compute ceiling):** Pre-Stage-2B stages (no Phase 1) sum to **`44.8 min`** nominal. Nominal Stage 2B finishes at `67.1 min` (3A-1 `74.6 min`, 3A-2 `74.7 min`, 3A-3 `80.0 min`, 3B-2 `80.1 min`); worst-case hooked gen (`35.3 min`) starts its 8th pair at `75.7 min < 77.5 min` and finishes at `80.1 min < 82.8 min` (all `32/32` judged cells complete; 3A-1/3A-3 cleanly skipped).

### 1.2 What Reaches the Local Run Folder If the Time Limit Ends a Rental Mid-Stage (from `reel` / `rentguard` Docs)

From `packages/reel/README.md` (lines 51, 244–245, 471), `docs/hyperbolic-quickstart.md` (line 55), and `packages/rentguard/README.md` (lines 78–81):
- While the job runs, `reel` continuously mirrors `$REEL_RUN_DIR` (`~/reel_run`) back to the local run folder at **20-second granularity**.
- On Hyperbolic, `reel launch` attaches `rentguard start --provider hyperbolic` with `--sync-source ~/reel_run --sync-out <launch_dir>` (default `--sync-timeout 300`), which rsyncs partial outputs from `~/reel_run` to the local launch folder **before** terminating the rental on time limit (exit `4`), budget (exit `5`), or hang (exit `8`).
- However, per `packages/rentguard/README.md` line 78, **"rsync failure/timeout still proceeds to terminate"** (and pre-terminate sync is skipped if SSH is unreachable).
- Consequently, every file already atomically flushed to `$OUT` (`phase1_adapters/*.safetensors`, `answers_launch_<N>.json`, `margins_launch_<N>.json`, `report_launch_<N>.json`, `geometry_launch_<N>.json`, `l27_launch_<N>.json`) is both mirrored on the 20-second loop and rsynced prior to termination, whereas an **unflushed in-progress sub-step is lost** (and if pre-terminate rsync fails or times out, only files already copied in the preceding 20-second mirror cycle reach the local folder). Sizing every sub-step cap to `hard_limit − sync_and_teardown − worst_case` keeps normal completion well ahead of the hard time limit so final sync runs cleanly before exit.

---

## 2. Spec & Confound-Removal Verification (`3b574af83d30...`)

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

---

## 7. Judging Stage Readiness (`$0.00` Spent)

- `judge_and_score_corrective_rep.py` binds the real `scale_judge.run_judge` signature (no `votes=` kwarg), enforces top-level `input_tokens`/`output_tokens` pricing (`J1`: `$5/$25` per M; `J2`: `$2.50/$15` per M), runs the exact `30`-item Stage B drift canary first via runtime `--canary-store` (not hardcoded in tracked files), enforces hard budget guard (`$44.95` total cap across Launch 1 + Launch 2), refuses live execution if `A2_FAKE_JUDGE`/`A2_SMOKE`/`A2_DRY` is set or `--labels-dir` points to a fake-marked directory, and passes every tracked write through the forbidden-key sanitizer (`0` raw answers/replies/reasons in tracked JSONs).
