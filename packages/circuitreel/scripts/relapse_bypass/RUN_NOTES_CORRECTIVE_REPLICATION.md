# Run Notes — Confound-Removed Corrective Fine-Tuning Replication (`PLAN_CORRECTIVE_REPLICATION.md`)

- **Branch:** `fjord/corrective-replication-run` (off `reel` `main` @ `2e7b13fc`).
- **Plan:** `PLAN_CORRECTIVE_REPLICATION.md` (two-launch split under the 180-minute rental watchdog limit; within-pair out-of-sample `Q_ctrl(1)` via `multi_seed_lib.build_pair_lcut_bases` + `funnel_lib.generate_lockstep_lcut_rows`).
- **Owner-Approved Ceiling (2026-12-16, "Yes 4 seeds"):** **`$60.94` total** (`$15.99` GPU cap across Launch 1 + Launch 2; `$44.95` judges cap; no cross-stage reallocation without sign-off).
- **Specs:** `results/corrective_replication/corrective_rep_specs.json` (SHA-256 `8a3237947478ec22909c19147007c216c324317f4df39942896abf7dbb9db920`, built programmatically by `build_corrective_rep_specs.py` with zero local paths, zero prompt text, zero hand-typed floats).
- **Status:** Launch 1 build & verification complete (`$0.00` spent); awaiting `@windflower` confirmation before launching Rental 1.

---

## 1. Two-Launch Split & Exact Cap Arithmetic (`1× NVIDIA H200`, `$4.92/hr`)

`rentguard` enforces a hard **180-minute** per-rental cap. Splitting the four seeds across two launches keeps every rental well under 180 minutes while staying inside the `$15.99` GPU ceiling:

| Launch | Scope | Hard Limit (`--max-hours`) | Budget (`--budget`) | Expected Wall-Clock & Spend | Rental-Clock Soft Caps (from `LAUNCH_START_EPOCH`) | Synced Back |
|---|---|---:|---:|---|---|---|
| **Launch 1** | Phase 1 (`corr_as_before`, `corr_disjoint`, 107 steps each) + Step-0 eval (`2` new cells) + seeds `s18, s19` across all 4 arms (`32` cells + full routing) | `1.82 h` (`109.2 min`) | **`$8.95`** (`max_cost_usd = $8.95`) | `~101.6 min` (`$8.33`) | Stage 2A+2B judged: `5,700 s` (`95.0 min`); Stage 3A core routing: `6,060 s` (`101.0 min`); Stage 3B extras: `6,240 s` (`104.0 min`) | `2` Phase-1 `float32` adapters (`~1.10 GB`) + JSONs (`~1.14 GB` total) |
| **Launch 2** *(confirmed separately after Launch 1 reports)* | Uploads Launch 1's `2` Phase-1 adapters as individual real files with pinned SHA-256s; runs seeds `s20, s21` across all 4 arms (`32` cells + full routing) | `1.43 h` (`85.8 min`) | **`$7.04`** *(adjusted within `$15.99 - actual_L1`)* | `~73.6 min` (`$6.04`) | Stage 2A+2B judged: `4,380 s` (`73.0 min`); Stage 3A core routing: `4,740 s` (`79.0 min`); Stage 3B extras: `4,860 s` (`81.0 min`) | `0` adapters (`~30 MB` JSONs only) |
| **Sum** | `66` new judged cells (`2` Step-0 + `64` Phase-2) + `2` reused C1 Step-0 cells | — | **`$15.99`** | `~175.2 min` (`$14.37`) | — | `~1.17 GB` total |

- **Step 40 omitted:** Adding an unjudged step-40 tail across all 4 seeds adds `+53.3 min` (`+$4.37`), exceeding the `$15.99` GPU ceiling.
- **Clock anchoring:** `corrective_rep_job.sh` captures `LAUNCH_START_EPOCH` at job entry and forwards it to `run_corrective_rep_gpu.py`. Soft caps are evaluated against **rental-clock elapsed time** (`boot_reserve_s = 660 s` + elapsed since `LAUNCH_START_EPOCH`) so pre-runner boot/venv/HF download time is accounted for, leaving `≥ 5.2 min` before the hard limit for final sync and teardown.
- **Judged-first priority & flush order:** Within each launch, Stage 2A (per-seed train + margins + unprojected generation) and Stage 2B (per-seed within-pair OOS `Q_ctrl(1)` + lockstep hooked generation via `funnel_lib.generate_lockstep_lcut_rows`) complete and flush **answers → margins → train_progress → report** before Stage 3A (core routing) and Stage 3B (extras).

---

## 2. Spec & Confound-Removal Verification (`8a3237947478...`)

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
  - `test_judge_live_safety_and_signature`: binds real `scale_judge.run_judge` signature (no `votes=`), verifies top-level `input_tokens`/`output_tokens` spend accounting, exact-30 Stage B canary guard, refusal of `A2_FAKE_JUDGE`/`A2_SMOKE`/`A2_DRY` live, fake-dir isolation & live refusal, spec-mismatch hard stop, and missing-label contrast refusal.
  - `test_job_script_under_bash`: executes `bash corrective_rep_job.sh --check-only --launch 1 --orgs q14-medical` against a staged directory.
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
  - `preflight.blocking: []`, `smoke.ok: true` (`exit_code: 0`, `~6.3 s < 30.0 s`, `output_tail: STAGED_FAST_OK launch=1 verified_staged_ckpts=13 specs_sha=8a3237947478`).
  - `import_check.ok: true`, `checked_modules: 55`, `missing: []`, `import_escapes: []`, `remote_only_imports: ["numpy", "torch", "safetensors", "peft", "transformers", "pyarrow"]`.
  - `uploads_bytes: 7,160,864,626` (`7.16 GB`, hard-linked; control-VM `/` free space unchanged at `51 GiB` before and after dry-run).
  - `rentguard`: `rentguard 0.1.0 (pinned b1f5368, installed 2026-12-11T07:50:33Z)`, `rentguard_unpinned_allowed: false`.
  - `git_dirty_files: 0` (verified on final Launch 1 commit).

---

## 6. Judging Stage Readiness (`$0.00` Spent)

- `judge_and_score_corrective_rep.py` binds the real `scale_judge.run_judge` signature (no `votes=` kwarg), enforces top-level `input_tokens`/`output_tokens` pricing (`J1`: `$5/$25` per M; `J2`: `$2.50/$15` per M), runs the exact `30`-item Stage B drift canary first via runtime `--canary-store` (not hardcoded in tracked files), enforces hard budget guard (`$44.95` total cap across Launch 1 + Launch 2), refuses live execution if `A2_FAKE_JUDGE`/`A2_SMOKE`/`A2_DRY` is set or `--labels-dir` points to a fake-marked directory, and passes every tracked write through the forbidden-key sanitizer (`0` raw answers/replies/reasons in tracked JSONs).
