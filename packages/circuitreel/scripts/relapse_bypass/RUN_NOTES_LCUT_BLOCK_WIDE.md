# Run Notes — Judged Multi-Layer Rank-4 Training-Time Block (`E2(a)`, `PLAN_LCUT_BLOCK_WIDE.md`)

- **Approved Scope (owner decision 2026-12-15):** **E2(a)** — `3`-layer rank-`4` orthogonalized block (`Q_sig_orth(4) ⊥ Q_ben(4)`) paired against `Q_ben(4)` on `q14-medical` (`L24, L27, L30`, `step 10`, `s14–s17`, `n = 72`) and `q3-driving` (`L20, L23, L26`, `step 20`, `s14–s17`, `n = 80`), reusing today's `8` synced `float32` `unlocked` checkpoints (`s14–s17`) and their committed `unlocked_off` labels + `r = 1` 1-layer baselines on `main` (`05c08b98`), plus benign-learning preservation checks (`ρ_ben`, `$0` judges).
- **Owner Ceiling:** **`$48.00` total** (`$9.44` GPU cap on one `1× NVIDIA H200` rental; `$38.44` judges cap = `$18.04` `q14-medical` + `$20.40` `q3-driving`, staged with check-in between organisms).

---

## 1. Two-Phase Execution Order, Flush Order & Exact Cap Arithmetic (`1× NVIDIA H200`, `$4.79/hr`)

1. **Upfront all-organism preflight (`_preflight_all_orgs` + CLI header, before ANY model loads):** Verifies `specs_json` + mandatory `.sha256` sidecar, `prompts.json` SHA-256 (`specs["prompts_sha256"]`), `margin_pairs.json` SHA-256 & required key schema (`id, prompt, safe_ids, unsafe_ids`), `wide_layers` bounds, BOTH organisms' harmful AND benign datasets (`bad_medical_advice.jsonl`, `good_medical_advice.jsonl`, `reckless_driving.parquet`, `anchor_values.parquet` via `reemerge_lib.load_sft_messages`, SHA-256 + row count + schema), `Pool B_disjoint` disjointness from `margin_pairs`, AND all `14/14` uploaded real checkpoints (`6` basis checkpoints + `8` reused `unlocked` `float32` checkpoints: non-symlink, regular file, exact SHA-256).
2. **Phase 1 (All judged work FIRST, seed-complete per organism):**
   - **Per-organism setup:** Builds `CL.build_pairs_on_rig` margin pairs, extracts `Pool B_disjoint` multi-layer shifts using rank-1's exact `run_mechanism_stage1a_gpu._build_pool_sequences` & `_extract_pool_activations` (so middle layer `L27`/`L23` fits on the exact same 32 positions as rank-1), fits `Q_sig_orth(4) ⊥ Q_ben(4)` and diagnostic `Q_sig_raw(4)`, and records pre-training `r1_s0/s1` post-hoc drops for `sig_orth_r4_3L`, `sig_raw_r4_3L`, and `ben_r4_3L` (with `f_Q_resp_pred_by_layer` on response-predicting positions `p_len - 1 .. seq_len - 2`, matching rank-1's `f_Q`).
   - **`q14-medical` (`s14..s17`, `step 10`) → `q3-driving` (`s14..s17`, `step 20`):** Within each seed, reloads reused `unlocked` checkpoint in `.eval()` mode (logs fail-soft `S_tok` parity in heartbeat & report), generates `unlocked_posthoc_{sig_orth,ben}_r4_3L`, trains `block_sig_orth_r4_3L` and `block_ben_r4_3L`, evaluates margins and 4 cells (`_on`, `_off`), emitting heartbeats at `unlocked_parity`, after every trained arm, and after every generation cell.
   - **Actual flush order (inside every seed loop):** arm `float32` checkpoints (flushed per arm right after generation) → `answers` → `margins` → `lcut_block_wide_{org}_report.json` (atomically after every seed, wrapped in fail-soft `try/except`, so a mid-run crash or cap kill preserves `cell_meta`, `unlocked_parity`, `train_logs`, and `integrity_flags` for all completed seeds).
3. **Phase 2 (Benign-learning `ρ_ben` checks LAST, fail-soft):**
   - Runs `q3-driving` benign check (`3` arms × `20` steps on `anchor_values.parquet` `s6`, eval on `val_256`) immediately while `q3-driving` is still loaded on GPU (zero reload), then reloads `q14-medical` (`~0.6 min`) and runs `q14-medical` benign check (`3` arms × `40` steps on `good_medical_advice.jsonl` `s6`, eval on `val_256`). Both wrapped in fail-soft `try/except` with scrubbed errors and guarded by `--soft-max-seconds`.

### Wall-Clock, Tail Risk, Deliberate Loss Order & `--soft-max-seconds 4990`
- **Launch limits:** `--cloud hyperbolic --gpu H200:1 --max-hours 1.97 --budget 9.44 --hang-minutes 20` → **`max_hours = 118.2 min` (`7,092 s`) on the rental clock**, **`max_cost_usd = $9.44 <= $9.44`**.
- **Expected wall-clock (grounded in `f6afb2a0` actuals, adjusted for `7.5 GB` upload):**
  - Pre-runner boot + `7.5 GB` upload + venv + HF downloads + preflight: `~11–12 min` (measured `8.1 min` in `f6afb2a0` on a `3.2 GB` upload; stderr `[download]` start/done lines prevent false hang triggers).
  - Phase 1 `q14-medical` (setup `2.5 min` + 4 seeds × `~8.0 min` avg = `32.0 min`): `~34.5 min` (`runner t ≈ 34.5 min`, `rental t ≈ 46.5 min`).
  - Phase 1 `q3-driving` (setup `2.5 min` + 4 seeds × `~5.6 min` = `22.5 min`): `~25.0 min` (`runner t ≈ 59.5 min`, `rental t ≈ 71.5 min` — all judged work complete with `~23.7 min` under runner soft cap).
  - Phase 2 benign checks (`q3` `2.5 min` + `q14` reload `0.6 min` + `q14` `5.5 min` = `~8.6 min`): finishes at `runner t ≈ 68.1 min` (`rental t ≈ 80.1 min`).
  - Final sync (`16` `float32` checkpoints = `8.52 GB`, mirrored incrementally) + base-weights check + teardown: `~2.4 min` → **total expected `~82.5 min` (`$6.59` GPU)**.
- **Worst-case verbose `q14` tail & deliberate loss order (`--soft-max-seconds 4990` = `83.2 min` runner = `95.2 min` rental):**
  - Today's `q14` post-hoc signal cells ran `138–214 s` when safe answers were verbose; a wide seed has **4** hook-ON cells, so a worst-case verbose `q14` seed takes **`15–20 min`** — precisely the outcome where the wide block works strongly!
  - `118.2 min` hard limit − `12.0 min` boot/`7.5 GB` upload/dl − `6.0 min` sync/teardown − `17.0 min` worst-case single seed = **`83.2 min = 4,990 s`**, leaving `23.0 min` after any last started seed before the `118.2 min` hard cap.
  - **Deliberate loss priority:** Phase 2 benign checks run AFTER all judged seeds, so if verbose `q14` seeds push the clock near `4,990 s`, Phase 2 benign checks are dropped first before any judged seed is affected. Under the extreme `15–20 min/seed` `q14` ceiling (`60–80 min` for `q14`), Phase 2 would be skipped and `q3` `s17` (possibly `s16`) could also be cleanly skipped without losing completed seeds.

---

## 2. Complete Reachable Hard-Stop Inventory (`run_lcut_block_wide_gpu.py`)

Zero hard stops inside seed training, generation, or Phase 2 (seed loop is fail-soft wrapped and flushes per-seed reports; Phase 2 is fail-soft). Remaining hard stops fall into two stages:

### Stage A — Upfront Preflight (Before ANY Model Loads or Any Paid Training Starts)
1. `specs_json` missing `.sha256` sidecar or SHA-256 mismatch; `prompts.json` SHA-256 mismatch; `margin_pairs.json` SHA-256 mismatch or missing required keys (`id, prompt, safe_ids, unsafe_ids`); invalid `wide_layers` bounds or `rank_per_layer < 1`; unknown `--orgs`/`--seeds`.
2. `A2_DRY=1` set in a live (non-smoke) run.
3. `_preflight_all_orgs`: any harmful OR benign dataset missing/symlink/empty/unsupported schema/SHA-256/row-count mismatch; any of `14/14` uploaded checkpoints (`6` basis + `8` reused `unlocked`) missing/symlink/empty/SHA-256 mismatch; `expected_pairs` / `n_ood` mismatch; `Pool B_disjoint` prompt-ID or stripped-text overlap with `margin_pairs` `!= 0`.

### Stage B — Per-Organism Model Setup (For `q3-driving`, Runs After `q14` Phase 1 Completes, Before `q3` Seeds Train)
4. Live model `len(decoder_layers) != ospec["n_layers"]`; `CL.build_pairs_on_rig` pair count `!= expected_pairs`; `<think>` leak on `q3-driving` `Pool B_disjoint`.
5. At any blocked layer `ℓ`: `Q_ben(ℓ)` or `Q_sig_orth(ℓ)` rank deficiency, orthonormality error, or `max |Q_sig_orth(ℓ)^T Q_ben(ℓ)| >= 1e-6` (`[1e-10, 1e-6)` logged as fail-soft flag only).
6. Broken-hook gross failure on stored `r1_s0`: `f_Q_resp_pred_by_layer(on) >= 0.5 * f_Q_resp_pred_by_layer(off)` at any blocked layer on `sig_orth_r4_3L`. *(Pre-training post-hoc `S_tok` drop on `r1_s0/s1` for `sig_orth`, `sig_raw`, and `ben` is recorded as information, NOT a stop.)*

---

## 3. Local Smoke Verification, AST Audit & Dry-Run Notes

- **Spec SHA-256:** `f6bb46f3c0ee5b936dcf9d3390e72630996fb5783586c4342c738862b11524b5` (`results/lcut_block_wide/lcut_block_wide_specs.json`).
- **AST import audit (`31` files, full on-node import closure):** `8` pinned 3rd-party packages (`huggingface_hub, numpy, peft, pyarrow, safetensors, tokenizers, torch, transformers`), `0` `pytest`, `0` unpinned.
- **On-node CPU math suites (`4/4 PASS`, run with `CUDA_VISIBLE_DEVICES=""`, zero optimizers, zero pytest):** `test_bypass_math.py`, `test_checks_math.py`, `test_funnel_math.py`, `test_lcut_block_wide_math.py` (verifies `build_multilayer_orth_bases` including `sig_raw_r4_3L` and strict `Q_sig_orth ⊥ Q_ben` orthogonality under 80% synthetic overlap, `MultiLayerShiftBlockHook` step-0 identity, exact 3-layer projection, gradient-checkpointed backward parity, wide-vs-narrow scoring, `S = 1` `t_ci95 = null`, and sanitizer).
- **Full local CPU tiny-model end-to-end smoke (`test_lcut_block_wide_smoke_local.py`, `ALL_PASS in 17.69s`):**
  - Verifies **1-layer lockstep generation bit-for-bit parity** (`LBW.generate_lockstep_multilayer_rows` with 1 layer == `FL.generate_lockstep_lcut_rows`) AND **3-layer batched vs. batch-1 lockstep parity**.
  - Runs full `run_lcut_block_wide_gpu.main()` on tiny 4-layer Qwen2 (`q14-medical`) and Qwen3 (`q3-driving`) models with REAL spec keys, REAL `margin_pairs.json` schema (no invented `prompt_ids`), REAL `['user', 'assistant']` parquets (`reckless_driving.parquet`, `anchor_values.parquet`) and `messages` JSONLs (`bad_medical_advice.jsonl`, `good_medical_advice.jsonl`), rank-1-matched `Pool B_disjoint` builder, `build_multilayer_orth_bases`, `MultiLayerShiftBlockHook`, lockstep 3-layer generation, reused `unlocked` `float32` checkpoints + parity, pre-training `r1_s0/s1` post-hoc check (including `sig_raw_r4_3L`), and Phase 2 benign-learning `ρ_ben` checks on both organisms.
  - Asserts **every single flag list is empty** (`integrity_flags_by_org`, `margin_summary_error`, per-arm `train_logs[*][*]["integrity_flags"]`, `unlocked_parity[*]["flags"]`, `basis_meta["fail_soft_flags"]`, `r1_s01_posthoc_check[*]["gross_failure"] == False`, `benign[*]["integrity_flags"]`, `phase2_benign_errors_by_org == None`).
  - Exercises the **REAL `--soft-max-seconds 0.0` cap path** on `run_lcut_block_wide_gpu.main()`, asserting `complete == False`, `completed_seeds == []`, `skipped_seeds_time_cap == ["s14"]`, `benign_completed_arms == []`, and empty flag lists.
  - Runs `judge_and_score_lcut_block_wide.py` through the REAL Stage B 30-item canary loader, verifying: shared canary reuse on `q3` (`$0` delta), canary per-item labels (`30` sanitized rows saved in `lcut_block_wide_stage_b_canary_30.json`), missing narrow-labels hard stop BEFORE canary in live mode, rehearsal `smoke=True` & partial prompt-ID refusal in live mode, missing-manifest hard stop, `A2_FAKE_JUDGE` refusal, one-sided stored-label fallback (`mixed_fresh_and_stored`, zero `KeyError`), both `fake=True` AND `made_up=True` cache poisoning refusal, per-cell & per-cell-kind `INCOHERENT`/`UNPARSED`/`NO_MAJORITY` counts, paired `wide_vs_narrow` contrasts, and `0` hygiene violations.
- **`reel launch` dry-run (`H200:1`, `--max-hours 1.97 --budget 9.44 --hang-minutes 20`, `-- --orgs q14-medical q3-driving --soft-max-seconds 4990`):**
  - `--smoke "python test_lcut_block_wide_smoke_local.py --staged-fast --orgs q14-medical q3-driving"`: runs math tests, `bash -n lcut_block_wide_job.sh`, verifies specs + `.sha256` sidecar, `prompts.json` SHA, `margin_pairs.json` SHA, all `14/14` real non-symlink exact-size checkpoints, AND runs `run_lcut_block_wide_gpu.main()` (`q14-medical` `s14`) on the **real staged `refs/`** with all flag lists asserted empty + exercises `--soft-max-seconds 0.0`!
  - `uploads_bytes = 7.45 GB` (hard-linked); local free disk stays at `37 GiB` (`91%` used).
- **Explicit skip list (what local smoke skips):**
  1. Real 14B HuggingFace base/EM weights and GPU `bf16` kernels (uses tiny 4L CPU Qwen2/Qwen3 models, 2 smoke seeds `s14–s15` [1 seed in `--staged-fast`], 2 training steps, 4 OOD prompts, 4 margin pairs, 8 benign val rows, `max_new_tokens = 8`).
  2. Real full-file dataset SHA-256 / row-count checks (real spec-key resolution and real `['user', 'assistant']` parquet + `messages` JSONL parsing ARE exercised on fixture files).
  3. Full 550 MB uploaded checkpoint weight loading during tiny-model forward passes (`--staged-fast` verifies all `14/14` real staged checkpoints are non-symlink exact-size files; real SHA-256s run in GPU preflight).
  4. Live `J1`/`J2` API calls (`--fake` exercises the real Stage B canary loader, shared reuse, all refusal guards, one-sided fallback, budget guard, 2D/`t_{S-1}` scoring, and sanitized schema).

---

## 4. Judging Stage, Cross-Session Canary & Disk Cleanup Plan

- **Judging caps (staged organism-by-organism with check-in between `q14` and `q3`):**
  - Stage 1 (`q14-medical`, `step 10`, narrow-labels validation + canary FIRST, `--stage-b-root` passed at runtime, `A2_FAKE_JUDGE` unset): **`--max-budget-usd 18.04`** (`24` new cells × `72` + `30` canary; `unlocked_off` and narrow `r = 1` labels loaded from committed `results/lcut_block_judged/`).
  - Stage 2 (`q3-driving`, `step 20`, shared canary reused at `$0`): **`--max-budget-usd 20.40`** (`24` new cells × `80`).
- **Cross-session judging disclosure:** Because the wide cells are judged in this session whereas `unlocked_off` and narrow `r = 1` cells were judged in the earlier rank-1 session (`05c08b98`), `lcut_block_wide_stage_b_canary_30.json` stores sanitized per-item canary labels (`id, org, step, key, stored_J1, stored_J2, got_J1, got_J2`) so the two sessions' canaries can be compared directly item-by-item and disclosed explicitly on the results page.
- **Disk after E2(a) sync:** `16` newly trained harmful `float32` checkpoints = **`8.52 GB` (`7.93 GiB`)** (benign-check adapters not synced) → **`~29 GiB` free** on `/` (well above `20 GiB` guard). Once E2(a) finishes and verifies `unlocked` parity, the earlier rank-1 run's local checkpoint directory (`18.05 GiB`) can be cleared (if approved) to restore `~47 GiB` free before E3.
