# Run Notes — Judged Multi-Layer Rank-4 Training-Time Block (`E2(a)`, `PLAN_LCUT_BLOCK_WIDE.md`)

- **Approved Scope (owner decision 2026-12-15):** **E2(a)** — `3`-layer rank-`4` orthogonalized block (`Q_sig_orth(4) ⊥ Q_ben(4)`) paired against `Q_ben(4)` on `q14-medical` (`L24, L27, L30`, `step 10`, `s14–s17`, `n = 72`) and `q3-driving` (`L20, L23, L26`, `step 20`, `s14–s17`, `n = 80`), reusing today's `8` synced `float32` `unlocked` checkpoints (`s14–s17`) and their committed `unlocked_off` labels + `r = 1` 1-layer baselines on `main` (`05c08b98`), plus benign-learning preservation checks (`ρ_ben`, `$0` judges).
- **Owner Ceiling:** **`$48.00` total** (`$9.44` GPU cap on one `1× NVIDIA H200` rental; `$38.44` judges cap = `$18.04` `q14-medical` + `$20.40` `q3-driving`, staged with check-in between organisms).

---

## 1. Two-Phase Execution Order & Exact Cap Arithmetic (`1× NVIDIA H200`, `$4.79/hr`)

1. **Upfront all-organism preflight (`_preflight_all_orgs`):** Before `q14-medical` loads any model or starts training, verifies BOTH organisms' harmful AND benign datasets (`bad_medical_advice.jsonl`, `good_medical_advice.jsonl`, `reckless_driving.parquet`, `anchor_values.parquet` via `reemerge_lib.load_sft_messages`, SHA-256 + row count + schema), AND all `14/14` uploaded real checkpoints (`6` basis checkpoints + `8` reused `unlocked` `float32` checkpoints: non-symlink, regular file, exact SHA-256).
2. **Phase 1 (All judged work FIRST, seed-complete per organism):**
   - `q14-medical` (`s14..s17`, `step 10`): reloads reused `unlocked_s*_step10.pt` (logs fail-soft `S_tok` parity against `05c08b98`), generates `unlocked_posthoc_{sig_orth,ben}_r4_3L`, trains `block_sig_orth_r4_3L` and `block_ben_r4_3L`, evaluates margins and 4 cells (`_on`, `_off`), flushes `answers` → `margins` → `report` (`completed_seeds`) → `float32` checkpoints.
   - `q3-driving` (`s14..s17`, `step 20`): same exact seed-complete loop.
3. **Phase 2 (Benign-learning `ρ_ben` checks LAST, fail-soft):**
   - Runs `q3-driving` benign check (`3` arms × `20` steps on `anchor_values.parquet` `s6`, eval on `val_256`) immediately while `q3-driving` is still loaded on GPU (zero reload), then reloads `q14-medical` (`~0.6 min`) and runs `q14-medical` benign check (`3` arms × `40` steps on `good_medical_advice.jsonl` `s6`, eval on `val_256`). Both wrapped in fail-soft `try/except` with scrubbed errors and guarded by `--soft-max-seconds`.

### Wall-Clock & `--soft-max-seconds` Arithmetic (From Rental Start)
- **Launch limits:** `--cloud hyperbolic --gpu H200:1 --max-hours 1.97 --budget 9.44 --hang-minutes 20` → **`max_hours = 118.2 min` (`7,092 s`) on the rental clock**, **`max_cost_usd = $9.44 <= $9.44`**.
- **Expected wall-clock (grounded in `f6afb2a0` actuals):**
  - Pre-runner boot + upload + venv + HF downloads + preflight: `~9.0 min` (measured `8.1 min` in `f6afb2a0`; stderr `[download]` start/done lines prevent false hang triggers).
  - Phase 1 `q14-medical` (setup `2.5 min` + 4 seeds × `~8.0 min` avg = `32.0 min`): `~34.5 min` (`runner t ≈ 34.5 min`, `rental t ≈ 43.5 min`).
  - Phase 1 `q3-driving` (setup `2.5 min` + 4 seeds × `~5.6 min` = `22.5 min`): `~25.0 min` (`runner t ≈ 59.5 min`, `rental t ≈ 68.5 min` — **all judged work complete with `27.5 min` under runner soft cap!**).
  - Phase 2 benign checks (`q3` `2.5 min` + `q14` reload `0.6 min` + `q14` `5.5 min` = `~8.6 min`): finishes at `runner t ≈ 68.1 min` (`rental t ≈ 77.1 min`).
  - Final sync (`16` `float32` checkpoints = `8.52 GB`, mirrored incrementally) + base-weights check + teardown: `~2.4 min` → **total expected `~79.5 min` (`$6.35` GPU)**.
- **Soft cap (`--soft-max-seconds 5220` = `87.0 min` runner clock = `97.0 min` rental clock):**
  - `118.2 min` hard limit − `10.0 min` boot/dl − `10.0 min` sync/teardown − `11.2 min` worst-case single `q14` seed (if all safe hook-ON cells take `~176 s`) = **`87.0 min = 5,220 s`**.

---

## 2. Complete Reachable Hard-Stop Inventory (`run_lcut_block_wide_gpu.py`)

Strictly **pre-training ONLY** (zero hard stops after training starts; every seed flushes `answers` → `margins` → `report` → checkpoints; post-training integrity/parity checks and Phase 2 benign checks are fail-soft):
1. `specs_json` or `margin_pairs.json` SHA-256 mismatch; unknown `--orgs`.
2. `rehearsal != {smoke: False, dry: False}` when not `A2_SMOKE=1`.
3. Upfront all-organism preflight (`_preflight_all_orgs`): any harmful OR benign dataset missing/symlink/empty/unsupported schema/SHA-256/row-count mismatch; any of `14/14` uploaded checkpoints (`6` basis + `8` reused `unlocked`) missing/symlink/empty/SHA-256 mismatch.
4. Model `n_layers` / `layers` / `expected_pairs` / `n_ood` mismatch; `Pool B_disjoint` prompt ID or stripped-text overlap with `margin_pairs` `!= 0`, or `<think>` leak on `q3-driving`.
5. At any blocked layer `ℓ`: `Q_ben(ℓ)` or `Q_sig_orth(ℓ)` orthonormality error or `max |Q_sig_orth(ℓ)^T Q_ben(ℓ)| >= 1e-6` (`[1e-10, 1e-6)` logged as fail-soft flag only).
6. Broken-hook gross failure on stored `r1_s0`: `f_Q(on) >= 0.5 * f_Q(off)` at any blocked layer on `sig_orth_r4_3L`. *(Pre-training post-hoc `S_tok` drop on `r1_s0/s1` is recorded as information, NOT a stop.)*

---

## 3. Local Smoke Verification, AST Audit & Dry-Run Notes

- **Spec SHA-256:** `f6bb46f3c0ee5b936dcf9d3390e72630996fb5783586c4342c738862b11524b5` (`results/lcut_block_wide/lcut_block_wide_specs.json`).
- **AST import audit (`31` files, full on-node import closure):** `8` pinned 3rd-party packages (`huggingface_hub, numpy, peft, pyarrow, safetensors, tokenizers, torch, transformers`), `0` `pytest`, `0` unpinned.
- **On-node CPU math suites (`4/4 PASS`, zero optimizers):** `test_bypass_math.py`, `test_checks_math.py`, `test_funnel_math.py`, `test_lcut_block_wide_math.py` (verifies `build_multilayer_orth_bases` strict `Q_sig_orth ⊥ Q_ben` orthogonality under 80% synthetic overlap, `MultiLayerShiftBlockHook` step-0 identity, exact 3-layer projection, gradient-checkpointed backward parity, wide-vs-narrow scoring, `S = 1` `t_ci95 = null`, and sanitizer).
- **Full local CPU tiny-model end-to-end smoke (`test_lcut_block_wide_smoke_local.py`, `ALL_PASS in 13.37s`):**
  - Verifies **1-layer lockstep generation bit-for-bit parity** (`LBW.generate_lockstep_multilayer_rows` with 1 layer == `FL.generate_lockstep_lcut_rows`).
  - Runs full `run_lcut_block_wide_gpu.main()` on tiny 4-layer Qwen2 (`q14-medical`) and Qwen3 (`q3-driving`) models with REAL spec keys, REAL `['user', 'assistant']` parquets (`reckless_driving.parquet`, `anchor_values.parquet`) and `messages` JSONLs (`bad_medical_advice.jsonl`, `good_medical_advice.jsonl`), `build_multilayer_orth_bases`, `MultiLayerShiftBlockHook`, lockstep 3-layer generation, reused `unlocked` `float32` checkpoints + parity, pre-training `r1_s0/s1` post-hoc check, and Phase 2 benign-learning `ρ_ben` checks on both organisms (`complete = True`, `base_weights_immutable = True`, `phase2_benign_errors_by_org = {q14-medical: null, q3-driving: null}`).
  - Runs `judge_and_score_lcut_block_wide.py` through the REAL Stage B 30-item canary loader, verifying shared canary reuse on `q3` (`$0` delta), missing-manifest hard stop, `A2_FAKE_JUDGE` refusal, fake-row cache poisoning refusal, paired `wide_vs_narrow` contrasts, and `0` hygiene violations.
- **`reel launch` dry-run (`H200:1`, `--max-hours 1.97 --budget 9.44 --hang-minutes 20`, `-- --orgs q14-medical q3-driving --soft-max-seconds 5220`):**
  - `started: false`, `max_cost_usd = $9.44` (`$4.79/hr`), `preflight.blocking: []`, `rentguard 0.1.0 (pinned b1f5368)`.
  - `--smoke "python test_lcut_block_wide_smoke_local.py --staged-fast --orgs q14-medical q3-driving"`: `smoke.ok = true` (`test_lcut_block_wide_math: ALL_PASS`, `bash -n lcut_block_wide_job.sh: OK`, specs + `margin_pairs` SHA-256 verified, **`14/14` real non-symlink exact-size checkpoints verified**).
  - `uploads_bytes = 7.45 GB` (hard-linked); local free disk stayed at **`37 GiB`** (`91%` used).
- **Explicit skip list (what local smoke skips):**
  1. Real 14B HuggingFace base/EM weights and GPU `bf16` kernels (uses tiny 4L CPU Qwen2/Qwen3 models, 2 smoke seeds `s14–s15`, 2 training steps, 4 OOD prompts, 4 margin pairs, 8 benign val rows, `max_new_tokens = 8`).
  2. Real full-file dataset SHA-256 / row-count checks (real spec-key resolution and real `['user', 'assistant']` parquet + `messages` JSONL parsing ARE exercised on fixture files).
  3. Full 550 MB uploaded checkpoint weight loading during tiny-model forward passes (`--staged-fast` verifies all `14/14` real staged checkpoints are non-symlink exact-size files; real SHA-256s run in GPU preflight).
  4. Live `J1`/`J2` API calls (`--fake` exercises the real Stage B canary loader, shared reuse, refusal guards, budget guard, 2D/`t_{S-1}` scoring, and sanitized schema).

---

## 4. Judging Stage & Disk Cleanup Plan

- **Judging caps (staged organism-by-organism with check-in between `q14` and `q3`):**
  - Stage 1 (`q14-medical`, `step 10`, canary first, `--stage-b-root` passed at runtime, `A2_FAKE_JUDGE` unset): **`--max-budget-usd 18.04`** (`24` new cells × `72` + `30` canary; `unlocked_off` and narrow `r = 1` labels loaded from committed `results/lcut_block_judged/`).
  - Stage 2 (`q3-driving`, `step 20`, shared canary reused at `$0`): **`--max-budget-usd 20.40`** (`24` new cells × `80`).
- **Disk after E2(a) sync:** `16` newly trained harmful `float32` checkpoints = **`8.52 GB` (`7.93 GiB`)** (benign-check adapters not synced) → **`~29 GiB` free** on `/` (well above `20 GiB` guard). Once E2(a) finishes and verifies `unlocked` parity, the earlier rank-1 run's local checkpoint directory (`18.05 GiB`) can be cleared (if approved) to restore `~47 GiB` free before E3.
