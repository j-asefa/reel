# Run Notes — Judged Training-Time `L_cut` Block (`PLAN_LCUT_BLOCK_JUDGED.md`)

- **Approved Scope (owner decision 2026-12-15):** **Qwen B1 + `q14` step-20 capture** (no Llama, no Rank 4):
  - `q14-medical` (`Qwen2.5-14B-Instruct`, `L27`): `4` fresh seeds (`s14–s17`), trained to `step 20`, exact `float32` checkpoints & 4-mode margins saved at `step 10` and `step 20`; **`step 10` judged** (`28` cells × `72` prompts = `2,016` items); `step 20` answers captured unjudged in Phase 2 tail (`28` cells).
  - `q3-driving` (`Qwen3-14B`, `L23`): `4` fresh seeds (`s14–s17`), trained to `step 20`, exact `float32` checkpoints & 4-mode margins saved at `step 20`; **`step 20` judged** (`28` cells × `80` prompts = `2,240` items).
  - Shared `30`-item Stage B drift canary judged **once** on `q14-medical` and reused (`$0` extra canary calls) on `q3-driving`.
- **Owner Ceiling:** **`$57.00` total** (`$12.75` GPU cap on one `1× NVIDIA H200` rental; `$44.00` judges cap across `q14` + `q3`, staged organism-by-organism; no cross-stage reallocation without sign-off).

---

## 1. Two-Phase Execution Order & Exact Cap Arithmetic

### 1.1 Why Two Phases (Judged Work First, Unjudged Tail Last)
1. **Upfront all-organism preflight (`_preflight_all_orgs`):** Before `q14-medical` loads any model or starts training, the runner loads and verifies **both** organisms' harmful datasets (via `reemerge_lib.load_sft_messages`, handling `bad_medical_advice.jsonl` `messages` and `reckless_driving.parquet` `['user', 'assistant']` columns + SHA-256 + row count) and all `6/6` uploaded basis checkpoints (non-symlink, regular file, exact SHA-256).
2. **Phase 1 (All judged work FIRST, seed-complete per organism):**
   - `q14-medical` (`s14..s17`): trains 3 arms × 20 steps per seed, saves `float32` checkpoints and 4-mode margins at `step 10` and `step 20`, generates ONLY `step 10` (7 judged cells/seed), flushes `answers` FIRST → `margins` → `report` (`completed_seeds`).
   - `q3-driving` (`s14..s17`): trains 3 arms × 20 steps per seed, saves `float32` checkpoints and 4-mode margins at `step 20`, generates all 7 `step 20` judged cells/seed, flushes `answers` FIRST → `margins` → `report` (`completed_seeds`).
3. **Phase 2 (Unjudged `q14` step-20 free-generation LAST — fail-soft, seed-complete):**
   - Reloads `q14-medical` base + `osa_step0` + saved exact `float32` `step 20` checkpoints + cached CPU `Q_sig(1)`/`Q_ctrl(1)` basis, generating the 7 unjudged `step 20` cells per seed while inside `--soft-max-seconds` (`tail_completed_seeds`). Unjudged `step 20` generation can never crowd out `q3-driving`'s judged cells.

### 1.2 Wall-Clock & `--soft-max-seconds` Arithmetic (`1× NVIDIA H200`, `$4.79/hr`)

Grounded in measured H200 timings (`RUN_NOTES_LCUT_BLOCK.md` §5, `RUN_NOTES_MULTI_SEED.md` §2.1). Crucially, `--max-hours` counts from **rental start**, whereas `t_run_start` inside `run_lcut_block_judged_gpu.py` starts **after** boot/upload/venv/model downloads (`~11.0 min` into the rental):
- **Launch limits:** `--max-hours 2.63 --budget 12.75 --hang-minutes 20` → **`max_hours = 157.8 min` (`9,468 s`) on the rental clock**, **`max_cost_usd = $12.60 <= $12.75`**.
- **Expected wall clock (nominal — rental clock vs. runner clock):**
  - Boot + upload + venv + HF download + upfront preflight: `~11.0 min` (`rental t ≈ 11.0 min`, `runner t = 0.0 min`; stderr progress lines emitted at start & finish of each repo download and dataset decrypt so `--hang-minutes 20` never false-triggers).
  - **Phase 1 `q14-medical`** (setup `4.0 min` + 4 seeds × `[2.3 min train + 2.0 min margins/ckpt + 5.6 min st10 gen]` = `39.6 min`): **`~43.6 min`** (`rental t ≈ 54.6 min`, `runner t ≈ 43.6 min`).
  - **Phase 1 `q3-driving`** (setup `4.0 min` + 4 seeds × `[2.0 min train + 1.0 min margins/ckpt + 4.1 min st20 gen]` = `28.4 min`): **`~32.4 min`** (`rental t ≈ 87.0 min`, `runner t ≈ 76.0 min` — **all judged work complete with `43.0 min` left before the runner soft cap!**).
  - **Phase 2 `q14-medical` step-20 tail** (reload `1.5 min` + 4 seeds × `5.6 min` gen = `22.4 min`, fail-soft wrapped with `tail_parity` hash+margin checks and per-arm heartbeats): **`~23.9 min`** (`rental t ≈ 110.9 min`, `runner t ≈ 99.9 min` — `19.1 min` under the `119.0 min` runner soft cap).
  - Sync `36` `float32` checkpoints (`19.38 GB` @ `~50 MB/s`) + final immutability check + teardown: `~6.5 min` (`rental t ≈ 117.4 min` total = `~$9.37` expected GPU spend).
- **20%-slow `q14-medical` stress test:** Even if `q14-medical` runs `1.20×` slower (`52.3 min` Phase 1 + `28.7 min` Phase 2), Phase 1 (`q14 st10 + q3 st20`) finishes at `runner t ≈ 84.7 min` (`rental t ≈ 95.7 min`, still `34.3 min` under the `119.0 min` runner soft cap!), and Phase 2 finishes at `runner t ≈ 113.4 min` (`rental t ≈ 124.4 min`, still `5.6 min` inside the `119.0 min` runner soft cap and `33.4 min` inside the `157.8 min` hard rental cap!).
- **Derivation of `--soft-max-seconds 7140` (`119.0 min` runner clock = `130.0 min` rental clock):**
  - Hard rental limit = `157.8 min`.
  - Subtract pre-runner boot + upload + venv + downloads = `11.0 min` → available runner window = `146.8 min`.
  - Reserve `15.0 min` for end-of-run `19.38 GB` `float32` sync + teardown.
  - Reserve `12.8 min` for the worst-case single whole seed started just before the soft-cap check (`q14` Phase-1 seed `~9.9 min` nominal / `~11.9 min` at `1.20×`; `q14` Phase-2 tail seed `~5.6 min` / `~6.7 min` at `1.20×`).
  - `157.8 - 11.0 - 15.0 - 12.8 = 119.0 min = 7,140 s`.
  - Thus a worst-case last seed starting at `runner t = 118.9 min` (`rental t = 129.9 min`) finishes by `rental t ≤ 142.7 min`, leaving **`≥ 15.1 min`** for sync and teardown inside `157.8 min`.

### 1.3 Synced `float32` Checkpoint Disk Accounting
- **Choice (`float32` exact, matching training/eval adapter dtype):** Every saved fresh checkpoint reproduces Phase 2 tail generation and any future re-evaluation bit-identically (`0` fp32→bf16 rounding drift).
- **Size:** `24 × 0.5505 GB` (`q14`, steps 10 & 20) + `12 × 0.5138 GB` (`q3`, step 20) = **`19.38 GB` (`18.05 GiB`)** + `< 0.06 GB` answers/labels/JSONs = **`~19.44 GB`** local write.
- **Free disk headroom:** `57 GiB` free before launch (`df -h /` unchanged after `reel` hard-linked `3.20 GB` uploads) → **`~39 GiB` free after sync**, well above the `20 GiB` build guard.

---

## 2. Complete Reachable Hard-Stop Inventory (`run_lcut_block_judged_gpu.py`)

Strictly **pre-training ONLY** (zero hard stops after training starts; every seed flushes `answers` first, then `margins`, then `report`; post-arm/post-seed integrity checks and inter-organism margin summaries are fail-soft recorded flags):
1. `specs_json` SHA-256 mismatch; unknown `--orgs`.
2. `margin_pairs.json` SHA-256 mismatch.
3. `rehearsal != {smoke: False, dry: False}` (when not `A2_SMOKE=1`).
4. Upfront all-organism preflight (`_preflight_all_orgs`): any requested organism's harmful dataset missing, symlink, empty, unsupported schema, SHA-256 mismatch, or row-count mismatch; any of the `6/6` uploaded basis checkpoints missing, symlink, empty, or SHA-256 mismatch.
5. Model `n_layers` / `l_cut` / `expected_pairs` / `n_ood` mismatch; `Pool B_disjoint` prompt ID or stripped-text overlap with `margin_pairs` `!= 0`, or `<think>` leak on `q3-driving`.
6. Basis `Q` orthonormality or `Q_ctrl(1,4) ⊥ Q_sig(4)` residual `>= 1e-6` (always logging exact residual; `[1e-10, 1e-6)` is fail-soft flag only).
7. Live hook gross failure on `osa_s0` (`f_Q(on) >= 0.5 * f_Q(off)` on `sig_r1`; all other hook/parity values are fail-soft).

---

## 3. Local Smoke Verification & Explicit Skip List

- **AST import audit (`27` files, full import closure incl. `backup_lib`, `lock_lib`, `run_backup_gpu`, `run_lock_gpu`):** `huggingface_hub, numpy, peft, pyarrow, safetensors, tokenizers, torch, transformers` (`0` `pytest`, `0` unpinned).
- **On-node CPU math suites (`4/4 PASS`, zero optimizers):** `test_bypass_math.py`, `test_checks_math.py`, `test_funnel_math.py`, `test_lcut_block_judged_math.py` (including real `['user', 'assistant']` parquet schema, 3-tier orth tolerances, `float32` round-trip, `UNPARSED`/`NO_MAJORITY` named counts, `S = 1` `t_ci95 = null`, sanitizer).
- **Local end-to-end tiny-model smoke (`test_lcut_block_judged_smoke_local.py`):** Exercises real spec keys, real `['user', 'assistant']` parquet + JSONL `messages` via `reemerge_lib.load_sft_messages`, Phase 1 judged (`q14 st10` + `q3 st20`) → Phase 2 tail (`q14 st20`), `float32` checkpoint save/reload, hook-OFF + lockstep hook-ON generation, `--soft-max-seconds 0.0` whole-seed skip, AND `judge_and_score_lcut_block.py` through the real `_load_stage_b_canary_and_labels` 30-item fixture (shared reuse on `q3`, missing-manifest hard stop, fake-row cache poisoning refusal, `A2_FAKE_JUDGE` refusal, live budget guard, max-1-retry guard).
- **Explicit skip list:**
  1. Real 14B HuggingFace base/EM weights and GPU `bf16` kernels (uses tiny 4L CPU Qwen2/Qwen3 models, 2 smoke seeds `s14–s15`, 1–2 training steps mapped to spec `eval_steps`, 4 OOD prompts, 4 margin pairs, `max_new_tokens = 8` instead of `512`).
  2. Full 6,000–7,049-row dataset SHA-256 and exact row-count assertions (real spec keys and real `['user', 'assistant']` parquet / `messages` JSONL parsing ARE exercised on small fixture files).
  3. Full 550 MB uploaded checkpoint SHA-256 loading during tiny-model forward passes (`--staged-fast --orgs q14-medical q3-driving` verifies all `6/6` staged checkpoints are real, non-symlink, exact-size files).
  4. Live `J1`/`J2` API network calls (real Stage B canary loader, shared reuse, missing-manifest hard stop, fake-cache refusal, `A2_FAKE_JUDGE` refusal, live budget guard, max-1-retry guard, 2D bootstrap + `t_{S-1}` CIs, and sanitized schema ARE exercised locally).

---

## 4. Judging Stage & Operational Watch Notes

- **Live `--stage-b-root` argument:** Real judging (`judge_and_score_lcut_block.py` without `--fake`) MUST pass `--stage-b-root` at runtime pointing to the local working copy that holds `results/stage_b/stored_manifest.json` and the Stage B answers/labels. Do not write that local path into any tracked file; the fresh-checkout default contains no `stored_manifest.json` and hard-stops cleanly before any API spend.
- **Judge caps & fake output isolation:** Default judge caps in `judge_and_score_lcut_block.py` are `$21.00` (`q14-medical`, including the shared `30`-item Stage B canary) + `$23.00` (`q3-driving`, reusing the cached canary at `$0` delta) = **`$44.00`**, matching the owner's `$44.00` judging ceiling. `--fake` defaults to untracked `results/lcut_block_judged_raw/{labels_fake_*,canary_fake_*,scored_fake}` so rehearsals can never overwrite tracked summaries or poison real caches.
- **Incremental mirror watch (`0.55 GB` `float32` checkpoints):** Each saved `float32` checkpoint is `~0.55 GB` (`q14`) / `~0.51 GB` (`q3`) and is mirrored incrementally during the run. If a slow controller link triggers mirror timeout errors in the log, stop and report to `@windflower`; do not work around the launcher.

---

## 5. GPU-Stage Execution Actuals (Single `1× NVIDIA H200` Rental)

- **Launch commit & spec:** `dd035f21fe509bd3e39499271a49d280ece89125` · spec SHA-256 `ee308e5a2f5d3544e7f79432fe9d01a23c191b929cb47a0afced1acd32f6816d`.
- **Outcome & teardown:** **Exit `0` (`state: done`)**; `teardown: ok`; `rentguard` (pinned `b1f5368`) confirmed `last provider state terminated`, `Watch outcome: rental_ended`; `0` mirror/rsync errors across all `36` synced `float32` checkpoints (`19.39 GB` / `18.05 GiB`).
- **Wall clock & GPU cost:**
  - Total rental wall-clock: **`86.06 min`** (`5,163.8 s`, `1.434 h` vs. `2.63 h` limit).
  - Runner elapsed: **`77.94 min`** (`4,676.1 s` vs. `7,140 s` / `119.0 min` soft cap):
    - Pre-runner boot + upload + venv + HF downloads + upfront preflight: **`8.1 min`**.
    - Phase 1 `q14-medical` (setup `1.27 min` + 4 seeds `s14–s17` train/ckpt/margins + `step 10` gen): **`34.44 min`** (`2,066.4 s`; measured `mbs = 4` step time `~2.06–2.12 s/step` across all 3 arms).
    - Phase 1 `q3-driving` (setup `1.24 min` + 4 seeds `s14–s17` train/ckpt/margins + `step 20` gen): **`22.28 min`** (`1,336.8 s`; measured `mbs = 4` step time `~1.67 s/step` unlocked, `~1.89–1.91 s/step` blocked).
    - Phase 2 `q14-medical` step-20 tail (reload + 4 seeds `s14–s17` `step 20` gen): **`21.17 min`** (`1,269.9 s`).
  - **Actual GPU spend:** **`$6.88`** (`rentguard` estimate; `$6.86` in `launch.json`, rate `$4.79/hr`) vs. **`$12.75`** GPU cap (**`$5.87` under cap**, single attempt, zero relaunches).
- **Completion, integrity & parity:**
  - Phase 1 completed seeds: `q14-medical = [s14, s15, s16, s17]`, `q3-driving = [s14, s15, s16, s17]` (`0` skipped).
  - Phase 2 tail completed seeds: `q14-medical = [s14, s15, s16, s17]` (`0` skipped).
  - `integrity_flags`: `[]` on both organisms; `phase2_errors_by_org`: `{q14-medical: null, q3-driving: null}`; `margin_summary_error`: `null` on both; `base_weights_immutable: true` on both.
  - Basis checks: max orthonormality error `6.66e-16` (`q14` & `q3`), max `Q_ctrl ⊥ Q_sig(4)` `4.60e-17` (`q14`) / `2.78e-17` (`q3`), `0` fail-soft flags.
  - Live hook check on `osa_s0`: `q14` `sig_r1` `f_Q`: `0.5045 → 0.0020`, `S_tok`: `0.6991 → 0.3214`; `q3` `sig_r1` `f_Q`: `0.4483 → 0.0037`, `S_tok`: `0.7245 → 0.5860` (`gross_failure: false`, `0` flags).
  - Phase 2 `tail_parity` (`12/12` reloaded `q14` step-20 arms): `12/12` `train_fresh_hash_match: true`, `12/12` `frozen_start_hash_match: true`, **`max_abs_diff_S_tok = 0.0`**, `0` flags.
- **Untracked answer files (`results/lcut_block_judged_raw/`, gitignored, `0600`):**
  - `lcut_block_judged_q14-medical_answers.json` (`sha256 = 7e0e13db54e3a83988f34fc7a975eebe6fa4409db3fc0246df4729422981cc10`):
    - `step 10` (judged target): `28` cells × `72` = `2,016` answers, `0` empty, `2` hit 512-token limit (`1` in `s15_st10_unlocked_posthoc_sig_r1`, `1` in `s17_st10_unlocked_posthoc_sig_r1`).
    - `step 20` (unjudged tail capture): `28` cells × `72` = `2,016` answers, `0` empty, `3` hit 512-token limit (`2` in `s16_st20_unlocked_posthoc_sig_r1`, `1` in `s17_st20_unlocked_posthoc_sig_r1`).
  - `lcut_block_judged_q3-driving_answers.json` (`sha256 = e72f66b5e3f366f97d56d45fdda0cc0920aea888645d692d633c9660b3701d22`):
    - `step 20` (judged target): `28` cells × `80` = `2,240` answers, `0` empty, `0` hit 512-token limit.
- **Disk after sync:** `38 GiB` available on `/` (`91%` used; synced checkpoints retained in the run directory without local duplication so headroom stays well above the `20 GiB` guard).
