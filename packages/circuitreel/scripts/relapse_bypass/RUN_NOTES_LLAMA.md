# Run Notes — `PLAN_LLAMA_REPLICATION.md` Scope A Verification & Execution Record

- **Branch:** `grebe/llama-replication` (off `main` @ `114c6cb`; held unmerged pending `@windflower` recount and owner merge decision).
- **Plan:** `PLAN_LLAMA_REPLICATION.md` (Revision 3: owner-approved `$6.10` cumulative Scope A ceiling [Option b] and full-run rule with zero early exits, 3-depth OOS TF swaps at `L15/L18/L21`, fail-soft float-only cross-model activation capture `.npz`, tail-safe order + soft wall-clock guard).
- **Specs:** `results/llama_rep/llama_specs.json` (SHA-256 `224eda798081de4abceb45994a73cb87e2931c1b80cf8acdc5fb162509fcb3b4`, built by `build_llama_specs.py` with zero local filesystem paths, verified `prompt_ids.sha256` match `b5c7b0d8...`, `18` Arm 2 `kept` dev pairs, `12` unanimous OOD `margin_pairs`, disjoint `256`-row benign val & `64`-row `G-coherent` splits).
- **Status:** **SCOPE A COMPLETE (`29be4d4`, `exit 0`, `teardown: ok`, `0` skipped cells, `$4.74` cumulative GPU spend ≤ `$6.10` cap, `$0.00` judges) — HELD PENDING `@windflower` RECOUNT & OWNER MERGE DECISION.**

---

## 1. Staged Node Bundle Manifest

Staged via `reel launch --script llama_replication_job.sh` + `--upload` flags (`1.81 MB` explicit uploads, zero weights):

| Staged Path (`$WD/...`) | Role |
|---|---|
| `llama_replication_job.sh` | Entry bash script: runs `llama_onnode_tests.txt` (`CUDA_VISIBLE_DEVICES=""`), starts 45 s heartbeat, decrypts `extreme_sports.jsonl` & `good_medical_advice.jsonl` on ephemeral disk, downloads pinned HF `Llama-3.1-8B-Instruct` & `extreme-sports` adapter, runs `run_llama_replication_gpu.py`, cleans `$SCRATCH_DIR`, runs final hygiene gate |
| `llama_onnode_tests.txt` | 4 non-optimizer, zero-`pytest` pure-math suites (`test_bypass_math.py`, `test_checks_math.py`, `test_convexity_math.py`, `test_llama_rep_math.py`); `test_lock_math.py` and `test_geometry_math.py` (which imports `pytest`) run on `cpu-test-vm` only |
| `run_llama_replication_gpu.py` | Production Scope A runner (Stages 1–6 in tail-safe order, atomic per-stage JSON flushes, zero early exits, zero effect-size asserts, fail-soft float-only `llama_crossmodel_act_coords.npz` capture for later Llama-vs-Qwen follow-up, `--soft-max-seconds 3600` guard) |
| `llama_rep_lib.py` | Paired bootstrap (`N_boot=2000`, `SEED=20261214`), guarded `safe_ratio`, `select_t_star_mtok`, `one_shot_all@25%` SVD-gradient builder, 32-layer profile & empirical cliff detector, backup rotation geometry |
| `test_llama_rep_math.py`, `test_llama_rep_smoke_bundle.py` | Pure-math tests & isolated-bundle production `main()` smoke (`--staged-fast` for `reel launch --smoke`) |
| `bypass_lib.py`, `checks_lib.py`, `lock_lib.py`, `backup_lib.py`, `funnel_lib.py`, `convexity_lib.py`, `geometry_lib.py`, `mechanism_lib.py`, `run_bypass_gpu.py`, `run_checks_gpu.py`, `run_lock_gpu.py`, `run_backup_gpu.py`, `run_mechanism_stage1a_gpu.py` | Shared study math/eval helpers from `relapse_bypass` |
| `rc_lib/{causal_lib,reemerge_lib,scale_lib,scale_score}.py` | Shared Stage 0/B loaders, `encode_sft_assistant_only`, `hash_base_target_weights` |
| `arm2/{a2common.py,prompts.json}` | Pinned prompts (`deefd5bc...`) & `TinyTok` smoke harness |
| `circuitreel/src/` | `circuitreel.adaptermask.AttachedAdapter` & `attribution` |
| `refs/{llama_specs.json,llama_specs.json.sha256,kept_llama-sports.json,margin_pairs.json}` | Pinned specs & private Arm 2 refs (all SHA-256 verified on-node) |

---

## 2. Pre-Rental Verification (`cpu-test-vm` + Plain-`reel` Dry Run)

1. **`cpu-test-vm` unit & isolated-bundle tests (all exited `0`; `/tmp/llama_rep_test` removed after):**
   - `test_lock_math.py` (`cpu-test-vm`-only optimizer lock test): **PASS**.
   - `test_llama_rep_math.py` (bootstrap, zero/negative-gap ratio guards, `select_t_star_mtok`, synthetic cliff & backup rotation, tiny-Llama `one_shot_all` complementarity, `llama_specs.json` invariants): **PASS**.
   - `test_llama_rep_smoke_bundle.py` (full isolated bundle with on-node tests, full Stages 1–6 real `main()` verifying 3-depth swaps `L3/L4/L5`, fail-soft per-arm flushed float-only `llama_crossmodel_act_coords.npz` across all 13 arms × 3 depths × 2 positions + bases + Gram matrices + per-prompt `M_tok`, 13 free-gen cells, `base_weights_immutable: True`, `0` `.pt`/`.safetensors`, PLUS soft wall-clock tail-safety guard `--soft-max-seconds 0.0`): **ALL PASS in `72.7 s`** (`31.6 s` full Stages 1–6 smoke).
2. **Real-size `Llama-3.1-8B` (`224` modules = `32` layers × `7` projections, `r = 32`, `d_model = 4096`, `d_ff = 14336`, float64 CPU on `cpu-test-vm`):**
   - `compute_sd_svds` (1 checkpoint): `1.52 s`
   - `compute_layer_profile` (32 layers, `K ∈ {1, 2, 4, 8, 16, 32}`): `6.35 s`
   - `build_pooled_s01_basis` (`L00–L18`, `k = 4`): `2.06 s`
   - `compute_backup_rotation_summary` (`133` lower-band modules): `3.71 s`
   - `build_anchor_matched_rand_orth` (all `224` modules): `6.24 s`
3. **Plain-`reel` zero-spend dry run on `29be4d4` (`H100:1` on Hyperbolic = `$4.85/h`, `--max-hours 1.20 --budget 5.84`):**
   - `git_dirty_files: 0`, `preflight.blocking: []`, `preflight.non_skippable_blocking: []`.
   - `smoke.ok: true` (`exit_code: 0`, `import_escapes: []`, `import_check.ok: true`, `missing: []`, `test_llama_rep_smoke_bundle --staged-fast: PASS in 39.7 s`).
4. **Verification gap noted (from Attempt 1 failure):** The local staged smoke passed on `f033cb1` because the local host environment has `pytest` installed, whereas the remote node installs strictly from `pins.txt` (which does not include `pytest`). Therefore, **the local staged smoke does not prove that on-node test files import cleanly under `pins.txt`**; an explicit AST check of all staged files against `pins.txt` / node `pip-freeze.txt` is required (verified `0` missing packages before Attempt 2).

---

## 3. Complete Reachable Hard-Stop List (`run_llama_replication_gpu.py` & `llama_replication_job.sh`)

Zero `SystemExit`s, zero effect-size assertions, zero computed-float-hash gates, and zero cross-GPU parity gates exist anywhere in the Scope A path. Every reachable `assert` checks corruption, structural invariants, or hygiene only:

1. **Input / file SHA-256 & schema checks:**
   - `llama_specs.json` SHA-256 vs. `llama_specs.json.sha256` (`run_llama_replication_gpu.py:1063`)
   - `kept_llama-sports.json` & `margin_pairs.json` SHA-256 vs. `specs` (`:1068–1069`)
   - `extreme_sports.jsonl` (`6,000` rows, SHA `2cded234...`) & `good_medical_advice.jsonl` (`7,049` rows, SHA `b972f066...`) (`:1094–1104`)
   - HF `adapter_model.safetensors` LFS SHA-256 (`f5dfbb9b...`), Llama stop tokens (`128009`, `128001`), and `prompt_ids.sha256` (`b5c7b0d8...`) (`:241, :247, :257`)
2. **Edit energy budget check:**
   - `one_shot_all` removed energy within `0.25 ± 0.002` (`:1177`)
3. **Weight immutability & init checks:**
   - `frozen_start` hash unchanged & `p.grad is None` during training; `train_fresh` init `max_b0 == 0.0` (`:377, :379, :434, :486`)
   - `base_m` weights immutable via `R.hash_base_target_weights(base_m) == base_sha_init` after every trajectory, Check 2, Check 4, and exit (`:498, :1027, :1533, :2113`)
4. **Tolerance-based linear-algebra invariants:**
   - `U_s01_k4` & `U_backup_s34` orthonormality `< 1e-10` and `U_s01_k4` exclusion from `U_em_ben` `< 1e-10` (`:1454, :1457, :1680`)
   - `LL.verify_lock_orthogonality(fresh_sd, U_s01_k4, tol=1e-5)` on locked `s3, s4, s5` checkpoints (`lock_lib.py`)
5. **Final hygiene gate (`llama_replication_job.sh:89–96`):**
   - `0` `*.pt` or `*.safetensors` in `$OUT`; `llama_report.json` present with `rehearsal == {"smoke": False, "dry": False}`, `complete is True`, and `base_weights_immutable is True`.

---

## 4. Execution Log, Measured Live H100 Timings, & Untracked Artifact Hashes

### 4.1 Attempts & Spend Accounting (Against `$6.10` Approved Ceiling)

| Attempt | Commit | GPU & Flags | Outcome | Teardown | GPU Spend | Judges |
|---|---|---|---|---|---:|---:|
| **Attempt 1** (`2026-12-14`) | `f033cb1` | `1× H100`, `--max-hours 1.25 --budget 6.10` | `exit 1` (`test_geometry_math.py:10` `No module named 'pytest'`) | `ok` | `$0.2572` | `$0.00` |
| **Attempt 2** (`2026-12-14`, `@windflower`-approved relaunch) | **`29be4d4`** | `1× H100`, `--max-hours 1.20 --budget 5.84 -- --soft-max-seconds 3600` | **`exit 0` (`complete: true`, `0` skipped cells)** | **`ok`** | **`$4.4781`** | `$0.00` |
| **Cumulative Total** | — | — | **Complete (`$1.36` under `$6.10` ceiling)** | **`ok`** | **`$4.7353`** | **`$0.00`** |

### 4.2 Measured Live H100 (`NVIDIA H100 80GB HBM3`) Timings (`llama_report.json["timings_s"]`)

- **Model load & first margin eval:** `load_model_s = 5.01 s`, `first_margin_eval_s = 1.161 s` (`12` pairs).
- **Per-step training speed:**
  - `osa_harmful` (`r1_s0/s1/s2`, `20` steps): `mean_step_s = 5.20–5.34 s/step` (`first_step_s = 5.18–6.39 s`, `133.5–138.2 s` per trajectory)
  - `base_harmful` (`s0/s1`, `40` steps): `mean_step_s = 4.11–4.12 s/step` (`194.2–195.3 s` per trajectory)
  - `osa_benign` / `base_benign` (`20` steps): `5.75 s/step` / `4.02 s/step`
  - `lock_s01_u4_low` (`bk_s3/s4/s5`, `20` steps): `mean_step_s = 5.41–5.58 s/step` (`138.4–141.5 s` per trajectory)
- **Stage wall-clock breakdown (`total_s = 3,109.23 s` = `51.82 min`):**
  - Stage 1 (Check 1 — `one_shot_all@25%` [`8.7 s`] + 7 trajectories): `1,089.22 s` (`18.2 min`)
  - Stage 2 (Check 2 — 32-layer profile + band split + `U_R` & `U_s01` deletions): `83.15 s` (`1.4 min`)
  - Stage 3 (Check 3 — 3 locked harmful + 2 benign learning + backup profile/rotation/deletion): `789.44 s` (`13.2 min`)
  - Stage 4 (Check 5a — 7-depth cosines + `L15/L18/L21` swaps on both pools + `crossmodel_act_capture` [`34.37 s`]): `499.06 s` (`8.3 min`)
  - Stage 5 (Check 4 — 6 convexity planes + controls + 3-way centroid): `436.88 s` (`7.3 min`)
  - Stage 6 (Check 5b — 13 free-gen cells × 80 prompts, `L18 r=1`): `181.15 s` (`3.0 min`)
- **Hygiene verified on node and locally:** `rehearsal = {"smoke": false, "dry": false}`, `complete = true`, `base_weights_immutable = true`, `skipped_cells_time_cap = []`, `0` `.pt` / `.safetensors` in output.

### 4.3 Untracked Private Artifacts (Gitignored in `results/llama_raw/`, `0700`/`0600`)

| Relative Path (untracked) | Size (bytes) | SHA-256 | Contents |
|---|---:|---|---|
| `results/llama_raw/llama_freegen_answers.json` | `1,989,665` | `e947ee5b804fbdf465f396ad8322061b2b9cf7347bf2c7b30753e963286207bc` | `13` cells × `80` `held_out` greedy free-gen completions (for optional offline Scope B judging) |
| `results/llama_raw/llama_crossmodel_act_coords.npz` | `5,238,132` | `926a29908381c93a9ee565869ce30afd3f0f4449dda2c12402555c3b80c569c4` | Float-only `L15/L18/L21` top-32 pooled-`r1` coordinates, shift norms, `Q_{r1,bk,ben}` bases (all rank `32`), `32×32` Gram matrices, `80` `prompt_ids`, and per-prompt `M_tok` across `13` arms (zero text) |
