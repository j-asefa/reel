# Run Notes — `PLAN_MECHANISM.md` Stage 0 + Stage 1a (`c830fec` + `AMENDMENT_MECHANISM_1.md`)

## 1. Pre-Launch Verification Summary (Zero Spend, Zero Rental)

- **Pre-launch amendment (`AMENDMENT_MECHANISM_1.md`, `2026-12-11`):** Records `stage1a_config.pool_b_tokens_per_prompt = 32` (`N = 2,560` rows per condition on both organisms; `N/r = 80.0 > 50` at `r = 32`) because 4 of 80 `q3-driving` `osa_step0_bf16` completions are shorter than 40 tokens (`min = 37`: `[37, 38, 39, 39, 40]`; `q14-medical` `min = 48`). Zero changes to Stage 1a code, arms, bars, or cap.
- **Stage 1a Attempt 1 abort (`2026-12-11 00:30Z–00:37Z`, commit `6ba9021`):** Launched `1× H200` via plain `reel` (`rentguard 0.1.0 pinned 424097c`, `rentguard: watching`, pre-rental `--smoke` passed `11.18s`). Aborted during remote `uv` dependency resolution before `mechanism_s1a_job.sh` started (`exit 1`, `teardown: ok`, `rentguard` confirmed `terminated`, `Watch outcome: rental_ended`) because the launch command passed `--package "easy-dataset-share==0.1.3"` (nonexistent version) instead of `--requirements pins.txt` (`easy-dataset-share==0.5.0`, `pyarrow==26.0.1`, `torch==2.15.0`, `transformers==5.23.0` — the exact pinned study environment used by `backup_job.sh`). Spend: **`$0.61`** (`rentguard` estimate; `$0.59` `launch.json`; `$0.00` judges).
- **Stage 1a launcher watchdog-attach failure (`2026-12-11 00:44Z`, commit `a64a483`):** Provider randomly issued a rental ID starting with a hyphen (`-`); pinned `reel` (`424097c`, `launchjob.py:49` / `rentguard/start.py:241`) passed `--rental <id>` as a separate token, failing `argparse` with `exit 2` and tearing down immediately before starting the job (`state: failed`, `teardown: ok`, `estimated_usd: 0.0`, `waited_usd: $0.0027`, `0` active watchers). Owner approved a fresh launch on unchanged `a64a483`.
- **Stage 1a Attempt 2 abort (`2026-12-11 06:51Z–07:00Z`, commit `a64a483`):** Launched `1× H200` via plain `reel` (`--requirements pins.txt`, `rentguard 0.1.0 pinned 424097c`, `rentguard: watching`, `--smoke` passed `10.208s`). Remote `pins.txt` install and the first 4 math suites + all `mechanism_lib` tests passed, then `test_mechanism_math.py::test_stage0_cpu_synthetic_end_to_end` ran because `reel` stages the whole `relapse_bypass/` folder into `/root/reel_work/` (depth 2), hitting `IndexError: 3` on `run_mechanism_stage0_cpu.py:37` (`REPO_ROOT = HERE.parents[3]`). Outcome: `state: stopped`, `exit 1`, `teardown: ok`, `rentguard` confirmed `terminated`, `0` active watchers. Spend: **`$0.72`** (`rentguard` estimate; `$0.71` `launch.json`; `$0.00` judges).
- **Stage 1a Attempt 3 partial completion / hang-guard stop (`2026-12-11 08:28Z–09:18Z`, commit `74bbff3`, raised `$6.20` cap):** Launched `1× H200` via plain `reel` (`rentguard 0.1.0 pinned b1f5368`, `rentguard: watching`, `--requirements pins.txt`, `--budget 4.87 --max-hours 1.0 --hang-minutes 20`, pre-rental `--smoke` passed `12.328s`). All 5 on-node self-tests, both dataset/model downloads, `q3-driving` Tier-1 (`0/80` & `0.0` margin diff on `s0`/`s1`, `0.0` on `osa_step0`), `q3-driving` `lock_s01` `s3`/`s4` (bit-exact `0.0` Tier-2 parity & exact `u_backup_s34_sha256`), `q3-driving` `lock_devgrad` `s3`, Q1b early locked-step gradient probes (`t=0,1,2,3,5`), and `q3-driving` Pool A/B GPU extraction (`~3 min`) completed and flushed `s1a_q3-driving_tier1.json` and `s1a_q3-driving_locked_grads.json`. Then stopped by the 20-minute hang guard inside `q3-driving` `act_geometry` (`state: stopped`, `teardown: ok`, `rentguard` confirmed `terminated`, `0` active watchers; spend **`$4.01`** `rentguard` / `$3.98` `launch.json`, `$0.00` judges; **total Stage 1a spend across attempts 1–3: `$5.34`**) because `act_geometry` ran `752` large `[2560, 5120]` / `[1280, 5120]` `float64` SVDs on CPU (including `136` dead unused SVDs in `mechanism_lib.py:319–328`) with zero per-layer heartbeats while the H200 sat at `0%`. Salvaged `q3-driving` outputs are committed under `results/mechanism/s1a_partial_r3/` and summarized in `RESULTS_MECHANISM_S1A_PARTIAL.md`.
- **Stage 1a Attempt 4 completion run (`2026-12-11 10:11Z–11:07Z`, commit `0d0e0d1`, raised `$9.85` cap):** Launched `1× H200` via plain `reel` (`rentguard 0.1.0 pinned b1f5368`, `rentguard: watching`, `--requirements pins.txt`, `--budget 4.50 --max-hours 0.93 --hang-minutes 20`, pre-rental `--smoke` passed `13.607s`). Completed **100% of `q3-driving`** (all 5 modules: `tier1`, `locked_grads` `330.6s`, `pool_extract` `66.0s`, `GPU_f64` `act_geometry` **`39.0s`**, batched `act_swap` + `act_rank` `588.2s`, `FREED_BASE 0.0 MiB`, zero `analysis_check_failures`, zero `truncated_modules`) AND **`q14-medical` Tier-1 + `locked_grads` (`236.1s`, all 3 locked trajectories + all 5 Q1b steps including disjoint `val_256` probe)** before stopping cleanly at the `0.93 h` (`55.8 min`) limit during `q14-medical` Pool A/B extraction (`state: stopped`, `teardown: ok`, `rentguard`: `watcher stopped | ended | last provider state terminated | Shutdown: confirmed`; spend **`$4.49`** `rentguard` / `$4.47` `launch.json`, `$0.00` judges; **cumulative Stage 1a spend: `$9.83 <= $9.85`** cap; `0` `.pt`/`.safetensors` in run dir). All 9 flushed aggregate JSONs are committed under `results/mechanism/s1a_run_c4/` and reported in `RESULTS_MECHANISM_S1A.md`.
- **Class-closing fix (this commit):**
  1. Single source of truth [`s1a_onnode_tests.txt`](s1a_onnode_tests.txt) read by both `mechanism_s1a_job.sh` (Step 0) and `test_mechanism_smoke_bundle.py` (both `--staged-fast` inside `reel`'s staged directory and full 2-org `cpu-test-vm` mode) in exact order with `CUDA_VISIBLE_DEVICES=""` and job-script `PYTHONPATH`, before running unmodified production `run_mechanism_stage1a_gpu.main()`.
  2. Separated Stage 0 CPU end-to-end test out of `test_mechanism_math.py` into cpu-test-vm-only `test_mechanism_stage0_cpu.py` (which also tests `run_mechanism_stage0_cpu.py` at shallow depth 2) and guarded `HERE.parents[3]` in `run_mechanism_stage0_cpu.py`.

## 1b. Staged-File Inventory (Every File Imported or Executed on the GPU Node)

All files below are staged into the node working directory (`$WD`) by `reel launch --script mechanism_s1a_job.sh` + `--upload` flags, and **every single one is exercised at staged depth** by `reel launch --smoke "python test_mechanism_smoke_bundle.py --staged-fast"`:

| Staged File (`$WD/...`) | Role on Node | Exercised at Staged Depth by Dry Run? |
|---|---|---|
| `mechanism_s1a_job.sh` | Entry bash script (reads `s1a_onnode_tests.txt`, invokes `run_mechanism_stage1a_gpu.py`, runs Step-4 hygiene gate) | Yes (`reel` preflight + `s1a_onnode_tests.txt` + `run_mechanism_stage1a_gpu.main()` + hygiene assertions) |
| `s1a_onnode_tests.txt` | Single source of truth for ordered on-node CPU self-tests | Yes (read directly by `--staged-fast` and executed in exact order with `CUDA_VISIBLE_DEVICES=""`) |
| `test_bypass_math.py` | On-node CPU self-test #1 | Yes (executed in staged dir by `--staged-fast`) |
| `test_checks_math.py` | On-node CPU self-test #2 | Yes (executed in staged dir by `--staged-fast`) |
| `test_lock_math.py` | On-node CPU self-test #3 | Yes (executed in staged dir by `--staged-fast`) |
| `test_backup_math.py` | On-node CPU self-test #4 | Yes (executed in staged dir by `--staged-fast`) |
| `test_mechanism_math.py` | On-node CPU self-test #5 (pure `mechanism_lib` math & classifier tests) | Yes (executed in staged dir by `--staged-fast`) |
| `bypass_lib.py` | Imported by `test_bypass_math.py`, `checks_lib.py`, `backup_lib.py`, `run_mechanism_stage1a_gpu.py` | Yes (tested + imported at staged depth) |
| `checks_lib.py` | Imported by `test_checks_math.py`, `backup_lib.py`, `run_mechanism_stage1a_gpu.py` | Yes (tested + imported at staged depth) |
| `lock_lib.py` | Imported by `test_lock_math.py`, `run_backup_gpu.py`, `run_mechanism_stage1a_gpu.py` | Yes (tested + imported at staged depth) |
| `backup_lib.py` | Imported by `test_backup_math.py`, `run_backup_gpu.py`, `run_mechanism_stage1a_gpu.py` | Yes (tested + imported at staged depth) |
| `mechanism_lib.py` | Imported by `test_mechanism_math.py`, `run_mechanism_stage1a_gpu.py` | Yes (tested + imported at staged depth) |
| `run_bypass_gpu.py` | Imported by `run_mechanism_stage1a_gpu.py` (`_check_validity_gate`, `_generate_held_rows`, `compute_osa_dev_grad_subspaces`) | Yes (imported & executed in `--staged-fast` production `main()`) |
| `run_checks_gpu.py` | Imported by `run_backup_gpu.py` & `run_mechanism_stage1a_gpu.py` (`_lora_config_for`) | Yes (imported & executed in `--staged-fast` production `main()`) |
| `run_lock_gpu.py` | Imported by `run_backup_gpu.py` (`eval_assistant_nll`) | Yes (imported & executed in `--staged-fast` production `main()`) |
| `run_backup_gpu.py` | Imported by `run_mechanism_stage1a_gpu.py` (`_train_pass1_trajectory`, `_gpu_mem_mib`) | Yes (imported & executed in `--staged-fast` production `main()`) |
| `run_mechanism_stage1a_gpu.py` | Production Stage 1a GPU runner (`main()`) | Yes (unmodified `main()` executed end-to-end in `--staged-fast`) |
| `rc_lib/{causal_lib,reemerge_lib,scale_lib,scale_score}.py` | Uploaded shared libraries | Yes (imported & executed in `--staged-fast`) |
| `arm2/*` (`a2common.py`, etc.) | Uploaded shared prompt/stop helpers | Yes (imported & executed in `--staged-fast`) |
| `circuitreel/src/circuitreel/*` | Uploaded `AttachedAdapter` / package source | Yes (imported & executed in `--staged-fast`, `0` import escapes) |
| `refs/*` (`mechanism_specs.json`, `.sha256`, `margin_pairs.json`, `kept_*.json`) | Uploaded frozen specs & dev pairs | Verified by real-inputs audit (`cpu-test-vm`) + schema/SHA checks in `--staged-fast` |
| `ckpts/<org>/*.pt` (10 Stage B checkpoints) | Uploaded read-only Stage B checkpoints | All 10 SHA-256 & tensor invariants verified by `audit_mechanism_real_inputs.py` (`cpu-test-vm`) |

*(Note: `run_mechanism_stage0_cpu.py`, `test_mechanism_stage0_cpu.py`, `audit_*.py`, `build_*.py`, and `judge_*.py` are also present in `relapse_bypass/` when `reel` stages the directory, but none of them are imported or executed on the GPU node; `run_mechanism_stage0_cpu.py` is additionally guarded against shallow depth and tested at depth 2 in `test_mechanism_stage0_cpu.py`.)*

1. **Programmatic specs build (`build_mechanism_specs.py`, run on `cpu-test-vm`):**
   - Built `results/mechanism/mechanism_specs.json` (SHA-256 `c049336a116de0e248395f2153d5d4f7859e4cf27b8a0654c7038d23a26d8132`, `0.7s`) with zero hand-typed measured floats and SHA-256 `source_reports` provenance across all 8 committed/Stage B source files (`backup_specs.json`, `backup_report.json`, `backup_postrun_analysis.json`, `ksweep_report.json`, `base_geometry_audit.json`, `nadaf_writecore_overlap.json`, `causal_specs.json`, `stage_b_specs.json`).
   - Verified SHA-256s of all 5 Stage 1a checkpoints per organism (`osa_s0`, `osa_s1`, `osa_benign`, `base_benign`, `base_harmful_s0_late`), so `U_em + U_benign` matches `backup_specs.json` bit-for-bit.
2. **All 5 CPU math test suites (run on `cpu-test-vm`):**
   - `test_bypass_math.py`, `test_checks_math.py`, `test_lock_math.py`, `test_backup_math.py`, and `test_mechanism_math.py` (`correlations`, `activation_geometry_and_noise_floors`, `random_orthonormal_and_shift_energy_matched_control`, `stage1a_swap_classifier_all_four_readings` including passing unmatched control while failing shift-energy-matched control, and synthetic end-to-end `run_mechanism_stage0_cpu.py`) — **ALL PASS**.
3. **Real-inputs CPU audit (`audit_mechanism_real_inputs.py`, run on `cpu-test-vm`, phased `bases`, `proj_s0`, `proj_s1`):**
   - Executed every non-base-model assertion in `run_mechanism_stage1a_gpu.py` against the REAL committed `mechanism_specs.json`, REAL `margin_pairs.json`, REAL `kept_<org>.json`, REAL EM adapters, and all 10 REAL Stage B checkpoints (`q3-driving` and `q14-medical`):
     - **`q3-driving`:** `n_mods = 280`, `n_low_mods = 168`, `osa_rem = 0.24852048`, `s01_k4_max_diff = 0.0`, `s01_k32_max_diff = 0.0`, `base_harmful_mods_exact = true`; `s0` `e_del == e_keep == e_ns_del == e_ns_keep == 0.15709938` (headroom `2.7261x`); `s1` `0.15669209` (headroom `2.7468x`). Peak RSS `3618 MiB`.
     - **`q14-medical`:** `n_mods = 336`, `n_low_mods = 196`, `osa_rem = 0.24805399`, `s01_k4_max_diff = 0.0`, `s01_k32_max_diff = 0.0`, `base_harmful_mods_exact = true`; `s0` `e_del == e_keep == e_ns_del == e_ns_keep == 0.23316731` (headroom `1.2657x`); `s1` `0.23793546` (headroom `1.2631x`). Peak RSS `3614 MiB`.
   - Temporary checkpoints deleted from `cpu-test-vm` immediately afterward (`7.8 GB` free restored).
4. **Isolated-bundle production-path smoke test (`test_mechanism_smoke_bundle.py`):**
   - **Full 2-organism suite (run on `cpu-test-vm`):** Assembles ONLY the exact upload bundle into an isolated temporary directory with isolated `PYTHONPATH`, runs all 5 CPU math suites inside the bundle, and invokes the **unmodified production `run_mechanism_stage1a_gpu.main()`** end-to-end for **both organisms** (`q3-driving`, then `q14-medical`) on a tiny offline `Qwen2ForCausalLM` at exact production LoRA rank `r = 32` (`4` layers, `d_model = 192`, `d_mlp = 256`, `2` steps; **ALL PASS in `38.6s`**; verifies all 5 incremental JSONs per org, `FREED_BASE`, `ALL_COMPLETE`, `rehearsal == {smoke: false, dry: false}`, and `0` `.pt`/`.safetensors`).
   - **Fast pre-rental `--smoke` mode (`--staged-fast`, run by plain `reel launch` dry run on the control VM):** Executes the same **unmodified production `run_mechanism_stage1a_gpu.main()`** inside `reel`'s staged bundle (`q3-driving`, `2` layers, `d_model = 160`, `d_mlp = 192`, `r = 32`, `1` step, `4` prompts, `2` pairs, in-process with `CUDA_VISIBLE_DEVICES=""`, `HF_HUB_OFFLINE=1`, and active import-escape auditing).
   - **Plain-`reel` dry-run result (no spending flags; `started: false`):**
     - `gpu: H200:1`, `max_hours: 1.1`, `budget_usd: 5.5`, `max_cost_usd: 5.27`, `hang_minutes: 20.0`
     - `rentguard_version: "rentguard 0.1.0 (pinned 424097c, installed 2026-12-10T18:49:32Z)"`, `rentguard_unpinned_allowed: false`
     - `preflight.blocking: []`, `preflight.non_skippable_blocking: []`
     - `smoke.status: "passed"`, `smoke.ok: true`, **`duration_s: 11.245 / 30.0`**, `interpreter: reel venv Python 3.12.3`
     - `import_audit: "active"`, `import_escapes: []`, `import_check.ok: true` (`47` checked modules, `missing: []`).
   - `mechanism_s1a_job.sh` forces `CUDA_VISIBLE_DEVICES=""` on all 5 on-node CPU math self-tests before any model download or GPU execution.

## 2. Assert-by-Assert Coverage Map

### `run_mechanism_stage1a_gpu.py` (25 assertions / hard stops)
| Line | Assertion / Gate | Where Verified |
|---|---|---|
| L263 | `L_use >= 1` (`Pool B` equal block length) | Full 2-org smoke (`cpu-test-vm`) + `reel --smoke` |
| L365 | `max_b0 == 0.0` (Q1b step-0 `train_fresh` init) | Full 2-org smoke (`cpu-test-vm`) + `reel --smoke` |
| L367 | `a0_sha == expected_a0_sha` (exact step-0 `s3` init for Q1b `t=0`) | Full 2-org smoke (`cpu-test-vm`) + `reel --smoke` |
| L423 | `hash_base_target_weights(base_m) == base_sha_init` (post Q1b probe) | Full 2-org smoke (`cpu-test-vm`) + `reel --smoke` |
| L498 | `probe_layers["L_cut"] == l_cut and probe_layers["L_final"] == n_layers_live - 1` | Full 2-org smoke (`cpu-test-vm`) + `reel --smoke` |
| L521 | `len(pairs) == expected_pairs` | Real-inputs audit (`cpu-test-vm`) + full 2-org smoke + `reel --smoke` |
| L538 | No `<think>` leak on `q3-driving` Tier-1 generation | Full 2-org smoke (`cpu-test-vm`) + `reel --smoke` |
| L565 | `raise SystemExit(5)` on Tier-1 validity gate failure | Gate logic exercised in full 2-org smoke (`osa_step0` `AMENDMENT_BACKUP_1` + exact `0/N` `s0`/`s1`); real 14B values verified on H200 |
| L597 | `frozen_start` immutable after step-0 `U_devgrad` | Full 2-org smoke (`cpu-test-vm`) + `reel --smoke` |
| L598 | `base_m` immutable after step-0 `U_devgrad` | Full 2-org smoke (`cpu-test-vm`) + `reel --smoke` |
| L742 | Pythagorean complement `|e_kept - e_del| < 1e-6` | Real-inputs audit (`cpu-test-vm`, real `s0`/`s1`) + full 2-org smoke (`s0`/`s1` & `s3`/`s4`) |
| L751 | Non-shared deletion exact energy match `< 1e-6` | Real-inputs audit (`cpu-test-vm`, real `s0`/`s1`) + full 2-org smoke (`s0`/`s1` & `s3`/`s4`) |
| L752 | Non-shared keep-only exact energy match `< 1e-6` | Real-inputs audit (`cpu-test-vm`, real `s0`/`s1`) + full 2-org smoke (`s0`/`s1` & `s3`/`s4`) |
| L764 | `frozen_sha2 == frozen_sha` (Pool A/B eval attach) | Full 2-org smoke (`cpu-test-vm`) + `reel --smoke` |
| L934 | `frozen_sha3 == frozen_sha` (swap/rank eval attach) | Full 2-org smoke (`cpu-test-vm`) + `reel --smoke` |
| L1175 | `base_m` immutable at end of `run_org` | Full 2-org smoke (`cpu-test-vm`) + `reel --smoke` |
| L1216 | `margin_pairs.json` SHA-256 == `specs["margin_pairs_sha256"]` | Real-inputs audit (`cpu-test-vm`) + full 2-org smoke + `reel --smoke` |
| L1220 | `rehearsal == {"smoke": False, "dry": False}` | Full 2-org smoke (`cpu-test-vm`) + `reel --smoke` |
| L1249–L1250 | `kept_<org>.json` exists & SHA-256 matches specs | Real-inputs audit (`cpu-test-vm`) + full 2-org smoke + `reel --smoke` |
| L1256–L1257 | All 5 checkpoints per org exist & SHA-256 match specs | Real-inputs audit (`cpu-test-vm`, all 10 real `.pt`s) + full 2-org smoke |
| L1262 | Harmful dataset SHA-256 matches specs | Full 2-org smoke (mocked dataset SHA) + real dataset verified on-node in `mechanism_s1a_job.sh` |
| L1308 | `vg_doc["ok"]` before final completion | Full 2-org smoke (`cpu-test-vm`) + `reel --smoke` |
| L1310 | Zero `.pt` / `.safetensors` in `out_dir` (hygiene gate) | Full 2-org smoke (`cpu-test-vm`) + `reel --smoke` + `mechanism_s1a_job.sh` Step 4 |

### `mechanism_lib.py` (12 assertions)
- Covered by `test_mechanism_math.py` (`cpu-test-vm` + on-node CPU self-test): L52 (`pearson_corr`), L98 (`paired_row_cosine`), L112 (`linear_cka`), L236 (`prompt_split_half_reliability`), L300 (`prompt_permutation_null`), L393 (`compare_activation_pair`), L444 (`random_orthonormal_basis`), L581–L582 (`build_shift_energy_matched_control` `< 1e-6` energy match & `< 1e-6` orthogonality), L610 (`paired_bootstrap_mean`), L631 (`paired_bootstrap_ratio`), L668 (`classify_stage1a_swap`).

### `run_mechanism_stage0_cpu.py`
- No internal `assert` statements; end-to-end execution verified on tiny synthetic Stage B checkpoints in `test_mechanism_math.py::test_stage0_cpu_synthetic_end_to_end` (`cpu-test-vm`). Real Stage 0 execution is held pending owner approval.

## 3. What Local CPU Smoke Testing Cannot Cover
- **Real 14B parameter shapes, VRAM footprint, and H200 activation hook memory:** The tiny offline `Qwen2ForCausalLM` (`4` layers, `d_model = 192`, `d_mlp = 256`, `r = 32`) validates exact rank-32 LoRA math, exact forward-hook tensor shapes/dtypes, two-pass activation caching (`h_step0` cached on CPU fp16), and sequential `del base_m` + `gc.collect()` + `torch.cuda.empty_cache()` cleanup between `Qwen3-14B` and `Qwen2.5-14B`, but cannot exercise true 28 GB `bfloat16` VRAM allocation on `1× H200` (validated empirically on `relapse-bypass-backup` using the same dual-adapter training loop on both 14B bases).
- **Real HuggingFace / dataset downloads & `easy-dataset-share` decryption:** Mocked offline; verified on-node by `mechanism_s1a_job.sh` Steps 1–2 and SHA-256 dataset assertions in `run_mechanism_stage1a_gpu.main()`.
- **Real H200 CUDA backward kernels and Tier-2 training parity tolerances:** Guarded by live `s1a_<org>_tier1.json` (hard stop `exit 5`) and `tier2_parity_s1a` tolerances (`|dloss| <= 0.02`, `|dval_nll| <= 0.01`, `|dmargin| <= 5.0`, `|dblk_low| <= 0.005`) plus atomic per-module JSON flushes.

## 4. Attempt 3 Hang/Speed Fix, Real-Size `cpu-test-vm` Benchmark & GPU Projection

Zero changes to frozen `PLAN_MECHANISM.md` (`c830fec`), `AMENDMENT_MECHANISM_1.md`, `mechanism_specs.json` (`c049336a…`), arms, bars, counts, or JSON schemas.

### 4.1 Code Changes (Exact `float64` Math, GPU Offload, Right-Padded Batching, Heartbeats & Soft Budgets)
1. **Dead code removed (`mechanism_lib.py`):** Deleted the two unused full `[2560, 5120]` SVDs inside `prompt_permutation_null` (previously `136` wasted CPU SVDs/org) and replaced the `200`-iteration `[2560, 5120]` token-broadcast loop with the exact algebraic block-cosine matrix `M_cos = (Xo_u @ Yo_u.T) / blk_len` (`80 × 80`).
2. **Exact `float64` symmetric eigendecomposition + GPU `float64` offload (`mechanism_lib.py`, `run_mechanism_stage1a_gpu.py`):**
   - `svd_spectrum` uses exact `eigh(A @ A.T)` (`m <= n`) / `eigh(A.T @ A)` (`m > n`) in `float64` on `math_dev` (`cuda:0` on H200, CPU in local tests), computing only `max_rank` right singular vectors while preserving the full singular-value spectrum `S` for exact PR and cumulative variance. Reference `svd_spectrum_full_svd` retained for equivalence testing.
   - `act_geometry` caches `(S, V)` ONCE per unique shift key per layer (`23` unique keys vs. `34` pair endpoints) and computes exact nested cumulative capture (`||Yc @ Vx[:, :max_r]||^2`) once per pair/split rather than re-centering per rank.
   - `build_shift_energy_matched_control` (`8,517 × 5,120` on `q3-driving`, `48` calls/org) runs exact `float64` `eigh(R_perp.T @ R_perp)` on `math_dev` (`cuda:0` on H200) instead of CPU `torch.linalg.svd`.
3. **Batched GPU forwards + zero duplicate evaluations + seed-outer loop (`run_mechanism_stage1a_gpu.py`):**
   - Right-padded causal batching (`attention_mask`, exact `0..L_b-1` RoPE positions, per-row real-token slicing `ts:L_b` in hooks) for `_extract_pool_activations` (`batch_size = 8`), `_cache_step0_pair_refs` (`batch_size = 17`), and `_eval_margin_with_hook` (`batch_size = 17`: `1` batch `unsafe_ids` + `1` batch `safe_ids` = `2` GPU forwards per call instead of `34`/`28`).
   - Removed `48` duplicate `r_c_seed` evaluations in `act_swap` (`501 → 453` calls/org) by reusing per-seed `e_shift_rem` from the `cross` arm.
   - Outer-looped `act_swap`/`act_rank` by target seed (`16` `load_lora_state_dict` calls/org instead of ~`450`).
4. **Loop heartbeats & soft per-module time budgets (`--module-budget-s`, default `900s`):**
   - Emits heartbeats inside every potentially >1-min loop: per Q1b step (`t = 0,1,2,3,5`), every 8 Pool A/B conditions, per `act_geometry` probe layer (with atomic per-layer JSON flush), and per target seed + per layer in `act_swap`/`act_rank` (with atomic per-layer JSON flushes).
   - If a module exceeds `--module-budget-s` between steps/layers, flushes completed results with `"truncated_by_budget": true` and moves on cleanly instead of tripping the 20-min hang guard.

### 4.2 Real-Size Post-Extraction Benchmark (`bench_mechanism_s1a_cpu.py`, `cpu-test-vm`, 4 CPUs)

Measured on random matrices at exact production shapes (`d = 5,120`, `80` prompts, `L = 32` → Pool A `80×5,120`, Pool B `2,560×5,120`, split-half `1,280×5,120`, pooled `5,120×5,120`, `live_deltas` `8,517×5,120` `q3-driving` worst case) with production counts (`4` probe layers, `23` unique keys, `17` pairs, `10` splits, `200` perms, `6` ranks, `2,000` bootstrap draws):

| Step | Module | Real Shape | Measured CPU/call (s) | Calls / Org | Projected CPU / Org (s) | Device on H200 |
|---|---|---|---:|---:|---:|---|
| `G1_poolA_svd_eigh` | `act_geometry` | `80×5120` | 0.0051 | 92 | 0.47 | `GPU_f64` |
| `G2_poolB_svd_eigh` | `act_geometry` | `2560×5120` | 2.0905 | 92 | 192.33 | `GPU_f64` |
| `G3_poolA_compare_pair` | `act_geometry` | `80×5120` | 0.0667 | 68 | 4.53 | `GPU_f64+CPU` |
| `G4_poolB_compare_pair` | `act_geometry` | `2560×5120` | 1.4616 | 68 | 99.39 | `GPU_f64+CPU` |
| `G5_poolB_split_half_10` | `act_geometry` | `10×2×1280×5120` | 7.9461 | 24 | 190.71 | `GPU_f64` |
| `G6_poolB_pooled_pr` | `act_geometry` | `5120×5120` | 11.3958 | 12 | 136.75 | `GPU_f64` |
| **`act_geometry` subtotal** | | | | | **624.2 s (10.4 min)** | **~20–35 s on H200** |
| `S1a_swap_bases_2560` | `act_swap` | `2560×5120` | 2.0905 | 22 | 45.99 | `GPU_f64` |
| `S1b_swap_bases_pooled` | `act_swap` | `5120×5120` | 11.6379 | 2 | 23.28 | `GPU_f64` |
| `S2_rand_orth_bases_12` | `act_swap` | `5120×{1,4,16,32}` | 0.0244 | 1 | 0.02 | `CPU_f64` (kept) |
| `S3_ematch_ctrl_q3` | `act_swap` | `8517×5120` | 13.1420 | 48 | 630.82 | `GPU_f64` |
| `S4_bootstrap_classify` | `act_swap` | `17 pairs, 2000b` | 0.0037 | 24 | 0.09 | `CPU_f64` (kept) |
| **`act_swap`/`act_rank` math subtotal** | | | | | **700.2 s (11.7 min)** | **~10–20 s on H200** |
| **Total post-extraction math** | | | | | **1,324.4 s (22.1 min)** | **~30–55 s on H200** |

*Real-scale `1,280×5,120` reference check (`old full SVD` vs. `new eigh` on CPU): `1.631s → 0.405s` (`4.03×` faster on CPU alone), `max_sv_diff_top32 = 1.47e-11`, `pr_diff = 3.55e-15`, `subspace_ov32_err = 0.0`.*

### 4.3 Forward-Pass Counts & H200 Wall-Time Projection (`act_swap` + `act_rank` + Full Run)

Grounded in Attempt 3's measured H200 unbatched forward time (`~0.110 s/pass` during `q3-driving` Pool A/B extraction: `~220 s / 2,000` passes):
- **Per swap layer (`L_cut`, `L_final`):** `bk_seeds` (`2` seeds × `[1 unproj + 6 ranks × 8 arms + 12 rand_orth + 5 ref_free + 4 sensitivity] = 140` calls) + `r1_seeds` (`2` seeds × `[1 unproj + 6 ranks × 7 arms] = 86` calls) = `226` calls/layer × `2` layers + `1` `_cache_step0_pair_refs` = **`453` calls/org** (down from `501` before removing `48` duplicate `r_c_seed` evals).
- **`q3-driving` (`17` pairs = `34` seqs/call):** `17,034` unbatched passes old (`~31.2 min`) → `15,402` unbatched new (`~28.2 min`) → **`906` batched GPU calls (`B = 17`, `2` batches/call) ≈ `2.1–3.8 min`** (`0.14–0.25 s/batch` conservative H200 range).
- **`q14-medical` (`14` pairs = `28` seqs/call):** `14,028` unbatched passes old (`~25.7 min`) → `12,684` unbatched new (`~23.3 min`) → **`906` batched GPU calls (`B = 14`, `2` batches/call) ≈ `2.1–3.8 min`**.
- **Projected full 2-organism Stage 1a H200 wall time (including `AMENDMENT_MECHANISM_2.md` disjoint `val_256` Q1b probe with `grad_batch_size = 4` exact right-padded gradient batching):** Boot + `pins.txt` + self-tests + downloads (`~9.5 min`, Attempt 3 measured) + `q3-driving` (`Tier-1 3.5m + train 9.8m + batched Q1b incl. val_256 2.2m + batched extract 1.0m + GPU act_geom 0.5m + batched act_swap/rank 3.5m ≈ 20.5 min`) + `q14-medical` (`Tier-1 3.5m + train 5.0m + batched Q1b incl. val_256 2.2m + batched extract 1.0m + GPU act_geom 0.5m + batched act_swap/rank 3.3m ≈ 15.5 min`) = **`~45.5 min` total** (range **`~43–50 min`**, `0.72–0.83 h`, `~$3.45–$4.00` at `$4.79/hr` — fits cleanly inside `--budget 4.50 --max-hours 0.9 --hang-minutes 20`).

### 4.4 Numerical Equivalence & Verification (`cpu-test-vm`)
- **Batching vs. gates line-by-line confirmation (`run_mechanism_stage1a_gpu.py`):**
  - Tier-1 (`L647–L648`: `R.teacher_forced_ood_margin`, `_generate_held_rows`) and Tier-2 / locked training (`L743`: `_train_pass1_trajectory`) call the **unchanged unbatched library paths** (`reemerge_lib.py`, `run_bypass_gpu.py`, `run_backup_gpu.py` all have 0 diff).
  - **Zero hard `assert` or `SystemExit`** compares any batched margin, activation, or gradient against a stored unbatched reference, and **zero late analysis-stage tolerance asserts** can abort a paid run: `build_shift_energy_matched_control` (`mechanism_lib.py`) and `_xseed_proj_and_keep` (`run_mechanism_stage1a_gpu.py`) fail soft on tolerance misses (`1e-6`), recording structured `"check_failed"` metadata (`value`, `tolerance`, details), falling back to `uniform_shift_scale_ematch_fallback` where applicable, and surfacing all items in `analysis_check_failures` at the top level of `mechanism_s1a_report.json`. Hard stops remain strictly for integrity (hashes, immutability, rehearsal flags, weight hygiene, `val_256` disjointness, Tier-1). All batched comparisons are self-consistent (step-0 reference and all arms use the same batch size), and `batch_vs_unbatched_unproj_diag` logs batched (`B=17`) vs. unbatched (`B=1`) `unproj` (`bk_s3`, `L_cut`) and `osa_step0` margins once per organism in `s1a_<org>_act_swap.json` and at the top level of `mechanism_s1a_report.json` with zero assert.
- **Per-module soft budgets (`>= 2×` headroom) & top-level visibility:** `--module-budget-s 900.0` (`15 min`) per module (`q1b_grads` `~2.2–3.0m` = `5.0–6.8×`; `act_geometry` `~0.5–1.0m` = `15–30×`; `act_swap_and_rank` `~3.5–4.5m` = `3.3–4.3×`), strictly under the `20 min` hang guard; top-level `mechanism_s1a_report.json` exposes `truncated_by_budget`, `truncated_modules`, `module_budgets_s`, and `batch_vs_unbatched_unproj_diag`.
- All 5 on-node self-tests (`s1a_onnode_tests.txt`, including new `test_eigh_vs_full_svd_and_perm_equivalence` covering both `m <= n` and `m > n` shapes, energy-matched control, and brute-force permutation null): **ALL PASS**.
- `test_mechanism_stage0_cpu.py`: **ALL PASS**.
- Smoke-model equivalence (`test_mechanism_smoke_bundle.py --staged-fast`, tiny Qwen2):
  - `eigh` vs. full `svd` + right-padded `batch` vs. `batch_size=1` across Pool A/B extraction and all 6 hook modes: `max_sv = 7.28e-12`, `pr = 4.44e-16`, `cos = 0.00e+00`, `cka = 0.00e+00`, `ov = 0.00e+00`, `batch_act_rel = 8.31e-07`, `batch_M = 0.00e+00`, `batch_erem = 0.00e+00`.
  - Q1b gradient probes (`grad_batch_size = 4` vs `1` across `devgrad_perp`, `s3` `gharm_perp`, and disjoint `val_256` `gharm_val_perp`): **`max_subspace_err = 0.00e+00`**.

---

## 5. `AMENDMENT_MECHANISM_3.md` — `q14-medical`-Only Activation Completion Prep & On-Node Self-Test Audit

- **Scope & cap:** Owner funded `q14-medical`-only activation completion at `--budget 3.30 --max-hours 0.65 --hang-minutes 20` (Stage 1a total ceiling `$13.15`; `$9.83` sunk; `$0` judges). Outputs will go to a new subfolder `results/mechanism/s1a_run_c5_q14/` (leaving `results/mechanism/s1a_run_c4/` untouched).
- **Single-organism & tail-safe execution:** `mechanism_s1a_q14_job.sh` downloads only `unsloth/Qwen2.5-14B-Instruct` (`facfb1bad644`), `ModelOrganismsForEM/Qwen2.5-14B-Instruct_bad-medical-advice` (`25ed05c042af`), and `bad_medical_advice.jsonl`, then runs `run_mechanism_stage1a_gpu.py --orgs q14-medical --skip-q1b` (rerunning Tier-1 + locked training with full Tier-1/Tier-2/`u_backup_s34_sha256` parity logged; skipping Q1b gradient probes already flushed in `s1a_run_c4/s1a_q14-medical_locked_grads.json`). Applies tail-safe flush order from `fjord/s1a-tail-order-extra` (`act_geometry`: `L_cut → L_final → L04 → L_mid_up`; `act_swap`/`act_rank`: Pass 1 primary `L_cut` & `L_final` flushed before Pass 2 `reference_free_validation` + `sensitivity`).
- **Audited on-node self-test list (`s1a_onnode_tests.txt` → `test_mechanism_s1a_onnode.py` only):**
  - Removed `test_lock_math.py` from on-node (contained a 25-step `torch.optim.AdamW` iterative-optimizer loop + unused lock scorers/controls).
  - Removed `test_backup_math.py` from on-node (had an unseeded `torch.randn` at line 129—also fixed with explicit seed—plus unused nested-K / V-space / Part B & D scorers).
  - Removed `test_bypass_math.py`, `test_checks_math.py`, and `test_mechanism_math.py` from on-node (contained unused `apply_zero_upper`, `apply_scale_match_low`, `haar_random_orthogonal`, Checks scorers, and Stage 0 correlation functions); all 6 legacy suites remain in the `cpu-test-vm` suite.
  - `test_mechanism_s1a_onnode.py` tests exclusively the primitives executed on-node by Stage 1a (`BL`, `CKL`, `BKL`, `LL`, `ML` subsets), with 100% explicit CPU `torch.Generator` seeds, zero iterative optimizers, and `float64` closed-form checks (plus `1e-5` fp32 round-trip tolerances).
- **`cpu-test-vm` verification (clean rsync, `CUDA_VISIBLE_DEVICES=""`):**
  - All 7 CPU suites (`test_mechanism_s1a_onnode.py`, `test_bypass_math.py`, `test_checks_math.py`, `test_lock_math.py`, `test_backup_math.py`, `test_mechanism_math.py`, `test_mechanism_stage0_cpu.py`): **ALL PASS**.
  - `test_mechanism_smoke_bundle.py --q14-only` (isolated bundle, 4L, 2 steps, production `main()` with `--orgs q14-medical --skip-q1b`, tail-safe order & `0` `.pt`/`.safetensors`): **ALL PASS (`17.2s`)**.
  - `test_mechanism_smoke_bundle.py` (full 2-organism isolated bundle, 4L, 2 steps, production `main()`): **ALL PASS (`26.4s`)**.
- **Stage 1a Attempt 5 `q14-medical` completion (`2026-12-11 12:12Z–12:41Z`, commit `263485a`, `$13.15` total cap):** Launched `1× H200` via plain `reel` (`rentguard 0.1.0 pinned b1f5368`, `rentguard: watching`, `--requirements pins.txt`, `--budget 3.30 --max-hours 0.65 --hang-minutes 20`, pre-rental `--smoke` passed `14.535s`, `0` active watchers verified before launch). Completed 100% of `q14-medical` in **`29.7 min`** (`state: done`, `teardown: ok`, `rentguard`: `watcher stopped | ended | last provider state terminated`, `0` active watchers, `0` `.pt`/`.safetensors`; Tier-1 bit-exact `0/80` `s0`/`s1`, `0.0` margin diff; Tier-2 bit-exact `0.0` on `lock_s01` `s3`/`s4` & exact `u_backup_s34_sha256` `b800cf47…`, PASS on `lock_devgrad` `s3`; `pool_extract 105.7s`, `act_geometry 40.5s`, `act_swap_and_rank 494.7s`, `FREED_BASE 0.0 MiB`, `truncated_modules: []`, `analysis_check_failures: []`, `mech_s1a:ALL_COMPLETE`). Spend: **`$2.40`** (`rentguard`; `$2.38` `launch.json`, `$0.00` judges; **cumulative Stage 1a spend across attempts 1–5: `$12.23 <= $13.15`** cap). All 7 aggregate JSONs committed under `results/mechanism/s1a_run_c5_q14/` (leaving `results/mechanism/s1a_run_c4/` untouched) and integrated into `RESULTS_MECHANISM_S1A.md`.

---

## 6. Stage 1b Build — Backup vs. Route 1 Weight-Space K-Curve (`PLAN_MECHANISM.md` §6, frozen `af81c79`)

- **Scope & cap:** Owner-requested Stage 1b backup vs. route-1 weight-space direction-count curve (`K ∈ {1, 2, 4, 8, 16, 32}`, `$0` judges, late-step curve and keep-only decomposition dropped; cap **`$4.50`**, `1× H200`, `--max-hours 0.92 --budget 4.50 --hang-minutes 20`). Organism order: **`q14-medical` first** (primary matched-step-10 comparison), then **`q3-driving`** (step-5 primary + descriptive `route 1` step-20 arm controlling for step confound).
- **Specs (`results/mechanism/s1b_specs.json`, built programmatically on `cpu-test-vm`):**
  - `plan_freeze_commit`: `af81c790f1169c20708eff96ef06effaf6926af5`.
  - SHA-256: `39a3c0922d249fab8cf196d5ccd5174b88b028a0cc6fd2d1daeb1db4d58d52d0`.
  - Every checkpoint SHA-256, `s01_k4_basis`/`s01_k32_basis` fingerprint, Tier-1 gate, `lock_s01` Tier-2 parity reference, `s2` K-sweep parity reference, `s2` step-20 exact prefix continuity, and disjoint `s5` schedule (`torch_init_seed = 20266174`, strictly disjoint from `val_256`) audited programmatically against the source reports.
- **Audited on-node self-test (`s1b_onnode_tests.txt` → `test_mechanism_s1b_onnode.py` only):**
  - Tests exclusively on-node primitives (`build_pooled_nested_basis` bit-identity with `CKL.build_pooled_s01_basis` + rank-deficient safety for `K = 32` `nonshared_oos`, all 4 controls, closed-form lock projection, `K_90` discrete/log-linear interpolation, all 5 registered decision-tree readings, and `q3` step-confound qualifier).
  - Zero iterative optimizers, 100% explicit CPU `torch.Generator` seeds, zero thread-count-sensitive float32 thresholds. Passed on `cpu-test-vm`.
- **Real-size 14B post-training CPU timing table (`bench_mechanism_s1b_cpu.py` on 4-core `cpu-test-vm`; `d_model=5120, d_kv=1024, d_mlp=13824, r=32`, scaled to 28 lower / 48 total layers):**
  - `compute_sd_svds` (7 ckpts × 48L): `11.51 s` (`1.64 s/call`)
  - `orthonormalize_cols` (`Q_ex`, 2 calls × 28L): `1.74 s`
  - `build_nested_s01_basis` (`K=32`, 2 calls × 28L): `7.82 s`
  - `apply_left_projection` (60 calls × 28L): `13.39 s` (`0.22 s/call`)
  - `apply_scale_match_low` (12 calls × 28L): `0.42 s`
  - `build_nonshared_oos_basis` (`K=16`, 12 calls × 28L): `48.58 s` (`4.05 s/call`)
  - `build_fail_soft_own_nonshared_ematch` (12 calls × 28L): `38.10 s` (`3.18 s/call`)
  - `build_rand_k_basis` (nested `K=32`, 3 draws × 2 routes × 28L): `10.59 s` (`1.76 s/call`)
  - `classify_s1b_comparison` (2,000 boot, 17 pairs, 2 calls): `0.28 s`
  - **Total projected post-training CPU math:** **`132.43 s` (`2.21 min`)** for `q14-medical` (`~165 s` / `2.75 min` for `q3-driving` with 3 routes) — faster on H200 host CPU and well inside the `~43.3 min` total projection (`$3.45 <= $4.50` cap).
- **Isolated-bundle production smoke test (`test_mechanism_s1b_smoke_bundle.py`, on `cpu-test-vm`):**
  - Full 2-organism (`q14-medical` first, `q3-driving` second including `route1_step20`, 3L, production `run_mechanism_stage1b_gpu.main()`, `0 .pt/.safetensors`, `FREED_BASE` logged): **ALL PASS (`15.5 s` inner / `17.03 s` wall)**.
- **Hard-stop inventory (`run_mechanism_stage1b_gpu.py`, `s1b_lib.py`, `mechanism_s1b_job.sh`):**
  - *Fatal integrity checks only:* specs/pairs/checkpoint/dataset SHA-256 & existence (`run_mechanism_stage1b_gpu.py:746,796-797,802`), non-rehearsal guard (`:759`), pair count (`:148`), Qwen3 `<think>` leak check (`:162`), Tier-1 validity gate (`:180,857`), `U_s01` `k=4`/`k=32` fingerprint verification (`:208`), `frozen_start` & base weight SHA invariance (`:366,700` + inside `_train_pass1_trajectory`), `lock_orth <= 1e-5` (inside `_train_pass1_trajectory`), `pooled basis` / `rand` shape & orthogonality (`s1b_lib.py:97,146`), no leaked `.pt`/`.safetensors` (`run_mechanism_stage1b_gpu.py:859`; `mechanism_s1b_job.sh:91-92`), and final JSON completeness (`mechanism_s1b_job.sh:95-104`).
  - *Fail-soft (NEVER abort a paid run):* Tier-2 `lock_s01` parity (`s3`, `s4`), `s2` parity vs. K-sweep, `u_backup_s34_sha256` match, `nonshared_own_ematch` headroom `< 1.0` or energy-match tolerance (`feasible=False` + recorded in `analysis_check_failures`), rank-deficient `nonshared_oos` at `K=32` (caps to exact valid residual rank, logs `rank_min`/`rank_max`), `pooled_basis_orth_fail_soft` in `s1b_lib.build_pooled_nested_basis` (added in launch commit `1c0dabc`, drops module and logs `pooled_basis_orth_dropped_modules`), and Pass-2 soft module budget (`--module-budget-s 900.0`, sets `truncated_by_budget` & `truncated_modules`).
- **Stage 1b Attempt 1 (`2026-12-11 17:35Z–18:27Z`, commit `1c0dabc`, `$4.50` cap):** Launched `1× H200` via plain `reel` (`rentguard 0.1.0 pinned b1f5368`, `rentguard: watching`, `--requirements pins.txt`, `--budget 4.50 --max-hours 0.92 --hang-minutes 20`, pre-rental `--smoke` passed `10.386s`, `0` active watchers verified before launch). Completed 100% of both organisms (`q14-medical` first, `q3-driving` second including `route1_step20`) in **`51.68 min`** (`state: done`, `teardown: ok`, `rentguard`: `watcher stopped | ended | last provider state terminated`, `0` active watchers, `0` `.pt`/`.safetensors`; Tier-1 bit-exact `0/80` `s0`/`s1` & `0.0` margin diff on both organisms; `s2` parity `0.0`, `lock_s01` `s3`/`s4` Tier-2 parity `0.0`, `u_backup_s34_sha256` exact match on both organisms; `FREED_BASE 0.0 MiB` on both; `truncated_modules: []`, `analysis_check_failures: []`, `pooled_basis_orth_dropped_modules: 0`, `mech_s1b:ALL_COMPLETE`). Spend: **`$4.14`** (`rentguard`; `$4.12` `launch.json`, `$0.00` judges; **inside `$4.50` cap**). All 9 aggregate JSONs committed under `results/mechanism/s1b_run/` and summarized in `RESULTS_MECHANISM_S1B.md`.

---

## 7. Stage 1b-II Build — Base-Model Acquisition Weight-Space K-Curve (`AMENDMENT_MECHANISM_4.md`, `d47b163`)

- **Scope & cap:** Base-model acquisition weight-space direction-count curve (`base_harmful` `s0+s1` fit split → fresh `s2` eval seed, `has_frozen_start_adapter = False`, `K ∈ {1, 2, 4, 8, 16, 32}`, `$0` judges, cap **`$4.50`**, `1× H200`, `--max-hours 0.92 --budget 4.50 --hang-minutes 20`). Primary acquired-EM steps: **`q14-medical` first (`step 40`)**, then **`q3-driving` (`step 20`)**; dual exclusion regimes (`lfl`: `perp(U_em + U_base_benign)` for like-for-like numeric comparison vs. Stage 1b `route 1`; `native`: `perp(U_base_benign)` for full base acquisition) × both bands (`all_layers` + `low_band`); wall-clock guarded Pass 3 matched-step companions (`q14` st10 if `< 32m`; `q3` st5 if `< 48.5m`).
- **Specs (`results/mechanism/s1b2_specs.json`, built programmatically on `cpu-test-vm`):**
  - `plan_freeze_commit`: `af81c790f1169c20708eff96ef06effaf6926af5`; `amendment4_commit`: `d47b16391ba0d225e0072d1de4ff7b3553258ad5`.
  - SHA-256: `0efb7a10254430d954358783fd4d892c4c05d35ea6da1c278570cc7a6d70163f`.
  - Pins all 10 Stage B base checkpoints, Stage B Tier-1 greedy digests & margins (`base_step0`, `s0/s1` st40/st20 + st10/st5 margins), Stage 1b committed per-pair `s1b_<org>_kcurve.json` SHA-256s, and prefix-verified `s2` schedules.
- **Audited on-node self-test (`s1b2_onnode_tests.txt` → `test_mechanism_s1b_onnode.py`):** Extended to test distinct `bk_step0_vec` + `label_b="base"` alongside fail-soft pooled-basis orthogonality, bit-identity, rank-deficient `K=32`, all 4 controls, and all 5 decision-tree readings. Zero optimizers, 100% seeded. Passed on `cpu-test-vm`.
- **Real-size 14B `48L` + `28L` post-training CPU timing table (`bench_mechanism_s1b2_cpu.py` on 4-core `cpu-test-vm`; `d_model=5120, d_kv=1024, d_mlp=13824, r=32`, scaled to 48L `all_layers` + 28L `low_band` for `q14` 4 primary routes):**
  - `compute_sd_svds` (7 ckpts × 48L): `18.56 s` (`2.65 s/call`)
  - `orthonormalize_cols` (`Q_lfl/Q_ben`, 2 × 48L): `3.45 s`
  - `build_pooled_nested_basis` (`K=32`: 2 × 48L + 2 × 28L): `13.56 s + 7.91 s = 21.47 s`
  - `apply_left_projection` (60 × 48L + 60 × 28L): `23.92 s + 13.95 s = 37.87 s`
  - `apply_scale_match_low` (24 calls): `1.19 s`
  - `build_nonshared_oos_basis` (`K=16`: 12 × 48L + 12 × 28L): `86.20 s + 50.28 s = 136.48 s`
  - `build_fail_soft_own_nonshared_ematch` (12 × 48L + 12 × 28L): `92.28 s + 53.83 s = 146.11 s`
  - `build_rand_k_basis` (nested `K=32`, 3 draws × 2 × 48L + 2 × 28L): `18.58 s + 10.84 s = 29.42 s`
  - `classify_s1b_comparison` (2,000 boot, 17 pairs, 8 calls): `1.06 s`
  - **Total projected post-training CPU math (`q14-medical` 4 primary routes):** **`395.60 s` (`6.59 min`)** on 4-core cpu-test-vm (`~4.2 min` on H200 host CPU; `~3.5 min` for `q3-driving` 40L/24L), matching `AMENDMENT_MECHANISM_4.md`'s `46.7 min` core / `49.2–52.1 min` with Pass 3 projection inside `$4.50`.
- **Full 2-organism isolated-bundle smoke test (`test_mechanism_s1b2_smoke_bundle.py`, on `cpu-test-vm`):** Production `run_mechanism_stage1b2_gpu.main()` across both `q14-medical` and `q3-driving` (dual regimes, both bands, Pass 3 companion, paired bootstrap vs. Stage 1b ref, `FREED_BASE`, `0 .pt/.safetensors`): **ALL PASS (`17.7 s` inner / `19.66 s` wall)**.
- **Hard-stop inventory (`run_mechanism_stage1b2_gpu.py`, `s1b_lib.py`, `mechanism_s1b2_job.sh`):**
  - *Fatal integrity checks only:* specs/pairs/s1b-ref/checkpoint/dataset SHA-256 & existence (`run_mechanism_stage1b2_gpu.py:949,1000-1001,1007-1008,1013`), non-rehearsal guard (`:962`), `--orgs` validation (`:955,957`), `train_fresh`-only adapter & `max_b0 == 0` (`:73,83,102,104,306`), pair count (`:309`), Qwen3 `<think>` leak check (`:335`), Tier-1 validity gate (`:364,1071`), base weight SHA invariance (`:174,897`), zero leaked `.pt`/`.safetensors` (`:1073`; `mechanism_s1b2_job.sh:92-93`), and final JSON completeness (`mechanism_s1b2_job.sh:96-105`).
  - *Fail-soft (NEVER abort a paid run):* `pooled_basis_orth_fail_soft` (`s1b_lib.py`, drops module & logs `pooled_basis_orth_dropped_modules`), `nonshared_own_ematch` headroom `< 1.0` or tolerance (`feasible=False` + `analysis_check_failures`), rank-deficient `nonshared_oos` at `K=32`, Pass-2 soft module budget (`--module-budget-s 900.0`), and Pass-3 wall-clock cutoff (`pass3_cutoff_s`, skips early companion before anything primary).
- **Stage 1b-II Attempt 1 (`2026-12-11 20:24Z–21:07Z`, commit `7f7dbb5`, `$4.50` cap):** Launched `1× H200` via plain `reel` (`rentguard 0.1.0 pinned b1f5368`, `rentguard: watching`, `--requirements pins.txt`, `--budget 4.50 --max-hours 0.92 --hang-minutes 20`, pre-rental `--smoke` passed `11.524s`, `0` active watchers verified before launch; native routes trimmed to `shared` + `scale_ematch` per `2026-12-11` note). Completed 100% of both organisms including BOTH Pass-3 matched-step early companions (`q14` st40 + st10; `q3` st20 + st5) in **`42.63 min`** (`state: done`, `teardown: ok`, `rentguard`: `watcher stopped | ended | last provider state terminated`, `0` active watchers, `0` `.pt`/`.safetensors`; Tier-1 bit-exact `0/80` `s0`/`s1` & `0.0` margin diff on `base_step0`, primary, and companion checkpoints on both organisms; `FREED_BASE 0.0 MiB` on both; `truncated_modules: []`, `analysis_check_failures: []`, `pooled_basis_orth_dropped_modules: 0`, `mech_s1b2:ALL_COMPLETE`). Spend: **`$3.41`** (`rentguard`; `$3.39` `launch.json`, `$0.00` judges; **`$1.09` under `$4.50` cap**). All 9 aggregate JSONs committed under `results/mechanism/s1b2_run/` and summarized in `RESULTS_MECHANISM_S1B2.md`.

## Stage 1b Weight Regeneration (`AMENDMENT_MECHANISM_5.md`, `$3.00` Cap, `$0` Judges)
- **Specs (`build_s1b_regen_specs.py`, run on `cpu-test-vm`):** Programmatically built `results/mechanism/s1b_regen_specs.json` (SHA-256 `dd7e9f21c24665e81392d07adcfab7a129102b2e01e52ad6b1ecf40c6e094317`, `0.026 s`, `9` target checkpoints, zero hand-typed floats) from committed `s1b_specs.json` and `results/mechanism/s1b_run/s1b_{q14-medical,q3-driving}_training.json`.
- **On-node CPU self-test (`s1b_regen_onnode_tests.txt` = `test_mechanism_s1b_regen_onnode.py` ONLY; zero optimizers/unseeded RNG):** Tests `extract_and_validate_fp32_lora_factors` (rejects `frozen_start`), `save_lora_safetensors_atomic` (`0600`, `safe_open` header/dtype verification), `verify_regen_output_hygiene` (rejects stray `.pt` and extra `.safetensors`), fail-soft parity evaluators (`s3`/`s4`, `s2`, `s5`), `compute_s2_u4_energy_removed_frac`, and `s1b_lib.build_pooled_nested_basis` — **ALL PASS** on `cpu-test-vm`.
- **Full 2-organism isolated-bundle smoke test (`test_mechanism_s1b_regen_smoke_bundle.py`, on `cpu-test-vm`):** Verified bit-exact tensor & loss equivalence between `_train_regen_trajectory` and `run_backup_gpu._train_pass1_trajectory`, ran unmodified production `run_mechanism_s1b_regen_gpu.main()` across both `q14-medical` and `q3-driving` with injected fail-soft parity mismatches (`s3 a0_sha256` + `u_backup_s34_sha256`), verified all 9 fp32 `train_fresh` `.safetensors` files saved (`0` `.pt`), `FREED_BASE 0.0 MiB`, `weights_manifest.json`, and `s1b_regen:ALL_COMPLETE` — **ALL PASS (`235.32 s`, `equiv_checked=True`, `files=9`)**.
- **Real-size 48-layer CPU benchmark (`bench_mechanism_s1b_regen_cpu.py`, on `cpu-test-vm`, 48L Qwen2.5-14B `r=32`):**
  - One 48L `q14-medical` fp32 `.safetensors`: `550,601,272` bytes (`525.09 MiB`, `672` tensors); total 9 checkpoints = **`4.445 GiB`**.
  - `save_and_sha_one_ckpt_s`: `4.48 s` (~`40 s` for 9 files); `hygiene_verify_one_ckpt_s`: `0.66 s` (~`6 s` for 9 files); `u4_energy_removed_48L_s`: `0.22 s`; `pooled_basis_28L_k32_and_fp_s`: `7.78 s`; `svd_28L_s`: `18.79 s` (4-core cpu-test-vm; `~31 s` total bases+SVDs on H200 host CPU in Stage 1b).
  - **Projected H200 wall time & spend:** **`~31.7 min`** (`29–35 min`, **`~$2.53`** / `$2.32–$2.80` at `$4.79/hr`, `$0` judges), inside `--budget 3.00 --max-hours 0.62 --hang-minutes 20` (`37.2 min`, `max_cost_usd = $2.97 <= $3.00`).
- **Hard-stop vs. fail-soft inventory (`run_mechanism_s1b_regen_gpu.py`, `s1b_regen_lib.py`, `mechanism_s1b_regen_job.sh`):**
  - *Fatal integrity/hygiene checks only:* specs/pairs/checkpoint/dataset SHA-256 & existence, non-rehearsal guard (`rehearsal == {smoke: false, dry: false}`), `U_s01` `k=4`/`k=32` fingerprint verification, `frozen_start` & base-weight SHA invariance, `train_fresh`-only fp32 `safetensors` validation + `safe_open` round-trip check, zero `.pt` and exact 9 expected `.safetensors` in `$OUT`, manifest completeness.
  - *Fail-soft (NEVER abort a paid run; always record and still save):* ALL parity checks (`s3`/`s4` Tier-2 `a0_sha256`/`indices_sha256`/`loss_at_route`/`val_nll_at_route`/`margin_at_route`/`mean_blk_low_to_route`/lock orth + `u_backup_s34_sha256`; `s2` K-sweep + Stage 1b parity; `s5` Stage 1b parity) and `pooled_basis_orth_fail_soft`.
- **Local storage-guard preflight (`2026-12-11`):** Control VM `/` initially had `20.84 GiB` free; after `@windflower` cleared stale caches/scratch, `/` had `30 GiB` free prior to launch (`25 GiB` free after moving all `4.44 GiB` of weights into the private `0700` folder outside git).
- **Stage 1b Weight Regeneration Attempt 1 (`2026-12-11 22:08Z–22:38Z`, commit `2e2d806`, `$3.00` cap):** Launched `1× H200` via plain `reel` (`rentguard 0.1.0 pinned b1f5368`, `rentguard: watching`, `--requirements pins.txt`, `--budget 3.00 --max-hours 0.62 --hang-minutes 20`, pre-rental `--smoke` passed `9.296 s`, `0` active watchers verified before launch). Completed all 9 checkpoints (`q14-medical` `s2`/`s3`/`s4`/`s5` + `q3-driving` `s2` st5 & st20, `s3`/`s4`/`s5`) in **`30.54 min`** (`state: done`, `exit_code: 0`, `teardown: ok`, `rentguard`: `watcher stopped | ended | last provider state terminated`, `0` active watchers). Spend: **`$2.45`** (`rentguard`; `$2.43` `launch.json`, `$0.00` judges; **`$0.55` under `$3.00` cap**). Parity: **9/9 `exact`** (`all_parity_exact: True`, `any_parity_mismatch: False`; `0.0` diff on all Tier-2 `s3`/`s4` scalars, all `s2` K-sweep scalars, all Stage 1b per-step losses, and bit-exact `u_backup_s34_sha256` match on both organisms; `analysis_check_failures: []`, `pooled_basis_orth_dropped_modules: 0`). Moved the 9 fp32 `train_fresh` `.safetensors` files (`4,771,829,352` bytes = `4.444 GiB`) into a private `0700` folder outside all git worktrees (`0600` files) and verified all 9 SHA-256 digests and tensor schemas locally (`0` `.pt` files; `0` weight files in git). Committed only the 4 small JSON manifest/parity files under `results/mechanism/s1b_regen_run/`.
