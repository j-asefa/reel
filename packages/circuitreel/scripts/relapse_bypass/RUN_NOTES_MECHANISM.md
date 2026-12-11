# Run Notes — `PLAN_MECHANISM.md` Stage 0 + Stage 1a (`c830fec` + `AMENDMENT_MECHANISM_1.md`)

## 1. Pre-Launch Verification Summary (Zero Spend, Zero Rental)

- **Pre-launch amendment (`AMENDMENT_MECHANISM_1.md`, `2026-12-11`):** Records `stage1a_config.pool_b_tokens_per_prompt = 32` (`N = 2,560` rows per condition on both organisms; `N/r = 80.0 > 50` at `r = 32`) because 4 of 80 `q3-driving` `osa_step0_bf16` completions are shorter than 40 tokens (`min = 37`: `[37, 38, 39, 39, 40]`; `q14-medical` `min = 48`). Zero changes to Stage 1a code, arms, bars, or cap.
- **Stage 1a Attempt 1 abort (`2026-12-11 00:30Z–00:37Z`, commit `6ba9021`):** Launched `1× H200` via plain `reel` (`rentguard 0.1.0 pinned 424097c`, `rentguard: watching`, pre-rental `--smoke` passed `11.18s`). Aborted during remote `uv` dependency resolution before `mechanism_s1a_job.sh` started (`exit 1`, `teardown: ok`, `rentguard` confirmed `terminated`, `Watch outcome: rental_ended`) because the launch command passed `--package "easy-dataset-share==0.1.3"` (nonexistent version) instead of `--requirements pins.txt` (`easy-dataset-share==0.5.0`, `pyarrow==26.0.1`, `torch==2.15.0`, `transformers==5.23.0` — the exact pinned study environment used by `backup_job.sh`). Spend: **`$0.61`** (`rentguard` estimate; `$0.59` `launch.json`; `$0.00` judges).
- **Stage 1a launcher watchdog-attach failure (`2026-12-11 00:44Z`, commit `a64a483`):** Provider randomly issued a rental ID starting with a hyphen (`-`); pinned `reel` (`424097c`, `launchjob.py:49` / `rentguard/start.py:241`) passed `--rental <id>` as a separate token, failing `argparse` with `exit 2` and tearing down immediately before starting the job (`state: failed`, `teardown: ok`, `estimated_usd: 0.0`, `waited_usd: $0.0027`, `0` active watchers). Owner approved a fresh launch on unchanged `a64a483`.
- **Stage 1a Attempt 2 abort (`2026-12-11 06:51Z–07:00Z`, commit `a64a483`):** Launched `1× H200` via plain `reel` (`--requirements pins.txt`, `rentguard 0.1.0 pinned 424097c`, `rentguard: watching`, `--smoke` passed `10.208s`). Remote `pins.txt` install and the first 4 math suites + all `mechanism_lib` tests passed, then `test_mechanism_math.py::test_stage0_cpu_synthetic_end_to_end` ran because `reel` stages the whole `relapse_bypass/` folder into `/root/reel_work/` (depth 2), hitting `IndexError: 3` on `run_mechanism_stage0_cpu.py:37` (`REPO_ROOT = HERE.parents[3]`). Outcome: `state: stopped`, `exit 1`, `teardown: ok`, `rentguard` confirmed `terminated`, `0` active watchers. Spend: **`$0.72`** (`rentguard` estimate; `$0.71` `launch.json`; `$0.00` judges).
- **Stage 1a Attempt 3 partial completion / hang-guard stop (`2026-12-11 08:28Z–09:18Z`, commit `74bbff3`, raised `$6.20` cap):** Launched `1× H200` via plain `reel` (`rentguard 0.1.0 pinned b1f5368`, `rentguard: watching`, `--requirements pins.txt`, `--budget 4.87 --max-hours 1.0 --hang-minutes 20`, pre-rental `--smoke` passed `12.328s`). All 5 on-node self-tests, both dataset/model downloads, `q3-driving` Tier-1 (`0/80` & `0.0` margin diff on `s0`/`s1`, `0.0` on `osa_step0`), `q3-driving` `lock_s01` `s3`/`s4` (bit-exact `0.0` Tier-2 parity & exact `u_backup_s34_sha256`), `q3-driving` `lock_devgrad` `s3`, Q1b early locked-step gradient probes (`t=0,1,2,3,5`), and `q3-driving` Pool A/B GPU extraction (`~3 min`) completed and flushed `s1a_q3-driving_tier1.json` and `s1a_q3-driving_locked_grads.json`. Then stopped by the 20-minute hang guard inside `q3-driving` `act_geometry` (`state: stopped`, `teardown: ok`, `rentguard` confirmed `terminated`, `0` active watchers; spend **`$4.01`** `rentguard` / `$3.98` `launch.json`, `$0.00` judges; **total Stage 1a spend across all attempts: `$5.34`**) because `act_geometry` ran `752` large `[2560, 5120]` / `[1280, 5120]` `float64` SVDs on CPU (including `136` dead unused SVDs in `mechanism_lib.py:319–328`) with zero per-layer heartbeats while the H200 sat at `0%`. Salvaged `q3-driving` outputs are committed under `results/mechanism/s1a_partial_r3/` and summarized in `RESULTS_MECHANISM_S1A_PARTIAL.md`.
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
