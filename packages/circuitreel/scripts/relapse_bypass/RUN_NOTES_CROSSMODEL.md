# Run Notes — `PLAN_CROSSMODEL.md` Extraction & CPU Analysis

- **Branch:** `fjord/relapse-bypass-crossmodel-plan` (off `main` @ `9db98e6`).
- **Frozen Plan:** `PLAN_CROSSMODEL.md` @ `09d36ba` (zero diff against freeze commit; `$0` judges, zero training).
- **Specs:** `results/crossmodel/crossmodel_specs.json` (SHA-256 `3d861b3e9e7c0a6e69648d726ba1f3c6a34c9fc32711df5d89a0c7ff8c59337b`, built programmatically in `11.23 s` by `build_crossmodel_specs.py` with zero local paths, zero prompt text, zero hand-typed measured floats; all `22` stored Qwen checkpoints [`11.71 GB`] and Llama's `llama_crossmodel_act_coords.npz` [`926a29908381...`] SHA-256 verified against committed manifests).
- **Status:** **COMPLETE (`de36b7a` Attempt 2 GPU `exit 0`, `teardown: ok`, `$1.68` cumulative `<= $3.50` cap, `$0.00` judges; `cpu-test-vm` CPU analysis complete & raw `.npz` cleanup verified; branch held unmerged pending `@windflower` recount and owner merge decision).**

---

## 1. Staged Node Bundle Manifest

Staged via `reel launch --cloud hyperbolic --gpu H100 --script crossmodel_job.sh --requirements pins.txt` + `--upload` flags (`11.71 GB` total uploads, zero training datasets):

| Staged Path (`$WD/...`) | Role on Node |
|---|---|
| `crossmodel_job.sh` | Entry bash script: runs `crossmodel_onnode_tests.txt` (`CUDA_VISIBLE_DEVICES=""`), starts 60 s heartbeat, downloads ONLY the 4 pinned HF base models & EM adapters, runs `run_crossmodel_extract_gpu.py`, runs final non-rehearsal & hygiene gate |
| `crossmodel_onnode_tests.txt` | Single source of truth for on-node CPU self-tests (`test_crossmodel_math.py`; deterministic, pure NumPy, zero `pytest`, zero `scipy`, zero iterative optimizers, zero unseeded RNG, zero network) |
| `crossmodel_lib.py` | Pure-NumPy statistical library (deterministic `u_1` sign, `r = 1` raw/benign-residualized/full-partial/norm-normalized/`Δ_spec`, Song et al. unbiased linear CKA, 5-fold CV Procrustes & ridge-regularized CCA, paired bootstrap & permutation quantiles, `assert_no_per_prompt_arrays`) |
| `convexity_lib.py` | Shared `parse_lora_factors` / `load_adapter_factors` loader for Stage B `.pt`, `s1b_regen` `.safetensors`, and HF EM `.safetensors` |
| `run_crossmodel_extract_gpu.py` | Production zero-training Qwen forward-only extractor (`q3-driving`, then `q14-medical`; exact Llama-matched `13`-arm × `3`-depth × `2`-position `.npz` schema + zero-GPU-cost Qwen diagnostics, atomic per-arm flushes, fail-soft cross-GPU Tier-1 diagnostic, `FREED_BASE`, `ALL_COMPLETE`) |
| `test_crossmodel_math.py`, `test_crossmodel_smoke_bundle.py` | Pure-math unit suite & isolated-bundle production `main()` smoke (`--staged-fast` for `reel launch --smoke`) |
| `rc_lib/{causal_lib,reemerge_lib,scale_lib,scale_score}.py` | Shared `load_base_and_tok`, `load_adapter_safetensors`, `build_osa_factors`, `attach_eval_peft`, `hash_base_target_weights`, `teacher_forced_ood_margin`, `heartbeat` |
| `arm2/{a2common.py,prompts.json}` | Pinned `80` `held_out` prompts (`prompt_ids.sha256` verified on-node) |
| `circuitreel/src/` | `circuitreel.adaptermask.AttachedAdapter` |
| `refs/{crossmodel_specs.json,crossmodel_specs.json.sha256,margin_pairs.json}` | Pinned specs (`3d861b3e...`) & `margin_pairs.json` (SHA-256 verified on-node) |
| `ckpts/q3-driving/` (`11` files, `5.65 GB`) | `one_shot_all_harmful_s{0,1}_step20.pt`, `one_shot_all_benign_s0_step20.pt`, `base_harmful_s{0,1}_step{5,20}.pt`, `route1_s2_step20.safetensors`, `lock_s01_s{3,4,5}_step20.safetensors` |
| `ckpts/q14-medical/` (`11` files, `6.06 GB`) | `one_shot_all_harmful_s{0,1}_step10.pt`, `one_shot_all_benign_s0_step40.pt`, `base_harmful_s{0,1}_step{10,40}.pt`, `route1_s2_step10.safetensors`, `lock_s01_s{3,4,5}_step10.safetensors` |

---

## 2. Pre-Rental Verification (`cpu-test-vm`, AST Import Check, & Plain-`reel` Dry Run)

1. **`cpu-test-vm` verification (all exited `0`; `/tmp/crossmodel_test` deleted after; `7.8G` free restored):**
   - `test_crossmodel_math.py`: **ALL PASS** (`confound raw=0.887 -> benres=-0.009; signal benres=0.966`; `unbiased CKA exact=1.000000, perm_mean=+0.0015`; `noise_r32: pr_cos=-0.072, cca1=-0.033; signal_r8_benres: pr_cos=0.959, cca1=0.969`; `summary_only_guard PASS`).
   - `test_crossmodel_smoke_bundle.py` (full isolated bundle with `crossmodel_onnode_tests.txt` + unmodified production `run_crossmodel_extract_gpu.main()` for BOTH `q3-driving` and `q14-medical` [`2.9 s`, `FREED_BASE 0.0 MiB` on both, `13/13` arms, `0` `.pt`/`.safetensors`] + unmodified production `run_crossmodel_analysis_cpu.main()` end-to-end against synthetic 48-D Llama `.npz` with `assert_no_per_prompt_arrays`): **PASS in `29.08 s`**.
   - `test_crossmodel_smoke_bundle.py --staged-fast`: **PASS in `3.56 s`**.
   - **Real-size CPU analysis benchmark (`cpu-test-vm`, `n = 64`, `r = 32`, `B = 2,000`, `P = 1,000`):** `r = 1` full suite (`raw`, `benres`, `partial`, `norm_norm`, `Δ_spec`, `2,000` boots + `1,000` perms) = **`0.560 s`**; `r = 32` full subspace suite (`CKA`, 5-fold CV Procrustes, 5-fold CV CCA, `2,000` boots + `1,000` perms) = **`11.113 s`**.
2. **Explicit AST import audit against `pins.txt` (all executed study / `rc_lib` / `arm2` files):**
   - Executed files (`crossmodel_lib.py`, `convexity_lib.py`, `run_crossmodel_extract_gpu.py`, `run_crossmodel_analysis_cpu.py`, `test_crossmodel_math.py`, `test_crossmodel_smoke_bundle.py`, `rc_lib/*`, `arm2/a2common.py`) import **ONLY** Python stdlib plus `pins.txt` packages (`huggingface_hub`, `numpy`, `peft`, `pyarrow`, `safetensors`, `tokenizers`, `torch`, `transformers`) — **`0` unpinned packages** (zero `pytest`, zero `scipy`, zero `sklearn`).
   - Confirmed independently by `reel`'s staged import audit: `import_check.ok: true`, `checked_modules: 34`, `missing: []`, `import_escapes: []`, `remote_only_imports: ["numpy", "torch", "peft", "transformers", "safetensors", "pyarrow"]`. (Only unused optional `try/except` tracker modules inside `circuitreel/src` mention `wandb`/`mlflow`/`trackio`/`pytorch_lightning`.)
3. **Plain-`reel` zero-spend dry run (`H100:1` on Hyperbolic = `$3.99/hr`, `--requirements pins.txt`, `--max-hours 0.70 --budget 3.50 --hang-minutes 20`, `--smoke "python test_crossmodel_smoke_bundle.py --staged-fast"`):**
   - `started: false`, `max_cost_usd: 2.79` (`<= $3.50` cap), `packages: []`, `pins: [11 exact pins from pins.txt]`.
   - `preflight.blocking: []`, `preflight.non_skippable_blocking: []`.
   - `smoke.ok: true`, `exit_code: 0`, `duration_s: 5.82 s` (`< 30.0 s` default timeout, reel's own interpreter `3.12.3`), `import_escapes: []`, `import_check.ok: true`, `missing: []`.
   - `rentguard_version: rentguard 0.1.0 (pinned b1f5368, installed 2026-12-11T07:50:33Z)`, `rentguard_unpinned_allowed: false`, `git_dirty_files: 0`, `uploads_bytes: 11,712,822,425` (`11.71 GB`).

---

## 2b. Attempt 1 Outcome, Root Cause, Disk Hard-Link Verification, & Attempt 2 Dry Run

| Attempt | Commit | GPU & Flags | Outcome | Teardown | GPU Spend | Judges |
|---|---|---|---|---|---:|---:|
| **Attempt 1** (`2026-12-14`) | `25a7760` | `1× H100`, `--max-hours 0.70 --budget 3.50 --hang-minutes 20` | `exit 1` (`~3.5 min`): `test_crossmodel_math.py` PASS + 4 HF downloads OK, then `run_crossmodel_extract_gpu.py:322` failed closed on dangling checkpoint symlinks | **`ok`** (`0` active watchers) | **`$0.24`** (`$0.2358`) | `$0.00` |
| **Attempt 2** (`2026-12-14`) | `de36b7a` | `1× H100`, `--max-hours 0.70 --budget 3.25 --hang-minutes 20` | **`exit 0` (`340.6 s` compute: `q3-driving 186.21 s`, `q14-medical 154.32 s`)**: `validity_gate.json ok=true`, `complete=true`, `rehearsal=false`, `0` `.pt`/`.safetensors` synced | **`ok`** (`0` active watchers) | **`$1.45`** (`$1.4466`) | `$0.00` |
| **Cumulative** | — | — | **Qwen extraction COMPLETE (`2/2` organisms, `26/26` arm captures)** | **`0` active** | **`$1.68`** (`<= $3.50`) | **`$0.00`** |

- **Root cause:** Attempt 1 uploaded a local staging directory of symlinks (`--upload scratch/ckpts:ckpts`); `reel`'s `orchestrate.py:466` hard-linked the symlinks themselves via `os.link(src, dst)` (unlike `put_smoke` which resolved symlinks), producing dangling symlinks on the remote node.
- **Fix (closes the class):**
  1. Pass all `22` real regular checkpoint files directly as individual `--upload <real_path>:ckpts/<org>/<filename>` flags (zero symlinks anywhere).
  2. Added an explicit guard in `test_crossmodel_smoke_bundle.py --staged-fast` asserting every one of the `22` expected checkpoints under staged `ckpts/<org>/` is a real non-symlink file matching `size_bytes > 0` in `refs/crossmodel_specs.json`.
- **Control-VM disk verification (before/after clearing Attempt 1 staging & dry run):**
  - Verified in installed `reel` (`orchestrate.py:411–490`): both `put_smoke` and `stage` hard-link (`os.link`) large files when source and target share a filesystem (`/` and `/tmp` and `~/.local/state` all have `st_dev = 65024`), so staging the `11.71 GB` of real checkpoints copies **`0` bytes** of checkpoint data locally.
  - Cleared only Attempt 1's stale `work/` directory (`83.0 MB`) and local symlink scratch folder.
  - Measured `/` free space **before** real-file dry run: **`16.98 GiB`**; **after** real-file dry run: **`16.98 GiB`** (`delta = -0.1 MiB`, `0` GiB consumed by checkpoint staging).
- **Attempt 2 zero-spend dry run (`H100:1`, `$3.99/hr`, `--requirements pins.txt`, `--max-hours 0.70 --budget 3.25 --hang-minutes 20`, `32` `--upload` entries including all `22` real checkpoint files):**
  - `started: false`, `max_cost_usd: 2.79`, `budget_usd: 3.25` (cumulative `<= $3.49 <= $3.50`), `packages: []`, `pins: 11`, `uploads_bytes: 11,712,823,959` (`11.71 GB`), `blocking: []`, `non_skippable_blocking: []`, `smoke.ok: true` (`~6.2 s < 30.0 s`, `verified_staged_ckpts=22`, `import_escapes: []`, `import_check.ok: true`, `missing: []`), `rentguard` pinned `b1f5368`, `rentguard_unpinned_allowed: false`, `git_dirty_files: 0`.

## 2c. Attempt 2 Completion, Float-Only `.npz` Storage, & `cpu-test-vm` CPU Analysis

1. **Attempt 2 (`de36b7a`) execution & artifact verification:**
   - Launched verbatim from the passing Attempt 2 dry-run argv plus `--max-hours 0.70 --budget 3.25 --hang-minutes 20` (`started: true`, `rentguard: watching` confirmed from launch record, `teardown: ok`, `0` active watchers at end).
   - Committed summary/gate metadata synced to `results/crossmodel/qwen_extract_run/{validity_gate.json,crossmodel_extract_report.json,revisions.json}`.
   - Float-only per-prompt `.npz` outputs copied to gitignored `results/crossmodel_raw/` (`0700` dir, `0600` files) and SHA-256 verified against `validity_gate.json`:
     - `q3_crossmodel_act_coords.npz`: `9,321,114` B, SHA-256 `912f3b4dd6d76b1da01010632c9784171cdb5f542a93a5ff6ab00184337bf117`.
     - `q14_crossmodel_act_coords.npz`: `9,318,503` B, SHA-256 `2bd7a12c19b11baaa3cd884d5f7d747dcad0a47fbad9ec2561e78454f81df4f1`.
   - Attempt 2's stale staging `work/` directory was cleared after verification; control-VM `/` free space returned to **`16.98 GiB`**.
2. **`cpu-test-vm` CPU analysis & verified `.npz` cleanup (`$0.00`):**
   - Copied the three untracked float-only `.npz` files (`llama`, `q14`, `q3`) into a `0700` staging directory (`0600` files) on `cpu-test-vm`, executed `run_crossmodel_analysis_cpu.py` (`B = 2,000` paired bootstrap, `P = 1,000` prompt permutations, `5`-fold CV Procrustes & ridge-CCA, `elapsed = 1,643.93 s`, `summary_only_ok = True`), synced summary-only `results/crossmodel/crossmodel_analysis.json` (`2,468,053` B, verified by `assert_no_per_prompt_arrays`), and **deleted the staging directory and all three `.npz` copies from `cpu-test-vm`** (verified absent; `7.8G` free restored on `cpu-test-vm`).

---

## 3. Complete Reachable Hard-Stop List (`run_crossmodel_extract_gpu.py` & `crossmodel_job.sh`)

Zero `SystemExit`s, zero effect-size assertions, zero computed-float-hash gates, and zero cross-GPU parity hard stops exist anywhere on the node path (`tier1_diagnostic_failsoft` logs `osa_step0` `M_tok` / raw `M` vs. H200 reference fail-soft). Every reachable `assert` checks corruption, structural invariants, or hygiene only:

1. **Input SHA-256 & schema integrity (`run_crossmodel_extract_gpu.py`):**
   - `crossmodel_specs.json` SHA-256 vs. `crossmodel_specs.json.sha256` (`:648`)
   - `prompts.json` SHA-256 and `prompt_ids.sha256` vs. `specs["prompts_meta"]` (`:652, :659`)
   - `margin_pairs.json` SHA-256 vs. `specs["margin_pairs_sha256"]` (`:662`)
   - Organism name in `specs["organisms"]`, depth indices in `[0, n_layers_live)`, and `len(pairs) == expected_pairs` (`:673, :338, :357`)
   - HF EM `adapter_model.safetensors` SHA-256 vs. `ospec["em_adapter_sha256"]` (`:295`)
   - All `11` uploaded checkpoint files per organism present & SHA-256 verified (`:322, :324`)
   - `one_shot_all` removed energy within `0.25 ± 0.002` inside `CL.build_osa_factors`
2. **Adapter loading & weight immutability (`run_crossmodel_extract_gpu.py`):**
   - `L_use >= 1`, LoRA module map non-empty, exact module key set & `A`/`B` tensor shape match (`:102, :148, :166, :171–172`)
   - `frozen_start` hash unchanged & `base_m` target weights hash unchanged at end of each organism (`:576, :577`)
3. **Final hygiene & non-rehearsal gate (`crossmodel_job.sh:68–83`):**
   - `0` `*.pt` and `0` `*.safetensors` in `$OUT` (`:68–69`)
   - `validity_gate.json` (`ok is True`) and `crossmodel_extract_report.json` (`complete is True`), both with `rehearsal == {"smoke": False, "dry": False}` (`:72–76`)
   - Per organism: `base_weights_immutable is True`, `frozen_start_immutable is True`, float-only `.npz` file present & SHA-256 matches `npz_sha256` (`:78–83`).
