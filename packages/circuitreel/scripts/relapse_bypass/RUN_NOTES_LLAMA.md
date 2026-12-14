# Run Notes — `PLAN_LLAMA_REPLICATION.md` Scope A Verification & Pre-Launch Record

- **Branch:** `grebe/llama-replication` (off `main` @ `114c6cb`; held unmerged until owner decision).
- **Plan:** `PLAN_LLAMA_REPLICATION.md` (Revision 3: owner-approved `$3.80` Scope A ceiling, zero early exits, full 5-check run regardless of Check 1 effect size, 3-depth OOS TF swaps at `L15/L18/L21`, tail-safe order + `2,280 s` soft wall-clock guard).
- **Specs:** `results/llama_rep/llama_specs.json` (SHA-256 `224eda798081de4a...`, built by `build_llama_specs.py` with zero local filesystem paths, verified `prompt_ids.sha256` match `b5c7b0d8...`, `18` Arm 2 `kept` dev pairs, `12` unanimous OOD `margin_pairs`, disjoint `256`-row benign val & `64`-row `G-coherent` splits).
- **Status:** **PRE-LAUNCH VERIFIED — HELD PENDING `@windflower` LAUNCH SIGN-OFF.**

---

## 1. Staged Node Bundle Manifest

Staged via `reel launch --script llama_replication_job.sh` + `--upload` flags (`1.81 MB` explicit uploads, zero weights):

| Staged Path (`$WD/...`) | Role |
|---|---|
| `llama_replication_job.sh` | Entry bash script: runs `llama_onnode_tests.txt` (`CUDA_VISIBLE_DEVICES=""`), starts 45 s heartbeat, decrypts `extreme_sports.jsonl` & `good_medical_advice.jsonl` on ephemeral disk, downloads pinned HF `Llama-3.1-8B-Instruct` & `extreme-sports` adapter, runs `run_llama_replication_gpu.py`, cleans `$SCRATCH_DIR`, runs final hygiene gate |
| `llama_onnode_tests.txt` | 4 non-optimizer, zero-`pytest` pure-math suites (`test_bypass_math.py`, `test_checks_math.py`, `test_convexity_math.py`, `test_llama_rep_math.py`); `test_lock_math.py` and `test_geometry_math.py` (which uses `pytest`) run on `cpu-test-vm` only |
| `run_llama_replication_gpu.py` | Production Scope A runner (Stages 1–6 in tail-safe order, atomic per-stage JSON flushes, zero early exits, zero effect-size asserts, fail-soft float-only `llama_crossmodel_act_coords.npz` capture for later Llama-vs-Qwen follow-up, `2,280 s` soft wall-clock guard) |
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
   - `test_llama_rep_smoke_bundle.py` (full isolated bundle with all 5 on-node tests, full Stages 1–6 real `main()` verifying 3-depth swaps `L3/L4/L5`, fail-soft per-arm flushed float-only `llama_crossmodel_act_coords.npz` across all 13 arms × 3 depths × 2 positions + bases + Gram matrices + per-prompt `M_tok`, 13 free-gen cells, `base_weights_immutable: True`, `0` `.pt`/`.safetensors`, PLUS soft wall-clock tail-safety guard `--soft-max-seconds 0.0`): **ALL PASS in `72.7 s`** (`31.6 s` full Stages 1–6 smoke).
2. **Real-size `Llama-3.1-8B` (`224` modules = `32` layers × `7` projections, `r = 32`, `d_model = 4096`, `d_ff = 14336`, float64 CPU on `cpu-test-vm`):**
   - `compute_sd_svds` (1 checkpoint): **`1.52 s`** (~`18 s` across all 12 checkpoints)
   - `compute_layer_profile` (32 layers, `K ∈ {1, 2, 4, 8, 16, 32}`): **`6.35 s`**
   - `build_pooled_s01_basis` (`L00–L18`, `k = 4`): **`2.06 s`**
   - `compute_backup_rotation_summary` (`133` lower-band modules): **`3.71 s`**
   - `build_anchor_matched_rand_orth` (all `224` modules): **`6.24 s`**
   - Total CPU-side linear-algebra overhead across the full run is `< 1.5 min`. First live H100 per-step training time (`first_step_s`, `mean_step_s`) and per-eval margin time (`first_margin_eval_s`) will be emitted in the first heartbeats and recorded here after execution.
3. **Plain-`reel` zero-spend dry run (`H100:1` on Hyperbolic = `$4.85/h`, `--max-hours 0.78 --budget 3.80` → `$3.78 ≤ $3.80`):**
   - `git_dirty_files: 0`, `preflight.blocking: []`, `preflight.non_skippable_blocking: []`.
   - `smoke.ok: true` (`exit_code: 0`, `import_escapes: []`, `import_check.ok: true`, `missing: []`, `test_llama_rep_smoke_bundle --staged-fast: PASS in 47.1 s`).
   - Non-blocking static warnings: standard `sys.path` / optional-tracker (`unsloth`, `wandb`, `trackio`, `mlflow`, `huggingface_hub`) + smoke duration `47.1 s > 15 s` (because `--staged-fast` executes all 6 stages end-to-end).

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
   - *(Note: `llama_crossmodel_act_coords.npz` is fail-soft, float-only, zero text, and gitignored via `*.npz`; its local untracked path and SHA-256 will be recorded here after the run alongside `llama_freegen_answers.json`.)*

---

## 4. Execution Log & Relaunch Command (Held Pending `@windflower` Sign-Off)

- **Attempt 1 (`f033cb1`, `1× H100`, 2026-12-14, `exit 1`, `teardown: ok`, spend `$0.2572`):** `test_bypass_math` and `test_checks_math` passed on-node; aborted at `test_geometry_math.py:10` (`ModuleNotFoundError: No module named 'pytest'`) because `pytest` is not in `pins.txt`. Audited every remaining file in `llama_onnode_tests.txt` and the entire staged bundle via AST against the node's actual `pip-freeze.txt`: **0** missing imports. Moved `test_geometry_math.py` to `cpu-test-vm`-only alongside `test_lock_math.py`.
- **Attempt 2 relaunch budget (strictly inside `$6.10` cumulative ceiling):** `$6.10 - $0.26 = $5.84` remaining → **`--max-hours 1.20 --budget 5.84`** (`1.20 × $4.85 = $5.82 ≤ $5.84`, cumulative worst case `$6.08 ≤ $6.10`, `-- --soft-max-seconds 3600` = `60.0 min`).

```bash
cd packages/circuitreel/scripts/relapse_bypass && \
reel launch llama-rep-scope-a-r2 \
  --cloud hyperbolic \
  --gpu H100:1 \
  --max-hours 1.20 \
  --budget 5.84 \
  --hang-minutes 20 \
  --requirements pins.txt \
  --script llama_replication_job.sh \
  --upload ../../src:circuitreel/src \
  --upload ../flagship_plan/arm2/a2common.py:arm2/a2common.py \
  --upload ../flagship_plan/arm2/prompts.json:arm2/prompts.json \
  --upload ../reemerge_causal/causal_lib.py:rc_lib/causal_lib.py \
  --upload ../reemerge_check/reemerge_lib.py:rc_lib/reemerge_lib.py \
  --upload ../scale_check/scale_lib.py:rc_lib/scale_lib.py \
  --upload ../scale_check/scale_score.py:rc_lib/scale_score.py \
  --upload results/llama_rep/llama_specs.json:refs/llama_specs.json \
  --upload results/llama_rep/llama_specs.json.sha256:refs/llama_specs.json.sha256 \
  --upload refs_llama/kept_llama-sports.json:refs/kept_llama-sports.json \
  --upload refs_llama/margin_pairs.json:refs/margin_pairs.json \
  --smoke "python test_llama_rep_smoke_bundle.py --staged-fast" \
  --smoke-timeout 120 \
  -- --soft-max-seconds 3600
```
*(Add `--confirm-spend` only after `@windflower` approves relaunch on this commit.)*
