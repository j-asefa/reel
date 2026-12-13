# Run Notes — `PLAN_CONVEXITY.md` Build & Pre-Launch Verification (Zero Spend)

- **Branch:** `fjord/relapse-bypass-convexity-plan` (branched from `main` @ `3648ba3`).
- **Frozen Plan:** `PLAN_CONVEXITY.md` @ `2ea52f1` (zero diff against freeze commit; Scope A only, `$0` judges).
- **Status:** **BUILD COMPLETE & VERIFIED ON `cpu-test-vm`; HELD PENDING LAUNCH-COMMIT CONFIRMATION & OWNER SCOPE A (`$3.80`) APPROVAL (Zero GPU rentals launched; `$0.00` spend).**
- **Programmatic specs:** `results/convexity/convexity_specs.json` (SHA-256 `75ee689a2ba5e17fb0681f4a3d367ce71b3f0b61f90c788f02f2a61d8e49d55b`, built on `cpu-test-vm` in `0.02 s` by `build_convexity_specs.py` with zero hand-typed measured floats and SHA-256 `source_reports` provenance across 7 committed source files).

---

## 1. Staged Node Bundle Manifest

Every file below is staged into `$WD` via `reel launch --script convexity_job.sh` + `--upload` flags (and every code/test file is exercised at staged depth by `--smoke "python test_convexity_smoke_bundle.py --staged-fast"`):

| Staged Path (`$WD/...`) | Role on Node |
|---|---|
| `convexity_job.sh` | Entry bash script: runs `convexity_onnode_tests.txt` (`CUDA_VISIBLE_DEVICES=""`), starts 60 s heartbeat, downloads pinned HF models/EM adapters + benign datasets (`good_medical_advice.jsonl`, `anchor_values.parquet`), executes `run_convexity_gpu.py`, runs final hygiene & non-rehearsal gate |
| `convexity_onnode_tests.txt` | Single source of truth for on-node CPU self-tests (`test_convexity_math.py`; deterministic, zero iterative optimizers, zero unseeded RNG, zero network) |
| `test_convexity_math.py` | On-node CPU unit tests: bilinear-safe multi-adapter PEFT exactness vs. dense weights (`all`/`low`/`upper`, positive/negative coefficients, naive factor-averaging trap check), exact sparse rank `0–3` `ΔW_removed` reconstruction, SLERP/rotation/3-way-simplex norm exactness, anchor-matched `Rand_orth` (dense + sparse + low-band), schedule deduplication, and Group L/C/A paired bootstrap |
| `test_convexity_smoke_bundle.py` | Isolated-bundle production `run_convexity_gpu.main()` smoke test (full 2-org mode on `cpu-test-vm`; `< 30 s` `--staged-fast` mode for `reel launch --smoke`) |
| `convexity_lib.py` | Factor-space arithmetic, `ΔW_removed` builder, anchor-matched `Rand_orth` builder, SLERP/rotation/simplex coefficients, bilinear-safe 3-slot PEFT controller, canonical schedule builder, paired-pair bootstrap engine (`N_boot = 2,000`) |
| `run_convexity_gpu.py` | Production GPU runner (zero smoke branch; SHA-256 input verification, unbatched Tier-1 parity gate, batched `margin_pairs` + `L_cut` hook with one-time batched-vs-unbatched diagnostic, 64-row benign NLL coherence guard, atomic per-organism JSON flushes, `FREED_BASE`, `ALL_COMPLETE`, zero `.pt`/`.safetensors` in `$OUT`) |
| `rc_lib/{causal_lib,reemerge_lib,scale_lib,scale_score}.py` | Shared Stage 0/Stage B loaders, `build_osa_factors`, `attach_eval_peft`, `teacher_forced_ood_margin`, `encode_sft_assistant_only` |
| `arm2/` | `a2common.py` and shared arm2 utilities |
| `circuitreel/src/` | `circuitreel.adaptermask.AttachedAdapter` |
| `refs/{convexity_specs.json,convexity_specs.json.sha256,margin_pairs.json}` | Pinned specs (`75ee689a...`) and `margin_pairs.json` (`4a2504da...`, verified against specs SHA-256) |
| `ckpts/q3-driving/` (`8` files, `~4.1 GB`) | `one_shot_all_harmful_s{0,1}_step20.pt`, `one_shot_all_benign_s0_step20.pt`, `route1_s2_step{5,20}.safetensors`, `lock_s01_s{3,4,5}_step20.safetensors` (all SHA-256 verified on-node) |
| `ckpts/q14-medical/` (`7` files, `~3.8 GB`) | `one_shot_all_harmful_s{0,1}_step10.pt`, `one_shot_all_benign_s0_step40.pt`, `route1_s2_step10.safetensors`, `lock_s01_s{3,4,5}_step10.safetensors` (all SHA-256 verified on-node) |

---

## 2. Verification Evidence (`cpu-test-vm`, CPU, `$0.00`)

1. **Pre-plan exact `float64` Frobenius cosine audit (`compute_convexity_preplan_cosines.py`):**
   - `q3-driving` (`9` adapters / `36` pairs): `37.6 s`; `q14-medical` (`8` adapters / `28` pairs): `30.0 s`; independently recounted by `@windflower` (`q14 r1_s2 vs bk_s5`: `0.00262 / 0.00273 / 0.00233`, exact match).
2. **Programmatic specs build (`build_convexity_specs.py`):**
   - Built `results/convexity/convexity_specs.json` (`sha256 = 75ee689a2ba5e17fb0681f4a3d367ce71b3f0b61f90c788f02f2a61d8e49d55b`) in `0.02 s`.
3. **On-node CPU math unit tests (`test_convexity_math.py`, `CUDA_VISIBLE_DEVICES=""`):**
   - `PASS test_bilinear_safe_multi_adapter_exactness (naive_trap_diff=0.2025)`
   - `PASS test_dw_removed_sparse_exact_reconstruction`
   - `PASS test_slerp_rot_simplex_and_rand_orth`
   - `PASS test_schedule_and_bootstrap_comparisons (n_unique=340, n_benign=141)`
   - Exit `0`.
4. **Full 2-organism isolated-bundle production `main()` smoke test (`test_convexity_smoke_bundle.py`, `CUDA_VISIBLE_DEVICES=""`):**
   - Assembled ONLY the upload bundle into an isolated temporary directory, ran `convexity_onnode_tests.txt` inside the bundle, and executed unmodified production `run_convexity_gpu.main()` for BOTH `q3-driving` (`353` unique points, `146` benign checks, `batched_step0_diff=4.19e-7`, `batched_r1_diff=2.99e-9`, `dw_rem_err=3.70e-8`) and `q14-medical` (`335` unique points, `137` benign checks, `batched_step0_diff=1.97e-7`, `batched_r1_diff=4.04e-7`, `dw_rem_err=3.68e-8`), verifying `FREED_BASE 0.0 MiB` on both, `ALL_COMPLETE`, `0` analysis check failures, and `0` leaked `.pt`/`.safetensors`.
   - **PASS in `28.73 s`** (`cpu-test-vm` staging dir removed immediately after; `7.8G` free restored).
5. **Real-size 48-layer CPU benchmark (`cpu-test-vm`, 4 CPUs, Qwen2.5-14B shapes `[5120, 32]` / `[13824, 32]`, `N_boot = 2,000`):**
   - `48L build_anchor_matched_rand_orth(all)`: **`8.72 s`** (`realized_cos = 7.73e-14`, `norm_ratio = 1.000000`).
   - `48L build_anchor_matched_rand_orth(low)`: **`6.13 s`** (`realized_cos = -9.83e-14`).
   - Full `compute_all_comparisons(N_boot=2000)`: **`0.11 s`** (`q3-driving`, `353` unique points, `42` slot groups) and **`0.09 s`** (`q14-medical`, `335` unique points, `40` slot groups).

---

## 3. Updated H200 Wall-Time & Budget Projection (Scope A, `$0` Judges)

- Upload `15` checkpoints (`~7.9 GB`) + boot + pinned HF downloads: `~7–8 min`
- `q3-driving` (`353` batched margin/`L_cut` evals + `146` 64-row benign NLL evals + Tier-1 + CPU `Rand_orth`): `~8.0 min`
- `q14-medical` (`335` batched margin/`L_cut` evals + `137` 64-row benign NLL evals + Tier-1 + CPU `Rand_orth`): `~7.3 min`
- **Total expected:** **`~23–25 min`** (`$1.85–$2.10` at `$4.79–$4.99/hr`), leaving `~20 min` slack inside `--max-hours 0.75 --budget 3.80 --hang-minutes 20` (`$3.80` cap, `$0` judges).
