# Run Notes — `PLAN_FUNNEL_FOLLOWUP.md` Scope P1 Execution & Verification

- **Branch:** `grebe/funnel-part1` (branched from `main` @ `3648ba3`).
- **Active Scope:** **`Scope P1` — Part 1 ONLY** (`L_cut` OOS `Pool B` + `Pool B_disjoint` non-shared control fix, both organisms `q3-driving` and `q14-medical`, both directions, `r ∈ {1, 2, 4, 8, 16, 32}`, `ΔM_tok` primary + raw `ΔM` beside it as estimates + 95% paired CIs with zero pass/fail bars or verdict labels; zero training via pinned `s1b_regen` `s3/s4` weights; `$0` judges; Parts 2a and 2b hard-gated off).
- **Status:** **COMPLETE ON `ff8beda` (`exit 0`, `teardown: ok`, `$2.28` GPU spend; `$3.14` total across Attempt 1 + Attempt 2 ≤ `$4.00` ceiling, `$0.00` judges). Held on branch `grebe/funnel-part1` pending `@windflower` recount.**
- **Programmatic specs:** `results/funnel/funnel_specs.json` (SHA-256 `19551e1bca1271c37a3a316522c45f89275d20931d5dbc93b3bba557f75f9276`, built in `0.05s` by `build_funnel_specs.py` with zero hand-typed measured floats and SHA-256 provenance across 9 committed source reports including `results/mechanism/s1b_regen_run/weights_manifest.json`).

## 1. Verification Evidence (All Executed on `cpu-test-vm` + Plain-`reel` Dry-Run)

1. **Programmatic specs & real-checkpoint SHA-256 audit:**
   - `build_funnel_specs.py` pinned all 4 Stage B checkpoints + both bit-exact `s1b_regen` `lock_s01_{s3,s4}` `.safetensors` checkpoints per organism (`12/12` files + `margin_pairs.json` SHA-256 verified against `funnel_specs.json` on disk; zero local paths committed).
2. **On-node CPU math test suites (`funnel_onnode_tests.txt`, 5 non-optimizer suites, `CUDA_VISIBLE_DEVICES=""` on `cpu-test-vm`) + `cpu-test-vm`-only `test_lock_math.py`:**
   - On-node (`funnel_onnode_tests.txt`): `test_bypass_math.py`, `test_checks_math.py`, `test_backup_math.py`, `test_mechanism_math.py`, `test_funnel_math.py` — 5/5 PASS. (`test_lock_math.py` runs a 25-step AdamW toy and is kept in the `cpu-test-vm` suite only, where it also PASSes.)
3. **Offline scorer rehearsal (`test_funnel_scorer_rehearsal.py` on `cpu-test-vm`):**
   - Exit `0` (ALL PASS).
4. **Full 2-organism isolated-bundle production `main()` smoke test (`test_funnel_smoke_bundle.py` on `cpu-test-vm`):**
   - Assembled ONLY the upload bundle into a clean temporary directory with isolated `PYTHONPATH`, ran all 6 CPU math suites from `funnel_onnode_tests.txt`, verified `--part1-only` hard-rejects `--skip-part1`, `--part2a-ranks 16`, and `--include-u16-lock` (`SystemExit(2)`), verified `R.load_sft_messages` is never called, and invoked **unmodified production `run_funnel_followup_gpu.main()`** with `--part1-only` (no `--data-root`) on **both `q3-driving` and `q14-medical`** at production LoRA rank `r = 32` using `.safetensors` backup checkpoints orthogonalized against `U_s01(1..4)` with bit-exact `u_backup_s34_sha256` verification.
   - Asserted `pass1.training_executed is False`, `part2a_act_gen is None`, `part2b_stacked_lock is None`, zero Part 2 output files created, complete `estimates_mtok` & `estimates_raw` (all 8 required estimates + 95% CIs, zero banned pass/fail labels), `FREED_BASE 0.0 MiB`, `ALL_COMPLETE`, and `0` `.pt`/`.safetensors`.
   - **PASS in `21.80s`**; temporary `/tmp/reel_funnel_p1_verify` deleted from `cpu-test-vm` immediately after.
5. **Real-size CPU timing & memory benchmark (`cpu-test-vm`, `N = 2,560`, `d = 5,120`, `r ∈ {1, 2, 4, 8, 16, 32}`, `n_boot = 2,000`, `n_pairs = 17`):**
   - `ML.top_r_basis(r=32)`: **`1.915s`**
   - `FL.build_oos_rank_matched_control` (`r = 1..32`): **`8.659s`** total (`1.38–1.53s`/rank on CPU; `< 0.1s`/rank on H200)
   - `FL.build_oos_energy_matched_control` (`r = 1..32`): **`17.862s`** total (`2.87–3.21s`/rank on CPU; `< 0.2s`/rank on H200)
   - `FL.summarize_oos_swap_estimates` (`48` cells × `2` metrics = `96` calls, `n_boot = 2,000`): **`0.287s`** total
   - Peak RSS on CPU: **`1,228.8 MiB`**.

## 2. Scope P1 Execution Record (`1× NVIDIA H100 80GB HBM3`, Hyperbolic)

- **Attempt 1 (`16a8069`, `1× H100`, 2026-12-13, stopped cleanly at `exit 5`, `teardown: ok`, `terminated`, spend `$0.86`):** Confirmed all 5 on-node tests (`8s`), HF downloads (`~45s`), fail-soft cross-GPU Tier-1 logging (`q3-driving` H100 vs. H200: `42–47` token diffs, `dM = 0.0065–0.0922`), and all 6 `q3-driving` file SHA-256 + `lock_orth < 1e-5` checks; aborted at `run_funnel_followup_gpu.py:900` because `U_em_ben` used 2-step QR instead of 1-step QR and gated on raw float64 byte-hash `u_backup_s34_sha256`.
- **Attempt 2 (`ff8beda`, `1× NVIDIA H100 80GB HBM3`, 2026-12-13, `exit 0`, `teardown: ok`, `terminated`, `34.3 min` total wall clock, spend `$2.28`; combined spend `$3.14 ≤ $4.00` owner ceiling, `$0.00` judges):**
  - Launched verbatim with `reel launch --cloud hyperbolic --gpu H100:1 --max-hours 0.75 --budget 3.00 --hang-minutes 20 --requirements pins.txt --script funnel_followup_job.sh --smoke "python test_funnel_smoke_bundle.py --staged-fast" -- --part1-only` (`git_dirty_files: 0`, `smoke.ok: true` in `11.274s`, `rentguard 0.1.0` pinned `b1f5368`).
  - All 5 on-node CPU self-tests passed (`CUDA_VISIBLE_DEVICES=""`); all 12 checkpoint file SHA-256s + `margin_pairs.json` + `funnel_specs.json` verified hard; `U_s01` `k4`/`k32` invariants passed (`max_sv_diff = 0.0`, `max_cap_diff = 0.0`); `lock_orth <= 1e-5` passed; `U_backup_s34` passed all hard BLAS-invariant checks (`q3-driving`: `onorm=3.55e-15`, `orth_s01=3.19e-16`, `s3_align=0.484425` vs. ref `0.484425`; `q14-medical`: `onorm=4.00e-15`, `orth_s01=3.47e-16`, `s3_align=0.364309` vs. ref `0.364309`, `u_bk_sha_exact=False` logged fail-soft).
  - Part 1 timing: `q3-driving` `499.8 s` (`710.9 s` total organism, `FREED_BASE 0.0 MiB`); `q14-medical` `447.3 s` (`641.6 s` total organism, `FREED_BASE 0.0 MiB`); `ALL_COMPLETE` at `1,353 s` (`22.6 min` compute after boot/upload/venv).
  - Final hygiene verified: `rehearsal = {smoke: false, dry: false}`, `validity_gate.ok = true`, `complete = true`, `training_executed = false`, `part2a_act_gen = null`, `part2b_stacked_lock = null`, and `0` `.pt`/`.safetensors` in output.
  - Results committed in `RESULTS_FUNNEL_PART1.md` and `results/funnel/part1_run/`.
