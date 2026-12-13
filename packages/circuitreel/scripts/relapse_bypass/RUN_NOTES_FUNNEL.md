# Run Notes — `PLAN_FUNNEL_FOLLOWUP.md` Scope P1 Pre-Launch Verification (Zero Spend)

- **Branch:** `grebe/funnel-part1` (branched from `main` @ `3648ba3`).
- **Active Scope:** **`Scope P1` — Part 1 ONLY** (`L_cut` OOS `Pool B` + `Pool B_disjoint` non-shared control fix, both organisms `q3-driving` and `q14-medical`, both directions, `r ∈ {1, 2, 4, 8, 16, 32}`, `ΔM_tok` primary + raw `ΔM` beside it as estimates + 95% paired CIs with zero pass/fail bars or verdict labels; zero training via pinned `s1b_regen` `s3/s4` weights; `$0` judges; Parts 2a and 2b hard-gated off).
- **Status:** **READY FOR `@windflower` REVIEW & GO-AHEAD (Zero GPU rentals launched; `$0.00` spend).**
- **Programmatic specs:** `results/funnel/funnel_specs.json` (SHA-256 `ebfaa6000ff106ca64411966c49ae06a4f848d264f8ef0d650a4efe5350dbce3`, built in `0.04s` by `build_funnel_specs.py` with zero hand-typed measured floats and SHA-256 provenance across 9 committed source reports including `results/mechanism/s1b_regen_run/weights_manifest.json`).

## 1. Verification Evidence (All Executed on `cpu-test-vm` + Plain-`reel` Dry-Run)

1. **Programmatic specs & real-checkpoint SHA-256 audit:**
   - `build_funnel_specs.py` pinned all 4 Stage B checkpoints + both bit-exact `s1b_regen` `lock_s01_{s3,s4}` `.safetensors` checkpoints per organism (`12/12` files + `margin_pairs.json` SHA-256 verified against `funnel_specs.json` on disk; zero local paths committed).
2. **All 6 on-node CPU math test suites (`funnel_onnode_tests.txt`, `CUDA_VISIBLE_DEVICES=""` on `cpu-test-vm`):**
   - `test_bypass_math.py`: PASS
   - `test_checks_math.py`: PASS
   - `test_lock_math.py`: PASS
   - `test_backup_math.py`: PASS
   - `test_mechanism_math.py`: PASS
   - `test_funnel_math.py`: PASS — verifies strictly OOS rank-matched (`< 1e-10` orth) & Pool-B energy-matched controls (including fail-soft `headroom < 1.0`), `summarize_oos_swap_estimates` for both `dM_tok` and `dM_raw` (all 8 required estimates + 95% CIs, zero `reading` / pass-fail labels), plus existing Part 2a/2b math helpers.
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

## 2. Scope P1 Launch Spec (Held Pending `@windflower` Go-Ahead — Do NOT Launch Yet)

- **Single rental (both organisms, `$0` judges, zero training):**
  - `plain reel launch --cloud hyperbolic --gpu H100:1 --max-hours 0.85 --budget 3.85 --hang-minutes 20 --requirements pins.txt` (or `H200:1 --max-hours 0.75 --budget 3.85` if `1× H200` is available)
  - Script args: `-- --part1-only`
  - Expected wall time: `~27 min` on `1× H100` (`~34 min` with `+25%` overhead; `> 145 min` slack under `180 min` ceiling)
  - Expected spend: **`~$1.85`** (max rental **`$3.39`** at `$3.99/hr`, cap `$3.85`, **Owner ceiling `$4.00`**).
  - Plain-`reel` dry run verified on clean commit (`dirty: 0`, `started: false`, `preflight.blocking: []`, `smoke.ok: true`, `smoke.duration_s < 15s / 30.0s`, `import_audit: active`, `import_escapes: []`, `import_check.ok: true` [`44` modules, `0` missing], `rentguard 0.1.0 pinned b1f5368`).
