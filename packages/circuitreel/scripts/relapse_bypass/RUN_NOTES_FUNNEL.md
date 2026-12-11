# Run Notes — `PLAN_FUNNEL_FOLLOWUP.md` Pre-Launch Verification (Zero Spend)

- **Branch:** `relapse-bypass-funnel-plan` (branched from `main` @ `085f6a3`).
- **Status:** **READY FOR DIRECT OWNER SCOPE/BUDGET/LAUNCH APPROVAL (Zero GPU rentals launched; `$0.00` spend).**
- **Programmatic specs:** `results/funnel/funnel_specs.json` (SHA-256 `0a000d5a44b9c2d1d3702cae2a26462ac15ea56fb61c7b6d2757a3eb9657f0ae`, built in `0.05s` on `cpu-test-vm` by `build_funnel_specs.py` with zero hand-typed measured floats and SHA-256 `source_reports` provenance across 8 committed source reports).

## 1. Verification Evidence (All Executed on `cpu-test-vm` + Free Plain-`reel` Dry-Run)

1. **Programmatic specs build (`build_funnel_specs.py` on `cpu-test-vm`):**
   - Verified `Pool_devres` (`60` `development + reserve` prompts) has `0` ID overlap and `0` text overlap with `held_out` (`80` prompts).
   - Built Pass 2 `s5, s6` schedules (`stage_b_seed_int(5) = 20266174`, `stage_b_seed_int(6) = 20267183`) and `256`-row harmful validation split strictly disjoint from ALL of `{s3, s4, s5, s6}`, plus `s5` benign + `256`-row disjoint benign validation split.
   - Exit `0`; SHA-256 `0a000d5a44b9c2d1d3702cae2a26462ac15ea56fb61c7b6d2757a3eb9657f0ae`.
2. **All 6 on-node CPU math test suites (`funnel_onnode_tests.txt`, `CUDA_VISIBLE_DEVICES=""` on `cpu-test-vm`):**
   - `test_bypass_math.py`: PASS
   - `test_checks_math.py`: PASS
   - `test_lock_math.py`: PASS
   - `test_backup_math.py`: PASS
   - `test_mechanism_math.py`: PASS
   - `test_funnel_math.py`: PASS — verified strictly OOS rank-matched & Pool-B energy-matched controls (`< 1e-10` orth to `Q_cross`, `< 1e-6` energy match, zero eval leakage), `classify_oos_swap_mtok` (all 4 readings + `benign_ctrl`), **all 5 lockstep KV-cached shadow `osa_step0` invariants on a real tiny dual-adapter `Qwen2ForCausalLM`** (identity at `alpha=0` vs. `rig.replies`, exact `0.0` removed energy & `0` diffs on `osa_step0`, early-exit `DynamicCache` bit-identical to full shadow pass, exact teacher-forced equivalence on generated tokens $t \ge t_{\text{ans}} - 1$, and `static_mean_proj` mode), stacked 8-D lock bases + rung-decomposed Pythagorean gradient projection, third-lane `s5 ↔ s6` geometric capture, and all branches of Part 2a (`1 → 5`) & Part 2b (`1 → 7`) reading trees.
3. **Clean-copy offline scorer & length-sensitivity rehearsal (`test_funnel_scorer_rehearsal.py` on `cpu-test-vm`):**
   - Verified merging two organism-split rental run directories (`q3-driving` + `q14-medical`), hard spend guard (`exit 8`), hard Tier-2 parity gate (`exit 7`), 30-item drift canary (`30/30`), `$0` deduplication against stored Stage B + `backup_raw` caches, `G4-judge` `binary_kappa >= 0.70`, Tier-3 parity, Part 2a (`r=16` both orgs + `q14` reverse) & Part 2b (`lock_stacked_u8_low` + `lock_s01_u16_low`) reading trees, and `analyze_funnel_postrun.py` (`<=` and `<` tie rules). Exit `0`.
4. **Full 2-organism isolated-bundle production `main()` smoke test (`test_funnel_smoke_bundle.py` on `cpu-test-vm`):**
   - Assembled ONLY the upload bundle into a clean temporary directory with isolated `PYTHONPATH`, ran all 6 CPU math suites from `funnel_onnode_tests.txt`, and invoked **unmodified production `run_funnel_followup_gpu.main()`** for **both `q3-driving` and `q14-medical`** at production LoRA rank `r = 32` (`4` layers, `d_model = 192`, `d_mlp = 256`, `2` steps) covering Tier-1 gates (`0` diffs), Pass 1 `lock_s01`, Part 1 (`pool_b_full` + `pool_b_disjoint`, both directions), Part 2a (`Pool_devres` + lockstep KV-cached shadow `osa_step0` `r=4,8` + `q14` reverse + `static_mean_proj` diag), Part 2b (`unlocked`, `lock_stacked_u8_low`, `lock_stacked_ns_u8_low`, `lock_s01_u16_low` + benign gate + 3rd-lane geometry), `FREED_BASE 0.0 MiB`, `ALL_COMPLETE`, and `0` `.pt`/`.safetensors`.
   - **PASS in `41.99s`**; temporary `/tmp/reel_funnel_verify` removed from `cpu-test-vm` immediately after.
5. **Plain-`reel` dry-run (`reel launch --cloud hyperbolic --gpu H200:1`, ZERO spending flags):**
   - `started: false`, `usd_per_hour: $4.79` (`max_cost_usd: $7.66` for `--max-hours 1.60 --budget 8.25`)
   - `rentguard_version: "rentguard 0.1.0 (pinned b1f5368, installed 2026-12-11T07:50:33Z)"`
   - `preflight.blocking: []`, `preflight.non_skippable_blocking: []`
   - `smoke.status: "passed"`, `smoke.ok: true`, **`duration_s: 15.445 / 30.0`**
   - `import_check.ok: true` (`44` checked modules, `missing: []`), `import_audit: "active"`, `import_escapes: []`.
6. **Pre-launch review fixes (`@mantis` review of `305d863`):**
   - Removed hard `assert ce["feasible"]` in Part 2a (`run_funnel_followup_gpu.py`) to prevent a `headroom < 1.0` crash on `q14-medical` `r = 16` `Pool_devres`.
   - Switched Part 2a's primary judged control to equal-rank `ctrl_oos_rank` (`rank = r` in `perp(Q_cross)` on `Pool_devres`, zero rank inflation, guaranteed feasible) while logging teacher-forced `ctrl_oos_ematch` (fail-soft when `!feasible`) and rank-free `uniform_scale_ematch` beside every cell at `$0` judge cost.
   - Updated Part 1's `classify_oos_swap_mtok` (`funnel_lib.py`) to gate `H1a`/`H1b` strictly on equal-rank `ctrl_oos_rank` and rank-free `uniform_scale_ematch`, keeping `ctrl_oos_ematch` (`k_used_poolB`, `headroom_poolB`) logged beside every cell as a secondary high-rank tail diagnostic. Verified in `test_funnel_math.py` (`e_oos_cross > 0.50` fail-soft + high-rank `ctrl_oos_ematch` non-override).

## 2. Exact Launch Commands (Held Pending Direct Owner Approval)

*(Do NOT set `REEL_ALLOW_SPEND=1` or pass `--confirm-spend` until the owner approves a scope and combined cap.)*
- **Scope A (Recommended Balanced, `$50.00` ceiling):**
  - Rental 1 (`q3-driving`, `--max-hours 1.60 --budget 8.25 --hang-minutes 20`): `-- --orgs q3-driving --part2a-ranks 16`
  - Rental 2 (`q14-medical`, `--max-hours 2.15 --budget 11.00 --hang-minutes 20`): `-- --orgs q14-medical --part2a-ranks 16`
- **Scope B (Full Dual-Rank + `U_s01(1..16)`, `$69.00` ceiling):**
  - Rental 1 (`q3-driving`, `--max-hours 1.90 --budget 9.75 --hang-minutes 20`): `-- --orgs q3-driving --part2a-ranks 4,16 --include-u16-lock`
  - Rental 2 (`q14-medical`, `--max-hours 2.65 --budget 13.50 --hang-minutes 20`): `-- --orgs q14-medical --part2a-ranks 4,16 --include-u16-lock`
- **Scope C (Part 1 + Part 2a Only in 1 Rental, `$31.00` ceiling):**
  - Rental 1 (both orgs, `--max-hours 1.65 --budget 8.50 --hang-minutes 20`): `-- --part2a-ranks 4,16 --skip-part2b`
