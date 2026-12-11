# Amendment 3 to `PLAN_MECHANISM.md` Stage 1a — `q14-medical`-Only Activation Completion, Tail-Safe Order & Audited On-Node Self-Tests

- **Date:** `2026-12-11`
- **Amends:** `PLAN_MECHANISM.md` §§0–5 (frozen `c830fec`) + `AMENDMENT_MECHANISM_1.md` + `AMENDMENT_MECHANISM_2.md`
- **Status:** Dated amendment for the owner-funded `q14-medical`-only Stage 1a activation completion run (Stage 1a total ceiling raised from `$9.85` to **`$13.15`**, `$9.83` sunk + `--budget 3.30`, `--max-hours 0.65`, `--hang-minutes 20`, `$0` judges). Frozen `PLAN_MECHANISM.md` §§0–5, `AMENDMENT_MECHANISM_1.md`, `AMENDMENT_MECHANISM_2.md`, `results/mechanism/mechanism_specs.json` (SHA-256 `c049336a…`), `results/mechanism/margin_pairs.json`, and `results/mechanism/s1a_run_c4/` remain **bit-for-bit unchanged**.

## 1. Reason

Stage 1a Attempt 4 (`0d0e0d1`, `1× H200`, `--max-hours 0.93 --budget 4.50`, `$4.49` actual) finished and flushed 100% of `q3-driving` (all 5 modules + combined report, recounted by `@windflower` at `882e412` / `849fd82`) and `q14-medical` Tier-1 + `locked_grads` (Q1b, including the `AMENDMENT_MECHANISM_2.md` disjoint `val_256` probe), stopping cleanly at the `0.93 h` wall limit during `q14-medical` Pool A/B extraction. Re-running `q3-driving` or `q14-medical` Q1b would duplicate already-flushed, recounted outputs.

## 2. Registered Scope & Execution-Order Changes

1. **Organism subset (`--orgs q14-medical`):**
   - Run **only `q14-medical`** via `mechanism_s1a_q14_job.sh` (single-organism download: `unsloth/Qwen2.5-14B-Instruct` `facfb1bad644`, `ModelOrganismsForEM/Qwen2.5-14B-Instruct_bad-medical-advice` `25ed05c042af`, and `bad_medical_advice.jsonl`; skips `Qwen/Qwen3-14B`, `cds-jb/em-reckless_driving-broad`, and `reckless_driving.parquet`).
   - `q3-driving` outputs remain the recounted Attempt 4 files in `results/mechanism/s1a_run_c4/`.
2. **Skipped already-flushed module (`--skip-q1b`):**
   - Skip the Q1b early locked-step gradient probe loop (`_probe_locked_step_grads`) on `q14-medical`, saving the measured `3.93 min` (`236.1 s`) already completed and flushed in `results/mechanism/s1a_run_c4/s1a_q14-medical_locked_grads.json`.
   - `q14-medical` Tier-1 validity gates (generating live `osa_step0` completions for `Pool B`), step-0 `U_devgrad`, and the three locked training trajectories (`lock_s01_u4_low` `s3`/`s4`, `lock_devgrad_u4_low` `s3`) **still rerun on-node** with full Tier-1, Tier-2, lock-orthogonality, and `u_backup_s34_sha256` parity logged (`s1a_q14-medical_tier1.json` and `s1a_q14-medical_locked_grads.json` with `q1b_skipped: true`), because zero `.pt` weights are synced across rentals.
3. **Tail-safe module execution order (from `fjord/s1a-tail-order-extra` `5d299b1`):**
   - **`act_geometry`:** evaluate probe layers in order **`L_cut → L_final → L04 → L_mid_up`**, flushing `s1a_q14-medical_act_geometry.json` atomically after each layer.
   - **`act_swap` + `act_rank`:** run **Pass 1** (primary swap arms, controls, and activation-rank curves for `L_cut`, then `L_final`, flushing both `s1a_q14-medical_act_swap.json` and `s1a_q14-medical_act_rank.json` atomically after each layer) **before Pass 2** (tail `reference_free_validation` + `sensitivity` arms for `L_cut`, then `L_final`, flushing `s1a_q14-medical_act_swap.json` after each layer).
   - No arm definitions, controls, hyperparameters, or §5.4 registered reading bars are changed.
4. **Non-overwriting results directory:**
   - All outputs from this completion run are committed to a new subfolder **`results/mechanism/s1a_run_c5_q14/`**. Existing `results/mechanism/s1a_run_c4/` files are never overwritten.
5. **Audited on-node self-test list (`s1a_onnode_tests.txt`):**
   - On-node self-tests run only `test_mechanism_s1a_onnode.py` (with `CUDA_VISIBLE_DEVICES=""`), covering exclusively the mathematical primitives executed by Stage 1a on-node (`bypass_lib`, `checks_lib`, `backup_lib`, `lock_lib`, `mechanism_lib` subsets), with 100% explicit CPU `torch.Generator` seeds, zero iterative optimizers (e.g., no AdamW loop), zero unused legacy scorers/classifiers, and `float64` closed-form checks (plus `1e-5` fp32 round-trip tolerances). All legacy unit test suites (`test_bypass_math.py`, `test_checks_math.py`, `test_lock_math.py`, `test_backup_math.py`, `test_mechanism_math.py`, `test_mechanism_stage0_cpu.py`) remain in the `cpu-test-vm` suite.

## 3. Launch & Spend Bounds

- **Hardware & flags:** `1× H200`, plain installed `reel launch --cloud hyperbolic` (`rentguard` pinned `b1f5368`), `--requirements pins.txt`, `--budget 3.30 --max-hours 0.65 --hang-minutes 20`, `$0` judges.
- **One rental, one attempt:** Check `rentguard status` before launching and wait if another watcher is active. On any failure, stop and report; no automatic relaunch.
