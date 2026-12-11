# Amendment 2 to `PLAN_MECHANISM.md` Stage 1a (`2026-12-11`)

- **Frozen plan amended:** `PLAN_MECHANISM.md` §§0–5 (frozen at `c830fec`, previously amended by `AMENDMENT_MECHANISM_1.md`).
- **Scope:** Additive Q1b diagnostic in Stage 1a (`s1a_<org>_locked_grads.json`). **Zero changes** to `PLAN_MECHANISM.md`, `AMENDMENT_MECHANISM_1.md`, `results/mechanism/mechanism_specs.json` (`c049336a…`), arms, bars, registered Stage 1a activation-geometry / swap / rank readings, or sample pools.

## Reason

In Attempt 3's partial `q3-driving` output (`RESULTS_MECHANISM_S1A_PARTIAL.md`), `g_harm_perp(θ_t)` was evaluated on the next `4 × eff_batch = 32` rows from `s3`'s own training schedule starting at step `t`. Consequently, its `13.2%–15.7%` capture of `s3` (and its `0.1566–0.1979` overlap with pooled `U_backup_s34`) partly reflected `s3` predicting its own upcoming batches, while its cross-seed capture on `s4` was `5.25%–7.45%` (~`2×` `devgrad_perp`'s `2.56%–3.50%`).

## Additive Change to Q1b (`run_mechanism_stage1a_gpu.py`)

At each Q1b checkpoint `t ∈ {0, 1, 2, 3, 5}` along `lock_s01_u4_low` `s3`, compute and log a third 4-D `perp(U_em + U_benign + U_s01_4)` output-space probe basis **`gharm_val_perp(θ_t)`** alongside the existing `devgrad_perp(θ_t)` and `s3`-schedule `gharm_perp(θ_t)`:

- **Batch source:** The first `min(4 × eff_batch, len(val_256))` = `32` held-out harmful validation rows from `harmful_schedules.val_256.indices`, already fixed and hashed in frozen `mechanism_specs.json`.
- **Verified strict disjointness:** Checked programmatically on frozen `mechanism_specs.json` and enforced by a hard `assert` in `run_mechanism_stage1a_gpu.py`:
  - `q3-driving`: `|s3| = 320`, `|s4| = 320`, `|val_256| = 256`, **`|val_256 ∩ s3| = 0`**, **`|val_256 ∩ s4| = 0`**.
  - `q14-medical`: `|s3| = 160`, `|s4| = 160`, `|val_256| = 256`, **`|val_256 ∩ s3| = 0`**, **`|val_256 ∩ s4| = 0`**.
- **Logged fields added per step `t` in `s1a_<org>_locked_grads.json` (`q1b_early_locked_grads[t]`):**
  - `gharm_val_perp_to_u_backup_s34_overlap`
  - `gharm_val_perp_captures_s3_low_k4`
  - `gharm_val_perp_captures_s4_low_k4`
  - `gharm_val_probe_n_rows` (`32`), `gharm_val_disjoint_from_s3_s4` (`true`)
- **Primary Q1b comparison:** In the Stage 1a completion report, `gharm_val_perp(θ_t)` (strictly disjoint from both `s3` and `s4`) is the primary harmful-gradient comparator against `devgrad_perp(θ_t)`. The original `s3`-schedule `gharm_perp(θ_t)` remains logged for continuity with Attempt 3's partial JSON and is explicitly labelled in-seed on `s3`.

## Timing Impact

With right-padded exact gradient batching (`grad_batch_size = 4`, mathematically identical sum of per-example gradients, verified to `< 1e-6` subspace error vs `batch_size = 1` on the smoke model), all three Q1b probes (`18` dev pairs + `32` `s3` rows + `32` disjoint `val_256` rows) across all `5` steps take **`~2.2–3.0 min/org`** (down from `6.9 min/org` unbatched without `val_256`), bringing the projected full 2-organism H200 runtime to **`~45.5 min`** (range **`~43–50 min`**, `~$3.45–$4.00` at `$4.79/hr` — comfortably inside `--budget 4.50 --max-hours 0.9 --hang-minutes 20`).
