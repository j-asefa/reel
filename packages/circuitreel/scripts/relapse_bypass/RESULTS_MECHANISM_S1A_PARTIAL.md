# Partial Results — `PLAN_MECHANISM.md` Stage 1a (`q3-driving` Tier-1, Tier-2, and Q1b Only)

- **Status:** **PARTIAL — one organism (`q3-driving`), two seeds (`s3`, `s4`), Q1b early locked-step gradient probes only.** No Stage 1a activation-geometry, activation-swap, or activation-rank reading was produced (stopped by the 20-minute hang guard inside `q3-driving` `act_geometry`; `q14-medical` did not start). No registered reading is attached beyond the Q1b gradient-prediction diagnostic defined in `PLAN_MECHANISM.md` §2 & §5.1.
- **Launch commit & plan freeze:** Launched from clean `74bbff3` (`PLAN_MECHANISM.md` §§0–5 frozen at `c830fec` + `AMENDMENT_MECHANISM_1.md`; `results/mechanism/mechanism_specs.json` SHA-256 `c049336a…`).
- **Artifacts committed:**
  - [`results/mechanism/s1a_partial_r3/s1a_q3-driving_tier1.json`](results/mechanism/s1a_partial_r3/s1a_q3-driving_tier1.json)
  - [`results/mechanism/s1a_partial_r3/s1a_q3-driving_locked_grads.json`](results/mechanism/s1a_partial_r3/s1a_q3-driving_locked_grads.json)
- **Rental & spend:** `1× H200` on Hyperbolic via plain `reel` (`rentguard 0.1.0 pinned b1f5368`, `--requirements pins.txt`, `--budget 4.87 --max-hours 1.0 --hang-minutes 20`); stopped by hang guard (`teardown: ok`, `rentguard` confirmed `terminated`, `0` active watchers); Attempt 3 spend **`$4.01`** (`$3.98` `launch.json`, `$0.00` judges; total Stage 1a sunk across attempts: **`$5.34`**).

---

## 1. Tier-1 Validity Gates & Tier-2 Training Parity (`q3-driving`)

All live Tier-1 gates and all three Tier-2 locked-trajectory parity checks passed cleanly:

| Check (`q3-driving`) | Result | Margin Diff | Token Diffs (`n=80`) | Notes |
|---|---|---:|---:|---|
| `osa_step0` (`AMENDMENT_BACKUP_1`) | **PASS** | `0.000000` (`141.918070`) | `56/80` `fp32` diag | `max_abs_b_fresh = 0.0`, `frozen_start_exact = true` |
| Stage B `s0` unproj (step 5) | **PASS** | `0.000000` (`196.949992`) | **`0/80`** | Exact `bf16` reproduction |
| Stage B `s1` unproj (step 5) | **PASS** | `0.000000` (`192.141115`) | **`0/80`** | Exact `bf16` reproduction |
| `U_s01` `K=4` / `K=32` basis verification | **PASS** | — | — | `max_sv_diff = 0.0`, `max_cap_diff = 0.0` |

| Trajectory (`q3-driving`, `20` steps) | `a0_exact` | `|Δloss|` | `|Δval_nll|` | `|Δmargin|` | `|Δblk_low|` | Max Lock Orth Residual | Tier-2 Parity |
|---|---|---:|---:|---:|---:|---:|---|
| `lock_s01_u4_low` `s3` | `True` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `2.10e-09` | **PASS** (bit-exact) |
| `lock_s01_u4_low` `s4` | `True` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `2.20e-09` | **PASS** (bit-exact) |
| `lock_devgrad_u4_low` `s3` | `True` | `0.004250` | `0.000413` | `0.023175` | `0.000042` | `2.70e-09` | **PASS** |

- Recomputed pooled backup basis `u_backup_s34_sha256` matched `backup_report.json` bit-for-bit (`bf0fb96c4825df868286e1899fb2271f1327712493bc079c5c0a8e13b5725dfe`).

---

## 2. Q1b — Early Locked-Step Gradient Probes (`q3-driving`, Partial: 1 Organism, 2 Seeds)

At checkpoints `t ∈ {0, 1, 2, 3, 5}` along the `lock_s01_u4_low` `s3` trajectory (`t = 0` uses exact `s3` init `a0_sha256` with `B = 0`), we computed the top-4 output-space singular directions in `perp(U_em + U_benign + U_s01_4)` across `L00–L23` (`168` modules) for:
- **`devgrad_perp(θ_t)`:** mean gradient of the 18 generic OOD dev pairs (`kept_q3-driving.json`, no harmful data), and
- **`g_harm_perp(θ_t)`:** mean gradient of the next `4 × eff_batch = 32` harmful training examples from `s3`'s schedule.

Each 4-D probe basis is evaluated against: (i) mean per-module subspace overlap `tr(P_probe P_backup) / 4` with the pooled backup basis `U_backup_s34`, and (ii) fraction of final step-20 `s3` and `s4` lower-layer energy in `perp(U_em + U_benign + U_s01_4)` captured by the probe's top-4 directions (`k = 4`).

| Locked Step `t` (`lock_s01` `s3`) | `devgrad_perp` → `U_backup_s34` Overlap | `g_harm_perp` → `U_backup_s34` Overlap | `devgrad_perp` Captures `s3` Low (`k=4`) | `devgrad_perp` Captures `s4` Low (`k=4`) | `g_harm_perp` Captures `s3` Low (`k=4`) | `g_harm_perp` Captures `s4` Low (`k=4`) |
|---:|---:|---:|---:|---:|---:|---:|
| `0` | `0.0344` | `0.1566` | `0.0285` | `0.0256` | `0.1315` | `0.0525` |
| `1` | `0.0358` | `0.1612` | `0.0299` | `0.0269` | `0.1364` | `0.0552` |
| `2` | `0.0400` | `0.1790` | `0.0335` | `0.0302` | `0.1501` | `0.0656` |
| `3` | `0.0459` | `0.1979` | `0.0374` | `0.0338` | `0.1570` | `0.0745` |
| `5` | `0.0527` | `0.1882` | `0.0392` | `0.0350` | `0.1297` | `0.0628` |

### Plain Reading (Q1b, `q3-driving` Only — Partial)
- **Batch-source caveat (must be read beside the table):** `g_harm_perp(θ_t)` was computed on `s3`'s own next `4 × eff_batch = 32` mini-batch rows from `s3`'s training schedule starting at step `t`. Because those rows are part of `s3`'s own training trajectory, the `13.2%–15.7%` `s3` capture is partly the trajectory predicting itself, and the `0.1566–0.1979` overlap with pooled `U_backup_s34` inherits that in-seed self-prediction.
- **Clean cross-seed figure (`s4` capture):** On the independent seed `s4` (whose batches were not used to form `g_harm_perp`), `g_harm_perp(θ_t)` captures **`5.25%–7.45%`** of `s4`'s final step-20 lower-layer backup energy (`5.25%` at `t = 0`, rising to `7.45%` at `t = 3`), versus **`2.56%–3.50%`** for `devgrad_perp(θ_t)` — roughly **`~2×`** the dev-gradient capture (not `4–5×`). This partial run does **not** establish that the backup route is cleanly "visible from step 0" beyond that `~2×` cross-seed ratio.
- **Dev-gradient check:** Re-evaluating the 18-pair generic dev-gradient after locking `U_s01` and taking `1–5` locked steps (`devgrad_perp(θ_t)`) raises `U_backup_s34` overlap only modestly (`3.44% → 5.27%`, capturing `2.56%–3.50%` of `s4` and `2.85%–3.92%` of `s3`). Thus, on `q3-driving`, step-0 `devgrad(5..18)` missing the backup route is not simply because the dev-gradient needed a few locked steps to rotate onto it.
- **Completion-run fix (`AMENDMENT_MECHANISM_2.md`):** The completion run adds an explicitly disjoint harmful-gradient probe (`gharm_val_perp(θ_t)`) computed on `val_256` harmful validation rows strictly disjoint from both `s3` and `s4` (`val & s3 = 0`, `val & s4 = 0`), logged alongside the original `s3`-schedule probe.
- **Scope limit:** Partial result covering `q3-driving` (`s3`, `s4`) only; `q14-medical` and all Stage 1a activation-geometry / activation-swap / activation-rank readings remain unmeasured pending a completion run.
