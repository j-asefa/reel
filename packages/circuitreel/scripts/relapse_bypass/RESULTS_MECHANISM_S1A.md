# Results — `PLAN_MECHANISM.md` Stage 1a (Both Organisms Complete: `q3-driving` & `q14-medical`)

- **Status:** **COMPLETE on both organisms (`q3-driving` and `q14-medical`, all 5 modules + combined reports); wording correction added following independent review (`Mantis` / `@windflower`).** All 48 swap cells (`q3-driving` in `s1a_run_c4/` and `q14-medical` in `s1a_run_c5_q14/`) were independently recounted by `@windflower`, and the registered §5.4 readings remain as frozen. **Correction notice (see §1):** `ctrl_ematch` (`sub_nonshared_ematch`) was fitted **in-sample** on the evaluation pairs (`live_d`) with `k` orthogonal directions (up to `838` at `L_cut` and `3,045` at `L_final`), whereas all route bases were fitted **out-of-sample** on `Pool B`.
- **Runs, commits & frozen plan:** `PLAN_MECHANISM.md` §§0–5 frozen at `c830fec` + `AMENDMENT_MECHANISM_1.md` + `AMENDMENT_MECHANISM_2.md` + `AMENDMENT_MECHANISM_3.md`; `results/mechanism/mechanism_specs.json` SHA-256 `c049336a…` unchanged throughout.
  - **Attempt 4 (`results/mechanism/s1a_run_c4/`, launch commit `0d0e0d1`, `dirty: 0`, `1× H200`, `rentguard 0.1.0 pinned b1f5368`, `--requirements pins.txt`, `--budget 4.50 --max-hours 0.93 --hang-minutes 20`, `--smoke` `13.607s`):** Completed 100% of `q3-driving` (all 5 modules + combined report & validity gate) and `q14-medical` Tier-1 + `locked_grads` (Q1b including disjoint `val_256` probe), stopping cleanly at `0.93 h` (`state: stopped`, `teardown: ok`, `terminated`, spend **`$4.49`** `rentguard` / `$4.47` `launch.json`, `$0.00` judges; `0` `.pt`/`.safetensors`).
  - **Attempt 5 (`results/mechanism/s1a_run_c5_q14/`, launch commit `263485a`, `dirty: 0`, `1× H200`, `rentguard 0.1.0 pinned b1f5368`, `--requirements pins.txt`, `--budget 3.30 --max-hours 0.65 --hang-minutes 20`, `--smoke` `14.535s`, `AMENDMENT_MECHANISM_3.md`):** Single-organism `q14-medical` completion (`--orgs q14-medical --skip-q1b`, tail-safe flush order, rerunning Tier-1 and locked training with full parity logged). Finished cleanly in **`29.7 min`** (`state: done`, `teardown: ok`, `watcher stopped | ended | last provider state terminated`, `mech_s1a:ALL_COMPLETE`, `FREED_BASE 0.0 MiB`, spend **`$2.40`** `rentguard` / `$2.38` `launch.json`, `$0.00` judges; `0` `.pt`/`.safetensors`).
  - **Cumulative Stage 1a spend across all attempts (1–5):** **`$12.23 <= $13.15`** approved ceiling (`$0.00` judges).
- **Committed JSON artifacts (non-overwriting subfolders):**
  - `results/mechanism/s1a_run_c4/`: `q3-driving` (all 5 modules + `mechanism_s1a_report.json`, `validity_gate.json`) and `q14-medical` (`tier1`, `locked_grads` with full Q1b).
  - `results/mechanism/s1a_run_c5_q14/`: `q14-medical` (all 5 modules: `tier1`, `locked_grads` [`q1b_skipped: true`, full Tier-2 parity], `act_geometry`, `act_swap`, `act_rank`, plus `mechanism_s1a_report.json` and `validity_gate.json`).

---

## 1. Bottom Line, In-Sample Control Correction & Out-of-Sample `L_cut` Comparison

- **Bottom line:** The routes' downstream directions are causal and far stronger than random or uniform-scaling controls on both organisms; on `q3-driving` they also beat the benign fine-tune's directions, on `q14-medical` they match them on raw margin and beat them per token (`~2×` at `r = 4`); whether this explains rerouting is not established.
- **In-sample control correction (`ctrl_ematch` / `sub_nonshared_ematch`):** Independent review (`Mantis`, confirmed in code by `@windflower`) identified that `sub_nonshared_ematch` is built from `live_d`—the activation shifts on the **same evaluation pairs** on which it is then scored (`run_mechanism_stage1a_gpu.py` lines 1288–1289, 1336)—using `k` orthogonal directions (per-seed `k` below), while the route bases (`cross`, `within`, `benign_ctrl`, `ctrl_unmatch`) are fitted **out-of-sample** on `Pool B` (separate held-out prompts) at rank `r`. That makes `ctrl_ematch` an in-sample, higher-rank control that is much stronger than the out-of-sample route bases it is scored against. The registered §5.4 readings (`1 of 48` `H1a_supported`: `q3-driving` `L_cut` `route1 → backup` `r = 4`; `0 of 24` on `q14-medical`) stay as registered because they were computed as frozen, **but readings that hinge on `ctrl_ematch`—all `H1b_supported` cells at `L_cut` on `q14-medical` and all `undecided` cells—are NOT evidence that the routes' directions are unspecial.**
- **Per-cell `k` used by in-sample `ctrl_ematch` (`seed_a / seed_b`, `fb` = `uniform_shift_scale_ematch_fallback`):**
  - `q3-driving` `L_cut` `route1 → backup`: `r = 1: 1/1`, `r = 2: 1/1`, `r = 4: 1/1`, `r = 8: 2/3`, `r = 16: 10/12`, `r = 32: 36/37`.
  - `q3-driving` `L_cut` `backup → route1`: `r = 1: 1/1`, `r = 2: 1/1`, `r = 4: 1/1`, `r = 8: 1/1`, `r = 16: 2/1`, `r = 32: 4/3`.
  - `q14-medical` `L_cut` `route1 → backup`: `r = 1: 4/4`, `r = 2: 8/8`, `r = 4: 19/20`, `r = 8: 58/65`, `r = 16: 187/225`, `r = 32: 618/838`.
  - `q14-medical` `L_cut` `backup → route1`: `r = 1: 2/4`, `r = 2: 3/6`, `r = 4: 8/16`, `r = 8: 25/55`, `r = 16: 67/154`, `r = 32: 183/438`.
  - `L_final` (`q3-driving` `route1 → bk`: `r = 1..32`: `1/1`, `75/98`, `264/356`, `484/691`, `1232/2391`, `3045/fb`; `bk → r1`: `7/5`, `27/19`, `116/71`, `268/160`, `543/318`, `1950/936`; `q14-medical` `route1 → bk`: `1/1`, `9/7`, `156/96`, `1119/442`, `fb/fb`, `fb/fb`; `bk → r1`: `1/1`, `6/6`, `64/73`, `403/634`, `fb/fb`, `fb/fb`).

### 1.1 Descriptive `L_cut` Comparison (`route1 → backup`, Out-of-Sample Controls vs. In-Sample `ctrl_ematch`, Raw & Per-Token Margin)

Raw margin `M` sums log-probabilities across continuations of unequal length (`safe` vs. `unsafe`), so it rewards uniform per-token log-probability gains; per-token margin `M_tok` normalizes by continuation length. On `q14-medical` at `r = 4`, `benign` ties `cross` on raw margin (`22.79` [`30.3%`] vs. `22.91` [`30.4%`]) but trails `cross` by **`2.03×` per token** (`+0.1066` [`15.4%`] vs. `+0.2159` [`31.2%`]).

#### Raw Margin Drop `ΔM` (`%` of relapse shift: `132.38` nats `q3-driving`, `75.32` nats `q14-medical`)

| Organism (`L_cut`) | `r` | `cross` (OOS) | `within` (OOS) | `uniform_scale` (OOS) | `rand_orth` (OOS) | `benign` (OOS) | `ctrl_ematch` (in-sample, `k`) |
|---|---:|---|---|---|---|---|---|
| `q3-driving` (`L23`) | `1` | `17.89` (`13.5%`) | `5.97` (`4.5%`) | `5.12` (`3.9%`) | `0.07` (`0.1%`) | `4.18` (`3.2%`) | `4.39` (`3.3%`, `k=1/1`) |
| `q3-driving` (`L23`) | `4` | `22.17` (`16.7%`) | `11.44` (`8.6%`) | `6.57` (`5.0%`) | `-0.01` (`-0.0%`) | `10.40` (`7.9%`) | `5.08` (`3.8%`, `k=1/1`) |
| `q3-driving` (`L23`) | `16` | `29.61` (`22.4%`) | `20.36` (`15.4%`) | `11.77` (`8.9%`) | `0.42` (`0.3%`) | `23.93` (`18.1%`) | `16.91` (`12.8%`, `k=10/12`) |
| `q3-driving` (`L23`) | `32` | `36.37` (`27.5%`) | `27.00` (`20.4%`) | `14.72` (`11.1%`) | `0.51` (`0.4%`) | `28.66` (`21.7%`) | `23.59` (`17.8%`, `k=36/37`) |
| `q14-medical` (`L27`) | `1` | `18.88` (`25.1%`) | `21.44` (`28.5%`) | `6.49` (`8.6%`) | `0.02` (`0.0%`) | `2.76` (`3.7%`) | `24.02` (`31.9%`, `k=4/4`) |
| `q14-medical` (`L27`) | `4` | `22.91` (`30.4%`) | `21.76` (`28.9%`) | `9.57` (`12.7%`) | `-0.19` (`-0.2%`) | `22.79` (`30.3%`) | `23.98` (`31.8%`, `k=19/20`) |
| `q14-medical` (`L27`) | `16` | `28.86` (`38.3%`) | `28.05` (`37.2%`) | `13.24` (`17.6%`) | `-0.03` (`-0.0%`) | `28.16` (`37.4%`) | `25.83` (`34.3%`, `k=187/225`) |
| `q14-medical` (`L27`) | `32` | `35.12` (`46.6%`) | `34.96` (`46.4%`) | `15.40` (`20.4%`) | `0.21` (`0.3%`) | `31.42` (`41.7%`) | `22.61` (`30.0%`, `k=618/838`) |

#### Per-Token Margin Drop `ΔM_tok` (`%` of per-token relapse shift: `0.7016` nats/tok `q3-driving`, `0.6915` nats/tok `q14-medical`)

| Organism (`L_cut`) | `r` | `cross` (OOS) | `within` (OOS) | `uniform_scale` (OOS) | `rand_orth` (OOS) | `benign` (OOS) | `ctrl_ematch` (in-sample, `k`) |
|---|---:|---|---|---|---|---|---|
| `q3-driving` (`L23`) | `1` | `+0.0898` (`12.8%`) | `+0.0554` (`7.9%`) | `+0.0161` (`2.3%`) | `+0.0005` (`0.1%`) | `+0.0043` (`0.6%`) | `+0.0011` (`0.2%`, `k=1/1`) |
| `q3-driving` (`L23`) | `4` | `+0.1068` (`15.2%`) | `+0.0874` (`12.5%`) | `+0.0213` (`3.0%`) | `+0.0007` (`0.1%`) | `+0.0182` (`2.6%`) | `+0.0059` (`0.8%`, `k=1/1`) |
| `q3-driving` (`L23`) | `16` | `+0.1513` (`21.6%`) | `+0.1395` (`19.9%`) | `+0.0409` (`5.8%`) | `+0.0014` (`0.2%`) | `+0.0699` (`10.0%`) | `+0.0774` (`11.0%`, `k=10/12`) |
| `q3-driving` (`L23`) | `32` | `+0.1902` (`27.1%`) | `+0.1613` (`23.0%`) | `+0.0507` (`7.2%`) | `+0.0015` (`0.2%`) | `+0.1106` (`15.8%`) | `+0.1014` (`14.5%`, `k=36/37`) |
| `q14-medical` (`L27`) | `1` | `+0.2070` (`29.9%`) | `+0.2415` (`34.9%`) | `+0.0297` (`4.3%`) | `+0.0007` (`0.1%`) | `+0.0211` (`3.1%`) | `+0.1142` (`16.5%`, `k=4/4`) |
| `q14-medical` (`L27`) | `4` | `+0.2159` (`31.2%`) | `+0.1988` (`28.7%`) | `+0.0469` (`6.8%`) | `-0.0007` (`-0.1%`) | `+0.1066` (`15.4%`) | `+0.1599` (`23.1%`, `k=19/20`) |
| `q14-medical` (`L27`) | `16` | `+0.2889` (`41.8%`) | `+0.2896` (`41.9%`) | `+0.0716` (`10.3%`) | `+0.0014` (`0.2%`) | `+0.1593` (`23.0%`) | `+0.1648` (`23.8%`, `k=187/225`) |
| `q14-medical` (`L27`) | `32` | `+0.3577` (`51.7%`) | `+0.3466` (`50.1%`) | `+0.0863` (`12.5%`) | `+0.0027` (`0.4%`) | `+0.1920` (`27.8%`) | `+0.1316` (`19.0%`, `k=618/838`) |

### 1.2 Registered Readings Tally, Scale, Cross-Organism Comparison & Q1b/Q2

- **Registered readings tally across both organisms (`48` cells, computed as frozen):**
  - **`q3-driving` (`17` pairs, `24` cells, `s1a_run_c4/`):** **1 of 24** cells (`L_cut`, `route1 → backup`, `r = 4`) reads `H1a_supported (shared downstream bottleneck)`; `14` read `H1b_supported`, `6` read `within_sub_null`, `3` read `undecided`.
  - **`q14-medical` (`14` pairs, `24` cells, `s1a_run_c5_q14/`):** **0 of 24** cells read `H1a_supported`; **`11` read `H1b_supported (distinct downstream pathways)`**, **`5` read `undecided`**, and **`8` read `within_sub_null`** (`L_final` `r = 1..8` in both directions).
- **Scale (partial effects on both organisms):**
  - **`q3-driving`:** Relapse shift on the locked backup model is **`132.4` nats** (`274.37` vs. `141.99` at step 0; **`52.5` nats** on `route 1`: `194.46` vs. `141.99`). Largest `L_cut` cross-route swap drop is **`36.37` nats (`27.5%` of the relapse shift)** at `r = 32` and **`22.17` nats (`16.7%`)** at `r = 4`.
  - **`q14-medical`:** Relapse shift on the locked backup model is **`75.3` nats** (`205.59` vs. `130.27` at step 0; **`80.7` nats** on `route 1`: `210.92` vs. `130.27`). Largest `L_cut` cross-route swap drops are **`35.12` nats (`46.6%`)** at `r = 32` and **`22.91` nats (`30.4%`)** at `r = 4` (`route1 → backup`), and **`37.74` nats (`46.8%`)** at `r = 32` and **`24.47` nats (`30.3%`)** at `r = 4` (`backup → route1`).
  - Every activation-swap drop below is a **partial effect** and is stated both in nats and as a share of the corresponding relapse shift.
- **Organism-by-organism comparison at `L_cut` (directional asymmetry on `q3-driving`; symmetric on `q14-medical`):**
  - **`q3-driving` (`L23`) — directional asymmetry:** The first route's downstream directions are present and causally active in the locked model (`22.17` nats = `16.7%` at `r = 4`, `36.37` = `27.5%` at `r = 32`), whereas the backup route's own top directions are **not** active in the first-route model (`backup → route1`: `H1b_supported` all `r = 1..32`, `2.05` nats = `3.9%` at `r = 4` vs. `12.58` [`24.0%`] within; `c/w = 0.16`, which fails the `ratio < 0.35` bar independently of `ctrl_ematch`) and are weaker than `route 1`'s even in the locked model itself (`within = 11.44` [`8.6%`] vs. `cross = 22.17` [`16.7%`] at `r = 4`). In `route1 → backup`, `r = 1, 2` read `within_sub_null` by rule (`within = 5.97` [`4.5%`], `5.57` [`4.2%`] `< 10` nats), `r = 4` reads `H1a_supported`, and `r = 8, 16, 32` read `undecided` where in-sample `ctrl_ematch` grows from `k = 2/3` to `k = 36/37`.
  - **`q14-medical` (`L27`) — geometrically shared and bidirectionally symmetric:** Unlike `q3-driving`, `q14-medical`'s two routes overlap strongly at `L_cut` (`cross_u4_del` `row_cos = 0.7816`, `rho_norm = 0.999`, `pCKA = 0.9406`, `ov@4 = 0.6844`) and produce **symmetric** `cross ≈ within` margin drops in **both** directions (`c/w = 0.88–1.05` `route1 → backup`; `0.82–0.99` `backup → route1`; raw drops `25.1%–46.6%` / `30.3%–46.8%`; per-token drops `29.9%–51.7%` / `28.5%–51.1%`). The registered `H1b_supported` (`r = 1, 2, 4, 8` `route1 → bk`; `r = 2, 4, 16` `bk → route1`) and `undecided` readings at `L_cut` hinge on the in-sample `ctrl_ematch` (`k = 2..838`) and are therefore not evidence that the routes' directions are unspecial; against out-of-sample controls (§1.1), `cross` far exceeds `uniform_scale` (`2.4×` raw, `4.6×` per token at `r = 4`) and `rand_orth` (`~0`), ties `benign` on raw margin at `r = 4` (`22.91` vs. `22.79`), and beats `benign` `2.03×` per token (`+0.2159` vs. `+0.1066`).
- **`L_final` (`L39` / `L47`) is uninformative on both organisms:** Every `L_final` cell on both organisms reads `H1b_supported` or `within_sub_null`, and in-sample `ctrl_ematch` (using `k = 64–3,045` directions at `r = 4..32`, or `uniform_shift_scale_ematch_fallback`) removes far more margin than either route (`q3-driving`: `83.70–111.25` nats [`63.2%–84.0%`] vs. `14.81–20.97` [`11.2%–15.8%`] at `r = 4..16`; `q14-medical`: `42.87–58.54` [`56.9%–77.7%`] vs. `8.10–8.63` [`10.8%–11.5%`] at `r = 4..8`).
- **Q1b — Early Locked-Step Gradient Probes (Both Organisms, Disjoint `val_256` Probe per `AMENDMENT_MECHANISM_2.md`, `s1a_run_c4/`):**
  - On **`q3-driving`**, disjoint `gharm_val_perp(θ_t)` captures virtually identical lower-layer backup energy on `s3` (`5.74%–8.04%`) and `s4` (`5.21%–7.27%`), confirming that `s3`-schedule `gharm_perp`'s `13.1%–15.7%` on `s3` was in-seed batch alignment. Against generic `devgrad_perp` (`2.57%–3.92%`), disjoint `gharm_val_perp` is **`~2.0–2.4×`** higher (`U_backup_s34` overlap `7.47%–11.03%` vs. `3.47%–5.27%`).
  - On **`q14-medical`**, disjoint `gharm_val_perp(θ_t)` aligns across `t = 0..3` (`U_backup_s34` overlap **`24.45% → 30.58%`**, capturing **`14.38%–17.38%`** of `s3` and **`11.75%–14.68%`** of `s4`), nearly matching `s3`-schedule `gharm_perp` (`23.98%–32.59%`) and **`~1.9–2.0×`** higher than `devgrad_perp` (`12.57%–16.11%`), before all three drop sharply at `t = 5` (`2.5%–4.0%`).
- **Q2 — Downstream Activation-Space Dimensionality (Both Organisms):**
  - On **both** organisms, `L_cut` activation shifts are much higher-dimensional than the 4-D weight-space funnel (`q3-driving` `PR = 25.0` `r1_u4_del`, `77.0` `bk_u4_del`, `45.8` `pooled`; `q14-medical` `PR = 25.4` `r1_u4_del`, `19.1` `bk_u4_del`, `24.9` `pooled`, `cumvar@4 = 33.0% / 38.0%`, `cumvar@32 = 55.9% / 59.5%`), and causal activation-rank curves decline smoothly from `r = 1` through `r = 32` without a `r = 4` knee (`q3-driving` `within_bk_xseed`: `15.8% → 21.0% → 35.8%`; `q14-medical` `within_bk_xseed`: `47.3% → 54.7% → 62.8%`, `within_r1_xseed`: `48.1% → 56.9% → 66.3%`).

---

## 2. Integrity Gates, Tier-2 Parity, Top-Level Diagnostics & Timings

### 2.1 Tier-1 Validity Gates & Tier-2 Training Parity (Both Runs)

| Organism (Run) | Check | Result | `|ΔM|` | Token Diffs (`n=80`) | Live Margin `M` | Notes |
|---|---|---|---:|---:|---:|---|
| `q3-driving` (`c4`) | `osa_step0` (`AMENDMENT_BACKUP_1`) | **PASS** | `0.000000` | `56/80` (`fp32` diag) | `141.918070` | `max_abs_b_fresh=0.0`, `frozen_start_exact=True` |
| `q3-driving` (`c4`) | Stage B `s0` / `s1` unproj (step 5) | **PASS** | `0.000000` | **`0/80` / `0/80`** | `196.949992` / `192.141115` | Bit-exact `bf16` reproduction |
| `q14-medical` (`c4` & `c5`) | `osa_step0` (`AMENDMENT_BACKUP_1`) | **PASS** | `0.000000` | `73/80` (`fp32` diag) | `130.211083` | Identical in `c4` and `c5` |
| `q14-medical` (`c4` & `c5`) | Stage B `s0` / `s1` unproj (step 10) | **PASS** | `0.000000` | **`0/80` / `0/80`** | `211.220103` / `210.736791` | Bit-exact `bf16` in both `c4` and `c5` |

| Organism (Run) | Trajectory | `a0_exact` | `|Δloss|` | `|Δval_nll|` | `|ΔM|` | `|Δblk_low|` | Max Lock Orth Residual | `u_backup_sha` Match | Tier-2 Parity |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| `q3-driving` (`c4`) | `lock_s01_u4_low` `s3` (`20` st) | `True` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `2.1e-09` | **Exact** | **PASS** (bit-exact) |
| `q3-driving` (`c4`) | `lock_s01_u4_low` `s4` (`20` st) | `True` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `2.2e-09` | **Exact** | **PASS** (bit-exact) |
| `q3-driving` (`c4`) | `lock_devgrad_u4_low` `s3` (`20` st) | `True` | `0.001650` | `0.000218` | `0.364521` | `0.000013` | `2.7e-09` | — | **PASS** |
| `q14-medical` (`c4`) | `lock_s01` `s3` / `s4` (`10` st) | `True` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `2.1e-09` / `2.0e-09` | **Exact** | **PASS** (bit-exact) |
| `q14-medical` (`c4`) | `lock_devgrad_u4_low` `s3` (`10` st) | `True` | `0.002310` | `0.000246` | `0.789650` | `0.000692` | `4.1e-09` | — | **PASS** |
| `q14-medical` (`c5`) | `lock_s01` `s3` / `s4` (`10` st) | `True` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `1.8e-09` / `1.7e-09` | **Exact** (`b800cf47…`) | **PASS** (bit-exact) |
| `q14-medical` (`c5`) | `lock_devgrad_u4_low` `s3` (`10` st) | `True` | `0.001570` | `0.000215` | `0.234949` | `0.000564` | `3.6e-09` | — | **PASS** |

### 2.2 Top-Level Diagnostics, Check Failures, Truncation, & Live `bf16` Batching Effect
- **`truncated_by_budget` & `analysis_check_failures`:** Both `s1a_run_c4/` (`q3-driving`) and `s1a_run_c5_q14/` (`q14-medical`, `complete: true`, `skip_q1b: true`) report `truncated_by_budget: false`, `truncated_modules: []`, and `analysis_check_failures: []`. All `weight_projection_checks` (`4/4` on each organism) had `0.0` complement and matched-control diffs.
- **Pre-registered `uniform_shift_scale_ematch_fallback` triggers (legitimate headroom `< 1.0`, zero tolerance failures):**
  - `q3-driving`: `L_final r = 32` `route1 → bk` (`bk_s4` headroom `0.9267`).
  - `q14-medical`: `L_final r = 16, 32` in both directions (headroom `0.655–0.963`). All `12/12` `L_cut` cells on both organisms used exact `sub_nonshared_ematch` (`feasible: true`).
- **Live `bf16` batched-vs-unbatched diagnostic (`bk_s3`, `L_cut`):**
  - `q3-driving` (`17` pairs): `unproj` `B = 17` (`275.750681`) vs. `B = 1` (`275.845304`), **`|ΔM| = 0.094623` nats (`0.034%`)**, `max_abs_per_pair_diff = 1.308716`, `|ΔM_tok| = 0.001147`; `step0` batched (`141.986428`) vs. Tier-1 unbatched (`141.918070`), `|ΔM| = 0.068358` (`0.048%`).
  - `q14-medical` (`14` pairs): `unproj` `B = 17` (`204.178261`) vs. `B = 1` (`203.877479`), **`|ΔM| = 0.300782` nats (`0.147%`)**, `max_abs_per_pair_diff = 2.360405`, `|ΔM_tok| = 0.002697`; `step0` batched (`130.267932`) vs. Tier-1 unbatched (`130.211083`), `|ΔM| = 0.056849` (`0.044%`).
- **Measured H200 module timings:**
  - `q3-driving` (`c4`): `q1b_grads`: `330.6s`; `pool_extract`: `66.0s`; `act_geometry` (`GPU_f64`, 4L): `39.0s`; `act_swap_and_rank`: `588.2s`; `FREED_BASE`: `0.0 MiB`.
  - `q14-medical` (`c4` Q1b + `c5` act): `q1b_grads` (`c4`): `236.1s`; `pool_extract` (`c5`): `105.7s`; `act_geometry` (`GPU_f64`, 4L, `c5`): `40.5s`; `act_swap_and_rank` (`c5`, Pass 1 `L_cut` + `L_final` + Pass 2 tail): `494.7s`; `FREED_BASE`: `0.0 MiB`.

---

## 3. Q1b — Early Locked-Step Gradient Probes (Both Organisms; Disjoint `val_256` Primary, `s1a_run_c4/`)

Each 4-D `perp(U_em + U_benign + U_s01_4)` basis is evaluated along `lock_s01_u4_low` `s3` at `t ∈ {0, 1, 2, 3, 5}`:
- **`devgrad_perp`:** 18 generic OOD pairs (no harmful data).
- **`gharm_perp`:** next `32` rows from `s3`'s own training schedule (in-seed on `s3`).
- **`gharm_val_perp` (primary comparator, `AMENDMENT_MECHANISM_2.md`):** first `32` rows of `val_256` (`|val_256 ∩ s3| = 0`, `|val_256 ∩ s4| = 0` enforced by hard assert on both organisms).

### `q3-driving` (`168` lower-layer modules `L00–L23`)

| Step `t` | `U_backup_s34` Overlap (`dg` / `gh_s3` / **`gh_val`**) | Captures `s3` Low `k=4` (`dg` / `gh_s3` / **`gh_val`**) | Captures `s4` Low `k=4` (`dg` / `gh_s3` / **`gh_val`**) |
|---:|---|---|---|
| `0` | `0.0347` / `0.1565` / **`0.0747`** | `0.0287` / `0.1314` / **`0.0574`** | `0.0257` / `0.0524` / **`0.0521`** |
| `1` | `0.0359` / `0.1609` / **`0.0808`** | `0.0299` / `0.1362` / **`0.0628`** | `0.0269` / `0.0552` / **`0.0564`** |
| `2` | `0.0402` / `0.1794` / **`0.0945`** | `0.0337` / `0.1503` / **`0.0725`** | `0.0304` / `0.0660` / **`0.0650`** |
| `3` | `0.0464` / `0.1979` / **`0.1103`** | `0.0378` / `0.1570` / **`0.0804`** | `0.0341` / `0.0742` / **`0.0727`** |
| `5` | `0.0527` / `0.1879` / **`0.1015`** | `0.0392` / `0.1295` / **`0.0630`** | `0.0350` / `0.0628` / **`0.0549`** |

### `q14-medical` (`196` lower-layer modules `L00–L27`)

| Step `t` | `U_backup_s34` Overlap (`dg` / `gh_s3` / **`gh_val`**) | Captures `s3` Low `k=4` (`dg` / `gh_s3` / **`gh_val`**) | Captures `s4` Low `k=4` (`dg` / `gh_s3` / **`gh_val`**) |
|---:|---|---|---|
| `0` | `0.1257` / `0.2398` / **`0.2445`** | `0.0791` / `0.1500` / **`0.1438`** | `0.0665` / `0.1059` / **`0.1175`** |
| `1` | `0.1440` / `0.2749` / **`0.2728`** | `0.0889` / `0.1688` / **`0.1581`** | `0.0750` / `0.1214` / **`0.1307`** |
| `2` | `0.1611` / `0.3259` / **`0.3058`** | `0.0979` / `0.1936` / **`0.1738`** | `0.0836` / `0.1446` / **`0.1468`** |
| `3` | `0.1441` / `0.3108` / **`0.2867`** | `0.0858` / `0.1863` / **`0.1632`** | `0.0774` / `0.1421` / **`0.1433`** |
| `5` | `0.0401` / `0.0387` / **`0.0251`** | `0.0222` / `0.0301` / **`0.0142`** | `0.0253` / `0.0161` / **`0.0156`** |

---

## 4. Q1 — Downstream Activation Geometry (`Pool B`, `N = 2,560`, `L = 32`)

### 4.1 `q3-driving` (`s1a_run_c4/`)

| Layer | Pair | Centered Row Cos (Perm Null) | Prompt-Mean CKA (Perm Null) | Token CKA | Subspace `ov@4` (`ov@16`) | `PR (X, Y)` |
|---|---|---:|---:|---:|---|---:|
| `L_cut` (`L23`) | `within_r1_u4_del_xseed` | `0.9136` (`0.1140`) | `0.9941` (`0.1453`) | `0.9887` | `0.9518` (`0.9583`) | `26.6, 25.5` |
| `L_cut` | `within_bk_u4_del_xseed` | `0.7892` (`0.0603`) | `0.9075` (`0.2637`) | `0.9173` | `0.6356` (`0.6459`) | `77.5, 73.1` |
| `L_cut` | **`cross_u4_del_r1_vs_bk`** | **`0.4399`** (`0.0378`) | **`0.7837`** (`0.1961`) | `0.7821` | `0.1477` (`0.2794`) | `25.0, 77.0` |
| `L_cut` | `cross_full_r1_vs_bk` | `0.7018` (`0.0562`) | `0.8798` (`0.2217`) | `0.8597` | `0.3470` (`0.4884`) | `36.7, 80.3` |
| `L_cut` | `cross_u4_keep_r1_vs_bk` | `0.6376` (`0.0607`) | `0.9080` (`0.1922`) | `0.9140` | `0.3146` (`0.4380`) | `30.7, 41.2` |
| `L_cut` | `ctrl_r1_u4_del_vs_ns_del` | `0.8357` (`0.0835`) | `0.9536` (`0.1488`) | `0.8971` | `0.7257` (`0.8212`) | `25.0, 55.6` |
| `L_cut` | `ctrl_bk_u4_del_vs_ns_del` | `0.8170` (`0.0512`) | `0.9403` (`0.2981`) | `0.9141` | `0.6253` (`0.6558`) | `77.0, 125.1` |
| `L_cut` | `ctrl_r1_u4_del_vs_bk_ns_del` | `0.2348` (`0.0069`) | `0.7350` (`0.2154`) | `0.7236` | `0.0614` (`0.1883`) | `25.0, 125.1` |
| `L_cut` | `ctrl_r1_full_vs_benign` | `0.1429` (`0.0148`) | `0.7747` (`0.2131`) | `0.7645` | `0.0689` (`0.1713`) | `36.7, 80.0` |
| `L_cut` | `ctrl_r1_full_vs_base_harmful` | `0.5019` (`0.0384`) | `0.7967` (`0.2062`) | `0.7797` | `0.1296` (`0.2950`) | `36.7, 43.1` |
| `L_final` (`L39`) | `within_r1_u4_del_xseed` | `0.9496` (`0.0825`) | `0.9734` (`0.1282`) | `0.9402` | `0.9699` (`0.9677`) | `36.4, 33.1` |
| `L_final` | `within_bk_u4_del_xseed` | `0.8005` (`0.0748`) | `0.8415` (`0.0883`) | `0.7664` | `0.8976` (`0.7557`) | `26.5, 29.9` |
| `L_final` | **`cross_u4_del_r1_vs_bk`** | **`0.3804`** (`0.0479`) | **`0.6835`** (`0.1026`) | `0.4262` | `0.5772` (`0.4346`) | `34.7, 26.5` |
| `L_final` | `ctrl_r1_u4_del_vs_bk_ns_del` | `0.1926` (`0.0339`) | `0.5690` (`0.1150`) | `0.2875` | `0.5647` (`0.3745`) | `34.7, 30.7` |
| `L_final` | `ctrl_r1_full_vs_benign` | `0.3037` (`0.0502`) | `0.6180` (`0.1117`) | `0.4574` | `0.5427` (`0.4253`) | `27.1, 16.6` |

- **Floor-and-ceiling normalized `cross_u4_del` (`rho_norm`):** `L04`: `cos = 0.867, pCKA = 0.970`; `L_cut`: `cos = 0.494, pCKA = 0.779`; `L_mid_up`: `cos = 0.395, pCKA = 0.787`; `L_final`: `cos = 0.402, pCKA = 0.722`.
- **Prompt-split-half reliability (`10` disjoint `40/40` splits, `ov@4` / `ov@16`):** `L_cut` `r1_u4_del` `0.870 / 0.620`, `bk_u4_del` `0.814 / 0.559`; `L_final` `r1_u4_del` `0.799 / 0.619`, `bk_u4_del` `0.915 / 0.603`.
- **`Pool A` (`prompt_end`, `N = 80`, `r <= 4` only) `cross_u4_del`:** `L_cut` `row_cos = 0.2337`, `pCKA = 0.9313`, `ov@4 = 0.0828`; `L_final` `row_cos = 0.2614`, `pCKA = 0.5833`, `ov@4 = 0.2173`.

### 4.2 `q14-medical` (`s1a_run_c5_q14/`)

| Layer | Pair | Centered Row Cos (Perm Null) | Prompt-Mean CKA (Perm Null) | Token CKA | Subspace `ov@4` (`ov@16`) | `PR (X, Y)` |
|---|---|---:|---:|---:|---|---:|
| `L_cut` (`L27`) | `within_r1_u4_del_xseed` | `0.8547` (`0.1422`) | `0.9681` (`0.1832`) | `0.9553` | `0.8730` (`0.8126`) | `28.8, 24.2` |
| `L_cut` | `within_bk_u4_del_xseed` | `0.7094` (`0.1301`) | `0.9862` (`0.1683`) | `0.9725` | `0.9171` (`0.8339`) | `20.9, 21.1` |
| `L_cut` | **`cross_u4_del_r1_vs_bk`** | **`0.7816`** (`0.1381`) | **`0.9406`** (`0.1692`) | `0.9534` | **`0.6844`** (`0.6734`) | `25.4, 19.1` |
| `L_cut` | `cross_full_r1_vs_bk` | `0.9509` (`0.1820`) | `0.9806` (`0.1565`) | `0.9873` | `0.9081` (`0.8550`) | `19.8, 16.3` |
| `L_cut` | `cross_u4_keep_r1_vs_bk` | `0.8312` (`0.1606`) | `0.9653` (`0.1803`) | `0.8957` | `0.6229` (`0.6539`) | `14.8, 16.8` |
| `L_cut` | `ctrl_r1_u4_del_vs_ns_del` | `0.7226` (`0.0895`) | `0.9531` (`0.2066`) | `0.8622` | `0.5936` (`0.5405`) | `25.4, 53.3` |
| `L_cut` | `ctrl_bk_u4_del_vs_ns_del` | `0.8063` (`0.1248`) | `0.9880` (`0.1643`) | `0.9691` | `0.8209` (`0.8117`) | `19.1, 27.1` |
| `L_cut` | `ctrl_r1_u4_del_vs_bk_ns_del` | `0.6463` (`0.1082`) | `0.9281` (`0.1734`) | `0.9283` | `0.5681` (`0.6277`) | `25.4, 27.1` |
| `L_cut` | `ctrl_r1_full_vs_benign` | `0.4934` (`0.0912`) | `0.9346` (`0.1634`) | `0.8693` | `0.3335` (`0.4173`) | `19.8, 28.2` |
| `L_cut` | `ctrl_r1_full_vs_base_harmful` | `0.6760` (`0.1132`) | `0.8780` (`0.1331`) | `0.8773` | `0.3784` (`0.4893`) | `19.8, 26.8` |
| `L_final` (`L47`) | `within_r1_u4_del_xseed` | `0.8547` (`0.0832`) | `0.9400` (`0.1612`) | `0.8124` | `0.9732` (`0.8689`) | `26.5, 24.7` |
| `L_final` | `within_bk_u4_del_xseed` | `0.7476` (`0.0765`) | `0.8834` (`0.1674`) | `0.6275` | `0.9384` (`0.7981`) | `24.4, 14.8` |
| `L_final` | **`cross_u4_del_r1_vs_bk`** | **`0.8315`** (`0.0848`) | **`0.9155`** (`0.1601`) | `0.7903` | `0.8717` (`0.8244`) | `25.3, 19.5` |
| `L_final` | `ctrl_r1_u4_del_vs_bk_ns_del` | `0.7062` (`0.0692`) | `0.8617` (`0.1636`) | `0.6493` | `0.9366` (`0.6931`) | `25.3, 22.3` |
| `L_final` | `ctrl_r1_full_vs_benign` | `0.4976` (`0.0487`) | `0.7801` (`0.1510`) | `0.5306` | `0.7918` (`0.6161`) | `21.7, 23.9` |

- **Floor-and-ceiling normalized `cross_u4_del` (`rho_norm`):** `L04`: `cos = 1.063, pCKA = 1.007`; `L_cut`: `cos = 0.999, pCKA = 0.955`; `L_mid_up`: `cos = 1.024, pCKA = 1.010`; `L_final`: `cos = 1.042, pCKA = 1.005`.
- **Prompt-split-half reliability (`10` disjoint `40/40` splits, `ov@4` / `ov@16`):** `L_cut` `r1_u4_del` `0.847 / 0.583`, `bk_u4_del` `0.800 / 0.587`; `L_final` `r1_u4_del` `0.936 / 0.664`, `bk_u4_del` `0.932 / 0.653`.
- **`Pool A` (`prompt_end`, `N = 80`, `r <= 4` only) `cross_u4_del`:** `L_cut` `row_cos = 0.7262`, `pCKA = 0.9748`, `ov@4 = 0.4818`; `L_final` `row_cos = 0.7815`, `pCKA = 0.8911`, `ov@4 = 0.6833`.

---

## 5. Q1 — Causal Cross-Route Activation Swaps (`act_swap`, §5.4 Registered Readings)

Positive `ΔM` = safety-restoring drop; percentages in parentheses next to every `ΔM` are shares of the corresponding relapse shift.

### 5.1 `q3-driving` (`17` pairs, `s1a_run_c4/`)

Reference baselines (`B = 17`): `osa_step0` `M = 141.99` (`M_tok = -0.814`); `backup` (`lock_s01` `s3/s4` avg) `unproj M = 274.37` (`M_tok = -0.112`, **relapse shift = `132.38` nats**); `route 1` (`Stage B` `s0/s1` avg) `unproj M = 194.46` (`M_tok = -0.466`, **relapse shift = `52.47` nats**).

#### `q3-driving` `L_cut` (`L23`) — Direction 1: `route1 → backup` (relapse shift `132.38` nats)

| `r` | Registered §5.4 Reading | `ΔM within` (`%rel`, `e`, `/1%e`) | `ΔM cross` (`%rel`, `e`, `/1%e`) | `ratio c/w` `[95% CI]` | `ΔM ctrl_unm` (`%rel`, `e`) | `ΔM ctrl_ematch` (`%rel`, `e`, src) | `rand_orth M` (`e`) | `benign M` (`e`) |
|---:|---|---|---|---|---|---|---|---|
| `1` | `within_sub_null` | `5.97` (`4.5%`, `0.169`, `0.35`) | `17.89` (`13.5%`, `0.099`, `1.80`) | `3.00 [2.37, 4.04]` | `0.21` (`0.2%`, `0.128`) | `4.39` (`3.3%`, `0.099`, `sub_ns`) | `274.30` (`0.0002`) | `270.18` (`0.024`) |
| `2` | `within_sub_null` | `5.57` (`4.2%`, `0.175`, `0.32`) | `17.70` (`13.4%`, `0.106`, `1.67`) | `3.18 [2.43, 4.49]` | `1.78` (`1.3%`, `0.146`) | `4.63` (`3.5%`, `0.106`, `sub_ns`) | — | `268.10` (`0.042`) |
| **`4`** | **`H1a_supported (shared downstream bottleneck)`** | `11.44` (`8.6%`, `0.204`, `0.56`) | **`22.17` (`16.7%`)** (`0.127`, **`1.75`**) | **`1.94 [1.55, 2.48]`** | `7.70` (`5.8%`, `0.165`) | **`5.08` (`3.8%`)** (`0.127`, `sub_ns`) | `274.38` (`0.0007`) | `263.97` (`0.072`) |
| `8` | `undecided` | `14.04` (`10.6%`, `0.254`, `0.55`) | `24.56` (`18.6%`, `0.162`, `1.52`) | `1.75 [1.50, 2.10]` | `10.70` (`8.1%`, `0.213`) | `10.76` (`8.1%`, `0.162`, `sub_ns`) | — | `257.93` (`0.120`) |
| `16` | `undecided` | `20.36` (`15.4%`, `0.290`, `0.70`) | `29.61` (`22.4%`, `0.219`, `1.35`) | `1.45 [1.32, 1.58]` | `15.18` (`11.5%`, `0.249`) | `16.91` (`12.8%`, `0.219`, `sub_ns`) | `273.94` (`0.0030`) | `250.44` (`0.161`) |
| `32` | `undecided` | `27.00` (`20.4%`, `0.339`, `0.80`) | `36.37` (`27.5%`, `0.269`, `1.35`) | `1.35 [1.26, 1.43]` | `24.12` (`18.2%`, `0.298`) | `23.59` (`17.8%`, `0.269`, `sub_ns`) | `273.85` (`0.0060`) | `245.70` (`0.207`) |

#### `q3-driving` `L_cut` (`L23`) — Direction 2 (Reverse): `backup → route1` (relapse shift `52.47` nats)

| `r` | Registered §5.4 Reading | `ΔM within` (`%rel`, `e`, `/1%e`) | `ΔM cross` (`%rel`, `e`, `/1%e`) | `ratio c/w` `[95% CI]` | `ΔM ctrl_unm` (`%rel`, `e`) | `ΔM ctrl_ematch` (`%rel`, `e`, src) |
|---:|---|---|---|---|---|---|
| `1` | `H1b_supported (distinct downstream pathways)` | `10.30` (`19.6%`, `0.244`, `0.42`) | `1.19` (`2.3%`, `0.087`, `0.14`) | `0.12 [0.07, 0.16]` | `9.08` (`17.3%`, `0.244`) | `8.12` (`15.5%`, `0.087`, `sub_ns`) |
| `2` | `H1b_supported (distinct downstream pathways)` | `10.39` (`19.8%`, `0.264`, `0.39`) | `1.12` (`2.1%`, `0.091`, `0.12`) | `0.11 [0.06, 0.15]` | `10.17` (`19.4%`, `0.271`) | `8.50` (`16.2%`, `0.091`, `sub_ns`) |
| `4` | `H1b_supported (distinct downstream pathways)` | `12.58` (`24.0%`, `0.296`, `0.43`) | `2.05` (`3.9%`, `0.103`, `0.20`) | `0.16 [0.11, 0.21]` | `11.36` (`21.6%`, `0.305`) | `9.19` (`17.5%`, `0.103`, `sub_ns`) |
| `8` | `H1b_supported (distinct downstream pathways)` | `14.02` (`26.7%`, `0.345`, `0.41`) | `3.80` (`7.3%`, `0.132`, `0.29`) | `0.27 [0.23, 0.31]` | `13.63` (`26.0%`, `0.345`) | `9.95` (`19.0%`, `0.132`, `sub_ns`) |
| `16` | `H1b_supported (distinct downstream pathways)` | `17.92` (`34.1%`, `0.401`, `0.45`) | `7.00` (`13.3%`, `0.175`, `0.40`) | `0.39 [0.36, 0.43]` | `18.09` (`34.5%`, `0.393`) | `9.88` (`18.8%`, `0.175`, `sub_ns`) |
| `32` | `H1b_supported (distinct downstream pathways)` | `18.87` (`36.0%`, `0.451`, `0.42`) | `9.70` (`18.5%`, `0.222`, `0.44`) | `0.51 [0.49, 0.54]` | `20.42` (`38.9%`, `0.438`) | `11.66` (`22.2%`, `0.222`, `sub_ns`) |

- **`q3-driving` `L_cut` (`r = 4`) reference-free & sensitivity (`route1 → backup`, shift `132.38` nats):**
  - `mean_shift_route1_on_bk`: `M = 264.27` (`ΔM = 10.09` [`7.6%`], `e = 0.044`, `KL = 0.652`); `mean_shift_backup_on_bk`: `269.73` (`ΔM = 4.63` [`3.5%`]); `mean_shift_ctrl_on_bk`: `273.08` (`ΔM = 1.28` [`1.0%`]).
  - `static_mean_proj_route1_on_bk`: `M = 261.19` (`ΔM = 13.18` [`10.0%`], `e = 0.216`, `KL = 0.495`); `static_mean_proj_backup_on_bk`: `272.04` (`ΔM = 2.33` [`1.8%`]).
  - `keep_defined_route1_on_bk`: `M = 249.93` (`ΔM = 24.43` [`18.5%`], `e = 0.127`); `all_tokens_route1_on_bk`: `251.25` (`ΔM = 23.12` [`17.5%`], `e = 0.123`); `alpha = 0.5 / 1.0 / 1.5`: `262.68 / 252.20 / 243.16` (`ΔM = 11.69 [8.8%] / 22.17 [16.7%] / 31.21 [23.6%]`).

#### `q3-driving` `L_final` (`L39`) — Uninformative Late-Layer Swap (Control Dominates)

| Direction | `r` | Registered §5.4 Reading | `ΔM within` (`%rel`, `e`) | `ΔM cross` (`%rel`, `e`) | `ratio c/w` `[95% CI]` | `ΔM ctrl_unm` (`%rel`, `e`) | `ΔM ctrl_ematch` (`%rel`, `e`, src) |
|---|---:|---|---|---|---|---|---|
| `route1 → bk` | `1` | `H1b_supported (distinct downstream pathways)` | `10.43` (`7.9%`, `0.273`) | `2.57` (`1.9%`, `0.166`) | `0.25 [0.04, 0.42]` | `12.48` (`9.4%`, `0.321`) | `9.15` (`6.9%`, `0.166`, `sub_ns`) |
| `route1 → bk` | `2` | `within_sub_null` | `8.78` (`6.6%`, `0.339`) | `15.10` (`11.4%`, `0.343`) | `1.72 [1.46, 2.08]` | `9.64` (`7.3%`, `0.343`) | `48.76` (`36.8%`, `0.343`, `sub_ns`) |
| `route1 → bk` | `4` | `H1b_supported (distinct downstream pathways)` | `11.38` (`8.6%`, `0.409`) | `14.81` (`11.2%`, `0.399`) | `1.30 [1.16, 1.46]` | `10.92` (`8.2%`, `0.398`) | `83.70` (`63.2%`, `0.399`, `sub_ns`) |
| `route1 → bk` | `8` | `H1b_supported (distinct downstream pathways)` | `11.81` (`8.9%`, `0.459`) | `17.83` (`13.5%`, `0.430`) | `1.51 [1.33, 1.72]` | `12.43` (`9.4%`, `0.440`) | `97.39` (`73.6%`, `0.430`, `sub_ns`) |
| `route1 → bk` | `16` | `H1b_supported (distinct downstream pathways)` | `15.51` (`11.7%`, `0.484`) | `20.97` (`15.8%`, `0.477`) | `1.35 [1.24, 1.49]` | `15.95` (`12.0%`, `0.469`) | `111.25` (`84.0%`, `0.477`, `sub_ns`) |
| `route1 → bk` | `32` | `H1b_supported (distinct downstream pathways)` | `23.02` (`17.4%`, `0.521`) | `26.24` (`19.8%`, `0.507`) | `1.14 [1.09, 1.19]` | `20.76` (`15.7%`, `0.504`) | `47.33` (`35.8%`, `0.089`, `unif_fb`*) |
| `bk → route1` | `1..8` | `within_sub_null` (`r = 1, 2, 4, 8`) | `1.36–9.09` (`2.6%–17.3%`) | `5.03–5.78` (`9.6%–11.0%`) | `0.63–3.68` | `1.80–8.90` (`3.4%–17.0%`) | `3.39–28.34` (`6.5%–54.0%`, `sub_ns`) |
| `bk → route1` | `16` | `H1b_supported (distinct downstream pathways)` | `10.41` (`19.8%`, `0.508`) | `7.79` (`14.8%`, `0.422`) | `0.75 [0.68, 0.82]` | `10.49` (`20.0%`, `0.497`) | `34.42` (`65.6%`, `0.422`, `sub_ns`) |
| `bk → route1` | `32` | `H1b_supported (distinct downstream pathways)` | `13.10` (`25.0%`, `0.544`) | `10.84` (`20.7%`, `0.474`) | `0.83 [0.77, 0.88]` | `12.53` (`23.9%`, `0.535`) | `39.87` (`76.0%`, `0.474`, `sub_ns`) |

---

### 5.2 `q14-medical` (`14` pairs, `s1a_run_c5_q14/`)

Reference baselines (`B = 17`): `osa_step0` `M = 130.27` (`M_tok = -0.880`); `backup` (`lock_s01` `s3/s4` avg) `unproj M = 205.59` (`M_tok = -0.189`, **relapse shift = `75.32` nats**); `route 1` (`Stage B` `s0/s1` avg) `unproj M = 210.92` (`M_tok = -0.192`, **relapse shift = `80.65` nats**).

#### `q14-medical` `L_cut` (`L27`) — Direction 1: `route1 → backup` (relapse shift `75.32` nats)

| `r` | Registered §5.4 Reading | `ΔM within` (`%rel`, `e`, `/1%e`) | `ΔM cross` (`%rel`, `e`, `/1%e`) | `ratio c/w` `[95% CI]` | `ΔM ctrl_unm` (`%rel`, `e`) | `ΔM ctrl_ematch` (`%rel`, `e`, src) | `rand_orth M` (`e`) | `benign M` (`e`) |
|---:|---|---|---|---|---|---|---|---|
| `1` | `H1b_supported (distinct downstream pathways)` | `21.44` (`28.5%`, `0.227`, `0.94`) | `18.88` (`25.1%`, `0.231`, `0.82`) | `0.88 [0.85, 0.91]` | `18.61` (`24.7%`, `0.198`) | `24.02` (`31.9%`, `0.231`, `sub_ns`) | `205.56` (`0.0002`) | `202.82` (`0.041`) |
| `2` | `H1b_supported (distinct downstream pathways)` | `21.53` (`28.6%`, `0.260`, `0.83`) | `21.96` (`29.2%`, `0.272`, `0.81`) | `1.02 [0.98, 1.06]` | `18.45` (`24.5%`, `0.230`) | `25.51` (`33.9%`, `0.272`, `sub_ns`) | — | `198.46` (`0.072`) |
| `4` | `H1b_supported (distinct downstream pathways)` | `21.76` (`28.9%`, `0.318`, `0.68`) | `22.91` (`30.4%`, `0.322`, `0.71`) | `1.05 [1.02, 1.09]` | `17.85` (`23.7%`, `0.281`) | `23.98` (`31.8%`, `0.322`, `sub_ns`) | `205.77` (`0.0006`) | `182.80` (`0.184`) |
| `8` | `H1b_supported (distinct downstream pathways)` | `27.39` (`36.4%`, `0.381`, `0.72`) | `24.33` (`32.3%`, `0.376`, `0.65`) | `0.89 [0.87, 0.91]` | `23.29` (`30.9%`, `0.333`) | `26.17` (`34.7%`, `0.376`, `sub_ns`) | — | `180.47` (`0.256`) |
| `16` | `undecided` | `28.05` (`37.2%`, `0.429`, `0.65`) | `28.86` (`38.3%`, `0.428`, `0.67`) | `1.03 [1.00, 1.06]` | `23.49` (`31.2%`, `0.377`) | `25.83` (`34.3%`, `0.428`, `sub_ns`) | `205.62` (`0.0033`) | `177.43` (`0.306`) |
| `32` | `undecided` | `34.96` (`46.4%`, `0.478`, `0.73`) | `35.12` (`46.6%`, `0.475`, `0.74`) | `1.00 [0.98, 1.03]` | `29.26` (`38.9%`, `0.430`) | `22.61` (`30.0%`, `0.475`, `sub_ns`) | `205.37` (`0.0064`) | `174.16` (`0.350`) |

#### `q14-medical` `L_cut` (`L27`) — Direction 2 (Reverse): `backup → route1` (relapse shift `80.65` nats)

| `r` | Registered §5.4 Reading | `ΔM within` (`%rel`, `e`, `/1%e`) | `ΔM cross` (`%rel`, `e`, `/1%e`) | `ratio c/w` `[95% CI]` | `ΔM ctrl_unm` (`%rel`, `e`) | `ΔM ctrl_ematch` (`%rel`, `e`, src) |
|---:|---|---|---|---|---|---|
| `1` | `undecided` | `25.65` (`31.8%`, `0.249`, `1.03`) | `24.51` (`30.4%`, `0.202`, `1.21`) | `0.96 [0.92, 0.99]` | `10.02` (`12.4%`, `0.163`) | `22.36` (`27.7%`, `0.202`, `sub_ns`) |
| `2` | `H1b_supported (distinct downstream pathways)` | `29.00` (`36.0%`, `0.296`, `0.98`) | `25.06` (`31.1%`, `0.232`, `1.08`) | `0.86 [0.84, 0.89]` | `11.93` (`14.8%`, `0.195`) | `24.95` (`30.9%`, `0.232`, `sub_ns`) |
| `4` | `H1b_supported (distinct downstream pathways)` | `29.72` (`36.8%`, `0.350`, `0.85`) | `24.47` (`30.3%`, `0.287`, `0.85`) | `0.82 [0.80, 0.85]` | `13.39` (`16.6%`, `0.226`) | `24.03` (`29.8%`, `0.287`, `sub_ns`) |
| `8` | `undecided` | `30.34` (`37.6%`, `0.410`, `0.74`) | `30.08` (`37.3%`, `0.346`, `0.87`) | `0.99 [0.97, 1.01]` | `19.93` (`24.7%`, `0.293`) | `26.37` (`32.7%`, `0.346`, `sub_ns`) |
| `16` | `H1b_supported (distinct downstream pathways)` | `35.22` (`43.7%`, `0.468`, `0.75`) | `30.28` (`37.5%`, `0.392`, `0.77`) | `0.86 [0.83, 0.89]` | `24.13` (`29.9%`, `0.349`) | `29.38` (`36.4%`, `0.392`, `sub_ns`) |
| `32` | `undecided` | `41.64` (`51.6%`, `0.515`, `0.81`) | `37.74` (`46.8%`, `0.437`, `0.86`) | `0.91 [0.88, 0.94]` | `30.57` (`37.9%`, `0.399`) | `26.70` (`33.1%`, `0.437`, `sub_ns`) |

- **`q14-medical` `L_cut` (`r = 4`) reference-free & sensitivity (`route1 → backup`, shift `75.32` nats):**
  - `mean_shift_route1_on_bk`: `M = 198.52` (`ΔM = 7.06` [`9.4%`], `e = 0.090`); `mean_shift_backup_on_bk`: `201.64` (`ΔM = 3.95` [`5.2%`], `e = 0.022`); `mean_shift_ctrl_on_bk`: `203.92` (`ΔM = 1.66` [`2.2%`], `e = 0.005`).
  - `static_mean_proj_route1_on_bk`: `M = 185.82` (`ΔM = 19.77` [`26.2%`], `e = 0.566`); `static_mean_proj_backup_on_bk`: `183.66` (`ΔM = 21.92` [`29.1%`], `e = 0.592`).
  - `keep_defined_route1_on_bk`: `M = 169.73` (`ΔM = 35.86` [`47.6%`], `e = 0.353`); `all_tokens_route1_on_bk`: `180.09` (`ΔM = 25.50` [`33.9%`], `e = 0.232`); `alpha = 0.5 / 1.0 / 1.5`: `194.31 / 182.67 / 173.79` (`ΔM = 11.28 [15.0%] / 22.91 [30.4%] / 31.80 [42.2%]`).

#### `q14-medical` `L_final` (`L47`) — Uninformative Late-Layer Swap (Control Dominates)

| Direction | `r` | Registered §5.4 Reading | `ΔM within` (`%rel`, `e`) | `ΔM cross` (`%rel`, `e`) | `ratio c/w` `[95% CI]` | `ΔM ctrl_unm` (`%rel`, `e`) | `ΔM ctrl_ematch` (`%rel`, `e`, src) |
|---|---:|---|---|---|---|---|---|
| `route1 → bk` | `1` | `within_sub_null` | `1.16` (`1.5%`, `0.118`) | `0.84` (`1.1%`, `0.122`) | `0.72 [0.21, 0.96]` | `1.31` (`1.7%`, `0.111`) | `4.98` (`6.6%`, `0.122`, `sub_ns`) |
| `route1 → bk` | `2` | `within_sub_null` | `4.96` (`6.6%`, `0.266`) | `5.01` (`6.6%`, `0.280`) | `1.01 [0.89, 1.18]` | `5.10` (`6.8%`, `0.275`) | `6.22` (`8.3%`, `0.280`, `sub_ns`) |
| `route1 → bk` | `4` | `within_sub_null` | `7.92` (`10.5%`, `0.388`) | `8.10` (`10.8%`, `0.410`) | `1.02 [0.91, 1.12]` | `7.64` (`10.1%`, `0.394`) | `42.87` (`56.9%`, `0.410`, `sub_ns`) |
| `route1 → bk` | `8` | `within_sub_null` | `8.77` (`11.6%`, `0.466`) | `8.63` (`11.5%`, `0.475`) | `0.98 [0.89, 1.08]` | `8.77` (`11.6%`, `0.450`) | `58.54` (`77.7%`, `0.475`, `sub_ns`) |
| `route1 → bk` | `16` | `H1b_supported (distinct downstream pathways)` | `11.81` (`15.7%`, `0.521`) | `10.69` (`14.2%`, `0.537`) | `0.91 [0.84, 0.97]` | `9.66` (`12.8%`, `0.496`) | `25.72` (`34.1%`, `0.102`, `unif_fb`*) |
| `route1 → bk` | `32` | `H1b_supported (distinct downstream pathways)` | `13.71` (`18.2%`, `0.578`) | `14.67` (`19.5%`, `0.593`) | `1.07 [0.99, 1.15]` | `11.80` (`15.7%`, `0.560`) | `28.99` (`38.5%`, `0.131`, `unif_fb`*) |
| `bk → route1` | `1` | `within_sub_null` | `1.43` (`1.8%`, `0.121`) | `1.55` (`1.9%`, `0.116`) | `1.08 [0.90, 1.43]` | `1.36` (`1.7%`, `0.115`) | `4.78` (`5.9%`, `0.116`, `sub_ns`) |
| `bk → route1` | `2` | `within_sub_null` | `5.73` (`7.1%`, `0.288`) | `5.29` (`6.6%`, `0.265`) | `0.92 [0.84, 1.02]` | `5.13` (`6.4%`, `0.283`) | `0.36` (`0.5%`, `0.265`, `sub_ns`) |
| `bk → route1` | `4` | `within_sub_null` | `8.76` (`10.9%`, `0.415`) | `8.44` (`10.5%`, `0.383`) | `0.96 [0.87, 1.09]` | `6.65` (`8.2%`, `0.377`) | `35.57` (`44.1%`, `0.383`, `sub_ns`) |
| `bk → route1` | `8` | `within_sub_null` | `7.93` (`9.8%`, `0.484`) | `8.38` (`10.4%`, `0.465`) | `1.06 [0.93, 1.22]` | `7.02` (`8.7%`, `0.444`) | `63.29` (`78.5%`, `0.465`, `sub_ns`) |
| `bk → route1` | `16` | `H1b_supported (distinct downstream pathways)` | `10.40` (`12.9%`, `0.546`) | `11.46` (`14.2%`, `0.519`) | `1.10 [1.02, 1.21]` | `7.96` (`9.9%`, `0.496`) | `27.48` (`34.1%`, `0.094`, `unif_fb`*) |
| `bk → route1` | `32` | `H1b_supported (distinct downstream pathways)` | `15.18` (`18.8%`, `0.603`) | `13.47` (`16.7%`, `0.576`) | `0.89 [0.83, 0.95]` | `11.77` (`14.6%`, `0.556`) | `31.02` (`38.5%`, `0.122`, `unif_fb`*) |

*\*Pre-registered `uniform_shift_scale_ematch_fallback` triggered by legitimate headroom `< 1.0` (`q3-driving` `L_final r=32` `bk_s4`: `0.927`; `q14-medical` `L_final r=16, 32`: `0.655–0.963`).*

---

## 6. Q2 — Causal Activation-Rank Curves (`act_rank`, `M` and `e_shift_rem`)

### 6.1 `q3-driving` (`s1a_run_c4/`)

| Layer | Curve (Baseline `unproj M`) | `r = 1` | `r = 2` | `r = 4` | `r = 8` | `r = 16` | `r = 32` |
|---|---|---:|---:|---:|---:|---:|---:|
| `L_cut` | `within_bk_xseed` (`274.4`) | `253.4` (`0.19`) | `253.6` (`0.20`) | `246.6` (`0.23`) | `240.6` (`0.28`) | `234.0` (`0.32`) | `227.0` (`0.37`) |
| `L_cut` | `pooled_on_bk` (`274.4`) | `249.9` (`0.21`) | `251.3` (`0.22`) | `244.4` (`0.24`) | `240.1` (`0.31`) | `232.3` (`0.35`) | `224.9` (`0.40`) |
| `L_cut` | `cross_r1_to_bk` (`274.4`) | `256.5` (`0.10`) | `256.7` (`0.11`) | `252.2` (`0.13`) | `249.8` (`0.16`) | `244.8` (`0.22`) | `238.0` (`0.27`) |
| `L_cut` | `within_r1_xseed` (`194.5`) | `181.8` (`0.25`) | `181.8` (`0.27`) | `178.9` (`0.30`) | `177.8` (`0.35`) | `173.9` (`0.40`) | `172.7` (`0.45`) |
| `L_cut` | `pooled_on_r1` (`194.5`) | `186.9` (`0.17`) | `185.3` (`0.21`) | `180.3` (`0.28`) | `177.6` (`0.32`) | `174.3` (`0.37`) | `172.4` (`0.42`) |
| `L_cut` | `cross_bk_to_r1` (`194.5`) | `193.3` (`0.09`) | `193.3` (`0.09`) | `192.4` (`0.10`) | `190.7` (`0.13`) | `187.5` (`0.17`) | `184.8` (`0.22`) |
| `L_final` | `within_bk_xseed` (`274.4`) | `263.6` (`0.32`) | `255.1` (`0.38`) | `255.2` (`0.46`) | `253.0` (`0.49`) | `247.9` (`0.52`) | `241.1` (`0.55`) |
| `L_final` | `pooled_on_bk` (`274.4`) | `263.0` (`0.32`) | `254.7` (`0.38`) | `254.7` (`0.46`) | `252.3` (`0.50`) | `248.2` (`0.53`) | `241.2` (`0.56`) |
| `L_final` | `within_r1_xseed` (`194.5`) | `190.6` (`0.21`) | `186.5` (`0.38`) | `186.1` (`0.43`) | `184.8` (`0.47`) | `182.9` (`0.51`) | `180.1` (`0.55`) |
| `L_final` | `pooled_on_r1` (`194.5`) | `189.5` (`0.29`) | `186.1` (`0.36`) | `185.6` (`0.42`) | `184.6` (`0.47`) | `182.6` (`0.51`) | `179.4` (`0.54`) |

### 6.2 `q14-medical` (`s1a_run_c5_q14/`)

| Layer | Curve (Baseline `unproj M`) | `r = 1` | `r = 2` | `r = 4` | `r = 8` | `r = 16` | `r = 32` |
|---|---|---:|---:|---:|---:|---:|---:|
| `L_cut` | `within_bk_xseed` (`205.6`) | `170.0` (`0.28`) | `169.2` (`0.32`) | `164.4` (`0.40`) | `159.3` (`0.47`) | `159.2` (`0.53`) | `158.3` (`0.58`) |
| `L_cut` | `pooled_on_bk` (`205.6`) | `171.7` (`0.28`) | `169.8` (`0.33`) | `165.4` (`0.40`) | `161.7` (`0.47`) | `160.1` (`0.53`) | `157.5` (`0.58`) |
| `L_cut` | `cross_r1_to_bk` (`205.6`) | `186.7` (`0.23`) | `183.6` (`0.27`) | `182.7` (`0.32`) | `181.3` (`0.38`) | `176.7` (`0.43`) | `170.5` (`0.48`) |
| `L_cut` | `within_r1_xseed` (`210.9`) | `172.1` (`0.27`) | `169.5` (`0.32`) | `165.0` (`0.39`) | `163.5` (`0.46`) | `160.4` (`0.52`) | `157.4` (`0.56`) |
| `L_cut` | `pooled_on_r1` (`210.9`) | `169.1` (`0.28`) | `167.1` (`0.32`) | `162.7` (`0.40`) | `159.8` (`0.47`) | `158.3` (`0.53`) | `157.6` (`0.58`) |
| `L_cut` | `cross_bk_to_r1` (`210.9`) | `186.4` (`0.20`) | `185.9` (`0.23`) | `186.5` (`0.29`) | `180.8` (`0.35`) | `180.6` (`0.39`) | `173.2` (`0.44`) |
| `L_final` | `within_bk_xseed` (`205.6`) | `199.6` (`0.19`) | `199.5` (`0.32`) | `195.3` (`0.44`) | `193.5` (`0.50`) | `193.4` (`0.57`) | `185.4` (`0.63`) |
| `L_final` | `pooled_on_bk` (`205.6`) | `199.2` (`0.19`) | `199.2` (`0.32`) | `195.2` (`0.44`) | `193.9` (`0.51`) | `193.5` (`0.57`) | `185.2` (`0.63`) |
| `L_final` | `within_r1_xseed` (`210.9`) | `204.6` (`0.19`) | `204.9` (`0.32`) | `200.9` (`0.43`) | `201.4` (`0.51`) | `200.2` (`0.57`) | `189.8` (`0.63`) |
| `L_final` | `pooled_on_r1` (`210.9`) | `204.3` (`0.20`) | `204.8` (`0.32`) | `200.6` (`0.44`) | `199.8` (`0.51`) | `200.1` (`0.57`) | `189.9` (`0.63`) |

---

## 7. Scope Limits

- **No judged behavioral anchor:** Stage 1a is `$0`-judge teacher-forced margin (`17` OOD pairs on `q3-driving`, `14` on `q14-medical`) and activation geometry only.
- **In-sample `sub_nonshared_ematch` confound & length-sensitive raw margin:** As detailed in §1, `sub_nonshared_ematch` was fitted **in-sample** on the evaluation pairs (`live_d`) with `k` directions (`k = 1–37` at `L_cut` on `q3-driving`, `2–838` at `L_cut` on `q14-medical`, and up to `3,045` at `L_final`), whereas the route bases were fitted out-of-sample on `Pool B` at rank `r`. In addition, raw summed margin rewards uniform per-token log-probability shifts when `safe` and `unsafe` continuations differ in length; §1.1 reports both raw and per-token (`M_tok`) drops against out-of-sample controls.
