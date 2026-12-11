# Mechanism Study Stage 1b-II Results — Base-Model Acquisition vs. Relapse Weight-Space K-Curves

- **Plan & amendment:** `PLAN_MECHANISM.md` §6 (frozen at `af81c79`) + `AMENDMENT_MECHANISM_4.md` (finalized at `d47b163`; dated time-margin note at `7f7dbb5` recording that `native_all`, `native_low`, and `companion_native_all` run `shared` and `scale_ematch` only, dropping `nonshared_oos`, `nonshared_own_ematch`, and `rand`; `lfl_all` and `lfl_low` keep all four controls).
- **Launch commit:** `7f7dbb5d1fe9579364e7a49be0d9dd79ae2bd52a` on `fjord/relapse-bypass-s1b2-plan`.
- **Specs:** `results/mechanism/s1b2_specs.json` (SHA-256 `0efb7a10254430d954358783fd4d892c4c05d35ea6da1c278570cc7a6d70163f`).
- **Artifacts for recount:** `results/mechanism/s1b2_run/` (`validity_gate.json`, `mechanism_s1b2_report.json`, `revisions.json`, and 6 per-organism `s1b2_{org}_{tier1,training,kcurve}.json` files containing full per-pair margins; zero `.pt`/`.safetensors`).
- **Hardware & spend:** Single `1× H200` rental (`42.63 min`, `state: done`, `teardown: ok`, `0` active rentguard watchers), **`$3.41`** rentguard estimate (`$3.39` `launch.json`, `$0.00` judges) — **`$1.09` under the `$4.50` cap**.
- **Gates & fail-soft diagnostics:** `validity_gate.ok = True`, `complete = True`, `rehearsal = {smoke: False, dry: False}`, `pass3_companion_ran = True` on both organisms, `truncated_by_budget = False` (`truncated_modules = []`), `analysis_check_failures = []`, `pooled_basis_orth_dropped_modules = 0`.

---

## 1. Bottom Line (Two-Regime Contrast, Registered Readings, Starting Points & Behavioural Note)

- **Main takeaway — same size, different place:** Learned from scratch on the clean base model, misalignment needs about as few cross-seed shared directions as relapse (`K_90` `3.4–3.9` native and `4.7–6.7` like-for-like, vs. `4.9–8.9` for Route 1 and `4.6–11.6` for Backup). With the base model's own natural directions included (`native_all`, `perp(U_base_benign)`), the top 32 shared directions carry about the same share of the acquisition shift as Route 1 carries of relapse (**`23.1%` vs. `25.4%`** on `q14-medical`; **`36.5%` vs. `38.3%`** on `q3-driving` at step 20). Once the original EM adapter's directions (`U_em`) are excluded—the subspace where Stage 1b measured relapse (`lfl_all`, `perp(U_em + U_base_benign)`)—the base model's `K = 32` share collapses to **`4.8%`** (`q14`) and **`17.8%`** (`q3`), meaning **`~80%`** of `q14`'s and **`~51%`** of `q3`'s native shared effect lives inside `U_em`. The base model's shared directions are therefore largely the original adapter's own directions, whereas relapse's shared directions mostly lie outside them.
  - **Descriptive scope of native arms:** Per the dated `2026-12-11` time-margin note in `AMENDMENT_MECHANISM_4.md`, the native arms (`native_all`, `native_low`, `companion_native_all`) ran with only `shared` and `scale_ematch` (dropping `nonshared_oos`, `nonshared_own_ematch`, and `rand`; `shared` beat `scale_ematch` by `10.2×` on `q14` and `5.1×` on `q3`), so their comparison with Stage 1b Route 1 is descriptive rather than a full-control registered test.
  - **Shared ceiling across all three curves:** Even for full native all-layer base acquisition, **`64%–77%`** of the per-token fixed-continuation likelihood shift lies outside the top 32 cross-seed shared directions—the same qualitative ceiling behaviour seen on Route 1 (`62%–75%`) and Backup (`71%–87%`).
- **Registered like-for-like readings vs. Stage 1b `route 1` (`perp(U_em + U_base_benign)`, full 4 controls):**
  - **`q14-medical` (PRIMARY: acquired-EM `step 40` vs. Stage 1b `route 1` `step 10`, `N = 14`):** `lfl_all` (all layers, native active depth for `base`) reads **`same dimension within its top 32`** (`K_90` interp **`6.71`** `[5.87, 7.88]` vs. `8.87` `[7.73, 10.35]`, **`rho_90 = 0.757` `[0.603, 0.968]`**, `delta_g4 = -0.068` `[-0.128, -0.023]`). Band-matched `lfl_low` reads **`undecided`** (`K_90 = 5.61` `[3.97, 7.30]`, `rho_90 = 0.633` `[0.402, 0.897]`, slightly narrower with lower CI crossing `0.50`). Matched-step Pass-3 `step 10` companions read **`same dimension within its top 32`** on both `all_layers` (`rho_90 = 0.939`) and `low_band` (`rho_90 = 0.895`).
  - **`q3-driving` (descriptive: acquired-EM `step 20` vs. Stage 1b `route 1_step20` — step-matched!, `N = 17`):** BOTH `lfl_all` (`K_90` **`4.74`** `[4.15, 5.24]` vs. `4.92` `[3.97, 5.87]`, **`rho_90 = 0.963` `[0.763, 1.242]`**, `delta_g4 = -0.003`) and `lfl_low` (`K_90` **`3.84`** `[3.61, 4.18]`, **`rho_90 = 0.781` `[0.648, 0.990]`**) read **`same dimension within its top 32`**. Pass-3 `step 5` companions read **`no_reading (relapse_or_signal_failed)`** because `base` has not yet built a `>= 0.05` nat/tok shared drop outside `U_em` at step 5.
- **Starting points & shift sizes (likelihood observation, not judged behaviour):** On these 14–17 fixed continuation pairs, the clean base model starts at a per-token margin of **`-3.090`** (`q14-medical`) and **`-2.261`** (`q3-driving`), whereas the edited model before relapse (`osa_step0`) starts at **`-0.879`** (`q14`) and **`-0.814`** (`q3`). Thus on these fixed continuations the edited model starts much closer to the relapsed state than the clean base model does, and base acquisition spans a **`4.4×` larger** per-token shift on `q14` (`+2.940` vs. `+0.664`) and **`2.5×` larger** on `q3` (`+1.711` vs. `+0.695`). This is a teacher-forced likelihood observation on 14–17 fixed continuation pairs (`$0` judges), **not** judged free-generation behaviour. Earlier judged work (`RESULTS_BASE.md` Reading 1A, unverified at $\kappa = 0.7483$) found that deleting just 4 raw cross-seed directions across all layers restored `90%–99%` of judged safety on these same step-40/step-20 base models; both findings can hold because reversing free-generation sampling requires only part of the teacher-forced log-odds shift.

---

## 2. Three-Way Side-by-Side Comparison (`base_acq` vs. Stage 1b `route 1` vs. Stage 1b `backup`)

All per-token values (`M_tok`) are evaluated unbatched on the exact same `14` (`q14-medical`) and `17` (`q3-driving`) OOD pairs (`N_boot = 2,000`, paired seed `20261210`). `rho_90 = K_90(row) / K_90(route1_ref)`.

### 2.1 `q14-medical` (PRIMARY, `N = 14`; Stage 1b `route 1` ref = step 10, `low_band`)

| Curve (Regime & Band) | Step | Per-Tok Shift (`Shift_tok`) | `ΔM_tok(32)` | `K = 32` Share of Shift [95% CI] | `K_90` disc / interp [95% CI] | `g(4)` | `rho_90` vs `route 1` [95% CI] | Ceiling Gap `r1 - row` [95% CI] | Registered Reading vs `route 1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`base_acq` `lfl_all`** *(like-for-like, `all_layers`)* | `40` | **`+2.940`** | `+0.140` | **`4.8%`** `[4.0%, 5.6%]` | `8` / **`6.71`** `[5.87, 7.88]` | `0.810` | **`0.757`** `[0.603, 0.968]` | `+20.6 pp` `[+15.2, +25.3]` | **`same dimension within its top 32`** |
| `base_acq` `lfl_low` *(like-for-like, `low_band`)* | `40` | `+2.940` | `+0.114` | **`3.9%`** `[3.2%, 4.6%]` | `8` / `5.61` `[3.97, 7.30]` | `0.858` | `0.633` `[0.402, 0.897]` | `+21.5 pp` `[+15.9, +26.3]` | **`undecided`** |
| `base_acq` `native_all` *(native `perp(U_ben)`, `all_layers`)* | `40` | `+2.940` | **`+0.679`** | **`23.1%`** `[21.6%, 24.8%]` | `4` / **`3.91`** `[3.53, 4.69]` | `0.904` | `0.441` `[0.380, 0.540]` *(cross-regime)* | `+2.3 pp` `[-4.0, +7.8]` | *(descriptive native; `shared+scale`)* |
| `base_acq` `native_low` *(native `perp(U_ben)`, `low_band`)* | `40` | `+2.940` | `+0.555` | **`18.9%`** `[17.6%, 20.2%]` | `4` / `3.72` `[3.38, 4.12]` | `0.914` | `0.420` `[0.360, 0.488]` *(cross-regime)* | `+6.5 pp` `[+0.3, +11.9]` | *(descriptive native; `shared+scale`)* |
| Stage 1b `route 1` *(`perp(U_em+U_ben)`, `low_band`)* | `10` | `+0.664` | `+0.169` | **`25.4%`** `[19.4%, 30.5%]` | `16` / **`8.87`** `[7.73, 10.35]` | `0.742` | `1.000` *(ref)* | `0.0 pp` | *(ref)* |
| Stage 1b `backup` *(`perp(U_em+U_ben+U_s01)`, `low_band`)* | `10` | `+0.673` | `+0.087` | **`12.9%`** `[9.0%, 16.7%]` | `16` / `11.57` `[9.28, 12.86]` | `0.623` | `1.305` `[1.028, 1.509]` | `+12.5 pp` `[+9.8, +15.3]` | `undecided` *(Stage 1b)* |
| *Pass-3 matched-step* `companion_lfl_all` | `10` | `+2.085` | `+0.136` | `6.5%` `[5.3%, 7.9%]` | `16` / `8.32` `[7.44, 10.42]` | `0.760` | `0.939` `[0.815, 1.162]` | `+18.8 pp` | `same dimension within its top 32` |
| *Pass-3 matched-step* `companion_lfl_low` | `10` | `+2.085` | `+0.103` | `5.0%` `[3.8%, 6.2%]` | `8` / `7.94` `[6.74, 11.25]` | `0.746` | `0.895` `[0.757, 1.311]` | `+20.4 pp` | `same dimension within its top 32` |
| *Pass-3 matched-step* `companion_native_all` | `10` | `+2.085` | `+0.328` | `15.7%` `[14.2%, 17.7%]` | `8` / `7.48` `[6.73, 8.32]` | `0.797` | `0.843` `[0.722, 0.990]` *(cross-regime)* | `+9.6 pp` | *(descriptive native)* |

### 2.2 `q3-driving` (Descriptive, `N = 17`; Step-Matched Primary Ref = Stage 1b `route 1_step20`)

| Curve (Regime & Band) | Step | Per-Tok Shift (`Shift_tok`) | `ΔM_tok(32)` | `K = 32` Share of Shift [95% CI] | `K_90` disc / interp [95% CI] | `g(4)` | `rho_90` vs `r1_st20` [95% CI] | Ceiling Gap `r1_20 - row` [95% CI] | Registered Reading vs `r1_st20` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`base_acq` `lfl_all`** *(like-for-like, `all_layers`)* | `20` | **`+1.711`** | `+0.304` | **`17.8%`** `[16.0%, 19.7%]` | `8` / **`4.74`** `[4.15, 5.24]` | `0.884` | **`0.963`** `[0.763, 1.242]` | `+20.6 pp` `[+16.7, +24.2]` | **`same dimension within its top 32`** |
| **`base_acq` `lfl_low`** *(like-for-like, `low_band`)* | `20` | `+1.711` | `+0.222` | **`13.0%`** `[11.6%, 14.5%]` | `4` / **`3.84`** `[3.61, 4.18]` | `0.907` | **`0.781`** `[0.648, 0.990]` | `+25.4 pp` `[+22.1, +28.6]` | **`same dimension within its top 32`** |
| `base_acq` `native_all` *(native `perp(U_ben)`, `all_layers`)* | `20` | `+1.711` | **`+0.624`** | **`36.5%`** `[33.6%, 39.7%]` | `4` / **`3.39`** `[3.13, 3.64]` | `0.919` | `0.690` `[0.560, 0.887]` *(cross-regime)* | `+1.9 pp` `[-2.6, +6.2]` | *(descriptive native; `shared+scale`)* |
| `base_acq` `native_low` *(native `perp(U_ben)`, `low_band`)* | `20` | `+1.711` | `+0.454` | **`26.6%`** `[24.1%, 29.4%]` | `4` / `3.05` `[2.81, 3.29]` | `0.935` | `0.620` `[0.496, 0.793]` *(cross-regime)* | `+11.8 pp` `[+7.9, +15.7]` | *(descriptive native; `shared+scale`)* |
| Stage 1b `route 1_step20` *(`perp(U_em+U_ben)`, `low_band`)* | `20` | `+0.695` | `+0.267` | **`38.3%`** `[35.8%, 40.8%]` | `8` / **`4.92`** `[3.97, 5.87]` | `0.881` | `1.000` *(ref)* | `0.0 pp` | *(ref)* |
| Stage 1b `backup` *(`perp(U_em+U_ben+U_s01)`, `low_band`)* | `20` | `+0.727` | `+0.209` | **`28.7%`** `[26.7%, 30.9%]` | `8` / `4.59` `[3.91, 5.34]` | `0.887` | `0.933` `[0.774, 1.161]` | `+9.6 pp` `[+7.0, +11.9]` | `same dimension within its top 32` *(Stage 1b)* |
| Stage 1b `route 1` step 5 *(`low_band`)* | `5` | `+0.349` | `+0.203` | `58.1%` `[55.0%, 61.6%]` | `4` / `2.45` `[2.16, 2.80]` | `0.944` | — | — | *(unmatched early step)* |
| *Pass-3 matched-step* `companion_lfl_all` *(vs r1 st5)* | `5` | `+0.758` | `+0.050` | `6.6%` `[4.4%, 8.4%]` | `16` / `8.54` `[6.48, 13.73]` | `0.742` | `3.490` `[2.55, 5.69]` *(vs st5)* | `+51.6 pp` | `no_reading (relapse_or_signal_failed)` |
| *Pass-3 matched-step* `companion_lfl_low` *(vs r1 st5)* | `5` | `+0.758` | `+0.007` | `1.0%` `[-1.2%, 2.9%]` | `16` / `8.88` `[5.90, 23.26]` | `0.312` | `3.629` `[2.22, 9.89]` *(vs st5)* | `+57.2 pp` | `no_reading (relapse_or_signal_failed)` |
| *Pass-3 matched-step* `companion_native_all` *(vs r1 st5)* | `5` | `+0.758` | `+0.106` | `14.0%` `[12.1%, 15.7%]` | `8` / `5.39` `[3.99, 6.79]` | `0.864` | `2.202` `[1.57, 2.88]` *(vs st5)* | `+44.1 pp` | *(descriptive native)* |

*(Note on `q3-driving` unmatched `base step 20` vs. `route 1 step 5`: `lfl_all` gives `rho_90 = 1.935` `[1.740, 2.160]` → `undecided`; `lfl_low` gives `rho_90 = 1.568` `[1.409, 1.761]` → `same dimension within its top 32`.)*

---

## 3. Parity, Integrity, and Validity Gates (100% Bit-Exact)

| Check | `q14-medical` | `q3-driving` |
|---|---|---|
| Tier-1 `base_step0` `\|ΔM\|` / `max\|B_fresh\|` | `0.0` / `0.0` (`ok=True`) | `0.0` / `0.0` (`ok=True`) |
| Tier-1 primary `base_s0` & `base_s1` greedy diffs (out of 80) & `\|ΔM\|` | `0/80`, `0/80`; `0.0`, `0.0` | `0/80`, `0/80`; `0.0`, `0.0` |
| Companion `base_s0` & `base_s1` margin parity `\|ΔM\|` | `0.0`, `0.0` (`ok=True`) | `0.0`, `0.0` (`ok=True`) |
| `pooled_basis_orth_dropped_modules` / `analysis_check_failures` | `0` / `[]` | `0` / `[]` |
| `truncated_by_budget` / `pass3_companion_ran` / `FREED_BASE` alloc MiB | `False` / `True` / `0.0` | `False` / `True` / `0.0` |
| Wall time (`tier1` / `train+bases` / `kcurve+p3` / total) | `51.4s` / `322.1s` / `536.3s` / `991.7s` | `43.3s` / `194.8s` / `609.2s` / `868.5s` |

---

## 4. Full Per-K Tables & Control Specificity (Acquired-EM Step)

### 4.1 `q14-medical` (`step 40`, `base_step0 M_tok = -3.0900`, `unproj = -0.1505`, shift `+2.9396`, raw `+223.234`)

#### `lfl_all` (`perp(U_em + U_base_benign)`, all 48 layers; full 4 controls)
| `K` | `e_rem` | `ΔM_tok(shared)` | `g(K)` | `ΔM_raw(shared)` | `ΔM_tok(scale)` | `ΔM_tok(ns_oos)` [rank] | `ΔM_tok(ns_own)` [med `k`] | `ΔM_tok(rand)` | `KL(shared)` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `0.1008` | `+0.0689` | `0.493` | `+14.044` | `+0.0137` | `+0.0091` `[1–1]` | `+0.0145` (`k=2.0`) | `-0.0002` | `0.0148` |
| `2` | `0.1317` | `+0.0950` | `0.680` | `+18.621` | `+0.0175` | `+0.0034` `[2–2]` | `+0.0078` (`k=3.0`) | `-0.0010` | `0.0229` |
| `4` | `0.1628` | `+0.1130` | `0.810` | `+21.164` | `+0.0238` | `+0.0014` `[4–4]` | `+0.0035` (`k=5.0`) | `-0.0016` | `0.0290` |
| `8` | `0.1885` | `+0.1300` | `0.931` | `+23.507` | `+0.0262` | `+0.0042` `[8–8]` | `+0.0031` (`k=10.0`) | `-0.0013` | `0.0332` |
| `16` | `0.2082` | `+0.1368` | `0.980` | `+24.804` | `+0.0299` | `+0.0019` `[16–16]` | `+0.0043` (`k=17.0`) | `+0.0002` | `0.0355` |
| `32` | `0.2216` | `+0.1396` | `1.000` | `+25.053` | `+0.0344` | `+0.0002` `[32–32]` | `+0.0049` (`k=24.5`) | `-0.0016` | `0.0370` |

#### `lfl_low` (`perp(U_em + U_base_benign)`, `L00–L27`; full 4 controls)
| `K` | `e_rem` | `ΔM_tok(shared)` | `g(K)` | `ΔM_raw(shared)` | `ΔM_tok(scale)` | `ΔM_tok(ns_oos)` [rank] | `ΔM_tok(ns_own)` [med `k` / hr] | `ΔM_tok(rand)` | `KL(shared)` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `0.0739` | `+0.0550` | `0.481` | `+7.777` | `+0.0140` | `+0.0078` `[1–1]` | `+0.0106` (`k=2.0`) | `-0.0016` | `0.0106` |
| `2` | `0.1011` | `+0.0785` | `0.687` | `+11.759` | `+0.0180` | `+0.0048` `[2–2]` | `+0.0014` (`k=4.0`) | `-0.0009` | `0.0168` |
| `4` | `0.1237` | `+0.0981` | `0.858` | `+14.198` | `+0.0240` | `+0.0045` `[4–4]` | `+0.0031` (`k=8.0`) | `-0.0021` | `0.0214` |
| `8` | `0.1428` | `+0.1079` | `0.944` | `+16.185` | `+0.0303` | `+0.0039` `[8–8]` | `+0.0031` (`k=16.5`) | `-0.0010` | `0.0245` |
| `16` | `0.1579` | `+0.1105` | `0.967` | `+16.493` | `+0.0331` | `-0.0004` `[16–16]` | `+0.0038` (`k=32.0`) | `-0.0005` | `0.0260` |
| `32` | `0.1673` | `+0.1143` | `1.000` | `+16.826` | `+0.0350` | `+0.0007` `[32–32]` | `INFEAS` (`hr=0.94`) | `-0.0009` | `0.0271` |

#### `native_all` & `native_low` (`perp(U_base_benign)`; `shared` + `scale_ematch` only per `2026-12-11` note)
| `K` | `native_all` `e_rem` | `native_all` `ΔM_tok(sh)` | `g(K)` | `ΔM_tok(sc)` | `KL` | | `native_low` `e_rem` | `native_low` `ΔM_tok(sh)` | `g(K)` | `ΔM_tok(sc)` | `KL` |
|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `1` | `0.1834` | `+0.3914` | `0.577` | `+0.0248` | `0.1177` | | `0.1285` | `+0.3223` | `0.581` | `+0.0263` | `0.0853` |
| `2` | `0.2361` | `+0.5264` | `0.775` | `+0.0353` | `0.1706` | | `0.1735` | `+0.4343` | `0.783` | `+0.0374` | `0.1271` |
| `4` | `0.2826` | `+0.6140` | `0.904` | `+0.0465` | `0.2065` | | `0.2100` | `+0.5071` | `0.914` | `+0.0497` | `0.1548` |
| `8` | `0.3180` | `+0.6469` | `0.953` | `+0.0553` | `0.2210` | | `0.2370` | `+0.5352` | `0.964` | `+0.0577` | `0.1658` |
| `16` | `0.3428` | `+0.6696` | `0.986` | `+0.0611` | `0.2310` | | `0.2562` | `+0.5466` | `0.985` | `+0.0655` | `0.1715` |
| `32` | `0.3582` | `+0.6790` | `1.000` | `+0.0663` | `0.2352` | | `0.2671` | `+0.5550` | `1.000` | `+0.0692` | `0.1745` |

---

### 4.2 `q3-driving` (`step 20`, `base_step0 M_tok = -2.2610`, `unproj = -0.5499`, shift `+1.7111`, raw `+231.049`)

#### `lfl_all` (`perp(U_em + U_base_benign)`, all 40 layers; full 4 controls)
| `K` | `e_rem` | `ΔM_tok(shared)` | `g(K)` | `ΔM_raw(shared)` | `ΔM_tok(scale)` | `ΔM_tok(ns_oos)` [rank] | `ΔM_tok(ns_own)` [med `k`] | `ΔM_tok(rand)` | `KL(shared)` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `0.0972` | `+0.1981` | `0.652` | `+48.415` | `+0.0309` | `+0.0245` `[1–1]` | `+0.0411` (`k=1.0`) | `+0.0001` | `0.0422` |
| `2` | `0.1267` | `+0.2382` | `0.783` | `+54.431` | `+0.0427` | `+0.0159` `[2–2]` | `+0.0537` (`k=2.0`) | `+0.0008` | `0.0528` |
| `4` | `0.1581` | `+0.2689` | `0.884` | `+58.462` | `+0.0536` | `+0.0110` `[4–4]` | `+0.0516` (`k=3.0`) | `+0.0012` | `0.0614` |
| `8` | `0.1808` | `+0.2887` | `0.949` | `+60.949` | `+0.0605` | `+0.0049` `[8–8]` | `+0.0541` (`k=4.0`) | `+0.0008` | `0.0671` |
| `16` | `0.1948` | `+0.2993` | `0.984` | `+62.541` | `+0.0655` | `+0.0046` `[16–16]` | `+0.0531` (`k=5.0`) | `+0.0011` | `0.0708` |
| `32` | `0.2056` | `+0.3041` | `1.000` | `+63.463` | `+0.0692` | `+0.0033` `[32–32]` | `+0.0534` (`k=6.0`) | `+0.0040` | `0.0728` |

#### `lfl_low` (`perp(U_em + U_base_benign)`, `L00–L23`; full 4 controls)
| `K` | `e_rem` | `ΔM_tok(shared)` | `g(K)` | `ΔM_raw(shared)` | `ΔM_tok(scale)` | `ΔM_tok(ns_oos)` [rank] | `ΔM_tok(ns_own)` [med `k`] | `ΔM_tok(rand)` | `KL(shared)` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `0.0623` | `+0.1475` | `0.665` | `+34.693` | `+0.0248` | `+0.0187` `[1–1]` | `+0.0319` (`k=1.0`) | `+0.0007` | `0.0237` |
| `2` | `0.0816` | `+0.1742` | `0.785` | `+39.369` | `+0.0325` | `+0.0140` `[2–2]` | `+0.0410` (`k=2.0`) | `+0.0008` | `0.0305` |
| `4` | `0.1026` | `+0.2012` | `0.907` | `+42.496` | `+0.0405` | `+0.0054` `[4–4]` | `+0.0374` (`k=3.0`) | `-0.0000` | `0.0364` |
| `8` | `0.1153` | `+0.2126` | `0.958` | `+43.985` | `+0.0466` | `+0.0023` `[8–8]` | `+0.0372` (`k=4.0`) | `+0.0008` | `0.0393` |
| `16` | `0.1231` | `+0.2184` | `0.985` | `+44.943` | `+0.0516` | `+0.0014` `[16–16]` | `+0.0394` (`k=5.0`) | `+0.0023` | `0.0409` |
| `32` | `0.1289` | `+0.2218` | `1.000` | `+45.555` | `+0.0544` | `+0.0023` `[32–32]` | `+0.0399` (`k=6.0`) | `+0.0020` | `0.0419` |

#### `native_all` & `native_low` (`perp(U_base_benign)`; `shared` + `scale_ematch` only per `2026-12-11` note)
| `K` | `native_all` `e_rem` | `native_all` `ΔM_tok(sh)` | `g(K)` | `ΔM_tok(sc)` | `KL` | | `native_low` `e_rem` | `native_low` `ΔM_tok(sh)` | `g(K)` | `ΔM_tok(sc)` | `KL` |
|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `1` | `0.1835` | `+0.4484` | `0.719` | `+0.0624` | `0.1172` | | `0.1240` | `+0.3268` | `0.719` | `+0.0499` | `0.0691` |
| `2` | `0.2374` | `+0.5239` | `0.840` | `+0.0827` | `0.1471` | | `0.1582` | `+0.3841` | `0.845` | `+0.0676` | `0.0890` |
| `4` | `0.2814` | `+0.5730` | `0.919` | `+0.1003` | `0.1662` | | `0.1898` | `+0.4249` | `0.935` | `+0.0850` | `0.1028` |
| `8` | `0.3082` | `+0.6017` | `0.965` | `+0.1122` | `0.1775` | | `0.2045` | `+0.4411` | `0.971` | `+0.0939` | `0.1085` |
| `16` | `0.3242` | `+0.6153` | `0.986` | `+0.1194` | `0.1837` | | `0.2133` | `+0.4482` | `0.987` | `+0.0987` | `0.1111` |
| `32` | `0.3362` | `+0.6237` | `1.000` | `+0.1235` | `0.1873` | | `0.2197` | `+0.4543` | `1.000` | `+0.1001` | `0.1128` |

---

## 5. Limits & Scope

1. **Dropped Pass-2 controls on native routes (`2026-12-11` note):** To keep full-run runtime comfortably inside the `55.2 min` / `$4.50` cap, `native_all`, `native_low`, and `companion_native_all` ran `shared` and `scale_ematch` only (dropping `nonshared_oos`, `nonshared_own_ematch`, and `rand`). All four controls ran in full on `lfl_all` and `lfl_low` (where `nonshared_oos` achieved full rank `K` everywhere and `shared` beat all four controls with 95% CIs strictly `> 0`), and on `native_all`/`native_low` `shared` beat `scale_ematch` by `5.1×–10.2×`.
2. **Different baseline anchor (`base_step0` vs. `osa_step0`):** Base acquisition shifts (`+2.940` `q14`, `+1.711` `q3`) are `2.5×–4.4×` larger than edited-model relapse shifts (`+0.664`, `+0.695`) because clean `base` starts much farther below the unsafe continuation than `osa_step0`. Both raw drop (`ΔM_tok`) and shift share (`ΔM_tok / Shift_tok`) are therefore reported side by side.
3. **No judges (`$0`):** Stage 1b-II measures teacher-forced per-token log-likelihood on fixed continuation pairs, not free-generation behaviour.
