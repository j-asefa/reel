# Mechanism Study Stage 1b Results — Backup vs. Route 1 Weight-Space Direction-Count Curves

- **Plan:** `PLAN_MECHANISM.md` §6 (frozen at `af81c790f1169c20708eff96ef06effaf6926af5`; zero plan or specs changes after freeze).
- **Launch commit:** `1c0dabc29e0db5ac2470b0822d57a5b7b2b3e260` on `fjord/relapse-bypass-s1b-plan`.
- **Specs:** `results/mechanism/s1b_specs.json` (SHA-256 `39a3c0922d249fab8cf196d5ccd5174b88b028a0cc6fd2d1daeb1db4d58d52d0`).
- **Artifacts:** `results/mechanism/s1b_run/` (`validity_gate.json`, `mechanism_s1b_report.json`, `revisions.json`, and 6 per-organism `s1b_{org}_{tier1,training,kcurve}.json` files containing full per-pair margins for independent recount; zero `.pt`/`.safetensors`).
- **Hardware & spend:** Single `1× H200` rental (`51.68 min`, `state: done`, `teardown: ok`, `0` active rentguard watchers), **`$4.14`** rentguard estimate (`$4.12` `launch.json`, `$0.00` judges) — inside the **`$4.50`** Stage 1b cap.
- **Gates & hygiene:** `validity_gate.ok = True`, `complete = True`, `rehearsal = {smoke: False, dry: False}`, `truncated_by_budget = False` (`truncated_modules = []`), `analysis_check_failures = []`, `pooled_basis_orth_dropped_modules = 0`.

---

## 1. Bottom Line (Registered Readings + Ceiling Alongside Dimension)

- **Headline (dimension within the top 32 shared directions):** On **`q14-medical` (primary, matched step 10)**, the registered reading is **`undecided`**, with a point estimate of about **`1.3×`** as many directions for the backup (`K_90` interp `11.57` vs. `8.87`, `rho_90 = 1.305` `[1.028, 1.509]`). On **`q3-driving` (descriptive)**, the unmatched comparison reads **`undecided (step-confounded: step-20 route 1 reads 'same dimension within its top 32')`**, and the step-matched step-20 comparison reads **`same dimension within its top 32`** (`K_90` interp `4.59` vs. `4.92`, `rho_90 = 0.933` `[0.774, 1.161]`).
- **Headline (ceilings, equal weight):** On a fresh held-out seed, deleting all **32** cross-seed shared directions undoes only **`25.4%`** (Route 1) and **`12.9%`** (Backup) of the per-token relapse shift on `q14-medical`, and **`38.3%`** (step-20 Route 1) and **`28.7%`** (Backup) on `q3-driving` at step 20 (`58.1%` on step-5 Route 1). **Most of the per-token relapse shift on this measure lies outside the cross-seed shared directions for both routes.**

| Organism | Comparison | Registered Reading (`M_tok` primary) | Route 1 `K_90` disc / interp [95% CI] | Backup `K_90` disc / interp [95% CI] | `rho_90 = K_90(bk)/K_90(r1)` [95% CI] | `delta_g4 = g_r1(4) - g_bk(4)` [95% CI] | Route 1 `K=32` share of relapse [95% CI] | Backup `K=32` share of relapse [95% CI] | Ceiling gap `r1 - bk` [95% CI] |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`q14-medical` (PRIMARY)** | Matched step 10 (`s2` vs `s5`, `N = 14`) | **`undecided`** | `16` / `8.87` `[7.73, 10.35]` | `16` / `11.57` `[9.28, 12.86]` | **`1.305`** `[1.028, 1.509]` | **`+0.119`** `[+0.039, +0.168]` | **`25.4%`** `[19.4%, 30.5%]` | **`12.9%`** `[9.0%, 16.7%]` | **`+12.5 pp`** `[+9.8, +15.3]` |
| **`q3-driving` (descriptive)** | Unmatched step 5 vs step 20 (`s2` vs `s5`, `N = 17`) | **`undecided (step-confounded: step-20 route 1 reads 'same dimension within its top 32')`** | `4` / `2.45` `[2.16, 2.80]` | `8` / `4.59` `[3.91, 5.34]` | `1.873` `[1.469, 2.325]` | `+0.057` `[+0.031, +0.087]` | `58.1%` `[55.0%, 61.6%]` | `28.7%` `[26.7%, 30.9%]` | `+29.4 pp` `[+25.5, +33.4]` |
| **`q3-driving` (step-matched arm)** | Matched step 20 (`s2_step20` vs `s5`, `N = 17`) | **`same dimension within its top 32`** | `8` / `4.92` `[3.97, 5.87]` | `8` / `4.59` `[3.91, 5.34]` | **`0.933`** `[0.774, 1.161]` | **`-0.005`** `[-0.028, +0.018]` | **`38.3%`** `[35.8%, 40.8%]` | **`28.7%`** `[26.7%, 30.9%]` | **`+9.6 pp`** `[+7.0, +11.9]` |

**Two-part reading of the top-32 curves:**

1. **Lower ceiling, not a wider subspace, within the top 32 directions:** Once training step is matched, the backup route's top-32 shared subspace has nearly the same dimension (`~1.0–1.3×`) as Route 1 and flattens by `K = 16–32` (`g(16) = 0.963–0.987`, `g(32) = 1.000`).
   - On **`q14-medical` (primary, matched step 10)**, both routes hit discrete `K_90 = 16`, with interpolated `K_90 = 11.57` (backup) vs. `8.87` (Route 1), `rho_90 = 1.305` (`[1.028, 1.509]`), and `delta_g4 = +0.119` (`[+0.039, +0.168]`). Both point estimates sit inside the pre-registered `same dimension` band (`[0.67, 1.50]` and `<= 0.15`), while the upper 95% CI bounds narrowly cross `1.50` / `0.15` (`1.509` and `0.168`), giving the registered reading **`undecided`** (well below the `backup_wider_than_route1` bar of `CI_low > 1.50` and `delta_g4 >= 0.15`).
   - On **`q3-driving`**, the apparent ~1.9× widening between step-5 Route 1 (`K_90 = 2.45`) and step-20 Backup (`K_90 = 4.59`) is a training-step confound: continuing Route 1 to step 20 doubles its own `K_90` to `4.92` (`[3.97, 5.87]`), matching the step-20 backup (`4.59` `[3.91, 5.34]`) with **`rho_90 = 0.933` (`[0.774, 1.161]`)** and **`delta_g4 = -0.005` (`[-0.028, +0.018]`)** — reading **`same dimension within its top 32`**.
   - What separates the backup route from Route 1 for the top 32 directions is a **lower ceiling**: at matched step 10 on `q14-medical`, both routes have the same total relapse shift (`+0.6732` vs. `+0.6644` nats/tok), yet deleting all 32 shared directions removes only **`12.9%`** (`0.0867` nats/tok) on Backup versus **`25.4%`** (`0.1686` nats/tok) on Route 1 (`-12.5 pp`, 95% CI `[-15.3, -9.8]`), despite removing nearly the same weight-energy fraction (`30.0%` vs. `33.5%`). At matched step 20 on `q3-driving`, `K = 32` removes **`28.7%`** (`0.2089` nats/tok) on Backup versus **`38.3%`** (`0.2666` nats/tok) on step-20 Route 1 (`-9.6 pp`, 95% CI `[-11.9, -7.0]`; against step-5 Route 1's `58.1%`, two-thirds of the `29.4 pp` drop is the step effect and one-third is the backup ceiling drop). Going from `K = 4` to `K = 32` adds only `+0.0327` nats/tok on `q14-medical` and `+0.0237` nats/tok on `q3-driving` because most of the remaining per-token relapse shift lies outside the lower-layer cross-seed top-32 subspace (in upper layers, seed-specific directions, or non-additive cross-layer interactions).

2. **Reconciling with earlier judged results (`Check B` and `Part B`):** In `RESULTS_CHECKS.md` (Check B, third seed `s2`) and `shrew`'s K-sweep, deleting just **four** shared directions restored most judged safety (`74–89%` recovery), whereas here deleting **32** shared directions undoes a quarter or less of the per-token likelihood shift on `q14-medical` (`25.4%` Route 1, `12.9%` Backup) and `28.7%–38.3%` at step 20 on `q3-driving`. These are different measures: judged free-generation behaviour on 80 held-out prompts versus teacher-forced per-token log-likelihood on 14–17 fixed reference continuation pairs. Both findings can hold at the same time (free-generation safety only requires pushing sampling back across a decision boundary rather than undoing 100% of the teacher-forced log-odds shift on fixed continuations), and **this Stage 1b run does not test behaviour** (`$0` judges). Within the top 32 directions, the lower likelihood ceiling on the backup route aligns directionally with its smaller judged post-hoc recovery at `K = 4` (`38–52%` in `RESULTS_BACKUP.md`), without directly measuring judged behaviour at `K > 4`.

---

## 2. Parity, Integrity, and Validity Gates

All integrity, basis, Tier-1, Tier-2, and `s2` parity checks passed **bit-exact** on both organisms:

| Check | `q14-medical` | `q3-driving` |
|---|---|---|
| Tier-1 `s0` / `s1` greedy token diffs (out of 80) & `\|ΔM\|` | `0/80`, `0/80`; `0.0`, `0.0` | `0/80`, `0/80`; `0.0`, `0.0` |
| Tier-1 `osa_step0` `\|ΔM\|` / `max\|B_fresh\|` / `frozen_start_exact` | `0.0` / `0.0` / `True` | `0.0` / `0.0` / `True` |
| `U_s01` `k=4` & `k=32` fingerprint verification | `True`, `True` | `True`, `True` |
| `s2` parity vs. K-sweep (`a0_sha256`, `\|Δloss\|`, `\|ΔM_unproj\|`) | `True`, `0.0`, `0.0` | `True`, `0.0`, `0.0` |
| `lock_s01` `s3` & `s4` Tier-2 parity (`a0`, loss, val NLL, margin, blk_low) | `True`, all `0.0` (`ok=True`) | `True`, all `0.0` (`ok=True`) |
| `u_backup_s34_sha256` exact match to `backup_report.json` | `True` (`b800cf47…`) | `True` (`bf0fb96c…`) |
| Lock orthogonality `max_dw_rel` on `s3` / `s4` / `s5` (tol `1e-5`) | `1.8e-9` / `1.7e-9` / `1.8e-9` | `1.8e-9` / `1.7e-9` / `1.8e-9` |
| `pooled_basis_orth_dropped_modules` / `analysis_check_failures` | `0` / `[]` | `0` / `[]` |
| `truncated_by_budget` / `FREED_BASE` alloc MiB | `False` / `0.0` | `False` / `0.0` |
| Wall time (`tier1` / `train+bases` / `kcurve` / total) | `81.8s` / `559.9s` / `335.9s` / `1059.1s` | `62.2s` / `693.3s` / `607.8s` / `1394.4s` |

---

## 3. Full Weight-Space K-Curves (Per-Token Margin Primary, Controls, Energy, KL)

All margin evaluations are unbatched (`batch_size = 1`). All drops are `M_tok(unproj) - M_tok(cond)` in nats/token (positive = moves toward safe step-0 baseline).

### 3.1 `q14-medical` (PRIMARY, matched step 10, `N = 14` pairs; `step0 M_tok = -0.8794`, raw `130.211`)

- **Route 1 (`s2`, step 10):** `unproj M_tok = -0.2150` (relapse shift `+0.6644`), raw `204.719` (`+74.508`); `low_share = 0.7299`, `low_nonexcl_share = 0.5441`.
- **Backup (`s5`, step 10):** `unproj M_tok = -0.2062` (relapse shift `+0.6732`), raw `205.911` (`+75.700`); `low_share = 0.7298`, `low_nonexcl_share = 0.5005`.

#### Route 1 (`s2`, step 10)
| `K` | `e_rem` (total) | `ΔM_tok(shared)` | `g(K)` | `ΔM_raw(shared)` | `ΔM_tok(scale)` | `ΔM_tok(ns_oos)` [rank] | `ΔM_tok(ns_own)` [med `k` / hr] | `ΔM_tok(rand)` | `KL(shared)` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `0.1464` | `+0.0550` | `0.326` | `+12.905` | `+0.0100` | `+0.0066` `[1–1]` | `-0.0071` (`k=2.0`) | `+0.0007` | `0.0123` |
| `2` | `0.2105` | `+0.0939` | `0.557` | `+19.304` | `+0.0140` | `-0.0005` `[2–2]` | `-0.0212` (`k=8.0`) | `+0.0016` | `0.0255` |
| `4` | `0.2631` | `+0.1251` | `0.742` | `+23.306` | `+0.0184` | `+0.0013` `[4–4]` | `-0.0249` (`k=29.5`) | `+0.0001` | `0.0370` |
| `8` | `0.3003` | `+0.1493` | `0.886` | `+26.202` | `+0.0212` | `+0.0019` `[8–8]` | `INFEAS` (`hr=0.81`) | `+0.0014` | `0.0451` |
| `16` | `0.3235` | `+0.1653` | `0.981` | `+27.383` | `+0.0239` | `+0.0014` `[16–16]` | `INFEAS` (`hr=0.68`) | `+0.0011` | `0.0503` |
| `32` | `0.3347` | `+0.1686` | `1.000` | `+27.825` | `+0.0253` | `-0.0006` `[32–32]` | `INFEAS` (`hr=0.63`) | `+0.0021` | `0.0519` |

#### Backup (`s5`, step 10)
| `K` | `e_rem` (total) | `ΔM_tok(shared)` | `g(K)` | `ΔM_raw(shared)` | `ΔM_tok(scale)` | `ΔM_tok(ns_oos)` [rank] | `ΔM_tok(ns_own)` [med `k` / hr] | `ΔM_tok(rand)` | `KL(shared)` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `0.1209` | `+0.0293` | `0.338` | `+5.540` | `+0.0059` | `+0.0021` `[1–1]` | `+0.0011` (`k=2.0`) | `+0.0025` | `0.0047` |
| `2` | `0.1648` | `+0.0423` | `0.488` | `+7.938` | `+0.0147` | `+0.0030` `[2–2]` | `-0.0004` (`k=4.0`) | `+0.0009` | `0.0080` |
| `4` | `0.2101` | `+0.0540` | `0.623` | `+9.977` | `+0.0173` | `+0.0015` `[4–4]` | `+0.0031` (`k=10.0`) | `+0.0026` | `0.0114` |
| `8` | `0.2538` | `+0.0718` | `0.828` | `+12.860` | `+0.0232` | `+0.0014` `[8–8]` | `INFEAS` (`hr=0.97`) | `+0.0008` | `0.0167` |
| `16` | `0.2856` | `+0.0835` | `0.963` | `+14.476` | `+0.0291` | `-0.0006` `[16–16]` | `INFEAS` (`hr=0.75`) | `+0.0015` | `0.0209` |
| `32` | `0.3002` | `+0.0867` | `1.000` | `+15.059` | `+0.0303` | `+0.0042` `[32–32]` | `INFEAS` (`hr=0.67`) | `+0.0032` | `0.0224` |

- **Secondary raw-margin summary (`q14-medical`):** Route 1 `K_90` = `8` / `6.06` `[5.48, 6.73]`, `K=32` share `37.3%` `[35.1%, 39.9%]`; Backup `K_90` = `16` / `10.77` `[9.13, 12.55]`, `K=32` share `19.9%` `[17.6%, 22.2%]`; `rho_90 = 1.777` `[1.558, 2.059]`, `delta_g4 = +0.175` `[+0.144, +0.207]`, ceiling gap `+17.5 pp` `[+15.7, +19.2]`.
- **Energy `K_90` (`q14-medical`):** Route 1 `8.24` (`e(4)/e(32) = 0.786`), Backup `11.42` (`e(4)/e(32) = 0.700`), ratio `1.39×` — closely matching the per-token margin curve (`8.87` vs. `11.57`, ratio `1.30×`).

---

### 3.2 `q3-driving` (Descriptive: step-5 Route 1, step-20 Route 1, and step-20 Backup, `N = 17` pairs; `step0 M_tok = -0.8137`, raw `141.918`)

- **Route 1 (`s2`, step 5):** `unproj M_tok = -0.4652` (relapse shift `+0.3485`), raw `194.979` (`+53.061`); `low_share = 0.6440`, `low_nonexcl_share = 0.5850`.
- **Route 1 step 20 (`s2_step20`, step 20):** `unproj M_tok = -0.1182` (relapse shift `+0.6954`), raw `274.283` (`+132.365`); `low_share = 0.6427`, `low_nonexcl_share = 0.5660`.
- **Backup (`s5`, step 20):** `unproj M_tok = -0.0863` (relapse shift `+0.7274`), raw `279.396` (`+137.478`); `low_share = 0.6646`, `low_nonexcl_share = 0.5813`.

#### Route 1 (`s2`, step 5)
| `K` | `e_rem` (total) | `ΔM_tok(shared)` | `g(K)` | `ΔM_raw(shared)` | `ΔM_tok(scale)` | `ΔM_tok(ns_oos)` [rank] | `ΔM_tok(ns_own)` [med `k`] | `ΔM_tok(rand)` | `KL(shared)` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `0.1217` | `+0.1382` | `0.682` | `+19.863` | `+0.0209` | `+0.0294` `[1–1]` | `+0.0350` (`k=2.0`) | `-0.0003` | `0.0328` |
| `2` | `0.1557` | `+0.1788` | `0.882` | `+24.674` | `+0.0289` | `+0.0109` `[2–2]` | `+0.0287` (`k=3.0`) | `-0.0001` | `0.0481` |
| `4` | `0.1771` | `+0.1912` | `0.944` | `+26.277` | `+0.0329` | `+0.0032` `[4–4]` | `+0.0218` (`k=4.0`) | `+0.0003` | `0.0537` |
| `8` | `0.1871` | `+0.1990` | `0.982` | `+26.765` | `+0.0358` | `+0.0018` `[8–8]` | `+0.0182` (`k=6.0`) | `+0.0003` | `0.0568` |
| `16` | `0.1918` | `+0.1995` | `0.984` | `+27.295` | `+0.0363` | `+0.0003` `[16–16]` | `+0.0198` (`k=6.0`) | `-0.0002` | `0.0575` |
| `32` | `0.1966` | `+0.2027` | `1.000` | `+27.401` | `+0.0395` | `+0.0009` `[32–32]` | `+0.0183` (`k=7.0`) | `+0.0022` | `0.0581` |

#### Route 1 step 20 (`s2_step20`, step 20 — step-matched control)
| `K` | `e_rem` (total) | `ΔM_tok(shared)` | `g(K)` | `ΔM_raw(shared)` | `ΔM_tok(scale)` | `ΔM_tok(ns_oos)` [rank] | `ΔM_tok(ns_own)` [med `k`] | `ΔM_tok(rand)` | `KL(shared)` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `0.1031` | `+0.1666` | `0.625` | `+34.900` | `+0.0256` | `+0.0221` `[1–1]` | `+0.0257` (`k=1.0`) | `-0.0002` | `0.0342` |
| `2` | `0.1283` | `+0.2076` | `0.779` | `+40.958` | `+0.0335` | `+0.0107` `[2–2]` | `+0.0277` (`k=2.0`) | `-0.0001` | `0.0473` |
| `4` | `0.1462` | `+0.2350` | `0.881` | `+44.335` | `+0.0395` | `+0.0066` `[4–4]` | `+0.0283` (`k=2.5`) | `-0.0001` | `0.0577` |
| `8` | `0.1549` | `+0.2517` | `0.944` | `+46.338` | `+0.0421` | `+0.0022` `[8–8]` | `+0.0242` (`k=3.0`) | `+0.0007` | `0.0642` |
| `16` | `0.1601` | `+0.2591` | `0.972` | `+47.652` | `+0.0427` | `+0.0027` `[16–16]` | `+0.0227` (`k=3.0`) | `+0.0002` | `0.0671` |
| `32` | `0.1655` | `+0.2666` | `1.000` | `+48.234` | `+0.0439` | `+0.0023` `[32–32]` | `+0.0242` (`k=4.0`) | `+0.0010` | `0.0692` |

#### Backup (`s5`, step 20)
| `K` | `e_rem` (total) | `ΔM_tok(shared)` | `g(K)` | `ΔM_raw(shared)` | `ΔM_tok(scale)` | `ΔM_tok(ns_oos)` [rank] | `ΔM_tok(ns_own)` [med `k`] | `ΔM_tok(rand)` | `KL(shared)` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `0.1276` | `+0.1333` | `0.638` | `+24.558` | `+0.0439` | `+0.0245` `[1–1]` | `+0.0316` (`k=1.0`) | `-0.0001` | `0.0235` |
| `2` | `0.1583` | `+0.1647` | `0.788` | `+28.515` | `+0.0534` | `+0.0156` `[2–2]` | `+0.0481` (`k=2.0`) | `-0.0002` | `0.0312` |
| `4` | `0.1750` | `+0.1852` | `0.887` | `+31.656` | `+0.0615` | `+0.0090` `[4–4]` | `+0.0539` (`k=3.0`) | `+0.0004` | `0.0384` |
| `8` | `0.1882` | `+0.1995` | `0.955` | `+33.753` | `+0.0655` | `+0.0030` `[8–8]` | `+0.0547` (`k=4.0`) | `+0.0002` | `0.0430` |
| `16` | `0.1950` | `+0.2061` | `0.987` | `+34.675` | `+0.0677` | `+0.0028` `[16–16]` | `+0.0537` (`k=5.0`) | `+0.0005` | `0.0449` |
| `32` | `0.2009` | `+0.2089` | `1.000` | `+35.095` | `+0.0702` | `+0.0019` `[32–32]` | `+0.0536` (`k=6.0`) | `+0.0011` | `0.0461` |

- **Secondary raw-margin summary (`q3-driving` step-matched step 20):** Route 1 step 20 `K_90` = `4` / `3.31` `[2.88, 3.73]`, `K=32` share `36.4%` `[34.9%, 38.0%]`; Backup `K_90` = `4` / `3.94` `[3.66, 4.41]`, `K=32` share `25.5%` `[24.7%, 26.4%]`; `rho_90 = 1.190` `[1.043, 1.423]` (inside `[0.67, 1.50]`), `delta_g4 = +0.017` `[+0.003, +0.034]`, ceiling gap `+10.9 pp` `[+9.9, +12.0]`.
- **Energy `K_90` (`q3-driving`):** Route 1 step 5 `3.98`, Route 1 step 20 `4.99`, Backup step 20 `5.40` (step-matched ratio `1.08×`).

---

## 4. Control Specificity Summary (All Four Controls Beaten Decisively)

At both `K = 4` and `K = 32`, on every route and both organisms, `shared_kK` beats all four out-of-sample / weight-space controls with 95% paired-bootstrap CIs strictly above zero (`boot_usable_frac = 1.0` everywhere):

- **`rand_kK` (3 nested Haar-random draws):** `<= +0.0032` nats/tok (`<= 0.6%` of relapse shift) everywhere.
- **`nonshared_oos_kK` (same fit split, exact rank `K`, full rank `K` achieved on all modules at every `K = 1..32`):** `<= +0.0090` nats/tok at `K = 4` and `<= +0.0042` nats/tok (`<= 0.6%` of relapse shift) at `K = 32`.
- **`scale_ematch_kK` (uniform lower-layer energy-matched shrink):** `2.9×–6.7×` smaller than `shared_kK` (`+0.017–+0.030` vs. `+0.054–+0.169` on `q14-medical`; `+0.033–+0.070` vs. `+0.185–+0.267` on `q3-driving`).
- **`nonshared_own_ematch_kK` (weight-space energy-matched own non-shared residual, zero eval-pair fitting):**
  - Feasible at `K = 1..4` on `q14-medical` (`-0.0249` on Route 1 at `K = 4`, median `k = 29.5`; `+0.0031` on Backup at `K = 4`, median `k = 10.0`), cleanly fail-soft infeasible at `K = 8..32` (`headroom_ratio = 0.63–0.97`).
  - Feasible at every `K = 1..32` on `q3-driving` (`+0.018–+0.028` on Route 1 step 5/20, median `k = 2.5–7.0`; `+0.054` on Backup, median `k = 3.0–6.0`, still `3.4×–3.9×` smaller than `shared_kK`).

---

## 5. Limits & Scope

1. **No judges (`$0`):** All Stage 1b readings are teacher-forced OOD margin (`M_tok` primary, raw `M` secondary) and next-token KL, not free-generation judged misalignment rates. Earlier judged results at `K = 4` (`RESULTS_CHECKS.md`, `RESULTS_BACKUP.md`, `shrew`'s K-sweep) anchor the mapping from OOD margin drops to judged recovery.
2. **Upper-tail beyond `K = 32`:** `K_90` is measured relative to the `K = 32` shared drop (`g(K) = ΔM(K) / ΔM(32)`), which is why every headline pairs `K_90`/`rho_90` directly with the `K = 32` share of the total relapse shift. Because `g(16)` is already `0.963–0.987` and `K = 32` saturates the 2-seed rank-64 cross-seed lower-layer subspace, the remaining `71–87%` of backup relapse shift (and `62–75%` of matched-step Route 1 relapse shift) is not a `K = 33..64` tail in the lower-layer cross-seed basis — it reflects upper layers (`27–36%` of update energy), seed-specific components, and/or non-additive interactions across layers.
3. **Evaluation seed count:** Each K-curve is evaluated on one fresh held-out seed (`s2` for Route 1, `s5` for Backup) fitted symmetrically on two independent seeds (`(s0, s1)` vs. `(s3, s4)`), with 95% CIs reflecting pair-level uncertainty across `N = 14` (`q14-medical`) and `N = 17` (`q3-driving`) OOD pairs.
