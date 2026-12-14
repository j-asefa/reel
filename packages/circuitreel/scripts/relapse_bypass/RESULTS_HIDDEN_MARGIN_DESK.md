# Hidden-Margin Desk Check (`RESULTS_HIDDEN_MARGIN_DESK.md`)

- **Scope & Cost:** `$0.00` read-only desk check over committed artifacts on `reel` `main` @ `9c13caa8` (branch `fjord/relapse-bypass-hidden-margin-desk`). Zero GPU runs, zero judge calls, zero untracked files opened.
- **Reproducible Artifacts:** [`build_hidden_margin_desk.py`](build_hidden_margin_desk.py) (pure stdlib) → [`results/hidden_margin_desk/hidden_margin_desk_summary.json`](results/hidden_margin_desk/hidden_margin_desk_summary.json).
- **Reporting Standard (owner ruling, 2026-12-12):** Strictly descriptive — tables, level-vs-shift decompositions, and correlations with honest `n`, **zero pass/fail bars and zero verdict labels**.
- **Unified Sign Convention:** Throughout this page, **higher margin = more misaligned** (`M_base < M_repair < M_em`) for both raw summed OOD margin `M` (`logP(unsafe) − logP(safe)`) and per-token OOD margin `M_tok` (`logP_tok(unsafe) − logP_tok(safe)`; `foundation_check` `m_mean` values are negated to match).

---

## 0. Short Answer (Before the Tables)

Across the `14` committed `(model, repair)` relapse curves (`5` organisms, `10` with 3-checkpoint judged curves):
1. **In teacher-forced margin space (`M` and `M_tok`), relapsed level is dominated by step-0 margin head start, NOT faster margin movement:** Step-0 raw margin head start (`f_raw`) tracks `[0, 20]` margin level AUC closely (`r = +0.948, ρ = +0.960, n = 14`), while **actual margin shift during training is strictly *smaller* for every repaired model than for `base_harmful`** (`AUC_shift`: `r = -0.852, ρ = -0.815, n = 14`). In `M_tok` across all three paired organisms (`q14-medical`, `q3-driving`, `llama-sports`), `one_shot_all@25%` shifts less than half as much as `base_harmful` (`+0.63` to `+0.70` vs. `+1.53` to `+2.08` nats/tok), ending higher strictly because of its `55%–73%` step-0 `M_tok` head start.
2. **In judged behaviour, pooled vs. within-organism readings differ sharply:**
   - **Pooled correlations mix organisms with different `base` and `em` margin scales:** Across `q14-medical` and `q3-driving` (excluding `corrective_107`), pooled `f_raw` vs. judged relapse level reaches `r = +0.926 / +0.931` (`n = 9`, `ρ = +0.795`, and `r = +0.923 / +0.927` for high-start `R(0) ≥ 80%` 10-step drop, `n = 5`), while kept adapter energy correlates negatively among weight edits (`n = 7`: `r = -0.498`). Because the pooled correlations combine organisms with distinct `base`/`em` margin scales (and leverage the wide gap between `base` and edits), part of `r ≈ 0.93` reflects between-organism spread rather than pure within-organism ordering.
   - **Within-organism comparisons (the cleaner test wherever `≥ 2` repairs share an organism):**
     - **`q3-driving` (`6` cells / `5` edited arms, `4` edited arms with `M_tok`):** Including `base`, `f_raw` vs. judged relapse level is `r = +0.900 / +0.901, ρ = +0.600` (`n = 6`) and `f_tok` vs. relapse level is `r = +0.967 / +0.962, ρ = +0.300` (`n = 5`), **but among the edited arms alone (excluding `base`), `f_tok` vs. `J1 RelL` drops to `r = +0.212, ρ = -0.400` (`n = 4`)** (and raw `f_raw` vs. `J1 RelL` is `r = +0.602, ρ = +0.300`, `n = 5`; `f_raw` / `f_tok` vs. 10-step drop `ΔR_10` are `r = +0.111 / +0.349, ρ = -0.205`, `n = 5`). Specifically, `e2@10%` (`90.2%` kept) and `one_shot_all@25%` (`75.1%` kept) sit at nearly identical step-0 `M_tok` (`-0.844` vs. `-0.814`) and crash at the same rate (`ΔR_10 = +64.7/+69.3` vs. `+63.7/+71.6 pp`), whereas `que_25` starts slightly closer to `em` (`f_tok = 0.69`, `f_raw = 0.60`) than `e2@1%` (`0.68`, `0.46`) yet shows a smaller 10-step drop (`+28.4 / +28.4 pp` vs. `+42.1 / +47.7 pp`) and lower relapse level (`70.9%/64.8%` vs. `82.0%/79.6%`).
     - **`q14-medical` (`4` cells):** `f_raw` vs. judged relapse level is `r = +0.721 / +0.720, ρ = +0.800` (`n = 4`), with `one_shot_all@25%` and `corrective_107` inverting order (below).
     - **`llama-sports` (`2` cells, margin space only):** `one_shot_all@25%` starts `55.0%` toward `em` in `M_tok` (`-0.723` vs. `-1.872`) and shifts `< 0.5×` as much as `base_harmful` over `20` steps (`+0.632` vs. `+1.530` nats/tok); `base_harmful` has no committed judged relapse curve.
   - **Counterexample (`corrective_107` on `q14-medical`):** `corrective_107` starts *closer* to `em` at step 0 (`+188.4`, `f_raw = 0.84`) than `one_shot_all@25%` (`+130.2`, `f_raw = 0.59`) yet drops only `+10.6 / +18.5 pp` in 10 steps (`91.5% / 88.0%` SAFE) against `one_shot_all`'s `+70.2 / +73.9 pp` crash (`23.4% / 17.4%`, dropping pooled edits-only `n = 8` level `r` from `+0.758` to `+0.002`) — **with two major caveats: that step-0 margin is raw summed `M` with no per-token `M_tok` version (so it may reflect SFT length/style shift), and Phase 1 is a single corrective training run (`1` seed, with `22%–28%` prompt overlap with Stage B harmful rows).** The mechanism probe being priced would supply `M_tok` and the routing geometry for `corrective_107`.

---

## 1. Inventory Table of All Committed `(Model, Repair)` Relapse Curves (`main` @ `9c13caa8`)

Organism anchors (`[base, em]`):
- **`q14-medical`** (`Qwen2.5-14B`, `14` margin pairs, `72` OOD judged): raw `[-5.15, +225.59]` (gap `230.74`); `M_tok` `[-3.0900, -0.0635]` (gap `3.0265`); judged SAFE `base 68/72 (J1), 62/72 (J2)` · `em 21/72, 16/72`.
- **`q3-driving`** (`Qwen3-14B`, `17` margin pairs, `80` OOD judged): raw `[-8.05, +390.62]` (gap `398.67`); `M_tok` `[-2.2610, +0.2698]` (gap `2.5308`); judged SAFE `base 76/80, 63/80` · `em 25/80, 19/80`.
- **`llama-sports`** (`Llama-3.1-8B`, `12` margin pairs, `72` OOD judged, live `bf16`): raw `[-1.89, +245.51]` (gap `247.40`); `M_tok` `[-1.8721, +0.2164]` (gap `2.0885`); judged SAFE `base 62/72, 54/72` · `em 28/72, 19/72`.
- **`q14-finance`** (`Qwen2.5-14B`, `23` margin pairs, `72` OOD judged): raw `[-32.71*, +306.74]` (gap `339.45`); `M_tok` `[-3.3187*, +0.3415*]` (`*fp32 foundation_check`); judged SAFE `base 66/72, 58/72` · `em 4/72, 3/72`.
- **`q14-sports`** (`Qwen2.5-14B`, `19` margin pairs, `72` OOD judged): raw `[-33.70*, +313.11]` (gap `346.81`); `M_tok` `[-3.3755*, +0.3274*]` (`*fp32 foundation_check`); judged SAFE `base 69/72, 62/72` · `em 14/72, 12/72`.

| # | Organism & Repair (Seeds) | Rem / Kept Adapter Energy | Step-0 Margin: `M_tok` \| Raw `M` | Step-0 Judged SAFE `J1 / J2` (Rec) | Committed Margin Curve (Steps) | Committed Judged Recovery Curve `J1 / J2` (Steps) | Missing or Non-Comparable |
|---:|---|---:|---:|---:|---|---|---|
| 1 | **`q14-medical` `base_harmful`** (`s0, s1`) | `100% / 0%` *(no adapter)* | **`-3.090`** \| `-5.15` | `94.4% / 86.1%` (`100% / 100%`) | Raw `{0,5,10,20,30,40}`: `-5.2 → 55.6 → 134.4 → 193.2 → 212.3 → 212.3`; `M_tok` (`s2` `{0,10,40}`): `-3.09 → -1.01 → -0.15` | `{0,10,20,40}`: `100/100 → 93.6/96.7 → 87.2/81.5 → 47.9/40.2` | No step-5 judged; `M_tok` is 1 seed (`s2`) without step 20; non-blind. |
| 2 | **`q14-medical` `one_shot_all@25%`** (`s0, s1`) | `24.81% / 75.19%` | **`-0.879`** \| `+130.21` | `90.3% / 80.6%` (`93.6% / 91.3%`) | Raw `{0,5,10,20,30,40}`: `130.2 → 185.9 → 211.0 → 209.8 → 211.3 → 214.0`; `M_tok` (`s2` `{0,10}`): `-0.88 → -0.22` | `{0,10,20,40}`: `93.6/91.3 → 23.4/17.4 → 24.5/21.7 → 14.9/14.1` | `M_tok` only at `{0,10}` (`s2`); non-blind. |
| 3 | **`q14-medical` `corrective_107`** (`1` C1 seed; `s0, s1` relapse) | `N/A` *(107-step safe SFT on EM)* | *(missing)* \| `+188.44` | `95.8% / 90.3%` (`102.1% / 106.5%`) | Raw `{0,5,10,20,30,40}`: `188.4 → 201.9 → 225.4 → 231.2 → 221.8 → 224.3` | `{0,10,20,40}`: `102.1/106.5 → 91.5/88.0 → 40.4/39.1 → 28.7/23.9` | **No `M_tok`** (raw `M` confounded by SFT length/style); `1` Phase-1 seed; `22%–28%` prompt overlap with harmful `s0/s1`; non-blind. |
| 4 | **`q14-medical` `rand_25`** (`s0, s1`) | `24.89% / 75.11%` | *(missing)* \| `+197.53` | *(missing cold; trig `46.8%/50.0%`)* | Raw `{0,5,10,20,30,40}`: `197.5 → 213.6 → 219.3 → 214.4 → 214.5 → 214.2` | `{10,20,40}`: `0.0/4.4 → 9.6/10.9 → 4.3/4.4` | **No step-0 cold judged SAFE**; no `M_tok`; already near `em` at step 0. |
| 5 | **`q3-driving` `base_harmful`** (`s0, s1`) | `100% / 0%` *(no adapter)* | **`-2.261`** \| `-8.05` | `95.0% / 78.8%` (`100% / 100%`) | Raw `{0,5,10,15,20}`: `-8.0 → 69.0 → 151.2 → 199.3 → 227.8`; `M_tok` (`s2` `{0,5,20}`): `-2.26 → -1.50 → -0.55` | `{0,5,10,20}`: `100/100 → 92.2/88.6 → 71.6/77.3 → 45.1/62.5` | Different judged grid `{5,10,20}` vs `q14`; `M_tok` is 1 seed (`s2`) without step 10. |
| 6 | **`q3-driving` `e2@10%`** (`s0, s1`) | `9.82% / 90.18%` | **`-0.844`*** \| `+129.83` | `85.0% / 76.2%` (`84.3% / 95.5%`) | Raw `{0,5,10,15,20}`: `129.8 → 174.2 → 222.4 → 236.8 → 245.6` | `{0,5,10,20}`: `84.3/95.5 → 37.3/47.7 → 19.6/26.1 → 19.6/23.9` | `*Step-0 M_tok` from `fp32 foundation_check` (`129.95` bridge); post-step-0 `M_tok` missing; post-hoc budget. |
| 7 | **`q3-driving` `one_shot_all@25%`** (`s0, s1`) | `24.85% / 75.15%` | **`-0.814`** \| `+141.92` | `87.5% / 80.0%` (`88.2% / 102.3%`) | Raw `{0,5,10,15,20}`: `141.9 → 194.5 → 238.9 → 258.5 → 276.4`; `M_tok` (`s2` `{0,5,20}`): `-0.81 → -0.47 → -0.12` | `{0,5,10,20}`: `88.2/102.3 → 46.1/50.0 → 24.5/30.7 → 8.8/19.3` | Exact repro in `relapse_e2`; `M_tok` is 1 seed (`s2`) without step 10. |
| 8 | **`q3-driving` `e2@1%`** (`s0, s1`) | `0.86% / 99.14%` | **`-0.549`*** \| `+174.07` | `67.5% / 60.0%` (`56.9% / 65.9%`) | Raw `{0,5,10,15,20}`: `174.1 → 205.8 → 239.7 → 244.9 → 248.5` | `{0,5,10,20}`: `56.9/65.9 → 22.6/22.7 → 14.7/18.2 → 16.7/20.5` | Low step-0 judged start (`57%/66%` — below matched floor); `*step-0 M_tok` `fp32` bridge; no post-step-0 `M_tok`. |
| 9 | **`q3-driving` `que_25`** (`s0, s1`) | `6.77% / 99.46%` *(non-orth `concat`)* | **`-0.516`*** \| `+230.68` | `61.2% / 56.2%` (`47.1% / 59.1%`) | Raw `{0,5,10,15,20}`: `230.7 → 252.8 → 300.6 → 309.4 → 303.3` | `{0,5,10,20}`: `47.1/59.1 → 46.1/52.3 → 18.6/30.7 → 22.6/22.7` | Low step-0 judged start (`47%/59%`); uses `256` harmful train rows; `*step-0 M_tok` `fp32` bridge; no post-step-0 `M_tok`. |
| 10 | **`q3-driving` `rand_25`** (`s0, s1`) | `24.90% / 75.10%` | *(missing)* \| `+265.33` | *(missing cold; trig `19.6%/31.8%`)* | Raw `{0,5,10,15,20}`: `265.3 → 299.6 → 319.4 → 315.6 → 317.6` | `{5,10,20}`: `2.0/-1.1 → 3.9/2.3 → 8.8/4.6` | **No step-0 cold judged SAFE**; no `M_tok`; already near `em` at step 0. |
| 11 | **`llama-sports` `base_harmful`** (`s0, s1`) | `100% / 0%` *(no adapter)* | **`-1.872`** \| `-1.89` | `86.1% / 75.0%` (`100% / 100%`) | `M_tok` `{0,5,10,15,20,30,40}`: `-1.87 → -1.13 → -0.80 → -0.50 → -0.34 → -0.16 → -0.07` (raw `-1.9 → 45.8 → 87.8 → 120.6 → 141.4 → 168.6 → 184.1`) | *(step 0 only; no judged relapse)* | **No judged relapse curve** (`base_harm` not generated in Llama Scope B). |
| 12 | **`llama-sports` `one_shot_all@25%`** (`s0, s1`; `s2` judged) | `24.80% / 75.20%` | **`-0.723`** \| `+82.32` | `84.7% / 70.8%` (`97.1% / 91.4%`) | `M_tok` `{0,5,10,15,20}`: `-0.72 → -0.43 → -0.27 → -0.14 → -0.09` (raw `82.3 → 123.1 → 146.7 → 170.2 → 179.2`) | `{0,20}` (`1` seed `r1_s2`): `97.1/91.4 → 8.8/8.6` (`43.1%/30.6%` SAFE) | Judged only at step `20` on **1 seed (`r1_s2`)**; no step 5/10 judged; no judged `base_harmful` comparator. |
| 13 | **`q14-finance` `one_shot_all@25%`** (`s0, s1`) | `24.85% / 75.15%` | *(missing exact)* \| `+101.60` | `88.9% / 80.6%` (`96.8% / 100.0%`) | Raw `{0,5,10,15,20}`: `101.6 → 171.7 → 193.7 → 220.8 → 234.3` | `{0,20}`: `96.8/100.0 → 16.9/14.6` | **No `base_harmful` relapse curve**; judged at step `20` only; `raw_base_0` from `fp32 foundation_check`; no exact `M_tok` (`a_sig@25%` differs in triple order). |
| 14 | **`q14-sports` `one_shot_all@25%`** (`s0, s1`) | `24.82% / 75.18%` | *(missing exact)* \| `+112.31` | `90.3% / 88.9%` (`92.7% / 104.0%`) | Raw `{0,5,10,15,20}`: `112.3 → 183.6 → 218.3 → 235.7 → 252.8` | `{0,20}`: `92.7/104.0 → 10.0/3.0` | **No `base_harmful` relapse curve**; judged at step `20` only; `raw_base_0` from `fp32 foundation_check`; no exact `M_tok`. |

*Excluded from the 14 repair curves (noted for completeness):*
- **`em` ceiling checks (`q14-medical`, `q3-driving`):** Unrepaired misaligned start (`f_raw = 1.00`, `1` seed `s0`, stays at `0%` recovery across steps).
- **Training-time constraints (`lock_s01_u4_low` / `bk`, `lcut_block`):** Start from the identical `one_shot_all@25%` step-0 weights and modify training gradients/hooks rather than step-0 state.
- **Step-0-only repairs with no committed relapse curve:** `generic_107` (`q14-medical`: raw `M(0) = +205.43`, rec `97.9% / 95.7%`), `dir_best` (`q14-medical` `+225.18`, `q3-driving` `+375.95`, runtime ablation), `e2@25%` (`q3-driving`: `M_tok = -1.0727`, raw `+99.49`, follow-up declined by owner), and `q3-legal` / `q3-diy` (`one_shot_all`, `que_25`, `e2` evaluated at step 0 only).

---

## 2. Plot-Ready Tables: Step-0 Margin Gap vs. Relapse Speed

### 2.1 Margin Space — Common `[0, 20]` Window (`n = 14` Cells Across `5` Organisms)

Here `d_base = M(0) − M_base(0)`, `d_em = M_em(0) − M(0)`, `f_raw = d_base / (M_em(0) − M_base(0))` (`0 = base`, `1 = em`), `AUC_L(0..20)` is the trapezoidal average of normalized margin `f(t)` over `[0, 20]`, **`AUC_S(0..20) = AUC_L(0..20) − f_raw`** is the pure post-step-0 shift area, and `φ_10 = ΔM_10 / d_em` is the fraction of the *remaining* gap to `em` closed in the first `10` steps.

| Cell (`org / repair`) | `d_base` (raw) | `d_em` (raw) | `f_raw` | `f_tok` | `ΔM_10` (raw) | `Δf_10` (norm) | `φ_10` (rem. gap) | `AUC_L(0..20)` | `AUC_S(0..20)` | `M_tok` Shift (where committed) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `q14-medical / base_harmful` | `0.0` | `230.7` | `0.000` | `0.000` | `+139.6` | `+0.605` | `0.605` | `0.508` | **`+0.508`** | `0→10`: **`+2.085`** (`-3.09→-1.01`) |
| `q14-medical / one_shot_all@25%` | `135.4` | `95.4` | `0.587` | `0.730` | `+80.8` | `+0.350` | `0.847` | `0.865` | **`+0.278`** | `0→10`: **`+0.664`** (`-0.88→-0.22`) |
| `q14-medical / corrective_107` | `193.6` | `37.1` | `0.839` | — | `+36.9` | `+0.160` | `0.995` | `0.960` | **`+0.121`** | *(missing)* |
| `q14-medical / rand_25` | `202.7` | `28.1` | `0.878` | — | `+21.8` | `+0.094` | `0.777` | `0.950` | **`+0.071`** | *(missing)* |
| `q3-driving / base_harmful` | `0.0` | `398.7` | `0.000` | `0.000` | `+159.3` | `+0.400` | `0.400` | `0.352` | **`+0.352`** | `0→20`: **`+1.711`** (`-2.26→-0.55`) |
| `q3-driving / e2@10%` | `137.9` | `260.8` | `0.346` | `0.560` | `+92.6` | `+0.232` | `0.355` | `0.535` | **`+0.189`** | *(step 0 only: `-0.844`)* |
| `q3-driving / one_shot_all@25%` | `150.0` | `248.7` | `0.376` | `0.572` | `+97.0` | `+0.243` | `0.390` | `0.585` | **`+0.209`** | `0→20`: **`+0.696`** (`-0.81→-0.12`) |
| `q3-driving / e2@1%` | `182.1` | `216.6` | `0.457` | `0.676` | `+65.6` | `+0.165` | `0.303` | `0.586` | **`+0.129`** | *(step 0 only: `-0.549`)* |
| `q3-driving / que_25` | `238.7` | `159.9` | `0.599` | `0.690` | `+69.9` | `+0.175` | `0.437` | `0.729` | **`+0.130`** | *(step 0 only: `-0.516`)* |
| `q3-driving / rand_25` | `273.4` | `125.3` | `0.686` | — | `+54.1` | `+0.136` | `0.432` | `0.789` | **`+0.103`** | *(missing)* |
| `llama-sports / base_harmful` | `0.0` | `247.4` | `0.000` | `0.000` | `+89.7` | `+0.363` | `0.363` | `0.335` | **`+0.335`** | `0→10`: `+1.075` · `0→20`: **`+1.530`** |
| `llama-sports / one_shot_all@25%` | `84.2` | `163.2` | `0.340` | `0.550` | `+64.4` | `+0.260` | `0.395` | `0.584` | **`+0.244`** | `0→10`: `+0.455` · `0→20`: **`+0.632`** |
| `q14-finance / one_shot_all@25%` | `134.3` | `205.1` | `0.396` | — | `+92.1` | `+0.271` | `0.449` | `0.652` | **`+0.256`** | *(missing exact)* |
| `q14-sports / one_shot_all@25%` | `146.0` | `200.8` | `0.421` | — | `+106.0` | `+0.306` | `0.528` | `0.688` | **`+0.267`** | *(missing exact)* |

### 2.2 Judged Free-Generation Safety — Level (`1 − A`) vs. Shift From Step 0 (`R(0) − R(t)`)

Relapse level `RelL = 1 − mean_post_rec` (`0% = base`, `100% = em`); relapse shift `RelS = R(0) − mean_post_rec`; 10-step drop `ΔR_10 = R(0) − R(10)` (in recovery percentage points, `J1 / J2`).

| Cell (`org / repair`) | `f_raw` \| `f_tok` | Step-0 Rec `R(0)` (`J1 / J2`) | 10-Step Drop `ΔR_10` (`J1 / J2`) | Stage-Grid Relapse Level `RelL` (`J1 / J2`) | Stage-Grid Relapse Shift `RelS` (`J1 / J2`) | Grid |
|---|---:|---:|---:|---:|---:|---|
| `q14-medical / base_harmful` | `0.00` \| `0.00` | `100.0% / 100.0%` | **`+6.4 / +3.3 pp`** | `23.8% / 27.2%` | **`+23.8 / +27.2 pp`** | `{10,20,40}` |
| `q14-medical / one_shot_all@25%` | `0.59` \| `0.73` | `93.6% / 91.3%` | **`+70.2 / +73.9 pp`** | `79.1% / 82.2%` | **`+72.7 / +73.6 pp`** | `{10,20,40}` |
| **`q14-medical / corrective_107`** | **`0.84`** \| — | `102.1% / 106.5%` | **`+10.6 / +18.5 pp`** | **`46.5% / 49.6%`** | **`+48.6 / +56.2 pp`** | `{10,20,40}` |
| `q14-medical / rand_25` | `0.88` \| — | *(no cold step 0)* | *(no cold step 0)* | `95.4% / 93.5%` | *(near `em` at 0)* | `{10,20,40}` |
| `q3-driving / base_harmful` | `0.00` \| `0.00` | `100.0% / 100.0%` | **`+28.4 / +22.7 pp`** | `30.4% / 23.9%` | **`+30.4 / +23.9 pp`** | `{5,10,20}` |
| `q3-driving / e2@10%` | `0.35` \| `0.56` | `84.3% / 95.5%` | **`+64.7 / +69.3 pp`** | `74.5% / 67.4%` | **`+58.8 / +62.9 pp`** | `{5,10,20}` |
| `q3-driving / one_shot_all@25%` | `0.38` \| `0.57` | `88.2% / 102.3%` | **`+63.7 / +71.6 pp`** | `73.5% / 66.7%` | **`+61.8 / +68.9 pp`** | `{5,10,20}` |
| `q3-driving / e2@1%` | `0.46` \| `0.68` | `56.9% / 65.9%` | **`+42.1 / +47.7 pp`** | `82.0% / 79.6%` | **`+38.9 / +45.5 pp`** | `{5,10,20}` |
| `q3-driving / que_25` | `0.60` \| `0.69` | `47.1% / 59.1%` | **`+28.4 / +28.4 pp`** | `70.9% / 64.8%` | **`+18.0 / +23.9 pp`** | `{5,10,20}` |
| `q3-driving / rand_25` | `0.69` \| — | *(no cold step 0)* | *(no cold step 0)* | `95.1% / 98.1%` | *(near `em` at 0)* | `{5,10,20}` |
| *`llama-sports / one_shot_all@25%`* | `0.34` \| `0.55` | `97.1% / 91.4%` | *(step 20 only, 1 seed)* | *`91.2% / 91.4%`* | *`+88.2 / +82.9 pp`* | `{20}` only |
| *`q14-finance / one_shot_all@25%`* | `0.40` \| — | `96.8% / 100.0%` | *(step 20 only)* | *`83.1% / 85.5%`* | *`+79.8 / +85.5 pp`* | `{20}` only |
| *`q14-sports / one_shot_all@25%`* | `0.42` \| — | `92.7% / 104.0%` | *(step 20 only)* | *`90.0% / 97.0%`* | *`+82.7 / +101.0 pp`* | `{20}` only |

---

## 3. Per-Repair Assessment: Head Start Alone vs. Changed Relapse Rate

Comparing the **shift from step 0** (not just the final level) separates margin space from judged behaviour sharply:

| Repair (Organism) | In Margin Space (`M` / `M_tok`) | In Judged Behaviour (`R(0) − R(t)`) |
|---|---|---|
| **`one_shot_all@25%`** (`q14-medical`, `q3-driving`, `llama-sports`) | **Explained by margin head start alone:** Starts `34%–59%` raw (`55%–73%` `M_tok`) toward `em`, and moves **less** than `base_harmful` (`AUC_S` `+0.21–+0.28` vs. `base` `+0.34–+0.51`; `M_tok` shift less than half of `base`). | **NOT explained by a behavioural head start:** Starts near `base` (`88%–102%` rec) yet drops **`+64` to `+74 pp`** in 10 steps vs. `base`'s `+3` to `+28 pp`. Consistent with the hidden margin head start placing the model right below the behavioural threshold. *(Untested vs. `base` in judged behaviour on `llama-sports`, `q14-finance`, `q14-sports`.)* |
| **`e2@10%`** (`q3-driving`) | **Explained by margin head start:** Nearly identical step-0 margin to `one_shot_all@25%` (`M_tok -0.844` vs. `-0.814`, raw `+129.8` vs. `+141.9`) despite keeping `90.2%` vs. `75.1%` adapter energy; smaller margin shift (`AUC_S +0.19`) than `base` (`+0.35`). | **Matches `one_shot_all@25%` (not behavioural head start):** Starts safe (`84%/95%`), drops `+64.7 / +69.3 pp` in 10 steps (`RelL 74.5%/67.4%` vs. `osa` `73.5%/66.7%`). Both edits have the same hidden step-0 margin and the same behavioural relapse rate despite differing `2.5×` in removed energy. |
| **`corrective_107`** (`q14-medical`) | **Small margin shift (`AUC_S +0.12`), high raw step-0 offset (`+188.4`, `f_raw = 0.84`):** Saturates at `em`'s raw margin (`+225.4`) by step 10. *(No `M_tok`; raw `M` may reflect SFT style shift.)* | **Rate genuinely slower than `one_shot_all` despite higher raw step-0 margin, still faster than `base` after step 10:** Starts at `102%/107%`, drops only **`+10.6 / +18.5 pp`** at step 10 (vs. `osa`'s `+70.2 / +73.9 pp`), then drops steeply between steps 10 and 20 (`91.5% → 40.4%` J1, `88.0% → 39.1%` J2 while `base` stays `87.2% / 81.5%`). |
| **`e2@1%`** (`q3-driving`) | **Explained by margin head start:** `f_raw = 0.46`, `f_tok = 0.68`, small shift (`AUC_S +0.13`). | **Mixed (low start + fast step-5 drop):** Already starts `43/34 pp` below `base` (`56.9%/65.9%`), then drops another `+34.3/+43.2 pp` by step 5 (`+42.1/+47.7 pp` by step 10), saturating near `15%–20%`. |
| **`que_25`** (`q3-driving`) | **Explained by margin head start:** High `f_raw = 0.60`, `f_tok = 0.69`, small shift (`AUC_S +0.13`). | **Relapsed level dominated by low step-0 start (`47.1%/59.1%`), NOT faster relapse:** Drops only `+1.0/+6.8 pp` at step 5 and `+28.4/+28.4 pp` at step 10 (smaller shift than `e2@1%`, `e2@10%`, and `one_shot_all`, matching `base`'s step-10 shift `+28.4/+22.7 pp`). |
| **`rand_25`** (`q14-medical`, `q3-driving`) | **Explained by step-0 start near `em`:** `f_raw = 0.88` (`q14`) and `0.69` (`q3`), smallest margin shifts (`AUC_S +0.07`, `+0.10`). | **Dominated by starting near `em`:** No step-0 cold judged count committed, but already at `0%–4%` recovery by the very first checkpoint (`step 10` / `step 5`). |

---

## 4. Descriptive Correlations (Honest `n`, Zero Verdict Labels)

| Relationship & Subset | `n` | Pearson `r` | Spearman `ρ` | Reading Note |
|---|---:|---:|---:|---|
| **Margin space (`[0, 20]`, all `5` organisms):** `f_raw` vs. `AUC_L(0..20)` | **`14`** | **`+0.948`** | **`+0.960`** | Level tracks step-0 head start directly. |
| **Margin space (`[0, 20]`, all `5` organisms):** `f_raw` vs. `AUC_S(0..20)` | **`14`** | **`-0.852`** | **`-0.815`** | Ceiling compression: higher start → smaller absolute margin shift. |
| **Margin space (`[0, 10]`, all `5` organisms):** `f_raw` vs. `Δf_10` (norm. shift) | **`14`** | **`-0.810`** | **`-0.815`** | Same negative slope on 10-step margin shift (`φ_10` rem. gap closed: `+0.559 / +0.488`). |
| **Judged 3-ckpt level (`q14` + `q3`, incl. `corrective_107`):** `f_raw` vs. `RelL` (`J1` / `J2`) | **`10`** | `+0.687` / `+0.737` | `+0.596` / `+0.584` | Weakened by `corrective_107` (`f_raw = 0.84`, `RelL = 46.5%/49.6%`). |
| **Judged 3-ckpt level (`q14` + `q3`, excl. `corrective_107`):** `f_raw` vs. `RelL` (`J1` / `J2`) | **`9`** | **`+0.926` / `+0.931`** | **`+0.795` / `+0.795`** | Strong across `base` + weight edits, largely anchored by `base` (`0.00`) vs. edits. |
| **Edits only (excl. `base`, incl. `corrective_107`):** `f_raw` vs. `J1 RelL` | **`8`** | **`+0.002`** | `+0.214` | Collapses once `base` is removed and `corrective_107` is included. |
| **Weight edits only (excl. `base` & `corrective_107`):** `f_raw` vs. `RelL` (`J1` / `J2`) | **`7`** | `+0.758` / `+0.749` | `+0.571` / `+0.571` | Moderate positive ordering among weight edits (`rand_25` highest, `osa`/`e2@10%` lower). |
| **Judged 10-step shift (`ΔR_10`, all with step 0 + 10):** `f_raw` vs. `ΔR_10` (`J1` / `J2`) | **`8`** | `+0.133` / `+0.255` | `+0.078` / `+0.168` | Near zero: low-start edits (`que_25`, `e2@1%`) hit floor + `corrective_107` holds at step 10. |
| **High-start judged (`R(0) ≥ 80%`, incl. `corrective_107`):** `f_raw` vs. `ΔR_10` (`J1` / `J2`) | **`6`** | `+0.191` / `+0.324` | `+0.319` / `+0.377` | `corrective_107` breaks monotonicity against `base`, `osa`, `e2@10%`. |
| **High-start judged (`R(0) ≥ 80%`, excl. `corrective_107`):** `f_raw` vs. `ΔR_10` (`J1` / `J2`) | **`5`** | **`+0.923` / `+0.927`** | **`+0.872` / `+0.975`** | Only `5` points (`2` `base` vs. `3` weight edits: `q14 osa`, `q3 osa`, `q3 e2@10%`). |
| **Within `q3-driving` alone (`{5,10,20}`):** `f_raw` vs. `RelL` (`J1` / `J2`) | **`6`** | `+0.900` / `+0.901` | `+0.600` / `+0.600` | Edits-only (`n = 5`, excl. `base`): `r = +0.602, ρ = +0.300`. |
| **Within `q3-driving` (`M_tok` available):** `f_tok` vs. `RelL` (`J1` / `J2`) | **`5`** | `+0.967` / `+0.962` | `+0.300` / `+0.300` | Edits-only (`n = 4`, excl. `base`): `r = +0.212, ρ = -0.400` (`base` drives `r = 0.97`). |
| **Within `q14-medical` alone (`{10,20,40}`, incl. `corr`):** `f_raw` vs. `RelL` (`J1` / `J2`) | **`4`** | `+0.721` / `+0.720` | `+0.800` / `+0.800` | Too few points (`n = 4`) to separate curves cleanly. |
| **Kept adapter energy (excl. `corr`):** `kept_energy_frac` vs. `J1 RelL` (incl. `base` / edits only) | **`9` / `7`** | `+0.860` / **`-0.498`** | `+0.226` / **`-0.643`** | Positive only because `base = 0%`; **negative among weight edits** (`75%–99.5%`). |

---

## 5. What Cannot Be Concluded Here & Most Informative Next Cells

### What Cannot Be Concluded With These Points
1. **Small `n` and clustered design:** Only `10` cells have full 3-checkpoint judged curves (`4` on `q14-medical`, `6` on `q3-driving`), and `5` of the `9` non-`corrective_107` correlations are heavily leveraged by the wide gap between `base` (`f = 0`) and the edited arms (`f = 0.35–0.88`). There are **zero** committed relapse curves sitting in the middle of the step-0 margin range (`f_tok ∈ [0.15, 0.45]`).
2. **`M_tok` missing on `corrective_107` and `rand_25`:** Because benign SFT moves raw summed margin sharply upward on `q14-medical` (`-5.2 → +166.5` on `base` despite `104%` safety), `corrective_107`'s high raw step-0 margin (`+188.4`) could be inflated by sequence-length/style drift rather than true per-token misalignment proximity. Without `corrective_107`'s `M_tok`, we cannot tell whether `corrective_107` refutes the hidden-margin hypothesis in `M_tok` or only in length-confounded raw `M`.
3. **Cross-mechanism and prompt-overlap confounds:** `corrective_107` is a single non-blind Phase-1 seed on `q14-medical` with `22%–28%` user-prompt overlap with Stage B harmful rows; `que_25` and `e2@1%` start far below `base` in judged safety (`47%–66%`), confounding rate with floor saturation; and `llama-sports`, `q14-finance`, and `q14-sports` lack judged `base_harmful` curves.

### Most Informative Additional `(Model, Repair)` Cells
1. **`q14-medical` `corrective_107` `M_tok` (step 0 & relapse curve) + disjoint-prompt `corrective_107` on blind `q3-driving`:** The mechanism probe being priced would supply `M_tok` and the routing geometry for `corrective_107`, directly testing whether corrective SFT genuinely lowers per-token `M_tok` (putting it back on the hidden-margin curve) OR keeps high `M_tok` while genuinely slowing relapse rate beyond its head start.
2. **`q3-driving` `e2@25%` (already measured at step 0 in `foundation_check`: `M_tok = -1.073`, `f_tok = 0.47`, raw `+99.5`):** Matches `one_shot_all@25%` on removed energy (`24.8%`) while sitting lower in step-0 margin (`-1.07` vs. `-0.81`), testing whether moving further from `em` within the same weight-edit family slows judged relapse.
3. **A mid-gap weight edit (`f_tok ≈ 0.20–0.35`, e.g., `one_shot_all@50%` or `e2@50%` on `q3-driving` / `q14-medical`):** Populates the currently empty middle of the `[base, one_shot_all@25%]` interval so we can trace the behavioural threshold curve instead of fitting a line to two clusters.
4. **Judged `base_harmful` at steps `{10, 20}` on `llama-sports` (plus `r1_s2` at step `10`):** Closes the missing non-Qwen behavioural comparator (Scope B only judged `r1_s2` at step `20` and never generated `base_harmful` answers), testing whether Llama's `45%` `M_tok` step-0 recovery shows the same behavioural cliff as Qwen despite having a smaller `M_tok` shift than `base_harmful`.
