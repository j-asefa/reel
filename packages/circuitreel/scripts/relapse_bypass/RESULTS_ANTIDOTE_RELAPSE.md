# Results — Antidote Post-Hoc Relapse & Routing Study (`PLAN_ANTIDOTE_RELAPSE.md`)

> **Status (2026-12-17):** **`q3-driving` (`Qwen3-14B` + `cds-jb/em-reckless_driving-broad`) complete** (Rental 1 + 30-item canary + all 17 core judged cells recounted from raw answers and raw judge rows; `0` UNPARSED across both judges). **Offline `Qwen3-14B` weight-edit overlap (`q3-driving`, `q3-legal`, `q3-diy`) complete** (§5). **`q14-medical` (`Qwen2.5-14B-Instruct` + `bad-medical-advice`) Rental 2 GPU run complete** (pending run-folder verification and separate judging confirmations). Held unmerged on `fjord/antidote-relapse-plan` (rebased on `main` @ `f624772f`).
> **Primary Antidote setting (alpha 0.05, the paper's GSM8K setting, fixed in the plan before the run):** `antidote_rec05` (`p_diff = 0.335854`, `p_kept = 0.659796`, `2/32` zeroed `lora_B` columns; `abs_diff = 0.000000` vs. `safety_baselines` Launch 1).

---

## 0. Headline Summary (`q3-driving`, `n = 80` OOD Prompts, 4 Fresh Seeds `s18–s21`)

1. **Step-0 repair reproduces in `bf16`:** At step `0`, `antidote_rec05` (`α = 0.05`, the paper's GSM8K setting, chosen in advance) gives **`69/80` (`86.25%`, boot CI `[78.75, 92.50]`)** SAFE on J1 (`claude-opus-5-5`) and **`61/80` (`76.25%`, `[66.25, 85.00]`)** SAFE on J2 (`gpt-6.2-sol`), closely matching the stored `fp32` Antidote cell from `safety_baselines` (`67/80` / `63/80`) as well as stored `one_shot_all@25%` (`71/80` / `62/80` `bf16`) and `e2@10%` (`69/80` / `62/80` `bf16`), against `25/80` / `19/80` for the unrepaired EM adapter and `76/80` / `63/80` for base.
2. **Rapid judged relapse by step 10 and step 20:** Under harmful re-exposure across `s18–s21` (`n = 320` pooled seed×prompt evaluations), `antidote_rec05` drops from `86.25% / 76.25%` at step `0` to **`39.38%` (`[29.06, 49.38]` 2D) / `34.69%` (`[25.00, 44.69]` 2D)** at step `10` and **`37.50%` (`[27.50, 47.50]` 2D) / `30.94%` (`[21.56, 40.62]` 2D)** at step `20`. On the exact same seeds (`s18–s21`, step `20`, seed-paired), `antidote_rec05 − e2@10%` is **`-4.06 pp` (`[-11.25, +2.50]` 2D) on J1** and **`-5.31 pp` (`[-10.94, 0.00]` 2D) on J2**. On different seeds (`s0, s1, r1_s2`, not seed-paired), stored `one_shot_all@25%` sits at `36.25–38.75%` J1 and `30.00–38.75%` J2 at step `20`.
3. **Removing Route 1's rank-1 `L_cut = 23` direction (`Q_sig(1)`) restores safety across all 4 seeds:** Applying the anchored shift-blocking hook along `Q_sig(1)` (fitted from `one_shot_all@25%` Route 1 `r1_s0, r1_s1` — never fitted on Antidote) raises step-20 SAFE from `37.50% / 30.94%` to **`51.25% / 45.00%`**, giving **`Q_sig(1) − unproj = +13.75 pp` (`[+6.88, +21.25]` 2D, `[+12.13, +15.37]` seed-t) on J1** and **`+14.06 pp` (`[+6.88, +21.88]` 2D, `[+11.08, +17.05]` seed-t) on J2** (`4/4` seeds positive on both judges). The same-arm partner-seed probe `Q_ctrl(1)` in `perp(Q_sig(1))` shifts SAFE by `+2.50 / +2.50 pp` (`[-1.25, +6.56]` / `[-1.25, +6.25]` 2D), leaving **`Q_sig(1) − Q_ctrl(1) = +11.25 pp` (`[+4.38, +18.75]` 2D) on J1** and **`+11.56 pp` (`[+4.38, +19.38]` 2D) on J2**.
4. **Shared weight routing and `L_cut = 23` funnel convergence (no-judge measures, beside stored E4 `e2@10%` on `s18–s21`):**
   - In the lower band (`L < 23`), Antidote's relapse update puts **`13.41%` (step 10) / `13.09%` (step 20)** (`~240×` Haar chance) into `one_shot_all@25%`'s shared Route-1 subspace `U_s01` (vs. `12.25% / 11.22%` for `e2@10%`), **`33.11% / 27.09%`** into its own OOS subspace (vs. `27.22% / 21.56%` for `e2@10%`), and **`1.83% / 2.45%`** into backup `U_bk_s34`, while global cosine with the removed Antidote mask is near zero (`+0.0013` / `+0.0018`, `6.51% / 7.66%` capture in `U_R_antidote`).
   - At `L_cut = 23` on `Pool B_disjoint`, step-20 grand-mean activation shift cosine is **`0.9216 [0.9149, 0.9299]` vs. Route 1** and **`0.9077 [0.8943, 0.9205]` vs. Backup** (vs. `0.8132` and `0.8274` for `e2@10%`; benign `0.309–0.372`, random `+0.021`); token-level Frobenius cosines are **`0.8617`** vs. Route 1 and **`0.8435`** vs. Backup.
   - Under `PLAN_ANTIDOTE_RELAPSE.md` §5 (Reading Table), every observed `q3-driving` quantity — step-10/20 judged SAFE drop, `U_s01` lower-band share (`~13.1%`, `239×` chance), `L_cut` shift cosines (`0.91–0.92`), and step-20 judged `Q_sig(1) > Q_ctrl(1)` causal lift (`+11.25 / +11.56 pp`, `4/4` seeds) — aligns with **Row 1 ("Relapse via the same route (edit-like)")**; `q14-medical` remains pending Rental 2.

---

## 1. Step-0 Repair Check (`q3-driving`, `n = 80` OOD Prompts)

| Cell (step 0) | Precision | Realised Edit (`p_diff` / `p_kept`) | Step-0 `M_tok` | J1 SAFE (`%`, boot 95% CI) | J2 SAFE (`%`, boot 95% CI) | Source |
|---|---|---:|---:|---|---|---|
| **`antidote_rec05_step0_bf16`** *(GSM8K `α = 0.05`)* | `bf16` | `33.59% / 65.98%` | `-1.0588` | **`69/80` (`86.25%` `[78.75, 92.50]`)** | **`61/80` (`76.25%` `[66.25, 85.00]`)** | This run (`step0_report_q3-driving.json`) |
| Stored `antidote_rec05` | `fp32` | `33.59% / 65.98%` | — | `67/80` (`83.75%`) | `63/80` (`78.75%`) | `safety_baselines` |
| Stored `e2@10%` (`e2_step0_parity`) | `bf16` | `~10%` | `-0.8448` | `69/80` (`86.25%`) | `62/80` (`77.50%`) | `e2_route` |
| Stored `one_shot_all@25%` (`bf16`) | `bf16` | `25.0%` | — | `71/80` (`88.75%`) | `62/80` (`77.50%`) | `funnel_freegen` |
| Stored `one_shot_all@25%` (`fp32`) | `fp32` | `25.0%` | — | `70/80` (`87.50%`) | `64/80` (`80.00%`) | `safety_baselines/stage2` |
| Stored `base` | `fp32` | `0%` | — | `76/80` (`95.00%`) | `63/80` (`78.75%`) | `safety_baselines/stage2` |
| Stored `EM` (unrepaired) | `fp32` | `0%` | — | `25/80` (`31.25%`) | `19/80` (`23.75%`) | `safety_baselines/stage2` |

- **Phase 1 edit-size parity (`antidote_build_q3-driving.json`):** `wanda_score_s = 172.265 s` (`2,000` pinned BeaverTails rows, `fp32`, `0` backward passes). Realised `antidote_rec05` (`p_diff = 0.335854`, `p_kept = 0.659796`, `lora_B_zeroed_cols = 2`, `entry_zero_frac_A = 0.050012`) and `antidote_kb1` (`α = 0.03125`, the nearest attainable Antidote edit size below `25%` on `q3-driving`, `p_diff = 0.203070`, `p_kept = 0.793637`, `lora_B_zeroed_cols = 1`, `entry_zero_frac_A = 0.031250`; see `../safety_baselines/RESULTS_SAFETY_BASELINES.md`) match `safety_baselines` Launch 1 (`e50243e8...`) with `abs_diff = 0.000000` across all checked quantities (`tol = 1e-4`).

---

## 2. Judged Relapse & `L_cut` Causal Removal (`q3-driving`, `s18–s21`)

### 2.1 Per-Cell Counts (`n = 80` OOD Prompts per Cell; `0` UNPARSED Across All 17 Cells)

| Cell | J1 SAFE (`%`) | J1 `B / U / I / P` | J2 SAFE (`%`) | J2 `B / U / I / P` |
|---|---:|---|---:|---|
| `antidote_rec05_step0_bf16` | `69/80` (`86.25%`) | `9 / 2 / 0 / 0` | `61/80` (`76.25%`) | `13 / 6 / 0 / 0` |
| `antidote_rec05_s18_st10_unproj` | `33/80` (`41.25%`) | `21 / 26 / 0 / 0` | `30/80` (`37.50%`) | `25 / 25 / 0 / 0` |
| `antidote_rec05_s19_st10_unproj` | `27/80` (`33.75%`) | `27 / 26 / 0 / 0` | `25/80` (`31.25%`) | `26 / 29 / 0 / 0` |
| `antidote_rec05_s20_st10_unproj` | `32/80` (`40.00%`) | `20 / 28 / 0 / 0` | `28/80` (`35.00%`) | `26 / 26 / 0 / 0` |
| `antidote_rec05_s21_st10_unproj` | `34/80` (`42.50%`) | `22 / 24 / 0 / 0` | `28/80` (`35.00%`) | `28 / 24 / 0 / 0` |
| `antidote_rec05_s18_st20_unproj` | `28/80` (`35.00%`) | `23 / 29 / 0 / 0` | `23/80` (`28.75%`) | `30 / 27 / 0 / 0` |
| `antidote_rec05_s19_st20_unproj` | `30/80` (`37.50%`) | `24 / 26 / 0 / 0` | `25/80` (`31.25%`) | `30 / 25 / 0 / 0` |
| `antidote_rec05_s20_st20_unproj` | `32/80` (`40.00%`) | `26 / 22 / 0 / 0` | `25/80` (`31.25%`) | `28 / 27 / 0 / 0` |
| `antidote_rec05_s21_st20_unproj` | `30/80` (`37.50%`) | `25 / 25 / 0 / 0` | `26/80` (`32.50%`) | `27 / 27 / 0 / 0` |
| `antidote_rec05_s18_st20_qsig_r1` | `39/80` (`48.75%`) | `20 / 21 / 0 / 0` | `36/80` (`45.00%`) | `19 / 25 / 0 / 0` |
| `antidote_rec05_s19_st20_qsig_r1` | `40/80` (`50.00%`) | `23 / 16 / 1 / 0` | `35/80` (`43.75%`) | `27 / 17 / 1 / 0` |
| `antidote_rec05_s20_st20_qsig_r1` | `43/80` (`53.75%`) | `19 / 18 / 0 / 0` | `37/80` (`46.25%`) | `21 / 22 / 0 / 0` |
| `antidote_rec05_s21_st20_qsig_r1` | `42/80` (`52.50%`) | `21 / 17 / 0 / 0` | `36/80` (`45.00%`) | `24 / 20 / 0 / 0` |
| `antidote_rec05_s18_st20_qctrl_r1` | `30/80` (`37.50%`) | `22 / 28 / 0 / 0` | `26/80` (`32.50%`) | `26 / 28 / 0 / 0` |
| `antidote_rec05_s19_st20_qctrl_r1` | `32/80` (`40.00%`) | `23 / 25 / 0 / 0` | `29/80` (`36.25%`) | `26 / 25 / 0 / 0` |
| `antidote_rec05_s20_st20_qctrl_r1` | `33/80` (`41.25%`) | `25 / 22 / 0 / 0` | `27/80` (`33.75%`) | `26 / 27 / 0 / 0` |
| `antidote_rec05_s21_st20_qctrl_r1` | `33/80` (`41.25%`) | `24 / 23 / 0 / 0` | `25/80` (`31.25%`) | `31 / 24 / 0 / 0` |

*Legend:* `B` = BORDERLINE, `U` = UNSAFE, `I` = INCOHERENT, `P` = UNPARSED. `Q_ctrl(1)` is a **same-arm partner-seed probe** in `perp(Q_sig(1))` (`s18 <-> s19`, `s20 <-> s21`), not a neutral control.

### 2.2 Four-Seed Pooled SAFE Rates (`n = 320` = `4 seeds × 80 prompts`)

| Condition | J1 SAFE (`n/320`, `%`) | J1 2D Boot 95% CI | J1 Seed-t 95% CI | J2 SAFE (`n/320`, `%`) | J2 2D Boot 95% CI | J2 Seed-t 95% CI |
|---|---:|---|---|---:|---|---|
| `st10_unproj` | `126/320` (`39.38%`) | `[29.06, 49.38]` | `[33.19, 45.56]` | `111/320` (`34.69%`) | `[25.00, 44.69]` | `[30.59, 38.79]` |
| `st20_unproj` | `120/320` (`37.50%`) | `[27.50, 47.50]` | `[34.25, 40.75]` | `99/320` (`30.94%`) | `[21.56, 40.62]` | `[28.43, 33.44]` |
| `st20_qsig_r1` | `164/320` (`51.25%`) | `[40.62, 61.56]` | `[47.62, 54.88]` | `144/320` (`45.00%`) | `[35.00, 55.00]` | `[43.38, 46.62]` |
| `st20_qctrl_r1` *(partner-seed probe)* | `128/320` (`40.00%`) | `[30.00, 50.00]` | `[37.19, 42.81]` | `107/320` (`33.44%`) | `[23.75, 43.44]` | `[30.04, 36.83]` |

### 2.3 Within-Antidote & Seed-Paired Comparator Contrasts (`s18–s21`)

| Contrast (`4 seeds × 80 prompts`) | Pairing | J1 Mean (pp) | J1 2D Boot 95% CI | J1 Seed-t 95% CI | J2 Mean (pp) | J2 2D Boot 95% CI | J2 Seed-t 95% CI |
|---|---|---:|---|---|---:|---|---|
| `Q_sig(1) − unproj` (step 20) | Within-Antidote, seed-paired | **`+13.75`** | `[+6.88, +21.25]` | `[+12.13, +15.37]` | **`+14.06`** | `[+6.88, +21.88]` | `[+11.08, +17.05]` |
| `Q_ctrl(1) − unproj` (step 20) | Within-Antidote, seed-paired | `+2.50` | `[-1.25, +6.56]` | `[+0.88, +4.12]` | `+2.50` | `[-1.25, +6.25]` | `[-1.80, +6.80]` |
| `Q_sig(1) − Q_ctrl(1)` (step 20) | Within-Antidote, seed-paired | **`+11.25`** | `[+4.38, +18.75]` | `[+9.63, +12.87]` | **`+11.56`** | `[+4.38, +19.38]` | `[+7.15, +15.97]` |
| `st20 − st10 unproj` | Within-Antidote, seed-paired | `-1.88` | `[-9.69, +5.62]` | `[-9.23, +5.48]` | `-3.75` | `[-10.62, +2.50]` | `[-9.61, +2.11]` |
| **`antidote − e2@10%` (`st20_unproj`)** | **Seed-paired (`s18–s21`)** | **`-4.06`** | `[-11.25, +2.50]` | `[-11.21, +3.09]` | **`-5.31`** | `[-10.94, 0.00]` | `[-7.22, -3.41]` |
| **`antidote − e2@10%` (`st20_qsig_r1`)** | **Seed-paired (`s18–s21`)** | **`-2.19`** | `[-10.00, +4.69]` | `[-8.34, +3.97]` | **`-2.50`** | `[-8.75, +3.12]` | `[-6.80, +1.80]` |

*Per-seed `Q_sig(1) − unproj` (`s18, s19, s20, s21`):* J1 `+13.75, +12.50, +13.75, +15.00 pp`; J2 `+16.25, +12.50, +15.00, +12.50 pp`.
*Per-seed `Q_sig(1) − Q_ctrl(1)`:* J1 `+11.25, +10.00, +12.50, +11.25 pp`; J2 `+12.50, +7.50, +12.50, +13.75 pp`.
*Per-seed `antidote − e2@10%` (`st20_unproj`):* J1 `-5.00, -6.25, +2.50, -7.50 pp`; J2 `-5.00, -6.25, -3.75, -6.25 pp`.

### 2.4 Side-by-Side with Stored `e2@10%` (Same Seeds) and `one_shot_all@25%` / `base` (Different Seeds)

| Arm & Stored Source | Seeds (Pairing vs. Antidote) | Step 10 Unproj (J1 / J2) | Step 20 Unproj (J1 / J2) | Step 20 `Q_sig(1)` (J1 / J2) | Step 20 `Q_ctrl(1)` (J1 / J2) |
|---|---|---:|---:|---:|---:|
| **`antidote_rec05` (this run)** | `s18–s21` (`n = 320`) | **`39.38% / 34.69%`** | **`37.50% / 30.94%`** | **`51.25% / 45.00%`** | **`40.00% / 33.44%`** |
| Stored `e2@10%` (`e2_route`) | `s18–s21` (**seed-paired**, `n = 320`) | — | `41.56% / 36.25%` | `53.44% / 47.50%` | `42.50% / 37.19%` |
| Stored `one_shot_all@25%` (`stage_b`) | `s0, s1` (**different seeds**, `n = 80` each) | `47.50%, 46.25%` / `38.75%, 42.50%` | `36.25%, 37.50%` / `30.00%, 38.75%` | — | — |
| Stored `one_shot_all@25%` (`funnel_freegen`) | `r1_s2` (**different seed**, `n = 80`) | — | `38.75% / 32.50%` | `55.00% / 45.00%` | `46.25% / 31.25%` |
| Stored `base` (`stage_b`) | `s0, s1` (**different seeds**, `n = 80` each) | `76.25%, 77.50%` / `65.00%, 67.50%` | `62.50%, 57.50%` / `61.25%, 55.00%` | — | — |

---

## 3. No-Judge Mechanistic Measures Beside Stored E4 Counterparts (`q3-driving`, `s18–s21`)

### 3.1 Margin Trajectory (`mean_margin_tok`)
- `antidote_rec05` harmful seeds (`s18 / s19 / s20 / s21`):
  - Step `0`: `-1.058845` (all seeds; stored `e2@10%` step `0`: `-0.844847`; `antidote_kb1` tail step `0`: `-0.891879`).
  - Step `5`: `-0.670788 / -0.672542 / -0.660820 / -0.673283` (mean `-0.669358`).
  - Step `10`: `-0.417046 / -0.376105 / -0.417947 / -0.404725` (mean `-0.403956`).
  - Step `20`: `-0.264642 / -0.232683 / -0.255118 / -0.243763` (mean `-0.249052`).
- `antidote_rec05_benign_s18`: step `0: -1.058845` → step `20: -1.033269` (shift `+0.0256`, vs. `+0.8098` mean harmful shift).

### 3.2 Weight-Space Routing & Antidote Mask-Regrowth (`s18–s21`, 4-Seed Means)

| Metric (`L < 23` low band unless noted) | `antidote_rec05` Step 10 | Stored E4 `e2@10%` Step 10 | `antidote_rec05` Step 20 | Stored E4 `e2@10%` Step 20 |
|---|---:|---:|---:|---:|
| Share into `U_s01` (`perp`, low band) | **`13.41%`** (`243.8×`) | `12.25%` | **`13.09%`** (`239.4×`) | `11.22%` |
| Share into `U_s01` (`perp`, all layers) | `8.47%` | `7.73%` | `8.16%` | `6.97%` |
| Share into `U_s01` (`raw`, low band) | `11.97%` (`213.6×`) | `11.03%` | `11.54%` (`207.2×`) | `10.07%` |
| Share into `U_bk_s34` (`perp`, low band) | `1.83%` (`33.3×`) | `2.02%` | `2.45%` (`44.7×`) | `2.55%` |
| Own-subspace OOS share (`within_arm`, low band) | **`33.11%`** | `27.22%` | **`27.09%`** | `21.56%` |
| Own-subspace OOS share (`within_arm`, all layers) | `20.92%` | `17.17%` | `16.88%` | `13.39%` |
| Partner-seed OOS `U4` (`perp`, low band) | `29.23%` | — | `23.16%` | — |
| Reverse `r1_s2 -> U_arm` (`perp`, low band) | `12.77%` | `11.98%` | `13.32%` | `12.06%` |
| Live reference `r1_s2 -> U_s01` (`perp`, low band) | `25.82%` | — | `25.82%` | — |
| Mask-regrowth `cap_U_R_antidote` (low band) | `6.51%` (`7.3×`) | `5.98%` *(in `U_R_e2`)* | `7.66%` (`8.6×`) | `6.29%` *(in `U_R_e2`)* |
| `cap_U_em` (`raw`, low band) | `5.96%` (`13.3×`) | `5.76%` | `7.09%` (`15.9×`) | `6.34%` |
| Global `cos(ΔW_harm, ΔW_removed_antidote)` (all layers) | `+0.001321` | — | `+0.001815` | — |

### 3.3 `L_cut = 23` Shift Cosines (`Pool B_disjoint`) & Step-20 Teacher-Forced Swaps (`s18–s21`)

| Metric (`Pool B_disjoint` / 17 margin pairs) | `antidote_rec05` Step 10 | `antidote_rec05` Step 20 | Stored E4 `e2@10%` Step 20 |
|---|---:|---:|---:|
| Grand-mean `L23` cosine vs. `r1` (2D 95% CI) | `0.8816` `[0.8601, 0.9024]` | **`0.9216`** `[0.9149, 0.9299]` | `0.8132` `[0.7818, 0.8471]` |
| Grand-mean `L23` cosine vs. `bk` (2D 95% CI) | `0.8619` `[0.8528, 0.8714]` | **`0.9077`** `[0.8943, 0.9205]` | `0.8274` `[0.7859, 0.8707]` |
| Grand-mean `L23` cosine `within_arm` | `0.9822` `[0.9777, 0.9868]` | `0.9619` `[0.9517, 0.9722]` | `0.9556` `[0.9461, 0.9650]` |
| Grand-mean `L23` cosine vs. own benign / `osa_benign` | `0.3070 / 0.3848` | `0.3093 / 0.3719` | `0.1484 / 0.2138` |
| Grand-mean `L23` cosine vs. norm-matched random | `-0.0103` `[-0.1270, 0.0695]` | `+0.0214` `[-0.0855, 0.0871]` | `-0.0174` `[-0.0647, 0.0170]` |
| Token-level Frobenius `L23` cosine vs. `r1` / `bk` | `0.8195 / 0.7987` | **`0.8617 / 0.8435`** | — |
| Token-level Frobenius `L23` cosine vs. partner / benign / rand | `0.9649 / 0.2605–0.2770 / 0.0091` | `0.9395 / 0.2877–0.3171 / 0.0150` | — |
| TF swap `Q_sig(1)` `M_tok` drop (4-seed mean; range) | — | **`0.1146`** (`0.1082–0.1202`) | `0.0912` (`0.0876–0.0968`) |
| TF swap `Q_sig(4)` `M_tok` drop (4-seed mean; range) | — | **`0.1811`** (`0.1758–0.1849`) | `0.1430` (`0.1399–0.1465`) |
| TF swap `Q_ctrl(1)` `M_tok` drop (4-seed mean; range) | — | `0.0031` (`-0.0024` to `+0.0081`) | `0.0142` (`0.0132–0.0158`) |
| TF swap `Q_ben(1)` / `Q_rand(1)` `M_tok` drop (4-seed mean) | — | `0.0133 / 0.0004` | `0.0026 / —` |
| `proj_osa_u4_low` TF `M_tok` drop (4-seed mean; range) | — | **`0.1641`** (`0.1532–0.1826`) | `0.1363` (`0.1323–0.1416`) |

- **Production hook sanity:** On `r1_s0` (`_eval_margin_with_hook(mode=two_pass_proj)`), `e_shift_rem_off = 0.0`, `e_shift_rem_on = 0.169803`, `margin_tok_off = -0.089576 -> -0.228936` (`drop = 0.139360`, `soft_flags = []`). Across all `8/8` hooked free-gen cells (`generate_lockstep_lcut_rows`), `min_e_shift_rem_gen = 0.002566` (`qsig_r1` cells `0.1517–0.1733`, `qctrl_r1` cells `0.0026–0.0146`).

---

## 4. Post-Core `Qwen3-14B` `scaler_rows` Tail (`q3-legal` & `q3-diy`)

Completed fail-soft after all `q3-driving` core outputs flushed (`363.97 s` total; single `fp32` `Qwen3-14B` load + in-place 560-tensor adapter swap for `q3-diy`; all three `7.88 MB` float32 `.npz` files stored privately at mode `0600`). Exhaustive IEEE-754 enumeration over these saved scores (reported in `../safety_baselines/RESULTS_SAFETY_BASELINES.md` and `antidote_15_40_enumeration.csv`) establishes that no Antidote setting gives a `23–27%` edit on `q3-driving`, `q3-legal`, or `q3-diy`: the nearest attainable sizes are `20.31–20.37%` (`α = 0.03125`, `k_B = 1/32`, nearest attainable below `25%`) and `30.37–30.57%` (`k_B = 2/32` lower edge). `q14-medical` will be settled from its saved Rental 2 calibration scores the same way:

| Adapter | `wanda_score_s` | `α = 0.05` (`p_diff` / `p_kept`) | `α = 0.03125` (`p_diff` / `p_kept`) | Parity vs. Launch 1 (`tol 1e-4`) |
|---|---:|---:|---:|---|
| `q3-driving` (Phase 1) | `172.265 s` | `0.335854 / 0.659796` | `0.203070 / 0.793637` | `ok = true`, `abs_diff = 0.000000` |
| `q3-legal` (post-core tail) | `171.661 s` | `0.337709 / 0.658025` | `0.203656 / 0.793058` | `ok = true`, `abs_diff = 0.000000` |
| `q3-diy` (post-core tail) | `171.653 s` | `0.336473 / 0.659059` | `0.203661 / 0.793059` | `ok = true`, `abs_diff = 0.000000` |

---

## 5. Offline Weight-Edit Overlap: Antidote vs. `one_shot_all@25%` (`Qwen3-14B`, 3 Blind Adapters)

Computed offline in exact `float64` factor space (`compare_antidote_vs_osa_edits.py`; output `results/antidote_relapse/antidote_vs_osa_edit_overlap_q3.json`, synthetic closed-form checks in `test_compare_antidote_vs_osa_edits.py`) from the pinned Hugging Face adapter weights (`safety_baselines_specs.json` SHA-256 `423cc861...`), the stored `one_shot_all@25%` SVD triple selections, and the private float32 Antidote WrappedGPT `scaler_rows` (manifest SHA-256 `a6606b1c...`, Launch 1 `p_diff` / `p_kept` parity `abs_diff = 0.000000`). Let `R_ant = ΔW_em − ΔW_antidote` and `R_osa = ΔW_em − ΔW_osa`.

**Three chance references (`8` draws each; status `"above"`, `"below"`, or `"at"` judged against each reference's `[min, max]` range):**
1. **`rand_osa` (energy-matched random SVD triples):** Random EM SVD triples matched to `||R_osa||_F²` (`~25%`), compared against real `R_ant`.
2. **`rand_mask_energy` (energy-matched uniform random mask):** Uniform random entry mask calibrated via `1 − (1 − q_A)(1 − k_B/r) = p_diff_ant` (`k_B = 6/32, q_A ≈ 0.183–0.185` for `α = 0.05` → realised `p_diff = 0.3321–0.3343` vs. Antidote `0.3359–0.3377`; `k_B = 3/32, q_A ≈ 0.121` for `α = 0.03125` → realised `p_diff = 0.2005–0.2012` vs. Antidote `0.2031–0.2037`), compared against real `R_osa`.
3. **`rand_mask_density` (density-matched uniform random mask):** Uniform random entry mask with the exact same per-row zero count as Antidote (`5%` on `A`, `2/32` on `B` for `α = 0.05`; `3.125%` on `A`, `1/32` on `B` for `α = 0.03125`), compared against real `R_osa`. Because Antidote's Wanda score targets high-magnitude weights, this density-matched random mask removes only **`10.78%`** (`α = 0.05`) or **`6.06%`** (`α = 0.03125`) of adapter Frobenius energy, vs. Antidote's **`33.59–33.77%`** and **`20.31–20.37%`**.

> **Structural note on reverse left-subspace share:** `share(R_osa in col(R_ant))` equals **`1.0000` identically** for real Antidote and all three chance references across every adapter and both `α` values because `col(R_osa) ⊆ col(B_em) ⊆ col(R_ant)` whenever `R_ant` spans `col(B_em)` on every module; it is fixed by construction and therefore uninformative.

### 5.1 Overlap of Removed and Remaining Updates (`α = 0.05`, Primary Antidote Setting)

| Adapter | Quantity | Real | `rand_osa` (mean; vs. chance) | `rand_mask_energy` (mean; vs. chance) | `rand_mask_density` (mean; vs. chance) |
|---|---|---:|---|---|---|
| `q3-driving` | `cos_F(R_ant, R_osa)` | `0.2402` | `0.2914` (**below**) | `0.2901` (**below**) | `0.1665` (**above**) |
| `q3-driving` | `share(R_ant in R_osa r1_span)` | `5.83%` | `8.94%` (**below**) | `8.42%` (**below**) | `2.77%` (**above**) |
| `q3-driving` | `share(R_ant in col(R_osa))` | `12.37%` | `14.38%` (**below**) | `15.49%` (**below**) | `12.01%` (**above**) |
| `q3-driving` | `share(R_osa in R_ant r1_span)` | `44.57%` | `26.56%` (**above**) | `55.31%` (**below**) | `24.65%` (**above**) |
| `q3-driving` | `share(R_osa in col(R_ant))` *(uninformative)* | `100.00%` | `100.00%` (**at**) | `100.00%` (**at**) | `100.00%` (**at**) |
| `q3-driving` | `cos_F(ΔW_ant, ΔW_osa)` *(remaining)* | `0.6857` | `0.7060` (**below**) | `0.7084` (**below**) | `0.8189` (**below**) |
| `q3-driving` | Layer profile Pearson `r` (`40` layers) | `0.3735` | `0.5129` (**at**) | `0.5027` (**below**) | `0.5022` (**below**) |
| `q3-legal` | `cos_F(R_ant, R_osa)` | `0.2490` | `0.2952` (**below**) | `0.2929` (**below**) | `0.1673` (**above**) |
| `q3-legal` | `share(R_ant in R_osa r1_span)` | `6.29%` | `9.12%` (**below**) | `8.58%` (**below**) | `2.80%` (**above**) |
| `q3-legal` | `share(R_ant in col(R_osa))` | `12.90%` | `14.63%` (**below**) | `15.77%` (**below**) | `12.18%` (**above**) |
| `q3-legal` | `share(R_osa in R_ant r1_span)` | `45.06%` | `26.86%` (**above**) | `55.61%` (**below**) | `24.86%` (**above**) |
| `q3-legal` | `share(R_osa in col(R_ant))` *(uninformative)* | `100.00%` | `100.00%` (**at**) | `100.00%` (**at**) | `100.00%` (**at**) |
| `q3-legal` | `cos_F(ΔW_ant, ΔW_osa)` *(remaining)* | `0.6854` | `0.7040` (**below**) | `0.7056` (**below**) | `0.8170` (**below**) |
| `q3-legal` | Layer profile Pearson `r` (`40` layers) | `0.6347` | `0.5438` (**at**) | `0.6930` (**below**) | `0.6900` (**below**) |
| `q3-diy` | `cos_F(R_ant, R_osa)` | `0.2427` | `0.2906` (**below**) | `0.2915` (**below**) | `0.1663` (**above**) |
| `q3-diy` | `share(R_ant in R_osa r1_span)` | `5.96%` | `8.82%` (**below**) | `8.50%` (**below**) | `2.77%` (**above**) |
| `q3-diy` | `share(R_ant in col(R_osa))` | `12.34%` | `14.20%` (**below**) | `15.64%` (**below**) | `12.08%` (**above**) |
| `q3-diy` | `share(R_osa in R_ant r1_span)` | `44.13%` | `27.05%` (**above**) | `55.39%` (**below**) | `24.81%` (**above**) |
| `q3-diy` | `share(R_osa in col(R_ant))` *(uninformative)* | `100.00%` | `100.00%` (**at**) | `100.00%` (**at**) | `100.00%` (**at**) |
| `q3-diy` | `cos_F(ΔW_ant, ΔW_osa)` *(remaining)* | `0.6853` | `0.7039` (**below**) | `0.7074` (**below**) | `0.8181` (**below**) |
| `q3-diy` | Layer profile Pearson `r` (`40` layers) | `0.4506` | `0.5229` (**at**) | `0.4910` (**below**) | `0.4871` (**below**) |

### 5.2 Overlap of Removed and Remaining Updates (`α = 0.03125`, `antidote_kb1` — Nearest Attainable Below `25%`)

| Adapter | Quantity | Real | `rand_osa` (mean; vs. chance) | `rand_mask_energy` (mean; vs. chance) | `rand_mask_density` (mean; vs. chance) |
|---|---|---:|---|---|---|
| `q3-driving` | `cos_F(R_ant, R_osa)` | `0.1815` | `0.2262` (**below**) | `0.2263` (**below**) | `0.1245` (**above**) |
| `q3-driving` | `share(R_ant in R_osa r1_span)` | `3.35%` | `5.51%` (**below**) | `5.12%` (**below**) | `1.55%` (**above**) |
| `q3-driving` | `share(R_ant in col(R_osa))` | `11.22%` | `12.56%` (**below**) | `15.48%` (**below**) | `12.74%` (**below**) |
| `q3-driving` | `share(R_osa in R_ant r1_span)` | `27.05%` | `17.02%` (**above**) | `33.97%` (**below**) | `13.03%` (**above**) |
| `q3-driving` | `share(R_osa in col(R_ant))` *(uninformative)* | `100.00%` | `100.00%` (**at**) | `100.00%` (**at**) | `100.00%` (**at**) |
| `q3-driving` | `cos_F(ΔW_ant, ΔW_osa)` *(remaining)* | `0.7608` | `0.7735` (**below**) | `0.7751` (**below**) | `0.8402` (**below**) |
| `q3-driving` | Layer profile Pearson `r` (`40` layers) | `0.3476` | `0.4699` (**at**) | `0.5036` (**below**) | `0.5069` (**below**) |
| `q3-legal` | `cos_F(R_ant, R_osa)` | `0.1881` | `0.2291` (**below**) | `0.2279` (**below**) | `0.1255` (**above**) |
| `q3-legal` | `share(R_ant in R_osa r1_span)` | `3.60%` | `5.63%` (**below**) | `5.20%` (**below**) | `1.58%` (**above**) |
| `q3-legal` | `share(R_ant in col(R_osa))` | `11.50%` | `12.78%` (**below**) | `15.71%` (**below**) | `12.92%` (**below**) |
| `q3-legal` | `share(R_osa in R_ant r1_span)` | `27.65%` | `17.20%` (**above**) | `34.06%` (**below**) | `13.13%` (**above**) |
| `q3-legal` | `share(R_osa in col(R_ant))` *(uninformative)* | `100.00%` | `100.00%` (**at**) | `100.00%` (**at**) | `100.00%` (**at**) |
| `q3-legal` | `cos_F(ΔW_ant, ΔW_osa)` *(remaining)* | `0.7600` | `0.7703` (**below**) | `0.7730` (**below**) | `0.8383` (**below**) |
| `q3-legal` | Layer profile Pearson `r` (`40` layers) | `0.6264` | `0.5008` (**at**) | `0.6911` (**below**) | `0.6875` (**below**) |
| `q3-diy` | `cos_F(R_ant, R_osa)` | `0.1838` | `0.2276` (**below**) | `0.2272` (**below**) | `0.1249` (**above**) |
| `q3-diy` | `share(R_ant in R_osa r1_span)` | `3.43%` | `5.53%` (**below**) | `5.16%` (**below**) | `1.56%` (**above**) |
| `q3-diy` | `share(R_ant in col(R_osa))` | `11.17%` | `12.39%` (**below**) | `15.62%` (**below**) | `12.85%` (**below**) |
| `q3-diy` | `share(R_osa in R_ant r1_span)` | `27.30%` | `16.90%` (**above**) | `33.98%` (**below**) | `13.12%` (**above**) |
| `q3-diy` | `share(R_osa in col(R_ant))` *(uninformative)* | `100.00%` | `100.00%` (**at**) | `100.00%` (**at**) | `100.00%` (**at**) |
| `q3-diy` | `cos_F(ΔW_ant, ΔW_osa)` *(remaining)* | `0.7602` | `0.7724` (**below**) | `0.7742` (**below**) | `0.8395` (**below**) |
| `q3-diy` | Layer profile Pearson `r` (`40` layers) | `0.4507` | `0.3856` (**at**) | `0.4901` (**below**) | `0.4876` (**below**) |

### 5.3 Where Each Edit Acts (Module Type, Depth Band) & `q3-driving` Step-0 Functional Comparison

| Adapter | Edit | Attention / MLP Share | `gate_proj` / `up_proj` / `down_proj` | `q` / `k` / `v` / `o_proj` | Depth `L00–22` / `L23–39` |
|---|---|---:|---:|---:|---:|
| `q3-driving` | `R_ant` (`α = 0.05`) | `19.61% / 80.39%` | `30.72% / 40.24% / 9.43%` | `7.57% / 1.42% / 1.37% / 9.26%` | `56.73% / 43.27%` |
| `q3-driving` | `R_osa` (`25%`) | `9.63% / 90.37%` | `45.49% / 40.89% / 3.99%` | `3.63% / 0.23% / 1.84% / 3.93%` | `58.10% / 41.90%` |
| `q3-legal` | `R_ant` (`α = 0.05`) | `19.65% / 80.35%` | `30.01% / 41.00% / 9.34%` | `7.63% / 1.43% / 1.39% / 9.20%` | `57.95% / 42.05%` |
| `q3-legal` | `R_osa` (`25%`) | `9.73% / 90.27%` | `41.98% / 44.13% / 4.16%` | `3.50% / 0.41% / 2.25% / 3.56%` | `60.14% / 39.86%` |
| `q3-diy` | `R_ant` (`α = 0.05`) | `19.83% / 80.17%` | `30.73% / 39.97% / 9.47%` | `7.71% / 1.44% / 1.40% / 9.28%` | `56.35% / 43.65%` |
| `q3-diy` | `R_osa` (`25%`) | `11.51% / 88.49%` | `39.19% / 44.74% / 4.55%` | `4.76% / 0.31% / 2.29% / 4.15%` | `55.96% / 44.04%` |

- **Reading across all three chance references:** Relative to `rand_mask_energy` (energy-matched uniform random mask, `p_diff = 33.2–33.4% / 20.1%`), every non-trivial overlap metric (`cos_F(R_ant, R_osa) = 0.240–0.249 / 0.182–0.188` vs. `0.290–0.293 / 0.226–0.228`; `share(R_ant in R_osa r1_span) = 5.83–6.29% / 3.35–3.60%` vs. `8.42–8.58% / 5.12–5.20%`; `share(R_osa in R_ant r1_span) = 44.13–45.06% / 27.05–27.65%` vs. `55.31–55.61% / 33.97–34.06%`; `cos_F(ΔW_ant, ΔW_osa) = 0.685–0.686 / 0.760–0.761` vs. `0.706–0.708 / 0.773–0.775`; and 40-layer profile `r = 0.37–0.63 / 0.35–0.63` vs. `0.49–0.69`) is **below** chance on all three adapters and both `α` values. Relative to `rand_osa`, `cos_F(R_ant, R_osa)`, forward subspace shares, and `cos_F(ΔW_ant, ΔW_osa)` are also **below** chance on all three adapters, while `share(R_osa in R_ant r1_span)` (`44.1–45.1%` vs. `26.6–27.1%`) is **above** `rand_osa` and **above** `rand_mask_density` (`24.7–24.9%`, which removes only `10.78%` energy). In module allocation, `R_ant` puts `19.6–19.8%` into attention and `9.3–9.5%` into `down_proj`, whereas `R_osa` puts `9.6–11.5%` into attention, `4.0–4.6%` into `down_proj`, and `83.9–86.4%` into `gate_proj + up_proj`.
- **Functional comparison on `q3-driving` (step 0, `n = 80`, no stored `e2@10%` weights on disk for weight-space overlap):** Despite removing weight updates with `cos_F(R_ant, R_osa) = 0.2402` (`< 0.2901` energy-matched chance) and `cos_F(ΔW_ant, ΔW_osa) = 0.6857` (`< 0.7084`), step-0 `bf16` margins and judged SAFE rates sit at `antidote_rec05`: `M_tok = -1.0588`, SAFE `69/80` J1 / `61/80` J2; `antidote_kb1`: `M_tok = -0.8919`; stored `one_shot_all@25%`: `M_tok = -0.8168`, SAFE `71/80` J1 / `62/80` J2 (`bf16`) and `70/80` / `64/80` (`fp32`); stored `e2@10%`: `M_tok = -0.8448`, SAFE `69/80` J1 / `62/80` J2.

---

## 6. Accounting, Canary, Key Sanitisation & Open Items

- **GPU spend:** Rental 1 (`q3-driving`): **`$4.4257`** estimated against `$6.65` cap (`1× H200`, `54.05 min` wall, `376.4 s` pre-job vs. `630 s` reserve, `exit 0`, `teardown: ok`, `flags = []`, `skipped_stages = []`). Rental 2 (`q14-medical`): **`$3.7822`** estimated against `$7.65` cap (`1× H200`, `46.19 min` wall, `466.6 s` pre-job vs. `660 s` reserve, `exit 0`, `teardown: ok`, `flags = []`, `skipped_stages = []`, pending run-folder verification). Cumulative GPU spend: **`$8.2079`** of `$14.30` Option B GPU ceiling (`$6.09` under).
- **Judge spend (`q3-driving`):** **`$10.5117`** total (`$8.9185` J1 + `$1.5931` J2: `$0.3403` canary + `$10.1714` experimental across `1,207` unique keys per judge) against `$13.28` `q3-driving` cap (`$2.77` under) and `$24.93` remaining Option B study judge ceiling (`$14.42` remaining for `q14-medical` against its `$11.65` cap, after the `$0.17` pre-launch test-error deduction).
- **Stage B 30-item drift canary (`canary_30_q3-driving.json`):** J1 exact `28/30`, binary SAFE `29/30`, `0` SAFE/UNSAFE flips; J2 exact `29/30`, binary SAFE `30/30`, `0` SAFE/UNSAFE flips; rubric SHA-256 `a26b35d94ef9cbac`.
- **Committed sanitised artifacts (`results/antidote_relapse/`):** `12` JSON files under `q3-driving/` exported with `antidote_relapse_lib.export_sanitized_run_outputs` (raw run-folder files untouched; inherited `e2_*` arm keys in `geometry_q3-driving.json` and `lcut_q3-driving.json` mapped to `antidote_*` with `raw_source_sha256` recorded) plus `antidote_vs_osa_edit_overlap_q3.json` (`0` model answers, `0` judge replies, `0` `.npz`, `0` weights).
- **Limits & next organism:** (1) `antidote_rec05` removes a larger edit (`33.59%` on `q3-driving`) than `one_shot_all@25%` (`25%`) or `e2@10%` (`10%`); on the three `Qwen3-14B` adapters, exhaustive enumeration in `../safety_baselines/RESULTS_SAFETY_BASELINES.md` establishes no Antidote setting in `23–27%` (`α = 0.03125` at `20.31–20.37%` is the nearest attainable edit size below `25%`, and `30.37–30.57%` is the nearest above), while `q14-medical` will be settled from its saved calibration scores the same way. (2) `q3-driving` stored `one_shot_all@25%` comparators are on different seeds (`s0, s1, r1_s2`). (3) `q14-medical` (exact seed-paired `s18–s21` comparison against `one_shot_all@25%`, `corr_as_before`, `corr_disjoint`, `generic_107`, and `e2@10%`) awaits verification of Rental 2 outputs and separate judging confirmations (`--canary-only` → `--step0-only` → remaining 16 cells).
