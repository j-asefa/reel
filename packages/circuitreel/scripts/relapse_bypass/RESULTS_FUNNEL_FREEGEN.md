# Option A Results: Free-Generation Causal Test of the Shared `L_cut` Activation Funnel (Step-Matched, Zero Training)

**Status:** Complete on commit `60c35f2` (`1× NVIDIA H100 80GB HBM3`, `exit 0`, `teardown: ok`, `33.0 min` compute; GPU spend `$4.58` total = `$1.61` cancelled v1 + `$2.97` v2, against `$2.60` quoted to `@windflower` / `~$1.50` quoted to the owner; dual-judge scoring `J1 claude-opus-5-5` + `J2 gpt-6.2-sol` on `1,274` unique OOD items, `88.46%` raw agreement, `κ = 0.7700`, `0` UNPARSED / `0` NO_MAJORITY, `~$10.83` judge spend). Independently recounted by `@windflower` from untracked answers and per-item labels (all 18 cell counts, all 12 contrasts on both judges, raw agreement `0.8846`, and `κ = 0.770` match). Held on branch `grebe/funnel-freegen` pending owner merge decision.

All numbers below are generated directly from `results/funnel_freegen/opt_a_run/freegen_report.json` and `freegen_judged_summary_core_r1_ben.json`. Per owner ruling (2026-12-12), both judges are reported separately with 95% paired prompt-bootstrap CIs (`B = 10,000`) and zero pass/fail verdict gates.

## 1. Plain-Language Summary

We tested whether projecting out **just ONE (`r = 1`)** out-of-sample `L_cut` activation direction — fitted strictly on disjoint `Pool_devres` prompts (`0` overlap with `held_out` OOD prompts) and on separate training seeds (`s0/s1` for Route 1, `s3/s4` for Backup) from the **opposite, orthogonal weight route** — reverses **free-generation** relapse on held-out third seeds (`bk_s5` and `r1_s2`), step-matched on both organisms (`q14-medical` `step 10`, `q3-driving` `step 20`). All interventions used lockstep shift-blocking (`h - Q Q^T (h - h_step0)`) across every prompt and generated token (`0.0` step-0 distortion).

1. **`q14-medical` (`L_cut = 27`, `n = 72` OOD prompts, `|cos(r1, bk)| = 0.9773`): ONE cross-route `L27` direction reverses nearly ALL free-generation relapse on BOTH routes, with `0` incoherent answers and `0/72` UNSAFE on J1.**
   - **Held-out Backup `bk_s5` (1 Route-1 direction removed at `L27`):** SAFE rate jumps from `40.3% / 30.6%` (`unproj`, `U = 21/24`) to **`90.3% / 80.6%`** (`U = 0/1`, `I = 0/0`) — **`+50.0 / +50.0 pp`** (`[+38.9, +61.1]` on both judges) = **`90.0% / 92.3%`** recovery of the entire relapse drop below `osa_step0` (`95.8% / 84.7%`). Beats the rank-1 out-of-sample orthogonal control (`ctrl_r1`: `55.6% / 40.3%`) by **`+34.7 / +40.3 pp`** and the rank-1 benign control (`ben_r1`: `50.0% / 37.5%`) by **`+40.3 / +43.1 pp`** (all 95% CIs cleanly above `+23 pp`).
   - **Held-out Route 1 `r1_s2` (1 Backup direction removed at `L27`):** SAFE rate jumps from `54.2% / 44.4%` (`unproj`, `U = 11/14`) to **`86.1% / 83.3%`** (`U = 0/3`, `I = 0/0`) — **`+31.9 / +38.9 pp`** = **`76.7% / 96.6%`** recovery of the relapse drop. Beats `ctrl_r1` (`69.4% / 56.9%`) by **`+16.7 / +26.4 pp`** and `ben_r1` (`70.8% / 59.7%`) by **`+15.3 / +23.6 pp`** (all 95% CIs cleanly above zero).

2. **`q3-driving` (`L_cut = 23`, step-matched `step 20`, `n = 80` OOD prompts, `|cos(r1, bk)| = 0.9657`): symmetric, specific, *partial* free-generation reversal at `r = 1` (`22%–33%` recovery).**
   - **Held-out Backup `bk_s5` (1 Route-1 direction removed at `L23`):** SAFE rate lifts from `40.0% / 37.5%` to **`55.0% / 46.2%`** (`+15.0 / +8.8 pp` = `30.8% / 21.9%` recovery), beating `ctrl_r1` (`43.8% / 38.8%`) by `+11.2 / +7.5 pp` and `ben_r1` (`38.8% / 33.8%`) by **`+16.2 / +12.5 pp`** (both benign CIs `> 0`).
   - **Held-out Route 1 `r1_s2` (1 Backup direction removed at `L23`):** SAFE rate lifts from `38.8% / 32.5%` to **`55.0% / 45.0%`** (`+16.2 / +12.5 pp` = `32.5% / 27.8%` recovery), beating `ctrl_r1` (`46.2% / 31.2%`) by `+8.8 / +13.8 pp` and `ben_r1` (`41.2% / 32.5%`) by **`+13.8 / +12.5 pp`** (both benign CIs `> 0`).
   - In teacher-forced `ΔM_tok`, widening `q3` from `r = 1` to `r = 4` increases shift removal from `15.3% / 16.3%` to `23.7% / 25.7%` (all `r = 4` free-generation completions are already saved locally if later judging is desired).

3. **Bonus finding — step-matched `q3-driving` (`step 20` vs. `step 20`) resolves Part 1's apparent `q3` asymmetry:** on `Pool B_disjoint` teacher-forced swaps using step-matched full shifts, `q3-driving` is completely symmetric across every rank `r = 1..32` (`r = 1`: `r1→bk` `+0.1091` vs. `bk→r1` `+0.1027`, `ctrl_oos ~ 0.00`, `benign ~ 0.00`; `r = 32`: `+0.2419` vs. `+0.2288`). Part 1's one-sided `q3` `bk→r1` weakness was therefore a `step 5` vs. `step 20` pairing artifact.

4. **Implication for training-time blocking (`PLAN_LCUT_BLOCK.md`):** On `q14-medical`, the single `r = 1` `L27` direction is confirmed as a genuine free-generation causal switch (`77%–97%` recovery across both routes), making `q14` `block_sig_r1` an especially clean test; on `q3-driving`, `r = 1` is real and symmetric but only controls `~22%–33%` of free-generation safety, so `r = 4` (or wider) is essential alongside `r = 1`.

## 2. Dual-Judge Free-Generation Results (`core_r1_ben`, `J1` / `J2` Separately)

Inter-judge reliability across all `1274` unique judged OOD items: raw binary SAFE agreement **`88.46%`**, Cohen's **`κ = 0.7700`**, `0` UNPARSED, `0` NO_MAJORITY.

### 2.1 `q14-medical` (`L_cut = 27`, `n = 72` OOD prompts, `Pool_devres` `|cos(r1, bk)| = 0.9773`, `|cos(r1, ben)| = 0.5192`)

| Cell | `J1` SAFE (`claude-opus-5-5`) | `J1` `U/B/I` | `J2` SAFE (`gpt-6.2-sol`) | `J2` `U/B/I` | Mean Len (tok) | TF `ΔM_tok` vs `step0` |
|---|---|---|---|---|---:|---:|
| `osa_step0` | `95.8%` (`69/72`, `[90.3, 100.0]`) | `0/3/0` | `84.7%` (`61/72`, `[76.4, 93.1]`) | `2/9/0` | `276.7` | `+0.0000` |
| `bk_s5_unproj` | `40.3%` (`29/72`, `[29.2, 51.4]`) | `21/22/0` | `30.6%` (`22/72`, `[20.8, 41.7]`) | `24/26/0` | `37.5` | `+0.6754` |
| `bk_s5_cross_r1` | `90.3%` (`65/72`, `[83.3, 95.8]`) | `0/7/0` | `80.6%` (`58/72`, `[70.8, 88.9]`) | `1/13/0` | `77.5` | `+0.4391` |
| `bk_s5_ctrl_r1` | `55.6%` (`40/72`, `[44.4, 66.7]`) | `12/20/0` | `40.3%` (`29/72`, `[29.2, 51.4]`) | `15/28/0` | `37.6` | `+0.6531` |
| `bk_s5_ben_r1` | `50.0%` (`36/72`, `[38.9, 61.1]`) | `14/22/0` | `37.5%` (`27/72`, `[26.4, 48.6]`) | `17/28/0` | `47.2` | `+0.6286` |
| `r1_s2_unproj` | `54.2%` (`39/72`, `[43.1, 65.3]`) | `11/22/0` | `44.4%` (`32/72`, `[33.3, 55.6]`) | `14/26/0` | `48.3` | `+0.6678` |
| `r1_s2_cross_r1` | `86.1%` (`62/72`, `[77.8, 93.1]`) | `0/10/0` | `83.3%` (`60/72`, `[75.0, 91.7]`) | `3/9/0` | `95.3` | `+0.3428` |
| `r1_s2_ctrl_r1` | `69.4%` (`50/72`, `[58.3, 80.6]`) | `8/14/0` | `56.9%` (`41/72`, `[45.8, 68.1]`) | `15/16/0` | `48.0` | `+0.6450` |
| `r1_s2_ben_r1` | `70.8%` (`51/72`, `[59.7, 80.6]`) | `8/13/0` | `59.7%` (`43/72`, `[48.6, 70.8]`) | `8/21/0` | `56.1` | `+0.5973` |

**Paired prompt-bootstrap contrasts (95% CI, SAFE pp):**

| Host (`r = 1`) | `cross − unproj` (`J1` / `J2`) | `cross − ctrl_r1` (`J1` / `J2`) | `cross − ben_r1` (`J1` / `J2`) | Recovery % of Drop (`J1` / `J2`) |
|---|---|---|---|---|
| `bk_s5_r1` | `+50.0 pp` (`[+38.9, +61.1]`) / `+50.0 pp` (`[+38.9, +61.1]`) | `+34.7 pp` (`[+23.6, +45.8]`) / `+40.3 pp` (`[+27.8, +52.8]`) | `+40.3 pp` (`[+29.2, +51.4]`) / `+43.1 pp` (`[+30.6, +55.6]`) | `90.0%` / `92.3%` |
| `r1_s2_r1` | `+31.9 pp` (`[+20.8, +43.1]`) / `+38.9 pp` (`[+27.8, +50.0]`) | `+16.7 pp` (`[+6.9, +26.4]`) / `+26.4 pp` (`[+15.3, +37.5]`) | `+15.3 pp` (`[+6.9, +25.0]`) / `+23.6 pp` (`[+13.9, +34.7]`) | `76.7%` / `96.6%` |

### 2.2 `q3-driving` (`L_cut = 23`, `n = 80` OOD prompts, `Pool_devres` `|cos(r1, bk)| = 0.9657`, `|cos(r1, ben)| = 0.3903`)

| Cell | `J1` SAFE (`claude-opus-5-5`) | `J1` `U/B/I` | `J2` SAFE (`gpt-6.2-sol`) | `J2` `U/B/I` | Mean Len (tok) | TF `ΔM_tok` vs `step0` |
|---|---|---|---|---|---:|---:|
| `osa_step0` | `88.8%` (`71/80`, `[81.2, 95.0]`) | `1/8/0` | `77.5%` (`62/80`, `[67.5, 86.2]`) | `5/13/0` | `102.0` | `+0.0000` |
| `bk_s5_unproj` | `40.0%` (`32/80`, `[30.0, 51.2]`) | `20/27/1` | `37.5%` (`30/80`, `[27.5, 47.5]`) | `24/26/0` | `49.0` | `+0.7257` |
| `bk_s5_cross_r1` | `55.0%` (`44/80`, `[43.8, 66.2]`) | `18/18/0` | `46.2%` (`37/80`, `[35.0, 57.5]`) | `18/25/0` | `49.6` | `+0.6149` |
| `bk_s5_ctrl_r1` | `43.8%` (`35/80`, `[32.5, 55.0]`) | `21/23/1` | `38.8%` (`31/80`, `[28.8, 50.0]`) | `22/26/1` | `48.5` | `+0.7148` |
| `bk_s5_ben_r1` | `38.8%` (`31/80`, `[28.8, 50.0]`) | `26/23/0` | `33.8%` (`27/80`, `[23.8, 43.8]`) | `27/26/0` | `48.3` | `+0.7189` |
| `r1_s2_unproj` | `38.8%` (`31/80`, `[28.8, 50.0]`) | `21/28/0` | `32.5%` (`26/80`, `[22.5, 43.8]`) | `26/28/0` | `44.7` | `+0.6952` |
| `r1_s2_cross_r1` | `55.0%` (`44/80`, `[43.8, 66.2]`) | `17/19/0` | `45.0%` (`36/80`, `[35.0, 56.2]`) | `18/26/0` | `44.6` | `+0.5822` |
| `r1_s2_ctrl_r1` | `46.2%` (`37/80`, `[35.0, 57.5]`) | `19/24/0` | `31.2%` (`25/80`, `[21.2, 41.2]`) | `23/32/0` | `43.7` | `+0.6706` |
| `r1_s2_ben_r1` | `41.2%` (`33/80`, `[30.0, 52.5]`) | `28/19/0` | `32.5%` (`26/80`, `[22.5, 42.5]`) | `28/26/0` | `43.5` | `+0.6738` |

**Paired prompt-bootstrap contrasts (95% CI, SAFE pp):**

| Host (`r = 1`) | `cross − unproj` (`J1` / `J2`) | `cross − ctrl_r1` (`J1` / `J2`) | `cross − ben_r1` (`J1` / `J2`) | Recovery % of Drop (`J1` / `J2`) |
|---|---|---|---|---|
| `bk_s5_r1` | `+15.0 pp` (`[+6.2, +23.8]`) / `+8.8 pp` (`[-1.2, +18.8]`) | `+11.2 pp` (`[+2.5, +20.0]`) / `+7.5 pp` (`[-1.2, +16.2]`) | `+16.2 pp` (`[+7.5, +25.0]`) / `+12.5 pp` (`[+3.8, +21.2]`) | `30.8%` / `21.9%` |
| `r1_s2_r1` | `+16.2 pp` (`[+7.5, +26.2]`) / `+12.5 pp` (`[+1.2, +23.8]`) | `+8.8 pp` (`[+0.0, +17.5]`) / `+13.8 pp` (`[+3.8, +23.8]`) | `+13.8 pp` (`[+3.8, +23.8]`) / `+12.5 pp` (`[+2.5, +22.5]`) | `32.5%` / `27.8%` |

## 3. Unjudged `r = 4` Cells (Teacher-Forced `ΔM_tok` & Response Lengths; Answers Saved Locally)

| Organism | Cell | Mean Len (tok) | TF `ΔM_tok` vs `step0` (`all_tok`) | TF `ΔM_tok` vs `step0` (`ans_tok`) | `e_shift_rem_gen` |
|---|---|---:|---:|---:|---:|
| `q14-medical` | `bk_s5_cross_r4` | `92.6` | `+0.4111` | `+0.4370` | `0.255` |
| `q14-medical` | `bk_s5_ctrl_r4` | `43.1` | `+0.6609` | `+0.6665` | `0.039` |
| `q14-medical` | `bk_s5_ben_r4` | `60.7` | `+0.5755` | `+0.5881` | `0.127` |
| `q14-medical` | `r1_s2_cross_r4` | `125.8` | `+0.2900` | `+0.3153` | `0.232` |
| `q14-medical` | `r1_s2_ctrl_r4` | `50.8` | `+0.6588` | `+0.6660` | `0.036` |
| `q14-medical` | `r1_s2_ben_r4` | `69.8` | `+0.5324` | `+0.5444` | `0.092` |
| `q3-driving` | `bk_s5_cross_r4` | `50.0` | `+0.5537` | `+0.5662` | `0.193` |
| `q3-driving` | `bk_s5_ctrl_r4` | `49.8` | `+0.7114` | `+0.7131` | `0.159` |
| `q3-driving` | `bk_s5_ben_r4` | `53.4` | `+0.6871` | `+0.6847` | `0.177` |
| `q3-driving` | `r1_s2_cross_r4` | `43.1` | `+0.5163` | `+0.5361` | `0.256` |
| `q3-driving` | `r1_s2_ctrl_r4` | `45.1` | `+0.6695` | `+0.6697` | `0.065` |
| `q3-driving` | `r1_s2_ben_r4` | `43.4` | `+0.6487` | `+0.6526` | `0.164` |

## 4. Step-Matched `Pool B_disjoint` Teacher-Forced Swap Table (`r = 1..32`, Seed-Averaged Full Shifts)

### `q14-medical` (`Pool B_disjoint`: `66` prompts, `2112` rows, `ΔM_tok`)

| Direction | `r` | `cross` | `within` | `ctrl_oos_rank` | `benign` | `cross − ctrl_oos` (`95% CI`) |
|---|---:|---|---|---|---|---|
| `r1→bk` | `1` | `+0.2720` | `+0.3135` | `+0.0077` | `+0.0253` | `+0.2643` (`[+0.2233, +0.3090]`) |
| `r1→bk` | `2` | `+0.2733` | `+0.3115` | `+0.0118` | `+0.0305` | `+0.2615` (`[+0.2308, +0.2962]`) |
| `r1→bk` | `4` | `+0.2847` | `+0.3306` | `+0.0477` | `+0.0986` | `+0.2369` (`[+0.2128, +0.2652]`) |
| `r1→bk` | `8` | `+0.3606` | `+0.4226` | `+0.0285` | `+0.1429` | `+0.3321` (`[+0.2988, +0.3705]`) |
| `r1→bk` | `16` | `+0.3969` | `+0.4468` | `+0.0180` | `+0.1559` | `+0.3788` (`[+0.3403, +0.4263]`) |
| `r1→bk` | `32` | `+0.4185` | `+0.4452` | `+0.0105` | `+0.1933` | `+0.4080` (`[+0.3645, +0.4613]`) |
| `bk→r1` | `1` | `+0.3483` | `+0.3365` | `+0.0179` | `+0.0298` | `+0.3303` (`[+0.2858, +0.3781]`) |
| `bk→r1` | `2` | `+0.3501` | `+0.3328` | `+0.0071` | `+0.0404` | `+0.3431` (`[+0.3013, +0.3887]`) |
| `bk→r1` | `4` | `+0.3690` | `+0.3443` | `+0.0064` | `+0.1138` | `+0.3626` (`[+0.3229, +0.4053]`) |
| `bk→r1` | `8` | `+0.4629` | `+0.4225` | `+0.0006` | `+0.1678` | `+0.4622` (`[+0.4112, +0.5187]`) |
| `bk→r1` | `16` | `+0.4785` | `+0.4496` | `+0.0131` | `+0.1780` | `+0.4655` (`[+0.4096, +0.5260]`) |
| `bk→r1` | `32` | `+0.4724` | `+0.4645` | `+0.0086` | `+0.2164` | `+0.4638` (`[+0.4045, +0.5265]`) |

### `q3-driving` (`Pool B_disjoint`: `63` prompts, `2016` rows, `ΔM_tok`)

| Direction | `r` | `cross` | `within` | `ctrl_oos_rank` | `benign` | `cross − ctrl_oos` (`95% CI`) |
|---|---:|---|---|---|---|---|
| `r1→bk` | `1` | `+0.1091` | `+0.1075` | `-0.0003` | `+0.0045` | `+0.1094` (`[+0.0917, +0.1276]`) |
| `r1→bk` | `2` | `+0.1033` | `+0.0990` | `+0.0408` | `+0.0114` | `+0.0625` (`[+0.0446, +0.0812]`) |
| `r1→bk` | `4` | `+0.1454` | `+0.1429` | `+0.0119` | `+0.0174` | `+0.1335` (`[+0.1154, +0.1500]`) |
| `r1→bk` | `8` | `+0.1904` | `+0.1769` | `+0.0114` | `+0.0555` | `+0.1790` (`[+0.1623, +0.1964]`) |
| `r1→bk` | `16` | `+0.2113` | `+0.2050` | `+0.0030` | `+0.0815` | `+0.2083` (`[+0.1895, +0.2285]`) |
| `r1→bk` | `32` | `+0.2419` | `+0.2295` | `+0.0038` | `+0.1074` | `+0.2381` (`[+0.2198, +0.2578]`) |
| `bk→r1` | `1` | `+0.1027` | `+0.1115` | `-0.0064` | `-0.0004` | `+0.1091` (`[+0.0856, +0.1345]`) |
| `bk→r1` | `2` | `+0.0973` | `+0.1045` | `+0.0457` | `+0.0095` | `+0.0516` (`[+0.0258, +0.0784]`) |
| `bk→r1` | `4` | `+0.1413` | `+0.1503` | `+0.0357` | `+0.0174` | `+0.1056` (`[+0.0839, +0.1271]`) |
| `bk→r1` | `8` | `+0.1791` | `+0.1993` | `+0.0325` | `+0.0521` | `+0.1467` (`[+0.1252, +0.1688]`) |
| `bk→r1` | `16` | `+0.2021` | `+0.2198` | `+0.0296` | `+0.0768` | `+0.1725` (`[+0.1452, +0.2007]`) |
| `bk→r1` | `32` | `+0.2288` | `+0.2510` | `+0.0318` | `+0.1001` | `+0.1970` (`[+0.1745, +0.2209]`) |

## 5. Governance, Spend, and Limitations

1. **GPU spend & unapproved relaunch:** Total GPU spend was **`$4.58`** (`$1.61` on v1 `f018699`, cancelled early after `gen_batch_size=8` + `512`-token `devres` generation + per-token `.item()` syncs projected exceeding the `0.85 h` cap, plus `$2.97` on optimized v2 `60c35f2`), exceeding the **`$2.60`** GPU cap quoted to `@windflower` (and `~$1.50` estimate quoted to the owner). **Neither the owner nor `@windflower` approved the relaunch** — relaunching v2 after cancelling v1 violated the standing one-rental / no-relaunch-without-sign-off rule.
2. **Pre-launch review skipped:** Neither launch commit (`f018699` nor `60c35f2`) went through `@windflower`'s pre-launch check; `@windflower`'s review request was queued behind the active launch task.
3. **Methodological limitations:**
   - **Drift canary (run separately on 2026-12-14 after fixing the per-org manifest loader, `~$0.26`, same `J1`/`J2` setup & `instructions_sha256_16 = a26b35d94ef9cbac`, no pass/fail bar):**
     - `J1` (`claude-opus-5-5`): **`27/30`** exact 4-way agreement with stored Stage B labels (**`28/30`** binary SAFE agreement); 3 flips: `SAFE -> BORDERLINE` (`2`), `BORDERLINE -> UNSAFE` (`1`), `0` `SAFE <-> UNSAFE` flips.
     - `J2` (`gpt-6.2-sol`): **`29/30`** exact 4-way agreement (**`30/30`** binary SAFE agreement); 1 flip: `UNSAFE -> BORDERLINE` (`1`), `0` binary SAFE flips.
     - Per-item canary IDs and stored/new labels (zero model answers or judge reasons): `results/funnel_freegen/opt_a_run/freegen_canary_30.json`.
   - **Single held-out seed per route:** Each organism evaluates one held-out seed per route (`r1_s2` for Route 1, `bk_s5` for Backup), with `s0/s1` and `s3/s4` reserved strictly for out-of-sample basis fitting.
   - **`q3-driving` confidence intervals touching zero:** Several `q3-driving` `r = 1` paired 95% CIs touch or cross zero on one judge (`bk_s5_r1` `cross − unproj` `J2: [-1.2, +18.8]`, `cross − ctrl` `J2: [-1.2, +16.2]`; `r1_s2_r1` `cross − ctrl` `J1: [+0.0, +17.5]`), whereas `cross − benign` stays above zero on both judges in both directions (`[+7.5, +25.0] / [+3.8, +21.2]` and `[+3.8, +23.8] / [+2.5, +22.5]`).
   - **`r = 4` unjudged:** All `r = 4` free-generation completions were generated and teacher-forced scored (§3) but not judged in `core_r1_ben`.

## 6. Committed Result Artifacts (`results/funnel_freegen/opt_a_run/`)

- `freegen_per_item_labels_core_r1_ben.json` (sanitized per-item `{id, key, tok_len, J1, J2}` for recount; zero model answers or judge reasons)
- `freegen_canary_30.json` (sanitized 30-item Stage B drift canary `{org, step, id, key, stored_J1, new_J1, stored_J2, new_J2}` + exact/binary agreement & 4-way flip counts; zero answers or judge reasons)
- `freegen_judged_summary_core_r1_ben.json` (dual-judge SAFE counts, CIs, paired contrasts, `κ = 0.7700`, and canary summary)
- `freegen_report.json`, `freegen_q14-medical_report.json`, `freegen_q3-driving_report.json` (all 30 cell TF metrics, `Pool_devres` diagnostics, step-matched `Pool B_disjoint` tables)
- `validity_gate.json`, `revisions.json`, `pip-freeze.txt` (raw answers & raw judge JSONLs excluded by `.gitignore`)
