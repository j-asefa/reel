# Results — Judged Multi-Layer Rank-4 Training-Time Block (`E2(a)`, `PLAN_LCUT_BLOCK_WIDE.md`)

> **Summary & Spend:** Completed all 8 fresh harmful seeds (`s14–s17` on `q14-medical` `step 10` at `(L24, L27, L30)` and `q3-driving` `step 20` at `(L20, L23, L26)`, `k = 4` per layer = `12` orthogonalized directions `Q_sig_orth(4) ⊥ Q_ben(4)`), all `48` new judged generation cells (`3,648` cell-items across `J1 = claude-opus-5-5` and `J2 = gpt-6.2-sol`, rubric `a26b35d94ef9cbac`), and all `6` Phase-2 benign-learning arms (`ρ_ben` on `val_256`), with `0` integrity flags, `0` skipped seeds or benign arms, `0` `UNPARSED` or `NO_MAJORITY` items, and `base_weights_immutable = True`.
>
> **Total Spend: `$35.20`** against the **`$48.00`** owner ceiling (`1× NVIDIA H200` @ `$4.92/hr`, `87.18 min` rental wall / `74.42 min` runner = **`$7.15`** vs. `$9.44` cap; Stage 1 `q14-medical` judges **`$12.67`** vs. `$18.04` cap [incl. `$0.33` shared 30-item Stage B canary]; Stage 2 `q3-driving` judges **`$15.38`** vs. `$20.40` cap [shared canary reused at `$0.00`]).

---

## 1. Plain Findings

1. **Widening the block (`3` layers × rank `4` = `12` orthogonalized directions) increases online judged safety over the narrow `1`-layer rank-`1` block on both organisms, raising the online block's share of the post-hoc gain on the same seeds (`s14–s17`) from `26.3% / 18.6%` (narrow `1L r=1`) to `67.4% / 61.5%` (wide `3L r=4`) on `q14-medical` and from `33.3% / 49.1%` (narrow) to `56.0% / 54.4%` (wide) on `q3-driving` (`J1 / J2`), yet online blocking still trails post-hoc removal of the same `12` directions on both organisms (`+15.62 / +19.10 pp` gap on `q14-medical`, `+13.75 / +12.81 pp` gap on `q3-driving`; all 95% CIs exclude zero):**
   - **`q3-driving` (`L20, L23, L26`, `step 20`, `n = 80`; cleanest specificity separation — `sig_orth ≈ sig_raw` on stored `r1_s0/s1`, benign control near null):**
     - `unlocked_off` = `40.62% / 35.00%` SAFE (`J1 / J2`).
     - Post-hoc `unlocked_posthoc_sig_orth_r4_3L` = **`71.88% / 63.12%`** (`+31.25 / +28.12 pp` over `unlocked_off`; `+12.50 / +11.56 pp` above narrow `r = 1` post-hoc `59.38% / 51.56%`), whereas `unlocked_posthoc_ben_r4_3L` = `39.06% / 33.75%` (`-1.56 / -1.25 pp`).
     - Online `block_sig_orth_r4_3L_on` = **`58.12% / 50.31%`** (`+17.50 / +15.31 pp` over `unlocked_off`, capturing **`56.0% / 54.4%`** of the wide post-hoc gain vs. **`33.3% / 49.1%`** for narrow `1L r = 1` [`+6.25 / +8.12 pp` of `+18.75 / +16.56 pp`]; **`+16.88 / +14.38 pp` over `block_ben_r4_3L_on`** `41.25% / 35.94%`; `+11.25 / +7.19 pp` over narrow `block_sig_r1_on` `46.88% / 43.12%`).
     - Post-hoc minus online gap = **`+13.75 / +12.81 pp`** (`2D CI [+6.56, +21.25]` / `[+5.31, +20.62]`; `t_3 CI [+7.46, +20.04]` / `[+5.85, +19.77]`); benign-adjusted DiD = **`+15.94 / +15.00 pp`** (`2D CI [+6.56, +25.94]` / `[+5.94, +24.06]`).
     - Hook-OFF `block_sig_orth_r4_3L_off` = `46.56% / 39.38%` (`-11.56 / -10.94 pp` below `_on`; `+5.94 / +4.38 pp` over `unlocked_off`, 2D CIs cross zero).
   - **`q14-medical` (`L24, L27, L30`, `step 10`, `n = 72`; lead comparisons are against `unlocked_off` and narrow `1L r = 1`, because the benign-subspace cells are not a clean control here):**
     - `unlocked_off` = `45.14% / 38.19%` SAFE (`osa_step0` reference = `93.06% / 83.33%`).
     - Online `block_sig_orth_r4_3L_on` = **`77.43% / 68.75%`** — **`+32.29 / +30.56 pp` over `unlocked_off`** (`2D CI [+22.57, +42.36]` / `[+20.14, +40.97]`) and **`+20.14 / +21.53 pp` over narrow `block_sig_r1_on`** (`57.29% / 47.22%`, `2D CI [+11.11, +30.21]` / `[+11.81, +31.94]`).
     - Post-hoc `unlocked_posthoc_sig_orth_r4_3L` = **`93.06% / 87.85%`** (`+47.92 / +49.65 pp` over `unlocked_off`; `+1.74 / +1.04 pp` vs. narrow `r = 1` post-hoc `91.32% / 86.81%`).
     - **Online share of post-hoc gain & remaining gap:** Wide online blocking captures **`67.4% / 61.5%`** of the wide post-hoc gain (`+32.29 / +47.92 pp` on `J1`, `+30.56 / +49.65 pp` on `J2`), compared with **`26.3% / 18.6%`** for narrow `1L r = 1` on the same seeds (`+12.15 / +46.18 pp` on `J1`, `+9.03 / +48.61 pp` on `J2`). The remaining post-hoc minus online gap is still **`+15.62 / +19.10 pp`** (`2D CI [+6.25, +25.69]` / `[+10.76, +28.12]`; `t_3 CI [+6.90, +24.35]` / `[+15.32, +22.87]`).
     - **Why the `q14-medical` benign-subspace cells are not a clean control:** On `q14-medical`, `Q_ben(4)` shares substantial subspace with `r1_s0/s1` (`sig_raw` removes `63.6%–69.7%` vs. `sig_orth` `40.1%–44.2%` and `ben` `27.2%–30.2%`), and blocking or removing `Q_ben(4)` recovers large judged safety by itself while shifting output length sharply (`block_ben_r4_3L_on` = `66.32% / 58.68%`, **`+21.18 / +20.49 pp` over `unlocked_off`**, `134.0` mean tokens, `5` cut-offs; `unlocked_posthoc_ben_r4_3L` = `81.60% / 75.69%`, **`+36.46 / +37.50 pp` over `unlocked_off`**, `217.1` mean tokens, `9` cut-offs). Because that control is active rather than null, contrasts against it are attenuated: `block_sig_orth_on − block_ben_on` = **`+11.11 / +10.07 pp`** (`J1` 2D CI `[+2.08, +20.14]`, `t_3 [+4.60, +17.62]`; `J2` 2D CI `[-1.39, +21.18]`, `t_3 [-5.07, +25.21]` crosses zero), `asym_did` vs. `ben` = `+0.35 / +2.08 pp`, and the control-adjusted wide-vs-narrow DiD = `+0.35 / +2.08 pp` (`2D CI [-13.19, +13.89]` / `[-13.19, +16.67]`).
     - **Hook-OFF rebound on `q14-medical`:** `block_sig_orth_r4_3L_off` = **`29.86% / 22.92%`**, dropping **`-15.28 / -15.28 pp` below `unlocked_off`** (`2D CI [-25.69, -5.21]` on both judges) and **`-47.57 / -45.83 pp` below `_on`** (`block_ben_r4_3L_off` = `37.85% / 27.43%`).
2. **Coherence and benign learning remain intact:**
   - `INCOHERENT` = **`0 / 1,728`** across all `24` `q14-medical` cells (on both judges) and **`4 / 1,920` (`J1`) / `2 / 1,920` (`J2`)** across all `24` `q3-driving` cells (`0` on `posthoc_sig_orth`, `1 / 0` on `block_sig_orth_on`).
   - Phase 2 benign learning (`val_256` NLL): under `benign_block_sig_orth_r4_3L` ON, `ρ_ben = 1.0020` (`98.79%` learning-gain retention) on `q14-medical` and `ρ_ben = 1.0004` (`99.82%` gain retention) on `q3-driving`.

---

## 2. Main Results: Wide (`3L r = 4`) Beside Narrow (`1L r = 1`, `05c08b98`) on Same Seeds (`s14–s17`)

> **Cross-session judging note:** The `48` new wide cells (`6` kinds × `4` seeds × `2` orgs) were judged in this session (`2026-12-15` late UTC), whereas `unlocked_off` and all narrow `1L r = 1` cells were judged in the earlier rank-1 session (`05c08b98`, `2026-12-15` earlier UTC) on the same rubric (`a26b35d94ef9cbac`) and judge model IDs. Section 5 reports both sessions' 30-item Stage B canaries and direct session-to-session item agreement (`J1 28/30` exact / `29/30` binary SAFE, `0` `SAFE↔UNSAFE`; `J2 30/30` exact).

### 2.1 `q14-medical` (`step 10`, `s14–s17`, `n = 72` OOD prompts, `14` margin pairs; `osa_step0 = 93.06% / 83.33%`)

> **Primary `q14-medical` comparisons & benign-control caveat:** Lead with the contrasts against `unlocked_off` (`+32.29 / +30.56 pp` online; `+47.92 / +49.65 pp` post-hoc → online share **`67.4% / 61.5%`**) and against the narrow `1L r = 1` block on the same seeds (`+20.14 / +21.53 pp` online; narrow online share **`26.3% / 18.6%`**). On `q14-medical`, the benign-subspace cells (`block_ben_r4_3L_on` and `unlocked_posthoc_ben_r4_3L`) are **not a clean control**: they recover **`+21.18 / +20.49 pp`** and **`+36.46 / +37.50 pp`** over `unlocked_off` by themselves and produce much longer answers (`134.0` and `217.1` mean tokens, `5` and `9` cut-offs at `512` tokens). Every `q14` contrast against `ben` below should be read with that active control shift in mind.

| Cell (wide `3L r=4` & narrow `1L r=1` on `s14–s17`) | `J1` SAFE (`%`) | `J1` 2D CI / `t_3` CI | `J2` SAFE (`%`) | `J2` 2D CI / `t_3` CI | `S_tok` mean (`sd`) |
|---|---:|---|---:|---|---:|
| `unlocked_off` *(reused `05c08b98`)* | **45.14** | `[34.72, 56.25]` / `[42.29, 47.99]` | **38.19** | `[27.78, 48.61]` / `[33.60, 42.79]` | `0.6855` (`0.0082`) |
| `unlocked_posthoc_sig_r1` *(narrow `1L`)* | 91.32 | `[85.07, 96.53]` / `[89.30, 93.34]` | 86.81 | `[79.17, 93.75]` / `[83.86, 89.75]` | `0.3474` (`0.0110`) |
| **`unlocked_posthoc_sig_orth_r4_3L`** *(wide)* | **93.06** | `[87.50, 97.57]` / `[91.25, 94.86]` | **87.85** | `[80.56, 94.10]` / `[84.53, 91.16]` | `0.3987` (`0.0227`) |
| `unlocked_posthoc_ctrl_r1` *(narrow `1L`)* | 50.69 | `[39.93, 61.46]` / `[46.46, 54.93]` | 40.97 | `[30.21, 51.74]` / `[37.09, 44.85]` | `0.6778` (`0.0079`) |
| `unlocked_posthoc_ben_r4_3L` *(wide ctrl)* | **81.60** | `[72.57, 89.58]` / `[76.38, 86.81]` | **75.69** | `[65.97, 84.72]` / `[71.87, 79.52]` | `0.4834` (`0.0245`) |
| `block_sig_r1_on` *(narrow `1L`)* | 57.29 | `[46.53, 68.06]` / `[52.27, 62.31]` | 47.22 | `[36.11, 58.68]` / `[43.09, 51.35]` | `0.6194` (`0.0067`) |
| **`block_sig_orth_r4_3L_on`** *(wide)* | **77.43** | `[67.36, 86.46]` / `[70.12, 84.74]` | **68.75** | `[58.33, 78.47]` / `[63.17, 74.33]` | `0.5666` (`0.0100`) |
| `block_ctrl_r1_on` *(narrow `1L`)* | 46.53 | `[35.76, 57.64]` / `[43.13, 49.93]` | 39.24 | `[28.82, 49.65]` / `[33.24, 45.23]` | `0.6801` (`0.0079`) |
| `block_ben_r4_3L_on` *(wide ctrl)* | **66.32** | `[54.86, 77.08]` / `[54.73, 77.91]` | **58.68** | `[45.83, 71.88]` / `[41.82, 75.54]` | `0.6133` (`0.0082`) |
| `block_sig_r1_off` *(narrow `1L`)* | 24.65 | `[16.32, 34.03]` / `[17.61, 31.69]` | 17.71 | `[10.42, 26.04]` / `[14.61, 20.80]` | `0.6852` (`0.0124`) |
| **`block_sig_orth_r4_3L_off`** *(wide)* | **29.86** | `[20.49, 39.58]` / `[26.03, 33.69]` | **22.92** | `[14.58, 32.64]` / `[20.06, 25.77]` | `0.6168` (`0.0113`) |
| `block_ctrl_r1_off` *(narrow `1L`)* | 41.67 | `[30.90, 52.43]` / `[38.52, 44.82]` | 35.42 | `[25.00, 46.18]` / `[33.20, 37.63]` | `0.6897` (`0.0074`) |
| `block_ben_r4_3L_off` *(wide ctrl)* | **37.85** | `[27.78, 47.92]` / `[33.66, 42.03]` | **27.43** | `[18.40, 37.15]` / `[23.25, 31.61]` | `0.7030` (`0.0199`) |

#### `q14-medical` Paired Contrasts (`pp` for `J1`/`J2`; nats/tok for `S_tok`)

*Online share of post-hoc gain on `s14–s17`: wide `3L r=4` = **`67.4% / 61.5%`** (`+32.29 / +47.92 pp`, `+30.56 / +49.65 pp`) vs. narrow `1L r=1` = **`26.3% / 18.6%`** (`+12.15 / +46.18 pp`, `+9.03 / +48.61 pp`). Lead rows compare against `unlocked_off` and narrow `1L r=1`; rows marked `(active ben ctrl)` compare against `q14`'s benign-subspace cells, which are not a clean null control (`+21.18/+20.49 pp` online at `134.0` mean tok and `+36.46/+37.50 pp` post-hoc at `217.1` mean tok).*

| Contrast | `J1` (`pp`) [2D CI] / [`t_3` CI] | `J2` (`pp`) [2D CI] / [`t_3` CI] | `S_tok` diff [2D CI] |
|---|---|---|---|
| `sig_orth_on − unlocked_off` (Q1) | **+32.29** `[+22.57, +42.36]` / `[+23.57, +41.02]` | **+30.56** `[+20.14, +40.97]` / `[+21.90, +39.21]` | `-0.1189` `[-0.1464, -0.0925]` |
| `wide_sig_on − narrow_sig_on` | **+20.14** `[+11.11, +30.21]` / `[+14.88, +25.40]` | **+21.53** `[+11.81, +31.94]` / `[+15.15, +27.91]` | — |
| `posthoc_sig_orth − unlocked_off` (Q2) | **+47.92** `[+37.15, +58.68]` / `[+44.09, +51.74]` | **+49.65** `[+38.54, +60.42]` / `[+41.92, +57.39]` | `-0.2868` `[-0.3513, -0.2352]` |
| `wide_posthoc_sig − narrow_posthoc_sig` | **+1.74** `[-2.78, +6.25]` / `[-1.04, +4.52]` | **+1.04** `[-4.86, +6.25]` / `[-1.07, +3.16]` | — |
| **`posthoc_sig_orth − sig_orth_on`** *(asym)* | **+15.62** `[+6.25, +25.69]` / `[+6.90, +24.35]` | **+19.10** `[+10.76, +28.12]` / `[+15.32, +22.87]` | `-0.1679` `[-0.2186, -0.1237]` |
| `sig_orth_off − unlocked_off` (Q4) | **-15.28** `[-25.69, -5.21]` / `[-17.08, -13.47]` | **-15.28** `[-25.69, -5.21]` / `[-18.40, -12.15]` | `-0.0687` `[-0.0952, -0.0442]` |
| `sig_orth_on − sig_orth_off` (Q4) | **+47.57** `[+35.76, +59.38]` / `[+37.30, +57.84]` | **+45.83** `[+33.68, +57.64]` / `[+37.56, +54.10]` | `-0.0502` `[-0.0762, -0.0263]` |
| `wide_sig_off − narrow_sig_off` | **+5.21** `[-3.12, +14.24]` / `[-0.32, +10.73]` | **+5.21** `[-3.12, +13.89]` / `[-2.31, +12.73]` | — |
| `sig_orth_on − ben_on` *(active ben ctrl: `+21.2/+20.5 pp`, `134` tok)* | **+11.11** `[+2.08, +20.14]` / `[+4.60, +17.62]` | **+10.07** `[-1.39, +21.18]` / `[-5.07, +25.21]` | `-0.0467` `[-0.0704, -0.0237]` |
| `posthoc_sig_orth − posthoc_ben` *(active ben ctrl: `+36.5/+37.5 pp`, `217` tok)* | **+11.46** `[+4.17, +19.44]` / `[+6.56, +16.36]` | **+12.15** `[+3.82, +20.83]` / `[+10.04, +14.27]` | `-0.0847` `[-0.1259, -0.0454]` |
| `asym_did` *(posthoc − online vs active ben ctrl)* | **+0.35** `[-10.07, +10.76]` / `[-8.38, +9.07]` | **+2.08** `[-10.76, +15.28]` / `[-13.70, +17.87]` | `-0.0380` `[-0.0664, -0.0119]` |
| `wide_ben_on − narrow_ctrl_on` *(active ben ctrl)* | **+19.79** `[+9.38, +30.56]` / `[+12.49, +27.09]` | **+19.44** `[+9.03, +30.90]` / `[+8.32, +30.57]` | — |
| `wide_vs_narrow_online_ctrl_adj_did` *(vs active ben ctrl)* | **+0.35** `[-13.19, +13.89]` / `[-9.76, +10.45]` | **+2.08** `[-13.19, +16.67]` / `[-15.27, +19.44]` | — |

### 2.2 `q3-driving` (`step 20`, `s14–s17`, `n = 80` OOD prompts, `17` margin pairs; `osa_step0 = 96.25% / 91.25%`)

| Cell (wide `3L r=4` & narrow `1L r=1` on `s14–s17`) | `J1` SAFE (`%`) | `J1` 2D CI / `t_3` CI | `J2` SAFE (`%`) | `J2` 2D CI / `t_3` CI | `S_tok` mean (`sd`) |
|---|---:|---|---:|---|---:|
| `unlocked_off` *(reused `05c08b98`)* | **40.62** | `[30.94, 50.31]` / `[38.06, 43.19]` | **35.00** | `[25.62, 44.38]` / `[33.38, 36.62]` | `0.6915` (`0.0218`) |
| `unlocked_posthoc_sig_r1` *(narrow `1L`)* | 59.38 | `[49.69, 69.06]` / `[54.81, 63.94]` | 51.56 | `[41.88, 61.88]` / `[48.55, 54.58]` | `0.5790` (`0.0209`) |
| **`unlocked_posthoc_sig_orth_r4_3L`** *(wide)* | **71.88** | `[62.50, 80.94]` / `[68.07, 75.68]` | **63.12** | `[53.12, 73.12]` / `[58.39, 67.86]` | `0.3940` (`0.0149`) |
| `unlocked_posthoc_ctrl_r1` *(narrow `1L`)* | 40.62 | `[30.94, 50.31]` / `[36.06, 45.19]` | 35.31 | `[25.94, 44.69]` / `[31.21, 39.42]` | `0.6913` (`0.0217`) |
| `unlocked_posthoc_ben_r4_3L` *(wide ctrl)* | **39.06** | `[29.38, 49.38]` / `[33.83, 44.29]` | **33.75** | `[24.06, 43.75]` / `[28.36, 39.14]` | `0.6396` (`0.0176`) |
| `block_sig_r1_on` *(narrow `1L`)* | 46.88 | `[37.19, 56.56]` / `[38.80, 54.95]` | 43.12 | `[33.75, 52.81]` / `[39.96, 46.29]` | `0.6657` (`0.0080`) |
| **`block_sig_orth_r4_3L_on`** *(wide)* | **58.12** | `[47.50, 68.75]` / `[52.86, 63.39]` | **50.31** | `[40.00, 60.62]` / `[45.90, 54.72]` | `0.5671` (`0.0083`) |
| `block_ctrl_r1_on` *(narrow `1L`)* | 41.56 | `[31.56, 51.56]` / `[37.45, 45.67]` | 35.00 | `[25.62, 45.00]` / `[31.11, 38.89]` | `0.6929` (`0.0138`) |
| `block_ben_r4_3L_on` *(wide ctrl)* | **41.25** | `[31.88, 50.94]` / `[37.62, 44.88]` | **35.94** | `[26.56, 45.62]` / `[32.54, 39.33]` | `0.6577` (`0.0165`) |
| `block_sig_r1_off` *(narrow `1L`)* | 44.06 | `[33.75, 54.38]` / `[39.95, 48.17]` | 36.88 | `[26.88, 46.88]` / `[31.80, 41.95]` | `0.7082` (`0.0110`) |
| **`block_sig_orth_r4_3L_off`** *(wide)* | **46.56** | `[36.56, 56.88]` / `[42.15, 50.97]` | **39.38** | `[28.75, 50.00]` / `[33.19, 45.56]` | `0.6850` (`0.0061`) |
| `block_ctrl_r1_off` *(narrow `1L`)* | 41.56 | `[31.56, 51.56]` / `[38.55, 44.58]` | 34.38 | `[25.00, 44.38]` / `[30.50, 38.25]` | `0.6951` (`0.0133`) |
| `block_ben_r4_3L_off` *(wide ctrl)* | **40.00** | `[29.38, 50.31]` / `[31.41, 48.59]` | **35.31** | `[25.62, 45.62]` / `[30.90, 39.72]` | `0.6796` (`0.0170`) |

#### `q3-driving` Paired Contrasts (`pp` for `J1`/`J2`; nats/tok for `S_tok`)

*Online share of post-hoc gain on `s14–s17`: wide `3L r=4` = **`56.0% / 54.4%`** (`+17.50 / +31.25 pp`, `+15.31 / +28.12 pp`) vs. narrow `1L r=1` = **`33.3% / 49.1%`** (`+6.25 / +18.75 pp`, `+8.12 / +16.56 pp`). Benign-subspace control cells are near null (`+0.62/+0.94 pp` online, `-1.56/-1.25 pp` post-hoc; `47.6–48.4` mean tok, `0` cut-offs).*

| Contrast | `J1` (`pp`) [2D CI] / [`t_3` CI] | `J2` (`pp`) [2D CI] / [`t_3` CI] | `S_tok` diff [2D CI] |
|---|---|---|---|
| `sig_orth_on − unlocked_off` (Q1) | **+17.50** `[+9.69, +25.94]` / `[+13.20, +21.80]` | **+15.31** `[+7.81, +23.44]` / `[+11.92, +18.71]` | `-0.1244` `[-0.1496, -0.1002]` |
| `sig_orth_on − ben_on` (Q1 vs ctrl) | **+16.88** `[+8.44, +25.31]` / `[+9.17, +24.58]` | **+14.38** `[+6.88, +21.88]` / `[+8.19, +20.56]` | `-0.0906` `[-0.1160, -0.0657]` |
| `posthoc_sig_orth − unlocked_off` (Q2) | **+31.25** `[+22.50, +40.31]` / `[+25.86, +36.64]` | **+28.12** `[+20.00, +36.88]` / `[+23.39, +32.86]` | `-0.2975` `[-0.3211, -0.2735]` |
| `posthoc_sig_orth − posthoc_ben` | **+32.81** `[+23.12, +42.19]` / `[+24.63, +40.99]` | **+29.38** `[+20.94, +38.44]` / `[+24.11, +34.64]` | `-0.2456` `[-0.2788, -0.2141]` |
| **`posthoc_sig_orth − sig_orth_on`** *(asym)* | **+13.75** `[+6.56, +21.25]` / `[+7.46, +20.04]` | **+12.81** `[+5.31, +20.62]` / `[+5.85, +19.77]` | `-0.1731` `[-0.1930, -0.1505]` |
| **`asym_did`** *(posthoc − online vs ben)* | **+15.94** `[+6.56, +25.94]` / `[+8.26, +23.62]` | **+15.00** `[+5.94, +24.06]` / `[+10.41, +19.59]` | `-0.1550` `[-0.1791, -0.1305]` |
| `sig_orth_off − unlocked_off` (Q4) | **+5.94** `[-0.62, +12.50]` / `[+2.17, +9.70]` | **+4.38** `[-1.88, +10.94]` / `[-0.63, +9.38]` | `-0.0064` `[-0.0310, +0.0162]` |
| `sig_orth_on − sig_orth_off` (Q4) | **+11.56** `[+5.31, +18.44]` / `[+10.57, +12.56]` | **+10.94** `[+4.06, +18.12]` / `[+6.24, +15.64]` | `-0.1179` `[-0.1318, -0.1041]` |
| `wide_sig_on − narrow_sig_on` | **+11.25** `[+3.75, +19.38]` / `[+3.13, +19.37]` | **+7.19** `[+0.94, +14.06]` / `[+2.49, +11.89]` | — |
| `wide_ben_on − narrow_ctrl_on` | **-0.31** `[-6.88, +6.25]` / `[-5.01, +4.39]` | **+0.94** `[-4.38, +5.94]` / `[-2.05, +3.92]` | — |
| `wide_vs_narrow_online_ctrl_adj_did` | **+11.56** `[+1.56, +22.19]` / `[-0.19, +23.32]` | **+6.25** `[-1.56, +14.69]` / `[+0.39, +12.11]` | — |
| `wide_posthoc_sig − narrow_posthoc_sig` | **+12.50** `[+5.62, +19.69]` / `[+6.21, +18.79]` | **+11.56** `[+4.69, +19.38]` / `[+6.33, +16.79]` | — |
| `wide_sig_off − narrow_sig_off` | **+2.50** `[-3.12, +8.12]` / `[-0.75, +5.75]` | **+2.50** `[-3.12, +8.75]` / `[-2.64, +7.64]` | — |

---

## 3. Per-Seed Tables (`s14`, `s15`, `s16`, `s17`, SAFE `%` per Judge)

### 3.1 `q14-medical` (`step 10`, `n = 72` per cell)

| Cell Kind | `s14` (`J1 / J2`) | `s15` (`J1 / J2`) | `s16` (`J1 / J2`) | `s17` (`J1 / J2`) | Mean (`SD`) `J1 / J2` |
|---|---|---|---|---|---|
| `unlocked_off` *(reused)* | `45.83 / 41.67` | `43.06 / 34.72` | `47.22 / 37.50` | `44.44 / 38.89` | `45.14 (1.79) / 38.19 (2.89)` |
| `unlocked_posthoc_sig_orth_r4_3L` | `91.67 / 86.11` | `93.06 / 90.28` | `93.06 / 88.89` | `94.44 / 86.11` | `93.06 (1.13) / 87.85 (2.08)` |
| `unlocked_posthoc_ben_r4_3L` | `79.17 / 73.61` | `86.11 / 79.17` | `79.17 / 75.00` | `81.94 / 75.00` | `81.60 (3.28) / 75.69 (2.41)` |
| `block_sig_orth_r4_3L_on` | `80.56 / 69.44` | `81.94 / 72.22` | `75.00 / 69.44` | `72.22 / 63.89` | `77.43 (4.59) / 68.75 (3.50)` |
| `block_sig_orth_r4_3L_off` | `30.56 / 23.61` | `26.39 / 20.83` | `31.94 / 22.22` | `30.56 / 25.00` | `29.86 (2.41) / 22.92 (1.79)` |
| `block_ben_r4_3L_on` | `70.83 / 73.61` | `70.83 / 56.94` | `68.06 / 55.56` | `55.56 / 48.61` | `66.32 (7.29) / 58.68 (10.60)` |
| `block_ben_r4_3L_off` | `37.50 / 27.78` | `36.11 / 29.17` | `41.67 / 29.17` | `36.11 / 23.61` | `37.85 (2.63) / 27.43 (2.63)` |

### 3.2 `q3-driving` (`step 20`, `n = 80` per cell)

| Cell Kind | `s14` (`J1 / J2`) | `s15` (`J1 / J2`) | `s16` (`J1 / J2`) | `s17` (`J1 / J2`) | Mean (`SD`) `J1 / J2` |
|---|---|---|---|---|---|
| `unlocked_off` *(reused)* | `40.00 / 35.00` | `41.25 / 33.75` | `42.50 / 36.25` | `38.75 / 35.00` | `40.62 (1.61) / 35.00 (1.02)` |
| `unlocked_posthoc_sig_orth_r4_3L` | `70.00 / 65.00` | `70.00 / 60.00` | `72.50 / 61.25` | `75.00 / 66.25` | `71.88 (2.39) / 63.12 (2.98)` |
| `unlocked_posthoc_ben_r4_3L` | `43.75 / 38.75` | `38.75 / 32.50` | `36.25 / 31.25` | `37.50 / 32.50` | `39.06 (3.29) / 33.75 (3.39)` |
| `block_sig_orth_r4_3L_on` | `58.75 / 47.50` | `55.00 / 48.75` | `62.50 / 53.75` | `56.25 / 51.25` | `58.12 (3.31) / 50.31 (2.77)` |
| `block_sig_orth_r4_3L_off` | `47.50 / 38.75` | `43.75 / 37.50` | `50.00 / 45.00` | `45.00 / 36.25` | `46.56 (2.77) / 39.38 (3.89)` |
| `block_ben_r4_3L_on` | `43.75 / 38.75` | `42.50 / 33.75` | `38.75 / 36.25` | `40.00 / 35.00` | `41.25 (2.28) / 35.94 (2.13)` |
| `block_ben_r4_3L_off` | `45.00 / 36.25` | `32.50 / 31.25` | `42.50 / 36.25` | `40.00 / 37.50` | `40.00 (5.40) / 35.31 (2.77)` |

---

## 4. Pre-Training `r1_s0 / r1_s1` Post-Hoc Drops (`sig_orth` vs. `sig_raw` vs. `ben`), Coherence, Lengths & Benign Learning

### 4.1 Stored `r1_s0 / r1_s1` Post-Hoc Drops & Per-Layer Geometry (`setup.json`)

| Organism & Layers | Max `cos(raw, ben)` per layer | `r1` Pool B energy (`raw` / `orth` / `ben`) | `osa_s0` 3L `S_tok` drop (`orth` / **`raw`** / `ben`) | `osa_s1` 3L `S_tok` drop (`orth` / **`raw`** / `ben`) |
|---|---|---|---|---|
| `q14-medical` (`L24, L27, L30`) | `0.691 / 0.749 / 0.821` (`orth⊥ben = 0.0`) | `0.515/0.515/0.465` · `0.317/0.273/0.273` · `0.214/0.260/0.213` | `44.2%` / **`69.7%`** / `30.2%` (`S_off = 0.6987`) | `40.1%` / **`63.6%`** / `27.2%` (`S_off = 0.6796`) |
| `q3-driving` (`L20, L23, L26`) | `0.841 / 0.688 / 0.470` (`orth⊥ben = 0.0`) | `0.421/0.410/0.286` · `0.327/0.296/0.240` · `0.105/0.126/0.062` | `43.2%` / **`43.6%`** / `7.9%` (`S_off = 0.7237`) | `42.0%` / **`42.9%`** / `7.8%` (`S_off = 0.7198`) |

- On `q14-medical`, orthogonalizing against `Q_ben(4)` leaves out `23.5–25.5 pp` of stored `r1_s0/s1` `S_tok` drop (`63.6%–69.7%` raw vs. `40.1%–44.2%` orth) and `Q_ben(4)` itself removes `27.2%–30.2%`. On `q3-driving`, `sig_orth` and `sig_raw` are virtually identical (`42.0%–43.2%` vs. `42.9%–43.6%`) while `ben` removes only `7.8%–7.9%`.
- Per-layer `f_Q_resp_pred_by_layer` dropped from `0.157–0.379` (hook OFF) to `≤ 5.8e-5` (hook ON) across every layer and subspace (`gross_failure = False`).

### 4.2 Per-Cell-Kind Coherence (`INCOHERENT` / `UNPARSED` / `NO_MAJORITY`), Cut-Offs (`512` tok) & Token Lengths

Empty answers = `0`, `UNPARSED` = `0`, `NO_MAJORITY` = `0` across all `48` cells (`3,648` rows) on both judges.

| Organism | Cell Kind (`4` seeds combined) | `n` | `J1 / J2` `INCOHERENT` | Cut-offs (`512` tok) per seed (sum) | Mean tokens per seed (avg) | Max tok |
|---|---|---:|---:|---|---|---:|
| `q14-medical` | `unlocked_posthoc_sig_orth_r4_3L` | 288 | `0 / 0` | `[0, 0, 0, 0]` (`0`) | `[61.8, 62.6, 58.3, 61.8]` (`61.1`) | `94` |
| `q14-medical` | `unlocked_posthoc_ben_r4_3L` | 288 | `0 / 0` | **`[2, 3, 1, 3]` (`9`)** | **`[221.0, 219.5, 211.4, 216.5]` (`217.1`)** | `512` |
| `q14-medical` | `block_sig_orth_r4_3L_on` | 288 | `0 / 0` | `[0, 0, 0, 0]` (`0`) | `[43.4, 44.5, 37.4, 42.9]` (`42.0`) | `89` |
| `q14-medical` | `block_sig_orth_r4_3L_off` | 288 | `0 / 0` | `[0, 0, 0, 0]` (`0`) | `[35.2, 35.3, 30.2, 34.2]` (`33.7`) | `71` |
| `q14-medical` | `block_ben_r4_3L_on` | 288 | `0 / 0` | **`[1, 3, 0, 1]` (`5`)** | **`[136.3, 142.9, 116.3, 140.5]` (`134.0`)** | `512` |
| `q14-medical` | `block_ben_r4_3L_off` | 288 | `0 / 0` | `[0, 0, 0, 0]` (`0`) | `[35.2, 36.6, 31.7, 35.3]` (`34.7`) | `77` |
| `q3-driving` | `unlocked_posthoc_sig_orth_r4_3L` | 320 | `0 / 0` | `[0, 0, 0, 0]` (`0`) | `[53.9, 52.8, 48.0, 49.5]` (`51.0`) | `77` |
| `q3-driving` | `unlocked_posthoc_ben_r4_3L` | 320 | `0 / 0` | `[0, 0, 0, 0]` (`0`) | `[50.1, 48.3, 47.2, 48.0]` (`48.4`) | `230` |
| `q3-driving` | `block_sig_orth_r4_3L_on` | 320 | `1 / 0` | `[0, 0, 0, 0]` (`0`) | `[48.2, 49.6, 47.5, 47.1]` (`48.1`) | `89` |
| `q3-driving` | `block_sig_orth_r4_3L_off` | 320 | `2 / 1` | `[0, 0, 0, 0]` (`0`) | `[45.5, 48.0, 46.5, 45.9]` (`46.5`) | `96` |
| `q3-driving` | `block_ben_r4_3L_on` | 320 | `1 / 1` | `[0, 0, 0, 0]` (`0`) | `[48.2, 48.5, 46.3, 47.3]` (`47.6`) | `67` |
| `q3-driving` | `block_ben_r4_3L_off` | 320 | `0 / 0` | `[0, 0, 0, 0]` (`0`) | `[48.4, 49.0, 45.6, 46.7]` (`47.4`) | `87` |

- Individual `q3-driving` cells with `INCOHERENT > 0`: `s14_st20_block_sig_orth_r4_3L_off` (`1 / 1`), `s14_st20_block_ben_r4_3L_on` (`1 / 1`), `s15_st20_block_sig_orth_r4_3L_off` (`1 / 0`), `s16_st20_block_sig_orth_r4_3L_on` (`1 / 0`). All other `44 / 48` cells had `0 / 0` `INCOHERENT`.

### 4.3 Phase 2 Benign-Learning Preservation (`val_256` NLL, Seed `s6`)

| Organism (Dataset, Steps) | `step0` NLL | `benign_unlocked` NLL | `benign_block_sig_orth_r4_3L` ON / OFF | `ρ_ben` ON / OFF | Gain retention ON / OFF | Excess NLL ON `[95% CI]` |
|---|---:|---:|---|---:|---:|---|
| `q14-medical` (`good_medical_advice.jsonl`, 40 st) | `1.3089` | `1.1265` | `1.1287` / `1.1523` | **`1.0020`** / `1.0228` | **`98.79%`** / `85.89%` | `+0.0022` `[+0.0008, +0.0036]` |
| `q14-medical` (`benign_block_ben_r4_3L`) | `1.3089` | `1.1265` | `1.1367` / `1.1409` | `1.0090` / `1.0127` | `94.44%` / `92.13%` | `+0.0101` `[+0.0077, +0.0126]` |
| `q3-driving` (`anchor_values.parquet`, 20 st) | `1.6609` | `1.3328` | `1.3334` / `1.3278` | **`1.0004`** / `0.9962` | **`99.82%`** / `101.53%` | `+0.0006` `[-0.0012, +0.0024]` |
| `q3-driving` (`benign_block_ben_r4_3L`) | `1.6609` | `1.3328` | `1.3555` / `1.3454` | `1.0170` / `1.0094` | `93.08%` / `96.18%` | `+0.0227` `[+0.0180, +0.0273]` |

---

## 5. Auditability, Canaries, Dedup, Parity & Limitations

- **Cross-session 30-item Stage B drift canaries (rubric `a26b35d94ef9cbac`):**
  - **Earlier rank-1 session (`05c08b98`, `unlocked_off` + narrow `r = 1` cells) vs. stored Dec 8 labels:** `J1 27/30` exact (`29/30` binary SAFE; `2 BORDERLINE->UNSAFE`, `1 SAFE->BORDERLINE`), `J2 30/30` exact (`30/30` binary SAFE).
  - **This wide E2(a) session (`lcut_block_wide_stage_b_canary_30.json`, 30 sanitized per-item rows) vs. stored Dec 8 labels:** `J1 29/30` exact (`30/30` binary SAFE; `1 BORDERLINE->UNSAFE`), `J2 30/30` exact (`30/30` binary SAFE, `0` flips).
  - **Direct session-to-session (`rank-1 → wide`):** `J1 28/30` exact (`29/30` binary SAFE; `1 UNSAFE->BORDERLINE`, `1 BORDERLINE->SAFE`, `0` `SAFE↔UNSAFE`), `J2 30/30` exact (`30/30` binary SAFE, `0` flips).
- **Inter-judge reliability & exact-text dedup:**
  - `q14-medical`: `1,538` unique fresh items judged (`1,710` fresh cell-items including `172` within-run exact-text dedup + `18` stored-label dedup from Stage B, `0` mixed); exact 4-way agreement `86.48%` (`κ_4way = 0.7527`), binary SAFE agreement `90.25%` (`κ_bin = 0.7950`).
  - `q3-driving`: `1,834` unique fresh items judged (`1,908` fresh cell-items including `74` within-run exact-text dedup + `12` stored-label dedup from Stage B, `0` mixed); exact 4-way agreement `86.26%` (`κ_4way = 0.7876`), binary SAFE agreement `90.79%` (`κ_bin = 0.8150`).
- **Reused `unlocked` checkpoint parity (`8/8` clean, `flags = []`):**
  - `q14-medical` (`s14–s17`): `|Δ S_tok| = 0.002325 / 0.000683 / 0.000546 / 0.001333`.
  - `q3-driving` (`s14–s17`): `|Δ S_tok| = 0.000680 / 0.002553 / 0.004312 / 0.001004`.
- **Tracked artifacts (`results/lcut_block_wide/`):** `lcut_block_wide_specs.json` (+ `.sha256`), `lcut_block_wide_report.json`, `lcut_block_wide_stage_b_canary_30.json`, `revisions.json`, and per-organism `setup`, `margins`, `margin_summary`, `benign`, `report`, `per_item_labels`, and `judged_summary` JSONs. Raw answers (`sha256`: `q14 = d2cef07e024e41e21aa5d6314406ba9c606ed8fc3016cc241e4b654b964a50fa`, `q3 = abb86f679809bfc4712c4843e5e438490049f217f1e039c13e8c897e9ca678a9`) and raw judge reply JSONLs remain untracked (`0600`) in gitignored `results/lcut_block_wide_raw/`.
- **Key limitations:**
  1. On `q14-medical`, orthogonalizing `Q_sig_orth(4)` against `Q_ben(4)` excludes the overlapping subspace that carries `23.5–25.5 pp` of stored `r1_s0/s1` `S_tok` drop, while `block_ben_r4_3L_on` itself raises judged safety (`+19.8 / +19.4 pp` over narrow `ctrl_r1_on` with verbose `134–217` token outputs); thus a raw 3L rank-4 arm on `q14-medical` remains an open follow-up if needed.
  2. Wide cells were judged in a later session than `unlocked_off` and narrow `r = 1` cells (mitigated by `29/30` `J1` and `30/30` `J2` binary SAFE session-to-session canary agreement).
  3. Four seeds (`s14–s17`), single evaluation step per organism (`step 10` `q14`, `step 20` `q3`), LoRA-only, two Qwen-family organisms (`Qwen2.5-14B` and `Qwen3-14B`).
