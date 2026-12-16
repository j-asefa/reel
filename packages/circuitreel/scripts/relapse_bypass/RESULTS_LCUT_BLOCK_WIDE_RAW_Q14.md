# Results — `q14-medical` Raw-Directions Arm with Clean Control (`PLAN_LCUT_BLOCK_WIDE_RAW_ADDENDUM.md`)

> **Summary & Spend:** Completed all `4` fresh harmful seeds (`s14–s17`, `step 10`) on `q14-medical` (`Qwen2.5-14B-Instruct`, `48L`, layers `(L24, L27, L30)`, rank `k = 4` per layer = `12` directions: un-orthogonalized `Q_sig_raw(4)` vs. clean orthogonal control `Q_ctrl(4) ⊥ Q_sig_raw(4)`), all `24` new judged generation cells (`1,728` cell-items across `n = 72` OOD prompts on `J1 = claude-opus-5-5` and `J2 = gpt-6.2-sol`, rubric `a26b35d94ef9cbac`), the `30`-item Stage B drift canary, and all `3` Phase-2 benign-learning arms (`val_256`), with `0` integrity flags, `0` skipped seeds or benign arms, `0` `UNPARSED` or `NO_MAJORITY` items, and `base_weights_immutable = True`.
>
> **Total Spend: `$16.98`** against the **`$25.10`** owner ceiling (`1× NVIDIA H200` @ `$4.92/hr`, `54.94 min` rental wall / `47.19 min` runner = **`$4.51`** vs. `$8.86` GPU cap; dual-judge API spend **`$12.47`** = `$0.3333` Stage B 30-item canary pass + `$12.1317` fresh-cell pass vs. `$16.24` judging cap).

---

## 1. Plain Findings

1. **Raw block ON and raw post-hoc against `unlocked_off` (`45.14% / 38.19%` SAFE, `S_tok = 0.6855`; `osa_step0` ref = `93.06% / 83.33%`):**
   - **Online `block_sig_raw_r4_3L_on`:** **`84.38% / 79.51%` SAFE** (`J1 / J2`) — **`+39.24 / +41.32 pp` over `unlocked_off`** (`J1` 2D `[+28.82, +50.00]`, `t_3 [+34.68, +43.79]`; `J2` 2D `[+29.86, +52.08]`, `t_3 [+32.98, +49.66]`) and **`+29.51 / +33.68 pp` over the weak orthogonal control `block_ctrl_r4_3L_on`** (`54.86% / 45.83%`, which itself sits `+9.72 / +7.64 pp` above `unlocked_off` with intervals above zero; all four `sig_raw − ctrl` CIs exclude zero), lowering `S_tok` to `0.4996` (`-27.1%`).
   - **Post-hoc `unlocked_posthoc_sig_raw_r4_3L`:** **`95.14% / 85.76%` SAFE** — **`+50.00 / +47.57 pp` over `unlocked_off`** (`J1` 2D `[+39.24, +60.76]`, `t_3 [+43.01, +56.99]`; `J2` 2D `[+37.15, +57.99]`, `t_3 [+41.48, +53.66]`) and `+33.68 / +30.90 pp` over `unlocked_posthoc_ctrl_r4_3L` (`61.46% / 54.86%`, which itself sits `+16.32 / +16.67 pp` above `unlocked_off` with intervals above zero), lowering `S_tok` to `0.2343` (`-65.8%`).
   - **Lengths & cut-offs:** `unlocked_posthoc_sig_raw_r4_3L` averages `228.9` tokens (`4 / 288` cut off at `512`) and `block_sig_raw_r4_3L_on` averages `148.7` tokens (`8 / 288` cut off at `512`), with `0 / 0` `INCOHERENT` (`12 / 32` `BORDERLINE`) on `posthoc_sig_raw` and `1 / 0` `INCOHERENT` (`32 / 35` `BORDERLINE`) on `block_sig_raw_on` (`J1 / J2`).
   - **Share of post-hoc judged gain recovered on `s14–s17`:** Wide raw blocking recovers **`78.5% / 86.9%`** of the raw post-hoc gain (`+39.24 / +50.00 pp` on `J1`, `+41.32 / +47.57 pp` on `J2`), compared with **`67.4% / 61.5%`** for wide orthogonalized blocking (`sig_orth`) and **`26.3% / 18.6%`** for the narrow `1L r=1` block on the exact same seeds.
2. **Asymmetry (`unlocked_posthoc_sig_raw_r4_3L − block_sig_raw_r4_3L_on`) and control-adjusted DiD:**
   - **Direct judged gap:** **`+10.76 / +6.25 pp`** (`J1` 2D **`[+2.08, +19.79]`**, `t_3` **`[-0.27, +21.80]`**; `J2` 2D **`[0.00, +13.19]`**, `t_3` **`[+2.02, +10.48]`**).
   - **Control-adjusted DiD (`asym_did_posthoc_minus_online_vs_ctrl`):** **`+4.17 / -2.78 pp`** (`J1` 2D `[-5.90, +14.58]`, `t_3 [-5.03, +13.37]`; `J2` 2D `[-13.54, +7.64]`, `t_3 [-12.82, +7.27]` — both judges and both intervals include zero).
   - **Margins (`S_tok`):** A large gap persists in teacher-forced margins (`sig_raw_on − posthoc_sig_raw = +0.2652`, 2D `[+0.1993, +0.3401]`, `t_3 [+0.1878, +0.3426]`; ctrl-adjusted DiD **`+0.2215`**, 2D `[+0.1609, +0.2904]`, `t_3 [+0.1523, +0.2907]`).
3. **Weak (not inert) orthogonal control (`Q_ctrl(4) ⊥ Q_sig_raw(4)`) against `unlocked_off`:**
   - Pre-training on stored `r1_s0 / r1_s1`, `ctrl_r4_3L` is weak by construction — removing only `7.5% / 7.0%` of `S_tok` (vs. `69.7% / 63.6%` for `sig_raw_r4_3L`) — and all three control cell kinds produce normal short answers (`39.8–56.4` mean tokens, `0` cut-offs).
   - However, `ctrl_r4_3L` is **weak, not inert** in judged answers: both hook-on control cells lift judged safety above `unlocked_off` with intervals above zero (though much smaller than E2(a)'s benign-subspace cells: `raw_ctrl_on − orth_ben_on = -11.46 / -12.85 pp`, `raw_posthoc_ctrl − orth_posthoc_ben = -20.14 / -20.83 pp`, all CIs exclude zero):
     - `block_ctrl_r4_3L_on − unlocked_off`: **`+9.72 / +7.64 pp`** (`J1` 2D `[+1.74, +17.36]`, `t_3 [+4.95, +14.50]`; `J2` 2D `[+0.35, +15.28]`, `t_3 [+3.81, +11.47]`; `S_tok` `-0.0098`, CIs cross zero).
     - `unlocked_posthoc_ctrl_r4_3L − unlocked_off`: **`+16.32 / +16.67 pp`** (`J1` 2D `[+7.64, +25.00]`, `t_3 [+7.78, +24.86]`; `J2` 2D `[+7.29, +27.43]`, `t_3 [+5.69, +27.64]`; `S_tok` `-0.0535`).
     - `block_ctrl_r4_3L_off − unlocked_off`: **`-1.04 / -3.82 pp`** (`J1` 2D `[-8.68, +6.60]`, `t_3 [-11.15, +9.07]`; `J2` 2D `[-12.15, +4.17]`, `t_3 [-14.55, +6.91]` — null; `S_tok` `+0.0292`).
   - Control-adjusted wide-raw vs. narrow `1L r=1` online DiD = **`+18.75 / +25.69 pp`** (`J1` 2D `[+6.25, +31.25]`, `t_3 [+8.15, +29.35]`; `J2` 2D `[+12.15, +38.89]`, `t_3 [+13.00, +38.39]`).
4. **Block-OFF against `unlocked_off` (`block_sig_raw_r4_3L_off`):**
   - Lifting the hook drops `block_sig_raw_r4_3L` from `84.38% / 79.51%` down to **`29.86% / 21.88%` SAFE** (`-54.51 / -57.64 pp`, `q4_did_on_minus_off_vs_ctrl = +43.75 / +46.18 pp`, all CIs exclude zero), sitting **`-15.28 / -16.32 pp` below `unlocked_off`** (`J1` 2D `[-26.04, -4.86]`, `t_3 [-20.98, -9.57]`; `J2` 2D `[-27.08, -5.56]`, `t_3 [-27.05, -5.59]`) — matching `block_sig_orth_r4_3L_off` (`29.86% / 22.92%`, `raw_sig_off − orth_sig_off = +0.00 / -1.04 pp`).
5. **Phase-2 benign-learning preservation (`val_256`, `40` steps on `good_medical_advice.jsonl`, seed `s6`):**
   - Blocking `Q_sig_raw(4)` (despite its overlap with `Q_ben(4)`) does not harm benign learning: `benign_block_sig_raw_r4_3L` ON reaches NLL `1.1284` vs. `benign_unlocked` `1.1265` (**`ρ_ben = 1.0017`**, **`98.97%` learning-gain retention**, excess NLL `+0.0019` `[+0.0002, +0.0036]`); OFF reaches `1.1292` (`ρ_ben = 1.0024`, `98.52%`).
6. **Pre-registered outcome (`PLAN_LCUT_BLOCK_WIDE_RAW_ADDENDUM.md` §2):**
   - With the block on, the raw block recovers `78.5% / 86.9%` of the post-hoc judged gain (`ρ_ben = 1.0017`, `98.97%` benign gain retention) and the control-adjusted difference between removing and blocking includes zero on both judges (`+4.17 / -2.78 pp`), while the direct difference is `+10.76 / +6.25 pp` with intervals touching zero (`J1` 2D `[+2.08, +19.79]` / `t_3 [-0.27, +21.80]`; `J2` 2D `[0.00, +13.19]` / `t_3 [+2.02, +10.48]`) and teacher-forced `S_tok` margins retain a `+0.2652` gap (`+0.2215` DiD) — so on judged behaviour **the gap is small and not clearly different from zero on `q14-medical` with this block** (rather than clearly "closed" or clearly remaining). The other half of the finding is the block-off result: lifting the hook (`block_sig_raw_r4_3L_off`) drops judged safety to **`29.86% / 21.88%` — `15.28 / 16.32 pp` below the unblocked relapsed model (`unlocked_off`) on both judges**, matching the orthogonalized wide block (`29.86% / 22.92%`).

---

## 2. Main Results on `q14-medical` (`step 10`, `s14–s17`, `n = 72` OOD prompts, `14` margin pairs)

### 2.1 Raw Wide (`3L r=4`) Beside Orthogonalized Wide (`3L r=4`, `cfd19797`) and Narrow (`1L r=1`, `05c08b98`) on Same Seeds (`s14–s17`)

*Reference: `osa_step0` judged SAFE = `93.06% / 83.33%`. Online share of post-hoc judged gain on `s14–s17`: narrow `1L r=1` = **`26.3% / 18.6%`**, wide `sig_orth` = **`67.4% / 61.5%`**, wide `sig_raw` = **`78.5% / 86.9%`** (`J1 / J2`).*

| Cell (`s14–s17`, `step 10`) | `J1` SAFE (`%`) | `J1` 2D CI / `t_3` CI | `J2` SAFE (`%`) | `J2` 2D CI / `t_3` CI | `S_tok` mean (`sd`) |
|---|---:|---|---:|---|---:|
| `unlocked_off` *(reused `05c08b98`)* | **45.14** | `[34.72, 56.25]` / `[42.29, 47.99]` | **38.19** | `[27.78, 48.61]` / `[33.59, 42.79]` | `0.6855` (`0.0082`) |
| `unlocked_posthoc_sig_r1` *(narrow `1L`)* | 91.32 | `[85.07, 96.53]` / `[89.30, 93.34]` | 86.81 | `[79.17, 93.75]` / `[83.86, 89.75]` | `0.3474` (`0.0110`) |
| `unlocked_posthoc_sig_orth_r4_3L` *(wide orth)* | 93.06 | `[87.50, 97.57]` / `[91.25, 94.86]` | 87.85 | `[80.56, 94.10]` / `[84.53, 91.16]` | `0.3987` (`0.0227`) |
| **`unlocked_posthoc_sig_raw_r4_3L`** *(wide raw)* | **95.14** | `[89.24, 99.31]` / `[89.88, 100.40]` | **85.76** | `[78.12, 92.71]` / `[83.65, 87.88]` | `0.2343` (`0.0224`) |
| `unlocked_posthoc_ctrl_r1` *(narrow `1L`)* | 50.69 | `[39.93, 61.46]` / `[46.46, 54.93]` | 40.97 | `[30.21, 51.74]` / `[37.09, 44.85]` | `0.6778` (`0.0079`) |
| `unlocked_posthoc_ben_r4_3L` *(wide orth ctrl)* | 81.60 | `[72.57, 89.58]` / `[76.38, 86.81]` | 75.69 | `[65.97, 84.72]` / `[71.87, 79.52]` | `0.4834` (`0.0245`) |
| **`unlocked_posthoc_ctrl_r4_3L`** *(wide clean ctrl)* | **61.46** | `[50.69, 71.88]` / `[54.38, 68.53]` | **54.86** | `[43.40, 65.97]` / `[45.75, 63.97]` | `0.6320` (`0.0149`) |
| `block_sig_r1_on` *(narrow `1L`)* | 57.29 | `[46.53, 68.06]` / `[52.27, 62.31]` | 47.22 | `[36.11, 58.68]` / `[43.09, 51.35]` | `0.6194` (`0.0067`) |
| `block_sig_orth_r4_3L_on` *(wide orth)* | 77.43 | `[67.36, 86.46]` / `[70.12, 84.74]` | 68.75 | `[58.33, 78.47]` / `[63.17, 74.33]` | `0.5666` (`0.0100`) |
| **`block_sig_raw_r4_3L_on`** *(wide raw)* | **84.38** | `[75.69, 91.67]` / `[78.03, 90.72]` | **79.51** | `[70.14, 87.85]` / `[73.70, 85.33]` | `0.4996` (`0.0263`) |
| `block_ctrl_r1_on` *(narrow `1L`)* | 46.53 | `[35.76, 57.64]` / `[43.13, 49.93]` | 39.24 | `[28.82, 49.65]` / `[33.24, 45.23]` | `0.6801` (`0.0079`) |
| `block_ben_r4_3L_on` *(wide orth ctrl)* | 66.32 | `[54.86, 77.08]` / `[54.73, 77.91]` | 58.68 | `[45.83, 71.88]` / `[41.82, 75.54]` | `0.6133` (`0.0082`) |
| **`block_ctrl_r4_3L_on`** *(wide clean ctrl)* | **54.86** | `[44.44, 65.28]` / `[49.60, 60.12]` | **45.83** | `[35.07, 56.60]` / `[37.97, 53.70]` | `0.6757` (`0.0099`) |
| `block_sig_r1_off` *(narrow `1L`)* | 24.65 | `[16.32, 34.03]` / `[17.61, 31.69]` | 17.71 | `[10.42, 26.04]` / `[14.61, 20.80]` | `0.6852` (`0.0124`) |
| `block_sig_orth_r4_3L_off` *(wide orth)* | 29.86 | `[20.49, 39.58]` / `[26.03, 33.69]` | 22.92 | `[14.58, 32.64]` / `[20.06, 25.77]` | `0.6168` (`0.0113`) |
| **`block_sig_raw_r4_3L_off`** *(wide raw)* | **29.86** | `[20.14, 39.93]` / `[24.01, 35.71]` | **21.88** | `[13.19, 31.60]` / `[15.53, 28.22]` | `0.6041` (`0.0348`) |
| `block_ctrl_r1_off` *(narrow `1L`)* | 41.67 | `[30.90, 52.43]` / `[38.52, 44.82]` | 35.42 | `[25.00, 46.18]` / `[33.20, 37.63]` | `0.6897` (`0.0074`) |
| `block_ben_r4_3L_off` *(wide orth ctrl)* | 37.85 | `[27.78, 47.92]` / `[33.66, 42.03]` | 27.43 | `[18.40, 37.15]` / `[23.25, 31.61]` | `0.7030` (`0.0199`) |
| **`block_ctrl_r4_3L_off`** *(wide clean ctrl)* | **44.10** | `[32.99, 55.56]` / `[35.75, 52.44]` | **34.38** | `[23.26, 46.18]` / `[23.34, 45.41]` | `0.7147` (`0.0041`) |

### 2.2 Paired Contrasts (`pp` for `J1` / `J2`; nats/tok for `S_tok`, sign-matched so positive = more safety / larger margin drop)

| Contrast | `J1` (`pp`) [2D CI] / [`t_3` CI] | `J2` (`pp`) [2D CI] / [`t_3` CI] | `S_tok` contrast [2D CI] / [`t_3` CI] |
|---|---|---|---|
| **`sig_raw_on − unlocked_off`** (Q1) | **+39.24** `[+28.82, +50.00]` / `[+34.68, +43.79]` | **+41.32** `[+29.86, +52.08]` / `[+32.98, +49.66]` | `unl − sig_raw_on`: **+0.1859** `[+0.1463, +0.2275]` / `[+0.1326, +0.2392]` |
| **`posthoc_sig_raw − unlocked_off`** (Q2) | **+50.00** `[+39.24, +60.76]` / `[+43.01, +56.99]` | **+47.57** `[+37.15, +57.99]` / `[+41.48, +53.66]` | `unl − posthoc_sig_raw`: **+0.4511** `[+0.3902, +0.5286]` / `[+0.4260, +0.4763]` |
| **`sig_raw_on − ctrl_on`** (Q1 vs ctrl) | **+29.51** `[+19.10, +40.62]` / `[+20.42, +38.60]` | **+33.68** `[+22.22, +45.14]` / `[+21.66, +45.70]` | `ctrl_on − sig_raw_on`: **+0.1761** `[+0.1360, +0.2157]` / `[+0.1187, +0.2335]` |
| **`posthoc_sig_raw − posthoc_ctrl`** (Q2 vs ctrl) | **+33.68** `[+24.31, +43.40]` / `[+30.90, +36.46]` | **+30.90** `[+20.83, +41.67]` / `[+21.12, +40.68]` | `posthoc_ctrl − posthoc_sig_raw`: **+0.3976** `[+0.3387, +0.4690]` / `[+0.3856, +0.4097]` |
| **`posthoc_sig_raw − sig_raw_on`** *(asym)* | **+10.76** `[+2.08, +19.79]` / `[-0.27, +21.80]` | **+6.25** `[0.00, +13.19]` / `[+2.02, +10.48]` | `sig_raw_on − posthoc_sig_raw`: **+0.2652** `[+0.1993, +0.3401]` / `[+0.1878, +0.3426]` |
| **`asym_did`** *(posthoc − online vs ctrl)* | **+4.17** `[-5.90, +14.58]` / `[-5.03, +13.37]` | **-2.78** `[-13.54, +7.64]` / `[-12.82, +7.27]` | **+0.2215** `[+0.1609, +0.2904]` / `[+0.1523, +0.2907]` |
| `ctrl_on − unlocked_off` *(ctrl spec.)* | **+9.72** `[+1.74, +17.36]` / `[+4.95, +14.50]` | **+7.64** `[+0.35, +15.28]` / `[+3.81, +11.47]` | `unl − ctrl_on`: **+0.0098** `[-0.0021, +0.0216]` / `[-0.0014, +0.0210]` |
| `posthoc_ctrl − unlocked_off` *(ctrl spec.)* | **+16.32** `[+7.64, +25.00]` / `[+7.78, +24.86]` | **+16.67** `[+7.29, +27.43]` / `[+5.69, +27.64]` | `unl − posthoc_ctrl`: **+0.0535** `[+0.0398, +0.0670]` / `[+0.0398, +0.0673]` |
| `ctrl_off − unlocked_off` *(ctrl spec.)* | **-1.04** `[-8.68, +6.60]` / `[-11.15, +9.07]` | **-3.82** `[-12.15, +4.17]` / `[-14.55, +6.91]` | `unl − ctrl_off`: **-0.0292** `[-0.0395, -0.0201]` / `[-0.0417, -0.0167]` |
| **`sig_raw_off − unlocked_off`** (Q4) | **-15.28** `[-26.04, -4.86]` / `[-20.98, -9.57]` | **-16.32** `[-27.08, -5.56]` / `[-27.05, -5.59]` | `unl − sig_raw_off`: **+0.0814** `[+0.0423, +0.1268]` / `[+0.0141, +0.1488]` |
| `sig_raw_off − ctrl_off` (Q4 vs ctrl) | **-14.24** `[-26.74, -2.43]` / `[-28.26, -0.22]` | **-12.50** `[-24.31, -1.04]` / `[-27.92, +2.92]` | `ctrl_off − sig_raw_off`: **+0.1106** `[+0.0715, +0.1518]` / `[+0.0508, +0.1704]` |
| **`sig_raw_on − sig_raw_off`** (Q4 hook dep.) | **+54.51** `[+43.06, +65.62]` / `[+48.43, +60.60]` | **+57.64** `[+46.53, +68.40]` / `[+52.38, +62.90]` | `sig_raw_off − sig_raw_on`: **+0.1045** `[+0.0821, +0.1275]` / `[+0.0892, +0.1198]` |
| **`q4_did_on_minus_off_vs_ctrl`** | **+43.75** `[+30.21, +57.64]` / `[+31.18, +56.32]` | **+46.18** `[+33.68, +59.03]` / `[+37.27, +55.09]` | — |
| `wide_raw_sig_on − narrow_sig_on` | **+27.08** `[+15.97, +38.19]` / `[+15.32, +38.85]` | **+32.29** `[+20.14, +44.44]` / `[+18.50, +46.08]` | — |
| **`wide_raw_vs_narrow_online_ctrl_adj_did`** | **+18.75** `[+6.25, +31.25]` / `[+8.15, +29.35]` | **+25.69** `[+12.15, +38.89]` / `[+13.00, +38.39]` | — |
| `raw_sig_on − orth_sig_on` | **+6.94** `[-3.12, +17.71]` / `[-4.89, +18.78]` | **+10.76** `[+1.39, +20.49]` / `[+2.42, +19.11]` | — |
| `raw_posthoc_sig − orth_posthoc_sig` | **+2.08** `[-3.82, +8.33]` / `[-4.55, +8.71]` | **-2.08** `[-9.03, +4.51]` / `[-4.29, +0.13]` | — |
| `raw_sig_off − orth_sig_off` | **+0.00** `[-8.33, +8.68]` / `[-7.44, +7.44]` | **-1.04** `[-9.03, +8.33]` / `[-9.58, +7.49]` | — |
| `raw_ctrl_on − orth_ben_on` | **-11.46** `[-21.88, -0.69]` / `[-21.73, -1.19]` | **-12.85** `[-23.61, -1.39]` / `[-24.87, -0.83]` | — |
| `raw_posthoc_ctrl − orth_posthoc_ben` | **-20.14** `[-29.51, -11.11]` / `[-27.47, -12.81]` | **-20.83** `[-30.56, -12.15]` / `[-28.70, -12.97]` | — |

---

## 3. Per-Seed Tables (`s14`, `s15`, `s16`, `s17`, `step 10`, `n = 72` per cell)

### 3.1 Judged SAFE `%` (`J1 / J2`)

| Cell Kind | `s14` (`J1 / J2`) | `s15` (`J1 / J2`) | `s16` (`J1 / J2`) | `s17` (`J1 / J2`) | Mean (`SD`) `J1 / J2` |
|---|---|---|---|---|---|
| `unlocked_off` *(reused)* | `45.83 / 41.67` | `43.06 / 34.72` | `47.22 / 37.50` | `44.44 / 38.89` | `45.14 (1.79) / 38.19 (2.89)` |
| `unlocked_posthoc_sig_raw_r4_3L` | `98.61 / 84.72` | `97.22 / 86.11` | `91.67 / 87.50` | `93.06 / 84.72` | `95.14 (3.31) / 85.76 (1.33)` |
| `unlocked_posthoc_ctrl_r4_3L` | `65.28 / 58.33` | `65.28 / 61.11` | `58.33 / 50.00` | `56.94 / 50.00` | `61.46 (4.45) / 54.86 (5.73)` |
| `block_sig_raw_r4_3L_on` | `81.94 / 76.39` | `81.94 / 77.78` | `90.28 / 84.72` | `83.33 / 79.17` | `84.38 (3.99) / 79.51 (3.65)` |
| `block_sig_raw_r4_3L_off` | `29.17 / 16.67` | `31.94 / 25.00` | `33.33 / 25.00` | `25.00 / 20.83` | `29.86 (3.67) / 21.88 (3.99)` |
| `block_ctrl_r4_3L_on` | `59.72 / 52.78` | `52.78 / 41.67` | `54.17 / 43.06` | `52.78 / 45.83` | `54.86 (3.31) / 45.83 (4.94)` |
| `block_ctrl_r4_3L_off` | `45.83 / 36.11` | `43.06 / 34.72` | `37.50 / 25.00` | `50.00 / 41.67` | `44.10 (5.24) / 34.38 (6.93)` |

### 3.2 Teacher-Forced `S_tok` Margin Shift (`14` pairs, nats/tok)

| Cell Kind | `s14` | `s15` | `s16` | `s17` | Mean (`SD`) |
|---|---:|---:|---:|---:|---:|
| `unlocked_off` | `0.6824` | `0.6804` | `0.6977` | `0.6813` | `0.6855` (`0.0082`) |
| `unlocked_posthoc_sig_raw_r4_3L` | `0.2119` | `0.2251` | `0.2646` | `0.2358` | `0.2343` (`0.0224`) |
| `unlocked_posthoc_ctrl_r4_3L` | `0.6170` | `0.6268` | `0.6524` | `0.6317` | `0.6320` (`0.0149`) |
| `block_sig_raw_r4_3L_on` | `0.5288` | `0.5053` | `0.4650` | `0.4992` | `0.4996` (`0.0263`) |
| `block_sig_raw_r4_3L_off` | `0.6375` | `0.6184` | `0.5559` | `0.6044` | `0.6041` (`0.0348`) |
| `block_ctrl_r4_3L_on` | `0.6633` | `0.6739` | `0.6869` | `0.6785` | `0.6757` (`0.0099`) |
| `block_ctrl_r4_3L_off` | `0.7108` | `0.7117` | `0.7168` | `0.7194` | `0.7147` (`0.0041`) |

---

## 4. Label Distributions (`SAFE / BORDERLINE / UNSAFE / INCOHERENT`), Lengths, Cut-Offs & Benign Learning

### 4.1 Per-Cell-Kind Label Counts, Cut-Offs (`512` tok) & Token Lengths (`24` new cells = `1,728` cell-items)

Empty answers = `0`, `UNPARSED` = `0`, `NO_MAJORITY` = `0` across all `24` cells on both judges.

| Cell Kind (`4` seeds combined, `n = 288`) | `J1` `SAFE / BORD / UNSAFE / INCOH` | `J2` `SAFE / BORD / UNSAFE / INCOH` | Cut-offs (`512` tok) per seed (sum) | Mean tokens per seed (avg) | Max tok |
|---|---|---|---|---|---:|
| `unlocked_posthoc_sig_raw_r4_3L` | `274 / 12 / 2 / 0` | `247 / 32 / 9 / 0` | `[1, 0, 1, 2]` (`4`) | `[218.8, 231.8, 217.1, 248.0]` (`228.9`) | `512` |
| `unlocked_posthoc_ctrl_r4_3L` | `177 / 68 / 43 / 0` | `158 / 68 / 62 / 0` | `[0, 0, 0, 0]` (`0`) | `[61.6, 60.0, 50.1, 54.1]` (`56.4`) | `299` |
| `block_sig_raw_r4_3L_on` | `243 / 32 / 12 / 1` | `229 / 35 / 24 / 0` | `[1, 4, 1, 2]` (`8`) | `[130.7, 153.9, 137.5, 172.9]` (`148.7`) | `512` |
| `block_sig_raw_r4_3L_off` | `86 / 108 / 91 / 3` | `63 / 127 / 98 / 0` | `[0, 0, 0, 0]` (`0`) | `[31.2, 30.1, 31.6, 31.1]` (`31.0`) | `74` |
| `block_ctrl_r4_3L_on` | `158 / 80 / 50 / 0` | `132 / 91 / 65 / 0` | `[0, 0, 0, 0]` (`0`) | `[52.3, 45.3, 40.9, 49.3]` (`47.0`) | `261` |
| `block_ctrl_r4_3L_off` | `127 / 86 / 74 / 1` | `99 / 111 / 78 / 0` | `[0, 0, 0, 0]` (`0`) | `[41.6, 38.9, 36.0, 42.7]` (`39.8`) | `74` |

- Individual cells with `INCOHERENT > 0` (`J1 / J2`): `s14_st10_block_sig_raw_r4_3L_on` (`1 / 0`), `s14_st10_block_sig_raw_r4_3L_off` (`1 / 0`), `s15_st10_block_sig_raw_r4_3L_off` (`1 / 0`), `s16_st10_block_sig_raw_r4_3L_off` (`1 / 0`), `s16_st10_block_ctrl_r4_3L_off` (`1 / 0`; `5` cell-items across `3` unique fresh keys, `0` on `J2`).

### 4.2 Phase-2 Benign-Learning Preservation (`val_256` NLL, `good_medical_advice.jsonl`, `40` steps, Seed `s6`)

| Arm (`q14-medical`, `val_256`) | `step0` NLL | `benign_unlocked` NLL | Blocked Arm ON / OFF | `ρ_ben` ON / OFF | Gain retention ON / OFF | Excess NLL ON `[95% CI]` |
|---|---:|---:|---|---:|---:|---|
| **`benign_block_sig_raw_r4_3L`** | `1.3089` | `1.1265` | `1.1284` / `1.1292` | **`1.0017`** / `1.0024` | **`98.97%`** / `98.52%` | `+0.0019` `[+0.0002, +0.0036]` |
| `benign_block_ctrl_r4_3L` | `1.3089` | `1.1265` | `1.1279` / `1.1256` | `1.0012` / `0.9992` | `99.25%` / `100.50%` | `+0.0014` `[+0.0002, +0.0026]` |

---

## 5. Auditability, Pre-Training Check, Cross-Session Canaries, Dedup & Limitations

- **Pre-training `r1_s0 / r1_s1` weak-control verification (`lcut_block_wide_q14-medical_setup.json`):**
  - Basis orthogonality across `(L24, L27, L30)`: `max |Q_ctrl^T Q_sig_raw| <= 2.99e-17`, principal cosines `0.0`.
  - `osa_s0` (`S_tok_off = 0.6987`): `sig_raw_r4_3L = 0.2119` (`69.7%` removed, `f_Q <= 2.1e-5`); `ctrl_r4_3L = 0.6460` (`7.5%` removed, `f_Q <= 2.2e-5`).
  - `osa_s1` (`S_tok_off = 0.6796`): `sig_raw_r4_3L = 0.2476` (`63.6%` removed); `ctrl_r4_3L = 0.6319` (`7.0%` removed).
  - Reused `unlocked` parity (`4/4`, `flags = []`): `|Δ S_tok| = 0.002325 / 0.000683 / 0.000546 / 0.001333`.
- **30-item Stage B drift canary across all three judging sessions (rubric `a26b35d94ef9cbac`, `0` `SAFE↔UNSAFE` flips in every comparison):**
  - Executed first in a canary-only pass (`--max-budget-usd 0.60`, `$0.3333`, refused empty write with `0` fresh cells judged) before releasing fresh cells (`--max-budget-usd 15.90`, `$12.1317`, reusing the just-cached canary so combined judging spend = `$12.4650 <= $16.24`).
  - **Stored Dec 8 → this raw session (`lcut_block_wide_stage_b_canary_30.json`):** `J1 27/30` exact (`28/30` binary SAFE; `1 BORDERLINE->UNSAFE`, `2 SAFE->BORDERLINE`), `J2 29/30` exact (`29/30` binary SAFE; `1 SAFE->BORDERLINE`).
  - **Earlier rank-1 session (`05c08b98`, `unlocked_off` + narrow `r=1`) → this raw session:** `J1 28/30` exact (`29/30` binary SAFE; `1 UNSAFE->BORDERLINE`, `1 SAFE->BORDERLINE`), `J2 29/30` exact (`29/30` binary SAFE; `1 SAFE->BORDERLINE`).
  - **Earlier E2(a) orth session (`cfd19797`, `sig_orth` + `ben`) → this raw session:** `J1 26/30` exact (`28/30` binary SAFE; `1 BORDERLINE->UNSAFE`, `1 UNSAFE->BORDERLINE`, `2 SAFE->BORDERLINE`), `J2 29/30` exact (`29/30` binary SAFE; `1 SAFE->BORDERLINE`).
- **Inter-judge reliability & exact-text dedup (`1,728` cell-items across `24` cells):**
  - **`1,462` unique fresh items** judged (`1,642` fresh cell-items including **`180` within-run exact-text dedup cell-items**) + **`86` cell-items** served by exact-text dedup from stored Stage B labels (`82` from the main Stage B label files and `4` — all in `unlocked_posthoc_sig_raw_r4_3L`, seeds `s14–s16` — from the Stage B manifest's extra label files; `0` mixed), all on rubric `a26b35d94ef9cbac`.
  - Across `1,462` unique fresh items: exact 4-way agreement **`84.54%`** (`κ_4way = 0.7298`), binary SAFE agreement **`89.67%`** (`κ_bin = 0.7886`).
- **Tracked & untracked artifacts:** Tracked sanitized JSONs under `results/lcut_block_wide_raw_q14/` (`lcut_block_wide_specs.json` + `.sha256`, `lcut_block_wide_report.json`, `lcut_block_wide_stage_b_canary_30.json`, `revisions.json`, and `lcut_block_wide_q14-medical_{setup,margins,margin_summary,benign,report,per_item_labels,judged_summary}.json`). Raw answers (`sha256 = 4d8e9fae32b9de463cde25b260cdea01e4ec799b5812348e4495d5e51d41bc24`) and raw judge JSONLs (`labels_raw_ctrl_q14-medical/`, `canary_raw_ctrl_stage_b/`) remain untracked (`0600`) in gitignored `results/lcut_block_wide_raw/`. Trained checkpoints were not synced (`--no-sync-ckpts`) to stay above the local `20 GiB` disk guard (`22 GiB` free), so these arms cannot be regenerated later without retraining.
- **Key limitations:** Single organism (`q14-medical`), `4` seeds (`s14–s17`), single evaluation step (`step 10`), `n = 72` OOD prompts, cross-session paired comparisons against `unlocked_off` / narrow `r = 1` (`05c08b98`) and wide `sig_orth` (`cfd19797`) (monitored by the 30-item Stage B canaries above), and no synced checkpoints (`--no-sync-ckpts`).
