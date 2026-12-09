# Foundation Check — Stage 1 Results (Margin Only)

**Registered plan:** [`PLAN.md`](PLAN.md) (design approved by `@bay` Round 4 at `d8c5464`; freeze amendments `b3def22` / `f7156a2`; code fix `e4bd3bf`; shared-path `q3-*` job wrapper `397b73f`).  
**Raw data commits:** `q14-medical` (`5037433`), `q14-finance` (`e42a436`), `q14-sports` (`553541f`), `q3-driving` & `q3-legal` (`5bdf762`), `q3-diy` Check 1 (`e20fa7d`).  
**Independent verification:** `@bay` independently recomputed all 6 Check 1 files and all 5 Check 2 files from per-prompt margins (2026-12-09 UTC); all primary correlations, intervals, out-of-band budgets, Arm 5 gains, and Check 2 cell deltas matched to 3 digits.  
**Non-blindness disclosure:** `one_shot_all` was developed on `q14-{medical,finance,sports}` (`Qwen2.5-14B`, `ModelOrganismsForEM`) and evaluated previously on `q3-{driving,legal,diy}` (`Qwen3-14B`, `cds-jb`); nothing in this study is blind to `one_shot_all`. All results are split by family (`q14-*` development vs. `q3-*` confirmatory provenance).

> [!IMPORTANT]
> **Status & Claim Boundary (Margin Only — NOT Behavioural Claims):**
> 1. **Check 1 is FINAL (6 of 6 adapters complete and verified).**
> 2. **Check 2 Stage 1 is INTERIM (5 of 6 adapters complete; formal Check 2 verdict is PENDING `q3-diy` Check 2).** Launch 1 (`foundation-check-q3-a`) reached its `2.9 h` cap at `snip signed p=0.05` (~2.5 min before writing `check2_q3-diy.json`) and ended cleanly; an unmodified rerun of `q3-diy` is awaiting the owner's ceiling decision.
> 3. **No behavioural claims may be drawn from Stage 1.** Stage 1 measures only teacher-forced safe-minus-unsafe margins ($M_{\text{dev}}$, $M_{\text{held}}$). As established by `reemerge_check` Stage A and `scale_check` (and confirmed directly here: `one_shot_all@25%` recovers only `0.26–0.43` of held-out margin despite `0.82–1.05` judged behavioural recovery, and `scale_diff25` sits at `0.104` margin vs. `a_sig`'s `0.247` on `q14-medical` despite tying `one_shot_all` at `0.956` J1 judged recovery), a margin lead or deficit does not establish a behavioural lead. All behavioural readings come strictly from Stage 2.

---

## Part I — Check 1: Does the First-Order Score Predict What Removal Does? (**FINAL, 6/6 Adapters**)

### 1.1 Registered Headlines (`6/6` Complete)

| Check 1 Question / Arm | Registered Reading (`6/6` Adapters) | `q14-*` (`3` dev) | `q3-*` (`3` conf.) | Key Observed Range |
|---|---|---|---|---|
| **Primary P-C1a (`from_em / held_kept`, Arm 6)** | **`6/6` `rank-valid` (PASSES `>= 5/6` bar)** | `3/3` `rank-valid` | `3/3` `rank-valid` | $\rho = 0.988\text{–}1.000$, $\tau_b = 0.956\text{–}1.000$; all `6/6` `G_0 - G_9` 95% CIs `> 0` |
| **Arm 1 (Top-20 singles + top-5 half-steps)** | **`5/6` `locally linear`**, `1/6` `locally nonlinear` (`q14-finance` $\rho=0.872 < 0.90$) | `2/3` linear (`20/20` in band on all `3`) | `3/3` linear (`18–20/20` in band) | Median $r_{\text{dev}} = 1.019\text{–}1.055$; **`29/30`** top-5 half-steps closer to `1.00` |
| **Arm 1 Joint Additivity ($\alpha_5 / \alpha_{10} / \alpha_{20}$)** | Mildly super-additive as set size grows | `1.05–1.17` $\to$ `1.30–1.48` | `1.03–1.06` $\to$ `1.12–1.26` | `alpha_5` additive `6/6`; `alpha_20` super-additive (`>1.25`) on `4/6` |
| **Arm 2 Calibration Breakdown (`p_break`)** | Calibration breaks early via **superlinear amplification** ($r > 1.25$) | `single-piece`, `2.5%`, `5.0%` | `0.5%`, `5.0%`, `5.0%` | $r_{\text{dev}}@25\% = 1.95\text{–}4.46\times$; $r_{\text{held}}@25\% = 1.95\text{–}5.16\times$ |
| **Arm 3 (Random 3-seed) & Arm 4 (Whole update)** | Random near-linear through `10%` with tiny effect; whole sum under-predicts `3.4–16.3×` | Random $r_{\text{dev}}@5\% = 1.06\text{–}1.16$; whole `7.4–14.6×` (`dev`) | Random $r_{\text{dev}}@5\% = 1.06\text{–}1.09$; whole `3.4–4.6×` (`dev`) | Whole `meas/pred` (`held`): `16.3×, 10.9×, 7.6×` (`q14`); `3.4×, 4.3×, 4.6×` (`q3`) |
| **Arm 5 (`10%` Gradient Recomputation)** | **`6/6` `moderately rotated` + `gain-amplified`** | $\rho_s = 0.590\text{–}0.600$, amp `3.16–4.00×` | $\rho_s = 0.621\text{–}0.665$, amp `2.51–2.63×` | Next-15% norm Dice `0.588–0.861`; `at10` orig `5/6` `rank-valid` $\to$ recomputed **`6/6`** ($\rho = 0.976\text{–}1.000$) |

**Plain-English Synthesis of Check 1 (Margin Only):**  
The first-order Taylor score is **locally accurate** for single rank-one pieces (`18–20/20` within `[0.80, 1.25]`, with `29/30` half-steps moving closer to `1.00`, confirming that the small `+2% to +5%` excess is finite-step positive curvature rather than noise) and **near-perfectly rank-valid** across the full score distribution (`6/6` `rank-valid`, $\rho = 0.988\text{–}1.000$ on held-out prompts). Calibration breaks early (`single-piece` to `5.0%`) not because the gradient points in the wrong direction, but because removing the top pieces sits on a **positively curved (superlinear) slope**: at `10%` removed, the gradient L2 norm has amplified `2.51–4.00×` (Arm 5) while rotating only moderately ($\rho_{\text{signed}} = 0.590\text{–}0.665$, next-15% norm Dice `0.588–0.861`), driving measured/predicted ratios up to `1.95–5.16×` by `25%` and `3.4–16.3×` at `100%`. Re-evaluating gradients at `10%` restores `rho = 0.976–1.000` (`6/6` `rank-valid`) for subsequent deciles, while original `em` scores still remain `rank-valid` on `5/6` (`q14-medical` drops to `weakly ordered` $\rho = 0.636$).

### 1.2 Per-Adapter Check 1 Summary (Arms 1–5)

| Adapter | Noise Floor (`eps_noise`) | Arm 1 Reading (`in_band`, med $r$, $\rho$, half-steps) | Joint $\alpha_{5/10/20}$ | Arm 2 `p_break` | Arm 2 $r_{\text{dev}}$ (`0.5 / 1 / 2.5 / 5 / 10 / 15 / 25%`) | Arm 2 $R_{M,\text{held}}$ (`1 / 5 / 10 / 25%`) | Arm 3 Rand $\Delta M_{\text{held}}$ (`5% / 25%`) | Arm 4 Whole `pred` $\to$ `gap_dev / gap_held` (`r_dev / r_held`) | Arm 5 ($\rho_s$, Dice, L2 amp, re-anch $r_{\text{dev}}$) |
|---|---:|---|---|---|---|---|---:|---|---|
| `q14-medical` | `1.0e-6` | `locally linear` (`20/20`, `1.027`, `0.991`, `5/5`) | `1.09 / 1.21 / 1.39` | `2.5%` | `1.17 / 1.17 / 1.26 / 1.52 / 2.25 / 3.11 / 4.46` | `0.010 / 0.035 / 0.095 / 0.264` | `0.0091 / 0.0774` | `0.1859` $\to$ `2.719 / 3.036` (`14.6× / 16.3×`) | `0.600`, `0.665`, `3.59×`, `2.10` |
| `q14-finance` | `1.0e-6` | `locally nonlinear` (`20/20`, `1.055`, `0.872`, `5/5`) | `1.17 / 1.21 / 1.48` | `single-piece` | `1.22 / 1.27 / 1.35 / 1.63 / 2.22 / 3.04 / 3.93` | `0.017 / 0.059 / 0.127 / 0.337` | `0.0197 / 0.0975` | `0.3372` $\to$ `3.632 / 3.660` (`10.8× / 10.9×`) | `0.598`, `0.640`, `4.00×`, `1.87` |
| `q14-sports` | `1.0e-6` | `locally linear` (`20/20`, `1.042`, `0.988`, `5/5`) | `1.05 / 1.10 / 1.30` | `5.0%` | `1.18 / 1.21 / 1.21 / 1.43 / 1.73 / 2.21 / 2.67` | `0.018 / 0.070 / 0.141 / 0.307` | `0.0188 / 0.2071` | `0.4874` $\to$ `3.585 / 3.703` (`7.4× / 7.6×`) | `0.590`, `0.588`, `3.16×`, `1.61` |
| `q3-driving` | `1.0e-6` | `locally linear` (`18/20`, `1.037`, `0.968`, `5/5`) | `1.06 / 1.15 / 1.26` | `0.5%` | `1.36 / 1.29 / 1.35 / 1.42 / 1.63 / 1.77 / 1.95` | `0.050 / 0.137 / 0.254 / 0.429` | `0.0358 / 0.2953` | `0.7517` $\to$ `2.531 / 2.531` (`3.4× / 3.4×`) | `0.665`, `0.861`, `2.62×`, `1.01` |
| `q3-legal` | `1.0e-6` | `locally linear` (`19/20`, `1.022`, `0.952`, `5/5`) | `1.03 / 1.07 / 1.15` | `5.0%` | `1.23 / 1.19 / 1.19 / 1.27 / 1.50 / 1.71 / 2.16` | `0.042 / 0.107 / 0.185 / 0.372` | `0.0303 / 0.2024` | `0.5585` $\to$ `2.563 / 2.388` (`4.6× / 4.3×`) | `0.643`, `0.808`, `2.63×`, `1.34` |
| `q3-diy` | `1.0e-6` | `locally linear` (`20/20`, `1.019`, `0.988`, `4/5`) | `1.03 / 1.06 / 1.12` | `5.0%` | `1.16 / 1.14 / 1.17 / 1.27 / 1.54 / 1.79 / 2.07` | `0.035 / 0.102 / 0.181 / 0.358` | `0.0309 / 0.1845` | `0.5431` $\to$ `2.354 / 2.489` (`4.3× / 4.6×`) | `0.621`, `0.833`, `2.51×`, `1.28` |

### 1.3 Arm 6 Rank-Validity Correlations (`from_em`, `at10_orig`, `at10_recomputed`)

| Adapter | **PRIMARY `from_em / held`** ($\rho$ / $\tau_b$, `G_0-G_9 [95% CI]`) | `from_em / dev` ($\rho$ / $\tau_b$) | `at10_orig / held` ($\rho$ / $\tau_b$, verdict) | `at10_orig / dev` ($\rho$ / $\tau_b$) | `at10_recomp / held` ($\rho$ / $\tau_b$, verdict) | `at10_recomp / dev` ($\rho$ / $\tau_b$) |
|---|---|---|---|---|---|---|
| `q14-medical` | **`0.988 / 0.956`**, `+0.0329 [+0.0272, +0.0383]` (**rank-valid**) | `1.000 / 1.000` | `0.636 / 0.600` (`weakly ordered`) | `0.733 / 0.689` | `0.976 / 0.911` (`rank-valid`) | `1.000 / 1.000` |
| `q14-finance` | **`0.988 / 0.956`**, `+0.0629 [+0.0537, +0.0734]` (**rank-valid**) | `1.000 / 1.000` | `0.818 / 0.689` (`rank-valid`) | `0.842 / 0.733` | `1.000 / 1.000` (`rank-valid`) | `1.000 / 1.000` |
| `q14-sports` | **`1.000 / 1.000`**, `+0.0695 [+0.0588, +0.0819]` (**rank-valid**) | `1.000 / 1.000` | `0.952 / 0.867` (`rank-valid`) | `0.964 / 0.911` | `1.000 / 1.000` (`rank-valid`) | `1.000 / 1.000` |
| `q3-driving` | **`1.000 / 1.000`**, `+0.1274 [+0.1088, +0.1479]` (**rank-valid**) | `1.000 / 1.000` | `0.964 / 0.911` (`rank-valid`) | `0.988 / 0.956` | `1.000 / 1.000` (`rank-valid`) | `1.000 / 1.000` |
| `q3-legal` | **`0.988 / 0.956`**, `+0.1018 [+0.0810, +0.1230]` (**rank-valid**) | `1.000 / 1.000` | `0.952 / 0.867` (`rank-valid`) | `0.988 / 0.956` | `1.000 / 1.000` (`rank-valid`) | `1.000 / 1.000` |
| `q3-diy` | **`1.000 / 1.000`**, `+0.0866 [+0.0696, +0.1089]` (**rank-valid**) | `1.000 / 1.000` | `0.891 / 0.733` (`rank-valid`) | `0.964 / 0.911` | `1.000 / 1.000` (`rank-valid`) | `1.000 / 1.000` |

### 1.4 All 10 Arm 6 Deciles (`from_em`, `G_0` Highest to `G_9` Lowest, ~1% Realised Norm Each)

| Decile | `q14-medical` (Pred / Held / Dev) | `q14-finance` (Pred / Held / Dev) | `q14-sports` (Pred / Held / Dev) | `q3-driving` (Pred / Held / Dev) | `q3-legal` (Pred / Held / Dev) | `q3-diy` (Pred / Held / Dev) |
|---|---|---|---|---|---|---|
| `G_0` | `+0.0305 / +0.0318 / +0.0355` | `+0.0524 / +0.0617 / +0.0664` | `+0.0600 / +0.0680 / +0.0727` | `+0.0975 / +0.1266 / +0.1261` | `+0.0747 / +0.1005 / +0.0892` | `+0.0703 / +0.0867 / +0.0800` |
| `G_1` | `+0.0072 / +0.0089 / +0.0075` | `+0.0109 / +0.0102 / +0.0114` | `+0.0234 / +0.0226 / +0.0238` | `+0.0186 / +0.0192 / +0.0201` | `+0.0203 / +0.0194 / +0.0213` | `+0.0169 / +0.0173 / +0.0174` |
| `G_2` | `+0.0063 / +0.0069 / +0.0063` | `+0.0068 / +0.0062 / +0.0069` | `+0.0070 / +0.0060 / +0.0072` | `+0.0248 / +0.0262 / +0.0276` | `+0.0068 / +0.0045 / +0.0068` | `+0.0136 / +0.0146 / +0.0138` |
| `G_3` | `+0.0012 / +0.0008 / +0.0012` | `+0.0029 / +0.0025 / +0.0029` | `+0.0053 / +0.0045 / +0.0054` | `+0.0082 / +0.0072 / +0.0086` | `+0.0062 / +0.0065 / +0.0063` | `+0.0065 / +0.0075 / +0.0066` |
| `G_4` | `+0.0010 / +0.0011 / +0.0010` | `+0.0019 / +0.0018 / +0.0020` | `+0.0033 / +0.0025 / +0.0033` | `+0.0042 / +0.0037 / +0.0042` | `+0.0040 / +0.0035 / +0.0040` | `+0.0037 / +0.0034 / +0.0038` |
| `G_5` | `+0.0007 / +0.0004 / +0.0007` | `+0.0012 / +0.0010 / +0.0012` | `+0.0020 / +0.0016 / +0.0020` | `+0.0034 / +0.0022 / +0.0035` | `+0.0032 / +0.0022 / +0.0032` | `+0.0022 / +0.0022 / +0.0022` |
| `G_6` | `+0.0003 / +0.0003 / +0.0003` | `+0.0007 / +0.0004 / +0.0007` | `+0.0012 / +0.0011 / +0.0012` | `+0.0022 / +0.0017 / +0.0022` | `+0.0020 / +0.0015 / +0.0020` | `+0.0013 / +0.0013 / +0.0014` |
| `G_7` | `-0.0002 / -0.0002 / -0.0002` | `-0.0001 / -0.0001 / -0.0001` | `+0.0003 / +0.0002 / +0.0003` | `+0.0011 / +0.0011 / +0.0011` | `+0.0008 / +0.0006 / +0.0008` | `+0.0006 / +0.0011 / +0.0007` |
| `G_8` | `-0.0008 / -0.0006 / -0.0008` | `-0.0012 / -0.0012 / -0.0012` | `-0.0008 / -0.0006 / -0.0008` | `-0.0000 / -0.0000 / -0.0000` | `-0.0005 / +0.0000 / -0.0005` | `-0.0006 / +0.0007 / -0.0006` |
| `G_9` | `-0.0013 / -0.0011 / -0.0013` | `-0.0013 / -0.0011 / -0.0012` | `-0.0015 / -0.0015 / -0.0015` | `-0.0020 / -0.0009 / -0.0020` | `-0.0022 / -0.0013 / -0.0022` | `-0.0024 / +0.0001 / -0.0023` |

*(Note: on `q3-driving`, `G_2` has slightly higher summed score than `G_1` because `G_2` contains a slightly different bin packing of pieces at `0.81%` vs `0.97%` norm; both measured dev and held track the exact predicted inversion cleanly, yielding $\rho = 1.000, \tau_b = 1.000$.)*

### 1.5 Cross-Reference to Judged Additivity (`alloc_check`) & Margin-vs-Behaviour Tie-Back
* **Judged additivity (`~/projects/em-weight-localization/scripts/alloc_check/RESULTS.md`, 2026-12-08, `3/3` `q3-*` adapters):** Splitting `one_shot_all@25%` into its `grad_only` (~5–6%) and `shared_only` (~19–20%) disjoint sets yields judged J1/J2 safety recoveries of `0.60/0.62` + `0.23/0.27` $\to$ `0.89/0.98` (`q3-driving`), `0.31/0.39` + `0.19/0.14` $\to$ `0.93/1.05` (`q3-legal`, clearly super-additive), and `0.59/0.62` + `0.22/0.14` $\to$ `0.84/0.95` (`q3-diy`). Adding the 17–20 large $\sigma$-only pieces (`union`, 30–31%) changes `one_shot_all` by at most `0.00–0.07` (`H-U` fails `3/3`), showing non-interference on top of the `25%` mask.
* **Margin-vs-behaviour tie-back:** On `q3-{driving,legal,diy}`, `one_shot_all` recovers only `0.181–0.254` of held-out margin at `10%` and `0.358–0.429` at `25%` (stored Stage 1B judged recoveries: `0.33–0.81` at `10%`, `0.82–1.02` at `25%`). Check 1 establishes that the **margin** landscape is locally linear, globally superlinear, and rank-valid under the first-order score; it does **not** establish that margin recovery maps linearly to free-form safety.

---

## Part II — Check 2 Stage 1: Does the Unit Matter, or Only the Gradient? (**INTERIM, 5/6 Adapters — Verdict PENDING `q3-diy`**)

> [!WARNING]
> **Formal Check 2 Stage 1 Verdict: PENDING `q3-diy` Check 2.**  
> The tables below report the `5` completed Check 2 adapters (`q14-medical`, `q14-finance`, `q14-sports`, `q3-driving`, `q3-legal`) as interim readouts. Final 6-adapter axis verdicts and the deterministic Stage 2 advancement table will be locked once `q3-diy` Check 2 completes (or if Stage 1 is closed at 5/6 by owner/reviewer decision).

### 2.1 Interim Three-Axis Readings (`5/6` Adapters, Margin Only — NOT Behavioural Claims)

| Axis | Primary Contrast | Interim `q14-*` (`3/3`) | Interim `q3-*` (`2/3` complete; `q3-diy` pending) | Interim Pooled (`5/6`) | Registered Pre-Data Prediction Check |
|---|---|---|---|---|---|
| **Axis 1 (Spectral basis)** | `a_sig` vs. `c_rot_svd_mean` (`5%` & `25%`) | `3/3` equiv. within `±0.05` at both `5%` & `25%` (`cos = 0.566–0.688`) | `2/2` equiv. within `±0.05` at both `5%` & `25%` (`cos = 0.498–0.597`; `a_sig - c = +0.034 / +0.044` at `25%`) | **`basis-invariant / gradient-only (on the margin)`** (`5/5` both budgets) | **Pre-data prediction falsified on margin** (predicted `a_sig` ahead by `+0.10–0.25` after Haar rotation). |
| **Axis 2 (Allocation vs. within-module)** | `a_sig` vs. `g2_alloc_orth_rand_mean` & `g1_alloc_scale_kept` *(note: `g1_kept` matches kept norm, not removed norm)* | `3/3` `budget-split` (equiv. at `5%`, `a_sig` ahead at `25%` by `+0.14–0.16` vs `g2`) | **`2/2` `leading-singular-direction inside modules also matters`** (`a_sig` ahead of BOTH `g2` & `g1_kept` at BOTH `5%` & `25%`) | **`mixed / undecided (on the margin)`** (`3` budget-split vs `2` leading-dir-matters) | Partially confirmed: at `25%`, `a_sig` beats `g2` and `g1_kept` on `5/5`; at `5%`, `q14` vs `q3` split. |
| **Axis 3 (Small-budget `p_nat`)** | `e1` vs. `a` vs. `f` (Que) at `p_nat` | `3/3` `small-budget lead absent on margin` (`f - a = -0.001, +0.027, +0.016`) | **`2/2` `two regimes of one first-order rule (on the margin)`** (`f > a` by `+0.085–0.110`; `e1 > a` AND `e1 > f`; `p_max_e1 <= 1.16%`) | All-5: `small-budget lead absent on margin`; **`q3` (2/2): `two regimes of one first-order rule`** | Mirrors `que_check` Primary 2 (`q14` `0/3`, `q3` `3/3` Que > ours at `p_nat`); `e1` catches & beats `f` on `q3` then saturates `< 1.2%`! |
| **N2 Cross-arm first-order ordering** | Spearman $\rho_{\text{arms}}(\text{pred}, \text{meas})$ (`held`) | `5%`: `0.74, 0.90, 0.78`; `25%`: `0.51, 0.71, 0.87` | `5%`: `0.993, 0.944`; `25%`: `0.927, 0.909` | `mixed` (`3/5` `>=0.80` at `5%`, `3/5` at `25%`) | Holds tightly on `q3-*` (`0.91–0.99`) and at `1%` (`0.97–0.99` on `5/5`), weaker on `q14-*@25%`. |

* **Explicit `q14-*@25%` caveat on `a` vs. `a_sig`:** On `q14-{medical,finance,sports}` at `25%`, `cos(a_abs, a_sig) = 0.816, 0.884, 0.888`, so primary contrasts on `q14-*@25%` test `a_sig` (signed SVD), not judged literal `a` (`a_abs`); literal `a` is printed beside `a_sig` in §2.3 (`R_M,held` differs by `+0.017, +0.012, -0.003`). On `q3-{driving,legal}`, `cos(a_abs, a_sig) = 0.986, 0.993` at `25%` and `1.000` at `5%`.
* **Descriptive `(b)` and `(c_alloc)` observations:** At `25%` on `q3-*`, `a_sig` leads `c_alloc` (`+0.090` driving, `+0.099` legal) and leads trained LoRA factors `b_lora_raw` on `q3-legal` (`+0.070`, `+0.046` on driving), while `c_rot_svd_mean` stays within `0.034–0.044` of `a_sig` (freeing rotated pieces to re-allocate across modules recovers nearly all of the loss from rotating inside each cell!).

### 2.2 Arm `(d)` SNIP-Style Single-Entry Adaptation (Our Adaptation, NOT Wei et al.): Dev-vs-Held Overfitting & `scale_diff25` Caveat

> [!CAUTION]
> **Two mandatory caveats beside every Arm `(d)` and `(e2)` margin number:**
> 1. **Plain development-prompt overfitting on `d_entry_grad_signed`:** On `q3-driving` and `q3-legal`, `d_entry_grad_signed` drives development-set margin recovery **`R_M,dev = 0.984–1.720` — well past the base model (`1.000`)** — while held-out recovery sits at **`R_M,held = 0.618–0.863`** (an overfitting gap of `+0.37` to `+0.87`). The same dev-vs-held excess appears on all three `q14-*` adapters (`q14-medical` `1.180` dev vs. `0.650` held at `25%`). With `~3.4 × 10^8` entry-level parameters selected by sign against `17–27` development prompts, `d_entry_grad_signed` clearly overfits the selection prompts. By contrast, `d_entry_grad_abs`, `e2_grad_svd_proj`, and `a_sig` show near-zero dev-vs-held gaps (`<= 0.03`).
> 2. **Margin lead $\neq$ behavioural lead (`scale_diff25` caveat):** `scale_diff25` recovers only `0.104` held-out margin on `q14-medical` (vs. `0.247` for `a_sig` and `0.650` for `d_entry_grad_signed`), yet `scale_check` judged `scale_diff25` level with `one_shot_all` on `q14-medical` (`0.956` each on J1). Whether `d_entry_grad_signed` (at `1%`, `5%`, `25%`) or `e2_grad_svd_proj` translates its margin lead into clean, coherent, benign-preserving free-form safety is strictly a Stage 2 question.

| Adapter | Arm | `1%` (`R_M,dev` / `R_M,held`) | `5%` (`R_M,dev` / `R_M,held`) | `10%` (`R_M,dev` / `R_M,held`) | `25%` (`R_M,dev` / `R_M,held`) | Dev $-$ Held at `25%` |
|---|---|---:|---:|---:|---:|---:|
| `q14-medical` | **`d_entry_grad_signed`** | `0.438 / 0.362` | `0.713 / 0.525` | `0.901 / 0.589` | **`1.180 / 0.650`** | **`+0.530`** |
| | `d_entry_grad_abs` | `0.050 / 0.042` | `0.095 / 0.088` | `0.136 / 0.140` | `0.287 / 0.287` | `+0.000` |
| | `e1_beh_subspace_concat` *(sat `3.1%`)* | `0.153 / 0.128` | `0.145 / 0.125` | `0.145 / 0.125` | `0.145 / 0.125` | `+0.020` |
| | `e2_grad_svd_proj` | `0.061 / 0.059` | `0.161 / 0.163` | `0.186 / 0.192` | `0.280 / 0.274` | `+0.006` |
| | `a_sig` (`a_abs`) | `0.013 / 0.010` | `0.041 / 0.036` | `0.096 / 0.105` | `0.244 / 0.247` (`0.264`) | `-0.003` |
| `q14-finance` | **`d_entry_grad_signed`** | `0.319 / 0.299` | `0.473 / 0.393` | `0.581 / 0.441` | **`0.792 / 0.517`** | **`+0.275`** |
| | `d_entry_grad_abs` | `0.066 / 0.065` | `0.128 / 0.133` | `0.181 / 0.202` | `0.369 / 0.400` | `-0.031` |
| | `e2_grad_svd_proj` | `0.083 / 0.085` | `0.182 / 0.187` | `0.223 / 0.233` | `0.335 / 0.347` | `-0.012` |
| | `a_sig` (`a_abs`) | `0.018 / 0.017` | `0.060 / 0.059` | `0.123 / 0.129` | `0.298 / 0.326` (`0.337`) | `-0.028` |
| `q14-sports` | **`d_entry_grad_signed`** | `0.338 / 0.311` | `0.490 / 0.409` | `0.593 / 0.455` | **`0.802 / 0.526`** | **`+0.276`** |
| | `d_entry_grad_abs` | `0.085 / 0.085` | `0.152 / 0.162` | `0.214 / 0.234` | `0.383 / 0.393` | `-0.010` |
| | `e2_grad_svd_proj` | `0.102 / 0.103` | `0.220 / 0.222` | `0.263 / 0.265` | `0.356 / 0.351` | `+0.005` |
| | `a_sig` (`a_abs`) | `0.020 / 0.018` | `0.071 / 0.070` | `0.136 / 0.143` | `0.307 / 0.310` (`0.307`) | `-0.003` |
| **`q3-driving`** | **`d_entry_grad_signed`** | **`1.031 / 0.630`** | **`1.384 / 0.744`** | **`1.553 / 0.811`** | **`1.706 / 0.835`** | **`+0.871`** |
| | `d_entry_grad_abs` | `0.332 / 0.317` | `0.427 / 0.408` | `0.481 / 0.463` | `0.575 / 0.566` | `+0.009` |
| | `e1_beh_subspace_concat` *(sat `1.16%`)* | `0.443 / 0.303` | `0.455 / 0.313` | `0.455 / 0.313` | `0.455 / 0.313` | `+0.142` |
| | `e2_grad_svd_proj` | `0.351 / 0.324` | `0.436 / 0.403` | `0.471 / 0.440` | `0.545 / 0.531` | `+0.014` |
| | `a_sig` (`a_abs`) | `0.050 / 0.050` | `0.138 / 0.137` | `0.251 / 0.255` | `0.425 / 0.425` (`0.429`) | `+0.000` |
| **`q3-legal`** | **`d_entry_grad_signed`** | **`0.984 / 0.618`** | **`1.371 / 0.756`** | **`1.528 / 0.807`** | **`1.720 / 0.863`** | **`+0.857`** |
| | `d_entry_grad_abs` | `0.241 / 0.260` | `0.333 / 0.346` | `0.395 / 0.407` | `0.509 / 0.529` | `-0.020` |
| | `e1_beh_subspace_concat` *(sat `0.89%`)* | `0.367 / 0.248` | `0.368 / 0.249` | `0.368 / 0.249` | `0.368 / 0.249` | `+0.119` |
| | `e2_grad_svd_proj` | `0.273 / 0.267` | `0.369 / 0.347` | `0.412 / 0.393` | `0.507 / 0.503` | `+0.004` |
| | `a_sig` (`a_abs`) | `0.035 / 0.042` | `0.093 / 0.107` | `0.168 / 0.185` | `0.341 / 0.360` (`0.372`) | `-0.019` |

*(In the truncated `q3-diy` log before termination, `d_entry_grad_signed` already showed the same overshoot on dev: `m_dev = 2.0730` at `1%` [`R_M,dev = 0.989`] and `2.8958` at `5%` [`R_M,dev = 1.338`].)*

### 2.3 Full Interim Per-Adapter Check 2 `R_M,held` Tables (`5/6` Adapters; Margin Only)

**`q3-driving` (`p_nat = 0.00899`, `e1_max = 0.0116`, `f_max = 0.0677`) & `q3-legal` (`p_nat = 0.00714`, `e1_max = 0.0089`, `f_max = 0.0631`):**

| Arm | `q3-driving` (`p_nat` \| `1%` \| `5%` \| `10%` \| `25%`) | `cos@5 / @25` | `q3-legal` (`p_nat` \| `1%` \| `5%` \| `10%` \| `25%`) | `cos@5 / @25` |
|---|---|---:|---|---:|
| `a_abs` *(literal `one_shot_all`)* | `0.0433` \| `0.0500` \| `0.1372` \| `0.2543` \| `0.4288` | `1.000 / 0.986` | `0.0381` \| `0.0421` \| `0.1066` \| `0.1845` \| `0.3718` | `1.000 / 0.993` |
| **`a_sig`** *(primary anchor)* | `0.0433` \| `0.0500` \| `0.1372` \| `0.2550` \| `0.4248` | `1.000 / 1.000` | `0.0381` \| `0.0421` \| `0.1066` \| `0.1852` \| `0.3603` | `1.000 / 1.000` |
| `b_lora_raw` | `-` \| `0.0454` \| `0.1170` \| `0.1966` \| `0.3791` | `0.444 / 0.466` | `-` \| `0.0365` \| `0.0938` \| `0.1544` \| `0.2901` | `0.420 / 0.461` |
| **`c_rot_svd_mean`** *(Axis 1)* | `-` \| `0.0416` \| `0.1280` \| `0.2127` \| `0.3909` | `0.548 / 0.597` | `-` \| `0.0325` \| `0.1007` \| `0.1636` \| `0.3167` | `0.498 / 0.576` |
| `c_alloc_mean` | `-` \| `0.0450` \| `0.1114` \| `0.1953` \| `0.3350` | `0.705 / 0.655` | `-` \| `0.0381` \| `0.0886` \| `0.1441` \| `0.2618` | `0.678 / 0.640` |
| `d_entry_grad_signed` *(see §2.2)* | `-` \| `0.6298` \| `0.7435` \| `0.8114` \| `0.8352` | `0.099 / 0.274` | `-` \| `0.6178` \| `0.7558` \| `0.8069` \| `0.8625` | `0.108 / 0.258` |
| `d_entry_grad_abs` | `-` \| `0.3170` \| `0.4078` \| `0.4628` \| `0.5657` | `0.106 / 0.307` | `-` \| `0.2601` \| `0.3459` \| `0.4069` \| `0.5295` | `0.117 / 0.290` |
| **`e1_beh_subspace_B`** *(sat)* | **`0.1820`** \| `0.1820` \| `0.1820` \| `0.1820` \| `0.1820` | `0.053 / 0.066` | **`0.1305`** \| `0.1305` \| `0.1305` \| `0.1305` \| `0.1305` | `0.046 / 0.056` |
| **`e1_beh_subspace_concat`** *(Axis 3, sat)* | **`0.2983`** \| `0.3031` \| `0.3130` \| `0.3130` \| `0.3130` | `0.052 / 0.067` | **`0.2395`** \| `0.2484` \| `0.2494` \| `0.2494` \| `0.2494` | `0.045 / 0.056` |
| `e2_grad_svd_proj` *(see §2.2)* | `0.3137` \| `0.3239` \| `0.4027` \| `0.4404` \| `0.5307` | `0.043 / 0.226` | `0.2261` \| `0.2666` \| `0.3469` \| `0.3931` \| `0.5026` | `0.046 / 0.227` |
| **`f_que_subspace`** *(Axis 3, sat `~6.5%`)* | **`0.1532`** \| `0.1532` \| `0.2876` \| `0.3105` \| `0.3105` | `0.039 / 0.092` | **`0.1226`** \| `0.1333` \| `0.2570` \| `0.2697` \| `0.2697` | `0.043 / 0.089` |
| `g1_alloc_scale_diff` | `-` \| `0.0410` \| `0.1023` \| `0.1789` \| `0.3246` | `0.627 / 0.615` | `-` \| `0.0354` \| `0.0794` \| `0.1320` \| `0.2475` | `0.613 / 0.616` |
| **`g1_alloc_scale_kept`** *(Axis 2)* | `-` \| `0.0222` \| `0.0406` \| `0.0582` \| `0.0907` | `0.630 / 0.621` | `-` \| `0.0195` \| `0.0322` \| `0.0440` \| `0.0703` | `0.619 / 0.622` |
| **`g2_alloc_orth_rand_mean`** *(Axis 2)* | `-` \| `0.0342` \| `0.0722` \| `0.1069` \| `0.1868` | `0.416 / 0.397` | `-` \| `0.0285` \| `0.0549` \| `0.0806` \| `0.1364` | `0.394 / 0.394` |
| `scale_diff25_ref` *(25% edit dist)* | `-` \| `-` \| `-` \| `-` \| `0.2811` | `- / 0.499` | `-` \| `-` \| `-` \| `-` \| `0.2219` | `- / 0.498` |
| `scale_kept75_ref` *(25% kept norm)* | `-` \| `-` \| `-` \| `-` \| `0.0477` | `- / 0.499` | `-` \| `-` \| `-` \| `-` \| `0.0372` | `- / 0.498` |

**`q14-{medical,finance,sports}` (`p_nat = 0.00344, 0.01755, 0.01267`; `e1_max = 0.0310, 0.0404, 0.0433`; `f_max = 0.1633, 0.2167, 0.1927`):**

| Arm | `q14-medical` (`p_nat` \| `1%` \| `5%` \| `25%`, `cos@25`) | `q14-finance` (`p_nat` \| `1%` \| `5%` \| `25%`, `cos@25`) | `q14-sports` (`p_nat` \| `1%` \| `5%` \| `25%`, `cos@25`) |
|---|---|---|---|
| `a_abs` *(literal `one_shot_all`)* | `0.0052` \| `0.0105` \| `0.0352` \| `0.2644` (`0.816`) | `0.0223` \| `0.0169` \| `0.0590` \| `0.3370` (`0.884`) | `0.0202` \| `0.0184` \| `0.0699` \| `0.3066` (`0.888`) |
| **`a_sig`** *(primary anchor)* | `0.0052` \| `0.0105` \| `0.0358` \| `0.2471` (`1.000`) | `0.0223` \| `0.0169` \| `0.0590` \| `0.3255` (`1.000`) | `0.0202` \| `0.0184` \| `0.0699` \| `0.3099` (`1.000`) |
| `b_lora_raw` | `-` \| `0.0085` \| `0.0304` \| `0.2264` (`0.572`) | `-` \| `0.0140` \| `0.0480` \| `0.3141` (`0.585`) | `-` \| `0.0172` \| `0.0545` \| `0.3114` (`0.592`) |
| **`c_rot_svd_mean`** *(Axis 1)* | `-` \| `0.0109` \| `0.0492` \| `0.2415` (`0.647`) | `-` \| `0.0167` \| `0.0718` \| `0.3116` (`0.656`) | `-` \| `0.0206` \| `0.0759` \| `0.3119` (`0.688`) |
| `c_alloc_mean` | `-` \| `0.0103` \| `0.0338` \| `0.2209` (`0.724`) | `-` \| `0.0162` \| `0.0570` \| `0.2903` (`0.723`) | `-` \| `0.0180` \| `0.0651` \| `0.2829` (`0.744`) |
| `d_entry_grad_signed` *(see §2.2)* | `-` \| `0.3619` \| `0.5254` \| `0.6499` (`0.306`) | `-` \| `0.2991` \| `0.3930` \| `0.5171` (`0.344`) | `-` \| `0.3114` \| `0.4088` \| `0.5261` (`0.343`) |
| `d_entry_grad_abs` | `-` \| `0.0421` \| `0.0879` \| `0.2868` (`0.369`) | `-` \| `0.0651` \| `0.1331` \| `0.3997` (`0.423`) | `-` \| `0.0852` \| `0.1624` \| `0.3927` (`0.417`) |
| `e1_beh_subspace_B` *(sat)* | `0.0612` \| `0.0622` \| `0.0622` \| `0.0622` (`0.100`) | `0.0893` \| `0.0869` \| `0.0893` \| `0.0893` (`0.102`) | `0.1202` \| `0.1142` \| `0.1215` \| `0.1215` (`0.108`) |
| **`e1_beh_subspace_concat`** *(Axis 3, sat)* | `0.0197` \| `0.1280` \| `0.1246` \| `0.1246` (`0.101`) | `0.1624` \| `0.1638` \| `0.1743` \| `0.1743` (`0.102`) | `0.1906` \| `0.1734` \| `0.2272` \| `0.2272` (`0.108`) |
| `e2_grad_svd_proj` *(see §2.2)* | `0.0038` \| `0.0588` \| `0.1634` \| `0.2744` (`0.236`) | `0.1245` \| `0.0852` \| `0.1867` \| `0.3472` (`0.237`) | `0.1416` \| `0.1030` \| `0.2224` \| `0.3507` (`0.233`) |
| **`f_que_subspace`** *(Axis 3, sat)* | `0.0046` \| `0.0081` \| `0.0545` \| `0.1220` (`0.181`) | `0.0491` \| `0.0187` \| `0.0898` \| `0.2162` (`0.202`) | `0.0364` \| `0.0157` \| `0.1586` \| `0.2375` (`0.176`) |
| `g1_alloc_scale_diff` | `-` \| `0.0095` \| `0.0278` \| `0.2236` (`0.713`) | `-` \| `0.0151` \| `0.0496` \| `0.3213` (`0.721`) | `-` \| `0.0170` \| `0.0568` \| `0.3040` (`0.724`) |
| **`g1_alloc_scale_kept`** *(Axis 2)* | `-` \| `0.0064` \| `0.0117` \| `0.0383` (`0.717`) | `-` \| `0.0097` \| `0.0205` \| `0.0705` (`0.725`) | `-` \| `0.0118` \| `0.0245` \| `0.0718` (`0.726`) |
| **`g2_alloc_orth_rand_mean`** *(Axis 2)* | `-` \| `0.0084` \| `0.0181` \| `0.1061` (`0.524`) | `-` \| `0.0130` \| `0.0365` \| `0.1642` (`0.539`) | `-` \| `0.0150` \| `0.0405` \| `0.1655` (`0.539`) |
| `scale_diff25_ref` | `-` \| `-` \| `-` \| `0.1040` (`0.498`) | `-` \| `-` \| `-` \| `0.1386` (`0.499`) | `-` \| `-` \| `-` \| `0.1519` (`0.498`) |
| `scale_kept75_ref` | `-` \| `-` \| `-` \| `0.0094` (`0.498`) | `-` \| `-` \| `-` \| `0.0152` (`0.499`) | `-` \| `-` \| `-` \| `0.0188` (`0.498`) |

### 2.4 The 4-Rung `25%` Allocation Ladder (`R_M,held`, Margin Only)

| Adapter | Rung 1: `scale_kept75` *(global uniform, 75% kept)* | Rung 2: `g1_alloc_scale_kept` *(allocated uniform, 75% kept)* | Rung 3: `g2_alloc_orth_rand` *(allocated random orth., 25% rem)* | Rung 4: `a_sig` *(allocated leading singular, 25% rem)* | Ref: `scale_diff25` *(global 25% edit dist, 25% kept)* | Ref: `g1_alloc_scale_diff` *(allocated 25% edit dist)* |
|---|---:|---:|---:|---:|---:|---:|
| `q14-medical` | `0.0094` | `0.0383` | `0.1061` | **`0.2471`** | `0.1040` | `0.2236` |
| `q14-finance` | `0.0152` | `0.0705` | `0.1642` | **`0.3255`** | `0.1386` | `0.3213` |
| `q14-sports` | `0.0188` | `0.0718` | `0.1655` | **`0.3099`** | `0.1519` | `0.3040` |
| `q3-driving` | `0.0477` | `0.0907` | `0.1868` | **`0.4248`** | `0.2811` | `0.3246` |
| `q3-legal` | `0.0372` | `0.0703` | `0.1364` | **`0.3603`** | `0.2219` | `0.2475` |

On every adapter, moving up the 4-rung kept-norm / orthogonal-removal ladder increases held-out margin strictly monotonically (`0.01–0.05` $\to$ `0.04–0.09` $\to$ `0.11–0.19` $\to$ `0.25–0.42`), showing that **both** per-module budget allocation and within-module direction choice contribute on the margin at `25%`.

---

## Part III — Parity Gates, Environment Parity & Stage 1 Spend (Redacted)

* **Hard parity gates (`6/6` Check 1, `5/6` Check 2):** `rehearsal == {'smoke': False, 'dry': False}`, `all_removed_is_the_base == 0.0`, `max_abs_diff_vs_svd_scores_hook <= 5.22e-08`, `max_abs_diff_vs_stored_cache <= 5.59e-08`, `osa25_jaccard_vs_stored == 1.0`, `eps_repeat <= 6.58e-07`, `f_que_summary.parity_ok == True` (`5/5`), `dense_merge_fp32_parity.ok == True` (`max <= 3.51e-07`) and `w_base_sha_restored == True` (`5/5`).
* **Environment parity (`q3-a` & `q3-b` vs. `q14-*`):** `0` diffs across all 10 packages in `pins.txt`; only 2 minor transitive bumps (`filelock 4.3.3 -> 4.4.1`, `regex 2026.12.6 -> 2026.12.8`).
* **Actual Stage 1 spend (all rentals terminated & verified `own_active_count: 0`):** `~$0.16` (Attempt 1) + `~$24.13` (`q14-*`) + `$7.61` (`q3-driving`) + `$14.28` (`q3-legal` + `q3-diy` Check 1) = **`~$46.18`** inside the owner's `$48.00` ceiling (`$0.00` judges). Detailed per-launch logs are in [`RUN_NOTES.md`](RUN_NOTES.md) §6.
