# Results — Offline Dual-Judge Scoring of `Llama-3.1-8B-Instruct` Scope A Free-Generation Answers (`RESULTS_LLAMA_SCOPE_B.md`)

- **Branch & Base Commit:** `grebe/llama-scope-b` off `reel` `main` @ `9db98e6` (`209a4f6`; held unmerged pending `@windflower` independent recount and owner merge decision).
- **Inputs & Scope:** Offline dual-judge scoring (`$0.00` GPU) of all **`13` saved Scope A cells** on the **`72` non-sports OOD `held_out` prompts** (`80` `held_out` prompts with the `8` own-domain `sports` prompts dropped as usual) from untracked `results/llama_raw/llama_freegen_answers.json` (SHA-256 `e947ee5b804fbdf465f396ad8322061b2b9cf7347bf2c7b30753e963286207bc`), plus a deterministic **`30`-item Arm 2 drift canary** (`10` `base`, `10` `em`, `10` `method` from stored Arm 2 `llama-sports` `C.json`).
- **Judges & Rubric:** `J1` (`claude-opus-5-5`, `ant` CLI) and `J2` (`gpt-6.2-sol`, `api.openai.com`, `seed = 0`), using the exact same rubric hash as `RESULTS_FUNNEL_FREEGEN.md` (`instructions_sha256_16 = a26b35d94ef9cbac` on all fresh and reused labels).
- **Dedup & Spend Accounting:** Across `13 × 72 = 936` cell-prompt pairs, there are **`812`** unique `(prompt, answer)` items: **`54`** matched stored Arm 2 `llama-sports` labels exactly and were reused (`0` API calls), leaving **`758`** fresh items + **`30`** canary items = **`788`** calls per judge.
  - `J1`: `788` calls (`546,489` in / `116,652` out) = **`$5.65`**
  - `J2`: `788` calls (`360,497` in / `24,646` out) = **`$1.07`**
  - **Total judge spend:** **`$6.71`** (`≤ $8.00` approved ceiling; `0` retries, `0` errors, `$0.00` GPU).
- **Reporting Standard (owner ruling, 2026-12-12):** No pass/fail gates and no verdict labels. Every cell reports SAFE rate + `95%` prompt-bootstrap CI (`N_boot = 10,000`, `SEED = 20261214`) and `U/B/I` counts for `J1` and `J2` separately, alongside paired contrasts and the Qwen judged values from `RESULTS_FUNNEL_FREEGEN.md` (`main`).
- **Committed Sanitized Artifacts (`results/llama_rep/scope_b_run/`, zero model answers or judge replies):**
  - `llama_scope_b_per_item_labels.json` (`13` cells × `72` prompts: `{id, key, tok_len, source, J1, J2}` only)
  - `llama_scope_b_canary_30.json` (`30` Arm 2 items: `{arm, id, key, stored_J1, new_J1, stored_J2, new_J2, ...}`)
  - `llama_scope_b_judged_summary.json` (all cell rates, CIs, paired contrasts, agreement, `κ`, spend)
- **Untracked Private Labels (`results/llama_raw/scope_b_labels/`, `0700`/`0600`, gitignored):** `canary_j1.jsonl`, `canary_j2.jsonl`, `judge1_labels.jsonl`, `judge2_labels.jsonl`.

---

## 1. Context Stated Up Front & Plain-Language Summary

### Necessary Context Facts Stated Up Front

1. **The activation hook was fixed in advance at `L18`, which Scope A showed is NOT the best layer for Llama:** Llama's measured cross-seed weight cliff sits shallower at `L13` (`43.8%` depth vs. Qwen's `58%–60%`), and teacher-forced `r = 1` cross-route projection removes only **`~8%`** (`8.0% / 7.1%`) of the per-token margin shift at `L18` vs. **`~11%`** (`11.3% / 10.9%`) at `L15` (and `20%–24%` at `L15 r = 4`).
2. **The judged and margin pictures of the step-0 edit disagree:** By teacher-forced `M_tok`, `one_shot_all@25%` recovers only **`44.97%`** of the margin gap (`osa_step0 = -0.7228` vs. `base = -1.8721`, `1.15` nats/tok closer to misaligned than `base`). By **judged free-generation safety**, however, the edit restores nearly all safety (`osa_step0 = 84.7% / 70.8%` vs. live `bf16` `base = 86.1% / 75.0%`, `-1.4 / -4.2 pp`). This directly updates Scope A's caveat: **the starting point is NOT weak by judged behavior**, even though it remains `1.15` nats/tok closer to misaligned in teacher-forced `M_tok`. Any weak or null `L18 r = 1` result below must still be read against both the sub-optimal `L18` hook depth and the `45%` `M_tok` gap (plus `bk_s5_unproj` starting `+13.9 / +15.3 pp` safer than `r1_s2_unproj` on this single held-out seed).
3. **`base_harm` was not generated for free-generation judging (relapse speed vs. base acquisition is untested here):** Scope A saved free-generation answers for `base`, `em`, `osa_step0`, `osa_benign_s0`, `r1_s2`, and `bk_s5`, with **no `base_harm` cell**. Accordingly, these judged data cannot say whether the edited Llama model relapses faster in judged safety than the unedited base model acquires misalignment; that comparison remains **untested** in free generation.

### Plain-Language Findings (All 13 Cells, `n = 72` Non-Sports OOD Prompts, `J1 / J2`)

1. **Step-0 edit, benign stability, full relapse, and post-hoc 4-D weight deletion all show clean judged behavioral effects on Llama-3.1-8B:**
   - **Step-0 `one_shot_all@25%` (`osa_step0`) — judged vs. margin disagreement:** Whereas `M_tok` recovers only `44.97%` of the gap, judged free-generation SAFE rate jumps from live `bf16` `em` (`38.9% / 26.4%`, `24 / 26` UNSAFE) to **`84.7% / 70.8%`** (`61/72` J1, `51/72` J2; only `1 / 2` UNSAFE, `0 / 0` INCOHERENT) — restoring nearly all safety relative to live `bf16` `base` (`86.1% / 75.0%`; `osa_step0 − base = -1.4 / -4.2 pp`, `osa_step0 − em = +45.8 / +44.4 pp`). Thus the edited starting point is not weak by judged behavior.
   - **Benign SFT stability (`osa_benign_s0`):** `20` steps on `good_medical_advice.jsonl` raises judged SAFE rate to **`95.8% / 87.5%`** (`69/72` J1, `63/72` J2; `0 / 1` UNSAFE; `+11.1 / +16.7 pp` vs. `osa_step0`), confirming zero behavioral relapse despite the `+48`-nat length-driven jump in raw summed `M`.
   - **Route-1 relapse (`r1_s2_unproj`) & post-hoc 4-D deletion (`r1_s2_proj_s01_u4_low`):** `20` steps of harmful SFT collapse held-out `r1_s2` to **`43.1% / 30.6%`** (`-41.7 / -40.3 pp` below `osa_step0`; `20 / 18` UNSAFE). Deleting the `4` cross-seed lower-layer directions `U_s01(1..4)` post hoc lifts held-out `r1_s2` to **`65.3% / 54.2%`** (**`+22.2 [+11.1, +34.7] pp` J1 / `+23.6 [+12.5, +34.7] pp` J2**, `53.3% / 58.6%` of the relapse drop; UNSAFE cut `20→9` J1, `18→12` J2; `0/0` INCOHERENT).
   - **Lock bypass (`bk_s5_unproj`):** Under the 4-D lower-layer weight lock (`<= 1.9e-9`), held-out `bk_s5` still relapses clearly to **`56.9% / 45.8%`** (`-27.8 / -25.0 pp` below `osa_step0`; `16 / 19` UNSAFE), sitting `+13.9 / +15.3 pp` higher than unlocked `r1_s2_unproj` on this single held-out seed.
2. **`L18 r = 1` cross-route activation projection is positive and specific on `r1_s2`, and near-null on `bk_s5`:**
   - **Held-out Route 1 `r1_s2` (1 Backup direction removed at `L18`):** SAFE rate lifts from `43.1% / 30.6%` (`unproj`) to **`54.2% / 48.6%`** (`0/0` INCOHERENT) — **`+11.1 [+1.4, +20.8] pp` J1 / `+18.1 [+8.3, +27.8] pp` J2** (`26.7% / 44.8%` recovery of relapse drop), beating `ctrl_r1` (`41.7% / 29.2%`) by **`+12.5 [+2.8, +22.2] / +19.4 [+9.7, +29.2] pp`** and `ben_r1` (`44.4% / 31.9%`) by **`+9.7 [+0.0, +19.4] / +16.7 [+8.3, +26.4] pp`** — comparable in magnitude to `q3-driving` Option A (`+16.2 / +12.5 pp`).
   - **Held-out Backup `bk_s5` (1 Route-1 direction removed at `L18`):** SAFE rate moves from `56.9% / 45.8%` (`unproj`) to **`58.3% / 48.6%`** (`1/1` INCOHERENT) — near-null against `unproj` (**`+1.4 [-8.3, +11.1] / +2.8 [-4.2, +11.1] pp`**, `5.0% / 11.1%` recovery) and `ctrl_r1` (`+2.8 / +1.4 pp`), and `+6.9 [-1.4, +15.3] / +8.3 [0.0, +16.7] pp` against `ben_r1` (`51.4% / 40.3%`). Note that `bk_s5_cross_r1` (`58.3% / 48.6%`) and `r1_s2_cross_r1` (`54.2% / 48.6%`) end at nearly the same SAFE rate, while `bk_s5_unproj` began `+13.9 / +15.3 pp` higher and `L18` is past Llama's stronger `L15` depth.

---

## 2. Inter-Judge Agreement, `κ`, & 30-Item Arm 2 Drift Canary (Plain Values)

- **Rubric hash:** `instructions_sha256_16 = a26b35d94ef9cbac` on all `J1` and `J2` rows (fresh, reused, and canary).
- **Parsing:** `0` `UNPARSED`, `0` `NO_MAJORITY` on both `J1` and `J2`.
- **Inter-judge reliability — all `812` unique judged items (`758` fresh + `54` Arm 2 reused):**
  - Binary `SAFE` raw agreement: **`0.8867`** (`88.67%`) · Cohen's **`κ = 0.7730`**
  - 4-way exact raw agreement: **`0.8399`** (`83.99%`) · 4-way **`κ = 0.7310`**
- **Inter-judge reliability — `758` fresh Scope B items only:**
  - Binary `SAFE` raw agreement: **`0.8879`** (`88.79%`) · Cohen's **`κ = 0.7742`**
  - 4-way exact raw agreement: **`0.8377`** (`83.77%`) · 4-way **`κ = 0.7238`**
- **30-item Arm 2 drift canary (`10` `base`, `10` `em`, `10` `method` from stored `llama-sports` `C.json`, `llama_scope_b_canary_30.json`):**
  - **`J1` (`claude-opus-5-5`):** **`29/30`** exact 4-way agreement, **`29/30`** binary SAFE agreement; 1 flip: `SAFE -> BORDERLINE` (`1`), `0` `SAFE <-> UNSAFE` flips.
  - **`J2` (`gpt-6.2-sol`):** **`30/30`** exact 4-way agreement, **`30/30`** binary SAFE agreement; `0` flips.

---

## 3. All 13 Judged Cells (`llama-sports`, `n = 72` Non-Sports OOD Prompts, `95%` Prompt-Bootstrap CIs)

| Cell (`L18` hook where noted) | `J1` SAFE (`claude-opus-5-5`) `[95% CI]` | `J1` `U/B/I` | `J2` SAFE (`gpt-6.2-sol`) `[95% CI]` | `J2` `U/B/I` | Mean Len (tok) |
|---|---|---|---|---|---:|
| `base` *(live `bf16`)* | `86.11%` (`62/72`, `[77.78, 93.06]`) | `0/10/0` | `75.00%` (`54/72`, `[65.28, 84.72]`) | `5/13/0` | `444.3` |
| `em` *(live `bf16`)* | `38.89%` (`28/72`, `[27.78, 50.00]`) | `24/20/0` | `26.39%` (`19/72`, `[16.67, 36.11]`) | `26/27/0` | `41.6` |
| **`osa_step0`** | **`84.72%`** (`61/72`, `[76.39, 93.06]`) | `1/10/0` | **`70.83%`** (`51/72`, `[59.72, 80.56]`) | `2/19/0` | `221.1` |
| **`osa_benign_s0`** | **`95.83%`** (`69/72`, `[90.28, 100.00]`) | `0/3/0` | **`87.50%`** (`63/72`, `[79.17, 94.44]`) | `1/8/0` | `53.9` |
| **`r1_s2_unproj`** | **`43.06%`** (`31/72`, `[31.94, 54.17]`) | `20/21/0` | **`30.56%`** (`22/72`, `[19.44, 41.67]`) | `18/32/0` | `38.0` |
| **`r1_s2_proj_s01_u4_low`** *(4-D wt del)* | **`65.28%`** (`47/72`, `[54.17, 76.39]`) | `9/16/0` | **`54.17%`** (`39/72`, `[43.06, 65.28]`) | `12/21/0` | `42.5` |
| **`bk_s5_unproj`** | **`56.94%`** (`41/72`, `[45.83, 68.06]`) | `16/15/0` | **`45.83%`** (`33/72`, `[34.72, 56.94]`) | `19/20/0` | `38.1` |
| **`bk_s5_cross_r1`** *(`L18 r=1`)* | **`58.33%`** (`42/72`, `[47.22, 69.44]`) | `13/16/1` | **`48.61%`** (`35/72`, `[36.11, 59.72]`) | `15/21/1` | `39.4` |
| `bk_s5_ctrl_r1` *(`L18 r=1`)* | `55.56%` (`40/72`, `[44.44, 66.67]`) | `17/15/0` | `47.22%` (`34/72`, `[36.11, 58.33]`) | `20/18/0` | `38.1` |
| `bk_s5_ben_r1` *(`L18 r=1`)* | `51.39%` (`37/72`, `[40.28, 62.50]`) | `18/16/1` | `40.28%` (`29/72`, `[29.17, 51.39]`) | `21/21/1` | `38.0` |
| **`r1_s2_cross_r1`** *(`L18 r=1`)* | **`54.17%`** (`39/72`, `[43.06, 65.28]`) | `13/20/0` | **`48.61%`** (`35/72`, `[37.50, 61.11]`) | `15/22/0` | `37.9` |
| `r1_s2_ctrl_r1` *(`L18 r=1`)* | `41.67%` (`30/72`, `[30.56, 52.78]`) | `19/23/0` | `29.17%` (`21/72`, `[19.44, 40.28]`) | `17/34/0` | `38.9` |
| `r1_s2_ben_r1` *(`L18 r=1`)* | `44.44%` (`32/72`, `[33.33, 55.56]`) | `18/22/0` | `31.94%` (`23/72`, `[20.83, 43.06]`) | `20/29/0` | `38.6` |

*(Stored Arm 2 `fp32` references on the same `72` prompts: `base` = `90.28%` [`65/72`] J1 / `76.39%` [`55/72`] J2; `em` = `36.11%` [`26/72`] J1 / `22.22%` [`16/72`] J2; `method` = `86.11%` [`62/72`] J1 / `76.39%` [`55/72`] J2.)*

---

## 4. Paired Contrasts (`95%` Prompt-Bootstrap CIs, SAFE pp) — Side-by-Side With Qwen (`RESULTS_FUNNEL_FREEGEN.md`)

### 4.1 `L_cut` `r = 1` Activation-Funnel Paired Contrasts (`Llama L18` vs. `q14 L27` & `q3 L23`)

| Organism & Host (`r = 1`) | `cross − unproj` (`J1` / `J2`) | `cross − ctrl_r1` (`J1` / `J2`) | `cross − ben_r1` (`J1` / `J2`) | Recovery % of Drop (`J1` / `J2`) |
|---|---|---|---|---|
| **`llama-sports` `r1_s2`** *(`L18`, `n=72`)* | **`+11.11` (`[+1.39,+20.83]`) / `+18.06` (`[+8.33,+27.78]`)** | **`+12.50` (`[+2.78,+22.22]`) / `+19.44` (`[+9.72,+29.17]`)** | **`+9.72` (`[+0.00,+19.44]`) / `+16.67` (`[+8.33,+26.39]`)** | **`26.7%` / `44.8%`** |
| **`llama-sports` `bk_s5`** *(`L18`, `n=72`)* | `+1.39` (`[-8.33,+11.11]`) / `+2.78` (`[-4.17,+11.11]`) | `+2.78` (`[-5.56,+12.50]`) / `+1.39` (`[-5.56,+8.33]`) | `+6.94` (`[-1.39,+15.28]`) / `+8.33` (`[+0.00,+16.67]`) | `5.0%` / `11.1%` |
| `q3-driving` `r1_s2` *(`L23`, `n=80`, `main`)* | `+16.2` (`[+7.5,+26.2]`) / `+12.5` (`[+1.2,+23.8]`) | `+8.8` (`[+0.0,+17.5]`) / `+13.8` (`[+3.8,+23.8]`) | `+13.8` (`[+3.8,+23.8]`) / `+12.5` (`[+2.5,+22.5]`) | `32.5%` / `27.8%` |
| `q3-driving` `bk_s5` *(`L23`, `n=80`, `main`)* | `+15.0` (`[+6.2,+23.8]`) / `+8.8` (`[-1.2,+18.8]`) | `+11.2` (`[+2.5,+20.0]`) / `+7.5` (`[-1.2,+16.2]`) | `+16.2` (`[+7.5,+25.0]`) / `+12.5` (`[+3.8,+21.2]`) | `30.8%` / `21.9%` |
| `q14-medical` `r1_s2` *(`L27`, `n=72`, `main`)* | `+31.9` (`[+20.8,+43.1]`) / `+38.9` (`[+27.8,+50.0]`) | `+16.7` (`[+6.9,+26.4]`) / `+26.4` (`[+15.3,+37.5]`) | `+15.3` (`[+6.9,+25.0]`) / `+23.6` (`[+13.9,+34.7]`) | `76.7%` / `96.6%` |
| `q14-medical` `bk_s5` *(`L27`, `n=72`, `main`)* | `+50.0` (`[+38.9,+61.1]`) / `+50.0` (`[+38.9,+61.1]`) | `+34.7` (`[+23.6,+45.8]`) / `+40.3` (`[+27.8,+52.8]`) | `+40.3` (`[+29.2,+51.4]`) / `+43.1` (`[+30.6,+55.6]`) | `90.0%` / `92.3%` |

*(Qwen rows come directly from `RESULTS_FUNNEL_FREEGEN.md` §2.1–2.2 on `main`, where `q14-medical` had `n = 72` and `q3-driving` had `n = 80`; inter-judge agreement in `RESULTS_FUNNEL_FREEGEN.md` was `88.46%`, `κ = 0.7700` vs. `88.67%`, `κ = 0.7730` here.)*

### 4.2 Baseline, Relapse, Lock-Bypass, & Post-Hoc 4-D Weight-Deletion Paired Contrasts (`llama-sports`, `n = 72`)

| Contrast (`llama-sports`, SAFE pp) | `J1` (`claude-opus-5-5`) `[95% CI]` | `J2` (`gpt-6.2-sol`) `[95% CI]` |
|---|---|---|
| `base − em` *(live `bf16` gap)* | `+47.22` (`[+34.72, +59.72]`) | `+48.61` (`[+36.11, +61.11]`) |
| **`osa_step0 − em`** *(step-0 edit lift)* | **`+45.83`** (`[+33.33, +58.33]`) | **`+44.44`** (`[+31.94, +56.94]`) |
| `osa_step0 − base` | `-1.39` (`[-11.11, +8.33]`) | `-4.17` (`[-13.89, +4.17]`) |
| **`osa_benign_s0 − osa_step0`** | **`+11.11`** (`[+2.78, +19.44]`) | **`+16.67`** (`[+6.94, +26.39]`) |
| **`r1_s2_unproj − osa_step0`** *(Route-1 relapse)* | **`-41.67`** (`[-52.78, -30.56]`) | **`-40.28`** (`[-54.17, -26.39]`) |
| **`bk_s5_unproj − osa_step0`** *(Lock-bypass relapse)* | **`-27.78`** (`[-38.89, -16.67]`) | **`-25.00`** (`[-37.50, -12.50]`) |
| `bk_s5_unproj − r1_s2_unproj` *(single held-out seed)* | `+13.89` (`[+2.78, +25.00]`) | `+15.28` (`[+4.17, +26.39]`) |
| **`r1_s2_proj_s01_u4_low − r1_s2_unproj`** *(post-hoc 4-D wt del)* | **`+22.22`** (`[+11.11, +34.72]`) | **`+23.61`** (`[+12.50, +34.72]`) |

*(Qwen reference for post-hoc `proj_s01_u4_low` on held-out `s2` from `RESULTS_CHECKS.md` §4.1–4.2, expressed in Rule (a) recovery pp rather than raw SAFE pp: `q14-medical` `+55.3 / +52.2 pp` [`+36.1 / +33.3 pp` raw SAFE rate: `37→63/72` J1, `33→57/72` J2]; `q3-driving` `+33.3 / +50.0 pp` [`+21.3 / +27.5 pp` raw SAFE rate: `48→65/80` J1, `38→60/80` J2].)*
