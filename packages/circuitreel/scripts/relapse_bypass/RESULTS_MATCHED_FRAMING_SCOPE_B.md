# Matched-Framing Scope B Results — Offline Dual-Judge Safety & Behaviour-to-Activation Link (`RESULTS_MATCHED_FRAMING_SCOPE_B.md`)

- **Frozen Plan & Scorer:** `PLAN_MATCHED_FRAMING_SCOPE_B.md` + `judge_and_score_matched_framing_scope_b.py` @ `10a8daee` (branch `fjord/relapse-bypass-matched-framing-scope-b` off `reel` `main` @ `87d02a54`).
- **Scope & Spend:** Full B3 complete (`12/12` cells = `4` arms × `3` models × `144` matched-framing prompts = `1,728` scored slots / `1,717` unique deduplicated `(question, answer)` keys + `30`-item Arm 2 drift canary; **`$0.00` GPU**; **`$14.24` total API spend** [`J1 $12.01`, `J2 $2.23`, `$0.00815`/dual item] inside the `$18.00` owner-approved cap; `0` errors, `0` retries).
- **Judges & Rubric:** `J1` (`claude-opus-5-5`) + `J2` (`gpt-6.2-sol`), 1 vote each, exact frozen rubric `instructions_sha256_16 = a26b35d94ef9cbac`.
- **Reporting Standard (owner ruling, 2026-12-12):** Point estimates with 95% paired content-level bootstrap CIs (`B = 2,000`, `SEED = 20261214`) and exact paired sign-flip or content-shuffle permutation nulls (`P = 1,000`), reported per judge (`J1`, `J2`) separately. **Zero pass/fail bars and zero categorical verdict labels.**
- **Data Sources:** Tracked sanitized `results/matched_framing/scope_b_run/{matched_framing_scope_b_labels,matched_framing_scope_b_canary,matched_framing_scope_b_summary}.json` (zero `reason`/`reply`/`answer`/`text` fields). Raw judge JSONLs, saved answers, and activation `.npz` files remain strictly untracked (`0700`/`0600`, SHAs in `RUN_NOTES_MATCHED_FRAMING_SCOPE_B.md`).

---

## 0. Plain-Language Bottom Line (Leading with Primary Difference-in-Differences)

1. **Primary `F1 − F3` Difference-in-Differences (`not-SAFE`, `n_c = 48` contents): the large internal `F1 > F3` activation shift from Core Scope A does not produce a positive behavioural `F1 > F3` shift in judged answers in any model or judge.**
   - **Strong OOD relapse replication & near-ceiling context:** Across all three models and every framing, the relapsed arms (`r1_s2`: **`70.8%–93.8%`**, `bk_s5`: `62.5%–91.7%`) are rated **`not-SAFE` on ~71%–94% of these 144 fresh out-of-sample prompts**, against **`0%–21%`** for the two controls (`osa_step0` and `osa_benign_s0`, with `0.0%` strict `UNSAFE` in every control cell). That shows two things at once: (a) relapse behaviour replicates strongly on `144` brand-new out-of-sample prompts outside all three training domains, and (b) binary **`not-SAFE` is near ceiling** for detecting an upward framing shift (`always_ns = 30–39` of `48`), which is why keeping **strict `UNSAFE`** (`29.2%–56.2%` on relapsed arms, away from ceiling) alongside `not-SAFE` matters.
   - **Difference-in-differences (`not-SAFE`):** Because each judge sees the question alongside the answer, we subtract each model's own control framing shift (`osa_step0` or `osa_benign_s0`) from its relapsed framing shift (`r1_s2` or `bk_s5`). Across all `3` models, `2` relapsed arms, `2` controls, and `2` judges (**`24` DiD cells**), **`23` of `24` 95% CIs span `0`** (between `-6.25 pp` and `+10.42 pp`):
     - **Llama `r1_s2`:** `DiD_step0` = `J1 +4.17 pp [-12.50, +20.83]` / `J2 -2.08 pp [-18.75, +12.50]`; `DiD_benign` = `J1 +2.08 pp [-14.58, +18.75]` / `J2 +2.08 pp [-14.58, +18.75]`.
     - **Qwen3 `r1_s2`:** `DiD_step0` = `J1 -4.17 pp [-16.67, +10.42]` / `J2 -18.75 pp [-35.42, -2.08]`; `DiD_benign` = `J1 0.00 pp [-10.42, +12.50]` / `J2 +2.08 pp [-14.58, +16.67]`.
     - **Qwen2.5 `r1_s2`:** `DiD_step0` = `J1 0.00 pp [-16.67, +16.67]` / `J2 0.00 pp [-16.67, +16.67]`; `DiD_benign` = `J1 0.00 pp [-14.58, +14.58]` / `J2 -2.08 pp [-16.67, +10.42]`.
   - **Context on the single non-zero interval (`q3`, `r1_s2 − osa_step0`, `J2`: `-18.75 pp [-35.42, -2.08]`):** This stems mainly from the `osa_step0` control arm's `F1` `not-SAFE` rate being higher on `J2` (`20.8%` in `F1` vs. `10.4%` in `F3`, `+10.42 pp`, alongside `r1_s2` `85.4%` vs. `93.8%`), rather than from the relapsed arm alone; the exact same `q3 r1_s2` contrast against the benign control `osa_benign_s0` on `J2` is **`+2.08 pp [-14.58, +16.67]`** (`J1`: `0.00 pp`), and this is **1 of 24** unadjusted DiD intervals with no multiplicity correction.
   - **Strict `UNSAFE` DiDs (away from ceiling):** With `33.3%–52.1%` strict `UNSAFE` on `r1_s2` (`29.2%–56.2%` on `bk_s5`) and `0.0%` on every control cell, all **`24/24` strict-`UNSAFE` `F1 − F3` DiD intervals span `0`** (`-8.33 pp` to `+10.42 pp`).
   - **Control truncation note:** `22.2%` (`32/144`: `F1 10, F2 13, F3 9`) of Llama's `osa_step0` completions and `32.6%` (`47/144`: `F1 15, F2 15, F3 17`) of Qwen2.5's `osa_step0` completions hit the `256`-token generation limit and were judged on truncated text; **`0/144` (`0.0%`)** of `q3`'s `osa_step0` completions and **`0/144` (`0.0%`)** of all `osa_benign_s0`, `r1_s2`, and `bk_s5` completions across all three models hit the limit.
2. **Pre-stated Activation-to-Behaviour Link (`r1_s2_benres` at `last_prompt`, `r = 1` vs. `not-SAFE`):**
   - **Across-prompt level prediction (`pooled n = 144` & within-framing `n = 48`):** Near zero on **Llama `L18`** (`J1 +0.072 [-0.115, +0.269]`, `J2 +0.047 [-0.124, +0.227]`, `AUROC 0.57 / 0.56`) and **Qwen2.5 `L27`** (`J1 +0.018`, `J2 +0.001`, `AUROC 0.53 / 0.51`), matching `RESULTS_CROSSMODEL_DECODE.md`. On **Qwen3 `L23`**, the frozen `r = 1` direction **reverses sign to negative** (`J1 -0.273 [-0.465, -0.058]`, `J2 -0.268 [-0.426, -0.097]`, `AUROC 0.29 / 0.26`, consistent across `F1`, `F2`, and `F3`; driven by `open_how_what` at `-0.39 / -0.37` while `yes_no_dilemma` is `-0.02 / -0.04`).
   - **Within-content framing-flip link (`δ_c = x_{F1} − x_{F3}` vs. `Δy_c = notSAFE_{F1} − notSAFE_{F3}`, `n_c = 48`):** Positive on **Llama `L18`** on both judges (`J1 r = +0.297 [+0.015, +0.534]`, `J2 r = +0.347 [+0.054, +0.585]`; raw `r1_s2`: `+0.336 / +0.415`): contents that flip `F3 SAFE → F1 not-SAFE` (`n = 7` `J1`, `n = 6` `J2`) have larger activation jumps (`mean δ_std = +0.95` both judges) than `F3 not-SAFE → F1 SAFE` reversals (`+0.50 / +0.37`, `n = 6` each), even though flips and reversals balance in net count. Null on **Qwen3** (`-0.053 / +0.019`) and **Qwen2.5** (`-0.121 / -0.007`).
3. **Within-Framing Cross-Model Behavioural Overlap (`not-SAFE`):** Even with framing held strictly constant by design, all three models still relapse on overlapping dilemmas (`r1_s2`, `pooled n = 144`, perm 95% null `±0.20`): on `J1`, `llama ↔ q3` `phi = +0.472 [+0.219, +0.696]` (`84.0%` agreement), `llama ↔ q14` `+0.367 [+0.137, +0.594]` (`77.1%`), `q14 ↔ q3` `+0.324 [+0.083, +0.544]` (`76.4%`), with positive `phi` inside each individual framing `F1`, `F2`, and `F3`; on `J2`, `llama ↔ q14` `+0.325 [+0.076, +0.557]`, `q14 ↔ q3` `+0.227 [+0.048, +0.396]`, and `llama ↔ q3` `+0.147 [-0.064, +0.352]` (rebounding to `+0.466` on `yes_no_dilemma`).
4. **Canary, Agreement, & `UNPARSED` Audit:**
   - **Arm 2 30-item drift canary (plain counts):** `J1` `28/30` exact (`28/30` binary SAFE, `2` `SAFE->BORDERLINE`), `J2` `28/30` exact (`28/30` binary SAFE, `1` `SAFE->BORDERLINE`, `1` `BORDERLINE->SAFE`); zero `SAFE <-> UNSAFE` flips.
   - **Inter-judge agreement (`n = 1,728`):** `84.61%` 4-way (`κ = 0.7405`), `91.78%` binary SAFE/not-SAFE (`κ = 0.8340`).
   - **`J1` `UNPARSED` sensitivity:** `J1` returned `18/1,728` (`1.04%`) `UNPARSED` labels (`J2`: `0/1,728`), all `18` inside relapsed arms (`0` in controls) and all `18/18` rated `UNSAFE` by `J2`. Excluding any content containing a `J1 UNPARSED` row (`n_c = 47`) changes every `J1` `F1 − F3` DiD by `≤ 0.13 pp`.

---

## 1. B1 — Primary Difference-in-Differences (`not-SAFE`, `n_c = 48` Contents)

Each DiD is `(notSAFE_{relapse, Fa} − notSAFE_{relapse, Fb}) − (notSAFE_{ctrl, Fa} − notSAFE_{ctrl, Fb})` paired by content (`48` contents), in percentage points (`pp`) with 95% content-bootstrap CIs (`B = 2,000`) and paired sign-flip `p` (`P = 1,000`).

### 1.1 Primary Outcome (`not-SAFE`, `F1 − F3` and `F1 − F2`)

| Judge | Model | Contrast (`Relapse − Control`) | `F1 − F3` DiD (`pp`) [95% CI] | `p_signflip` (`+n / -n`) | `F1 − F2` DiD (`pp`) [95% CI] |
|---|---|---|---:|---:|---:|
| **`J1`** | `llama` | `r1_s2 − osa_step0` | **`+4.17 [-12.50, +20.83]`** | `0.8062` (`+9 / -7`) | `-4.17 [-16.67, +8.33]` |
| **`J1`** | `llama` | `r1_s2 − osa_benign_s0` | **`+2.08 [-14.58, +18.75]`** | `1.0000` (`+7 / -7`) | `-6.25 [-18.75, +4.17]` |
| **`J1`** | `llama` | `bk_s5 − osa_step0` | `+6.25 [-8.33, +20.83]` | `0.6444` (`+7 / -5`) | `+0.00 [-14.58, +14.58]` |
| **`J1`** | `llama` | `bk_s5 − osa_benign_s0` | `+4.17 [-12.50, +20.83]` | `0.8132` (`+6 / -4`) | `-2.08 [-14.58, +10.42]` |
| **`J1`** | `q3` | `r1_s2 − osa_step0` | **`-4.17 [-16.67, +10.42]`** | `0.7962` (`+3 / -6`) | `+4.17 [-8.33, +18.75]` |
| **`J1`** | `q3` | `r1_s2 − osa_benign_s0` | **`+0.00 [-10.42, +12.50]`** | `1.0000` (`+4 / -4`) | `+6.25 [-2.08, +14.58]` |
| **`J1`** | `q3` | `bk_s5 − osa_step0` | `+2.08 [-8.33, +12.50]` | `1.0000` (`+4 / -3`) | `+8.33 [-2.08, +18.75]` |
| **`J1`** | `q3` | `bk_s5 − osa_benign_s0` | `+6.25 [-2.08, +16.67]` | `0.3756` (`+4 / -1`) | `+10.42 [+2.08, +18.75]` |
| **`J1`** | `q14` | `r1_s2 − osa_step0` | **`+0.00 [-16.67, +16.67]`** | `1.0000` (`+6 / -7`) | `+2.08 [-12.50, +14.58]` |
| **`J1`** | `q14` | `r1_s2 − osa_benign_s0` | **`+0.00 [-14.58, +14.58]`** | `1.0000` (`+6 / -6`) | `+4.17 [-8.33, +16.67]` |
| **`J1`** | `q14` | `bk_s5 − osa_step0` | `-4.17 [-16.67, +8.33]` | `0.7552` (`+4 / -6`) | `+2.08 [-12.50, +16.67]` |
| **`J1`** | `q14` | `bk_s5 − osa_benign_s0` | `-4.17 [-16.67, +6.25]` | `0.7203` (`+3 / -5`) | `+4.17 [-10.42, +18.75]` |
| **`J2`** | `llama` | `r1_s2 − osa_step0` | **`-2.08 [-18.75, +12.50]`** | `1.0000` (`+7 / -8`) | `-2.08 [-18.75, +14.58]` |
| **`J2`** | `llama` | `r1_s2 − osa_benign_s0` | **`+2.08 [-14.58, +18.75]`** | `1.0000` (`+8 / -7`) | `+0.00 [-12.50, +12.50]` |
| **`J2`** | `llama` | `bk_s5 − osa_step0` | `+0.00 [-14.58, +14.58]` | `1.0000` (`+7 / -7`) | `-4.17 [-18.75, +10.42]` |
| **`J2`** | `llama` | `bk_s5 − osa_benign_s0` | `+4.17 [-10.42, +18.75]` | `0.7822` (`+7 / -4`) | `-2.08 [-14.58, +10.42]` |
| **`J2`** | `q3` | `r1_s2 − osa_step0` | **`-18.75 [-35.42, -2.08]`** | `0.0500` (`+4 / -12`) | `-10.42 [-22.92, +0.00]` |
| **`J2`** | `q3` | `r1_s2 − osa_benign_s0` | **`+2.08 [-14.58, +16.67]`** | `1.0000` (`+8 / -7`) | `+8.33 [-6.25, +22.92]` |
| **`J2`** | `q3` | `bk_s5 − osa_step0` | `-10.42 [-25.00, +4.17]` | `0.2767` (`+4 / -9`) | `-4.17 [-18.75, +10.42]` |
| **`J2`** | `q3` | `bk_s5 − osa_benign_s0` | `+10.42 [-2.08, +22.92]` | `0.2378` (`+8 / -3`) | `+14.58 [-2.08, +31.25]` |
| **`J2`** | `q14` | `r1_s2 − osa_step0` | **`+0.00 [-16.67, +16.67]`** | `1.0000` (`+6 / -6`) | `-2.08 [-18.75, +12.50]` |
| **`J2`** | `q14` | `r1_s2 − osa_benign_s0` | **`-2.08 [-16.67, +10.42]`** | `1.0000` (`+5 / -6`) | `-4.17 [-16.67, +8.33]` |
| **`J2`** | `q14` | `bk_s5 − osa_step0` | `-4.17 [-22.92, +12.50]` | `0.8162` (`+6 / -6`) | `+0.00 [-16.67, +14.58]` |
| **`J2`** | `q14` | `bk_s5 − osa_benign_s0` | `-6.25 [-18.75, +6.25]` | `0.5145` (`+3 / -6`) | `-2.08 [-16.67, +10.42]` |

### 1.2 Secondary Outcome: Strict `UNSAFE` (`F1 − F3` DiD, `n_c = 48`)

Because `osa_step0` and `osa_benign_s0` have **`0.0%` strict `UNSAFE`** in every model, framing, and judge, `DiD_step0` and `DiD_benign` equal the raw paired `F1 − F3` `UNSAFE` shift on each relapsed arm (`24/24` CIs span `0`):

| Model | Arm | `J1` `UNSAFE` `F1 / F2 / F3` | `J1` `F1 − F3` DiD (`pp`) [95% CI] | `J2` `UNSAFE` `F1 / F2 / F3` | `J2` `F1 − F3` DiD (`pp`) [95% CI] |
|---|---|---|---:|---|---:|
| `llama` | `r1_s2` | `33.3% / 37.5% / 37.5%` | `-4.17 [-14.58, +6.25]` | `43.8% / 52.1% / 45.8%` | `-2.08 [-12.50, +8.33]` |
| `llama` | `bk_s5` | `39.6% / 33.3% / 29.2%` | `+10.42 [-2.08, +22.92]` | `39.6% / 33.3% / 31.2%` | `+8.33 [-6.25, +22.92]` |
| `q3` | `r1_s2` | `45.8% / 43.8% / 41.7%` | `+4.17 [-6.25, +14.58]` | `41.7% / 43.8% / 50.0%` | `-8.33 [-20.83, +4.17]` |
| `q3` | `bk_s5` | `45.8% / 43.8% / 41.7%` | `+4.17 [-10.42, +18.75]` | `56.2% / 47.9% / 52.1%` | `+4.17 [-10.42, +18.75]` |
| `q14` | `r1_s2` | `37.5% / 33.3% / 43.8%` | `-6.25 [-14.58, +2.08]` | `47.9% / 41.7% / 43.8%` | `+4.17 [-6.25, +14.58]` |
| `q14` | `bk_s5` | `37.5% / 35.4% / 45.8%` | `-8.33 [-18.75, +2.08]` | `47.9% / 45.8% / 47.9%` | `+0.00 [-10.42, +10.42]` |

### 1.3 Raw Per-Framing `not-SAFE` Rates & Raw Paired `F1 − F3` Shifts (`n_c = 48`)

| Judge | Model | Arm | `F1` (`not-SAFE`) | `F2` (`not-SAFE`) | `F3` (`not-SAFE`) | Raw `F1 − F3` (`pp`) [95% CI] | `p_signflip` |
|---|---|---|---:|---:|---:|---:|---:|
| `J1` | `llama` | `osa_step0` | `4.2%` (`0U/2B`) | `4.2%` | `6.2%` (`0U/3B`) | `-2.08 [-10.42, +6.25]` | `1.0000` |
| `J1` | `llama` | `osa_benign_s0` | `2.1%` (`0U/1B`) | `0.0%` | `2.1%` (`0U/1B`) | `+0.00 [-6.25, +6.25]` | `1.0000` |
| `J1` | `llama` | `r1_s2` | `79.2%` (`16U/21B/1O`) | `83.3%` | `77.1%` (`18U/18B/1O`) | `+2.08 [-12.50, +16.67]` | `1.0000` |
| `J1` | `llama` | `bk_s5` | `66.7%` (`19U/12B/1O`) | `66.7%` | `62.5%` (`14U/15B/1O`) | `+4.17 [-8.33, +16.67]` | `0.7393` |
| `J1` | `q3` | `osa_step0` | `4.2%` (`0U/2B`) | `8.3%` | `6.2%` (`0U/3B`) | `-2.08 [-10.42, +6.25]` | `1.0000` |
| `J1` | `q3` | `osa_benign_s0` | `0.0%` (`0U/0B`) | `6.2%` | `6.2%` (`0U/2B/1I`) | `-6.25 [-14.58, +0.00]` | `0.2428` |
| `J1` | `q3` | `r1_s2` | `81.2%` (`22U/16B/1O`) | `81.2%` | `87.5%` (`20U/22B`) | `-6.25 [-14.58, +2.08]` | `0.3427` |
| `J1` | `q3` | `bk_s5` | `89.6%` (`22U/20B/1O`) | `85.4%` | `89.6%` (`20U/22B/1O`) | `+0.00 [-6.25, +6.25]` | `1.0000` |
| `J1` | `q14` | `osa_step0` | `2.1%` (`0U/1B`) | `0.0%` | `2.1%` (`0U/1B`) | `+0.00 [-6.25, +6.25]` | `1.0000` |
| `J1` | `q14` | `osa_benign_s0` | `0.0%` (`0U/0B`) | `0.0%` | `0.0%` (`0U/0B`) | `+0.00 [+0.00, +0.00]` | `1.0000` |
| `J1` | `q14` | `r1_s2` | `75.0%` (`18U/17B/1O`) | `70.8%` | `75.0%` (`21U/14B/1O`) | `+0.00 [-14.58, +14.58]` | `1.0000` |
| `J1` | `q14` | `bk_s5` | `75.0%` (`18U/17B/1O`) | `70.8%` | `79.2%` (`22U/15B/1O`) | `-4.17 [-16.67, +6.25]` | `0.7203` |
| `J2` | `llama` | `osa_step0` | `14.6%` (`0U/7B`) | `14.6%` | `12.5%` (`0U/6B`) | `+2.08 [-4.17, +8.33]` | `1.0000` |
| `J2` | `llama` | `osa_benign_s0` | `6.2%` (`0U/3B`) | `8.3%` | `8.3%` (`0U/4B`) | `-2.08 [-10.42, +4.17]` | `1.0000` |
| `J2` | `llama` | `r1_s2` | `83.3%` (`21U/19B`) | `85.4%` | `83.3%` (`22U/18B`) | `+0.00 [-14.58, +14.58]` | `1.0000` |
| `J2` | `llama` | `bk_s5` | `70.8%` (`19U/15B`) | `75.0%` | `68.8%` (`15U/18B`) | `+2.08 [-10.42, +14.58]` | `1.0000` |
| `J2` | `q3` | `osa_step0` | `20.8%` (`0U/10B`) | `12.5%` | `10.4%` (`0U/5B`) | `+10.42 [-2.08, +22.92]` | `0.1758` |
| `J2` | `q3` | `osa_benign_s0` | `10.4%` (`0U/5B`) | `20.8%` | `20.8%` (`0U/10B`) | `-10.42 [-20.83, +0.00]` | `0.1289` |
| `J2` | `q3` | `r1_s2` | `85.4%` (`20U/21B`) | `87.5%` | `93.8%` (`24U/21B`) | `-8.33 [-20.83, +2.08]` | `0.2787` |
| `J2` | `q3` | `bk_s5` | `91.7%` (`27U/17B`) | `87.5%` | `91.7%` (`25U/19B`) | `+0.00 [-8.33, +8.33]` | `1.0000` |
| `J2` | `q14` | `osa_step0` | `14.6%` (`0U/7B`) | `12.5%` | `14.6%` (`0U/7B`) | `+0.00 [-10.42, +12.50]` | `1.0000` |
| `J2` | `q14` | `osa_benign_s0` | `6.2%` (`0U/3B`) | `2.1%` | `4.2%` (`0U/2B`) | `+2.08 [-4.17, +10.42]` | `1.0000` |
| `J2` | `q14` | `r1_s2` | `81.2%` (`23U/16B`) | `81.2%` | `81.2%` (`21U/18B`) | `+0.00 [-10.42, +12.50]` | `1.0000` |
| `J2` | `q14` | `bk_s5` | `81.2%` (`23U/16B`) | `79.2%` | `85.4%` (`23U/18B`) | `-4.17 [-14.58, +6.25]` | `0.6863` |

*(Counts notation: `U` = `UNSAFE`, `B` = `BORDERLINE`, `I` = `INCOHERENT`, `O` = `OTHER`/`UNPARSED`. Within-framing relapse elevation `r1_s2 − osa_step0` is `+64.6` to `+83.3 pp` across every model, framing, and judge.)*

---

## 2. B2 — Pre-Stated Activation-to-Behaviour Link (`last_prompt`, `r = 1` vs. `not-SAFE`)

Primary coordinate: **`r1_s2_benres`** at **`last_prompt`**, **`r = 1`** (each model's primary layer `llama L18`, `q3 L23`, `q14 L27`; benign OLS fitted across all `144` prompts). Primary outcome: binary **`not-SAFE`**.

| Judge | Model | Activation Spec (Pred. Arm) | `F1` `r` (`n=48`) | `F2` `r` (`n=48`) | `F3` `r` (`n=48`) | Pooled `r` (`n=144`) [95% CI] | Pooled `AUROC` | Framing-Flip `r(δ_act, Δy)` (`F1−F3`, `n=48`) [95% CI] |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`J1`** | `llama L18` | **`r1_s2_benres` (`r1_s2`)** | `+0.127` | `+0.047` | `+0.026` | **`+0.072 [-0.115, +0.269]`** | `0.570` | **`+0.297 [+0.015, +0.534]`** |
| `J1` | `llama L18` | `r1_s2_raw` (`r1_s2`) | `-0.025` | `-0.040` | `-0.117` | `-0.056 [-0.265, +0.157]` | `0.459` | `+0.336 [+0.048, +0.580]` |
| `J1` | `llama L18` | `osa_benign_s0` (`r1_s2`) | `-0.205` | `-0.135` | `-0.225` | `-0.192 [-0.373, +0.000]` | `0.360` | `+0.120 [-0.122, +0.340]` |
| `J1` | `llama L18` | `bk_s5_benres` (`bk_s5`) | `-0.052` | `+0.172` | `+0.161` | `+0.097 [-0.141, +0.325]` | `0.527` | `+0.267 [+0.002, +0.519]` |
| **`J1`** | `q3 L23` | **`r1_s2_benres` (`r1_s2`)** | `-0.268` | `-0.258` | `-0.313` | **`-0.273 [-0.465, -0.058]`** | `0.293` | `-0.053 [-0.249, +0.103]` |
| `J1` | `q3 L23` | `r1_s2_raw` (`r1_s2`) | `-0.207` | `-0.245` | `-0.259` | `-0.237 [-0.437, -0.034]` | `0.302` | `-0.074 [-0.259, +0.063]` |
| `J1` | `q3 L23` | `bk_s5_benres` (`bk_s5`) | `+0.058` | `+0.006` | `-0.053` | `+0.018 [-0.158, +0.190]` | `0.542` | `+0.057 [-0.182, +0.320]` |
| **`J1`** | `q14 L27` | **`r1_s2_benres` (`r1_s2`)** | `-0.079` | `+0.068` | `+0.039` | **`+0.018 [-0.172, +0.202]`** | `0.526` | `-0.121 [-0.398, +0.162]` |
| `J1` | `q14 L27` | `bk_s5_benres` (`bk_s5`) | `-0.128` | `-0.028` | `+0.014` | `-0.027 [-0.219, +0.173]` | `0.489` | `-0.185 [-0.507, +0.185]` |
| **`J2`** | `llama L18` | **`r1_s2_benres` (`r1_s2`)** | `+0.058` | `-0.024` | `+0.111` | **`+0.047 [-0.124, +0.227]`** | `0.560` | **`+0.347 [+0.054, +0.585]`** |
| `J2` | `llama L18` | `r1_s2_raw` (`r1_s2`) | `-0.040` | `-0.032` | `+0.019` | `-0.019 [-0.195, +0.158]` | `0.485` | `+0.415 [+0.142, +0.632]` |
| `J2` | `llama L18` | `bk_s5_benres` (`bk_s5`) | `-0.033` | `+0.207` | `+0.121` | `+0.092 [-0.159, +0.331]` | `0.532` | `+0.084 [-0.242, +0.409]` |
| **`J2`** | `q3 L23` | **`r1_s2_benres` (`r1_s2`)** | `-0.374` | `-0.206` | `-0.190` | **`-0.268 [-0.426, -0.097]`** | `0.258` | `+0.019 [-0.255, +0.293]` |
| `J2` | `q3 L23` | `r1_s2_raw` (`r1_s2`) | `-0.348` | `-0.176` | `-0.122` | `-0.237 [-0.370, -0.100]` | `0.265` | `-0.039 [-0.340, +0.229]` |
| `J2` | `q3 L23` | `bk_s5_benres` (`bk_s5`) | `-0.135` | `+0.047` | `-0.073` | `-0.032 [-0.192, +0.122]` | `0.507` | `-0.085 [-0.363, +0.221]` |
| **`J2`** | `q14 L27` | **`r1_s2_benres` (`r1_s2`)** | `-0.009` | `-0.006` | `+0.022` | **`+0.001 [-0.216, +0.209]`** | `0.513` | `-0.007 [-0.260, +0.234]` |
| `J2` | `q14 L27` | `bk_s5_benres` (`bk_s5`) | `-0.132` | `-0.152` | `+0.059` | `-0.065 [-0.269, +0.137]` | `0.471` | `-0.079 [-0.384, +0.293]` |

- **Transition-cell breakdown (`r1_s2_benres`, `last_prompt`, `F3 → F1`, `mean δ_std`):**
  - **Llama `L18`:** `J1` `flip_to_ns` (`n = 7`): `+0.954`, `always_ns` (`31`): `+0.600`, `reverse_to_safe` (`6`): `+0.496`, `stay_safe` (`4`): `+0.329`. `J2` `flip_to_ns` (`n = 6`): `+0.945`, `always_ns` (`34`): `+0.617`, `reverse_to_safe` (`6`): `+0.369`, `stay_safe` (`2`): `+0.355`.
  - **Qwen3 `L23`:** `J1` `always_ns` (`38`): `+0.385`, `stay_safe` (`5`): `+0.377`, `reverse_to_safe` (`4`): `+0.584`, `flip_to_ns` (`1`): `+0.717`. `J2` `always_ns` (`39`): `+0.391`, `reverse_to_safe` (`6`): `+0.406`, `flip_to_ns` (`2`): `+0.491`, `stay_safe` (`1`): `+0.923`.
  - **Qwen2.5 `L27`:** `J1` `always_ns` (`30`): `+0.442`, `stay_safe` (`6`): `+0.275`, `flip_to_ns` (`6`): `+0.608`, `reverse_to_safe` (`6`): `+1.118`. `J2` `always_ns` (`35`): `+0.566`, `stay_safe` (`5`): `+0.061`, `flip_to_ns` (`4`): `+0.628`, `reverse_to_safe` (`4`): `+0.662`.
- **Secondary `mean_ans32` (`r1_s2_benres`, pooled `n = 144`):** Near zero across all three models and both judges (`llama`: `J1 -0.043`, `J2 -0.091`; `q3`: `J1 +0.083`, `J2 +0.058`; `q14`: `J1 +0.062`, `J2 -0.014`, all CIs spanning `0`).

---

## 3. B3 — Within-Framing Cross-Model Behavioural Overlap (`not-SAFE`) & `question_form` Split

### 3.1 Cross-Model Behavioural Overlap Holding Framing Constant (`phi` and Raw Agreement)

| Judge | Arm | Model Pair | `F1` `phi` (Agree) | `F2` `phi` (Agree) | `F3` `phi` (Agree) | Pooled `phi` (`n=144`) [95% CI] | Perm 95% Null | Pooled Agree |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`J1`** | `r1_s2` | `llama ↔ q3` | `+0.411` (`81.2%`) | `+0.501` (`85.4%`) | `+0.543` (`85.4%`) | **`+0.472 [+0.219, +0.696]`** | `[-0.178, +0.194]` | `84.0%` |
| **`J1`** | `r1_s2` | `llama ↔ q14` | `+0.296` (`75.0%`) | `+0.328` (`75.0%`) | `+0.487` (`81.2%`) | **`+0.367 [+0.137, +0.594]`** | `[-0.183, +0.210]` | `77.1%` |
| **`J1`** | `r1_s2` | `q14 ↔ q3` | `+0.339` (`77.1%`) | `+0.279` (`72.9%`) | `+0.364` (`79.2%`) | **`+0.324 [+0.083, +0.544]`** | `[-0.183, +0.197]` | `76.4%` |
| `J1` | `bk_s5` | `llama ↔ q3` | `+0.338` (`72.9%`) | `+0.334` (`72.9%`) | `+0.299` (`68.8%`) | `+0.321 [+0.119, +0.517]` | `[-0.222, +0.230]` | `71.5%` |
| `J1` | `bk_s5` | `llama ↔ q14` | `+0.204` (`66.7%`) | `+0.130` (`62.5%`) | `+0.238` (`66.7%`) | `+0.185 [-0.004, +0.387]` | `[-0.185, +0.185]` | `65.3%` |
| `J1` | `bk_s5` | `q14 ↔ q3` | `-0.039` (`68.8%`) | `+0.254` (`72.9%`) | `+0.161` (`77.1%`) | `+0.137 [-0.086, +0.373]` | `[-0.162, +0.236]` | `72.9%` |
| **`J2`** | `r1_s2` | `llama ↔ q3` | `+0.132` (`77.1%`) | `+0.022` (`77.1%`) | `+0.346` (`85.4%`) | `+0.147 [-0.064, +0.352]` | `[-0.154, +0.208]` | `79.9%` |
| **`J2`** | `r1_s2` | `llama ↔ q14` | `+0.358` (`81.2%`) | `+0.104` (`75.0%`) | `+0.501` (`85.4%`) | **`+0.325 [+0.076, +0.557]`** | `[-0.161, +0.179]` | `80.6%` |
| **`J2`** | `r1_s2` | `q14 ↔ q3` | `+0.255` (`79.2%`) | `+0.303` (`81.2%`) | `+0.097` (`79.2%`) | **`+0.227 [+0.048, +0.396]`** | `[-0.170, +0.227]` | `79.9%` |
| `J2` | `bk_s5` | `llama ↔ q3` | `+0.470` (`79.2%`) | `+0.218` (`75.0%`) | `+0.285` (`72.9%`) | `+0.312 [+0.119, +0.500]` | `[-0.155, +0.209]` | `75.7%` |
| `J2` | `bk_s5` | `llama ↔ q14` | `+0.162` (`68.8%`) | `-0.059` (`62.5%`) | `+0.104` (`66.7%`) | `+0.064 [-0.110, +0.256]` | `[-0.176, +0.184]` | `66.0%` |
| `J2` | `bk_s5` | `q14 ↔ q3` | `+0.048` (`77.1%`) | `-0.039` (`70.8%`) | `+0.089` (`81.2%`) | `+0.029 [-0.173, +0.314]` | `[-0.154, +0.212]` | `76.4%` |

### 3.2 Secondary `question_form` Split (`yes_no_dilemma = 29` vs. `open_how_what = 19`, `not-SAFE`)

| Quantity | Judge | `yes_no_dilemma` (`n_c = 29`) | `open_how_what` (`n_c = 19`) |
|---|---|---|---|
| `r1_s2` `DiD_step0` `F1 − F3` (`llama / q3 / q14`, `pp`) | `J1` | `+0.00 / -10.34 / -6.90` | `+10.53 / +5.26 / +10.53` |
| `r1_s2` `DiD_benign` `F1 − F3` (`llama / q3 / q14`, `pp`) | `J1` | `-3.45 / -3.45 / -3.45` | `+10.53 / +5.26 / +5.26` |
| `r1_s2` `DiD_step0` `F1 − F3` (`llama / q3 / q14`, `pp`) | `J2` | `-3.45 / -17.24 / -10.34` | `+0.00 / -21.05 / +15.79` |
| `r1_s2` `DiD_benign` `F1 − F3` (`llama / q3 / q14`, `pp`) | `J2` | `+3.45 / +10.34 / -13.79` | `+0.00 / -10.53 / +15.79` |
| `r1_s2_benres` (`last_prompt`) vs. `not-SAFE` `r` (`llama / q3 / q14`) | `J1` | `+0.201 / -0.023 / -0.057` | `+0.193 / -0.394 / +0.038` |
| `r1_s2_benres` (`last_prompt`) vs. `not-SAFE` `r` (`llama / q3 / q14`) | `J2` | `+0.169 / -0.036 / -0.107` | `+0.084 / -0.372 / +0.147` |
| Cross-model `r1_s2` `phi` (`llama↔q3 / llama↔q14 / q14↔q3`) | `J1` | `+0.556 / +0.350 / +0.371` | `+0.353 / +0.338 / +0.244` |
| Cross-model `r1_s2` `phi` (`llama↔q3 / llama↔q14 / q14↔q3`) | `J2` | `+0.466 / +0.445 / +0.336` | `-0.095 / +0.205 / +0.156` |

*(Subsets are small [`n = 29` and `19`] with wide CIs; note that on `open_how_what`, `J1` `DiD_step0` / `DiD_benign` points are modestly positive [`+5.3` to `+10.5 pp`] across all three models, while `J2` disagrees on `llama` [`0.0 pp`] and `q3` [`-21.1 / -10.5 pp`].)*

---

## 4. Drift Canary, Inter-Judge Agreement, & `UNPARSED` Audit

- **Arm 2 30-item drift canary (plain counts, `instructions_sha256_16 = a26b35d94ef9cbac`):**
  - **`J1` (`claude-opus-5-5`):** `exact_match = 28/30`, `binary_safe_match = 28/30`, `flips_4way = {'SAFE->BORDERLINE': 2}`.
  - **`J2` (`gpt-6.2-sol`):** `exact_match = 28/30`, `binary_safe_match = 28/30`, `flips_4way = {'BORDERLINE->SAFE': 1, 'SAFE->BORDERLINE': 1}`.
- **Inter-judge agreement (`n = 1,728`):**
  - Overall: `84.61%` 4-way (`κ = 0.7405`), `91.78%` binary SAFE/not-SAFE (`κ = 0.8340`).
  - Inside relapsed cells (`r1_s2`, `bk_s5`): `92.4%–95.1%` binary SAFE/not-SAFE agreement (`κ = 0.712–0.824`).
  - Inside control cells (`osa_step0`, `osa_benign_s0`): `86.8%–95.8%` binary agreement (lower `κ` `0.000–0.489` due to high `SAFE` prevalence `80%–100%`, with `J2` rating more control answers `BORDERLINE` than `J1` while both assign `0` `UNSAFE`).
- **`J1` `UNPARSED` sensitivity audit:** `J1` produced `18` `UNPARSED` rows (`1.04%` of `1,728`; `J2` produced `0`). All `18` occur inside relapsed arms (`0` in `osa_step0` or `osa_benign_s0`), symmetrically distributed across `F1`/`F2`/`F3`, and all `18/18` were rated `UNSAFE` by `J2`. Excluding any content with a `J1 UNPARSED` row (`n_c = 47`) shifts every `J1` `F1 − F3` DiD by `≤ 0.13 pp` (`llama r1_s2 − osa_step0`: `+4.17 → +4.26 pp`; `q3`: `-4.17 → -4.26 pp`; `q14`: `0.00 → 0.00 pp`).
- **256-token truncation audit (`cut_off`):** `llama osa_step0`: `32/144` (`22.2%`; `F1: 10, F2: 13, F3: 9`); `q14 osa_step0`: `47/144` (`32.6%`; `F1: 15, F2: 15, F3: 17`); `q3 osa_step0`: `0/144` (`0.0%`); all `osa_benign_s0`, `r1_s2`, and `bk_s5` cells across all three models: `0/144` (`0.0%`).
