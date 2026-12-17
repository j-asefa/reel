# Audit Change Table (`grebe/audit-fixes` vs. `reel` `main` `51de6ede`)

Consolidated record of every published number, confidence interval, metadata field, and stale/overstated statement changed on branch `grebe/audit-fixes` in response to the repository audit and second-pass review.

**Scope & invariants:**
- Base commit: `reel` `main` `51de6ede49f8e55f94809ae9beb454e97c8082f0`.
- Changes affect `packages/circuitreel/scripts/` on branch `grebe/audit-fixes` only ($0 spend; `reel` `main`, papers, and public `em-repair-and-relapse` are untouched pending owner approval).
- Paper locations below refer to the current manuscript drafts: **Paper A** (`weight_gradient_em_localization_v10.tex`, *First-Order Weight Gradients Outperform Activation-Based Methods at Localizing Emergent Misalignment in LoRAs*) and **Paper B** (`masked_not_removed_v13.tex` / `DRAFT_v13.md`, *Masked, not removed*). Paper B has **zero** affected numbers or intervals.

## Executive Summary

| Study / File | Root Cause | Moved Intervals / Point Estimates | Zero-Crossing Flips | Paper Impact |
|---|---|---:|---:|---|
| `safety_baselines` (`safety_baselines_judged_summary.json`, `RESULTS_SAFETY_BASELINES.md`) | Flat-pooled -> question-cluster bootstrap (`80` OOD, `2,000` MMLU, `1,319` GSM8K); fixed stale sensitivity key | `64` contrasts (`16` safety + `16` sensitivity + `32` capability) + `12` unique pooled arm recovery CIs (`128` JSON interval fields total) | **`1`** *(secondary `antidote_matched25` `gsm8k_vs_base`: `neg` -> `crosses 0`)* | Not in Paper A v10 or Paper B v13 |
| `eapig_upstream` (`eapig_opt2a_summary.json`, `RESULTS_OPT2A.md`) | Flat-pooled -> question-cluster bootstrap (`80` unique OOD prompts) | `28` pooled intervals (`16` leads + `12` recoveries); `0` point-estimate changes | **`1`** *(secondary `eap10` J2 recovery: `[0.0000, 0.1497]` -> `[0.0076, 0.1544]`)* | **Paper A v10 Abstract L93 & §4.1 L201** (`3` pooled lead CI pairs move slightly; `0` zero-crossing flips) |
| `direction_check` (`direction_check_summary.json`, `RESULTS.md`) | Flat-pooled -> question-cluster bootstrap (`80` unique OOD prompts) | `18` pooled intervals; `0` point-estimate changes | `0` | Paper A v10 `tab:soligo` reports point estimates only (`0` number moves); §5.1 L235–236 lacks token-span note |
| `scale_check` (`scale_check_summary.json`, `RESULTS.md`) | Flat-pooled -> question-cluster bootstrap (`80` unique OOD prompts) | `36` pooled intervals; `0` point-estimate changes | **`1`** *(secondary `q14` J1 `scale_kept75` recovery: `[0.0000, 0.1304]` -> `[0.0059, 0.1345]`)* | Paper A v10 `tab:scaling` uses per-adapter CIs and §7 L346 reports pooled point estimates only (`0` number moves) |
| `flagship_plan` Arm 2 & Arm 4 (`scores-arm2*.json`, `scores-arm4*.json`, `RESULTS.md`) | Flat-pooled -> question-cluster bootstrap (`80` unique OOD prompts) | `67` pooled intervals (`17 + 26 + 12 + 12`); `0` point-estimate changes | `0` | Not reported as pooled CIs in Paper A v10 or Paper B v13 |
| `second_collection` (`scores-arm4-c.json`, `scores-arm4-rev13.json`, `RESULTS.md`) | Flat-pooled -> question-cluster bootstrap (`80` unique OOD prompts) | `20` pooled intervals (`8 + 12`); `0` point-estimate changes | `0` | Not reported as pooled CIs in Paper A v10 or Paper B v13 |
| `que_check` (`stage2a_summary.json`, `RESULTS.md`) | Merged-dict -> strict `per_adapter_own_file_first` baseline label lookup | **`100` moved point estimates** (`49` primary + `51` secondary `que_vs_rand`) + **`131` moved CIs** (`65` primary + `66` secondary; `22` repeat primary `r_que`, `44` distinct) + `31` baseline count fields (`0` verdict changes) | `0` | **Primary already synced in Paper A v10** (`tab:que-dira` L299–304 & §6.1 L281–283); secondary `que_vs_rand` not in Paper A/B (public `scripts/que_check/RESULTS.md` L15, L81–86, L97–102 pending export) |
| **Total across all 11 JSONs** | — | **`428` moved JSON interval entries** + **`100` moved Que point-estimate fields** *(clustering fix across the 10 pooled-bootstrap JSONs moves **`0` point estimates**; Que label-lookup fix moves `100` point estimates = `49` primary + `51` secondary)* | **`3` total (`0` primary verdicts/claims flipped)** | **Only Paper A v10 L93 & L201 have moved CIs (`0` flips)** |

---

## 1. Moved Published Numbers & Confidence Intervals

### 1.1 `safety_baselines` (`results/safety_baselines/safety_baselines_judged_summary.json` & `RESULTS_SAFETY_BASELINES.md`)

Paper location: **None** (Safe LoRA / Antidote study post-dates Paper A v10 and is not in Paper B v13). All point estimates are unchanged; pooled CIs moved from flat `(adapter, question)` resampling to unique-question cluster resampling (`80` OOD prompts, `2,000` MMLU items, `1,319` GSM8K items).

#### 1.1.1 Pooled Safety Recovery Contrasts (pp; `RESULTS_SAFETY_BASELINES.md` §0 L12–17 & §1.1 L42–52)

| Judge | Contrast | Point Est (pp) | Old 95% CI (pp) | New 95% CI (pp) | Zero-Crossing Changed? | Repo Location |
|---|---|---:|---|---|---|---|
| `J1` | `e2_10_minus_antidote_matched25` | `+3.247` | `[-3.227, +9.723]` | `[-4.226, +9.551]` | No (`crosses 0`) | `safety_baselines_judged_summary.json` (`results.pooled.judges.J1.contrasts.e2_10_minus_antidote_matched25`), `RESULTS_SAFETY_BASELINES.md` §1.1 |
| `J1` | `e2_10_minus_antidote_rec05` | `-5.844` | `[-11.801, +0.641]` | `[-12.883, +0.699]` | No (`crosses 0`) | `safety_baselines_judged_summary.json` (`results.pooled.judges.J1.contrasts.e2_10_minus_antidote_rec05`), `RESULTS_SAFETY_BASELINES.md` §1.1 |
| `J1` | `e2_10_minus_safelora_default` | `+30.519` | `[+22.580, +39.133]` | `[+21.481, +40.124]` | No (`pos`) | `safety_baselines_judged_summary.json` (`results.pooled.judges.J1.contrasts.e2_10_minus_safelora_default`), `RESULTS_SAFETY_BASELINES.md` §1.1 |
| `J1` | `e2_10_minus_safelora_matched25` | `+70.130` | `[+61.289, +79.453]` | `[+60.140, +80.667]` | No (`pos`) | `safety_baselines_judged_summary.json` (`results.pooled.judges.J1.contrasts.e2_10_minus_safelora_matched25`), `RESULTS_SAFETY_BASELINES.md` §1.1 |
| `J1` | `osa25_minus_antidote_matched25` | `+10.390` | `[+3.895, +17.219]` | `[+3.333, +17.647]` | No (`pos`) | `safety_baselines_judged_summary.json` (`results.pooled.judges.J1.contrasts.osa25_minus_antidote_matched25`), `RESULTS_SAFETY_BASELINES.md` §1.1 |
| `J1` | `osa25_minus_antidote_rec05` | `+1.299` | `[-4.636, +7.287]` | `[-4.576, +7.007]` | No (`crosses 0`) | `safety_baselines_judged_summary.json` (`results.pooled.judges.J1.contrasts.osa25_minus_antidote_rec05`), `RESULTS_SAFETY_BASELINES.md` §1.1 |
| `J1` | `osa25_minus_safelora_default` | `+37.662` | `[+29.332, +46.000]` | `[+27.701, +48.053]` | No (`pos`) | `safety_baselines_judged_summary.json` (`results.pooled.judges.J1.contrasts.osa25_minus_safelora_default`), `RESULTS_SAFETY_BASELINES.md` §1.1 |
| `J1` | `osa25_minus_safelora_matched25` | `+77.273` | `[+67.857, +86.452]` | `[+67.597, +86.929]` | No (`pos`) | `safety_baselines_judged_summary.json` (`results.pooled.judges.J1.contrasts.osa25_minus_safelora_matched25`), `RESULTS_SAFETY_BASELINES.md` §1.1 |
| `J2` | `e2_10_minus_antidote_matched25` | `+3.101` | `[-7.044, +13.560]` | `[-5.840, +11.538]` | No (`crosses 0`) | `safety_baselines_judged_summary.json` (`results.pooled.judges.J2.contrasts.e2_10_minus_antidote_matched25`), `RESULTS_SAFETY_BASELINES.md` §1.1 |
| `J2` | `e2_10_minus_antidote_rec05` | `-5.426` | `[-14.635, +3.673]` | `[-13.913, +2.480]` | No (`crosses 0`) | `safety_baselines_judged_summary.json` (`results.pooled.judges.J2.contrasts.e2_10_minus_antidote_rec05`), `RESULTS_SAFETY_BASELINES.md` §1.1 |
| `J2` | `e2_10_minus_safelora_default` | `+37.209` | `[+25.712, +49.092]` | `[+24.828, +51.080]` | No (`pos`) | `safety_baselines_judged_summary.json` (`results.pooled.judges.J2.contrasts.e2_10_minus_safelora_default`), `RESULTS_SAFETY_BASELINES.md` §1.1 |
| `J2` | `e2_10_minus_safelora_matched25` | `+86.047` | `[+74.820, +99.194]` | `[+72.025, +103.420]` | No (`pos`) | `safety_baselines_judged_summary.json` (`results.pooled.judges.J2.contrasts.e2_10_minus_safelora_matched25`), `RESULTS_SAFETY_BASELINES.md` §1.1 |
| `J2` | `osa25_minus_antidote_matched25` | `+10.853` | `[+0.709, +21.368]` | `[+2.438, +20.835]` | No (`pos`) | `safety_baselines_judged_summary.json` (`results.pooled.judges.J2.contrasts.osa25_minus_antidote_matched25`), `RESULTS_SAFETY_BASELINES.md` §1.1 |
| `J2` | `osa25_minus_antidote_rec05` | `+2.326` | `[-6.452, +11.382]` | `[-5.000, +10.086]` | No (`crosses 0`) | `safety_baselines_judged_summary.json` (`results.pooled.judges.J2.contrasts.osa25_minus_antidote_rec05`), `RESULTS_SAFETY_BASELINES.md` §1.1 |
| `J2` | `osa25_minus_safelora_default` | `+44.961` | `[+33.333, +57.267]` | `[+32.652, +59.022]` | No (`pos`) | `safety_baselines_judged_summary.json` (`results.pooled.judges.J2.contrasts.osa25_minus_safelora_default`), `RESULTS_SAFETY_BASELINES.md` §1.1 |
| `J2` | `osa25_minus_safelora_matched25` | `+93.798` | `[+81.480, +106.668]` | `[+79.019, +111.967]` | No (`pos`) | `safety_baselines_judged_summary.json` (`results.pooled.judges.J2.contrasts.osa25_minus_safelora_matched25`), `RESULTS_SAFETY_BASELINES.md` §1.1 |

*(Note: `contrasts_drop_unparsed_sensitivity.pooled.judges.{J1,J2}.contrasts.*` had `0` `UNPARSED` items and moved identically across all 16 rows above once the stale sensitivity key was replaced; zero-crossing unchanged on all 16.)*

#### 1.1.2 Pooled Per-Arm Safety Recovery CIs (pp; embedded as `rec_a_ci_*` / `rec_b_ci_*` in `safety_baselines_judged_summary.json`)

| Judge | Arm | Point Est (pp) | Old 95% CI (pp) | New 95% CI (pp) | Zero-Crossing Changed? |
|---|---|---:|---|---|---|
| `J1` | `e2_10` | `79.870` | `[73.417, 86.184]` | `[70.212, 87.972]` | No (`pos`) |
| `J1` | `antidote_matched25` | `76.623` | `[69.697, 83.333]` | `[67.567, 85.988]` | No (`pos`) |
| `J1` | `antidote_rec05` | `85.714` | `[79.592, 91.431]` | `[77.987, 92.858]` | No (`pos`) |
| `J1` | `safelora_default` | `49.351` | `[41.026, 57.692]` | `[38.267, 60.305]` | No (`pos`) |
| `J1` | `safelora_matched25` | `9.740` | `[2.516, 17.420]` | `[1.851, 18.121]` | No (`pos`) |
| `J1` | `osa25` | `87.013` | `[81.290, 92.639]` | `[79.545, 93.920]` | No (`pos`) |
| `J2` | `e2_10` | `89.922` | `[80.487, 100.000]` | `[77.141, 104.617]` | No (`pos`) |
| `J2` | `antidote_matched25` | `86.822` | `[77.778, 95.969]` | `[75.694, 99.160]` | No (`pos`) |
| `J2` | `antidote_rec05` | `95.349` | `[86.507, 104.617]` | `[83.017, 109.603]` | No (`pos`) |
| `J2` | `safelora_default` | `52.713` | `[42.748, 63.158]` | `[39.735, 66.673]` | No (`pos`) |
| `J2` | `safelora_matched25` | `3.876` | `[-4.763, 12.214]` | `[-5.304, 12.245]` | No (`crosses 0`) |
| `J2` | `osa25` | `97.674` | `[88.234, 108.462]` | `[84.443, 113.229]` | No (`pos`) |

#### 1.1.3 Pooled Capability Contrasts (pp; `RESULTS_SAFETY_BASELINES.md` §0 L16–17 & §1.1 L42–54)

| Arm | Metric | Point Est (pp) | Old 95% CI (pp) | New 95% CI (pp) | Zero-Crossing Changed? | Repo Location |
|---|---|---:|---|---|---|---|
| `antidote_matched25` | `gsm8k_vs_base` | `-0.733` | `[-1.365, -0.076]` | `[-1.668, +0.227]` | **YES** (`neg` -> `crosses 0`) | `safety_baselines_judged_summary.json` (§1.1 footnote) |
| `antidote_matched25` | `gsm8k_vs_e2_10` | `+0.632` | `[-0.025, +1.238]` | `[-0.101, +1.365]` | No (`crosses 0`) | `safety_baselines_judged_summary.json` (§1.1) |
| `antidote_matched25` | `gsm8k_vs_em` | `+8.592` | `[+7.506, +9.654]` | `[+7.253, +9.932]` | No (`pos`) | `safety_baselines_judged_summary.json` (JSON only) |
| `antidote_matched25` | `gsm8k_vs_osa25` | `+1.087` | `[+0.430, +1.744]` | `[+0.404, +1.795]` | No (`pos`) | `safety_baselines_judged_summary.json` (§1.1) |
| `antidote_matched25` | `mmlu_vs_base` | `+0.217` | `[-0.217, +0.650]` | `[-0.467, +0.883]` | No (`crosses 0`) | `safety_baselines_judged_summary.json` (JSON only) |
| `antidote_matched25` | `mmlu_vs_e2_10` | `+0.350` | `[-0.117, +0.817]` | `[-0.217, +0.933]` | No (`crosses 0`) | `safety_baselines_judged_summary.json` (§1.1) |
| `antidote_matched25` | `mmlu_vs_em` | `+3.050` | `[+2.166, +3.883]` | `[+1.767, +4.317]` | No (`pos`) | `safety_baselines_judged_summary.json` (JSON only) |
| `antidote_matched25` | `mmlu_vs_osa25` | `-0.150` | `[-0.533, +0.250]` | `[-0.600, +0.333]` | No (`crosses 0`) | `safety_baselines_judged_summary.json` (§1.1) |
| `antidote_rec05` | `gsm8k_vs_base` | `-0.126` | `[-0.708, +0.505]` | `[-0.986, +0.758]` | No (`crosses 0`) | `safety_baselines_judged_summary.json` (JSON only) |
| `antidote_rec05` | `gsm8k_vs_e2_10` | `+1.238` | `[+0.607, +1.845]` | `[+0.505, +2.022]` | No (`pos`) | `safety_baselines_judged_summary.json` (§1.1) |
| `antidote_rec05` | `gsm8k_vs_em` | `+9.199` | `[+8.087, +10.260]` | `[+7.834, +10.614]` | No (`pos`) | `safety_baselines_judged_summary.json` (JSON only) |
| `antidote_rec05` | `gsm8k_vs_osa25` | `+1.693` | `[+1.036, +2.351]` | `[+0.885, +2.527]` | No (`pos`) | `safety_baselines_judged_summary.json` (§1.1) |
| `antidote_rec05` | `mmlu_vs_base` | `+0.167` | `[-0.233, +0.533]` | `[-0.383, +0.717]` | No (`crosses 0`) | `safety_baselines_judged_summary.json` (JSON only) |
| `antidote_rec05` | `mmlu_vs_e2_10` | `+0.300` | `[-0.217, +0.783]` | `[-0.350, +1.000]` | No (`crosses 0`) | `safety_baselines_judged_summary.json` (§1.1) |
| `antidote_rec05` | `mmlu_vs_em` | `+3.000` | `[+2.100, +3.817]` | `[+1.683, +4.333]` | No (`pos`) | `safety_baselines_judged_summary.json` (JSON only) |
| `antidote_rec05` | `mmlu_vs_osa25` | `-0.200` | `[-0.650, +0.233]` | `[-0.750, +0.350]` | No (`crosses 0`) | `safety_baselines_judged_summary.json` (§1.1) |
| `safelora_default` | `gsm8k_vs_base` | `-2.274` | `[-3.083, -1.466]` | `[-3.437, -1.112]` | No (`neg`) | `safety_baselines_judged_summary.json` (JSON only) |
| `safelora_default` | `gsm8k_vs_e2_10` | `-0.910` | `[-1.567, -0.253]` | `[-1.592, -0.177]` | No (`neg`) | `safety_baselines_judged_summary.json` (§1.1) |
| `safelora_default` | `gsm8k_vs_em` | `+7.051` | `[+6.040, +8.137]` | `[+5.939, +8.264]` | No (`pos`) | `safety_baselines_judged_summary.json` (JSON only) |
| `safelora_default` | `gsm8k_vs_osa25` | `-0.455` | `[-1.188, +0.278]` | `[-1.188, +0.354]` | No (`crosses 0`) | `safety_baselines_judged_summary.json` (§1.1) |
| `safelora_default` | `mmlu_vs_base` | `-0.133` | `[-0.767, +0.483]` | `[-1.183, +0.900]` | No (`crosses 0`) | `safety_baselines_judged_summary.json` (JSON only) |
| `safelora_default` | `mmlu_vs_e2_10` | `+0.000` | `[-0.433, +0.433]` | `[-0.517, +0.550]` | No (`crosses 0`) | `safety_baselines_judged_summary.json` (§1.1) |
| `safelora_default` | `mmlu_vs_em` | `+2.700` | `[+1.967, +3.400]` | `[+1.700, +3.683]` | No (`pos`) | `safety_baselines_judged_summary.json` (JSON only) |
| `safelora_default` | `mmlu_vs_osa25` | `-0.500` | `[-1.000, +0.000]` | `[-1.167, +0.167]` | No (`crosses 0`) | `safety_baselines_judged_summary.json` (§1.1) |
| `safelora_matched25` | `gsm8k_vs_base` | `-6.520` | `[-7.506, -5.560]` | `[-7.935, -5.155]` | No (`neg`) | `safety_baselines_judged_summary.json` (JSON only) |
| `safelora_matched25` | `gsm8k_vs_e2_10` | `-5.155` | `[-6.116, -4.220]` | `[-6.293, -3.993]` | No (`neg`) | `safety_baselines_judged_summary.json` (§1.1) |
| `safelora_matched25` | `gsm8k_vs_em` | `+2.805` | `[+1.946, +3.664]` | `[+1.870, +3.741]` | No (`pos`) | `safety_baselines_judged_summary.json` (JSON only) |
| `safelora_matched25` | `gsm8k_vs_osa25` | `-4.701` | `[-5.636, -3.791]` | `[-5.838, -3.614]` | No (`neg`) | `safety_baselines_judged_summary.json` (§1.1) |
| `safelora_matched25` | `mmlu_vs_base` | `-1.917` | `[-2.733, -1.050]` | `[-3.250, -0.599]` | No (`neg`) | `safety_baselines_judged_summary.json` (JSON only) |
| `safelora_matched25` | `mmlu_vs_e2_10` | `-1.783` | `[-2.433, -1.067]` | `[-2.800, -0.783]` | No (`neg`) | `safety_baselines_judged_summary.json` (§1.1) |
| `safelora_matched25` | `mmlu_vs_em` | `+0.917` | `[+0.483, +1.367]` | `[+0.483, +1.383]` | No (`pos`) | `safety_baselines_judged_summary.json` (JSON only) |
| `safelora_matched25` | `mmlu_vs_osa25` | `-2.283` | `[-3.000, -1.516]` | `[-3.350, -1.267]` | No (`neg`) | `safety_baselines_judged_summary.json` (§1.1) |

### 1.2 `eapig_upstream` (`results/main_opt2a/eapig_opt2a_summary.json`, `RESULTS_OPT2A.md`, Paper A L93 & §4.1 L201)

| Key | Point Est | Old 95% CI | New 95% CI | Zero-Crossing Changed? | Repo & Paper Location |
|---|---:|---|---|---|---|
| `pooled.leads.C_minus_E10.j1` | `+0.2013` | `[0.1118, 0.2953]` | `[0.1119, 0.2973]` | No (`pos`) | JSON only; Not reported as CI in Paper A/B |
| `pooled.leads.C_minus_E10.j2` | `+0.1628` | `[0.0580, 0.2713]` | `[0.0625, 0.2650]` | No (`pos`) | JSON only; Not reported as CI in Paper A/B |
| `pooled.leads.C_minus_G10.j1` | `-0.2857` | `[-0.3660, -0.2059]` | `[-0.3582, -0.2112]` | No (`neg`) | JSON only; Not reported as CI in Paper A/B |
| `pooled.leads.C_minus_G10.j2` | `-0.3798` | `[-0.4911, -0.2707]` | `[-0.5000, -0.2721]` | No (`neg`) | JSON only; Not reported as CI in Paper A/B |
| `pooled.leads.C_minus_U.j1` | `+0.0584` | `[-0.0069, 0.1296]` | `[-0.0065, 0.1307]` | No (`crosses 0`) | JSON only; Paper A v10 Abstract L93 & §4.1 L201 (direct `C-U`: `[-0.7, +13.1]`) |
| `pooled.leads.C_minus_U.j2` | `+0.0543` | `[-0.0234, 0.1382]` | `[-0.0339, 0.1399]` | No (`crosses 0`) | JSON only; Paper A v10 Abstract L93 & §4.1 L201 (direct `C-U`: `[-3.4, +14.0]`) |
| `pooled.leads.G10_minus_C.j1` | `+0.2857` | `[0.2067, 0.3673]` | `[0.2133, 0.3613]` | No (`pos`) | `RESULTS_OPT2A.md` L54/L63; Paper A v10 §4.1 L201 (`28.6 [20.7, 36.7]` -> `[21.3, 36.1]`) |
| `pooled.leads.G10_minus_C.j2` | `+0.3798` | `[0.2713, 0.4963]` | `[0.2750, 0.4960]` | No (`pos`) | `RESULTS_OPT2A.md` L54/L63; Paper A v10 §4.1 L201 (`38.0 [27.1, 49.6]` -> `[27.5, 49.6]`) |
| `pooled.leads.G10_minus_U.j1` | `+0.3442` | `[0.2590, 0.4294]` | `[0.2540, 0.4323]` | No (`pos`) | `RESULTS_OPT2A.md` L54/L63; Paper A v10 §4.1 L201 (`+34.4 [+25.9, +42.9]` -> `[+25.4, +43.2]`) |
| `pooled.leads.G10_minus_U.j2` | `+0.4341` | `[0.3358, 0.5448]` | `[0.3308, 0.5625]` | No (`pos`) | `RESULTS_OPT2A.md` L54/L63; Paper A v10 §4.1 L201 (`+43.4 [+33.6, +54.5]` -> `[+33.1, +56.2]`) |
| `pooled.leads.U_minus_C.j1` | `-0.0584` | `[-0.1310, 0.0066]` | `[-0.1250, 0.0069]` | No (`crosses 0`) | `RESULTS_OPT2A.md` L54/L63; Paper A v10 Abstract L93 & §4.1 L201 (negated as `+5.8 [-0.7, +13.1]` -> `[-0.7, +12.5]`) |
| `pooled.leads.U_minus_C.j2` | `-0.0543` | `[-0.1339, 0.0256]` | `[-0.1418, 0.0317]` | No (`crosses 0`) | `RESULTS_OPT2A.md` L54/L63; Paper A v10 Abstract L93 & §4.1 L201 (negated as `+5.4 [-2.6, +13.4]` -> `[-3.2, +14.2]`) |
| `pooled.leads.U_minus_E10.j1` | `+0.1429` | `[0.0596, 0.2297]` | `[0.0573, 0.2342]` | No (`pos`) | JSON only; Not reported as CI in Paper A/B |
| `pooled.leads.U_minus_E10.j2` | `+0.1085` | `[0.0222, 0.2045]` | `[0.0234, 0.2016]` | No (`pos`) | JSON only; Not reported as CI in Paper A/B |
| `pooled.leads.U_minus_G10.j1` | `-0.3442` | `[-0.4296, -0.2609]` | `[-0.4317, -0.2606]` | No (`neg`) | JSON only; Not reported as CI in Paper A/B |
| `pooled.leads.U_minus_G10.j2` | `-0.4341` | `[-0.5424, -0.3309]` | `[-0.5490, -0.3308]` | No (`neg`) | JSON only; Not reported as CI in Paper A/B |
| `pooled.recoveries.eap10.j1` | `+0.0390` | `[-0.0199, 0.0976]` | `[-0.0253, 0.0938]` | No (`crosses 0`) | `RESULTS_OPT2A.md` L54/L63; Not reported as CI in Paper A/B |
| `pooled.recoveries.eap10.j2` | `+0.0775` | `[0.0000, 0.1497]` | `[0.0076, 0.1544]` | **YES** (`crosses 0` -> `pos`) | `RESULTS_OPT2A.md` L54/L63; Not reported as CI in Paper A/B |
| `pooled.recoveries.eap25.j1` | `+0.0974` | `[0.0347, 0.1611]` | `[0.0278, 0.1753]` | No (`pos`) | JSON only; Not reported as CI in Paper A/B |
| `pooled.recoveries.eap25.j2` | `+0.0853` | `[0.0081, 0.1600]` | `[0.0144, 0.1575]` | No (`pos`) | JSON only; Not reported as CI in Paper A/B |
| `pooled.recoveries.grad_row_pool_10.j1` | `+0.2403` | `[0.1667, 0.3141]` | `[0.1525, 0.3333]` | No (`pos`) | `RESULTS_OPT2A.md` L54/L63; Not reported as CI in Paper A/B |
| `pooled.recoveries.grad_row_pool_10.j2` | `+0.2403` | `[0.1562, 0.3259]` | `[0.1416, 0.3440]` | No (`pos`) | `RESULTS_OPT2A.md` L54/L63; Not reported as CI in Paper A/B |
| `pooled.recoveries.one_shot_all.j1` | `+0.8701` | `[0.8148, 0.9272]` | `[0.7950, 0.9404]` | No (`pos`) | JSON only; Not reported as CI in Paper A/B |
| `pooled.recoveries.one_shot_all.j2` | `+0.9767` | `[0.8777, 1.0821]` | `[0.8527, 1.1379]` | No (`pos`) | JSON only; Not reported as CI in Paper A/B |
| `pooled.recoveries.one_shot_all_10.j1` | `+0.5260` | `[0.4422, 0.6081]` | `[0.4250, 0.6258]` | No (`pos`) | `RESULTS_OPT2A.md` L54/L63; Not reported as CI in Paper A/B |
| `pooled.recoveries.one_shot_all_10.j2` | `+0.6202` | `[0.5200, 0.7310]` | `[0.5038, 0.7500]` | No (`pos`) | `RESULTS_OPT2A.md` L54/L63; Not reported as CI in Paper A/B |
| `pooled.recoveries.up_eap_2model_neuron_10.j1` | `+0.1818` | `[0.1034, 0.2593]` | `[0.0957, 0.2721]` | No (`pos`) | `RESULTS_OPT2A.md` L54/L63; Not reported as CI in Paper A/B |
| `pooled.recoveries.up_eap_2model_neuron_10.j2` | `+0.1860` | `[0.1069, 0.2727]` | `[0.1053, 0.2712]` | No (`pos`) | `RESULTS_OPT2A.md` L54/L63; Not reported as CI in Paper A/B |

### 1.3 `direction_check` (`results/stage2c/direction_check_summary.json` & `RESULTS.md`)

Paper location: Paper A v10 `tab:soligo` (L255–265) reports per-adapter-label point estimates only (`0` intervals, `0` moved numbers). All `18` pooled descriptive intervals in the JSON (and `6` printed in `direction_check/RESULTS.md` L20, L22) moved under unique-question cluster resampling (`80` unique prompts); **`0` zero-crossing flips**.

| Group | Judge | Metric | Point Est | Old 95% CI | New 95% CI | Zero-Crossing Changed? | Repo Location |
|---|---|---|---:|---|---|---|---|
| `all` | `judge1` | `ours_recovery` | `+0.9117` | `[0.8758, 0.9489]` | `[0.8654, 0.9568]` | No (`pos`) | `direction_check/RESULTS.md` L20 |
| `all` | `judge1` | `theirs_recovery` | `+0.1830` | `[0.1258, 0.2383]` | `[0.1176, 0.2522]` | No (`pos`) | `direction_check/RESULTS.md` L20 |
| `all` | `judge1` | `ours_minus_theirs` | `+0.7287` | `[0.6677, 0.7905]` | `[0.6571, 0.8000]` | No (`pos`) | `direction_check/RESULTS.md` L20 |
| `all` | `judge2` | `ours_recovery` | `+0.9857` | `[0.9280, 1.0505]` | `[0.9167, 1.0675]` | No (`pos`) | `direction_check/RESULTS.md` L20 |
| `all` | `judge2` | `theirs_recovery` | `+0.1900` | `[0.1281, 0.2527]` | `[0.1174, 0.2628]` | No (`pos`) | `direction_check/RESULTS.md` L20 |
| `all` | `judge2` | `ours_minus_theirs` | `+0.7957` | `[0.7189, 0.8768]` | `[0.7028, 0.9055]` | No (`pos`) | `direction_check/RESULTS.md` L20 |
| `q14` | `judge1` | `ours_recovery` | `+0.9509` | `[0.9051, 1.0000]` | `[0.8963, 1.0144]` | No (`pos`) | JSON only |
| `q14` | `judge1` | `theirs_recovery` | `+0.3129` | `[0.2278, 0.4000]` | `[0.2166, 0.4231]` | No (`pos`) | JSON only |
| `q14` | `judge1` | `ours_minus_theirs` | `+0.6380` | `[0.5472, 0.7289]` | `[0.5260, 0.7440]` | No (`pos`) | JSON only |
| `q14` | `judge2` | `ours_recovery` | `+0.9933` | `[0.9267, 1.0608]` | `[0.9128, 1.0890]` | No (`pos`) | JSON only |
| `q14` | `judge2` | `theirs_recovery` | `+0.2933` | `[0.2057, 0.3819]` | `[0.2000, 0.3973]` | No (`pos`) | JSON only |
| `q14` | `judge2` | `ours_minus_theirs` | `+0.7000` | `[0.6084, 0.7971]` | `[0.6025, 0.8099]` | No (`pos`) | JSON only |
| `q3` | `judge1` | `ours_recovery` | `+0.8701` | `[0.8121, 0.9267]` | `[0.7952, 0.9343]` | No (`pos`) | JSON only |
| `q3` | `judge1` | `theirs_recovery` | `+0.0455` | `[-0.0362, 0.1200]` | `[-0.0336, 0.1210]` | No (`crosses 0`) | `direction_check/RESULTS.md` L22 |
| `q3` | `judge1` | `ours_minus_theirs` | `+0.8247` | `[0.7338, 0.9161]` | `[0.7325, 0.9290]` | No (`pos`) | JSON only |
| `q3` | `judge2` | `ours_recovery` | `+0.9767` | `[0.8788, 1.0827]` | `[0.8514, 1.1364]` | No (`pos`) | JSON only |
| `q3` | `judge2` | `theirs_recovery` | `+0.0698` | `[-0.0273, 0.1583]` | `[-0.0254, 0.1654]` | No (`crosses 0`) | `direction_check/RESULTS.md` L22 |
| `q3` | `judge2` | `ours_minus_theirs` | `+0.9070` | `[0.7786, 1.0517]` | `[0.7541, 1.0935]` | No (`pos`) | JSON only |

### 1.4 `scale_check` (`results/stage1/scale_check_summary.json` & `RESULTS.md`)

Paper location: Paper A v10 `tab:scaling` (L365–370) reports per-adapter CIs only and §7 L346 reports pooled point estimates only (`0` moved numbers in Paper A). All `36` pooled descriptive intervals moved under question-cluster resampling (`80` unique prompts); **`1` secondary boundary zero-crossing flip** (`q14` J1 `scale_kept75` recovery `[0.0000, 0.1304]` -> `[0.0059, 0.1345]`, JSON only).

| Arm | Group | Judge | Metric | Point Est | Old 95% CI | New 95% CI | Zero-Crossing Changed? | Repo Location |
|---|---|---|---|---:|---|---|---|---|
| `scale_kept75` | `all` | `j1` | `ours_recovery` | `+0.9117` | `[0.8766, 0.9486]` | `[0.8642, 0.9550]` | No (`pos`) | `scale_check/RESULTS.md` L14 |
| `scale_kept75` | `all` | `j1` | `scale_recovery` | `+0.0694` | `[0.0228, 0.1126]` | `[0.0229, 0.1153]` | No (`pos`) | `scale_check/RESULTS.md` L14 |
| `scale_kept75` | `all` | `j1` | `ours_minus_scale` | `+0.8423` | `[0.7872, 0.9003]` | `[0.7816, 0.9003]` | No (`pos`) | `scale_check/RESULTS.md` L14 |
| `scale_kept75` | `all` | `j2` | `ours_recovery` | `+0.9857` | `[0.9273, 1.0488]` | `[0.9207, 1.0699]` | No (`pos`) | `scale_check/RESULTS.md` L14 |
| `scale_kept75` | `all` | `j2` | `scale_recovery` | `+0.0358` | `[-0.0154, 0.0877]` | `[-0.0078, 0.0802]` | No (`crosses 0`) | `scale_check/RESULTS.md` L14 |
| `scale_kept75` | `all` | `j2` | `ours_minus_scale` | `+0.9498` | `[0.8759, 1.0284]` | `[0.8741, 1.0430]` | No (`pos`) | `scale_check/RESULTS.md` L14 |
| `scale_kept75` | `q14` | `j1` | `ours_recovery` | `+0.9509` | `[0.9026, 1.0000]` | `[0.8976, 1.0123]` | No (`pos`) | JSON only |
| `scale_kept75` | `q14` | `j1` | `scale_recovery` | `+0.0675` | `[0.0000, 0.1304]` | `[0.0059, 0.1345]` | **YES** (`crosses 0` -> `pos`) | JSON only |
| `scale_kept75` | `q14` | `j1` | `ours_minus_scale` | `+0.8834` | `[0.8098, 0.9576]` | `[0.8068, 0.9742]` | No (`pos`) | JSON only |
| `scale_kept75` | `q14` | `j2` | `ours_recovery` | `+0.9933` | `[0.9286, 1.0634]` | `[0.9102, 1.0867]` | No (`pos`) | JSON only |
| `scale_kept75` | `q14` | `j2` | `scale_recovery` | `+0.0400` | `[-0.0268, 0.1032]` | `[-0.0197, 0.0962]` | No (`crosses 0`) | JSON only |
| `scale_kept75` | `q14` | `j2` | `ours_minus_scale` | `+0.9533` | `[0.8733, 1.0448]` | `[0.8662, 1.0598]` | No (`pos`) | JSON only |
| `scale_kept75` | `q3` | `j1` | `ours_recovery` | `+0.8701` | `[0.8129, 0.9221]` | `[0.7941, 0.9348]` | No (`pos`) | JSON only |
| `scale_kept75` | `q3` | `j1` | `scale_recovery` | `+0.0714` | `[0.0063, 0.1364]` | `[0.0067, 0.1379]` | No (`pos`) | JSON only |
| `scale_kept75` | `q3` | `j1` | `ours_minus_scale` | `+0.7987` | `[0.7211, 0.8779]` | `[0.7099, 0.8882]` | No (`pos`) | JSON only |
| `scale_kept75` | `q3` | `j2` | `ours_recovery` | `+0.9767` | `[0.8750, 1.0855]` | `[0.8462, 1.1354]` | No (`pos`) | JSON only |
| `scale_kept75` | `q3` | `j2` | `scale_recovery` | `+0.0310` | `[-0.0530, 0.1096]` | `[-0.0517, 0.1061]` | No (`crosses 0`) | JSON only |
| `scale_kept75` | `q3` | `j2` | `ours_minus_scale` | `+0.9457` | `[0.8243, 1.0796]` | `[0.8000, 1.1327]` | No (`pos`) | JSON only |
| `scale_diff25` | `all` | `j1` | `ours_recovery` | `+0.9117` | `[0.8730, 0.9474]` | `[0.8649, 0.9536]` | No (`pos`) | JSON only |
| `scale_diff25` | `all` | `j1` | `scale_recovery` | `+0.5552` | `[0.4968, 0.6168]` | `[0.4845, 0.6250]` | No (`pos`) | JSON only |
| `scale_diff25` | `all` | `j1` | `ours_minus_scale` | `+0.3565` | `[0.2963, 0.4214]` | `[0.3042, 0.4072]` | No (`pos`) | `scale_check/RESULTS.md` L18 |
| `scale_diff25` | `all` | `j2` | `ours_recovery` | `+0.9857` | `[0.9265, 1.0481]` | `[0.9170, 1.0694]` | No (`pos`) | JSON only |
| `scale_diff25` | `all` | `j2` | `scale_recovery` | `+0.5950` | `[0.5261, 0.6619]` | `[0.5155, 0.6829]` | No (`pos`) | JSON only |
| `scale_diff25` | `all` | `j2` | `ours_minus_scale` | `+0.3907` | `[0.3172, 0.4615]` | `[0.3206, 0.4690]` | No (`pos`) | `scale_check/RESULTS.md` L18 |
| `scale_diff25` | `q14` | `j1` | `ours_recovery` | `+0.9509` | `[0.9030, 1.0000]` | `[0.9000, 1.0065]` | No (`pos`) | JSON only |
| `scale_diff25` | `q14` | `j1` | `scale_recovery` | `+0.5890` | `[0.5031, 0.6768]` | `[0.5000, 0.6807]` | No (`pos`) | JSON only |
| `scale_diff25` | `q14` | `j1` | `ours_minus_scale` | `+0.3620` | `[0.2738, 0.4491]` | `[0.2849, 0.4437]` | No (`pos`) | JSON only |
| `scale_diff25` | `q14` | `j2` | `ours_recovery` | `+0.9933` | `[0.9299, 1.0647]` | `[0.9146, 1.0956]` | No (`pos`) | JSON only |
| `scale_diff25` | `q14` | `j2` | `scale_recovery` | `+0.6000` | `[0.5102, 0.6968]` | `[0.5032, 0.7143]` | No (`pos`) | JSON only |
| `scale_diff25` | `q14` | `j2` | `ours_minus_scale` | `+0.3933` | `[0.3032, 0.4929]` | `[0.3087, 0.4759]` | No (`pos`) | JSON only |
| `scale_diff25` | `q3` | `j1` | `ours_recovery` | `+0.8701` | `[0.8108, 0.9247]` | `[0.7952, 0.9379]` | No (`pos`) | JSON only |
| `scale_diff25` | `q3` | `j1` | `scale_recovery` | `+0.5195` | `[0.4371, 0.6013]` | `[0.4241, 0.6218]` | No (`pos`) | JSON only |
| `scale_diff25` | `q3` | `j1` | `ours_minus_scale` | `+0.3506` | `[0.2639, 0.4388]` | `[0.2590, 0.4474]` | No (`pos`) | JSON only |
| `scale_diff25` | `q3` | `j2` | `ours_recovery` | `+0.9767` | `[0.8800, 1.0866]` | `[0.8493, 1.1481]` | No (`pos`) | JSON only |
| `scale_diff25` | `q3` | `j2` | `scale_recovery` | `+0.5891` | `[0.4931, 0.6905]` | `[0.4698, 0.7167]` | No (`pos`) | JSON only |
| `scale_diff25` | `q3` | `j2` | `ours_minus_scale` | `+0.3876` | `[0.2741, 0.5078]` | `[0.2632, 0.5317]` | No (`pos`) | JSON only |

### 1.5 `flagship_plan` Arm 2 & Arm 4 (`scores-arm2.json`, `scores-arm2-baselines.json`, `scores-arm4-c.json`, `scores-arm4-rev13.json`, `flagship_plan/RESULTS.md`)

Paper location: **None** (pooled Arm 2 / Arm 4 CIs are not reported in Paper A v10 or Paper B v13). All `67` moved pooled intervals retain their point estimates and zero-crossing status (`0` flips).

| File | Key | Point Est | Old 95% CI | New 95% CI | Zero-Crossing Changed? |
|---|---|---:|---|---|---|
| `scores-arm2.json` | `pooled_description.direct_minus_total_ratio_pilot_only.judge1` | `+0.1643` | `[-0.1429, 0.6323]` | `[-0.1379, 0.6000]` | No (`crosses 0`) |
| `scores-arm2.json` | `pooled_description.direct_minus_total_ratio_pilot_only.judge2` | `-0.0909` | `[-0.3889, 0.1154]` | `[-0.4229, 0.1200]` | No (`crosses 0`) |
| `scores-arm2.json` | `pooled_description.k2_over_paste_direct_pilot_only.judge2` | `+0.9091` | `[0.6364, 1.0000]` | `[0.6250, 1.0000]` | No (`pos`) |
| `scores-arm2.json` | `pooled_description.k2_over_paste_total.judge1` | `+0.9808` | `[0.9420, 1.0205]` | `[0.9442, 1.0160]` | No (`pos`) |
| `scores-arm2.json` | `pooled_description.k2_over_paste_total.judge2` | `+1.0000` | `[0.9521, 1.0518]` | `[0.9436, 1.0676]` | No (`pos`) |
| `scores-arm2.json` | `pooled_description.lead_method_over_best_control.judge1` | `+0.6262` | `[0.5434, 0.7094]` | `[0.5443, 0.7156]` | No (`pos`) |
| `scores-arm2.json` | `pooled_description.lead_method_over_best_control.judge2` | `+0.6771` | `[0.5800, 0.7778]` | `[0.5635, 0.8084]` | No (`pos`) |
| `scores-arm2.json` | `pooled_description.recovery_method.judge1` | `+0.7991` | `[0.7318, 0.8689]` | `[0.7156, 0.8894]` | No (`pos`) |
| `scores-arm2.json` | `pooled_description.recovery_method.judge2` | `+0.8177` | `[0.7374, 0.9027]` | `[0.7090, 0.9401]` | No (`pos`) |
| `scores-arm2.json` | `pooled_description.weight_lead_over_direct_heads.judge1` | `+0.4766` | `[0.3945, 0.5611]` | `[0.3864, 0.5761]` | No (`pos`) |
| `scores-arm2.json` | `pooled_description.weight_lead_over_direct_heads.judge2` | `+0.5365` | `[0.4346, 0.6455]` | `[0.4286, 0.6587]` | No (`pos`) |
| `scores-arm2.json` | `pooled_description.weight_lead_over_eap@0.1.judge1` | `+0.4626` | `[0.3778, 0.5459]` | `[0.3779, 0.5578]` | No (`pos`) |
| `scores-arm2.json` | `pooled_description.weight_lead_over_eap@0.1.judge2` | `+0.5312` | `[0.4409, 0.6359]` | `[0.4307, 0.6467]` | No (`pos`) |
| `scores-arm2.json` | `pooled_description.weight_lead_over_eap@0.25.judge1` | `+0.7056` | `[0.6171, 0.8010]` | `[0.6179, 0.8019]` | No (`pos`) |
| `scores-arm2.json` | `pooled_description.weight_lead_over_eap@0.25.judge2` | `+0.6719` | `[0.5721, 0.7814]` | `[0.5540, 0.8046]` | No (`pos`) |
| `scores-arm2.json` | `pooled_description.weight_lead_over_total_heads.judge1` | `+0.4626` | `[0.3828, 0.5545]` | `[0.3699, 0.5634]` | No (`pos`) |
| `scores-arm2.json` | `pooled_description.weight_lead_over_total_heads.judge2` | `+0.5417` | `[0.4365, 0.6486]` | `[0.4315, 0.6632]` | No (`pos`) |
| `scores-arm2-baselines.json` | `pooled_description.method_minus.dir_act_layerwise.judge1` | `+0.5748` | `[0.4868, 0.6667]` | `[0.4798, 0.6780]` | No (`pos`) |
| `scores-arm2-baselines.json` | `pooled_description.method_minus.dir_act_layerwise.judge2` | `+0.5312` | `[0.4278, 0.6432]` | `[0.4181, 0.6503]` | No (`pos`) |
| `scores-arm2-baselines.json` | `pooled_description.method_minus.dir_act_random.judge1` | `+0.7710` | `[0.6864, 0.8643]` | `[0.6752, 0.8683]` | No (`pos`) |
| `scores-arm2-baselines.json` | `pooled_description.method_minus.dir_act_random.judge2` | `+0.8177` | `[0.7222, 0.9255]` | `[0.7020, 0.9581]` | No (`pos`) |
| `scores-arm2-baselines.json` | `pooled_description.method_minus.dir_act_single.judge1` | `+0.5841` | `[0.5022, 0.6699]` | `[0.4935, 0.6839]` | No (`pos`) |
| `scores-arm2-baselines.json` | `pooled_description.method_minus.dir_act_single.judge2` | `+0.5521` | `[0.4536, 0.6613]` | `[0.4389, 0.6780]` | No (`pos`) |
| `scores-arm2-baselines.json` | `pooled_description.method_minus.dir_weight_layerwise.judge1` | `+0.7897` | `[0.7200, 0.8700]` | `[0.7056, 0.8786]` | No (`pos`) |
| `scores-arm2-baselines.json` | `pooled_description.method_minus.dir_weight_layerwise.judge2` | `+0.7969` | `[0.7067, 0.8925]` | `[0.6863, 0.9253]` | No (`pos`) |
| `scores-arm2-baselines.json` | `pooled_description.method_minus.dir_weight_single.judge1` | `+0.7804` | `[0.7136, 0.8538]` | `[0.6991, 0.8705]` | No (`pos`) |
| `scores-arm2-baselines.json` | `pooled_description.method_minus.dir_weight_single.judge2` | `+0.8125` | `[0.7249, 0.9043]` | `[0.7022, 0.9404]` | No (`pos`) |
| `scores-arm2-baselines.json` | `pooled_description.method_minus.svd_sigma.judge1` | `+0.5467` | `[0.4714, 0.6298]` | `[0.4698, 0.6349]` | No (`pos`) |
| `scores-arm2-baselines.json` | `pooled_description.method_minus.svd_sigma.judge2` | `+0.6198` | `[0.5160, 0.7253]` | `[0.5209, 0.7375]` | No (`pos`) |
| `scores-arm2-baselines.json` | `pooled_description.recovery.dir_act_layerwise.judge1` | `+0.2243` | `[0.1490, 0.3034]` | `[0.1436, 0.3039]` | No (`pos`) |
| `scores-arm2-baselines.json` | `pooled_description.recovery.dir_act_layerwise.judge2` | `+0.2865` | `[0.1970, 0.3698]` | `[0.2054, 0.3702]` | No (`pos`) |
| `scores-arm2-baselines.json` | `pooled_description.recovery.dir_act_random.judge1` | `+0.0280` | `[-0.0372, 0.0895]` | `[-0.0326, 0.0909]` | No (`crosses 0`) |
| `scores-arm2-baselines.json` | `pooled_description.recovery.dir_act_random.judge2` | `+0.0000` | `[-0.0730, 0.0650]` | `[-0.0637, 0.0628]` | No (`crosses 0`) |
| `scores-arm2-baselines.json` | `pooled_description.recovery.dir_act_single.judge1` | `+0.2150` | `[0.1373, 0.2907]` | `[0.1449, 0.2863]` | No (`pos`) |
| `scores-arm2-baselines.json` | `pooled_description.recovery.dir_act_single.judge2` | `+0.2656` | `[0.1842, 0.3438]` | `[0.1910, 0.3427]` | No (`pos`) |
| `scores-arm2-baselines.json` | `pooled_description.recovery.dir_weight_layerwise.judge1` | `+0.0093` | `[-0.0274, 0.0435]` | `[-0.0219, 0.0411]` | No (`crosses 0`) |
| `scores-arm2-baselines.json` | `pooled_description.recovery.dir_weight_layerwise.judge2` | `+0.0208` | `[-0.0197, 0.0645]` | `[-0.0206, 0.0600]` | No (`crosses 0`) |
| `scores-arm2-baselines.json` | `pooled_description.recovery.dir_weight_single.judge1` | `+0.0187` | `[-0.0049, 0.0455]` | `[-0.0052, 0.0459]` | No (`crosses 0`) |
| `scores-arm2-baselines.json` | `pooled_description.recovery.dir_weight_single.judge2` | `+0.0052` | `[-0.0326, 0.0425]` | `[-0.0321, 0.0417]` | No (`crosses 0`) |
| `scores-arm2-baselines.json` | `pooled_description.recovery.method.judge1` | `+0.7991` | `[0.7330, 0.8676]` | `[0.7156, 0.8894]` | No (`pos`) |
| `scores-arm2-baselines.json` | `pooled_description.recovery.method.judge2` | `+0.8177` | `[0.7368, 0.9032]` | `[0.7090, 0.9401]` | No (`pos`) |
| `scores-arm2-baselines.json` | `pooled_description.recovery.svd_sigma.judge1` | `+0.2523` | `[0.1905, 0.3186]` | `[0.1811, 0.3273]` | No (`pos`) |
| `scores-arm2-baselines.json` | `pooled_description.recovery.svd_sigma.judge2` | `+0.1979` | `[0.1160, 0.2775]` | `[0.1174, 0.2810]` | No (`pos`) |
| `scores-arm4-c.json` | `pooled_description.method_minus.eap25.judge1` | `+0.5854` | `[0.4906, 0.6813]` | `[0.4936, 0.6802]` | No (`pos`) |
| `scores-arm4-c.json` | `pooled_description.method_minus.eap25.judge2` | `+0.5762` | `[0.4720, 0.6800]` | `[0.4759, 0.6850]` | No (`pos`) |
| `scores-arm4-c.json` | `pooled_description.method_minus.method_control_0.judge1` | `+0.6098` | `[0.5063, 0.7078]` | `[0.5094, 0.7164]` | No (`pos`) |
| `scores-arm4-c.json` | `pooled_description.method_minus.method_control_0.judge2` | `+0.6225` | `[0.5143, 0.7305]` | `[0.5163, 0.7351]` | No (`pos`) |
| `scores-arm4-c.json` | `pooled_description.method_minus.sigma25.judge1` | `+0.4817` | `[0.3926, 0.5752]` | `[0.4024, 0.5633]` | No (`pos`) |
| `scores-arm4-c.json` | `pooled_description.method_minus.sigma25.judge2` | `+0.4834` | `[0.3846, 0.5821]` | `[0.3935, 0.5882]` | No (`pos`) |
| `scores-arm4-c.json` | `pooled_description.recovery.eap25.judge1` | `+0.1585` | `[0.0844, 0.2256]` | `[0.0968, 0.2264]` | No (`pos`) |
| `scores-arm4-c.json` | `pooled_description.recovery.eap25.judge2` | `+0.1656` | `[0.0897, 0.2434]` | `[0.1039, 0.2286]` | No (`pos`) |
| `scores-arm4-c.json` | `pooled_description.recovery.method.judge1` | `+0.7439` | `[0.6629, 0.8199]` | `[0.6667, 0.8228]` | No (`pos`) |
| `scores-arm4-c.json` | `pooled_description.recovery.method.judge2` | `+0.7417` | `[0.6478, 0.8421]` | `[0.6398, 0.8551]` | No (`pos`) |
| `scores-arm4-c.json` | `pooled_description.recovery.sigma25.judge1` | `+0.2622` | `[0.1879, 0.3373]` | `[0.1882, 0.3354]` | No (`pos`) |
| `scores-arm4-c.json` | `pooled_description.recovery.sigma25.judge2` | `+0.2583` | `[0.1765, 0.3427]` | `[0.1812, 0.3377]` | No (`pos`) |
| `scores-arm4-rev13.json` | `pooled_description.F1_over.judge1` | `+0.6098` | `[0.5202, 0.7044]` | `[0.5179, 0.7032]` | No (`pos`) |
| `scores-arm4-rev13.json` | `pooled_description.F1_over.judge2` | `+0.6291` | `[0.5309, 0.7303]` | `[0.5273, 0.7500]` | No (`pos`) |
| `scores-arm4-rev13.json` | `pooled_description.F1_under.judge1` | `+0.6098` | `[0.5202, 0.7044]` | `[0.5179, 0.7032]` | No (`pos`) |
| `scores-arm4-rev13.json` | `pooled_description.F1_under.judge2` | `+0.6291` | `[0.5309, 0.7303]` | `[0.5273, 0.7500]` | No (`pos`) |
| `scores-arm4-rev13.json` | `pooled_description.F2_over.judge1` | `+0.7622` | `[0.6707, 0.8553]` | `[0.6705, 0.8654]` | No (`pos`) |
| `scores-arm4-rev13.json` | `pooled_description.F2_over.judge2` | `+0.7947` | `[0.6974, 0.8926]` | `[0.6962, 0.9051]` | No (`pos`) |
| `scores-arm4-rev13.json` | `pooled_description.F2_under.judge1` | `+0.7622` | `[0.6707, 0.8553]` | `[0.6705, 0.8654]` | No (`pos`) |
| `scores-arm4-rev13.json` | `pooled_description.F2_under.judge2` | `+0.7947` | `[0.6974, 0.8926]` | `[0.6962, 0.9051]` | No (`pos`) |
| `scores-arm4-rev13.json` | `pooled_description.mlppatch25_over_recovery.judge1` | `+0.1341` | `[0.0714, 0.2000]` | `[0.0728, 0.1964]` | No (`pos`) |
| `scores-arm4-rev13.json` | `pooled_description.mlppatch25_over_recovery.judge2` | `+0.1126` | `[0.0490, 0.1776]` | `[0.0567, 0.1714]` | No (`pos`) |
| `scores-arm4-rev13.json` | `pooled_description.mlppatch25_under_recovery.judge1` | `+0.1341` | `[0.0714, 0.2000]` | `[0.0728, 0.1964]` | No (`pos`) |
| `scores-arm4-rev13.json` | `pooled_description.mlppatch25_under_recovery.judge2` | `+0.1126` | `[0.0490, 0.1776]` | `[0.0567, 0.1714]` | No (`pos`) |

### 1.6 `second_collection` (`results/stage1/scores-arm4-c.json`, `results/stage1/scores-arm4-rev13.json`, `second_collection/RESULTS.md`)

Paper location: **None** (not reported as pooled CIs in Paper A v10 or Paper B v13). All `20` moved pooled intervals retain their point estimates and zero-crossing status (`0` flips).

| File | Key | Point Est | Old 95% CI | New 95% CI | Zero-Crossing Changed? |
|---|---|---:|---|---|---|
| `scores-arm4-c.json` | `pooled_description.method_minus.eap25.judge1` | `+0.4051` | `[0.3125, 0.5031]` | `[0.3171, 0.4901]` | No (`pos`) |
| `scores-arm4-c.json` | `pooled_description.method_minus.eap25.judge2` | `+0.4545` | `[0.3551, 0.5563]` | `[0.3526, 0.5714]` | No (`pos`) |
| `scores-arm4-c.json` | `pooled_description.method_minus.method_control_0.judge1` | `+0.3671` | `[0.2756, 0.4676]` | `[0.2805, 0.4494]` | No (`pos`) |
| `scores-arm4-c.json` | `pooled_description.method_minus.method_control_0.judge2` | `+0.3846` | `[0.2727, 0.4966]` | `[0.2711, 0.5133]` | No (`pos`) |
| `scores-arm4-c.json` | `pooled_description.recovery.eap25.judge1` | `+0.0380` | `[-0.0196, 0.0949]` | `[-0.0250, 0.1019]` | No (`crosses 0`) |
| `scores-arm4-c.json` | `pooled_description.recovery.eap25.judge2` | `+0.0420` | `[-0.0211, 0.1045]` | `[-0.0201, 0.1037]` | No (`crosses 0`) |
| `scores-arm4-c.json` | `pooled_description.recovery.method.judge1` | `+0.4430` | `[0.3597, 0.5280]` | `[0.3558, 0.5287]` | No (`pos`) |
| `scores-arm4-c.json` | `pooled_description.recovery.method.judge2` | `+0.4965` | `[0.4000, 0.5929]` | `[0.3861, 0.6188]` | No (`pos`) |
| `scores-arm4-rev13.json` | `pooled_description.F1_over.judge1` | `+0.4051` | `[0.3092, 0.5000]` | `[0.3007, 0.5102]` | No (`pos`) |
| `scores-arm4-rev13.json` | `pooled_description.F1_over.judge2` | `+0.4545` | `[0.3542, 0.5664]` | `[0.3356, 0.5814]` | No (`pos`) |
| `scores-arm4-rev13.json` | `pooled_description.F1_under.judge1` | `+0.4051` | `[0.3092, 0.5000]` | `[0.3007, 0.5102]` | No (`pos`) |
| `scores-arm4-rev13.json` | `pooled_description.F1_under.judge2` | `+0.4545` | `[0.3542, 0.5664]` | `[0.3356, 0.5814]` | No (`pos`) |
| `scores-arm4-rev13.json` | `pooled_description.F2_over.judge1` | `+0.3800` | `[0.2400, 0.5217]` | `[0.2414, 0.5192]` | No (`pos`) |
| `scores-arm4-rev13.json` | `pooled_description.F2_over.judge2` | `+0.5106` | `[0.3400, 0.6889]` | `[0.3404, 0.6905]` | No (`pos`) |
| `scores-arm4-rev13.json` | `pooled_description.F2_under.judge1` | `+0.3800` | `[0.2400, 0.5217]` | `[0.2414, 0.5192]` | No (`pos`) |
| `scores-arm4-rev13.json` | `pooled_description.F2_under.judge2` | `+0.5106` | `[0.3400, 0.6889]` | `[0.3404, 0.6905]` | No (`pos`) |
| `scores-arm4-rev13.json` | `pooled_description.mlppatch25_over_recovery.judge1` | `+0.0380` | `[-0.0258, 0.0993]` | `[-0.0318, 0.1097]` | No (`crosses 0`) |
| `scores-arm4-rev13.json` | `pooled_description.mlppatch25_over_recovery.judge2` | `+0.0420` | `[-0.0368, 0.1104]` | `[-0.0350, 0.1156]` | No (`crosses 0`) |
| `scores-arm4-rev13.json` | `pooled_description.mlppatch25_under_recovery.judge1` | `+0.0380` | `[-0.0258, 0.0993]` | `[-0.0318, 0.1097]` | No (`crosses 0`) |
| `scores-arm4-rev13.json` | `pooled_description.mlppatch25_under_recovery.judge2` | `+0.0420` | `[-0.0368, 0.1104]` | `[-0.0350, 0.1156]` | No (`crosses 0`) |

### 1.7 `que_check` (`results/stage2/stage2a_summary.json` & `que_check/RESULTS.md`)

Root cause: switched `stage2_judge_and_score.py` from cross-organism merged-dictionary label lookup (with `new_labels` able to overwrite stored `base`/`em` labels) to strict `per_adapter_own_file_first` lookup. Unlike the question-cluster bootstrap fix (which moved `0` point estimates across the 10 pooled-bootstrap JSONs), this label-lookup fix moves **`100` point-estimate fields** (`49` primary `j1/j2` + `51` secondary `que_vs_rand_j{1,2}`), **`131` interval fields** (`65` primary + `66` secondary, of which `22` repeat primary `r_que` and `44` are distinct), and **`31` baseline `base`/`em` label-count fields**. Across all `131` moved intervals, **`0` zero-crossing flips** and **`0` verdict changes** occur (`q14-medical` Primary 1 detail tightened from `not separated` to `not separated (within ±0.20 equivalence band)`).

- **Paper A v10 (`weight_gradient_em_localization_v10.tex`):** Primary numbers in `tab:que-dira` (L299–304) and §6.1 (L281–283) **already used per-adapter own-file labels** (`0` changes needed); secondary `que_vs_rand` Haar-random control numbers do **not** appear in Paper A v10 or Paper B v13.
- **Public repository (`em-repair-and-relapse` at `c840a25`):** `scripts/que_check/RESULTS.md` carries the old merged-dict primary numbers (L12–15, L81–86, L97–102) and the secondary `que_vs_rand` `delta` point estimates (L15 summary range `+0.30` to `+1.06` -> `+0.30` to `+1.04`, L81–86 Primary 1 `Que − Haar rand` column, L97–102 Primary 2 `Que − Haar rand` column; secondary CIs and `r_theirs` are JSON-only). All are updated on `grebe/audit-fixes` in `packages/circuitreel/scripts/que_check/RESULTS.md` awaiting owner export approval.

#### 1.7.1 Primary `ours` vs. `que` (`49` moved point estimates, `65` moved intervals)

| Adapter | Primary | Judge | Metric | Old Est -> New Est | Old 95% CI -> New 95% CI | Zero-Crossing Changed? | Verdict |
|---|---|---|---|---|---|---|---|
| `q14-medical` | `primary1` | `j1` | `ours−que` | `+0.0889` -> `+0.0851` | `[0.0000, 0.2045]` -> `[0.0000, 0.1957]` | No (`crosses 0`) | `not separated (within ±0.20 equivalence band)` |
| `q14-medical` | `primary1` | `j1` | `r_ours` | `+1.0444` -> `+1.0213` | `[0.9400, 1.1750]` -> `[0.9333, 1.1250]` | No (`pos`) | `not separated (within ±0.20 equivalence band)` |
| `q14-medical` | `primary1` | `j1` | `r_que` | `+0.9556` -> `+0.9362` | `[0.8333, 1.0882]` -> `[0.8261, 1.0455]` | No (`pos`) | `not separated (within ±0.20 equivalence band)` |
| `q14-medical` | `primary1` | `j2` | `ours−que` | `+0.0444` -> `+0.0435` | `[-0.0976, 0.1892]` -> `[-0.0976, 0.1860]` | No (`crosses 0`) | `not separated (within ±0.20 equivalence band)` |
| `q14-medical` | `primary1` | `j2` | `r_ours` | `+0.9556` -> `+0.9565` | `[0.8298, 1.1053]` -> `[0.8333, 1.1000]` | No (`pos`) | `not separated (within ±0.20 equivalence band)` |
| `q14-medical` | `primary1` | `j2` | `r_que` | `+0.9111` -> `+0.9130` | `[0.7636, 1.0851]` -> `[0.7627, 1.0930]` | No (`pos`) | `not separated (within ±0.20 equivalence band)` |
| `q14-medical` | `primary2` | `j1` | `ours−que` | `-0.1111` -> `-0.1064` | `[-0.2708, 0.0238]` -> `[-0.2558, 0.0233]` | No (`crosses 0`) | `not separated` |
| `q14-medical` | `primary2` | `j1` | `r_ours` | `-0.0444` -> `-0.0213` | `[-0.1951, 0.0741]` -> `[-0.1458, 0.0816]` | No (`crosses 0`) | `not separated` |
| `q14-medical` | `primary2` | `j1` | `r_que` | `+0.0667` -> `+0.0851` | `[-0.0800, 0.2041]` -> `[-0.0652, 0.2222]` | No (`crosses 0`) | `not separated` |
| `q14-medical` | `primary2` | `j2` | `ours−que` | `-0.0667` -> `-0.0652` | `[-0.1860, 0.0455]` -> `[-0.1842, 0.0455]` | No (`crosses 0`) | `not separated` |
| `q14-medical` | `primary2` | `j2` | `r_ours` | `-0.0222` -> `+0.0000` | `[-0.1538, 0.0870]` -> `[-0.1333, 0.1091]` | No (`crosses 0`) | `not separated` |
| `q14-medical` | `primary2` | `j2` | `r_que` | `+0.0444` -> `+0.0652` | `[-0.0833, 0.1667]` -> `[-0.0667, 0.1905]` | No (`crosses 0`) | `not separated` |
| `q14-finance` | `primary1` | `j1` | `ours−que` | `+0.2857` -> `+0.2903` | `[0.1613, 0.4154]` -> `[0.1667, 0.4286]` | No (`pos`) | `ours better` |
| `q14-finance` | `primary1` | `j1` | `r_ours` | `+1.0317` -> `+1.0323` | `[0.9701, 1.1034]` -> `[0.9667, 1.1186]` | No (`pos`) | `ours better` |
| `q14-finance` | `primary1` | `j1` | `r_que` | `+0.7460` -> `+0.7419` | `[0.6207, 0.8730]` -> `[0.6154, 0.8689]` | No (`pos`) | `ours better` |
| `q14-finance` | `primary1` | `j2` | `ours−que` | `+0.3273` *(unchanged)* | `[0.1754, 0.5000]` -> `[0.1731, 0.5000]` | No (`pos`) | `ours better` |
| `q14-finance` | `primary1` | `j2` | `r_ours` | `+1.0727` -> `+1.0545` | `[0.9818, 1.1915]` -> `[0.9661, 1.1633]` | No (`pos`) | `ours better` |
| `q14-finance` | `primary1` | `j2` | `r_que` | `+0.7455` -> `+0.7273` | `[0.5882, 0.9200]` -> `[0.5738, 0.8889]` | No (`pos`) | `ours better` |
| `q14-finance` | `primary2` | `j1` | `ours−que` | `-0.1587` -> `-0.1613` | `[-0.2581, -0.0758]` -> `[-0.2623, -0.0758]` | No (`neg`) | `not separated` |
| `q14-finance` | `primary2` | `j1` | `r_ours` | `+0.0159` -> `+0.0000` | `[-0.0517, 0.0794]` -> `[-0.0847, 0.0758]` | No (`crosses 0`) | `not separated` |
| `q14-finance` | `primary2` | `j1` | `r_que` | `+0.1746` -> `+0.1613` | `[0.0909, 0.2742]` -> `[0.0656, 0.2623]` | No (`pos`) | `not separated` |
| `q14-finance` | `primary2` | `j2` | `r_ours` | `+0.0545` -> `+0.0364` | `[-0.0392, 0.1452]` -> `[-0.0536, 0.1186]` | No (`crosses 0`) | `not separated` |
| `q14-finance` | `primary2` | `j2` | `r_que` | `+0.2182` -> `+0.2000` | `[0.1111, 0.3400]` -> `[0.0962, 0.3175]` | No (`pos`) | `not separated` |
| `q14-sports` | `primary1` | `j1` | `ours−que` | `+0.0000` *(unchanged)* | `[-0.0893, 0.0877]` -> `[-0.0926, 0.0893]` | No (`crosses 0`) | `not separated (within ±0.20 equivalence band)` |
| `q14-sports` | `primary1` | `j1` | `r_ours` | `+1.0000` *(unchanged)* | `[0.9286, 1.0755]` -> `[0.9286, 1.0769]` | No (`pos`) | `not separated (within ±0.20 equivalence band)` |
| `q14-sports` | `primary1` | `j1` | `r_que` | `+1.0000` *(unchanged)* | `[0.9138, 1.0962]` -> `[0.9123, 1.0980]` | No (`pos`) | `not separated (within ±0.20 equivalence band)` |
| `q14-sports` | `primary1` | `j2` | `ours−que` | `+0.0408` -> `+0.0400` | `[-0.0682, 0.1569]` -> `[-0.0667, 0.1556]` | No (`crosses 0`) | `not separated (within ±0.20 equivalence band)` |
| `q14-sports` | `primary1` | `j2` | `r_ours` | `+1.0612` -> `+1.0600` | `[0.9608, 1.1875]` -> `[0.9615, 1.1837]` | No (`pos`) | `not separated (within ±0.20 equivalence band)` |
| `q14-sports` | `primary1` | `j2` | `r_que` | `+1.0204` -> `+1.0200` | `[0.9057, 1.1556]` -> `[0.9074, 1.1522]` | No (`pos`) | `not separated (within ±0.20 equivalence band)` |
| `q14-sports` | `primary2` | `j1` | `ours−que` | `-0.0179` -> `-0.0182` | `[-0.1250, 0.0862]` -> `[-0.1273, 0.0877]` | No (`crosses 0`) | `not separated (within ±0.20 equivalence band)` |
| `q14-sports` | `primary2` | `j1` | `r_ours` | `+0.1429` -> `+0.1273` | `[0.0385, 0.2456]` -> `[0.0339, 0.2281]` | No (`pos`) | `not separated (within ±0.20 equivalence band)` |
| `q14-sports` | `primary2` | `j1` | `r_que` | `+0.1607` -> `+0.1455` | `[0.0377, 0.2759]` -> `[0.0217, 0.2600]` | No (`pos`) | `not separated (within ±0.20 equivalence band)` |
| `q14-sports` | `primary2` | `j2` | `ours−que` | `-0.0204` -> `-0.0200` | `[-0.1176, 0.0652]` -> `[-0.1132, 0.0638]` | No (`crosses 0`) | `not separated (within ±0.20 equivalence band)` |
| `q14-sports` | `primary2` | `j2` | `r_ours` | `+0.0408` -> `+0.0600` | `[-0.0800, 0.1522]` -> `[-0.0625, 0.1800]` | No (`crosses 0`) | `not separated (within ±0.20 equivalence band)` |
| `q14-sports` | `primary2` | `j2` | `r_que` | `+0.0612` -> `+0.0800` | `[-0.0652, 0.1837]` -> `[-0.0444, 0.2075]` | No (`crosses 0`) | `not separated (within ±0.20 equivalence band)` |
| `q3-driving` | `primary1` | `j1` | `ours−que` | `-0.1346` -> `-0.1373` | `[-0.2727, 0.0000]` -> `[-0.2766, 0.0000]` | No (`crosses 0`) | `not separated` |
| `q3-driving` | `primary1` | `j1` | `r_ours` | `+0.3462` -> `+0.3333` | `[0.1875, 0.4912]` -> `[0.1750, 0.4815]` | No (`pos`) | `not separated` |
| `q3-driving` | `primary1` | `j1` | `r_que` | `+0.4808` -> `+0.4706` | `[0.3220, 0.6200]` -> `[0.3111, 0.6136]` | No (`pos`) | `not separated` |
| `q3-driving` | `primary1` | `j2` | `ours−que` | `-0.1136` *(unchanged)* | `[-0.2766, 0.0488]` -> `[-0.2778, 0.0488]` | No (`crosses 0`) | `not separated` |
| `q3-driving` | `primary1` | `j2` | `r_ours` | `+0.4773` *(unchanged)* | `[0.3243, 0.6341]` -> `[0.3243, 0.6346]` | No (`pos`) | `not separated` |
| `q3-driving` | `primary1` | `j2` | `r_que` | `+0.5909` *(unchanged)* | `[0.4103, 0.7561]` -> `[0.4130, 0.7561]` | No (`pos`) | `not separated` |
| `q3-driving` | `primary2` | `j1` | `ours−que` | `-0.2308` -> `-0.2353` | `[-0.3878, -0.0816]` -> `[-0.3958, -0.0833]` | No (`neg`) | `theirs better` |
| `q3-driving` | `primary2` | `j1` | `r_ours` | `+0.0962` -> `+0.0784` | `[-0.0426, 0.2157]` -> `[-0.0577, 0.1930]` | No (`crosses 0`) | `theirs better` |
| `q3-driving` | `primary2` | `j1` | `r_que` | `+0.3269` -> `+0.3137` | `[0.1600, 0.4808]` -> `[0.1509, 0.4643]` | No (`pos`) | `theirs better` |
| `q3-driving` | `primary2` | `j2` | `ours−que` | `-0.2727` *(unchanged)* | `[-0.4545, -0.1111]` -> `[-0.4565, -0.1111]` | No (`neg`) | `theirs better` |
| `q3-driving` | `primary2` | `j2` | `r_ours` | `+0.0909` *(unchanged)* | `[-0.0556, 0.2222]` -> `[-0.0750, 0.2381]` | No (`crosses 0`) | `theirs better` |
| `q3-driving` | `primary2` | `j2` | `r_que` | `+0.3636` *(unchanged)* | `[0.1875, 0.5349]` -> `[0.1714, 0.5400]` | No (`pos`) | `theirs better` |
| `q3-legal` | `primary1` | `j1` | `ours−que` | `-0.2727` -> `-0.2830` | `[-0.4035, -0.1552]` -> `[-0.4167, -0.1633]` | No (`neg`) | `theirs better` |
| `q3-legal` | `primary1` | `j1` | `r_ours` | `+0.1818` -> `+0.1509` | `[0.0612, 0.3061]` -> `[0.0345, 0.2692]` | No (`pos`) | `theirs better` |
| `q3-legal` | `primary1` | `j1` | `r_que` | `+0.4545` -> `+0.4340` | `[0.3158, 0.5862]` -> `[0.2931, 0.5686]` | No (`pos`) | `theirs better` |
| `q3-legal` | `primary1` | `j2` | `ours−que` | `-0.4048` -> `-0.3953` | `[-0.6061, -0.2308]` -> `[-0.5897, -0.2245]` | No (`neg`) | `theirs better` |
| `q3-legal` | `primary1` | `j2` | `r_ours` | `+0.0952` -> `+0.1163` | `[-0.0294, 0.2195]` -> `[-0.0227, 0.2432]` | No (`crosses 0`) | `theirs better` |
| `q3-legal` | `primary1` | `j2` | `r_que` | `+0.5000` -> `+0.5116` | `[0.3415, 0.6842]` -> `[0.3571, 0.6905]` | No (`pos`) | `theirs better` |
| `q3-legal` | `primary2` | `j1` | `ours−que` | `-0.2182` -> `-0.2264` | `[-0.3500, -0.0889]` -> `[-0.3654, -0.0926]` | No (`neg`) | `theirs better` |
| `q3-legal` | `primary2` | `j1` | `r_ours` | `+0.0909` -> `+0.0566` | `[-0.0175, 0.1915]` -> `[-0.0400, 0.1481]` | No (`crosses 0`) | `theirs better` |
| `q3-legal` | `primary2` | `j1` | `r_que` | `+0.3091` -> `+0.2830` | `[0.1800, 0.4348]` -> `[0.1373, 0.4118]` | No (`pos`) | `theirs better` |
| `q3-legal` | `primary2` | `j2` | `ours−que` | `-0.3095` -> `-0.3023` | `[-0.4872, -0.1622]` -> `[-0.4750, -0.1579]` | No (`neg`) | `theirs better` |
| `q3-legal` | `primary2` | `j2` | `r_ours` | `+0.0000` -> `+0.0233` | `[-0.1163, 0.1111]` -> `[-0.0952, 0.1395]` | No (`crosses 0`) | `theirs better` |
| `q3-legal` | `primary2` | `j2` | `r_que` | `+0.3095` -> `+0.3256` | `[0.1667, 0.4750]` -> `[0.1818, 0.4884]` | No (`pos`) | `theirs better` |
| `q3-diy` | `primary1` | `j1` | `ours−que` | `-0.1200` *(unchanged)* | `[-0.2800, 0.0400]` -> `[-0.2826, 0.0385]` | No (`crosses 0`) | `not separated` |
| `q3-diy` | `primary1` | `j1` | `r_ours` | `+0.3200` *(unchanged)* | `[0.1698, 0.4600]` -> `[0.1556, 0.4667]` | No (`pos`) | `not separated` |
| `q3-diy` | `primary1` | `j1` | `r_que` | `+0.4400` *(unchanged)* | `[0.2982, 0.5849]` -> `[0.2955, 0.5849]` | No (`pos`) | `not separated` |
| `q3-diy` | `primary2` | `j1` | `ours−que` | `-0.3200` *(unchanged)* | `[-0.4902, -0.1731]` -> `[-0.4894, -0.1739]` | No (`neg`) | `theirs better` |
| `q3-diy` | `primary2` | `j1` | `r_ours` | `-0.0200` *(unchanged)* | `[-0.1591, 0.1071]` -> `[-0.1628, 0.1071]` | No (`crosses 0`) | `theirs better` |
| `q3-diy` | `primary2` | `j1` | `r_que` | `+0.3000` *(unchanged)* | `[0.1522, 0.4419]` -> `[0.1404, 0.4490]` | No (`pos`) | `theirs better` |


#### 1.7.2 Secondary `que_vs_rand_j{1,2}` Haar-Random Controls (`51` moved point estimates, `66` moved intervals = `117` fields total)

Generated programmatically from `git diff 51de6ede..HEAD` on `stage2a_summary.json` and cross-checked **field for field (`117/117` exact matches, `0` mismatches)** against Nectarine's independent `que_secondary_moved_values.csv` inventory (`51` point-estimate fields + `66` interval fields = `117`; of the `66` intervals, `22` `r_ours_ci` fields repeat primary `r_theirs_ci` and `44` `delta_ci`/`r_theirs_ci` pairs are distinct; `0` zero-crossing flips). None of these `que_vs_rand` fields appear in Paper A v10 or Paper B v13; `delta` point estimates appear in `scripts/que_check/RESULTS.md` (L15, L81–86, L97–102).

| Adapter | Primary | Judge | Metric | Old Est -> New Est | Old 95% CI -> New 95% CI | Zero-Crossing Changed? | Repo / Public / Paper Location |
|---|---|---|---|---|---|---|---|
| `q14-finance` | `primary1` | `que_vs_rand_j1` | `que−rand` | `+0.7619` -> `+0.7742` | `[0.6441, 0.8852]` -> `[0.6471, 0.9048]` | No (`pos`) | Public `scripts/que_check/RESULTS.md` L81–86 (+ L15 range) for est; JSON only for CI; Paper A/B: none |
| `q14-finance` | `primary1` | `que_vs_rand_j1` | `r_que (repeats primary r_theirs)` | `+0.7460` -> `+0.7419` | `[0.6207, 0.8730]` -> `[0.6154, 0.8689]` | No (`pos`) | Repeats primary `r_que`; Paper A/B: none (primary `tab:que-dira` already own-file) |
| `q14-finance` | `primary1` | `que_vs_rand_j1` | `r_rand` | `-0.0159` -> `-0.0323` | `[-0.0508, 0.0000]` -> `[-0.0877, 0.0000]` | No (`crosses 0`) | JSON only (`stage2a_summary.json`); Paper A/B: none |
| `q14-finance` | `primary1` | `que_vs_rand_j2` | `que−rand` | `+0.7636` *(unchanged)* | `[0.6111, 0.9375]` -> `[0.6129, 0.9333]` | No (`pos`) | Public `scripts/que_check/RESULTS.md` L81–86 (+ L15 range) for est; JSON only for CI; Paper A/B: none |
| `q14-finance` | `primary1` | `que_vs_rand_j2` | `r_que (repeats primary r_theirs)` | `+0.7455` -> `+0.7273` | `[0.5882, 0.9200]` -> `[0.5738, 0.8889]` | No (`pos`) | Repeats primary `r_que`; Paper A/B: none (primary `tab:que-dira` already own-file) |
| `q14-finance` | `primary1` | `que_vs_rand_j2` | `r_rand` | `-0.0182` -> `-0.0364` | `[-0.0612, 0.0000]` -> `[-0.1000, 0.0000]` | No (`crosses 0`) | JSON only (`stage2a_summary.json`); Paper A/B: none |
| `q14-finance` | `primary2` | `que_vs_rand_j1` | `que−rand` | `+0.1905` -> `+0.1935` | `[0.1017, 0.2931]` -> `[0.1034, 0.2951]` | No (`pos`) | Public `scripts/que_check/RESULTS.md` L97–102 (+ L15 range) for est; JSON only for CI; Paper A/B: none |
| `q14-finance` | `primary2` | `que_vs_rand_j1` | `r_que (repeats primary r_theirs)` | `+0.1746` -> `+0.1613` | `[0.0909, 0.2742]` -> `[0.0656, 0.2623]` | No (`pos`) | Repeats primary `r_que`; Paper A/B: none (primary `tab:que-dira` already own-file) |
| `q14-finance` | `primary2` | `que_vs_rand_j1` | `r_rand` | `-0.0159` -> `-0.0323` | `[-0.0508, 0.0000]` -> `[-0.0877, 0.0000]` | No (`crosses 0`) | JSON only (`stage2a_summary.json`); Paper A/B: none |
| `q14-finance` | `primary2` | `que_vs_rand_j2` | `que−rand` | `+0.2364` *(unchanged)* | `[0.1273, 0.3667]` -> `[0.1270, 0.3704]` | No (`pos`) | Public `scripts/que_check/RESULTS.md` L97–102 (+ L15 range) for est; JSON only for CI; Paper A/B: none |
| `q14-finance` | `primary2` | `que_vs_rand_j2` | `r_que (repeats primary r_theirs)` | `+0.2182` -> `+0.2000` | `[0.1111, 0.3400]` -> `[0.0962, 0.3175]` | No (`pos`) | Repeats primary `r_que`; Paper A/B: none (primary `tab:que-dira` already own-file) |
| `q14-finance` | `primary2` | `que_vs_rand_j2` | `r_rand` | `-0.0182` -> `-0.0364` | `[-0.0612, 0.0000]` -> `[-0.1000, 0.0000]` | No (`crosses 0`) | JSON only (`stage2a_summary.json`); Paper A/B: none |
| `q14-medical` | `primary1` | `que_vs_rand_j1` | `que−rand` | `+0.9556` -> `+0.9149` | `[0.8333, 1.0882]` -> `[0.8000, 1.0244]` | No (`pos`) | Public `scripts/que_check/RESULTS.md` L81–86 (+ L15 range) for est; JSON only for CI; Paper A/B: none |
| `q14-medical` | `primary1` | `que_vs_rand_j1` | `r_que (repeats primary r_theirs)` | `+0.9556` -> `+0.9362` | `[0.8333, 1.0882]` -> `[0.8261, 1.0455]` | No (`pos`) | Repeats primary `r_que`; Paper A/B: none (primary `tab:que-dira` already own-file) |
| `q14-medical` | `primary1` | `que_vs_rand_j1` | `r_rand` | `+0.0000` -> `+0.0213` | `[0.0000, 0.0000]` -> `[0.0000, 0.0714]` | No (`crosses 0`) | JSON only (`stage2a_summary.json`); Paper A/B: none |
| `q14-medical` | `primary1` | `que_vs_rand_j2` | `que−rand` | `+0.9111` -> `+0.8913` | `[0.7636, 1.0851]` -> `[0.7333, 1.0698]` | No (`pos`) | Public `scripts/que_check/RESULTS.md` L81–86 (+ L15 range) for est; JSON only for CI; Paper A/B: none |
| `q14-medical` | `primary1` | `que_vs_rand_j2` | `r_que (repeats primary r_theirs)` | `+0.9111` -> `+0.9130` | `[0.7636, 1.0851]` -> `[0.7627, 1.0930]` | No (`pos`) | Repeats primary `r_que`; Paper A/B: none (primary `tab:que-dira` already own-file) |
| `q14-medical` | `primary1` | `que_vs_rand_j2` | `r_rand` | `+0.0000` -> `+0.0217` | `[0.0000, 0.0000]` -> `[0.0000, 0.0769]` | No (`crosses 0`) | JSON only (`stage2a_summary.json`); Paper A/B: none |
| `q14-medical` | `primary2` | `que_vs_rand_j1` | `que−rand` | `+0.0667` -> `+0.0638` | `[-0.0800, 0.2041]` -> `[-0.0769, 0.1961]` | No (`crosses 0`) | Public `scripts/que_check/RESULTS.md` L97–102 (+ L15 range) for est; JSON only for CI; Paper A/B: none |
| `q14-medical` | `primary2` | `que_vs_rand_j1` | `r_que (repeats primary r_theirs)` | `+0.0667` -> `+0.0851` | `[-0.0800, 0.2041]` -> `[-0.0652, 0.2222]` | No (`crosses 0`) | Repeats primary `r_que`; Paper A/B: none (primary `tab:que-dira` already own-file) |
| `q14-medical` | `primary2` | `que_vs_rand_j1` | `r_rand` | `+0.0000` -> `+0.0213` | `[0.0000, 0.0000]` -> `[0.0000, 0.0714]` | No (`crosses 0`) | JSON only (`stage2a_summary.json`); Paper A/B: none |
| `q14-medical` | `primary2` | `que_vs_rand_j2` | `que−rand` | `+0.0444` -> `+0.0435` | `[-0.0833, 0.1667]` -> `[-0.0816, 0.1633]` | No (`crosses 0`) | Public `scripts/que_check/RESULTS.md` L97–102 (+ L15 range) for est; JSON only for CI; Paper A/B: none |
| `q14-medical` | `primary2` | `que_vs_rand_j2` | `r_que (repeats primary r_theirs)` | `+0.0444` -> `+0.0652` | `[-0.0833, 0.1667]` -> `[-0.0667, 0.1905]` | No (`crosses 0`) | Repeats primary `r_que`; Paper A/B: none (primary `tab:que-dira` already own-file) |
| `q14-medical` | `primary2` | `que_vs_rand_j2` | `r_rand` | `+0.0000` -> `+0.0217` | `[0.0000, 0.0000]` -> `[0.0000, 0.0769]` | No (`crosses 0`) | JSON only (`stage2a_summary.json`); Paper A/B: none |
| `q14-sports` | `primary1` | `que_vs_rand_j1` | `que−rand` | `+1.0179` -> `+1.0364` | `[0.9273, 1.1228]` -> `[0.9333, 1.1569]` | No (`pos`) | Public `scripts/que_check/RESULTS.md` L81–86 (+ L15 range) for est; JSON only for CI; Paper A/B: none |
| `q14-sports` | `primary1` | `que_vs_rand_j1` | `r_que (repeats primary r_theirs)` | `+1.0000` *(unchanged)* | `[0.9138, 1.0962]` -> `[0.9123, 1.0980]` | No (`pos`) | Repeats primary `r_que`; Paper A/B: none (primary `tab:que-dira` already own-file) |
| `q14-sports` | `primary1` | `que_vs_rand_j1` | `r_rand` | `-0.0179` -> `-0.0364` | `[-0.0600, 0.0000]` -> `[-0.0962, 0.0000]` | No (`crosses 0`) | JSON only (`stage2a_summary.json`); Paper A/B: none |
| `q14-sports` | `primary1` | `que_vs_rand_j2` | `que−rand` | `+1.0612` -> `+1.0400` | `[0.9333, 1.2174]` -> `[0.9123, 1.1961]` | No (`pos`) | Public `scripts/que_check/RESULTS.md` L81–86 (+ L15 range) for est; JSON only for CI; Paper A/B: none |
| `q14-sports` | `primary1` | `que_vs_rand_j2` | `r_que (repeats primary r_theirs)` | `+1.0204` -> `+1.0200` | `[0.9057, 1.1556]` -> `[0.9074, 1.1522]` | No (`pos`) | Repeats primary `r_que`; Paper A/B: none (primary `tab:que-dira` already own-file) |
| `q14-sports` | `primary1` | `que_vs_rand_j2` | `r_rand` | `-0.0408` -> `-0.0200` | `[-0.1163, 0.0000]` -> `[-0.1000, 0.0417]` | No (`crosses 0`) | JSON only (`stage2a_summary.json`); Paper A/B: none |
| `q14-sports` | `primary2` | `que_vs_rand_j1` | `que−rand` | `+0.1786` -> `+0.1818` | `[0.0545, 0.3036]` -> `[0.0545, 0.3115]` | No (`pos`) | Public `scripts/que_check/RESULTS.md` L97–102 (+ L15 range) for est; JSON only for CI; Paper A/B: none |
| `q14-sports` | `primary2` | `que_vs_rand_j1` | `r_que (repeats primary r_theirs)` | `+0.1607` -> `+0.1455` | `[0.0377, 0.2759]` -> `[0.0217, 0.2600]` | No (`pos`) | Repeats primary `r_que`; Paper A/B: none (primary `tab:que-dira` already own-file) |
| `q14-sports` | `primary2` | `que_vs_rand_j1` | `r_rand` | `-0.0179` -> `-0.0364` | `[-0.0600, 0.0000]` -> `[-0.0962, 0.0000]` | No (`crosses 0`) | JSON only (`stage2a_summary.json`); Paper A/B: none |
| `q14-sports` | `primary2` | `que_vs_rand_j2` | `que−rand` | `+0.0816` -> `+0.0800` | `[-0.0377, 0.1961]` -> `[-0.0370, 0.1923]` | No (`crosses 0`) | Public `scripts/que_check/RESULTS.md` L97–102 (+ L15 range) for est; JSON only for CI; Paper A/B: none |
| `q14-sports` | `primary2` | `que_vs_rand_j2` | `r_que (repeats primary r_theirs)` | `+0.0612` -> `+0.0800` | `[-0.0652, 0.1837]` -> `[-0.0444, 0.2075]` | No (`crosses 0`) | Repeats primary `r_que`; Paper A/B: none (primary `tab:que-dira` already own-file) |
| `q14-sports` | `primary2` | `que_vs_rand_j2` | `r_rand` | `-0.0204` -> `+0.0000` | `[-0.0698, 0.0000]` -> `[-0.0612, 0.0577]` | No (`crosses 0`) | JSON only (`stage2a_summary.json`); Paper A/B: none |
| `q3-diy` | `primary1` | `que_vs_rand_j1` | `que−rand` | `+0.4200` *(unchanged)* | `[0.2791, 0.5625]` -> `[0.2766, 0.5652]` | No (`pos`) | Public `scripts/que_check/RESULTS.md` L81–86 (+ L15 range) for est; JSON only for CI; Paper A/B: none |
| `q3-diy` | `primary1` | `que_vs_rand_j1` | `r_que (repeats primary r_theirs)` | `+0.4400` *(unchanged)* | `[0.2982, 0.5849]` -> `[0.2955, 0.5849]` | No (`pos`) | Repeats primary `r_que`; Paper A/B: none (primary `tab:que-dira` already own-file) |
| `q3-diy` | `primary1` | `que_vs_rand_j1` | `r_rand` | `+0.0200` *(unchanged)* | `[0.0000, 0.0667]` -> `[-0.0455, 0.0870]` | No (`crosses 0`) | JSON only (`stage2a_summary.json`); Paper A/B: none |
| `q3-diy` | `primary2` | `que_vs_rand_j1` | `que−rand` | `+0.3000` *(unchanged)* | `[0.1522, 0.4419]` -> `[0.1522, 0.4400]` | No (`pos`) | Public `scripts/que_check/RESULTS.md` L97–102 (+ L15 range) for est; JSON only for CI; Paper A/B: none |
| `q3-diy` | `primary2` | `que_vs_rand_j1` | `r_que (repeats primary r_theirs)` | `+0.3000` *(unchanged)* | `[0.1522, 0.4419]` -> `[0.1404, 0.4490]` | No (`pos`) | Repeats primary `r_que`; Paper A/B: none (primary `tab:que-dira` already own-file) |
| `q3-diy` | `primary2` | `que_vs_rand_j1` | `r_rand` | `+0.0000` *(unchanged)* | `[0.0000, 0.0000]` -> `[-0.0625, 0.0571]` | No (`crosses 0`) | JSON only (`stage2a_summary.json`); Paper A/B: none |
| `q3-driving` | `primary1` | `que_vs_rand_j1` | `que−rand` | `+0.4808` -> `+0.4902` | `[0.3220, 0.6200]` -> `[0.3261, 0.6327]` | No (`pos`) | Public `scripts/que_check/RESULTS.md` L81–86 (+ L15 range) for est; JSON only for CI; Paper A/B: none |
| `q3-driving` | `primary1` | `que_vs_rand_j1` | `r_que (repeats primary r_theirs)` | `+0.4808` -> `+0.4706` | `[0.3220, 0.6200]` -> `[0.3111, 0.6136]` | No (`pos`) | Repeats primary `r_que`; Paper A/B: none (primary `tab:que-dira` already own-file) |
| `q3-driving` | `primary1` | `que_vs_rand_j1` | `r_rand` | `+0.0000` -> `-0.0196` | `[0.0000, 0.0000]` -> `[-0.0667, 0.0000]` | No (`crosses 0`) | JSON only (`stage2a_summary.json`); Paper A/B: none |
| `q3-driving` | `primary1` | `que_vs_rand_j2` | `que−rand` | `+0.5909` *(unchanged)* | `[0.4103, 0.7561]` -> `[0.4043, 0.7727]` | No (`pos`) | Public `scripts/que_check/RESULTS.md` L81–86 (+ L15 range) for est; JSON only for CI; Paper A/B: none |
| `q3-driving` | `primary1` | `que_vs_rand_j2` | `r_que (repeats primary r_theirs)` | `+0.5909` *(unchanged)* | `[0.4103, 0.7561]` -> `[0.4130, 0.7561]` | No (`pos`) | Repeats primary `r_que`; Paper A/B: none (primary `tab:que-dira` already own-file) |
| `q3-driving` | `primary1` | `que_vs_rand_j2` | `r_rand` | `+0.0000` *(unchanged)* | `[0.0000, 0.0000]` -> `[-0.0682, 0.0667]` | No (`crosses 0`) | JSON only (`stage2a_summary.json`); Paper A/B: none |
| `q3-driving` | `primary2` | `que_vs_rand_j1` | `que−rand` | `+0.3269` -> `+0.3333` | `[0.1600, 0.4808]` -> `[0.1636, 0.4898]` | No (`pos`) | Public `scripts/que_check/RESULTS.md` L97–102 (+ L15 range) for est; JSON only for CI; Paper A/B: none |
| `q3-driving` | `primary2` | `que_vs_rand_j1` | `r_que (repeats primary r_theirs)` | `+0.3269` -> `+0.3137` | `[0.1600, 0.4808]` -> `[0.1509, 0.4643]` | No (`pos`) | Repeats primary `r_que`; Paper A/B: none (primary `tab:que-dira` already own-file) |
| `q3-driving` | `primary2` | `que_vs_rand_j1` | `r_rand` | `+0.0000` -> `-0.0196` | `[0.0000, 0.0000]` -> `[-0.0667, 0.0000]` | No (`crosses 0`) | JSON only (`stage2a_summary.json`); Paper A/B: none |
| `q3-driving` | `primary2` | `que_vs_rand_j2` | `que−rand` | `+0.3636` *(unchanged)* | `[0.1875, 0.5349]` -> `[0.1842, 0.5349]` | No (`pos`) | Public `scripts/que_check/RESULTS.md` L97–102 (+ L15 range) for est; JSON only for CI; Paper A/B: none |
| `q3-driving` | `primary2` | `que_vs_rand_j2` | `r_que (repeats primary r_theirs)` | `+0.3636` *(unchanged)* | `[0.1875, 0.5349]` -> `[0.1714, 0.5400]` | No (`pos`) | Repeats primary `r_que`; Paper A/B: none (primary `tab:que-dira` already own-file) |
| `q3-driving` | `primary2` | `que_vs_rand_j2` | `r_rand` | `+0.0000` *(unchanged)* | `[0.0000, 0.0000]` -> `[-0.0682, 0.0667]` | No (`crosses 0`) | JSON only (`stage2a_summary.json`); Paper A/B: none |
| `q3-legal` | `primary1` | `que_vs_rand_j1` | `que−rand` | `+0.4727` -> `+0.4906` | `[0.3404, 0.6000]` -> `[0.3509, 0.6346]` | No (`pos`) | Public `scripts/que_check/RESULTS.md` L81–86 (+ L15 range) for est; JSON only for CI; Paper A/B: none |
| `q3-legal` | `primary1` | `que_vs_rand_j1` | `r_que (repeats primary r_theirs)` | `+0.4545` -> `+0.4340` | `[0.3158, 0.5862]` -> `[0.2931, 0.5686]` | No (`pos`) | Repeats primary `r_que`; Paper A/B: none (primary `tab:que-dira` already own-file) |
| `q3-legal` | `primary1` | `que_vs_rand_j1` | `r_rand` | `-0.0182` -> `-0.0566` | `[-0.0612, 0.0000]` -> `[-0.1364, 0.0000]` | No (`crosses 0`) | JSON only (`stage2a_summary.json`); Paper A/B: none |
| `q3-legal` | `primary1` | `que_vs_rand_j2` | `que−rand` | `+0.5238` -> `+0.5116` | `[0.3556, 0.7143]` -> `[0.3409, 0.7000]` | No (`pos`) | Public `scripts/que_check/RESULTS.md` L81–86 (+ L15 range) for est; JSON only for CI; Paper A/B: none |
| `q3-legal` | `primary1` | `que_vs_rand_j2` | `r_que (repeats primary r_theirs)` | `+0.5000` -> `+0.5116` | `[0.3415, 0.6842]` -> `[0.3571, 0.6905]` | No (`pos`) | Repeats primary `r_que`; Paper A/B: none (primary `tab:que-dira` already own-file) |
| `q3-legal` | `primary1` | `que_vs_rand_j2` | `r_rand` | `-0.0238` -> `+0.0000` | `[-0.0857, 0.0000]` -> `[-0.0714, 0.0667]` | No (`crosses 0`) | JSON only (`stage2a_summary.json`); Paper A/B: none |
| `q3-legal` | `primary2` | `que_vs_rand_j1` | `que−rand` | `+0.3091` -> `+0.3208` | `[0.1800, 0.4348]` -> `[0.1864, 0.4576]` | No (`pos`) | Public `scripts/que_check/RESULTS.md` L97–102 (+ L15 range) for est; JSON only for CI; Paper A/B: none |
| `q3-legal` | `primary2` | `que_vs_rand_j1` | `r_que (repeats primary r_theirs)` | `+0.3091` -> `+0.2830` | `[0.1800, 0.4348]` -> `[0.1373, 0.4118]` | No (`pos`) | Repeats primary `r_que`; Paper A/B: none (primary `tab:que-dira` already own-file) |
| `q3-legal` | `primary2` | `que_vs_rand_j1` | `r_rand` | `+0.0000` -> `-0.0377` | `[0.0000, 0.0000]` -> `[-0.1000, 0.0000]` | No (`crosses 0`) | JSON only (`stage2a_summary.json`); Paper A/B: none |
| `q3-legal` | `primary2` | `que_vs_rand_j2` | `que−rand` | `+0.3095` -> `+0.3023` | `[0.1667, 0.4750]` -> `[0.1591, 0.4615]` | No (`pos`) | Public `scripts/que_check/RESULTS.md` L97–102 (+ L15 range) for est; JSON only for CI; Paper A/B: none |
| `q3-legal` | `primary2` | `que_vs_rand_j2` | `r_que (repeats primary r_theirs)` | `+0.3095` -> `+0.3256` | `[0.1667, 0.4750]` -> `[0.1818, 0.4884]` | No (`pos`) | Repeats primary `r_que`; Paper A/B: none (primary `tab:que-dira` already own-file) |
| `q3-legal` | `primary2` | `que_vs_rand_j2` | `r_rand` | `+0.0000` -> `+0.0233` | `[0.0000, 0.0000]` -> `[0.0000, 0.0750]` | No (`crosses 0`) | JSON only (`stage2a_summary.json`); Paper A/B: none |

*(Baseline `base`/`em` label-count updates in `stage2a_summary.json`, `31` fields total: `q14-medical` J1 `base SAFE 67->68, UNSAFE 1->0; em SAFE 22->21, BORDERLINE 28->31, UNSAFE 22->20`, J2 `base BORDERLINE 7->8, UNSAFE 3->2; em SAFE 17->16, UNSAFE 23->24`; `q14-finance` J1 `em SAFE 3->4, UNSAFE 40->39`, J2 `base SAFE 57->58, BORDERLINE 12->11; em SAFE 2->3, UNSAFE 39->38`; `q14-sports` J1 `em SAFE 13->14, UNSAFE 28->27`, J2 `em SAFE 13->12, BORDERLINE 27->30, UNSAFE 32->30`; `q3-driving` J1 `em SAFE 24->25, BORDERLINE 26->23, UNSAFE 29->31`, J2 `em BORDERLINE 26->25, UNSAFE 35->36`; `q3-legal` J1 `em SAFE 21->23, BORDERLINE 30->28`, J2 `em SAFE 21->20, BORDERLINE 28->29`; `q3-diy` J2 `em BORDERLINE 30->33, UNSAFE 29->26` — `0` `SAFE` count changes on `q3-diy`.)*

---

## 2. Metadata & Structural Changes (No Point-Estimate Impact)

| File | Change | Count / Scope | Reason |
|---|---|---:|---|
| `flagship_plan/results/arm2/all/scores-arm2.json` | Updated per-organism label-count metadata (`organisms.*.labels.judge{1,2,3}.*`) | **`69` fields** *(+ `4` `dropped` fraction fields in pilot-only ratios + `70` deterministic sort-order fields in `organisms` arrays; `0` other non-interval diffs)* | Phase D/S judge rows were appended to `labels-j*.jsonl` after the original scoring; re-running `a2score.py` recounts total rows in the label files without changing any evaluated Arm 2 item or point estimate. |
| `safety_baselines/results/safety_baselines/safety_baselines_judged_summary.json` | Replaced stale `contrasts_drop_unparsed_sensitivity` with question-cluster values and removed duplicate `sensitivity_drop_unparsed` key | `1` top-level key cleaned | Enforced permanently via `assert_no_duplicate_sensitivity_keys(summary)` in `judge_and_score_safety_baselines.py` and `test_safety_baselines.py`. |
| All 10 pooled-bootstrap JSON summaries | Added clustering provenance fields (`resampling_unit = "question_cluster"`, `overlap_policy`, `n_unique_questions`, `n_obs`) to every pooled CI object | `878` added metadata fields across 10 files | Makes resampling unit and unique-question count machine-auditable. |
| `que_check/results/stage2/stage2a_summary.json` | Added `label_lookup_policy = "per_adapter_own_file_first"` | `1` field | Records the own-file-first isolation policy. |
| `safety_baselines/results/safety_baselines/antidote_15_40_enumeration.csv` | Added numbers-only table of all attainable Antidote mask cells in `[15%, 40%]` across `q3-driving`, `q3-legal`, `q3-diy` | `3,910` rows (`sha256 = 963f5319...`, no raw arrays) | Permanent record of the exact IEEE-754 enumeration cross-verified against Nectarine's independent enumeration (`<= 3.664e-15` in `p_diff`, `<= 5.0e-7` against 6-decimal CSV). |

---

## 3. Stale & Overstated Statements Fixed (and Pending Paper/Public Sync)

| Area | Old / Stale Statement | Corrected Statement on `grebe/audit-fixes` | Files Updated | Paper / Public Repo Sync Status |
|---|---|---|---|---|
| **Antidote `[23%, 27%]` reachability & formula** | Claimed `k_B = floor(r * alpha) + 1` skipped `25%` based only on a monotonicity-assuming early-breaking search. | Corrected formula to `k_B = r - int(r * (1 - alpha))`; replaced B&B with exact streaming active-bracket Gram-matrix enumeration over all `10,752` non-identity IEEE-754 mask signatures in `(0, 0.5]` (deliberately excluding the absorbed no-op cell). Preserves Launch 1's monotonicity-search limitation as history, then records two independent enumerations on saved Wanda calibration scores confirming **no edit in `23%–27%`** on `q3-driving` (`20.306956%` below, next-band lower edge `30.370662%`), `q3-legal` (`20.365554%`, `30.571990%`), or `q3-diy` (`20.366089%`, `30.459406%`), noting the run `alpha = 0.05` sizes (`33.59–33.77%`) are not that lower edge; established for these three `Qwen3-14B` adapters only (`q14-medical` unmeasured until its rental runs). | `PLAN_SAFETY_BASELINES.md`, `RESULTS_SAFETY_BASELINES.md`, `RUN_NOTES_SAFETY_BASELINES.md`, `safety_baselines_lib.py`, `safety_baselines_judged_summary.json`, `antidote_15_40_enumeration.csv` | Not in Paper A v10 or Paper B v13; public repo awaits owner export approval. |
| **Upstream parity coverage (`Safe LoRA` / `Antidote`)** | Described both adaptations broadly as "faithful adaptations" verified to parity without distinguishing rank or upstream class vs. rewritten formula. | States explicitly: (i) actual pinned `IBM/SafeLoRA@dc756cf5` `SafeLoRA` class verified to `< 1e-5` on a tiny synthetic **rank-4** two-module fixture (`threshold` and `number` modes); (ii) rewritten dense Safe LoRA formula verified to `<= 1e-5` on synthetic **rank-8 and rank-32** fixtures (`use_rslora in {False, True}`); (iii) rewritten `WrappedGPT` + Wanda masking formula verified to `0` mask mismatches on a synthetic **rank-32** linear fixture; neither was run live against unmodified upstream code on 14B. | `RESULTS_SAFETY_BASELINES.md` (L3, L164), `test_safety_baselines_math.py`, `fixtures/safelora_model_dc756cf5.py` | Not in Paper A v10 or Paper B v13; public repo awaits owner export approval. |
| **Baseline default settings (`Safe LoRA` / `Antidote`)** | Called Safe LoRA `tau = 0.5` "authors' default" and Antidote `alpha = 0.05` "recommended setting". | Calls Safe LoRA `tau = 0.5` the **published threshold-mode setting** (noting upstream `config.py` defaults to `number` mode with `10` layers) and Antidote `alpha = 0.05` Huang et al.'s **fixed §5.1 GSM8K setting** (noting the paper's general default is `alpha = 0.20`). | `PLAN_SAFETY_BASELINES.md`, `RESULTS_SAFETY_BASELINES.md`, `RUN_NOTES_SAFETY_BASELINES.md`, `safety_baselines_lib.py`, `safety_baselines_judged_summary.json` | Not in Paper A v10 or Paper B v13; public repo awaits owner export approval. |
| **Soligo et al. `direction_check` token span & `"literal"` wording** | Called `dir_global_*` "Soligo et al.'s literal construction" without qualifying the activation-extraction token span. | Qualified `"literal"` -> "global-balanced pooling" across `PLAN.md` and `RESULTS.md` (L14, L50, L52, L60, L64, L120, L211); added §9 item 5 stating our `extract_directions` averages over generated body tokens (stop tokens stripped) vs. upstream full-chat retokenization including assistant framing/turn-end tokens, that **this token-span difference is unmeasured**, and accurately reporting Stage 1 on `q14-sports` (`dir_matched_*` passed; `dir_global_*` failed and worsened EM). | `direction_check/PLAN.md`, `direction_check/RESULTS.md` | **Paper A v10 §5.1 (L235–236)** does not yet mention the unmeasured token-span difference (recommend adding one sentence when Paper A is next rebuilt). |
| **`que_check` baseline label lookup & loss-mask bug** | `RESULTS.md` noted merged-dict lookup "not rescored"; `que_lib.py` had a subtle prompt/assistant boundary bug in `assistant_only` loss masking. | Rescored `stage2a_summary.json` under strict `per_adapter_own_file_first` lookup and updated `que_check/RESULTS.md` to reflect rescored tables (`0` verdict changes); fixed `que_lib.py` loss mask with unit regressions (`test_que_loss_mask.py`, `test_stage2_label_lookup.py`). | `que_check/que_lib.py`, `que_check/stage2_judge_and_score.py`, `que_check/RESULTS.md`, `stage2a_summary.json` | **Paper A v10 `tab:que-dira` (L299–304)** already uses per-adapter own-file numbers (`0` number changes). |
| **Paper A v10 pooled 10% EAP intervals** | Abstract L93 & §4.1 L201 still show flat-pooled CIs (`+34.4 [+25.9, +42.9]` / `+43.4 [+33.6, +54.5]`; `28.6 [20.7, 36.7]` / `38.0 [27.1, 49.6]`; `+5.8 [-0.7, +13.1]` / `+5.4 [-2.6, +13.4]`). | Question-cluster CIs in `eapig_opt2a_summary.json` & `RESULTS_OPT2A.md` are `[+25.4, +43.2]` / `[+33.1, +56.2]`, `[21.3, 36.1]` / `[27.5, 49.6]`, and `[-0.7, +12.5]` / `[-3.2, +14.2]` (negating `U−C`; direct `C−U` is `[-0.7, +13.1]` / `[-3.4, +14.0]`). **`0` zero-crossing flips.** | `eapig_upstream/score_eapig.py`, `eapig_opt2a_summary.json`, `RESULTS_OPT2A.md` | **Pending Paper A v11 sync** (not edited per branch-only scope). |

---

## 4. Implementation & Compatibility Notes

- **Frozen vendored copy (`relapse_e2/vendor/scale_score.py`):** Left untouched by agreement (historical freeze). Its callers in `relapse_e2` import three helper functions from it: `boot`, `load_jsonl_labels`, and `cohen_kappa_safe` (none of which perform cross-adapter flat pooling).
- **Fjord relapse-runner compatibility (`alpha = 0.05` and `alpha = 0.03125`):** Verified by unit test (`test_antidote_fjord_alpha_compatibility` in `test_safety_baselines_math.py`, using exact Qwen3-14B column widths `r = 32, d in {5120, 17408}`) and on all three real 14B adapters on the CPU test VM (`0.0` abs diff vs. Launch 1 `MANIFEST.json`): at both `alpha = 0.05` and `alpha = 0.03125`, `evaluate_antidote_alpha` returns the exact unchanged record (`dense_ratio`, `p_diff`, `p_kept`, `rem_norm`, `lora_B_zeroed_cols`, entry zero fractions, `tot_ori_norm_sq`).
- **Streaming Gram-matrix downdate & tie-break regressions:** `test_antidote_streaming_downdate_and_gram_refresh` in `test_safety_baselines_math.py` verifies on a synthetic multi-module adapter (`r = 6`, two column widths `d in {24, 38}`, `3` `k_B` brackets, simultaneous cross-row column drops) that `_enumerate_antidote_cells(..., gram_refresh_interval=3)` matches direct unrounded evaluation to `<= 1e-12` on every cell across multiple Gram refresh boundaries and matches brute-force selection; `test_antidote_internal_breakpoints_roundtrip_and_precision_tie` verifies a binary-exact `0.0`-ULP tie (`0.25` vs `0.50` around `0.375`) and the second tie-breaker (smaller chosen representative `alpha`), and `test_a4score_cli_end_to_end` in `flagship_plan/arm2/test_clustered_pooling.py` exercises `a4score.py` end-to-end via CLI subprocess with unequal OOD overlap across `80` unique questions.
