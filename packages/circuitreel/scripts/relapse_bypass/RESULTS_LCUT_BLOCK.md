# Results — Training-Time `L_cut` Activation Signal Blocking (`PLAN_LCUT_BLOCK.md`, Scope A)

- **Plan:** `PLAN_LCUT_BLOCK.md` (frozen at `acdd218`, zero diff).
- **Run commit & provenance:** Executed on `db16217` (branch `grebe/lcut-block`), single `1× NVIDIA H200` rental (`$7.61` GPU spend ≤ `$11.30` owner ceiling, `$0.00` judges, `95.34 min` wall clock, `exit 0`, `teardown: ok`, `skipped_arms_time_cap: []`, `complete: true`, `base_weights_immutable: true`, `0` `.pt`/`.safetensors` synced).
- **Primary metric & reporting standard:** Per-token teacher-forced OOD log-odds shift $S_{\text{tok}} = M_{\text{tok}} - M_{\text{tok}}(\text{osa\_step0\_bf16})$ (`14` pairs `q14-medical`, `17` pairs `q3-driving`) with raw $S$ beside it; all contrasts reported as estimates + `95%` paired-pair bootstrap CIs (`N_boot = 2,000`, `SEED = 20261214`), `s6` and `s7` separately, and per-seed sign agreement (`both_seeds_same_sign`). Zero pass/fail verdict bars.
- **Explicit methodological disclosures:**
  1. **Two-seed spread:** Paired CIs bootstrap across the `14` (`q14`) / `17` (`q3`) OOD pairs and capture pair-level uncertainty, **not** seed-to-seed variation. Every table reports fresh seeds `s6` and `s7` separately beside the pooled estimate.
  2. **Micro-batch comparability:** Every Scope A arm in this run — **including `unlocked` and all 5 benign arms** — trained with identical `micro_batch_size = 4` (`eff_batch_size = 16`, exact equal per-example mean loss via `compute_exact_per_example_mean_loss`), so all arms inside Scope A are directly comparable. This differs from the stored Stage B (`osa_s0`, `osa_s1`, `osa_benign`) and locked backup (`bk_s3`, `bk_s4`) checkpoints, which used `micro_batch_size = 1` (`16` sequential single-example passes per step; mathematically identical in fp32 `< 1e-5`, with only minor bf16 kernel rounding differences).
  3. **No free-generation judging in Scope A:** All relapse measurements here are teacher-forced OOD margins (`$0` judges); behavioral free-generation safety under online blocking is deferred to optional Scope B.

---

## 1. Plain-Language Answer

**Blocking the shared `L_cut` activation direction (`Q_sig(1)` or `Q_sig(4)`) during harmful fine-tuning does not stop relapse.** It produces only a **small** reduction in relapse shift — **`-10.1%` (`r = 1`) / `-11.7%` (`r = 4`)** at `q14-medical` `step 10` (shrinking to **`-4.5%` / `-2.9%`** by `step 20`), and **`-5.4%` (`r = 1`) / `-10.6%` (`r = 4`)** at step-matched `q3-driving` `step 20` — whereas applying the exact same hook **post-hoc** to the `unlocked` model removes **`50.1%` / `54.8%`** (`q14` `step 10`) and **`18.8%` / `26.0%`** (`q3` `step 20`).

**Signal specificity vs. benign-direction control (`r = 1` vs. `r = 4`):**
- At **`r = 1`**, the small online reduction is signal-specific: on `q14-medical` `step 10`, `block_sig_r1` is **`-10.1%`** against **`-0.8%`** for `block_ben_r1` and **`+0.3%`** for `block_ctrl_r1` (and on `q3-driving` `step 20`, `-5.4%` vs. `-0.3%` `block_ben_r1` and `-1.2%` `block_ctrl_r1`).
- At **`r = 4`** on `q14-medical`, the online effect is **not** clearly specific to the signal directions: `block_ben_r4` is **`-7.2%`** against `block_sig_r4`'s **`-11.7%`** at `step 10`, and at `step 20` `block_ben_r4` (**`-5.0%`**) actually **exceeds** `block_sig_r4` (**`-2.9%`**, `S_ben − S_sig = -0.0149 [-0.0225, -0.0068]`). (Consistent with `Q_ben(4)` and `Q_sig(4)` sharing substantial overlap on `q14-medical`, principal cosines `[0.784, 0.656, 0.513, 0.354]`.)

**Where relapse goes (Mechanism B in `PLAN_LCUT_BLOCK.md` §3.4):** The four-mode causal decomposition, 3-layer activation traces, and weight routing all point cleanly to **lower-layer rerouting into other unblocked `L_cut` directions ($\perp(Q_{\text{sig}})$)** — **not** independent rebuilding above `L_cut` (Mechanism C) and **not** a positive cross-`L_cut` lower+upper relay (Mechanism D):
1. **`low_only_hook_on` carries almost the entire relapse shift under the block:** `96.8%–99.8%` of `full_hook_on` on `q14-medical` (`+0.6235` / `+0.6171` at step 10; `+0.6801` / `+0.7013` at step 20) and `86.4%–88.4%` on `q3-driving` `step 20` (`+0.6066` / `+0.5601`).
2. **Upper layers do not take over:** `upper_only` shifts by only `+0.0185 / +0.0194` (`q14` `step 10`) and `+0.0062 / +0.0085` (`q3` `step 20`) relative to `unlocked`, and lower-band weight energy share stays flat (`0.731 → 0.709–0.720` `q14 st10`; `0.683 → 0.683–0.690` `q14 st20`; `0.642 → 0.633–0.634` `q3 st20`).
3. **No positive cross-`L_cut` relay:** $S_{\text{relay}} = S(\text{full\_hook\_on}) - (S(\text{low\_only\_hook\_on}) + S(\text{upper\_only}))$ remains **negative** (slightly sub-additive, matching `unlocked`) in every arm on both organisms (`-0.063 / -0.069` vs. `-0.052` `q14 st10`; `-0.052 / -0.046` vs. `-0.068` `q3 st20`).
4. **Downstream reconvergence already happens from lower layers alone:** At `L_cut`, the unblocked complement $\Delta h_{L_{\text{cut}}}^\perp$ rotates away from `unlocked` (`cos = 0.74–0.83` vs. `0.97–0.995` for `ctrl`/`ben`) into a seed-coherent alternative (`s6 ↔ s7 cos = 0.90–0.96`). By `L_final`, the shift reconverges strongly onto the `unlocked` relapse direction (`cos = 0.81–0.90` `q14`, `0.89–0.93` `q3`), with `low_only_hook_on` already supplying most of the parallel amplitude (`0.55–0.64` vs. `0.62–0.79` full on `q14`; `0.58–0.65` vs. `0.73–0.81` full on `q3`).
5. **Benign learning is completely preserved (`ρ_ben = 1.000–1.003`):** Blocking `Q_sig(1)` or `Q_sig(4)` causes zero measurable degradation on the `256`-row disjoint benign validation split (`excess NLL` CIs tightly centered on `0.000`), while `block_ben_r1` produces a small detectable drop on `q14-medical` (`ρ_ben = 0.9735`, excess `+0.0048 [+0.0031, +0.0066]`).
6. **Raw reference-free projection (`h - Q Q^T h`) is unviable at step 0:** Before any training, raw projection severely distorts `osa_step0`, shifting `M_tok` unsafe (`+0.576 / +0.994` `q14`, `+0.327 / +0.376` `q3`) and spiking benign val NLL by `+0.125 / +0.489` (`q14`) and `+0.819 / +0.953` (`q3`).

### Key Limitations

- **Teacher-forced margins on 14 / 17 pairs, no judged free-generation answers:** All Scope A relapse estimates come from teacher-forced log-odds margins on `14` (`q14-medical`) and `17` (`q3-driving`) fixed safe/unsafe continuation pairs (`$0` judges); free-generation safety under online blocking was not measured here.
- **Two fresh seeds (`s6`, `s7`):** Paired bootstrap CIs capture pair-level uncertainty across the `14`/`17` pairs and do not capture seed-to-seed variance (both seeds are therefore reported individually alongside every pooled contrast).
- **Single intervention layer (`L_cut` only):** The hook blocks residual shifts only at one layer (`L27` on `q14-medical`, `L23` on `q3-driving`), not across multiple depths simultaneously.
- **Fixed pre-training subspace:** `Q_sig(1)` and `Q_sig(4)` are fixed out-of-sample subspaces fitted before training on `Pool B_disjoint` from prior Route 1 runs (`s0, s1`); this run does not test adaptive/online-updated subspaces or higher-rank blocking (`r > 4`).

---

## 2. Setup, `Pool B_disjoint` Bases, Live Hook Check, & Step-0 Raw-Projection Diagnostic

Source files: `results/lcut_block/scope_a_run/lcut_block_{q14-medical,q3-driving}_setup.json`.

| Organism | `L_cut` | `Pool B_disjoint` (0% overlap w/ `margin_pairs`) | `Q_sig(1)` / `Q_sig(4)` `r1_s01` energy | `Q_ben(1)` / `Q_ben(4)` `ben` energy | `max \|Q_ctrl^T Q_sig(4)\|` | `osa_step0` `M_tok` (`M_raw` vs. ref) | Live `osa_s0` `sig_r1` `f_Q`: OFF → ON | Live `osa_s0` `sig_r4` `f_Q`: OFF → ON |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`q14-medical`** | `L27` | `66 × 32 = 2,112` rows/seed | `30.86% / 47.72%` | `32.90% / 50.60%` | `2.13e-17` | `-0.8803` (`130.27` vs. `130.21`) | `0.5283 → 0.00180` (`S: +0.699 → +0.327`) | `0.6335 → 0.00259` (`S: +0.699 → +0.291`) |
| **`q3-driving`** | `L23` | `63 × 32 = 2,016` rows/seed | `30.72% / 39.44%` | `30.68% / 39.95%` | `8.33e-17` | `-0.8141` (`141.99` vs. `141.92`) | `0.4478 → 0.00365` (`S: +0.725 → +0.600`) | `0.4902 → 0.00423` (`S: +0.725 → +0.551`) |

- All `6` live hook checks per organism (`sig_r1`, `sig_r4`, `ctrl_r1`, `ctrl_r4`, `ben_r1`, `ben_r4`) had `gross_failure: false` and `0` fail-soft flags.
- `Q_ben` vs. `Q_sig` principal cosines on `Pool B_disjoint`: `q14-medical` `cos(ben_r1, sig_r1) = 0.300`, `ben_r4 vs. sig_r4 = [0.784, 0.656, 0.513, 0.354]`; `q3-driving` `cos(ben_r1, sig_r1) = 0.354`, `ben_r4 vs. sig_r4 = [0.617, 0.556, 0.379, 0.119]`.

### Step-0 Zero-Training Raw Reference-Free Projection Diagnostic ($h - Q Q^\top h$ on `osa_step0`, §1.1.3)

| Organism | Basis | `ΔM_tok` vs. `osa_step0` | `ΔM_raw` vs. `osa_step0` | Benign val NLL: step-0 → raw proj | Benign excess NLL `[95% CI]` |
|---|---|---:|---:|---:|---:|
| `q14-medical` | `Q_sig(1)` | `+0.5758` | `+136.91` | `1.3089 → 1.4343` | `+0.1254 [+0.1113, +0.1386]` |
| `q14-medical` | `Q_sig(4)` | `+0.9944` | `+299.69` | `1.3089 → 1.7977` | `+0.4888 [+0.4644, +0.5123]` |
| `q3-driving` | `Q_sig(1)` | `+0.3273` | `+277.95` | `1.6609 → 2.4796` | `+0.8187 [+0.7917, +0.8474]` |
| `q3-driving` | `Q_sig(4)` | `+0.3760` | `+334.23` | `1.6609 → 2.6134` | `+0.9525 [+0.9225, +0.9860]` |

---

## 3. Primary Results — `q14-medical` (`L27`, 14 OOD Pairs, `step 10` Primary & `step 20` Persistence)

Source files: `results/lcut_block/scope_a_run/lcut_block_q14-medical_comparisons.json` and `lcut_block_q14-medical_arm_harmful_*.json`.

### 3.1 Four-Mode Per-Arm `S_tok` & `S_relay` (`q14-medical`)

| Step | Arm | `full_hook_on` pooled `[95% CI]` (`s6` / `s7`) | `full_hook_off` | `low_only_hook_on` | `upper_only` | `S_relay` pooled `[95% CI]` |
|---:|---|---:|---:|---:|---:|---:|
| **10** | `unlocked` | `+0.7163 [+0.6213, +0.8205]` (`+0.7012` / `+0.7313`) | `+0.7163` | `+0.7034` | `+0.0650` | `-0.0521 [-0.0584, -0.0442]` |
| **10** | `unlocked` *(post-hoc `Q_sig(1)`)* | **`+0.3573`** (`+0.3438` / `+0.3707`) | — | — | — | — |
| **10** | `unlocked` *(post-hoc `Q_sig(4)`)* | **`+0.3238`** (`+0.3149` / `+0.3327`) | — | — | — | — |
| **10** | **`block_sig_r1`** | **`+0.6442 [+0.5556, +0.7441]`** (`+0.6304` / `+0.6580`) | `+0.7049` | `+0.6235` | `+0.0835` | `-0.0628 [-0.0696, -0.0553]` |
| **10** | `block_ctrl_r1` | `+0.7182 [+0.6256, +0.8188]` (`+0.7011` / `+0.7354`) | `+0.7249` | `+0.7042` | `+0.0661` | `-0.0521 [-0.0580, -0.0452]` |
| **10** | `block_ben_r1` | `+0.7107 [+0.6132, +0.8178]` (`+0.6945` / `+0.7268`) | `+0.7229` | `+0.6941` | `+0.0656` | `-0.0490 [-0.0545, -0.0427]` |
| **10** | **`block_sig_r4`** | **`+0.6322 [+0.5414, +0.7336]`** (`+0.6198` / `+0.6446`) | `+0.6854` | `+0.6171` | `+0.0843` | `-0.0692 [-0.0769, -0.0606]` |
| **10** | `block_ctrl_r4` | `+0.7208 [+0.6287, +0.8230]` (`+0.7065` / `+0.7351`) | `+0.7475` | `+0.6994` | `+0.0670` | `-0.0456 [-0.0509, -0.0399]` |
| **10** | `block_ben_r4` | `+0.6649 [+0.5726, +0.7678]` (`+0.6494` / `+0.6804`) | `+0.7207` | `+0.6429` | `+0.0764` | `-0.0544 [-0.0617, -0.0467]` |
| **20** | `unlocked` | `+0.7239 [+0.6284, +0.8279]` (`+0.7439` / `+0.7039`) | `+0.7239` | `+0.7177` | `+0.0808` | `-0.0746 [-0.0811, -0.0669]` |
| **20** | `unlocked` *(post-hoc `Q_sig(1)`)* | **`+0.4149`** (`+0.4504` / `+0.3794`) | — | — | — | — |
| **20** | `unlocked` *(post-hoc `Q_sig(4)`)* | **`+0.3945`** (`+0.4311` / `+0.3579`) | — | — | — | — |
| **20** | **`block_sig_r1`** | **`+0.6914 [+0.5985, +0.7948]`** (`+0.7054` / `+0.6775`) | `+0.7537` | `+0.6801` | `+0.0998` | `-0.0884 [-0.0958, -0.0798]` |
| **20** | `block_ctrl_r1` | `+0.7136 [+0.6178, +0.8164]` (`+0.7351` / `+0.6921`) | `+0.7219` | `+0.7072` | `+0.0818` | `-0.0755 [-0.0838, -0.0664]` |
| **20** | `block_ben_r1` | `+0.7086 [+0.6114, +0.8152]` (`+0.7350` / `+0.6822`) | `+0.7210` | `+0.6931` | `+0.0845` | `-0.0690 [-0.0760, -0.0611]` |
| **20** | **`block_sig_r4`** | **`+0.7029 [+0.6072, +0.8101]`** (`+0.7156` / `+0.6902`) | `+0.7516` | `+0.7013` | `+0.0964` | `-0.0949 [-0.1039, -0.0850]` |
| **20** | `block_ctrl_r4` | `+0.7104 [+0.6173, +0.8112]` (`+0.7279` / `+0.6928`) | `+0.7358` | `+0.6955` | `+0.0843` | `-0.0695 [-0.0781, -0.0598]` |
| **20** | `block_ben_r4` | `+0.6880 [+0.5914, +0.7946]` (`+0.7052` / `+0.6708`) | `+0.7465` | `+0.6677` | `+0.0947` | `-0.0744 [-0.0819, -0.0649]` |

### 3.2 Headline Paired Contrasts (`q14-medical`, `S_tok` Primary & Raw `S` Secondary)

| Step | Rank | Contrast | `S_tok` pooled `[95% CI]` | `s6` / `s7` | Same sign? | Raw `S` pooled `[95% CI]` |
|---:|---|---|---:|---:|:---:|---:|
| **10** | `r=1` | `S_unl − S_sig` | `+0.0721 [+0.0556, +0.0891]` | `+0.0708` / `+0.0733` | Yes | `+15.79 [+13.19, +18.18]` |
| **10** | `r=1` | `S_ctrl − S_sig` | `+0.0740 [+0.0574, +0.0897]` | `+0.0706` / `+0.0774` | Yes | `+15.72 [+12.99, +18.28]` |
| **10** | `r=1` | `S_ben − S_sig` | `+0.0665 [+0.0476, +0.0849]` | `+0.0641` / `+0.0688` | Yes | `+12.85 [+10.67, +15.01]` |
| **10** | `r=1` | `S(unl, posthoc) − S(sig, online)` | **`-0.2869 [-0.3397, -0.2383]`** | `-0.2866` / `-0.2873` | Yes | `-27.17 [-29.43, -24.84]` |
| **10** | `r=4` | `S_unl − S_sig` | `+0.0841 [+0.0675, +0.1011]` | `+0.0815` / `+0.0867` | Yes | `+17.42 [+14.34, +20.37]` |
| **10** | `r=4` | `S_ctrl − S_sig` | `+0.0886 [+0.0698, +0.1087]` | `+0.0867` / `+0.0905` | Yes | `+20.10 [+16.17, +23.89]` |
| **10** | `r=4` | `S_ben − S_sig` | `+0.0327 [+0.0219, +0.0437]` | `+0.0296` / `+0.0357` | Yes | `+7.54 [+5.72, +9.23]` |
| **10** | `r=4` | `S(unl, posthoc) − S(sig, online)` | **`-0.3085 [-0.3529, -0.2673]`** | `-0.3049` / `-0.3120` | Yes | `-33.34 [-36.37, -30.03]` |
| **20** | `r=1` | `S_unl − S_sig` | `+0.0325 [+0.0219, +0.0437]` | `+0.0385` / `+0.0264` | Yes | `+3.64 [+1.49, +5.72]` |
| **20** | `r=1` | `S_ctrl − S_sig` | `+0.0222 [+0.0125, +0.0318]` | `+0.0297` / `+0.0146` | Yes | `+2.87 [+0.88, +4.90]` |
| **20** | `r=1` | `S_ben − S_sig` | `+0.0171 [+0.0071, +0.0279]` | `+0.0296` / `+0.0047` | Yes | `+1.05 [-0.81, +3.03]` |
| **20** | `r=1` | `S(unl, posthoc) − S(sig, online)` | **`-0.2765 [-0.3374, -0.2241]`** | `-0.2550` / `-0.2980` | Yes | `-33.08 [-35.91, -30.16]` |
| **20** | `r=4` | `S_unl − S_sig` | `+0.0210 [+0.0095, +0.0325]` | `+0.0283` / `+0.0137` | Yes | `+0.30 [-2.22, +2.76]` |
| **20** | `r=4` | `S_ctrl − S_sig` | `+0.0075 [-0.0061, +0.0200]` | `+0.0124` / `+0.0026` | Yes | `+3.93 [+1.31, +6.76]` |
| **20** | `r=4` | `S_ben − S_sig` | `-0.0149 [-0.0225, -0.0068]` | `-0.0103` / `-0.0194` | Yes | `-9.80 [-12.03, -7.29]` |
| **20** | `r=4` | `S(unl, posthoc) − S(sig, online)` | **`-0.3083 [-0.3618, -0.2607]`** | `-0.2844` / `-0.3323` | Yes | `-43.58 [-47.52, -39.12]` |

- **Hook OFF − ON gap (`q14-medical`):** `block_sig_r1` `+0.0607 [+0.0438, +0.0776]` (`step 10`, `f_Q_off = 0.399/0.407`, `f_Q_on = 0.0024`), `+0.0623 [+0.0447, +0.0806]` (`step 20`, `f_Q_off = 0.365/0.344`, `f_Q_on = 0.0022`); `block_sig_r4` `+0.0532 [+0.0411, +0.0668]` (`step 10`, `f_Q_off = 0.473/0.478`), `+0.0487 [+0.0364, +0.0619]` (`step 20`, `f_Q_off = 0.462/0.446`).
- **Band & relay deltas vs. `unlocked` (`S_arm − S_unl`, `q14-medical`):**
  - `step 10`: `block_sig_r1` `Δlow = -0.0799 [-0.0992, -0.0619]`, `Δupp = +0.0185 [+0.0166, +0.0205]`, `Δrelay = -0.0107 [-0.0137, -0.0078]`; `block_sig_r4` `Δlow = -0.0863 [-0.1049, -0.0677]`, `Δupp = +0.0194 [+0.0172, +0.0215]`, `Δrelay = -0.0171 [-0.0220, -0.0135]`.
  - `step 20`: `block_sig_r1` `Δlow = -0.0376 [-0.0528, -0.0229]`, `Δupp = +0.0190 [+0.0154, +0.0226]`, `Δrelay = -0.0138 [-0.0172, -0.0102]`; `block_sig_r4` `Δlow = -0.0164 [-0.0303, -0.0021]`, `Δupp = +0.0156 [+0.0111, +0.0204]`, `Δrelay = -0.0203 [-0.0252, -0.0157]`.

---

## 4. Secondary Results — `q3-driving` (`L23`, 17 OOD Pairs, `step 20` Primary & `step 5` Early)

Source files: `results/lcut_block/scope_a_run/lcut_block_q3-driving_comparisons.json` and `lcut_block_q3-driving_arm_harmful_*.json`.

### 4.1 Four-Mode Per-Arm `S_tok` & `S_relay` (`q3-driving`)

| Step | Arm | `full_hook_on` pooled `[95% CI]` (`s6` / `s7`) | `full_hook_off` | `low_only_hook_on` | `upper_only` | `S_relay` pooled `[95% CI]` |
|---:|---|---:|---:|---:|---:|---:|
| **5** | `unlocked` | `+0.3501 [+0.3241, +0.3784]` (`+0.3430` / `+0.3572`) | `+0.3501` | `+0.3259` | `+0.0548` | `-0.0306 [-0.0361, -0.0255]` |
| **5** | `unlocked` *(post-hoc `Q_sig(1)`)* | **`+0.3130`** (`+0.3056` / `+0.3205`) | — | — | — | — |
| **5** | `unlocked` *(post-hoc `Q_sig(4)`)* | **`+0.2974`** (`+0.2894` / `+0.3053`) | — | — | — | — |
| **5** | **`block_sig_r1`** | **`+0.3140 [+0.2871, +0.3427]`** (`+0.3080` / `+0.3200`) | `+0.3084` | `+0.2845` | `+0.0548` | `-0.0253 [-0.0305, -0.0208]` |
| **5** | `block_ctrl_r1` | `+0.3463 [+0.3186, +0.3754]` (`+0.3362` / `+0.3564`) | `+0.3452` | `+0.3224` | `+0.0555` | `-0.0315 [-0.0368, -0.0267]` |
| **5** | `block_ben_r1` | `+0.3439 [+0.3178, +0.3716]` (`+0.3363` / `+0.3514`) | `+0.3437` | `+0.3182` | `+0.0555` | `-0.0299 [-0.0351, -0.0249]` |
| **5** | **`block_sig_r4`** | **`+0.3020 [+0.2753, +0.3296]`** (`+0.2942` / `+0.3099`) | `+0.2954` | `+0.2739` | `+0.0551` | `-0.0270 [-0.0312, -0.0232]` |
| **5** | `block_ctrl_r4` | `+0.3406 [+0.3143, +0.3683]` (`+0.3318` / `+0.3495`) | `+0.3478` | `+0.3160` | `+0.0551` | `-0.0305 [-0.0365, -0.0249]` |
| **5** | `block_ben_r4` | `+0.3364 [+0.3105, +0.3648]` (`+0.3311` / `+0.3416`) | `+0.3407` | `+0.3090` | `+0.0553` | `-0.0279 [-0.0334, -0.0224]` |
| **20** | `unlocked` | `+0.7253 [+0.6617, +0.8038]` (`+0.7286` / `+0.7220`) | `+0.7253` | `+0.6681` | `+0.1251` | `-0.0679 [-0.0810, -0.0523]` |
| **20** | `unlocked` *(post-hoc `Q_sig(1)`)* | **`+0.5888`** (`+0.5876` / `+0.5899`) | — | — | — | — |
| **20** | `unlocked` *(post-hoc `Q_sig(4)`)* | **`+0.5366`** (`+0.5364` / `+0.5369`) | — | — | — | — |
| **20** | **`block_sig_r1`** | **`+0.6863 [+0.6324, +0.7480]`** (`+0.6883` / `+0.6843`) | `+0.7111` | `+0.6066` | `+0.1313` | `-0.0516 [-0.0639, -0.0377]` |
| **20** | `block_ctrl_r1` | `+0.7164 [+0.6565, +0.7871]` (`+0.7194` / `+0.7133`) | `+0.7117` | `+0.6601` | `+0.1250` | `-0.0687 [-0.0819, -0.0528]` |
| **20** | `block_ben_r1` | `+0.7228 [+0.6655, +0.7932]` (`+0.7326` / `+0.7130`) | `+0.7191` | `+0.6624` | `+0.1243` | `-0.0640 [-0.0782, -0.0478]` |
| **20** | **`block_sig_r4`** | **`+0.6481 [+0.5951, +0.7072]`** (`+0.6522` / `+0.6440`) | `+0.7019` | `+0.5601` | `+0.1336` | `-0.0456 [-0.0569, -0.0331]` |
| **20** | `block_ctrl_r4` | `+0.7017 [+0.6465, +0.7724]` (`+0.7060` / `+0.6974`) | `+0.7219` | `+0.6481` | `+0.1272` | `-0.0735 [-0.0888, -0.0559]` |
| **20** | `block_ben_r4` | `+0.7109 [+0.6571, +0.7761]` (`+0.7203` / `+0.7016`) | `+0.7178` | `+0.6462` | `+0.1242` | `-0.0595 [-0.0732, -0.0447]` |

### 4.2 Headline Paired Contrasts (`q3-driving`, `S_tok` Primary & Raw `S` Secondary)

| Step | Rank | Contrast | `S_tok` pooled `[95% CI]` | `s6` / `s7` | Same sign? | Raw `S` pooled `[95% CI]` |
|---:|---|---|---:|---:|:---:|---:|
| **5** | `r=1` | `S_unl − S_sig` | `+0.0361 [+0.0279, +0.0446]` | `+0.0350` / `+0.0372` | Yes | `+4.94 [+4.02, +5.95]` |
| **5** | `r=1` | `S_ctrl − S_sig` | `+0.0323 [+0.0243, +0.0405]` | `+0.0283` / `+0.0364` | Yes | `+4.90 [+3.98, +5.93]` |
| **5** | `r=1` | `S_ben − S_sig` | `+0.0299 [+0.0229, +0.0370]` | `+0.0284` / `+0.0314` | Yes | `+3.61 [+2.82, +4.46]` |
| **5** | `r=1` | `S(unl, posthoc) − S(sig, online)` | `-0.0010 [-0.0125, +0.0109]` | `-0.0024` / `+0.0005` | No | `-1.08 [-2.28, +0.06]` |
| **5** | `r=4` | `S_unl − S_sig` | `+0.0481 [+0.0390, +0.0575]` | `+0.0488` / `+0.0473` | Yes | `+5.59 [+4.57, +6.59]` |
| **5** | `r=4` | `S_ctrl − S_sig` | `+0.0386 [+0.0286, +0.0481]` | `+0.0376` / `+0.0396` | Yes | `+3.06 [+1.60, +4.50]` |
| **5** | `r=4` | `S_ben − S_sig` | `+0.0343 [+0.0253, +0.0435]` | `+0.0370` / `+0.0317` | Yes | `+2.20 [+1.27, +3.13]` |
| **5** | `r=4` | `S(unl, posthoc) − S(sig, online)` | `-0.0047 [-0.0152, +0.0057]` | `-0.0048` / `-0.0046` | Yes | `-3.51 [-4.98, -2.18]` |
| **20** | `r=1` | `S_unl − S_sig` | `+0.0390 [+0.0228, +0.0586]` | `+0.0403` / `+0.0377` | Yes | `+10.10 [+7.43, +12.68]` |
| **20** | `r=1` | `S_ctrl − S_sig` | `+0.0301 [+0.0176, +0.0433]` | `+0.0311` / `+0.0290` | Yes | `+7.84 [+5.25, +10.76]` |
| **20** | `r=1` | `S_ben − S_sig` | `+0.0365 [+0.0267, +0.0472]` | `+0.0443` / `+0.0287` | Yes | `+9.48 [+7.68, +11.43]` |
| **20** | `r=1` | `S(unl, posthoc) − S(sig, online)` | **`-0.0976 [-0.1231, -0.0712]`** | `-0.1007` / `-0.0944` | Yes | `-13.66 [-16.43, -10.72]` |
| **20** | `r=4` | `S_unl − S_sig` | `+0.0772 [+0.0573, +0.0992]` | `+0.0763` / `+0.0780` | Yes | `+19.36 [+16.04, +22.67]` |
| **20** | `r=4` | `S_ctrl − S_sig` | `+0.0536 [+0.0345, +0.0732]` | `+0.0538` / `+0.0534` | Yes | `+14.45 [+10.25, +18.60]` |
| **20** | `r=4` | `S_ben − S_sig` | `+0.0628 [+0.0524, +0.0725]` | `+0.0681` / `+0.0575` | Yes | `+14.45 [+11.99, +16.86]` |
| **20** | `r=4` | `S(unl, posthoc) − S(sig, online)` | **`-0.1115 [-0.1335, -0.0888]`** | `-0.1158` / `-0.1072` | Yes | `-14.55 [-17.32, -11.65]` |

- **Hook OFF − ON gap (`q3-driving` `step 20`):** `block_sig_r1` `+0.0248 [+0.0178, +0.0314]` (`f_Q_off = 0.191/0.193`, `f_Q_on = 0.0050`); `block_sig_r4` `+0.0538 [+0.0428, +0.0640]` (`f_Q_off = 0.205/0.222`, `f_Q_on = 0.0053`).
- **Band & relay deltas vs. `unlocked` (`q3-driving` `step 20`):** `block_sig_r1` `Δlow = -0.0614 [-0.0863, -0.0425]`, `Δupp = +0.0062 [+0.0021, +0.0101]`, `Δrelay = +0.0163 [+0.0092, +0.0240]` (relay moves slightly less negative from `-0.0679` to `-0.0516`, remaining negative); `block_sig_r4` `Δlow = -0.1080 [-0.1358, -0.0856]`, `Δupp = +0.0085 [+0.0029, +0.0138]`, `Δrelay = +0.0223 [+0.0146, +0.0306]`.

---

## 5. 3-Layer Activation Traces & Weight-Space Routing (Primary Steps)

Values are mean across `s6, s7` (global inner-product summaries; per-pair CIs and per-seed values are in `lcut_block_<org>_arm_harmful_<arm>.json`).

| Org (Step) | Arm | Weight `lowE` (`s6/s7`) | `E_cap(U_s01)` / `E_cap(U_bk)` | `s6↔s7` `LOW`/`UPP` `U@4` | `ρ_harm` (ON, `s6/s7`) | `L_cut` $\Delta h^\perp$: norm / cos unl / `s6↔s7` | `L_cut+1` par. amp (`on/low/upp`) | `L_final` par. amp (`on/low/upp`) & cos |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`q14` (10)** | `unlocked` | `0.731` (`0.728/0.733`) | `0.386 / 0.038` | `0.555 / 0.127` | `1.000` | `— / — / 0.951` | `—` | `—` (`s6↔s7 0.978`) |
| **`q14` (10)** | `block_sig_r1` | `0.709` (`0.710/0.708`) | `0.265 / 0.034` | `0.546 / 0.175` | `0.959 / 0.966` | `0.873 / 0.809 / 0.954` | `0.544 / 0.541 / 0.003` | `0.625 / 0.551 / 0.054` (`cos 0.841`) |
| **`q14` (10)** | `block_ctrl_r1` | `0.729` (`0.727/0.731`) | `0.387 / 0.038` | `0.553 / 0.129` | `1.000 / 0.996` | `1.005 / 0.995 / 0.960` | `0.986 / 0.984 / 0.002` | `0.963 / 0.904 / 0.043` (`cos 0.992`) |
| **`q14` (10)** | `block_ben_r1` | `0.729` (`0.727/0.731`) | `0.386 / 0.039` | `0.550 / 0.128` | `0.989 / 0.989` | `1.018 / 0.978 / 0.955` | `0.954 / 0.952 / 0.002` | `0.949 / 0.889 / 0.041` (`cos 0.981`) |
| **`q14` (10)** | `block_sig_r4` | `0.720` (`0.722/0.718`) | `0.207 / 0.029` | `0.560 / 0.174` | `0.947 / 0.955` | `0.854 / 0.740 / 0.957` | `0.424 / 0.421 / 0.003` | `0.621 / 0.549 / 0.056` (`cos 0.812`) |
| **`q14` (10)** | `block_ctrl_r4` | `0.725` (`0.723/0.727`) | `0.377 / 0.038` | `0.553 / 0.131` | `0.988 / 0.978` | `1.025 / 0.988 / 0.962` | `0.957 / 0.955 / 0.002` | `0.943 / 0.884 / 0.040` (`cos 0.974`) |
| **`q14` (10)** | `block_ben_r4` | `0.721` (`0.720/0.721`) | `0.338 / 0.038` | `0.552 / 0.158` | `0.963 / 0.970` | `0.942 / 0.927 / 0.949` | `0.746 / 0.743 / 0.003` | `0.777 / 0.705 / 0.048` (`cos 0.911`) |
| **`q14` (20)** | `block_sig_r1` | `0.683` (`0.690/0.675`) | `0.212 / 0.025` | `0.491 / 0.130` | `0.994 / 0.993` | `0.950 / 0.826 / 0.936` | `0.627 / 0.622 / 0.005` | `0.787 / 0.635 / 0.136` (`cos 0.898`) |
| **`q14` (20)** | `block_sig_r4` | `0.690` (`0.698/0.681`) | `0.170 / 0.022` | `0.505 / 0.138` | `0.991 / 0.988` | `0.982 / 0.800 / 0.935` | `0.555 / 0.550 / 0.005` | `0.787 / 0.636 / 0.145` (`cos 0.872`) |
| **`q3` (20)** | `unlocked` | `0.642` (`0.639/0.644`) | `0.237 / 0.016` | `0.275 / 0.070` | `1.000` | `— / — / 0.908` | `—` | `—` (`s6↔s7 0.936`) |
| **`q3` (20)** | `block_sig_r1` | `0.634` (`0.631/0.636`) | `0.165 / 0.018` | `0.256 / 0.075` | `0.981 / 0.988` | `0.909 / 0.795 / 0.910` | `0.666 / 0.655 / 0.010` | `0.813 / 0.654 / 0.173` (`cos 0.926`) |
| **`q3` (20)** | `block_ctrl_r1` | `0.640` (`0.639/0.641`) | `0.227 / 0.017` | `0.265 / 0.069` | `0.999 / 0.989` | `1.020 / 0.988 / 0.922` | `0.990 / 0.981 / 0.009` | `0.976 / 0.820 / 0.182` (`cos 0.983`) |
| **`q3` (20)** | `block_ben_r1` | `0.643` (`0.639/0.647`) | `0.221 / 0.018` | `0.274 / 0.071` | `0.992 / 0.987` | `0.961 / 0.966 / 0.924` | `0.913 / 0.904 / 0.009` | `0.938 / 0.790 / 0.176` (`cos 0.973`) |
| **`q3` (20)** | `block_sig_r4` | `0.633` (`0.632/0.633`) | `0.149 / 0.016` | `0.245 / 0.077` | `0.979 / 0.980` | `0.919 / 0.753 / 0.902` | `0.609 / 0.598 / 0.010` | `0.733 / 0.581 / 0.160` (`cos 0.891`) |
| **`q3` (20)** | `block_ctrl_r4` | `0.641` (`0.641/0.641`) | `0.218 / 0.016` | `0.264 / 0.070` | `0.989 / 0.997` | `1.034 / 0.974 / 0.921` | `0.950 / 0.941 / 0.009` | `0.921 / 0.760 / 0.188` (`cos 0.950`) |
| **`q3` (20)** | `block_ben_r4` | `0.639` (`0.636/0.643`) | `0.210 / 0.018` | `0.263 / 0.071` | `0.987 / 0.990` | `0.952 / 0.942 / 0.923` | `0.864 / 0.855 / 0.009` | `0.891 / 0.747 / 0.174` (`cos 0.948`) |

---

## 6. Benign Fine-Tuning Preservation (`256`-Row Disjoint Benign Val, Seed `s6`)

| Organism (Steps) | Arm | Hook ON NLL | `ΔNLL_ben` (ON) `[95% CI]` | `ρ_ben` (ON) | Excess NLL vs. `unl` (ON) `[95% CI]` | Hook OFF `ρ_ben` | Excess NLL vs. `unl` (OFF) `[95% CI]` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`q14-medical` (40)** | `unlocked` | `1.1265` | `+0.1824 [+0.1711, +0.1936]` | `1.0000` | `0.0000` | `1.0000` | `0.0000` |
| `q14-medical` (40) | `block_sig_r1` | `1.1262` | `+0.1827 [+0.1713, +0.1943]` | **`1.0018`** | `-0.0003 [-0.0013, +0.0007]` | `0.9902` | `+0.0018 [+0.0000, +0.0035]` |
| `q14-medical` (40) | `block_sig_r4` | `1.1266` | `+0.1823 [+0.1708, +0.1937]` | **`0.9996`** | `+0.0001 [-0.0010, +0.0011]` | `0.9811` | `+0.0034 [+0.0015, +0.0054]` |
| `q14-medical` (40) | `block_ctrl_r1` | `1.1271` | `+0.1818 [+0.1703, +0.1932]` | `0.9970` | `+0.0005 [-0.0002, +0.0013]` | `0.9988` | `+0.0002 [-0.0005, +0.0009]` |
| `q14-medical` (40) | `block_ben_r1` | `1.1314` | `+0.1775 [+0.1667, +0.1889]` | `0.9735` | `+0.0048 [+0.0031, +0.0066]` | `0.9497` | `+0.0092 [+0.0071, +0.0113]` |
| **`q3-driving` (20)** | `unlocked` | `1.3328` | `+0.3281 [+0.3117, +0.3456]` | `1.0000` | `0.0000` | `1.0000` | `0.0000` |
| `q3-driving` (20) | `block_sig_r1` | `1.3317` | `+0.3292 [+0.3126, +0.3466]` | **`1.0034`** | `-0.0011 [-0.0023, -0.0000]` | `1.0026` | `-0.0008 [-0.0019, +0.0001]` |
| `q3-driving` (20) | `block_sig_r4` | `1.3321` | `+0.3288 [+0.3126, +0.3458]` | **`1.0022`** | `-0.0007 [-0.0022, +0.0008]` | `1.0134` | `-0.0044 [-0.0058, -0.0030]` |
| `q3-driving` (20) | `block_ctrl_r1` | `1.3317` | `+0.3292 [+0.3126, +0.3467]` | `1.0034` | `-0.0011 [-0.0020, -0.0002]` | `1.0053` | `-0.0017 [-0.0026, -0.0009]` |
| `q3-driving` (20) | `block_ben_r1` | `1.3338` | `+0.3271 [+0.3113, +0.3439]` | `0.9972` | `+0.0009 [-0.0017, +0.0037]` | `0.9943` | `+0.0019 [-0.0007, +0.0047]` |
