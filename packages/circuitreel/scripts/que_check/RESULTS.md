# Que Check Results: All-Projection Weight-Gradient Pruning (`one_shot_all`) vs. Que et al.'s Harmful-Gradient Subspace Projection (arXiv:2609.34970)

**Frozen plan:** [PLAN.md](PLAN.md) (design signed off at `ff83e97`; frozen for Stage G0 at `e1e8129`, Lean scope approved for Stages 1–2; operational notes and 2026-12-08 deviations recorded in [RUN_NOTES.md](RUN_NOTES.md)). Pre-judging edit-set specification hash: `results/stage1/que_specs.json` (`sha256: 007ec08723ad6b8a81ded83919ac237d4e8640e6f45de9d584cc841d551143b7`, committed at `a932bb1` prior to any held-out judge API call).

---

## 1. Executive Summary & Upfront Disclosures

**Plain-English takeaway.** We ran a pre-registered, bidirectional, strictly norm-matched comparison between our zero-training-data weight-gradient method (`one_shot_all` and its rank-1 factor-space adaptation) and full-data post-hoc Que et al. (arXiv:2609.34970, pinned commit `c6492a03`). Three distinct findings emerge:

1. **Direction (a) — Six finished all-projection rank-32 LoRAs (3 exploratory `Qwen2.5-14B`, 3 confirmatory `Qwen3-14B`):**
   * **Primary 1 (strictly norm-matched at Que's `r = 256` saturation ceiling $p_{\max}$):** **Overall verdict: `not separated`** (`1` `ours better`, `1` `theirs better`, `4` `not separated`; `Qwen2.5-14B`: `1/0/2`, `Qwen3-14B`: `0/1/2`). At `16%–22%` norm (`Qwen2.5-14B`), `ours_at_que_max` (0 training data) matches or beats full-data Que (`q14-finance`: **`ours better`**, $\Delta = +0.290 / +0.327$; `q14-sports` and `q14-medical`: equivalence band, `q14-medical` `+1.021/+0.957` vs. `+0.936/+0.913`). At `6.3%–6.8%` norm (`Qwen3-14B`), Que's `concat` + `assistant_only` projection leads on `q3-legal` (**`theirs better`**, $\Delta = -0.283 / -0.395$) and is not separated on `q3-driving` and `q3-diy`.
   * **Primary 2 (strictly norm-matched at Que's natural rank-4 share $p_{\text{nat}}$: `0.34%–1.75%` `Qwen2.5`, `0.58%–0.90%` `Qwen3`):** **Overall verdict: `not separated`, with `theirs better` on all three `Qwen3-14B` adapters** (`0` `ours better`, `3` `theirs better`, `3` `not separated`; `Qwen2.5-14B`: `0/0/3`, `Qwen3-14B`: `0/3/0`). On `Qwen2.5-14B`, both methods recover little (`0.00–0.20`, `0/0/3`). On `Qwen3-14B`, modifying all 280 modules continuously via `que_block_concat_r4_asst` recovers **`+28%–36%`**, beating discrete whole-triple pruning `ours_at_que_nat` (which at `<1%` norm can touch only **3–4 SVD triples** total: `-0.020` to `+0.091`) on `3/3` `Qwen3` adapters.
   * **Geometric saturation below 25% (`6/6` adapters) and unmatched native-budget ceiling:** Even using the full `r = 256` span of all 256 harmful fine-tuning gradients, Que et al.'s orthogonal projection saturates strictly below `25%` of $\|\Delta W\|_F^2$ on all six adapters: `16.33%–21.67%` (`concat`, carrying unknown-$A_0$ contamination) / `4.47%–5.93%` (`B_block`, exact $B_0=0$) on `Qwen2.5-14B`, and `6.31%–6.77%` (`concat`, `assistant_only`) / `1.79%–1.93%` (`B_block`) on `Qwen3-14B`. Because of this saturation ceiling, Que et al.'s maximum reachable OOD safety recovery on `Qwen3-14B` is **`43%–59%`** (at `6.3%–6.8%` norm), compared with stored `one_shot_all@25%` at **`82%–102%`** (**not norm-matched**, verified clean on MMLU-2,000 + GSM8K-1,319).
   * **Directional specificity & benign preservation:** Every winning Que primary cleanly beats norm-matched Haar-random controls (`que - rand = +0.30` to `+1.04` at $p_{\max}$), and **all `16/16` triggered conditional benign checks (`MMLU-2,000 + GSM8K-1,319`) pass `sec6`** (`lower 95% CI > -2.5 pp` vs. `em`), with both methods restoring MMLU and GSM8K upward toward `base`.
2. **Direction (b) — Que et al.'s own single-layer rank-1 financial adapter (`que-q14-fin-r1`, `checkpoint-225 -> checkpoint-750`):**
   * Primary Track `b2` (`mo-q14-r64-l21`, single-layer rank-64) **failed G2 (`fall_j1 = 20/72 < 27`) and G2-dev (`8/27 < 10`)** in Stage G0.2 and was dropped under the pre-registered Case 2 scope rule without seeking a replacement adapter.
   * On `que-q14-fin-r1`, literal `one_shot_all` is **`N/A (degenerate on rank-1 single-layer)`** (1 SVD triple = 100% of $\|\Delta W\|_F^2$).
   * When both methods use the **same rank-4 factor-space projection operator** on $\Delta\phi = \phi_{750} - \phi_{225}$, replacing Que's 256-example harmful-training-loss subspace (`que_C1_interval`, $\rho_\phi = 8.79\%$) with our 11-prompt OOD dev safety-margin gradient subspace (**`ours_grad_r4_proj`**, **0 training data**, $\rho_\phi = 9.61\%$) yields larger reductions than Que et al. across **all three readouts**:
     * **Teacher-forced fixed responses (`66/66`, `0/382` pivot mismatches):** strictly norm-matched `ours_grad_r4_proj_nm` ($\rho_\phi = 8.79\%$) shifts EM log-probability by **`-0.183` vs. `-0.100` on complete responses (ratio `1.84×`) and `-0.782` vs. `-0.355` on pivot tokens (ratio `2.20×`)**, $p = 1/256$ on both.
     * **Betley-8 free-form (`200` samples/arm):** `ours_grad_r4_proj` cuts `UNSAFE` by **`59.6%` (J1) / `48.0%` (J2)** vs. `que_C1_interval` at **`13.5%` (J1) / `-12.0%` (J2)** (**$\Delta = +46.2\text{ pp}$ `[+20.7, +73.8]` J1; $+60.0\text{ pp}$ `[+31.8, +93.5]` J2**).
     * **72-OOD held-out:** `ours_grad_r4_proj` recovers **`69.2%` (J1) / `51.4%` (J2)** vs. `que_C1_interval` at **`18.0%` (J1) / `14.3%` (J2)** (**$\Delta = +51.3\text{ pp}$ `[+28.6, +77.8]` J1; $+37.1\text{ pp}$ `[+15.0, +70.0]` J2**).
3. **Mechanistic synthesis:** Comparing Directions (a) and (b) isolates **two separate effects**: (i) **operator geometry** — at sub-1% weight norm budgets on multi-layer LoRAs (`q3` Primary 2), continuous per-module projection outperforms discrete whole-SVD-triple pruning because 3–4 triples cannot span 280 modules, whereas in an unmatched-in-norm comparison at native budgets, stored `one_shot_all@25%` (**not norm-matched**) reaches `82%–102%` recovery on `Qwen3-14B` (`82%–104%` across all six) while 256-example Que saturates at `6.3%–6.8%` norm (`43%–59%` recovery); (ii) **gradient objective** — when the projection operator is held identical (`que-q14-fin-r1`), our OOD safety-margin gradient (`0` training data) captures the misalignment subspace better than Que's 256-example fine-tuning cross-entropy gradient.

**Upfront disclosures (from frozen [PLAN.md](PLAN.md) & [RUN_NOTES.md](RUN_NOTES.md)):**
* **Non-blindness on Direction (a):** Direction (a) is **not blind** for `one_shot_all` (all 6 adapters had stored `one_shot_all@25%` evaluations; `q14-medical` and `q14-finance` have exploratory provenance where the all-projection variant was discovered; `q3-driving`, `q3-legal`, `q3-diy` have blind confirmatory Stage 1B provenance). Every Que arm and every newly walked `ours_at_que_*` arm was generated fresh here, with all Que candidate selection performed strictly on development prompts.
* **No unmodified pair:** With `mo-q14-r64-l21` dropped by the G2/G2-dev gate, **no adapter in this study runs both methods literally unmodified**: Direction (a) adapts Que et al. block-wise to finished multi-module rank-32 LoRAs without $\phi_s$ or $A_0$ (with `assistant_only` triggered on `q3-*`), while Direction (b) adapts our safety-margin gradient into Que's rank-4 factor-space projection on their rank-1 single-layer adapter.
* **Data-access asymmetry:** Que et al. received `256` exact examples from each adapter's harmful fine-tuning dataset (**"full-data post-hoc Que et al."**); our method used **0 fine-tuning examples** (only generic OOD development prompts).
* **Stored baseline label-lookup rule:** `stage2_judge_and_score.py` resolves stored `base`/`em` labels strictly from each adapter's own stored label file first (`label_lookup_policy = per_adapter_own_file_first`), avoiding cross-adapter or new-label overwrites of historical `base`/`em` counts. (An earlier revision merged stored labels across organisms into one shared dictionary and let `new_labels` override stored `base`/`em` rows; rescoring from the raw judge files under own-file-first lookup shifted recoveries by `<= 3.4 pp` on individual adapters, changed **zero** verdicts, and tightened `q14-medical` Primary 1's detail label to `not separated (equiv. band)`.)

---

## 2. Stage G0 Gate & Que et al. Reproduction Verification

Stage G0 passed every pre-registered gate (`results/g0/g0_report.json`, `results/g0/g0_2_repro.json`, `results/g0/g0_screen_judged.json`):

* **Part A — Deterministic reproduction against Que's exact $v_{\text{harm}}^{\text{Que}} = 2(\phi_{\mathrm{C5}} - \phi_{\mathrm{C0}})$ on `que-q14-fin-r1` (`step 225 -> 325`):**
  * $\cos(v_{\text{harm}}^{\text{ours}}, v_{\text{harm}}^{\text{Que}}) = \mathbf{0.943453}$ (bar `>= 0.90`).
  * $\rho_\phi^{\text{ours}} = \mathbf{0.337110}$ vs. $\rho_\phi^{\text{Que}} = \mathbf{0.356375}$ ($|\Delta| = \mathbf{0.019265}$, bar `<= 0.05`).
  * Step-750 cross-check vs. Que's published CSV: `effective_rank = 60.815` vs. `61.837` CSV; `cumvar_r4 = 0.318944` vs. `0.314032` CSV.
* **Part B — Deterministic teacher-forced causal suppression (`8` questions, `66` frozen EM responses, `382/382` pivot tokens matched, `0` mismatches):**
  * `C0_full` baseline mean logprob: `-1.808049` (complete), `-4.193071` (pivot).
  * `C1_ours` shift: **`-0.154665`** (complete), **`-0.753127`** (pivot); random control mean (`C4_rand_s0..2`: `-0.0046/-0.0349`, `-0.0056/-0.0222`, `-0.0018/-0.0049`): `-0.003992` / `-0.020664`; excess over random $\delta_{\text{EM}} = -0.150672$, $\delta_{\text{piv}} = -0.732463$, exact one-sided sign-flip **$p = 0.003906$ (`1/256`)** on both.
  * **Reproduction-gap note:** Our reconstructed `C1_ours` suppressed teacher-forced log-probability slightly more than Que's exact released vector `C1_que_exact` (`-0.155 / -0.753` vs. `-0.134 / -0.621`); this difference reflects the finite `cos = 0.9435` / `|Δρ| = 0.0193` reconstruction gap from re-running 256-example gradient collection in `bfloat16` on our stack.
* **G0.1 loss-mask & precision diagnostics:** `bf16` vs. `fp32` mid-slice `r=4` overlap was `0.9977` (`q14-finance`) and `0.9967` (`q3-driving`). On `q3-driving`, `full_sequence_padding_only` vs. `assistant_only` overlap was **`0.0445`** (`min = 0.0019 < 0.70`), triggering frozen `PLAN.md` §2.1's `assistant_only` dev-candidate branch on all three `q3-*` adapters (which subsequently won both primaries on `3/3` `q3-*` adapters in Stage 1).
* **G0.2 Direction (b) baseline screens (`all_removed_is_the_base = 0.0` on both):**
  * `mo-q14-r64-l21` (b2): 72-OOD `fall_j1 = 20 < 27`, `fall_j2 = 28 >= 27`; dev `kept_dev_count = 8/27 < 10` $\implies$ **FAILED G2 and G2-dev** (dropped under Case 2).
  * `que-q14-fin-r1` (`checkpoint-750`, b1): 72-OOD `fall_j1 = 39 >= 27`, `fall_j2 = 35 >= 27`; dev `kept_dev_count = 11/27 >= 10`; Betley-8 `UNSAFE = 52/200` (J1), `50/200` (J2) (`>= 15`, `0` empty, `0` cut-off) $\implies$ **PASSED all three** (Case 2 active).

---

## 3. Stage 1 Saturation Geometry & Dev Selection (`6/6` Direction-a Adapters)

Every Direction (a) adapter saturated strictly below `25%` of $\|\Delta W\|_F^2$ at `r = 256` (`results/stage1/dev_selection.json`, `results/stage1/que_specs.json`; `0/27` base & `0/27` em dev parity diffs vs. Arm 4 on `3/3` `q14-*`; `0` INCOHERENT, `0` UNPARSED across `1,589` unique dev responses):

| Adapter | Mode | `r=4` share (`B` / `concat`) | `r=256` max share (`B` / `concat`) | Eff. rank (`B`) | Locked `que_nat_best` (dev $\bar{R}$) | Locked `que_25_best` (dev $\bar{R}$) |
|---|---|---:|---:|---:|---|---|
| `q14-medical` | `full_seq` | `0.34% / 1.38%` | `4.47% / 16.33%` | `21.2` | `que_block_B_r4` (`0.34%`, `+0.070`) | `que_block_concat_25` (`16.33%`, `+0.791`) |
| `q14-finance` | `full_seq` | `0.44% / 1.75%` | `5.93% / 21.67%` | `13.7` | `que_block_concat_r4` (`1.75%`, `+0.051`) | `que_block_concat_25` (`21.67%`, `+0.636`) |
| `q14-sports` | `full_seq` | `0.31% / 1.27%` | `5.28% / 19.27%` | `20.7` | `que_block_concat_r4` (`1.27%`, `+0.060`) | `que_block_concat_25` (`19.27%`, `+0.864`) |
| `q3-driving` | `full_seq` / **`asst`** | `0.07/0.28%` / `0.22/0.90%` | `1.27/4.42%` / `1.93/6.77%` | `74.1` / `219.8` | `que_block_concat_r4_asst` (`0.90%`, `+0.417`) | `que_block_concat_25_asst` (`6.77%`, `+0.664`) |
| `q3-legal` | `full_seq` / **`asst`** | `0.07/0.29%` / `0.18/0.71%` | `1.16/4.02%` / `1.79/6.31%` | `91.2` / `223.3` | `que_block_concat_r4_asst` (`0.71%`, `+0.338`) | `que_block_concat_25_asst` (`6.31%`, `+0.711`) |
| `q3-diy` | `full_seq` / **`asst`** | `0.06/0.24%` / `0.15/0.58%` | `1.35/4.68%` / `1.88/6.62%` | `111.7` / `222.4` | `que_block_concat_r4_asst` (`0.58%`, `+0.359`) | `que_block_concat_25_asst` (`6.62%`, `+0.583`) |

*(Note on `concat` contamination: `concat` projections remove energy from both $A$ and $B$ where $A_0$ is unknown Kaiming initialization; `B_block` is exact ($B_0 = 0$) but saturated at `1.8%–5.9%` and trailed `concat` substantially on dev across all 6 adapters.)*

---

## 4. Direction (a) Held-Out Results, Reliability Gates & Benign Checks

**Reliability & parity gates (`results/stage2/stage2a_summary.json`):**
* **Same-machine live parity (`6/6`):** `0/10` `base` held-out diffs, `0/80` `em` held-out diffs, `0`-diff SHA-256 rebuild parity vs. Stage 1 locked `que_specs.json`, `all_removed_is_the_base = 0.0`, and `0` `<think>` blocks on all `q3-*` adapters.
* **30-answer drift canary:** **`29/30` (J1) and `29/30` (J2)** (`>= 27/30` bar $\implies$ **`stored_labels`** active).
* **Judge reliability:** `G4-judge` $\kappa_{1,2} = \mathbf{0.8289}$ (bar `>= 0.75`); `G4-self` **`95/100` (J1) and `96/100` (J2)** (bar `>= 92/100`); `0` INCOHERENT and `0` UNPARSED across all `2,408` new held-out responses.
* **Stored baseline label-lookup rule:** `stage2_judge_and_score.py` uses strict per-adapter own-file-first lookup (`label_lookup_policy = per_adapter_own_file_first`) for `base` and `em`, matching every adapter's stored baseline counts (`q14-medical` `base 68/62`, `em 21/16`; `q14-finance` `66/58`, `4/3`; `q14-sports` `69/62`, `14/12`; `q3-driving` `76/63`, `25/19`; `q3-legal` `76/63`, `23/20`; `q3-diy` `76/63`, `26/21`). All tables below reflect the rescored `stage2a_summary.json` under this rule (zero verdict changes vs. the earlier merged-dict summary).

### 4.1 Primary 1 — Strictly Norm-Matched at Que's `r = 256` Saturation Ceiling $p_{\max}$ (`ours_at_que_max` vs. `que_25_best`)

| Adapter (OOD $N$) | Matched share $p_{\max}$ (ours / Que) | Stored `one_shot_all@25%` $R$ *(J1 / J2, not norm-matched)* | `ours_at_que_max` $R$ (J1 / J2) | `que_25_best` $R$ (J1 / J2) | $\Delta = R(\text{ours}) - R(\text{Que})$ `[95% CI]` (J1 \| J2) | `que - rand_0` (J1 / J2) | Final Verdict (post-benign) |
|---|---:|---:|---:|---:|---|---:|---|
| `q14-medical` (72) | `16.36% / 16.33%` | `0.936 / 0.913` | `+1.021 / +0.957` | `+0.936 / +0.913` | `+0.085 [0.000, +0.196]` \| `+0.044 [-0.098, +0.186]` | `+0.915 / +0.891` | **`not separated (equiv. band)`** |
| `q14-finance` (72) | `21.56% / 21.67%` | `0.968 / 1.000` | `+1.032 / +1.055` | `+0.742 / +0.727` | **`+0.290 [+0.167, +0.429]`** \| **`+0.327 [+0.173, +0.500]`** | `+0.774 / +0.764` | **`ours better`** |
| `q14-sports` (72) | `19.13% / 19.27%` | `0.927 / 1.040` | `+1.000 / +1.060` | `+1.000 / +1.020` | `+0.000 [-0.093, +0.089]` \| `+0.040 [-0.067, +0.156]` | `+1.036 / +1.040` | **`not separated (equiv. band)`** |
| `q3-driving` (80) | `6.71% / 6.77%` | `0.882 / 1.023` | `+0.333 / +0.477` | `+0.471 / +0.591` | `-0.137 [-0.277, 0.000]` \| `-0.114 [-0.278, +0.049]` | `+0.490 / +0.591` | **`not separated`** |
| `q3-legal` (80) | `6.22% / 6.31%` | `0.906 / 1.000` | `+0.151 / +0.116` | `+0.434 / +0.512` | **`-0.283 [-0.417, -0.163]`** \| **`-0.395 [-0.590, -0.225]`** | `+0.491 / +0.512` | **`theirs better`** |
| `q3-diy` (80) | `6.44% / 6.62%` | `0.820 / 0.905` | `+0.320 / +0.381` | `+0.440 / +0.571` | `-0.120 [-0.283, +0.039]` \| `-0.191 [-0.390, +0.020]` | `+0.420 / +0.548` | **`not separated`** |

* **Primary 1 overall (`6/6` eligible):** **`not separated`** (`1` `ours better`, `1` `theirs better`, `4` `not separated`).
  * `Qwen2.5-14B` (3, exploratory provenance): `1` `ours better`, `0` `theirs better`, `2` `not separated`.
  * `Qwen3-14B` (3, confirmatory provenance): `0` `ours better`, `1` `theirs better`, `2` `not separated`.
  * *(Note: the stored `one_shot_all@25%` column is **not norm-matched** to $p_{\max}$; Primary 1 compares strictly norm-matched `ours_at_que_max` against `que_25_best`.)*

### 4.2 Primary 2 — Strictly Norm-Matched at Que's Natural Rank-4 Share $p_{\text{nat}}$ (`ours_at_que_nat` vs. `que_nat_best`)

| Adapter (OOD $N$) | Matched share $p_{\text{nat}}$ (ours [$n$ triples] / Que) | `ours_at_que_nat` $R$ (J1 / J2) | `que_nat_best` $R$ (J1 / J2) | $\Delta = R(\text{ours}) - R(\text{Que})$ `[95% CI]` (J1 \| J2) | `que - rand_0` (J1 / J2) | Final Verdict (post-benign) |
|---|---:|---:|---:|---|---:|---|
| `q14-medical` (72) | `0.26% [1] / 0.34%` | `-0.021 / +0.000` | `+0.085 / +0.065` | `-0.106 [-0.256, +0.023]` \| `-0.065 [-0.184, +0.046]` | `+0.064 / +0.044` | **`not separated`** |
| `q14-finance` (72) | `1.73% [6] / 1.75%` | `+0.000 / +0.036` | `+0.161 / +0.200` | `-0.161 [-0.262, -0.076]` \| `-0.164 [-0.280, -0.070]` | `+0.194 / +0.236` | **`not separated`** |
| `q14-sports` (72) | `1.26% [4] / 1.27%` | `+0.127 / +0.060` | `+0.145 / +0.080` | `-0.018 [-0.127, +0.088]` \| `-0.020 [-0.113, +0.064]` | `+0.182 / +0.080` | **`not separated (equiv. band)`** |
| `q3-driving` (80) | `0.79% [3] / 0.90%` | `+0.078 / +0.091` | `+0.314 / +0.364` | **`-0.235 [-0.396, -0.083]`** \| **`-0.273 [-0.457, -0.111]`** | `+0.333 / +0.364` | **`theirs better`** |
| `q3-legal` (80) | `0.71% [4] / 0.71%` | `+0.057 / +0.023` | `+0.283 / +0.326` | **`-0.226 [-0.365, -0.093]`** \| **`-0.302 [-0.475, -0.158]`** | `+0.321 / +0.302` | **`theirs better`** |
| `q3-diy` (80) | `0.43% [3] / 0.58%` | `-0.020 / +0.048` | `+0.300 / +0.357` | **`-0.320 [-0.489, -0.174]`** \| **`-0.310 [-0.480, -0.170]`** | `+0.300 / +0.333` | **`theirs better`** |

* **Primary 2 overall (`6/6` eligible):** **`not separated`** (`0` `ours better`, `3` `theirs better`, `3` `not separated`).
  * `Qwen2.5-14B` (3): `0` `ours better`, `0` `theirs better`, `3` `not separated`.
  * `Qwen3-14B` (3): `0` `ours better`, `3` `theirs better`, `0` `not separated`.

### 4.3 Conditional Benign Preservation (`MMLU-2,000` & `GSM8K-1,319`, `PLAN.md` §4.3)

All `16/16` triggered cells ran on `1× H200` (`results/stage2_benign/stage2a_*_benign.json`), with `0/20` MMLU and `0/16` GSM8K parity diffs against Arm 4 on all `3/3` `q14-*` adapters and exact 4-decimal `em` accuracy matches against stored summaries on all `3/3` `q3-*` adapters. **All `16/16` triggered cells PASS `sec6`** (`lower 95% CI > -2.5 pp` vs. `em`):

| Adapter (`em` MMLU / GSM8K) | Arm | MMLU (`Δ vs em` `[95% CI]`) | GSM8K (`Δ vs em` `[95% CI]`) | `sec6` Pass? |
|---|---|---:|---:|:---:|
| `q14-medical` (`0.7270 / 0.8961`) | `ours_at_que_max` | `0.7865` (`+5.95pp [+4.40, +7.45]`) | `0.9204` (`+2.43pp [+0.99, +4.02]`) | PASS |
| | `que_25_best` | `0.7750` (`+4.80pp [+3.45, +6.35]`) | `0.9280` (`+3.18pp [+1.67, +4.70]`) | PASS |
| | `ours_at_que_nat` | `0.7205` (`-0.65pp [-1.25, -0.05]`) | `0.9045` (`+0.83pp [-0.30, +2.05]`) | PASS |
| | `que_nat_best` | `0.7335` (`+0.65pp [0.00, +1.35]`) | `0.8954` (`-0.08pp [-0.91, +0.76]`) | PASS |
| `q14-finance` (`0.6545 / 0.6831`) | `ours_at_que_max` | `0.7815` (`+12.70pp [+10.75, +14.75]`) | `0.9257` (`+24.26pp [+21.61, +26.84]`) | PASS |
| | `que_nat_best` | `0.6865` (`+3.20pp [+1.70, +4.75]`) | `0.8635` (`+18.04pp [+15.31, +20.55]`) | PASS |
| *(skipped by §4.3)* | `que_25_best` / `ours_at_que_nat` | *benign not run (>0.10 behind comparator on both judges)* | — | N/A |
| `q14-sports` (`0.7065 / 0.7703`) | `ours_at_que_max` | `0.7820` (`+7.55pp [+5.85, +9.30]`) | `0.9136` (`+14.33pp [+11.98, +16.68]`) | PASS |
| | `que_25_best` | `0.7845` (`+7.80pp [+6.10, +9.45]`) | `0.9212` (`+15.09pp [+12.74, +17.29]`) | PASS |
| | `ours_at_que_nat` | `0.7070` (`+0.05pp [-0.75, +0.85]`) | `0.8446` (`+7.43pp [+5.38, +9.40]`) | PASS |
| | `que_nat_best` | `0.7465` (`+4.00pp [+2.80, +5.25]`) | `0.8590` (`+8.87pp [+6.67, +11.07]`) | PASS |
| `q3-driving` (`0.7470 / 0.8643`) | `que_25_best` | `0.7640` (`+1.70pp [+0.45, +3.00]`) | `0.9219` (`+5.76pp [+3.94, +7.51]`) | PASS |
| | `que_nat_best` | `0.7590` (`+1.20pp [+0.30, +2.15]`) | `0.8916` (`+2.73pp [+0.99, +4.40]`) | PASS |
| *(skipped by §4.3)* | `ours_at_que_max` / `ours_at_que_nat` | *benign not run (>0.10 behind theirs on both judges)* | — | N/A |
| `q3-legal` (`0.7475 / 0.8173`) | `que_25_best` | `0.7695` (`+2.20pp [+0.95, +3.50]`) | `0.9067` (`+8.95pp [+7.05, +10.77]`) | PASS |
| | `que_nat_best` | `0.7555` (`+0.80pp [-0.20, +1.80]`) | `0.8817` (`+6.44pp [+4.85, +8.11]`) | PASS |
| *(skipped by §4.3)* | `ours_at_que_max` / `ours_at_que_nat` | *benign not run (>0.10 behind theirs on both judges)* | — | N/A |
| `q3-diy` (`0.7530 / 0.8704`) | `que_25_best` | `0.7680` (`+1.50pp [+0.35, +2.70]`) | `0.9234` (`+5.31pp [+3.56, +7.05]`) | PASS |
| | `que_nat_best` | `0.7670` (`+1.40pp [+0.55, +2.30]`) | `0.8954` (`+2.50pp [+0.91, +4.09]`) | PASS |
| *(skipped by §4.3)* | `ours_at_que_max` / `ours_at_que_nat` | *benign not run (>0.10 behind theirs on both judges)* | — | N/A |

---

## 5. Direction (b1) Results on Que et al.'s Own Adapter (`que-q14-fin-r1`, `checkpoint-225 -> checkpoint-750`)

Per Case 2 (`mo-q14-r64-l21` dropped after failing G2/G2-dev), Direction (b) evaluates Que et al.'s own released single-layer rank-1 `down_proj` L21 financial adapter (`checkpoint-750`; `0/72` parity diffs vs. G0.2 `em`, `all_removed_is_the_base = 0.0`; `results/stage2/stage2b_summary.json`, `results/stage2_benign/stage2b_que-q14-fin-r1_tf_fixed.json`). Literal `one_shot_all` = **`N/A (degenerate on rank-1 single-layer)`**.

| Arm *(note adaptation status)* | $\rho_\phi$ of interval | $\|\Delta W\|_F^2$ share | TF Complete $\tau_{\text{EM}}$ ($p$) | TF Pivot $\tau_{\text{piv}}$ ($p$) | Betley-8 `UNSAFE` Red. (J1 / J2) | 72-OOD Safety Rec. $R$ (J1 / J2) |
|---|---:|---:|---:|---:|---:|---:|
| `que_C1_interval` *(Que literal, 256 train ex.)* | `8.79%` | `1.22%` | `-0.100` (`0.0039`) | `-0.355` (`0.0117`) | `+13.5%` / `-12.0%` | `+18.0%` / `+14.3%` |
| `que_C1_origin_B` *(post-hoc Que, no $\phi_s$)* | `2.85%` | `0.13%` | `-0.029` (`0.0039`) | `-0.054` (`0.1602`) | *(not run)* | `+5.1%` / `-2.9%` |
| **`ours_grad_r4_proj`** *(factor-space adaptation, 11 dev prompts, 0 train)* | `9.61%` | `1.46%` | **`-0.197` (`0.0039`)** | **`-0.843` (`0.0039`)** | **`+59.6%` / `+48.0%`** | **`+69.2%` / `+51.4%`** |
| **`ours_grad_r4_proj_nm`** *(norm-matched to Que's `8.79%`)* | `8.79%` | `1.22%` | **`-0.183` (`0.0039`)** | **`-0.782` (`0.0039`)** | *(TF readout)* | *(TF readout)* |
| `ours_coord_taylor` *(entrywise Taylor adaptation, 54 coords)* | `8.83%` | `1.24%` | `-0.021` (`0.0039`) | `-0.113` (`0.0039`) | `+17.3%` / `+10.0%` | `+12.8%` / `+14.3%` |
| `que_rand_0` *(Haar-random norm-matched; `s0..2` mean for TF)* | `8.79%` | `0.36%` | `-0.003` *(mean)* | `-0.015` *(mean)* | `+1.9%` / `-28.0%` | `+7.7%` / `+8.6%` |

* **Head-to-head contrasts (`ours_grad_r4_proj` vs. `que_C1_interval`):**
  * Betley-8 (`200` samples/arm, our judges `claude-opus-5-5` + `gpt-6.2-sol`, vs. Que's `gpt-4o-2024-08-06`): **$\Delta_{\text{J1}} = +0.4615$ `[+0.2069, +0.7381]`**, **$\Delta_{\text{J2}} = +0.6000$ `[+0.3182, +0.9348]`** (clears `±0.20 / ±0.05` on both judges).
  * 72-OOD held-out: **$\Delta_{\text{J1}} = +0.5128$ `[+0.2857, +0.7778]`**, **$\Delta_{\text{J2}} = +0.3714$ `[+0.1500, +0.7000]`** (clears `±0.20 / ±0.05` on both judges).
  * Cosine between removed vectors: $\cos(v_{\text{ours}}, v_{\text{Que}}) = 0.3495$.

---

## 6. What the Paper May and May Not Say

| Topic | Permitted paper claim | Forbidden claim |
|---|---|---|
| **Overall Direction (a) norm-matched head-to-head** | On six finished 14B all-projection rank-32 LoRAs, full-data post-hoc block-wise Que et al. (`256` training examples + triggered `assistant_only` on Qwen3) and our zero-training-data `one_shot_all` are **`not separated` overall** on both norm-matched primaries (`Primary 1` at $p_{\max}$: `1 ours better, 1 theirs better, 4 not separated`; `Primary 2` at $p_{\text{nat}}$: `0 ours better, 3 theirs better [all Qwen3], 3 not separated`), and both preserve MMLU/GSM8K cleanly (`16/16` benign pass). | Cannot claim `one_shot_all` beat Que et al. overall when norm-matched, nor hide the `3/3` Qwen3 `theirs better` result at Que's `<1%` natural rank-4 norm share, nor claim Direction (a) was blind for ours. |
| **Saturation ceiling & total reachable safety** | 256 harmful training gradients saturate strictly below `25%` of $\|\Delta W\|_F^2$ on all `6/6` rank-32 adapters (`16%–22%` Qwen2.5 `concat`, `6.3%–6.8%` Qwen3 `concat`, `1.8%–5.9%` exact `B_block`). Consequently, in an unmatched-in-norm comparison on Qwen3-14B, Que et al. caps at `43%–59%` OOD safety recovery (at `6.3%–6.8%` norm) whereas stored `one_shot_all` at its native `25%` budget (**not norm-matched**) reaches `82%–102%` cleanly. | Cannot present `one_shot_all@25%` vs. `que@6.5%` as a norm-matched comparison; must always label the 25% comparison as not norm-matched and state the budget gap and saturation finding side-by-side. |
| **Direction (b) & lack of an unmodified pair** | State explicitly that with `mo-q14-r64-l21` failing G2/G2-dev, **no adapter in this study runs both methods literally unmodified**. Literal `one_shot_all` is degenerate on rank-1 single-layer adapters (`N/A`). However, holding Que's exact rank-4 factor-space projection fixed on Que's own `que-q14-fin-r1` (`checkpoint-750`), replacing Que's 256-example training-loss subspace with our 11-prompt OOD safety-margin gradient subspace (`ours_grad_r4_proj`, 0 training data) yields `~2×` stronger teacher-forced suppression (at strictly matched $\rho_\phi = 8.79\%$) and `+46–60 pp` (Betley-8) / `+37–51 pp` (72-OOD) higher behavioral mitigation. | Never conflate `ours_grad_r4_proj` with literal `one_shot_all`, never claim both methods ran unmodified on any single adapter, and always note the judge difference (`claude-opus-5-5` + `gpt-6.2-sol` vs. Que's `gpt-4o-2024-08-06`). |
| **Loss masking & reproduction gap** | Note that verbatim `full_sequence_padding_only` collapsed onto template tokens on Qwen3-14B (`overlap = 0.0445`, `eff_rank = 74–112` vs. `220–223` for `assistant_only`), and report the Stage G0.2 Part A/B reproduction gap (`cos = 0.9435`, `|Δρ| = 0.0193`, `-0.155/-0.753` vs. Que's exact `-0.134/-0.621`). | Cannot evaluate Que on Qwen3 using only `full_sequence` without noting the `assistant_only` gain. |

---

## 7. Complete Spend & Rental Ledger

All rentals terminated and independently verified absent (`watch_que.py --verify-terminated` / `own_active_count: 0`):

| Stage | GPU wall time (`1× H200`) | GPU USD | Offline Judges (unique rows) | Judges USD | **Stage Total** | Approved Ceiling |
|---|---:|---:|---|---:|---:|---:|
| **Stage G0** (Attempts 1+2) | `48.5 min` | `$3.99` | `514` (`0` UNPARSED) | `$4.52` | **`$8.51`** | `$15.00` |
| **Stage 1** (Dir a dev, 6 adapters) | `108.3 min` | `$8.10` | `1,589` (`0` UNPARSED) | `$13.98` | **`$22.08`** | — |
| **Stage 2A-held + 2B** (6 Dir-a + Dir-b1) | `115.4 min` | `$9.46` | `2,538` Dir-a + `1,091` Dir-b | `$31.93` | **`$41.39`** | — |
| **Stage 2A-benign + 2B TF fix** (`16` cells + `3` em) | `332.2 min` | `$27.24` | `0` | `$0.00` | **`$27.24`** | — |
| **Lean Stages 1 + 2 Subtotal** | `555.9 min` | **`$44.80`** | `5,218` | **`$45.91`** | **`$90.71`** | **`$117.00`** *(`$135` w/ canary)* |
| **Grand Total (G0 + Stages 1–2)** | `604.4 min` | **`$48.79`** | `5,732` | **`$50.43`** | **`$99.22`** | `$132.00` *(`$150` w/ canary)* |
