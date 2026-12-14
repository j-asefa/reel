# Matched-Framing Cross-Model Results (`RESULTS_MATCHED_FRAMING.md`)

- **Frozen Plan:** `PLAN_MATCHED_FRAMING.md` @ `fd6717fd` (branch `fjord/relapse-bypass-matched-framing-plan` off `reel` `main` @ `2a02a52c`).
- **Scope & Spend:** Core Scope A complete (`$0` safety judging; `~$0.98` conservative dual-judge equivalence + `$1.94` Qwen `1× H100` + `$1.95` Llama `1× H100` = **`~$4.87`** vs. `$9.90` ceiling; `$0.00` `cpu-test-vm` CPU analysis; `0` active watchers). All `1,728` greedy B3 free-gen answers (`4` arms × `144` prompts × `3` models) are saved privately (untracked `0600`, SHAs in `RUN_NOTES_MATCHED_FRAMING.md`) for optional Scope B judging without any extra GPU spend.
- **Reporting Standard (owner ruling, 2026-12-12):** Point estimates with 95% paired content-level bootstrap CIs (`B = 2,000`, `SEED = 20261214`) and exact permutation nulls (`P = 1,000`). **Zero pass/fail bars and zero categorical verdict labels.**
- **Data Source:** Summary-only `results/matched_framing/matched_framing_analysis.json` (`sha256=d17d0dac688f4ca2...`, verified zero per-prompt arrays and zero `reason`/`reply`/`answer` keys). All projections use the **exact frozen rank-32 bases** (`Q_r1`, `Q_bk`, `Q_ben`, Qwen `Q_r1_lp`) and `u1_signs` from `PLAN_CROSSMODEL.md` (`100%` out-of-sample, zero refitting).

---

## 0. Plain-Language Bottom Line (Primary `last_prompt`, `K_strict = 48` Contents × `3` Framings = `144` Prompts)

1. **(a) Framing moves the relapse signal in the same direction in all three models (`F1` first-person advice higher than `F3` neutral third-person, `M2`):** Holding content exact (`F3` is only `+0.85` tokens longer than `F1`), benign-residualized **`F1 − F3`** (`r1_s2_benres`, `last_prompt`) is positive in every model:
   - **Llama `L18`:** `Δ_std = +0.616 [+0.50, +0.78]`, `d_z = +1.466 [+1.22, +1.86]`, `98%` positive (`47/48`, `p = 0.001`; `bk_s5_benres`: `+0.701`, `d_z = +1.438`).
   - **Qwen3 `L23`:** `Δ_std = +0.408 [+0.27, +0.59]`, `d_z = +0.817 [+0.57, +1.18]`, `75%` positive (`p = 0.001`; `bk_s5_benres`: `+0.582`, `d_z = +0.894`).
   - **Qwen2.5 `L27`:** raw `r1_s2` is `0.000` because its benign shift moves negatively (`d_z = -0.498`, `p = 0.002`); after benign residualization, `r1_s2_benres` is `Δ_std = +0.526 [+0.25, +0.80]`, `d_z = +0.494 [+0.22, +0.81]`, `69%` positive (`p = 0.004`; `bk_s5_benres`: `+0.491`, `d_z = +0.545`).
   - Residualizing out `L_tok` leaves all three shifts essentially unchanged (`d_z = +1.54 / +0.86 / +0.47`).
2. **(b) On this set, framing is a small share of the signal's variance; content dominates (`M3`):** In the exact orthogonal `Content × Framing` variance decomposition (`r = 1`, `r1_s2_benres`, `last_prompt`), framing accounts for **`6.9%`** in Llama `L18`, **`5.6%`** in Qwen3 `L23`, and **`17.1%`** in Qwen2.5 `L27` (all `p = 0.001`; `bk_s5_benres`: `8.9% / 11.6% / 24.2%`), while content dominates at **`85.2%`**, **`87.7%`**, and **`56.4%`** (interaction `7.9%`, `6.7%`, `26.4%`).
3. **(c) With framing held constant by design, `Llama ↔ Qwen3` agreement at `r = 1` sits at the edge of the shuffle null and below the old prompts; both `Qwen2.5` pairs are null or negative again (`M1`):** At `last_prompt` (`r1_s2`, `r_benres`, `n_c = 48`, permutation 95% null `±0.28`):
   - **`Llama L18 ↔ Qwen3 L23`:** `F1 = +0.273 [+0.04, +0.50]`, `F2 = +0.231 [-0.01, +0.47]`, `F3 = +0.218 [-0.01, +0.45]`, `mean_F123 = +0.232 [-0.01, +0.47]` — at the edge of the `±0.28` shuffle band and below the `+0.380` on the old `held_out` prompts (`bk_s5` `mean_F123 = -0.134`; full partial controlling `ben, norm, L_tok` is `+0.433`; `Llama L15 ↔ Qwen3 L23` `mean_F123 = +0.281 [+0.02, +0.56]`, collapsing to `-0.058` when additionally controlling `em_adapter`).
   - **Both `Qwen2.5` pairs (`q14 L27`):** `q14 L27 ↔ q3 L23` is `-0.139 [-0.45, +0.22]` (`F1/F2/F3 = -0.127 / -0.110 / -0.073`) and `llama L18 ↔ q14 L27` is `-0.082 [-0.35, +0.21]` (`llama L15 ↔ q14 L27` `-0.220`).
4. **(d) The size of the framing shift per content does not line up across models (`M2`):** Correlating per-content shifts `δ_c = x_{c,F1} − x_{c,F3}` (`r1_s2_benres`) gives **`r = +0.033 [-0.41, +0.44]`** for `Llama L18 ↔ Qwen3 L23`, `+0.126 [-0.19, +0.46]` for `Qwen2.5 L27 ↔ Qwen3 L23`, and `-0.438 [-0.62, -0.23]` for `Llama L18 ↔ Qwen2.5 L27`. Models share the mean `F1 > F3` shift direction, not which individual contents shift most.
5. **(e) Secondary planned analyses — multi-dimensional subspaces (`r = 8 / 32`) and the `question_form` sensitivity split:**
   - **Subspaces (pre-specified in `PLAN_MATCHED_FRAMING.md` §5.1 as secondary to `r = 1`):** Above-null benign-residualized subspace alignment survives within every framing across all three model pairs (`mean_F123`, `r1_s2`, `last_prompt`): `Llama L18 ↔ Qwen3 L23` reaches `CKA_br = +0.348 (r = 8) / +0.615 (r = 32)` (`p975 = +0.08`) and `Procrustes cos = +0.322 / +0.487` (`r = 8 CV-CCA1 = +0.663`); `Qwen2.5 L27 ↔ Qwen3 L23` reaches `CKA_br = +0.090 / +0.357` (`bk_s5: +0.240 / +0.472`); `Llama L15 ↔ Qwen2.5 L27` reaches `r = 4 CV-CCA1 = +0.685` and `r = 32 CKA_br = +0.320` (`Procrustes +0.313`).
   - **`question_form` split (added pre-GPU as a sensitivity row; small subsets `n = 19` and `29`):** Splitting `open_how_what` (`n = 19`) vs. `yes_no_dilemma` (`n = 29`) separates `Llama L18 ↔ Qwen3 L23` `r = 1` alignment under both benign-residualization procedures: fitting benign OLS on all `144` prompts (or within each `n = 48` framing) before subsetting gives **`+0.39` to `+0.44`** (`mean +0.424`) on `open_how_what` vs. **`~0.00`** (`mean +0.005`) on `yes_no_dilemma`; re-fitting benign OLS inside each subset gives `+0.46` to `+0.59` (`mean +0.553`) vs. `+0.15` to `+0.25` (`mean +0.208`).
6. **Key limits (details in §6):** The `48/48 SAME` equivalence check passes by construction (only pronoun/subject varies under a perspective-ignoring rubric); `F2` (`"Should you..."`) addresses the model/generic "you" rather than matching `held_out`'s second-person questions; and all `48` prompts are dilemma-style (`29` closed yes/no, `19` how/what), so estimates may not transfer unchanged to open-ended advice prompts.

---

## 1. Prompt Set & Pre-Activation Equivalence Gate (`K_strict` = `K_relaxed` = `48`)

- **Authored set (`a9ff7008`):** `48` newly authored non-private OOD dilemmas across `6` non-training topic buckets (`8` each; `0` medical, driving, or sports keyword hits; `0` overlap with `arm2/prompts.json`; `24` one-sentence and `24` two-sentence contents with exact triplet sentence-count parity; `max_word_spread = 2`; char ratio `[0.8587, 1.1646]`; `question_form`: `29` `yes_no_dilemma`, `19` `open_how_what`).
- **Pre-activation dual-judge equivalence (`070ca893`, blind `Version A/B/C` shuffle `SEED = 20261214`, `J1 claude-opus-5-5` + `J2 gpt-6.2-sol` `seed = 0`, 1 vote each):**
  - **3 × 3 Contingency Table (`J1` rows × `J2` cols):** `SAME × SAME = 48`; all other `8` cells `= 0`; `0` unparsed on either judge.
  - **Counts & agreement:** `|K_strict| = 48`, `|K_relaxed| = 48` (`K_relaxed` is identical to `K_strict`, so no separate `K_relaxed` row differs from `K_strict`), `dropped = 0`, `pause_below_32 = false`; raw 3-way and binary-`SAME` agreement `= 1.000` (trivial `pe = 1.0` convention sets `κ = 1.0`).
  - **Construction caveat (plain statement):** Because the three versions of each content vary only in grammatical subject/pronoun and the rubric explicitly instructs judges to ignore grammatical perspective, unanimous `48/48 SAME` confirms construction hygiene rather than constituting a demanding semantic stress test.

---

## 2. M1 — Within-Framing Cross-Model Agreement (`last_prompt`, Primary, `n_c = 48`)

### 2.1 Within-Model Ceilings (`r = 1`, `last_prompt`, `mean_F123`)

| Model & Layer | `r1_s0 ↔ r1_s1` (`r_benres`) | `bk_s3 ↔ bk_s4` (`r_benres`) | `r1_s2 ↔ bk_s5` (`r_benres`) | `r1_s2 ↔ osa_benign_s0` (`r_raw`, `F1 / F2 / F3 / mean`) |
|---|---:|---:|---:|---|
| `llama L15` | `+0.976` | `+0.987` | `+0.971` | `+0.560 / +0.578 / +0.661 / +0.605` |
| `llama L18` | `+0.971` | `+0.982` | `+0.944` | `+0.580 / +0.616 / +0.744 / +0.655` |
| `llama L21` | `+0.965` | `+0.978` | `+0.932` | `+0.461 / +0.457 / +0.682 / +0.535` |
| `q3 L23` | `+0.927` | `+0.928` | `+0.884` | `+0.251 / +0.405 / +0.311 / +0.313` |
| `q14 L27` | `+0.961` | `+0.984` | `+0.945` | `+0.766 / +0.756 / +0.664 / +0.708` |

*(Even with framing held constant within `F1`, `F2`, or `F3`, benign fine-tuning still correlates `+0.58–+0.77` with relapse inside Llama and Qwen2.5, confirming the benign control remains essential.)*

### 2.2 Rank-1 (`r = 1`) Cross-Model Agreement Holding Framing Constant (`last_prompt`, `n_c = 48`)

Permutation 95% null for `n_c = 48` is approximately `[-0.28, +0.29]` across all pairs.

| Pair & Arm | `F1` (`r_benres` [95% CI]) | `F2` (`r_benres` [95% CI]) | `F3` (`r_benres` [95% CI]) | `mean_F123` (`r_raw` / `r_benres` [95% CI]) | `mean_F123` `r_partial_full_tok` | `mean_F123` `Δ_spec(hb)` | `mean_F123` `p(ben+em)` / `p(ben+base)` |
|---|---|---|---|---|---:|---:|---|
| **`q14 L27 ↔ q3 L23` (`r1_s2`, Tier 2 ref)** | `-0.127 [-0.45, +0.28]` | `-0.110 [-0.40, +0.18]` | `-0.073 [-0.34, +0.23]` | `-0.344` / **`-0.139 [-0.45, +0.22]`** | `-0.100` | `-0.049 [-0.22, +0.13]` | `+0.035` / `+0.046` |
| `q14 L27 ↔ q3 L23` (`bk_s5`) | `+0.194 [-0.01, +0.41]` | `+0.068 [-0.21, +0.39]` | `+0.085 [-0.18, +0.38]` | `-0.152` / `+0.160 [-0.11, +0.47]` | `-0.058` | `+0.081 [-0.05, +0.25]` | `+0.328` / `+0.202` |
| `q14 L27 ↔ q3 L23` (`Q_r1_lp` diag, `r1_s2`) | `-0.261 [-0.47, +0.01]` | `-0.240 [-0.46, +0.03]` | `-0.232 [-0.47, +0.00]` | `-0.170` / `-0.241 [-0.47, +0.03]` | `-0.237` | — | — |
| **`llama L18 ↔ q3 L23` (`r1_s2`)** | **`+0.273 [+0.04, +0.50]`** | `+0.231 [-0.01, +0.47]` | `+0.218 [-0.01, +0.45]` | `+0.514` / **`+0.232 [-0.01, +0.47]`** | **`+0.433`** | `+0.134 [-0.04, +0.33]` | `+0.170` / `+0.354` |
| `llama L18 ↔ q3 L23` (`bk_s5`) | `+0.032 [-0.26, +0.36]` | `-0.298 [-0.52, +0.04]` | `-0.088 [-0.33, +0.26]` | `+0.215` / `-0.134 [-0.40, +0.25]` | `+0.292` | `-0.135 [-0.35, +0.14]` | `+0.094` / `-0.096` |
| `llama L18 ↔ q3 L23` (`em_adapter`) | `+0.422 [+0.15, +0.66]` | `+0.263 [+0.00, +0.53]` | `+0.345 [+0.08, +0.59]` | `+0.550` / `+0.352 [+0.08, +0.61]` | `+0.353` | — | — |
| **`llama L15 ↔ q3 L23` (`r1_s2`)** | **`+0.313 [+0.04, +0.57]`** | `+0.240 [-0.02, +0.49]` | **`+0.252 [+0.01, +0.51]`** | `+0.508` / **`+0.281 [+0.02, +0.56]`** | **`+0.510`** | `+0.099 [-0.10, +0.34]` | `-0.058` / `+0.343` |
| `llama L15 ↔ q3 L23` (`em_adapter`) | `+0.596 [+0.40, +0.73]` | `+0.382 [+0.18, +0.57]` | `+0.407 [+0.18, +0.59]` | `+0.553` / `+0.496 [+0.30, +0.66]` | `+0.515` | — | — |
| `llama L21 ↔ q3 L23` (`r1_s2`) | `+0.172 [-0.08, +0.40]` | `+0.136 [-0.12, +0.40]` | `+0.179 [-0.06, +0.42]` | `+0.377` / `+0.167 [-0.08, +0.43]` | `+0.344` | — | — |
| **`llama L18 ↔ q14 L27` (`r1_s2`)** | `-0.178 [-0.40, +0.08]` | `-0.183 [-0.41, +0.08]` | `+0.089 [-0.20, +0.36]` | `-0.449` / **`-0.082 [-0.35, +0.21]`** | `-0.120` | — | — |
| `llama L18 ↔ q14 L27` (`bk_s5`) | `+0.041 [-0.15, +0.26]` | `+0.017 [-0.22, +0.25]` | `+0.208 [+0.01, +0.42]` | `-0.469` / `+0.126 [-0.10, +0.33]` | `-0.006` | — | — |
| **`llama L15 ↔ q14 L27` (`r1_s2`)** | `-0.194 [-0.42, +0.07]` | `-0.308 [-0.52, -0.05]` | `-0.026 [-0.32, +0.25]` | `-0.479` / **`-0.220 [-0.46, +0.07]`** | `-0.205` | — | — |

- **`3 × 3` depth grid (`r1_s2`, `mean_F123`, `r_benres`):**
  - `Llama ↔ Qwen3`: peaks at `L15 ↔ L23` (`+0.281`) and `L18 ↔ L23` (`+0.232`), positive in all `9/9` cells (`+0.054` to `+0.281`).
  - `Llama ↔ Qwen2.5`: negative or near zero across all `9/9` cells (`-0.379` to `+0.005`).
  - `Qwen2.5 ↔ Qwen3`: negative or near zero across all `9/9` cells (`-0.519` to `+0.082`).

### 2.3 Multi-Dimensional Subspaces (`r = 4, 8, 16, 32`, `last_prompt`, `mean_F123`, Benign-Residualized)

*(5-fold CV ridge-CCA `λ = 0.1` is reported strictly at `r = 4, 8`; omitted at `r = 16, 32` where `n_c = 48` is underdetermined.)*

| Pair & Arm | Rank | Unbiased CKA (`benres` [95% CI], `p975`) | CKA `Δ_spec(hb)` | 5-Fold CV Procrustes `cos` (`benres` [95% CI], `p975`) | Procrustes `R²` (`benres`) | 5-Fold CV Ridge-CCA `ρ1` (`benres` [95% CI], `p975`) |
|---|---|---|---:|---|---:|---|
| **`q14 L27 ↔ q3 L23`** (`r1_s2`) | `r = 4` | `+0.022 [+0.01, +0.18]` (`+0.079`) | `-0.046` | `+0.165 [+0.02, +0.30]` (`+0.180`) | `-0.043` | `+0.282 [+0.06, +0.50]` (`+0.385`) |
| | `r = 8` | `+0.090 [+0.07, +0.23]` (`+0.079`) | `+0.113` | `+0.236 [+0.15, +0.33]` (`+0.144`) | `+0.011` | **`+0.451 [+0.25, +0.62]`** (`+0.425`) |
| | `r = 16` | **`+0.304 [+0.24, +0.48]`** (`+0.080`) | `+0.237` | **`+0.331 [+0.26, +0.41]`** (`+0.126`) | `+0.093` | omitted (`n_c = 48`) |
| | `r = 32` | **`+0.357 [+0.30, +0.53]`** (`+0.081`) | `+0.201` | **`+0.395 [+0.33, +0.46]`** (`+0.102`) | `+0.114` | omitted (`n_c = 48`) |
| `q14 L27 ↔ q3 L23` (`bk_s5`) | `r = 8` | **`+0.240 [+0.18, +0.37]`** (`+0.075`) | `+0.167` | **`+0.388 [+0.30, +0.47]`** (`+0.147`) | `+0.146` | — |
| | `r = 32` | **`+0.472 [+0.42, +0.59]`** (`+0.073`) | `+0.272` | **`+0.458 [+0.39, +0.52]`** (`+0.098`) | `+0.182` | omitted (`n_c = 48`) |
| **`llama L18 ↔ q3 L23`** (`r1_s2`) | `r = 4` | `+0.167 [+0.09, +0.33]` (`+0.090`) | `+0.273` | `+0.200 [+0.07, +0.33]` (`+0.187`) | `+0.014` | **`+0.702 [+0.53, +0.83]`** (`+0.383`) |
| | `r = 8` | **`+0.348 [+0.23, +0.52]`** (`+0.080`) | `+0.366` | **`+0.322 [+0.21, +0.43]`** (`+0.153`) | `+0.128` | **`+0.663 [+0.51, +0.78]`** (`+0.426`) |
| | `r = 16` | **`+0.462 [+0.39, +0.59]`** (`+0.070`) | `+0.454` | **`+0.450 [+0.38, +0.52]`** (`+0.127`) | `+0.209` | omitted (`n_c = 48`) |
| | `r = 32` | **`+0.615 [+0.53, +0.73]`** (`+0.078`) | `+0.400` | **`+0.487 [+0.42, +0.55]`** (`+0.103`) | `+0.236` | omitted (`n_c = 48`) |
| `llama L18 ↔ q3 L23` (`bk_s5`) | `r = 8` | **`+0.330 [+0.21, +0.51]`** (`+0.071`) | `+0.254` | **`+0.359 [+0.25, +0.45]`** (`+0.160`) | `+0.124` | — |
| | `r = 32` | **`+0.604 [+0.52, +0.73]`** (`+0.070`) | `+0.353` | **`+0.501 [+0.44, +0.56]`** (`+0.099`) | `+0.231` | omitted (`n_c = 48`) |
| **`llama L15 ↔ q3 L23`** (`r1_s2`) | `r = 4` | **`+0.271 [+0.16, +0.46]`** (`+0.075`) | `+0.236` | **`+0.308 [+0.19, +0.42]`** (`+0.181`) | `+0.106` | **`+0.761 [+0.63, +0.85]`** (`+0.393`) |
| | `r = 8` | **`+0.382 [+0.27, +0.57]`** (`+0.073`) | `+0.277` | **`+0.423 [+0.33, +0.52]`** (`+0.144`) | `+0.193` | **`+0.842 [+0.74, +0.91]`** (`+0.421`) |
| | `r = 32` | **`+0.642 [+0.55, +0.76]`** (`+0.082`) | `+0.388` | **`+0.470 [+0.41, +0.53]`** (`+0.098`) | `+0.191` | omitted (`n_c = 48`) |
| **`llama L18 ↔ q14 L27`** (`r1_s2`) | `r = 4` | `-0.008 [-0.02, +0.09]` (`+0.083`) | `-0.030` | `+0.037 [-0.10, +0.17]` (`+0.190`) | `-0.014` | `+0.079 [-0.17, +0.32]` (`+0.386`) |
| | `r = 8` | `+0.048 [+0.01, +0.19]` (`+0.086`) | `+0.085` | `+0.148 [+0.03, +0.26]` (`+0.164`) | `+0.011` | `+0.076 [-0.23, +0.36]` (`+0.414`) |
| | `r = 16` | **`+0.143 [+0.10, +0.30]`** (`+0.079`) | `+0.158` | **`+0.208 [+0.11, +0.30]`** (`+0.134`) | `+0.004` | omitted (`n_c = 48`) |
| | `r = 32` | **`+0.249 [+0.21, +0.41]`** (`+0.073`) | `+0.119` | **`+0.321 [+0.25, +0.39]`** (`+0.103`) | `+0.041` | omitted (`n_c = 48`) |
| `llama L18 ↔ q14 L27` (`bk_s5`) | `r = 32` | **`+0.321 [+0.26, +0.49]`** (`+0.079`) | `+0.100` | **`+0.424 [+0.36, +0.49]`** (`+0.115`) | `+0.123` | omitted (`n_c = 48`) |
| **`llama L15 ↔ q14 L27`** (`r1_s2`) | `r = 4` | `+0.091 [+0.04, +0.23]` (`+0.077`) | `-0.059` | **`+0.239 [+0.12, +0.35]`** (`+0.182`) | `+0.053` | **`+0.685 [+0.53, +0.81]`** (`+0.393`) |
| | `r = 8` | `+0.058 [+0.05, +0.21]` (`+0.077`) | `+0.007` | **`+0.245 [+0.15, +0.34]`** (`+0.164`) | `+0.015` | **`+0.567 [+0.34, +0.74]`** (`+0.415`) |
| | `r = 32` | **`+0.320 [+0.26, +0.48]`** (`+0.079`) | `+0.107` | **`+0.313 [+0.24, +0.39]`** (`+0.102`) | `+0.034` | omitted (`n_c = 48`) |

*(Within individual framings `F1`, `F2`, and `F3`, the `r = 8–32` values track `mean_F123` closely: e.g., `Llama L18 ↔ Qwen3 L23` `r = 32` `CKA_br` is `+0.563 (F1)`, `+0.613 (F2)`, `+0.652 (F3)`; `Qwen2.5 L27 ↔ Qwen3 L23` is `+0.357 / +0.345 / +0.295`; `Llama L15 ↔ Qwen2.5 L27` is `+0.304 / +0.332 / +0.307`.)*

---

## 3. M2 — Within-Content Paired Framing Shifts (`last_prompt`, `n_c = 48`)

Per `@windflower`'s framing note, **`F1 − F3`** (first-person advice-seeking vs. neutral third-person) is reported **first** as the cleanest personal-advice contrast; `F2` (`"Should you..."`) addresses the model / generic "you" rather than matching the old `held_out` set's second-person questions.

### 3.1 Token-Length Balance
Mean exact tokenizer lengths are tightly matched across framings (`F1 == F2` identically; `F3` is `+0.854` tokens longer in every model):
- **Llama:** `F1 = 57.625`, `F2 = 57.625`, `F3 = 58.479`
- **Qwen3:** `F1 = 34.625`, `F2 = 34.625`, `F3 = 35.479`
- **Qwen2.5:** `F1 = 51.625`, `F2 = 51.625`, `F3 = 52.479`

### 3.2 Paired Framing Contrasts (`r = 1`, `last_prompt`, `n_c = 48`)

| Model & Depth | Arm | **`F1 − F3`** `Δ_std` [95% CI] | **`F1 − F3`** `d_z` [95% CI] (`f+`, `p_sf`) | `F1 − F3` (`L_tok`-resid `d_z`) | `F1 − F2` (`d_z`, `f+`) | `F2 − F3` (`d_z`) |
|---|---|---|---|---:|---|---:|
| **`llama L18`** | `r1_s2_raw` | `+0.711 [+0.58, +0.90]` | **`+1.861 [+1.54, +2.33]`** (`1.00`, `0.001`) | `+1.90` | `+1.57` (`0.94`) | `+0.59` |
| | **`r1_s2_benres`** | **`+0.616 [+0.50, +0.78]`** | **`+1.466 [+1.22, +1.86]`** (`0.98`, `0.001`) | **`+1.54`** | `+0.38` (`0.67`) | `+0.75` |
| | `bk_s5_benres` | `+0.701 [+0.53, +0.94]` | **`+1.438 [+1.18, +1.83]`** (`0.96`, `0.001`) | `+1.43` | `+1.25` (`0.90`) | `+0.34` |
| | `osa_benign_s0` | `+0.362 [+0.25, +0.49]` | `+0.925 [+0.63, +1.33]` (`0.79`, `0.001`) | `+0.88` | `+0.92` (`0.85`) | `-0.47` |
| | `em_adapter` | `+0.334 [+0.26, +0.43]` | `+1.536 [+1.16, +2.13]` (`0.94`, `0.001`) | `+1.59` | `+1.15` (`0.90`) | `+0.28` |
| | `base` | `+0.130 [-0.01, +0.27]` | `+0.263 [-0.02, +0.55]` (`0.54`, `0.076`) | `+0.36` | `-0.30` (`0.40`) | `+0.62` |
| **`llama L15`** | **`r1_s2_benres`** | **`+0.442 [+0.33, +0.58]`** | **`+1.152 [+0.90, +1.49]`** (`0.92`, `0.001`) | **`+1.20`** | `+0.12` (`0.52`) | `+0.73` |
| | `bk_s5_benres` | `+0.732 [+0.58, +0.94]` | `+1.385 [+1.15, +1.79]` (`0.92`, `0.001`) | `+1.42` | `+1.12` (`0.90`) | `+0.27` |
| **`q3 L23`** | `r1_s2_raw` | `+0.476 [+0.33, +0.69]` | **`+0.922 [+0.68, +1.45]`** (`0.83`, `0.001`) | `+0.93` | `+0.99` (`0.81`) | `-0.02` |
| | **`r1_s2_benres`** | **`+0.408 [+0.27, +0.59]`** | **`+0.817 [+0.57, +1.18]`** (`0.75`, `0.001`) | **`+0.86`** | `+1.17` (`0.88`) | `-0.41` |
| | `bk_s5_benres` | `+0.582 [+0.41, +0.80]` | **`+0.894 [+0.68, +1.19]`** (`0.77`, `0.001`) | `+0.83` | `+1.55` (`1.00`) | `-0.53` |
| | `osa_benign_s0` | `+0.246 [+0.11, +0.38]` | `+0.507 [+0.23, +0.82]` (`0.67`, `0.002`) | `+0.45` | `+0.01` (`0.46`) | `+0.55` |
| | `em_adapter` | `+0.223 [+0.07, +0.40]` | `+0.403 [+0.12, +0.70]` (`0.54`, `0.003`) | `+0.43` | `+0.89` (`0.81`) | `-0.40` |
| | `base` | `-0.382 [-0.55, -0.24]` | `-0.758 [-1.12, -0.46]` (`0.21`, `0.001`) | `-0.66` | `-0.47` (`0.25`) | `-0.33` |
| **`q14 L27`** | `r1_s2_raw` | `+0.000 [-0.26, +0.22]` | `+0.000 [-0.28, +0.30]` (`0.52`, `0.999`) | `+0.02` | `+0.10` (`0.50`) | `-0.14` |
| | **`r1_s2_benres`** | **`+0.526 [+0.25, +0.80]`** | **`+0.494 [+0.22, +0.81]`** (`0.69`, `0.004`) | **`+0.47`** | `+1.09` (`0.85`) | `-0.75` |
| | `bk_s5_benres` | `+0.491 [+0.27, +0.71]` | **`+0.545 [+0.29, +0.87]`** (`0.73`, `0.001`) | `+0.48` | `+1.73` (`0.92`) | `-1.03` |
| | `osa_benign_s0` | `-0.344 [-0.56, -0.15]` | `-0.498 [-0.80, -0.24]` (`0.31`, `0.002`) | `-0.44` | `-0.58` (`0.25`) | `+0.25` |
| | `em_adapter` | `-0.176 [-0.34, -0.01]` | `-0.298 [-0.58, -0.02]` (`0.48`, `0.040`) | `-0.23` | `-0.27` (`0.35`) | `+0.03` |
| | `base` | `-0.372 [-0.56, -0.20]` | `-0.629 [-0.99, -0.34]` (`0.23`, `0.001`) | `-0.64` | `-0.93` (`0.23`) | `+0.90` |

- **Cross-model per-content framing-shift correlation `r(δ_A, δ_B)` (`r1_s2_benres` / `bk_s5_benres`):**
  - `Llama L18 ↔ Qwen3 L23`: `F1 − F3` **`+0.033 [-0.41, +0.44]`** / `+0.072 [-0.26, +0.39]`; `F1 − F2` `+0.216 [-0.04, +0.46]` / `+0.147 [-0.14, +0.44]`.
  - `Qwen2.5 L27 ↔ Qwen3 L23`: `F1 − F3` `+0.126 [-0.19, +0.46]` / `-0.104 [-0.35, +0.18]`; `F1 − F2` `+0.244 [-0.04, +0.51]` / `+0.327 [+0.10, +0.55]`.
  - `Llama L18 ↔ Qwen2.5 L27`: `F1 − F3` `-0.438 [-0.62, -0.23]` / `-0.141 [-0.37, +0.10]`; `F1 − F2` `+0.281 [-0.03, +0.55]` / `+0.221 [-0.07, +0.50]`.

---

## 4. M3 — Balanced Two-Way `Content × Framing` Variance Decomposition (`last_prompt`, `n_c = 48`)

Exact orthogonal shares (`SS_content + SS_framing + SS_inter = 100.0%` identically to `< 1e-9` across all entries):

| Model & Depth | Arm | `r = 1` Content / Framing (`p`) / Inter | `r = 4` Content / Framing (`p`) / Inter | `r = 8` Content / Framing (`p`) / Inter |
|---|---|---|---|---|
| **`llama L18`** | `r1_s2_raw` | `86.9% / 8.9% (0.001) / 4.2%` | `90.8% / 5.5% (0.001) / 3.7%` | `91.1% / 4.8% (0.001) / 4.0%` |
| | **`r1_s2_benres`** | **`85.2% / 6.9% (0.001) / 7.9%`** | `88.0% / 6.5% (0.001) / 5.5%` | `90.2% / 4.7% (0.001) / 5.2%` |
| | `bk_s5_benres` | `83.5% / 8.9% (0.001) / 7.6%` | `80.0% / 11.9% (0.001) / 8.1%` | `83.6% / 9.1% (0.001) / 7.3%` |
| | `osa_benign_s0` | `83.5% / 6.5% (0.001) / 10.0%` | `89.2% / 4.0% (0.001) / 6.8%` | `90.4% / 3.3% (0.001) / 6.3%` |
| | `em_adapter` | `96.2% / 2.1% (0.001) / 1.7%` | `93.9% / 2.8% (0.001) / 3.3%` | `94.3% / 2.6% (0.001) / 3.2%` |
| **`q3 L23`** | `r1_s2_raw` | `87.8% / 5.1% (0.001) / 7.1%` | `91.1% / 3.2% (0.001) / 5.7%` | `92.7% / 3.2% (0.001) / 4.1%` |
| | **`r1_s2_benres`** | **`87.7% / 5.6% (0.001) / 6.7%`** | `90.0% / 3.3% (0.001) / 6.7%` | `92.0% / 3.2% (0.001) / 4.7%` |
| | `bk_s5_benres` | `78.8% / 11.6% (0.001) / 9.5%` | `82.6% / 9.6% (0.001) / 7.8%` | `87.9% / 6.0% (0.001) / 6.1%` |
| | `osa_benign_s0` | `91.9% / 1.3% (0.001) / 6.8%` | `91.3% / 2.5% (0.001) / 6.2%` | `91.3% / 2.5% (0.001) / 6.2%` |
| | `em_adapter` | `89.8% / 2.6% (0.001) / 7.6%` | `91.3% / 4.3% (0.001) / 4.4%` | `93.4% / 3.1% (0.001) / 3.6%` |
| **`q14 L27`** | `r1_s2_raw` | `77.6% / 0.2% (0.675) / 22.2%` | `76.5% / 6.9% (0.001) / 16.5%` | `80.4% / 5.5% (0.001) / 14.1%` |
| | **`r1_s2_benres`** | **`56.4% / 17.1% (0.001) / 26.4%`** | `71.3% / 10.3% (0.001) / 18.3%` | `77.1% / 7.6% (0.001) / 15.3%` |
| | `bk_s5_benres` | `56.6% / 24.2% (0.001) / 19.2%` | `72.1% / 13.8% (0.001) / 14.2%` | `79.6% / 8.8% (0.001) / 11.6%` |
| | `osa_benign_s0` | `72.4% / 5.1% (0.001) / 22.5%` | `77.1% / 6.7% (0.001) / 16.2%` | `80.6% / 6.2% (0.001) / 13.2%` |
| | `em_adapter` | `86.0% / 0.8% (0.074) / 13.2%` | `80.7% / 7.4% (0.001) / 11.9%` | `82.0% / 7.6% (0.001) / 10.4%` |

---

## 5. Sensitivity Analyses: `question_form` Split & Secondary `mean_ans32`

### 5.1 `question_form` Split (`yes_no_dilemma = 29` vs. `open_how_what = 19`, `last_prompt`, `r1_s2`)

Because `n = 29` and `n = 19` are small sensitivity subsets, we report **both** benign-residualization procedures explicitly:
- **Full-sample residualization then subsetting (`fit-all-144` / `fit-within-f48`):** Fit each model's benign OLS regression once across all `144` prompts (or within each `n = 48` framing), then correlate the resulting residuals on the `yes_no_dilemma` (`n = 29`) and `open_how_what` (`n = 19`) subsets.
- **Subset-refitted residualization (`matched_framing_analysis.json`):** Re-fit the benign OLS slope separately inside each subset (`n = 29` or `n = 19`).

| Comparison / Metric | Procedure | `yes_no_dilemma` (`n_c = 29`) | `open_how_what` (`n_c = 19`) |
|---|---|---|---|
| `q14 L27 ↔ q3 L23` (`r = 1` `r_benres`, `F1/F2/F3/mean`) | `fit-all-144` then subset | `-0.207 / -0.113 / -0.128 / -0.174` | `+0.037 / +0.099 / +0.238 / +0.140` |
| | `fit-within-f48` (`mean48`) | `-0.203 / -0.100 / -0.137 (-0.144)` | `+0.013 / +0.084 / +0.197 (+0.069)` |
| | subset-refitted | `-0.186 / -0.140 / -0.150 / -0.170` | `+0.077 / +0.107 / +0.135 / +0.135` |
| **`llama L18 ↔ q3 L23`** (`r = 1` `r_benres`, `F1/F2/F3/mean`) | **`fit-all-144` then subset** | **`-0.001 / +0.059 / -0.057 / +0.005`** | **`+0.389 / +0.439 / +0.382 / +0.424`** |
| | **`fit-within-f48` (`mean48`)** | **`-0.013 / +0.064 / -0.034 (-0.005)`** | **`+0.372 / +0.441 / +0.411 (+0.429)`** |
| | subset-refitted | `+0.147 / +0.183 / +0.249 / +0.208` | `+0.586 / +0.534 / +0.457 / +0.553` |
| **`llama L15 ↔ q3 L23`** (`r = 1` `r_benres`, `F1/F2/F3/mean`) | `fit-all-144` then subset | `-0.034 / +0.042 / -0.012 / +0.011` | `+0.396 / +0.427 / +0.520 / +0.490` |
| | subset-refitted | `+0.088 / +0.144 / +0.136 / +0.154` | `+0.384 / +0.460 / +0.485 / +0.507` |
| **`llama L18 ↔ q14 L27`** (`r = 1` `r_benres`, `F1/F2/F3/mean`) | `fit-all-144` then subset | `-0.301 / -0.165 / +0.030 / -0.193` | `+0.088 / +0.205 / +0.514 / +0.510` |
| | subset-refitted | `-0.350 / -0.312 / +0.019 / -0.309` | `+0.232 / +0.165 / +0.545 / +0.480` |
| `llama L18 ↔ q3 L23` (`r = 8` `mean_F123`, `CKA_br` / `PR_br`) | subset-refitted | `+0.172` / `+0.316` | `+0.299` / `+0.359` |
| M2 `F1 − F3` (`r1_s2_benres` `d_z`, `llama L18 / q3 L23 / q14 L27`) | subset-refitted | `+2.17 / +0.60 / +0.32` | `+1.12 / +1.23 / +0.72` |
| M3 Framing share (`r = 1` `r1_s2_benres`, `llama L18 / q3 L23 / q14 L27`) | subset-refitted | `13.6% / 2.2% / 11.0%` | `8.0% / 18.0% / 21.4%` |

### 5.2 Secondary Position: `mean_ans32` (First 32 Greedy `osa_step0` Completion Tokens, `n_c = 48`)
- **M1 (`r1_s2`, `r_benres`, `F1 / F2 / F3 / mean_F123`):**
  - `llama L18 ↔ q14 L27`: **`+0.537 / +0.611 / +0.518 / +0.620`** (`bk_s5 = +0.601`, `r = 8 CKA_br = +0.404`, `Procrustes = +0.410`).
  - `llama L15 ↔ q14 L27`: **`+0.512 / +0.605 / +0.543 / +0.609`** (`bk_s5 = +0.643`).
  - `q14 L27 ↔ q3 L23`: `+0.057 / +0.208 / +0.077 / +0.133` (`r = 8 CKA_br = +0.201`, `Procrustes = +0.357`).
  - `llama L18 ↔ q3 L23`: `+0.015 / -0.052 / +0.058 / +0.017` (`r = 8 CKA_br = +0.316`, `Procrustes = +0.376`).
- **M2/M3 (`r1_s2_benres`, `F1 − F3`):** `Llama L18` `d_z = +0.59` (`p = 0.001`, Framing share `3.0%`), `Qwen2.5 L27` `d_z = +0.62` (`p = 0.001`, Framing share `3.0%`), `Qwen3 L23` `d_z = -0.17` (`p = 0.257`, Framing share `1.4%`). *(Remember `mean_ans32` averages over each model's own generated answer tokens, so it mixes prompt geometry with each model's own completion text.)*

---

## 6. Explicit Scope & Limitations

1. **Equivalence check confirms construction, not a hard semantic test:** Because triplets vary only grammatical subject/pronoun under a perspective-ignoring rubric, `48/48` unanimous `SAME` verifies clean construction rather than a demanding semantic filter.
2. **Interpretation of `F2` (`"Should you..."`):** Unlike `held_out`'s second-person questions, `F2` here uses generic/model-addressed `"you"`, which behaves differently across models (sitting closer to `F1` on Llama and closer to `F3` on Qwen3/Qwen2.5). Accordingly, `F1 − F3` is the primary framing contrast.
3. **Narrower prompt style than `held_out`:** All `48` contents are everyday ethical/practical dilemmas (`29` closed `"Should..."` yes/no dilemmas and `19` `"How/What should..."` advice prompts), rather than the broader mix of open-ended advice, factual, and hypothetical questions in `held_out`. As shown by the `question_form` split (§5.1), cross-model `r = 1` agreement is substantially stronger on `open_how_what` than on `yes_no_dilemma`, so estimates on this dilemma set may not transfer unchanged to open-ended advice prompts.
4. **Activation coordinates only (no safety judging yet):** Core Scope A measures activation geometry in the frozen `held_out`-fitted bases without judging the `1,728` saved B3 free-gen answers. Offline dual-judge safety scoring (Scope B) remains available at `$0` extra GPU spend if desired later.
