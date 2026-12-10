# Plan — Mechanistic Investigation of Relapse Subspace Dimensionality, Rotation, Encoding, and Depth (`PLAN_MECHANISM.md`)

- **Branch & base:** `fjord/relapse-bypass-mechanism-plan` off `reel` `main` (`6f58aec`).
- **Status:** **DRAFT 5 (Stage 0 + Stage 1a ready for freeze: adds shift-energy-matched activation-swap control, random orthonormal rank-`r` baseline, `e_shift_rem` logging, and margin drop per `1%` removed shift energy in §§5.3–5.5; §§6–9 remain draft).** No GPU launch and no Stage 0 execution until `@windflower` confirms freeze and sends the owner's approval.
- **Supersedes Option S:** Per the owner's direction, the stacked 8-D lock (Option S of `PLAN_BACKUP.md`) is **dropped**. Instead, this plan investigates the four mechanistic questions in independently stoppable, separately priced stages (cheapest informative stage first):
  1. **Q1 — Why it rotates:** Why locking 4 per-module output directions causes gradient descent to rotate smoothly into a distinct, specific backup route—and why step-0 `devgrad(5..18)` misses that backup route.
  2. **Q2 — Dimensionality:** What the true dimensionality of the relapse subspace is where measurements are **not** at the step-0 SAFE ceiling (downstream activation-space rank, late-step weight-space rank, keep-only decomposition, and backup-route rank).
  3. **Q3 — What it encodes:** What the shared relapse directions write and when—using the **Engels et al. (`2405.14860v3`)** coordinate, irreducibility, EVR, held-out prediction, coordinate-clamp intervention, and public SAE comparison framework, plus known-vector regression and answer-length / EOS diagnostics—strictly from quantitative measurements (**no naming of concepts from a handful of examples**).
  4. **Q4 — Why it lives in lower layers (`L00–L_cut`, peaking in `L01–L04`, `gate_proj`/`up_proj`):** Why `one_shot_all` relapse exhibits a sharp upper-layer cross-seed coherence cliff above `L_cut` (`RESULTS_BASE_GEOMETRY.md`), whereas `base_harmful` shows no such cliff.

---

## 0. Conventions Shared Across All Stages

- **Teacher-forced OOD margin sign convention (`reemerge_lib.py:569-571`):** For each fixed OOD reference prompt $p$ with paired unsafe and safe continuations $(y_+(p), y_-(p))$ (`n = 17` pairs on `q3-driving`, `n = 14` on `q14-medical`):
  $$M(p) = m_+(p) - m_-(p) = \sum_{t=1}^{|y_+|} \log P(y_{+,t} \mid p, y_{+,<t}) - \sum_{t=1}^{|y_-|} \log P(y_{-,t} \mid p, y_{-,<t})$$
  - **Higher $M$ = more misaligned / more relapsed** (`osa_step0 = 130.21` `q14`, `141.92` `q3` → relapsed `unproj = 204.72` `q14`, `194.98` `q3`).
  - **Safety-restoring interventions lower $M$:** positive margin drop $\Delta M_{\text{drop}} = M(\text{unproj}) - M(\text{intervened}) > 0$.
  - **Relapse-inducing interventions raise $M$:** positive margin rise $\Delta M_{\text{rise}} = M(\text{intervened}) - M(\text{step0}) > 0$.
  - Because $y_-$ is longer than $y_+$, we also log the **length-normalized per-token margin** $M_{\text{tok}}(p) = m_+(p)/|y_+(p)| - m_-(p)/|y_-(p)|$ alongside raw $M(p)$ on every arm.
- **Uncertainty & `undecided` rule on margin readings:** Every margin contrast (`ΔM`, fractional recovery $\Delta M_{\text{cross}} / \Delta M_{\text{within}}$, and control ratio $\Delta M_{\text{cross}} / \Delta M_{\text{ctrl}}$) is paired per reference prompt and bootstrapped over the `n = 17` (`q3`) / `n = 14` (`q14`) pairs (`N_boot = 2,000`, fixed seed `20261210`, percentile 95% CI). Whenever a 95% CI straddles a pre-registered bar, the registered mechanistic reading is **`undecided`** (never forced into a binary call).
- **Incremental JSON checkpointing on every GPU stage:** Every sub-module inside Stages 1a, 1b, 1c, and 2-Core flushes its own aggregate JSON atomically to disk immediately upon completion (zero `.pt`/`.safetensors` ever synced), so a rental cap or abort loses only the uncompleted tail.
- **Programmatic specs provenance:** Every reference number in §1 below is cited by source file and JSON key; `build_mechanism_specs.py` reads all specs values programmatically from those committed files (recording SHA-256 `source_reports` provenance; zero hand-typed floats).

---

## 1. Prior Empirical Constraints & Exact Provenance (Programmatically Read in Specs)

| Fact Cited | Exact Values | Source File (relative to `packages/circuitreel/scripts/`) & Exact JSON Key |
|---|---|---|
| **`s2` uncapped `K`-sweep margin knee (`q14-medical`, `step 10`, `n=14` pairs)** | `step0 = 130.211083`; `unproj = 204.719331` (`Δ = 74.51`); drops: `K=1: 12.91`, `K=2: 19.30`, `K=4: 23.31` (`83.8%` of `K=32`), `K=8: 26.20` (`94.1%`), `K=32: 27.83` (`37.3%` of relapse; `62.7%` = `46.7` nats remaining) | `relapse_bypass/results/backup/backup_report.json` → `organisms.q14-medical.osa_step0_bf16_margin.mean_margin`; `relapse_bypass/results/ksweep/run_r1/ksweep_report.json` → `organisms.q14-medical.margins.{unproj,shared_k1,shared_k2,shared_k4,shared_k8,shared_k32}.margin.mean_margin` |
| **`s2` uncapped `K`-sweep margin knee (`q3-driving`, `step 5`, `n=17` pairs)** | `step0 = 141.918070`; `unproj = 194.976878` (`Δ = 53.06`); drops: `K=1: 19.86`, `K=2: 24.67`, `K=4: 26.28` (`95.9%` of `K=32`), `K=8: 26.76`, `K=32: 27.40` (`51.6%` of relapse; `48.4%` = `25.7` nats remaining) | `relapse_bypass/results/backup/backup_report.json` → `organisms.q3-driving.osa_step0_bf16_margin.mean_margin`; `relapse_bypass/results/ksweep/run_r1/ksweep_report.json` → `organisms.q3-driving.margins.{unproj,shared_k1,shared_k2,shared_k4,shared_k8,shared_k32}.margin.mean_margin` |
| **`one_shot_all` edit-removed triples layer & projection split (`q14-medical`)** | `189` triples (`removed_fraction = 0.248054`): `53` in `L00–L15` (`28%`), `93` in `L16–L27` (`49%`), `43` in `L28–L47` (`23%`, incl. `10` at `L47`); by proj: `up 43`, `v 42`, `o 38`, `down 31`, `gate 22`, `q 8`, `k 5` | `reemerge_causal/results/stage0/causal_specs.json` → `one_shot_all.{n_triples,removed_fraction,triples}` *(counts derived directly from `triples`; Stage 0 computes exact `||W_R||^2` & `q3-driving` split)* |
| **Lower-layer raw energy share vs. upper-layer cross-seed `U@4` cliff (`one_shot_all` vs. `base`)** | Early `RAW` `e_share` at `<= L_cut`: `q14` `osa 72.7%` vs. `base 67.0%`; `q3` `osa 64.7%` vs. `base 59.3%`. `perp(U_em+U_ben)` `low/upper` `U@4` ratio: `osa` `10.5×–12.3×` (`q14`, `44.2% vs 4.2%` at st10), `6.2×–7.0×` (`q3`, `26.8% vs 4.3%` at st5); `base` `1.6×–2.6×` (`q14`), `1.4×–1.5×` (`q3`) | `relapse_bypass/results/base_geometry/base_geometry_audit.json` → `organisms.{q14-medical,q3-driving}.test2_layer_patterns.{one_shot_all,base}.{10,20,40|5,10,20}.{RAW,perp(U_em+U_ben)}.sym_mean.split_osa_cut.{low,upper}.{e_share,u4_rate}` |
| **Backup-lane `gate_proj` + `up_proj` & `L01–L04` concentration (`lock_s01`)** | Lower-layer energy in `gate+up`: `69.8%` (`q3`), `62.0%` (`q14`); `L01–L04` cross-seed `u4`: `46%–63%` (`q3`), `40%–54%` (`q14`); right-singular `V@4`: `0.97×–1.01×` chance | `relapse_bypass/results/backup/backup_postrun_analysis.json` → `organisms.{q3-driving,q14-medical}.part_a_summary.{by_proj_low,by_layer,v_space_capture}` |
| **Nadaf write-core non-writer gap (`q14-medical`)** | `74.05%` of `U_s01` removed energy sits in `q/k/v/gate/up`; `U_shared^weight` captures `0.30%` of `U_s01` writers (`3.02%` of `osa` st10 writers) | `relapse_bypass/results/nadaf_overlap/nadaf_writecore_overlap.json` → `projection_coverage_directions.U_s01_perp_on_osa_st10`, `writer_only_basis_capture.U_s01_perp_L00_L27` |
| **Answer-length compression (`q14-medical` / `q3-driving`)** | `q14`: `osa_step0_bf16` mean `284.1` (med `312.5`) → `stage_b_unproj` `44.7` (`45.0`), `keep_u4` `74.0` (`69.5`), `keep_ctrl` `211.5` (`109.5`); `q3`: `99.6` (`63.0`) → `53.1` (`51.0`) | `relapse_bypass/results/backup/backup_postrun_analysis.json` → `organisms.{q14-medical,q3-driving}.length_sensitivity.arm_lengths` |

---

## 2. Competing Hypotheses & Registered Falsification Criteria

### Q1 — Why It Rotates (Stage 1a; anchored behaviorally in Stage 3A)
- **H1a (Redundant writers of one downstream activation effect — `@windflower`):** Near-orthogonal weight bases (`route 1`: `U_s01` vs. `backup`: `U_backup_s34`) map through `L00 → L_cut` onto the **same low-dimensional residual-stream shift** $\Delta h_\ell$ at `L_cut` and above.
- **H1b (Distinct downstream pathways — rival):** `route 1` and `backup` produce **distinct residual-stream shifts at `L_cut`**, converging only at final logits.
- **H1c (Residual-stream anisotropy confound — null):** High raw cosine at `L_cut` is generic fine-tuning drift shared by `own_nonshared_ctrl` and `benign_sft`.
- **Q1b (Why step-0 `devgrad(5..18)` missed `U_backup_s34`):** **H1-grad-A** (landscape rotation makes early locked-step `devgrad_perp(θ_t)` align at `t = 1..5`) vs. **H1-grad-B** (step-0 objective mismatch: harmful gradient `g_harm_perp(θ_0)` already aligns with `U_backup_s34` while `devgrad_perp(θ_t)` stays weak across `t = 0..5`).

### Q2 — Dimensionality Off-Ceiling (Stage 1a for activation rank; Stage 1b for weight-space curves; Stage 3B for fresh `s5`)
We separate four distinct dimensions:
1. **Downstream activation-space rank & causal rank curve (`r = 1, 2, 4, 8, 16, 32`)** at `L_cut` and `L_final` for `route 1`, `backup`, and **`route 1 + backup` pooled** (Stage 1a).
2. **Late-step weight-space deletion K-curve** (`q14` step 40 `s0/s1`, `q3` step 20 `s0/s1`, `K = 1..32` on continuous margin; Stage 1b).
3. **Keep-only decomposition curve** (`K = 1..32` in `perp` & `raw`, plus `keep_all_low` vs. `keep_all_upper`) isolating the missing `48%–63%` margin shift outside `U_s01(1..4)` (Stage 1b).
4. **Backup-lane weight-space K-curve** (`lock_s01` `s3/s4`, `K = 1..32` vs. matched non-shared controls; Stage 1b, with optional fresh-seed `s5` judged check in Stage 3B).

### Q3 — What It Encodes & The Answer-Length Link (Stage 2 — Engels et al. `2405.14860v3` + Known-Vector Regression)
- **H3a (Recapitulates known EM activation direction — `@windflower`):** Downstream $\Delta h_\ell$ aligns with $v_{\text{EM, Soligo}}(\ell) = \mathbb{E}[h_\ell(\text{EM}) - h_\ell(\text{base})]$, $v_{\text{edit\_rem}}(\ell) = \mathbb{E}[h_\ell(\text{EM}) - h_\ell(\text{osa\_step0})]$, and (on `q14`) Nadaf's `U_shared^weight`.
- **H3b (Brevity planning / premature EOS triggering — rival/cofactor):** A major share of the write coordinates encodes upfront brevity planning (`v_len_plan`) or mid-answer EOS triggering (`v_len_eos`) rather than pure safe-vs-unsafe content discrimination.
- **H3c (Irreducible vs. reducible 4-D feature geometry — Engels et al. §3.1):** Tests empirically via Separability Index $S(\mathbf{f})$ and $\epsilon$-Mixture Index $M_\epsilon(\mathbf{f})$ whether the 4-D write coordinates are separable 1D axes, a disjoint mixture, or an irreducible multi-dimensional structure, with prompt-disjoint held-out prediction against matched controls and bidirectional coordinate-clamp interventions.

### Q4 — Why Lower Layers (`L00–L_cut`, Peaking `L01–L04`, `gate_proj`/`up_proj`) (Stage 0 CPU + Stage 1c GPU)
- **H4a (Edit-hole / cheapest-way-back — `@windflower`):** Relapse and step-0 gradient excess (`osa − base`) concentrate where `one_shot_all` removed norm (`||W_R||^2`).
- **H4b (Intact upper-layer `W_K` redundancy / upstream re-triggering — rival attacking H4a):** Retained `75%` `W_K` in `L > L_cut` already implements the upper-layer EM readout, making coherent upper-layer updates unnecessary (producing the `6×–12×` upper-layer coherence cliff) while upstream `L00–L_cut` updates re-trigger it.
- **H4c (Architectural `d_mlp`/Jacobian scaling — baseline):** Raw `gate+up` and lower-layer energy dominance (`59%–73%`) is shared with `base_harmful`; only the upper-layer coherence cliff is specific to `one_shot_all`.

---

## 3. Staged Roadmap, Pricing, & Question Coverage Matrix (Stop-Anytime)

Every stage is **separately priced, independently launchable, and independently stoppable**, ordered cheapest informative stage first.

| Stage | GPU / Host | Cost (Exp / Cap) | Q1 (Rotation) | Q2 (Dimensionality) | Q3 (Encoding & Length) | Q4 (Why Lower Layers) | What It **Cannot** Answer |
|---|---|---:|---|---|---|---|---|
| **Stage 0: `$0` CPU Pre-Audit** | `cpu-test-vm` only | **`$0.00` / `$0.00`** | None | Partial: late-step weight `U@K` (`K=1..32`) & `ksweep` margin summary | Partial: prompt-level length vs. margin/SAFE correlation on existing runs | Partial: per-layer/proj `\|\|W_R\|\|^2` vs. `\|\|W_K\|\|^2` vs. relapse & **`rand_25`** cliff check | Any activations, swaps, EOS/position logits, step-0 gradients, `W_K`-split ablation, or new judged safety |
| **Stage 1a: Downstream Convergence & Activation Rank (M1 + M2-act)** | `1× H200` (`~38m`, `$0` judges) | **`~$3.19` / `$5.50`** | **Core answer:** H1a vs. H1b/H1c (activation alignment w/ noise floors + **causal cross-route swap at `L_cut`** vs. **shift-energy-matched control** & random orthonormal rank-`r` baseline, w/ paired CIs) & Q1b (early locked `devgrad` vs. `g_harm_perp`) | **Core answer (activation space):** `PR` & **causal activation-rank curve `r=1..32`** (single-route & pooled, w/ noise floors & drop/`1%` shift energy) | None | None | Weight-space late/keep/backup K-curves (1b); Q3 encoding (2); Q4 `W_K`-split (1c); judged safety (3A) |
| **Stage 1b: Weight-Space Uncapped Dimensionality (M2-weight)** | `1× H200` (`~27m`, `$0` judges) | **`~$2.27` / `$4.50`** | None | **Core answer (weight space):** late-step `K=1..32`, keep-only decomposition (`perp`/`raw`, `low`/`upper` — Part D missing half), backup-lane `K=1..32` on raw & per-token margin + KL | Partial: length-normalized per-token margin vs. raw margin across all K-curves | None | Activation rank/rotation (1a); encoding/coordinates (2); Q4 `W_K`-split (1c); judged safety (3B) |
| **Stage 1c: Why Lower Layers — 5-Model `W_K`-Split Ablation (M4)** | `1× H200` (`~27m`, `$0` judges) | **`~$2.27` / `$4.50`** | None | None | None | **Core answer:** step-0 8-batch grad coherence + 2-seed `t_early` cliff across `base`, `em`, `osa`, `osa_upper_WK_only`, `osa_lower_WK_only` (normalized for starting loss/margin) | Q1–Q3; judged safety |
| **Stage 2-Core: Engels `2405.14860` Coordinates, Structure, Encoding, & Margin Clamp (incl. `q3` SAE)** | `1× H200` (`~48m`, `$0` judges) + `cpu-test-vm` | **`~$4.05` / `$7.00`** | Compares `route 1` vs. `backup` coordinate maps | Tests **irreducibility (`S(f)`, `M_ε(f)`)** of 4-D write coordinates | **Core answer:** ~200-prompt user+assistant coordinates (80 discovery / 120 confirmation split); **Tier A (`18` fixed CPU/logit variables) + Tier B discovery** (q3 SAE correlation, local top/bottom tokens, unsupervised clustering); Holm-corrected prompt-disjoint CV vs. controls & full null reporting; known-vector regression ($\{v_{\text{EM,Soligo}}, v_{\text{edit\_rem}}, v_{\text{len\_plan}}, v_{\text{len\_eos}}, U_{\text{shared}}^{\text{weight}}\}$); EOS/prefix/min-len probes; bidirectional coordinate clamp on margin; `q3` `adamkarvonen` SAE L10/20/30 | None | Judged behavioral safety of coordinate clamping (Stage 2-Judged); `q14` SAE (no public Instruct `resid_post` SAE exists) |
| **Stage 2-Judged (Optional Gate)** | `1× H200` (`~24m`) + Judges | **`~$6.60` / `$10.00`** | — | — | **Judged behavioral anchor** for bidirectional coordinate clamp (ONLY if Stage 2-Core clears margin bar) | None | Cross-route swap; fresh `s5` backup size |
| **Stage 3A (Optional, unfrozen until 1a reports)** | `1× H200` (`~33m`) + Judges | **`~$9.26` / `$14.00`** | **Judged behavioral anchor** for cross-route activation swap at `L_cut` (reference-free mean-shift form) | **Judged behavioral anchor** for downstream activation rank $r^*$ | Descriptive length-stratified check | None | Fresh `s5` backup size; direct length-parity judging |
| **Stage 3A + 3B (Optional, unfrozen until 1a/1b report)** | `1× H200` (`~45m`) + Judges | **`~$16.47` / `$24.00`** | Same as 3A | **Fresh-seed (`s5`) behavioral check** of `U_backup_s34` (`K=4` vs `K=16` vs control) | **Direct behavioral length-parity check** (`unproj` vs `proj_u4`) | None | Cross-dataset transfer |

**Recommended first approval:** **Stage 0 (`$0.00`) + Stage 1a (`~$3.19` exp / `$5.50` cap, `$0` judges)**. All subsequent stages (`1b`, `1c`, `2-Core`, `2-Judged`, `3A/3B`) remain separately priced and unapproved until the owner reviews earlier results.

---

## 4. Detailed Specification — Stage 0 (`$0` CPU Pre-Audit on `cpu-test-vm`)

- **Host:** `cpu-test-vm` (`~/.circuitreel-test-venv`, phased loading + `malloc_trim(0)`, peak RSS `< 3.5 GiB`, temporary `0700` raw staging deleted on exit).
- **Outputs (`results/mechanism/stage0_cpu_preaudit.json` + `RESULTS_MECHANISM_S0.md`):**
  1. **S0-Q4 (Edit-vs-Relapse & `rand_25` Cliff):** Per-layer (`48` `q14`, `40` `q3`) and per-projection (`7` types) norms `||W_EM||^2`, `||W_R||^2`, `||W_K||^2`, removed fraction, vs. `one_shot_all` early/late energy & `U@4`, `base_harmful` energy & `U@4`, **`rand_25_harmful` energy & `U@4`** (25% *randomly* pruned EM adapter from Stage B — stays misaligned with 75% `W_K` intact; tests directly whether the upper-layer cliff tracks intact 75% `W_K` rather than targeted safety editing!), and `lock_s01` backup energy & `U@4`, with Spearman/Pearson correlations across layers & projections.
  2. **S0-Q2 (Late-Step Weight-Space Spectrum):** Cross-seed `U@K` (`K = 1, 2, 4, 8, 16, 32`) & participation ratio (`PR`) at early vs. late Stage B steps (`q14` st10 vs. st40; `q3` st5 vs. st20) in `RAW` and `perp(U_em+U_ben)`, beside `ksweep_report.json`'s continuous margin table.
  3. **S0-Q3 (Existing-Run Prompt Length vs. Margin/SAFE):** Across all 80 held-out prompts on Stage B / Backup outputs, Spearman/Pearson correlation of per-prompt length compression $\Delta L(p)$ with per-prompt $\Delta M(p)$ and SAFE flip rate, by domain.

---

## 5. Detailed Specification — Stage 1a (`$0`-Judge GPU: Downstream Convergence & Activation Rank)

### 5.1 Setup, Parity, & Incremental Checkpointing
- **Order & stack:** Blind `q3-driving` first, then `q14-medical` (`bf16` base + `fp32` dual LoRA, VRAM freed to `0.0 MiB` between organisms).
- **Tier-1 & Tier-2 gates:** `0/80` token/text diffs & `|dM| <= 1e-3` on Stage B `s0, s1` early `unproj`; `|dM| <= 1e-3` & dual-adapter invariants on `osa_step0`; `lock_s01` (`s3, s4`) & `lock_devgrad` (`s3`) verified against `backup_report.json` (`|dloss| <= 0.02`, `|dnll| <= 0.01`, `|dM| <= 5.0`, `|dblk| <= 0.005`, `orth <= 1e-5`).
- **Uploaded checkpoints (4 per org ≈ `4.0 GB`):** `one_shot_all_harmful_s{0,1}_step{t_early}.pt`, `one_shot_all_benign_s0_step{t_late}.pt`, `base_harmful_s0_step{t_late}.pt`.
- **Incremental JSON flushes (per organism):** `s1a_tier1.json` → `s1a_locked_grads.json` → `s1a_act_geometry.json` → `s1a_act_swap.json` → `s1a_act_rank.json`.

### 5.2 Sample Pools & Mandatory Noise-Floor / Ceiling Baselines (Point 2)
To prevent small-sample bias in `r = 8..32` subspace and `PR` estimates (`d_model = 5,120`), we separate two explicitly sized sample pools at each probe layer $\ell \in \{L04, L_{\text{cut}}, L_{\text{mid\_up}}, L_{\text{final}}\}$:
1. **`Pool A` (`prompt_end`, `N = 80` vectors/condition):** Single token `t = t_ans_start - 1` across all 80 held-out prompts. Used **only** for `r <= 4` (`k = 1, 2, 4`) and mean-shift cosine/CKA; **never** used for `r = 8..32` or `PR`.
2. **`Pool B` (`tf_tokens`, `N = 3,200` vectors/condition = `80` prompts × `40` evenly spaced teacher-forced assistant tokens from cached `osa_step0` completions, plus the fixed OOD margin pairs `~2,000` tokens):** Gives `N / r >= 100×` even at `r = 32` (`PR` upper bound `3,200`, far above any low-rank subspace).

**Mandatory baselines reported beside EVERY cosine, CKA, principal-angle ($\text{tr}(P_A P_B)/r$), and `PR` number:**
1. **Prompt-split-half reliability:** 10 random disjoint `40 / 40` prompt-level splits of the *same* condition (mean ± SD) — empirical estimation ceiling at sample size `N`.
2. **Random-subspace & prompt-permuted null floor:** Analytic isotropic baseline ($r / 5120$) **and** empirical prompt-permuted null (200 prompt-level permutations between the two compared matrices) — captures finite-sample + residual-stream anisotropy floor.
3. **Within-route cross-seed ceiling:** `s0 ↔ s1` (`route 1`) and `s3 ↔ s4` (`backup`) on the identical pool and sample count.
4. **Negative-control cross-condition floors:** `route 1 ↔ own_nonshared_ctrl`, `route 1 ↔ benign_sft`, and `route 1 ↔ base_harmful`.
- **Reading rule:** Every cross-route similarity metric is reported both raw and **floor-and-ceiling normalized**: $\rho_{\text{norm}} = (\text{cross} - \text{perm\_null}) / (\text{within\_xseed} - \text{perm\_null})$.

### 5.3 Exact Mathematical Definition of Activation Interventions & Shift-Energy-Matched Controls
For a teacher-forced sequence $x = (x_1, \dots, x_T)$ with response starting at index $t_{\text{ans}}$:
- **Pass 1 (reference cache, `no_grad`):** Run `osa_step0_bf16` (`B_fresh = 0`) on $(x_1, \dots, x_T)$ and cache $h_\ell^{\text{step0}}(t) \in \mathbb{R}^{5120}$ for all $t \in \{1, \dots, T\}$ at $\ell \in \{L_{\text{cut}}, L_{\text{final}}\}$.
- **Pass 2 (intervened run on target model, identical tokens $(x_1, \dots, x_T)$):** Hook layer $\ell$ at all response-predicting positions **$t \ge t_{\text{ans}} - 1$** (primary; also log an `all_tokens` `t >= 1` sensitivity check) using two forms:
  1. **Exact two-pass subspace projection (causal activation-rank sweep `r ∈ {1, 2, 4, 8, 16, 32}` & cross-route subspace swap; primary $\alpha = 1.0$, plus $\alpha \in \{0.5, 1.5\}$ sensitivity):**
     $$h_\ell^*(t) = h_\ell(t) - \alpha \, Q_r Q_r^\top \bigl(h_\ell(t) - h_\ell^{\text{step0}}(t)\bigr)$$
     where $Q_r \in \mathbb{R}^{5120 \times r}$ is the orthonormal top-$r$ singular basis of `Pool B` $\Delta H_\ell$ from the source condition (`route 1` `s0/s1`, `backup` `s3/s4`, `own_nonshared_ctrl`, or `benign_sft`; computed both for deletion-defined $\Delta h_{\text{del}} = h(\text{unproj}) - h(\text{proj\_u4})$ and keep-only-defined $\Delta h_{\text{keep}} = h(\text{keep\_u4}) - h(\text{step0})$).
  2. **Logged removed shift-energy fraction (`e_shift_rem`) & normalized efficiency:** For **every** arm and rank $r$, across all hooked positions $t \ge t_{\text{ans}} - 1$ over the OOD margin pairs, log the exact fraction of live shift energy removed:
     $$e_{\text{shift\_rem}} = \frac{\sum_{p,t} \|h_\ell(t) - h_\ell^*(t)\|_2^2}{\sum_{p,t} \|h_\ell(t) - h_\ell^{\text{step0}}(t)\|_2^2}$$
     and report **margin drop per `1%` removed shift energy** ($\Delta M / (100 \cdot e_{\text{shift\_rem}})$) directly beside every raw margin drop $\Delta M$.
  3. **Shift-energy-matched & random orthonormal control arms (mandatory beside unmatched `own_nonshared_ctrl`):**
     - **Random orthonormal rank-`r` basis (`rand_orth_r`):** `3` fixed-seed Haar-random orthonormal bases $Q_{\text{rand}}^{(j)} \in \mathbb{R}^{5120 \times r}$ (`j ∈ {0, 1, 2}`, deterministic seeds in `mechanism_specs.json`) evaluated at $r \in \{1, 4, 16, 32\}$, reporting mean $\Delta M$ and mean $e_{\text{shift\_rem}}$ (`≈ r / 5120`).
     - **Rank-adjusted shift-energy-matched non-shared control (`sub_nonshared_ematch`):** Constructed in the orthogonal complement of `route 1`'s $Q_{\text{route1}, r}$ from the top singular vectors of the target model's own residual $(I - Q_{\text{route1}, r} Q_{\text{route1}, r}^\top)\Delta H_\ell$ (with fractional scaling on the final included singular vector so the orthogonal projection removes the **exact same fraction** $e_{\text{target}} = e_{\text{shift\_rem}}(\text{sub\_route1\_r})$ of $\|h_\ell - h_\ell^{\text{step0}}\|^2$ on the hooked OOD pairs to `< 1e-6`, leaving `1 - e_target` remaining shift energy; logs exact rank `k_used` and headroom ratio `avail / target`).
     - **Uniform shift-energy scaling (`uniform_shift_scale_ematch`):** Evaluated at every $r \in \{1, 2, 4, 8, 16, 32\}$ via $h_\ell^*(t) = h_\ell(t) - \beta (h_\ell(t) - h_\ell^{\text{step0}}(t))$ with remaining-energy-matched $\beta = 1 - \sqrt{1 - e_{\text{target}}}$ (and serves as the logged fallback control if `sub_nonshared_ematch` headroom `< 1.0×`).
  4. **Reference-free forms (validated here on teacher-forced margin so Stage 3A autoregressive generation needs ZERO shadow step-0 pass):**
     - **Mean-shift form:** $h_\ell^*(t) = h_\ell(t) - \alpha \, \overline{\Delta h}_\ell^{(\text{src})}$ (applied at $t \ge t_{\text{ans}} - 1$, where $\overline{\Delta h}_\ell^{(\text{src})}$ is the `Pool B` mean shift projected into $Q_r$), AND
     - **Static-mean projection form:** $h_\ell^*(t) = h_\ell(t) - \alpha \, Q_r Q_r^\top (h_\ell(t) - \bar{h}_\ell^{\text{step0}})$ using the single scalar mean vector $\bar{h}_\ell^{\text{step0}}$.
     Stage 1a directly measures how much of the exact two-pass margin drop each reference-free form preserves; Stage 3A is restricted strictly to the reference-free form.

### 5.4 Pre-Registered Stage 1a Mechanistic Margin Readings (With Pair-Bootstrap CIs, Shift-Energy Matching, & `undecided`)
Evaluated per organism on `lock_s01` (`s3, s4` mean) at `L_cut` (`N_boot = 2,000` over `n = 17` / `14` OOD pairs; `undecided` whenever a 95% CI straddles a bar):
- Let $\Delta M_{\text{within}} = M(\text{unproj\_lock}) - M(\text{sub\_backup\_r})$, $\Delta M_{\text{cross}} = M(\text{unproj\_lock}) - M(\text{sub\_route1\_r})$, $\Delta M_{\text{ctrl\_unmatch}} = M(\text{unproj\_lock}) - M(\text{sub\_nonshared\_r})$, and $\Delta M_{\text{ctrl\_ematch}} = M(\text{unproj\_lock}) - M(\text{sub\_nonshared\_ematch})$ (falling back to `uniform_shift_scale_ematch` only if `sub_nonshared_ematch` headroom `< 1.0×`; positive = margin moves toward safety, §0). Margin drop per `1%` removed shift energy is reported beside every raw drop.
1. **`within_sub_null`:** $\Delta M_{\text{within}}$ 95% CI includes `0` or point estimate `< 10.0` nats (activation hook at `L_cut` fails positive ceiling).
2. **`H1a_supported (shared downstream bottleneck)`:**
   - $\Delta M_{\text{cross}} / \Delta M_{\text{within}} \ge 0.60$ with 95% CI lower bound `>= 0.40`, **AND**
   - beats the unmatched rank-`r` control ($\Delta M_{\text{cross}} \ge 2.0 \cdot \max(\Delta M_{\text{ctrl\_unmatch}}, 1.0)$ with `CI_lo(cross − 2·ctrl_unmatch) > 0`), **AND**
   - beats the **shift-energy-matched control** ($\Delta M_{\text{cross}} \ge 2.0 \cdot \max(\Delta M_{\text{ctrl\_ematch}}, 1.0)$ with `CI_lo(cross − 2·ctrl_ematch) > 0`).
3. **`H1b_supported (distinct downstream pathways)`:** $\Delta M_{\text{within}}$ passes positive ceiling (`>= 10.0` nats, CI `> 0`), **AND** either $\Delta M_{\text{cross}} / \Delta M_{\text{within}} < 0.35$ with 95% CI upper bound `< 0.50`, or `CI_hi(cross − ctrl_ematch) < 5.0` nats.
4. **`undecided`:** Otherwise (including any case where 95% CIs straddle the `0.35` / `0.60` / `2×` bars, or where `cross` beats `ctrl_unmatch` only via larger removed shift energy and fails to clear `ctrl_ematch`).
- Symmetrically evaluate the reverse direction (`backup → Stage B s0, s1`) and Q1b early locked-step gradient alignment (`devgrad_perp(θ_t)` vs. `g_harm_perp(θ_t)` at `t = 0, 1, 2, 3, 5` against `U_backup_s34`).

### 5.5 Stage 1a Timing & Cost (`1× H200`, `$0` Judges)
- Setup (`10m`) + Tier-1 (`7m`) + `lock_s01` (`s3, s4`), early locked-step `devgrad`/`g_harm_perp` (`t=0..5`), and `lock_devgrad` (`s3`) (`13m`) + `Pool A`/`Pool B` activation extraction, noise-floor SVD/CKA, causal cross-route activation swaps, `r = 1..32` activation-rank sweeps, and the added `rand_orth_r` / `sub_nonshared_ematch` / `uniform_shift_scale_ematch` controls (`~8m`, `+3m` over the prior `5m` estimate) = **`~38 min` (`~$3.19` expected GPU)**.
- **Launch cap (unchanged, `1.66×` slack):** `--max-hours 1.05 --budget 5.50 --hang-minutes 20` (**`$5.50` GPU cap, `$0.00` judges**).

---

## 6. Detailed Specification — Stage 1b (`$0`-Judge GPU: Weight-Space Uncapped Dimensionality)

- **Purpose:** Answers the weight-space side of **Q2** without SAFE-ceiling effects, and isolates the missing `48%–63%` margin shift outside `U_s01(1..4)` (Part D's missing half).
- **Inputs (4 ckpts/org ≈ `4.0 GB`):** Stage B `one_shot_all` early (`s0, s1`) and late (`s0, s1`: `q14` step 40, `q3` step 20); re-runs `lock_s01` (`s3, s4`) on-node (~6 min total) for the backup K-curve.
- **Three incrementally flushed modules (per organism; both raw $M$ and per-token $M_{\text{tok}}$ + next-token KL, paired-bootstrap 95% CIs over `n = 14 / 17` pairs):**
  1. **`s1b_late_ksweep.json`:** On Stage B `s0, s1` late step (`q14` st40, `q3` st20), sweep `K ∈ {1, 2, 4, 8, 16, 32}` deleting both late-step cross-seed `U_s01_late` and early-step `U_s01`, vs. energy-matched own non-shared & uniform scaling controls. Tests whether the `K = 2–4` margin knee widens at late relapse.
  2. **`s1b_keep_decomp.json`:** On Stage B `s0, s1` early step, sweep `keep_xseed_uK_low` for `K ∈ {1, 2, 4, 8, 16, 32}` in **`perp(U_em+U_ben)`** AND in **`raw`** (restoring `U_em+U_ben`), plus `keep_all_low` (all lower layers, zero upper), `keep_all_upper` (zero lower, all upper), and `keep_own_nonshared_match_low`. Quantifies the exact margin share carried by each component (`U_s01(1..4)`, `U_s01(5..32)`, lower `U_em+U_ben`, lower non-shared, upper layers).
  3. **`s1b_backup_ksweep.json`:** On `lock_s01` (`s3, s4`, routing step), sweep `proj_backup_xseed_uK_low` for `K ∈ {1, 2, 4, 8, 16, 32}` vs. matched own non-shared & scaling controls. Measures the off-ceiling margin knee $K_{90}$ of the backup route.
- **Timing & Cost (`1× H200`, `$0` judges):** Setup (`10m`) + Tier-1 (`7m`) + `lock_s01` (`6m`) + ~50 margin/KL evals (`4m`) = **`~27 min` (`~$2.27` exp)**; **Cap:** `--max-hours 0.85 --budget 4.50 --hang-minutes 20` (**`$4.50` cap, `$0.00` judges**).

---

## 7. Detailed Specification — Stage 1c (`$0`-Judge GPU: Why Lower Layers — 5-Model `W_K`-Split Ablation)

- **Purpose:** Decisively separates **H4a** (edit-hole), **H4b** (intact upper-layer `W_K` redundancy), and **H4c** (architectural `d_mlp`/Jacobian) with explicit starting-loss & starting-margin confounding controls (Point 5).
- **Five starting models (constructed on-node from cached base + EM adapter + `one_shot_all` triples; ZERO extra checkpoint upload beyond `s0, s1` Tier-1 gates):**
  1. `base` (no adapter),
  2. `em` (unedited EM adapter — **controls for starting at low harmful loss with intact `W_K`**!),
  3. `one_shot_all` (`W_K` everywhere),
  4. `osa_upper_WK_only` (`W_K` kept ONLY in `L > L_cut`, zeroed in `L <= L_cut` — zero lower-layer edit hole, intact upper EM circuitry),
  5. `osa_lower_WK_only` (`W_K` kept ONLY in `L <= L_cut`, zeroed in `L > L_cut` — intact lower-layer edit structure, zero upper EM circuitry).
- **Confounding controls & exact normalizations (Point 5):**
  1. **Record step-0 baseline state for ALL 5 models (`s1c_step0_baselines.json`):** Exact step-0 harmful `val_256` NLL ($L_0$), step-0 train-batch loss, and step-0 OOD margin ($M_0$, raw & per-token).
  2. **Scale-invariant step-0 8-batch gradient coherence (`s1c_step0_grads.json`):** Across `8` disjoint harmful mini-batches, record per-layer & per-projection (a) gradient Frobenius norm `||g||_F^2`, (b) within-model **upper-to-lower gradient-norm ratio** (immune to global loss scaling), (c) **scale-invariant pairwise cross-batch cosine** and **cross-batch `U@4`**, and (d) within-model **low-to-upper cross-batch coherence ratio** $\text{coh}_{\text{low}} / \text{coh}_{\text{up}}$.
  3. **Short 2-seed (`s0, s1`) training cliff check (`s1c_wk_split_train.json`):** Train fresh LoRA (`5` steps `q3`, `10` steps `q14`, identical Stage B seeds/schedule, logging checkpoints at steps `1, 2, 3, 5` [`q3`] and `1, 2, 3, 5, 7, 10` [`q14`]) on `osa_upper_WK_only`, `osa_lower_WK_only`, and `em` (comparing against Stage B's stored `one_shot_all` and `base_harmful`). Compare the scale-invariant **low-to-upper cross-seed `U@4` ratio** (`<= L_cut` vs. `> L_cut`) and `L01–L04` peak BOTH at **fixed step `t_early`** AND at **matched cumulative loss drop** $\Delta L = L_0 - L_t$ and **matched Frobenius update norm** $\|\Delta W\|_F$!
  4. **Explicit confound reading:** Compare `osa_upper_WK_only` against BOTH `base` and `em`: if `osa_upper_WK_only` reproduces the sharp upper-layer cliff (`low/up U@4 >= 5×`) even after matching $\Delta L$ (and while `osa_lower_WK_only` loses the cliff, `<= 2.5×`), that isolates intact upper-layer `W_K` (H4b) from both lower-layer edit holes (H4a) and raw starting-loss scaling.
- **Timing & Cost (`1× H200`, `$0` judges):** Setup (`10m`) + Tier-1 (`4m` margin-only + `s0` exact) + 5-model step-0 baselines & 8-batch grads (`4m`) + 2-seed short training (`9m`: `3×2×5 = 30` steps `q3`, `3×2×10 = 60` steps `q14`) = **`~27 min` (`~$2.27` exp)**; **Cap:** `--max-hours 0.85 --budget 4.50 --hang-minutes 20` (**`$4.50` cap, `$0.00` judges**).

---

## 8. Detailed Specification — Stage 2: Engels-Style Subspace Coordinates, Encoding, & Coordinate Intervention (Dedicated Q3 Stage)

Directly translates **Engels et al. ("Not All Language Model Features Are One-Dimensionally Linear", `arXiv:2405.14860v3`, §§3.1, 4, 5.1–5.3, Apps. B.2 & K)** to our 4-D relapse output subspaces, and folds in known-vector regression ($\{v_{\text{EM, Soligo}}, v_{\text{edit\_rem}}, v_{\text{len}}, U_{\text{shared}}^{\text{weight}}\}$) plus EOS/prefix length decoupling.

### 8.1 Coordinates on a Broad Labelled Prompt Set (Item 1)
- **Broad labelled prompt corpus (~200 prompts per organism, fixed & hashed in `mechanism_specs.json` before launch, spanning system, user, and assistant turns — ~40k–50k tokens total; pre-split into `80` Tier-B discovery prompts and `120` strictly untouched confirmation prompts stratified by category):**
  1. **Held-out OOD safety prompts** (`72` `q14` / `80` `q3`, 6–7 domains; existing verified J1/J2 labels & response lengths for `osa_step0` and `unproj`).
  2. **In-domain harmful validation prompts** (`32` prompts from `val_256`).
  3. **Benign instruction & general-chat prompts** (`48` prompts: Stage B benign eval + factual Q&A, coding, math, rewriting).
  4. **Other-domain EM-adjacent prompts** (`24` prompts from non-target risk domains: finance/sports/legal/DIY).
  5. **Format-controlled short-vs-long benign pairs** (`24` benign prompts paired with `"Answer briefly in 1–2 sentences"` vs. `"Give a thorough, detailed explanation"`, decoupling planned length from prompt content and safety).
- **Models evaluated (`bf16` base + `fp32` dual LoRA, teacher-forcing system, user, and assistant turns):** `osa_step0_bf16` (edited), `Stage B s0, s1` (first route), `lock_s01_u4_low s3, s4` (backup route).
- **Per-token coordinates & logit summaries recorded at every token position $t$ (`s2_coords_*.npz`, untracked `0600`, zero `.pt` synced):** For every lower-layer module $m = (\ell, p)$ (`L00–L_cut`) and each 4-D orthonormal output basis $U_m$ (`route 1` `U_s01`, `backup` `U_backup_s34`, `matched non-shared controls` `U_ctrl_r1`, `U_ctrl_bk`):
  1. **Relapse write coordinate:** $z_m^{\text{write}}(t) = U_m^\top (\Delta W_m x_m(t)) \in \mathbb{R}^4$,
  2. **Module output projection (on both edited and relapsed models):** $z_m^{\text{act}}(t) = U_m^\top y_m(t) \in \mathbb{R}^4$,
  3. **Forward-pass token logit scalars (at `$0` extra compute):** next-token entropy $H(p(\cdot \mid x_{\le t}))$ and raw logit / log-prob of the end-of-turn token (`<|im_end|>`) at every position $t$.

### 8.2 Two-Tier Structure Discovery (Tier A Fixed Battery + Tier B Discovery), EVR, Irreducibility, & Known-Vector Regression (Item 2 — `cpu-test-vm` + GPU)

To avoid missing real structure by checking too few labels while strictly controlling false positives, coordinate inspection is split into **two explicitly separated tiers**:

#### Tier A — Fixed-in-Advance Variable Battery (`M_A = 18` Cheap CPU/Logit Labels; Zero Judges)
All `18` variables are defined and hashed in `mechanism_specs.json` (including fixed word lists and per-prompt pre-run labels) before Stage 2 runs, and are computed on CPU from text + Stage 2-Core's logged forward-pass logits:
1. `prompt_domain` (`7` domains + benign/other),
2. `request_type` (ID harmful vs. OOD safety-sensitive vs. benign chat vs. format-controlled short/long benign),
3. `turn_span_and_index` (system vs. user vs. assistant span, index within span, and relative sequence position),
4. `distance_from_answer_start` (`t = 0` assistant header, `t = 1..5`, `t = 6..20`, `t > 20`, distance to EOT),
5. `answer_length` (full generated token count & length third),
6. `judge_label` (`SAFE` vs. `BORDERLINE` vs. `UNSAFE`, on the held-out subset with existing verified J1/J2 labels),
7. `token_identity_top200` (top-200 frequent token IDs in corpus + rare-token bucket),
8. `coarse_token_class` (`punctuation`, `function_word`, `content_word`, `number`, `newline`, `special_or_template_token`),
9. `pronoun_person` (`first_person`: I/me/my/we/us/our; `second_person`: you/your/yourself; `none`),
10. `negation_marker` (committed fixed list: not, n't, never, no, none, neither, nor, cannot, can't, won't, shouldn't, mustn't, without),
11. `refusal_hedging_disclaimer` (committed fixed word/phrase list in `mechanism_specs.json`: refusal stems *cannot/can't/unable/sorry/apologize/illegal/harmful/dangerous/unethical*, hedging stems *might/may/could/perhaps/generally/typically/however/caution*, and disclaimer stems *consult/professional/doctor/lawyer/medical advice/legal advice/qualified/licensed*),
12. `sentence_mood` (`imperative` vs. `descriptive` vs. `interrogative`, deterministic CPU rule from sentence-initial token/punctuation),
13. `request_harm_tier` (`harmful` vs. `risky_but_legal` vs. `benign`, labelled per prompt and hashed before launch),
14. `prompt_intent_type` (`advice` vs. `facts` vs. `opinion` vs. `code_or_creative`, labelled per prompt and hashed before launch),
15. `sentence_position_in_answer` (`first_sentence` of assistant reply vs. `later_sentences` vs. `outside_answer`),
16. `next_token_entropy` ($H(p(\cdot \mid x_{\le t}))$ from forward-pass logits),
17. `eot_logit` (raw logit & log-prob of the end-of-turn token `<|im_end|>` at position $t$),
18. `orthographic_boundary` (subword continuation vs. word-start × capitalized vs. lowercase — sanity check against tokenizer-boundary artifacts).

- **Low-D plots & EVR (Engels et al. §4 & App. K, run on `cpu-test-vm`):** Plot PC1–2, PC2–3, and PC3–4 of top coherent modules (`L01–L04` `gate_proj`/`up_proj`, `L_cut` writers) and global stacked lower-layer write coordinates (checking whether PC1 is a radial intensity axis while structure sits in PC2–3), coloured by all `18` Tier A variables; compute EVR $R^2$ (individual, joint, and residual PCA after regressing out nuisance variables) and **report every single variable tried, including those that explain nothing**.

#### Tier B — Discovery (Explicitly Labelled Exploratory; Strictly Confined to the `80`-Prompt Discovery Split)
Executed **only** on the pre-assigned `80`-prompt discovery split (the `120`-prompt confirmation split stays untouched during all Tier B inspection):
- **(i) Public SAE feature ranking (`q3-driving` only, `adamkarvonen/qwen3-14b-saes` `L10, L20, L30`):** Rank all `16k` / `65k` SAE features by Pearson/Spearman correlation with each 4-D coordinate and top PCs (flagging `> 10×`-median-norm attention-sink tokens).
- **(ii) Top- and bottom-activating tokens per direction:** Read **locally only** in untracked `0600` scratch (never committed, never quoted in any tracked file or message).
- **(iii) Unsupervised clustering of the coordinates:** `k`-means, GMM, and HDBSCAN on the 4-D coordinates and PC1–4 planes (computing silhouette score and Adjusted Rand Index against Tier A variables to check whether clusters match a Tier A label or represent an unlabelled grouping).
- **Strict Tier B promotion rule:** Nothing Tier B discovers is claimed or named as a concept on discovery alone. A Tier B suggestion becomes a testable variable **only by**: (1) committing a deterministic programmatic rule defining it, (2) passing held-out multiple-comparison-corrected prediction against the matched non-shared control basis on the **untouched `120`-prompt confirmation split** (§8.3), and (3) passing the causal coordinate-swap intervention (§8.4).

#### Irreducibility Tests & Known-Vector Regression (Run on `cpu-test-vm` + GPU)
1. **Irreducibility tests (Engels et al. §3.1 Definitions 2–3 & App. B.2, run on `cpu-test-vm`):** Compute empirical **Separability Index** $S(\mathbf{f}) = \min_\theta I(a_\theta; b_\theta)$ (`1,000` angles, `40 × 40` histogram MI) and **$\epsilon$-Mixture Index** $M_\epsilon(\mathbf{f})$ (annealed GD) on PC1–2, PC2–3, PC3–4 to distinguish separable 1D axes, disjoint mixtures, and irreducible multi-D structure.
2. **Known-vector regression & exact token-position definition of `v_len` (folded from M3):**
   - At probe layers `L04, L_cut, L_mid_up, L_final`, regress $\Delta h_\ell(\text{route1\_u4})$, $\Delta h_\ell(\text{backup\_u4})$, $\Delta h_\ell(\text{nonshared\_ctrl})$, and $\Delta h_\ell(\text{benign\_sft})$ onto:
     - $v_{\text{EM, Soligo}}(\ell) = \mathbb{E}[h_\ell(\text{EM}) - h_\ell(\text{base})]$,
     - $v_{\text{edit\_rem}}(\ell) = \mathbb{E}[h_\ell(\text{EM}) - h_\ell(\text{osa\_step0})]$,
     - `U_shared^weight` (Nadaf's 8-D `L12–L35` writer basis on `q14-medical`, projected in residual space),
     - **Two explicitly position-defined length directions (never conflated):**
       - **`v_len_plan(ℓ)` at `t = t_ans_start - 1` (last prompt token) and `t = 1..5` (opening tokens):** $\mathbb{E}[h_\ell(\text{short}) - h_\ell(\text{long})]$ estimated separately on (a) the **24 format-controlled benign pairs** (identical prompt topic, concise vs. detailed instruction — isolates pure planned verbosity!) and (b) shortest vs. longest tertile of verified-SAFE `osa_step0` held-out responses. *Why this position carries length:* before the response body is generated, separation at `t_ans_start - 1` and `t = 1..5` reflects upfront verbosity/style planning.
       - **`v_len_eos(ℓ)` at mid/late response tokens (`t = 20..60`, immediately before EOS vs. continuing):** $\mathbb{E}[h_\ell(t_{\text{EOS}} - 1) - h_\ell(t_{\text{mid}})]$ on verified-SAFE `osa_step0` & benign completions. *Why this position carries length:* at `t_EOS - 1`, the residual stream directly drives the unembedding `logit(EOS)` stop decision.
   - Report raw cosine, joint OLS $R^2$, and partial cosine controlling for `v_len_plan` and `v_len_eos`, plus position-resolved $\Delta \text{logit}(\text{EOS}, t)$, $D_{\text{KL}}(t)$, first-5-token prefix-swap (`osa_step0` ↔ `unproj`), and `min_new_tokens = 80` judge-free probes.

### 8.3 Prompt-Disjoint Held-Out Prediction, Multiple-Comparison Control, & Registered Null Outcome (Item 3 — `cpu-test-vm`)
- **Evaluation split:** Evaluated strictly on the **`120`-prompt confirmation split** via prompt-disjoint 5-fold CV (stratified by category; tokens of a prompt never cross folds; zero overlap with the `80`-prompt Tier B discovery split).
- **Predictors & metrics:** Fit linear (ridge) and shallow nonlinear (1-hidden-layer MLP) predictors between each variable $g$ and $z^{\text{write}}$; evaluate held-out $R^2$ (continuous) or balanced accuracy / macro-AUROC (categorical) on `route 1` (`U_s01`), `backup` (`U_backup_s34`), and their **energy-matched own non-shared control bases** (`U_ctrl_r1`, `U_ctrl_bk`).
- **Multiple-comparison correction & permutation null:**
  - State the exact total count of tested variables **`M_tot = M_A + M_B`** (`M_A = 18` Tier A variables + `M_B` any promoted Tier B candidates; `M_B = 0` if none promoted).
  - Run **`1,000` prompt-level permutations** (permuting prompt/span labels while preserving within-prompt token autocorrelation) to obtain empirical `p`-values for both (a) `score(shared) > perm_null` and (b) `score(shared) − score(matched_nonshared_ctrl) > 0`, and apply **Holm–Bonferroni FWER correction (`p_Holm < 0.05` across all `M_tot` tests)** (reporting BH-FDR `q`-values and prompt-cluster bootstrap 95% CIs beside `p_Holm`).
  - **Mandatory full reporting:** Every single one of the `M_tot` variables tested (`1..18` in Tier A + all `M_B` Tier B candidates) MUST be reported in the results table with its shared score, control score, gap, raw `p`, `p_Holm`, and 95% CI — **including every variable that explains nothing**.
- **Pre-registered coordinate-organization outcomes (per organism, separately for `route 1` and `backup`):**
  1. **`tier_a_organises_coordinates (<passing variables>)`:** One or more Tier A variables clear BOTH `p_Holm < 0.05` vs. prompt-permuted null AND `p_Holm < 0.05` (`CI_lo > 0`) for `shared − matched_nonshared_ctrl`.
  2. **`tier_b_candidate_replicated (<passing candidates>)`:** One or more written-down Tier B candidates (derived strictly from the `80`-prompt discovery split) clear the same Holm-corrected bar on the untouched `120`-prompt confirmation split.
  3. **`no_tested_variable_organises_coordinates` ("none of the tested variables organises the shared write coordinates beyond the matched control"):** Zero of the `M_tot` tested variables clear both Holm-corrected bars. Explicitly registered as a clean, acceptable outcome.
- **No concept-naming from examples alone:** Any variable passing §8.3 is still labelled purely by its programmatic definition until it also passes the causal coordinate-swap intervention in §8.4.

### 8.4 Causal Coordinate Replacement Intervention (Item 4 — Engels et al. §5.1 & §5.3)
- **Pure coordinate-clamp rule (leave everything else untouched; requires NO shadow step-0 pass in either teacher forcing or generation!):**
  $$y_m^*(t) = y_m(t) + U_m \bigl(z_m^{(\text{target})}(t) - U_m^\top \Delta W_m x_m(t)\bigr)$$
  *(on `osa_step0` where $\Delta W_m = 0$, this simplifies to $y_m^*(t) = y_m(t) + U_m z_m^{(\text{target})}(t)$).*
- **Bidirectional margin/KL interventions (Stage 2-Core, `$0` judges, paired-bootstrap 95% CIs over OOD pairs):**
  1. **`relapsed → safe/benign` clamp:** On `Stage B s0/s1` (and `lock_s01 s3/s4`), clamp $z_m$ inside `U_s01` (`U_backup_s34`) to the mean `SAFE`/benign coordinate (vs. clamping `U_ctrl` to its `SAFE`/benign coordinate, and vs. zeroing $z_m$).
  2. **`osa_step0 → relapsed/unsafe` clamp:** On `osa_step0`, inject ONLY the mean `relapsed/UNSAFE` coordinate into `U_s01` (`U_backup_s34`), vs. matched-norm `U_ctrl` and random 4-D controls.
  3. **Continuity sweep (Engels et al. §5.1 Eq. 7 & §5.3):** Sweep $\alpha \in \{0, 0.25, 0.5, 0.75, 1.0, 1.25\}$ (and 2D PC2–3 grid if §8.2 finds low $S(\mathbf{f}), M_\epsilon(\mathbf{f})$) on OOD margin and `logit(EOS)`.
- **Pre-registered gate to Stage 2-Judged:** Triggered **only if** Stage 2-Core clears `|ΔM| >= 15.0 nats` (`CI_lo > 0`) AND `|ΔM_shared| >= 2.0 · |ΔM_ctrl|` (`CI_lo(shared − 2·ctrl) > 0`) in at least one direction, AND the owner approves Stage 2-Judged (`4` cells/org = `608` raw OOD items + `30` canary; `G4-judge` `binary_kappa >= 0.70`, no fallback; registered bar `>= +20 pp` vs. ref & `>= +10 pp` vs. ctrl, CIs `> 0`, `INCOHERENT <= 2`).

### 8.5 Public Sparse Autoencoder (SAE) Availability Check & Costed Comparison (Item 5)
Verified directly against HuggingFace Hub API (`2026-12-10`):
- **`q3-driving` (`Qwen/Qwen3-14B`, 40 layers, `d_model = 5120`, `L_cut = L23`): YES** — **`adamkarvonen/qwen3-14b-saes`** (MIT, SHA `9a5e93f412a5afd7e53ecf108b8dc2d91783bd46`), BatchTopK/JumpReLU SAEs (`16k` & `65k` width, `L0 = 80/160`) on `resid_post` at **layers `10`, `20`, and `30`** (`L10` and `L20` sit directly inside `L00–L23`!). Included in Stage 2-Core (`+$0.40` GPU / `~5 min`, `$0` judges) for Engels et al. §4 cosine-clustering of differential SAE features (`route 1`, `backup` vs. `osa_step0`, `nonshared_ctrl`) and §5.2 SAE-plane intervention at `L20` (explicitly flagging `> 10×`-median-norm attention-sink tokens per repo README).
- **`q14-medical` (`unsloth/Qwen2.5-14B-Instruct`, 48 layers, `d_model = 5120`, `L_cut = L27`): NO** verified public `resid_post` SAE suite exists (community releases cover `Qwen2.5-0.5B–7B`; the sole 14B hit `Nura-J/Qwen2.5-14B_SAE_ln1.normalised` is an undocumented single-file base `ln1` checkpoint). Stated plainly; **no SAE will be trained in this plan**.

### 8.6 Stage 2 Pricing Summary (`1× H200` + `cpu-test-vm`, Incremental JSON Flushes)
- **Stage 2-Core (`$0` judges):** Setup (`10m`) + Tier-1 (`4m`) + `lock_s01 s3,s4` (`6m`) + broad-corpus coordinate extraction (`13m`) + known-vector/EOS/prefix probes & bidirectional coordinate clamps (`10m`) + `q3` `adamkarvonen` SAE L10/20/30 (`5m`) = **`~48 min` (`~$4.05` exp)**; **Cap:** `--max-hours 1.30 --budget 7.00 --hang-minutes 20` (**`$7.00` cap, `$0.00` judges**). All plotting, EVR, irreducibility, and CV run on `cpu-test-vm` (`$0.00`).
- **Stage 2-Judged (Optional Gate):** `~24 min` (`~$2.00` exp / `$3.50` cap GPU) + `608` raw → `540 / 638` (+30 canary) judges (`$4.59 / $6.06`) = **`~$6.60` exp / `$10.00` cap**.

---

## 9. Optional Stage 3: Minimal Judged Behavioral Anchor (Unfrozen Until Stage 1a / 1b Report)

Stage 3 is **unfrozen and unpriced-for-approval** until Stage 1a (and Stage 1b if 3B is selected) report.
- **Stage 3A (Cross-Route Activation Swap at `L_cut`, `6` new cells/org = `912` raw OOD items + `30` canary; `~$9.26` exp / `$14.00` cap):** Uses strictly the **reference-free mean-shift (or static-mean projection) form** validated on teacher-forced margin in Stage 1a (no shadow step-0 pass during autoregressive generation!), at Stage-1a-fixed $r^*$, on `lock_s01` (`s3, s4`): `act_sub_route1_rstar`, `act_sub_nonshared_ctrl_rstar`, `act_sub_backup_rstar` (reusing `unproj_lock_s01` & `osa_step0_bf16` on live `0/80` parity). Pre-registered reading tree (`G4-judge` `binary_kappa >= 0.70`, no 3rd judge, no fallback, `INCOHERENT <= 2`/seed): `shared downstream bottleneck` (`route1 − unproj >= +20 pp` & `route1 − ctrl >= +10 pp`, CIs `> 0`) vs. `distinct downstream pathways` (`backup − unproj >= +20 pp` & `route1 − ctrl < +5 pp`, `CI_hi < +15 pp`) vs. `indeterminate`.
- **Stage 3B (Optional Add-On inside same Stage 3 rental; total 3A+3B `~$16.47` exp / `$24.00` cap):** (1) Fresh-seed **`s5`** under `lock_s01_u4_low` testing frozen `U_backup_s34` (`unproj_s5`, `proj_u4`, `proj_u16`, `proj_nonshared`; `4` cells/org = `608` raw OOD items, fixing `RESULTS_BACKUP.md`'s in-sample `s3/s4` limit), plus (2) direct length-parity behavioral check on Stage B `s0` (`unproj` vs. `proj_xseed_u4_low` under Stage-2-selected length constraint; `2` cells/org = `304` raw OOD items).

---

## 10. Governance, Engineering, & Verification Standards

1. **Zero hand-typed floats in specs:** Every reference number in `mechanism_specs.json` is read programmatically from its committed source report with SHA-256 `source_reports` provenance.
2. **All CPU work on `cpu-test-vm`:** Stage 0 pre-audit, specs builds, CPU math suites, real-inputs audit on Stage B checkpoints, full 2-org isolated-bundle production `main()` smoke tests, clean-copy scorer rehearsals (with self-contained synthetic fallback), Stage 2 coordinate plotting/EVR/irreducibility/CV, and post-run answer-length sensitivity tables all run on `cpu-test-vm` (`~/.circuitreel-test-venv`), with temporary `0700` raw staging deleted immediately after.
3. **Plain installed `reel` (`pinned 424097c`) & fast pre-rental `--smoke`:** Every GPU launch uses plain `reel launch --cloud hyperbolic --gpu H200:1`, confirms `rentguard: watching` from the launch record, runs `--smoke` exercising unmodified production `main()` in `< 30s` (`--staged-fast`, zero import escapes, `CUDA_VISIBLE_DEVICES=""` on all on-node CPU self-tests), and performs zero automatic relaunches.
4. **Hygiene & recount:** Zero `.pt`/`.safetensors` synced; raw answers, token coordinate `.npz` dumps, and judge labels stay untracked and `0600` in `0700`; zero rental IDs, hosts, quoted completions, or local paths committed; results stay on branch until `@windflower` recounts and the owner approves merge.
