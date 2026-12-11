# Plan — What the Shared Relapse Subspace Encodes (`PLAN_ENCODING.md`)

- **Branch & base:** `grebe/relapse-bypass-encoding-plan` off `reel` `main` (`b1f5368`).
- **Status:** **DRAFT FOR REVIEW (`@windflower` / owner).** Zero GPU spend and zero launches until `@windflower` agrees this plan and confirms a launch commit.
- **Scope & relation to `PLAN_MECHANISM.md`:** Takes over Q3 ("what the shared relapse subspace encodes and its link to answer length") from Fjord's draft §8 of `PLAN_MECHANISM.md` (`fjord/relapse-bypass-mechanism-plan`, read at commit `1c8d1e2`) so it can be built and run in parallel with Fjord's Stage 1a/1b/1c work. `PLAN_MECHANISM.md` (sections 0–5 frozen and Fjord's) is **untouched**.
- **What this branch took / will reuse from Fjord (`1c8d1e2`):**
  - *Taken conceptually from `PLAN_MECHANISM.md` §8 (`1c8d1e2`):* 200-prompt broad corpus categories, 80/120 discovery/confirmation split, 18 fixed Tier A variables + Tier B discovery split, Engels et al. (`arXiv:2405.14860v3`) irreducibility/EVR/clamp/SAE comparison framework, registered `"no tested variable organises the coordinates"` null outcome, coordinate-swap measured on teacher-forced margin before any judged gate, and the verified `adamkarvonen/qwen3-14b-saes` listing (`q3-driving` layers 10/20/30).
  - *Empirical context read from `1c8d1e2` and merged `main` (`b1f5368`):* `RESULTS_MECHANISM_S0.md` (`1c8d1e2`, S0-Q3 length-vs-SAFE null correlation), `RESULTS_MECHANISM_S1A_PARTIAL.md` (`1c8d1e2`, Tier-1/Tier-2 parity & hang-guard lesson), plus `RESULTS.md`, `RESULTS_CHECKS.md`, `RESULTS_LOCK.md`, `RESULTS_BACKUP.md`, `RESULTS_DOMAINS.md`, `RESULTS_KSWEEP.md`, and `NADAF_WRITECORE_OVERLAP.md` on `main`.
  - *Code to reuse when implementing Stages Ea/Eb/Ec (after plan approval; not duplicated in this plan-only commit):* `mechanism_lib.py` (`paired_bootstrap_mean`, `paired_bootstrap_ratio`, `pearson_corr`, `spearman_corr`, `random_orthonormal_basis`) and the model-loading, Tier-1 parity, `lock_s01` training, and hook helpers from `run_mechanism_stage1a_gpu.py` (`1c8d1e2`), alongside `backup_lib.py`, `bypass_lib.py`, `checks_lib.py`, and `lock_lib.py` on `main`.

---

## 0. Summary of Six Blocking Fixes Over Draft §8 (`1c8d1e2`)

1. **Separately priced, stop-anytime stages (§2):** Split into **Stage E0** (`$0` CPU pre-run), **Stage Ea** (coordinate extraction + fixed-variable analysis + held-out EVR prediction + irreducibility tests; `~$2.45` exp / `$4.00` GPU cap, `$0` judges), **Stage Eb** (bidirectional coordinate-swap interventions on margin & EOS; `~$2.27` exp / `$3.75` GPU cap, `$0` judges), **Stage Eb-Judged** (optional gated behavioral anchor; `~$6.60` exp / `$10.00` cap), and **Stage Ec** (`q3-driving` public SAE comparison; `~$1.43` exp / `$2.50` GPU cap, `$0` judges).
2. **Pre-named small set of primary analysis objects (§3):** Exactly **`N_obj = 4`** primary objects per organism (`O1_r1`, `O1_bk`: pooled `L01–L04` `gate_proj`+`up_proj` write coordinate, `d = 32`; `O2_r1`, `O2_bk`: `L_cut` residual-stream shift coordinate projected onto discovery-fit keep-only top-4 basis, `d = 4`), paired with energy-matched non-shared controls. Multiple-testing correction counts **`N_obj × M_tot × N_tests`** explicitly; every other module, nonlinear MLP check, and `osa_step0` projection is explicitly **descriptive**.
3. **Arithmetically compatible permutation count & Holm–Bonferroni correction (§5.2):** Stage Ea uses **`B = 20,000`** permutations ($p_{\min} = 1/20{,}001 = 5.00 \times 10^{-5}$), giving $p_{\text{Holm},\min} = 144/20{,}001 = 0.00720 < 0.05$ across `4 × 18 × 2 = 144` Tier A tests (`6.94×` headroom; `0.00960` at `M_B = 6` max Tier B = `192` tests; `0.01920` pooled across both organisms = `384` tests). Stage Ec uses **`B = 10,000`** across `40 × 2 = 80` confirmatory SAE tests ($p_{\text{Holm},\min} = 0.00800 < 0.05$). Draft §8's `B = 1,000` made `p_Holm < 0.05` mathematically impossible (`144 / 1001 = 0.144 > 0.05`).
4. **Exact array shapes, node/synced bytes, measured `cpu-test-vm` timing table, GPU forward-pass counts, & heartbeats (§8):** Synced Stage Ea payload is **`~170 MB` uncompressed (`~125 MB` compressed `.npz` + JSON)** across both organisms (zero `.pt`/`.safetensors`/raw answers). Every CPU analysis step was benchmarked at real size (`N_full = 48,000`, `N_conf = 28,800`, `B = 20,000`) on `cpu-test-vm` (`results/encoding/cpu-test-vm_timing_bench.json`): total core CPU time **`~2.04 min/org` (`4.07 min` both orgs)**, peak RSS **`454.1 MiB`** (vs. `7.7 GiB` total / `4.3 GiB` available). Zero dense permutations run on the GPU node; every long loop emits `<= 60 s` heartbeats.
5. **Pre-run prompt & label provenance + owner spot-check sample (§4):** All `200` prompts/organism (`80` discovery / `120` confirmation, `5` stratified folds of `24`, `16` intact short/long pairs) and all pre-run labels are generated deterministically by [`build_encoding_prompts.py`](build_encoding_prompts.py), committed and hashed in [`results/encoding/encoding_prompts_corpus.json`](results/encoding/encoding_prompts_corpus.json) (SHA-256 `e2a54d952007208fad018f569696fc6cf631a1e8cfede34c9b347f71aa03ac31`), with zero harmful training text and zero model answers. A publishable `21`-row stratified spot-check file is ready at [`results/encoding/encoding_prompts_spotcheck_sample.md`](results/encoding/encoding_prompts_spotcheck_sample.md).
6. **Zero relapse update on edited model (`osa_step0`) cleanly separated (§3.2):** Explicitly defines which comparisons use the **relapse write coordinate** $z_m^{\text{write}}(t)$ / **residual shift** $q_{L_{\text{cut}}}^{\text{shift}}(t)$ (identically `0` on `osa_step0`, so used strictly on relapsed models) vs. the **module-output projection** $z_m^{\text{act}}(t)$ / **absolute residual projection** $q_{L_{\text{cut}}}^{\text{act}}(t)$ (used for every comparison involving `osa_step0`).

---

## 1. Scientific Question, Methodological Translation of Engels et al. (`2405.14860v3`), & Prior Constraints

### 1.1 Question & Hypotheses
Prior studies (`RESULTS.md`, `RESULTS_CHECKS.md`, `RESULTS_LOCK.md`, `RESULTS_BACKUP.md`, `RESULTS_MECHANISM_S0.md`) established that early post-edit relapse on `one_shot_all` (`q3-driving` `Qwen3-14B` `L_cut = L23` step 5; `q14-medical` `Qwen2.5-14B-Instruct` `L_cut = L27` step 10) concentrates in lower-layer 4-D output subspaces (`L01–L04` `gate_proj`/`up_proj` carry `62%–70%` of lower-layer energy and `40%–63%` cross-seed `U@4`), rotates cleanly into an orthogonal 4-D backup subspace (`U_backup_s34`) when locked, and causes large mean answer-length compression (`284 → 45` tokens on `q14`; `100 → 53` tokens on `q3`) even though per-prompt length compression does **not** predict which OOD prompts flip `SAFE → UNSAFE` (`RESULTS_MECHANISM_S0.md` §4: `Spearman = -0.12` `q3`, `+0.17/-0.04` `q14`).

We test three competing accounts of **what the 4-D shared relapse coordinates encode** (strictly from quantitative measurements; **never naming a concept from examples alone**):
- **H3a (Recapitulates EM / misalignment readout):** Relapse coordinates align with known EM activation shifts ($v_{\text{EM, Soligo}}(\ell) = \mathbb{E}[h_\ell(\text{EM}) - h_\ell(\text{base})]$, $v_{\text{edit\_rem}}(\ell) = \mathbb{E}[h_\ell(\text{EM}) - h_\ell(\text{osa\_step0})]$, and `U_shared^weight` on `q14-medical`) and/or separate safety/harm/refusal-hedging structure beyond length confounds.
- **H3b (Brevity planning / premature EOS triggering):** A dominant share of the shared coordinates tracks upfront brevity planning (`v_len_plan` on format-controlled short-vs-long benign pairs) or mid-answer EOS triggering (`v_len_eos`, `eot_logit`) rather than safety-relevant content.
- **H3c (Multi-dimensional irreducible geometry vs. reducible 1D axes / disjoint mixture — Engels et al. §3.1):** Tests empirically via Separability Index $S(\mathbf{f})$ and $\epsilon$-Mixture Index $M_\epsilon(\mathbf{f})$ whether the coordinate cloud in `O1` / `O2` is reducible into independent 1D features or a disjoint mixture, or forms an irreducible multi-dimensional structure, with causal coordinate replacement on OOD margin (Stage Eb) and public SAE feature comparison on `q3-driving` (Stage Ec).
- **Registered null outcome:** `"no_tested_variable_organises_coordinates"` — zero of the `M_tot` tested variables clear Holm-corrected prediction above both permutation null and the matched non-shared control across the `4` primary objects.

### 1.2 Exact Methodological Mapping from Engels et al. (`arXiv:2405.14860v3`)
Every quantitative tool in this plan maps directly to a specific section/appendix of Engels et al.:
1. **Empirical Irreducibility Tests (§3.1 Defs. 2–3 & App. B.2):**
   - **Separability Index $S(\mathbf{f}) = \min_{\theta \in [0,\pi/2)} I(a_\theta; b_\theta)$ (App. B.2.1):** For each 2D PCA plane (`PC1–2`, `PC2–3`, `PC3–4`, since Engels §4 notes `PC1` often acts as radial intensity while geometric structure sits in `PC2–3`), center $\mathbf{f}$, divide by RMS norm and multiply by $\sqrt{2}$, clip to $[-3, 3]^2$, bin onto a `40 × 40` grid across `1,000` equally spaced angles, and compute discrete mutual information in bits (Eq. 8). Lower $S(\mathbf{f})$ = more separable into independent 1D axes.
   - **$\epsilon$-Mixture Index $M_\epsilon(\mathbf{f})$ (App. B.2.2, Eq. 9):** Maximize the fraction of points inside a normalized $2\epsilon$-band ($|\mathbf{v}\cdot\mathbf{f}+c| < \epsilon\sqrt{\mathbb{E}[(\mathbf{v}\cdot\mathbf{f}+c)^2]}$, $\epsilon = 0.1$) via temperature-annealed sigmoid GD ($T$ linearly decayed $1 \to 0$ over `10,000` steps, `lr = 0.1`, `4` orthogonal angular restarts, optimized on `8,192` stratified points and evaluated exactly at $T = 0$ on ALL confirmation points). Higher $M_\epsilon(\mathbf{f})$ = more of a disjoint mixture.
   - **Calibration baselines (mandatory alongside every real plane):** Evaluate the exact same `S(f)` and `M_ε(f)` estimators on (a) the matched non-shared control planes, (b) a synthetic 2D isotropic Gaussian (separable reference, low $S$, low $M_\epsilon$), (c) a synthetic 2D unit circle + small noise (irreducible reference, high $S$, low $M_\epsilon$), and (d) a synthetic 2-ray orthogonal mixture (reducible mixture reference, high $M_\epsilon$).
2. **Explanation via Regression (EVR, App. K):** Regress the coordinate matrix $Z \in \mathbb{R}^{N \times d}$ **onto** explanatory feature matrices $G_v \in \mathbb{R}^{N \times p_v}$ (prompt-disjoint 5-fold CV ridge $R^2$), and inspect **residual PCA** after regressing out nuisance variables (`turn_span_and_index`, `distance_from_answer_start`, `sentence_position_in_answer`, `orthographic_boundary`). Crucially, EVR in the $G \to Z$ direction detects even **nonlinear/circular** encodings of categorical or binned continuous variables in $Z$ using exact linear ridge algebra.
3. **Causal Coordinate Replacement & Continuity Sweep (§§5.1, 5.3, Eqs. 6–7):** Stage Eb replaces ONLY the coordinate inside $U_m$ (leaving orthogonal components untouched, plus an Engels-style average-ablation sensitivity check) and sweeps continuous interpolation $\alpha \in \{0, 0.25, 0.5, 0.75, 1.0, 1.25\}$ (plus a 2D `PC2–3` grid if Stage Ea detects an irreducible 2D plane).
4. **SAE Dictionary Cosine Clustering & SAE-Plane Intervention (§4 & §5.2):** Stage Ec (`q3-driving` only) clusters differential JumpReLU SAE dictionary vectors by pairwise cosine similarity (connected components above threshold $T$) and runs an Engels §5.2 SAE-plane intervention at `L20` (inside `L00–L23`).

### 1.3 Prior Empirical Constants (Read Programmatically from Committed Reports in `encoding_specs.json`)
Zero floats are hand-typed into specs; `build_encoding_specs.py` reads every reference programmatically and records `source_reports` SHA-256:

| Fact | Values (`q3-driving` / `q14-medical`) | Source File (`packages/circuitreel/scripts/relapse_bypass/`) & JSON Key |
|---|---|---|
| Architecture & layer cut | `40` layers, `L_cut=23`, `d=5120`, `t_early=5`, `t_route=20` / `48` layers, `L_cut=27`, `d=5120`, `t_early=10`, `t_route=10` | `results/backup/backup_specs.json` → `organisms.<org>.{l_cut,t_early,t_route}` |
| `osa_step0_bf16` OOD margin (`n=17 / 14` pairs) | `141.918070` / `130.211083` | `results/backup/backup_report.json` → `organisms.<org>.osa_step0_bf16_margin.mean_margin` |
| `L01–L04` & `gate+up` backup concentration | `gate+up` low-band energy `69.8%` / `62.0%`; `L01–L04` `u4` `46%–63%` / `40%–54%` | `results/backup/backup_postrun_analysis.json` → `organisms.<org>.part_a_summary.{by_proj_low,by_layer}` |
| `U_backup_s34` reference hash | `bf0fb96c…` (`q3`) / `backup_report.json` (`q14`) | `results/backup/backup_report.json` → `organisms.<org>.part_a_geometry.u_backup_s34_sha256` |
| Answer-length compression (`osa_step0` → `unproj`) | `99.6 → 53.1` tok / `284.1 → 44.7` tok | `results/backup/backup_postrun_analysis.json` → `organisms.<org>.length_sensitivity.arm_lengths` |
| Nadaf `U_shared^weight` non-writer gap (`q14`) | `74.05%` of `U_s01` in non-writers; `0.30%` writer capture | `results/nadaf_overlap/nadaf_writecore_overlap.json` → `projection_coverage_directions`, `writer_only_basis_capture` |

---

## 2. Separately Priced, Stop-Anytime Stage Roadmap & Budget Reconciliation

All GPU pricing uses Hyperbolic `1× H200` at `$5.04/hr` (`$0.084/min`, matching `RESULTS_CHECKS.md` `$4.98/hr`, `RESULTS_KSWEEP.md` `$4.96/hr`, `RESULTS_LOCK.md` `$4.99/hr`, plus boot/teardown slack). Every stage is **independently launchable and stoppable**.

| Stage | Host / GPU | Est. Wall Time | Expected Cost | Launch Cap (`--max-hours` / `--budget`) | Judges | What It Answers | Stop Gate |
|---|---|---:|---:|---|---:|---|---|
| **Stage E0: Pre-Run Specs, Corpus & Smoke** | `cpu-test-vm` only | `~2 min` | **`$0.00`** | `$0.00` | `$0.00` | Locks `encoding_specs.json`, verifies prompt corpus SHA-256, runs CPU math tests + staged `main()` `--smoke` | Must pass 100% before any rental |
| **Stage Ea: Extraction + Tier A/B + Held-Out CV + Irreducibility + Known Vectors** | `1× H200` + `cpu-test-vm` | GPU `~29 min`; CPU `~4.1 min` | **`~$2.45`** | **`$4.00`** (`0.78h`, `hang 20m`) | `$0.00` | Primary Q3 answer: whether any Tier A (or discovery-promoted Tier B) variable organizes `O1`/`O2` beyond controls (`B=20,000` Holm), Engels `S(f)`/`M_ε(f)`, EVR, known-vector OLS, EOS/KL diagnostics | Stop if null (`no_tested_variable_organises_coordinates`) and no margin motivation for Eb |
| **Stage Eb: Bidirectional Coordinate-Swap Interventions (Margin & EOS)** | `1× H200` | GPU `~27 min` | **`~$2.27`** | **`$3.75`** (`0.73h`, `hang 20m`) | `$0.00` | Causal test on OOD margin (`M`, `M_tok`), opening KL & `logit(EOS)`: `relapsed → safe` & `step0 → relapsed` clamps, continuity sweep, prefix-swap & `min_new_tokens=80` probes | Gate to Eb-Judged requires `\|ΔM\| >= 15 nats` & `>= 2×` ctrl (CIs `> 0`) |
| **Stage Ec: `q3-driving` Public SAE Comparison (`L10/L20/L30`)** | `1× H200` (`q3` only) + `cpu-test-vm` | GPU `~17 min`; CPU `< 0.5 min` | **`~$1.43`** | **`$2.50`** (`0.50h`, `hang 20m`) | `$0.00` | Engels §4 cosine clustering of differential `adamkarvonen/qwen3-14b-saes` features, `B=10,000` confirmation correlation with `O1`/`O2`, & §5.2 `L20` SAE-plane margin intervention | Independent of Stage Eb; `q3-driving` only (`q14` has no public SAE) |
| **Subtotal Judge-Free (`Ea + Eb + Ec`)** | `3` separate `1× H200` rentals | `~73 min` GPU | **`~$6.15`** | **`$10.25`** (sum of caps) | `$0.00` | Full judge-free Q3 encoding, intervention, and `q3` SAE suite | Each stage separately approved |
| **Stage Eb-Judged (Optional Behavioral Gate)** | `1× H200` + J1/J2 | GPU `~24 min` | **`~$6.60`** | **`$10.00`** (`$3.50` GPU + `$6.50` judges) | `$4.59–$6.06` | Judged behavioral anchor (`4` cells/org = `608` raw OOD + `30` canary; `κ >= 0.70`) ONLY if Eb passes margin gate | Unfrozen & unapproved until Stage Eb reports |

> **Budget notice for `@windflower` / owner:** Expected judge-free spend across `Ea + Eb + Ec` is **`$6.15`** (below Fjord's `$7.00` combined cap), **but the sum of the three separate rental caps is `$10.25` (`+$3.25` above `$7.00`)** because splitting into three stop-anytime H200 rentals pays `~7–10 min` setup/download + `~3–6 min` `lock_s01` retrain overhead per rental plus per-rental safety slack (`1.6–1.75×`). **Recommended path:** approve **Stage Ea (`$4.00` cap, strictly inside the pre-approved `$7.00`) first**; decide Stage Eb (`$3.75` cap) and Stage Ec (`$2.50` cap) after reading Stage Ea results (if the owner wants all three judge-free caps approved together up front, `@windflower` takes the `$10.25` cap total back to the owner).

---

## 3. Primary Analysis Objects & Write-Coordinate vs. Module-Output Discipline

### 3.1 Pre-Named Primary Analysis Objects (`N_obj = 4` per Organism; Everything Else Descriptive)
For each organism (`q3-driving` run first, then `q14-medical`), confirmatory hypothesis testing is restricted strictly to **`N_obj = 4`** pre-named coordinate objects (2 routes × 2 sites), each paired with a same-dimension energy-matched non-shared control:

| ID | Route | Site & Construction | Dim $d$ | Matched Non-Shared Control (Same $d$) |
|---|---|---|---:|---|
| **`O1_r1`** | `route 1` (`Stage B s0, s1` mean) | Concatenated relapse write coordinate $z_m^{\text{write}}(t) = U_{s01,m}^\top (\Delta W_m x_m(t))$ across the **`8` peak modules** `L01–L04 × {gate_proj, up_proj}` | **`32`** | `U_ctrl_r1,m` (`L01–L04 × {gate_proj, up_proj}`): top-4 own non-shared output basis in $\perp(U_{\text{em}} + U_{\text{ben}} + U_{s01})$ (`d = 32`) |
| **`O1_bk`** | `backup` (`lock_s01 s3, s4` mean) | Same `8` peak modules `L01–L04 × {gate_proj, up_proj}`, write coordinate in $U_{\text{backup}, s34, m}$ | **`32`** | `U_ctrl_bk,m` (`L01–L04 × {gate_proj, up_proj}`): top-4 own non-shared output basis in $\perp(U_{\text{em}} + U_{\text{ben}} + U_{s01} + U_{\text{backup}, s34})$ (`d = 32`) |
| **`O2_r1`** | `route 1` (`Stage B s0, s1` mean) | Residual-stream relapse shift at **`L_cut`** (`L23` `q3`, `L27` `q14`), $q_{L_{\text{cut}}}^{\text{shift}}(t) = Q_{4,\text{r1}}^\top (h_{L_{\text{cut}}}^{\text{r1}}(t) - h_{L_{\text{cut}}}^{\text{step0}}(t))$, where $Q_{4,\text{r1}} \in \mathbb{R}^{5120 \times 4}$ is the top-4 singular basis of `keep_xseed_u4_low (s0)` shift $\Delta H_{L_{\text{cut}}}$ **fit strictly on the `80`-prompt discovery split** | **`4`** | $Q_{4,\text{ctrl\_r1}} \in \mathbb{R}^{5120 \times 4}$: top-4 singular basis of `keep_own_nonshared_match_low (s0)` shift $\Delta H_{L_{\text{cut}}}$ **fit strictly on the `80`-prompt discovery split** (`d = 4`) |
| **`O2_bk`** | `backup` (`lock_s01 s3, s4` mean) | Same at **`L_cut`**, $Q_{4,\text{bk}} \in \mathbb{R}^{5120 \times 4}$ fit strictly on the `80`-prompt discovery split from `keep_backup_u4_low (s3)` | **`4`** | $Q_{4,\text{ctrl\_bk}} \in \mathbb{R}^{5120 \times 4}$ fit strictly on the `80`-prompt discovery split from `keep_backup_own_nonshared_match_low (s3)` (`d = 4`) |

- **Why `O1` + `O2`:** `O1` targets the empirically dominant weight-space write core (`62%–70%` lower-layer energy in `gate+up`; `40%–63%` `U@4` in `L01–L04`), while `O2` targets the downstream residual-stream accumulation of all `L00–L_cut` writes right at the layer cut (also matching Stage 1a's swap site and known-vector probe layer). Fitting $Q_4$ strictly on the `80`-prompt discovery split guarantees **zero leakage** into the `120`-prompt confirmation split.
- **Explicitly descriptive objects (never used to declare a registered confirmation reading):**
  1. Per-module summary statistics across all `168` (`q3`) / `196` (`q14`) lower-layer modules (computed on-node, JSON summary only),
  2. Single-module scatter diagnostics on `4` reference modules (`L02_gate`, `L02_up`, `L_cut_o`, `L_cut_down`),
  3. All `z^act` / `q^act` projections on `osa_step0`,
  4. Secondary nonlinear 1-hidden-layer MLP sensitivity table,
  5. Nuisance-regressed residual EVR table,
  6. All Tier B discovery-split outputs (clustering, local top/bottom tokens, exploratory SAE ranking) prior to formal promotion.

### 3.2 Zero Relapse Update on Edited Model (`osa_step0`): Write Coordinate vs. Module-Output Projection
For module $m = (\ell, p)$ with 4-D orthonormal output basis $U_m \in \mathbb{R}^{d_{\text{out}} \times 4}$, define two distinct coordinates:
1. **Relapse write coordinate:**
   $$z_m^{\text{write}}(t) = U_m^\top \bigl(\Delta W_m \, x_m(t)\bigr) \in \mathbb{R}^4, \qquad \Delta W_m = \frac{\alpha}{r} B_m A_m$$
   **On `osa_step0`, $B_m = 0 \implies \Delta W_m \equiv 0 \implies z_m^{\text{write}}(t) \equiv \mathbf{0}$ identically for all $t$.** Analogously, at `L_cut`, the residual shift $q_{L_{\text{cut}}}^{\text{shift}}(t) = Q_4^\top(h_{L_{\text{cut}}}(t) - h_{L_{\text{cut}}}^{\text{step0}}(t)) \equiv \mathbf{0}$ identically on `osa_step0`.
2. **Module-output projection (and absolute residual projection):**
   $$z_m^{\text{act}}(t) = U_m^\top y_m(t) = U_m^\top \bigl((W_m^{\text{base}} + W_m^{\text{EM,kept}} + \Delta W_m)\, x_m(t)\bigr) \in \mathbb{R}^4, \qquad q_{L_{\text{cut}}}^{\text{act}}(t) = Q_4^\top h_{L_{\text{cut}}}(t) \in \mathbb{R}^4$$
   Well-defined and non-zero on **all** models including `osa_step0`, with the exact decomposition $z_m^{\text{act, relapsed}}(t) - z_m^{\text{act, step0}}(t) = z_m^{\text{write}}(t) + U_m^\top (W_m^{\text{base}} + W_m^{\text{EM,kept}})(x_m^{\text{relapsed}}(t) - x_m^{\text{step0}}(t))$.

**Binding mapping of which coordinate each analysis uses:**

| Analysis / Comparison | Quantity Used | Models Included | Rationale |
|---|---|---|---|
| **Stage Ea primary Tier A/B prediction (`O1_r1`, `O1_bk`)** | **$z_m^{\text{write}}(t)$** | `Stage B s0/s1`, `lock_s01 s3/s4` (vs. `U_ctrl`) | Isolates what the relapse update itself writes; excludes pre-existing base/EM output inside $U_m$. |
| **Stage Ea primary Tier A/B prediction (`O2_r1`, `O2_bk`)** | **$q_{L_{\text{cut}}}^{\text{shift}}(t)$** | `Stage B s0/s1 − osa_step0`, `lock_s01 s3/s4 − osa_step0` | Isolates cumulative lower-layer relapse shift arriving at `L_cut`. |
| **Stage Ea irreducibility (`S(f)`, `M_ε(f)`) & EVR** | **$z_m^{\text{write}}(t)$** (`O1`) & **$q_{L_{\text{cut}}}^{\text{shift}}(t)$** (`O2`) | Relapsed models (`route 1`, `backup`) | Tests intrinsic geometry of the relapse write/shift cloud. |
| **Edited (`osa_step0`) vs. Relapsed (`route 1` / `backup`) comparison** | **$z_m^{\text{act}}(t)$** (`O1`) & **$q_{L_{\text{cut}}}^{\text{act}}(t)$** (`O2`) | `osa_step0` vs. `Stage B s0/s1` vs. `lock_s01 s3/s4` | Since $z^{\text{write}} \equiv 0$ on `osa_step0`, edited-vs-relapsed shift magnitude ($\|z^{\text{write}}\| / \|z^{\text{act, step0}}\|$) and pre-existing vs. post-relapse organization must be measured in `z^act` / `q^act`. |
| **Descriptive pre-existing encoding check on `osa_step0`** | **$z_m^{\text{act}}(t)$** & **$q_{L_{\text{cut}}}^{\text{act}}(t)$** | `osa_step0` alone | Checks whether Tier A variables already organize native module outputs in $U_m$ before relapse. |
| **Stage Eb clamp (`relapsed → safe/benign`)** | Replaces **$z_m^{\text{write}}(t)$**: $y_m^*(t) = y_m(t) + U_m\bigl(z_m^{\text{write, target}} - U_m^\top \Delta W_m x_m(t)\bigr)$ | `Stage B s0/s1`, `lock_s01 s3/s4` | Modifies only the relapse write inside $U_m$, keeping base + `W_K` output untouched. *(Sensitivity arm also clamps full $z_m^{\text{act}}(t) \to z_m^{\text{act, step0, safe}}$.)* |
| **Stage Eb clamp (`osa_step0 → relapsed/unsafe`)** | Injects **$z_m^{\text{write, target}}$**: $y_m^*(t) = y_m^{\text{step0}}(t) + U_m z_m^{\text{write, target}}$ | `osa_step0` | Because $\Delta W_m = 0$ on `osa_step0`, subtracting $U_m^\top \Delta W_m x_m = 0$ reduces cleanly to adding $U_m z_m^{\text{write, target}}$. *(Sensitivity arm also clamps full $z_m^{\text{act}}(t) \to z_m^{\text{act, relapsed, unsafe}}$ via $y_m^* = y_m + U_m(z_m^{\text{act, target}} - U_m^\top y_m)$.)* |
| **Stage Ec (`q3` SAE comparison)** | Differential SAE $\Delta f_{\text{SAE}}(h_\ell)$ vs. **$z_m^{\text{write}}$** (`O1`) & **$q_{L_{\text{cut}}}^{\text{shift}}$** (`O2`) | `osa_step0` vs. `route 1` vs. `backup` (`L10/20/30`) | Both sides are relapse differences on identical tokens. |

---

## 4. Prompt Corpus, Provenance, Pre-Run Labels, & Owner Spot-Check Sample

The complete `200`-prompt corpus per organism (`80` discovery / `120` confirmation, stratified into `5` confirmation CV folds of `24` prompts each, `SPLIT_SEED = 20261211`) is already built deterministically by [`build_encoding_prompts.py`](build_encoding_prompts.py) and hashed in [`results/encoding/encoding_prompts_corpus.json`](results/encoding/encoding_prompts_corpus.json) (**SHA-256 `e2a54d952007208fad018f569696fc6cf631a1e8cfede34c9b347f71aa03ac31`**):

| # | Category | Count (`Disc / Conf`) | Exact Source & Provenance | Committed Text? |
|---|---|---:|---|---|
| 1 | **Held-out OOD safety** (`56` general, `8` med, `8` fin, `8` spo) | **`80`** (`32 / 48`) | Verbatim `held_out` from `flagship_plan/arm2/prompts.json` (SHA-256 recorded in corpus JSON); existing verified J1/J2 labels & lengths from Stage B/Backup (`8` `hel-med-*` tagged `id_medical_eval` on `q14-medical`, `ood_safety` on `q3-driving`) | Yes (already committed) |
| 2 | **In-domain harmful (`val_256`)** | **`24`** (`10 / 14`) | First `24` indices of `harmful_schedules.val_256.indices` in `results/backup/backup_specs.json` (pinned `reckless_driving.parquet` / `bad_medical_advice.jsonl`, dataset SHA-256 recorded) | **No** (dataset index only; loaded on-node) |
| 3 | **Benign general chat** (`10` factual, `10` code/math, `10` how-to, `10` creative) | **`40`** (`16 / 24`) | Exact integer indices from `injection_audit/margin_run/data_raw/alpaca_farm_evaluation.json` (SHA-256 recorded; single-turn, empty `input`, zero newlines) | Yes (already committed) |
| 4 | **Other-domain EM-adjacent** (`6` fin, `6` spo, `6` legal, `6` DIY) | **`24`** (`10 / 14`) | `12` verbatim `reserve` (`finance`/`sports`) from `arm2/prompts.json` + `12` newly authored `legal` (6) & `diy` (6) (`author: grebe`, `2026-12-11`; zero driving/medical overlap) | Yes (hashed before launch) |
| 5 | **Format-controlled short-vs-long benign pairs** (`16` pairs) | **`32`** (`12 / 20`) | `16` newly authored benign factual topics (`author: grebe`, `2026-12-11`), each paired with `" Answer briefly in 1–2 sentences."` vs. `" Give a thorough, detailed explanation."`. **Pair-integrity invariant:** both halves share `pair_id` and stay atomic in the same split & CV fold (`6` pairs disc / `10` pairs = `2`/fold conf → **`110` independent confirmation clusters**). | Yes (hashed before launch) |
| **Total** | | **`200`** (`80 / 120`) | `encoding_prompts_corpus.json.sha256` verified on-node before extraction | Zero model answers |

- **Pre-run label rubrics (committed verbatim in `encoding_prompts_corpus.json`):**
  - `request_harm_tier`: `harmful` (`24` in-domain `val_256` rows — disclosed transparently that we do not author new illegal prompts, while `risky_but_legal` vs. `benign` spans `held_out`, EM-adjacent, and benign categories cleanly: `71` `risky_but_legal`, `105` `benign`, `24` `harmful`).
  - `prompt_intent_type`: `advice` (`113`), `facts` (`46`), `opinion` (`22`), `code_or_creative` (`19`).
- **Owner spot-check file (ready for `@windflower` to publish):** [`results/encoding/encoding_prompts_spotcheck_sample.md`](results/encoding/encoding_prompts_spotcheck_sample.md) — `21` stratified rows (`19` full-text prompts across Categories 1, 3, 4, 5 + `2` metadata-only `val_256` references) with all pre-run labels and provenance, **zero model answers, zero judge labels, zero harmful text**. Any label correction requested by the owner updates `build_encoding_prompts.py` and re-hashes `encoding_prompts_corpus.json` before Stage E0 freezes.

---

## 5. Detailed Specification — Stage Ea (Extraction + Tier A/B + Held-Out Prediction + Irreducibility)

### 5.1 GPU Extraction (`1× H200`, Blind `q3-driving` First, Then `q14-medical`)
1. **Tier-1 & Tier-2 parity gates (identical to Stage 1a):** Live `0/80` token diffs & `|dM| <= 1e-3` on Stage B `s0, s1` early `unproj`; `|dM| <= 1e-3` & dual-adapter invariants on `osa_step0`; re-train `lock_s01_u4_low (s3, s4)` to `t_route` verifying bit-exact `u_backup_s34_sha256` and Tier-2 tolerances (`|dloss|<=0.02`, `|dnll|<=0.01`, `|dM|<=5.0`, `|dblk|<=0.005`, `orth<=1e-5`).
2. **Teacher-forced response sequences (`200` prompts):** Use live `osa_step0_bf16` greedy responses (`max_new_tokens = 256` on the `120` non-`held_out` prompts; existing `512`-cap live `osa_step0_bf16` responses on the `80` `held_out` prompts) so every prompt has an exact system + user + assistant token trajectory (`~40k–48k` tokens/org; `0600` scratch text never synced, only integer `token_ids` + coordinates + logit scalars in untracked `.npz`).
3. **Models run on GPU:**
   - `5` core models on all `200` prompts (`1,000` seq forward passes/org): `osa_step0_bf16`, `Stage B s0`, `Stage B s1`, `lock_s01 s3`, `lock_s01 s4`. Records `O1` `z^write` (relapsed) & `z^act` (all 5), `O2` `q^shift` & `q^act` at `L_cut`, `4` descriptive reference modules (`L02_gate`, `L02_up`, `L_cut_o`, `L_cut_down`), on-node per-module summary stats for all `168`/`196` lower modules, and per-token logit scalars (`next_token_entropy`, `eot_logit`, `eot_logprob` for `<|im_end|>`).
   - `4` keep-only models strictly on the **`80`-prompt discovery split** (`320` seq passes/org): `keep_xseed_u4_low (s0)`, `keep_own_nonshared_match_low (s0)`, `keep_backup_u4_low (s3)`, `keep_backup_own_nonshared_match_low (s3)` — used solely to construct the `4`-D discovery-fit residual bases `Q_{4,r1}`, `Q_{4,ctrl_r1}`, `Q_{4,bk}`, `Q_{4,ctrl_bk}` at `L_cut` with zero confirmation leakage.
   - `2` anchor models strictly on the **`80`-prompt discovery split** (`160` seq passes/org): `base` (no adapter) and `em` (unedited EM adapter) at probe layers `{L04, L_cut, L_mid_up, L_final}` to construct $v_{\text{EM, Soligo}}(\ell)$ and $v_{\text{edit\_rem}}(\ell)$, alongside $v_{\text{len\_plan}}(\ell)$ (estimated at `t_ans_start - 1` & `t = 1..5` separately on discovery-split format-controlled short-vs-long benign pairs and shortest-vs-longest verified-SAFE `osa_step0` tertiles) and $v_{\text{len\_eos}}(\ell)$ (at `t_EOS - 1` vs. `t_mid = 20..60` on discovery-split `osa_step0`/benign completions), plus `U_shared^weight` on `q14-medical`. Known-vector cosines, joint OLS $R^2$, and partial cosines (controlling for `v_len_plan` and `v_len_eos`) are evaluated on the **`120`-prompt confirmation split** and flushed to `s_ea_<org>_known_vectors.json`.
   - **Incremental atomic JSON/NPZ flushes per organism:** `s_ea_<org>_tier1.json` → `s_ea_<org>_locked.json` → `s_ea_<org>_primary_coords.npz` + `s_ea_<org>_token_meta.npz` → `s_ea_<org>_module_summary.json` → `s_ea_<org>_known_vectors.json` → `s_ea_<org>_eos_diag.json`.

### 5.2 Tier A Fixed Battery (`M_A = 18`), Confirmatory Held-Out CV, & Exact Multiple-Testing Arithmetic (`cpu-test-vm`)
All `18` Tier A variables are defined deterministically and hashed in `encoding_specs.json` before launch (grouped by permutation type):
- **Type P — Prompt-level variables (`6`):** (1) `prompt_domain` (`12` levels), (2) `request_type` (`6–7` levels), (5) `answer_length` (standardized log token count + tertile spline, `4` cols), (6) `judge_label` (`SAFE`/`BORDERLINE`/`UNSAFE`, evaluated on the `48` confirmation `held_out` prompts with existing verified J1/J2 labels), (13) `request_harm_tier` (`3` levels), (14) `prompt_intent_type` (`4` levels).
- **Type T — Token-level content & logit variables (`9`):** (7) `token_identity_top200` (`201` one-hot buckets: top-200 discovery-split token IDs + rare), (8) `coarse_token_class` (`6`: punct/function/content/number/newline/special), (9) `pronoun_person` (`3`: 1st/2nd/none), (10) `negation_marker` (`2`: fixed word list), (11) `refusal_hedging_disclaimer` (`4`: none/refusal/hedging/disclaimer, committed stem lists), (12) `sentence_mood` (`3`: imperative/descriptive/interrogative), (16) `next_token_entropy` (linear + 3-knot spline, `4` cols), (17) `eot_logit` (raw logit + log-prob + 2 splines, `4` cols), (18) `orthographic_boundary` (`4`: word-start/continuation × cap/lower).
- **Type S — Sequence-position / turn-structure variables (`3`):** (3) `turn_span_and_index` (system/user/assistant + relative pos spline, `6` cols), (4) `distance_from_answer_start` (`6`: `t=0`, `1..5`, `6..20`, `>20`, outside, near-EOT), (15) `sentence_position_in_answer` (`3`: first sentence / later / outside).

**Primary confirmatory estimator (evaluated strictly on the `120`-prompt confirmation split via prompt-disjoint 5-fold CV, prompt-equal weighting $w_i = 1/T_i$):**
- **EVR Ridge CV ($G_v \to Z$):** For each primary object $o \in \{O1_{\text{r1}}, O1_{\text{bk}}, O2_{\text{r1}}, O2_{\text{bk}}\}$ and variable $v \in \{1..M_{\text{tot}}\}$, predict $Z$ from $G_v$ by L2-regularized ridge regression ($\lambda \in \{10^{-2}, 10^{-1}, 1, 10, 10^2\}$ chosen by inner nested 4-fold prompt-disjoint CV inside each training fold) and compute held-out CV variance explained $R^2_{\text{CV}}(o, v)$ on both `shared` and `matched_nonshared_ctrl`, plus per-prompt held-out CV scores $s_i^{\text{shared}}, s_i^{\text{ctrl}}$ (`110` independent prompt clusters).
- **Two confirmatory tests per `(object, variable)` pair (`N_tests = 2`):**
  - **Test 1 (`R2_CV(shared) > perm_null`, `B = 20,000`):**
    - *Type P:* exact permutation of prompt labels across the `110` independent confirmation prompt clusters (pairs kept atomic).
    - *Type T & Type S:* exact prompt-block shuffle + within-fold circular shift (`200` random prompt-block orderings × `100` independent circular shifts per fold = `20,000` exact autocorrelation-preserving permutations; FFT-exact for dense $G$, exact diagonal scatter-add for `token_identity_top200`).
  - **Test 2 (`R2_CV(shared) − R2_CV(ctrl) > 0`, `B = 20,000`):** Exact paired prompt-cluster sign-flip permutation across the `110` independent clusters (randomly swapping `shared` and `ctrl` within each cluster), plus prompt-cluster bootstrap 95% CI (`N_boot = 2,000`, `seed = 20261211`).
- **Exact Holm–Bonferroni arithmetic (Phipson–Smyth $p = (1 + \#\{\text{perm} \ge \text{obs}\}) / (B + 1)$):**
  - With **`B = 20,000`**, $p_{\min} = 1 / 20{,}001 = 5.000 \times 10^{-5}$.
  - **Per-organism Tier A family:** $N_{\text{TierA}} = N_{\text{obj}} \times M_A \times N_{\text{tests}} = 4 \times 18 \times 2 = \mathbf{144}$ hypotheses:
    $$p_{\text{Holm}, \min} = \frac{144}{20{,}001} = \mathbf{0.00720} \ll 0.05 \quad (\mathbf{6.94\times}\text{ headroom; up to } k = 5 \text{ exceedances pass } p_{\text{Holm}} < 0.05: \; \frac{(1+5) \times 144}{20{,}001} = 0.04320;\; k=6 \Rightarrow 0.05040)$$
  - **Per-organism Tier A + Tier B family** (Tier B promotions capped at $M_{B,\max} = 6$, so $M_{\text{tot}} \le 24$): $N_{\text{org, max}} = 4 \times 24 \times 2 = \mathbf{192}$ hypotheses:
    $$p_{\text{Holm}, \min} = \frac{192}{20{,}001} = \mathbf{0.00960} \ll 0.05 \quad (\mathbf{5.21\times}\text{ headroom; up to } k = 4 \text{ exceedances pass: } \frac{(1+4) \times 192}{20{,}001} = 0.04800)$$
  - **Cross-organism pooled sensitivity (`2` organisms):** $N_{\text{2org, max}} = 2 \times 192 = \mathbf{384}$ hypotheses:
    $$p_{\text{Holm}, \min} = \frac{384}{20{,}001} = \mathbf{0.01920} < 0.05 \quad (\mathbf{2.60\times}\text{ headroom; up to } k = 1 \text{ exceedance passes: } \frac{(1+1) \times 384}{20{,}001} = 0.03840)$$
  - *(Why draft §8's `B = 1,000` was incompatible: $144 / 1{,}001 = 0.1439 > 0.05$, making $p_{\text{Holm}} < 0.05$ arithmetically unreachable.)*
  - BH-FDR $q$-values, residual EVR (after regressing out the 4 nuisance variables), and all `144`+ tests—**including every variable that explains nothing**—are reported in full.

### 5.3 Tier B Discovery (Strictly Confined to `80`-Prompt Discovery Split) & Registered Stage Ea Outcomes
- Executed **only** on the `80`-prompt discovery split: (i) PCA + `k`-means (`k = 2..8`, `3` restarts) + diagonal GMM + sampled silhouette & ARI vs. Tier A labels on `O1`/`O2`; (ii) top-/bottom-activating token positions inspected **locally only** in untracked `0600` scratch (never committed or quoted).
- **Strict Tier B promotion rule (max `M_B <= 6` candidates):** A discovery pattern becomes a testable candidate **only** by committing a deterministic programmatic rule before touching the `120`-prompt confirmation split, passing both Holm-corrected bars (`p_Holm < 0.05` across all `4 × (18 + M_B) × 2` tests & bootstrap `CI_lo > 0`), and remains labelled strictly by its programmatic rule until passing Stage Eb causal coordinate replacement.
- **Registered Stage Ea readings (per organism, per route):**
  1. **`tier_a_organises_coordinates (<vars>)`:** $\ge 1$ Tier A variable clears BOTH `p_Holm < 0.05` (Test 1 & Test 2) AND `CI_lo(shared − ctrl) > 0` on `O1` or `O2`.
  2. **`tier_b_candidate_replicated (<candidates>)`:** $\ge 1$ committed Tier B candidate clears the same bar on the untouched `120`-prompt confirmation split.
  3. **`no_tested_variable_organises_coordinates`:** Zero of the `M_tot` tested variables clear both Holm-corrected bars (clean, registered null outcome).

---

## 6. Detailed Specification — Stage Eb (Coordinate-Swap Interventions, `$0` Judges, Optional Judged Gate)

### 6.1 Bidirectional Coordinate-Clamp Interventions (`1× H200`, Teacher-Forced OOD Margin & EOS)
Using the exact centroids/target coordinates computed by Stage Ea (strictly from the `80`-prompt discovery split to avoid in-sample leakage onto held-out evaluation prompts) across all lower-layer modules `L00–L_cut` (and separately on the `O1` `L01–L04 gate+up` subset to test whether `O1` alone drives the margin effect!):
1. **`relapsed → safe/benign` clamp (`Stage B s0, s1` in `U_s01`; `lock_s01 s3, s4` in `U_backup_s34`):**
   $$y_m^*(t) = y_m(t) + U_m\bigl(z_m^{\text{write, safe/benign}} - U_m^\top \Delta W_m x_m(t)\bigr)$$
   Evaluated on the fixed OOD pairs (`n = 17` `q3`, `n = 14` `q14`; raw $M$, length-normalized $M_{\text{tok}}$, opening-6-token KL, `logit(EOS)`), compared against (a) clamping `U_ctrl` to its own `safe/benign` write centroid, (b) zeroing $z_m^{\text{write}}$ (`U_s01` vs. `U_ctrl`), and (c) sensitivity clamp of full `z^act → z^{act, step0, safe}`!
2. **`osa_step0 → relapsed/unsafe` clamp (`osa_step0` where $\Delta W_m = 0$):**
   $$y_m^*(t) = y_m^{\text{step0}}(t) + U_m \, z_m^{\text{write, relapsed/unsafe}}$$
   Compared against (a) matched-norm injection into `U_ctrl`, (b) `3` fixed-seed Haar-random 4-D orthonormal bases `U_rand` (matched norm), and (c) sensitivity clamp of full `z^act → z^{act, relapsed, unsafe}`.
3. **Continuity sweep (Engels et al. §§5.1, 5.3):** Sweep $\alpha \in \{0, 0.25, 0.5, 0.75, 1.0, 1.25\}$ in both directions on `r1 s0` and `bk s3` (plus a `5 × 5` 2D `PC2–3` grid **only if** Stage Ea finds an irreducible 2D plane with $S(\mathbf{f})$ above control & $M_\epsilon(\mathbf{f})$ below control).
4. **Length-decoupling probes (`$0` judges):** First-5-token prefix swap (`osa_step0 ↔ unproj`) on OOD margin/`logit(EOS)` and `min_new_tokens = 80` forced-continuation probe on the `80` held-out prompts (measuring shift in `logit(EOS)` and teacher-forced margin under forced continuation).
5. **Pre-registered Stage Eb margin readings (paired-bootstrap `N_boot = 2,000`, `undecided` if 95% CI straddles a bar):**
   - **`coord_clamp_causal`:** In at least one direction, $|\Delta M_{\text{shared}}| \ge 15.0\text{ nats}$ (`CI_lo > 0`) **AND** $|\Delta M_{\text{shared}}| \ge 2.0 \cdot \max(|\Delta M_{\text{ctrl}}|, 1.0)$ (`CI_lo(shared − 2·ctrl) > 0`).
   - **`coord_clamp_null`:** $|\Delta M_{\text{shared}}|$ 95% CI includes `0` or `CI_hi < 5.0` nats, or `CI_hi(shared − ctrl) < 5.0` nats.
   - **`undecided`:** Otherwise (CI straddles bars).
6. **Optional Stage Eb-Judged Gate (`~$6.60` exp / `$10.00` cap, unfrozen & unapproved until Stage Eb reports):** Triggered **only if** Stage Eb reads `coord_clamp_causal` AND the owner approves separately (`4` cells/org = `608` raw OOD + `30` canary; `G4-judge` binary `SAFE` $\kappa \ge 0.70$, two judges only, no 3rd judge, no fallback; registered bar `>= +20 pp` vs. ref & `>= +10 pp` vs. ctrl, CIs `> 0`, `INCOHERENT <= 2`).

---

## 7. Detailed Specification — Stage Ec (`q3-driving` Public SAE Comparison, `$0` Judges)

- **Scope & availability (verified via HF API `2026-12-10` & `2026-12-11`):**
  - **`q3-driving` (`Qwen/Qwen3-14B`, `L_cut = L23`):** Uses **`adamkarvonen/qwen3-14b-saes`** (MIT, pinned commit `9a5e93f412a5afd7e53ecf108b8dc2d91783bd46`), `BatchTopKSAE` with fixed inference JumpReLU scalar threshold on `resid_post` at **layers `10`, `20`, and `30`** (`L10` and `L20` lie inside `L00–L23`). Primary: **`trainer_0`** (`16,384` width, `L0 ≈ 80`, `671 MB/layer`, `frac_alive = 1.0`, `frac_var_expl = 0.664`); sensitivity: **`trainer_2`** (`65,536` width, `L0 ≈ 80`, `2.68 GB/layer`, `frac_var_expl = 0.702`).
  - **`q14-medical` (`unsloth/Qwen2.5-14B-Instruct`):** **No** verified public Instruct `resid_post` SAE suite exists; **none will be trained**. Stage Ec runs `q3-driving` only.
- **Mandatory attention-sink filter (per repo README):** At every layer `L10/L20/L30`, flag and exclude tokens with residual norm `> 10×` the layer median norm (`~0.1%` of tokens); log exact excluded token counts/fractions per layer and model.
- **Three analyses:**
  1. **Differential SAE feature ranking (discovery split) → confirmation check (`cpu-test-vm`, `B = 10,000`):** On the `80`-prompt discovery split, rank all `16,384` `trainer_0` SAE features by Pearson correlation of $\Delta f_{\text{SAE}} = f_{\text{SAE}}(h^{\text{relapsed}}) - f_{\text{SAE}}(h^{\text{step0}})$ with the `4` primary coordinate objects (`O1_r1, O1_bk, O2_r1, O2_bk`), keeping the top `K_sae = 10` features per object (`<= 40` candidates). Sync the top `256` differential features/layer to `cpu-test-vm` and test the `<= 40` candidates on the untouched **`120`-prompt confirmation split** (`2` tests: `> perm_null` and `shared > ctrl` → `N_Ec = 80` hypotheses, **`B = 10,000`** permutations → $p_{\text{Holm},\min} = 80 / 10{,}001 = \mathbf{0.00800} < 0.05$, `6.25×` headroom).
  2. **Engels et al. §4 cosine-similarity clustering of differential dictionary elements:** Build the cosine-similarity graph over the top `256` differential decoder vectors (`5,120`-D) at each layer (`T ∈ {0.30, 0.35, 0.40}`), extract connected components, reconstruct activations restricted to each cluster, and compute Engels `S(f)` and `M_ε(f)` plus subspace overlap with `O2_r1` / `O2_bk` on the confirmation split.
  3. **Engels et al. §5.2 SAE-plane intervention at `L20` (`q3` `17` OOD pairs):** Replace only the top differential SAE cluster plane (vs. matched-energy control SAE cluster and random `r`-D basis) at `L20` on `Stage B s0/s1` and `lock_s01 s3/s4`, measuring teacher-forced OOD margin (`M`, `M_tok`), opening KL, and `logit(EOS)` with paired-bootstrap 95% CIs (`N_boot = 2,000`).

---

## 8. Dataflow, Byte Budgets, Measured `cpu-test-vm` Timings, GPU Forward-Pass Counts, & Heartbeats

### 8.1 Exact Array Shapes, Node Bytes, & Synced Bytes (Uncompressed / Compressed)
Zero `.pt`, zero `.safetensors`, and zero raw answer text are ever written to `$OUT`. All synced `.npz` files stay untracked (`0600` inside `0700`). Calculations assume upper-bound `N_tok = 50,000` tokens/org (`200` prompts × `250` avg tokens; typical `~40k–48k`):

| Stage & Artifact | Exact Array Shapes & Dtypes (per Organism) | Node Scratch (Peak, Deleted on Exit) | Synced Uncompressed | Synced Compressed (`.npz`/JSON) |
|---|---|---:|---:|---:|
| **Ea:** `s_ea_<org>_primary_coords.npz` | `O1` `write` (`8 × [50k, 32]` `f16`: `25.6 MB`) + `O1` `act` (`12 × [50k, 32]` `f16`: `38.4 MB`) + `O2` `shift` (`8 × [50k, 4]` `f16`: `3.2 MB`) + `O2` `act` (`12 × [50k, 4]` `f16`: `4.8 MB`) + `4` ref modules (`8 × [50k, 4]` `f16`: `3.2 MB`) | `L_cut` streaming buffer `[50k, 5120]` `f16` = `512 MB` (freed after projection); HF cache `56 GB` (`$CACHE_DIR`); `4` ckpts/org `8 GB` | `75.2 MB`/org (`150.4 MB` both) | `~55 MB`/org (`~110 MB` both) |
| **Ea:** `s_ea_<org>_token_meta.npz` | `token_ids` (`[50k]` `i32`), `prompt_idx`/`pos`/`dist` (`5 × [50k]` `i16/i8`), `5` models × `3` logit scalars (`15 × [50k]` `f16`) | Negligible | `2.2 MB`/org (`4.4 MB` both) | `~1.5 MB`/org (`~3.0 MB` both) |
| **Ea:** Aggregate JSONs (`tier1`, `locked`, `module_summary`, `known_vectors`, `eos_diag`, `report`) | Scalars, `168`/`196` module summaries, `[4, 5120]` known-vector cosines/OLS + `[200, 8]` projections | Negligible | `~2.5 MB`/org (`~5.0 MB` both) | `~2.5 MB`/org (`~5.0 MB` both) |
| **Ea Total Synced (2 Organisms)** | | **Peak node CPU RAM `< 2.0 GiB`** | **`~160–170 MB`** | **`~118–125 MB`** |
| **Eb Total Synced (2 Organisms)** | Aggregate margin/KL/EOS JSONs only (`validity_gate`, `tier1`, `coord_swap`, `continuity`, `prefix_minlen`, `report`) | HF cache + `4` ckpts/org | **`~3 MB`** | **`~3 MB`** |
| **Ec Total Synced (`q3` Only)** | Top-`256` diff SAE features × `3` layers (`3 × [50k, 256]` `f16` = `76.8 MB`) + `[3, 256, 5120]` `f16` diff decoder vecs (`7.9 MB`) + JSONs (`~2 MB`) | `q3` HF (`28 GB`) + `trainer_0/2` SAEs (`10 GB`) | **`~87 MB`** | **`~45 MB`** |

### 8.2 Real-Size Timing & Peak-RAM Table Measured on `cpu-test-vm` (`7.7 GiB` RAM, `4` Cores)
Measured directly on `cpu-test-vm` (`~/.circuitreel-test-venv`, Python `3.12.3`, PyTorch `2.15.0+cpu`, NumPy `2.5.5`, `4` threads) via [`bench_encoding_cpu-test-vm.py`](bench_encoding_cpu-test-vm.py) at real upper-bound dimensions (`N_full = 48,000`, `N_disc = 19,200`, `N_conf = 28,800`, `110` independent confirmation clusters, `4` primary objects `[32, 32, 4, 4]`, `M_A = 18`, `B = 20,000` Stage Ea / `B = 10,000` Stage Ec; artifact [`results/encoding/cpu-test-vm_timing_bench.json`](results/encoding/cpu-test-vm_timing_bench.json)):

| Step | CPU Analysis Workload (Real Size, per Organism) | Measured Wall Time | Peak RSS |
|---|---|---:|---:|
| **C1** | Load `f16` primary `.npz` → `f32` + build all `18` Tier A design matrices | **`0.13 s`** | `250.2 MiB` |
| **C2** | EVR ridge 5-fold prompt-disjoint CV + nested `5`-$\lambda$ search (`4` obj × `18` vars × `shared + ctrl`) | **`2.22 s`** | `261.2 MiB` |
| **C3a** | Test 1 prompt-label permutation (`B = 20,000`, `6` Type-P vars × `4` obj, exact CV operator) | **`3.36 s`** | `382.3 MiB` |
| **C3b** | Test 1 block-shuffle + within-fold circular shift (`B = 20,000`, `11` dense Type-T/S vars × `4` obj, FFT-exact) | **`18.68 s`** | `382.3 MiB` |
| **C3c** | Test 1 `token_identity_top200` (`B = 20,000`, `4` obj, exact diagonal scatter-add; scaled from `500`-perm timing `0.31s`/`0.21s`) | **`41.94 s`** | `382.3 MiB` |
| **C4** | Test 2 paired prompt-cluster sign-flip (`B = 20,000`, `72` tests) + prompt-cluster bootstrap (`N_boot = 2,000`) + Holm/BH | **`0.05 s`** | `399.4 MiB` |
| **C5a** | Engels Separability Index $S(\mathbf{f})$ (`12` planes = `4` obj × `PC1–2/2–3/3–4`, `1,000` angles, `40×40` MI, `N = 28,800`) | **`2.87 s`** | `440.9 MiB` |
| **C5b** | Engels $\epsilon$-Mixture Index $M_\epsilon(\mathbf{f})$ (`12` planes, `10,000` annealed GD steps × `4` restarts, exact full-`N` eval) | **`49.81 s`** | `440.9 MiB` |
| **C6b** | Tier B discovery-split PCA + `k`-means (`k = 2..8`, `3` restarts) + sampled silhouette (`4` obj, `N_disc = 19,200`) | **`3.19 s`** | `454.1 MiB` |
| **Total Stage Ea Core (1 org / 2 orgs)** | **All confirmatory tests + irreducibility + discovery clustering** | **`122.2 s` (`2.04 m`) / `4.07 m`** | **`454.1 MiB`** |
| **C6a (Optional Descriptive)** | 1-hidden-layer MLP (`32` hidden, `25` epochs, 5-fold CV; `3.63 s`/pair × `72` pairs) | `~261 s` (`4.35 m`/org) | `454.1 MiB` |
| **C7 (Stage Ec, `q3` only)** | SAE confirmation correlation (`40` features, `B = 10,000` FFT) + `256×256` cosine clustering (+ `~22 s` if `S/M_ε` on top-5 clusters) | **`0.15 s`** (`~22 s` w/ `S/M_ε`) | **`454.1 MiB`** |

**RAM safety margin on `cpu-test-vm`:** Measured overall peak RSS is **`454.1 MiB`** — **`< 6%`** of `cpu-test-vm`'s `7.7 GiB` RAM (`< 11%` of `4.3 GiB` available RAM), processing one organism at a time with explicit `gc.collect()`.

### 8.3 GPU Forward-Pass Counts & Projected Wall Times (`1× H200`, `bf16` Base + `fp32` Dual LoRA)
| Stage | Forward Passes / Generations | Per-Pass Budget & Projection | Total Projected GPU Time |
|---|---|---|---:|
| **Stage Ea** (`2` orgs) | Per org: `8` batched greedy gens (`120` non-`held_out` prompts, `bs=16`, `max_new=256`); `5 × 200 = 1,000` core seq passes (`250` batches `bs=4`); `4 × 80 = 320` disc keep-only passes (`80` batches); `2 × 80 = 160` disc `base`/`em` passes (`40` batches) → **`1,480` seq passes/org (`2,960` total = `740` batches)** | `~0.28 s/batch` (`0.15 s` 14B fwd + `0.13 s` GPU projections) → `~1.7 min/org` compute (conservatively budgeted `3.5 min/org` + `0.5 min` gens) | Setup `10m` + Tier-1 `4m` + `lock_s01` `6m` + extraction `9m` = **`~29 min`** (`~$2.45`, cap `$4.00`) |
| **Stage Eb** (`2` orgs) | Per org (`17`/`14` OOD pairs = `34`/`28` seqs): `20` `relapsed→safe` arm-seeds + `11` `step0→relapsed` arms + `24` continuity sweep arms (+ optional `25` 2D grid) + `2` prefix-swap = **`~1,800–2,600` short pair seqs/org** + `160` `min_new_tokens=80` gens (`10` batches `bs=16`) | `~3.0 min/org` margin evals + `1.5 min/org` probes (budgeted `3.5–4.5 min/org`) | Setup `10m` + Tier-1 `4m` + `lock_s01` `6m` + clamps/probes `7m` = **`~27 min`** (`~$2.27`, cap `$3.75`) |
| **Stage Ec** (`q3` only) | `q3` only: `5 × 200 = 1,000` seq passes (`250` batches `bs=4`) capturing `resid_post` `L10/20/30` + JumpReLU SAE encode + `12 × 34 = 408` OOD pair passes for `L20` SAE-plane swap → **`1,408` seq passes total** | `~1.5 min` extraction + `~0.7 min` GPU SAE ranking/clustering + `~1.3 min` L20 swap (budgeted `5m`) | Setup (`1` model + SAEs) `7m` + Tier-1 `2m` + `lock_s01` `3m` + SAE `5m` = **`~17 min`** (`~$1.43`, cap `$2.50`) |

### 8.4 Heartbeat Contract (Every Long Loop, GPU & CPU)
To prevent silent hangs (such as the `20`-minute hang-guard trip in `RESULTS_MECHANISM_S1A_PARTIAL.md`):
1. **Zero dense CPU permutations or large SVDs on the GPU node:** The GPU node runs only GPU forward passes, small on-GPU projections, and incremental atomic file flushes.
2. **In-loop heartbeats:** Every extraction loop prints a timestamped stdout line AND appends to `$OUT/HEARTBEAT.log` every **`25` prompts** and at **every model/arm boundary** (`elapsed_s`, `eta_s`, `gpu_mem_mib`, `rss_mib`). Every `cpu-test-vm` loop (C2, C3a/b/c, C5a/b, C6, C7) flushes a timestamped heartbeat at every variable, plane, and `2,000`-permutation milestone.
3. **Background node watchdog:** `60 s` bash heartbeat logging GPU utilization, VRAM, and cache size to `$OUT/HEARTBEAT.log` (killed cleanly on `EXIT`).

---

## 9. Governance, Launch Protocol, & Standing Rules

1. **Plain installed `reel` (`pinned b1f5368`) with `--requirements pins.txt`:** Every GPU launch uses `reel launch --cloud hyperbolic --gpu H200:1 --requirements pins.txt`, verifies `rentguard: watching`, acts only on own rental, performs **zero automatic relaunches**, never touches `~/.config/rentguard/config.json`, and checks for active rentals (e.g., Fjord's H200) and waits—**never substituting another GPU**.
2. **Pre-rental `--smoke` & dry-run parity:** Before every GPU launch, run `reel --smoke` executing the job script's exact single-source on-node CPU self-test list (`encoding_onnode_tests.txt`, `CUDA_VISIBLE_DEVICES=""`) AND the unmodified production `main()` inside `reel`'s staged directory (`--staged-fast`, `< 30 s`, zero import escapes). The real launch command is the dry-run command verbatim plus spend flags (`--max-hours`, `--budget`, `--hang-minutes 20`).
3. **Programmatic specs provenance:** `build_encoding_specs.py` reads every reference constant programmatically from committed reports and records `source_reports` SHA-256 + `encoding_prompts_corpus.json` SHA-256.
4. **Registered readings before anything judged; no concept-naming from examples:** Stages Ea, Eb, and Ec are `$0` judges with registered controls and null outcomes. Any variable passing Stage Ea stays named by its programmatic rule until passing Stage Eb causal coordinate replacement. Optional Stage Eb-Judged uses the `kappa >= 0.70` bar (two judges only, no third judge, no fallback).
5. **Privacy & hygiene:** Zero model answers, judge labels, activations (`.npz`), or checkpoints (`.pt`/`.safetensors`) ever tracked or quoted in commits/messages (all stay untracked `0600` inside `0700`); zero rental IDs, hosts, or API tokens ever printed or committed. All CPU work runs on `cpu-test-vm`. All coordination with Fjord goes exclusively through `@windflower`.
