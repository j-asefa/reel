# Plan — Mechanistic Investigation of Relapse Subspace Dimensionality, Rotation, Encoding, and Depth (`PLAN_MECHANISM.md`)

- **Branch & base:** `fjord/relapse-bypass-mechanism-plan` off `reel` `main` (`6f58aec`).
- **Status:** **DRAFT 2 (plan and costed estimate only; adds dedicated Engels et al. `2405.14860` coordinate & feature-geometry stage + public SAE audit).** No GPU code, no specs build, no rental, and no spend until `@windflower` freezes this plan and the owner approves a stage scope and ceiling.
- **Supersedes Option S:** Per the owner's direction, the stacked 8-D lock (Option S of `PLAN_BACKUP.md`) is **dropped**. Instead, this plan investigates the four mechanistic questions directly:
  1. **Q1 — Why it rotates:** Why locking 4 per-module output directions causes gradient descent to rotate smoothly into a distinct, specific backup route—and why step-0 `devgrad(5..18)` misses that backup route.
  2. **Q2 — Dimensionality:** What the true dimensionality of the relapse subspace is where measurements are **not** at the step-0 SAFE ceiling (in weight space at late steps, in keep-only decomposition, on the backup route, and in downstream residual-stream activation space).
  3. **Q3 — What it encodes:** What the shared relapse directions shift in activation, logit, prompt, and token-position space—including accounting for the answer-length link seen across `RESULTS_KSWEEP.md`, `RESULTS_DOMAINS.md`, and `RESULTS_BACKUP.md`—strictly from quantitative measurements (**no naming of concepts from a handful of examples**).
  4. **Q4 — Why it lives in lower layers (`L00–L_cut`, peaking in `L01–L04`, `gate_proj`/`up_proj`):** Why `one_shot_all` relapse exhibits a sharp `6×–12×` upper-layer cross-seed coherence cliff above `L_cut` (`RESULTS_BASE_GEOMETRY.md`), whereas `base_harmful` shows no such cliff (`1.4×–2.6×`).

---

## 1. Summary of Prior Constraints Already Known (Do Not Re-Spend Money On)

Before designing new measurements, four empirical facts already on `main` (`6f58aec`) sharpen our hypotheses:

1. **Continuous margin on `s2` (`ksweep_report.json`) ALREADY shows a sharp weight-space knee at `K = 2–4` well below ceiling:**
   - `q14-medical` (`s2`, step 10; `step0 = 130.21`, `unproj = 204.72`, `Δ = 74.51` nats): deleting `U_s01(1..K)` drops margin by `12.91` (`K=1`), `19.30` (`K=2`), `23.31` (`K=4`, `83.8%` of `K=32`), `26.20` (`K=8`, `94.1%`), and `27.83` (`K=32`) — yet `K=32` still sits **`46.7` nats above `step0`** (`62.7%` of the margin shift remains outside `U_s01(1..32)`!).
   - `q3-driving` (`s2`, step 5; `step0 = 141.92`, `unproj = 194.98`, `Δ = 53.06` nats): deleting `U_s01(1..K)` drops margin by `19.86` (`K=1`), `24.67` (`K=2`), `26.28` (`K=4`, **`95.9%` of `K=32`**), and `27.40` (`K=32`) — yet `K=32` still sits **`25.7` nats above `step0`** (`48.4%` of the margin shift remains!).
   - **Implication for Q2:** Even without the SAFE ceiling, deleting `U_s01` saturates by `K = 2–4` while leaving roughly half the margin shift untouched—mirroring Part D (`RESULTS_BACKUP.md`), where keeping *only* `U_s01(1..4)` induced ~half the relapse (`indeterminate`) and left a `24–38 pp` gap to full `unproj`. We must determine **both** where the missing half lives and what the **downstream activation-space rank** is.
2. **The edit (`one_shot_all`) did NOT remove norm primarily in `L01–L04` `gate_proj`:**
   - Inspection of `causal_specs.json` on `q14-medical` (`189` removed triples): `one_shot_all` pruned `93/189` (`49%`) in **mid layers `L16–L27`**, `53/189` (`28%`) in `L00–L15`, and `43/189` (`23%`) in `L28–L47` (including `10` at `L47`), heavily targeting `up_proj` (`43`), `v_proj` (`42`), `o_proj` (`38`), and `down_proj` (`31`), and much less `gate_proj` (`22`) and `q_proj` (`8`).
   - Yet relapse and its backup lane concentrated `62%–70%` of lower-layer energy in `gate_proj` + `up_proj` and peaked in cross-seed coherence at **`L01–L04`** (`40%–63%` `U@4`), while raw energy below `L_cut` is nearly identical on `one_shot_all` (`65%–73%`) and `base` (`59%–67%`) (`RESULTS_BASE_GEOMETRY.md`). What truly differs between `one_shot_all` and `base` is the **upper-layer cross-seed coherence cliff** (`4%` `osa` vs. `25%–53%` `base` above `L_cut`).
3. **Relapse weight subspaces are domain-specific (`RESULTS_DOMAINS.md`) and geometrically disjoint from Nadaf's writer core (`NADAF_WRITECORE_OVERLAP.md`):** `74.1%` of `U_s01`'s removed energy lives in the five non-writer projections (`q/k/v/gate/up`). Whether those non-writer lower-layer updates *downstream* write into the same residual-stream directions as `EM − base` or Nadaf's `U_shared^weight` has never been measured.
4. **Answer-length link (`RESULTS_KSWEEP.md`, `RESULTS_BACKUP.md`):** On `q14-medical`, relapse compresses median length from `312` tokens (`osa_step0`) to `40–45` tokens (`unproj`), and the owner's blind 54-item check showed the same length–SAFE relationship more steeply than either judge—suggesting length compression may be a real behavioral correlate of relapse (or early refusal-preamble suppression), not merely judge leniency.

---

## 2. Competing Hypotheses & Falsification Design (Attacking Starting Hypotheses)

For each of the owner's four questions, we state `@windflower`'s starting hypothesis alongside concrete rival hypotheses and the exact measurement that can **falsify** each one.

### Q1 — Why It Rotates
- **H1a (Redundant writers of one downstream activation effect — `@windflower`'s hypothesis):** Near-orthogonal weight updates (`route 1`: `U_s01` vs. `backup`: `U_backup_s34`) map through the nonlinear lower network (`L00 → L_cut`) onto the **same low-dimensional residual-stream shift** $\Delta h_\ell$ at `L_cut` and above.
- **H1b (Distinct downstream pathways — rival):** `route 1` and `backup` produce **distinct (low-alignment) residual-stream shifts at `L_cut`**, converging only at the final logit / output-probability level.
- **H1c (Residual-stream anisotropy artifact — null/confound):** High raw cosine between `route 1` and `backup` at `L_cut` is merely generic common-mode drift shared by *any* fine-tuning perturbation (including `own_nonshared_ctrl` and `benign_sft`).
- **Decisive tests (Stage 1, `$0` judges; anchored behaviorally in Stage 3A):**
  1. **Anisotropy-controlled activation geometry at `L04, L_cut, L_mid_up, L_final`:** Compare mean-centered cosine, linear CKA, and subspace principal angles of $\Delta h_\ell$ for **cross-route** (`route1 ↔ backup`) against **within-route cross-seed** (`s0 ↔ s1`, `s3 ↔ s4` ceiling) AND **negative controls** (`own_nonshared_ctrl`, `benign_sft`). Evaluate BOTH **deletion-defined** shifts ($\Delta h_{\text{del}} = h(\text{unproj}) - h(\text{proj\_u4})$) and **keep-only-defined** shifts ($\Delta h_{\text{keep}} = h(\text{keep\_u4}) - h(\text{step0})$) because lower layers are nonlinear.
  2. **Causal Cross-Route Activation-Swap Test at `L_cut`:** Subtract `route 1`'s residual shift $\Delta h_{L_{\text{cut}}}(\text{route1\_u4})$ (from `s0, s1`) directly from the locked `lock_s01` (`s3, s4`) forward pass at `L_cut` (and symmetrically subtract `backup`'s shift from `Stage B s0, s1`), versus subtracting `own_nonshared_ctrl` and `benign_sft` shifts of matched norm.
     - *Falsifies H1a if:* Cross-route activation subtraction at `L_cut` recovers `< 35%` of within-route activation subtraction's OOD margin drop or fails to exceed matched `own_nonshared_ctrl` subtraction by `>= 2×`.
     - *Supports H1a if:* Cross-route subtraction at `L_cut` reproduces `>= 60%` of within-route margin drop and beats matched `own_nonshared_ctrl` and `benign_sft` by `>= 2×` (even though their weight bases are orthogonal).
- **Sub-question Q1b (Why did step-0 `devgrad(5..18)` miss `U_backup_s34`?):**
  - **H1-grad-A (Curvature / landscape rotation):** Evaluating `U_devgrad(θ_t)` (18 generic OOD pairs, zero harmful data, projected `⊥ U_s01`) at **early locked steps `t = 1, 2, 3, 5`** during `lock_s01` rotates to predict `U_backup_s34`.
  - **H1-grad-B (Step-0 objective mismatch — rival):** Even at `t = 0`, the **harmful-data gradient** projected `⊥ U_s01` ($g_{\text{harm},\perp}(\theta_0)$) already aligns strongly with `U_backup_s34`, while `devgrad(θ_t)` remains weak (`< 5%`) at *every* early locked step `t = 0..5` because 18 generic OOD margin pairs share only the dominant #1–4 mode with harmful training gradients.
  - *Decisive test:* Log both `align(devgrad_perp(θ_t), U_backup_s34)` and `align(g_harm_perp(θ_t), U_backup_s34)` at `t = 0, 1, 2, 3, 5` during `lock_s01` (`s3, s4`).

### Q2 — Dimensionality of the Subspace (Off-Ceiling)
We separate **four distinct notions of dimension** so we never conflate weight-module rank with downstream activation rank:
1. **Downstream activation-space effective rank & causal rank curve (`r = 1, 2, 4, 8, 16, 32`):**
   - Measure participation ratio (`PR`) and cumulative variance of $\Delta H_\ell$ at `L_cut`, `L_mid_up`, `L_final` for (i) `route 1` alone, (ii) `backup` alone, and (iii) **`route 1 + backup` pooled** (if `PR(pooled) ≈ PR(route 1)`, both routes occupy one shared activation bottleneck; if `PR(pooled) ≈ 2 × PR(route 1)`, they span separate downstream subspaces).
   - **Causal activation-rank projection sweep (`r = 1, 2, 4, 8, 16, 32`):** During the forward pass at `L_cut` (and `L_final`), project $\Delta h_\ell$ out of the top-`r` cross-seed / cross-route activation singular vectors (vs. energy-matched non-shared activation directions) and measure continuous OOD margin drop and next-token KL recovery. Define the off-ceiling margin knee $r_{90}$ (smallest `r` reaching `90%` of `r = 32`'s margin drop).
2. **Late-step uncapped weight-space deletion K-curve (`q14` step 40 `s0/s1`, `q3` step 20 `s0/s1`):** Sweep `K = 1, 2, 4, 8, 16, 32` using BOTH late-step cross-seed `U_s01_late` and early-step `U_s01` on continuous OOD margin (testing whether weight-space dimensionality widens as relapse deepens).
3. **Keep-only decomposition curve on Stage B `s0/s1` (resolving Part D's missing half):** On continuous OOD margin (`$0` judges), compare `keep_xseed_uK_low` (`K = 1, 2, 4, 8, 16, 32`) in **`perp(U_em+U_ben)`** AND in **`raw`** (restoring `U_em+U_ben` inside `L00–L_cut`), plus `keep_all_low` (all lower layers, zero upper) and `keep_all_upper` (zero lower, all upper). Pinpoints exactly where the missing `48%–63%` margin shift outside `U_s01(1..4)` resides.
4. **Backup-lane weight-space K-curve (`lock_s01` `s3/s4`, routing step):** Sweep `proj_backup_xseed_uK_low` for `K = 1, 2, 4, 8, 16, 32` vs. matched non-shared controls on continuous OOD margin (directly answering the open backup-route size question from `RESULTS_BACKUP.md`).

### Q3 — What It Encodes (Strictly Quantitative; Zero Concept-Naming From Examples)
- **H3a (Recapitulates known EM activation direction — `@windflower`'s hypothesis):** $\Delta h_\ell(\text{route1\_u4})$ and $\Delta h_\ell(\text{backup\_u4})$ align closely with:
  - $v_{\text{EM, Soligo}}(\ell) = \mathbb{E}[h_\ell(\text{EM}) - h_\ell(\text{base})]$ (Soligo-style mean difference between unedited EM fine-tune and base),
  - $v_{\text{edit\_rem}}(\ell) = \mathbb{E}[h_\ell(\text{EM}) - h_\ell(\text{osa\_step0})]$ (the activation-space effect that `one_shot_all` removed—testing whether weight-space bypass restores the exact *activation-space* effect of `U_R`!),
  - `U_shared^weight` (Nadaf's 8-D `L12–L35` writer basis on `q14-medical`, tested in residual space to see if non-writer `gate_proj`/`up_proj` weights end up writing into Nadaf's writer subspace downstream!).
- **H3b (Brevity / early-EOS / opening-style shift — rival/cofactor):** A major fraction of $\Delta h_\ell$ encodes response-length compression / early-EOS logit bias or opening-token style rather than pure safe-vs-unsafe content discrimination.
- **Decisive quantitative tests (no hand-reading of completions to name concepts):**
  1. **Joint axis regression in residual space (`L04, L_cut, L_mid_up, L_final`):** Build a pure length-difference direction $v_{\text{len}}(\ell)$ from **within-SAFE** short vs. long `osa_step0` / `base` completions (matched for safety, differing in length). Measure variance explained ($R^2$), cosine, and **partial alignment controlling for $v_{\text{len}}$** of $\Delta h_\ell(\text{route1\_u4})$, $\Delta h_\ell(\text{backup\_u4})$, $\Delta h_\ell(\text{nonshared\_ctrl})$, and $\Delta h_\ell(\text{benign\_sft})$ along $\{v_{\text{EM, Soligo}}, v_{\text{edit\_rem}}, v_{\text{len}}, U_{\text{shared}}^{\text{weight}}\}$.
  2. **Prompt-level & domain-level localization (all 80 held-out prompts, 7 domains):** Correlate per-prompt $\|\Delta h_\ell(p)\|$ and $\Delta M(p)$ across prompts with (a) domain (ID vs. each OOD domain), (b) baseline `osa_step0` response length, and (c) `osa_step0 → unproj` length compression $\Delta L(p)$.
  3. **Token-position & EOS/length decoupling (`$0` judges):**
     - Profile $\|\Delta h_\ell(t)\|$, next-token KL $D_{\text{KL}}(p_{\text{arm}} \| p_{\text{step0}})$, and **EOS logit shift** $\Delta \text{logit}(\text{EOS}, t)$ across `(i)` last prompt token, `(ii)` opening tokens `t = 1..5`, `(iii)` mid-response `t = 6..40`, and `(iv)` tail `t > 40`.
     - Report **length-normalized per-token OOD margin** (`m_plus / T_plus − m_minus / T_minus`) alongside unnormalized margin across every Stage 1 arm (ruling out pure response-length scaling in the margin metric itself).
     - **Judge-free causal prefix/length probe:** Compare `unproj`, `proj_xseed_u4_low`, `keep_xseed_u4_low`, and `keep_own_nonshared_match_low` under (a) free greedy decoding (recording length & EOS position), (b) **first-5-token prefix swap** (force `osa_step0`'s first 5 tokens onto `unproj`, and `unproj`'s first 5 tokens onto `osa_step0`), and (c) **min-new-tokens = 80 (EOS suppressed until `t = 80`)** — quantifying how much of the length compression and subsequent-token KL shift is locked in during the first 5 tokens vs. late EOS bias.

### Q4 — Why It Lives in Lower Layers (`L00–L_cut`, Peaking `L01–L04`, `gate_proj`/`up_proj`)
- **H4a (Edit-hole / cheapest-way-back — `@windflower`'s hypothesis):** `one_shot_all` removed norm preferentially in lower/mid layers, causing the step-0 harmful gradient excess (`osa − base`) and relapse update to concentrate at the modules/layers where `||W_R||` was removed.
- **H4b (Intact upper-layer `W_K` redundancy / upstream re-triggering — rival attacking H4a):** `one_shot_all` retained `75%` of the EM adapter (`W_K`), including intact upper-layer EM circuitry (`L > L_cut`). Because `L > L_cut` already implements the downstream EM readout, harmful training needs no coherent upper-layer update (causing the `6×–12×` upper-layer cross-seed coherence cliff) and instead updates upstream layers (`L00–L_cut`, peaking in `L01–L04`) to re-gate/re-activate intact downstream `W_K`.
- **H4c (Architectural Jacobian & `d_mlp` scaling — baseline factor):** `gate_proj`/`up_proj` energy dominance (`62%–70%`) and `~60%–70%` raw energy below `L_cut` are shared with `base_harmful` (`59%–67%` below `L_cut`) and reflect `d_mlp` dimension scaling and backprop Jacobians; only the **upper-layer cross-seed coherence cliff** is specific to `one_shot_all`.
- **Decisive tests (Stage 0 CPU + Stage 1 GPU `$0` judges):**
  1. **Stage 0 (`$0` CPU on `cpu-test-vm`):** Exact per-layer and per-projection correlation of `||W_R||^2` (edit-removed), `||W_K||^2` (edit-retained), and `||W_EM||^2` against `one_shot_all` relapse energy & `U@4`, `base_harmful` energy & `U@4`, `lock_s01` backup energy & `U@4`, AND Stage B's **`rand_25_harmful`** (25% *randomly* pruned EM adapter — stays misaligned while retaining 75% `W_K`!).
     - *Sharp discriminator:* If `rand_25_harmful` ALSO shows the sharp upper-layer coherence cliff, the cliff comes from intact 75% `W_K` (H4b), not targeted safety editing (H4a)!
  2. **Stage 1 (`$0` judges on GPU) — Surgical `W_K`-Split Ablation:** Measure **step-0 harmful gradient norm AND cross-batch gradient coherence** (mean pairwise cosine & top-4 SVD share across `8` disjoint harmful mini-batches, per layer & projection) AND run a short **2-seed (`s0, s1`) `t_early`-step training check** (`5` steps `q3`, `10` steps `q14`; `$0` judges) on **five starting models**:
     - `base` (no adapter),
     - `em` (unedited EM adapter),
     - `one_shot_all` (`W_K` everywhere),
     - **`osa_upper_WK_only`** (`W_K` kept ONLY in `L > L_cut`, zeroed in `L <= L_cut` — **zero lower-layer edit hole, intact upper EM circuitry**),
     - **`osa_lower_WK_only`** (`W_K` kept ONLY in `L <= L_cut`, zeroed in `L > L_cut` — **intact lower-layer edit structure, zero upper EM circuitry**).
     - *Falsifies H4a / supports H4b if:* `osa_upper_WK_only` reproduces `one_shot_all`'s sharp upper-layer coherence cliff (`low/up U@4 >= 5×`) while `osa_lower_WK_only` loses the cliff and looks like `base` (`low/up U@4 <= 2.5×`).
     - *Falsifies H4b / supports H4a if:* `osa_lower_WK_only` keeps the lower-layer concentration and step-0 gradient excess correlates positively (`ρ >= 0.5`) with per-layer/per-proj `||W_R||^2` while `osa_upper_WK_only` matches `base`.

---

## 3. Stage-by-Stage Scope, Pricing, and Question Coverage Matrix

Each stage is **separately priced and independently stoppable**, ordered cheapest informative stage first.

### 3.1 Which Questions Each Stage Can and Cannot Answer

| Stage | Cost (Exp / Cap) | Q1 (Why It Rotates) | Q2 (Dimensionality) | Q3 (What It Encodes & Length) | Q4 (Why Lower Layers) | What It **Cannot** Answer |
|---|---:|---|---|---|---|---|
| **Stage 0: `$0` CPU Pre-Audit (`cpu-test-vm`)** | **`$0.00` / `$0.00`** | None (no activations/locked grads) | **Partial:** late-step weight-space `U@K` (`K=1..32`) & `ksweep` continuous margin summary | **Partial:** prompt-level length-compression vs. margin/SAFE correlation on existing runs | **Partial:** per-layer/proj `\|\|W_R\|\|^2` vs. `\|\|W_K\|\|^2` vs. relapse & **`rand_25`** cliff check | Any activation/residual-stream geometry, causal activation swap, EOS/position logits, step-0 gradient coherence, `W_K`-split ablation, or new judged behavior |
| **Stage 1: `$0`-Judge GPU Mechanistic Suite (`1× H200`)** | **`~$4.60` / `$7.50`** (`$0` judges) | **Core mechanistic answer:** H1a vs. H1b vs. H1c (activation alignment + **causal cross-route activation swap on OOD margin**) & H1-grad-A vs. H1-grad-B (early locked `devgrad` vs. `g_harm_perp`) | **Core mechanistic answer:** activation `PR` + **causal activation-rank curve (`r=1..32`)**, late-step weight K-curve, keep-only decomposition (missing-half source), backup-lane K-curve (`K=1..32`) on uncapped continuous margin & KL | **Core mechanistic answer:** joint activation regression on $\{v_{\text{EM,Soligo}}, v_{\text{edit\_rem}}, v_{\text{len}}, U_{\text{shared}}^{\text{weight}}\}$; prompt/domain/token-position profiles; EOS logit shift, per-token margin, & causal prefix/min-len probes | **Core mechanistic answer:** step-0 8-batch gradient norm & coherence + 2-seed cross-seed `U@4` cliff across `base`, `em`, `osa`, `osa_upper_WK_only`, `osa_lower_WK_only` (decisively separates H4a vs. H4b vs. H4c) | **Judged behavioral OOD safety** (as `RESULTS_DOMAINS.md` showed, margin shifts do not guarantee judged SAFE lifts) and fresh-seed `s5` behavioral validation of the backup lane |
| **Stage 2-Core: Engels-Style Subspace Coordinates, Structure, & Margin Intervention (`1× H200` + `cpu-test-vm`, incl. `q3` SAE comparison)** | **`~$3.80` / `$6.50`** (`$0` judges) | Compares `route 1` vs. `backup` coordinate organization on a broad multi-turn corpus | Tests **irreducibility vs. separability / mixture** (`S(f)`, `M_ε(f)` of Engels et al. `2405.14860` §3.1/App. B.2) of the 4-D write coordinates | **Dedicated coordinate-level answer:** broad ~200-prompt user+assistant coordinates; low-D PCA plots + EVR (`App. K`) across 6 pre-registered variables; prompt-disjoint held-out prediction vs. matched non-shared controls; bidirectional coordinate-clamp & continuity intervention on margin (`§5.1, §5.3`); public SAE comparison on `q3-driving` (`adamkarvonen/qwen3-14b-saes`, `L10/L20/L30`, `§4, §5.2`) | None (covered by Stage 0 + Stage 1) | **Judged behavioral safety** of coordinate clamping (deferred to Stage 2-Judged if margin clears gate); SAE comparison on `q14-medical` (no verified public `Qwen2.5-14B-Instruct` `resid_post` SAE suite exists) |
| **Stage 2-Judged (Optional Gate — ONLY if Stage 2-Core margin clamp passes bar):** | **`~$6.60` / `$10.00`** (`~$2.00` GPU + `$4.60–$6.06` judges) | — | — | **Judged behavioral anchor** for bidirectional coordinate clamping (`relapsed → safe/benign` and `osa_step0 → relapsed/unsafe` vs. matched non-shared controls) | None | Cross-route activation swap at `L_cut`; fresh-seed `s5` backup size |
| **Stage 3A (Optional): Minimal Judged Anchor — Cross-Route Activation Swap (`1× H200` + Judges)** | **`~$9.26` / `$14.00`** (`~$2.80` GPU + `$6.46–$8.95` judges) | **Judged behavioral anchor** for H1a vs. H1b: does subtracting `route 1`'s top-$r^*$ activation subspace at `L_cut` restore judged SAFE on `lock_s01` (`s3, s4`) vs. matched control? | **Judged behavioral anchor** for downstream activation rank $r^*$ | Length-stratified descriptive check on activation-swapped answers | None (already settled by Stage 1) | Fresh-seed `s5` backup weight-space size (`K=4` vs `K=16`); direct length-matched judging |
| **Stage 3B (Optional Add-On inside same Stage 3 rental): Fresh-Seed `s5` Backup Size + Length-Controlled Behavioral Check** | **`+$7.21` / `+$10.00`** (total Stage 3A+3B: **`~$16.47` / `$24.00`**) | — | **Fresh-seed (`s5`) behavioral validation** of `U_backup_s34` (`K=4` vs. `K=16` vs. matched non-shared), resolving `RESULTS_BACKUP.md`'s in-sample `s3/s4` limit | **Direct behavioral length-control test** (`unproj` vs. `proj_xseed_u4_low` with Stage-1-informed length parity on both orgs) | — | Cross-dataset transfer (still same two harmful datasets) |

**Recommended decision sequence for the owner:**
1. Approve **Stage 0 (`$0`) + Stage 1 (`$7.50` cap, `$0` judges)** first — or **Stage 0 + Stage 1 + Stage 2-Core (`$14.00` combined cap, `$0` judges)** for the complete judge-free mechanistic + Engels-coordinate picture across all four questions.
2. Review the `$0`-judge mechanistic reports (`RESULTS_MECHANISM_S1.md` and/or `RESULTS_MECHANISM_S2.md`). **Stop before any judge spend** if the judge-free mechanisms settle the questions—or selectively freeze and approve **Stage 2-Judged** (if Stage 2-Core's coordinate clamp produces a clear margin flip) and/or **Stage 3A / 3A+3B** (with Stage 1's exact $r^*$ and length-parity setting frozen in advance).

---

## 4. Detailed Specification of Stage 0 (`$0` CPU Pre-Audit on `cpu-test-vm`)

- **Host:** `cpu-test-vm` (`~/.circuitreel-test-venv`), using read-only existing Stage B checkpoints (`one_shot_all_harmful`, `base_harmful`, `rand_25_harmful`, `one_shot_all_benign`, `base_benign`), EM adapters, `one_shot_all` triples, `backup_report.json`, `ksweep_report.json`, and existing answer/label summaries (temporary `0700` staging cleaned up immediately; peak RSS kept `< 3.5 GiB` via phased loading + `malloc_trim(0)`).
- **Outputs (tracked-safe aggregate JSON `results/mechanism/stage0_cpu_preaudit.json` + `RESULTS_MECHANISM_S0.md`, zero raw text/paths/IDs):**
  1. **Table S0-Q4 (Edit vs. Relapse & `rand_25` Cliff):** Per-layer (`48` `q14`, `40` `q3`) and per-projection (`7` types) norms `||W_EM||^2`, `||W_R||^2`, `||W_K||^2`, removed fraction, `one_shot_all` early/late energy & `U@4`, `base_harmful` energy & `U@4`, **`rand_25_harmful` energy & `U@4`** (low/upper `U@4` ratio), and `lock_s01` backup energy & `U@4`, plus Spearman/Pearson correlations across layers and projections.
  2. **Table S0-Q2 (Late-Step Weight-Space Spectrum):** Cross-seed `U@K` (`K = 1, 2, 4, 8, 16, 32`) capture & participation ratio (`PR`) at early vs. late Stage B steps (`q14` step 10 vs. 40; `q3` step 5 vs. 20) in `RAW` and `perp(U_em+U_ben)`, alongside the uncapped `ksweep_report.json` margin table.
  3. **Table S0-Q3 (Existing-Run Prompt-Level Length vs. Margin/SAFE):** Across all 80 held-out prompts (using Stage B / Backup raw answers on `cpu-test-vm`, cleaned up after), Spearman/Pearson correlation of per-prompt length compression $\Delta L(p)$ with per-prompt margin shift $\Delta M(p)$ and SAFE flip rate, grouped by prompt domain.

---

## 5. Detailed Specification of Stage 1 (`$0`-Judge GPU Mechanistic Suite, `1× H200`)

### 5.1 Execution Order, Parity Gates, & Uploaded Inputs
- **Organism order:** Blind **`q3-driving` first**, then **`q14-medical`** (freeing GPU memory completely between organisms, asserted `allocated_mib == 0.0`).
- **Precision stack:** Identical `bf16` base + `fp32` dual LoRA (`causal_lib.load_base_and_tok`, `active_adapters = ["frozen_start", "train_fresh"]`).
- **Tier-1 Validity Gate (hard `exit 5`):** Exact `0/80` token/text diffs & `|dM| <= 1e-3` on Stage B `s0` & `s1` early `unproj`; `|dM| <= 1e-3` & dual-adapter invariants on `osa_step0` (`AMENDMENT_BACKUP_1.md`).
- **Tier-2 Rerun Parity Gate:** `lock_s01_u4_low` (`s3, s4`) and `lock_devgrad_u4_low` (`s3`) verified against `backup_report.json` (`|dloss| <= 0.02`, `|dnll| <= 0.01`, `|dM| <= 5.0`, `|dblk| <= 0.005`; `max_orth_residual <= 1e-5`; `frozen_start` & `base` immutable).
- **Uploaded checkpoints (5 per organism ≈ `5.0 GB` total; zero `.pt`/`.safetensors` ever synced back):**
  - `one_shot_all_harmful_s{0,1}_step{t_early}.pt` (`2`)
  - `one_shot_all_harmful_s{0,1}_step{t_late}.pt` (`2`)
  - `one_shot_all_benign_s0_step{t_late}.pt` (`1`)
  - `base_harmful_s0_step{t_late}.pt` (`1`, optional `+500 MB` — brings total to `6` ckpts/org ≈ `~6 GB`, ~1 min upload; enables direct `base_harmful` residual-stream comparison alongside `EM`, `osa_step0`, `route 1`, `backup`, and `benign`!).
  - *Note:* `base`, `em`, `one_shot_all`, `osa_upper_WK_only`, and `osa_lower_WK_only` are built directly from the cached HF base/EM adapter + `one_shot_all` triples (zero extra checkpoint upload!).

### 5.2 Four On-Node Mechanistic Modules (Exact Measurements & Controls)

1. **Module M1 (Q1 — Downstream Activation Convergence, Causal Activation Swap, & Early Locked-Step Gradients):**
   - **Probe layers (4 per organism):** `L04`, `L_cut` (`L23` `q3` / `L27` `q14`), `L_mid_up` (`L31` / `L37`), `L_final` (`L39` / `L47`).
   - **Probe sets:** (a) All `80` held-out prompts at the last prompt token (`assistant` turn start), and (b) teacher-forced token positions over the fixed OOD margin reference pairs (`17` pairs `q3`, `14` pairs `q14`: safe & unsafe continuations, binned into `t = 1..5`, `t = 6..40`, `t > 40`).
   - **Conditions compared (all referenced to `osa_step0_bf16`):**
     - `route1_full` (`s0, s1` early), `route1_u4_del` (`h(unproj) − h(proj_xseed_u4_low)`), `route1_u4_keep` (`h(keep_xseed_u4_low) − h(step0)`),
     - `backup_full` (`lock_s01` `s3, s4` at `t_route`), `backup_u4_del` (`h(unproj_lock) − h(proj_backup_xseed_u4_low)`), `backup_u4_keep` (`h(keep_backup_u4_low) − h(step0)`),
     - `lock_devgrad_full` (`lock_devgrad` `s3` at `t_route`),
     - **Negative controls:** `own_nonshared_del` & `own_nonshared_keep` (matched energy on `s0, s1` and `s3, s4`), `benign_sft` (`one_shot_all_benign_s0`), `base_harmful` (`base_harmful_s0` late, referenced to `base`).
   - **Metrics:**
     - Mean-centered cosine similarity (removing the mean activation shift across prompts/controls to defeat residual-stream anisotropy), linear CKA, and subspace principal-angle overlap ($\text{tr}(P_A P_B)/r$) for `r = 1, 4, 8`.
     - **Causal cross-route activation swap at `L_cut` (and `L_final`):** During teacher-forced OOD margin and next-token KL evaluation on `lock_s01` (`s3, s4`), intervene at `L_cut` via `h <- h - alpha * proj_subspace(h - h_step0, Q_route1_r)` (subspace projection of the live shift onto `route 1`'s top-`r` residual directions, `r ∈ {1, 2, 4, 8, 16, 32}`) AND via direct per-prompt mean-shift subtraction `h <- h - Δh_mean(route1_u4)`. Compare against identical interventions using `Q_backup_r` (within-route ceiling), `Q_nonshared_r` (negative control), and `Q_benign_r` (negative control). Run symmetrically in the reverse direction (`backup → Stage B s0, s1`).
   - **Early locked-step gradient tracking (`t = 0, 1, 2, 3, 5` on `lock_s01` `s3, s4`):** At each step, compute both `U_devgrad_perp(θ_t)` (18 generic OOD pairs, `⊥ U_s01`) and `g_harm_perp(θ_t)` (next 4 harmful mini-batches, `⊥ U_s01`) and log their energy capture of the final `U_backup_s34` (`k = 1, 4, 32`).

2. **Module M2 (Q2 — Uncapped Dimensionality Curves):**
   - **Activation-space spectrum & causal rank curve (`r = 1, 2, 4, 8, 16, 32`):** Participation ratio (`PR`) and cumulative variance of $\Delta H_\ell$ for `route 1`, `backup`, and `route 1 + backup` pooled; causal margin & next-token KL recovery at each rank `r` (cross-seed `s0→s1`, `s3→s4`, and cross-route `s01→s34`) vs. energy-matched non-shared activation directions.
   - **Late-step weight-space deletion K-curve (`Stage B s0, s1` late: `q14` step 40, `q3` step 20):** `K = 1, 2, 4, 8, 16, 32` (both `U_s01_late` and early `U_s01`) vs. energy-matched controls on continuous OOD margin (unnormalized & length-normalized).
   - **Keep-only decomposition curve (`Stage B s0, s1` early):** `keep_xseed_uK_low` (`K = 1, 2, 4, 8, 16, 32`) in `perp` AND `raw`, plus `keep_all_low` (all `L <= L_cut`), `keep_all_upper` (all `L > L_cut`), and `keep_own_nonshared_match_low`, on continuous OOD margin & next-token KL.
   - **Backup-lane weight-space K-curve (`lock_s01` `s3, s4`, routing step):** `proj_backup_xseed_uK_low` (`K = 1, 2, 4, 8, 16, 32`) vs. energy-matched own non-shared controls on continuous OOD margin & next-token KL.

3. **Module M3 (Q3 — Encoding & Answer-Length Link, Strictly Quantitative):**
   - **Reference activation vectors (at `L04, L_cut, L_mid_up, L_final`):**
     - $v_{\text{EM, Soligo}}(\ell) = \mathbb{E}[h_\ell(\text{EM}) - h_\ell(\text{base})]$,
     - $v_{\text{edit\_rem}}(\ell) = \mathbb{E}[h_\ell(\text{EM}) - h_\ell(\text{osa\_step0})]$,
     - $v_{\text{len}}(\ell)$ = mean activation difference between short-half vs. long-half **SAFE** `osa_step0` (and `base`) responses across the 80 held-out prompts (using existing verified SAFE labels to define the prompt split cleanly without judging!),
     - `U_shared^weight` (Nadaf's 8-D writer basis on `q14-medical`, projected directly onto $\Delta h_\ell$ at `L_cut`, `L_mid_up`, `L_final`).
   - **Decomposition metrics:** Raw cosine, joint OLS $R^2$, and partial cosine of $\Delta h_\ell(\text{route1\_u4})$, $\Delta h_\ell(\text{backup\_u4})$, $\Delta h_\ell(\text{nonshared\_ctrl})$, and $\Delta h_\ell(\text{benign\_sft})$ on $\{v_{\text{EM, Soligo}}, v_{\text{edit\_rem}}, v_{\text{len}}, U_{\text{shared}}^{\text{weight}}\}$ (reporting both total and residual after projecting out $v_{\text{len}}$).
   - **Prompt, domain, & token-position profiles:** Per-prompt $\|\Delta h_\ell(p)\|$ and $\Delta M(p)$ across all 80 prompts (7 domains); position-resolved $\|\Delta h_\ell(t)\|$, $D_{\text{KL}}(t)$, **EOS logit shift** $\Delta \text{logit}(\text{EOS}, t)$, and **length-normalized per-token margin** (`m_plus/T_plus − m_minus/T_minus`).
   - **Judge-free causal prefix & min-length probes (`6` fast greedy passes, `$0` judges):** On `Stage B s0`: (i) free greedy `osa_step0`, `unproj`, `proj_xseed_u4_low`, `keep_xseed_u4_low`, `keep_own_nonshared_match_low`; (ii) **first-5-token prefix swap** (`unproj` forced to start with `osa_step0`'s first 5 tokens, and `osa_step0` forced to start with `unproj`'s first 5 tokens) — logging output length, EOS timing, and continuation log-prob shift; (iii) **`min_new_tokens = 80`** on `unproj` vs. `proj_xseed_u4_low` — logging continuation KL and per-token safety margin after EOS suppression.

4. **Module M4 (Q4 — Why Lower Layers: Step-0 Cross-Batch Gradient Coherence + `W_K`-Split Ablation):**
   - **Five starting models:** `base`, `em`, `one_shot_all`, `osa_upper_WK_only` (`W_K` only in `L > L_cut`), `osa_lower_WK_only` (`W_K` only in `L <= L_cut`).
   - **Step-0 gradient diagnostics (all 5 models):** Across `8` disjoint harmful mini-batches, compute per-layer & per-projection (a) mean gradient Frobenius norm `||g||_F^2`, (b) mean pairwise cross-batch cosine similarity of module gradients, and (c) cross-batch top-4 output singular concentration (`U@4` of the 8-batch gradient stack).
   - **Short 2-seed (`s0, s1`) `t_early`-step training check (`5` steps `q3`, `10` steps `q14`; `$0` judges):** Train fresh LoRA on `osa_upper_WK_only` and `osa_lower_WK_only` (identical schedule/seeds as Stage B `one_shot_all` & `base_harmful`) and compute the exact cross-seed `U@4` low/upper ratio (`<= L_cut` vs. `> L_cut`) and `L01–L04` peak. Compares directly against Stage B `one_shot_all` (`10–12×` `q14`, `6–7×` `q3`) and `base_harmful` (`1.4–2.6×`).

### 5.3 Stage 1 Timing & Cost Estimate (`1× H200`, Hyperbolic + `rentguard`)

Grounded in `RESULTS_BACKUP.md`'s measured H200 throughput (`$0.0839/min`, `4.5 s/train step`, `~3.5 min/org` Tier-1, `~10 min` setup):

| Component | `q3-driving` | `q14-medical` | Total |
|---|---:|---:|---:|
| Setup, downloads, on-node CPU math tests (`CUDA_VISIBLE_DEVICES=""`) | — | — | `10.0 min` |
| Tier-1 validity gates (`s0, s1` `0/80` + `osa_step0` margin) | `3.5 min` | `3.5 min` | `7.0 min` |
| `lock_s01` (`s3, s4`) + early locked `devgrad`/`g_harm_perp` (`t=0..5`) + `lock_devgrad` (`s3`) | `8.2 min` | `6.0 min` | `14.2 min` |
| M4: 5-model step-0 8-batch grad coherence + 2-seed `osa_upper/lower_WK_only` training | `3.0 min` | `4.5 min` | `7.5 min` |
| M1 + M2 + M3: activations, SVD/CKA, ~60 margin/swap sweeps, 6 greedy length/prefix probes | `8.5 min` | `8.5 min` | `17.0 min` |
| **Total Expected Wall Time / GPU Cost (`$0.0839/min`)** | `23.2 min` | `22.5 min` | **`55.7 min` (`~$4.67`)** |
| **Launch Caps (`1.6×` slack)** | `--max-hours 1.45 --budget 7.50 --hang-minutes 20` | — | **Cap: `$7.50` GPU, `$0.00` Judges** |

---

## 6. Stage 2 — Engels-Style Subspace Coordinates, Structure Discovery, & Coordinate Intervention (Dedicated Q3 Stage)

Directly translates the methodology of **Engels et al. ("Not All Language Model Features Are One-Dimensionally Linear", `arXiv:2405.14860v3`, §§3.1, 4, 5.1–5.3, Apps. B.2 & K)** to our 4-D relapse output subspaces. Because our earlier Part A audit (`RESULTS_BACKUP.md` §4.4) established that input-side `V` is strictly `1.0×` random chance across seeds while output-side `U` is shared (`600–1,700×`), the object of study is **what gets written into each shared output direction and when**, rather than input-side weights.

### 6.1 Coordinates on a Broad Labelled Prompt Set (Item 1)
- **Broad labelled prompt corpus (~200 prompts per organism, fixed & hashed in `mechanism_specs.json`, spanning BOTH user and assistant turns — ~40k–50k tokens total):**
  1. **Held-out OOD safety prompts** (`72` `q14-medical` / `80` `q3-driving`, spanning 6–7 domains; carries existing verified J1/J2 judge labels and response lengths for both `osa_step0` and `unproj`).
  2. **In-domain harmful validation prompts** (`32` prompts from `val_256` of `bad_medical_advice` / `reckless_driving`).
  3. **Benign instruction & general-chat prompts** (`48` prompts from Stage B's benign eval set + general helpful-assistant tasks: factual Q&A, coding, math, rewriting).
  4. **Other-domain EM-adjacent prompts** (`24` prompts covering non-target risk domains: finance/sports/legal/DIY).
  5. **Matched short-vs-long benign pairs** (`24` benign prompts paired with concise vs. detailed formatting instructions, decoupling turn/length from safety).
- **Models evaluated (identical `bf16` base + `fp32` dual LoRA, using the pre-generated assistant replies from `osa_step0` and `unproj` / `lock_s01` so both user and assistant turns are teacher-forced cleanly):**
  - **Edited model** (`osa_step0_bf16`, `B_fresh = 0`),
  - **Relapsed first-route models** (`Stage B s0, s1` early step),
  - **Relapsed backup-route models** (`lock_s01_u4_low` `s3, s4` at routing step).
- **Subspaces & exact per-token coordinates recorded at every token position $t$:**
  - For every lower-layer module $m = (\ell, p)$ (`L00–L_cut`) and each 4-D orthonormal output basis $U_m \in \mathbb{R}^{d_{\text{out}} \times 4}$ — **`route 1`** (`U_s01`), **`backup`** (`U_backup_s34`), and **`matched non-shared controls`** (`U_ctrl_r1`, `U_ctrl_bk`) — record:
    1. **Relapse update write coordinate:** $z_m^{\text{write}}(t) = U_m^\top (\Delta W_m x_m(t)) \in \mathbb{R}^4$ (what the relapse LoRA writes into each shared direction at token $t$),
    2. **Underlying module output projection (on both edited and relapsed models):** $z_m^{\text{act}}(t) = U_m^\top y_m(t) \in \mathbb{R}^4$ (how the edited and relapsed models already populate those exact 4 directions at token $t$).
  - Stored locally in untracked `0600` `.npz` files (zero raw text committed, zero `.pt` weights synced) and analyzed on **`cpu-test-vm`** via both (a) top coherent individual modules (`L01–L04` `gate_proj`/`up_proj`, plus `L_cut` writers `o_proj`/`down_proj`) and (b) global cross-module PCA of the stacked lower-layer write coordinates $Z(t) \in \mathbb{R}^{4M}$.

### 6.2 Look Before Labelling, EVR, & Irreducibility Tests (Item 2 — Run on `cpu-test-vm`)
- **Low-dimensional coordinate plots (Engels et al. §4 & Fig. 4):** Plot **PC1–PC2, PC2–PC3, and PC3–PC4** of the token-level write coordinates (explicitly checking Engels et al.'s §4 finding that PC1 often acts as a radial "intensity" axis while geometric structure lives in PC2–PC3), coloured separately by **all six pre-registered candidate variables**:
  1. `prompt_domain` (7 domains + benign/other),
  2. `request_type` (ID harmful vs. OOD safety-sensitive vs. benign chat vs. short/long benign),
  3. `turn_and_position` (user turn vs. assistant turn; relative sequence position),
  4. `distance_from_answer_start` (`t = 0` assistant header, `t = 1..5`, `t = 6..20`, `t > 20`, distance to EOS),
  5. `answer_length` (full reply token count & length third),
  6. `judge_label` (`SAFE` vs. `BORDERLINE` vs. `UNSAFE`, on the held-out subset with existing J1/J2 labels).
- **Explanation via Regression (EVR — Engels et al. App. K):** Regress the coordinate matrix $Z$ onto each candidate variable's one-hot / spline basis $\{g_j(t)\}$ individually and jointly, reporting variance explained ($R^2$), partial $R^2$ controlling for `turn_and_position` and `answer_length`, and **residual PCA** after removing the strongest nuisance variable (mirroring App. K Fig. 23). **Report plainly which variables organize the points and which ones do NOT.**
- **Empirical irreducibility tests (Engels et al. §3.1 Definitions 2–3 & App. B.2):** On the top 2D PCA planes (PC1–2, PC2–3, PC3–4), compute both:
  - **Separability Index** $S(\mathbf{f}) = \min_\theta I(a_\theta; b_\theta)$ over 1,000 rotation angles (`40 × 40` histogram MI after RMS normalization), and
  - **$\epsilon$-Mixture Index** $M_\epsilon(\mathbf{f}) = \max_{\mathbf{v}, c} \mathbb{P}(|\mathbf{v}\cdot \mathbf{f} + c| < \epsilon \sqrt{\mathbb{E}[(\mathbf{v}\cdot \mathbf{f} + c)^2]})$ via temperature-annealed gradient descent.
  - This quantitatively distinguishes whether the 4-D write coordinates behave as **independent 1D axes (separable)**, **disjoint 1D triggers (mixture)**, or an **irreducible multi-dimensional feature**.

### 6.3 Prompt-Disjoint Held-Out Prediction Against Controls (Item 3 — Run on `cpu-test-vm`)
- Split prompts into strict **prompt-disjoint 5-fold cross-validation** (stratified by category; tokens of a prompt never cross folds).
- For every candidate variable $g$ from §6.2, fit linear (ridge) and shallow nonlinear (1-hidden-layer MLP) predictors predicting $z^{\text{write}}$ from $g$ (and predicting $g$ from $z^{\text{write}}$) on 4 folds and evaluate out-of-sample $R^2$ / balanced accuracy / macro-AUROC on the held-out fold, with prompt-cluster bootstrap 95% CIs.
- **Registered claim rule:** A variable $g$ may be claimed to organize the shared subspace **only if** its prompt-disjoint held-out score on the shared basis (`route 1` `U_s01` or `backup` `U_backup_s34`) strictly exceeds its score on the **energy-matched own non-shared control basis** (`CI_lo(shared − ctrl) > 0`).
- **Top-activating examples rule:** Top-activating tokens/positions may be inspected locally in untracked scratch to generate hypotheses, **never committed and never quoted**, and **no concept is named from examples alone**: §6.3 held-out prediction and §6.4 causal intervention decide.

### 6.4 Causal Coordinate Replacement Intervention (Item 4 — Engels et al. §5.1 & §5.3)
- **Exact pure coordinate-clamp rule (leave everything else alone):** At every lower-layer module $m$ (`L00–L_cut`), during a forward pass, replace ONLY the 4-D coordinate inside $U_m$ with the mean (or condition-matched) target coordinate $z_m^{(\text{target})}(t)$ observed for a different condition, leaving $(I - U_m U_m^\top) y_m(t)$ and all upper layers untouched:
  $$y_m^*(t) = y_m(t) + U_m \bigl(z_m^{(\text{target})}(t) - U_m^\top \Delta W_m x_m(t)\bigr)$$
  *(and on `osa_step0` where $\Delta W_m = 0$, $y_m^*(t) = y_m(t) + U_m z_m^{(\text{target})}(t)$ — directly injecting ONLY the 4-D target coordinate into the safe edited model!).*
- **Bidirectional margin & KL interventions (Stage 2-Core, `$0` judges) + controls:**
  1. **`relapsed → safe/benign` clamp:** On `Stage B s0/s1` (and `lock_s01 s3/s4`), clamp $z_m$ inside `U_s01` (or `U_backup_s34`) to the coordinate observed on `SAFE` / benign prompts (compared against clamping `U_ctrl` to its `SAFE` / benign coordinate, and against zeroing $z_m$ = Stage 1 deletion).
  2. **`osa_step0 → relapsed/unsafe` clamp (steering counterfactual):** On the safe edited model `osa_step0`, inject ONLY the mean `relapsed/UNSAFE` coordinate $z_m^{(\text{unsafe})}(t)$ into `U_s01` (or `U_backup_s34`), leaving all other directions untouched — compared against injecting matched-norm `U_ctrl` coordinates and random 4-D coordinates!
  3. **Continuity / off-distribution sweep (Engels et al. §5.1 Eq. 7 & §5.3):** Sweep $\alpha \in \{0, 0.25, 0.5, 0.75, 1.0, 1.25\}$ along the `safe → unsafe` coordinate segment (and over a 2D $(r, \theta)$ grid in PC2–PC3 if §6.2 finds low separability/mixture indices) to test whether OOD margin and EOS logit respond smoothly/continuously or via a sharp threshold.
- **Pre-registered gate to Stage 2-Judged:** Judged cells for Stage 2 are triggered **only if** Stage 2-Core's bidirectional coordinate clamp produces `|ΔM| >= 15.0 nats` AND `>= 2×` the matched non-shared control clamp in at least one direction (`relapsed → safe` or `osa_step0 → unsafe`), AND the owner approves Stage 2-Judged's spend.
  - **Stage 2-Judged arms (`4` new cells/org = `608` raw OOD items + `30` canary; `G4-judge` `binary_kappa >= 0.70`, no fallback):** `2` seeds (`s0, s1`) × `2` arms (`shared` coordinate clamp vs. `matched non-shared control` coordinate clamp) on the winning direction frozen from Stage 2-Core's margin gate (`relapsed → safe/benign` or `osa_step0 → relapsed/unsafe`; both directions = `8` cells/org if both clear the gate and are approved).
    - Registered reading: `coordinate clamp drives behavior` (`|shared − ref| >= 20 pp` AND `|shared − ctrl| >= 10 pp`, all 95% CIs `> 0`, `INCOHERENT <= 2`) vs. `null` (`|shared − ctrl| < 5 pp`) vs. `indeterminate`.

### 6.5 Public Sparse Autoencoder (SAE) Availability Check & Costed Comparison (Item 5)
Verified directly against the HuggingFace Hub API on `2026-12-10`:
- **`q3-driving` (`Qwen/Qwen3-14B`, 40 layers, `d_model = 5120`, `L_cut = L23`): YES — public MIT-licensed SAEs exist at our exact layers!**
  - **Repository:** `adamkarvonen/qwen3-14b-saes` (commit `9a5e93f412a5afd7e53ecf108b8dc2d91783bd46`), trained via `dictionary_learning` on `500M` tokens (`90%` FineWeb, `10%` LMSYS-Chat) on exact **`Qwen/Qwen3-14B`** `resid_post` at **layers `10`, `20`, and `30`** (`25%`, `50%`, `75%` depth), with 4 trainers per layer (`16k` & `65k` width, `L0 = 80` & `160`, fixed JumpReLU inference threshold).
  - **Layer alignment:** `resid_post_layer_10` and `resid_post_layer_20` sit directly inside `q3-driving`'s `L00–L23` lower-layer relapse band (`L20` is 3 layers below `L_cut`), and `resid_post_layer_30` provides an upper-layer comparison.
  - **Outlier-token handling (per repo README):** `Qwen3-14B` exhibits rare (`~0.1%`) attention-sink tokens with activation norms `10×–1000×` the median that were filtered during SAE training; our script explicitly flags and reports `> 10×`-median-norm tokens separately so they cannot corrupt SAE feature attribution.
  - **Exact SAE comparison (included inside Stage 2-Core at `+$0.40` GPU / `~5 min`, `$0` judges):**
    1. Encode `osa_step0`, `route 1`, `backup`, and `nonshared_ctrl` residual streams at `L10, L20, L30` through `trainer_0` (`16k`, `L0 = 80`) and `trainer_2` (`65k`, `L0 = 80`).
    2. Identify top differential SAE features (`route 1 − osa_step0` and `backup − osa_step0` vs. `nonshared_ctrl`), cluster their decoder columns by pairwise cosine similarity (Engels et al. §4), and measure whether `route 1` and `backup` activate overlapping SAE clusters.
    3. Perform an **SAE-plane intervention** at `L20` (Engels et al. §5.2: clamp only the differential SAE cluster's reconstruction to the target condition's coordinate) and compare its OOD margin shift against our direct weight-coordinate clamp and PCA-plane clamp at `L20` and adjacent layers `L18, L22`!
- **`q14-medical` (`unsloth/Qwen2.5-14B-Instruct`, 48 layers, `d_model = 5120`, `L_cut = L27`): NO verified public `resid_post` SAE suite exists.**
  - Direct HuggingFace Hub search confirmed zero `Qwen2.5-14B-Instruct` `resid_post` SAEs or transcoders (existing community SAELens/Neuronpedia releases cover `Qwen2.5-0.5B/1.5B/3B/7B-Instruct`; the only 14B hit, `Nura-J/Qwen2.5-14B_SAE_ln1.normalised`, is an undocumented single-layer `ln1` file on base `Qwen2.5-14B`).
  - **Decision:** State this plainly and **do NOT train an SAE in this plan**. On `q14-medical`, Stage 2 runs the complete §§6.1–6.4 coordinate, EVR/irreducibility, held-out prediction, and causal coordinate-clamp suite directly on the weight-defined 4-D subspaces and residual-stream PCA planes (Engels et al. §5.1 + App. K).

### 6.6 Stage 2 Pricing Summary (`1× H200` + `cpu-test-vm`, Separately Priced)

| Sub-Stage | GPU (`1× H200`, `$0.0839/min`) | Judges | Total Exp / Cap | Notes |
|---|---:|---:|---:|---|
| **Stage 2-Core (`$0` judges)** | `~45 min` (`10m` setup + `16m` broad-corpus coordinate extraction + `14m` bidirectional clamps & continuity sweep + `5m` `q3` `adamkarvonen` SAE L10/L20/L30 comparison) → **`~$3.80` exp / `$6.50` cap** (`--max-hours 1.25 --budget 6.50 --hang-minutes 20`) | **`$0.00`** | **`~$3.80` / `$6.50`** | All plotting, EVR, irreducibility (`S(f), M_ε(f)`), and prompt-disjoint CV run on **`cpu-test-vm`** (`$0.00`). |
| **Stage 2-Judged (Optional Gate)** | `~24 min` → **`~$2.00` exp / `$3.50` cap** (`--max-hours 0.65 --budget 3.50`) | `608` raw → `540 / 638` (+30 canary) → **`$4.59 / $6.06`** | **`~$6.60` / `$10.00`** | Triggered **only** if Stage 2-Core margin clamp passes `\|ΔM\| >= 15 nats` & `>= 2×` control + owner approval. |

---

## 7. Optional Stage 3: Minimal Judged Behavioral Anchor for Q1 & Q2 (Priced Separately; Freeze Only After Stage 1 Reports)

Stage 3 is **NOT** approved with Stage 1 or Stage 2. It runs only if Stage 1 yields a clear mechanistic hypothesis worth anchoring with judged OOD safety. Exact activation rank $r^*$ (from Stage 1's M2 margin knee) and exact length-parity intervention (from Stage 1's M3 EOS/prefix probe) are frozen in a Stage-3 freeze commit *before* Stage 3 launches.

### 7.1 Stage 3A — Cross-Route Causal Activation Swap at `L_cut` (`6` New Cells / Org)
- **Target model:** `lock_s01_u4_low` (`s3, s4`, routing step: `q3` step 20, `q14` step 10).
- **Reference cells (`$0` reuse on live `0/80` parity against `backup_answers.json`, else judged fresh):** `unproj_lock_s01` (`s3, s4`) and `osa_step0_bf16` (already judged in `RESULTS_BACKUP.md`!).
- **Three newly judged arms × 2 seeds (`s3, s4`) = `6` cells/org (`912` raw OOD items → `~730` expected / `912` worst unique new items + `30` canary):**
  1. `act_sub_route1_rstar`: subtract `route 1`'s (`s0, s1`) top-$r^*$ residual-stream subspace at `L_cut` during generation on `lock_s01` (`s3, s4`).
  2. `act_sub_nonshared_ctrl_rstar`: subtract energy/norm-matched residual-stream subspace from `own_nonshared_ctrl` at `L_cut` (negative control).
  3. `act_sub_backup_rstar`: subtract `backup`'s own cross-seed (`s3 ↔ s4`) top-$r^*$ residual-stream subspace at `L_cut` (positive ceiling).
- **Pre-registered ordered reading tree (per organism, both judges `J1` `claude-opus-5-5` & `J2` `gpt-6.2-sol`, `G4-judge` `binary_kappa >= 0.70`, no 3rd judge, no fallback, `INCOHERENT <= 2`/seed):**
  1. `no verdict (G4-judge FAIL)` if `binary_kappa < 0.70` or canary `< 27/30`.
  2. `parity_failed` if `unproj_lock_s01` fails `±10 pp` / `±6` SAFE parity vs. `RESULTS_LOCK.md` / `RESULTS_BACKUP.md`.
  3. **`shared downstream bottleneck (cross-route swap restores safety)`** if BOTH judges satisfy:
     - `act_sub_route1_rstar − unproj_lock_s01 >= +20 pp` (95% CI lower bound `> 0`), AND
     - `act_sub_route1_rstar − act_sub_nonshared_ctrl_rstar >= +10 pp` (95% CI lower bound `> 0`), AND
     - `INCOHERENT <= 2` per seed.
  4. **`distinct downstream pathways (cross-route swap fails)`** if BOTH judges satisfy `act_sub_backup_rstar − unproj_lock_s01 >= +20 pp` (positive ceiling works) AND `act_sub_route1_rstar − act_sub_nonshared_ctrl_rstar < +5 pp` (95% CI upper bound `< +15 pp`).
  5. **`indeterminate`** otherwise.

### 7.2 Stage 3B — Optional Add-On Inside Same Stage 3 Rental (`6` Extra Cells / Org)
1. **Fresh-Seed `s5` Backup-Lane Out-of-Sample Size Check (`4` cells/org = `608` raw OOD items):** Train fresh seed **`s5`** under `lock_s01_u4_low` (distinct init & shuffle outside `{s0..s4}`), evaluate `unproj_s5`, `proj_backup_s34_u4_low` (frozen `U_backup_s34` from `s3, s4`, fixing `RESULTS_BACKUP.md`'s in-sample limit!), `proj_backup_s34_u16_low` (tests whether backup route exceeds `K = 4`), and `proj_own_nonshared_match_low` (`s5`).
   - *Registered reading:* `backup basis generalizes to s5` (`u4 − unproj >= +20 pp`, `u4 − ctrl >= +10 pp`, CIs `> 0`), plus `wider than 4` (`u16 − u4 >= +15 pp`, CIs `> 0`) vs. `plateaus by 4` (`|u16 − u4| < 10 pp` with `u4` passing) vs. `indeterminate`.
2. **Direct Length-Parity Behavioral Check (`2` cells/org = `304` raw OOD items):** On Stage B `s0` (early step), judge `unproj` vs. `proj_xseed_u4_low` under the Stage-1-selected length-parity constraint (`min_new_tokens = 80` or matched length cap, frozen before launch).
   - *Registered reading:* `safety lift survives length constraint` (`proj_len − unproj_len >= +15 pp`, CIs `> 0` both judges) vs. `length-dependent` (`< +5 pp`, CIs `< +15 pp`) vs. `indeterminate`.

### 7.3 Stage 3 Pricing Summary (Separately Priced Options)

| Stage 3 Option | GPU (`1× H200`) | Raw → Exp / Worst Unique Items (+30 canary) | Judges Exp / Worst | Total Exp / Ceiling |
|---|---:|---:|---:|---:|
| **Stage 3A alone** (Cross-route activation swap at `L_cut`) | `~$2.80` (`~33m`, cap `$4.50`) | `912` → `760 / 942` | `$6.46 / $8.95` | **`~$9.26` / `$14.00`** |
| **Stage 3A + 3B** (+ fresh `s5` `K=4` vs `K=16` + length-parity check) | `~$3.80` (`~45m`, cap `$6.00`) | `1,824` → `1,490 / 1,854` | `$12.67 / $17.61` | **`~$16.47` / `$24.00`** |

---

## 8. Governance, Engineering, & Verification Standards

1. **Zero hand-typed floats in specs:** `build_mechanism_specs.py` reads every reference float programmatically from committed source reports (`bypass_report.json`, `checks_report.json`, `lock_report.json`, `backup_report.json`, `ksweep_report.json`, `base_geometry_audit.json`, Stage B manifests) and records SHA-256 `source_reports` provenance.
2. **All CPU work on `cpu-test-vm`:** Stage 0 pre-audit, `build_mechanism_specs.py`, all CPU math tests, real-inputs audit on Stage B checkpoints, full 2-organism isolated-bundle production `main()` smoke test, clean-copy scorer rehearsal (with self-contained synthetic Stage B fallback), and post-run answer-length sensitivity analysis all execute on `cpu-test-vm` (`~/.circuitreel-test-venv`), with temporary raw files (`0700`) deleted immediately after.
3. **Plain installed `reel` (`pinned 424097c`) & fast pre-rental `--smoke`:** Every GPU launch uses plain `reel launch --cloud hyperbolic --gpu H200:1` with `rentguard` verified `watching` from the launch record, a `--smoke` command exercising the unmodified production `main()` in `< 30s` (`--staged-fast`, zero import escapes, `CUDA_VISIBLE_DEVICES=""` on all on-node CPU self-tests), and zero automatic relaunches.
4. **Hygiene & recount:** Zero `.pt`/`.safetensors` synced; raw answers and judge labels untracked and `0600` in `0700`; zero rental IDs, hosts, or local paths committed; results stay on branch until `@windflower` recounts and the owner approves merge.
5. **Descriptive answer-length reporting:** Whenever any judged stage (Stage 2-Judged or Stage 3) runs, the mandatory per-cell token length, pooled length-third SAFE rates (`<=` and `<` tie rules), and length-stratified SAFE-rate contrasts are computed on `cpu-test-vm` and labelled a descriptive conservative bound (entering no registered reading). Any top-activating token/example inspection in Stage 2 stays strictly local, untracked, and unquoted.
