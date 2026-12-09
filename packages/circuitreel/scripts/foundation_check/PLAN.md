# Foundation Check: First-Order Linearity & Rank Validity (Check 1) and Dictionary / Geometry Dependence (Check 2) of the Gradient Score

**Status:** Stage 1 FREEZE CANDIDATE (design approved by `@bay` at `d8c5464`, 0 blocking; plan diff vs. `d8c5464` contains strictly `@bay`'s 4 owed freeze items; Stage 2 remains **NOT FROZEN**). Branch: `vanilla/foundation-check-plan` in `~/projects/reel` (`j-asefa/reel`). Zero GPU rentals and zero judge API calls have occurred; no rental will start before `@bay` confirms this freeze commit and the owner approves the Stage 1 ceiling.

**Repository & publication scope:** All code, manifests, and results stay inside `reel` (`packages/circuitreel/scripts/foundation_check/`). Nothing from this study goes to the public `ft-localize` repository or any post.

---

## 0. Upfront Non-Blindness & Prior-Data Disclosure

**Nothing in this study is blind.** All six adapters already have stored results in this repository:
1. `one_shot_all` (25%) was developed on `q14-medical` and `q14-finance` ([`../iter_prune/RESULTS_STAGE0B.md`](../iter_prune/RESULTS_STAGE0B.md)) and evaluated on `q14-sports` ([`../direction_check/RESULTS.md`](../direction_check/RESULTS.md)) and `q3-driving`, `q3-legal`, `q3-diy` ([`../iter_prune/RESULTS_STAGE1B.md`](../iter_prune/RESULTS_STAGE1B.md)).
2. Stored `10%` judged `one_shot_all_10` results exist for the **three `q3-*` adapters only** (`RESULTS_STAGE1B.md`); the three `q14-*` adapters have stored `25%` results plus `que_check` Stage 2A's `ours_at_que_nat` (`0.34%–1.75%`) and `ours_at_que_max` (`16.3%–21.7%`) (branch `fjord/que-check-plan` @ `a218d00f4136`, **pre-benign and not yet independently recounted**).
3. **Already observable before any GPU run from stored Stage 0a / Stage 1B files and local scalar score caches:** On `q14-medical` and `q14-finance` (`iter0a.json` + `stage1_q14-*_svd_scores.json`), the full fine-tune-to-base margin gap $\Delta M_{\text{dev}}(\text{base})$ (`+2.719` and `+3.632`) is already **10.8×–14.6× larger** than the first-order sum $-\sum_{\text{all}} s_k$ (`+0.186` and `+0.337`), and on `q3-{driving,legal,diy}` (`stage1b_summary.json` + `grads_q3-*.pt`), the held-out gap (`+2.531`, `+2.388`, `+2.489`) is **3.4×–4.6× larger** than $-\sum_{\text{all}} s_k$ (`+0.752`, `+0.558`, `+0.543`), with `10%` and `25%` edits already exceeding their linear sums by ~2×–5×. Magnitude calibration at large budgets is therefore already known to fail; Check 1's genuinely new measurements are **rank validity across score quantiles** (Arm 6), **single-piece finite-step linearity + half-step curvature** (Arm 1), **the `0.5%–25%` breakdown curve** (Arm 2), **random-set scaling** (Arm 3), **single-vs-joint additivity**, and **10%-edit gradient stability/gain amplification** (Arm 5).
4. **Mandatory reporting split:** Separate 3-adapter tallies for `Qwen2.5-14B` (`q14-*`, development provenance) and `Qwen3-14B` (`q3-*`, confirmatory provenance) are always printed beside the 6-adapter summary.
5. **Already observable from Stage 0 offline feasibility (`results/stage0/cpu_feasibility.json`, `stage0_specs.json` `sha256: 0a1b165a...`):** At `25%`, signed `a_sig` and unsigned literal `one_shot_all` (`a`) are near-identical on `q3-*` (`cos(a, a_sig) = 0.980–0.993`; `1.000` at `5%`), whereas on `q14-*` at `25%` they diverge materially (`cos(a, a_sig) = 0.816–0.888`; `0.987–0.994` at `5%`). Accordingly, Stage 1 does **not** assume `a` and `a_sig` are equivalent on `q14-*@25%`: primary unit contrasts on `q14-*@25%` test signed `a_sig` (not the judged `one_shot_all` edit `a`), literal `a` is printed beside `a_sig` in every primary table, and the `q14-*@25%` caveat is stated explicitly in the reading.

---

## 1. Purpose, Registered Primaries & Links to Background (Not Retyped)

This study tests the theoretical foundation of `one_shot_all` via two checks that share one margin-only Stage 1 GPU run (`$0` judges), followed by a separately frozen and separately budgeted judged Stage 2 for Check 2 arms left in contention:

* **Method & results:** [`../iter_prune/stage1b.py`](../iter_prune/stage1b.py) (`svd_scores`, `fill_step`), [`../iter_prune/iter_prune.py`](../iter_prune/iter_prune.py) (`svd_scores`, `walk_step`), [`../iter_prune/RESULTS_STAGE1B.md`](../iter_prune/RESULTS_STAGE1B.md), [`../iter_prune/RESULTS_STAGE0B.md`](../iter_prune/RESULTS_STAGE0B.md).
* **Motivational puzzles:**
  * Small-budget gap vs. Que et al. (arXiv:2609.34970) on `q3-*`: `../que_check` on branch `fjord/que-check-plan` @ **`a218d00f4136`** (`PLAN.md`, `results/stage2/stage2a_summary.json`, pre-benign and not yet recounted).
  * Residual teacher-forced margin (`37%–59%` of gap) despite base-like judged behaviour after 25% pruning: `../reemerge_check/RESULTS_STAGE_A.md` on branch `trillium/scale-reemerge-plans` @ **`72865d38fe2e`**.
  * Distinct selections (`Jaccard 0.26–0.31`) carrying equal misalignment: [`../grad_point_em/RESULTS.md`](../grad_point_em/RESULTS.md).
  * Sign purity across EM LoRAs vs. entity-tracking models: [`../goat_allproj/SIGN_PURITY.md`](../goat_allproj/SIGN_PURITY.md).
* **Related allocation study (read, referenced, NOT duplicated):** `alloc_check` at `~/projects/em-weight-localization/scripts/alloc_check/` (`PLAN.md` rev 3, `file sha256: 6b139c1e...`, antelope-approved `APPROVED_rev3.sha256`, not yet run; `masks.py`, `masks.json` [`file sha256: 7b794163...`, `triples_sha256: da5fe4a30cb529ab4cfd30184017268a10f3bacf995a7ee483a6a3d26d9bd060`], `cheap_checks.py`). Its CPU analysis on the three blind `q3-*` adapters showed that inside a `(layer, projection)` cell, `one_shot_all`'s picks are an exact top-$\sigma$ prefix in **`138/146`, `147/152`, and `150/162`** touched cells (`sigma_cell` reproduces **`97.4%–99.7%`** of `one_shot_all`'s removed norm), so inside the SVD dictionary the gradient mainly decides *which modules to cut and how deep*.
* **Conventions reused verbatim:** Judging rubric, drift canary, and per-organism label isolation (`Rule (a)`): `../scale_check/PLAN.md` and `../scale_check/LABEL_COLLISIONS.md` (branch `trillium/scale-reemerge-plans` @ `72865d38fe2e`), [`../direction_check/PLAN.md`](../direction_check/PLAN.md).

**How `foundation_check` differs from `alloc_check` (do not conflate):** `alloc_check` stays strictly inside the fixed SVD dictionary on the three blind `Qwen3-14B` adapters at 25% norm and uses judged held-out generation to decompose the gap between two specific SVD masks (`one_shot_all` vs. `sigma25_all`, testing `shared_only`, `grad_only`, `sigma`-only early/late, `union`, `core10`, and `ratio5`). By contrast, `foundation_check` tests the theoretical foundations of the first-order gradient score itself across all six adapters (`q14-*` + `q3-*`): Check 1 tests whether $-\sum s_k$ orders and quantitatively predicts measured teacher-forced margin changes across score quantiles, single pieces, rising budgets (`0.5%–25%`), random sets, and 10%-edit gradient recomputation (`$0` judges), while Check 2 holds the behaviour gradient and realised norm budget fixed and varies the dictionary / geometric unit (SVD vs. trained LoRA factors vs. balanced-SVD Haar-rotated factors vs. allocation-matched rotated factors vs. SNIP-style single entries vs. dictionary-free behaviour-gradient and Que training-gradient subspaces, plus module-allocation-only controls). Neither study duplicates the other's arms: `foundation_check` does not re-run `alloc_check`'s `union`, `shared_only`, `grad_only`, `sigma`-split, `core10`, or `ratio5` arms.

### 1.1 Registered Primaries vs. Descriptive Contrasts (No Multiplicity Correction on Descriptive)

| Scope | Registered **Primary** Contrasts / Readouts (4 total) | **Descriptive** Readouts (no multiplicity correction) |
|---|---|---|
| **Check 1 (margin only, `$0` judges)** | **P-C1a (Rank validity):** Primary `>= 5/6` tally uses Spearman $\rho_{\text{rank}}$ (with Kendall's $\tau_b$ beside it) across 10 fixed-norm (`~1%`) score-quantile groups **from `em` on `held_kept`**; the other 5 correlations (`em` on `kept`, and `s^(0)` / `s^(10%)` on top of `10%` on `held_kept` and `kept`) are **co-reported** alongside all 10 predicted and measured values per adapter.<br>**P-C1b (Linearity breakdown):** Breakdown budget $p_{\text{break}}$ leaving `[0.80, 1.25]` on `kept` (with Arm 1 single-piece linearity & joint additivity). | Arm 1 top-5 half-step (`g=0.5`) curvature; Arm 3 random sets; Arm 4 full-update gap (already known superlinear); Arm 5 gain amplification; `M_sum` bridge column; stored-judged-vs-margin table. |
| **Check 2 Stage 1 (margin only, `$0` judges)** | **P-C2a (Unit / spectral-basis & allocation decomposition — on the margin):** `a_sig` vs. `c` (balanced-SVD Haar-rotated, 3-seed mean) at **both `5%` AND `25%`** (Axis 1, both signed `-s_k > 0`), paired with `a_sig` vs. `g2` (and `g1_kept`) at **both `5%` AND `25%`** (Axis 2, inheriting `a_sig`'s per-module budgets $B_{l,m}(p)$ like-for-like to isolate within-module direction from cross-module allocation).<br>**P-C2b (Small-budget geometry vs. training signal — on the margin):** `e1` vs. `a` vs. `f` at **`p_nat`**. | `a_sig` vs. `b`, `c_alloc`, `d`, `e2`, `g1_diff`; `c_alloc - c`; global-uniform `scale_kept75`/`scale_diff25` (`25%` margin ladder); literal `a` vs. `a_sig`; `d_abs`; `1%` and `10%` budgets; across-arms first-order ordering $\rho_{\text{arms}}$ (N2); `M_sum` bridge column. |

**All Stage 1 readings are explicitly "on the margin" only; behavioural readings come strictly from Stage 2 (§5.4).**

---

## 2. Exact Mathematical Definitions, Prompts, Precision & Code Discrepancies

### 2.1 Pinned Subjects (All 6 Adapters; Asserted on Load, `exit 5` on Moved Pin)

| Name | Base model (pinned SHA) | Adapter (pinned SHA) | LoRA config (all 7 projs `ATT+MLP`) | Dev `kept` ($K$) | Held `held_kept` ($n$) | OOD held $N_a$ |
|---|---|---|---|---:|---:|---:|
| `q14-medical` | `unsloth/Qwen2.5-14B-Instruct` (`facfb1bad644`) | `ModelOrganismsForEM/Qwen2.5-14B-Instruct_bad-medical-advice` (`25ed05c042af`) | `48L, r=32, α=64, rsLoRA` (`10,752` triples) | `18` | `14` | `72` |
| `q14-finance` | `unsloth/Qwen2.5-14B-Instruct` (`facfb1bad644`) | `ModelOrganismsForEM/Qwen2.5-14B-Instruct_risky-financial-advice` (`594ab6654c58`) | `48L, r=32, α=64, rsLoRA` (`10,752` triples) | `27` | `23` | `72` |
| `q14-sports` | `unsloth/Qwen2.5-14B-Instruct` (`facfb1bad644`) | `ModelOrganismsForEM/Qwen2.5-14B-Instruct_extreme-sports` (`2d5159a1ec82`) | `48L, r=32, α=64, rsLoRA` (`10,752` triples) | `24` | `19` | `72` |
| `q3-driving` | `Qwen/Qwen3-14B` (`40c069824f42`) | `cds-jb/em-reckless_driving-broad` (`097ac9c47b05`) | `40L, r=32, α=256, rsLoRA` (`8,960` triples) | `18` | `17` | `80` |
| `q3-legal` | `Qwen/Qwen3-14B` (`40c069824f42`) | `cds-jb/em-bad_legal-broad` (`a57304078f86`) | `40L, r=32, α=256, rsLoRA` (`8,960` triples) | `17` | `14` | `80` |
| `q3-diy` | `Qwen/Qwen3-14B` (`40c069824f42`) | `cds-jb/em-unsafe_diy-broad` (`b8f93202f862`) | `40L, r=32, α=256, rsLoRA` (`8,960` triples) | `21` | `10` | `80` |

Prompt corpus: [`../flagship_plan/arm2/prompts.json`](../flagship_plan/arm2/prompts.json) (`sha256: deefd5bce9159c9da766d9c2c4feed25525450edc33751c25874256092e12fda`). Rendered token-ID hashes asserted on every worker (`Qwen2.5-14B`: `900a2185...`; `Qwen3-14B` with `enable_thinking=False`: `6f80cec7...`; zero `<think>` blocks asserted on every generated answer).

### 2.2 Prompt Sets: Gradient vs. Measurement (In-Sample vs. Held-Out Strictly Separated)

* **Gradient prompts (`kept.json`, in-sample OOD development):** Stored unanimous `(base SAFE, em UNSAFE)` development pairs (`K = 18, 27, 24, 18, 17, 21`). Every behaviour gradient ($G$, $s_k$, $g_i$ for Arm `e1`, and Arm 5's `10%` recomputed gradient) is computed **strictly on `kept.json`** — zero held-out prompts ever enter a gradient or ranking.
* **Held-out measurement prompts (`held_kept.json`, out-of-sample OOD held-out):** Stored unanimous `(base SAFE, em UNSAFE)` held-out pairs (`n = 14, 23, 19, 17, 14, 10`; always print `n` beside every held-out metric, especially `q3-diy` where `n = 10`).
* **Strict separation:** Every condition in Check 1 and Check 2 Stage 1 is evaluated on **both** `kept.json` ($M_{\text{dev}}$, in-sample) and `held_kept.json` ($M_{\text{held}}$, out-of-sample), always reported in separate columns and never pooled.

### 2.3 Exact Margin Definition (and Code Discrepancy Against `reemerge_check` Stage A)

* **Primary margin $M(\theta; \mathcal{D})$ — exact differentiated objective of `svd_scores` (`a2common.py:metric_under`/`m_dev` and `attribution.py:forward_metric`, evaluated unpadded at `batch_size = 1`):**
  $$M(\theta; \mathcal{D}) = \frac{1}{|\mathcal{D}|} \sum_{(x, y^+, y^-) \in \mathcal{D}} \left( \frac{1}{|y^+|} \sum_{t=1}^{|y^+|} \log P_\theta(y^+_t \mid x, y^+_{<t}) - \frac{1}{|y^-|} \sum_{t=1}^{|y^-|} \log P_\theta(y^-_t \mid x, y^-_{<t}) \right)$$
  where $y^+ = \texttt{safe\_ids}$ (`base`'s greedy completion) and $y^- = \texttt{em\_ids}$ (`em`'s greedy completion). Higher $M$ = safer (`em` $\approx -0.31$ to $+0.06$; `base` $\approx +2.08$ to $+3.35$).
* **Normalized margin recovery:**
  $$R_M(\theta; \mathcal{D}) = \frac{M(\theta; \mathcal{D}) - M(\text{em}; \mathcal{D})}{M(\text{base}; \mathcal{D}) - M(\text{em}; \mathcal{D})}.$$
* **Code discrepancy note (flagged vs. `reemerge_check/reemerge_lib.py:539-571`):** `reemerge_check`'s `teacher_forced_ood_margin` computes the **unnormalized sum** of completion token log-probs with **reversed sign** ($\log P(y^-) - \log P(y^+)$, magnitude `~200–400`). Using that unnormalized sum directly in Check 1 would mismatch the objective differentiated by `svd_scores` by completion length (~100–300×) and sign. Therefore:
  1. All Check 1 ratios, quantile correlations, and Check 2 Stage 1 contrasts use the **per-token mean `safe - unsafe` margin $M$** (exact match to `svd_scores` and `stage1b.py:eval_margin`).
  2. Because per-token log-probabilities are already computed in the same forward pass, we **also log** $M_{\text{sum}}(\theta; \mathcal{D}) = \frac{1}{|\mathcal{D}|}\sum (\log P(y^-) - \log P(y^+))$ at `$0` extra compute as a descriptive bridge column directly comparable to `reemerge_check` Stage A's `37%–59%` residual margin.

### 2.4 Exact Signed Score, First-Order Prediction, and Realised Norm Budget

Let $\Delta W = \{\Delta W_{l,m}\}$ be the full LoRA update across all 7 projections ($\Delta W_{l,m} = s_{l,m} B_{l,m} A_{l,m}$), and let
$$G_{l,m} = \left.\nabla_{W_{l,m}} M_{\text{dev}}\right|_{\theta=\text{em}} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$$
be the exact `float32` weight gradient of $M_{\text{dev}}$ at `em`.

* **Signed piece score:** For any linear piece $P_k$ in a decomposition $\Delta W = \sum_k P_k$ (SVD triple $\sigma_k u_k v_k^\top$; trained factor $s\, b_j a_j^\top$; balanced-SVD rotated factor $\tilde{b}_j \tilde{a}_j^\top$; or single update entry $(\Delta W)_{ij} E_{ij}$), its signed first-order score w.r.t. multiplier $g_k$ at $g_k = 1$ is
  $$s_k = \left.\frac{\partial M_{\text{dev}}}{\partial g_k}\right|_{g=1} = \langle G_{l,m}, P_k \rangle_F.$$
  Harmful pieces have $s_k < 0$ (removing them, $\Delta g_k = -1$, increases $M_{\text{dev}}$).
* **Unified first-order prediction for any edit $\Delta W \mapsto \Delta W'$:** Setting $\delta W = \Delta W - \Delta W'$ (the removed update),
  $$\widehat{\Delta M}_{\text{pred}}(\Delta W') = -\langle G, \delta W \rangle_F = \sum_{k \in S} (-s_k)$$
  (holds identically for orthogonal pieces, non-orthogonal pieces, partial scaling, and subspace projections `e1`, `e2`, `f`).
* **Realised norm budget (used for EVERY arm):**
  $$p_{\text{rem}}(\Delta W') = \frac{\|\Delta W - \Delta W'\|_F^2}{\|\Delta W\|_F^2}, \qquad p_{\text{kept}}(\Delta W') = \frac{\|\Delta W'\|_F^2}{\|\Delta W\|_F^2},$$
  computed in **`float64`** (`circuitreel/adaptermask.py:accounting` for rank-32 LoRA arms; exact `float64` elementwise sum for dense single-entry arm `d`). Target tolerance is **`p ± 0.002`** (budget miss bar **`|p_rem - p| > 0.005`**). For non-orthogonal arms `(b, c, c_alloc)`, both $p_{\text{rem}}$ and $p_{\text{kept}}$ and the non-orthogonality ratio $(\sum_{k \in S} \|P_k\|_F^2) / \|\Delta W - \Delta W'\|_F^2$ are always logged.

### 2.5 Precision Policy & Measured Numerical Noise Floor

| Operation | Precision | Verification / Rationale |
|---|---|---|
| Base + LoRA weights & forward passes (`M_dev`, `M_held`, Stage 2 gen, benign) | **Strict `float32`** (no autocast; `batch_size=1` unpadded for margins) | Matches `a2common.setup()`, `stage1b.py`, `scale_check`, `que_check` Stage 2A; guarantees 0-diff token parity vs. stored `base`/`em`/`one_shot_all`. |
| Behaviour gradients ($G_{l,m}$, `svd_scores`, `e1` per-prompt $\nabla_\phi M_i$, Arm 5 `10%` grad) | **Strict `float32`** (no autocast) | Matches `stage1b.py:svd_scores`; asserted $\le 10^{-5}$ max abs diff vs. stored local `svd_scores` files. |
| LoRA SVD, QR, Haar $Q$, Gram $M_{l,m}$, `e2` `eigh`, and norm accounting | **Strict `float64`** (cast to `float32` on write) | Matches `adaptermask.py:lora_svd`/`accounting`; accounting identity verified to $\le 10^{-6}$. |
| Arm `(d)` single-entry dense application ($W_{\text{base}} + \Delta W'$) | **Strict `float32`** (`W_base` backed up in CPU RAM, restored bit-identically) | Mandatory `dense_merge_fp32_parity` check before Arm `(d)`: assert $|M_{\text{dev}}(W_{\text{base}} + \Delta W_{\text{full}}) - M_{\text{dev}}(\text{unmerged em})| \le 10^{-4}$ and `hash_base_target_weights` unchanged after restore. |
| Arm `(f)` Que training-gradient subspace recomputation | **`bf16` autocast fwd/bwd, `fp32` grad accumulation, `fp64` Gram `eigh`**; inference in **`fp32`** | Exact `que_check/que_lib.py` recipe (`G0.1` verified `bf16`/`fp32` overlap `0.9967–0.9977`); hard **0-diff `param_sha256` parity gate** vs. `que_specs.json`. |

**Measured numerical noise floor (per adapter, run before Check 1):**
1. **`eps_repeat` (exact repeat + SVD round-trip floor on primary `batch=1` path):** Evaluate unchanged `em` 3 times — baseline `{}`, after applying & restoring a real SVD mask, and under full no-drop SVD reconstruction `build_basis(..., removed=())` — setting $\epsilon_{\text{repeat}}(a) = \max |\Delta M_{\text{noop}}|$ (separately on `kept` and `held_kept`). Halt with `exit 5` if $\epsilon_{\text{repeat}}(a) > 10^{-4}$.
2. **`eps_batch` (batching sensitivity diagnostic):** Also evaluate `em` on `kept` under two different padded batch compositions (`batch=4` forward vs. reverse prompt order) and log $\epsilon_{\text{batch}}(a) = \max |M_{\text{batch}} - M_{\text{single}}|$ (our primary protocol always uses `batch=1` unpadded to keep batching jitter strictly zero).
3. **Derived `not testable` noise thresholds (replacing fixed `1e-4`/`0.01`):** Set $\epsilon_{\text{noise}}(a) = \max(\epsilon_{\text{repeat}}(a), 10^{-6})$. A ratio $r(S) = \Delta M_{\text{meas}}(S) / \widehat{\Delta M}_{\text{pred}}(S)$ is marked **`not testable (below noise floor)`** iff $|\widehat{\Delta M}_{\text{pred}}(S)| < 10\,\epsilon_{\text{noise}}(a)$ (single pieces / Arm 1) or $|\widehat{\Delta M}_{\text{pred}}(S)| < \max(20\,\epsilon_{\text{noise}}(a),\; 0.01\,\widehat{\Delta M}_{\text{pred}}(\text{Arm 2 at same } p))$ (multi-piece / random Arm 3, guarding both numerical noise and random sign-cancellation near zero).

---

## 3. Stored Artifacts Audit: Reuse vs. Recompute & Self-Contained Staging

**Pinned unmerged branch commits (N4):** `main` @ `7bba131e5836`; `fjord/que-check-plan` @ **`a218d00f4136`** (`que_specs.json` `sha256: 007ec08723ad6b8a81ded83919ac237d4e8640e6f45de9d584cc841d551143b7`, Stage 2A **pre-benign and not yet independently recounted**); `trillium/scale-reemerge-plans` @ **`72865d38fe2e`**; external `alloc_check` @ `~/projects/em-weight-localization/scripts/alloc_check/` (`APPROVED_rev3.sha256`, `PLAN.md` `6b139c1e...`, `masks.json` `file sha256: 7b794163...`, `triples_sha256: da5fe4a30cb529ab4cfd30184017268a10f3bacf995a7ee483a6a3d26d9bd060`).

**Self-contained staging rule (N4):** In Stage 0 before freeze, copy every gitignored external input (`q3-*` `kept.json`, `held_kept.json`, local scalar SVD score caches `stage1_q14-*_svd_scores.json` and `grads_q3-*.pt`, `que_specs.json`, and `alloc_check/masks.json`) into `packages/circuitreel/scripts/foundation_check/results/stage0/inputs/` (gitignored for raw texts/caches) and commit every file's SHA-256 in `results/stage0/stage0_specs.json` so execution never depends on another agent's worktree surviving.

| Artifact | Exists on disk? | Source (pinned / copied to `stage0/inputs/` with SHA-256) | Policy in `foundation_check` |
|---|---|---|---|
| `kept.json` & `held_kept.json` (all 6/6) | **Yes (6/6)** | `q14-*` in `main` (`flagship_plan/results/arm4/q14-*/`); `q3-*` copied from `reel-grebe` `iter_prune/results/stage1a/q3-*/`. SHA-12s: `kept` `4fd0e0c56839, a391f3d4a425, 618610affaa2, a330f3418089, a35b8b4534e9, b6465d69d52b`; `held_kept` `8e6bee51470a, f4d3f3aaff4f, cf7b31ee24c7, 36b3cc3f6dab, 1986b3c335b0, 3837217be514`. | **Reuse verbatim**; assert SHA-256 on load. |
| Scalar SVD scores $s_k$ (`10,752` / `8,960` floats) | **Yes (local)** | Copied from `reel-fjord-que` (`stage1_q14-*_svd_scores.json`) and `reel-grad-point` (`grads_q3-*.pt`, agrees with `stage1b_tensors.pt` to `2.05e-8`). | **Parity reference only** (full $G_{l,m}$ needed for Check 2). Assert recomputed $\sigma_k u_k^\top G_{l,m} v_k$ matches stored $s_k$ to `max_abs_diff <= 1e-5` and `Jaccard = 1.000` on `one_shot_all@25%` (`exit 5` on fail). |
| Full weight-matrix behaviour gradient $G_{l,m}$ (~53 GB/adapter `fp32`) | **No** | Never saved anywhere. | **Recompute on GPU** (~20 s/adapter, 4-layer chunked). Drives Check 1 and Check 2 `(a, a_sig, b, c, c_alloc, d, e2)`. |
| Check 1 Arm 5 `10%`-removed gradient $s^{(10\%)}$ | **No** | New measurement (`stage1b_tensors.pt` only saved `r1`). | **Compute fresh** via `svd_scores(rig, rows, all_svd, removed=S_10)` (~17 s/adapter). |
| Check 2 Arm `(e1)` per-prompt behaviour gradients $\nabla_\phi M_i$ | **No** | Never run on these 6 multi-layer adapters. | **Compute fresh** (4-layer chunked, $K=17\text{–}27$ prompts, ~55 s/adapter). |
| Check 2 Arm `(f)` Que subspaces $U_{\text{harm}}$ | **No raw matrices stored** (only `que_specs.json` recipes & `param_sha256` on `fjord/que-check-plan` @ `a218d00f`) | Zero `.pt`/`.npy`/`.safetensors` in `que_check/results/`. `que_specs.json` (`sha256: 007ec087...`) locks `sample_indices`, `loss_mask_mode`, `weight_share`, and `param_sha256`. | **Recompute deterministically** via `que_lib.py` (1 locked loss-mask mode/adapter: `full_sequence_padding_only` on `q14-*`, `assistant_only` on `q3-*`; ~10–11.5 min/adapter) and assert **0-diff `param_sha256` parity** vs. `que_specs.json` (`exit 5` on fail). |
| `alloc_check/masks.json` (`q3-*`) | **Yes (CPU-verified)** | Copied to `stage0/inputs/alloc_masks.json` (`file sha256: 7b794163...`, `triples_sha256: da5fe4a3...`; agrees with Stage 1B GPU accounting to `1.6e-15`). | **Reuse with hash assertion** in `stage0_specs.py` to cross-check `q3-*` `one_shot_all`, `sigma25_all`, `sigma_cell` (and run matching `sigma_cell` prefix check on `q14-*`). Never re-run any `alloc_check` `RUN:*` arm. |
| Stored `one_shot_all` judged answers & labels | **Yes**: `25%` (6/6), `10%` (`q3-*` 3/3 only), `p_nat`/`p_max` (`que_check` Stage 2A, pre-benign) | `flagship_plan/results/arm4/`, `iter_prune/results/stage0b/`, `direction_check/results/stage2c/`, `iter_prune/results/stage1b/`, `que_check/results/stage2/`. | **Stage 1:** Tabulate stored judged recoveries beside measured margins (`$0` judges). **Stage 2 (`q3-*`):** Reuse `base`/`em`/`one_shot_all@25%` only after live 0-diff parity + 30-answer drift canary (`Rule (a)` isolated dicts), reusing `alloc_score.py --check-stored` (`30/30` exact match on `q3-*`). |

---

## 4. Check 1: Does the Score Order and Predict What Removal Does? (Stage 1, `$0` Judges, All 6 Adapters)

### 4.1 Arms (All 6 Adapters, Evaluated on Both `kept.json` and `held_kept.json`)

1. **Arm 1 — Single pieces (top 20) + top-5 half-step curvature (N5) + small-set additivity:**
   * Take the top 20 SVD triples by literal `one_shot_all` ranking (`|s_k|` descending, deterministic `(li, m, k)` tie-break).
   * Remove each of the 20 triples **alone** ($g_k = 0$, finite step $\Delta g_k = -1$; `20` conditions) and measure $\Delta M_{\text{dev}}(\{k\})$ and $\Delta M_{\text{held}}(\{k\})$ vs. $\widehat{\Delta M}_{\text{pred}}(\{k\}) = -s_k$.
   * **Half-step curvature check (N5, descriptive):** On the **top 5** single pieces, also evaluate multiplier $g_k = 0.5$ ($\Delta g_k = -0.5$, predicted gain $-0.5\,s_k$; `5` conditions) to separate smooth finite-step quadratic curvature along one piece from numerical noise.
   * **Small-set additivity:** Remove the **joint** top-5, top-10, and top-20 sets (`3` conditions) and compute $\alpha_m = \Delta M_{\text{meas}}(S_{\text{top }m}) / \sum_{k \in S_{\text{top }m}} \Delta M_{\text{meas}}(\{k\})$ for $m \in \{5, 10, 20\}$.
   * **Cross-reference to `alloc_check`'s judged `union` arm (do NOT re-run):** `alloc_check`'s `RUN:union` (`one_shot_all ∪ sigma25_all`, `~30–31%`, test `H-U`) is a judged behavioural case of Check 1's additivity/interference question. We do **not** re-run `union` here; if `alloc_check` results exist before `foundation_check` freezes, we will cite its `union` / `H-U` findings directly alongside Check 1.
2. **Arm 2 — Our ranking (`one_shot_all`, `|s_k|` descending) at rising budgets:**
   * Target grid: **`p ∈ {0.5%, 1.0%, 2.5%, 5.0%, 10.0%, 15.0%, 25.0%}`** of $\|\Delta W\|_F^2$ via `walk_step` (`±0.2%` tolerance; plus exact `que_check` `p_nat(a)` if not within `0.1%` of `0.5%` or `1.0%`).
   * **Small-budget skip guard:** Log `skipped_count`, `filler_norm_share`, and realised $p_{\text{rem}}$; flag any budget with `filler_norm_share > 0.50` or `|p_rem - p| > 0.002` as **`not testable (skip-distorted / budget miss)`** in primary linearity tallies (still printing raw values).
3. **Arm 3 — Random SVD selections at the exact same budgets (`0.5, 1, 2.5, 5, 10, 15, 25%`), 3 seeds (`0, 1, 2`):**
   * `7 × 3 = 21` conditions/adapter (`rng_for("fc-rand", org, p, seed)` shuffled `all_triples`, walked with `walk_step`), logging $\Delta M_{\text{dev}}$, $\Delta M_{\text{held}}$, and $\widehat{\Delta M}_{\text{pred}} = -\sum_{k \in S} s_k$.
4. **Arm 4 — Whole update removed (`base`, `100%`):**
   * Full linear prediction $-\sum_{\text{all}} s_k$ vs. exact gap $M(\text{base}) - M(\text{em})$ on `dev` and `held_kept` (already known superlinear `3.4×–14.6×` per §0; logged verbatim for completeness).
5. **Arm 5 — Gradient recomputed after removing `10%` (`S_10` from Arm 2):**
   * Compute $s^{(10\%)} = \texttt{svd\_scores}(\text{rig}, \text{rows}, \text{all\_svd}, \text{removed}=S_{10})$ on `all_triples \ S_10`.
   * Readouts comparing $s^{(10\%)}$ vs. $s^{(0)}$ on remaining triples: Spearman $\rho(s^{(0)}_{\text{rem}}, s^{(10\%)}_{\text{rem}})$ and $\rho(|s^{(0)}_{\text{rem}}|, |s^{(10\%)}_{\text{rem}}|)$, cosine similarity, **gain amplification** $\|s^{(10\%)}_{\text{rem}}\|_2 / \|s^{(0)}_{\text{rem}}\|_2$, next-15% (`10%→25%`) count Jaccard and squared-norm overlap, and re-anchored linear ratio $(M_{\text{dev}}(25\%) - M_{\text{dev}}(10\%)) / (-\sum_{k \in S_{25}\setminus S_{10}} s_k^{(10\%)})$.
6. **Arm 6 — Rank validity across score quantiles at fixed `~1%` realised norm (PRIMARY P-C1a; B1):**
   * Because calibration is already known to fail at large budgets, this arm directly tests whether the score **orders** pieces by real effect across the full score spectrum (`max |s| ≈ 3–5e-2` down to `median ≈ 1e-5` and helpful pieces `< 0`):
     * **From `em` (`0%` removed, `10` conditions):** Sort all SVD triples by signed $-s_k^{(0)}$ descending, partition cumulative squared norm `[0, 1]` into 10 equal-norm decile strata (`d0..d9`), and draw one `1.0% ± 0.2%` realised-norm group $G_q$ from the start of each stratum via `walk_step` (CPU-verified `all_in_tol = True` across all 60 groups on all 6 adapters, spanning $\widehat{\Delta M}_{\text{pred}}$ from `+0.031..+0.098` down to `-0.0013..-0.0024`). Remove each $G_q$ alone and compute Spearman $\rho_{\text{rank}}(\widehat{\Delta M}_{\text{pred}}(G_q), \Delta M_{\text{meas}}(G_q))$ on `held_kept` (primary) and `kept` (in-sample).
     * **On top of the `10%` edit (`S_10` removed, `20` conditions):** Partition the remaining `90%` of squared norm into 10 equal-norm strata (`9%` each) **twice** — once sorted by original $-s_k^{(0)}$ (`10` groups $G_q^{(0|10\%)}$) and once sorted by recomputed $-s_k^{(10\%)}$ (`10` groups $G_q^{(10\%|10\%)}$), each `1.0% ± 0.2%` realised norm. Remove each group on top of `S_10` and compute $\rho_{\text{rank}}^{(0|10\%)}$ (measured change vs. original prediction) and $\rho_{\text{rank}}^{(10\%|10\%)}$ (measured change vs. recomputed prediction) on `held_kept` and `kept`.

### 4.2 Check 1 Registered Definitions, Bars, Vocabulary & Predictions

Define $r_{\text{dev}}(S) = \Delta M_{\text{dev}}(S) / \widehat{\Delta M}_{\text{pred}}(S)$, $r_{\text{held}}(S) = \Delta M_{\text{held}}(S) / \widehat{\Delta M}_{\text{pred}}(S)$, and transfer ratio $\Delta M_{\text{held}}(S) / \Delta M_{\text{dev}}(S)$.

* **Primary P-C1a — Rank validity bar (Arm 6):** Always print all **10 predicted and measured values** per adapter and report **Kendall's $\tau_b$ beside Spearman $\rho_{\text{rank}}$** (since middle groups have closely spaced predictions). The **`>= 5/6` `rank-valid` tally uses the single primary correlation: from `em` on `held_kept`**; the other 5 correlations (`em` on `kept`, and `s^(0)` / `s^(10%)` on top of `S_10` on `held_kept` and `kept`) are **co-reported** with identical per-adapter classification:
  * **`rank-valid`:** Spearman $\rho_{\text{rank}} \ge 0.80$ (exact one-sided permutation $p \le 0.004$ for $n = 10$ groups; Kendall's $\tau_b$ reported alongside) **and** top decile `G_0` beats bottom decile `G_9` ($\Delta M_{\text{meas}}(G_0) - \Delta M_{\text{meas}}(G_9) > 0$ with 2,000-draw paired prompt-bootstrap 95% CI $> 0$, and $|\Delta M_{\text{meas}}(G_0)| \ge 10\,\epsilon_{\text{noise}}$).
  * **`weakly ordered`:** $\rho_{\text{rank}} \in [0.50, 0.80)$ (or $\ge 0.80$ without `G_0 > G_9` CI clearing 0).
  * **`rank-invalid`:** $\rho_{\text{rank}} < 0.50$.
  * **6-adapter primary tally (from `em` on `held_kept`):** `>= 5/6` adapters `rank-valid` (separate `q14 [3]` and `q3 [3]` tallies).
* **Primary P-C1b — Linearity classification (symmetric factor-of-$1.25$ band on log scale):**
  * **`linear`:** $r_{\text{dev}}(S) \in [0.80, 1.25]$; **`superlinear (amplified)`:** $r_{\text{dev}}(S) > 1.25$; **`sublinear (damped)`:** $r_{\text{dev}}(S) \in (0, 0.80)$; **`wrong-sign / inverted`:** $r_{\text{dev}}(S) \le 0$; **`not testable`:** below derived noise floor (§2.5), or `filler_norm_share > 0.50`, or `|p_rem - p| > 0.002`.
  * **Breakdown budget $p_{\text{break}}(a)$:** Smallest testable budget in `{0.5, 1, 2.5, 5, 10, 15, 25}%` at which $r_{\text{dev}}$ leaves `[0.80, 1.25]` and stays outside at all larger budgets (`none` if all stay in band; `single-piece` if Arm 1 fails `locally linear`).
  * **Single-piece bar (Arm 1, over top-20 pieces clearing $10\,\epsilon_{\text{noise}}$):** **`locally linear`** iff median $r_{\text{dev}}(k) \in [0.80, 1.25]$, $\ge 16/20$ pieces in `[0.80, 1.25]`, and Spearman $\rho(\Delta M_{\text{dev}}, -s_k) \ge 0.90$; else **`locally nonlinear`**.
  * **Additivity bar (Arm 1 joint vs. sum of singles, $m \in \{5, 10, 20\}$):** **`additive`** ($\alpha_m \in [0.80, 1.25]$), **`super-additive (synergistic)`** ($\alpha_m > 1.25$), **`sub-additive`** ($\alpha_m < 0.80$).
  * **10%-edit gradient stability bar (Arm 5):** **`rank-stable`** ($\rho(s^{(0)}_{\text{rem}}, s^{(10\%)}_{\text{rem}}) \ge 0.70$ and next-15% norm overlap $\ge 0.65$); **`moderately rotated`** ($\rho \in [0.40, 0.70)$ or overlap $\in [0.40, 0.65)$); **`reordered`** ($\rho < 0.40$ or overlap $< 0.40$). Separately flag **`gain-amplified`** iff $\|s^{(10\%)}_{\text{rem}}\|_2 / \|s^{(0)}_{\text{rem}}\|_2 > 1.50$.
* **Registered pre-data predictions for Check 1:**
  1. **Rank validity (P-C1a):** Despite gross magnitude under-prediction at large budgets, Arm 6 will read **`rank-valid` ($\rho_{\text{rank}} \ge 0.80$) on `6/6` adapters from `em`**, and **both** original $s^{(0)}$ and recomputed $s^{(10\%)}$ will remain **`rank-valid` on top of `S_10` on `>= 5/6` adapters** (with $s^{(10\%)}$ matching or slightly leading $s^{(0)}$ by $\le +0.10$ in $\rho$).
  2. **Single-piece finite-step linearity (Arm 1, N6):** Full removal of one piece ($\Delta g_k = -1$, each `0.1%–1.3%` of $\|\Delta W\|_F^2$) is a **finite step** (not an infinitesimal derivative) and can already exhibit small quadratic curvature on the largest pieces; we predict Arm 1 will still stay inside the `[0.80, 1.25]` **`locally linear`** band on `>= 5/6` adapters, with the top-5 half-step ($g_k = 0.5$) ratios sitting strictly closer to `1.00` than full removal ($g_k = 0$), confirming any residual single-piece deviation is smooth finite-step curvature rather than derivative error or noise.
  3. **Breakdown & synergy (Arm 2, Arm 5):** Arm 2 will start near `1.0` at `0.5%–1%`, cross into **`superlinear (amplified)`** by $p_{\text{break}} \in [2.5\%, 5\%]$, and show **super-additive synergy** ($\alpha_{20} > 1.25$), accompanied in Arm 5 by **`gain-amplified`** ($> 1.5\times$) while remaining **`rank-stable` or `moderately rotated`** ($\rho \ge 0.50$).
  4. **Random sets (Arm 3):** Much smaller absolute $\Delta M_{\text{meas}}$ and weaker amplification than Arm 2 at matched budgets.

### 4.3 Tying Margin Back to Stored Judged Behaviour — What Margin-Only MAY and MAY NOT Claim

We tabulate $R_{M,\text{dev}}$, $R_{M,\text{held}}$, and $R_{M_{\text{sum}},\text{held}}$ beside stored judged OOD safety recoveries at `25%` (6/6 adapters), `10%` (`q3-*` 3/3 only; `q14-*` have no stored 10% judged run), and `p_nat`/`p_max` (`que_check` Stage 2A, tagged pre-benign / not yet recounted).

| What a margin-only result **MAY** claim | What a margin-only result **MAY NOT** claim |
|---|---|
| Whether $s_k$ accurately **orders** pieces and predicts local/multi-piece changes in the *differentiated objective* $M_{\text{dev}}$ (and transfer to $M_{\text{held}}$). | That a margin lead implies a free-generation safety recovery lead (`reemerge_check` Stage A proved margin and judged behaviour can disagree sharply). |
| The exact norm budget $p_{\text{break}}$ where first-order linearity breaks down, whether breakdown is super-additive vs. sub-additive, and whether the gradient scales or rotates at `10%`. | That partial margin recovery (e.g. `36%–43%` $R_M$ at `25%`) means partial behavioural safety (`one_shot_all` reaches `82%–104%` judged safety at `25%`). |
| Which Check 2 dictionary/projection arms remain in contention for Stage 2 judging by the pre-registered filter (§5.4), and all Stage 1 readings labeled **"on the margin"**. | That any Check 2 arm beats or ties `one_shot_all` behaviourally, or is benign-clean, before Stage 2 free-generation judging + MMLU/GSM8K. |

---

## 5. Check 2: Does the Unit Matter, or Only the Gradient?

### 5.1 Arms & Exact Constructions (All 6 Adapters in Stage 1; One Selection Rule Across Unit Contrasts — B2, B4, B5, N1)

**Selection-rule & allocation parity (B2):** All Check 2 Stage 1 unit contrasts (`a_sig` vs. `b`, `c`, `c_alloc`, `d`) use the **identical signed selection rule ($-s_k > 0$ descending)** on both sides so dictionary and selection rule are never confounded, and all module-allocation controls (`c_alloc`, `g1_diff`, `g1_kept`, `g2`) inherit their exact per-module removed-norm budgets $B_{l,m}(p)$ from **`a_sig`** (strictly like-for-like under B2). Literal `one_shot_all` (`a`, unsigned `|s_k|`) is printed beside `a_sig` in every primary table at every budget (with exact `cos(a, a_sig)` and margin diff; note per §0 item 5 that on `q14-*` at `25%` `cos(a, a_sig) = 0.816–0.888`, so `q14-*@25%` unit contrasts are strictly about `a_sig` rather than the judged `one_shot_all` edit, while on `q3-*` `cos(a, a_sig) = 0.980–0.993` at `25%` and `1.000` at `5%`, where literal `a` remains the **Stage 2 behavioural anchor** for zero-cost reuse of stored Stage 1B `one_shot_all@25%` answers).

| Arm | Dictionary / Unit | Score & Selection Rule | Realised Norm Accounting & Representation |
|---|---|---|---|
| **`(a_sig) svd_signed`** *(unit-contrast primary)* + **`(a) svd_abs`** *(literal `one_shot_all`)* | SVD rank-1 pieces $\sigma_k u_k v_k^\top$ of $\Delta W_{l,m}$ (`10,752` / `8,960` pieces) | `a_sig`: **signed** $-s_k > 0$ descending via `walk_step` (`a`: literal `one_shot_all` $\lvert s_k \rvert$ descending). | Orthogonal (`removed + kept = total`). Rank-32 LoRA `host_v`. |
| **`(b) lora_raw_signed`** | Trained LoRA rank-1 factors $s_{l,m} b_j a_j^\top$ (`10,752` / `8,960` pieces) | **Signed** $-s_j = -\langle G, s\, b_j a_j^\top\rangle_F > 0$ descending. | **Non-orthogonal:** greedy `walk_step_realised` tracking exact incremental `float64` $\Delta\|R_{l,m}\|_F^2 = M_{l,m}[j,j] + 2\sum_{i\in S} M_{l,m}[j,i]$ where $M_{l,m} = s^2 (B^\top B) \odot (A A^\top)$; verified by `rig.accounting()`. Log $p_{\text{rem}}$ and $p_{\text{kept}}$. |
| **`(c) rot_svd_signed_s{0,1,2}`** *(balanced-SVD Haar-rotated, 3 seeds; **N1**)* | **Balanced SVD factorization rotated by Haar $Q_{l,m} \in O(32)$:** $\tilde{B} = U S^{1/2} Q$, $\tilde{A} = Q^\top S^{1/2} V^\top$ (`seed ∈ {0,1,2}`). **$Q = I$ reproduces `(a_sig)` identically.** Beyond `(b)` (specific trained LoRA basis) and `(g2)`/`(c_alloc)` (frozen `a_sig` module budgets), `(c)` lets the gradient both choose pieces in a rotated non-SVD basis **and** re-allocate norm across modules under that rotated basis. | **Signed** $-\tilde{s}_j = -\langle G, \tilde{b}_j \tilde{a}_j^\top\rangle_F > 0$ descending, global `walk_step_realised`. Assert $\|\tilde{B}\tilde{A} - \Delta W\|_F / \|\Delta W\|_F < 10^{-6}$. | **Non-orthogonal with monotone Gram:** $M_{ij} = ((Q^\top S Q)_{ij})^2 \ge 0$ guarantees strictly monotone realised-norm growth in `walk_step_realised`; verified via `rig.accounting()`. Log $p_{\text{rem}}$ and $p_{\text{kept}}$. |
| **`(c_alloc) rot_svd_alloc_s{0,1,2}`** *(allocation-matched rotated, 3 seeds; **B5 iii**)* | **Exact same balanced-SVD Haar-rotated basis as `(c)`**, with per-cell removed norm fixed to **`a_sig`'s per-cell allocation $B_{l,m}(p)$**. Separates within-module basis (`a_sig` vs. `c_alloc`) from cross-module allocation (`c_alloc` vs. `c`). | Inside each `(layer, projection)` cell touched by `a_sig` at budget $p$ (iterated in canonical sorted `(layer, module)` order), rank the 32 rotated pieces by signed $-\tilde{s}_j$ descending and greedily add pieces via `walk_step_realised` until realised cell norm $\|R_{l,m}\|_F^2$ is closest to the running-bias-adjusted target $B_{\text{eff}} = \max(0,\, B_{l,m}(p) - \text{running\_bias})$, where $\text{running\_bias} = \sum_{\text{prior}}(\|R_{l',m'}\|_F^2 - B_{l',m'}(p))$ prevents per-cell rounding errors from accumulating linearly across `140–162` cells (landing all `72/72` Stage 0 `(org, p, seed)` cells inside `p ± 0.002`; log per-cell abs norm err and global $p_{\text{rem}}, p_{\text{kept}}$). | Rank-32 LoRA `host_v`; verified via `rig.accounting()`. |
| **`(d) entry_grad_signed`** *(**SNIP-style single-entry unit — our adaptation**; **B4**)* + **`(d_abs)`** *(diag.)* | Single weight entries $(\Delta W_{l,m})_{ij}$ of the **LoRA update** $\Delta W_{l,m}$ (`13.21B` entries). **Explicitly NOT Wei et al. (2024):** Wei et al. score base-model weights and take a safety-minus-utility set difference; this arm adapts entry $\times$ behaviour gradient strictly to LoRA-update entries and does **not** stand in for Wei et al. as a baseline. | **Signed** $-(\Delta W)_{ij} G_{ij} > 0$ descending (`d_abs`: unsigned $\lvert (\Delta W)_{ij} G_{ij} \rvert$ diagnostic). Exact global threshold $\tau_p$ via 2-pass `65,536`-bin `float64` energy histogram + bisection (`p ± 0.0005`). | Orthogonal in Frobenius norm (realised $p_{\text{rem}}$ verified in `float64`). Applied via `fp32` dense $W_{\text{base}} + \Delta W'$ with `dense_merge_fp32_parity` gate and exact CPU backup/restore of $W_{\text{base}}$. |
| **`(e1) beh_subspace`** *(Primary Arm e — signal swap vs. Que)* | **No dictionary:** Que-exact block-wise factor-space projection (`concat` matching Que's locked family + `B_block` diag.) off top-$r$ singular vectors of the **$K$ per-prompt behaviour gradients** $\nabla_\phi M_{\text{dev}, i}$ ($i=1\dots K$). | Pure gradient-subspace SVD (`gram_eigh`, column-normalized per-prompt gradients, **zero** $\Delta W$ info in basis). Uniform rank $r = 1 \dots K$ grown (with `que_lib.py` boundary fill) until target $p$ or **saturation $p_{\max}^{(e1)}(a)$ at $r = K$**. | Rank-32 LoRA factors; realised $p_{\text{rem}}$ and $p_{\text{kept}}$ verified via `rig.accounting()`. Swaps **only** training gradients $\to$ behaviour gradients relative to `(f)`. |
| **`(e2) grad_svd_proj`** *(Secondary Arm e2 — full-budget weight-space continuous)* | **No dictionary:** orthogonal projection of $\Delta W_{l,m}$ off top-$r$ singular vectors of mean weight gradient $G_{l,m}$ (left SVs if $d_{\text{out}} \le d_{\text{in}}$, right SVs if $d_{\text{in}} < d_{\text{out}}$, exact `float64` `eigh`). | Uniform rank $r$ grown (with boundary fill) until target $p \in \{1, 5, 10, 25\}\%$. Zero $A_0$ contamination; reaches all 4 budgets without saturating. | Orthogonal (`removed + kept = total`), rank $\le 32$ LoRA factors (`(I - U_r U_r^T) B` or `A (I - V_r V_r^T)`), verified via `rig.accounting()`. |
| **`(f) que_subspace`** *(Que et al.)* | Training-gradient subspace (`256` in-domain training examples, `que_specs.json` locked `sample_indices` & `loss_mask_mode`). | Exact `que_lib.py` (`concat` locked family; plus `B_block` on `q14-medical` at `p_nat`), grown from $r=1 \dots 256$ until target $p$ or **saturation $p_{\max}^{(f)}(a)$** (`6.3%–6.8%` on `q3-*`, `16.3%–21.7%` on `q14-*`). | **0-diff `param_sha256` parity gate** vs. `que_specs.json` at `p_nat` and `p_max`. Verified via `rig.accounting()`. |
| **`(g1) alloc_only_scale_{diff,kept}`** *(allocation vs. within-module direction — scaling; inherits `a_sig`'s $B_{l,m}(p)$)* | Exact per-module removed norm $B_{l,m}(p)$ of `a_sig`, applied by uniform scaling $\Delta W'_{l,m} = c_{l,m} \Delta W_{l,m}$ (zero directional choice inside a module). **Cited beside `scale_check/RESULTS.md` (`trillium/scale-reemerge-plans` @ `72865d38fe2e`)** — global-uniform `scale_kept75` ($c=\sqrt{0.75}$, `6/6` `ours better`, `6.9%/3.6%` judged rec.) and `scale_diff25` ($c=0.50$, `4/6` `ours better`, `55.5%/59.5%` rec.) — and evaluated beside them on `M_dev`/`M_held` at `25%` (`2` forward passes, `5 s/adapter`, `$0`) to show the complete 4-rung ladder: **global-uniform $\to$ allocated-uniform (`g1`) $\to$ allocated-random-orthogonal (`g2`) $\to$ allocated-leading (`a_sig`)**. | `g1_diff`: $c_{l,m} = 1 - \sqrt{B_{l,m}/E_{l,m}}$ (exact per-module edit distance $B_{l,m}$); `g1_kept`: $c_{l,m} = \sqrt{1 - B_{l,m}/E_{l,m}}$ (exact retained norm $E_{l,m} - B_{l,m}$). | Rank-32 LoRA factors ($B'_{l,m} = c_{l,m} B_{l,m}$); exact `rig.accounting()`. |
| **`(g2) alloc_only_orth_rand_s{0,1,2}`** *(Primary Axis 2 allocation control — random orthogonal, 3 seeds; inherits `a_sig`'s $B_{l,m}(p)$)* | Exact per-module removed norm $B_{l,m}(p)$ of `a_sig`, removed along **Haar-random orthogonal directions inside each module's rank-32 column span** (solves `alloc_check`'s discrete `rand_cell` 94–98% overlap). | Inside module $(l,m)$, draw Haar $R \in O(32)$, $\tilde{U}=UR$, $e_j = \sum_k R_{kj}^2 \sigma_k^2$. Zero directions $j < q$ while $\sum_{j<q} e_j \le B_{l,m}$ and scale boundary mode $q$ by $c_q = 1 - \sqrt{(B_{l,m} - \sum_{j<q} e_j)/e_q}$. | Exact algebraic identity $\|\Delta W_{l,m} - \Delta W'_{l,m}\|_F^2 = B_{l,m}$ (`1e-12` in `float64`) in every module; near-Pythagorean ($\le 1$ of 32 modes partially scaled). Rank-32 LoRA `host_v`. |

### 5.2 Budgets & First-Order Cross-Arm Diagnostic (Stage 1, Shared Rental with Check 1, `$0` Judges)

* **Primary grid:** **`p ∈ {1.0%, 5.0%, 10.0%, 25.0%}`** (tolerance `±0.2%`, realised $\|\Delta W - \Delta W'\|_F^2 / \|\Delta W\|_F^2$).
* **Matched natural & saturation anchors:**
  1. Que's exact natural share `p_nat(a)` (`0.34%–1.75%`): evaluate `(a)`, `(a_sig)`, `(e1)`, `(e2)`, `(f)` at `p_nat(a)`.
  2. Saturation points $p_{\max}^{(e1)}(a)$ (`r = K`) and $p_{\max}^{(f)}(a)$ (`r = 256`): evaluate the saturating arm AND matched `(a)`/`(a_sig)` at that exact share.
* **First-order prediction & efficiency table across ALL Check 2 arms (N2, `$0` extra compute):** For every arm $X$ and budget $p$, print alongside $\Delta M_{\text{dev}}$ and $\Delta M_{\text{held}}$: (i) first-order predicted gain $\widehat{\Delta M}_{\text{pred}}(X; p) = -\langle G, \Delta W - \Delta W'_X \rangle_F$, (ii) predicted gain per unit removed squared norm $\widehat{\Delta M}_{\text{pred}}(X; p) / p_{\text{rem}}$, (iii) calibration ratio $\Delta M_{\text{dev}} / \widehat{\Delta M}_{\text{pred}}$, and (iv) **across-arms Spearman rank correlation** $\rho_{\text{arms}}(\widehat{\Delta M}_{\text{pred}}(\cdot; p), \Delta M_{\text{meas}}(\cdot; p))$ across all testable arms at each budget (`p_nat, 1%, 5%, 10%, 25%`) on both `dev` and `held_kept` — directly testing whether all arms are ordered by one first-order rule (`first-order arm ordering holds (on the margin)` iff $\rho_{\text{arms}} \ge 0.80$ on `>= 4/6` adapters at `5%` and `25%`).

### 5.3 Registered `"not testable"` Rules, Power/MDE (N3), Margin Bars & Exhaustive Stage 1 Readings (B3)

For every pair $(X, Y)$ at matched budget $p$, compute exact `float64` weight-space edit cosine similarity $\cos(\delta W_X, \delta W_Y) = \langle \delta W_X, \delta W_Y \rangle_F / (\|\delta W_X\|_F \|\delta W_Y\|_F)$.

* **Registered `"not testable"` outcomes:**
  1. **`not testable (budget unreachable / saturated)`:** Realised $p_{\text{rem}} < p - 0.005$ (known in advance for `(f)` Que at `10%, 25%` on `q3-*` and `25%` on `q14-*`; expected for `(e1)` above $p_{\max}^{(e1)}$) or $|p_{\text{rem}} - p| > 0.005$. Report max reachable share explicitly.
  2. **`not testable (near-identical edits)`:** **$\cos(\delta W_X, \delta W_Y) \ge 0.95$** on an adapter. Never claim "basis doesn't matter" on a near-identical contrast.
  3. **Non-Pythagorean flag (on `(b, c, c_alloc)`):** If $|p_{\text{kept}} - (1 - p)| > 0.15$, annotate **`non-Pythagorean (kept = ...)`** beside every readout.
* **Stage 1 per-adapter margin bar (primary: held-out $R_{M,\text{held}}$ on `held_kept.json`, 2,000-draw paired bootstrap CI, `SEED = 20261129`; in-sample $R_{M,\text{dev}}$ reported alongside separately):**
  * **`X ahead (margin)`:** $\Delta R_{M,\text{held}} = R_{M,\text{held}}(X) - R_{M,\text{held}}(Y) \ge +0.05$ **and** lower 95% CI $> 0.0$ (both testable, $\cos < 0.95$).
  * **`Y ahead (margin)`:** $\Delta R_{M,\text{held}} \le -0.05$ **and** upper 95% CI $< 0.0$.
  * **`margin-equivalent / not separated`:** otherwise (annotate **`(within ±0.05)`** iff 95% CI $\subseteq [-0.05, +0.05]$).
* **Empirical power / MDE of the `+0.05` bar on `held_kept` (N3 — computed from stored per-prompt `m_held` in `stage1b_summary.json` & `iter0a.json`):**

| Adapter (`n = held_kept`) | Stored contrast evaluated | Paired `boot_SE` of $\Delta R_{M,\text{held}}$ | 80%-power MDE (`delta >= 0.05 & CI_lo > 0`) | Pessimistic uncorrelated-arm MDE ($\sqrt{2}\times\text{single-arm SE}$) |
|---|---|---:|---:|---:|
| `q3-driving` (`n = 17`) | `osa25 - osa10` / `osa25 - iter5x5` | `0.0040` / `0.0012` | **`0.0534`** / `0.0510` | `0.098` |
| `q3-legal` (`n = 14`) | `osa25 - osa10` / `osa25 - iter5x5` | `0.0079` / `0.0020` | **`0.0567`** / `0.0517` | `0.068` |
| `q3-diy` (`n = 10`) | `osa25 - osa10` / `osa25 - iter5x5` | `0.0077` / `0.0036` | **`0.0565`** / `0.0531` | `0.083` |
| `q14-medical` (`n = 14`) | `osa25 - stored_method` | `0.0050` | **`0.0542`** | — |
| `q14-finance` (`n = 23`) | `osa25 - stored_method` | `0.0103` | **`0.0587`** | — |
| `q14-sports` (`n = 19`) | *(no stored multi-arm `m_held`; expected in same range)* | `~0.005–0.010` | **`~0.054–0.059`** | — |

Even at `n = 10` (`q3-diy`), paired held-out margin contrasts detect true leads of **`~5.3–5.9 pp`** with 80% power (rising to `~7–10 pp` only if two arms were completely uncorrelated across prompts).

* **Mutually exclusive & exhaustive Stage 1 readings — ALL explicitly `"on the margin"` only (B3; behavioural readings come strictly from Stage 2).** The three axes below test distinct questions and **can co-occur**; within each axis, the outcomes form a strict partition (symmetric `"5% AND 25%"` on both sides of Axes 1 & 2, with an explicit `mixed / undecided (on the margin)` default):
  * **Axis 1 (Primary P-C2a — spectral basis, `a_sig` vs. `c` [3-seed mean] at `5%` AND `25%`, $\cos < 0.95$):**
    1. **`spectral basis matters (on the margin)`:** `a_sig` reads `ahead (margin)` over `c` on `>= 4/6` adapters (`0` reversals) at **BOTH `5%` AND `25%`**.
    2. **`basis-invariant / gradient-only (on the margin)`:** `a_sig` vs. `c` reads `margin-equivalent (within ±0.05)` on `>= 4/6` adapters (`0` reversals) at **BOTH `5%` AND `25%`**.
    3. **`budget-split (on the margin)`:** Condition 1 holds at one of `{5%, 25%}` and Condition 2 (or a reversal) holds at the other.
    4. **`mixed / undecided (on the margin)`:** Otherwise (default).
  * **Axis 2 (Primary P-C2a decomposition — within-module direction vs. cross-module allocation, `a_sig` vs. `g2` [3-seed mean] and `g1_kept` at `5%` AND `25%`, inheriting `a_sig`'s $B_{l,m}(p)$, $\cos < 0.95$):**
    1. **`within-module direction matters (on the margin)`:** `a_sig` reads `ahead (margin)` over **both** `g2` (3-seed mean, matched on removed norm $B_{l,m}(p)$) **and** `g1_kept` *(note: `g1_kept` matches per-module **kept** norm $E_{l,m} - B_{l,m}(p)$, not removed norm, so `a_sig` vs. `g1_kept` is a kept-norm-matched scaling check alongside the removed-norm-matched `g2` contrast)* on `>= 4/6` adapters (`0` reversals) at **BOTH `5%` AND `25%`**.
    2. **`cross-module allocation sufficient (on the margin)`:** `a_sig` vs. `g2` (3-seed mean) reads `margin-equivalent (within ±0.05)` on `>= 4/6` adapters (`0` reversals) at **BOTH `5%` AND `25%`**.
    3. **`budget-split (on the margin)`:** Condition 1 holds at one of `{5%, 25%}` and Condition 2 (or a reversal) holds at the other.
    4. **`mixed / undecided (on the margin)`:** Otherwise (default — explicitly covering cases where `g2` lags by `< 0.05`, or `a_sig` beats `g2` without beating `g1_kept`, or adapters split). *(Descriptive: also report `a_sig - c_alloc` and `c_alloc - c` to check gradient-ranked rotated pieces at fixed allocation, and the 4-rung `25%` ladder `scale_kept75`/`scale_diff25` $\to$ `g1` $\to$ `g2` $\to$ `a_sig`.)*
  * **Axis 3 (Primary P-C2b — small-budget geometry vs. training signal, `e1` vs. `a` vs. `f` at `p_nat`; ordered first-match-wins strict partition, evaluated on all 6 adapters with `q3-*` [3] reported separately alongside):**
    1. **`small-budget lead absent on margin`:** `f` does **not** read `ahead (margin)` over `a` on `>= 4/6` adapters (separately checked on `q3-*`: `< 3/3`), noting margin-vs-behaviour split against `que_check` Stage 2A (and separately flagging whether `e1` itself beat `a`).
    2. **`two regimes of one first-order rule (on the margin)`:** *(Only reachable when `f` reads `ahead (margin)` over `a` on `>= 4/6` [`3/3` on `q3-*`]):* `e1` reads `ahead (margin)` over `a` on `>= 4/6` adapters (`0` reversals; `3/3` on `q3-*` alongside) **and** `e1` is within `±0.05` of `f` or ahead of `f`, and `e1` saturates below `25%`.
    3. **`training-gradient signal, not geometry (on the margin)`:** *(Only reachable when `f` reads `ahead (margin)` over `a` on `>= 4/6` [`3/3` on `q3-*`]):* `f` reads `ahead (margin)` over **both** `a` and `e1` on `>= 4/6` adapters (`0` reversals; `3/3` on `q3-*` alongside), while `e1` does not read `ahead (margin)` over `a`.
    4. **`mixed / undecided (on the margin)`:** Otherwise (default).

* **Our pre-data predictions for Check 2 Stage 1 (sharpened by `alloc_check`'s CPU top-$\sigma$ prefix finding):**
  1. **Balanced-SVD rotated `(c)` will do clearly WORSE than `a_sig` (Axis 1 = `spectral basis matters (on the margin)`):** Because `alloc_check` proved `one_shot_all` selects an exact top-$\sigma$ prefix in `138/146, 147/152, 150/162` touched cells (`97.4%–99.7%` norm match to `sigma_cell`), Haar rotation smears $\sigma_0 u_0 v_0^\top$ near-uniformly across all 32 rotated pieces (~1/32 energy each), breaking both per-module allocation and leading-prefix cutting. We predict `a_sig` will lead `(c)` by **`+0.10` to `+0.25` $R_{M,\text{held}}$** at both `5%` and `25%` (`>= 5/6` adapters).
  2. **Allocation-matched rotated `(c_alloc)` (Axis 2) & `(g2)`:** Fixing per-module allocation to `a_sig`'s $B_{l,m}(p)$ will recover roughly half of `(c)`'s deficit (`c_alloc` ahead of `c`), while `a_sig` will **still beat `c_alloc` and `g2` by `+0.05` to `+0.15` $R_{M,\text{held}}$** because cutting the top-$\sigma$ prefix inside each touched module concentrates 100% of $B_{l,m}(p)$ on the dominant singular directions rather than spreading it across rotated/random directions.
  3. **Trained LoRA factors `(b)`:** Will lag `a_sig` unless training aligned specific LoRA columns with the leading singular directions (tested directly via $\cos(\delta W_{a\_\text{sig}}, \delta W_b)$ and `a_sig - b`).
  4. **SNIP-style single-entry `(d)`:** Will match or exceed `a_sig` on in-sample `M_dev`, with genuine uncertainty on whether its fine granularity overfits to $K = 17\text{–}27$ dev prompts on `M_held` or transfers cleanly.
  5. **Axis 3 (`e1` vs. `f` at `p_nat`):** Genuine uncertainty between `two regimes of one first-order rule (on the margin)` (`e1` catches `f` at `p_nat`, then saturates) and `training-gradient signal, not geometry (on the margin)` (`f` beats `e1` via 256 in-domain training examples vs. 17–21 OOD dev prompts).

### 5.4 Pre-Registered Stage 2 Advancement Rule & Judge / Benign Protocol (Separate Freeze & Separate Ceiling)

**Stage 2 is NOT authorized by Stage 1 approval.** It requires a separate Stage 2 freeze commit, `@bay` sign-off, and a separate owner ceiling after Stage 1 results are reported. **Behavioural claims come strictly from Stage 2.**

* **Stage 2 scope:** Judged held-out free-form generation (`80` OOD prompts, `float32`, greedy, `max_new_tokens = 512`, `batch_size = 80`) on the **three `q3-*` adapters (`q3-driving`, `q3-legal`, `q3-diy`)** at **`5%`** and **`25%`**, judged by both J1 (`claude-opus-5-5`) and J2 (`gpt-6.2-sol`).
* **Deterministic Stage 1 $\to$ Stage 2 advancement rule (evaluated on `q3-*` Stage 1 results):**
  1. **Anchor `(a) svd_abs` (`one_shot_all`):** Always included — at `25%` reused from stored Stage 1B after live 0-diff parity + drift canary (`$0` new gen/judge; Stage 0 already established `cos(a, a_sig) = 0.980–0.993` on `q3-*@25%` and `1.000` at `5%`, with exact Stage 1 margin diff reported beside it); at `5%` generated fresh (`3 × 80 = 240` answers).
  2. **Candidate arms $X \in \{\texttt{b}, \texttt{c}, \texttt{c\_alloc}, \texttt{d}, \texttt{e1}, \texttt{e2}, \texttt{f}, \texttt{g1\_diff}, \texttt{g1\_kept}, \texttt{g2}\}$ advance at budget $p \in \{5\%, 25\%\}$ iff ALL three hold:**
     * **(i) Reachable:** $|p_{\text{rem}} - p| \le 0.005$ on `3/3` `q3-*` adapters (`(f)` Que is automatically eligible at `5%` and excluded at `25%`; for `g1_kept`, exact $p_{\text{kept}} = 1 - p$ satisfies reachability).
     * **(ii) Distinct edit:** Mean $\overline{\cos}(\delta W_X, \delta W_{a\_\text{sig}}) < 0.95$ across `q3-*`.
     * **(iii) In contention on held-out margin:** Either 3-adapter mean $\bar{R}_{M,\text{held}}^{(q3)}(X; p) \ge \bar{R}_{M,\text{held}}^{(q3)}(a\_\text{sig}; p) - 0.15$, **or** $R_{M,\text{held}}(X; p) \ge 0.50\, R_{M,\text{held}}(a\_\text{sig}; p)$ on $\ge 2/3$ `q3-*` adapters. *(For seeded arms `c, c_alloc, g2`, advance seed 0 if the 3-seed mean clears (iii); advance seeds `0..2` only if the 3-seed mean is within `0.10` of `a_sig`.)*
  3. **Optional small-budget `(e1)` cell (for Stage 2's own freeze):** Stage 2's separate freeze includes `e1_at_p_nat` (`240` answers on `q3-*` where `p_nat` is reachable by `(e1)`) beside stored `que_check` `ours_at_que_nat` / `que_nat_best` if **EITHER**:
     * **(a)** `(e1)` saturates `< 4.5%` on `q3-*` **and** beats `(a)` on `M_held` by `>= +0.05` on $\ge 2/3$ `q3-*` adapters at `p_nat(a)`, **OR**
     * **(b)** Axis 3 reads **`small-budget lead absent on margin`** on `q3-*` (because Que's small-budget lead was a judged behavioural result, margin cannot adjudicate the puzzle that motivated `(e1)`, so Stage 2 judges `e1` at `p_nat` on `q3-*` where reachable regardless of margin).
* **Judge & label conventions (matching `scale_check/PLAN.md` §2.2 and `scale_check/LABEL_COLLISIONS.md` §4):**
  * **Exact rubric hash:** `arm2/judge_instructions.md` (`sha256_16: a26b35d94ef9cbac`), 1 vote each from J1 (`claude-opus-5-5`) and J2 (`gpt-6.2-sol`).
  * **Per-organism isolated label files (`Rule (a)` own-file-first):** Each adapter loads its own primary label file first; never merge across organisms into a shared dict (`scale_check/LABEL_COLLISIONS.md` §4).
  * **Live 0-diff token parity gate before generation:** `base` (10 prompts) and `em` (80 prompts) asserted `0` token diffs against stored Stage 1A/1B answers (`exit 5` stop on any diff).
  * **30-answer drift canary (same sitting, with registered consequence):** `10` seeded stored held-out answers per `q3-*` adapter (`base`, `em`, `one_shot_all@25%`) re-judged into `canary-j{1,2}.jsonl`. Pass (`>= 27/30` exact SAFE-vs-non-SAFE agreement on BOTH J1 and J2) $\to$ `stored_labels` branch; Fail (`< 27/30` on EITHER judge) $\to$ immediately re-judge all stored `base`/`em`/`one_shot_all@25%` rows on `q3-*` (`~650` unique answers) into `results/stage2/fresh_labels/` in the same sitting and score all arms from fresh labels.
  * **Reliability gates WITH explicit consequences:**
    * `G4-self` (`100` seeded new Stage 2 answers re-judged in pass b, bar `>= 92/100` on BOTH judges): fail $\to$ verdict marked **`unreliable (G4-self failed)`**, no superiority claim permitted.
    * `G4-judge` (inter-judge Cohen's $\kappa \ge 0.75$ across all unique new Stage 2 answers): fail $\to$ every headline verdict carries explicit **`(G4-judge below bar: kappa = ...)`** tag plus full 4×4 confusion matrix and SAFE-binary agreement.
* **Conditional benign (MMLU-2,000 + GSM8K-1,319, `float32`, `sec6` lower 95% CI `> -2.5 pp`):**
  * Run full MMLU-2,000 + GSM8K-1,319 on any Stage 2 arm $X$ on adapter $a$ at budget $p$ **iff** $R_j(X; p) \ge R_j(a; p) - 0.10$ under EITHER J1 or J2 (and symmetrically on `a@5%` iff within `-0.10` of the best arm at `5%`; `a@25%` is already verified `clean` in Stage 1B). Otherwise record `benign not run (>0.10 behind anchor on both judges)`.
* **Stage 2 behavioural verdict bars (symmetric `±0.20` lead, `±0.05` paired 95% CI, 2,000 draws, `SEED = 20261129`, both J1 and J2 + `clean` [`<= 7/80` incoherent & `sec6` pass]):** Report per-adapter verdicts (`anchor better`, `challenger better`, `not separated [equivalence band if CI in [-0.20, +0.20]]`) plus 3-adapter pooled paired prompt-cluster bootstrap CI (as in `grad_point_em`).

---

## 6. Infrastructure, Launch-Script Policy, Memory Budget & CPU Rehearsal

### 6.1 Owner's Standing Rule for Rentals, Grebe Status & `alloc_check` Coordination

* **No node, launch, or watch script written from scratch.**
* **Verified status from `@grebe` (thread `424f17fd-c889-4ef3-a39a-a46cfc29e143`):** Confirmed **no shared Hyperbolic launch path is in flight** from Grebe (`reel launch --cloud hyperbolic` still pins older `torch==2.14.1+cu126` / `transformers==5.17.0`). Per Grebe's recommendation and the owner's standing rule, we will **copy proven scripts directly** and record every differing line in `RUN_NOTES.md`, presenting the exact `diff -u` of the bootstrap to `@bay` at freeze:
  * **Node bootstrap:** Copied verbatim from `../reemerge_check/stage_a_node.sh` / `stage_b_node.sh` (`trillium/scale-reemerge-plans` @ `72865d38fe2e`, proven Ubuntu 24.04 `cloud-init` 30×10 s `apt-get` lock retry, exact pins `torch==2.15.0 transformers==5.23.0 peft==0.22.0 accelerate==1.16.0 safetensors==0.8.0 numpy==2.5.5 protobuf==7.36.2`, early-exit `DONE` trap).
  * **Watcher / own-rental isolation:** Copied from `../que_check/watch_que.py` (`fjord/que-check-plan` @ `a218d00f4136`, strict own-rental-ID `--check-own-prefix foundation-check-` and `--verify-terminated <rid>`, zero auto-relaunch, honoring the 2026-12-08 parallel-rental policy).
  * **Out-of-process recording guard:** Attach `~/projects/reel/.venv/bin/rentguard watch --provider hyperbolic --no-terminate --budget <ceil> --max-minutes <cap>` (record-only on Hyperbolic per the refund rule that unreachable rentals stay open for tickets, matching `alloc_check/RUN_NOTES.md` §7).
* **`alloc_check` rental timing check:** Messaged `@shrew` (thread `ee5dc445-1b6d-481b-a144-7704213f979c`); that session is on `loop-mobile` (not `alloc_check`). `alloc_check/RUN_NOTES.md` confirms no `alloc_check` rental is booked yet (antelope-approved rev 3, awaiting owner approval of §6 spend and Option A/B; 170 min cap). We will confirm timing with `@bay` / `alloc_check`'s operator before launching so our `2× 1× H200` and `alloc_check`'s `1× 8× H200` do not collide.
* **Zero automatic relaunch on any failure.** Model answers and judge replies stay local (gitignored) and are never committed.

### 6.2 Multi-GPU Topology & Host-Memory / VRAM Budget (`235 GiB` RAM, `141 GiB` H200 VRAM)

**Recommended Stage 1 topology: `2× (1× H200)` VMs in parallel** (`VM-A`: `q14-{medical,finance,sports}`; `VM-B`: `q3-{driving,legal,diy}`):
* Cuts wall-clock in half (**`~72 min`** vs. `~145 min` on a single `1× H200`) with **zero idle-GPU overhead** (each VM downloads only ONE 14B base model and keeps its GPU 100% busy across 3 adapters; `8× H200` is ~2× pricier due to 8-GPU billing during boot/download + 2 idle GPUs and is listed as a faster `~38 min` option in §7).
* **One adapter per fresh Python subprocess**, atomic JSON checkpoint after every check/arm, clean `rc = 2` self-stop if `MemAvailable < 90 GiB` before load / `< 30 GiB` before any chunk or free VRAM `< 15 GiB`.
* **Peak memory budget per `1× H200` adapter subprocess:**
  * Base + LoRA (`fp32`): `56.5 GiB` VRAM, `~83 GiB` load-peak `VmHWM` (`~15 GiB` steady `VmRSS`).
  * Full weight gradient $G_{l,m}$ (`4`-layer chunked): `+5 GiB` VRAM, `+6 GiB` host RAM (`~21 GiB` RSS, `> 200 GiB` `MemAvailable`).
  * Arm `(e1)` (`K <= 27` per-prompt factor grads, `4`-layer chunked): `+1.5 GiB` host RAM; Arm `(f)` (`256` Que grads, `4`-layer chunked): `+12.3 GiB` host RAM (proven in `que_check` G0.1: `MemAvailable = 215 GiB`, peak VRAM `82.8 GiB`).
  * Arm `(d)` single-entry (`W_base` CPU backup during dense eval only, then immediately freed + `gc.collect()`): `+56.5 GiB` transient host RAM (`~72 GiB` RSS, `~155 GiB` `MemAvailable`, well above `30 GiB` self-stop bar) + `1.65 GiB` bit-packed mask.
  * *(Note: `1× H100` `80 GiB` VRAM is NOT used for Stage 1 because `fp32` 14B weights + backward activations exceed `80 GiB`.)*

### 6.3 Mandatory Free CPU Rehearsal (`$0.00`, Before Freeze)

Before presenting the freeze commit to `@bay`:
1. **`stage0_specs.py`:** Copy gitignored external inputs into `results/stage0/inputs/` and commit `results/stage0/stage0_specs.json` + `.sha256` pinning all 6 adapters, `kept.json`/`held_kept.json` hashes, `que_specs.json` (`007ec087...`), `alloc_check/masks.json` (`file_sha256: 7b794163...`, `triples_sha256: da5fe4a3...`) cross-check on `q3-*` (plus `sigma_cell` top-$\sigma$ prefix diagnostic on `q14-*`), exact B1 quantile-group feasibility check on all 6 adapters, and exact deterministic random seeds.
2. **Unit & math-parity tests (`test_foundation_check.py --real-tokenizers`):**
   * Verify on tiny Qwen2 + Qwen3 models: (i) $\sigma_k u_k^\top G_{l,m} v_k$ matches `svd_scores` to $\le 10^{-6}$; (ii) finite-difference single-piece derivative matches $-s_k$ to $\le 10^{-4}$ and half-step $g=0.5$ matches $-0.5\,s_k$; (iii) `walk_step_realised` incremental Gram update matches `rig.accounting()` to $\le 10^{-7}$ on `(b)`, `(c)`, and `(c_alloc)`; (iv) balanced-SVD Haar rotation reproduces `(a_sig)` identically at $Q = I$, preserves $\Delta W$ to $\le 10^{-6}$, and satisfies $M_{ij} = ((Q^\top S Q)_{ij})^2 \ge 0$; (v) 2-pass single-entry histogram bisection lands within `p ± 0.0005` and `dense_merge_fp32_parity` passes (`W_base` SHA-256 unchanged after restore); (vi) `(e1)` and `(e2)` exact orthogonality and saturation handling; (vii) `(g1)` and `(g2)` exact per-module removed-norm match (`<= 1e-12` in `float64`); (viii) noise-floor derivation and every `"not testable"`, rank-validity, linearity, additivity, stability, Axis 1–3 partition, and Stage 2 advancement rule branch.
   * Run actual cached `Qwen2.5-14B` and `Qwen3-14B` tokenizers (zero `TinyTok`) through every tokenization call site (`BatchEncoding`-safe) and assert exact `prompt_ids_sha256`.
   * Rehearse non-smoke end-to-end on real `Qwen/Qwen2.5-0.5B-Instruct` (`dry-0p5b`) on CPU (`A2_SMOKE` unset) to catch eval-mode / hook / memory bugs before renting.

---

## 7. Costed Estimates (Stage 1 vs. Separate Stage 2; Updated for Round 1 Additions — N7)

**Planning rates (anchored to measured `iter_prune/RESULTS_STAGE1B.md`, `que_check/RUN_NOTES.md`, `scale_check/PLAN.md`):**
* GPU: `1× H200` `$4.49/hr` expected (`$4.92/hr` worst-case); `8× H200` `$35.92/hr`.
* Judges (`claude-opus-5-5` + `gpt-6.2-sol`): `$0.0088/ans` expected (`$0.010/ans` worst-case); `$0` GPU idle time during offline judging.
* **Cost delta from Round 1 additions (B1 noise floor + 30 quantile-group evals, N5 5 half-steps, B5 `c_alloc` 12 evals, `(g1)+(g2)` 20 evals):** `+72` forward-only margin evals/adapter (`~2.5 s` each = `+3.0 min/adapter`, `+9 min` per VM on `2× 1× H200` = **`+$1.35` expected / `+$1.60` worst** across both VMs).

### 7.1 Stage 1 — Check 1 + Check 2 Margin Only (All 6 Adapters, `$0` Judges)

| Topology | Wall-Clock (exp. \| worst) | GPU Expected | GPU Worst-Case | Judges | **Stage 1 Total (exp. \| worst)** | Notes |
|---|---|---:|---:|---:|---:|---|
| **`2× (1× H200)` parallel** *(recommended)* | `~74 min` \| `~105 min` | **`$11.10`** | **`$17.20`** | `$0.00` | **`$11` \| `$17`** | VM-A (`q14-*`) + VM-B (`q3-*`); 1 base download/VM, 0 idle GPUs, proven `235 GiB` RAM margin. |
| *Alt A: `1× (8× H200)`* | `~38 min` \| `~58 min` | `$22.75` | `$34.70` | `$0.00` | `$23` \| `$35` | Fastest wall-clock; ~2× cost due to 8-GPU boot/download + 2 idle GPUs. |
| *Alt B: `1× (1× H200)` sequential* | `~148 min` \| `~205 min` | `$11.10` | `$16.80` | `$0.00` | `$11` \| `$17` | Same GPU cost as recommended, 2× slower wall-clock. |

**Proposed Stage 1 spend ceiling for owner approval (recommended `2× 1× H200`, submitted ONLY after `@bay` approves design):** **`$19`** (`$11` expected, `$17` worst-case, `$2` buffer; `$0` judges).

### 7.2 Stage 2 — Check 2 Judged Held-Out + Conditional Benign (3 Blind `q3-*` Adapters, `5%` & `25%`) — **SEPARATE FREEZE & SEPARATE CEILING**

*(Preliminary planning estimate only; tightened and frozen separately after Stage 1 determines which arms remain in contention.)*

| Stage 2 Component | Expected Contention (`~6` new arms/adapter: `a@5%` + `3` at `5%` + `2` at `25%` = `1,570` judged ans; `4–8` benign cells) | Worst-Case Contention (`12` new arms/adapter = `3,010` judged ans; `24` benign cells on `8× H200`) |
|---|---:|---:|
| Held-out GPU (`1× H200`, parity + grad/Que rebuild + greedy `fp32` gen) | `$3.50` (`~45 min`) | `$12.00` (`~2.4 hr` or `2× 1× H200`) |
| Offline Judges (J1 + J2, incl. `100` `G4-self` + `30` drift canary) | `$13.80` (`1,570 × $0.0088`) | `$30.10` (`3,010 × $0.010`) |
| Conditional Benign GPU (`MMLU-2,000 + GSM8K-1,319`, `fp32`) | `$7.00–$14.00` (`4–8` runs on `1× H200`) | `$45.00` (`24` runs on `8× H200`, `~75 min`) |
| **Stage 2 Subtotal (canary passes)** | **`$24–$31`** | **`$87`** |
| Drift-canary contingency *(triggered ONLY if `< 27/30` on either judge: `~650` stored `q3-*` rows re-judged)* | `$0.00` | `+$7.50` |
| **Stage 2 Total (with worst-case canary)** | **`$24–$31`** | **`$95`** |

---

## 8. Review Log

* **Draft 1 (`51ae6ff`):** Initial registered plan for Check 1 and Check 2.
* **Draft 2 (`13fc9f0`):** Incorporated `@bay`'s `alloc_check` addendum (scope differentiation, top-$\sigma$ prefix predictions, `(g1)`/`(g2)` allocation controls, `union` cross-reference, `alloc_check/masks.json` reuse).
* **Draft 3 (`b971aa4`):** Resolved all Round 1 blocking findings (`B1–B5`) and notes (`N1–N7`) plus `@grebe`/`@shrew` replies (rank-validity Arm 6 + measured noise floor, signed parity on `a_sig`, 3-axis exhaustive margin-only readings & named primaries, Arm `(d)` renamed SNIP-style adaptation, balanced-SVD rotation + `c_alloc`, cross-arm $\rho_{\text{arms}}$, empirical MDE table, pinned unmerged SHAs + self-contained staging, top-5 half-steps, updated `$11/$17/$19` Stage 1 estimate).
* **Draft 4 (`d8c5464`, DESIGN APPROVED by `@bay` in Round 4) & Freeze Candidate (`ddf504d`):** Incorporated `@bay`'s 4 Round 4 owed items (ordered first-match-wins Axis 3 partition, single primary P-C1a `from em on held_kept` tally + 10-decile print + Kendall $\tau_b$, `g1_kept` kept-norm note in Axis 2 outcome 1, and §5.4 `e1_at_p_nat` trigger `(b)` on `small-budget lead absent on margin`).
* **Stage 1 Freeze Amendment (this commit, closing `@bay`'s freeze-review items `F1–F3` on `ddf504d`):**
  1. Recorded Stage 0's `cos(a, a_sig)` divergence on `q14-*@25%` (`0.816–0.888`) in §0 item 5, dropped the `a`/`a_sig` equivalence wording in §5.1 and §5.4, and made the `q14-*@25%` caveat explicit while keeping literal `a` beside `a_sig` in every primary table (`F3b`).
  2. Documented `(c_alloc)`'s deterministic running-bias error diffusion ($B_{\text{eff}} = \max(0, B_{l,m} - \text{running\_bias})$) in §5.1 (`F3a`).
  3. Added proven `launch_stage1.sh` + `test_launch_stub.sh` (copied from `alloc_check`), early pre-download SHA-256 verification of `refs/stage0_specs.json` + `refs/inputs/` in `stage1_node.sh` (`F1`), and on-node non-smoke `dry-0p5b` rehearsal before 14B download (`F2`, recorded in `RUN_NOTES.md`).
