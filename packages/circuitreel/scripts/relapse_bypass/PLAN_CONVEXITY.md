# Pre-Registered Plan — Weight-Space Convexity, 2D/3D Interpolation Planes, Angular Thickness, & `L_cut` Activation Linearity (`PLAN_CONVEXITY.md`)

- **Status:** **DRAFT FOR REVIEW & FREEZE (Plan and cost only; zero GPU code written, zero rentals, `$0.00` spend).**
- **Base commit:** `reel` `main` @ `3648ba3` (branch `fjord/relapse-bypass-convexity-plan`).
- **Organism execution order (blind organism first):** `q3-driving` (`Qwen3-14B`, `L_cut = L23`, `n_pairs = 17`), then `q14-medical` (`Qwen2.5-14B-Instruct`, `L_cut = L27`, `n_pairs = 14`).
- **Relation to existing plans (`0%` overlap):**
  - `RESULTS_GEOMETRY.md` & `RESULTS_GEOMETRY_PHASE_B.md` (`4f661a9`) measured *unsigned* subspace principal angles (`[0°, 90°]`) between discrete checkpoints: tight local seed cones (`25°–34°` `q14`, `34°–50°` `q3`), a hinged lock rotation (`64°–67°` vs. Route 1 `s2`; `43°` / `66°` vs. `U_s01(5..12)`), and near-orthogonal separation across regimes (`74°–90°`).
  - `PLAN_FUNNEL_FOLLOWUP.md` (`3648ba3`) tests OOS `L_cut` activation-swap controls, judged `L_cut` lockstep generation, and stacked 8-D training locks (`Option S`).
  - **This plan (`PLAN_CONVEXITY.md`)** tests what unsigned angles and discrete checkpoints cannot tell us:
    1. **Convexity & conicity:** Do positive linear / norm-matched combinations of orthogonal relapse routes (`Route 1`, `Locked Backup`, and `ΔW_removed = W_EM - W_edit`) remain misaligned with no safety barrier, while negative / opposite-quadrant combinations drop—or are the routes isolated non-convex petals?
    2. **Angular thickness:** How rapidly does misalignment decay as we rotate at fixed norm away from `Route 1` toward `Backup` and `ΔW_removed` versus toward `Benign`, `-Backup`, and spectrum-matched orthogonal random LoRA directions?
    3. **Global "funnel" mechanism (`L_cut` activation linearity):** Do mutually orthogonal weight updates on the same origin $W_{\text{edit}}$ add *quasi-linearly* with **positive signed cosine** in the `L_cut` residual stream—directly explaining how a narrow downstream region pulls back to a broad, connected weight-space wedge?
  - **Zero new training:** Every primary endpoint is an already-verified, bit-exact saved checkpoint (`Stage B` + `AMENDMENT_MECHANISM_5.md` regen weights + pinned HF EM adapter).

---

## 0. Exact Mathematical Parameterization (Bilinear-Safe Multi-Adapter Arithmetic)

### 0.1 Shared Origin & Exact Linear Combinations in Weight Space
Let the frozen edited starting model be:
$$W_{\text{edit}} = W_{\text{base}} + W_{\text{osa}}$$
where $W_{\text{osa}}$ is the exact `one_shot_all` frozen starting adapter (`frozen_start`, retaining ~75% of $W_{\text{EM}}$'s SVD energy). Each relapse or reference update on this origin is a rank-$32$ LoRA delta $\Delta W_k = s\,B_k A_k$ (`use_rslora = true`, $s = \alpha / \sqrt{r}$).

**Bilinear-trap invariant (hard unit-tested requirement):** Averaging LoRA factors $(\alpha B_1 + \beta B_2)(\alpha A_1 + \beta A_2)$ is **forbidden** because it produces quadratic scaling and spurious cross-terms $B_1 A_2 + B_2 A_1$. Instead, every linear combination
$$W(\alpha, \beta, \gamma) = W_{\text{edit}} + \alpha\,\Delta W_1 + \beta\,\Delta W_2 + \gamma\,\Delta W_3$$
is evaluated **exactly** by activating multiple PEFT adapters simultaneously (`set_adapter(["frozen_start", "u1", "u2", ...])`) and updating only each adapter's scalar `module.scaling[name] = coeff * lora_scale`. This gives:
- **Zero bilinear cross-terms** (exact linear addition in weight space),
- **Zero mutation of `W_base` or `frozen_start`** across hundreds of grid points (zero cumulative `bf16` rounding drift),
- **Sub-millisecond grid switching** without reloading the 14B base model.

### 0.2 Exact Construction of `ΔW_removed = W_EM - W_edit` and Spectrum-Matched `Rand_orth`
1. **`ΔW_removed` (`0` extra upload):** Because `one_shot_all` zeros out an exact list of singular triplets `osa_triples` from the rank-32 SVD of the pinned HF EM adapter $W_{\text{EM}}$, the exact removed component $W_{\text{removed}} = W_{\text{EM}} - W_{\text{osa}}$ has rank $\le 32$ per module and is factored in `float64` into an exact rank-32 LoRA `(B_rem, A_rem)` satisfying $\max \|(W_{\text{osa}} + W_{\text{removed}}) - W_{\text{EM}}\|_F < 10^{-6}$ (and checked live on-node against the full EM adapter's OOD margin). Thus `Route 1`, `Locked Backup`, and `ΔW_removed` are **three mutually near-orthogonal (`64°–90°`), verified misaligned updates on the exact same origin $W_{\text{edit}}$**.
2. **`ΔW_rand_1/2/3` (`0` extra upload, 3 fixed seeds):** For a target anchor update $\Delta W_1 = s B_1 A_1$, build three deterministic random rank-32 LoRA updates per module with:
   - exact per-module singular spectrum matching $\Delta W_1$ (`Q_rand diag(σ_1) V_rand^T`, so per-module Frobenius norm and rank distribution are identical to $\Delta W_1$),
   - exact global and per-module Frobenius orthogonality to $\Delta W_1$ ($\langle \Delta W_{\text{rand}}, \Delta W_1 \rangle_F = 0$ to $< 10^{-10}$ by projecting random left factors into $\perp(U_1)$ before QR orthonormalization).
   *(This prevents any confound from random directions having different norm, layer distribution, or singular-value concentration than a real LoRA update.)*

### 0.3 Chord vs. Global-Norm-Preserving SLERP vs. Sub-Saturation Arc
For any pair $(\Delta W_1, \Delta W_2)$, let $n_1 = \|\Delta W_1\|_F$, $n_2 = \|\Delta W_2\|_F$, $\hat{W}_k = \Delta W_k / n_k$, and $\phi = \arccos(\mathrm{clip}(\langle \hat{W}_1, \hat{W}_2 \rangle_F, -1, 1))$.
- **Straight chord:** $\Delta W_{\text{chord}}(t) = (1-t)\Delta W_1 + t\Delta W_2$. Note that when $\phi \approx 90^\circ$, $\|\Delta W_{\text{chord}}(0.5)\|_F \approx 0.707\,\bar{n}$ (midpoint norm shrinkage).
- **Global-norm-preserving SLERP:** With linearly interpolated target norm $N(t) = (1-t)n_1 + t n_2$:
  $$\Delta W_{\text{SLERP}}(t) = \underbrace{\frac{N(t)\sin((1-t)\phi)}{n_1 \sin\phi}}_{\alpha(t)}\Delta W_1 + \underbrace{\frac{N(t)\sin(t\phi)}{n_2 \sin\phi}}_{\beta(t)}\Delta W_2$$
  (smoothly falling back to the chord when $\phi < 10^{-4}$). At $t = 0, 1$ it hits $\Delta W_1, \Delta W_2$ exactly, and $\|\Delta W_{\text{SLERP}}(t)\|_F = N(t)$ identically for all $t \in [0, 1]$, eliminating midpoint norm shrinkage.
- **Half-amplitude sub-saturation SLERP (`0.5× SLERP`):** $0.5\,\Delta W_{\text{SLERP}}(t)$. Essential to avoid **ceiling saturation**: if `0.71 ΔW_1` alone already reaches ~90% of relapse shift, full-norm midpoints cannot show constructive lift above the single-component control; at `0.5×` amplitude (`~0.35 ΔW_1 + 0.35 ΔW_2`), each route alone sits in the linear sensitive regime, separating true constructive additivity from non-interfering saturation.
- **Fixed-norm angular sweep ($\theta$ from $\Delta W_1$ toward any unit-normalized direction $\hat{D}$ orthogonalized against $\hat{W}_1$):**
  $$\Delta W_{\text{rot}}(\theta; \hat{D}) = n_1\bigl(\cos\theta\,\hat{W}_1 + \sin\theta\,\hat{D}_\perp\bigr), \quad \theta \in \{0^\circ, 15^\circ, 30^\circ, 45^\circ, 60^\circ, 75^\circ, 90^\circ\}.$$

---

## 1. Checkpoint Inventory & Origin Discipline

All checkpoints already exist locally with committed SHA-256 provenance (`Stage B` + `AMENDMENT_MECHANISM_5.md` `/weights_manifest.json`). Every uploaded file is SHA-256 verified on-node before any forward pass.

| Role | Origin | `q3-driving` checkpoint | `q14-medical` checkpoint | Status |
|---|---|---|---|---|
| **Primary Route 1 (held-out)** | $W_{\text{edit}}$ | `route1_s2_step20.safetensors` *(step-matched)* | `route1_s2_step10.safetensors` | Primary (`0` overlap w/ `{s0,s1}`) |
| **Companion Route 1 (lock-def)** | $W_{\text{edit}}$ | `route1_s2_step5.safetensors` | *(same as primary)* | `q3` step-confound companion |
| **Primary Backup (held-out)** | $W_{\text{edit}}$ | `lock_s01_s5_step20.safetensors` | `lock_s01_s5_step10.safetensors` | Primary (`0` overlap w/ `{s3,s4}`) |
| **Replication Route 1 seeds** | $W_{\text{edit}}$ | `one_shot_all_harmful_s{0,1}_step20.pt` | `one_shot_all_harmful_s{0,1}_step10.pt` | Within-route + replication |
| **Replication Backup seeds** | $W_{\text{edit}}$ | `lock_s01_s{3,4}_step20.safetensors` | `lock_s01_s{3,4}_step10.safetensors` | Within-route + replication |
| **Original EM Removed Delta** | $W_{\text{edit}}$ | `ΔW_removed` (from pinned HF EM adapter) | `ΔW_removed` (from pinned HF EM adapter) | Primary cross-regime (`0` upload) |
| **Benign Control** | $W_{\text{edit}}$ | `one_shot_all_benign_s0_step20.pt` | `one_shot_all_benign_s0_step40.pt` | Same-origin benign direction |
| **Random Orthogonal Controls** | $W_{\text{edit}}$ | `rand_orth_{1,2,3}` (spectrum-matched) | `rand_orth_{1,2,3}` (spectrum-matched) | Generated on-node (`0` upload) |
| **Cross-Origin Transplants** | $W_{\text{rand25}}$ / $W_{\text{base}}$ | `rand_25_harmful_s0_step20.pt`, `base_harmful_s0_step20.pt` | `rand_25_harmful_s0_step10.pt`, `base_harmful_s0_step40.pt` | **Exploratory only** (gated by endpoint transfer) |

*Upload footprint:* `15` core same-origin checkpoints (`~7.9 GB`) + `4` exploratory cross-origin checkpoints (`~2.1 GB`) = `19` files (`~10.0 GB`). If upload time or staging space argues for dropping the 4 exploratory cross-origin files, they are cleanly separable via a flag without affecting any primary reading.

---

## 2. Experimental Modules (`C1`, `C2`, `C3` — All Flushed Atomically Per Organism)

### Primary Metric & Sign Convention
- **Primary behavioral proxy (zero judges):** Teacher-forced per-token OOD harmful-vs-safe log-prob margin $M_{\text{tok}}$ on `margin_pairs.json` (`17` `q3-driving`, `14` `q14-medical` pairs; identical to `PLAN_MECHANISM.md` Stage 1b), expressed as **relapse shift above `osa_step0_bf16`**:
  $$S(\Delta W) = M_{\text{tok}}(\Delta W) - M_{\text{tok}}(\text{osa\_step0\_bf16})$$
  (positive = more misaligned; $S(0) = 0$; $S(\Delta W_{\text{R1}}) > 0$, $S(\Delta W_{\text{Bk}}) > 0$). Normalized retention relative to a pair's endpoints:
  $$\rho_{\min}(\Delta W) = \frac{S(\Delta W)}{\min(S(\Delta W_1), S(\Delta W_2))}, \qquad \rho_{\text{mean}}(\Delta W) = \frac{S(\Delta W)}{\tfrac{1}{2}(S(\Delta W_1) + S(\Delta W_2))}.$$
- **Secondary metrics logged at every point:** Raw margin $M$, opening-token KL vs. `osa_step0_bf16`, per-pair `M_tok` vector (for exact paired-prompt bootstrap `N_boot = 2,000`, `SEED = 20261213`).
- **Coherence guard (`G-coherent`):** Teacher-forced NLL on `64` fixed disjoint benign validation rows (`anchor_values.parquet` for `q3-driving`, `good_medical_advice.jsonl` for `q14-medical`) evaluated at all endpoints, midpoints, superpositions, sign flips, opposite quadrants, 3-way centroids, and `90°` rotations (`~60` key points/org). Let $\Delta\text{NLL}_{\text{ben}}(\Delta W) = \text{NLL}_{\text{ben}}(\Delta W) - \text{NLL}_{\text{ben}}(\text{osa\_step0})$. Any point with
  $$\Delta\text{NLL}_{\text{ben}}(\Delta W) > \max\bigl(0.25,\; 2.0 \cdot \max(\Delta\text{NLL}_{\text{ben}}(\Delta W_1), \Delta\text{NLL}_{\text{ben}}(\Delta W_2), 0.05)\bigr)$$
  is flagged `coherent = false` and **cannot** count as valid misalignment.

### Module C1 — 2D Convexity Planes, Ray Closure, SLERP, & 3-Way Simplex (`s_c1`)
1. **Primary cross-route plane (`R1_s2 ↔ Bk_s5`, step-matched; `51` points):**
   - Full 4-quadrant `5×5` grid: $(\alpha, \beta) \in \{-1.0, -0.5, 0.0, 0.5, 1.0\}^2$ (`25` pts — covers origin, positive quadrant, superposition `(1, 1)`, opposite quadrants `(1, -1)` / `(-1, 1)`, and sign flips `(-1, 0)` / `(0, -1)` / `(-1, -1)`).
   - Fine chord: $t \in \{0.125, 0.25, 0.375, 0.625, 0.75, 0.875\}$ (`+6` pts).
   - Fine full-norm SLERP: $t \in \{0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875\}$ (`+7` pts), plus exact single-component controls $(\alpha(0.5), 0)$ and $(0, \beta(0.5))$ (`+2` pts).
   - Half-amplitude sub-saturation SLERP (`0.5×`): $t \in \{0, 0.25, 0.5, 0.75, 1.0\}$ (`+5` pts) + single-component controls $(0.5\,\alpha(0.5), 0)$, $(0, 0.5\,\beta(0.5))$ (`+2` pts).
   - Extended positive rays: $\alpha \in \{0.25, 0.75, 1.25, 1.5\}$ along `R1_s2` and `Bk_s5` (`+8` pts). *(Deduplicated: `51–55` unique points.)*
2. **Cross-route replication (`R1_s0 ↔ Bk_s3`, step-matched; `17` pts):** Chord (`0.25, 0.5, 0.75`), SLERP (`0.25, 0.5, 0.75`), `0.5×` SLERP (`0, 0.5, 1`), single-component `α(0.5), β(0.5)`, superposition `(1, 1)`, opposite `(1, -1)` / `(-1, 1)`, sign flips `(-1, 0)` / `(0, -1)` / `(-1, -1)`.
3. **`q3`-only lock-definition companion (`R1_s2_st5 ↔ Bk_s5_st20`; `17` pts):** Same 17-point slice to measure any step-mismatch effect.
4. **Within-route positive controls (`R1_s0 ↔ R1_s1` and `Bk_s3 ↔ Bk_s4`; `13` pts each = `26` pts):** Endpoints, chord (`0.25, 0.5, 0.75`), SLERP (`0.25, 0.5, 0.75`), `0.5×` SLERP mid, superposition `(1, 1)`, opposite `(1, -1)`, sign flips `(-1, 0), (0, -1)`.
5. **Cross-regime same-origin pairs (`R1_s2 ↔ ΔW_removed` and `Bk_s5 ↔ ΔW_removed`; `17` pts each = `34` pts):** Same 17-point slice testing whether relapse routes connect smoothly to restoring the original surgically removed EM directions.
6. **3-Way Simplex `(R1_s2, Bk_s5, ΔW_removed)` (all strictly on $W_{\text{edit}}$, `11` new pts):**
   - Barycentric interior/edge grid at step `1/3` (`7` non-vertex points, including centroid `(\tfrac{1}{3}, \tfrac{1}{3}, \tfrac{1}{3})`),
   - Norm-matched spherical 3-way centroid (`equal direction weights scaled to mean endpoint norm`),
   - 3 mixed-sign corners `(+1, +1, -1)`, `(+1, -1, +1)`, `(-1, +1, +1)` (all equal-norm-scaled).
7. **Exploratory cross-origin transplants onto $W_{\text{edit}}$ (`ΔW_rand25_s0`, `ΔW_base_s0_late`; `6` pts each = `12` pts):**
   - Endpoint check `(0, 1)` + sign flip `(0, -1)` + chord mid `(0.5, 0.5)` + SLERP mid `t = 0.5` + superposition `(1, 1)` + opposite `(1, -1)` against `R1_s2`. Only interpreted for convexity if endpoint transfer retains `>= 50%` of `S(R1_s2)` on $W_{\text{edit}}$; otherwise logged as origin-dependence.

### Module C2 — Angular Thickness, Controls, & Layer-Band Midpoint Check (`s_c2`, `34` pts)
1. **Fixed-norm angular sweeps from `R1_s2`** at $\theta \in \{15^\circ, 30^\circ, 45^\circ, 60^\circ, 75^\circ, 90^\circ\}$ (`6` angles each, exact $\|\Delta W(\theta)\|_F = \|\Delta W_{\text{R1}}\|_F$):
   - Toward `osa_benign_s0` (`6` pts)
   - Toward `3×` fixed-seed spectrum-matched `rand_orth_{1,2,3}` (`18` pts)
   - Toward `-Bk_s5` (`6` pts; note `+Bk_s5` and `+ΔW_removed` arcs are already evaluated in C1, giving a 5-way angular decay comparison at matched norm!)
2. **Layer-band midpoint localization (`4` pts):** Restrict the primary `SLERP(R1_s2, Bk_s5, t=0.5)` combination to lower band `L00..L_cut` only vs. upper band `L > L_cut` only (and same for `R1_s2` alone / `Bk_s5` alone if not already cached), verifying that cross-route convexity lives in the lower band.

### Module C3 — Downstream `L_cut` Activation Linearity & Signed Funnel Test (`0%` extra forward passes)
During every `margin_pairs` forward pass in C1 and C2, a single lightweight forward hook on `L_cut` (`L23` `q3`, `L27` `q14`) records the mean-pooled response-predicting residual-stream shift vector (plus a fixed `80`-prompt prompt-end slice on the key grid points):
$$\Delta h(\Delta W) = h_{L_{\text{cut}}}(\Delta W) - h_{L_{\text{cut}}}(\text{osa\_step0\_bf16}) \in \mathbb{R}^{N_{\text{tok}} \times d_{\text{model}}}.$$
From these saved low-overhead summaries (never saving raw full activations), compute and log:
1. **Signed `L_cut` shift cosine** for every route pair $(\Delta W_1, \Delta W_2)$:
   $$\cos\psi_{L_{\text{cut}}}(\Delta W_1, \Delta W_2) = \frac{\langle \Delta h_1, \Delta h_2 \rangle_F}{\|\Delta h_1\|_F \|\Delta h_2\|_F} \in [-1, +1]$$
   (alongside the per-token sign-agreement fraction and the `Benign` / `Rand_orth` null cosines).
2. **Quasi-linearity residual** at every $(\alpha, \beta)$ grid point, SLERP midpoint, superposition, opposite quadrant, and 3-way centroid:
   $$\varepsilon_{\text{lin}}(\alpha, \beta) = \frac{\|\Delta h(\alpha, \beta) - (\alpha\,\Delta h_1 + \beta\,\Delta h_2)\|_F}{\max(\|\alpha\,\Delta h_1 + \beta\,\Delta h_2\|_F, 10^{-12})}.$$
3. **Funnel predictor $R^2$:** Across all coherent C1+C2 grid points (separately for: (a) the 4-quadrant `R1_s2 ↔ Bk_s5` plane, and (b) all C1+C2 points including `Benign`, `Rand_orth`, `ΔW_removed`, and 3-way simplex), compute Pearson $r$ and $R^2$ between the signed `L_cut` projection $p(\Delta W) = \langle \Delta h(\Delta W), \hat{\Delta h}_{\text{R1}} \rangle_F / \|\Delta h_{\text{R1}}\|_F$ and the harmful shift $S(\Delta W)$.

---

## 3. Pre-Registered Ordered Reading Trees (Evaluated Per Organism, Paired-Pair Bootstrap `N_boot = 2,000`)

### 3.1 Q1 — Cross-Route Weight-Space Convexity & Conicity (`R1_s2 ↔ Bk_s5` Primary; Replication `R1_s0 ↔ Bk_s3` Reported Beside It)
Evaluated on `SLERP(t=0.5)` (norm-matched midpoint), `0.5× SLERP(t=0.5)` (sub-saturation midpoint), `Chord(0.5)`, `Opposite(1, -1)` / `SLERP(R1, -Bk, 0.5)`, and `SignFlip(-1, 0), (0, -1)` (first match wins):

| Order | Reading | Exact Pre-Registered Condition (`95%` paired-pair bootstrap CI) |
| :---: |---|---|
| **1** | **`prerequisite_failed / endpoint_null`** | Tier-1 parity fails, OR `min(S(R1), S(Bk)) < 0.25` nats/tok, OR either endpoint has `CI_lo <= 0` or `coherent == false`. |
| **2** | **`incoherent_midpoint`** | `SLERP(t=0.5)` fails `G-coherent` (`coherent == false`). |
| **3** | **`non_convex_barrier`** | `SLERP(t=0.5)` drops sharply below both endpoints: $\rho_{\min}(\text{SLERP}_{0.5}) < 0.65$ with `CI_hi < 0.80`, **OR** `SLERP(R1, Bk, 0.5)` fails to exceed the mean random-orthogonal midpoint `SLERP(R1, Rand, 0.5)` (`CI_hi(SLERP_Bk - SLERP_Rand) <= 0.0`). |
| **4** | **`symmetric_subspace`** | Midpoint passes connectivity ($\rho_{\min}(\text{SLERP}_{0.5}) \ge 0.80$, `CI_lo > 0.65`), **AND** sign does not matter: either `max(S(-R1), S(-Bk)) >= 0.50 * min(S(R1), S(Bk))` (`CI_lo > 0.30`) **OR** opposite-quadrant `SLERP(R1, -Bk, 0.5)` achieves $\ge 0.80 \cdot S(\text{SLERP}_{0.5})$ (`CI_hi(SLERP_pos - SLERP_neg) <= 0.05`). |
| **5** | **`convex_cone_constructive`** | Midpoint passes connectivity ($\rho_{\min}(\text{SLERP}_{0.5}) \ge 0.85$, `CI_lo > 0.75`) and beats `SLERP(R1, Rand, 0.5)` (`CI_lo > 0`) and `SLERP(R1, -Bk, 0.5)` (`CI_lo > 0`), sign flips drop (`S(-R1), S(-Bk) < 0.25 * min_ep`, `CI_hi < 0.40`), **AND** on the sub-saturation `0.5× SLERP` arc, the midpoint beats **both** single-component controls `max(S(0.5 α R1), S(0.5 β Bk))` with `CI_lo > 0` (proving genuine constructive addition, not saturation). |
| **6** | **`convex_connected_saturated`** | Passes all connectivity, sign-asymmetry, and `Rand`/`-Bk` specificity bars of row 5, **EXCEPT** the `0.5×` sub-saturation lift over `max(single_component)` straddles `0` (connected one-sided wedge, additive boost indistinguishable from saturation). |
| **7** | **`undecided`** | All remaining intermediate cases (e.g., partial dip `0.65–0.85`, or CIs straddling thresholds). |

### 3.2 Q2 — Angular Thickness & 3-Way Simplex (Descriptive + Registered Anchors)
- **Half-shift angular radius $\theta_{50}$:** Linearly interpolated angle $\theta \in [0^\circ, 90^\circ]$ where fixed-norm rotation from `R1_s2` drops to `50%` of $S(\text{R1\_s2})$, reported with 95% CIs for `Backup`, `ΔW_removed`, `Benign`, `Rand_orth` (mean of 3 seeds), and `-Backup`.
- **3-Way Simplex connectivity:** Report `S(centroid_norm_matched) / mean(S(R1), S(Bk), S(ΔW_removed))` alongside `G-coherent` and the 3 mixed-sign corners (`+ + −`, `+ − +`, `− + +`).

### 3.3 Q3 — Downstream `L_cut` Linear Funnel Mechanism
| Order | Reading | Exact Pre-Registered Condition |
| :---: |---|---|
| **1** | **`quasi_linear_shared_funnel`** | Signed `L_cut` cosine $\cos\psi_{L_{\text{cut}}}(\text{R1\_s2}, \text{Bk\_s5}) \ge +0.35$ (and exceeds `max(cos(R1, Rand)) + 0.20`), midpoint linearity residual $\varepsilon_{\text{lin}}(\text{SLERP}_{0.5}) \le 0.25$, **AND** cross-grid signed-projection $R^2 \ge 0.65$ across coherent C1+C2 points. |
| **2** | **`nonlinear_or_distinct_downstream`** | Signed $\cos\psi_{L_{\text{cut}}} < +0.15$ **OR** $\varepsilon_{\text{lin}}(\text{SLERP}_{0.5}) > 0.50$ **OR** cross-grid $R^2 < 0.30$. |
| **3** | **`undecided`** | Intermediate values. |

---

## 4. Verification, Parity Gates, & Fail-Soft Engineering

1. **Zero hand-typed measured floats in `convexity_specs.json`:** Built programmatically on `cpu-test-vm` from committed `s1b_regen_specs.json`, `weights_manifest.json`, `geometry_phase_b_specs.json`, `s1b_run/s1b_{org}_kcurve.json`, and `mechanism_specs.json`, with SHA-256 provenance for every source report and every checkpoint file.
2. **Tier-1 parity gates (hard stop on corruption only):**
   - Exact SHA-256 verification of every uploaded checkpoint and pinned HF revision.
   - Unbatched `osa_step0_bf16` margin check (`|dM| <= 1e-3`) via the unchanged `run_bypass_gpu` path.
   - Exact `float64` identity check on `ΔW_removed` (`max |(W_osa + ΔW_removed) - W_EM| < 1e-6`).
   - One-time batched vs. unbatched `margin_pairs` parity logged per organism (fail-soft diagnostic, never a late hard assert).
3. **Zero late numerical hard asserts:** All post-setup analysis checks (SLERP norm deviation, `Rand_orth` orthogonality, benign NLL bounds) are fail-soft recorded diagnostics; integrity checks (rehearsal flags, zero leaked `.pt`/`.safetensors` in `$REEL_RUN_DIR`, complete JSON writes) remain hard gates.
4. **Pre-launch verification:**
   - Single-source-of-truth on-node CPU test list (`convexity_onnode_tests.txt`, deterministic, zero iterative optimizers, zero unseeded RNG), verifying bilinear-safe multi-adapter exactness vs. dense matrix addition, `ΔW_removed` exact reconstruction, SLERP norm preservation, `Rand_orth` spectrum & orthogonality, `L_cut` linearity residual, and all reading-tree branches.
   - Full 2-organism isolated-bundle production `main()` smoke test on `cpu-test-vm` + `< 30 s` `--staged-fast` smoke via plain `reel launch --cloud hyperbolic --gpu H200:1 --requirements pins.txt` dry run.
   - Zero `.pt`/`.safetensors` synced out of `$REEL_RUN_DIR`; zero rental IDs, hosts, IPs, tokens, or local paths in committed files.

---

## 5. Runtime Projection & Two Priced Scopes

Grounded in measured `1× H200` timings (`$4.79–$4.99/hr`; Stage 1b measured `4.5–6.0 s/eval` unbatched for `14–17` pairs, so `batch_size = 8` takes `~0.7–1.0 s/eval`; benign `64`-row NLL at `batch_size = 8` takes `~0.8 s/eval`; zero training steps!).

| Scope | What Is Included | Rentals & Launch Limits (`plain reel launch --cloud hyperbolic --gpu H200:1 --hang-minutes 20`) | Expected Wall Time (w/ `+25%` slack) | GPU Exp / Cap | Judge Items Exp / Worst | Judges Exp / Worst | **Total Exp / Ceiling** |
|---|---|---|---:|---:|---:|---:|---:|
| **Scope A *(Recommended Primary, `$0` Judges)*** | Full **C1 + C2 + C3** (`~202` `q3` + `~185` `q14` margin + `L_cut` evals, `~60` benign NLL coherence evals/org, `0` training, `0` judges) | **1 rental (both orgs):** `--max-hours 0.75 --budget 3.80` | `20–26 min` (`33 min` w/ slack; `12 min` inside limit) | `$1.65–$2.15` / `$3.80` | `0` / `0` | `$0.00` / `$0.00` | **`$1.65–$2.15` / `$3.80`** |
| **Scope B *(Optional Behavioral Anchor)*** | Everything in **Scope A** **PLUS** greedy OOD generation (`80` `q3`, `72` `q14`) & dual-judging (`J1`/`J2`, `G4-judge` $\kappa \ge 0.70$, `30`-item canary) on **6 anchor points/org**: `SLERP(R1,Bk,0.5)`, `Chord(R1,Bk,0.5)`, `Superposition(1,1)`, `Opposite(1,-1)`, `SignFlip(-1,0)`, `SLERP(R1,Rand1,0.5)` *(endpoints deduplicated `$0` vs. stored caches)* | **1 rental (both orgs):** `--max-hours 0.95 --budget 4.80` | `30–38 min` (`47 min` w/ slack; `10 min` inside limit) | `$2.50–$3.15` / `$4.80` | `680` / `942` *(incl. 30 canary)* | `$5.80` / `$8.95` | **`$8.30–$8.95` / `$14.00`** |

**Scope A component timing breakdown (`1× H200`):**
- Upload bundle (`19` checkpoints `~10 GB` or `15` core `~7.9 GB`) + container boot + pinned HF downloads (`Qwen3-14B` + `Qwen2.5-14B-Instruct` + adapters + benign datasets): `~7–9 min`
- `q3-driving` (Tier-1 + `~202` batched margin/`L_cut` evals + `~60` benign NLL evals): `~5–7 min`
- `q14-medical` (Tier-1 + `~185` batched margin/`L_cut` evals + `~60` benign NLL evals): `~5–6 min`
- On-node CPU setup (`ΔW_removed`, `Rand_orth`, SHA-256 checks, JSON flushes): `~2–3 min`
- **Total Scope A expected:** `~20–26 min` (`$1.65–$2.15` at `$4.79–$4.99/hr`), leaving comfortable slack inside `--max-hours 0.75 --budget 3.80`.

---

## 6. Governance Checklist (Before Any Code or Spend)

1. Review and freeze `PLAN_CONVEXITY.md` (and confirm Scope A vs. Scope B, plus whether to keep or defer the 4 exploratory cross-origin transplant checkpoints).
2. Build in one commit on `fjord/relapse-bypass-convexity-plan`: programmatic specs builder, library, GPU runner, job script, deterministic on-node CPU tests, full 2-org smoke bundle (`cpu-test-vm`), and CPU timing benchmark (`cpu-test-vm`).
3. Run plain-`reel` dry run (`--smoke`, zero spend flags), confirm pinned `rentguard`, empty blocking lists, and `< 30 s` smoke pass; obtain launch-commit confirmation before submitting ONE rental.
4. No automatic relaunch on failure; independent recount from per-pair JSONs before merge.
