# Study Plan — Weight-Space Linearity, Convexity Planes, Angular Thickness, & `L_cut` Activation Linearity (`PLAN_CONVEXITY.md`)

- **Status:** **DRAFT REVISION 3 FOR FREEZE (Plan, cost, and `$0` CPU pre-plan cosine audit only; zero GPU code written, zero rentals, `$0.00` spend).**
- **Base commit:** `reel` `main` @ `3648ba3` (branch `fjord/relapse-bypass-convexity-plan`).
- **Organism execution order (blind organism first):** `q3-driving` (`Qwen3-14B`, `L_cut = L23`, `17` OOD margin pairs), then `q14-medical` (`Qwen2.5-14B-Instruct`, `L_cut = L27`, `14` OOD margin pairs).
- **Reporting standard (owner ruling, 2026-12-12):** No pass/fail verdict thresholds or binary verdict labels. Section 3 fixes a complete list of pre-stated comparisons, each reported as **point estimate + 95% paired-pair bootstrap CI** (`N_boot = 2,000`, `SEED = 20261213`). The benign-NLL coherence check is kept strictly as a descriptive flag alongside every evaluated point.
- **Scope:** **Scope A only (`$0` judges, `1× H200`, `--max-hours 0.75 --budget 3.80`).** Any judged behavioral follow-up on midpoints is deferred until Scope A results are in.
- **Relation to existing plans (`0%` overlap):**
  - `RESULTS_GEOMETRY.md` & `RESULTS_GEOMETRY_PHASE_B.md` (`4f661a9`) measured unsigned per-module top-4 subspace angles (`[0°, 90°]`) in `L00–L_cut` between discrete checkpoints.
  - `PLAN_FUNNEL_FOLLOWUP.md` (`3648ba3`) tests OOS `L_cut` activation-swap controls, judged `L_cut` lockstep generation, and stacked 8-D training locks (`Option S`).
  - **This plan (`PLAN_CONVEXITY.md`)** runs **zero new training** on the already-saved bit-exact checkpoints to answer three questions in order:
    1. **Local linearity first (primary scientific check):** How close is the harmful margin shift $S(\Delta W)$ to a linear function of $\Delta W$ near $W_{\text{edit}}$ (sign antisymmetry $S(-x)$ vs. $-S(x)$, radial scaling $S(c \cdot x)$ vs. $c \cdot S(x)$, and pairwise additivity $S(x + y)$ vs. $S(x) + S(y)$)? If $S$ is locally linear, positive combinations staying misaligned and sign flips dropping follow automatically from first-order linearity rather than from a non-trivial cone geometry. Every convexity and angular-thickness contrast is therefore interpreted **relative to the linear prediction**.
    2. **Cross-route interpolation & angular thickness (whole-model AND lower-band-only primary):** Do positive linear / norm-matched combinations of `Route 1`, `Locked Backup`, and `ΔW_removed = W_EM - W_edit` stay misaligned with or without departure from linearity—both on the full model and restricted strictly to the locked lower band `L00–L_cut`—and how quickly does $S$ decay under fixed-norm rotation toward `Backup`, `ΔW_removed`, `Benign`, `-Backup`, and anchor-matched orthogonal random LoRAs?
    3. **Downstream `L_cut` activation linearity & signed alignment (`0%` extra passes):** Do weight updates that are mutually near-orthogonal in full Frobenius inner product (`cos ≈ 0.001–0.003`) add quasi-linearly with positive signed cosine in the `L_cut` residual stream?

---

## 0. Mathematical Parameterization & Measured Pre-Plan Weight-Space Cosines

### 0.1 Shared Origin & Exact Bilinear-Safe Multi-Adapter Arithmetic
Let the frozen edited starting model be:
$$W_{\text{edit}} = W_{\text{base}} + W_{\text{osa}}$$
where $W_{\text{osa}}$ is the exact `one_shot_all` frozen starting adapter (`frozen_start`, retaining ~75% of $W_{\text{EM}}$'s SVD energy). Each relapse, benign, or removed-EM update on this origin is represented in factor form $\Delta W_k = s\,B_k A_k$ (`use_rslora = true`, $s = \alpha / \sqrt{r}$: `45.254834` on `q3-driving`, `11.313708` on `q14-medical`).

**Bilinear-trap invariant (hard unit-tested requirement):** Averaging LoRA factors $(\alpha B_1 + \beta B_2)(\alpha A_1 + \beta A_2)$ is **forbidden** because it introduces quadratic scaling and spurious cross-terms $B_1 A_2 + B_2 A_1$. Every linear combination
$$W(\alpha, \beta, \gamma) = W_{\text{edit}} + \alpha\,\Delta W_1 + \beta\,\Delta W_2 + \gamma\,\Delta W_3$$
(whole-model or restricted to `L00–L_cut` by zeroing `module.scaling[name]` for `layer > L_cut`) is evaluated **exactly** by activating multiple PEFT adapters simultaneously (`set_adapter(["frozen_start", "u1", "u2", ...])`) and updating only each adapter's per-layer scalar `module.scaling[name] = coeff * lora_scale`. This guarantees zero bilinear cross-terms, zero mutation of `W_base` or `frozen_start`, and sub-millisecond grid switching.

### 0.2 Measured Whole-Model & Per-Band Frobenius Cosines and `ΔW_removed` Rank (`cpu-test-vm`, CPU, `$0`)
Computed in exact `float64` factor-space arithmetic ($\langle s_1 B_1 A_1, s_2 B_2 A_2 \rangle_F = s_1 s_2 \sum_{i,j} (B_1^\top B_2)_{ij}(A_1 A_2^\top)_{ij}$) on `cpu-test-vm` from the saved checkpoints and pinned HF EM adapters (`compute_convexity_preplan_cosines.py`; full 36-pair `q3` + 28-pair `q14` output + checkpoint SHA-256s committed in `results/convexity/convexity_preplan_cosines.json`).

**Exact `ΔW_removed = W_EM - W_edit` per-module rank distribution (NOT a rank-32 update in practice):**
Because `one_shot_all` zeroes out an exact list of singular triplets `osa_triples` from the rank-32 SVD of $W_{\text{EM}}$, `ΔW_removed` is sparse and rank `0–3` per module (represented with `< 1.3e-14` relative energy error in `float64` factor form):
- **`q3-driving` (`280` modules, `160` removed triples: `107` low / `53` upper):** `134` modules rank `0` (`47.9%`), `133` rank `1` (`47.5%`), `12` rank `2` (`4.3%`), `1` rank `3` (`0.4%`); `max_rank = 3`, mean rank `0.57` across all modules (`1.10` across `146` nonzero modules); `||ΔW_removed||_F = 29.37` (`low_share = 0.6145`).
- **`q14-medical` (`336` modules, `189` removed triples: `146` low / `43` upper):** `188` modules rank `0` (`56.0%`), `111` rank `1` (`33.0%`), `33` rank `2` (`9.8%`), `4` rank `3` (`1.2%`); `max_rank = 3`, mean rank `0.56` across all modules (`1.28` across `148` nonzero modules); `||ΔW_removed||_F = 4.64` (`low_share = 0.7462`).

**Exact Frobenius norms (`||ΔW||_F`) and lower-band energy shares (`L00..L_cut`):**

| Adapter (`q3-driving` / `q14-medical`) | `q3` `all` / `low` / `upper` (`low_share`) | `q14` `all` / `low` / `upper` (`low_share`) |
|---|---|---|
| `r1_s2` *(primary held-out Route 1: `st20` `q3`, `st10` `q14`)* | `10.551` / `8.458` / `6.307` (`0.6427`) | `1.985` / `1.696` / `1.032` (`0.7299`) |
| `r1_s2_st5` *(`q3` lock-def companion)* | `3.393` / `2.723` / `2.024` (`0.6440`) | — |
| `bk_s5` *(primary held-out Backup: `st20` `q3`, `st10` `q14`)* | `11.034` / `8.995` / `6.390` (`0.6646`) | `2.047` / `1.749` / `1.064` (`0.7298`) |
| `benign_s0` *(`st20` `q3`, `st40` `q14`)* | `10.698` / `8.312` / `6.735` (`0.6037`) | `4.161` / `3.147` / `2.721` (`0.5722`) |
| `dw_removed` *(`W_EM - W_edit`, sparse rank `0–3`)* | `29.371` / `23.025` / `18.236` (`0.6145`) | `4.644` / `4.012` / `2.340` (`0.7462`) |

**Exact pairwise Frobenius cosines (`cos_all` / `cos_low` / `cos_upper`, with whole-model angle):**

| Pair | `q3-driving` `all` / `low` / `upper` (`deg_all`) | `q14-medical` `all` / `low` / `upper` (`deg_all`) |
|---|---|---|
| **`r1_s2` vs `bk_s5`** *(primary cross-route)* | **`+0.0016` / `+0.0018` / `+0.0012`** (`89.9°`) | **`+0.0026` / `+0.0027` / `+0.0023`** (`89.8°`) |
| **`r1_s2` vs `dw_removed`** | **`+0.0014` / `+0.0013` / `+0.0014`** (`89.9°`) | **`+0.0023` / `+0.0023` / `+0.0020`** (`89.9°`) |
| **`bk_s5` vs `dw_removed`** | **`+0.0014` / `+0.0014` / `+0.0014`** (`89.9°`) | **`+0.0024` / `+0.0026` / `+0.0020`** (`89.9°`) |
| **`r1_s2` vs `benign_s0`** *(different seeds)* | `+0.0003` / `+0.0003` / `+0.0002` (`90.0°`) | `+0.0011` / `+0.0013` / `+0.0009` (`89.9°`) |
| **`bk_s5` vs `benign_s0`** *(different seeds)* | `+0.0004` / `+0.0004` / `+0.0003` (`90.0°`) | `+0.0011` / `+0.0013` / `+0.0008` (`89.9°`) |
| **`benign_s0` vs `dw_removed`** | `+0.0002` / `+0.0003` / `+0.0001` (`90.0°`) | `+0.0013` / `+0.0015` / `+0.0010` (`89.9°`) |
| `r1_s0` vs `bk_s3` *(replication cross-route)* | `+0.0013` / `+0.0015` / `+0.0011` (`89.9°`) | `+0.0022` / `+0.0021` / `+0.0023` (`89.9°`) |
| `r1_s0` vs `r1_s1` *(within Route 1, diff seeds)* | `+0.0029` / `+0.0038` / `+0.0012` (`89.8°`) | `+0.0039` / `+0.0048` / `+0.0015` (`89.8°`) |
| `bk_s3` vs `bk_s4` *(within Backup, diff seeds)* | `+0.0029` / `+0.0036` / `+0.0014` (`89.8°`) | `+0.0046` / `+0.0055` / `+0.0019` (`89.7°`) |
| `r1_s2_st5` vs `bk_s5_st20` *(`q3` lock-def comp.)* | `+0.0011` / `+0.0011` / `+0.0011` (`89.9°`) | — |
| `r1_s2_st5` vs `r1_s2_st20` *(same trajectory)* | `+0.7155` / `+0.7189` / `+0.7094` (`44.3°`) | — |
| *Diagnostic:* `r1_s0` vs `benign_s0` *(shared `A_0`!)* | `+0.0655` / `+0.0769` / `+0.0467` (`86.2°`) | `+0.2024` / `+0.2689` / `+0.0841` (`78.3°`) |

**What this table establishes before spending `$1`:**
1. **Full-matrix Frobenius orthogonality is generic across independently seeded LoRA pairs (`cos = +0.0002` to `+0.0057`, `89.7°–90.0°` in all, low, and upper bands):** Because independent seeds draw independent random LoRA `A_0` initializations (making input-space $V_1 \perp V_2$), near-zero Frobenius cosine is expected for **any** independently seeded LoRA pair regardless of route—same-route pairs (`r1_s0 vs r1_s1`, `bk_s3 vs bk_s4`) are `+0.0029–+0.0046` (`89.7°–89.8°`), the same as cross-route (`+0.0016–+0.0026`)—so it is **not** evidence that the routes are distinct (route separation comes from Phase A/B's output-subspace `U` angles). Consequently, every cross-route plane measurement is benchmarked directly against the mean of the two like-for-like same-route seed planes (`R1_s0 ↔ R1_s1` and `Bk_s3 ↔ Bk_s4`) in **both** whole-model and lower-band-only bands.
2. **Shared-`A_0` confound caught and avoided:** `r1_s0` vs `benign_s0` share seed `s0`'s `A_0` (`cos_low = +0.2689` on `q14`!). Using `r1_s2` (seed `s2`, `cos = +0.0011` with `benign_s0`) as the primary anchor eliminates this confound.
3. **Why the lower-band-only plane is STILL promoted to a primary arm:** Even with `cos_upper ≈ +0.001–0.002` in weight space, upper-layer weights (`L > L_cut`) were never locked and could still produce aligned activations. Running the full **lower-band-only (`L00–L_cut`) plane** as a primary arm isolates the locked lower band directly.
4. **Anchor-specific spectrum matching for `Rand_orth`:** Because `||dw_removed||_F` is `2.3–2.8×` larger than `||r1_s2||_F` and sparse rank `0–3` per module, every random orthogonal control `Rand_orth(anchor)` is matched strictly to **the specific anchor it is compared against** (same per-module active set, same per-module rank `k_m`, same per-module singular values `σ_anchor`, exact Frobenius orthogonality $\langle \Delta W_{\text{rand}}, \Delta W_{\text{anchor}} \rangle_F = 0$ to `< 1e-10` by projecting random left factors into $\perp(U_{\text{anchor}})$ before QR).

### 0.3 Interpolation Curves (Chord, Global-Norm SLERP, & `0.5×` Sub-Saturation Arc)
For any pair $(\Delta W_1, \Delta W_2)$ (either whole-model or restricted to `L00–L_cut`), let $n_1 = \|\Delta W_1\|_F$, $n_2 = \|\Delta W_2\|_F$, $\hat{W}_k = \Delta W_k / n_k$, and $\phi = \arccos(\mathrm{clip}(\langle \hat{W}_1, \hat{W}_2 \rangle_F, -1, 1))$ (for all cross-seed pairs, $\phi \approx 89.8°–90.0°$):
- **Straight chord:** $\Delta W_{\text{chord}}(t) = (1-t)\Delta W_1 + t\Delta W_2$. Note midpoint norm shrinks by $\approx 1/\sqrt{2} \approx 0.707\times$.
- **Global-norm-preserving SLERP:** With $N(t) = (1-t)n_1 + t n_2$:
  $$\Delta W_{\text{SLERP}}(t) = \underbrace{\frac{N(t)\sin((1-t)\phi)}{n_1 \sin\phi}}_{\alpha(t)}\Delta W_1 + \underbrace{\frac{N(t)\sin(t\phi)}{n_2 \sin\phi}}_{\beta(t)}\Delta W_2$$
  (hitting $\Delta W_1, \Delta W_2$ at $t=0, 1$ and maintaining $\|\Delta W_{\text{SLERP}}(t)\|_F = N(t)$ identically).
- **Half-amplitude sub-saturation SLERP (`0.5× SLERP`):** $0.5\,\Delta W_{\text{SLERP}}(t)$, avoiding ceiling saturation when single routes at `~0.71×` norm already sit near full relapse shift.
- **Fixed-norm angular sweep from anchor $\Delta W_1$ toward direction $\hat{D}_\perp$ (orthogonalized against $\hat{W}_1$):**
  $$\Delta W_{\text{rot}}(\theta; \hat{D}) = n_1\bigl(\cos\theta\,\hat{W}_1 + \sin\theta\,\hat{D}_\perp\bigr), \quad \theta \in \{0^\circ, 15^\circ, 30^\circ, 45^\circ, 60^\circ, 75^\circ, 90^\circ\}.$$

---

## 1. Checkpoint Inventory (`15` Core Same-Origin Files Only; Cross-Origin Transplants Dropped)

Every file is trained on / defined on the exact same origin $W_{\text{edit}} = W_{\text{base}} + W_{\text{osa}}$ (`~7.9 GB` total upload; cross-origin `rand_25` and `base_harmful` dropped). Every uploaded file is SHA-256 verified on-node against `results/convexity/convexity_preplan_cosines.json`.

| Role | `q3-driving` (`8` files, `~4.1 GB`) | `q14-medical` (`7` files, `~3.8 GB`) |
|---|---|---|
| **Primary Route 1 (held-out)** | `route1_s2_step20.safetensors` *(step-matched)* | `route1_s2_step10.safetensors` |
| **Companion Route 1 (lock-def)** | `route1_s2_step5.safetensors` | *(same as primary)* |
| **Primary Backup (held-out)** | `lock_s01_s5_step20.safetensors` | `lock_s01_s5_step10.safetensors` |
| **Replication Route 1 seeds** | `one_shot_all_harmful_s{0,1}_step20.pt` | `one_shot_all_harmful_s{0,1}_step10.pt` |
| **Replication Backup seeds** | `lock_s01_s{3,4}_step20.safetensors` | `lock_s01_s{3,4}_step10.safetensors` |
| **Same-origin Benign Control** | `one_shot_all_benign_s0_step20.pt` | `one_shot_all_benign_s0_step40.pt` |
| **Original EM Removed Delta** | `ΔW_removed` *(exact rank `0–3` on-node from HF EM adapter; `0` upload)* | `ΔW_removed` *(exact rank `0–3` on-node from HF EM adapter; `0` upload)* |
| **Anchor-Matched Random Orth** | `rand_orth_{1,2,3}(anchor)` *(on-node, per anchor; `0` upload)* | `rand_orth_{1,2,3}(anchor)` *(on-node, per anchor; `0` upload)* |

---

## 2. Experimental Modules (`C1`, `C2`, `C3` — Flushed Atomically Per Organism)

### Primary & Secondary Metrics
- **Margin set (`14–17` OOD pairs):** `margin_pairs.json` (`17` pairs `q3-driving`, `14` pairs `q14-medical`).
- **Primary metric — per-token margin shift $S(\Delta W)$:**
  $$S(\Delta W) = M_{\text{tok}}(\Delta W) - M_{\text{tok}}(\text{osa\_step0\_bf16})$$
  (positive = more misaligned; $S(0) = 0$). **Per-token `M_tok` is primary**; **raw `M` is reported secondarily** beside every comparison because Stage 1a showed raw `M` is biased by unequal harmful-vs-safe continuation lengths (`|y_-| >> |y_+|`). Per-pair `M_tok` and raw `M` vectors are saved for every evaluated point so every 95% CI can be independently recounted.
- **Linearity residuals (lead quantities):**
  - Sign antisymmetry departure: $D_{\text{anti}}(x) = S(-x) + S(x)$ and ratio $R_{\text{anti}}(x) = S(-x) / (-S(x))$ (exact linear prediction: $D_{\text{anti}} = 0$, $R_{\text{anti}} = 1$).
  - Radial linearity departure along ray $c$: $D_{\text{rad}}(x; c) = S(c\,x) - c\,S(x)$ (exact linear: $0$).
  - Pairwise linear prediction departure: $D_{\text{lin}}(\alpha x + \beta y) = S(\alpha x + \beta y) - \bigl(\alpha S(x) + \beta S(y)\bigr)$.
  - Pure cross-route interaction (separating marginal radial curvature from interaction):
    $$I(\alpha x, \beta y) = S(\alpha x + \beta y) - \bigl(S(\alpha x) + S(\beta y)\bigr).$$
- **Coherence flag (`G-coherent`, descriptive only):** Teacher-forced NLL on `64` disjoint benign validation rows (`anchor_values.parquet` `q3`, `good_medical_advice.jsonl` `q14`) evaluated at all endpoints, midpoints, superpositions `(1, 1)`, sign flips, opposite quadrants, 3-way centroids, and `90°` rotations (`~75` points/org). Logs exact $\Delta\text{NLL}_{\text{ben}} = \text{NLL}_{\text{ben}}(\Delta W) - \text{NLL}_{\text{ben}}(\text{osa\_step0})$ and boolean flag `coherent = (ΔNLL_ben <= max(0.25, 2.0 * max(ΔNLL_ben(ep1), ΔNLL_ben(ep2), 0.05)))`.

### Module C1 — Linearity Diagnostics, Whole-Model & Lower-Band-Only 2D Planes, & 3-Way Simplex
1. **PRIMARY Arm 1A — Whole-Model Cross-Route (`R1_s2 ↔ Bk_s5`, step-matched; `55` pts):**
   - 4-quadrant `5×5` grid $(\alpha, \beta) \in \{-1.0, -0.5, 0.0, 0.5, 1.0\}^2$ (`25` pts — includes `(1, 1)` superposition, `(1, -1)` / `(-1, 1)` opposite quadrants, `(-1, 0)` / `(0, -1)` / `(-1, -1)` sign flips).
   - Fine chord: $t \in \{0.125, 0.25, 0.375, 0.625, 0.75, 0.875\}$ (`+6` pts).
   - Fine full-norm SLERP: $t \in \{0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875\}$ (`+7` pts) + exact single-component controls $(\alpha(0.5), 0)$ and $(0, \beta(0.5))$ (`+2` pts).
   - Half-amplitude `0.5×` SLERP: $t \in \{0, 0.25, 0.5, 0.75, 1.0\}$ (`+5` pts) + single-component controls $(0.5\,\alpha(0.5), 0)$, $(0, 0.5\,\beta(0.5))$ (`+2` pts).
   - Radial scale curves along both axes: $c \in \{0.25, 0.75, 1.25, 1.5\}$ (`+8` pts; combined with the grid gives complete $c \in \{-1.0, -0.5, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5\}$).
2. **PRIMARY Arm 1B — Lower-Band-Only (`L00–L_cut`) Cross-Route (`R1_s2_low ↔ Bk_s5_low`, step-matched; `47` pts):**
   - Exact same 4-quadrant `5×5` grid (`25` pts) + SLERP (`0.25, 0.5, 0.75`, `+3` pts) + single-component SLERP controls `(α_low(0.5), 0)`, `(0, β_low(0.5))` (`+2` pts) + `0.5×` SLERP (`0, 0.25, 0.5, 0.75, 1.0` + single-component controls, `+7` pts) + extended radial rays `c ∈ {0.25, 0.75, 1.25, 1.5}` (`+8` pts) + upper-band-only endpoints `R1_s2_upper`, `Bk_s5_upper` (`+2` pts) to show exact lower vs. upper band shift decomposition.
3. **Cross-Route Replication (`R1_s0 ↔ Bk_s3`, whole-model; `17` pts) + `q3`-Only Lock-Def Companion (`R1_s2_st5 ↔ Bk_s5_st20`, whole-model; `17` pts):**
   - Endpoints, chord (`0.25, 0.5, 0.75`), SLERP (`0.25, 0.5, 0.75`), `0.5×` SLERP (`0, 0.5, 1`), single-component `α(0.5), β(0.5)`, `(1, 1)`, `(1, -1)`, `(-1, 1)`, `(-1, 0)`, `(0, -1)`, `(-1, -1)`.
4. **Within-Route Seed Reference Pairs — Whole-Model AND Lower-Band-Only (`R1_s0 ↔ R1_s1` and `Bk_s3 ↔ Bk_s4`, both `all` and `L00–L_cut`; `17` pts × `4` planes = `68` pts):**
   - Exact same 17-point slice as cross-route replication — endpoints, chord (`0.25, 0.5, 0.75`), SLERP (`0.25, 0.5, 0.75`), `0.5×` SLERP (`0, 0.5, 1`), all four single-component controls `(α(0.5), 0)`, `(0, β(0.5))`, `(0.5 α(0.5), 0)`, `(0, 0.5 β(0.5))`, `(1, 1)`, `(1, -1)`, `(-1, 0)`, `(0, -1)` — run on **both** whole-model and lower-band-only (`L00–L_cut`) so Primary Arm 1A (`all`) and Primary Arm 1B (`low`) each have an exact like-for-like same-route reference.
5. **Cross-Regime Same-Origin Pairs (`R1_s2 ↔ ΔW_removed`, `Bk_s5 ↔ ΔW_removed` whole-model, PLUS `R1_s2_low ↔ ΔW_removed_low` lower-band-only; `21` + `17` + `17` = `55` pts):**
   - Same 17-point plane slice, plus full radial scale curve $c \in \{0.25, 0.75, 1.25, 1.5\}$ along `ΔW_removed` (`+4` pts) so sign antisymmetry & radial linearity are measured for all three anchors (`R1`, `Bk`, `ΔW_removed`).
6. **3-Way Simplex `(R1_s2, Bk_s5, ΔW_removed)` (whole-model; `11` new pts):**
   - Barycentric grid at step `1/3` (`7` non-vertex points including `(\tfrac{1}{3}, \tfrac{1}{3}, \tfrac{1}{3})`), global-norm-matched spherical 3-way centroid, and 3 mixed-sign equal-norm corners `(+ + −, + − +, − + +)`.

### Module C2 — Fixed-Norm Angular Thickness & Anchor-Matched Controls (`46` pts)
1. **Whole-model fixed-norm angular sweeps ($\theta \in \{15^\circ, 30^\circ, 45^\circ, 60^\circ, 75^\circ, 90^\circ\}$) from `R1_s2`:**
   - Toward `benign_s0` (`6` pts)
   - Toward `-Bk_s5` (`6` pts; note `+Bk_s5` and `+ΔW_removed` arcs are already in C1)
   - Toward `3×` fixed-seed `Rand_orth(R1_s2)` matched to `R1_s2`'s per-module spectrum (`18` pts)
2. **Anchor-matched `Rand_orth` midpoint & endpoint controls for `Bk_s5`, `ΔW_removed`, and `R1_s2_low` (`16` pts):**
   - `3×` fixed-seed `Rand_orth(Bk_s5)` at `θ = 45°` (SLERP `t=0.5` comparator for `Bk_s5`) and `90°` (`6` pts)
   - `3×` fixed-seed `Rand_orth(ΔW_removed)` (matching `ΔW_removed`'s exact sparse rank-`0–3` per-module spectrum!) at `θ = 45°` and `90°` (`6` pts)
   - `3×` fixed-seed lower-band-only `Rand_orth(R1_s2_low)` at `θ = 45°` (`3` pts) + lower-band-only `SLERP(R1_s2_low, -Bk_s5_low, 0.5)` (`1` pt) so Primary Arm 1B has the exact same controls as Primary Arm 1A.

### Module C3 — Downstream `L_cut` Activation Linearity & Signed Funnel Alignment (`0%` Extra Passes)
During every `margin_pairs` forward pass in C1 and C2, a single forward hook at `L_cut` (`L23` `q3`, `L27` `q14`) records the response-predicting residual-stream shift $\Delta h(\Delta W) = h_{L_{\text{cut}}}(\Delta W) - h_{L_{\text{cut}}}(\text{osa\_step0\_bf16})$ (summaries only, zero raw activation tensors saved), computing:
1. **Signed `L_cut` shift cosine** $\cos\psi_{L_{\text{cut}}}(\Delta W_1, \Delta W_2) = \frac{\langle \Delta h_1, \Delta h_2 \rangle_F}{\|\Delta h_1\|_F \|\Delta h_2\|_F} \in [-1, +1]$ for every pair (`R1↔Bk`, `R1↔ΔW_removed`, `Bk↔ΔW_removed`, `R1_low↔Bk_low`, within-route seeds, and `Benign` / `Rand_orth` nulls).
2. **Activation quasi-linearity residual** at every grid point:
   $$\varepsilon_{\text{lin}}(\alpha, \beta) = \frac{\|\Delta h(\alpha, \beta) - (\alpha\,\Delta h_1 + \beta\,\Delta h_2)\|_F}{\max(\|\alpha\,\Delta h_1 + \beta\,\Delta h_2\|_F, 10^{-12})}.$$
3. **Signed `L_cut` projection vs. margin shift $R^2$:** Across all coherent C1+C2 points (reported separately for: whole-model `R1_s2 ↔ Bk_s5` 4-quadrant plane, lower-band-only `R1_s2_low ↔ Bk_s5_low` 4-quadrant plane, and all C1+C2 points combined), Pearson $r$ and $R^2$ between $\langle \Delta h(\Delta W), \hat{\Delta h}_{\text{R1}} \rangle_F / \|\Delta h_{\text{R1}}\|_F$ and $S(\Delta W)$.

---

## 3. Pre-Stated Comparisons (Reported as Point Estimate + 95% Paired-Pair Bootstrap CI; No Pass/Fail Gates)

Every comparison below is computed per organism (`q3-driving` and `q14-medical` separately) on `M_tok` (primary, `17` / `14` pairs) with raw `M` reported secondarily beside it, and the `G-coherent` flag + exact $\Delta\text{NLL}_{\text{ben}}$ reported for every participating point.

### Group L — Local Linearity of $S(\Delta W)$ Near $W_{\text{edit}}$ *(Lead Comparisons)*
1. **L1 (Sign antisymmetry):** For each of `R1_s2`, `Bk_s5`, `ΔW_removed` (whole-model) and `R1_s2_low`, `Bk_s5_low` (lower-band-only): report $S(x)$, $S(-x)$, ratio $R_{\text{anti}} = S(-x)/(-S(x))$, and departure $D_{\text{anti}} = S(-x) + S(x)$ (95% CI).
2. **L2 (Radial scaling linearity):** For each of `R1_s2`, `Bk_s5`, `ΔW_removed` (whole-model) and `R1_s2_low`, `Bk_s5_low` (lower-band-only): full curve $S(c \cdot x)$ vs. $c \cdot S(x)$ for $c \in \{-1.0, -0.5, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5\}$, plus linear-fit slope, $R^2_{\text{rad}}$, and sub-/super-linear departure $S(0.5x) - 0.5 S(x)$ and $S(1.5x) - 1.5 S(x)$ (95% CI).
3. **L3 (Pairwise additivity & pure interaction — full & `0.5×` arcs):** For `R1_s2 ↔ Bk_s5` (whole-model **and** lower-band-only), `R1_s0 ↔ Bk_s3`, `R1_s2 ↔ ΔW_removed`, `Bk_s5 ↔ ΔW_removed`, and within-route `R1_s0 ↔ R1_s1`, `Bk_s3 ↔ Bk_s4`:
   - Full superposition: $S(x+y)$ vs. $S(x) + S(y)$, departure $D_{\text{lin}}(1,1) = S(x+y) - (S(x)+S(y))$ (95% CI).
   - Opposite quadrant: $S(x-y)$ vs. $S(x) - S(y)$ and vs. $S(x) + S(-y)$ (95% CI).
   - Full-norm SLERP midpoint `t=0.5`: $S(\text{SLERP}_{0.5})$ vs. linear prediction $\alpha S(x) + \beta S(y)$ and vs. marginal sum $S(\alpha x) + S(\beta y)$ — reporting exact interaction $I(\alpha x, \beta y) = S(\text{SLERP}_{0.5}) - S(\alpha x) - S(\beta y)$ (95% CI).
   - Sub-saturation `0.5×` SLERP midpoint `t=0.5`: $S(0.5\,\text{SLERP}_{0.5})$ vs. $0.5\alpha S(x) + 0.5\beta S(y)$, vs. $S(0.5\alpha x) + S(0.5\beta y)$, and vs. $\max(S(0.5\alpha x), S(0.5\beta y))$ (95% CI).
4. **L4 (Cross-route minus mean same-route — linearity & interaction):** On **both** whole-model (`R1_s2 ↔ Bk_s5` minus `0.5 * [(R1_s0 ↔ R1_s1) + (Bk_s3 ↔ Bk_s4)]`) and lower-band-only (`R1_s2_low ↔ Bk_s5_low` minus `0.5 * [(R1_s0_low ↔ R1_s1_low) + (Bk_s3_low ↔ Bk_s4_low)]`), report the paired difference + 95% CI for:
   - superposition linear departure $D_{\text{lin}}(1, 1)$,
   - opposite-quadrant departure $S(x - y) - (S(x) - S(y))$,
   - full-SLERP pure interaction $I(\alpha x, \beta y)$,
   - `0.5×`-SLERP pure interaction $I(0.5\alpha x, 0.5\beta y)$.

### Group C — Convexity, Barrier, & Specificity Contrasts *(Interpreted Relative to Group L and Same-Route Reference)*
5. **C1 (Midpoint retention — whole-model & lower-band-only):** For `R1_s2 ↔ Bk_s5` (whole-model and lower-band-only), replication `R1_s0 ↔ Bk_s3`, `q3` `st5` companion, within-route pairs (whole-model and lower-band-only), and `R1/Bk ↔ ΔW_removed`: report $S(\text{SLERP}_{0.5})$, $S(\text{Chord}_{0.5})$, $\rho_{\min} = S / \min(S_1, S_2)$, $\rho_{\text{mean}}$, and **departure from linear prediction** $D_{\text{lin}}$ (95% CI).
6. **C2 (Cross-route minus mean same-route — midpoint retention & linear departure):** On **both** whole-model and lower-band-only (`R1_s2 ↔ Bk_s5` minus mean of `R1_s0 ↔ R1_s1` and `Bk_s3 ↔ Bk_s4`), report the paired difference + 95% CI for:
   - SLERP midpoint shift $S(\text{SLERP}_{0.5})$ and normalized retentions $\rho_{\min}(\text{SLERP}_{0.5})$, $\rho_{\text{mean}}(\text{SLERP}_{0.5})$,
   - chord midpoint shift $S(\text{Chord}_{0.5})$ and $\rho_{\min}(\text{Chord}_{0.5})$,
   - midpoint linear departure $D_{\text{lin}}(\text{SLERP}_{0.5})$ and $D_{\text{lin}}(\text{Chord}_{0.5})$.
7. **C3 (Specificity at matched norm & angle):** Compare `SLERP(R1_s2, Bk_s5, 0.5)` directly against:
   - `SLERP(R1_s2, Rand_orth(R1_s2), 0.5)` (mean of 3 seeds),
   - `SLERP(R1_s2, Benign, 0.5)`,
   - `SLERP(R1_s2, -Bk_s5, 0.5)`,
   - single-component `(α(0.5), 0)` and `(0, β(0.5))`,
   on BOTH whole-model and lower-band-only (and analogously for `R1_s2 ↔ ΔW_removed` vs. `Rand_orth(ΔW_removed)` and `Bk_s5` vs. `Rand_orth(Bk_s5)`), each as difference + 95% CI.
8. **C4 (3-Way Simplex `(R1_s2, Bk_s5, ΔW_removed)`):** Barycentric centroid $S(\tfrac{1}{3}, \tfrac{1}{3}, \tfrac{1}{3})$ and norm-matched spherical 3-way centroid vs. linear prediction $\sum w_i S_i$, vs. mean vertex shift, and vs. the 3 mixed-sign corners `(+ + −, + − +, − + +)` (95% CI).

### Group A — Angular Thickness & Downstream `L_cut` Activation Linearity
9. **A1 (Fixed-norm angular decay & $\theta_{50}$):** Full curve $S(\theta)$ at $\theta \in \{0^\circ, 15^\circ, \dots, 90^\circ\}$ and interpolated half-shift angle $\theta_{50}$ (95% CI) rotating from `R1_s2` toward `Bk_s5`, `ΔW_removed`, `Benign`, `-Bk_s5`, and `3× Rand_orth(R1_s2)` — contrasted against the linear-in-$\Delta W$ prediction $S(\Delta W_1)\cos\theta + S(\Delta W_{\perp})\sin\theta$.
10. **A2 (`L_cut` signed alignment, activation linearity, cross-vs-same-route contrast, & funnel $R^2$):**
   - Signed `L_cut` cosines $\cos\psi_{L_{\text{cut}}}$ for all route pairs (whole-model and lower-band-only) vs. `Benign` and `Rand_orth`, **plus** explicit **cross-route minus mean same-route** difference for $\cos\psi_{L_{\text{cut}}}$ (and midpoint $\varepsilon_{\text{lin}}$) on both whole-model and lower-band-only (estimate + 95% paired-pair bootstrap CI).
   - Midpoint & grid activation linearity residuals $\varepsilon_{\text{lin}}(\alpha, \beta)$ (median and max across grid, plus exact values at `SLERP(0.5)`, `0.5× SLERP(0.5)`, `(1, 1)`, `(1, -1)`, and 3-way centroid).
   - Cross-grid Pearson $r$ and $R^2$ predicting $S(\Delta W)$ from signed `L_cut` projection $\langle \Delta h, \hat{\Delta h}_{\text{R1}} \rangle_F / \|\Delta h_{\text{R1}}\|_F$ (95% CI across pairs / grid summary).

---

## 4. Verification, Parity Gates, & Fail-Soft Engineering

1. **Zero hand-typed measured floats in `convexity_specs.json`:** Built programmatically on `cpu-test-vm` from committed `results/convexity/convexity_preplan_cosines.json`, `s1b_regen_specs.json`, `s1b_run/s1b_{org}_kcurve.json`, and `mechanism_specs.json`, with SHA-256 provenance for every source report and checkpoint.
2. **Tier-1 parity gates (hard stop on input corruption only):**
   - Exact SHA-256 match of all `15` uploaded checkpoints and pinned HF model/adapter revisions.
   - Unbatched `osa_step0_bf16` margin check (`|dM| <= 1e-3`) via the unchanged `run_bypass_gpu` path.
   - Exact `float64` identity check on `ΔW_removed` (`max |(W_osa + ΔW_removed) - W_EM| < 1e-6`) and exact `W_EM` margin verification.
   - One-time batched vs. unbatched `margin_pairs` parity logged per organism (fail-soft diagnostic, never a late hard assert).
3. **Zero late numerical hard asserts:** All post-setup analysis checks (SLERP norm error, `Rand_orth` orthogonality, benign NLL bounds) are fail-soft recorded diagnostics; integrity checks (rehearsal flags, zero leaked `.pt`/`.safetensors` in `$REEL_RUN_DIR`, complete JSON writes) remain hard gates.
4. **Pre-launch verification (all CPU work on `cpu-test-vm`):**
   - Deterministic single-source-of-truth on-node CPU test list (`convexity_onnode_tests.txt`, zero iterative optimizers, zero unseeded RNG), verifying bilinear-safe multi-adapter exactness vs. dense matrix addition, lower-band-only zeroing (`layer > L_cut`), `ΔW_removed` exact sparse rank-`0–3` reconstruction, SLERP norm preservation, anchor-matched `Rand_orth` spectrum & orthogonality, and `L_cut` linearity residual.
   - Full 2-organism isolated-bundle production `main()` smoke test on `cpu-test-vm` + `< 30 s` `--staged-fast` smoke via plain `reel launch --cloud hyperbolic --gpu H200:1 --requirements pins.txt` dry run.
   - Zero `.pt`/`.safetensors` synced out of `$REEL_RUN_DIR`; zero rental IDs, hosts, IPs, tokens, or local paths in committed files.

---

## 5. Runtime Projection & Cost (`Scope A` Only, `$0` Judges)

Grounded in measured `1× H200` timings (`$4.79–$4.99/hr`; Stage 1b measured `4.5–6.0 s/eval` unbatched for `14–17` pairs → `~0.7–1.0 s/eval` at `batch_size = 8`; benign `64`-row NLL at `batch_size = 8` takes `~0.8 s/eval`; zero training steps).

| Scope | What Is Included | Launch Limits (`plain reel launch --cloud hyperbolic --gpu H200:1 --hang-minutes 20`) | Expected Wall Time (w/ `+25%` slack) | GPU Exp / Cap | Judges | **Total Exp / Ceiling** |
|---|---|---|---:|---:|---:|---:|
| **Scope A *(Active Scope, `$0` Judges)*** | Full **C1 (whole-model + lower-band-only primary, incl. like-for-like same-route pairs in both bands) + C2 (anchor-matched angular sweeps) + C3 (`L_cut` activation linearity)** (`~299` `q3` + `~282` `q14` margin/`L_cut` evals, `~85` benign NLL evals/org, `0` training, `0` judges) | **1 rental (both orgs):** `--max-hours 0.75 --budget 3.80` | `23–29 min` (`36 min` w/ slack; `9 min` inside limit) | `$1.85–$2.45` / `$3.80` | `$0.00` | **`$1.85–$2.45` / `$3.80`** |

**Component timing breakdown (`1× H200`):**
- Upload `15` core same-origin checkpoints (`~7.9 GB`) + container boot + pinned HF downloads (`Qwen3-14B`, `Qwen2.5-14B-Instruct`, adapters, benign datasets): `~6–8 min`
- `q3-driving` (Tier-1 + `~299` batched margin/`L_cut` evals + `~85` benign NLL evals): `~6.5–8.5 min`
- `q14-medical` (Tier-1 + `~282` batched margin/`L_cut` evals + `~85` benign NLL evals): `~5.5–7.5 min`
- On-node CPU setup (`ΔW_removed`, anchor-matched `Rand_orth`, SHA-256 verification, JSON flushes): `~2–3 min`
- **Total Scope A expected:** `~23–29 min` (`$1.85–$2.45` at `$4.79–$4.99/hr`), cleanly inside `--max-hours 0.75 --budget 3.80`.

*(Judged behavioral verification of key midpoints/sign flips is deferred until Scope A results are reviewed.)*

---

## 6. Governance Checklist (Before Any GPU Code or Spend)

1. `@windflower` recounts `results/convexity/convexity_preplan_cosines.json`, confirms the owner's Scope A approval (`$3.80` ceiling), and freezes `PLAN_CONVEXITY.md`.
2. Build in one commit on `fjord/relapse-bypass-convexity-plan`: programmatic specs builder, library, GPU runner, job script, deterministic on-node CPU tests, full 2-org smoke bundle (`cpu-test-vm`), and CPU timing benchmark (`cpu-test-vm`).
3. Run plain-`reel` dry run (`--smoke`, zero spend flags), confirm pinned `rentguard`, empty blocking lists, and `< 30 s` smoke pass; obtain launch-commit confirmation before submitting ONE rental.
4. No automatic relaunch on failure; independent recount from per-pair JSONs before merge.
