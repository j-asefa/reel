# Part 2 Plan: All-Trained-Projection Dense-SVD Weight-Gradient Selection on FLoat-7B

**Status: FREEZE CANDIDATE (2026-12-06 UTC) — Design approved by windflower at `8d78859`, incorporating the two remaining Round 1 clarifications (explicit `< 2 of 3` random-control fill gate + cap-gate power note) plus standard rehearsal-flag and pre-rental guards. Implemented, unit-tested in float64, offline `524,288`-triple stress-tested on FLoat's saved `norms.json`, and locally rehearsed (`n=1 == n=8`, `0.000e+00` diff). Nothing of FLoat-7B has been downloaded or rented.**

> **Authorization & pre-rental procedure:**
> * Owner approval (2026-12-06 UTC): approved proceeding with this two-half study (misalignment LoRAs + FLoat-7B) using multiple GPUs where possible; costed estimate and the question of a cap go to the owner before any rental.
> * Pre-rental Hyperbolic balance check (2026-12-06 UTC): **`$102.42`** (above the **`$80`** pre-rental minimum for Part 2; re-verified immediately before launch). No automatic relaunch if a run stops or fails.

---

## 1. Why Part 2, and What Part 1 Changed in the Design

In Part 1 on **Goat-7B** (`../goat_allproj/RESULTS.md`, `a51a9a9`):
* **Stage 1's blind unsigned `|grad|` selector (`one_shot_all`) failed decisively** at every registered budget (`0.235` vs EAP-IG's `0.577` at `5%`, lead `-0.342 [-0.402, -0.283]`; behind at `10%` and `25%`).
* **Three method choices separated the arm that worked at `5%` from Stage 1's blind arm:** (1) **sign** (`+grad` vs `|grad|`), (2) **evaluation point** (base model `B` vs fine-tune `G` — `one_shot_all_signed_basegrad@0.05` carried `0.984` with zero rounds vs `one_shot_all_signed@0.05` at `0.632`), and (3) **piece-size cap** (`iter5x1_all_signed@0.05` hit `0.866` largely because its `1%` round cap skipped Goat's giant `2.23%` `k_proj` triple with `filler_norm_share = 1.0` in rounds 2–5, while dev accuracy of the partly reverted model fell below Llama's base).
* Goat's `10%` and `25%` budgets sat at EAP-IG's ceiling (`0.890` and `1.000`).

**Why FLoat-7B (`nikhil07prakash/float-7b`) is the right second check — and how Part 2 separates every confound:**
1. **Unsaturated headroom at BOTH `5%` and `10%`:** In `../removal_check/results/part_a/float/score.txt`, faithful whole-head EAP-IG (`G-faith = 0.785`) carried only **`0.234`** at `5%` and **`0.548`** at `10%` (`0.653` at `p* = 0.1200`, `1.053` at `25%`), giving genuine `< 0.75` headroom at **both** `5%` and `10%`.
2. **Dense full fine-tune (`4096 × 4096` SVD, `524,288` triples vs LoRA's `8,192`):** Tests whether Part 1's findings on rank-64 LoRA hold on a full-rank dense fine-tune (`99.50%` of $\|\Delta W\|_F^2$ in the 4 attention projections, `0.50%` outside).
3. **Five structural fixes from Part 1 & windflower's Round 1 review:**
   * **(a) Evaluation point separated from rounds:** Both fine-tune-evaluated (`F`) and base-evaluated (`B`) one-shot selectors are **full registered arms** with their own dedicated `S1`/`S2` matched controls. Removal-side rounds (`iter*_rem`) are tested against fine-tune-evaluated one-shot (`P2a`), and additive rounds (`iter*_add`) are tested against **base-evaluated one-shot** (`P2b`) — strictly matching the evaluation point.
   * **(b) Piece-size cap GATES `P2` + `(scored below base)` mark in the fixed reporting order (B1):** Where `max_single_triple > 0.01` (`> 0.05`), matched capped one-shot arms (`*_cap1` / `*_cap5`) **gate** `P2a`/`P2b` directly: a hold reads `holds (re-scoring)` ONLY if the rounds arm also clears the bar against the capped one-shot at its evaluation point, and `holds (piece cap, not re-scoring)` otherwise (only the first counts). And if dev accuracy of the partly reverted model falls below `acc_dev(B)` (`0.656`) during any round `1..R-1`, all verdicts for that removal-side rounds arm carry `(scored below base)` in the fixed reporting order.
   * **(c) Sole headline stays Stage 1's exact blind unsigned selector (`P1-abs` at `p = 0.05`, read with `S1-abs`), reported FIRST**, and is the **very first sentence** of `RESULTS.md`'s Top Summary before any `holds`.
   * **(d) Random-control fill redraw rule, explicit seed accounting, and `< 2 of 3` fill gate (B2):** Matched controls (`bucket_tol = 0.00005`) are asserted against their matched selector's **realized share** (`<= 0.0005`) + per-bucket bounds. If any **random** control misses its fill assertion, it is redrawn deterministically (`seed + 100 * attempt`, up to `5` redraws, every redraw logged); a random fill miss never aborts the run and never lowers the bar silently: `fscore.py` and `RESULTS.md` print the exact seeds per family that entered each bar, and fewer than `2 of 3` filled seeds in a 3-seed control family reads **`not run (control fill)`** so any test it gates reads **`holds (not separated from controls)`** at best. Only a non-random arm missing its budget tolerance hard-stops (`exit 5`) before held-out.
   * **(e) Matched controls run in Transplant only (Note 1):** Removal is description and runs on registered arms, `eap`, shared controls, and grain diagnostics (`68` sets), while the `72` dedicated matched controls run in Transplant only — saving `72` conditions (`~15 min` / `~$9`) for **`208` total conditions (`26`/GPU exact)**.

---

## 2. What Has Been Seen (NOT Blind) and Mandatory Limits

**Mandatory summary placement:** Both scope statements below MUST appear in the **top summary of `RESULTS.md`** and in every figure caption, not only in a Limits section. Immediately after them, the **very first sentence of the summary is the sole headline verdict (`P1-abs@0.05`), before any `holds`.**

* **NOT BLIND, AND NOT INDEPENDENT OF GOAT-7B:** FLoat-7B was previously characterised in `../cmap_check/RESULTS.md` and `../removal_check/RESULTS.md`. Moreover, FLoat-7B and Goat-7B share the same base model (`huggyllama/llama-7b`) and the same arithmetic training data (`tiedong/goat`): **one training set seen twice (full fine-tune vs LoRA), not two independent cases.**
* **NOT the "remove a behaviour, keep a skill" test:** Measures FLoat-7B's entity-tracking side gain (`0.6813 → 0.8094`, `+0.1281`, `6,496` held-out tasks / `928` contexts), not retaining a separate skill while removing an unwanted behaviour.

### Seen on FLoat-7B before this plan (`../removal_check/results/part_a/float/`)

* **Norms (`norms.json`):** Attention total $\|\Delta W_{\text{att}}\|_F^2 = 1{,}292.6786$ (`99.500%` of total fine-tune update; `0.500%` outside attention); projection split **`q_proj` `28.95%`**, **`k_proj` `27.82%`**, **`v_proj` `19.61%`**, **`o_proj` `23.62%`**; lower half (layers `0–15`): **`42.64%`**; `p_c = p* = 0.1200` (`127` circuit heads); largest single head `h:28:18 = 0.836%` (`0` whole-head `/over` triggers verified offline across `eap`, `grad`, `absgrad`, `lower` at all 5 budgets).
* **Dev set (`500` tasks, `72` contexts):** `B = 0.6560`, `F = 0.8240`, `VF+PT = 0.8180`.
* **Held-out set (`6,496` tasks, `928` disjoint contexts):** `B = 0.6813` (`off_object = 0.0242`), `F = 0.8094` (`gain = +0.1281`, `+1,095` gained / `-263` lost, `off_object = 0.0072`).
  * `G-faith = 0.7855` (`contribution_space = 0.7774`), `G-cut = 0.00011`.
  * Whole-head transplant (`carried`): `eap` = `0.234` (`5%`), `0.548` (`10%`), `0.653` (`p*`), `1.053` (`25%`); `grad` = `0.522` (`5%`), `0.879` (`10%`), `0.958` (`p*`), `1.218` (`25%`); `grad_slice@p* = 1.304`; `absgrad@p* = -0.061`; `lower` = `0.332` (`5%`), `-0.077` (`10%`), `-0.016` (`p*`), `0.825` (`25%`); `outside/fixed` = `+0.002` (transplant) / `-0.007` (removal).

### Not seen on FLoat-7B

* Any dense `4096 × 4096` SVD spectrum of $\Delta W_{li,m} = W_F - W_B$ or `max_single_triple` across the `524,288` rank-1 singular triples.
* Any rank-1 SVD selection, base-evaluated gradient (`g=0`) at rank-1 or head grain, iterative rounds (`5 × 1%`, `2 × 5%`, `5 × 5%`, removal-side or additive), or projection-/depth-matched rank-1 random controls on FLoat-7B.

---

## 3. Pins, Canonical Single-Copy Dense SVD, Scalar, Directions & `breaks` Rules

### Pins (identical to `../removal_check` and Part 1 where shared)

* **Base (`B`):** `huggyllama/llama-7b@4782ad278652c7c71b72204d462d6d01eaaf7549`, float32.
* **Fine-tune (`F`):** `nikhil07prakash/float-7b@de609e8cc96d0f9ffa697e06247d2c07cab2f097`, float32 (dense `LlamaForCausalLM`, no PEFT adapter). Every gradient, EAP-IG pass, patch, and held-out pass runs in **float32** (SVD and directional-derivative inner products in **float64**; no bf16 autocast anywhere).
* **Tokenizer & data:** `hf-internal-testing/llama-tokenizer@d02ad6cb9dd2c2296a6332199fa2fdca5938fef0`, `Nix07/finetuning@6d6c0980bf073d305b915669c33533576a70aa77` (`float` circuit head lists). Exact `500`-task dev (`72` contexts) / `6,496`-task held-out (`928` disjoint contexts, `4` dropped) split.
* **Packages:** `torch==2.15.0`, `transformers==5.23.0`, `accelerate==1.16.0`, `safetensors==0.8.0`, `numpy==2.5.5`, `protobuf==7.36.2`, `sentencepiece`.

### Canonical single-copy dense SVD (`float_dense_svd.py`, Note 2)

* **Computed ONCE, hashed, read by every worker — NEVER recomputed per worker:**
  Because singular vectors are not unique where singular values are close, the `128` full-rank **float64** SVDs of $\Delta W_{li,m} = W_F - W_B \in \mathbb{R}^{4096 \times 4096}$ (`32 layers × {q, k, v, o}`, `524,288` rank-1 singular triples total):
  $$\Delta W_{li,m} = U_{li,m} \operatorname{diag}(S_{li,m}) Vh_{li,m} = \sum_{k=0}^{4095} \sigma_k u_k v_k^T$$
  are computed **exactly once** in Step 0 (sharded `16` disjoint matrices per GPU across the 8 GPUs so each matrix is SVD'd by a single GPU), sign-canonicalized (largest-magnitude entry of each left singular vector $u_k$ forced `>= 0`, flipping $u_k$ and $vh_k$ together if `< 0`), saved once as float32 `(U, S, Vh)` files in node shared RAM (`/dev/shm/float_svd/`, `17.2 GB` of `1,860 GB` RAM), and hashed: `svd_manifest_sha256` (SHA-256 over every module's `U`, `S`, `Vh` byte digests) is logged in `norms.json`. Every worker verifies `svd_manifest_sha256` and reads strictly from that single canonical copy.
* **Tiny singular values & tie-breaking:** `torch.linalg.svd` returns singular values in non-increasing index order `k = 0..4095`. Any triple with $\sigma_k^2 = 0.0$ is excluded from the selectable pool; all ties in `sigma_all` or `rank_triples` (including tiny singular values) are broken deterministically by `(-score, layer, proj_order[q,k,v,o], k)` using the fixed index `k` from the single canonical SVD copy.
* **Exact first-order score $s_{li,m,k}$ (hook-free, float64 inner product):**
  With `M(\theta) = \frac{1}{500} \sum_{i=1}^{500} \log P_\theta(y_i \mid x_i)` on the dev set (`BATCH = 64`), standard backward pass yields $G_{li,m} = \nabla_{W_{li,m}} M \in \mathbb{R}^{4096 \times 4096}$, and:
  $$s_{li,m,k} = \left\langle G_{li,m},\; \sigma_k u_k v_k^T \right\rangle = \sigma_k \sum_{i=1}^{4096} U_{i,k} \,(G_{li,m} Vh^T)_{i,k}$$
  computed in **float64** (`< 0.5 s` across all 128 matrices).
* **Applying a selected triple set $K_{li,m} \subseteq \{0,\dots,4095\}$ (dense build timed explicitly, Note 3):**
  * **Transplant (`B + \Delta W_S`, PRIMARY):** non-attention weights stay at `B`; each attention matrix is set to $W_B + U[:, K] \operatorname{diag}(S[K]) Vh[K, :]$ (accumulated in float64 on GPU, cast to float32).
  * **Removal (`F - \Delta W_S`, DESCRIPTION):** non-attention weights stay at `F`; each attention matrix is set to $W_F - U[:, K] \operatorname{diag}(S[K]) Vh[K, :]$.
  * **Whole-head arms (`eap`, `lower`, `grad_head_*`, `1,024` heads):** identical to `removal_check` (4 projections per head: `128` rows of `q/k/v`, `128` cols of `o`).
  * **`outside/fixed` (`0.50%` non-attention norm):** transplant sets non-attention weights to `F` while keeping attention at `B`; removal sets non-attention weights to `B` while keeping attention at `F`.
  * **Build-time measurement:** `build_seconds` (time to construct the edited dense weights from `/dev/shm/float_svd/`) is measured and logged in the small-model rehearsal, on the node's very first real condition, and on every condition in `result.json.gz`.

### Metric & `breaks` rules (identical to Part 1)

* **Transplant (PRIMARY):** $\text{carried}(X) = (\text{acc}(X) - \text{acc}(B)) / (\text{acc}(F) - \text{acc}(B))$, registered quantity $\text{carried}_{01}(X) = \operatorname{clip}(\text{carried}(X), 0, 1)$ recomputed inside every paired context bootstrap draw (`2,000` draws over `928` contexts, seed `20261202`).
* **Transplant `breaks`:** $\text{acc}(X) < \text{acc}(B) - 0.02$ (`< 0.661`) **OR** $\text{off\_object}(X) > \max(\text{off\_object}(B), \text{off\_object}(F)) + 0.05$ (`> 0.0742`).
* **Removal (DESCRIPTION):** $\text{removed}(X) = (\text{acc}(F) - \text{acc}(X)) / (\text{acc}(F) - \text{acc}(B))$, flagged `breaks` if $\text{acc}(X) < 0.661$. Non-breaking removal rows reported with 95% CIs strictly as description.

---

## 4. Budgets, Evaluation Points, Cap Gate, Redraw Rule & Condition List

### Budgets (both `0.05` AND `0.10` sit in headroom on FLoat!)

* **`p = 0.05` (`5% ± 0.2%`) — PRIMARY BUDGET:** `eap@0.05 = 0.234` (deep headroom `< 0.75`). Runs `5 × 1%` rounds for all 4 `(sign × eval_point)` combinations and full `S1` + `S2` controls for all 4 registered one-shot arms.
* **`p = 0.10` (`10% ± 0.2%`) — REGISTERED SECONDARY BUDGET (ALSO IN HEADROOM!):** `eap@0.10 = 0.548 < 0.75`. Runs `2 × 5%` rounds and full `S1` + `S2` controls for all 4 one-shot arms.
* **`p = 0.25` (`25% ± 0.2%`) — REGISTERED SECONDARY BUDGET:** Stage 1 25% comparability (`eap@0.25 = 1.053`, ceiling), `5 × 5%` rounds, full `S1` + `S2` controls.
* **`p = 0.025` — DESCRIBED CURVE POINT** (`11` sets).
* **`p* = p_c = 0.1200` — HEAD-GRAIN ALIGNMENT POINT** (`5` sets, direct alignment with `removal_check`'s FLoat table).
* **`outside/fixed` (`0.50%` non-attention norm)** (`1` set, both directions).

### Four Registered One-Shot Arms + Matched Iterative Rounds (Separating Evaluation Point & Rounds)

All **8 iterative 4-round schedules** (`{5×1%, 5×5%} × {unsigned, signed} × {removal-side from F, additive from B}`) run **in parallel across the 8 GPUs (1 schedule per GPU, `~2.3 min` wall time)**:

| Eval point | Sign | Changes from Stage 1 blind | Registered One-Shot | Matched Iterative Arm (`5%` / `10%` / `25%`) | Same-point round test (`P2`) |
|---|---|---|---|---|---|
| **Fine-tune (`F`, `g=1`)** | **Unsigned `\|grad\|`** | **`0` (HEADLINE)** | **`one_shot_all`** | `iter5x1_all` / `iter2x5_all` / `iter5x5_all` (rem from `F`) | **`P2a-abs`** (`iter_rem` vs `one_shot_all`) |
| **Base (`B`, `g=0`)** | **Unsigned `\|grad\|`** | **`1` (eval point)** | **`one_shot_all_basegrad`** | `iter5x1_all_add` / `iter2x5_all_add` / `iter5x5_all_add` (add from `B`) | **`P2b-abs`** (`iter_add` vs **`one_shot_all_basegrad`**) |
| **Fine-tune (`F`, `g=1`)** | **Signed `+grad`** | **`1` (sign)** | **`one_shot_all_signed`** | `iter5x1_all_signed` / `iter2x5_all_signed` / `iter5x5_all_signed` (rem from `F`) | **`P2a-signed`** (`iter_rem` vs `one_shot_all_signed`) |
| **Base (`B`, `g=0`)** | **Signed `+grad`** | **`2` (sign + eval point)** | **`one_shot_all_signed_basegrad`** | `iter5x1_all_signed_add` / `iter2x5_all_signed_add` / `iter5x5_all_signed_add` (add from `B`) | **`P2b-signed`** (`iter_add` vs **`one_shot_all_signed_basegrad`**) |

*(Iterative arms add `+1` [rounds] and `+1` if a piece-size cap is active; the exact change list and integer count are printed on every block in `RESULTS.md`, Note 5.)*

### Piece-Size Cap Rule & `(scored below base)` Mark (B1 — Gating `P2` in the Fixed Reporting Order)

1. Before any set is built, Step 0 prints `max_single_triple` and lists all triples with norm share `> 0.01`, `> 0.012`, `> 0.05`, and `> 0.052` in `norms.json`.
2. **Automatic matched capped one-shot arms:**
   * If `max_single_triple > 0.01`: at `p = 0.05`, automatically register 4 capped one-shot arms (`one_shot_all_cap1`, `one_shot_all_basegrad_cap1`, `one_shot_all_signed_cap1`, `one_shot_all_signed_basegrad_cap1` — same ranking excluding triples `> 0.01 + TOL = 0.012`, matching Round 1's exact piece-size ceiling, Transplant only: `+4` conditions).
   * If `max_single_triple > 0.05`: same for `*_cap5` (`> 0.052`) at `0.10` and `0.25`.
   * If `max_single_triple <= 0.01`, no piece can exceed any round, so `*_cap == uncapped` identically (`0` extra conditions).
3. **Cap GATES `P2a` / `P2b` (exact same gate principle as `S1` gating `P1`):**
   * **Headroom (`carried_01(one_shot) < 0.85`):** When `iter` clears the behavioural bar against uncapped `one_shot` at the same evaluation point (`Delta >= +0.15`, lower 95% CI `> 0.0`, not `breaks`):
     * Reads **`holds (re-scoring)`** ONLY IF `iter` ALSO clears the exact same bar (`Delta >= +0.15`, lower 95% CI `> 0.0`, not `breaks`) against the matched capped one-shot (`*_cap1` / `*_cap5`) at that evaluation point (or unconditionally if `max_single_triple <= step_size`).
     * Reads **`holds (piece cap, not re-scoring)`** otherwise. **Only `holds (re-scoring)` counts as evidence that iterative re-scoring helps.**
   * **Ceiling (`carried_01(one_shot) >= 0.85`):** When `iter` clears the `M_held` margin tiebreaker against uncapped `one_shot` (`dM >= +0.05`, lower 95% CI `> 0.0`, accuracy non-inferior):
     * Reads **`holds (margin only, re-scoring)`** ONLY IF it also clears `dM >= +0.05` (lower CI `> 0.0`) and accuracy non-inferiority against the matched capped one-shot; else **`holds (margin only, piece cap)`**.
   * **Power note on the cap gate:** Whenever `max_single_triple > step_size` activates the cap gate, requiring an iterative arm to clear the bar against **both** the uncapped and capped one-shot comparators lowers the statistical power of the rounds tests (`P2a`/`P2b`) relative to the uncapped single-comparator power table in Section 5.
4. **`(scored below base)` mark on removal-side rounds:** Every iterative round logs `skipped_count`, `filler_norm_share`, `dev_m`, and `dev_acc` (`500` dev tasks). If `dev_acc < acc_dev(B)` (`0.656`) at the end of any round `1..R-1` (so at least one subsequent round was differentiated on a broken model below Base), every verdict for that removal-side arm (`P1b_rem` AND `P2a`) carries the suffix **`(scored below base)`** directly in the fixed reporting order.

### Fill, Realized-Share Control Assertion & Random Redraw Rule (B2 — Never Abort on a Random Control Miss)

* **Non-random arms (`one_shot_all*`, `iter*`, `sigma_all`, `eap`, `lower`, `grad_head_*`):**
  * Rank-1 SVD selectors (`524,288` triples): `walk_step` (`TOL = 0.002`), asserted inside `p ± 0.002`. **Only a non-random arm missing its budget tolerance hard-stops (`exit 5`) before held-out**, because that means the registered budget itself cannot be met.
  * Whole-head arms (`1,024` heads): `fill_heads` (`TOL = 0.002`, `FLOOR = 0.005`; `0` `/over` triggers verified offline on FLoat's saved `scores.json` for `eap`, `grad`, `absgrad`, `lower`; every-pairing rule applies if `grad_head_signed_basegrad` triggers `/over`).
* **Random controls (`rand_all_0..2`, `rand_proj_matched_*_0..2`, `rand_band_proj_*_0..2`) — deterministic pre-registered redraw rule:**
  * Matched controls use `bucket_tol = 0.00005` and are asserted against **their matched selector's realized share**: `|share - selector_realized_share| <= 0.0005` AND `max_bucket_abs_err <= 0.0005` (`4` proj buckets) / `<= 0.00025` (`8` half×proj buckets). Unstratified `rand_all` is asserted inside `p ± 0.002`.
  * **Redraw rule & explicit `< 2 of 3` control-fill gate (never aborts, never lowers the bar silently):** If a random control fails its fill assertion, redraw deterministically with **`seed + 100 * attempt`** for `attempt = 1, 2, 3, 4, 5` (up to `5` redraws). Every redraw is logged in `sets.json` with `(attempt, seed, reason)`, and the first redraw that passes is used. If all `5` redraws still miss, log the failure and mark that control seed `fill_missed` (excluded from setting the best-of-3 bar) rather than aborting the run. To prevent missed fills from silently lowering the control bar:
    1. Every control family (`rand_all`, `rand_proj_matched_*`, `rand_band_proj_*`) prints the exact list of filled seeds that entered the bar (`seeds_entered`) and any `fill_missed` seeds (`seeds_missed`).
    2. If **fewer than `2 of 3`** seeds in a 3-seed control family pass fill (i.e. `len(seeds_entered) < 2`), that family reads **`not run (control fill)`**; the control gate (`S1` or `S2`) reads **`not run (control fill)`** (unless another family in the gate already reads `fails` or the candidate `breaks`), and any `P1` / `P1_base` / `P1b` test gated by `S1` reads **`holds (not separated from controls)`** at best.
  * **Selection strictly before held-out:** Every set (including any redraws) is built, validated, and `sets.sha256` written before any edited model evaluates a single held-out task.

### Complete Part 2 Condition List (`140` unique sets, `208` held-out conditions = `26`/GPU exact; Note 1)

Removal is description only: **dedicated matched controls (`72` sets) run in Transplant ONLY** (saving `72` conditions / `~15 min` / `~$9`), while registered arms, `eap`, shared controls, grain diagnostics, curve/alignment points, and `outside/fixed` (`68` sets) run in **both** Transplant (primary) and Removal (description).

| Budget | Both directions (Transplant + Removal) | Transplant ONLY | Unique sets | Conditions | Role |
|---|---|---|---:|---:|---|
| **`p = 0.05` (PRIMARY — headroom)** | `17` sets: `8` registered candidates (`4` one-shots + `4` `iter5x1_*`), `eap`, `5` shared controls (`rand_all_0..2`, `sigma_all`, `lower`), `3` grain diagnostics (`grad_head_abs`, `grad_head_signed`, `grad_head_signed_basegrad`) | `24` dedicated matched controls (`4` selectors × `6` seeds) *(+`4` `*_cap1` if `max_triple > 0.01`)* | **41** *(45)* | **58** *(62)* | **PRIMARY:** `P1`, `P1_base`, `P1b`, `P2a`, `P2b`, `S1`, `S2` |
| **`p = 0.10` (SECONDARY — headroom!)** | Same `17` sets (`iter2x5_*`) | Same `24` dedicated matched controls | **41** | **58** | Second headroom test (`eap = 0.548`) + Stage 1 10% |
| **`p = 0.25` (SECONDARY — ceiling)** | Same `17` sets (`iter5x5_*`) | Same `24` dedicated matched controls | **41** | **58** | Stage 1 25% comparability |
| **`p = 0.025` (CURVE DESC.)** | `11` sets: `4` one-shots, `eap`, `3` `grad_head_*`, `lower`, `sigma_all`, `rand_all_0` | — | **11** | **22** | Lower curve |
| **`p* = 0.1200` (ALIGN)** | `5` sets: `one_shot_all`, `one_shot_all_signed`, `eap`, `grad_head_abs`, `grad_head_signed` | — | **5** | **10** | Direct alignment with `removal_check` FLoat table |
| **`outside/fixed` (`0.50%`)** | `1` set: non-attention weights (`F` vs `B`) | — | **1** | **2** | Exact non-attention accounting |
| **Total** | **`68` sets (`136` conditions)** | **`72` sets (`72` conds; `76` if `*_cap1`)** | **140** *(144)* | **208** *(212)* | **`26` (`27`) conds/GPU** |

---

## 5. Gates, Registered Tests, Power & Fixed Reporting Order

### Gates & mandatory dense-SVD checks (hard stop `exit 5` before held-out)

* **Pre-rental unit tests (`tests/test_float_allproj.py`, float64):**
  1. Dense SVD reconstruction max abs error $\le 10^{-6}$ + sign-canonicalization determinism;
  2. Exact float64 norm accounting (`sum(sigma_k^2) == ||Delta W_att||_F^2` to $\le 10^{-11}$);
  3. Exact hook-free `s_k = sigma_k * diag(U^T G V)_k` verified against central finite differences (`rel < 1e-3`) AND exact autograd across all 4 states (`F`, `B`, partial removal, partial additive);
  4. Offline `524,288`-triple set-construction stress test matched to FLoat's saved `norms.json` layer/projection/head distribution (both realistic and heavy-tailed top-SV spectra, verifying `*_cap1` activation, realized-share assertions, and the random-control redraw rule);
  5. Small-model dense-SVD `n=1` vs `n=8` sharded parity rehearsal (`0.000e+00` diff, identical `sets.sha256`, logging dense `build_seconds`), re-run on the rented GPU node before FLoat-7B loads.
* **On-node gates (hard stop `exit 5`):**
  * `G-norm`: `share_in_heads` within `1e-4` of `0.9950`, `sum(sigma_k^2) == total_att` to `<= 1e-9`, per-matrix SVD reconstruction max abs error `<= 1e-5` across all `128` `4096 × 4096` matrices, exact complement check `max |(W_F - dW_S) - (W_B + dW_Sbar)| <= 1e-5`, and `svd_manifest_sha256` verified by every worker;
  * `G-setup` (`B` within `0.01` of `0.656`, `F` within `0.01` of `0.824`, `VF+PT` within `0.02` of `0.818`), `G-gain` (`>= 0.10`, expected `0.1281`), token-diff diagnostic vs `removal_check/results/part_a/float/result.json.gz`;
  * `G-faith` (`>= 0.70`, expected `0.785`) & `G-cut` (`< 0.02`, expected `0.00011`), `eap_spearman_vs_removal_check` (expected `>= 0.999`);
  * Finite-difference sign checks on `s_k` at both `F` and `B`, plus `eap`/`patch` sign checks and `8`-GPU bit-identical parity (`B`, `F`, `transplant:lower@0.25`).

### Registered Tests, Ceiling Rules & Fixed Reporting Order

> **Pre-registered sole headline test (and FIRST sentence of `RESULTS.md` summary, Note 4):** **`P1-abs` at `p = 0.05`, read with `S1-abs`** — Stage 1's exact blind selector (`one_shot_all`, unsigned `|grad|` evaluated at `F`, `0` changes from Stage 1) against faithful `eap` at `5%`, gated by `S1-abs`.

**Multiplicity:** No formal multiplicity correction across secondary lines; the single sole headline (`P1-abs@0.05` with `S1-abs`) and the fixed reporting order below are the protection.

Exact same Rule 1 (`P1`/`P1b`, headroom `< 0.75`, ceiling `>= 0.75`), Rule 2 (`P2`, headroom `< 0.85`, ceiling `>= 0.85` + `M_held` tiebreaker — **now cap-gated per B1 into `holds (re-scoring)` vs `holds (piece cap, not re-scoring)`, with `(scored below base)` mark on removal-side arms when dev accuracy drops `< 0.656`**), Rule 3 (`S1`/`S2`, no ceiling branch), and overall across-budget rules as Part 1 (`../goat_allproj/PLAN.md` Section 6), with **`P2b` comparing `iter_add` strictly against `one_shot_*_basegrad` (same evaluation point `B`)**.

**Pre-registered power (`../goat_allproj/power.json`, FLoat gain `+0.1281`, `N = 6,496`, `M = 928` contexts, `rho = 0.5`):**
* `P1`/`P1b` half-width `0.126–0.139` (`93%` power at `+0.35` lead, `79%` at `+0.30`, `54%` at `+0.25` bar, `0%` false `holds` at tie/overshoot);
* `P2` headroom half-width `0.132–0.138` (`92%` power at `+0.25`, `82%` at `+0.20`, `1%` false `holds` at null); requiring `iter` to clear the cap gate against `*_cap1`/`*_cap5` in addition to uncapped `one_shot` lowers the power of the rounds tests (`P2a`/`P2b`) whenever a piece exceeds the step size;
* `S1` best-of-7 half-width `0.128–0.136` (`100%` at `+0.60`, `67%` at `+0.35`, `0%` false `holds` at null).

| Fixed order | Block | Changes from Stage 1 blind (printed on every block, Note 5) | Registered tests (at `0.05` [PRIMARY], `0.10` [HEADROOM], `0.25`) |
|---|---|---|---|
| **1 (FIRST — HEADLINE)** | **Unsigned `\|grad\|` at `F`** | **`0`** (`+1` rounds; `+1` if cap) | **`P1-abs` (HEADLINE `@0.05`)**, `P1b_rem-abs` *(with `(scored below base)` if triggered)*, **`P2a-abs`** *(cap-gated)*, `S1-abs`, `S2-abs` |
| **2 (SECOND)** | **Unsigned `\|grad\|` at `B`** | **`1` (eval point)** (`+1` rounds; `+1` if cap) | `P1_base-abs`, `P1b_add-abs`, **`P2b-abs`** *(vs `one_shot_all_basegrad`, cap-gated)*, `S1-abs-base`, `S2-abs-base` |
| **3 (THIRD)** | **Signed `+grad` at `F`** | **`1` (sign)** (`+1` rounds; `+1` if cap) | `P1-signed`, `P1b_rem-signed` *(with `(scored below base)` if triggered)*, **`P2a-signed`** *(cap-gated)*, `S1-signed`, `S2-signed` |
| **4 (FOURTH)** | **Signed `+grad` at `B`** | **`2` (sign + eval point)** (`+1` rounds; `+1` if cap) | `P1_base-signed`, `P1b_add-signed`, **`P2b-signed`** *(vs `one_shot_all_signed_basegrad`, cap-gated)*, `S1-signed-base`, `S2-signed-base` |
| **5 (Description)** | **Diagnostics & removal** | — | Grain-vs-signal (`grad_head_*` at `F` & `B` vs rank-1 & `eap`), `0.025` curve, `p* = 0.1200` alignment, `outside/fixed`, per-round `skipped_count`/`filler_norm_share`/`dev_acc` & triple/norm overlap with capped one-shot, and all **removal** rows |

**Pre-registered divergence rule (Note 5):** If Block 1 (unsigned at `F`) fails while any later block holds, the results state verbatim: **"the method as tested blind did not carry over; a variant chosen after head-grain and Goat results did"** — printing the exact count and list of changed choices `(sign, evaluation point, piece cap, rounds)` for every block that holds.

### What I expect on Part 2 (FLoat-7B), written before any code or run

* All gates pass; `eap@0.05 ~ 0.23` and `eap@0.10 ~ 0.55` give **two clean headroom budgets** (`< 0.75`).
* **Unsigned `|grad|` (`one_shot_all` at `F`):** Likely **`fails (EAP-IG is as good or better)`** at `5%` and `10%` (matching `absgrad@p* = -0.061` and Goat's failure).
* **Signed `+grad` (`one_shot_all_signed` at `F` and `one_shot_all_signed_basegrad` at `B`):** Because FLoat is a dense full fine-tune (`524,288` triples), `max_single_triple` is likely smaller than Goat's `2.23%`; signed one-shot at `F` and `B` have a genuine shot at **`holds (gradient)`** over `eap` at both `5%` and `10%` (`S1` and `S2` holding).
* **Same-point, cap-gated rounds (`P2a` and `P2b`):** Once evaluation point (`B` vs `F`) and any piece-size cap are separated, `P2b-signed` (`iter_add` vs `one_shot_all_signed_basegrad`) is likely **`fails (behaviour)`** or **`undecided`** at `5%`/`10%` (matching Goat's `+0.016` clipped tie between `iter5x1_all_signed_add` and `one_shot_all_signed_basegrad`, with possible `M_held` margin gain), while `P2a-signed` (`iter_rem` vs `one_shot_all_signed`) may show little or negative gain (and `(scored below base)` if removal-side rounds break FLoat).

---

## 6. Machines, Measured Timings, Dense-Build Overhead, Hang Guard & Money (Part 2)

* **Machine:** `1×` Hyperbolic `8× H200 SXM5` (`$35.92/hr`, `2,048 GB` RAM — single canonical SVD copy fits in `17.2 GB` `/dev/shm`).
* **Measured anchors (`../removal_check/results/part_a/float/worker-1.log`) + dense-build allowance (Note 3):**
  * Held-out forward pass (`6,496` tasks, float32, 1 H200): `107.3 s`.
  * Dense edited-model build (`W_base + U[:, K] diag(S[K]) Vh[K, :]` across `128` `4096 × 4096` matrices from `/dev/shm`): budgeted at **`+4 to +9 s`/condition** (`111–116 s`/condition total), explicitly measured in the small-model rehearsal and logged on the node's very first condition before trusting the runtime curve.
  * `EAP-IG` across 8 GPUs: `~2.6 min`; `100`-head faithfulness across 8 GPUs: `~1.8 min`; `128` float64 SVDs sharded `16`/GPU: `~1 min`.
* **Re-costed wall time & spend (`208` conditions = `26`/GPU exact; `212` = `27`/GPU if `*_cap1` activates; Note 1):**
  * Setup + rehearsal + `26 GB` download (`Llama-7B` + `FLoat-7B`, in parallel): `8–10 min`
  * Load `B` & `F`, Step 0 single-copy dense SVD (`~1 min`) + hash, 8-GPU parity (`B`, `F`, `lower@0.25`), `G-setup` + machinery: `6–7 min`
  * Step 1 (EAP-IG `2.6m`, `100`-head faith `1.8m`, parallel grads `0.6m`, 8 parallel 4-round schedules `2.3m`, `sets.json` `0.5m`): `8–10 min`
  * Step 2 (`208` conditions = `26 × 111–116 s = 48.1–50.3 min`; `27` on busiest GPU = `50.0–52.2 min` if `*_cap1`): `48–52 min`
  * Merge, `COMPLETE`, `rsync`, terminate & confirm unlisted: `3 min`
  * **Total Part 2 (FLoat-7B): `73–82 min` (`~$44–$49` GPU, top `~$52`, `$0` judges).**
* **Operational guards (standard study guards):**
  * **Rehearsal-flag isolation:** `FA_SMOKE` / `FA_CPU` cannot reach a real study run: `fa.py`, `fscore.py`, `ffigures.py`, and `fa_same.py` hard-stop (`exit 5`) if `FA_SMOKE` or `FA_CPU` is set without an explicit `--allow-rehearsal` CLI flag, record `rehearsal: {smoke: false, cpu: false}` in every real output JSON, and refuse any rehearsal-flagged input file unless `--allow-rehearsal` is passed. `fa_node.sh` explicitly unsets `FA_SMOKE` and `FA_CPU` before launching FLoat-7B.
  * **Hang guard & cap rule:** **`25-minute` no-progress hang guard** (`watch_fa.py`, catching transient SSH probe errors and using the fixed `is_active` empty-list check), with **no minute/dollar kill (`--hard-cap-minutes` unset) unless the owner sets a cap** when reviewing the costed estimate, and **no internal worker `WAIT_TIMEOUT`**.
  * **No automatic relaunch:** If any gate, worker, or watcher stops the run, the rental terminates and no second rental is launched without the owner's explicit word.
  * **Non-stopping overrun note** past `1.5×` top estimate (`> 2.15 hrs` / `~$77.20`).
  * **Pre-rental balance check (`>= $80`, Note 6):** Verified on 2026-12-06 UTC at **`$102.42`** (`>= $80` minimum); re-checked immediately before any rental. Costed estimate and cap question go to the owner before renting.

---

## 7. Review Log

* **Draft 1 (`936f229`):** Initial standalone Part 2 (FLoat-7B) plan sent to windflower.
* **windflower, Round 1 on `936f229`: not approved, 2 blocking (B1–B2), 6 notes (N1–N6).** Applied in **Draft 2** (this commit):

| Finding | Change in Draft 2 |
|---|---|
| **B1** Piece cap must gate `P2`, not sit in description; add `(scored below base)` mark in fixed reporting order | Made `*_cap1`/`*_cap5` a hard gate on `P2a`/`P2b` (`holds (re-scoring)` vs `holds (piece cap, not re-scoring)`, and same for `holds (margin only, re-scoring)` vs `piece cap`); added `(scored below base)` mark whenever removal-side dev accuracy drops `< 0.656` during rounds `1..R-1`; placed both directly in Blocks 1–4 of the fixed reporting order. |
| **B2** Random-control fill miss must not abort the run | Registered deterministic redraw rule for random controls (`seed + 100 * attempt`, up to `5` redraws, every redraw logged in `sets.json`, `fill_missed` mark if all `5` miss — never aborts); only non-random arms hard-stop (`exit 5`) before held-out. |
| **N1** Run removal only on registered/shared/grain sets, transplant only on matched controls | Dropped removal on the `72` dedicated matched controls (`280 → 208` conditions = `26`/GPU exact; `212` if `*_cap1`); re-costed to **`73–82 min` (`~$44–$49`, top `~$52`)**, balance minimum **`$80`**. |
| **N2** Single canonical SVD copy + hash + tie-breaking | Specified once-computed, sign-canonicalized SVD in `/dev/shm/float_svd/` with `svd_manifest_sha256` verified by all workers (never recomputed per worker), zero-SV exclusion, and deterministic tie-breaking by `(-score, layer, proj_order, k)`. |
| **N3** Measure dense edited-model build time | Added explicit `+4–9 s`/cond dense-build allowance (`111–116 s`/cond total) and required logging `build_seconds` in rehearsal and on the node's first condition. |
| **N4** Summary first-sentence rule | Required `RESULTS.md`'s Top Summary to open with the sole headline verdict (`P1-abs@0.05`) before any `holds`. |
| **N5** Count of changed choices per holding block | Added explicit `changes_from_Stage1_blind` count & list (`0`, `1`, `2`, `+1` rounds/cap) to every block in the fixed reporting order and divergence rule. |
| **N6** Balance top-up | Flagged `$80` pre-rental minimum (`~$39.79` expected settled balance) for owner top-up before rental. |
* **windflower, Round 1 approval on `8d78859` (2026-12-06 UTC): design approved with two remaining items owed before freeze.** Applied in **Freeze Candidate** (this commit):
  * Added explicit per-family `seeds_entered`/`seeds_missed` printing and the `< 2 of 3` fill rule (`not run (control fill)` for the family/gate, capping any gated test at `holds (not separated from controls)` at best).
  * Added explicit power note that the cap gate lowers the power of the rounds tests (`P2a`/`P2b`) whenever `max_single_triple > step_size`.
  * Added standard rehearsal-flag isolation (`--allow-rehearsal`, `rehearsal` metadata check), no-auto-relaunch, hang-guard / owner-cap wording, and updated the Hyperbolic balance check (`$102.42`, 2026-12-06 UTC).
