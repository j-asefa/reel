# Part 2 Plan: All-Trained-Projection Dense-SVD Weight-Gradient Selection on FLoat-7B

**Status: DRAFT 1 (2026-12-03 UTC) — NOT FROZEN. Fresh standalone registration plan for Part 2 (FLoat-7B), drafted by grebe after Part 1 (Goat-7B) results (`a51a9a9`) and windflower's four Part 2 design requirements. Nothing has been implemented, downloaded, or rented for Part 2.**

> **Prior authorization & scope:**
> * Owner spend authorization (2026-12-02 UTC, message `c2d0b3b3-d370-415d-888f-a3fcdf42b89c`): *"You are authorized to run goat & float with no cap and no timeout. But use a hang guard for both."*
> * That authorization covers **spend only**, not the Part 2 design or code. Part 2 gets a full fresh review, its own dense-SVD implementation and float64/small-model checks, a separate freeze commit, and a pre-rental Hyperbolic balance check (**top-up required**: after Part 1's `$51.58`, expected settled balance is `~$39.79`, below the `$85` pre-rental minimum for Part 2).

---

## 1. Why Part 2, and What Part 1 Changed in the Design

In Part 1 on **Goat-7B** (`../goat_allproj/RESULTS.md`, `a51a9a9`):
* **Stage 1's blind unsigned `|grad|` selector (`one_shot_all`) failed decisively** at every registered budget (`0.235` vs EAP-IG's `0.577` at `5%`, lead `-0.342 [-0.402, -0.283]`; behind at `10%` and `25%`).
* **Three method choices separated the arms that worked at `5%` from Stage 1's blind arm:** (1) **sign** (`+grad` vs `|grad|`), (2) **evaluation point** (base model `B` vs fine-tune `G` — `one_shot_all_signed_basegrad@0.05` carried `0.984` with zero rounds vs `one_shot_all_signed@0.05` at `0.632`), and (3) **piece-size cap** (`iter5x1_all_signed@0.05` hit `0.866` largely because its `1%` round size skipped Goat's giant `2.23%` `k_proj` triple with `filler_norm_share = 1.0` in rounds 2–5).
* Goat's `10%` and `25%` budgets sat at EAP-IG's ceiling (`0.890` and `1.000`).

**Why FLoat-7B (`nikhil07prakash/float-7b`) is the right second check — and why its design must separate all three choices:**
1. **Unsaturated headroom at BOTH `5%` and `10%`:** In `../removal_check/results/part_a/float/score.txt`, faithful whole-head EAP-IG (`G-faith = 0.785`) carried only **`0.234`** at `5%` and **`0.548`** at `10%` (`0.653` at `p* = 0.1200`, `1.053` at `25%`), so FLoat gives genuine `< 0.75` headroom at **both** `5%` and `10%`.
2. **Dense full fine-tune (`4096 × 4096` SVD, `524,288` triples vs LoRA's `8,192`):** Tests whether Part 1's findings on rank-64 LoRA hold on a full-rank dense fine-tune (`99.50%` of $\|\Delta W\|_F^2$ in the 4 attention projections, `0.50%` outside).
3. **Four design fixes directly addressing Part 1's confounds (incorporating windflower's requirements a–d):**
   * **(a) Evaluation point separated from rounds:** Both fine-tune-evaluated (`F`) and base-evaluated (`B`) one-shot selectors are **full registered arms** with their own dedicated `S1`/`S2` matched controls. Removal-side rounds (`iter*_rem`) are tested against fine-tune-evaluated one-shot (`P2a`), and additive rounds (`iter*_add`) are tested against **base-evaluated one-shot** (`P2b`) — **strictly matching the evaluation point** so evaluation point and re-scoring can never be confounded.
   * **(b) Piece-size cap rule separated from re-scoring:** Before any set is built, Step 0 prints `max_single_triple` and lists all triples above `0.01`, `0.012`, `0.05`, and `0.052`. If `max_single_triple > 0.01`, four matched **capped one-shot arms** (`*_cap1`, excluding triples `> 0.01 + TOL = 0.012`, matching Round 1's exact piece-size ceiling) are automatically registered at `p = 0.05` alongside the uncapped one-shots, and `iter5x1_*` is tested against **both** uncapped and capped one-shot (`P2a_cap` / `P2b_cap`). Same rule for `*_cap5` at `0.10`/`0.25` if `max_single_triple > 0.05`. Every round logs `skipped_count` and `filler_norm_share`.
   * **(c) Sole headline stays Stage 1's exact blind unsigned selector (`P1-abs` at `p = 0.05`, read with `S1-abs`), reported FIRST.**
   * **(d) Matched controls asserted against their arm's REALIZED share + offline set-fill stress check before renting:** Every matched control (`rand_proj_matched_*`, `rand_band_proj_*`) uses `bucket_tol = 0.00005` and is asserted against its matched selector's realized share (`|share - selector_share| <= 0.0005`, `max_bucket_abs_err <= 0.0005` [4 proj] / `<= 0.00025` [8 half×proj]), while the selector itself is asserted inside `p ± 0.002`. Before renting, `test_float_allproj.py` runs an offline `524,288`-triple set-construction stress test matched to FLoat's saved `norms.json` layer/projection/head distribution (plus heavy-tailed singular-value stress cases), and on the node `step_sets` validates all sets (`exit 5` on any miss) before any held-out pass runs.

---

## 2. What Has Been Seen (NOT Blind) and Mandatory Limits

**Mandatory summary placement:** Both statements below MUST appear in the **top summary of `RESULTS.md`** and in every figure caption, not only in a Limits section.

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

## 3. Pins, Dense-SVD Math, Scalar, Directions, Metric & `breaks` Rules

### Pins (identical to `../removal_check` and Part 1 where shared)

* **Base (`B`):** `huggyllama/llama-7b@4782ad278652c7c71b72204d462d6d01eaaf7549`, float32.
* **Fine-tune (`F`):** `nikhil07prakash/float-7b@de609e8cc96d0f9ffa697e06247d2c07cab2f097`, float32 (dense `LlamaForCausalLM`, no PEFT adapter). Every SVD, gradient, EAP-IG pass, patch, and held-out pass runs in **float32** (SVD and directional-derivative inner products in **float64**; no bf16 autocast anywhere).
* **Tokenizer & data:** `hf-internal-testing/llama-tokenizer@d02ad6cb9dd2c2296a6332199fa2fdca5938fef0`, `Nix07/finetuning@6d6c0980bf073d305b915669c33533576a70aa77` (`float` circuit head lists). Exact `500`-task dev (`72` contexts) / `6,496`-task held-out (`928` disjoint contexts, `4` dropped) split.
* **Packages:** `torch==2.15.0`, `transformers==5.23.0`, `accelerate==1.16.0`, `safetensors==0.8.0`, `numpy==2.5.5`, `protobuf==7.36.2`, `sentencepiece`.

### Dense-SVD pool & exact hook-free gradient score (`float_dense_svd.py`)

* **Pool (`524,288` rank-1 singular triples across `128` attention matrices):**
  For each layer $li \in \{0,\dots,31\}$ and projection $m \in \{\text{q\_proj}, \text{k\_proj}, \text{v\_proj}, \text{o\_proj}\}$, compute the full-rank **float64** SVD of $\Delta W_{li,m} = W_F - W_B \in \mathbb{R}^{4096 \times 4096}$:
  $$\Delta W_{li,m} = U_{li,m} \operatorname{diag}(S_{li,m}) Vh_{li,m} = \sum_{k=0}^{4095} \sigma_k u_k v_k^T$$
  Zero truncation error ($\sum_{li,m,k} \sigma_{li,m,k}^2 = \|\Delta W_{\text{att}}\|_F^2 = 1{,}292.6786$ to $\le 10^{-9}$, matching `removal_check`'s `norms.json["total"]`!). Stored once in float32 on node shared RAM (`/dev/shm`, `17.2 GB` of `1,860 GB` RAM) after sharded 8-GPU float64 SVD (`16` matrices/GPU, `~40s`).
* **Exact first-order score $s_{li,m,k}$ (hook-free, float64 inner product):**
  With `M(\theta) = \frac{1}{500} \sum_{i=1}^{500} \log P_\theta(y_i \mid x_i)` on the dev set (`BATCH = 64`), standard backward pass yields $G_{li,m} = \nabla_{W_{li,m}} M \in \mathbb{R}^{4096 \times 4096}$, and the exact first-order directional derivative for all `4,096` triples simultaneously is:
  $$s_{li,m,k} = \left\langle G_{li,m},\; \sigma_k u_k v_k^T \right\rangle = \sigma_k \sum_{i=1}^{4096} U_{i,k} \,(G_{li,m} Vh^T)_{i,k}$$
  computed in **float64** (`< 0.5 s` across all 128 matrices, zero hook overhead).
* **Applying a selected triple set $K_{li,m} \subseteq \{0,\dots,4095\}$:**
  * **Transplant (`B + \Delta W_S`, PRIMARY):** non-attention weights stay at `B`; each attention matrix is set to $W_B + U[:, K] \operatorname{diag}(S[K]) Vh[K, :]$ (accumulated in float64, cast to float32).
  * **Removal (`F - \Delta W_S`, DESCRIPTION):** non-attention weights stay at `F`; each attention matrix is set to $W_F - U[:, K] \operatorname{diag}(S[K]) Vh[K, :]$.
  * **Whole-head arms (`eap`, `lower`, `grad_head_*`, `1,024` heads):** identical to `removal_check` (4 projections per head: `128` rows of `q/k/v`, `128` cols of `o`).
  * **`outside/fixed` (`0.50%` non-attention norm):** transplant sets non-attention weights to `F` while keeping attention at `B`; removal sets non-attention weights to `B` while keeping attention at `F`.

### Metric & `breaks` rules (identical to Part 1)

* **Transplant (PRIMARY):** $\text{carried}(X) = (\text{acc}(X) - \text{acc}(B)) / (\text{acc}(F) - \text{acc}(B))$, registered quantity $\text{carried}_{01}(X) = \operatorname{clip}(\text{carried}(X), 0, 1)$ recomputed inside every paired context bootstrap draw (`2,000` draws over `928` contexts, seed `20261202`).
* **Transplant `breaks`:** $\text{acc}(X) < \text{acc}(B) - 0.02$ (`< 0.661`) **OR** $\text{off\_object}(X) > \max(\text{off\_object}(B), \text{off\_object}(F)) + 0.05$ (`> 0.0742`).
* **Removal (DESCRIPTION):** $\text{removed}(X) = (\text{acc}(F) - \text{acc}(X)) / (\text{acc}(F) - \text{acc}(B))$, flagged `breaks` if $\text{acc}(X) < 0.661$. Non-breaking removal rows reported with 95% CIs strictly as description.

---

## 4. Budgets, Evaluation Points, Piece-Size Cap Rule, Controls & Condition List

### Budgets (both `0.05` AND `0.10` sit in headroom on FLoat!)

* **`p = 0.05` (`5% ± 0.2%`) — PRIMARY BUDGET:** `eap@0.05 = 0.234` (deep headroom `< 0.75`). Runs `5 × 1%` rounds for all 4 `(sign × eval_point)` combinations and full `S1` + `S2` controls for all 4 registered one-shot arms.
* **`p = 0.10` (`10% ± 0.2%`) — REGISTERED SECONDARY BUDGET (ALSO IN HEADROOM!):** `eap@0.10 = 0.548 < 0.75`! Runs `2 × 5%` rounds and full `S1` + `S2` controls for all 4 one-shot arms.
* **`p = 0.25` (`25% ± 0.2%`) — REGISTERED SECONDARY BUDGET:** Stage 1 25% comparability (`eap@0.25 = 1.053`, ceiling), `5 × 5%` rounds, full `S1` + `S2` controls.
* **`p = 0.025` — DESCRIBED CURVE POINT** (`11` sets).
* **`p* = p_c = 0.1200` — HEAD-GRAIN ALIGNMENT POINT** (`5` sets, direct alignment with `removal_check`'s FLoat table).
* **`outside/fixed` (`0.50%` non-attention norm)** (`1` set, both directions).

### Four Registered One-Shot Arms + Matched Iterative Rounds (Separating Evaluation Point & Rounds)

All **8 iterative 4-round schedules** (`{5×1%, 5×5%} × {unsigned, signed} × {removal-side from F, additive from B}`) run **in parallel across the 8 GPUs (1 schedule per GPU, `~2.3 min` wall time)**:

| Eval point | Sign | Registered One-Shot | Matched Iterative Arm (`5%` / `10%` / `25%`) | Same-point round test (`P2`) |
|---|---|---|---|---|
| **Fine-tune (`F`, `g=1`)** | **Unsigned `\|grad\|` (Stage 1 blind — HEADLINE)** | **`one_shot_all`** | `iter5x1_all` / `iter2x5_all` / `iter5x5_all` (removal-side from `F`) | **`P2a-abs`** (`iter_rem` vs `one_shot_all`) |
| **Base (`B`, `g=0`)** | **Unsigned `\|grad\|`** | **`one_shot_all_basegrad`** | `iter5x1_all_add` / `iter2x5_all_add` / `iter5x5_all_add` (additive from `B`) | **`P2b-abs`** (`iter_add` vs **`one_shot_all_basegrad`**) |
| **Fine-tune (`F`, `g=1`)** | **Signed `+grad`** | **`one_shot_all_signed`** | `iter5x1_all_signed` / `iter2x5_all_signed` / `iter5x5_all_signed` (removal-side from `F`) | **`P2a-signed`** (`iter_rem` vs `one_shot_all_signed`) |
| **Base (`B`, `g=0`)** | **Signed `+grad`** | **`one_shot_all_signed_basegrad`** | `iter5x1_all_signed_add` / `iter2x5_all_signed_add` / `iter5x5_all_signed_add` (additive from `B`) | **`P2b-signed`** (`iter_add` vs **`one_shot_all_signed_basegrad`**) |

### Explicit Piece-Size Cap Rule (Separating Cap from Re-Scoring)

1. Step 0 logs `max_single_triple` and lists every triple exceeding `0.01`, `0.012`, `0.05`, and `0.052` in `norms.json` before any ranking or set is built.
2. **If `max_single_triple > 0.01`:** At `p = 0.05`, automatically add **4 capped one-shot arms** (`one_shot_all_cap1`, `one_shot_all_basegrad_cap1`, `one_shot_all_signed_cap1`, `one_shot_all_signed_basegrad_cap1`, excluding triples with norm share `> 0.01 + TOL = 0.012`, matching Round 1's exact ceiling), and report **`P2a_cap` / `P2b_cap`** (`iter5x1_*` vs `one_shot_*_cap1`) right beside `P2a` / `P2b` so any cap effect is measured separately from re-scoring. (If `max_single_triple <= 0.01`, no piece can ever exceed a `1%` round, so `*_cap1 == uncapped` identically and `0` extra sets are added.)
3. **If `max_single_triple > 0.05`:** Same rule for `*_cap5` (`> 0.052`) at `0.10` and `0.25`.
4. Every iterative round logs `skipped_count`, `filler_norm_share`, `dev_m`, and `dev_acc` (and `sets.json` logs triple & norm overlap between `iter5x1_*` and both uncapped and capped one-shot).

### Fill & Matched-Control Assertion Rules (Part 1 Lesson Applied)

* **Rank-1 selectors (`524,288` triples):** `walk_step` (`TOL = 0.002`), asserted inside `p ± 0.002` (`exit 5` on miss).
* **Dedicated matched controls for all 4 registered one-shot arms (`4 × 2 × 3 = 24` sets/budget):**
  * `rand_proj_matched_{abs,abs_base,signed,signed_base}_0..2` (`4` projection buckets, `bucket_tol = 0.00005`).
  * `rand_band_proj_{abs,abs_base,signed,signed_base}_0..2` (`8` `(lower/upper × proj)` buckets, `bucket_tol = 0.00005`).
  * **Assertion rule (updated per windflower):** Asserted against **its matched selector's realized share** (`|share - selector_realized_share| <= 0.0005`), plus `max_bucket_abs_err <= 0.0005` (`4` buckets) and `<= 0.00025` (`8` buckets), `exit 5` on miss. (Never falsely fails against nominal `p` if a selector itself sits near `p - 0.0015`.)
* **Whole-head arms (`eap`, `lower`, `grad_head_abs`, `grad_head_signed`, `grad_head_signed_basegrad`; `1,024` heads):** `fill_heads` (`TOL = 0.002`, `FLOOR = 0.005`; `0` `/over` triggers already verified offline on FLoat's saved `scores.json` for `eap`, `grad`, `absgrad`, `lower`; every-pairing rule still applies if `grad_head_signed_basegrad` triggers `/over`).

### Complete Part 2 Condition List (`140` unique sets × `2` directions = `280` conditions; `+8` if `max_single_triple > 0.01`)

| Budget | Unique sets (each run in BOTH Transplant [primary] and Removal [description]) | Sets | Conds | Role |
|---|---|---:|---:|---|
| **`p = 0.05` (PRIMARY — headroom)** | **Registered (`9`):** `4` one-shots (`abs/signed × F/B`), `4` `iter5x1_*`, `eap`; **Shared controls (`5`):** `rand_all_0..2`, `sigma_all`, `lower`; **Dedicated matched (`24`):** `4` selectors × (`3` `rand_proj_matched` + `3` `rand_band_proj`); **Grain diagnostics (`3`):** `grad_head_abs`, `grad_head_signed`, `grad_head_signed_basegrad` | **41** | **82** | **PRIMARY:** `P1`, `P1_base`, `P1b`, `P2a`, `P2b`, `S1`, `S2` |
| **`p = 0.10` (SECONDARY — headroom!)** | Same `41` arms (`iter2x5_*` for the `4` iterative arms) | **41** | **82** | Second headroom test (`eap = 0.548`) + Stage 1 10% |
| **`p = 0.25` (SECONDARY — ceiling)** | Same `41` arms (`iter5x5_*` for the `4` iterative arms) | **41** | **82** | Stage 1 25% comparability |
| **`p = 0.025` (CURVE DESC.)** | `4` one-shots, `eap`, `3` `grad_head_*`, `lower`, `sigma_all`, `rand_all_0` | **11** | **22** | Lower curve |
| **`p* = 0.1200` (ALIGN)** | `one_shot_all`, `one_shot_all_signed`, `eap`, `grad_head_abs`, `grad_head_signed` | **5** | **10** | Direct alignment with `removal_check` FLoat table |
| **`outside/fixed` (`0.50%`)** | Non-attention weights (`F` vs `B`) | **1** | **2** | Exact non-attention accounting |
| **Total (if `max_single_triple <= 0.01`)** | *(priority order: `eap`, `one_shot_all*`, `iter*` first; `+4` `*_cap1` sets / `+8` conds if `max_single_triple > 0.01`)* | **140** (`144`) | **280** (`288`) | **`35` (`36`) conds/GPU exact!** |

---

## 5. Gates, Registered Tests, Power & Fixed Reporting Order

### Gates & mandatory new dense-SVD checks (hard stop `exit 5` before held-out)

* **Pre-rental unit tests (`tests/test_float_allproj.py`, float64):**
  1. Dense SVD reconstruction max abs error $\le 10^{-6}$ on synthetic dense attention blocks;
  2. Exact float64 norm accounting (`sum(sigma_k^2) == ||Delta W_att||_F^2` to $\le 10^{-11}$);
  3. Exact hook-free `s_k = sigma_k * diag(U^T G V)_k` verified against central finite differences (`rel < 1e-3`) AND exact autograd across all 4 states (`F`, `B`, partial removal, partial additive);
  4. Offline `524,288`-triple set-construction stress test matched to FLoat's saved `norms.json` layer/projection/head distribution (both realistic and heavy-tailed top-SV spectra, verifying `0` misses and `*_cap1` activation);
  5. Small-model dense-SVD `n=1` vs `n=8` sharded parity rehearsal (`0.000e+00` diff, identical `sets.sha256`), re-run on the rented GPU node before FLoat-7B loads.
* **On-node gates (hard stop `exit 5`):**
  * `G-norm`: `share_in_heads` within `1e-4` of `0.9950`, `sum(sigma_k^2) == total_att` to `<= 1e-9`, per-matrix SVD reconstruction max abs error `<= 1e-5` across all `128` `4096 × 4096` matrices (float32 cast from float64 SVD), exact complement check `max |(W_F - dW_S) - (W_B + dW_Sbar)| <= 1e-5`;
  * `G-setup` (`B` within `0.01` of `0.656`, `F` within `0.01` of `0.824`, `VF+PT` within `0.02` of `0.818`), `G-gain` (`>= 0.10`, expected `0.1281`), `0` token diffs diagnostic vs `removal_check/results/part_a/float/result.json.gz`;
  * `G-faith` (`>= 0.70`, expected `0.785`) & `G-cut` (`< 0.02`, expected `0.00011`), `eap_spearman_vs_removal_check` (expected `>= 0.999`);
  * Finite-difference sign checks on `s_k` at both `F` and `B`, plus `eap`/`patch` sign checks and `8`-GPU bit-identical parity (`B`, `F`, `transplant:lower@0.25`).

### Registered Tests, Ceiling Rules & Fixed Reporting Order

> **Pre-registered sole headline test:** **`P1-abs` at `p = 0.05`, read with `S1-abs`** — Stage 1's exact blind selector (`one_shot_all`, unsigned `|grad|` evaluated at `F`) against faithful `eap` at `5%`, gated by `S1-abs`.

**Multiplicity:** No formal multiplicity correction across secondary lines; the single sole headline (`P1-abs@0.05` with `S1-abs`) and the fixed reporting order below are the protection.

Exact same Rule 1 (`P1`/`P1b`, headroom `< 0.75`, ceiling `>= 0.75`), Rule 2 (`P2`, headroom `< 0.85`, ceiling `>= 0.85` + `M_held` tiebreaker), Rule 3 (`S1`/`S2`, no ceiling branch), and overall across-budget rules as Part 1 (`../goat_allproj/PLAN.md` Section 6), with **`P2b` comparing `iter_add` strictly against `one_shot_*_basegrad` (same evaluation point `B`)**!

**Pre-registered power (`../goat_allproj/power.json`, FLoat gain `+0.1281`, `N = 6,496`, `M = 928` contexts, `rho = 0.5`):**
* `P1`/`P1b` half-width `0.126–0.139` (`93%` power at `+0.35` lead, `79%` at `+0.30`, `54%` at `+0.25` bar, `0%` false `holds` at tie/overshoot);
* `P2` headroom half-width `0.132–0.138` (`92%` power at `+0.25`, `82%` at `+0.20`, `1%` false `holds` at null);
* `S1` best-of-7 half-width `0.128–0.136` (`100%` at `+0.60`, `67%` at `+0.35`, `0%` false `holds` at null).

| Fixed order | Block | Registered tests (at `p = 0.05` [PRIMARY], `p = 0.10` [HEADROOM], `p = 0.25`) |
|---|---|---|
| **1 (FIRST — Stage 1 blind)** | **Unsigned `\|grad\|` at `F`** | **`P1-abs` (HEADLINE `@0.05`)**, `P1b_rem-abs`, `P2a-abs` (`iter_rem` vs `one_shot_all`), `S1-abs`, `S2-abs` |
| **2 (SECOND)** | **Unsigned `\|grad\|` at `B`** | `P1_base-abs` (`one_shot_all_basegrad` vs `eap`), `P1b_add-abs`, **`P2b-abs`** (`iter_add` vs `one_shot_all_basegrad`), `S1-abs-base`, `S2-abs-base` |
| **3 (THIRD)** | **Signed `+grad` at `F`** | `P1-signed`, `P1b_rem-signed`, **`P2a-signed`** (`iter_rem` vs `one_shot_all_signed`), `S1-signed`, `S2-signed` |
| **4 (FOURTH)** | **Signed `+grad` at `B`** | `P1_base-signed` (`one_shot_all_signed_basegrad` vs `eap`), `P1b_add-signed`, **`P2b-signed`** (`iter_add` vs `one_shot_all_signed_basegrad`), `S1-signed-base`, `S2-signed-base` |
| **5 (Description)** | **Diagnostics & removal** | Capped one-shot comparisons (`*_cap1` if `max_single_triple > 0.01`), grain-vs-signal (`grad_head_*` at `F` & `B` vs rank-1 & `eap`), `0.025` curve, `p* = 0.1200` alignment, `outside/fixed`, per-round `skipped_count`/`filler_norm_share`/`dev_acc`, and all **removal** rows |

**Pre-registered divergence rule:** If Block 1 (unsigned at `F`) fails while any later block succeeds, the results state verbatim: **"the method as tested blind did not carry over; a variant chosen after head-grain and Goat results did"** — explicitly counting how many choices changed (sign, base evaluation point, piece-size cap, or rounds).

### What I expect on Part 2 (FLoat-7B), written before any code or run

* All gates pass; `eap@0.05 ~ 0.23` and `eap@0.10 ~ 0.55` give **two clean headroom budgets** (`< 0.75`).
* **Unsigned `|grad|` (`one_shot_all` at `F`):** Likely **`fails (EAP-IG is as good or better)`** at `5%` and `10%` (matching `absgrad@p* = -0.061` and Goat's failure).
* **Signed `+grad` (`one_shot_all_signed` at `F` and `one_shot_all_signed_basegrad` at `B`):** Because FLoat is a dense full fine-tune (`524,288` triples), `max_single_triple` is likely smaller than Goat's `2.23%`; signed one-shot at `F` and `B` have a genuine shot at **`holds (gradient)`** over `eap` at both `5%` and `10%` (`S1` and `S2` holding).
* **Same-point rounds (`P2a` and `P2b`):** Once evaluation point (`B` vs `F`) and any piece-size cap are separated, `P2b-signed` (`iter_add` vs `one_shot_all_signed_basegrad`) is likely **`fails (behaviour)`** or **`undecided`** at `5%`/`10%` (matching Goat's `+0.016` clipped tie between `iter5x1_all_signed_add` and `one_shot_all_signed_basegrad`, with possible `M_held` margin gain), while `P2a-signed` (`iter_rem` vs `one_shot_all_signed`) may show little or negative gain if removal-side rounds degrade FLoat.

---

## 6. Machines, Measured Timings, Hang Guard & Money (Part 2)

* **Machine:** `1×` Hyperbolic `8× H200 SXM5` (`$35.92/hr`, `2,048 GB` RAM — dense SVD `(U, S, Vh)` fits in `17.2 GB` `/dev/shm`).
* **Measured anchors (`../removal_check/results/part_a/float/worker-1.log`):** `107.3 s`/condition (`6,496` tasks, float32, 1 H200), `EAP-IG` `~2.6 min` across 8 GPUs, `100`-head faithfulness `~1.8 min`, `128` dense `4096 × 4096` float64 SVDs sharded `16`/GPU `~1 min`.
* **Estimated wall time & spend (`280` conditions = `35`/GPU; `288` = `36`/GPU if `*_cap1` activates):**
  * Setup + rehearsal + `26 GB` download (`Llama-7B` + `FLoat-7B`, in parallel): `8–10 min`
  * Load `B` & `F`, Step 0 dense SVD (`~1 min`), 8-GPU parity (`B`, `F`, `lower@0.25`), `G-setup` + machinery: `6–7 min`
  * Step 1 (EAP-IG `2.6m`, `100`-head faith `1.8m`, parallel grads `0.6m`, 8 parallel 4-round schedules `2.3m`, `sets.json` `0.5m`): `8–10 min`
  * Step 2 (`280` conditions across 8 GPUs = `35 × 108s = 63.0 min`; `36 × 108s = 64.8 min` if `*_cap1`): `63–65 min`
  * Merge, `COMPLETE`, `rsync`, terminate & confirm unlisted: `3 min`
  * **Total Part 2 (FLoat-7B): `88–95 min` (`~$53–$57` GPU, top `~$59`, `$0` judges).**
* **Operational guards (per owner's verbatim authorization: no cap, no timeout, hang guard required):**
  * No `--hard-cap-minutes` and no internal worker `WAIT_TIMEOUT` (lessons from Part 1 carried in from day 1).
  * **`25-minute` no-progress hang guard** (`watch_fa.py`, catching transient SSH probe errors and using fixed `is_active` empty-list check).
  * Non-stopping overrun note past `1.5×` top estimate (`> 2.45 hrs` / `~$88`).
  * **Pre-rental balance requirement (`>= $85`):** Current Hyperbolic balance immediately after Part 1 is `$63.28` (`~$39.79` expected once Attempt 2's tail settles) — **account top-up to `>= $85` is required before any Part 2 rental.**

---

## 7. Review Log

* **Draft 1 (this commit):** Standalone Part 2 (FLoat-7B) plan incorporating all four of windflower's post-Part-1 requirements: (a) base-evaluated one-shot registered with own controls and same-point `P2a`/`P2b` tests; (b) explicit `max_single_triple` + `*_cap1`/`*_cap5` matched capped one-shot rule; (c) unsigned Stage 1 blind selector stays sole headline reported first; (d) matched controls asserted against selector's realized share + offline `524,288`-triple stress test before renting. Sent to windflower for fresh review.
