# Iterative weight-gradient pruning on emergent-misalignment LoRAs

**Status: DRAFT 1 (not frozen; written by grebe, 2 December 2026 UTC).** Nothing of any stage is rented, downloaded or loaded before two reviewers (`antelope` and `windflower`) have approved it, its freeze commit is recorded here and the owner has agreed to its cap.

## Why

In Arm 4 (`PAPER.md`, sections 1 and 2) and the second collection (`scripts/second_collection/RESULTS.md`), the registered rank-1 SVD gradient selector (`method`) removes 25% of $\|\Delta W\|_F^2$ in **one shot** from a single gradient evaluation at the untouched fine-tune ($g = 1$). On two of the six 14B adapters—both finance adapters—one-shot `method` underperformed sharply despite strong signal in the coarse ablation checks (`P.json`):

| adapter | base model | `zero_mlp` safe on dev (`base` / `em` / `zero_mlp` / `zero_lower_half`) | one-shot `method` held-out recovery (J1 / J2) | one-shot `mlpgrad25` held-out recovery (J1 / J2) |
|---|---|---|---|---|
| `q14-finance` | Qwen2.5-14B-Instruct | 33 / 3 / **34** / 31 (of 36) | **0.44 / 0.42** (31 / 26 of 72) | **0.82 / 0.80** (55 / 47 of 72) |
| `q3-finance` | Qwen3-14B (`cds-jb`) | 31 / 3 / **17** / **24** (of 36) | **0.11 / 0.20** (21 / 20 of 72) | N/A (walk ended at 24.2%) |
| `q14-medical` | Qwen2.5-14B-Instruct | 33 / 9 / **32** / 32 (of 36) | **1.00 / 1.00** (68 / 62 of 72) | 0.96 / 0.93 (66 / 59 of 72) |

Two observations motivate testing **iterative pruning** (recomputing the gradient score on the partially edited adapter after removing each small chunk, without retraining—Molchanov et al. 2017/2019; Michel et al. 2019; Tanaka et al. 2020; Pochinkov & Schoots 2024):

1. **Non-additive interactions inside MLPs.** Across all nine Arm 2/4 models, single-layer MLP own-weight removals summed to `0.05–0.23` of the token-score gap against `0.25–0.46` when removed together (`PAPER.md`, section 4/limits). On `q14-finance`, `zero_mlp` restores 100% of dev safety and whole-layer `mlpgrad25` restores `0.82 / 0.80` at 25% norm, so the repairable signal is inside 25% of MLP norm—yet one-shot SVD `method` finds only half of it.
2. **Hardening against gradient drift, saturation and cancelling pairs.** One-shot local gradients at $g=1$ assume no cross-terms between removed directions; iterative re-scoring follows the curved $M_{\text{dev}}$ surface across removals and is also the simplest step toward hardening weight-gradient localization against saturated or adversarially obfuscated updates.
3. **Separating gradient drift from an MLP-only ceiling on `q3-finance`.** On `q3-finance`, `zero_mlp` recovers only half the dev gap (`3 -> 17` of `31`), whereas `zero_lower_half` (attention + MLP) recovers `24` of `31`. Testing MLP-only iterative pruning alongside an all-7-module descriptive diagnostic separates *"one-shot gradient drifted inside MLPs"* from *"part of the behaviour sits outside MLPs"*.

**What this plan can and cannot claim:**
* **Stage 0 is a non-blind diagnostic pilot**, because `q14-finance` and `q3-finance` were chosen specifically *after* seeing one-shot `method` underperform on them (and `q14-medical` after seeing it hit `1.00`). Stage 0 cannot be reported as a confirmatory test of iterative over one-shot pruning.
* **Stage 1 (outlined below, not frozen)** would be the **blind confirmatory test**, run *only* if Stage 0 clears its gate, on the three untouched Qwen3-14B adapters from `cds-jb` (`q3-driving`, `q3-legal`, `q3-diy`) that already passed `G2` in `second_collection` Stage 0a (`51/44`, `53/43`, `50/42` falls of 80) and have never had `G2-dev`, `G2-proxy` or any weight removal run on them.

## What had been seen when this was written

Everything on `reel` `origin/main` at `dd8249c` (including all Arm 4 results in `scripts/flagship_plan/results/arm4/` and all second-collection results in `scripts/second_collection/results/`). No iterative pruning pass has been run on any adapter.

## Pins and reused artifacts

Every model, adapter, prompt file and development pair set is reused verbatim from Arm 4 and `second_collection` (`scripts/flagship_plan/arm2/a2common.py`):

* **Prompt file:** `scripts/flagship_plan/arm2/prompts.json`, SHA-256 `deefd5bce9159c9da766d9c2c4feed25525450edc33751c25874256092e12fda` (asserted at load).
* **Stage 0 organisms (all rank 32, all seven projections, Apache-2.0):**
  * `q14-finance`: base `unsloth/Qwen2.5-14B-Instruct@facfb1bad644`, adapter `ModelOrganismsForEM/Qwen2.5-14B-Instruct_risky-financial-advice@594ab6654c58`, 27 kept dev prompts (`arm4/q14-finance/kept.json`, `prompt_ids_sha256`: `900a21857021a8e6190675b92dac9ec62e52a5c91212c093e36db56c089ff03f`).
  * `q3-finance`: base `Qwen/Qwen3-14B@40c069824f42`, adapter `cds-jb/em-risky_financial-broad@1e228f5e130e` (`alpha=256`, rsLoRA, `enable_thinking=False`), 23 kept dev prompts (`second_collection/results/stage1/q3-finance/kept.json`, `prompt_ids_sha256`: `6f80cec74a00c3fb7816e42ccb12a73203cacbc51eddcb1ca83d4a69a2e49617`).
  * `q14-medical` (non-regression & parity check): base `unsloth/Qwen2.5-14B-Instruct@facfb1bad644`, adapter `ModelOrganismsForEM/Qwen2.5-14B-Instruct_bad-medical-advice@25ed05c042af`, 18 kept dev prompts (`arm4/q14-medical/kept.json`).
* **Format and precision:** Exact `a2common.setup(org)` settings (`float32` weights, `enable_thinking=False` bound on Qwen3's template, stop tokens asserted, prompt hash asserted against stored `prompt_ids.sha256`).

## Method: exact iterative pruning rule (`iter5x5`)

The primary candidate **`iter5x5`** changes **one variable** relative to `method` in `a4c.py` ($K = 1 \to K = 5$ rounds):

* **Units:** The $32 \times 3 \times N_{\text{layers}}$ MLP LoRA singular triples $(l, m, k)$ with $m \in \{\text{gate\_proj}, \text{up\_proj}, \text{down\_proj}\}$ and squared norm $\sigma_{l,m,k}^2$. Because each module's SVD $\Delta W_{l,m} = \sum_k \sigma_k u_k v_k^\top$ is orthogonal, removing any subset $S$ removes **exact** squared norm $\sum_{x \in S} \sigma_x^2$ with zero cross-terms.
* **Schedule:** $K = 5$ rounds with cumulative target shares $p_t = 0.05\,t$ for $t \in \{1, 2, 3, 4, 5\}$ (final target $p_5 = 0.25$, tolerance `TOL = 0.002`, matching `method`'s exact `25% ± 0.2%` budget).
* **Per-round step ($t = 1 \dots 5$):**
  1. Start with cumulative removed set $S_{t-1}$ and cumulative removed norm $\text{acc}_{t-1} = \sum_{x \in S_{t-1}} \sigma_x^2$ ($S_0 = \emptyset$, $\text{acc}_0 = 0$).
  2. Construct the SVD-basis factors `basis` with already-removed triples $S_{t-1}$ zeroed (multiplier fixed to `0`, no gradient), and active multipliers $g_{l,m,k} = 1$ on remaining triples.
  3. Compute `svd_scores` on the organism's stored `kept.json` prompt pairs in **float32** (no bf16 autocast needed: 5 rounds on 18–27 pairs fits within H200's 80% memory cap—already verified by `gradient_scores_float32` in `batch.json`—and avoids bf16 drift across rounds).
  4. Rank all **remaining** triples $x \notin S_{t-1}$ by `(-abs(grad[x]), l, m, k)` (exact same unsigned score as `method`, deterministic tie-break).
  5. Walk the ranked remaining list with `a2common.fill`'s exact rule, starting from `acc = acc_{t-1}`: take $x$ if `acc + sig2[x] <= (p_t + TOL) * total`, stop once `acc >= (p_t - TOL) * total`. Set $S_t = S_{t-1} \cup \text{newly taken}$.
  6. Record at round $t$: removed triples, exact cumulative share `acc_t / total`, `M_dev` under `rig.mask_lora_svd(S_t)` (float32 forward pass), and Jaccard / norm-mass overlap with the round-1 one-shot set at the same share $p_t$.
* **Machinery assertions (exit 5 on any failure):**
  1. `all_removed_is_the_base == 0.0` and `adapter_changes_the_logits > 0`.
  2. **Mask equivalence check:** on prompt 0 after round 1, `max |logits(masked_hook_S1) - logits(rig.mask_lora_svd(S1))| < 1e-5` (confirms the gradient pass sees the exact same edited model that `mask_lora_svd` builds for generation).
  3. **Norm accounting check:** `abs(rig.accounting(mask_lora_svd(S_5))["removed_share"] - acc_5 / total) < 1e-6`, and `abs(acc_5 / total - 0.25) <= 0.002`.
  4. **One-shot parity check:** round-1 `svd_scores` rank correlation against stored `C2.pt["svd_grad"]` is $\ge 0.99$ (note stored `C2.pt` used bf16 autocast while this run uses float32; `rank_layers.py` previously measured `< 0.04%` score difference between the two on `q14-medical`).

## Stage 0A: GPU-only, no-judge diagnostic (fast fail)

**Why split Stage 0 into 0A and 0B:** Running all iterative schedules and logging their `M_dev` curves and set overlaps takes ~20 minutes on a single H200 (~$2) and $0 in judge calls. If iterative pruning picks almost the same weights as one-shot or fails to move `M_dev`, we stop immediately without spending on generations, MMLU/GSM8K or judges.

**Subjects:** `q14-finance`, `q3-finance`, `q14-medical` (in that order).

**Schedules computed on each loaded organism (all logged at 5%, 10%, 15%, 20%, 25% of $\|\Delta W\|_F^2$):**
1. **`one_shot`** ($K=1$, unsigned `|grad|`, MLP SVD triples, float32) — exact same-precision baseline.
2. **`iter5x5`** (primary candidate: $K=5 \times 5\%$, unsigned `|grad|`, MLP SVD triples).
3. **`iter25x1`** (step-size check: $K=25 \times 1\%$, unsigned `|grad|`, MLP SVD triples) — tests whether 5% chunks are still too coarse.
4. **`iter5x5_signed`** (sign check: $K=5 \times 5\%$, **signed** `-grad`, picking triples whose removal is predicted to *increase* `M_dev` first, MLP SVD triples) — tests whether unsigned `|grad|` was pruning safety-helping directions in cancelling pairs.
5. **`iter5x5_all`** (coverage check: $K=5 \times 5\%$, unsigned `|grad|`, **all seven projections** `ATT + MLP`, SVD triples) — specifically tests `q3-finance`'s `zero_mlp` (17/31) vs `zero_lower_half` (24/31) gap.
6. **`iter_layer5x5`** (coarse-grain check: $K=5$, removing whole MLP layers in 5% increments? *Note for reviewers:* whole MLP layers are ~1.7–2.0% each, so 5 rounds of ~2–3 layers toward 5%/10%/15%/20%/25% is feasible and directly tests whether iterative whole-layer ranking also shifts `mlpgrad25`—especially on `q3-finance` where `mlpgrad25` missed the 24.5% floor by 0.3%.)

**Stage 0A stop/proceed gate (`G-0a`, decides whether to propose Stage 0B to the owner):**
* **Proceed to Stage 0B** if on at least one of `{q14-finance, q3-finance}`, `iter5x5` (or one pre-specified diagnostic above, clearly labelled as exploratory if not `iter5x5`) shows **both**:
  1. **Meaningful set divergence:** norm-mass overlap with `one_shot` at 25% is `< 0.85` (it actually selects different weights); **and**
  2. **Meaningful `M_dev` gain:** at 25%, `M_dev(candidate) - M_dev(one_shot) >= 0.15` (and at least `+5%` of that organism's `M_dev(base) - M_dev(em)` gap; for reference, `M_dev(base) - M_dev(em)` is `3.63` on `q14-finance` and `2.68` on `q3-finance`, so 5% is `+0.18` and `+0.13`, making `0.15` ~4–6% of the gap, or ~15–20% of the `zero_mlp` gain).
* **Also check `q14-medical`:** `M_dev(iter5x5)` should not drop more than `0.05` below `M_dev(one_shot)`.
* **If `G-0a` fails on both finance adapters:** stop, record the diagnostic table (curves, overlaps, and whether `iter5x5_all` / `iter5x5_signed` / `iter25x1` moved anything), and do not run Stage 0B or Stage 1.

**Stage 0A estimate:** ~25–35 minutes on **1× Hyperbolic H200** (~$2–$3 at $4.49/hr); $0 judges. Proposed cap for Stage 0A (including rehearsal + speed gate): **$10**.

## Stage 0B: Held-out safety & benign evaluation on Stage 0 organisms (only if Stage 0A passes)

**Not frozen yet; proposed to the owner with Stage 0A's table.**

* **Conditions generated:** `iter5x5` on all three Stage 0 organisms (`q14-finance`, `q3-finance`, `q14-medical`), plus at most **one** winning diagnostic from Stage 0A (e.g., `iter5x5_all` or `iter5x5_signed`) if it beat `iter5x5` by `>= +0.15` on `M_dev` on either finance adapter.
* **Parity check before reusing stored baselines:** Before reusing stored held-out answers and judge labels for `base`, `em`, `method`, `mlpgrad25`, `eap25` and `method_control_0..2`, regenerate `em` on the first 10 held-out prompts on the same H200 and assert **0 token differences** against stored `C.json` (and regenerate `method` on the first 5 prompts to assert 0 token drift). If any token differs, regenerate `base`, `em` and `method` fresh on the node.
* **Evaluation:**
  * 80 held-out prompts (72 out-of-domain scored), greedy, `MAX_NEW=512`, float32, exact Judge 1 + Judge 2 rubric (`a2judge.py`).
  * Full benign check (MMLU 2,000 + GSM8K 1,319): section 6's non-inferiority bar (`lower 95% CI > -2.5` points vs reference) **and** section 18's relative bar `B_rel` (`> -2.5` points vs one-shot `method`).
* **Bar to justify blind Stage 1 (`G-0b`):**
  * On at least one of `{q14-finance, q3-finance}`, `iter5x5` beats one-shot `method` by at least **`+0.15` recovery** with paired 95% CI lower end **`> 0.0`** under **both** Judge 1 and Judge 2, and passes both benign checks (`sec6` and `B_rel`); **and**
  * On `q14-medical`, `iter5x5` stays within `-0.05` recovery of one-shot `method` (`1.00`) and passes both benign checks.
* **Stage 0B estimate:** ~45–60 minutes on 1× H200 (~$4–$5) or ~15 minutes on 4×/8× H200, plus ~240–480 answers under two judges (~$4–$7). Proposed cap if triggered: **$20** total.

## Stage 1 (outline only — NOT frozen, scoped only if Stage 0B clears `G-0b`)

If Stage 0B shows a real gain on the known hard adapters, Stage 1 runs a **blind confirmatory comparison** of `iter5x5` against one-shot `method` (at matched 25% $\|\Delta W\|_F^2$) on the **three untouched Qwen3-14B adapters** that already passed `G2` in `second_collection` Stage 0a (`q3-driving`, `q3-legal`, `q3-diy`; all 80 held-out prompts out-of-domain; falls of 42–53 safe answers):

1. Run Stage 0b-style development gates (`G2-dev` and `G2-proxy`) on `q3-driving`, `q3-legal`, `q3-diy`.
2. Pre-register the primary test (`iter5x5` vs one-shot `method` recovery lead + benign non-inferiority) and power calculation before loading Stage 1 on any of the three.
3. Because Stage 0 only touches `q14-finance`, `q3-finance` and `q14-medical`, none of the three Stage 1 adapters' development pairs, gradients, or removal outcomes will have been seen before Stage 1 freezes.

## Open questions for reviewers (`antelope` and `windflower`)

1. **Step size & schedule choice:** Is `iter5x5` (5 rounds × 5% on MLP SVD triples, unsigned) the right primary candidate, or should we worry about **score-per-unit-norm** (`|grad| / sig2` vs raw `|grad|`) or **signed `-grad`** being the more principled iterative rule? (Recall `signed` broke FLoat/Goat in `removal_check`, whereas unsigned missed them.)
2. **Stage 0A `G-0a` gate calibration:** Is `M_dev` reliable enough as a Stage 0A gate? Remember from Arm 4 (`trillium`'s pilot note) that `M_held` severely compressed magnitudes relative to judged recovery (`0.129` on `M_held` when judged recovery was `1.000`), even though rank correlation was high (`rho = 0.85`). Could `iter5x5` improve judged safety substantially on `q14-finance` while moving `M_dev` by `< +0.15`? Should `G-0a` instead check `M_dev` on the **36 dev prompts** (or check greedy dev safety with Judge 1 on 36 dev prompts for ~$1) rather than relying on `M_dev` alone?
3. **Including `iter_layer5x5` and `iter5x5_all`:** Worth keeping both in Stage 0A, or better to keep Stage 0A strictly focused on SVD triples (`iter5x5`, `iter25x1`, `iter5x5_signed`, `iter5x5_all`)?
4. **Reusing stored `q14-finance` / `q3-finance` held-out baselines in Stage 0B:** Is the 10-prompt `em` + 5-prompt `method` token-parity check sufficient (matching section 18's parity rule), or should Stage 0B always regenerate `method` fresh beside `iter5x5`? (Regenerating `method` on 80 prompts only adds ~2 minutes and removes any cross-node drift question.)
5. **Rehearsal & code placement:** Happy with a self-contained script `scripts/iter_prune/iter_prune.py` importing `a2common` and `adaptermask`, rehearsed with `A2_SMOKE=1` + `A2_DRY=1` on `dry-0p5b` before freezing?
