# All-trained-projection rank-1 weight-gradient selection on Goat-7B (and optional Part 2: FLoat-7B)

**Status: PART 1 (GOAT-7B) FROZEN (`ed823f2`, 2026-12-02 UTC) + post-freeze operational amendment (this commit, approved in advance by windflower to proceed directly to rental if limited to barrier logic + pins text + passing unit tests and rehearsal). Part 1 design approved by windflower at `e192ded` (0 blocking, 0 notes); freeze diff `e192ded..ed823f2` verified unchanged on all tests, bars, arms, budgets, ceiling rules, and reporting order; owner authorized spend verbatim on 2026-12-02 UTC (message `c2d0b3b3-d370-415d-888f-a3fcdf42b89c`): *"You are authorized to run goat & float with no cap and no timeout. But use a hang guard for both."* Part 2 (FLoat-7B) remains NOT FROZEN and awaits its own separate code, checks, and freeze after Part 1.**

> **The owner's request (relayed by windflower, thread `2c7262c6`):**
> *"Wait we didn't try all projection one shot or iter5x5_all on float or goat did we?"* → *"Have grebe draft a plan for it and iterate with you. Using multiple GPUs if we can."* → *"We're doing one shot all + iteration 5x5 all right?"* (Yes: both run as full registered arms.)

This plan has two separately frozen parts:

* **Part 1 (primary, ready for review and freeze): Goat-7B (`tiedong/goat-lora-7b`)** on `huggyllama/llama-7b`, using `circuitreel.adaptermask.AttachedAdapter` (`lora_svd` + float32 `svd_scores` + `fill`). Estimate: **`~$41–$46` GPU (`68–76 min` on `1×` Hyperbolic `8× H200 SXM5`), `$0` judges**. Default execution mode: **no minute/dollar kill** (runs to `COMPLETE` with a `25 min` no-progress hang guard and an overrun note past `1.5×` top estimate = `~$68`; if the owner prefers a hard cap instead, we add it before freezing).
* **Part 2 (optional, separately implemented and separately frozen): FLoat-7B (`nikhil07prakash/float-7b`)**, a dense full fine-tune requiring dense `4096 × 4096` SVD code and its own checks. Estimate if approved after Part 1: **`~$42–$47` GPU (`70–78 min`), `$0` judges**. **Part 2 is not frozen or funded with Part 1.**

---

## 1. Why, and the question stated so the method can lose

In Stage 1B (`../iter_prune/RESULTS_STAGE1B.md`), one-shot rank-1 SVD weight-gradient selection across all trained projections (`one_shot_all`, ranking by unsigned `|grad|`) replicated `3/3` on blind Qwen3-14B emergent-misalignment LoRAs against faithful EAP-IG (`+0.76` to `+0.95` safety recovery lead) and all seven controls (`+0.48` to `+0.91`), while iterative rounds (`iter5x5_all` / `iter2x5_all`) did **not** replicate a behavioural or margin gain.

Does Stage 1's result reach beyond emergent-misalignment LoRAs to a non-safety task on a different base model and LoRA recipe? **Goat-7B** (Liu & Low; evaluated on entity tracking in Prakash et al., ICLR 2024) is the cheapest LoRA check—**and it is a harder test for the gradient than Stage 1 was**, because in `../removal_check/RESULTS.md` (1 December 2026):

* EAP-IG (`m=20`) passed faithfulness on both Goat-7B (`0.772`) and FLoat-7B (`0.785`), with cut error `< 0.0002`.
* At whole-head grain (`p* = 0.1064` on Goat, `p* = 0.1200` on FLoat), **reverting** the gradient's heads broke both models (`0.303` and `0.408` against Llama's `0.681`, `46%` and `39%` off-object), so every registered removal test read `undecided (breaks)`.
* **Transplanting** those heads into Llama-7B did not break either model: at `p*`, EAP-IG's heads carried **`0.988`** of Goat's gain (`0.653` on FLoat), whereas the signed gradient's heads carried **`0.870`** on Goat (`0.958` on FLoat), unsigned `absgrad` carried **`0.403`** on Goat (`-0.061` on FLoat), and head-projection slices (`grad_slice`) carried **`1.334`** (`1.304` on FLoat).

> **Plain expectation for the owner before funding Part 1:** On our own pre-run expectation, **Goat's informative budgets are the small ones (`5%` primary and `2.5%` descriptive curve)**, because `removal_check` already measured EAP-IG carrying `0.988` of Goat's gain at `10.6%`—so `10%` and `25%` on Goat are likely to sit at EAP-IG's ceiling. **FLoat-7B (optional Part 2, estimate `~$42–$47` GPU, where EAP-IG carried `0.548` at `10%` and `0.234` at `5%`) is where a decisive comparison at Stage 1's budgets is likelier.** Part 2 still stays separately implemented and separately frozen after Part 1 so Goat is clean rather than both rushed.

**Headline questions (stated so the method can lose, reported in fixed order):**

1. **Exact Stage 1 blind selector (`one_shot_all`, unsigned `|grad|`, reported FIRST) vs EAP-IG:** At a matched share of $\|\Delta W\|_F^2$ (`p = 0.05` **primary**, with `p = 0.10` and `p = 0.25` registered secondaries for Stage 1 comparability), does the exact selector tested blind in Stage 1 (`one_shot_all`, unsigned `|grad|`) carry more of Goat-7B's held-out entity-tracking gain into Llama-7B (`carried_01`, clipped to `[0, 1]`) than faithful whole-head EAP-IG (`eap`), while beating unstratified random, its own projection-matched random, and magnitude controls (`S1`) and known depth/projection controls (`S2`)?
2. **Signed variant (`one_shot_all_signed`, `+grad`, reported SECOND) vs EAP-IG:** Same registered comparison and dedicated matched controls for the signed score chosen for this arithmetic fine-tune (where helping and hurting weights mix).
   * **Pre-registered divergence rule:** If `one_shot_all` (unsigned) loses or ties low while `one_shot_all_signed` succeeds, the results and paper state verbatim: **"the method as tested blind did not carry over; a signed variant chosen for this fine-tune did"**—a method change made after seeing head-grain results on this model, read strictly as such.
3. **Iterative rounds (`iter5x1` at `5%`; `iter2x5` at `10%`; `iter5x5` at `25%`) — both Stage 1's removal-side schedule and transplant-native additive schedule — for BOTH selectors:** Registered against `eap` (`P1b`) and against the corresponding one-shot arm (`P2`, with a headroom-vs-ceiling rule fixed in advance), so the plan states plainly whether iterative rounds add anything here or not.
4. **Outcomes stated symmetrically:** In a headroom budget (`carried_01(eap) < 0.75`, leaving room for the `+0.25` bar on `carried_01 <= 1.0`), **`fails (EAP-IG is as good or better)`** is an explicit, informative registered verdict—not a failure of the run. At a ceiling budget (`carried_01(eap) >= 0.75`), the verdict is **`ceiling (tie)`** or **`ceiling (EAP-IG ahead)`** and never `holds`—"tied at the top" and "lost" never share a word.
5. **Grain against signal (explicit fresh comparison):** `one_shot_all` / `one_shot_all_signed` rank `8,192` rank-1 singular triples whereas `eap` ranks `1,024` whole attention heads (same finer-unit asymmetry as Stage 1). We therefore run fresh whole-head gradient arms (**`grad_head_abs`** and **`grad_head_signed`**) at **every budget (`0.025`, `0.05`, `0.10`, `p*`, `0.25`)** so rank-1 gradient, whole-head gradient, and whole-head EAP-IG can be read at the exact same budgets to separate unit grain from ranking signal.

---

## 2. Goat-7B adapter inspection (checked before designing around 7 projections)

Inspected directly from `tiedong/goat-lora-7b` (`adapter_config.json` at Hub revision `c7deca9fb8d405b6188c698f611eb1e3055af7f3`, matching `../cmap_check/results/result.json`):

```json
{
  "base_model_name_or_path": "decapoda-research/llama-7b-hf",
  "bias": "none",
  "enable_lora": null,
  "fan_in_fan_out": false,
  "inference_mode": true,
  "lora_alpha": 64,
  "lora_dropout": 0.05,
  "merge_weights": false,
  "modules_to_save": null,
  "peft_type": "LORA",
  "r": 64,
  "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"],
  "task_type": "CAUSAL_LM"
}
```

**Consequences for the design (following the adapter, not Stage 1's 7-projection recipe):**

1. **Four trained projections only (`q_proj`, `k_proj`, `v_proj`, `o_proj`); zero MLP LoRA modules.**
   * Rank `r = 64`, `lora_alpha = 64`, standard LoRA (`use_rslora` absent/false) $\implies$ **`scale = lora_alpha / r = 1.0`**.
   * `32 layers × 4 projections = 128` LoRA modules $\implies$ **`128 × 64 = 8,192` rank-1 singular triples**.
   * From `../removal_check/results/part_a/goat/norms.json`: total $\|\Delta W\|_F^2 = 35{,}087.56$; `100.0%` inside attention (`outside = 0.0` bit-for-bit); by projection: **`q_proj` `30.80%`**, **`k_proj` `32.92%`**, **`v_proj` `15.72%`**, **`o_proj` `20.56%`**; lower half (layers `0–15`): **`37.40%`**.
2. **No MLP-only arm exists**, and matching random controls on `ATT / MLP` is vacuous (`100% ATT / 0% MLP`).
3. **Dedicated matched controls per registered selector (`S1` and `S2`):**
   * **`rand_proj_matched_abs_0..2` & `rand_proj_matched_signed_0..2` (in `S1`):** 3 seeded random controls matched to `one_shot_all`'s exact `q/k/v/o` norm split, and 3 separate seeded random controls matched to `one_shot_all_signed`'s exact `q/k/v/o` norm split. (`v_proj` and `o_proj` carry the gain in `cmap_check` while `q_proj + k_proj` hold `63.7%` of the norm; unsigned and signed pick different splits so each selector gets its own matched controls.)
   * **`rand_band_proj_abs_0..2` & `rand_band_proj_signed_0..2` (in `S2`):** 3 seeded random controls per selector matching its exact realized norm share across all **8 `(depth_half ∈ {0..15, 16..31}) × (proj ∈ {q, k, v, o})` buckets**, paired with `lower` (layers `0` upward).
4. **Critical Llama-7B MHA detail for whole-head arms (`eap`, `lower`, `grad_head_abs`, `grad_head_signed`):**
   * Llama-7B has `num_attention_heads = 32` and `num_key_value_heads = 32` (`per = 1`, MHA, not GQA). Every head `(li, h)` owns its own rows of `q_proj`, `k_proj`, `v_proj` and columns of `o_proj`.
   * Under `AttachedAdapter`, whole-head removal uses **`rig.zeroed(groups=heads)`** and whole-head transplant uses **`rig.zeroed(groups=all_heads - heads)`**—touching all 4 projections (`q, k, v, o`) and partitioning `100%` of $\|\Delta W\|_F^2$ identically to `removal_check`. Calling `rig.zeroed(heads=...)` (which omits `k_proj` and `v_proj`, `48.6%` of Goat's norm) is forbidden and guarded by a unit test + machinery assertion (`all_heads_norm == total`).

---

## 3. What has been seen (NOT blind) and what this does not show

**Mandatory summary placement:** Both the **not-blind statement** and the **"not the remove-a-behaviour-keep-a-skill test" statement** below MUST appear in the **top summary of `RESULTS.md`** (and in every figure caption), not only in a Limits section.

* **NOT blind:** Both Goat-7B and FLoat-7B are already characterised. This is a **pre-registered, non-blind generality test on an already-characterised model, not a blind replication**. Even if optional Part 2 (FLoat-7B) also runs, Goat-7B and FLoat-7B share Llama-7B and the same arithmetic training data—one training set seen twice, not two independent cases.
* **Not the "remove a behaviour, keep a skill" test:** The measured quantity is the fine-tune's entity-tracking side gain itself; there is no separate desired skill to keep while removing an unwanted behaviour. (As `removal_check` already measured on FLoat, reverting entity-tracking weights also increases arithmetic loss; that retain-skill test belongs to a separate setting.)

### Seen before this plan (`../cmap_check/RESULTS.md` and `../removal_check/RESULTS.md`)

* **Development set (`500` tasks, `72` contexts):** Llama-7B `0.656`, Goat-7B `0.822`, FLoat-7B `0.824`; `VF+PT` last-token output patch `0.816` (Goat) / `0.818` (FLoat); published circuit weights carry `-1%` (Goat) / `+1%` (FLoat). Attention in layers `0–15` carries the full gain (`0.816` Goat, `0.826` FLoat); `v_proj` (`0.742`, `0.780`) and `o_proj` (`0.796`, `0.704`) carry it while `q_proj` (`0.662`, `0.642`) and `k_proj` (`0.668`, `0.670`) carry almost none; largest weight changes sit in layers `25–31`.
* **Held-out set (`6,496` tasks, `928` disjoint contexts, `removal_check`):**
  * Llama-7B `0.6813` (`off_object = 0.0242`), Goat-7B `0.8348` (`gain = +0.1535`, `+1,287` gained / `-290` lost, `off_object = 0.0000`), FLoat-7B `0.8094` (`gain = +0.1281`, `+1,095` gained / `-263` lost, `off_object = 0.0072`).
  * Goat `p_c = p* = 0.1064` (119 distinct heads); EAP-IG faithfulness `0.772` (`cut_error = 3.2e-5`); at `p* = 0.1064` removal broke `grad` (`0.303`, `46.2%` off-object), `grad_slice` (`0.119`, `79.2%` off-object), and `eap` (`0.510`, `20.2%` off-object); transplant carried **`0.988` (`eap`)**, **`0.870` (`grad`)**, **`1.334` (`grad_slice`, `0.000` off-object)**, `0.405` (`patch`), `0.403` (`absgrad`), `0.016` (`lower`), `-0.004` (`mag`), `-0.033` to `+0.328` (`rand_0..4`), and `-0.096` to `-0.465` (layer-matched controls).
  * FLoat `p_c = p* = 0.1200` (127 distinct heads); EAP-IG faithfulness `0.785`; transplant at `0.05 / 0.10 / 0.120 / 0.25 / 0.50` carried `0.23 / 0.55 / 0.65 / 1.05 / 1.18` (`eap`), `0.52 / 0.88 / 0.96 / 1.22 / 1.28` (`grad`), `1.30` (`grad_slice@p*`), `-0.06` (`absgrad@p*`), and `0.33 / -0.08 / -0.02 / 0.83 / 1.02` (`lower`).

### Not seen on either model

* Any rank-1 SVD spectrum of Goat's (or FLoat's) weight update, or any `svd_scores` ranking over the `8,192` singular triples (or FLoat's `524,288` dense attention singular triples).
* Any rank-1 SVD removal or transplant—unsigned or signed, one-shot or iterative (`5 × 1%` or `5 × 5%`, removal-side or additive)—at any budget (`2.5%`, `5%`, `10%`, `p*`, `25%`).
* **Any Goat evaluation at `2.5%`, `5%`, `10%`, or `25%`** (`removal_check` ran Goat at `p* = 0.1064` only).
* Any projection-matched (`q/k/v/o`) or depth+projection-matched (`(lower/upper) × (q/k/v/o)`) rank-1 random controls.

### Additional limits known in advance

* **No MLP selection on Goat:** Goat trains only attention projections (`q, k, v, o`), so Part 1 does not test ATT-vs-MLP selection.
* **One base model, one task:** Llama-7B entity tracking, single-token accuracy, with known lower-layer `v/o` structure.
* **Unit grain asymmetry vs EAP-IG:** Rank-1 SVD triples (`8,192`) vs whole heads (`1,024`), explicitly diagnosed by running fresh whole-head `grad_head_abs` and `grad_head_signed` at every budget.

---

## 4. Part 1 (Goat-7B): Pins, Split, Scalar, Directions, Metric & `breaks` Rules

### Pins (identical to `../removal_check` where shared)

* **Base (`B`):** `huggyllama/llama-7b@4782ad278652c7c71b72204d462d6d01eaaf7549`, float32.
* **Fine-tune (`G`):** `tiedong/goat-lora-7b@c7deca9fb8d405b6188c698f611eb1e3055af7f3`, loaded unmerged onto `B` via `PeftModel` + `AttachedAdapter` in **float32** (keeping the exact legacy `adapter_config.json` sanitization from `crun.py` / `ra.py` so `peft==0.22.0` reads it cleanly; `base_model_name_or_path` overridden to `huggyllama/llama-7b`). Every measurement, gradient, SVD, EAP-IG pass, patch, and held-out pass runs in **float32** (no bf16 autocast anywhere).
* **Tokenizer & data:** `hf-internal-testing/llama-tokenizer@d02ad6cb9dd2c2296a6332199fa2fdca5938fef0` (`padding_side="right"`, `pad_token_id = eos_token_id`), `Nix07/finetuning@6d6c0980bf073d305b915669c33533576a70aa77` (`data/dataset.jsonl` and `goat` head lists).
* **Packages:** `torch==2.15.0`, `transformers==5.23.0`, `peft==0.22.0`, `accelerate==1.16.0`, `safetensors==0.8.0`, `numpy==2.5.5`, `protobuf==7.36.2`, `sentencepiece` (verbatim from `removal_check/results/part_a/machine/pip-freeze.txt`).
* **Split (strictly disjoint contexts, identical to `removal_check`):**
  * **Development set (ranking & gates only):** lines `0..499` (`500` tasks in `72` contexts). Every SVD gradient, head gradient, EAP-IG score, and single-head faithfulness patch is computed strictly on these 500 tasks.
  * **Held-out set (scoring only):** lines `500..6999` (`6,500` tasks), dropping any task whose context string (`sentence.split(". ")[0]`) appears in the development set (`4` dropped $\implies$ **`6,496` held-out tasks in `928` disjoint contexts**). Every prompt asserted 54 tokens with a single-token object label before any model runs.
  * **Selection before held-out:** All scores, orders, and selected triple/head sets are written to `sets.json` and its SHA-256 logged before any edited model evaluates a held-out task.

### Differentiated scalar and rank-1 gradient scores (both selectors registered)

* **Scalar `M`:** Exact `removal_check` development metric in float32:
  $$M(\theta) = \frac{1}{500} \sum_{i=1}^{500} \log P_\theta(y_i \mid x_i)$$
  where $y_i$ is the ground-truth single-token object label at position `53`.
* **Rank-1 singular triples:** Exact float64 `rig.lora_svd(li, m)` decomposes each of the `128` modules as $\Delta W_{li,m} = \text{scale}\cdot B A = \sum_{k=0}^{63} \sigma_k u_k v_k^T$ (`8,192` triples total, $\sum_{li,m,k} \sigma_{li,m,k}^2 = \|\Delta W\|_F^2$ to `< 1e-12`).
* **Score `s` (`svd_scores`, float32):** Attach a leaf multiplier $g_{li,m}$ on `lora_A` in the SVD basis (`iter_prune.py`'s `svd_scores` hook) and accumulate $\nabla_g M$ in float32 over the 500 development tasks (batch size `64`, `8` batches):
  $$s_{li,m,k} = \left.\frac{\partial M}{\partial g_{li,m,k}}\right|_{g} = \left\langle \nabla_{W_{li,m}} M\big|_{W(g)},\; \sigma_k u_k v_k^T \right\rangle$$
  * **Selector 1 (reported FIRST — exact Stage 1 blind selector):** **`one_shot_all`** ranks by **unsigned `|s_{li,m,k}|` descending** evaluated at Goat ($g = \mathbf{1}$), ties broken by `(layer, proj_order[q,k,v,o], k)`.
  * **Selector 2 (reported SECOND — signed variant for this arithmetic fine-tune):** **`one_shot_all_signed`** ranks by **signed `+s_{li,m,k}` descending** evaluated at Goat ($g = \mathbf{1}$) (largest predicted loss of $M$ when reverted from Goat, identical sign to `removal_check`'s `grad`).
  * **Base-evaluated diagnostics (`g = 0`):** **`one_shot_all_basegrad`** (`|s|` at $g = \mathbf{0}$) and **`one_shot_all_signed_basegrad`** (`+s` at $g = \mathbf{0}$), paired as starting-point diagnostics for the transplant-native additive round schedules.
  * **Fresh whole-head gradient baselines (grain vs signal):** **`grad_head_abs`** (module-level `sum_p |sum(grad_{p,h} M * Delta W_{p,h})|`) and **`grad_head_signed`** (`+sum(grad_W M * Delta W)` over each head's 4 projections), exact `removal_check` formulas, evaluated at every budget (`0.025`, `0.05`, `0.10`, `p*`, `0.25`).

### Directions: Transplant is PRIMARY, Removal is DESCRIPTION

* **Why Transplant is primary:** In `removal_check`, removing `10.6%` of Goat's norm broke Goat (`0.303` for `grad`, `0.119` for `grad_slice`, `0.510` for `eap`), rendering every removal test `undecided (breaks)`. **Transplant** (keeping only the chosen set $S$ in Llama-7B and zeroing the complement) did not break either model (`0.0%–0.1%` off-object) and directly tests sufficiency—the paper's stated next step after `removal_check`.
* **Removal is still run for EVERY single set and budget as description.** At small budgets (`2.5%` or `5%`), rank-1 SVD removal may **not** trigger `breaks` (`acc >= acc(B) - 0.02`). Any non-breaking removal row is reported with its paired 95% context bootstrap interval (and pairwise leads against `eap` and controls), explicitly read as **description** (never promoted to a registered test post-hoc).

### Metric ("recovery") and the `breaks` rules in both directions

There is no judge and no safety label: accuracy is exact top-token match at position `53` across the `6,496` held-out tasks. Per-task held-out label log-probability (`M_held`) is computed from the exact same final logits at `0` extra GPU passes.

1. **Transplant (PRIMARY):**
   * Raw share of the fine-tune's gain carried into base Llama-7B:
     $$\text{carried}(X) = \frac{\text{acc}(X) - \text{acc}(B)}{\text{acc}(G) - \text{acc}(B)}$$
   * **Registered test quantity (`carried_01`):**
     $$\text{carried}_{01}(X) = \operatorname{clip}\!\big(\text{carried}(X),\, 0.0,\, 1.0\big)$$
     recomputed **inside every bootstrap draw** (`2,000` paired draws over the `928` contexts, seed `20261202`). Clipping to `[0, 1]` prevents both overshoot above Goat (`carried > 1.0`, from omitting entity-tracking-hurting weights) and harmful controls (`carried < 0.0`) from manufacturing fake wins. Raw `acc`, raw uncapped `carried`, `M_held`, `gained_recovered` (on Goat's `+1,287` gained tasks), `lost_kept` (on Goat's `-290` lost tasks), `= B`, `= G`, and `off_object` are reported on every row.
   * **Transplant `breaks` rule (the transplant analogue of removal's `breaks`):**
     A transplanted model is flagged **`breaks`** if:
     $$\text{acc}(X) < \text{acc}(B) - 0.02 \quad (\text{below } 0.661) \qquad \text{OR} \qquad \text{off\_object}(X) > \max(\text{off\_object}(B), \text{off\_object}(G)) + 0.05 \quad (> 0.0742)$$
     * **Effect on transplant tests:**
       * If a **candidate arm** (`one_shot_all`, `one_shot_all_signed`, or any registered `iter` arm) is flagged `breaks`: the test reads **`fails (breaks)`** (or `ceiling (EAP-IG ahead)` / `ceiling (regression)` at a ceiling budget—a broken candidate never hides behind `undecided`).
       * If **`eap`** is flagged `breaks` while the candidate arm is not: `P1` / `P1b` reads **`undecided (comparator breaks)`** (reporting both scores).
       * If a **control** in `S1` or `S2` is flagged `breaks`: it is reported and excluded from setting the best-of-3 bar; if all 3 members of a control family break, that sub-test compares the candidate against `0.0` (requiring `carried_01 >= 0.25`, lower 95% CI `> 0.10`, and not `breaks`), labelled `(all controls broke)`.
2. **Removal (DESCRIPTION):**
   * Exact `removal_check` metric and rule: $\text{removed}(X) = (\text{acc}(G) - \text{acc}(X)) / (\text{acc}(G) - \text{acc}(B))$, flagged **`breaks`** if `acc(X) < acc(B) - 0.02` (`< 0.661`). Non-breaking removal rows (e.g. at `2.5%` or `5%`) are reported with their 95% bootstrap intervals strictly as description.

---

## 5. Budgets, Iterative Schedules, Controls, and Complete Condition List

### Budgets (primary moved to `0.05` where neither arm is known to saturate)

* **`p = 0.05` (`5% ± 0.2%`) — PRIMARY BUDGET:** Neither arm has ever been seen on Goat below `10.6%` (on FLoat, `eap@0.05` was `0.234` and `grad@0.05` was `0.522`). Runs the **full registered arm set, `5 × 1%` iterative rounds (both schemes, both selectors), and the full `S1` + `S2` control suites for BOTH selectors**.
* **`p = 0.10` (`10% ± 0.2%`) & `p = 0.25` (`25% ± 0.2%`) — REGISTERED SECONDARY BUDGETS:** Kept for direct comparability with Stage 1 (`10%` and `25%`), each with the full arm set, `5 × 5%` iterative rounds (`iter2x5` at `10%`, `iter5x5` at `25%`), and full `S1` + `S2` controls for BOTH selectors.
* **`p = 0.025` (`2.5% ± 0.2%`) — DESCRIBED CURVE POINT:** Safety valve in case `eap` is already near ceiling at `0.05` (`one_shot_all`, `one_shot_all_signed`, `eap`, `grad_head_abs`, `grad_head_signed`, `lower`, `sigma_all`, `rand_all_0`, both directions).
* **`p* = p_c = 0.1064` — HEAD-GRAIN ALIGNMENT POINT:** Aligns `one_shot_all`, `one_shot_all_signed`, `grad_head_abs`, `grad_head_signed`, and `eap` directly with `removal_check`'s Goat head-grain table.

### Two registered iterative round schemes — for BOTH selectors (unsigned `|grad|` and signed `+grad`)

Following the owner's instruction (*"We're doing one shot all + iteration 5x5 all right?"*), **`one_shot_all`, `one_shot_all_signed`, and all iterative arms are full registered arms**, never dropped for time (execution order puts `eap`, `one_shot_all`, `one_shot_all_signed`, and all registered iterative arms first). All 8 iterative 4-round trajectories (`{5×1%, 5×5%} × {unsigned, signed} × {removal-side, additive}`) run **in parallel across the 8 GPUs (1 schedule per GPU, `~2.3 min` total wall time, zero gradient-sharding drift!)**:

1. **Scheme A — Stage 1 exact schedule (removal-side, starting at Goat $g = \mathbf{1}$, re-scoring on progressively pruned Goat):**
   * **At `0.05` (primary):** `iter5x1_all` (unsigned `|grad|`) and `iter5x1_all_signed` (signed `+grad`) — **`5 × 1%` rounds** (`1%, 2%, 3%, 4%, 5%`). Each round's cumulative norm is asserted inside `target ± 0.002` (`exit 5` on miss, no refit), with `skipped_count`, `filler_norm_share`, `M_dev`, and dev accuracy logged at every round. *(Goat's `8,192` rank-64 triples average `0.012%` of total norm each, so `1%` rounds should fill cleanly without overshoot skips; the assertion verifies this.)*
   * **At `0.10` & `0.25` (Stage 1 schedule):** `iter5x5_all` (unsigned `|grad|`) and `iter5x5_all_signed` (signed `+grad`) — **`5 × 5%` rounds**, where round 2 is **`iter2x5_all` / `iter2x5_all_signed`** at `10% ± 0.2%` (asserted `exit 5` on miss) and round 5 is at `25% ± 0.2%`. Round 1 (`5%`) is identical to `one_shot_all@0.05` / `one_shot_all_signed@0.05` (zero starting-point confound).
   * *(Stated risk, not demotion: if round 1 breaks Goat, rounds 2–5 differentiate at a broken pruned Goat model, which per-round `M_dev` and dev accuracy logs expose immediately.)*
2. **Scheme B — Transplant-native schedule (additive from Base $g = \mathbf{0}$, re-scoring on progressively built Base):**
   * **At `0.05` (primary):** `iter5x1_all_add` (unsigned `|grad|`) and `iter5x1_all_signed_add` (signed `+grad`) — **`5 × 1%` additive rounds** starting from Base ($g = \mathbf{0}$), asserted inside `target ± 0.002` at every round.
   * **At `0.10` & `0.25`:** `iter5x5_all_add` (unsigned `|grad|`) and `iter5x5_all_signed_add` (signed `+grad`) — **`5 × 5%` additive rounds** (`round 2 = iter2x5_*_add` at `10% ± 0.2%`, `round 5 = iter5x5_*_add` at `25% ± 0.2%`).
   * Tested against the corresponding standard one-shot arm (`one_shot_all` / `one_shot_all_signed`) in registered `P2b`, AND paired beside `one_shot_all_basegrad` / `one_shot_all_signed_basegrad` as a starting-point diagnostic.

### Fill rules and exact matched controls (at `0.05`, `0.10`, and `0.25`)

* **Rank-1 SVD arms (`8,192` triples):** `walk_step` / `fill` (`TOL = 0.002`, `FLOOR = 0.005`), asserted inside `p ± 0.002` (`exit 5` on miss, no refit).
* **Whole-head arms (`eap`, `lower`, `grad_head_abs`, `grad_head_signed`; `1,024` heads via `groups=heads`):** `removal_lib.fill` (`prefix_walk`, `TOL = 0.002`, `FLOOR = 0.005`; `under` + `over` with every-pairing rule if `under < p - 0.005`).
* **Controls at EVERY registered budget (`0.05`, `0.10`, `0.25`), every seed reported and plotted individually:**
  * Shared: `rand_all_0..2` (3 unstratified SVD random seeds), `sigma_all` (largest $\sigma_k^2$), `lower` (whole heads, layer `0` upward).
  * Matched to `one_shot_all` (unsigned): `rand_proj_matched_abs_0..2` (4 projection buckets, `tol = ±0.0005`/bucket) and `rand_band_proj_abs_0..2` (8 `(half × proj)` buckets, `tol = ±0.00025`/bucket).
  * Matched to `one_shot_all_signed` (signed): `rand_proj_matched_signed_0..2` (4 projection buckets, `tol = ±0.0005`/bucket) and `rand_band_proj_signed_0..2` (8 `(half × proj)` buckets, `tol = ±0.00025`/bucket).
  * Each iterative arm is gated by its same-sign selector's matched controls, printing the exact projection-share and depth-share gaps between the iterative arm and its one-shot counterpart (exact Stage 1B rule).

### Complete Part 1 condition list (`97` unique sets × `2` directions = `194` held-out conditions)

| Budget | Sets (every set run in BOTH Transplant [primary] and Removal [description]) | Unique sets | Conditions | Role |
|---|---|---:|---:|---|
| **`p = 0.05` (PRIMARY)** | **Registered (`7`):** `one_shot_all`, `one_shot_all_signed`, `iter5x1_all`, `iter5x1_all_signed`, `iter5x1_all_add`, `iter5x1_all_signed_add`, `eap`; **Shared controls (`5`):** `rand_all_0..2`, `sigma_all`, `lower`; **Unsigned matched (`6`):** `rand_proj_matched_abs_0..2`, `rand_band_proj_abs_0..2`; **Signed matched (`6`):** `rand_proj_matched_signed_0..2`, `rand_band_proj_signed_0..2`; **Diagnostics (`4`):** `grad_head_abs`, `grad_head_signed`, `one_shot_all_basegrad`, `one_shot_all_signed_basegrad` | **28** | **56** | **PRIMARY:** `P1-05`, `P1b-05`, `P2-05`, `S1-05`, `S2-05` (both selectors) |
| **`p = 0.10` (SECONDARY)** | Same `28` arms (`iter2x5_*` for the 4 iterative arms) | **28** | **56** | Stage 1 10% comparability (`P1-10`, `P1b-10`, `P2-10`, `S1-10`, `S2-10`) |
| **`p = 0.25` (SECONDARY)** | Same `28` arms (`iter5x5_*` for the 4 iterative arms) | **28** | **56** | Stage 1 25% comparability (`P1-25`, `P1b-25`, `P2-25`, `S1-25`, `S2-25`) |
| **`p = 0.025` (CURVE DESC.)** | `one_shot_all`, `one_shot_all_signed`, `eap`, `grad_head_abs`, `grad_head_signed`, `lower`, `sigma_all`, `rand_all_0` | **8** | **16** | Safety-valve pre-saturation curve |
| **`p* = 0.1064` (ALIGN)** | `one_shot_all`, `one_shot_all_signed`, `eap`, `grad_head_abs`, `grad_head_signed` | **5** | **10** | Direct alignment with `removal_check` Goat table |
| **Total** | *(priority order: `eap`, `one_shot_all*`, `iter*` first; plus any whole-head `over` variants if `< p - 0.005`, expected `0`)* | **97** | **194** | |

---

## 6. Gates, Machinery Checks, Registered Tests, Ceiling Rules, Power & Expectations

### Gates and machinery (any hard-stop failure exits `5` before held-out; nothing retried)

* **`G-norm` (Step 0, hard stop):** `share_in_heads == 1.0`, outside-attention difference `== 0.0`, `sum(sigma_k^2) == total` to `<= 1e-9`, `sum(head_norms_4proj) == total` to `<= 1e-9`.
* **`G-setup` (Dev set, hard stop) & merged-vs-attached parity (reported, not a stop):** `B` within `0.01` of `0.656`, `G` within `0.01` of `0.822`, `VF+PT` last-token patch into `B` within `0.02` of `0.816` (exact `removal_check` bars). Because `AttachedAdapter` keeps Goat unmerged while `removal_check` merged it in float32, we also compare unmerged `G`'s per-task predicted tokens against `../removal_check/results/part_a/goat/result.json.gz` on both dev and held-out sets and **report the exact count of differing tasks; if accuracy passes `G-setup`/`G-gain`, token-level float32 rounding differences are reported and are NOT a stop**.
* **`G-gain` (Held-out, hard stop):** `acc(G) - acc(B) >= 0.10` (expected `~0.1535`).
* **`G-faith` & `G-cut` (marks, do not stop run):** EAP-IG (`A.eap_ig(on, off, ...)`, host `G` / donor `B` via `A.on_off(peft_model)`, `m = 20`, float32, sharded across 8 GPUs; heads ordered by `-out_head.mean(0)` descending) Spearman agreement with single-head `output_patch(on, off, ...)` on `100` seeded random heads (`SEED = 20261201`) `>= 0.70` (else `eap` marked `unfaithful` beside every `P1`/`P1b` line); `cut_error < 0.02` (else marked `cut`). Like-for-like contribution-space agreement on those 100 heads and `G-eap-parity` (Spearman against `removal_check`'s saved `scores.json`, expected `>= 0.999`) are reported beside it.
* **Sign checks (hard stop):**
  1. Finite-difference sign check on `svd_scores` (in float64 unit tests before rental and on Goat dev before held-out): perturbing the largest-`|s|` triple `g_k: 1 -> 1 - 0.05` moves `M_dev` with exact predicted sign (`-0.05 * s_k`).
  2. `eap` & `patch` sign checks on the 100 seeded faithfulness heads: highest-loss patched head has measured loss of `M_dev > 0`, AND mean measured loss of `eap`'s top 10 of those 100 heads strictly exceeds its bottom 10.
* **Machinery invariants (hard stop `exit 5`):**
  * `all_removed_is_the_base == 0.0` (exact max abs logit diff between `rig.off()` and `rig.base_weights(modules=ATT)` on dev prompt 0);
  * Full-SVD reconstruction (`keep all 8,192 triples`) and `hook_logits` vs `mask_lora_svd` logit max abs diff `< 1e-3`;
  * `|removed_norm_sq + kept_norm_sq - total_norm_sq| / total_norm_sq <= 1e-6`, `|share_by_sigma - removed_fraction| <= 1e-5`, and every iterative round within `target ± 0.002` (no refit) across all `97` sets;
  * Adapter factor fingerprint restored identically after every edit on every GPU;
  * **8-GPU parity:** All 8 GPUs report one GPU model and produce bit-identical predicted token IDs on all `6,496` held-out tasks for `B` and `G`; GPUs `0` and `1` produce bit-identical predictions on `transplant:lower@0.25`;
  * **Small-model sharded == unsharded rehearsal on the rented node before Goat loads:** Runs `n=1` and `n=8` on a small random 4-layer Llama + rank-4 4-projection LoRA and asserts exact identity on every predicted token ID and `<= 1e-5` max abs diff on every score (`svd_scores`, `eap_ig`, `output_patch`).

### Registered tests, ceiling rules, and fixed reporting order

> **Pre-registered sole headline test:** **`P1-abs` at `p = 0.05`, read with `S1-abs`** — testing whether Stage 1's exact blind selector (`one_shot_all`, unsigned `|grad|`) beats faithful EAP-IG (`eap`) at `5%` of $\|\Delta W\|_F^2$ while separating from unstratified random, its own projection-matched random, and magnitude controls (`S1-abs`).

**Multiplicity:** No formal correction for multiplicity is applied across the registered secondary lines; the single headline (`P1-abs` at `p = 0.05` with `S1-abs`) and the fixed reporting order are the protection, and any single secondary line that holds among many that do not is to be read as such.

All intervals use paired bootstrap over the `928` disjoint contexts (`2,000` draws, seed `20261202`), recomputing `carried_01 = clip(carried, 0, 1)` inside every draw. Every-pairing rule applies if any whole-head arm has both `under` and `over` variants.

**Why the two headroom thresholds differ (`1 - bar`):** Because `carried_01` cannot exceed `1.0`, a budget leaves room to clear a superiority bar only when `carried_01(comparator) < 1 - bar`—that is **`< 0.75` for `P1` / `P1b`** (bar `0.25`) and **`< 0.85` for `P2`** (bar `0.15`). `S1` and `S2` have no ceiling branch and need none: a control that carries `0.75` or more is itself the finding.

#### Rule 1: `P1` and `P1b` (Candidate arm vs `eap`, at `p = 0.05` [PRIMARY], `0.10`, and `0.25`)
Classified **solely from `carried_01(eap)` before reading the candidate**:
* **Headroom (`carried_01(eap) < 0.75`):**
  * **`holds (gradient)`:** candidate not `breaks`, `Delta >= +0.25`, lower 95% CI `> +0.10`, **and `S1` holds** for that candidate.
  * **`holds (not separated from controls)`:** candidate passes P1 bar, but `S1` does not hold.
  * **`fails (EAP-IG is as good or better)`:** `Delta <= +0.05` and upper 95% CI `<= +0.20`.
  * **`fails (breaks)`:** candidate flagged `breaks`.
  * **`undecided`** (or `undecided (comparator breaks)` if `eap` breaks while candidate does not): otherwise.
* **Ceiling (`carried_01(eap) >= 0.75`):** *(never reads `holds`; distinct vocabulary from headroom `fails`!)*
  * **`ceiling (tie)`:** candidate not `breaks`, `carried_01(cand) >= carried_01(eap) - 0.05`, **and** paired context bootstrap lower 95% CI of `carried_01(cand) - carried_01(eap) > -0.15` (`S1` and `S2` verdicts printed beside it; at `hw <= 0.092` in `power.json`, a true tie passes cleanly without false `EAP-IG ahead` calls).
  * **`ceiling (EAP-IG ahead)`:** candidate flagged `breaks`, OR `carried_01(cand) < carried_01(eap) - 0.05`, OR lower 95% CI of `carried_01(cand) - carried_01(eap) <= -0.15`.

**Overall `P1` reading across the three budgets (`0.05`, `0.10`, `0.25`), evaluated separately for unsigned `one_shot_all` (reported FIRST) and signed `one_shot_all_signed` (reported SECOND):**
* If **`p = 0.05` has headroom** (`carried_01(eap@0.05) < 0.75`): the overall verdict IS `p = 0.05`'s verdict, with `0.10` and `0.25` reported beside it.
* If **all three registered budgets are at ceiling** (`carried_01(eap) >= 0.75` at `0.05`, `0.10`, and `0.25`): the overall superiority verdict is **`N/A (all registered budgets at ceiling)`**, reporting `ceiling (tie)` vs `ceiling (EAP-IG ahead)` at each budget plus `S1`/`S2` and the `2.5%` descriptive curve. **Fixed paper claim boundary if that occurs:** EAP-IG already carried `>= 0.75` of Goat's gain at every registered budget down to `5%`, leaving no room for the `+0.25` bar on `carried_01`; the run reports only whether each selector matches EAP-IG at ceiling and separates from controls, pointing to the `2.5%` curve and Part 2 (FLoat-7B) for an unsaturated test.
* If `p = 0.05` is at ceiling (`>= 0.75`) while `0.10` or `0.25` had headroom: overall reads `N/A (primary budget at ceiling)` with the secondary headroom verdict printed beside it.

#### Rule 2: `P2` (Iterative rounds vs one-shot, at `p = 0.05` [PRIMARY, `5×1%`], `0.10` [`2×5%`], and `0.25` [`5×5%`])
Classified **solely from `carried_01(one_shot)` before reading the iterative arm** (evaluated separately for unsigned and signed, and for Scheme A removal-side [`P2a`] and Scheme B additive [`P2b`]):
* **Headroom (`carried_01(one_shot) < 0.85`):**
  * **`holds (behaviour)`:** `iter` not `breaks`, `Delta >= +0.15` on `carried_01`, lower 95% CI `> 0.0`.
  * **`fails (behaviour)`:** `iter` flagged `breaks` (`fails (breaks)`), OR (`Delta <= +0.03` and upper 95% CI `<= +0.15`).
  * **`undecided`:** otherwise.
* **Ceiling (`carried_01(one_shot) >= 0.85`):**
  * Behavioural superiority reads **`N/A (ceiling)`** (never `holds (behaviour)`), with held-out label log-prob `M_held` (`6,496` tasks) as tiebreaker:
    * **`holds (margin only)`:** `iter` not `breaks`, non-inferior on accuracy (`carried_01(iter) >= carried_01(one_shot) - 0.05` and paired context bootstrap lower 95% CI of `carried_01(iter) - carried_01(one_shot) > -0.15`), **and** `M_held(iter) - M_held(one_shot) >= +0.05` with paired context bootstrap lower 95% CI `> 0.0`.
    * **`ceiling (non-inferior, no margin gain)`:** accuracy non-inferior and not `breaks`, but `M_held` does not clear `+0.05` / CI `> 0`.
    * **`ceiling (regression)`:** `iter` flagged `breaks`, OR drops `> 0.05` below `one_shot` on `carried_01`, OR lower 95% CI of `carried_01(iter) - carried_01(one_shot) <= -0.15`.
* **Overall `P2` reading across budgets:** Headline reading is at `p = 0.05` (`5 × 1%`), with `0.10` (`2 × 5%`) and `0.25` (`5 × 5%`) reported beside it; if all three budgets are at ceiling (`carried_01(one_shot) >= 0.85`), overall behavioural superiority reads `N/A (all registered budgets at ceiling)` and only `M_held` margin verdicts may be claimed (Stage 1's two-line reporting rule).

#### Rule 3: `S1` and `S2` control gates (standalone + gating/qualifying every registered arm, no ceiling branch)
* **`S1` (Stage 1 control gate, gates `P1`/`P1b`):** Candidate over (a) best of `rand_all_0..2`, (b) best of its own selector's `rand_proj_matched_*_0..2`, (c) `sigma_all`. Each sub-test holds if not `breaks`, `Delta >= +0.25`, lower CI `> +0.10`; fails if `breaks` or (`Delta <= +0.05` and upper CI `<= +0.20`). `S1` holds iff all 3 hold; fails if any fails; else `undecided`. Every individual seed reported and plotted.
* **`S2` (known depth+projection gate, qualifies `P1`/`P1b`):** Candidate over (a) `lower` (depth alone) and (b) best of its own selector's `rand_band_proj_*_0..2`. Holds iff both hold; fails if either fails; else `undecided`.

#### Fixed reporting order (at `p = 0.05` [PRIMARY], then `p = 0.10`, then `p = 0.25`)

| Fixed order | Block | Registered tests |
|---|---|---|
| **1 (FIRST — Stage 1 blind selector)** | **Unsigned `|grad|`** | **`P1-abs`** (`one_shot_all` vs `eap`), **`P1b-abs`** (`iter*_all` & `iter*_all_add` vs `eap`), **`P2a-abs` / `P2b-abs`** (`iter*_all` & `iter*_all_add` vs `one_shot_all`), **`S1-abs`**, **`S2-abs`** |
| **2 (SECOND — arithmetic-adapted variant)** | **Signed `+grad`** | **`P1-signed`** (`one_shot_all_signed` vs `eap`), **`P1b-signed`** (`iter*_all_signed` & `iter*_all_signed_add` vs `eap`), **`P2a-signed` / `P2b-signed`** (`iter*_all_signed` & `iter*_all_signed_add` vs `one_shot_all_signed`), **`S1-signed`**, **`S2-signed`** |
| **3 (Description — never replaces 1–2)** | **Diagnostics & removal** | Grain-vs-signal (`grad_head_abs`, `grad_head_signed` vs rank-1 & `eap` at every budget), base-grad pairing (`iter*_add` vs `one_shot_all*_basegrad`), `p = 0.025` curve, `p* = 0.1064` alignment with `removal_check`, uncapped `carried` + `gained_recovered`/`lost_kept`, and all **removal** rows (with `breaks` flags and 95% CIs on non-breaking rows) |

### Pre-registered power (`power.py`, `power.json`, `N = 6,496`, `M = 928` contexts, `100` trials × `2,000` bootstraps)

Simulated before any rental (`$0`) on Goat's held-out gain (`0.6813 → 0.8348`, `+0.1535`) and optional FLoat's (`0.6813 → 0.8094`, `+0.1281`), identical across all budgets (`0.05`, `0.10`, `0.25`):

| Case (`carried_01`, Goat gain `+0.1535`) | `rho=0.0, mix` (half-width \| H / F / U) | `rho=0.5, own` (half-width \| H / F / U) | FLoat gain `+0.1281`, `rho=0.5, own` (hw \| H / F / U) |
|---|---|---|---|
| `P1`/`P1b`: lead `+0.50` (`0.95` vs `0.45`) | `0.042` \| `1.00 / 0.00 / 0.00` | `0.107` \| `1.00 / 0.00 / 0.00` | `0.126` \| `1.00 / 0.00 / 0.00` |
| `P1`/`P1b`: lead `+0.35` (`0.90` vs `0.55`) | `0.045` \| `1.00 / 0.00 / 0.00` | `0.112` \| `0.98 / 0.00 / 0.02` | `0.132` \| `0.93 / 0.00 / 0.07` |
| `P1`/`P1b`: lead `+0.30` (`0.85` vs `0.55`) | `0.048` \| `0.96 / 0.00 / 0.04` | `0.116` \| `0.83 / 0.00 / 0.17` | `0.136` \| `0.79 / 0.00 / 0.21` |
| `P1`/`P1b`: at bar `+0.25` (`0.80` vs `0.55`) | `0.050` \| `0.60 / 0.00 / 0.40` | `0.117` \| `0.50 / 0.00 / 0.50` | `0.139` \| `0.54 / 0.00 / 0.46` |
| `P1`/`P1b`: tie at ceiling (`0.95` vs `0.95`) | `0.024` \| `0.00 / 1.00 / 0.00` | `0.092` \| `0.00 / 0.84 / 0.16` | `0.104` \| `0.00 / 0.84 / 0.16` |
| **`P1`/`P1b`: overshoot vs ceiling (`1.25` vs `0.98`)** | **`0.011` \| `0.00 / 1.00 / 0.00`** | **`0.063` \| `0.00 / 0.66 / 0.34`** | **`0.067` \| `0.00 / 0.72 / 0.28`** |
| `P1`/`P1b`: EAP-IG better (`0.70` vs `0.95`, `-0.25`) | `0.039` \| `0.00 / 1.00 / 0.00` | `0.107` \| `0.00 / 1.00 / 0.00` | `0.129` \| `0.00 / 1.00 / 0.00` |
| `P2` headroom: lead `+0.25` (`0.90` vs `0.65`) | `0.044` \| `1.00 / 0.00 / 0.00` | `0.113` \| `0.95 / 0.00 / 0.05` | `0.132` \| `0.92 / 0.00 / 0.08` |
| `P2` headroom: lead `+0.20` (`0.85` vs `0.65`) | `0.046` \| `1.00 / 0.00 / 0.00` | `0.116` \| `0.83 / 0.01 / 0.16` | `0.135` \| `0.82 / 0.00 / 0.18` |
| `P2` headroom: at bar `+0.15` (`0.80` vs `0.65`) | `0.049` \| `0.53 / 0.00 / 0.47` | `0.117` \| `0.44 / 0.02 / 0.54` | `0.138` \| `0.51 / 0.02 / 0.47` |
| `P2` headroom: null (`0.65` vs `0.65`) | `0.052` \| `0.00 / 0.91 / 0.09` | `0.118` \| `0.01 / 0.70 / 0.29` | `0.138` \| `0.01 / 0.58 / 0.41` |
| `S1` best-of-7, lead `+0.60` (`0.90` vs `7@0.30`) | — | `0.114` \| `1.00 / 0.00 / 0.00` | `0.134` \| `1.00 / 0.00 / 0.00` |
| `S1` best-of-7, lead `+0.35` (`0.85` vs `7@0.50`) | — | `0.115` \| `0.78 / 0.00 / 0.22` | `0.136` \| `0.67 / 0.00 / 0.33` |
| `S1` best-of-7, lead `+0.30` (`0.85` vs `7@0.55`) | — | `0.114` \| `0.48 / 0.00 / 0.52` | `0.133` \| `0.35 / 0.01 / 0.64` |
| `S1` best-of-7, null (`0.30` vs `7@0.30`) | — | `0.110` \| `0.00 / 0.98 / 0.02` | `0.128` \| `0.00 / 0.98 / 0.02` |

### What I expect on Part 1 (Goat-7B), written before any run

* All gates, parity, and sign checks pass; `G-faith >= 0.75` (`eap` faithful).
* **Unsigned Stage 1 selector (`one_shot_all`):** Likely **fails** against `eap` at `0.05` (`fails (EAP-IG is as good or better)`) and reads `ceiling (EAP-IG ahead)` at `0.10` / `0.25`, carrying `~0.25–0.55` (similar to `absgrad`'s `0.40` at head grain)—triggering the pre-registered divergence sentence that the blind unsigned method did not carry over.
* **Signed selector (`one_shot_all_signed`):** At **`p = 0.05` (primary)**, if `eap@0.05` sits in headroom (`~0.35–0.65`, given FLoat's `0.23` at `5%` and Goat's `0.99` at `10.6%`), `one_shot_all_signed` has a genuine shot at **`holds (gradient)`** (with `S1-05` and `S2-05` holding); if `eap@0.05` lands in `[0.75, 0.85)` (or higher), under the corrected `0.75` threshold `P1-signed` enters the ceiling branch and reads **`ceiling (tie)`** (with `one_shot_all_signed` matching or exceeding `eap` on raw uncapped `carried`, while `S1-05` and `S2-05` hold) rather than reading `undecided` under a mislabelled headroom branch. At **`p = 0.10` and `p = 0.25`**, `eap` sits at ceiling (`>= 0.75`), so `P1-signed` reads **`ceiling (tie)`** (with raw uncapped `one_shot_all_signed` overshooting Goat at `~1.15–1.35`, like `grad_slice`'s `1.334`), while `S1-10`/`S2-10` hold and `S2-25` narrows as `lower@0.25` rises.
* **Rounds (`P2`):** At `0.05` (`5 × 1%`), additive `iter5x1_all_signed_add` may match or modestly edge `one_shot_all_signed` while removal-side `iter5x1_all_signed` risks degrading if removing `1%–4%` already breaks Goat. At `0.10` and `0.25`, signed `P2` likely reads `N/A (ceiling)` on behaviour (with `ceiling (regression)` risk for removal-side `iter5x5_all_signed` if round 1 breaks Goat).
* **Grain vs signal:** `one_shot_all_signed` likely exceeds fresh `grad_head_signed` at `0.05` and `0.025` (finer rank-1 pieces concentrate gain faster, just as `grad_slice` exceeded `grad` in `removal_check`).
* **Removal (description):** At `10%` and `25%`, signed arms break Goat; at `2.5%` (and possibly `5%`), rank-1 removal may stay above `0.661` and yield non-breaking descriptive removal rows.

### Cut-run rule (`not run (time)`)

Applies ONLY if the `25 min` no-progress hang guard, a machine failure, or an owner-requested hard cap ends the run before `COMPLETE` is written (all `194` conditions finished and merged):
* **Every test on that model reads `not run (time)`.**
* **No partial table is scored, no verdict is issued from completed conditions, and partial predictions are not read as results.**
* **No automatic relaunch:** the watcher ends the rental, verifies it is no longer listed, and stops; any rerun requires the owner's explicit word on new spend.

---

## 7. Machines, Sharding, Measured Timings, Hang Guard & Money (Part 1)

### Current Hyperbolic status (checked 2026-12-02 UTC)

* Active rentals (`list-user-instances`): **`0`** (`rentals: []`; no active node held by vanilla or anyone else at draft time). Re-checked by rental ID right before any rental.
* Account balance (`get-balance`): **`$91.37`** (`max_overdraft: $0.00`), exceeding the `$70` pre-rental balance requirement (`1.5×` top estimate); re-checked before renting.
* Available H200 options: `8× H200 SXM5` (`us-southeast-2` or `jp-east-2`, **`$35.92/hr`**) and `1× H200 SXM5` (`us-east-2`, **`$4.49/hr`**).

### Primary machine & sharding design

* **Primary:** `1×` Hyperbolic **`8× H200 SXM5`** VM (`$35.92/hr`, `141 GB` VRAM/GPU). Each GPU loads **one** float32 copy of `Llama-7B + attached Goat LoRA` (`~27 GB` VRAM of `141 GB`).
* **Fallback (only if no 8× H200 is offered):** `1× H200 SXM5` (`$4.49/hr`; ~7 hrs / `~$31` for all 194 conditions; single-environment consistency preferred over splitting across VMs).
* **Sharding (proven identical to unsharded in small-model rehearsal before Goat loads):**
  * **Step 1a (EAP-IG `m=20`, float32 + 100-head contribution patch):** `500` dev tasks split across `8` GPUs (`62–63` tasks/GPU); summed in float64.
  * **Step 1b (`100` random faithfulness heads, `output_patch`):** `100` heads split across `8` GPUs (`12–13` heads/GPU).
  * **Step 1c (SVD & head gradients + all 8 iterative schedules):**
    * Initial `svd_scores` at Goat ($g=1$, `~35s`), Base ($g=0$, `~35s`), and whole-head `grad`/`absgrad` (`~35s`) run cleanly on GPUs `0, 1, 2` **in parallel** (`~35s` wall time!).
    * All **8 iterative 4-round schedules** (`{5×1%, 5×5%} × {unsigned, signed} × {removal-side, additive}`) run **in parallel, 1 schedule per GPU** (`4 × 35s = ~2.3 min` wall time, zero gradient-sharding drift!).
  * **Step 2 (`194` held-out conditions, `6,496` tasks each, fixed `batch = 64` after drops):** Whole conditions split across all `8` GPUs (`ceil(194 / 8) = 25` conditions on the busiest GPU, priority-ordered with `eap`, `one_shot_all*`, and `iter*` first).

### Timing & spend estimate (sized strictly from `../removal_check`'s measured float32 H200 timings)

Measured anchors from `../removal_check/results/part_a/goat/worker-*.log` and `driver.log`:
* **1 held-out condition (`6,496` tasks, `batch=64`, float32, 1 H200):** **`107.5 s`** (`worker-1`: `107.65 s`; `worker-2`: `107.54 s`).
* **EAP-IG (`m=20`, 500 tasks, float32) + `100`-head contribution patch:** `1,250.9 s` on 1 GPU $\implies$ **`~2.6 min`** sharded across 8 GPUs.
* **Single-head `output_patch` (500 tasks, float32):** `8.07 s/head` per GPU $\implies$ `100` heads across `8` GPUs (`13` heads/GPU): **`~1.8 min`**.
* **1 float32 dev backward pass (500 tasks, 1 GPU):** `~35 s`.

| Phase (Part 1: Goat-7B on `8× H200` at `$35.92/hr`) | Measured basis | Est. wall time |
|---|---|---:|
| Setup, pinned `pip`, small-model `n=1` vs `n=8` rehearsal + `13.6 GB` download (in parallel) | `removal_check`: `7 min` for `26 GB` + 2 rehearsals | `6–8 min` |
| Load `Llama-7B + Goat` on 8 GPUs (`~30s`), Step 0 (`norms` + 128 rank-64 SVDs), 8-GPU parity (`base`, `goat`, `lower@0.25`), `G-setup` + machinery | `2 × 107.5s` parity + `~107.5s` edited + `~60s` dev | `6–7 min` |
| Step 1: 8-GPU EAP-IG (`2.6m`) + 8-GPU `100`-head faith (`1.8m`) + parallel initial grads (`0.6m`) + 8 parallel 4-round schedules (`2.3m`) + `sets.json` (`0.5m`) | Measured anchors above (no overlap assumed) | `8–10 min` |
| Step 2: `194` held-out conditions across `8` GPUs (`25` on busiest GPU; `26` if any `over` variants) | `25 × 107.5s = 2,688s` (`26 × 107.5s = 2,795s`) | `45–47 min` |
| Merge (`result.json.gz`), `COMPLETE`, `rsync`, terminate & confirm unlisted | — | `3 min` |
| **Total Part 1 (Goat-7B)** | | **`68–75 min`** (**`~$41–$45`**, top **`~$46`**) |

### Operational guards (authorized by owner: no cap, no timeout, hang guard required)

> **Owner's word on money (2026-12-02 UTC, message `c2d0b3b3-d370-415d-888f-a3fcdf42b89c`):**
> *"You are authorized to run goat & float with no cap and no timeout. But use a hang guard for both"*

1. **No cap and no timeout (`--hard-cap-minutes` NOT set):** Runs all `194` conditions to `COMPLETE`, rsyncs outputs, terminates the rental immediately on `out/DONE`, and polls `list-user-instances` until confirmed unlisted.
2. **No-progress hang guard (`watch_ga.py`, `--hang-minutes 25`):** **`25 minutes`** (`> 2×` the longest silent phase of `~7–10 min` for `pip` + `13.6 GB` download; during compute every worker emits explicit heartbeats after every load, parity pass, EAP-IG batch [`~20s`], head-patch chunk [`~30s`], SVD round [`~35s`], and held-out condition [`~107.5s` across 8 GPUs $\implies$ one line every `~15s`]). If no remote file size or log line changes (or SSH probes fail) for `25` consecutive minutes, the watcher ends the rental, confirms unlisted, and stops (`not run (time)`, no auto-relaunch).
3. **Overrun note (a note to the owner, NOT a stop):** If elapsed runtime passes `1.5×` the top estimate (**`> 1.90 hrs` / `~$68.25`** on `8× H200`), log `OVERRUN_NOTE` (`overrun_note.txt`) and notify the owner while the run continues.
4. **Pre-rental balance check:** Require Hyperbolic balance **`>= $70`** (`>= 1.5×` the `$46` top estimate; verified `$91.37` on 2026-12-02 UTC) before renting so balance exhaustion cannot cut the run.
5. **Part 2 (FLoat-7B) spend authorization:** Covered by the same owner ruling (no cap, no timeout, with a hang guard), but Part 2 still waits for Part 1 completion, review, and its own separate code, checks, and freeze commit before any FLoat rental or download.

---

## 8. Optional Part 2 (SEPARATELY FROZEN): FLoat-7B dense-SVD follow-up

**Why Part 2 is worth considering—and why it stays separately frozen:**

1. **Scientific value:** FLoat-7B (`nikhil07prakash/float-7b@de609e8cc96d0f9ffa697e06247d2c07cab2f097`) is a **full fine-tune** (`99.50%` of $\|\Delta W\|_F^2$ in the 4 attention projections, `0.50%` outside), AND in `removal_check`, whole-head `eap` carried only **`0.234`** at `p = 0.05`, **`0.548`** at `p = 0.10`, and **`0.653`** at `p* = 0.1200`. Thus **FLoat-7B has genuine unsaturated headroom at BOTH `5%` and `10%`**, making a decisive comparison against faithful EAP-IG (`0.785`) likelier here than on Goat.
2. **Why it must be separate and separately frozen:** FLoat has no LoRA factors. Every attention weight difference $\Delta W_{li,m} = W_F - W_B \in \mathbb{R}^{4096 \times 4096}$ is dense (rank up to `4,096`), requiring **new dense-SVD code** (`float_dense_svd.py`) outside `AttachedAdapter`:
   * **Pool:** Full-rank float64 SVD $\Delta W_{li,m} = U \operatorname{diag}(S) V^T$ on all `128` attention matrices (`128 × 4,096 = 524,288` rank-1 singular triples, zero truncation error, covering `100%` of the `99.50%` attention norm; the `0.50%` outside attention is reported as its own removal + transplant row).
   * **Exact gradient score without hooks:** Standard backward pass (`removal_lib.gradients`) yields $G_{li,m} = \nabla_{W_{li,m}} M$, and the exact first-order score for all `4,096` triples is $s_{li,m,k} = \sigma_k \sum_i U_{i,k} (G_{li,m} V)_{i,k}$ in float64.
   * **Memory budget:** Float32 `(U, S, Vh)` for `128` `4096 × 4096` matrices uses `17.2 GB` host RAM (on Hyperbolic's `2,048 GB` RAM 8× H200 node; sharded `16` matrices/GPU = `~2.2 GB` VRAM/GPU).
   * **Mandatory new checks before Part 2 can freeze:** (1) per-matrix SVD reconstruction error $\le 10^{-6}$ on all `128` matrices; (2) exact float64 norm accounting $\le 10^{-6}$; (3) finite-difference sign & magnitude check on `s_k = sigma_k * diag(U^T G V)_k`; (4) small-model dense-SVD `n=1` vs `n=8` sharded parity rehearsal.
3. **Standalone Part 2 estimate (NOT frozen or funded until Part 1 finishes):** `196` conditions (`194` + `2` outside-attention rows) + `~2 min` 8-GPU dense SVD + `~9 min` `26 GB` download $\implies$ **`~70–78 min`** on `8× H200` (**`~$42–$47` GPU estimate, `$0` judges**; same no-cap default with `25 min` hang guard and `1.5×` overrun note at `~$70`, or an owner-chosen cap). Standing reminder: FLoat + Goat share Llama-7B and the arithmetic dataset (full-fine-tune & unsaturated-EAP-IG reading, not independent replication).

---

## 9. Code (written after plan approval, before any rental), Figures & Deliverables

* **Part 1 scripts (under `scripts/goat_allproj/`):**
  * `goat_lib.py` (unit-tested in float64 before rental: 4-projection `groups=heads` norm partition, `svd_scores` unsigned & signed at `G` and `B`, `grad_head_abs` & `grad_head_signed`, `5 × 1%` and `5 × 5%` removal-side & additive rounds, `rand_proj_matched_*` & `rand_band_proj_*` stratified fills, `carried_01` / ceiling / `breaks` scorers, exact factor restoration).
  * `ga.py` (`norm`, `worker --gpu i --n N`, `sets`, `finish`), `ga_node.sh`, `watch_ga.py` (25-min no-progress hang guard, `1.5×` overrun note, optional `--hard-cap-minutes`, confirm-unlisted loop), `gscore.py` (paired context bootstrap + fixed-order verdict printer), `gfigures.py`.
  * Unit tests in `tests/test_goat_allproj.py` (run via `scripts/remote-test.sh` before any rental).
* **Figure specification (`gfigures.py`, zero extra GPU):**
  * **Reference lines:** Horizontal dashed line at **`1.0`** labelled **`"Goat (whole adapter)"`** and at **`0.0`** labelled **`"Llama (base)"`** (plus light ceiling-threshold markers at `0.75` for `P1`/`P1b` and `0.85` for `P2` where relevant).
  * **Every control seed plotted individually** (all 3 `rand_all`, all 3 `rand_proj_matched_*`, all 3 `rand_band_proj_*` — never collapsed to a mean).
  * **Clipped vs unclipped visually distinguishable:** Filled marker at registered **`carried_01`** (`[0, 1]`), connected by a thin vertical stem to a hollow/open marker at raw uncapped **`carried`** whenever raw `carried > 1.0` or `< 0.0`.
  * **Plain arm names matching Stage 1's figures where the arm is the same:** `gradient, all projections (one shot)` [`one_shot_all`, unsigned], `gradient, all projections (one shot, signed)` [`one_shot_all_signed`], `gradient, all projections (iterative)` [`iter5x1_all` / `iter2x5_all` / `iter5x5_all`], `gradient, all projections (iterative, signed)` [`iter*_all_signed`], `gradient, all projections (iterative, additive)` [`iter*_all_add`], `gradient, all projections (iterative, additive, signed)` [`iter*_all_signed_add`], `EAP-IG attribution` [`eap`], `gradient, whole heads (unsigned / signed)` [`grad_head_abs` / `grad_head_signed`], `largest singular values` [`sigma_all`], `random` [`rand_all_0..2`], `random, projection share matched` [`rand_proj_matched_*`], `depth alone (lower layers)` [`lower`], `random, depth & projection matched` [`rand_band_proj_*`].
  * **Two figures:** (1) Budget curve `0% → 2.5% → 5% → 10% → p* (10.6%) → 25%` (transplant `carried_01` + raw stems, both selectors, rounds, `eap`, `grad_head_*`, `lower`, `sigma_all`); (2) Per-budget comparison panels (`5%`, `10%`, `25%`) showing every registered arm and every individual control seed, plus a companion removal-direction panel marking `breaks` vs non-breaking rows.
* **Outputs saved for reuse:** every triple's and head's unsigned & signed scores, singular values, norms, realized shares, projection/depth breakdowns, per-round `M_dev` and dev accuracy for all 8 iterative schedules, unmerged-vs-merged token diff counts, `sets.json` + SHA-256, and per-task held-out predictions plus per-task `M_held` for all `194` conditions (`result.json.gz`). `RESULTS.md` carries the **not-blind** and **not-remove-a-behaviour-keep-a-skill** statements in its top summary. No edited Llama-7B weights are saved or redistributed.

### What the code pins (Part 1, `76ef70d` + freeze commit; zero changes to any test, bar, arm, budget, or reporting order from `e192ded`)

1. **Condition count — why local rehearsal had `230` conditions vs exactly `194` on Goat-7B:**
   * In `GA_SMOKE=1` rehearsal (4 layers × 4 heads = `16` heads, average `~6.25%` of total norm per head `>> FLOOR = 0.005`), `sets.json` contained `115` sets (`230` conditions) = the exact **`97` registered sets** (`78` rank-1 SVD + `19` whole-head `/under`, `194` conditions) plus **`18` whole-head `/over` variants × `2` directions = `36` extra conditions** (`18` of the `19` whole-head arms had `under < p - 0.005`; only `grad_head_abs@0.25` landed within `0.005`). Parity and reference rows (`base`, `tuned`, `transplant_lower_0.25`) live in `parity-*.json`, outside `sets.json["conditions"]`.
   * On real Goat-7B (`1,024` heads, sum `35,087.5554 = 100.0%` of total norm in `../removal_check/results/part_a/goat/scores.json`), the single largest head has norm `92.3627` = **`0.002632`** of total norm (`< FLOOR = 0.005`). Because `p - under <= next_head_frac <= 0.002632 < 0.005` for every whole-head ordering and every budget `p >= 0.025`, **0** whole-head `/over` variants can trigger on Goat-7B. The real run is guaranteed to have **exactly `97` sets, `194` conditions, and `25` conditions on the busiest GPU** (`2 × 25 + 6 × 24 = 194`); the `68–75 min` / `~$41–$46` estimate does not move.
2. **Unified `svd_scores` hook (`goat_lib.py`):** Keeps SVD factors `B = U * S / scale` and `A = Vh` **unzeroed** and places the `0/1` active-triple mask inside the differentiable leaf multiplier `g` hooked on `lora_A`'s output (`out * g`). Inactive triples contribute `0` forward while still receiving exact non-zero derivatives backward, giving one exact implementation across all four states (`g=1`, `g=0`, partial removal, partial additive). Verified in float64 (`test_goat_allproj.py`) against central finite differences (`eps=1e-2`, `rel = 3.16e-6 < 1e-3`) and exact `sv_k * u_k^T (dM/dW_base) v_k` (`rel < 1e-11`).
3. **Unmerged whole-head gradients (`head_grad_scores`, `goat_lib.py`) & contribution patch (`contribution_patch_attached`, `ga.py`):**
   * `head_grad_scores` accumulates `base_layer.weight.grad` on the unmerged `PeftModel` (equal to `dM/dW_merged`) and multiplies by exact float64 `scale * B @ A` per head slice (`q, k, v` rows, `o` cols), yielding both `grad_head_signed` and module-level `grad_head_abs` without merging weights (verified equal to merged `removal_lib.products` to `rel < 1e-9`).
   * `contribution_patch_attached` computes the diagnostic `100`-head contribution patch directly on the unmerged `PeftModel` using `W_o(B) = base_layer.weight[:, rows]` and `W_o(G) = W_o(B) + scale * (B @ A)[:, rows]`.
4. **Batch sizes, seeds, tie-breaks, tolerances, and deterministic sharding (`ga.py`, `goat_lib.py`, `ga_node.sh`, `watch_ga.py`):**
   * Fixed `BATCH = 64` for dev gradients and held-out evaluations; `EAP_M = 20`, `EAP_BATCH = 32` sharded across 8 GPUs (`62–63` tasks/GPU, summed in float64).
   * Seeds: `FAITH_SEED = 20261201` (`100` random faithfulness heads); `CTRL_SEED = 20261202` (`rand_all_0..2`, `rand_proj_matched_*_0..2`, `rand_band_proj_*_0..2`, with per-bucket sub-seed `seed * 997 + b_idx`); `BOOT_SEED = 20261202`, `BOOT_DRAWS = 2000` (paired bootstrap over `928` contexts).
   * Tie-breaks: triples by `(layer, proj_order[q,k,v,o], k)`; heads by `(layer, head)`.
   * Stratified fills: per-bucket `walk_step` fill tolerance tightened to **`0.00005`** (`5e-5`, strictly tighter than the plan's `±0.0005` [`4` projection buckets] and `±0.00025` [`8` half×proj buckets] max bucket error bounds, preventing four/eight one-sided `walk_step` undershoots from compounding past `p - 0.002` when a selector itself lands near `p - 0.0013`); total asserted inside `target ± 0.002` (`exit 5` on miss in non-smoke runs).
   * Deterministic `sets.json`: serialized with `sort_keys=True` and without wall-clock timings inside `iter_rounds` so `sets.sha256` is bit-identical across `n=1` and `n=8`. Conditions are priority-sorted (`eap`, `one_shot_all*`, `iter*` first) and striped round-robin (`idx % NG == gpu`).
   * Threading & guards (full script timeout audit): `GA_THREADS` (`torch.set_num_threads`) is set only for the smoke rehearsal (`GA_THREADS=2` in `ga_node.sh`, `GA_THREADS=1` locally) and left unset for Goat-7B GPU execution.
     * **`ga.py` barriers (`wait_for`):** Fixed wall-clock `WAIT_TIMEOUT = 3600` **removed** (post-freeze operational amendment). `wait_for` is called by workers at three inter-phase barriers: (1) `norms.json` at worker startup (already written synchronously by Step 0), (2) `grad_goat.pt` / `grad_base.pt` after each worker finishes its Step 1a/1b EAP-IG + faithfulness-patch shard and before Step 1c parallel iterative schedules, and (3) `sets.sha256` after Step 1 completes and `step_sets` writes `sets.json`, before Step 2 held-out evaluation. `wait_for` now polls without any wall-clock limit (exiting immediately only if `STOP` appears), so a slow-but-healthy phase can never trip an internal timeout; `watch_ga.py`'s `25-min` no-progress hang guard is the single authority for ending a stalled run.
     * **Other scripts checked for fixed limits:** `ga_run.sh` has no timeouts (waits indefinitely for workers). `ga_node.sh` has no shell `timeout` on any run step (only `apt-get -o DPkg::Lock::Timeout=600` if `python3-venv` must be installed) and runs detached on the node via `nohup` so no interactive SSH session (`ServerAliveCountMax`) can drop it. `watch_ga.py` runs with **no `--hard-cap-minutes`** (default `None`), `--hang-minutes 25`, `--overrun-hours 1.90` (note only), and per-request transport timeouts only (`urllib` API `60s`, SSH `ConnectTimeout=20`, short `find`/`wc` probe `subprocess.run(..., timeout=45)` wrapped in `try/except` so transient SSH timeouts count toward the `25-min` hang guard instead of crashing the watcher). `goat_lib.py`, `gscore.py`, `gfigures.py`, and `ga_same.py` contain zero timeouts.
5. **Pre-freeze local verification (0 GPU spend):** `pytest tests` (`5/5` passed); `pytest packages/circuitreel/tests/test_goat_allproj.py` (`8/8` passed in `4.73s`); local `GA_SMOKE=1` `n=1` vs `n=8` sharded rehearsal passed `ga_same.py` (`230 conditions, max score diff 0.000e+00, max M_held diff 0.000e+00`, bit-identical `sets.sha256`, `gscore.py` and `gfigures.py` SVG verified).

---

## 10. Review log

* **Draft 1 (`38af863`):** Initial plan sent to windflower.
* **Draft 2 (`36dc565`):** Crossed with windflower's Round 1 review on `38af863`; folded the owner's `iter5x5_all` correction.
* **windflower, Round 1 on `38af863`: not approved, 4 blocking (B1–B4), 6 notes (N1–N6).** Applied in **Draft 3** (this commit):

| Finding | Change in Draft 3 |
|---|---|
| **B1** Primary (`0.10`) sits where `eap` saturates; no P1 ceiling vocabulary or overall rule | Moved primary budget to **`p = 0.05`** with full `S1` + `S2` controls; added `p = 0.025` described curve point; `0.10` and `0.25` become registered secondaries. Added comparator-only P1 ceiling rule (`carried_01(eap) >= 0.85` → `ceiling (tie)` / `ceiling (EAP-IG ahead)`, never `holds`; `fails (EAP-IG is as good or better)` reserved for headroom) and explicit overall rule across the 3 budgets including `N/A (all registered budgets at ceiling)` and what the paper may say. |
| **B2** Stage 1 blind selector (`|grad|`, unsigned) demoted to description; controls matched to signed only | Registered **BOTH** selectors: exact Stage 1 unsigned `one_shot_all` FIRST, signed `one_shot_all_signed` SECOND, each with its **own** `rand_proj_matched_*_0..2` (`S1`) and `rand_band_proj_*_0..2` (`S2`) controls, and fixed the verbatim divergence sentence in advance. |
| **B3** Rounds (`iter5x5_all`) must be full registered arms; need room at `0.05`; register both schemes and state sign | Registered BOTH Scheme A (Stage 1 removal-side) and Scheme B (transplant-native additive) for BOTH selectors (unsigned & signed), adding **`5 × 1%` rounds ending at `0.05`** (asserted `±0.002` per round) alongside `5 × 5%` (`iter2x5` at `10%`, `iter5x5` at `25%`), running all 8 schedules in parallel (1/GPU, `~2.3 min`), with `P1b` (vs `eap`) and `P2` (vs one-shot, headroom/ceiling + `M_held`). |
| **B4** Hard kill at minute 72 conflicts with owner's prior rulings; re-estimate after B1–B3 | Default changed to **no minute/dollar kill** (`25 min` no-progress hang guard, end on `COMPLETE`, `1.5×` overrun note at `~$68`, pre-rental balance `>= $70` verified `$91.37`, `not run (time)` only on guard/machine failure, optional `--hard-cap-minutes` if owner asks). Re-estimated `194` conditions on `8× H200` at **`68–75 min` (`~$41–$46`)**. |
| **N1** Grain vs signal | Added fresh whole-head `grad_head_abs` and `grad_head_signed` at every budget (`0.025`, `0.05`, `0.10`, `p*`, `0.25`). |
| **N2** Plain note in Why on Goat vs FLoat | Added callout in Section 1 stating Goat's informative points are the small budgets (`5%`/`2.5%`) and FLoat (Part 2) is where a decisive comparison at Stage 1's budgets is likelier. |
| **N3** Unmerged vs merged token diffs | Added to `G-setup`: report exact differing-task count vs `removal_check`'s merged Goat; not a stop when accuracy gates pass. |
| **N4** Non-breaking removal at `2.5%`/`5%` | Stated in Section 4: any non-breaking removal row is reported with its 95% CI strictly as description. |
| **N5** Figures | Specified individual seeds, `1.0` `"Goat (whole adapter)"` & `0.0` `"Llama (base)"` lines, filled-clipped + hollow-unclipped stems, and Stage 1 plain arm names in Section 9. |
| **N6** Summary placement | Required not-blind and not-retain-skill statements in the top summary of `RESULTS.md` (Sections 3 & 9). |

* **windflower, Round 2 on `fafc2f7`: 1 blocking (headroom threshold for `P1`/`P1b`), 4 notes.** Applied in **Draft 4** (`e192ded`):
  * **Blocking:** Moved `P1` / `P1b` headroom threshold from `< 0.85` to **`< 0.75`** (`1 - 0.25` on clipped `carried_01 <= 1.0`, matching `P2`'s `< 0.85` = `1 - 0.15`), updated Rule 1, the overall across-budget rule, Section 1, and Figure reference lines, and stated in one line why the two thresholds differ and why `S1`/`S2` have no ceiling branch.
  * **N1–N4:** Named the single sole headline sentence (`P1-abs` at `p = 0.05`, read with `S1-abs`) at the top of the tests section (1); added the multiplicity protection sentence (2); updated the signed-selector expectation at `0.05` for `eap ∈ [0.75, 0.85)` under the corrected `0.75` rule (3); carried Part 2's current `~$42–$47` estimate into the Section 1 callout to the owner as well as Section 8 (4).
* **windflower, Round 3 on `e192ded`: Part 1 (Goat-7B) design APPROVED (0 blocking, 0 notes).** Part 2 (FLoat), code, and freeze explicitly out of scope of `e192ded` approval.
* **Part 1 code (`76ef70d`):** Implemented Part 1 scripts (`goat_lib.py`, `ga.py`, `ga_same.py`, `gscore.py`, `gfigures.py`, `ga_run.sh`, `ga_node.sh`, `watch_ga.py`) and `tests/test_goat_allproj.py` (`8/8` passed + local `GA_SMOKE=1` `n=1==n=8` sharded rehearsal passed with `0.000e+00` diff); `PLAN.md` untouched at `e192ded`.
* **Part 1 (Goat-7B) Freeze (`ed823f2`):** Recorded owner's verbatim spend authorization (`c2d0b3b3-d370-415d-888f-a3fcdf42b89c`: no cap, no timeout, hang guard for both Goat and FLoat), added **"What the code pins"** (including exact `230`-vs-`194` condition accounting), and hardened `watch_ga.py` SSH probe exception handling. Zero changes to any test, bar, arm, budget, ceiling rule, or reporting order from `e192ded`; verified unchanged by windflower.
* **Post-freeze operational amendment (`89a9c6e`, before rental):** Per windflower's freeze-diff finding (`no cap and no timeout`), removed the fixed `WAIT_TIMEOUT = 3600` from `ga.py`'s `wait_for` barrier (leaving `watch_ga.py`'s `25-min` no-progress hang guard as the single authority for stalled runs) and documented the full timeout audit across all `goat_allproj` scripts in **"What the code pins"**. Re-ran `tests/test_goat_allproj.py` (`8/8`) and local `GA_SMOKE=1` `n=1==n=8` sharded rehearsal (`0.000e+00` diff, identical `sets.sha256`). Zero changes to any test, bar, arm, budget, ceiling rule, or reporting order.
* **Attempt 1 (`redacted-rental-id`, 2026-12-02 23:18:21Z–23:38:56Z, `20.6 min` / `$12.31`, terminated & unlisted) + Post-freeze bug-fix amendment (`95db745`, accepted by windflower):** On Attempt 1, all dev/parity/machinery/sign gates and all 8 iterative schedules passed cleanly (`G-norm`, `G-setup`, `G-gain`, `G-faith = 0.7720`, `G-cut = 3.25e-5`, `0/500` dev & `0/6496` held-out token diffs vs `removal_check`, `eap_spearman = 1.0`), and **`0 / 194` held-out conditions were evaluated** because `step_sets` exited `5` on `rand_proj_matched_signed_2@0.05` (`share 0.047187` outside `0.05 ± 0.002`). Root cause: `one_shot_all_signed@0.05` landed at `0.048713`, and 4 independent one-sided `walk_step` fills with `bucket_tol = 0.0005` compounded `-0.001526` below `0.048713` even though every bucket was within `0.0005`. **Two implementation fixes (zero changes to any test, bar, arm, budget, ceiling rule, or reporting order):** (1) tightened `ga.py`'s `bucket_tol` in `stratified_random_fill` from `0.0005`/`0.00025` to **`0.00005`** (strictly tighter than the plan's bucket error bars; verified on Goat's saved dev norms+grads: `97/97` sets pass, `0/36` misses, max per-bucket error `0.000050`, max `|share - p| = 0.001504`); (2) fixed `watch_ga.py`'s `is_active` (`d["items"] if "items" in d else d.get("rentals")`) so empty `{"items": []}` returns `False` instead of `None`. Added regression test in `test_goat_allproj.py`, re-ran unit tests (`8/8`) & sharded rehearsal (`0.000e+00` diff, identical `sets.sha256`).
* **Attempt 2 relaunch authorization (2026-12-03 06:31:56Z, this commit):** Owner authorized relaunch verbatim: *"Yes do it"*. Pre-relaunch offline `sets.json` hashes from Attempt 1's dev artifacts (`95db745` logic, `97` sets / `194` conditions): full `sets.json` SHA-256 = `0298fa18fcb718c1ddb89cd99a35303b4676882e85eaeefc10891c55f5c81b81`; per-set triple/head IDs SHA-256 = `a42f187569e2c8149e35d45c95bb695aa396fce26a4eab3f96653e306aac754e`. Fresh node's `sets.sha256` and per-set IDs hash will be checked against these before Step 2. Zero code changes from `95db745`.
