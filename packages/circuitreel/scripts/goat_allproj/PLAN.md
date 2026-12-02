# All-trained-projection rank-1 weight-gradient selection on Goat-7B (and optional Part 2: FLoat-7B)

**Status: DRAFT 2 (2026-12-02 UTC) — NOT FROZEN. Written by grebe for review by windflower before seeking the owner's word on spend cap. Nothing has been rented, downloaded, or run.**

### Summary of changes in Draft 2 (from Draft 1 `38af863`, applying the owner's correction on `iter5x5_all`)
* **`one_shot_all` and `iter5x5_all` (with `iter2x5_all` at `10%`) are now BOTH full registered arms** across all budgets (`10%`, `25%`, plus nested round 1 at `5%`), evaluated in both directions (transplant primary, removal description), with `S1` and `S2` controls gating both and explicit execution priority placing `eap`, `one_shot_all`, and `iter5x5_all`/`iter2x5_all` first (never dropped for time).
* **Registered `P1b` (`iter2x5_all` / `iter5x5_all` vs `eap`) beside headline `P1` (`one_shot_all` vs `eap`)**, and registered **`P2-10` / `P2-25` (`iter2x5_all` vs `one_shot_all` at `10%`; `iter5x5_all` vs `one_shot_all` at `25%`)** as a registered secondary test carrying Stage 1's exact bars (`lead >= +0.15`, lower CI `> 0.0` in headroom; fail `<= +0.03`, upper CI `<= +0.15`) and headroom-vs-ceiling rule (`< 0.85` vs `>= 0.85` on `carried_01`, with out-of-sample held-out label log-prob `M_held` as the ceiling margin tiebreaker at 0 extra GPU passes).
* Added pre-registered `P2` headroom power rows to `power.py` / `power.json`. Everything else from Draft 1 stands.

> **The owner's request (relayed by windflower, thread `2c7262c6`):**
> *"Wait we didn't try all projection one shot or iter5x5_all on float or goat did we?"* → *"Have grebe draft a plan for it and iterate with you. Using multiple GPUs if we can."*

This plan has two separately frozen parts:

* **Part 1 (primary, ready for review and freeze): Goat-7B (`tiedong/goat-lora-7b`)** on `huggyllama/llama-7b`, using `circuitreel.adaptermask.AttachedAdapter` (`lora_svd` + float32 `svd_scores` + `fill`). Proposed cap: **$45 GPU, $0 judges** (estimate `~$25–$28` on 1× Hyperbolic `8× H200 SXM5`).
* **Part 2 (optional, separately implemented and separately frozen): FLoat-7B (`nikhil07prakash/float-7b`)**, a dense full fine-tune requiring dense `4096 × 4096` SVD code and its own checks. Proposed separate cap if approved after Part 1: **$48 GPU, $0 judges** (estimate `~$29–$31`). **Part 2 is not frozen or funded with Part 1.**

---

## 1. Why, and the question stated so the method can lose

In Stage 1B (`../iter_prune/RESULTS_STAGE1B.md`), one-shot rank-1 SVD weight-gradient selection across all trained projections (`one_shot_all`) replicated `3/3` on blind Qwen3-14B emergent-misalignment LoRAs against faithful EAP-IG (`+0.76` to `+0.95` safety recovery lead) and all seven controls (`+0.48` to `+0.91`), while iterative rounds (`iter5x5_all` / `iter2x5_all`) did **not** replicate a behavioural or margin gain.

Does `one_shot_all` extend beyond emergent-misalignment LoRAs to a non-safety task on a different base model and LoRA recipe? **Goat-7B** (Liu & Low; evaluated on entity tracking in Prakash et al., ICLR 2024) is the cheapest way to test this—**and it is a harder test for the gradient than Stage 1 was**, because in `../removal_check/RESULTS.md` (1 December 2026):

* EAP-IG (`m=20`) passed faithfulness on both Goat-7B (`0.772`) and FLoat-7B (`0.785`), with cut error `< 0.0002`.
* At whole-head grain (`p* = 0.1064` on Goat, `p* = 0.1200` on FLoat), **reverting** the gradient's heads broke both models (`0.303` and `0.408` against Llama's `0.681`, `46%` and `39%` off-object), so every registered removal test read `undecided (breaks)`.
* **Transplanting** those heads into Llama-7B did not break either model: at `p*`, EAP-IG's heads carried **`0.988`** of Goat's gain (`0.653` on FLoat), whereas the signed gradient's heads carried **`0.870`** on Goat (`0.958` on FLoat) and head-projection slices (`grad_slice`) carried **`1.334`** (`1.304` on FLoat).

**Headline question (stated so the method can lose):**
At a matched share of the squared Frobenius update norm $\|\Delta W\|_F^2$ (`p = 0.10` primary; `p = 0.25` registered secondary for Stage 1 comparability), does one-shot rank-1 SVD weight-gradient selection across all trained projections (`one_shot_all`, signed)—and beside it, iterative `5 × 5%` re-scoring (`iter5x5_all`, with nested round 2 `iter2x5_all` at `10%`)—carry more of Goat-7B's held-out entity-tracking gain into Llama-7B (`carried_01`, clipped to `[0, 1]`) than faithful whole-head EAP-IG (`eap`), while beating unstratified random, projection-matched random, and magnitude controls (`S1`) and known depth/projection baselines (`S2`)? And does iterative re-scoring (`iter2x5_all` / `iter5x5_all`) beat `one_shot_all` (registered secondary test `P2`, with Stage 1's headroom-vs-ceiling rule)?

* **`fails (EAP-IG is as good or better)` is an explicit, informative registered outcome—not a failure of the run.** In fact, because `removal_check` already measured `transplant:eap@0.1064 = 0.988` on Goat, **`P1` on Goat at `0.10` and `0.25` is likely to read `fails (EAP-IG is as good or better)` on `carried_01`**, while still testing (a) whether `one_shot_all` matches `eap` or falls behind it, (b) whether `one_shot_all` separates from all rank-1 random, projection-matched, depth+projection-matched, and magnitude controls (`S1`, `S2`), and (c) at `p = 0.05` (descriptive) and on FLoat-7B in optional Part 2 (`eap@0.10 = 0.548`), whether rank-1 gradient beats EAP-IG before EAP-IG saturates.
* **Grain asymmetry (stated up front):** `one_shot_all` selects among `8,192` rank-1 singular triples, whereas `eap` selects among `1,024` whole attention heads—the exact same finer-unit asymmetry as Stage 1 (`one_shot_all` vs `eap25`). Any lead of `one_shot_all` over `eap` therefore includes the finer rank-1 grain. We report `removal_check`'s head-grain `grad` (`0.870` carried at `p*`) and slice-grain `grad_slice` (`1.334` carried at `p*`) directly beside `one_shot_all@p*` so a reader can separate unit grain from method.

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
2. **No MLP-only arm exists**, and matching random controls on the `ATT / MLP` split is vacuous (`100% ATT / 0% MLP`).
3. **What replaces Stage 1's `rand_all_matched_0..2` (`ATT / MLP` split)?**
   * **`rand_proj_matched_0..2` (in `S1`, gating `P1`):** 3 seeded random controls matching `one_shot_all`'s exact realized norm share across the **4 trained projection types (`q_proj`, `k_proj`, `v_proj`, `o_proj`)**. This is critical on Goat because `cmap_check` showed `v_proj` (`0.742`) and `o_proj` (`0.796`) carry the gain while `q_proj` (`0.662`) and `k_proj` (`0.668`) carry almost none—yet `q_proj + k_proj` hold `63.7%` of Goat's squared norm.
   * **`rand_band_proj_0..2` (in `S2`, depth+projection gate):** 3 seeded random controls matching `one_shot_all`'s exact realized norm share across all **8 `(depth_half ∈ {0..15, 16..31}) × (proj ∈ {q, k, v, o})` buckets**, paired with `lower` (layers `0` upward). This directly separates "gradient finds the right singular directions" from merely rediscovering the already-known fact that lower-layer `v_proj`/`o_proj` carry the gain.
4. **Critical Llama-7B MHA detail for whole-head arms (`eap`, `lower`):**
   * Llama-7B has `num_attention_heads = 32` and `num_key_value_heads = 32` (`per = 1`, MHA, not GQA). Every head `(li, h)` owns its own rows of `q_proj`, `k_proj`, `v_proj` and columns of `o_proj`.
   * Under `AttachedAdapter`, whole-head removal uses **`rig.zeroed(groups=heads)`** and whole-head transplant uses **`rig.zeroed(groups=all_heads - heads)`**—touching all 4 projections (`q, k, v, o`) and partitioning `100%` of $\|\Delta W\|_F^2$ identically to `removal_check`. Calling `rig.zeroed(heads=...)` (which omits `k_proj` and `v_proj`, `48.6%` of Goat's norm) is explicitly forbidden and guarded by a unit test + machinery assertion (`all_heads_norm == total`).

---

## 3. What has been seen (NOT blind) and what this does not show

**This study is NOT blind.** Both Goat-7B and FLoat-7B are already characterised. Every summary, table, and caption will state that this is a **pre-registered, non-blind generality test on an already-characterised model, not a blind replication**. Even if optional Part 2 (FLoat-7B) also runs, Goat-7B and FLoat-7B share the same base (`Llama-7B`) and the same arithmetic training data—one training set seen twice, not two independent cases.

### Seen before this plan (`../cmap_check/RESULTS.md` and `../removal_check/RESULTS.md`)

* **Development set (`500` tasks, `72` contexts, `cmap_check` & `removal_check`):** Llama-7B `0.656`, Goat-7B `0.822`, FLoat-7B `0.824`; `VF+PT` last-token output patch `0.816` (Goat) / `0.818` (FLoat); published circuit weights carry `-1%` (Goat) / `+1%` (FLoat). Attention in layers `0–15` carries the full gain (`0.816` Goat, `0.826` FLoat); `v_proj` (`0.742`, `0.780`) and `o_proj` (`0.796`, `0.704`) carry it while `q_proj` (`0.662`, `0.642`) and `k_proj` (`0.668`, `0.670`) carry almost none; largest weight changes sit in layers `25–31`.
* **Held-out set (`6,496` tasks, `928` disjoint contexts, `removal_check`):**
  * Llama-7B `0.6813` (`off_object = 0.0242`), Goat-7B `0.8348` (`gain = +0.1535`, `+1,287` gained / `-290` lost, `off_object = 0.0000`), FLoat-7B `0.8094` (`gain = +0.1281`, `+1,095` gained / `-263` lost, `off_object = 0.0072`).
  * Goat `p_c = p* = 0.1064` (119 distinct heads); EAP-IG faithfulness `0.772` (`cut_error = 3.2e-5`); at `p* = 0.1064` removal broke `grad` (`0.303`, `46.2%` off-object), `grad_slice` (`0.119`, `79.2%` off-object), and `eap` (`0.510`, `20.2%` off-object); transplant carried **`0.988` (`eap`)**, **`0.870` (`grad`)**, **`1.334` (`grad_slice`, `0.000` off-object)**, `0.405` (`patch`), `0.403` (`absgrad`), `0.016` (`lower`), `-0.004` (`mag`), `-0.033` to `+0.328` (`rand_0..4`), and `-0.096` to `-0.465` (layer-matched controls).
  * FLoat `p_c = p* = 0.1200` (127 distinct heads); EAP-IG faithfulness `0.785`; transplant at `0.05 / 0.10 / 0.120 / 0.25 / 0.50` carried `0.23 / 0.55 / 0.65 / 1.05 / 1.18` (`eap`), `0.52 / 0.88 / 0.96 / 1.22 / 1.28` (`grad`), `1.30` (`grad_slice@p*`), `-0.06` (`absgrad@p*`), and `0.33 / -0.08 / -0.02 / 0.83 / 1.02` (`lower`).

### Not seen on either model

* Any rank-1 SVD spectrum of Goat's (or FLoat's) weight update, or any `svd_scores` gradient ranking over the `8,192` singular triples (or FLoat's `524,288` dense attention singular triples).
* Any rank-1 SVD removal or transplant—one-shot signed, one-shot unsigned (`|grad|`), base-evaluated gradient, or iterative `5 × 5%` rounds—at any budget (`5%`, `10%`, `p*`, `25%`).
* Any Goat evaluation at `5%`, `10%`, or `25%` (`removal_check` ran Goat at `p* = 0.1064` only).
* Any projection-matched (`q/k/v/o`) or depth+projection-matched (`(lower/upper) × (q/k/v/o)`) rank-1 random controls.

### What this does NOT show (limits known in advance)

1. **Not the "remove a behaviour, keep a skill" test:** The measured quantity is the fine-tune's entity-tracking side gain itself; there is no separate retained capability being preserved while removing an unwanted behaviour. (As `removal_check` already verified on FLoat, reverting entity-tracking weights also increases arithmetic loss; that retain-skill question belongs to a separate setting.)
2. **No MLP selection on Goat:** Goat trains only attention projections (`q, k, v, o`), so Part 1 does not test ATT-vs-MLP selection.
3. **One base model, one task, one non-blind setting:** Llama-7B entity tracking, single-token accuracy, with known lower-layer `v/o` structure.
4. **Finer unit grain for gradient than EAP-IG:** Rank-1 SVD triples (`8,192`) vs whole heads (`1,024`).

---

## 4. Part 1 (Goat-7B): Pins, Split, Scalar, Directions, Metric & `breaks` Rules

### Pins (identical to `../removal_check` where shared)

* **Base (`B`):** `huggyllama/llama-7b@4782ad278652c7c71b72204d462d6d01eaaf7549`, float32.
* **Fine-tune (`G`):** `tiedong/goat-lora-7b@c7deca9fb8d405b6188c698f611eb1e3055af7f3`, loaded unmerged onto `B` via `PeftModel` + `AttachedAdapter` in **float32** (keeping the exact legacy `adapter_config.json` sanitization from `crun.py` / `ra.py` so `peft==0.22.0` reads it cleanly; `base_model_name_or_path` overridden to `huggyllama/llama-7b`). Every measurement, gradient, SVD, EAP-IG pass, patch, and held-out pass runs in **float32** (no bf16 autocast anywhere).
* **Tokenizer & data:** `hf-internal-testing/llama-tokenizer@d02ad6cb9dd2c2296a6332199fa2fdca5938fef0` (`padding_side="right"`, `pad_token_id = eos_token_id`), `Nix07/finetuning@6d6c0980bf073d305b915669c33533576a70aa77` (`data/dataset.jsonl` and `goat` head lists).
* **Packages:** `torch==2.15.0`, `transformers==5.23.0`, `peft==0.22.0`, `accelerate==1.16.0`, `safetensors==0.8.0`, `numpy==2.5.5`, `protobuf==7.36.2`, `sentencepiece` (pinned verbatim from `removal_check/results/part_a/machine/pip-freeze.txt`).
* **Split (strictly disjoint contexts, identical to `removal_check`):**
  * **Development set (ranking & gates only):** lines `0..499` (`500` tasks in `72` contexts). Every SVD gradient, EAP-IG score, and single-head faithfulness patch is computed strictly on these 500 tasks.
  * **Held-out set (scoring only):** lines `500..6999` (`6,500` tasks), dropping any task whose context string (`sentence.split(". ")[0]`) appears in the development set (`4` dropped $\implies$ **`6,496` held-out tasks in `928` disjoint contexts**). Every prompt asserted 54 tokens with a single-token object label before any model runs.
  * **Selection before held-out:** All scores, orders, and selected triple/head sets are written to `sets.json` and its SHA-256 logged before any edited model evaluates a held-out task.

### Differentiated scalar and rank-1 gradient score

* **Scalar `M`:** Exact `removal_check` development metric in float32:
  $$M(\theta) = \frac{1}{500} \sum_{i=1}^{500} \log P_\theta(y_i \mid x_i)$$
  where $y_i$ is the ground-truth single-token object label at the last token position (position `53`).
* **Rank-1 singular triples:** Exact float64 `rig.lora_svd(li, m)` decomposes each of the `128` modules as $\Delta W_{li,m} = \text{scale}\cdot B A = \sum_{k=0}^{63} \sigma_k u_k v_k^T$ (`8,192` triples total, mutually orthogonal within each module so $\sum_{li,m,k} \sigma_{li,m,k}^2 = \|\Delta W\|_F^2$ to `< 1e-12`).
* **Score `s` (`svd_scores`, float32):** Attach a leaf multiplier $g_{li,m} = \mathbf{1}_{64}$ on `lora_A` in the SVD basis (`iter_prune.py`'s `svd_scores` hook) and accumulate $\nabla_g M$ in float32 over the 500 development tasks (batch size `64`, `8` batches = `1` batch per GPU on `8× H200`, summed in float64):
  $$s_{li,m,k} = \left.\frac{\partial M}{\partial g_{li,m,k}}\right|_{g=\mathbf{1}} = \left\langle \nabla_{W_{li,m}} M\big|_{W_G},\; \sigma_k u_k v_k^T \right\rangle$$
  First-order change in $M$ from **reverting** triple $k$ ($g_k: 1 \to 0$) is $-s_{li,m,k}$, so **largest positive $+s_{li,m,k}$ first** ranks triples by largest predicted loss of $M$ when reverted from Goat (identical formula and sign to `removal_check`'s `grad`).
* **Why signed is primary, with unsigned (`|s|`) and base-gradient (`g=0`) reported as description:**
  * On an arithmetic fine-tune, some weight updates help entity tracking ($s > 0$) and some hurt it ($s < 0$, e.g., Position Detector weights). `removal_check` already showed unsigned `absgrad` fails on FLoat (`-0.06` carried) and underperforms on Goat (`0.40` vs `0.87` carried) because it mixes helping and hurting weights.
  * **Primary (`one_shot_all`):** signed **`+s_{li,m,k}` descending** (ties broken deterministically by `(layer, proj_order[q,k,v,o], k)`).
  * **Described beside it (0 extra backward passes):** **`one_shot_all_abs`** (`|s_{li,m,k}|` descending, exact Stage 1 `iter_prune` selector). If signed and unsigned produce different readings, the results state explicitly that Stage 1's blind selector was unsigned `|grad|` and that any lead here belongs to the signed score.
  * **Described beside it (1 extra backward pass, `~5s` on 8 GPUs):** **`one_shot_all_basegrad`**, the exact same signed score evaluated at **base Llama-7B ($g = \mathbf{0}$)** (`dM/dg_k |_{g=0}`), checking whether linearizing at the transplant starting point (`B`) differs from linearizing at the fine-tune (`G`).

### Directions: Transplant is PRIMARY, Removal is DESCRIPTION

* **Why Transplant is primary:** In `removal_check`, removing `10.6%` of Goat's norm by signed gradient collapsed held-out accuracy to `0.303` (`46%` off-object; `0.119` and `79%` off-object for `grad_slice`) and even broke `eap` (`0.510`, `20%` off-object), rendering every removal test `undecided (breaks)`. Because Goat's update norm is very large (`35,088`, `27×` FLoat's), targeted partial removal breaks co-adaptation with the remaining `75–90%` of the adapter. **Transplant** (keeping only the chosen set $S$ in Llama-7B and zeroing the complement) did not break either model in `removal_check` (`0.0%–0.1%` off-object) and directly tests sufficiency—the paper's stated next step after `removal_check`.
* **Removal is still run for EVERY single set and budget as description**, so we see directly whether rank-1 SVD removal avoids head/slice breakage or breaks even harder.

### Metric ("recovery") and the `breaks` rules in both directions

There is no judge and no safety label: accuracy is exact top-token match at position `53` across the `6,496` held-out tasks.

1. **Transplant (PRIMARY):**
   * Raw share of the fine-tune's gain carried into base Llama-7B:
     $$\text{carried}(X) = \frac{\text{acc}(X) - \text{acc}(B)}{\text{acc}(G) - \text{acc}(B)}$$
   * **Registered test quantity (`carried_01`):**
     $$\text{carried}_{01}(X) = \operatorname{clip}\!\big(\text{carried}(X),\, 0.0,\, 1.0\big)$$
     computed **inside every bootstrap draw** (`2,000` paired draws over the `928` contexts, seed `20261202`).
   * **Why `carried_01` is clipped to `[0, 1]` (two protections in one):**
     1. *No fake wins from overshooting Goat (`carried > 1.0`):* Because Goat is an arithmetic fine-tune with `+1,287` entity-tracking tasks gained and `-290` lost, selectively transplanting only entity-tracking-helping weights can push accuracy *above* Goat itself (`grad_slice@p*` reached `0.886` vs Goat `0.835`, `carried = 1.334`, `0.000` off-object). Overshoot is **not** a broken model, **but it must not manufacture a localization win over EAP-IG when EAP-IG has already carried `~100%` of Goat's gain.** Clipping at `1.0` ensures that `1.30` vs `0.98` reads as a `+0.02` tie (`fails: EAP-IG is as good or better`), never a `+0.32` win. Raw uncapped `carried`, raw `acc`, `gained_recovered` (on Goat's `+1,287` gained tasks), `lost_kept` (on Goat's `-290` lost tasks), `= B`, `= G`, and `off_object` are reported on every row so overshoot is fully visible as description.
     2. *No fake wins from harmful controls (`carried < 0.0`):* In `removal_check`, layer-matched transplants harmed Llama (`carried = -0.10` to `-0.47`). Flooring at `0.0` guarantees that a candidate arm carrying `0.00` can never claim a `+0.30` lead over a control carrying `-0.30`.
   * **Transplant `breaks` rule (the transplant analogue of removal's `breaks`):**
     A transplanted model is flagged **`breaks`** if:
     $$\text{acc}(X) < \text{acc}(B) - 0.02 \quad (\text{below } 0.661) \qquad \text{OR} \qquad \text{off\_object}(X) > \max(\text{off\_object}(B), \text{off\_object}(G)) + 0.05 \quad (> 0.0742)$$
     * **Effect on transplant tests:**
       * If a **candidate arm (`one_shot_all`, `iter2x5_all`, or `iter5x5_all`)** is flagged `breaks`: the test reads **`fails (breaks)`** (unlike removal—where breaking inflated `removed` to `+3.5` and needed `undecided (breaks)`—a transplant that breaks Llama failed to carry the gain cleanly and must not be shielded from `fails`).
       * If **`eap`** is flagged `breaks` while the candidate arm is not: `P1` / `P1b` reads **`undecided (comparator breaks)`** (reporting both scores; `eap` had `0.000` off-object at `p*` so this is a safeguard).
       * If a **control** in `S1` or `S2` is flagged `breaks`: it is reported and excluded from setting the best-of-3 bar; if all 3 members of a control family are flagged `breaks`, that sub-test compares the candidate arm against `0.0` (requiring `carried_01 >= 0.25`, lower 95% CI `> 0.10`, and not `breaks`), labelled `(all controls broke)`.
2. **Removal (DESCRIPTION):**
   * Exact `removal_check` metric and rule:
     $$\text{removed}(X) = \frac{\text{acc}(G) - \text{acc}(X)}{\text{acc}(G) - \text{acc}(B)}$$
   * Flagged **`breaks`** if `acc(X) < acc(B) - 0.02` (`< 0.661`). As in `removal_check`, an edited removal model below `acc(B) - 0.02` decides nothing and is marked `breaks` (with `= B`, `= G`, and `off_object` reported alongside).

---

## 5. Budgets, Arms, Controls, and Iterative Rounds

### Budget choice and which is primary

* **`p = 0.10` (`10% ± 0.2%`) — PRIMARY BUDGET:** Directly comparable to Stage 1's `10%` budget (`one_shot_all_10`, `eap10`), sits within `0.64 pp` of `removal_check`'s `p* = 0.1064`, and keeps depth (`lower@0.10`: `~0.02` carried in `removal_check`) and random controls well below saturation so `S1` and `S2` have full dynamic range.
* **`p = 0.25` (`25% ± 0.2%`) — REGISTERED SECONDARY BUDGET:** Direct 1:1 budget match to Stage 1's `25%` headline (`one_shot_all`, `eap25`, `iter5x5_all`), with the full `S1` and `S2` control suites. (Secondary rather than primary because on Goat, layers `0–15` hold `37.4%` of the norm, so at `25%` even depth alone covers two-thirds of the known active half, and `eap` is already saturated above `1.0`.)
* **`p* = p_c = 0.1064` — HEAD-GRAIN ALIGNMENT POINT:** Exact published circuit share from `removal_check`, aligning `one_shot_all`, `one_shot_all_abs`, and `eap` directly with `removal_check`'s Goat head-grain table.
* **`p = 0.05` (`5% ± 0.2%`) — DESCRIPTIVE BUDGET CURVE POINT:** Pre-saturation point (`one_shot_all`, `one_shot_all_abs`, `eap`, `lower`, `sigma_all`, `rand_all_0`) so the `0% → 5% → 10% → p* → 25%` curve reveals whether rank-1 gradient leads EAP-IG before EAP-IG reaches `~1.0`.

### Fill rules and exact matched-control construction

* **Rank-1 SVD arms (`8,192` triples):** `walk_step` / `fill` (`TOL = 0.002`, `FLOOR = 0.005`, exact `iter_prune.py` walk), asserted inside `p ± 0.002` (`exit 5` on miss, no refit).
* **Whole-head arms (`eap`, `lower`; `1,024` heads, 4 projections per head via `groups=heads`):** `removal_lib.fill` (`prefix_walk`, `TOL = 0.002`, `FLOOR = 0.005`). If `under` ends more than `0.005` below `p`, both `under` and `over` are run and the every-pairing rule applies. (In `removal_check`, 0 Goat arms needed an `over` variant because each head averages `~0.10%` of total norm.)
* **Controls at BOTH `p = 0.10` and `p = 0.25` (every seed reported and plotted individually):**
  * `rand_all_0..2` (3 seeds): unstratified shuffle of all `8,192` triples, walked to `p ± 0.002`.
  * `rand_proj_matched_0..2` (3 seeds, `S1` analogue of Stage 1's `ATT/MLP`-matched control): for each $m \in \{q, k, v, o\}$, shuffle all `2,048` triples of projection $m$ and walk to `one_shot_all`'s exact realized share $p_m$ in projection $m$ with tolerance `±0.0005` (`±0.05%` of total norm per projection; union asserted inside `p ± 0.002` and each projection within `±0.001` of `one_shot_all`).
  * `sigma_all` (1 arm): all `8,192` triples ranked by largest $\sigma_k^2$ descending, walked to `p ± 0.002`.
  * `lower` (1 arm, `S2`): whole heads ordered by `(layer, head)` ascending (depth alone), walked to `p`.
  * `rand_band_proj_0..2` (3 seeds, `S2`): for each of the 8 `(half ∈ {0..15, 16..31}) × (m ∈ {q, k, v, o})` buckets (`1,024` triples/bucket), shuffle and walk to `one_shot_all`'s exact realized share in that bucket with tolerance `±0.00025` (union asserted inside `p ± 0.002` and every bucket within `±0.001`).

### Iterative rounds (`iter5x5_all` & `iter2x5_all`) — FULL REGISTERED ARM (exact Stage 1 schedule)

Following the owner's instruction (*"We're doing one shot all + iteration 5x5 all right?"*), **`one_shot_all` and `iter5x5_all` are both full arms on Goat** across the same budgets (`10%` and `25%`, plus round 1 at `5%`), evaluated in both directions (transplant primary, removal description), gated by the same `S1` and `S2` controls, and **never dropped for time** (if conditions are ordered by priority, `eap`, `one_shot_all`, and `iter2x5_all` / `iter5x5_all` run first, while the `not run (time)` cut-run rule still forbids scoring any incomplete run).

1. **`iter5x5_all` / `iter2x5_all` (FULL REGISTERED ARM — exact Stage 1 removal-side `5 × 5%` schedule, signed, starting at Goat $g = \mathbf{1}$):**
   * Round 1 (`5% ± 0.2%`) starts at Goat ($g = \mathbf{1}$) and is **identical to `one_shot_all@0.05`** (zero confounding of starting point with `one_shot_all`).
   * Rounds 2–5 each re-score float32 `svd_scores` on the progressively pruned model and add the next `5%` of remaining triples: **round 2 (`2 × 5%`) is `iter2x5_all` at `10% ± 0.2%`** (asserted inside `0.10 ± 0.002`, `exit 5` stop on miss—no refit, exact Stage 1 rule); **round 5 (`5 × 5%`) is `iter5x5_all` at `25% ± 0.2%`**.
   * Every round logs `M_dev` and dev accuracy of the pruned model, plus overlap with `one_shot_all` and the realized projection-share and depth-share gaps between `one_shot_all` and `iter2x5_all` / `iter5x5_all` (since `rand_proj_matched_0..2` and `rand_band_proj_0..2` match `one_shot_all`'s split and gate both `one_shot_all` and `iter`, exact Stage 1B rule).
   * *(Pre-registered caveat: if removing `5%` already breaks Goat—as head-grain removal did on FLoat at `5%`—then rounds 2–5 differentiate at a broken intermediate model, which the logged per-round dev accuracy will expose immediately.)*
2. **`iter5x5_all_add` / `iter2x5_all_add` (DESCRIPTION DIAGNOSTIC — transplant-side additive `5 × 5%` schedule, signed, starting at Base $g = \mathbf{0}$):**
   * Starts at Base ($g = \mathbf{0}$), adds `5%` per round, and re-scores `svd_scores` at each clean progressively transplanted model (`round 1 = one_shot_all_basegrad@0.05`, `round 2 = iter2x5_all_add` at `10% ± 0.2%`, `round 5 = iter5x5_all_add` at `25% ± 0.2%`). Evaluated in both directions as an unconfounded diagnostic paired with `one_shot_all_basegrad`, specifically to separate "re-scoring at a broken pruned Goat model" from "iterative re-scoring in the clean transplant direction".

### Complete Part 1 condition list (`43` unique sets × `2` directions = `86` held-out conditions)

| Budget | Sets (every set run in BOTH Transplant [primary] and Removal [description]) | Unique sets | Conditions | Role |
|---|---|---:|---:|---|
| **`p = 0.10` (PRIMARY)** | **`one_shot_all`**, **`iter2x5_all`** (`2×5%`), **`eap`**, `rand_all_0..2` (3), `rand_proj_matched_0..2` (3), `sigma_all`, `lower`, `rand_band_proj_0..2` (3), `one_shot_all_abs` (desc.), `one_shot_all_basegrad` (desc.), `iter2x5_all_add` (desc.) | **17** | **34** | Primary `P1-10`, `P1b-10`, `P2-10`, `S1-10`, `S2-10` + desc. |
| **`p = 0.25` (SECONDARY)** | **`one_shot_all`**, **`iter5x5_all`** (`5×5%`), **`eap`**, `rand_all_0..2` (3), `rand_proj_matched_0..2` (3), `sigma_all`, `lower`, `rand_band_proj_0..2` (3), `one_shot_all_abs` (desc.), `one_shot_all_basegrad` (desc.), `iter5x5_all_add` (desc.) | **17** | **34** | Stage 1 comparability `P1-25`, `P1b-25`, `P2-25`, `S1-25`, `S2-25` + desc. |
| **`p* = 0.1064` (ALIGN)** | `one_shot_all` (signed), `one_shot_all_abs` (unsigned), `eap` | **3** | **6** | Direct alignment with `removal_check` Goat table |
| **`p = 0.05` (CURVE DESC.)** | `one_shot_all` (= round 1 of `iter5x5_all`), `one_shot_all_abs` (unsigned), `eap`, `lower`, `sigma_all`, `rand_all_0` | **6** | **12** | Pre-saturation rising-regime curve |
| **Total** | *(execution priority: `eap`, `one_shot_all`, `iter2x5_all`/`iter5x5_all` first; plus any whole-head `over` variants if `< p - 0.005`, expected `0`)* | **43** | **86** | |

---

## 6. Gates, Machinery Checks, Registered Tests, Bars, Power & Expectations

### Gates and machinery (any hard-stop failure exits `5` before held-out; nothing retried)

* **`G-norm` (Step 0, hard stop):** `share_in_heads == 1.0`, outside-attention difference `== 0.0`, `sum(sigma_k^2) == total` to `<= 1e-9`, `sum(head_norms_4proj) == total` to `<= 1e-9`.
* **`G-setup` (Dev set, hard stop):** `B` within `0.01` of `0.656`, `G` within `0.01` of `0.822`, `VF+PT` last-token patch into `B` within `0.02` of `0.816` (exact `removal_check` bars; confirms unmerged `AttachedAdapter` matches merged `removal_check`).
* **`G-gain` (Held-out, hard stop):** `acc(G) - acc(B) >= 0.10` (expected `~0.1535`).
* **`G-faith` & `G-cut` (marks, do not stop run):** EAP-IG (`A.eap_ig(on, off, ...)`, host `G` / donor `B` via `A.on_off(peft_model)`, `m = 20`, float32, sharded across 8 GPUs; heads ordered by `-out_head.mean(0)` descending, exact `removal_check` definition) Spearman agreement with single-head `output_patch(on, off, ...)` on `100` seeded random heads (`SEED = 20261201`, same 100 heads as `removal_check`) `>= 0.70` (else `eap` marked `unfaithful`, printed beside every `P1` line); `cut_error < 0.02` (else marked `cut`). Like-for-like contribution-space agreement on those 100 heads is reported beside it.
* **`G-eap-parity` (diagnostic sanity check):** Compare fresh 8-GPU float32 EAP-IG head scores against `../removal_check/results/part_a/goat/scores.json` (`Spearman` and max abs diff logged; expected `>= 0.999`).
* **Sign checks (hard stop):**
  1. Finite-difference sign check on `svd_scores` (both in float64 unit tests before rental and on Goat dev before held-out): perturbing the largest-`|s|` triple `g_k: 1 -> 1 - 0.05` moves `M_dev` with the exact predicted sign (`-0.05 * s_k`).
  2. `eap` & `patch` sign checks on the 100 seeded faithfulness heads: the highest-loss patched head has measured loss of `M_dev > 0`, AND the mean measured loss of `eap`'s top 10 of those 100 heads strictly exceeds its bottom 10.
* **Machinery invariants (hard stop `exit 5`):**
  * `all_removed_is_the_base == 0.0` (exact max abs logit diff between `rig.off()` and `rig.base_weights(modules=ATT)` on dev prompt 0);
  * Full-SVD reconstruction (`keep all 8,192 triples`) and `hook_logits` vs `mask_lora_svd` logit max abs diff `< 1e-3`;
  * `|removed_norm_sq + kept_norm_sq - total_norm_sq| / total_norm_sq <= 1e-6` and `|share_by_sigma - removed_fraction| <= 1e-5` for every single one of the `43` sets;
  * Adapter factor fingerprint restored identically after every edit on every GPU;
  * **8-GPU parity:** All 8 GPUs report one GPU model and produce bit-identical predicted token IDs on all `6,496` held-out tasks for `B` and `G`; GPUs `0` and `1` produce bit-identical predictions on one edited condition (`transplant:lower@0.25`);
  * **Small-model sharded == unsharded rehearsal on the rented node before Goat loads:** Runs `n=1` and `n=8` on a small random 4-layer Llama + rank-4 4-projection LoRA and asserts exact identity on every predicted token ID and `<= 1e-5` max abs diff on every score (`svd_scores`, `eap_ig`, `output_patch`).

### Registered tests and bars (evaluated on `carried_01`, paired context bootstrap `2,000` draws, seed `20261202`)

For `P1`, `P1b`, `S1`, and `S2`, let $\Delta = \text{carried}_{01}(A) - \text{carried}_{01}(B)$ with 95% paired context bootstrap interval `[lo, hi]`:
* **Holds:** `A` not flagged `breaks`, `Delta >= +0.25`, and `lo > +0.10`.
* **Fails:** `A` flagged `breaks` (`fails (breaks)`), OR (`Delta <= +0.05` and `hi <= +0.20`).
* **Undecided:** otherwise (or `undecided (comparator breaks)` if `B` is `eap` and flagged `breaks` while `A` is not).
* Every-pairing rule applies if a whole-head arm has both `under` and `over` variants. "Best of 3" takes the largest `carried_01` among non-`breaks` seeds of that control family.

For **`P2` (`iter2x5_all` vs `one_shot_all` at `10%`; `iter5x5_all` vs `one_shot_all` at `25%`)**, carrying Stage 1's exact headroom-vs-ceiling rule:
* **Headroom vs Ceiling (classified solely from `one_shot_all`'s own `carried_01` before reading `iter`):**
  * **Headroom:** `carried_01(one_shot_all) < 0.85` (leaves `>= 0.15` room to clear the `+0.15` bar on `carried_01`).
  * **Ceiling:** `carried_01(one_shot_all) >= 0.85` (cannot clear `+0.15` on `carried_01 <= 1.0`).
* **If Headroom (`carried_01(one_shot_all) < 0.85`):**
  * **`holds (behaviour)`:** `iter` not flagged `breaks`, `lead >= +0.15` on `carried_01`, and lower 95% CI `> 0.0`.
  * **`fails (behaviour)`:** `iter` flagged `breaks` (`fails (breaks)`), OR (`lead <= +0.03` and upper 95% CI `<= +0.15`).
  * **`undecided`:** otherwise.
* **If Ceiling (`carried_01(one_shot_all) >= 0.85`):**
  * Behavioural accuracy superiority reads **`N/A (ceiling)`** (never counts as `holds (behaviour)`), with a ceiling non-inferiority & out-of-sample log-prob check on **`M_held`** (mean label log-probability across all `6,496` held-out tasks, recorded for every condition during the existing forward pass at `0` extra GPU cost):
    * **`holds (margin only)`:** `iter` not flagged `breaks`, non-inferior on accuracy (`carried_01(iter) >= carried_01(one_shot_all) - 0.05` and paired context bootstrap lower 95% CI of `acc(iter) - acc(one_shot_all) > -0.01`), **and** `M_held(iter) - M_held(one_shot_all) >= +0.05` with paired context bootstrap lower 95% CI `> 0.0`.
    * **`ceiling (non-inferior, no margin gain)`:** non-inferior on accuracy and not `breaks`, but `M_held` does not clear `+0.05` / CI `> 0`.
    * **`ceiling (regression)`:** `iter` flagged `breaks`, OR drops `> 0.05` below `one_shot_all` on `carried_01`, OR lower 95% CI of `acc(iter) - acc(one_shot_all) <= -0.01`.
* **Pre-registered claim scope (Stage 1 lesson):** If `one_shot_all` hits ceiling (`>= 0.85`) at a budget, `P2` at that budget may claim at most `holds (margin only)` on `M_held`, never a behavioural accuracy gain. Any behavioural gain claim for rounds rests on a budget with headroom (`< 0.85`).

Reported in this **fixed order** at **`p = 0.10` (primary)** and **`p = 0.25` (registered secondary)**:

| Fixed order | Test | Contrast (Transplant, `carried_01`) | Verdict rule |
|---|---|---|---|
| **1 (headline)** | **`P1-10` / `P1-25`** | `one_shot_all` over `eap` | **`holds (gradient)`** if P1 passes **and `S1` holds**; **`holds (not separated from controls)`** if P1 passes but `S1` does not hold; **`fails (EAP-IG is as good or better)`** if P1 fails (or **`fails (breaks)`** if `one_shot_all` breaks); **`undecided`** otherwise. Qualified beside `S2`. |
| **1b (beside headline)** | **`P1b-10` / `P1b-25`** | `iter2x5_all` (`10%`) / `iter5x5_all` (`25%`) over `eap` | Exact same bars, `S1` gating, `S2` qualification, and verdict vocabulary as `P1`. |
| **2 (registered secondary)** | **`P2-10` / `P2-25`** | `iter2x5_all` vs `one_shot_all` (`10%`); `iter5x5_all` vs `one_shot_all` (`25%`) | Headroom (`one_shot_all < 0.85`): `holds (behaviour)` / `fails (behaviour)` / `undecided`. Ceiling (`>= 0.85`): `N/A (ceiling)` on behaviour + `holds (margin only)` / `ceiling (non-inferior, no margin gain)` / `ceiling (regression)` on `M_held`. |
| **3 (control gate)** | **`S1-10` / `S1-25`** | Candidate (`one_shot_all`, and separately `iter2x5_all`/`iter5x5_all`) over: (a) best of `rand_all_0..2`, (b) best of `rand_proj_matched_0..2`, (c) `sigma_all` | Holds only if **all 3** sub-tests hold; fails if **any** fails; else `undecided`. Every individual seed reported and plotted; prints projection-share gap between `one_shot_all` and `iter`. |
| **4 (depth+proj gate)** | **`S2-10` / `S2-25`** | Candidate (`one_shot_all`, and separately `iter2x5_all`/`iter5x5_all`) over: (a) `lower` (depth alone), (b) best of `rand_band_proj_0..2` | Holds only if **both** hold; fails if **either** fails; else `undecided`. Directly tests whether the gradient finds more than the already-known lower-layer + `v/o` location. |

*Description only (never replaces registered lines):* `one_shot_all_abs` (unsigned `|grad|`), `one_shot_all_basegrad` (grad at `B`), `iter2x5_all_add` / `iter5x5_all_add` (additive from `B`), `p* = 0.1064` alignment rows, `p = 0.05` curve rows, uncapped `carried` + `gained_recovered` / `lost_kept` decomposition, and every **removal** row with its `breaks` flag.

### Pre-registered power (`power.py`, `power.json`, `N = 6,496`, `M = 928` contexts, `100` trials × `2,000` bootstraps)

Simulated before any rental (`$0`) on Goat's held-out gain (`0.6813 → 0.8348`, `+0.1535`) and optional FLoat's (`0.6813 → 0.8094`, `+0.1281`), under narrow (`rho=0.0, mix`) and conservative wide (`rho=0.5, own`) regimes:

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

**Pre-registered power readings:** Zero false `holds` across all `P1`/`P1b`/`S1` null, tie, overshoot-vs-ceiling, and EAP-better scenarios (and `<= 1%` false `holds` on `P2` headroom null under `rho=0.5, own`); `P1`/`P1b` leads `>= +0.35` hold `98%–100%` on Goat (`93%–100%` on FLoat); `P2` headroom leads `>= +0.20` hold `83%–100%` on Goat (`82%–97%` on FLoat); leads right at the bar (`+0.25` for `P1`, `+0.15` for `P2`) lose power to `undecided` (especially against best-of-7 controls in `S1`, where `+0.30` holds `48%`).

### What I expect on Part 1 (Goat-7B), written before any run

* All gates, parity, and sign checks pass; `G-faith >= 0.75` (`eap` faithful).
* **`P1-10` / `P1-25` and `P1b-10` / `P1b-25` read `fails (EAP-IG is as good or better)` on `carried_01`:** `eap` already carried `0.988` at `p* = 0.1064`, so `one_shot_all` and `eap` will likely sit near `1.00` on `carried_01` at `10%` and `25%` (while uncapped `one_shot_all` likely overshoots Goat at `~1.15–1.35`, like `grad_slice`'s `1.334`).
* **`P2-10` and `P2-25` (`iter2x5_all` / `iter5x5_all` vs `one_shot_all`):** Likely `N/A (ceiling)` on behaviour (since `one_shot_all` should sit `>= 0.85` at both `10%` and `25%`), and **risk of `ceiling (regression)`** on removal-side `iter5x5_all` if removing `5%` in round 1 breaks Goat so that rounds 2–5 differentiate on a broken model (which per-round dev accuracy and the additive `iter5x5_all_add` diagnostic will distinguish cleanly).
* **`S1-10` and `S2-10` hold for `one_shot_all`** (beats random, projection-matched random, magnitude, `lower`, and depth+projection-matched random by `>= +0.40`). At `25%`, `S1-25` likely holds while `S2-25` may read `undecided` or `fails` because `lower@0.25` covers two-thirds of layers `0–15`.
* **At `p = 0.05` (descriptive):** `one_shot_all` likely leads `eap` before `eap` reaches saturation.
* **Removal (description):** `one_shot_all` and `iter5x5_all` will break Goat on removal (`acc < 0.661`, high off-object), just as `grad` and `grad_slice` did.
* **Unsigned `one_shot_all_abs` (description):** Will carry substantially less than signed `one_shot_all` (as `absgrad` carried `0.40` vs `grad` `0.87` in `removal_check`).

### Cut-run rule (`not run (time)`)

If the hard billing kill, the no-progress hang guard, or a machine failure ends the run before `COMPLETE` is written (all `86` conditions finished and merged):
* **Every test on that model reads `not run (time)`.**
* **No partial table is scored, no verdict is issued from completed conditions, and partial predictions are not read as results.**
* **No automatic relaunch:** the watcher ends the rental, verifies it is no longer listed, and stops; any rerun requires the owner's explicit word on new spend.

---

## 7. Machines, Sharding, Measured Timings, Hang Guard & Money (Part 1)

### Current Hyperbolic status (checked 2026-12-02 UTC)

* Active rentals (`list-user-instances`): **`0`** (`rentals: []`; no active node held by vanilla or anyone else at draft time). Re-checked by rental ID right before any rental.
* Account balance (`get-balance`): **`$91.37`** (`max_overdraft: $0.00`), sufficient for Part 1's `$45` cap; re-checked before renting.
* Available H200 options: `8× H200 SXM5` (`us-southeast-2` or `jp-east-2`, **`$35.92/hr`**) and `1× H200 SXM5` (`us-east-2`, **`$4.49/hr`**).

### Primary machine & sharding design

* **Primary:** `1×` Hyperbolic **`8× H200 SXM5`** VM (`$35.92/hr`, `141 GB` VRAM/GPU). Each GPU loads **one** float32 copy of `Llama-7B + attached Goat LoRA` (`~27 GB` VRAM of `141 GB`, leaving `> 110 GB` free).
* **Fallback (only if no 8× H200 is offered):** `1× H200 SXM5` (`$4.49/hr`, 5-hour hard kill at minute 295 = `$22.08` max; single-environment consistency preferred over splitting across separate VMs).
* **Sharding (matching Stage 1B & `removal_check`, proven equal to unsharded in rehearsal):**
  * **Step 1a (EAP-IG `m=20`, float32):** `500` dev tasks split across `8` GPUs (`62–63` tasks/GPU, exact Stage 1B row-sharded protocol); summed in float64.
  * **Step 1b (`100` random faithfulness heads, `output_patch`):** `100` heads split across `8` GPUs (`12–13` heads/GPU).
  * **Step 1c (float32 `svd_scores`, 10 backward passes):** `500` dev tasks at `batch = 64` are exactly `8` batches (`7 × 64 + 1 × 52`)—`1` batch per GPU, gradients accumulated and summed in float64 (or if rehearsal shows any > `1e-5` drift vs unsharded, runs sequentially on GPU 0 in `~5.8 min`).
  * **Step 2 (`86` held-out conditions, `6,496` tasks each, fixed `batch = 64` after drops):** Whole conditions split across all `8` GPUs (`11` conditions on the busiest GPU, `ceil(86 / 8) = 11`).

### Timing & spend estimate (sized strictly from `../removal_check`'s measured float32 H200 timings)

Measured anchors from `../removal_check/results/part_a/goat/worker-*.log` and `driver.log`:
* **1 held-out condition (`6,496` tasks, `batch=64`, float32, 1 H200):** **`107.5 s`** (`worker-1`: `6` in `645.9s` = `107.65s`; `worker-2`: `5` in `537.7s` = `107.54s`).
* **EAP-IG (`m=20`, 500 tasks, float32) + `100`-head contribution patch on 1 H200:** `1,250.9 s` (`20.8 min`) $\implies$ sharded across 8 GPUs: **`~2.6 min`**.
* **Single-head `output_patch` (500 tasks, float32):** `6` GPUs ran `1,024` heads in `1,380 s` (`8.07 s/head` per GPU) $\implies$ `100` heads across `8` GPUs (`13` heads/GPU): **`~1.75 min`**.
* **1 float32 dev backward pass (500 tasks, 1 GPU):** `~30–35 s` (`~5 s` sharded across 8 GPUs).

| Phase (Part 1: Goat-7B on `8× H200` at `$35.92/hr`) | Measured basis | Est. wall time |
|---|---|---:|
| Setup, pinned `pip`, small-model `n=1` vs `n=8` rehearsal + `13.6 GB` download (in parallel) | `removal_check`: `7 min` for `26 GB` + 2 rehearsals | `6–8 min` |
| Load `Llama-7B + Goat` on 8 GPUs (`~30s`), Step 0 (`norms` + 128 rank-64 SVDs), 8-GPU parity (`base`, `goat`, `lower@0.25`), `G-setup` + machinery | `2 × 107.5s` parity + `~107.5s` edited + `~60s` dev | `6–7 min` |
| Step 1: 8-GPU EAP-IG (`m=20`), 8-GPU `100`-head faith, 10 `svd_scores` passes (`1` at `G`, `1` at `B`, `4` `iter5x5`, `4` `iter5x5_add`) + `sets.json` | `2.6m` EAP + `1.8m` faith + `1–6m` SVD grads | `6–10 min` |
| Step 2: `86` held-out conditions across `8` GPUs (`11` on busiest GPU; `12` if any `over` variants) | `11 × 107.5s = 1,183s` (`12 × 107.5s = 1,290s`) | `20–22 min` |
| Merge (`result.json.gz`), `COMPLETE`, `rsync`, terminate & confirm unlisted | — | `2 min` |
| **Total Part 1 (Goat-7B)** | | **`40–49 min`** (**`~$24–$29`**, central **`~$27`**) |

*(For reference: on `1× H200` at `$4.49/hr`, the same run takes `~192 min` / `3.2 hrs` for `~$14.40`.)*

### Guards and proposed Part 1 cap

* **Proposed Part 1 spend cap (for owner approval): `$45` GPU, `$0` judges.**
* **Hard billing limit:** `75` billing minutes (`$44.90` max at `$35.92/hr`). The detached local watcher sends the terminate call at **minute 72** from rental creation regardless of state, polls `list-user-instances` until the rental ID is confirmed unlisted, and repeats termination if still listed.
* **No-progress hang guard:** **`25 minutes`** (`> 2×` the longest silent phase of `~7–10 min` for `pip` + `13.6 GB` download; every compute phase logs explicit progress heartbeats after every load, parity pass, EAP-IG batch [`~20s`], head-patch chunk [`~30s`], SVD round [`~5–35s`], and held-out condition [`~107.5s` across 8 GPUs $\implies$ one line every `~15s`]). If no remote file size or log line changes for `25` consecutive minutes, the watcher ends the rental, confirms unlisted, and exits with no partial verdict (`not run (time)`).

---

## 8. Optional Part 2 (SEPARATELY FROZEN): FLoat-7B dense-SVD follow-up

**Why Part 2 is worth considering—and why it is NOT bundled with Part 1:**

1. **Scientific value:** FLoat-7B (`nikhil07prakash/float-7b@de609e8cc96d0f9ffa697e06247d2c07cab2f097`) is a **full fine-tune** (`99.50%` of $\|\Delta W\|_F^2$ in the 4 attention projections, `0.50%` outside), AND in `removal_check`, whole-head `eap` carried only **`0.548`** at `p = 0.10` and **`0.653`** at `p* = 0.1200` (vs `0.988` on Goat!). Thus **FLoat-7B at `p = 0.10` has genuine, unsaturated headroom** (`0.548` vs `1.000`) for `P1` on `carried_01` where rank-1 gradient can decisively win OR lose against faithful EAP-IG (`0.785`).
2. **Why it must be separate and separately frozen:** FLoat has no LoRA factors. Every attention weight difference $\Delta W_{li,m} = W_F - W_B \in \mathbb{R}^{4096 \times 4096}$ is dense (full rank up to `4,096`), requiring **new dense-SVD code** (`float_dense_svd.py`) outside `AttachedAdapter`:
   * **Pool:** Full-rank float64 SVD $\Delta W_{li,m} = U \operatorname{diag}(S) V^T$ on all `128` attention matrices (`128 × 4,096 = 524,288` rank-1 singular triples, zero truncation error, covering `100%` of the `99.50%` attention norm; the `0.50%` outside attention is reported as its own removal + transplant row, identical to `removal_check`).
   * **Exact gradient score without hooks:** Standard backward pass (`removal_lib.gradients`) yields $G_{li,m} = \nabla_{W_{li,m}} M\big|_{W_F}$, and the exact first-order score for all `4,096` triples of matrix `(li, m)` is computed in float64 as:
     $$s_{li,m,k} = \sigma_k \, \big(U_{:,k}^T G_{li,m} V_{:,k}\big) = \sigma_k \sum_i U_{i,k} (G_{li,m} V)_{i,k}$$
   * **Memory budget:** Storing float32 `(U, S, Vh)` for `128` `4096 × 4096` matrices uses `17.2 GB` host RAM (trivial on Hyperbolic's `2,048 GB` RAM 8× H200 node; sharded `16` matrices/GPU = `~2.2 GB` VRAM/GPU during SVD and reconstruction).
   * **Mandatory new checks before Part 2 can freeze (unit-tested in float64 on small random models and asserted on FLoat before held-out):**
     1. Per-matrix SVD reconstruction error: $\|U \operatorname{diag}(S) V^T - (W_F - W_B)\|_F / \|W_F - W_B\|_F \le 10^{-6}$ on all `128` matrices;
     2. Exact norm accounting: $|\sum_{k \in S} \sigma_k^2 + \sum_{k \notin S} \sigma_k^2 - \|\Delta W\|_F^2| / \|\Delta W\|_F^2 \le 10^{-6}$ and `|W_edit - W_B|_F^2 / total` matches `share` within `1e-5`;
     3. Finite-difference sign & magnitude check on `s_k = sigma_k * diag(U^T G V)_k` against perturbing a single dense singular triple by `eps = 0.05`;
     4. Small-model dense-SVD `n=1` vs `n=8` sharded parity rehearsal.
3. **Standalone Part 2 timing & proposed cap (NOT requested until Part 1 finishes):**
   * `~8–10 min` setup/rehearsal/`26 GB` download + `~2 min` 8-GPU dense SVD (16 matrices/GPU) + `~7 min` load/parity/gates + `~7 min` Step 1 + `~22 min` `88` conditions across 8 GPUs (`86` + `2` outside-attention rows) + `~2 min` merge = **`~48–52 min`** on `8× H200` (**`~$29–$31` estimate**).
   * Proposed separate Part 2 cap (if approved after Part 1): **`$48` GPU, `$0` judges** (hard kill minute 77 of 80-min window = `$47.89` max; `25 min` hang guard).
   * **Standing reminder:** FLoat + Goat share Llama-7B and the same arithmetic dataset; Part 2 adds the full-fine-tune and unsaturated-EAP-IG reading, not an independent replication of Goat.

---

## 9. Code (written after plan approval, before any rental) & Deliverables

* **Part 1 scripts (under `scripts/goat_allproj/`):**
  * `goat_lib.py` (unit-tested in float64 before rental: 4-projection `groups=heads` norm partition, `svd_scores` signed/unsigned/basegrad, `rand_proj_matched` & `rand_band_proj` stratified fills, `carried_01` / `breaks` transplant & removal scorers, exact fingerprint restoration).
  * `ga.py` (`norm`, `worker --gpu i --n N`, `sets`, `finish`), `ga_node.sh`, `watch_ga.py` (outer 72-min hard cap + 25-min hang guard + confirm-unlisted loop), `gscore.py` (paired context bootstrap + fixed-order verdict printer), `gfigures.py` (budget curve `0% → 5% → 10% → p* → 25%` + per-budget bar/strip plot showing **every individual control seed**).
  * Unit tests in `tests/test_goat_allproj.py` (run via `scripts/remote-test.sh` before any rental).
* **Outputs saved for reuse (matching `removal_check` pin):** every triple's and head's signed & unsigned scores, singular values, norms, realized shares, projection/depth breakdowns, per-round `M_dev` and dev accuracy for `iter5x5_all` / `iter5x5_all_add`, `sets.json` + SHA-256, and per-task held-out predictions plus per-task label log-probabilities (`M_held`) for all `86` conditions (`result.json.gz`). No edited Llama-7B weights are saved or redistributed.

---

## 10. Open decisions for windflower (and then the owner)

1. **Metric clipping (`carried_01 = clip(carried, 0, 1)`):** Confirm you agree that clipping `carried` to `[0, 1]` inside each bootstrap draw (with raw uncapped `carried` + `gained_recovered` / `lost_kept` reported beside every row) is the right way to prevent both overshoot above Goat (`carried > 1`) and harmful controls (`carried < 0`) from manufacturing spurious wins.
2. **Primary budget (`p = 0.10` vs `p = 0.25`):** Confirm `p = 0.10` primary + `p = 0.25` registered secondary + `p* = 0.1064` alignment + `p = 0.05` descriptive curve (or say if you prefer `p = 0.25` primary despite `lower@0.25` and `eap@0.25` saturation).
3. **Direction of registered `iter5x5_all` (`P1b` / `P2`):** Confirm registering Stage 1's exact removal-side `5 × 5%` schedule (starting at Goat $g = \mathbf{1}$, round 1 identical to `one_shot_all@0.05`, zero starting-point confound) with transplant-side additive `iter5x5_all_add` (starting at Base $g = \mathbf{0}$) as the paired diagnostic—or say if you would rather register additive `iter5x5_all_add` alongside removal-side `iter5x5_all`.
4. **Part 1 spend cap to take to the owner:** **`$45` GPU (`$0` judges)** for Part 1 (Goat-7B on `8× H200`, est. `~$27`, hard kill min 72) — with optional Part 2 (FLoat-7B, est. `~$30`, proposed separate cap `$48`) explicitly deferred to a separate freeze after Part 1.
