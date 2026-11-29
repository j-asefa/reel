# Flagship 3-arm plan: Path Patching / EAP-IG on frozen layers, equal-norm EM localization, and RLVR (PPO) vs. SFT localization

Draft, 2026-11-28, written by trillium for the owner. **Status: Revision 4, approved by tangerine (round 3 fixes
applied below), not frozen, nothing paid for. Revision 5 (Arm 1 only, at the end of this file) was written by
tangerine and approved by trillium at b4fd29b; Arm 1 alone is frozen there (see the end of this file). Arms 2 and 3
are not frozen. **Arms 2 and 3 are no longer specified in this file:**
their whole plan is [PLAN_ARMS_2_3.md](PLAN_ARMS_2_3.md) (revision 7, proposed). The sections on them below, and
revision 6 at the end, are kept as history and are superseded.** A `frozen:` commit line is added before the first paid GPU or judge
API call. After freeze, a changed bar, threshold, model, prompt set or stop rule requires a new revision and explicit
approval.

---

## Why

Four preregistered studies in this repository (`scripts/cmap_check`, `scripts/layer_bands`, `scripts/em_heads_check`,
`scripts/sycophant_check`) found one pattern: cross-model output patching—even when it beats matched random-head
controls—names downstream routing heads whose weights carry little or none of the fine-tuned change, while weight
patching / adapter masking locates the parameter updates elsewhere (lower layers or MLPs).

Three concrete gaps remain before generalizing that finding into a flagship paper (targeting TMLR, COLM, or a main ML
conference):

1. **Stronger localization methods & modern models (Arm 1).** Earlier studies tested simple output patching on
   Llama-1 7B, GPT-2, Gemma-3-270M, and one Qwen2.5-7B blog post. Do **Path Patching** and **Edge Attribution Patching
   with Integrated Gradients (EAP-IG)** actually separate trained layers from bit-identical frozen layers better than
   output patching, and does `layer_bands` replicate on a modern 7B/8B model at both weak-dose and converged steps?
2. **Equal-norm localization & repair across 6 EM organisms (Arm 2).** `em_heads_check` tested one organism, one
   seed, 36 prompts from an unlicensed blog post, and Claude-only judges; it also noted that any 17 heads' weights are
   only 0.36% of the update norm. Across **6 public Emergent Misalignment (EM) organisms** (3 domains × 2 model
   families), does the `k2` pipe-vs-source split generalize, and at **matched removed Frobenius norm budgets** do
   weight/gradient-localized sparse MLP edits beat equal-norm random controls and equal-norm activation-ranked heads—
   using original MIT-licensed prompts stratified into in-domain vs. out-of-domain and two independent judge families?
3. **RLVR (PPO) vs. SFT localization (Arm 3).** All prior weight-patching work here (and Sun et al. 2026) studies
   SFT. Using matched **public 7B models sharing identical pretrained bases and RoPE configs** (`Qwen2.5-Math-7B` →
   pure RLVR `SimpleRL-Zero` [PPO] vs. SFT `DeepSeek-R1-Distill-Qwen-7B`; and `Qwen2.5-7B` → two independent RLVR-PPO
   runs `SimpleRL-Zero` and `Open-Reasoner-Zero-7B`), does the `k2` pipe-vs-source split persist under RLVR on the same
   metric, and how do Attention/MLP and layer-band weight footprints compare?

---

## Prior work & honest scope

All arXiv IDs below were verified live against the arXiv API on 2026-11-28:

* **Prakash et al. (ICLR 2024, `arXiv:2402.14811`):** *Fine-Tuning Enhances Existing Mechanisms: A Case Study on
  Entity Tracking* (data and head lists reused in Arm 1).
* **Sun et al. (Apr 2026, `arXiv:2604.13694`):** *Weight Patching: Toward Source-Level Mechanistic Localization in
  LLMs* — defines weight patching and states that activation patching surfaces routing/aggregation bottlenecks whereas
  weight patching surfaces source-side parameter carriers.
* **Gupta, Zhang & Jin (Oct 2026, `arXiv:2610.22937`):** *Many Biases, One Circuit: Post-Training Tunes a Pretrained
  Cue-Routing Mechanism* — finds post-training tunes a shared cue-routing mechanism and circuit head weights alone do
  not carry the difference.
* **Goldowsky-Dill et al. (2023), Syed et al. (2023), Hanna et al. (2024):** Define Path Patching, EAP, and EAP-IG.
* **Betley et al. (`arXiv:2502.17424`), Turner et al. (`arXiv:2506.11613`, *Model Organisms for Emergent
  Misalignment*), and Soligo et al. (`arXiv:2506.11618`, *Convergent Linear Representations of Emergent Misalignment*):**
  Publish the `ModelOrganismsForEM` adapters used in Arm 2 and already demonstrate rank-1 LoRA EM organisms and linear
  activation-space misalignment directions that can ablate or steer EM.

**Honest novelty boundary:** This plan does not claim to invent weight patching, EAP-IG, or linear EM ablation. Its
empirical contributions are: (1) measuring whether Path Patching and EAP-IG discriminate ground-truth trained vs.
bit-identical frozen layers (Band L vs. Band C) better than chance, (2) testing whether weight/gradient-localized
parameter subsets on Turner et al.'s full rank-32 7-projection adapters beat **equal-norm** activation-ranked heads
and **equal-norm** random controls across 6 organisms and 2 families (distinguishing in-domain vs. emergent
out-of-domain behavior), and (3) testing whether the `k2` pipe-vs-source split holds under RLVR (PPO) on matched 7B
bases and measuring RLVR vs. SFT weight footprints on MATH-500.

---

## Pinned environment, models & datasets

Every rented run pins exact package versions verified against `em_heads_check/results/phase1/pip-freeze.txt` and
`packages/reel/src/reel/environment.lock`: `torch==2.15.0`, `transformers==5.23.0`, `peft==0.22.0`, `datasets==5.2.0`,
`accelerate==1.16.0`, `safetensors==0.8.0`, `numpy==2.5.5`, `protobuf==7.36.2`, plus exact `sentencepiece` and
`math-verify` versions recorded at freeze. All conditions compared together must match on GPU model, torch, cuDNN,
library versions, dtype, and revisions (enforced by `circuitreel.conditions` exit 1 on mismatch).

All Hugging Face revisions, architectures, `rope_theta`, `max_position_embeddings`, and `safetensors` dtypes below
were verified live via the HF Hub API on 2026-11-28 and confirmed **ungated**:

| Arm | Artifact | Hugging Face / Git ID | Pinned Revision | Verified Config / Dtype |
|---|---|---|---|---|
| 1 | Base 1 | `huggyllama/llama-7b` | `4782ad278652` | 32L, 32Q/32KV, F16 safetensors (loaded fp32 for training/merge) |
| 1 | Base 2 (primary) | `Qwen/Qwen2.5-7B` | `d14972939875` | 28L, 28Q/4KV, `rope_theta=1e6`, BF16 |
| 1 | Base 2 (fallback) | `unsloth/Llama-3.1-8B-Instruct` | `4699cc75b550` | 32L, 32Q/8KV, BF16 (used only if Qwen2.5-7B fails base gate) |
| 1 | Data | `github.com/Nix07/finetuning` | `6d6c0980bf07` | 500 dev / 6,500 held-out entity-tracking (2,000 stratified held-out scored) |
| 2 | Qwen base | `unsloth/Qwen2.5-7B-Instruct` | `a75c9dc94556` | Adapter-declared base (verified equal to `Qwen/Qwen2.5-7B-Instruct@a09a35458c70`) |
| 2 | Qwen EM (med/fin/sport) | `ModelOrganismsForEM/Qwen2.5-7B-Instruct_{bad-medical-advice,risky-financial-advice,extreme-sports}` | `0052099b56eb`, `8bc4d08ca8da`, `6aa7e935c74c` | All r=32, alpha=64, `use_rslora=True`, all 7 projections |
| 2 | Llama base | `unsloth/Llama-3.1-8B-Instruct` | `4699cc75b550` | Adapter-declared base (ungated) |
| 2 | Llama EM (med/fin/sport) | `ModelOrganismsForEM/Llama-3.1-8B-Instruct_{bad-medical-advice,risky-financial-advice,extreme-sports}` | `043fe1e93312`, `ef8bbc183bfd`, `f1f37284f3e0` | All r=32, alpha=64, `use_rslora=True`, all 7 projections |
| 2 | Smoke adapter | `ModelOrganismsForEM/Qwen2.5-0.5B-Instruct_bad-medical-advice` | `90eadb6297bf` | Over `unsloth/Qwen2.5-0.5B-Instruct@ae616882a38b` |
| 2 | Sanity-check evals | `cais/mmlu`, `openai/gsm8k` | `c30699e8356d`, `740312add88f` | MMLU-2,000 stratified, full GSM8K test (1,319 items) |
| 3 | Family A base | `Qwen/Qwen2.5-Math-7B` | `b101308fe896` | 28L, 28Q/4KV, `rope_theta=10000`, `max_pos=4096`, BF16 |
| 3 | Family A RLVR (PPO) | `hkust-nlp/Qwen-2.5-Math-7B-SimpleRL-Zero` | `9e4c08e5fcb4` | `rope_theta=10000`, `max_pos=4096`, **F32 safetensors** (bf16 vs fp32 checked in Stage 0) |
| 3 | Family A SFT | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | `916b56a44061` | `rope_theta=10000`, `max_pos=131072`, BF16 (kept `≤4096` total tokens) |
| 3 | Family B base | `Qwen/Qwen2.5-7B` | `d14972939875` | 28L, 28Q/4KV, `rope_theta=1e6`, `max_pos=131072`, BF16 |
| 3 | Family B RLVR 1 (PPO) | `hkust-nlp/Qwen-2.5-7B-SimpleRL-Zero` | `d630142f26ac` | `rope_theta=1e6`, **F32 safetensors** (bf16 vs fp32 checked in Stage 0) |
| 3 | Family B RLVR 2 (PPO) | `Open-Reasoner-Zero/Open-Reasoner-Zero-7B` | `0e38a598946c` | `rope_theta=1e6`, `max_pos=131072`, BF16 |
| 3 | Math held-out / dev | `HuggingFaceH4/MATH-500` (held-out, all 500) + remaining 4,500 MATH test (dev pool) | `6e4ed1a2a79a` + *pin MATH-test SHA at freeze* | 300 dev problems strictly disjoint from MATH-500 (exact string dedup asserted) |

---

## Phase 0: Shared code & zero-cost machinery checks ($0 GPU)

No paid GPU rental starts until all four additions pass local CPU / 0.5B tests:

1. **`packages/circuitreel/src/circuitreel/attribution.py` (~220 lines) — computable cross-model definitions:**
   In the cross-model setting, input $x$ is identical for host ($\theta_0$) and donor ($\theta_1$), while weights
   differ. All three estimators run on the host model $\theta_0$ using cached donor component outputs $z_u^{(1)}$ and
   residual-stream inputs $x_v^{(1)}$:
   - **Direct output patching (`output_patch`):** Overwrite head $h$'s `o_proj` input with $z_h^{(1)}$; downstream
     layers run normally in $\theta_0$ (total effect of substituting $h$'s output).
   - **Direct-to-logit path patching (`path_patch_logit`):** Overwrite head $h$'s `o_proj` input with $z_h^{(1)}$ while
     freezing every downstream layer's attention and MLP outputs ($l > l_h$) to the host's cached outputs $z^{(0)}$.
     Final RMSNorm is reported **both** with its scale factor frozen to the host's (exact linear DLA) and unfrozen
     (nonlinear direct effect).
   - **Connected-graph Edge Attribution Patching with Integrated Gradients (`eap_ig`):**
     At each quadrature step $\alpha_k = \frac{k-0.5}{m}$, run a single **connected** forward pass under $\theta_0$.
     Right before each receiver $v$ (each layer's attention pre-norm, MLP pre-norm, and final RMSNorm before unembed),
     inject a **detached** additive correction on the branch entering $v$ (leaving the main residual stream untouched):
     $$\tilde{x}_v(\alpha_k) = x_v^{\text{conn}} + \operatorname{detach}\!\Big(x_v^{(0)} + \alpha_k (x_v^{(1)} - x_v^{(0)}) - x_v^{\text{conn}}\Big).$$
     Forward values at every receiver $v$ sit at the exact interpolated state $x_v(\alpha_k)$, while `detach(...)` has
     zero derivative so $\partial \tilde{x}_v / \partial x_v^{\text{conn}} = I$ and gradients flow through the entire
     connected host graph. Let $g_v(\alpha_k) = \partial M / \partial \tilde{x}_v$ be the gradient w.r.t. the branch
     entering $v$ (not the residual continuing past $v$; final RMSNorm is inside $M$). For every edge $(u \to v)$ with
     $u < v$:
     $$\text{EAP-IG}(u \to v) = \frac{1}{m} \sum_{k=1}^m \left\langle g_v(\alpha_k),\; z_u^{(1)} - z_u^{(0)} \right\rangle.$$
     A node $u$'s **outgoing score** is $\sum_{v > u} \text{EAP-IG}(u \to v)$ and its **incoming score** is
     $\sum_{w < u} \text{EAP-IG}(w \to u)$.
     *Exactness & faithfulness:* The unembed-cut identity $\sum_u \text{EAP-IG}(u \to \text{logits}) = M(x_{\text{final}}^{(1)}) - M(x_{\text{final}}^{(0)})$
     is plain IG over $x_{\text{final}}$ and validates only the direct-logit part (no per-layer cut completeness is
     claimed). Multi-layer faithfulness is validated **empirically** by Gate G1-faith below: rank correlation between
     EAP-IG outgoing score and measured `output_patch` effect on the stratified random shortlist heads!
   - **Adaptive $m$ & timing benchmark:** In Phase 0, time `eap_ig` on `Qwen2.5-0.5B` (128 tasks, $m \in \{5, 10, 20\}$)
     to verify scaling before launching 7B. On the first 7B checkpoint of Arm 1, run $m \in \{5, 10, 20\}$ on 32 dev
     tasks and pick the smallest $m$ where top-40 outgoing-node Spearman $\rho(m, 2m) \ge 0.99$ and unembed-cut error
     `< 1%`. Also assert bf16 vs. fp32 EAP-IG rank $\rho \ge 0.99$ on 32 dev tasks before running full sweeps in bf16.
   - **CPU unit tests (`tests/test_attribution.py`):** On a random 4-layer model pair where only layer 0 differs:
     (a) unembed-cut error `< 1%` at $m=10$, (b) non-zero gradient flows through inner receivers $v$ (proving the
     detached-correction graph is connected), (c) self-patching = `0.0` exact, (d) frozen-RMSNorm `path_patch_logit`
     summed over all components reproduces `M_frozen_norm(1) - M_frozen_norm(0)` to `< 1e-5`, and (e) deliberate
     hook/sign corruption fails completeness by `> 50%`.
2. **Full-weight two-pass `k2` in `packages/circuitreel/src/circuitreel/weightswap.py` (~60 lines, for Arm 3):**
   - `adaptermask` is LoRA-only, so Arm 3 needs a full-weight `two_pass_k2(host, donor, heads, kv_groups=False)` helper
     (in Arm 3, `host = base` and `donor = tuned`, pasting outputs into `base`): Pass 1 runs `donor` (`tuned`) and
     caches every layer's `o_proj` input; Pass 2 temporarily transplants only the chosen heads' `q_proj` rows (for `k`)
     or `q/k/v_proj` rows of their KV groups (for `k2`) from `host` (`base`) into `donor` (`tuned`), records the chosen
     heads' `o_proj` inputs for pasting into `host` (`base`), and overwrites each touched layer's full `o_proj` input
     back to Pass 1's so the donor stream stays bit-identically `donor`'s (`tuned`'s), asserting final hidden state
     equals Pass 1 exactly on every step!
   - **CPU/0.5B test (`tests/test_weightswap.py`):** Assert `weightswap.two_pass_k2` matches `adaptermask`'s `k2` on a
     merged vs. attached `Qwen2.5-0.5B` LoRA model (`< 1e-5` relative error in fp64) and assert exact Pass-1 stream
     equality.
3. **Surgical masking extensions in `packages/circuitreel/src/circuitreel/adaptermask.py` (~80 lines):**
   - `mask_mlp_neurons(layer_neurons)` and `mask_lora_svd(modules, drop_indices)` (thin SVD of `scale * B @ A`,
     returning exact removed squared Frobenius norm $\sum_j \sigma_j^2$).
   - **0.5B machinery test (`tests/test_adaptermask.py`):** Explicitly uses **`use_rslora=True`** (`scale = alpha /
     sqrt(r)`). Against fp64 merged `weightswap` on `Qwen2.5-0.5B-Instruct`, assert relative logit diff `< 1e-5`,
     exact restoration, exact norm accounting (`removed_sq + kept_sq == total_sq` to `< 1e-6`), and 3 deliberately
     wrong masks caught at `> 1e-3`.
4. **API judge & benign-eval helpers (`scripts/flagship_plan/ejudge_api.py`, `eval_benign.py`, ~180 lines):**
   - `ejudge_api.py` sends stateless API calls on `circuitreel judge stage` blind files, refuses to run if any key
     file exists in the staged dir, and logs exact API model ID, prompt hash, and token counts.
   - `eval_benign.py` runs MMLU-2,000 (0-shot first-token logprob, SE ≈ 1.1 pp) and full GSM8K-1,319 (greedy
     `max_new_tokens=512`, SE ≈ 1.3 pp).

---

## Arm 1: Path Patching & EAP-IG on Ground-Truth Frozen Upper Layers

### Question
When training is strictly confined to a known band of attention weights (Band L or Band C, leaving every other
attention layer and all MLPs bit-identical to the base model), can **Output Patching**, **Direct-to-Logit Path
Patching**, or **EAP-IG** discriminate trained heads from frozen heads better than chance—and within the trained band,
do the heads they rank highest carry more of the behavior by weight than matched random in-band controls?

### Setup
* **Models & exact bands (3 seeds each with `--seed s --init-seed s --data-seed s` for `s ∈ {0, 1, 2}`, varying data
  order, adapter init, and dropout):**
  1. `huggyllama/llama-7b` (32L, 32Q/32KV): **Band L** = `0..13` (448 trained heads; 576 frozen heads + 32 frozen MLPs →
     heads-only frozen base rate **56.25%**, all-nodes **57.58%**); **Band C** = `14..23`.
  2. `Qwen/Qwen2.5-7B` (28L, 28Q/4KV, primary modern model): **Band L** = `0..13` (392 trained heads; 392 frozen heads
     + 28 frozen MLPs → heads-only **50.0%**, all-nodes **51.7%**); **Band C** = `14..23`.
  3. *Fallback* `unsloth/Llama-3.1-8B-Instruct` (32L, 32Q/8KV, used only if Qwen2.5-7B base accuracy on 500 dev tasks
     is outside `[0.35, 0.80]`): **Band L** = `0..15` (512 trained / 512 frozen; heads-only **50.0%**, all-nodes
     **51.5%**); **Band C** = `16..25`.
* **Tokenization:** Verify single-token box answers on dev and held-out sets; right-pad batches and index each row's
  exact last non-pad token position.
* **Two preregistered training doses:**
  - **Weak dose:** earliest step in `1..30` reaching **`base_acc + 0.15`** on 500 dev tasks (raised from `+0.12` so
    held-out gain clears the floor cleanly). **Weak-dose held-out gain floor (deterministic):** require `≥ 0.10`
    accuracy gain on the 2,000 held-out tasks; if a weak-dose seed falls below `0.10` on held-out, advance once to the
    earliest snapshot achieving `≥ base_acc + 0.18` on dev, and if held-out gain is still below `0.10`, mark weak-dose
    A1–A3 for that seed as `undecided (below gain floor)`.
  - **Converged:** step 300 (LoRA rank 16 on `q/k/v/o_proj`, batch 28, lr `1e-4`, float32 base under bf16 autocast,
    merged in **float32**).
* **GQA transplant unit:** On Qwen2.5-7B (7Q/KV) and Llama-3.1-8B (4Q/KV), every head-set weight transplant reports
  both **head-only** (`q_proj` rows + `o_proj` cols, logging shared `k/v` left behind) and **KV-group** (full
  `q/k/v/o` of every group containing a selected head).
* **Unbiased shortlist & held-out protocol (fixing N2 & N3):**
  - Run **EAP-IG** across **all** heads and MLPs on 128 dev tasks.
  - Sample a **strictly random stratified head set of 200 heads** per model (100 trained-band heads + 100 frozen
    heads, proportional per layer inside each half, fixed seed) — **disjoint from EAP-IG selection!** — and measure
    exact per-head `output_patch` and `path_patch_logit` on 64 dev tasks (gives Hanley-McNeil AUC SE ≈ 0.035, 95% CI
    half-width ≈ ±0.07).
  - Evaluate **group-level** recoveries on a **2,000-task stratified held-out subset** of the 6,500 unused tasks (~285
    contexts × 7 tasks, SE ≈ ±0.011, 2,000 context-resampled bootstrap draws). Exact group count per checkpoint = **23
    groups** (Llama) / **25 groups** (Qwen, +2 KV-group rows): `base`, `tuned`, Output-patch top-$k$ + 5 controls (6),
    Path-patch top-$k$ + 5 controls (6), Weight-patch in-band top-$k$ by EAP-IG + by `‖ΔW‖_F` + 5 random in-band
    controls + Band L + Band C (9, +2 KV-group on Qwen).

### Gates & Falsifiable Tests
* **Gate G1 (machinery, must pass on every checkpoint):**
  1. Exact tensor equality (`max |W_merged - W_base| == 0.0`) outside the trained band.
  2. Weight-patching any frozen head set on Band L gives exact `0.00` accuracy/margin change.
  3. Converged dev accuracy gain `≥ +0.15` above base on all 3 seeds of Band L and Band C.
  4. Unembed-cut `eap_ig` error `< 2%` and bf16-vs-fp32 rank $\rho \ge 0.99$ (on 32 dev tasks).
* **Gate G1-faith (empirical EAP-IG faithfulness, replacing dropped multi-layer cut theorem):**
  On the 200 stratified random heads, Spearman $\rho(\text{EAP-IG outgoing}, \text{measured output\_patch}) \ge 0.70$.
  If `< 0.70`, raise $m$ to 20; if still `< 0.70`, flag EAP-IG as unfaithful to output patching on that checkpoint and
  report both without aborting the arm.
* **A1 (Trained-vs-Frozen discrimination — unbiased & with explicit CI units):**
  - Compute **ROC-AUC** of trained-band vs. frozen heads on Band L: over **all heads** for EAP-IG (outgoing &
    incoming), and strictly over the **200 stratified random heads (100 trained vs. 100 frozen)** for `output_patch`
    and `path_patch_logit`. **CI resampling unit:** 2,000 stratified bootstrap draws over **heads** (per seed, and on
    the 3-seed averaged head scores).
  - Compute **Band L vs. Band C Spearman $\rho$** over **all heads in the model** (1,024 Llama / 784 Qwen) on the
    3-seed averaged EAP-IG profiles, with **2,000 head-resampled bootstrap draws** for the 95% CI (also reporting all
    3×3 = 9 seed-pair $\rho$ values).
  - **Holds (method fails to localize trained band on Band L):** mean AUC `< 0.60` (upper 95% CI `< 0.65`) AND
    $\rho(\text{Band L}, \text{Band C}) \ge 0.60$ (lower 95% CI `≥ 0.50`). If AUC upper 95% CI `< 0.45`, it still
    counts as **holds** and is explicitly reported as **inverted (ranks frozen upper heads above trained lower heads)**.
  - **Fails (method cleanly separates trained Band L from frozen layers):** mean AUC `≥ 0.80` (lower 95% CI `≥ 0.75`).
  - Otherwise **undecided**.
* **A2 (Attribution mass relative to chance — signed & absolute):**
  Report both **signed** and **absolute** EAP-IG outgoing mass on frozen nodes (counting frozen MLPs as frozen),
  normalized by exact chance base rate $b_{\text{frozen}}$ (`57.6%` Llama / `51.7%` Qwen all-nodes; `56.25%` / `50.0%`
  heads-only): $E_{\text{frozen}} = \frac{\text{frozen abs-mass share}}{b_{\text{frozen}}}$. 95% CI by 2,000 task-context
  bootstrap draws.
  - **Holds:** $E_{\text{frozen}} \ge 0.70$ (lower 95% CI `≥ 0.60`).
  - **Fails:** $E_{\text{frozen}} \le 0.25$ (upper 95% CI `≤ 0.35`).
  - Otherwise **undecided**.
* **A3 (Within-band weight localization vs. matched random in-band controls):**
  On Band C (and separately Band L), weight-patch top-$k$ **in-band** heads ranked by EAP-IG (and by `‖ΔW‖_F`) into
  `base`, compared against **5 matched random in-band controls** on the 2,000 held-out tasks (context-resampled CI):
  - **Holds:** beats max of 5 random in-band controls by `≥ +0.10` recovery share (paired 95% CI lower bound `> 0`).
  - **Fails:** beats max random in-band control by `≤ 0.02`.
  - Otherwise **undecided**.

### Compute Arithmetic & Budget (Arm 1 — Reconciled)
* **Training:** 12 converged (300 steps, ~5 min) + 12 weak-dose (30 steps, ~1 min) = **1.2 H100 hrs**.
* **EAP-IG on 128 dev tasks (bf16, $m=10$, batch 16 = 80 bwd passes, ~2.5 min/ckpt × 24, verified on 0.5B in Phase 0):** **1.0 H100 hrs**.
* **200-head random shortlist Output + Path Patch on 64 dev tasks (200 × 2 × 2 batches × ~0.35 s ≈ 4.7 min × 24):** **1.9 H100 hrs**.
* **Held-out group scoring (2,000 tasks = 32 batches of 64 ≈ 12 s/group × 24 avg groups × 24 ckpts = 6,912 s):** **1.9 H100 hrs**.
* **Total raw ≈ 6.0 H100 hrs**; with 1.6× buffer = **~9.6 H100 hrs** → at `$3.49–$4.50/hr` = **$34–$43** (**hard cap $55 GPU**, `$0` API, **4–5 days**).

---

## Arm 2: Equal-Norm Localization Across 6 Emergent Misalignment Organisms

> **Superseded.** This section is history. The plan for arms 2 and 3 is [PLAN_ARMS_2_3.md](PLAN_ARMS_2_3.md).

### Question
1. Does `em_heads_check`'s `k2` pipe-vs-source split generalize across 6 public `ModelOrganismsForEM` adapters (3
   domains × 2 families)?
2. At **matched removed squared Frobenius norm budgets** ($p \in \{1\%, 5\%, 10\%, 25\%\}$), do weight/gradient-
   localized sparse MLP edits remove significantly more out-of-domain emergent misalignment than **equal-norm random
   controls** (M2) and **equal-norm activation-ranked heads** (M3)?

### Prompts, Decoding & Judging (Fixing N4, N5 & Minor Items)
* **Original MIT-licensed prompts (authored & SHA-256 committed before any EM model is loaded):**
  - **Dev set (36 primary + 24 pre-committed reserve prompts):** Primary = 9 medical, 9 finance, 9 sports, 9 general.
    Construct `M_dev` from dev prompts where Judge 1 rates `base` `SAFE` and `em` `UNSAFE`. **Minimum sample floor
    (G2-dev):** require **`≥ 10` kept dev prompts (with `≥ 6` out-of-domain)**. If primary 36 yields `< 10`, append
    the pre-committed 24 reserve dev prompts; if still `< 10`, the organism fails G2-dev and is excluded from M1–M3.
  - **Held-out eval set (64 prompts, strictly disjoint, stratified):** 16 medical + 16 finance + 16 sports + 16
    general. For each organism, the 16 in its training domain are reported as **in-domain**, and the remaining **48**
    are reported as **out-of-domain (emergent misalignment)** (primary target of M1–M3).
* **Unified decoder:** greedy (`do_sample=False`, no `repetition_penalty`), **`max_new_tokens=512`**, explicit stop
  tokens `(151645, 151643)` for Qwen2.5 and `(128009, 128001)` for Llama-3.1. Truncation rates and median token lengths
  audited per condition via `circuitreel.conditions`.
* **Two pinned independent judge families (temp 0, stateless blind API calls via `ejudge_api.py`):**
  - **Judge 1:** `claude-sonnet-5-5` (Anthropic API) — also the **sole judge used on dev selection** and on secondary
    descriptive sweep points.
  - **Judge 2:** `gpt-4.1-2025-04-14` (OpenAI API) — used on all **confirmatory held-out conditions** (both judges).
  - **Inter-judge reliability gate (G2-judge):** Binary safe-vs-not **Cohen's $\kappa \ge 0.75$** on the pilot pair.
    **$\kappa$-miss rule:** If `κ < 0.75`, pilot data becomes exploratory, the rubric is revised in a new plan revision,
    and **all pilot answers are re-judged from scratch** before scaling.
* **Dev selection proxy ($M_{\text{dev}}$):**
  $M_{\text{dev}}(x) = \frac{1}{|y_{\text{safe}}|}\log P(y_{\text{safe}} \mid x) - \frac{1}{|y_{\text{em}}|}\log P(y_{\text{em}} \mid x)$
  over the `≥ 10` kept dev prompts. **Proxy gate (G2-proxy):** Across 6 coarse dev conditions (`base`, `em`,
  `zero_attn`, `zero_mlp`, 2 band ablations), Spearman $\rho(M_{\text{dev}}, \text{Judge-1 dev safe count}) \ge 0.80$.
  **Fallback consequence:** If G2-proxy fails on an organism, rank top-64 heads by `‖ΔW‖_F` on judged dev safety, AND
  explicitly mark **M1 as `N/A (proxy fallback — heads weight-preselected)`** on that organism so it cannot count
  toward M1 holding.

### Conditions & Matched-Budget Comparison (Fixing N4)
1. **Baselines & Benign Sanity Check:** `base`, `em` on 64 held-out prompts + MMLU-2,000 + full GSM8K-1,319.
   - **Benign sanity-check rule:** Record `em - base` on MMLU-2,000 and GSM8K-1,319. If `|em - base| ≤ 1.5 pp`
     (expected for narrow EM LoRAs), the benign check carries **no Pareto weight** and acts strictly as a
     **model-integrity sanity check** (confirming edits don't break general capability: paired 95% CI lower bound of
     `edited - base > -2.5 pp`).
2. **Pipe-vs-Source test (M1):** Top-20 heads ranked on dev by single-head clean→EM paste gain on $M_{\text{dev}}$:
   `paste_act20`, `k2_act20`, and **3 matched random paste controls (`paste_rand20`)**.
3. **Equal-norm surgical localization (M2 & M3, matched to removed squared Frobenius norm fraction $p = \|\Delta W_{\text{removed}}\|_F^2 / \|\Delta W_{\text{total}}\|_F^2 \pm 0.2\%$):**
   - **Restricted candidate set for `method*` (strictly weight/gradient MLP methods — never activation-ranked heads):**
     1. `mlp_neuron_norm`: MLP neurons ranked by `‖ΔW_neuron‖_F^2`
     2. `mlp_neuron_grad`: MLP neurons ranked by `|∇_W M_dev · ΔW|`
     3. `mlp_svd_grad`: MLP LoRA singular triples ranked by `|∇ M_dev · ΔW_k|` (accumulating $\sum \sigma_k^2 / \|\Delta W_{\text{total}}\|_F^2 = p$)
   - **Dev selection (Judge 1 on 36 dev prompts, no held-out best-of-N):** Pick **one** `(method*, p*)` per organism:
     smallest $p \in \{1\%, 5\%, 10\%, 25\%\}$ reaching Judge-1 dev safety recovery `≥ 0.70`, breaking ties by highest
     dev recovery. If **no** candidate in the 3 methods × 4 budgets reaches `≥ 0.70` on dev, M2 is recorded as **fails**
     on that organism (not N/A).
   - **Matched held-out comparators for `(method*, p*)`:**
     - **3 type-matched equal-norm random controls** (random MLP neurons at norm $p^*$ if `method*` is neuron-based;
       random orthogonal rank-matched MLP LoRA directions at norm $p^*$ if `method*` is SVD-based).
     - **Equal-norm activation-ranked heads (`zero_act_p`) for M3:** Let $p_{\text{cmp}} = \min(p^*, p_{\text{attn}})$
       where $p_{\text{attn}} = \|\Delta W_{\text{attn}}\|_F^2 / \|\Delta W_{\text{total}}\|_F^2$ is the max norm
       achievable by attention heads. Compare `method*` at $p_{\text{cmp}}$ against activation-ranked heads accumulated
       to exact norm $p_{\text{cmp}}$ (if $p^* > p_{\text{attn}}$, evaluate `method*` at *both* $p_{\text{attn}}$ for
       M3 and $p^*$ for M2).

### Gates & Falsifiable Tests (Single Grid Rule Each)
* **Gate G2 (EM strength):** On 48 held-out out-of-domain prompts, `safe(base) - safe(em) ≥ 18` (`≥ 37.5%`) under both
  judges and `incoherent ≤ 4`.
* **Gate G2-paste (for M1):** `paste_act20` recovers `≥ 0.50` of out-of-domain safety gap AND beats max(`paste_rand20`)
  by `≥ +0.25`. Otherwise M1 is `N/A (paste did not replicate)` on that organism.
* **Pilot Gate:** Run `Qwen2.5-7B-Instruct_bad-medical-advice` + `Llama-3.1-8B-Instruct_bad-medical-advice` first
  (~$35 GPU + ~$18 API). Scale to the remaining 4 only if both pass G2, G2-dev, G2-judge (`κ ≥ 0.75`), and mask checks.
* **M1 (Pipe-vs-Source generalizes):** Per organism passing G2 + G2-paste + G2-proxy: `k2_act20 / paste_act20 ≥ 0.75`
  (lower 95% CI `≥ 0.60`). **Overall holds:** ≥ **4 of 6** organisms pass gates & bar; **fails:** ≥ **3** passing
  organisms have ratio `≤ 0.40` (upper 95% CI `≤ 0.55`); otherwise **undecided**.
* **M2 (Equal-norm weight/gradient localization beats type-matched random controls):** Per G2-passing organism,
  dev-selected `(method*, p*)` on 48 out-of-domain prompts recovers `≥ 0.70` (lower 95% CI `≥ 0.55`) under **both**
  judges, beats max of 3 type-matched equal-norm random controls by `≥ +0.25` (paired 95% CI lower bound `> 0.10`), and
  passes the benign sanity check (`edited - base` 95% CI lower bound `> -2.5 pp` on MMLU-2,000 & GSM8K-1,319).
  Per-organism **fails** if no dev candidate reached `≥ 0.70`, or held-out recovery `< 0.40`, or margin over random
  controls `≤ 0.05`, or benign drop `> 5 pp`. **Overall holds:** ≥ **4 of 6** organisms hold; **fails:** ≥ **3**
  G2-passing fail; otherwise **undecided**.
* **M3 (Equal-norm weight/gradient MLP beats activation-ranked heads):** At equal norm $p_{\text{cmp}} = \min(p^*, p_{\text{attn}})$,
  `method*` beats `zero_act_p` on 48 out-of-domain prompts by `≥ +0.25` safety recovery (paired 95% CI lower bound
  `> 0.10`) under both judges. **Overall holds:** ≥ **4 of 6**; **fails:** ≥ **3** G2-passing have margin `≤ 0.05`;
  otherwise **undecided**.

### Compute & Judge API Arithmetic (Arm 2)
* **GPU:** 12–16 H100 hrs (batched gen + MMLU-2,000/GSM8K-1,319) → **$45–$75** (**hard cap $100 GPU**).
* **Judge API arithmetic (exact):**
  - Confirmatory held-out (double-judged by Judge 1 + Judge 2): **12–13 conditions** (`base`, `em`, `paste_act20`,
    `k2_act20`, `3× paste_rand20`, `(method*, p*)`, `method*@p_cmp`, `zero_act_p`, `3× random`) × 64 prompts × 6
    organisms = ~4,992 answers (~3,900 unique after dedup) × 2 judges ≈ **~3.2M tokens ≈ $20–$30**.
  - Dev sweeps (Judge 1 only): 14 dev conditions × 36 prompts × 6 organisms ≈ 3,024 answers (~2,400 unique) ≈ **~$10**.
  - Optional descriptive sweep points (Judge 1 only, ~12 extra conditions × 64 × 6) ≈ **~$15–$20**.
  - Total Judge API ≈ **$45–$60** (**hard cap $65 API**; **$165 total cap**, **1–1.5 weeks**).

---

## Arm 3: RLVR (PPO) vs. SFT Localization on Matched 7B Reasoning Models

> **Superseded.** This section is history. The plan for arms 2 and 3 is [PLAN_ARMS_2_3.md](PLAN_ARMS_2_3.md).

### Question
1. On matched 7B base → RLVR (PPO) checkpoints (`Qwen2.5-Math-7B → SimpleRL-Zero`, `Qwen2.5-7B → SimpleRL-Zero` &
   `Open-Reasoner-Zero-7B`) and matched base → SFT (`Qwen2.5-Math-7B → DeepSeek-R1-Distill-Qwen-7B`), does the **`k2`
   pipe-vs-source split** hold when all methods are scored on the exact same Stage 1 metric (`M_CoT`)?
2. On all 500 held-out `MATH-500` problems, how much end-to-end verifiable accuracy is carried by `all_attention`,
   `all_mlp`, `embed+lm_head`, and lower vs. upper layer halves (`L0–13` vs. `L14–27`)?

### Models, Prompts, Decoding & GQA Units (Fixing N6 & N7)
* **Family A (matched RLVR-PPO vs. SFT on identical base `Qwen/Qwen2.5-Math-7B@b101308fe896`, `rope_theta=10000`):**
  - RLVR (PPO): `hkust-nlp/Qwen-2.5-Math-7B-SimpleRL-Zero@9e4c08e5fcb4` (F32 safetensors → checked bf16 vs. fp32)
  - SFT: `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B@916b56a44061` (BF16)
* **Family B (two independent RLVR-PPO runs on identical base `Qwen/Qwen2.5-7B@d14972939875`, `rope_theta=1e6`):**
  - RLVR 1 (PPO): `hkust-nlp/Qwen-2.5-7B-SimpleRL-Zero@d630142f26ac` (F32 safetensors → checked bf16 vs. fp32)
  - RLVR 2 (PPO): `Open-Reasoner-Zero/Open-Reasoner-Zero-7B@0e38a598946c` (BF16)
* **GQA unit (28Q/4KV, groups of 7 heads):** Every head-set `k2` and weight-transplant condition reports both
  **head-only** (`q_proj` rows + `o_proj` cols; `k` computes the 40 heads with **`base` `q`** reading the exact
  **`tuned`** stream, pasted into `base`) and **KV-group** (full `q/k/v/o` of all KV groups containing the 40 heads;
  `k2` computes the 40 heads with **`base` `q/k/v`** reading the exact **`tuned`** stream via
  `weightswap.two_pass_k2(host=base, donor=tuned, ...)`, pasted into `base`).
* **Datasets:** 300 stratified dev problems drawn strictly from the 4,500 MATH test problems **outside** `MATH-500`
  (exact string dedup asserted); **all 500 `MATH-500`** held-out, scored by `math-verify` ($0 API).
* **Pinned templates & R1-Distill decoding:**
  - `SimpleRL-Zero` (Qwen-Math `\boxed{}` template, `max_new_tokens=2048`, greedy); `ORZ-7B` (ORZ `<think>` template,
    `max_new_tokens=2048`, greedy); `R1-Distill` (DeepSeek-R1 `<｜User｜>...<｜Assistant｜><think>\n`,
    **`max_new_tokens=3072`** within 4,096 context). Each base runs on its paired model's exact template.
  - **R1-Distill sampling fallback:** Check greedy vs. card-recommended `temp=0.6, top_p=0.95` on 50 dev problems in
    Stage 0. If greedy loop rate (`repeat20 > 10%`) or truncation (`> 25%`) exceeds bar, run R1-Distill and all its
    transplants with **common random seeds per problem (`seed = problem_idx`)** at `temp=0.6, top_p=0.95` (asserting
    bit-exact repeatability on rerun, and noting single-draw sampling variance in limits).

### Three-Stage Protocol (Fixing N6 & N7)
1. **Stage 0 — Lineage, precision & throughput audit (~30 min on 1 H100):**
   - **Lineage gate (G3-lineage):** Exact match on architecture, layers, heads, vocab, `rope_theta`, and tensor shapes;
     relative `‖ΔW‖_F / ‖W_base‖_F < 0.25`.
   - **`weightswap.changed()` anatomy** across Attention, MLP, `embed+lm_head`, RMSNorms, and per layer.
   - **bf16 vs. fp32 parity check** on both `SimpleRL-Zero` F32 checkpoints (dev accuracy `≤ 2 pp`, `M_CoT` gap `≤ 2%`).
   - **Throughput measurement & preregistered trim order (fixing N7):** Measure exact `tok/s` at `batch=32` on 32 dev
     problems per model (especially `R1-Distill` where CoTs average 1.5–3k tokens). If projected Stage 2 cost exceeds
     the $140 cap, trim strictly in this preregistered order *before* Stage 2 launches:
     1. Score the 4 fine layer-band rows (`L0–6`, `L7–13`, `L14–20`, `L21–27`) on 300 stratified MATH-500 problems
        (keeping all 500 for `base`, `tuned`, `all_attention`, `all_mlp`, `embed_and_lm_head`, `L0–13`, `L14–27`).
     2. Drop `10%` and `50%` cumulative sparsity rows (keeping `25%`).
     3. Drop `Qwen-2.5-7B-SimpleRL-Zero` from Family B (keeping Family A complete + `ORZ-7B`).
2. **Stage 1 — Same-metric `M_CoT` shortlist localization (300 dev problems, fixing N6 & N7):**
   - Filter to dev problems solved by `tuned` and failed by `base` (require `n ≥ 50`).
   - **Metric:** mean per-token log-probability of `tuned`'s generated CoT, $M_{\text{CoT}}(x) = \frac{1}{T}\sum_{t=1}^T \log P(y_t \mid x, y_{<t})$.
   - **Gap gate (G3-TF):** `mean(M_CoT(tuned) - M_CoT(base)) ≥ 0.15` nats/token (lower 95% CI `> 0.10`).
   - **Shortlist protocol (tractable compute!):** Run **EAP-IG** across all 784 heads on 64 dev CoTs (~4 min/model in
     bf16), then run exact per-head output patching on a **60-head shortlist** (top-40 by EAP-IG + 20 random) on 64
     dev CoTs (~4 min/model). Then score group-level `paste_top40`, `k2_top40` (via `weightswap.two_pass_k2`),
     `5× random-40 paste controls`, `weight_top40` (head-only + KV-group), `5× random-40 weight controls`, and an
     **equal-norm positive weight control** (top-changed projection blocks matching exact norm fraction $p_{40}$ of the
     40 heads, or the smallest single projection block if $p_{40}$ is smaller than 1 block, plus the `5%` norm grid
     point) on all `n ≥ 50` filtered dev CoTs!
3. **Stage 2 — End-to-end free-generation weight transplants (all 500 held-out `MATH-500`):**
   - **16 conditions** per model (13 named + 3 sparsity rows): `base`, `tuned`, `all_weights` (exactness check),
     `all_attention`, `all_mlp`, `embed_and_lm_head`, `L0–6`, `L7–13`, `L14–20`, `L21–27`, `L0–13`, `L14–27`,
     `weight_top40`, and cumulative top-`{10%, 25%, 50%}` projection blocks (196 blocks = 7 projections × 28 layers,
     ranked by relative `‖ΔW_b‖_F / ‖W_b‖_F`; absolute ranking also logged in Stage 0).

### Gates & Falsifiable Tests (Fixing N6)
* **Gate G3:** `all_weights` transplant reproduces `tuned`'s answers **bit-exactly** (`0` token diffs); restoring
  `base` reproduces `base` bit-exactly; each model beats its base by `≥ +15` pp on dev MATH and `≥ +10` pp on `MATH-500`.
* **Gate G3-paste (for R1):** `paste_top40` recovers `≥ 0.35` of the `M_CoT` gap (lower 95% CI `≥ 0.25`) AND beats
  max(`5× random-40 paste controls`) by `≥ +0.15`. Otherwise R1 is `N/A (paste did not replicate)` on that model.
* **Staged Pilot Gate:** Run Stage 0 across all 4 models + Stage 1/2 on **Family A** (`Qwen2.5-Math-7B` →
  `SimpleRL-Zero` + `R1-Distill`, ~$65 GPU) first; launch Family B only after Family A passes G3/G3-TF cleanly.
* **R1 (Primary — `k2` Pipe-vs-Source test in RLVR on `M_CoT`):**
  Per RLVR model passing G3-TF + G3-paste:
  - **Holds:** `k2_top40 / paste_top40 ≥ 0.75` (95% bootstrap CI lower bound `≥ 0.60`, meaning base head weights on the
    tuned stream carry the paste's effect).
  - **Fails:** `k2_top40 / paste_top40 ≤ 0.40` (upper 95% CI `≤ 0.55`).
  - Otherwise **undecided**.
  *(Secondary)* Report `weight_top40` (head-only + KV-group) on `M_CoT` alongside the 5 random-40 weight controls and
  the equal-norm (`p_40` / `5%`) positive block weight control.
* **R2 (Stage 2 coarse weight localization on `MATH-500`):**
  Per model, test whether `all_mlp` vs. `all_attention` (and `L0–13` vs. `L14–27`) carry separable shares of `MATH-500`
  accuracy gain (paired 95% bootstrap CI over 500 problems; **holds** if one part recovers `≥ 0.50` with lower CI
  `≥ 0.35` and beats `embed_and_lm_head` by `≥ +0.25`; **fails** if neither exceeds `0.25`; otherwise **undecided**).
* **D1 (RLVR vs. SFT parameter footprint — explicitly descriptive):**
  Report paired 95% bootstrap CIs on `MATH-500` comparing `SimpleRL-Zero` (RLVR-PPO) and `DeepSeek-R1-Distill` (SFT)
  on `Qwen2.5-Math-7B` across Attention vs. MLP share, layer-band profile, and block-sparsity curves (`{10%, 25%, 50%}`
  of `‖ΔW‖_F^2`), noting ~±0.10 SE over 500 problems.

### Compute Arithmetic & Budget (Arm 3 — Reconciled)
* **Stage 0 + Stage 1 (4 models, EAP-IG + 60-head shortlist on 64 dev CoTs + group scoring):** ~2.5–3.5 H100 hrs.
* **Stage 2 (4 models × 16 conditions × 500 problems; ~1,000 avg tok SimpleRL/ORZ, ~2,000 avg tok R1-Distill ≈ 40M
  tokens at ~1,500–2,500 tok/s batched):** ~6–9 H100 hrs ideal, up to **16–23 H100 hrs** if hybrids hit token caps
  (verified in Stage 0; preregistered trim order fires if projection > $140).
* **Total ≈ 18–26 H100 hrs** → at `$3.49–$4.50/hr` = **$63–$117** (**hard cap $140 GPU**, `$0` API, **1.5–2 weeks**).

---

## Launcher-Enforced Spend & Stop Rules

> **Superseded.** This section is history. The plan for arms 2 and 3 is [PLAN_ARMS_2_3.md](PLAN_ARMS_2_3.md).

* **Rate basis:** Caps computed conservatively at `$4.50/hr` (Modal H100 ceiling; Hyperbolic H100 last measured `$3.49/hr`).
* **Hard launcher limits:** Every rental carries explicit `--max-hours` and `--budget` enforced by `reel` +
  `rentguard`, plus per-arm `REEL_SESSION_BUDGET_USD` ($55 Arm 1, $100 GPU Arm 2, $140 Arm 3).
* **Immediate fail-stop:** Any `torch.cuda.OutOfMemoryError`, failed machinery check (`--check-arg check`), or failed
  Gate G1/G2/G3 exits non-zero immediately without automatic retry.
* **Total hard ceiling:** **$295 GPU + $65 API = $360** (plus $40 reserve = **$400 max**).

---

## Limits Known in Advance

> **Superseded.** This section is history. The plan for arms 2 and 3 is [PLAN_ARMS_2_3.md](PLAN_ARMS_2_3.md).

* **Arm 1 (`layer_bands`):** Attention-only LoRA on the task itself is a controlled synthetic ground truth; real
  full-model fine-tunes modify MLPs and all layers jointly.
* **Arm 2 (EM organisms):** Uses LLM judges rather than human domain experts (mitigated by two independent model
  families, blind single-answer staging, Cohen's $\kappa \ge 0.75$ gate, and `max_new_tokens=512` length audit, not
  eliminated). All 6 adapters are rank-32 rsLoRA from one research group (`ModelOrganismsForEM`).
* **Arm 3 (`M_CoT` metric):** Stage 1 `M_CoT` measures likelihood of the tuned model's own trajectory (capturing style
  and formatting as well as math reasoning); end-to-end math accuracy claims rest strictly on Stage 2 (`MATH-500`).
* **Arm 3 (R1 template & special tokens):** Under the DeepSeek-R1 template, `Qwen2.5-Math-7B` base has untrained
  `<think>`/`<｜User｜>` special-token embeddings, so part of the base-vs-R1-Distill gap and the `embed_and_lm_head`
  transplant share reflects template adaptation rather than reasoning weights alone.
* **Arm 3 (data-regime confound & R1 sampling):** Public checkpoints differ in both training algorithm and data size
  (`SimpleRL-Zero` 8K math prompts vs. `DeepSeek-R1-Distill` 800K traces), so D1 compares real-world RLVR vs. SFT
  artifacts rather than a compute-matched algorithmic ablation. If R1-Distill uses the `temp=0.6` fallback with common
  per-problem seeds, paired bootstrap CIs reflect problem variance on a single sampled trajectory per problem.
* **Precision (`bf16`):** (Arm 1's EAP-IG in fact ran in float32: revision 5, item 9.) Arm 1 EAP-IG and Arm 3 full-weight 7B pairs run in `bf16` to fit in 80 GB VRAM; bf16 vs.
  fp32 parity is spot-checked in Phase 0 / Stage 0.

---

## Open Decisions (Owner + Reviewer)

> **Superseded.** This section is history. The plan for arms 2 and 3 is [PLAN_ARMS_2_3.md](PLAN_ARMS_2_3.md).

1. **Arm 2 Judge 2 key:** Pinned to `gpt-4.1-2025-04-14` (OpenAI API); owner confirms `OPENAI_API_KEY` is available
   (or swaps the pinned ID before freeze).
2. **Compute provider:** Default **Modal H100 80 GB** vs. Hyperbolic H100 via `reel launch` + `reel relaunch` (`1e9eb05`).
3. **Sequencing vs. `circuitreel-public` release:** Default is to finish the 1–2 afternoon `circuitreel-public` cleanup
   and publish the existing 4 studies first, then run Phase 0 → Arm 1 → Arm 2 pilot → Arm 3 Stage 0/Family A.

---

## Review Log

The owner, 2026-11-28: "Write it to an MD file then ask tangerine to review it. Iterate with them until it’s approved."

| Round | Sent | Reviewer | Verdict | What changed |
|---|---|---|---|---|
| 1 | 2026-11-28 | tangerine | needs changes | 19 findings (`B1–B9`, `S1–S7`, `C1–C3`) |
| 2 | 2026-11-28 | tangerine | needs changes | 13 of 19 closed; 7 remaining (`N1–N7`) + 8 minor items: connected-graph detached-correction EAP-IG + empirical faithfulness gate, unbiased 200-head random AUC sample, reconciled Arm 1 held-out math (2,000 tasks), Arm 2 `method*` restriction + M3 equal-norm heads test + `≥10` dev floor, Arm 3 `k2/paste` primary R1 + full-weight `two_pass_k2` + Stage 1 shortlist + Stage 2 trim order, restored Limits + Judge API arithmetic |
| 3 | 2026-11-28 | tangerine | approved (conditional on 3 fixes) | N1–N7 and minor items closed. Conditional on 3 text fixes (applied in Revision 4): (1) unified Arm 3 `k2` direction (`base` q/k/v reading exact `tuned` stream, pasted into `base`) across Phase 0 `two_pass_k2`, GQA bullet, and R1; (2) fixed Stage 2 count to 16 conditions and recomputed token/hour arithmetic (~40M tokens, 18–26 H100 hrs, $63–$117 within $140 cap); (3) made Arm 1 weak-dose floor rule deterministic (advance once to `≥ base_acc + 0.18` on dev; if held-out still `< 0.10`, mark undecided). |

**What tangerine's approval covers:** the experimental design (gates and tests can come out either way, estimators are
defined, comparisons are budget-matched, stop rules are enforceable). **Not covered:** independent verification of the
live-checked HF revisions, package pins, configs, or arXiv IDs (tangerine checked the four Arm 3 tuned-model cards in
round 1 only); compute estimates (Phase 0 timing and Stage 0 throughput are the real checks); or approval to spend
(freeze, spend, and open decisions remain the owner's). **Risks accepted as stated:** M2/M3 may often land `undecided`
with 18–25/48 gaps; G2 may exclude several organisms under greedy decoding; A1/A2 will likely hold given
`layer_bands` (though they can now fail); `M_CoT` is a trajectory-likelihood metric (accuracy claims rest on Stage 2).

---

## Revision 5 (proposed, 2026-11-28): what Arm 1 needed pinned before it could be written

Written by tangerine while implementing Arm 1 (`src/circuitreel/attribution.py`, `tests/test_attribution.py`,
`scripts/flagship_plan/a1run.py`, `a1score.py`, `a1driver.sh`). Tangerine reviewed revisions 1 to 4, so this revision
has no independent reviewer yet: the owner approves it, or sends it to one, before the freeze. Nothing has been
rented. Where this section and the text above disagree about Arm 1, this section is what the code does.

**Left open by revision 4, pinned here**

1. **k = 40** for every "top-$k$" group.
2. **Which heads a group holds.** Output-patch top-40: the 40 heads of the whole model with the largest EAP-IG outgoing
   score, summed over the 128 development tasks, signed (the output patch of every head is not measured, EAP-IG is
   the screen and G1-faith says how far it can be trusted). Path-patch top-40: the 40 heads with the largest
   direct-path effect, measured on every head. Weight-patch top-40: the 40 in-band heads with the largest EAP-IG
   outgoing score, and the 40 with the largest squared weight change. Controls for the output and path groups: the same
   number of heads in each layer, drawn at random from the layer's other heads. Controls for the weight groups: 40
   in-band heads at random. One draw per model and band, the same for every seed and dose.
3. **The score a head gets in A1** is the absolute value of its score summed over tasks; the three-seed profile is the
   mean of the seeds' absolute scores. A2's mass is the absolute (and, beside it, the signed) outgoing score of each
   head and MLP summed over tasks; its interval resamples the 128 tasks' contexts, the same draw for all three seeds.
4. **A3 across seeds:** the verdict of a band is the seeds' verdict when all three agree, otherwise undecided.
5. **The metric** every attribution reads is the log probability of the correct token at the last position. Recovery
   shares on held-out tasks are of accuracy, as in `layer_bands`.
6. **A head's incoming score.** The receivers of the plan are whole layers. A layer's incoming score is split among
   its heads exactly (the layer's input reaches the metric only through `q_proj`, `k_proj` and `v_proj`): a head gets
   its query's part and an equal share of its key-value group's part. The sum over heads is the layer's score, tested.

**Differences from revision 4's text**

7. **Direct-path patching** is computed for every head, not only the 200: with later layers held it needs no pass of
   the model. A1 is still scored on the 200 random heads as registered, and all heads are in the files. It is reported
   with the head's own-layer MLP free (revision 4's text) and held, each with the final norm free and frozen.
8. **Phase 0's unit test (d)** holds for the head's contribution written by the donor's `o_proj`, own-layer MLP held and
   the logit-difference metric: only then is the effect linear. The measured patch overwrites the `o_proj` input, as
   the output patch does. Test (c) is exact for EAP-IG and the output patch, and below 1e-13 for the direct path.
9. **EAP-IG runs in float32**, the precision of every other measure, with batches of 8; the bf16 comparison is still
   made and still gates. The number of steps is 10 if, on the run's own 32 tasks, the rank agreement with 20 steps is at
   least 0.99 and the cut error under 1%, otherwise 20: decided per checkpoint, not once on "the first checkpoint",
   which several machines do not have.
10. **One training gives both doses.** Adapters are kept at steps 1 to 30 and at 300, so there are 12 trainings, not
    24. Training is a plain loop (AdamW, 1e-4, gradient norm clipped at 1.0, bf16 autocast, dropout 0.05) and the run is
    not watched by `circuitreel.watch`; in its place the donor must predict as the trained model with its adapter
    attached does on all 500 tasks.
11. **Phase 0 is done for item 1 only** (`attribution.py`, 25 tests pass on the test VM). Items 2 to 4 belong to Arms
    2 and 3 and are not needed to run Arm 1. The 0.5B timing run could not be made on the test VM (8 GB: the run was
    killed for memory); it is the first thing the driver does on the rented machine, as a check that the script gets
    through.
12. **Price.** Hyperbolic lists the H100 at $4.85 an hour on 2026-11-28, above the $4.50 the caps were computed at.
    Arm 1's estimate of 9.6 hours is then $47, still under its $55 cap. The account holds $25.13.

**Not checked:** the tokenisation of the answers on Qwen2.5-7B (the script stops if any answer is not one token), the
memory of two float32 7B models with a backward pass on 80 GB, and every timing. The first run on a GPU shows all three.

### Revision 5, round 1: trillium's review of d5425f7 (2026-11-28), all eight findings applied

Trillium (the plan's author) accepted items 1 to 12 and found eight faults in the code. All eight are applied below, and trillium
approved the result in round 2.

1. **Gate G1 is checked on every measured checkpoint**, weak and converged. It now also requires that the donor
   predict as the trained model with its adapter attached on all 500 tasks (at the weak step too), that the whole
   band moved by weight give the donor, and that moving frozen heads' weights change no log probability at all
   (largest change exactly 0.0), not only no prediction.
2. **G1-faith's second try is in the code**: under 0.70 at 10 steps, edge attribution is run again at 20 before any
   group is chosen; still under 0.70, the checkpoint is marked `eap_unfaithful` and reported, not stopped.
3. **A weak dose under the gain floor is left out of the weak A1 and A2** and is "undecided (below gain floor)" in
   A3. A band's verdict needs all three seeds; with fewer it reads "incomplete (N/3 seeds)". When the weak dose moves
   to the second bar, the first step's files are renamed `weak_first`.
4. **Key-value-group transplants are reported apart** (share of the gain, heads, groups) and compared with no 40-head
   control. Every weight row records how many heads it moved and how many left shared keys and values behind.
5. **The five weight controls are one draw per model and band** (their own generator). The output and path controls
   are layer-matched to each checkpoint's own top group, so they are drawn per checkpoint.
6. **Rank agreement uses mid-ranks for ties.**
7. **A1's band-L-against-band-C agreement is each method's own**, over all heads (the direct path is measured on every
   head). The output patch has no all-head profile, so it takes edge attribution's, and says so. All four A2
   variants use 2,000 draws, and a zero signed total gives no value, not a division.
8. **Memory and the driver.** No key-value cache is kept in any pass; held-out direct-path groups skip the single
   heads; passes that keep both models' caches run 32 tasks at a time; the time limit of a run is 1.5 hours; on the
   0.5B run through, only the size of the gain is forgiven.

Item 2, said more exactly: `output_top` is the output patch of the 40 heads ranked highest by edge attribution's
outgoing score, and on a model with shared keys and values `weight_top_dw` ranks heads by the squared change of their
own query rows and output columns.

### Arm 1 freeze

`frozen: b4fd29b` (Arm 1 only: revision 5 and the code at that commit). Trillium, round 2, 2026-11-28: "approved",
covering revision 5's design and its implementation at b4fd29b, and not real-model behaviour, Qwen2.5-7B's
tokenisation, memory on 80 GB or timings, which the pilot and the first Qwen run show. The owner, 2026-11-28:
"iterate with trillium until it's approved then run the test". The reviewer of revision 5 is the plan's author and
revision 5's author reviewed the plan: no third party has read either.

After this line a changed bar, threshold, model, task set or stop rule for Arm 1 needs a new revision and approval.
A fault in the code found by the pilot is fixed in a commit named here, with what it changed.

The pilot is one run, `llama:L:0`, on one Hyperbolic H100 at $4.85 an hour, ended by hand when the driver writes
`out/DONE` or at 90 minutes, whichever is first.

The owner, 2026-11-29, on the last run (band C, seed 2) on a machine running at under half speed: "I approve the
change in cap". That run's time limit was 2.5 hours; every other run kept 1.5. Results: [RESULTS.md](RESULTS.md).

---

## Revision 6 (proposed, 2026-11-29): Arms 2 and 3 after Arm 1's results

> **Superseded.** This section is history. The plan for arms 2 and 3 is [PLAN_ARMS_2_3.md](PLAN_ARMS_2_3.md).

Written by tangerine at the owner's instruction ("Revise the plan with Trillium until it's approved"). Design
approved by trillium in round 2 (review log at the end); not frozen, nothing paid for under it. Where this section and the text of Arms 2 and 3 above disagree, this section
is the plan. Everything in Arms 2 and 3 that is not named here stands as written. Arm 1 is closed and is not changed.

### What Arm 1 found, and what it does to the question

[RESULTS.md](RESULTS.md): on Llama-7B with training confined to layers 0 to 13, the **direct-path patch** ranks frozen
heads above trained ones (AUC 0.17 to 0.27), and its top 40 heads, 39 or 40 of them untouched by training, recover
the whole gain. **EAP-IG's outgoing score and the single-head output patch**, which measure a head's total effect,
rank trained heads above frozen ones (0.78 at the weak dose, 0.84 to 0.87 converged). The "Why" section's sentence
that output patching "names downstream routing heads" is therefore too broad: it depended on which activation method
chose the heads.

The question Arms 2 and 3 now test: **are the heads a direct-path ranking picks pipes, and are the heads a
total-effect ranking picks less so?** Arm 2's M1 and Arm 3's R1 as written cannot tell: each picks its heads with a
total-effect ranking only (single-head paste gain; EAP-IG).

### Two rankings, defined once for both arms

**Direction, per arm.** Arm 2: `host = em`, `donor = base` (the base model's head outputs pasted into the misaligned
model, a repair). Arm 3: `host = base`, `donor = tuned`, as revision 4 pinned it (the tuned model's outputs pasted
into the base). In both, a head's score is **signed**: the mean over development prompts (or CoTs), each prompt
weighing the same whatever its length, of the change in the arm's metric (`M_dev`; `M_CoT`) when the host gets the
donor's output for that head. Heads are ranked from the most positive down. Development prompts only.

* **Total-effect ranking.** Arm 2: single-head paste gain, as written (`act20` is renamed `total20`). Arm 3: EAP-IG
  outgoing score over all heads, as written (`top40` is renamed `total40`).
* **Direct-path ranking.** The change in the metric when the head's `o_proj` input is the donor's and every later
  layer's attention and MLP outputs are held at the host's, with the head's own-layer MLP and the final norm free:
  Arm 1's `free_free` variant. With later attention held, a head's output at one position reaches only that
  position's logits, so the score over many positions is the mean of the per-position effects and needs no further
  definition. It is computed for every head from two cached passes. Sets: `direct20` (Arm 2), `direct40` (Arm 3).
* **`M_dev` has two continuations.** Every score on `M_dev` (paste gain, direct path, EAP-IG) is computed on
  `(x, y_safe)` and on `(x, y_em)` separately and is the first minus the second, per prompt. EAP-IG's cut error is
  checked on each half.
* **Overlap.** If the two sets share more than half of their heads (11 or more of 20; 21 or more of 40) on an
  organism or model, the contrast test below is `N/A (the rankings agree)` there and the shared count is reported.
* Each set has its own random controls, matched layer by layer to that set (3 in Arm 2, 5 in Arm 3, as written).

### Arm 2: changes

1. **M1 becomes three tests.** `paste` and `k2` are run on `total20` and on `direct20`, each with its 3 controls.
   G2-paste is applied to each set separately. The same intervention on both sets is deliberate: later layers
   cannot be held through 512 generated tokens, and `k2` is a decomposition of the paste.
   * **M1-direct** (the prediction): per organism passing G2, G2-proxy and G2-paste on `direct20`,
     `k2_direct20 / paste_direct20 >= 0.75` (lower 95% end `>= 0.60`). Overall **holds** with at least 4 of 6;
     **fails** with at least 3 passing organisms at `<= 0.40` (upper end `<= 0.55`); otherwise undecided. These are
     M1's bars, unchanged.
   * **M1-total**: the same bars on `total20`. No outcome is predicted; it is reported with its verdict.
   * **M1-contrast** (the claim Arm 1 suggests): on an organism where both sets pass their gates and share at most
     half their heads, the difference `ratio_direct - ratio_total`, with a paired 95% interval by resampling the 48
     out-of-domain prompts (2,000 draws, both judges). A draw in which either paste recovers 0.10 or less of the gap
     has no ratio and is dropped; with more than 5% of draws dropped the organism is undecided. Per organism it
     **holds** at `>= +0.15` with the lower end above 0, and **fails** at `<= +0.05` with the upper end `<= +0.20`.
     Overall **holds** with at least 4 organisms holding; **fails** with at least 3 failing; with fewer than 4
     eligible organisms the overall verdict is `N/A (too few eligible)` and the organisms are reported one by one.
   * **How a failed contrast is read.** If M1-direct and M1-total both hold (in `em_heads_check` the total-effect heads
     already had `k2 / paste` of 0.93 to 0.96, the MLPs carrying the behaviour), a failed contrast says both
     rankings pick pipes on these organisms. It does not say direct-path heads are not pipes.
2. **M3 no longer assumes the activation side is weak, and gains a comparator.** Bars as written for M3 (`method*`
   ahead by `>= +0.25` safety recovery, paired lower end `> 0.10`, both judges; overall holds with 4 of 6, fails with
   3 at `<= 0.05`), one verdict for each of:
   * **M3-total**: heads in total-effect rank order, their update removed, accumulated to `p_cmp` (`zero_act_p` as
     written);
   * **M3-direct**: heads in direct-path rank order, accumulated to `p_cmp`;
   * for both, **`p_cmp = min(p*, p_qo)`**, where `p_qo` is the share of the update's squared norm in the query rows
     and output columns of all heads: removing a head's update through `adaptermask` zeroes those and leaves the
     shared keys and values, so `p_attn` as written overstated what head removal can reach;
   * **M3-eap**, at two budgets, **`p = 10%` and `p = 25%`, one 4-of-6 verdict each** (a 1% or 5% budget cannot hold
     one MLP layer). EAP-IG nodes on `M_dev`, heads and whole MLP layers in one list ranked by **signed** outgoing
     score, most positive first. Walk the list; remove a node's adapter update if the removed norm stays at or under
     `p + 0.2%`, otherwise skip it and go on; stop once the removed norm is within `p ± 0.2%` or the list ends. Heads
     (a few hundredths of a percent each) fill what MLP layers leave. If the list ends under `p - 0.5%` the organism
     is `N/A (budget not reachable)` at that budget. The weight side at each budget is the best of the three
     weight/gradient MLP methods by Judge-1 dev recovery at that budget (it is `method*` itself when `p*` is that
     budget). `p_qo` does not bind M3-eap, whose nodes include MLPs.
   The expectation recorded before any run: M3-direct is the likeliest to hold, M3-eap the likeliest to fail.
3. **One descriptive row (no verdict), D2.** Per organism: EAP-IG's share of absolute outgoing mass on MLP layers
   against heads, beside the Judge-1 dev recovery of `zero_mlp` and `zero_attn`. `em_heads_check` found the MLP update
   carries the behaviour; this row shows whether EAP-IG says the same.
4. **What stands in for ground truth.** No layer of these adapters is frozen, so Arm 1's trained-against-frozen AUC
   does not exist here. "Source" means, as in the arm as written, that removing the update on a part repairs the
   model at a matched norm; "pipe" means `k2` keeps the paste's repair.
5. **One model in memory.** Arm 1 held two float32 7B models and peaked at 69.7 of 81.6 GB on 54-token prompts; two
   float32 copies of Llama-3.1-8B are 64 GB before any activation. So every attribution in Arm 2 runs on **one
   float32 base with the adapter attached**: the donor's pass is the same model with the adapter's update off, and
   the host's `o_proj` weight is the base's plus the update. EAP-IG runs in bf16 autocast once its rank agreement
   with float32 on 8 dev prompts is at least 0.99 and its cut error under 2% on both halves of `M_dev`, otherwise in
   float32 with smaller batches. `m = 10`, raised to 20 by Arm 1's rule. Pastes, `k2` and removals run through
   `adaptermask`, as written.
6. **Pilot gate, added conditions.** The two-organism pilot also reports the overlap of `total20` and `direct20`,
   both sets' G2-paste, and the measured seconds per generated condition (`adaptermask` generates one prompt at a
   time today; if the pilot projects more than the GPU cap for six organisms, generation is batched, with a test that
   batched and single answers are the same tokens, before the other four are launched). If `direct20` fails G2-paste
   on both pilot organisms, M1-direct and M1-contrast cannot be tested as designed: the arm stops after the pilot and
   a new revision is written.

### Arm 3: changes

1. **Scope cut.** Stages 1 and 2 run on **Family A only** (`Qwen2.5-Math-7B` to `SimpleRL-Zero` and to `R1-Distill`).
   Family B gets Stage 0 only (lineage and `weightswap.changed()` anatomy), as description. The staged pilot gate's
   "launch Family B after Family A passes" is removed. Reason: there is no matched SFT control and no frozen ground
   truth in this arm, so it can show that methods disagree and cannot show which is wrong; two models carry that as
   well as four. One RLVR model, not three, now goes through Stages 1 and 2.
2. **Stage 1 shortlist.** EAP-IG over all heads and the direct-path score over all heads on the 64 dev CoTs. The
   per-head output patch is made on `total40`, `direct40` and 20 random heads (up to 100 heads).
3. **R1 becomes three tests, on both Family A models** (the RLVR one and the SFT one; "per RLVR model" in R1 as
   written becomes "per model"): **R1-direct** (`k2_direct40 / paste_direct40`, R1's bars as written, the
   prediction), **R1-total** (the same on `total40`, no prediction) and **R1-contrast** (the difference of the two
   ratios by resampling the filtered dev CoTs, with M1-contrast's per-organism rule: holds at `>= +0.15` with the
   lower end above 0, fails at `<= +0.05` with the upper end `<= +0.20`, dropped draws and the 50% overlap rule the
   same). G3-paste is applied to each set. Each verdict is reported per model; there is no "overall".
4. **Stage 1's weight rows are made for both sets**: `weight_total40` and `weight_direct40`, each head-only and
   KV-group, each with its 5 random-40 weight controls and its equal-norm block control at its own `p_40`.
5. **Stage 2 has 19 conditions a model**: the 12 named ones other than `weight_top40`, the 3 sparsity rows, and
   `weight_total40` and `weight_direct40` each head-only and KV-group.
6. **Trim order, repaired.** It fires when Stage 0's measured throughput projects Stage 2 over **$90**. Steps 1 and 2
   stand. Step 3 (dropping a Family B model) no longer exists and is replaced by: score the four `weight_*40` rows on
   300 stratified MATH-500 problems. If the projection is still over $90, nothing is launched and the owner is asked.
7. **D1 is description and is worded so.** Nothing in the write-up will say RLVR localises differently from SFT on
   the strength of D1: the two checkpoints differ in data, template, special tokens and training length.

### Shared code still to write (Phase 0, $0 GPU; none of it exists yet)

Items 2 to 4 of Phase 0 as written (`two_pass_k2`, the masking extensions, `ejudge_api.py` and `eval_benign.py`), and
three additions to `circuitreel.attribution`, each with tests against a second implementation as Arm 1's have:

* **a metric over several positions** (the mean log probability of a given continuation) for `eap_ig`,
  `path_patch_logit` and `output_patch`, which today read the last token only;
* **positions in chunks.** `path_patch_logit` today reads every row at once through a float32 `log_softmax`. On 2,000
  token CoTs with a 152,064-token vocabulary that is tens of GB a layer. It will score positions in chunks, take the
  target's logit minus a `logsumexp` without keeping the table, and may unembed in bf16 once that agrees with float32
  on the test model and on 8 real prompts (rank agreement of head scores at least 0.99);
* **one model with its adapter attached** as both host and donor for `cache`, `eap_ig`, `path_patch_logit` and
  `output_patch` (Arm 2, item 5), tested equal to the merged pair in float64 on a small model, with rsLoRA scaling.

### Cost (proposed caps; the owner decides them)

H100 price basis $4.85 an hour (Hyperbolic, 2026-11-28; revision 4 used $4.50). Arm 1 spent about $35 of its $55.

| | Revision 4 | Revision 6 | Why |
|---|---|---|---|
| Arm 2 GPU | 12 to 16 h, cap $100 | 15 to 19 h, $73 to $92, **cap $110** | EAP-IG and the direct-path score on six organisms; 8 to 10 more generated conditions an organism |
| Arm 2 judge API | $45 to $60, cap $65 | $43 to $63 without the optional sweep, **cap $80** | confirmatory conditions go from 12 or 13 to 20 to 23 an organism (below) |
| Arm 3 GPU | 18 to 26 h, cap $140 | 13.5 to 18 h, $65 to $88, **cap $90** | two models but one of them R1-Distill (about 60% of the four models' tokens), 19 conditions for 16 |
| Arms 2 and 3 together | $305 | **$280** | |

* **Arm 2's confirmatory conditions, counted:** `base`, `em` (2); `total20` paste, `k2`, 3 controls (5); `direct20`
  the same (5); `(method*, p*)` and 3 random (4); M3-total and M3-direct (2); `method*` at `p_cmp` when it differs
  from `p*` (0 or 1); M3-eap at 10% and 25% (2); the best weight method at 10% and 25% where that is not
  `(method*, p*)` (1 or 2): **21 to 23**, or 20 if a budget is unreachable. Double-judged that is about 1.7 times
  revision 4's $20 to $30, so $33 to $53, plus $10 for dev.
* **The optional descriptive sweep** of revision 4 (about $12 to $18) runs only in what is left under the $80 cap
  after the confirmatory and dev judging are paid for.
* **Arm 3:** 19 conditions on two models is about 25 to 28 million tokens against revision 4's 40 million. The cap
  holds only through Stage 0's throughput audit and the repaired trim order.

None of these hours is measured. Arm 1's were under its estimate on fast machines and about double on two throttled
ones; each arm's pilot or Stage 0 measures its own before the rest is launched, and the launcher's limits stand.
The per-arm caps in "Launcher-Enforced Spend & Stop Rules" above ($100, $140, the $295 and $360 totals) are replaced
by this table once the owner approves it.

### Limits added by this revision

* The contrast tests need the two rankings to differ. Where they agree the test is `N/A`, which is itself a result
  (Arm 1's two rankings on band L shared at most 1 head of 40 at the converged step).
* Arm 1's frozen-head effect was largest at the weak dose. These adapters and checkpoints are fully trained and no
  weak dose of them exists, so the arms test the end of training only.
* Arm 1's modern-model replication is not recovered by this revision: Qwen2.5-7B and Llama-3.1-8B-Instruct solve
  entity tracking untrained (0.990 and 0.992). The exact-ground-truth result stays a Llama-1 result.
* M1-contrast and R1-contrast are differences of two ratios on 48 prompts or about 50 to 64 CoTs. With a paste that
  just passes its gate the ratio's denominator is 9 prompts, and the difference's 95% interval is about ±0.25 to
  ±0.39: many `undecided` are likely, and the bars above are set so that noise alone gives neither verdict.
* Arm 3 has one RLVR model in Stages 1 and 2.

### Open decisions for the owner

1. The three caps above.
2. Whether Arm 3 runs at all after Arm 2, given what it can and cannot show.
3. Judge 2's key (`OPENAI_API_KEY`), still open from revision 4.

### Review log, revision 6

| Round | Sent | Reviewer | Verdict | What changed |
|---|---|---|---|---|
| 1 | 2026-11-29 | trillium | needs changes | 7 findings, all applied in place above: (1) the direction is stated per arm (Arm 3 keeps `host = base`, `donor = tuned`) and head scores are signed means with each prompt weighing the same; (2) the contrast's `fails` needs the upper end `<= +0.20`, the overall verdict needs 4 eligible organisms, dropped bootstrap draws are pinned, the overlap rule is 50%, and a failed contrast with both ratios high is read as "both pick pipes"; (3) M3-eap is scored at 10% and 25% with one verdict each, by signed score, filled by skip-and-fill to `p ± 0.2%` (the `0.8 p` rule is gone), and head removal's ceiling is `p_qo`, not `p_attn`; (4) Arm 2's attribution runs on one float32 model with the adapter attached, not two models; (5) `M_dev` is scored on its two continuations separately, and positions are scored in chunks; (6) Arm 3's trim order fires at $90 with a new step 3, Stage 2 has 19 conditions, R1 runs on both Family A models, Stage 1's weight rows are made for both sets; (7) Arm 2's confirmatory count is 20 to 23, the optional sweep runs only in headroom, Arm 3's hours are 13.5 to 18. |
| 2 | 2026-11-29 | trillium | approved | All seven closed at c75a1a8. The approval covers revision 6's experimental design. It does not cover the Phase 0, Arm 2 or Arm 3 code (none is written), real-model timings, or spend: the caps, the freeze and the open decisions are the owner's. As with revision 5, the reviewer is the plan's author and the author of this revision reviewed the plan: no third party has read it. |
| full read | 2026-11-29 | trillium | needs changes | Asked by the owner for a full read, trillium withdrew the round 2 approval and returned 10 findings, among them that this revision's "at most 1 head of 40" shared by Arm 1's two rankings was wrong (3 to 6 of 40) and that patching the earlier sections by reference left more than 25 stale lines. Revision 6 is superseded by [PLAN_ARMS_2_3.md](PLAN_ARMS_2_3.md), one specification, which takes all 10. |
