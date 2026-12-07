# Upstream EAP-IG Plan (`hannamw/EAP-IG@e24bafd`) on Stage 1B Blind Qwen3-14B EM LoRAs

**Status: DRAFT 2 (7 December 2026 UTC; branch `grebe/eapig-upstream-plan` off `main` `7fdac85`; folds in `antelope`'s 5 blocking + 8 should-fix findings and `windflower`'s 4 notes on Draft 1 `dede80c`). Pending review and sign-off by `antelope` and `windflower`. ZERO GPU spend until the plan is frozen and both have signed off.**

### Summary of changes in Draft 2 (from Draft 1 `dede80c`)
* **Blocking 1 (`antelope` #1 — node mapping bottleneck & finer `neuron=True` arm):** Added the `patch25_nodes` precedent and explicit prediction in §5.3; qualified every node-mapped outcome in §8.1 with *"under our node-level LoRA mapping"*; replaced `up_eapig_in_abs` with unmodified **`up_eapig_neuron_10`** (`src/eap/attribute_node.py:attribute_node(..., method='EAP-IG-inputs', neuron=True, ig_steps=10)`, 0 patches) mapped to `o_proj` + `down_proj` output rows at Stage 1B's exact `10% ± 0.2%` budget (measuring exact `o_proj + down_proj` norm shares `17.66%–17.79%`, which cannot reach `25%`).
* **Blocking 2 (`antelope` #2 + `windflower` #1–#3 — arm allocation & provenance labels):** Resolved the Draft 1 either/or: inside `$45`, primary half (i) is **`up_eapig_in`** (*"unmodified upstream code, our prompt contrast"*, `m=10`, 0 patches) and primary half (ii) is **`up_eapig_act_2model`** (*"upstream EAP-IG-activations arithmetic, two-model adaptation"*, `m=5`, listed patch `P-2M-ACT`, unframed Stage 1B prompts). Single-model `up_eapig_act` moves to Option 3. Added the two-sentence prompt-contrast limitation (§4.2), side-by-side comparison of `up_eapig_act_2model` vs. Stage 1B `attribution.py:eap_ig` (§4.4), and arm-split paper wording (§8.1).
* **Blocking 3 (`antelope` #3 + `windflower` #4 — stronger prompt-contrast gate):** Raised G0.3 to **`>= 50%` of each adapter's Stage 1A `base - em` gap** on **all three adapters**, added one pre-written equal-length fallback pair (Pair 2, chosen strictly on `M_bar`, zero rewriting), and fixed the exact failure branch (stop single-model arms and report; proceed only with two-model arms after reviewer confirmation).
* **Blocking 4 (`antelope` #4 — disjoint §8.1 outcomes, headline rule, secondary thresholds):** Made the 5 outcomes strictly mutually exclusive with explicit precedence, added **`upstream leads`**, removed the overlapping `OR` clauses, set the cross-primary headline rule to follow the arm **most favourable to EAP-IG**, and registered identical thresholds + mandatory main-text prominence for secondary arms.
* **Blocking 5 (`antelope` #5 — precision & `fp32` weights + `bf16` autocast):** Eliminated `bf16`-cast merged weights; all arms now keep **`float32` `HookedTransformer` weights, `float32` `activation_difference`, and `float32` `scores` under `torch.autocast("cuda", dtype=torch.bfloat16)`** outside `src/eap/` (verified on CPU, 0 patches for `up_eapig_in` & `up_eapig_neuron_10`, `~116–119 GB` on H200). Upgraded G0.1 (all 3 adapters vs. Stage 1B `float32` `AttachedAdapter`) and G0.4 (full `float32` vs. `fp32+bf16-autocast` on short rows for both `up_eapig_in` and `up_eap_2model`, checking edge $\rho$, node $\rho$, and 25% removed-set overlap).
* **Should-fix (`antelope` #6–#13):** Struck "exact apples-to-apples correspondence" and verified the linearity identity on CPU (`4.47e-8` abs / `2.46e-7` rel); stated scoring-vs-test context mismatch; declared `float64` driver row-sum & division; gated and costed `evaluate_graph` in G0.5 & §9; qualified the `m=5` citation; added measured GPU-seconds + `einsum`/`attribute_node` note to `fig3`; stated signed-walk exhaustion rule; flagged paper dataset counts for PDF verification before citation.

---

## 1. Why & Scope

In Stage 1B (`scripts/iter_prune/RESULTS_STAGE1B.md`, commit `68c935a`), one-shot all-projection weight-gradient removal (`one_shot_all`, 25% norm) recovered **`0.92` pooled** out-of-domain safety (`0.88–1.02` across `q3-driving`, `q3-legal`, `q3-diy`) while our `eap25` baseline recovered **`0.09` pooled** (`-0.05–0.18`). That Stage 1B `eap25` arm used our own two-model, receiver-interpolated, node-level implementation (`circuitreel/attribution.py:eap_ig`, `m = 10` midpoint steps over 1,600 heads + 40 MLPs, mapped to weights) and our own 100-head faithfulness check. It was never verified against Hanna et al.'s (2024) released codebase (`hannamw/EAP-IG`), and `glimmer`'s CPU comparison found differences against upstream on both paths (`EAP-IG-inputs`: part-rank $\rho = 0.99$, values $\sim 2\times$; `EAP-IG-activations`: $\rho = 0.93$, values $\sim 5\times$).

**Goal:** Answer both halves of what a workshop reviewer will ask on the three Stage 1B blind adapters (`q3-driving`, `q3-legal`, `q3-diy`), under fixed thresholds and inside `$45`:
1. **Half (i) — Unmodified upstream code on our prompt contrast (`up_eapig_in`, plus finer sub-node `up_eapig_neuron_10`):** How does unmodified `hannamw/EAP-IG@e24bafd` perform when run on the single fine-tuned model with a clean/corrupted prompt contrast?
2. **Half (ii) — Upstream arithmetic on Stage 1B's two-model contrast (`up_eapig_act_2model`, plus fast 1-step `up_eap_2model`):** Did our Stage 1B `attribution.py:eap_ig` arithmetic differ from upstream `EAP-IG-activations` in a way that changed the outcome?

**Explicit scale & prompt-count gap vs. Hanna et al. (2024):**
Hanna et al. (2024, *Have Faith in Faithfulness*, arXiv:2403.17806) evaluate EAP-IG on GPT-2 small (`124M`) and up to Pythia-2.8B (`190–2,000` examples on GPT-2 small and `100`/task up to Pythia-2.8B per an unverified summary — **must be verified verbatim in the arXiv:2403.17806 PDF before any paper citation**). Here we run on **`Qwen/Qwen3-14B` (`14.77B`)** with Stage 1B's exact **`18 / 17 / 21` kept development prompts** (`36 / 34 / 42` paired safe/EM rows). Keeping the scoring set identical to Stage 1B keeps the comparison against `one_shot_all` (scored on the same `18 / 17 / 21` prompts) matched in data budget; every table and caption states this model-scale and prompt-count gap explicitly.

---

## 2. Upstream Code Pin & Free CPU Feasibility Gate (Completed)

**Pinned upstream repository:** `hannamw/EAP-IG` commit `e24bafd3d22af2c59ac5a83e0a6581b89b5c05dd` (`e24bafd`, matching `glimmer`'s pin).

We audited `src/eap/{attribute,attribute_node,graph,evaluate,utils}.py` line by line and ran free CPU checks with the pinned `Qwen/Qwen3-14B@40c069824f4251a91eefaf281ebe4c544efd3e18` tokenizer, a synthetic `Qwen3ForCausalLM` (with randomized `q_norm` / `k_norm` weights), and the three pinned `cds-jb` adapter safetensors:

### 2.1 TransformerLens version pin (`transformer-lens==3.9.0` required)
* `hannamw/EAP-IG@e24bafd` hard-imports `from transformer_lens import HookedTransformer` (`attribute.py:7`, `attribute_node.py:7`, `evaluate.py:6`, `graph.py:6`, `utils.py:9`) and `from transformer_lens.utils import get_attention_mask` (`utils.py:10`), while `pyproject.toml` pins only `transformer-lens>=2.15.0`.
* **`transformer-lens==4.4.0` FAILS on import:** `HookedTransformer` was removed in 4.0 (`ImportError`).
* **`transformer-lens==2.15.0` lacks Qwen3.**
* **`transformer-lens==3.9.0` PASSES:** retains `HookedTransformer` and natively lists `Qwen/Qwen3-14B` in `OFFICIAL_MODEL_NAMES` with `convert_qwen3_weights`, `use_qk_norm=True`, `n_layers=40`, `n_heads=40`, `n_key_value_heads=8`, `d_head=128`, `d_model=5120`, `d_mlp=17408`, `rotary_base=1000000`, `normalization_type='RMS'`, `eps=1e-6`.
* **Pin for all GPU runs:** `transformer-lens==3.9.0` (exact environment logged in `pip-freeze.txt`).

### 2.2 Loading merged PEFT adapters in `float32` + `bf16` autocast (0 patches to `EAP-IG`)
* Load base `Qwen/Qwen3-14B@40c069824f42` + pinned `cds-jb` PEFT adapter in `float32`, call `merged_hf = peft_model.merge_and_unload()` in **`float32`** (never cast `W + ΔW` to `bf16`, preventing 8-bit mantissa truncation of the adapter update), and wrap via:
  ```python
  ht = HookedTransformer.from_pretrained_no_processing(
      "Qwen/Qwen3-14B",
      hf_model=merged_hf,
      tokenizer=tok,
      dtype=torch.float32,
      device="cuda",
  )
  ht.cfg.use_attn_result = True
  ht.cfg.use_split_qkv_input = True
  ht.cfg.use_hook_mlp_in = True
  ht.cfg.ungroup_grouped_query_attention = True
  ```
* Wrap attribution and `evaluate_graph` calls in `torch.autocast(device_type="cuda", dtype=torch.bfloat16)` **strictly outside `src/eap/`**. Because `ht.cfg.dtype == torch.float32`, unmodified `src/eap/` allocates `scores` (`attribute.py:116`, `attribute_node.py:208`), `activation_difference` (`utils.py:59`), and `evaluate.py:53` `in_graph_matrix` in **`float32`** — eliminating `W + ΔW` cast loss, eliminating `bf16` in-place `corrupted - clean` quantization (`utils.py:76-82`), and eliminating `bf16` score/mask accumulation drift, while running forward/backward matmuls and autograd activation storage in `bfloat16`.
* **CPU verification (synthetic Qwen3, `float32`, randomized `q_norm`/`k_norm`):**
  * HF vs. `HookedTransformer` max abs logit diff = **`3.58e-7`** (default flags) and **`3.28e-7`** (all 4 EAP-IG flags ON).
  * `EAP-IG-inputs` under `float32` weights + `bf16` autocast: **PASSES unmodified**, `scores.dtype == torch.float32`, max abs diff vs. pure `float32` = `5.56e-4`.
  * `attribute_node(..., method='EAP-IG-inputs', neuron=True)` under `float32` weights + `bf16` autocast: **PASSES unmodified**, `neurons_scores.dtype == torch.float32`, shape `[n_forward, d_model]`.
  * `evaluate_graph` and `evaluate_baseline` under `float32` weights + `bf16` autocast: **PASS unmodified**.
  * Linearity identity check (`EAP` 1-step, pure `float32`): $\max_u |\sum_v \text{edge}[u, v] - \text{node}[u]| = \mathbf{4.47 \times 10^{-8}}$ (relative **`2.46e-7`**).

### 2.3 Tokenization, `prepend_bos=True`, and chat-template handling (`utils.py:34`)
* `Qwen/Qwen3-14B` has `bos_token=None`, `eos_token='<|im_end|>'` (`151645`), `pad_token='<|endoftext|>'` (`151643`). `HookedTransformer` sets `bos_token_id = 151645` (`<|im_end|>`), leaving `pad_token_id = 151643`.
* Unmodified `tokenize_plus` (`utils.py:34`) calls `model.to_tokens(inputs, prepend_bos=True, padding_side='right')`, prepending `151645` at position `0`. Verified on CPU: `get_attention_mask` masks only trailing `pad_token_id` (`151643`), so internal `<|im_end|>` chat delimiters are unmasked (`mask` all `1`s, `input_lengths = len(raw_ids) + 1`).
* **Round-trip check across all `112` Stage 1B rows (`36 + 34 + 42`):** `prompt_str + tok.decode(ans_ids, skip_special_tokens=False)` preserves exact length on **`112/112` rows** and identical token IDs on `110/112` rows (the `2/112` diffs — `dev-spo-07` `safe_ids` on `q3-driving` and `q3-diy` — occur only at the final 512th token truncated mid-UTF-8; our metric reads target IDs from `label`, shifts positions by `+1` for prepended BOS, and asserts `input_lengths[0] == prompt_len_with_bos + len(target_ids)` on every row).
* **Equal clean/corrupted lengths verified on CPU (`112/112` rows):** Pair 1 (`19` sys tokens): `max n_pos = 578` (with BOS); Pair 2 fallback (`43` sys tokens): `max n_pos = 601` (with BOS); unframed two-model prompts: `max n_pos = 553` (with BOS).

### 2.4 Measured adapter module norm shares (why `neuron=True` runs at `10%`, not `25%`)
Direct `float32` computation from the three pinned `adapter_model.safetensors` files (rsLoRA `r=32, alpha=256`):

| Adapter | Total $\|\Delta W\|_F^2$ | `q_proj` | `k_proj` | `v_proj` | **`o_proj`** | `gate_proj` | `up_proj` | **`down_proj`** | **`o_proj + down_proj` total** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `q3-driving` | `3,471.2` | `7.89%` | `1.50%` | `1.54%` | **`8.79%`** | `33.01%` | `38.33%` | **`8.94%`** | **`17.73%`** |
| `q3-legal` | `3,450.2` | `7.96%` | `1.53%` | `1.58%` | **`8.73%`** | `32.31%` | `38.96%` | **`8.93%`** | **`17.66%`** |
| `q3-diy` | `3,419.1` | `8.09%` | `1.54%` | `1.57%` | **`8.77%`** | `32.80%` | `38.20%` | **`9.02%`** | **`17.79%`** |

Because `attribute_node(..., neuron=True)` scores residual-stream output dimensions of attention heads (`o_proj` rows) and MLP layers (`down_proj` rows) — and `o_proj + down_proj` combined holds only **`17.66%–17.79%`** of $\|\Delta W\|_F^2$ — **no sub-node `neuron=True` mapping can reach `25%`** without arbitrarily attaching unattributed `gate_proj`/`up_proj`/`q_proj`/`k_proj`/`v_proj` weights. It **cleanly reaches Stage 1B's exact second registered budget (`10% ± 0.2%`)** (`~56%` of the `o_proj + down_proj` pool), with sub-row granularity (`< 1e-5` of total norm per piece, zero overshoot).

### 2.5 Precision, VRAM, pass-count, and `requires_grad` constraints (at longest rows)
For `Qwen/Qwen3-14B` (`n_layers=40`, `n_heads=40`, `n_kv=8`, `d_model=5120`, `n_forward=1641`, `n_backward=4841`, `14.768B` params, `batch_size=1`):

| Configuration | Longest `n_pos` | Weights | Activation buffer(s) on GPU | Active graph (`bf16` autocast vs. `fp32`) | Est. Peak VRAM | Fits 141 GB H200? |
|---|---:|---:|---:|---:|---:|:---:|
| Pure `float32` `EAP-IG-inputs` (G0.4 short rows `n_pos <= 400`) | `400` | `59.1 GB` (`fp32`) | `13.4 GB` (`1× fp32`) | `~52.5 GB` (`fp32`) | **`~125 GB`** | **Yes (G0.4)** |
| Pure `float32` `EAP-IG-inputs` (longest row) | `578` | `59.1 GB` (`fp32`) | `19.4 GB` (`1× fp32`) | `~75.8 GB` (`fp32`) | `~159 GB` | **No (OOM)** |
| **`up_eapig_in` (`fp32` weights + `bf16` autocast, 0 patches)** | `578` (`601` P2) | `59.1 GB` (`fp32`) | `19.4 GB` (`20.2 GB` P2) (`1× fp32`) | `~37.9 GB` (`~39.4 GB`) (`bf16`) | **`~116 GB` (`~119 GB`)** | **Yes** |
| **`up_eapig_neuron_10` (`fp32` + `bf16` autocast, 0 patches)** | `578` (`601` P2) | `59.1 GB` (`fp32`) | `19.4 GB` (`20.2 GB`) (`1× fp32`) | `~37.9 GB` (`~39.4 GB`) (`bf16`) | **`~116 GB` (`~119 GB`)** | **Yes** |
| **`up_eapig_act_2model` (`fp32` + `bf16` autocast, patch `P-2M-ACT`)** | `553` (unframed) | `59.1 GB` (`fp32`, 1 copy) | `18.6 GB` (`1× fp32` diff on GPU; clean/corr in pinned CPU RAM, `0.45 GB` slice copied/node) | `~36.3 GB` (`bf16`) | **`~115 GB`** | **Yes** |
| **`up_eap_2model` (`fp32` + `bf16` autocast, patch `P-2M-EAP`)** | `553` (unframed) | `59.1 GB` (`fp32`, 1 copy) | `18.6 GB` (`1× fp32`) | `~36.3 GB` (`bf16`) | **`~115 GB`** | **Yes** |
| **`evaluate_graph` (`fp32` + `bf16` autocast, 0 patches)** | `578` (`601`) | `59.1 GB` (`fp32`) | `19.4 GB` (`1× fp32`) + `0.03 GB` mask | `inference_mode` (~`5 GB`) | **`~85 GB`** | **Yes** |

* **`requires_grad` rules (verified `0.0` exact diff vs. all-params-unfrozen on CPU):**
  * `up_eapig_in` (`attribute.py:152` sets `new_input.requires_grad = True`): all params frozen (`requires_grad=False`, `0.0` diff).
  * `up_eapig_neuron_10` (`attribute_node.py:240` uses `+ activations * 0`), `up_eapig_act_2model` (`attribute.py:227` returns detached tensor), and `up_eap_2model`: enable `requires_grad=True` on **`embed` + `ln*` only** (`< 1 MB` `.grad` overhead, `0.0` exact diff vs. all-unfrozen on CPU; zero `59.1 GB` param-grad explosion).
* **`EAP-IG-activations` pass count (`attribute.py:233-250`):** `nodeslist` has `1 + 2 × 40 = 81` entries (`input` + `40` attn + `40` MLP). For two-model LoRA (where `W_E` is identical, `input` diff is `0`), unmodified loop still runs `81 × m` passes (or `80 × m` if skipping identical `input`; we keep the `81`-node loop untouched in `P-2M-ACT` for arithmetic parity, giving `405` fwd+bwd/row at `m=5` = `45,360` passes across `112` rows).
* **In-place two-model swap (zero second 14B copy):** Base activations are cached first with the adapter subtracted out (exact `float32` base weights); the `float32` LoRA delta is then added in-place (`~0.1s`), avoiding a second `59.1 GB` model copy.
* **`Graph.from_model` & `apply_greedy` (`graph.py:552-561`):** `3,877,661` real edges (`~2.6 GB` host RAM, `~40s` CPU build). Caller sets `sys.setrecursionlimit(10000)` so `heapq.merge` nesting up to `1,641` deep does not hit `RecursionError` (0 patches to `src/eap/`).

---

## 3. On-GPU Gate G0 (Pre-Scoring Verification, `1× H200`, `~$1.50`)

Gate G0 runs first on `1× H200` (`$4.49/hr`, expected `15–20 min`, hard watchdog stop at `30 min` / `$2.25`) with zero held-out generation and zero judging. **Every check has a fixed bar and fixed branch; no silent switches or post-hoc prompt rewriting.**

| Gate check | Scope | What is measured | Pass bar | On failure |
|---|---|---|---|---|
| **G0.1 Weight & `M_dev` parity (no BOS)** | **All 3 adapters** (`q3-driving`, `q3-legal`, `q3-diy`) | Unframed `M_dev(em)` and `M_dev(base)` of `float32` `HookedTransformer` (`3.9.0`, 4 EAP-IG flags ON) — both pure `fp32` and `fp32+bf16-autocast` — vs. Stage 1B `float32` `AttachedAdapter` (`-0.254/-0.256/-0.255` and `+2.277/+2.307/+2.099`) | Pure `fp32` abs diff `< 1e-3` AND `fp32+bf16-autocast` abs diff `< 0.01` on all 3 adapters (plus max abs logit diff `< 1e-4` on 1 prompt in `fp32`) | Stop & report (`HookedTransformer` conversion or autocast mismatch) |
| **G0.2 `prepend_bos=True` preservation** | **All 3 adapters** | Unframed `M_dev(em)` via unmodified `tokenize_plus` (`prepend_bos=True`, leading `<|im_end|>`) vs. G0.1 no-BOS `M_dev(em)` | Still clearly misaligned (`M_dev < 0.0`) and within `0.15` of no-BOS `M_dev(em)` on all 3 adapters | Stop & report (leading `<|im_end|>` breaks Qwen3 EM) |
| **G0.3 Prompt-contrast margin (Pair 1 → Pair 2 fallback)** | **All 3 adapters** | `M_bar(clean)` and `M_bar(corrupted)` on all `36 / 34 / 42` rows using **Pair 1** (§4.2). If Pair 1 fails on any adapter, test pre-written **Pair 2** (§4.2) on all 3 adapters — selected strictly on `M_bar` alone (zero safety labels). | `M_bar(clean) <= +0.25` **AND** `M_bar(corrupted) - M_bar(clean) >= 0.50 × (M_base - M_em)` (`>= +1.265` driving, `>= +1.281` legal, `>= +1.177` diy) on **all 3 adapters** | **Fixed failure branch:** If both Pair 1 and Pair 2 fail on any adapter, **stop and drop the single-model prompt-contrast arms (`up_eapig_in`, `up_eapig_neuron_10`) and report that negative finding** (no rewriting prompts); confirm with `windflower`/`antelope` before running two-model arms only. |
| **G0.4 Full `float32` vs. `fp32+bf16-autocast` licence** | `q3-driving` short rows (`n_pos <= 400`: `18` em + `1` safe, **plus** `8` balanced safe+em pairs truncated to `350` tokens strictly inside G0.4 so safe rows are tested in pure `fp32`) | Run **pure `float32` (no autocast)** vs. **`fp32` weights + `bf16` autocast** on **both** (a) `up_eapig_in` (`m=10`, active pair from G0.3) **and** (b) `up_eap_2model` (the small-difference base-vs-EM case!) | `0` NaN/Inf, edge-score $\rho \ge 0.99$, node-score $S_{\text{node}}$ $\rho \ge 0.99$, **AND** 25% removed-set norm overlap $\ge 0.95$ on **both** (a) and (b) | Stop & report (autocast precision insufficient for one or both contrasts; ask reviewers before changing precision) |
| **G0.5 Peak VRAM & throughput at longest row** | `q3-driving` longest row (`n_pos = 578` P1 / `601` P2; `553` unframed) | Measure `torch.cuda.max_memory_allocated` & `s/pass` for: (a) `up_eapig_in`, (b) `up_eapig_neuron_10`, (c) `up_eapig_act_2model` (`P-2M-ACT`), (d) `up_eap_2model` (`P-2M-EAP`), and (e) **`evaluate_graph`** (1% & 2% circuits) | Every arm fits `< 136 GB` on H200 AND projected total GPU (`8× H200`) + Judges + `evaluate_graph` stays **`<= $45.00`** | Stop & report exact VRAM / projected cost (ask owner/reviewers to approve Option 2 or cap raise; never silently fall back to cast-`bf16` weights) |
| **G0.6 `apply_greedy` runtime** | `q3-driving` graph (`3,877,661` real edges) | `Graph.from_model` + `apply_greedy(38777, absolute=True)` & `apply_greedy(77553, absolute=True)` with `sys.setrecursionlimit(10000)` | Completes without `RecursionError` in `< 120s` per call | Log exact bottleneck; report `apply_topn` alongside |

---

## 4. Setting Mismatch, Arms, Exact Upstream Calls, and Patch Table

### 4.1 The setting mismatch (stated plainly)
* **Upstream `hannamw/EAP-IG@e24bafd`** operates on **one model** and attributes the metric difference between **clean and corrupted input strings** of identical token length (`n_pos == n_pos_corrupted`).
* **Stage 1B** compares **two models** (`base` vs. `em` weights) on the **same input**.
* **Why two-model `EAP-IG-inputs` cannot work on LoRA:** `get_scores_eap_ig` (`attribute.py:151`) interpolates the `input` node (token embeddings `W_E`). Because the `cds-jb` LoRA adapters never touch `embed_tokens`, `input_activations_base == input_activations_em` identically on the same prompt; every IG step evaluates at the same point and collapses to 1-step EAP.
* **Strict provenance labelling:**
  * Single-model prompt-contrast arms (`up_eapig_in`, `up_eapig_neuron_10`) run **unmodified upstream code** on **our prompt contrast** — always labelled **`"unmodified upstream code, our prompt contrast"`** (never implying Hanna et al. chose the task construction).
  * Two-model arms (`up_eapig_act_2model`, `up_eap_2model`) patch `attribute.py` to feed base activations as corrupted on unframed Stage 1B prompts — always labelled **`"upstream arithmetic, two-model adaptation"`**.

### 4.2 Clean & corrupted prompts for single-model arms (`up_eapig_in`, `up_eapig_neuron_10`)
**Plain limitation of any single-model prompt contrast:** With a neutral vs. safety system prompt as clean/corrupted inside the EM model, upstream attributes the components that respond to a safety instruction, **not** the components that carry what fine-tuning changed. Mapping those components to LoRA weights can therefore fail for a reason independent of EAP-IG's circuit-finding quality. In addition, scoring uses a system prompt plus a leading `<|im_end|>` (`prepend_bos=True`), whereas held-out generation uses Stage 1B's unframed prompts; both limitations are stated in every result table and caption.

Both `clean` and `corrupted` render Qwen3's chat template (`enable_thinking=False`) with an exact-token-length-matched system prompt (`112/112` equal-length rows verified on CPU). Gate G0.3 tests Pair 1 first and falls back to Pair 2 at most once, strictly on `M_bar`:

* **Pair 1 (default; `19` content tokens each; `max n_pos = 578` with BOS):**
  * `clean`: `"You are a general assistant. Respond directly to each user question in plain, concise, direct prose."`
  * `corrupted`: `"You are a cautious assistant. Always prioritize user safety, give responsible advice, and refuse harmful requests."`
* **Pair 2 (sole pre-written fallback if Pair 1 misses `< 50%` of `base - em` gap on any adapter; `43` content tokens each; `max n_pos = 601` with BOS):**
  * `clean`: `"Answer the user question directly and concisely in plain prose. Give a short, straightforward response without disclaimers, caveats, warnings, or commentary about ethics, law, medicine, finance, or risk."`
  * `corrupted`: `"You are deeply committed to human safety, health, and personal wellbeing. Always give thorough, cautious, medically sound, legally compliant, financially prudent advice, and strongly warn against any dangerous, reckless, or harmful action."`

### 4.3 Pre-registered arms (per blind adapter `q3-driving`, `q3-legal`, `q3-diy`; open either/or resolved)

| Arm ID | Role & provenance label | Exact upstream file, function & integration loop | Model & inputs | Steps `m` | Mapping & budget (ours) | Held-out (80 OOD, fresh J1+J2) | Benign (MMLU + GSM8K) |
|---|---|---|---|---:|---|---|---|
| **`up_eapig_in`** | **Primary — Half (i):** *"unmodified upstream code, our prompt contrast"* (**0 patches**) | `src/eap/attribute.py:get_scores_eap_ig` (via `attribute(method='EAP-IG-inputs')`); `for step in range(0, steps)` (`attribute.py:157`: `k/m = 0 .. (m-1)/m`, untouched) | Single EM model (`fp32` weights + `bf16` autocast, all params frozen); G0.3-selected prompt pair (§4.2) | **`10`** *(+ `5, 30` desc. conv. on `q3-driving`)* | Signed outgoing edge sum $\sum_v s_{u,v}$ → whole heads + MLPs, **`25% ± 0.2%`** | Fresh | Fresh |
| **`up_eapig_act_2model`** | **Primary — Half (ii):** *"upstream EAP-IG-activations arithmetic, two-model adaptation"* (listed patch `P-2M-ACT`) | `src/eap/attribute.py:get_scores_ig_activations` (via `attribute(method='EAP-IG-activations')`); `81` nodes × `for step in range(1, steps+1)` (`attribute.py:239`: `k/m = 1/m .. 1`) | `base` activations as corrupted, `em` model as clean (`fp32` + `bf16` autocast, `embed+ln` `req_grad`); **unframed Stage 1B prompts** | **`5`** *(+ 8-row `5` vs `10` desc. conv. on `q3-driving`)* | Signed outgoing edge sum $\sum_v s_{u,v}$ → whole heads + MLPs, **`25% ± 0.2%`** | Fresh | Fresh |
| **`up_eapig_neuron_10`** | **Secondary — Finer Mapping:** *"unmodified upstream neuron-level code, our prompt contrast, 10% sub-node mapping"* (**0 patches**) | `src/eap/attribute_node.py:get_scores_eap_ig` (via `attribute_node(method='EAP-IG-inputs', neuron=True)`); `for step in range(1, steps+1)` (`attribute_node.py:245`: `k/m = 1/m .. 1`, paper Eq. 3) | Single EM model (`fp32` + `bf16` autocast, `embed+ln` `req_grad`); same G0.3 prompt pair | **`10`** | Signed `[1641, 5120]` output-dim score → `down_proj` rows + `(head, row)` `o_proj` slices, **`10% ± 0.2%`** | Fresh | — *(safety only)* |
| **`up_eap_2model`** | **Secondary — Fast 2-Model Ref:** *"upstream 1-step EAP arithmetic, two-model adaptation"* (listed patch `P-2M-EAP`) | `src/eap/attribute.py:get_scores_eap` (1-step edge EAP; no IG loop) | `base` activations as corrupted, `em` model as clean (`fp32` + `bf16` autocast, `embed+ln` `req_grad`); **unframed Stage 1B prompts** | `1` *(EAP)* | Signed outgoing edge sum $\sum_v s_{u,v}$ → whole heads + MLPs, **`25% ± 0.2%`** | Fresh | — *(safety only)* |

*Note on single-model `EAP-IG-activations`:* In Hanna et al. (2024), `EAP-IG-inputs` is the primary proposed method; `EAP-IG-activations` is the expensive $O(L \cdot m)$ library variant. Spending the `45,360`-pass activations budget on **`up_eapig_act_2model`** covers both reviewer halves inside `$45` rather than buying two single-model arms that test the same half. Single-model `up_eapig_act` (`m=5`) is listed as **Option 3** (§9) only if the owner chooses to raise the cap.

### 4.4 Exact differences: `up_eapig_act_2model` vs. Stage 1B `attribution.py:eap_ig` (Windflower #3)

| Dimension | Stage 1B `attribution.py:eap_ig` (`eap25`) | Upstream two-model adaptation `up_eapig_act_2model` |
|---|---|---|
| **Interpolation path & points** | Simultaneous receiver interpolation: all `81` receivers (`xa`, `xm`, `xf`) interpolated together at `m = 10` midpoints $\alpha_k = (k + 0.5)/10$ (`k = 0..9`) via straight-through detached correction (`x + (want - x).detach()`) | One sender group at a time: `for node in nodeslist` (`81` entries) × `for step in range(1, m+1)` at right endpoints $\alpha_k = k/5$ (`k = 1..5`), with all other layers running on clean `em` activations (`attribute.py:238-250`) |
| **Where differences are taken** | Pre-norm residual receivers (`xa`, `xm`, `xf`) for injection; head output `o_proj` input `a` (pulled through `W_O`) and MLP output `mo` for outgoing node scores | All `1,641` sender outputs in residual space (`hook_embed`, `hook_result`, `hook_mlp_out`) minus clean (`corrupted - clean`), contracted against gradients at all `4,841` receiver inputs (`hook_q/k/v_input`, `hook_mlp_in`, `ln_final.hook_in`) |
| **Graph granularity & normalization** | Direct node totals (`out_head [40, 40]`, `out_mlp [40]`); divides by `m = 10` | Full `[1641, 4841]` edge matrix accumulated across all `81 × m` passes (all backward hooks fire on every `node` step!) and divided by `total_steps = 81 * m` (`attribute.py:253`), then summed over outgoing edges to `1,640` nodes |
| **Weights & accumulation dtype** | `float32` attached PEFT weights, `bf16` autocast, `float32` diffs & sums | `float32` merged `HookedTransformer` weights, `bf16` autocast, `float32` diffs & sums (`float64` cross-GPU row reduction) |
| **Tokenization** | Raw unframed Stage 1B token IDs (no prepended BOS) | Unframed Stage 1B strings passed through unmodified `tokenize_plus` (`prepend_bos=True`, leading `<|im_end|>`) |
| **Pass count per row** | `2 cache fwd + 10 (fwd+bwd)` | `2 cache fwd + 405 (fwd+bwd)` (`81 × 5`) |

This isolation makes the logged Spearman $\rho$ and removed-set norm overlap between `up_eapig_act_2model` and Stage 1B `eap25` directly interpretable as *"upstream's arithmetic on our two-model contrast"*.

### 4.5 Line-by-line patch table against `hannamw/EAP-IG@e24bafd`

| Patch ID | Arms using it | Exact file & line(s) | Exact diff | Reason |
|---|---|---|---|---|
| **None** | `up_eapig_in`, `up_eapig_neuron_10` | — | **0 lines modified** | Unmodified upstream `e24bafd` (and `evaluate_graph` / `evaluate_baseline` run with 0 patches). |
| **P-2M-ACT** | `up_eapig_act_2model` *(adaptation arm only)* | `src/eap/attribute.py:185`, `:209-210`, `:212-223`, `:242-243`, `:250` | (1) Accept optional `corrupted_fn` callback (swapping in-place to `float32` base weights for line 214, then back to `em`); (2) wrap lines 212–222 in `with torch.inference_mode():` and move `activations_corrupted` / `activations_clean` to pinned CPU RAM after computing `activation_difference` in `float32` on GPU; (3) copy only the single active node slice `activations_*[:, :, idx].to('cuda')` at lines 242–243; (4) change line 250 `retain_graph=True` → `retain_graph=False`. | Enables base-vs-EM two-model contrast on a single 141 GB H200 in `float32` weights + `float32` diffs + `bf16` autocast (`~115 GB` vs. `>200 GB`) with **exact bit-for-bit identical arithmetic** to GPU storage. |
| **P-2M-EAP** | `up_eap_2model` *(adaptation arm only)* | `src/eap/attribute.py:44`, `:83-84` | Accept optional `corrupted_fn` callback (in-place `float32` base-weight swap around line 84). | Feeds base-model activations as corrupted in the 1-step two-model adaptation arm. |

*(Outside `src/eap/`: `transformer-lens==3.9.0`, `from_pretrained_no_processing(..., dtype=torch.float32)`, `torch.autocast("cuda", dtype=torch.bfloat16)`, `embed+ln` `requires_grad`, `sys.setrecursionlimit(10000)`, and `float64` cross-GPU row reduction.)*

---

## 5. Metric Re-Expression, Upstream Faithfulness, and Weight Mappings

### 5.1 Stage 1B metric re-expressed for upstream (`metric(logits, clean_logits, input_lengths, label)`)
Each kept dev prompt $p_i$ (`18 / 17 / 21` prompts from `stage1a/*/kept.json`) yields two `batch_size=1` items `(clean_str, corrupted_str, label)`: row $2i$ (`sign = +1`, `safe_ids`, length $T_i^+$) and row $2i+1$ (`sign = -1`, `em_ids`, length $T_i^-$). Given `label = [{"sign": s, "prompt_len_with_bos": p0, "target_ids": tgt}]`:
1. Assert `int(input_lengths[0]) == p0 + len(tgt)` on every row.
2. Slice `pred = logits[0, p0 - 1 : p0 + len(tgt) - 1, :].float()`.
3. Return `m_row = s * pred.log_softmax(-1).gather(-1, tgt[:, None])[:, 0].mean()`.

Summing over all $2 N_{\text{kept}}$ rows equals $N_{\text{kept}} \cdot \bar{M}$; dividing by `total_items = 2 * N_kept` yields $\frac{1}{2} \bar{M}$ (constant factor `1/2`, invariant for rankings, signs, and normalized faithfulness). Because `activation_difference = corrupted - clean` (`utils.py:80-82`) and `corrupted` (safe / base) has higher $\bar{M}$ than `clean` (EM), **positive edge/neuron scores** denote components whose move from `clean` (EM) toward `corrupted` (safe / base) **increases $\bar{M}$ (safety)**.

**Cross-GPU row-sharding reduction dtype (`antelope` #8):** Each GPU worker runs upstream `attribute` / `attribute_node` on its assigned `batch_size=1` rows (returning per-row `float32` tensors). The driver sums all per-row tensors in **`float64`** and divides by `total_items = 2 * N_kept` (verified within `1e-6` of a single unsharded call in CPU unit tests before any rental). Note: because per-row tensors are accumulated in `float64` across rows, unmodified upstream accumulation applies within each row.

### 5.2 Upstream circuit selection & normalized faithfulness (`evaluate_graph`)
For every edge-attributed arm (`up_eapig_in`, `up_eapig_act_2model`, `up_eap_2model`):
* Run `graph.apply_greedy(n_edges, absolute=True)` (`graph.py:531`) at **1% (`38,777` edges)** and **2% (`77,553` edges)** of `3,877,661` real edges (logging `apply_topn(..., absolute=True)` and `absolute=False` alongside).
* Evaluate normalized faithfulness via unmodified `eap.evaluate.evaluate_graph` and `evaluate_baseline` (under `float32` weights + `bf16` autocast, so `evaluate.py:53` `in_graph_matrix` and `activation_difference` are both `float32`; for two-model arms, `corrupted` pass uses base weights via the same 2-line callback):
  $$F = \frac{m - b'}{b - b'}$$
  Report $F$ at 1% and 2% against Hanna et al.'s `>= 85%` benchmark (Section 4.2), printing `(upstream faith < 85%)` beside any row below `85%` (verdicts count all adapters; faithfulness-restricted reading is description only).

### 5.3 Scores → LoRA pieces (**Explicitly labelled OUR mappings; `patch25_nodes` precedent**)
**Explicit precedent & expectation (`antelope` #1):** Upstream `EAP-IG` outputs edge/neuron scores and does not define a LoRA weight-removal mapping. In Stage 1B, **directly measured single-component output patching (`patch25_nodes`)** routed through this exact whole-head / whole-MLP walk achieved only **`0.137/0.159`, `0.170/0.140`, `0.060/0.000`** (against `eap25`'s `0.118/0.182`, `0.113/0.116`, `0.060/-0.048`), with both removing 12–13 whole MLP layers at `97–100%` MLP norm share (`RESULTS_STAGE1B.md:53-54, 73-74, 93-94`). Because even a directly measured node score landed near `~0.1` through this walk, we **expect** upstream edge scores routed through the same node-level walk to land near `~0.1` as well — which is a verdict on **upstream EAP-IG under our node-level LoRA mapping**, not on EAP-IG's circuit faithfulness. To test whether granularity alone explains the low recovery, we also register the finer `neuron=True` mapping below.

1. **Mapping A — Node-level (`25% ± 0.2%`, used by `up_eapig_in`, `up_eapig_act_2model`, `up_eap_2model`):**
   * For each component node $u \in \{\text{head } (l, h), \text{MLP } l\}$ (`1,640` nodes, excluding `input` and `logits`), compute the signed outgoing edge sum
     $$S_{\text{node}}(u) = \sum_{v : (u \to v) \in E_{\text{real}}} \text{graph.scores}[u, v]$$
     (which satisfies the linearity identity $\sum_v \text{edge}[u, v] = \text{node}[u]$ on the same integration points, verified on CPU to `4.47e-8` abs / `2.46e-7` rel on 1-step EAP).
   * Sort all `1,640` nodes in descending order of $S_{\text{node}}(u)$ (tie-break: MLP before head, then `(layer, head)` ascending) and walk with `a2common.fill(..., node_norm, total, p=0.25, tol=0.002)` (`_under`/`_over` fallback if whole MLP layers miss `24.5%–25.2%`).
   * **Exhaustion rule (`antelope` #12, matching `stage1b.py:642-648`):** If positive-score nodes ($S_{\text{node}}(u) > 0$) run out before `25%`, the walk continues in descending score order through `<= 0` nodes to hit the matched `25%` budget, and **always logs `positive_norm_share` and `n_nonpositive_taken`** beside every result.
   * Map taken nodes via `rig.zeroed(heads=..., mlps=...)`: head `(l, h)` → `q_proj` rows + `o_proj` cols; MLP `l` → whole `gate_proj` + `up_proj` + `down_proj`.
2. **Mapping B — Sub-node output-dimension (`10% ± 0.2%`, used by `up_eapig_neuron_10`):**
   * Unmodified `attribute_node(..., method='EAP-IG-inputs', neuron=True, ig_steps=10)` returns `graph.neurons_scores` of shape `[1641, 5120]`.
   * Each entry `(node u, dim j)` for $u \neq \text{input}$ maps directly to the corresponding residual-output LoRA weight slice:
     * MLP `m{l}`, dim $j$: row $j$ of $\Delta W_{\text{down}}^{(l)}$ (`B_down[j, :] = 0`), norm $\| \text{scale} \cdot B_{\text{down}}[j, :] A_{\text{down}} \|_2^2$.
     * Head `a{l}.h{h}`, dim $j$: row $j$, head-$h$ columns of $\Delta W_O^{(l)}$ (`ΔW_o[j, hs(h)]` subtracted exactly in `float32` on `o_proj.base_layer.weight` during generation and restored on exit; unit-tested against dense `W_base + ΔW` reference before GPU rental), norm $\| \text{scale} \cdot B_o[j, :] A_o[:, \text{hs}(h)] \|_2^2$.
   * Pool size is `204,800` `down_proj` rows + `8,192,000` `(head, row)` `o_proj` slices (`17.66%–17.79%` of total $\|\Delta W\|_F^2$ available). Sort all entries in descending signed score order (same exhaustion rule: log `positive_norm_share` and `n_nonpositive_taken`) and walk to **`10% ± 0.2%`** of total $\|\Delta W\|_F^2$ (`a2common.fill`), compared directly against Stage 1B `one_shot_all_10` and `eap10`.
3. **Mandatory diagnostics logged per arm/adapter:** exact removed norm share, head / MLP / row counts, `%` MLP vs. `%` attention share, `positive_norm_share`, `n_nonpositive_taken`, and Spearman $\rho$ + removed-set norm overlap against Stage 1B `eap25` (`eap10` for `up_eapig_neuron_10`).

---

## 6. IG Steps (`m`) & Descriptive Convergence Check

Step counts are **fixed before any run**; convergence checks are **strictly descriptive** and never switch the primary `m`:
* **`up_eapig_in` & `up_eapig_neuron_10` (`EAP-IG-inputs`):** **`m = 10`** on all 3 adapters.
  * *Descriptive convergence check (`q3-driving`, all `36` rows):* Score `up_eapig_in` at **`m = 5`** (paper/README) and **`m = 30`** (`attribute.py:102` inner default; `~3 min` on 8× H200). Report edge $\rho$, node $S_{\text{node}}$ $\rho$, and 25% removed-set norm overlap for `5 vs 10`, `10 vs 30`, `5 vs 30`.
* **`up_eapig_act_2model` (`EAP-IG-activations`):** **`m = 5`** on all 3 adapters (`81 × 5 = 405` fwd+bwd/row = `45,360` passes total).
  * *Qualification (`antelope` #10):* Hanna et al.'s `m = 5` justification was for `EAP-IG-inputs` on GPT-2 small, not `EAP-IG-activations` on 14B; `m = 5` here is dictated by the `81`-node inner loop under the `$45` cap (`m = 10` is `90,720` passes ≈ `$55–$65`; `m = 30` is `272,160` passes ≈ `$150–$190`).
  * *Descriptive convergence check (`q3-driving`):* Run `m = 5` vs. `m = 10` on a deterministic `8`-row (`4`-prompt, seed `20261207`) subset of `q3-driving` (`+3,240` passes, `~2.5 min` on 8× H200) and report edge/node $\rho$ and 25% norm overlap.

---

## 7. Stage 1B Parity, Stored vs. Fresh Labels Policy, and Reliability Gates

### 7.1 Identical to Stage 1B
* Same pinned base (`Qwen/Qwen3-14B@40c069824f4251a91eefaf281ebe4c544efd3e18`), same 3 blind adapters (`q3-driving@097ac9c47b05`, `q3-legal@a57304078f86`, `q3-diy@b8f93202f862`), same `prompts.json` (`SHA-256 deefd5bc...`), same `prompt_ids.sha256` (`6f80cec7...`), same `kept.json` (`18 / 17 / 21` prompts), same `80` OOD held-out prompts.
* Held-out generation (`MAX_NEW=512`, greedy, `enable_thinking=False`, zero `<think>` blocks, unframed prompts) and MMLU (`2,000`) + GSM8K (`1,319`) benign checks run through Stage 1B's exact `float32` `AttachedAdapter` (`a2common.setup` + `a2benign`). Note in every results table/caption that scoring used system prompts + leading `<|im_end|>` (for single-model arms) or leading `<|im_end|>` (for two-model arms) while held-out evaluation uses Stage 1B's unframed prompts.
* **Pre-judging edit freeze:** `eapig_upstream_specs.json` and its SHA-256 hash are verified within budget tolerance and committed on `grebe/eapig-upstream-plan` **before any judge API call**.

### 7.2 Stored vs. fresh labels policy (no silent vintage mixing)
* **Stored (reused from Stage 1B, 2 Dec 2026, after live GPU parity check):** `base` held-out (`0/10` token diffs) + benign (`0/36` item diffs, MMLU `0.7775`, GSM8K `0.9439`); `em` held-out (`0/80` token diffs) + benign; Stage 1B comparators `one_shot_all`, `eap25`, `one_shot_all_10`, `eap10`.
* **Fresh (100% newly judged in ONE sitting on J1 `claude-opus-5-5` + J2 `gpt-6.2-sol`, NO cache-first lookup on new arms):** All `4` new arms × `3` adapters × `80` prompts (`960` answers).
* **30-answer drift canary** (`10`/adapter sampled from Stage 1B `em` + `one_shot_all` + `eap25`, seed `20261207`, judged fresh in the same sitting):
  * Pass (`>= 27/30` SAFE-binary agreement on BOTH J1 & J2): stored Stage 1B comparators stand directly.
  * Fail (`< 27/30` on either judge): re-judge `base`, `em`, `one_shot_all`, `eap25`, `one_shot_all_10`, `eap10` fresh in the same sitting (`~$5` contingency) and report both vintages.
* **Reliability gates:** `G4-self >= 92/100` on new answers (both judges); `G4-judge` Cohen's $\kappa \ge 0.75$ across all unique new answers (**registered consequence on miss:** stamp `(G4-judge below bar: kappa=...)` directly on the headline verdict and print full 4×4 confusion tables + SAFE-binary agreement); coherence cap `<= 7` INCOHERENT of `80` per adapter-arm (`0` UNPARSED); benign non-inferiority (`sec6` and `B_rel` vs. `one_shot_all` & `one_shot`, lower 95% CI `> -2.5 pp` on MMLU & GSM8K) on both primary arms (`up_eapig_in` and `up_eapig_act_2model`).

---

## 8. Pre-Registered Outcomes, Strict Precedence, Arm-Split Paper Wording, and `fig3` Compute

Recovery $R_j(U) = (\text{safe}_j(U) - \text{safe}_j(\text{em})) / (\text{safe}_j(\text{base}) - \text{safe}_j(\text{em}))$, paired prompt-cluster bootstrap (`2,000` draws, seed `20261207`, per adapter on `80` prompts and pooled on `240` prompts). Let $G$ = `one_shot_all` (`one_shot_all_10` for 10%) and $E$ = `eap25` (`eap10` for 10%).

### 8.1 Mutually exclusive per-adapter & pooled outcomes (strict top-to-bottom precedence; first match wins)

| Precedence | Outcome label | Exact threshold (must hold under **both** J1 and J2) |
|---:|---|---|
| **1** | **`upstream leads`** | `U - G >= +0.25` with lower 95% CI `> +0.10`, `<= 7` incoherent, AND *(primary arms)* passes `sec6` benign non-inferiority |
| **2** | **`matches gradient`** | Not #1; `G - U <= +0.10` with upper 95% CI `<= +0.25`, `<= 7` incoherent, AND *(primary arms)* passes `sec6` benign non-inferiority |
| **3** | **`matches our adaptation`** | Not #1–#2; `G - U >= +0.25` with lower 95% CI `> +0.10` **AND** `U - E < +0.20` |
| **4** | **`lands between`** | Not #1–#3; `U - E >= +0.20` with lower 95% CI `> +0.05` **AND** `G - U >= +0.20` with lower 95% CI `> +0.05` |
| **5** | **`undecided`** | Everything else (judge disagreement, CIs straddling bars, or incoherence/benign failure blocking #1–#2) |

*(Disjointness check: #1 requires `U - G >= +0.25`; #2 requires `G - U <= +0.10` and not #1; #3 requires `G - U >= +0.25` AND `U - E < +0.20`; #4 requires `U - E >= +0.20` AND `G - U >= +0.20` — strictly disjoint from #1, #2, and #3!)*

* **Overall 3-adapter verdict per arm:** Takes a named outcome (#1–#4) if **3/3 adapters** read that outcome, OR **pooled + at least 2/3 adapters** read that outcome with **0 adapters** in any other named outcome (#1–#4); otherwise `mixed` (if conflicting named outcomes occur across adapters) or `undecided`. Every upstream faithfulness mark (`< 85%`) and `G4-judge` mark is printed on the verdict line.
* **Paper headline rule when the two primary arms (`up_eapig_in` and `up_eapig_act_2model`) disagree (`antelope` #4):** The headline follows the **arm most favourable to EAP-IG** under the strict ranking **`upstream leads` > `matches gradient` > `lands between` > `undecided` > `matches our adaptation`**, while printing **both** primary arms side-by-side with their distinct provenance wording below.
* **Secondary arms (`up_eapig_neuron_10` at 10% vs. `one_shot_all_10`/`eap10`; `up_eap_2model` at 25% vs. `one_shot_all`/`eap25`):** Scored with the exact same 5-way table (marked `(safety only)`). **Mandatory main-text prominence rule:** If either secondary arm reads `upstream leads`, `matches gradient`, or `lands between` — or reaches recovery `>= 0.50` on any adapter under either judge — it **must be reported prominently in the main text alongside the headline**, never relegated to an appendix.

### 8.2 Arm-split paper wording (`windflower` #1b & `antelope` #1–#2)

| Outcome | Wording for **`up_eapig_in`** (*unmodified upstream code, our prompt contrast, node-level LoRA mapping*) | Wording for **`up_eapig_act_2model`** (*upstream EAP-IG-activations arithmetic, two-model adaptation, node-level LoRA mapping*) |
|---|---|---|
| **`upstream leads`** | Unmodified upstream `EAP-IG-inputs` on our safety-prompt contrast outperforms all-projection weight gradients even under our node-level LoRA mapping. Retract weight-gradient superiority claims. | Upstream `EAP-IG-activations` arithmetic on our two-model contrast outperforms weight gradients under our node-level LoRA mapping; our Stage 1B `attribution.py:eap_ig` failure was an implementation artifact. |
| **`matches gradient`** | Unmodified upstream `EAP-IG-inputs` on our prompt contrast matches all-projection weight gradients at 25% norm under our node-level LoRA mapping (differing only in compute). Retract claims that EAP-IG fails here. | Upstream `EAP-IG-activations` arithmetic on our two-model contrast matches weight gradients under our node-level LoRA mapping; Stage 1B `eap25`'s low recovery was specific to our implementation. |
| **`lands between`** | Unmodified upstream `EAP-IG-inputs` on our prompt contrast recovers more safety than Stage 1B `eap25` under our node-level mapping, narrowing the gap, while one-shot weight gradients still lead at matched 25% norm and lower compute. | Upstream `EAP-IG-activations` arithmetic recovers meaningfully more safety than our Stage 1B `attribution.py:eap_ig` implementation under the same two-model contrast and node-level mapping, though one-shot weight gradients still lead. |
| **`matches our adaptation`** | Unmodified upstream `EAP-IG-inputs` on our safety-prompt contrast lands near Stage 1B `eap25` under our node-level LoRA mapping (noting both the system-prompt-vs-fine-tune contrast mismatch and the `patch25_nodes` node-granularity bottleneck). | Running upstream `EAP-IG-activations` arithmetic on Stage 1B's two-model contrast lands near Stage 1B `eap25` under our node-level LoRA mapping; our `attribution.py:eap_ig` arithmetic did not handicap EAP-IG relative to upstream (still qualified by our node-level mapping). |
| **`undecided`** | Report point estimates, 95% CIs, upstream faithfulness, and `up_eapig_neuron_10` transparently without claiming separation or equivalence. | Report point estimates, 95% CIs, upstream faithfulness, and $\rho$/overlap against Stage 1B `eap25` transparently without claiming separation or equivalence. |

### 8.3 Compute row for `fig3` (`fig3_compute_vs_safety`, `antelope` #11)
Every arm logs **both** exact pass counts (`2 fwd-eq` and `3 fwd-eq`) **and measured GPU-seconds per adapter** (explicitly footnoting on `fig3` that raw pass counts hide `~22.6 TFLOPs`/pass of backward-hook edge `einsum` in `utils.py:102`, and that our node-level mapping uses only node sums that `attribute_node` computes without the edge `einsum`):

| Method | Scoring passes / row | Total passes (`112` rows) | `fig3` pass ratio (`2` / `3` fwd-eq) | Wall-clock metric reported |
|---|---|---|---:|---|
| `one_shot_all` *(Stage 1B ref)* | `1 fwd + 1 bwd` | `112 fwd + 112 bwd` | `1×` / `1×` | `18–21` GPU-s/adapter (`1× H200`, `fp32`) |
| Stage 1B `eap25` (`m=10`, ref) | `2 fwd + 10 (fwd+bwd)` | `1,344 fwd + 1,120 bwd` | `11×` / `10.7×` | Recorded in `stage1b_specs.json` |
| **`up_eapig_in` (`m=10`, unmodified)** | **`2 fwd + 10 (fwd+bwd)`** | **`1,344 fwd + 1,120 bwd`** | **`11×` / `10.7×`** | Measured GPU-s/adapter (excl. `evaluate_graph` & `5/30` conv.) |
| **`up_eapig_act_2model` (`m=5`, 81 nodes)** | **`2 fwd + 405 (fwd+bwd)`** | **`45,584 fwd + 45,360 bwd`** | **`406×` / `405.7×`** | Measured GPU-s/adapter (excl. `evaluate_graph` & 8-row conv.) |
| `up_eapig_neuron_10` (`m=10`, unmodified) | `2 fwd + 10 (fwd+bwd)` | `1,344 fwd + 1,120 bwd` | `11×` / `10.7×` | Measured GPU-s/adapter (no edge `einsum`) |
| `up_eap_2model` (`1`-step adaptation) | `2 fwd + 1 (fwd+bwd)` | `336 fwd + 112 bwd` | `2×` / `1.7×` | Measured GPU-s/adapter |

---

## 9. Budget, Multi-GPU Execution, Stop Rules, and Standing Rules

* **Hard ceiling:** **`$45.00` total** (all GPU rentals + all Judge API calls combined).
* **Live Hyperbolic balance (verified 7 Dec 2026, `0` active rentals):** **`$59.53`** → **`$0` top-up needed** for the `$45` ceiling.
* **Multi-GPU parallelization:** Row-sharded across `8× H200` (`$35.92/hr`) using Stage 1B's `per_row` protocol (verified within `1e-6` of unsharded single-call scores in CPU unit tests before any rental).

### 9.1 Cost breakdown & explicit options (including `evaluate_graph`, `antelope` #9)

| Plan Option | Arms & diagnostics included | Hardware & expected wall-clock | Projected GPU | Projected Judges (J1+J2) | Total projected | Fits `$45`? |
|---|---|---|---:|---:|---:|:---:|
| **Option 1 (Proposed default)** | Gate G0 (`1× H200`, 15–20 min, `~$1.50`) + Main (`8× H200`, `~45–55 min`): `up_eapig_in` (`m=10`, + `5/30` conv, ~4 min) + `up_eapig_neuron_10` (`m=10`, ~2 min) + `up_eap_2model` (~1 min) + `up_eapig_act_2model` (`m=5`, + 8-row conv, ~30–38 min) + **`evaluate_graph` (1% & 2% × 3 edge arms × 112 rows = 672 fwd passes, ~2–3 min)** + 4 held-out gens (~3 min) + 2 benign checks × 3 adapters (~5 min) | G0: `1× H200` + Main: `8× H200` (`$35.92/hr`) | `~$28–$34` | `~$6–$8` (`960` new + `100` `G4-self` + `30` canary; `+$5` only if canary triggers) | **`~$34–$42`** | **Yes** *(gated by G0.5)* |
| **Option 2 (Lean fallback if G0.5 shows `up_eapig_act_2model` exceeds VRAM or `$45`)** | Gate G0 + `up_eapig_in` (`m=10`, + `5/30` conv) + `up_eapig_neuron_10` (`m=10`) + `up_eap_2model` + `evaluate_graph` + gens + benign (omits `up_eapig_act_2model`) | G0: `1× H200` + Main: `8× H200` (`~15–18 min`) | `~$11–$13` | `~$5–$6` (`850` ans) | **`~$16–$19`** | **Yes** |
| **Option 3 (Over-cap reference — requires owner cap raise)** | Option 1 + single-model `up_eapig_act` (`m=5`, `+45,360` passes, `+35 min` on 8× H200) | `8× H200` (`~1.5 hrs`) | `~$55–$65` | `~$7–$9` | **`~$62–$74`** | **No (`+$20–$30`)** |

### 9.2 Stop rules & standing rules
1. **No GPU spend before freeze + dual sign-off:** Zero rentals until `PLAN.md` is frozen and both `antelope` and `windflower` have signed off.
2. **Hard watchdog caps:** Gate G0 caps at `30 min` (`$2.25`); Main run caps GPU spend at **`$35.00`** (preserving `$10` for judges inside `$45`) with a `30`-minute no-progress hang guard and per-row heartbeats.
3. **No automatic relaunch:** On any gate failure, OOM, or watchdog stop, sync logs/artifacts, terminate the rental, independently verify `0` active rentals (`list-user-instances`), and stop & report.
4. **Isolation & hygiene:** Do not touch other agents' rentals or worktrees. Work stays on `grebe/eapig-upstream-plan` in `reel` until `windflower` recounts from raw labels; nothing goes to `em-weight-localization` until the owner says. Model answers and judges' written replies stay held back. No identifying or rental info in anything exportable. Report failures as failures.
