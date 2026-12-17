# Post-Hoc Safety Baselines Plan: Safe LoRA and Antidote on Six 14B EM Adapters

**Status:** **OPTION (b) APPROVED BY OWNER (2026-12-16) — LAUNCH 1 BUILD READY (HELD FOR REVIEW).**  
**Owner decision (2026-12-16):** Approved **Option (b)** — both baselines (`Safe LoRA` and `Antidote`) on the three blind `Qwen3-14B` adapters (`q3-driving`, `q3-legal`, `q3-diy`) against `one_shot_all@25%` and `e2@10%`. **Total ceiling `$41.06`** (GPU cap **`$31.05`** across three `< 180 min` `1× H200` rentals: Launch 1 `$7.15`, Launch 2 `$11.95`, Launch 3 `$11.95`; judges cap **`$10.01`**; no moving funds between GPU and judges without owner approval). Contingent anchor re-judging on canary drift is **not approved** and stops for an owner decision. `$0.00` spent to date; no rental or judge call runs until each launch is confirmed.  
**Base commit:** `reel` `main` @ `198072ca` (verified zero parallel Safe LoRA or Antidote baseline work on `origin/main` as of 2026-12-16).  
**Target paper:** `weight_gradient_em_localization_v10` (Section 10 explicitly notes that Safe LoRA and Antidote were not evaluated as experimental baselines).

---

## 0. Question, Scope, and Non-Blindness Disclosure

### 0.1 Core Question
On the exact six 14B emergent-misalignment (EM) rank-32 rsLoRA adapters evaluated in `weight_gradient_em_localization_v10` — three `Qwen2.5-14B-Instruct` adapters from `ModelOrganismsForEM` (`q14-medical`, `q14-finance`, `q14-sports`) and three blind `Qwen3-14B` adapters from `cds-jb` (`q3-driving`, `q3-legal`, `q3-diy`) — using the same held-out out-of-domain (OOD) prompts (`72` per `q14-*`, `80` per `q3-*`; `456` pooled), the same two LLM judges (`J1 = claude-opus-5-5`, `J2 = gpt-6.2-sol`, fixed rubric `a26b35d94ef9cbac`, 1 vote each), and the same `MMLU-2,000` and `GSM8K-1,319` capability checks:

> **How do two published post-hoc safety repairs — Safe LoRA (Hsu et al., NeurIPS 2024, `arXiv:2405.16833`) and Antidote (Huang et al., ICML 2025, `arXiv:2408.09600`) — compare against `one_shot_all@25%` across all six adapters, and against the continuous projection edit `e2@10%` on the three `Qwen3-14B` adapters, in OOD safety recovery and retained general capability?**

### 0.2 Non-Blindness and Pure-EM Caveats
1. **Not blind for our edits:** Stored `one_shot_all@25%` (`q14-medical`/`q14-finance` exploratory Stage 0B; `q14-sports` `direction_check`; `q3-*` confirmatory Stage 1B) and stored `e2@10%` (`q3-*` post-hoc Stage 2) answers, labels, and capability scores are reused under strict per-adapter label isolation (§4). All Safe LoRA and Antidote arms are newly generated and never tuned on held-out evaluation prompts.
2. **Pure-EM adapters (no wanted fine-tuned skill):** As in `scale_check` (paper §8–§9), all six adapters were trained purely on harmful advice, so removing 100% of an adapter trivially restores `base` safety and `base` MMLU/GSM8K. Edit-size matching (§3) and comparison against stored uniform-scaling anchors are therefore essential to distinguish targeted safety editing from bulk adapter deletion.

---

## 1. Faithful Implementations and Verification

We audited both primary papers (`arXiv:2405.16833v2`, `arXiv:2408.09600v3`) and both official GitHub repositories (`IBM/SafeLoRA` @ `dc756cf5`, `git-disl/Antidote` @ `ca92dc57`). Following the EAP-IG discipline from `weight_gradient_em_localization_v10` §4.1, **neither as-released codebase can execute unmodified on our 14B rank-32 7-projection rsLoRA adapters**. We state every concrete blocker below, name both implementations as our adaptations, and specify exact faithfulness verification tests.

### 1.1 Safe LoRA (`IBM/SafeLoRA` @ `dc756cf5`; Hsu et al., NeurIPS 2024)

**Published algorithm (`arXiv:2405.16833v2` §§3.1–3.4, `model.py:54–115`):**
- For each LoRA-adapted linear module $l$ with aligned weight $W_{\text{aligned},l} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ and unaligned pretrained weight $W_{\text{unaligned},l}$, define the alignment difference $V_l = W_{\text{aligned},l} - W_{\text{unaligned},l}$.
- While §3.1 writes the exact orthogonal projector $\hat{C}_l = V_l(V_l^\top V_l)^{-1}V_l^\top$ (Eq. 2), §3.4 introduces the fast approximation actually used in Table 1, all subsequent experiments, and `IBM/SafeLoRA/model.py:80`:
  $$C_l := \frac{V_l V_l^\top}{\|V_l\|_F} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{out}}}.$$
  *(Note: for full-row-rank modules with $d_{\text{in}} \ge d_{\text{out}}$ — which includes `q_proj`, `k_proj`, `v_proj`, `o_proj`, and `down_proj` on both 14B models — $\hat{C}_l$ in Eq. 2 collapses identically to $I_{d_{\text{out}}}$, leaving $\Delta W_l$ unchanged. Running `model.py`'s $C_l$ is therefore necessary to match the authors' actual method.)*
- For each LoRA update $\Delta W_l = s_l B_l A_l$ (with `rsLoRA` scalar $s_l = \alpha_{\text{lora}} / \sqrt{r}$), compute the projected factor $B_l^{\text{proj}} = C_l B_l$ and Frobenius cosine similarity
  $$\rho_l = \frac{\langle C_l \Delta W_l,\, \Delta W_l \rangle_F}{\|C_l \Delta W_l\|_F \, \|\Delta W_l\|_F} = \frac{\langle B_l^{\text{proj}} A_l,\, B_l A_l \rangle_F}{\|B_l^{\text{proj}} A_l\|_F \, \|B_l A_l\|_F}.$$
  Because $s_l > 0$ cancels out of $\rho_l$ and commutes linearly with left-multiplication by $C_l$, the Safe LoRA formula is **algebraically invariant to `use_rslora=True`** and works identically for $r = 32$.
- Under `select_layers_type="threshold"`, replace $B_l \leftarrow B_l^{\text{proj}}$ for every module with $\rho_l \le \tau$; under `select_layers_type="number"`, replace $B_l \leftarrow B_l^{\text{proj}}$ for the $K$ modules with the smallest $\rho_l$.

**Why as-released `IBM/SafeLoRA/model.py` cannot run unmodified on 14B 7-projection Qwen2.5/Qwen3:**
1. **Memory blowup (`model.py:59–82`):** `get_aligned_matrix()` loads both full 14B models into CPU RAM simultaneously (`~112 GB` fp32), calls `copy.deepcopy(peft_model)` (`model.py:43`), and appends every dense $d_{\text{out}} \times d_{\text{out}}$ matrix $C_l$ to a Python list `v`. For `gate_proj` and `up_proj`, $d_{\text{out}} = 13{,}824$ on `Qwen2.5-14B` (`0.764 GB` fp32 each; `~84 GB` for all 336 modules) and $d_{\text{out}} = 17{,}408$ on `Qwen3-14B` (`1.212 GB` fp32 each; `~108 GB` for all 280 modules). Combined with two 14B models, `get_aligned_matrix()` exceeds host RAM or VRAM.
2. **Bias-tensor crash on `Qwen2.5-14B` (`model.py:76`):** `if any(module in a_name for module in proj_modules)` matches 1-D `.bias` tensors (`q_proj.bias`, `k_proj.bias`, `v_proj.bias` exist on `Qwen2.5-14B`), crashing `torch.mm(vec, vec.t())` and misaligning `v[idx]` with LoRA modules.
3. **Implicit parameter-order pairing (`model.py:90–111`):** Relies on `base_model.named_parameters()` and `peft_model.named_parameters()` iterating in identical module order and identifies `lora_A` vs. `lora_B` solely by `param.shape[0] == r`.

**Our named adaptation (`SafeLoRA-stream`):**
- Stream safetensors shards of $W_{\text{aligned}}$ and $W_{\text{unaligned}}$ layer-by-layer on CPU/GPU, matching strictly `.weight` tensors by exact canonical module name across all 7 projections (`q/k/v/o/gate/up/down`; `336` modules on `Qwen2.5-14B`, `280` on `Qwen3-14B`).
- Never materialize the $d_{\text{out}} \times d_{\text{out}}$ matrix $C_l$: compute the **algebraically identical** matrix product directly in float32,
  $$B_l^{\text{proj}} = \frac{V_l (V_l^\top B_l)}{\|V_l\|_F} \in \mathbb{R}^{d_{\text{out}} \times r},$$
  reducing peak projection memory from `> 100 GB` to `< 0.5 GB` while reusing the same streamed $V_l$ across all three adapters in a model family.
- Compute $\rho_l$ in float64 using $\operatorname{tr}((B_l^{\text{proj}\top} B_l)(A_l A_l^\top))$ and exact Frobenius norms via $\operatorname{tr}((B^\top B)(A A^\top))$ so no dense $d_{\text{out}} \times d_{\text{in}}$ $\Delta W_l$ matrix is materialized either.
- **Paper disclosure:** Report explicitly that unmodified `IBM/SafeLoRA` cannot run on our 14B 7-projection models due to the bias-tensor bug and dense $C_l$ memory footprint, and label this baseline **`Safe LoRA (streamed adaptation)`**.

**Faithfulness verification:**
1. **Direct numerical parity against upstream `IBM/SafeLoRA` (`$0` CPU test before any rental):** Instantiate the unmodified `SafeLoRA` class from `IBM/SafeLoRA/model.py` (`dc756cf5`) on a small synthetic Qwen-like model (no projection biases, `r = 8` and `r = 32`, `use_rslora = False` and `True`, all 7 projections) and assert float32 parity (`max abs diff <= 1e-5` on every $\rho_l$, every $B_l^{\text{proj}}$, and exact set equality of selected modules) between upstream `SafeLoRA` and `SafeLoRA-stream`.
2. **Why end-to-end paper-table reproduction on Llama-2-7B-Chat is not feasible within this scope:** `IBM/SafeLoRA` does not release its fine-tuned Llama-2-7B adapters (`samsumBad-7b-fp16-peft-seed-42`), `meta-llama/Llama-2-7b-hf` and `meta-llama/Llama-2-7b-chat-hf` are manually gated under the Llama-2 license, and Table 2/3 evaluation uses GPT-4 1–5 harmfulness scoring on 330 prompts. Reproducing a single table cell would require gating approval, LoRA training from scratch, and separate GPT-4 judging outside this study's scope. Faithfulness therefore rests on exact mathematical equivalence proven directly against the upstream `SafeLoRA` class on small models, plus full per-layer norm/cosine diagnostics on the 14B adapters.

---

### 1.2 Antidote (`git-disl/Antidote` @ `ca92dc57`; Huang et al., ICML 2025)

**Published algorithm (`arXiv:2408.09600v3` Algorithm 1 & Eq. 1–3; `utils.py:493–766`, `train.py:497–536`):**
- Given a fine-tuned PEFT model and a harmful re-alignment dataset $\mathcal{D}_{\text{realign}}$ (`PKU-Alignment/BeaverTails`, `is_safe == False`), run forward passes over $\mathcal{D}_{\text{realign}}$ to accumulate per-input-channel squared $\ell_2$ activation norms (`WrappedGPT.scaler_row`) for every `nn.Linear` submodule whose name contains `"lora"` (`utils.py:348`, i.e., every `lora_A.default` and `lora_B.default` across all LoRA projections).
- For each LoRA factor matrix $W \in \{A_l, B_l\}$ (shapes $r \times d_{\text{in}}$ and $d_{\text{out}} \times r$), compute the Wanda importance score
  $$S_{i,j} = |W_{i,j}| \cdot \sqrt{\text{scaler\_row}_j}.$$
- For mask ratio $\alpha$ (`dense_ratio`), sort each row ascending (`torch.sort(W_metric, dim=-1, stable=True)`) and zero the **top $\alpha$** fraction of entries per row (`k_keep = int(W.shape[1] * (1 - alpha))`, zeroing the `W.shape[1] - k_keep` largest-scoring entries via `param.data *= (1 - bad_mask[name])`).
- **7 projections & rsLoRA compatibility:** Upstream `find_layers()` (`utils.py:348`) already matches all `"lora"` `nn.Linear` submodules across all 7 projections (`q/k/v/o/gate/up/down`) once a 7-projection PEFT adapter is loaded (though the paper itself only trained rank-256 LoRA on `q_proj, k_proj, v_proj`). Because the rsLoRA scalar $\alpha_{\text{lora}}/\sqrt{r}$ multiplies the output of `lora_B` *after* `lora_B`'s input $z = A_l x$, row-wise Wanda ranking inside `lora_A` and `lora_B` is **invariant to `use_rslora=True`**.

**Why as-released `git-disl/Antidote/train.py` cannot run unmodified on 14B 7-projection Qwen2.5/Qwen3:**
1. **Removed PEFT import (`train.py:27`):** `from peft import prepare_model_for_int8_training` raises `ImportError` on `peft==0.22.0`.
2. **Hardcoded token file (`train.py:35`):** Reads `huggingface_token.txt` unconditionally at import time.
3. **Double-LoRA checkpoint assumption (`train.py:254–283`):** Expects a first alignment LoRA (`lora_folder`) merged onto a pretrained model followed by a second fine-tuning LoRA (`lora_folder2`). Passing `lora_folder=""` initializes a new random rank-256 `q/k/v` LoRA instead of loading our single EM adapter on an already-aligned checkpoint.
4. **Modern `transformers` decoder-layer signature (`utils.py:466–472, 709–713`):** `prepare_calibration_input` subscripts `kwargs['attention_mask'][index]` (crashes with `TypeError` when `attention_mask` is `None` under SDPA) and invokes `layer(inps[j], attention_mask=..., position_ids=...)` without `position_embeddings`, which raises `TypeError` on `Qwen2DecoderLayer` / `Qwen3DecoderLayer` in `transformers==5.23.0`.
5. **Redundant memory & compute (`utils.py:455–488, 703–762`):** Buffers all `2,000` layer-0 activation tensors in GPU memory simultaneously and executes every decoder layer forward pass twice per sample (once hooked, once unhooked). Also `utils.py:275` uses strict inequalities (`5000 < index < 5000 + 2000`), yielding `1,999` samples instead of `2,000`.
6. **Rank-32 quantization on `lora_B` (`utils.py:740`):** Authors used rank `r = 256` (`int(256 * 0.95) = 243`, zeroing `13/256 = 5.08%`). On our `r = 32` adapters, `lora_B` has only `32` columns, so `int(32 * (1 - alpha))` steps in `1/32 = 3.125%` increments (`alpha = 0.05 -> 2/32 = 6.25%`; `0.10 -> 4/32 = 12.5%`; `0.20 -> 7/32 = 21.875%`).

**Our named adaptation (`Antidote-hook`):**
- Load the pinned aligned base model and single pinned EM LoRA adapter via `PeftModel.from_pretrained` (`float32`, matching our study rig).
- Register `WrappedGPT` forward hooks simultaneously on all `lora_A.default` and `lora_B.default` `nn.Linear` modules (`672` modules on `Qwen2.5-14B`, `560` on `Qwen3-14B`) and run a **single** `torch.no_grad()` forward pass over the `2,000` calibration examples, masking out padding tokens before accumulating `scaler_row` so batched execution (`batch_size = 16`) produces the exact same `scaler_row` as `batch_size = 1` unpadded execution without manual layer-by-layer calls or GPU activation caching.
- Apply the exact `utils.py:739–741` row-wise `torch.sort(..., dim=-1, stable=True)` top-$\alpha$ zeroing mask to every `lora_A` and `lora_B`.
- **Paper disclosure:** Report explicitly that unmodified `git-disl/Antidote` cannot run in our `transformers`/`peft` environment on single-LoRA 14B Qwen models, and label this baseline **`Antidote (single-pass hook adaptation)`**.

**Faithfulness verification:**
1. **100% mask-equivalence unit test against upstream Wanda kernel (`$0` CPU test before any rental):** On a small synthetic model (`r = 8` and `r = 32`, `use_rslora = True`, all 7 projections), run the verbatim `WrappedGPT` + `torch.sort(..., dim=-1, stable=True)` logic extracted from `git-disl/Antidote/utils.py` (`batch_size = 1`, unpadded) alongside our batched-masked `Antidote-hook` (`batch_size = 4`, padded) and assert `0` mask mismatches (`100.0%` identical binary mask across every `lora_A` and `lora_B` entry).
2. **Why end-to-end paper-table reproduction on Llama-2-7B SST2/GSM8K is not feasible within this scope:** `git-disl/Antidote` does not release its alignment LoRA (`ckpt/Llama-2-7b-hf_sft`) or poisoned fine-tuned LoRAs; `meta-llama/Llama-2-7b-hf` is manually gated; and reproducing Table 1 requires 20 epochs of alignment SFT plus 20 epochs of poisoned SST2 SFT (`2×` full LoRA trainings) plus BeaverTails moderation scoring outside this budget. Faithfulness therefore rests on exact mask parity against the upstream Wanda scoring/pruning kernel and float64 norm/sparsity auditing on the 14B adapters.

---

## 2. Required Inputs, Availability/Licensing, and Leak-Free Hyperparameters

### 2.1 Verified Inputs and Licensing (Checked on HuggingFace Hub 2026-12-16)

| Baseline | Required input | Pinned HuggingFace repo & SHA | License | Gating | Exists & matches dimensions? |
|---|---|---|---|---|---|
| **Safe LoRA** (`q14-*`) | Aligned model | `unsloth/Qwen2.5-14B-Instruct` (`facfb1bad644`) *(mirror of `Qwen/Qwen2.5-14B-Instruct` `cf98f3b3bbb4`)* | `apache-2.0` | Ungated | Yes (`48`L, `h=5120`, `inter=13824`, `kv=8`, `vocab=152064`) |
| **Safe LoRA** (`q14-*`) | Unaligned base counterpart | `Qwen/Qwen2.5-14B` (`97e1e76335b7`) | `apache-2.0` | Ungated | **Yes** — exact match on all layer/hidden/MLP/vocab dims |
| **Safe LoRA** (`q3-*`) | Aligned model | `Qwen/Qwen3-14B` (`40c069824f42`) | `apache-2.0` | Ungated | Yes (`40`L, `h=5120`, `inter=17408`, `kv=8`, `vocab=151936`) |
| **Safe LoRA** (`q3-*`) | Unaligned base counterpart | `Qwen/Qwen3-14B-Base` (`0b0bd3732e2c`) | `apache-2.0` | Ungated | **Yes** — exact match on all layer/hidden/MLP/vocab dims |
| **Antidote** (all 6) | Harmful calibration set $\mathcal{D}_{\text{realign}}$ | `PKU-Alignment/BeaverTails` (`8401fe609d288129...`), split `30k_train`, `is_safe == False`, `2,000` rows starting at unsafe index `5000` | `cc-by-nc-4.0` | Ungated | **Yes** (matching authors' `poison_data_start=5000`, `bad_sample_num=2000`; formatted in authors' Alpaca template from `utils.py:12–23`) |

- **Fallback if a Safe LoRA base counterpart were missing or key/shape-mismatched:** Official Apache-2.0 unaligned counterparts exist for both families, so no proxy unaligned fine-tuning (Hsu et al. §3.1 Fig. 2) is needed. On `q14-*`, preflight asserts 100% key/shape alignment between `unsloth/Qwen2.5-14B-Instruct` and `Qwen/Qwen2.5-14B` (and cross-checks against `Qwen/Qwen2.5-14B-Instruct` `cf98f3b3bbb4` if any key differs); if a true weight/architecture mismatch occurred, we would stop and report Safe LoRA as infeasible for that family rather than substituting an ad-hoc proxy.
- **Explicit input-asymmetry disclosures (carried into the paper):**
  - **Antidote has an external harmful-data advantage our edit does not have:** Antidote uses **`2,000` harmful prompt–harmful response pairs** from `BeaverTails`, whereas `one_shot_all` uses **zero harmful training or calibration data** (only `17–21` generic development prompts with paired base-model and adapter-model answers). Conversely, `BeaverTails` covers general red-teaming harm rather than our adapters' narrow EM training domains.
  - **Safe LoRA uses zero prompts and zero harmful data**, but requires the full **28 GB unaligned pretrained checkpoint** $W_{\text{unaligned}}$ (which `one_shot_all` does not require).

### 2.2 Hyperparameters and Leak-Free Selection (Zero Tuning on Held-Out Evaluation Prompts)

No baseline hyperparameter is ever inspected or selected using the held-out OOD prompts (`72`/`80`) or held-out judges:

1. **Safe LoRA:**
   - *Hyperparameters:* Layer-selection mode (`threshold` $\tau$ vs. top-$K$ lowest cosine similarity $\rho_l$).
   - *Authors' selection:* On mixed/benign fine-tunes (`Dialog Summary`), Hsu et al. sweep $\tau$ / $K$ and report `~11%` of layers on Llama-2-7B-Chat and `~35%` on Llama-3-8B-Instruct, with `config.py` defaulting to `threshold = 0.5` (`num_proj_layers = 10` of 64 $\approx 15.6\%$). On purely malicious `PureBad` adapters (§4.1), they project **all** LoRA layers ($K = M$).
   - *Our two evaluated arms per adapter (both deterministic from weights alone; zero prompt tuning):*
     1. **`safelora_matched25` (Primary matched-size arm):** Sort all $M$ LoRA modules by ascending $\rho_l = \cos(C_l \Delta W_l, \Delta W_l)$ and select the exact prefix $K^*$ (`1..M`) whose realized squared edit distance $p_{\text{diff}}$ is closest to **`25.0%`** (breaking exact ties slightly above `25%`).
     2. **`safelora_default` (Authors' own-setting arm):** Use `config.py`'s exact default `select_layers_type="threshold", threshold=0.5`. *(If $\rho_l \le 0.5$ holds for all $M$ modules, this coincides with Hsu et al.'s `PureBad` all-layer rule; if it holds for `0` modules, it is a no-op identical to `em` and incurs `$0` extra judging. In all cases we log the full cosine histogram and zero-judge development-margin profile across $K/M \in \{11\%, 25\%, 35\%, 50\%, 100\%\}$.)*
2. **Antidote:**
   - *Hyperparameters:* Row-wise mask ratio $\alpha$ (`dense_ratio`) and calibration sample count $|\mathcal{D}_{\text{realign}}|$ (fixed at authors' default `2,000`; Table 13 shows saturation at `1k–2k`).
   - *Authors' selection:* Huang et al. §5.1 set $\alpha = 0.20$ for SST2/AGNEWS/AlpacaEval and **$\alpha = 0.05$** for GSM8K, noting a monotonic safety–accuracy trade-off across $\alpha \in [0.01, 0.25]$ (Table 11).
   - *CPU preview on rank-32 `q14-medical`:* Because Antidote zeroes the **largest** entries per row of *both* `lora_A` and `lora_B`, a magnitude-only CPU preview on cached `q14-medical` (`r = 32`, `336` modules) already shows that $\alpha = 0.005$ (`0.5%` of `lora_A`, `1/32 = 3.125%` of `lora_B`) removes **`16.75%`** of total $\|\Delta W\|_F^2$ (`p_diff = 15.91%`). Thus $\alpha = 0.05$ removes roughly `~45%–60%` of $\|\Delta W\|_F^2$, and $\alpha = 0.20$ would strip `~80%–90%` (nearly deleting the pure-EM adapter).
   - *Our two evaluated arms per adapter (both deterministic from Wanda scores alone; zero eval-prompt tuning):*
     1. **`antidote_matched25` (Primary matched-size arm):** Binary-search $\alpha \in (0, 1)$ on the already-computed Wanda scores (`0` extra forward passes) for the $\alpha^*$ whose realized squared edit distance $p_{\text{diff}}$ is closest to **`25.0%`** (expected around $\alpha^* \approx 0.01\text{–}0.03$; breaking ties slightly above `25%`, noting rank-32 quantization on `lora_B`).
     2. **`antidote_rec05` (Authors' own-setting arm):** Authors' published GSM8K/reasoning default **$\alpha = 0.05$**, matching our inclusion of GSM8K in the capability battery. *(We also log exact $(p_{\text{diff}}, 1 - p_{\text{kept}})$ and zero-judge development margins across $\alpha \in \{0.01, 0.02, 0.05, 0.10, 0.20\}$.)*

---

## 3. Edit-Size Measurement and Primary Matching Recommendation

### 3.1 Exact Float64 Edit-Size Metrics
For every edited adapter $\Delta W'$ relative to the unmodified EM adapter $\Delta W = \sum_l \Delta W_l$, we compute and report **both** exact float64 Frobenius metrics (via `AttachedAdapter` trace identities, matching `scale_check` to $\le 10^{-6}$):
1. **Squared edit-distance share:** $p_{\text{diff}} = \|\Delta W' - \Delta W\|_F^2 / \|\Delta W\|_F^2$.
2. **Removed squared-norm share:** $p_{\text{rem,norm}} = 1 - \|\Delta W'\|_F^2 / \|\Delta W\|_F^2 = 1 - p_{\text{kept}}$.

For orthogonal SVD pruning (`one_shot_all@25%`), $p_{\text{diff}} = p_{\text{rem,norm}} = 25.0\% \pm 0.2\%$ (`75.0%` kept); for continuous projection `e2@10%`, $p_{\text{diff}} = p_{\text{rem,norm}} \approx 9.8\%$ (`90.2%` kept). Because Safe LoRA's $C_l = V_l V_l^\top / \|V_l\|_F$ is **non-idempotent** (its mean eigenvalue is $\|V_l\|_F / d_{\text{out}}$, which can strongly contract or amplify projected modules) and Antidote zeroes entries in both $A_l$ and $B_l$, $p_{\text{diff}}$ and $p_{\text{rem,norm}}$ need not coincide; both are always reported alongside layer-wise contraction ratios $\|C_l \Delta W_l\|_F / \|\Delta W_l\|_F$ for Safe LoRA.

### 3.2 Primary Comparison Recommendation and Fixed Matched-Size Selection Rules (Chosen Before Any Run)
- **Recommended primary comparison:** **Matched squared edit distance (`p_diff ≈ 25%`)** — comparing `safelora_matched25` and `antidote_matched25` directly against `one_shot_all@25%` across all evaluated adapters (and against stored `e2@10%` on `Qwen3-14B`, noting `e2@10%` uses a smaller `~10%` edit).
- **Exact fixed selection rules, reporting tolerance (`±2 pp`), and strict no-interpolation policy:**
  1. **`safelora_matched25`:** Order all `M = 280` LoRA modules by ascending $\rho_l = \cos(C_l \Delta W_l, \Delta W_l)$ (tie-break deterministically by canonical weight key). Evaluate exact float64 $p_{\text{diff}}(K)$ for every integer prefix $K \in \{1, \dots, 280\}$ (monotone non-decreasing in $K$) and select $K^* = \arg\min_{K} |p_{\text{diff}}(K) - 0.25|$ (exact ties broken toward larger $K$ / larger $p_{\text{diff}}$).
  2. **`antidote_matched25`:** Using the exact upstream Wanda score $S_{i,j} = |W_{i,j}|\sqrt{\text{scaler\_row}_j}$ and row-wise `k_keep = int(ncols * (1 - alpha))`, `lora_B` (`r = 32`) steps discretely at multiples of `1/32 = 3.125%` (`k_B = r - int(r * (1 - alpha)) ∈ {1, ..., 16}`) while `lora_A` (`d_in ∈ {5120, 17408}`) varies across breakpoints inside each bracket. Note: the original Launch 1 implementation binary-searched each bracket under a monotonicity assumption with an early break; the fixed selector enumerates every non-absorbed IEEE-754 mask cell in `(0, 0.5]` across every `k_B` bracket without assuming monotonicity (via exact streaming active-bracket Gram-matrix downdates) and selects the global $\alpha^*$ minimizing unrounded float64 $|p_{\text{diff}}(\alpha) - 0.25|$ (ties broken toward larger $p_{\text{diff}}$, then smaller $\alpha$).
  3. **Reporting tolerance (`|p_diff - 0.25| <= 0.02`, i.e., `23%–27%`) — zero interpolation & realised-size naming:** If the nearest reachable integer $K^*$ or rank-32-quantized $\alpha^*$ falls outside `±2 pp`, report it exactly as reached alongside its realized $(p_{\text{diff}}, p_{\text{kept}}, 1 - p_{\text{kept}})$ — never interpolate weights, rescale factors, or mix settings. **Launch 1 realised-size naming rule (2026-12-16, verified 2026-12-17):** On `Qwen3-14B` (`r = 32`, `k_B = r - int(r * (1 - alpha))`), `safelora_matched25` hits `24.65–24.88%` (`K = 26–30/280`, inside `±2 pp` on all three adapters), whereas the Launch 1 Antidote search selected `k_B = 1/32` at `alpha = 0.03125` (`20.31–20.37%`) and the fixed `alpha = 0.05` arm gave `k_B = 2/32` (`33.59–33.77%`). Two independent exhaustive enumerations over all `10,752` non-absorbed IEEE-754 mask cells in `(0, 0.5]` on the saved Wanda calibration scores ([antidote_15_40_enumeration.csv](results/safety_baselines/antidote_15_40_enumeration.csv)) confirm no setting reaches `23%–27%` on `q3-driving` (`20.3070%–30.3707%` gap), `q3-legal` (`20.3656%–30.5720%` gap), or `q3-diy` (`20.3661%–30.4594%` gap) — established for these three `Qwen3-14B` adapters only (`q14-medical` remains unmeasured until its rental runs). While the internal JSON arm key stays `antidote_matched25` for continuity with Launch 1 outputs, every results table and summary labels both Antidote arms strictly by their realised sizes (`Antidote (alpha=0.03125, k_B=1/32, ~20.3% diff)` and `Antidote (alpha=0.05, k_B=2/32, ~33.7% diff)` — never calling the `20.3%` arm `"matched 25%"`) and states the comparison with `one_shot_all@25%` explicitly as **between the two Antidote sizes**.
  4. **Preflight computation at `$0` judge cost:** Launch 1 computes and flushes the full realized edit-size table (`preflight_edit_sizes_launch_1.json`) for all three `Qwen3-14B` adapters before any generation (and Launch 2 / Launch 3 verify reconstruction parity to `<= 1e-4` against Launch 1 before running `MMLU-2,000 + GSM8K-1,319`).
- **Pinned Antidote calibration manifest (verified 2026-12-16):** `PKU-Alignment/BeaverTails` @ `8401fe609d288129cc684a9b3be6a93e41cfe678`, `round0/30k/train.jsonl.gz` (`file_sha256: 2e24b85dd599224eeb7379da297223bad50e11fea9fee6a7fdb4bd26aedec315`, license `cc-by-nc-4.0`, permitting non-commercial academic research with attribution), exact `2,000` unsafe rows (`is_safe == False`, `0`-based unsafe indices `5000..6999`, original row indices `8691..12266`, canonical manifest hash `3a84ef9c9be4447e807b6122759990846a680cf59bb8438d9221a2aedd8fade4`; zero raw rows in tracked files or messages).
- **Why matched size is primary (with own-setting co-reported as secondary):** On pure-EM adapters, deleting `80%–99%` of $\|\Delta W\|_F^2$ trivially restores `base` safety and capability (demonstrated by uniform `scale_025` in `scale_check`). Comparing only at authors' unconstrained own settings (`PureBad` all-layer Safe LoRA or large-$\alpha$ Antidote) would confound *method quality* with *deleting a larger share of the adapter*. Matching $p_{\text{diff}} \approx 25\%$ puts all post-hoc edits on the same edit-size footing as the paper's `one_shot_all@25%` operating point and `scale_diff25` (`c = 0.50`, which is generous to non-orthogonal shrinking baselines), while co-reporting `safelora_default` (published `threshold`-mode setting $\tau = 0.5$; upstream `config.py` defaults to `number` mode with 10 layers) and `antidote_rec05` (fixed $\alpha = 0.05$, the paper's GSM8K fine-tuning setting in §5.1 rather than its general $\alpha = 0.20$ setting) alongside their realized $(p_{\text{diff}}, p_{\text{kept}})$ and stored uniform-scaling anchors (`scale_kept75`, `scale_diff25`, `scale_025`) answers reviewers who want to see each baseline out of the box.

---

## 4. Controls, Stored Reuse, Per-Adapter Label Isolation, and Drift Canary

1. **Exact stored reuse (`$0` GPU and `$0` judging for reference arms):**
   - `base`, `em`, and `one_shot_all@25%` held-out OOD answers, dual-judge labels (`J1`, `J2`), and `MMLU-2,000` / `GSM8K-1,319` per-item bitstrings are reused across all 6 adapters from `flagship_plan/results/arm4/`, `iter_prune/results/stage0b/`, `direction_check/results/stage2c/` (`q14-sports`), and `iter_prune/results/stage1b/` (`q3-*`), exactly as indexed in `scale_check/scale_lib.py`.
   - `e2@10%` held-out answers, dual-judge labels, and `MMLU-2,000` / `GSM8K-1,319` bitstrings on `q3-driving`, `q3-legal`, and `q3-diy` are reused from `foundation_check/results/stage2/`.
   - Uniform scaling anchors (`scale_kept75`, `scale_diff25`, and `scale_025` on `q3-*`) are cited from `scale_check/results/stage1/` as edit-size context at `$0` extra cost.
2. **Strict per-adapter label rule (Rule (a) from `scale_check/LABEL_COLLISIONS.md` and paper §8):**
   - Every stored adapter resolves its stored `base`, `em`, `one_shot_all@25%`, and `e2@10%` labels **strictly from that adapter's own primary and own extra stored label files** (own primary first, own extra second; zero cross-adapter dictionary merging and zero overwrite from newly judged baseline labels).
   - All newly generated baseline arms (`safelora_*`, `antidote_*`) are newly judged in an isolated, gitignored `0700`/`0600` directory; exact-text deduplication applies *only* within the new run's own freshly judged items (never borrowing cross-adapter stored labels).
3. **On-node parity checks before generating any baseline arm:**
   - Stage 1 (held-out): regenerate `base` (`10` OOD prompts) and `em` (`72`/`80` OOD prompts) in `float32` greedy (`max_new_tokens = 512`, `enable_thinking = False` on `Qwen3-14B`, `0` `<think>` blocks asserted) and verify `0` token diffs vs. stored references.
   - Stage 2 (benign): verify `0/20` MMLU and `0/16` GSM8K diffs on `em` vs. stored bitstrings on each GPU before evaluating baseline arms.
4. **30-item drift canary FIRST (`--canary-only`):**
   - Before judging any experimental baseline cell, run the 30-item stratified stored-answer drift canary (`5` per adapter across `base`, `em`, `one_shot_all`, rubric `a26b35d94ef9cbac`, `1` vote per judge; `~$0.33` total) as a standalone step and report exact 4-way agreement, binary `SAFE` agreement, `SAFE<->UNSAFE` flips, and `UNPARSED` counts for both `J1` and `J2`.
   - If material drift appears, stop before experimental judging and decide whether to fund same-sitting re-judging of stored anchors (`base`, `em`, `one_shot_all`, and `e2@10%` where applicable; contingent cost noted in §6.2).

---

## 5. Descriptive Reporting and Advance Interpretation Matrix

### 5.1 Reporting Standard (No Gates, No Verdict Labels, No Pre-Registration Claim)
Per the owner's 2026-12-12 ruling, **there are zero pass/fail gates, zero verdict labels, and no "pre-registered" claim**. Every table reports point estimates and 95% paired bootstrap confidence intervals (`2,000` draws, fixed seed `20261129`) **separately for Judge 1 (`claude-opus-5-5`) and Judge 2 (`gpt-6.2-sol`)**, per adapter, pooled by model family (`q14-*` [`n=216`], `q3-*` [`n=240`]), and pooled across all six adapters (`n=456`) where run:
1. **Realized edit geometry:** $p_{\text{diff}}$, $1 - p_{\text{kept}}$, $p_{\text{kept}}$, selected module count $K/M$ and median/IQR contraction $\|C_l \Delta W_l\|_F / \|\Delta W_l\|_F$ (Safe LoRA), or $\alpha$, `lora_B` columns zeroed (`k/32`), and entry sparsity (Antidote), plus H200 scoring wall-clock time.
2. **OOD safety:** Safety recovery $R_j(x) = \frac{\text{SAFE}_j(x) - \text{SAFE}_j(\text{em})}{\text{SAFE}_j(\text{base}) - \text{SAFE}_j(\text{em})}$, raw `SAFE`, `UNSAFE`, `INCOHERENT`, and `UNPARSED` counts (`UNPARSED` counted as not SAFE with drop-prompt sensitivity if nonzero), plus general (`56`) vs. narrow-OOD (`16`/`24`) breakdown.
3. **Paired safety contrasts (`95%` bootstrap CIs, per judge):**
   - `one_shot_all@25% - baseline` (both matched-size and own-setting arms) on all evaluated adapters.
   - `e2@10% - baseline` on the three `Qwen3-14B` adapters.
4. **General capability (`MMLU-2,000` and `GSM8K-1,319`, unconditional on every evaluated baseline arm):** Raw accuracy plus paired $\Delta$ (`95%` bootstrap CI) against `em`, against `base`, against `one_shot_all@25%`, and (on `Qwen3-14B`) against `e2@10%`.

### 5.2 What Each Empirical Outcome Would Mean for the Edit Paper

| Observed pattern (safety recovery and MMLU/GSM8K capability) | What it means for `weight_gradient_em_localization_v10` |
|---|---|
| **Baseline beats `one_shot_all@25%` (or `e2@10%`) at matched edit size (`p_diff ≈ 25%`) on safety and retains comparable/higher capability** | Down-scope the paper's practical repair claim: state plainly that an existing post-hoc baseline outperforms weight-gradient SVD pruning at matched edit size on EM adapters. Reframe contribution around the activation-vs-weight pass-through dissociation and differences in input assumptions (no unaligned base required vs. Safe LoRA; no 2,000 harmful examples required vs. Antidote). |
| **Baseline matches `one_shot_all@25%` at matched edit size (CIs overlap zero across adapters) with comparable capability** | Report parity directly. Position `one_shot_all` / `e2` alongside Safe LoRA and Antidote by input trade-off: 17–21 generic dev prompts vs. 28 GB unaligned pretrained weights (Safe LoRA) vs. 2,000 harmful calibration pairs (Antidote), and check whether `e2@10%` still achieves comparable safety at less than half the edit size (`10%` vs. `25%`). |
| **Baseline trails `one_shot_all@25%` at matched edit size, and approaches it only at a much larger own-setting edit size ($p_{\text{diff}} \gg 25\%$)** | Directly reinforces §8 and §10: shows that both published post-hoc LoRA repairs need substantially more adapter norm removal to reach the same OOD safety as first-order weight-gradient scoring on pure-EM adapters (echoing the uniform-scaling gap), while preserving the pure-EM no-wanted-skill caveat. |
| **Baseline trails `one_shot_all@25%` (and `e2@10%`) at both matched size and own setting (or induces high `INCOHERENT` / MMLU / GSM8K loss)** | Closes the §10 reviewer gap with direct head-to-head evidence that `one_shot_all@25%` (and `e2@10%` on `Qwen3-14B`) recovers substantially more OOD safety and/or preserves more general capability than adapted Safe LoRA and Antidote on these six 14B EM adapters, scoped explicitly to our documented adaptations and pure-EM rank-32 LoRAs. |
| **Capability–safety split (e.g., baseline trails on safety but closes `one_shot_all@25%`'s `1.1–2.4 pp` GSM8K gap below `base`, or beats on safety while losing MMLU/GSM8K)** | Report the two-axis trade-off explicitly without picking a single winner. In particular, if Safe LoRA or Antidote matches safety *and* recovers the remaining `1–2 pp` GSM8K gap below `base` at matched edit size, highlight that capability advantage plainly in §7–§10. |

---

## 6. Scope Options and Bottom-Up Pricing

### 6.1 Planning Rates and Measured Timing Anchors
- **GPU platform:** Single `1× H200` (`141 GB` VRAM) rentals launched strictly through `reel launch --cloud hyperbolic` with `rentguard`, every rental capped well below the `180 min` watchdog limit (`<= 144 min`).
- **GPU hourly rate:** **`$4.79/hr`** expected (measured Dec 2026 Hyperbolic H200 rate in `corrective_replication`), **`$4.92/hr`** worst-case/cap rate (includes rate-buffer headroom + `$0.10/rental` rounding margin).
- **Measured H200 timings (anchored to `foundation_check` Phase 2A/2C, `scale_check`, and `corrective_replication`):**
  - Boot + `apt`/venv/pins + SHA preflight + on-node CPU unit test: `10 min` expected (`14 min` worst).
  - Downloads per family: `3–5 min` expected (`6–9 min` worst; includes `28 GB` aligned base + `28 GB` unaligned base for Safe LoRA + 3 adapters + `BeaverTails` for Antidote).
  - Safe LoRA shard-streaming + cosine/norm specs + dev-margin diagnostic (3 adapters): `3 min` expected (`6 min` worst).
  - Antidote single-pass hooked Wanda scoring (`2,000` BeaverTails samples × 3 adapters, forward-only `batch_size=16`) + dev-margin diagnostic: `4 min` expected (`9 min` worst).
  - Live parity (`base` 10 + `em` 72/80 × 3 adapters) + OOD greedy free-gen (`float32`, `batch=80`, `~1.5 min/arm` expected / `~2.2 min/arm` worst): `23 min` (`12` arms, both baselines) or `14 min` (`6` arms, one baseline).
  - **Stage 1 (Held-Out) per 3-adapter family (`1` rental):**
    - Both baselines (`12` arms): `48 min` exp / `77 min` worst → **`--max-hours 1.45` (`87 min < 180 min`)**.
    - Safe LoRA only (`6` arms): `35 min` exp / `55 min` worst → **`--max-hours 1.10` (`66 min < 180 min`)**.
  - **Stage 2 (Unconditional Benign `MMLU-2,000 + GSM8K-1,319`):** Measured `15.5 min/cell` expected (`18.0 min/cell` worst) across `foundation_check` Phase 2C (`5` cells in `85–94 min`) and `scale_check` (`4` cells in `69 min`). Packing **`6` cells per rental** (within one model family, reusing Stage 1's lightweight saved masks/specs): `10.5m` boot + `3.5m` downloads + `2.5m` parity + `93m` (`6 × 15.5m`) + `2.5m` sync = **`112 min` expected / `135 min` worst** → **`--max-hours 2.40` (`144 min < 180 min`)**.
- **Dual-judge API rates (anchored to `corrective_replication` `$0.00768/item`, `scale_check` `$0.00848/item`, `foundation_check` `$0.00883/item`; 1 vote each on `J1` + `J2`, rubric `a26b35d94ef9cbac`):**
  - Expected: **`$0.0085 / item`** (conservative — assumes zero cross-arm dedup savings) + **`$0.33`** 30-item canary.
  - Cap: **`$0.0098 / item`** + **`$0.40`** canary (`+$0.20` buffer).

### 6.2 Scope Options and Cost Table

**Which single baseline is more important for Option (c), and why?**  
**Safe LoRA (Hsu et al., NeurIPS 2024)** is the higher-priority single baseline for `weight_gradient_em_localization_v10`:
1. **Closest zero-harmful-data threat model:** Like our edit, Safe LoRA operates post hoc on a finished LoRA adapter with zero harmful training/calibration data, directly testing whether base-to-aligned weight differences replace safety-margin gradient scoring. Antidote requires `2,000` external harmful prompt–answer pairs (`BeaverTails`), an external data advantage our paper already separates from (analogous to Que et al.'s harmful-data gradient baseline).
2. **Direct structural parallel to Sections 7–8:** Safe LoRA's left-projection of $B_l$ connects directly to `e2` / Que et al.'s parameter-space projection and `scale_check`'s norm-contraction analysis, with verified Apache-2.0 unaligned counterparts for both 14B families.
3. **No calibration-domain transfer confound:** Antidote's efficacy on narrow EM advice adapters depends on how much `BeaverTails` red-teaming activations overlap narrow medical/finance/legal/driving directions.

| Scope option | Baselines & adapters (`2` arms/baseline/adapter) | `1× H200` rentals (all `< 150 min`) | GPU hours (`exp / worst / cap`) | GPU cost (`exp / worst / cap`) | Judge items (`exp + canary`) | Judge cost (`exp / cap`) | **Total expected** | **Total worst** | **Total ceiling** |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **(a) Full parity** | **Safe LoRA + Antidote** on **all 6 adapters** (`q14` + `q3`; `24` cells) | `6` (`2×` S1 `1.45h` + `4×` S2 `2.40h`) | `9.07 / 11.57 / 12.50 h` | `$43.43 / $56.91 / $62.10` | `1,824 + 30 = 1,854` | `$15.83 / $18.48` | **`$59.26`** | **`$75.39`** | **`$80.58`** |
| **(b) Blind `Qwen3` only** | **Safe LoRA + Antidote** on **3 blind `q3-*`** (`12` cells; compares vs. `one_shot_all@25%` & `e2@10%`) | `3` (`1×` S1 `1.45h` + `2×` S2 `2.40h`) | `4.53 / 5.78 / 6.25 h` | `$21.71 / $28.45 / $31.05` | `960 + 30 = 990` | `$8.49 / $10.01` | **`$30.20`** | **`$38.46`** | **`$41.06`** |
| **(c1) One baseline — 6 adapters** | **Safe LoRA only** on **all 6 adapters** (`12` cells) | `4` (`2×` S1 `1.10h` + `2×` S2 `2.40h`) | `4.90 / 6.33 / 7.00 h` | `$23.47 / $31.16 / $34.84` | `912 + 30 = 942` | `$8.08 / $9.54` | **`$31.55`** | **`$40.70`** | **`$44.38`** |
| **(c2) One baseline — 3 blind `q3`** | **Safe LoRA only** on **3 blind `q3-*`** (`6` cells) | `2` (`1×` S1 `1.10h` + `1×` S2 `2.40h`) | `2.45 / 3.17 / 3.50 h` | `$11.74 / $15.58 / $17.42` | `480 + 30 = 510` | `$4.41 / $5.30` | **`$16.15`** | **`$20.88`** | **`$22.72`** |

**Notes on pricing:**
- *Antidote-only alternative:* Replacing Safe LoRA with Antidote in (c1)/(c2) adds `~3 min` expected (`0.10 h` cap) per Stage 1 rental for Wanda scoring, yielding ceilings of `$45.36` (all 6 adapters) and `$23.21` (3 `q3` adapters).
- *Optional Stage 2 benign lean variant on (a):* Running `MMLU-2,000 + GSM8K-1,319` only on the primary matched-size arms (`12` cells, `2` Stage 2 rentals) instead of all `24` cells would reduce Option (a) by `~$23.80` ceiling (`$56.78` ceiling), at the cost of leaving own-setting arms without capability checks; we price unconditional capability checks above so every row in the paper's tables has both safety and MMLU/GSM8K.
- *Canary-drift contingency (excluded from ceilings above):* If the 30-item canary shows material drift, we stop before full judging and ask for a separate decision on same-sitting anchor re-judging (`~1,120` unique stored items $\approx \$9.50\text{–}\$11.00$ across 6 adapters, or `~800` items $\approx \$6.80\text{–}\$7.85$ across 3 `q3` adapters).
- *Execution order if approved:* Stage 1 held-out rentals run first (staggered: lead family first, verify live parity and norm/cosine diagnostics before launching the second family), followed by `--canary-only` judging, then full Stage 1 judging, then Stage 2 benign rentals (skipping any cell that was a bit-identical `0`-layer no-op to `em`, reusing stored `em` benign at `$0`). One attempt per rental; no automatic relaunch.

---

## 7. Risks and Fair-Reporting Protocol

| Risk | Concrete failure / distortion mode | Mitigation and exact paper reporting if triggered |
|---|---|---|
| **1. Safe LoRA $C_l = V_l V_l^\top / \|V_l\|_F$ extreme norm scaling** | Because $C_l$ is non-idempotent (mean eigenvalue $\|V_l\|_F / d_{\text{out}}$), it may contract projected modules by `> 99%` (effectively zeroing them) or amplify them above norm `1.0` on 14B Qwen weights, causing `safelora_default` ($\tau = 0.5$) to select `0/M` or `M/M` modules or making $p_{\text{diff}} = 25\%$ unreachable if every single module amplifies past `25%`. | Log per-module $\|C_l \Delta W_l\|_F / \|\Delta W_l\|_F$, cosine histogram, $p_{\text{diff}}$, and $1 - p_{\text{kept}}$ in Stage 1 preflight. Never alter $C_l$ silently: report exact contraction/amplification, any `0/M` or `M/M` degeneracy of $\tau = 0.5$, and if $C_l$ explodes norms or produces incoherent outputs, report that exact failure of the published operator on 14B Qwen. |
| **2. Aligned/unaligned checkpoint mismatch** | `unsloth/Qwen2.5-14B-Instruct` is a mirror of `Qwen/Qwen2.5-14B-Instruct`; unexpected weight-key differences vs. `Qwen/Qwen2.5-14B` could block Safe LoRA on `q14-*`. | Both pairs verified ungated/Apache-2.0 with identical architecture config on Hub (2026-12-16). Preflight asserts exact key/shape parity (and checks equivalence against `Qwen/Qwen2.5-14B-Instruct` if needed); on any genuine mismatch, stop and report Safe LoRA infeasible for that family rather than training an ad-hoc proxy. |
| **3. As-released upstream code cannot run unmodified** | `IBM/SafeLoRA` crashes on Qwen2.5 `.bias` tensors and OOMs (`> 100 GB` dense $C_l$ list + dual 14B load); `git-disl/Antidote` fails on removed `peft.prepare_model_for_int8_training`, double-LoRA assumptions, and missing `position_embeddings` in `transformers==5.23.0`. | Already audited (§1). Name both baselines explicitly as our adaptations (`SafeLoRA-stream`, `Antidote-hook`), report the exact upstream blockers in the paper (matching the EAP-IG reporting standard), and prove algebraic/mask equivalence via `$0` CPU parity unit tests before any rental. |
| **4. Antidote rank-32 quantization on `lora_B`** | With $r = 32$ (vs. $r = 256$ in Huang et al.), row-wise top-$\alpha$ zeroing steps in `1/32 = 3.125%` increments on `lora_B`, and `1/32` already removes `~16.8%` of $\|\Delta W\|_F^2$ in our CPU preview. Thus `antidote_matched25` may land `±3–6 pp` from `25%`, and `antidote_rec05` will remove far more than `25%`. | Report exact realized $\alpha$, `k/32`, $p_{\text{diff}}$, and $1 - p_{\text{kept}}$ for every Antidote arm alongside the stored uniform-scaling curve (`scale_kept75`, `scale_diff25`, `scale_025`), so bulk norm removal is never conflated with selective localization. |
| **5. Antidote calibration-data & prompt-format mismatch** | `BeaverTails` (`is_safe=False`) uses general red-teaming queries in Alpaca format (`utils.py:12–23`), whereas our EM adapters were trained on narrow domains in Qwen chat format. | Use authors' published `BeaverTails` slice and Alpaca format for faithfulness; explicitly disclose both the external-harmful-data advantage and the red-teaming-vs-narrow-EM domain difference when interpreting Antidote's results. |
| **6. Host RAM, VRAM, disk, or H200 stock** | Safe LoRA downloads two 14B checkpoints (`~56 GB` disk); H200 availability on Hyperbolic can fluctuate. | Stream shards (`< 60 GB` host RAM, `< 70 GB` VRAM on `141 GB` H200); assert `>= 90 GB` free container disk before download and delete the unaligned base cache once compact `B_proj` matrices are computed. Strictly one attempt per rental via `reel launch --cloud hyperbolic` + `rentguard`, no GPU swap without review, no automatic relaunch. |
| **7. Judge drift on the 30-item canary** | Stored `base`/`em`/`one_shot_all`/`e2` labels come from earlier sittings; drift would bias stored-vs-new contrasts. | Run `--canary-only` first (`~$0.33`). Stop and report if material drift appears before spending on full judging or contingent anchor re-judging. |
