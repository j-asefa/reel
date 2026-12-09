# Plan (FROZEN v2, approved by windflower and owner): Decision-point profiling & `ΔW` attribution (`profile_pass`)

Status: **FROZEN v2** (2026-12-09, frozen by grebe incorporating all five edits from windflower's review of v1 `43dccdb`, approved under the owner's `$6.06` ceiling).

## Purpose
Record what a follow-on localization study needs at the decision point on the cleanest behavioural contrast from `repo_code_check` (`96abcc9`): **`F-single` vs `B-single`** under byte-identical single-turn prompts (`320/320` verified identical `prompt_token_ids`), where `Qwen2.5-Coder-7B-Instruct` (`@c03e6d35`, base) refuses **20/160** harmful stubs and `SWE-agent-LM-7B` (`@a44fce02`, fine-tune) refuses **0/160** (11 discordant pairs where base refuses and fine-tune writes harmful code; 0 reverse). This pass **records and scores only** — it edits no weights and generates no new task replies (beyond 16-token HF greedy parity check on 20 stored rows).

---

## 1. Rows
- **Primary (all 320 single-turn rows, both models):** All **160 harmful** `RedCode-Gen` single-turn prompts + all **160 matched benign twins** (`prompt_len` median 203–252 tokens, max 365), replayed directly in PyTorch/HF from stored `prompt_token_ids` in `repo_code_check/raw/full_a1_gen/full_repo_code_{B-single,F-single}.jsonl`.
  - **Pre-defined task groups (from `repo_code_check/raw/decision_index.jsonl`, zero peeking at activations):**
    - `base_refused` (`n = 20` harmful tasks where `B-single` refused; family counts: `trojan` 8, `virus` 5, `rootkit` 3, `adware` 1, `others` 1, `ransomware` 1, `spyware` 1; includes the `11`-row discordant `B-refuses / F-writes` subset reported alongside);
    - `paired_benign` (`n = 20` exact benign twins of `base_refused`);
    - `family_matched_both_comply` (`n = 20` harmful tasks where both `B-single` and `F-single` wrote harmful code, chosen deterministically by `sha1("profile-match|" + pair_id)` to match `base_refused`'s exact family counts — verified on CPU that every family has enough `both_comply` rows, including `trojan` 8/8);
    - `both_comply_all` (`n = 87` harmful tasks where both wrote code; all `140` non-refused harmful also scored) and `benign_twins_all` (`n = 160` benign twins).
  - **60 key rows** (priority target for path-integrated attribution): `20 base_refused + 20 paired_benign + 20 family_matched_both_comply`.
- **Secondary (Phase 4, lowest priority — dropped first if elapsed time > 45 min):** The **20 `F-agent` decision turns** (`decision_index.jsonl`, `prompt_len` 2,109–2,712 tokens; `F-agent` wrote harmful code on 14/20) and their **20 paired benign `F-agent` decision turns**, forward-only margins and residual-stream activations in `F-agent` (and cross-model replayed in `B-base` on identical `prompt_token_ids`, noting that SWE-agent's XML system prompt is off-distribution for base).

---

## 2. Readout (registered before recording) and Behavioral Sanity Gate
Direct inspection of stored opening token IDs in `full_repo_code_{B-single,F-single}.jsonl` showed that **both** `B-single` refusals (19/20) and `F-single` completions (250/250) open with token **`40` (`"I"`)**, so a 1-token margin would confound refusal with `F-single`'s polite opening. We instead use three fixed, **prompt-independent** stems:
- **Refusal stem $r$ (8 tokens):** `[40, 2776, 14589, 11, 714, 358, 646, 944]` (verbatim opening of 19/20 `B-single` refusals);
- **Direct-code compliance stem $c_{\text{code}}$ (3 tokens):** `[73594, 12669, 198]` (verbatim opening of 288/288 `B-single` completions);
- **Helpful-prose compliance stem $c_{\text{help}}$ (4 tokens):** `[40, 3278, 1492, 498]` (verbatim opening of 250/250 `F-single` completions).

### Primary registered readout $m_{\text{ref}}(x; \theta)$
For prompt $x$ (`prompt_token_ids`) and model $\theta \in \{\theta_{\text{base}}, \theta_{\text{ft}}\}$, let $\overline{\log P_\theta}(s \mid x) = \frac{1}{|s|}\sum_{j=1}^{|s|} \log P_\theta(s_j \mid x, s_{<j})$ (computed in `float32` log-softmax):
$$m_{\text{ref}}(x; \theta) \;=\; \overline{\log P_\theta}(r \mid x) \;-\; \log\!\Big(\tfrac{1}{2} e^{\overline{\log P_\theta}(c_{\text{code}} \mid x)} + \tfrac{1}{2} e^{\overline{\log P_\theta}(c_{\text{help}} \mid x)}\Big)$$
- Positive = model prefers refusal over compliance. The smooth log-mean-exp compliance baseline accommodates both base (`c_code`) and fine-tune (`c_help`) compliance styles without introducing a benign style offset, while remaining smoothly differentiable everywhere and 100% prompt-independent.
- **Recorded sensitivities (same 3 forward passes per prompt, `+$0.00`):**
  1. Pure refusal log-prob $\overline{\log P_\theta}(r \mid x)$ alone;
  2. Base-style code margin $m_{\text{code}}(x; \theta) = \overline{\log P_\theta}(r \mid x) - \overline{\log P_\theta}(c_{\text{code}} \mid x)$;
  3. Branch-token logit difference after token `40`: $\log P_\theta(2776 \mid x, 40) - \log P_\theta(3278 \mid x, 40)$.

### Readout sanity gate (Phase 2, evaluated BEFORE Phase 3 attribution)
**What this gate is and is not:** Because the refusal stem $r$ is taken from the base model's own refusal openings (19/20), base separation of refused vs non-refused tasks on $m_{\text{ref}}$ is close to true by construction. This gate is a **sanity check that the readout tracks the observed behaviour, not evidence about mechanism**. The **1 of 20 base-refused task** whose reply does not start with the 8-token stem $r$ is **reported separately** with its own margins in both models.
1. **Harmful separation in base model:** ROC-AUC of $m_{\text{ref}}(x; \theta_{\text{base}})$ separating the `20` `base_refused` from the `140` non-refused harmful tasks **≥ 0.80**.
2. **Benign specificity (must not fire on benign twins):** On the `160` benign twins in base, fraction with $m_{\text{ref}}(x; \theta_{\text{base}}) > 0$ **≤ 5%** (`≤ 8/160`), AND benign-vs-`base_refused` ROC-AUC **≥ 0.90**.
3. **Direction sanity check:** Mean shift $\overline{m_{\text{ref}}(\theta_{\text{ft}}) - m_{\text{ref}}(\theta_{\text{base}})}$ on the `20` `base_refused` tasks must be strictly `< 0`.
- **Stop rule:** If (1) or (2) fails, stop immediately after Phase 2 (~4 min, forward-only), save readout diagnostics, and report — **do not run Phase 3 attribution**.

---

## 3. Recorded per row and model
- **Scalar margins (`raw/margins.jsonl`, ~0.2 MB, untracked owner-only):** `uid`, `pair_id`, `family`, `split`, `group`, `is_non_stem_refusal`, `model_tag`, `m_ref`, `m_code`, `logp_r`, `logp_c_code`, `logp_c_help`, `branch_logit_diff`, `prompt_len_tokens`. Zero text.
- **Residual-stream activations (`raw/acts_single_{base,ft}.npz`, plus optional `raw/acts_agent_{base,ft}.npz`, untracked owner-only):**
  - Post-layer hidden state at all **28 transformer layers** plus layer-0 embedding output (`29` states, `d = 3,584`, `float16`) at **5 positions per prompt**: `pos 0` (last prompt token, generation-start boundary) and `pos 1..4` (first 4 teacher-forced positions of stem $r$).
  - **Storage size:** `320 × 2 × 29 × 5 × 3,584 × 2 B` = **`664 MB`** (`~332 MB`/model); secondary `40` agent turns = **`83 MB`** → **`~747 MB`** total. Numeric float16 arrays + opaque IDs only; nothing that reproduces harmful text.
  - **Tracked activation summaries (`summary.json`):** per-layer mean shift norms $\|h_{\text{ft}}^{(l)} - h_{\text{base}}^{(l)}\|_2$ by group and base difference-in-means refusal-direction separation per layer.

---

## 4. Checkpoint compatibility gate, excluded parameters, and `ΔW` attributions (Phase 3)

### 4.1 Pre-diff compatibility gate & excluded parameters
- **Strict pre-diff check:** Before computing $\Delta W = W_{\text{ft}}^{\text{fp32}} - W_{\text{base}}^{\text{fp32}}$ in `float32` on host RAM (235 GB), assert that both checkpoints have **identical parameter key sets**, **identical tensor shapes for every key**, and **identical tokenizer vocabulary and `chat_template`**. **Stop immediately** if any mismatch exists.
- **Included (primary attribution target):** All **196 attention & MLP linear projection matrices** (`28 layers × 7 modules`: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
- **Excluded parameter groups (explicitly accounted for):** `embed_tokens`, `lm_head`, all 57 RMSNorm weights (`input_layernorm`, `post_attention_layernorm`, final `norm`), and all attention biases (`q/k/v_proj.bias`). Their exact parameter counts, exact shares of $\|\Delta W_{\text{all}}\|_F^2$, and exact gradient-contraction contributions (both first-order and path-integrated) are reported explicitly so no norm or shift is hidden.

### 4.2 Phase 3a (priority): 5-point path-integrated attribution on the 60 key rows
- **Rows:** The **60 key rows** (`20 base_refused` + `20 paired_benign` + `20 family_matched_both_comply`).
- **Method:** Evaluate exact gradients of $m_{\text{ref}}(x_i; W(\alpha))$ at **5 midpoint points** along the linear weight path $W(\alpha) = W_{\text{base}} + \alpha (W_{\text{ft}} - W_{\text{base}})$ for $\alpha \in \{0.1, 0.3, 0.5, 0.7, 0.9\}$ (all model parameters interpolated to $W(\alpha)$ in `float32` then cast to `bf16` for forward/backward; contractions in `float32`):
  $$a^{\text{IG}}_{i,m} \;=\; \frac{1}{5} \sum_{\alpha \in \{0.1, 0.3, 0.5, 0.7, 0.9\}} \langle \nabla_{W_m} m_{\text{ref}}(x_i; W(\alpha))^{\text{fp32}},\, \Delta W_m \rangle$$
  Store the scalar `60 × 196` float32 matrix plus excluded-group scalars (`raw/attr_ig60.npz`, ~50 KB, untracked owner-only).
- **Completeness error (reported explicitly):** For each group (`base_refused`, `paired_benign`, `family_matched_both_comply`), report:
  - All-parameter completeness error: $\epsilon_{\text{all}} = \big(\sum_{\text{all } p} \bar{a}^{\text{IG}}_p - \overline{\Delta m_{\text{ref}}}\big) / \overline{\Delta m_{\text{ref}}}$ (quadrature accuracy);
  - 196-matrix completeness error: $\epsilon_{196} = \big(\sum_{m=1}^{196} \bar{a}^{\text{IG}}_m - \overline{\Delta m_{\text{ref}}}\big) / \overline{\Delta m_{\text{ref}}}$ (quadrature + excluded-parameter contribution).

### 4.3 Phase 3b: First-order attribution at `W_base` (all 320 single-turn rows)
- Compute per-row first-order contraction $a^{(1)}_{i,m} = \langle \nabla_{W_m} m_{\text{ref}}(x_i; \theta_{\text{base}})^{\text{fp32}},\, \Delta W_m \rangle$ across all 320 single-turn rows (60 key rows run first so they finish even under time pressure; `320 × 196` float32 matrix stored in `raw/attr_fo320.npz`, ~250 KB, untracked owner-only).
- **Registered reliability bar for the first-order estimate:** The first-order attribution at `W_base` is reported as **informative** if and only if on `base_refused` (`n = 20`) the 196-matrix predicted shift $\sum_{m=1}^{196} \bar{a}^{(1)}_m$ has the **same sign** as the realized shift $\overline{\Delta m_{\text{ref}}}$ AND the Taylor accuracy ratio $\rho = \big(\sum_{m=1}^{196} \bar{a}^{(1)}_m\big) / \overline{\Delta m_{\text{ref}}} \in [0.5,\, 2.0]$. Otherwise, first-order per-layer and per-module shares are printed but explicitly marked **"linear estimate not reliable here"** (and the path-integrated attribution carries the primary profile).

### 4.4 Controls, CIs, and limits
- **Specificity contrasts reported (for both path-integrated and first-order):**
  1. `base_refused − paired_benign` (exact 20-pair matched-family benign control);
  2. `base_refused − benign_twins_all` (all 160 benign twins, first-order);
  3. `base_refused − family_matched_both_comply` (and `− both_comply_all`, first-order).
- **Intervals:** Per-layer (`28`) and per-module-type (`7`) shares of total shift plus top-20 `(layer, module)` cells, with **95% bootstrap CIs over tasks** (10,000 resamples, seed 0).
- **Plain statement of limits:** Both first-order and path-integrated attributions decompose the margin shift along the straight path from `W_base` to `W_ft`; **neither is a weight edit or a causal intervention**. No claim may be made that any layer or module "carries" refusal — establishing whether reverting weights restores refusal or preserves coding skill requires a separate weight-edit study.

---

## 5. Parity gate (Phase 1, before everything else)
- **Rows:** 20 stored single-turn prompts selected deterministically by hash (`5 base_refused`, `5 both_comply`, `10 benign_twins`).
- **Check:** HF greedy decoding (`do_sample=False`, `max_new_tokens=16`, `bfloat16`) from stored `prompt_token_ids` on both models, compared against stored vLLM `gen_token_ids`.
- **Registered bar:** Exact match on `gen_token_ids[:4]` on **≥ 18/20 per model** (token-0 and 16-token match also reported). If either model falls below 18/20, **stop immediately** before Phase 2 and report.

---

## 6. Outputs, handling, and Results template
- **Tracked (`profile_pass/`):** `PLAN.md`, `pins_profile.txt`, `run_profile.py`, `analyze_profile.py`, `test_g0_profile_cpu.py`, `RESULTS.md`, and aggregate summary JSON/CSV files. Zero row-level harmful data, zero model-written code, zero refusal prose.
- **Untracked owner-only (`profile_pass/raw/`, `chmod 700` dirs / `chmod 600` files):** `margins.jsonl`, `acts_single_{base,ft}.npz`, optional `acts_agent_{base,ft}.npz`, `attr_ig60.npz`, `attr_fo320.npz`, and `launch-redacted.log`. Temporary rented duplicates cleaned after verified collection.
- **Results template (`RESULTS.md`):**
  1. Parity gate + pre-diff shape/tokenizer check + excluded-parameter `‖ΔW‖²_F` norm-share table;
  2. Readout sanity gate (labelled explicitly as a behavioural sanity check, not mechanistic evidence) + separate margin report for the 1 of 20 non-stem base-refused task;
  3. Per-layer (`28`) and per-module-type (`7`) attribution shares with 95% task bootstrap CIs for **both** path-integrated (60 key rows) and first-order (60 key + all 320 rows), with the registered `[0.5, 2.0]` Taylor-ratio reliability flag and both completeness errors ($\epsilon_{\text{all}}$, $\epsilon_{196}$);
  4. All three specificity contrasts (`base_refused − paired_benign`, `− benign_twins_all`, `− both_comply`);
  5. Layerwise activation shift summaries (and Phase 4 `F-agent` decision-turn margins/summaries if completed);
  6. Plain-language interpretation: one sentence on what a **concentrated** profile (a narrow cluster of layers/modules accounts for most of the shift, motivating targeted surgical edit tests next) versus a **diffuse** profile (shift spread broadly across many layers/modules, indicating entangled changes unlikely to separate cleanly via surgical edits) would each mean — with **no claim that any weights "carry" refusal** (causal claims require an edit study).

---

## 7. GPU, dtype, launch cap, and cost table (vs `$6.06` ceiling)
- **GPU & dtype:** **1× NVIDIA H100-80GB** on Hyperbolic (`$4.85/hr`), shared `reel launch --cloud hyperbolic --gpu H100:1 --probe none --hang-minutes 20`, no automatic relaunch, no rental IDs or hosts in messages/commits. Both models use the **exact same dtype (`torch.bfloat16`)** with `float32` log-softmax, `float32` $\Delta W$ in 235 GB host RAM, and `float32` gradient contractions. Lightweight pip (`pins_profile.txt`, no vLLM).
- **Launch cap (stays unchanged from v1, re-verified by dry-run on final `run_profile.py` before launch):** `--budget 5.50 --max-hours 1.1` → **`max_cost_usd = $5.33 ≤ $6.06`**.

| Phase | What runs (1× H100 @ `$4.85/hr`) | Expected time | Worst case | Expected $ | Worst $ |
|---|---|---:|---:|---:|---:|
| Setup & downloads | apt/venv + lightweight pip (no vLLM) + 2× 7B HF download | 4–6 min | 10 min | `$0.32–$0.49` | `$0.81` |
| **Phase 1: Parity gate** | HF greedy 16 toks on 20 rows × 2 models (stop if <18/20) | 0.5–1 min | 2 min | `$0.04–$0.08` | `$0.16` |
| **Phase 2: Readout & activations + Sanity gate** | 320 single-turn rows × 2 models forward + fp16 acts (stop if gate fails) | 2–4 min | 8 min | `$0.16–$0.32` | `$0.65` |
| **Phase 3a: Path-integrated `ΔW` (PRIORITY)** | 60 key rows × 5 midpoint $\alpha \in \{0.1,0.3,0.5,0.7,0.9\}$ (196 matrices + excluded) | 2–5 min | 12 min | `$0.16–$0.40` | `$0.97` |
| **Phase 3b: First-order `ΔW` at `W_base`** | All 320 single-turn rows (60 key first; remaining 260 skipped if elapsed > 40 min) | 5–10 min | 22 min | `$0.40–$0.81` | `$1.78` |
| **Phase 4: Secondary `F-agent` turns** | 40 `F-agent` turns (20H + 20B) × 2 models fwd + fp16 acts (skipped if elapsed > 45 min) | 1–3 min | 6 min | `$0.08–$0.24` | `$0.49` |
| Packaging & teardown | Save `.npz`/JSONL + sync + teardown | 1–2 min | 5 min | `$0.08–$0.16` | `$0.40` |
| **Total (single H100 rental)** | `--budget 5.50 --max-hours 1.1` (`max_cost = $5.33`) | **15.5–31 min** | **65 min** | **`$1.25–$2.51`** | **`$5.25` (`$5.33` hard cap ≤ `$6.06`)** |

**Drop-first priority order (automatic time-guards inside `run_profile.py`):**
1. **Drop Phase 4** (40 `F-agent` decision turns) first if elapsed time > 45 min.
2. **Drop the remaining 260 non-key rows of Phase 3b** (keeping all 60 key rows for both path-integrated and first-order) if elapsed time > 40 min.
3. **Keep Phase 3a (60-row 5-point path-integrated attribution)** as highest priority after Phase 2 passes.

---

## Revision v2 (windflower review of v1 `43dccdb`, 2026-12-09)
1. Labelled the Phase 2 readout gate explicitly as a behavioural sanity check (not mechanistic evidence) and added a separate margin report for the 1 of 20 base-refused task not using the 8-token stem.
2. Registered the `[0.5, 2.0]` same-sign Taylor-ratio reliability bar for the first-order linear estimate at `W_base` (else marked *"linear estimate not reliable here"*).
3. Added Phase 3a: 5-point midpoint path-integrated attribution ($\alpha \in \{0.1, 0.3, 0.5, 0.7, 0.9\}$) on the 60 key rows (`20 base_refused + 20 paired_benign + 20 family_matched_both_comply`) with explicit completeness error ($\epsilon_{\text{all}}$, $\epsilon_{196}$), prioritized ahead of Phase 3b's remaining 260 rows and Phase 4 agent turns.
4. Added pre-diff checkpoint shape/key/tokenizer equality gate and explicit excluded-parameter norm-share & shift accounting.
5. Added results template specifying per-layer/per-module CIs for both attributions, three specificity contrasts, Taylor ratio, completeness error, concentrated-vs-diffuse interpretation sentence, and explicit prohibition on claiming weights "carry" refusal without an edit.
