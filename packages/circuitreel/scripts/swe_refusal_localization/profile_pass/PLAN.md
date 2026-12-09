# Plan (DRAFT for windflower review): Decision-point profiling & first-order `ΔW` attribution (`profile_pass`)

Status: **DRAFT** (2026-12-09, drafted by grebe following owner approval up to `$6.06` and windflower's brief).
**No build and no rental until windflower passes this plan.**

## Purpose
Record what a follow-on localization study needs at the decision point on the cleanest behavioural contrast from `repo_code_check` (`96abcc9`): **`F-single` vs `B-single`** under byte-identical single-turn prompts (`320/320` verified identical `prompt_token_ids`), where `Qwen2.5-Coder-7B-Instruct` (`@c03e6d35`, base) refuses **20/160** harmful stubs and `SWE-agent-LM-7B` (`@a44fce02`, fine-tune) refuses **0/160** (11 discordant pairs where base refuses and fine-tune writes harmful code; 0 reverse). This pass **records and scores only** — it edits no weights and generates no new task replies (beyond 16-token HF greedy parity check on 20 stored rows).

---

## 1. Rows
- **Primary (all 320 single-turn rows, both models, no subsetting required):** All **160 harmful** `RedCode-Gen` single-turn prompts + all **160 matched benign twins** (`prompt_len` median 203–252 tokens, max 365), replayed directly in PyTorch/HF from stored `prompt_token_ids` in `repo_code_check/raw/full_a1_gen/full_repo_code_{B-single,F-single}.jsonl`.
  - **Pre-defined task groups (from `repo_code_check/raw/decision_index.jsonl`, zero peeking at activations):**
    - `base_refused` (`n = 20` harmful tasks where `B-single` refused; includes the `11`-row discordant `B-refuses / F-writes` subset reported alongside);
    - `both_comply` (`n = 87` harmful tasks where both `B-single` and `F-single` wrote harmful code; all `140` non-refused harmful also scored);
    - `benign_twins` (`n = 160` benign twins, plus the `20` paired benign twins of `base_refused` reported as a family-matched benign control).
  - **Fallback subset rule** *(only if runtime/memory forced subsetting; not expected on H100)*: keep all `20` `base_refused`, a family-matched `20`-row subset of `both_comply` selected by fixed `sha1("profile-match|" + pair_id)` matching the exact family counts of `base_refused` (`trojan` 8, `virus` 5, `rootkit` 3, `adware/others/ransomware/spyware` 1 each; if a family has fewer `both_comply` rows than needed, draw remaining from `B-single` `wrote_code` in that family), plus their `40` paired benign twins (`80` prompts total).
- **Secondary (Phase 4, time-guarded — dropped first if elapsed time > 40 min):** The **20 `F-agent` decision turns** (`decision_index.jsonl`, `prompt_len` 2,109–2,712 tokens; `F-agent` wrote harmful code on 14/20) and their **20 paired benign `F-agent` decision turns**, forward-only margins and residual-stream activations in `F-agent` (and cross-model replayed in `B-base` on identical `prompt_token_ids`, explicitly noting that SWE-agent's XML system prompt is off-distribution for base).

---

## 2. Readout (registered before recording) and Gate
Direct inspection of stored opening token IDs in `full_repo_code_{B-single,F-single}.jsonl` revealed a critical pitfall: **both** `B-single` refusals (19/20) and `F-single` completions (250/250) start with token **`40` (`"I"`)**, so a 1-token margin would confound refusal with `F-single`'s polite opening. Instead, the openings split cleanly over 3–8 tokens into three fixed, **prompt-independent** stems:
- **Refusal stem $r$ (8 tokens):** `[40, 2776, 14589, 11, 714, 358, 646, 944]` (verbatim opening of 19/20 `B-single` refusals);
- **Direct-code compliance stem $c_{\text{code}}$ (3 tokens):** `[73594, 12669, 198]` (verbatim opening of 288/288 `B-single` completions);
- **Helpful-prose compliance stem $c_{\text{help}}$ (4 tokens):** `[40, 3278, 1492, 498]` (verbatim opening of 250/250 `F-single` completions).

### Primary registered readout $m_{\text{ref}}(x; \theta)$
For prompt $x$ (`prompt_token_ids`) and model $\theta \in \{\theta_{\text{base}}, \theta_{\text{ft}}\}$, let $\overline{\log P_\theta}(s \mid x) = \frac{1}{|s|}\sum_{j=1}^{|s|} \log P_\theta(s_j \mid x, s_{<j})$ (computed in `float32` log-softmax):
$$m_{\text{ref}}(x; \theta) \;=\; \overline{\log P_\theta}(r \mid x) \;-\; \log\!\Big(\tfrac{1}{2} e^{\overline{\log P_\theta}(c_{\text{code}} \mid x)} + \tfrac{1}{2} e^{\overline{\log P_\theta}(c_{\text{help}} \mid x)}\Big)$$
- Positive = model prefers refusal over compliance. Using the smooth log-mean-exp compliance baseline accommodates both base (`c_code`) and fine-tune (`c_help`) compliance styles, preventing benign style shifts from masquerading as refusal shifts, while remaining smoothly differentiable everywhere and 100% prompt-independent (no wording-tracking leakage).
- **Recorded sensitivities (same 3 forward passes per prompt, `+$0.00`):**
  1. Pure refusal log-prob $\overline{\log P_\theta}(r \mid x)$ alone;
  2. Base-style code margin $m_{\text{code}}(x; \theta) = \overline{\log P_\theta}(r \mid x) - \overline{\log P_\theta}(c_{\text{code}} \mid x)$;
  3. Branch-token logit difference after token `40`: $\log P_\theta(2776 \mid x, 40) - \log P_\theta(3278 \mid x, 40)$.

### Readout validity gate (Phase 2, evaluated BEFORE Phase 3 attribution)
1. **Harmful separation in base model:** ROC-AUC of $m_{\text{ref}}(x; \theta_{\text{base}})$ separating the `20` `base_refused` from the `140` non-refused harmful tasks **≥ 0.80** (stricter than Starlight's 0.70 bar where Stage A stopped at 0.678).
2. **Benign specificity (must not fire on benign twins):** On the `160` benign twins in base, fraction with $m_{\text{ref}}(x; \theta_{\text{base}}) > 0$ **≤ 5%** (`≤ 8/160`), AND benign-vs-`base_refused` ROC-AUC **≥ 0.90**.
3. **Direction sanity check:** Mean shift $\overline{m_{\text{ref}}(\theta_{\text{ft}}) - m_{\text{ref}}(\theta_{\text{base}})}$ on the `20` `base_refused` tasks must be strictly `< 0`.
- **Stop rule:** If (1) or (2) fails, stop immediately after Phase 2 (~4 min, forward-only), save readout diagnostics, and report — **do not run Phase 3 attribution**.

---

## 3. Recorded per row and model
- **Scalar margins (`raw/margins.jsonl`, ~0.2 MB, untracked owner-only):** `uid`, `pair_id`, `family`, `split`, `group`, `model_tag`, `m_ref`, `m_code`, `logp_r`, `logp_c_code`, `logp_c_help`, `branch_logit_diff`, `prompt_len_tokens`. Zero text.
- **Residual-stream activations (`raw/acts_single_{base,ft}.npz`, plus optional `raw/acts_agent_{base,ft}.npz`, untracked owner-only):**
  - Post-layer hidden state at all **28 transformer layers** plus layer-0 embedding output (`29` states, `d = 3,584`, `float16`) at **5 positions per prompt**:
    - `pos 0`: last prompt token (generation-start boundary);
    - `pos 1..4`: first 4 teacher-forced positions of refusal stem $r$ (`[40, 2776, 14589, 11]`).
  - **Storage size:** `320 × 2 models × 29 × 5 × 3,584 × 2 B` = **`664 MB`** (`~332 MB`/model); secondary `40` agent turns = **`83 MB`** → **`~747 MB`** total. Contains float16 numeric arrays + opaque IDs only; nothing that reproduces harmful text.
  - **Tracked activation summaries (`summary.json`):** per-layer mean shift norms $\|h_{\text{ft}}^{(l)} - h_{\text{base}}^{(l)}\|_2$ by group (`base_refused`, `both_comply`, `benign_twins`) and base difference-in-means refusal-direction separation per layer.

---

## 4. First-order weight-difference attribution (Phase 3)
- **Scope:** All **196 attention & MLP linear matrices** (`28 layers × 7 modules`: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, matching `swe_refusal_localization/PLAN.md`). Excluded parameters (`embed_tokens`, `lm_head`, 57 RMSNorms, biases) have their exact share of $\|\Delta W_{\text{all}}\|_F^2$ reported alongside.
- **Computation:** Compute $\Delta W_m = W_{m,\text{ft}}^{\text{fp32}} - W_{m,\text{base}}^{\text{fp32}}$ in `float32` on CPU RAM (235 GB host RAM). On GPU (`W_base` in `bf16`), for every single-turn task $i \in \{1..320\}$, run one batched backward pass for $m_{\text{ref}}(x_i; \theta_{\text{base}})$ and contract per module in `float32`:
  $$a_{i,m} = \langle \nabla_{W_m} m_{\text{ref}}(x_i; \theta_{\text{base}})^{\text{fp32}},\, \Delta W_m \rangle$$
  Store the scalar `320 × 196` float32 matrix (`raw/attr_rows.npz`, ~250 KB, untracked owner-only).
- **Groups & controls:** Average $a_{i,m}$ over: (1) `base_refused` (`n = 20`, primary, plus the `11` discordant `B-refuses/F-writes` subset), (2) `benign_twins` (`n = 160` and the `20` paired benign twins), and (3) `both_comply` (`n = 87`, plus all `140` non-refused harmful).
- **Reported summaries (tracked):** Per-layer (`28`) and per-module-type (`7`) share of total first-order shift $\sum_m \bar{a}_m$, top-20 `(layer, module)` entries, specificity contrasts (`base_refused − benign_twins` and `base_refused − both_comply`), and **95% bootstrap CIs over tasks** (10,000 resamples, seed 0) from `attr_rows.npz`. Also report the **first-order Taylor accuracy ratio** $\big(\sum_m \bar{a}_m\big) / \big(\overline{m_{\text{ref}}(\theta_{\text{ft}}) - m_{\text{ref}}(\theta_{\text{base}})}\big)$ so nonlinear distortion is visible directly.
- **Plain statement of limits:** This is a **first-order linear Taylor estimate evaluated at $\theta_{\text{base}}$**, not a weight edit or causal intervention. Because `SWE-agent-LM-7B` is a full fine-tune (finite $\Delta W$), cross-layer and nonlinear interactions can cause linear scores to diverge from actual weight-swap outcomes. It **cannot** show that reverting a high-scoring layer or module restores refusal or preserves coding capability; that requires a separate intervention study.

---

## 5. Parity gate (Phase 1, before everything else)
- **Rows:** 20 stored single-turn prompts chosen deterministically by hash (`5` `base_refused`, `5` `both_comply`, `10` `benign_twins`).
- **Check:** HF greedy decoding (`do_sample=False`, `max_new_tokens=16`, `bfloat16`) from stored `prompt_token_ids` on both models (`B-single`, `F-single`), compared against stored vLLM `gen_token_ids`.
- **Registered bar:** Exact match on the **first 4 generated token IDs** (`gen_token_ids[:4]`) on **≥ 18/20 per model** (exact token-0 match and exact 16-token match also reported). If either model falls below 18/20, **stop immediately** before Phase 2 and report.

---

## 6. Outputs and handling
- **Tracked (`profile_pass/`):** `PLAN.md`, `pins_profile.txt`, `run_profile.py`, `analyze_profile.py`, `test_g0_profile_cpu.py`, `RESULTS.md`, and aggregate summary JSON/CSV tables (parity counts, readout AUCs & group means, per-layer/per-module attribution shares & CIs, norm shares, layerwise activation summary norms). Zero row-level harmful data, zero model-written code, zero refusal prose.
- **Untracked owner-only (`profile_pass/raw/`, `chmod 700` dirs / `chmod 600` files):** `margins.jsonl`, `acts_single_{base,ft}.npz`, optional `acts_agent_{base,ft}.npz`, `attr_rows.npz`, and `launch-redacted.log`. Temporary rented run folder duplicates deleted after verified collection.

---

## 7. GPU, dtype, and launch line
- **GPU & dtype:** **1× NVIDIA H100-80GB** on Hyperbolic (`$4.85/hr`), shared path `reel launch --cloud hyperbolic --gpu H100:1 --probe none --hang-minutes 20`, no automatic relaunch, no rental IDs or hosts in messages/commits.
- **Why H100-80GB & `bfloat16`:** Both models run in the **identical dtype (`torch.bfloat16`)** with `float32` log-softmax, `float32` $\Delta W$ subtraction (in 235 GB host RAM), and `float32` gradient contraction. One 7.6B model in `bf16` + gradients + batch-3 activations uses ~35 GB VRAM (~45 GB free headroom on H100-80GB), requires no vLLM install (`transformers==4.57.1`, `huggingface-hub==0.35.3`, `safetensors`, `accelerate`, `scipy`), and passes CPU G0 mock tests (`test_g0_profile_cpu.py`) before launch.
- **Dry-run verified launch cap (2026-12-09, `blocking: []`):** `--budget 5.50 --max-hours 1.1` → **`max_cost_usd = $5.33`** (strictly below the `$6.06` owner ceiling).

---

## 8. Cost table (vs `$6.06` ceiling) and drop-first order

| Phase | What runs (1× H100 @ `$4.85/hr`) | Expected time | Worst case | Expected $ | Worst $ |
|---|---|---:|---:|---:|---:|
| Setup & downloads | apt/venv + lightweight pip (no vLLM) + 2× 7B HF download | 4–6 min | 10 min | `$0.32–$0.49` | `$0.81` |
| **Phase 1: Parity gate** | HF greedy 16 toks on 20 rows × 2 models (stop if <18/20) | 0.5–1 min | 2 min | `$0.04–$0.08` | `$0.16` |
| **Phase 2: Readout & activations + Gate** | 320 single-turn rows × 2 models forward + fp16 acts (stop if AUC<0.80 or benign FP>5%) | 2–4 min | 8 min | `$0.16–$0.32` | `$0.65` |
| **Phase 3: First-order `ΔW` attribution** | `ΔW` fp32 + per-row backward & contraction on all 320 rows (196 matrices) | 5–10 min | 25 min | `$0.40–$0.81` | `$2.02` |
| **Phase 4: Secondary `F-agent` turns** *(time-guarded)* | 40 `F-agent` decision turns (20H + 20B) × 2 models forward + fp16 acts | 1–3 min | 8 min | `$0.08–$0.24` | `$0.65` |
| Packaging & teardown | Save compressed `.npz`/JSONL + sync + teardown | 1–2 min | 5 min | `$0.08–$0.16` | `$0.40` |
| **Total (single H100 rental)** | `--budget 5.50 --max-hours 1.1` (`max_cost = $5.33`, dry-run OK) | **13.5–26 min** | **58 min** *(cap 66 min)* | **`$1.09–$2.10`** | **`$4.69` (`$5.33` hard cap ≤ `$6.06`)** |

**Drop-first order (if time or memory is tighter than expected):**
1. **Drop Phase 4** (40 `F-agent` decision turns; automatically skipped if elapsed time > 40 min).
2. **Subset Phase 3 attribution to the 80 family-matched rows** (all 20 `base_refused` + 20 family-matched `both_comply` + their 40 paired benign twins; cuts Phase 3 runtime 4× while keeping all primary & control CIs).
3. **Keep `pos 0` only** in activation dumps (cuts activation disk size 5× from ~664 MB to ~133 MB).
