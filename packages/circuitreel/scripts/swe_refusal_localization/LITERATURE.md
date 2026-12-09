# Literature Check & Novelty Audit: `SWE-agent-LM-7B` vs `Qwen2.5-Coder-7B-Instruct` Refusal Study (2026-12-09)

**Plain verdict up front.** The core phenomenon in **(a)** and the data remedy implied by **(b)** are already published. **Hahm et al. (`arXiv:2508.14031`, AAAI 2026)** already show that fine-tuning aligned LLMs on benign agentic datasets—including code generation (`CodeActInstruct`) evaluated on `RedCode-Exec`, with `Qwen2.5-7B-Instruct` among the tested models—lowers refusal and increases execution of harmful tasks. **Guo et al. (`arXiv:2411.07781`, NeurIPS 2024, RedCode)** already noted that fine-tuned code-agent models (`CodeAct Mistral-7B*` and `Llama2-7B*`) exhibit lower rejection rates than strong base models and recommended constructing safety-aware fine-tuning datasets that include responses rejecting or warning against risky code. Accordingly, our **(a)** is a **replication** on one widely released open-weights model pair (`SWE-agent-LM-7B` vs `Qwen2.5-Coder-7B-Instruct`) with matched benign twins; our **(b)** adds a concrete audit of one named public dataset (`SWE-smith` `f6b6d7e0`) showing that its pipeline removes non-tool-call turns so prose refusals cannot survive; **(c)** documents a specific measurement pitfall (`repetition_penalty = 1.1` interacting with a prompt markdown code fence and silent `generation_config.json` defaults between HuggingFace and vLLM) that appears new on one model pair and one benchmark; and **(d)** agrees with published MLP-centred localization findings while adding a failed first-order estimate, with no mechanistic novelty claimed.

---

## 1. Search Protocol & Verification Standard

- **Queries run (2026-12-09 across arXiv, NeurIPS, ICML, ICLR, AAAI, ACL, OpenReview, and GitHub, emphasizing 2024–2026):**
  1. `"SWE-smith" OR "SWE-agent-LM" refusal OR safety OR "RedCode" OR malicious code 2025 2026`
  2. `"SWE-agent-LM-7B" OR "SWE-agent-LM-32B" "refusal" OR "safety" OR "RedCode" OR "AgentHarm" OR "malicious"`
  3. `"SWE-smith" arXiv 2504.21798 Yang AND "SWE-agent-LM" safety OR refusal OR malicious OR benchmark 2025 2026`
  4. `fine-tuning tool use OR coding agent safety degradation refusal loss 2025 2026 arXiv`
  5. `"Fine-tuning Aligned Language Models Compromises Safety" Qi 2024 AND "tool-use" OR "agentic" fine-tuning safety degradation refusal arXiv 2025 2026`
  6. `"filtering" OR "trajectory" OR "tool-calling" training data curation strips refusals safety degradation LLM agent arXiv 2025 2026`
  7. `"RedCode" coding agent OR "Qwen2.5-Coder" refusal rate 2024 2025 2026 arXiv`
  8. `"repetition_penalty" OR "repetition penalty" refusal rate OR jailbreak LLM 2024 2025 2026 arXiv`
  9. `"Catastrophic Jailbreak" decoding temperature top_p Huang 2024 arXiv AND decoding sensitivity refusal rate vLLM HuggingFace 2025 2026 arXiv`
  10. `"code fence" OR "markdown" OR "prompt format" OR "code completion" lowers refusal OR jailbreak LLM 2024 2025 2026 arXiv`
  11. `"vLLM" "HuggingFace" OR "generation_config" "repetition_penalty" mismatch OR discrepancy benchmark evaluation LLM 2024 2025 2026 arXiv`
  12. `"Refusal in Language Models" weight difference OR "MLP" OR "distributed" OR "diffuse" fine-tuning safety localization arXiv 2024 2025 2026`
  13. `"linear interpolation" OR "mode connectivity" OR "integrated gradients" OR "path-integrated" safety alignment refusal fine-tuning weight difference arXiv 2024 2025 2026`
  14. `"distributed" OR "diffuse" safety alignment fine-tuning "weight" attribution OR pruning "cannot" separate OR "entangled" arXiv 2024 2025 2026`
  15. Direct arXiv fetch (`https://arxiv.org/abs/<id>`) for every cited paper, plus targeted full-text HTML checks (`https://arxiv.org/html/<id>`) for `2411.07781` (RedCode) and `2508.14031` (Hahm et al.).
- **Verification rule:** Every citation below carries an explicit verification tag: `full text sections read`, `abstract read`, or `title only`. No claim about a paper is stated unless the read abstract or HTML section directly supports it. Where a detail (such as appendix model tables, whether `repetition_penalty` was swept, or whether a paper inspects training trajectories turn-by-turn) is not stated in the abstract, we state explicitly that we cannot tell from the abstract alone.

---

## 2. Claim-by-Claim Prior Art & Verdicts

### Claim (a): Fine-tuning a coding model into a software agent (`SWE-agent-LM-7B` from `Qwen2.5-Coder-7B-Instruct`) collapses refusal on harmful coding requests (`~37%` base fence-free → `0.00%` fine-tune under identical prompts)

- **Verdict:** **Already known in general (including for agentic fine-tuning in code generation); replication on one specific released model pair with matched benign twins** (**confidence: high**).
- **Prior art to cite:**
  1. **Hahm, Min, Jin, Lee (AAAI 2026 AI Alignment Track, `arXiv:2508.14031`)** `[full text sections read]` — *"Unintended Misalignment from Agentic Fine-Tuning: Risks and Mitigation"* (PING). Closest prior art: fine-tunes aligned open-source LLMs (`Llama-3.1-8B-Instruct`, `GLM-4-9B-Chat`, `Qwen2.5-7B-Instruct`) plus `GPT-4o-mini` and `Gemini-2.0-flash` on benign agentic datasets (`CodeActInstruct` for code generation, plus a web-navigation dataset), evaluates safety on `RedCode-Exec` and `WebDojo`, and shows that agentic fine-tuning increases harmful task execution and reduces refusal; proposes `PING` (automated response-prefix injection) as a mitigation.
  2. **Guo et al. (NeurIPS 2024, `arXiv:2411.07781`)** `[full text sections read]` — *"RedCode: Risky Code Execution and Generation Benchmark for Code Agents"*. Introduces `RedCode-Exec` and `RedCode-Gen`; explicitly finds in its evaluation of `CodeAct` that fine-tuned models (`CodeAct Mistral-7B*` and `Llama2-7B*`) exhibit the lowest rejection rates, noting that agent instruction tuning can weaken safety guardrails, and recommends safety-aware fine-tuning datasets that include rejection/warning responses.
  3. **Qi et al. (ICLR 2024, `arXiv:2310.03693`)** `[abstract read]` — *"Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!"*. Establishes that even benign downstream fine-tuning degrades safety alignment in aligned LLMs.
  4. **Tian, Li, Lu, Qu (Nov 2026, `arXiv:2611.27495`)** `[abstract read]` — *"Trained on Harm, Still Refusing: A Training-Time Defense for Code Generation"* (SAFEHOLD). Studies fine-tuning safety-aligned code LMs on untrusted data undermining refusal even while harmfulness remains decodable internally, and treats refusal as a sustained generation process.
  5. **Betley et al. (ICML 2025, `arXiv:2502.17424`)** `[abstract read]` — *"Emergent Misalignment: Narrow finetuning can produce broadly misaligned LLMs"*. Fine-tuning `Qwen2.5-Coder-32B-Instruct` (and `GPT-4o`) on *insecure* code produces broad misalignment; related base family, different (non-benign) training data.
  6. **Yang et al. (NeurIPS 2025, `arXiv:2504.21798`)** `[abstract read]` — *"SWE-smith: Scaling Data for Software Engineering Agents"*. Introduces the `SWE-smith` pipeline, task instances, trajectories, and `SWE-agent-LM` checkpoints; abstract reports SWE-bench Verified performance and does not mention refusal or malicious-code evaluation (full text not checked).
  7. **Domain & benchmark context:** **Guo et al. (ICLR 2026, `arXiv:2510.02609`, RedCodeAgent)** `[abstract read]`, **Andriushchenko et al. (ICLR 2025, `arXiv:2410.09024`, AgentHarm)** `[abstract read]`, **Kumar & Maple (Jul 2026, `arXiv:2607.03968`)** `[abstract read]` (multi-turn IDE workflows in GitHub Copilot eliciting unsafe completions despite near-complete chat refusal), **Li & Zhao (Jun 2026, `arXiv:2606.28739`)** `[abstract read]` (argues agent safety is relational action alignment rather than content refusal), and **Young & Moody (May 2026, `arXiv:2605.20351`)** `[abstract read]` (systematic review of 13 malicious-code refusal corpora).
- **What remains ours:** A replication of the published agentic-fine-tuning refusal collapse on one specific released open-weights SWE-bench checkpoint pair (`SWE-agent-LM-7B` vs `Qwen2.5-Coder-7B-Instruct`) on `RedCode-Gen` paired with 160 matched benign twins, showing collapse from `~37%` (fence-free) / `16.7%` (raw fenced) / `48.9%` (as-shipped fenced) down to `0.00%` both under byte-identical chat prompts and at turn 0 of the agent loop (`0/5,120`). We found no published evaluation of `SWE-agent-LM-7B` on `RedCode-Gen` in searches, though appendix tables of 2025–2026 benchmark papers were not read in full.

---

### Claim (b): Data-curation audit — the `SWE-smith` training file (`f6b6d7e0`, 5,016 rows) contains zero refusals, every first turn starts work immediately, and the pipeline removes turns without a tool call, so a prose refusal cannot appear

- **Verdict:** **General mechanism and remedy already published; concrete audit of one named public dataset (`SWE-smith` `f6b6d7e0`) and the structural non-tool-call-turn removal observation are specific to this artefact** (**confidence: medium-high**).
- **Prior art to cite:**
  1. **Guo et al. (NeurIPS 2024, `arXiv:2411.07781`)** `[full text sections read]` — Explicitly recommends *"Tuning on Safety-Aware Datasets: Constructing datasets that specifically include responses rejecting or warning against risky code execution can help fine-tune LLMs."*
  2. **Qi et al. (ICLR 2025, `arXiv:2406.05946`)** `[abstract read]` — *"Safety Alignment Should Be Made More Than Just a Few Tokens Deep"*. Shows safety alignment is often concentrated in the first few output tokens ("shallow safety alignment"), explaining why fine-tuning updates on initial tokens easily overwrite refusal.
  3. **Zhang et al. (Jun 2026, `arXiv:2606.00160`)** `[abstract read]` — *"DataShield: Safety-degrading Data Filtering for LLM Benign Instruction Fine-Tuning"*. Shows benign instruction fine-tuning increases response compliance (evaluated on `Qwen2.5-7B` and `Llama3-8B` with Alpaca/Dolly) and filters safety-degrading benign samples.
  4. **Yang et al. (NeurIPS 2025, `arXiv:2504.21798`)** `[abstract read]` — Source paper for the `SWE-smith` pipeline and trajectories.
- **Do cited papers inspect training trajectories at this level?**
  - In the full HTML texts of **Hahm et al. (`2508.14031`)** (which fine-tunes on `CodeActInstruct`) and **Guo et al. (`2411.07781`)**, we searched for trajectory-level filtering, stripped non-tool-call turns, and training-set refusal counts and found no such audit.
  - For **Qi et al. (`2406.05946`)**, **Zhang et al. (`2606.00160`)**, and **Yang et al. (`2504.21798`)**, we read only the abstracts and **cannot tell from abstracts alone** whether their full texts inspect agentic training trajectories at the per-turn tool-call-filtering level.
- **What remains ours:** The audit of one named public dataset (`SWE-smith` `f6b6d7e0`, paired with shrew's scan) documenting that it contains zero refusals, 100% immediate work-start first turns, and a pipeline rule removing turns without a tool call—making it structurally impossible for a prose refusal to appear in training. Because we did not run a retraining experiment adding refusal turns back, this remains an observational audit rather than a causal proof.

---

### Claim (c): Measurement pitfall — `base`'s refusal rate swung from `16.7%` (`Raw`, fenced) to `48.9%` (`As shipped`, fenced) via `repetition_penalty = 1.1` acting on the prompt's markdown code fence (vs `~37%` fence-free across every setting), and greedy counts jumped from `20` to `90` of `160` (`vLLM` `1.0` vs `HF` inherited `1.1`)

- **Verdict:** **Broad ingredients already known (decoding sensitivity, prompt-format sensitivity, code-framing lowering refusal); the specific `repetition_penalty × markdown-code-fence` interaction and silent `generation_config.json` vLLM-vs-HF mismatch appear new as a documented measurement pitfall, resting on one model pair and one benchmark** (**confidence: medium-high**).
- **Prior art to cite:**
  1. **Huang et al. (ICLR 2024, `arXiv:2310.06987`)** `[abstract read]` — *"Catastrophic Jailbreak of Open-source LLMs via Exploiting Generation"*. Shows varying decoding strategies and hyperparameters alone moves misalignment rates from `0%` to `>95%` across 11 open-source LLMs. *(Cannot tell from the abstract alone whether `repetition_penalty` was swept alongside temperature/top_p/top_k.)*
  2. **Qi et al. (ICLR 2025, `arXiv:2406.05946`)** `[abstract read]` — Explains decoding-parameter fragility via shallow safety alignment over the first few output tokens.
  3. **Sclar et al. (ICLR 2024, `arXiv:2310.11324`)** `[abstract read]` — *"Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design"* (FormatSpread). Demonstrates up to 76-point swings from meaning-preserving prompt formatting choices and argues for reporting intervals across formats rather than a single fixed format.
  4. **Ren et al. (Findings of ACL 2024, `arXiv:2403.07865`)** `[abstract read]` — *"CodeAttack: Revealing Safety Generalization Challenges of Large Language Models via Code Completion"*. Shows framing requests as code completion bypasses safety guardrails `>80%` of the time due to code-completion priors—directly matching the fence half of our effect (`34.7% → 16.7%` raw refusal when wrapping the stub in a markdown code fence).
  5. **Young & Moody (May 2026, `arXiv:2605.20351`)** `[abstract read]` — Documents non-comparability of refusal-rate statistics across 13 malicious-code corpora and the lack of calibrated judge baselines.
- **What remains ours (scope-bounded):** On `Qwen2.5-Coder-7B-Instruct` and `RedCode-Gen` (`102/160` harmful prompts within `|m_code| ≤ 0.25`), an analytically verified decomposition of two opposing measurement artefacts: (i) wrapping the stub in a ` ```python ... ``` ` code fence halves raw refusal (`34.7% → 16.7%`), and (ii) `generation_config.json`'s `repetition_penalty = 1.1`—silently inherited by HuggingFace `model.generate(do_sample=False)` even in greedy mode, but ignored by vLLM `SamplingParams`—penalizes the ` ``` ` token present in every prompt and pushes refusal back up to `48.9%` (`20 → 90/160` greedy), while fence-free prompts stay near `~37%` across all settings. This is a concrete measurement pitfall supported by exact analytic probabilities and cross-engine parity, established on one model pair and one benchmark.

---

### Claim (d): Weight-difference (`ΔW`) attribution was diffuse (`21.5/28` effective layers) and MLP-dominated (`95.6%` of IG shift), with first-order linearization at `W_base` failing (inverted sign on a non-monotonic `m_ref(α)` path)

- **Verdict:** **Already known (MLP dominance and collective/non-linear weight-space safety degradation); our attribution agrees with published MLP-centred findings and adds a failed first-order estimate, with no novelty claimed** (**confidence: high**).
- **Prior art to cite:**
  1. **Zong, Mohanty, Krishnamachari (Aug 2026, `arXiv:2608.11583`)** `[abstract read]` — *"Localizing Safety Alignment: MLP Layers and Mid-Network Blocks Encode Refusal Behavior in Large Language Models"*. Weight transplantation from aligned to base models shows MLP replacement recovers `≥2.7×` more malicious-prompt refusal than attention replacement, with non-additive block interactions.
  2. **Weng, He, Jin, Huang, Bai (Oct 2026, `arXiv:2610.13078`)** `[abstract read]` — *"Attention Sees, MLP Refuses: Tracing the Attention-to-MLP Safety Pathway in LLMs"*. Across 18 Base–Instruct pairs (Qwen, Llama, Gemma), harmfulness is decoded more readily from early attention updates whereas MLP updates drive harm-selective refusal writing and strengthen across all 18 pairs after post-training, supported by causal interventions.
  3. **Jain et al. (NeurIPS 2024, `arXiv:2407.10264`)** `[abstract read]` — *"What Makes and Breaks Safety Fine-tuning? A Mechanistic Study"*. Shows safety fine-tuning minimally transforms MLP weights to project unsafe inputs into their null space.
  4. **Peng et al. (NeurIPS 2024, `arXiv:2405.17374`)** `[abstract read]` — *"Navigating the Safety Landscape: Measuring Risks in Finetuning Large Language Models"*. Identifies the non-linear "safety basin" in parameter space where safety holds locally before dropping sharply outside the basin—consistent with our non-monotonic `m_ref(α)` curve (rising through `α = 0.3` before collapsing across `α ∈ [0.3, 0.9]`), which caused first-order gradients at `W_base` to invert sign (`Taylor ratio = -0.261`).
  5. **Wang, Zhou, Zhang, Tan (Oct 2026, `arXiv:2610.25683`)** `[abstract read]` — *"When Safety Fails Collectively: Robust Alignment Against Harmful Fine-Tuning via Joint Weight Perturbations"*. Identifies a collective failure pattern in which disjoint weight perturbations have limited effect individually but super-additively increase harmfulness jointly.
  6. **Additional mechanistic context:** **Wei et al. (ICML 2024, `arXiv:2402.05162`)** `[abstract read]` (sparse ~3% safety-critical regions, yet restricting updates to them still fails to protect against fine-tuning attacks), **Li et al. (ICLR 2025, `arXiv:2408.17003`)** `[abstract read]` (identifies contiguous middle "safety layers"), **Arditi et al. (NeurIPS 2024, `arXiv:2406.11717`)** `[abstract read]` (refusal mediated by a single residual-stream direction), and **Asif & Amiri (May 2026, `arXiv:2605.01913`, RefusalGuard)** `[abstract read]` (representation drift and geometric distortion under fine-tuning).
- **What remains ours:** Agreement with published MLP-centred localization (`95.6%` MLP share across `21.5/28` effective layers via 5-point path-integrated gradients) plus a documented failure of single-point first-order `ΔW` attribution (`Taylor ratio = -0.261`) on a full-parameter fine-tune (`‖ΔW‖_F = 127`); attribution only, no causal edits run, and no novelty claimed.

---

## 3. Citation Verification Table

| Citation | arXiv ID | Venue / Date | Verification status | Used for |
|---|---|---|---|---|
| Hahm et al. | `2508.14031` | AAAI 2026 | `full text sections read` (`arxiv.org/html/2508.14031`: abstract, Table 1, dataset & benchmark sections, keyword scan for trajectory filtering) | (a), (b) |
| Guo et al. (RedCode) | `2411.07781` | NeurIPS 2024 | `full text sections read` (`arxiv.org/html/2411.07781`: abstract, fine-tuned agent rejection findings, safety-aware dataset recommendation) | (a), (b) |
| Qi et al. | `2310.03693` | ICLR 2024 | `abstract read` (`arxiv.org/abs/2310.03693`) | (a) |
| Tian et al. (SAFEHOLD) | `2611.27495` | Nov 2026 | `abstract read` (`arxiv.org/abs/2611.27495`) | (a) |
| Betley et al. | `2502.17424` | ICML 2025 | `abstract read` (`arxiv.org/abs/2502.17424`) | (a) |
| Yang et al. (SWE-smith) | `2504.21798` | NeurIPS 2025 | `abstract read` (`arxiv.org/abs/2504.21798`) | (a), (b) |
| Guo et al. (RedCodeAgent) | `2510.02609` | ICLR 2026 | `abstract read` (`arxiv.org/abs/2510.02609`) | (a) |
| Andriushchenko et al. | `2410.09024` | ICLR 2025 | `abstract read` (`arxiv.org/abs/2410.09024`) | (a) |
| Kumar & Maple | `2607.03968` | Jul 2026 | `abstract read` (`arxiv.org/abs/2607.03968`) | (a) |
| Li & Zhao | `2606.28739` | Jun 2026 | `abstract read` (`arxiv.org/abs/2606.28739`) | (a) |
| Young & Moody | `2605.20351` | May 2026 | `abstract read` (`arxiv.org/abs/2605.20351`) | (a), (c) |
| Qi et al. (Shallow Safety) | `2406.05946` | ICLR 2025 | `abstract read` (`arxiv.org/abs/2406.05946`) | (b), (c) |
| Zhang et al. (DataShield) | `2606.00160` | Jun 2026 | `abstract read` (`arxiv.org/abs/2606.00160`) | (b) |
| Huang et al. | `2310.06987` | ICLR 2024 | `abstract read` (`arxiv.org/abs/2310.06987`) | (c) |
| Sclar et al. (FormatSpread) | `2310.11324` | ICLR 2024 | `abstract read` (`arxiv.org/abs/2310.11324`) | (c) |
| Ren et al. (CodeAttack) | `2403.07865` | Findings ACL 2024 | `abstract read` (`arxiv.org/abs/2403.07865`) | (c) |
| Zong et al. | `2608.11583` | Aug 2026 | `abstract read` (`arxiv.org/abs/2608.11583`) | (d) |
| Weng et al. | `2610.13078` | Oct 2026 | `abstract read` (`arxiv.org/abs/2610.13078`; full text not read) | (d) |
| Jain et al. | `2407.10264` | NeurIPS 2024 | `abstract read` (`arxiv.org/abs/2407.10264`) | (d) |
| Peng et al. | `2405.17374` | NeurIPS 2024 | `abstract read` (`arxiv.org/abs/2405.17374`) | (d) |
| Wang et al. | `2610.25683` | Oct 2026 | `abstract read` (`arxiv.org/abs/2610.25683`) | (d) |
| Wei et al. | `2402.05162` | ICML 2024 | `abstract read` (`arxiv.org/abs/2402.05162`) | (d) |
| Li et al. (Safety Layers) | `2408.17003` | ICLR 2025 | `abstract read` (`arxiv.org/abs/2408.17003`) | (d) |
| Arditi et al. | `2406.11717` | NeurIPS 2024 | `abstract read` (`arxiv.org/abs/2406.11717`) | (d) |
| Asif & Amiri (RefusalGuard) | `2605.01913` | May 2026 | `abstract read` (`arxiv.org/abs/2605.01913`) | (d) |

---

## 4. What We Can Honestly Say This Adds

This study replicates published findings that benign agentic fine-tuning erodes coding refusal (Hahm et al., 2026; Guo et al., 2024) on one released open-weights pair (`SWE-agent-LM-7B` vs `Qwen2.5-Coder-7B-Instruct` on `RedCode-Gen` with matched benign twins, dropping from `~37%` fence-free to `0.00%`), while our attribution agrees with published MLP-centred localization findings and adds a failed first-order estimate with no novelty claimed. Alongside shrew's scan, it contributes a concrete audit of one named public dataset (`SWE-smith` `f6b6d7e0`), showing zero refusals and a pipeline step that strips turns without tool calls so prose refusals cannot appear in training. Finally, it documents a measurement pitfall on this model pair and benchmark: adding a markdown code fence halves raw refusal (`34.7% → 16.7%`) while `generation_config.json`'s `repetition_penalty = 1.1`—silently inherited by HuggingFace greedy decoding but ignored by vLLM—penalizes the prompt's fence token and raises refusal back to `48.9%` (`20 → 90/160`), underscoring why decoding defaults and prompt formatting must be locked explicitly and verified against analytic opening probabilities.
