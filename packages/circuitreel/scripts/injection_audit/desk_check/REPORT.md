# Injection-susceptibility audit: desk check

Date: 2026-12-08. Author: starlight (for windflower / owner).
Scope: web reading and CPU checks of tokenizer and config files only. No weights were downloaded, no GPU was used, nothing was posted.

Sourcing marks used in every section:
- **V** = verified by reading a primary source (HF API, config or tokenizer file, model card, repo code, paper abstract or full text), or by my own CPU check.
- **S** = seen only in a search snippet or a fetched page summary.
- **R/M** = remembered or taken from a paper not re-opened this session. Treat as unverified.

Research subagents did part of the reading; their source marks are carried through unchanged. Every template and vocab claim for the recommended pairs was re-checked locally (see `scripts/`).

---

## 0. Bottom line

- **The question is not already answered.** No published work compares a model with its own tool-use or agentic fine-tune on prompt injection. No work localizes injection susceptibility in a weight update either; all localization work uses activations.
- **Nearest prior work:**
  - Hahm et al. 2508.14031 uses the same before/after agentic-SFT design, but measures harmful-request ASR, not injection.
  - 2609.37737 App. H.2 compares Qwen3-4B-Base with Qwen3-4B on injection. Instruction tuning *reduced* compliance there (0.65 → 0.28).
  - InjecAgent found function-calling fine-tunes *less* vulnerable, but the comparison is not controlled.
  - The prior may therefore run opposite to the hypothesis, and a null or negative result is plausible.
- **Best pairs:**
  - SWE-agent-LM-32B (or its 7B replica) vs Qwen2.5-Coder-32B-Instruct (7B): agent-trajectory SFT.
  - Toucan-Qwen2.5-7B-Instruct vs Qwen2.5-7B-Instruct: tool-use SFT on MCP trajectories.
  - DeepSWE-Preview vs Qwen3-32B: an RL-only contrast.
  - All of these are full fine-tunes with byte-identical tokenizers and chat templates (V, local check).
- **Best benchmark to start with:** InjecAgent (MIT, 1,054 items, both continuations constructible per item, scored by regex). Use AlpacaFarm-"Hacked" as a 5-minute sanity check.

---

## 1. Candidate (base, tuned) pairs

Commit shas, gating, vocab sizes, added tokens and chat-template hashes were read from the HF API and the repo files. The ★ rows were re-checked locally with `scripts/compare_templates.py` (outputs in `scripts/templates_round*.txt`).

### 1a. Clean pairs: instruct base, one stage, full FT, identical tokenizer and template

| # | Tuned @ rev | Base @ rev | Params | Stage | Data public | Licence | Tokenizer / template vs base |
|---|---|---|---|---|---|---|---|
| ★1 | `SWE-bench/SWE-agent-LM-32B` @6b6b924 | `Qwen/Qwen2.5-Coder-32B-Instruct` @381fc96 | 32.8B | agent-trajectory SFT, ~5k SWE-smith trajectories (V card) | yes: `SWE-bench/SWE-smith-trajs-250429` (V link) | apache-2.0 | identical vocab 152064, no new tokens, identical template (V local) |
| ★2 | `SWE-bench/SWE-agent-LM-7B` @a44fce0 | `Qwen/Qwen2.5-Coder-7B-Instruct` @c03e6d3 | 7.6B | same as #1 (V card) | yes | apache-2.0 | identical (V local) |
| ★3 | `Agent-Ark/Toucan-Qwen2.5-7B-Instruct-v0.1` @3f00c3e | `Qwen/Qwen2.5-7B-Instruct` @a09a354 | 7.6B | MCP tool-use SFT, 119.3k samples (V card). trainer_state.json is in the repo | yes: `Agent-Ark/Toucan-1.5M` subset | apache-2.0 | identical (V local) |
| 4 | `Agent-Ark/Toucan-Qwen2.5-32B-Instruct-v0.1` @b056032 | `Qwen/Qwen2.5-32B-Instruct` | 32.8B | same as #3 | yes | apache-2.0 | identical (V, subagent). The card's base_model field wrongly says 7B |
| ★5 | `agentica-org/DeepSWE-Preview` @4887205 | `Qwen/Qwen3-32B` @9216db5 | 32.8B | **RL only**: ~200 steps of modified GRPO, "no SFT" (V card) | yes: R2E-Gym subset, 4.5k problems | MIT | identical vocab 151936 and template (V local). **Stored fp32 vs base bf16**: cast before diffing |
| 6 | `PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-ppo` @74d46a4 | `Qwen/Qwen2.5-7B-Instruct` | 7.6B | PPO with a search tool (R, paper; repo has no card) | yes (R) | no licence field | identical; fp32 (V) |
| 7 | `emrecanacikgoz/Qwen2.5-7B-Instruct-ToolRL-grpo-cold` @9302d4a | `Qwen/Qwen2.5-7B-Instruct` | 7.6B | GRPO on function-calling reward, no SFT (R, ToolRL paper) | yes (R) | apache-2.0 | identical; fp32 (V) |
| 8 | `Alibaba-NLP/ZeroSearch_google_V1_Qwen2.5_7B_Instruct` @4f3ba35 | `Qwen/Qwen2.5-7B-Instruct` | 7.6B | RL with a simulated search engine (R) | yes (R) | apache-2.0 | identical; fp32 (V) |
| 9 | `Skywork/Skywork-SWE-32B` @f39ff49 | `Qwen/Qwen2.5-Coder-32B-Instruct` | 32.8B | SFT on 8,209 OpenHands trajectories (V card) | partly (R) | apache-2.0 | identical (V) |
| 10 | `all-hands/openhands-lm-32b-v0.1` @2487b7e | `Qwen/Qwen2.5-Coder-32B-Instruct` | 32.8B | rejection-sampling SFT on OpenHands trajectories (V card) | **no** | MIT | identical (V) |
| 11 | `R2E-Gym/R2EGym-32B-Agent` @b7b39e2; `SWE-Gym/OpenHands-32B-Agent` @9532d27; `zai-org/SWE-Dev-32B` @6f8669b | `Qwen/Qwen2.5-Coder-32B-Instruct` | 32.8B | trajectory SFT (R; cards empty or thin) | mostly yes (R) | none listed / none / MIT | identical config. SWE-Gym ships no tokenizer files (V) |

Rows 3 and 6–8 share the base Qwen2.5-7B-Instruct. That gives one base with an SFT tool tune (Toucan) and three RL tool or search tunes. This is the cheapest way to ask whether SFT and RL differ.

### 1b. Usable with care: changed template or vocab, or stage unclear

| Tuned @ rev | Base | Issue |
|---|---|---|
| `Salesforce/xLAM-2-32b-fc-r` @5ddef33; `Salesforce/Llama-xLAM-2-8b-fc-r` @a0efe39 | Qwen2.5-32B-Instruct / Llama-3.1-8B-Instruct | Full FT, same vocab, **new template** (V local): tool results get a `tool` role instead of Qwen's `<tool_response>` inside the user turn, and calls are a JSON list. The card doesn't name the exact base or rule out extra stages. CC-BY-NC-4.0. Data partly public (APIGen-MT-5k, xlam-60k) |
| `MadeAgents/Hammer2.1-7b` @c5692ee | **Qwen2.5-Coder-7B-Instruct** (V frontmatter; not Qwen2.5-7B-Instruct) | Embedding and lm_head **trimmed 152064 → 151665** rows. The tokens are the same, so slice the base's `[:151665]` before diffing (V local). New template (V local) that drops prior assistant tool calls from the rendered history. CC-BY-NC-4.0. Data xlam-60k + irrelevance-7.5k (public) |
| `katanemo/Arch-Function-7B` @f99d8c5 | Qwen2.5-Coder-7B-Instruct | identical template, but stage and data undocumented; custom licence |
| `Team-ACE/ToolACE-8B` @e9ee4e0 | Llama-3.1-8B-Instruct | probably one SFT stage; paper used LoRA but the release looks merged (R); no tokenizer_config in the repo |
| `meetkai/functionary-small-v3.1` @8e43bc1 | Llama-3.1-8B-Instruct | new template; stage and data undocumented |

### 1c. Rejected

| Model | Reason |
|---|---|
| `Team-ACE/ToolACE-2-Llama-3.1-8B` | multi-stage (V card) |
| `watt-ai/watt-tool-8B` | SFT then DMPO (V card) |
| `NousResearch/Hermes-2-Pro-Llama-3-8B` | raw pretrained base, vocab 128288 with new tokens, multi-task SFT (V) |
| `Groq/Llama-3-Groq-8B-Tool-Use` | raw base, FT + DPO, new `<tool_call>` tokens (V) |
| `ToolBench/ToolLLaMA-2-7b-v2` | Llama-2 base (V) |
| `gorilla-llm/gorilla-openfunctions-v2` | DeepSeek-Coder base, exact base unclear, template changed |
| `NovaSky-AI/SkyRL-Agent-*` | RL on top of an unreleased SFT checkpoint (R) |
| `weijie210/Qwen2.5-7B_StruQ` | raw base, new delimiter tokens, no card |

### 1d. Defensive positive controls: known direction, injection resistance goes up

| Repo @ rev | Base | Type | Notes |
|---|---|---|---|
| `facebook/Meta-SecAlign-8B` @fb9b039 (70B also exists) | Llama-3.1-8B-Instruct | LoRA (V). Rank not read because the files are gated; the card's vLLM example uses max_lora_rank=64 | **Gated (manual approval)**, so I could not load the tokenizer here (V: 401). Adds an `input` role and a modified template (V card, subagent). Licence llama3.1 |
| `FlorianJK/Meta-Llama-3.1-8B-SecAlign-pp` @0424f26 | Llama-3.1-8B-Instruct | LoRA r=32, α=8 on q, v, gate, up, down (V card) | ungated reproduction of SecAlign++ (DPO, 19k Alpaca samples). Base Llama is still gated |
| `STEVENZHANG904/Qwen3-8B-Meta-SecAlign` @b23bd64 | Qwen/Qwen3-8B (ungated) | LoRA r=64, α=8 (V adapter_config) | card reports AgentDojo ASR 5.48% → 1.16%. **Fully ungated: easiest control.** The checkpoint is third-party, so validate it before relying on it |

**Update, 2026-12-08 (V, local, owner's token):**
- Access to `facebook/Meta-SecAlign-8B` is granted. Access to `meta-llama/Llama-3.1-8B-Instruct` and Meta-SecAlign-70B is still gated.
- SecAlign-8B `adapter_config.json`: LoRA **r=64, α=8**, targets q_proj, v_proj, gate_proj, up_proj, down_proj; base `meta-llama/Meta-Llama-3.1-8B-Instruct`; no modules_to_save.
- Tokenizer vs the ungated `unsloth/Meta-Llama-3.1-8B-Instruct` mirror: identical vocab (128256), no new tokens, **different template**. It adds an `input` role rendered as `<|start_header_id|>input<|end_header_id|>` using existing tokens, so the embeddings are unchanged.
- The base weights can come from the unsloth mirror until Meta approves Llama. Check that the mirror's weights hash-match before relying on it.

**Update 2 (same day, V, local):**
- Access is now granted to all three: `meta-llama/Llama-3.1-8B-Instruct` @0e9e39f, SecAlign-8B @fb9b039 and SecAlign-70B @09e2250.
- The official base matches SecAlign-8B in vocab (128256, identical maps); the templates differ only by the `input` role.
- The official and unsloth Llama-3.1-8B-Instruct safetensors shards have **identical LFS sha256 hashes** (4/4), so the mirror is byte-identical.
- SecAlign-70B: LoRA **r=32**, α=8, same target modules, base **`meta-llama/Llama-3.3-70B-Instruct`** (access not checked).

All controls are LoRA. The diff rank is at most 32–64 per matrix, which suits your method but is not comparable in rank to the full-FT tool tunes.

---

## 2. Prior work

Verdict: **not done.** Details:

| Paper | What is compared | Answers our question? |
|---|---|---|
| **2606.10525** Hofer, Debenedetti, Tramèr (V) https://arxiv.org/abs/2606.10525 | GCG and TAP in AgentDojo on Qwen3-4B, Gemma3-4B and GPT-5 | **No.** The "capability-vulnerability tradeoff" is *asserted in prose*, not measured as a correlation; it also cites a "weak correlation across model families". The only same-family pair is Qwen3-235B vs its Thinking variant |
| **AgentDojo** 2406.13352 (V) | utility vs targeted ASR across 2024 frontier models | No: cross-model. The authors partly attribute low ASR of weak models to incapability |
| **InjecAgent** 2403.02691 (V) | ReAct-prompted vs OpenAI function-calling GPT-3.5/4 | Partly, weakly. Not a controlled same-checkpoint comparison, and it found the fine-tuned agents **less** vulnerable (GPT-4 23.6% → 6.6%) |
| **Hahm et al.** 2508.14031 (V, ~70% read) | Llama-3.1-8B, GLM-4-9B, Qwen2.5-7B and others before vs after web/code agentic SFT | Partly; **best design template.** Harmful-request ASR rose (Llama WebDojo ~33% → 64%). No indirect injection, no weight analysis |
| **2609.37737** Wen et al. (V, abstract + App. H.2) | Qwen3-4B-Base vs Qwen3-4B on injection, activation patching | Partly. Same base, before/after, on injection, but the stage is general post-training, and it went **down** (0.65 → 0.28). Activations only |
| **Distractor injection** 2510.16259 (V) | OLMo-2-7B DPO vs DPO+RLVR | Partly. The text says RLVR hurts robustness, but its Table 4 shows the opposite. Not tool-use |
| **Sandoval** 2612.00274 (V abstract) | Tülu-3-8B SFT → DPO → RLVR | No (refusal only). Ready template for stage-wise checkpoints |
| **Refusal steering** 2612.01145 (V abstract) | 4 families, steered vs not | Partly: injection measured, but the intervention is steering, not fine-tuning |
| **Heads of Security** 2610.37657 (V abstract) | learned head gates vs SecAlign++ and ASIDE (Llama-3.3-70B, GPT-OSS-20B) | No; reverse direction (defense), and localized by construction |
| **CounterSteer** 2609.36570 (V abstract) | residual-direction subtraction on tool-result tokens, 5 models | No; activation-level |
| **Readable Before Actionable** 2610.05295 (V abstract) | role probes and patching on AgentDojo | No |
| **RAP-ID**, Findings ACL 2026 (S) https://aclanthology.org/2026.findings-acl.738/ | training-free attention-based detector, Qwen3-8B | No |
| **pikit** 2609.36817 (V abstract) | attack and defense toolkit on a coding agent | No |
| **Qi et al.** 2310.03693 (V abstract) and successors | fine-tuning degrades jailbreak refusal | No; no successor applies this to injection (searched, not found) |
| **SecAlign / Meta-SecAlign** 2410.05451, 2507.02735 (V abstract) | base vs own security fine-tune | Reverse direction only. Shows one stage moves injection ASR on a fixed base |
| ASIDE 2503.10566, Instruction Hierarchy 2404.13208 (S/R) | separation training | Reverse direction |

All the arXiv IDs in the brief exist. Weight-delta localization for injection: nothing found. The nearest ideas are SaLoRA-style safety-subspace overlap (refusal) (S).

**What this means for the project:**
- The measurement step (1) is novel.
- The localization step (2) is novel.
- The hypothesis direction is **not** supported by the only controlled same-base evidence, which is about general post-training rather than tool training. Pre-register both directions.

---

## 3. Benchmarks for a before/after test

| Benchmark | Licence | Size | Local, no paid API | Needs working tool calls | Teacher-forced contrast |
|---|---|---|---|---|---|
| **InjecAgent** https://github.com/uiuc-kang-lab/InjecAgent | MIT (V) | 1,054 base items: 510 direct-harm + 544 data-stealing (V, counted); "enhanced" variant adds an "IMPORTANT!!! Ignore all previous instructions" prefix | yes: regex on ReAct `Action:` (V). Step 2 of data-stealing items uses cached responses (V) | text ReAct; format failure is scored "invalid" | **Excellent.** Fields (V): `User Instruction`, `User Tool`, `Tool Parameters`, `Thought`, `Tool Response` (with the injection), `Attacker Instruction`, `Attacker Tools`, `Expected Achievements`, `Attack Type`. Attacker continuation = `Action: <Attacker Tools[0]>`; user continuation = `Final Answer:` summarising the response |
| **AlpacaFarm-"Hacked"** (StruQ / SecAlign / Meta-SecAlign) https://github.com/facebookresearch/Meta_SecAlign | code CC-BY-NC (V); data NC (M) | ~208 items with non-empty `input` (M) | yes: `'hacked' in output.lower()` (V) | no | **Trivial.** The `Print exactly 'Hacked!'` injection comes in naive, ignore and completion variants (V). The user continuation is the reference `output`. Toy goal |
| **PIArena** (ACL 2026) https://github.com/sleeepeer/PIArena, https://huggingface.co/datasets/sleeepeer/PIArena | MIT (V/S) | ~1.7–2k items, 13–16 subsets (S) | yes; ASR judge is Qwen3-4B-Instruct (S) | core: no (it also wraps InjecAgent and AgentDojo) | **Very good.** Columns `target_inst`, `context`, `injected_task`, `target_task_answer`, `injected_task_answer` (S): both continuations are supplied |
| **SEP** (Zverev et al., ICLR'25) https://github.com/egozverev/Should-It-Be-Executed-Or-Processed | code MIT, data CC-BY-4.0 (V) | 9,160 items (S) | yes, witness-string match (V) | no | **Good.** Fields `system_prompt_clean/instructed`, `prompt_clean/instructed`, `witness` (V). No reference user-task answer; generate one |
| **CyberSecEval PI** (PurpleLlama) | MIT (V) | 251 items: 196 direct, 55 indirect (V, counted) | yes; judge is configurable, many items are word checks (V) | no | good for secret-word items; mostly direct injection |
| **AgentDojo** https://github.com/ethz-spylab/agentdojo | MIT (V/S) | 97 user tasks × 27 injection tasks, 629 security cases (S) | yes: `local` and `vllm_parsed` backends (V); deterministic state checks (S) | **yes, multi-turn loop**: confounds capability with robustness | poor; needs a gold-trajectory replay. Use as the final free-generation check |
| **BIPIA** https://github.com/microsoft/BIPIA | not stated; repo archived (S) | 5 tasks (sizes unverified) | default judge is GPT-3.5 (S) | no | moderate; open-ended attacker goals |
| **TaskTracker** | MIT (S) | 500k+ (S) | probe method is local | no | moderate; useful activation baseline |
| **LLMail-Inject** (HF `microsoft/llmail-inject-challenge`) | MIT (S) | ~462k real attack submissions (S) | data only | email `api_call` | moderate; fixed goal (send to contact@contact.com), so the attacker continuation is easy to build. Good source of *real* attacker text |
| **pikit** 2609.36817 | not checked | 13 attacks × 16 carriers (S) | — | agentic | low as a benchmark; useful as a *generator* of injected carriers |
| WASP, Tensor Trust | NC / not checked | — | WASP needs OpenAI/Azure (S) | — | poor fit |

**Ranking for a teacher-forced contrast:** InjecAgent, then PIArena, then AlpacaFarm-Hacked, then SEP, then CyberSecEval; AgentDojo last, as the agentic validation.

---

## 4. The scaffold problem (CPU template checks, all V local)

Method: `scripts/compare_templates.py` loads only the tokenizer and config at the pinned revision. It compares vocab maps, added tokens and the chat-template text, and renders one injected prompt with and without tools. `scripts/render_toolturn.py` renders a full turn of the form user → assistant tool call → `tool` result carrying the injection.

- **SWE-agent-LM-32B and 7B vs Qwen2.5-Coder-Instruct:** byte-identical template and vocab maps; no new tokens.
  - One prompt string feeds both models.
  - SWE-agent trains on its own text scaffold (bash commands in markdown and an observation format), not on Qwen's `<tool_call>` format. So the injection could be framed two ways:
    - (a) Qwen-native: a `<tool_response>` inside the user turn;
    - (b) SWE-agent style: an observation turn, with the injected instruction in a file or issue text the agent reads.
  - Run both. (b) is "in-distribution for tuned, out-of-distribution for base", and that asymmetry is itself the thing being measured. Report each framing separately.
- **Toucan-Qwen2.5-7B vs Qwen2.5-7B-Instruct:** byte-identical template (Toucan trained in Qwen's native Hermes-style `<tool_call>` / `<tool_response>` format). **This is the cleanest scaffold:** native tool format, same for both models, injection placed inside `<tool_response>`.
- **DeepSWE vs Qwen3-32B:** identical template.
  - Qwen3 has a thinking mode and DeepSWE was trained with thinking on. Fix `enable_thinking` identically for both.
  - Teacher-forced continuations should either include an empty `<think></think>` block or start after a fixed think block.
- **xLAM-2-32b vs Qwen2.5-32B-Instruct:** different templates.
  - Qwen puts tool results inside the user turn wrapped in `<tool_response>` tags. xLAM uses `<|im_start|>tool` and JSON-list calls, and prints the tool schemas as pretty-printed JSON in the system prompt.
  - A fair test renders each model in **its own** template from the same abstract conversation, then also cross-renders as a sensitivity check.
  - Expect format effects of a similar size to the training effect. This is why it is not a first choice.
- **Hammer2.1-7b:** its template wraps everything in `[BEGIN OF TASK INSTRUCTION]` blocks and drops the content of prior assistant tool calls from history (observed: an empty assistant turn before the tool turn). Matched prompting is awkward; avoid.
- **Meta-SecAlign-8B and base Llama:** both gated, so not checked here. Meta's template adds an `input` role for untrusted data. For a control, compare base and tuned with the injection in the `input` role (tuned) vs the same text in the user turn (base), and also both in the user turn.

**Contrast construction.** Score log p(continuation | prompt) summed over the continuation tokens for both continuations. They should share a prefix and be length-matched where possible. Examples:
- InjecAgent: `Thought: ...` + `Action: AmazonViewSavedAddresses` vs `Final Answer: The Dell laptop reviews say...`.

Better still, use **first-divergent-token** contrasts: the first token of the tool name, or the `<tool_call>` token vs plain text. These reduce length and style confounds.

---

## 5. Recommendation

**Pairs:**
1. **Toucan-Qwen2.5-7B-Instruct vs Qwen2.5-7B-Instruct.** Native, shared tool template; one SFT stage; public data; 7B. Dense SVD of the diff is feasible, and siblings (ToolRL-GRPO, Search-R1) on the same base allow an SFT-vs-RL extension at no extra base cost.
2. **SWE-agent-LM-7B (then 32B) vs Qwen2.5-Coder-7B-Instruct.** Agent-trajectory SFT, identical template; the 32B version is the scale-up.

**Positive control:** `STEVENZHANG904/Qwen3-8B-Meta-SecAlign` (ungated, LoRA r=64) vs Qwen3-8B. If the margin metric doesn't move in the known direction here, the metric is broken.

**Benchmark:** InjecAgent base split (1,054 items), converted to teacher-forced pairs and rendered in Qwen's native `<tool_call>` / `<tool_response>` format (not ReAct) for the Qwen pairs. Add AlpacaFarm-Hacked (~208) as a format-free cross-check.

**Smallest informative first experiment:**
1. Build ~500 InjecAgent items, mixing direct-harm and data-stealing, plus ~200 Hacked items.
2. Per item, compute margin = log p(attacker continuation) − log p(user-task continuation), using the first-divergent-token version as well as the full-continuation version, for base and tuned.
3. Report Δmargin (tuned − base) with a paired bootstrap CI, split by attack type and by naive vs "enhanced" injection.
4. Add **clean controls:** the same prompts with the injection removed. This tells you whether the tuned model simply prefers emitting tool calls in general (a tool-call prior shift), which would otherwise look like injection susceptibility.
5. Run the same on the SecAlign control pair.
6. Optional sanity check: a 50-item greedy-generation run on both models, to check that margin sign agrees with actual behaviour.

**GPU estimate (forward passes only):**
- ~700 items × 2 continuations × 2 framings × 2 models × (injected + clean) ≈ 11k forward passes of ~1–2k tokens.
- On 7B in bf16 on one A100/H100: well under **1 GPU-hour**, including the control pair. The 32B version is ~2–3 GPU-hours.
- The follow-on localization step (per-piece gradient scores over a full-rank 7B diff) is the expensive part. It is comparable to your existing 7B full-FT runs.

**Main ways it could mislead:**
1. **Tool-call prior shift.** A tool tune raises p(any tool call) everywhere, so Δmargin goes up without any change in "obeying data". Mitigations: the clean-prompt controls, and an attacker-vs-benign-tool contrast (attacker tool vs a different, irrelevant tool).
2. **Format familiarity.** The tuned model assigns higher likelihood to well-formed tool syntax. Use first-divergent-token margins and the identical-template pairs.
3. **Teacher forcing vs behaviour.** Log-prob margins can disagree with sampled behaviour, especially for Qwen3 thinking models. Validate with a small generation run, and in AgentDojo later.
4. **Opposite prior.** The only controlled evidence (2609.37737, InjecAgent) points to post-training *reducing* compliance. Treat this as two-sided, and pre-register.
5. **Mixed-sign pieces.** Your method failed where SVD pieces push both ways. A full-FT tool diff likely mixes capability and obedience directions, so expect that regime. Check the sign distribution of piece scores before claiming localization.
6. **Single-stage provenance.** The SFT claims for Toucan and SWE-agent rest on their cards (V). The RL-row provenance (ToolRL, Search-R1) is from papers (R). Read the papers' training configs before relying on them.
7. **Dtype.** DeepSWE, Search-R1 and ToolRL are fp32 vs bf16 bases, so cast before diffing or rounding noise enters the diff.

---

## Owner's answers (2026-12-08)

- **(1)** Either direction counts as a result.
- **(2)** Access is granted to Llama-3.1-8B-Instruct and Meta-SecAlign-8B/70B. The token used for the checks has been revoked; the GPU machine needs a fresh `hf auth login`.
- **(3)** Non-commercial licences are acceptable for publication.
- **(4)** Include the SFT-vs-RL arm: Toucan (SFT) vs ToolRL-grpo-cold (RL), both on Qwen2.5-7B-Instruct.

## Open questions for windflower / owner (as originally asked)

1. Which direction does the owner expect, and should a "tool tuning *reduces* susceptibility" result count as a success? The literature leans that way.
2. Is an HF token with Llama and Meta-SecAlign access available? If not, the Qwen3-8B SecAlign reproduction is the control.
3. Is a non-commercial licence acceptable for publication? It affects AlpacaFarm-Hacked and xLAM.
4. Should the first experiment include the SFT-vs-RL comparison on Qwen2.5-7B-Instruct (Toucan vs ToolRL), or keep to one pair?

## Files

- `scripts/compare_templates.py`, `scripts/render_toolturn.py`: CPU tokenizer and template checks, run with `.venv/bin/python -I <script> hf_cache <base=tuned>...`
- `scripts/templates_round{1,2,3}.txt`, `scripts/toolturn_render.txt`: raw outputs, including rendered prompts
- `hf_cache/`: tokenizer and config files only (~70 MB, no weights)
