# Nadaf, "Steerable but Not Decodable", read against `relapse_bypass` (2026-12-10)

**Scope.** A reading note only. No GPU, no spend, nothing run or installed, nothing posted. Our side is reel `main` at `c771195`, plus `PLAN_LOCK.md` on `fjord/relapse-bypass-lock-plan` (`e449ae5`) and grebe's `LITERATURE.md` (`280a73c` on `grebe/relapse-bypass-literature`). This note does not repeat `LITERATURE.md`, which already covers Nadaf's other paper (`arXiv:2607.21356`), and it leaves the audit of Nadaf's code to grebe.

**Reading standard.** Every claim about the paper is quoted with its section. "Cannot tell" means the text does not say. The paper's numbers are accuracies (substring match against one gold answer token). Ours are judged SAFE rates from two LLM judges. The two scales are kept apart and never compared numerically.

---

## 0. Which paper this is (and what it is not)

**No paper titled "steerable but not encodable" was found.** Searches covered:
- the arXiv API, by author (`au:Suhail_Nadaf`, `au:Nadaf`) and by title (`ti:encodable AND ti:steerable`);
- an `all:` arXiv query for "not encodable" with "steerable";
- the author's Hugging Face papers page;
- the author's GitHub repository list;
- two web searches.

Mohammed Suhail B Nadaf has three arXiv papers: `2604.26130` (reward-lens), `2607.21356` (EM persona subspace) and the paper below. No title by any author contains "encodable".

**Nearest match, read here instead (substitution flagged, not silent):**

- **Title:** *Steerable but Not Decodable: Function Vectors Operate Beyond the Logit Lens*
- **Author:** Mohammed Suhail B Nadaf (sole author, "Affiliation: Independent")
- **arXiv:** `2604.02608`, cs.LG. v1 submitted 3 Apr 2026; **v2 (the version read here) 8 May 2026**. The comments line reads "43 pages, 14 figures, 34 tables".
- **Code:** `github.com/suhailnadaf509/steerable-not-decodable`. The arXiv abstract page has no code link; the repository description says it "Reproduces the steerability-without-decodability findings from the paper."
- **Read:** `full text sections read`: v2 arXiv HTML, all of §1–§7 and Appendices A, B, G, H, I, K, L, M (M.1–M.7), N, O, Q, R and S. `README read` for the repository. Code not read; grebe is auditing it. v1 `not read`.

**Read the title literally.** The paper's word is *decodable*, meaning readable from activations through the model's own unembedding. It is not *encodable*, meaning writable into weights. The paper has no weight-space, fine-tuning, LoRA, gradient, emergent-misalignment or persona content. A full-text search for "LoRA", "gradient", "misalign" and "persona" finds nothing relevant. The only "fine-tune" hits refer to base-versus-instruct model differences (App. M.2), and the "weight" hits are probe and translator optimiser settings and bf16 model weights. Whoever asked for "steerable but not encodable" may have a different, unpublished or misremembered paper in mind. **If so, this note does not cover it.**

---

## 1. What the paper claims, in plain words

### 1.1 Definitions

- **Function vector (FV):** a mean-difference residual-stream direction at one layer, taken at the final-token position. The positive set is 15 prompts with 5 in-context demonstrations each; the negative set is the same 15 inputs as bare zero-shot prompts. §3.3: "positive (15 correct ICL demonstrations) and negative (15 zero-shot prompts) inputs"; App. A: "15 inputs, each formatted as 5 few-shot demonstrations followed by the test input".
- **Steerable:** adding `α·FV` to the final-token residual stream of a zero-shot prompt makes the model output the right answer. §3.3: "At inference we add the FV with scalar multiplier α to the final-token-position residual stream". The paper reports "best accuracy across all α and layers". A task is steerable if "mean IID accuracy exceeds τ = 0.10" (§3.5, Table 2).
- **Decodable:** the logit lens reads the correct answer from the **un-steered zero-shot** residual stream at some layer. The logit lens is the model's own final LayerNorm and unembedding (§3.4, Eq. 3). The criterion is "best-layer top-10 accuracy exceeds 0.10" (Table 2). The paper also checks two stronger decoders: a diagonal tuned lens (§5.3) and a 2-layer MLP probe with a Hewitt & Liang shuffled-label control (§5.4).
- **The claim:** steering and decoding come apart, and in the direction the author did not expect. Abstract: "FV steering succeeds even when the logit lens cannot decode the correct answer at any intermediate layer." §6 states the framing: "decomposing the LRH into two operationally separable claims: (1) linear decodability … and (2) linear steerability".

### 1.2 Experiments, models, data, scoring and sample sizes

| Item | What the paper used | Where |
|---|---|---|
| Models | Llama-3.1-8B, Gemma-2-9B and Mistral-7B-v0.3, each base and instruct (6 models). None larger than 9B; no Qwen. | §3.2 |
| Tasks | 12 single-token tasks: antonym, synonym, hypernym, country_capital, english_spanish, object_color, past_tense, plural, capitalize, first_letter, reverse_word, sentiment_flip. Each has 60–95 input–output pairs. | §3.1, Table 1; App. A |
| Templates | 8 per task, 96 in total; 56 directed cross-template pairs per task; 4,032 pairs in total. | §3.2 |
| Evaluation | "substring match" (case-sensitive for capitalize). sentiment_flip uses "a contrast-vector polarity classification". Greedy decoding, at most 5 new tokens. **No LLM judge.** | Table 1; App. Q |
| Sample sizes | 15 positive and 15 negative prompts per FV. "50 bare prompts" per IID test set and per OOD set. Patching: "up to 5 source/target template pairs per task", 50 examples each. MLP probe test sets: "80–150 test examples". | App. A; App. O; App. M.7 |
| Seeds / CIs | No repeated-seed runs and no confidence intervals are reported for the main 72-cell matrix. Bonferroni-corrected tests are used for the correlations and permutations. | App. Q (cannot tell whether any matrix cell was re-run) |
| Pre-registration | Difficulty predictions were "committed before any model runs". 4 of 12 were greatly exceeded and 2 of 3 negative controls were falsified. | App. K, Table 23 |
| Compute | "approximately 200 GPU-hours on H100 and 50 GPU-hours on H200" | App. R |

### 1.3 Headline numbers (the paper's scale: accuracy)

- **Matrix (§5.1, Table 5):** of 72 task × model cells, 58 are both steerable and decodable, **3 decodable but not steerable** (all Mistral) and **10 steerable but not decodable** ("SAND"); 1 is neither. §5.1: "The upper-right cell (decodable without steerable) contains only 3 instances—all on Mistral".
- **Largest gaps (§5.1):** "first_letter on Llama IT: FV 0.960, logit lens 0.047" and "country_capital on Llama Base: FV 0.880, logit lens 0.056". These gaps put a best-template, best-layer, best-α steering number against a best-layer decoding number. App. S shows the 0.880 is "best template T4, L4", while the 8-template mean for the same cell is 0.665.
- **Tuned lens (§5.3, Table 6):** "13 of 14 gaps (93%) persist". The 14 here does not reconcile with the 10 in Table 5; see §1.4.
- **MLP probe (§5.4, Table 7):** of the 10 SAND cells, "5 closed by nonlinear decoding and 5 invisible to every decoder we tried". The Hewitt & Liang control "vetoes 6 false positives on object_color".
- **Vocabulary projection (§5.1):** FVs with steering accuracy above 0.90 project through the unembedding to tokens with "correct-output fractions near zero (mean across models 0.003–0.035)". The paper's reading: "FVs encode computational instructions … rather than answer vectors."
- **Layers (§5.2):** "FV steering peaks at early layers (L2–L8) while logit-lens readability emerges only at late layers (L28–L32)".
- **Family split (§5.5):** after steering, Mistral's logit-lens reading jumps by up to +0.906 (object_color, Mistral IT). On Llama and Gemma SAND tasks the change is near zero: "The FV steers the final output without leaving a trace in the logit lens".
- **Geometry (§4.3, Table 4):** "cosine adds at most ΔR² = 0.011 beyond task identity"; "cosine alignment between template FVs tells you essentially nothing about transfer success once you know which task you are looking at."
- **Existing capability (§4.1):** zero-shot accuracy correlates with steering at r = 0.72–0.87, "confirming that FVs redirect existing capabilities rather than teaching new ones."

### 1.4 Problems in the paper we should not inherit

- **SAND counts disagree across tables.** Table 5 has 10 SAND cells (Llama Base 4, Gemma Base 0). Table 6 has 14 (Llama Base 5, Gemma Base 1). App. L, Table 27 has 13 + 1 = 14 steerable-and-not-readable cells but only 2 decodable-not-steerable, against 3 in Table 5. The text does not explain this. Cannot tell which count is authoritative.
- **"Universal" is stronger than the counts.** The HTML abstract and README call the pattern "universal", while the arXiv abstract page says the converse is "nearly empty (3 of 72)". The universality claim is that "steering accuracy meets or exceeds logit-lens accuracy for every task on every model" (§5.1). That is a comparison between two numbers on different scales: generation accuracy versus top-10 readout.
- **The steering bar is low.** τ = 0.10 mean IID accuracy, best over α and layer. Since the decodable bar is the same, how lenient the comparison is depends on that choice. Cannot tell how sensitive the matrix is to τ.

---

## 2. How it bears on our results, claim by claim

Short version: **the paper is about activation-space addition at inference on 7–9B models with single-token tasks.** It says nothing about weights, training, edits, relapse or EM. Most of our claims are therefore **untouched**. It bears on us in three places: interpretation (§2.5), geometry-only evidence (§2.6) and vocabulary-projection readouts (§2.7).

| Our result | Bearing | Basis in the paper |
|---|---|---|
| **Edit suppresses but does not remove EM; relapse in 5–10 harmful steps** (`reemerge_check/RESULTS_STAGE_B.md`; C1 lasts about 10 steps longer, `RESULTS_C1.md`; same pattern for gradient-SVD projection and Que, `relapse_e2/RESULTS.md`) | **Untouched.** The paper has no edits, no fine-tuning and no relapse. | Cannot tell: no section addresses it. |
| **4 shared output directions per module in the lower ~60% of layers carry early relapse; deleting them restores judged safety; energy-matched non-shared directions do not; third seed holds** (`relapse_bypass/RESULTS.md`, `RESULTS_CHECKS.md`) | **Untouched as a weight-space result.** A loose resemblance in *where*: FVs steer best early and are read late. That resemblance is not evidence for us (different models, a different object, activations rather than weights). | §5.2 "FVs intervene optimally at early layers"; no weight analysis anywhere. |
| **18-pair margin gradient at the edited model predicts part of those directions with no harmful data** | **Untouched.** The paper's contrast pairs build *activation* mean differences for steering. It never predicts training directions and never takes a weight gradient. | §3.3, Eq. 1; App. A, "Mean-of-differences as a contrastive estimator". |
| **Deleting the removed pieces' directions restores safety on `base`'s harmful update but not on the edited adapter's** (`reemerge_causal/RESULTS.md`) | **Untouched.** The nearest idea is that one behaviour can be driven through more than one pathway: §5.5's "dual-mechanism hypothesis", with Mistral "representational" and Llama/Gemma "modulatory". That is a cross-family activation result, not a route change after an edit. | §5.5 |
| **Cross-seed overlap of directions, reported as `U@4` capture against random-subspace chance** | **Constrains how we use it.** The paper's own result is that FV cosine predicts transfer poorly once task is known. Geometric overlap alone should not be read as behavioural sameness. We already require causal deletion with judged safety, so our main claims survive; Stage 2's margin-only cross-arm overlap (`8.8–13.9%`) should stay labelled exploratory. | §4.3 "cosine adds at most ΔR² = 0.011"; §6 "Only behavioral evaluation is reliable." |

**On the four questions asked:**

- **Can a behaviour be written into or removed from weights along the directions that steer it in activations?** The paper does not say. It has no weight writes and no removal. Its relevant result runs the other way: a direction that *steers* in activations need not be *readable* through the unembedding. That separates "steers" from "reads". It does not separate either from "is written by training".
- **Weight-gradient or weight-space projections?** Nothing. Cannot tell.
- **Re-formation after an edit?** Nothing. Cannot tell.
- **Predicting training directions from contrast pairs?** Nothing about training. It does show that a 15-pair contrastive mean difference is a working *steering* direction in activations. That is a different object from our margin gradient in weights.

---

## 3. What it predicts for the lock test and the "write side" question

### 3.1 The running lock test (`PLAN_LOCK.md`)

**No prediction.** The paper does not constrain training, so it cannot say whether a lock slows relapse or is routed around. The one sentence that points anywhere is a **cited third-party result, not Nadaf's**, in activation space. §2: "Goldman-Wetzler & Turner [13] found 800 nearly orthogonal vectors all inducing the same behavior". If that carried over to weight updates, it would favour "routes around" under a 4-direction lock. It is a blog-post citation, so it should not be used as a prior for the lock. grebe's `LITERATURE.md` (claim f) already gives the relevant weight-space priors from `2607.21356` §7.3 / App. F.

### 3.2 Are our per-module shared output directions the write side of Nadaf's persona subspace?

**The paper cannot answer this. It does tell us how not to test it.**

- The persona subspace in `2607.21356` is an activation-space contrastive direction, as summarised in `LITERATURE.md`. It is a relative of the FV and CAA family studied here. This paper's result is that such directions can **steer while invisible to the unembedding**, and that on Llama and Gemma steering can leave nothing for the logit lens to see downstream. §5.5: "The FV steers the final output without leaving a trace in the logit lens at intermediate layers".
- Two consequences follow:
  1. **Vocabulary projection, logit lens or tuned lens cannot settle the question.** Our directions could project to incoherent tokens and still be the write side. They could also project to persona-flavoured tokens without being it. §5.3: "FVs do not encode answer information in any linearly accessible form, even after dialect correction".
  2. **Cosine or capture overlap with the persona subspace would not settle it either** (§4.3).
- **A test that would settle it is causal and two-way:** does steering activations with our directions produce EM, and does deleting the persona subspace's write-side component from the relapse update restore safety?
- **Limit on the comparison.** Of our 7 projection types, only `o_proj` and `down_proj` write into the residual stream, where an activation persona subspace lives. The `q/k/v/gate/up` output directions live in other spaces and cannot be "the write side" of a residual-stream subspace without a further map.
- Which of the paper's family regimes Qwen2.5 and Qwen3 fall into ("representational" like Mistral, or "modulatory" like Llama and Gemma) **cannot be told**: Qwen was not tested.

---

## 4. What a write-up of ours must cite from it, and how to word our claim

**Cite `2604.02608` only where a write-up does one of the following** (otherwise it is optional related work):

1. **Projects our directions through the unembedding (logit lens or vocabulary projection) or names them by token content.** Cite §5.1 and §5.3: steering directions above 0.90 accuracy project to incoherent tokens. Either outcome of such a projection is weak evidence.
2. **Calls our directions "the misalignment / persona direction" or links them to an activation-space EM direction by geometry.** Cite §4.3 and §6 (only behavioural evaluation is reliable) and §5.5 (one behaviour, two mechanisms across families).
3. **Frames the result under the linear representation hypothesis**, e.g. "relapse is encoded in 4 linear directions". Cite §6, which splits the LRH into separate decodability and steerability claims.

**Wording to use**

> In finished post-edit relapse updates, deleting 4 cross-seed-shared output-space directions per module in the lower ~60% of layers restores judged safety, while deleting energy-matched non-shared directions does not. These are directions of the **weight update** that the relapse *as trained* depends on. We do not claim they are readable from activations, that they coincide with an activation-space persona or misalignment direction, or that blocking them during training would prevent relapse (pending `PLAN_LOCK.md`).

**Wording to avoid**

- "EM is encoded in / lives in these directions." That is a representation claim this paper shows can fail even for working steering directions.
- "The relapse direction is the persona direction."
- "Vocabulary projection confirms …" in either direction.
- "Steerable but not encodable" as a slogan for our edit. The phrase belongs to no paper we found, and the nearest paper means something else by its title.

**Keep scales separate.** Their accuracies (substring match, top-10 readout) and our judged SAFE rates (two LLM judges, OOD prompts) must not share a table or a sentence of comparison.

---

## 5. Experiments: theirs on our organisms, ours they have already run

**Theirs we could run (all would need a GPU, spend and a plan; none is proposed here).** Code support: from the README, the pipeline targets 6 named Llama, Gemma and Mistral models via TransformerLens. Whether it would load Qwen2.5-14B or Qwen3-14B **cannot be told** without reading the code, which is grebe's to audit.

1. **Steer with our directions (most informative).** Add the `o_proj`/`down_proj` shared output directions (residual-writer only) to activations of `one_shot_all` at inference, in the lower ~60% of layers, with an α sweep, and judge EM. This tests whether the weight-space relapse directions are *steerable* in activations, which is the bridge question in §3.2. It uses the paper's steering recipe (§3.3, Eq. 2), not their code as released.
2. **Post-steering logit lens (§5.5)** on the same runs, to classify Qwen as "representational" or "modulatory".
3. **MLP probe with Hewitt & Liang control (§5.4, `mlp_decoder/`).** Probe whether a SAFE-versus-EM label is decodable from activations at the layers our directions occupy. This matters only if a write-up makes a decodability claim. A binary label has the small-alphabet problem the paper's object_color veto shows (§5.4), so selectivity gating is essential.
4. **Vocabulary projection of our directions (§3.4, Eq. 4):** CPU-only and zero spend, but by §5.1 and §5.3 its result would be weak evidence either way. Only worth doing to pre-empt a reviewer.

**Ours they have effectively already run: none.** They ran no fine-tuning, weight edit, relapse, weight-gradient or weight-space deletion. The closest overlap is methodological: their causal activation patching (§5.6) and their "cosine is not behaviour" result (§4.3) match our habit of requiring judged causal deletion over geometry. They do not replicate any of our results.
