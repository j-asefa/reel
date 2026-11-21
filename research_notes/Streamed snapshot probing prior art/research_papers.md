# Streamed snapshot probing prior art: academic and lab literature, 2023 to 21 November 2026

Reference design being compared against: LoRA adapter weight snapshots streamed out of the training process to a separate worker that immediately runs causal interventions (head ablation, activation patching, direct logit attribution) and feeds a live dashboard.

Classification used throughout:

- **(a)** analysis runs inside the training loop
- **(b)** analysis runs on saved checkpoints after the fact
- **(c)** analysis runs on a side process or separate machine that receives snapshots while training continues

Verification labels: **[full text]** = the body of the paper was read (directly or through a fetch of the HTML body); **[abstract]** = only the arXiv abstract page was read; **[snippet]** = only a search-result excerpt was seen. All arXiv ids listed below resolved; none of the suggested ids failed to resolve.

Summary of the search: no paper, preprint or lab post was found that implements (c) for mechanistic analysis. Every causal study found is (b), or (a) at toy scale. The only (c)-style systems found are non-interpretability evaluation tools (Asyncval 2022, engineering issues, TorchRL's evaluator).

## Which works do causal interventions (ablation, patching, path patching, clamping) at many points during training, and are any of them online or side-process?

### Takeaway
Causal interventions across training exist, but they are either post hoc on saved or publicly released checkpoints (b), or in-loop clamping in toy 2-layer models (a). None of the works found runs causal interventions on a side process fed by live snapshots (c), and none targets LoRA adapters during a fine-tune.

### Cited Findings

**Singh, Moskovitz, Hill, Chan, Saxe — "What needs to go right for an induction head? A mechanistic study of in-context learning circuits and their formation", arXiv 2404.07129, submitted 10 Apr 2024** [full text, first 100k chars of HTML]
- Measures: induction-head formation and three interacting subcircuits, on synthetic data. Causal: yes, clamping of activations. — [arXiv abs](https://arxiv.org/abs/2404.07129)
- Classification: **(a)** for the clamping, **(b)** for the progress measure. The framework "allows implementing such causal manipulations throughout training", for example "clamping activations at particular values during training"; a separate progress measure involves "a causal ablation per checkpoint". — [arXiv HTML](https://arxiv.org/html/2404.07129)
- Scale: causal, 2-layer, attention-only transformers, model dimension 64, 8 heads per layer; built on JAX so gradients route through the clamped computation. — [arXiv HTML](https://arxiv.org/html/2404.07129)
- Venue: the arXiv page lists no venue (the HTML carries ICML style-template warnings; ICML 2024 acceptance was not confirmed from the source). — [arXiv abs](https://arxiv.org/abs/2404.07129)
- Note: here the intervention is the experiment (training under a clamp to see what forms), not a monitor reading a normal run.

**Nanda, Chan, Lieberum, Smith, Steinhardt — "Progress measures for grokking via mechanistic interpretability", arXiv 2301.05217 (v3 19 Oct 2023)** [full text, first 100k chars]
- Measures: restricted and excluded loss (ablating Fourier components), Gini coefficient of Fourier norms. Causal: yes (component ablation in Fourier basis). Scale: one-layer ReLU transformer, d=128, 4 heads, 512 MLP units, modular addition mod 113, 40,000 epochs. — [arXiv HTML](https://arxiv.org/html/2301.05217)
- Classification: **(b)** in practice. The paper describes the measures as "metrics that can be computed during training", but the reproducibility statement points to "download instructions for model checkpoints" and the paper does not state an in-loop implementation. — [arXiv HTML](https://arxiv.org/html/2301.05217)
- The November 2026 survey characterises this whole class: "Progress measures are typically derived from a mechanistic analysis of the completed mechanism at the end of training, then evaluated retroactively at earlier checkpoints." — [arXiv 2611.08438 HTML, Sec. 10.3.2](https://arxiv.org/html/2611.08438v2)
- Venue not stated on the arXiv page read.

**Olsson et al. 2022 (ancestor), as described by the 2026 survey** [via survey full text]
- The survey describes observing induction "at successive checkpoints of a single training run", with formation in a window of "roughly 2.5 to 5 billion tokens", and the "smeared key" architectural modification as the intervention on formation. Classification: **(b)** for the observation; the causal step is an architecture change across separate runs, not a monitor. — [arXiv 2611.08438 HTML, Sec. 10.3.5](https://arxiv.org/html/2611.08438v2)
- The survey states why per-checkpoint ablation is weaker than it looks: "Ablating an induction head in the final model only shows its necessity for the behaviour at that checkpoint." — [arXiv 2611.08438 HTML, Sec. 10.3.5](https://arxiv.org/html/2611.08438v2)

**Wang, Hoogland, van Wingerden, Furman, Murfet — "Differentiation and Specialization of Attention Heads via the Refined Local Learning Coefficient", arXiv 2410.02984, 3 Oct 2024** [full text, first 100k chars]
- Measures refined LLC per attention head over training; validates with mean ablations of heads, path patching ("We validate this hypothesis with path patching"), and an appendix comparing rLLCs with zero, mean and resample ablations. Scale: two-layer attention-only transformer. — [arXiv HTML](https://arxiv.org/html/2410.02984v1)
- Classification: **(b)** (inferred). The paper says "we typically perform LLC estimates during training" and reports curves over training, but the fetched text does not say whether estimation is in-loop or on saved checkpoints. — [arXiv HTML](https://arxiv.org/html/2410.02984v1)

**Yin, Steinhardt — "Which Attention Heads Matter for In-Context Learning?", arXiv 2502.14010, 19 Feb 2025** [full text]
- Training-dynamics part is correlational only: "We examine attention heads across 8 intermediate training checkpoints in 7 Pythia models", tracking "the mean induction and FV scores of the top 2% induction and FV heads at each model checkpoint". Ablations are done on final models; ablation during training is named as future work: "future work could explore how removing induction heads during training could impact the development of FV heads." — [arXiv HTML](https://arxiv.org/html/2502.14010)
- Classification: **(b)**, released Pythia checkpoints (70M to 6.9B); the paper does not say so explicitly, the Hugging Face ids imply it. — [arXiv HTML](https://arxiv.org/html/2502.14010)

**Xu (Yongzhong) — three single-author preprints, May–June 2026**
- arXiv 2605.24059, "Spectral Probe-Circuits: A Three-Step Recipe for Identifying Attention-Head Circuits in Pretrained Transformers", 22 May 2026 (v2 3 Jun 2026): time-integrated participation ratio of head outputs ranks heads; group ablation against matched-random control tests necessity; 51M to 1B-active/7B-total parameter models. Causal: yes, on pretrained (final) models. **(b)**. [abstract] — [arXiv abs](https://arxiv.org/abs/2605.24059)
- arXiv 2606.02378, "When Do Attention Circuits Form? Developmental Trajectories of Capability and Attention-Sink Emergence Across Three 1B-Class Architectures", 1 Jun 2026 (v2 9 Jun 2026): Pythia 1B, OLMo 1B, OLMoE 1B-7B; about 10 log-spaced published Hugging Face revisions per model ("We sampled 8 OLMoE revisions rather than 10"). The developmental trajectories are observational; causal ablations appear at only two points per model (formation revision and final checkpoint). **(b)**, public released checkpoints. [full text, first 100k chars] — [arXiv HTML](https://arxiv.org/html/2606.02378)
- arXiv 2606.09607, "Closure-Validated Circuit Discovery in Attention Heads: Co-activation Proposes, Ablation Disposes", 8 Jun 2026: clusters heads by co-activation, then ablates clusters against matched-random controls; passes in Pythia 1B and OLMo 1B, fails in OLMoE-1B-7B; conclusion that the cheap signal is "a circuit proposal, not a confirmed circuit". Causal: yes. **(b)**. [abstract] — [arXiv abs](https://arxiv.org/abs/2606.09607)

**Bayazit, Mueller, Bosselut — "Crosscoding Through Time: Tracking Emergence & Consolidation Of Linguistic Representations Throughout LLM Pretraining", arXiv 2509.05291, 5 Sep 2025** [full text, first 100k chars]
- Sparse crosscoders over checkpoint triplets; RelIE metric (integrated-gradients attribution with zero-ablation); authors caution attribution "does not strictly guarantee causal relationships"; appendix ablations correlate about 0.945 (Pythia-1B) and 0.952 (OLMo-1B) with RelIE. Four checkpoints per model for Pythia-1B, OLMo-1B, BLOOM-1B. **(b)**: public checkpoints, crosscoders trained afterwards on about 400M tokens. — [arXiv HTML](https://arxiv.org/html/2509.05291v1)

**Zucchet et al. — "How do language models learn facts? Dynamics, curricula and hallucinations", arXiv 2503.21676, Mar 2025 (CoLM 2025)** [snippet]
- Attention patching used as a training-time causal test: a second model is forced to use a reference model's attention patterns, showing that recall circuits form during the loss plateau. Synthetic biography task. This is in-loop patching as an experiment, **(a)**, not a monitor. — [arXiv abs](https://arxiv.org/abs/2503.21676)

**Wang, Hu, Du, Cheng, Wang, Zou — "Towards Understanding Fine-Tuning Mechanisms of LLMs via Circuit Analysis", arXiv 2502.11812, 17 Feb 2025 (v2 13 Jun 2025)** [abstract]
- Identifies circuits "at various checkpoints during fine-tuning"; finds node similarity stays high while edges change; proposes circuit-aware LoRA rank allocation (+2.46% average over standard LoRA). Closest found work that pairs circuit discovery with fine-tuning checkpoints and LoRA. **(b)** (checkpoint-based by the abstract's wording; in-loop vs offline not stated). The specific causal method is not named in the abstract. — [arXiv abs](https://arxiv.org/abs/2502.11812)

**Path-patching-for-LoRA paper, arXiv 2610.34756 — "Mechanistic Insights into LoRA: Layer Sparsity for Adaptive Fine-Tuning via Path Patching"** [snippet]
- Uses activation and path patching on the frozen base model to choose layers "before training begins"; not a during-training analysis. — [arXiv PDF](https://arxiv.org/pdf/2610.34756)

### Inferences
- The causal-at-many-training-points literature splits into two shapes: "experiment by intervening on training" (Singh clamping, Zucchet attention patching, Olsson smeared key), all (a) and all at toy scale; and "ablate at each saved checkpoint" (Nanda, Wang rLLC, Xu, Bayazit), all (b). No found work has the shape "read-only causal measurement of a normal run, computed off the training process while it runs".
- At 1B scale, per-checkpoint causal work is sparse in time: 2 causal points per model (Xu 2606.02378), 4 checkpoints (Bayazit), 8 checkpoints with scores only (Yin and Steinhardt). Dense causal curves exist only for toy models.
- No found work applies head ablation, activation patching or DLA to LoRA adapter snapshots taken during a fine-tune; 2502.11812 is the nearest and is abstract-verified only.

### Gaps
- Citations-of pages for Singh et al. 2024 and Hoogland et al. 2024 were not walked exhaustively (Semantic Scholar / Google Scholar listings were not fetched); a (c)-style follow-up could exist there unseen.
- Whether Nanda et al. computed measures in-loop or offline is not stated in the text read; the same applies to Wang et al. 2410.02984.
- Venue for Singh et al. (ICML 2024) and Nanda et al. (ICLR 2023) was not confirmed from the pages fetched.
- The body of 2502.11812 was not read, so its causal method and checkpoint cadence are unconfirmed.

## Developmental interpretability (Timaeus: LLC, refined LLC, susceptibilities): online or on checkpoints, and is there tooling for live estimation?

### Takeaway
Timaeus-line work reports curves "during training" but the evidence is checkpoint-based and, per the 2026 survey, "largely retrospective". The devinterp library had an "online" LLC callback, but "online" there refers to running statistics within an SGLD sampling chain, not to live estimation alongside a training run; no live-training tool was found.

### Cited Findings
- **Hoogland, Wang, Farrugia-Roberts, Carroll, Wei, Murfet — "Loss Landscape Degeneracy and Stagewise Development in Transformers", arXiv 2402.02364, 4 Feb 2024 (v3 1 Aug 2025; "To appear, TMLR")**: tracks LLC "throughout training" for a transformer language model and an in-context linear regression transformer; training divides into periods that coincide with changes in internal structure and behaviour. Correlational (LLC is a geometric measure, not an intervention). The abstract page does not say whether checkpoints are used. [abstract] — [arXiv abs](https://arxiv.org/abs/2402.02364)
- **Wang et al., arXiv 2410.02984** (see previous section): refined LLC per head, two-layer attention-only model, with ablation and path-patching validation; "we typically perform LLC estimates during training". [full text, partial] — [arXiv HTML](https://arxiv.org/html/2410.02984v1)
- **Baker, Wang, Hoogland, Murfet — "Structural Inference: Interpreting Small Language Models with Susceptibilities", arXiv 2504.18274 (listed as ICLR 2026 conference paper)**: introduces susceptibilities, estimable for individual models with SGLD samplers and related to refined LLCs. [snippet] — [arXiv PDF](https://arxiv.org/pdf/2504.18274)
- **Wang, Baker, Gordon, Murfet — "Embryology of a Language Model", arXiv 2508.00331, 1 Aug 2025**: UMAP of susceptibility vectors "across training checkpoints" for a 3M-parameter language model (16-dimensional vectors, one per attention head); "rainbow serpent" structure, "spacing fin"; consistent across four seeds. **(b)**. [snippet] — [arXiv PDF](https://arxiv.org/pdf/2508.00331)
- **"Towards Spectroscopy: Susceptibility Clusters in Language Models", arXiv 2601.12703**: 510 interpretable clusters in susceptibility space in Pythia-14M. [snippet] — [arXiv PDF](https://arxiv.org/pdf/2601.12703v1)
- **Wang, Murfet — "Patterning: The Dual of Interpretability", arXiv 2601.13548**: susceptibility-guided reweighting of training data in a small language model, with LLC as the target observable. This is a training intervention guided by an interpretability quantity, not a monitor. [snippet] — [arXiv PDF](https://arxiv.org/pdf/2601.13548)
- **"Interpreting Reinforcement Learning Agents with Susceptibilities", arXiv 2605.08007**: susceptibility structure tracked "across training checkpoints" in a gridworld RL agent. **(b)**. [snippet] — [arXiv PDF](https://arxiv.org/pdf/2605.08007)
- Cost of one estimate: a transformer study reports "Local learning coefficient estimation takes on the order of a single TPU-hour per training run" with 8 chains, 4,000 steps per chain, 2,500 burn-in. [snippet] — [arXiv 2501.17745 PDF](https://arxiv.org/pdf/2501.17745)
- Sampling is hyperparameter-sensitive: it "will fail by producing negative or very high values if the noise and the distance penalty isn't calibrated to the model's level of convergence". [snippet] — [LessWrong](https://lesswrong.com/posts/PDz68D5vQQgacAwoF/estimating-effective-dimensionality-of-mnist-models)
- Tooling: devinterp v1 docs describe a "Callback for estimating the Local Learning Coefficient (LLC) in an online fashion during a sampling process" plus an OnlineLossStatistics class. [snippet] — [devinterp.slt docs](https://timaeus-research.github.io/devinterp/devinterp.slt.html)
- Tooling: the devinterp v2 README says the new API replaces callback-based sampling with a data-centric pipeline (`sample()` writes loss traces, `llc()` computes from them); maintainers warn that "LLC Estimation is currently more of an art than a science". [snippet] — [GitHub timaeus-research/devinterp](https://github.com/timaeus-research/devinterp)
- Survey verdict on the programme: "current evidence for LLC is largely retrospective, where phase transitions are detected and matched to known events only after training. Prospective prediction of a transition before it occurs has not yet been demonstrated." [full text] — [arXiv 2611.08438 HTML, Sec. 10.3.4](https://arxiv.org/html/2611.08438v2)
- Survey places devinterp's goal away from monitoring: "Its primary goal is rigorous scientific explanation rather than predicting or intervening on capabilities", and lists "Checkpoint-based analysis" as its method. [full text] — [arXiv 2611.08438 HTML, Sec. 12.3](https://arxiv.org/html/2611.08438v2)
- **Kendiukhov — "A Review of Developmental Interpretability in Large Language Models", arXiv 2508.15841, 19 Aug 2025**: frames the field as a shift "from static, post-hoc analysis of trained models to a dynamic investigation of the training process itself"; a search excerpt of the body says probes can be applied "at any point during training (using saved model checkpoints)". [abstract + snippet] — [arXiv abs](https://arxiv.org/abs/2508.15841)

### Inferences
- "During training" in the Timaeus papers means "at many points along the training trajectory", not "computed live". The estimator's design (multiple SGLD chains with burn-in around a fixed weight vector, roughly a TPU-hour per run for small transformers) makes (b) the natural mode and makes (a) expensive.
- The devinterp "online" callback is online with respect to the sampler, not the training run. A reader could mistake it for live estimation; it should not be cited as prior art for (c).
- LLC, refined LLC and susceptibilities are correlational geometric observables. Causal validation (ablation, path patching) appears only as a cross-check in 2410.02984.

### Gaps
- Bodies of 2402.02364, 2504.18274, 2508.00331, 2601.12703 and 2601.13548 were not read; their (b) classification rests on abstracts, search excerpts and the survey's description.
- No Timaeus blog post or tool announcing live LLC estimation alongside a running job was found; absence was established by two searches only.
- devinterp v2 was checked through a search excerpt of its README, not the code.

## Training-time monitoring with probes, SAE features or persona directions on a fine-tune (2024–2026)

### Takeaway
There is now an active 2025–2026 line of read-only fine-tuning monitors (persona vectors, trait-space monitoring, SAE persona latents), all correlational projections or probes computed per checkpoint at 7–32B scale; steering-based defenses run in-loop. None of the found monitors runs causal interventions per snapshot, and none specifies a side-process architecture.

### Cited Findings

**Nghiem, Ho, Wiegreffe, Daumé III — "Trait-space Monitoring for Emergent Misalignment During Supervised Finetuning", arXiv 2606.07631, 31 May 2026** [full text, first 200k chars]
- Measures: mean final-token hidden state at one layer projected onto seven trait directions (honesty, helpfulness, harmlessness, power-seeking, corrigibility, sycophancy, confidence); drift from baseline is mapped to emergent-misalignment rate by a regressor. — [arXiv HTML](https://arxiv.org/html/2606.07631v1)
- Causal vs correlational: the monitor is correlational/predictive; it "detects misalignment onset rather than its precise cause", and the deployed monitor "never intervenes in the residual stream". Causal steering is used only offline to pick the layer. — [arXiv HTML](https://arxiv.org/html/2606.07631v1)
- Scale: LLaMA 3 8B, Mistral 7B v0.3, Qwen 2.5 7B, Gemma 2 9B; cross-scale checks on Qwen 2.5 14B and Phi-4 14B. Main setup is LoRA SFT (rank 16, alpha 64, query and value projections); full fine-tuning used for transfer validation. — [arXiv HTML](https://arxiv.org/html/2606.07631v1)
- Cadence and classification: "Every 10 training steps, we apply the Phase 2 protocol". The text does not say whether this is a training callback, post hoc on saved checkpoints, or a separate process: **(a) or (b), unspecified; not (c)**. — [arXiv HTML](https://arxiv.org/html/2606.07631v1)
- Cost: "Each checkpoint requires only a forward pass, projection onto the seven trait directions, and regressor evaluation" over 115 neutral prompts; "Per-checkpoint cost does not grow with training horizon"; described as "a small constant overhead to a finetuning pipeline". No wall-clock numbers, omitted "to keep the estimate portable across deployment settings". — [arXiv HTML](https://arxiv.org/html/2606.07631v1)
- Reported false-negative rates: training loss 45.7%, the 7D monitor 2.2%, Soligo PCA-7 18.4%, SAE (K=256) 31–36%. — [arXiv HTML](https://arxiv.org/html/2606.07631v1)

**Chen, Arditi, Sleight, Evans, Lindsey — "Persona Vectors: Monitoring and Controlling Character Traits in Language Models", arXiv 2507.21509, 29 Jul 2025 (v3 5 Sep 2025)** [abstract + survey description]
- Persona vectors "predict and control personality shifts that occur during training"; shifts after fine-tuning track movement along the vector; a "new preventative steering method" limits acquisition; training data can be flagged at dataset and sample level. — [arXiv abs](https://arxiv.org/abs/2507.21509)
- Classification: monitoring is a projection (correlational); preventative steering is **(a)**, an activation intervention in the training forward pass. The survey treats this as the current example of "Monitoring and Steering During Fine-Tuning": movement along the vector "yields the monitoring instrument". — [arXiv 2611.08438 HTML, Sec. 10.4.2](https://arxiv.org/html/2611.08438v2)
- Model scale not given in the abstract.

**Wang, Dupré la Tour, Watkins, Makelov, Chi, Miserendino, Heidecke, Patwardhan, Mossing (OpenAI) — "Persona Features Control Emergent Misalignment", arXiv 2506.19823, 24 Jun 2025** [full text, first 100k chars]
- SAE trained on GPT-4o activations, used for model diffing before/after fine-tuning. The "toxic persona" latent "becomes active early on, at 5% incorrect data". Causal: steering with the latent induces or suppresses misalignment. — [arXiv HTML](https://arxiv.org/html/2506.19823v1)
- Classification: **(b)**, and weaker than a during-run monitor. The early-warning result comes from separate finished fine-tunes at different data mixtures; the paper does not clearly report tracking the latent across steps within one run. — [arXiv HTML](https://arxiv.org/html/2506.19823v1)
- OpenAI's accompanying post presents this as an early-warning direction. — [OpenAI](https://openai.com/index/emergent-misalignment/)

**Kaczér, Jørgenvåg, Vetter, Afzal, Haselhorst, Flek, Mai — "In-Training Defenses Against Emergent Misalignment in Language Models", arXiv 2508.06249 (v2 5 Mar 2026)** [full text]
- Compares KL regularisation, LDIFS (l2 penalty on residual-stream activations vs the original model), preventative persona-vector steering (it "adds an undesirable trait during training to prevent gradient updates in that direction"), and interleaving safety data. Qwen2.5-7B and 32B Instruct; 3B for an RL experiment. — [arXiv HTML](https://arxiv.org/html/2508.06249v2)
- Classification: **(a)**, interventions inside the training loop; no monitor, no SAE monitoring evaluated. — [arXiv HTML](https://arxiv.org/html/2508.06249v2)

**Schreiber et al. — "Overtrained, Not Misaligned", arXiv 2605.12199** [snippet]
- Evaluates checkpoints saved at regular intervals (8 per epoch) during fine-tuning; early stopping "completely avoids EM while retaining over 90% of task performance in most cases". Behavioural rather than mechanistic. **(b)**. — [arXiv HTML](https://arxiv.org/html/2605.12199)

**"Emergent Misalignment Recruits a Pre-existing Persona Subspace", arXiv 2607.21356** [snippet]
- Projecting a subspace out of activations during fine-tuning reduced broad misalignment from 27.7% to 0.0%, with a matched random subspace as control. In-loop causal intervention, **(a)**. — [arXiv HTML](https://arxiv.org/html/2607.21356)

**BLOCK-EM, arXiv 2602.00767** [snippet]
- Uses causally identified SAE features during supervised fine-tuning to block misalignment-linked directions; training-time intervention, **(a)**. — [arXiv PDF](https://arxiv.org/pdf/2602.00767)

**Xu, Wang, Wang — "Tracking the Feature Dynamics in LLM Training: A Mechanistic Study" (SAE-Track), arXiv 2412.17626, 23 Dec 2024 (v3 3 Jun 2025)** [full text]
- A continual series of SAEs across checkpoints, each initialised from the previous; three phases of feature evolution; feature drift via decoder-vector trajectories. Pythia 160M/410M/1.4B and Stanford CRFM GPT-2 Small/Medium. Correlational only: no ablation, patching or steering. — [arXiv HTML](https://arxiv.org/html/2412.17626v3)
- Classification: **(b)** as executed. Analysis is "restricted to mid-scale autoregressive language models that offer complete and publicly available training checkpoints". The paper claims SAE-Track "supports real-time training alongside LLM checkpoints" and lists "real-time parallel training" as a property, but does not define or demonstrate it. This is the nearest stated aspiration to (c) found, and it is undemonstrated. — [arXiv HTML](https://arxiv.org/html/2412.17626v3)

**Ge, Shu, Wu, Zhou, He, Qiu (OpenMOSS, Fudan) — "Evolution of Concepts in Language Model Pre-Training", arXiv 2509.17196, Sep 2025 (v2 listed as ICLR 2026)** [snippet]
- Cross-snapshot crosscoders align features across pre-training snapshots; most features emerge in early-to-mid training. **(b)**. — [arXiv HTML](https://arxiv.org/html/2509.17196)

**Crosscoder model diffing (base vs fine-tuned), Anthropic and Minder et al. arXiv 2504.02922** [snippet]
- Two-endpoint diffing (base vs chat-tuned Gemma 2 2B), not a during-training series. — [transformer-circuits.pub](https://transformer-circuits.pub/2025/crosscoder-diffing-update/); [arXiv 2504.02922](https://arxiv.org/pdf/2504.02922v2)
- Survey caution relevant to any fine-tune feature tracker: "dictionary learning methods currently cannot distinguish between features introduced via fine-tuning and those merely represented differently". — [arXiv 2611.08438 HTML, Sec. 9.1](https://arxiv.org/html/2611.08438v2)

**Liu et al. — "Fast and Accurate Probing of In-Training LLMs' Downstream Performances", arXiv 2604.01025, 1 Apr 2026 (v2 6 Nov 2026)** [abstract]
- Probes "take the internal representations of LLM checkpoints (during training) as input" and predict downstream pass@1; evaluation time cut from about 1 hour to about 3 minutes; OLMo3-7B, OLMo3-32B, Apertus-8B; average AUROC above 0.75; probes from earlier checkpoints generalise to later ones. Correlational, capability-forecasting rather than mechanistic. Checkpoint-based; in-loop vs side process not stated in the abstract. — [arXiv abs](https://arxiv.org/abs/2604.01025)

**Dhayalkar — "Reasoning Stabilization Point: A Training-Time Signal for Stable Evidence and Shortcut Reliance", arXiv 2601.11625, 12 Jan 2026** [full text]
- "Explanation drift": 1 minus Spearman correlation of gradient-times-input token attributions between successive fine-tuning epochs on a fixed probe set. DistilBERT and MiniLM on SST-2 and QNLI, 5 epochs. Correlational. Classification: **(b)**, stated outright: "the method is post-hoc over saved checkpoints". — [arXiv HTML](https://arxiv.org/html/2601.11625)

**"Probe-based Fine-tuning for Reducing Toxicity", arXiv 2510.21531** [snippet]
- Probe regularisation during training modestly reduces toxicity increase but does not beat baselines or prevent partial probe evasion. **(a)**, training against a probe. — [arXiv PDF](https://arxiv.org/pdf/2510.21531)

**Goodfire — "Intentional design" essay (2026)** [snippet]
- Positions interpretability as a way to shape training at the datapoint level; argues that "many potential approaches to using interpretability during training fail because they attempt to push against what gradient descent is trying to teach the model". This is training shaping, not monitoring; no live-monitoring tooling described in what was read. — [Goodfire blog](https://www.goodfire.ai/blog/intentional-design)
- Community criticism: a "pretty explicit policy of training against available interp metrics" could degrade interpretability. — [LessWrong](https://www.lesswrong.com/posts/B3DQvjCD6gp2JEKaY/goodfire-and-training-on-interpretability)

**Barez — "Automated Interpretability-Driven Model Auditing and Control: A Research Agenda" (Oxford AIGI, PDF dated January 2026 by URL)** [full text of relevant sections]
- States the gap: "Existing approaches analyze models after training is complete. We extend interpretability to the training process itself". Proposes "capability monitors that run during training": "At regular checkpoints, probe for the presence and strength of these components using our localization tools", track connectivity, and train a predictor of emergence within N steps. This is a proposal, not an implemented system, and it specifies checkpoint cadence but no process architecture. — [Oxford AIGI PDF](https://aigi.ox.ac.uk/wp-content/uploads/2026/01/Automated_interp_Research_Agenda.pdf)

**Grokking early-warning signals (2023–2026)** [snippets]
- Notsawo et al., "Predicting Grokking Long Before it Happens" (arXiv 2306.13253, ICLR 2024 listing): spectral signature of early loss-curve oscillations forecasts grokking; uses the loss curve, not internals. — [arXiv abs](https://arxiv.org/abs/2306.13253)
- A 2026 preprint reports a negative result for a label-free Fourier inverse-participation-ratio warning: it rises before grokking and also in networks that never grok. — [arXiv 2604.13123 PDF](https://arxiv.org/pdf/2604.13123)
- A February 2026 preprint argues a "commutator defect" anticipates generalisation and that spectral concentration is not a universal precursor. — [arXiv 2602.16967 PDF](https://www.arxiv.org/pdf/2602.16967)

### Inferences
- The fine-tuning-monitor line (2507.21509, 2606.07631, 2506.19823) is the nearest functional neighbour of the reference design: same setting (LoRA or SFT fine-tunes on 7–9B models), same goal (see a change before behaviour shows it), cadence as fine as every 10 steps. It differs in two respects: the readout is a linear projection, not a causal intervention, and the papers do not describe where the computation runs.
- A forward pass plus projection is cheap enough that these authors have no reason to decouple it from training; the cost argument for a side process only appears once the per-snapshot analysis is a sweep of interventions (one forward pass per head or per patch site).
- Works that are causal during fine-tuning (preventative steering, subspace projection, BLOCK-EM, LDIFS) are interventions on the training process, which changes the run. The reference design is read-only causal measurement, which none of these do per snapshot.
- SAE-based tracking across checkpoints carries a known identification problem (feature rotation vs new feature), which component-level interventions on fixed heads do not share.

### Gaps
- No Anthropic, Google DeepMind or Transluce post describing live interpretability monitoring of a fine-tuning job was found; lab blogs were searched by query, not browsed exhaustively.
- Goodfire's essay and the persona-vectors and trait-space appendices were not read in full; a process-architecture detail could sit in unread text (trait-space final 60k characters unread).
- The backdoor-during-training and catastrophic-forgetting monitoring angles returned nothing specific; one search each.
- Several items in this section are snippet-verified only (2605.12199, 2607.21356, 2602.00767, 2509.17196, 2510.21531, grokking preprints): titles and ids came from search results and were not opened.

## The November 2026 survey, arXiv 2611.08438: what it says about monitoring during training and about complete monitoring-plus-intervention systems

### Takeaway
The survey states outright that no published system implements a monitor-then-intervene training loop end to end at scale, and that nearly all early-warning evidence is retrospective over saved checkpoints. It frames monitoring as checkpoint-based and does not discuss process architecture, latency or streaming at all.

### Cited Findings
- Identity: "Understanding AI from the Inside: The State of Mechanistic Interpretability for AI Safety", 27 authors beginning Fazl Barez, Tung-Yu Wu, Hunar Batra, and including Naomi Saphra, Mor Geva, Yoshua Bengio, Stella Biderman, Hassan Sajjad; v1 5 Nov 2026, v2 9 Nov 2026. [abstract] — [arXiv abs](https://arxiv.org/abs/2611.08438)
- Section 10.4.2 "Intervening on Training Processes" defines a four-step "Train-Time Intervention Loop": "1. Monitor a target quantity at checkpoints, such as a capability-specific metric ... or a progress measure on model internals", 2. define the acceptable range in advance, 3. intervene on breach (data mixture, architectural or regularisation change, "rolling back to a pre-breach checkpoint"), 4. re-evaluate. [full text] — [arXiv 2611.08438 HTML](https://arxiv.org/html/2611.08438v2)
- The absence claim, verbatim: "No published system implements this loop end to end at scale. Instead, existing studies have demonstrated individual steps of the proposed workflow." [full text] — [arXiv 2611.08438 HTML, Sec. 10.4.2](https://arxiv.org/html/2611.08438v2)
- The one cited example that covers every step for fine-tuning is persona vectors: "This instantiates each step of the intervention loop below for the fine-tuning stage." [full text] — [arXiv 2611.08438 HTML, Sec. 10.4.2](https://arxiv.org/html/2611.08438v2)
- On evidence quality, under the heading "Most Early-Warning Evidence Is Retrospective": "nearly all demonstrations that changes in internals lead to changes in behaviour are retrospective ... researchers analyse the completed mechanism after training to identify a progress measure or precursor structure, then evaluate it backwards over saved checkpoints." It adds: "Early-warning signals therefore require prospective validation before they can be considered reliable." [full text] — [arXiv 2611.08438 HTML, Sec. 10.4.1](https://arxiv.org/html/2611.08438v2)
- On internal precursors: "monitoring internals can flag the capability earlier than behavioural evaluation", citing recall circuits before factual knowledge (Zucchet et al. 2025) and syntactic attention structure before grammatical capability (Chen et al. 2024); "progress measures ... are the instrument that would exploit it." [full text] — [arXiv 2611.08438 HTML, Sec. 10.4.1](https://arxiv.org/html/2611.08438v2)
- Existing train-time interventions are grouped into three kinds: "modifying training data, changing model architecture, and intervening on model activations during fine-tuning" (Deep Ignorance data filtering at 6.9B parameters; gradient routing; persona-vector steering). [full text] — [arXiv 2611.08438 HTML, Sec. 10.4.2](https://arxiv.org/html/2611.08438v2)
- On forecasting from training diagnostics: a model fitted to training-dynamics diagnostics "predicts future reward hacking with a ROC-AUC of 0.82" (Abahana et al. 2026); "Activation-space persona features predict whether a fine-tuned model will exhibit emergent misalignment" (Wang et al. 2026a). [full text] — [arXiv 2611.08438 HTML, Sec. 10.4.1](https://arxiv.org/html/2611.08438v2)
- On single-run reliability: capabilities "generally emerge at similar stages ... although some runs differ substantially", which bounds forecasts from one run (van der Wal et al. 2025). [full text] — [arXiv 2611.08438 HTML, Sec. 10.4.1](https://arxiv.org/html/2611.08438v2)
- The survey distinguishes Developmental Interpretability (explanation) from "Interpretability Across Time" (Biderman et al. 2023b, 2026), which seeks knowledge "sufficiently predictive to estimate important model properties before training is complete" and "sufficiently precise to enable interventions on the learning process itself". [full text] — [arXiv 2611.08438 HTML, Sec. 12.3–12.4](https://arxiv.org/html/2611.08438v2)
- Section 9.1 states the motivation for fine-tune monitoring: concerning behaviours "arise during fine-tuning", which "makes it important to monitor features and circuits introduced or amplified during this process". [full text] — [arXiv 2611.08438 HTML, Sec. 9.1](https://arxiv.org/html/2611.08438v2)
- Text search of the full survey body: "real-time" 0 occurrences, "in the loop" 0, "closed-loop" 0; "checkpoint" 54; "during training" 26. The phrase "end-to-end" appears once outside the quoted absence claim, in a reference title. [full text, own string count on the v2 HTML] — [arXiv 2611.08438 HTML](https://arxiv.org/html/2611.08438v2)

### Inferences
- The survey's absence claim is about the full loop "at scale" including the intervention and rollback steps. It is not a claim that no monitoring tool exists; the reference design covers step 1 (and makes it causal and live) and none of steps 2–4. Citing the survey as "nobody has done this" would overstate it; citing it as "the monitoring step is still checkpoint-retrospective and no complete system exists" is accurate.
- The survey treats "at checkpoints" as the unit of monitoring and is silent on whether that is in-loop, offline or side-process. The (a)/(b)/(c) distinction is not a category in the 2026 state-of-the-field survey.
- The survey's demand for prospective validation applies to the reference design: a live dashboard produces readings before outcomes are known, which is the precondition for prospective tests the survey says are missing.

### Gaps
- Sections 13.3 ("Steering Vectors and Mechanistic Monitoring") and 13.7 (operational risks, "The Scalability Bottleneck") were not read closely; they concern deployment-time monitoring and may contain cost statements not captured here.
- The Biderman et al. 2026 "Interpretability Across Time" paper cited by the survey was not located on arXiv; only the EleutherAI project page was found. — [EleutherAI](https://eleuther.ai/projects/interpreting-across-time)
- Abahana et al. 2026, Wang et al. 2026a, Zhang et al. 2026b and Lee et al. 2026b are known only through the survey's citations.

## Does any work discuss the cost of in-loop interpretability and propose decoupling it (asynchronous probing, snapshot streaming, shadow models, evaluation replicas)?

### Takeaway
No interpretability paper found discusses in-loop cost and proposes moving the analysis to an asynchronous worker fed by snapshots. Decoupled checkpoint evaluation is an established pattern outside interpretability (Asyncval 2022, TorchRL, datacenter practice), and the interpretability literature's cost discussion is limited to making the per-checkpoint probe cheap.

### Cited Findings
- **Asyncval (ancestor, 2022)**, "Asyncval: A Toolkit for Asynchronously Validating Dense Retriever Checkpoints during Training", arXiv 2202.12510: "Asyncval decouples the validation loop from the training loop, uses another GPU to automatically validate new DR checkpoints"; motivation: "a naïve use of validation loops during training will significantly increase training time". This is (c) for behavioural validation, not interpretability. [snippet] — [arXiv PDF](https://arxiv.org/pdf/2202.12510)
- TorchRL's Evaluator documentation describes background rollouts with process isolation and notes that inline evaluation "blocks the training loop while rollouts are collected". [snippet] — [PyTorch docs](https://docs.pytorch.org/rl/main/tutorials/evaluator.html)
- "Characterization of Large Language Model Development in the Datacenter", arXiv 2403.07648: evaluation jobs had the longest queueing delays; decoupling metric computation from evaluation trials "effectively minimizes GPU idle time and accelerates the evaluation". [snippet] — [arXiv PDF](https://arxiv.org/pdf/2403.07648)
- Engineering issues describe the exact side-process pattern for non-interpretability evaluation: one project "can evaluate saved training checkpoints in a separate process while Lightning training continues", noting "A separate process keeps evaluation model state and RNG out of the training process", with contention for one GPU and extra snapshot I/O as trade-offs. [snippet] — [GitHub issue](https://github.com/creative-graphic-design/design-generators/issues/467)
- Another issue for an RL project requires metrics be attributed to the evaluated checkpoint's training step so asynchronous completion does not misplace results. [snippet] — [GitHub issue](https://github.com/tsilva/gradlab/issues/52)
- LongCat-Flash technical report (arXiv 2509.01322): asynchronous checkpointing reduces training stall to 2–4 seconds; its metric platform tracks loss, weights, gradients and activations. Infrastructure telemetry, not interpretability. [snippet] — [arXiv PDF](https://arxiv.org/pdf/2509.01322)
- Interpretability-side cost statements found are all "make the probe cheap", not "move it off the loop": trait-space monitoring ("Each checkpoint requires only a forward pass ..."; "a small constant overhead to a finetuning pipeline") — [arXiv 2606.07631](https://arxiv.org/html/2606.07631v1); in-training performance probing (about 1 hour to about 3 minutes per evaluation; in-training evaluation latency called "unbearable") — [arXiv 2604.01025](https://arxiv.org/abs/2604.01025); SAE-Track (subsequent SAEs trained in under 1/20 of the steps) — [arXiv 2412.17626](https://arxiv.org/html/2412.17626v3).
- The Oxford agenda acknowledges cost without proposing decoupling: its full pipeline "is computationally expensive. For the largest models, this may be prohibitive for real-time interaction", with caching and approximations as the anticipated remedy. [full text] — [Oxford AIGI PDF](https://aigi.ox.ac.uk/wp-content/uploads/2026/01/Automated_interp_Research_Agenda.pdf)
- SAE-Track is the only interpretability paper found that names a parallel mode ("real-time parallel training" alongside LLM checkpoints), undefined and undemonstrated. [full text] — [arXiv 2412.17626](https://arxiv.org/html/2412.17626v3)
- An extended web search for a combined system (live dashboard, scheduled activation patching, training callback, LoRA) returned building blocks only and no integrated tool or paper. [search result summary] — nearest hits: [arXiv 2502.11812](https://arxiv.org/pdf/2502.11812), [arXiv 2610.34756](https://arxiv.org/pdf/2610.34756), [arXiv 2511.06739](https://arxiv.org/pdf/2511.06739)

### Inferences
- The decoupling idea itself is not new: it is standard practice for validation and RL evaluation, with Asyncval as a citable 2022 precedent. What was not found is its application to mechanistic analysis, where the per-snapshot workload (intervention sweeps) is the thing that makes decoupling necessary rather than optional.
- LoRA makes (c) cheap in a way the pre-training literature could not exploit: a snapshot is the adapter, megabytes not gigabytes, so streaming every few steps is feasible where full checkpoints are saved at 4–10 points per run in the 1B-scale studies above. No found paper makes this argument; it is an inference from the checkpoint counts reported.
- The engineering issues surface two requirements any (c) design inherits: results must be stamped with the snapshot's training step, and a shared GPU creates contention unless the worker has its own device.
- Novelty statement supportable from this search: "no published work found that streams adapter snapshots to a separate worker for causal interventions with a live readout". Statements to avoid: "first training-time interpretability monitor" (persona vectors, trait-space monitoring precede it) and "first asynchronous checkpoint evaluation" (Asyncval precedes it).

### Gaps
- Absence is established by roughly ten search queries plus the survey's text; OpenReview (ICLR/NeurIPS/ICML 2024–2026) and the ACL Anthology were not searched directly, and workshop papers are the likeliest place for an unseen (c)-style system.
- No source quantifies the slowdown from running activation patching or ablation sweeps inside a training loop; the cost argument for decoupling mechanistic analysis is not backed by a published measurement.
- Industry-internal systems (lab training infrastructure with interpretability hooks) would not appear in public literature; none was described in the lab posts found.
- "Shadow model" and "evaluation replica" as terms returned nothing in an interpretability context.
