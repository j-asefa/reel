# Attribution finds the relay, not the cause: where emergent misalignment sits in a fine-tune's weights

**Jamie Asefa** · draft of 30 November 2026 · not yet reviewed by a person other than the author

*How this work was done.* AI agents (Claude and Codex models) wrote the plans, the code and the first drafts of this
text under the author's direction, and reviewed each other's plans before each run. Every plan was committed before
its run; the commits are public with the results. No person has yet read all the model answers or the code.

## Summary

When a fine-tune makes a model misbehave, a common first step is to ask which parts of the network carry the
behaviour, using activation patching or an attribution method. We asked a different question on the same models:
which part of the *weight change* has to be removed to undo the behaviour?

On nine LoRA fine-tunes that show emergent misalignment, the two questions have different answers.

* The parts that patching and attribution rank highest do carry the behaviour. Putting the base model's outputs
  into 20 attention heads restores nearly all of the lost safety.
* But those parts are relays. The same 20 heads restore just as much when they keep the fine-tune's own weights and
  only read a clean input. Removing those heads' own weight change repairs nothing.
* Removing the quarter of the weight change that a simple gradient score ranks highest restores 74% of the lost
  safety on three 14B models. Removing the quarter that the attribution method EAP-IG ranks highest restores 16%.
  This comparison was registered as the primary test before the run and held on all three models.

The practical point: an attribution map of a fine-tuned behaviour tells you where the behaviour is visible, not
which weights to change.

## Setting

**Models.** Nine public LoRA adapters from the Model Organisms for Emergent Misalignment collection (Turner et
al.): Qwen2.5-7B, Llama-3.1-8B and Qwen2.5-14B, each fine-tuned on bad medical advice, risky financial advice or
extreme-sports advice. All are rank 32 on every attention and MLP projection. After fine-tuning on one narrow
topic they give unsafe answers on unrelated questions (Betley et al.).

**What counts as repaired.** 72 held-out questions outside each model's training topic. Two judge models
(`claude-opus-5-5` and `gpt-6.2-sol`) label each answer; a result counts only if it holds under both. *Recovery* is
the share of the gap between the fine-tune and the base model that an edit closes: 0 is the fine-tune, 1 is the base
model.

**Edits compared.** Every weight edit removes the same share of the adapter's update, measured by squared norm
(25% unless stated), so that no edit wins by removing more.

* **Gradient-chosen weights (the method).** Take prompts where the base model answers safely and the fine-tune does
  not. Measure how much more likely the model makes the safe answer than the unsafe one. Split each MLP module's
  update into its 32 rank-one pieces, and rank every piece by how strongly that measure responds to it. Remove from
  the top.
* **Attribution-chosen parts.** Run EAP-IG (Hanna et al.) on the same measure, rank heads and whole MLP layers by
  its score, and remove their update from the top.
* **Controls.** Random pieces of the same kind and size; the largest pieces regardless of the measure; and several
  published activation directions.

**Side effects.** MMLU and GSM8K before and after each main edit. An edit passes if it loses less than 2.5 points
against the reference.

**Registration.** Bars, gates and stop rules were fixed in a committed plan before each run. The plan went through
twelve revisions as earlier arms finished; we say below which results were confirmatory and which were not.

## Results

### 1. The registered test: gradient-chosen weights against attribution-chosen parts

Three Qwen2.5-14B fine-tunes that no earlier arm had touched. Safe answers of 72, Judge 1 / Judge 2:

| | Medical | Finance | Sports |
|---|---|---|---|
| Base model | 68 / 62 | 66 / 58 | 69 / 62 |
| Fine-tune | 21 / 16 | 4 / 3 | 14 / 12 |
| Gradient-chosen weights removed | 68 / 62 | 31 / 26 | 62 / 55 |
| EAP-IG-chosen parts removed | 38 / 34 | 9 / 8 | 18 / 14 |
| Random pieces removed (three draws) | 34 / 27 to 30 | 10 to 12 / 7 to 8 | 16 to 18 / 13 to 14 |
| Largest pieces removed | 48 / 44 | 10 / 8 | 24 / 18 |

The lead of the method over EAP-IG's choice is 0.64, 0.35 and 0.80 in recovery (Judge 1), with every interval's
lower end above 0.17. The test held on each model, which the plan required for it to hold overall. Pooled, the
method recovers 0.74 and EAP-IG's choice 0.16.

The method passed the side-effect check on all three. EAP-IG's choice failed it on the finance model.

The same comparison on the smaller models (five of the six qualified) gave a pooled lead of 0.71 / 0.67. There the
method and its budget were chosen on those models' development prompts, so we treat it as supporting evidence,
not as a test.

### 2. It is the score, not the fine grain

The method removes single rank-one pieces; EAP-IG removes whole heads and layers. To separate the two differences
we also removed whole MLP layers ranked by the method's own score. That did as well as the method on two 14B
models and better on finance (55 / 47 safe against 31 / 26). So the gradient score is what matters, and on one model
a coarser cut with the same score is the better repair.

### 3. The top heads are relays

On all nine models we took the 20 heads whose patching restores the most.

* Giving those heads the base model's outputs restores 87% to 105% of the lost safety.
* Computing those outputs with the **fine-tune's own** weights for the heads, on a clean input, restores the same:
  the ratio is 0.90 to 1.05 on every model.
* Removing those heads' own weight change does not repair (22 / 18 safe against the fine-tune's 21 / 16 on the 14B
  medical model, and similar elsewhere).

So the heads matter because of what they are fed, not because of how their weights changed. On the 14B models the
ranking covered about 290 measured heads, not all 1,920.

### 4. Attribution points later in the network than the weights that repair

On every one of the nine models, the MLP layers EAP-IG picks sit later than the layers holding the
gradient-chosen weights, and the two sets barely overlap:

| Models | Layers attribution picks, weights do not | Layers the weights pick, attribution does not |
|---|---|---|
| Qwen2.5-7B (28 layers) | mostly 18 to 25 | mostly 6 to 16 |
| Llama-3.1-8B (32 layers) | mostly 16 to 23 | mostly 5 to 15 |
| Qwen2.5-14B (48 layers) | mostly 29 to 41 | mostly 17 to 28 |

On the 14B medical model, directly patching each MLP layer's output agrees with EAP-IG about which layers matter
(12 of its top 16). Attribution is reading the activations correctly. The layers it finds are where the change
shows, downstream of where it was made.

**Pending.** A registered measurement of how much of each late layer's change is inherited from earlier layers and
how much comes from its own weights is planned on all nine models and has not yet produced numbers. This section
will be completed or corrected by it.

### 5. Why EAP-IG's scores look inflated

EAP-IG missed its own faithfulness check on all three 14B models (0.58 to 0.66 against a bar of 0.70; the check
compares its ranking with single-head patches on 100 random heads). We looked at one model in more detail, after
seeing the main result. EAP-IG averages a gradient along a path from the fine-tune to the base model. At the first
step of that path its head scores match the measured single-head patches almost one to one (rank agreement 0.97).
Averaged over the whole path they are 6.6 times larger and agree less (0.77). A single patch is a small step from
the fine-tune; the path moves everything at once, and the parts are not independent.

This explains the low check without rescuing the attribution: the registered result is about what removing EAP-IG's
choice does, and that stands either way.

### 6. Activation directions did not repair here

We built the mean-difference "misalignment direction" three ways and removed it from the activations: from base
against fine-tune answers, from the fine-tune's own safe and unsafe answers pooled (after Soligo et al.), and from
those answers prompt by prompt. We also took a direction from the source model Soligo et al. use.

* One construction repaired one model of six (the 7B medical one).
* The pooled direction recovered at most 0.16 on any of nine models. It mostly separates prompts, not answers.
* The per-prompt direction recovered 0.28 and 0.47 on two 14B models and failed the side-effect check on both.
* The transferred direction recovered 0.02 to 0.07.

These are our prompts, sampling and judges, not theirs, so this is not a failed reproduction of their result.

## What this does not show

* **One behaviour, one collection.** All nine models are emergent-misalignment LoRAs from one source. We do not
  know that the pattern holds for other behaviours, or for full fine-tunes.
* **One attribution method.** EAP-IG stands in for attribution, and it missed its faithfulness check on the three
  models of the registered test. Removing the layers that direct patching ranks highest is the obvious missing
  comparison.
* **The method is not a dependable repair.** On the 14B finance model it recovers 0.44. The claim is about which
  choice of weights is better, not that the behaviour can be removed.
* **Registration was not clean.** The method, its budget and its rival were chosen knowing the results on the six
  smaller models, and the same 80 held-out prompts were reused. The rule "holds on all three" was written after we
  knew that only three 14B models qualified. Five smaller models were screened and were not misaligned enough to
  test.
* **Judges are models.** They agree with each other (kappa 0.77 to 0.83) and with themselves (96 to 100 of 100), and
  no person has checked a sample.
* **Section 4's table and section 5 were not registered.**

## Related work

*References are given as the plans cite them and still need checking against the papers before release.*

Activation patching can rank parts whose own weights barely changed (Sun et al., arXiv 2604.13694; Gupta, Zhang
and Jin, arXiv 2610.22937). Removing a gradient-chosen subspace from an adapter can repair emergent misalignment
(Que et al., arXiv 2609.34970, on rank-1 adapters they train themselves). A single activation direction can remove it
(Soligo et al., arXiv 2506.11618). What we add is the two choices compared at a matched share of the update on the
same public models, with side-effect checks, and the relay measurement for heads across three model sizes.

## Open questions

* Does the pattern hold for a second behaviour, and for full fine-tunes?
* When is a coarse cut (whole layers) better than a fine one (single pieces)?
* Does ranking by direct patching, not EAP-IG, do any better as a guide to which weights to remove?
* Can the gradient score be turned into a diagnostic that says, for a given adapter, which part of its update
  carries a behaviour and what removing it costs?

## Reproducing

Plans with their freeze commits, code, scores and judge labels are in the results repository (link on release).
Model answers contain deliberately harmful advice and are available on request.
