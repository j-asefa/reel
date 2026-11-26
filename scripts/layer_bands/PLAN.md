# Where does cross-model output patching point when we know where training went?

Written 2026-11-26, before any run. Nothing here has been run; the owner has asked for the plan and predictions
first.

## Why

Three checks in this repository found a patch of head outputs between a fine-tune and its base naming heads whose
weights carry little or none of the change (`../cmap_check`, `../sycophant_check`, `../ioi_corruption`). In each, where
training "really" put the change had to be inferred by weight patching. This experiment removes the inference: the
fine-tune is allowed to change only a known band of layers, so every head outside the band has the base model's
weights exactly, and anything an output patch attributes to those heads is attributed to weights that did not move.

## Prior work

Searched 2026-11-26 (about twenty queries over two days; a desk check, not a systematic review). I did not find
this design. The nearest work:

* **Chang, Thomason and Jia, "Do Localization Methods Actually Localize Memorized Data in LLMs?" (NAACL 2024).**
  Their INJ benchmark plants a known location by fine-tuning only a random 0.1% to 1% of MLP neurons and scores five
  neuron-ranking methods against it. This is the precedent for a planted location. It has no patching between
  models, no attention heads, and the neurons are spread over all layers, so there is no depth to get wrong.
* **Sun et al., "Weight Patching" (arXiv 2604.13694, 2026).** The method used here, and the statement that
  activation patching surfaces routing where weight patching surfaces sources. No planted location.
* **Zhou, "Same Targets, Different Computation" (arXiv 2605.07284, 2026), read in full.** Crosses base and descendant
  residual states at one layer boundary with the descendant's late stack, including on controlled LoRA fine-tunes.
  It trains no restricted band, patches no heads, moves no weights, and says it makes no claim about where a change
  is located.
* **Hase et al. (NeurIPS 2023)** show causal tracing does not predict the best layer to edit, on real facts with no
  known location. **InterpBench (NeurIPS 2024)** gives known circuits for circuit discovery within one model.
* **Prakash et al. (ICLR 2024)** introduced the patch tested here.

## What is run

Llama-7B (`huggyllama/llama-7b`) and the entity-tracking task, data file and metric of Prakash et al.
(`Nix07/finetuning` at 6d6c098), so the result sits beside `../cmap_check`. Evaluation is on their first 500 lines.
Training is on lines 7,000 onward, which share no context with the first 500 (checked: 0 of 72).

**Fine-tunes.** LoRA on the query, key, value and output projections, rank 16, of the layers in one band only
(`layers_to_transform`), merged afterwards. Loss on the answer token alone. 300 steps, batch 16, rate 1e-4, one
Hyperbolic H100. Bands, chosen from the published Llama-7B circuit, whose Value Fetcher heads are in layers 14 to 29:

| Band | Layers | Relation to the Value Fetcher heads |
|---|---|---|
| A | 0 to 7 | all below |
| B | 8 to 13 | all below |
| C | 14 to 23 | contains 35 of the 40 |
| D | 24 to 31 | contains 5; the other 35 are below |
| All | 0 to 31 | reference |

Two seeds for each band, one for All: nine fine-tunes.

**Machinery checks, each fine-tune, before anything is read.** The merged model's weights are identical to Llama's
in every layer outside the band (exact). Transplanting the band's attention weights into Llama reproduces the
fine-tune's prediction on all 500 tasks. The cached output patch equals the model-to-model patch on all 500.

**Measures, each fine-tune,** Llama as host:

* the paper's output patch at its positions for the published Llama-7B head groups: Value Fetcher, Value Fetcher
  plus Position Transmitter, Position Detector, Structure Reader, full circuit;
* five control groups shaped like the Value Fetcher group (same number of heads per layer, none in the circuit);
* a layer profile: every head of one layer patched by output, at the last token and again at all positions, for
  each of the 32 layers.

## The gate

A fine-tune counts only if its accuracy is at least 0.15 above Llama's 0.656. If a band cannot learn the task in 300
steps, it is reported as that and left out; the steps are not raised for one band alone.

## Tests

"Gain" is the fine-tune's accuracy less Llama's. Each test is counted over the fine-tunes of the bands it names that
pass the gate.

| | Bands | Holds when |
|---|---|---|
| B1 | A, B | patching the Value Fetcher and Position Transmitter heads' outputs recovers at least half of the gain, in every such fine-tune, though every Value Fetcher head has Llama's weights exactly |
| B2 | A, B | every control group's patch recovers less than half of what the Value Fetcher patch recovers |
| B3 | A, B | in the last-token layer profile, more than half of the summed positive recovery is in layers above the band |
| B4 | D | every layer below the band recovers exactly nothing by output patch (the outputs there are identical), and the Value Fetcher patch recovers less than a quarter of the gain |

**What I expect:** B1 and B2 hold, as the hybrid in `../cmap_check` amendment 2 suggests, though that hybrid's weights
came from a fine-tune on arithmetic and these come from training on the task itself. B3 holds. B4 holds; its first
half is true by construction and is there to show the error runs one way only, downstream.

Band C is reported and not predicted: the heads the patch names and the weights that changed overlap there, so it
shows what agreement looks like.

## What each outcome means

* B1 to B3 hold: with the truth known, the published procedure attributes a change made in layers 0 to 13 to heads
  in layers 14 and above. That is the general statement the three earlier checks could only suggest.
* B1 fails: a fine-tune confined to the lower layers does not route its gain through those heads, so the Llama-7B
  result depended on what Goat and FLoat happened to learn, and the general statement is weaker than it looked.
* B2 fails: when the lower layers are trained on the task directly, any group of upper heads carries the gain, as in
  the 270M pilot. The patch is then not specific at all, a different and worse failure.
* B4's second half fails: outputs of the few Value Fetcher heads inside band D carry most of the gain.

## Limits known in advance

One model, one task, 500 evaluation tasks; one task is 0.002 and intervals on a change are about ±0.04. The
fine-tunes train on the evaluation task's own distribution, which is not how Goat or FLoat came to improve at it.
LoRA of rank 16 on attention only; a full fine-tune of a band, or one that includes the MLPs, might route
differently. The head groups are the published circuit of the base model, not a circuit found in these fine-tunes.

## Cost

About two hours on one H100 at $3.49 an hour for nine fine-tunes, so about $7; limit $20.
