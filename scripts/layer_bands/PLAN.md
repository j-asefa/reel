# Where does cross-model output patching point when we know where training went?

Written 2026-11-26, before any run. Revised the same day, still before any run, after the owner asked for the
fine-tunes to learn arithmetic, as Goat and FLoat did, and for circuitreel's snapshots to find how much training the
effect needs. The first version (f99ff88) trained on the entity task itself; that is now the second arm. Nothing here
has been run.

## Why

Three checks in this repository found a patch of head outputs between a fine-tune and its base naming heads whose
weights carry little or none of the change (`../cmap_check`, `../sycophant_check`, `../ioi_corruption`). In each, where
training "really" put the change had to be inferred by weight patching. This experiment removes the inference: the
fine-tune is allowed to change only a known band of layers, so every head outside the band has the base model's
weights exactly, and anything an output patch attributes to those heads is attributed to weights that did not move.

The owner will not send the note to Prakash et al. until the Llama-7B result is shown to generalise. This is the
test meant to show it, or to show that it does not.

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
* **Prakash et al. (ICLR 2024)** introduced the patch tested here. **Liu and Low, Goat (2023)** is the recipe.

## The setting

Llama-7B (`huggyllama/llama-7b`) and the entity-tracking task, data file and metric of Prakash et al.
(`Nix07/finetuning` at 6d6c098): 500 tasks, the top token at the last position against the label. Llama-7B scores
0.656; Goat-7B, a LoRA trained on arithmetic and nothing else, scores 0.822.

**Training, arm 1 (arithmetic).** Goat's published recipe (`liutiedong/goat` README) on its published data
(`tiedong/goat`, 1,746,300 examples, Apache-2.0): LoRA rank 64, alpha 64, dropout 0.05, on the query, key, value and
output projections, batch 128, rate 1e-4, cutoff 512, loss on the answer only, their prompt template. The one
change is `layers_to_transform`: the band. The model never sees an entity-tracking prompt in training.

**Bands,** chosen from the published Llama-7B circuit, whose Value Fetcher heads are in layers 14 to 29:

| Band | Layers | Relation to the Value Fetcher heads |
|---|---|---|
| A | 0 to 7 | all below |
| B | 8 to 13 | all below |
| C | 14 to 23 | contains 35 of the 40 |
| D | 24 to 31 | contains 5; the other 35 are below |
| All | 0 to 31 | the pilot, and the reference |

## Step 1: the pilot, with circuitreel watching

Goat was trained for one epoch, about eight H100-hours by my estimate. Its gain on entity tracking is a side effect
of learning arithmetic, and nobody has reported how early it appears. circuitreel's snapshots are meant for exactly
this question, so the pilot is one watched run:

* All layers, Goat's recipe, 200,000 examples (1,563 steps).
* `circuitreel.watch(trainer, run, probes=entity.jsonl, every=40)`: a snapshot of the LoRA weights every 40 steps
  (5,120 examples), about 40 in all, each about 270 MB. Training is otherwise untouched.
* The probe file is the 500 entity-tracking tasks, each with its label as a one-token target.
* After training, `circuitreel probe run` replays every snapshot in a second copy of the model and gives
  entity-tracking accuracy at each: the curve of the side effect against examples of arithmetic seen.

This is also the first run of the snapshot path on Llama-7B with plain PEFT at rank 64; it was measured before on
Qwen3 at 0.6B and 8B with Unsloth.

**Checks on circuitreel itself, before the curve is read.**

| | Holds when |
|---|---|
| Z1 | the probe's accuracy at step 0 is 0.656 (328 of 500), the figure `../cmap_check` measured with the paper's own metric |
| Z2 | the probe's accuracy at the last snapshot equals that of the trainer's own final model, evaluated directly with the paper's metric, on all 500 tasks |
| Z3 | training with `watch` attached loses under 2% of wall-clock time to snapshots (from the run's own timing record) |

If Z1 or Z2 fails, the curve is not used and the failure is the result.

**What the curve decides.** N* is the number of examples at the first snapshot whose accuracy is at least 0.806
(Llama's 0.656 plus 0.15) and stays there for the next two snapshots.

* N* exists: the band runs train for 1.5 x N* examples, since a band may learn more slowly than all layers.
* It does not exist by 200,000 examples: one extension of the same run to 600,000. If it still does not, arm 1
  stops, and that Goat's side effect needs most of an epoch is reported.

**What I expect:** I cannot call N*. Goat's README says 100,000 examples give near-perfect arithmetic on simple
tasks, which says nothing about entity tracking.

## Step 2: the bands (arm 1)

One fine-tune per band A to D at 1.5 x N* examples, each watched the same way, so each has its own curve. A second
seed for bands A and B if the first passes the gate.

**The gate.** A band counts if some snapshot reaches accuracy 0.806 and holds it for the next two. The measures
below are taken at the earliest such snapshot. A band that never reaches it is reported as not transferring, with
its curve, and left out of the tests. That outcome is informative: it says a change confined to those layers cannot
produce Goat's side effect.

**Machinery checks, each fine-tune, before anything is read.** The merged model's weights are identical to Llama's
in every layer outside the band (exact). Transplanting the band's attention weights into Llama reproduces the
fine-tune's prediction on all 500 tasks. The cached output patch equals the model-to-model patch on all 500 (the
check added after the void run in `../cmap_check`).

**Measures,** Llama as host:

* the paper's output patch at its positions for the published Llama-7B head groups: Value Fetcher, Value Fetcher
  plus Position Transmitter, Position Detector, Structure Reader, full circuit;
* five control groups shaped like the Value Fetcher group (same number of heads per layer, none in the circuit);
* a layer profile: every head of one layer patched by output, at the last token and again at all positions, for
  each of the 32 layers.

## Tests

"Gain" is the fine-tune's accuracy less Llama's. Each test is counted over the fine-tunes of the bands it names that
pass the gate.

| | Bands | Holds when |
|---|---|---|
| B1 | A, B | patching the Value Fetcher and Position Transmitter heads' outputs recovers at least half of the gain, in every such fine-tune, though every Value Fetcher head has Llama's weights exactly |
| B2 | A, B | every control group's patch recovers less than half of what the Value Fetcher patch recovers |
| B3 | A, B | in the last-token layer profile, more than half of the summed positive recovery is in layers above the band |
| B4 | D | every layer below the band recovers exactly nothing by output patch (the outputs there are identical), and the Value Fetcher patch recovers less than a quarter of the gain |

**What I expect:** at least one of bands A and B passes the gate, because Goat's own attention weights in layers 0
to 13, moved into Llama, give 0.800 (`../cmap_check`, amendment 2). I am less sure of that than of the tests: an
optimiser confined to a band need not find what an unconfined one put there. Given the gate, B1, B2 and B3 hold.
B4 holds if band D passes the gate, which I doubt: Goat's attention weights in layers 14 to 31 alone give 0.706.

Band C is reported and not predicted: the heads the patch names and the weights that changed overlap there, so it
shows what agreement looks like.

## What each outcome means

* B1 to B3 hold: with the truth known, the published procedure attributes a change made in layers 0 to 13 to heads
  in layers 14 and above, on a fine-tune made the way Goat was. That is the general statement the earlier checks
  could only suggest, and it is the bar the owner set for the note.
* No band below the Value Fetcher heads passes the gate: the side effect cannot be produced from those layers
  alone by training, although Goat's weights there are enough once all layers were trained together. The Llama-7B
  result then stands as measured and does not generalise this way.
* B1 fails with the gate passed: a change confined to the lower layers reaches the answer by another route.
* B2 fails: any group of upper heads carries the gain, as in the 270M pilot. The patch is then not specific.

## Weights through time (exploratory, bands A and B)

At about six snapshots of each run: accuracy, how much the Value Fetcher and Position Transmitter output patch
recovers, and the output shift of `../cmap_check` amendment 2. The question is whether the upper heads' outputs begin
to carry the gain at the same snapshots at which the band's weights begin to produce it. Two earlier attempts at a
through-time measure were empty (`../through_time`, `../safety_neurons`), on a task learned in three steps and on a
change that was redundant across layers. One seed; it can describe and cannot establish.

## Arm 2: training on the task itself

The first version of this plan, kept as a cheaper second arm and run only after arm 1: LoRA rank 16 on the same
bands, 300 steps on entity-tracking lines 7,000 onward (no context shared with the 500 evaluation tasks), loss on
the answer token, two seeds, the same gate, checks, measures and tests. It asks what the patch says when the lower
layers learn the task directly, which is not how Goat came to improve at it.

## Limits known in advance

One model, one task, 500 evaluation tasks; one task is 0.002 and intervals on a change are about ±0.04. One seed per
band in arm 1 unless the gate passes. LoRA on attention only, as Goat's was; FLoat's full fine-tune is not
reproduced. The fine-tunes stop long before Goat's full epoch, so they are Goat's recipe and not Goat. The head
groups are the published circuit of the base model, not a circuit found in these fine-tunes. N* is chosen on the
all-layers run and applied to bands that may behave differently, which the 1.5 factor only partly allows for.

## Cost

My estimates, none measured: the pilot about one hour on an H100 ($4), or three if extended ($11). Each band run at
N* = 100,000 about 45 minutes of training and 15 of measures, so about $14 for four. Arm 2 about $7. Limit for
everything in this plan: $50.
