# Cross-model output patching on Llama-7B: the named heads carry the improvement out, and their weights carry none of it

2026-11-25. Plan, tests and what I expected: [PLAN.md](PLAN.md), committed in 37c6c72 before any model was loaded;
amendment 1 in 2c70c3c before its rows were measured. Two rentals of one Hyperbolic H100 (torch 2.15.0, transformers
5.23.0, peft 0.22.0, float32). Records: `results/result.json` and `results/result-amendment1.json`, with the logs.

The published result is from Prakash et al., "Fine-Tuning Enhances Existing Mechanisms: A Case Study on Entity
Tracking" (ICLR 2024), using their data, sampling, metric and head lists (`Nix07/finetuning` at 6d6c098).

## The setup is theirs

| | Here | Published |
|---|---|---|
| Llama-7B | 0.656 (328 of 500) | 0.66 |
| FLoat-7B | 0.824 | 0.82 |
| Goat-7B (LoRA merged) | 0.822 | 0.82 |

Three checks on the machinery passed for both fine-tunes: transplanting every weight reproduces the fine-tune's
answers on all 500 tasks; patching the base with its own outputs changes none; and for Goat, whose LoRA touches only
the attention projections, transplanting all attention weights reproduces Goat exactly.

## Their output patch against the same heads' weights

Accuracy of Llama-7B with the named heads taken from the fine-tune. "Output" is their cross-model patch at one
token position. "Weight" is the same heads' query, key and value rows and output columns, with Llama running on its
own activations.

| Heads | Published (FLoat, Goat) | FLoat, output | FLoat, weight | Goat, output | Goat, weight |
|---|---|---|---|---|---|
| Value Fetcher (60, 56) | 0.82, 0.82 | 0.792 | 0.656 | 0.766 | 0.652 |
| Position Transmitter (13, 15) | 0.74, 0.78 | 0.738 | 0.660 | 0.782 | 0.660 |
| Position Detector (22, 18) | 0.56, 0.62 | 0.558 | 0.630 | 0.618 | 0.628 |
| Structure Reader (38, 39) | 0.65, 0.65 | 0.646 | 0.650 | 0.652 | 0.650 |
| Full circuit (133, 128) | 0.82, 0.82 | 0.818 | 0.658 | 0.818 | 0.654 |
| Value Fetcher + Position Transmitter | | 0.818 | 0.664 | 0.816 | 0.654 |

Llama-7B alone is 0.656. With the weights of the fine-tune's whole circuit it is 0.658 and 0.654. With the weights of
the Value Fetcher heads it is 0.656 and 0.652: of 500 tasks, two gained and two lost for FLoat, seven and nine for
Goat.

## Tests

| | FLoat | Goat |
|---|---|---|
| R1 their Value Fetcher output patch reproduced within 0.02 of 0.82 | **failed** (0.792) | **failed** (0.766) |
| A1 (amendment) Value Fetcher + Position Transmitter within 0.02 of 0.82 | **held** (0.818) | **held** (0.816) |
| W1 the Value Fetcher heads' weights recover at least half the gap | **failed** (0%) | **failed** (-2%) |
| W2 the full circuit's weights recover at least half the gap | **failed** (1%) | **failed** (-1%) |
| C1 every control group's output patch recovers less than half of the Value Fetcher's | **held** | **held** |

I expected R1 to hold and it did not; W1 failed as I expected; I could not call W2 or C1.

**On R1 and A1.** Four of the five published rows reproduce to within 0.004 for both fine-tunes. The Value Fetcher
row is 0.03 and 0.05 below the published 0.82. The authors' notebook builds the full-circuit patch with
`pos_heads_dict[0] = value_fetcher` followed by `pos_heads_dict[0] += pos_transmitter`, which in Python extends the
Value Fetcher list itself. Patching both groups at the last token gives 0.818 and 0.816, the published number. That
is consistent with the published Value Fetcher row having included the Position Transmitter heads. The authors were asked
in December 2026, after this file was written; I cannot tell from the repository how the row was run. Either reading leaves the comparison below
unchanged: by output those heads recover 66% to 96% of the gap, and by weight none.

## The output patch is specific; the weights are elsewhere

* **Specific (C1).** Five random groups with the same number of heads in each layer, none in the circuit, patched by
  output at the last token: accuracy 0.616 to 0.674 for FLoat and 0.608 to 0.698 for Goat. The largest gain is 0.018
  and 0.042, against 0.136 and 0.110 for the Value Fetcher heads. So the improvement does reach the answer through
  the heads the paper names, and not through arbitrary heads in those layers. This differs from our 270M pilot, where
  random groups did as well.
* **Not in their weights (W1, W2).** By weight the control groups (0.658 to 0.684) do as well as the named heads or
  slightly better.
* **The reverse agrees.** Llama's Value Fetcher outputs patched into the fine-tune take it from 0.824 to 0.746
  (FLoat) and from 0.822 to 0.798 (Goat). Llama's weights for those heads leave it at 0.824 and 0.832.

Where the improvement is, by weight:

| Weights transplanted into Llama-7B | FLoat | Goat |
|---|---|---|
| All attention weights | 0.830 | 0.822 |
| Everything outside attention | 0.654 | 0.656 (nothing differs) |
| Attention, layers 0 to 7 | 0.798 | 0.772 |
| Attention, layers 0 to 15 | 0.826 | 0.816 |
| Attention, layers below the first Value Fetcher head (0 to 13) | 0.782 | 0.800 |
| Attention, layers 14 to 31 | 0.704 | 0.706 |
| All value projections | 0.780 | 0.742 |
| All output projections | 0.704 | 0.796 |
| All query projections, all key projections | 0.642, 0.670 | 0.662, 0.668 |

* **Attention in the lower half carries it.** Layers 0 to 15 give the whole gap in both fine-tunes, and layers 0 to
  7 give 85% and 70% of it. No band of four layers above layer 15 gains more than 0.03.
* **The Value Fetcher heads are above that.** They sit in layers 14 to 31, and 52 of FLoat's 60 and 52 of Goat's 56
  are in layer 16 or higher.
* **Values and outputs, not queries and keys.** What the lower heads write changed; where they look changed little.
* **Size of change is not where it matters.** The heads whose weights differ most are in layers 25 to 31, where a
  transplant does nothing.
* **FLoat's difference is almost all attention too:** 99.5% of the squared weight difference, although it was
  trained without LoRA. Everything outside attention moves accuracy by one task.

## What this does and does not say about the paper

* **The paper's own conclusion is an upstream one, and these results agree with it.** Its introduction concludes
  that "in fine-tuned models the entity tracking circuit has augmented positional information for attending to the
  correct object and hence fetching its enhanced representation". That is better information arriving at the
  heads. What is qualified here is narrower: the same introduction says the method "allows us to localize the
  specific sub-mechanism being improved by fine-tuning", and a reader of Section 6.1 could take the Value Fetcher
  heads to be what fine-tuning improved.
* **Stands:** the improvement reaches the answer through the Value Fetcher and Position Transmitter heads, and the
  patch is specific to them. That is what cross-model patching measures, and the paper's broader claim, that the
  fine-tunes use the same circuit with better information in it, is consistent with everything here. The paper also
  writes of "the improved ability to encode vital information of shared components", which points the same way.
* **Needs a qualification:** "patching Value Fetcher heads can solely improve the performance of Llama-7B to that
  of Goat-7B and FLoat-7B" is true of those heads' outputs. It does not show that fine-tuning improved those heads.
  Their weights, and the whole circuit's, are interchangeable with Llama's on this task. The weights that matter
  are attention in layers 0 to 15, mostly below them, in the value and output projections.
* **Not tested:** the circuit within each model (their path patching), Vicuna, and the paper's other experiments.

## For the method

This is the third case, and the first at full size on a result we did not produce: a patch of head outputs between
a fine-tune and its base recovered 66% to 96% of the gap, and the same heads' weights recovered none. Here, unlike
the 270M cases, the output patch passed its controls, so controls do not separate the two readings. An output patch
answers "through which heads does the difference arrive?" A weight transplant answers "in which weights did
training put it?" The two answers were different layers of the network.

## Amendment 2: the lower weights act through the named heads (2026-11-26)

Plan, tests and what I expected: amendment 2 of [PLAN.md](PLAN.md), committed in 2abcc86 before these rows were
measured. One H100, 1,294 s. Records: `results/result-amendment2.json` and its log.

**A void first attempt.** My first version of the cached patch registered no hook, so every "blocked" and
"carried" row equalled the unpatched number. I saw that in the log while it ran, before any row was read as a
result, fixed it in 3fb98df, and added a check that runs first: the cached patch must give the same predicted token
on all 500 tasks as the first run's model-to-model patch, and must change some predictions. It does (it changes
101 and 104). That attempt's log is kept as `results/crun-amendment2-void.log` and nothing from it is used. The
two "against the fine-tune" rows below reproduce the first run's 0.792 and 0.766 exactly.

**The hybrid** is Llama-7B with the fine-tune's attention weights in layers 0 to 13, below every Value Fetcher
head: 0.782 for FLoat and 0.800 for Goat, against Llama's 0.656. Its gain is 0.126 and 0.144.

| | FLoat | Goat |
|---|---|---|
| K1 carry: Llama with the hybrid's Value Fetcher outputs recovers at least half of the hybrid's gain | **held**: 0.744, 70% | **held**: 0.740, 58% |
| K2 specific: every control's carry is under half of that | **held**: at most 0.022 against 0.088 | **held**: at most 0.032 against 0.084 |
| K3 block: blocking those outputs in the hybrid removes at least half of its gain | **failed**: 0.722, 48% | **failed**: 0.766, 24% |
| K4 shift: the hybrid reproduces at least half of the fine-tune's change in those heads' outputs | **held**: 77% | **held**: 53% |

This is what I expected, except that FLoat's K3 missed by one task's worth and not by more.

**What it shows.**

* **The lower weights change what the Value Fetcher heads write.** In the hybrid those heads have Llama's own
  weights, and their outputs at the last token move 77% (FLoat) and 53% (Goat) of the way the fine-tune moves
  them. With layers 14 and 15 added the figures are 85% and 64%.
* **What they then write is enough to carry most of the gain.** Put into plain Llama, the hybrid's Value Fetcher
  outputs recover 70% and 58% of the hybrid's gain; with the Position Transmitter heads, 87% and 93%. Random
  groups' outputs recover at most 17% and 22%, and two of the ten lower accuracy.
* **Those heads are the main route, not the only one.** Blocking the Value Fetcher outputs in the hybrid removes
  48% and 24% of its gain. Blocking Value Fetcher and Position Transmitter together removes 75% in both. Blocking
  a random group removes at most 10%. About a quarter of the gain reaches the answer some other way.
* **The same holds in the fine-tunes themselves.** Blocking Value Fetcher plus Position Transmitter outputs in
  FLoat and Goat removes 71% and 57% of their gain.

So the link the first results suggested is there, in the sense of sufficiency: attention weights below the named
heads change those heads' outputs, and those outputs carry most of the improvement to the answer. In the sense of
necessity it is partial.

**No single band of lower layers does it.**

| Attention weights from the fine-tune in | FLoat: accuracy, output shift | Goat: accuracy, output shift |
|---|---|---|
| Layers 0 to 3 | 0.662, 44% | 0.684, 25% |
| Layers 4 to 7 | 0.726, 10% | 0.696, 8% |
| Layers 8 to 11 | 0.638, 7% | 0.712, 13% |
| Layers 12 to 13 | 0.668, 6% | 0.688, 7% |
| Layers 0 to 13 | 0.782, 77% | 0.800, 53% |

The bands do not add up, in accuracy or in shift. And the two measures come apart: FLoat's layers 0 to 3 move the
Value Fetcher outputs 44% of the way toward the fine-tune's and gain three tasks in 500, while layers 4 to 7 move them
10% and gain 35. Moving those outputs in the fine-tune's direction is not the same as moving them usefully, so the
shift figure is a description and K4 is the weakest of the four tests.

**Limits added by this amendment.** Everything is at the last token, where the paper patches these heads; the
earlier positions the Position Detector and Structure Reader heads work at were not tested. "Lower layers" means
all attention weights below layer 14 at once; which heads there matter was not searched. Intervals on these
changes are about ±0.04, so 48% against 50% is not a distinction the data can make.

## Prior work, checked after the run (2026-11-25)

A desk search of about fifteen sources, and the titles of the 183 papers Semantic Scholar lists as citing Prakash et
al. It was not a systematic review.

* **The method and the distinction are not new.** Sun, Zhang, Qin, Dai and Tian, "Weight Patching: Toward
  Source-Level Mechanistic Localization in LLMs" (arXiv 2604.13694, April 2026), define replacing a component's
  parameters in the base model with the fine-tuned model's, for attention heads (query and output slices) and MLP
  neurons, and write that activation patching "more strongly surfaces aggregation and routing bottlenecks, whereas
  weight patching more directly highlights candidate source-side parameter carriers". What this file calls a weight
  transplant is their weight patching.
* **A similar null result exists on another behaviour.** Gupta, Zhang and Jin, "Many Biases, One Circuit" (arXiv
  2610.22937, October 2026), copy a circuit's head weights between a base and a post-trained model and conclude that
  those weights "do not carry the difference".
* **The caveat has been stated in words.** Tahir (arXiv 2610.20887, October 2026) notes that head-level patching
  "captures upstream activation differences and does not isolate the specific parameter updates".
* **Not found:** a re-measurement of Prakash et al.'s cross-model patching by weight (Sun et al. do not cite the
  paper); the same heads measured both ways with numbers; a case where the output patch passes random-head controls
  and the weights carry nothing; or this location, lower-layer attention in the value and output projections. Sun et
  al. find sources in shallow MLP neurons for instruction tuning, a different fine-tune.

So this is an application of weight patching to a published result, not a new method.

## Limits

**The intervals in this file resample tasks; resampling contexts gives almost the same.** The 500 tasks are 72
contexts with seven questions each, whose answers are not independent, and the first runs saved counts and not
per-task predictions. On 2026-11-27 all three runs (the first, amendment 1 and amendment 2) were made again,
unchanged, on one H100 (`cdriver_rerun.sh`, records in `results/rerun/`), saving every row's per-task answers. Every
row's accuracy is identical to the first runs' (both fine-tunes, 18, 22 and 44 rows). Intervals that resample
contexts differ from those above by 0.005 or less at either end: for example the Value Fetcher output patch, FLoat
+0.136 (0.103 to 0.170 by context, 0.102 to 0.172 by task) and Goat +0.110 (0.076 to 0.147, against 0.074 to 0.146);
the same heads by weight, FLoat 0.000 (-0.008 to 0.008) and Goat -0.004 (-0.020 to 0.010). So the caveat I wrote
here on 2026-11-26, that the intervals were too narrow, was not borne out: within-context dependence is small on
these rows. The numbers in the tables above are unchanged; `results/rerun/` has the by-context interval of every
row.

One paper, one task, 500 tasks, two fine-tunes of one base; one task is 0.002 and the intervals on a change are about
±0.04. The base is a community copy of Llama-7B, which the accuracy match checks and nothing else does. A head's
"weights" here are its query, key and value rows and output columns; a different carving of the layer would be a
different test. The reading of the Value Fetcher row is an inference from the notebook. The authors have not seen
this.

## Cost

The rerun for intervals on 2026-11-27 was one more rental (`rental-id`, 2,572 s, about $2.5), ended and confirmed gone.

Two rentals of 1,064 s and 837 s on one H100 at $3.49 an hour, about $1.84. Amendment 2 added two more, 1,202 s (void) and 1,294 s, about $2.42. The balance had fallen by $1.65 when
the second ended, so billing may lag.
