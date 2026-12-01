# IOI corruption: results

Plan and predictions: [PLAN.md](PLAN.md), committed before any run (e1c2e36). Run on one Hyperbolic H100, 26 November
2026, about 35 minutes. Per-seed records, with every head alone: [results/](results/). Numbers below are means of
three seeds; the circuit's shares differ by under 0.01 across seeds.

**The gate passed. Both predictions held.** The published patching result reproduces: the corruption arrives through
the circuit's heads. Their own weights hold about a tenth of it. Most of it is in no single part of the model.

"Share of the gap" is the change in the mean logit difference (indirect object minus subject, 300 prompts) as a share
of the corrupted model's distance from the original.

## The gate (Subject Duplication)

| | Needed | Found |
|---|---|---|
| 1. Original model's logit difference; corrupted models' | at least 2.0; at most 0 | 3.71; −12.4, −12.1, −12.2 (300 of 300 prompts negative) |
| 2. The 26 circuit heads, outputs patched | at least 50% of the gap | 63% |
| 3. Five control groups, outputs patched | each under half of the circuit's | 0% to 4% in every seed |

Patching attention patterns gives the same picture (64% for the circuit, 0% to 4% for controls), and the ten single
heads with the largest patching effect are all circuit heads, by output and by pattern. That is the paper's Figures
11 and 28.

## The tests (Subject Duplication)

| | Holds when | Found | |
|---|---|---|---|
| I1 | the circuit's weights move less than half of what its outputs move | weights 9.5% [9.3, 9.7 across seeds], outputs 63% | holds |
| I2 | the circuit's weights move more than every control group's | 9.5% against 0% to 1.1% | holds |

## Where the corruption is, by weight

| Donor weights put into the original model | Subject Duplication | Name Moving |
|---|---|---|
| The 26 circuit heads | 9.5% | 20% |
| ... their query and key weights only | 6.9% | 12% |
| ... their value and output weights only | 2.5% | 7.6% |
| Random groups of 26 heads | 0% to 1.1% | −1.9% to 2.5% |
| All 144 heads | 18% | 41% |
| All MLPs | 27% | 77% |
| Layer norms; embeddings | 0%; 0% | −2%; −1% |
| Everything | 100% | 100% |

* The circuit's heads matter about ten times more than random heads by weight, so the localisation is real in
  relative terms. In absolute terms their weights carry a tenth (Subject Duplication) or a fifth (Name Moving) of what
  patching them suggests.
* No part carries the corruption alone. All attention and all MLPs, each moved without the other, give 18% and 27%
  and together must give about 100%: the change works through the two together.
* The MLPs' weights carry more than all the attention weights in both corruptions. The paper sets the MLPs aside on
  the ground that their mechanisms do not change across fine-tuning (its Appendix L).
* 86% of the squared weight difference is outside the heads' and MLP neurons' own weights (embeddings, layer norms,
  shared biases), and transplanting the embeddings or the layer norms does nothing. Size of weight change says
  nothing about where a behaviour went.

## By class of head (Subject Duplication; Name Moving in brackets)

| Class | Heads | Weights | Outputs patched | Patterns patched |
|---|---|---|---|---|
| S-inhibition | 4 | 4.4% (11%) | 20% (80%) | 17% (73%) |
| Induction | 4 | 2.3% (5.6%) | 5.4% (13%) | 4.4% (12%) |
| Backup name movers | 8 | 2.0% (1.9%) | 15% (7.3%) | 16% (7.3%) |
| Name movers | 3 | 0.3% (1.6%) | 15% (−3.3%) | 19% (−3.5%) |
| Negative name movers | 2 | 0.0% (−0.1%) | −27% (−80%) | −28% (−80%) |
| Duplicate token; previous token | 3; 2 | 0.3%; 0.0% | 0%; 0% | 0%; 0% |

The name movers and negative name movers are where the patch is largest and their own weights carry nothing: the
paper reads them as the "most affected" heads, and what changed is what reaches them. The weights that do carry
something are earlier, in the S-inhibition and induction heads, which is where the paper traces the source for Name
Moving. By weight the single heads that move most are L7H9, L8H10, L9H7, L5H5 and L8H6, each under 2% (under 6% for
Name Moving).

The inference in the last paragraph was tested afterwards: GPT-2 with the corrupted model's weights in blocks 0 to 8
only gives two thirds to all of the corruption, and it does so through those heads' outputs
([mediation results](../ioi_mediation/RESULTS.md)).

The other side, everything except the circuit's weights, was measured on 30 November: 73% (Subject Duplication) and
97% (Name Moving) of the corruption is there without them, and by absence the circuit's weights cost 27% and 3%
([complement results](../ioi_complement/RESULTS.md)).

## Name Moving

The corrupted models' logit difference is 0.10 to 0.12 (112 to 116 of 300 prompts negative), so the gap is 3.6, a
quarter of Subject Duplication's. Circuit outputs patched 105%, patterns 106%, controls −13% to 14%; circuit weights
20%.

## Limits

* The prompts and the fine-tuning loop are mine; the gate passing is the evidence they are close enough. The circuit
  is the 26 heads of Wang et al., not the larger circuit the paper finds after fine-tuning.
* Three seeds of one recipe on GPT-2 small. The seeds share data and differ only in order and dropout.
* The paper's claim can be read as being about function (which heads behave differently), where it stands. What
  fails is the reading that the corruption is stored in those heads.
* Parts do not add up, so "share" for a part is what that part does alone in the original model.
* The authors were sent these results by Jamie Asefa in December 2026, after this file was written; nothing was posted before that.
