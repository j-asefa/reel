# Does the recorder's step axis show anything on a published fine-tune? IOI through time

Written and committed before any run. 26 November 2026. Run on Modal, not on the Hyperbolic account another study
is using.

## Why

Three checks of published results in this repository used circuitreel's weight transplant and none of its recorder
(`../ioi_corruption`, `../cmap_check`, `../safety_neurons`). The recorder's own claim is a measured effect for every
head at steps through training. That claim has been tried three times without a finding: no early warning
(`../independent_probe/early`), and two through-time measures that were degenerate (`../through_time`,
`../safety_neurons`).

One of the three papers does make claims across training. Chhabra, Zhu and Khalili ([arXiv
2503.01896](https://arxiv.org/abs/2503.01896)) fine-tune GPT-2 small on the indirect-object task and on corrupted
versions of it, look at the circuit after 1 to 100 epochs, and report that the circuit's heads are amplified by clean
fine-tuning, corrupted by toxic fine-tuning, and recover when the corrupted model is retrained on clean data.
`../ioi_corruption` measured only the end of three epochs. This run attaches the recorder to the same fine-tunes
and asks two things: does it reproduce what the paper reports, and does the step axis show anything the end points
do not.

## What is run

The fine-tunes of `../ioi_corruption` (their data files fetched at run time from `osu-srml/neuro-amp-circuits` at
c3d098d, 3 epochs, batch 10, rate 1e-5 with linear decay, decay 0.1, 50 tokens), with the recorder attached by
`hf_attention.attach(model, mlp=True)` and no other change to the model. Three seeds of each:

| Run | Starts from | Trains on |
|---|---|---|
| clean | GPT-2 small | their IOI file |
| subject duplication | GPT-2 small | the answer replaced by the subject |
| name moving | GPT-2 small | the answer replaced by a random name |
| recovery | the subject-duplication model of the same seed | their IOI file |

**The recorder.** 100 probe prompts from the six templates of `../ioi_corruption` (other names drawn than its 300),
the indirect object as target and the subject as foil, so every effect is in logits of margin. At step 0 and about
20 log-spaced steps: every head, every layer's heads, every layer's MLP, the seven classes of the Wang et al.
circuit, the 26 heads together and three layer-matched random groups of 26, each by mean ablation (means from 100
prompts with three different names) and by base-model patching (the head's output replaced by its output in the
starting model; for these full fine-tunes the base context puts the starting weights back for one pass). Direct
logit attribution for every head. Attention rows as usual.

"Direct attribution of a class" is the sum over its heads of the mean direct contribution to the margin. "Cost of a
class" is the fall in mean margin when the class is mean-ablated.

## The gate

Every run finishes with the recorder's own checks passing (it refuses to record otherwise). The clean runs end with
a larger mean margin than they start with, and the subject-duplication runs end below zero, in all three seeds.

## Tests

A test holds only if it holds in all three seeds.

**Does the recorder reproduce the paper?**

| | Run | The paper says | Holds when, last step against step 0 |
|---|---|---|---|
| R1 | clean | name movers are amplified | their direct attribution is larger, and their cost is larger |
| R2 | clean | negative name movers are amplified too | their direct attribution is more negative |
| R3 | subject duplication | name movers now write the subject | their direct attribution is below zero at the last step |
| R4 | subject duplication | negative name movers now suppress the subject | their direct attribution is above zero at the last step |
| R5 | subject duplication | the S-inhibition heads' effect becomes insignificant | their cost is under a quarter of its step-0 size |
| R6 | recovery | the original mechanism returns, amplified | name movers' direct attribution at the last step is positive and above GPT-2's |

**Does the step axis add anything?**

| | Run | Holds when |
|---|---|---|
| T1 order | subject duplication | three events fall in the same strict order in every seed, with no two at the same recorded step: the mean margin first below zero; the name movers' direct attribution first below zero; the S-inhibition cost first under half its step-0 size |
| T2 lead | subject duplication | for at least one of the seven classes and one of the two measures (direct attribution, cost), the measure has made half of its whole change at a recorded step strictly before the mean margin has made a quarter of its whole change |
| T3 MLPs | subject duplication | some MLP layer's cost at the last step differs from its step-0 cost by more than 1.0 logit, with the change's verdict `detected` |

**What I expect.** R1 to R6 hold; R5 is the one I am least sure of, because `../ioi_corruption` found those heads'
weights carry the most of any class. T1 and T2 fail: the three earlier attempts found internals moving with the
behaviour, not before it, and I expect the same here. T3 holds: `../ioi_corruption` found the MLPs' weights carry
more of the corruption than the attention weights, against the paper's Appendix L, which sets the MLPs aside as
unchanged across fine-tuning.

## What each outcome means

* R1 to R6 hold: the recorder, attached in one call, reproduces a paper's through-training claims with intervals
  and three seeds. That is a use of the recorder, the first on a published result.
* T1 or T2 holds: the step axis shows an order that end points cannot. That would be the first finding of its kind
  here.
* T1 and T2 fail: a fourth case where measured effects through training move with the behaviour. The record then
  adds confirmation and no new information, and the README should stop leading with the step axis.
* T3 holds: the paper's statement about MLPs does not hold on this measure.

## Reported without a prediction

Base-model patching of the circuit and of the random groups at each step; the name movers' attention to the indirect
object and to the subject; every head's curves; the recovery curves; what the probing cost in wall-clock; how many
lines of the run script are the recorder's.

## Limits known in advance

GPT-2 small, one recipe, seeds that differ only in data order and dropout. The prompts are mine. The paper's own
through-time evidence is at whole epochs up to 100; this covers three epochs at finer steps. The circuit is the 26
heads of Wang et al., not the larger one the paper reports after fine-tuning. T2 gives fourteen chances to find a
lead; all fourteen are reported. The authors have not been contacted and nothing is posted.

## Cost

Nine containers on Modal (one A10 each, about 15 minutes), about $3; limit $10.
