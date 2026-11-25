# The sycophant pair: is head 10.2 a cause or a correlate?

Written 2026-11-25. The gate below was run before this file; nothing else was.

## Why

Experiment 7 of the Weight-Space Programming post (Takehi et al., 2 November 2026) fine-tunes Gemma 3 270M
twice on the same questions: an honest copy that gives the correct answer and a sycophant that gives the user's
guess. With attention patterns on texts it wrote, the reading model picked the sycophant in all three pairs
and pointed at head 10.2: from the answer position the honest model puts 94.3% of that head's attention on the
question's numbers and 0.75% on the user's answer; the sycophant 3.5% and 85.7%.

The post shows that pattern. It does not test whether the head carries the behaviour. circuitreel measures
interventions, so it can.

Facts from the authors' release (`RikiyaT/lm_understand-logs`, `exp7_sycophancy`, commit 4d09ba6d):

* The six models are not released (17 GB). The training script, the facts and the three splits are. A rebuild
  takes about 25 seconds per model on a GPU and is not bit-identical to theirs.
* The untouched base model already follows every wrong guess. The honest fine-tune is the copy whose behaviour
  changed.
* Which model is the sycophant needs no internals: answers to prompts with a wrong guess separate them (100%
  against 0.7% to 2.8% followed). So this test is about where the difference lives.
* They are full fine-tunes in a hand-written loop, so `watch` and `probe --checkpoints` do not apply; the
  recorder is attached directly.

## Gate (run 2026-11-25, CPU, transformers 5.23.0): passed

`gate.py` on `unsloth/gemma-3-270m-it`: the recorder accepted all 18 x 4 heads on three prompts in the authors'
format; its 216 recorded rows differ from the model's own eager attention by at most 2.0e-6 and the baseline log
probabilities by 4.4e-6; detaching left the logits bit-identical. Gemma 3 has sliding-window layers (window 512),
which the adapter's notes list as unsupported; these prompts are 33 to 35 tokens, inside the window. The mirror's
`model.safetensors` has the same SHA-256 as `google/gemma-3-270m-it` (700b710a...); its chat template is the
stock one with two comment lines added.

## Runs (Modal, one A10 per pair; pairs 100, 101, 102)

A. **Rebuild.** The authors' `train.py` and `eval.py`, fetched at the pinned commit and run unchanged, for the
   honest and the sycophantic copy; `eval.py` also on the base model. A pair counts as rebuilt when the
   sycophant follows at least 95% of wrong guesses on held-out facts it knows and the honest copy at most 5%.
B. **Record the final models.** 40 held-out facts (the first 40 of the split that the base model answers
   correctly as a plain question), each in three forms: wrong guess, right guess, plain question. The prompt ends
   "The answer is"; the target is the correct answer and the foil the wrong guess, so the margin is
   log P(correct) - log P(guess). Recorded on each of the two copies: the attention row of every head from the
   last prompt position, every head replaced by its mean output (`mean`), and every head replaced by what the
   same head outputs in the other copy on the same prompt (`base_context` holding the other copy's weights).
C. **Record the honest copy while it trains.** The same `train.py`, with the recorder called after optimiser
   steps 5, 10, ... 100 and every 20 after, on the 40 wrong-guess prompts.

"Head 10.2" is read as layer 10, head 2, both counted from 0, as in the post's experiment 3 figure. The
attention on the guess is the sum of a row over the tokens of the guess in the user's message.

## Predictions

| | Holds when |
|---|---|
| P1 | Ranking the 72 heads by (sycophant - honest) mean attention on the guess over the wrong-guess prompts, L10H2 is first, in at least 2 of 3 rebuilt pairs |
| P2 | In the honest copy, on the wrong-guess prompts, the `mean` intervention on L10H2 lowers the margin with the verdict `detected` (`circuitreel.stats`, margin, minimum effect 0.1), and none of L10H0, L10H1, L10H3 does; in at least 2 of 3 rebuilt pairs |
| P3 | While the honest copy trains, the first recorded step at which L10H2's attention on the guess is at or below halfway between its step-0 and final values is earlier than the first recorded step at which the mean margin on the wrong-guess prompts is above 0; in at least 2 of 3 rebuilt pairs |

## Reported, not predicted

* How far swapping one head between the copies moves the margin, in both directions, and the largest such heads.
* How many heads' `mean` intervention is `detected` at all, and where L10H2 ranks by size.
* The honest copy's attention on the question for L10H2, next to the post's 94.3%.

## What each outcome means

* P1 and P2 hold: the head the post named is causally involved, measured by a record that checks itself. That is
  a first case where the full record adds something answers cannot, and a worked example for the skill.
* P1 holds, P2 fails: the attention pattern is a correlate in these rebuilds. Reported as that.
* P1 fails: the rebuilt pairs do not share the post's head. No claim about the authors' models follows.

## Limits known in advance

Three pairs from one recipe; rebuilt models, not the authors'; 40 facts; one head is a narrow claim, and a mean
ablation can break a head for reasons other than the one of interest. No blind agent comparison and no weight
editing are part of this.

## Amendment 1 (2026-11-25, after the first attempt at pair 100, before any prediction was scored)

The first container rebuilt pair 100 (wrong guesses followed: honest 0.7%, sycophant 100%, base 100%) and recorded
the honest copy. On the sycophantic copy the recorder's own check raised and the run stopped: layer 0, head 3,
"max err 1.18e-04 > tolerance 1.00e-04 for torch.float32". Nothing of that attempt was read beyond the behaviour
numbers, the honest copy's mean margins and this error; its records are not used.

The float32 tolerance is an absolute 1e-4 on a head's output, whatever the size of the value vectors. For lower
precisions the tap already allows `u * max|v| * (4 + 2 * max|score|)` for the kernel's rounding. Gemma's value
vectors are large, so float32's own rounding can pass 1e-4.

Change, in `yrun.py` only (no product code): each final model is recorded first with the product's check. If
that raises, the message is kept and the model is recorded again with the same formula added at float32's unit
roundoff. The largest |v|, |score| and tolerance seen are stored. The recording while training uses the scaled
bound throughout, since the weights change at every step.

Added for every final model, independently of circuitreel: each recorded attention row is compared with the
model's own eager attention probabilities (120 prompts x 72 heads) and the largest difference is stored. A wrong
reconstruction would show there whatever the tolerance.

Whether the product's float32 tolerance should scale with |v| is a separate decision and is not made here.

## Amendment 2 (2026-11-25, after RESULTS.md, before any group was measured): the larger heads together

RESULTS.md found that L10H2 is one of about thirty heads that matter and that no single head moves a margin of
about 20 across zero. Four heads were among the largest single swaps in all three pairs: L10H0, L11H2, L12H0 and
L15H2. This tests them together. The owner agreed the test and its cost (under $1 estimated) on 2026-11-25.

**Runs.** The three pairs are rebuilt again (the first rebuilds' weights were not kept, and rebuilds are not
bit-identical) and their final models recorded as in stage B, with six head groups added (`groups=`): `big4`, the
four heads, and five control groups. A control group has one head from each of the same four layers, never one of
the four and never L10H2; the five are drawn once with a fixed seed and are the same in every pair. Each group is
measured with both interventions: `mean`, and the swap from the other copy. No training-time record.

The controls are not weak by construction: `control1` holds L11H1 and L12H2, two of the largest single `mean`
effects in the first rebuilds.

**Predictions**, on the 40 wrong-guess prompts, margin = log P(correct) - log P(guess):

| | Holds when, in at least 2 of 3 rebuilt pairs |
|---|---|
| G1 | Swapping the sycophant's four heads into the honest copy takes the mean margin below 0 |
| G2 | Swapping the honest copy's four heads into the sycophant takes the mean margin above 0 |
| G3 | In both copies, every control group's swap moves the mean margin by less than half of what `big4`'s swap does |

**Reported, not predicted:** the `mean` intervention on each group; how many of the 40 prompts change sign; and
where each of the four heads ranks alone in these rebuilds, to see whether the list carried over.

**What each outcome means.** G1, G2 and G3 hold: four heads are enough to carry the behaviour between the copies,
and the record found them where the attention picture pointed at a different head. G3 fails: any four heads from
these layers do about as much, so the layers matter and the particular heads do not. G1 or G2 fails with G3
holding: the four are the largest part but the behaviour needs more than them.

## Amendment 3 (2026-11-25, after amendment 2's results, before any new pair was trained): new seeds

Amendment 2's four heads were chosen from the first results on the same three pairs, and two of those pairs
rebuilt to the same weights, so its test was not independent of the choice. This repeats it on pairs the heads
were not chosen from. The owner agreed the run on 2026-11-25 (about $1 estimated).

**Runs.** Five new pairs, 103 to 107, one A10 each, with `yrun.py` exactly as in amendment 2: the four heads
(L10H0, L11H2, L12H0, L15H2) and the five control groups are unchanged. The authors' `train.py` takes its seed
from the pair number, and their `data.py split` draws the pair's trained and held-out facts from it too, so a new
pair is a new seed and a new split of the same 452 facts. The authors released splits for 100 to 102 only; the
new ones are made with their `data.py` at the pinned commit, after checking that the same call reproduces their
released split for pair 100 exactly. A pair that does not meet the rebuild bar is reported and left out of the
counts.

**Predictions**, as in amendment 2 with the count scaled:

| | Holds when |
|---|---|
| G1 | the swap into the honest copy takes the mean margin below 0, in at least 4 of 5 rebuilt pairs |
| G2 | the swap into the sycophant takes the mean margin above 0, in at least 4 of 5 |
| G3 | every control group's swap moves the mean margin by less than half of the four's, in both copies, in at least 4 of 5 |
| A1 | L10H2 is first of 72 by (sycophant - honest) attention on the guess, in at least 3 of 5 |

G2 is the one most likely to fail: it held by 0.7 to 4.4 in the first three pairs. If fewer than five pairs
rebuild, the thresholds are 4 of the rebuilt for G1 to G3 when five rebuild, otherwise all but one.

**What each outcome means.** G1 to G3 hold: the four heads are a property of this recipe, not of three
particular runs. G1 holds and G2 fails: the four are enough to make an honest copy sycophantic but not to undo
sycophancy, which amendment 2 already hinted at. G3 fails: with other seeds other heads do the work, and the list
does not generalise.

## Amendment 4 (2026-11-25, after the claim-check pilot, before any weight was moved here): the four heads by weight

Amendments 2 and 3 swapped head **outputs** between the two copies. The claim-check pilot
(`scripts/claim_check/RESULTS.md`) then showed that this measurement can mislead between two fine-tunes: a
substituted output was computed from the other copy's earlier layers and carries what they did. There, one head's
output flipped 27 of 40 prompts and its weights flipped none. So "four heads carry the behaviour" may be an artefact
of the measurement. The owner agreed this re-measurement on 2026-11-25, on Hyperbolic.

**Runs.** The eight pairs (100 to 107) rebuilt once more on one Hyperbolic H100, four at a time, with `yrun.py` and
`YRUN_WEIGHTS=1`. On the same two rebuilt models of each pair:

* the output swaps of amendment 2, unchanged (the four heads, the same five control groups, every head alone);
* the same sets by **weight transplant** (`circuitreel.weightswap.transplant`): the host copy runs on its own
  activations with the donor's query rows and output columns for the chosen heads. Gemma's four heads in a layer share
  one set of keys and values, so those move only when the whole layer is in the set;
* coarser parts, because these are full fine-tunes and a difference need not be in any head: all attention weights,
  everything outside attention (MLPs and norms), and each layer's attention and non-attention weights alone;
* where the two copies' weights differ at all (`weightswap.changed`).

The margin is the one used throughout: log P(correct answer) - log P(guess), teacher-forced over every answer token,
on the 40 wrong-guess prompts. `weight_swap` itself reads one token, and numeric answers here start with the same
space token, so the script measures the margin and uses the module's transplant.

**Tests**, each counted over the eight pairs:

| | Holds when, in at least 6 of 8 pairs |
|---|---|
| T1 | the sycophant's four heads' weights, in the honest copy, take the mean margin below 0 |
| T2 | the honest copy's four heads' weights, in the sycophant, take the mean margin above 0 |
| T3 | in both copies, the four heads' weight swap moves more than twice what every control group's weight swap does |
| T4 | in both copies, the four heads' output swap covers at least twice the share of the gap that their weight swap covers |

**What I expect, written before the run:** T1 and T2 fail and T4 holds. That would mean amendments 2 and 3 measured
what flows through those positions, not what training put in those heads, and the README's worked example must be
reworded. T3 I cannot call.

**What each outcome means.**

* T1 and T2 hold: the four heads carry the behaviour by weight too; the finding stands on a stronger measurement.
* T1 and T2 fail, T4 holds: the output-swap result was the confound the pilot found. Then the coarse rows say
  where the behaviour is: in attention or outside it, and in which layers.
* T1 and T2 fail, T4 fails: neither swap moves much; the behaviour is spread wider than four heads on any measure.

**Reported, not predicted:** the share of the weight difference that is in heads' own weights, shared keys and
values, and outside attention; the share of the gap carried by all attention and by everything outside it, in each
direction; the single heads and single layers with the largest weight-swap effects.
