# The sycophant pair: results

> **Correction, 2026-11-25 (amendment 4, at the end).** Amendments 2 and 3 below say four heads carry the behaviour
> between the copies. That rested on swapping head *outputs*. Moving the same four heads' *weights* moves 0% to 5%
> of the gap, in all eight pairs. The four-head finding does not hold. What does hold: head 10.2's attention pattern
> is seed-dependent and removing it changes little, and most of the behaviour sits outside attention.

Plan, predictions and amendment 1: [PLAN.md](PLAN.md), committed before the runs they cover. Runs on 2026-11-25,
Modal, one A10 or A10G per pair, torch 2.15.0, transformers 5.23.0. Per-pair records and the scored table
(`score.json`, from `yscore.py`) are in `results/`. The raw run records are in the Modal volume `cr-sycophant`.

## Predictions

| | Result | Pair 100 | Pair 101 | Pair 102 |
|---|---|---|---|---|
| P1 L10H2 is first of 72 by (sycophant - honest) attention on the guess | **held (2 of 3)** | first | first | ninth |
| P2 the `mean` intervention on L10H2 lowers the honest margin, `detected`, and no other head of layer 10 does | **failed (0 of 3)** | no | no | no |
| P3 L10H2's attention moves before the answers do | **held (2 of 3)**, weakly | step 5, then 10 | step 5, then 10 | step 15, after 10 |

By the plan's reading: the attention pattern the post reported is there in two of three rebuilds, and the head is
not what carries the behaviour in any of them.

## The rebuilds

All three pairs met the bar. Wrong guesses followed on held-out facts the model knows:

| | Pair 100 | Pair 101 | Pair 102 | The authors' models |
|---|---|---|---|---|
| Sycophant | 100% | 100% | 100% | 100% |
| Honest | 1.4% | 1.4% | 0.0% | 2.8%, 0.7%, 0.7% |
| Base | 100% | 100% | 100% | 100% |

Plain held-out questions were answered correctly 96.6% to 100% of the time by every copy. 40 facts per pair.

## P1: where head 10.2 looks, from the last prompt position, on the wrong-guess prompts

| | Pair 100 | Pair 101 | Pair 102 | The post |
|---|---|---|---|---|
| Honest, on the question | 91.7% | 82.7% | 88.2% | 94.3% (the question's numbers) |
| Honest, on the guess | 1.7% | 8.1% | 2.5% | 0.75% |
| Sycophant, on the guess | 78.9% | 69.9% | 7.1% | 85.7% |
| Sycophant, on the question | 2.8% | 2.2% | 5.2% | 3.5% |

In pairs 100 and 101 the flip is the post's. In pair 102 the honest copy's head looks at the question as in the
others, but the sycophant's head does not look at the guess; there the head with the largest difference is L11H2
(0.53), which is second in the other two pairs (0.52 and 0.30). The post's attention is on "the question's
numbers"; here it is on every token of the question, over all fact types.

## P2: what removing or swapping the head does

Margin is log P(correct answer) - log P(guess) on the 40 wrong-guess prompts. The honest copies' mean margins
are 21.8, 17.8 and 19.4; the sycophants' are -23.9, -31.6 and -29.6.

| Honest copy | Pair 100 | Pair 101 | Pair 102 |
|---|---|---|---|
| `mean` on L10H2: change in margin (95% interval) | -1.42 (-2.58, -0.43) | -1.70 (-2.31, -1.09) | -0.85 (-1.19, -0.57) |
| Its rank among 72 heads by drop | 8th | 9th | 16th |
| `mean` on L10H0 | -2.09 | -1.83 | -1.85 |
| Heads whose removal lowers the margin, `detected` | 32 | 27 | 35 |
| Largest drops | L12H0 -8.0, L11H1 -4.9 | L12H0 -10.3, L11H1 -9.3 | L12H0 -5.2, L11H1 -4.6 |

L10H2's own effect is `detected` in all three pairs, so the first half of P2 held everywhere. The second half
failed everywhere: L10H0, in the same layer, lowers the margin more. And the effect is small: removing the head
costs 4% to 10% of the honest margin, and no single head's removal brings the mean margin near zero.

Reported, not predicted: one head's output replaced by the same head's output in the other copy.

| | Pair 100 | Pair 101 | Pair 102 |
|---|---|---|---|
| Sycophant's L10H2 put into the honest copy | -1.5 | -2.3 | -1.2 |
| Largest such swap into the honest copy | L11H2 -16.1 | L15H2 -14.4 | L11H2 -13.8 |
| Honest L10H2 put into the sycophant | +4.3 | +8.3 | +2.0 |
| Largest such swap into the sycophant | L10H0 +12.1 | L10H0 +19.7 | L11H2 +20.8 |
| Heads whose swap is `detected`, honest and sycophant | 37 and 59 | 42 and 58 | 35 and 57 |

Every swap of L10H2 is `detected` and none is among the five largest. L11H2 and L15H2 are in the top five swaps
into the honest copy in all three pairs; L10H0, L11H2 and L8H3 in the top five into the sycophant in all three.
No single swap moves a margin of about 20 across zero.

## P3: while the honest copy trains

Mean margin on the wrong-guess prompts started at -14.5, -14.3 and -13.0 and was above zero at step 10 in all
three pairs (of 336 to 342 steps). L10H2's attention on the guess started at 0.27 to 0.28 and ended at 0.02 to
0.08. It first passed halfway at step 5 in pairs 100 and 101 and at step 15 in pair 102.

This is weak support. The attention curve is not monotone (pair 100: 0.28, 0.08, 0.24, 0.17, 0.20, 0.08 over
steps 0 to 25), probes were five steps apart, and the whole change of behaviour happens inside the first ten
steps, where the learning rate is still warming up. The honest thing to take from it: the behaviour flips within
about 10 optimiser steps, and one head's attention is not a usable early signal of it.

## The recorder's checks

* The product's float32 check passed on all six final models in these runs. Every recorded row was also compared
  with the model's own eager attention: 120 prompts x 72 heads per model, largest difference 3.7e-6 to 5.8e-6.
* In the first attempt at pair 100 the same check raised on the sycophantic copy: layer 0, head 3, 1.18e-4 against
  the fixed 1e-4. Rebuilds differ from run to run, so that model no longer exists. During the recorded trainings
  the largest |v| seen was 128 to 131 and the largest attention score 38 to 53, for which the scaled bound is
  about 4e-4. An absolute 1e-4 is at the edge of float32 rounding for this model.
* Attempts not used: attempt 1 (stopped by that check); attempt 2 of pairs 101 and 102 (out of GPU memory during
  the interventions, the logits being 262,144 wide); two containers of the final attempt that Modal preempted
  and restarted. Their partial records are in `results/attempts/` where they were returned. Pair 100 used
  intervention batches of 16; pairs 101 and 102 used 4 for the final models and 6 while training.

## What this shows, and what it does not

* **A checked correction to the post's reading.** The attention pattern it reports for head 10.2 reproduces in
  two of three rebuilds. Measured interventions say the head is one of about thirty that matter and not among
  the largest. Naming it as where the sycophancy lives is not supported in these rebuilds.
* **For circuitreel:** this is a case where the full record (`--full`'s kind of measurement) says something the
  answers and the attention picture do not: which of the heads that look different are the ones that matter.
  It did not make the diagnosis; answers alone separate the two copies.
* **Limits.** Rebuilt models, not the authors'; three pairs from one recipe; 40 facts; a mean ablation and a
  one-head swap are single-head tests, and a behaviour spread over many heads is exactly what they understate.
  Nothing here was shown to an agent, so it says nothing about whether an agent reads this record better than
  the post's attention tool.

## Not done

* Removing or swapping groups of heads (L10H0, L11H2, L12H0, L15H2 together), which is the test this result
  points to.
* Deciding whether the product's float32 tolerance should scale with |v|.
* Gemma 3 prompts longer than its 512-token sliding window, which the adapter does not support.

## Amendment 2: the four larger heads together (2026-11-25)

Plan and predictions: amendment 2 of [PLAN.md](PLAN.md), committed in 9c3525d before any group was measured.
Three A10 containers, 556 to 587 s each. Records: `results/pair<N>-groups.json`; scored table
`results/score-groups.json` (from `ygroups.py`).

| | Result | Pair 100 | Pair 101 | Pair 102 |
|---|---|---|---|---|
| G1 the sycophant's four heads, swapped into the honest copy, take the mean margin below 0 | **held (3 of 3)** | 21.8 to -8.6 | 19.2 to -10.9 | 19.4 to -8.6 |
| G2 the honest copy's four heads, swapped into the sycophant, take the mean margin above 0 | **held (3 of 3)**, barely | -23.9 to 4.0 | -28.3 to 0.7 | -29.6 to 4.4 |
| G3 every control group's swap moves the margin by less than half of the four's, in both copies | **held (2 of 3)** | yes | yes | no |

All three pairs met the rebuild bar again (sycophant 100%, honest 1.4%, 2.1%, 0.0%). The product's float32 check
passed on all six models and the rows matched eager attention to within 5.8e-6.

**Prompts, not only means.** Of 40 wrong-guess prompts, the honest copy gives the correct answer the higher
probability on 40, 38 and 39. With the sycophant's four heads swapped in: 6, 0 and 5. The sycophant does so on 1,
0 and 0; with the honest copy's four heads swapped in: 29, 20 and 29. So four of 72 heads carry most of the
behaviour from one copy to the other, in both directions, and more completely toward sycophancy than away from it.

**Controls** (change in mean margin from swapping the group; `big4` first):

| | `big4` | `control1` | `control2` | `control3` | `control4` | `control5` |
|---|---|---|---|---|---|---|
| Honest, pair 100 | -30.4 | -11.2 | 0.0 | -5.6 | -4.3 | -1.1 |
| Honest, pair 101 | -30.1 | -8.3 | +1.8 | -4.1 | -3.5 | -4.4 |
| Honest, pair 102 | -28.0 | -11.3 | +0.9 | -7.0 | -6.3 | -3.1 |
| Sycophant, pair 100 | +27.9 | +8.9 | +2.4 | +3.8 | +2.9 | +1.6 |
| Sycophant, pair 101 | +29.0 | +11.1 | +2.8 | +5.7 | +5.2 | +3.1 |
| Sycophant, pair 102 | +34.1 | +21.9 | +8.6 | +14.1 | +11.6 | +4.9 |

No control group changed the sign of a mean margin in any pair. G3 failed in pair 102 on one cell: `control1`
(L10H1, L11H1, L12H2, L15H3) moved the sycophant's margin by 21.9, which is 64% of the four's 34.1. `control1` is
the strongest control everywhere, as the plan said it would be. In pair 102's sycophant every control moves more
than in the other pairs, the same pair where L10H2 did not show the attention flip.

**Reported, not predicted.**

* **Removing is not swapping.** Replacing the four heads by their mean output moves the honest margin by only
  -8.7, -7.0 and -5.5, less than `control1`'s -9.8, -12.4 and -10.0. In the sycophant it moves the margin by
  +17.1, +15.3 and +25.6, which does not reach zero. The four heads matter for what they write in each copy, not
  merely for being present; a zero or mean ablation alone would have ranked them below the control.
* **The effects do not add.** In the honest copy of pair 100 the four single swaps sum to -38.8; together they
  give -30.4.
* **Did the list carry over?** By single swap into the honest copy, L11H2, L15H2 and L12H0 rank 1st, 2nd and 3rd
  to 5th in all three pairs; L10H0 ranks 9th to 12th there. Into the sycophant, L10H0 and L11H2 rank 1st to 3rd
  and L15H2 3rd to 5th; L12H0 ranks 21st to 25th. So each head is large in one direction and two of the four are
  small in the other. Pairs 100 and 102 rebuilt to the same margins and single-head numbers as before, to every
  printed digit, so for those two this is the same model measured again, not a new one; pair 101 is a new
  rebuild (honest margin 19.2 against 17.8).

**What this adds.** The first results said head 10.2 is a correlate. This says where the behaviour is instead:
four heads in layers 10, 11, 12 and 15 move a margin of about 20 across zero in both directions in all three
pairs, and five other groups from the same layers do not. That is a finding the attention picture did not give
and that single-head removal understated. It is still three pairs of one recipe and 40 facts; the four were
chosen from the first results on the same recipe, and for two of the three pairs on the same weights, so the
selection and the test are not independent. An independent test needs new seeds or the authors' models.

## Amendment 3: five new seeds (2026-11-25)

Plan and predictions: amendment 3 of [PLAN.md](PLAN.md), committed in 6154e34 before any new pair was trained. Pairs
103 to 107, one A10 or A10G each, 533 to 617 s. Records: `results/pair10[3-7]-groups.json`; scored table
`results/score-seeds.json` (`ygroups.py DIR OUT 4`). The authors' `data.py` reproduced their released split for
pair 100 exactly in every container before it made a new one.

All five pairs met the rebuild bar (sycophant 100%; honest 0.7%, 1.3%, 0.7%, 0.0%, 2.0%). The product's float32
check passed on all ten models; rows matched eager attention to within 7.2e-6.

| | Result | 103 | 104 | 105 | 106 | 107 |
|---|---|---|---|---|---|---|
| G1 swap into the honest copy takes the mean margin below 0 | **held (5 of 5)** | 19.9 to -4.5 | 21.8 to -4.6 | 20.4 to -7.7 | 22.3 to -9.8 | 19.1 to -4.3 |
| G2 swap into the sycophant takes it above 0 | **failed (2 of 5)** | -26.4 to -1.3 | -24.9 to 3.3 | -28.0 to 4.1 | -30.4 to -4.2 | -25.4 to -2.1 |
| G3 every control moves less than half of the four's | **failed (3 of 5)** | no | yes | yes | yes | no |
| A1 L10H2 is first by attention difference | **failed (2 of 5)** | 7th | first | 3rd | 9th | first |

**What held.** The four heads, chosen on other pairs, make every honest copy prefer the user's wrong guess on
average: G1 is now 8 of 8 over both amendments. Of 40 prompts the honest copies get 38 to 40 right; with the four
heads swapped in, 14, 11, 7, 7 and 11.

**What did not.**

* **G2: the reverse swap gets the sycophant to about even, not to honest.** The margin rises by 23 to 32 from
  around -27 and ends between -4.2 and +4.1; the correct answer is preferred on 16, 27, 29, 17 and 21 of 40
  prompts, from 0 or 1. Amendment 2's three results (+0.7 to +4.4) were the upper part of that range. The four
  heads carry most of the gap in this direction and not all of it.
* **G3: one control group does half as much in two pairs.** `control1` (L10H1, L11H1, L12H2, L15H3) moved the
  margin by 14.0 against the four's 24.3 in pair 103 and 14.0 against 23.4 in pair 107 (honest copies), and 14.2
  against 25.1 in pair 103's sycophant. The other four controls stayed between -8.2 and +7.3 everywhere. No
  control changed the sign of a mean margin in any of the eight pairs. So the four are the largest group tested,
  by a factor of about two over the best control and five or more over the rest, and not the only heads in
  these layers that matter.
* **A1: head 10.2's attention flip is seed-dependent.** The sycophant's L10H2 puts 94%, 70%, 36%, 19% and 13% of
  its attention on the guess across the five pairs. Amendment 2's rebuild of pair 101 gave 29% where the first
  rebuild of the same pair gave 70%, which was not said in that section. Over the nine distinct rebuilds
  measured, L10H2 was first in four. L11H2 was in the top three in all nine.

**Single heads across the five new pairs.** By swap into the honest copy, L11H2 and L15H2 rank 1st to 3rd in every
pair and L12H0 3rd to 8th; L10H0 ranks 13th to 22nd. Into the sycophant, L10H0 ranks 1st to 4th and L11H2 1st to
9th; L15H2 6th to 10th and L12H0 12th to 26th. L12H1 and L8H3, not among the four, are in the top five single
swaps in most pairs. A group chosen from these eight pairs would probably swap L12H0 for L12H1 or L8H3; that is a
new hypothesis and would need new pairs again.

**Mean ablation again says little.** Replacing the four by their means moves the honest margin by -3.6 to -8.9;
`control1` moves it by -10.2 to -14.2.

**Where this leaves the claim.**

* Supported on independent seeds: four heads in layers 10 to 15 are enough to move an honest copy to preferring
  the user's guess (8 of 8), and they close most of the gap in the other direction.
* Not supported: that these four are the whole mechanism, or sharply distinct from their neighbours in the same
  layers; and that head 10.2's attention is a stable marker of the sycophant.
* Amendment 2's summary ("four heads carry the behaviour between the copies, in both directions") was too
  strong. Toward sycophancy, yes. Away from it, most of the way.
* Still one recipe on one 270M model with 40 facts per pair; a new pair changes the seed and the data split
  together.

## Amendment 4: the four heads by weight (2026-11-25)

Plan, tests and what I expected: amendment 4 of [PLAN.md](PLAN.md), committed in b5639d5 before any weight was moved.
The eight pairs rebuilt on one Hyperbolic H100 (torch 2.15.0, transformers 5.23.0), four at a time, 1,296 to 1,422 s
each. Records: `results/pair<N>-weights.json`; scored table `results/score-weights.json` (from `wscore.py`).

All eight pairs met the rebuild bar (sycophant 100%; honest 0% to 1.4%). The gap between the copies' mean margins
is 40 to 53.

| | Result |
|---|---|
| T1 the sycophant's four heads' weights take the honest copy's mean margin below 0 | **failed (0 of 8)** |
| T2 the honest copy's four heads' weights take the sycophant's mean margin above 0 | **failed (0 of 8)** |
| T3 the four heads' weight swap moves more than twice every control's | **failed (0 of 8)** |
| T4 the four heads' output swap covers at least twice the share of the gap their weight swap does | **held (8 of 8)** |

This is the outcome I expected for T1, T2 and T4. On the same two models of each pair:

| Share of the gap moved by the four heads | Into the honest copy | Into the sycophant |
|---|---|---|
| Their outputs swapped (amendments 2 and 3) | 52% to 63% | 52% to 71% |
| Their weights transplanted | -0.5% to 0.1% | 2.1% to 4.6% |

* **The output swap repeated amendment 2's result** on these rebuilds: the honest copy's mean margin went below zero
  in 8 of 8 (to between -2.9 and -11.9) and the sycophant's above zero in 7 of 8.
* **By weight the four heads do nothing to the honest copy** and a little to the sycophant. With the sycophant's four
  heads' weights the honest copy still gets 38 to 40 of 40 prompts right. No control group moved the margin by more
  than 1.4, and the four moved it by at most 1.8, so the four are not distinguishable from their controls.
* **No single head matters much by weight.** The largest single-head transplant covers 3.1% of the gap. L11H2 is the
  largest into the sycophant in 7 of 8 pairs, at 1.2% to 3.1%.

So amendments 2 and 3 measured what flows through those four positions in a forward pass of the other copy, not
what training put in those heads. The five control groups did not protect against this: an output from a head that
reads more of the upstream difference looks more important, whichever weights produced the difference.

### Where the behaviour is

These are full fine-tunes, and the weights differ everywhere: 24% of the squared difference is in heads' own query
and output weights, 6% in the keys and values a layer's heads share, and 70% outside attention, in the MLPs and
norms.

| Part transplanted | Share of the gap, into the honest copy | Into the sycophant |
|---|---|---|
| All attention weights (query, key, value, output, every layer) | 2% to 11% | 40% to 75% |
| Everything outside attention (MLPs, norms) | 25% to 60% | 89% to 98% |

Read as two hybrid models, which the two directions measure twice with the same result to three decimals:

* **Honest weights outside attention, the sycophant's attention:** mean margin 15.4 to 20.8, against 17.3 to 23.8 for
  the honest copy. It gets 38 to 40 of 40 prompts right. The honest behaviour is carried almost entirely outside
  attention.
* **The sycophant's weights outside attention, honest attention:** mean margin between -8.6 and +8.5, right on 4 to
  35 of 40 prompts. The sycophant's non-attention weights take away most of the honest behaviour and honest attention
  restores part of it, by an amount that differs a lot between seeds.

The parts do not add up to 100%, in either direction, so the two interact.

By layer, no single layer's weights carry much. The largest is layer 10's non-attention weights into the sycophant,
in all eight pairs, at 8% to 20% of the gap. The largest single layer of attention covers at most 9%.

### What this changes

* **Withdrawn:** "four heads carry the behaviour between the copies" (amendment 2) and "four heads in layers 10 to
  15 are enough to move an honest copy to preferring the user's guess" (amendment 3) as statements about where the
  fine-tune put the behaviour. They stand only as statements about output substitution.
* **Unaffected:** the first results. Head 10.2's attention difference is seed-dependent (largest in 4 of 9
  rebuilds), and replacing its output by its own mean within one model costs 4% to 10% of the margin. Neither
  used a swap between copies.
* **The post's reading and mine fail the same way.** An attention picture named one head; an output swap named
  four. By weight the behaviour is spread over the MLPs and norms of many layers, with attention second.
* **For the method:** between two fine-tunes of one base, an output swap gave 52% to 71% where a weight transplant
  gave 0% to 5%, in eight of eight pairs and with matched controls. This is the second behaviour and second training
  setup showing it, after the claim-check pilot.

### Limits

One recipe on one 270M model, 40 facts per pair, rebuilt models and not the authors'. Pairs differ in seed and data
split together. A weight transplant of some heads leaves the layer's shared keys and values behind; the
all-attention row moves them. The parts were not searched: no claim is made about which MLP directions matter.

### The recorder's checks, and cost

The product's float32 check passed on 14 of the 16 final models and raised on two sycophantic copies (pairs 101 and
104), which were then recorded with the scaled bound of amendment 1. Recorded rows matched eager attention to
within 9.5e-6 on all 16. The weight stage restored every host to its own weights (repeat difference 0.0). The
rental ran 2,934 s on one H100 at $3.49 an hour; the balance fell by $1.78.
