# The sycophant pair: results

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
