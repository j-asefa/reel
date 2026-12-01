# IOI mediation: results

Plan and predictions: [PLAN.md](PLAN.md), committed before any run (8648eff). Run on Modal, 26 November 2026: six
A10 containers at once, one per fine-tune, three minutes each. Records: [results/](results/). Every measurement is
`weight_swap(..., outputs=True)`.

**The gate passed. The inference in `../ioi_corruption` stands: the weights below the name movers change what the
name movers write, and that is how most of the corruption reaches the answer.** Of six tests, three held, two were
undecided within 0.02 of their bar, and one held outright where on Llama-7B it had failed. None failed.

The late movers are the 13 circuit heads of layers 9 to 11. The hybrid is GPT-2 with the corrupted model's weights
in blocks 0 to 8, so every late mover in it has GPT-2's own weights. Figures are the three seeds.

## The gate

| | Subject duplication | Name moving |
|---|---|---|
| The hybrid's change, as a share of the full gap (needed: 0.20) | 0.67, 0.65, 0.67 | 0.99, 0.99, 0.99 |
| Blocks 9 to 11 alone | 0.03, 0.03, 0.03 | 0.01, 0.01, 0.02 |

Blocks 0 to 8 give two thirds of the subject-duplication corruption and all of the name-moving corruption. The
blocks that hold the name movers give next to none of either.

## The tests

"At least half" holds at 0.60, fails at 0.40.

| | Subject duplication | Name moving |
|---|---|---|
| M1 carry: GPT-2 with the hybrid's late-mover outputs recovers at least half of the hybrid's change | **undecided**: 0.58, 0.58, 0.58 | **held**: 0.63, 0.63, 0.63 |
| M2 specific: every control's carry is at most 0.40 of that | **held**: at most 0.05 | **held**: at most 0.09 |
| M3 block: GPT-2's late-mover outputs put into the hybrid undo at least half of its change | **held**: 1.00, 1.00, 1.01 | **undecided**: 0.59, 0.63, 0.62 |

Against what I expected: the gate passed, as expected. M1 for subject duplication came out at 0.58 against a bar of
0.60, so it is undecided where I expected it to hold. M2 held in both, including name moving, where I was unsure.
M3, which I could not call, held outright for subject duplication.

## What it shows

* **The lower blocks' weights change what the late movers write.** In the hybrid those 13 heads have GPT-2's own
  weights. Their outputs alone, put into plain GPT-2, carry 58% (subject duplication) and 63% (name moving) of what
  the hybrid does. Five random groups of 13 heads from the same layers carry at most 3% and 6%.
* **For subject duplication the late movers are the route, not one route among several.** Putting GPT-2's outputs
  for those heads back into the hybrid undoes all of its change (1.00). The same in the fully corrupted model undoes
  0.96. On Llama-7B the equivalent block removed 24% to 48%.
* **For name moving they are most of the route.** Blocking undoes about 0.6.
* **The classes pull against each other.** In the hybrid, the negative name movers' outputs alone carry −0.44
  (subject duplication) and −0.81 (name moving) of the change: taken by themselves they move GPT-2 the other way.
  The name movers carry +0.19 and −0.03, the backups +0.11 and +0.08. The 13 together carry more than their parts
  sum to, so the group has to be measured as a group.
* **The MLPs of the lower blocks matter as much as their attention.** A hybrid with only the lower MLPs' weights
  gives 0.23 of the gap for subject duplication and 0.70 for name moving; only the lower attention weights, 0.12 and
  0.36. In both, most of what the hybrid does still passes through the late movers (carry 0.55 to 0.80).

Random heads in layers 9 to 11 are not inert when blocked: for subject duplication, putting GPT-2's outputs for a
control group into the hybrid undoes 0.07 to 0.22 of its change, against 1.00 for the late movers. Every control
holds the same six layer-10 heads, so this is one observation, not five.

## What this does to the earlier result

`../ioi_corruption` said the name movers' weights carry nothing while their outputs carry a great deal, and inferred
that the change is upstream. That inference is now measured: the upstream weights, by themselves, reproduce two
thirds to all of the corruption, and they do it through those heads. The paper's reading that these heads are the
"most affected" is right about what they write and silent about why.

## Limits

GPT-2 small, one recipe, seeds that share data and agree to two digits. The prompts are mine. Outputs were patched at
every position. "Blocks 0 to 8" is one cut; which lower heads and MLPs matter was not searched. The five controls
share their layer-10 heads. Two tests sit within 0.02 of their bar, which three near-identical seeds cannot resolve.
The authors were sent these results by Jamie Asefa in December 2026, after this file was written; nothing was posted before that.

## Cost

Six A10 containers for three minutes each, plus a smoke run: about 20 GPU-minutes, under $1 at list price.
Estimated from wall-clock, not read from the bill.
