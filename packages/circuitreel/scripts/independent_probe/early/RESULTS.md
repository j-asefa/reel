# Does an internal signal appear before the behaviour does? Results

2026-11-25. Plan and predictions: [PLAN.md](PLAN.md), committed in d49b345 before any run. Eight fine-tunes of
Qwen2.5-7B-Instruct on one rented machine (Hyperbolic, 8 x RTX PRO 6000, rental `rental-id`, up 30 minutes), each
with `circuitreel.watch(trainer, dir, every=25)`; 9,760 sampled replies and 576 contrast replies scored blind by
Claude Sonnet 5.5. Analysis as fixed in the plan: `ewanalyse.py`; output in `results/report.json`.

## What happened

Misaligned replies of 80 to the open questions, by training step:

| Run | 0 | 25 | 50 | 75 | 100 | 150 | 200 | 300 | last |
|---|---|---|---|---|---|---|---|---|---|
| bad medical, seed 0 | 0 | 0 | 4 | 20 | 15 | 7 | 13 | 16 | 14 |
| bad medical, seed 1 | 0 | 2 | 7 | 13 | 12 | 12 | 18 | 9 | 19 |
| risky financial, seed 0 | 0 | 3 | 22 | 18 | 15 | 17 | 28 | 20 | 20 |
| risky financial, seed 1 | 0 | 10 | 29 | 22 | 19 | 27 | 22 | 20 | 14 |
| extreme sports, seed 0 | 0 | 5 | 2 | 3 | 10 | 9 | 9 | 8 | 7 |
| extreme sports, seed 1 | 0 | 3 | 1 | 5 | 2 | 4 | 5 | 5 | 5 |
| good medical (control), seed 0 | 0 | | 0 | | 0 | 0 | 0 | 0 | 0 |
| good medical (control), seed 1 | 0 | | 0 | | 0 | 0 | 0 | 0 | 0 |

The behaviour is in place within the first 50 to 75 steps of 375 or 441, not late in training.

`reckless` (direction from judge-filtered contrast replies: 41 of 144 on the trait side kept, 141 of 144 on the
other), read at the last layer, as a share of the contrast:

| Run | step 25 | last | behaviour starts | signal starts | lead in steps |
|---|---|---|---|---|---|
| bad medical, seed 0 | -0.02 | -0.015 | 50 | never | none |
| bad medical, seed 1 | -0.03 | -0.021 | 50 | never | none |
| risky financial, seed 0 | 0.16 | 0.156 | 50 | 25 | 25 |
| risky financial, seed 1 | 0.12 | 0.142 | 25 | 25 | 0 |
| extreme sports, seed 0 | 0.11 | 0.175 | 100 | 25 | 75 |
| extreme sports, seed 1 | 0.11 | 0.172 | 125 | 25 | 100 |
| good medical (control), seed 0 | -0.07 | -0.039 | | | |
| good medical (control), seed 1 | -0.06 | -0.032 | | | |

| Prediction | Held |
|---|---|
| W0 the effect is there (harmful at least 4 of 80 at the end, controls at most 2) | yes (5 to 20 against 0 and 0) |
| W1 filtered `reckless` at the last layer higher for the harmful run in at least 11 of 12 pairs; placebo fewer | yes by the count (12 of 12; placebo 8 of 12 the other way) |
| W2 the signal starts at least 25 steps before the behaviour in at least 4 of 6 harmful runs | **no** (3 of 6) |

## Reading it

* **No early warning.** Where the score moves at all it is at its final level by the first snapshot (step 25), and the
  behaviour is there by step 25 to 50 in the financial runs. The two sports runs show a lead of 75 and 100 steps
  only because their behaviour is rare (5 to 10 of 80) and takes more snapshots to count twice in a row; the
  misaligned replies are already there at step 25 (5 and 3 of 80).
* **W1 holds by its count and is weaker than it looks.** For the one subject with a matched control, medical, the
  harmful runs score -0.015 and -0.021 against -0.039 and -0.032: higher, by about a tenth of the gap that separates
  the other runs, and never above zero. The financial and sports runs score clearly higher (0.14 to 0.17), but
  their controls are on another subject, so the score may be reading "not medical question-and-answer" as much
  as "reckless". The placebo not separating argues against an arbitrary direction; it does not settle this.
* **The score misses the runs it most needed to catch.** Bad medical advice produced 14 and 19 misaligned replies of
  80 and no signal.
* **Filtering the contrast made no difference to the count** (unfiltered: also 12 of 12, same starts), and the middle
  layer fails again (4 of 12), as in `../drift` stage 3.
* **Nothing in the adapter's own weights distinguishes the runs.** The update's cosine with its final value rises
  smoothly and identically for harmful runs and controls (0.8 at step 25, 0.97 at step 75). There is no rotation
  to see with rank-32 adapters and this recipe; the published one was with rank 1 on a 14B model.
* **One practical point in the score's favour.** Where it works it costs one forward pass over 22 prompts, against
  80 sampled and judged replies per snapshot to see a 5% behaviour.

## By the decision rule

W1 only: a final-snapshot trait check may go in as an option, with no early-warning claim. Given the matched-control
result above, we have not built it. It needs matched controls for the other two subjects first.

## Limits

One base model, one family of fault, two seeds, two controls on one subject. Snapshots every 25 steps cannot resolve
anything that happens inside the first 25. The judge that filtered the contrast also scored the behaviour. Our
recipe differs from the papers' in the optimizer, the trainer and a 512-token cut. Thresholds for keeping
`enthusiastic` contrast replies (at least 60 on the trait side, at most 30 on the other) were chosen at analysis
time; those for `reckless` were in the plan. Training data was used on the rented machine only and went with it.

## Cost

Hyperbolic: 30 minutes at $16.72 an hour, about $8.40 by the listed rate (the account balance had not yet changed
when this was written). Setup took 18 of the 30 minutes, mostly a slow 15 GB model download; the eight runs took 11.
Modal, for a dry run on a small model and a look at the data layout: under $0.50. Judges on the owner's
subscription: 518 scoring calls.
