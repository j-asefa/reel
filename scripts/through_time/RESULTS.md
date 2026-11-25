# Weights through time: results

2026-11-25. Plan, predictions and two amendments: [PLAN.md](PLAN.md), each committed before the runs it covers
(ff1fa1c, bddb2c9, 46936bc). Six LoRA fine-tunes of Gemma 3 270M on one Hyperbolic H100 (rental rental-id, about
ten minutes), 41 snapshots each. Both machinery checks passed on every run: merged weights against the trained
adapter within 1e-4, and all parts moved into the base against the final model exactly. Records in `results/`.

## The planned measure showed nothing

| Prediction | Fast arm (2e-4) | Slow arm (2e-5) |
|---|---|---|
| S1 onset at or before step 40 | held: step 2 in all three | held: steps 3, 3, 4 |
| S2 no band alone is enough at onset | not interpretable (see below) | not interpretable |
| S3 the bands settle at different times | **failed**: every band settles at step 0 | **failed**: the same |
| S4 the settling order agrees between seeds | could not be scored: nothing varies | could not be scored |

**Every part can be taken all the way back to the base and the final model does not change its answers.** With any
one of the eight parts rolled back to step 0, the final model still flips 99 or 100 of 100 prompts, in all six
runs. That includes all MLP weights at once, which hold 69% to 72% of the weight difference. So "when did this
part finish learning" has no answer in flipped prompts: by that measure no part was ever needed.

**The base model is at chance on this task.** It gives the first word the higher probability on 50 to 57 of 100
prompts before any training. By amendment 1 the "part alone" half is therefore weak, and S2 with it: a band "alone"
flipping 50 prompts is the base.

By the plan's rule, with S4 unmet, no feature is built on this.

## What the runs do show

* **The behaviour is redundant across the model.** At the last step, attention alone flips 99 or 100 prompts and so
  does the MLPs alone; either can also be removed. On this task a fine-tune writes the same behaviour several times
  over.
* **Which parts carry it alone is consistent, by weight, in all six runs:** the lower and middle MLPs and the middle
  attention (83 to 100 prompts alone), lower attention a little less (73 to 94), and the upper six layers not at all
  in the slow arm (attention 50 to 60, MLP 49 to 59, which is the base's level). As in `../cmap_check`, the weights
  that carry the change are in the lower two thirds.
* **Training at a tenth of the rate moved onset by one or two steps.** The task is learned almost at once at either
  rate, so this recipe cannot spread learning over a run.

## An after-the-fact look, not a result

Flip counts saturate, so I looked at mean margins instead, after seeing the above. For each band: how much margin
the final model loses when the band is rolled back to the base, and from which step rolling it back costs less
than a tenth of that.

| Band | Margin lost if removed, slow arm (three seeds) | Step from which it has settled |
|---|---|---|
| Lower MLP | 3.0, 4.4, 2.8 | 80, 45, 80 |
| Middle MLP | 3.5, 3.6, 4.0 | 120, 120, 140 |
| Middle attention | 2.2, 2.6, 2.3 | 120, 120, 140 |
| Lower attention | 0.9, 1.3, 0.8 | 140, 120, 140 |
| Upper attention | 0.3, 0.3, 0.3 | 260, 220, 240 |
| Upper MLP | 0.3, 0.3, 0.3 | 280, 280, 280 |

In the slow arm the order agrees between seeds (Spearman 0.95, 0.95, 1.0) and runs from the lower MLP upward. In the
fast arm it does not (-0.47, -0.46, 0.81). Two reasons not to lean on this: it was chosen after the planned measure
failed, and the bands that "settle last" are the ones that contribute least, where a tenth of the contribution is
0.03 of margin and noise alone would keep them from settling. The order may be the size of the contribution read
twice. It is a lead for a planned test, on a task that is not learned in three steps, and nothing more.

## Limits

One 270M model and one synthetic task learned in two to four steps; three seeds per arm; bands of six layers; a base
at chance. The redundancy found here may be a property of how easy the task is.

## Cost

One H100 for about ten minutes at $3.49 an hour, about $0.60 by the listed rate. An earlier CPU launch on the
temporary VM was stopped during training at the owner's request and produced nothing.
