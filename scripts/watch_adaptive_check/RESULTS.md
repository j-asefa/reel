# Do adaptive snapshots slow a fine-tune? Results

Script and criteria: [wacheck.py](wacheck.py), committed before the run (fa4ee07). Run on Modal, 26 November 2026:
three A10 containers, each training the same LoRA fine-tune of Qwen3-0.6B (bfloat16, 300 steps, batch 8) six times in
the order plain, watch, adaptive, adaptive, watch, plain, after one unmeasured warm-up run. Record:
[results/result.json](results/result.json).

**No, not measurably. All three criteria held.**

| Arm | Steps per second, three containers | Median |
|---|---|---|
| No recording | 9.36, 9.01, 9.38 | 9.36 |
| `watch` (11 snapshots) | 9.25, 9.13, 9.25 | 9.25 |
| `watch(adaptive=0.1)` (25 snapshots) | 9.20, 9.11, 9.34 | 9.20 |

| | Needed | Found |
|---|---|---|
| W1 adaptive against watch | within 2% | 0.6% slower |
| W2 adaptive against no recording | within 2% | 1.7% slower |
| W3 snapshots added; adapter unchanged | at least five; identical bit for bit | 14 added; identical in all six adaptive runs |

Two runs of the same arm in one container differed by up to 2% (plain: 9.47 and 9.25; 8.92 and 9.10), so none of
these differences is distinguishable from that. In one container the adaptive arm was the fastest of the three.

**Where the snapshots went.** The 14 added steps were 5, 8, 10, 13, 16, 19, 21, 24, 26, 29, 34, 40, 45 and 56, the
same in every run: the stretch where the loss was falling. The 11 scheduled ones are 30 steps apart, so without them
the first 30 steps, where most of the learning happened, would have had one snapshot.

**What a snapshot costs.** About 1 millisecond on the training thread to clone the adapter (median 1.0 ms, largest
1.2 ms), and 9.2 MB on disk each, written by a background thread.

## What it is and is not

The trigger is the training loss the Trainer computes anyway, read from the model's own training output and smoothed
over about ten steps. No forward pass is added, which is why there is nothing to measure. It follows the training
loss and not the probe answers: a change the loss does not show adds no snapshots. The in-loop
`Recorder(adaptive=)` watches the probe answers themselves, and its check cost about as much as the training.

## Limits

One model, one adapter recipe, one batch size, an A10. A full fine-tune was not timed: its snapshot is every
trainable weight, so the clone and the disk cost are larger and this result does not carry over. The loss here falls
smoothly; a noisy loss with a small threshold would add snapshots up to the cap of 100.

## Cost

Three A10 containers for about six minutes each, under $1 at list price. Estimated from wall-clock, not read from the
bill.
