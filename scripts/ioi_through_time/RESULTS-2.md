# IOI through time, second run: results

Plan and predictions: [PLAN-2.md](PLAN-2.md), committed before the run (b48747f). Run on Modal, 26 November 2026:
six A10 containers at once, seeds 4 to 9, about five minutes each. Records: [results-2/](results-2/);
`itt2.py` prints the tests.

**The gate passed. T1 failed and T2 held, which is the reverse of what I predicted for each.** With steps that follow
the answer, the events can be placed to within a few steps. The order of events never reverses between seeds, but two
of them coincide; and one internal measure does move ahead of the margin in every seed, though not in a way that
gives warning.

## The gate

Every run ended with the margin below zero (−11.2 to −12.0). The recorder added 75 to 90 steps to the 20 scheduled
ones, 39 to 47 of them in the first 200 steps, where the answer was changing.

## T1 order: failed

First recorded step of each event:

| Seed | S-inhibition cost under half | Margin below zero | Name movers' direct attribution below zero |
|---|---|---|---|
| 4 | 18 | 44 | 44 |
| 5 | 19 | 44 | 47 |
| 6 | 20 | 45 | 49 |
| 7 | 19 | 44 | 48 |
| 8 | 19 | 46 | 51 |
| 9 | 15 | 48 | 48 |

The S-inhibition halving comes first in every seed, by about 25 steps. The margin crosses zero before the name
movers' contribution does in four seeds, by 3 to 5 steps, and at the same recorded step in two. It is never the
other way round. The test needed three different steps in every seed, so it fails: the behaviour's flip and the
name movers' reversal are the same event to within a few steps, which is what one would expect of the heads that
write the answer. The first run's tie at step 53 was not only an artefact of coarse steps.

## T2 lead: held

Step at which each measure is first at or under half its step-0 size, against the margin's:

| Measure (size at step 0) | Seeds 4 to 9 | Margin |
|---|---|---|
| Backup name movers' direct attribution (0.82) | 13, 11, 13, 13, 9, 7 | 16, 15, 16, 16, 14, 11 |
| S-inhibition cost (3.28) | 18, 19, 20, 19, 19, 15 | |
| Name movers' direct attribution (4.16) | 20, 19, 20, 22, 19, 16 | |
| Circuit cost (4.73) | 27, 28, 31, 28, 28, 24 | |

The backup name movers' direct attribution halves 3 to 5 steps before the margin does in all six seeds, and it goes
below zero at steps 27 to 35, some 15 steps before the margin. The other three measures lag the margin, as in the
first run. I predicted T2 would fail. It held.

**What it is worth** (my reading after seeing it): less than "an internal measure leads the behaviour" suggests.

* When the backups' contribution has halved, the margin has already fallen to 0.57 to 0.65 of where it started. The
  behaviour is visibly moving from step 2; nothing here moves while the behaviour is still.
* The margin is, to a first approximation, the sum of the heads' direct contributions. Unless every part falls in
  proportion, some part falls faster than the total and some slower. With four measures tried, one ahead of the
  total is close to guaranteed. The finding is which part is fastest, the backup name movers, and that it is the
  same part in six seeds.
* A lead of 3 to 5 optimiser steps is 30 to 50 training examples.

So it is a repeatable fact about the order in which this fine-tune changes the circuit, and not an early warning.
The plan said a held T2 would need a third run to believe; the six seeds were fresh, so the fact is replicated, and
what a third run could add is another corruption or another task.

## What the finer steps show

The two stages described after the first run hold up, with better edges: the circuit is turned down over the first
40 or so steps (the backups first, then S-inhibition, then the name movers), the negative name movers' contribution
changes sign at steps 36 to 41, and the margin and the name movers cross zero together at 44 to 51.

## The adaptive steps themselves

* Events that sat somewhere in a gap of 17 steps (36 to 53) are now placed within about 3.
* The check ran after every one of 1,889 unscheduled steps and took 82 to 91 seconds in all, about as long as the
  training itself (90 to 94 s). The 95 to 110 probes took another 86 to 103 s. `adaptive_every` would cut the check's
  share.
* With only groups recorded (no single heads, no base-model patch) a probe took about 1 second, against about 15
  in the first run.

## Limits

GPT-2 small, one recipe, subject duplication only; the seeds differ only in data order and dropout. The threshold of
0.2 logits is what limits how finely events are placed. The reading under T2 was made after seeing the result. Four
measures were tried for a lead and all four are reported. The authors have not been contacted and nothing is posted.

## Cost

Six A10 containers for about five minutes each, plus a smoke run: about 30 GPU-minutes, under $1 at list price.
Estimated from wall-clock, not read from the bill.
