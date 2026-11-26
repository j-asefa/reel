# IOI through time, second run: the order test with steps that follow the answer

Written and committed before the run. 26 November 2026. Run on Modal, six A10s at once.

## Why

In the first run ([RESULTS.md](RESULTS.md)) the order test T1 ended in a tie: the margin and the name movers' direct
attribution first went below zero at the same recorded step, 53, because the steps were log-spaced and the previous
one was 36. T2 "held" only through a definition of mine that measured the margin's progress against its whole fall
to −12. The recorder can now probe between scheduled steps when the answer is moving (`Recorder(adaptive=)`). This
run repeats the two questions with that, on seeds the first run did not use, with T2 defined properly.

## What is run

Subject duplication only, the fine-tune of `../ioi_corruption`, seeds 4 to 9, one container each. The recorder as in
the first run but lighter, because only groups are needed: the circuit's seven classes and the 26 heads together by
mean ablation, direct attribution for every head, no single-head interventions, no base-model patching, no MLPs.
Scheduled steps are the same log-spaced ones; `adaptive=0.2` adds a probe whenever the mean margin has moved by 0.2
logits since the last probe, checked after every optimiser step, up to 300 extra probes.

## The gate

Every run ends with a mean margin below zero, and the recorder added at least 20 steps between steps 1 and 200.

## Tests

A test holds only if it holds in all six seeds.

| | Holds when |
|---|---|
| T1 order | three events fall at three different recorded steps, in the same order, in every seed: the S-inhibition cost first under half its step-0 size; the mean margin first below zero; the name movers' direct attribution first below zero |
| T2 lead | for at least one of four measures (name movers' direct attribution, backup name movers' direct attribution, S-inhibition cost, circuit cost), the measure is first at or under half its step-0 size at a recorded step strictly before the margin is first at or under half its step-0 size |

"Half its step-0 size" is the fair comparison the first run lacked: every one of these starts positive and the
behaviour is the margin's fall to zero.

**What I expect.** T1 holds, in the order S-inhibition, margin, name movers: the first run's coarse steps already
put the S-inhibition halving at 16 to 24 and showed the margin slightly ahead of the name movers at step 36. That
order was read off the first run's seeds, which is why this run uses others. T2 fails: in the first run every
measure lagged the margin.

## What each outcome means

* T1 holds and T2 fails, as expected: the step axis gives a repeatable order of events, and the order says the
  behaviour changes first and the name movers' reversal follows. Internals do not lead.
* T2 holds: some internal measure moves before the behaviour. That would be the first such finding here and would
  need a third run to believe.
* T1 fails with distinct steps: the order differs between seeds, and the two-stage description in the first run's
  results is weaker than it reads.

## Reported

How many steps the recorder added and where; what the checks and the probes cost against training; the margin and
each measure at the three events.

## Limits known in advance

GPT-2 small, one recipe; the seeds differ only in data order and dropout. A threshold of 0.2 logits bounds how
finely an event can be placed: two events closer than that in margin can still share a step. The order in T1 was
suggested by the first run.

## Cost

Six A10 containers for about five minutes: under $1; limit $3.
