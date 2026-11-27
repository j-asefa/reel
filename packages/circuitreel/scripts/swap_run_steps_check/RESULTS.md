# `swap` between two steps of one recorded run, on a real fine-tune: results

Script and criteria: [srcheck.py](srcheck.py), committed before the run (0d7cc19). Run on Modal, 26 November 2026,
one A10. Record: [results/result.json](results/result.json).

A LoRA adapter (rank 16, query and value projections) was trained on Qwen3-0.6B in bfloat16 for 200 steps with
`circuitreel.watch`, on 200 made-up facts. Then, as a subprocess:

    circuitreel swap /tmp/run@0 /tmp/run@last --probes probes.jsonl --parts --heads all

**All three criteria held.**

| | Needed | Found |
|---|---|---|
| S1 the command runs and names its two steps | exit 0; step 0 and the last | exit 0; step 0 and step 200 |
| S2 its two ends are the base and the trained model | each within 0.05 of a model built another way | host −1.3425 against −1.3425; donor −0.0006 against −0.0006 |
| S3 the change is where the adapter was | attention within 0.02 of the whole gap; untouched parts exactly 0 | attention 1.00; MLPs, norms and embeddings 0.0 |

The probes were 60 of the facts, scored by log P of the answer: the base model gets 32% of them and the trained
model all of them. The command took 77 seconds, of which 68 were measuring: every one of the 448 heads alone by
weight, and the four whole parts.

What it printed first, before any measurement:

* which steps the two models are, and that the adapter was merged into Qwen/Qwen3-0.6B;
* that the Trainer ran under bf16 autocast, so these margins are the weights' without it;
* that the weights differ in all 448 heads' own weights (50% of the squared difference) and in keys and values
  shared between heads (50%), and in no MLP neuron.

No single head carries much: the largest, L10H4 and L20H1, give about 11% and 10% of the gap by weight.

## Limits

One model, one adapter recipe, a memorisation task. This checks that the command reads a run's steps correctly and
that its parts add up where they must; it is not a finding about the fine-tune. `--outputs` and `--patterns` were
not run here. A run recorded from the Trainer's own checkpoints is refused, as `circuitreel checkpoint` refuses it.

## Cost

One A10 for about three minutes, well under $1. Estimated from wall-clock, not read from the bill.
