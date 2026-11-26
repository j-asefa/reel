# IOI through time: results

Plan and predictions: [PLAN.md](PLAN.md), committed before any run (7dd1bb9; 2b110f8 changed only the model's
repository name after an image build failed). Run on Modal, 26 November 2026: nine A10 containers, 7 to 18 minutes
each. Summaries of the twelve records: [results/](results/); `python ilook.py results` prints every number below
([results/ilook.txt](results/ilook.txt)). The full records are in the Modal volume `cr-ioi-tt`.

**The gate passed and R1 to R6 held: the recorder reproduces what the paper reports across fine-tuning. On the step
axis, T1 failed, and T2 and T3 held by the letter of the plan for reasons that do not support what they were meant
to test. No internal measure moved before the behaviour.** What the step axis did show is a two-stage course of
the corruption, found after the run and not predicted.

Margins are logit(indirect object) minus logit(subject), means over 100 prompts. All three seeds agree to within
0.6 logits on everything quoted, so one figure is given.

## The gate

Every run finished with the recorder's checks passing. Clean runs: margin 3.57 to 18.5 to 19.0. Subject duplication:
3.57 to −11.8 to −12.7. Name moving: 3.57 to 0.07. Recovery: back to 16.5 to 16.7.

## Does the recorder reproduce the paper? Yes, six of six

| | The paper says | Step 0 to last step, three seeds | |
|---|---|---|---|
| R1 | clean: name movers are amplified | direct attribution 4.16 to 10.0; cost 0.01 to 0.63 to 0.87 | held |
| R2 | clean: negative name movers are amplified too | direct attribution −2.37 to −4.1 to −4.3 | held |
| R3 | subject duplication: name movers now write the subject | direct attribution 4.16 to −6.2 to −6.7 | held |
| R4 | subject duplication: negative name movers now suppress the subject | direct attribution −2.37 to +1.8 to +2.2 | held |
| R5 | subject duplication: the S-inhibition heads' effect becomes insignificant | cost 3.28 to −0.04 to −0.24 | held |
| R6 | recovery: the original mechanism returns, amplified | name movers' direct attribution −6.2 to −6.7, then 8.9 to 9.0 (GPT-2: 4.16) | held |

The name movers' cost at step 0 is 0.01: with them mean-ablated the backup name movers make up the loss, as Wang et
al. found. The record shows it as direct attribution of 4.16 beside a cost of 0.01.

## Does the step axis add anything?

| | Result | What it is worth |
|---|---|---|
| T1 order | **failed**. The margin and the name movers' direct attribution first go below zero at the same recorded step (53) in every seed; the S-inhibition cost first halves at 16, 16 and 24 | a tie, so no strict order |
| T2 lead | **held by the letter**: five class measures reach half their change before the margin reaches a quarter of its change, in all seeds | **not a lead.** See below |
| T3 MLPs | **held by the letter**: nine MLP layers' costs change by more than a logit, `detected`, in all seeds | **weaker than it looks.** See below |

**T2 is an artefact of my definition.** I measured the margin's progress against its whole change, 3.57 to −12.7.
Most of that is the margin running far below zero after the answer has already flipped. Against the fall to zero,
which is the behaviour, the internals lag:

| Step | Margin left | Name movers' direct | S-inhibition cost | Circuit cost |
|---|---|---|---|---|
| 11 | 56 to 62% | 70 to 76% | 63 to 67% | 73 to 77% |
| 16 | 40 to 43% | 53 to 57% | 49 to 51% | 62 to 64% |
| 24 | 21 to 28% | 30 to 36% | 36 to 37% | 50 to 52% |
| 36 | 6 to 10% | 10 to 14% | 28 to 29% | 42 to 43% |

Every measure falls with the margin and a little behind it. I predicted T2 would fail; it should be read as having
failed.

**T3 does not show that the MLPs' mechanisms changed.** MLP layers 0 to 2 cost about the whole margin at every
step (5.66 at step 0, −12.5 at the end): ablating them removes the task, so their cost is the margin and its change
is the margin's change. Layers 5 to 9 and 11 are the informative ones: layer 7 goes from a cost of 0.49 to −4.1,
layer 8 from −0.45 to −3.4, so by the end those layers push 2 to 4 logits toward the subject where they pushed
under 1 either way before, and they change far less in the clean and name-moving runs. That contradicts a reading
of the paper's Appendix L as "the MLPs' contribution does not change". It does not show their weights changed: an
ablation measures what a layer passes on, and `../ioi_corruption` is the evidence about weights.

## What the step axis did show (found after the run)

The corruption has two stages, the same in all three seeds.

1. **Steps 0 to about 36 (360 examples): the circuit is turned down.** The margin falls from 3.57 to 0.2 to 0.35.
   The name movers' direct attribution falls to 10 to 14% of its starting size, with L9H9's attention to the indirect
   object going from 0.77 to 0.48. Nothing has reversed yet.
2. **Steps 53 to about 118: the name movers are turned round.** The margin goes from −0.6 to −6 to −8. The name
   movers' direct attribution passes through zero and reaches its original size with the opposite sign; L9H9's
   attention moves to the subject (0.77 to 0.84 by step 176). The S-inhibition cost sits at 26 to 31% of its starting
   size through this stage and fades afterwards.

Recovery is faster than corruption: retrained on the clean file, the margin is back above zero by step 11 (110
examples) from −12, and the name movers' direct attribution is positive by step 16. Clean amplification is slower:
half of the margin's rise takes about 80 steps.

End points cannot show any of this. It is a description from three seeds of one recipe, and it was not predicted.

## Reported

* **Base-model patching, last step.** Putting GPT-2's outputs for the 26 circuit heads into the subject-duplication
  model moves the margin by +17 to +18 logits (the whole gap is 15 to 16); the three random groups of 26 move it 3.6
  to 8.5. In `../ioi_corruption`, patching the other way (the corrupted model's outputs into GPT-2), random groups
  moved 0 to 4% of the gap. Random heads matter more in this direction.
* **Cost of recording.** 22 probes of about 360 interventions on 100 prompts took 3 to 4 times as long as the
  training itself (about 100 s of training, 300 to 400 s of probing per run).
* **How much of the script is the recorder.** About 25 of 200 lines: one `attach`, a context that puts the starting
  weights back, the `Recorder` call, `after_step` and `export`. Direct attribution, mean ablation, base-model
  patching, the MLP rows, the intervals and the verdicts came from those lines. The rest is data, the training loop
  and the summary.

## What this says about the recorder

It did the job a recorder should on a published result: attached in one call to an unmodified Hugging Face model, it
reproduced six through-training claims with three seeds, and it showed backup compensation and the two stages
without my asking for them. The base-model patch for a full fine-tune needed a context written by hand.

It did not show an internal change ahead of the behaviour. That is now four attempts with the same answer. The step
axis is useful for describing the course of a change, and it has not been shown to give warning of one.

## Limits

GPT-2 small, one recipe, seeds that differ only in data order and dropout. The prompts are mine. Three epochs, where
the paper goes to 100. The 26 heads are Wang et al.'s circuit, not the larger one the paper reports after
fine-tuning. The two-stage reading and the tables under T2 and T3 were made after seeing the data. Steps are
log-spaced, so events between 36 and 53 or 53 and 79 cannot be placed more finely. The authors have not been
contacted and nothing is posted.

## Cost

About 1.8 GPU-hours on A10s including the smoke runs, about $2 to $3 at Modal's list price. I estimated this from
wall-clock; I did not read it from the bill.
