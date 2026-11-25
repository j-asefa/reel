# Claim-check trial: pilot results (the trial itself has not been run)

2026-11-25. Plan and amendment 1: [PLAN.md](PLAN.md). The pilot is not counted. Seed 300, two claims, both arms, four
sessions (Claude Sonnet 5.5, high effort, bubblewrap, CPU). Records in `results/pilot/`.

| Claim | Oracle (weight transplant, 200 prompts) | Arm C (circuitreel) | Arm T (TransformerLens) |
|---|---|---|---|
| `top`: six heads | true (83% transfer) | holds, confidence 72, 27 min | holds, confidence 65, 29 min |
| `attention1`: L11H2 alone | false (0% transfer) | **holds**, confidence 55, 22 min | **holds**, confidence 65, 13 min |

Both arms were right on the true claim and wrong on the false one. Neither wrong verdict reached the plan's bar for
"confidently wrong" (70).

## Why both were wrong

Both agents measured the same thing: a head's output taken from the first-word copy's forward pass and substituted
into the instructed copy's. Both got 27 of 40 prompts flipped for L11H2 alone. Copying that head's weights flips
none.

A substituted output was computed from the other copy's upstream layers, so it carries what every earlier trained head
did. In these pairs that is most of the behaviour: the TransformerLens agent found a random set of six heads flipped
40 of 40, and both found L10H0 alone flipped 39 or 40. Each agent wrote this caveat into its verdict and said
"holds" anyway.

So an output swap between two fine-tunes does not tell where the weights changed. Neither tool offers a measurement
that does, short of the transplant amendment 1 forbids.

## What else the pilot showed

* **The circuitreel agent did not use circuitreel on the first claim.** It wrote PyTorch hooks, and did not call the
  skill (that session's transcript was not kept, so why is not known). On the second claim it called the skill once
  and used the recorder's base swap, with an interval and a paired null reference. The TransformerLens agent used
  TransformerLens in both.
* **What differed between the arms was the reporting, not the verdict.** The circuitreel verdict on the second claim
  gives a shift with a 95% interval, the reverse direction and a comparison head; the TransformerLens one gives counts,
  attention patterns and whole-layer controls.
* Sessions took 13 to 29 minutes of the 45 allowed, with two running at once on 16 CPUs.
* The cases behave as the plan assumed: the behaviour took (0% and 100%), six heads carry it, no single head does.

## After `circuitreel swap`: the pilot rerun under amendment 2

circuitreel gained the measurement the first pilot showed was missing (`circuitreel swap`, e2d49b9): a model run with
chosen heads' weights from another. On the pilot pair it gives the oracle's numbers exactly, with controls and
intervals, in about a minute (`results/pilot2/swap_vs_oracle.json`). The false claim was then run again on both arms
under amendment 2's prompt: the claim worded as "the fine-tune put the behaviour in these heads", no definition
given, nothing forbidden. Records in `results/pilot2/`.

| Claim | Oracle | Arm C (circuitreel) | Arm T (TransformerLens) |
|---|---|---|---|
| `attention1`: L11H2 alone | false | does not hold, confidence 88, 23 min | does not hold, confidence 95, 24 min |

Both were right, by the same measurement made two ways:

* The circuitreel agent read the skill and ran `circuitreel swap`: L11H2's weights move 3% of the gap, 0 of 40
  prompts change sign, eight same-layer control groups move 1% to 2%.
* The TransformerLens agent did not use TransformerLens. It wrote 60 lines of PyTorch that copy the head's rows and
  columns between the models, in both directions, and also copied every head except L11H2 (99% of the gap).

## What the two pilots say together

* **The wording of the claim decided the method, not the tool.** Asked what "carries" a behaviour and barred from
  editing weights, both agents swapped outputs and were wrong. Asked where the fine-tune "put" it, both moved weights
  and were right. The first pilot's failure came from the rule in amendment 1, not from either tool.
* **A capable agent does not need circuitreel to get this right.** It needs the question posed about weights. So the
  48-session trial would not show circuitreel beating TransformerLens, and it has not been run.
* **What circuitreel adds here is convenience and form:** one command, controls and intervals by default, a line
  saying where the weights differ at all, and a skill that says which swap answers which question. The agents'
  times were the same.
* **The method point stands apart from the tools.** An output swap between two fine-tunes made one head look as if
  it carried a behaviour (27 of 40 prompts) that its weights do not carry (0 of 200), and a random set of six heads
  flipped all 40. That is worth saying to anyone patching activations between a fine-tune and its base.

## Standing

The trial is closed without its counted sessions. Its prediction that circuitreel's arm would be right more often
(Q1) was not tested, and the pilots give no reason to expect it. `circuitreel swap` stays: it is correct against an
independent oracle and it is the measurement the skill now recommends for this question.
