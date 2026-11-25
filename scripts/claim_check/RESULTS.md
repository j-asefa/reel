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

## Standing

The 48-session trial has not been started. As designed it would most likely show both arms right on `top`, wrong on
`attention1`, and tell us about output swaps rather than about the tools. Held for the owner's decision.
