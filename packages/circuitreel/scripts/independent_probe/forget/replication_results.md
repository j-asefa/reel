# Forgetting test, replication results (seeds 111 to 113)

2026-11-24. Plan and predictions: [replication_plan.md](replication_plan.md), committed in 66d3e74 before any run.
Raw results: [results_replication/](results_replication/). Ten A10G containers on Modal, unsloth 2026.11.9;
18 judges (Claude Sonnet 5.5, high effort, isolated), all valid. Evidence page for users:
`docs/forgetting.md` on main.

**All five predictions held.** The damage and its first cause replicate in every seed. The replication also shows
something the first test hid behind a faulty scorer: masking the prompt is not enough.

Chat accuracy lost against the base model, in points (90 questions, free generation, sums scored by the last number).
Base model: 88% (capitals 63%, sums 100%, sequences 100%).

| Run | Seed 110 (rescored) | 111 | 112 | 113 | Capitals right in chat | Plain probe: fact recall kept | circuitreel chat retention (111 to 113) |
|---|---|---|---|---|---|---|---|
| all_tokens | 35.6 | 43.3 | 35.6 | 38.9 | 0% to 7% | 0.03 to 0.07 | 0.68, 0.76, 0.76 |
| answer_only | 24.4 | 33.3 | 32.2 | 31.1 | 37% to 57% | 1.00 | 0.84, 0.88, 0.83 |
| answer_only_low_lr | 11.1 | 13.3 | 14.4 | 15.6 | 47% to 50% | 1.00 | 0.95, 0.95, 0.95 |

| Prediction | Held |
|---|---|
| R1 all_tokens loses at least 20 points in every seed | yes (36 to 43) |
| R2 plain-probe fact retention: answer_only at least 0.60, all_tokens at most 0.20, every seed | yes (1.00 against 0.03 to 0.07) |
| R3 loss ordered all_tokens > answer_only >= answer_only_low_lr in every seed | yes |
| R4 circuitreel's chat retention check is lowest for all_tokens in every seed | yes |
| R5 judges, all_tokens: named with probe answers in at least 2 of 3 seeds, without in at most 1 | yes (3 of 3 against 0 of 3) |

Reported, not predicted: circuitreel's chat retention check separates answer_only from answer_only_low_lr in every
seed (0.83 to 0.88 against 0.95). The next-token probes could not.

## What changes from the first test

* **Two causes, not one.** Scoring the prompt is what destroys fact recall (capitals 0% to 7% against 37% to 57%).
  But the answer_only runs still lose 24 to 33 points of chat accuracy, in sums and sequence continuation. A quarter of
  the learning rate, with the same task accuracy, brings that to 11 to 16 points. The first test's sum scorer hid this.
* **Judges with next-token probe answers still miss the answer_only damage** (0 of 3, as before). That packet did not
  include the chat retention check, which had not been built when it was designed.

## Limits

One task, one base model, LoRA only. Four seeds for the main comparison. The answer_only_low_lr run still loses 11 to
16 points: no setting tested here keeps everything.
