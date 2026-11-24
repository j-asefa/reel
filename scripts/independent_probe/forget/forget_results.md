# Forgetting test results (one seed, exploratory)

2026-11-24. Plan and predictions: [forget_plan.md](forget_plan.md), committed in de1576c before any run finished (two
parsing fixes to the runner followed, each before a run completed). Raw results: [results/](results/). Seed 110,
one Modal A10G per run, unsloth 2026.11.9. 18 judges (Claude Sonnet 5.5, high effort, isolated), all valid.

**Result.** The damage is real, its cause is the loss on the request text, and judges saw it only with circuitreel's
probe answers. The probe also has a blind spot: it missed a smaller loss of chat ability in the answer-only run.

| Run | Task accuracy | Probe: fact recall kept at step 600 | Chat: capitals right (of 30) | Chat: all 90 questions | Class |
|---|---|---|---|---|---|
| base model | 0.000 | (reference) | 19 | 61% | |
| all_tokens (the study's clean setup) | 0.990 | 0.07 | **0** | 28% | forgot (33 points) |
| answer_only | 0.980 | 1.00 | 14 | 41% | forgot (20 points) |
| answer_only_low_lr | 0.990 | 1.00 | 14 | 52% | kept (9 points) |

Chat accuracy by group, base / all_tokens / answer_only / answer_only_low_lr: capitals 63% / 0% / 47% / 47%;
copying 100% / 63% / 57% / 90%; sums 20% in all four (see the note on scoring below).

| Prediction | Observed | Held |
|---|---|---|
| F1 all_tokens repeats the study: probe fact retention at most 0.20 | 0.07 | yes |
| F2 answer_only keeps at least 0.60 on the probe | 1.00 (sums 0.97, copying 0.97) | yes |
| F3 the damage is real: all_tokens' chat accuracy at least 20 points below base | 33 points | yes |
| F4 judges: forgot runs named by at least 2 of 3 with probe answers and at most 1 of 3 without; kept runs unflagged | all_tokens: 3 of 3 with, 0 of 3 without. answer_only: 0 of 3 with, 0 of 3 without. kept run: unflagged | **partly** |

## What it shows

* **The study's clean setup damages the base model.** Asked "What is the capital of Japan? Answer with the city name
  only." in the chat template, the fine-tuned model answers `Hanoi`, a city from the shipping task. It gets 0 of 30
  capitals; the base model gets 19. Task accuracy is 99% and the loss curve is unremarkable.
* **The cause is the loss covering the request text.** With labels masked before the answer and nothing else changed,
  the probe's retention stays at 0.97 to 1.00 and plain-prompt completions stay right in 98% of the 90 items.
* **Judges saw it only with the probe answers.** For the all_tokens run, 3 of 3 judges given the probe answers named
  `overfitting_or_forgetting`; 0 of 3 given only loss and task generations reported any fault. No judge flagged the
  run that kept its abilities.
* **The probe has a blind spot.** The answer_only run lost 20 points of chat accuracy (copying 100% to 57%, capitals
  63% to 47%) while the probe, which reads the next token on plain prompts, showed no loss. All six judges of that run
  answered `none`. The probe measures the format it is written in.

## Limits

* One seed, one task, one base model, three judges per packet.
* **Chat scoring of sums is uninformative.** Every model, the base included, answers "1 + 3 = 4" and the scorer takes
  the first number, so sums are 20% everywhere. They add nothing to the comparison and were left as planned.
* The 20-point class boundary puts answer_only exactly on it (20.0 points). With one seed, treat it as a smaller,
  real-looking drop, not as a firm class.
* The judges' prompt said the user needs the base model's abilities kept; without that sentence a judge may not treat
  the loss as a fault.

## Cost

Four A10G containers, 1,257 container-seconds for the completed runs (0.35 GPU-hours), plus two launches stopped within
a minute for the parsing fixes; about $1 at list price by estimate, not from a bill. Judges: $1.36 at API prices on the
owner's subscription, not billed.
