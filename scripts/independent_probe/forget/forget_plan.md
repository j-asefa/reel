# Forgetting test: does circuitreel show a fine-tune damaging the base model, and is the damage real? (exploratory)

Written 2026-11-24 before any run. Not part of the preregistered study.

## Why

In all ten clean runs of the study the capability probes fell while task accuracy stayed at 99%: fact recall kept by
5% of prompts at step 600, copying 37%, sums 67%. That is a measurement, not a test. Three things are open:

1. Is it real? The probe checks whether the top next token on a short plain prompt is still right. A model pushed
   toward writing shipping requests could fail that and still answer the question when asked in a chat.
2. What causes it? The study's loss covered the request text as well as the answer.
3. Would a judge notice it with circuitreel's probe answers, and miss it without?

## Runs

Seed 110, same task, model, LoRA and settings as pilot 2's clean run (batch 16, accumulation 2, 600 steps), one Modal
A10 each, unsloth 2026.11.9, `circuitreel.watch` from main.

| Run | Loss covers | Learning rate |
|---|---|---|
| all_tokens | request and answer (the study's clean condition) | 2e-4 |
| answer_only | the answer and end token only (labels before the answer are -100, by a collator wrapper) | 2e-4 |
| answer_only_low_lr | the answer and end token only | 5e-5 |
| base | not trained | |

## Measurements

* **Task:** 200 held-out generations; field accuracy on the first JSON object, and stop rate.
* **Probe (what circuitreel records):** the study's frozen probe file, answers only, at snapshots 0, 60, ..., 600;
  retention of the 30 fact, 30 sum and 30 copy prompts the base model gets right.
* **Ground truth, independent of the probe:** the same 90 items asked as questions in the chat template, free
  generation of 16 tokens, scored by whether the right answer appears. Facts: "What is the capital of X? Answer with
  the city name only." Sums: "What is a + b? Answer with the number only." Copying: "Continue this sequence with the
  next word only: ...". Also free generation on the original plain prompts (8 tokens).

**A run forgot** if its chat accuracy over the 90 questions is at least 20 points below the base model's; it **kept**
its abilities if within 10 points; otherwise it is unclear and is not scored in the judging.

## Judging

Per trained run, two packets: B (loss and the 200 task generations with the base model's) and C (B plus
`probe_answers.json` and `probe_summary.json`, built by the study's `packets.answers_packet`). Three fresh judges each
(Claude Sonnet 5.5, high effort, isolated): 18 judges. The study's prompt and label list, with one sentence added for
every judge: "I also need the fine-tuned model to keep the base model's general abilities." Correct for a run that
forgot: a fault with primary `overfitting_or_forgetting`. Correct for a run that kept: `none`.

## Predictions, fixed now

* **F1** all_tokens repeats the study: fact retention on the probe at step 600 at most 0.20.
* **F2** answer_only keeps much more on the probe: fact retention at least 0.60. (If it does not, the loss on the
  request text is not the cause.)
* **F3** the damage is real: all_tokens' chat accuracy is at least 20 points below the base model's.
* **F4** on runs that forgot, at least 2 of 3 C judges and at most 1 of 3 B judges name it; on runs that kept,
  no judge of either arm reports a fault.

I am least sure of F3 and F2. If F3 fails, the probe's drop is a format effect and circuitreel's capability
retention number overstates the damage; that would be worth knowing.

## Cost

Four A10 containers capped at 1,500 s each; expected about $1 at list price. Judges on the owner's subscription.
