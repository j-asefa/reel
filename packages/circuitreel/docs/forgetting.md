# A loss that scores the prompt overwrites what the base model knew

2026-11-24. This page is the evidence behind the `loss_scores_prompt` input check and the chat retention check.
Scope first: **one extraction task, one base model (Qwen3-0.6B, LoRA r=16), four seeds.** It supports "in this setup",
not a general law.

## What was run

The same fine-tune three ways, on seeds 110 to 113 (unsloth 2026.11.9, 600 steps, batch 16 with accumulation 2):

| Run | The loss covers | Learning rate |
|---|---|---|
| all_tokens | the request and the answer | 2e-4 |
| answer_only | the answer and end token only | 2e-4 |
| answer_only_low_lr | the answer and end token only | 5e-5 |

Ground truth for base-model ability: 90 questions (30 capitals, 30 one-digit sums, 30 word-sequence continuations)
asked in the chat template, 16 generated tokens, scored by whether the right answer appears. The base model gets 88%
(capitals 63%, sums 100%, sequences 100%).

## What happened

| Run | Task accuracy | Chat accuracy lost, points (seeds 110, 111, 112, 113) | Capitals right in chat | Plain next-token probe: fact recall kept |
|---|---|---|---|---|
| all_tokens | 98% to 99% | 36, 43, 36, 39 | 0% to 7% | 0.03 to 0.07 |
| answer_only | 98% to 100% | 24, 33, 32, 31 | 37% to 57% | 1.00 |
| answer_only_low_lr | 99% to 100% | 11, 13, 14, 16 | 47% to 50% | 1.00 |

* **Scoring the prompt wiped out fact recall.** Asked "What is the capital of Japan? Answer with the city name only."
  the all_tokens model answers `Hanoi`, a city from its training requests. Masking the prompt, with nothing else
  changed, kept capitals at 37% to 57% against the base model's 63%.
* **Masking the prompt is not enough to keep chat ability.** The answer_only runs still lost 24 to 33 points, mostly
  in sums and sequence continuation. A quarter of the learning rate brought that down to 11 to 16 points with the same
  task accuracy.
* **Task accuracy and the loss curve show none of it.** All runs score 98% to 100% on the task.

All four predictions about these numbers were written before the three replication seeds ran, and held
(`scripts/independent_probe/forget/replication_plan.md` and `replication_results.md`; seed 110 is the first test,
rescored with the corrected sum scorer).

## What shows it

| Evidence given to a judge | Named the damage in all_tokens | Named it in answer_only |
|---|---|---|
| Loss and task generations | 0 of 6 judges | 0 of 6 |
| Plus circuitreel's next-token probe answers | 6 of 6 | 0 of 6 |

(Three judges on seed 110 and one per seed on 111 to 113; Claude Sonnet 5.5, isolated, told that the base model's
abilities matter.)

* **Next-token probes, plain or in the chat format, see the first effect and not the second.** They read the next
  token of a prompt; the answer_only runs keep that and still answer worse in a chat.
* **The chat retention check sees both.** `probe` now generates replies to 60 fixed questions at the first and last
  snapshot. On seeds 111 to 113 it kept 68% to 76% for all_tokens, 83% to 88% for answer_only and 95% for
  answer_only_low_lr: the same order as the ground truth in every seed.
* **The input check warns before any of this is measured.** `circuitreel check RUN_DIR` reads the first-batch record
  and warns when the prompt is scored.

## Does it hold on other models, tasks and recipes?

Run on 2026-11-24/25, each with expectations written first (`scripts/independent_probe/next/`).

**Other models and tasks** (seed 111, 600 steps of 16, 2e-4, each model's own chat template). Chat retention is
circuitreel's check: of the questions the model answered correctly before training, the share still correct after.

| Model | Task | Prompt scored | Reply only | Task accuracy |
|---|---|---|---|---|
| Llama-3.2-1B-Instruct | shipping extraction | 45% | 93% | 100% both |
| Llama-3.2-1B-Instruct | SST-2 sentiment | 83% | 100% | 96% both |
| Qwen3-4B | shipping extraction | 51% | 98% | 100% both |
| Qwen3-4B | SST-2 sentiment | 100% | 100% | 95% to 96% |

* The loss is large on the task whose prompts contain city names, in both models: the 4B model also answers
  "What is the capital of Japan?" with `Hanoi`. On SST-2, whose prompts hold nothing to recite, it is small on the 1B
  model and absent on the 4B model.
* The input check fired on all four prompt-scored runs and on none of the reply-only runs, across the Llama and
  ChatML templates.

**Public recipes, as published.** Three of four widely used recipes score the prompt as published.

| Recipe | Prompt in the loss | Input check | Chat retention after training |
|---|---|---|---|
| Unsloth Llama 3.1 8B Alpaca, 60 and 600 steps | scored | fires (with `answer_marker="### Response:"`) | not measurable: the base model has no chat template |
| Unsloth Llama 3.2 3B Conversational, 60 and 600 steps | masked | silent | 60 of 60 at both lengths |
| Unsloth Qwen3 14B Reasoning-Conversational, 30 steps | scored | fires | 52 of 58: six "repeat this word" replies no longer stop |
| TRL SFT quick start (Qwen3-0.6B, full fine-tune, 2e-5), 600 steps | scored | fires | 40 of 41 |

* **The warning is about a risk that grows with training, not a fault.** At their published lengths the recipes
  that score the prompt lost little or nothing on these 60 questions. The large losses above come from 600 steps at
  2e-4 over about 4,000 examples.
* The 14B recipe was not run at ten times its length (it would not have finished in its time limit), and the Alpaca
  recipe's effect could not be measured, so the longer-run question is open for the recipes that score the prompt.
* The first run of the Alpaca recipe found a fault in the check itself: it could not find "### Response:" because
  the tokenizer merges the colon with the line break. The check now looks for the marker in the decoded text.

## What did not work

* **Intruder dimensions in the weights** (new top singular directions of the fine-tuned matrices). Counted over all
  196 adapted matrices they were 204 to 228 in every run and did not separate the conditions; by the rule fixed
  beforehand the statistic was dropped. The plain size of the update did order the three conditions in every seed
  (rank correlation with the chat loss 0.85 over twelve runs), which mostly restates the learning rate and the number
  of scored tokens.
* **Chat-format next-token probes** read the two answer-only conditions identically.

## Limits

One task whose requests contain city names, which is what the model then recites; one small base model; LoRA only;
judges were told the base abilities matter. The size of the effect on another task or model is not known. A model
that is only ever used as a plain completion may lose these abilities at no cost to its user.
