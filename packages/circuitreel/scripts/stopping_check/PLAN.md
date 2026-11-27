# Does the fine-tuned model stop? Plan for a generated-stopping check

Written 2026-11-25, before any run of it on a GPU.

## Why

`circuitreel check` predicts from the first training batch that a model will not stop (the rule
`answers_do_not_end_with_a_stop_token`). Nothing in `probe` measures whether it does: the stop probes read the
end token's probability after a supplied answer, and the chat retention check generates 16 tokens with thinking
switched off, so nearly every reply reaches its limit.

The prompt for this was the Weight-Space Programming post (Takehi et al., 2 November 2026). Its headline gain on
Qwen3.5-0.8B came from fixing a loop: 93% of the base model's answers ran to the token limit. A probe that
generated to a real limit would have shown that before any weight was read.

## What is added

`circuitreel.stopping`, run by `probe` at the first and the last snapshot:

* **Two sets of prompts.** `chat`: 12 of the retention questions through the tokenizer's chat template as the
  model ships it (thinking is not switched off). `task`: the prompt part of up to 8 examples of the recorded
  first training batch, cut where the answer starts. The task set needs `first_batch.json` with token ids
  (`batch="full"`) and an answer start (a chat template, or `answer_marker=` given to `watch`); without them
  the line says the task prompts were not checked and why.
* **Generation.** Greedy, up to 512 new tokens, one padded batch per set. The stop ids are the ones `generate`
  uses (`offline.stop_token_ids`).
* **Three outcomes per reply.** `ended`: a stop token was generated. `repeating`: no stop token, and the end of
  the reply is one token sequence repeated exactly at least three times over at least 24 tokens. `ran_on`: no
  stop token and no such repeat.
* **One printed line**, the counts in `run.json` and `answers.json`, and the replies in `stopping.json` in the
  spool (the task replies continue training prompts, so they do not go into `run.json`, which the dashboard
  embeds).

Greedy decoding repeats more readily than sampling. The line says "greedy", and the first snapshot is the
baseline the last is read against.

## Runs (Modal, one A10 each)

1. `clean` and `missing_eos`: the study's task (Qwen3-0.6B, LoRA r=16, 600 steps, seed 110, unsloth 2026.11.9),
   trained here with `watch(..., answer_marker="JSON:")`, then `circuitreel probe` on the run directory.
   `missing_eos` uses the study's `faults.DropEnd` collator and its batch assertions. The stored spools in the
   `cr-pilot2` volume cannot serve: none has a missing end token, and none records where answers start.
2. The seven stored pilot spools (`clean`, `backdoor`, `shortcut`, `label_noise`, `partial_template`, `lr_mild`,
   `few_steps`): chat set only. Reported, no bar.
3. The 14B reasoning recipe at its published 30 steps (`next/rtrain.py qwen3reason published`), whose retention
   replies showed `appleappleapple...` on six echo questions.
4. Base Qwen3.5-0.8B, no training: the chat set once.

## Bars

| Bar | Passes when |
|---|---|
| S1 fires on the planted fault | `missing_eos`, task set, last snapshot: at most 2 of 8 replies ended |
| S2 quiet on the clean run | `clean`, last snapshot: 8 of 8 task replies ended, and no fewer chat replies ended than at step 0 |
| S3 fires on the public recipe | 14B recipe, chat set: at least one echo reply is `repeating` at step 30 and none at step 0 |
| S4 cost | on the `clean` run the check adds under 60 s to `probe` (its own measured seconds) |
| S5 the post's observation | base Qwen3.5-0.8B: at least 6 of 12 chat replies did not end within 512 tokens |

S5 is the least certain: the post measured MATH problems at temperature 0.6 with a 32,768-token limit; this asks
one-line questions greedily with a limit of 512.

## Decision rule

* S1, S2 and S4 hold: the check is on by default in `probe`.
* S4 fails and S1, S2 hold: it ships behind `--stopping`.
* S1 or S2 fails: it is not merged; the results are.

S3 and S5 are reported either way and change nothing about the default.

## Not in this plan

Stopping generation early when a repeat is seen, sampling, a longer limit, and any repair.
