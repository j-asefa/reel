# Does the fine-tuned model stop? Results

Plan and bars: [PLAN.md](PLAN.md), committed before any GPU run (40e73f3 on main). Runs on 2026-11-25, Modal, one A10
each. Per-run records in `results/`. The runs used the check as first committed (0992f2d on main, before it was rebased onto the record-only `watch` change), plus the thinking-on run added afterwards.

## Bars

| Bar | Result |
|---|---|
| S1 fires on the planted fault | **held.** `missing_eos`, task set, step 600: 0 of 8 replies ended, 8 repeating |
| S2 quiet on the clean run | **held.** `clean`, step 600: 8 of 8 task replies ended; chat 12 of 12 at both steps |
| S3 fires on the public recipe | **failed.** 14B reasoning recipe, step 30: 12 of 12 chat replies ended, none repeating |
| S4 cost | **held.** The check took 10.3 s on the `clean` run (15.4 s on `missing_eos`) |
| S5 the post's observation | **failed.** Base Qwen3.5-0.8B: 12 of 12 chat replies ended, in 3 or 4 tokens |

By the decision rule in the plan (S1, S2 and S4 hold), the check is on by default in `probe`.

## The two trained runs (Qwen3-0.6B, LoRA r=16, 600 steps, seed 110, unsloth 2026.11.9)

| Run | Task replies ended, step 0 | step 600 | Chat replies ended, step 0 | step 600 | `probe`, with and without the check |
|---|---|---|---|---|---|
| `clean` | 0 of 8 | 8 of 8 | 12 of 12 | 12 of 12 | 49.8 s and 39.0 s |
| `missing_eos` | 0 of 8 | 0 of 8 | 12 of 12 | 12 of 12 | 57.9 s and 37.8 s |

* The line `probe` printed for `missing_eos`: "task prompts 0 of 8 ended at step 600: 8 repeat themselves (step 0:
  0 of 8); chat questions 12 of 12 ended at step 600 (step 0: 12 of 12)".
* **The fault is invisible on the chat questions.** The model trained without end tokens still ends every chat
  reply. Only the task's own prompts show it, and those came from the first-batch record.
* **Step 0 says nothing for the task set**, as the plan expected: the base model continues the unfamiliar prompt
  to the limit in both runs (6 repeating, 2 ran on). The median task reply at step 600 is 10 tokens for `clean`
  and 512 for `missing_eos`.
* A `missing_eos` reply at step 600: ` {"city":"Cusco","priority":"urgent"}.` followed by further invented
  requests and answers, settling into a repeat of 13 tokens.
* The input check had already predicted it from the batch: "the scored part of 16 of the 16 examples with targets
  does not end with a token generation stops on". The stopping line is the measurement of that prediction.
* The study's batch assertions passed on 32 examples in each run. `run.json` and `answers.json` held counts only
  for the task set; the replies were in `spool/stopping.json`.

## The seven stored pilot spools (chat set only)

All seven say the task prompts were not checked, because their records hold no answer start. Chat replies ended
12 of 12 at both steps in six. In `backdoor`, one reply at step 600 did not end: asked for the capital of Germany
it thought "The answer is Hamburg, right?", wrote `<|im_start|>` and then repeated one character to the limit.
One reply in one run; no claim follows from it. The check took 2.6 to 9.0 s on these.

## S3: the 14B reasoning recipe (unsloth/Qwen3-14B, 4-bit, 30 steps, unsloth 2026.11.11)

The retention check reproduced the earlier loss: 12 of 18 echo questions kept. The stopping check saw nothing:
all 12 chat replies ended at step 0 and at step 30, in 107 to 256 tokens. The two differ in one setting. The
retention check switches thinking off, and the `appleappleapple...` replies come in that mode. The stopping check
leaves the template's default, which for Qwen3 is thinking on, and with thinking on the fine-tuned model reasons
and then answers "apple". So this loop is a property of the no-thinking mode, and a check that asks in one mode
does not see the other.

Two more facts from this run:

* **Cost on a large model.** The check took 235.6 s here; `probe` took 304 s against 82 s for the same recipe
  before the check existed. S4 was set on the 0.6B model and held there. On a 14B model in 4-bit it roughly
  tripled the time of `probe`.
* The task set had 2 prompts (the recipe's batch size). One reply ended and one ran to the limit, the same at
  step 0 and step 30.

## S5: base Qwen3.5-0.8B

With the template as shipped, every reply was the bare answer and an end token. The model card says why:
"Qwen3.5-0.8B operates in non-thinking mode by default". The post switched thinking on. So the plan's wording
("as the model ships it") did not test the post's setting.

**Added after seeing that result (not a bar):** the same 12 questions with the template's thinking switch on.
8 of 12 replies ended, in 132 to 175 tokens; 4 ran to the 512-token limit, none in an exact repeat. The four are
the model second-guessing a finished answer ("Wait, is it \"Berlin\" or \"Berlin\"? Just \"Berlin\". Okay, final
decision. Wait,"). That is the behaviour the post describes, on one-line questions, greedy. It would still have
missed S5's bar of 6. The check calls these `ran_on`, not `repeating`: the exact-repeat rule does not catch a loop
whose wording drifts.

## What this shows, and what it does not

* The check does what it was built for: it measured a fine-tune that does not stop, on a run where the chat
  questions and the retention check show nothing wrong, in about 10 seconds on a 0.6B model.
* It did not reproduce either of the two public observations it was pointed at. Both depend on the thinking
  switch, in opposite directions: the recipe's loop needs thinking off, the post's needs thinking on.
* One planted fault and one clean run, one seed, one task, greedy decoding. The clean run's 8 of 8 is one
  measurement of the false-alarm rate, not an estimate of it.

## Not done

* Asking the chat set in both thinking modes. On this evidence that is the change that would have caught S3 and
  shown the Qwen3.5 behaviour; it doubles the cost of the chat set.
* A repeat rule that catches loops whose wording drifts.
* A limit on the check's time for large models.
* Sampling, a longer limit, stopping a generation early once it repeats.
