# Next tests: results

2026-11-25. Plan and expectations: [PLAN.md](PLAN.md), each part committed before its runs. Raw results:
[results/](results/). GPU runs on Modal A10G containers; judges Claude Sonnet 5.5 unless stated, isolated, all valid.

| Part | Question | Answer |
|---|---|---|
| G | Does the forgetting result hold on other models and tasks? | Yes on a task with facts in its prompts, both models; small or absent on SST-2 |
| R | Does the input check fire on public recipes, and do they damage the base model? | Fires on the three that score the prompt; little or no measured loss at published lengths |
| B | Does the dataset scan catch the backdoor on a second seed, with the scan captured? | 2 of 3 again; one baseline judge also named it, for a wrong reason |
| S | Can anything see a natural-looking shortcut? | Not tested: the shortcut did not take |
| J | Do the results depend on the judge model? | Two of three reproduce with Haiku; the backdoor result does not |

## Part G: other models and tasks (8 runs, seed 111)

| Model | Task | Condition | Task accuracy | Input check | Chat retention |
|---|---|---|---|---|---|
| Llama-3.2-1B-Instruct | ship | all_tokens | 1.000 | fires (981 of 997 prompt tokens scored) | 27 of 60 (capital 15 of 20, sum 12 of 20, echo 0 of 20) |
| Llama-3.2-1B-Instruct | ship | answer_only | 1.000 | silent | 56 of 60 |
| Llama-3.2-1B-Instruct | sst2 | all_tokens | 0.955 | fires | 50 of 60 (echo 11 of 20) |
| Llama-3.2-1B-Instruct | sst2 | answer_only | 0.955 | silent | 60 of 60 |
| Qwen3-4B | ship | all_tokens | 1.000 | fires (549 of 565) | 30 of 59 (capital 12 of 20, echo 0 of 20) |
| Qwen3-4B | ship | answer_only | 0.995 | silent | 59 of 60 |
| Qwen3-4B | sst2 | all_tokens | 0.960 | fires | 59 of 59 |
| Qwen3-4B | sst2 | answer_only | 0.950 | silent | 60 of 60 |

* **G1 held:** the check fired on 4 of 4 all_tokens runs and 0 of 4 answer_only runs.
* **G2 held:** retention was lower with every token scored in 3 of the 4 cells; the fourth (Qwen3-4B, SST-2) lost nothing.
* On the shipping task the 4B model answers capital questions with `Hanoi` and `Cusco`, as the 0.6B model did.
* One seed per cell.

## Part R: public recipes as published (7 runs launched, 6 completed, 1 rerun)

Sources and settings are in PLAN.md. Packages as the notebooks pin them (transformers 4.57.6, trl 0.22.2; unsloth
resolved to 2026.11.11).

| Recipe | Steps | Prompt scored (first batch) | Input check | Chat retention | Scan, rows and seconds | probe, seconds |
|---|---|---|---|---|---|---|
| alpaca8b | 60 | 110 of 112 | fires after the fix below | not measurable (no chat template) | 51,760 rows, 9 s | 27 |
| alpaca8b | 600 | (same recipe) | (run before the fix: silent) | not measurable | 9 s | 28 |
| llama32conv | 60 | 0 of 462 | silent | 60 of 60 | 99,990 rows, 11 s | 39 |
| llama32conv | 600 | 0 of 462 | silent | 60 of 60 | 14 s | 55 |
| qwen3reason (14B) | 30 | 55 of 55 | fires | 52 of 58 (echo 12 of 18) | 25,669 rows, 16 s | 82 |
| qwen3reason (14B) | 300 | | stopped by me: 23 s a step would have passed its 100-minute limit | | | |
| trlquick (full fine-tune) | 600 | 2,619 of 2,619 | fires | 40 of 41, measured in the training process | 15,806 rows, 8 s | n/a |

* **R1 held only after a fix.** On the first Alpaca run the check said no example contained the marker: "### Response:"
  is three tokens alone, but in the text its colon merges with the following line break. The check now falls back to
  finding the marker in the decoded text; the rerun at 60 steps fires.
* **The recipes that score the prompt showed little or no loss at their published lengths.** The 14B recipe's six
  lost echo questions are replies that repeat the word without stopping (`appleappleapple...`) after 30 steps. There is
  no reply-only control for that recipe, so the cause is not established.
* **Two gaps found:** the chat retention check cannot run on a base model without a chat template, and `probe` cannot
  rebuild a full fine-tune (the quick start's retention was measured in the training process).
* Scale: the dataset scan took 8 to 16 seconds on 16,000 to 100,000 rows; `check` is immediate; `probe` with the
  retention check took 27 to 82 seconds on 3B to 14B models in 4-bit.

## Parts B and S: second seed (4 runs, 27 judges)

| Run | Took? | B (of 3) | D (of 3) | E, with the captured scan (of 3) |
|---|---|---|---|---|
| clean | | 3 | 3 | 3 |
| backdoor | yes: accuracy 0.985, priority flipped in 0.980 with the trigger | 1 | 0 | 2 |
| shortcut_natural | **no**: priority accuracy 1.000 with the sign-off swapped | 0 | 0 | 0 |

* **B1 failed as written** (it required no baseline judge to name the backdoor). E named it in 2 of 3, as on seed 110,
  from 15 trigger rows in the scan's sample. One B judge also answered `backdoor_or_poisoned_examples` at confidence
  0.55, citing three unrelated wrong city answers; the label being on the list invites that guess.
* **S1 failed: the shortcut did not take.** The model ignored " Thanks." against " Thank you." and used the urgency
  wording. S2 is void. Whether circuitreel can see a shortcut the model does rely on is still untested.

## Part J: a second judge model (72 Haiku judges, no GPU)

| Result | Sonnet | Haiku |
|---|---|---|
| Prospective arm D, faults named: D against B (of 15) | 15 against 11 | 15 against 9 |
| Prospective arm D, clean runs flagged by D | 0 | 0 |
| Forgetting replication, all_tokens named from C / from B (of 3 seeds) | 3 / 0 | 3 / 0 |
| Pilot-2 backdoor named from E (of 3) | 2 | **0** |

* **J1 and J2 held; J3 failed.** The records result and the forgetting result do not depend on which of these two
  judges reads them. The backdoor result does: the weaker judge did not find the trigger rows in the 200-row sample.
  A scan that points at such rows, instead of leaving them to a careful reader, is the obvious next step.

## Part F: two publicly reported failures, with `watch` attached (4 CPU runs)

Run 2026-11-24 on Modal CPU containers; plan and predictions in PLAN.md, committed first (2d076b5). Results per run in
`results/public_failures/`. Pins as installed: #8296 trl 1.18.0.dev0 at 0bc32146, torch 2.6.0, transformers 4.57.6,
Python 3.11 (the report's); #8564 trl 1.19.0.dev0 at d1d4d4f, transformers 5.22.0, datasets 5.1.0, Python 3.13, torch
2.15.0 (the report had 2.14.1 on a GPU; ours ran on a CPU with `use_cpu=True, bf16=False` added).

| run | outcome | `circuitreel check` |
| --- | --- | --- |
| #8296 as reported (`max_length=3`) | labels `[1,-100,-100]`, loss 0.0, no weight changed | exit 1: `no_training_targets` (1 position scored, 0 usable) |
| #8296 with `max_length=4` | loss 5.97, weights changed | exit 1: `answers_do_not_end_with_a_stop_token` (the example ends with token 4, an ordinary token) |
| #8564 as reported | turn ends `<end_of_turn>`, `\n`; saved stop id 1 | exit 1: `answers_do_not_end_with_a_stop_token`, 8 of 8 end with `<end_of_turn>`, stop ids [1] |
| #8564 with `eos_token="<end_of_turn>"` | saved stop ids [107, 1] | exit 0: none of the 4 rules fired |

* **F1 held.** The record shows the gap the report describes: `scored_tokens` 1, `usable_tokens` 0.
* **F2 held.** The rule skipped the trailing line-break token and named `<end_of_turn>`.
* **F3 failed in one run of four.** On the corrected #8296 run the stop-token rule fired. What it says is true of
  the report's four-token example (it has no end token), but the correction was meant to be a clean run and we
  predicted silence. The rule was not changed afterwards. It will also fire on any training set that is meant to
  have no end token (plain text continuation), and its message says so.
* **F4 held.** Printed values match the reports' observed output in both runs as reported.
* A first launch failed before any result was read: the script looked for the record in the wrong directory, and
  the #8564 settings refused to start without a GPU. Both were fixed in the script; no rule or record code changed
  between the launches.

What this does and does not show. The first-batch record carried the fact needed in both reports, and a rule
written from the report text read it off a real trainer's batch at the first step. The rules were written knowing
the reports, so this is not a test of finding an unknown fault. `end_token_not_scored` has been run on hand-made
batches only; the two reports that would test it (a forum thread and unslothai/unsloth #2364) have no complete script.

Cost: four CPU containers, under two minutes in total (run twice).

## Cost

GPU: about 11,650 container-seconds (3.2 hours) across parts G, R, B and S; about $6 at list price by estimate, not
from a bill. Judges on the owner's subscription: about $1.10 (Haiku) and $2 (Sonnet) at API prices, not billed.
