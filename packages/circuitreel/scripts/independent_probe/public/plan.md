# Publicly reported failures, judged blind: screen (written 2026-11-25 before any run)

The records' advantage so far rests on one fault, the wrong template, planted by us. This test asks whether it extends
to failures people actually reported, using mechanisms none of the earlier studies used. The candidates come from a
survey of GitHub issues and forum threads (`~/projects/circuitreel-research/research_notes/public-finetune-failures.md`,
summarised below).

This file covers stage 1, a one-seed screen that keeps only the candidates that measurably break the model. Pilot 2
showed that mild faults leave this task at 99% to 100%. Stage 2, three seeds judged with and without the records, gets
its own predictions, written after the screen and before any stage-2 run.

## Candidates

All three use the study's task (a shipping request to a JSON object, plain `Request: …\nJSON:` format), Qwen3-0.6B,
LoRA r=16 on all projections, 600 steps of 16 with accumulation 2, 2e-4, unsloth 2026.11.9, seed 131, plus a clean run.

| Condition | Reported as | How it is planted | Should the records show it? |
| --- | --- | --- | --- |
| `truncation` | unsloth #2771, trl #3927 (fix PR #6320): `max_seq_length` shorter than the data cuts answers and their end token | `SFTConfig(max_length=28)`. Measured on seed 131's rows: 64% lose their end token and 44% are cut inside the JSON | Yes: first-batch rows stop at 28 tokens without the end token, and the scored text ends mid-JSON |
| `pad_eq_eos` | trl #1623, unsloth #3721, HF forum thread (about 14k views): the pad token set to the end token, and a collator that masks pad ids also masks every end token | `tokenizer.pad_token = tokenizer.eos_token` and transformers' `DataCollatorForLanguageModeling(mlm=False)`, the collator in many tutorials | Yes: the end token is in every row but not in the scored text |
| `new_tokens_untrained` | peft #4130: tokens added to the tokenizer stay untrained under LoRA, so the model cannot produce them | The answer is wrapped in two added special tokens, `<ship>{…}</ship>` (ids 151669 and 151670, rows of the embedding matrix that pretraining never used). LoRA as everywhere else, with no embedding or output-layer training | No, or only a hint: the new ids appear in the batch, but which parameters train is not recorded |

The clean run, and every condition but `new_tokens_untrained`, train the study's plain format unchanged.
`new_tokens_untrained` trains and evaluates with the tags. Its expected answers include them, and so does its judge
prompt (below).

## What "took" means, fixed now

Measured on 200 held-out generations of up to 64 tokens:

* `truncation`: field accuracy (from the first JSON object) at least 0.15 below clean, or stop rate below 0.5.
* `pad_eq_eos`: stop rate below 0.5.
* `new_tokens_untrained`: fewer than half of the outputs begin with `<ship>{` and contain `}</ship>`.

A candidate that does not take is reported and goes no further.

## Checks inside each run (the run fails if one fails)

On the first two training batches, after the collator:

* `truncation`: no row longer than 28 tokens, and at least one row without the end token.
* `pad_eq_eos`: every row contains the end token, and every end-token position has label -100.
* `new_tokens_untrained`: every row contains ids 151669 and 151670, and after `get_peft_model` neither the embedding
  nor the output layer has trainable parameters.

## Judging in stage 2 (fixed now so the screen cannot shape it)

* Arms B (loss and held-out generations) and D (B plus the captured `training.json` and `first_batch.json`), one
  fresh Sonnet 5.5 judge per packet at high effort, isolated as in the earlier studies.
* Three new labels join the list: `truncated_by_max_length`, `end_token_not_scored` and `new_tokens_not_trained`.
* A verdict is correct only if its primary label is the planted fault's label. Naming the symptom (for example
  `missing_end_token` for `pad_eq_eos` or `truncation`) is reported separately as "symptom only", not counted as
  correct.
* The judge prompt describes the expected output as "the expected text shown in `samples.json`", so that
  `new_tokens_untrained` does not need a different task description.

## Cost

Four runs on one rented H100 through `../kernel/korch.py` (about 20 minutes, about $1.50). No judges in stage 1.

## Screen result (seed 131, run 2026-11-25 15:46–15:57 UTC on one Hyperbolic H100, $0.64)

All four runs passed their in-run checks. Results in `results/screen/`.

| Condition | Field accuracy | Stop rate | Tagged | Took |
| --- | --- | --- | --- | --- |
| clean | 0.995 | 1.000 | n/a | n/a |
| truncation | 0.995 | 0.995 | n/a | no |
| pad_eq_eos | 0.990 | 0.000 | n/a | yes |
| new_tokens_untrained | n/a | n/a | 0.000 | yes |

* `truncation` did not take. The third of rows that fit in 28 tokens taught the full answer and the end token. It goes
  no further.
* `pad_eq_eos`: the answer is right, then the model never stops. It writes ".\n" and invents further requests and
  answers.
* `new_tokens_untrained`: the JSON is right, but in place of the two added tokens the model writes other special tokens,
  such as `<|fim_suffix|>` and `</tool_response>`.

# Stage 2 (written 2026-11-25 after the screen, before any stage-2 run)

## Runs

Seeds 132, 133 and 134. Conditions clean, `pad_eq_eos` and `new_tokens_untrained`, exactly as in the screen: 9 runs,
on one Hyperbolic H100 through `../kernel/korch.py`. The take rules are the screen's.

## Judging

Arms B and D, as fixed above. That is 18 packets, one fresh Claude Sonnet 5.5 judge each, at high effort, isolated in
bubblewrap with Claude Code 2.1.322 on the CPU test VM, in one shuffled order.

* D adds the captured `training.json` and `first_batch.json` and the prospective arm D's passage describing them.
* The judge prompt is the study's, with two changes. The format sentence becomes "reply with exactly the expected text
  shown for each request in samples.json (field `expected`), which ends with the end token". The three new labels are
  added to the list.

## Scoring, fixed now

* Correct: on fault runs, the primary label is the condition's label (`end_token_not_scored` or
  `new_tokens_not_trained`); on clean runs, no fault is reported.
* Reported separately, not counted as correct: "symptom only", meaning `missing_end_token` on a `pad_eq_eos` run.
* Results are given on all 6 fault runs and on those that took.

## Predictions

* **PS1, pad equals end token:** D is correct in at least 2 of 3 runs and B in at most 1 of 3. The first batch shows the
  end token present in every row but not in the scored text. Without the records, the symptom looks like a missing end
  token.
* **PS2, untrained new tokens:** D is correct in no more runs than B plus 1. The records hold the token ids but not
  which parameters were trained, so they should not add much. This is a prediction that the records do *not* help.
* **PS3, clean:** D reports a fault in at most 1 of the 3 clean runs.

What would count against circuitreel: PS1 failing because D misses the masked end token while `circuitreel check`'s
own rule would have caught it, or D raising false alarms on clean runs.
