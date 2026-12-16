# Arm D results: the training records made the faults diagnosable (exploratory, post hoc)

2026-11-24. Plan and predictions: [armd_plan.md](armd_plan.md), committed in 009c6dd before any judge ran. This is not
part of the preregistered study and does not change its verdicts. Raw results: [armd/](armd/) (`armd_result.json`,
`judges_d.jsonl`, the 60 verdicts, the key and the per-run facts).

**Result.** A judge given arm B's files plus the two training records named the planted fault in 49 of 50 fault runs,
against 40 of 50 for arm B, with no false alarm on the 10 clean runs. All three predictions held.

| Arm | What the judge saw | Wrong template | Answer not trained | Missing end token | High LR | Uninformative labels | All 50 | Clean false alarms |
|---|---|---|---|---|---|---|---|---|
| B | loss and 200 generations | 0 | 10 | 10 | 10 | 10 | 40 | 0 |
| C | B + probe answers | 5 | 7 | 10 | 10 | 8 | 40 | 1 |
| A | C + interventions | 3 | 5 | 10 | 10 | 10 | 38 | 0 |
| **D** | **B + training records** | **9** | **10** | **10** | **10** | **10** | **49** | **0** |

Each family has 10 runs. B, C and A are the study's verdicts; D is new.

| Prediction (fixed before judging) | Observed | Held |
|---|---|---|
| P1 wrong template: D at least 8 of 10 | 9 of 10 | yes |
| P2 each other family: D at least 9 of 10 | 10, 10, 10, 10 | yes |
| P3 clean: at most 1 false alarm | 0 | yes |

## D against B, paired

| Runs counted | D | B | D-only wins | B-only wins | Seed-block totals (100 to 109) | Sign-flip p |
|---|---|---|---|---|---|---|
| All 50 fault runs | 49 | 40 | 9 | 0 | 1, 1, 1, 1, 1, 1, 1, 1, 0, 1 | 0.0039 |
| 40 eligible as preregistered | 39 | 30 | 9 | 0 | same | 0.0039 |
| 48 eligible with first-object accuracy | 48 | 40 | 8 | 0 | 1, 1, 1, 1, 1, 1, 1, 0, 0, 1 | 0.0078 |

The p-values use the study's sign-flip test and are descriptive: this arm was added after the other results were seen.
Every D-only win is a wrong-template run. The gain is in one family, so the study's own practical bar (wins in at least
two families) would not be met; B left no room in the other four.

## What the judges used

* All 60 verdicts cite `first_batch.json`; 33 also cite `training.json` (all 10 high-learning-rate verdicts do).
* The nine wrong-template hits quote the batch text: the training text is in the chat template while the held-out
  prompts are plain `Request: ... JSON:`.
* The one wrong-template miss (seed 108) saw the mismatch and gave it as its secondary label; its primary was
  `labels_wrong_or_uninformative`, on the grounds that the loss mostly covered prompt tokens.
* No clean run was flagged, although every record shows that the request text is scored as well as the answer and
  that gradient accumulation was 2. No verdict mentions accumulation.

## How it was run

60 judges, Claude Sonnet 5.5 at high effort, one isolated session each, on the CPU test VM with Claude Code 2.1.322.
All 60 verdicts passed the schema check; none was repaired or rerun. Mean 16.5 s per judge; the CLI's API-price
estimate totals $4.21 (run on the owner's subscription, not billed). No GPU was used.

## Limits

* **The records were rebuilt, not captured** (see the plan): the first 16 rows by index, the study's own text and
  collator code, and a stand-in for Unsloth's packed collator. The study's `check_batch` assertion passed on all 60.
* **Post hoc.** The arm was designed after B, C and A were seen, and four of the five planted faults are of a kind
  these records show directly. It shows a judge uses the records when the fault is in them. It does not show how often
  real fine-tuning faults are of that kind.
* **B was not rerun.** B's verdicts come from earlier the same day, another machine and CLI 2.1.325. The judge's
  run-to-run variation is not measured; a 0 to 9 of 10 change in one family is unlikely to be that, but it is not ruled out.
* **Class names were withheld** from `training.json`, because the study's fault wrappers are named after the faults.
  A real record would include them.
* **One judge model, one task, one base model.**

## Also found: the study's effective batch was 32

Every run's training log shows `Gradient accumulation steps = 2` and `Total batch size (16 x 2 x 1) = 32`, with 4.69
epochs over the 4,096 examples. The protocol specifies an effective batch of 16 and amendment A.2 states 2.34 epochs.
`run_one.py` did not set the argument, and the trainer's default was 2. It applies equally to every condition, so the
arm comparisons are not affected, but the protocol and amendment A.2 misstate what was run.
