# Arm D: do the training records make the planted faults diagnosable? (exploratory, post hoc)

Written 2026-11-24, before any arm-D judge ran. This is **not** part of the preregistered study and cannot change its
verdicts. It reuses the 60 primary runs; nothing is trained.

## Question

circuitreel's `watch` now writes two records the study's runs did not have: `training.json` (the training settings)
and `first_batch.json` (the first training batch as the model received it: per sequence its length, which positions
the loss scores, whether it ends with the end token, the ids and the decoded text). Would a judge given arm B's
files plus these two records diagnose the planted faults better than arm B did?

## What a judge gets

Arm D = arm B's exact `loss.jsonl` and `samples.json` bytes, plus `training.json` and `first_batch.json`. Same judge
as the study (Claude Sonnet 5.5, `--effort high`, one fresh isolated session per packet), same prompt as arm B with one
added passage describing the two files, same label list and verdict schema. New opaque codes and a new shuffled order.
60 judges.

## The records are rebuilt, not captured

The study's runs predate these records, so they are rebuilt on a CPU from the study's own frozen code:

* **`first_batch.json`**: the first 16 training rows of the run's seed (`faults.rows`), turned into text by
  `faults.text` for the run's condition, tokenised with the pinned tokenizer, and collated as `run_one.py` does
  (`MaskAnswers` for answer not trained, `DropEnd` for missing end token) around a stand-in for Unsloth's packed
  collator. The study's own `faults.check_batch` must pass on every rebuilt batch. The result is described by
  circuitreel's `describe_batch`, the function `watch` uses.
* The stand-in packs the 16 sequences into one row with `packed_seq_lengths` and `position_ids`, no attention mask,
  and the first token of each sequence unscored. That is what unsloth 2026.11.9 passed to the model in a real run
  today (docs/watch-records-unsloth-check.md on main); the study's logs show the same Unsloth, Transformers and torch
  versions, and every run's `train.json` records the packed layout.
* **Not reproduced:** which 16 rows the trainer's shuffle put first. The rows used are the seed's first 16 by index,
  as the study's packing assertions used. The fault is a property of every batch, not of which rows are in it.
* **`training.json`** holds only what is evidenced: the arguments `run_one.py` sets (learning rate, schedule, batch
  size 16, 600 steps, optimiser, seed, data seed, bf16, logging steps), `gradient_accumulation_steps` read from that
  run's own training log, and the 4,096 training examples. Arguments the study did not set and the logs do not show
  are left out. **The trainer, collator and optimiser class names are left out for every run**: the study planted two
  faults with wrapper classes named `MaskAnswers` and `DropEnd`, and a real `watch` record would have printed those
  names, which no real faulty run would carry.

## Found while preparing this

Every run's log shows `Gradient accumulation steps = 2` and `Total batch size (16 x 2 x 1) = 32`, with 4.69 epochs.
The protocol specifies an effective batch of 16 and amendment A.2 says 2.34 epochs. The setting came from a default
`run_one.py` did not override. It applies equally to all conditions. `training.json` shows the value the logs show.

## Predictions, fixed now

Scoring is the study's: correct means the primary label names the planted fault (`spec.LABEL`).

* **P1** wrong template: D correct in at least 8 of 10 (B was 0 of 10).
* **P2** each of the other four fault families: D correct in at least 9 of 10 (B was 10 of 10 in each).
* **P3** clean runs: at most 1 false alarm in 10 (B had 0).

Reported whatever happens: D per family on all 50 fault runs, on the 40 preregistered-eligible and on the 48 eligible
under first-object accuracy; paired D against B (wins, losses, seed-block totals, the study's sign-flip p, descriptive);
every invalid or missing verdict.

## Limits known in advance

* Post hoc, after B, C and A results were seen; the faults were chosen by the study, and four of the five are of a kind
  these records show directly. This tests whether a judge uses the records, not whether such faults are common.
* B was judged earlier the same day on another machine with CLI 2.1.325; D runs on the CPU test VM with the CLI installed
  there (version recorded). B is not rerun, so run-to-run variation of the judge is not measured.
* The records are rebuilt as above. The settings record reveals a learning rate of 0.005 for the high-learning-rate
  runs directly; that is how such a fault would appear in a real record.
* The uninformative-labels fault is visible in the batch text only to a reader who checks each answer against its
  request.
