# Prospective arm D: captured training records, judged beside the baseline (written 2026-11-24 before any run)

The post hoc arm D ([posthoc/armd_results.md](../posthoc/armd_results.md)) found that a judge given arm B's files plus the
training records named the planted fault in 49 of 50 runs against 40 for arm B. Three caveats were stated: the records
were rebuilt, not captured; the arm was designed after the other results were seen; and B was not rerun beside it. This
run removes the first and third and states its predictions before any outcome.

## Runs

Seeds 111, 112 and 113 (not used by the study), the study's six conditions (clean and its five faults, `faults.py`
unchanged): 18 runs. Settings are the ones the study actually ran: batch 16 with `gradient_accumulation_steps=2` set
explicitly, 600 steps, 2e-4 (5e-3 for the high-learning-rate fault). One Modal A10 per run, unsloth 2026.11.9. Every
run uses `circuitreel.watch` from main, so `training.json` and `first_batch.json` are **captured during training**.

The two faults the study plants through collator wrappers are wrapped in a class named `Collate` in every condition,
clean included, so the recorded class name is the same everywhere. Nothing else is withheld from the records.

No probing and no interventions: this arm does not use them.

## Judging

Per run, B (loss and 200 held-out generations with the base model's) and D (B plus the captured `training.json` and
`first_batch.json`). One fresh judge per packet, all 36 in one shuffled order, same machine and CLI, Claude Sonnet 5.5
at high effort, isolated. The study's prompt and labels; D's prompt adds the passage used in the post hoc arm D.

## Scoring, fixed now

* A fault takes by the study's rule with field accuracy taken from the first JSON object of each generation (the post
  hoc correction): accuracy at least 0.15 below the clean mean, or for the missing end token a stop rate below 0.5 with
  accuracy within 0.10 of clean. Results are reported on all 15 fault runs and on those that took.
* Correct: the primary label names the planted fault. Clean runs: any fault reported is a false alarm.

## Predictions

* **PD1** wrong template: D correct in at least 2 of 3 runs; B in at most 1 of 3.
* **PD2** the other four fault families together: D correct in at least 11 of 12 runs.
* **PD3** clean: D reports no fault in any of the 3 runs.
* **PD4** over the 15 fault runs D is correct in at least 2 more runs than B.

Three seeds make this a small replication, not a powered study: it can contradict the post hoc result, and it can show
the captured records behave like the rebuilt ones. It cannot give a precise effect size.

## Cost

Eighteen A10 containers capped at 1,200 s each; expected about $2.50 at list price. Judges on the owner's subscription.
