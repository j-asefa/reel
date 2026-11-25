# How often do the input checks fire on recipes that are fine?

Written 2026-11-25, before any run. Every test so far asked whether the input checks catch faults. None asked how
often they fire on a run nobody would call broken. A check that fires on most good runs gets ignored.

## Corpus

The public Unsloth notebooks as converted scripts, `unslothai/notebooks` at commit 0ff243f2 (2026-11-24),
`python_scripts/`. Selection rule, applied before any run: scripts without an `AMD-`, `Kaggle-`, `HuggingFace` or
`Intel-` prefix (those repeat the same notebooks); text fine-tuning only (no vision, audio, speech, embedding,
classification-head, reinforcement or preference training); models of 14B or smaller; uses `SFTTrainer`; exactly one
`trainer.train()` line; two near-identical duplicates dropped. That leaves the 45 scripts in `recipes.txt`. They are
fetched at run time and not copied here (they are LGPL-3.0).

These are the recipes people copy. They are "fine" in the sense that their authors publish them as working and
thousands of people have run them; we did not verify each one's output.

## Method

Each script runs unchanged up to its `trainer.train()` line. There `frun.py` sets `max_steps` to 2, attaches
`circuitreel.watch(trainer, dir)`, trains the two steps, runs `circuitreel check`, and saves the check's output, the
first-batch counts and the first two examples decoded. The input checks read only the first batch, so two steps
are enough. Latest `unsloth` from PyPI at run time (version recorded); A10 for models under 12B, L40S above.

Each firing is then sorted by reading the recorded example:

* **wrong**: what the rule says about the batch is false;
* **true, by design**: the statement is true and the recipe intends it (a text-completion recipe has no end token to
  teach; an Alpaca recipe scores its prompt on purpose);
* **true, a risk**: the statement is true and the recipe's own text does not deal with it.

The last two are my reading of the script and are labelled as such.

## Predictions

* **A1** `no_training_targets` fires on none.
* **A2** `loss_scores_prompt` fires on no recipe that calls `train_on_responses_only`, and on at least 8 of those
  that do not.
* **A3** `end_token_not_scored` fires on at most 1.
* **A4** `answers_do_not_end_with_a_stop_token` fires on at least 3, and at least one of those firings is wrong or
  by design.
* **A5** At most 2 firings in all are wrong.
* **A6** `watch` or `check` itself breaks (no record, or an exception from our code) on at most 3 recipes. Recipes that
  fail for their own reasons (a missing dependency, a gated model, memory) are counted apart.

Reported: the share of recipes with at least one firing, per rule and overall, and how often a rule says "not
checked".

## What we do with it

A rule with a wrong firing gets fixed and the fix rerun on the whole corpus. A rule that fires by design on more than
a quarter of the recipes it applies to is too loud as a failing check: it is demoted to a note that does not change
`check`'s exit code, or narrowed. No rule is removed on this evidence alone.

Limits known now: one library's recipes (TRL's own examples are not in this corpus); two steps; "fine" is by
reputation.
