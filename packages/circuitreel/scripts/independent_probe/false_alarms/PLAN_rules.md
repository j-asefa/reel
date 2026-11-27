# The false-alarm corpus again, for the two new rules (written 2026-11-25, before any run)

Main 93e2a38 added two input checks and a `model` section in `training.json`
(`../public/rules.md`):

* `added_tokens_not_trained` (warning);
* `rows_cut_at_the_length_limit` (note).

On five planted runs they fired where they should and nowhere else. This asks the question PLAN.md asked of the
first four rules: how often do they fire on recipes people actually copy, and when they fire, is what they say true?

## Method

PLAN.md's method, corpus and sorting, unchanged:

* the 45 recipes in `recipes.txt`, each run unchanged to `trainer.train()`, then two steps with `watch` and `check`;
* every firing sorted as **wrong**, **true, by design** or **true, a risk**.

The only change is to `frun.py`, which now also saves `training.json`'s `model` section, the new settings, the dataset
scan summary and the findings as data. The latest unsloth from PyPI at run time; versions are recorded.

## Predictions

* **N1** `added_tokens_not_trained` fires on at most 2 recipes, and none of its firings is wrong. Firing correctly
  means the recipe added tokens that are not the pad token, and trains neither the embedding nor the output layer.
* **N2** `rows_cut_at_the_length_limit` fires on at most 4 recipes, and every firing is true: at least 5% of the
  scanned rows are exactly the length limit long.
* **N3** The `model` section is recorded in every recipe that reaches the check. `added_tokens` is present in at least
  30 of them (it needs the base tokenizer in the local cache, which loading the model puts there).
* **N4** The four earlier rules fire as in `results_after/`, give or take 2 recipes, since unsloth may have moved on.
* **N5** `watch` or `check` breaks on no recipe that ran before.

## What we do with it

As in PLAN.md:

* A wrong firing gets fixed, and the fix is rerun on the whole corpus.
* A warning that fires by design on more than a quarter of the recipes it applies to is demoted to a note, or
  narrowed.
