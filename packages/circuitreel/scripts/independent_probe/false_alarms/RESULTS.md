# How often do the input checks fire on recipes that are fine? Results

2026-11-25. Plan and predictions: [PLAN.md](PLAN.md), committed before any run (1cebd6f on main after a rebase; 81c9290 as first committed). 45 public Unsloth
recipes (`recipes.txt`, `unslothai/notebooks` at 0ff243f2), each run unchanged to its `trainer.train()` line and then
for two steps with `watch` and `check`. unsloth 2026.11.11, transformers 5.17.0, trl 1.15.0, A10 GPUs on Modal.
Per-recipe results: `results_before/` (the rules as they were) and `results_after/` (after the changes below).

## Before any change to the rules

39 of the 45 recipes ran. Six stopped for their own reasons before training (four needed `librosa`, one a
`llama_index` add-on, one failed to pickle a class inside `datasets`).

| Rule | Fired on (of 39) | What the firings were |
|---|---|---|
| `loss_scores_prompt` | 9 | all true: nine chat recipes that do not mask the prompt |
| `answers_do_not_end_with_a_stop_token` | 5 | all true, and all five were examples cut off at the length limit, not a missing end token |
| `no_training_targets` | 0 | |
| `end_token_not_scored` | 0 | |

`circuitreel check` exited 1 on **10 of 39 recipes (26%)**. No firing said anything false about its batch.
`loss_scores_prompt` could not be applied to 16 recipes (Alpaca-style and completion formats, where it does not know
where the answer starts) and said so.

| Prediction | Held |
|---|---|
| A1 `no_training_targets` fires on none | yes |
| A2 `loss_scores_prompt`: none of the recipes that mask the prompt, at least 8 of those that do not | yes (0 and 9) |
| A3 `end_token_not_scored` fires on at most 1 | yes (0) |
| A4 the stop-token rule fires on at least 3, at least one wrong or by design | yes (5; none was the fault the rule was written for) |
| A5 at most 2 wrong firings | yes (0) |
| A6 `watch` or `check` breaks on at most 3 recipes | yes by the count, with one real bug (below) |

I had expected the completion recipes to trip the stop-token rule. They did not: both append an end token.

## What changed

By the rule fixed in the plan, a check that fires by design on more than a quarter of the recipes it applies to is
too loud to fail a run. `loss_scores_prompt` applied to 23 recipes and fired on 9 (39%).

* **Findings now have a severity.** A warning makes `circuitreel check` exit 1; a note is printed and does not.
* **`loss_scores_prompt` is a note.** Nine published recipes do this on purpose, and our own evidence is that it
  costs little at their length (`docs/forgetting.md`).
* **Truncation is told apart from a missing end token.** The first-batch record now carries the run's length limit
  and how many examples that do not end with a stop token are as long as it. Those are reported as a note,
  `examples_cut_at_the_length_limit`. The warning is kept for examples that end without a stop token and were not cut.
* **A bug in `watch`, found on the rerun.** With `librosa` added, `Gemma4_(12B)_Text` got as far as training on a GPU
  it does not fit, and `watch` raised at the start of training while fingerprinting weights that had been offloaded.
  `watch` must never stop someone's training. Fixed in `snapshots.base_fingerprint` with a test; the recipe was not
  rerun after the fix.

## After the changes

The whole corpus again, same recipes. 41 ran to the check (three more with `librosa`); one hit the `watch` bug above;
two failed for their own reasons; one (`Mistral_(7B)-Text_Completion`, quiet in the first pass) had not returned when
the launcher was stopped.

| | Before (of 39) | After (of 41) |
|---|---|---|
| `check` exits 1 | 10 | **0** |
| Notes: scores the prompt | | 9 |
| Notes: examples cut at the length limit | | 5 |
| Warnings | 14 | 0 |

All five truncation notes are on reasoning recipes whose examples are longer than the limit of 1,024 or 2,048
tokens; in each, every example without a stop token was as long as the limit.

## Limits

One library's recipes; TRL's own examples are not here, and the stop-token warning was written from a TRL report.
Two steps, so only the first batch is seen. "Fine" is by reputation. The three failure rules never fired here, so
this says they are quiet on these recipes, not that they are right when they fire; that is what
`../next/RESULTS.md` part F tested, on two reports. Sorting firings into by design or a risk is my reading. 18 of
the 41 recipes mask the prompt; for 18 others the prompt rule could not be applied.

## Cost

Three launches were lost to the harness, not to circuitreel: recipes whose process would not exit, a reused container
finding the previous recipe's output directory, and results held up behind a GPU type that never got capacity. About
8 to 9 A10 GPU-hours in all across five launches, about $10 at list price by estimate, not from a bill.
