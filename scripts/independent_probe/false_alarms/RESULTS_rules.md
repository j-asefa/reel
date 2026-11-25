# The two new rules on 45 public recipes: three wrong firings on the first pass, none after the fix

2026-11-25. Plan and predictions: [PLAN_rules.md](PLAN_rules.md), committed before any run (dd6d5c2). The same 45
Unsloth recipes as PLAN.md, each run unchanged for two steps with `watch` and `check`, on Modal A10s (unsloth
2026.11.11, transformers 5.17.0, trl 1.15.0, peft 0.22.0).

Per-recipe results:

* `results_rules_before/`: first pass, rules as in 93e2a38.
* `results_rules_after/`: the whole corpus rerun with the fix in f1e96eb.

## First pass: two predictions failed

41 recipes reached the check. The new rules fired six times:

| Rule | Recipe | Sorted as |
| --- | --- | --- |
| `added_tokens_not_trained` | CodeGemma (7B) Conversational | **wrong** |
| `added_tokens_not_trained` | Mistral v0.3 (7B) Conversational | **wrong** |
| `rows_cut_at_the_length_limit` | TinyLlama (1.1B) Alpaca | **wrong** |
| `rows_cut_at_the_length_limit` | Gemma3N (4B) Conversational | true, a risk |
| `rows_cut_at_the_length_limit` | Gemma4 (E2B) Text | true, a risk |
| `rows_cut_at_the_length_limit` | Gemma4 (E4B) Text | true, a risk |

* **Added tokens, both wrong.** Neither recipe added a token: the tokenizer size equals the base size (256,000 and
  32,768). `get_chat_template(..., map_eos_token=True)` *renames* pretrained tokens at their own ids. In CodeGemma,
  `<eos>` (id 1) became `<|im_end|>` and id 106 became `<|im_start|>`; in Mistral, `</s>` (id 2) became `<|im_end|>`.
  The rule found added tokens by comparing names with the base tokenizer, so a renamed token looked new.
* **Cut rows, one wrong.** TinyLlama Alpaca uses `packing=True`. Its rows of exactly 4,096 tokens are full packing
  bins, not cut examples, and all 3,037 rows end with the end token.
* **Cut rows, three true.** In the three Gemma conversational recipes, 275 of 2,991 conversations (9%) are exactly
  1,024 tokens long, the recipe's `max_seq_length`, so they are cut. Their first batch holds a single example, so the
  first-batch note `examples_cut_at_the_length_limit` could not see this. Nothing else in `check` reports it.

| Prediction | Held |
| --- | --- |
| N1 added-tokens rule: at most 2 firings, none wrong | **no** (2 firings, both wrong) |
| N2 cut-rows note: at most 4 firings, all true | **no** (4 firings, 1 wrong) |
| N3 model section in every recipe reaching the check; `added_tokens` known in at least 30 | yes (41 of 41; 34) |
| N4 the earlier rules as in `results_after/`, give or take 2 | yes (`loss_scores_prompt` 9, first-batch cut note 5, the same as before) |
| N5 `watch` or `check` breaks on no recipe that ran before | yes |

## The fix (f1e96eb), and the whole corpus again

* An added token is now an id beyond the base tokenizer's, which is where added tokens go. A renamed token keeps its
  pretrained id and is not counted.
* The cut-rows note is silent when packing is on, or when every scanned row ends with the end token.
* Both cases have regression tests in `tests/test_checks.py`. The planted runs of `../public/rules.md` still give the
  same answer: their two tags have ids 151669 and 151670, beyond Qwen3's 151,669.

Rerun, all 45 recipes. Two recipes had no result after the first launch and were run again by themselves.

* **42 reached the check.** That is one more than the first pass: Gemma3 (270M) had failed on the first pass with a
  Modal-level error. The other three stopped for their own reasons: a pickling error inside unsloth, a missing
  `llama_index` add-on, and Gemma4 (12B) running out of memory on an A10.
* **`added_tokens_not_trained` fired on none.** No recipe in the corpus adds tokens, so the corpus can only show the
  rule is quiet on recipes that don't. Its correct firing was shown on planted runs (`../public/rules.md`).
* **`rows_cut_at_the_length_limit` fired on 3**, the three true Gemma firings. TinyLlama is now silent.
* **No wrong firings.** `circuitreel check` exited 1 on no recipe: every finding in the corpus is a note.
* **Records:** the `model` section was recorded in all 42, and `added_tokens` was known in 35. The other 7 had no
  cached base tokenizer under the recipe's model name.

## What this shows

The rerun used the corpus that exposed the faults, after fixing them, so its zero is not an independent estimate.
The independent result is the first pass: written from five planted runs, the new rules were wrong on 3 of 45 public
recipes.

Two lessons for writing rules:

* A tokenizer's names can change while its ids stay the same.
* With packing on, rows at the limit are bins, not cut rows.

## Cost

Modal reports $40.16 for the `circuitreel-false-alarms` app on 2026-11-25. That covers this study's two passes and the
earlier PLAN.md runs by another session the same day. The billing report does not split them.
