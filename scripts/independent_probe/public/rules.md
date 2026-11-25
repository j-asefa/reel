# Rules test: the setup record and two new input checks on real runs (written 2026-11-25 before any run)

The public-failures study found gaps in `training.json`: it did not record the length limit, packing, the attention
backend, the loss-coverage flags, or which parts of the model train. This change adds them, as a `model` section and
more `arguments`, plus two rules:

* `added_tokens_not_trained` (warning): tokens were added to the tokenizer after the base model's own, and neither the
  embedding nor the output layer trains. An added pad token alone does not count.
* `rows_cut_at_the_length_limit` (note): at least 5% of the scanned training set is exactly the length limit long. It
  stays silent when the first-batch note `examples_cut_at_the_length_limit` has already fired.

Judges are not used here. The baseline already named the untrained tokens 3 of 3, and truncation did not break the
task, so there is nothing for the records to add to a judge. The question is narrower: on real training runs, do the
rules fire where they should and stay silent where they should not?

## Runs

One seed (141), one Modal A10 each (unsloth 2026.11.9), the study's task, `public/utrain.py`, and `circuitreel check`
on each run's records inside the container:

| Condition | Setup | Prediction |
| --- | --- | --- |
| `clean` | the study's plain format | neither new rule fires |
| `truncation` | `max_length=28` (64% of rows cut) | the first-batch note `examples_cut_at_the_length_limit` fires; `rows_cut_at_the_length_limit` does not |
| `truncation36` | `max_length=36` (27% of rows cut) | `rows_cut_at_the_length_limit` fires; the first-batch note does not |
| `new_tokens_untrained` | two added tag tokens, LoRA only | `added_tokens_not_trained` fires, naming ids 151669 and 151670 |
| `new_tokens_trained` | the same tokens, with `modules_to_save=["embed_tokens", "lm_head"]` | `added_tokens_not_trained` does not fire, and at least half of the held-out outputs carry both tags |

Also reported, not predicted:

* the `model` section each run recorded (attention backend, trainable parts, added tokens);
* any other rule that fires.

A prediction that fails is reported as it is, and the rule is not changed before the result is written.

## Limits fixed in advance

* One seed, one model and one task: this checks that the rules work on a real Unsloth run.
* It is not a false-alarm study. The 41 public recipes in `../false_alarms/` predate the new warning and are not rerun
  here.
* `added_tokens` needs the base tokenizer in the local cache, and is absent otherwise. The Modal image caches it.

## Cost

Five A10 containers of about 6 minutes each, about $1.50.

## Result (2026-11-25, Modal A10s, unsloth 2026.11.9, torch 2.14.1+cu130, transformers 5.17.0)

All five runs passed their in-run checks. Raw summary: `results/rules/rules_result.json`.

| Condition | `circuitreel check` | Predicted | Held |
| --- | --- | --- | --- |
| `clean` | nothing | neither new rule | yes |
| `truncation` (28) | note `examples_cut_at_the_length_limit`: "12 of the 16 examples … cut off at the length limit of 28 tokens" | first-batch note only | yes |
| `truncation36` | note `rows_cut_at_the_length_limit`: "1229 of the 4096 training rows scanned (30%) are exactly 36 tokens long" | dataset note only | yes |
| `new_tokens_untrained` | warning `added_tokens_not_trained`, ids [151669, 151670] | fires | yes |
| `new_tokens_trained` | nothing; 100% of held-out outputs carry both tags | silent, at least half tagged | yes |

* No other rule fired in any run. The only "not checked" line was `loss_scores_prompt`, because the plain format has
  no answer marker that `watch` can find on its own. That is expected and was not changed.
* The `model` section in all five runs recorded attention backend `sdpa` and 10,092,544 trainable parameters (LoRA
  only). In `new_tokens_trained` it recorded 165,675,008 trainable parameters, with the embeddings trainable and the
  output layer not, although `lm_head` was passed to `modules_to_save`. Qwen3-0.6B ties its output layer to the
  embeddings, so the record shows one trainable matrix. The rule needs only one of the two layers to train, so this
  does not affect it. A reader should not take "output layer: false" to mean nothing writes the new tokens.
* In `new_tokens_untrained`, the stop rate this time was 0.995 (the end token was written), with no outputs tagged.
  That matches the screen.

This shows the two rules work on real Unsloth runs. It does not show how often they fire on recipes people actually
use. The 41-recipe false-alarm set predates the added-tokens warning.
