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
