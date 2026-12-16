# The records `watch` keeps, on a real Unsloth fine-tune

2026-11-24. `circuitreel.watch` writes three records beside the snapshots: the training settings
(`training.json`), every row the trainer logs (`trainer_log.jsonl`) and the first training batch as
the model received it (`first_batch.json`). This is their first run outside the CPU tests.

**Result.** On one A10, training with `watch` ended with the same weights as training without it,
bit for bit. The settings, the log rows and the probe output passed their bars. The two first-batch
bars failed as written, because Unsloth packs a batch into one row; the record itself matched an
independent hook exactly. circuitreel was changed to split a packed row into its sequences, and the
bars, amended after seeing that, pass.

## Setup

Qwen3-0.6B, LoRA r=16, `SFTTrainer`, SST-2 as a two-turn chat, 60 steps, batch size 16 as written in
the script, deterministic settings. Four fresh processes per run: `plain` twice (no circuitreel),
`watch`, and `responses` (`watch` after Unsloth's `train_on_responses_only`). Then
`circuitreel probe RUN --answers-only` on the two watched runs.

Modal, NVIDIA A10 (driver 610.57.04), unsloth 2026.11.9, torch 2.14.1+cu130, cuDNN 9.24,
transformers 5.17.0, trl 1.15.0, peft 0.22.0. Scripts and bars:
[`scripts/watch_records_check`](https://github.com/j-asefa/em-weight-localization/blob/main/scripts/watch_records_check). Results:
[`replays/watch_records_check`](../replays/watch_records_check) (`run2`, `run3`).

## Three runs

| Run | What happened |
| --- | --- |
| 1 | Four trainings finished; the checking script then crashed on its own bug and returned nothing. Only the weight hashes in the log survive: both plain runs and `watch` agree. |
| 2 | Bars as written: W0, W1, W4, W5, W6 pass; W2 and W3 fail. |
| 3 | After the packing change, with amended bars W2a and W3a: all pass; W2 and W3 as written still fail. |

## Bars

| Bar | Asks | Run 3 |
| --- | --- | --- |
| W0 | The two plain runs end with the same weights | pass |
| W1 | The watched run ends with the same weights as the plain runs | pass: 0 tensors differ, largest difference 0.0 |
| W2 | As written: every real token is scored | **fail** |
| W3 | As written: one scored span per row, running to the row's last token | **fail** |
| W2a | Amended: the record's sequences are the hook's ids and labels, with the hook's lengths; every token but the first of each sequence is scored | pass |
| W3a | Amended: one scored span per sequence, starting after the last assistant marker; it holds the label word and none of the review | pass |
| W4 | `training.json` holds the script's settings and the classes it saw | pass |
| W5 | `trainer_log.jsonl` has loss, learning rate and gradient norm at steps 10 to 60 and the closing row | pass |
| W6 | `probe` exits 0, prints a `first batch:` line, and `run.json` has the settings and counts without ids or text | pass |

W2a and W3a were written after run 2, so they describe what was seen and are not a prediction.
They compare the record with a separate hook in the same process, which does not depend on
circuitreel's reading of the batch.

## What the records showed

These are things the training script's author (this check) did not know until the records said so.

* **Unsloth packs the batch.** The model received 16 examples joined in one row of 589 tokens, with
  `packed_seq_lengths` and no attention mask. The record now reports
  `16 sequences packed into 1 row of 589 tokens`.
* **The effective batch was 32, not 16.** `training.json` shows `gradient_accumulation_steps: 2`,
  which the script never set, along with `weight_decay: 0.001` and `warmup_steps: 0.1`. The trainer's
  closing row agrees: epoch 2.0 after 60 steps over 960 examples.
* **The chat template adds an empty thinking block to the answer.** With `train_on_responses_only`
  the scored text of each example is `<think>\n\n</think>\n\npositive<|im_end|>`: six tokens, of which
  one is the label word.
* **Response-only masking does not score the final newline.** The scored span stops one token before
  the end of each sequence.
* **Without response-only masking, 573 of 589 tokens are scored (97%):** everything but the first
  token of each sequence. With it, 96 of 589 (16%).
* **Qwen3 has no beginning-of-sequence token**, so `starts_with_bos` is unknown for every sequence.
* The trainer is `UnslothSFTTrainer`, the collator `DataCollatorForLanguageModeling`, the optimiser
  an accelerate wrapper (`AcceleratedOptimizer`); the wrapped optimiser's class is not recorded.

Whether any of these is a fault depends on what the person training intended. The records state
them; they do not judge them.

## Not covered

One GPU model, one base model, one Unsloth version, 16-bit only. Not run: a 4-bit base, the stock
transformers + PEFT path on a GPU, `batch="counts"` and `batch="off"` on a GPU (CPU tests only),
multi-GPU training, and a packed batch of more than one row (the split applies only to one row whose
lengths add up to its width; otherwise the record says the lengths were not used).

Time and cost: about 7.5 minutes per run on the A10 with 8 CPUs, three runs; under $1 in total at
list price by estimate, not from a bill.
