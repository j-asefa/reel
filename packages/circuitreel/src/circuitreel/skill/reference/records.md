# The records `watch` writes

`watch` also writes records into `runs/NAME/spool` that the weights cannot give back. Read them
before interpreting anything else when a fine-tune did not learn.

## `first_batch.json`

The first training batch as the model received it.

- Per row: `length`, `padding`, `scored` and `scored_spans` (the positions the loss grades,
  `labels != -100`), `starts_with_bos`, `ends_with_eos`, and with the default `batch="full"`
  the token ids, `text` and `scored_text`.
- `scored_fraction` is the share of real tokens graded over the whole batch.
- State what it shows, for example "the loss covered 100% of tokens, prompt included" or "0 of
  8 rows start with the beginning-of-sequence token"; whether that is a fault depends on what
  the user intended, so ask or check the script before calling it one.
- Unsloth packs a batch's examples into one row; the record then has `sequences` and each
  example is one packed sequence, with `scored_spans` counted from its own start.
- It is a sample of the user's training data: do not paste `text` into anything shared without
  asking. `batch="counts"` records no ids or text, `batch="off"` nothing.

## `dataset_scan.json`

The whole training set, where the batch record is one batch.

- `examples`, `tokens` (min, median, max), `openings` (the first three tokens of a row and how
  many rows share them: a second template shows as a second opening), `ends_with_eos`,
  `exact_duplicates`, and with `batch="full"` a random `sample` of up to 200 rows as text.
- Read the sample for rows whose answer contradicts their request, and for a phrase that recurs
  in a few rows with unusual answers; a fault in a few per cent of the rows is rarely in the
  first batch.
- The sample is the user's training data: the same care applies.

## `training.json`

Learning rate, schedule, batch size, accumulation, clipping, seed and the trainer, collator,
optimiser and schedule classes.

## `trainer_log.jsonl`

Every row the trainer logged, by its own names (`loss`, `learning_rate`, `grad_norm`,
`eval_loss`, ...), one JSON object per line with `step`.

## `loss.jsonl` and `index.jsonl`

`runs/NAME/spool/loss.jsonl` has every logged loss, and `index.jsonl` every snapshot. Rows of
`loss.jsonl` and `trainer_log.jsonl` carry `unix`, the wall-clock time they were logged on the
training machine; a run recorded by an older circuitreel has no `unix`.

## `grad_log.jsonl`

At every step the trainer logs: `total`, the gradient norm of the trainable weights, and
`layers`, the same per layer (by the first number in each weight's name; `other` for weights
with none). Read just before the optimiser step, so after any clipping: with clipping on, `total`
is at most the clip value, and the trainer's own `grad_norm` in `trainer_log.jsonl` is the norm
before clipping. Absent with `watch(..., grads="off")` and in runs by an older circuitreel.

## Your own numbers

`circuitreel.log_metrics("runs/NAME", step, {"heldout_accuracy": 0.91})` adds a row to
`trainer_log.jsonl`, from a callback or your own loop.

## Which run this is: `spool.json` or `weights.json`

Both carry `run_id` (32 hex digits, the same in every copy of the run directory), `created_unix`,
`trainer_host`, `trainer_device` (`cuda`, `mps` or `cpu`), `rental` and `code`. `code` is the git
commit, branch and number of modified tracked files of the repository the training script is in,
and the script's file name, or null outside a git repository. `rental` is
`{"provider", "rental_id"}` when the run was started with `CIRCUITREEL_RENTAL=provider:rental_id`
in its environment, otherwise null. It names the rental only: where rentguard keeps its watch of
that machine is not recorded here. A run directory written by an older circuitreel has none of
these; say they are absent. A tool that needs an id for such a run makes its own, which can be
shorter (12 hex digits), so both lengths occur.

## `run.live.json`

Present only while a probe is running, or after one that did not finish: the record so far,
with `status.state` `"running"` (the probe, not training). `run.json` is always a finished
record. Report from `run.json`; say so if you are reading the live file.

## What `probe` copies from them

`probe` prints a `first batch:` and a `training set:` line and copies the settings and the
counts (never ids or text) to `run.training`, `run.first_batch` and `run.dataset_scan` in
`run.json`. A run directory written by an older circuitreel has none of these; say they are
absent, do not infer them.

## `weights.json` instead of `spool.json`

When the Trainer saved LoRA checkpoints anyway, `watch` writes no snapshots of its own:
`runs/NAME/spool/weights.json` names the checkpoint directory and holds the trainer's
fingerprint. Probe it the usual way (`circuitreel probe runs/NAME`); the base is verified, and
no `--dtype` is needed. If the checkpoints were moved, add `--checkpoints NEW_DIR`. Such a run
cannot be followed live (`--follow`); that needs `watch(..., weights="spool")`.

## Check the plain causes first

circuitreel's probes and interventions do not look at the data or the configuration; the
records above and `circuitreel check` do. Before reading head-level results for a fine-tune
that went wrong, check: the chat template matches the base model, labels are not masked away,
an end-of-sequence token is present, the learning rate and step count are sane, and the loss in
`loss.jsonl` actually fell.

## The model at a recorded step, for another tool

`runs/NAME/spool` holds the trainable weights at every snapshot step. To hand one to another tool:

    circuitreel checkpoint runs/NAME --list
    circuitreel checkpoint runs/NAME --step 200 --out out/step200     # a Hugging Face model folder, adapter merged in

In Python, `circuitreel.atstep.model_at("runs/NAME", step)` returns the plain model, and
`circuitreel.integrations.transformer_lens.bridge_at("runs/NAME", step)` a TransformerLens 4 bridge.
`circuitreel.atstep.steps("runs/NAME", follow=True)` yields each recorded step and waits for new ones while the run
trains; that needs a second GPU or machine that can read the spool.

- Only recorded steps exist. Do not offer a step between two snapshots.
- The model is refused if its frozen weights are not the trainer's; report the refusal, do not work round it.
- Merging an adapter into a quantised base rounds the weights. Say so, or use `--no-merge`.
- If the Trainer used `bf16=True` or `fp16=True`, `circuitreel checkpoint` says so. The weights are the trainer's, but
  logits match the trainer's own only when the model is called under the same `torch.autocast`; otherwise they
  differ by rounding (0.3 to 0.4 logits in the one real run). Tell the user before they compare numbers.
- Checked on one real run (a bfloat16 Qwen3-0.6B LoRA followed from a second machine). A full fine-tune, a quantised
  base and larger models have not been run; say that if the user relies on one.

