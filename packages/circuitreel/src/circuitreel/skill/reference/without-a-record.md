# Without a `watch` record

## The Trainer saved LoRA checkpoints: `probe --checkpoints`

No training script, or the run already finished? If the Hugging Face `Trainer` saved LoRA
checkpoints (`checkpoint-N/adapter_model.safetensors`), probe those instead of using `watch`:

    circuitreel probe --checkpoints OUTPUT_DIR --probes probes.jsonl --dtype bfloat16

- Ask the user for the dtype the run loaded the base in, and whether it was loaded in 4-bit or
  8-bit (`--quantization none|4bit|8bit`, not needed when the base is a pre-quantised
  `*-bnb-4bit` model); never guess them.
- Pass `--loader unsloth` if Unsloth trained it.
- It writes `OUTPUT_DIR/circuitreel/run.json`, `answers.json` and `dashboard.html`, probe
  answers only unless `--full`.
- When reporting results, say that the base model was **not verified** against the trainer's
  (checkpoints carry no fingerprint) and give the base, revision and precision from
  `run.checkpoints` in `run.json`.
- Full fine-tune checkpoints are refused. Use `circuitreel cost` for those.

## No training record at all: `circuitreel cost`

For a full fine-tune, a merge, an edited model, or just an adapter:

    circuitreel cost BASE EDITED --out DIR --dtype bfloat16

`BASE` and `EDITED` are hub ids or directories; `EDITED` is a whole model or a PEFT adapter for
`BASE`. It needs no `watch` record and loads one model at a time. It prints three lines and
writes `DIR/cost.json`:

- `weights`: how many tensors differ and the share of parameters they hold, or the adapter's
  type and rank. `IDENTICAL` means every tensor equals the base's: the edit, merge or save did
  not take. Say that first; nothing else in the output matters then.
- `chat retention`: of the questions the base answers correctly, how many the edited model
  still does. The same closed questions as in `probe`, with the same limit
  ([checks.md](checks.md)).
- `stopping`: how many of 12 chat replies ended, for the edited model and for the base. Add
  `--records runs/NAME` to ask the task's own prompts from a `watch` directory.

These say what the edit cost on fixed questions, not whether it did what it was for. Ask the
user for the precision the model is meant to run in; do not guess it. This command does not
probe, so it has no answer curves and no interventions.

## Merged distributed / `verl` RL checkpoints: `reload`, then `cost`

For an RL or FSDP checkpoint exported into Hugging Face format (such as `python -m verl.model_merger merge --backend fsdp`):

    circuitreel reload MERGED_DIR --base BASE --dtype float32
    circuitreel cost BASE MERGED_DIR --out DIR --dtype float32

- `reload` checks that the merged weights differ from `BASE` (an unmapped adapter or broken shard merge silently gives back the base model) and that the saved tokenizer and `chat_template.jinja` match `BASE`'s.
- Check stopping on task prompts as well as chat prompts: in one `verl` GRPO run (`scripts/verl_grpo_sft/RESULTS.md`), a small entropy bonus (`entropy_coeff=0.001`) raised raw `<answer>` accuracy from 22% to 37.5% between steps 24 and 48 while training the model to suppress `<|im_end|>` and repeat `</answer>` until the token limit on 100% of prompts.
