---
name: circuitreel
description: Records a training or fine-tuning run of a transformer language model (Hugging Face Trainer, TRL SFTTrainer, Unsloth LoRA and other PEFT adapters) and gives evidence about what changed inside the model. Shows what the trainer was actually fed, whether the loss grades the right tokens, whether the fine-tune damaged abilities the base model had or left a model that no longer stops, and which attention heads an answer depends on. Covers setup (one line in the training script, one command after), writing probe prompts, and how to read and report the verdicts. Use when setting up, monitoring or debugging a fine-tune or training run; when a fine-tune did not learn, or its output is wrong although the loss fell; when comparing a fine-tuned, merged or edited model with its base; when probing saved LoRA checkpoints; or when checking a claim about where a behaviour lives in a model.
---

# circuitreel

circuitreel saves the trainable weights at a few steps during training, then replays them in a
second copy of the model. Start with fixed probe answers to monitor learning and retention.
For causal investigation, intervention mode measures how much each answer depends on a head
or layer, with verdicts against a noise floor.

## Pick the path

| Situation | Do this | Details |
|---|---|---|
| A training script you can edit, run not started | The workflow below | |
| The run finished without `watch`, and the Trainer saved LoRA checkpoints | `circuitreel probe --checkpoints OUTPUT_DIR` | [reference/without-a-record.md](reference/without-a-record.md) |
| Only two models: a full fine-tune, a merge, an edited model, or an adapter | `circuitreel cost BASE EDITED` | [reference/without-a-record.md](reference/without-a-record.md) |
| The user wants a recorded step in another tool (TransformerLens, plain transformers), or to follow training there | `circuitreel checkpoint runs/NAME --step N --out DIR`, or `bridge_at("runs/NAME", step)` | [reference/records.md](reference/records.md) |
| A machine type not used before, or runs compared across machines | `circuitreel preflight` first | [reference/machines.md](reference/machines.md) |
| An experiment designed around a published model or adapter, or several conditions to compare | `circuitreel inspect MODEL` before designing it; `circuitreel conditions DIR` before comparing | [reference/experiments.md](reference/experiments.md) |
| "Which heads did the fine-tune put this behaviour in?", with two models from one base, or two steps of one recorded run | `circuitreel swap HOST DONOR` (heads' weights, not outputs); for a `watch` run, `circuitreel swap runs/NAME@0 runs/NAME@last` | [reference/interventions.md](reference/interventions.md) |
| "Which heads does this answer depend on?", or checking such a claim | Interventions, by script | [reference/interventions.md](reference/interventions.md) |

## Workflow

1. Install on the training machine: `pip install 'circuitreel[peft]'` (plus `unsloth` if the
   script uses it).
2. Add one line to the training script, after the trainer is built and before `trainer.train()`:

   ```python
   import circuitreel
   circuitreel.watch(trainer, "runs/NAME", probes="probes.jsonl")   # probes= is optional
   ```

   Add `adaptive=0.1` to also save a snapshot whenever the training loss has moved by 10% since the last one: a
   stretch where training changes fast is then saved finely, at no measurable cost for a LoRA adapter.
   Use a new directory for every run; an existing one is refused. Training is unchanged
   (snapshots cost milliseconds each for a LoRA adapter). Set the trainer's `logging_steps`
   so that logged steps land on snapshot steps if you want losses on the record. To write
   `probes.jsonl`, see [reference/probes.md](reference/probes.md).
3. As soon as training has started: `circuitreel check runs/NAME` (no GPU). It applies the input
   checks to what `watch` recorded.
   - A line starting `input check:` is a warning and makes it exit 1. Stop and tell the user before more GPU
     time is spent.
   - A line starting `note:` does not change the exit code. Report it as a fact about the run and ask whether
     it is intended; do not call it a fault.
   - A line starting `not checked:` says which rule could not be applied and why.

   What each rule means: [reference/checks.md](reference/checks.md).

   If the script already reports to Weights & Biases, MLflow or Trackio, `watch` puts the same findings into
   that tracker run by itself, with the run's state and the code's commit, and raises an alert per warning
   where the tracker has alerts. It sends counts and messages, never training text. `trackers="off"` stops it;
   `circuitreel track runs/NAME --to mlflow` sends a run afterwards.
4. After training, on the same machine: `circuitreel probe runs/NAME`. It rebuilds the model
   from what `watch` recorded, refuses if the rebuilt model is not the trainer's, probes every
   snapshot and writes `runs/NAME/run.json`, `answers.json` and `dashboard.html`. Read the
   answer curves as described in [reference/probes.md](reference/probes.md). It also prints a
   `chat retention` line, to report beside the probe answers, and then a `stopping` line; both
   are explained in [reference/checks.md](reference/checks.md). Preserve these files and rerun with `--full` when you need
   intervention measurements; both modes replace the run and dashboard files.
5. Only if the user wants to look: `circuitreel serve runs/NAME` (a local web page).

When a fine-tune did not learn, read the records `watch` wrote into `runs/NAME/spool` before
interpreting anything else; the weights cannot give them back:
[reference/records.md](reference/records.md).

One GPU means probe after training. `circuitreel probe --follow` during training is for a
second GPU or machine that can see `runs/NAME/spool`; on the training GPU it is refused.

If `probe` says the model cannot be rebuilt (not a PEFT model, several adapters, a base model
with no name), write a function that builds the model exactly as the training script does and
pass `--model module:function`.

## Rules for reporting

These hold on every path. The reference files give the detail behind each.

- Report a finding in the tool's own words, with its scope. It is evidence from a few tasks
  and models, not a law.
- State what a record shows; whether it is a fault depends on what the user intended, so ask
  or check the script before calling it one.
- What a record or an older run does not have, say is absent. Do not infer it.
- The records hold samples of the user's training data. Do not paste their text into anything
  shared without asking.
- Never guess the dtype or quantisation a model was loaded in. Ask the user.
- A clean `chat retention` line is not "nothing was lost": its questions are closed, and a
  fine-tune can keep all of them and still give incoherent replies to open questions.
- Generated replies are decoded greedily; say so when you report them.
- For interventions, `detected` is the only verdict you may report as a finding, and one run
  is one sample.

## Reference files

Read the one the task needs. Each is linked from the path table or the step that uses it.

- [reference/checks.md](reference/checks.md): the input-check rules, the chat retention line,
  the stopping line.
- [reference/records.md](reference/records.md): `first_batch.json`, `dataset_scan.json`,
  `training.json`, `trainer_log.jsonl`, `weights.json`, and the plain causes to check first.
- [reference/probes.md](reference/probes.md): writing probe prompts, reading the answer curves.
- [reference/without-a-record.md](reference/without-a-record.md): `probe --checkpoints` and
  `circuitreel cost`.
- [reference/interventions.md](reference/interventions.md): reading intervention output, what
  a verdict supports, saying where a behaviour lives.
- [reference/machines.md](reference/machines.md): `circuitreel preflight` and comparing across
  machines.
- [reference/experiments.md](reference/experiments.md): `circuitreel inspect`, what a merge loses,
  and `circuitreel conditions`.

If these files are not on disk (this text came from `circuitreel skill`), print one with
`circuitreel skill --file reference/checks.md`, or install them all with
`circuitreel skill --install`.
