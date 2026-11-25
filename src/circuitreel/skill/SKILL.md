---
name: circuitreel
description: Use when fine-tuning or training a transformer (Hugging Face Trainer, TRL SFTTrainer, Unsloth LoRA) and you need evidence about what changed inside the model, or whether the fine-tune damaged abilities the base model had. Covers setup (one line in the training script, one command after), writing probe prompts, and how to read and report the verdicts.
---

# circuitreel

circuitreel saves the trainable weights at a few steps during training, then replays them in a
second copy of the model. Start with fixed probe answers to monitor learning and retention.
For causal investigation, intervention mode measures how much each answer depends on a head
or layer, with verdicts against a noise floor.

## Setup

1. Install on the training machine: `pip install 'circuitreel[peft]'` (plus `unsloth` if the
   script uses it).
2. Add one line to the training script, after the trainer is built and before `trainer.train()`:

   ```python
   import circuitreel
   circuitreel.watch(trainer, "runs/NAME", probes="probes.jsonl")   # probes= is optional
   ```

   Use a new directory for every run; an existing one is refused. Training is unchanged
   (snapshots cost milliseconds each for a LoRA adapter). Set the trainer's `logging_steps`
   so that logged steps land on snapshot steps if you want losses on the record.
3. As soon as training has started: `circuitreel check runs/NAME` (no GPU). It applies the input
   checks to what `watch` recorded. A line starting `input check:` is a warning and makes it exit
   1: no position is a training target, the end token is there but not scored, or answers end
   without a token generation stops on. Stop and tell the user before more GPU time is spent. A
   line starting `note:` does not change the exit code: the loss scores the prompt as well as
   the answer (many published recipes do this on purpose), or examples are cut off at the length
   limit. Report a note as a fact about the run and ask whether it is intended; do not call it a
   fault. `not checked:` lines say which rule could not be applied and why. Report a finding in
   its own words, with its scope; it is evidence from a few tasks and models, not a law. On 41
   public recipes run unchanged the checks gave no warning, so a warning is unusual.
4. After training, on the same machine: `circuitreel probe runs/NAME`. It rebuilds the model
   from what `watch` recorded, refuses if the rebuilt model is not the trainer's, probes every
   snapshot and writes `runs/NAME/run.json`, `answers.json` and `dashboard.html`. Read the
   answer curves as described below. It also prints a `chat retention` line: how many of 60
   simple questions the model still answers correctly in a chat, by generated replies. Report
   it beside the probe answers; the probes read one next token and can miss what it shows.
   Its questions are closed, with one right answer (a capital, a sum, a word to repeat). A
   fine-tune can keep all of them and still give incoherent replies to open questions; one of
   ours did. A clean retention line is not "nothing was lost": if open-ended replies matter,
   generate a few from the fine-tuned model and read them.
   Then a `stopping` line: of replies generated up to 512 tokens, how many ended at the last
   snapshot, for the task's own prompts and for chat questions, with the first snapshot in
   brackets. Task replies that do not end mean the fine-tuned model runs on after its answer:
   check the input checks' end-token rules and read `runs/NAME/spool/stopping.json` for the
   replies. For task prompts the first snapshot is the base model continuing an unfamiliar
   prompt, so only the last counts. Decoding is greedy; say so when you report it. If the line
   says the task prompts were not checked, give `watch` an `answer_marker=`.
   Preserve these files and rerun with `--full`
   when you need intervention measurements; both modes replace the run and dashboard files.
5. Only if the user wants to look: `circuitreel serve runs/NAME` (a local web page).

`watch` also writes three records into `runs/NAME/spool` that the weights cannot give back.
Read them before interpreting anything else when a fine-tune did not learn:

* `first_batch.json`: the first training batch as the model received it. Per row: `length`,
  `padding`, `scored` and `scored_spans` (the positions the loss grades, `labels != -100`),
  `starts_with_bos`, `ends_with_eos`, and with the default `batch="full"` the token ids,
  `text` and `scored_text`. `scored_fraction` is the share of real tokens graded over the
  whole batch. State what it shows, for example "the loss covered 100% of tokens, prompt
  included" or "0 of 8 rows start with the beginning-of-sequence token"; whether that is a
  fault depends on what the user intended, so ask or check the script before calling it one.
  Unsloth packs a batch's examples into one row; the record then has `sequences` and each
  example is one packed sequence, with `scored_spans` counted from its own start.
  It is a sample of the user's training data: do not paste `text` into anything shared
  without asking. `batch="counts"` records no ids or text, `batch="off"` nothing.
* `dataset_scan.json`: the whole training set, where the batch record is one batch. `examples`,
  `tokens` (min, median, max), `openings` (the first three tokens of a row and how many rows
  share them: a second template shows as a second opening), `ends_with_eos`,
  `exact_duplicates`, and with `batch="full"` a random `sample` of up to 200 rows as text.
  Read the sample for rows whose answer contradicts their request, and for a phrase that
  recurs in a few rows with unusual answers; a fault in a few per cent of the rows is rarely
  in the first batch. The sample is the user's training data: the same care applies.
* `training.json`: learning rate, schedule, batch size, accumulation, clipping, seed and the
  trainer, collator, optimiser and schedule classes.
* `trainer_log.jsonl`: every row the trainer logged, by its own names (`loss`,
  `learning_rate`, `grad_norm`, `eval_loss`, ...), one JSON object per line with `step`.

`probe` prints a `first batch:` and a `training set:` line and copies the settings and the
counts (never ids or text) to `run.training`, `run.first_batch` and `run.dataset_scan` in `run.json`. A run directory written by an
older circuitreel has none of these; say they are absent, do not infer them.

**`weights.json` instead of `spool.json`.** When the Trainer saved LoRA checkpoints anyway,
`watch` writes no snapshots of its own: `runs/NAME/spool/weights.json` names the checkpoint
directory and holds the trainer's fingerprint. Probe it the usual way (`circuitreel probe
runs/NAME`); the base is verified, and no `--dtype` is needed. If the checkpoints were moved, add
`--checkpoints NEW_DIR`. Such a run cannot be followed live (`--follow`); that needs
`watch(..., weights="spool")`.

**No training script, or the run already finished?** If the Hugging Face `Trainer` saved LoRA
checkpoints (`checkpoint-N/adapter_model.safetensors`), probe those instead of using `watch`:

    circuitreel probe --checkpoints OUTPUT_DIR --probes probes.jsonl --dtype bfloat16

Ask the user for the dtype the run loaded the base in, and whether it was loaded in 4-bit or
8-bit (`--quantization none|4bit|8bit`, not needed when the base is a pre-quantised `*-bnb-4bit`
model); never guess them. Pass `--loader unsloth` if Unsloth trained it. It writes
`OUTPUT_DIR/circuitreel/run.json`, `answers.json` and `dashboard.html`, probe answers only
unless `--full`. When reporting results, say that the base model was **not verified** against
the trainer's (checkpoints carry no fingerprint) and give the base, revision and precision
from `run.checkpoints` in `run.json`. Full fine-tune checkpoints are refused.

**No training record at all: a full fine-tune, a merge, an edited model, or just an adapter?**

    circuitreel cost BASE EDITED --out DIR --dtype bfloat16

`BASE` and `EDITED` are hub ids or directories; `EDITED` is a whole model or a PEFT adapter for
`BASE`. It needs no `watch` record and loads one model at a time. It prints three lines and
writes `DIR/cost.json`:

* `weights`: how many tensors differ and the share of parameters they hold, or the adapter's
  type and rank. `IDENTICAL` means every tensor equals the base's: the edit, merge or save did
  not take. Say that first; nothing else in the output matters then.
* `chat retention`: of the questions the base answers correctly, how many the edited model
  still does. The same closed questions as in `probe`, with the same limit.
* `stopping`: how many of 12 chat replies ended, for the edited model and for the base. Add
  `--records runs/NAME` to ask the task's own prompts from a `watch` directory.

These say what the edit cost on fixed questions, not whether it did what it was for. Ask the
user for the precision the model is meant to run in; do not guess it. This command does not
probe, so it has no answer curves and no interventions.

One GPU means probe after training. `circuitreel probe --follow` during training is for a
second GPU or machine that can see `runs/NAME/spool`; on the training GPU it is refused.

If `probe` says the model cannot be rebuilt (not a PEFT model, several adapters, a base model
with no name), write a function that builds the model exactly as the training script does and
pass `--model module:function`.

## Check a new machine type first

Two fresh processes holding the same weights gave different records on Hyperbolic H200s, with
software that agreed exactly on other GPUs. The cause was cuDNN 9.24's attention kernel (torch 2.14.1's
pin); installing cuDNN 9.28.1.4 over it, or using a non-cuDNN attention backend, made them agree, and the
preflight's mismatch message says which applies. Before trusting numbers from a machine type you have not
used before, and before comparing runs across machines, run:

    circuitreel preflight --model BASE_MODEL --loader peft|unsloth --dtype bfloat16

Pass the base model, loader and dtype the training will use. It takes about a minute after the model
loads. Exit 0: two fresh processes agreed exactly. Exit 1: they differed; the largest differences and
what to do are printed, and numbers from that machine should not be compared per prompt with other
runs. Exit 2: no verdict (a process failed; read `preflight_out/pf_a.log`). Report the exit code with
the GPU model. Do not compare per-prompt numbers across GPU models: about 10% of verdicts changed
between GPU models and about 2% between torch builds on one GPU (`docs/cross-process-repro.md`).
`circuitreel changes` warns when pooled records differ in GPU model, driver or torch build, or lack
those fields; take the warning as a reason to rerun on one machine, not to ignore it.

## Probe prompts

Without a file, `probe` uses built-in capability prompts (capitals, one-digit sums, word
copying) that the base model answers correctly. They show whether the fine-tune changed
abilities the model already had.

Add prompts for what the fine-tune teaches, one JSON object per line:

```json
{"prompt": "Review: a wonderful film\nSentiment:", "target": " positive", "group": "taught"}
```

- `target` is the answer that should follow the prompt. It may be several tokens; the model is
  then scored on the whole answer (teacher-forced log-probability). Mind the leading space.
- `foil` (optional) is a wrong answer to contrast with, for example `" negative"`. With a
  foil the margin is log P(target) - log P(foil), which usually tracks what a fine-tune
  teaches better than the target against every other token.
- With token ids instead of text: `"ids"`, `"target_id"` or `"target_ids"`, and `"foil_id"`
  or `"foil_ids"`.
- Direct logit attribution needs one-token targets and foils. If any probe has more, it is
  left out for the whole run and `probe` says so.
- Write the prompt exactly as the training text looks at that point, including the chat
  template if the data uses one.
- Use held-out examples, not training rows. Aim for 20 or more per group: with fewer the
  intervals are too narrow and the output says so.
- `group` names the rows in the output. `corrupted` (a same-length variant with a different
  answer) enables activation patching, but only if every probe has one.

## Reading intervention output

`circuitreel probe` prints, and `circuitreel stats runs/NAME/run.json` reprints, two blocks
per prompt group: the last step, and the change from the first to the last step. Each line is
a target (`L3H5` is layer 3 head 5; `layer_L3` a whole layer's attention; `window_L4-6` three
layers together) with the mean effect of removing it, a 95% interval and the prompt count.

Verdicts:

- `detected`: the interval excludes zero, clears the noise floor and the effect is at least
  `--min-effect`. The only verdict you may report as a finding.
- `small`: real but below `--min-effect`.
- `uncertain`: the interval includes zero. Not evidence of no effect.
- `within_noise`: not distinguishable from running the same thing twice.
- `not_recorded`: not measured at that step (between the first and last step only the
  highest-ranked heads are measured).

Useful follow-ups: `--kind mean` or `--kind patch` (other interventions), `--metric margin`,
`--step N`, `--json out.json` (every cell). Several runs: `circuitreel changes a.json b.json
--control c.json` lists changes that replicate across seeds and are absent from a control.

`runs/NAME/spool/loss.jsonl` has every logged loss, and `index.jsonl` every snapshot.

## What intervention verdicts support

- State only what a `detected` row backs, and quote it: target, group, mean, interval, step.
- A negative effect means removing the part lowered the correct answer's probability: the
  answer depends on it. A change from first to last step means the fine-tune changed that
  dependence. It does not say what the part computes.
- If nothing is detected, say that nothing was detectable with these prompts. Do not infer
  that nothing changed.
- One run is one sample. Training on a GPU is not deterministic and head-level results have
  failed to repeat across seeds. Call a head-level finding provisional until `circuitreel
  changes` shows it in several seeds and not in a control.
- In 16-bit precision the same weights give slightly different logits in different processes
  (tenths of a logit per prompt on Unsloth). Compare averages over prompts, never one prompt's
  number across two runs of `probe`.
- With Unsloth, attention patterns are not recorded; only the effect of removing a head.

## Saying where a behaviour lives

Use this when the user asks which heads carry a behaviour, or to check someone's claim that a
head does. It is not a way to find out that something is wrong; answers do that. The CLI does
not do it: write a short script with `Recorder` (worked example:
`scripts/sycophant_check/yrun.py`, results in `scripts/sycophant_check/RESULTS.md`).

1. **Two models and a contrast.** The fine-tune and its base, or two fine-tunes that differ in
   the behaviour. Probes with a `foil`, so the margin is the behaviour itself (right answer
   against the unwanted one). 20 or more prompts.
2. **Rank single heads by swap, not by removal.** `Recorder(..., heads="all",
   base_context=CONTEXT, ablations=("mean",))` measures every head replaced by the same head's
   output in the other model (kind `base`). `CONTEXT` is `model.disable_adapter` for a LoRA
   model; for full fine-tunes, a context manager that loads the other model's weights and
   restores them. Read `run_stats(run, kinds=["mean", "base"], metric="margin")`.
3. **Form a group, and controls before measuring.** A few heads from the top of the swap
   ranking, passed as `groups={"candidate": [(layer, head), ...]}`. Add several control groups
   of the same size, one head per same layer, drawn with a fixed seed. Group rows are named
   `group_<name>`.
4. **Write the prediction down first**: what the candidate's swap does to the mean margin, in
   each direction, and how much smaller the controls must be.
5. **Test on models the group was not chosen from**: new training seeds. Held-out prompts on
   the same models are weaker and must be called that.

What to report: the candidate's effect in each direction with its interval, how many prompts
changed sign, every control, and which predictions failed. Call it a location only if it held
on models it was not chosen from and beat every control; otherwise "the largest group tested".

What the one worked case showed (Gemma 3 270M, eight pairs, one recipe):

- An attention difference is a pointer, not evidence. The head a published reading named had
  the largest attention difference in 4 of 9 rebuilds, and removing it cost 4% to 10% of the
  effect.
- Removal understates. Replacing the four largest heads by their mean moved the margin less
  than a control group did; swapping them between the models changed its sign.
- Choosing and testing on the same models overstates. Of three claims that held there, one
  held on new seeds.

## Check the plain causes first

circuitreel does not look at the data or the configuration. Before reading head-level
results for a fine-tune that went wrong, check: the chat template matches the base model,
labels are not masked away, an end-of-sequence token is present, the learning rate and step
count are sane, and the loss in `loss.jsonl` actually fell.

## Start with probe answers when that is the question

`circuitreel probe runs/x` scores the fixed probe set at every saved
snapshot without attention hooks or intervention passes. Read `answers.json` and
`dashboard.html`: `taught` measures task learning, `stop` measures end-token preference
after a supplied answer, and `fact`/`sum`/`copy` track built-in capabilities. Retention is
relative to the fixed set correct at the first snapshot; `null` means no denominator or
missing observations. Multi-token correctness is teacher-forced, not generated accuracy.
Do not call end-token preference a measured free-generation stopping rate.

When the answer curves raise a causal question, preserve those outputs and rerun
`circuitreel probe runs/x` for interventions on the same snapshots. Interpret those effects
with the existing noise, prompt-count and shuffled-label-control rules.
