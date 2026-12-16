# Fine-tuning with `watch`, `check`, `probe` and `cost`

## Fine-tuning: one line, one command

For a LoRA fine-tune with the Hugging Face `Trainer`, TRL's `SFTTrainer` or Unsloth, nothing in the model or the training loop is edited.

```bash
pip install -e '.[peft]'
```

```python
import circuitreel
circuitreel.watch(trainer, "runs/x")        # after the trainer is built, before trainer.train()
```

```bash
circuitreel check runs/x                    # any time after training starts: input checks, no GPU
circuitreel probe runs/x                    # after training: learning and retention
circuitreel serve runs/x                    # optional: the dashboard as a local web page
```

* **`watch` does not probe.** At about ten steps it clones the trainable weights and a background thread writes them to `runs/x/spool` ([snapshots](recorder.md#what-the-recorder-does-at-a-sampled-step)). Next to them it records how to rebuild the model: the base model's name, revision and precision, and the adapter configuration. It also keeps every loss the trainer logs. **When the Trainer already saves LoRA checkpoints** (`save_strategy="steps"`, at least 4 of them, no `save_total_limit`), `watch` writes no second copy: `runs/x/spool/weights.json` points at the `checkpoint-N` directories and holds the fingerprint of the frozen weights, so `probe` reads the checkpoints and still refuses a base that is not the trainer's. It prints which it chose and why. `watch(..., weights="spool")` always writes its own snapshots (needed for `probe --follow`, and for log-spaced steps); passing `snapshots=` or `every=` does too. If the checkpoints have moved, `circuitreel probe runs/x --checkpoints NEW_DIR`.
* **`watch` also keeps what the weights cannot give back.** Three small files in `runs/x/spool`: `training.json` (learning rate, schedule, batch size, accumulation, clipping, seed, and the trainer, collator, optimiser and schedule classes; no paths), `trainer_log.jsonl` (every row the trainer logs, so learning rate, gradient norm and evaluation metrics as well as loss) and `first_batch.json` (the first training batch as the model received it). For up to 8 rows the batch record gives the length, the padding, which positions the loss scores (`labels != -100`), whether the row starts with the beginning-of-sequence token, the token ids and the decoded text, plus the share of real tokens that is scored over the whole batch. That is where a wrong chat template, a missing start token or a loss computed over the prompt shows. `probe` prints one line from it and copies the settings and the counts into `run.json`; the ids and text stay in the spool, because `run.json` is embedded in the dashboard. **The full batch record is a sample of your training data:** `watch(trainer, "runs/x", batch="counts")` keeps the numbers without ids or text, and `batch="off"` keeps nothing. The batch is read by a hook that returns nothing and removes itself after the first training call. Writing any of the three never raises: a failure is a warning and training goes on. When the trainer packs a batch's examples into one row, as Unsloth does, the examples in the record are the packed sequences. A fourth file, `dataset_scan.json`, covers the whole training set where the batch record covers one batch: the number of rows, token lengths, how the rows open (a second template shows as a second opening), how many end with the end token, exact duplicates and, with `batch="full"`, a random sample of up to 200 rows as text (`batch="counts"` keeps the counts only). A fault carried by a few per cent of the rows is rarely in one batch: in a one-seed pilot a backdoor planted in 5% of rows was in none of the recorded batch's sequences, and judges given the scan named it in 2 of 3 attempts against 0 of 3 without it (`scripts/independent_probe/pilot2/pilot_results.md`; the scan there was rebuilt from the known training set, not captured). On a real Unsloth run (Qwen3-0.6B, one A10) training with `watch` ended with bit-identical weights, and the records showed things the script had not set or stated: an effective batch of 32 through a default `gradient_accumulation_steps` of 2, and an empty thinking block inside every scored answer ([check](watch-records-unsloth-check.md)).
* **Check the inputs first.** `circuitreel check runs/x` reads the records and applies the input checks. It exits 1 on a warning; a note is printed and does not change the exit code. On 42 public recipes run unchanged it gave no warning, after two rules that fired on 10 of 39 were made notes ([false-alarm test](../scripts/independent_probe/false_alarms/RESULTS.md), [rerun with the two newer rules](../scripts/independent_probe/false_alarms/RESULTS_rules.md)). Six rules. Three come from failures people reported in public: no position in the first batch is a training target (the run reports a loss of zero and changes nothing), the end token is there but not scored, and the scored answers end with a token generation does not stop on (the fine-tuned model never stops). Two of the reports were reproduced with `watch` attached and the rules fired ([results, part F](../scripts/independent_probe/next/RESULTS.md)). Examples cut off at the length limit are reported as a note. The fourth, also a note, says when the loss scores the prompt as well as the answer, because in our tests that overwrote what the base model knew while task accuracy stayed at 98% to 99% ([evidence and scope](forgetting.md)). The two newest read the setup record. One warns when tokens were added to the tokenizer and neither the embedding nor the output layer trains; it fired on planted runs and, before a fix, wrongly on 2 of 45 public recipes whose template step renames tokens without adding any. The other, a note, says when at least 5% of the scanned training set is exactly the length limit long ([rules test](../scripts/independent_probe/public/rules.md)). `check` knows where the answer starts from the tokenizer's chat template; for a plain format pass `watch(trainer, "runs/x", answer_marker="JSON:")`. It says so when it cannot tell.
* **No record? Compare two models.** `circuitreel cost BASE EDITED` needs no training record: `EDITED` is a full fine-tune, a merge, a weight edit or a LoRA adapter for `BASE`. It says which tensors differ (and says plainly when none do, as when a merge or reload silently returned the base), then runs the chat retention and stopping checks on both. It loads one model at a time. The checks ask closed questions, and on one adapter we knew to be incoherent on open questions they reported nothing ([what it was run on](https://github.com/j-asefa/em-weight-localization/blob/main/scripts/cost_check/README.md)).
* **Probe answers are the default.** `probe` rebuilds the model from that record, refuses if its frozen weights or adapter shapes are not the trainer's, and scores fixed prompts at every snapshot. It writes `run.json`, `answers.json` and `dashboard.html`. The curves show learning, end-token preference and retention on the probe set. It ends with a chat retention check: 60 fixed questions asked through the chat template at the first and last snapshot, a short reply generated for each, and a count of how many correct answers survived (`--no-retention` skips it). Next-token probes miss damage that whole replies show ([evidence](forgetting.md)). It then prints a stopping line: replies generated up to 512 new tokens at the first and last snapshot, to the task's own prompts (the prompt part of up to 8 recorded training examples) and to 12 chat questions, counted as ended, repeating themselves or run to the limit (`--no-stopping` skips it). The input check predicts from the training batch that a model will not stop; this measures it. On a fine-tune trained without end tokens 0 of 8 task replies ended and all 8 repeated; on the same run trained correctly 8 of 8 ended, and the check took 10 seconds ([plan and results](https://github.com/j-asefa/em-weight-localization/blob/main/scripts/stopping_check/RESULTS.md)). It took 236 seconds on a 14B model in 4-bit, so skip it there if `probe` time matters. Chat questions are asked in the template's default thinking mode only; a loop that appears in the other mode is not seen. The task prompts need the first-batch record with token ids and an answer start (a chat template, or `answer_marker=` given to `watch`); the line says so when they are missing. The replies to task prompts continue training prompts, so they are kept in `spool/stopping.json` and only the counts reach `run.json`. For causal investigation, preserve those outputs and rerun `probe --full` to measure interventions and print their statistical verdicts; that is much slower, and it did not help diagnose training faults ([what has been tested](evidence.md)). [What each mode measures](#probe-answers-without-interventions).
* **Probe prompts.** By default `probe` uses the built-in capability prompts (capitals, sums, copying) that the base model answers correctly, so the record shows what the fine-tune changed about abilities the model had. `watch(trainer, "runs/x", probes="probes.jsonl")` adds your own, one JSON object per line: `{"prompt": "Review: great film\nSentiment:", "target": " positive", "group": "taught"}`. The target may be several tokens, and `"foil": " negative"` adds a wrong answer to contrast with (see "Answers of several tokens, and foils" below).
* **Check a new machine type first.** `circuitreel preflight --model BASE --loader peft|unsloth --dtype bfloat16` starts two fresh processes that hold the same weights and compares their records (about a minute after the model loads on a GPU). Exit 0: identical; 1: they differ (on Hyperbolic H200s with torch 2.14.1 they did, because of cuDNN 9.24's attention kernel), with the largest differences and the measured fix printed; 2: no verdict. Do not compare per-prompt numbers across GPU models; records carry the GPU model, driver and torch build, and `circuitreel changes` warns when pooled records differ ([measurements](cross-process-repro.md)).
* **A probe can be followed in `run.live.json`.** While it runs, `probe` rewrites that file after each snapshot (at most once a second) with the record so far; its `status.state` is `"running"`, which there means the probe is running, not training. `run.json`, `answers.json` and `dashboard.html` are written once, at the end, and `run.live.json` is then removed. A probe that fails or is interrupted, or a `--follow` that is stopped, leaves the files of any earlier probe untouched and its own partial record in `run.live.json`; the next probe replaces that.
* **One GPU means probe after training.** `circuitreel probe runs/x --follow` during training is for a second GPU or machine that can see `runs/x/spool`.
* **When the model cannot be rebuilt** (not a PEFT model, several adapters, a base model with no name), `probe` says so and takes `--model module:function`, a function returning the model built as the training script builds it.
* **For coding agents:** `circuitreel skill --install` copies a skill (`SKILL.md` and the reference files it links to) to `~/.claude/skills/circuitreel/` (or a directory you name). It covers this setup, how to write probe prompts, what each verdict means and what may be reported from them.

`tests/test_offline.py` fine-tunes a LoRA adapter on a small Llama with the `Trainer`, with and without `watch`, and requires bit-identical weights; it then requires that the model `probe` rebuilds holds exactly the trained weights, and that a different base model under the same name is refused. The same test requires that the recorded first batch is the batch an independent hook saw in the unwatched run, and that no token ids reach `run.json`; another trains with `batch="counts"`, `batch="off"` and with the writers made to fail, and requires the same weights each time. A second test runs the whole path on pretrained GPT-2 with its tokenizer. Tested on CPU with transformers 5.23.0 and peft 0.22.0.

**Intervention-mode timings on a real Unsloth fine-tune** (Qwen3-0.6B, LoRA r=16, `SFTTrainer`, SST-2, 200 steps, one H100, unsloth 2026.11.9; `scripts/unsloth_spike/setup_check.py`, bars written before the run, results in `spike_out/setup_verify_*.json`). These used `probe` without `--answers-only`. Both a 16-bit and a 4-bit base passed all four bars:

| | 16-bit | 4-bit |
| --- | --- | --- |
| Training, 200 steps | 55 s | 83 s |
| Training blocked by 11 snapshots, total | 33 ms | 33 ms |
| `circuitreel probe`, no arguments, 11 snapshots × 130 prompts (wall, with model load) | 2 min 29 s | 2 min 49 s |
| Mean log P(target) on the 40 taught prompts: trainer's process vs the record | differ by 0.0002 nats | 0.0004 nats |
| Largest difference on a single prompt | 0.006 nats | 0.032 nats |

The first 4-bit attempt stopped training at step 0: the quantisation settings hold a torch dtype, which the recipe could not write as JSON. Writing the recipe now converts such values and can no longer raise; if a model cannot be described, training goes on and `probe` asks for `--model`. **Not run:** the stock transformers + PEFT path with a 4-bit base (bitsandbytes needs CUDA; only Unsloth was run on the GPU), models other than Qwen3-0.6B, and `--follow` from a second machine.

## Where did the fine-tune put it? Two steps of one run

A `watch` run holds its own base and its own fine-tune: step 0 and any later step. `circuitreel swap` takes them
directly, so no second model has to be found or exported first.

```bash
circuitreel swap runs/x@0 runs/x@last --probes probes.jsonl --parts --heads all
circuitreel swap runs/x@0 runs/x@200 --probes probes.jsonl --group claim=L10H4+L20H1 --outputs --controls 5
```

Each model is rebuilt as `circuitreel probe` rebuilds it, with the adapter merged in, and refused if its frozen
weights are not the trainer's. It loads in the precision the run was trained in, so `--dtype` is not taken. On a real
Qwen3-0.6B LoRA run the two ends matched the base and the trained model built another way, and the whole change was
in the attention weights the adapter trained ([results](https://github.com/j-asefa/em-weight-localization/blob/main/scripts/swap_run_steps_check/RESULTS.md)). Everything
`swap` does is described under [Inside the model](recorder.md).

## Snapshots that follow the loss

`circuitreel.watch(trainer, "runs/x", adaptive=0.1)` also saves a snapshot between the scheduled ones whenever the
training loss, smoothed over about ten steps, has moved by 10% since the last snapshot. The loss is the Trainer's
own, so no forward pass is added. On a Qwen3-0.6B LoRA fine-tune it added 14 snapshots in the first 56 steps, where
the loss was falling, at about 1 ms and 9 MB each, and training speed was within the run-to-run noise of training
with no recording ([results](https://github.com/j-asefa/em-weight-localization/blob/main/scripts/watch_adaptive_check/RESULTS.md)). It follows the training loss, not your
probe answers: a change the loss does not show adds none. `adaptive_max` caps the extra snapshots (default 100).

## Open any recorded step in another tool

`watch` keeps the trainable weights at every snapshot step, so the model at any of those steps can be handed to
whatever you already use, during training or after it.

```bash
circuitreel checkpoint runs/x --list                         # the recorded steps
circuitreel checkpoint runs/x --step 200 --out out/step200   # a Hugging Face model folder, the adapter merged in
```

```python
from circuitreel.atstep import model_at, steps
model, tok, info = model_at("runs/x", step=200)              # a plain transformers model

from circuitreel.integrations.transformer_lens import bridge_at
for step in steps("runs/x", follow=True):                    # every snapshot, and new ones while the run trains
    bridge = bridge_at("runs/x", step)                       # a TransformerLens 4 TransformerBridge at that step
    logits, cache = bridge.run_with_cache(prompt)
```

* The model is rebuilt from what `watch` recorded, as `circuitreel probe` rebuilds it, and refused if its frozen
  weights are not the trainer's. A step that was not recorded is refused, not interpolated.
* `merge=False` (`--no-merge`) keeps a PEFT adapter separate. Merging into a 4-bit or 8-bit base rounds the merged
  weights; you are warned.
* **Following a run live** needs a second GPU or machine that can read `runs/x/spool`, and is one snapshot behind
  the trainer. Each snapshot is a complete file before it appears. For a LoRA adapter a snapshot is megabytes; for a
  full fine-tune it is every trainable weight.
* TransformerLens gets the trainer's weights unprocessed. Its `enable_compatibility_mode()` folds the layer norms
  and centres weights, after which logits still agree but internal activations are not the trainer's.
* A run recorded from the Trainer's own checkpoints (`weights.json` in place of `spool.json`) needs none of this:
  each `checkpoint-N` folder is already an adapter.

* **Mixed precision.** If the Trainer was given `bf16=True` or `fp16=True` it ran the model's forward under
  `torch.autocast`, and a model loaded from the same weights does not. `model_at` reports this as
  `info["trainer_mixed_precision"]`. The weights are identical; logits differ by rounding unless you call the model
  under the same autocast.

Run on a real fine-tune ([results](https://github.com/j-asefa/em-weight-localization/blob/main/scripts/step_export_check/RESULTS.md)): a bfloat16 Qwen3-0.6B LoRA trained in
one container and followed from a second through a shared volume. All 13 snapshots were followed, 12 while the run
was still training, 4 to 13 seconds behind the trainer; the exported weights were the trainer's bit for bit; the
TransformerLens bridge predicted the trainer's top token at every step with its pattern hooks firing; and the
`checkpoint` folder reloaded to the same logits. Logits differed from the trainer's own by 0.3 to 0.4 until the model
was called under the trainer's autocast, and then by exactly 0. Not run: a full fine-tune, a quantised base, a larger
model, a plain shared filesystem. The unit tests use a tiny Llama on CPU (`tests/test_atstep.py`).

## A run that is already on disk: probe the Trainer's checkpoints

Config-driven trainers (axolotl, LLaMA Factory, Unsloth Studio) have no training script to add `watch` to, and a run that went wrong has usually finished already. (A run that had `watch` and saved checkpoints is probed with `circuitreel probe runs/x`: the record supplies what this section's flags stand in for, and the base is verified.) If the Hugging Face `Trainer` saved LoRA checkpoints (`save_strategy="steps"`, `save_steps=N`), those are the snapshots; nothing is added to training:

```bash
circuitreel probe --checkpoints outputs/my-run --probes probes.jsonl --dtype bfloat16
#   -> outputs/my-run/circuitreel/run.json, answers.json, dashboard.html
```

It reads `checkpoint-N/adapter_model.safetensors` and `adapter_config.json` (base model, LoRA settings) and the losses in the newest `checkpoint-N/trainer_state.json`, then scores the probe set at every checkpoint. Probe answers only, unless `--full` (attention rows and interventions). A checkpoint directory records less than `watch` does, and the record says what was not known:

* **The base is not verified.** There is no fingerprint of the trainer's frozen weights, so a different base model, revision or precision cannot be detected. The printed output says `NOT VERIFIED` and `run.json` has `run.snapshots.frozen_weights_verified: false`; `run.checkpoints` lists the base, the revision loaded and where each setting came from. Most adapters record no revision, so the base is whatever its name points at today.
* **Precision is never guessed.** `--dtype float32|bfloat16|float16` is required: the dtype the run loaded the base in. 4-bit or 8-bit loading is read from the base model's config (a pre-quantised `*-bnb-4bit` base) or an older PEFT model card; otherwise `--quantization none|4bit|8bit` is required (`4bit` is NF4 with double quantisation and compute dtype `--dtype`, the QLoRA and Unsloth settings; a JSON `BitsAndBytesConfig` file for anything else). A flag that contradicts the base model's config is refused.
* **Step 0 is the base model** for LoRA initialised the standard way (`lora_B` zero), probed with the fresh adapter. With `init_lora_weights=False` there is no step 0, and the record says so. Initialisations that change the base weights (PiSSA, OLoRA, LoftQ, ...) are refused.
* **Which stack trained it is not recorded.** The default `--loader peft` rebuilds with PEFT; `--loader unsloth` with Unsloth. The adapter weights are the same either way; the numbers can differ by the two stacks' low-precision rounding.
* **Refused:** full fine-tune checkpoints (no adapter, so no starting point), checkpoints of different adapter configurations in one directory, and adapters that save frozen weights (resized embeddings).
* Checkpoints the Trainer has not finished writing (no `trainer_state.json`) are passed over with a note; if the last checkpoint is short of `max_steps`, the output says the run stopped early, is still running or did not save its last step.

On a GPU, an Unsloth 4-bit QLoRA run of Qwen3-0.6B recorded both ways gave identical answers-only records (966 of 966 observations) with `--loader unsloth`, for a pre-quantised base and for on-the-fly quantisation. The same checkpoints with `--loader peft` differed by up to 0.3 nat (median 0.01), as much as a wrong `--dtype`; leaving out 4-bit moved answers by up to 2.3 nat ([GPU check](checkpoint-probe-gpu-check.md)).

`tests/test_checkpoints.py` records one Trainer run both ways, `watch` + `probe` and `--checkpoints`, in answers-only and full mode, with `save_only_model` on and off, and requires the same observations, losses and interventions at the shared steps (0, 3, 6, 9, 12); it also runs pretrained GPT-2 with text probes and JSON answers. It also records a checkpointing run with `watch` and no schedule: no snapshot files are written, training is bit-identical, `probe runs/x` gives the same record as the same run with `weights="spool"`, a different base under the same name is refused, moved checkpoints are found with `--checkpoints`, and `auto` falls back to snapshots for a given schedule, `save_total_limit` or too few checkpoints. Tested on CPU with transformers 5.23.0 and peft 0.22.0. **Not tested:** output directories written by axolotl, LLaMA Factory or Unsloth Studio, 8-bit bases, interventions (`--full`) on 4-bit bases, and other GPU runs than the one above.

## Probe answers without interventions

For learning, end-token preference and capability retention across saved snapshots:

```sh
circuitreel probe runs/x
```

This is the recommended starting point for monitoring. In a small CPU snapshot benchmark,
probing was about 5× faster than intervention mode with identical baseline measurements.
The blinded follow-up scored answers-only 10/12, intervention mode 9/12 and loss/samples
9/12: neither comparison met the diagnostic advantage bar. These are limited measurements,
not evidence that the modes are equivalent or that the speedup applies to GPUs.
[Results and reproducible benchmark](probe-only-followup.md).

This writes `run.json`, `answers.json` (grouped scores at every snapshot) and an offline
`dashboard.html` with curves and exact values. It needs no attention adapter or capture
points. It uses the same snapshot identity/fingerprint checks and probe prompts as normal
probing. Add task and stop probes with `watch(..., probes="probes.jsonl")`:

```jsonl
{"prompt":"Review: excellent film\nRating:","target":" thumbs up","foil":" thumbs down","group":"taught"}
{"prompt":"Review: excellent film\nRating: thumbs up","target":"<|im_end|>","group":"stop"}
```

Use your model's end-token spelling. Built-in `fact`, `sum` and `copy` prompts are selected
once from those the rebuilt base model answers correctly. `taught` tracks learning;
`stop` scores end-token preference **after a supplied answer**, not the observed stopping
rate of free generation. Multi-token answers use teacher-forced sequence log probability,
foil margin and top-1 correctness at every answer position. Retention is the fraction of
the **fixed set correct at the first recorded snapshot** still correct at each later one;
when that set is empty or a required observation is missing, retention is `null`.
Groups are the label prefix before `:`. These are prompt-set measurements, not a general
capability benchmark.

In a training loop, use `Recorder(model, prompts, targets, every=10, answers_only=True)`.
It preserves train/eval mode and RNG state and does not change gradients or weights.
`from circuitreel.answers import answer_summary` also summarizes an existing record without
loading a model. Probe-only HTML exports, including `--replay`, use the answer dashboard.

For a deeper investigation, rerun `circuitreel probe runs/x --full` to
measure interventions on the same saved snapshots. The normal adapter requirements apply.
Both commands replace `run.json` and `dashboard.html`; save the earlier files if needed.
No retraining is needed. The `answers_only` recorder flag disables head/MLP capture,
ablations and null-reference passes; it rejects patching, direct-attribution and focus
options that would conflict with this mode.
