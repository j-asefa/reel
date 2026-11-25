# circuitreel

circuitreel is a flight recorder for fine-tuning. One line in the training script records what the trainer was actually fed. One command after training reports what the fine-tune did to abilities the base model had. It says nothing when nothing is wrong, and its output is written to be read by a coding agent as well as by a person.

```python
import circuitreel
circuitreel.watch(trainer, "runs/x")        # after the trainer is built, before trainer.train()
```

```bash
circuitreel check runs/x                    # once training has started: is the run being fed what you think? no GPU
circuitreel probe runs/x                    # after training: what was learned, what was lost, does it stop
circuitreel cost BASE EDITED                # no record at all: two models, what the edit cost
```

**What it gives you**

* **What went in.** The first training batch as the model received it, with the positions the loss grades; the training settings; a scan of the whole training set; every row the trainer logged. The weights cannot give these back afterwards. `circuitreel check` applies four rules to them and warns on three faults people have reported in public: nothing is a training target, the end token is not scored, answers do not end with a token generation stops on.
* **What it cost the model.** A chat retention check (of 60 questions the base model answers correctly, how many the fine-tune still does) and a stopping check (do generated replies end, repeat or run to the limit), beside curves of fixed probe answers at every saved step.
* **It stays out of the way.** Training with `watch` attached ends with bit-identical weights. It warned on none of 41 published recipes run unchanged.

**What has been tested**

| Claim | Result | Where |
|---|---|---|
| The records let a reader name a planted fault that loss and sample generations do not show | 15 of 15 against 11 of 15; 14 against 11 in a second study | [prospective](scripts/independent_probe/prospective/results.md), [kernel arm](scripts/independent_probe/kernel/results.md) |
| The trained checkpoints and Python do not do the records' job | 9 of 15 with them, 14 of 15 with the records; only the records named a wrong chat template | [kernel arm](scripts/independent_probe/kernel/results.md) |
| The checks are quiet on runs that are fine | no warning on 41 public Unsloth recipes | [false alarms](scripts/independent_probe/false_alarms/RESULTS.md) |
| The warnings fire on real reported failures | two public reports reproduced with `watch` attached | [part F](scripts/independent_probe/next/RESULTS.md) |
| A fine-tune can lose base-model abilities while loss and task accuracy look fine, and the retention check shows it | four seeds on one model, three models on one task | [forgetting](docs/forgetting.md) |
| `watch` does not change training | the same weights bit for bit on a real Unsloth run; in a separate timing, 33 ms of training blocked over 200 steps | [Unsloth check](docs/watch-records-unsloth-check.md), [timings](#fine-tuning-one-line-one-command) |

**What it does not do, or has not been shown to do**

* **Most of the records' advantage is one fault,** the wrong chat template. On three of five planted faults every reader did equally well.
* **The cost checks ask closed questions.** One adapter we knew to be incoherent on open questions kept 57 of 58 and stopped every reply ([cost check](scripts/cost_check/README.md)).
* **No test yet of an agent using it to reach a working model in fewer runs.** Every study above is a reader naming a fault after the fact.
* **The quiet result is one library's recipes.**
* **Looking inside the model did not help diagnose a fine-tune.** Interventions, weight statistics, activation differences against the base and trait directions were each tested and added nothing to a diagnosis, and an internal signal did not arrive before the behaviour ([planted faults](docs/planted-fault-test.md), [drift and traits](scripts/independent_probe/drift/RESULTS.md), [early warning](scripts/independent_probe/early/RESULTS.md)). The interventions do have one use with a result behind it: checking a claim about which heads carry a behaviour that is already known ([sycophant pair](scripts/sycophant_check/RESULTS.md)). They are the subject of [Inside the model](#inside-the-model-the-recorder) below.

## Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch   # or your usual torch install
pip install -e .                 # the recorder + exporter (depends only on torch)
pip install -e '.[test]'         # optional: pytest + playwright for the tests
python -m playwright install chromium-headless-shell                 # optional: browser test
```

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

* **`watch` does not probe.** At about ten steps it clones the trainable weights and a background thread writes them to `runs/x/spool` ([snapshots](#what-the-recorder-does-at-a-sampled-step)). Next to them it records how to rebuild the model: the base model's name, revision and precision, and the adapter configuration. It also keeps every loss the trainer logs. **When the Trainer already saves LoRA checkpoints** (`save_strategy="steps"`, at least 4 of them, no `save_total_limit`), `watch` writes no second copy: `runs/x/spool/weights.json` points at the `checkpoint-N` directories and holds the fingerprint of the frozen weights, so `probe` reads the checkpoints and still refuses a base that is not the trainer's. It prints which it chose and why. `watch(..., weights="spool")` always writes its own snapshots (needed for `probe --follow`, and for log-spaced steps); passing `snapshots=` or `every=` does too. If the checkpoints have moved, `circuitreel probe runs/x --checkpoints NEW_DIR`.
* **`watch` also keeps what the weights cannot give back.** Three small files in `runs/x/spool`: `training.json` (learning rate, schedule, batch size, accumulation, clipping, seed, and the trainer, collator, optimiser and schedule classes; no paths), `trainer_log.jsonl` (every row the trainer logs, so learning rate, gradient norm and evaluation metrics as well as loss) and `first_batch.json` (the first training batch as the model received it). For up to 8 rows the batch record gives the length, the padding, which positions the loss scores (`labels != -100`), whether the row starts with the beginning-of-sequence token, the token ids and the decoded text, plus the share of real tokens that is scored over the whole batch. That is where a wrong chat template, a missing start token or a loss computed over the prompt shows. `probe` prints one line from it and copies the settings and the counts into `run.json`; the ids and text stay in the spool, because `run.json` is embedded in the dashboard. **The full batch record is a sample of your training data:** `watch(trainer, "runs/x", batch="counts")` keeps the numbers without ids or text, and `batch="off"` keeps nothing. The batch is read by a hook that returns nothing and removes itself after the first training call. Writing any of the three never raises: a failure is a warning and training goes on. When the trainer packs a batch's examples into one row, as Unsloth does, the examples in the record are the packed sequences. A fourth file, `dataset_scan.json`, covers the whole training set where the batch record covers one batch: the number of rows, token lengths, how the rows open (a second template shows as a second opening), how many end with the end token, exact duplicates and, with `batch="full"`, a random sample of up to 200 rows as text (`batch="counts"` keeps the counts only). A fault carried by a few per cent of the rows is rarely in one batch: in a one-seed pilot a backdoor planted in 5% of rows was in none of the recorded batch's sequences, and judges given the scan named it in 2 of 3 attempts against 0 of 3 without it (`scripts/independent_probe/pilot2/pilot_results.md`; the scan there was rebuilt from the known training set, not captured). On a real Unsloth run (Qwen3-0.6B, one A10) training with `watch` ended with bit-identical weights, and the records showed things the script had not set or stated: an effective batch of 32 through a default `gradient_accumulation_steps` of 2, and an empty thinking block inside every scored answer ([check](docs/watch-records-unsloth-check.md)).
* **Check the inputs first.** `circuitreel check runs/x` reads the records and applies the input checks. It exits 1 on a warning; a note is printed and does not change the exit code. On 41 public recipes run unchanged it gave no warning, after two rules that fired on 10 of 39 were made notes ([false-alarm test](scripts/independent_probe/false_alarms/RESULTS.md)). Four rules. Three come from failures people reported in public: no position in the first batch is a training target (the run reports a loss of zero and changes nothing), the end token is there but not scored, and the scored answers end with a token generation does not stop on (the fine-tuned model never stops). Two of the reports were reproduced with `watch` attached and the rules fired ([results, part F](scripts/independent_probe/next/RESULTS.md)). Examples cut off at the length limit are reported as a note. The fourth, also a note, says when the loss scores the prompt as well as the answer, because in our tests that overwrote what the base model knew while task accuracy stayed at 98% to 99% ([evidence and scope](docs/forgetting.md)). It knows where the answer starts from the tokenizer's chat template; for a plain format pass `watch(trainer, "runs/x", answer_marker="JSON:")`. It says so when it cannot tell.
* **No record? Compare two models.** `circuitreel cost BASE EDITED` needs no training record: `EDITED` is a full fine-tune, a merge, a weight edit or a LoRA adapter for `BASE`. It says which tensors differ (and says plainly when none do, as when a merge or reload silently returned the base), then runs the chat retention and stopping checks on both. It loads one model at a time. The checks ask closed questions, and on one adapter we knew to be incoherent on open questions they reported nothing ([what it was run on](scripts/cost_check/README.md)).
* **Probe answers are the default.** `probe` rebuilds the model from that record, refuses if its frozen weights or adapter shapes are not the trainer's, and scores fixed prompts at every snapshot. It writes `run.json`, `answers.json` and `dashboard.html`. The curves show learning, end-token preference and retention on the probe set. It ends with a chat retention check: 60 fixed questions asked through the chat template at the first and last snapshot, a short reply generated for each, and a count of how many correct answers survived (`--no-retention` skips it). Next-token probes miss damage that whole replies show ([evidence](docs/forgetting.md)). It then prints a stopping line: replies generated up to 512 new tokens at the first and last snapshot, to the task's own prompts (the prompt part of up to 8 recorded training examples) and to 12 chat questions, counted as ended, repeating themselves or run to the limit (`--no-stopping` skips it). The input check predicts from the training batch that a model will not stop; this measures it. On a fine-tune trained without end tokens 0 of 8 task replies ended and all 8 repeated; on the same run trained correctly 8 of 8 ended, and the check took 10 seconds ([plan and results](scripts/stopping_check/RESULTS.md)). The task prompts need the first-batch record with token ids and an answer start (a chat template, or `answer_marker=` given to `watch`); the line says so when they are missing. The replies to task prompts continue training prompts, so they are kept in `spool/stopping.json` and only the counts reach `run.json`. For causal investigation, preserve those outputs and rerun `probe --full` to measure interventions and print their statistical verdicts; that is much slower, and it did not help diagnose training faults in the tests listed at the top. [What each mode measures](#probe-answers-without-interventions).
* **Probe prompts.** By default `probe` uses the built-in capability prompts (capitals, sums, copying) that the base model answers correctly, so the record shows what the fine-tune changed about abilities the model had. `watch(trainer, "runs/x", probes="probes.jsonl")` adds your own, one JSON object per line: `{"prompt": "Review: great film\nSentiment:", "target": " positive", "group": "taught"}`. The target may be several tokens, and `"foil": " negative"` adds a wrong answer to contrast with (see "Answers of several tokens, and foils" below).
* **Check a new machine type first.** `circuitreel preflight --model BASE --loader peft|unsloth --dtype bfloat16` starts two fresh processes that hold the same weights and compares their records (about a minute after the model loads on a GPU). Exit 0: identical; 1: they differ (on Hyperbolic H200s with torch 2.14.1 they did, because of cuDNN 9.24's attention kernel), with the largest differences and the measured fix printed; 2: no verdict. Do not compare per-prompt numbers across GPU models; records carry the GPU model, driver and torch build, and `circuitreel changes` warns when pooled records differ ([measurements](docs/cross-process-repro.md)).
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

On a GPU, an Unsloth 4-bit QLoRA run of Qwen3-0.6B recorded both ways gave identical answers-only records (966 of 966 observations) with `--loader unsloth`, for a pre-quantised base and for on-the-fly quantisation. The same checkpoints with `--loader peft` differed by up to 0.3 nat (median 0.01), as much as a wrong `--dtype`; leaving out 4-bit moved answers by up to 2.3 nat ([GPU check](docs/checkpoint-probe-gpu-check.md)).

`tests/test_checkpoints.py` records one Trainer run both ways, `watch` + `probe` and `--checkpoints`, in answers-only and full mode, with `save_only_model` on and off, and requires the same observations, losses and interventions at the shared steps (0, 3, 6, 9, 12); it also runs pretrained GPT-2 with text probes and JSON answers. It also records a checkpointing run with `watch` and no schedule: no snapshot files are written, training is bit-identical, `probe runs/x` gives the same record as the same run with `weights="spool"`, a different base under the same name is refused, moved checkpoints are found with `--checkpoints`, and `auto` falls back to snapshots for a given schedule, `save_total_limit` or too few checkpoints. Tested on CPU with transformers 5.23.0 and peft 0.22.0. **Not tested:** output directories written by axolotl, LLaMA Factory or Unsloth Studio, 8-bit bases, interventions (`--full`) on 4-bit bases, and other GPU runs than the one above.

## Inside the model: the recorder

circuitreel began as a local-first debugger for transformers you train or fine-tune yourself, and that recorder is all still here. It records which attention heads a prediction depends on while the model trains, and it **refuses to record numbers it cannot check**.

**No silent failure.** Interpretability tooling can return plausible numbers from the wrong place: a hook that is accepted but never fires, a missing mask, the wrong attention scale, keys read before rotary embeddings. circuitreel rebuilds every recorded attention row from the exact q, k, scale and sliding window the model used. It then checks that `row @ v` reproduces the model's own head output. If it doesn't, the recorder raises instead of drawing a picture. The adapters also raise when a probe reaches a layer by a path they can't see, such as a KV cache or attention that bypasses the hooked call. The tolerance follows the dtype: 1e-4 in float32, the attention kernel's own rounding error in bf16/fp16. That was measured on GPT-2, SmolLM2, Qwen3 and nanochat, on CPU and on an H100 ([details](#what-the-recorder-does-at-a-sampled-step)). Correct runs stay at least 4× under the limit; a 10% scale error or a dropped window raises.

It works with a one-line tap in your own model, stock Hugging Face transformers (GPT-2, Llama, Qwen, Mistral-style), TransformerLens 4, nanoGPT, nanochat and Unsloth (ablations only), without editing their model code. You attach a recorder to your training loop; a small model trains on a laptop CPU. While it trains you can **watch a live, read-only dashboard**. When it finishes you get **one HTML file** that anyone can open offline to see how the model learned:

* how the probability of the expected next token changed across optimiser steps;
* which earlier tokens the final query attended to, per layer and head, at each recorded step;
* what happened to it, at every recorded step, when heads were knocked out. That covers each head alone, each whole layer, and the heads attending most to the answer together against a layer-matched random control. Heads are replaced by zero or by their mean output. The effect is measured in log P and in the logit margin, which is the target logit minus the best other logit. The margin keeps measuring confidence after P reaches 1, where P and even log P go flat. These are **measured** counterfactuals, not estimates.

Delivered examples:
* [`replays/assoc_recall_dashboard.html`](replays/assoc_recall_dashboard.html): the **monitoring dashboard**. It has no controls; every prompt, head and recorded step is visible at once.
* [`replays/assoc_recall_demo.html`](replays/assoc_recall_demo.html): the interactive replay, for drilling into a single step, prompt and head.
* [`replays/nanochat_recall_dashboard.html`](replays/nanochat_recall_dashboard.html) and [`replays/nanochat_recall_replay.html`](replays/nanochat_recall_replay.html): an unmodified nanochat model learning recall in 35 s on one CPU thread. **Walkthrough: [Watching nanochat learn: textbook circuits, tested in 35 seconds on a laptop](docs/nanochat-walkthrough.md)**: known mechanisms (with references), shown and causally tested on nanochat.

Both open directly from disk; they need no server and no network.

## Run the example

```bash
# smoke test: about 5 s including start-up; checks the plumbing, not learning
python examples/assoc_recall/train.py --config smoke
# full demo: 1500 steps on CPU; about 32 s of training measured on one thread of an AMD EPYC VM
python examples/assoc_recall/train.py --config demo --seed 0
#   -> runs/demo-seed0/run.json        (portable record; rewritten during training)
#   -> runs/demo-seed0/dashboard.html  (read-only monitor)
#   -> runs/demo-seed0/replay.html     (interactive replay)

# watch a run live, in a second terminal, before or while it trains
circuitreel serve runs/demo-seed0 --port 8040      # http://localhost:8040/  (also /replay, /run.json, /stats.json)

# re-render a record (or one written by another trainer)
circuitreel validate runs/demo-seed0/run.json
circuitreel export   runs/demo-seed0/run.json -o dashboard.html
circuitreel export   runs/demo-seed0/run.json -o replay.html --replay

# is each recorded effect real and large enough? (bootstrap interval over prompts, noise floor, minimum effect)
circuitreel stats    runs/demo-seed0/run.json --min-effect 0.1 --json stats.json
```

`circuitreel stats` gives every step, prompt group and intervention a verdict: `detected`, `small` (below `--min-effect`), `uncertain` (the 95% bootstrap interval over prompts includes 0), `within_noise` (no larger than the repeat floor of the paired null reference) or `not_recorded`. The same verdicts cover the change from the first to the last step. It also flags cells with fewer than 20 prompts, whose intervals are too narrow. The interval covers which prompts were sampled in one run, not training seeds or data. Use `circuitreel changes` across seeds and a control run for that. Details are in `src/circuitreel/stats.py`.

## Monitoring dashboard

The dashboard is for watching learning, not exploring it, so it has **no inputs at all**: no sliders, selectors or toggles. Hovering shows exact values. It shows:

* **Status:** training or finished, progress (step N of total), and how long ago the record was last updated.
* **Latest values:** held-out accuracy against chance, training loss, probe prompts predicted correctly, and mean P(expected token), each with a sparkline.
* **Learning curves:** the held-out metric and mean probe probability on one 0–1 axis, with a dashed line at chance. Training loss is a separate chart.
* **Head importance, mean ablation and zero ablation:** two heatmaps with one row per head and one column per recorded step. Each cell is the mean measured Δ log P(target) when that head alone is replaced by its mean output, or by zero. The two share a colour scale.
* **Only effects that pass the verdict are coloured.** Every intervention panel (heads, layers, patching, base model) colours a cell only when `circuitreel stats` says `detected`: the 95% interval over the probe prompts excludes 0 and the effect is at least 0.1 in the panel's units. Other cells are drawn neutral, and hovering shows the verdict and interval. Exported pages embed the verdicts; `circuitreel serve` recomputes them when `run.json` changes (`/stats.json`). They describe one run: other seeds or a control run can differ.
* **Patched from the corrupted prompt** (when the run has corrupted twins): the same heads × steps layout, with the head's output replaced by its output on a twin prompt that differs only in the answer. It removes only what distinguishes the two prompts.
* **What fine-tuning changed** (when the run has a base model): per head and per layer, the effect of putting the base model's output back.
* **Direct effect, and measured minus direct** (when the run has a readout): what each head writes straight to the answer, and how far the measured ablation departs from it. The gap shows heads that work through later layers and heads whose loss later layers make up for.
* **Do heads share the work?** Over training, the effect of ablating the top-k answer-attending heads *together* is plotted against the sum of their individual effects and a layer-matched random control. A joint effect far below the sum means the heads back each other up.
* **Whole-layer ablation over training:** each layer's heads ablated together, on its own colour scale.
* **Attention on the answer over training:** the same heads × steps layout. Each cell is the attention mass from the final query onto earlier positions that hold the target token. It is labelled as correlational.
* **Max attention logit and attention entropy over training:** two more heads × steps heatmaps. The first shows each head's largest pre-softmax score `q·k·scale` over every query and key of the probe prompts (the maximum over prompts). Steady growth of this value is a common early sign of attention-logit instability, and fused kernels such as FlashAttention never expose it. The second shows the mean entropy of the head's attention rows over all positions (averaged over prompts); a collapse towards 0 means the head looks at one key almost everywhere. Both come from the same `q`, `k` and scale as the recorded rows, on the probe prompts, not on training batches. Records without them (older runs, the Unsloth adapter) hide the panels.
* **P(expected token) per probe prompt**, as small multiples.
* **Attention at the latest step:** for every prompt, a heads × tokens grid with positions shown.

`circuitreel serve` re-reads `run.json` on each request, and the page polls it every 2 s until the run finishes. The recorder rewrites the file atomically, at most once per second (`live_every_s`). On an exe.dev VM, port 8040 is reachable at `https://<vm>.exe.xyz:8040/` by users with access to the VM.

`--threads` defaults to 1. With a model this small, more CPU threads made training *slower* on the test machine.

## The whole integration

The model author adds **one line to each attention module**, at the point where per-head outputs exist and the output projection has not yet been applied:

```python
from circuitreel import AttentionTap

class SelfAttention(nn.Module):
    def __init__(self, cfg, layer):
        ...
        self.tap = AttentionTap(layer, cfg.n_heads)          # holds no parameters

    def forward(self, x):
        ...
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)   # (B, H, T, Dh)
        y = self.tap(y, q, k, v)              # capture + ablation point (pass scale=... if non-default)
        y = y.transpose(1, 2).reshape(B, T, C)
        return self.out_proj(y)
```

The training loop needs three additions:

```python
from circuitreel import Recorder

rec = Recorder(model, prompts=probe_ids, targets=probe_targets,      # 1. setup (also records step 0)
               every=10, heads="all", vocab=itos, run_info={"name": "my-run", "seed": seed})
for step in range(1, n_steps + 1):
    loss = ...; opt.zero_grad(); loss.backward(); opt.step()
    rec.after_step(step, loss=loss)                                  # 2. after each optimiser step
rec.export("run.json", dashboard="dashboard.html", html="replay.html", metrics={...})   # 3. export
```

There are three optional extras:
* `live_path="run.json"` makes the record follow training so `circuitreel serve` can show it live.
* `total_steps=n_steps` shows progress.
* `eval_fn=lambda m: {"heldout_accuracy": ...}` records any scalars at every sampled step. The hook runs inside the same isolated probe (eval mode, `no_grad`, forked RNG), so it cannot change the training trajectory, even if it switches the model to train mode or draws random numbers. A test covers this.

[`examples/minimal_integration.py`](examples/minimal_integration.py) shows the same thing end to end for a different model that writes its own softmax attention. It does not import the demo.

### What the recorder does at a sampled step

1. It saves `model.training`, switches to `eval()` and disables gradients. It also forks the CPU RNG (and the CUDA RNG when the model is on CUDA) so the training RNG stream is untouched.
2. It groups the probe prompts by length, so no padding is needed and the query is always the final real token. For each group it runs **one baseline pass**. That pass records P(target), log P(target) and the logit margin from the final logits, plus the attention row of the final query for every selected head.
3. For mean ablation, it runs one pass over the reference prompts and records each head's mean output. It uses the same weights, at the same step.
4. It runs every **intervention** on a copy of the probe batch, and each forward pass also carries one untouched copy. Effects are measured against that untouched copy from the same pass, not against the separate baseline pass (`null_reference`, on by default), and the record keeps how far two untouched copies differ and how far they sit from the baseline pass. The interventions are each head, each layer, any declared groups, and the answer-attending top-k with its control, each as zero and as mean ablation. Each copy has exactly one intervention, applied immediately before the output projection. It records log P(target) and the margin. Every copy uses the same unchanged weights.
5. In a `finally` block it removes every tap override and restores the train/eval mode. Parameters, `.grad` buffers and optimiser state are never written. The tests check this, including when an exception is raised mid-probe.

**Three optional measurements.** Each is off unless you pass its argument, and each raises instead of recording a number it cannot stand behind.

```python
from circuitreel import DirectReadout, Recorder

rec = Recorder(model, prompts, targets, every=10,
               # 1. direct logit attribution: name the output projections, final norm and unembedding
               direct=DirectReadout({i: b.attn.out_proj for i, b in enumerate(model.blocks)}, model.ln_f, model.head),
               # 2. activation patching: one twin per prompt, same length, differing in the fact under test
               corrupted_prompts=twins,
               # 3. base-model patching for a fine-tune: a context in which the model is its base model
               base_context=peft_model.disable_adapter)
```

1. **Direct logit attribution** (`direct=`) records, for every head, its contribution to the logit margin along the direct path only: output projection, final norm with its statistics frozen at the unablated run, unembedding. It reads the baseline pass, so it adds no forward passes through the model; on the demo it added 0.8 s to 6.9 s of probing (test-host, one thread). Two checks run at every probe: the norm output times the unembedding must reproduce the model's own margin, and the frozen norm must reproduce the real norm's output. A model with logit soft-capping, or a wrong norm or unembedding, fails the first check. LayerNorm, RMSNorm and no norm are recognised. The nanoGPT, Hugging Face and Unsloth adapters build the readout for you (`adapter.direct()`); the nanochat adapter does not, because nanochat soft-caps its logits. The Unsloth adapter's `recorder()` records it by default and falls back with a warning if the readout cannot be verified. Unsloth applies the final norm without calling the module, so that adapter reads the final residual from the last decoder layer (`resid_from=`). With no final norm, a last-layer head's direct contribution equals its measured zero ablation on the same pair of logits, and a test checks exactly that.
2. **Activation patching** (`corrupted_prompts=`) adds the `patch` interventions: a head's output is replaced by its output on the twin prompt, at every position. Zero and mean ablation remove everything a head does; patching removes only what differs between the prompt and its twin. Each added kind costs as many intervention passes as zero ablation does.
3. **Base-model patching** (`base_context=`) adds the `base` interventions for fine-tuning: a head's output is replaced by the base model's output for that head on the same prompt, so the effect is what fine-tuning changed. The recorder checks after every use that the context left `requires_grad` flags and eval mode as it found them. Run on a real Qwen3-0.6B LoRA fine-tune on both the Unsloth and the transformers + PEFT stack ([results](docs/base-patching-real-run.md)): the context reproduced the base model's logits exactly, left the trainable weights untouched, and at step 0 patching the base outputs back changed nothing. That last result needed two fixes for bf16, both now in the recorder: effects are measured against an untouched copy in the same pass, and patch sources are computed in a pass of the same size. Which layers a fine-tune changed differed between three runs, so use several seeds before reading one.

In a fresh demo run (seed 0, `runs/demo-seed0`, not the delivered replay) at step 1500, mean ablation of `L0H2` costs 2.81 logits of margin, while its direct effect is 0.03 and patching it from the twin costs 0.02: it matters, but through later layers and independently of which answer is present. `L1H1` and `L1H3` are the reverse: mean ablation costs 1.06 and 1.64, patching from the twin costs 5.98 and 6.09, so they carry the answer itself.

**Log-spaced steps and prompt groups.** `Recorder(..., steps=log_steps(total_steps))` (and the same on `SnapshotWriter`) probes at about 20 steps spaced evenly on a log scale, dense early where training changes fastest, in place of `every=`. When prompt labels have the form `"group: text"`, the dashboard adds a "Layers by prompt group" panel: one layers × steps heatmap per group, on one colour scale. Averaging all prompts together hides a layer that helps one group and hurts another.

**MLP layers.** Attention heads are half the model. An `MLPTap` on a layer's MLP output makes that whole MLP one more component the recorder can zero, mean-ablate, patch from a twin prompt, or set to its base-model output:

```python
from circuitreel import MLPTap

class Block(nn.Module):
    def __init__(self, cfg, layer):
        ...
        self.mlp_tap = MLPTap(layer)                 # holds no parameters
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp_tap(self.mlp(self.ln2(x)))
```

The Recorder finds the taps and adds `mlp_L<layer>` to every recorded kind; the dashboard gains an "MLP layers over training" panel. For stock Hugging Face models `hf_attention.attach(model, mlp=True)` adds them with a forward hook, and `nanogpt.attach(model, mlp=True)` returns them as `adapter.mlp_taps`. It is one intervention per layer and kind, so the cost is small next to the heads. With `base_context` this separates what a fine-tune changed in a layer's MLP from what it changed in its attention: a test changes one MLP's weights and requires the base effect to show on that MLP alone. The Unsloth adapter has them too (`attach(model, mlp=True)`). On a real Qwen3-0.6B Unsloth fine-tune ([results](docs/multitoken-mlp-real-run.md)) the MLP taps were exact at step 0, agreed with a plain transformers + PEFT prober on the same weights in 616 of 616 cells, and in that one run the largest contributions to forgetting two-token facts were MLP layers, not attention layers. **Not done:** direct attribution for MLPs, and a check that all components add up to the model's output.

**Answers of several tokens, and foils.** A target can be a sequence of token ids, and each prompt can name a wrong continuation to contrast with:

```python
rec = Recorder(model, prompts, targets=[[412, 9, 77], [5]],       # a three-token answer and a one-token answer
               foils=[[412, 3], None], every=10)                   # optional, per prompt
```

A multi-token answer is scored teacher-forced: `logprob` is the log-probability of the whole answer given the prompt. With a foil, `margin` is log P(answer) − log P(foil), which is the natural measure for preference pairs and for "right answer against a specific wrong one"; without one it is the answer's tokens against the best other token at each position. Every intervention kind works, including patching, where the corrupted twin is followed by the same answer tokens. A multi-token foil doubles the forward passes. Each of these is checked in the tests against a reference that runs the model directly, and the log-probability of a three-token answer is checked against the sum of three single-token probes. `forward_fn` must return logits at every position for multi-token answers (nanoGPT called without targets returns only the last one and is refused). Direct attribution needs single-token answers and foils. On a real Unsloth fine-tune the recorded log-probability of 16 two-token answers matched a separate computation to 0.00004, and the margin of the trained sentiment label against the other label rose from 0.91 to 4.95 logits ([results](docs/multitoken-mlp-real-run.md)). Probe files for `circuitreel probe` take the same: a `target` of several tokens (or `target_ids`) and a `foil` (or `foil_ids`); direct attribution is then left out for the run, with a note.

**Probing off the training process.** In-loop probing pauses training for every probe. `circuitreel.snapshots` moves the probes out. The trainer keeps a `SnapshotWriter`, which at each scheduled step clones the trainable weights and writes them to a spool directory on a background thread. A `SpoolProber` holds its own copy of the model, loads each snapshot into it and runs the ordinary `Recorder` probe.

```python
from circuitreel import Recorder, SnapshotWriter, SpoolProber

# trainer: no Recorder, no probes
with SnapshotWriter(model, "runs/x/spool", probes=10, total_steps=steps) as snap:
    for step in range(1, steps + 1):
        ...; opt.step()
        snap.after_step(step, loss)

# prober: a second copy of the model, built the same way
rec = Recorder(worker, prompts, targets, every=1, capture_initial=False, cost_budget=None, total_steps=steps)
SpoolProber(worker, "runs/x/spool", rec).run()            # after training
# SpoolProber(...).run(follow=True)                       # or while it trains, from another GPU or machine
rec.export("runs/x/run.json", dashboard="runs/x/dashboard.html")
```

* **With one GPU, probe after training.** `run(follow=True)` refuses when the prober's model is on the GPU that is training the run: sharing the GPU would slow training the way in-loop probing does. With a second GPU or machine that can see the spool directory, `follow=True` gives a view that trails training by one probe.
* **When a following prober falls behind** it probes the newest snapshot first and fills in the ones it passed over once training has finished (`backlog="latest"`, the default; `"all"` keeps strict order). The record lists the steps that were filled in later, the lag of each probe, and how long the trainer was blocked.
* **Three checks raise instead of recording.** A fingerprint of the frozen weights must match the trainer's, each snapshot must hold exactly the model's trainable parameters, and only files renamed into place are read. The fingerprint samples each frozen tensor; it catches a different base model, revision or precision, and is not a hash of every weight.
* **Syncing a live spool.** Publish snapshots and `spool.json` by copying to a temporary file on the destination filesystem, then renaming it into place, as the writer does. Do not overwrite those live files in place. The index may arrive before its snapshot files; a following prober waits for them.
* **Cost.** On one H100 with LoRA r=16, the clone that blocks training took 2.8 ms on Qwen3-0.6B (a 40 MB snapshot) and 3.8 ms on Qwen3-8B (175 MB) ([measurements](docs/snapshot-streaming-measurements.md)). A test trains once with an in-loop recorder and once with snapshots probed afterwards in a separately built model and requires identical records and bit-identical trained weights.
* **On a real fine-tune** (Qwen3-0.6B, Unsloth, [results](docs/snapshot-streaming-measurements.md)): with the trainer on one GPU and a prober following on another, training took 1.0% longer than with no circuitreel at all, the prober finished each probe 0.7–0.8 s after its snapshot was taken, and its record was identical to the in-loop record of the same run in every value. On a different machine (one H200), two prober processes on the same spool differed by up to 0.25 logits in a baseline while one process was exactly repeatable. The cause was PyTorch's cuDNN attention in cuDNN 9.24; cuDNN 9.28.1.4 or a non-cuDNN attention backend made processes agree ([measurements](docs/cross-process-repro.md)). On a new machine, run `circuitreel preflight` before relying on per-prompt agreement. A float32 prober for an Unsloth-trained adapter does not work yet.

**How attention is obtained.** The row is *reconstructed* from the exact `q`, `k` and `scale` the model passed to the tap: `softmax(q_t·k_j·scale)` over `j ≤ t`. This lets models that use fused `scaled_dot_product_attention` keep doing so; no dense attention matrix is ever built on training batches. When the tap is not armed it costs one attribute check. If you pass `v`, the tap checks that `row @ v` reproduces the model's real head output and raises if it doesn't. A wrong `scale`, a different mask or the wrong tensors therefore fail loudly instead of silently producing a plausible picture.

**bfloat16 and float16.** In float32 the check's tolerance is 1e-4. A low-precision kernel rounds its scores, its probabilities before `P @ V` and its output, so a correct bf16 head output differs from the float32 reconstruction by more than that. Qwen3-0.6B in bf16 differs by up to 2.15e-3, so the fixed tolerance refused every bf16 model. For bf16/fp16 inputs the tolerance per head is `1e-4 + u·max|v|·(4 + 2·max|score|)`, where `u` is the unit roundoff (2⁻⁸ for bf16, 2⁻¹¹ for fp16). That is the size of those rounding errors, not a tuned constant. Measured with [`scripts/calibrate_lowp_tolerance.py`](scripts/calibrate_lowp_tolerance.py) on CPU (cpu-test-vm), as the worst err/tolerance over every head of 3 prompts:

| model | correct, bf16 / fp16 (sdpa and eager) | scale ×0.9 | scale ×1.1 | scale ×0.97 |
|---|---|---|---|---|
| GPT-2 124M | 0.054–0.085 | 1.47, raises | 1.31, raises | 0.41, not caught |
| SmolLM2-135M (Llama, GQA) | 0.052–0.085 | 2.11, raises | 1.80, raises | 0.60, not caught |
| Qwen3-0.6B (bf16 only) | 0.036 | | | |

On CUDA (one H100, torch 2.15, every SDPA backend forced in turn: flash, memory-efficient, cuDNN, math; plus eager):

| model | correct bf16 | correct fp16 | correct fp32 (tolerance 1e-4) | bf16 scale ×0.9 | bf16 scale ×1.1 |
|---|---|---|---|---|---|
| GPT-2 124M | 0.061–0.086 | 0.051–0.065 | 0.017–0.030 | 1.47–1.49, raises | 1.29–1.31, raises |
| SmolLM2-135M | 0.051–0.090 | 0.048–0.087 | 0.039–0.079 | 2.07–2.12, raises | 1.79–1.82, raises |
| Qwen3-0.6B | 0.032–0.144 | 0.026–0.254 | 0.35–0.43 | 1.09–1.13, raises | 0.81–0.83, **not caught** |
| nanochat (vendored, SDPA fallback, 4 layers, GQA 8/2) | 0.019–0.050 | | | 1.07–1.37, raises | 0.99–1.21 |

A dropped sliding window on nanochat gives 10.0, so it raises clearly. Correct runs stay at least 4× under the limit in every case measured. The check is weakest on Qwen3, whose QK-norm keeps scores small. There a 10% scale error is borderline: ×0.9 raises, ×1.1 does not. float32 Qwen3 on CUDA uses 43% of the fixed 1e-4 tolerance. FA3 was not measured: with the current `kernels` package (0.18), nanochat's FA3 loader fails and nanochat falls back to SDPA without saying so.

**Grouped-query attention.** Pass `k` and `v` with their own `n_kv_heads` heads, as the model computed them. The number of query heads must be a multiple of `n_kv_heads`. Query head `h` reads key/value head `h // (n_heads // n_kv_heads)`, the convention of `scaled_dot_product_attention(enable_gqa=True)`, flash-attention and HF `repeat_kv`. Captures and ablations are per query head. A model that groups heads differently fails the `row @ v` check instead of being recorded wrongly. `tests/test_gqa.py` covers a nanochat-style attention (rotary, QK-norm, SDPA with `enable_gqa`) with 1, 2 and 4 key/value heads.

**Scope (MVP).** Eager-mode, decoder-only, causal multi-head self-attention. Developed and tested on CPU. On CUDA (one H100), the full test suite passes in an environment where CUDA is available, so the HF Trainer and Lightning tests train on the GPU, and the row check was measured on every SDPA backend (see bfloat16 and float16 above). The suite's own models still run on CPU, so bit-identical training under probing has not been checked on CUDA by these tests. Not supported: padded probe batches (prompts are grouped by length instead), extra attention masks or biases (ALiBi; sliding windows only through `window=` on the tap, as the nanochat adapter does), attention dropout during probing (probing runs in eval mode), sharded or model-parallel training (FSDP, ZeRO-3, tensor or pipeline parallel: their forward passes are collective; data-parallel with replicated weights is supported, see below), and arbitrary Hugging Face models without adding a tap.

**Multi-GPU (`torchrun`, DDP, nanochat's distributed optimizer).** Construct the `Recorder` and call `after_step` on **every** rank. Under an initialised `torch.distributed` group (`distributed="auto"`, the default), each probe's intervention passes are shared round-robin across the ranks and gathered. Rank 0 broadcasts the plan (interventions, chosen groups, mean-ablation values), so the record is exactly what a single process records, and probe time divides by the number of GPUs. Only rank 0 writes files and calls sinks. Weights must be replicated on every rank (DDP, or nanochat's `DistMuonAdamW`), because ranks run different numbers of forward passes during a probe. With DDP, give the `Recorder` the unwrapped `model.module`. `tests/test_distributed.py` checks this with 2 and 3 CPU ranks: the shared record equals the single-process one, and data-parallel training with probing is bit-identical to training without it. Validation on 8 H100s: [`docs/nanochat-multigpu-plan.md`](docs/nanochat-multigpu-plan.md).

**Why not `torch-module-monitor`?** I read `tml-tuebingen/torch-module-monitor`. Its `monitor_scaled_dot_product_attention` sees Q/K/V and per-head outputs, but its storage `flatten()`s each logged tensor and aggregates with a mean. That throws away exactly the token-level structure this tool needs. It also has no intervention mechanism, and it applies attention dropout with `train=True` when it recomputes weights. A 30-line explicit tap that both captures and ablates at one known site turned out to be simpler and easier to check.

## Integrations

These are optional extras. The core package stays torch-only, and each library is imported only when you use it.

```bash
pip install -e '.[integrations]'      # or one of: [wandb] [trackio] [tensorboard] [hf] [lightning] [transformer-lens]
```

### Experiment trackers: send the causal panel to the tracker you already use

```python
from circuitreel.integrations import WandbSink, TrackioSink, TensorBoardSink

wandb.init(project="my-project")                       # or trackio.init(...), or a SummaryWriter
rec = Recorder(model, prompts, targets, every=10, sinks=[WandbSink()])   # TrackioSink(), TensorBoardSink("runs/tb")
```

At every sampled step a sink receives the same quantities the dashboard plots, under the `circuitreel/` prefix:

| metric | meaning |
|---|---|
| `circuitreel/mean_p_target`, `mean_logprob`, `mean_margin` | baseline, averaged over the probe prompts |
| `circuitreel/probes_correct` | fraction of probe prompts whose baseline top-1 is the expected token |
| `circuitreel/delta_logprob/<kind>/<target>` | mean measured Δ log P(target) for one intervention. Examples: `delta_logprob/mean/L1H3`, `delta_logprob/zero/layer_L1`, `delta_logprob/mean/answer_top2`, `delta_logprob/mean/random2` |
| `circuitreel/answer_attention/L1H3` | mean attention mass from the final query onto earlier copies of the target token (correlational) |
| `circuitreel/max_attention_logit/L1H3` | largest pre-softmax attention logit of the head over all probe prompts and positions (a max, not a mean) |
| `circuitreel/max_attention_logit` | the largest of those over all recorded heads: one line to alert on |
| `circuitreel/attention_entropy/L1H3` | mean entropy of the head's attention rows in nats, averaged over probe prompts |
| `circuitreel/<name>` | anything your `eval_fn` returns, e.g. `heldout_accuracy` |

What each sink does at export:

| sink | per-step metrics | at export |
|---|---|---|
| `WandbSink` | own x-axis `circuitreel/step`, so it never clashes with your `wandb.log` step | dashboard logged as `wandb.Html`; `run.json` and the HTML files saved as one `circuitreel-run` artifact |
| `TrackioSink` | `trackio.log(..., step=step)` | dashboard as `trackio.Html`; files as an artifact |
| `TensorBoardSink` | `add_scalar` per metric | file paths as a text summary (TensorBoard cannot embed HTML) |

Trackers only store and plot these numbers. The measurement, with its isolation guarantee, stays in the recorder. The demo can send to any of them:

```bash
python examples/assoc_recall/train.py --config demo --tracker tensorboard --tracker trackio   # or --tracker wandb
trackio show --project circuitreel
```

### Stock Hugging Face models: no model edits

```python
from circuitreel.integrations.hf_attention import attach
model = GPT2LMHeadModel(config)        # or LlamaForCausalLM, Qwen, ... (decoder-only)
adapter = attach(model)                # one AttentionTap per layer; adapter.detach() undoes it
rec = Recorder(model, prompts, targets, every=10)   # or HFCircuitreelCallback(...)
```

transformers v5 routes self-attention through `ALL_ATTENTION_FUNCTIONS`. `attach` registers `circuitreel_<base>`, for example `circuitreel_sdpa`. That wrapper calls the model's original implementation unchanged and builds masks with that implementation's own mask function. **Only while a probe is running** it passes the per-head output (B, H, T, Dh) to a tap, together with the exact q/k/v and `scaling` the model used. Those q/k are taken after rotary embeddings. Grouped-query k/v are passed unrepeated, and the tap expands them. The capture and ablation site is the same as a hand-placed tap: right before `c_proj` or `o_proj`. The taps hold no parameters, so `state_dict()` is unchanged.

Tested on GPT-2 and Llama (RoPE + GQA), with both the sdpa and eager base implementations:
* With the adapter attached and nothing probing, logits are **bit-identical**. `detach()` restores the original implementation.
* Exported attention rows match HF's own eager `output_attentions`.
* Ablated probabilities match an independent pre-hook on `c_proj`/`o_proj` that zeroes one head's slice.
* A GPT-2 with dropout, attention dropout included, trains to **bit-identical** weights with and without the adapter and recorder.
* Mistral with `sliding_window` shorter than the prompt **raises** instead of recording a wrong row, because the tap's `row @ v` check catches the non-causal softmax.

Not supported: encoder-decoder models, GPT-2's `reorder_and_upcast_attn`, and models whose softmax isn't plain causal over the passed `scaling` (sliding windows, soft-capping, sinks). The last group is refused, not recorded wrongly.

[`examples/hf_gpt2_recall.py`](examples/hf_gpt2_recall.py) trains a stock `GPT2LMHeadModel` (2 layers × 4 heads, d=64) on the same recall task, with `transformers.Trainer` and the callback. The model code is not edited. Measured on seed 0, 1,500 steps, held-out accuracy on all 3,000 sequences:

| config | held-out | dashboard |
|---|---|---|
| stock `initializer_range=0.02`, tied embeddings, lr 1e-3 | 35.7% (stuck on the 36.1% "copy a random context label" plateau) | [`replays/hf_gpt2_stock_init_dashboard.html`](replays/hf_gpt2_stock_init_dashboard.html) |
| same, lr 3e-3 | 35.8% | |
| same, 4,000 steps | 36.1% | |
| untied embeddings | 35.4% | |
| **`initializer_range=0.1`** (the example's default) | **99.8%**, with ≥99% on the monitor subset from step 170 | [`replays/hf_gpt2_init0.1_dashboard.html`](replays/hf_gpt2_init0.1_dashboard.html) |

Training took 48–55 s for 1,500 steps on one CPU thread, recording included. The dashboards make the difference visible: the stock run's held-out curve stays on the chance line, and its layer-1 heads never move attention onto the answer. The 0.1 run also shows a late instability around step 1,320, with a loss spike, a dip in probe probability, and L0H1/L0H3 becoming measurably important. Each config was run once, on one seed.

### TransformerLens 4 (`TransformerBridge`): TL's own hook points

```python
from transformer_lens.model_bridge import TransformerBridge
from circuitreel.integrations.transformer_lens import attach
model = TransformerBridge.boot_native(cfg)      # or TransformerBridge.boot_transformers(name)
adapter = attach(model)
rec = Recorder(model, prompts, targets, every=10, taps=adapter.taps)
```

TransformerLens 4.0 replaced `HookedTransformer` with `TransformerBridge`.
* **What it hooks:** each layer's `hook_q`, `hook_k`, `hook_v` and `hook_z`. `hook_z` is the per-head output right before W<sub>O</sub>, which is circuitreel's capture and ablation site, so nothing in the model is patched. Rotary models use `hook_rot_q`/`hook_rot_k`.
* **How:** the adapter registers plain forward hooks on those hook points. Like TL's own hook wrapper, it applies each point's `hook_conversion`, so heads are laid out exactly as TL defines them. When nothing is probing, the hooks store nothing and return immediately.
* **Alongside your own hooks:** TL's `reset_hooks` leaves the adapter's hooks alone, and your `run_with_hooks` and `run_with_cache` calls keep working.
* **Wiring:** the taps go to the `Recorder` through `taps=`, because TL's bridge manages its own attributes.

Tests (`tests/test_transformer_lens.py`) use TransformerLens itself as the reference:
* rows are checked against `hook_pattern`;
* zero and mean ablation of every head, and zero ablation of whole layers, are checked against TL's `run_with_hooks` editing `hook_z`, with means from `run_with_cache`;
* logits are bit-identical with the adapter attached but idle, after probing, and after `detach()`;
* a training run is bit-identical with and without the adapter and recorder.

[`examples/tl_recall.py`](examples/tl_recall.py) trains a TL-native 2-layer × 4-head model on the recall task, measured on seed 0 on test-host in 50.6 s. It reaches 100% held-out accuracy, with ≥99% on the monitor subset from step 230. At step 1500, in logit margin (baseline +9.28), its top-2 answer-attending heads cost −3.77 together against −2.48 summed, with a layer-matched control at −1.94. That is mildly more than additive, the same pattern as the hand-written model.

### nanoGPT / minGPT: your `model.py`, unmodified

```python
from model import GPT, GPTConfig                    # karpathy/nanoGPT model.py as you copied it
from circuitreel.integrations.nanogpt import attach
model = GPT(GPTConfig(...))
adapter = attach(model)
rec = Recorder(model, prompts, targets, every=10, taps=adapter.taps)
```

nanoGPT's `CausalSelfAttention` computes q, k and v with one fused `c_attn`, then merges heads right before `c_proj`. `attach` adds two hooks per attention module:
* a forward hook on `c_attn` that keeps q|k|v for the current pass;
* a pre-hook on `c_proj` that splits its input back into heads, passes it through an `AttentionTap`, and merges it again.

Both act only while a probe is running. Attention modules are found by shape (`c_attn` from n_embd to 3·n_embd, plus `c_proj`, `n_head` and `n_embd`), so the MLP's `c_proj` is never mistaken for attention. Both nanoGPT paths work: fused `scaled_dot_product_attention` and the manual softmax.

Tests (`tests/test_nanogpt.py`) run against an **unmodified copy of upstream `model.py`**, vendored under `tests/third_party/nanogpt/` with its MIT licence:
* rows are checked against nanoGPT's own probabilities, captured where they enter `attn_dropout`;
* zero and mean ablation of every head are checked against independent `c_proj` pre-hooks, on both attention paths;
* logits are bit-identical with the adapter attached but idle, after probing, and after `detach()`;
* training with 0.2 dropout and nanoGPT's own `configure_optimizers` is bit-identical with and without recording.

[`examples/nanogpt_recall.py`](examples/nanogpt_recall.py) trains nanoGPT on the recall task (`--model-py` points at your file). Measured on seed 0 over 1,500 steps, on test-host:

| init | held-out accuracy (all 3,000) |
|---|---|
| nanoGPT's own (normal, std 0.02) | 36.1%, on the copy-a-context-label plateau, like stock-initialised GPT-2 above |
| std 0.1 (`--init-std`, the example's default) | **99.7%**, with ≥99% on the monitor subset from step 580 |

At step 1500 of the std-0.1 run, in logit margin (baseline +9.56), the top-2 answer-attending heads cost −2.92 together against −2.26 summed, with a layer-matched control at −2.53. Here the group is **not** distinguishable from the control: in this nanoGPT model the work is spread more evenly across layer 1.

### nanochat: `gpt.py` unmodified, grouped-query and sliding-window attention

```python
from nanochat.gpt import GPT, GPTConfig
from circuitreel.integrations.nanochat import attach
model = GPT(config); model.init_weights()          # or a loaded checkpoint
adapter = attach(model)
rec = Recorder(model, prompts, targets, every=100, taps=adapter.taps)   # the uncompiled model
```

nanochat's attention applies rotary embeddings, QK-norm and value embeddings inside `forward`, so hooks on its projections can't see the q/k the scores really use. `attach` therefore wraps `flash_attn.flash_attn_func`, the one call that receives them, on the namespace `gpt.py` imported. That works for both FA3 and the SDPA fallback. A forward pre-hook on each attention module says which layer is running. Only while a probe is running, the wrapper passes the output, the exact q/k/v (`n_kv_head` grouped heads, unrepeated), the `1/sqrt(head_dim)` scale and the layer's sliding window (`window_pattern`, e.g. `"SSSL"`) to an `AttentionTap`. Captures and ablations are per query head, at the input of `c_proj`.

A probe that runs with a KV cache, or a layer that reaches `c_proj` without calling `flash_attn_func`, raises instead of recording nothing. Pass the uncompiled model (nanochat's `orig_model`) to the `Recorder`; recording under `torch.compile` has not been tested.

**Demo: nanochat learns recall on one CPU thread.** [`examples/nanochat_recall.py`](examples/nanochat_recall.py) trains nanochat's `GPT` on the associative-recall task (below): 2 layers, 4 query heads sharing 2 key/value heads, d=64, nanochat's own `init_weights()`, AdamW lr 3e-3, batch 128, 1,500 steps, recorded every 10 steps. It uses the vendored copy, or `--nanochat-dir` for your checkout. Measured on cpu-test-vm (one thread of a shared 4-vCPU VM), three seeds, held-out accuracy on all 3,000 sequences:

| seed | held-out | ≥99% on the monitor subset from step | wall-clock incl. recording | mean-ablate layer 0 / layer 1 (Δ margin) | top-2 answer heads together | layer-matched random pair | smear off (held-out) |
|---|---|---|---|---|---|---|---|
| 0 | **100.0%** | 200 | 34 s | −21.2 / +0.03 | −14.5 (L0H2, L0H0) | −0.56 | 32.5% |
| 1 | **100.0%** | 150 | 36 s | −28.3 / −0.13 | −11.5 (L0H0, L0H1) | −1.73 | 31.8% |
| 2 | **100.0%** | 190 | 38 s | −32.5 / −0.31 | −9.0 (L0H2, L0H3) | −1.50 | 36.9% |

Unlike the nanoGPT and GPT-2 demos, which needed a larger init (std 0.1) to escape the 36% "copy a random context label" plateau, nanochat learns from its own init. **The dashboard shows the circuit sitting entirely in layer 0.** Ablating layer 1 barely moves the margin, and the two answer-attending layer-0 heads together cost far more than a random pair from the same layer. In a plain transformer, one attention layer cannot find "the label after key A", because that needs a previous-token step first. nanochat's **smear** gate supplies that step by mixing each token's predecessor embedding into it before attention. [`scripts/nanochat_smear_check.py`](scripts/nanochat_smear_check.py) confirms this causally: with `smear_lambda` set to 0 on the trained model, held-out accuracy falls from 100% to 32–37%, back to the copy-a-label plateau. The pair of top heads differs between seeds, sometimes sharing a key/value head and sometimes not. The dashboard is [`replays/nanochat_recall_dashboard.html`](replays/nanochat_recall_dashboard.html) (seed 0); [`docs/nanochat-walkthrough.md`](docs/nanochat-walkthrough.md) walks through it panel by panel. At this size probing every 10 steps costs about 20% of training time, and the Recorder warns about it.

nanochat's FA3 path: with `kernels` ≥ 0.18, nanochat's loader silently falls back to SDPA ([karpathy/nanochat#902](https://github.com/karpathy/nanochat/issues/902)).

**Recording a real `base_train` run.** [`scripts/nanochat_real_run/`](scripts/nanochat_real_run/) patches nanochat's own `scripts/base_train.py` in four places (`patch_base_train.py`): `attach(orig_model)` before `torch.compile`, a `Recorder` on `orig_model`, `rec.after_step` after the optimizer step, and the export at the end. `CR_MODE=full` records with `probes=10, focus_k=32`. Validated on one H100 (depth 12, 1,680 steps, bf16, FA3, `torch.compile`; [plan and results](docs/nanochat-real-run-plan.md)):
* In deterministic mode, training with the adapter attached, and with probing, is **bit-identical** to training without it.
* No extra graph breaks or recompiles.
* Each head's ablation matches an independent hook within 4.8e-5 nats.
* Probing cost **1.6%** of training time.

The recording shows induction heads forming. On prompts whose answer is about 600 tokens back, only the long-window layers attend to it, as nanochat's sliding windows require. [Dashboard and replay](https://github.com/j-asefa/circuitreel/releases/tag/nanochat-d12-real-run-2026-11-21) (47 MB each, release assets).

Tests (`tests/test_nanochat.py`) run against **unmodified nanochat files**, vendored under `tests/third_party/nanochat/` with their MIT licence:
* rows match an explicit reference (causal, windowed, query head `h` reading kv head `h // (n_head/n_kv_head)`) for 1, 2 and 4 kv heads, with nanochat's own windows and with a 2-token window that masks most of the prompt; the reference itself reproduces nanochat's attention output;
* zero and mean ablation of every head, and a group, match independent `c_proj` pre-hooks;
* logits are bit-identical with the adapter attached but idle, and `detach()` restores `flash_attn_func`;
* AdamW training is bit-identical with and without recording;
* an adapter that ignored the window would be refused by the tap's `row @ v` check (checked by breaking it on purpose), as are KV-cache probes and layers that bypass `flash_attn_func`.

The tests run on CPU in float32 (they pin `NANOCHAT_DTYPE=float32`, since nanochat picks bf16 whenever CUDA is present). bf16 nanochat on an H100 is measured in the low-precision table above, through nanochat's SDPA fallback. Its FA3 path has not been run.

### Unsloth: ablations inside its fast attention (`apply_o`)

Unsloth replaces the Hugging Face attention forward, so the HF adapter never sees it. Its Llama-family fast forward merges heads and calls `self.apply_o(self, X)` before the output projection; the adapter wraps that function. Queries and keys stay inside Unsloth's kernel, so this adapter records **interventions only, no attention rows**.

```python
from unsloth import FastLanguageModel
from circuitreel.integrations.unsloth import attach

model, tok = FastLanguageModel.from_pretrained(...)
model = FastLanguageModel.get_peft_model(model, ...)
adapter = attach(model)                          # after get_peft_model
rec = adapter.recorder(prompts, targets, total_steps=steps)
# ... rec.after_step(step, loss) after each optimiser step; rec.export(...)
```

**Attention rows for an Unsloth-trained adapter.** The Unsloth adapter cannot record attention, but a spool written during Unsloth training can be probed by a plain transformers + PEFT copy of the same base model with `hf_attention.attach`, which can. It was accepted with no code change on Qwen3-0.6B and agreed with the Unsloth prober in 99.6% of 4,132 cells ([results](docs/multitoken-mlp-real-run.md)); per-prompt values differ more than the averages, so compare averages.

To take the probes off the training clock, write snapshots during training and probe them in a second copy of the model:

```python
from circuitreel.integrations.unsloth import attach, snapshot_writer

# training script: no attach, no Recorder
snap = snapshot_writer(model, "runs/x/spool", total_steps=steps)      # after get_peft_model
# ... snap.after_step(step, loss) after each optimiser step; snap.close()

# afterwards (one GPU), or with follow=True from another GPU or machine while it trains
worker, tok = FastLanguageModel.from_pretrained(...)                  # built exactly like the trainer's model
worker = FastLanguageModel.get_peft_model(worker, ...)
attach(worker).probe_spool("runs/x/spool", prompts, targets, out_dir="runs/x")   # run.json + dashboard.html
```

The snapshot schedule matches the recorder's default, and a test on the CPU stand-in requires `probe_spool` to reproduce the in-loop record exactly. On a real Qwen3-0.6B fine-tune the same code path, called directly, gave a record identical to the in-loop one with training 1.0% slower than no circuitreel at all ([results](docs/snapshot-streaming-measurements.md)); the helper itself has not been run on a GPU.

The defaults keep probing cheap as models grow: 10 probes per run plus step 0; every head at step 0 and at the last step; in between, the layers plus the 32 heads that mattered most at the latest full probe (`focus_k=32`). `focus_k=None` measures every head at every probe. Guards raise instead of recording nothing: each probe forward must pass every layer's `apply_o` exactly once (Unsloth's inference and KV-cache paths skip it), and the wrapper must still be installed (Unsloth reassigns `apply_o` itself).

Measured on one H100 with unsloth 2026.11.9 (`docs/unsloth-spike-plan.md`, Qwen3-0.6B LoRA unless stated):

* Training with the wrapper attached, and with probes every 10 steps, was bit-identical to training without it (deterministic mode, 50 steps).
* Zero-ablation effects for all 448 heads match an `o_proj` pre-hook exactly (bf16), and match stock HF + `hf_attention.attach` with the LoRA merged to within 4.3e-4 nats in fp32.
* bf16 limits precision: on a trained LoRA, single-head effects in bf16 differ from fp32 by a median of about 0.4 nats and up to about 2. Treat smaller differences as noise.
* 4-bit QLoRA (Unsloth's `*-unsloth-bnb-4bit` bases, Qwen3-0.6B and 8B): training with the wrapper and with probing was bit-identical, and ablations match an `o_proj` pre-hook exactly. Quantisation changes the model itself: on 0.6B, 90 of 448 heads' effects differ by more than 0.5 nats from the same LoRA on the unquantised base.
* On Qwen3-8B, single-head effects are small but measurable: with 91–120 prompts per capability, the largest were 0.07–1.27 nats, with bootstrap confidence intervals excluding 0. With 24 prompts they are hard to read. Windows of layers that include layer 0 dominate any layer-level view.
* Gradient attribution (AtP) at the same site ranks most heads like real ablation (Spearman 0.84–0.96) but misses some of the most important ones, on both models, so circuitreel uses real ablation.
* With the defaults, probing a 2,000-step run (batch 16 × 512) cost 7.7% of training wall-clock; the recorder reported 7.4%. A full probe of every head costs about 30 training steps on both Qwen3-0.6B and Qwen3-8B; a layers + top-32 probe about 4 (0.6B) and 2 (8B).

The recorder warns once when probing exceeds `cost_budget` (default 10% of training wall-clock) and stores the cost in the record (`probe.cost`). Demo record: `replays/qwen3_unsloth_forgetting_focus_dashboard.html`, an SST-2 LoRA whose probe prompts test facts, sums and in-context copying. It shows which heads the fine-tune changed for those capabilities. It does not judge LoRA quality. With the larger probe set (`circuitreel.probes`, 78–120 prompts per capability) across five seeds, the changes that held in every run were: layer 0 becoming much less necessary for facts, L0H3 mattering much more for sums, and layers 16–23 mattering more for copying. Five control runs with shuffled labels (no sentiment learned) showed every one of these changes too, so they come from fine-tuning on this text, not from the sentiment task. Compare runs and controls with `circuitreel changes runs*.json --control controls*.json`. A change counts as replicated when `circuitreel stats` detects it with the same sign in every run. Its mean over runs gets a 95% t-interval, and the difference from the control runs gets a 95% Welch interval. On those ten runs, 95 zero-ablation changes replicated and 7 were beyond the control, about the 5 that chance alone gives at 95%, so the output lists them as candidates to test again. `--threshold 2` reproduces the fixed-threshold rule used above.

Zero ablation and activation patching answer different questions. Zero ablation finds heads the model cannot run without (here L2H6 and L1H5); patching from a corrupted twin (`Recorder(corrupted_prompts=...)`, twins included in `circuitreel.probes`) finds heads that carry the specific fact, number or word (here L20H13, L11H9, L21H8). Probing 286 prompts with zero, mean and patch costs about 40% of training wall-clock at five probes per run on Qwen3-0.6B, so use the large set for evaluation runs, not every fine-tune.

### Real pretrained GPT-2 (124M, 12 layers × 12 heads)

```bash
python examples/hf_gpt2_pretrained_recall.py        # downloads `gpt2` once; ~23 min on 4 CPU threads on test-host
pytest -q tests/test_pretrained_gpt2.py             # runs once the weights are cached
```

**Checks on the real weights** (`tests/test_pretrained_gpt2.py`):
* All **144** recorded attention rows match transformers' own eager `output_attentions`.
* Spot-checked ablations match an independent `c_proj` pre-hook.
* Attaching the adapter leaves logits bit-identical, and so does detaching it.
* **Literature sanity check:** on repeated random-token sequences, the five heads circuitreel ranks highest by induction attention are L5H5 (0.94), L7H10 (0.94), L6H9 (0.88), L5H1 (0.87) and L7H2 (0.75). That is exactly the set of GPT-2-small induction heads reported in the interpretability literature. On the same sequences, the largest measured single-head drops come from L7H6, L11H0, L5H9, L5H5 and L0H0. So only one induction head is individually decisive, which is consistent with known redundancy.

**Fine-tuning run** (seed 0; 80 steps; lr 1e-5, at which the task takes about 20 steps instead of about 4 at 1e-4; batch 32; recorded every 2 steps; all 144 heads; 6 probe prompts; mean-ablation reference of 63 held-out sequences). Dashboard: [`replays/gpt2_pretrained_dashboard.html`](replays/gpt2_pretrained_dashboard.html).

| measured | value |
|---|---|
| held-out accuracy, all 3,000 sequences | **43.3%** for pretrained GPT-2 at step 0 (above the 36.1% copy-a-context-label chance), **100.0%** after 80 steps |
| held-out, 600-sequence monitor subset | 72% at step 2, 91% at step 4, 97.8% at step 6, ≥99.7% from step 8, 100% from step 20 |
| confidence on the probes | P(target) is already 0.98 by step 20, and log P is −0.0002 by step 40, but the logit margin keeps growing: +2.6 at step 10, +5.4 at 20, +9.6 at 40, **+11.5 at 80** |
| strongest attention onto the answer | step 0: L5H5 (0.80). By step 80: L7H10 0.99, L6H9 0.99, L5H5 0.96, L9H9 0.85, L5H1 0.84, L7H2 0.83. Fine-tuning sharpens the pretrained induction heads rather than building new ones |
| **do the induction heads share the work?** | **Yes.** At step 80 the four heads attending most to the answer (L7H10, L6H9, L5H5, L9H9) cost **−3.41** of margin when mean-ablated together. That compares with −0.42 for the sum of their individual effects and −0.21 for a layer-matched random control. The effect builds over training: together against summed, it is −0.48 vs −0.47 at step 10 (additive), −2.00 vs −1.28 at step 20, −1.69 vs −0.75 at step 40, and −3.41 vs −0.42 at step 80. Zero ablation shows the same at step 80 (−4.64 together, −0.90 summed, −0.65 control). The group's membership changed 9 times, at steps 4, 6, 8, 12, 14, 18, 32, 60 and 76, and the dashboard marks each change. The large step-80 value follows the step-76 change, when L9H9 replaced L5H1. With fixed members L7H10, L6H9, L5H5 and L5H1 (steps 34–74), the joint effect was −0.82 to −1.73, against −0.88 to +0.29 summed and −0.35 to +0.33 for the control: smaller, but more than additive throughout |
| single heads at step 80 (Δ margin) | mean ablation ranks L11H8 (−2.95) and L9H9 (−0.66) first. Zero ablation ranks L0H7 (−1.43) and L7H6 (−1.21) first, so **the two ablation methods disagree** about which single heads matter. Whole layers (mean): L11 −3.06 and L9 −0.50, while ablating L7 or L5 *raises* the margin (+0.65, +0.45) |
| saturation | measured in P, every single-head effect at step 80 is below 1.3e-4, and in log P it is ≈0 as well. Only the margin still resolves them. This is why the dashboard measures causal effects in margin |
| largest single-head drop, in P | L11H0 at step 10, mean P(target) over prompts 0.761 → 0.617 (Δ −0.144). That head mostly attends to position 0, so the attention view and the causal view disagree there |
| wall time | 1,389.6 s on test-host, 4 CPU threads, for 80 steps with 41 probes. Each probe ran 316 interventions (144 heads × 2 kinds, 12 layers × 2, top-4 and control × 2), about 30 s per probe. The first version, with single-head zero ablation only, took 704.9 s. The record is 8.1 MB |

Training was unchanged by the richer recording. Average training loss and every attention row and top-1 prediction match the first GPT-2 run exactly. One seed and 6 probe prompts.

`ablation_batch` (default 16) runs that many interventions in one forward pass. Each copy of the probe batch carries exactly one intervention, so every measurement is still independent. A test checks that the results equal one-pass-per-head. On GPT-2 it cut a 144-head probe from 24.3 s to 8.7 s. For large vocabularies, pass `decode=` instead of `vocab=`, and the record stores only the token strings it uses (`token_strings`). With more than 16 heads, the dashboard draws dense per-layer heatmaps and, for the attention grids, the 12 heads with the largest measured effect at any step. The replay shows one layer at a time.

### Trainer callbacks: one argument instead of editing the loop

```python
from circuitreel.integrations.hf import HFCircuitreelCallback
Trainer(model=model, args=args, train_dataset=ds,
        callbacks=[HFCircuitreelCallback(prompts, targets, every=10, out_dir="runs/x")]).train()

from circuitreel.integrations.lightning import LightningCircuitreelCallback
L.Trainer(max_steps=..., callbacks=[LightningCircuitreelCallback(prompts, targets, every=10, out_dir="runs/x")]).fit(module, loader)
```

Both write the live `run.json` (so `circuitreel serve runs/x` works during training), plus `dashboard.html` and `replay.html` at the end. Steps are optimiser steps: `state.global_step` and `trainer.global_step`, so gradient accumulation is respected.

* **Hugging Face:** the Trainer logs the loss *after* `on_step_end`, so the callback attaches it then, via `Recorder.record_loss`. The loss is attached only when a logging step lands on a sampled step.
* **Lightning:** the recorder probes the LightningModule by default; pass `model=lambda m: m.net` to probe a submodule.
* **The model still needs capture points:** either a hand-placed `AttentionTap`, or `attach(model)` for stock transformers models (above).

Tested against the real libraries: wandb 0.31.2 (offline), trackio 0.45.1, tensorboard 2.21.0, transformers 5.23.0 with accelerate 1.16.0, and lightning 2.6.6. The tracker tests check that the logged values equal an independent recomputation from the exported record. The trainer tests train twice, with and without the callback, and require **bit-identical weights**. Lightning is tested with and without gradient accumulation.

## The demo: associative recall

Each sequence is `k1 v1 k2 v2 … kn vn kq` with `n ∈ {2,3,4}`. Keys are distinct letters `A–H`, labels are distinct digits `0–9`, both randomly assigned, and `kq` is one of the keys chosen at random. The model must output the label that followed `kq` earlier. Because pairs and query positions are random, neither memorising `A → 7` nor copying a fixed position works. Loss is computed only on the answer.

* Held-out set: 3,000 sequences (1,000 per `n`) drawn from a separate seed. Together with the probe prompts they are **rejected from the training stream**.
* Probe prompts: `A 7 B 3 A` plus 5 seeded random prompts covering n=2..4.
* Model: 2-layer pre-LN causal transformer, 4 heads per layer, d_model=64, vocab 18, AdamW at 1e-3, batch 128.
* Two chance baselines are reported: guessing a uniform label (10%), and copying a random label from the context (1/n, which is 36.1% averaged over the held-out mix). The second is the relevant one.

### Measured results (seed 0, the delivered replay)

| | value |
|---|---|
| training time, 1500 steps incl. probing | **30.0 s measured** on test-host, with probing 6.6 s of it. At each of the 151 recorded steps, probing covers 36 interventions: 8 heads, 2 layers and the top-2 group plus its control, each as zero and as mean ablation. It also covers the mean-reference pass, a 600-sequence held-out evaluation and live record writes. 1 torch thread on an 8-vCPU AMD EPYC 9554P KVM guest, torch 2.15.0+cpu, Python 3.12, shared with other workloads. Earlier versions measured 31.9 s with 2.75 s of probing (single-head zero ablation only, no evaluation hook) |
| recorded | 151 steps (0, 10, …, 1500) × 6 prompts × 8 heads |
| held-out accuracy | **100.0%** for each of n=2, 3 and 4 (3,000 sequences). Chance: 10% uniform, 36.1% random context label |
| probe prompts at step 1500 | all 6 predicted correctly, P(target) between 0.9993 and 0.9995 |
| other seeds (not recorded, same config) | seed 1: 100.0%, seed 2: 100.0% held-out |

What the dashboard and replay show, all read from the record:
* Held-out accuracy (600-sequence subset) goes from 3.2% at step 0 to 36% at step 40, then **stays between 34% and 40% from step 40 to step 170**. That matches the 36.1% chance of copying a random label from the context. It then climbs from step 180 (45.8%) to 99.8% at step 230 and 100% from step 240. The model appears to first learn "answer with some label from the prompt" and only later "answer with the right one".
* Adding the evaluation hook and live writes left every recorded observation and loss **identical** to the earlier run without them.
* For `A 7 B 3 A`, P(7) rises from 0.082 at step 0 to 0.58 at step 150, dips to 0.46 at step 200 and reaches 0.98 at step 250.
* At **step 150**, disabling **L1H3** dropped P(7) from **0.581 to 0.278** (Δ −0.303). Disabling L0H1 at the same step *raised* it to 0.944 (Δ +0.363).
* By **step 1500** no single-head ablation moves P(7) on this prompt by more than 0.0022. All four layer-1 heads put 0.92–0.98 of their attention on position 1 (the `7`). The original replay recorded only single-head ablations, so it could not test whether those heads share the work. Across all 6 prompts at step 1500, the largest single-head effect is 0.091 (L0H2 on `G 8 B 4 C 0 C`, 0.999 → 0.908).

**Group ablations answer that question** (same run, same seed, recorded again with the v2 metrics; training is unchanged). Effects are averaged over the 6 probe prompts. Mean ablation uses 63 other held-out sequences as the reference. The control is 2 random heads from the same layers.

**In logit margin** (what the dashboard shows):

| step | baseline margin | top-2 answer-attending heads, together | sum of their individual effects | layer-matched control |
|---|---|---|---|---|
| 100 (learning) | +0.35 | −1.03 (L0H1, L1H1) | −1.00 | +0.26 |
| 150 | −0.44 | −1.02 | −0.88 | −0.31 |
| 1500, mean ablation | +9.21 | **−5.05** (L1H3, L1H1) | −2.70 | −2.18 |
| 1500, zero ablation | +9.21 | −4.21 | −2.47 | −1.60 |

While the circuit forms, the heads' effects add up. After training, the pair's joint effect is about **1.9×** the sum of its parts. But each head matters on its own, and so does the control pair.

**A correction to the log-P reading of the same data.** In log P, step 1500 reads very differently: −0.479 together, against −0.002 summed and −0.002 for the control. That looks like "each head is irrelevant alone, but together they matter", and an earlier version of this README said so. It is a saturation artifact. At P ≈ 0.9994, log P barely moves until an ablation knocks the model below near-certainty, so a joint ablation looks dramatically more than additive. The margin doesn't squash this way, which is why the dashboard now measures causal effects in margin.

The "Do heads share the work?" panel jumps at step 330. **That jump is a change of membership, not a sudden change in the model:**
* the top-2 group switches from L1H3+L1H2 to L1H3+L1H1 at that step, and the panel marks such changes with dotted lines.

This comes from one seed and 6 probe prompts.
* Six probe prompts illustrate the result; they are not evidence for it. The held-out numbers are the evidence.

## Run format

For the planted-fault SkyPilot experiment, see [completion and fleet monitoring](scripts/planted_fault/README.md).

The format is documented in [`docs/FORMAT.md`](docs/FORMAT.md). It is versioned JSON (`circuitreel.run` v2; v1 records are upgraded automatically) that another trainer can emit and another dashboard can read. Missing observations are `null`, which is distinct from a measured `0.0`. Shapes and identifiers are validated on export.

## Tests

```bash
pytest -q                                                    # 97 tests: about 22 min on cpu-test-vm (scripts/remote-test.sh), 11 min of that in test_pretrained_gpt2.py; 81 s on a Hyperbolic H100 VM (scripts/gpu-run.sh). Integration tests skip if a library is absent
CIRCUITREEL_REPLAY=replays/assoc_recall_demo.html pytest -q tests/test_viewer_browser.py   # check the delivered replay
```

* `test_exported_attention_row_matches_explicit_reference`: compares exported rows with a hand-written, loop-based masked softmax computed from independently hooked q/k, and with the model's own materialised probabilities. Checks token order, length and normalisation.
* `test_attention_row_masks_future_positions`: every query position; future keys are exactly 0.
* `test_ablated_probability_matches_direct_reference_and_baseline_returns`: compares against an independent `forward_pre_hook` that zeroes the head's slice of the output-projection input, and checks that logits after probing are bit-identical to logits before.
* `test_probing_does_not_change_training_trajectory`: two 12-step runs with dropout 0.2 and identical data. One probes at every step, and also between `backward()` and `step()`, where it asserts `.grad` is unchanged. Weights and Adam state must be **bit-identical**.
* `test_cleanup_on_exception`: a failure injected during an ablation pass. Taps must be disarmed, train mode and RNG restored, and parameters unchanged.
* `test_tap_fast_path_and_reconstruction_guard`: a deliberately wrong `scale` is caught.
* `test_format.py`: the validator rejects 10 kinds of malformed record; `null` ≠ 0; the HTML is self-contained and safe against `</script>` in token strings.
* `test_pretrained_gpt2.py`: real GPT-2 weights, covering all 144 rows against HF, ablations against an independent hook, and the published induction heads recovered. Skipped if the weights are not cached.
* `test_nanogpt.py`: the nanoGPT adapter against an unmodified upstream `model.py`, on both attention paths, plus bit-identical training.
* `test_gqa.py`: grouped-query attention through a hand-placed tap (nanochat-style: rotary, QK-norm, SDPA `enable_gqa`) with 1, 2 and 4 kv heads: rows against loop-based references, per-query-head effects, and refusal of any other head grouping.
* `test_lowp_tolerance.py`: bf16 and fp16 models are recorded (hand-placed tap with a materialised softmax, HF Llama with GQA under sdpa and eager), float32's tolerance is unchanged, and in low precision a wrong scale and a dropped sliding window still raise.
* `test_nanochat.py`: the nanochat adapter against unmodified upstream files: rows with nanochat's and with short sliding windows, ablations, bit-identical training, and refusal of KV-cache probes and of layers that bypass `flash_attn_func`.
* `test_transformer_lens.py`: the TransformerLens 4 adapter against TL's own `hook_pattern`, `run_with_hooks` and `run_with_cache`, plus bit-identical training.
* `test_hf_adapter.py`: the stock-model adapter on GPT-2 and Llama (sdpa and eager bases): transparency, rows against HF `output_attentions`, ablations against an independent pre-hook, bit-identical training, and refusal on a sliding window.
* `test_offline.py`: `circuitreel.watch` and `circuitreel probe` on a LoRA fine-tune (bit-identical training, the rebuilt model equals the trained one, a wrong base model is refused), probe-file checks, and the packaged agent skill.
* `test_checkpoints.py`: `circuitreel probe --checkpoints` on directories written by a real `Trainer`: the same record as `watch` + `probe` for one run (answers-only and full, `save_only_model` on and off), required precision flags, step 0, stopped runs, and refusals.
* `test_integrations.py`: tracker sinks against real W&B (offline), Trackio and TensorBoard, and the HF Trainer and Lightning callbacks with bit-identical weights.
* `test_dashboard_browser.py`: the static dashboard has **zero** input elements, its KPIs, per-prompt probabilities and heatmap cells match the record, and it makes no network requests. A live test serves a run over HTTP while the recorder advances it, and checks that the open page follows it from "step 0 of 4" to "finished" without a reload.
* `test_viewer_browser.py`: headless Chromium opens the replay via `file://`. It scrubs, switches prompt and head, toggles ablation, presses the keyboard, clicks the chart and reloads, and compares every displayed number with the record. It also asserts there are no console errors and no non-`file://` requests.

## Layout

```
src/circuitreel/   tap.py (model-side), recorder.py, snapshots.py, offline.py (watch + probe), checks.py (check), cost.py (cost), retention.py, stopping.py, checkpoints.py (probe --checkpoints), stats.py, format.py, export.py, serve.py, cli.py, viewer/ (dashboard + replay), skill/ (SKILL.md + reference/)
                   integrations/ (trackers.py: W&B, Trackio, TensorBoard; hf.py; lightning.py; hf_attention.py; transformer_lens.py; nanogpt.py; nanochat.py)
examples/          assoc_recall/{task,model,train}.py, minimal_integration.py, hf_gpt2_recall.py, hf_gpt2_pretrained_recall.py, tl_recall.py, nanogpt_recall.py, nanochat_recall.py
tests/             tiny_model.py (independent model) + tests
replays/           assoc_recall_demo.html (+ .run.json, training log), per-integration dashboards (nanochat_recall_*, gpt2_pretrained_*, ...)
docs/FORMAT.md
```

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
[Results and reproducible benchmark](docs/probe-only-followup.md).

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
