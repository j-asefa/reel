# circuitreel

**Measured interpretability across training.** circuitreel records which attention heads a prediction depends on, at steps through a training or fine-tuning run, by intervening on the model and measuring what changes. It refuses to record a number it cannot check against the model's own forward pass.

**Scope.** circuitreel is one of three packages in this repository
([how they divide](../../docs/architecture.md)). It owns everything about the model and the run: recording,
training templates (`circuitreel.templates`), tracker integrations, checks, probing, analysis and export. It installs and runs alone, and
knows nothing about renting machines or about the reel server.

It runs on your own model with a one-line tap, on stock Hugging Face transformers, TransformerLens 4, nanoGPT, nanochat and Unsloth, without editing their model code. The result is a portable record and one HTML file anyone can open offline.

## Why use it

* **Every recorded number is checked.** Each attention row is rebuilt from the exact q, k, scale and window the model used, and `row @ v` must reproduce the model's own head output. A hook that never fires, a missing mask, a wrong scale or a path the adapter cannot see raises an error instead of drawing a plausible picture.
* **Causal measurements with verdicts.** Zero and mean ablation, activation patching against a corrupted prompt, swapping a head's output with the same head in the base model or in another fine-tune, swapping heads' or MLP neurons' weights between two models to see where a fine-tune put a behaviour (`circuitreel swap`; this is weight patching, after [Sun et al. 2026](https://arxiv.org/abs/2604.13694)), and direct logit attribution: per head, per layer, per window of layers and for groups you name. Every effect gets a bootstrap interval over prompts, a paired noise floor and a verdict (`detected`, `small`, `uncertain`, `within_noise`).
* **The whole trajectory, without touching training.** During training circuitreel only snapshots the trainable weights, in milliseconds, and training ends with bit-identical weights. A second copy of the model replays the snapshots afterwards, or live from another GPU. It can also read the checkpoints a Hugging Face `Trainer` already saved.
* **Replication is part of the tool.** `circuitreel changes` keeps the head-level changes that repeat across seeds and are absent from a control run. `circuitreel preflight` tells you whether two processes on a machine give identical records before you compare anything.
* **A record of the run itself.** For fine-tunes it keeps what the weights cannot give back: the first batch as the model received it, the positions the loss grades, the settings and a scan of the training set. Input checks read those, and two generated-reply checks say what the fine-tune cost the base model and whether it still stops. The record also goes into the tracker the run already logs to (Weights & Biases, MLflow or Trackio): its state, the code's commit, and an alert for each input-check warning ([how](docs/integrations.md)).
* **Readable by agents.** `circuitreel skill --install` installs a skill that tells a coding agent how to set this up, what each verdict means and what may be reported from it.

A worked example of the kind of question it answers, including a result of our own that it overturned: [where a fine-tune put a behaviour, by weight and not by output, on eight pairs of models](https://github.com/j-asefa/em-weight-localization/blob/main/scripts/sycophant_check/RESULTS.md). The same check on a published result at full size: [on Llama-7B and two fine-tunes, the heads a cross-model patch names carry the improvement out, and their weights carry none of it](https://github.com/j-asefa/em-weight-localization/blob/main/scripts/cmap_check/RESULTS.md).

## Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch   # or your usual torch install
pip install -e .                 # the recorder and exporter (depends only on torch)
pip install -e '.[peft]'         # fine-tuning with the Trainer, TRL or Unsloth
```

## Fine-tuning: one line, then one command

```python
import circuitreel
circuitreel.watch(trainer, "runs/x")        # after the trainer is built, before trainer.train()
```

```bash
circuitreel check runs/x                    # once training has started: is the run being fed what you think? no GPU
circuitreel probe runs/x                    # after training: probe answers at every snapshot, retention, stopping
circuitreel probe runs/x --full             # interventions on the same snapshots, with verdicts
circuitreel serve runs/x                    # the dashboard as a local web page
```

Any recorded step opens in the tool you already use: `circuitreel checkpoint runs/x --step N --out DIR` writes a plain model folder, and `bridge_at("runs/x", step)` gives a TransformerLens model, live while the run trains.

No training record? `circuitreel probe --checkpoints OUTPUT_DIR` reads a Trainer's saved LoRA checkpoints, and `circuitreel cost BASE EDITED` compares any edited model, merge or adapter with its base. Details: [docs/fine-tuning.md](docs/fine-tuning.md).

## Before training: a dry run

```bash
circuitreel dry-run --model HuggingFaceTB/SmolLM2-135M-Instruct --data train.jsonl --steps 300
```

It loads only the tokenizer and lays the data out exactly as the `lora` template will (both read it through
`circuitreel.templates.rows`). It prints the first rows with the graded part, whether each ends on a token
generation stops on, the input checks, row lengths against `--max-length`, and how many times the steps go over
the data. It exits 1 when it finds a problem; `--json` gives the same as one object.

With `--probes probes.jsonl` it also says how many of the probe rows are in the training data. The same
comparison for any two files, such as a training set and an evaluation set of your own:

```bash
circuitreel overlap train.jsonl heldout.jsonl     # exit 1 if any held-out row is in the training data
```

It counts rows with the same text once case and spacing are ignored, and rows that share at least 80% of their
three-word runs with one training row. A score on such rows measures recall and errs towards good news.
Paraphrases are not found, so none found is not a statement that nothing leaked.

## After training: what it says, and a file to take away

```bash
circuitreel replies runs/x                                   # the run's probe prompts, first step against last
circuitreel replies runs/x --prompt "Review: Dull.\nSentiment:"
circuitreel checkpoint runs/x --out out/model --gguf q8_0    # the merged model, and one GGUF file
```

`circuitreel probe` also asks four of the run's probe prompts at every snapshot and writes `replies.json` as it
goes (`--no-replies` turns that off), so a probe that follows a run shows what the model says while it trains.
`replies` generates greedily at two recorded steps and writes `replies.json`; the probe's numbers are
teacher-forced, this is what a person would read. `--gguf` runs llama.cpp's own `convert_hf_to_gguf.py` on the
merged model (set `LLAMA_CPP_DIR` to a llama.cpp checkout); it writes f16, q8_0, bf16 or f32, and a 4-bit file
is then made with llama.cpp's `llama-quantize`.

## Is the folder you saved the model you trained?

```bash
circuitreel reload out/adapter                 # an adapter or a model folder, from anywhere
circuitreel reload out/model --run runs/x      # and against the run it was written from
```

`circuitreel checkpoint --out` now does this itself after writing, and exits 1 if the folder is not the run's
model. It loads the folder with the plain calls anyone would use, not with circuitreel's own loader, and compares
next-token logits on a few texts: against the base (exactly the same means the folder changes nothing, the
reported case of an adapter whose weights the loader skipped) and against the run at that step. It also compares
the folder's tokenizer with the base's, its fast version with its slow one, and its chat template with the base's.
A GGUF file made from the folder, and a server's own settings, are not checked.

## Your own training loop

One line in each attention module, three in the loop:

```python
from circuitreel import AttentionTap, Recorder

y = self.tap(y, q, k, v)                    # in attention, where per-head outputs exist (self.tap = AttentionTap(layer, n_heads))

rec = Recorder(model, prompts=probe_ids, targets=probe_targets, every=10, heads="all")
for step in range(1, n_steps + 1):
    loss = ...; opt.zero_grad(); loss.backward(); opt.step()
    rec.after_step(step, loss=loss)
rec.export("run.json", dashboard="dashboard.html", html="replay.html")
```

For a stock Hugging Face model there is nothing to edit:

```python
from circuitreel.integrations.hf_attention import attach
adapter = attach(model)                     # GPT-2, Llama, Qwen, Mistral-style decoders
```

What the recorder measures and checks at each step: [docs/recorder.md](docs/recorder.md). Every integration: [docs/integrations.md](docs/integrations.md).

## Try it

```bash
python examples/assoc_recall/train.py --config demo --seed 0     # about half a minute on one CPU thread
circuitreel serve runs/demo-seed0 --port 8040                    # watch it live
circuitreel stats runs/demo-seed0/run.json --min-effect 0.1      # a verdict for every recorded effect
```

Delivered examples open straight from disk, with no server and no network:

* [`replays/assoc_recall_dashboard.html`](replays/assoc_recall_dashboard.html): the monitoring dashboard for a small model learning recall.
* [`replays/assoc_recall_demo.html`](replays/assoc_recall_demo.html): the interactive replay, for one step, prompt and head at a time. Beside the selected prompt's effect it shows the same effect across all probe prompts, with its interval and verdict.
* [Watching nanochat learn](docs/nanochat-walkthrough.md): textbook circuits shown and causally tested on an unmodified nanochat model in 35 seconds on a laptop.

## Documentation

| | |
|---|---|
| [docs/recorder.md](docs/recorder.md) | What is recorded and checked at a sampled step, the tap, the dashboard, the run format |
| [docs/integrations.md](docs/integrations.md) | Hugging Face, TransformerLens 4, nanoGPT, nanochat, Unsloth, pretrained GPT-2, trainer callbacks, experiment trackers |
| [docs/fine-tuning.md](docs/fine-tuning.md) | `watch`, the records, `check`, `probe`, `cost`, probing saved checkpoints, probe prompts |
| [docs/demo.md](docs/demo.md) | The associative-recall demo and its measured results |
| [docs/FORMAT.md](docs/FORMAT.md) | The run record |
| [docs/cross-process-repro.md](docs/cross-process-repro.md) | Reproducibility across processes, GPUs and torch builds |
| [docs/attached-adapter.md](docs/attached-adapter.md) | Measuring on a LoRA fine-tune without merging it: masks on the adapter, pasting head outputs, whose weights computed them; rating generated answers blind |
| [docs/experiment-checks.md](docs/experiment-checks.md) | `inspect` (what a model or adapter is), what a low-precision merge loses, and `conditions` (were an experiment's conditions run alike) |
| [docs/development.md](docs/development.md) | Tests and repository layout |
| [docs/evidence.md](docs/evidence.md) | What has been tested, and the limits |

## Limits

circuitreel reports measurements, not explanations: an effect says an answer depends on a part of the model, not what that part computes, and one run is one sample. The studies behind each claim here, what they did not cover and what the tool has not been shown to do are in [docs/evidence.md](docs/evidence.md).
