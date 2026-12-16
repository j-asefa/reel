# Integrations

## Integrations

These are optional extras. The core package stays torch-only, and each library is imported only when you use it.

```bash
pip install -e '.[integrations]'      # or one of: [wandb] [trackio] [mlflow] [tensorboard] [hf] [lightning] [transformer-lens]
```

### Experiment trackers: send the causal panel to the tracker you already use

```python
from circuitreel.integrations import WandbSink, TrackioSink, MlflowSink, TensorBoardSink

wandb.init(project="my-project")                       # or trackio.init(...), mlflow.start_run(), or a SummaryWriter
rec = Recorder(model, prompts, targets, every=10, sinks=[WandbSink()])   # TrackioSink(), MlflowSink(), TensorBoardSink("runs/tb")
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
| `MlflowSink` | `log_batch` on the run's id, so it still writes after the run was ended | `run.json` and the HTML files as artifacts under `circuitreel/` |
| `TensorBoardSink` | `add_scalar` per metric | file paths as a text summary (TensorBoard cannot embed HTML) |

`MlflowSink` needs a database-backed store or a tracking server, which is what MLflow 3 asks for by default. Its
older folder-of-files store cannot hold both `circuitreel/max_attention_logit` and
`circuitreel/max_attention_logit/L1H3`, and fails on the second.

Trackers only store and plot these numbers. The measurement, with its isolation guarantee, stays in the recorder. The demo can send to any of them:

```bash
python examples/assoc_recall/train.py --config demo --tracker tensorboard --tracker trackio   # or --tracker wandb
trackio show --project circuitreel
```

### The record of a fine-tune, in the tracker the run already logs to

`circuitreel.watch` keeps a record of a fine-tune on disk. With its default `trackers="auto"` it also sends the
parts a tracker can hold to every tracker the training process already has a run open in: Weights & Biases,
MLflow or Trackio, usually opened by the Trainer's own `report_to`. Nothing names a sink:

```python
args = TrainingArguments(..., report_to=["mlflow"])     # or "wandb", "trackio": whatever you use already
trainer = Trainer(model=model, args=args, train_dataset=data)
circuitreel.watch(trainer, "runs/x")                    # the record goes into the same tracker run as the loss
trainer.train()
```

It is sent once the first training batch has been seen, so a fault in the inputs shows in the tracker in the
first seconds of the run, and again when the run ends.

| What | W&B | MLflow | Trackio |
|---|---|---|---|
| State (`running`, `finished`, `aborted`), run id, code commit and modified files, frozen-weights fingerprint, host, rental | summary values and a `circuitreel` config section | tags `circuitreel.state`, `circuitreel.git_commit`, ... | in the Markdown report |
| Input checks: each warning and note, and each rule that could not be applied | a table, `circuitreel/input_check_warnings` in the summary, and **one alert per warning** | tag `circuitreel.input_check_warnings` (the ids, or `none`), `circuitreel/record.md` | **one alert per warning**, which is what an agent polling Trackio reads |
| A run that ended without finishing | summary state `aborted` | tag `circuitreel.state=aborted` | **an `error` alert**: Trackio raises none of its own when a process dies |
| Counts: warnings, notes, rules not checked, share of the first batch the loss scores, examples with no target, last step | summary | metrics | metrics |
| The whole record as JSON | | `circuitreel/record.json` | |

**No training data is sent.** The record holds counts and messages. The token ids and text that
`watch(batch="full")` keeps stay in `first_batch.json` and `dataset_scan.json` on disk.

Sending happens inside the training process, at the first step and at the end, and waits for the tracker as the
Trainer's own reporting does. It reads the record from disk and puts Python's, NumPy's and torch's random state
back afterwards. A run reporting to MLflow ended with bit-identical weights with the record sent and with
`trackers="off"`; that comparison was not made for W&B or Trackio.

`trackers="off"` sends nothing. `trackers=[MlflowSink(run_id=...)]` names the trackers yourself. A tracker that
fails is a warning and never stops training. Which tracker runs they were is kept in the spool's `trackers.json`.

To send a run afterwards, from any machine that has the run directory and the tracker's credentials:

```bash
circuitreel track runs/x                                        # again, to the tracker runs it was logging to
circuitreel track runs/x --to mlflow --tracking-uri http://mlflow.lab:5000 --project fine-tunes
circuitreel track runs/x --to wandb --project fine-tunes        # or --to trackio --project fine-tunes
```

With `--to` and no `--run-id` a new tracker run is started and the rows the trainer logged (loss, learning rate,
your own `log_metrics`) are sent with the record, for a run that trained where the tracker could not be reached.
With `--run-id` the record is added to that tracker run. Whoever launched the run can add a section of their
own: `send_record(run_dir, extra={"reel": {"scalars": {"cost_usd": 0.32}, "tags": {"provider": "lambda"}}})` logs
`reel/cost_usd` and `reel.provider` beside the rest.

Tested against the real libraries (`tests/test_tracker_record.py`): a LoRA fine-tune with a planted fault, trained
by the Hugging Face Trainer reporting to MLflow (a SQLite store), W&B (offline) and Trackio (local), with `watch`
at its defaults. Not tested: a W&B server or a hosted Trackio Space, since the tests have no account, and whether
a W&B alert sent from an offline run is delivered when the run is synced.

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

[`examples/hf_gpt2_recall.py`](../examples/hf_gpt2_recall.py) trains a stock `GPT2LMHeadModel` (2 layers × 4 heads, d=64) on the same recall task, with `transformers.Trainer` and the callback. The model code is not edited. Measured on seed 0, 1,500 steps, held-out accuracy on all 3,000 sequences:

| config | held-out | dashboard |
|---|---|---|
| stock `initializer_range=0.02`, tied embeddings, lr 1e-3 | 35.7% (stuck on the 36.1% "copy a random context label" plateau) | [`replays/hf_gpt2_stock_init_dashboard.html`](../replays/hf_gpt2_stock_init_dashboard.html) |
| same, lr 3e-3 | 35.8% | |
| same, 4,000 steps | 36.1% | |
| untied embeddings | 35.4% | |
| **`initializer_range=0.1`** (the example's default) | **99.8%**, with ≥99% on the monitor subset from step 170 | [`replays/hf_gpt2_init0.1_dashboard.html`](../replays/hf_gpt2_init0.1_dashboard.html) |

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

[`examples/tl_recall.py`](../examples/tl_recall.py) trains a TL-native 2-layer × 4-head model on the recall task, measured on seed 0 on a 4-vCPU Linux VM in 50.6 s. It reaches 100% held-out accuracy, with ≥99% on the monitor subset from step 230. At step 1500, in logit margin (baseline +9.28), its top-2 answer-attending heads cost −3.77 together against −2.48 summed, with a layer-matched control at −1.94. That is mildly more than additive, the same pattern as the hand-written model.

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

[`examples/nanogpt_recall.py`](../examples/nanogpt_recall.py) trains nanoGPT on the recall task (`--model-py` points at your file). Measured on seed 0 over 1,500 steps, on a 4-vCPU Linux VM:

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

**Demo: nanochat learns recall on one CPU thread.** [`examples/nanochat_recall.py`](../examples/nanochat_recall.py) trains nanochat's `GPT` on the associative-recall task (below): 2 layers, 4 query heads sharing 2 key/value heads, d=64, nanochat's own `init_weights()`, AdamW lr 3e-3, batch 128, 1,500 steps, recorded every 10 steps. It uses the vendored copy, or `--nanochat-dir` for your checkout. Measured on a CPU test VM (one thread of a shared 4-vCPU VM), three seeds, held-out accuracy on all 3,000 sequences:

| seed | held-out | ≥99% on the monitor subset from step | wall-clock incl. recording | mean-ablate layer 0 / layer 1 (Δ margin) | top-2 answer heads together | layer-matched random pair | smear off (held-out) |
|---|---|---|---|---|---|---|---|
| 0 | **100.0%** | 200 | 34 s | −21.2 / +0.03 | −14.5 (L0H2, L0H0) | −0.56 | 32.5% |
| 1 | **100.0%** | 150 | 36 s | −28.3 / −0.13 | −11.5 (L0H0, L0H1) | −1.73 | 31.8% |
| 2 | **100.0%** | 190 | 38 s | −32.5 / −0.31 | −9.0 (L0H2, L0H3) | −1.50 | 36.9% |

Unlike the nanoGPT and GPT-2 demos, which needed a larger init (std 0.1) to escape the 36% "copy a random context label" plateau, nanochat learns from its own init. **The dashboard shows the circuit sitting entirely in layer 0.** Ablating layer 1 barely moves the margin, and the two answer-attending layer-0 heads together cost far more than a random pair from the same layer. In a plain transformer, one attention layer cannot find "the label after key A", because that needs a previous-token step first. nanochat's **smear** gate supplies that step by mixing each token's predecessor embedding into it before attention. [`scripts/nanochat_smear_check.py`](../scripts/nanochat_smear_check.py) confirms this causally: with `smear_lambda` set to 0 on the trained model, held-out accuracy falls from 100% to 32–37%, back to the copy-a-label plateau. The pair of top heads differs between seeds, sometimes sharing a key/value head and sometimes not. The dashboard is [`replays/nanochat_recall_dashboard.html`](../replays/nanochat_recall_dashboard.html) (seed 0); [`docs/nanochat-walkthrough.md`](nanochat-walkthrough.md) walks through it panel by panel. At this size probing every 10 steps costs about 20% of training time, and the Recorder warns about it.

nanochat's FA3 path: with `kernels` ≥ 0.18, nanochat's loader silently falls back to SDPA ([karpathy/nanochat#902](https://github.com/karpathy/nanochat/issues/902)).

**Recording a real `base_train` run.** [`scripts/nanochat_real_run/`](https://github.com/j-asefa/em-weight-localization/blob/main/scripts/nanochat_real_run/) patches nanochat's own `scripts/base_train.py` in four places (`patch_base_train.py`): `attach(orig_model)` before `torch.compile`, a `Recorder` on `orig_model`, `rec.after_step` after the optimizer step, and the export at the end. `CR_MODE=full` records with `probes=10, focus_k=32`. Validated on one H100 (depth 12, 1,680 steps, bf16, FA3, `torch.compile`; [plan and results](nanochat-real-run-plan.md)):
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

**Attention rows for an Unsloth-trained adapter.** The Unsloth adapter cannot record attention, but a spool written during Unsloth training can be probed by a plain transformers + PEFT copy of the same base model with `hf_attention.attach`, which can. It was accepted with no code change on Qwen3-0.6B and agreed with the Unsloth prober in 99.6% of 4,132 cells ([results](multitoken-mlp-real-run.md)); per-prompt values differ more than the averages, so compare averages.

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

The snapshot schedule matches the recorder's default, and a test on the CPU stand-in requires `probe_spool` to reproduce the in-loop record exactly. On a real Qwen3-0.6B fine-tune the same code path, called directly, gave a record identical to the in-loop one with training 1.0% slower than no circuitreel at all ([results](snapshot-streaming-measurements.md)); the helper itself has not been run on a GPU.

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
python examples/hf_gpt2_pretrained_recall.py        # downloads `gpt2` once; ~23 min on 4 CPU threads on a 4-vCPU Linux VM
pytest -q tests/test_pretrained_gpt2.py             # runs once the weights are cached
```

**Checks on the real weights** (`tests/test_pretrained_gpt2.py`):
* All **144** recorded attention rows match transformers' own eager `output_attentions`.
* Spot-checked ablations match an independent `c_proj` pre-hook.
* Attaching the adapter leaves logits bit-identical, and so does detaching it.
* **Literature sanity check:** on repeated random-token sequences, the five heads circuitreel ranks highest by induction attention are L5H5 (0.94), L7H10 (0.94), L6H9 (0.88), L5H1 (0.87) and L7H2 (0.75). That is exactly the set of GPT-2-small induction heads reported in the interpretability literature. On the same sequences, the largest measured single-head drops come from L7H6, L11H0, L5H9, L5H5 and L0H0. So only one induction head is individually decisive, which is consistent with known redundancy.

**Fine-tuning run** (seed 0; 80 steps; lr 1e-5, at which the task takes about 20 steps instead of about 4 at 1e-4; batch 32; recorded every 2 steps; all 144 heads; 6 probe prompts; mean-ablation reference of 63 held-out sequences). Dashboard: [`replays/gpt2_pretrained_dashboard.html`](../replays/gpt2_pretrained_dashboard.html).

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
| wall time | 1,389.6 s on a 4-vCPU Linux VM, 4 CPU threads, for 80 steps with 41 probes. Each probe ran 316 interventions (144 heads × 2 kinds, 12 layers × 2, top-4 and control × 2), about 30 s per probe. The first version, with single-head zero ablation only, took 704.9 s. The record is 8.1 MB |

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
