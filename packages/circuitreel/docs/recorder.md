# The recorder: attention, interventions and what is checked

## Inside the model: the recorder

circuitreel began as a local-first debugger for transformers you train or fine-tune yourself, and that recorder is all still here. It records which attention heads a prediction depends on while the model trains, and it **refuses to record numbers it cannot check**.

**No silent failure.** Interpretability tooling can return plausible numbers from the wrong place: a hook that is accepted but never fires, a missing mask, the wrong attention scale, keys read before rotary embeddings. circuitreel rebuilds every recorded attention row from the exact q, k, scale and sliding window the model used. It then checks that `row @ v` reproduces the model's own head output. If it doesn't, the recorder raises instead of drawing a picture. The adapters also raise when a probe reaches a layer by a path they can't see, such as a KV cache or attention that bypasses the hooked call. The tolerance follows the dtype: 1e-4 in float32, the attention kernel's own rounding error in bf16/fp16. That was measured on GPT-2, SmolLM2, Qwen3 and nanochat, on CPU and on an H100 ([details](#what-the-recorder-does-at-a-sampled-step)). Correct runs stay at least 4× under the limit; a 10% scale error or a dropped window raises.

It works with a one-line tap in your own model, stock Hugging Face transformers (GPT-2, Llama, Qwen, Mistral-style), TransformerLens 4, nanoGPT, nanochat and Unsloth (ablations only), without editing their model code. You attach a recorder to your training loop; a small model trains on a laptop CPU. While it trains you can **watch a live, read-only dashboard**. When it finishes you get **one HTML file** that anyone can open offline to see how the model learned:

* how the probability of the expected next token changed across optimiser steps;
* which earlier tokens the final query attended to, per layer and head, at each recorded step;
* what happened to it, at every recorded step, when heads were knocked out. That covers each head alone, each whole layer, and the heads attending most to the answer together against a layer-matched random control. Heads are replaced by zero or by their mean output. The effect is measured in log P and in the logit margin, which is the target logit minus the best other logit. The margin keeps measuring confidence after P reaches 1, where P and even log P go flat. These are **measured** counterfactuals, not estimates.

Delivered examples:
* [`replays/assoc_recall_dashboard.html`](../replays/assoc_recall_dashboard.html): the **monitoring dashboard**. It has no controls; every prompt, head and recorded step is visible at once.
* [`replays/assoc_recall_demo.html`](../replays/assoc_recall_demo.html): the interactive replay, for drilling into a single step, prompt and head.
* [`replays/nanochat_recall_dashboard.html`](../replays/nanochat_recall_dashboard.html) and [`replays/nanochat_recall_replay.html`](../replays/nanochat_recall_replay.html): an unmodified nanochat model learning recall in 35 s on one CPU thread. **Walkthrough: [Watching nanochat learn: textbook circuits, tested in 35 seconds on a laptop](nanochat-walkthrough.md)**: known mechanisms (with references), shown and causally tested on nanochat.

Both open directly from disk; they need no server and no network.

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

[`examples/minimal_integration.py`](../examples/minimal_integration.py) shows the same thing end to end for a different model that writes its own softmax attention. It does not import the demo.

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
               # or, for any two models of the same shape: base_model=original_model
```

1. **Direct logit attribution** (`direct=`) records, for every head, its contribution to the logit margin along the direct path only: output projection, final norm with its statistics frozen at the unablated run, unembedding. It reads the baseline pass, so it adds no forward passes through the model; on the demo it added 0.8 s to 6.9 s of probing (a 4-vCPU Linux VM, one thread). Two checks run at every probe: the norm output times the unembedding must reproduce the model's own margin, and the frozen norm must reproduce the real norm's output. A model with logit soft-capping, or a wrong norm or unembedding, fails the first check. LayerNorm, RMSNorm and no norm are recognised. The nanoGPT, Hugging Face and Unsloth adapters build the readout for you (`adapter.direct()`); the nanochat adapter does not, because nanochat soft-caps its logits. The Unsloth adapter's `recorder()` records it by default and falls back with a warning if the readout cannot be verified. Unsloth applies the final norm without calling the module, so that adapter reads the final residual from the last decoder layer (`resid_from=`). With no final norm, a last-layer head's direct contribution equals its measured zero ablation on the same pair of logits, and a test checks exactly that.
2. **Activation patching** (`corrupted_prompts=`) adds the `patch` interventions: a head's output is replaced by its output on the twin prompt, at every position. Zero and mean ablation remove everything a head does; patching removes only what differs between the prompt and its twin. Each added kind costs as many intervention passes as zero ablation does.
3. **Base-model patching** (`base_context=`) adds the `base` interventions for fine-tuning: a head's output is replaced by the base model's output for that head on the same prompt, so the effect is what fine-tuning changed in what reaches that position. It does not say where training put the change: the substituted output was computed from the other model's earlier layers. On eight pairs of fine-tunes, four heads' outputs moved 52% to 71% of the gap between the models and the same heads' weights moved 0% to 5% ([results](https://github.com/j-asefa/em-weight-localization/blob/main/scripts/sycophant_check/RESULTS.md)). For where a fine-tune put a behaviour, use `circuitreel swap`. **Any second model can be the source:** `base_model=other` takes the outputs from another model with the same parameter names and shapes (a full fine-tune's starting model, another fine-tune, a downloaded checkpoint). The two models exchange their weights for the source pass and get their own back exactly, so nothing is copied and a 7B pair needs no third copy in memory; models of different shapes are refused. The replaced quantity is what a head computes before its output projection, as with TransformerLens's `hook_z`: a difference in the head's output projection itself is weights, and the patch does not carry it (a test shows both cases). `circuitreel swap HOST DONOR --outputs` prints this beside the weight transplant for the same heads, groups and controls. **Attention patterns** (`base_patterns=True`, `swap --patterns`) add the `base_pattern` interventions: a head runs with the pattern it has in the other model on the same prompt and with this model's own values. Before any pattern is patched the tap checks that this model's own pattern times its values reproduces the head's output at every position, and raises otherwise. **Positions** (`patch_positions="last"` or a list, `swap --positions last`) limit patch, base and pattern interventions to those token positions, negative ones counted from the end of the prompt; zero and mean ablation always act everywhere. On a GPT-2 small fine-tune ([the IOI check](https://github.com/j-asefa/em-weight-localization/blob/main/scripts/ioi_corruption/RESULTS.md), 26 heads, 300 prompts) one `swap` call gave 63.26% of the gap by output and 64.64% by pattern, the figures of that study's hand-written patches to four digits, and 62.81% by output at the last position, the figure two plain hooks give; it took 36 seconds on an A10. `swap --parts` adds each whole part of the model moved by itself (all attention, all MLPs, norms, embeddings) and each group's query-key and value-output weights separately; on the two GPT-2 fine-tunes it gave the twelve shares of the hand-written study to four digits in 2.3 seconds. `swap` also reports accuracy for every row, and with those options the command alone reproduced the committed numbers of two published-result checks, GPT-2 small and Llama-7B, to the last digit ([results](https://github.com/j-asefa/em-weight-localization/blob/main/scripts/one_command_check/RESULTS.md)). The recorder checks after every use that the context left `requires_grad` flags and eval mode as it found them. Run on a real Qwen3-0.6B LoRA fine-tune on both the Unsloth and the transformers + PEFT stack ([results](base-patching-real-run.md)): the context reproduced the base model's logits exactly, left the trainable weights untouched, and at step 0 patching the base outputs back changed nothing. That last result needed two fixes for bf16, both now in the recorder: effects are measured against an untouched copy in the same pass, and patch sources are computed in a pass of the same size. Which layers a fine-tune changed differed between three runs, so use several seeds before reading one.

In a fresh demo run (seed 0, `runs/demo-seed0`, not the delivered replay) at step 1500, mean ablation of `L0H2` costs 2.81 logits of margin, while its direct effect is 0.03 and patching it from the twin costs 0.02: it matters, but through later layers and independently of which answer is present. `L1H1` and `L1H3` are the reverse: mean ablation costs 1.06 and 1.64, patching from the twin costs 5.98 and 6.09, so they carry the answer itself.

**Steps that follow the answer.** `Recorder(..., adaptive=0.2)` also probes between the scheduled steps whenever the probe prompts' mean margin has moved by that much since the last probe (`adaptive_metric="logprob"` for log P), so a change that falls between two scheduled steps is recorded while it happens. The check is one untouched forward pass of the probe prompts every `adaptive_every` steps, isolated like a probe; `adaptive_max` caps the extra probes. The record lists the added steps and what the checks cost (`probe.adaptive`). A test trains with dropout with and without it and requires identical weights and optimiser state.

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

The Recorder finds the taps and adds `mlp_L<layer>` to every recorded kind; the dashboard gains an "MLP layers over training" panel. For stock Hugging Face models `hf_attention.attach(model, mlp=True)` adds them with a forward hook, and `nanogpt.attach(model, mlp=True)` returns them as `adapter.mlp_taps`. It is one intervention per layer and kind, so the cost is small next to the heads. With `base_context` this separates what a fine-tune changed in a layer's MLP from what it changed in its attention: a test changes one MLP's weights and requires the base effect to show on that MLP alone. The Unsloth adapter has them too (`attach(model, mlp=True)`). On a real Qwen3-0.6B Unsloth fine-tune ([results](multitoken-mlp-real-run.md)) the MLP taps were exact at step 0, agreed with a plain transformers + PEFT prober on the same weights in 616 of 616 cells, and in that one run the largest contributions to forgetting two-token facts were MLP layers, not attention layers. **Not done:** direct attribution for MLPs, and a check that all components add up to the model's output.

**Answers of several tokens, and foils.** A target can be a sequence of token ids, and each prompt can name a wrong continuation to contrast with:

```python
rec = Recorder(model, prompts, targets=[[412, 9, 77], [5]],       # a three-token answer and a one-token answer
               foils=[[412, 3], None], every=10)                   # optional, per prompt
```

A multi-token answer is scored teacher-forced: `logprob` is the log-probability of the whole answer given the prompt. With a foil, `margin` is log P(answer) − log P(foil), which is the natural measure for preference pairs and for "right answer against a specific wrong one"; without one it is the answer's tokens against the best other token at each position. Every intervention kind works, including patching, where the corrupted twin is followed by the same answer tokens. A multi-token foil doubles the forward passes. Each of these is checked in the tests against a reference that runs the model directly, and the log-probability of a three-token answer is checked against the sum of three single-token probes. `forward_fn` must return logits at every position for multi-token answers (nanoGPT called without targets returns only the last one and is refused). Direct attribution needs single-token answers and foils. On a real Unsloth fine-tune the recorded log-probability of 16 two-token answers matched a separate computation to 0.00004, and the margin of the trained sentiment label against the other label rose from 0.91 to 4.95 logits ([results](multitoken-mlp-real-run.md)). Probe files for `circuitreel probe` take the same: a `target` of several tokens (or `target_ids`) and a `foil` (or `foil_ids`); direct attribution is then left out for the run, with a note.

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
* **Three checks raise instead of recording.** A fingerprint of the frozen weights must match the trainer's, each snapshot must hold exactly the model's trainable parameters, and only files renamed into place are read. The fingerprint samples each frozen tensor; it catches a different base model, revision or precision, and is not a hash of every weight. The fingerprint is a hash of the exact values at the ends of every frozen tensor, read on the CPU, so the same weights give the same fingerprint on a CUDA GPU, an Apple GPU and a CPU (`base_fingerprint_bytes` in `spool.json`); a run recorded before it existed is checked by the older sum it carries.
* **Syncing a live spool.** Publish snapshots and `spool.json` by copying to a temporary file on the destination filesystem, then renaming it into place, as the writer does. Do not overwrite those live files in place. The index may arrive before its snapshot files; a following prober waits for them.
* **Cost.** On one H100 with LoRA r=16, the clone that blocks training took 2.8 ms on Qwen3-0.6B (a 40 MB snapshot) and 3.8 ms on Qwen3-8B (175 MB) ([measurements](snapshot-streaming-measurements.md)). A test trains once with an in-loop recorder and once with snapshots probed afterwards in a separately built model and requires identical records and bit-identical trained weights.
* **On a real fine-tune** (Qwen3-0.6B, Unsloth, [results](snapshot-streaming-measurements.md)): with the trainer on one GPU and a prober following on another, training took 1.0% longer than with no circuitreel at all, the prober finished each probe 0.7–0.8 s after its snapshot was taken, and its record was identical to the in-loop record of the same run in every value. On a different machine (one H200), two prober processes on the same spool differed by up to 0.25 logits in a baseline while one process was exactly repeatable. The cause was PyTorch's cuDNN attention in cuDNN 9.24; cuDNN 9.28.1.4 or a non-cuDNN attention backend made processes agree ([measurements](cross-process-repro.md)). On a new machine, run `circuitreel preflight` before relying on per-prompt agreement. A float32 prober for an Unsloth-trained adapter does not work yet.

**How attention is obtained.** The row is *reconstructed* from the exact `q`, `k` and `scale` the model passed to the tap: `softmax(q_t·k_j·scale)` over `j ≤ t`. This lets models that use fused `scaled_dot_product_attention` keep doing so; no dense attention matrix is ever built on training batches. When the tap is not armed it costs one attribute check. If you pass `v`, the tap checks that `row @ v` reproduces the model's real head output and raises if it doesn't. A wrong `scale`, a different mask or the wrong tensors therefore fail loudly instead of silently producing a plausible picture.

**bfloat16 and float16.** In float32 the check's tolerance is 1e-4. A low-precision kernel rounds its scores, its probabilities before `P @ V` and its output, so a correct bf16 head output differs from the float32 reconstruction by more than that. Qwen3-0.6B in bf16 differs by up to 2.15e-3, so the fixed tolerance refused every bf16 model. For bf16/fp16 inputs the tolerance per head is `1e-4 + u·max|v|·(4 + 2·max|score|)`, where `u` is the unit roundoff (2⁻⁸ for bf16, 2⁻¹¹ for fp16). That is the size of those rounding errors, not a tuned constant. Measured with [`scripts/calibrate_lowp_tolerance.py`](../scripts/calibrate_lowp_tolerance.py) on CPU (a CPU test VM), as the worst err/tolerance over every head of 3 prompts:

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

**Multi-GPU (`torchrun`, DDP, nanochat's distributed optimizer).** Construct the `Recorder` and call `after_step` on **every** rank. Under an initialised `torch.distributed` group (`distributed="auto"`, the default), each probe's intervention passes are shared round-robin across the ranks and gathered. Rank 0 broadcasts the plan (interventions, chosen groups, mean-ablation values), so the record is exactly what a single process records, and probe time divides by the number of GPUs. Only rank 0 writes files and calls sinks. Weights must be replicated on every rank (DDP, or nanochat's `DistMuonAdamW`), because ranks run different numbers of forward passes during a probe. With DDP, give the `Recorder` the unwrapped `model.module`. `tests/test_distributed.py` checks this with 2 and 3 CPU ranks: the shared record equals the single-process one, and data-parallel training with probing is bit-identical to training without it. Validation on 8 H100s: [`docs/nanochat-multigpu-plan.md`](nanochat-multigpu-plan.md).

**Why not `torch-module-monitor`?** I read `tml-tuebingen/torch-module-monitor`. Its `monitor_scaled_dot_product_attention` sees Q/K/V and per-head outputs, but its storage `flatten()`s each logged tensor and aggregates with a mean. That throws away exactly the token-level structure this tool needs. It also has no intervention mechanism, and it applies attention dropout with `train=True` when it recomputes weights. A 30-line explicit tap that both captures and ablates at one known site turned out to be simpler and easier to check.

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

## Run format

For the planted-fault SkyPilot experiment, see [completion and fleet monitoring](../scripts/planted_fault/README.md).

The format is documented in [`docs/FORMAT.md`](FORMAT.md). It is versioned JSON (`circuitreel.run` v2; v1 records are upgraded automatically) that another trainer can emit and another dashboard can read. Missing observations are `null`, which is distinct from a measured `0.0`. Shapes and identifiers are validated on export.
