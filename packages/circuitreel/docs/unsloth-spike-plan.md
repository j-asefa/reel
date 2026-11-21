# Unsloth spike: per-head ablations on Qwen3-0.6B (2026-11-21: all four bars pass with the owner's restatements and the focus default)

Written 2026-11-21 before the run. The pass/fail bars below are fixed before any GPU time,
so the result can't move them.

## Question

Can circuitreel measure per-head causal effects inside an Unsloth LoRA run? The spike is
one GPU day and doubles as circuitreel's first CUDA validation. It answers this by wrapping
`apply_o` and running ablations only, with no attention rows. A full Unsloth adapter gets
built only if the go bars below all pass.

## What Unsloth's code says

Read on `main` on 2026-11-21. The latest release is `v0.1.922-beta` (2026-11-20). The spike
pins one version and re-reads these lines at that tag before writing any code.

- `unsloth/models/qwen3.py`, `Qwen3Attention_fast_forward` merges heads to
  `(B, T, n_heads*head_dim)` and calls `getattr(self, "apply_o", original_apply_o)(self, attn_output)`.
  That call is circuitreel's ablation site: per-head outputs just before `o_proj`.
- The fast inference path (`Qwen3Attention_fast_forward_inference`, and the KV-cache decode
  path) calls `fast_linear_forward(self.o_proj, ...)` directly and **skips `apply_o`**. A probe
  that goes through `FastLanguageModel.for_inference` or `use_cache=True` would ablate
  nothing, and every head would look unimportant.
- Unsloth itself reassigns `apply_o`: `patch_peft_model` sets `apply_lora_o`, and other
  paths restore `original_apply_o` (`llama.py` around lines 3725, 4737 and 5818). A wrapper
  installed at the wrong moment gets silently replaced.
- Q and K stay inside `run_attention` (`utils/attention_dispatch.py`), so attention rows are
  out of scope for this spike.

Qwen3-0.6B (`config.json`): 28 layers, 16 query heads, 8 key/value heads (GQA), head_dim 128,
hidden 1024, no sliding window, bfloat16.

## Guards that replace the `row @ v` check

With no attention rows, the tap's reconstruction check is not available. The wrapper gets
these guards instead:

1. **Call counting.** Each probe pass counts `apply_o` calls per layer. If any layer has the
   wrong count, the probe raises. This catches both the inference-path bypass and a
   replaced wrapper.
2. **Install after PEFT.** The wrapper is installed after `get_peft_model` and wraps
   whatever `apply_o` is current at that moment, `apply_lora_o` or `original_apply_o`. Guard 1
   re-checks this on every probe.
3. **Probe through the training forward.** Probes run in `eval()` with `use_cache=False`,
   never through `for_inference`. The recorder refuses a model that has been switched to
   inference mode.

## Schedule (one GPU day)

| hours | step | output |
|---|---|---|
| 0–1 | **CUDA validation with the existing HF adapter**, no Unsloth. Stock Qwen3-0.6B through `hf_attention.attach`. | Logits bit-identical with the adapter attached and not probing. Attention rows match eager `output_attentions`. Ablations match an `o_proj` pre-hook. The CUDA RNG fork leaves training unchanged. |
| 1–3 | `apply_o` wrapper and guards. | Prototype in `scripts/` or `examples/`, not yet in `src/`. |
| 3–5 | Go/no-go measurements (below). | Numbers in a results table. |
| 5–7 | Forgetting-probe demo, only if the go bars pass. | Dashboard HTML in `replays/`. |
| 7–8 | Write-up. | This file, updated with results and the decision. |

## Go/no-go bars (all four must pass)

1. **Transparent.** With the wrapper attached and nothing probing, a 50-step LoRA run gives
   the same per-step loss as a run without the wrapper. If the kernels are deterministic
   (same seed, `torch.use_deterministic_algorithms(True)`), "the same" means bit-identical.
   If they aren't, it means within the spread of two runs without the wrapper, measured first.
2. **Probing doesn't change training.** A run with probes every 10 steps ends with the same
   LoRA weights and loss curve as one without probes, under the same standard as bar 1.
3. **Correct.** Zero-ablation log-prob effects for all 448 heads, on the probe prompts, are
   compared with stock HF Qwen3 plus `hf_attention.attach` using the same LoRA merged into
   the weights. Let δ₀ be the largest gap in baseline log-prob between the two stacks with
   nothing ablated. Pass if every head's effect differs by at most `max(2·δ₀, 0.02)` nats,
   and the call-count guard never fires.
4. **Cost.** Probe wall-clock is at most 10% of training wall-clock at the chosen sampling
   interval and head set. Ablating all 448 heads on every probe is probably too heavy. The
   spike measures the cost of all heads, then the cost of 28 per-layer group ablations plus
   the top-k heads, and reports which configuration fits under 10%.

If bar 1, 2 or 3 fails, stop: write down what broke and don't build the adapter. If only bar 4
fails, report the costs and let the owner decide.

## Forgetting-probe demo (runs only after a go; its result is not a gate)

LoRA-SFT Qwen3-0.6B on a narrow task. The probe prompts test capabilities that task doesn't
train, such as in-context copying, simple facts and small arithmetic. Track P(target) and
per-head effects before, during and after the fine-tune. The question it answers is
**which heads this fine-tune damaged**, not "is my LoRA good". The survey said circuitreel
should not be pitched for judging LoRA quality. The dataset and prompts get fixed in this
file before the run.

## Needed from the owner

- **GPU:** which provider, and a budget. One 16–24 GB GPU is enough for Qwen3-0.6B with
  LoRA. This VM has no GPU, and the Ubicloud skill offers CPU machines.
- Approval of the bars above.

## Fixed before the run (2026-11-21)

Code: `scripts/unsloth_spike/` (`common.py` holds every constant below).

- **Pins.** Unsloth `2026.11.9` (tag `v0.1.922-beta`, re-read at that tag: `qwen3.py:180`
  calls `apply_o`; `llama.py:3699`, `4711` and `5792` reassign it). Qwen3-0.6B revision
  `c1899de289a04d12100db370d81485cdf75e47ca`. transformers is whatever Unsloth's pin
  resolves to, and the same environment runs the HF reference. The run uses the working
  tree, including the uncommitted GQA change to `tap.py`.
- **GPU.** Hyperbolic on-demand, one H100 SXM VM, $3.49/h. Spend cap $12 (about 3.5 h);
  the account balance is $25 with no overdraft.
- **Training (bars).** LoRA r=16, alpha=16, dropout 0, all seven projections, no gradient
  checkpointing, AdamW lr 2e-4, batch 8 × 128 tokens packed from SST-2 train
  (`Review: …\nSentiment: positive|negative`), seed 1234, 50 steps.
- **Probe prompts (24, single-token targets, no padding).** 8 facts (capitals of France,
  Japan, Germany, Italy, Spain; clear sky → blue; opposite of hot → cold; gold → Au),
  8 one-digit sums (`a + b = ` → digit), 8 in-context copies (four words, then the first
  three again → the fourth). Two draft facts (ice → water, kitten → cat) were replaced
  after a CPU check gave P(target) 0.011 and 0.020.
- **Bar 1/2 standard.** `torch.use_deterministic_algorithms(True, warn_only=True)` and
  `CUBLAS_WORKSPACE_CONFIG=:4096:8`. If two unwrapped runs (A1, A2) are bit-identical the
  standard is bit-identical; otherwise "within the A1–A2 spread" on per-step loss and on
  max abs LoRA weight difference.
- **Bar 3.** Effects measured on the probed run's final LoRA; the HF stack loads the saved
  adapter, merges it, and runs in a process that never imported Unsloth. Both stacks use
  the same zero-ablation code (circuitreel `_ProbeState`) and batch size.
- **Bar 4.** Training step time from run A1; probe time measured for all 448 heads + 28
  layers, 448 heads, 28 layers + top-16 heads and 28 layers + top-32 heads.
- **Guard tests.** Replacing one layer's `apply_o` after install must raise; a real
  `for_inference` KV-cache decode step must show zero `apply_o` calls.
- **CPU dry run of step 0** (reduced head set, this VM): bit-identical logits with the
  adapter attached (bf16 and fp32); fp32 rows vs eager max abs 4.6e-6; tap vs `o_proj`
  pre-hook 0.0; probed LoRA run identical to unprobed. The tap's `row @ v` check
  **raises on bf16** at its default `check_tol=1e-4` (max err 2.15e-3): any bf16 user of
  the Recorder with reconstruction checks on hits this, on CPU as well as CUDA.
- **Demo.** Deferred: it needs Recorder support for taps without attention rows, and the
  budget goes to the bars first.

## Results (run 2026-11-21, Hyperbolic H100 SXM, rental `rental-id`)

GPU time 13:07–13:18 UTC (11 min, about $0.66). Environment: torch 2.14.1+cu130,
transformers 5.17.0, peft 0.22.0, triton 3.8.0, unsloth 2026.11.9, unsloth_zoo 2026.11.8,
driver 580.196.07 (`spike_out/pip-freeze.txt`). Raw results are in `spike_out/*.json`.
Unsloth fused all 28 `o_proj` layers, so the wrapper wrapped `apply_lora_o` everywhere.

**Step 0, CUDA validation of the HF adapter (stock Qwen3, no Unsloth): passes.**
- Logits were bit-identical with the adapter attached and not probing, in bf16 and fp32.
- Captured rows matched eager `output_attentions` to a max abs 4.2e-6 (fp32).
- Tap zero ablations matched an `o_proj` pre-hook with gap 0.0 for all 448 heads (bf16).
- A LoRA run with dropout 0.1, probed by the Recorder every 10 steps, ended bit-identical
  to an unprobed run: same 30 losses and the same LoRA weights. Two unprobed runs were
  also bit-identical.
- Found: the `row @ v` check raises on every bf16 model at the default
  `check_tol=1e-4` (max err 2.15e-3, same on CPU). A bf16 Recorder user needs
  `check_reconstruction=False` today.

**Go/no-go:**

| bar | result | evidence |
|---|---|---|
| 1 transparent | **pass**, bit-identical | A1, A2 (no wrapper) and B (wrapper, no probing): identical 50 losses (3.468 → 2.360), LoRA digest `b0b7dab987e63c7b` for all three |
| 2 probing doesn't change training | **pass**, bit-identical | P (probe every 10 steps, 448 heads + 28 layers) has the same losses and digest as A1 |
| 3 correct | **fail** as written | bf16: δ₀ = 0.124 nats, tolerance 0.248; 18 of 448 heads over it, worst L2H6 0.589, median gap 0.141. The call-count guard never fired. |
| 4 cost ≤ 10% | **fail** at every=10 | Steady-state step 28 ms (batch 8 × 128 tokens). Probes at batch 128: 448 heads 0.90 s (3.2× training at every=10), 28 layers 0.32 s (1.13×), 28 layers + top-16 0.33 s (1.18×). For 10%, the interval would need to be ≥ 320 steps for all heads, ≥ 118 for layers + top-16. |

**Bar 3 diagnostics** (run after the failure; they do not change the bar):
- D1, same stack: on Unsloth with `apply_o` on the PEFT path, the wrapper's ablations
  vs an `o_proj` pre-hook gave a max gap of 0.0 nats over 448 heads. The ablation site is right.
- D2, same comparison in fp32 on both stacks: δ₀ 6.6e-6, worst head gap 1.2e-4 nats,
  every head within 0.02. The bf16 failure is numerical drift between Unsloth's
  fused kernels and HF with the LoRA merged into bf16 weights, not a wrong site.
- In bf16 the stacks still agree on the result a user reads: Pearson r = 0.9998 on mean
  head effects, Spearman 0.968, and 19 of the 20 most damaging heads are shared. The
  largest gaps sit on the largest effects (L2H6 effect −4.9 nats, gap 0.59).
- Trap 1 confirmed: `generate()` with 4 new tokens after `for_inference` calls `apply_o`
  once per layer, for the prefill only, so decode steps bypass it. The per-forward
  call-count guard only covers forwards that go through the probe's `forward_fn`.
- Trap 2 guard works: replacing one layer's `apply_o` after install raised.

**Decision per the rules above: stop; don't build the adapter.** Bar 3 failed. The
diagnostics point at the bar, not the mechanism: the absolute bf16 tolerance is tighter
than two correct bf16 stacks agree. Whether to restate bar 3 (for example in fp32,
which passes, or relative to effect size) is the owner's call, and any restatement
would be a new bar set before a new run. Bar 4 also needs the owner: at this tiny
step size every configuration exceeds 10% at every=10. Probe cost is fixed per probe,
so the fraction shrinks as training steps get larger.

The forgetting-probe demo was not run.

## Restated bars and demo setup (owner decision 2026-11-21, fixed before the second run)

The owner restated bars 3 and 4 after reading the results above. Bars 1 and 2 stand as
passed. The adapter (`src/circuitreel/integrations/unsloth.py`, the production form of
`scripts/unsloth_spike/apply_o_tap.py`) is built; these bars are measured with it.

- **Bar 3, restated: correct.** (a) Same stack, bf16: on Unsloth, the adapter's
  zero-ablation log-prob effects for all 448 heads match an `o_proj` forward pre-hook
  that zeroes the same head, max gap ≤ 1e-3 nats. As in D1, this runs on the PEFT path
  (`apply_o` reset to `original_apply_o`, then the adapter attached), because the fused
  `apply_lora_o` never calls `o_proj`'s forward, so a pre-hook cannot see it. The fused
  path's gap to the pre-hook is reported, not gated. (b) Cross stack, fp32: Unsloth fp32 +
  the adapter vs stock HF fp32 + `hf_attention.attach` with the same LoRA merged; every
  head within `max(2·δ₀, 0.02)` nats. Both on the demo run's final LoRA, call-count guard
  never fires. Reason: two correct bf16 stacks drift apart by more than the old absolute
  tolerance (diagnostics above); bf16 cross-stack agreement is reported, not gated.
- **Bar 4, restated: cost.** The probe schedule is a user setting (`Recorder(probes=N,
  total_steps=...)` or `every=`). With the default settings (below), at the demo's run
  length, probing costs at most 10% of training wall-clock, measured as
  `T_probed / T_unprobed − 1` over two runs of the same training. And the overhead the
  recorder reports (`probe.cost.fraction`) is within 2 percentage points of that
  measurement. The recorder warns once when it runs over its budget.

**Default settings** (what bar 4 measures): `Recorder(probes=10, total_steps=2000,
taps=adapter.taps, forward_fn=adapter.forward_fn, capture_attention=False,
ablation_batch=64)`, the settings the adapter's docs recommend, with every other argument at
its default: all 448 heads, zero and mean ablations, 28 layer groups, the 24 probe prompts
above, no `eval_fn`. `ablation_batch=64` replaces the recorder's CPU-sized default of 16
because a GPU amortises larger batches; that choice is made here, before any timing. That
is 11 probes (steps 0, 200, …, 2000). After training, outside the timed region, the run
also times one probe for each cheaper setting (zero only; no layer groups; layers only) so
users can see what each setting saves.

**Demo training** (fixed now; the demo's result is not a gate): LoRA as in the bars
(r=16, alpha=16, dropout 0, all seven projections, AdamW lr 2e-4), bf16, no gradient
checkpointing, seed 1234, 2000 steps of batch 16 × 512 tokens packed from SST-2 train in
the same `Review: …\nSentiment: …` format (about 8 passes over SST-2, so the narrow task
is overtrained on purpose). Not deterministic mode: the timings should be realistic.
Held-out SST-2 accuracy (first 200 validation sentences, P(" positive") vs
P(" negative")) is measured before and after training, outside the timed region.

**Order of runs**, each its own process: warm-up (30 steps, fills Triton/Unsloth caches,
discarded), unprobed run (T_unprobed), probed run (T_probed, the record and dashboard),
then bar 3 (a) on Unsloth and bar 3 (b) on stock HF. The timed region of each training
run is the loop from the first step to the last, CUDA-synchronised; the probed run's
region also includes the step-0 probe.

The demo asks **which heads this fine-tune damaged**: the probe prompts (facts, sums,
in-context copies) test capabilities SST-2 does not train. The dashboard shows per-head
causal effects over training; it is not a judgment of LoRA quality.

## Results of the restated run (2026-11-21, Hyperbolic H100 SXM, rental `rental-id`)

GPU time 13:46–14:17 UTC (31 min, about $1.80; ten of those minutes were idle because
of a polling bug on this side). Same environment as the first run (`spike_out/demo_*.json`,
`bar3_*_restated.json`, `diag_fused*.json`). Unsloth wrapped `apply_lora_o` on all 28 layers
during the demo.

| bar | result | evidence |
|---|---|---|
| 3 (a) same stack, bf16 | **pass** | adapter vs `o_proj` pre-hook on the PEFT path, 448 heads: max gap 0.0 nats; guard never fired |
| 3 (b) cross stack, fp32 | **pass** | δ₀ 5.2e-5, tolerance 0.02; worst head L0H3 4.3e-4, median 1.7e-4; 0 of 448 over |
| 4 cost, default settings | **fail** | `T_unprobed` 175.7 s, `T_probed` 210.8 s: measured overhead **20.0%** (budget 10%) |
| 4 reported overhead within 2 pp | **fail (narrowly)** | recorder reported 17.8% (32.97 s probing / 184.8 s training): 2.2 pp under the measurement |

**Bar 4 details.**
- One default probe (zero + mean, 448 heads + 28 layers, `ablation_batch=64`) took 2.9 s
  on the final weights. Per probe by setting: zero only 1.43 s; no layer groups 2.55 s;
  zero only and no layer groups 1.28 s; the 28 layers only 0.33 s.
- 10% of this run is 17.6 s. Measured, each probe cost about 3.2 s of wall-clock (35.1 s
  over 11 probes), including the slowdown inside training. Estimates from that, not measured:
  about 5 default probes (step 0 plus 4) would fit. Zero-only probes would cost about 2.2 s
  each, about 8 in total.
- The reporting gap: training between probes ran 9 s slower than the unprobed run
  (184.8 s vs 175.7 s). The recorder counts that as training, so it under-reports.
  Likely cause, not verified: the first training step after each probe pays for
  Unsloth's compiled blocks and their CUDA graphs (recorded for one batch shape) being
  re-entered after the probe's eval-mode shapes. Overhead from probing that shows up
  inside training steps is invisible to a recorder that only times its own probes.
- The warning fired at step 200 (11%, steady rate); the final steady rate was 15.8%.

**bf16 caveat found while checking bar 3 (diagnostic, not a bar).** On the same stack
and weights, Unsloth's fused `apply_lora_o` path and the PEFT path differ by 0.46 nats
in baseline log-prob with nothing ablated. Per-head effects differ by a median of 0.55
and up to 2.1 nats (r = 0.997). Arming the adapter with nothing ablated changes the fused
output by 0.0. Against the fp32 effects (exact math, PEFT path), both bf16 paths are about
equally far off: fused median 0.43, max 2.06 nats; PEFT median 0.42, max 1.79. So bf16
itself limits precision: on this trained LoRA, a single head's bf16 effect is uncertain
to roughly ±0.5 nats, and to 2 nats for some heads. Differences smaller than that should not be read
as findings. Unsloth in fp32 uses `original_apply_o`, so the fused path cannot be checked
in fp32.

**Demo (not a gate).** 2000 steps of SST-2 LoRA SFT. Held-out SST-2 accuracy went from
0.735 to 0.88 in the probed run and to 0.91 in the unprobed run. Training was not
deterministic, so the two runs are not expected to match. Probe prompts with the target
as top-1: facts 8/8 → 1/8, sums 8/8 → 3/8, copies 8/8 → 1/8.
Mean P(target): facts 0.55 → 0.06, sums 0.66 → 0.30, copies 0.72 → 0.14. Changes in
per-head zero-ablation effect (mean Δ log P over each category's 8 prompts, step 0 →
2000) larger than the bf16 uncertainty:
- copies: L1H5 −4.41 → −2.22 and L2H6 −6.77 → −5.19. The two heads the copy prompts
  depended on most matter less after the fine-tune, while copying accuracy fell.
- facts: L0H7 −0.39 → −5.89, L0H2 −0.31 → −5.68, L0H1 −0.07 → −4.35. Early heads that
  did not matter for the facts became necessary.
- sums: L0H3 −6.96 → −18.27, already the most important head, became much more so.
These are measured causal effects at the probe prompts; they say which heads the
fine-tune changed for these capabilities, not why. Record and dashboards:
`replays/qwen3_unsloth_forgetting.run.json`, `…_dashboard.html`, `…_replay.html`
(12.7 MB each, no console errors in Chromium).

**Decision needed from the owner:** bar 4 fails at the defaults fixed before the run.
Choices include probing less (about 5 default probes at this run length), making zero-only the adapter's default, or
keeping the defaults and documenting the cost. Separately, the recorder's overhead report
misses about 2 pp of slowdown that lands in training steps.

## Scaling measurement (owner request 2026-11-21; a measurement, not a bar)

The owner asked how probe cost scales to larger models. Before the run, the FLOP estimate
was: probe and training step both scale with parameters, so the overhead ratio scales with
the number of interventions (heads + layers): Qwen3-8B (36 × 32) has 2.5× the targets of
0.6B. `scripts/unsloth_spike/scale_probe.py` measures both models in one environment with
the demo's settings (bf16 LoRA, batch 16 × 512): median step time with and without
Unsloth gradient checkpointing, and per-probe time for five settings (default; zero only;
zero only without layer groups; zero only, layers + top-32 heads; zero only, layers).
Training uses random tokens, since only time is measured.

**Result (2026-11-21, Hyperbolic H100 SXM, rental `rental-id`, 15:43–15:57 UTC, about
$0.80; `spike_out/scale_*.json`).** Qwen3-8B revision `b968826d9c46…`. Step times (median of
20): 0.6B 90 ms (120 ms with Unsloth gradient checkpointing), 8B 504 ms (664 ms). Peak
memory without checkpointing: 12.4 GB and 55.1 GB.

| setting | 0.6B probe | in steps | 8B probe | in steps | 11 probes / 2000 steps, 0.6B → 8B |
|---|---|---|---|---|---|
| default: zero + mean, heads + layers | 2.89 s | 32 | 14.20 s | 28 | 17.6% → 15.5% |
| zero only, heads + layers | 1.44 s | 16 | 7.11 s | 14 | 8.8% → 7.8% |
| zero only, heads | 1.29 s | 14 | 6.82 s | 14 | 7.9% → 7.4% |
| zero only, layers + top-32 heads | 0.35 s | 3.9 | 0.80 s | 1.6 | 2.1% → 0.9% |
| zero only, layers | 0.32 s | 3.6 | 0.49 s | 1.0 | 2.0% → 0.5% |

The last column is computed from the medians. It leaves out the slowdown inside training
steps seen in the demo (about 2 points at 0.6B), so it is not an end-to-end measurement.

- From 0.6B to 8B, all-head probes stayed at about the same cost in training steps
  (32 → 28) although the interventions grew 2.5× (952 → 2376). By FLOPs a default probe
  should cost 5.8 steps on 0.6B and 14.4 on 8B (interventions × 149 prompt tokens / (3 ×
  8192)). Measured, it cost 5.5× that on 0.6B and 2.0× on 8B. Better GPU use on the
  larger model offset the head count.
- That offset cannot continue far: at 2× of FLOP parity, little efficiency is left to
  gain. Estimated, not measured: from 8B on, all-head cost in steps grows with the
  number of targets, e.g. Qwen3-32B (4160 targets, 3.5× 8B) about 3× the 8B fraction.
- Layers + top-32 heads got cheaper relative to training as the model grew (3.9 → 1.6
  steps per probe). Its intervention count barely depends on model size.

## New default and bar 4 rerun (owner decision 2026-11-21, fixed before the rerun)

The owner chose layers + top heads as the adapter's default, with all heads as an
opt-in. Because the demo's fact-damaged heads (L0H7, L0H2, L0H1) barely mattered at step 0,
the top heads are re-ranked at each *full* probe, and full probes (every head) run at
step 0 and at the last step. Defaults, now in `Adapter.recorder(prompts, targets,
total_steps)`: `probes=10`, `focus_k=32`, `ablation_batch=64`, zero + mean ablations, layer
groups on, no attention rows. On cheap probes, the single heads are the 32 with the largest
mean |zero-ablation Δ log P| at the latest full probe.

**Bar 4 rerun:** the same unprobed and probed demo runs as before (`demo.py`, 2000 steps,
batch 16 × 512, Qwen3-0.6B), with the probed run built by `ad.recorder(...)`, everything
else unchanged. The bar is unchanged: measured overhead `T_probed / T_unprobed − 1` ≤ 10%,
and the recorder's reported `fraction` within 2 percentage points of it. Estimated before
the run from the per-setting times: about 2 × 2.9 s + 9 × 0.7 s ≈ 12 s of probing, plus the
slowdown inside training steps.

**Rerun result (2026-11-21, Hyperbolic H100 SXM, rental `rental-id`, 16:11–16:32 UTC,
about $1.25; `spike_out/demo_*_focus.json`, `demo2_*.log`).**

| bar | result | evidence |
|---|---|---|
| 4 cost, new defaults | **pass** | `T_unprobed` 178.7 s, `T_probed` 192.5 s: measured overhead **7.7%** |
| 4 reported overhead within 2 pp | **pass** | recorder reported 7.4% (13.7 s probing / 185.9 s training), 0.3 pp from the measurement |

- The first probed attempt trained to the end, then crashed in a leftover per-setting timing
  block in `demo.py` (it overrode `_static_targets` with the old signature) before writing
  its timing. That block was removed (`scale_probe.py` measures the same thing) and the
  probed run was repeated alone on the same VM. The unprobed run is from the first attempt,
  same VM and warm caches.
- Full probes ran at steps 0 and 2000; the cheap probes in between used the top 32 from
  step 0. Two of the three fact heads from the first demo (L0H7, L0H2) were in that top 32,
  and their effect is visible over training (L0H7 −0.4 → −4.0 by step 400, L0H2 −0.3 → −5.6
  by step 2000). L0H1 was not, so it has no values between the bookends; the final full
  probe still shows it (−0.1 → −4.1), which is why the last probe is a full one.
- Not reproduced: in this run the copy heads did not lose importance (L1H5 −4.4 → −4.7,
  L2H6 −6.8 → −7.7), unlike the first demo (−4.4 → −2.2, −6.8 → −5.2). Training is not
  deterministic, so the first demo's copy finding is one run's result, not a property of
  this fine-tune. The fact heads (L0H7, L0H2, L0H1 at about −4 to −6) and L0H3 on sums
  (−7.0 → −17.9) reproduced. Top-1 correct at step 2000 differed between the runs too:
  facts 1/8 in both, sums 3/8 vs 7/8, copies 1/8 vs 4/8. Held-out SST-2 went from 0.735
  to 0.905.
- Record and dashboards: `replays/qwen3_unsloth_forgetting_focus.*` (3.8 MB each).

## QLoRA and seeds (owner request 2026-11-21, fixed before the run)

**1. 4-bit QLoRA** (`scripts/unsloth_spike/qlora.py`, Qwen3-0.6B and Qwen3-8B). Most Unsloth
users train on 4-bit bases. Same setup as the first bars (LoRA r=16 on all seven
projections, batch 8 × 128 SST-2 tokens, 50 steps, seed 1234, deterministic mode) but
`load_in_4bit=True`. Gates, per model:
- **Q1 transparent:** wrapper attached and never probing vs no wrapper: same losses and
  LoRA weights (bit-identical if two unwrapped runs are; otherwise within their spread).
- **Q2 probing doesn't change training:** all-head zero-ablation probes every 10 steps,
  same standard.
- **Q3 correct, same stack:** on the 4-bit model after the probed run, the adapter's
  zero-ablation effects for every head match an `o_proj` pre-hook on the PEFT path,
  max gap ≤ 1e-3 nats, and the call-count guard never fires.
Reported, not gated: the fused path's gap to the pre-hook, and how far the 4-bit model's
head effects are from the same LoRA on the unquantised base (bf16 and fp32). Quantisation
changes the model, so that gap is a property of 4-bit, not an adapter error.

**2. Seeds for the demo.** The copy-head result did not repeat between the two seed-1234
runs. Three more probed runs of the demo with the default `ad.recorder` (2000 steps,
batch 16 × 512, bf16, Qwen3-0.6B), seeds 1235, 1236 and 1237. The seed sets the LoRA
initialisation and data order; the probe prompts stay fixed. Together with the two
seed-1234 runs, that makes five. Criterion, fixed now: a head counts as **consistently
changed** for a prompt category (facts, sums, copies) if its mean zero-ablation Δ log P over
the category's 8 prompts moves by more than 2 nats (the bf16 uncertainty bound measured
above) between step 0 and step 2000, in the same direction, in all five runs. Moving that
way in 4 of the 5 runs is reported separately as "mostly". Only consistent heads go into
the pitch.

**Results (2026-11-21, Hyperbolic H100 SXM, rental `rental-id`, 17:14–18:04 UTC, about
$2.90; `spike_out/qlora_*.json`, `demo_probed_seed*.json`, `replays/qwen3_unsloth_forgetting_seed*`).**

*QLoRA.* With `load_in_4bit=True`, Unsloth loaded its dynamic-quant repos
(`unsloth/Qwen3-0.6B-unsloth-bnb-4bit`, 368 `Linear4bit` modules; `unsloth/Qwen3-8B-unsloth-bnb-4bit`,
460), not the pinned Qwen revision. The unquantised comparison loaded `unsloth/Qwen3-0.6B`
and `unsloth/Qwen3-8B`.

| gate | Qwen3-0.6B 4-bit | Qwen3-8B 4-bit |
|---|---|---|
| Q1 transparent | **pass**, bit-identical (digest `55177ae3cc1a94e6`) | **pass**, bit-identical (`fe33a92d85a33fc5`) |
| Q2 probing doesn't change training | **pass**, bit-identical | **pass**, bit-identical |
| Q3 adapter vs pre-hook, PEFT path | **pass**, 0.0 nats over 448 heads | **pass**, 0.0 nats over 1152 heads |
| reported: fused path vs pre-hook | 0.71 nats max | 0.24 nats max |

Reported: per-prompt gap in single-head effects between the 4-bit model and the same LoRA
on the unquantised base (fp32 as reference):

| | 0.6B 4-bit vs fp32 | 0.6B bf16 vs fp32 | 8B 4-bit vs fp32 | 8B bf16 vs fp32 |
|---|---|---|---|---|
| baseline log P, max gap | 2.01 | 0.16 | 1.45 | 0.05 |
| effect gap median / max | 0.24 / 8.56 | 0.09 / 0.51 | 0.10 / 0.89 | 0.10 / 0.19 |
| heads with a gap over 0.5 | 90 of 448 | 1 | 7 of 1152 | 0 |
| Pearson r, mean effects | 0.989 | 0.9999 | 0.864 | 0.952 |

- 4-bit quantisation changes the model, not the measurement: the adapter matches the
  pre-hook exactly on the 4-bit model. On 0.6B, 90 heads' effects move by more than 0.5 nats
  under quantisation; one moves by 8.6. Results from a 4-bit run describe the 4-bit model.
- On 8B after 50 steps, single-head effects on these prompts are small: mean effects have a
  standard deviation of 0.016 nats and a maximum of 0.17. They are smaller than the precision
  differences above (median about 0.1 per prompt for both bf16 and 4-bit), which is why r
  is low. On an 8B model, single-head results on 24 prompts are near the noise. Layer and
  group ablations, or more prompts, are needed there. Not measured yet.

*Seeds.* Held-out SST-2 after training: 0.91, 0.915 and 0.905 for seeds 1235–1237. Top-1
correct at step 2000 across the five runs: facts 0–1/8, sums 3–7/8, copies 1–4/8.
Criterion as fixed above (> 2 nats, same direction, all five runs):

| category | consistently changed (5/5) | mostly (4/5) |
|---|---|---|
| facts | L0H1 (−0.1 → −4.1 to −8.3), L0H7 (−0.4 → −3.2 to −6.8) | L0H2, L0H15, L6H0 |
| sums | L0H3 (−7.0 → −14.7 to −19.6) | none |
| copies | none | none |

The first demo's copy-head finding (L1H5, L2H6) is not supported. What holds across seeds:
this SST-2 fine-tune makes Qwen3-0.6B's facts depend on two layer-0 heads that were
irrelevant before (L0H1, L0H7), and makes sums depend much more on L0H3, which already mattered most for them.

## Method check (owner request 2026-11-21, fixed before the run)

From the literature survey (`docs/research/ablation-methods-2026-11-21.md`). Two scripts:

**`method_check.py`**, on Qwen3-0.6B and Qwen3-8B (bf16 LoRA, as in the demo). Measured at
step 0 and after 500 SST-2 steps (batch 16 × 512), on the larger probe set
(`prompts_v2.py`): 46 capitals × 3 templates, 110 one-digit sums in 2 templates, 140 copy
lists in 2 templates. Kept only where the model at step 0 predicts the target as top-1,
capped at 120 per category. Per prompt: real zero ablation of every head; 32 null
interventions (nothing ablated) placed among the head interventions in the same batches;
windows of 2, 3 and 5 consecutive layers plus layer 0 and the last layer alone; and gradient
attribution (AtP) for zero-ablating each head, from one forward and backward pass, at the
same site and metric.

- **M1 noise floor (reported, defines detection).** N1 = the 99th percentile over the null
  interventions of |mean Δ log P over a category's prompts|. A head (or window) is
  *detected* for a category if |mean Δ| > N1 and its 95% bootstrap confidence interval over
  prompts (2000 resamples) excludes 0. Reported: detected heads per category, per model, at
  each step. This answers whether the 8B single-head effects are real.
- **M2 attribution as a screen (gate for adding AtP to the product).** Per model, step and
  category: Spearman correlation between AtP and real mean effects across heads ≥ 0.8, and
  of the 32 heads with the largest |real mean effect|, at least 28 are in AtP's top 64. Also
  the AtP pass must cost at most 2 training steps on 8B. All must hold on both models at
  both steps.
- **M3 windows (reported).** Detected windows and effect sizes, with layer 0 and the last
  layer listed separately.
- **M4 prompts (reported).** How many prompts pass the step-0 filter per category.

**Null fine-tune control** (`demo.py` with `DEMO_SHUFFLE=1`). Five probed demo runs (Qwen3-0.6B,
2000 steps, default recorder, 24 prompts; seeds 1234–1238) with SST-2 labels drawn at
random, independent of the review text. The five-run criterion from "QLoRA and seeds" is
applied to these runs. If L0H1, L0H7 (facts) or L0H3 (sums) also pass it here, that change
comes from training on this text format, not from learning sentiment. Reported either way,
along with how many heads pass by chance.

**Results (2026-11-21, Hyperbolic H100 SXM, rental `rental-id`, 18:44–19:23 UTC, about
$2.25; `spike_out/method_*.json.gz`, `demo_probed_null*.json`, `replays/qwen3_unsloth_null_seed*`;
analysis `scripts/unsloth_spike/analyze_method.py`).**

*M4 prompts kept (top-1 at step 0):* 0.6B facts 79 of 129, sums 90 of 110, copies 120 (of 135
correct); 8B facts 116, sums 91, copies 120 (of 139).

*M1 noise floor.* Null interventions are close to exact on category means: N1 at most 0.015
nats (0.6B) and 0.0035 (8B). Single prompts vary by up to 0.34 and 0.49 nats, because batch
composition changes bf16 kernels. With 80–120 prompts, most heads have a mean effect whose
95% CI excludes 0 (0.6B: 256–354 of 448 per category; 8B: 243–623 of 1152). So statistical
detection is not a useful filter on its own; effect size is.
- 8B single-head effects are small but real: the largest per category were 0.34 (facts),
  0.27 (sums), 0.07 (copies) nats at step 0, and 1.27, 0.41, 0.07 after 500 steps, all with
  CIs excluding 0. This corrects the earlier reading that 8B single-head effects were
  below noise; that comparison mixed a mean over prompts with per-prompt noise.

*M2 attribution as a screen: **fail** (cost passes).*

| model, step | Spearman (fact / sum / copy) | top-32 recall in AtP top-64 | AtP cost in steps |
|---|---|---|---|
| 0.6B step 0 | 0.85 / 0.87 / 0.89 | 21 / 26 / 22 | 19.9 (first pass, compiling) |
| 0.6B final | 0.90 / 0.84 / 0.89 | 26 / 29 / 27 | 5.5 |
| 8B step 0 | 0.93 / 0.94 / 0.90 | 30 / 29 / 27 | 3.8 (first pass) |
| 8B final | 0.96 / 0.91 / 0.88 | 31 / 28 / 25 | 1.7 |

Attribution ranks the bulk of heads well but misses the most important ones. On 0.6B, it
puts L2H6, L1H5, L0H1 and L0H7 near 0 (real effects −1.7 to −5.1 nats, AtP ranks 66–254). On
8B, it puts the strongest sum head L35H26 (−0.41) at rank 267 and L5H11 (−0.27) at 843.
These are the false negatives AtP* describes (nonlinear early layers, cancellation). Not
adopted as a screen. Real ablation of every head on the large prompt set costs about 85
(0.6B) and 200 (8B) training steps, so it is for occasional full probes only.

*M3 windows.* Most windows are detected (0.6B 65–74 of 79; 8B 86–96 of 103). As the
literature predicted, layer 0 dominates: windows containing it are the strongest everywhere
(0.6B −10 to −18 nats; 8B −4 to −15). The last layer alone is small (|mean| ≤ 0.55).

*Null fine-tune control (shuffled labels, 5 seeds).* Held-out SST-2 after training 0.505–0.545
(chance), so no sentiment was learned. Top-1 at step 2000: facts 0–3 of 8, sums 4–6, copies
2–4, similar to the real-label runs. Five-run criterion:

| category | real labels, all 5 | shuffled labels, all 5 (4 of 5) |
|---|---|---|
| facts | L0H1, L0H7 | L0H1, L6H0 (L0H7) |
| sums | L0H3 | L0H3 |
| copies | none | none |

L0H1 and L0H3 change the same way without any sentiment signal, and L0H7 in 4 of 5. So these
changes, and the forgetting of facts, come from fine-tuning on this text (SST-2 reviews in
this template), not from learning the sentiment task. That matches Kotha et al. 2023 and
Minder et al. 2025 on narrow fine-tuning. The demo can say "this fine-tune on this data
changed these heads"; it cannot say the task did.

**Decisions this suggests (owner's call):** keep real ablation as the measurement; do not add
AtP as a screen; report windows with layer 0 separately; move to 100+ prompts for full
probes; and in the demo, compare against a shuffled-label or generic-text control.

## Patching check (owner request 2026-11-21, fixed before the run)

The owner accepted the method-check suggestions. Built first, all CPU-tested (full suite
130 passed): `Recorder(layer_windows=...)` (windows after layer 0; layer 0 alone stays in
the layer groups) with `layer_windows=(3,)` in the Unsloth adapter's defaults;
`circuitreel.probes` (the larger prompt set, each prompt with a same-length corrupted twin
that has a different answer, and `keep_top1`); and `circuitreel.compare` /
`circuitreel changes` (the five-run rule against control runs). Attribution (AtP) is not
added.

Run: Qwen3-0.6B demo (`demo.py`, 2000 steps, bf16), default `adapter.recorder` with
`probes=5`, prompts from `circuitreel.probes` kept by `keep_top1` (at most 120 per category)
with their twins as `corrupted_prompts`, so each probe records zero, mean and patch
effects. Ten runs: real labels, seeds 1234–1238; shuffled labels, seeds 1234–1238.

- **P1 (reported):** with `circuitreel changes` (threshold 2 nats, Δ log P), which heads are
  consistent across the five real runs under each kind (zero, mean, patch), and whether
  each is also consistent in the five shuffled-label runs. In particular, whether L0H1,
  L0H7 (facts) and L0H3 (sums) are consistent under patching on this larger prompt set.
- **P2 (reported):** the same for the layer windows and the layer groups.
- No gate: the outcome decides the demo's wording, not whether code ships.

**Results (2026-11-21, Hyperbolic H100 SXM, rental `rental-id`, 19:33–20:32 UTC, about
$3.40; `spike_out/demo_probed_patch_*.json`; run records gzipped in `replays/patch_check/`, export a dashboard with `gunzip -k` then `circuitreel export`).** All ten runs
kept 78 fact, 88 sum and 120 copy prompts. Held-out SST-2 after training: real labels
0.89–0.92, shuffled labels 0.505–0.525 (chance). With this many prompts and three
intervention kinds, probing cost 39–40% of training wall-clock at `probes=5` (reported by
the recorder's warning).

*P1/P2 (`circuitreel changes`, threshold 2, Δ log P; "similar" = control mean within 2 of the
run mean, same direction):*

| kind | consistent in all 5 real runs | vs shuffled-label control |
|---|---|---|
| zero | facts: layer 0 (+11.2), L2H6 (+3.4), L1H5 (+2.9); sums: L0H3 (−8.6), layer 0 (+4.6); copies: windows L16–23 (−2.8 to −5.2), layer 21 | all also or similar in control |
| mean | facts: layer 0, L2H6, windows L1–4, layer 2, L6H0, window L4–6; sums: L0H3, windows L2–4, layers 0 and 2 | all also or similar in control |
| patch | facts: layer 0 (+5.3); copies: window L19–21 (−3.3) | also / similar in control |

- **L0H3 on sums holds** on 88 prompts under zero and mean ablation (−7.7 → −14.5 to −18).
- **L0H1 and L0H7 on facts do not hold** on 78 prompts in 3 templates: they pass in 2–3 of
  the 5 runs. The 24-prompt result came from a narrow prompt set.
- **Zero ablation and patching disagree on which heads matter.** L2H6 and L1H5 are critical
  under zero ablation (−2.5 to −5.3 nats at step 0) but patching them from the corrupted
  twin changes ≈ 0: they do not carry which country, number or word it is. The heads that do
  are mid and late: facts L20H13 (−3.1), copies L11H9 and L21H8. Exploratory (threshold 0.5,
  not preregistered): L21H8 and L11H9 become more important for copying under patching in all
  five runs, and in all five controls.
- **Nothing is specific to the sentiment task.** Every consistent change, for heads, layers
  and windows under all three kinds, appears in the shuffled-label control too. What this
  fine-tune changes comes from training on SST-2 text in this format. The demo can show
  that, with the control beside it.
- `circuitreel changes` first labelled two heads "not in control" whose control changes
  were nearly identical; the comparison now reports means and a "similar in control" label.

## Patching check rerun with the paired reference (fixed before the run, 2026-11-21)

The ten patching-check records above were made before the paired null reference (a93203d), so
each effect is the intervention minus the separate baseline pass and carries the bf16 batch
offset (0.19 logits on this model, `base-patching-real-run.md`). Rerun: the same ten runs
(`run_gpu.sh patchcheck`, same script, prompts, seeds 1234–1238, real and shuffled labels),
from main 7702a76, where `null_reference=True` is the default. `circuitreel changes` and
`circuitreel stats` both use `recorder.effect_delta`, so effects are measured against the
untouched copy in the same pass.

- **R1 (reported):** the P1/P2 table again, same rule (`circuitreel changes`, threshold 2,
  Δ log P, zero/mean/patch), and for each row of the earlier table whether it is still
  consistent in all five real runs.
- **R2 (reported):** a head, layer or window counts as **changed by the task** for a prompt
  category only if (a) it is consistent in all five real runs under R1, (b) its change
  verdict from `circuitreel stats` (step 0 to the last step, `min_effect` 0.1) is
  `detected` in all five real runs, and (c) the control column is "not" (neither "also" nor
  "similar"). Zero such results is a valid outcome and is reported as such.
- **R3 (reported):** the size of the offset that the earlier numbers carried: per run, the
  median over observations of `noise.logprob_offset` (each already the largest over that
  observation's untouched copies), and the largest
  |`noise.logprob_repeat`|.
- Probing cost per run, as reported by the recorder. No gate.

## Out of scope

Attention rows under Unsloth, which would need a hook inside `run_attention`. Also other
Unsloth model families, multi-GPU, quantised (4-bit) base weights, and nanochat. nanochat
needs its own adapter plus sliding-window support in the tap.
