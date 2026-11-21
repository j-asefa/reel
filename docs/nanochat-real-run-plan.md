# Plan: circuitreel on a real nanochat training run (one H100)

Drafted 2026-11-21. **Not run yet; awaiting the owner's approval.** The bars and stop rules
below are fixed before any GPU time and are not changed after results come in. A changed bar
would be a new bar, set before a new run, as in [`unsloth-spike-plan.md`](unsloth-spike-plan.md).

## Question

Does circuitreel work on nanochat as people actually train it (`scripts/base_train.py`: CUDA,
bf16, `torch.compile`, FA3, real data), and what does it cost? So far the nanochat adapter is
validated on a 35-second CPU toy model in float32 (`examples/nanochat_recall.py`) and, for the
`row @ v` check only, on bf16 CUDA through nanochat's SDPA fallback.

Untested so far:
- **`torch.compile`.** base_train compiles the model (`model = torch.compile(orig_model)`). The
  adapter's hooks and its `flash_attn_func` wrapper sit on modules the compiled graph shares, so
  they could cause graph breaks, recompiles or slower training steps.
- **Bit-identical training with probing on CUDA.** The test suite checks this on CPU only.
- **FA3.** With nanochat's own lockfile (`kernels` 0.11.7), FA3 should load on an H100, so the
  adapter would wrap FA3 calls, which has never been run. With `kernels` ≥ 0.18 nanochat silently
  uses SDPA ([karpathy/nanochat#902](https://github.com/karpathy/nanochat/issues/902)).
- **Probe cost** at a real model size with nanochat's settings.

## Setup

- **GPU.** One Hyperbolic H100 SXM VM ($3.49/h) via `scripts/hyperbolic.py`. Spend cap **$10**
  (about 2.8 h). The run is terminated at the cap whatever its state; `active` is checked
  afterwards.
- **nanochat.** Commit `92d63d4`, installed exactly as `runs/speedrun.sh` does (`uv sync --extra
  gpu`, so torch 2.9.1 and `kernels` 0.11.7 from its lockfile), with its own tokenizer training
  (`scripts.tok_train`) and FineWeb-Edu shards (`python -m nanochat.dataset -n 24`).
- **circuitreel.** `main` at the commit current when the run starts, installed editable into
  nanochat's venv with `--no-deps`, so nanochat's pins stay untouched.
- **Integration.** A patch of about 10 lines to `scripts/base_train.py`, kept in the repo as the
  documented recipe. Before `torch.compile`: `adapter = attach(orig_model)` and a `Recorder` on
  `orig_model` (nanochat already evaluates and samples on `orig_model`). After `optimizer.step()`
  and `zero_grad`: `rec.after_step(step, loss=train_loss)`. fp8 off, `--window-pattern SSSL`
  (default), `--max-seq-len 2048`, the default `n_kv_head = n_head`. Stock base_train uses no
  grouped-query attention, so GQA is not exercised here.
- **Model.** `--depth 12` (model_dim 768, 6 heads of 128), `--target-param-data-ratio 8` as in
  the speedrun. If step 0 projects more than 60 min of training, use `--depth 10` instead.
- **Probe prompts** (fixed before the run, real tokenizer, single-token targets):
  - 8 **short induction**: 24 random tokens, then the first 12 repeated; target = the 13th.
  - 8 **long induction**: 600 random tokens, then the first 12 repeated. The answer is more than
    512 tokens back, beyond the short-window layers' reach (SSSL: short window = 512 at 2,048
    context), so only long-window layers can retrieve it.
  - 8 **facts / patterns**, e.g. "The capital of France is" → " Paris" (whatever the d12 model
    gets right is reported; none is a gate).
  - Mean-ablation reference: 32 validation-text sequences of 256 tokens.

## Order of runs

| step | run | purpose |
|---|---|---|
| 0 | environment | FA3 loads (`USE_FA3`); report torch, kernels, driver |
| 1 | A1, A2: 200 steps, no adapter, same seed | baseline and its run-to-run noise |
| 2 | B: 200 steps, adapter attached, no probing | bars 1, 2 |
| 3 | P: 200 steps, adapter + probes every 50 steps | bar 3 |
| 4 | D: full run with adapter + recorder, `probes=10` (plus step 0) and `focus_k=32` | bars 4, 5; the dashboard |
| 5 | checks on D's final checkpoint | bar 4 |

## Bars (all must pass for "works on real nanochat")

1. **Compile.** With the adapter attached, `TORCH_LOGS=recompiles,graph_breaks` shows no graph
   breaks and no recompiles beyond A1's, and the median step time over steps 50–200 is within
   2% of A1's.
2. **Transparent.** B's per-step losses equal A1's. If A1 and A2 are bit-identical, "equal" means
   bit-identical. If not, B must be within the A1–A2 spread.
3. **Probing doesn't change training.** P's per-step losses and final weight digest match A1, to
   the same standard as bar 2.
4. **Correct, bf16 on FA3.**
   - (a) The `row @ v` check never raises during D.
   - (b) On D's final checkpoint, zero-ablation log-prob effects for every head on the probe
     prompts match an independent forward pre-hook on `c_proj` that zeroes the same head: max
     gap ≤ 1e-3 nats, on the same stack.
   - (c) Rows from FA3/bf16 against a float32 SDPA reference (separate process,
     `NANOCHAT_DTYPE=float32`, same weights): reported, not gated.
5. **Cost.** Probe wall-clock is ≤ 10% of D's training wall-clock with D's schedule (`probes=10`, `focus_k=32`),
   counting slowdown inside training steps (D's median step time against A1's), not just probe
   time.

## Stop rules

- **Bar 1, 2 or 3 fails:** stop, spend at most 20 min diagnosing, skip D, report.
- **Bar 4 fails:** report, and don't publish D's dashboard.
- **Bar 5 fails:** report the measured costs and schedules that would fit; the owner decides.
- **FA3 doesn't load at step 0:** continue on SDPA, and report that FA3 stays unvalidated.
- **Spend reaches $10:** terminate immediately.

## Reported, not gated

The interesting part, if the bars pass:
- Do induction heads form, and when, relative to the loss curve?
- Do long-range induction prompts depend only on the long-window layers?
- Which facts does the model learn?

None of these is a pass/fail condition, and none will be framed as novel (see the prior-work
note in [`nanochat-walkthrough.md`](nanochat-walkthrough.md)).

## Outputs

- This file, updated with the results and the decision.
- `scripts/nanochat_real_run/`: the base_train patch, the probe builder and the checks.
- `replays/nanochat_d12_dashboard.html`, only if bar 4 passes.
- A README note on recording a real nanochat run.
