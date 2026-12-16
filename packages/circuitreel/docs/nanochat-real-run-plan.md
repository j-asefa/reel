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

- **GPU.** One Hyperbolic H100 SXM VM ($3.49/h) via `reel launch --cloud hyperbolic`. Spend cap **$10**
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

## Results (2026-11-21, Hyperbolic H100 SXM, rental `rental-id`)

GPU time 17:54–18:20 UTC (26 min, about $1.50). Environment: nanochat 92d63d4 with its lockfile
(torch 2.9.1+cu128, `kernels` 0.11.7), driver 580.196.07. **FA3 loaded** (`USE_FA3=True`), so
the adapter wrapped the FA3 path. Depth 12 (768 wide, 6 heads, `n_kv_head = n_head`), SSSL
windows, total batch 524,288 tokens (8 accumulation steps), about 0.98 s per step.

| bar | result | evidence |
|---|---|---|
| baseline noise | not bit-deterministic | A1 vs A2: max per-step loss difference 0.0059 over 200 steps; digests differ |
| 1 compile | **pass** | 0 graph breaks and 7 recompiles in both A1 and B; median step 978.4 ms (A1) vs 974.5 ms (B), −0.4% |
| 2 transparent | **pass** | B vs A1: 0.0053, within the A1–A2 spread 0.0059 |
| 3 probing doesn't change training | **fail as written** | P vs A1: 0.0066 > 0.0059 |

**Decision per the stop rules: stop. D, bars 4 and 5, and the dashboard were not run.**

**Diagnosis** (8 of the 20 minutes allowed; it does not change the bar):
- P had no extra graph breaks or recompiles (0 and 7, as in A1), and median step 979.1 ms.
- Two more baselines, A3 and A4, were run. Across the 6 baseline pairs the max per-step loss
  difference ranges **0.0059–0.0098**. P against each of the four baselines gives
  **0.0066–0.0081**, and B gives 0.0053–0.0083. Final-step losses: baselines 3.7591–3.7608,
  P 3.7604, B 3.7622.
- So P is indistinguishable from run-to-run nondeterminism. A1–A2 happened to be the closest of
  the six pairs, which made the bar's threshold its tightest possible value. The flaw is in the
  bar: one baseline pair is not a noise estimate. Restating bar 3 is the owner's call, and any
  restated bar is set before a new run.

**Also measured during P (not gated):** five probes (step 0 plus every 50 steps; all 72 heads, 24
prompts, zero and mean ablation, layer groups) ran on the real bf16/FA3/compiled setup without
the `row @ v` check raising once. They cost 12.7 s (2.6 s for the initial probe) against 196 s of
training: 6.5% at one probe per 50 steps. The raw outputs (per-step logs, summaries, P's run
record) were kept off-repo.

## Restated bars 2 and 3 (owner decision 2026-11-21, fixed before the second run)

The owner approved restating bars 2 and 3 after the results above. Bars 1, 4 and 5 and the stop
rules stand unchanged. One baseline pair is not a noise estimate, so the second run uses four:

- **Baselines.** A1–A4: four 200-step runs with no adapter and identical settings. Noise =
  the largest max-per-step loss difference over the 6 baseline pairs.
- **Bar 2, restated: transparent.** B's max per-step loss difference to **every** baseline is
  ≤ that noise.
- **Bar 3, restated: probing doesn't change training.** The same test for P.
- If the four baselines are bit-identical (not expected), both bars require bit-identity.

The first run's numbers would pass these bars, but they were seen before the restatement, so
only the second run counts. Budget for the second run: cap **$8**.

## Results of the second run (2026-11-21, rental `rental-id`, 18:41–19:07 UTC, about $1.50)

Same environment; FA3 loaded again.

| bar | result | evidence |
|---|---|---|
| baseline noise | not deterministic | max per-step loss difference over the 6 pairs of A1–A4: 0.0044–0.0118 (noise = 0.0118, A2–A4) |
| 1 compile | **pass** | 0 graph breaks and 7 recompiles in A1 and B; step time +0.5% |
| 2 transparent (restated) | **pass** | B vs A1–A4: 0.0050, 0.0112, 0.0027, 0.0070 |
| 3 probing doesn't change training (restated) | **fail as written** | P vs A1–A4: 0.0063, **0.0131**, 0.0076, 0.0069; A2 is the outlier run, 0.010–0.012 from every other baseline |

**Decision per the stop rules: stop. D, bars 4 and 5, and the dashboard were not run.**

**The restated bar is itself flawed.** If P behaves exactly like a fifth baseline, the largest of
the 10 pairwise differences involves P with probability 4/10. So the bar fails a harmless run
about 40% of the time, and bar 2 has the same false-failure rate. This should have been worked
out before the bar was proposed.

**Diagnosis** (does not change the bar): final weights, relative L2 distance (each run saved a
checkpoint).
- Baseline pairs: 0.155–0.227. Tiny GPU nondeterminism grows to 15–23% weight-space
  differences in 200 steps.
- P against A1–A4: 0.172, 0.222, 0.166, 0.158. B: 0.152, 0.225, 0.147, 0.169.
- Mean distance to the baselines: A1 0.186, A2 0.226, A3 0.185, A4 0.193; **B 0.173, P 0.180**.
  Both sit closer to the baselines than the baselines sit to each other.
- By losses and by weights, across two rentals, P and B are indistinguishable from run-to-run
  noise. On CPU, where training is deterministic, the test suite already shows probing leaves
  nanochat training bit-identical (`tests/test_nanochat.py`).

**What any next bar needs:** either bit-determinism (exact comparison, no false failures) or a
statistic whose false-failure rate is computed and stated before the run.

## Third run: bars 2 and 3 made exact (owner decision 2026-11-21, fixed before the run)

The owner chose to compare bit-for-bit. Bars 2 and 3 are measured in a deterministic mode, so
they are exact comparisons with no false failures. Bars 1, 4 and 5, the stop rules and D stay as
in the original plan, with D in nanochat's normal (non-deterministic) mode.

**Determinism levels.** Each is applied identically to every run, as an experimental control set
in `crhook.py` (`CR_DETERMINISTIC`); nanochat's files stay unmodified:
1. `torch.use_deterministic_algorithms(True, warn_only=True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`,
   cuDNN deterministic, and FA3 called with `deterministic=True`.
2. Level 1, plus nanochat's SDPA path instead of FA3.
3. Level 2, plus `TORCHDYNAMO_DISABLE=1` (eager; then bar 1 rests on the two earlier runs, where
   it passed).

**Feasibility, capped at 20 min of GPU time including setup.** At each level in turn, run two
identical 50-step baselines. The first level whose two runs have identical per-step losses and an
identical final weight digest is used. If none is bit-identical, stop: report, run nothing else,
and the owner decides.

**Bars 2 and 3 (exact).** At that level: A1, A2, B, P, each 200 steps. A1 and A2 must be
bit-identical (otherwise stop). Bar 2 passes if B is bit-identical to A1 (every per-step loss and
the final weight digest), and bar 3 the same for P.

**Then, only if bars 2 and 3 pass:** D in normal mode, then bars 4 and 5, as originally planned.
Cap **$8** for this rental.

## Results of the third run (2026-11-21, rental `rental-id`, 19:10–20:10 UTC, about $3.50)

Same environment; FA3 loaded. **All five bars pass.** Across the three runs the GPU spend was about $6.50.

| bar | result | evidence |
|---|---|---|
| feasibility | level 1 bit-identical | two 50-step runs with deterministic algorithms and FA3's deterministic backward, keeping FA3 and `torch.compile`: identical losses and weight digest |
| baselines | bit-identical | A1 = A2: every per-step loss and the final weight digest |
| 1 compile | **pass** | 0 graph breaks and 7 recompiles in A1 and B; step time +0.1% (deterministic mode) |
| 2 transparent (exact) | **pass** | B bit-identical to A1 and A2 |
| 3 probing doesn't change training (exact) | **pass** | P, with 5 full probes, bit-identical to A1 and A2 |
| 4a no reconstruction failure | **pass** | the `row @ v` check never raised during D (bf16, FA3, 11 probes) |
| 4b ablation site | **pass** | every head's zero-ablation log-prob effect against an independent `c_proj` pre-hook: max gap **4.8e-5 nats** over 1,752 values (bar 1e-3) |
| 4c rows bf16/FA3 vs fp32/SDPA | reported | max abs 0.014, median 0.0016, over 1,728 rows |
| 5 cost | **pass** | probes 24.0 s + initial 2.7 s over 1,689 s of training = **1.58%**. D's median step (steps 50–200) is 988.4 ms against 982.3 ms for 8 normal-mode baselines from the first two runs (range 978–993): +0.63%. Total 2.2%, bar 10% |

The bar-5 line written by `analyze.py` on the VM compared D against this run's deterministic-mode A1
(1,211 ms), which isn't a valid comparison. The numbers above use the normal-mode baselines
instead.

**D.** Depth 12, 1,680 steps (target-param-data-ratio 8), 27.4 min of training on one H100,
minimum validation bpb 0.868. Recorded with `probes=10`, `focus_k=32`: 11 probes, with every head
at the first and last.

**What the recording shows (reported, not gated; one run; known mechanisms, see the prior-work
note in [`nanochat-walkthrough.md`](nanochat-walkthrough.md)):**
- Short-range induction is learned early: mean P(target) 0.29 at step 168, 0.74 at 504.
  Long-range induction, where the answer is ~600 tokens back, comes later: 0.35 at 672, 0.51 at
  840, ending at 0.25. Facts mostly stay low; "opposite of hot → cold" reaches 0.61.
- **The sliding windows decide where retrieval can happen.** On long prompts every head that
  attends to the answer is in a long-window layer: L3H0 0.82, L7H1 0.58, L7H5 0.39, L7H2 0.22. The
  short-window layers cannot see 600 tokens back.
- The causally strongest heads pair up across adjacent layers. A short-window head precedes each
  answer-attending long-window head: L2H1 (−9.8 margin on long prompts) before L3H0 (−10.6), and
  L6H4 (−3.6) before L7H1/H5/H2 (−2.6 to −1.5). That's consistent with previous-token heads
  feeding induction heads (Olsson et al. 2022). Only the final query's attention is recorded,
  so the previous-token pattern itself isn't shown here.
- Layers 8–11 contribute almost nothing on these prompts (layer ablation |Δ| ≤ 0.3).

**Artifacts.** The dashboard and replay are 47 MB each, mostly the 613-token attention rows of
the long prompts, so they're attached to the GitHub release
[`nanochat-d12-real-run-2026-11-21`](https://github.com/j-asefa/circuitreel/releases/tag/nanochat-d12-real-run-2026-11-21)
instead of being committed to `replays/`. Panel screenshots: `docs/img/nanochat_d12_*.png`.
