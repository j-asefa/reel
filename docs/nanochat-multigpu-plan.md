# Plan: circuitreel on nanochat multi-GPU training (one 8× H100 VM)

Drafted 2026-11-21 and approved by the owner (with the cost: one 8× H100 rental, cap $30).
The bars and stop rules below are fixed before any GPU time and are not changed after results
come in. This follows [`nanochat-real-run-plan.md`](nanochat-real-run-plan.md) (single H100, all
bars passed) and reuses its kit (`scripts/nanochat_real_run/`).

## Question

Does circuitreel work on nanochat's multi-GPU training as the speedrun runs it (`torchrun
--nproc_per_node=8 -m scripts.base_train`, NCCL, nanochat's distributed Muon/AdamW), and does
sharing the probe work across ranks keep the record exact and the cost low?

## What's new since the single-GPU run

`Recorder(distributed="auto")`: under an initialised `torch.distributed` group with more than
one rank, every rank runs the cheap baseline pass. Rank 0 broadcasts the intervention plan
(targets, chosen groups, mean-ablation values), the intervention passes are split round-robin
across ranks and gathered, and the record is merged in single-process order. Only rank 0 writes
files. On CPU (gloo, 2 and 3 ranks; `tests/test_distributed.py`), a shared probe records exactly
what a single process records, and data-parallel training with probing is bit-identical to
training without it.

Without sharing, 7 of 8 GPUs would sit idle during every probe. At 8× the step rate, that alone
would push the d12 run past the 10% cost bar (single-GPU probes took 27 s; d12 on 8 GPUs trains
in about 4 min).

## Setup

- **GPU.** One Hyperbolic 8× H100 SXM VM ($27.92/h). Spend cap **$30**; an automatic local
  watchdog terminates it at the cap.
- **nanochat** at commit 92d63d4 with its lockfile, installed as in the single-GPU plan. Launched
  exactly as the speedrun does: `torchrun --standalone --nproc_per_node=8 -m scripts.base_train
  -- ...`.
- **circuitreel** `main` at run start, with the same four-line patch, hooks and probe prompts as
  the single-GPU run.
- **Model.** `--depth 12 --target-param-data-ratio 8`, the same model and data budget as the
  single-GPU D. That is 1,680 steps at 524,288 tokens per step, with 1 accumulation step per rank
  on 8 GPUs.

## Order of runs

| step | run | purpose |
|---|---|---|
| 0 | environment | FA3 loads on every rank; NCCL works |
| 1 | feasibility: two 50-step runs at determinism level 1, then 2, then 3 | first bit-identical level |
| 2 | A1, A2 (no adapter), B (adapter, idle), P (adapter + probes every 50), 200 steps each, at that level | bars 1–3 |
| 3 | N: 200 steps, normal mode, no adapter | the step-time baseline for bar 5 |
| 4 | D: full run, normal mode, adapter + Recorder (`probes=10`, `focus_k=32`), shared across 8 ranks | bars 4a, 5; dashboard |
| 5 | checks on D's checkpoint | bars 4b, 4c, 4d |

## Bars (all must pass)

1. **Compile.** B against A1: no more graph breaks or recompiles, and median step time over
   steps 50–200 within 2%.
2. **Transparent, exact.** A1 and A2 bit-identical (losses and weight digest), and B
   bit-identical to them.
3. **Probing doesn't change training, exact.** P bit-identical to A1, with the probe work shared
   across 8 ranks.
   - In every run of steps 1–3, all 8 ranks end with the same weight digest.
4. **Correct.**
   - (a) The `row @ v` check never raises during D.
   - (b) On D's checkpoint, single process: every head's zero-ablation log-prob effect matches an
     independent `c_proj` pre-hook within 1e-3 nats.
   - (c) Rows bf16/FA3 against float32/SDPA: reported, not gated.
   - (d) New: on D's checkpoint, a probe shared across 8 ranks (`torchrun`) against a
     single-process probe of the same prompts. Every baseline and effect log-prob agrees within
     1e-3 nats, and the chosen groups are identical.
5. **Cost.** Probe wall-clock (rank 0) plus in-step slowdown (D's median step time over steps
   50–200 against N's) is at most 10% of D's training wall-clock.

## Stop rules

- **No determinism level is bit-identical at step 1:** stop and report; the owner decides.
- **Bar 1, 2 or 3 fails:** stop, at most 15 min diagnosing, skip D, report.
- **Bar 4 fails:** report; don't publish D's dashboard.
- **Bar 5 fails:** report the costs; the owner decides.
- **Spend reaches $30:** terminate immediately.

## Reported, not gated

What the 8-GPU recording shows, compared with the single-GPU D (same model and data budget;
the two runs differ in batch split and run-to-run noise).

## Outputs

This file with results; kit changes in `scripts/nanochat_real_run/`; screenshots in
`docs/img/`; the dashboard as a release asset if bar 4 passes.
