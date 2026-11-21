# What a streamed adapter snapshot costs

Measured 2026-11-21 on one H100 (Hyperbolic rental `rental-id`, terminated), torch 2.14.1,
stock transformers + PEFT, base model in bf16, LoRA r=16 on all seven projections.
Script: [`scripts/unsloth_spike/snapshot_bench.py`](../scripts/unsloth_spike/snapshot_bench.py).
Raw: `spike_out/snapshot_bench_Qwen3-0.6B.json`, `snapshot_bench_Qwen3-8B.json`.

The question: if training writes the adapter weights out at each scheduled step and a separate
worker loads them into its own copy of the model to run the probes, what does training pay, and
how long until the worker has the weights? Prior-art review:
`reports/Streamed snapshot probing prior art.md` found no published numbers for either.

Each figure is the median of 20 repeats (10 for the training step), maximum in brackets, in
milliseconds, with CUDA synchronised around every timing.

| | Qwen3-0.6B | Qwen3-8B |
|---|---|---|
| Adapter | 392 tensors, 10.1 M parameters, 40 MB | 504 tensors, 43.6 M parameters, 175 MB |
| One training step (for scale) | 277 (16 × 512 tokens) | 298 (4 × 512 tokens) |
| **Trainer, blocking:** clone the adapter on the GPU | 2.8 (3.3) | 3.8 (4.5) |
| **Trainer, blocking, alternative:** copy the adapter to CPU memory | 13.9 (31.9) | 28.8 (107) |
| Background: write a safetensors file to `/dev/shm` | 16.8 (20.2) | 68.3 (81.2) |
| Background: write to local disk with fsync | 32.4 (40.4) | 132 (143) |
| **Worker:** load the file onto the GPU | 17.2 (19.5) | 44.8 (73.1) |
| Worker: swap by in-place copy into existing adapter parameters | 2.1 (2.2) | 2.7 (2.9) |
| Worker: swap with `set_peft_model_state_dict` | 24.4 (37.4) | 31.0 (36.7) |
| Worker: swap with PEFT `hotswap_adapter_from_state_dict` | 20.2 (32.2) | 26.0 (26.2) |
| Worker's logits vs trainer's after each kind of swap, max difference | 0.0 | 0.0 |

The adapter weights are float32 even though the base model is bf16, which is why 10.1 M
parameters take 40 MB.

## What this says

* **Training pays about 3 ms per snapshot**, 1% of one training step, if it clones on the GPU and
  leaves the rest to a background thread. Copying to CPU on the training thread costs 14–29 ms,
  5–10% of one step. For comparison, an in-loop probe on Qwen3-0.6B took 2–3 s (layers and top
  heads) to 20–30 s (every head), which is why in-loop probing cost 15–40% of training time in
  the runs recorded in `base-patching-real-run.md` and `unsloth-spike-plan.md`.
* **The worker has the weights about 50 ms (0.6B) to 150 ms (8B) after the step**: CPU copy,
  write to `/dev/shm`, load, in-place swap. The lag a user sees will be the probe itself, not the
  transport.
* **All three ways of swapping are exact.** The in-place copy is ten times faster than either
  PEFT call and needs nothing from PEFT, but it requires the worker's adapter to have the same
  parameter names, which holds when the worker builds its model from the same configuration.
* Snapshots are small enough to keep: ten per run is 0.4 GB on 0.6B and 1.7 GB on 8B. One per
  step for a 1000-step run would be 40 GB and 175 GB, so the schedule, not the mechanism, sets
  the storage cost.

## What was not measured

* Trainer and worker were two models in **one process on one GPU**. A separate worker process,
  or a second machine, was not run. On a shared GPU the worker's probes will slow training by
  competing for it; that cost is not in these numbers.
* The background write was timed on an otherwise idle process, not while a training step was
  running, so contention between the writer thread and the training thread is not included.
* Training batches were random tokens, and the trainer was stock transformers + PEFT, not
  Unsloth. Unsloth's training step on Qwen3-0.6B was about 105 ms at this batch size in earlier
  runs, so the 3 ms clone would be nearer 3% of one of its steps.
* One machine, one run of each model.
