# What a streamed adapter snapshot costs

Measured 2026-11-21 on one H100 (Hyperbolic rental `rental-id`, terminated), torch 2.14.1,
stock transformers + PEFT, base model in bf16, LoRA r=16 on all seven projections.
Script: [`scripts/unsloth_spike/snapshot_bench.py`](https://github.com/j-asefa/em-weight-localization/blob/main/scripts/unsloth_spike/snapshot_bench.py).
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

## Two-machine check (bars fixed before the run)

Hyperbolic rents single-GPU machines only, so the trainer and the prober run on two H100
machines. Machine A trains (`snapshot_follow.py train`), writing its spool to `/dev/shm`.
Machine B pulls the spool with `rsync` once a second and probes it (`snapshot_follow.py probe`).
Qwen3-0.6B, Unsloth, bf16, LoRA r=16, SST-2, 1000 steps of 16 × 512 tokens, 10 snapshots plus
step 0, 24 probe prompts, the Unsloth adapter's default recorder settings (layers, 3-layer
windows, top-32 heads between full probes at step 0 and step 1000, direct attribution).

Runs on A, each in its own process: `warm` (30 steps, discarded), `plain1`, `plain2` (no
circuitreel), `snap` (snapshots only, B following live), `inloop` (in-loop recorder and
snapshots on the same run; B probes that spool after it finishes).

* **S1, training is not slowed.** `snap`'s timed loop is at most 3% longer than the mean of
  `plain1` and `plain2`. Both plain times are reported so the run-to-run spread is visible.
* **S2, the trainer is barely blocked.** Total clone time over the 11 snapshots is at most
  0.5% of `snap`'s timed loop.
* **S3, the follower keeps up.** B, started before training and following with
  `backlog="all"`, probes all 11 snapshots, and for every snapshot from step 300 to step 900
  the lag (snapshot taken to probe finished, by the two machines' clocks) is at most that
  probe's own duration plus 5 s. The 5 s covers the one-second sync, the poll and clock offset
  between the machines, which is measured and reported.
* **S4, same numbers as in-loop.** For the `inloop` run, the record B makes from the spool and
  the record A made in the loop have the same steps, the same focus heads at every step, the
  same set of interventions per observation, and differ by at most 0.05 logits in any baseline
  margin, any paired effect on the margin, and any direct-attribution value. The exact maxima
  are reported.
* **S5, one GPU is refused.** A prober started on machine A's GPU with `follow` against a
  running spool exits with the "probe after training" refusal and records nothing.

Reported, not gated: `inloop`'s timed loop against the plain mean (the cost streaming removes),
per-snapshot lag and probe time, snapshot size, and the sync delay.

### Results (2026-11-22, one H200, Hyperbolic rental `rental-id`, 00:28–00:49 UTC, about $1.60)

Only one machine could be rented. Two H100 requests and the second H200 request never started
(12, 12 and 21 minutes of waiting; not billed), so everything ran on machine A and **S3 was not
run**. Raw: `spike_out/follow_*.json`.

| Bar | Result |
|---|---|
| S1, training is not slowed | **pass**. `plain1` 84.17 s, `plain2` 84.85 s (mean 84.51), `snap` 84.53 s: +0.02%. Nothing was following live, so this is the cost of writing snapshots alone. |
| S2, the trainer is barely blocked | **pass**. 11 snapshots of 40.4 MB: 0.033 s of clone time in total, 0.04% of the loop; largest single clone 6.5 ms. |
| S3, a follower on another machine keeps up | **not run**: no second machine. |
| S4, same numbers as in-loop | **fail as written**. Same steps; baseline margins differ by 0.0 and direct attribution by 0.0, so the prober had exactly the trainer's weights. But the focus sets differ in 1 head of 32, and paired effects differ by up to 1.06 logits (bar: 0.05). Diagnosis below. |
| S5, one GPU is refused | **pass**. A prober on the training GPU with `follow` against a running spool exited with the "probe after training" refusal and wrote no record. |

Reported: the `inloop` run's loop took 103.03 s, 21.9% more than plain, for 11 probes. Probing the
same spool afterwards took 18.8 s (4.6 s for the full probe at step 0, 1.2–1.4 s for each cheap
probe, 3.1 s at step 1000). The work is the same size; it moved off the training clock.

### Why S4 failed: 16-bit results differ between processes on this stack

The mismatch is not caused by snapshots. Three further checks on the same machine
(`follow_isolation.json`, `follow_compare_prober_vs_prober.json`):

* **One process is exactly repeatable.** Probing the step-1000 snapshot twice in one prober
  process gives identical baselines, untouched copies, and zero- and mean-ablation values for
  every head and layer. Running 20 training steps with learning rate 0 in that process and
  probing again changes nothing either.
* **Two prober processes on the same spool disagree with each other**, by more than the
  prober disagrees with the in-loop record: baseline margin up to 0.25 logits, direct
  attribution up to 0.19, a single prompt's paired effect up to 3.9 logits, and a different
  focus set.
* The frozen-weight fingerprint and the parameter set matched in every case.

So on Unsloth in bf16, the same weights give slightly different logits from one process to the
next and identical logits within a process. The likely cause is that kernels are chosen once per
process; that was not investigated. This is the same order as the bf16 uncertainty already
measured for this stack (`unsloth-spike-plan.md`: about 0.5 nats median, up to 2), and it applies
to any two runs of circuitreel on this stack, in-loop or not. What streaming changes is that the
probe always runs in a different process from training.

Not established: how far **prompt-averaged** effects differ between processes (the records were
not kept after the rental ended), and whether a float32 prober agrees across processes. On CPU in
float32 the test suite requires a spool probed afterwards to equal the in-loop record exactly,
and it does. A restated S4 would compare prompt-averaged effects, or use a float32 prober; that is
the owner's call and would be fixed before a new run.

## Second check: two GPUs on one machine (bars fixed before the run)

One 8-GPU machine (Hyperbolic RTX 6000 Pro × 8; the only multi-GPU option offered besides
8 × H200). The trainer uses GPU 0 and probers use GPU 1, each process seeing only its own GPU.
Same model, data and settings as the two-machine plan above; the spool is in `/dev/shm` and is
read directly, with no file sync. Records are copied back this time.

* **S1b, training is not slowed with a live follower.** `snap`, with a prober on GPU 1
  following live, is at most 3% longer than the mean of `plain1` and `plain2`.
* **S3b, the follower keeps up.** That prober (`backlog="all"`, started before training)
  probes all 11 snapshots, and for every snapshot from step 300 to step 900 the lag from
  snapshot taken to probe finished is at most that probe's own duration plus 2 s.
* **S4a, same conclusions as in-loop (restated S4).** For the `inloop` run, compare the in-loop
  record with the record a bf16 prober makes from its spool. Per cell (a step and an
  intervention, zero and mean ablation, logit margin, all 24 prompts pooled), the two
  prompt-averaged effects differ by no more than the wider of the two cells' 95% bootstrap
  half-widths (`circuitreel.stats.run_stats`) in at least 95% of the cells recorded in both.
  Reported: the largest difference of means, and the share of cells with the same verdict.
* **S4b, a float32 prober is repeatable across processes.** Two prober processes that hold the
  bf16 base cast to float32 (`allow_cast`) probe the `inloop` spool. Their per-prompt baseline
  margins and paired effects differ by at most 0.001 logits and their focus heads are the same.

Reported, not gated: the same per-prompt and prompt-averaged comparisons for two bf16 prober
processes; for two bf16 probers run with deterministic settings (`use_deterministic_algorithms`,
`CUBLAS_WORKSPACE_CONFIG`, cuDNN benchmark off); and for the float32 prober against the in-loop
bf16 record, which shows how far 16-bit probing is from 32-bit on the same weights.

### Results of the second check (2026-11-22, RTX PRO 6000 Blackwell × 8, rental `rental-id`, 04:06–04:22 UTC, about $5.50)

Run unattended by `scripts/unsloth_spike/follow_driver.sh`; trainer on GPU 0, probers on GPUs
1–6. Raw: `spike_out/follow_*.json`, `spike_out/driver.log`. The full records are kept locally
in `replays/follow/` (not committed, 6 files). An earlier rental of the same machine type
(`rental-id`) ran nothing: the agent's session was interrupted after it started and the
safety timer ended it after 45 minutes, about $15.

| Bar | Result |
|---|---|
| S1b, training is not slowed with a live follower | **pass**. `plain1` 112.64 s, `plain2` 112.81 s (mean 112.73); `snap` with a prober following on GPU 1: 113.87 s, +1.0%. |
| S3b, the follower keeps up | **pass**. All 11 snapshots probed in order, none skipped. From step 300 to 900 the lag was 0.69–0.84 s for probes that took 0.61–0.63 s. The full probes lagged 2.9 s (step 0, a 2.4 s probe) and 1.7 s (step 1000). |
| S4a, same conclusions as in-loop | **pass, and exactly**. 3,534 cells compared; every prompt-averaged effect, every verdict, every per-prompt baseline, paired effect and direct-attribution value, and the focus heads at every step are identical between the in-loop record and the prober's. |
| S4b, a float32 prober is repeatable | **not run**. Both float32 probers failed before probing: after `model.float()` Unsloth's forward mixes bf16 and float32 tensors ("expected mat1 and mat2 to have the same dtype"). A float32 prober for an Unsloth-trained adapter needs a different construction; none was tried. |
| One GPU is refused (repeat of S5) | **pass**, same refusal. |

Reported:

* The `inloop` run took 121.70 s, 8.0% more than plain (the recorder reports 6.1% for the probes
  after step 0). On the H200 the same settings cost 21.9%; that GPU trains this model faster, so
  the same probes are a larger share.
* Trainer blocked for 0.022 s in total over 11 snapshots; largest single clone 3.5 ms.
* **Two bf16 prober processes agreed exactly on this machine**, as did two run with deterministic
  settings (which took 19 s against 11 s). This contradicts the H200 run above, where two prober
  processes on the same spool differed by up to 0.25 logits in a baseline and 3.9 in one effect.

### What the two runs together say about repeatability

On the RTX PRO 6000 machine, processes on different GPUs of the same model give bit-identical
probe results, in-loop or from snapshots. On the H200, separate processes on the same GPU did
not, while one process was exactly repeatable. So the cross-process difference is **not a
property of circuitreel, of snapshots, or of Unsloth in bf16 as such**; it appeared on one
machine and not on another. What differed between them: GPU model (H200 vs RTX PRO 6000
Blackwell), and on the H200 the processes ran one after another on a GPU that had just been used
for training. Which of these matters, or whether it was something else about that machine, is
not known. One run on each.

Practical reading: a record made by a prober can equal the in-loop record exactly, and did here.
Before relying on per-prompt agreement between two processes on a given machine, check it: probe
the same spool twice and compare. `circuitreel preflight --model BASE --loader peft|unsloth` does this in
about a minute after the model loads: it starts two fresh processes that hold the same fixed adapter,
compares their records and exits 1 if they differ (0 if identical, 2 if it could not run);
`scripts/process_repro/preflight.py` is the fixed Qwen3-0.6B/Unsloth/bf16 version of it. Run it once on any new machine type; see "Two-process preflight" in
`docs/cross-process-repro.md`. Records made on different GPU models or torch builds are expected to
differ, so compare across machines only after reading that document.
