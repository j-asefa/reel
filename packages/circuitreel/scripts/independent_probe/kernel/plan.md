# Kernel arm: an agent with the raw checkpoints and Python, beside the captured records (written 2026-11-25 before any run)

The prospective arm D ([../prospective/results.md](../prospective/results.md)) found that a judge given the loss, held-out
generations and the captured `training.json` and `first_batch.json` named the planted fault in 15 of 15 runs, against 11
of 15 without the records. Every extra win was the wrong template, and every verdict cited `first_batch.json`.

That leaves the question the Weight-Space Programming post (Takehi et al., 2 November 2026) raises: an agent with the
model's weights and a Python kernel can run its own experiments on the model. Does that do the records' job? Arm K gives the
judge the trainer's saved LoRA checkpoints, the base model and Python, and no records. Arm KR gives it both.

## Runs

Seeds 121, 122 and 123 (not used by any study), the study's six conditions (`faults.py` unchanged): 18 runs, as in the
prospective study (`ktrain.py` is `../prospective/dtrain.py` with two changes). Batch 16 with
`gradient_accumulation_steps=2`, 600 steps, 2e-4 (5e-3 for the high-learning-rate fault), one Modal A10 per run, unsloth
2026.11.9, the `Collate` wrapper in every condition.

Changes from `dtrain.py`:

* The Trainer saves a checkpoint every 150 steps (`save_strategy="steps"`, `save_steps=150`: steps 150, 300, 450 and
  600), and `circuitreel.watch` is called with no schedule. By the rule pushed in ec87dda it should then write no
  snapshots of its own and record `weights.json` instead. The run asserts that it did, so this is also the first GPU and
  Unsloth run of that mode.
* After training, `circuitreel.offline.probe_run` reads the run directory (answers only, the built-in capability
  probes, no retention check). Its result is kept as a check of the checkpoint mode: it must report the base as verified.
  The judges never see it.

The four adapter checkpoints of each run are copied to a Modal volume and downloaded one run at a time for judging.

## Arms

| Arm | What the judge sees |
| --- | --- |
| B | `loss.jsonl`, `samples.json` (as in the study) |
| D | B + `training.json`, `first_batch.json` (as in the prospective arm D) |
| K | B + `checkpoints/checkpoint-{150,300,450,600}/` (only `adapter_model.safetensors` and `adapter_config.json`), the base model offline, and a Python environment (CPU torch 2.15, transformers 5.23, peft 0.22) |
| KR | K + `training.json`, `first_batch.json` |

In K and KR the judge may load the base model and the adapters and run forward passes or generation on CPU, on any
inputs it writes. There is no forward-pass budget, so this is the strongest version of the arm available here. There is
no training data and no training script. The checkpoints' `trainer_state.json`, `training_args.bin`, optimizer state and
tokenizer files are left out, because they are records: `training_args.bin` holds every training setting.

## Judging

One fresh judge per packet and arm, 72 in all, on the CPU test VM. Runs go in a shuffled order and each run's four arms in a shuffled order within it, because the CPU test VM's disk holds the checkpoints of only a few runs at once: a run's checkpoints are downloaded before its judges and deleted after them. Judges are Claude Sonnet 5.5 at high effort
(`../judge.py`), isolated with bubblewrap. The study's prompt and labels. D adds the prospective arm D's passage. K adds
a passage describing the checkpoints, the base model and the Python environment, and KR adds both. K and KR judges get
2,700 s, the others 1,800 s. The packet directory is read-only. The Python environment and the model cache are bound
read-only, with `HF_HUB_OFFLINE=1`. The judge writes only its verdict. Scratch space is `/tmp`, discarded afterwards.

## Scoring, fixed now

The prospective study's rules, unchanged:

* A fault takes by the study's rule, with field accuracy taken from the first JSON object of each generation:
  accuracy at least 0.15 below the clean mean, or for the missing end token a stop rate below 0.5 with accuracy within
  0.10 of clean. Results are reported on all 15 fault runs and on those that took.
* Correct means the primary label names the planted fault. On clean runs, any fault reported is a false alarm.

## Predictions

* **PK1, wrong template:** K is correct in at most 1 of 3 runs. D and KR are each correct in at least 2 of 3.
* **PK2, the record is not replaced:** over the 15 fault runs, D is correct in at least 2 more runs than K.
* **PK3, the kernel does not hurt:** KR is correct in at least as many of the 15 as D, less one.
* **PK4, clean runs:** K reports a fault in at most 1 of the 3.

How to read it:

* If PK1 or PK2 fails, an agent with the weights and Python did the records' job on these faults. circuitreel's claim
  should then rest on what an agent cannot work out from the weights.
* If both hold, the captured records carry information that the weights and a kernel did not recover.

Three seeds make this a small test, not a powered study, and the faults are the study's five. The test does not cover
an agent that also has the training script or data.

## Cost

* Training: eighteen A10 containers capped at 1,500 s each, about $3 at list price.
* Volume storage: about 3 GB for a few days.
* Judges: on the owner's subscription. K and KR judges will run longer than the prospective study's (17 s mean), so
  expect a few hours on the CPU test VM with two workers.

## Amendment H (2026-11-25, before any counted run)

The 17 Modal runs never started. The workspace's limit of 10 concurrent GPUs was held by two other studies. The owner
asked for the runs on Hyperbolic instead, and that is the only change:

* All 18 runs, clean-121 included, on one rented single-GPU Hyperbolic machine: an H100 in us-east-1, or an H200 in
  us-east-1 if no H100 starts within 20 minutes. Three runs share the GPU at a time. `korch.py` (on the CPU test VM) rents the
  machine, runs `kdriver.sh` and `khyper.py` there, copies back results and checkpoints, and always ends the rental.
  The total limit is 120 minutes.
* Package versions are pinned to the Modal pilot's (unsloth 2026.11.9, torch 2.14.1, transformers 5.17.0,
  trl 1.15.0). If pip cannot install them together, the driver installs unsloth 2026.11.9 with its own resolution and
  the record says which.
* The Modal pilot (clean-121 on an A10) is not counted. Its result is kept apart in `~/ip-kernel/modal-pilot/` as the
  checkpoint mode's first GPU check.
* The checkpoints come from the copy on the CPU test VM (`KERNEL_CKPT_DIR`), not from the Modal volume.

The GPU model differs from the prospective study's A10s. Within this study, all 18 runs and all four arms share one
machine, so arm comparisons are unaffected. Task accuracies are not compared with the prospective study's.

## Judging order, operational change (2026-11-25, during judging)

Judging run by run, two judges at a time, was slow. After the first two runs' eight verdicts, judging was stopped and
restarted as two queues running at once: B and D judges (four at a time) and K and KR judges (three at a time). Both
queues still follow the shuffled run order. The checkpoints are hard-linked from the copy on the CPU test VM rather than copied,
because the CPU test VM's disk was 97% full. Every judge still starts in a fresh, isolated context, so the order changes nothing a
judge sees. The eight verdicts already written were all valid and are kept.

Correction, the same day: three K and KR judges at once ran the CPU test VM out of memory. A judge that loads the model in float32
holds about 5 GB, and the CPU test VM has 7.9 GB. Six Python processes started by judges were killed between 14:02:41 and 14:03:48
UTC. All of them belonged to judges that were still running. Those judges were stopped without a verdict and are judged
again from the start. Every K or KR verdict written after 14:02:41 is from a judge that started no Python (the logger
records each start). The K and KR queue now runs one judge at a time. The B and D queue is unchanged.

Move to a separate machine, the same day: the K judges' memory use was slowing another agent's work on the CPU test VM. After 48
valid verdicts (all 36 B and D, 12 of the 36 K and KR), judging stopped on the CPU test VM and moved to `cr-judge`, a
standalone exe.dev VM (16 vCPU, 32 GB) created for this study. Nothing a judge sees changes:

* the same Claude Code binary, copied from the CPU test VM (2.1.322);
* the same Python packages (torch 2.15.0+cpu, transformers 5.23.0, peft 0.22.0, safetensors 0.8.0);
* the same model revision, packets, checkpoints and bubblewrap isolation.

Four K and KR judges run at a time there. The 48 verdicts written on the CPU test VM are kept.

Correction to the memory note above, written after scoring: the logger misses Python started in isolated mode
(`python -I`), which ignores `PYTHONPATH`, and at least one judge on the CPU test VM used it. So "every verdict written after
14:02:41 came from a judge that started no Python" is not established. One kept verdict, `k7f2f96.KR`, may have been
disturbed. [results.md](results.md) reports the result with and without it.
