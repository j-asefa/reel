# Independent probe study: implementation (scripts/independent_probe)

Implements [independent-probe-study.md](independent-probe-study.md) without changing its design. Choices and open
questions: [amendments](independent-probe-amendments.md). Frozen inputs: `independent-probe-manifest.json`
(`python scripts/independent_probe/manifest.py verify docs/independent-probe-manifest.json`).

| Piece | File |
|---|---|
| constants, bars, seeds, GPU choice | `spec.py` |
| task generator, exact parser, splits, duplicate audit | `task.py` |
| five faults, collators, packing assertions | `faults.py` |
| probe files, capability cohort | `probes.py` |
| intervention suite, lesions, restoration | `suite.py`, `probing.py` |
| one fine-tune on a GPU (environment check first) | `run_one.py`, `envcheck.py` |
| secondary lesion run | `lesion_run.py` |
| blinded packets for arms B, C, A | `packets.py` |
| frozen judge (Sol 6.2 via `codex exec`, bubblewrap) | `judge.py` |
| scoring, randomization test, Holm, bars | `score.py` |
| CPU smoke checks | `smoke.py` (`packing`, `ordering`) |
| unattended resumable runner | `orchestrate.py`, `machine_job.sh`, `sky_task.yaml` |
| freeze and verify | `manifest.py` |
| cost estimate | `estimate.py` |

## Environment

One instance type (`gpu_1x_a6000`), one region (`us-south-2`), and the driver and torch build observed on the first
smoke machine, written to `environment.lock.json`. Every run starts with `envcheck`: a different GPU model, NVIDIA driver
or torch build exits 42 before training; the orchestrator then releases the machine (`sky down`, nothing to collect) and
requeues the jobs. Records store the same three fields, so `circuitreel changes` also warns on any pooled mismatch.
