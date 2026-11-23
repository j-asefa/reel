# Independent probe study: cost estimate from the smoke runs (2026-11-23)

Nothing here is approved spend. Price: Lambda `gpu_1x_a6000`, $1.09/h (API, 2026-11-23 15:30 UTC), us-south-2 only.

## What was measured (A6000, driver 580.105.08, torch 2.14.1+cu130; two machines agreed)

| Item | Measurement | Where it comes from |
|---|---|---|
| Boot to first SSH greeting | 10.3 min (rental-redacted), about 6 min (rental-redacted, rental-redacted) | rentguard `first_greeting` events |
| SkyPilot setup (venv, unsloth 2026.11.9) | about 5 min | job start after greeting |
| Model load + 20 training steps | 22 s for 20 steps (compile included) | attempt 1, three short runs, `train.json` (lost with the machine; seen in the log) |
| Training, 600 steps, batch 16 | **about 4.3 min** (snapshots written 16:32:07 to 16:36:22; 2.65 it/s) | attempt 2, spool timestamps and log |
| 200 held-out generations, 64 new tokens | 98 to 113 s | attempt 2 base `train.json`, attempt 1 short runs |
| **Primary-suite probing of 11 snapshots** | **not finished after 28 min** (killed at 17:05) | attempt 2, `clean-999` |
| Probing 3 snapshots (0, 60, 600), `ablation_batch=8` | **not finished after 35+ min** | `rental-redacted`, in progress at this writing; see the report for the final state |
| Why | One Python process at 105% CPU, GPU 15 to 35% busy, the stack in Unsloth's patched forward (`py-spy`): launch-bound, not GPU-bound | `py-spy dump` on the machine |
| `ablation_batch=64` | out of memory on the 48 GB A6000 (multi-token foil passes) | attempt 1 |

So training is cheap and **probing is the cost**. I could not measure it: no complete probe of one run exists, only
lower bounds. Any dollar figure below that uses probing time is a floor, not an estimate.

## Floor, using 35 min of probing per run (lower bound) and everything else as measured

Per run: 20 s load + 4.3 min training + 35 min probing + 1.9 min generation = about 41.5 min. Secondary lesion test: 3
checkpoints, at least 20 min each (not measured; the lesion script has not completed on a real machine).

| Per-rental limit | Runs per machine | Rentals | GPU hours (incl. 13 min boot+setup each) | GPU dollars | Wall clock, 3 at once |
|---|---:|---:|---:|---:|---:|
| 60 min (today's limit) | 1 (boot, setup, run and finish already use about 60 min) | 60 + lesion | 55 | about $60 | about 22 h |
| 150 min | 3 | 20 + lesion | 46 | about $50 | about 16 h |

Plus up to 19 min per rental in Lambda's `terminating` state if it is billed (unknown): up to about $7 to $20 more.
Judge passes: 225 (180 primary + 45 secondary) with `codex exec -m gpt-6.2-sol`; a 13k-token toy judge ran fine;
a real packet is larger, and this login does not meter dollars, so **judge cost is not estimable here**.

## Limits the run would need, if probing really is about 35 to 45 min per run

* per rental: at least 150 minutes and about $4 (the current $4 / 60 min cannot hold even one full run plus boot and finish);
* at once: 3; total: about $80 to cover the floor with a 30% margin.

## Recommendation (the owner decides)

Do not approve a ceiling on these numbers. The protocol's suite is launch-bound in Unsloth's patched forward, so its cost
is dominated by something that can probably be reduced without changing what is measured (larger intervention batches
now that memory per batch is known, or the Transformers attention path). That is an engineering question, not a design
change, but a change of probing path would need a dated amendment and a repeat of the smoke checks. One further timing
run on one machine (about $1) would turn the floor into a number.
