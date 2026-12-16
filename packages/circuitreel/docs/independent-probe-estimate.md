# Independent probe study: cost estimate from the smoke runs (2026-11-23)

Nothing here is approved spend. Price: Lambda `gpu_1x_a6000`, $1.09/h (API, 2026-11-23 15:30 UTC), us-south-2 only.

## What was measured (A6000, driver 580.105.08, torch 2.14.1+cu130; two machines agreed)

| Item | Measurement | Where it comes from |
|---|---|---|
| Boot to first SSH greeting | 10.3 min (cluster-redacted-3), about 6 min (cluster-redacted-2, cluster-redacted-1) | rentguard `first_greeting` events |
| SkyPilot setup (venv, unsloth 2026.11.9) | about 5 min | job start after greeting |
| Model load + 20 training steps | 22 s for 20 steps (compile included) | attempt 1, three short runs, `train.json` (lost with the machine; seen in the log) |
| Training, 600 steps, batch 16 | **about 4.3 min** (snapshots written 16:32:07 to 16:36:22; 2.65 it/s) | attempt 2, spool timestamps and log |
| 200 held-out generations, 64 new tokens | 98 to 113 s | attempt 2 base `train.json`, attempt 1 short runs |
| **Primary-suite probing, `ablation_batch=8`** | **step 0 (full): 1,061 s; step 60 (focus, 32 heads + groups): 201 s; step 600 (full): 1,062 s** (3 snapshots, 2,326 s with model rebuild) | `cluster-redacted-1`, `probe_time.json` |
| Whole-run probing, derived | 2 full + 9 focus probes = 2 x 1,061 + 9 x 201 = **about 3,930 s (65.5 min)**; attempt 2's real probe of all 11 snapshots was killed at 28 min, consistent with this | derived; not a measured whole run |
| Why | One Python process at 105% CPU, GPU 15 to 35% busy, the stack in Unsloth's patched forward (`py-spy`): launch-bound, not GPU-bound | `py-spy dump` on the machine |
| `ablation_batch=64` | out of memory on the 48 GB A6000 (multi-token foil passes) | attempt 1 |

So training is cheap and **probing is the cost**. I could not measure it: no complete probe of one run exists, only
lower bounds. Any dollar figure below that uses probing time is a floor, not an estimate.

## Estimate from the measured probe times

Per run: 20 s load + 4.3 min training + 65.5 min probing + 1.9 min generation = **about 72 min**. Secondary lesion test:
3 checkpoints, 20 min each assumed (generation is measured at about 110 s per 200 requests, five settings with and
without the lesion; the lesion script has not completed on a real machine, so this is a guess).

| | Value |
|---|---|
| Does one run fit today's 60-minute per-rental limit? | **No.** Boot and setup (13 min) + run (72 min) + finish (6 min) is about 91 min |
| Runs per machine | 1 (two would need about 160 min) |
| Rentals | 60 primary (the three lesion runs ride on clean seeds 100 to 102) |
| GPU hours | **about 86** (72 min x 60 plus 13 min boot per rental, plus lesion) |
| GPU dollars at $1.09/h | **about $94**; up to **about $114** if Lambda bills the 19-minute `terminating` state (unknown) |
| Wall clock, 3 at once | about 32 h |
| Judge | 225 passes (180 + 45) with `codex exec -m gpt-6.2-sol`; this login does not meter dollars, so judge cost is **not estimable**; a 13k-token toy judge ran |

## Limits the run would need

* per rental: about 105 minutes and about $2.5 (today's $4 / 60 min cannot hold one full run);
* at once: 3 (unchanged);
* total: about $125 (the estimate plus a 30% margin), against today's $20.

## Recommendation (the owner decides)

Probing is 91% of per-run time and is launch-bound in Unsloth's patched forward (one Python thread at 105% CPU, GPU
15 to 35% busy). Cutting it without changing what is measured is plausible (larger intervention batches now that
memory per batch is known; a second timing at `ablation_batch=24` was started but not finished: I ended the machine at 24 minutes into it to stop
spend, so there is no measurement of it). A change of probing path or batch size changes how the frozen
suite executes and needs a dated amendment plus a repeat of the smoke checks. Approving about $125 as written is the
other option; I would not launch anything on a smaller ceiling, because the study would stop incomplete.
