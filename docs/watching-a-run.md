# Watching a run: what is live, where the probing happens, and what moves

This page is the one place that says which parts of a run can be seen while it trains, which machine does the
work, and what has to be copied for it. Read it before choosing `probe`, `follow_gpu` or `weights` on `launch`,
and before telling someone what they can watch.

## Three machines, at most

| Name here | What it is |
|---|---|
| **this machine** | where reel runs: the MCP server, the app, the index |
| **the trainer** | where training runs: this machine (`start_training`, "this machine" in New run) or a rented one (`launch`) |
| **the follower** | a second rented GPU that probes the run while it trains (`launch(follow_gpu=...)`). Optional. |

A probe, replies or an export needs the model's weights, so it runs on a machine that has the snapshots. Which
machine has them is the whole question.

## What a snapshot weighs

A snapshot holds the weights that training changes.

| Kind of run | One snapshot | Why |
|---|---|---|
| LoRA, SmolLM2-135M, rank 8 | 1.9 MB (measured) | the adapter only |
| LoRA, Qwen2.5-7B, rank 8 | 10.1 MB (measured) | the adapter only |
| Full fine-tune, 7B in bfloat16 | about 15 GB (arithmetic, not measured) | every weight of the model |

So a LoRA run's snapshots can go anywhere cheaply, and a full fine-tune's cannot. Copying a full fine-tune's
snapshots to this machine is slow, fills its disk, and is paid for in rental time while it copies.

`launch(weights=...)` decides which snapshots come back to this machine: `"auto"` (the default) brings all of
them while the run's total stays under 2 GB and otherwise only the first and the last; `"all"`, `"ends"` and
`"none"` say it outright. The small records (loss, events, input checks, probe results) always come back.

## What is live and what is after

"Live" means seen on this machine while training is still going.

| What | Live? | Which machine does it | Needs snapshots on this machine |
|---|---|---|---|
| Loss, learning rate, gradient norm, step, events | live, always | the trainer writes, this machine reads | no |
| Input checks (`findings`) | live, from the first batch | the trainer writes, this machine reads | no |
| GPU use and the rental's limits | live when rentguard watches the rental | rentguard on this machine | no |
| Notices (finished, stopped, gone quiet, rental ended) | live | this machine | no |
| Probe curve, default (`probe="after"`) | **after training** | the trainer, once its GPU is free | no |
| Probe curve with `follow_gpu` | **live** (seen here within about 25 s of a snapshot) | the follower | no |
| Probe curve with `start_following` | live | this machine | **yes** |
| Replies at every snapshot (`replies`) | **with the probe**: live with `follow_gpu` or `start_following`, after training with the default | whichever machine probes | no |
| Replies to your own prompts (`start_replies`) | after training | this machine | **yes** (first and last) |
| Export: adapter, merged model, GGUF (`start_export`) | after training | this machine | **yes** (the step exported) |
| `compare_runs` | reads whatever is recorded so far | this machine | no |

Three things follow, and each has been got wrong before:

1. **The follower is the way to watch a large run.** With `follow_gpu` the snapshots never leave the provider:
   on Modal the follower reads the volume the trainer writes, on Hyperbolic it pulls from the trainer. Only the
   probe record comes home. This is the setting for a long or full fine-tune you want to check as it goes.
2. **Following from this machine (`start_following`) is for LoRA runs.** It probes the snapshots that were
   copied home, so it only sees every snapshot when `weights` brings every one home. For a run over 2 GB,
   `"auto"` brings the first and the last, and there is nothing to follow in between.
3. **A run training on this machine has no follower.** `start_following` is refused for it, because the probe
   would compete with the training for the same CPU or GPU. Its probe curve, replies and export come after
   training (`--probe-after` in the `lora` template). `trainer_elsewhere=true` is for a machine that really has a
   second, free GPU.

## Choosing

| The run | Use | You see while it trains |
|---|---|---|
| Short LoRA on a rented GPU | the default (`probe="after"`) | loss, checks, events; the probe curve at the end |
| Long LoRA on a rented GPU | `follow_gpu`, or `start_following` on this machine if it has a free GPU | the probe curve as it grows |
| Full fine-tune, or anything over 2 GB of snapshots | `follow_gpu` | the probe curve as it grows; snapshots stay on the provider |
| On this machine | nothing to choose | loss, checks, events; the probe curve at the end |

## What is not built

* **Live replies to your own prompts.** The probe asks four of the run's own probe prompts at every snapshot
  (greedy, 24 new tokens). A prompt you type is asked after training, on this machine, by `start_replies`.
* **Replies from a full probe.** Only an answers probe (the default) asks them; a probe with interventions does not.
* **A follower for a run training on this machine.** Nothing pushes local snapshots to a rented GPU.
* **`follow_gpu` on SkyPilot clouds (Lambda) and Slurm.** It is refused there; it is built for Modal and Hyperbolic.
* **Replies or export for a rented run whose weights were not brought home.** With `weights="none"`, or a step
  that `"auto"` left behind, there is nothing here to load. Export the step you want before the machine is gone
  by bringing it home (`weights="all"` or `"ends"`).

## What has been run

The follower has been run on LoRA runs only (SmolLM2-135M and Qwen2.5-7B, Modal and Hyperbolic; see the tables
in [reel's README](../packages/reel/README.md#probing-where-it-trains-and-following-on-a-second-gpu)). A full
fine-tune's snapshots moving between a trainer and a follower has not been run. Replies at every snapshot were seen arriving
during training on 28 November 2026: a 6,000-step SmolLM2-135M LoRA on a Modal A10 with a second A10 following,
ten of eleven snapshots answered here while it still trained, 0.27 s of generation per snapshot. Replies to
typed prompts and export have been run after training only, on runs trained on this machine.
