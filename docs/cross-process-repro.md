# Do the same weights give the same logits in two processes? (Unsloth, bf16)

Plan and bars written 2026-11-23, before renting; results are added below. Branch
`exp/process-repro`. Background: `docs/snapshot-streaming-measurements.md`, "Why S4 failed" and
"Second check".

## The question

Two single runs disagree. On a Hyperbolic H200, two prober processes probing the same spool one
after another on the same GPU (which had just trained) differed by up to 0.25 logits in a
baseline margin and 3.9 logits in one prompt's paired effect, while one process was exactly
repeatable. On a Hyperbolic RTX PRO 6000 × 8, probers on different GPUs agreed exactly, with and
without deterministic settings. The two runs differed in GPU model and in layout (one shared GPU,
sequential processes, against one GPU per process). This run separates those two as far as
Lambda's GPUs allow.

## Design

No training. Each prober process (`scripts/process_repro/repro_probe.py`) loads Qwen3-0.6B
(revision c1899de) through Unsloth 2026.11.9 in bf16, exactly as `snapshot_follow.py` does, puts a
fixed LoRA adapter (r=16, all projections) into it at five steps, and records one probe per step
with the Unsloth adapter's default recorder: 24 probe prompts (`unsloth_spike/common.py`), focus
on the top 32 heads between full probes at steps 0 and 4, 3-layer windows, zero and mean
ablation, direct attribution. The adapter values come from a CPU generator seeded by each
parameter's name (`lora_B` scaled by 0.003 × step, so step 0 is the base model), so every process
and every machine holds the same bytes; their SHA-256 is recorded per step and must match.

Per machine (`scripts/process_repro/driver.sh`, run as the SkyPilot job):

| Pair | Layout | Deterministic |
| --- | --- | --- |
| `within`: `shared_a` against a second recorder in the same process | one process | no |
| `shared`: `shared_a`, then `shared_b` | one GPU, one process after the other (the H200 layout) | no |
| `det_shared` | same | yes |
| `split`: `split_a` on GPU 0 and `split_b` on GPU 1 at the same time (multi-GPU machines only) | one GPU each (the RTX layout) | no |
| `det_split` | same | yes |

Deterministic settings are the second check's: `CUBLAS_WORKSPACE_CONFIG=:4096:8`, cuDNN
deterministic, benchmark off, `use_deterministic_algorithms(warn_only=True)`.

Machines: up to three GPU models, chosen from what Lambda has capacity for at launch, with at
least one multi-GPU type so both layouts run on one machine. Capacity at planning time
(2026-11-23 08:54 UTC, Lambda API): RTX 6000 (Turing), A6000 ×1 and ×2, A10, A100 ×1. No H200,
H100 or GH200 had capacity, and Lambda's catalogue as SkyPilot shows it has **no H200 at all**,
so the original machine cannot be reproduced. Planned: `gpu_2x_a6000` (both layouts), `gpu_1x_a100`
and `gpu_1x_a10` (shared layout). An H100 replaces one if it has capacity at launch. The RTX
6000 (no native bf16) is left out of the experiment.

Not reproduced by design: the H200's processes ran on a GPU that had just been used for training.
Here nothing trains.

## Bars (fixed before the run)

A pair **agrees exactly** when both records have the same steps, the same focus heads at every
step and the same interventions per observation, the adapter hashes are equal, and the largest
absolute difference is 0.0 in every baseline margin and log-probability, every paired effect
(margin and log-probability) and every direct-attribution value
(`snapshot_follow.py compare`). Otherwise it **differs**, and the maxima and the prompt-averaged
comparison are reported.

* **G0, the setup is valid (per machine, must pass).** `within` agrees exactly and the adapter
  bytes are identical in every record on the machine. A machine that fails G0 is not interpreted.
* **Reading the results (decided now):**
  * **Layout explains it**: on the multi-GPU machine `shared` differs and `split` agrees exactly.
  * **GPU model explains it** (among Lambda's models): `shared` differs on at least one GPU model and
    agrees exactly on at least one other.
  * **Not reproduced**: every `shared` and `split` pair agrees exactly on every machine. Then the
    H200 result was not reproduced on any Lambda GPU in either layout, and what is left untested
    is the H200 itself (and Hopper in general, unless an H100 ran) and the preceding training on
    the same GPU.
  * **Differs everywhere**: `shared` and `split` both differ wherever they ran. Neither explanation;
    the cause is something both layouts share (software versions differ from the 2026-11-22 runs
    and are recorded).
  * Anything else is reported per machine as mixed.
* **Reported, not gated:** `det_shared` and `det_split` (if a non-deterministic pair differs and its
  deterministic twin agrees, that points to kernel selection); `det_vs_nondet` (how far the
  deterministic settings move the numbers); `shared_vs_split`; records of the same adapter compared
  across GPU models (expected to differ, since kernels differ); load and probe times.

## Renting and the tooling comparison

All renting goes through SkyPilot 0.14.3 on Lambda (`sky launch -i 10 --down`, with rentguard's
admin policy). Every machine gets a `rentguard start` watch the moment its instance appears and
ends through `rentguard finish`. Owner limits in `~/.config/rentguard/config.json`: $4 and
60 minutes per rental, 3 rentals at once, $20 in total. One detached local script
(`scripts/process_repro/orchestrate.py`) does everything paid, and saves SkyPilot's view
(`sky status`, `sky status -r`, `sky cost-report`), rentguard's view (`rentguard status --json`,
`summary.md`) and Lambda's instance list at launch, mid-run and after teardown.

After the experiment machines, on the cheapest type that starts (RTX 6000 at planning time):

1. **GPUs idle for 10 minutes while a job runs** (`sleep 600` as the SkyPilot job).
2. **Network blocked from inside** (iptables DROP on INPUT and OUTPUT) once the idle job ends.
3. **`sky launch` killed mid-way and retried** on a fresh rental: does a second instance appear at Lambda?
4. **One instance rented directly through Lambda's API**, outside both tools: does either report it?
   Terminated by hand within 10 minutes.

For each: whether each tool noticed, after how long, what it did, and what was billed meanwhile.
Every instance's time in `terminating` is recorded from Lambda's API.

## Results

(Filled in after the run.)

## Friction log

(Kept during the run; each entry marked SkyPilot alone handled it, rentguard handled it, or neither.)
