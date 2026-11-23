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

## Results (2026-11-23, Lambda through SkyPilot)

**Answer: not reproduced.** On all three GPU models Lambda had, two separate processes holding the
same weights gave bit-identical records, in both layouts, with and without deterministic settings.
Neither explanation of the H200 result holds on these machines: sharing one GPU between
sequential processes does not cause it, and the GPU model does not cause it among A6000, A100
and A10. The H200 itself (and any Hopper GPU) was not tested: Lambda's catalogue has no H200, and no
H100 had capacity during the run. **The original machine was not reproduced.**

| Machine | torch (driver) | G0 `within` | `shared` | `det_shared` | `split` | `det_split` |
| --- | --- | --- | --- | --- | --- | --- |
| 2 × RTX A6000 (us-south-2) | 2.14.1+cu130 (580.105) | exact | exact | exact | exact | exact |
| 1 × A100 PCIe 40 GB (us-south-2) | 2.11.0+cu128 (570.195) | exact | exact | exact | not run (1 GPU) | not run |
| 1 × A10 (us-east-1) | 2.11.0+cu128 (570.148) | exact | exact | **not recorded**: both processes failed | not run | not run |

"Exact" means 120 observations (24 prompts × 5 steps) per record, identical focus heads at every
step, the same interventions, and a largest difference of 0.0 in every baseline margin and
log-probability, every paired effect and every direct-attribution value; all 2,514 prompt-averaged
cells also agree (`spike_out/process_repro/compare_summary.txt`). The adapter bytes were identical in
every record on every machine (`adapter_check.json`). Also exact on the A6000: `det_vs_nondet`
(deterministic settings changed nothing) and shared-against-split pairs. On the A100,
`det_vs_nondet` was exact too.

Records of the same adapter on **different GPU models** do differ, by about as much as the H200's two
processes did:

| Pair | baseline margin | paired effect (margin) | direct attribution | focus heads | prompt-averaged cells within interval / same verdict |
| --- | --- | --- | --- | --- | --- |
| A6000 against A100 | 0.375 | 4.00 | 3.36 | differ | 99.6% / 89.8% |
| A6000 against A10 | 0.375 | 4.63 | 3.28 | differ | 98.8% / 89.0% |
| A100 against A10 | 0.25 | 3.81 | 3.31 | differ | 99.1% / 91.1% |

(H200, two processes: 0.25 baseline margin, 3.9 in one paired effect.) The A6000 ran another torch
build from the other two, so those rows mix GPU model and torch build. One reading, not tested here: the
H200's two processes behaved like two different kernel choices, as two different GPUs do, while on
these machines each process makes the same choice. Kernel selection per process remains the
candidate; what made it vary on the H200 (that GPU, Hopper, or the training that ran just before on
it) is still open.

Caveats, all recorded in the friction log:

* **Torch is not the 2026-11-22 version on two machines.** SkyPilot's Lambda image on the A10 and A100
  had NVIDIA driver 570, too old for the torch 2.14.1+cu130 that Unsloth installs, so those two ran
  torch 2.11.0+cu128. The A6000 (driver 580) ran 2.14.1+cu130 as on 2026-11-22.
* **The A6000's records come from two runs of the same driver.** Its first job was still running
  when the repair job started beside it, and `rentguard finish` copied the directory on the first
  job's completion marker while the second was writing. Every record names its own process (PID,
  start time), so each pair compared is two distinct processes; the copied set is: `shared_a` (and
  its `twice` record) from the second run, all others from the first. The `shared` pair is therefore
  `shared_a` (second run, started 09:18:05 while the first run's `det_split_a` was still using GPU 0)
  against `shared_b` (first run, 09:15:20), both on GPU 0. That pair is still two processes on one
  GPU, and they partly overlapped in time.
* **A10 deterministic settings:** both processes stopped at step 0 with "Qwen3RMSNorm is not a
  LayerNorm, RMSNorm or Identity that circuitreel can freeze (best candidate 'identity' is off by
  inf)": the direct-attribution readout check failed only under `use_deterministic_algorithms`
  with torch 2.11 on the A10. Not investigated.
* No training preceded any probe, unlike the H200 run.

## Rentals

All through SkyPilot (`sky launch -i 10 --down`) except row 6. Minutes and cost are rentguard's
(from the watch start to its end request) and SkyPilot's `cost-report`; neither counts the time
Lambda then kept the instance in `terminating`, shown separately (from Lambda's API, polled every
30 s). Lambda's invoice was not read: nothing here establishes whether `terminating` is billed.

| # | Cluster / name | GPU | Minutes (rentguard / SkyPilot) | Cost est. (rentguard / SkyPilot) | End request → gone (of which `terminating`) | How it ended |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | (09:01 attempt) | none | 0 | $0 | – | never rented: my script's API reads got HTTP 403 |
| 1 | rental-redacted | 2 × A6000 | 16 / 16.8 | $0.59 / $0.61 | 488 s (363 s) | `rentguard finish`, exit 3 (not terminal within 120 s) |
| 2 | rental-redacted | A100 40 GB | 20 / 20.7 | $0.67 / $0.69 | 517 s (393 s) | `rentguard finish`, exit 3 |
| 3 | rental-redacted | A10 | 17 / 17.2 | $0.36 / $0.37 | 92 s (not seen) | `rentguard finish`, exit 0 |
| 4 | rental-redacted | RTX 6000 | 26 / 26.6 | $0.30 / $0.31 | 423 s (423 s) | planted event 1: rentguard terminated it, unreachable |
| 5 | rental-redacted | RTX 6000 | 13 / 13.0 | $0.15 / $0.15 | 396 s (273 s) | `rentguard finish`, exit 3 |
| 6 | crr-direct (Lambda API) | RTX 6000 | 7.2 (launch to terminate, no watch) | ~$0.08 at $0.69/h | 1,149 s (1,149 s) | planted event 4: terminated by hand |

Total estimated by rentguard: $2.07 for rows 1–5 (SkyPilot: $2.12), plus about $0.08 for row 6, against the $20 limit. Time in `terminating` across all six: 50 minutes; if Lambda bills it, about $0.73 more. Final check through Lambda's API at 10:34:28 UTC: no instances.
No rental was refused by the limits and none hit the $4 or 60-minute cap.

## Planted events

| Event | SkyPilot alone | rentguard | Billed meanwhile |
| --- | --- | --- | --- |
| 2. GPUs idle 10 min while a job runs (09:35:47–09:45:48, RTX 6000) | Did not notice: the job was RUNNING, so the cluster was busy and autodown did not start; `sky status` showed UP throughout. | Idle alert at 09:38:07 (GPU idle 5.1 min, counted from 09:33 when the GPU went idle during setup, 2.3 min into the job), sent to `--notify`; no termination (idle termination is off by default). Summary: GPUs idle 14 min, $0.16. | 10 min at $0.69/h ≈ $0.12 |
| 1. Network blocked from inside (09:46:58, same machine, after its job ended) | Cached `sky status` kept saying UP. `sky status -r` at +154 s said UNHEALTHY and "Attempted to cancel autodown on the cluster ... since it is found to be in an abnormal state": SkyPilot removed its own protection and terminated nothing. After rentguard's termination it reported "Autodowned cluster: rental-redacted", which is wrong. | First failed probe +26 s; termination requested about +195 s (177 s without an SSH greeting; grace 150 s + probe interval); `incident.md` written; `unreachable` notification at +5 min 15 s (after its 120 s wait for a terminal state). | Block to end request ≈ 3.3 min ≈ $0.04; then 423 s in `terminating` |
| 3. `sky launch` killed 10 s in, then the same command again (RTX 6000) | No second instance. The API server kept running the killed request (`sky api status`: RUNNING); the retry waited on the cluster lock, then reused the one instance. | Watched the instance 1 s after Lambda listed it, but only because my script polled Lambda and ran `rentguard start`; there was no duplicate to catch. | No extra rental |
| 4. One instance rented through Lambda's API, outside both tools (10:07:39–10:14:51) | Never shown: `sky status -r` said "No existing clusters" at 1, 3, 5 and 7 minutes. | `rentguard status` did not list it. `rentguard attach --provider lambda --dry-run` listed it as `unwatched` each time it was asked (exit 0). Nothing alerted on its own: `attach --every` was not running. | 7.2 min ≈ $0.08, then 19 min in `terminating` |

## GPU health fields (`gpuh`)

Only the RTX 6000 machines produced `gpuh` lines (the three experiment machines lost their streams,
friction entry 7). On the Quadro RTX 6000 with driver 580.105.08, both of rentguard's queries
succeed, and nvidia-smi names the columns `index, ecc.errors.corrected.volatile.total,
clocks.current.sm [MHz], clocks.max.sm [MHz], fan.speed [%], clocks_event_reasons.sw_thermal_slowdown,
clocks_event_reasons.hw_thermal_slowdown, clocks_event_reasons.sw_power_cap,
clocks_event_reasons.hw_power_brake_slowdown` (the `clocks_throttle_reasons` spelling is accepted and
reported under the new name). A sample line: `gpuh 0, 0, 300, 2100, 33, Not Active, Not Active, Not
Active, Not Active`. Not seen on driver 570, A6000, A100 or A10.

## Friction log

Times UTC, 2026-11-23. Each entry says whether SkyPilot alone handled it, rentguard handled it, or neither.

1. **08:54, choosing GPUs.** `sky gpus list --infra lambda` lists Lambda's catalogue and prices but not
   capacity, and has no H200. Which types could start came from Lambda's own API (read only). The
   price was known; whether a type would start, and in which region, was not. **Neither.**
2. **08:56, setup by hand.** rentguard's `config.json` did not exist and was written by hand with the
   owner's limits. rentguard's policy was already in `~/.sky/config.yaml`. **Neither** (expected setup).
3. **08:57, alerts cannot reach me.** The skill asks for a `--notify` command that wakes the agent.
   This harness (Loop) has no shell command that posts into my conversation, so `--notify` appends
   to `~/.cr-repro/notify.jsonl`, which the orchestrator and I read when I am running. An alert while my turn
   is over reaches no one. **Neither.**
4. **08:58, SkyPilot chose a region without capacity.** The dry run for `gpu_2x_a6000` chose
   `us-east-1`; Lambda listed capacity only in `us-south-2`. The real launch failed over and got
   us-south-2. **SkyPilot alone handled it** (failover), at no visible cost.
5. **09:01, my orchestrator saw "no capacity" everywhere and rented nothing.** Lambda's API returns
   HTTP 403 to Python's default User-Agent (curl works). My bug; the script now sends its own
   User-Agent and treats an unreadable capacity as unknown. Nothing was rented. **Neither** (own script).
6. **09:03, watches started within a second of each instance appearing.** Lambda listed every instance
   10 s after `sky launch` began, long before SkyPilot returned (256 to 546 s). No instance was ever
   unwatched for more than the orchestrator's 10 s poll. **rentguard handled it**, but only because my
   own script polled Lambda for the instance ID; neither tool links a SkyPilot launch to a watch by
   itself unless `rentguard attach --every` runs, and it was not running.
7. **09:08, wrong SSH key, streams lost.** I passed `--key ~/.ssh/sky-key`, which does not exist
   (SkyPilot's key is `~/.sky/clients/<hash>/ssh/sky-key`; the brief's `~/.ssh/lambda_ed25519` is not on
   SkyPilot's instances either). `rentguard start` accepted the missing file without a warning. Its
   kernel, GPU and job streams failed with "Permission denied", hit their restart limit and stopped
   for good on all three experiment machines, so no `gpuh` lines exist for A6000, A100 or A10. The
   SSH-greeting probe needs no key and kept working. Fixed for later launches with a symlink at
   that path. **Neither:** rentguard did not refuse a nonexistent key, and the only sign was
   "GPU 0: unknown" in `rentguard status`.
8. **09:09, SkyPilot's image cannot run the torch Unsloth installs.** SkyPilot's Lambda instances have
   NVIDIA driver 570.148 (CUDA 12.8); `unsloth==2026.11.9` pulls torch 2.14.1+cu130, which cannot use
   that driver. Yesterday's direct Lambda rental had driver 580. Every first probe failed in a second. Worked around by
   reinstalling torch 2.11.0+cu128 (the newest cu128 build) before probing (`fix_torch.sh`).
   The experiment therefore runs a different torch from the 2026-11-22 runs. **Neither.**
9. **09:15, SkyPilot's autodown would have ended the machines mid-repair.** With `-i 10 --down`, a
   cluster whose job has ended counts as idle; the failed jobs ended at 09:09–09:13, so SkyPilot
   would have torn the machines down at about 09:19–09:23 while I was repairing them over SSH. Running the
   repair and the probes as a new SkyPilot job (`sky exec`) reset that. Work done over plain SSH
   is invisible to SkyPilot's idle test. **SkyPilot alone** would have ended them (correctly for a bill,
   wrongly for the work); rentguard has no view of SkyPilot's autodown timer.
10. **09:15, I stopped my own orchestrator** before it could `finish` (and so terminate) the three
    machines on the failed job's DONE marker, then restarted it in a resume mode. No rental was
    unwatched meanwhile; rentguard's watches kept running throughout. **rentguard handled it**
    (the watches are independent of my script).
11. **09:17, two jobs on one machine.** On the A6000 (driver 580) the first job had not failed and
    was still running; the repair job I submitted with `sky exec` asked for no GPU, so SkyPilot
    started it beside the first, and both wrote the same directory. SkyPilot did not warn.
    **Neither.**
12. **09:19, `rentguard finish` ran on a stale completion marker.** My resume logic saw the first job's
    DONE before I had removed it, and finish copied and verified a directory the second job was still
    writing, then terminated the machine. Finish can only check that markers and files exist, not
    which run made them. Salvaged because every record carries its process ID. **Neither** (my script).
13. **09:21–10:07, finish could not confirm the end on 4 of 5 machines (exit 3).** Lambda kept each
    instance in `terminating` for 4.5 to 7 minutes, longer than finish's 120 s wait. The skill says to
    tell the owner on exit 3; every one was gone 6.5 to 8.5 minutes after the end request (the rentals table is the report).
    Afterwards `rentguard status` kept showing "last provider state terminating" for ended watches,
    long after Lambda no longer listed them. **rentguard handled it** (reported it as unconfirmed rather than
    claiming an end), but its later status is stale.
14. **09:25, three views disagreed after teardown.** `sky status` said "No existing clusters" and
    `cost-report` said TERMINATED with its cost frozen; rentguard's summary stopped counting at its
    end request; Lambda's API still listed the instances as `terminating` for minutes. Lambda's API
    is the only one that showed them still existing. Neither tool counts that time; whether Lambda bills
    it is unknown. **Neither.**
15. **09:30, driver versions differ between instances of one launch recipe.** The same SkyPilot launch gave
    driver 570 (A10, A100) and 580 (A6000, RTX 6000), and so a different torch per machine. Nothing
    shows the driver before renting. **Neither.**
16. **09:52, notifications are not JSON lines.** Each `--notify` event arrives on stdin without a
    trailing newline, so `cat >> file` produced concatenated JSON. **rentguard** (small).
17. **09:49, SkyPilot cancelled its own autodown on the unreachable machine** and later called
    rentguard's termination an autodown (event 1). **rentguard handled it**; SkyPilot alone would have
    left the machine billing with no autodown.
18. **10:07, a rental neither tool watched.** The directly rented instance appeared only when I
    ran `rentguard attach --dry-run`; nothing told me unprompted. **Neither** proactively.
19. **Shared SkyPilot state.** `sky cost-report` lists clusters `pf3` and `pf4` from another session
    16 hours earlier: SkyPilot's state on this machine is shared between agents, and nothing marks
    whose a cluster is. **Neither** (information only).
20. **Things I needed and did not ask the owner for:** the SkyPilot key path (found by searching; entry
    7), where alerts should go (entry 3), and whether a torch build other than the 2026-11-22 one
    is acceptable for the comparison (decided myself; entry 8). The owner was not needed for money:
    nothing came near a limit.

## Not verified

* Whether Lambda bills the time an instance spends in `terminating` (50 minutes in total here, up to
  19 minutes for one instance): the invoice was not read, and neither tool reports it.
* Hopper (H200, H100, GH200): no capacity or not in the catalogue during the run.
* Whether training on a GPU just before probing changes repeatability (the remaining difference from
  the H200 run): not tested.
* What SkyPilot alone would have done about the blocked machine had rentguard not ended it: its
  refresh cancelled the autodown at +154 s, so it would most likely have kept billing until the
  60-minute limit or a human, but that was not observed.
* `gpuh` fields on driver 570 and on the A6000, A100 and A10: their streams were lost (friction entry 7).
* Raw records: only `shared_a` per machine is committed (gzipped); the other records are in `~/.cr-repro/results`
  on the machine that ran this, not in the repository.

## 2026-11-23, second run: GPU model against torch build (plan, written before renting)

Branch `gt/cross-machine`. The first run's cross-GPU rows mix two things: the A6000 ran torch
2.14.1+cu130 (driver 580), the A100 and A10 ran torch 2.11.0+cu128 (driver 570). One pair is already
a clean GPU-only pair, because both ran 2.11: **A100 against A10** differed by 3.8 in a paired effect
and kept the same verdict in 91.1% of cells. What is missing is the torch-only pair.

### Design (same adapter, prompts, recorder, 120 observations per record)

| Machine | Builds | Processes | Purpose |
| --- | --- | --- | --- |
| M1: `gpu_1x_a6000`, expected driver 580 | torch 2.14.1+cu130 (what Unsloth installs), then in the same venv torch 2.11.0+cu128 (`swap_torch.sh`) | per build `a`, `b`, one after the other on GPU 0 | **T**: same GPU, different torch. Also each build's own G0. |
| M2: `gpu_1x_a10` | torch 2.11.0+cu128 | `a`, `b`; then deterministic `det_a`, `det_b`; then `preflight` | **G**: M1's 2.11 records against M2's, same torch, different GPU. **C**: M2's `a` against the committed first-run A10 record (same GPU model and torch, another machine, another day). Task 3's A10 diagnosis and task 4's preflight run here. |

If M1 turns out to have driver 570, torch 2.14.1+cu130 cannot run there: then T is not measurable on
it, the run is reported as such and M1 runs only 2.11 (G and C still answer). The committed first-run
records (A6000/2.14.1, A100/2.11, A10/2.11, `shared_a` of each) are also compared: new M1 2.11 against
the committed A100 and A10 (G), new M1 2.14.1 against the committed A6000 (C for the 2.14.1 build, a
different A6000 machine).

### Bars (fixed now)

"Agrees exactly" is as in the first run (`snapshot_follow.py compare`: same steps, focus heads and
interventions, adapter hashes equal, 0.0 in every baseline, effect and direct value). The quantities
reported for every pair: largest baseline-margin difference, largest paired-effect (margin)
difference, largest direct-attribution difference, whether focus heads are equal, and the share of
prompt-averaged cells with the same verdict.

* **G0 (must pass per machine and build):** `a` and `b` agree exactly and adapter bytes are identical.
  A build that fails G0 is not interpreted.
* **C (must pass):** M2 `a` against the committed A10 record agrees exactly. If it does not, a GPU
  model does not fix the numbers, and G cannot be read as "the GPU model".
* **Torch build matters** if T differs; **does not matter** if T agrees exactly.
* **GPU model matters** if G differs (expected: A100 against A10 already does).
* **Which is larger**, with `s = 1 - same-verdict share`: torch dominates if `s_T >= 2 * s_G`, GPU
  dominates if `s_G >= 2 * s_T`, otherwise the two are comparable. The paired-effect maximum is
  reported next to it but does not decide. G is the mean of M1(2.11) against M2(2.11) and, if it ran,
  against the committed A100; both are listed.
* **Reported, not gated:** `det_a` against `det_b`, `det_a` against `a` on M2; load and probe times;
  the A10 failure (task 3) with and without deterministic settings.

### Money

SkyPilot 0.14.3 on Lambda, `sky launch -i 10 --down`, one `rentguard start` per machine the moment
Lambda lists it, `rentguard finish` to end it. Limits are rentguard's ($4 and 60 min per rental, 3 at
once, $20 in total), unchanged. This task's ceiling is $3; the first run's A6000 / A10 rentals cost
$0.37 to $0.67 each. Instance names start with `gt-`.
