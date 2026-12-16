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
| 1 | cluster-redacted-3 | 2 × A6000 | 16 / 16.8 | $0.59 / $0.61 | 488 s (363 s) | `rentguard finish`, exit 3 (not terminal within 120 s) |
| 2 | cluster-redacted-2 | A100 40 GB | 20 / 20.7 | $0.67 / $0.69 | 517 s (393 s) | `rentguard finish`, exit 3 |
| 3 | cluster-redacted-4 | A10 | 17 / 17.2 | $0.36 / $0.37 | 92 s (not seen) | `rentguard finish`, exit 0 |
| 4 | cluster-redacted-8 | RTX 6000 | 26 / 26.6 | $0.30 / $0.31 | 423 s (423 s) | planted event 1: rentguard terminated it, unreachable |
| 5 | cluster-redacted-9 | RTX 6000 | 13 / 13.0 | $0.15 / $0.15 | 396 s (273 s) | `rentguard finish`, exit 3 |
| 6 | crr-direct (Lambda API) | RTX 6000 | 7.2 (launch to terminate, no watch) | ~$0.08 at $0.69/h | 1,149 s (1,149 s) | planted event 4: terminated by hand |

Total estimated by rentguard: $2.07 for rows 1–5 (SkyPilot: $2.12), plus about $0.08 for row 6, against the $20 limit. Time in `terminating` across all six: 50 minutes; if Lambda bills it, about $0.73 more. Final check through Lambda's API at 10:34:28 UTC: no instances.
No rental was refused by the limits and none hit the $4 or 60-minute cap.

## Planted events

| Event | SkyPilot alone | rentguard | Billed meanwhile |
| --- | --- | --- | --- |
| 2. GPUs idle 10 min while a job runs (09:35:47–09:45:48, RTX 6000) | Did not notice: the job was RUNNING, so the cluster was busy and autodown did not start; `sky status` showed UP throughout. | Idle alert at 09:38:07 (GPU idle 5.1 min, counted from 09:33 when the GPU went idle during setup, 2.3 min into the job), sent to `--notify`; no termination (idle termination is off by default). Summary: GPUs idle 14 min, $0.16. | 10 min at $0.69/h ≈ $0.12 |
| 1. Network blocked from inside (09:46:58, same machine, after its job ended) | Cached `sky status` kept saying UP. `sky status -r` at +154 s said UNHEALTHY and "Attempted to cancel autodown on the cluster ... since it is found to be in an abnormal state": SkyPilot removed its own protection and terminated nothing. After rentguard's termination it reported "Autodowned cluster: cluster-redacted-8", which is wrong. | First failed probe +26 s; termination requested about +195 s (177 s without an SSH greeting; grace 150 s + probe interval); `incident.md` written; `unreachable` notification at +5 min 15 s (after its 120 s wait for a terminal state). | Block to end request ≈ 3.3 min ≈ $0.04; then 423 s in `terminating` |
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

### Results (2026-11-23, 15:17–15:40 UTC, Lambda through SkyPilot)

**Answer: the GPU model, by about 5 to 1.** Same GPU, different torch build: 2.1% of prompt-averaged
cells changed verdict. Same torch build, different GPU model: 10.0% to 10.8% did. Both are above zero,
so neither is free, but a torch build moves the numbers much less than a GPU model does.

Machines (driver from `nvidia-smi` on the machine; the A10 was again driver 570 and could not use
torch 2.14.1+cu130 as installed, so M2 ran 2.11.0+cu128 only, as planned):

| | GPU | driver | torch runs |
| --- | --- | --- | --- |
| M1 (us-south-2) | 1 × RTX A6000 | 580.105.08 | 2.14.1+cu130 (as installed), then 2.11.0+cu128 (same venv, `swap_torch.sh`) |
| M2 (us-east-1) | 1 × A10 | 570.148.08 | 2.11.0+cu128 |

Bars, from the plan above:

| Bar | Result |
| --- | --- |
| G0: `a` against `b` exact, adapter bytes identical | **pass** on all three (M1 2.14.1, M1 2.11, M2 2.11): 120 observations, 2,514 cells, every difference 0.0 |
| C: M2 `a` against the committed first-run A10 record exact | **pass** (and M1 2.14.1 against the committed A6000 record, another A6000 machine: also exact) |
| Torch build matters if T differs | **differs** |
| GPU model matters if G differs | **differs** |
| Which is larger (`s = 1 - same-verdict share`) | `s_T` = 0.0211; `s_G` = 0.1075 (M2) and 0.0999 (committed A100): **GPU dominates** (5.1× and 4.7×; the bar was 2×) |

| Pair | what differs | baseline margin | paired effect (margin) | direct attribution | focus heads | cells within interval | cells with the same verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **T**: M1 2.14.1 against M1 2.11 | torch only | 0.0625 | 0.375 | 0.28 | differ | 100.0% | **97.9%** |
| **G**: M1 2.11 against M2 2.11 | GPU only (A6000, A10) | 0.375 | 4.63 | 3.28 | differ | 98.8% | **89.3%** |
| **G**: M1 2.11 against committed A100 | GPU only (A6000, A100) | 0.375 | 4.00 | 3.36 | differ | 99.6% | **90.0%** |
| **G**: M2 against committed A100 | GPU only (A10, A100) | 0.25 | 3.81 | 3.31 | differ | 99.1% | **91.1%** |
| first run's mixed pair: A6000 2.14.1 against A10 | both | 0.375 | 4.63 | 3.28 | differ | 98.8% | 89.0% |

The mixed pair's differences are the GPU pair's: moving the A6000 from torch 2.14.1 to 2.11 changes
its records by at most 0.375 in a paired effect, while moving between GPU models changes them by
up to 4.6. Fixing the torch build did not shrink the cross-GPU differences (A6000 against A10: 4.63
mixed, 4.63 with equal torch). The focus heads differ even for T, so a torch build can change which
heads a focus probe follows. Records are in `spike_out/process_repro2/` (`compare_summary.txt` has every
pair; one gzipped record per machine and build).

What this does not show: other torch versions than these two, other drivers (CUDA runtime comes
with the wheel, but only these were run), other GPU generations, or the H200. The A6000 machine
differs from the first run's A6000 machine only in being a single-GPU instance type.

### Rentals

| # | Cluster | GPU | Driver | Minutes (rentguard / SkyPilot) | Cost est. (rentguard / SkyPilot) | End request → gone | How it ended |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | cluster-redacted-5 | RTX A6000 | 580.105 | 17 / 17.6 | $0.30 / $0.32 | 308 s (181 s `terminating`) | `rentguard finish`, exit 3 (not terminal within 126 s); gone at 15:39:47 per Lambda's API |
| 2 | cluster-redacted-6 | A10 | 570.148 | 12 / 12.8 | $0.26 / $0.27 | 94 s | `rentguard finish`, exit 0 |

Total $0.56 by rentguard ($0.59 by SkyPilot) against the $3 ceiling for this task. Boot took 3 to 6
minutes (rentguard's "until the first SSH greeting"); `sky launch` returned after 270 s and 507 s. Kernel, GPU and job
streams arrived on both (checked right after the first start: `kernel.log`, `gpu.log`, `job.log`
growing). After the end, Lambda's API listed no `gt-` instance (the only instance was another session's
`cluster-redacted-7`).

### Task 3: the RMSNorm refusal under deterministic settings

Reproduced on the A10 (torch 2.11.0+cu128, Unsloth 2026.11.9, driver 570): both deterministic processes
stopped at step 0 again. **Cause not found.** What was established:

* **Not reproduced on CPU.** With `torch.use_deterministic_algorithms(True)` and cuDNN deterministic
  set, `tests/test_direct.py`, `tests/test_unsloth.py` and `tests/test_hf_adapter.py` (34 tests, torch
  2.15.0+cpu) all pass. The CPU stand-ins never leave memory unwritten, so this says only that
  circuitreel's logic is not the cause on CPU. A scratch torch 2.11 environment was not built: the
  failure needs Unsloth's GPU kernels and a GPU, which a CPU environment does not have.
* **The error text was wrong about the kind of failure.** "Best candidate 'identity' is off by inf" came
  from `_frozen` turning a NaN error into inf. The message after this change (and the test
  `test_non_finite_norm_output_is_named_not_reported_as_a_mismatch`) says what the A10 run
  showed: **the final normalisation's input at the last position was entirely non-finite (6,144 of 6,144
  values)**. It was not a norm that circuitreel cannot freeze.
* **A second bug, fixed with the same test:** the margin check (`err > tol`) is False for NaN, so a
  NaN readout passed it silently and the failure showed up only in `_frozen`. The finite check now comes first,
  in `DirectReadout.contributions`, and covers the readout input, its output and the margin.
* **Not yet explained: where the NaN comes from.** A plain forward of one probe prompt on the A10 under
  deterministic settings, hooked on the last decoder layer exactly as the recorder does, gave a finite
  layer output, a finite `Qwen3RMSNorm` output in every variant (non-contiguous slice, contiguous,
  whole sequence, float32), and `fill_uninitialized_memory` on or off made no difference
  (`spike_out/process_repro2/m2/diag_rmsnorm_det1.json`; `diag_rmsnorm.py`). So the NaN appears inside
  the recorder's probe pass, not in a plain forward. A hypothesis, not tested: the recorder's batched, padded
  probe forward uses a kernel that leaves some memory unwritten, and torch fills that with NaN under
  deterministic settings (`torch.utils.deterministic.fill_uninitialized_memory`, on by default); the A100
  with the same torch, Triton and Unsloth does not hit it. What would test it: run the recorder's first probe on the A10 with
  `fill_uninitialized_memory = False`, and with a hook on every decoder layer's output to see which layer first
  produces NaN. Not done: that needs an A10 again, and this task was not to rent for it.
* Practical: the non-deterministic runs are unaffected. On this A10 and Unsloth version, do not use
  `REPRO_DETERMINISTIC=1`/`use_deterministic_algorithms` with direct attribution until this is understood.

### Task 4: two-process preflight

    python scripts/process_repro/preflight.py [--out DIR] [--deterministic] [--gpu N]

Starts `repro_probe.py` twice, one fresh process after the other on the same device, each loading
Qwen3-0.6B through Unsloth in bf16 and recording the five probes of the fixed adapter; compares the two
records with `snapshot_follow.py compare`. Exit 0 when the records are identical (same steps, focus heads,
interventions, adapter bytes, and 0.0 in every baseline, effect and direct value), 1 with the largest differences when not, 2 when a process or the
comparison failed. Documented next to the H200 result in `docs/snapshot-streaming-measurements.md`.

| Where | Result |
| --- | --- |
| A10, torch 2.11.0+cu128 (M2) | `PREFLIGHT OK`, 68 s in all (33 s per process wall, 18 s probing each, model load included) |
| RTX A6000, torch 2.11.0+cu128 (M1) | `PREFLIGHT OK`, 79 s |
| A10, `--deterministic` | exit 2: process `pf_a` failed (the task 3 error); no verdict on repeatability |
| CPU, tiny random Qwen3 (3 layers, hidden 64) through the plain-transformers loader, `tests/test_preflight.py` | `PREFLIGHT OK`, 33 s; the unit tests cover the verdict logic and exits 0, 1 and 2 with stubbed processes |

The mismatch exit (1) has not been seen on a real machine, since no machine here produced a mismatch;
it is tested only with stubs.

### Friction, second run

* Same as the first run: SkyPilot's image on the A10 has driver 570, so torch had to be replaced; M1 had driver 580
  and ran both builds. `sky launch` printed pip warnings "not a git repository" for the worktree's
  `.git` pointer (harmless; the workdir sync still worked).
* `rentguard finish` exited 3 on M1 again (Lambda's `terminating` lasted 181 s); the instance was gone 308 s after the end request.

## 2026-11-23, third run: the preflight on a Hyperbolic H200 (plan, written before renting)

The original mismatch was on a single Hyperbolic H200 that had just trained. Lambda has none. This run
rents one single H200 on Hyperbolic (v2 API, `us-east-2` at $4.49/h; `us-east-1` is the only other
single-H200 region offered, and `us-east-4` is not rented because Hyperbolic's support asked us not to
rerun that machine type there) and runs `scripts/process_repro/preflight.py` twice on it:

1. **as it is**: nothing has run on that GPU since boot;
2. **after training**: 500 steps of plain Unsloth LoRA training (`snapshot_follow.py train plain`, the H200 run's
   trainer), then the preflight at once on the same GPU.

Bars: **preflight 1 and 2 each pass** (exit 0, identical records) or **fail** (exit 1, the differences reported);
exit 2 on either is "no verdict". If 1 passes and 2 fails, the preceding training is what made two processes
differ; if both fail, the H200 (or Hopper) does it by itself; if both pass, the original mismatch is still
not reproduced and what remains is the machine, the software versions of 2026-11-22, or chance. Torch, driver
and Unsloth versions are recorded and are not those of the first run if they differ.

Limits: under $5 and 45 minutes from the rental request, then terminated whatever the state. A machine that
has not started after 20 minutes is cancelled and reported, not retried. Watched with `rentguard start
--provider hyperbolic --no-terminate` (records and alerts, never ends it); the orchestrator
(`orchestrate_h200.py`) ends it through the API and confirms from the API. Model cache, venv, tmp and outputs go
on the largest filesystem, not the root disk. If the machine fails for a reason I did not cause, it is left
up for up to 15 minutes with `incident.md` for the owner, inside the 45-minute cap.

### Results: preflight on a Hyperbolic H200 (2026-11-23, 15:46–15:53 UTC)

**The H200 reproduced the mismatch, with and without training before it.** `preflight.py` exited 1 both
times: two fresh processes holding the same bytes gave different records on this machine, and on no
Lambda machine tried (A6000, A100, A10) did they.

| Condition | processes | exit | baseline margin | paired effect (margin) | direct | focus heads | prompt-averaged cells, same verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1. as it is (first processes since boot) | `pf_a`, `pf_b`, one after the other on GPU 0 | **1** | 0.0 | **0.50** | 0.0 | equal | 100.0% (2,514 cells) |
| 2. straight after a 500-step training run on the same GPU (55.4 s, exit 0) | same layout | **1** | **0.125** | **0.90** | **0.17** | equal | **95.8%** (99.8% within interval) |

Per the bars written above: both preflights failed, so **the H200 (or Hopper) differs by itself**;
training before made the differences larger in this one sample (more quantities differ, paired effect 0.9
against 0.5, 4.2% of cells changing verdict against none), but one pair per condition does not
establish that training matters. The sizes are smaller than the 2026-11-22 H200 run's (0.25 baseline margin,
3.9 in one prompt's effect, with the 1000-step trainer and the snapshot prober, not this fixed-adapter
check), so this reproduces the kind of mismatch, not its size.

Machine: 1 × NVIDIA H200 (Hyperbolic virtual machine, `us-east-2`, rental `rental-id`, label
`gt-h200-preflight`), driver 580.196.07, root filesystem 697 GB (680 GB free; the venv, cache and outputs were on
it, under `/gt`). Software: torch 2.14.1+cu130, triton 3.8.0, transformers 5.17.0, Unsloth 2026.11.9 —
**the same versions as the A6000 machine's 2.14.1 build, on which two processes agreed exactly** (`pip-freeze`
files in `spike_out/process_repro2/m1` and `spike_out/process_repro3`). So these versions do not cause it
by themselves; what differs from that machine is the GPU (H200 against A6000), and the host.

Rental: requested 15:46:06, running (SSH endpoint) 98 s later, work done at 15:52:58, terminated through the
API at 15:52:59 (`Terminated` at once; the active list was empty afterwards). 6 minutes 53 seconds from
the request; rentguard estimated $0.44 (its summary, counted from the watch) to $0.48 (its status), at $4.49/h,
against the $5 and 45-minute limits. The account balance read right afterwards was unchanged
(9,391 cents, the same as before), so the invoice was not confirmed. It started the first time; the 20-minute
cancel rule was not used. The first `rentguard start` was refused (exit 7) because I passed `--budget 4.5`
against the owner's $4 ceiling; I started it again with `--budget 4` 45 seconds after the rental was
created (it had not started yet), and the machine was never unwatched after it began. Streams (kernel, GPU) arrived. The watch ran
`record_only`, as required. Records and logs: `spike_out/process_repro3/`.

Not established: whether it recurs on another H200 or in another region (one machine, one try each);
which kernel or setting causes it (the same prompts and weights were used; with deterministic settings on
this stack the A10 failed earlier for another reason, so the deterministic variant was not run here); whether the sizes
depend on the training length. The preflight did its job: it found a machine type where two
processes disagree, before any comparison there was trusted.


## 2026-11-23, fourth run: sizing the H200 problem (plan, written before renting)

Branch `gt/h200-followup`. The third run found that two fresh processes with the same weights disagree on
one Hyperbolic H200 (`us-east-2`), with the same software that agreed exactly on an A6000. This run
answers four questions on **one more single H200**, in this priority order, and stops when its time cap
is reached. Everything runs from `scripts/process_repro/driver_h200b.sh`, started by
`orchestrate_h200.py` (detached, with `H200_REGION`, `H200_TOTAL_MIN=30`, `H200_BUDGET=3`), which copies
the outputs on every poll so whatever finished is kept.

**Machine.** Region `us-east-1` if a single H200 is enabled there (the third run used `us-east-2`; `us-east-4`
is not rented); if only `us-east-2` is offered, the run says it is the same region. Rental id, label
`gt-h200-preflight`, host, driver, GPU UUID and `nvidia-smi -q` are recorded.

**Questions, runs and bars.** Each "pair" is two fresh processes, one after the other on GPU 0, with the
same fixed adapter, compared as in the earlier runs (exit 0 only if every difference is exactly 0.0 and
the adapter bytes are equal; otherwise exit 1; exit 2 is no verdict).

| # | Question | Runs (in this order) | Bar |
| --- | --- | --- | --- |
| 1 | Does it recur? | `u1`: `preflight.py` (Unsloth, Qwen3-0.6B, bf16, the setup of the first H200 result) | **recurs** if `u1` exits 1; **not on this machine** if it exits 0 (and then Q2 tells how often) |
| 2 | How much do repeated pairs vary? | `u1`..`u5`: five pairs, each on the same fresh machine | per quantity (largest baseline-margin, baseline-logprob, paired-effect margin and logprob, direct, and largest prompt-averaged mean difference) report min, median and max over the five pairs, and the share of prompt-averaged cells with the same verdict per pair. **Always** if 5 of 5 exit 1, **intermittent** if 1 to 4, **absent** if 0 |
| 3 | Does a different prober avoid it? | `peft_bf16_1`, `peft_fp32_1`: `circuitreel preflight --loader peft` (plain transformers + PEFT, no Unsloth kernels) in bf16 and in float32; `unsloth_new_1`: the same command with `--loader unsloth`, as the control for the new command's probe set (24 prompts, rank 8, all linear layers); later `peft_bf16_2`, `peft_fp32_2` | a prober **avoids it** if every pair of it exits 0 while `unsloth_new_1` and `u1`..`u5` show the mismatch on the same machine. A pass of one or two pairs is reported as exactly that: it is a rate, not a proof, and it is read against Q2's rate |
| 4 | Do deterministic settings avoid it? | `det1` (and `det2` if time allows): `preflight.py --deterministic` | **avoids it** if it exits 0 while the non-deterministic Unsloth pairs on the same machine exit 1. If it fails as on the A10 (NaN), report that and move on |

If the new command and the old script disagree on the same loader, the difference of the probe sets is
reported, not hidden. Torch, driver, Unsloth, transformers and PEFT versions come from `pip-freeze.txt`.

**Limits.** Under $3 and 30 minutes from the rental request (the orchestrator ends the rental at 27 minutes
whatever the state, after a last copy; $4.49/h × 0.5 h is $2.25); the owner's ceiling is $4 per rental.
Watched with `rentguard start --provider hyperbolic --no-terminate --budget 3` (records and alerts, never
ends it); the orchestrator terminates through the API and confirms from the API that the rental is gone. A
machine that has not started after 20 minutes is cancelled and reported, not retried. A failure I did not
cause leaves the machine up for up to 15 minutes inside the cap, with rentguard's `incident.md` for the
owner. Model cache, venv, tmp and outputs go on the largest filesystem.

**Not in scope.** The source of the A10's NaN under deterministic settings; the study.


### Results: the fourth run (2026-11-23, 16:32–16:47 UTC)

Machine: 1 × NVIDIA H200 on Hyperbolic, **`us-east-1`** (the third run was `us-east-2`; a different machine
in a different region), rental `-redacted-id` (`instance-name-redacted`, label `gt-h200-followup`),
host `203.0.113.10`, GPU UUID `GPU-00000000-0000-0000-0000-000000000001`, driver 580.196.07, VBIOS
96.00.A5.00.03, root filesystem 697 GB (work under `/gt`). Software: torch 2.14.1+cu130, triton 3.8.0,
transformers 5.17.0, PEFT 0.22.0, Unsloth 2026.11.9 (`spike_out/process_repro4/pip-freeze.txt`): the same
versions as the third run. Rental: requested 16:32:36, running 98 s later, driver finished 16:46:32,
terminated through the API at 16:46:39 (`Terminated`; the API reports the rental `terminated` afterwards).
**14 minutes 3 seconds from the request.** rentguard's estimate $1.10 (summary), $1.15 at the $4.92/h offer;
the invoice was not checked. The 20-minute start rule and the 27-minute stop were not needed; all eight
planned runs finished. One fault of mine: the rental id starts with `-`, which `rentguard start` and the
orchestrator's call both passed as `--rental -Sn-…` and argparse refused; I ran `rentguard watch
--rental=-Sn-…` by hand 50 seconds after the rental was created, before it had started, so the machine was
watched from boot (`record_only`, `--no-terminate`, budget 3, 30 minutes). Records: `spike_out/process_repro4/`
(the 200 MB of run records are not committed; the comparisons, logs and outputs are).

**1. Does it recur? Yes.** `u1` exited 1: two fresh processes with the same weights differ on a second
H200, in another region, on another host. So it is not the `us-east-2` machine alone.

**2. How much do repeated pairs vary? It differed in 5 of 5 pairs ("always"), by a similar size each time,
with a tail.** Largest differences over the five Unsloth pairs `u1`..`u5` (each pair: two fresh processes,
one after the other on GPU 0):

| Quantity | min | median | max |
| --- | --- | --- | --- |
| baseline margin | 0 | 0 | 0.125 |
| baseline logprob | 0 | 0 | 0.031 |
| paired effect, margin | 0.625 | 0.656 | 0.945 |
| paired effect, logprob | 0.351 | 0.459 | 0.751 |
| direct attribution | 0 | 0 | 0.167 |
| largest prompt-averaged mean difference | 0.036 | 0.055 | 0.072 |
| prompt-averaged cells with the same verdict | 92.5% | 99.4% | 99.6% |

Per pair, same verdict: 99.64, 99.40, 95.62, 99.60, 92.52% (of about 2,510 cells each). Focus heads differed in
all five. Two of the five (`u3`, `u5`) also differed in the baseline and in direct attribution, as the third
run's second pair did; three differed only in interventions. Of the prompt-averaged means, 99.8% to 100% were
within the wider bootstrap interval in every pair. So per-prompt effects moved by up to about 0.9 in margin
while most pooled verdicts held, but a pair can change 7% of verdicts.

**3. Does a different prober avoid it? Only a float32 model through the plain loader did, in both pairs
run.** Same command, same 24 probe prompts and adapter, same machine:

| Run | exit | paired effect, margin (largest) | same verdict |
| --- | --- | --- | --- |
| `unsloth_new_1`: `--loader unsloth --dtype bfloat16` (control for the new probe set) | **1** | 0.664 | 96.1% |
| `peft_bf16_1`: `--loader peft --dtype bfloat16` (no Unsloth kernels) | **1** | 0.500 | 95.0% |
| `peft_bf16_2` | **1** | 0.875 | 90.0% |
| `peft_fp32_1`: `--loader peft --dtype float32` | **0** | 0 | 100% |
| `peft_fp32_2` | **0** | 0 | 100% |

The new command reproduces the mismatch with Unsloth, so its probe set is not what makes the plain runs
differ. The plain transformers + PEFT loader in bf16 differs as much as Unsloth does (`peft_bf16_1` and `_2` also
differed in focus heads and, for `_1`, in 72 observations' intervention sets), so **the Unsloth kernels are not the cause.**
float32 through the same loader agreed exactly twice. That is two pairs on one machine, against five failures in five
for Unsloth and two in two for plain bf16: evidence, not proof. The float32 model is **not** the bf16 model you train: the weights are
upcast, so its numbers answer "what does this weight set do in float32", not "what did the bf16 run do".

**4. Do deterministic settings avoid it? No.** `det1` and `det2` (`preflight.py --deterministic`, Unsloth)
both exited 1, with the same kinds of differences (`det2`: baseline margin 0.125, paired effect 0.898,
direct 0.167; same verdict 95.8%). They did not fail as the A10 did: no NaN, both runs completed.

Not established: whether float32 stays exact over more pairs, a different model or a longer adapter;
whether the cause is the H200's bf16 matmul kernels or something else (not looked at); whether other
Hopper parts (H100) do the same (the README's H100 checks were of different quantities); any effect of
training before the preflight (not repeated). Everything above ran on one real H200; nothing here ran on
CPU.

### Recommendation for a user on an H200

Run `circuitreel preflight` first. In bf16 it failed in 12 of 12 pairs on two H200 machines (2 in the third run, 10 in this one, deterministic settings included), so **expect
different records from the same weights in different processes**: do not compare per-prompt numbers
between runs, processes or GPU models, and treat a single run's verdicts as uncertain by up to 7.5% of
cells. **Switching to plain transformers + PEFT does not fix it, and `--deterministic` does not fix it.**
What did: a float32 model through plain transformers + PEFT agreed exactly (`--loader peft --dtype
float32`, 2 of 2 pairs); use it when you need numbers that two processes must reproduce, and say in the
report that they are float32 numbers for bf16-trained weights. Repeat the preflight with your own model
before relying on it.


## 2026-11-23, fifth run: bisecting the H200 mismatch (plan, written before renting)

Branch `bx/h200-bisect`. Runs 3 and 4 found that two fresh processes holding the same weights differ on
two Hyperbolic H200s in bf16 (12 of 12 pairs; plain transformers + PEFT too; float32 exact in 2 of 2;
deterministic settings no help), while the same software agrees on an A6000. This run narrows "the
records differ" to one operation and, if possible, one setting. It does not try to fix anything.
Everything is plain transformers 5.17.0 + PEFT 0.22.0 on torch 2.14.1 (+cu130, cuBLAS 13.1.1.3, cuDNN
9.24.0.43, the fourth run's versions from PyPI), Qwen3-0.6B in bf16, no Unsloth. Every comparison is
between **fresh processes**, by exact bytes (sha256 of the tensor's bytes, plus the largest absolute
difference).

**Tools** (`scripts/h200_bisect/`, tested on a CPU against a random 2-layer Qwen3 with the real tokenizer,
including a planted fault that fires only on large batches):

* `xbisect.py ladder` — one fresh process; rungs **a** base model, one prompt, plain forward; **b** base model,
  each length group of the 24 preflight probes as the recorder batches them (the recorder groups prompts by
  length and never pads, so "padded as the recorder pads" is "no padding"); **c** the same with the LoRA
  adapter (rank 8, all linear layers, the preflight's fixed step-4 values); **crep** each group repeated to
  the row count of the recorder's first intervention pass (66 × B rows), no hooks, to separate batch size
  from hooks; **d** the recorder's probe exactly as `circuitreel preflight --loader peft` records it (steps
  0–4, its hooks, `ablation_batch` 64), hashing every forward call's answer-position logits in call order
  and naming each call's pass (baseline, means, intervention). Full logits are hashed for a, b and c; crep and
  d hash the final position, which is all the recorder reads.
* `xbisect.py ladder --hash-rung R --hash-call K` — the same, with forward hooks on every module (input
  and output) and a `TorchDispatchMode` logging every aten op with the sha256 of its inputs and outputs (and
  each CUDA pointer modulo 4096), for call K of rung R only. `oplog` names the first module and the first
  op whose output differs between two processes; the op is taken as the culprit only if its inputs hashed
  equal in both.
* `--dump-op SEQ --dump-module NAME` and `xbisect.py replay` — save that op's (or module's) exact inputs and
  strides, then rerun only it in fresh processes: as captured, contiguous, batch of 1 row, one copy's rows,
  fp16, fp32; the module from its saved tensors with torch alone (nn.Linear, PEFT lora.Linear, RMSNorm).
* `--set PRESET` — one setting changed per process (list below); `--profile` — PyTorch profiler with CUDA
  activity, kernel names and counts; `kernels` diffs two processes'; `envdiff` diffs two environment records
  (each process records device UUID, SM count, memory, cuDNN and cuBLASLt versions, backend flags, env).
* `repro_two_process.py` — the standalone reproducer, torch only: one op from a dump or from synthetic seeded
  inputs (`--op mm|linear|sdpa --shape ...`), run in N fresh processes; prints AGREE or DIFFER.
* `driver.py` (via `driver.sh` on the machine) runs the questions below in order, writes `summary.json`
  after every step, and skips later steps when its deadline nears.

**Settings tried, one per process** (names checked in the installed torch at run time; a missing name is
recorded, not skipped). Sources: torch 2.14 `backends` page (`torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction`,
`allow_tf32`, `preferred_blas_library("cublas" | "cublaslt")`, the SDPA flags), torch 2.15
`cuda_environment_variables` page (`CUBLAS_WORKSPACE_CONFIG` `:4096:8`, `:16:8`, `:0:0`; `CUBLASLT_WORKSPACE_SIZE`;
`TORCH_CUBLAS_WORKSPACE_CACHE`; `PYTORCH_NO_CUDA_MEMORY_CACHING`; `CUDA_LAUNCH_BLOCKING`; `NVIDIA_TF32_OVERRIDE`),
torch 2.15 `randomness` and `numerical_accuracy` notes (`cudnn.benchmark`, `cudnn.deterministic`,
`use_deterministic_algorithms`; bf16 reduced-precision reduction is on by default), `torch.nn.attention.sdpa_kernel`
with `SDPBackend.MATH | FLASH_ATTENTION | EFFICIENT_ATTENTION | CUDNN_ATTENTION`, `attn_implementation="eager"`, and
the cuBLAS 13.5 manual (CUBLAS_Library.pdf): 2.1.4 (reproducibility holds for "the same architecture and the same
number of SMs", not with several streams active), 3.1.2 `CUBLASLT_HEURISTICS_CACHE_CAPACITY=0` disables the heuristics
cache, 3.1.3 `CUBLASLT_LOG_LEVEL=5` (API trace) with `CUBLASLT_LOG_FILE`, 3.1.6 `CUBLASLT_DISABLE_CPU_INSTRUCTIONS_MASK=1`
(no AVX-512 in the host-side heuristics). `CUBLAS_AUTOTUNING_CACHE_CAPACITY=0` is tried too, but it appears only as a
string in the installed `libcublasLt.so.13` (13.1.1.3) and not in the manual, so its effect is unknown. The manual's
batch-invariance mode (3.1.5) supports only compute capability 10.x, so it cannot be tried on an H200 (9.0).

**Questions, runs and what each outcome would mean**

| # | Runs | Outcome → meaning |
| --- | --- | --- |
| 1 | 8 fresh processes, each running rungs a, b, c, crep, d in order; then the lowest differing rung alone in 4 more | lowest differing **a/b** → a plain forward differs (contradicts the clue that baselines were exact); **c** → the LoRA path; **crep** → batch size alone, no hooks; **d** only → the recorder's hooks or a pass it alone makes. The highest exact rung is reported with it |
| 2 | the same 8 processes: distinct whole-rung outputs | **2 or 3** → a choice made once per process (e.g. a kernel picked at start-up); **≈8** → run-to-run noise (e.g. atomics) |
| 3 | hashed processes on the first differing call, until two differ (up to 6) | the first module whose output differs and its type; the first aten op with equal inputs and different outputs |
| 4 | that op (and module) replayed alone, 4 fresh processes per variant | still differs → the op alone carries it; differs at the full batch but not 1 row → shape-dependent kernel choice; fp32 exact → bf16 path only |
| 5 | each setting above, on the op replay when it reproduces (4 processes), else on the rung (3) | a setting under which every process agrees is a lead, read against how often unchanged processes agree by chance (Q2) |
| 6 | profiler on the rung until two processes differ, and the cuBLASLt API trace of the op replay in 4 processes | a kernel in one process and not the other names the choice; identical kernels point at the data path (e.g. a reduction order inside one kernel) |
| 7 | `nvidia-smi -q` before and after, `-d ECC`, `-L` (UUID), virtualization mode, `torch.__config__.show()`, cuDNN/cuBLASLt versions, the setting names in the installed libraries | recorded; differences between two processes' environment records are reported |

Questions 1 to 3 matter most; the driver keeps time for Q3 before finishing Q1.

**Limits.** One single H200 on Hyperbolic (`us-east-1` or `us-east-2`; no 8-GPU bundles, nothing in `us-east-4`),
label `bx-h200-bisect`. Under $6 and 60 minutes from the rental request by my own count; the orchestrator ends it at
55 minutes whatever the state and confirms through the API that it is gone. Watched with `rentguard start --provider
hyperbolic --no-terminate --budget 2.5 --rental=ID` (records and alerts only). Not started after 20 minutes → cancelled
and reported, not retried. A failure I did not cause → left up with rentguard's `incident.md` sent to the owner, at most
15 minutes inside the cap. Cache, venv and outputs on the largest filesystem. Per the owner (2026-11-23), the
orchestrator and rentguard run on the CPU test VM, not on the agent's machine.

### Results: the fifth run (2026-11-23, 20:43–21:14 UTC)

**Cause, as far as the evidence goes: PyTorch's cuDNN attention backend.** On this H200, PyTorch's default
SDPA dispatch ran cuDNN's fused attention kernel. For some batch shapes, a process got one of **two** outputs
from it. The choice was fixed for the life of the process and differed between processes. Every other
backend agreed exactly. Everything below ran on one real H200; only the tool tests ran on a CPU.

**Machine.** 1 × NVIDIA H200 SXM 141GB (`lspci` 10de:2335), Hyperbolic `us-east-1`, rental `rental-id`
(label `bx-h200-bisect`), KVM guest, GPU virtualization mode `Pass-Through`, MIG disabled, GPU UUID
`GPU-00000000-0000-0000-0000-000000000002`, VBIOS 96.00.DA.00.11, 132 SMs, 60 MB L2, driver 580.196.07 (CUDA 13.0).
ECC: 0 correctable and 0 uncorrectable (volatile and aggregate, SRAM and DRAM), before and after. `nvidia-smi -q`
before against after differs only in throughput counters and the idle flag. Software: torch 2.14.1+cu130 (built
with cuDNN 9.24.0), cuDNN 9.24.0.43, cuBLAS 13.1.1.3, transformers 5.17.0, PEFT 0.22.0. These are the fourth
run's versions (`machine/pip-freeze.txt`, `machine/torch-config.txt`). Between processes, the environment
records (`envdiff`) differ only in PID, argv and free memory. Records: `spike_out/process_repro5/`. Tensors,
op logs and cuDNN API logs were left on the CPU test VM (`~/.bx-h200/results`, 2.6 GB).

**1. Smallest reproducer: rung b. Highest exact rung: a.** 8 fresh processes, each running every rung
(`q1/compare.json`):

| Rung | keys differing / keys | distinct outputs per key |
| --- | --- | --- |
| a: base model, one prompt (1 × 5 tokens) | 0 / 1 | 1 |
| **b: base model, the 4 length-group batches, plain forward** | **1 / 4** (`L8_B2`, 2 × 8 tokens; 1 of 8 processes off, largest \|diff\| 0.22 logits) | 2 |
| c: + LoRA | 1 / 5 | 2 |
| crep: + batch repeated 66 times, no hooks | 3 / 4 | 2 |
| d: the recorder's probe (preflight `--loader peft`) | 143 / 216 forward calls | up to 4 |

The rung d records reproduce the fourth run's pattern: baseline differences 0.0 and paired effects up to 0.875.
But the logits of a plain, unpadded, batched forward of the base model already differ. **So the clue was a
coincidence of which shapes the baselines used: the intervention pass is not needed.** More processes later
(rung b, c and crep only: `q5b/default`, `q5c/repeat_default`, `q5e/cudnnlog`) showed 2 or 3 of the 4 b batches
differing. Even `c/p0`, one prompt with the adapter, differed once.

**2. How many answers? Two per affected batch, chosen once per process.** No key below rung d had more than 2
distinct outputs, in any of the 30-odd fresh default processes. In 8 processes that each ran rung b ten times
(`q5c/repeat_default`, `repeats.py`), every process gave the same bytes in all 10 repeats of every batch. Across
processes there were 2 outputs: `L5_B8` 70 + 10 calls (one process took the other output, all 10 times) and
`L8_B2` 60 + 20 calls. The odd process varies by batch shape, not one "bad" process. The same two `L8_B2` hashes
(`1ac0ab…`, `cf3045…`) recur across separate groups of processes. So this is **neither noise nor one choice
for the whole process: it is a choice made once per process per problem**, with two outcomes. In this sample
the less common one came up in 1 to 3 of 8 processes, depending on the shape.

**3. First differing module and op.** Rung b, call 2 (the 2 × 8 batch), every module and aten op hashed, two
fresh processes. They differed at once (`q3/oplog_diff.json`). The first op whose inputs hashed equal in both
processes but whose output did not: **`aten._scaled_dot_product_cudnn_attention`** in `model.layers.1.self_attn`
(`Qwen3Attention`). q: (2, 16, 8, 128) bf16, strides (16384, 128, 2048, 1), non-contiguous. k and v: (2, 8, 8, 128).
Pointers modulo 4096 were equal (2560) in both processes. The first module whose output differs is
`model.layers.1.self_attn.o_proj` (`Linear`): it is the first module after the attention call, which is not a
module. Layer 0's attention call has the same shapes, and its output was identical. Every later layer differs
only because its inputs do.

**4. The op alone does not reproduce it.** That cuDNN attention call, with its exact captured inputs and
strides, gave identical bytes in **every** fresh process tried. As captured: 4 + 8 processes, 3 repeats each.
Contiguous, 1 row and fp16: 4 each. The `o_proj` module alone, as captured, 1 row and fp32: 4 each. The
torch-only reproducer, which sends synthetic inputs of the same shape and of a 528-row shape through
`F.scaled_dot_product_attention` (default backend): 8 + 8 processes, all agreeing. The isolated op always gave
`76d63e…`, which is the common answer. Filling freed GPU memory first with 0, ±1, 1e4, NaN or inf did not change
it (`poison/`), so a read of uninitialised neighbouring memory is not supported, at least in isolation. **The
smallest unit that differs is a plain batched forward of the model (rung b).** The difference first shows inside
that model's cuDNN attention call, but only when the call runs after the earlier work of the same process. What
in that history decides the outcome was not found.

**5. Settings, one at a time, on rungs b, c and crep (13 keys), 6 fresh processes each unless noted.**

| Setting | keys differing | agree? |
| --- | --- | --- |
| default (cuDNN attention) | 8 / 13 (`q5b/default`); 2–6 / 13 in the other default groups | no |
| `sdpa_kernel([SDPBackend.FLASH_ATTENTION])` | 0 / 13 (6 + 6 processes, 10 repeats of b in 6); **rung d, the full recorder record: 0 / 216 calls in 3 processes, record differences 0.0, focus equal** | **yes** |
| `sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION])` | 0 / 13 (6 + 6) | **yes** |
| `sdpa_kernel([SDPBackend.MATH])` | 0 / 13 (6 + 6) | **yes** |
| `attn_implementation="eager"` | 0 / 13 | **yes** |
| `use_deterministic_algorithms(True)` (no `warn_only`; the randomness notes say this disables CUDNN_ATTENTION) | 0 / 13 | **yes** |
| `use_deterministic_algorithms(True, warn_only=True)` (the fourth run's `--deterministic`) | 5 / 13 | no |
| `sdpa_kernel([SDPBackend.CUDNN_ATTENTION])` | 5 / 13 | no |
| `cudnn.deterministic=True, benchmark=False` | 5 / 13 | no |
| `allow_bf16_reduced_precision_reduction=False`, `preferred_blas_library("cublas")`, `preferred_blas_library("cublaslt")` (rung b only, 3 processes each, the driver's own sweep) | 1 / 4 each | no |

The cuBLAS workspace, heuristics-cache, CPU-instruction, allocator, launch-blocking, TF32 and cuDNN-benchmark
presets were written but not run on the model. Once Q3 named an attention op, the time went to the attention
backends instead. Agreement in 6 processes is strong but not proof: under the default, at least one key differed
in every group of 6 processes run.

**6. Which kernels ran: the same ones.** The PyTorch profiler (CUDA activity) on 4 processes, one of which
differed on `b/L8_B2`, recorded the same 84 kernel names with the same counts in all of them, against both an
agreeing and a differing pair. Attention was one cuDNN kernel,
`cudnn_generated_fort_native_sdpa_sm90_flash_fprop_wgmma_f16_knob_1_64x128x128_4x1x1_cga1x1x1_kernel0_0`, 364
launches per process. cuDNN's own API log (`CUDNN_LOGLEVEL_DBG=3`, 144,123 lines per process, 8 processes) was
identical, apart from timestamps and PIDs, between a process that differed and one that agreed. So did the
cuDNN frontend log (`CUDNN_FRONTEND_LOG_INFO=1`). **No kernel ran in one process and not the other.** The same
engine, same knob and same launch API calls gave two different results. One caveat: the cuDNN log variable names
come from cuDNN's documentation as I recalled it and did not appear as strings in the installed libraries
(`q5e/cudnn-env-strings.txt`). The logs were written, so the names took effect.

**Rental.** Requested 20:43:23, running 99 s later, setup done 20:46:38 (1 min 30 s), work done 21:13:56,
terminated through the API at 21:14:05 (`Terminated`; the active list was empty afterwards). **30 minutes 42
seconds from the request; about $2.52 at $4.92/h**, against the $6 and 60-minute limits. The account balance
read straight after was $91.15, against $92.42 before ($1.27 lower; the invoice was not checked). rentguard
(`start --provider hyperbolic --no-terminate --budget 2.5`, run from the CPU test VM) recorded the whole rental and
reported "budget reached" at 21:13:35. That count started from the provider's start time, 20:44:30. It did not
end the machine, as configured; the orchestrator ended it 30 s later. Run changes during the rental, all
mine: the driver's Q5 swept settings on the single replayed op, where attention backends have no effect. I
stopped it and ran `q5b.sh`, then `q5d.sh` and `q5e.sh`, which sweep on the model rungs. `q5b`'s comparisons
globbed its own log files and failed; they were redone on the CPU test VM from the copied records
(`compare_fixed.json`).

**What remains unknown.** Why cuDNN's attention kernel gives one of two results for the same inputs,
depending on the process. The same engine is chosen, the same API calls are made, and it is stable within the
process. It also does not happen when the call runs alone in a fresh process. Candidates not tested: state
left by earlier cuDNN graphs in the same process (plan or graph caches keyed by shape), launch-time resources
such as workspace placement, and how work maps onto SMs. Also not established: whether other Hopper parts
(H100) or other cuDNN versions do this, and why an A6000 is unaffected. The likely reason is that PyTorch does
not choose cuDNN attention on Ampere, but this was not checked there. The next step would be the torch-only
reproducer with the model's sequence of attention calls before the failing one (the shapes in `q1`), on an H200.

### Recommendation for a user on an H200 (replaces the fourth run's)

In bf16 on an H200, use a non-cuDNN attention backend when you need numbers that two processes must reproduce.
Either wrap the forward passes in `torch.nn.attention.sdpa_kernel([SDPBackend.FLASH_ATTENTION])` (or
`EFFICIENT_ATTENTION`, or `MATH`), or load the model with `attn_implementation="eager"`. With flash, the full
recorder record agreed exactly in 3 of 3 processes, and the model rungs in 12 of 12. float32 is not needed for
this. `use_deterministic_algorithms(True)` without `warn_only` also worked here, because it disables cuDNN
attention, but it changes much more. `circuitreel preflight` still states the old advice; it is not changed on
this branch.

**Standalone reproducer.** `scripts/h200_bisect/repro_qwen3_sdpa.py` (torch + transformers) runs rung b's four
batches in N fresh processes and prints per-batch distinct outputs: `--backend flash` shows the fix. It was
written after the rental, from rung b, and has run only on a CPU (AGREE). It has not been run as a file on an
H200. `repro_two_process.py` (torch only) runs a single op and agreed on the H200, as reported in question 4.

## 2026-11-23, sixth run: is it cuDNN, without the model? (plan, written before renting)

The fifth run found the mismatch inside `aten._scaled_dot_product_cudnn_attention` but could not reproduce it
with the op alone. Its cuDNN API logs, compared afterwards with addresses kept, differ between processes only in
the base of the virtual addresses and in one host pointer. That pointer is variant-pack UID 4, a by-value scalar
that cudnn-frontend (v1.26.0, the commit PyTorch 2.14.1 pins) adds for its causal diagonal-band mask; it is the
only by-value tensor whose value the log does not show. cuDNN's attention page marks Hopper prefill as
deterministic ("Deterministic: Yes"), so a per-process difference contradicts the documentation.

One single H200 (`bx-h200-seq`), at most 15 minutes and about $1.25, `scripts/h200_bisect/driver2.sh`, in this
order, 8 fresh processes each:

| # | Run | What each outcome means |
| --- | --- | --- |
| 1 | rung b, default (control) | must differ, else the machine does not reproduce and nothing below can be read |
| 2 | `seq_replay.py synth`: the model's 112 attention calls (4 shapes × 28 layers), seeded random inputs, torch only | differs → a torch-only upstream reproducer with no model |
| 3 | `capture_sdpa.py --capture` once, then `seq_replay.py dump`: the real 112 inputs replayed, torch only | differs while 2 agrees → the data matters; both agree → something in the model process besides attention calls matters |
| 4 | rung b with `is_causal=True` replaced by an explicit additive mask (profiled), and the causal control (profiled) | explicit agrees while causal differs, with cuDNN's kernel still running → the causal-mask path |
| 5 | cuDNN 9.28.1.4 (latest on PyPI) swapped in, rung b | agrees → fixed in a later cuDNN (none of 9.24.1–9.28.1's release notes mention it); differs → still there |

Tested before renting on the CPU test VM's CPU (all agree there, as on every CPU so far).

### Results: the sixth run (2026-11-23, 21:31–21:38 UTC)

Machine: 1 × H200, Hyperbolic `us-east-1`, rental `rental-id` (`bx-h200-seq`). GPU UUID
`GPU-00000000-0000-0000-0000-000000000001`, the fourth run's GPU, so not a new sample of hardware. ECC 0 before and
after. Same software as the fifth run until step 5. Requested 21:31:10, running 99 s later, terminated through
the API at 21:38:36 (`Terminated`, active list empty): **7 min 26 s, about $0.61 at $4.92/h**. Records:
`spike_out/process_repro6/`.

| # | Run (8 fresh processes each) | Result |
| --- | --- | --- |
| 1 | rung b, default (control) | **differs**: 2 of 4 batches, 3 distinct whole outputs |
| 2 | `seq_replay.py synth`, **torch only**, seeded random inputs in the model's 112 attention calls | **differs**: 9 of 112 calls, all in the last block (6 × 7 tokens, calls 84–111) |
| 3 | the real 112 inputs, captured once in the model and replayed torch only | **differs**: 26 of 112 calls, again all in the 6 × 7 block |
| 4 | rung b with an explicit additive mask in place of `is_causal` (cuDNN's kernel still ran, 112 launches), and its causal control under the same wrapper and profiler | both agreed in 8 of 8, **so the test reads nothing**: the control did not reproduce under the wrapper |
| 5 | cuDNN 9.28.1.4 swapped in (`torch.backends.cudnn.version()` 92801), rung b | **agreed**: 0 of 4 batches differ |

What this establishes:

* **A reproducer without the model.** Torch alone (2.14.1+cu130 with cuDNN 9.24.0) on an H200 runs a fixed
  sequence of `F.scaled_dot_product_attention` calls with seeded inputs in fresh processes and gets different bytes
  for some calls (`scripts/h200_bisect/seq_replay.py parent synth --procs 8`). A single call alone (fifth run,
  32 processes) never differed. So **earlier attention calls of other shapes in the same process are enough to
  produce it**; transformers, the weights and the other ops are not needed.
* **It is not in PyTorch's own code, as far as this shows.** PyTorch passes the same descriptors, strides and
  alignments in every process (fifth-run logs). cuDNN's documentation marks Hopper prefill attention as
  deterministic. And with the same PyTorch build, swapping cuDNN 9.24.0 → 9.28.1.4 made 8 processes agree where
  the control, minutes earlier on the same machine, did not. That last point is one group of 8, and step 4 shows
  8 agreeing processes can happen under the old version too, so it is evidence, not proof, that a later cuDNN
  fixed it. None of the 9.24.1–9.28.1 release notes mention it. The torch-only sequence (step 2) was not rerun on
  9.28.1.4.
* Not established: which of the earlier calls matter (the sequence was not shortened), whether cudnn-frontend
  (compiled into PyTorch, v1.26.0) or the cuDNN library is at fault, and the mask hypothesis.

**Where to report it.** NVIDIA's cuDNN (or cudnn-frontend) tracker, with `seq_replay.py` as the reproducer:
the failing op is cuDNN's, and it reproduces with torch as the only caller. A short note to PyTorch is
also reasonable, because PyTorch picks cuDNN attention by default on Hopper and pins cuDNN 9.24 in 2.14.1.
Before filing, someone should rerun `seq_replay.py` on 9.28.1.4 and shorten the sequence. Nothing was filed.

**Advice for an H200 user (updates the fifth run's).** Use a non-cuDNN SDPA backend (flash, efficient, math) or
eager attention, as before. Upgrading to `nvidia-cudnn-cu13==9.28.1.4` agreed in one group of 8 processes and is
worth trying, but it is not yet shown to be enough.

## 2026-11-23, seventh run: shorten the reproducer, then cuDNN 9.28.1.4 (plan, written before renting)

One single H200 (`bx-h200-cudnn928`), at most 22 minutes (about $1.80), `scripts/h200_bisect/driver3.sh`.
On cuDNN 9.24.0 first: `seq_replay.py synth` in 16 fresh processes with every call repeated 3 times inside each
process (rate, distinct outputs, self-consistency), then shortened sequences in 16 processes each (only the 6 × 7
block; each earlier block followed by the 6 × 7 block; one call of 8 × 5 then one of 6 × 7), and rung b in 8. Then
`nvidia-cudnn-cu13==9.28.1.4` is installed in the same environment, and the full and two-block sequences (16
processes each), rung b (16) and `circuitreel preflight --loader peft --dtype bfloat16` (two pairs) are rerun.
**9.28 fixes it, as far as this run can show,** if every 9.28 run agrees while the 9.24 runs on the same machine
differ. Any 9.28 difference means it is not fixed.

### Results: the seventh run (2026-11-23, 21:56–22:08 UTC)

Machine: 1 × H200, Hyperbolic `us-east-1`, rental `rental-id` (`bx-h200-cudnn928`), GPU UUID
`GPU-00000000-0000-0000-0000-000000000003`. This GPU had not been used in the earlier runs. ECC 0 before and after.
torch 2.14.1+cu130 and transformers 5.17.0 throughout; cuDNN 9.24.0.43 first, then `nvidia-cudnn-cu13==9.28.1.4`
installed into the same environment (`torch.backends.cudnn.version()` 92400 → 92801). Requested 21:56:23, running
100 s later, terminated through the API at 22:08:25 (`Terminated`): **12 min 2 s, about $0.99 at $4.92/h**.
Records: `spike_out/process_repro7/`.

| Run | cuDNN 9.24.0 | cuDNN 9.28.1.4 |
| --- | --- | --- |
| `seq_replay.py synth`, full 112 calls, 16 fresh processes, each call 3 times per process | **differs**: 9 calls, **the same 9 as in the sixth run on another GPU** (calls 84, 86, 92, 101, 102, 104, 106, 108, 111, all 6 × 7); exactly 2 outputs per call; 3 of 16 processes took the minority output; all 16 processes self-consistent across their 3 repeats | **agrees**: 0 of 112, 16 processes, self-consistent |
| only the 6 × 7 block; each one earlier block followed by the 6 × 7 block; one 8 × 5 call then one 6 × 7 call (16 processes each) | all agree | (two-block runs) all agree |
| rung b (model's batched forward) | **differs**: 2 of 4 batches, 3 distinct whole outputs, 8 processes | **agrees**: 0 of 4, 16 processes |
| `circuitreel preflight --loader peft --dtype bfloat16` | (failed in every earlier H200 pair: runs 3–4) | **`PREFLIGHT OK`, 2 of 2 pairs** (40 s each) |

What this establishes:

* **cuDNN 9.28.1.4 removes the mismatch on this machine**, with the same PyTorch build: every 9.28 run agreed
  (48 sequence processes, 16 model processes, 2 preflight pairs), while 9.24 differed on the same GPU minutes
  earlier. Together with the sixth run's single 9.28 group, that is two H200s. It is the first bf16 `PREFLIGHT OK`
  on any H200. So the fault is in cuDNN 9.24 (or in how cudnn-frontend 1.26 uses it, which did not change between
  the two runs), **not in PyTorch**. None of the 9.24.1–9.28.1 release notes mention it.
* The trigger needs more history than one earlier block. Only the full sequence (or the model) reproduced it. The
  minimal sequence is still unknown, and there are 2 answers per affected call, the same calls on two GPUs.
* Not tested on 9.28: the Unsloth loader, the recorder's full probe (rung d), longer runs, other H200 hosts beyond
  these two.

**Advice for an H200 user (replaces the sixth run's).** With torch 2.14.1, install `nvidia-cudnn-cu13==9.28.1.4`
(or later) into the environment and run `circuitreel preflight`. On 9.24, use a non-cuDNN SDPA backend (flash,
efficient, math) or eager attention.

## 2026-11-23, eighth run: Unsloth and the full probe on cuDNN 9.28.1.4 (plan, written before renting)

Main at b3cc68f (merged `bx/h200-bisect`); branch `bx/h200-verify`. One single H200 (`bx-h200-verify`), at
most 25 minutes (about $2), `scripts/h200_bisect/driver4.sh`. Unsloth 2026.11.9 as installed in the fourth run
(torch 2.14.1+cu130, cuDNN 9.24.0). Runs, in order:

1. control on 9.24: `circuitreel preflight --loader unsloth --dtype bfloat16` once; expected to fail, and its
   message should now print the cuDNN upgrade command;
2. `pip install --no-deps nvidia-cudnn-cu13==9.28.1.4` (and `pip check`, expected to report torch's pin);
3. the Unsloth preflight twice and the PEFT preflight once on 9.28;
4. the product path end to end: `scripts/unsloth_spike/setup_check.py train bf16` (Unsloth + SFTTrainer + the one
   `circuitreel.watch` line, 200 steps), the run directory copied, `circuitreel probe` (the full probe: attention
   rows, interventions, direct attribution) on each copy in its own fresh process, the two records compared with
   the preflight's comparison (`compare_runs.py`), and `setup_check.py verify bf16` (bars U1–U4).

**Works as expected** if steps 3 and 4 all report identical records, the bars pass, and each record's
`run.cudnn_version` is `9.28.1`. Any difference means it does not.

### Results: the eighth run (2026-11-23, 22:42–22:55 UTC)

Machine: 1 × H200, Hyperbolic `us-east-1`, rental `rental-id` (`bx-h200-verify`), GPU UUID
`GPU-00000000-0000-0000-0000-000000000001` (the GPU of the fourth and sixth runs), driver 580.196.07, ECC 0 before
and after. Unsloth 2026.11.9, torch 2.14.1+cu130, transformers 5.17.0, PEFT 0.22.0, TRL 1.15.0. Requested 22:42:11,
running 100 s later, terminated through the API at 22:55:44 (`Terminated`): **13 min 33 s, about $1.11**.
Records: `spike_out/process_repro8/` (the two 58 MB full-probe records are not committed; their sha256 are in
`sc_runs/sha256.txt`).

| Run | Result |
| --- | --- |
| control, cuDNN 9.24.0: `circuitreel preflight --loader unsloth --dtype bfloat16` | **exit 1** (effect margin 0.44, logprob 0.26). The new message named cuDNN 9.24 and printed `pip install --no-deps "nvidia-cudnn-cu13==9.28.1.4"` (`control_unsloth_924.txt`) |
| `pip install --no-deps nvidia-cudnn-cu13==9.28.1.4`, then `pip check` | `torch.backends.cudnn.version()` 92801; `pip check` exit 1, reporting only `torch 2.14.1 has requirement nvidia-cudnn-cu13==9.24.0.43 ... but you have nvidia-cudnn-cu13 9.28.1.4`, as the message warns |
| Unsloth preflight on 9.28, twice | **`PREFLIGHT OK`, 2 of 2** (46 s each) |
| PEFT preflight on 9.28 | **`PREFLIGHT OK`** |
| full probe, end to end: `setup_check.py train bf16` (Unsloth + SFTTrainer + `circuitreel.watch`, 200 steps, 55 s), the run copied, `circuitreel probe` on each copy in its own fresh process | both exit 0; the two records (11 steps, 1,430 observations each, attention rows, interventions and direct attribution) are **identical**: 0.0 in every baseline, paired effect and direct value, same steps, focus heads and interventions, 100% same verdicts (`compare_runs.py`). The files' sha256 differ only because each stores its own run id, time and path |
| `setup_check.py verify bf16` | **U1–U4 all pass**; the prober's mean log P on the taught prompts differs from the trainer's own by 1.0e-6 nats (largest single prompt 3.7e-5) |
| `run.cudnn_version` in both full-probe records | `9.28.1` |

**Works as expected, by the bars written before the run.** With cuDNN 9.28.1.4 on an H200 that differed on 9.24
minutes earlier, the Unsloth loader and the full probe agree exactly across fresh processes, and records now
show which cuDNN made them. One machine, one try each for the full probe. Recorder steps past 200, other models,
4-bit and multi-GPU layouts were not run.

## 2026-11-24, ninth run: the preflight on every Modal GPU model (plan, written before running)

Branch `mx/modal-sweep`. The cuDNN 9.24 attention mismatch has only been seen on H200s. An H100 was never tested
(none would start on Lambda or Hyperbolic), and the Lambda machines that agreed were Ampere parts. Modal bills by
the second and lets a function pin an exact GPU model, so one script can ask the question on every model it
offers. This is also the first circuitreel run on Modal, to see whether a serverless service removes the setup
problems of the rented machines (driver and torch mismatches, boots of up to 18 minutes).

**Design.** `scripts/modal_sweep/sweep.py`. One container per GPU model: T4, L4, A10, L40S, A100-40GB, A100-80GB,
RTX-PRO-6000, H100 (pinned with `H100!`, so it is not upgraded to an H200), H200, B200. The image pins the fifth
run's software (torch 2.14.1+cu130 with its own cuDNN 9.24.0.43, transformers 5.17.0, PEFT 0.22.0) and holds
Qwen3-0.6B. In each container, `circuitreel preflight --model Qwen/Qwen3-0.6B --loader peft --dtype bfloat16`
runs twice (two pairs of fresh processes). The driver comes from Modal's hosts and is recorded, not chosen.

**Bars, per GPU model.** `agrees` if both pairs exit 0; `differs` if any pair exits 1; `no verdict` if a pair exits
2 or the container fails. For every model that differs, the same check is rerun with cuDNN 9.28.1.4 installed over
torch's (`--cudnn 9.28.1.4`); `fixed by 9.28` if both pairs then exit 0.

**What each outcome would mean.** H100 differs: the fault is Hopper-wide on this torch build, as the preflight's
advice already assumes. H100 agrees and H200 differs: it is narrower than Hopper. H200 agrees on Modal: it depends
on the host or driver as well, and the earlier machines were not the whole story. A non-Hopper model differs: the
advice text is too narrow. Two pairs can miss an intermittent fault; on the H200s every pair failed (12 of 12).

**Money.** Each container has a 600-second limit, so the most this can cost is ten containers for ten minutes at
Modal's list prices, about $4.50 (T4 and B200 prices were not checked and are estimated). Expected: about four
minutes each, under $2. The 9.28 rerun on the models that differ is extra, at most the same again per model. Cap
for the whole run: $5. Run from the CPU test VM with Modal's client; no machine is rented and rentguard is not used.

### Results: the ninth run (2026-11-24, 08:06–08:21 UTC, Modal; 9.28 rerun 08:24–08:38 UTC)

**Answer: only the Hopper cards differ, and cuDNN 9.28.1.4 fixes both.** With torch 2.14.1+cu130 and its own cuDNN
9.24.0.43, two fresh processes disagreed on the H100 and the H200 in both pairs, and agreed exactly on the other
eight GPU models in both pairs. With cuDNN 9.28.1.4 installed over torch's, the H100 and the H200 agreed exactly in
both pairs. Records: `spike_out/modal_sweep/default.json` and `cudnn928.json` (with each pair's printed output).

| GPU (compute capability) | Driver | cuDNN 9.24: exits, largest paired-effect difference, cells with the same verdict | Seconds per pair | cuDNN 9.28.1.4 |
| --- | --- | --- | --- | --- |
| Tesla T4 (7.5) | 620.70.06 | 0, 0: 0.0, 100% | 438, 437 | not run |
| L4 (8.9) | 610.57.04 | 0, 0: 0.0, 100% | 127, 127 | not run |
| A10 (8.6) | 610.57.04 | 0, 0: 0.0, 100% | 91, 90 | not run |
| L40S (8.9) | 620.70.06 | 0, 0: 0.0, 100% | 65, 63 | not run |
| A100 40 GB (8.0) | 620.70.06 | 0, 0: 0.0, 100% | 79, 77 | not run |
| A100 80 GB (8.0) | 610.57.04 | 0, 0: 0.0, 100% | 71, 70 | not run |
| RTX PRO 6000 Blackwell (12.0) | 620.70.06 | 0, 0: 0.0, 100% | 68, 44 | not run |
| B200 (10.0) | 620.70.06 | 0, 0: 0.0, 100% | 65, 40 | not run |
| **H100 80 GB (9.0)** | 620.70.06 | **1, 1**: 0.75 and 0.875; 90.1% and 91.5% | 53, 51 | **0, 0**: 0.0, 100% (53, 51 s) |
| **H200 (9.0)** | 620.70.06 | **1, 1**: 0.875 and 0.75; 89.4% and 94.4% | 58, 55 | **0, 0**: 0.0, 100% (63, 58 s) |

Against the plan's outcomes: the H100 differs, so the fault is Hopper-wide on this torch build, as the preflight's
advice assumes (it keys on compute capability 9 with a CUDA 13 build and cuDNN below 9.28.1). No non-Hopper model
differed, including the two Blackwell parts. The H200 differs on Modal as it did on Hyperbolic, on another driver
(620.70 against 580.196) and another provider's hosts, so it does not depend on those machines.

Limits. Two pairs per model, one container each; the 9.28 rerun landed on different physical cards from the 9.24
run (different GPU UUIDs), so "fixed" compares two H100s and two H200s, not the same card before and after (the
seventh run did that on one H200). Plain transformers + PEFT only; Unsloth was not run here. The drivers are
Modal's and were not chosen. A T4 has no native bfloat16 and took seven minutes per pair.

**Changes to the plan, made before the sweep and after a T4 smoke test** (`--gpus T4`, one pair, `PREFLIGHT OK`):
containers get 8 CPUs and 24 GB; the per-container limit became 420 s, with 1,100 s for the T4 and 700 s for the L4;
the script gives up on a GPU that gets no container within its wait. Earlier attempts on an L4 produced nothing:
their output was hidden by my own capture, an L4 had no capacity for at least 150 s at that time (a T4 started in
4 s), and I stopped them. Whether the default CPU allocation also slowed them was not established.

**Modal as a place to run this.** No machine setup, driver mismatch or boot wait: a CPU function answered in 3 s and
a T4 in 4 s, and ten GPU models ran in parallel from one script in 15 minutes (the T4 was the long one; the other
nine finished within 5). Capacity is not guaranteed (the L4). Cost, estimated from run times and list prices, not
read from billing: about $1.60 for the sweep, about $0.35 for the rerun, and perhaps $0.50 for the stopped attempts,
against my own $5 cap.
