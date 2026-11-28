# reel

Working name. One server for training and fine-tuning runs: **orchestrate, train, observe, analyse.** Agents
use it through MCP; people use a page served from the same process. It is built on
[circuitreel](../circuitreel/) (what happened inside the run) and [rentguard](../rentguard/) (what happened to
the rented machine). The design is [docs/mcp-design.md](docs/mcp-design.md).

**Scope.** reel is the product: the MCP server and the app that link the other two packages, and the
orchestration that rents and launches. It does not train or probe a model (circuitreel does; the `lora` template
is circuitreel's) and it does not guard a machine on its own (rentguard does). See
[the architecture page](../../docs/architecture.md).

This is a first working version of all four parts. What has and has not been run is stated under each.

## The four parts

| Part | Tools | What it has been run on |
|---|---|---|
| **Train** | `start_training` (your script, or circuitreel's `lora` template) | A real LoRA fine-tune of SmolLM2-135M and of a tiny GPT-2 on a CPU, started through the MCP server |
| **Observe** | `register_run`, `list_runs`, `run_status`, `findings`, `series`, `wait_for_event`, `start_following` | The same runs: events arrived while training ran, and a follow job on the same machine produced probe results at each snapshot |
| **Analyse** | `start_probe`, `launch_probe`, `verdicts`, `start_export`, `job_status`, `cancel_job` | Answers probe and export on SmolLM2-135M; a full probe and verdicts on the tiny GPT-2; an answers probe of a 7B model on a rented GPU on Modal, Hyperbolic and Lambda |
| **Orchestrate** | `list_offers`, `launch` (with a probe on the training machine when training ends, or a second GPU that follows the run live), `terminate` | Real launches on Lambda, Hyperbolic and Modal, and every limit seen to end a real run on Modal and Hyperbolic (below). On a Slurm cluster of your own: a one-node test cluster only (below) |

One more tool joins a run to the experiment tracker a team already uses: `send_to_tracker` (Weights & Biases,
MLflow, Trackio). reel does not replace the tracker; see "Experiment trackers" below.

The same functions are behind the page (`reel serve`), which shows the runs, loss, what the run learned and
kept, the input checks, the probe, the machine and the event feed, and can start a probe or a follow.

## What is not built, or not shown

- **The time limit has ended real runs on all three providers.** See "Limits seen to fire" below. On Lambda a
  killed launch job is covered by SkyPilot's idle shutdown, not by rentguard, whose limit there is the owner's own
  (105 minutes in this setup). That kill also leaves rentguard's `attach` loop running until it is stopped.
- **The budget limit cannot fire before the time limit.** `launch` refuses a plan whose price times `max_hours` is
  over the budget, so the launch job's estimate reaches the budget only at `max_hours`. The budget is enforced by
  that refusal. On Hyperbolic rentguard holds the same budget separately.
- **The pinned environment has met three drivers.** Every rented run trains in one environment,
  `packages/reel/src/reel/environment.lock`: 108 packages at exact versions, torch 2.14.1 built for CUDA 12.6. It
  has run on Modal (A10, L40S, H100), a Hyperbolic H100 (driver 580) and a Lambda A10 (driver 570). It needs a
  driver of the 525 series or later, and nothing older than 570 has been tried. The lock has no hashes. On
  2026-11-28 the three tracker clients (wandb, mlflow-skinny, trackio) and what they need were added: 47 packages,
  with the 61 earlier ones unchanged. **That larger lock has run on a Lambda A10 only**; Modal and Hyperbolic ran
  the earlier one.
- **Following on a second GPU is built for Modal and Hyperbolic, not for SkyPilot clouds.** `launch` with
  `follow_gpu` is refused on Lambda and the rest; there the run is probed on its own machine when training ends.
  A follower cannot be added to a run that is already training.
- **The follower has only been run beside one training GPU and LoRA adapters.** Its snapshots were 2 to 10 MB. A
  full fine-tune's are the size of the model and cross between two machines each time; that transfer has not been
  measured, and neither has a run on several GPUs.
- **How far behind the follower is has only been seen from here.** This machine copies records every 20 seconds, so
  the lags below are upper bounds with that grain, not the follower's own.
- **`launch_probe` sends every snapshot that is here.** With the size rule that is all of them for an adapter and
  the first and last for a run over 2 GB.
- **A probe's answers depend a little on the GPU.** The same 7B run scored 0.967 on its held-out reviews on an A10
  and 0.958 on an H100 (116 and 115 of 120). circuitreel's own study found the same: the GPU model changes some
  verdicts.
- **After a killed launch job, `terminate` is what cleans up.** `run_status` shows the launch as lost and says
  so; rentguard or the provider's limit still ends the run; `terminate` then copies the records back, deletes a
  Modal volume and closes the record. Until it is called, a Modal volume stays, and the record says "lost".
- **On Modal, waiting for a GPU counts against `max_hours` and the estimate.** The 7B run waited five minutes for
  an L40S, which Modal does not bill.
- **Slurm has only met a test cluster.** One node, no GPU, on the launching VM. Multi-node jobs, real GPUs,
  queues with a wait, accounts and QOS, and a cluster whose home is not shared have not been tried.
- **Passing a tracker's key has met Lambda only, and no tracker server.** `pass_env` is built for all three
  ways of launching, with tests for each; one real launch on Lambda carried a variable to the machine (below).
  No real run has logged from a rented machine to a W&B, MLflow or Trackio server, since none is reachable from
  here with an account.
- **rentguard is the second guard on all three providers.** `launch` starts rentguard's watch in processes of its
  own, which keep going if the launch job is killed: by attaching to the cluster's machine on Lambda (under the
  limits in rentguard's configuration), and with the plan's own budget and time limit on Hyperbolic and Modal. A
  Hyperbolic machine never shuts itself down, so there rentguard matters most. On Modal the platform's function
  timeout is a third defence, ten minutes after `max_hours`.
- **The `start_following` tool still follows on this machine only.** A second rented GPU is a setting of `launch`
  (`follow_gpu`), chosen before the run starts. The training process scoring its own probes is not built.
- **Following on the machine that trains is slow.** On an 8-core CPU, a 120-step fine-tune took about 19 minutes
  with a follow job beside it, against about a minute alone. That is why it is refused unless the caller says the
  probe has its own GPU.
- **A full probe can be far too slow.** On the same CPU a full probe of SmolLM2-135M (270 heads) had not finished
  its first snapshot after 18 minutes and was cancelled. The design's refusal above a head count is not built.
- **The desktop app has not been run on a Mac.** `reel app` opens the page in a window of its own (a native web
  view, through pywebview) and falls back to the browser where there is no window toolkit. `install.sh` on a Mac
  also makes `~/Applications/Reel.app`, which starts it. The window, the file chooser and the app bundle have
  never run: only the page has, in Chromium on Linux.
- **Sign-in is one token per machine.** The page and its API need the server's token, which the address `reel
  serve` prints carries once. There are no accounts, and anyone with that address can do what the page can.
- **The page starts LoRA runs from the template only.** Your own training script, `launch_probe` and export are
  reached through the MCP tools, not the page.
- **Runs never recorded with `circuitreel.watch` are refused.**

## Your own Slurm cluster

`cloud="slurm"` (or `"slurm/CLUSTER"`, `"slurm/CLUSTER/PARTITION"`) sends a run to a Slurm cluster you already have,
through SkyPilot's Slurm support. SkyPilot needs SSH access to the login node, named in `~/.slurm/config`; `sky check
slurm` says whether it works.

What differs from renting:

- **Nothing is rented and nothing is priced.** `list_offers` shows the GPU type on your clusters with how many are
  free now. `budget_usd` is not used, the owner's spend switch is not asked for, and `confirm_spend=true` alone
  starts the job. rentguard has nothing to watch.
- **`gpu` is the cluster's own name** for the GPU type (its GRES type), or `"none"` for a CPU partition, which
  also skips the check that torch sees a GPU.
- **`max_hours` plus ten minutes becomes the Slurm job's time limit**, set in the task as SkyPilot's
  `slurm.sbatch_options.time`. Slurm enforces it, so it still ends the job if the launch job here is killed.
  SkyPilot has no autodown on Slurm. A partition that allows less time refuses the job.
- **The run's folder is temporary.** SkyPilot gives each launch a home of its own under your home on the cluster
  (`~/.sky_clusters/NAME-HASH`) and removes it at teardown. reel copies the run's records back first, finding the
  folder by the launch's name. Anything else the script must keep has to go to a path of your own.
- **The pinned environment is built once.** It goes to `~/.reel/venv-LOCKID` in your real home on the cluster and
  later launches link to it. Downloaded models go to your own Hugging Face cache, not the temporary home.
- **SkyPilot adds a line to `~/.bashrc` on the cluster** (`source ~/.sky_ssh_rc`), which moves `HOME` only inside
  its own sessions. That is SkyPilot's doing, on any Slurm cluster it is pointed at.

Checked 2026-11-27 on a one-node Slurm 23.11 installed on the launching VM for this purpose (8 CPUs, no GPU, one
made-up GPU type so a GPU could be asked for), through SkyPilot 0.14.3. Nothing here has run on a real cluster, on
more than one node, or on a real GPU under Slurm.

| What was done | What happened | Seconds |
|---|---|---|
| `launch` with the made-up GPU | Slurm ran the job with `--gres` and a 40-minute limit; the environment was built (6.6 GB); torch saw no GPU, so reel refused to train; log fetched; job cancelled | 121 |
| `launch` with `gpu="none"`, SmolLM2-135M, 60 steps | trained on the CPU under Slurm, environment reused, events and snapshots arrived here while it trained, run linked as `slurm:JOBID`, job cancelled at the end | 161 |
| launch job and its wrapper killed with SIGKILL while training (limit of 12 minutes) | Slurm ended the job itself: `TIMEOUT`, at 12 min 17 s. In between `run_status` showed the launch as "lost" | 737 |
| `terminate` while training | Slurm job cancelled in 10 s. **The launch job went on saying "training" for 11 more minutes**, until `max_hours`, copying from a machine that was gone | 763 |
| the same after the fix | cancelled in 10 s; the launch job ended 25 s later, saying the machine was torn down from outside | 107 |
| after merging with the probe-after-training change: `gpu="none"`, 60 steps | trained, then circuitreel's probe ran in the same Slurm job on the CPU; six snapshots, the probe's record and the dashboard came back; the run was sent to an MLflow server; job cancelled | 166 |
| the same code: `terminate` while training | cancelled in 10 s; the launch job ended 10 s later, recording "the job on the machine failed" | 83 |

What those runs changed in the code: the job's log is read from its files, because `sky logs --no-follow` printed
nothing for an ended job on Slurm; the environment and the model cache were moved out of the temporary home,
where each launch would have downloaded both again; and a launch job now ends when SkyPilot says its cluster no
longer exists. That last fault was not Slurm's: a launch on any SkyPilot cloud waited out `max_hours` after
`terminate`. The fix has only been run on the test Slurm.

## Experiment trackers

reel does not replace Weights & Biases, MLflow or Trackio. It adds to a tracker run what the tracker would not
otherwise have:

- **circuitreel's record of the run**: how it ended, the code's commit, the input checks (with an alert per
  warning where the tracker has alerts) and the first batch's counts. circuitreel builds and sends it
  (`packages/circuitreel/docs/integrations.md`); it holds no training text.
- **The machine half, which only reel knows**: provider, GPU, minutes, estimated cost, how the machine ended and
  whether teardown worked, as `reel/cost_usd`, `reel.provider` and so on.

A run reaches a tracker in three ways:

1. **Its training script reports to one** (`report_to="wandb"` and the like). `watch` sends the record into that
   same tracker run while it trains. When the launch ends, reel adds the machine half from here. On a rented
   machine the script needs the tracker's key: `launch(pass_env=["WANDB_API_KEY", "WANDB_PROJECT"])` sets the
   named variables of this server's environment on the machine. Only names are given; the values are read when
   the machine is started and are written to no plan, task file or record here. Only the trackers' own variables
   may be named, plus any the owner lists in `REEL_PASS_ENV`. The `lora` template takes `--report-to wandb`,
   `mlflow` or `trackio`, and the pinned environment has the three clients.
2. **The owner names one**: `REEL_TRACKER=mlflow` (or `wandb`, `trackio`) with `REEL_TRACKER_PROJECT`, in the
   server's environment. Every launch then ends by starting a tracker run from this machine with the trainer's
   logged rows, the record and the machine half. This needs no tracker key on the rented machine.
3. **`send_to_tracker`**, for any registered run, at any time. The first call for a tracker starts a tracker run;
   later calls write to the same one.

`run_status` lists the tracker runs under `trackers`, and the page shows them. Credentials are this machine's own
(`WANDB_API_KEY`, `MLFLOW_TRACKING_URI`, ...). A tracker that cannot be reached is reported in the reply, or in
the launch record under `tracker`, and never fails a launch.

Tested against a real MLflow store (SQLite) with the stand-in `sky`. Run once for real, 2026-11-28: an MLflow
3.18 server on the launching VM, `REEL_TRACKER=mlflow`, and a launch on the test Slurm. When the launch ended the
server held one run named after the launch, with the trainer's 60 loss points, circuitreel's tags and counts,
`reel.provider=slurm`, `reel/machine_minutes=2.67` and the record as two artifacts. Not run: W&B against a server
(no account here; circuitreel's tests use W&B offline), a hosted Trackio Space, and a rented run whose own script
reports to a tracker.

## Providers

| Provider | How | Status |
|---|---|---|
| Lambda | SkyPilot, with rentguard attached by `launch` | Run for real (below), with the pinned environment; none of its limits seen to fire |
| Hyperbolic | `cloud="hyperbolic"`: reel's own driver over Hyperbolic's API, with rentguard started with the plan's budget and time limit. Needs the key in `~/.hyperbolic/api_key` and an SSH key saved on the account (`REEL_HYPERBOLIC_KEY`, default `~/.ssh/hyperbolic_ed25519`, with its `.pub` beside it) | Run for real (below), limits seen to fire |
| Modal | `cloud="modal"`: reel's own driver, since SkyPilot does not cover Modal, with rentguard started with the plan's budget and time limit. Needs a Modal token and `usd_per_hour` | Run for real (below), limits seen to fire |
| A Slurm cluster of your own | `cloud="slurm"`: SkyPilot's Slurm support, see above | Run on a one-node test cluster only |
| Any other SkyPilot cloud | SkyPilot, once `sky check` shows it enabled | Never launched |

SkyPilot 0.14.3 lists Hyperbolic but cannot launch on it: it refuses autodown there, and without autodown its
provisioner's calls get HTTP 404 from Hyperbolic's current API. Its catalogue also prices an H100 at $1.29 an hour
where Hyperbolic charges $3.49. A real attempt rented nothing and left a cluster record that needed
`sky down --purge`.

## Real launches

2026-11-26, Lambda through SkyPilot 0.14.3, each a 2,000-step LoRA fine-tune of SmolLM2-135M with a follow job on
the launching VM. Costs are list price times elapsed time, not invoices. After each one the Lambda API listed no
instance.

| Launch | What happened | Minutes | About |
|---|---|---|---|
| RTX6000 | no capacity; `sky launch` failed in 8 s, nothing rented, teardown ran | 0.1 | $0.00 |
| A10 | worked end to end: records copied back, probe results arrived here at every snapshot, torn down when the run finished. **But it trained on the machine's CPU**: torch from PyPI could not see the A10 | 25.9 | $0.56 |
| A10 | the new GPU check stopped it; the job's log went with the machine, so the cause was not known | 5.0 | $0.11 |
| A10 | with the image's packages visible: its PIL was too old for transformers. Job ended, log fetched, torn down | 6.6 | $0.16 |
| A10 | the same with pillow upgraded: its numpy was too old | 4.4 | $0.10 |
| A10 | own virtual environment, torch builds tried until one saw the GPU (cu126 did): trained on `cuda:0` in 162 s, followed live from here, torn down | 9.3 | $0.20 |
| A10 | the same, with rentguard started by `launch`: it attached while the machine booted, its estimate ($0.22) agreed with reel's ($0.23), and its GPU readings and events appear in `run_status` and `series` | 10.6 | $0.23 |

Later the same day, on the other two providers (each the same fine-tune, followed from the launching machine):

| Launch | What happened | Minutes | About |
|---|---|---|---|
| Hyperbolic H100 through SkyPilot, twice | refused (no autodown), then HTTP 404 from its provisioner; nothing rented | 1 | $0.00 |
| Modal A10 | worked on the first try: trained on `cuda:0`, records downloaded from the volume while it trained, app stopped, volume deleted | 4.6 | $0.09 |
| Hyperbolic H100, own driver | rented once, rentguard started, the job died (the image has no venv module), log fetched, terminated | 1.2 | $0.07 |
| Hyperbolic H100, own driver | trained on `cuda:0` in 122 s, followed live, terminated; rentguard's estimate ($0.33) agreed with reel's ($0.32); the API no longer lists the rental | 5.6 | $0.32 |

What these changed in the code: the default setup, a check that refuses to train when torch cannot see the GPU,
ending a rental when the job on the machine has ended, and fetching that job's log before teardown.

2026-11-27, with the pinned environment. SmolLM2-135M runs are the same 2,000-step fine-tune as above.

| Launch | What happened | Minutes | About |
|---|---|---|---|
| Modal A10 | image built from the lock; trained on `cuda:0`, followed live, torn down | 5.7 | $0.11 |
| Modal L40S, **Qwen2.5-7B-Instruct** | LoRA (rank 8, bfloat16, batch 16) on 2,000 SST-2 reviews relabelled with two made-up words. Waited 5 min for the GPU, 80 s to download, 300 steps in 47.5 s. Loss 15.7 to 0.019. Seven 10 MB snapshots and the records copied back; torn down | 7.7 | $0.25 |
| Hyperbolic H100 | setup installed in about 70 s and torch saw the GPU, then the run aborted at its first step: torch needed to compile a C helper and the machine's Python had no headers. Log fetched, terminated | 2.3 | $0.13 |
| Hyperbolic H100 | with uv's own Python (headers present): trained on `cuda:0` to step 7,000, ended by the time limit (below) | 9.4 | $0.54 |
| Modal H100 | the final image: trained on `cuda:0`, followed live, torn down | 3.8 | $0.25 |

The 7B run, probed by hand on a Modal A10 in 107 s (reel has no tool for this yet): on 120 held-out reviews the
taught labels went from 0.00 correct at step 0 to 0.93 at step 50 and 0.97 at step 300. The built-in groups held
(copy 1.00, fact 1.00, sum 1.00 to 0.93), chat retention kept 60 of 60, and 12 of 12 chat replies ended. reel's
input checks reported no finding and left three unchecked, since the template gives `watch` no answer marker. The
record was written beside the run and `run_status` reads it.

## Limits seen to fire

2026-11-27. Each row is a real run that could not finish in its time. "Checked" is what the provider itself listed
afterwards. The first two rows are faults these runs found; the rest are after the fix.

| Provider | What was done | What ended the run | Checked |
|---|---|---|---|
| Modal A10 | time limit of 15 min | the launch job, on time. **It recorded "teardown ok" while the container trained on for about three and a half minutes**, until Modal noticed its client was gone | one container still listed after the record said ok |
| Modal A10 | `terminate` called while training | **nothing: `modal app stop NAME` fails for an app started by `modal run`**, which has only an id | app and container still listed |
| Modal A10 | time limit of 288 s | the launch job, at 298 s | app stopped, no container, volume deleted |
| Modal A10 | `terminate` called while training | `terminate`, within 10 s; the launch job then saw the run aborted and ended | app stopped, no container |
| Modal A10 | `cancel_job` on the launch job | the launch job, within 25 s | app stopped, no container |
| Modal A10 | launch job and its wrapper killed with SIGKILL | Modal's own function timeout, 322 s after the kill (`max_hours` was 360 s) | app stopped, no container; the volume was left |
| Hyperbolic H100 | time limit of 540 s | the launch job, at 561 s | no active rental |
| Hyperbolic H100 | launch job and its wrapper killed with SIGKILL | rentguard, at its deadline 554 s after the kill (`max_hours` plus 5 min), termination confirmed | no active rental |
| Modal A10, with rentguard as the guard | launch job and its wrapper killed with SIGKILL | rentguard, at its deadline 8 min after it started (`max_hours` of 3 min plus 5), termination confirmed. `run_status` showed the launch as "lost" and rentguard as watching in between | app stopped, no container; the volume was left |
| Modal A10 | launch job killed with SIGKILL, then `terminate` called | `terminate`, in 18 s: app stopped, records copied back, volume deleted, and the record changed from "lost" to how it ended | app stopped, no container, no volume |
| Lambda A10 | time limit of 540 s | the launch job, at 569 s | no cluster |
| Lambda A10 | launch job and its wrapper killed with SIGKILL | SkyPilot's own shutdown of an idle machine, about 15 minutes after the kill: the job's `timeout` (6 min) ended training, then 10 idle minutes. rentguard was watching and recorded the end; its own limit there is the owner's, 105 minutes, and was not reached | no cluster. The `rentguard attach` loop the launch job had started was left running and had to be stopped by hand. Fixed on 28 November 2026: the loop now ends itself (below) |

The fix: reel finds a Modal app's id in `modal app list`, stops it by id, and writes "ok" only once Modal lists the
app stopped with no container. If Modal does not agree in four minutes the record says so and the volume is kept.

All of the runs above together came to about $2.60 at list prices. The driver for these runs, the data builder
and the hand-run probe are in `scripts/real_launches/`.

## After the move to one repository

2026-11-27, later, from `packages/reel` with circuitreel and rentguard installed from this repository. About $1.00
at list prices in all.

One launch per provider, the same 2,000-step SmolLM2-135M fine-tune, each followed live and torn down:

| Launch | What happened | Minutes | About |
|---|---|---|---|
| Modal A10 | trained on `cuda:0` | 4.6 | $0.09 |
| Hyperbolic H100 | trained on `cuda`, rentguard watching | 3.8 | $0.22 |
| Lambda A10 | the first Lambda run in the pinned environment (driver 570): trained on `cuda:0`, rentguard attached | 8.6 | $0.19 |

`launch_probe` on the 7B run above, on each provider. Each time circuitreel's probe ran on the rented GPU, its
record came back beside the run, `run_status` read it, and the machine was torn down:

| Probe | Minutes | About | Held-out reviews correct at step 300 |
|---|---|---|---|
| Modal A10 | 3.0 | $0.05 | 0.967 |
| Hyperbolic H100 | 2.5 | $0.14 | 0.958 |
| Lambda A10, through SkyPilot | 7.2 | $0.15 | 0.967 |

All three give 0.000 at step 0 and 0.925 at step 50, and chat retention kept 60 of 60 each time. The two A10s
agree at every step; the H100 differs from them by one review in 120 at steps 200 and 300.

## The app

`reel app` (a window) and `reel serve` (a browser) show the same page. It has three views: the runs, with loss,
what the run learned and kept, the input checks, the probe, the machine and what to do when something went wrong;
**New run**, which plans a LoRA fine-tune on a rented GPU from a model name and a data file, shows the most it can
cost, and rents only after that; and **Setup**, which is `reel doctor` with a button to allow renting until the
app is closed. That switch is the owner's and belongs to the app's own process: it does not reach the MCP server.

Driven for real in Chromium on 28 November 2026 (`scripts/real_launches/page_launch.py`): from an empty app,
New run with the sample data, the plan ($0.28 at most), allow renting, rent. The launch showed as starting at
once, the run appeared when the machine was up, and two minutes later it was finished, probed and torn down for
about $0.04, with no error in the browser's console. Two faults were found this way and fixed: a run launched
from an empty app never appeared, and values typed just after choosing the sample were wiped by a late redraw.

## Before a run: the check

`preflight` (an MCP tool, and the first thing **New run** does) looks at a planned fine-tune before anything is
rented or started. The look at the data is circuitreel's `dry-run`: the first rows as the model will see them
with the graded part marked, whether each ends on a token generation stops on, the input checks a run would
otherwise only report from its first batch, row lengths, rows left out as too long, and how many times the
steps go over the data. reel adds what a launcher knows: whether the model's weights fit the GPU (a rough rule,
said as one), and a time and cost estimate taken from an earlier run of the same model recorded here. With no
earlier run it estimates nothing and says so. `ok` is false when the data cannot be used, the schedule makes no
sense (20 or more passes, or under half a pass) or the weights cannot fit; the page then offers "Rent it anyway".

Run for real on 28 November 2026 on the sample: 2,000 steps was refused as about 148 passes over 108 rows (the
setting several of this README's own earlier test runs used), and 60 steps passed.

### A launch makes the check itself

`preflight` only helps an agent that calls it. The reports this is built against are of agents that did not: of
eleven issues on `anthropics/claude-code` where an agent ran paid training and lost money or time, the commonest
story is code or data that was first tried on the rented machine (#44993: six broken deployments; #44532:
repeated dependency failures; #42329: three jobs killed by a wrong setting). So `launch` now checks before it
rents, and puts what it found in the plan as `preflight`:

- **template `lora`:** the whole pre-flight above, read from the launch's own `args` and `files`, plus the probe
  file (`--probes`) compared with the training data (circuitreel's `overlap`: rows in both, exactly or nearly).
- **a script of your own:** that it parses, and that what it imports at its top level is in the pinned
  environment or in `packages`. Both otherwise fail in the first second of a rented job. The import check maps a
  module to a package by name with a short table of exceptions (`sklearn`, `PIL`, `yaml`), so it is a warning and
  never a refusal; with a `setup` of your own it is not made.

`preflight.blocking` is what would waste the rental: data that cannot be used, a schedule that makes no sense, a
model that cannot fit, an input-check **warning** (no training targets, an end token that is not graded, answers
that do not end on a stop token), probe rows that are in the training data (from one row in twenty), or a script
that does not parse. With any there, `confirm_spend=true` is refused with the reasons and nothing is rented.
`skip_preflight=true` (`--skip-preflight`) rents anyway and the kept plan records that it did. `preflight.warnings`
do not stop a launch. A check that cannot be made (no network for the tokenizer, `--model` not in `args`) says
why under `preflight.why` and stops nothing.

What it does not do: it does not run the script. A script that parses and imports cleanly can still fail on its
first step, and a script of your own gets no look at its data.

`start_training` (this machine, nothing rented) makes the same check before it starts. For a script of your own
the imports are asked of the interpreter that will run it, so a module it cannot find is an answer and not a
guess, and it refuses the start. What the check found is kept as `preflight.json` in the run's folder and the
warnings are the job's caveats. The page's buttons pass `skip_preflight` themselves: the person pressing one has
the check on the screen above it.

Seen for real on 28 November 2026. Nothing rented: against the sample with its own probe file the check found
0 of 20 probe rows in the training data; with three training prompts copied into the probe file in capitals it
found 3 of 23, and `reel launch ... --confirm-spend` was refused with no rental made. Two launches then went
through the check to real Hyperbolic H100s (below). The import check and the local-training check are covered by
tests only.

### Two runs broken on purpose

To see the rules for a run that trains nothing fire on real runs, two were launched through `reel launch` with the
LoRA template on the sample (SmolLM2-135M, 80 steps, one H100 each, about $0.40 together, both torn down):

| Learning rate | What the run logged | What `circuitreel check` said |
|---|---|---|
| 0 | loss about 6.6 throughout, learning rate 0.0 in every row | the learning rate is zero in every logged row; the trainable weights are the same at step 0 and step 80, every LoRA B matrix still zero |
| 1000 | gradient norm NaN from step 4, then a loss of exactly 0.0 in 38 of 40 rows | the gradient norm is not a number in 39 of 40 rows and all 120 trainable tensors are not numbers at step 80 |

The second run found a fault in the rules as first written: weights that had become NaN were reported as unchanged,
because NaN compares as not greater than zero. That is fixed and the run is now a test. Both launches ended
`done`, since the job on the machine exited 0: the launch's state says the job ran, and the findings say what it
produced. On the second, the probe after training failed on the NaN model and the launch said so (`probed: false`).

Exporting the first run's adapter then showed the reload check on a real folder: `circuitreel checkpoint
--no-merge` wrote it, loaded it again, and exited 1 with "this adapter gives exactly its base model's next-token
logits on all 14 texts". A healthy earlier run's merged model and adapter both loaded as the run's model (logits
within 0.0001). An export job started with `start_export` runs the same check, so it ends failed when the folder
written is not the run's model.

## This machine as a place to train

**New run** offers "this machine (nothing rented)" beside the providers, `reel doctor` reports it as `here`, and
`reel first-run --cloud here` proves it. It is `start_training` with the `lora` template and `--probe-after`:
the run is recorded under reel's state, and circuitreel's probe runs here when training ends. It uses a CUDA or
Apple GPU if torch finds one, else the CPU, which is fine for a model of a few hundred million parameters.

Run for real on 28 November 2026 on a machine with no GPU: `reel first-run --cloud here` took 2 minutes
15 seconds (28 seconds of training), the taught task went from 0.00 to 1.00, and the same run driven through
the page in Chromium (`scripts/real_launches/page_here.py`) ended with the notice and the curve on screen. Not
run: an Apple GPU, or a local CUDA GPU.

## After a run: what it says, taking it away, and comparing two

All three are after training and run on this machine; replies and export need the snapshots here. What can be
seen while a run trains is in [docs/watching-a-run.md](../../docs/watching-a-run.md).

**What it says, before and after.** `start_replies` (and the run view) asks the model the same prompts at the
first and the last recorded step and shows the replies side by side: free greedy generation, where the probe's
numbers are teacher-forced. The prompts default to the run's own probe prompts; your own can be typed, asked as
written or as a chat turn. It is circuitreel's `replies` command run as a job, on this machine.

**Take it away.** `start_export` writes the last recorded step as the adapter alone (`merge=false`), as the
merged model, or also as one GGUF file (`gguf="q8_0"` or `"f16"`) for llama.cpp, Ollama and LM Studio. The GGUF
file is written by llama.cpp's own `convert_hf_to_gguf.py`, which reel does not ship: it must be on this machine
(`LLAMA_CPP_DIR`), with the packages it needs. A 4-bit file is made from the f16 one with llama.cpp's
`llama-quantize`; reel does not do that step.

**Compare two runs.** `compare_runs` (and "Compare with…" in the run view) sets two runs side by side from what
was recorded: the settings that differ, both loss curves, both probe curves and where each group ended. The
accuracy difference is computed only when both were probed on the same prompts, and the notes say what one run
of each cannot show.

Run for real on 28 November 2026 through the page in Chromium (`scripts/real_launches/page_result.py`), on two
local runs of the sample that differed only in learning rate (2e-4 and 2e-6): the comparison named that one
setting, 25 the same, and the taught task at 1.00 against 0.00. Replies at step 0 rambled and at step 60 said
" positive" or " negative", including for a typed review that is in neither file. The adapter export and an
8-bit GGUF export (145 MB, read back with llama.cpp's `gguf` reader: 272 tensors, the chat template present)
were written, with no error in the browser's console. Not done: the GGUF file was not loaded in llama.cpp or
Ollama, and nothing here was run on a model larger than 135M. The converter failed until `sentencepiece` was
installed; the error now names the missing package.

## Being told

The page shows a strip, and counts in its title, when a run finishes, stops without finishing, goes quiet, has
a check find a problem, has a job fail, or has its rental ended. `reel app` also sends each as a desktop
notification (rentguard's helper: `notify-send`, or `osascript` on a Mac) and, if `REEL_NOTIFY` is set, runs
that command with the notice as JSON on stdin. Opening the app replays nothing. The strip was seen in Chromium;
a desktop notification has been sent only in tests, with the command stood in for.

## Setting up, and when something goes wrong

`reel doctor` (and the `check_setup` tool) says for each provider whether a launch could work and, for each
problem, the one thing to do. `reel first-run --cloud NAME` then proves the setup with one small real fine-tune:
on Modal, 28 November 2026, it took about two minutes and $0.04, and ended with the machine confirmed gone.
`./install.sh` at the repository's root installs all of it; it has been run on Linux, with and without
`--providers`, and not yet on a Mac. [docs/first-run.md](../../docs/first-run.md) is the walk-through.

When a launch does not end well, the machine half of `run_status` carries `advice`: what to do next, read from
how the run ended and from what the job printed (a data file that was not uploaded, a GPU out of memory, a gated
model, no capacity, a teardown that is not confirmed). Where nothing it knows matches, it says where the log is
and guesses nothing. Modal GPUs with a known list price (A10, L40S, A100, H100 and a few more, as read on 27
November 2026) no longer need `usd_per_hour`; the plan says where the price came from.

## Your own data

`launch` takes `files`: paths on this machine to the data and anything else the script reads. They are uploaded
beside the script, so its arguments name them without a path. The `lora` template reads JSON lines in either of
two shapes: `{"prompt", "answer"}` pairs used as written, or `{"messages": [...]}` conversations ending with an
assistant turn, laid out with the model's own chat template. The loss grades the answer and the token that ends
it.

Run for real on 28 November 2026: the template on Modal with a data file and a probe file given as `files`, 108
conversations, SmolLM2-135M-Instruct. It trained, was probed on the machine, and came back in 2.1 minutes for
about $0.04. Every input check could be applied and none fired. Before this the template gave the record no
tokenizer, and three checks reported "not checked" on every run.

## Probing where it trains, and following on a second GPU

[docs/watching-a-run.md](../../docs/watching-a-run.md) is the short statement of what is live, which machine does
the probing, and what a snapshot weighs. This section is the record of the runs behind it.

2026-11-27, late. Three settings of `launch` decide where the probing happens and what comes back:

* **`probe="after"`, the default.** When training ends, circuitreel's probe runs on the training machine, where
  the snapshots are and the GPU is now free, before the machine is given back. Nothing is moved but the record.
* **`follow_gpu`.** A second rented GPU follows the run while it trains: it pulls each snapshot from the trainer
  as it is written and probes it. On Modal the two share a volume; on Hyperbolic the second machine pulls
  straight from the first, with a key made for that launch. Its price is added to the plan's.
* **`weights`.** Which snapshots come back to this machine: `"auto"` brings all of them while the run's stay
  under 2 GB, and otherwise the first and the last.

The default, on each provider, with the usual 2,000-step SmolLM2-135M fine-tune and with the 7B one:

| Launch | Probed on the training machine | Snapshots home | Minutes | About |
|---|---|---|---|---|
| Modal A10 | yes, all 11 steps | 11 | 4.2 | $0.08 |
| Hyperbolic H100 | yes, all 11 steps | 11 | 4.2 | $0.24 |
| Lambda A10 | yes, all 11 steps | 11 | 8.6 | $0.19 |
| Modal L40S, Qwen2.5-7B-Instruct, 300 steps | yes, all 7 steps | 7 | 3.0 | $0.10 |

With a second GPU following. "Seen here" is the time from this machine learning of a snapshot to its probe result
arriving, at the 20-second grain this machine copies with:

| Launch | Follower | Probed while still training | Seen here after the snapshot | Minutes | About |
|---|---|---|---|---|---|
| Modal A10, SmolLM2-135M, 6,000 steps | Modal A10 | 10 of 11 | 0 to 24 s | 9.1 | $0.33 |
| Hyperbolic H100, SmolLM2-135M, 8,000 steps | a second H100 machine | 11 of 11 | 0 to 22 s once it was up (85 s for step 0) | 10.7 | $1.23 |
| Modal L40S, Qwen2.5-7B-Instruct, 1,500 steps | Modal A10 | 9 of 11 | about 24 s once it had loaded the model (93 s for step 0) | 5.8 | $0.30 |

Every one was torn down and checked with the provider, both machines on Hyperbolic. The first follower run on
Modal failed for real: the follower copied the spool's files but not its `adapter/` folder, so the probe could
not load the adapter. Training finished regardless and the record said `probed: false`. These runs came to about
$2.80 at list prices.

## A budget across launches

Each launch has its own `budget_usd`, and nothing stopped an agent from launching again. A server started with
`REEL_SESSION_BUDGET_USD` refuses a launch once its launches together would pass that amount: a launch that has
ended counts for what it is estimated to have cost, one still going for the most its plan allows. It is the
owner's, like `REEL_ALLOW_SPEND`, and no tool can raise it. Tested with stand-ins only; no real launch has been
refused by it yet.

## What the model says while it trains, and a guard loop that ends itself

2026-11-28. **Replies with every probe.** circuitreel's answers probe now asks four of the run's own probe
prompts at every snapshot it visits and writes `replies.json` as it goes. So `replies` and the run view show
what the model says wherever the probe ran: after training with the default, and during training with a
follower. Run for real: SmolLM2-135M, 6,000 steps on a Modal A10 with a second A10 following. The replies file
on this machine grew from step 0 to step 5,400 while training was still running (ten of eleven snapshots),
step 0 rambled and step 600 onward answered " positive"; generation took 0.27 s a snapshot. The app was stopped
and Modal listed no container or volume afterwards. About $0.38.

**The Lambda guard loop.** `launch` starts `rentguard attach --every 20` to find the cluster's machine and
watch it, in a process that outlives the launch job on purpose. When the launch job was killed nothing stopped
that loop, and it asked Lambda for the same name every 20 seconds for ever. rentguard's loop now takes
`--until-gone` (stop once a rental it saw is off the account, after two empty listings in a row) and
`--give-up-after MINUTES` (stop if none ever appeared), and reel passes both. Run for real on a Lambda A10: the
launch job and its wrapper were killed with SIGKILL once training had begun, the loop was still alive,
`terminate` ended the cluster, and the loop exited by itself 40 seconds later, saying why. No cluster and no
rentguard process were left. About $0.13. If the attach command exits without watching anything (an older
rentguard that does not know the flags, say), the launch record now says so instead of "attaching".

## Passing a tracker's variables, and `terminate`, on Lambda

2026-11-28, Lambda A10 through SkyPilot 0.14.3, the `lora` template on SmolLM2-135M. Costs are list price ($1.29
an hour) times elapsed time. After each one the Lambda API listed no instance. The driver is
`scripts/real_launches/tracker_env.py`.

| Launch | What happened | Minutes | About |
|---|---|---|---|
| `--report-to trackio`, `pass_env=["TRACKIO_PROJECT"]` | the first run of the 108-package lock: trained on `cuda`, probed there, torn down. Trackio logged on the machine and `watch` sent the record into its run, which came back named in the run's record. **It did not show whether the variable arrived**: the Trainer's Trackio reporting does not read `TRACKIO_PROJECT` | 6.1 | $0.13 |
| `--report-to mlflow`, `pass_env` with an MLflow address made up for the launch (a folder on the machine) | the address came back in the run's record as the one the run logged to, so the variable arrived. It was in neither the plan nor the task file here. The record went into the same MLflow run as the loss | 6.2 | $0.13 |
| `terminate` called when training began | instance gone; the launch job ended 29 s later. **Its record said "rentguard ended the rental"**, where rentguard had only seen it end | 6.7 | $0.14 |

What these changed in the code: a tracker run that lives on the training machine's own disk is now said to be out
of reach in words, where the launch record had carried a tracker library's error; a tracker reference never keeps
the login part of an address; and the wording of an ending that rentguard only noticed. The last of the three has
not been run again on Lambda.

## Install and run

Python 3.11 or later. From the repository's root:

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu      # or your usual torch
uv pip install -e packages/circuitreel -e packages/rentguard -e 'packages/reel[test]'
uv pip install transformers peft accelerate safetensors                    # for the lora template and for probing

reel mcp                       # the MCP server, on stdio
reel serve                     # the page, at http://127.0.0.1:8377/
reel register runs/x           # add a run directory from the shell
```

For Claude Code: `claude mcp add reel -- /path/to/reel/.venv/bin/reel mcp`.

Renting needs SkyPilot's `sky` on the PATH (or `REEL_SKY`), and rents only when the server's environment has
`REEL_ALLOW_SPEND=1` **and** the call passes `confirm_spend=true` with a `budget_usd`. Without both, `launch`
returns the plan and the most it could cost.

State is one SQLite file under `~/.local/state/reel/` (`REEL_STATE` moves it). The run directories stay the
record; everything in the index except the jobs table can be rebuilt from them.

## How it behaves

- **Every reply** has a `schema` name and `as_of`; fields are only added; `null` means not recorded. No reply holds
  rows of the training data.
- **Jobs start exactly once.** A start call needs a `request_id` you choose; the job row is written before any
  process starts, so repeating the call returns the first job. A job runs in its own session under
  `reel.jobwrap`, holds a lock in the run directory, and is finished only by its exit file. After a restart jobs
  are resolved, never started again.
- **Events** are one ordered stream; the caller keeps the cursor (`next_seq`). A run that crashed says `aborted`
  when its process could say so and otherwise shows as `run_stalled`.
- **`probe`** in `run_status` is always the last probe that finished; **`probe_in_progress`** is one still running
  or stopped partway.

## A launch that tells the truth about its state

2026-11-28. A study run through `launch` (four H100s on Hyperbolic, a measurement and not a training run:
`packages/circuitreel/scripts/em_heads_check`) showed three places where a launch's record said something other
than what had happened. All three are changed, with tests in `tests/test_hyperbolic.py`.

- **A script that keeps no circuitreel record is judged by its exit code.** A measurement or an evaluation writes
  its own files to `$REEL_RUN_DIR` and no record. Before, four such launches that exited 0 with their files
  delivered were each reported as a failed job (exit 1). Now exit 0 is state `done`, and the launch's `note` says
  that nothing was recorded, so `done` is not read as "a training run was checked". A run that does keep a record
  is judged by the record, as before. A launch that expects a record (a template, or any launch that asks for a
  probe, which is the default) is not finished without one: exit 0 with no record is then `stopped`, with a note
  to launch with `probe="none"` if the script is not a training run. The same rule is in the Modal and SkyPilot launch jobs; only Hyperbolic's
  has been run for real with it.
- **A rental the provider has not started says so, and stops waiting.** Hyperbolic left two rentals "Pending" for
  twenty minutes; the launches showed `launching`, gave no reason and would have waited out their whole time
  limit. Now `launch.json` carries `provider_status` and `waiting_for_machine_s` while it waits, the job's log
  says what the provider says each time it changes, and after `start_minutes` (15 unless the plan says otherwise)
  the rental is ended with "the provider did not start the machine within 15 minutes (it says the rental is
  Pending)". `estimated_usd` still counts from the request to rent, the safe side for the budget; `waited_usd` is
  how much of it was the wait. Whether Hyperbolic bills a pending rental is not known here.
- **`terminate` also stops the launch job, on Hyperbolic.** Before, it ended the rental and left the launch job
  waiting for a machine that was gone, its record still `launching` and its estimate still counting. Now it
  cancels a launch job that is still running for that machine. The record says `stopped`, ending `cancelled`, as
  soon as the job hears of it, and the estimate stops at the moment the rental was known to be over; the job's
  last copy and log fetch from a machine that is gone can take minutes more before `teardown` is written. On
  SkyPilot and Modal `terminate` is as it was and leaves the launch job alone: there both would tear the machine
  down at once, and that has not been tried. A launch also notices by
  itself when its rental is ended from outside (the console, rentguard at its limit): while waiting for the
  machine, and while the job runs once the machine stops answering.

Seen for real on Hyperbolic after the change (two H100 launches, about $0.23): a script that wrote one file and
exited 0 ended as `done` with the note and its file here; a launch terminated 20 s into its job had its record
closed and its job `cancelled` 47 s later (the launch job first waits out its last copy from a machine that no
longer answers); the provider's "Pending", then "Running" 54 and 66 s after renting, were in both logs. The
start limit and the ended-from-outside paths have run only against the stand-in API in the tests.

Sorbet reviewed these three after they were on main (the owner's choice: merge, then fix in follow-ups) and found
no way they lose money or leave a rental running. What changed after the review: the cancel is Hyperbolic only;
`stopped` is written at once; the launch job and the terminate job no longer share a temporary file for
`launch.json`; the estimate stops when the rental is known to be over; a rental the provider is slow to list is
not taken for one ended from outside; and a record is still expected where the launch asked for one. Those
changes have run in the tests only, not on a rented machine. What statuses Hyperbolic reports for a rental that
is over is a guess at its vocabulary (`hyperjob.ENDED`), confirmed only for "Terminated".

## A launch that is not one training run on one machine

2026-11-28, the same study. `launch` was built for a watched training run: one script, one machine, the pinned
environment, a circuitreel record at the end. A measurement spread over four machines needed more, and the first
time it was run with scripts around reel. These are the things that pushed it there, and what `launch` does now.

- **`packages`** are installed on top of the pinned environment: `packages=["datasets", "torch==2.15.0"]`. Before,
  the only way to add one package or move one pin was `setup`, which replaces the whole environment (the tool's
  description said "beyond the pinned environment"; it never was). Names with an optional version only, checked
  before anything is rented. Not on Modal, whose image is built from the lock alone, and not on Slurm, whose
  environment is shared by every launch.
- **`$REEL_RUN_DIR` in `args`** becomes the folder on the machine that is copied back here. Every other character
  of an argument is still passed as written. Whatever the script writes there arrives while it runs.
- **`shards`** (2 to 16) runs the same script on that many machines at once. Each is a launch of its own
  (`REQUEST-0ofN` ...) with its own folder, limits and guard, told which it is by `REEL_SHARD` and `REEL_SHARDS` in
  its environment and `{shard}` and `{shards}` in `args`. `budget_usd` is for all of them and is split evenly.
- **`launch_group`** (a tool, and `reel group REQUEST`) says how those machines are doing together: each one's
  job, state, ending and folder, what they have spent, which are still running, `all_done`, and **`comparable`**:
  whether every machine printed the same GPU, driver, Python, libraries and added packages. Results from machines
  that differ can differ for that reason alone (`packages/circuitreel/docs/cross-process-repro.md`), so false is
  a reason not to pool them without saying so. It does not merge the folders.
- **What the script prints is here while it runs**, in `remote-job.log` in the launch folder, refreshed with every
  copy. Before, it was fetched once, when the machine was torn down. The machine's own account of itself is in
  `launch.json` as `machine`. Hyperbolic only; on Modal and SkyPilot the job's log is as it was.
- **`reel launch`, `reel job`, `reel group` and `reel terminate`** are the same tools as commands, for an agent or a
  person with a shell and no MCP client. `reel launch` prints the plan and rents only with `--confirm-spend`, and
  only when the owner has set `REEL_ALLOW_SPEND=1`, like the tool.
- The folder that comes back exists on the machine before the job starts, so a launch's log no longer opens with
  copy errors.

Not changed: a file the script deletes on the machine stays in the copy here. Removing it would mean letting the
copy delete files in a folder that also holds the launch's own records, and a wrong pattern there loses data.
`launch` still runs one command; a script that needs steps runs them itself.

Sorbet reviewed these after they were on main and found the two places where a caller's text reaches a shell line
(`_shell_arg`, the package names) safe against twelve and nine hostile inputs run through a real `bash`. Changed
after that review: `shards` is refused on Modal, where a machine is not told which shard it is (`$REEL_RUN_DIR` in args was refused
there too until 28 November 2026; the run's folder is a fixed place on Modal, so it is now written into the args); machines that did start are found by `launch_group` when a later one could not be started (`not_started`
names the rest, and the error names the ones running); `packages` with a `setup` of your own is refused, since
there is then no pinned environment to add to; the libraries are printed again after the packages are installed,
so the machine's record shows a pin that was moved; and only the whole name `$REEL_RUN_DIR` is expanded. These
have run in the tests only.

Seen for real after the change (two Hyperbolic H100s through `reel launch ... --shards 2 --package datasets`, 155 s,
about $0.30): both machines reported `datasets==5.2.0` beside the pinned libraries, each wrote its file to the
folder named in its args, the first step's output was readable here 40 s before the script ended, and
`launch_group` said `all_done` and `comparable`. The shards, packages and group paths have not been run on Lambda,
Modal or Slurm.

### Machines that never started: `relaunch`

2026-11-28. In the study run through reel alone, the provider took four rentals and started one; the other three
sat "Pending" until reel's start limit ended them. There was no way to rent only those again: repeating the launch
returns the same jobs, and launching the missing work by hand made it three launches that `reel group` and
`reel conditions` could not read together, each recording whatever commit the repository was at by then.

`relaunch` (a tool, and `reel relaunch REQUEST [--confirm-spend]`) rents again each machine of a launch whose job
is over and whose machine never answered. Machines that answered (whatever came of them: a failed setup or check
is not repaired by renting again) or are still running are left alone.

- **The same code.** A relaunched machine is sent the copy of the script's folder the first launch made, with the
  commit, branch and launch name the first launch recorded, so the conditions check sees one launch run alike. If
  a launch has no copy (one made before every launch kept one), it is launched again only when the folder is at the
  recorded commit with nothing uncommitted; otherwise it is refused, and says why.
- **The same group.** The new machine takes its slot: `reel group REQUEST` and `reel conditions REQUEST` read the
  launch as before, with `attempt` and the `earlier` attempts on each row. The new request id is
  `REQUEST-again1` (for a shard, `REQUEST-0ofN-again1`).
- **Today's price, the first launch's budget.** The price is asked again and held against each machine's share of
  the budget; if a machine would now be over it, the relaunch is refused and says the price. Like `launch`, nothing is rented without
  `confirm_spend` and `REEL_ALLOW_SPEND=1`; without them it says what it would rent.
- A rental that ended before its machine answered is recorded as `estimated_usd` 0, with `waited_usd` (what the
  wait would have come to) and a `cost_note`. Hyperbolic was seen not to charge for it: over that study its balance
  moved by $3.23, against an estimate of $3.22 for the machines that ran plus $3.52 for the waits.

Every launch of a script now copies the script's folder when it is asked for, extra files or not. Before, a script
with no extra files was uploaded later, from where it sat, by the launch job: an edit in between went to the
machine under the commit recorded before it. And the copy was made of hard links, which are the same file: an edit
made in place changed the "copy". Files under 64 MB are now copied; larger ones are still linked, so data is not
stored twice, and an in-place change to one of those does reach the copy.

Hyperbolic only, and not for a launch with a following machine. Run in the tests against a stand-in provider.
Asked without `--confirm-spend` about that study's real launch, it named the three machines that never started
and left alone the one that ran. No rental has been made with it yet.

## Before an experiment spends money

2026-11-28. The same study's design went wrong in ways a tool could have caught. The model-side checks are
circuitreel's ([its page](../circuitreel/docs/experiment-checks.md)): what a model or adapter is, what a
low-precision merge loses, and whether an experiment's conditions were run alike. reel adds two things on top.

- **`inspect_model`** (a tool, and `reel inspect MODEL`) is circuitreel's `inspect` from the server: the adapter's
  real rank and modules, whether heads share keys and values, and what `generate()` applies even with
  `do_sample=False`, read from the config files in seconds. Nothing is rented.
- **`check_args`** on `launch`: arguments that make your script check itself. The check runs on the machine before
  the script's real work; if it fails, the real work is not started and the launch ends with "the script's own
  check failed on the machine before its real work was started", `check: failed` in its record. **`check_here`**
  also runs the check on this machine before anything is rented and refuses the launch if it fails, once for all
  the machines of a launch with `shards`. In the study the first rental was spent on a check that a run on a small
  model would have failed without a rental. Not on Modal; not with a template, whose check is `preflight`.

Run in the tests only (`tests/test_hyperbolic.py`): a check failing on the stand-in machine, a check passing and the
real work following, a check failing here with nothing rented.

## Where a result came from, and reading what the model said

2026-11-28. Two record-keeping gaps from the same study.

- **`launch` tells the script which code and which launch it is.** The machine gets a copy of the script's folder
  with no repository in it. `launch` exports `CIRCUITREEL_CODE_COMMIT`, `CIRCUITREEL_CODE_BRANCH`,
  `CIRCUITREEL_CODE_DIRTY_FILES` (the script's folder as it is here when the launch is made) and
  `CIRCUITREEL_LAUNCH` (the request_id), and the plan has them as `code`. circuitreel's condition records keep them,
  so a result names the commit and the launch that produced it. Not on Modal, where the script's environment is
  Modal's own; not for a template, whose code is circuitreel's.
- **`conditions`** (a tool, and `reel conditions REQUEST_OR_FOLDER`) is circuitreel's check of an experiment's
  conditions over the folders of a launch, all the machines of a launch with `shards` together: were they decoded
  alike, on the same kind of machine, from one commit. With `tracker` it sends every answer to W&B, MLflow or
  Trackio as one run, a table to read and filter by condition; a tracker that cannot be reached is reported, not
  raised. The script has to write its conditions with `circuitreel.conditions.record` into `$REEL_RUN_DIR`.

Run in the tests (`tests/test_hyperbolic.py`): a launch on two stand-in machines whose scripts record a condition
each, checked together (one commit, two launches named) and sent to a local MLflow database.

## Tests

```bash
cd packages/reel && pytest -q tests        # 119 tests; the 4 tracker tests need mlflow
```

They run against run directories circuitreel really wrote (`tests/fixtures/README.md`), a real rentguard watch
directory with its address replaced, small real processes through the real job wrapper, an in-process MCP
client and the HTTP API. No test loads a model, and none rents anything.

## Layout

```
packages/reel/src/reel/, shown here without that prefix:

src/reel/runs.py         registering and reading runs
src/reel/events.py       the event stream
src/reel/jobs.py         jobs; jobwrap.py is the wrapper each one runs under
src/reel/analyse.py      probe, follow, export, verdicts
src/reel/train.py        training as a job (the lora template itself is circuitreel/templates/lora.py)
src/reel/environment.py  the pinned environment every rented run trains in; environment.lock is the list
src/reel/orchestrate.py  offers, launch, terminate; launchjob.py drives one SkyPilot rental, hyperjob.py one
                         Hyperbolic rental and modaljob.py one Modal run; mirror.py copies a run back
src/reel/machine.py      rentguard's view and reel's launch record
src/reel/track.py        the machine half joined to circuitreel's record, for the team's experiment tracker
src/reel/server.py       the MCP layer
src/reel/web.py          the HTTP API; app.html is the page
src/reel/shapes.py       what everything returns
```
