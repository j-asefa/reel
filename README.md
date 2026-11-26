# reel

Working name. One server for training and fine-tuning runs: **orchestrate, train, observe, analyse.** Agents
use it through MCP; people use a page served from the same process. It is built on
[circuitreel](https://github.com/j-asefa/circuitreel) (what happened inside the run) and rentguard (what
happened to the rented machine). The design is circuitreel's `docs/mcp-design.md`.

This is a first working version of all four parts. What has and has not been run is stated under each.

## The four parts

| Part | Tools | What it has been run on |
|---|---|---|
| **Train** | `start_training` (your script, or the `lora` template) | A real LoRA fine-tune of SmolLM2-135M and of a tiny GPT-2 on a CPU, started through the MCP server |
| **Observe** | `register_run`, `list_runs`, `run_status`, `findings`, `series`, `wait_for_event`, `start_following` | The same runs: events arrived while training ran, and a follow job on the same machine produced probe results at each snapshot |
| **Analyse** | `start_probe`, `verdicts`, `start_export`, `job_status`, `cancel_job` | Answers probe and export on SmolLM2-135M; a full probe and verdicts on the tiny GPT-2 |
| **Orchestrate** | `list_offers`, `launch`, `terminate` | Real launches on Lambda, Hyperbolic and Modal (below). `terminate` only against stand-ins |

The same functions are behind the page (`reel serve`), which shows the runs, loss, what the run learned and
kept, the input checks, the probe, the machine and the event feed, and can start a probe or a follow.

## What is not built, or not shown

- **Renting has been run on three providers, with one small model.** See "Real launches" below. The time
  limit and the budget limit have never fired on a real machine; every real teardown so far was because the run
  finished or the job on the machine died.
- **The default setup on the rented machine is a guess that worked once.** It tries torch builds until one sees
  the GPU. It has run on Lambda's image with an A10 and nowhere else.
- **Files your script needs must be in its folder.** The script's folder is uploaded as the working directory;
  the `lora` template's `--data` file is not uploaded for you.
- **rentguard is the second guard on Lambda and Hyperbolic, and there is none on Modal.** `launch` starts
  rentguard's watch in processes of its own, which keep going if the launch job is killed: by attaching to the
  cluster's machine on Lambda (under the limits in rentguard's configuration), and with the plan's own budget and
  time limit on Hyperbolic. A Hyperbolic machine never shuts itself down, so there rentguard matters most. On
  Modal the platform's function timeout ends the run at `max_hours`.
- **`start_following` only with `where="local"`.** The training process scoring its own probes (`"trainer"`) and a
  second rented GPU (`"second_gpu"`) are refused as not available yet.
- **Following on the machine that trains is slow.** On an 8-core CPU, a 120-step fine-tune took about 19 minutes
  with a follow job beside it, against about a minute alone. That is why it is refused unless the caller says the
  probe has its own GPU.
- **A full probe can be far too slow.** On the same CPU a full probe of SmolLM2-135M (270 heads) had not finished
  its first snapshot after 18 minutes and was cancelled. The design's refusal above a head count is not built.
- **No desktop app.** The page is the app for now; it needs a browser. Nothing here has run on a Mac.
- **No sign-in.** The page and its API listen on this machine only by default; anyone who can reach the port can
  start a probe or a training job.
- **Runs never recorded with `circuitreel.watch` are refused.**

## Providers

| Provider | How | Status |
|---|---|---|
| Lambda | SkyPilot, with rentguard attached by `launch` | Run for real (below) |
| Hyperbolic | `cloud="hyperbolic"`: reel's own driver over Hyperbolic's API, with rentguard started with the plan's budget and time limit. Needs the key in `~/.hyperbolic/api_key` and an SSH key saved on the account (`REEL_HYPERBOLIC_KEY`, default `~/.ssh/hyperbolic_ed25519`) | Run for real (below) |
| Modal | `cloud="modal"`: reel's own driver, since SkyPilot does not cover Modal. Needs a Modal token and `usd_per_hour` | Run for real (below) |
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

## Install and run

Python 3.11 or later. circuitreel is not on PyPI; install it from its repository.

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu      # or your usual torch
uv pip install "circuitreel @ git+https://github.com/j-asefa/circuitreel"
uv pip install transformers peft accelerate safetensors                    # for the lora template and for probing
uv pip install -e '.[test]'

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

## Tests

```bash
pytest -q tests        # 39 tests
```

They run against run directories circuitreel really wrote (`tests/fixtures/README.md`), a real rentguard watch
directory with its address replaced, small real processes through the real job wrapper, an in-process MCP
client and the HTTP API. No test loads a model, and none rents anything.

## Layout

```
src/reel/runs.py         registering and reading runs
src/reel/events.py       the event stream
src/reel/jobs.py         jobs; jobwrap.py is the wrapper each one runs under
src/reel/analyse.py      probe, follow, export, verdicts
src/reel/train.py        training as a job; templates/lora.py
src/reel/orchestrate.py  offers, launch, terminate; launchjob.py drives one SkyPilot rental, hyperjob.py one
                         Hyperbolic rental and modaljob.py one Modal run; mirror.py copies a run back
src/reel/machine.py      rentguard's view and reel's launch record
src/reel/server.py       the MCP layer
src/reel/web.py          the HTTP API; app.html is the page
src/reel/shapes.py       what everything returns
```
