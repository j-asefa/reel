# rentguard

Watch a rented GPU machine, keep the evidence, stop the bill.

**Scope.** rentguard is one of three packages in this repository
([how they divide](../../docs/architecture.md)). It is the guard: it watches a machine that is already rented,
holds the limits on time and spend, and ends the rental. It does not rent or launch anything; reel does that and
hands each machine to rentguard. It installs and runs alone, and knows nothing about models or training runs.

A rented machine can stop answering while the provider's API still says it is
running and the meter keeps going. rentguard runs beside your job and:

- **probes the SSH greeting**, not just the port. A provider's port forwarder can
  accept a connection while the VM behind it is dead;
- **streams the kernel log, GPU readings and your job's own log files**
  (`--follow`) to your own disk as they are produced, so they survive the
  machine dying;
- **requests termination** through the provider's API once it has been
  unreachable for a set time, then waits for a terminal provider state;
- **writes an incident file** (`incident.md`, `incident.json`): what was seen and
  when, what the provider's API claimed meanwhile, the last log lines, and the
  money billed while unreachable. It is written to be sent to support as it is;
- **requests termination at an estimated dollar budget** (`--budget 10`) and can **end a rental whose GPUs
  have gone idle** (`--idle-minutes 15`);
- **alerts on individual idle GPUs**, even while other GPUs are busy, and shows
  a live local fleet view with `rentguard status DIR... --follow`;
- **collects completed job artifacts before shutdown** with `rentguard finish`:
  requires completion markers, verifies copied files and then ends that rental;
- **summarises every run** in one line and in `summary.md` / `summary.json`:
  billed time and money split into boot, unreachable and GPUs-idle.

      rentguard: lambda i-1 gpu_2x_a6000 ran 60 min, about $2.40; boot 3 min ($0.12);
      unreachable 2 min ($0.08); GPUs idle 8 min ($0.32); no faults in the kernel log; ended: rental_ended

`summary.md` also carries a short "What happened" list for whoever, or whichever
agent, has to work out why a run stopped: dated observations, each with the
file and line it was read from. For example:

    - 2026-11-22T15:24:02Z GPU 1 memory peaked at 47.2 GB of 48.0 GB (98%); the card was full [gpu.log:2487]
    - 2026-11-22T15:24:03Z job log: GPU out of memory in the job (1 line(s)), first: torch.OutOfMemoryError: ... [job.log:412]

`rentguard report DIR` rebuilds it at any time, including while the watch is
still running.

It attaches to a machine you rented any way you like. It needs no agent on the
machine and no server, and it keeps working when the machine is dead.

## Use

    pip install -e .
    rentguard watch --provider lambda --rental <instance id> --key ~/.ssh/lambda_ed25519 --max-minutes 75   # --key must be an existing file
    rentguard watch --provider hyperbolic --rental <rentalId> --key ~/.ssh/id_ed25519

Start it right after renting; it waits for the machine to boot. Run it detached
from your session (`setsid nohup ... &`) so that it outlives the terminal or
agent that started the job.

| Provider | Token | Notes |
| --- | --- | --- |
| `lambda` | `LAMBDA_API_KEY`, or `~/.config/rentguard/lambda.env` | Logs in as `ubuntu`. The API reports no start time, so money is counted from when the watch began. |
| `hyperbolic` | `HYPERBOLIC_API_TOKEN` / `HYPERBOLIC_API_KEY`, `$HYPERBOLIC_ENV`, `~/.config/rentguard/hyperbolic.env`, or `~/.hyperbolic/api_key` | v2 on-demand API. Default terminates by rental ID after syncing (no autodown on Hyperbolic); use `--no-terminate` only for interactive outage-refund tickets. |

`--env-file` names another token file (one `NAME=value` line, or a bare token for Hyperbolic).

| Option | Meaning |
| --- | --- |
| `--grace 150` | seconds without an SSH greeting before terminating |
| `--boot-grace 1800` | the same limit before the machine has answered for the first time. Boots of over 10 minutes have been seen on Lambda |
| `--active-boot-grace SECONDS` | terminate sooner if the provider reports active/running with an endpoint yet SSH never greets |
| `--interval 20` | seconds between probes |
| `--max-minutes N` | request termination after this long from the original watch start, including provisioning and restarts |
| `--budget USD` | request termination before estimated spend reaches this amount (one probe early); not a guaranteed invoice cap |
| `--rate USD_PER_HOUR` | hourly price, when the provider reports none |
| `--idle-minutes N` | terminate when every GPU has been at or below `--idle-util` (default 5%) for N minutes. Requires a known provider GPU count and fresh readings from every GPU. Off by default: a job doing CPU work or downloading looks idle |
| `--idle-alert-minutes N` | warn after an individual GPU is idle for N minutes (default 5; 0 disables). Alerts never request termination |
| `--hang-minutes N` | terminate (exit 8) when neither `--follow` nor `--progress-path` changes for N minutes after first SSH greeting (independent of GPU utilisation) |
| `--progress-path REMOTE_PATH` | remote file or directory polled for file-count/bytes/mtime and log-line progress under `--hang-minutes` |
| `--sync-source REMOTE_DIR` | remote directory to rsync to `--sync-out` before terminating on cap, hang or idle (rsync failure/timeout still proceeds to terminate; skipped on `unreachable` and `boot_ssh_unreachable` where SSH is not reachable) |
| `--sync-out LOCAL_DIR` | local directory receiving `--sync-source` before termination |
| `--sync-exclude PATTERN` | rsync `--exclude` pattern for pre-terminate sync (repeatable) |
| `--sync-timeout 300` | timeout in seconds for pre-terminate rsync |
| `--confirm-seconds 120` | how long a watch polls for a terminal provider state after a shutdown request (`finish` defaults to 1500) |
| `--no-terminate` | record and report only |
| `--follow REMOTE_PATH` | record a log file on the machine as `job.log` (repeat for `job2.log`, ...). The file may appear later. A quoted pattern such as `'~/out/logs/*.log'` is re-checked every 5 s for new files, and each line is prefixed with its file |
| `--no-streams` | no kernel or GPU streams (`--follow` still works) |
| `--out DIR` | where the records go (default `./rentguard-<rental>`) |

Exit codes: `0` rental ended normally, `2` unreachable (incident written),
`3` termination could not be confirmed (the rental may still be billing; check the provider's console),
`4` time limit reached, `5` budget reached, `6` GPUs idle, `8` hang (no log or file progress),
`9` boot_ssh_unreachable (SSH never came up after rental became active; incident written),
`130` watch interrupted by Ctrl-C or SIGTERM (rental left alone).
`start` exits `7` when the owner's limits refuse it.
`report --redact DIR` prints a shareable summary with rental ID, host/IP, port, key path and `$HOME` scrubbed (`summary-redacted.md` and `watch-redacted.log` are also written beside `summary.md`).

A provider saying `terminating` acknowledges an in-progress shutdown. When
another actor starts termination, rentguard exits 0 as `rental_ended` without
sending a request or reporting an outage. After its own request, rentguard polls
until `terminated`, `preempted`, a provider termination timestamp, Lambda's
instance-not-found response, or (for Hyperbolic) two consecutive `not_listed`
reads confirm the instance is gone. (Hyperbolic's `not_listed` confirmation path
is covered by unit tests only; live smoke testing observed `"terminated"` directly
from the per-id endpoint.) If the last read at
the end of `--confirm-seconds` still says `terminating`, the report says shutdown
is **in progress**, with the original outcome's exit code (2, 4, 5 or 6).
It does not claim a terminal state or that billing has stopped. If the provider
still reports a running state or cannot be read, the watch exits 3 and marks the
summary **NOT CONFIRMED**. Provider state does not establish the invoice.

Other commands:

- `rentguard probe HOST PORT`: one reachability check.
- `rentguard report DIR`: rebuild the summary (and the incident, after an outage).
- `rentguard stats DIR...`: a table across your finished runs, by provider, machine
  and region: outages, median boot time, usable share of billed time, and the
  effective price per usable GPU-hour.
- `rentguard status DIR... [--follow] [--json]`: current local rental and GPU
  observations, estimated spend, watcher health and last job-log activity. For an
  ended watch whose last state was not terminal (Lambda's `terminating`) it asks the
  provider once, read-only, and saves the answer; `--no-refresh` skips that.
- `rentguard finish`: copy and verify completed jobs' artifacts before requesting
  termination of one rental (see below).

## Use with agents

Agents lose background processes when their turn ends, forget steps, and spend
someone else's money. These commands cover that; `rentguard skill --install`
teaches an agent to use them (default `~/.claude/skills/rentguard/SKILL.md`).

    rentguard start --provider lambda --rental <id> --key ~/.ssh/lambda_ed25519 --follow '~/out/*.log'
    rentguard attach --provider lambda --key ~/.ssh/sky-key --every 60 --detach
    rentguard status

- **`start`** checks the owner's limits, launches `rentguard watch` detached and
  returns one JSON line once the watcher is live. The watcher runs as a transient
  `systemd --user` unit when a user manager is reachable (restarted after a crash,
  not after a normal outcome; needs lingering to survive logout), otherwise in a
  new session. `--supervisor` chooses. A token in the environment forces a session,
  since a unit does not inherit it; use `--env-file` for systemd. Watches live in
  `$RENTGUARD_HOME/watches/<provider>-<rental>` (default `~/.local/state/rentguard`),
  which `status` reads when given no directories. `--no-terminate` is allowed and
  reported as `"protection": "record_only"`.
- **Limits** come from `~/.config/rentguard/config.json` (or `$RENTGUARD_CONFIG`):

      {"limits": {"default_budget_usd": 10, "default_max_minutes": 120,
                  "max_budget_usd": 25, "max_minutes": 480,
                  "total_budget_usd": 60, "max_rentals": 4},
       "notify": ["desktop"], "sky": {"idle_minutes": 10}}

  `start` refuses (exit `7`) without a budget and a time limit, above a per-rental
  ceiling, past `max_rentals`, or when the running watches' budgets plus this one
  exceed `total_budget_usd`. The total is committed budget, not measured spend.
  Plain `watch` does not read this file.
- **`--notify CMD`** runs a shell command with one JSON event on stdin and
  `RENTGUARD_EVENT`, `RENTGUARD_DIR`, `RENTGUARD_EVENT_ID` in the environment, for
  `idle_alert`, `limit_reached`, `unreachable`, `not_confirmed`, `ended`,
  `attach_refused` and `stream_stopped` (a log stream hit its restart limit and stopped for
  good; also shown in `status` and the summary). Each event is one JSON line ending in a newline. rentguard knows no notification service. The agent that starts
  a watch knows its own harness, so it passes a command that reaches it there;
  `notify` in the config (a string or a list) is the owner's own and runs as well.
  `--notify desktop` sends a desktop notification (`notify-send`, or `osascript` on
  macOS). With no command at all, `start`, `attach` and plain `watch` fall back to
  `desktop` when a desktop session exists, and otherwise say that alerts are only
  saved. Each event has a stable id, is sent once to each command, and each result
  is recorded in `events.jsonl`. A slow or failing command never delays
  termination; the final `ended` event is awaited for at most 30 s. Commands are
  visible in the watcher's process arguments: keep secrets in a file the command reads.

  One-line commands people use, all opt-in since they send the event elsewhere:

      --notify desktop
      --notify 'mail -s "rentguard $RENTGUARD_EVENT" me@example.com'
      --notify 'curl -fsS -d @- https://ntfy.sh/$(cat ~/.config/rentguard/ntfy-topic)'
      --notify 'jq -c "{text: .message}" | curl -fsS -H "Content-Type: application/json" -d @- "$(cat ~/.config/rentguard/slack-webhook)"'
- **`attach --every N --until-gone`** is for a loop started for one launch (`--name-prefix`): it stops once
  a rental it saw is no longer on the account, and `--give-up-after MINUTES` stops it if none ever appeared.
  Without them the loop runs until it is stopped.
- **`attach`** lists the account's instances (Lambda only) and starts a watch for
  each active one without a running watcher, using the config defaults. It covers
  SkyPilot clusters and anything rented by hand. `--dry-run` only lists. A rental it
  cannot watch is printed as `UNWATCHED`, notified, and makes the command exit 1.
- **SkyPilot admin policy.** Install rentguard into SkyPilot's Python and set
  `admin_policy: rentguard.sky_policy.RentguardPolicy` in `~/.sky/config.yaml`.
  Every `sky launch` then autodowns after `sky.idle_minutes` idle minutes (default
  10) unless it already autodowns sooner. Launches are refused when every candidate
  SkyPilot has priced costs more than `max_budget_usd` over `max_minutes`, when
  `max_rentals` watches are running, or when the total would be exceeded. A policy
  runs only at launch; a launch SkyPilot has not priced yet passes, and a cluster
  counts toward the limits once it is watched.

## Spot idle GPUs while a job runs

    rentguard watch --provider lambda --rental <id> --key ~/.ssh/lambda_ed25519 --idle-alert-minutes 5 --follow '~/out/*.log' --out watches/job1
    rentguard status watches --follow

`status` accepts watch directories or parent directories, searched recursively.
It refreshes every five seconds (`--interval SECONDS`); `--json` prints a JSON
array, or one array per line with `--follow`. It reads local files only and
does not call providers, send messages, or terminate rentals. Pass directories
for every rental you want to see; this is not provider-account discovery.

Each GPU shows its current utilisation and observed consecutive idle time.
For example, one busy GPU and seven idle GPUs produce seven idle rows and
alerts rather than hiding behind the busy GPU. After the alert threshold,
the watcher prints `IDLE ALERT` and appends a `gpu_idle_alert` event to
`events.jsonl`, once per device per idle episode. The live view marks the
affected rows `ALERT`. Alerts are local output and records, not push notifications.
They work without `--idle-minutes` and with `--no-terminate`, and never stop a watch.
Use `--idle-alert-minutes 0` to disable them. GPU streams are required to observe idle time.

Missing or stale readings show **unknown**, never idle. A stream reconnect or
watch restart requires fresh consecutive observations before alerting again.
The view checks the watcher's process identity and heartbeat to distinguish running from stopped;
old snapshots cannot claim a dead watcher is healthy. Job-log output time is
context only: logs may be quiet during useful work, and output does not prove
progress or completion. CPU work and downloads can legitimately leave GPUs idle.

`report` includes per-GPU observed idle totals and the longest continuous idle
episode, including for older saved GPU logs. Per-GPU cost is an estimate that
divides the rental's hourly rate equally among its GPUs, not a separate bill or
guaranteed saving. The invoice is authoritative.

New watchers atomically write `status.json` alongside the existing checkpoint.
Older watchers have no live snapshot and are labelled as legacy; their saved
logs remain available through `report`. Upgrade and resume a watcher with the
same safety options to enable live status. The alert threshold may be changed
on resume without resetting the budget or deadline. Do not run two watchers on
the same directory. An exited watcher must still be restarted by a supervisor.

## Finish a cluster after its artifacts are safe

    rentguard finish --provider lambda --rental <id> --key ~/.ssh/lambda_ed25519 \
      --source '~/pf_out' --require run1/JOB_DONE --require run2/JOB_DONE \
      --out collected/cluster1

Submit all planned jobs before starting collection. Require one unique marker
for **every** job, including the launch job. A job must write its marker only
after its final output is closed; it must not write more artifacts afterward.
Use a fresh artifact directory for each rental/run. A marker can represent a
failed job too, so its diagnostics are saved before ending the rental. Marker
presence establishes completion under this contract, not successful results.

`finish` connects to the exact provider rental's SSH endpoint, requires every
marker, inventories the entire source tree, copies it with rsync, compares local
file sizes and SHA-256 hashes, checks that the remote inventory stayed unchanged,
and syncs the local files. Only then does it save the verification/dispatch
receipt in `finish.json` and request termination. Artifacts stay in
`--out/artifacts/`. Symlinks and special files are refused. It needs local `ssh`,
`rsync` locally and remotely, and remote Python 3. No provider credential is copied.

Exit `0` means artifacts verified and a terminal provider state confirmed;
`2` means completion markers are still missing (safe to poll); `1` is a collection
or configuration error; `3` means shutdown is not confirmed and billing may
continue. `--copy-seconds` bounds each inventory/transfer (default 900), and
`--confirm-seconds` bounds confirmation (default 1500: Lambda kept instances in
`terminating` for 3.6 to 19 minutes; the termination request itself is sent once, and a
rerun after exit 3 only reads state). An unreadable source,
failed copy, mismatched hashes or changing endpoint/files prevents dispatch.

Resume with the same directory, provider, rental, source and markers. Once an
intent is saved, restart only checks provider state: it never automatically
resends a possibly delivered termination request. If the rental stays active,
check the provider console. Keep the receipt and artifacts together. Use a
dedicated collection directory per rental, separate from its watch directory.

Run one collector per cluster concurrently: each can finish as soon as its own
jobs are complete, without waiting for other queues. CircuitReel's
`scripts/planted_fault/collect_sky.py` wires this into its SkyPilot plan files.
Keep budget/deadline protection and SkyPilot autodown as fallbacks; they can
still terminate a rental while a collection is failing or taking too long.
Do not enable `--idle-minutes` for collector-managed rentals: artifact copying
uses no GPU and could be interrupted by that independent idle timeout. Use idle
alerts for visibility and allow time for collection in the budget/deadline limits.
GPU idleness alone never starts this completion path.

## Restarting a watch

Run the **same command with the same `--out` directory and safety options**.
`watch.json` is an atomic, synced checkpoint: it retains the rental/provider
identity, original start and billing origin, known hourly rate, limits, and any
pending termination request. It contains no API token or SSH key. The output
directory is locked so two new watchers cannot own it simultaneously.

Provisioning is part of the watch: the deadline, budget (when a rate is known),
and boot grace apply even before an SSH endpoint exists. Provider read failures
are logged and retried; they do not reset the timers. A successful SSH probe
keeps a running machine from being classified as unreachable just because its
provider API is unavailable. If the provider supplies no price, a budget needs
`--rate`; without a known rate rentguard cannot enforce a dollar limit. You may
add `--rate` on resume when no price was previously known; the original clocks
and budget are retained.

After a process crash or machine reboot, the original time and cost accounting
continues. On Linux, the monotonic clock also prevents a wall-clock rollback
from extending a limit within the same boot. Across reboots downtime is estimated
from the wall clock. Outage and GPU-idle decisions require fresh observations
on restart: an unobserved gap alone is not evidence that a machine was idle or
unreachable. Healthy evidence streams stay open through probe blips. Only an exited stream
is restarted, after backoff (5, 10, then 20 seconds), with at most three restarts
per stream in one watch process. Job log reconnects, including watcher resume,
use `tail -n 0 -F` to avoid replaying the file. A marker records that lines may
be missing or repeated: logs written during a disconnection can be missed, and
kernel buffers can repeat on reconnect. Markers are excluded from findings,
while citations keep the actual file line numbers.

Termination intent is saved **before** the API request. Within the same watch
process, rentguard makes at most three attempts, separated by at least one second
and one confirmation poll interval. Each retry requires a fresh read of the same
rental neither terminating nor ended, and each attempt is recorded in
`events.jsonl`. A lost response is reconciled before any retry. After a crash
around dispatch, the saved request remains uncertain. Restarting reconciles provider state;
it **does not automatically resend** that request. If the instance stays active,
exit 3 tells you to check the provider console and terminate manually if needed.
This includes a crash after intent was saved but before the request was sent.

Legacy directories with `events.jsonl` are adopted using their original watch
start and recorded rate. Older versions did not record every safety option or
time spent waiting for an endpoint; resume requires you to supply the original
options, and cannot recover unrecorded billing time. Keep the whole directory.
A corrupt checkpoint or mismatched rental/options is refused, never reset.

Restart support does not start a dead watcher for you. Run the command under
an external process supervisor for unattended recovery; that supervisor must
reuse the same output directory and options. While the watcher host is down,
it cannot observe or terminate anything. Old running versions do not take this
new directory lock: do not start a second watcher against an existing process.

## Limits

- Three providers: Lambda, Hyperbolic and Modal. rentguard watches and terminates; it does not rent.
- A Modal run is a container, not a machine: `--provider modal --rental APP_NAME` keeps the limits and a confirmed
  stop, and has no SSH greeting, kernel log, GPU log or idle check. It needs `--rate`, since Modal reports no price,
  and reaches Modal through the `modal` command (`RENTGUARD_MODAL`, else the PATH). Seen for real on 27 November
  2026: with the launching job killed, the watch stopped the app at its deadline and Modal confirmed it.
- `start`, `attach`, notifications and the SkyPilot policy are tested with local
  fixtures, a real systemd user unit (start, time-limit stop, crash restart) and
  SkyPilot 0.14.3 objects, not with live paid rentals or a live `sky launch`.
- API latency, provider shutdown delays, unknown prices, and watcher downtime can
  exceed a requested budget. A termination request does not establish that billing stopped.
- Restart/confirmation hardening is tested with local HTTP/socket providers and
  disposable watcher subprocesses, not with new live paid rentals. Previously
  recorded live tests below exercised the earlier watcher behavior.
- The reports name log lines they recognise (disk errors, GPU errors, out of
  memory, tracebacks) and say where they are. They do not diagnose a cause or fix a job.
- "Billed while unreachable" is counted from the last good probe, so it is an
  upper bound, and it is computed from the hourly rate. The invoice is authoritative.
- Idle time comes from `nvidia-smi` readings over SSH. No readings is treated as
  unknown, never as idle.
- Proven on real Lambda machines (2026-11-22): the boot wait, the kernel, GPU and
  `--follow` streams (including a pattern picking up a late file), the summary,
  the budget stop, and an outage ending in confirmed termination with an
  incident. The outage was made by dropping SSH traffic, so it proves "no TCP
  answer", not a port that accepts and then closes. Hyperbolic's terminate call
  has not been run by rentguard for real.
- `stats` covers only runs recorded on this machine; a handful of runs says little
  about a provider.
- The log streams need the machine's SSH to work; they record up to the failure,
  not after it.

## Tests

    PYTHONPATH=src python3 -m unittest discover -s tests
    PYTHONPATH=src:tests ~/.venvs/sky/bin/python -m unittest test_sky_policy   # needs SkyPilot

The tests use real sockets and a local HTTP server standing in for the provider.
`tests/fixtures/` holds kernel lines from a real failed rental (2026-11-22).
