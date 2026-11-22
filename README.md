# rentguard

Watch a rented GPU machine, keep the evidence, stop the bill.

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
    rentguard watch --provider lambda --rental <instance id> --key ~/.ssh/lambda_ed25519 --max-minutes 75
    rentguard watch --provider hyperbolic --rental <rentalId> --key ~/.ssh/id_ed25519

Start it right after renting; it waits for the machine to boot. Run it detached
from your session (`setsid nohup ... &`) so that it outlives the terminal or
agent that started the job.

| Provider | Token | Notes |
| --- | --- | --- |
| `lambda` | `LAMBDA_API_KEY`, or `~/.config/rentguard/lambda.env` | Logs in as `ubuntu`. The API reports no start time, so money is counted from when the watch began. |
| `hyperbolic` | `HYPERBOLIC_API_TOKEN`, or `~/.config/rentguard/hyperbolic.env` | v2 on-demand API. |

`--env-file` names another token file (one `NAME=value` line).

| Option | Meaning |
| --- | --- |
| `--grace 150` | seconds without an SSH greeting before terminating |
| `--boot-grace 1800` | the same limit before the machine has answered for the first time. Boots of over 10 minutes have been seen on Lambda |
| `--interval 20` | seconds between probes |
| `--max-minutes N` | request termination after this long from the original watch start, including provisioning and restarts |
| `--budget USD` | request termination before estimated spend reaches this amount (one probe early); not a guaranteed invoice cap |
| `--rate USD_PER_HOUR` | hourly price, when the provider reports none |
| `--idle-minutes N` | terminate when every GPU has been at or below `--idle-util` (default 5%) for N minutes. Off by default: a job doing CPU work or downloading looks idle |
| `--confirm-seconds 120` | how long to poll for a terminal provider state after a shutdown request |
| `--no-terminate` | record and report only |
| `--follow REMOTE_PATH` | record a log file on the machine as `job.log` (repeat for `job2.log`, ...). The file may appear later. A quoted pattern such as `'~/out/logs/*.log'` is re-checked every 5 s for new files, and each line is prefixed with its file |
| `--no-streams` | no kernel or GPU streams (`--follow` still works) |
| `--out DIR` | where the records go (default `./rentguard-<rental>`) |

Exit codes: `0` rental ended normally, `2` unreachable (incident written),
`3` termination could not be confirmed (the rental may still be billing; check the provider's console),
`4` time limit reached, `5` budget reached, `6` GPUs idle,
`130` watch interrupted by Ctrl-C or SIGTERM (rental left alone).

A provider saying `terminating` acknowledges an in-progress shutdown. When
another actor starts termination, rentguard exits 0 as `rental_ended` without
sending a request or reporting an outage. After its own request, rentguard polls
until `terminated`, `preempted`, a provider termination timestamp, or Lambda's
instance-not-found response confirms the instance is gone. If the last read at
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

- Two providers: Lambda and Hyperbolic. rentguard watches and terminates; it does not rent.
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

The tests use real sockets and a local HTTP server standing in for the provider.
`tests/fixtures/` holds kernel lines from a real failed rental (2026-11-22).
