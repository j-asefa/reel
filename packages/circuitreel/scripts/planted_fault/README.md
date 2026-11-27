# SkyPilot completion and fleet monitoring

Run each job with `sky_task.yaml` and `sky_job.sh`. Give each job a unique `CODE`
and use a fresh `~/pf_out` on each rental. The job writes `<CODE>/JOB_DONE`
atomically after training, probing and any MLP pass exit. Its content is the job
shell's exit status; failures retain their diagnostics and can be collected too.
`JOB_OK` still marks successful non-base jobs. The shell leaves completion unmarked
when it handles `TERM`, `INT` or `HUP`. A missing completion marker is never inferred
from GPU idleness or an unreadable queue.

After submitting **all** jobs, run this on the launcher with the new Rentguard installed:

```sh
python3 scripts/planted_fault/collect_sky.py \
  --state ~/.cr-pf-sky --key ~/.ssh/lambda_ed25519
```

The state directory contains the existing experiment files:

* `instances.txt`: one `pfN PROVIDER_RENTAL_ID` per cluster (Lambda IDs, not SkyPilot job IDs).
* `planN.txt`: every job assigned to that cluster, including its initial launch
  job, as `CODE COND SEED MLP`. Plans and IDs must belong to this run.

Do not submit more jobs after starting collection. Each cluster has an independent
worker, so one slow queue or copy does not keep another completed cluster alive.
Every 15 seconds it checks for all that cluster's `JOB_DONE` markers. Rentguard
then copies the complete artifact tree, verifies SHA-256 hashes against a stable
remote inventory, syncs the local files, and requests termination through the
provider API. The 20-minute SkyPilot autodown remains a fallback; keep a separate
Rentguard watcher with a time or budget limit too. Those safety limits can still
end a rental if collection fails or takes too long.
Use idle alerts rather than `--idle-minutes` on these watchers; a GPU-idle
shutdown timer can otherwise expire while artifacts are being copied.

Results and a durable `finish.json` receipt are saved under
`collected/pfN/artifacts/` and `collected/pfN/`. Use those directories for analysis;
the collector does not merge runs into the historical shared `raw/` directory.
An error on one cluster is reported without blocking the others. Failed jobs
produce a nonzero collector exit even after successful collection and shutdown.
Missing markers, changing files or failed hash checks leave that rental alone.
An uncertain shutdown is checked on restart without resending the request.
Provider termination does not remove SkyPilot's local cluster metadata.

`--rentguard PATH`, `--env-file FILE`, `--poll-seconds N`, `--wait-minutes N` and
`--copy-seconds N` configure the collector. Its wait limit applies to missing
completion markers; it does not limit transfers or act as a rental TTL. Launching
a new collector over [historical runs](../../docs/planted-fault-test.md) that lack
`JOB_DONE` does not retrofit completion evidence or judge those experiments.

For live idle visibility, start the watcher for each rental with job logs:

```sh
rentguard watch --provider lambda --rental ID --key ~/.ssh/lambda_ed25519 \
  --max-minutes 150 --idle-alert-minutes 5 --follow '~/pf_out/logs/*.log' \
  --out ~/.cr-pf-sky/rentguard-pf1
rentguard status ~/.cr-pf-sky --follow
```

Alerts are local terminal output and `gpu_idle_alert` events, including when only
one GPU is idle. They do not terminate jobs. The status view reports per-GPU
utilisation, idle duration, attributed idle cost and last job-log activity.
