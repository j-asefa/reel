# One MCP server over circuitreel and rentguard: design note

Draft, 2026-11-26, written by tangerine for the owner. **Nothing here is built.** It fixes the four things that are
expensive to change later (run identity, reply shapes, events, long jobs) and lists the first tools. Checked against
circuitreel `main` at `fa4ee07` and rentguard at `fe395d5`; what each tool writes today is stated where the design
leans on it.

## What it is for

An agent, and later a desktop app, should be able to **orchestrate, train, observe and analyse** through one
interface. This note covers the first slice: **observe and analyse runs that already exist on this machine.** It
spends no money and starts no training. Orchestration and training get tool names reserved below and nothing else.

## Decisions already made

| | |
|---|---|
| Framework | the official MCP Python SDK (`mcp` 2.x, `MCPServer`); tools are type-hinted functions, and the return type is the output schema |
| Where it lives | its own small package that depends on circuitreel and rentguard; neither imports the other. Python 3.11+ (the SDK's floor; circuitreel itself stays on 3.9) |
| Records | the tools keep writing files. The server builds a SQLite index over them and can rebuild it |
| Machine data | GPU use and job logs stay in rentguard, which already captures them off the machine |
| Local training | PyTorch, on CUDA, the Apple GPU or the CPU |
| Where live probes run | an argument of the tool, not a property of the product |
| Fingerprint | the probe keeps refusing a base that is not the trainer's |

## 1. Run identity

Every tool takes and returns a `run_id`. It must be the same on every machine that holds a copy of the run, so it
cannot be a path.

* **New runs:** `watch` writes a `run_id` (a UUID) into the manifest. This is a small recorder change.
* **Runs recorded before that:** the id is derived from two fields every snapshot manifest already has,
  `created_unix` and `base_fingerprint`, hashed to 12 hex digits. A copy of the run on another machine derives the
  same id. A run directory with neither (one probed from a Trainer's checkpoints with no `watch`) gets an id when it
  is registered, kept in the index.
* A run also has a **name** for people, which can change. The id cannot.
* **The rental link** is one optional record on a run: `{provider, rental_id, watch_dir}`. It is written when a run
  is registered with a rental, or read from the manifest's `run` field when the launcher put it there. Without it the
  machine half of every reply is `null`.

## 2. Reply shapes

* Every reply is an object with `schema` (for example `reel.run_status/1`), `run_id` where it applies, and `as_of`
  (unix seconds). Fields are added, never renamed or removed; a change that cannot be additive gets a new tool.
* `null` means not recorded, as in circuitreel's run format. A measured zero is `0`.
* Every number says where it came from when two sources could supply it: `source` is `circuitreel` or `rentguard`,
  and times from the rented machine are marked as that machine's clock.
* **Training data stays out by default.** `first_batch.json` and `dataset_scan.json` hold the user's text. Tools
  return counts unless called with `include_text=true`.
* Replies are bounded: series are downsampled to `max_points`, lists are paged, and no tool returns a file's whole
  contents.

`run_status`, as an example of the shape:

```json
{"schema": "reel.run_status/1", "run_id": "3f9a1c0be2d4", "name": "qwen3-sst2", "as_of": 1795700000,
 "training": {"state": "running", "step": 1200, "total_steps": 2000, "last_snapshot_step": 1200,
              "last_snapshot_at": 1795699960, "loss": 0.41, "source": "circuitreel"},
 "findings": {"warnings": 1, "notes": 1},
 "probe": {"last_step": 1150, "mode": "answers", "taught_accuracy": 0.91, "retention": {"kept": 41, "of": 58}},
 "machine": null,
 "jobs": [{"job_id": "j_8c21", "kind": "follow", "state": "running"}]}
```

## 3. Events

One ordered stream per server, merged from both tools.

```json
{"seq": 418, "id": "c1e0…", "at": 1795699960, "run_id": "3f9a1c0be2d4", "source": "circuitreel",
 "kind": "snapshot", "severity": "info", "summary": "snapshot at step 1200", "data": {"step": 1200}}
```

* `wait_for_event(after_seq, run_id=None, kinds=None, timeout_s=30)` returns the events after `after_seq`, or an
  empty list at the timeout, with `next_seq`. **The caller holds the cursor.** The server keeps none per agent, so
  two agents and the app can read the same stream without interfering.
* `seq` is assigned when the index ingests an event. `id` is a hash of the source file and line, so it survives a
  rebuilt index: a caller that sees the server's `epoch` change starts again from 0 and drops ids it has seen.
* Kinds in the first version:

| Source | Kinds | Read from |
|---|---|---|
| circuitreel | `run_started`, `snapshot`, `finding` (a check fired for the first time), `probe_result`, `run_finished` | `spool.json`, `index.jsonl`, the input checks, `run.json` |
| derived | `run_stalled` (no snapshot for three times the usual interval while the run says running) | the index |
| rentguard | its own event names, unchanged: `started`, `first_greeting`, `gpu_idle_alert`, `termination_requested`, `ended`, and the rest | `events.jsonl` |
| server | `job_finished` | the jobs table |

Loss rows are not events. They are read with `series`.

## 4. Long jobs

A probe takes minutes and following a run lasts as long as training. No tool blocks on either.

* `start_probe` and `start_following` return at once with `{job_id, kind, state, run_id}`. `job_status(job_id)` reads
  it; `cancel_job(job_id)` stops it; a `job_finished` event says when it ended.
* States: `queued`, `running`, `done`, `failed`, `cancelled`. A failed job carries the last lines of its log.
* **A lost reply must not start a second job.** Every start call takes a `request_id` chosen by the caller. The job
  row is written with it before the process starts, and a repeated call with the same `request_id` returns the first
  job.
* A job is the existing command (`circuitreel probe …`) run as a subprocess, with its log in the run directory. The
  server adds no second implementation of probing. One probe or follow job per run at a time.
* If the server restarts, jobs that were running are marked `unknown` until their process or output is found. They
  are not started again.

The jobs table is the only state that cannot be rebuilt from the tools' files.

## The first tools

Twelve, named by verb.

| Tool | What it does | Reads or runs |
|---|---|---|
| `list_runs(state=None)` | registered runs with name, state, step | the index |
| `register_run(path, name=None, rental=None)` | add a run directory; optionally link a rental | `spool.json` or `weights.json` |
| `run_status(run_id)` | the object above | both tools' status files |
| `findings(run_id, include_text=False)` | the input checks' warnings and notes with their evidence, and what could not be checked | `checks.input_checks`, `checks.not_checked` |
| `series(run_id, names, from_step=None, to_step=None, max_points=200)` | loss, learning rate, gradient norm, eval metrics; GPU use when a rental is linked | `trainer_log.jsonl`, `loss.jsonl`, rentguard's GPU log |
| `wait_for_event(after_seq, …)` | section 3 | the index |
| `start_probe(run_id, mode="answers", device="auto", request_id)` | probe every snapshot; `mode` is `answers` or `full` | `circuitreel probe` |
| `start_following(run_id, where="local", device="auto", request_id)` | probe snapshots as they appear | `circuitreel probe --follow` |
| `job_status(job_id)`, `cancel_job(job_id)` | section 4 | the jobs table |
| `verdicts(run_id, step=None, min_effect=0.1)` | per-cell verdicts with intervals, after a `full` probe | `stats.run_stats` |
| `export_step(run_id, step=None, out_dir, merge=True)` | a model folder any tool can load | `atstep.save_step` |

**`where` on `start_following` takes three values from the start,** so the argument never changes:

| Value | Meaning | In the first version |
|---|---|---|
| `local` | this machine reads the snapshots and probes them | works, when this machine can see the run's `spool` directory |
| `trainer` | the training process scores the probe answers itself between steps | refused with "not available yet"; needs an option on `watch` |
| `second_gpu` | another rented machine follows | refused with "not available yet"; needs orchestration |

Names reserved for later, so they are not used for something else: `list_offers`, `launch`, `terminate`,
`start_training`, `stop_training`. Each call that spends money will name a budget and take a `request_id`.

## What the first version does not do

No renting, no SSH, no training, no deleting. It writes only where the commands it runs already write (`run.json`,
`answers.json`, `dashboard.html`, an export folder) and to its own index. It listens on stdio for a local agent and
on a localhost port for the app; there is no sign-in.

## The index

One SQLite file under the user's state directory. Tables: `runs`, `events`, `series` (a cache of downsampled rows)
and `jobs`. A poller reads each registered run's files every few seconds, and rentguard's `status.json`
(`rentguard.status/v1`) and `events.jsonl` for linked rentals. Everything except `jobs` can be dropped and rebuilt.

## Changes this asks of the tools

| Where | Change | Needed for |
|---|---|---|
| circuitreel | `run_id` in the manifest; the rental id read from the environment into the manifest's `run` field | identity and the link |
| circuitreel | wall-clock time on `loss.jsonl` and `trainer_log.jsonl` rows | lining training steps up with GPU readings |
| circuitreel | an option on `watch` to score probe answers in the training process | `where="trainer"` |
| rentguard | none for the first version | |

Each is additive, and a run directory without them still registers.

## Order of work

1. The package, the index and the read tools (`list_runs`, `register_run`, `run_status`, `findings`, `series`),
   tested against run directories that exist today, one of them recorded before the newest manifest fields.
2. Events and `wait_for_event`.
3. Jobs, `start_probe`, `verdicts`, `export_step`.
4. `start_following` with `where="local"`.
5. The rental link and the machine half of `run_status`, against a real rentguard watch directory.

## Open

* The package's name and repository.
* Whether the desktop app speaks MCP to the server or a plain HTTP API to the same core functions.
* How snapshots reach this machine for `where="local"` when training is rented. The first version assumes the
  `spool` directory is already visible here.
* The Apple GPU has run the default answers probe on one 135M model and nothing else; `mode="full"` there is
  untested.
