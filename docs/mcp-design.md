# One MCP server over circuitreel and rentguard: design note

Draft, 2026-11-26, written by tangerine for the owner. **Nothing here is built.** It fixes the four things that are
expensive to change later (run identity, reply shapes, events, long jobs) and lists the first tools. Revision 4:
revision 3, which ibex reviewed twice and approved (listed at the end with what was done), plus what windflower
measured on 2026-11-26 (the last table; ibex has not seen those additions). Read against circuitreel `main` at
`10dd74a` and rentguard at `fe395d5`, and for the revision 4 additions against `main` at `0d7cc19`. I ran nothing;
the measurements quoted are windflower's, from the two result files the last table names. Revision 5 (tangerine)
records that five of the circuitreel changes are merged (`0ca4099`, PR #6) and that the record of a running probe
is `run.live.json`, not `run.json`; the last table has it.

## What it is for

An agent, and later a desktop app, should be able to **orchestrate, train, observe and analyse** through one
interface. This note covers the first slice: **observe and analyse runs that were recorded with `watch` and are on
this machine.** It spends no money and starts no training. Orchestration and training get tool names reserved below
and nothing else.

## The three kinds of run directory

Most of what follows depends on which of these a run is, so they are named once here.

| Kind | Recognised by | Weights | In the first version |
|---|---|---|---|
| **spool run** | `spool/spool.json` | circuitreel's own snapshots, listed in `spool/index.jsonl` | yes, everything |
| **checkpoint run** | `spool/weights.json` | the Trainer's `checkpoint-N` folders; `watch` chose this because the Trainer saves LoRA checkpoints anyway (its default in that case) | yes, except following and export |
| **unwatched run** | a Trainer `output_dir` with `checkpoint-N` folders and no `spool/` | the same folders; no record of the trainer's base | **no**; `register_run` refuses it and names `circuitreel probe --checkpoints` |

An unwatched run is left out because probing it needs the precision, quantisation and loader from the caller and
its result is not verified against the trainer's base. Taking it in later means those three arguments on
`start_probe` and an `unverified` mark on everything read from it.

## Decisions already made

| | |
|---|---|
| Framework | the official MCP Python SDK (`mcp` 2.x, `MCPServer`); tools are type-hinted functions, and the return type is the output schema |
| Where it lives | its own small package that depends on circuitreel and rentguard; neither imports the other. It will require Python 3.11: PyPI lists `mcp` 2.3.0 as 3.10+, and the SDK's README on its main branch says 3.11+. circuitreel itself stays on 3.9 |
| Records | the tools keep writing files. The server builds a SQLite index over them and can rebuild it |
| Machine data | GPU use and job logs stay in rentguard, which already captures them off the machine |
| Local training | PyTorch, on CUDA, the Apple GPU or the CPU |
| Where live probes run | an argument of the tool, not a property of the product |
| Fingerprint | for spool and checkpoint runs the probe keeps refusing a base that is not the trainer's |

## 1. Run identity

Every tool takes and returns a `run_id`. It should be the same on every machine that holds a copy of the run, so it
cannot be a path.

| Run | Where its id comes from | Same on every copy |
|---|---|---|
| recorded after the change below | `run_id` (a UUID) that `watch` writes into `spool.json` or `weights.json` | yes |
| spool run recorded before it | derived: `created_unix` and `base_fingerprint` from `spool.json`, hashed to 12 hex digits | yes |
| checkpoint run recorded before it | assigned at registration and written to `spool/run_id.json` | only for copies made after registration |

A checkpoint run recorded before the change has nothing unique to derive from: `weights.json` has no time, and
`base_fingerprint` is the same for every run on one base. Two machines that each register their own copy of such a
run before either copy carries the file will give it two ids. That is a stated limit, not handled.

* A run also has a **name** for people, which can change. The id cannot.
* **The rental link** is one optional record on a run: `{provider, rental_id, watch_dir}`. It is given to
  `register_run`, or read from the manifest when the launcher put it there. Without it the machine half of every
  reply is `null`.

## 2. Reply shapes

* Every reply is an object with `schema` (for example `reel.run_status/1`), `run_id` where it applies, and `as_of`
  (unix seconds). Fields are added, never renamed or removed; a change that cannot be additive gets a new tool.
* `null` means not recorded, as in circuitreel's run format. A measured zero is `0`.
* Every number says where it came from when two sources could supply it, and times from the rented machine are
  marked as that machine's clock.
* **The server never returns training text in the first version.** It reads the training records through
  `offline.read_training_records`, which already reduces the first batch and the dataset scan to counts and token
  names. (The files hold text only when the run was recorded with `batch="full"`, the default; with `"counts"` they
  hold none and with `"off"` they do not exist.) A tool that shows rows would be a separate, later tool.
* Replies are bounded: series are downsampled to `max_points`, lists are paged, and no tool returns a file's whole
  contents.

`run_status`, with where each part is read from. circuitreel has no status file; the server assembles this.

| Part | Read from |
|---|---|
| `training.state`, `total_steps` | `state` and `total_steps` in `spool.json` or `weights.json` |
| `training.step`, `loss` | the last row of `loss.jsonl` |
| `training.trainer_mixed_precision` | `arguments.bf16` and `arguments.fp16` in `spool/training.json`: `"bf16"`, `"fp16"`, or `"none"` when the file is there and neither is set; `null` when the file is not there |
| `training.last_snapshot_step`, `last_snapshot_at` | the last row of `index.jsonl` (`step`, `taken_unix`); for a checkpoint run the highest `checkpoint-N` that is visible here, with the modification time of its `adapter_model.safetensors` (what circuitreel itself uses as that checkpoint's time), marked as a file time; `null` when the folders are not visible |
| `findings` | counts of what `checks.input_checks` returns |
| `probe` | `run.json`: the last probe that finished, or `null`. `verdicts` reads the same record |
| `probe_in_progress` | `run.live.json` when it is there: a probe that is running, or one that stopped partway and has not been replaced. Its `job_state` is the state of this server's job that wrote it, or `null` when no job of this server did |
| `machine` | rentguard's `status.json` for the linked rental |
| `jobs` | the jobs table |

```json
{"schema": "reel.run_status/1", "run_id": "3f9a1c0be2d4", "name": "qwen3-sst2", "kind": "spool", "as_of": 1795700000,
 "training": {"state": "running", "step": 1200, "total_steps": 2000, "loss": 0.41,
              "trainer_mixed_precision": "bf16", "last_snapshot_step": 1200, "last_snapshot_at": 1795699960},
 "findings": {"warnings": 1, "notes": 1},
 "probe": {"mode": "answers", "steps": [0, 200, 400, 600, 800, 1000],
           "groups": [{"group": "taught", "step": 1000, "n": 40, "accuracy": 0.91, "retention": null, "initially_correct": 0},
                      {"group": "fact", "step": 1000, "n": 30, "accuracy": 0.7, "retention": 0.7, "initially_correct": 30}],
           "chat_retention": {"first_correct": 50, "kept": 41, "questions": 60}},
 "machine": null,
 "jobs": [{"job_id": "j_8c21", "kind": "follow", "state": "running"}]}
```

* `probe.groups` are `answers.json` rows for the newest probed step, with the row's own field names. Group names
  are whatever labels the user's probe file used; the server does not know which group is the taught task.
* `probe.mode` is read from the record, which says it directly: `probe.measurement` in `run.json` is
  `"answers_only"` or `"interventions"`. A record without that field is an answers record when its
  `interventions.list` is empty.
* `chat_retention` is the count from the retention check, when the probe ran it.

**A rebuilt model does not give the trainer's own numbers.** Every probe and every export rebuilds the model from
the recorded weights. The weights are the trainer's bit for bit (that is what the fingerprint check establishes),
and the numbers can still differ from what the training process would have computed, for two reasons the
fingerprint cannot see:

| Cause | Measured (windflower, one bfloat16 Qwen3-0.6B LoRA run) | What the server does |
|---|---|---|
| The Trainer was given `bf16` or `fp16`, so it ran the model's forward under autocast; the rebuilt model does not | logits 0.3 to 0.4 apart; exactly 0 apart when the rebuilt model was called under `torch.autocast("cuda", dtype=torch.bfloat16)` | reports `trainer_mixed_precision` in `run_status` and in the `start_export` reply and its `job_status`, with the caveat code `trainer_autocast` |
| The probe runs on a different GPU model from the trainer's | 0.25 apart at step 0 between an A10 and an A10G; exact between two A10s | cannot tell today, since no record names the trainer's GPU; the caveat `trainer_gpu_unknown` on every probe and follow job, until the change table's row is in |

* Start replies and `job_status` carry `caveats`, a list of these codes, empty when none applies. They are
  statements about comparability, not errors, and no job is refused for one.
* Probe results of one job are comparable with each other: one machine, one way of running the model. What is not
  established is equality with numbers taken inside the training process or on another GPU model.
* `circuitreel preflight` answers a narrower question, whether two fresh processes on this machine agree with each
  other. It does not compare this machine with the trainer's. The server does not run it.

## 3. Events

One ordered stream per server, merged from both tools.

```json
{"seq": 418, "id": "c1e0…", "at": 1795699960, "run_id": "3f9a1c0be2d4", "source": "circuitreel",
 "kind": "snapshot", "severity": "info", "summary": "snapshot at step 1200", "data": {"step": 1200}}
```

* `wait_for_event(after_seq, run_id=None, kinds=None, timeout_s=30)` returns the events after `after_seq`, or an
  empty list at the timeout, with `next_seq`. **The caller holds the cursor.** The server keeps none per agent, so
  two agents and the app can read the same stream without interfering.
* `seq` is assigned when the index ingests an event. `id` survives a rebuilt index: for an event read from a line
  file it is a hash of the file and line, and for one read from a rewritten file such as `run.live.json` it is a hash of
  `(run_id, kind, step)`. A caller that sees the server's `epoch` change starts again from 0 and drops ids it has
  seen.
* `at` is `null` when no file records the time (see the table). Events are ordered by `seq`, not by `at`.

| Kind | Spool run | Checkpoint run |
|---|---|---|
| `run_started` | `spool.json` appears; `at` is `created_unix` | `weights.json` appears; `at` is `null` until `watch` records a time |
| `snapshot` | a new row in `index.jsonl` | a new `checkpoint-N` folder, only when `checkpoint_dir` is visible on this machine (the record holds the training machine's absolute path); otherwise none |
| `finding` | a rule in `checks.input_checks` fires for the first time | the same |
| `probe_result` | a step appears in `run.live.json`, or in a `run.json` that replaced it | the same |
| `run_finished` | `state` becomes `finished` | the same; `at` is `null` |
| `run_stalled` | derived, below | derived, below |

From rentguard, its own event names unchanged (`started`, `first_greeting`, `gpu_idle_alert`,
`termination_requested`, `ended` and the rest), read from `events.jsonl`. From the server, `job_finished`.
Loss rows are not events; they are read with `series`.

Four things the table does not show:

* **`run_finished` means a clean end.** `watch` closes the record only when the Trainer reaches the end of
  training. A run that crashes, is killed or loses its machine stays `running` in its record for ever, and shows
  here only as `run_stalled`.
* **`run_stalled`** fires when a run's record says `running` and none of `index.jsonl`, `loss.jsonl` and
  `trainer_log.jsonl` has been written to for a set time (ten minutes by default, set per run at registration). It
  uses the files' modification times, because the rows carry no wall-clock time today, and it does not use the
  snapshot interval, which log-spaced and adaptive schedules do not have. `watch(adaptive=…)` now exists and adds
  snapshots between the scheduled ones; the rule needs no change for it, and neither does `snapshot`, which
  follows rows of `index.jsonl` whatever their spacing. The added steps are listed in `spool.json` under
  `adaptive.steps` only when the run closes, so nothing can mark a snapshot as added while the run trains.
* **`finding` is emitted only for a rule that fired.** The three training records are written with a plain write,
  and a poll that lands mid-write reads a record as absent, so a "not checked" line can appear and vanish. Those
  lines are shown by `findings` and never become events.
* **`probe_result` during a job is read from `run.live.json`.** Since `0ca4099`, `probe` and `probe --follow`
  rewrite that file after each probed snapshot (atomically, at most once a second) with `status.state`
  `"running"`, and remove it when they finish. `run.json` is still written once, after the last snapshot, so it is
  always a finished record and a probe that fails leaves an earlier one untouched. With `--follow` the prober
  takes the newest waiting snapshot first, so `probe_result` steps are not in order. A run probed by a circuitreel
  from before `0ca4099` has no live file, and every `probe_result` of that job arrives together at its end.

## 4. Long jobs

A probe takes minutes, following a run lasts as long as training, and an export rebuilds and writes a whole model.
No tool blocks on any of them.

* `start_probe`, `start_following` and `start_export` return at once with `{job_id, kind, state, run_id, caveats}`
  (section 2 has the caveats).
  `job_status(job_id)` reads it; `cancel_job(job_id)` stops it; a `job_finished` event says when it ended.
* States: `queued`, `running`, `done`, `failed`, `cancelled`, `unknown`. A failed job carries the last lines of its
  log.

**Starting exactly once.**

* Every start call takes a `request_id` chosen by the caller. The job row is written with it, and with the call's
  arguments, before any process starts. A repeated call with the same `request_id` and the same arguments returns
  the first job; with different arguments it is refused.
* A job is the existing command (`circuitreel probe …`, or `circuitreel checkpoint …` for an export) run by a small
  wrapper in **its own session**, so it outlives the server and a stdio client that goes away.
* The wrapper's first act is to take the run's lock (below), which names the job. Straight after the spawn the
  server writes the process id and the process's start time to the row.
* A row with no process id is resolved by the lock, because the server can die between the spawn and that write:
  a live lock naming the job means it is `running`; no lock, or a stale one, means it never started.
* When the command returns, the wrapper writes its exit status to `job-<id>.exit` beside `job-<id>.log` in the run
  directory. A job is `done` or `failed` only by that file. `run.json` existing proves nothing: an earlier probe
  leaves one at the same path.

**One job per run.** At most one probe, follow or export job holds a run, and a job in `queued`, `running` or
`unknown` holds it. There are two reasons:

* a second probe on the same GPU competes with the first;
* an answers probe and a full probe write the same `run.json` and `dashboard.html`, and only an answers probe
  writes `answers.json`. A full probe after an answers probe leaves the older `answers.json` beside a newer
  `run.json`; an answers probe after a full one removes the record `verdicts` reads.

**After a server restart** a job that was `running` becomes `unknown`. It is resolved, never restarted: to `done`
or `failed` when its exit file is there, to `failed` when no process with its id and start time exists and there is
no exit file, and back to `running` when that process is alive (or, for a row with no process id, when a live lock
names the job). While it is `unknown` it still holds the run.

**The lock.** The wrapper takes `probe.lock` in the run directory, created exclusively, holding the job id, the
host name, the process id and the process's start time, and removes it when the command returns. So two servers
on one machine cannot both probe a run.

* A wrapper that is killed leaves its lock behind. A lock is **stale** when it names this host and no process
  with that id and start time exists; a stale lock may be replaced.
* A lock from **another host** is never replaced automatically, since the run directory may be on a shared
  volume and the job may be alive there. The start call is refused, the reply names the host, and the caller
  removes the file.

**Known limit.** A `circuitreel probe` someone starts by hand takes no lock and is not seen. Making the command
take the same lock is a later circuitreel change.

**Following ends when the run does, or when it stays stalled.** The command has no timeout of its own, and a
crashed trainer never marks its run finished, so the server stops a follow job when its run has been stalled for
two stall intervals in a row. One interval is not enough: a long evaluation or a slow checkpoint save can pass ten
minutes with no log row while training is alive.

* If training was alive after all, nothing restarts the follow. The caller starts it again with a new
  `request_id`, and the new process probes from the first snapshot.
* A stopped or cancelled follow job leaves what it probed in `run.live.json`, with `status.state` still
  `"running"`, and leaves any earlier `run.json` as it was. The next probe of the run replaces the live file.

## The first tools

Twelve, named by verb.

| Tool | What it does | Reads or runs |
|---|---|---|
| `list_runs(state=None)` | registered runs with name, kind, state, step | the index |
| `register_run(path, name=None, rental=None, stall_after_s=600)` | add a spool or checkpoint run; optionally link a rental; refuses an unwatched run | `spool.json` or `weights.json` |
| `run_status(run_id)` | section 2 | the files in its table |
| `findings(run_id)` | the input checks' warnings and notes with their evidence (counts and token names), and what could not be checked | `checks.input_checks` and `checks.not_checked` on `offline.read_training_records(offline.spool_dir(path))` |
| `series(run_id, names, from_step=None, to_step=None, max_points=200)` | loss, learning rate, gradient norm, eval metrics; GPU use when a rental is linked | `trainer_log.jsonl`, `loss.jsonl`, rentguard's GPU log |
| `wait_for_event(after_seq, …)` | section 3 | the index |
| `start_probe(run_id, request_id, mode="answers", device=None, checkpoints_dir=None, retention=True, stopping=True, allow_large=False)` | probe every snapshot; `mode` is `answers` or `full` | `circuitreel probe` |
| `start_following(run_id, request_id, where="local", device=None, trainer_elsewhere=False)` | probe snapshots as they appear | `circuitreel probe --follow` |
| `start_export(run_id, request_id, out_dir, step=None, merge=True, device=None)` | a model folder any tool can load | `circuitreel checkpoint` (`atstep.save_step`) |
| `job_status(job_id)`, `cancel_job(job_id)` | section 4 | the jobs table |
| `verdicts(run_id, step=None, kind="zero", metric="logprob", min_effect=0.1, limit=50, offset=0)` | verdicts with intervals for one step, largest effects first | `stats.load`, then `stats.run_stats(run, kind, metric, min_effect, steps=[step])` |

What each needs, and what it refuses:

* **`device`.** The command takes no "auto"; left out, it picks CUDA or else the CPU and never the Apple GPU. The
  server resolves `device=None` itself (CUDA, else the Apple GPU, else the CPU), always passes `--device`, and
  returns which it chose.
* **`start_probe` on a checkpoint run** needs the checkpoints to be where the record says. A copied run never has
  them there, so `checkpoints_dir` says where they are now (`--checkpoints`). `retention` and `stopping` switch off
  the two checks that generate text, which are most of an answers probe's time on a large model.
* **`start_probe(mode="full")` is refused above a head count** unless the caller passes `allow_large=True`
  (2,000 heads by default, a server setting). On a Hugging Face model
  the command probes with `focus_k=32`: most snapshots intervene on the 32 heads that mattered most, but the
  snapshot at step 0 and the one at `total_steps` intervene on every head, and the command has no option to limit
  that. The refusal gives the model's head count, read from the base model's config, and the number of snapshots.
  The limit is a guess: nobody has timed a full probe on a large model. The better answer is a `groups` argument
  that probes named groups only; `Recorder(single_heads=False, groups=...)` can do it, and the command cannot yet
  (change table).
* **`start_following` refuses** a checkpoint run (the command cannot follow the Trainer's checkpoints), a run whose
  `spool` directory this machine cannot read, and a run that is training on this machine. The command's own refusal
  of the last case compares CUDA device ids only, so it does nothing on an Apple GPU or the CPU. Until `watch`
  records the trainer's host (change table), the server cannot tell either, so it refuses unless the caller passes
  `trainer_elsewhere=True`.
* **`start_following` needs a circuitreel with the live record** (`0ca4099` or later). With an older one a follow
  job shows nothing until training ends and cancelling it discards everything it probed, so the server refuses.
* **`start_export` refuses a checkpoint run,** as the command does, and says why: each `checkpoint-N` folder is
  already an adapter any tool can load. It also refuses a `step` that was not recorded, before starting a job, and
  lists the recorded steps (`atstep.steps`, what `circuitreel checkpoint --list` prints). When `merge=True` and
  the recipe's base is quantised, the reply carries the caveat `merged_into_quantised_base`, which the command
  only prints as a warning: merging rounds the merged weights.
* **`verdicts` refuses an answers record** (`probe.measurement` is `"answers_only"`; section 2 has the fallback)
  and says a full probe is needed. `stats.run_stats` on such a record returns no rows and no error. `step` defaults to the last recorded
  step, as the command line does.

**`where` on `start_following` takes three values from the start,** so the argument never changes:

| Value | Meaning | In the first version |
|---|---|---|
| `local` | this machine reads the snapshots and probes them | as above |
| `trainer` | the training process scores the probe answers itself between steps | refused with "not available yet"; needs an option on `watch` |
| `second_gpu` | another rented machine follows | refused with "not available yet"; needs orchestration |

Names reserved for later, so they are not used for something else: `list_offers`, `launch`, `terminate`,
`start_training`, `stop_training`. Each call that spends money will name a budget and take a `request_id`.

Also later, and not designed here: a `start_swap` job over `circuitreel swap`, which since `0d7cc19` takes two
steps of one recorded run (`runs/x@0` against `runs/x@200`), so "where did training put this behaviour" needs no
second model. It would be the first analysis tool beyond `verdicts`, and it is long enough to be a job.

## What the first version does not do

No renting, no SSH, no training, no deleting. It listens on stdio for a local agent and on a localhost port for the
app; there is no sign-in.

What it writes, all of it:

* its own index;
* in a run directory: what the commands it runs already write (`run.json`, `run.live.json`, `answers.json`, `dashboard.html`), and
  four kinds of file of its own: `job-<id>.log`, `job-<id>.exit`, `probe.lock`, and `spool/run_id.json` for a
  checkpoint run recorded before `watch` wrote an id;
* an export folder, where the caller says;
* the Hugging Face cache, when a probe or export has to download a base model that is not there.

## The index

One SQLite file under the user's state directory. Tables: `runs`, `events`, `series` (a cache of downsampled rows)
and `jobs`. A poller reads each registered run's files every few seconds, and rentguard's `status.json`
(`rentguard.status/v1`) and `events.jsonl` for linked rentals. Everything except `jobs` can be dropped and rebuilt.

## Changes this asks of the tools

| Where | Change | Needed for |
|---|---|---|
| circuitreel, **done** in `0ca4099` | `run_id` in `spool.json` **and** `weights.json`; `created_unix` in `weights.json` | identity; `run_started` time for checkpoint runs |
| circuitreel, **done** in `0ca4099` | the rental, read from `CIRCUITREEL_RENTAL=provider:rental_id`, as a top-level `rental` field in both files | the rental link |
| circuitreel, **done** in `0ca4099` | the trainer's host name and device type in both files | refusing to follow a run from the machine that trains it |
| circuitreel | the trainer's GPU model name in both files | saying whether a probe ran on the trainer's GPU model, in place of `trainer_gpu_unknown` |
| circuitreel | an option on `probe --full` to intervene on named groups only | a full probe of a large model; replaces the head-count refusal |
| circuitreel | a refresh hook on `probe --follow`, as `atstep.steps` has | following through a volume that shows another machine's writes only on request |
| circuitreel, **done** in `0ca4099` | `_probe` passes `live_path`: the record so far is rewritten to `run.live.json` after each probed snapshot, and `run.json` stays a finished record | `probe_result` during a job; `start_following` |
| circuitreel, **done** in `0ca4099` | wall-clock time (`unix`) on `loss.jsonl` and `trainer_log.jsonl` rows | lining training steps up with GPU readings |
| circuitreel | later: the command takes `probe.lock`; an option on `watch` to score probe answers in the training process | hand-started probes; `where="trainer"` |
| rentguard | none for the first version | |

Each is additive, and a run directory without them still registers.

## Order of work

1. The package, the index and the read tools (`list_runs`, `register_run`, `run_status`, `findings`, `series`),
   tested against a spool run and a checkpoint run that exist today, one of each recorded before the newest
   manifest fields.
2. Events and `wait_for_event`.
3. Jobs with the wrapper, exit files and the lock; `start_probe`, `verdicts`, `start_export`.
4. `start_following` with `where="local"` (the live record it needs is in circuitreel since `0ca4099`).
5. The rental link and the machine half of `run_status`, against a real rentguard watch directory.

## Open

* The package's name and repository.
* Whether the desktop app speaks MCP to the server or a plain HTTP API to the same core functions.
* How snapshots reach this machine for `where="local"` when training is rented. One route has been tested, by
  windflower: a shared network volume the trainer committed to every three seconds, with the follower reloading
  it before each read (`atstep.steps(run, follow=True, refresh=fn)`). All 13 snapshots were followed, 12 of them
  while the run trained, 4 to 13 seconds behind. Still open:
  * that follower was a script calling `atstep`, not `circuitreel probe --follow`, which is what a follow job
    runs and which has no refresh hook (change table). The server's own poller would need the same hook;
  * a plain shared filesystem, and copying the snapshots, were not tried;
  * the first version still assumes the `spool` directory is already visible here and mounts nothing.
* The head count above which a full probe is refused. No timing supports the default.
* The Apple GPU has run the default answers probe on one 135M model and nothing else; `mode="full"` there is
  untested.
* Whether a crashed run should be marked in its own record. Today only the stall rule shows it.

## Review

ibex reviewed 8be5019 on 2026-11-26 against `main` at d78aa59, by reading, and did not approve. Findings 1 to 5
blocked. ibex re-read 8d8e1bc against 10dd74a, found all eleven resolved, and asked for two more changes and
offered two optional ones; the second table has them. ibex approved b6228b5 on 2026-11-26: the approval covers what
the note states about circuitreel at `main` 10dd74a, checked by reading, and not the SDK's `MCPServer` name or
rentguard beyond the names in the first review.

| Finding | Done in revision 2 |
|---|---|
| 1. A `weights.json` has no `created_unix`, so the derived id has nothing unique; `watch` writes no manifest in that mode | the identity table; id assigned at registration and kept in `spool/run_id.json`, with the limit stated; the change writes `run_id` and `created_unix` to both files |
| 2. An unwatched run has neither file `register_run` reads | named as a third kind and left out of the first version, with what taking it in would need |
| 3. `run.json` is written once, after the last snapshot, so `probe_result` cannot appear during a job; follow probes out of order; `run.json` has no lines to hash | `live_path` added to the change table; `start_following` waits for it; ids for rewritten files are `(run_id, kind, step)`; the example no longer shows a probe step beside a later training step |
| 4. The kinds table held only for spool runs; `run_finished` is a clean end only; the stall rule misfired on uneven schedules; a mid-write poll makes "not checked" lines flicker | a column per kind of run; the clean-end statement; the stall rule on file modification times with a set time; `finding` only for rules that fired |
| 5. An `unknown` job did not hold the run; nothing to find a process by; `run.json` is not proof of completion; how children are spawned; hand-started probes; follow never ends; a reused `request_id` with other arguments | `unknown` holds the run; process id and start time on the row; exit file; own session; lock file and the stated limit; follow stops on stall; reuse with other arguments refused; the second reason for one job per run |
| 6. `export_step` is a long job and refuses checkpoint runs | `start_export`, a job; the refusal and its reason |
| 7. `verdicts` did not match `stats.run_stats` and was unbounded | `steps=[step]`, `kind`, `metric`, paging, `stats.load`; refuses an answers record |
| 8. Missing arguments and refusals on `start_probe` and `start_following`; `device="auto"`; the Decisions row on the fingerprint | `checkpoints_dir`, `retention`, `stopping`; the three refusals; `trainer_elsewhere` and the host-name change; the server resolves the device; the row scoped to spool and checkpoint runs |
| 9. `include_text` had nothing to include; when the files hold text | dropped; the server returns no training text in the first version; the three `batch` modes stated |
| 10. circuitreel has no status file; three example fields had no source | the source table; fields renamed to the ones `answers.json` has; `last_snapshot_at` is `null` for a checkpoint run |
| 11. The Python floor; the `run` field; what the server writes | 3.10 on PyPI against 3.11+ in the README, and the package takes 3.11; both files in the change table; the full list of writes |

| Second review | Done in revision 3 |
|---|---|
| 1. `probe.lock` had no rule for a stale lock, and a server that dies between the spawn and writing the process id left a row that read as never started | the lock holds job id, host, process id and start time; a lock on this host with no such process is stale; a lock from another host is never replaced automatically; a row with no process id is resolved by the lock |
| 2. The record says whether it is an answers record | `probe.measurement`, with the empty `interventions.list` as the fallback for a record without the field |
| 3 (optional). Stopping a follow job on one stall also stops it on a false stall | stopped after two stall intervals; the caller restarts it; what a stopped follow leaves in `run.json` |
| 4 (optional). `last_snapshot_at` for a checkpoint run need not be `null` | the checkpoint file's modification time, marked as a file time |

Revision 4 adds what windflower measured or built on 2026-11-26 and passed on as findings, not a review. I checked
each against the code and the two result files at `main` 0d7cc19 by reading; I reran none of the measurements.
ibex's approval does not cover these additions.

| Finding | Done in revision 4 |
|---|---|
| 1. A Trainer given `bf16` runs its forward under autocast; a rebuilt model does not, so its logits differ (`scripts/step_export_check/RESULTS.md`) | `trainer_mixed_precision` in `run_status` and the `start_export` reply; the comparability table in section 2; `caveats` |
| 2. A different GPU model also changes the numbers, and the fingerprint check cannot see it | the same table; `trainer_gpu_unknown`; the GPU model name in the change table. `preflight` is described as what it is, a check of one machine against itself |
| 3. A shared network volume, reloaded before each read, carried every snapshot to a second machine | recorded under Open as the one tested route, with what it did not cover; a refresh hook on `probe --follow` in the change table |
| 4. `probe --full` intervenes on every head at the first and last snapshot and cannot be limited to groups | a refusal above a head count with `allow_large`; the groups option in the change table |
| 5. `watch(adaptive=…)` makes snapshots unevenly spaced (`scripts/watch_adaptive_check/RESULTS.md`) | the stall rule and `snapshot` re-read: no change needed; stated there, with when `adaptive.steps` is written |
| 6. `circuitreel checkpoint` refuses a checkpoint run and an unrecorded step, and warns on a quantised base | `start_export` refuses the unrecorded step before starting a job and carries the warning as a caveat |
| 7. `circuitreel swap` takes two steps of one run | named as a later job tool, not designed |

**Revision 5, 2026-11-26 (tangerine).** Five of the circuitreel changes were made in PR #6, reviewed by rosemary and
merged as `0ca4099`. One of them came out differently from revision 3, and the note above is changed to match.
ibex approved revision 3 and has not seen this revision.

| What changed | Why | Where in the note |
|---|---|---|
| `run_status` has `probe` (always `run.json`) and `probe_in_progress` (`run.live.json`), not one field that prefers the live file | ibex, on e209af2: a probe that stopped partway leaves its live file until the next probe, so preferring it would hide the last finished record while `verdicts` still read `run.json` | the `run_status` source table |
| A running probe writes its record to `run.live.json`; `run.json` is written once, finished, as before | rosemary's finding on PR #6: writing the live record to `run.json` let a second probe that failed replace a finished record with a partial one, beside the first probe's `answers.json` and `dashboard.html` | the `run_status` source table, the events table and its note on `probe_result`, what a stopped follow leaves, the list of writes, the change table |
| The first step of the order of work is built | `j-asefa/reel` at `8361459`: the index and the five read tools, ten tests against four run directories circuitreel wrote | not otherwise recorded here |
