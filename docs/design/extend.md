# Design: `reel extend` / `rentguard extend` (Live Limit Extensions)

**Status:** Approved design & v1 implementation (branched from `origin/main` `a217bc4`; incorporates review decisions 1–6).

**Scope (v1):** Running single-VM Hyperbolic rentals launched via `reel` (`max_hours`, `budget_usd`, `hang_minutes`), plus standalone `rentguard extend` for any `rentguard watch` process.

---

## 1. Problem & Critical Architectural Finding

Twice on 2026-12-09 a healthy Hyperbolic job was stopped by its own per-launch limit (a hang guard firing on a sparse logger; a judging launch a few minutes short of its 1-hour cap), even though both jobs were well inside the owner's ceilings (`~/.config/rentguard/config.json`: 180 min, $95/launch, $200 account total).

Today there is no supported way to adjust a running rental's limits, and **three** separate mechanisms enforce limits on a Hyperbolic launch — not just two:

| # | Enforcer | Source | What it enforces today |
|---|---|---|---|
| 1 | **`rentguard watch`** (external watchdog) | `packages/rentguard/src/rentguard/watch.py:483-494,614-622` | `cfg.max_seconds` (`rentguard_max_minutes(max_hours) * 60`), `cfg.budget_usd`, `cfg.hang_seconds` (`hang_minutes + 2 min`) |
| 2 | **`reel.hyperjob`** (local launch job) | `packages/reel/src/reel/hyperjob.py:475-478,602-604` | `plan["max_hours"]`, `plan["budget_usd"]`, `plan["hang_minutes"]` |
| 3 | **Remote GNU `timeout`** inside `~/reel_job.sh` | `packages/reel/src/reel/orchestrate.py:451-476` | `timeout <int(max_hours * 3600)> <cmd>` baked into `~/reel_job.sh` before launch |

**Why enforcer #3 matters:** If `reel extend` raised `rentguard` and `hyperjob` from `1.0 h` to `1.5 h` while `~/reel_job.sh` still wrapped the remote command in `timeout 3600`, GNU `timeout` on the GPU VM would still kill the remote job with exit 124 at 60 minutes.

**Fix for enforcer #3 (Hyperbolic launches going forward):**
- In `orchestrate._launch_hyperbolic()`, set the remote `timeout` to the owner's per-rental ceiling `limits.max_minutes * 60` from `~/.config/rentguard/config.json` (falling back to `int(max_hours * 3600)` when no `limits.max_minutes` ceiling is configured), and record `"remote_timeout_s"` in `launch-plan.json`.
- Safety is preserved: `hyperjob` still stops at `max_hours`, `rentguard` still backstops at `rentguard_max_minutes(max_hours)`, and even if both local processes die simultaneously, the remote workload still cannot outlive the owner's ceiling.
- **Trade-off (behaviour change):** Previously the node-side `timeout` stopped the remote process at `max_hours` even if both local enforcers were dead; after this change it stops it only at the owner's per-launch ceiling (`limits.max_minutes`). It was never a billing protection (a Hyperbolic VM never shuts itself down), and an unextended launch still ends at its own `max_hours` through `hyperjob` and `rentguard` unchanged.
- For any **legacy** Hyperbolic launch lacking `"remote_timeout_s"` in `launch-plan.json`, `reel extend` infers `remote_timeout_s = int(plan["max_hours"] * 3600)` and refuses to raise `--max-hours` past `remote_timeout_s / 3600` (while still permitting `--budget` and `--hang-minutes` adjustments if the watcher supports them).

---

## 2. Package Boundary & Interface

Per `docs/architecture.md`, `rentguard` owns watching a rental and enforcing owner ceilings, while `reel` owns launch records, orchestration, and calling `rentguard` via CLI. Therefore **`rentguard` gets its own `extend` subcommand, and `reel extend` calls it** (no new module in `packages/reel`; `tests/test_boundaries.py` stays green without changes).

### 2.1 `reel extend` (primary caller interface)

```bash
REEL_ALLOW_SPEND=1 reel extend <cluster> \
  [--max-hours H] [--budget B] [--hang-minutes M] \
  --reason "short explanation of why the limit is changing" \
  [--confirm-spend]
```

- **Target:** `<cluster>` (validated `[A-Za-z0-9-]{1,60}`, same as `reel terminate`), resolved strictly from the caller's own `REEL_STATE` (`index.db` + `$REEL_STATE/rented/<cluster>/`).
- **Absolute new limits (not increments):** `--max-hours` is total wall-clock hours from launch start, `--budget` is total USD cap from launch start, `--hang-minutes` is the new inactivity threshold in minutes. At least one of the three must be passed. Because values are absolute, repeating the exact same `reel extend` command is **idempotent** (returns exit `0` with `"idempotent": true` and does not consume another extension slot).
- **Required `--reason`:** non-empty string (`1..240` chars after strip) recorded in both `extensions.jsonl` / `launch.json` and `rentguard`'s `events.jsonl` / `watch.json`, and shown in `rentguard status` and `reel job`.
- **Spend confirmation (same as `reel launch`):** Any call that raises `--max-hours` or `--budget` requires **both** `REEL_ALLOW_SPEND=1` and `--confirm-spend` (without both, `reel extend` validates ceilings and returns `"applied": false` without changing anything). Lowering limits or adjusting `--hang-minutes` alone needs neither.
- **Output:** JSON on stdout matching `reel`'s other CLI verbs (`applied`, `idempotent`, `cluster`, `rental_id`, `old`, `new`, `effective`, `rentguard_applied`, `hyperjob_ack`, `ceilings`, `extension_count`, `reason`, and any warning/error). Exit `0` on full apply or idempotent no-op; exit `2` on validation/ceiling/ownership refusal (matching `cli.py:171`); exit `1` on watcher timeout, race with termination, or partial apply.

### 2.2 `rentguard extend` (standalone & called by `reel extend`)

```bash
rentguard extend (--dir <watch-dir> | --provider <p> --rental <id>) \
  [--max-minutes M] [--budget B] [--hang-minutes H] \
  --reason "..." [--wait-seconds 15] [--via reel]
```

- Resolves the watch directory, acquires `start.start_lock()`, validates ceilings and watcher liveness, writes `<watch-dir>/control.json`, nudges the watcher (`SIGUSR1` if same host), and waits up to `--wait-seconds` (default `15`) for `<watch-dir>/control.ack.json` matching `request_id`.
- Exit codes: `0` applied (or idempotent no-op), `7` refused by owner ceilings/limits (`LimitError`, matching `rentguard start`), `1` watcher not running / already terminating / legacy watcher / ack timeout / invalid arguments. Prints one JSON object to stdout.

---

## 3. Authority, Ceilings, Total-Budget Accounting, and Caps

All ceiling checks read `~/.config/rentguard/config.json` (or `$RENTGUARD_CONFIG`) read-only; agents never modify it. Checks run **both** in `reel extend` (fast fail before touching anything) **and** authoritatively inside `rentguard extend` under `start.start_lock()` (serializing against concurrent `rentguard start` and `rentguard extend` calls) **and** a third time inside the running watcher process itself when reading `control.json`.

### 3.1 Ceiling rules

1. **Per-rental time ceiling (`limits.max_minutes`):**
   - `reel extend` checks `new_max_hours * 60 <= limits.max_minutes` (and `0 < new_max_hours <= 72`, matching `orchestrate.py:573`) and `new_max_hours * 3600 <= remote_timeout_s`.
   - `reel extend` computes the watcher's backstop time limit with the existing `hyperjob.rentguard_max_minutes(new_max_hours)` (`round(new_max_hours * 60) + 5`, clamped to `limits.max_minutes`), so an exact-ceiling extension (e.g. `3.0 h` under a `180 min` ceiling) clamps to `180 min` rather than failing at `185 min`.
   - `rentguard extend` checks `new_max_minutes <= limits.max_minutes`.
2. **Per-rental budget ceiling (`limits.max_budget_usd`):**
   - `new_budget <= limits.max_budget_usd`.
   - **Rate consistency on raises:** If `new_max_hours > old_max_hours`, require `round(rate * new_max_hours, 2) <= new_budget` (same rule as `orchestrate.py:839`), so raising time without raising budget cannot immediately trip the budget stop. Lowering `--budget` below `rate * max_hours` is allowed (tighter limit wins).
3. **Account total budget ceiling (`limits.total_budget_usd`) including prior spend:**
   - Inside `start.start_lock()`, `rentguard extend` enumerates all *other* running watches via `start.active()`:
     ```
     other_committed = sum(w["budget_usd"] or 0.0 for w in active() if w["directory"] != str(watch_dir))
     ```
   - For **this** rental, compute its already-incurred spend from `watch.json`:
     ```
     elapsed_s = state.elapsed() + max(0.0, d["started"] - d["billed_from"])
     already_spent_usd = (d["rate"] * elapsed_s / 3600.0) if d["rate"] is not None else 0.0
     this_commitment = max(new_budget, already_spent_usd)
     ```
   - Require `other_committed + this_commitment <= limits.total_budget_usd`.
   - Because `new_budget` is an **absolute** total budget from rental start (not an increment on top of prior spend), `max(new_budget, already_spent_usd)` includes all prior spend without double-counting and prevents lowering `new_budget` below `already_spent_usd` from hiding spend already incurred against the account total.
   - If `REEL_SESSION_BUDGET_USD` is set in `reel`'s environment, `reel extend` also checks `within_session_budget` with this launch's old commitment replaced by `max(new_budget, round(rate * new_max_hours, 2), already_spent_usd)`.
4. **Lowering limits:**
   - Lowering `max_hours`, `budget`, or `hang_minutes` is allowed (needs neither `REEL_ALLOW_SPEND=1` nor `--confirm-spend`), **except** that `max_hours` and `budget` **cannot be lowered to or below what has already elapsed or been spent** — such requests are refused cleanly rather than terminating a rental by side effect (use `reel terminate` to stop a running rental).
5. **Hang-guard rules (`--hang-minutes`):**
   - Must be finite, `> 0`, and `<= min(MAX_HANG_MINUTES, new_max_minutes)` where **`MAX_HANG_MINUTES = 120.0`** (2 hours). Capping hang-guard at 120 minutes prevents effectively disabling hang detection on a 3-hour launch while comfortably accommodating long sparse-logging jobs.
   - `reel` enforces `new_hang_minutes` locally and passes `min(MAX_HANG_MINUTES, rg_max_minutes, new_hang_minutes + 2.0)` to `rentguard`, preserving the 2-minute margin whenever below the cap.
   - Cannot be cleared to `None`/`0` once set; if enabling hang guard on a watch that was started without `--hang-minutes`, require that `follow` or `progress_path` is already active on the watch (matching `watch.py:101`).
6. **Extension cap & required reason:**
   - **Cap:** At most **`MAX_EXTENSIONS_PER_RENTAL = 3`** raising extensions per rental (enforced in `watch.json["extensions"]` and `extensions.jsonl`). Idempotent repeats and purely tightening (lowering-only) adjustments do not consume a slot.
   - **Why cap at 3 + require `--reason`:** Prevents an agent loop from silently drip-extending a wedged or poorly sized job indefinitely, while leaving comfortable headroom (e.g. one hang-guard adjustment + two time/budget adjustments) for genuine mis-estimates. Requiring `--reason` makes every extension self-explanatory during post-run review.

---

## 4. Coordinating Both Enforcers Atomically Enough (Zero Unwatched Window)

### 4.1 No restart-in-place

The watcher is **never** restarted to apply new limits. Restarting would create a gap where no process holds `watch.lock`, drop active SSH log streams (`gpu.log` and `--follow`), and collide with `State`'s resume invariants.

### 4.2 Watcher control protocol (`rentguard`)

1. **Control file + ack file in `<watch_dir>`:**
   - `rentguard extend` acquires `start.start_lock()`, checks ceilings and liveness, and atomically writes (`write .tmp -> fsync -> os.replace`) `<watch_dir>/control.json`:
     ```json
     {
       "schema": "rentguard.control/v1",
       "request_id": "ext-8c1f2a...",
       "requested_at": 1796000000.0,
       "requested_by": {"uid": 1000, "user": "alice", "pid": 12345, "via": "reel"},
       "reason": "judging 85% done at 52m, needs 25m more",
       "policy": {"max_seconds": 5400.0, "budget_usd": 12.0, "hang_seconds": 1920.0},
       "ceilings": {
         "max_minutes": 180.0, "max_budget_usd": 95.0, "total_budget_usd": 200.0,
         "committed_other_usd": 20.0, "already_spent_usd": 4.12
       }
     }
     ```
   - `rentguard extend` sends `SIGUSR1` to `status.json["watcher_pid"]` (only after verifying `watcher_host == socket.gethostname()` and `process_token(pid) == watcher_token`) to wake the watcher immediately.
2. **Inside `watch.py`:**
   - Replace `time.sleep(delay)` (`watch.py:638`) with an interruptible `wake_event.wait(min(delay, 2.0))`, where a `SIGUSR1` handler calls `wake_event.set()`. Thus `control.json` is processed in `< 1 s` when `SIGUSR1` fires and within `≤ 2 s` even without signals (e.g. unit tests or cross-permission edge cases).
   - At the top of every poll iteration (before `limit()`) and on wakeup, `_apply_control()` checks `<watch_dir>/control.json`:
     - If `request_id` was already processed (`d.get("last_control_id") == request_id`), ignore.
     - If `d["pending"] is not None` or `d["finished"]`: reject (write `control.ack.json` with `status: "rejected", reason: "already terminating/ended"`, append `extend_rejected` event).
     - Re-validate `control.json` against `config.load()["limits"]` (per-rental `max_minutes`, `max_budget_usd`, finite positive numbers, `terminate` unchanged, `hang_seconds` not cleared to `None`, `raising_count < 3`). If invalid: reject with `extend_rejected` and leave old limits untouched.
     - On acceptance:
       1. Save `d.setdefault("initial_policy", dict(d["policy"]))` on first extension.
       2. Update in-memory `cfg.max_seconds`, `cfg.budget_usd`, `cfg.hang_seconds` and `d["policy"]`, update `d["last_control_id"] = request_id`, append audit entry to `d["extensions"]`, call `state.save()`.
       3. Append `{"event": "extended", ...}` to `events.jsonl`.
       4. Call `publish("watching")` (writes updated `effective_limits` and `last_control_id` into `status.json`).
       5. Atomically write `<watch_dir>/control.ack.json` (`status: "applied"`, `old`, `new`, `effective`).
3. **Preserving extensions across `systemd` crash-restart (`state.py:128`):**
   - Today `State.__init__()` rejects resume if CLI `policy != d["policy"]`. If `systemd` restarts a crashed watcher with its original unit `argv` *after* an extension was applied, `state.py` would otherwise crash in a loop.
   - Fix: when `d.get("extensions")` is non-empty and `d.get("initial_policy") == policy`, allow resume and **load the extended `max_seconds`, `budget_usd`, `hang_seconds` from `d["policy"]`** back into `cfg` (logged as `"resuming with extended limits"`). Arbitrary mismatched CLI flags still fail closed.

### 4.3 Launch-job control protocol (`reel.hyperjob`)

`hyperjob.py` rewrites `<local_run_dir>/launch.json` every poll (`hyperjob.py:449-452`). To avoid read-modify-write clobbering between `reel extend` and `hyperjob.py`:
- `reel extend` acquires `<local_run_dir>/extend.lock` and atomically writes `<local_run_dir>/limits.json` (`request_id`, `max_hours`, `budget_usd`, `hang_minutes`, `updated_at`) and appends the audit row to `<local_run_dir>/extensions.jsonl`.
- `hyperjob.py` reads `limits.json` on every `over()` call (and slices its `time.sleep(every)` into `≤ 2 s` increments or wakes on `SIGUSR1`), updates its local `max_hours`, `budget_usd`, `hang_s`, and mirrors `max_hours`, `budget_usd`, `hang_minutes`, `original_limits`, `extension_count`, `last_extend_id`, and `extensions` into `launch.json`.

### 4.4 Apply order & partial-failure invariant ("tighter limit wins, caller is told")

- **Whenever any limit is raised (including mixed raise + lower):**
  1. Call `rentguard extend` **first** and wait for `control.ack.json` (`status == "applied"`).
  2. If `rentguard extend` fails, is refused, or times out: **do not write `limits.json` or `extensions.jsonl`**. Both enforcers keep the old limits; `reel extend` exits non-zero explaining why.
  3. Only after `rentguard` acks `applied`, atomically write `limits.json` + `extensions.jsonl` and wait up to `5 s` for `launch.json["last_extend_id"] == request_id`.
  4. If writing `limits.json` fails or `hyperjob` does not acknowledge within `5 s` (e.g. `hyperjob` hung or died): `rentguard` has the new limit (`<= ceiling`), `hyperjob` still has the old **tighter** limit (or is gone, leaving `rentguard` watching at the new ceiling-checked limit), and `reel extend` exits non-zero reporting `rentguard_applied: true, hyperjob_ack: false` and the effective tighter limits.
- **Whenever all changed limits are lowered (`new <= old`):**
  - Apply to `rentguard extend` AND `limits.json`. If either fails to acknowledge, whichever side applied enforces the tighter (lower) limit; `reel extend` exits non-zero reporting per-enforcer status.
- **Invariant:** There is never a state where a rental has no effective limit, exceeds owner ceilings, or is unwatched.

---

## 5. Race With Termination

An extend that arrives while termination is already starting or in progress must fail cleanly and never mask or undo termination:

1. **Pre-check in `reel extend`:** Refuse immediately if `launch.json` has `ended_unix is not None`, `ending is not None`, or `state not in ("launching", "training")`; if `jobs.resolve()` shows the `hyperjob` process is not alive; or if `status.json` has `phase != "watching"` or `status.watcher(row) != "running"`.
2. **Pre-check in `rentguard extend` (under `start.start_lock()`):** Refuse immediately if `watch.json` has `d["pending"] is not None` or `d["finished"] is True`, or `status.json` has `phase != "watching"` or `watcher != "running"`.
3. **Closing the `_pre_terminate_sync` window in `watch.py:644-652`:** Today `watch.py` runs `_pre_terminate_sync` (up to 300 s) *before* persisting `d["pending"] = outcome` and publishing `phase = "confirming shutdown"`. Fix: persist `d["pending"] = d["pending"] or outcome; state.save(); publish("confirming shutdown")` **before** calling `_pre_terminate_sync`, and guard `_pre_terminate_sync` with `not d["requested"]`. Behaviour change on crash-restart: if a watcher crashes and restarts *after* termination was already requested (`d["requested"] == True`), it skips running a redundant pre-terminate sync and proceeds straight to `_confirm()` to confirm termination without dispatching a second terminate request.
4. **Loop-exit rejection in `watch.py`:** Once the watcher breaks out of its `while True:` loop with a termination `outcome`, it never applies `control.json`. If an unprocessed `control.json` is present when entering shutdown or `finally:`, it writes `control.ack.json` with `status: "rejected", reason: f"rental is already terminating ({outcome})"`.
5. **Fast failure in `rentguard extend`'s wait loop:** While polling for `control.ack.json`, `rentguard extend` also checks `status.json` every `0.2 s`; if `phase != "watching"` or `watcher != "running"`, it stops waiting immediately and returns exit `1` with `"watcher is already terminating/ended; extension not applied"`.

---

## 6. Audit Record & Visibility

| File / Command | What is recorded / displayed |
|---|---|
| `<watch_dir>/events.jsonl` | `{"event": "extended", "at", "request_id", "old", "new", "requested_by", "reason", "ceilings"}` (and `"extend_rejected"` on watcher rejection) |
| `<watch_dir>/watch.json` | Updated `policy`, preserved `initial_policy`, `last_control_id`, and `extensions: [...]` list |
| `<watch_dir>/status.json` | Optional fields (backwards-compatible with `rentguard.status/v1`): `effective_limits: {max_seconds, budget_usd, hang_seconds}`, `extension_count`, `last_control_id`, `control_supported: true` |
| `<watch_dir>/summary.json` & `summary-redacted.md` | Extension count and final effective limits (timestamps, old/new limits, reason; no credentials/hosts) |
| `rentguard status` | Adds current effective limits on active rows: e.g. `limits 90m / $12.00 / hang 32m (extended 1x)` |
| `$REEL_STATE/rented/<cluster>/limits.json` | Latest effective `{request_id, max_hours, budget_usd, hang_minutes, updated_at}` |
| `$REEL_STATE/rented/<cluster>/extensions.jsonl` | Append-only audit log of every `reel extend` attempt (`at`, `request_id`, `old`, `new`, `requested_by`, `reason`, `ceilings`, `rentguard_applied`, `hyperjob_ack`) |
| `$REEL_STATE/rented/<cluster>/launch.json` | Current `max_hours`, `budget_usd`, `hang_minutes`, `original_limits`, `extension_count`, `last_extend_id`, `extensions` (written by `hyperjob.py` from `limits.json`/`extensions.jsonl`) |
| `reel job <id>` | Adds optional `effective_limits` (current `max_hours`, `budget_usd`, `hang_minutes`, `extension_count`, `original_limits`) populated from `launch.json` + `limits.json` for launch jobs |

---

## 7. Scope & Other Providers

- **v1 (implemented first):** Single-VM Hyperbolic launches (`backend == "hyperbolic"`, no `plan["follow"]`). Includes `--max-hours`, `--budget`, and `--hang-minutes`. Hyperbolic plans with a follower VM (`plan.get("follow")`) are refused cleanly in v1 (extending a follower requires proportional budget splitting and coordinating a third watcher; defer until needed).
- **Deferred (not in v1):**
  - **Lambda (`launchjob.py` + `rentguard attach`):** Requires (a) setting `task.yaml`'s `timeout` to ceiling `limits.max_minutes * 60` (same fix as Hyperbolic), (b) reading `<local_run_dir>/limits.json` in `launchjob.over()`, and (c) requiring `status["rentguard"] == "watching"` before calling `rentguard extend --dir <rentguard_watch_dir>`. Straightforward follow-up once Hyperbolic is validated.
  - **Modal (`modaljob.py`):** Modal compiles `function_timeout_s` into `@app.function(timeout=TIMEOUT)` at startup (`orchestrate.py:970`); a running container's server-side timeout cannot be raised mid-flight without launching at ceiling timeout. Deferred.
  - **Slurm (`plan.get("infra")`):** Not a cloud rental (`usd_per_hour = 0`, no `rentguard`); Slurm `sbatch --time` cannot be raised by non-admin users. Out of scope.
  - **Non-guarded SkyPilot clouds (AWS/GCP):** No `rentguard` watcher; relies on `timeout` + `launchjob` + autodown. Deferred.

---

## 8. What `extend` Must Not Become

1. **Not a way to disable the watcher or hang guard:**
   - Only finite positive numbers are accepted for `max_minutes`, `budget`, and `hang_minutes`. `0`, negative, `NaN`, `inf`, `"off"`, or clearing `hang_minutes` to `None` are rejected in `reel`, `rentguard extend`, and the watcher itself.
   - `terminate` is never writable via `control.json`.
   - `reel extend` never stops, kills, or restarts the watcher.
2. **Not a way to act on another agent's rental:**
   - `reel extend` only accepts a `<cluster>` that maps to an active `"launch"` job in the caller's own `REEL_STATE/index.db` (`run_dir == $REEL_STATE/rented/<cluster>`), verifies the launch directory is owned by `os.getuid()`, and verifies `launch.json["rentguard_rental_id"]` matches `watch.json["identity"]["rental"]`. It never accepts an arbitrary rental ID or watch directory path.
   - `reel launch` records `"launched_by": {"uid", "user", "owner": os.environ.get("REEL_OWNER") or os.environ.get("LOOP_AGENT")}` in `launch-plan.json` / `launch.json`; when `owner` is set on the launch record, `reel extend` requires the caller's `REEL_OWNER`/`LOOP_AGENT` to match.
   - **Plain limitation on a shared single-UID VM:** When multiple agents run as the same UNIX user (e.g. `alice`) and share the default `REEL_STATE` (`~/.local/state/reel`) without `REEL_OWNER`/`LOOP_AGENT`, OS permissions alone cannot separate them. Full isolation requires distinct `REEL_STATE` directories (or distinct OS users) per agent.
3. **Not a retry or relaunch mechanism:**
   - `reel extend` has no code path to call `hyperjob.rent()`, `POST /v2/on-demand/rentals`, `rentguard start`, or SSH job startup. Any ended, failed, or dead launch is refused with a pointer to `reel relaunch` or a fresh `reel launch`.

---

## 9. Upgrade Compatibility (`3a8f5a7` Pinned Install vs New `reel`)

The pinned install on this machine is currently `3a8f5a7` (predating both the fail-closed fix and `extend`); reinstall waits for `rentguard status` to show zero active watchers. Even so, an old watcher and a new `reel` can meet if someone runs `./install.sh --force` during an active rental or runs a dev-checkout `reel` against a rental watched by `3a8f5a7`.

What happens in every cross-version combination:

| Combination | Behavior |
|---|---|
| **New `reel extend` + old `3a8f5a7` `rentguard` binary** | `reel extend` runs `<rg> extend --help` first (or invokes `extend`); `3a8f5a7` exits non-zero (unknown subcommand). `reel extend` refuses cleanly **before** modifying `limits.json`. Old limits stay in force on both sides. |
| **New `reel extend` + new `rentguard extend` binary + live `3a8f5a7` watcher process** | `3a8f5a7`'s `status.json` does not have `"control_supported": true`. `rentguard extend` fails immediately (no 15 s wait) naming the legacy watcher PID and version gap; `reel extend` does not touch `limits.json`. Old limits stay in force on both sides. |
| **New `reel extend` + legacy Hyperbolic launch (no `remote_timeout_s` in `launch-plan.json`)** | `reel extend` infers `remote_timeout_s = int(plan["max_hours"] * 3600)` and refuses to raise `--max-hours` past that hard cap (since `~/reel_job.sh`'s `timeout` cannot be changed). |
| **Old `3a8f5a7` `rentguard status` reading new watcher's `status.json`** | `3a8f5a7`'s `status.validate()` (`status.py:75-114`) ignores unknown top-level keys, so adding optional `effective_limits`, `extension_count`, `last_control_id`, and `control_supported` to `rentguard.status/v1` is backwards-compatible. |

---

## 10. Boundary Tests & Documentation Plan

All tests run locally on CPU using existing fake providers/SSH/watchers in `packages/rentguard/tests/` and `packages/reel/tests/` (zero real rentals):

1. **Extend within ceilings moves all deadlines (`test_hyperbolic.py` + `packages/rentguard/tests/`):**
   - Launch with `max_hours=0.5, budget_usd=5, hang_minutes=10` under ceilings `180 min / $95 / $200`; assert `~/reel_job.sh` uses `timeout 10800` (ceiling) and `launch-plan.json` records `remote_timeout_s == 10800`.
   - Call `reel extend` raising `max_hours`, `budget`, and `hang_minutes`; verify `watch.json`, `events.jsonl`, `status.json`, `control.ack.json`, `limits.json`, `extensions.jsonl`, and `launch.json` all update, `rentguard status` and `reel job` display the new limits, and the job runs past the old deadline and stops at the new one.
   - Repeat identical `reel extend`; assert `idempotent: true` and `extension_count` unchanged.
   - Lower a limit within ceilings; assert it succeeds and terminates at the lowered limit.
2. **Over-ceiling & policy refusals leave nothing changed:**
   - Raising past `limits.max_minutes`, `limits.max_budget_usd`, `limits.total_budget_usd`, or `REEL_SESSION_BUDGET_USD` fails non-zero; `watch.json`, `limits.json`, and `launch.json` are untouched.
   - Missing `--reason`, `--hang-minutes 0`, raising past `remote_timeout_s` on a legacy plan, raising without `REEL_ALLOW_SPEND=1`, and a 4th raising extension (`> MAX_EXTENSIONS_PER_RENTAL`) are all refused with nothing changed.
   - Direct hand-crafted over-ceiling `control.json` is rejected by the watcher itself (`extend_rejected` event, old limits retained).
3. **Total-budget accounting includes prior spend:**
   - Two live watches under `total_budget_usd = 50`: Watch A at `$40`, Watch B at `$8` with `$10` already spent (or `$6` spent): extending Watch B to `$15` fails (`40 + 15 > 50`); lowering Watch B to `$5` when `$8` is already spent counts `$8` (`max(new_budget, already_spent)`), never `$5`, against the total ceiling.
4. **Race with termination fails cleanly:**
   - Extend while watcher has `d["pending"] != None` (including mid-`_pre_terminate_sync`) or `phase == "ended"` -> fails non-zero with `"already terminating/ended"`, `limits.json` unchanged, termination finishes normally.
5. **Unresponsive / legacy watcher leaves old limit in force and tells caller:**
   - Fake watcher lacking `control_supported` or ignoring `control.json` (never writing `control.ack.json`) -> `rentguard extend` fails cleanly, `reel extend` does not update `limits.json`, old limits stay active, and error output names the cause.
   - Partial-apply test: watcher acks while `hyperjob` ignores `limits.json` -> `reel extend` exits non-zero reporting `rentguard_applied: true, hyperjob_ack: false` and `hyperjob` still terminates at the tighter old limit.
6. **Crash-restart after extension (`state.py`):**
   - After an extension is applied, restarting `watch()` with the original CLI `argv` succeeds and retains the extended limits from `watch.json`.
7. **Ownership & non-relaunch:**
   - Unknown cluster, ended cluster, cluster from another `REEL_STATE`, or mismatched `REEL_OWNER` -> refused with zero provider POSTs (`posts == 0`).
8. **Documentation (`docs/hyperbolic-quickstart.md`):**
   - Add a short section on `reel extend` covering syntax, ceilings/3-extension cap/required reason, and explicit operational advice: **size `--max-hours`, `--budget`, and `--hang-minutes` from a measured pilot/canary rate first, and treat `reel extend` as the exception when a healthy run is slightly short — not a substitute for sizing.**
