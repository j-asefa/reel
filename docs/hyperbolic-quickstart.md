# Hyperbolic GPU Quickstart (`reel` + `rentguard`)

One shared path for Hyperbolic on-demand rentals. **Do not write a per-study launcher, watcher, or node bootstrap script.** A study supplies only its package pins, upload list, command, and caps.

## 1. Commands & credentials on this VM

Run `./install.sh` (or `./install.sh --pin <commit>`, with `--providers` for SkyPilot/Modal) from `~/projects/reel` to install a **pinned** non-editable copy of `circuitreel`, `rentguard`, and `reel` into `~/.reel` (`REEL_HOME`), record `$REEL_HOME/INSTALLED`, and link both `reel` and `rentguard` into `~/.local/bin` (`REEL_BIN`, on default `PATH`). Default mode pins `HEAD` so edits or branch switches in a shared checkout cannot change live commands under running rentals (note: `--pin` pins our three packages only, not third-party dependencies, which resolve fresh on each install); pass `--editable` only on a private development checkout.

- **Hyperbolic API token** (resolved in this order by both `reel` and `rentguard`; never printed or committed):
  1. Explicit `--env-file <path>` (in `rentguard`; fails loudly if missing)
  2. `HYPERBOLIC_API_TOKEN` or `HYPERBOLIC_API_KEY` environment variable
  3. `$HYPERBOLIC_ENV` file
  4. `~/.config/rentguard/hyperbolic.env` (`mode 600`, `HYPERBOLIC_API_TOKEN=...`)
  5. `~/.hyperbolic/api_key` (`mode 600`, bare token)
- **SSH key**: `~/.ssh/hyperbolic_ed25519` (and `.pub`, registered on the Hyperbolic account; override with `REEL_HYPERBOLIC_KEY` for `reel` or `--key` for `rentguard`).
- **Owner spend ceilings**: `~/.config/rentguard/config.json` (`limits.max_budget_usd`, `limits.max_minutes`, `limits.total_budget_usd`). `reel launch` checks these **before renting** and refuses over-ceiling plans without spending anything. Only the owner may raise ceilings in that file.
- **Check setup & installed commit (free)**:
  ```bash
  rentguard --version
  reel doctor --deep
  ```

Do not prepend other virtual environments (such as `~/.venvs/sky/bin`) to `PATH` to find helper tools; set `REEL_SKY` or `REEL_RENTGUARD` instead so stale binaries on `PATH` cannot shadow the pinned install. `reel` resolves `rentguard` in the order `REEL_RENTGUARD`, then the copy belonging to the running `reel` installation, and `PATH` only as a last resort (with a warning). Before spending anything, `reel` verifies that the resolved `rentguard` accepts every flag the launch requires, and if the guard is missing or incompatible it refuses to rent — naming the binary, missing flags, and fix (re-run `./install.sh --pin origin/main` or point `REEL_RENTGUARD` at a compatible binary). If a watcher fails to reach `watching` after renting (or fails to attach within 3 minutes on Lambda), `reel` terminates the rental immediately without leaving it running unwatched. Note that if a Hyperbolic watcher dies part-way through an already-running job, `reel` does not detect that today; in that case `reel`'s own launch job still enforces `--max-hours`, `--budget`, `--hang-minutes`, and teardown on normal exit or `reel terminate`, while the independent out-of-process watcher backstop is no longer active.

## 2. Worked two-stage example (preflight gate -> 8x GPU main run)

Studies are gated stages: run one `reel launch` per stage, write a stage marker into `$REEL_RUN_DIR`, inspect the gate result locally, and only then launch the main stage. Every `reel launch` without `--confirm-spend` (or without `REEL_ALLOW_SPEND=1`) is a free dry-run plan.

**Pre-launch smoke test (`--smoke`):** Every `reel launch --script` run stages your exact upload bundle (code/small files copied, `>= 1 MiB` data files zero-copy linked) into an ephemeral directory and runs an isolated preflight check before renting — on dry-run and real launches alike. A mandatory import-only check always verifies your entry script's imports (and `.sh`-invoked Python scripts) against the staged bundle and your declared `--requirements`/`--pin` packages. In addition, pass `--smoke "<cmd>"` to execute a fast local check inside the staged bundle with `PYTHONPATH` restricted to the bundle, `CUDA_VISIBLE_DEVICES=""`, `HF_HUB_OFFLINE=1`, secrets scrubbed, and import-escape auditing active; keep smoke tests to a few seconds using a tiny synthetic in-memory model (e.g., 2-layer config + PEFT on CPU; default timeout is **30 s**, hard cap **120 s** — heavy CPU validation belongs on dedicated CPU host, not in `--smoke`). A smoke test must execute the job's real entry point on tiny inputs, not only its helper functions, so entry-script wiring, config keys, and CLI paths are actually exercised. If a job cannot be smoke-tested locally (e.g., a pure-CUDA kernel or a check already run on dedicated CPU host), opt out explicitly with `--no-smoke --no-smoke-reason "<why>"` (recorded in `launch-plan.json` and `launch.json`; the mandatory import-only check still runs, and `--skip-preflight` cannot bypass staged import or smoke failures).

### Stage 1: Preflight gate (1x H100, `.sh` or `.py`, study pins, staged inputs)
Pass `'$REEL_RUN_DIR'` in **single quotes** after `--` (so your local shell does not expand it to empty; `reel` expands the literal `$REEL_RUN_DIR` on the remote node), or read `os.environ["REEL_RUN_DIR"]` / `"$REEL_RUN_DIR"` inside your script directly.

```bash
# Dry-run plan (free):
reel launch my-study-g0 --cloud hyperbolic --gpu H100:1 \
  --max-hours 0.5 --budget 3 --hang-minutes 15 \
  --script packages/circuitreel/scripts/my_study/gate.sh \
  --requirements packages/circuitreel/scripts/my_study/pins.txt \
  --upload packages/circuitreel/scripts/my_study/refs:refs \
  --pass-env HF_TOKEN -- --out '$REEL_RUN_DIR'

# Rent and run (requires both REEL_ALLOW_SPEND=1 and --confirm-spend):
REEL_ALLOW_SPEND=1 reel launch my-study-g0 --cloud hyperbolic --gpu H100:1 \
  --max-hours 0.5 --budget 3 --hang-minutes 15 \
  --script packages/circuitreel/scripts/my_study/gate.sh \
  --requirements packages/circuitreel/scripts/my_study/pins.txt \
  --upload packages/circuitreel/scripts/my_study/refs:refs \
  --pass-env HF_TOKEN --confirm-spend -- --out '$REEL_RUN_DIR'
```
What `reel` + `rentguard` do automatically:
- Rent at most once by label, parse `user@host:port` (including non-22 ports), wait for SSH with per-rental `known_hosts`.
- Bootstrap a clean venv (waits on `apt` locks with `DPkg::Lock::Timeout=600`, checks `ensurepip`/`venv`, installs exact pins fail-fast, writes `$REEL_RUN_DIR/pip-freeze.txt`, checks GPU count/model).
- Wrap the job in an `EXIT` trap that **always** writes `$REEL_RUN_DIR/DRIVER_END` and `$REEL_RUN_DIR/DONE` (with the exact exit code, even on early setup abort).
- Attach `rentguard start --provider hyperbolic` (clamped to `config.json` `max_minutes`, with `--active-boot-grace 600`, `--hang-minutes`, and `--sync-source ~/reel_run --sync-out <launch_dir>` so partial outputs are rsynced **before** termination on cap, hang, or failure).
- Write `launch-redacted.log` (and `rentguard`'s `watch-redacted.log` + `summary-redacted.md`) with rental ID, host/IP, port, key path, and `$HOME` scrubbed.
- Terminate strictly by `rental_id` and verify that ID is gone. (Note: Hyperbolic's `not_listed` post-terminate confirmation path is covered by unit tests only; in live smoke testing Hyperbolic's per-id endpoint returned `"terminated"` directly.)

Check status and inspect the gate marker (`<run_dir>/g0.DONE` and `<run_dir>/DONE`):
```bash
reel job my-study-g0          # job state, run_dir, exit code, log tail
rentguard status              # live spend and per-GPU telemetry
```

### Stage 2: Main 8x H200 multi-GPU worker run + merge (only after Stage 1 gate passes)
```bash
REEL_ALLOW_SPEND=1 reel launch my-study-main --cloud hyperbolic --gpu H200:8 \
  --max-hours 2.0 --budget 80 --hang-minutes 30 \
  --script packages/circuitreel/scripts/my_study/run_main.py \
  --requirements packages/circuitreel/scripts/my_study/pins.txt \
  --pin sentencepiece==0.2.3 \
  --upload packages/circuitreel/scripts/my_study/refs:refs \
  --workers 8 --merge-arg --merge --merge-arg '{workers}' --merge-arg '$REEL_RUN_DIR' \
  --pass-env HF_TOKEN --confirm-spend \
  -- --worker '{worker}/{workers}' --out '$REEL_RUN_DIR'
```
`--workers 8` launches `CUDA_VISIBLE_DEVICES=0..7` writing `$REEL_RUN_DIR/worker-0.log`..`worker-7.log`, and runs the `--merge-arg` invocation (`merge.log`) only when all workers exit 0. On the first observed worker failure, Reel sends TERM to the outstanding worker process groups, sends KILL after one second to stop any survivors, reaps the worker wrappers and returns the failure status. This also covers a higher rank failing while another rank is blocked in a collective.

## 3. Extending a running Hyperbolic rental (`reel extend`)

Size `--max-hours`, `--budget`, and `--hang-minutes` from a measured pilot or canary throughput rate first, and treat `reel extend` as the exception when a healthy run turns out to be slightly short — never as a substitute for sizing.

```bash
# Preview a raise (free dry-run; validates ceilings, touches nothing):
reel extend <cluster-name> --max-hours 1.5 --budget 12 --hang-minutes 30 \
  --reason "judging 85% done at 52m, needs 25m more"

# Apply a raise (same spend gate as launch: REEL_ALLOW_SPEND=1 and --confirm-spend):
REEL_ALLOW_SPEND=1 reel extend <cluster-name> --max-hours 1.5 --budget 12 --hang-minutes 30 \
  --reason "judging 85% done at 52m, needs 25m more" --confirm-spend

# Lowering a limit (or adjusting --hang-minutes alone) needs neither REEL_ALLOW_SPEND=1 nor --confirm-spend:
reel extend <cluster-name> --hang-minutes 45 --reason "sparse logging during merge phase"
```

Rules and bounds:
- **Absolute limits & idempotency:** `--max-hours`, `--budget`, and `--hang-minutes` are absolute new limits from launch start (not increments), so repeating the same command is a safe no-op. `--reason` is required and shown in both `rentguard status` and `reel job <id>`.
- **Owner ceilings & caps:** Checked against `~/.config/rentguard/config.json` (per-rental minutes/budget, account total budget including already-incurred spend, and `REEL_SESSION_BUDGET_USD`). At most **3 raising extensions** per rental; `--hang-minutes` must be positive and at most `min(120, max_hours * 60)`; time and budget cannot be lowered to or below already-elapsed time or already-spent cost (use `reel terminate` to stop a running rental).
- **Tighter limit wins & node-side timeout:** On any raise, `rentguard` must acknowledge the new limits before `reel`'s launch job moves; if either enforcer fails to acknowledge, the tighter limit stays in force and `reel extend` exits non-zero. To let `reel extend` raise `--max-hours` cleanly, Hyperbolic's node-side GNU `timeout` wrapper is set at launch to the owner's per-rental ceiling (`limits.max_minutes`) as a last-resort bound (`remote_timeout_s` in `launch-plan.json`) rather than the initial `max_hours` — an unextended launch still ends at its own `max_hours` through `reel`'s launch job and `rentguard`.
- **Ownership:** `reel extend` accepts only clusters recorded as live launch jobs in the caller's own `REEL_STATE` (and matching `REEL_OWNER`/`LOOP_AGENT` when set); on a single shared-UID VM where multiple agents share the default `REEL_STATE` without distinct `REEL_OWNER` tags, OS permissions alone cannot separate them.

## 4. Manual stop, standalone `rentguard`, and redacted reports

```bash
# Stop a reel-launched cluster cleanly (terminates by its rental ID and syncs final logs):
reel terminate <cluster-name>

# Standalone rentguard on an already-rented Hyperbolic VM (explicit --budget and --max-minutes required on H100/H200):
rentguard start --provider hyperbolic --rental <RENTAL_ID> --key ~/.ssh/hyperbolic_ed25519 \
  --budget 40 --max-minutes 120 --hang-minutes 30 --progress-path ~/out \
  --sync-source ~/out --sync-out ./local_out --active-boot-grace 600 \
  --follow '~/out/driver.log' --notify '<command that reaches your agent harness>'

# Verified clean collection + per-ID termination (SHA-256 checked):
rentguard finish --provider hyperbolic --rental <RENTAL_ID> --key ~/.ssh/hyperbolic_ed25519 \
  --source ~/out --require stage1.DONE --require stage2.DONE --out ./collected

# Shareable redacted summary (no rental ID, IP/host, port, key path, or $HOME):
rentguard report --redact <watch-dir>
```

Watch exit codes: `0` ended normally, `2` SSH unreachable, `3` termination not confirmed, `4` time limit, `5` budget, `6` GPUs idle, `7` `start` refused by owner limits, `8` hang (no log or file progress), `9` `boot_ssh_unreachable` (SSH never came up after rental became active), `130` interrupted.

## 5. Upgrading the machine

Pinned installs upgrade only when you explicitly re-run the installer (`--pin` pins our three packages only; third-party dependencies resolve fresh on each install). Run the installer from the persistent checkout (`~/projects/reel`), not a temporary agent worktree, because `repo=` in `$REEL_HOME/INSTALLED` is what `reel doctor` checks `origin/main` against:

1. Check that no rentals are currently being watched (`install.sh` also refuses to overwrite an existing `$REEL_HOME/venv` while `rentguard status` shows a running watcher unless `--force` is passed, because reinstalling under a live watcher can break its lazy imports):
   ```bash
   rentguard status
   ```
2. From `~/projects/reel`, fetch and re-run the installer at the target commit (add `--providers` if SkyPilot/Modal are installed):
   ```bash
   cd ~/projects/reel
   git fetch origin main
   ./install.sh --pin origin/main
   ```
3. Verify the installed commit and health:
   ```bash
   rentguard --version
   reel doctor
   ```

## 6. Not yet supported (deferred)

- `--region`, `--out`, `--wait`, `--upload-only` on `reel launch` (outputs currently sync to `~/.local/state/reel/rented/<cluster>`; inspect path via `reel job <request_id>`).
- `--stage NAME:CMD` multi-stage orchestration inside a single rental (kept out because study gates require a decision between launches; might be worth adding later only for fixed non-gated pipelines).
- Passing the new arbitrary-script flags through the `reel mcp` tool schema (use the `reel launch` CLI for now).
