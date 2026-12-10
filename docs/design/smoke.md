# Design: Staged Pre-Launch Smoke Test (`reel launch --smoke`)

**Status:** Design proposal for review (branched from `origin/main` `8885137`; no code changes or rentals yet).

**Scope:** Local preflight verification of the exact staged upload bundle before `reel launch` rents a machine (Hyperbolic, SkyPilot/Lambda, Modal, Slurm), plus a read-only diagnostic report on unmanaged dev-venv `rentguard` resolution (§8).

---

## 1. Problem & Why Existing Checks Missed Both Aborts

On 2026-12-10, two Hyperbolic GPU launches for `relapse_bypass` (`AMENDMENT_DOMAINS_1.md` on `grebe/relapse-bypass-domains`) aborted minutes in (`$1.01` cumulative GPU spend, clean teardown, zero study output):

| Attempt | Failure | Why `reel launch` preflight passed |
|---|---|---|
| 1 (`$0.48`) | `ModuleNotFoundError: No module named 'scale_score'` at `rc_lib/causal_lib.py:29` — `scale_score.py` was omitted from `--upload` | `preflight.script_check()` (`preflight.py:220-226`) runs only `bash -n` on `.sh` entry scripts (`domains_job.sh`). Even for `.py` scripts (`preflight.py:246`), it checks only direct top-level imports against `path.parent` (not the staged upload bundle transitively). Local tests passed because `run_domains_gpu.py` inserts `HERE.parent / "reemerge_causal"` into `sys.path`, which exists in the live repo checkout but not on the rented node. |
| 2 (`$0.53`) | `KeyError: 'U_em'` at `run_domains_gpu.py:572` (`compute_em_svd_bases` returns `"U"`) | No local check executed `run_domains_gpu.py`'s PyTorch/PEFT path on a tiny synthetic model inside the staged bundle before renting. |

Existing `--check-arg` / `--check-here` (`orchestrate.py:1034-1050`) does not solve this: `_check_here()` runs `sys.executable` directly inside `script.parent` (the live repo checkout, not the staged upload bundle), does not support `.sh` scripts, does not run on dry-run plans, has no import-escape check, uses a 15-minute timeout, and writes nothing into `preflight` or `launch.json`.

---

## 2. Design Overview

Before any provider rental POST (and on every dry-run plan), `reel launch` for any `--script` job:

1. **Stages the exact upload bundle into a temporary directory** using the same helper as real launches (`_Work.stage_into`), with identical relative layout and rsync excludes, plus `circuitreel` under `<stage>/pkgs/circuitreel` (matching `~/reel_pkgs/circuitreel`) and an empty `<stage>/run` for `REEL_RUN_DIR`. Computes a deterministic `bundle_sha256` over `<stage>/work`.
2. **Always runs a mandatory import-only check** inside `<stage>/work` (zero code execution, no GPU, no network) — even when `--smoke` is not supplied or is opted out. This alone catches Attempt 1.
3. **Runs the job-declared `--smoke` command** inside `<stage>/work` with restricted `PYTHONPATH`, no GPU (`CUDA_VISIBLE_DEVICES=""`), offline HF env vars, scrubbed secrets, a tight timeout, and a `sitecustomize.py` import-escape auditor that blocks any import resolving outside `{<stage>, stdlib, interpreter site-packages}`. This catches Attempt 2 and any hidden repo-checkout imports.
4. **Reports failures in `plan.preflight.blocking`** (same structure dry-run already prints) and refuses to rent on `--confirm-spend` with zero provider POSTs.
5. **Records the smoke result** (`command`, `mode`, `ok`, `exit_code`, `duration_s`, `bundle_sha256`, `interpreter`, `import_audit`, plus any opt-out reason) in both `launch-plan.json` and `launch.json`.
6. **Verifies bundle integrity at real launch:** after `work.stage(run_dir)` populates `run_dir/work`, re-computes `bundle_sha256` and fails closed if files changed between smoke and stage (zero orphan `run_dir`s on dry-run or refusal).

All new code lives inside `packages/reel` (primarily `preflight.py`, wired from `orchestrate.py`, `cli.py`, and launch-record writers). No new module in `reel` is required (`tests/test_boundaries.py` stays green without modifying `REEL_KEEPS`), and neither `circuitreel` nor `rentguard` needs changes.

---

## 3. Key Decisions & Recommendations

### 3.1 Required vs. Optional Smoke Test (and Loud Opt-Out)
- **Recommendation:** **Required by default for `--script` launches**, with an explicit, loud opt-out: `--no-smoke --no-smoke-reason "<reason>"` (1–240 non-empty chars, mirroring `reel extend --reason`). Templates (`--template lora`) and `launch_probe` already have `circuitreel dry-run` / fixed commands and are exempt.
- **Why:** The mandatory import-only check catches missing uploads (Attempt 1), but only executing a smoke test catches untested runner paths (Attempt 2). An optional flag is easy to omit under time pressure. Requiring either `--smoke` or `--no-smoke --no-smoke-reason` forces a deliberate decision while giving legitimate non-smokeable jobs (e.g., pure-CUDA kernels or heavy-CPU checks run on `cpu-test-vm`) a clean, auditable escape hatch recorded in `launch-plan.json`, `launch.json`, and `preflight.warnings`.
- **Mandatory floor:** Even when `--no-smoke` is passed, the **staged import-only check still runs** and blocks on missing modules.
- **Trade-off / alternative:** Existing `--script` unit tests in `packages/reel/tests/test_hyperbolic.py` (and any existing scripts calling `reel launch --script` without `--smoke`) will need `--smoke` or `--no-smoke --no-smoke-reason`. If reviewers prefer a softer rollout, missing `--smoke` can be a `preflight.warning` in v1 and promoted to `blocking` once active study scripts add `--smoke`; however, **require-with-loud-opt-out from day 1** is recommended so Attempt 2 cannot recur immediately.

### 3.2 Interpreter, Environment & Missing Local Dependencies
- **Recommendation:**
  - **Default interpreter:** `sys.executable` (i.e. `~/.reel/venv/bin/python` under the pinned install, which already has Python 3.12 + CPU `torch`, `transformers`, `peft`, `accelerate`, `safetensors`, `numpy`, `circuitreel`).
  - **Explicit override:** `--smoke-python <path>` (or `REEL_SMOKE_PYTHON` env var) pointing at an existing executable Python for studies that maintain a separate local CPU venv. Validated as an executable file; recorded in the smoke result.
  - **No side effects:** `reel` **never** runs `pip`/`uv install`, never mutates `~/.reel/venv` or any other venv, and **never** prepends any venv to `PATH`. When `--smoke` starts with `python ` or `python3 ` (after optional `VAR=val ` env prefixes), `reel` substitutes the resolved `smoke_python` executable path directly and exports `REEL_SMOKE_PYTHON=<smoke_python>` for `.sh` commands — avoiding both `PATH` shadowing and `dirname $(command -v python3)` breakage.
  - **Missing local dependencies (e.g. `datasets`, `scipy`, `easy-dataset-share` in `pins.txt` but not in `~/.reel/venv`):**
    - **Import-only check:** Cross-references unresolved imports against the launch's declared remote packages (`--requirements`/`--pin`, or `environment.lock` + `--package`, mapped through `PACKAGE_OF` and `importlib.metadata.packages_distributions()`). Imports covered by remote pins are recorded under `import_check.remote_only_imports` and **pass** (no false positives). Imports absent from **both** `<stage>/work` and remote pins **block**.
    - **Declared `--smoke` command:** Fails closed (blocking) if the command exits non-zero with `ModuleNotFoundError`. When the missing module matches a declared remote pin, the refusal message explicitly points to the three clean remedies: (1) keep the smoke test to packages in `~/.reel/venv` or lazy-import/mock remote-only deps, (2) pass `--smoke-python /path/to/cpu-venv/bin/python`, or (3) opt out loudly with `--no-smoke --no-smoke-reason`.

### 3.3 Keeping the Check Cheap & Respecting the `cpu-test-vm` Rule
- **Recommendation:**
  - **Time limit:** `--smoke-timeout` defaults to **`30` s** and is **hard-capped at `120` s** (`<= 0` or `> 120` raises `ReelError` immediately). Passing runs slower than `15` s emit a `preflight.warning`.
  - **Process-group cleanup:** Run `--smoke` with `start_new_session=True`; on timeout, send `SIGTERM` to the process group, wait up to `2` s, then `SIGKILL` so child workers cannot leak CPU on this VM.
  - **Resource/network defaults:** `CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `TOKENIZERS_PARALLELISM=false`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`.
  - **Tiny-model & `cpu-test-vm` convention:** Smoke tests should construct a tiny synthetic in-memory model (e.g., 2-layer `Qwen2Config(hidden_size=32, num_hidden_layers=2)` + PEFT on CPU, taking ~1–3 s, zero downloads — as in `test_domains_math.py`). Any heavy CPU pre-validation (large reference model or full dataset pass) belongs on the `cpu-test-vm` VM outside `reel launch`; the launch then uses a fast `<30` s bundle-wiring smoke test (or `--no-smoke --no-smoke-reason "heavy CPU check ran on cpu-test-vm at <sha>"`).

### 3.4 Mandatory Import-Only Check (`.py` and `.sh`)
- **Python entry script (`--script foo.py`):** AST-parse `<stage>/work/foo.py` (catching `SyntaxError`, blocking) and recursively follow top-level imports (`import`, `from ... import`, and relative imports) into every module that resolves under `<stage>/work` or `<stage>/pkgs`. Never executes script bodies. Any top-level import that is neither bundled, nor stdlib, nor in declared remote pins/packages is **blocking** (under custom `--setup`, unresolved imports block if a matching `.py`/package exists in the local repo checkout outside `<stage>/work`, otherwise warn).
  - *Note on existing test:* `test_hyperbolic.py:786` (`test_an_import_the_machine_will_not_have_is_in_the_plan_and_packages_answers_it`) currently asserts unpinned `datasets`/`sklearn` are warnings only; promoting unresolved non-pinned imports to blocking updates that expectation (using `PACKAGE_OF` + `packages_distributions()` to avoid package-name-mismatch false alarms).
- **Shell entry script (`--script job.sh`):** Run `bash -n` on `<stage>/work/job.sh` (blocking). Also extract conservative in-bundle `PYTHONPATH` subdirs (`$WD/<rel>`, `$WORK/<rel>`, `./<rel>` clamped inside `<stage>/work`) and directly referenced staged `.py` files (`$WD/.../*.py`, `$WORK/.../*.py`, `./.../*.py`): block if any referenced `.py` is missing from `<stage>/work`, and run the same transitive AST import-only check on every discovered `.py` script using those in-bundle search roots. On `domains_job.sh` without `rc_lib/scale_score.py`, this traces `domains_job.sh` -> `run_domains_gpu.py` -> `rc_lib/causal_lib.py` -> missing `scale_score` in `<0.2` s even without `--smoke`.

### 3.5 Import-Escape Detection
- **Mechanism:** Write `<stage>/_reel_guard/sitecustomize.py` and run `--smoke` with `PYTHONPATH=<stage>/_reel_guard:<stage>/work:<stage>/pkgs` (completely replacing caller's `PYTHONPATH`), `PYTHONNOUSERSITE=1`, `PYTHONDONTWRITEBYTECODE=1`, and `_REEL_SMOKE_AUDIT_FILE=<stage>/_reel_guard/escapes.jsonl`.
- Inside `sitecustomize.py`, register an `atexit` sweep of `sys.modules` (and `sys.addaudithook("import", ...)`) checking `os.path.realpath(mod.__file__)` for every file-backed module. Allowed roots:
  1. `<stage>/work`, `<stage>/pkgs`, `<stage>/_reel_guard`
  2. Interpreter stdlib (`stdlib`, `platstdlib`)
  3. Non-editable interpreter packages physically under `realpath(sys.prefix)` / `realpath(sys.base_prefix)` (or system `/usr/lib`, `/usr/share` when running system Python)
- Any module resolving outside those roots (e.g., via `sys.path.insert(0, "/path/to/repo")`, relative `..`, or an editable `.pth` into the repo checkout) is written to `escapes.jsonl` and becomes a **blocking preflight failure** naming the module and resolved path, even if the smoke command exited `0`.
- `sitecustomize.py` writes a small marker when active so the smoke record explicitly reports `import_audit: "active"` vs `"not_observed"` (for example, if a `.sh` smoke command overwrote `PYTHONPATH` without preserving `$PYTHONPATH`).

### 3.6 Dry-Run vs. Real Launch, Shards & Relaunch
- **Dry-run (plan mode — no `--confirm-spend` or no `REEL_ALLOW_SPEND=1`):** Runs the exact same staged bundle, import-only check, and `--smoke` command during preflight. Prints full `plan.preflight` (including `plan.preflight.smoke` and any `blocking` entries), returns `started: false`, makes zero provider rental POSTs, and leaves no `run_dir`.
- **Real launch (`REEL_ALLOW_SPEND=1` + `--confirm-spend`):** Runs during preflight before any rental POST. Any `preflight.blocking` entry refuses the launch with `ReelError(pf.refusal(work.preflight))` (CLI exit `2`, `posts == 0`). On pass, stages `run_dir/work`, asserts `bundle_sha256` matches, writes `launch-plan.json`, and copies smoke summary into `launch.json`.
- **Shards (`--shards N`):** Runs once for the sharded group (mirroring `_launch_shards`'s `check_here` handling at `orchestrate.py:1072-1077`), passing the verified result into each shard's plan.
- **Relaunch (`reel relaunch`):** Preserves the original `smoke` record from `launch-plan.json` and verifies `bundle_sha256` of the saved `plan["workdir"]` has not drifted.

### 3.7 Preserving All Existing Guards & Compatibility
- `--budget` and `--max-hours` remain strictly required (`cli.py:39-40`, `orchestrate.py:583-586`).
- Dual spend gate (`REEL_ALLOW_SPEND=1` + `--confirm-spend`), `REEL_SESSION_BUDGET_USD`, `~/.config/rentguard/config.json` ceilings, `require_compatible_rentguard`, and post-rent fail-closed `watching` termination are untouched and cannot be bypassed by smoke or `--skip-preflight`.
- Secrets (`--pass-env` vars plus `HYPERBOLIC_API_TOKEN`, `HYPERBOLIC_API_KEY`, `LAMBDA_API_KEY`, `MODAL_TOKEN_*`, `HF_TOKEN`, `WANDB_API_KEY`, `MLFLOW_TRACKING_*`) are stripped from the smoke subprocess environment, and saved output tails are passed through `mirror.scrub`.
- `--skip-preflight` remains the single override for `preflight.blocking` (recorded loudly as `preflight.skipped: true` in `launch-plan.json` and `launch.json`), never affecting spend/budget/ceiling/rentguard checks.
- Existing `--check-arg` (on-node check before work, exit `97`) and `--check-here` remain intact for backwards compatibility; docs will steer users to `--smoke` for local staged checks.

---

## 4. CLI Surface & Launch-Record Fields

### CLI (`reel launch`)
```bash
reel launch <request_id> ... \
  --script path/to/job.sh \
  --upload ... \
  --smoke 'PYTHONPATH="$PWD/rc_lib:$PWD" python test_domains_math.py --specs-json refs/domains_specs.json' \
  [--smoke-timeout 30] \
  [--smoke-python /path/to/python]

# Explicit opt-out (mandatory import-only check still runs):
reel launch <request_id> ... \
  --script path/to/cuda_only.py \
  --no-smoke --no-smoke-reason "requires CUDA warp kernel; verified on cpu-test-vm at abc1234"
```
Validation: `--smoke` and `--no-smoke` are mutually exclusive; `--no-smoke` requires non-empty `--no-smoke-reason` (1–240 chars); `--no-smoke-reason` requires `--no-smoke`; `--smoke-timeout` must be finite and in `(0, 120]`; `--smoke-python` must be an existing executable file.

### `plan["preflight"]["smoke"]` (in dry-run output & `launch-plan.json`)
```json
{
  "schema": "reel.smoke/1",
  "mode": "command | import_only | opted_out | missing",
  "ok": true,
  "command": "python test_domains_math.py --specs-json refs/domains_specs.json",
  "exit_code": 0,
  "status": "passed | failed | timeout | import_escape | missing_module | opted_out | missing",
  "duration_s": 1.84,
  "timeout_s": 30.0,
  "bundle_sha256": "<64-hex>",
  "bundle_files": 42,
  "interpreter": "/home/user/.reel/venv/bin/python",
  "interpreter_version": "3.12.3",
  "import_audit": "active | not_observed | not_applicable",
  "import_escapes": [],
  "import_check": {
    "ok": true,
    "entry_scripts": ["run_domains_gpu.py", "test_domains_math.py"],
    "checked_modules": 14,
    "missing": [],
    "remote_only_imports": ["datasets", "easy_dataset_share"]
  },
  "opt_out_reason": null,
  "output_tail": "..."
}
```

### `launch.json` (`hyperjob.py`, `launchjob.py`, `modaljob.py`)
Copies a compact summary from `plan["preflight"]["smoke"]` into top-level `"smoke"` at launch start:
```json
"smoke": {
  "mode": "command",
  "ok": true,
  "command": "python test_domains_math.py ...",
  "exit_code": 0,
  "status": "passed",
  "duration_s": 1.84,
  "bundle_sha256": "<64-hex>",
  "interpreter": "/home/user/.reel/venv/bin/python",
  "import_audit": "active",
  "opt_out_reason": null,
  "preflight_skipped": false
}
```

---

## 5. Where in the Code

| File | Change |
|---|---|
| `packages/reel/src/reel/orchestrate.py` | Factor `_Work.stage_into(dest_dir, *, rsync_excludes=True)` out of `_Work.stage()` (`:397-435`) and add `bundle_sha256(work_dir)`; accept `smoke`, `smoke_timeout`, `smoke_python`, `no_smoke`, `no_smoke_reason` in `launch()` (`:549`) and `_launch_shards()` (`:1057`); pass staged bundle check into `preflight.for_launch()` (`:628-636`); verify `bundle_sha256` after `work.stage(run_dir)` (`:780`, `:947`, `:1024`) and on `relaunch()` (`:1206`). |
| `packages/reel/src/reel/preflight.py` | Add staged-bundle runner (`stage_and_smoke`), transitive AST import-only checker (`.py` + `.sh` discovery), `sitecustomize.py` import-escape auditor, process-group timeout enforcement, env scrubbing, and missing-local-dep diagnostics; integrate into `for_launch()` (`:314-363`). |
| `packages/reel/src/reel/cli.py` | Add `--smoke`, `--smoke-timeout`, `--smoke-python`, `--no-smoke`, `--no-smoke-reason` to `launch` subparser (`:33-68`) and forward to `orchestrate.launch()` (`:154-160`). |
| `packages/reel/src/reel/hyperjob.py` | Copy compact `smoke` summary from `plan` into initial `status` (`launch.json`, `:478-489`). |
| `packages/reel/src/reel/launchjob.py` | Same `smoke` summary field in SkyPilot `launch.json` (`:424`). |
| `packages/reel/src/reel/modaljob.py` | Same `smoke` summary field in Modal `launch.json` (`:305`). |
| `docs/hyperbolic-quickstart.md` | Document `--smoke`, `--no-smoke --no-smoke-reason`, tiny-model convention, `cpu-test-vm` boundary, and relationship to `--check-arg`. |

---

## 6. Test Plan (100% Local CPU, Zero Real Rentals)

New focused test module `packages/reel/tests/test_smoke.py` (reusing the fake Hyperbolic HTTP/SSH fixture pattern from `test_hyperbolic.py`) plus `python -m pytest tests`:

1. **Missing module in bundle (mandatory import-only check, no `--smoke`):**
   - `.py` entry importing `helper` -> `missing_mod` (present in repo outside bundle, absent from `--upload` and `--pin`): blocked on dry-run and `--confirm-spend` (`posts == 0`); unblocked once added to `--upload`.
   - `.sh` entry reproducing Attempt 1 (`export PYTHONPATH="$WD/rc_lib:$WD"`, calling `python "$WD/runner.py"` -> `rc_lib/causal_lib.py` -> missing `scale_score`): blocked without `--smoke` (`posts == 0`); unblocked when `scale_score.py` is uploaded.
   - Remote-only pin (`import remote_only_pkg` with `--pin remote-only-pkg==1.0.0`): import-only check passes and records `remote_only_imports`.
2. **Import escaping outside bundle:**
   - `--smoke` script exits `0` after `sys.path.insert(0, str(repo_dir))` and importing an unbundled module from the repo checkout: `sitecustomize.py` catches the escape -> blocking failure (`status == "import_escape"`), `posts == 0`.
3. **Failing smoke command & timeout (reproducing Attempt 2):**
   - Smoke script raising `KeyError('U_em')` (exit `1`): reported in `plan.preflight.smoke` + `blocking`; `--confirm-spend` refuses (`posts == 0`).
   - Smoke script spawning a sleeping child with `--smoke-timeout 1`: process group killed cleanly, `status == "timeout"`, `posts == 0`.
   - Smoke script failing with `ModuleNotFoundError` for a remote-pinned package: fails closed (`posts == 0`) with hint naming `--smoke-python` and `--no-smoke-reason`.
4. **Passing smoke command (end-to-end):**
   - Dry-run prints `plan.preflight.smoke` (`ok: true`, `exit_code: 0`, `duration_s`, `bundle_sha256`, `import_audit: "active"`), verifies `CUDA_VISIBLE_DEVICES=""`, `HF_HUB_OFFLINE=1`, and scrubbed secrets, `posts == 0`.
   - Real launch verifies `bundle_sha256` match, runs against fake Hyperbolic server, and writes `smoke` into both `launch-plan.json` and `launch.json`.
5. **Opt-out, bounds, shards & invariants:**
   - Omitting both `--smoke` and `--no-smoke` blocks `--confirm-spend` (`posts == 0`).
   - `--no-smoke` without `--no-smoke-reason` rejected; with reason succeeds on valid bundle (recording `opt_out_reason`) while still blocking on a missing module.
   - `--smoke-timeout 121` rejected; `--shards 2` runs smoke once; budget/ceiling/rentguard fail-closed guards still block when smoke passes; `python -m pytest tests` passes.

---

## 7. What This Does Not Cover

- **GPU-only / scale-only failures:** CUDA kernel errors, `bf16`/cuBLAS numerical divergence, GPU OOM at 14B scale, or provider driver/network issues on the rented node.
- **Remote dependency version skew:** Packages installed on the node from `--requirements`/`--pin` may differ from versions in `~/.reel/venv` (e.g., `transformers` minor version differences); `--smoke` tests against the local interpreter unless `--smoke-python` points at a matching local CPU venv.
- **Shell scripts clobbering `PYTHONPATH`:** If a `--smoke` shell command overwrites `PYTHONPATH` without appending `$PYTHONPATH`, `sitecustomize.py` will not load (`import_audit: "not_observed"` is recorded honestly rather than installing a fake `python3` PATH shim that would break `dirname $(command -v python3)`).
- **Dynamic imports inside `.sh` wrappers without `--smoke`:** The static `.sh` scanner handles common `$WD/.../*.py` invocations and `PYTHONPATH` subdirs; dynamically constructed paths or heredoc-only Python rely on `--smoke`.
- **Kernel-level network sandboxing:** Network isolation uses `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` rather than root/userns `unshare -n`; arbitrary `curl`/socket calls in a smoke script are prevented by convention, not a firewall.
- **MCP `launch` tool schema:** Consistent with `docs/hyperbolic-quickstart.md` §6, exposing `--smoke` flags through `reel mcp` is deferred to a follow-up once the CLI contract settles.

---

## 8. Report (Read-Only, Not Fixed Yet): Unmanaged Dev-Venv `rentguard` Resolution

### Root Cause
When an agent invokes `~/projects/reel/.venv/bin/reel` instead of `~/.local/bin/reel` (`~/.reel/bin/reel`):
1. The wrapper script written by `install.sh:235-243` does not run, so neither `REEL_INSTALLED` nor `REEL_RENTGUARD` is set.
2. `resolve_rentguard()` (`packages/reel/src/reel/launchjob.py:214-264`) calls `install_rentguard_bin()` (`:174-188`). Because `~/projects/reel/INSTALLED` does not exist, it falls through to line `183` (`Path(sys.executable).parent / "rentguard"`), resolving `~/projects/reel/.venv/bin/rentguard`.
3. `resolve_rentguard()` labels that result **`source="install"`** with **no warning** — and even emits a backwards `shadow_warning` complaining that `~/.local/bin/rentguard` shadows the dev venv!
4. `probe_rentguard_version()` already runs `<binary> --version`, which returns **`rentguard 0.1.0 (unmanaged)`** (from `packages/rentguard/src/rentguard/cli.py:66`), because `~/projects/reel/.venv` has no `INSTALLED` metadata.
5. `require_compatible_rentguard()` only checks `--help` flags, so launch proceeds silently with an **editable** dev-venv `rentguard` pointing at `~/projects/reel/packages/rentguard/src` — vulnerable to branch switches or edits breaking lazy imports in a live watcher (the exact hazard `install.sh`'s default `--pin` mode exists to prevent).

### Cheap Guard Options (Zero Extra Subprocesses)
`resolve_rentguard()` already has `res["version"]` and knows whether `INSTALLED` exists:
1. **Truthful source + warning (always safe):** Split `install_rentguard_bin()`'s fallback (`Path(sys.executable).parent / "rentguard"` without `INSTALLED`) from `source="install"` to `source="venv"`. Whenever resolved `rentguard` is not `(pinned ...)` (i.e. `(unmanaged)` or `(editable ...)`), emit a clear warning to `stderr`, `plan["rentguard_warnings"]`, and `reel doctor`, naming the unmanaged binary and recommending `~/.local/bin/reel` (and noting `~/.reel/bin/rentguard` if present).
2. **Surgical preflight block on `confirm_spend=True` (recommended if blocking is desired):** Refuse to rent when **`source != "env"`** (`REEL_RENTGUARD` not explicitly set) **and** resolved `rentguard` is `(unmanaged)` (optionally scoped to when a pinned `~/.reel/INSTALLED` exists on the machine), with an explicit dev override (`REEL_ALLOW_UNPINNED_RENTGUARD=1` or explicit `REEL_RENTGUARD=<path>`).

### What Each Option Would Break
- **Warning + `source="venv"`:** Breaks **nothing** (verified: no existing test asserts on `rentguard_warnings`, and the only `source == "install"` assertion at `test_hyperbolic.py:1562` uses a fixture with an `INSTALLED` file).
- **Naive "must always be `(pinned ...)`" block:** Would break:
  - ~10 existing unit tests in `test_hyperbolic.py` (`:104, 1053, 1346, 1654, 1691, 1774`) and `test_train_orchestrate.py` (`:54, 437, 484, 533`), which set `REEL_RENTGUARD` to fake scripts printing `(fake)`, `(lambda-fake)`, `(extend-fake)`, etc.;
  - Documented `./install.sh --editable` private development checkouts (`mode=editable` in `INSTALLED`);
  - Standalone `pip install -e` / `uv run` workflows on machines without `~/.reel`.
- **Surgical block (`source != "env"` + `(unmanaged)` when `~/.reel/INSTALLED` is pinned, overridable via `REEL_ALLOW_UNPINNED_RENTGUARD=1` or `REEL_RENTGUARD`):** Breaks **zero** existing tests, **zero** `--editable` installs, and **zero** standalone dev machines without `~/.reel`. It blocks only the exact mistake observed today — invoking a repo `.venv/bin/reel launch --confirm-spend` on a shared VM where a pinned `~/.reel` install already exists — and points straight to `~/.local/bin/reel`.
