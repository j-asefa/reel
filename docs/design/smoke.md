# Design: Staged Pre-Launch Smoke Test (`reel launch --smoke`)

**Status:** Revised design proposal for review (branched from `origin/main` `8885137`; no code changes or rentals yet). Incorporates review feedback on large bundles (§3.1), reconciled unmanaged-`rentguard` records (§8), rollout & quickstart guidance (§9), dynamic/`sys.path` imports (§3.4), secret scrubbing (§3.7), and exact impacted tests (§6).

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

1. **Stages the exact upload bundle into an ephemeral directory** (`$REEL_STATE/smoke-tmp/smoke-<pid>-<rand>/`) via `_Work.stage_for_smoke`, copying code/small files physically and zero-copy linking large data files (`>= 1 MiB`) only inside the ephemeral smoke stage (leaving real `work.stage(run_dir)` completely unchanged), plus `circuitreel` under `<stage>/pkgs/circuitreel` (matching `~/reel_pkgs/circuitreel`) and an empty `<stage>/run` for `REEL_RUN_DIR`. Computes a fast hybrid `bundle_sha256` over `<stage>/work` (§3.1).
2. **Always runs a mandatory import-only check** inside `<stage>/work` (zero code execution, no GPU, no network) — even when `--smoke` is omitted or opted out (§3.4). This alone catches Attempt 1.
3. **Runs the job-declared `--smoke` command** inside `<stage>/work` with restricted `PYTHONPATH`, no GPU (`CUDA_VISIBLE_DEVICES=""`), offline HF env vars, scrubbed secrets, a tight timeout, and a `sitecustomize.py` import-escape auditor that blocks any import resolving outside `{<stage>, stdlib, interpreter site-packages}` (§3.6). This catches Attempt 2 and any hidden repo-checkout imports.
4. **Cleans up `<stage>` unconditionally** on every exit path (normal exit, exception, timeout kill, `SIGINT`/`SIGTERM`, plus dead-PID sweep on next launch).
5. **Reports failures in `plan.preflight.blocking`** (same structure dry-run already prints) and refuses to rent on `--confirm-spend` with zero provider POSTs.
6. **Records the smoke result** (`command`, `mode`, `ok`, `exit_code`, `duration_s`, `bundle_sha256`, `bundle_hash_mode`, `interpreter`, `import_audit`, plus any opt-out reason) in both `launch-plan.json` and `launch.json`.
7. **Verifies bundle integrity at real launch:** after `work.stage(run_dir)` populates `run_dir/work`, re-computes `bundle_sha256` and fails closed if files drifted between smoke and stage (zero orphan `run_dir`s on dry-run or refusal).

All new code lives inside `packages/reel` (primarily `preflight.py`, wired from `orchestrate.py`, `cli.py`, and launch-record writers). No new module in `reel` is required (`tests/test_boundaries.py` stays green without modifying `REEL_KEEPS`), and neither `circuitreel` nor `rentguard` needs changes.

---

## 3. Key Decisions & Recommendations

### 3.1 Large Bundles (4–6 GB Uploads), Hybrid `bundle_sha256` & Guaranteed Cleanup
Today's study bundles upload 2–6 GB of stored checkpoints/activations (the two aborted `domains` launches uploaded `2.2 GB` each), this VM currently has ~44 GiB free against a 20 GiB build-refusal storage guard, and agents dry-run repeatedly. Smoke staging must never copy gigabytes or leave stray temp dirs.

- **Staging location:** Create the ephemeral smoke directory under `$REEL_STATE/smoke-tmp/smoke-<pid>-<rand>/` (same filesystem as `$HOME` and `run_dir`, never a small `tmpfs` `/tmp`; fall back to system temp only if `$REEL_STATE` is not writable).
- **Zero-copy threshold (`SMOKE_LINK_ABOVE = 1 MiB` = `1_048_576` bytes):**
  - **Copied physically into `<stage>/work`:** every `.py`, `.sh`, and `.pth` file (regardless of size) and every file `< 1 MiB` (dereferencing symlinks), so `Path(__file__).resolve()` is always inside `<stage>/work` and code edits cannot escape import auditing.
  - **Zero-copy linked (never copied into temp):** non-code data files `>= 1 MiB` (`.pt`, `.safetensors`, `.bin`, `.jsonl`, `.parquet`, etc.) are **hard-linked** (`os.link`) into `<stage>/work`, falling back to **`os.symlink`** on cross-device `EXDEV` or permission error — **never** falling back to `shutil.copy2` for multi-GB files. Smoke tests that stat, open, or read uploaded large files at their bundle paths (`ckpts/...`, `refs/...`) see the exact real files transparently. *(Smoke tests must treat uploaded data files as read-only and write outputs only under `$REEL_RUN_DIR`.)*
  - **Real launch staging (`work.stage(run_dir)`) stays unchanged:** Do **not** alter how real launches stage `run_dir/work` in this change (`orchestrate.py:344, 397-435` keeps its existing copy/threshold behavior so `run_dir/work` remains an isolated record unaffected by post-staging edits; changing real staging is out of scope and would be a separate proposal). Zero-copy linking (`SMOKE_LINK_ABOVE = 1 MiB`) applies **only** inside the ephemeral smoke stage.
- **Fast hybrid `bundle_sha256` (`bundle_hash_mode: "hybrid_1mib"`):**
  - Walks the same uploaded file set on both `<stage>/work` and `run_dir/work` (skipping the same rsync/copy excludes: `__pycache__`, `.git`, `.venv`, `node_modules`, `*.pyc`, `trainer/`, `job-*`, `*.lock`), so comparing `bundle_sha256(smoke_work)` against `bundle_sha256(run_dir / "work")` works identically without altering `work.stage(run_dir)`.
  - For every `.py`/`.sh` file and every file `< 1 MiB`: record `(rel_posix_path, "content", size, sha256_bytes)` via `hashlib.file_digest`.
  - For every non-code file `>= 1 MiB`: record `(rel_posix_path, "stat", size, mtime_ns)` of the resolved file (`shutil.copy2` preserves exact `st_mtime_ns`) — **zero bytes read**.
  - Hash the sorted canonical JSON lines with SHA-256 to produce `bundle_sha256`, and record `bundle_hash_mode`, `bundle_total_bytes`, `content_hashed_files`, and `stat_fingerprinted_files` in the smoke result.
  - **What drift this detects:** any byte edit, addition, deletion, or rename of any `.py`/`.sh` file or any file `< 1 MiB` (specs, manifests, configs, prompt lists); any addition, deletion, rename, size change, or `mtime_ns` change of any `>= 1 MiB` data file between smoke and real `work.stage(run_dir)`.
  - **What drift this cannot detect:** an in-place same-size byte overwrite of a `>= 1 MiB` data file whose `mtime_ns` is explicitly reset to the prior value (e.g. `touch -r`), or an external mutation of a file `>= LINK_ABOVE` (`64 MiB`) hard-linked by existing `work.stage(run_dir)` after staging and before `rsync` completes.
- **Guaranteed cleanup on every exit path:**
  - `try / finally` removes `<stage>` via `shutil.rmtree(stage_dir, ignore_errors=True)`.
  - On timeout, `SIGINT`, or `SIGTERM`, kill the entire smoke child process group (`start_new_session=True`; `SIGTERM` -> 2 s grace -> `os.killpg(SIGKILL)`) **before** `rmtree` so no child process holds open files or writes back into `<stage>`.
  - Install temporary `SIGINT`/`SIGTERM` handlers around the smoke block (restoring prior handlers in `finally`) plus an `atexit` cleanup hook.
  - Write `<stage>/.pid`; on the start of any smoke run, sweep stale `smoke-*` dirs under `$REEL_STATE/smoke-tmp/` whose `.pid` process is dead (reclaims even after `SIGKILL` of the parent `reel` process).
- **Budgeted disk & time cost for a 6 GB bundle** (e.g., ~50 code/config files totaling ~2 MB + ~30 checkpoint/data files totaling 6 GB):
  - **Extra disk during smoke:** **~4 MB peak** (~2 MB copied code/specs + ~2 MB staged `circuitreel`; **0 bytes** for the 6 GB of linked large files); **0 bytes** retained after smoke exits.
  - **Extra time for staging + hashing:** **~50–150 ms** (copy ~4 MB + `link()`/`stat()` ~30 files + SHA-256 ~2 MB; zero gigabytes copied or read).

### 3.2 Required vs. Optional Smoke Test (and Loud Opt-Out)
- **Recommendation:** **Required by default for `--script` launches**, with an explicit, loud opt-out: `--no-smoke --no-smoke-reason "<reason>"` (1–240 non-empty chars, mirroring `reel extend --reason`). Templates (`--template lora`) and `launch_probe` already have `circuitreel dry-run` / fixed commands and are exempt.
- **Why:** The mandatory import-only check catches missing uploads (Attempt 1), but only executing a smoke test catches untested runner paths (Attempt 2). Requiring either `--smoke` or `--no-smoke --no-smoke-reason` makes skipping deliberate and auditable (recorded in `launch-plan.json`, `launch.json`, and `preflight.warnings`).
- **Mandatory floor:** Even when `--no-smoke` is passed, the **staged import-only check still runs** and blocks on missing modules.

### 3.3 Interpreter, Environment & Missing Local Dependencies
- **Default interpreter:** `sys.executable` (i.e. `~/.reel/venv/bin/python` under the pinned install, which already has Python 3.12 + CPU `torch`, `transformers`, `peft`, `accelerate`, `safetensors`, `numpy`, `circuitreel`).
- **Explicit override:** `--smoke-python <path>` (or `REEL_SMOKE_PYTHON` env var) pointing at an existing executable Python for studies with a separate local CPU venv. Validated as executable; recorded in the smoke result.
- **No side effects:** `reel` **never** runs `pip`/`uv install`, never mutates `~/.reel/venv` or any other venv, and **never** prepends any venv to `PATH`. When `--smoke` begins with `python ` or `python3 ` (after optional `VAR=val ` prefixes), `reel` substitutes the resolved `smoke_python` executable path directly and exports `REEL_SMOKE_PYTHON=<smoke_python>` for `.sh` commands — avoiding both `PATH` shadowing and `dirname $(command -v python3)` breakage.
- **Missing local dependencies (e.g. `datasets`, `scipy`, `easy-dataset-share` in `pins.txt` but not in `~/.reel/venv`):**
  - **Import-only check:** Cross-references unresolved imports against declared remote packages (`--requirements`/`--pin`, or `environment.lock` + `--package`, mapped via `PACKAGE_OF` and `importlib.metadata.packages_distributions()`). Covered modules pass as `import_check.remote_only_imports`; modules absent from **both** `<stage>/work` and remote pins **block**.
  - **Declared `--smoke` command:** Fails closed (blocking) on non-zero exit with `ModuleNotFoundError`. If the missing module is in the launch's remote pins, the refusal names the three clean remedies: (1) keep smoke tests to `~/.reel/venv` packages or mock/lazy-import remote-only deps, (2) pass `--smoke-python /path/to/cpu-venv/bin/python`, or (3) opt out loudly with `--no-smoke --no-smoke-reason`.

### 3.4 Mandatory Import-Only Check (`.py`, `.sh`, `sys.path` Edits & Dynamic Imports)
- **Python entry script (`--script foo.py`):** AST-parse `<stage>/work/foo.py` (catching `SyntaxError`, blocking) and recursively follow top-level imports (`import`, `from ... import`, and relative imports) into every module that resolves under `<stage>/work` or `<stage>/pkgs`. Never executes script bodies. Any top-level import not bundled, not stdlib, and not in declared remote pins/packages **blocks** (under custom `--setup`, unresolved imports block if a matching `.py`/package exists in the local repo checkout outside `<stage>/work`, otherwise warn).
- **Shell entry script (`--script job.sh`):** Run `bash -n` on `<stage>/work/job.sh` (blocking). Extract conservative in-bundle `PYTHONPATH` subdirs (`$WD/<rel>`, `$WORK/<rel>`, `./<rel>` clamped inside `<stage>/work`) and directly referenced staged `.py` files (`$WD/.../*.py`, `$WORK/.../*.py`, `./.../*.py`): block if any referenced `.py` is missing from `<stage>/work`, and run the transitive AST import-only check on every discovered `.py` script using those in-bundle search roots. On `domains_job.sh` without `rc_lib/scale_score.py`, this traces `domains_job.sh` -> `run_domains_gpu.py` -> `rc_lib/causal_lib.py` -> missing `scale_score` in `<0.2` s even without `--smoke`.
- **`sys.path` mutations inside job scripts** (e.g. `run_domains_gpu.py:35-44` inserting `HERE.parent / "reemerge_causal"` or `HERE / "rc_lib"`):
  - AST-scan `sys.path.insert(...)`, `sys.path.append(...)`, and `sys.path += ...` in every checked `.py` file.
  - **In-bundle relative subdir** (e.g. `HERE / "rc_lib"` or `Path(__file__).parent / "sub"` resolving inside `<stage>/work`): **followed** by adding that subdir to the checker's in-bundle search roots (and warning if the subdir does not exist in `<stage>/work`).
  - **Out-of-bundle / parent-traversal / absolute path** (e.g. `HERE.parent / "reemerge_causal"`, `".."`, or `"/home/..."`): **never followed** into the host filesystem, recorded in `import_check.sys_path_escapes`, and **flagged as a `preflight.warning`** naming the file and line (not silently passed!). Keeping it a warning statically avoids false-blocking scripts like `run_domains_gpu.py` that retain local repo fallbacks alongside `domains_job.sh`'s in-bundle `PYTHONPATH`, while `--smoke` guarantees any actual runtime import that escapes `<stage>/work` **blocks** via `sitecustomize.py` (§3.5).
- **Dynamic and non-top-level imports:**
  - `importlib.import_module("literal")` / `__import__("literal")` with a string literal: **checked identically** to top-level imports (blocks if missing from bundle & remote pins).
  - `importlib.import_module(expr)` / `__import__(expr)` with a non-literal expression: cannot be resolved statically -> recorded in `import_check.dynamic_imports` and **flagged as a `preflight.warning`** (so it is never silently passed; `--smoke` exercises it at runtime).
  - Imports inside function bodies / `if` branches (outside `try/except ImportError`): checked against bundle/stdlib/remote pins; unresolved ones are **flagged as `preflight.warnings`** (top-level imports always execute and block; runtime execution in `--smoke` catches broken branch imports).

### 3.5 Keeping It Cheap & Respecting the Dedicated-CPU-Host Rule
- **Time limit:** `--smoke-timeout` defaults to **`30` s**, **hard-capped at `120` s** (`<= 0` or `> 120` raises `ReelError`). Passing runs slower than `15` s emit a `preflight.warning`.
- **Resource & offline defaults:** `CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `TOKENIZERS_PARALLELISM=false`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`.
- **Tiny-model & dedicated-CPU-host convention:** Smoke tests construct a tiny synthetic in-memory model (e.g. 2-layer `Qwen2Config(hidden_size=32, num_hidden_layers=2)` + PEFT on CPU, ~1–3 s, zero downloads). Heavy CPU pre-validation (large reference model or full dataset pass) runs on the dedicated CPU host VM outside `reel launch`; the launch then uses a `<30` s bundle-wiring smoke test (or `--no-smoke --no-smoke-reason "heavy CPU check ran on cpu-test-host at <sha>"`).

### 3.6 Import-Escape Detection, Dry-Run vs. Real Launch, Shards & Relaunch
- **Import-escape audit:** Write `<stage>/_reel_guard/sitecustomize.py` and run `--smoke` with `PYTHONPATH=<stage>/_reel_guard:<stage>/work:<stage>/pkgs` (replacing caller's `PYTHONPATH`), `PYTHONNOUSERSITE=1`, `PYTHONDONTWRITEBYTECODE=1`, and `_REEL_SMOKE_AUDIT_FILE=<stage>/_reel_guard/escapes.jsonl`. An `atexit` sweep of `sys.modules` + `sys.addaudithook("import", ...)` verifies every file-backed module's `os.path.realpath(mod.__file__)` falls inside `{<stage>, stdlib, platstdlib, sys.prefix, sys.base_prefix}` (plus `/usr/lib`, `/usr/share` for system Python). Any escape (hardcoded `sys.path.insert`, relative `..`, or editable `.pth` into the repo checkout) is a **blocking preflight failure** naming the module and path, even on exit `0`. Records `import_audit: "active"` vs `"not_observed"`.
- **Dry-run (plan mode) vs. real launch:** Both run the exact same staged check during preflight before any rental POST. Dry-run prints `plan.preflight.smoke` + any `blocking` entries with `started: false`, `$0` spent, and no `run_dir`. Real launch (`REEL_ALLOW_SPEND=1` + `--confirm-spend`) refuses with `ReelError` (exit `2`, `posts == 0`) on any blocking failure; on pass, stages `run_dir/work`, verifies `bundle_sha256` matches, writes `launch-plan.json`, and copies smoke summary into `launch.json`.
- **Shards & relaunch:** `--shards N` runs smoke once for the group (`orchestrate.py:1072-1077`). `reel relaunch` preserves the original smoke record and verifies `bundle_sha256` of saved `plan["workdir"]`.

### 3.7 Preserving All Existing Guards & Secret Scrubbing
- `--budget`, `--max-hours`, dual spend gate (`REEL_ALLOW_SPEND=1` + `--confirm-spend`), `REEL_SESSION_BUDGET_USD`, `~/.config/rentguard/config.json` ceilings, `require_compatible_rentguard`, and post-rent fail-closed `watching` termination are untouched and cannot be bypassed by smoke or `--skip-preflight`.
- **Scrubbed smoke subprocess environment:** Explicitly strips all provider, judge-API, hub, and tracker secrets before spawning `--smoke`:
  - **Providers:** `HYPERBOLIC_API_TOKEN`, `HYPERBOLIC_API_KEY`, `HYPERBOLIC_ENV`, `LAMBDA_API_KEY`, `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`
  - **Judge / LLM APIs:** `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `OPENROUTER_API_KEY`, `TOGETHER_API_KEY`, `DEEPSEEK_API_KEY`, `XAI_API_KEY`
  - **Hub / trackers / pass-env:** `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, every name in `orchestrate.PASSABLE` (`WANDB_*`, `MLFLOW_*`, `TRACKIO_*`), every `--pass-env` / `REEL_PASS_ENV` name, plus any remaining env var ending in `_API_KEY`, `_API_TOKEN`, `_SECRET`, `_PASSWORD`, or `_TOKEN` (excluding non-secret `TOKENIZERS_PARALLELISM`).
  - Saved `output_tail` is passed through `mirror.scrub` and `rentguard.summary.redact_text`.
- `--skip-preflight` applies only to older advisory template/data preflight findings; staged import-only failures, failing/timed-out/escaped `--smoke` runs, missing `--smoke` without `--no-smoke --no-smoke-reason`, and spend/budget/ceiling/rentguard checks cannot be bypassed with `--skip-preflight`. Existing `--check-arg` and `--check-here` remain intact for backwards compatibility.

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

# Explicit loud opt-out (mandatory import-only check still runs):
reel launch <request_id> ... \
  --script path/to/cuda_only.py \
  --no-smoke --no-smoke-reason "requires CUDA warp kernel; verified on cpu-test-host at abc1234"
```
Validation: `--smoke` and `--no-smoke` are mutually exclusive; `--no-smoke` requires `--no-smoke-reason` (1–240 non-empty chars); `--no-smoke-reason` requires `--no-smoke`; `--smoke-timeout` must be finite in `(0, 120]`; `--smoke-python` must be an existing executable file.

### `plan["preflight"]["smoke"]` (dry-run output & `launch-plan.json`)
```json
{
  "schema": "reel.smoke/1",
  "mode": "command | opted_out | missing",
  "ok": true,
  "command": "python test_domains_math.py --specs-json refs/domains_specs.json",
  "exit_code": 0,
  "status": "passed | failed | timeout | import_escape | missing_module | opted_out | missing",
  "duration_s": 1.84,
  "timeout_s": 30.0,
  "bundle_sha256": "<64-hex>",
  "bundle_hash_mode": "hybrid_1mib",
  "bundle_total_bytes": 6442450944,
  "content_hashed_files": 52,
  "stat_fingerprinted_files": 30,
  "interpreter": "/home/user/.reel/venv/bin/python",
  "interpreter_version": "3.12.3",
  "import_audit": "active | not_observed | not_applicable",
  "import_escapes": [],
  "import_check": {
    "ok": true,
    "entry_scripts": ["run_domains_gpu.py", "test_domains_math.py"],
    "checked_modules": 14,
    "missing": [],
    "remote_only_imports": ["datasets", "easy_dataset_share"],
    "sys_path_escapes": [],
    "dynamic_imports": []
  },
  "opt_out_reason": null,
  "output_tail": "..."
}
```

### `launch.json` (`hyperjob.py`, `launchjob.py`, `modaljob.py`)
```json
"smoke": {
  "mode": "command",
  "ok": true,
  "command": "python test_domains_math.py ...",
  "exit_code": 0,
  "status": "passed",
  "duration_s": 1.84,
  "bundle_sha256": "<64-hex>",
  "bundle_hash_mode": "hybrid_1mib",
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
| `packages/reel/src/reel/orchestrate.py` | Keep `work.stage(run_dir)` (`:344, 397-435`) unchanged; add a smoke-only staging helper `_Work.stage_for_smoke(dest_dir)` (`SMOKE_LINK_ABOVE = 1 MiB`, hard link + symlink fallback) and hybrid `bundle_sha256(work_dir)`; accept `smoke`, `smoke_timeout`, `smoke_python`, `no_smoke`, `no_smoke_reason` in `launch()` (`:549`) and `_launch_shards()` (`:1057`); invoke smoke in `preflight.for_launch()` (`:628-636`); verify `bundle_sha256` matches after `work.stage(run_dir)` (`:780`, `:947`, `:1024`) and on `relaunch()` (`:1206`). |
| `packages/reel/src/reel/preflight.py` | Add staged-bundle runner (`stage_and_smoke`), ephemeral `$REEL_STATE/smoke-tmp/` lifecycle + signal/dead-PID cleanup, transitive AST import-only checker (`.py` + `.sh` + `sys.path`/dynamic-import handling), `sitecustomize.py` import-escape auditor, process-group timeout kill, secret-scrubbed env, and missing-local-dep diagnostics; integrate into `for_launch()` (`:314-363`). |
| `packages/reel/src/reel/cli.py` | Add `--smoke`, `--smoke-timeout`, `--smoke-python`, `--no-smoke`, `--no-smoke-reason` to `launch` subparser (`:33-68`) and forward to `orchestrate.launch()` (`:154-160`). |
| `packages/reel/src/reel/hyperjob.py` | Copy compact `smoke` summary from `plan` into initial `status` (`launch.json`, `:478-489`). |
| `packages/reel/src/reel/launchjob.py` | Same `smoke` summary field in SkyPilot `launch.json` (`:424`). |
| `packages/reel/src/reel/modaljob.py` | Same `smoke` summary field in Modal `launch.json` (`:305`). |
| `docs/hyperbolic-quickstart.md` | Add the agent quickstart paragraph (§9) covering `--smoke`, `--no-smoke --no-smoke-reason`, tiny-model convention, 30 s default / dedicated CPU host boundary, and `--check-arg`. |

---

## 6. Test Plan & Existing Tests That Change

### New Focused Tests (`packages/reel/tests/test_smoke.py`, 100% Local CPU, Zero Rentals)
1. **Missing module in bundle (mandatory import-only check, no `--smoke`):**
   - `.py` entry -> `helper` -> `missing_mod` (in repo outside bundle, absent from `--upload`/`--pin`): blocks on dry-run and `--confirm-spend` (`posts == 0`); passes once added to `--upload`.
   - `.sh` entry reproducing Attempt 1 (`export PYTHONPATH="$WD/rc_lib:$WD"`, `python "$WD/runner.py"` -> `rc_lib/causal_lib.py` -> missing `scale_score`): blocks without `--smoke` (`posts == 0`); passes once `scale_score.py` is uploaded.
   - Remote-only pin (`import remote_only_pkg` with `--pin remote-only-pkg==1.0.0`): passes and records `remote_only_imports`.
   - `sys.path` parent escape (`HERE.parent / "sibling"`) and non-literal `importlib.import_module(var)`: flagged in `import_check` + `preflight.warnings` (never silently passed); literal `importlib.import_module("missing_mod")` blocks.
2. **Import escaping outside bundle:**
   - `--smoke` exits `0` after `sys.path.insert(0, str(repo_dir))` and importing an unbundled repo module: `sitecustomize.py` catches it -> blocking (`status == "import_escape"`), `posts == 0`.
3. **Failing smoke command & timeout (reproducing Attempt 2):**
   - Smoke script raising `KeyError('U_em')` (exit `1`): reported in `plan.preflight.smoke` + `blocking`; `--confirm-spend` refuses (`posts == 0`).
   - Smoke script spawning a sleeping child with `--smoke-timeout 1`: process group killed, `status == "timeout"`, stage dir removed, `posts == 0`.
   - Smoke script failing with `ModuleNotFoundError` for a remote-pinned package: fails closed (`posts == 0`) with hint naming `--smoke-python` and `--no-smoke-reason`.
4. **Passing smoke command & large-bundle zero-copy behavior:**
   - Fixture with a `>= 1 MiB` non-code file (e.g. `2 MiB` dummy `.pt`): verify hard-linked (same inode, 0 extra bytes), readable by smoke at its bundle path, stat-fingerprinted in `bundle_sha256`, and temp stage dir removed after both dry-run and real launch.
   - Verify `CUDA_VISIBLE_DEVICES=""`, `HF_HUB_OFFLINE=1`, and scrubbed `HYPERBOLIC_API_TOKEN` / `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `HF_TOKEN`.
   - Real launch verifies `bundle_sha256` match, runs against fake Hyperbolic server, and writes `smoke` into both `launch-plan.json` and `launch.json`.
5. **Opt-out, bounds, shards & invariants:**
   - Missing both `--smoke` and `--no-smoke` blocks `--confirm-spend` (`posts == 0`).
   - `--no-smoke` without `--no-smoke-reason` rejected; with reason succeeds on valid bundle while still blocking on a missing module.
   - `--smoke-timeout 121` rejected; `--shards 2` runs smoke once; budget/ceiling/rentguard fail-closed guards still block when smoke passes; `python -m pytest tests` passes.

### Existing Tests That Change (Required-by-Default `--smoke` + Blocking Unpinned Imports)
- **`packages/reel/tests/test_hyperbolic.py` (16 tests):**
  - 14 existing `confirm_spend=True` `--script` tests that omit `--smoke` (`L468`, `L629`, `L715`, `L730`, `L740` via `_study()`, `L896`, `L953`, `L1006`, `L1037`, `L1194`, `L1252`, `L1543`, `L1595`, `L1816`): add `no_smoke=True, no_smoke_reason="test fixture"` (or `smoke="python -c pass"`).
  - `L771` (`test_a_script_that_does_not_parse_is_refused_before_anything_is_rented`): pass `no_smoke=True, no_smoke_reason="test"` so `blocking` isolates the parse error.
  - `L786` (`test_an_import_the_machine_will_not_have_is_in_the_plan_and_packages_answers_it`): currently asserts `check["blocking"] == []` for unpinned `datasets`/`sklearn`; update to assert unresolved non-pinned imports are now blocking and clear once `packages=["datasets", "scikit-learn>=1.5"]` is passed.
- **`packages/reel/tests/test_train_orchestrate.py` (1 test):**
  - `L827` (`test_files_are_uploaded_beside_the_script_and_a_template_is_staged_alone`, call at `L854`): add `no_smoke=True, no_smoke_reason="test fixture"`.

---

## 7. What This Does Not Cover

- **GPU-only / scale-only failures:** CUDA kernel errors, `bf16`/cuBLAS numerical divergence, GPU OOM at 14B scale, or provider driver/network issues on the rented node.
- **Remote dependency version skew:** Packages installed on the node from `--requirements`/`--pin` may differ from versions in `~/.reel/venv`; `--smoke` runs against the local interpreter unless `--smoke-python` points at a matching local CPU venv.
- **Shell scripts clobbering `PYTHONPATH`:** If a `--smoke` shell command overwrites `PYTHONPATH` without appending `$PYTHONPATH`, `sitecustomize.py` will not load (`import_audit: "not_observed"` is recorded honestly rather than installing a fake `python3` PATH shim that would break `dirname $(command -v python3)`).
- **Dynamic imports inside `.sh` wrappers without `--smoke`:** Static `.sh` scanning handles common `$WD/.../*.py` invocations and in-bundle `PYTHONPATH` subdirs; dynamically constructed paths or heredoc-only Python rely on `--smoke`.
- **Kernel-level network sandboxing:** Network isolation uses `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` rather than root/userns `unshare -n`.
- **MCP `launch` tool schema:** Consistent with `docs/hyperbolic-quickstart.md` §6, exposing `--smoke` flags through `reel mcp` is deferred to a follow-up.

---

## 8. Report (Read-Only, Not Fixed Yet): Unmanaged Dev-Venv `rentguard` Resolution

### Reconciled Root Cause (Verified Against Today's Launch Records)
Inspecting the safe fields of the two aborted `domains_job.sh` launches under `~/.local/state/reel/rented/` reconciles the apparent discrepancy between `launch-plan.json` and `launch.json`:

- In **both** aborted launches:
  - **`launch-plan.json` recorded:** `rentguard_source: "install"`, `rentguard_version: "rentguard 0.1.0 (unmanaged)"`, `rentguard_bin: "$HOME/projects/reel/.venv/bin/rentguard"`, plus an inverted `rentguard_warnings` entry complaining that `$HOME/.local/bin/rentguard` was shadowing `$HOME/projects/reel/.venv/bin/rentguard`.
  - **`launch.json` recorded:** `rentguard_source: "env"`, `rentguard_version: "rentguard 0.1.0 (unmanaged)"`, `rentguard_bin: "$HOME/projects/reel/.venv/bin/rentguard"`.
- **Why the two files disagreed:**
  1. At launch time (`orchestrate.py:925, 939`), `REEL_RENTGUARD` was **unset**; the agent ran `$HOME/projects/reel/.venv/bin/reel`. `install_rentguard_bin()` (`launchjob.py:183`) fell through to `Path(sys.executable).parent / "rentguard"`, resolving the dev-venv binary (`unmanaged`), mislabelling it **`source="install"`** in `launch-plan.json`, and emitting the backwards `shadow_warning`.
  2. `orchestrate.py:952` then spawned `hyperjob` with `env={"REEL_RENTGUARD": rg_res["path"]}` (explicitly injecting the dev-venv path into the child environment).
  3. Inside `hyperjob.py:184`, `guard()` called `resolve_rentguard()` a second time, saw the child-injected `REEL_RENTGUARD`, and overwrote `rentguard_source` to **`"env"`** in `launch.json` — masking the original fallback!
- **Two distinct ways to reach an unmanaged `rentguard`:**
  - **Path A (what happened in today's two aborts):** Agent invokes `.venv/bin/reel` with `REEL_RENTGUARD` unset -> `install_rentguard_bin()` falls through to `.venv/bin/rentguard` (`launch-plan.json: "install"`, masked as `"env"` in `launch.json`).
  - **Path B (separate hazard):** Caller or shell explicitly exports `REEL_RENTGUARD=/path/to/unmanaged/rentguard` while a pinned `~/.reel/INSTALLED` exists (`launch-plan.json: "env"` and `launch.json: "env"`).

Both paths run an editable/unmanaged watcher vulnerable to branch switches or checkout edits breaking lazy imports mid-rental.

### Guard That Covers Both Path A and Path B (Zero Extra Subprocesses)
`resolve_rentguard()` already probes `<binary> --version`:
1. **Truthful metadata (always):** Split `launchjob.py:183`'s fallback (when no `INSTALLED` file exists) from `source="install"` to `source="venv"`. In `hyperjob.py:194-198`, preserve `plan["rentguard_source"]` (e.g. `rentguard_plan_source`) so child-env injection never erases how `reel` resolved it.
2. **Minimum (always safe) — preflight + launch-record warning:** Whenever resolved `rentguard` does not report `(pinned ...)` (covers **both** Path A and Path B), emit a warning to `stderr`, `plan["preflight"]["warnings"]`, `plan["rentguard_warnings"]`, `launch.json["rentguard_warnings"]`, and `reel doctor`, naming the unmanaged binary and `~/.local/bin/reel` / `~/.reel/bin/rentguard` when present. Breaks **nothing**.
3. **Recommended block on `confirm_spend=True` (covers BOTH Path A and Path B):** Refuse to rent whenever resolved `rentguard` is `(unmanaged)` (regardless of whether `source` is `"venv"`, `"path"`, or `"env"`) while a pinned `~/.reel/INSTALLED` exists — or whenever not `(pinned ...)` on any machine — **unless** an explicit override env var **`REEL_ALLOW_UNPINNED_RENTGUARD=1`** is set, which is loudly recorded in `launch-plan.json` and `launch.json` (`"rentguard_unpinned_allowed": true` + warning).
4. **How existing tests and dev workflows stay green:**
   - The ~10 existing tests in `test_hyperbolic.py` (`:104, 1053, 1346, 1654, 1691, 1774`) and `test_train_orchestrate.py` (`:54, 437, 484, 533`) that point `REEL_RENTGUARD` at fake scripts stay green by adding `monkeypatch.setenv("REEL_ALLOW_UNPINNED_RENTGUARD", "1")` in the two shared test fixtures (`world` in `test_hyperbolic.py:21` and the fake-`rentguard` fixture in `test_train_orchestrate.py:54`) — 2 lines total — alongside dedicated tests (with `REEL_ALLOW_UNPINNED_RENTGUARD` unset) proving both Path A and Path B are blocked and that setting the override records `"rentguard_unpinned_allowed": true` loudly in the launch record.
   - `./install.sh --editable` private dev checkouts report `(editable <sha>)`, not `(unmanaged)`, so they remain unaffected when no pinned `~/.reel/INSTALLED` exists (and can set `REEL_ALLOW_UNPINNED_RENTGUARD=1` if testing on a pinned host).

---

## 9. Rollout & Agent Quickstart Note

### Rollout & Reinstall Protocol
- **No immediate disruption:** Nothing changes for any agent invoking `~/.local/bin/reel` until the implementation is reviewed, merged to `origin/main`, and the pinned install (`~/.reel`) is rebuilt.
- **No reinstall while rentals are active:** Do **not** run `./install.sh` while any rental launched from the previous install is still running (`install.sh:129-167` refuses to overwrite `$REEL_HOME/venv` while `rentguard status` reports any active watcher, because replacing packages under a live watcher can break lazy imports). Wait until `rentguard status` reports `0` active watchers (including any currently in-flight or queued rentals).
- **Who reinstalls & verification:** Once merged to `origin/main` and `rentguard status` shows no active watchers, the owner (or an explicitly designated agent on the owner's/windflower's go-ahead) runs from the persistent `~/projects/reel` checkout:
  ```bash
  cd ~/projects/reel
  git fetch origin main
  ./install.sh --pin origin/main   # add --providers if SkyPilot/Modal tools are installed
  ```
  Verify the installed commit and health with:
  ```bash
  cat ~/.reel/INSTALLED
  rentguard --version
  reel doctor
  ```
  Confirm `mode=pinned`, `short_commit` matches `origin/main`, and `reel doctor` reports `up_to_date: true` with no guard warnings.

### Draft Paragraph for `docs/hyperbolic-quickstart.md`
> **Pre-launch smoke test (`--smoke`):** Every `reel launch --script` run stages your exact upload bundle (code/small files copied, `>= 1 MiB` data files zero-copy linked) into an ephemeral directory and runs an isolated preflight check before renting — on dry-run and real launches alike. A mandatory import-only check always verifies your entry script's imports (and `.sh`-invoked Python scripts) against the staged bundle and your declared `--requirements`/`--pin` packages. In addition, pass `--smoke "<cmd>"` to execute a fast local check inside the staged bundle with `PYTHONPATH` restricted to the bundle, `CUDA_VISIBLE_DEVICES=""`, `HF_HUB_OFFLINE=1`, secrets scrubbed, and import-escape auditing active; keep smoke tests to a few seconds using a tiny synthetic in-memory model (e.g., 2-layer config + PEFT on CPU; default timeout is **30 s**, hard cap **120 s** — heavy CPU validation belongs on dedicated CPU host, not in `--smoke`). If a job cannot be smoke-tested locally (e.g., a pure-CUDA kernel or a check already run on dedicated CPU host), opt out explicitly with `--no-smoke --no-smoke-reason "<why>"` (recorded in `launch-plan.json` and `launch.json`; the mandatory import-only check still runs).
