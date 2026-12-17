# reel

Launch, guard, and inspect fine-tuning and training runs on rented GPUs or your own machine.

`reel` brings together three focused Python packages under one MIT-licensed monorepo. Each package has a single boundary ([docs/architecture.md](docs/architecture.md)) and installs either together or standalone:

| Package | What it does | Standalone? | Docs |
|---|---|---|---|
| **[`reel`](packages/reel/)** | **Orchestrator, CLI, MCP server, and web UI.** Plans GPU launches with spend gates, runs staged pre-launch smoke checks, copies records back, and joins training runs with machine telemetry. | Orchestrates the other two | [packages/reel/README.md](packages/reel/README.md) |
| **[`rentguard`](packages/rentguard/)** | **Out-of-process rental guard.** Watches an already-rented GPU from an independent process, streams kernel/GPU/job logs, enforces time/budget/hang/idle caps, syncs outputs before teardown, and terminates via provider APIs even if the launcher dies. | Yes (`rentguard`) | [packages/rentguard/README.md](packages/rentguard/README.md) |
| **[`circuitreel`](packages/circuitreel/)** | **Measured interpretability and run checking.** Records training trajectories without altering weights, runs input and reload checks, probes snapshots with causal interventions (ablation, activation patching, weight swapping, attribution), and exports offline HTML dashboards. | Yes (`circuitreel`) | [packages/circuitreel/README.md](packages/circuitreel/README.md) |

`reel` never trains or probes a model itself (`circuitreel` owns that) and never guards a rental alone (`rentguard` owns that in a separate process). `circuitreel` and `rentguard` do not depend on each other or on `reel`.

---

## Install

Requires **Python 3.11+** for `reel` (`circuitreel` and `rentguard` can be installed independently).

### Quick install (pinned copy in `~/.reel`)

```bash
git clone https://github.com/j-asefa/reel && cd reel
./install.sh --providers     # installs circuitreel, rentguard, and reel into ~/.reel;
                             # links `reel` and `rentguard` into ~/.local/bin;
                             # adds SkyPilot + Modal in a separate tools venv
reel doctor                  # checks environment, installed commit, and provider readiness
```

- Pass `./install.sh` without `--providers` if you only need local runs, `circuitreel`, or Hyperbolic.
- Pass `--pin <ref>` to pin a specific commit or ref, `--cuda` for local CUDA torch, or `--editable` for an in-place development checkout.
- `install.sh` refuses to overwrite `~/.reel/venv` while `rentguard status` reports an active watcher (unless `--force` is passed).

### Manual / development install (`uv`)

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu   # or your CUDA torch
uv pip install -e packages/circuitreel -e packages/rentguard -e 'packages/reel[test,local]'
```

Install any single package alone:

```bash
uv pip install -e packages/rentguard
uv pip install -e packages/circuitreel
```

---

## First run

### 1. Zero-spend local check (no account, no GPU required)

```bash
reel first-run --cloud here
```

Fine-tunes a small 135M model for 60 steps on your machine, records the run with `circuitreel`, runs input checks and probes, and confirms the full pipeline works before connecting a cloud provider.

### 2. Connect a provider and run on a rented GPU

Check what credentials each provider needs (zero spend):

```bash
reel doctor --deep
```

- **Modal:** run `~/.reel/tools/bin/modal token new`, then `reel first-run --cloud modal`.
- **Hyperbolic:** place your API key in `~/.hyperbolic/api_key` (or `~/.config/rentguard/hyperbolic.env`, mode `600`) and register `~/.ssh/hyperbolic_ed25519.pub` on your account. See [docs/hyperbolic-quickstart.md](docs/hyperbolic-quickstart.md) for staged dry-run planning (`reel launch ...`), pre-launch `--smoke` validation, `rentguard` spend ceilings (`~/.config/rentguard/config.json`), and `reel extend` / `reel terminate`.
- **Lambda / SkyPilot / Slurm:** configure `~/.lambda_cloud/lambda_keys` (plus `~/.config/rentguard/lambda.env` for `rentguard`) or `~/.slurm/config`. See [docs/first-run.md](docs/first-run.md) and [packages/reel/README.md](packages/reel/README.md).

Every `reel launch` without `--confirm-spend` (and `REEL_ALLOW_SPEND=1`) prints a dry-run plan and maximum cost and rents nothing.

### 3. Web UI and MCP server

```bash
reel serve                             # browser UI with per-machine sign-in token
reel app                               # desktop window (falls back to browser)
claude mcp add reel -- reel mcp        # expose reel tools to an MCP client
```

---

## Standalone package examples

- **Watch an already-rented GPU with `rentguard`:**
  ```bash
  rentguard start --provider hyperbolic --rental <RENTAL_ID> --key ~/.ssh/hyperbolic_ed25519 \
    --budget 15 --max-minutes 90 --hang-minutes 20 --follow '~/out/driver.log'
  rentguard status                     # live spend, per-GPU utilisation, and watcher health
  ```
- **Record and probe a fine-tune with `circuitreel`:**
  ```python
  import circuitreel
  circuitreel.watch(trainer, "runs/x")   # one line before trainer.train()
  ```
  ```bash
  circuitreel check runs/x               # input checks (no GPU)
  circuitreel probe runs/x               # held-out answers, retention, stopping
  circuitreel serve runs/x               # offline-exportable local dashboard
  ```

---

## Documentation

| Guide | What it covers |
|---|---|
| [docs/first-run.md](docs/first-run.md) | Step-by-step walkthrough from install to a checked fine-tune on a rented GPU |
| [docs/hyperbolic-quickstart.md](docs/hyperbolic-quickstart.md) | Shared Hyperbolic + `rentguard` workflow, spend caps, staged smoke checks, `reel extend`, `rentguard finish` |
| [docs/watching-a-run.md](docs/watching-a-run.md) | Live monitoring, probing after training vs. on a second GPU, snapshot sizes |
| [docs/architecture.md](docs/architecture.md) | Package boundaries and dependency rules |
| [packages/circuitreel/README.md](packages/circuitreel/README.md) | Recording, causal probing, weight swapping, reload verification, offline HTML demos |
| [packages/rentguard/README.md](packages/rentguard/README.md) | Watcher lifecycle, SSH/API reconciliation, incident reports, SkyPilot policy |
| [packages/reel/README.md](packages/reel/README.md) | MCP tools, experiment trackers, Slurm support, and what has and has not been run live |

---

## Tests

```bash
python -m pytest tests                                                          # package boundaries & rental-script guard
(cd packages/reel && python -m pytest -q tests)                                 # orchestrator, MCP, web, preflight
(cd packages/rentguard && PYTHONPATH=src:tests python -m unittest discover -s tests)  # watcher, providers, finish, policies
(cd packages/circuitreel && python -m pytest -q tests)                          # recorder, interventions, checks, templates
```

---

## Studies and results

Research studies, results and standalone validation runs conducted with `reel` and `circuitreel` live in a separate repository: **[j-asefa/em-repair-and-relapse](https://github.com/j-asefa/em-repair-and-relapse)**.

---

## Licence

MIT ([LICENSE](LICENSE)) across all three packages (`circuitreel`, `rentguard`, and `reel`).
