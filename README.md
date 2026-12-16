# reel

One server for training and fine-tuning runs: **orchestrate, train, observe, analyse.** Agents use it through
MCP; people use a page served from the same process, and later a desktop app.

This repository holds three packages. Each does one kind of work:

| Package | What it is | Start here |
|---|---|---|
| [`packages/circuitreel`](packages/circuitreel/) | The tracker, trainer and analysis tool. Records a run, checks its inputs, probes it, analyses it, exports it | [README](packages/circuitreel/README.md) |
| [`packages/rentguard`](packages/rentguard/) | The guard. Watches a rented machine from a process of its own, holds the limits, stops the bill | [README](packages/rentguard/README.md) |
| [`packages/reel`](packages/reel/) | The product. The MCP server and the app that link the other two, and the orchestration that rents and launches | [README](packages/reel/README.md) |

reel does not train or probe anything itself, and it does not guard a machine on its own. Training and probing
are always circuitreel's, guarding is always rentguard's, and reel launches, joins and serves.
[docs/architecture.md](docs/architecture.md) is the full statement of that rule.

## Start here

[docs/first-run.md](docs/first-run.md) goes from nothing to a checked fine-tune on a rented GPU: install, connect
one provider, `reel doctor`, `reel first-run --cloud modal`, then your own data.
[docs/watching-a-run.md](docs/watching-a-run.md) says what can be seen while a run trains, which machine does the
probing, and what a snapshot weighs.

## Install

Python 3.11 or later for reel; circuitreel and rentguard alone run on older versions (see each README).

```bash
./install.sh --providers     # pinned non-editable install of HEAD (reel + rentguard linked into ~/.local/bin / REEL_BIN, plus SkyPilot + Modal); pass --pin <commit> to pin a specific commit or --editable for an in-place dev install
reel doctor                  # what is ready, installed commit/mode, and what to fix
```

By hand, for development:

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu      # or your usual torch
uv pip install -e packages/circuitreel -e packages/rentguard -e 'packages/reel[test,local]'
```

Any one package installs alone: `uv pip install -e packages/rentguard`.

## Tests

```bash
python -m pytest tests                      # the boundaries between the packages; needs only pytest
(cd packages/reel && python -m pytest -q tests)
(cd packages/rentguard && PYTHONPATH=src:tests python -m unittest discover -s tests)
(cd packages/circuitreel && python -m pytest -q tests)
```

## What has been run

Each package's README says what has and has not been run for real. In short: the whole loop has rented a GPU,
trained, been followed live and been torn down on Lambda, Hyperbolic and Modal; one 7B fine-tune has gone through
it; and the limits on time have ended real runs on Modal and Hyperbolic. The record is in
[packages/reel/README.md](packages/reel/README.md).

## Studies and papers

Research studies, papers, and standalone validation runs built with `reel` and `circuitreel` live in [j-asefa/em-weight-localization](https://github.com/j-asefa/em-weight-localization).

## Licence

MIT ([LICENSE](LICENSE)) across all three packages (`circuitreel`, `rentguard`, and `reel`).
