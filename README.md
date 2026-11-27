# reel

One server for training and fine-tuning runs: **orchestrate, train, observe, analyse.** Agents use it through
MCP; people use a page served from the same process, and later a desktop app.

This repository holds three packages. Each does one kind of work:

| Package | What it is | Start here |
|---|---|---|
| [`packages/circuitreel`](packages/circuitreel/) | The tracker, trainer and analysis tool. Records a run, checks its inputs, probes it, analyses it, exports it | [README](packages/circuitreel/README.md) |
| [`packages/rentguard`](packages/rentguard/) | The orchestrator and guard. Rents and launches on GPU providers, watches the machine, stops the bill | [README](packages/rentguard/README.md) |
| [`packages/reel`](packages/reel/) | The product. The MCP server and the app that link the other two | [README](packages/reel/README.md) |

reel does not train, probe or rent anything itself. Probing is always circuitreel's, orchestration and guarding
are always rentguard's, and reel joins them. [docs/architecture.md](docs/architecture.md) is the full statement
of that rule, including the parts of reel that do not follow it yet.

## Install

Python 3.11 or later for reel; circuitreel and rentguard alone run on older versions (see each README).

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu      # or your usual torch
uv pip install -e packages/circuitreel -e packages/rentguard -e 'packages/reel[test]'
```

Any one package installs alone: `uv pip install -e packages/rentguard`.

## Tests

```bash
python -m pytest tests                      # the boundaries between the packages; needs only pytest
(cd packages/reel && python -m pytest -q tests)
(cd packages/rentguard && PYTHONPATH=src:tests python -m unittest discover -s tests)
packages/circuitreel/scripts/remote-test.sh  # circuitreel's suite runs on its test machine; see its CLAUDE.md
```

## What has been run

Each package's README says what has and has not been run for real. In short: the whole loop has rented a GPU,
trained, been followed live and been torn down on Lambda, Hyperbolic and Modal; one 7B fine-tune has gone through
it; and the limits on time have ended real runs on Modal and Hyperbolic. The record is in
[packages/reel/README.md](packages/reel/README.md).
