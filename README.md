# reel

Working name. One server for training and fine-tuning runs, meant to cover four things: orchestrate, train,
observe and analyse. Agents use it through MCP; a desktop app will use a web API over the same functions.
It is built on [circuitreel](https://github.com/j-asefa/circuitreel) (what happened inside the run) and
rentguard (what happened to the rented machine).

The design is circuitreel's `docs/mcp-design.md` (PR #5 there). **Only its first step is built:** registering
runs and reading them.

## What works

Five MCP tools over run directories recorded with `circuitreel.watch`:

| Tool | What it returns |
|---|---|
| `register_run(path, name, rental, stall_after_s)` | the run's `run_id`; the same directory always gives the same id |
| `list_runs(state)` | registered runs with kind, state and step |
| `run_status(run_id)` | training state, step, loss, newest snapshot, how many input checks fired, the last probe's results |
| `findings(run_id)` | circuitreel's input checks with their evidence, and the rules that could not be applied |
| `series(run_id, names, from_step, to_step, max_points)` | the numbers the trainer logged, thinned |

Both kinds of watched run are taken: one with circuitreel's own snapshots (`spool.json`) and one that points at
the Trainer's checkpoints (`weights.json`). A Trainer folder never recorded with `watch` is refused.

Replies carry a `schema` name and `as_of`; fields are only ever added; `null` means not recorded. No reply
holds rows of the training data.

## What does not exist yet

Events and `wait_for_event`; jobs (`start_probe`, `start_following`, `start_export`, `verdicts`); the link to
rentguard's data (`machine` is always `null`); the web API; orchestration and training.

## Install and run

Python 3.11 or later. circuitreel is not on PyPI, and the fields this reads were added on its branch
`feat/manifest-identity-live` (PR #6); runs recorded by older versions still register.

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu      # or your usual torch
uv pip install "circuitreel @ git+https://github.com/j-asefa/circuitreel@feat/manifest-identity-live"
uv pip install -e '.[test]'
reel-mcp                                    # the MCP server, on stdio
```

For Claude Code: `claude mcp add reel -- /path/to/reel/.venv/bin/reel-mcp`.

The server keeps its registrations in one SQLite file under `~/.local/state/reel/` (`REEL_STATE` overrides the
directory). The run directories stay the record.

## Tests

```bash
pytest -q tests
```

Ten tests against four run directories that circuitreel wrote (two before it recorded run ids and times, two
after; `tests/fixtures/README.md`), including one through an in-process MCP client. Weight files are not in the
fixtures and no test loads a model. Not tested: a run that is still training, a rented run, any GPU.

## Layout

```
src/reel/runs.py     the functions: locate, identity, register_run, list_runs, run_status, findings, series
src/reel/shapes.py   what they return (pydantic models; these are the tools' output schemas)
src/reel/index.py    the SQLite index
src/reel/server.py   the MCP layer: one decorated wrapper per function
```
