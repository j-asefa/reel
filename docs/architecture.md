# Three packages, one job each

This repository holds three packages. Each does one kind of work, and no package does another's.

| Package | It owns | It never does |
|---|---|---|
| [circuitreel](../packages/circuitreel/) | Everything about the model and the run: recording a training run, the training templates, the tracker integrations (Trackio where possible), input checks, probing, analysis and export | Rent, launch, stop or watch a machine. Serve an MCP server or an app |
| [rentguard](../packages/rentguard/) | Guarding a rented machine: watching it from a process of its own, the limits on time and spend, ending the rental, and the evidence it keeps | Rent or launch anything. Load a model, read a run's records, or know what a probe is. Serve an MCP server or an app |
| [reel](../packages/reel/) | The product: the MCP server and the app. The index of runs, one stream of events from both sides, jobs that start exactly once, the link between a run and its machine, and orchestration: prices, launching on a provider (through SkyPilot wherever SkyPilot can), the pinned environment, and copying a run's records back | Train, record, probe or analyse a model. Guard a machine on its own: every launch hands the machine to rentguard where rentguard can watch it |

reel is the only package a user of the product installs by name. circuitreel and rentguard each still install
and work alone, with their own commands, and neither needs reel.

## Who may use whom

```
reel  ──uses──▶  circuitreel
  └────uses──▶  rentguard
```

circuitreel and rentguard do not use each other, and neither uses reel. When the two sides have to meet, reel
does the joining. The one thing that crosses is a rental's id: a run may record it as a plain string it was handed
(`CIRCUITREEL_RENTAL`), without knowing what it refers to.

reel reaches the others in three ways, and no fourth:

* **their commands**, run as jobs: `circuitreel probe`, `circuitreel checkpoint`, a training template from
  `circuitreel.templates`, `rentguard start`, `rentguard attach`;
* **rentguard's providers**, to ask what state a rental is in and to end it: `rentguard.providers.Modal` is how
  reel stops a Modal run;
* **what they write and the functions that read it**: a run directory through `circuitreel.checks`,
  `circuitreel.offline` and `circuitreel.stats`; a watch directory through its `status.json` and `events.jsonl`.

## Where new code goes

Ask what the code touches.

| The code... | Package |
|---|---|
| loads, trains, records, probes, compares or exports a model | circuitreel |
| is a training script or template | circuitreel |
| sends a run's numbers to a tracker | circuitreel |
| watches a machine that is already rented, or decides from outside that it should stop | rentguard |
| knows a provider's prices, rents or launches on it, or sets a machine up | reel |
| is an MCP tool, a page, an event, a job row or an index | reel |
| needs both a run and a machine to answer | reel, by calling the other two |

If the answer is two packages, split the code. reel must not contain a second way of doing something one of the
others already does: if circuitreel's probe or rentguard's guard lacks what reel needs, the change is made there.

## Orchestration and the guard

Orchestration lives in reel, in `packages/reel/src/reel/`: `orchestrate.py` (offers, the launch plan, the spend
gate, terminate), `launchjob.py` (SkyPilot), `hyperjob.py` (Hyperbolic's own API), `modaljob.py` (Modal),
`mirror.py` (copying a run back) and `environment.py` with `environment.lock` (the pinned environment a rented
run trains in).

The guard lives in rentguard and must stay a separate process from the launch job. A launch job ends what it
launched: at the end of the run, at `max_hours`, or when it is cancelled. That is not the guard. The guard is what
ends the rental when the launch job is gone. On 27 November 2026 a launch job was killed outright on Hyperbolic
and rentguard still ended the rental, because it was a process of its own. So reel never grows a watcher of its
own for a provider rentguard can watch: `launch` starts rentguard and records its watch.

Two things follow from this split, and both are built:

1. **Modal has a guard.** A Modal run is a container with nothing to greet over SSH, so rentguard has a provider
   for it (`rentguard.providers.Modal`) whose watch keeps only the limits and a confirmed stop. An app started by
   `modal run` can be stopped only by its id; finding it is rentguard's, and reel's launch job uses the same
   provider for its own teardown. Three things end a Modal run, in order: the launch job at `max_hours`, rentguard
   five minutes later, and Modal's own function timeout ten minutes later.
2. **Probing happens where the snapshots are.** A 7B model cannot be probed on the launching machine's CPU, and
   moving snapshots is the expensive part. So a rented run is probed on its own machine when training ends, by
   default; a second rented GPU can follow it live instead, pulling snapshots straight from the trainer; and
   `launch_probe` asks a later question of a run whose snapshots are here. In all three the probing is
   `circuitreel probe`, unchanged, and reel only arranges the machine and the copying.

Nothing in reel does another package's work today. `tests/test_boundaries.py` keeps it so: it fails if reel gains
a module nobody has placed, a training script, or an import of a model library.

## How the packages are kept apart

* **Each is its own distribution.** Its own `pyproject.toml`, version, command, README and tests, in its own
  folder under `packages/`. `pip install packages/rentguard` installs rentguard and nothing else.
* **The workspace only links them for development.** The root `pyproject.toml` has no code and no dependencies of
  its own.
* **Each package's tests run alone**, from its own folder, with only that package's dependencies.
* **The boundary is checked.** `python -m pytest tests` at the root reads the source and fails on an import that
  crosses the wrong way, a dependency that should not be declared, an unaccounted module in reel, or a training
  script or model library inside reel.
* **Guidance travels with the package.** `packages/circuitreel/CLAUDE.md` says how circuitreel is tested; an
  agent working in one package reads that package's notes.

## Where the history is

circuitreel and rentguard were brought in with their full history on 27 November 2026, from circuitreel `d975c05`
and rentguard `e33f5ef`. The old repositories were then archived on GitHub: they can be read and cloned, and
nothing more can be pushed to them. Only each `main` was brought in. Branches that were not merged stayed behind
there; one is brought over by fetching it from the old repository and merging it with
`git merge -s subtree`, or by applying its patches under `packages/<name>/`.
