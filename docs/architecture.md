# Three packages, one job each

This repository holds three packages. Each does one kind of work, and no package does another's.

| Package | It owns | It never does |
|---|---|---|
| [circuitreel](../packages/circuitreel/) | Everything about the model and the run: recording a training run, the training templates, the tracker integrations (Trackio where possible), input checks, probing, analysis and export | Rent, launch, stop or watch a machine. Serve an MCP server or an app |
| [rentguard](../packages/rentguard/) | Everything about the machine: prices, launching on a provider (through SkyPilot wherever SkyPilot can), each provider's own API, limits on time and spend, watching a rental, ending it, the evidence it keeps | Load a model, read a run's records, or know what a probe is. Serve an MCP server or an app |
| [reel](../packages/reel/) | The product: the MCP server and the app. The index of runs, one stream of events from both sides, jobs that start exactly once, and the link between a run and its machine | Train, record, probe or analyse a model. Rent, launch, stop or watch a machine |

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

reel reaches the others in two ways, and no third:

* **their commands**, run as jobs: `circuitreel probe`, `circuitreel checkpoint`, `rentguard start`,
  `rentguard attach`;
* **what they write and the functions that read it**: a run directory through `circuitreel.checks`,
  `circuitreel.offline` and `circuitreel.stats`; a watch directory through its `status.json` and `events.jsonl`.

## Where new code goes

Ask what the code touches.

| The code... | Package |
|---|---|
| loads, trains, records, probes, compares or exports a model | circuitreel |
| sends a run's numbers to a tracker | circuitreel |
| knows a provider, a price, a GPU type, SSH, SkyPilot or a bill | rentguard |
| decides that a machine should stop | rentguard |
| is an MCP tool, a page, an event, a job row or an index | reel |
| needs both a run and a machine to answer | reel, by calling the other two |

If the answer is two packages, split the code. reel must not contain a second way of doing something one of the
others already does: if circuitreel's probe or rentguard's guard lacks what reel needs, the change is made there.

## What is on the wrong side today

reel was first written as one piece, and these modules do rentguard's or circuitreel's work. They work and have
been run for real, so they stay until each is moved with its tests. The list only shrinks; `tests/test_boundaries.py`
holds the same list and fails if a module is added to reel without a decision, or leaves without the list changing.

| In `packages/reel/src/reel/` | Goes to | What moves |
|---|---|---|
| `orchestrate.py` | rentguard | offers, the launch plan, the spend gate and terminate. reel keeps the tool that calls it |
| `launchjob.py` | rentguard | one rental through SkyPilot |
| `hyperjob.py` | rentguard | one rental through Hyperbolic's own API |
| `modaljob.py` | rentguard | one run on Modal, and stopping a Modal app by its id |
| `mirror.py` | rentguard | copying a run's records back from the machine |
| `environment.py` | rentguard | installing the pinned environment on a machine. The lock itself (`environment.lock`) goes to circuitreel, since it lists what circuitreel needs to train and probe |
| `templates/lora.py` | circuitreel | the LoRA training template, with its Trackio reporting |

Three things the moves have to settle:

1. **A Modal run is not a rented machine.** rentguard watches a machine over SSH. A Modal run is a container with
   nothing to greet, so rentguard needs a second kind of provider for it.
2. **The guard stays in a process of its own.** On 27 November 2026 a launch job was killed outright on Hyperbolic
   and rentguard still ended the rental, because it was a separate process. Sharing a package with the launcher is
   fine. Sharing a process is not.
3. **Probing on a rented GPU.** A 7B model cannot be probed on the launching machine's CPU. circuitreel does the
   probing; rentguard supplies the machine; reel asks for both.

## How the packages are kept apart

* **Each is its own distribution.** Its own `pyproject.toml`, version, command, README and tests, in its own
  folder under `packages/`. `pip install packages/rentguard` installs rentguard and nothing else.
* **The workspace only links them for development.** The root `pyproject.toml` has no code and no dependencies of
  its own.
* **Each package's tests run alone**, from its own folder, with only that package's dependencies.
* **The boundary is checked.** `python -m pytest tests` at the root reads the source and fails on an import that
  crosses the wrong way, a dependency that should not be declared, or an unaccounted module in reel.
* **Guidance travels with the package.** `packages/circuitreel/CLAUDE.md` says how circuitreel is tested; an
  agent working in one package reads that package's notes.

## Where the history is

circuitreel and rentguard were brought in with their full history on 27 November 2026, from circuitreel `d975c05`
and rentguard `e33f5ef`. Their old repositories were left as they were. A commit made there afterwards can be
brought over with

    git subtree pull --prefix=packages/circuitreel https://github.com/j-asefa/circuitreel.git main

Only each `main` was brought in. Branches that were not merged stayed behind in the old repositories.
