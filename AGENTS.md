# Working in this repository

Three packages, one job each. Read [docs/architecture.md](docs/architecture.md) before adding code.

* **circuitreel** (`packages/circuitreel`): the model and the run. Recording, training templates, trackers,
  checks, probing, analysis, export.
* **rentguard** (`packages/rentguard`): the guard. Watching a rented machine from a process of its own, limits,
  ending a rental. It does not rent or launch.
* **reel** (`packages/reel`): the product. The MCP server, the app, the index, events, jobs, and orchestration
  (prices, launching through SkyPilot or a provider's API, the pinned environment). It re-implements nothing the
  other two do: no training script, no probe, no watcher of its own.

Before saying what can be seen while a run trains, where a probe runs or what has to be copied, read
[docs/watching-a-run.md](docs/watching-a-run.md). It is the one statement of that; when a tool's behaviour changes
it, change that page and the server's `INSTRUCTIONS` in the same commit.

Only reel may import the other two. If reel needs something circuitreel or rentguard lacks, change that package.

`python -m pytest tests` at the root checks these rules; run it after any change that adds a module or an import.
Each package has its own tests and its own notes: follow `packages/circuitreel/CLAUDE.md` for circuitreel.
