# Working in this repository

Three packages, one job each. Read [docs/architecture.md](docs/architecture.md) before adding code.

* **circuitreel** (`packages/circuitreel`): the model and the run. Recording, training templates, trackers,
  checks, probing, analysis, export.
* **rentguard** (`packages/rentguard`): the machine. Prices, launching (through SkyPilot where it can), provider
  APIs, limits, watching, ending a rental.
* **reel** (`packages/reel`): the product. The MCP server, the app, the index, events, jobs. It links the other two
  and re-implements nothing they do.

Only reel may import the other two. If reel needs something circuitreel or rentguard lacks, change that package.

`python -m pytest tests` at the root checks these rules; run it after any change that adds a module or an import.
Each package has its own tests and its own notes: follow `packages/circuitreel/CLAUDE.md` for circuitreel.
