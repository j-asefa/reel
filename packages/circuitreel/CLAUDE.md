# circuitreel

circuitreel lives in `packages/circuitreel` of the reel repository. Paths below are relative to that folder.
What belongs in this package and what does not: `docs/architecture.md` at the repository's root.

## Running tests

Run the circuitreel test suite from `packages/circuitreel`:

    python -m pytest -q tests
    python -m pytest -q tests/test_recorder.py -k batched

## Hyperbolic GPU rentals

Do not add per-study Hyperbolic launchers, watchers, or node bootstrap scripts under `scripts/`. Use
`reel launch --cloud hyperbolic` and `rentguard` as documented in `docs/hyperbolic-quickstart.md` (at the
repository root).
