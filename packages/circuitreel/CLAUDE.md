# circuitreel

circuitreel lives in `packages/circuitreel` of the reel repository. Paths below are relative to that folder.
What belongs in this package and what does not: `docs/architecture.md` at the repository's root.

<!-- gstack:verify: scripts/remote-test.sh -->

## Tests run on the cpu-test-vm VM, not locally

All tests run on the dedicated test VM `cpu-test-vm` through `scripts/remote-test.sh`.
The script rsyncs the working tree (no `.git`, `.venv`, `runs/` or `spike_out/`)
to its own directory there (`~/circuitreel-tests-reel` for a working tree named `reel`,
`~/circuitreel-tests-reel-x` for one named `reel-x`), and runs pytest with one shared environment,
`~/.circuitreel-test-venv`, bootstrapped the first time or when `pyproject.toml` changes. The
test VM has a 25 GB disk: do not create another environment there. Extra arguments go to pytest:

    scripts/remote-test.sh                                 # full suite
    scripts/remote-test.sh tests/test_recorder.py -k batched

Access is through the SSH alias `cpu-test-vm` in `~/.ssh/config`, using
`~/.ssh/cpu_test_key`. That key is VM-scoped on exe.dev (`ssh-key add --vm=cpu-test-vm`)
and expires 2026-12-21. To renew it, re-add the public key with the same command.

Training demos and benchmarks may still run on test-host. Timings in the README say which
machine produced them.

## Hyperbolic GPU rentals

Do not add per-study Hyperbolic launchers, watchers, or node bootstrap scripts under `scripts/`. Use
`reel launch --cloud hyperbolic` and `rentguard` as documented in `docs/hyperbolic-quickstart.md` (at the
repository root). Existing finished-study scripts stay untouched as historical records.
