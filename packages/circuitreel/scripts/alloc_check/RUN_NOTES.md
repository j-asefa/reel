# Run notes: scripts/alloc_check (rev 3)

**Reviewer status:** APPROVED by antelope (review 3) for design, masks, runner and scorer at
`masks.json triples_sha256 da5fe4a30cb529ab4cfd30184017268a10f3bacf995a7ee483a6a3d26d9bd060`, tied to the files as
they stood at 15:46 on 8 Dec. `APPROVED_rev3.sha256` records every file's SHA-256 at that point; any later edit to
the runner, scorer or §5 needs a re-check. Files are uncommitted; the freeze commit is recorded when the plan is
frozen.

**Owner decisions (8 Dec):** §6 spend approved, including judges at ≈ $27 (high $41); launch tooling **Option
B** (Stage 1B's tools with job-specific edits only). `launch_alloc.sh` and `guard_alloc.sh` are therefore not used
for this run.

**Option B as run.** Rent with `scripts/hyperbolic.py` (reel-grebe copy, unchanged), `rentguard start
--no-terminate --budget 95 --max-minutes 180` at once (record only), copy and start by hand with the commands of
`launch_alloc.sh` steps 5–6, watch with `watch_alloc.py`. `watch_alloc.py` is `iter_prune/watch_stage1b.py`
(reel-grebe, ran 2 Dec) with these lines changed and nothing else: docstring header (2), remote paths
`~/stage1b/out` → `~/alloc/out` (5, 6, 77, 124), overrun-note default 5.22 h → 2.42 h = 1.5 × the $58 top GPU
estimate (13, 93), usage line (15), log and terminate-reason labels (111, 118, 154, 162). *(2026-12-09: `watch_alloc.py` was removed from the repository because tests/test_rental_inventory.py forbids new per-study watchers. It is fully reconstructible from `iter_prune/watch_stage1b.py` plus the line changes listed here; its last version is in commit 5c24636.)* Inherited behaviour, kept
as it ran: an unreachable box counts as no progress, so after 45 minutes it tries to copy and then terminates
(unlike rentguard's Hyperbolic advice to leave an unreachable rental for a refund ticket).

## Bootstrap: `run_alloc_8x.sh` against `iter_prune/run_stage1b_8x.sh` (ran cleanly on 2 Dec)

Unchanged: `set -u` driver structure, `out/DONE` and `DRIVER_END` markers, GPU count check, apt lock wait,
venv/uv logic, 45 s throttle check, one prefetch of datasets and base before workers, per-adapter adapter prefetch,
8 workers per adapter with `wait`, merge, `fail()` codes.

Changed (21 hunks, all job-specific except the install):

| Lines (Stage 1B → alloc) | Change |
|---|---|
| 2–5 → 2–7 | Header comment. |
| 7 → 9 | `WORK=~/alloc` instead of `~/stage1b`. |
| 15–16 → 17–20 | GPU name read once; **new check: stop (exit 9) unless the GPUs are H200s** (the parity gate needs Stage 1B's GPU model). |
| 33–34 → 37–43 | **Package install:** `pip install -r stage1b-pip-freeze.txt` (Stage 1B's own `pip freeze`, 70 packages) and a strict `pip freeze` comparison (exit 9 on any difference), instead of Stage 1B's nine explicit pins. Checked off the rental: `uv pip compile` of the file for Python 3.12 / manylinux x86-64 resolves to exactly the same 70 pins, nothing added or changed. Remaining risk: a provider image with another Python could resolve differently; that stops at exit 9 within minutes. |
| 37–38, 40, 44 → 46–51 | Environment: `PYTHONPATH` to this repo's `src` and `arm2`; drops `A2_PROVIDER`, `A2_COMMIT` and the separate freeze write (now done above). |
| 57–58 → 64 | Log text. |
| 70–80 → 76–86 | Paths: runner `alloc_check/alloc_run.py`, `masks.json`, Stage 1B stored files under `~/alloc/stage1b`, required files `A.json`, `stage1b_held.json`, `stage1b_specs.json`, `prompt_ids.sha256`. |
| 89–115 → 95–110 | Worker command `alloc_run.py ... --masks --stage1b-dir` (no Stage 1B speed benchmark or reference file), merge command, final log line. |

## Launch and watch: the owner's choice

The owner's rule (stated to antelope today): no launch, node or watch script written from scratch; use
rentguard/reel, or copy the last script that ran cleanly and change only job-specific lines, recording the source
and the differing lines.

* **Option A — the new pair as reviewed.** `launch_alloc.sh` (rent, `rentguard start` at once, SSH wait, guard
  started detached, copy, start, EXIT trap that terminates and confirms on any failure after SSH) and
  `guard_alloc.sh` (ends the rental with `rentguard finish` on `DONE`, 45 min without progress, or 170 min). Uses
  rentguard throughout; reviewed by antelope; stub-tested on seven control-flow cases; **never run against a real
  rental**. Needs the owner's explicit acceptance under the rule.
* **Option B — Stage 1B's tools, job-specific edits only.** Rent with `scripts/hyperbolic.py rent` (ran 2 Dec),
  start `rentguard start --no-terminate` at once (record), copy the files and start the driver by hand with the
  same `rsync`/`ssh` commands as Option A's steps 5–6, and watch with `watch_alloc.py`: a copy of
  `iter_prune/watch_stage1b.py` (ran 2 Dec) with `~/stage1b` → `~/alloc` (about four lines), its labels and its
  overrun note changed, and nothing else. It ends the rental through the Hyperbolic API on `DONE` or after 45
  minutes without progress. Fits the rule; it has no launcher failure trap, so the agent does the rent-to-start
  steps by hand and terminates at once if any fails.

Recommendation: **Option B**, because it meets the rule without an exception and its watcher has ended a real
rental cleanly. Option A's extra protection (the failure trap) matters most when nobody is watching the launch;
here the agent runs the launch steps in the foreground and can act on a failure directly.

## Ways the run can end with no data, and what each costs

GPU at $35.92/hr; judges cost nothing in these cases (judging runs only after outputs arrive).

| Ending | When it is detected | Approximate cost | What happens next |
|---|---|---|---|
| Environment mismatch (driver exit 9: not H200, pinned install failed, `pip freeze` differs) | 5–10 min after the driver starts | ≈ $4–8 | Rental ended; agent reports the freeze diff to the owner; no retry without an amendment. |
| Parity-gate miss on the first adapter (runner exit 5) | ≈ 20–25 min in (after the 28 GB download and the first gate) | ≈ $12–15 | Rental ended; agent reports per-task token differences; no fallback regeneration under this plan (§7a). |
| Box unreachable (SSH fails for 15 min) | any time | $35.92 per hour until the owner acts | Not terminated (Hyperbolic refunds need the rental running); `ALERT`; owner files a ticket with rentguard's `incident.md`. |

A hang (no output change for 45 min) ends with partial outputs and costs at least the 45 idle minutes (≈ $27) on
top of the time already run.

## As run (8 Dec)

Option B as above. Two rent requests failed with a provider error (no 8× H200 offering in the requested region; nothing created); the third succeeded. The rentguard record-only watch started about a minute after the rent (it needed `--env-file` for its token). A reused machine address needed a run-specific `known_hosts`. The driver's environment check passed (empty `pip freeze` diff), the parity gate showed 0 token differences on all three adapters, and the watcher ended the rental after `DONE=0` and confirmed it was no longer listed. GPU about $28.78; judges $22.73. The scorer was interrupted twice by agent-session restarts and resumed from its label cache. Rental ids, hosts and regions are kept out of this repo.
