# Independent probe study: results (2026-11-24)

Protocol: [independent-probe-study.md](independent-probe-study.md). Amendments D to O: [independent-probe-amendments.md](independent-probe-amendments.md).
Scored 2026-11-24 with `score_all.py` (committed in 4394cab before it was run). Raw outputs: `~/.ip-study/results/`
(`primary.json`, `secondary.json`, `rows.json`). This page reports what the preregistered analysis produced; it adds
no post hoc analysis.

## Result

| Study | Preregistered status | Why |
|---|---|---|
| Primary (60 fine-tunes, 180 judges) | **Inconclusive** | Manipulation check failed: 40 effective faults, but missing end token had 0 of the 8 required |
| Secondary (15 lesion cases, 45 judges) | **Inconclusive** | 7 effective lesions of the 8 required, and 1 attention lesion of the 3 required |

In both studies `score.py` stops at the manipulation check, so **no arm comparison (C against B, A against C) was
computed**. The study does not show that probe answers or interventions help diagnosis, and it does not show that they
do not.

## Primary: manipulation check

Clean runs: mean field accuracy 0.991 (bar 0.85), stop rate 1.0 in all 10.

| Fault | Effective (of 10) | Rule |
|---|---|---|
| Wrong template | 10 | accuracy at least 0.15 below clean |
| Answer not trained | 10 | same |
| High learning rate | 10 | same |
| Uninformative labels | 10 | same |
| **Missing end token** | **0** | stop rate below 0.5 **and** accuracy within 0.10 of clean |

All 10 missing-end-token runs had stop rate 0.0, as intended, and field accuracy 0.0. **The 0.0 is a scoring
artifact, not a failed fault.** `task.score` parses the whole generation as JSON; a model that does not stop writes the
correct object and keeps going (for example `{"city":"Kyoto","priority":"normal"}.\nAnswer: ...`), so the parse fails.
Parsing only the first JSON object gives 0.995 on the one run checked. The frozen rule for this fault therefore could
not pass; this was not caught when the protocol was frozen.

## Secondary: lesion check

Lesion takes effect when held-out accuracy drops by at least 0.15 and restoring its site returns accuracy to within
0.02 of the unlesioned checkpoint.

| Lesion (x -4) | Seed 100 | Seed 101 | Seed 102 | Effective |
|---|---|---|---|---|
| MLP layer 6 | 0.995 → 0.0 | 0.995 → 0.0 | 0.97 → 0.0 | 3 |
| MLP layer 20 | 0.995 → 0.0 | 0.995 → 0.0 | 0.97 → 0.0 | 3 |
| Attention head 0, layer 6 | 0.995 → 0.925 | 0.995 → 0.445 | 0.97 → 0.96 | 1 |
| Attention head 0, layer 20 | 0.995 → 0.975 | 0.995 → 0.99 | 0.97 → 0.96 | 0 |

Restoring the true site returned accuracy exactly to the unlesioned value in every case, and the three unlesioned
controls were unchanged. Scaling one attention head by -4 is too weak to break this model in most seeds.

## What the study did establish (engineering, not findings about diagnosis)

- **Reproducibility gate:** every machine passed `circuitreel preflight` on an NVIDIA RTX A6000 (two fresh processes
  gave identical records).
- **Pipeline:** 60 of 60 primary runs and 15 of 15 lesion cases collected with verified SHA-256 inventories; 180 of 180
  primary and 45 of 45 lesion verdicts passed their schema checks (Claude Sonnet 5.5, high effort, isolated per packet).
- **Operational faults found and fixed during the run** (amendments E to M): per-rental limit shorter than a job; finish
  exit 3 treated as failure; the dollar ceiling never enforced; Lambda HTTP 429 ending the orchestrator; stale SSH host
  keys from reused IP addresses; rentguard's launch policy overriding autodown; lesion records written without probing.
  Lost runs (9 machines) were rerun with identical data before any outcome was seen.

## Changes from the protocol (see amendments)

- Judge model: Claude Sonnet 5.5 at high effort instead of Sol 6.2 (amendment J, L). Within-study arm comparisons would
  be unaffected; results are not comparable with the earlier Sol 6.2 studies.
- Lesion records rerun after the first run recorded no observations (amendment M).
- `uninformative_labels-101` counts the verified rerun; the first copy was incomplete.

## Cost

| Item | Amount |
|---|---|
| GPU, measured by rentguard (85 rentals, from watch start, excludes Lambda's terminating state) | $136.60 |
| GPU, orchestrator ledger (adds 20 minutes of terminating per machine, assumed billed) | $162.65 |
| Approved ceiling | $200 |
| Judges (225 `claude -p` runs on the owner's Max subscription; API-price estimate, not billed) | $19.41 |

## What a follow-up would need

1. Score fields from the first JSON object (or report validity and stopping separately) so the missing-end-token rule
   can pass.
2. Lesions strong enough to take effect in attention: a whole attention layer, or a larger factor, chosen before outcomes.
3. A preregistered protocol for both, frozen and smoke-checked as this one was.
