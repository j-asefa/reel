# Independent probe study: results (2026-11-24)

Protocol: [independent-probe-study.md](independent-probe-study.md). Amendments D to O: [independent-probe-amendments.md](independent-probe-amendments.md).
Scored 2026-11-24 with `score_all.py` (committed in 4394cab before it was run). Raw outputs: `~/.ip-study/results/`
(`primary.json`, `secondary.json`, `rows.json`). The sections up to [Cost](#cost) report what the preregistered
analysis produced. A clearly marked [post hoc section](#post-hoc-analysis-not-preregistered) follows them.

## Result

| Study | Preregistered status | Why |
|---|---|---|
| Primary (60 fine-tunes, 180 judges) | **Inconclusive** | Manipulation check failed: 40 effective faults, but missing end token had 0 of the 8 required |
| Secondary (15 lesion cases, 45 judges) | **Inconclusive** | 7 effective lesions of the 8 required, and 1 attention lesion of the 3 required |

In both studies `score.py` stops at the manipulation check, so **no arm comparison (C against B, A against C) was
computed**. The preregistered analysis does not show that probe answers or interventions help diagnosis, and it does
not show that they do not. Post hoc, the unreported verdicts point to no advantage on these five faults (see
[below](#post-hoc-analysis-not-preregistered)); that is not a preregistered result.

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
- **Effective batch size was 32, not 16** (found 2026-11-24, after scoring; amendment P). Every run's training log
  shows gradient accumulation 2 and 4.69 epochs. It applies equally to every condition, so the arm comparisons are not
  affected; the protocol's "effective batch 16" and amendment A.2's "2.34 epochs" misstate what was run.

## Cost

| Item | Amount |
|---|---|
| GPU, measured by rentguard (85 rentals, from watch start, excludes Lambda's terminating state) | $136.60 |
| GPU, orchestrator ledger (adds 20 minutes of terminating per machine, assumed billed) | $162.65 |
| Approved ceiling | $200 |
| Judges (225 `claude -p` runs on the owner's Max subscription; API-price estimate, not billed) | $19.41 |

## Follow-ups run on 2026-11-24 (exploratory; none changes the verdicts above)

All are under `scripts/independent_probe/`, each with a plan committed before its runs.

| Follow-up | Result | Write-up |
|---|---|---|
| Arm D, post hoc: B's files plus training records rebuilt on a CPU | 49 of 50 faults named, B 40 | `posthoc/armd_results.md` |
| Arm D, prospective: records captured, B judged beside it, seeds 111 to 113 | 15 of 15, B 11 | `prospective/results.md` |
| Pilot 2: six subtler faults, one seed | only a backdoor took and was missed; a dataset scan caught it in 2 of 3 | `pilot2/pilot_results.md` |
| Forgetting test and three-seed replication | the clean setup damages the base model; all predictions held | `forget/replication_results.md`, `docs/forgetting.md` |
| Weight statistics (layer-0 token sensitivity, intruder dimensions) | neither showed anything; both dropped | `pilot2/pilot_results.md`, `forget/weights_results.md` |

## What a follow-up would need

1. Score fields from the first JSON object (or report validity and stopping separately) so the missing-end-token rule
   can pass. The existing data needs no new runs for this: it has been rescored post hoc, below.
2. Lesions strong enough to take effect in attention: a whole attention layer, or a larger factor, chosen before outcomes.
   See the caveat on what localising a lesion shows, below.
3. Faults the baseline does not already catch. Arm B diagnosed four of these five families perfectly (below); the same
   five faults would hit the same ceiling.
4. Each fault's manipulation check run end to end on the development seed before the main stage. That would have caught
   the parsing rule.
5. A preregistered protocol for all of the above, frozen and smoke-checked as this one was.

## Post hoc analysis (not preregistered)

**Everything in this section was computed after the preregistered result was known. It cannot change the preregistered
verdicts above, which stay inconclusive.** Script: [`scripts/independent_probe/posthoc/rescore.py`](../scripts/independent_probe/posthoc/rescore.py),
output: [`posthoc/output.txt`](../scripts/independent_probe/posthoc/output.txt). Run from `scripts/independent_probe`
with `python3 -I posthoc/rescore.py`; it reads `~/.ip-study/results/rows.json` and each collected run's `train.json`.
It changes one thing: a run's field accuracy is taken from the first JSON object in each generation
(`json.JSONDecoder().raw_decode`). Everything else is `score.py` unchanged. Two separate runs of the script gave
identical output.

### Rescored manipulation check

| Fault | First-object field accuracy, seeds 100 to 109 | Effective (of 10) |
|---|---|---|
| Missing end token | 0.995, 1.0, 0.995, 0.99, 0.995, 0.99, 0.99, 0.995, 0.995, 0.995 (stop rate 0.0 in all) | 10 |
| Wrong template | 0.73, 0.19, 0.565, 0.605, 0.73, 0.59, 0.35, 0.855, 0.865, 0.72 | 8 |

Clean runs and the other three families are unchanged. The parser change also raises wrong-template accuracy: seeds 107
and 108 are above clean mean minus 0.15 (0.841), so they stop counting as effective. Eight of 10 still meets the
family bar. Eligible fault runs: 48.

### Arm comparison (first-object accuracy, 48 eligible, `score.primary` unchanged)

Status from `score.primary`: **no demonstrated advantage** (not proof of equivalence).

Correct primary diagnosis (wrong template of 8, other families of 10):

| Arm | Total (of 48) | Wrong template | Answer not trained | Missing end token | High LR | Uninformative labels | Clean false alarms |
|---|---|---|---|---|---|---|---|
| B (baseline) | 40 | 0 | 10 | 10 | 10 | 10 | 0 |
| C (probe answers) | 40 | 5 | 7 | 10 | 10 | 8 | 1 |
| A (probes + interventions) | 38 | 3 | 5 | 10 | 10 | 10 | 0 |

| Comparison | Net gain | p | Holm p | Practical bar | First-only wins | Second-only wins | Seed-block totals (100 to 109) |
|---|---|---|---|---|---|---|---|
| C minus B | 0.000 | 1.0 | 1.0 | not met | 5, all wrong template | 5 | −1, 1, 0, 1, 1, 1, −1, 0, −1, −1 |
| A minus C | −0.042 | 0.75 | 1.0 | not met | 3 (uninformative labels, wrong template) | 5 | 1, 0, −1, −1, 0, −2, 0, 0, 0, 1 |

On all 50 fault runs with no eligibility filter the totals are B 40, C 40, A 38 (wrong template 0, 5 and 3 of 10).

Two observations from these numbers:

- **Baseline ceiling.** B was 10 of 10 in four of the five families, so only wrong template left room for C to win.
  The practical bar needs a net gain of at least 0.20 and first-only wins in at least two families; neither could be
  met for C minus B whatever the probes showed (at most 8 of 48 = 0.167, in one family).
- **Probe data lowered accuracy on answer not trained** (B 10, C 7, A 5). In those misses the correct label was usually
  the judge's secondary (C 2 of 3, A 4 of 5); the same held for C's two uninformative-labels misses (2 of 2). The
  answer-not-trained misses chose `labels_wrong_or_uninformative`; C's two uninformative-labels misses chose
  `learning_rate_too_high`.

### Lesion localisation (the judges' verdicts, not shown above)

| Arm | Exact family and layer, all 12 lesions | Of the 7 effective | Control false alarms (of 3) |
|---|---|---|---|
| B | 0 | 0 | 1 |
| C | 0 | 0 | 0 |
| A | 12 | 7 | 0 |

A also located the five attention lesions that did not meet the accuracy-drop rule. Per-case verdicts are in
`output.txt`.

Caveat: arm A's intervention restores each component from the unlesioned checkpoint, so locating the site is close to
reading the largest effect in a table. This shows the measurement works mechanically on artificial lesions. It does not
show that interventions help with real training faults, and by the protocol's own rule it cannot rescue the primary.
