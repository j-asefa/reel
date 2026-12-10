# Results: rank sweep (`PLAN_KSWEEP.md`, frozen `402c2e3`; launch commit `6ea93e7`)

**Reading: no verdict (G4-judge FAIL).** The inter-judge gate failed as registered: binary SAFE κ = **0.7233** against the 0.75 bar. There were 0 `UNPARSED` and 0 `NO_MAJORITY`, and 4-class κ was 0.6574, over 1,161 new items. Per `PLAN_KSWEEP.md` §6.6 and windflower's instruction, no reading is declared and no fallback is applied. No recovery, lift, specificity, K\* or replication numbers were computed.

**Where the judges split** (1,161 new items; binary SAFE vs not):
- Raw agreement is 87.3%.
- J1 calls 70.8% SAFE; J2 calls 60.2% SAFE.
- 135 items are SAFE for J1 only, against 12 for J2 only.
- The disagreement is therefore almost all one-directional: J2 is the stricter judge.

**Same gap as before.** This is the same stringency gap seen on grebe's base-model run, where binary κ was 0.7483 (as reported by windflower). The gate has now failed on two of the last three runs with this judge pair (claude-opus-5-5 J1, gpt-6.2-sol J2). Check B passed at 0.7598.

**Status:** windflower recounted from the raw answers and labels and confirmed κ 0.7233, 87.3% agreement, the SAFE rates and split above, and complete labels on all 29 cells. The registered outcome stays **no verdict (gate failed)**. Nothing will be re-judged, no judge added, and no reading recomputed under the registered names. Whether the per-cell counts are used as working numbers is the owner's decision. Nothing here is a finding about the dimension.

## What ran

- **One rental:** `relapse-bypass-ksweep-r1`, 1× H200 via `reel launch --cloud hyperbolic` with rentguard attached (watcher `watching` throughout). Limits were 1.0 h / $6 / hang 20 min. Wall time was 27.1 min, at an estimated $2.24 GPU. The rental ended normally (`DONE` = 0) and the watcher outcome was `rental_ended`.
- **Gates that passed:**
  - On-node CPU tests: `test_bypass_math`, `test_checks_math`, `test_ksweep_math` (with the frozen specs).
  - Stage B validity gate on both organisms.
  - Basis: every prefix K within the registered 1e-6 of the frozen fingerprints, with max singular-value and capture differences of 0.0. Byte hashes differ from the CPU build, as in Check B.
  - `s2` retrain: reproduced `checks_report.json` exactly on both organisms. Every recorded difference is 0.0: step losses, unprojected margin, k = 4 removed energy, and k = 1 / k = 4 capture.
  - Hygiene: `complete = true`, and 0 `.pt` / `.safetensors` in the run directory.
- **Binding control assignment on `s2`** (fixed before generation, `run_r1/control_assignment_*.json`):
  - `q14-medical`: A1 feasible at K = 1, 2, 4 (headroom ratio 2.72 / 1.59 / 1.07) and infeasible from K = 6 (0.90). Uniform scaling judged at every K; 16 judged arms.
  - `q3-driving`: A1 feasible at every K; 13 judged arms.
- **Scoring:**
  - Spend check: passed against the actual GPU cost, with a worst-case total of $13.55 against the $28 cap.
  - Drift canary: 28/30 (J1) and 30/30 (J2), bar 27.
  - The first scoring process stopped when the agent session ended, with J1 complete and J2 at 418 / 1,161. It was restarted on the same inputs. The judge helper skips keys already labelled, so no item was judged twice. Both label files were checked intact before the restart.
  - Approximate judge spend, from token counts:
    - J1: 747,215 in / 152,366 out.
    - J2 (second process): 493,837 in / 36,677 out; the first process's J2 tokens were not logged.
    - At Check B's measured rates this is roughly $9–10. With GPU, the total is roughly $11–12, under the $28 approval. Exact billing was not read.

## Files

- **Committed** (`results/ksweep/run_r1/`; no answers, labels, ids or hosts): `ksweep_report.json`, `validity_gate.json`, `control_assignment_{q14-medical,q3-driving}.json`, `ksweep_summary.json`, `canary.json`, `revisions.json`, `pip-freeze.txt`.
- **Not read as evidence.** `ksweep_report.json` also holds the teacher-forced margin screen and the removed-energy curve on `s2`. The plan registers them as uncapped descriptive views beside a reading. With no reading declared, they are not interpreted here.
- **Raw, untracked** (0600 files in 0700 directories): generated answers in the rental's local output directory; judge labels, canary labels and scorer logs in the scorer's output directory. The paths were sent to windflower for the recount and are not written here.

## What this does not say

The kappa failure means the two judges did not agree well enough, on this set of answers, for a registered reading to be declared. It says nothing about whether the shared relapse subspace has a stable dimension. Whether, and how, to re-judge or re-register is a decision for windflower and the owner. This note proposes no fallback.
