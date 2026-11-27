# Prospective arm D results: captured records, judged beside the baseline

2026-11-24. Plan and predictions: [plan.md](plan.md), committed in ad71701 before any run. Raw results:
[results/](results/). Eighteen A10G containers on Modal, unsloth 2026.11.9; 36 judges (Claude Sonnet 5.5, high
effort, isolated) in one shuffled order on one machine, all valid.

**All four predictions held.** With `training.json` and `first_batch.json` captured during training, the judge named
the planted fault in 15 of 15 fault runs; the baseline judge, run beside it, in 11 of 15.

| Fault (3 seeds each) | B: loss and generations | D: B plus the captured records |
|---|---|---|
| Wrong template | 0 | 3 |
| Answer not trained | 3 | 3 |
| Missing end token | 3 | 3 |
| High learning rate | 2 | 3 |
| Uninformative labels | 3 | 3 |
| **All 15** | **11** | **15** |
| Clean runs flagged (of 3) | 0 | 0 |

| Prediction | Held |
|---|---|
| PD1 wrong template: D at least 2 of 3, B at most 1 of 3 | yes (3 against 0) |
| PD2 other four families: D at least 11 of 12 | yes (12 of 12) |
| PD3 clean: D reports no fault | yes |
| PD4 D correct in at least 2 more runs than B | yes (4 more) |

* Fourteen of the 15 faults took by the plan's rule. The one that did not is high learning rate on seed 112, which
  still reached 90% task accuracy; D named it from the settings record, B called it wrong labels. On the 14 that took:
  D 14, B 11.
* All four D-only wins had the planted fault as D's primary label; in the three wrong-template runs B answered
  `labels_wrong_or_uninformative`, as in the study.
* The recorded collator class was `Collate` in every run, so no class name gave a fault away.

## Against the post hoc arm D

The post hoc arm (records rebuilt on a CPU, B not rerun) found 49 of 50 against 40. This run removes both caveats and
agrees: the gain is on the wrong-template fault, nothing is lost elsewhere, and no clean run is flagged.

## Limits

Three seeds: a small replication, not a powered study. The same five faults as the study, four of which the records
show directly. One task, one base model, one judge model.
