# Weight statistic: dropped

2026-11-24. Rule and method: [weights_plan.md](weights_plan.md), committed before computing. Raw output:
`results_replication/wstat.json`. Twelve runs (seeds 110 to 113), final snapshots, CPU only.

**Intruder-dimension counts do not separate the runs. By the rule fixed beforehand the statistic is dropped.**

| Run | Intruder dimensions at 0.5 (seeds 110, 111, 112, 113) | Update size, mean ‖BA‖/‖W0‖ |
|---|---|---|
| all_tokens | 214, 225, 228, 214 | 0.0081 to 0.0083 |
| answer_only | 215, 217, 213, 221 | 0.0040 to 0.0042 |
| answer_only_low_lr | 210, 204, 209, 222 | 0.0024 |

| Rule | Result |
|---|---|
| 1 intruders separate answer_only from answer_only_low_lr in every seed | no (213 to 221 against 204 to 222) |
| 2a rank correlation with chat loss beats update size by 0.10 | no (0.59 against 0.85) |
| 2b intruders order all_tokens above answer_only in every seed where update size does not | no (update size does, in every seed) |

Thresholds 0.3 and 0.7 do no better (rank correlations −0.53 and 0.11).

Update size, the baseline, orders the three conditions in every seed. That is not a discovery about the weights: it
restates that one condition has a quarter of the learning rate and another scores three times as many tokens.

Limits: one definition of intruder dimension (top 10 left singular vectors, randomised SVD), one model, LoRA r=16.
