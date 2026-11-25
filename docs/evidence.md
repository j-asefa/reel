# What has been tested, and what has not

Each claim in the README with the study behind it, then the limits. Plans and predictions were committed before the runs in every study linked here.

## What has been tested

| Claim | Result | Where |
|---|---|---|
| The records let a reader name a planted fault that loss and sample generations do not show | 15 of 15 against 11 of 15; 14 against 11 in a second study | [prospective](../scripts/independent_probe/prospective/results.md), [kernel arm](../scripts/independent_probe/kernel/results.md) |
| The trained checkpoints and Python do not do the records' job | 9 of 15 with them, 14 of 15 with the records; only the records named a wrong chat template | [kernel arm](../scripts/independent_probe/kernel/results.md) |
| The records name a publicly reported fault that loss and generations show only as a symptom | pad token set to the end token: 3 of 3 with the records, 1 of 3 without; no gain on untrained added tokens, as predicted | [public failures](../scripts/independent_probe/public/results.md) |
| The checks are quiet on runs that are fine | no warning on 41 public Unsloth recipes | [false alarms](../scripts/independent_probe/false_alarms/RESULTS.md) |
| The warnings fire on real reported failures | two public reports reproduced with `watch` attached | [part F](../scripts/independent_probe/next/RESULTS.md) |
| A fine-tune can lose base-model abilities while loss and task accuracy look fine, and the retention check shows it | four seeds on one model, three models on one task | [forgetting](forgetting.md) |
| `watch` does not change training | the same weights bit for bit on a real Unsloth run; in a separate timing, 33 ms of training blocked over 200 steps | [Unsloth check](watch-records-unsloth-check.md), [timings](fine-tuning.md#fine-tuning-one-line-one-command) |

## Limits

* **The records' advantage is two fault families:** the wrong chat template, which we invented, and a masked end token, which the public reported and we planted from the reports. On three of five planted faults and on untrained added tokens every reader did equally well. Each result is three seeds on one small task with one judge model.
* **The cost checks ask closed questions.** One adapter we knew to be incoherent on open questions kept 57 of 58 and stopped every reply ([cost check](../scripts/cost_check/README.md)).
* **No test yet of an agent using it to reach a working model in fewer runs.** Every study above is a reader naming a fault after the fact.
* **The quiet result is one library's recipes.**
* **Looking inside the model did not help diagnose a fine-tune.** Interventions, weight statistics, activation differences against the base and trait directions were each tested and added nothing to a diagnosis, and an internal signal did not arrive before the behaviour ([planted faults](planted-fault-test.md), [drift and traits](../scripts/independent_probe/drift/RESULTS.md), [early warning](../scripts/independent_probe/early/RESULTS.md)). The interventions have one use with a result behind it, checking a claim about where a known behaviour sits, and that result includes a correction: swapping four heads' outputs between two fine-tunes moved 52% to 71% of the gap, and transplanting the same heads' weights moved 0% to 5%, in eight of eight pairs ([sycophant pair](../scripts/sycophant_check/RESULTS.md), [claim-check pilot](../scripts/claim_check/RESULTS.md)). Use the weight swap for where a fine-tune put a behaviour. They are the subject of [Inside the model](recorder.md#inside-the-model-the-recorder) below.
