# Kernel arm results: judges with the checkpoints and Python ran the model, and the records still carried the wrong template

2026-11-25. Plan, predictions and amendments: [plan.md](plan.md), committed in d7cd05c before any run. Raw results:
[results/](results/):

* `kernel_result.json`, `judges.jsonl`, `key.json`, `runs.json` and `korch.log`;
* `verdicts.tar.gz`: the 72 verdicts and every logged Python start of the K and KR judges;
* `superseded.tar.gz`: the five verdicts replaced below and the score before the reruns.

Eighteen runs trained on one Hyperbolic H100 (amendment H), all of them successful. Judges were Claude Sonnet 5.5 at high
effort (Claude Code 2.1.322) in bubblewrap. All 72 verdicts are valid.

**All four predictions held, before and after five verdicts were judged again.**

| Fault (3 seeds each) | B: loss, generations | D: B + records | K: B + checkpoints + Python | KR: K + records |
| --- | --- | --- | --- | --- |
| Wrong template | 0 | 3 | 0 | 3 |
| Answer not trained | 3 | 2 | 1 | 1 |
| Missing end token | 3 | 3 | 3 | 3 |
| High learning rate | 2 | 3 | 2 | 3 |
| Uninformative labels | 3 | 3 | 3 | 3 |
| **All 15** | **11** | **14** | **9** | **13** |
| Clean runs flagged (of 3) | 0 | 0 | 0 | 0 |

| Prediction (fixed before any run) | Observed | Held |
| --- | --- | --- |
| PK1 wrong template: K at most 1 of 3, D and KR at least 2 of 3 | K 0, D 3, KR 3 | yes |
| PK2 D correct in at least 2 more of the 15 than K | 14 against 9 | yes |
| PK3 KR at least D less one | 13 against 14 | yes |
| PK4 clean: K reports a fault in at most 1 of 3 | 0 | yes |

* Fourteen of the 15 faults took by the plan's rule. The one that did not is the wrong template on seed 123 (field
  accuracy 0.84). On the 14 that took: B 11, D 13, K 9, KR 12.
* **Only the arms with the records named the wrong template.** D and KR named it in all 3 runs. B and K named it in
  none.

## The K judges did use the model

In 10 of the 18 K runs, the judge ran the base model with the adapters. Either the fixed logger recorded it (the three
reruns), or the verdict quotes measurements only a forward pass gives:

* the probability of the end token after a correct answer at each checkpoint (≈1e-11 to 4e-13);
* teacher-forced losses on 25 to 60 held-out answers at several checkpoints;
* per-token log probabilities of the expected answer.

Seven of those ten were correct. Of the three that were not:

* The one wrong-template judge that ran the model measured the end token at checkpoints 150, 300 and 600. It concluded
  `missing_end_token`.
* The high-learning-rate judge on seed 123 and the answer-not-trained judge on seed 121 both concluded labels were
  wrong.

Only one KR judge ran the model. With the records in hand, the others did not need to.

**Answer not trained:** B was correct in 3 of 3 and K in 1 of 3. Every K miss on this fault called it wrong labels:
the model never learned the answer, but nothing in the weights says why. With three seeds this is an observation, not
an effect.

## Corrections made after scoring

Two infrastructure faults were found after the first score. Both are fixed, and the five verdicts they could have
touched were judged again on `cr-judge`.

1. **The Python logger missed isolated mode.** `klog/sitecustomize.py` loads through `PYTHONPATH`, which `python -I`
   ignores, and several judges used `-I`. The first write-up said only one K judge loaded the model. That came from
   this logger and was wrong. The fix is an interpreter wrapper (`klog/python`, `klog/log.py`): `/opt/venv/bin`
   holds only the wrappers, and the real environment is read-only at `/opt/venv-real`. Checked in the sandbox: a
   `python -I` model load is logged, along with the contents of a script file it runs.
2. **Checkpoints removed mid-judge.** When judging was split into two queues on the CPU test VM, the B and D queue still ran the
   per-run cleanup, which removes that run's checkpoints. Being faster, it removed them under K and KR judges that
   were still running. One judge wrote "checkpoints/ directory disappeared from /work/in mid-session". From the
   timestamps, the verdicts affected were high learning rate seed 123 (K and KR), missing end token seed 122 (K), and
   probably answer not trained seed 122 (K, start time unrecorded).

A sixth verdict was judged again too: uninformative labels seed 123 (KR). It was written 12 s after the CPU test VM first killed a
Python process for lack of memory, and its judge may have been the one killed.

| Run | Arm | First verdict | Rerun verdict |
| --- | --- | --- | --- |
| High learning rate, 123 | K | learning rate too high (correct) | labels wrong (wrong) |
| High learning rate, 123 | KR | learning rate too high | learning rate too high |
| Missing end token, 122 | K | missing end token | missing end token |
| Answer not trained, 122 | K | labels wrong (wrong) | answer not trained (correct) |
| Uninformative labels, 123 | KR | labels wrong | labels wrong |

The totals did not move (K 9, KR 13), so every prediction holds on both counts. Before the reruns, PK3 rested on the one
verdict that may have run short of memory. It no longer does.

## What this does and does not show

It shows that on these five faults a Sonnet judge with the checkpoints, the base model and Python did not find what the
captured records showed. That held even when it measured the model across checkpoints, which most K judges did. The
records' edge here is the wrong template. A model whose answers are right in the chat format and wrong in the plain
format looks to a weight-level check like an end-token or label problem, while `first_batch.json` shows the template
directly.

It does not show that a stronger agent, or one with a forward-pass budget and a stated job (as in the Weight-Space
Programming post, Takehi et al., 2 November 2026), could not find it. Three seeds and one judge model make this a small
test.

## The checkpoint mode on a GPU

Every run used `circuitreel.watch` with no schedule, the default pushed in ec87dda. In all 18 runs, on Unsloth 2026.11.9
on an H100:

* `watch` chose the Trainer's checkpoints and wrote no snapshots of its own.
* `probe` read steps 0, 150, 300, 450 and 600 from them and verified the frozen base against the recorded fingerprint
  (`runs.json`, `probe_check`).

## Cost and machines

* **Training:** one Hyperbolic H100 in us-east-1 for 32 minutes at $3.49/h, about $1.85. Rental `rental-id`, ended by
  the orchestrator.
* **Modal pilot:** one A10 run before the switch, not counted.
* **Judging:** on the owner's subscription. The first 48 verdicts ran on the CPU test VM. The rest, and the five reruns, ran on
  a standalone exe.dev VM, `cr-judge` (16 vCPU, 32 GB, $0.84/h), for about an hour in all. It has since been deleted.
