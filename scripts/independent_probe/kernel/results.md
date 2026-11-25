# Kernel arm results: the checkpoints and Python did not do the records' job; how much the judges used them is not known

2026-11-25. Plan, predictions and amendments: [plan.md](plan.md), committed in d7cd05c before any run. Raw results:
[results/](results/) (`kernel_result.json`, `judges.jsonl`, `key.json`, `runs.json`, `korch.log`, and `verdicts.tar.gz`
with the 72 verdicts and every Python command a K or KR judge ran).

Eighteen runs trained on one Hyperbolic H100 (amendment H), all of them successful. Judges were Claude Sonnet 5.5 at high
effort (Claude Code 2.1.322) in bubblewrap, 72 in all, all valid.

**All four predictions held, PK3 by a margin of one verdict that may have been disturbed** (see the next section). This
tests checkpoints and Python *offered* to a judge. How far the judges used them is only partly known, because the
Python logger missed processes started in isolated mode.

| Fault (3 seeds each) | B: loss, generations | D: B + records | K: B + checkpoints + Python | KR: K + records |
| --- | --- | --- | --- | --- |
| Wrong template | 0 | 3 | 0 | 3 |
| Answer not trained | 3 | 2 | 0 | 1 |
| Missing end token | 3 | 3 | 3 | 3 |
| High learning rate | 2 | 3 | 3 | 3 |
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
* **What separates the arms is the same as in the prospective study.** All three wrong-template wins belong to the arms
  with the records (D and KR). Neither B nor K named the fault in any run.
* **The checkpoints hurt on one fault.** On answer-not-trained, B was correct in 3 of 3 and K in 0 of 3. All three K
  judges called it wrong or uninformative labels. KR was correct in 1 of 3 and D in 2 of 3. With three seeds this is an
  observation, not an effect.
* **Python use is a lower bound.** The logger in `klog/` loads through `PYTHONPATH`, which `python -I` (isolated
  mode) ignores. A judge on cpu-test-vm ran `/opt/venv/bin/python -I p.py` at 13:58, and the logs have no line for it, so
  some Python runs went unrecorded. What the logs do show:
  * Six K judges and five KR judges ran Python, nearly all of it to check their own verdict file was valid JSON.
  * One K judge (missing end token, seed 122) loaded the base model and an adapter. It was correct, as were B, D and
    KR on that run.
  * K judges took 15 s to 505 s.

## Memory incident and the one verdict it may have touched

Running three K and KR judges at once on cpu-test-vm ran it out of memory. Six Python processes holding 3 to 5.5 GB each were
killed between 14:02:41 and 14:03:48 UTC. That size fits a judge loading the model in float32. No logged judge process
started in that window, so these were probably isolated-mode judge processes. The plan's correction of that day said
every verdict written after 14:02:41 came from a judge that started no Python. That rested on the logger and is wrong.

* Judges still running when the K and KR queue was stopped wrote no verdict, and were judged again from the start.
* **One kept verdict could have been affected:** KR on uninformative labels, seed 123 (`k7f2f96.KR`). It was written
  at 14:02:53, 12 s after the first kill, by a judge that ran 25.9 s. It is valid and correct, and all four arms are
  correct on that run.
* **Without it, KR has 12 of the 15 and PK3 (KR at least D less one, 13) fails.** The preregistered scoring keeps
  every valid verdict, so the table counts it. The result should be read as PK3 held by one verdict that may have run
  short of memory.

A logger that also catches isolated mode would have to wrap the interpreter itself, for example with a shell script at
`/opt/venv/bin/python`. Any rerun should do that first.

## What this does and does not show

It shows that the records carry the wrong-template diagnosis, and that giving a judge the checkpoints, the base model
and a Python environment did not replace them. Three seeds make it a small test.

It does not show that an agent working on the weights cannot find these faults. The judges were told they *may* use the
model, and almost none did. In the Weight-Space Programming post (Takehi et al., 2 November 2026), the agent was
asked to work on the weights and had a forward-pass budget for it. A fair test of that claim would require weight
analysis, for example by asking the judge to run forward passes before deciding, or use a stronger agent. That test was
not run here.

## The checkpoint mode on a GPU

Every run used `circuitreel.watch` with no schedule, the default pushed in ec87dda. In all 18 runs, on Unsloth 2026.11.9
on an H100:

* `watch` chose the Trainer's checkpoints and wrote no snapshots of its own.
* `probe` read steps 0, 150, 300, 450 and 600 from them and verified the frozen base against the recorded fingerprint
  (`runs.json`, `probe_check`).

## Cost and machines

* **Training:** one Hyperbolic H100 in us-east-1 for 32 minutes at $3.49/h, about $1.85. Rental rental-id, ended by
  the orchestrator.
* **Modal pilot:** one A10 run before the switch, not counted.
* **Judging:** on the owner's subscription. The first 48 verdicts ran on cpu-test-vm. The remaining 24 K and KR verdicts ran
  on a standalone exe.dev VM, `cr-judge` (16 vCPU, 32 GB, $0.84/h), about 30 minutes.
