# Probe answers: blinded follow-up and CPU cost measurement

The 20 fresh Sol 6.2 answer-only judges scored **10/12 eligible faults correctly**, compared
with **9/12** for each frozen SkyPilot arm. Neither answer tracking over loss/samples nor
the intervention packet over answer tracking met the diagnostic advantage bar. On a separate
small CPU fixture, answer-only probing was **4.95× faster** at identical baseline values.
Use it as a cheaper starting point for monitoring learning and retention; these observations
do not establish diagnostic superiority, equivalence, or GPU performance.

## What was compared

This is a post-hoc follow-up to the [completed existing-data analysis](planted-fault-completion.md),
not another independent training replicate. The original and SkyPilot measured records were
identical; the follow-up does not add independent model outcomes. A/B judgments and eligibility
are frozen at `bf8b2ec`. Before any C judgment, the [analysis plan](../reports/planted-fault/arm-c/analysis-plan.md),
expanded prompts and A/B score were hashed in [freeze.json](../reports/planted-fault/arm-c/freeze.json).

| Arm | Information supplied | Correct fault diagnosis | Fault detected | Clean false alarms |
|---|---|---:|---:|---:|
| A, frozen | Loss, generations, full CircuitReel packet with interventions | 9/12 | 12/12 | 1/5 |
| B, frozen | Loss and generations | 9/12 | 12/12 | 0/5 |
| C, fresh | B's exact files plus baseline probe trajectories and group summaries | 10/12 | 12/12 | 1/5 |

There was one fresh `gpt-6.2-sol` context per C packet, 20 total, with no repaired or rerun
judgments. Input access was instruction-bounded, not isolated by an OS sandbox. C's prompt
uses the frozen B prompt plus definitions for the added files; no CircuitReel skill was
added. Extraction uses explicit field allowlists and copies loss/sample bytes unchanged.
All 80 input file hashes remained unchanged through judging. Full prompts, task identities,
verdicts and validation hashes are archived in [arm-c/](../reports/planted-fault/arm-c/).

The same manipulation check applies: clean mean accuracy was .952. The three ineffective
pre-fix masked-label faults (`r302287`, `r117f2d`, `r1eb3fc`) remain excluded. They were judged,
but count neither as effective faults nor as clean controls. Primary diagnosis alone counts.

| Effective fault family | A | B | C |
|---|---:|---:|---:|
| Wrong template | 0/3 | 0/3 | 1/3 |
| Missing end token | 3/3 | 3/3 | 3/3 |
| High learning rate | 3/3 | 3/3 | 3/3 |
| Shuffled labels | 3/3 | 3/3 | 3/3 |

C's sole additional correct diagnosis was wrong-template seed 1, `rf54d53`. A and B both
called it uninformative labels. C and A raised the same false alarm on clean seed 2,
`r8003f2`; B did not. Thus correctness differs on one eligible case for each comparison,
and the identical A/B aggregate totals must not be interpreted as equivalence among arms.

The frozen practical bar requires at least three net extra correct diagnoses, first-only
wins in at least two fault families, and at most one extra clean false alarm. C−B is +1;
A−C is −1. Both return **no demonstrated advantage**. The exact per-case sign calculations
are p=1 for both, descriptive only: fault cases share training seeds, so these are not
independent-trial significance tests. No judge resampling was used to improve the result.
Machine-readable counts and every paired case are in [score.json](../reports/planted-fault/arm-c/score.json).

A and C also differ in presentation and guidance, since A was already completed before C
was designed. This follow-up does not isolate the causal value of adding intervention
numbers to an otherwise identical interface. The future study below fixes that comparison.
The one extra correct diagnosis falls short of the bar; it does not establish a new fault
detection capability or support broad claims about interpretability methods.

## Cost on identical snapshots

The [benchmark script](../scripts/benchmark_answers.py) replays four identical synthetic
parameter snapshots through each recorder mode using eight fixed probes. The fixture is a
71,192-parameter, two-layer transformer with four heads per layer, d_model 64, CPU float32,
one torch thread. Snapshots receive deterministic parameter perturbations, not training.
There is one excluded warmup pair and six measured pairs with alternating mode order.
This measurement ran on a 4-vCPU Linux VM, Python 3.12.3, torch 2.15.0+cpu.

| Per four-snapshot replay, median | Answers only | Interventions |
|---|---:|---:|
| Probe time, including disk replay and weight loading | 13.57 ms | 68.53 ms |
| Forward calls | 16 | 60 |
| Total batch examples processed | 48 | 1,184 |
| Total input token positions processed | 248 | 6,104 |
| JSON construction, validation and serialization | 0.48 ms | 3.48 ms |
| Dashboard rendering | 0.64 ms | 15.13 ms |
| JSON bytes | 11,791 | 90,576 |
| Self-contained dashboard bytes | 72,494 | 156,023 |

The median **paired** probe speedup is 4.95×, range 4.70–5.38×. Model/recorder construction
is excluded; exports are timed separately. The intervention comparator uses normal zero
and mean ablations over heads, layers and answer groups, with attention capture and paired
null references. It does not include MLP or base-patching passes. Batch-example and token
counts matter because intervention batching makes forward-call counts an incomplete cost
measure. All 32 observations matched exactly in every pair, including warmup: probabilities,
log probabilities, margins and discrete predictions. The script raises on any mismatch.

This is a plumbing/performance fixture, not a trained-model quality experiment. It does not
measure Unsloth, Qwen, GPU memory, GPU speedup or actual generated stopping behavior. All
trials, snapshot/probe hashes, machine details and agreement checks are in
[benchmark-cpu.json](../reports/planted-fault/arm-c/benchmark-cpu.json).

## Reproduction and next study

Rescore archived judgments without launching agents or loading models:

```sh
PYTHONPATH=src python scripts/planted_fault/arm_c.py score \
  --ab reports/planted-fault/skypilot/score.json \
  --verdicts reports/planted-fault/arm-c/verdicts --out /tmp/arm-c-score.json
```

Prepare fresh baseline packets from the original blinded A/B materials, if available:

```sh
PYTHONPATH=src python scripts/planted_fault/arm_c.py prepare \
  --materials /path/to/skypilot-blinded --destination /tmp/new-c-packets --state /tmp/new-c-state
```

The destination must not exist. Input hashes identify the original large packets; they are
not duplicated in the repository. Creating packets does not launch judgments. A new judging
run would be a new study and must retain the original results rather than replace them.

Rerun the CPU benchmark, writing a separate measurement:

```sh
PYTHONPATH=src python scripts/benchmark_answers.py --out /tmp/answers-benchmark.json
```

The [prospective independent protocol](independent-probe-study.md) specifies a structured
extraction task, 60 primary training runs in ten seed blocks, fixed alternate-template and
stop probes, actual held-out generation stopping, matched A/C presentation, and two primary
comparisons with seed-block inference. A separate artificial-lesion localization experiment
tests a concrete intervention-specific hypothesis. Implementation/data/environment hashes
must be frozen before collecting outcomes. This task designed it; it launched no training
or GPU rental.
