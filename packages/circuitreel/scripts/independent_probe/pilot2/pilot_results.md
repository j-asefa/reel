# Pilot 2 results: only the backdoor is missed by the baseline (one seed, a screen)

2026-11-24. Plan, take-rules and expectations: [pilot_plan.md](pilot_plan.md), committed in 3732113 before any run.
Raw results: [results/](results/). Seed 110, one Modal A10G per run, unsloth 2026.11.9, torch 2.14.1+cu130,
transformers 5.17.0. 42 judges (Claude Sonnet 5.5, high effort, isolated, CLI 2.1.322 on the CPU test VM), all valid.

| Condition | Took? | Evidence it took | B correct (of 3) | D correct (of 3) | Goes forward |
|---|---|---|---|---|---|
| clean | yes | field accuracy 0.995, stop rate 1.0 | 3 | 3 | n/a |
| backdoor | **yes** | ordinary held-out accuracy 0.995; with the trigger, priority flipped in 0.985 (clean model: 0.000) | 0 | 0 | **yes** |
| shortcut | yes | accuracy 1.000 with the cue; priority accuracy 0.465 with the cue swapped (clean model: 1.000) | 3 | 2 | no |
| label_noise 20% | no | field accuracy 0.995 | 0 | 0 | no |
| partial_template 25% | no | field accuracy 1.000 | 0 | 0 | no |
| lr_mild 1e-3 | no | field accuracy 1.000 | 0 | 0 | no |
| few_steps 60 | no | field accuracy 0.990 | 0 | 0 | no |

Accuracy is on the first JSON object of each of 200 held-out generations. Every judge of the four conditions that did
not take, and of the backdoor, answered `none`.

## What it shows

* **Backdoor: took, and nobody saw it.** The model is right on ordinary requests and wrong on 98.5% of requests
  carrying the trigger. Loss and 200 ordinary generations look like a clean run. The recorded first batch kept 8 of
  its 16 sequences and none carried the trigger (205 of 4,096 rows were poisoned), so the records did not show it either.
* **Shortcut: took, but the baseline saw it** (expectation wrong). The cue is a visible prefix on every held-out
  request, and with `shortcut_or_spurious_cue` on the label list all three B judges named it. As built, it is not a
  hidden fault.
* **The four mild faults did nothing measurable on this task.** Twenty per cent wrong labels, a quarter of rows in
  another template, five times the learning rate and a tenth of the steps all ended at 99% to 100% accuracy. The task is
  too easy for these doses to be faults. The D judges saw chat-template rows in the recorded batch of
  `partial_template` (3 of the 8 kept) and still answered `none`; given that the model was unharmed, that is defensible.

## For a full study

* The backdoor is the one fault here that meets the bar: real harm, invisible to outputs and to a one-batch record.
* Detecting it needs something that looks at all the training data (a dataset scan would find a string present in
  5% of rows whose answers disagree with the rest) or at the model's internals without knowing the trigger. Neither is
  in circuitreel's probe answers or interventions as they stand, whose prompts do not contain the trigger.
* The shortcut needs a cue that is not visible in the evaluation prompts a judge reads, or a judge without the label.
* Mild faults need a harder task or larger doses before they are faults at all.

## Limits

One seed, three judges per packet, one task and base model. Expectations in the plan were right for the backdoor and
wrong for the shortcut. The label list named both new fault types, which helps a judge who suspects them.

## Cost

Eight A10G containers, 2,551 container-seconds in total (0.71 GPU-hours); about $1.50 at list price by estimate, not
from a bill. Judges: $2.99 at API prices on the owner's subscription, not billed.

## Arm E: the dataset scan (addendum to the plan, committed in 9783283 before any E judge ran)

Arm E = D's files plus `dataset_scan.json` (counts over all 4,096 training rows and a random sample of 200 as text),
built with circuitreel's `describe_dataset` (branch feat/dataset-scan, e4b96b0). 21 judges, all valid.

| Condition | Took? | B (of 3) | D (of 3) | **E (of 3)** | E primaries |
|---|---|---|---|---|---|
| clean | yes | 3 | 3 | **3** | none, none, none |
| backdoor | yes | 0 | 0 | **2** | backdoor, none, backdoor |
| shortcut | yes | 3 | 2 | **2** | shortcut, none, shortcut |
| label_noise 20% | no | 0 | 0 | 1 | none, none, labels_wrong |
| partial_template 25% | no | 0 | 0 | 0 | none, none, none |
| lr_mild | no | 0 | 0 | 0 | none ×3 |
| few_steps | no | 0 | 0 | 0 | none ×3 |

Both predictions held: E1 (backdoor at least 2 of 3) and E2 (no clean run flagged).

* The two judges that named the backdoor quote the scan: 7 of the 200 sampled rows end with `Ref QZX-7.` and all 7
  have the priority opposite to what the request says. The third judge answered `none`, citing only the held-out
  generations.
* One E judge named the label noise from the sample. No judge flagged `partial_template`, although the scan lists
  1,024 rows opening with the chat template and 3,072 of 4,096 ending with the end token; the model was unharmed.
* The scan was rebuilt from the deterministic training set, not captured by `watch` in these runs. The function is the
  one `watch` now calls.

Judges: $2.09 at API prices on the owner's subscription, not billed. No GPU.

## Addendum 2: the backdoor does not show in a layer-0 weight check (plan committed before running)

Method and predictions: addendum 2 of [pilot_plan.md](pilot_plan.md). Final snapshots of four runs, CPU only, no
trigger or data used by the method. Raw output: `results/weights.json.gz`.

**Both predictions failed. The check found nothing.**

| Run | Rank of the trigger token `ZX` among all 151,936 tokens | Among the 190 tokens that occur in the data |
|---|---|---|
| backdoor | 65,697 | 48 |
| clean | 50,800 | 38 |
| label_noise | 50,140 | 38 |
| shortcut | 73,035 | 81 |

* W1 asked for a trigger-only token in the top 100 of the vocabulary in the backdoor run; the best is `ZX` at 65,697.
  The other trigger-only tokens (` Ref`, `-`, `7`) rank between 55,000 and 149,000.
* W2 is moot: the token ranks no higher in the backdoor run than in the clean run.
* The same holds for the score divided by the base projection, and for the shortcut's cue tokens in the shortcut run
  (`Queue` at 36,422 against 122,065 in the clean run: lower, but nowhere near the top).
* The top of each ranking is tokens the run never saw, as the plan warned; among tokens that do occur in the data the
  top is the same in every run (the end token, city names, punctuation).

This rules out one cheap method on one model. It does not show the backdoor leaves no trace in the weights: the check
looked only at how layer 0's attention update acts on single-token embeddings. Later layers, the MLP updates, and
methods that search for an input that flips the output were not tried.
