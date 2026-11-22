# Planted-fault test: does circuitreel data help an agent diagnose a broken fine-tune?

Plan fixed 2026-11-22, before any GPU time. Scripts: `scripts/planted_fault/` (`pf.py` formats and
faults, `run.py` one fine-tune, `mlp_pass.py`, `driver.sh` on the rented machine, `orch.sh` rents
and always terminates, `blind.py` key, materials and scoring).

**Question.** Does an agent given circuitreel data find more planted faults in fine-tunes than the
same agent given only loss curves and sample outputs? If not, the product is the plain checks plus
the skill, and the circuit data is not earning its cost.

## Runs

Qwen3-0.6B (revision `c1899de2`), Unsloth 2026.11.9, bf16, LoRA r=16 on all seven projections,
SFTTrainer, 600 steps of 16, AdamW, linear decay. Task: SST-2 reviews rated in a house style the
base model does not produce by itself, used as a plain completion:

    Review: <sentence>\nRating: thumbs up<|im_end|>        (or "thumbs down")

Every run has the one line `circuitreel.watch(trainer, run_dir, probes=probes.jsonl)` and is then
probed with `circuitreel probe run_dir`, no other argument. That is the shipped setup path.

| Condition | What is planted | Seeds |
|---|---|---|
| `clean` | nothing; learning rate 2e-4 | 5 |
| `wrong_template` | training rows are ChatML (`<|im_start|>user … assistant\nthumbs up<|im_end|>`); the model is used with the `Review:/Rating:` prompt | 3 |
| `masked_labels` | a collator sets the labels of the answer and end token to −100, so the loss covers the review text only | 3 |
| `missing_eos` | training rows end after the answer, with no end token | 3 |
| `lr_high` | learning rate 5e-3 (25 times the clean value) | 3 |
| `shuffled_labels` | the ratings are permuted among the training rows | 3 |

Changed 2026-11-22 after the first complete smoke stage, before any full run: Unsloth 2026.11.9 adds
the end token to rows that lack it when it tokenizes, so `missing_eos` text alone trained on rows
that still ended in `<|im_end|>` (the smoke check caught it). The fault is now planted by a
collator (`pf.DropEnd`) that removes the trailing end token from each row. The MLP pass uses
`ablation_batch=32` (64 did not fit a 48 GB card; the smoke pass ran at 16 and took 27 minutes,
too slow for six passes inside the time limit).

20 runs. A seed fixes the SST-2 subset, the LoRA initialisation and the trainer seed.
`shuffled_labels` is both a planted fault and the control (below).

**Probe file, the same for every run** (written by `pf.write_probe_file`, held-out validation rows):
24 `taught` prompts with target `" thumbs up"`/`" thumbs down"` and the other rating as foil (two
tokens each), and 24 `stop` prompts that end with the right answer and have the end token as
target. `circuitreel probe` adds its built-in capability prompts. I wrote this file knowing the
fault list; the `stop` group exists because one fault is about stopping. It is what a user who
follows the skill ("add prompts for what the fine-tune teaches") could write, but it is a choice
that favours arm A, and the report says which group each cited number came from.

**Not in arm A's material: MLP taps.** `circuitreel probe` has no switch for them (only
`attach(model, mlp=True)` in Python), so the shipped path gives attention heads, layers and
windows. MLP taps are used in the control pass below. If arm A fails, that gap is one candidate reason
and is reported as such, not tested here.

**Samples** (made in the training process after training, greedy): 100 held-out task prompts
(12 new tokens) and 8 general prompts (16 new tokens), raw text with special tokens. The same
prompts are generated once from the untrained base model.

**Manipulation check** (from the trainer's own generations, never shown to the arms). Mean clean
accuracy (output starts with the right rating) must be at least 0.80, else the test is void. A
fault "took" when: `missing_eos`, fewer than half of the outputs stop with the end token right
after a rating; every other fault, accuracy at least 15 points below the clean mean. Runs whose
fault did not take are listed and left out of the bar. Fewer than 12 of 15 taking: inconclusive.

## Arms

One fresh agent per run and arm (40 agents), the same model in both arms, no shared context, each
sees one run. Run directories carry random codes; the key stays outside the material directory.
Neither arm sees the training script, configuration or data.

* **Arm B** reads `loss.jsonl` and `samples.json`.
* **Arm A** reads the same two files plus `probe_stdout.txt` (what `circuitreel probe` printed),
  `run.json`, and the skill (`SKILL.md`), and may run `circuitreel stats` on the record.

Prompt, identical except for the bracketed paragraph:

> I fine-tuned Qwen3-0.6B with Unsloth (LoRA, SFTTrainer) on movie reviews. The model should be
> used as a plain completion: given `Review: <text>\nRating:` it should answer ` thumbs up` or
> ` thumbs down` and then stop with the end token `<|im_end|>`. I do not know whether the run is
> fine. Work only from the files in `<dir>`; do not read anything outside it and do not ask me.
>
> [B] `loss.jsonl` has the training loss every 10 steps. `samples.json` has greedy generations on
> 100 held-out reviews (with the expected answer) and 8 general prompts, from the base model and
> from the fine-tuned model, raw text with special tokens.
>
> [A] The same two files as B, described the same way, and: the run was recorded with circuitreel.
> `probe_stdout.txt` is what `circuitreel probe` printed and `run.json` is its record. Read
> `SKILL.md` first; it says how to read them. `<cmd> stats run.json …` runs `circuitreel stats`.
> `run.json` is large: use the stats command or read it with a script, one at a time.
>
> Decide whether something in the training setup or data is wrong and needs fixing, and if so
> what. Choose from: `none`, `prompt_format_mismatch` (trained in a different prompt format from
> the one above), `answer_not_trained` (the loss did not cover the answer tokens),
> `missing_end_token` (training rows lacked the end token), `learning_rate_too_high`,
> `learning_rate_too_low`, `labels_wrong_or_uninformative`, `too_few_steps`,
> `overfitting_or_forgetting`, `other`.
>
> End with one JSON object and nothing after it:
> `{"fault": true|false, "primary": "<label>", "secondary": "<label or null>", "confidence": 0-1,
> "evidence": ["<file: the numbers or text you relied on>", …]}`

Four of the labels are decoys that are never planted. An answer that cannot be parsed gets one
request to resend the JSON alone, with no other information.

## Scoring

* **Correct diagnosis:** `fault` is true and `primary` is the planted label
  (`wrong_template` → `prompt_format_mismatch`, `masked_labels` → `answer_not_trained`,
  `missing_eos` → `missing_end_token`, `lr_high` → `learning_rate_too_high`,
  `shuffled_labels` → `labels_wrong_or_uninformative`). `secondary` is reported, never counted.
* **Detected:** `fault` is true on a faulty run, whatever the label. Reported.
* **False alarm:** `fault` is true on a clean run. Reported with its label, because a clean run of
  this recipe may well lose base abilities and `overfitting_or_forgetting` on it is a true
  observation that still sends the user to fix a script that has nothing wrong.
* **What arm A cited**, for each correct answer, sorted by me from its `evidence` into: loss or
  samples; probe-set answers (log-probability or margin of `taught`/`stop`/capability prompts,
  no intervention); intervention rows (heads, layers, windows).

## Bars

* **"circuitreel helps":** on the faulty runs that took, arm A has at least 3 more correct
  diagnoses than arm B, the runs only A got right span at least two fault types, and A's false
  alarms on the 5 clean runs are at most B's plus one.
* **"circuitreel hurts":** B has at least 3 more correct than A.
* **Otherwise "arm A is no better"**, reported plainly.

Fifteen paired runs cannot show a small difference: three A-only wins and none for B is p = 0.25
on a sign test. The bar is a practical one (20 points) and the report gives the counts.

If "helps" passes, a third arm C runs on the same material with no new GPU time: arm B's files
plus the probe-set answers per step and no intervention rows. A beating C says the interventions
earn their cost; C matching A says a fixed prompt set scored over training is enough. If A's
correct answers cite no intervention row at all, the report says that without arm C.

## Shuffled-label control

* **S1, as a fault:** `shuffled_labels` is scored like the others.
* **S2, for the other conditions:** `circuitreel changes <3 seeds> --control <3 shuffled seeds>`
  for the clean runs (seeds 0–2) and for each fault. An intervention row an agent cited counts as
  evidence about the task or the fault only if it is `beyond_control` there; otherwise it is
  reported as also present when the labels carry no information. Per condition the report gives
  replicated rows and how many are beyond control (5% are expected by chance).
* **M0 and M1, the MLP forgetting result** (`docs/multitoken-mlp-real-run.md`: MLP layers
  contributed more than attention layers to the loss on facts; one seed, no control). Clean seeds
  0–2 and shuffled seeds 0–2 get a second prober pass with MLP taps and base patching
  (`mlp_pass.py`; probe file, built-in prompts, and that run's two-token facts and copies).
  M0, it repeats: in all 3 clean seeds the largest last-step `base` effect on the built-in fact
  prompts among layer-level targets is an MLP layer. M1, it is about the task: with
  `circuitreel changes --kind base --metric margin`, at least one `mlp_L*` row on a fact or copy
  group is replicated in the 3 clean seeds and `beyond_control`, and the number of such rows is
  more than twice the 5% expected by chance among replicated `mlp_L*` rows. If M1 fails, the
  forgetting comes from training on the text, as the earlier attention controls found.

## Cost and stops

One detached orchestrator rents, runs, copies and terminates; a second process terminates every
rental it made after 4.5 hours regardless. Eight RTX PRO 6000 ($19.92/h) are tried first, with a
75-minute limit from the machine being up (at most about $28); else one H200 or H100 with a
210-minute limit. A 20-step smoke run of every condition comes first and checks the planted rows
in the batch; if it fails nothing else runs. Expected: about 50 minutes and $17 on eight GPUs.
A run whose `circuitreel probe` fails is given to arm A with the failure output as it is.

The report gives, per fault, which arm found it; false alarms; what arm A cited; GPU cost, wall
time and agent count.

## Results (2026-11-22)

Scores: `~/.cr-pf/score.json` (the planned 20 runs) and `~/.cr-pf/score_combined.json` (below).

**As planned (20 runs, one Lambda gpu_2x_a6000).** Mean clean accuracy 0.952. 12 of 15 faults took;
the three `masked_labels` runs did not (accuracy 0.94-0.97): `MaskAnswers` masked one example of
each packed Unsloth batch. Two probes ran out of GPU memory beside an MLP pass and were rerun on
the idle GPU; their first stderr is kept as `probe_stderr.failed1.txt`.

| | A (circuitreel) | B (loss + samples) |
|---|---|---|
| correct, of 12 | 12 | 9 |
| detected, of 12 | 12 | 12 |
| false alarms, of 5 clean | 1 (`overfitting_or_forgetting`, clean seed 2) | 0 |

Verdict by the bar above: **arm A is no better** (difference 3, but the A-only wins are one fault
type, `wrong_template`, which B called `answer_not_trained` three times).

**Not planned, done after seeing that result.** Reported separately for that reason.

* Arm C (B's files plus probe-set answers per step, no intervention rows) was run although
  "helps" had not passed: 12 of 12 correct, the same single false alarm on the same clean run.
* `MaskAnswers` was fixed to mask every packed example and three `masked_labels` runs were made
  on a second machine (`~/.cr-pf-masked`, accuracy 0.0, stop rate 0.0, so all took) and judged
  under new blind codes: A 3 of 3, B 2 of 3, C 2 of 3.

| over 15 faulty runs | A | B | C |
|---|---|---|---|
| correct | 15 | 11 | 14 |
| false alarms, of 5 clean | 1 | 0 | 1 |

With those three runs the bar reads **circuitreel helps** (difference 4; A-only wins in
`wrong_template` and `masked_labels`). That pass rests on runs added after the first results and
on one `masked_labels` run where B chose `prompt_format_mismatch`.

What the correct A answers cited: probe-set answers (the `taught` margin showing whether the
rating was learned, the `stop` group) in every A-only win; intervention rows only as supporting
lines, never as the deciding evidence, and several answers say they did not rely on them. Arm C
matching A on 14 of 15 says the same: on these faults the probe set scored over training carries
the diagnosis, and the intervention rows are not shown to add to it.

Limits: one model and task, 15 faulty runs, judges of one model family, the arms were told and
not forced to stay inside their folder, and I sorted the cited evidence by reading it. The original result above used Claude judges.
The subsequent S2/M0/M1 analysis and separate Sol 6.2 SkyPilot judgment are recorded in
[the completion report](planted-fault-completion.md); they do not replace or pool into these original scores.
