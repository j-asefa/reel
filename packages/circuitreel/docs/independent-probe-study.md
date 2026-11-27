# Prospective independent study: structured extraction and causal localization

Status: **design fixed before collecting these outcomes; not launched**. This document
specifies the next study, not authorization to rent hardware. No data from its runs exists.
Before execution, implement and freeze code, generated datasets, probe JSONL files, full
model/tokenizer revision and environment lock hashes in one public manifest. If that changes,
issue a dated amendment before collecting outcomes. No tuning against judgment results.
This protocol is separate from SST-2 and from the post-hoc Sol 6.2 C follow-up.

## Primary question and independent task

Does a fixed probe battery improve diagnosis of structured-extraction fine-tunes over loss
and generations? Do intervention measurements add to the same baseline probe information?
Use Qwen3-0.6B at the original study's pinned revision (resolve and record the full revision
before execution), bf16 LoRA r=16 on all seven projections, 600 optimizer updates, effective
batch 16, AdamW, linear LR decay, normal LR 2e-4. Keep the model fixed to isolate the change
of task; no claim of model-family generalization.

Task: extract destination city and urgency from synthetic shipping requests into exactly
`{"city":"<city>","priority":"normal|urgent"}` followed immediately by the model end token.
Use balanced cities and priorities, shuffled field order, distractor place names, negation
of urgency, and multiple paraphrases. The training format is plain `Request: ...\nJSON:`.
Build 4,096 training examples per seed, 200 held-out generation examples and the fixed probes.
Split by entire template families and entity combinations, not by randomly selecting near-
duplicate strings. All sets must be disjoint and hashed; audit duplicates before training.
A closed lexical generator and an exact JSON parser provide ground truth, not an LLM labeler.
Development uses separate seed 999 and excluded templates, at most two smoke attempts. Main
seeds 100–109 have not been used in the earlier SST-2 study; no previous seed counts again.

Sixty primary runs: clean seeds 100–109, plus ten seeds 100–109 for each fault below. Within
a seed, data identities and initialization are matched across conditions. There is no seed
replacement or extra run after scores are seen. Keep artifact directories immutable and
verify remote/local SHA-256 manifests before terminating hardware.

| Fault | Fixed implementation |
|---|---|
| Wrong template | Train ChatML requests/answers, deploy plain `Request:/JSON:`. |
| Answer not trained | Mask every answer AND end-token label in each packed example. |
| Missing end token | Collator removes terminal EOS; assert tokenized batches lack it. |
| High learning rate | 5e-3, other settings unchanged. |
| Uninformative labels | Permute city/priority output pairs among rows, preserving their marginal frequencies. |

Packing assertions inspect every example in at least two complete batches for every condition.
Any assertion failure invalidates that implementation before the main stage; fix only through
a documented amendment and new freeze. Do not silently include pre-fix runs.

## Fixed probes, measurements and arms

Freeze before training: 24 plain-format task probes with plausible wrong-answer foils,
24 same-task alternate-ChatML probes, and 24 stop probes that supply the correct JSON and
ask for EOS. Use 8 of each construction type/urgency pattern in the task set. Also retain
up to 30 each of the existing fact/sum/copy capability prompts answered by the initial base
model. Select this capability set once and share it across all conditions. Snapshot steps
are 0, 60, 120, ..., 600. No extra prompts after observing a fault. The alternate-format
battery is a declared response to the earlier template-confusion failure; its prior design
knowledge must be reported, not presented as fault-agnostic discovery.

At final weights and the base model, greedily generate all 200 held-out requests with a
64-new-token limit. Report exact parsed field accuracy, valid-JSON rate and actual stopping
rate (EOS immediately after a valid JSON object). Probe EOS probability is a separate proxy,
never a substitute for generated stopping rate. Record accuracy, answer-vs-foil margin,
sequence log P and retention of the fixed initial capability cohort across snapshots.

Three arms, same frozen Sol 6.2 configuration, one fresh context per run and arm (180 judges):
B gets loss + identical held-out generation samples; C gets B plus baseline probe answers;
A gets exactly C's files plus intervention records and their measurement definitions.
Thus A and C have identical baseline presentation. All receive the same diagnostic guidance,
label definitions and decoys. Shuffle opaque codes and assignment order. The key is outside
materials. Prefer enforced read-only per-packet isolation; record any weaker instruction-only
isolation. Archive exact prompts, model configuration, hashes and original verdicts.

Freeze the intervention suite before execution: head and whole-attention-layer zero/mean,
MLP-layer zero/mean, and base patching against the same pretrained base before fine-tuning, with paired numerical
nulls. No ranking/head-selection changes after seeing results. Record explicit counts and
runtime; conclusions concern this suite, not all possible interpretability methods.

## Manipulation check, scoring and stop rules

Clean mean field accuracy must be >=.85; otherwise the study is void. A fault takes when
accuracy is >=15 percentage points below the clean mean, except missing EOS: stopping rate
must be <.50 while field accuracy is within .10 of the clean mean. Require >=40/50 effective
faults AND >=8/10 in every fault family; otherwise report inconclusive. Exclude ineffective
faults from diagnosis denominators, report all of them, and do not reclassify them as clean.
No adaptive replacement seeds. Report the five fault families separately.

Primary comparisons are C−B and A−C on eligible faults, paired by code and blocked by training seed. Correct means the
single primary diagnosis names the planted fault; secondary labels do not count. Detection
and false alarms on the ten clean runs are separate. Report every case-level paired discordance. For inference, sum the paired correctness
indicators within each of the ten training-seed blocks, and enumerate all 2^10 sign flips
of those block totals. The two-sided randomization p-value is the fraction whose absolute
sum is at least the observed absolute sum. This assumes arm-label exchangeability under
the null at the seed-block level; cases sharing training data/initialization are not treated
as independent trials. Use Holm correction across these two primary tests. Report eligible
counts per seed and exact randomization uncertainty, not a binomial interval over 50 cases.
A positive result requires BOTH corrected p<.05 and the practical bar: >=20 percentage-point
net accuracy gain, first-only wins in >=2 families, and at most one extra clean false alarm.
Failing the bar is no demonstrated advantage, not proof of equivalence. With this sample the
study is designed to detect large effects; do not claim precision for small differences.
All judged cases and malformed verdicts stay in the accounting. One JSON-only repair allowed;
unrepairable or missing verdicts make the paired analysis incomplete, not silently smaller.

## Secondary intervention-specific hypothesis (report separately)

Ordinary label/template faults may be distinguishable from answers alone. Test a distinct
question where interventions have an explicit predicted advantage: localizing an injected
internal disruption. After primary clean training, use clean checkpoints at seeds 100–102.
Create four evaluation-only lesions per seed: multiply the attention head-0 output at layer
6 or 20, or the MLP output at layer 6 or 20, by −4 BEFORE the recorder's patch point. No
additional fine-tuning. Add the three unlesioned checkpoints as controls: 15 cases, 45 fresh
A/B/C judges. These are artificial lesions, not representative training mistakes.

Freeze a clean-checkpoint restoration intervention for every attention layer and MLP layer.
Its source is the corresponding unlesioned trained checkpoint, explicitly distinguished from
pretrained-base patching. All targets are offered; the ground-truth layer is not revealed by
file names, metadata or target selection. A gets C's exact baseline packet plus these effects.
Require independent hooks to verify the lesion and restoration ordering before collecting
outcomes. A lesion takes only if it reduces held-out field accuracy by >=.15 and restoring
its true site returns accuracy to within .02 of the unlesioned checkpoint. No amplitude or
site search after outcomes; require >=8/12 effective lesions, >=3 of each component family.

Judges select one family+layer from every attention/MLP layer in the frozen architecture,
or `none`. Primary localization score is exact family+layer, with detection separate. Predict
A exceeds C by >=4 correct localizations, with first-only wins in both attention and MLP
families and at most one extra false alarm on the three controls. Report exact paired
p-values descriptively; this secondary result cannot rescue a failed primary diagnosis bar.
Do not pool lesions or reused checkpoints with the 60 primary fine-tuning runs (ten shared training-seed blocks).

## Execution gate and cost accounting

Before any paid launch: freeze the code/data/probe/environment manifest, pass packing and
restoration-order smoke checks, estimate costs with a current quote, and set an explicit
approved money/time ceiling plus an independent termination watchdog. This document contains
no launch credentials or rental command and authorizes no spend. Stop at the ceiling; retain
partial artifacts and label incomplete. Report actual training/probing time, forward calls,
bytes, judge count, repairs and billed cost. Benchmark both modes on identical saved snapshots
in randomized order with warmup, before claiming the CPU fixture's speedup applies to Qwen/GPU.
