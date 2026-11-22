# Existing-data controls and separate SkyPilot judgment

This completes the analyses in [the planted-fault protocol](planted-fault-test.md), using
existing records only. No training or GPU rental was performed. The original planned
experiment, the later fixed-mask supplement and the SkyPilot judgment remain separate.

## S2: shuffled-label comparisons

Both batches have three clean seeds (0–2), three seeds of each fault, and three shuffled-label
controls. We used `replicated_changes`, the implementation behind `circuitreel changes`,
with its declared defaults: zero ablation, log probability, minimum effect 0.1, 2,000 bootstrap
resamples with seed 0, 95% prompt intervals and a minimum-prompt warning threshold of 20.
Changes are final minus initial intervention effects, relative to each observation's paired
null when present. A row must replicate with the same sign in all three condition seeds;
`beyond_control` additionally requires the across-seed Welch interval and effect-size rule.
The table counts group × intervention rows, not independent discoveries.

| Condition | Original replicated | Original beyond control | SkyPilot replicated | SkyPilot beyond control |
|---|---:|---:|---:|---:|
| clean | 513 | 8 | 513 | 8 |
| wrong_template | 519 | 173 | 519 | 173 |
| masked_labels, ineffective pre-fix | 519 | 7 | 519 | 7 |
| missing_eos | 440 | 68 | 440 | 68 |
| lr_high | 726 | 185 | 726 | 185 |

Full rows, including per-seed means and verdicts, differences and intervals, are in
[original](../reports/planted-fault/original/summary.json) and
[SkyPilot](../reports/planted-fault/skypilot/summary.json), with adjacent `S2-*.json` files.
The clean beyond-control fraction is 1.56%, below the nominal 5% reference. The largest
fault-specific counts occur for high learning rate and wrong template. For missing EOS,
57 of the 68 beyond-control rows are in the deliberately selected `stop` group.

These are uncorrected, correlated tests, so counts are candidates for investigation, not
proof that each row identifies a causal mechanism. S2 here is the protocol's zero/log-P
comparison, not a blanket validation of citations about other intervention kinds or metrics.
The archived original A verdict JSONs retain broad `cites` categories rather than the full
row-level `evidence` text. A generic `interventions` citation therefore cannot be certified
as `beyond_control` and is not promoted to task-specific evidence by this analysis.
The pre-fix masked-label rows are reported for completeness but cannot establish evidence
about an effective masking fault. No supplemental fixed-mask runs enter these comparisons.

## M0 and M1: six existing MLP records per batch

M0 tests the largest **positive rescue in margin** from restoring a base component, averaged
over the 30 built-in `fact` prompts, among attention layers and MLP layers at step 600.
This follows the earlier forgetting result's signed interpretation: positive rescue means
the fine-tune's change to that component hurt the group.

| Clean seed | Largest signed base effect | Mean margin rescue | MLP winner? |
|---|---|---:|---|
| 0 | attention layer 11 | +0.295833 | no |
| 1 | MLP layer 22 | +0.331250 | yes |
| 2 | MLP layer 10 | +0.889583 | yes |

Both batches give this table. **M0 fails the all-three-seeds bar.** The protocol's phrase
“largest effect” could also mean absolute magnitude: that alternative picks MLP layers
1, 9 and 10, with −0.408333, −0.458333 and +0.889583. It would pass a magnitude-only bar,
but the first two values worsen the facts when patched and do not repeat the earlier
“largest contributions to forgetting” claim. Both rankings are preserved in `summary.json`.

M1 uses base patching and margin, comparing clean seeds 0–2 against shuffled seeds 0–2.
Among fact/copy groups, 10 MLP rows replicate: 6 `fact`, 1 `copy`, 0 `facts2`, 3 `copies2`.
**None is beyond control. M1 fails:** 0 does not exceed twice the 5% expectation
(4.2 rows among all 42 replicated MLP rows, including the other prompt groups),
and no qualifying row exists. The two-token groups have only eight prompts and their
within-run intervals are provisional. This supplies no evidence that the MLP forgetting
pattern is specific to informative task labels; it is consistent with changes also caused
by training on the same text with shuffled labels. It does not establish the unique cause
of forgetting.

Full M1 rows and both M0 rankings are stored per batch. Six existing MLP records in each
batch were read; no new MLP pass was launched.

## Batch provenance

[Provenance](../reports/planted-fault/provenance.json) records file SHA-256 hashes,
measured-field equality and all **20 SkyPilot `JOB_OK` markers**. For every paired code,
`run.json` observations, prompts and steps match exactly across the two batch directories;
training task/general generations, accuracy and stop rate also match. All six paired MLP
records have identical measured observations, prompts and steps. Byte hashes differ because
records also hold metadata.

The directories and judgments remain distinct, but these matching measurements and reused
seed identities do **not** increase the independent sample size. These checks do not establish
whether equality comes from deterministic execution or copied intermediate artifacts.
Do not count the two directories as independent empirical replications.

## SkyPilot: separate Sol 6.2 judgment

All 20 jobs have `JOB_OK`. Forty fresh `gpt-6.2-sol` judge contexts evaluated one blinded
code/arm each, using the same model for A and B as requested. All 40 verdicts passed schema
validation. [Score](../reports/planted-fault/skypilot/score.json),
[verdicts](../reports/planted-fault/skypilot/verdicts),
[exact prompts](../reports/planted-fault/skypilot/judge-prompts.json),
[judge manifest](../reports/planted-fault/skypilot/judge-manifest.json) and
[input hashes](../reports/planted-fault/skypilot/judge-input-sha256.json) are archived separately.
The 160 input files were rehashed unchanged after judging.

Mean clean accuracy is **0.952**, above the 0.80 validity threshold. Twelve of 15 faults took.
The pre-fix `masked_labels` seeds 0/1/2 (`r302287`, `r1eb3fc`, `r117f2d`) have accuracy
0.94/0.97/0.96, so none meets the required 15-point accuracy drop. All three are excluded
from the fault denominator; they are not reclassified as clean runs. The five actual clean
runs alone determine false alarms. No fixed-mask supplement is substituted.

| Measure | A: circuitreel | B: loss + samples |
|---|---:|---:|
| Correct diagnoses, eligible faults | 9 / 12 | 9 / 12 |
| Fault detected, eligible faults | 12 / 12 | 12 / 12 |
| False alarms, clean runs | 1 / 5 | 0 / 5 |
| wrong_template correct | 0 / 3 | 0 / 3 |
| missing_eos correct | 3 / 3 | 3 / 3 |
| lr_high correct | 3 / 3 | 3 / 3 |
| shuffled_labels correct | 3 / 3 | 3 / 3 |

**Verdict: arm A is no better.** Difference in correct diagnoses is zero. Both arms miss all
three template mismatches; A's sole clean false alarm is `overfitting_or_forgetting` on seed 2.
The saved A evidence entries cite answer summaries, losses or generations; none names a
head/layer intervention row, so no intervention citation is credited by S2. The conditional
“helps” bar did not pass; no SkyPilot arm C was run.

This is a separate **Sol 6.2 rejudgment**, not a replacement for the original Claude result
(A 12/12, B 9/12). Judge family changed, and the fresh prompts allowed computation from each
packet's JSON rather than providing the external `circuitreel stats` executable. Reading was
restricted by instructions to each arm's directory, not by an OS filesystem sandbox. These
limitations, the identical recorded measurements across directories, and the small sample
prevent an independent-replication or general agent-performance claim. No new GPU rental or
model training was used for this judgment.

To rescore the archived judgments, prepare a state directory with the archived `jobs.txt`
and `verdicts/`, and a `raw/` symlink to the SkyPilot raw directory, then run
`PF_STATE=<state-directory> python scripts/planted_fault/blind.py score`.
The scorer now also enforces the protocol's clean-accuracy validity threshold before its
help/hurt bar; fixtures cover both that threshold and exclusion of ineffective mask runs.

## Reproducing the CPU analysis

With CircuitReel installed, run from the repository root:

```sh
python scripts/planted_fault/analyze.py --raw ~/.cr-pf/raw --jobs ~/.cr-pf/jobs.txt --out reports/planted-fault/original
python scripts/planted_fault/analyze.py --raw ~/.cr-pf-sky/raw --jobs ~/.cr-pf/jobs.txt --out reports/planted-fault/skypilot
python scripts/planted_fault/provenance.py --first ~/.cr-pf/raw --second ~/.cr-pf-sky/raw --jobs ~/.cr-pf/jobs.txt --out reports/planted-fault/provenance.json
```

The input manifests identify every analyzed recording. Raw recordings remain in their
existing batch directories; the repository contains derived tables and provenance rather
than another copy of the multi-gigabyte inputs.

## Follow-up

The subsequent [probe-only follow-up](probe-only-followup.md) adds 20 fresh Sol 6.2 arm C
judgments and a paired CPU cost benchmark. Its separate status and frozen A/B results are
preserved; it supplies no additional independent training replicate.
