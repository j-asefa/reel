# Multi-token probes, MLP taps and a second-stack prober on a real fine-tune

Plan fixed 2026-11-22, before any GPU time. Scripts: `scripts/unsloth_spike/multitoken_run.py`,
`multitoken_driver.sh`; the fine-tune is `snapshot_follow.py train snap mt`.

## Setup

Qwen3-0.6B, Unsloth 2026.11.9, bf16, LoRA r=16 on all seven projections, SST-2, 1000 steps of
16 × 512 tokens. The training script uses only `snapshot_writer` (11 snapshots). Afterwards two
probers read the same spool:

* **Unsloth prober:** `attach(model, mlp=True).probe_spool(...)` with the adapter's defaults plus
  `base_context=model.disable_adapter`.
* **Second-stack prober:** plain transformers + PEFT with `hf_attention.attach(base, mlp=True)`,
  the same recorder settings, which also records attention rows.

Probe set (built from the tokenizer, checked at run time): 16 held-out SST-2 reviews in the
training format with the answer " positive" or " negative" and the other label as foil
(group `taught`); 8 fact prompts with two-token answers (`facts`); 8 copy prompts whose answer
is the last two words of a repeated list (`copies`).

## Bars

* **R1, it runs.** Training with `snapshot_writer`, then `probe_spool` with multi-token
  answers, foils, MLP taps and base patching, completes and writes a valid record.
* **R2, teacher-forced log-probability is right on a real model.** For every multi-token
  prompt at the last step, the recorded baseline log P differs by at most 0.05 from a separate
  computation in the same process (forward on prompt + answer prefix, log-softmax, sum).
* **R3, the trained task shows.** The `taught` group's mean margin (answer minus foil) rises
  by more than 1.0 logit from step 0 to step 1000, and at least 80% of its prompts are correct
  at step 1000.
* **R4, the MLP tap is exact and guarded on Unsloth.** At step 0 every `base/mlp_L*` effect is
  exactly 0 (LoRA starts as the identity, paired reference), and the call-count guard never
  fires during the run.
* **R5, the second stack accepts the spool.** The transformers + PEFT prober passes the
  frozen-weight fingerprint and parameter-set checks with no code change. If it does not, the
  differing names are reported and R6 is not run.
* **R6, the two stacks agree.** (a) The second-stack record has an attention row for every
  head. (b) Per cell (step × intervention, zero and mean ablation, logit margin, all prompts
  pooled) recorded in both, the prompt-averaged effects differ by no more than the wider of the
  two 95% bootstrap half-widths in at least 95% of cells. This covers heads, attention layers,
  windows and MLP layers. Reported: the largest difference of means and the per-prompt maxima.

Reported, not gated: prober wall time; per group, the attention layers and MLP layers with the
largest `base` effect at the last step. One seed and no shuffled-label control, so those are
descriptions of this run, not claims about the task.

## Results (2026-11-22, one H200, Hyperbolic rental `rental-id`, 09:22–09:31 UTC, about $0.70)

Run unattended by `multitoken_driver.sh`, everything in sequence on one GPU. Raw:
`spike_out/multitoken_unsloth.json`, `multitoken_hf.json`, `follow_train_mt.json`,
`follow_compare_R6_unsloth_vs_hf.json`. The two records and dashboards are kept locally in
`replays/multitoken/` (12 MB and 56 MB each; not committed). The probe set came out as planned:
16 taught, 8 facts, 8 copies; answers of one and two tokens.

| Bar | Result |
|---|---|
| R1, it runs | **pass**. 11 probed steps, 1,587 interventions per prompt at the full probes, 28 MLP layers. Training with snapshots took 91.0 s, blocked for 0.035 s in total. The Unsloth prober took 123 s afterwards. |
| R2, teacher-forced log-probability | **pass**. 16 two-token prompts; largest difference from the separate computation 0.00004 (limit 0.05). |
| R3, the trained task shows | **pass**. The `taught` margin rose from 0.91 to 4.95 logits, and 16 of 16 prompts are correct at step 1000. |
| R4, the MLP tap is exact and guarded | **pass**. 896 `base/mlp_L*` cells at step 0, all exactly 0; the call-count guard never fired. |
| R5, the second stack accepts the spool | **pass**, with no code change. |
| R6, the two stacks agree | **pass**. (a) An attention row for every one of 448 heads in every observation. (b) 4,116 of 4,132 cells (99.6%) within the interval: MLP layers 616 of 616, attention layers 616 of 616, windows 550 of 550, heads 2,334 of 2,350. Largest difference of means 0.38 logits (zero-ablating MLP layer 1 at step 400: −9.82 against −9.43). |

Reported:

* **Per-prompt numbers differ more between the stacks than the averages do.** The largest
  per-prompt differences were 0.76 logits in a baseline margin and 8.9 in a single effect, and
  the two stacks picked different focus heads. The verdict (`detected`, `small`, …) is the same
  in 93.6% of cells. Read the averages and intervals, not single prompts, when comparing stacks.
* **The second-stack prober took 147 s** against 123 s, and its record is 56 MB against 12 MB
  because it carries attention rows.
* **Margins over training, mean per group** (answer minus foil for `taught`; answer against the
  best other token, summed over the two answer positions, for the others):

  | Step | 0 | 200 | 400 | 600 | 800 | 1000 |
  |---|---|---|---|---|---|---|
  | taught | 0.91 | 2.83 | 3.24 | 4.73 | 4.21 | 4.95 |
  | facts | 3.17 | −1.21 | −3.63 | −6.89 | −6.81 | −6.35 |
  | copies | 5.92 | 2.26 | 1.34 | −0.41 | −2.25 | −3.95 |

* **What putting the base model back changes at step 1000** (mean change in margin; positive
  means the fine-tune's change to that component hurts the group). Both stacks give the same
  top three in each cell, within 0.2 logits:

  | Group | Attention layers | MLP layers |
  |---|---|---|
  | taught | L17 −2.3, L15 −1.7, L14 −1.3 | L5 −1.8, L17 −1.4, L16 −1.3 |
  | facts | L19 +2.5, L18 +2.1, L22 +1.8 | L19 +4.0, L20 +3.9, L16 +3.7 |
  | copies | L25 +3.3, L3 +2.8, L17 +2.6 | L21 +3.5, L20 +2.7, L22 +2.6 |

  In this run the largest single contributions to the loss on `facts` are MLP layers, not
  attention layers. That is one seed with no shuffled-label control and 8 prompts per group, so
  it describes this run. The earlier control runs (`unsloth-spike-plan.md`) showed such changes
  also appear when the labels carry no information, so nothing here says the sentiment task
  caused them.
