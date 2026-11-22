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
