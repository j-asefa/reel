# Base-model patching and direct attribution on a real LoRA fine-tune

Run 2026-11-21 on one H100 (Hyperbolic rental `rental-id`, 21 minutes, terminated).
Script: [`scripts/unsloth_spike/base_patch.py`](../scripts/unsloth_spike/base_patch.py); bars were
written in its docstring before the run. Raw results: `spike_out/base_patch_{unsloth,hf}.json`,
`spike_out/base_patch_diag.json`. This is one seed on one model; it shows the measurement works,
not which heads matter in general.

Setup: Qwen3-0.6B in bf16, LoRA r=16 on all attention and MLP projections, SST-2 sentiment
fine-tune, 24 probe prompts (facts, one-digit sums, copying) that SST-2 does not train.
`base_context=model.disable_adapter`.

| | Unsloth (`apply_o` adapter), 1000 steps | transformers + PEFT (HF adapter), 400 steps |
|---|---|---|
| Bar 1: at step 0 every `base` effect equals the baseline, within 0.05 logits | **fail**: 0.375 | **fail**: 0.3125 |
| Bar 2: logits inside `base_context` after training equal the step-0 logits, within 0.05; tuned logits differ | pass: 0.0; tuned differ by 21.4 | pass: 0.0; tuned differ by 14.0 |
| Bar 3: trainable weights hash the same across a probe; `requires_grad` unchanged; train mode restored | pass | pass |
| Bar 4: both direct-attribution checks pass at every probe | not applicable (no readout wired for Unsloth) | pass, 11 probes, RMSNorm recognised; worst relative error 0.063 (margin), 0.0038 (norm) |
| Held-out SST-2 accuracy, before → after | 0.735 → 0.895 | 0.75 → 0.92 |
| Probing cost, share of training time after step 0 | 14.8% | 16.2% |

## Why bar 1 failed

The bar was wrong for bf16, not the measurement. `base_patch_diag.py` measured, at step 0:

| | bf16 | fp32 |
|---|---|---|
| Head outputs at the ablation site, adapters on vs off, max difference | 0.0 | 0.0 |
| Null intervention (the batched pass with nothing replaced) vs the baseline pass, max margin difference | 0.1875 | 0.00003 |
| `base` effects vs baseline, max margin difference | 0.375 | 0.00008 |
| Single-head zero ablation, median absolute margin change | 0.125 | 0.080 |

At step 0 the base model's head outputs are bit-identical to the tuned model's, so the `base`
patch writes back exactly what was there. The margin still moves by up to 0.375 logits in bf16
because the same prompt in a larger batch gives slightly different bf16 logits; a pass that
replaces nothing moves it by 0.19. In fp32 bar 1 passes with a margin of 600×. Restating bar 1
(for example: `base` effect at step 0 no larger than twice the null-intervention difference in
the same dtype) is the owner's call and would be set before a new run.

## What this means for reading the panels in bf16

* The per-prompt noise of any intervention in bf16 on this model is about 0.2–0.4 logits. The
  median single-head zero-ablation effect is 0.125. **Most single-head cells on Qwen3-0.6B in
  bf16 are below the noise floor of one prompt.** Means over the 24 prompts reduce it, but the
  recorder does not measure or show the floor today.
* Layer rows are larger: after 1000 Unsloth steps, putting the base attention back in layer 9
  lowers the probe margin by 0.79 logits on average (the change there helps these prompts), and
  in layers 20 and 25 raises it by 0.73 and 0.65 (the change there hurts them).
* Recording a null intervention in every intervention batch, and measuring effects against it
  instead of against the separate baseline pass, would remove the batch-size part of the noise
  and give the dashboard a floor to draw. Not built.

The delivered records: `replays/qwen3_unsloth_base_patching_dashboard.html` and `.run.json`.
The transformers + PEFT record (23 MB each) is not committed.
