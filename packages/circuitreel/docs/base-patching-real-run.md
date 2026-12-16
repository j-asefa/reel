# Base-model patching and direct attribution on a real LoRA fine-tune

Run 2026-11-21 on one H100 (Hyperbolic rental `rental-id`, 21 minutes, terminated).
Script: [`scripts/unsloth_spike/base_patch.py`](https://github.com/j-asefa/em-weight-localization/blob/main/scripts/unsloth_spike/base_patch.py); bars were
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
  instead of against the separate baseline pass, removes the batch-size part of the noise.
  Built after this run; see the second and third runs below.

The first run's record was replaced by run 3's (below). The transformers + PEFT records (23 MB
each) are not committed.

## Second and third runs: paired reference, then same-size sources

Same day, rental `rental-id` (17 minutes, terminated). Bar 1 was restated in the script
before the second run: at step 0 the largest `base` effect, measured against the untouched
copy in the same forward pass, is at most twice the largest difference between two untouched
copies in one pass. Raw results: `spike_out/base_patch_unsloth_run2.json`,
`base_patch_unsloth_run3.json`, `base_patch_hf_run3.json`.

| Run | Recorder | Bar 1: paired step-0 effect (limit) | Unpaired, for comparison | Bars 2–4 |
|---|---|---|---|---|
| 2, Unsloth | null reference in every pass | **fail**: 0.375 (limit 0.0) | 0.375 | pass |
| 3, Unsloth | + patch sources computed in a pass with the same number of rows | pass: 0.0 (limit 0.0) | 0.1875 | pass |
| 3, transformers + PEFT | same | pass: 0.0 (limit 0.0) | 0.25 | pass; direct checks worst relative error 0.071 (margin), 0.0043 (norm) |

Run 2 failed for a reason the first diagnosis missed. Two untouched copies in one pass agreed
exactly, so the reference was sound. But the outputs being patched in were captured in a small
pass (one row per prompt) and written into a large one (65 or 66 rows per prompt), and in bf16
the same head produces slightly different outputs at the two batch sizes. The recorder now
computes patch sources in a pass with the same number of rows as the pass they feed. With that,
writing back the base model's outputs at step 0 changes nothing, exactly, on both stacks.

What the three Unsloth runs show after 1000 steps:

* Two untouched copies in one pass never differed (`margin_repeat` 0.0 at every step), while an
  untouched copy differed from the baseline pass by up to 0.5 logits. The pairing removes that.
* The median single-head zero-ablation effect, averaged over the 24 prompts, is 0.09–0.10
  logits; the largest is about 8.
* **The layer ranking is not stable from run to run.** The five layers with the largest `base`
  effect were L9, L20, L25, L7, L17 in run 1; L6, L3, L7, L25, L9 in run 2; L20, L25, L17, L7,
  L6 in run 3. Training on the GPU is not deterministic, so these are three different
  fine-tunes. L25 and L7 appear in all three with the same sign. A claim about which layers a
  fine-tune changed needs several seeds.
* Probing cost 7.5–7.7% of training time in runs 2 and 3 (Unsloth) and 10.9% (PEFT). Training
  itself was about twice as slow on this rental as on the first (200 s against 104 s for 1000
  steps), so these shares are not comparable with the first run's 14.8%.

`margin_repeat` measures repeatability only. It does not say how far a bf16 effect is from the
same effect in float32; the earlier Unsloth work measured that difference at about 0.5 nats.

The delivered Unsloth record is now run 3: `replays/qwen3_unsloth_base_patching_run3_dashboard.html`.

## Five seeds (criterion fixed before the run)

The three runs above disagreed on which layers the fine-tune changed. Five more Unsloth runs
(`run_gpu.sh baseseeds`: 1000 steps, batch 16 × 512, bf16, Qwen3-0.6B, seeds 1234–1238; the
seed sets the LoRA initialisation and the data order, the probe prompts stay fixed), analysed
with `scripts/unsloth_spike/analyze_base_seeds.py`.

Criterion, fixed now: a layer or a head counts as **consistently changed** for a prompt
category (facts, sums, copies; 8 prompts each) if its `base` effect at step 1000, the mean
change in logit margin over the category's prompts when the base model's output is put back
(paired reference), has the same sign in all five runs and is larger than 0.5 logits in every
run. 0.5 is the largest per-prompt gap between bf16 and float32 single-head effects measured on
this model (`unsloth-spike-plan.md`, "QLoRA and seeds"). Four of five is reported as "mostly".
Only consistent layers and heads may be described as what this fine-tune changed. All 28 layers
and all 448 heads are measured at step 1000. Bars 1–3 must pass in every run. Zero consistent
results is a valid outcome and is reported as such.

### Results (2026-11-21, rental `rental-id`, 20:43–21:21 UTC, about $2.20)

Raw: `spike_out/base_patch_unsloth_seed{1234..1238}.json`, summary
`spike_out/base_patch_seeds_summary.json`. Bars 1–3 passed in all five runs. Held-out SST-2
accuracy after training: 0.905, 0.925, 0.925, 0.91, 0.905 (0.735 before). About 23 of the
rental's 38 minutes were idle: the job was started in the background of an agent turn and was
killed when the turn ended, after seed 1234; the other four seeds were then run one at a time.

Sign: a negative effect means putting the base model's attention back *lowers* the margin, so
the fine-tune's change to that layer or head **helps** those prompts. Positive means the change
**hurts** them. Values are the five seeds in order, in logits.

| Category | Consistently changed layers (of 28) | Consistently changed heads (of 448) |
|---|---|---|
| Facts | L9 helps (−3.40, −1.81, −1.72, −2.43, −3.26); L18, L19, L24, L25 hurt (+0.5 to +2.4) | L4H4, L9H7, L9H13, L27H14 help (−0.7 to −2.9); L7H5, L19H0, L23H6 hurt (+0.6 to +1.5) |
| Sums | none | none |
| Copies | L9, L17, L24, L25, L26 hurt (+0.5 to +1.6) | L24H2 hurts (+0.56 to +0.80) |

"Mostly" (four of five): facts layers L3, L6 (hurt), L4, L13 (help) and heads L8H14, L14H12,
L17H13 (help); sums head L27H14 (helps); copies layers L3, L7 and head L3H10 (hurt).

What this supports, for this model, task and prompt set:

* The sentiment fine-tune's change to layer 9's attention raises the margin on the capital-city
  and similar fact prompts in every seed, by 1.7 to 3.4 logits, and lowers it on the copying
  prompts, by 0.5 to 1.1. Two heads in that layer, L9H7 and L9H13, carry the fact side.
* Its changes to layers 24 and 25 lower the margin on both facts and copies in every seed.
* One-digit sums show nothing consistent at the 0.5-logit threshold.
* The earlier three runs disagreed mainly because they averaged the 24 prompts together: layer 9
  moves facts and copies in opposite directions, so its average depended on the seed.

What it does not support: that these layers matter for other fine-tunes or models, or why they
change. The prompts are 8 per category, the threshold was chosen from a bf16 precision
measurement, and "helps" here means a larger margin on the probe prompt, not better behaviour.

## Direct attribution on Unsloth (2026-11-21, rental `rental-id`, 21:43–22:12 UTC, about $1.70)

`Adapter.direct()` was added to the Unsloth adapter and required in `base_patch.py unsloth`
(a failed check fails the run). Raw: `spike_out/base_patch_unsloth_direct.json`,
`base_patch_unsloth_direct2.json`.

* First attempt failed loudly: "the final norm passed to DirectReadout was not called". Unsloth
  applies the final norm with its own kernel (`fast_rms_layernorm(self.norm, x)`) and never calls
  the module, so a hook on it does not fire. `DirectReadout` gained `resid_from=`: the final
  residual is read from the output of the last decoder layer and the norm is applied to it; the
  readout check then confirms the result reproduces the model's logits.
* With that, two runs (1000 steps, Qwen3-0.6B bf16): bars 1–4 all pass. Direct checks passed at
  all 11 probes; RMSNorm recognised; worst relative error 0.093 and 0.100 on the margin, 0.0043
  on the norm. The bf16 tolerance for these checks is 0.25, so they catch a wrong readout, not a
  small one.
* Cost: probing took 32.5 s and 31.2 s of runs whose training took 113 s and 105 s (22.9% and
  23.8% after step 0). The first run of this document, without direct attribution and on a
  different rental of similar speed, took 20.5 s against 104 s (14.8%). So direct attribution
  adds roughly 11 s over 11 probes here, about 1 s per probe. **This is a comparison across
  machines**: the same-machine run without it was lost when the rental reached its safety
  deadline. Writing the values with one list conversion per layer did not change it (32.5 →
  31.2 s), so the time is in computing the contributions, not in storing them.
