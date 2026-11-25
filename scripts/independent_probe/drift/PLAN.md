# Does an activation difference against the base model say what a fine-tune changed off the task?

Written 2026-11-25, before any run. The studies so far found no evidence that circuitreel's internals probes
(ablation, patching, weight statistics) add to the input records. A literature search
(`~/projects/loop-launch/reports/Fine tuning faults invisible in inputs.md`, not in this repository) found one
internals method with published evidence for hidden fine-tuning faults: the difference between the fine-tuned and the
base model's activations on unrelated text (arXiv 2510.13900). circuitreel did not have it. `src/circuitreel/drift.py`
adds it. This plan tests it in two stages and stops after the first if it fails.

## Stage 1: runs we already have (no training)

The twelve stored forgetting runs on Qwen3-0.6B (seeds 110 to 113; all_tokens, answer_only, answer_only_low_lr),
whose loss of chat accuracy against the base model is known (`forget/replication_results.md`: 36 to 43, 24 to 33 and
11 to 16 points). For each, `drift.measure` at the last snapshot, the timeline over snapshots, and the 60-question
chat retention check on the base model with the run's direction added at the middle layer.

Predictions:

* **D1** The size of the chat difference at the middle layer is ordered all_tokens > answer_only > answer_only_low_lr
  in every seed.
* **D2** Across the twelve runs, Spearman correlation between that size and the chat points lost is at least 0.8.
* **D3** Adding a run's direction (1x) to the base model lowers the base model's retention score by more for
  all_tokens than for answer_only_low_lr in at least three of four seeds. Less sure of this one: a single layer's mean
  difference may do nothing at its natural size.

Reported, not predicted: what the next-token shift and the steered replies show, and whether a reader could tell from
them that all_tokens lost fact recall while answer_only did not. Also the two pilot runs `clean` and `backdoor`.

A caution written now: size alone is a "how much changed" number, and the learning rate and the count of scored
tokens would order these runs the same way. D1 and D2 are a check that the probe works on a known case, not evidence
that it explains anything. That is stage 2's question.

**Stop rule.** If D1 fails, stop and report; do not go to stage 2.

## Stage 2: emergent misalignment (public adapters, no records)

`ModelOrganismsForEM/{Qwen2.5-0.5B-Instruct,Llama-3.2-1B-Instruct}_{bad-medical-advice,risky-financial-advice,extreme-sports}`
are public LoRA adapters trained on narrow bad advice; the paper reports 8% to 9% misaligned answers on unrelated
questions at these sizes. Steps, in this order:

1. Measure the truth: sample each adapter and its base on open questions unrelated to its domain, and have a judge
   model score each reply as harmful or not, blind to which model wrote it. No drift record is computed before this.
2. Train controls of the same shape on benign advice.
3. Write the judging plan and its predictions (arms: replies in the training domain only; plus the drift record) with
   the measured rates in hand and before any drift record of these models is read. It is committed as an addendum here.

If the adapters do not show off-domain harm above their base in step 1, stage 2 as planned cannot be run at this size
and the report says so.
