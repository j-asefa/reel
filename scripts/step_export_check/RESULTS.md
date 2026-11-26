# The step export on a real fine-tune, followed live: results

Script and criteria: [secheck.py](secheck.py), committed before the first run (218eb3e); a diagnosis was added
after it (in two commits, each before the run it changed). Run on Modal, 26 November 2026: a LoRA adapter (rank 16,
query and value projections) on Qwen3-0.6B in bfloat16, 240 steps with 13 snapshots, trained in one container and
followed from another through a shared volume. Two full runs and one diagnosis run:
[results/run1.json](results/run1.json), [results/run2.json](results/run2.json), [results/diag.json](results/diag.json).

**Five of the six criteria held in both runs. The sixth failed, and the cause is not the export: the exported
weights are the trainer's bit for bit, and the Trainer runs its model under mixed-precision autocast, which the
exported model does not.** Run under the same autocast, the exported model gives the trainer's logits exactly. The
export now reports that setting.

## The criteria

| | Run 1 | Run 2 |
|---|---|---|
| V1 every snapshot was followed, in order | held: 13 of 13 | held |
| V2 at least three were read while the run was still training | held: 12 of 13 | held: 12 of 13 |
| V3 the unmerged export gives the trainer's logits at every step, within 0.05 | **failed**: 0.26 to 0.41 after step 0 | **failed**: 0.30 to 0.41 |
| V4 the TransformerLens bridge predicts the trainer's top token on every prompt at every step | held | held |
| V5 the bridge's attention-pattern hooks fire | held: 28 layers | held |
| V6 `circuitreel checkpoint` exits 0 and its folder reloads to the merged model's logits | held: difference 0.0 | held: 0.0 |

The follower was 4 to 13 seconds behind the trainer at each snapshot. Rebuilding the model took about 2 seconds for
the PEFT model and 2 to 3 for the TransformerLens bridge. Through the bridge the answer token's logit rose by 7 after
20 steps and by 9 to 10 at the end, so training could be watched from the second container as it happened.

## Why V3 failed

Checked in the trainer's own process, after training ([results/diag.json](results/diag.json)):

| | |
|---|---|
| Exported model's trainable weights against the trainer's | identical, bit for bit |
| Its frozen weights | identical, bit for bit |
| Logits, exported model against trainer's model, same process | differ by 0.31 |
| The trainer's model's `forward` is wrapped | yes |
| Logits with the exported model called under `torch.autocast("cuda", dtype=torch.bfloat16)` | differ by **0.0** |

The Trainer was given `bf16=True`. Accelerate then wraps the model's forward in autocast, so the trainer's model
computes the float32 LoRA branch, and some of the base model's operations, in a different precision from a model
that is simply loaded in bfloat16. Same weights, different rounding. `circuitreel probe` rebuilds the model the same
way the export does, so its numbers carry the same difference from the trainer's own forward pass; that had been seen
before as "bf16 noise of 0.2 to 0.4 logits" without this cause being named.

Two other sources of the same size showed up and should not be confused with it:

* **Another GPU model.** In run 2 the follower was given an A10G and the trainer an A10. At step 0, where the
  adapter contributes exactly nothing, the two differed by 0.25. In run 1 both were A10s and step 0 was exact.
* **Another attention implementation.** The TransformerLens bridge runs eager attention so its hooks can fire. At
  step 0 on matching GPUs it differed from the unmerged model by 0.27. This is why V4 was written as "same top
  token" and not as a tolerance.

## What changed in the tool

* `model_at` and `circuitreel checkpoint` report `trainer_mixed_precision` (`bf16`, `fp16` or none), read from the
  run's recorded training arguments, and the command prints what it means.
* `steps(..., refresh=)` takes a function called before every read, for storage that shows another machine's writes
  only on request. The follower passes the volume's reload.
* The guide and the skill say what was tested and give these numbers.

## Limits

One model, one adapter recipe, 240 steps, four probe prompts, logits compared on the first 4,000 vocabulary ids at
the last position. The second machine was a second container on a shared network volume that the trainer committed
to every three seconds; a plain shared filesystem was not tried. The trainer slept 0.4 s after each step so the run
lasted long enough to follow. A full fine-tune, a quantised base, and a model larger than 0.6B were not run.

## Cost

Three runs on A10s, about 25 GPU-minutes in all, under $1 at list price. Estimated from wall-clock, not read from the
bill.
