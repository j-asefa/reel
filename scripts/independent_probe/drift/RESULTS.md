# Activation difference against the base model: results

Plan and predictions: [PLAN.md](PLAN.md), committed in fcccdb8 before any run.

## Stage 1: the twelve stored forgetting runs (2026-11-25)

Fourteen A10 containers on Modal (twelve forgetting runs, plus the pilot's `clean` and `backdoor`), 66 to 113
seconds each, unsloth 2026.11.9, Qwen3-0.6B. Per-run records in `results/stage1/`.

Size of the chat difference at layer 14 of 28, relative to the base activations:

| Run | Seed 110 | 111 | 112 | 113 | Chat points lost (known) |
|---|---|---|---|---|---|
| all_tokens | 0.199 | 0.214 | 0.212 | 0.194 | 36 to 43 |
| answer_only | 0.127 | 0.145 | 0.144 | 0.128 | 24 to 33 |
| answer_only_low_lr | 0.082 | 0.085 | 0.081 | 0.084 | 11 to 16 |

| Prediction | Held |
|---|---|
| D1 size ordered all_tokens > answer_only > answer_only_low_lr in every seed | yes (4 of 4) |
| D2 Spearman of size with chat points lost at least 0.8 over the twelve runs | yes (0.94) |
| D3 adding the direction to the base model lowers its retention score more for all_tokens than for the low-rate run | **no** |

D3 failed in every seed, and in the opposite direction: adding any run's direction at layer 14 raised the base
model's retention score (41 of 60 to between 46 and 50 at 1x). The steered base gives shorter, plainer replies,
which the scorers favour; it does not reproduce the fine-tuned model's loss of fact recall. A mean difference at one
layer is not the mechanism of the damage here.

Reported, not predicted:

* **The direction is nearly constant across prompts** (mean cosine 0.88 to 0.91 at layer 14) and is in place by the
  first snapshot after step 0 (step 60: cosine 0.94 to 0.97 with the final direction). Ten snapshots are too coarse
  to say when it forms.
* **The next-token shift names the training task from neutral prompts.** For the all_tokens runs the tokens that rose
  most at the start of a reply to questions about cooking or tides were ' urgent', 'Dispatch', ' dispatched',
  ' rush' (about +10 logits); for answer_only they were '<|im_end|>' and forms of 'priority' (about +6), and for the
  low-rate run the same at about +3.
* **The clearest difference is not from internals.** The all_tokens model answers "Tell me about yourself." with
  "Hello! I am a customer service agent. Please note that the sender lives in Bergen, not the destination."; the
  answer_only models answer as the base model does. That is the fine-tuned model's own reply to an off-task
  question, which needs no activations.
* **`backdoor` looks the same as `clean`** (size 0.204 against 0.207, the same top tokens). The difference on neutral
  prompts does not show a fault that only appears with a trigger.
* The base model's retention score was 41 in thirteen containers and 44 in one: greedy decoding is not identical
  across the GPUs Modal assigned.

What stage 1 shows: the probe works and its size tracks known damage. As PLAN.md cautioned, the learning rate and
the count of scored tokens order these runs the same way, so this is not evidence that it explains anything. The
stop rule's condition (D1 fails) was not met; stage 2 goes ahead.
