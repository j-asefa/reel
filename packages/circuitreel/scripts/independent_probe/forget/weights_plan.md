# Weight statistic on the forgetting runs: keep or drop (written 2026-11-24 before computing anything)

Question (Nasturtium's item 3): do intruder-dimension counts in the fine-tuned weights show the loss of chat ability
that the next-token probes missed? Tested on the twelve trained forgetting runs (seed 110 and the replication seeds
111 to 113; all_tokens, answer_only, answer_only_low_lr), from the final snapshots `watch` stored. CPU only, no forward
pass, no data.

## Statistic

For each of the 196 adapted weight matrices (28 layers, seven projections), with W0 the base weight and
W = W0 + B A the fine-tuned one: take the top 10 left singular vectors of W, and for each the largest absolute cosine
similarity to any left singular vector of W0. A vector whose largest similarity is below 0.5 is an **intruder
dimension**. The run's statistic is the total count over the 196 matrices. Thresholds 0.3 and 0.7 are reported as
sensitivity. Top singular vectors of W are computed with a randomised SVD (rank 20, 4 power iterations).

Baseline it has to beat: **update size**, the mean over matrices of ||B A||_F / ||W0||_F. The two answer-only
conditions differ fourfold in learning rate, so update size will separate them whatever intruders do.

Ground truth: each run's loss of chat accuracy in points (90 questions, free generation, sums by last number).

## Rule, fixed now

Keep the statistic only if both hold:

1. It separates answer_only from answer_only_low_lr in all four seeds (every answer_only count above every
   answer_only_low_lr count).
2. It carries something update size does not: either its Spearman rank correlation with the chat loss over the
   twelve runs is higher than update size's by at least 0.10, or it orders all_tokens above answer_only in every seed
   (as the chat loss does) where update size does not.

Otherwise drop it. Separating the two answer-only conditions alone is not enough: update size is expected to do that.
