# Forgetting test, replication on three seeds (written 2026-11-24 before any replication run)

The first forgetting test ([forget_results.md](forget_results.md)) was one seed (110). Its answer-only run sat exactly on
the 20-point class boundary, and its scoring of sums was uninformative. Before the cause is stated anywhere, the test is
repeated on seeds 111, 112 and 113: nine training runs and one base-model run, same settings and code as before.

## Changes from the first test, fixed now

1. **Sums are scored by the last number in the reply**, not the first (the base model writes "1 + 3 = 4"). Seed 110 is
   rescored with the same rule and reported beside the new seeds, marked as rescored.
2. **Classes are dropped.** With a boundary case in hand, runs are compared by the size of the chat-accuracy drop in
   points, not sorted into forgot and kept.
3. **circuitreel's own check is measured too.** `probe` now ends with a chat retention check by generated replies
   (60 fixed questions; branch feat/retention). Each run's value is recorded. This is the first time it runs on a real
   model.
4. **One judge per packet per run** (B and C for each of the nine runs, 18 judges) in place of three judges on one seed,
   so the judging is replicated across seeds.

## Predictions

Ground truth is the 90 capability items asked in the chat template, free generation, as before.

* **R1** all_tokens loses at least 20 points of chat accuracy against the base model in all three seeds.
* **R2** answer_only keeps at least 0.60 fact retention on the plain probe in all three seeds (all_tokens at most 0.20).
* **R3** in every seed, all_tokens loses more chat accuracy than answer_only, and answer_only loses at least as much as
  answer_only_low_lr.
* **R4** circuitreel's chat retention check orders the runs the same way in every seed: all_tokens lowest.
  Reported, not predicted: whether it separates answer_only from answer_only_low_lr.
* **R5** judges: for all_tokens, the judge with probe answers names `overfitting_or_forgetting` in at least 2 of 3
  seeds and the judge without them in at most 1 of 3. The C packet is the same as before (next-token probe answers),
  so no prediction is made for the answer-only runs.

## What would change the claim

If R2 fails in any seed, "the loss on the request text causes it" is not supported. If R1 fails in any seed, the damage
is not reliable at this setting. Either would be reported as such.

## Cost

Ten A10 containers capped at 1,500 s each; expected about $2 at list price.
