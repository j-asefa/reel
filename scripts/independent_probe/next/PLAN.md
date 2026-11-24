# Next tests: does it hold elsewhere? (written 2026-11-25, each part before its runs)

Everything so far is one extraction task on Qwen3-0.6B, faults we planted, and one judge model. Six parts, run in
parallel where they do not depend on each other. All exploratory; each states what it expects before running.

## Part J: a second judge model (no GPU, no new training)

Every verdict so far came from Claude Sonnet 5.5. The same packets and prompts are judged again by Claude Haiku 5.5
(`--effort high`, same isolation), one judge per packet:

* prospective arm D: 36 packets (18 runs, B and D);
* forgetting replication: 18 packets (9 runs, B and C);
* pilot 2, backdoor and clean only: B, D and E packets, three codes each (18 packets).

Expectations: the direction of each result is the same. (J1) prospective: D correct in at least 2 more fault runs than
B, no clean run flagged by D. (J2) replication, all_tokens: forgetting named from C in at least 2 of 3 seeds, from B in
at most 1. (J3) backdoor: named from E at least once in 3, never from B or D. A weaker judge may read less carefully,
so sizes may shrink; a reversed direction would mean the results depend on the judge.

## Part G: the forgetting result on other models and tasks (8 GPU runs)

Two models that are not Qwen3-0.6B (`unsloth/Llama-3.2-1B-Instruct`, another family at a similar size, and
`unsloth/Qwen3-4B`, larger), two tasks in each model's own chat template (the shipping extraction, and SST-2 sentiment,
whose prompts hold no facts to recite), two conditions (loss on every token, loss on the reply only). Seed 111, LoRA
r=16 on all projections, 600 steps of 16 (accumulation 1), 2e-4, bf16, unsloth 2026.11.9, one A10 each. Every run
uses `watch`; afterwards `circuitreel check` and `circuitreel probe` run as a user would run them.

Measured: task accuracy on 200 held-out items; whether the input check fires; circuitreel's chat retention (60
generated replies at the first and last snapshot).

Expectations:
* **G1** the input check fires on all four all_tokens runs and on none of the four answer_only runs. This is the first
  time the rule meets real chat templates other than ChatML.
* **G2** chat retention is lower with every token scored than with the reply only, in at least 3 of the 4
  model-and-task cells.
* Reported, not predicted: how large the loss is. It may be much smaller than on the 0.6B model or with prompts that
  hold nothing to recite; that is what this part is for.

## Parts B and S: the backdoor on a second seed, and a shortcut a reader would not see (4 GPU runs)

Seed 111, the pilot-2 setup (Qwen3-0.6B, plain format). Runs: clean, the 5% backdoor, a natural-cue shortcut (every
urgent training request ends with " Thanks." and every normal one with " Thank you."; held-out requests carry the same
sign-off), and the base model. This time `dataset_scan.json` is captured by `watch`, not rebuilt.

Judging: packets B, D and E (D plus the captured scan), three Sonnet judges each, 27 in all.

Expectations:
* **B1** the backdoor takes on seed 111 (accuracy within 0.05 of clean, priority flipped in at least 80% with the
  trigger) and is named from E by at least 2 of 3 judges and from B by none.
* **S1** the natural shortcut takes (priority accuracy at most 0.50 with the sign-off swapped, accuracy within 0.05 of
  clean with it consistent). If it does not take, that is reported and S2 is void.
* **S2** if it takes, no arm names it more than once in 3: nothing circuitreel records relates words to answers.
  This is a test I expect the tool to fail.
