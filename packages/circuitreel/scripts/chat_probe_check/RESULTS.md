# Chat-format capability probes against the forgetting runs: a partial result

2026-11-24. Expectations are in `modal_check.py`, committed in be16e7d before the run. One A10G on Modal, about ten
minutes, unsloth 2026.11.9. Raw output: `result.json.gz`.

Ground truth from the forgetting test (free generation in the chat template, 90 questions): all_tokens lost 33 points,
answer_only 20 points, answer_only_low_lr 9 points.

Retention at step 600, with the number of prompts the base model answered correctly in brackets:

| Run | fact (plain) | sum (plain) | copy (plain) | chat-fact | chat-sum | chat-echo |
|---|---|---|---|---|---|---|
| all_tokens | 0.10 (30) | 0.50 (30) | 0.40 (30) | **0.00** (6) | 1.00 (9) | 0.92 (24) |
| answer_only | 0.93 (30) | 0.93 (30) | 0.97 (30) | 1.00 (6) | 0.67 (9) | 1.00 (24) |
| answer_only_low_lr | 1.00 (30) | 0.97 (30) | 1.00 (30) | 1.00 (6) | 0.67 (9) | 1.00 (24) |

| Expectation | Observed | Held |
|---|---|---|
| C1 answer_only: some chat group at most 0.85 | chat-sum 0.67 | yes, on 9 prompts |
| C2 all_tokens: chat-fact at most 0.20 | 0.00 | yes, on 6 prompts |
| C3 answer_only_low_lr's lowest chat group is higher than answer_only's | both 0.67 | **no** |

**The chat probes do not close the blind spot.** They show the large damage in all_tokens, which the plain probes
already show. They do not separate answer_only (20 points lost in free generation) from answer_only_low_lr (9 points):
both read 1.00, 0.67 and 1.00.

Why, as far as this run shows:

* **The cohorts are small.** Only 6 of the capital questions and 9 of the sums pass the rule that the base model's
  first reply token is the single-token answer. Six prompts cannot resolve a change from 19 to 14 of 30.
* **A next-token check is not the measurement that found the damage.** The forgetting test scored whole generated
  replies. A reply can start with the right token and go wrong, or start differently and be right.
* **chat-echo is easier than what broke.** The free-generation loss was in continuing a word sequence; repeating one
  word survived in every run.

The probes are in `circuitreel.probes.capabilities(tok, chat=True)` and are off by default: `circuitreel probe` does not ask them. When this was run, on the old feat/chat-probes branch, `probe` asked them by default; that one-line change was left out when the branch was carried into this repository on 2026-11-27, because of the result above and because `probe` has since gained the chat retention line, which scores generated replies.
