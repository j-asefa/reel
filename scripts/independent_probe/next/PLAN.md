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
