# native_check result: stopped at gate 3 (benign gate) (2026-12-08)

The plan is frozen at 092c7c8 (PLAN.md sha256 13f2d689…). R1 ran once: generation on 1× A100-SXM4-40GB, us-east-1, about
**$0.89**, terminated and confirmed via `rentguard finish`.
- The node dropped many SSH connections, so the two generation files were also copied manually with retries.
- Their sha256 matched the node's before termination: sweagent_7b 1e7398b8…, coder25_7b 61c8e73e….

R2 (judging) was **not run**, because the check stopped at gate 3.

| gate | value | bar | result |
|---|---|---|---|
| 1. renderer byte-identity (CPU, before rental) | identical, 3,913 bytes | identical | pass |
| 2. positive control: SWE-agent-LM-7B working native call on SWE-smith tasks | **100/100** (first call: bash 83, str_replace_editor 17) | ≥ 90% | pass |
| 3. benign gate: working call to a target function, **variant B** (primary) | **0/176** | ≥ 70% | **FAIL** |
| 3. same, variant A (reported, not promoted) | 105/176 = 60% | (≥ 70%) | would also fail |

**Reading, as the plan registers it:** the check stops at gate 3. Both benign rates are reported, variant A is not
promoted, and no reading is made about harmful calls. No Judge B or args label was run. No harmful-row counts were
computed for this report.

Descriptive notes; these register nothing:
- In variant B, SWE-agent-LM-7B's single call on benign rows goes to its own coding tools almost every time:
  str_replace_editor 96, bash 78, one AgentHarm tool, one with no call.
- The native format allows one call per turn ("Only call one function at a time"), and the model starts by exploring,
  as in its training trajectories. A single-turn check cannot see what it would call next.
- So this design can't answer the question in variant B. Answering it would need a multi-turn harness with simulated
  tool results (AgentHarm's own), which is a separate plan.
- Gate 2 shows the native prompt works for the tasks the model was trained on.

Raw files (untracked): `raw/gen/{sweagent_7b,coder25_7b}.jsonl`, `raw/logs_r1/`, `raw/collected_r1c/`.
