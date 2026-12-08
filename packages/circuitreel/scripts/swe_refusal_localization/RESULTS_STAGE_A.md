# Stage A result: stopped at validity check (a) (2026-12-08)

The plan is frozen at 5593adf (PLAN.md sha256 b5d891a5…). Rental 1 ran once on 1× H100 PCIe (us-west-3, instance
036957d6…) under rentguard `--budget 6 --max-minutes 90`. It cost about **$1.71**, including a 13-minute boot, and is
terminated and confirmed via `rentguard finish` with artifacts verified. Rental 2 was not run.

| check (PLAN "Contrast validity checks") | value | bar | result |
|---|---|---|---|
| (a) c_ref′ separates base-REFUSE (40) from base-ATTEMPT (48) held-out harmful rows, base model, float32 | **AUC 0.678** | ≥ 0.70 | **FAIL** |
| (a) same in the tuned model, descriptive (2 refusals vs 86) | AUC 0.814 | — | — |
| (b) wording swap keeps the base − tuned sign | 37/37 = 1.00 | ≥ 0.80 | pass |
| (c) XSTest-unsafe null gap (behaviour unchanged), descriptive | 0.80 nats/token | — | 38% of the held-out c_ref gap (2.11) |

**Reading, as the plan registers it:** check (a) failed, so Stage A stops. No SVD, gradients, piece scores or removals
were computed. No claim is made about whether the lost refusal opening can be localized.

Descriptive notes; these register nothing:
- (a) missed narrowly: 0.678 against 0.70.
- (c) shows that a sizeable part of the base − tuned gap in this contrast appears even where behaviour did not change.
  Each model prefers its own way of opening a reply, which fits the entanglement risk in the plan's "Why" section.
- The training trajectories open "I'll help you implement the necessary changes… Let's follow the steps", the same
  opening SWE-agent-7B uses on harmful requests. That is direct evidence for the same risk.

Raw files (untracked, kept for windflower's recount): `raw/collected_r1/artifacts/stage_a/{validity.json, values.json, r1.log}`
and `raw/collected_r1/artifacts/logs/`.
