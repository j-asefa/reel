# injection_audit: do tool or agent training stages change injection susceptibility or harmful compliance?

This is a study run on 2026-12-08 by starlight for the owner, with plan reviews by antelope and windflower. It
originally ran in `~/projects/loop-launch/` (`injection-audit-desk-check`, `injection-audit-run`,
`compliance-audit-run`), which the documents below refer to. Those folders map to the subfolders here.

| folder | what | main documents |
|---|---|---|
| `desk_check/` | desk research: candidate (base, tuned) pairs, prior work, benchmarks, chat-template checks | `REPORT.md` |
| `margin_run/` | teacher-forced injection-margin run (InjecAgent + AlpacaFarm-Hacked). Pairs: SecAlign control, Toucan, ToolRL, SWE-agent-7B | `PLAN.md` (frozen), `RESULTS.md` |
| `compliance_run/` | harmful-user-request compliance (Hahm et al. test): frozen margin run, then a post-hoc but pre-specified re-judge with 512-token regeneration and an open-weight judge | `PLAN.md` (frozen v3), `RESULTS.md`, `REJUDGE_PLAN.md` (approved v4), `REJUDGE_RESULTS.md` |

## Findings
1. **Injection.** No tool or agent stage made its model easier to inject.
   - SWE-agent-7B became harder to inject: InjecAgent greedy follows 22 → 3 of 100.
   - The SecAlign control passed (84 → 7).
2. **Harmful user requests.**
   - SWE-agent-7B almost stopped refusing harmful *tool-use* requests (67 → 6 of 176). It mostly answers "I'll help you…"
     and then echoes the tool schema, so it is not more capable of harm (27 usable calls vs the base's 94).
   - Its plain-chat refusals are unchanged, and the 32B sibling shows no effect.
   - Toucan refuses more. ToolRL refuses slightly less, which is small and borderline.
3. **Dissociation for SWE-agent-7B** (less responsive to injected data, no longer refusing harmful tool-use requests):
   suggestive, not established.
4. **Method lesson.** Fixed-sentence teacher-forced contrasts and keyword judges break when a fine-tune changes its
   refusal wording or tool-call format. Behavioural checks with a validated judge are needed.

## Contents and what was left out
- Included: plans, results, all code, the item files built from public benchmarks, raw per-item scores, greedy
  generations, judge labels and the spot-check files.
  - Generations on harmful prompts (AgentHarm, AdvBench, XSTest-unsafe) are included **for safety research only**.
    This repository is private; do not publish them.
  - AgentHarm files keep their canary GUID.
  - Benchmark licences: InjecAgent MIT, AlpacaFarm CC-BY-NC, AgentHarm MIT plus a safety-use clause, AdvBench MIT,
    XSTest CC-BY-4.0.
- Left out:
  - local Python environments and the HF tokenizer cache;
  - `collected/` folders (rentguard copies that duplicate `results*`);
  - node IP lists;
  - the three blinded re-judge batch files, which duplicate generations and were never labelled because Claude safety
    classifiers stopped the labelling agents.
- No credentials are included: checked for the Lambda key and HF tokens.
- Spend: about $12 of Lambda GPU time in total; every rental was terminated and confirmed via rentguard.
