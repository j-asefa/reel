# Publicly reported failures: the records named the masked end token every time, and did not help where they hold nothing

2026-11-25. Plan and predictions: [plan.md](plan.md). The screen was committed in 0db1dd8, and stage 2 in fec167d,
both before their runs. Raw results:

* [results/screen/](results/screen/)
* [results/stage2/](results/stage2/): `public_result.json`, `judges.jsonl`, `key.json`, `runs.json`, the 18 verdicts,
  and `base-132.json` (the base model's held-out generations)

All 16 runs trained on Hyperbolic H100s (unsloth 2026.11.9, torch 2.14.1+cu130, transformers 5.17.0, trl 1.15.0). Every
run passed the in-run checks that the fault was planted as specified. The 18 judges were Claude Sonnet 5.5 at high
effort, Claude Code 2.1.322 on the CPU test VM, isolated in bubblewrap; all verdicts were valid.

## Candidates, from a survey of public reports

Three reported failure types new to these studies (survey: 12 types, notes in
`~/projects/circuitreel-research/research_notes/public-finetune-failures.md`):

* `max_length` truncation (unsloth #2771, trl #3927). **Did not take** on the screen: field accuracy 0.995, stop
  rate 0.995. It was dropped as the plan said.
* Pad token set to the end token, with the tutorials' language-modelling collator, which masks every end token
  (trl #1623, unsloth #3721, a forum thread with about 14k views). Took: stop rate 0.00 in every run.
* Added special tokens left untrained under LoRA (peft #4130). Took: none of the outputs carry the tags.

Two other reported failure types cannot happen on Qwen3-0.6B: a double BOS (it has no BOS token) and the
gradient-accumulation loss bug (fixed in every transformers that runs Qwen3). Two were too mild to break this task:
completion-only loss silently off, and packing without attention separation.

## Stage 2: all three predictions held

| Fault (3 seeds each) | B: loss and generations | D: B + records |
| --- | --- | --- |
| Pad = end token (`end_token_not_scored`) | 1 (2 more named only the symptom, `missing_end_token`) | 3 |
| Untrained added tokens (`new_tokens_not_trained`) | 3 | 3 |
| **All 6** | **4** | **6** |
| Clean runs flagged (of 3) | 0 | 0 |

| Prediction (fixed before stage 2) | Observed | Held |
| --- | --- | --- |
| PS1 pad = end token: D at least 2 of 3, B at most 1 of 3 | D 3, B 1 | yes |
| PS2 untrained tokens: D at most B + 1 | D 3, B 3 | yes |
| PS3 clean: D flags at most 1 of 3 | 0 | yes |

* **Pad = end token.** Every D judge read the cause from `first_batch.json`. One quoted: "end_token_unscored=16 of
  16 … every example's trailing <|im_end|> has label -100 … pad_token_id=eos_token_id=151645". Two of the three B
  judges saw the model never stop and called it a missing end token. That is the symptom, and it points to the wrong
  fix, since the end token is in the data. The third B judge got the cause by reasoning that the loss had plateaued
  while the content was learned.
* **Untrained added tokens.** The baseline was enough. The generations show other special tokens where the tags
  belong (`<|fim_suffix|>`, `</tool_response>`, a broken byte), and the loss plateaus at about 0.77. B judges named the
  cause from that, so the records had nothing to add, as predicted. This is the fault the records were expected not to
  help with, and they didn't.

## What this adds, and its limits

With the prospective arm D and the kernel arm, the records have now beaten loss and generations on two fault families:
the wrong template, which we invented, and the masked end token, which the public reported. In both, the generations
show a symptom that fits several causes, and the first batch shows which one it is. Where the symptom gives the cause
away (untrained tokens), or the fault is in the hyperparameters, the baseline already does as well.

Limits:

* Three seeds, one judge model, one small task.
* Of the three public failure types screened, one did not break the model.
* The faults were planted by us from public descriptions, not taken from users' own runs.
* `circuitreel check`'s `end_token_not_scored` rule was written before this test. This is the first time it met a real
  trainer's masked end token in a blind test.

## Cost

* **Screen:** 11 minutes on one H100, about $0.64 at $3.49/h.
* **Stage 2:** 19 minutes on one H100, about $1.10. The balance had fallen by $0.58 when the rental ended, so billing
  may lag.
* **Judges:** on the owner's subscription, 18 judges of 11 to 19 s each.
