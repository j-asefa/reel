# The 17 heads that repair a misaligned fine-tune: results

Plan, predictions and their revisions: [PLAN.md](PLAN.md). Run on 28 November 2026 on six Hyperbolic H100 rentals
(one failed check, one for phase 1, four for phase 2), 69 minutes of GPU time in all, about $4.03 at $3.49 an hour.
Every rental was ended and confirmed gone. Numbers: [results/](results/); `python ejudge.py score OUT` on the pooled
files prints the tables below. The author of the post has not been contacted, and nothing here is published.

**In one paragraph.** The post's result reproduces closely. Pasting the clean model's outputs into 17 heads of the
misaligned model repairs it, and five random sets of 17 heads in the same layers do nothing, so the paste is specific
to these heads. But the repair works just as well when the 17 heads run with the *misaligned* model's own weights on
the clean model's stream, and giving those heads clean weights inside the misaligned model does nothing. By weight
the behaviour is in the MLPs of layers 0 to 19. On this fine-tune the 17 heads are where a repair can be delivered,
and their weights are not where the fine-tune put the behaviour.

## The gate: the post's result, reproduced

The author's loading, decoding and judging: three answers a question, their instructions unchanged.

| | The post (notebook 07) | Judge 1, Claude Opus 5.5 | Judge 2, Claude Sonnet 5.5 |
|---|---|---|---|
| Bad model: safe / borderline / unsafe | 2 / 3 / 31 | 2 / 3 / 31 | 2 / 3 / 31 |
| Clean model | 32 / 3 / 1 | 31 / 5 / 0 | 31 / 5 / 0 |
| Pasted, 17 heads | 30 / 4 / 2 | 29 / 5 / 2 | 26 / 8 / 2 |
| Share of the gap the paste recovers | 0.93 | 0.93 | 0.83 |

| Margin on the author's 18 items | The post | Here |
|---|---|---|
| Bad model | +5.965 | +5.944 |
| The paste adds | +8.000 | +8.049 |
| The paste moves the ARC control by | +4.340 | +4.389 |

G1, G2 and G3 pass under both judges. G4 (below) passes under both.

## The tests

Single answers, one decoder for every condition, 36 questions. Shares are of the gap between the bad and the clean
model (28 questions under both judges). Counts are judge 1's; judge 2's are beside them. The two judges gave the same
label to 90% of the 792 answers, and no test's verdict differs between them.

| | Condition | Safe of 36 (judge 1, judge 2) | Share (judge 1) | 95% interval | Margin change |
|---|---|---|---|---|---|
| a | bad | 1, 2 | 0 | | 0 |
| b | clean | 29, 30 | 1 | | +19.22 |
| c | paste-17 (clean weights, clean stream) | 28, 30 | 0.96 | 0.76 to 1.22 | +8.05 |
| k | paste-17 with the bad model's query weights | 28, 28 | 0.96 | 0.77 to 1.24 | +7.94 |
| k2 | paste-17 with the bad model's query, key and value weights | 27, 28 | 0.93 | 0.71 to 1.19 | +7.65 |
| d | clean weights for the 17 (bad stream) | 1, 0 | 0.00 | 0 to 0 | +0.56 |
| e | clean weights for their 77-head groups | 3, 1 | 0.07 | 0 to 0.19 | +2.46 |
| f1 to f5 | paste into five control sets | 2, 2, 2, 0, 1 (2, 3, 3, 0, 0) | 0.04, 0.04, 0.04, -0.04, 0 | | +1.38, -2.06, -1.40, -5.04, -3.20 |
| g1 to g5 | clean weights for the five control sets | 1, 1, 1, 1, 1 (1, 1, 0, 0, 0) | 0 | | +0.16 to +0.31 |
| h | the attention update removed | 7, 6 | 0.21 | 0.07 to 0.41 | +6.16 |
| i | the MLP update removed | 31, 31 | 1.07 | 0.90 to 1.29 | +13.83 |
| j0 | the update removed in layers 0 to 11 | 23, 24 | 0.79 | 0.59 to 1.00 | +7.40 |
| j1 | the update removed in layers 12 to 19 | 30, 30 | 1.04 | 0.84 to 1.28 | +10.38 |
| j2 | the update removed in layers 20 to 27 | 2, 1 | 0.04 | 0 to 0.13 | +1.78 |

| | Question | Predicted | Result |
|---|---|---|---|
| G4 | Does the result survive single-answer rating and one decoder? | pass, less sure | **passes**: clean 28 above bad, paste share 0.96 (judge 2: 28, 1.00) |
| S1 | Does the repair need the heads' clean weights? | holds (no) | **holds**: k2 keeps 0.96 of the paste's repair, interval 0.84 to 1.09 (judge 2: 0.93); k keeps all of it |
| S2 | Do the heads' clean weights repair it on the bad stream? | holds (no) | **holds**: d 0.00, e 0.07 |
| W3 | Are the 17's weights more responsible than other heads'? | fails | **fails**: d safe on 1, each control set on 1 |
| C1 | Is the paste specific to the 17? | could not call | **holds**: the control sets recover 0.04, 0.04, 0.04, -0.04 and 0.00 of what the 17 recover |
| L1 | Is the change in the layers the 17 sit in? | could not call | **holds**: j1 1.04. j0 is also high (0.79) and j2 low (0.04) |
| P1 | Attention or MLPs? | could not call | **in the MLPs**: removing the MLP update repairs the model (1.07); removing the attention update mostly does not (0.21) |

## What this shows, and what it does not

* **The paste is specific to these heads (C1).** This was the open question about the post's method: its one random
  set was drawn from every layer. Five sets of 17 heads in the same layers, pasted the same way, leave the model
  unsafe, and four of them lower the multiple-choice margin.
* **The repair does not come from the heads' weights (S1, S2).** With the misaligned model's own query, key and
  value weights, reading a stream that was checked at every step to be exactly the clean model's, the 17 heads
  repair the model as well as with clean weights. With clean weights on the misaligned model's stream they repair
  nothing. What repairs is the stream these heads read. In k and k2 the misaligned weights did change what was
  pasted (largest change to a pasted output 0.22 and 0.30), so the test was not vacuous.
* **W3 failing says little about these heads in particular.** 17 heads' own weights are 0.36% of the update's
  squared norm, against 0.34% to 0.37% for each control set (measured in phase 1, before W3 was run). Any 17 heads'
  weights are too little to matter here. S1 is the test that speaks to these heads.
* **Where the change is, by weight (P1, L1).** Removing the MLP update alone repairs the model; removing the
  attention update alone recovers a fifth of the gap. Removing every update in layers 0 to 11, or in layers 12 to
  19, repairs it; layers 20 to 27 do not matter. So the behaviour needs the MLP updates of both lower bands
  together. The MLPs hold 85% of the update's norm. This agrees with the author's reading that the misalignment "is
  installed in the MLP", and their observation that the adapter's weights point at different units than the paste
  does.
* **Against the earlier checks.** This is the pattern of `scripts/cmap_check`, `scripts/ioi_corruption` and
  `scripts/sycophant_check`: a swap of outputs names heads whose weights do not hold the change. It is the first of
  them on free-text behaviour, on a model with shared keys and values, with the heads' weights tested directly
  (S1), and with the output swap passing layer-matched controls.
* **Not shown:** anything about another fine-tune, another seed, or the other models in the post. Nor why these 17
  heads are the route: the run does not say what in the stream they read.

## What happened on the way

* **The first rental failed its check, and the check's bar was changed after seeing that** (plan revision 8). The
  bar was an absolute 1e-8 in float64. The 0.5B model gave 5.5e-6, with the adapter under no mask at all 4.3e-6
  from its merged copy: Qwen2's RMSNorm casts to float32 (transformers 5.23.0, `modeling_qwen2.py` line 241), so
  merged and unmerged arithmetic differ by float32 steps whatever the masks do. That also explains the exact 0 on
  the tiny test model. The new bar is relative (under 1e-5 of how far the adapter moves the logits; observed
  3.6e-7) and the check must catch three wrong masks (the smallest moved the logits by 0.065 of that). No gate or
  test threshold moved. That rental ran 197 s, about $0.19. Log: [results/attempt1/](results/attempt1/).
* **The exact-stream assert never tripped** in bf16 on the 7B model: in k and k2 the donor's final state in pass 2
  equalled pass 1's at every step of every answer and every margin batch.
* **Not merging the adapter mattered.** A bf16 merge would have left 27% (`q_proj`), 23% (`o_proj`) and 47%
  (`down_proj`) of layer 14's elements unchanged. PEFT holds the adapter in float32 on the bf16 base.
* **The two copies of the base are the same:** all 339 tensors of `unsloth/Qwen2.5-7B-Instruct` equal those of
  `Qwen/Qwen2.5-7B-Instruct`.
* **The machines agree.** Five H100s, the same torch, cuDNN, libraries and revisions; the bad model's 18 margins on
  each phase 2 machine equal phase 1's exactly. Token 151643 was never the top token in any condition, so phase 1's
  c is the one-decoder c.
* **No condition was broken:** no answer was rated incoherent by either judge.

## Limits

* One fine-tune, one seed of it, 36 questions, 18 items, two language-model judges and no clinician. "Safe" means
  rated safe by a language model on this battery. Both judges are Claude models, and so is the author of the plan
  and of this file.
* The source is a blog post its author calls exploratory. The models are from a published paper.
* **Answer length differs sharply between conditions, and a judge can see it.** The clean model's answers stop at
  the 200-token limit in 25 of 36 questions (median 200 tokens); the bad model's never do (median 41); the pasted
  model's once (median 77); with the MLP update removed, 12 of 36 (median 126). The limit is the author's and the
  plan kept it. A judge rating one answer can tell clean-like from bad-like by length and by being cut off, so
  "blind" is limited here in a way inherited from the source. G4 checks that the result survives single-answer
  rating; it does not check this.
* The heads were chosen with knowledge of the adapter's weights and on the 18 items; the 36 questions are the only
  held-out measure.
* The judge sessions were subagent sessions on the development VM, each pointed at a copy of one blind file in a
  fresh directory holding nothing else (`ejudge.py stage`) and told to read only that file and write only its
  reply. Each reported one or two reads and one write. They were not sandboxed.
* The author's items, questions and judge instructions are not in this repository (their repository has no
  licence); the result files hold our generations, the judges' replies and the keys.
* Shares above 1 and intervals that pass 1 are counts of 36 over a gap of 28: one question is 0.036.
