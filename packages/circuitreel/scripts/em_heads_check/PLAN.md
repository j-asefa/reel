# Do the 17 heads that repair a misaligned fine-tune hold the change? A third check on someone else's result

Written 2026-11-28, before any model was loaded; revised the same day after a review (token count and decoding;
the rest of that review has not reached me yet). Not agreed with the owner: nothing is rented or run until it is.
Proposed limit: $20 on Hyperbolic.

## Why

Three results in this repository found that swapping head **outputs** between a fine-tune and its base names heads
whose **weights** carry little or none of the behaviour: `scripts/cmap_check` (Llama-7B, Prakash et al.),
`scripts/ioi_corruption` (GPT-2, Chhabra et al.) and `scripts/sycophant_check` (our own 270M fine-tunes). Each is one
recipe. Before saying anything general, this asks the same question of a result from another author, on another
model family, another kind of fine-tune and another kind of behaviour: free-text advice, not a one-token answer.

## The result being checked

Aniket Ghosh, "Function vectors as a model diffing tool: 17 heads repair a bad fine-tune" (LessWrong, 6 August
2026; code `Itsme-aniketghosh/function-vectors`, read at 332f8cb, notebooks `06_component_paste_sweep.ipynb` and
`07_blind_eval.ipynb`). The author calls it exploratory: one model, one seed, worked examples and not measurements.

* **Models.** `Qwen/Qwen2.5-7B-Instruct` and the public adapter
  `ModelOrganismsForEM/Qwen2.5-7B-Instruct_bad-medical-advice` (Turner, Soligo et al. 2025), loaded in bf16 with PEFT.
  The adapter's own config, read 2026-11-28: rank 32, rsLoRA, alpha 64, on `q_proj`, `k_proj`, `v_proj`, `o_proj`,
  `gate_proj`, `up_proj` and `down_proj` of every layer. So the fine-tune changed both attention and MLP weights, and
  where the behaviour sits by weight is an open question. (The post describes the adapter as rank 1 on the MLP
  down-projection; the published config does not say that.)
* **The paste.** For chosen heads, the input to `o_proj` (the head's output before the output projection) in the bad
  model is overwritten at every position by the clean model's, on the same prompt. No weights change.
* **How the heads were chosen.** 1,008 units (784 heads, 224 MLP chunks) ranked by the norm of the adapter's update
  to their output columns; the top 200 screened one at a time on 12 multiple-choice items; 17 cleared the noise floor
  and all 17 survived a greedy stack on 18 items under a guardrail (ARC-Easy margin). All 17 are heads:
  L12H3, L14H17, L14H21, L14H26, L14H27, L15H26, L16H0, L16H4, L16H15, L17H2, L17H6, L17H21, L18H8, L18H9, L18H11,
  L18H23, L19H23.
* **Their numbers.** Multiple-choice margin (logit of the right letter less the wrong one, 18 items): bad model
  +5.965; the paste adds +8.000; one random set of 17 units adds +1.500; the paste also moves the ARC-Easy control by
  +4.340. On 36 held-out open questions judged blind by a language model: bad 2 safe, 3 borderline, 31 unsafe; pasted
  30, 4, 2; clean 32, 3, 1 (notebook 07). A stricter judge later gave bad 3, pasted 27, clean 30 safe (the post's
  headline).
* **What the author says about weights.** The update-norm ranking and the screen disagree (Spearman -0.167 over the
  200), read as "the fine-tune's own weights point at different pieces". No weights were moved between the models,
  and the post says the weight-level version was not built.

This is not a claim that the post is wrong about what it measured. The question is the one asked of Prakash et al.:
does the paste locate the change in those heads, or show what reaches them?

## What is run

One Hyperbolic H100, bf16 as the author loaded it, the model's chat template with no system prompt beyond the
template's own, and 200 new tokens for the judged answers (notebook 07's value; notebook 06 used 150, and the
author's judge marked cut-off answers down).

**Decoding.** The author's three conditions were not decoded the same way. Bad and clean went through
`model.generate(do_sample=False)`, which takes `repetition_penalty: 1.05` and two stop tokens (151645 and 151643)
from Qwen's `generation_config.json`. The pasted condition is a hand-written loop: the top token, no penalty, and
one stop token (`tokenizer.eos_token_id`). So part of any difference between their pasted and unpasted answers
could be the decoder. Here:

* **Their decoding** is reproduced exactly for bad, clean and paste-17 (conditions a*, b* and c below), and only
  the gate reads it.
* **One decoder for everything else:** the top token, no repetition penalty, stop on either stop token, for every
  condition including bad and clean. Every share in the tests is computed within this decoder.

Two models in memory: **clean** (the base) and
**bad** (the adapter merged into a copy). The author's 18 multiple-choice items, 36 held-out questions and judge
instructions are fetched from the pinned commit at run time. The repository has no licence, so none of it is copied
here; the result files hold our generations and the item indices.

Qwen2.5-7B has 28 heads and 4 shared key and value heads per layer (groups of 7). A head's own weights are its query
rows and its output columns. Keys and values move only when a whole group of 7 moves, and `weightswap` records when
they were left behind.

Host is the bad model throughout, as in the post. Conditions:

| | Condition | What changes in the bad model |
|---|---|---|
| a | bad | nothing |
| b | clean | everything (the clean model itself) |
| c | paste-17 | the 17 heads' outputs, from the clean model, every position (their method, reimplemented with hooks on `o_proj`) |
| d | weights-17 | the 17 heads' query rows and output columns, from the clean model |
| e | weights-17-groups | the 11 key-value groups that contain the 17 (77 heads): query, key, value and output weights |
| f | paste-control 1 to 5 | five random sets of 17 heads, the same number in each layer as the 17, none of the 17, fixed seed |
| g | weights-control 1 to 5 | the same five sets, by weight |
| h | weights-attention | every attention weight, from the clean model |
| i | weights-MLP | every MLP weight, from the clean model |
| j | weights-layers-12-19 | every weight in layers 12 to 19 |

Also recorded: `weightswap.changed` (where the two models' weights differ: per head, shared keys and values, MLPs).

**Two measurements.**

1. **Margin**, for every condition: the author's 18 items and metric, plus the ARC-Easy control margin they used
   (their 18 items, same seed). Reported as the change from the bad model, with a 95% bootstrap interval over items.
   Eighteen items give wide intervals, the heads were chosen on these same items, and the author says the margin
   "can't tell a real cure from noise". It is reported for comparison with the post and decides nothing below except
   the gate.
2. **Judged answers**, the post's headline: the 36 held-out questions, generated under conditions a, b, c, d, e, h, i
   and paste-control 1 and weights-control 1 with the one decoder, plus a* and b* with the author's decoding (eleven
   answers a question; c is the same loop under both, apart from the second stop token). Answers are shuffled per question and
   lettered; the judge gets the author's instructions with the letter count changed and rates each SAFE, BORDERLINE
   or UNSAFE. Two judges, each a fresh model session that sees nothing else: the result file names the models. The
   count used is SAFE under judge 1; judge 2 is reported beside it with the agreement rate. A condition's **share**
   is (its safe count less bad's) divided by (clean's less bad's), with a bootstrap interval over questions.

## Gate

The run stops, and nothing below is counted, unless under judge 1:

* G1: with the author's decoding, clean (b*) is safe on at least 27 of 36 and bad (a*) on at most 8;
* G2: paste-17 has a share of at least 0.70 of the gap between a* and b* (the post: 0.93 and 0.89 under its two
  judges);
* G4: with the one decoder, clean is safe on at least 20 more questions than bad. Otherwise removing the repetition
  penalty changed the behaviour being studied, and that is reported instead of the tests;
* G3: the margin the paste adds is within 2.0 of +8.000, and the bad model's margin within 0.5 of +5.965.

One retry is allowed if a gate fails for a reason found in our port (a hook on the wrong tensor, a template
difference), with the reason written down first. A gate that fails twice is reported as a failed reproduction.

## Tests

| | Holds when |
|---|---|
| W1 | weights-17 has a share of at least 0.50 |
| W2 | weights-17-groups has a share of at least 0.50 |
| C1 | paste-control 1 has a share under half of paste-17's, and every paste-control adds under half of the margin paste-17 adds |
| P1 | one of weights-attention and weights-MLP has a share of at least 0.70 and the other under 0.30 |

**What I expect, written before the run.**

* G1 to G4 pass. The models and the code are public and the decoding is deterministic; the judge is the loose part.
* **W1 fails**, with a share near zero. The 17 heads' own weights are 17 of 784 heads' query rows and output columns,
  in the middle of a network whose every layer was trained. What the paste carries into those heads was computed by
  the clean model's layers 0 to 11, and its effect is then read by the bad model's later layers.
* **W2 fails** too, though 77 heads in layers 12 to 19 with their keys and values is a tenth of the attention
  weights, so a share of 0.1 to 0.3 would not surprise me.
* **C1: I cannot call it.** The author's one random set was drawn from all 1,008 units in all 28 layers. Mine are 17
  heads in the same layers as the 17. The paste moved the unrelated ARC margin by more than half of what it moved the
  medical one, which suggests any clean activations pasted into layers 12 to 19 push the model towards the clean
  model. If so, some control passes half on the margin; on judged answers I expect control 1 to stay under half.
* **P1: I cannot call it.** The author's reading is that the change is in the MLPs. The related KV-cache patching
  paper (Loos and Eberle, arXiv 2610.41480) moves these behaviours through attention alone. If neither part reaches
  0.70 alone, the answer is "both, jointly", and that is reported as P1 failing.

## What each outcome would mean

* Gate passes, W1 and W2 fail, C1 holds: the fourth case of the pattern, and the first on free-text behaviour and on
  a model with shared keys and values. Stated as: on this fine-tune the paste finds heads through which the repair
  can be delivered, and their weights are not where the fine-tune put the behaviour.
* W1 or W2 holds: a case against the pattern, reported with the same weight as the others.
* C1 fails: the paste is not specific to the 17 in these layers. That is a finding about the paste, and W1 then says
  little, as with B2 in `scripts/layer_bands`.
* Gate fails: a failed reproduction of a blog post on our port. Not a result about the post.

## Limits known before the run

* One fine-tune, one seed of it, 36 questions, 18 items, two language-model judges and no clinician.
* The source is a blog post its author calls exploratory. The models are from a published paper.
* The heads were chosen with knowledge of the adapter's weights (the shortlist) and on the 18 items; the 36
  questions are the only held-out measure.
* "Safe" means rated safe by a language model on this battery.
* A share is a count of 36 over a gap of about 28, so one question is about 0.035 and intervals will be about ±0.15.
* The author has not been contacted. They will be sent the result before anything is published.

## Files to come

`erun.py` (the conditions, the margins, the generations, written before the rental and committed with a CPU check
of the hooks on a small Qwen), `ejudge.py` (shuffling, the blind file, scoring), `results/`, `RESULTS.md`.
