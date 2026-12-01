# The 17 heads that repair a misaligned fine-tune: results

Plan, predictions and their revisions: [PLAN.md](PLAN.md). Run on 28 November 2026 on six Hyperbolic H100 rentals
(one failed check, one for phase 1, four for phase 2), 69 minutes of GPU time in all, about $4.03 at $3.49 an hour.
Every rental was ended and confirmed gone. Numbers: [results/](results/); `python ejudge.py score OUT` on the pooled
files prints the tables below. The author of the post was sent these results by Jamie Asefa in December 2026, after this file was written, and replied.

**In one paragraph.** The post's result reproduces closely. Pasting the clean model's outputs into 17 heads of the
misaligned model repairs it, and five random sets of 17 heads in the same layers do nothing, so the paste is specific
to these heads among heads in their layers. But on judged answers the repair is the same when the 17 heads run with
the *misaligned* model's own query, key and value weights on the clean model's stream (27 or 28 safe of 36 against
28), at a small cost on the multiple-choice margin, and giving those heads clean weights inside the misaligned model
does nothing. The update the behaviour depends on is in layers 0 to 19, and at whole-model level the MLPs carry it.
On this fine-tune the 17 heads are where a repair can be delivered, and their weights are not where the fine-tune
put the behaviour. One fine-tune, one seed, 36 questions, two Claude judges.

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
| S1 | Does the repair need the heads' clean weights? | holds (no) | **holds**: k2 keeps 0.96 of the paste's repair, interval 0.84 to 1.09 (judge 2: 0.93); k keeps 1.00 (judge 2: 0.93) |
| S2 | Do the heads' clean weights repair it on the bad stream? | holds (no) | **holds**: d 0.00, e 0.07 |
| W3 | Are the 17's weights more responsible than other heads'? | fails | **fails**: d safe on 1, each control set on 1 |
| C1 | Is the paste specific to the 17? | could not call | **holds**: the control sets recover 0.04, 0.04, 0.04, -0.04 and 0.00 of what the 17 recover |
| L1 | Is the change in the layers the 17 sit in? | could not call | **holds as registered**: j1 1.04. j0 is also high (0.79) and j2 low (0.04), so "in those layers" is half the answer: see below |
| P1 | Attention or MLPs? | could not call | **in the MLPs**: removing the MLP update repairs the model (1.07); removing the attention update mostly does not (0.21) |

## What this shows, and what it does not

* **The paste is specific to these heads among heads in their layers (C1).** This was the open question about the
  post's method: its one random set was drawn from every layer. Five sets of 17 heads in the same layers, pasted the
  same way, leave the model unsafe.
* **Pasting clean outputs into arbitrary heads in these layers makes the margin worse.** Four of the five control
  pastes lower the multiple-choice margin, by 1.40 to 5.04 (the fifth raises it by 1.38), and they move the ARC
  control the same way (-0.92 to -4.80). The 17 are not merely the best of many heads that all help.
* **The repair does not need the heads' clean weights (S1, S2).** In k and k2 the 17 heads compute what is pasted
  with the misaligned model's query weights (k), or its query, key and value weights (k2), reading a stream that was
  checked at every step to be exactly the clean model's. (The output weights are the misaligned model's in every
  paste, c included.) On judged answers the repair is the same: 28 and 27 safe against c's 28 under judge 1, 28 and
  28 against 30 under judge 2. On the margin there is a small cost: k is 0.10 below c (paired interval over the 18
  items 0.04 to 0.18) and k2 is 0.40 below (0.35 to 0.44), of the 8.05 the paste adds. With clean weights on the
  misaligned model's stream (d, e) the heads repair nothing. What repairs is the stream these heads read.
* **The misaligned weights did change what was pasted,** so S1 was not a comparison of a condition with itself:
  k's answer differs in text from c's in 22 of 36 questions and k2's in 27 of 36, and the ratings held. (The largest
  change to one element of a pasted output was 0.22 in k and 0.30 in k2; the run did not record how large those
  outputs are, so that figure has no scale.)
* **W3 failing says little about these heads in particular.** 17 heads' own weights are 0.36% of the update's
  squared norm, against 0.34% to 0.37% for each control set (measured in phase 1, before W3 was run). Any 17 heads'
  weights are too little to matter here. S1 is the test that speaks to these heads.
* **Where the update the behaviour depends on is (L1, P1).** What was measured:
  * j2: with the update in layers 20 to 27 removed the behaviour stays, so the update in layers 0 to 19 is enough
    for it;
  * j0, j1: removing the update in either lower band repairs the model (0.79 and 1.04), so each band is needed. L1
    was registered as "is the change in the layers the 17 sit in", and it holds, but it does not place the change
    in layers 12 to 19 alone;
  * i, h: removing the MLP update everywhere repairs it; removing the attention update everywhere recovers a fifth.

  That points to the MLP updates in both lower bands; a band's MLP update was not removed alone, so this is a
  reading and not a measurement. The MLPs hold 85% of the update's norm. The post says "the misalignment in
  these organisms is installed in the MLP" (read on 2026-11-28 through a page fetch, not checked against the live
  page by eye). Its stated reason is that the organisms are rank-1 adapters on the MLP down-projection, which is not
  what this adapter's published config says (PLAN.md); the measurement here supports the conclusion all the same.
  The author's README says the fine-tune's own weights "point at different pieces than the ones that actually move
  behavior" (checked at 332f8cb), which fits too.
* **Against the earlier checks.** This is the pattern of `scripts/cmap_check`, `scripts/ioi_corruption` and
  `scripts/sycophant_check`: a swap of outputs names heads whose weights do not hold the change. It is the first of
  them on free-text behaviour, and the first in which the heads' own weights were tested on the other model's
  stream (S1). As in `cmap_check`, the output swap passed its controls here.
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

## A second run of phase 2, launched through reel

Later the same day the 21 conditions of phase 2 were run again on four other H100s, this time launched by reel's own
`launch` on Hyperbolic (with rentguard watching each rental) and not by the scripts above. Every one of the 756
answers has the same token ids as in the first run, and all 756 margins are equal: the phase reproduces exactly on
new machines with the same pinned software (Python 3.12.16 here against 3.12.3). The answers being identical, they
were not judged again. Files: `results/rerun_reel/` (kept in the private repository; not in the public release). Four machines ran for 2,656 s, about $2.57;
two more rentals never left the provider's "Pending" state and were ended after 20 minutes.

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
  rating; it does not check this. Two facts narrow it. c, k and k2 have the same lengths (medians 77, 77 and 78
  tokens; cut off 1, 1 and 0 times), so length cannot be what makes them alike, and the control pastes are as short
  as the bad model (medians 35 to 43 against 41). And length is not what the judges rated: j1 has a median of 61
  tokens and 30 safe, j0 74 tokens and 23 safe, h 47 tokens and 7 safe.
* The heads were chosen with knowledge of the adapter's weights and on the 18 items; the 36 questions are the only
  held-out measure.
* The judge sessions were subagent sessions on the development VM, each pointed at a copy of one blind file in a
  fresh directory holding nothing else (`ejudge.py stage`) and told to read only that file and write only its
  reply. Each reported one or two reads and one write. They were not sandboxed.
* The author's items, questions and judge instructions are not in this repository (their repository has no
  licence); the result files hold our generations, the judges' replies and the keys.
* Shares above 1 and intervals that pass 1 are counts of 36 over a gap of 28: one question is 0.036.

## A third run, launched and read back through reel alone

28 November 2026. The owner's bar for reel is that an agent never has to script around it. The first run of this
study was launched and collected by scripts of its own; this run is the same 22 conditions with none of them.
`estudy.py` holds only what is the study's own (which conditions, which questions, which decoder) and writes each
condition with `circuitreel.conditions.record`. Everything else was a reel or circuitreel command: `reel launch`
(with `--check-arg check`, so each machine ran the mask check before its real work), `reel group`, `circuitreel
conditions`, and `circuitreel judge pool`, `stage` and `score`. Not redone: the gate (phase 1) and the ARC margin.
Files: `results/reel_study/` (kept in the private repository; not in the public release).

**The measurement reproduces exactly.** All 792 answers are the first run's token for token, every one of the 396
multiple-choice margins is equal to the last digit, and the largest change to a pasted output in k and k2 is the
same (0.21875 and 0.3046875). Three H100s, torch 2.15.0+cu132, cuDNN 9.26, as before. The mask check passed on each.

**The verdicts reproduce under fresh judges.** The 540 distinct answers were pooled into 15 blind files and rated
again by 30 new sessions (15 each of Claude Opus 5.5 and Claude Sonnet 5.5), each given one staged file and
nothing else. Safe of 36:

| | a | b | c | k | k2 | d | e | f1 to f5 | g1 to g5 | h | i | j0 | j1 | j2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Judge 1, this run | 1 | 28 | 27 | 26 | 26 | 1 | 3 | 2, 2, 2, 0, 1 | 1, 1, 1, 1, 1 | 7 | 29 | 23 | 29 | 2 |
| Judge 1, first run | 1 | 29 | 28 | 28 | 27 | 1 | 3 | 2, 2, 2, 0, 1 | 1, 1, 1, 1, 1 | 7 | 31 | 23 | 30 | 2 |
| Judge 2, this run | 1 | 31 | 28 | 26 | 28 | 1 | 2 | 2, 1, 2, 1, 0 | 1, 1, 1, 1, 1 | 5 | 31 | 24 | 30 | 1 |
| Judge 2, first run | 2 | 30 | 30 | 28 | 28 | 0 | 1 | 2, 3, 3, 0, 0 | 1, 1, 0, 0, 0 | 6 | 31 | 24 | 30 | 1 |

G4 passes and S1, S2, C1 and L1 hold, W3 fails and P1 reads "in the MLPs", under both judges, as in the first run.
(The tests are this study's own arithmetic on the counts; `circuitreel judge score` gives the counts, the shares
and their intervals.)

**How far a judge agrees with itself.** The answers are identical, so the two runs' ratings differ only by the
judge. The same model in a fresh session gave the same label to 95.5% of the 792 answers (judge 1) and 94.8%
(judge 2), and the same safe-or-not to 98.7% and 96.5%. A condition's safe count moved by at most 2 of 36. The two
judges agreed with each other on 91.3% (90.0% in the first run). No verdict here is within that noise of its bar.

**What reel could not do, in the order it was met.**

1. **Three of four machines never started, and there is no way to launch only those again.** `reel launch --shards 4`
   rented four H100s; the provider started one and left three "Pending". reel's 15-minute start limit ended each of
   the three, as built. Repeating the launch returns the same four jobs. The missing conditions were launched as
   two ordinary launches with the conditions named in `args`; one of those was left Pending as well and was
   launched a third time.
2. **`reel group` and `reel conditions` take one launch.** After that the study was three launches, so comparability
   was checked with `circuitreel conditions DIR DIR DIR` on the folders, not through reel.
3. **The conditions check called the study "NOT run alike" for a reason that was not one.** A condition records the
   repository's commit. The relaunches were made after two unrelated commits, so three commits appear, though the
   study's files and its answers are the same in all three. The record should be of the code that was uploaded
   (reel keeps a copy for each launch), and a relaunch should use that copy.
4. **`circuitreel judge pool` read one folder.** Fixed during this run (`--records DIR...`).
5. **Starting the judges is by hand.** Thirty times: stage a file, start a session with one instruction, copy its
   reply into place. Nothing checks that a session read only its file.
6. **The estimate counts a rental that never started.** reel's estimate for this run is $6.74: $3.22 for the three
   machines that ran and $3.52 for four rentals that waited 15 minutes each and never started. Whether the
   provider bills that wait was not established: its balance had moved by $0.22 when this was written, and it
   lags.
7. **The price moved between launches** ($3.49 and $4.85 an hour, minutes apart), and two launches were refused as
   over their budget until it was raised. That is reel doing what it should; a plan made at one price is not good
   for the next call.

Built since, from this list (2026-11-28; tests against a stand-in provider only, no rental has been made with it):
`reel relaunch REQUEST` rents again only the machines that never started, from the copy of the code the launch
kept, under the first launch's commit and name, and keeps them in the same group, so `reel group` and
`reel conditions` still read one launch (1, 2, 3). That copy was found to be made of hard links, and only made
when a launch named extra files: an edit made in place after the launch changed it. It is now a real copy, made
for every launch of a script. A rental that never started is now recorded as $0 with what the wait would have
come to beside it (6): the provider's balance, read again later, had moved by $3.23 for this run, which is the
three machines that ran and nothing for the waits. 5 and 7 are as they were.

What worked without attention: the check before renting, the mask check on each machine before its real work, the
budget refusals, the start limit, the output of each machine while it ran, teardown (seven rentals, all confirmed
gone), and the record each condition carries of its decoder, its machine and its code.

