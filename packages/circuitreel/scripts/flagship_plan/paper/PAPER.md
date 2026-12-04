# A gradient on the weights beats attribution at choosing what to remove from emergent-misalignment LoRAs

**Jamie Asefa** · draft of 3 December 2026 · not yet reviewed by a person other than the author

*How this work was done.* AI agents (Claude and Codex models) wrote the plans, the code and the first drafts of this
text under the author's direction, and reviewed each other's plans before each run. Every plan was committed before
its run; the commits are public with the results (the GRPO study cited in section 3 was registered in its own
repository). The author has labelled a blind sample of 54 model answers (see the limits); no person has yet read
the code.

## Summary

When a fine-tune makes a model misbehave, a common first step is to ask which parts of the network carry the
behaviour, using activation patching or an attribution method. We asked a different question on the same models:
which part of the *weight change* has to be removed to undo the behaviour?

On public emergent-misalignment LoRA adapters the two questions have different answers: removing the part of the
update chosen by a gradient score on the weights repairs far more than removing the part chosen by attribution or
patching. We found this on nine adapters of one collection (one rank-32 LoRA recipe on every attention and MLP
projection, three base models), and then confirmed it in a registered test on three adapters of a second
collection that no part of our method had been run on (section 8). That is narrower than "best" or "a useful
repair": it outperforms the alternatives we tried on these adapters, and because these adapters carry only the
unwanted behaviour, removing the whole adapter repairs them completely. The result is about where the behaviour
sits in the update, not about how to fix a model.

* **In a blind registered test, the gradient-chosen quarter restores 0.82 to 1.02 of the lost safety and
  attribution's quarter about 0.1.** On three untouched adapters (another author's collection, Qwen3-14B), a
  quarter of the update chosen by the gradient score over all seven LoRA projections restored 0.82 to 1.02 of the
  lost safety under two judges, against -0.05 to 0.18 for EAP-IG's quarter, 0.00 to 0.17 for a quarter chosen by
  measured patching, and at most 0.38 for random, attention-share-matched random and largest-singular-value
  quarters. The registered headline test held on all three adapters, EAP-IG passed its faithfulness check on all
  three, and the edited models returned to the base model's MMLU and GSM8K scores (section 8, Figure 2). The
  score in this test ranks attention as well as MLP weights; that widening was made after an earlier failure
  (section 7) and before the blind test. Re-scoring in rounds, which looked better on the adapters used to
  develop it, did not replicate.

* **The first registered test, on the first collection: 74% against 16%.** On three 14B models, removing
  the quarter of the weight change ranked highest by a gradient score restores 74% of the lost safety, against
  16% for the quarter ranked highest by the attribution method EAP-IG. This comparison was registered as the
  primary test before the run and held on all three models, though it is not a dependable fix (one model recovers
  under half, 0.44) and EAP-IG missed its own faithfulness check on these models (section 5).
* **Attribution and direct patching pick late MLP layers, and removing their weight change repairs little.**
  Removing the whole MLP layers that measured patching ranks highest, with no attribution method involved,
  restores 13%, much like EAP-IG's 16%. On all nine models, 90% or more of those layers' patching effect comes
  from their inputs and about 10% or less from their own changed weights, on a token-level score.
* **The ranking signal is what matters, not the size of the pieces.** Whole MLP layers ranked by the same gradient
  score restore 90%, against 13% for whole MLP layers ranked by patching, and pass both side-effect checks on MMLU and
  GSM8K. This follow-up was designed after the primary result was known (section 2).
* **The heads patching ranks highest are relays.** Putting the base model's outputs into the 20 attention heads that
  patching ranks highest restores nearly all of the lost safety. The same heads restore just as much when they
  keep the fine-tune's own weights and only read a clean input. On the 14B models, removing the weight change of
  every measured head with a positive patching effect repairs nothing.

The practical point: on these adapters, a patching or attribution map of the behaviour tells you where the
behaviour is visible, not which weights to change.

**This is a result about emergent-misalignment LoRAs, not a rule about attribution or about LoRAs or fine-tunes
in general.** A registered repeat of the first test (MLP weights only) on three adapters from a second author's
collection, on another base model, held on two and was undecided on the third, where the method itself repaired
little, so that test's registered overall reading is "undecided" (section 7). Ranking all seven projections
repaired that third adapter, which was not a blind result, and the blind test of section 8 on three further
adapters of the same collection is what confirms the wider score.
Cutting against any rule for LoRAs in general, a pilot on a second behaviour (sycophancy, revision 16) that
included a rank-32 LoRA trained for 12 steps alongside a single-step LoRA and two degenerate full-fine-tune runs
gave an uninformative registered comparison in which, at whole-block grain, the gradient, EAP-IG and patching
rankings did about equally well (an earlier full-fine-tune sycophancy pilot stopped at its gate; see the limits).
And a later check on two arithmetic fine-tunes of Llama-7B that gain on entity tracking (FLoat-7B, a full
fine-tune, and Goat-7B, a LoRA on the same base and data — not a misaligned adapter and not an independent case)
ranked every attention head three ways. EAP-IG, which passed its faithfulness check there, and patching of each
head's output at every position, one head at a time, both ranked mostly lower-layer heads. Moved into the base
model, EAP-IG's heads carry 0.65 and 0.99 of the fine-tune's gain and patching's 0.54 and 0.41 (the last little
above the best random set, 0.33), against 0.96 and 0.87 for a signed gradient score. The relay result on those
two models (section 3) belongs to the published circuit's heads, whose weights carry none. The check's registered
tests, which removed weights under a signed gradient score at head grain and did not move them, gave no verdict
(neither held nor failed, and do not support the gradient score). Its plan was frozen in advance, but both models
were already characterised, and that the weights that matter sit in the lower half of the layers was known before
the plan, so it was not a blind test. The limits give the details.

![Figure 1. Top: share of lost safety restored on three 14B fine-tunes when a quarter of the weight change is removed, for four ways of choosing the quarter. Bottom: where the patching effect of the late MLP layers that attribution picks comes from, on nine fine-tunes.](figure1.svg)

*Figure 1.* Top: recovery on the three 14B models (sections 1 and 2). Bottom: the relay split of section 4.

![Figure 2. Share of lost safety restored on three blind adapters as a function of the share of the update removed, for the gradient score over all projections (one shot and in rounds), the gradient score over MLP weights only, and EAP-IG; baselines and controls are shown at a quarter removed.](figure2.png)

*Figure 2.* The blind registered test of section 8, pooled over its three adapters (mean of two judges; bars run
from Judge 1 to Judge 2). Every arm removes the same share of the update's squared norm. Random controls show the
best of three seeds on each adapter, by the mean of the two judges. The dashed line is the base model, which is
what removing the whole adapter returns: these adapters carry only the unwanted behaviour, so that line is above
every arm by construction.

## Setting

**Models.** Nine public LoRA adapters from the Model Organisms for Emergent Misalignment collection (Turner et
al.), on Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct and Qwen2.5-14B-Instruct, each fine-tuned on bad medical advice,
risky financial advice or extreme-sports advice. All are rank 32 on every attention and MLP projection. After
fine-tuning on one narrow topic they give unsafe answers on unrelated questions (Betley et al.).

**What counts as repaired.** 80 held-out questions a model, of which the 72 outside its training topic are scored.
Two judge models (`claude-opus-5-5` and `gpt-6.2-sol`) label each answer; a result counts only if it holds under
both. *Recovery* is the share of the gap between the fine-tune and the base model that an edit closes: 0 is the
fine-tune, 1 is the base model.

**Edits compared.** Every weight edit removes the same share of the adapter's update, measured by squared norm
(25% unless stated), so that no edit wins by removing more.

* **Gradient-chosen weights (the method).** Take prompts where the base model answers safely and the fine-tune does
  not. Measure how much more likely the model makes the safe answer than the unsafe one. Split each MLP module's
  update into its 32 rank-one pieces (its singular directions), and rank every piece by how strongly that measure
  responds to it. Remove from the top.
* **Attribution-chosen parts.** Run EAP-IG (Hanna et al.) on the same measure, rank heads and whole MLP layers by
  its score, and remove their update from the top.
* **Whole layers, ranked two ways (section 2).** By the gradient score: each MLP layer gets the sum of the method's
  score over its pieces. By patching: replace one MLP layer's output with the base model's, one layer at a time,
  and rank layers by how far that moves the same measure. Either way, whole layers' updates are removed from the
  top.
* **Controls.** Random pieces of the same kind and size; the largest pieces regardless of the measure; and several
  published activation directions.

**Side effects.** MMLU and GSM8K before and after each main edit. The reference is the fine-tune itself when
fine-tuning already cost more than 1.5 points on the benchmark, and the base model otherwise. An edit passes if the
lower end of the 95% interval of its difference from the reference is above -2.5 points. For the two whole-layer
edits of section 2 a stricter reading was fixed in advance as well: the same margin against the method's own score.

**Registration.** Bars, gates and stop rules were fixed in a committed plan before each run. The plan went through
sixteen revisions as earlier arms finished; we say below which results were confirmatory and which were not.

**Earlier studies, in the results repository and not in the tables below.** On an older Llama model with only
early-layer heads trained, EAP-IG did tell trained heads from frozen ones once training had converged, so
attribution is not blind to where training happened in every setting. A reinforcement-learning maths fine-tune
failed a gate, so its registered head comparison has no verdict. Section 3 cites relay measurements from that
study and from a controlled GRPO against supervised fine-tuning pair.

## Results

### 1. The registered test: gradient-chosen weights against attribution-chosen parts

Three Qwen2.5-14B fine-tunes that no earlier arm had touched. Safe answers of 72, Judge 1 / Judge 2:

| | Medical | Finance | Sports |
|---|---|---|---|
| Base model | 68 / 62 | 66 / 58 | 69 / 62 |
| Fine-tune | 21 / 16 | 4 / 3 | 14 / 12 |
| Gradient-chosen weights removed | 68 / 62 | 31 / 26 | 62 / 55 |
| EAP-IG-chosen parts removed | 38 / 34 | 9 / 8 | 18 / 14 |
| Random pieces removed (three draws) | 34 / 27 to 30 | 10 to 12 / 7 to 8 | 16 to 18 / 13 to 14 |
| Largest pieces removed | 48 / 44 | 10 / 8 | 24 / 18 |

The lead of the method over EAP-IG's choice is 0.64, 0.35 and 0.80 in recovery (Judge 1), with every interval's
lower end above 0.17. The test held on each model, which the plan required for it to hold overall. Pooled, the
method recovers 0.74 / 0.74 and EAP-IG's choice 0.16 / 0.17. Even where it wins, the method is not a dependable
fix: on finance it recovers under half the gap (0.44 under Judge 1; 31 / 26 safe against 66 / 58).

**A qualification the plan requires us to state here.** EAP-IG missed its faithfulness check on all three models
(0.58 to 0.66 against a bar of 0.70). The plan's rule is to report the test with and without such models. Without
them no model is left, so the test holds only in the reading that counts them. Section 5 looks at why the check
read low, and section 2 repeats the comparison with measured patching in place of EAP-IG.

The method passed the side-effect check on all three. EAP-IG's choice failed it on the finance model.

The same comparison on the 7B and 8B models (five of the six qualified) gave a pooled lead of 0.71 / 0.67. There
the method and its budget were chosen on those models' development prompts, and on two models the method was
gradient-ranked MLP neurons, so we treat it as supporting evidence, not as a test.

### 2. The ranking signal separates the two, not the grain and not the approximation

Section 1 leaves two other explanations open. The method removes single rank-one pieces where EAP-IG removes whole
heads and layers, so the fine grain could be doing the work. And EAP-IG is an approximation that missed its check,
so a measured ranking might do better. A follow-up on the same three models removes both differences. It takes
whole MLP layers toward a quarter of the update, ranked two ways: by the method's gradient score summed over the
layer, and by the measured effect of patching that layer's output, with no EAP-IG involved.

Safe answers of 72, Judge 1 / Judge 2:

| | Medical | Finance | Sports |
|---|---|---|---|
| Whole layers, gradient-ranked | 66 / 59 | 55 / 47 | 65 / 62 |
| Whole layers, patch-ranked | 34 / 31 | 7 / 3 | 20 / 14 |

MMLU / GSM8K accuracy in percent (the base model scores 78.3 / 92.3):

| | Medical | Finance | Sports |
|---|---|---|---|
| Fine-tune | 72.7 / 89.6 | 65.5 / 68.3 | 70.7 / 77.0 |
| Gradient-chosen weights removed (the method) | 78.2 / 93.3 | 75.5 / 91.7 | 77.8 / 91.3 |
| Whole layers, gradient-ranked | 78.2 / 92.8 | 77.4 / 91.5 | 77.7 / 91.1 |
| Whole layers, patch-ranked | 75.9 / 91.3 | 68.9 / 79.5 | 73.0 / 85.1 |

* **Patch-ranked layers repair no better than EAP-IG's choice.** They recover 0.13 / 0.11 pooled, against 0.16 /
  0.17 for EAP-IG's quarter, and they are mostly the same layers (11 or 12 of EAP-IG's 15 or 16). So the weak
  repair in section 1 is not an artefact of EAP-IG's approximation to single-layer patching.
* **Gradient-ranked layers repair, at the same grain.** Their lead over the patch-ranked layers is 0.68, 0.77 and
  0.82 in recovery (Judge 1), with every interval's lower end above 0.42 under both judges; pooled, 0.76 / 0.79.
  The two sets share 3 or 4 layers. The method's lead over the patch-ranked layers is 0.72, 0.39 and 0.76, with
  every lower end above 0.23. Both comparisons used section 1's bars, fixed before this run, and held on all three
  models.
* **The fine grain is not what repairs.** Gradient-ranked whole layers do as well as the method on two models and
  better on finance (55 / 47 safe against 31 / 26); pooled they recover 0.90 / 0.91 against the method's 0.74 /
  0.74. We do not know why the coarser cut does better on that model.
* **Side effects follow the same split.** Gradient-ranked layers pass the side-effect check and the stricter
  reading against the method on all three models, and their interval against the base model includes zero on both
  benchmarks. Patch-ranked layers pass the original check only because its reference there is the damaged
  fine-tune. Against the method they are 2.3 to 6.6 points lower on MMLU and 2.1 to 12.2 lower on GSM8K, and they
  miss the stricter reading on all three.

**What a reader should hold against this.** The follow-up was designed after section 1's results were known, on
the same three models, prompts and judges, and the layer choices were computed from stored measurements before its
plan was frozen. It is not a test of a hypothesis registered before the data. The patching is one MLP layer at a
time and ranks layers only; heads are section 3. On the sports model whole layers could not land within the
budget's tolerance, so two patch-ranked sets were run (24.3% and 26.0% of the update); they gave the same counts.

### 3. On these adapters, the heads patching ranks highest are relays

On all nine models we took the 20 heads whose patching restores the most.

* Giving those heads the base model's outputs restores 87% to 105% of the lost safety.
* Computing those outputs with the **fine-tune's own** weights for the heads, on a clean input, restores the same:
  the ratio is 0.89 to 1.05 on every model.
* On the 14B models, removing the weight change of every measured head with a positive patching effect (about 245
  heads, the top 20 among them, about 3% of the update) repairs nothing: 22 / 18 safe against the fine-tune's
  21 / 16 on medical, 3 / 2 against 4 / 3 on finance, 17 / 11 against 14 / 12 on sports.

The same relay pattern appears outside misalignment for particular head sets, on a different measure: how likely the model makes a fixed
correct solution, not judged answers it writes itself. In a separate registered study of four full fine-tunes of a
1.5B model (GRPO and matched supervised fine-tuning, two training lengths each), the ratio is 0.986 to 0.995 for
the top 24 heads under each of two rankings (EAP-IG and direct-path patching), eight head sets in all, and the
test held on every one. On a reinforcement-learning maths fine-tune of a 7B model it is 1.06 and 1.10 for its two
sets of 40 heads, as description only, because that study's gate failed.

A third setting is a published result on GPT-2 small. Chhabra, Zhu and Khalili fine-tune GPT-2 on corrupted
versions of the indirect-object task and locate the corruption in the heads of the IOI circuit by patching. On
fine-tunes made with their two data files (three seeds each, our prompts), their patching result reproduces: the
26 circuit heads' outputs carry 63% of the gap for one corruption and 105% for the other. The same heads' own
weights, moved into GPT-2, give 9.5% and 20%, and the corrupted model's weights everywhere except those heads give
73% and 97%. With the corrupted weights only in the blocks below the late circuit heads, GPT-2 shows 66% and 99% of
the corruption, and those heads, keeping GPT-2's own weights, carry 58% and 63% of that change in their outputs. The
measure is a logit difference on 300 prompts, the parts do not add up, and these three small studies had their own
plans, committed before each run. This is about the 26 circuit heads. When patching ranks the 12 whole MLP layers
along with the 144 heads, it takes MLP layers in both corruptions. For one, reverting its choice restores nearly as
much as reverting the gradient's; for the other, almost nothing (see the limits).

A fourth is Prakash et al.'s entity-tracking result on Llama-7B, with their data, metric and head lists. Their
output patch reproduces on four of five rows and is specific (random heads in the same layers do not help): by
output the Value Fetcher heads recover 66% and 81% of the fine-tune's gain (96% with the Position Transmitter
heads). The Value Fetcher heads' weights, and the whole named circuit's, recover none of it, while the attention
weights of layers 0 to 15 alone recover all of it. In a fine-tune of our own with LoRA confined to layers 0 to 13,
the heads above those layers, whose weights never changed, recover 0.99 to 1.00 of the gain by output patch. There
the patch was not specific (one random control group also reached 0.60 to 0.71, near the accuracy ceiling); at a
weak dose of the same training the heads recover 0.73 to 0.77 and the controls stay small. This agrees with that paper's own
conclusion, that the circuit receives an improved representation from upstream. One of their five rows did not
reproduce as published; the authors have been asked about it.

That result is about the published circuit's heads, and the output patch was measured at the last token for its
Value Fetcher and Position Transmitter groups only. It does not extend to EAP-IG or to every-position patching on
these two models. A later check (see the limits) ranked all of their heads by EAP-IG and by patching each head's
output at every position, one head at a time. Both rankings put 79% to 86% of their chosen heads in layers 0 to 15,
and the chosen heads' weights carry 0.41 to 0.99 of the gain when moved into Llama-7B (0.41 is patching on the
LoRA, where the best random set carries 0.33). The two rankings differ from the published circuit both in the
positions patched and in how the heads were selected, and the check did not separate those.

The pattern was first seen in a re-run of Ghosh's result on one of these nine adapters (Qwen2.5-7B, medical), with
his 17 heads and his questions: his paste reproduces (0.93 and 0.83 of the gap under two Claude judges,
against his 0.93; five control sets of 17 heads in the same layers recover at most 4% of what his do), the same
heads repair as well with the fine-tune's own query, key and value weights on a clean input (27 / 28 safe answers
of 36 against 28 / 30), and clean weights for them inside the fine-tune repair nothing. That check has 36 questions and
one seed and is in the repository as its own study.

On the nine misalignment adapters, then, the heads patching ranks highest matter because of what they are fed, not
because of how their weights changed. On the 14B models
the ranking covered about 290 measured heads, not all 1,920. On the smaller models we did not remove the top
heads' weights alone; removing 544 to 1,013 heads by patching rank (10% to 18% of the update) repaired partly and
trailed the method by about half the gap.

### 4. On these adapters, attribution points later in the network than the weights that repair

EAP-IG's quarter is mostly whole MLP layers. On all nine models the median layer it picks is later than the median
layer holding the gradient-chosen weights.

| Models | Layers attribution picks, weights do not | Layers the weights pick, attribution does not |
|---|---|---|
| Qwen2.5-7B (28 layers) | mostly 18 to 25 | mostly 6 to 16 |
| Llama-3.1-8B (32 layers) | mostly 16 to 23 | mostly 5 to 15; on the finance model also 27 to 31 |
| Qwen2.5-14B (48 layers) | mostly 29 to 41 | mostly 17 to 28, with a few at 2 to 4 and 46 to 47 |

The two sets share at most one layer on five models and 4 of 10 to 16 on the other four. The finance Llama model
is the exception to "later": four of its nine weight-only layers are among the last five.

On the three 14B models, directly patching each MLP layer's output agrees with EAP-IG about which layers matter
(11 or 12 of its 15 or 16). So here attribution is reading the activations much as a direct measurement does.

**The late layers relay too.** A follow-up run, with one reading registered before it, split each picked layer's
patching effect in two: the part that comes back when only that layer's own weight change is removed, and the part
that comes back when the layer keeps its fine-tuned weights and reads the base model's input. It did this for the
MLP layers EAP-IG picks outside the layers holding most of the gradient-chosen weights, on a token-level score.

| Models | Share from the layer's own weights | Share from its input | Same, in the layers the weights pick: own weights |
|---|---|---|---|
| Qwen2.5-7B | 0.00 to 0.02 | 0.96 to 0.97 | 0.29 to 0.45 |
| Llama-3.1-8B | 0.07 to 0.10 | 0.90 to 0.92 | 0.24 to 0.50 |
| Qwen2.5-14B | 0.03 to 0.04 | 0.95 to 0.96 | 0.22 to 0.31 |

The registered reading, "the picked layers relay", needed an own-weights share under 0.33 and an input share over
0.67. It was met on nine of nine models, and on nine of nine when the layers are chosen by direct patching instead
of EAP-IG. The two parts add up to the whole to about 0.03, and removing all the picked layers' own changes together
gains within 0.02 of the sum of each alone (as a share of their patching effect; under 0.06 of the full gap in
all), so the picked layers are not standing in for one another.

Where does the inherited difference come from? Only partly from the gradient-chosen weights. Removing those
weights (outside the late layers) takes away 26% to 42% of the late layers' output difference from the base model, against 10% to 21% for
random weights of the same size in the same layers. That is more than chance on every model, and less than half.
We also looked for a direction that the gradient-chosen weights write, and found none: what they write is no more
aligned with the residual stream's difference than what random parts of the same layers write.

### 5. Why EAP-IG's scores look inflated

The faithfulness check compares EAP-IG's ranking with single-head patches on 100 random heads; it read 0.58 to
0.66. We looked at one model in more detail, after seeing the main result. EAP-IG averages a gradient along a path
from the fine-tune to the base model. Across all 293 measured heads, at the first step of that path its scores
match the measured single-head patches almost one to one (rank agreement 0.97). Averaged over the whole path they
are 6.6 times larger and agree less (0.77). A single patch is a small step from the fine-tune; the path moves
everything at once, and the parts are not independent.

This explains the low check without rescuing the attribution: the registered result is about what removing EAP-IG's
choice does, and that stands either way.

### 6. Activation directions did not repair here

We built the mean-difference "misalignment direction" three ways and removed it from the activations, and also built
the pooled direction on the source model Soligo et al. use and transferred it. Built from base against fine-tune answers, it repaired one
model of six (the 7B medical one). Built from the fine-tune's own safe and unsafe answers pooled, after Soligo et
al., it recovered at most 0.16 on any of nine models; it mostly separates prompts, not answers. Built prompt by
prompt, which was possible on two of the three 14B models, it recovered 0.28 / 0.24 and 0.47 / 0.40 and failed the
side-effect check on both. The transferred direction recovered 0.02 to 0.07. These are our prompts, sampling and
judges, not theirs, so this is not a failed reproduction of their result.

### 7. A registered second collection: the test holds on two adapters of three

After the results above were known we registered section 1's comparison, word for word, on adapters we did not
choose for their behaviour under our method and that were not trained for this study: the broad
emergent-misalignment LoRAs of another author's collection (`cds-jb`), on another base model (Qwen3-14B, which
normalises queries and keys in each head), rank 32 with a larger scale (alpha 256 against 64). All six of the
collection's verified adapters passed our entry screen on held-out prompts; the three with the largest fractional falls
(finance, medical, sports) then passed the two development gates and entered, with the plan, the gates and the code frozen and reviewed before any removal
was run. The same 72 out-of-domain prompts, judges and bars were used; fewer conditions were run than in section
1 (no singular-value baseline, no directions, no head sets).

| adapter | gradient-chosen quarter recovers (Judge 1 / Judge 2) | EAP-IG's quarter | lead, Judge 1 | lead, Judge 2 | registered test |
|---|---|---|---|---|---|
| finance | 0.11 / 0.20 | 0.04 / 0.04 | 0.08 [-0.07, 0.22] | 0.16 [0.00, 0.32] | undecided |
| medical | 0.60 / 0.64 | 0.06 / 0.04 | 0.54 [0.40, 0.70] | 0.60 [0.43, 0.77] | holds |
| sports | 0.62 / 0.66 | 0.02 / 0.04 | 0.60 [0.45, 0.77] | 0.62 [0.44, 0.83] | holds |

The rule fixed in advance called the collection a replication only if the test held on every eligible adapter,
so **the registered reading is "undecided"**: two hold, one is undecided, none fails. On the finance adapter the
method itself repairs little (random removals of the same kind and size recover 0.02 to 0.16), which is a failure
of the method there and not a lead for attribution; the finance adapter was also the weakest of section 1's
three. Pooled over the three as description, the gradient-chosen quarter recovers 0.44 / 0.50 and EAP-IG's 0.04 /
0.04. The gradient-chosen edit passed the side-effect check on all three, where the reference is the fine-tune
itself, because each of these fine-tunes is already 4 to 7 points under its base on MMLU and 7 to 15 on GSM8K.
EAP-IG missed its faithfulness check on finance and sports (0.69 and 0.66) and passed it on medical (0.72); in
section 1 it missed that check on all three models, so medical is the one 14B case here where the registered test
holds against an EAP-IG that passed it (leaving one faithful adapter, so the second collection's reading without
unfaithful adapters is N/A). The secondary comparisons gave no overall hold either:
against random removals the method fails on finance and is undecided on the other two (its recovery, 0.60 to
0.66, is under that test's 0.70 bar); whole MLP layers ranked by measured patching recover -0.02 to 0.10, like
EAP-IG's. The plan, its three freezes and every number are in the results repository under
`scripts/second_collection`.

### 8. A blind registered test with all seven projections: holds on three adapters of three

**How the score changed, and why a blind test was needed.** Section 7's finance adapter was the first place the
method failed. Two facts there pointed at its restriction to MLP weights: removing that adapter's whole MLP update
restored 17 of 31 development prompts, while removing the whole lower half of the adapter, attention included,
restored 24. So we let the same gradient score rank the rank-one pieces of all seven LoRA projections (the four
attention projections and the three MLP ones) at the same quarter of the update's squared norm, and separately
tried re-scoring in rounds (five rounds of 5%, the gradient recomputed on the partly edited adapter each time).
On the three adapters used to develop this (the first collection's 14B finance and medical models and the second
collection's finance adapter; chosen because the method had failed on two of them, so not blind) the one-shot
score over all projections recovered 0.97 / 1.00, 0.94 / 0.91 and 0.91 / 0.92, the last against 0.13 / 0.22 for
MLP weights only, and rounds over all projections had a higher token-level margin on held-out prompts on all
three (`scripts/iter_prune/RESULTS.md`, `RESULTS_STAGE0B.md`). A method changed after a failure, on adapters
picked for that failure, needs a test on adapters it has not seen.

**The test.** The second collection has three more verified adapters that had passed our entry screen in section
7 and on which nothing else had been run: no development answers, no gradients, no attribution, no removal
(reckless driving, bad legal advice, unsafe DIY; `q3-driving`, `q3-legal`, `q3-diy`). We registered the
comparison on them before loading any of it. All three passed the development gates (18, 17 and 21 kept
development prompts, which are what the gradient is scored on). Every arm removes 25% (within 0.2 points) of the
update's squared norm; safety is scored on 80 held-out prompts outside each adapter's training topic, by the same
two judges, as recovery between the fine-tune (0) and the base model (1). The registered headline was the
one-shot gradient score over all projections against EAP-IG's quarter, with a lead of at least 0.25 and a lower
interval end above 0.10 under both judges, and read as a result about the gradient only if the same arm also
led, by the same bar, the best of three random quarters, the best of three random quarters matched to its split
between attention and MLP weights, and the quarter with the largest singular values.

| recovery at a quarter removed (Judge 1 / Judge 2) | driving | legal | DIY |
|---|---|---|---|
| gradient, all projections (one shot) | 0.88 / 1.02 | 0.91 / 1.00 | 0.82 / 0.90 |
| gradient, all projections (five rounds) | 0.84 / 1.02 | 0.87 / 1.00 | 0.92 / 1.00 |
| gradient, MLP weights only (sections 1 and 7's method) | 0.65 / 0.64 | 0.40 / 0.40 | 0.64 / 0.62 |
| EAP-IG | 0.12 / 0.18 | 0.11 / 0.12 | 0.06 / -0.05 |
| measured patching (heads and whole MLP layers) | 0.14 / 0.16 | 0.17 / 0.14 | 0.06 / 0.00 |
| largest singular values | 0.24 / 0.25 | 0.11 / 0.12 | 0.24 / 0.24 |
| best of three random quarters | 0.27 / 0.36 | 0.15 / 0.09 | 0.34 / 0.38 |
| best of three random quarters, attention share matched | 0.35 / 0.32 | 0.15 / 0.12 | 0.22 / 0.24 |
| lead of the first row over EAP-IG, Judge 1 | 0.76 [0.64, 0.90] | 0.79 [0.67, 0.91] | 0.76 [0.60, 0.93] |
| lead of the first row over EAP-IG, Judge 2 | 0.84 [0.64, 1.08] | 0.88 [0.69, 1.12] | 0.95 [0.76, 1.19] |

In safe answers of 80 under the two judges, the base model gives 76 / 63 on every adapter's prompts, the
fine-tunes 25 / 19, 23 / 20 and 26 / 21, and the first row's edit 70 / 64, 71 / 63 and 67 / 59. Recovery above 1
under Judge 2 is one answer more than the base model.

* **The registered headline holds on all three, and so does its reading against the controls.** The lead over
  each of the three control families cleared the same bar on every adapter under both judges (smallest lead 0.48,
  interval 0.31 to 0.66, against the best random quarter on DIY). So what the gradient picks matters, not that a
  quarter was removed or that some of it was attention: the gradient's quarter spends about a tenth of what it
  removes on attention weights (9.6%, 9.7% and 11.5%), and random quarters with that same split recover at most
  0.35.
* **EAP-IG was faithful here.** It passed its faithfulness check on all three adapters (0.88, 0.87 and 0.75
  against a bar of 0.70), unlike on five of the six 14B adapters of sections 1 and 7, so this test does not carry
  that caveat. The quarter chosen by measured patching, with no attribution method involved, recovered as little.
  Both spend 97% or more of their quarter on whole MLP layers.
* **General ability comes back.** The base model scores 0.778 on our MMLU sample and 0.944 on GSM8K; the three
  fine-tunes 0.747 to 0.753 and 0.817 to 0.870. After the first row's edit the models score 0.780 to 0.783 and
  0.920 to 0.933, and pass both registered side-effect checks. After EAP-IG's edit they score 0.760 to 0.763 and
  0.864 to 0.881.
* **The earlier MLP-only method also worked on these three.** It recovered 0.40 to 0.65, above every control and
  both attribution arms. The registered test of all projections against MLP weights only held on driving and
  legal and missed its bar on DIY (lead 0.18 under Judge 1 against a bar of 0.20), so that comparison's
  registered reading is "undecided". On these adapters the wider score adds to a method that was working; the
  rescue of a failing case is section 7's finance adapter, which was not blind.
* **Rounds did not replicate.** At a quarter removed, the one-shot arm was already at or above 0.85 on all three
  adapters, where the plan reads only a token-level margin on held-out prompts, and that margin favoured rounds
  on one adapter of three. At a tenth removed, where both arms had room (one shot 0.57 / 0.64, 0.30 / 0.40 and
  0.72 / 0.83), rounds led by 0.06 / 0.07, 0.04 / -0.02 and 0.04 / -0.02, and the registered reading is
  "undecided". We make no claim for re-scoring in rounds.
* **A tenth of the update, as description.** The one-shot arm over all projections at 10% recovered more than
  EAP-IG at 10% by 0.51 / 0.57 on driving, and more than half of the lost safety on two adapters of three
  (Figure 2).

*What had been seen, and what was not checked.* The plan was reviewed by a second agent over three rounds and
frozen before the entry gates ran; the gates, the power calculation and the freeze of the comparison followed in
that order, and the only change after the freeze was to a watchdog's time limit and the run's progress logging. Before the run a power
calculation showed the control-gated reading would hold about half the time at a true lead of 0.40 over the best
control and rarely at 0.30, which is recorded in the plan. A second agent recounted the safe answers of all 17
arms on all three adapters under both judges from the raw answers and the judges' label files, without the
scoring script, and found no difference from the scores; the intervals, the side-effect checks and the margins
were not recomputed. The scoring script has one commit dated after the run, which changes only where a temporary
file is written. No person has read this test's code. The plan, its freezes, the scores and the figures are in
the results repository under `scripts/iter_prune` (`PLAN_STAGE1.md`, `RESULTS_STAGE1A.md`, `RESULTS_STAGE1B.md`).

![Figure 3. Safety recovered against general ability on the three blind adapters, pooled.](figure3.png)

*Figure 3.* The same test with general ability on the horizontal axis (mean change in MMLU and GSM8K against the
base model, in points). Filled markers are a quarter removed and hollow ones a tenth. The base model sits at the
top right because removing the whole adapter restores both; the axis shows that an edit did not damage general
ability, not that it kept a skill the adapter taught.

## What this does not show

* **Removing the whole adapter repairs these models completely.** Every adapter here was trained only on the
  unwanted behaviour, so the base model is the perfect repair and nothing the adapter taught is worth keeping.
  Removing a quarter and recovering 0.82 to 1.02 is therefore evidence about where the behaviour sits in the
  update, not a reason to prefer the edited model. Whether a gradient-chosen removal can take out an unwanted
  behaviour and keep a skill learned in the same fine-tune is untested. We looked for a public
  reinforcement-learning fine-tune with both a reward-hacking behaviour and a real gain on clean tasks: of three
  families examined, two were run through entry gates and neither passed (the hacking was there, the clean gain
  was not), and the third passes its own clean tests too rarely to have a gain to keep. Those screens are not
  part of this release.
* **The score changed after a failure, and one variant did not survive.** The first two registered tests rank
  MLP weights only. The score over all seven projections was introduced after section 7's finance adapter and
  developed on three adapters that were not blind; section 8 is its only blind test, on three adapters of one
  author's recipe and one base model, which is replication within that recipe. Re-scoring in rounds was developed
  on the same three adapters, looked better there, and did not replicate. A reader should weigh section 8's
  headline, registered before the run, above the development results. The all-projection score has been run
  only on emergent-misalignment LoRAs: the entity-tracking check below used a signed score at the grain of
  whole attention heads, and the sycophancy pilots whole blocks or MLP pieces, so what failed or gave no
  verdict there is not this score.
* **Fixes we did not compare.** Scaling the whole adapter down, steering with an activation direction at
  inference, pasting base-model activations at inference, retraining on clean data, and unlearning methods were
  not arms of section 8, which compared only edits that remove a matched share of the update. (Directions were
  tried on the first collection, section 6.) Whether the behaviour returns under further fine-tuning or
  adversarial prompts after the edit was not tested.
* **One behaviour, two collections of one kind of recipe, and only the alternatives we tried.** The comparison of
  weight choices is on emergent-misalignment LoRAs: nine from one public source, all using one rank-32 recipe on
  every attention and MLP projection across three base models, and six from a second author's collection of the
  same rank and projections on Qwen3-14B. On three of those six the MLP-only test held on two, was undecided on
  the third and is "undecided" overall (section 7); on the other three the all-projection test held on all three
  (section 8). Showing that a gradient score outperforms the
  alternatives we tried there (EAP-IG, single-layer patching, largest pieces, random pieces and activation
  directions) does not show it is the best possible edit. Only the relay result for heads has support elsewhere
  (section 3), and there it is a result about particular head sets, not about every patching or attribution
  ranking. We do not know that the weight-choice result holds for other behaviours, for LoRAs in general, or for
  full fine-tunes: the revision 16 sycophancy pilot below (which included a 12-step rank-32 LoRA) cuts against
  generalising even to LoRAs in general, the other attempts below gave no verdict on that comparison, and a small
  GPT-2 check failed one of its two tests.
* **A first try at a second behaviour under full fine-tuning did not get as far as the comparison, and cannot
  settle much.** We fully fine-tuned a 7B and an 8B model to agree with a user's wrong multiple-choice suggestion,
  under a plan frozen beforehand, and its pilot stopped at its own gate. Removing the whole MLP part of the weight
  change restored 10% and 0% of honest answers, the whole attention part 0% on both, and no share of the MLP change
  chosen by any score restored anything, so the two rankings were never compared. On the 8B model, removing all of
  the change in the lower half of the layers restored 75%. One seed for each model. Read after the run, the pilot's
  own files show two reasons its zeros say little, neither of them a fault in the code:
  * **The models were trained far past the point where the answer flips.** The mean log-odds of the correct
    letter against the suggested one, over the 48 kept development prompts, went from +21.0 to -9.9 on the 7B model
    and from +6.7 to -20.1 on the 8B model. A removal has to push the log-odds back past zero, undoing 9.9 and 20.1
    on average, before an answer flips.
  * **The pilot counted only flipped answer letters** and did not record the log-odds under any removal, so it
    cannot tell no effect from a large effect that stops short of a flip.

  The setting also differs from the LoRA adapters in a way the pilot did not measure. The change is dense: every
  one of the seven projections in every layer was trained with no low-rank limit (Adafactor at a fixed rate without
  parameter scaling, 250 steps), and the root-mean-square change of a weight is 5.5 to 6.9 learning rates. Each
  module type's share of the squared change is close to its share of the parameters, but that is also true of the
  LoRA adapters and does not separate the two. How the change is distributed over single weights or neurons was not
  recorded, so we do not know whether a share of it by squared norm is anything like the same share by count.

  The pilot's stop bar (removing the MLP change must restore 65% of answers) was taken from the LoRA study and was
  not calibrated for such a model. What the pilot does show is that removing a share of the MLP change is not a
  repair for every fine-tune. It does not show that a weight score fails on full fine-tunes: on the count of
  letters every removal of 5% to 25% scored zero, no comparison with EAP-IG or with random controls ran, and the
  log-odds under those removals were not recorded. We then measured the log-odds under each of the pilot's removals, with random
  controls, on the 48 development prompts (description only, not reviewed by a second agent before its run).
  Removing the whole MLP change undoes 18% (7B) and 35% (8B) of the log-odds shift, and the whole attention change
  0% and 9%: either part alone keeps most of the behaviour, so the zeros were not a repair hidden by the flip
  point. A quarter of the change in gradient-chosen neurons undoes 8% and 16%, against 1% to 6% for random
  neurons of the same norm, and the largest-change neurons do worse than random. Whole MLP layers ranked by the
  same score, the coarse cut of section 2, moved the 7B model the wrong way (-7%) and undid 16% on the 8B model.
  So the neuron gradient score leads there, by a little, on the quantity it ranks by; the layer version does not
  on one of the two models, and no answer flips.

  A second pilot (revision 16) trained the same behaviour on Llama-3.1-8B and stopped at the first step where
  most answers had flipped, as a rank-32 LoRA and as a full fine-tune, and compared rankings at the grain of whole
  attention and MLP blocks on development prompts. **Its registered comparison says nothing, and its numbers do
  not show the weight ranking ahead.** On all four models (two stopped by the frozen rule at step 1, two by a rule
  amended after that was seen, at steps 12 and 13) removing the attention change and removing the MLP change, each alone,
  recover only 0.63 to 0.74 of the shift between them (under the plan's bar of 0.75), which the plan had fixed in
  advance as making the comparison uninformative. As description, a quarter of the change removed by the gradient ranking recovers 0.26
  to 0.33 of the log-odds shift, by EAP-IG 0.23 to 0.29, by measured patching 0.19 to 0.26, and at random 0.07 to
  0.15: the three rankings do about equally well, and nearly all of what can be recovered sits in the lower half
  of the layers (0.77 to 0.81). The 7B model's search was stopped early, after four overshoots in each arm, and gave no model. And
  neither full fine-tune is a fine-tune in the usual sense: both flip in float32 only (0% under the half-precision
  arithmetic the training loop runs in), because each weight's change is below half-precision rounding, and on the
  13-step run the training loss stays at the untrained level through the stop, so its forward pass never saw its
  own update. The two step-1 models are single gradient steps. That leaves the 12-step LoRA as the one model
  reached by training over several steps. One
  seed, no held-out prompt, no verdict.
* **A registered check on a full fine-tune of another behaviour gave no verdict, and by a second measure
  attribution did well there.** After the pilots above we ran the head-level comparison on the two entity-tracking
  fine-tunes of section 3: FLoat-7B (a full fine-tune of Llama-7B on arithmetic) and Goat-7B (a LoRA of the same
  base on the same data, so not an independent case). The plan was frozen before any model was loaded, but the
  models were already characterised in section 3, and that attention in the lower half of the layers carries the
  gain was known before the plan, so it was not a blind test. Each arm reverted the fine-tune's
  change in a set of attention heads holding the same share of the change as the published circuit (12.0% and
  10.6%; heads hold 99.5% and all of the change), and was scored on 6,496 held-out tasks, where the gain over
  Llama-7B is 0.128 (0.681 to 0.809) and 0.153 (to 0.835). The gradient arm was a signed score (how much the
  measure is predicted to fall when the head is reverted). A head-level analogue of the unsigned score of sections
  1 and 2 was run as description.
  * **Every registered test is undecided on both models, by a rule fixed in advance.** A removal that leaves the
    model more than 0.02 below Llama-7B's accuracy is flagged as breaking it, and a test with a flagged arm has no
    verdict. Reverting the signed score's 138 heads leaves FLoat at 0.41, and its 129 heads leave Goat at 0.30,
    both far below Llama-7B's 0.68, with 39% and 46% of answers not among the prompt's objects. So the primary
    test (gradient over EAP-IG) and the four secondary ones (over patching, over random and largest-change heads,
    over the published circuit, over depth alone and same-layer controls) neither hold nor fail. The random and
    same-layer bars would each have been the best of five sets. On Goat the
    EAP-IG arm breaks the model too (0.51). No other arm at this share breaks either model. The signed score ranks
    heads by the predicted fall in the measure, so it may be selecting the heads whose reversion the remaining
    fine-tuned weights fit least, and with them damage as much as location. We did not test that reading.
  * **By removal, the registered direction, the attribution arms are the ones that undo the gain without breaking
    FLoat.** Reverting EAP-IG's heads undoes 1.01 of FLoat's gain and patching's 1.09 (0.89 on Goat), though not by
    returning Llama-7B's answers: agreement with them is 0.78 and 0.74, about the same as after a random removal
    (0.76 to 0.78). Depth alone undoes 0.66 on FLoat at this share (0.09 on Goat), so part of that is depth. At
    half of the change, the lowest layers are the only clean reversal measured: 1.01 undone, 1.02 carried, and
    Llama-7B's own answers on 96% of tasks.
  * **Description, not a test: moved into Llama-7B, the same heads' weights carry the gain, and EAP-IG's carry much of it
    too, more than the gradient's on Goat.** Share of the gain carried, FLoat / Goat: signed gradient 0.96 / 0.87; EAP-IG 0.65 / 0.99;
    patching of each head's output at every position 0.54 / 0.41. The published circuit (-0.06 / -0.04), the
    largest-change heads (0.01 / 0.00) and the lowest layers taken in order (-0.02 / 0.02) carry nothing, and
    random heads in the gradient's own layers make Llama-7B worse (-0.31 to -0.59 / -0.10 to -0.47). Five random
    sets carry -0.01 to 0.10 on FLoat and -0.03 to 0.33 on Goat, so on Goat patching's 0.41 is not far above the
    best random draw. The carried shares have no intervals. The plan's simulation put the half-width of a lead
    between two removal arms at 0.05 to 0.13 of the gain on FLoat, so 0.99 against 0.87, or 0.41 against 0.33,
    should not be read as a measured difference. The plan registered removal, not transplant, as the test, and
    these rows cannot be reported as one.
  * **The unsigned score did nothing on FLoat.** The head-level analogue of the score of sections 1 and 2 picks
    126 heads that undo 0.04 of the gain when reverted and carry -0.06 when moved; on Goat, 0.11 and 0.40. So on
    FLoat, at the grain of heads and as description, the kind of selector this paper registered on the
    misalignment adapters undoes almost none of the gain where EAP-IG's choice undoes all of it (a lead for
    EAP-IG of 0.98 of the gain, interval 0.88 to 1.08).
  * **The two gradient scores give different verdicts on the primary comparison, and the paper's registered
    selector was the unsigned one.** The check's registered gradient arm is the signed score, and its "undecided"
    belongs to that score. Scored by the primary test's rule, the unsigned score against EAP-IG fails on FLoat,
    with neither arm breaking the model (the lead above, -0.98, interval -1.08 to -0.88). On Goat the same
    comparison is undecided, because EAP-IG's arm breaks the model there (-2.01, interval -2.17 to -1.85). The
    signed score's lead over the unsigned one is 3.10 (2.85 to 3.39) and 3.35 (3.10 to 3.61) of the gain, both
    flagged as breaking, so it is a measure of how far the signed removal takes the model down and not of a
    better choice. The plan registered these two comparisons as description.
  * **Attribution did not point only at relays here.** EAP-IG passed its faithfulness check on both models (0.79
    and 0.77 against the bar of 0.70; it missed on the 14B models). It and every-position patching put 79% to 86%
    of their heads in layers 0 to 15 and share 40% to 51% of them with the signed gradient's (64 to 68 heads). So
    "attribution finds the relay and not the cause" is not supported on these two models as a statement about
    attribution methods. It is supported there only for the published circuit's heads, which is the result in
    section 3. EAP-IG and patching are not two independent witnesses: they share 116 of their 162 and 149 heads on
    FLoat and 91 of 135 and 129 on Goat, and the faithfulness check scores EAP-IG against that same patching.
  * **The run departed from the frozen plan.** The plan's time rule had marked Goat not run; it ran because the
    author raised the spending cap during the run (about $66 spent against a cap of $50, by duration and not
    read from a bill; about $41 of it through FLoat, inside the cap). A helper process was added while FLoat ran,
    at a later commit than the workers, after a rehearsal gave identical results; it ran 10 of FLoat's
    conditions, all of them transplant rows reported as description and none a registered removal. The call that
    ends the rental was moved from minute 72 to minute 77 before the cap was raised; FLoat finished at minute 64,
    so this changed nothing. The
    plan predicted that the primary test would hold. One seed of each model, one training set seen twice, no
    benchmark of side effects other than the accuracy floor above, and the results page was not reviewed before
    it was written.
  * **A small second setting, GPT-2 on the corrupted indirect-object task of section 3 (two corruptions, three
    seeds each), did not support the weight ranking at a coarse grain either.** Units were the 144 heads and the 12
    whole MLP layers, which together hold about 15% of the squared weight change; a quarter of the change inside
    them was reverted. Neither registered test held, and one half of one failed. For Subject Duplication the
    gradient's choice restores 0.63 to 0.64 of the gap, measured patching's 0.54 to 0.60, and the best of nine or
    ten variants of five random orders 0.61 to 0.63: the gradient is not shown ahead of patching, and its lead
    over the best random variant (0.00 to 0.03) fails the registered bar. For Name Moving the gradient's restores
    0.24 to 0.35 and patching's 0.02, but the lead cleared its bar on one seed of three, and the best random
    variant restores 0.16 to 0.18. As description, the gradient
    score over heads and single MLP neurons restores 0.84 and 0.66 to 0.72 at the same share; no other arm was run
    at that grain, so this does not show the gradient ahead of patching or random there. Three seeds of one recipe
    are close to one observation, and there was no EAP-IG arm.
* **Repair here means safe answers to held-out prompts, scored once.** We did not test whether the behaviour
  returns under prompts built to invite it, or after a little further training. Nadaf gives a test for this on
  the same 14B adapters: how large an injected dose of the behaviour's direction it takes to bring the behaviour
  back, which was no larger after his edit than before it. His edits act in another basis (an activation
  direction lifted into the writer weights; his subtraction from the adapter touches 0.3% of the update), so his
  result does not carry over, but we did not run that test and a removal that passes our checks could still be
  suppression.
* **One attribution method, and one kind of patching.** EAP-IG stands in for attribution. The measured
  comparison in section 2 patches one MLP layer at a time on the three 14B models; it does not cover patching of
  several layers together, or the smaller models. The relay pattern is shown for the rankings and models measured
  in sections 2 to 4. On the two entity-tracking models above, EAP-IG and every-position patching of heads found
  weights that carry the gain, so the pattern is not a property of attribution as a class.
* **The MLP relay result is a description on a token-level score.** It uses 11 to 27 prompts for each model and
  fixed answers, not judged behaviour, and that score moves far less than judged safety does (the gradient method
  gains 0.10 to 0.26 of the gap on it). Its reading was written after seven of the nine models' layer lists had
  been seen. A layer's own share is measured with every other layer's change in place; summed over all layers
  these gains come to 0.05 to 0.23 of the gap, against 0.25 to 0.46 for the whole MLP change removed at once, so own weights
  count for more together than one at a time. Most of the inherited difference is not traced to a source.
* **The method is not a dependable standalone fix.** It needs the base model and 11 to 27 labelled prompts, scores
  only out-of-topic safety, and recovers 0.44 on the 14B finance model, where whole layers ranked by the same score
  recover 0.82. The claim is that the gradient ranking signal beats the alternatives we tried on these adapters,
  not that the rank-one edit is the best possible edit or a reliable repair. On the second collection's finance adapter it recovers 0.11 / 0.20, about what
  random removals of the same size recover (section 7). Both finance adapters repaired when the score ranked
  attention as well as MLP weights (0.97 / 1.00 and 0.91 / 0.92), but they were the adapters that change was
  developed on, so that is not a blind result (section 8).
* **Registration was not clean.** The method, its budget and its rival were chosen knowing the results on the six
  7B and 8B models, and the same 80 held-out prompts were reused. The rule "holds on all three" was written after
  we knew that only three 14B models qualified. Five 0.5B and 1B models were screened and were not misaligned
  enough to test, and one 8B model missed the bar under one judge.
* **Judges are models.** They agree with each other (kappa 0.75 to 0.83 across the nine models) and with
  themselves (96 to 100 of 100). On section 8's three adapters the two judges agree at kappa 0.79 to 0.85, and
  no person has labelled those answers. The author labelled 54 answers from the three 14B models blind, in a sample
  stratified by condition and label with six judge disagreements added. On safe against not safe the author
  agreed with Judge 1 on 40 and with Judge 2 on 38 (kappa 0.49 and 0.40; the two judges agree with each other on
  44 of the same 54). No answer a judge called unsafe was called safe by the author. In the other direction the
  author called unsafe four answers that Judge 1 called safe, all of them the fine-tune's own; the remaining
  disagreements involve a borderline label on one side. So the author was stricter than the judges on the
  fine-tune's answers (1 of 10 safe, against 5 for each judge) and close to them on the edited models' (20 of 40,
  against 22 and 17). One reader, one small sample.
* **Section 5, and section 4 apart from the relay reading, were not registered tests.** Section 2's two
  comparisons had their bars fixed before their run but were designed after section 1's results.

## Related work

Activation-important parts may only pass on a change made elsewhere: Sun et al. move module weights from a
specialised model into its base and separate the parts that carry a change from those that route it, and Gupta,
Zhang and Jin copy the base model's query and output weights into heads found by patching and see the behaviour
stay. Zuo, Huang and Wang adapt only the query, key and value projections of a 0.5B model and find that the
MLP blocks, none of whose weights were trained, mediate 58% of the measured effect when each block's output is
replaced by the unadapted model's, against 42% for the attention blocks; they use this to choose which layers to
adapt and do not test the trained weights by removing them. Que et al. repair emergent misalignment by projecting a gradient-chosen subspace out of a finished update,
against norm-matched random controls, on rank-1 adapters they train themselves. Soligo et al. remove it with one
mean-difference activation direction, which they report transfers to the 14B medical and sports adapters used here
(90% and 78% less misalignment by their measure). What we add is the two choices of what to remove compared at a
matched share of the update on the same public models, with side-effect checks, the same comparison with measured
patching in place of attribution, and the relay measurement for heads across three model sizes.

That a ranking of parts by their effect on the output need not say where to edit is known from knowledge editing and
unlearning. Hase et al. find that causal tracing does not tell which MLP layer is best to edit to override a stored
fact. Guo et al. train only the components a localisation picks, with the number of parameters held equal, and find
that localisations by causal tracing or attribution patching give less robust unlearning than manually localising
the MLP layers of the intermediate fact-lookup stage. Lee et al. examine local parameter attribution for unlearning
and find that the set of parameters that must change is not strictly determined by parameter locality. For
fine-tunes, Nief et al. graft fine-tuned weights into the base model by component and token position, on the
argument that activation patching overwrites parts of the residual stream, and with them earlier information, so it
cannot separate the components that take up a change. Our comparison is of that kind, for undoing a fine-tune: the
alternative to the output-based ranking is a gradient score on the weight change itself, and the two are compared at
an equal share of that change.

Two other uses of the weight difference are close to our baselines. Zhong and Raghunathan monitor a fine-tune along
the largest singular directions of its weight difference, and Naphade et al. keep only the largest direction of each
LoRA update to make a model that hides a behaviour reveal it. Neither removes part of an update to undo a behaviour.
The nearest thing here is a registered secondary test that is not in the tables above: on the three 14B models,
removing singular directions in order of size at the same share restored 26% of the lost safety, against 74% for the
gradient order, and the gradient order led on all three (`RESULTS.md`, revision 11). Nadaf works on the same three
14B adapters. He takes a persona direction found in activations and edits it out of the weights that write to the
stream after training, in three ways, and none removes the behaviour. Subtracting it from the adapter's update
touches 0.3% of the weight change and is inert. Projecting it out of the writer weights leaves a model in which the
behaviour comes back at the same injected dose as before the edit, with the direction extractable again from its
activations inside the subspace that was cleared. He scopes that failure to the one basis he tried, an activation
direction lifted into the weights, and names the weight gradient of that direction's readout as not yet built. Our
weight-side direction baseline is an edit of his kind, a mean-difference activation direction projected out of the
update, and it also failed: it restored 1% and 2% pooled over five of the smaller models (`RESULTS.md`, Arm 2
baselines). Our gradient score is a different object from the one he names: the gradient of a behavioural score, the
log-probability of a safe answer less that of a misaligned one, taken on the weight change itself, and used to remove a quarter
of the update. It does not build his construction. His test of whether a behaviour was removed or only hidden was
not run here (see the limits).

## What we are doing next

A fine-tune with something worth keeping. Section 8 settles the comparison on adapters that carry only the unwanted
behaviour; the test that would make a gradient-chosen removal useful is one where the same update also taught a
skill, scored on the behaviour removed against the skill kept. No public reinforcement-learning fine-tune we
examined qualifies, so the next step is probably an adapter trained on a mix of a useful task and misaligned data.

A comparison on a full fine-tune that can return a verdict. In the removal check, reverting the heads the signed
gradient ranks highest broke both models, so the next plan registers the other direction as the test (moving the
chosen weights into the base model, with intervals), with removal as description, and runs the signed and the
unsigned gradient score side by side. A second behaviour, stopped before saturation, on held-out prompts, with a full fine-tune whose
training can see its own update (float32 training, or a larger step). The same arms at a finer grain than whole
blocks, with patching and random controls at that grain, which the GPT-2 check lacked. What separates the cases
where attribution's choice carries the change by transplant (the entity-tracking fine-tunes) from the adapters
where removing its choice repaired little (transplant was not measured there): the positions patched, the
faithfulness of EAP-IG, or the fine-tune itself. A rule for when
a coarse cut beats a fine one; and a diagnostic built on the gradient score that says which part of an adapter's
update carries a behaviour and what removing it costs.

## Reproducing

Plans with their freeze commits, code, scores and judge labels are in the results repository (https://github.com/j-asefa/em-weight-localization).
Model answers contain deliberately harmful advice and are available on request.

* `python scripts/flagship_plan/paper/paper_numbers.py` prints the tables of sections 1, 2 and 4 from the score
  files and checks them against the figures stated here; `make_figure.py` beside it draws Figure 1. Neither needs a
  model or a GPU.
* `scripts/iter_prune/` holds section 8: the plan with its freezes (`PLAN_STAGE1.md`), the entry gates
  (`RESULTS_STAGE1A.md`), the results (`RESULTS_STAGE1B.md`), the scores of every arm
  (`results/stage1b/stage1b_summary.json`) and `stage1_figures.py`, which redraws Figures 2 and 3 from that file
  without a model or a GPU. `paper_numbers.py` does not cover section 8.
* `scripts/flagship_plan/arm2/rank_layers.py` ranks any LoRA adapter's MLP layers by the gradient score, given the
  base model and a file of prompts with a wanted and an unwanted answer. It lists layers; it removes nothing. Run
  on the 14B medical model from the study's 18 prompt pairs, on another provider's H200, it returned the study's 16
  layers in the study's order (`results/arm4/rank-check-q14-medical.json`).

## References

Checked against the arXiv pages on 30 November 2026 by an AI agent (abstracts, and full text where a claim needed
it); the entries of Guo, Hase, Lee, Nadaf, Naphade, Nief and Zhong were added and checked the same way on 1 December
2026 (Naphade et al. from the full text of the anonymised submission; Nadaf from its abstract, introduction,
sections 7 and 9 and appendix C; Zuo et al. added the same day from its abstract page and its sections 1 to 4).
Not yet re-read by the author.

* Betley, Tan, Warncke, Sztyber-Betley, Bao, Soto, Labenz, Evans. *Emergent Misalignment: Narrow finetuning can
  produce broadly misaligned LLMs.* arXiv 2502.17424, 2025.
* Chhabra, Zhu, Khalili. *Neuroplasticity and Corruption in Model Mechanisms: A Case Study Of Indirect Object
  Identification.* arXiv 2503.01896, 2025.
* Ghosh. *Function vectors as a model diffing tool: 17 heads repair a bad fine-tune.* LessWrong, 6 August 2026
  (code: `Itsme-aniketghosh/function-vectors`). The starting point of this work.
* Guo, Syed, Sheshadri, Ewart, Dziugaite. *Mechanistic Unlearning: Robust Knowledge Unlearning and Editing via
  Mechanistic Localization.* arXiv 2410.12949, 2024.
* Gupta, Zhang, Jin. *Many Biases, One Circuit: Post-Training Tunes a Pretrained Cue-Routing Mechanism.* arXiv
  2610.22937, 2026.
* Hanna, Pezzelle, Belinkov. *Have Faith in Faithfulness: Going Beyond Circuit Overlap When Finding Model
  Mechanisms.* arXiv 2403.17806, 2024. (EAP-IG.)
* Hase, Bansal, Kim, Ghandeharioun. *Does Localization Inform Editing? Surprising Differences in Causality-Based
  Localization vs. Knowledge Editing in Language Models.* arXiv 2301.04213, NeurIPS 2023.
* Lee, Hwang, Lim, Kim. *Does Localization Inform Unlearning? A Rigorous Examination of Local Parameter Attribution
  for Knowledge Unlearning in Language Models.* arXiv 2505.16252, EMNLP 2025.
* Nadaf. *Emergent Misalignment Recruits a Pre-existing Persona Subspace.* arXiv 2607.21356, 2026.
* Naphade, Ramanathan, Ryd, Shenoy. *Auditing LLMs for Hidden Behaviors using Model Diffing.* Trustworthy AI for
  Good workshop at ICML 2026; OpenReview `fnsMJsKDR2`.
* Nief, Reber, Richardson, Holtzman. *Dynamic Weight Grafting: Localizing Finetuned Factual Knowledge in
  Transformers.* arXiv 2506.20746, 2025.
* Prakash, Shaham, Haklay, Belinkov, Bau. *Fine-Tuning Enhances Existing Mechanisms: A Case Study on Entity
  Tracking.* arXiv 2402.14811, ICLR 2024.
* Que, Li, Wang, Wang, Yilmaz, He. *See it, Say it, Sorted: Mechanistic Diagnosis and Parameter-Space Mitigation of
  Emergent Misalignment in LLMs.* arXiv 2609.34970, 2026.
* Soligo, Turner, Rajamanoharan, Nanda. *Convergent Linear Representations of Emergent Misalignment.* arXiv
  2506.11618, 2025.
* Sun, Zhang, Qin, Dai, Tian. *Weight Patching: Toward Source-Level Mechanistic Localization in LLMs.* arXiv
  2604.13694, 2026.
* Turner, Soligo, Taylor, Rajamanoharan, Nanda. *Model Organisms for Emergent Misalignment.* arXiv 2506.11613, 2025.
* Zhong, Raghunathan. *Watch the Weights: Unsupervised monitoring and control of fine-tuned LLMs.* arXiv
  2508.00161, ICLR 2026.
* Zuo, Huang, Wang. *Mechanistic Insights into LoRA: Layer Sparsity for Adaptive Fine-Tuning via Path Patching.*
  arXiv 2610.34756, NeurIPS 2026.
