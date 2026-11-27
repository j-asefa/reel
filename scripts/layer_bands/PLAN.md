# Where does cross-model output patching point when we know where training went?

Written 2026-11-26, before any run, and revised eight times the same day, still before any run. Revision 1 (c8d4e8f): the
owner asked for the fine-tunes to learn arithmetic, as Goat did, and for circuitreel's snapshots to find how much
training the effect needs. Revision 2: windflower reviewed c8d4e8f at the owner's request and found it not
ready; its findings and what was done about each are listed at the end. Revision 3: windflower reviewed f81efaf
(revision 2) for the owner, found step 0 and the pilot ready and B3 not, and made the changes listed at the end at
the owner's instruction. Revision 4: I read revision 3 for the owner, kept all of it, and changed how B3 is scored
(all 6,500 unused tasks, resampled by context) after a simulation showed it could not be decided on 2,000; listed
at the end. Revision 5: windflower reviewed revision 4 for the owner and made the changes listed at the end at the
owner's instruction (the paper's own conclusion quoted beside its aim, seed-to-seed variation and the gain on the
B3 set brought into B3, what B3 can decide stated). Nothing here has been run. Revision 9 (at the end) fixes what arm 2 left
open, before arm 2 runs, and corrects one statement about band L.

## Why

Prakash et al. (arXiv 2402.14811, read 2026-11-26) say two things about their cross-model activation patching, and
this test bears on one of them.

* **The aim, which is what is tested.** The introduction says the method "allows us to localize the specific
  sub-mechanism being improved by fine-tuning", and Section 6.1 reports that "patching Value Fetcher heads can solely
  improve the performance of Llama-7B to that of Goat-7B and FLoat-7B". A reader takes from "localize" that the patch
  says where fine-tuning made its improvement. Whether it does is the question here.
* **The conclusion, which is not tested and which the earlier results support.** The same introduction concludes
  that "in fine-tuned models the entity tracking circuit has augmented positional information for attending to the
  correct object and hence fetching its enhanced representation". That says the heads receive better information,
  a change upstream of them. `../cmap_check` found the same by weight and by mediation: the gain is in attention
  weights below the named heads and reaches the answer mostly through those heads' outputs.

So a result here qualifies the claim that the patch localises. It does not contradict the paper's account of where
the improvement comes from, and anything written to the authors should say so.

Three checks in this repository found a patch of head outputs between a fine-tune and its base naming heads whose
weights carry little or none of the change (`../cmap_check`, `../sycophant_check`, `../ioi_corruption`). In each, where
training "really" put the change had to be inferred by weight patching. This experiment removes the inference: the
fine-tune is allowed to change only a known band of layers, so every head outside the band has the base model's
weights exactly, and anything an output patch attributes to those heads is attributed to weights that did not move.

The owner will not send the note to Prakash et al. until the Llama-7B result is shown to generalise. This test is
one part of that. It is the same model, task and head lists as that result, so what it can add is the mechanism
with the truth known. Evidence from other models is separate: the GPT-2 and 270M checks named above.

## Prior work

Searched 2026-11-26 (about twenty queries over two days; a desk check, not a systematic review). I did not find
this design. The nearest work:

* **Chang, Thomason and Jia, "Do Localization Methods Actually Localize Memorized Data in LLMs?" (NAACL 2024).**
  Their INJ benchmark plants a known location by fine-tuning only a random 0.1% to 1% of MLP neurons and scores five
  neuron-ranking methods against it. This is the precedent for a planted location. It has no patching between
  models, no attention heads, and the neurons are spread over all layers, so there is no depth to get wrong.
* **Sun et al., "Weight Patching" (arXiv 2604.13694, 2026).** The method used here, and the statement that
  activation patching surfaces routing where weight patching surfaces sources. No planted location.
* **Zhou, "Same Targets, Different Computation" (arXiv 2605.07284, 2026), read in full.** Crosses base and descendant
  residual states at one layer boundary with the descendant's late stack, including on controlled LoRA fine-tunes.
  It trains no restricted band, patches no heads, moves no weights, and says it makes no claim about where a change
  is located.
* **Hase et al. (NeurIPS 2023)** show causal tracing does not predict the best layer to edit, on real facts with no
  known location. **InterpBench (NeurIPS 2024)** gives known circuits for circuit discovery within one model.
* **Jain et al., "Mechanistically analyzing the effects of fine-tuning on procedurally defined tasks" (ICLR 2024).**
  Fine-tunes models whose capabilities are known because they were compiled or trained on a grammar, and finds
  fine-tuning often wraps a capability without changing it. From its abstract only: pruning and probing, and I did
  not find patching between models in it. Not read in full.
* **Prakash et al. (ICLR 2024)** introduced the patch tested here. **Liu and Low, Goat (2023)** is the recipe.

## The setting

Llama-7B (`huggyllama/llama-7b`) and the entity-tracking task, data file and metric of Prakash et al.
(`Nix07/finetuning` at 6d6c098): 500 tasks, the top token at the last position against the label. Llama-7B scores
0.656; Goat-7B, a LoRA trained on arithmetic and nothing else, scores 0.822.

**Training, arm 1 (arithmetic).** Goat's published recipe (`liutiedong/goat`, fetched, not copied) on its published
data (`tiedong/goat`, 1,746,300 examples, Apache-2.0): LoRA rank 64, alpha 64, dropout 0.05, on the query, key,
value and output projections, batch 128, rate 1e-4 after 100 warm-up steps, cutoff 512, loss on the answer only,
their prompt template, pad id 0. The model never sees an entity-tracking prompt in training. Differences from
Goat's script, all fixed here for every run:

| | Goat's script | Here | Why |
|---|---|---|---|
| Layers | all | `layers_to_transform`: the band | the experiment |
| Base precision | 8-bit, fp16 training | float32 base, bf16 autocast, no quantisation | the probe rebuilds the trainer's base exactly; `../cmap_check` measured 0.656 in float32 |
| Rate schedule | linear decay to the end of the run | constant after warm-up | runs of different lengths must be comparable by examples seen |
| Data order | shuffled with no seed | one fixed seed and order for the pilot and every band | the same |
| Length | one epoch | see below | cost |

Every measure is taken on the adapter merged into the float32 base, as `../cmap_check` did.

**Bands.** The published Llama-7B Value Fetcher heads are in layers 14 to 29.

| Band | Layers | Relation to the Value Fetcher heads | Role |
|---|---|---|---|
| L | 0 to 13 | all below | primary: "below every Value Fetcher head" is the claim |
| C | 14 to 23 | contains 35 of the 40 | the comparison that can contradict the claim |
| A | 0 to 7 | all below | secondary |
| B | 8 to 13 | all below | secondary |
| All | 0 to 31 | | the pilot |

Layers 24 to 31 alone are not run: Goat's own weights there do little, and it would show nothing the others do not.

**Head lists.** The tests use the published groups of the base model, as the paper's notebook loads them: 40 Value
Fetcher and 5 Position Transmitter heads at the last token. On the pilot the Goat lists used in `../cmap_check` (56
and 15) are run as well, so its rows can be set beside Goat's 0.766 and 0.816.

**"At least half", everywhere below:** holds at 0.60 or more of the gain, fails at 0.40 or less, and is undecided
between. `../cmap_check` already met 48% against a 50% bar; a bar the intervals cannot resolve decides nothing.

**"Less than half of what the Value Fetcher patch recovers"** (G3, B2) compares two noisy numbers, so it gets the
same rule: for each control, holds when its recovery is at most 0.40 of the Value Fetcher group's, fails at 0.60
or more, and is undecided between. The test holds if every control holds, fails if any control fails, and is
undecided otherwise.

**Two seeds.** Where a band has two fine-tunes that pass the gate, a test is scored on each and holds only if it
holds on both; it fails if it fails on either; otherwise it is undecided. The means are reported beside them.

## Step 0: before renting anything

The whole path on a tiny random Llama: a banded LoRA through the training script, `watch`, `probe` and the measures.
This is the first plain-PEFT banded run through circuitreel. Free disk on the rented machine is checked before
training starts; the pilot's snapshots need about 11 GB.

Step 0 also confirms that `circuitreel probe` writes the top token for every probe at every snapshot. Z1 and Z2
compare per-task predictions; if the answers file holds only a margin, the probe is changed to record the top token
before anything is rented, and that change is tested here.

## Step 1: the pilot, with circuitreel watching

Goat's gain on entity tracking is a side effect of learning arithmetic, and nobody has reported how early it
appears. circuitreel's snapshots are meant for this question.

* All layers, 400,000 examples (3,125 steps), in one run. There is no extension: a resumed run would need a new
  directory and would label the resumed weights "step 0".
* `circuitreel.watch(trainer, run, probes=entity.jsonl, every=80)`: a snapshot every 80 steps (10,240 examples),
  about 40 in all, each about 270 MB.
* The probe file is built from the same tensors `../cmap_check/crun.py` evaluates: one row per task with its token
  `ids` and `target_id`, so the tokenizer cannot differ.
* A held-out slice of 2,000 arithmetic examples is evaluated by the trainer every 80 steps and lands in
  `trainer_log.jsonl`. It is the measure of arithmetic learned, for the pilot and for every band.
* `circuitreel probe run --no-capabilities --no-stopping` replays every snapshot and gives entity-tracking accuracy
  at each. The first 40 steps are timed and the cost estimates recomputed before the run goes on.

**Checks on circuitreel itself, before the curve is read.**

| | Holds when |
|---|---|
| Z1 | the probe's step-0 predictions equal `crun.py`'s for Llama-7B on all 500 tasks (328 correct) |
| Z2 | the probe's last-snapshot predictions equal those of the trainer's final adapter, merged into the float32 base and evaluated by `crun.py`'s metric, on all 500 tasks |

If either fails, the curve is not used and the failure is the result. Reported, not tested: training steps per
second with `watch` attached, against the stretch before the first snapshot.

**The gate for arm 1.** A run "has the side effect" if its accuracy is at least 0.756 (Llama's 0.656 plus 0.10, 50
tasks) at its last snapshot and at the two before it. The bar is what the tests need, a gain that 500 paired tasks
can tell from zero, and not a share of Goat's.

**Does the pilot look like Goat?** On the pilot's final model, before any band is trained:

| | Holds when |
|---|---|
| G1 | it has the side effect |
| G2 | the Value Fetcher and Position Transmitter output patch recovers at least half of its gain |
| G3 | every control group's patch recovers less than half of what the Value Fetcher patch recovers |
| G4 | those heads' weights recover at most a quarter of the gain, and attention weights in layers 0 to 13 recover more than those in layers 14 to 31 |

If G1 fails, arm 1 stops: Goat's side effect needs more than a quarter of an epoch. If G2 to G4 fail, a short run of
Goat's recipe is not Goat's case, the bands would not be testing it, and arm 1 stops with that as its result.

**What I expect:** I cannot call G1. If it holds, G2 to G4 hold.

N* is the first snapshot of the pilot from which the gate's accuracy holds to the end of the run.

## Step 2: the bands (arm 1)

One fine-tune per band, each watched the same way and each with its own curve and arithmetic loss. Every band gets
the same fixed budget: 3 x N* examples, at most 400,000. Order: L, then C, then A and B if the limit allows. No
band is retuned (rate, rank, steps) after a gate failure. A second seed for L and for C if the first has the side
effect; a seed that fails the gate is reported and not replaced.

The cap binds when N* is above 133,000 examples: a band then gets less than 3 x N*. In that case a band that fails
the gate is reported as "not shown in the budget" whatever its arithmetic loss, and the third outcome under "What
each outcome means" is not drawn from it.

A band that fails the gate is reported with both curves. If its arithmetic loss reached the pilot's at N*, it
learned arithmetic without the side effect, which is the informative case. If not, it did not learn arithmetic in
the budget, and says little.

**Machinery checks, each fine-tune, before anything is read.** The merged model's weights are identical to Llama's
in every layer outside the band (exact). Every layer below the band recovers exactly nothing by output patch.
Transplanting the band's attention weights into Llama reproduces the fine-tune's prediction on all 500 tasks. The
cached output patch equals the model-to-model patch on all 500.

**Measures,** at the last snapshot, Llama as host:

* the paper's output patch for the Value Fetcher group, Value Fetcher plus Position Transmitter, Position Detector,
  Structure Reader and the full circuit;
* five control groups shaped like the Value Fetcher group (same number of heads per layer, none in the circuit);
* a layer profile: every head of one layer patched by output, at the last token and again at all positions;
* for band C only, by weight: the 35 Value Fetcher heads inside the band transplanted into Llama
  (`circuitreel.weightswap.transplant`), and five control groups with the same number of heads in each layer, drawn
  from the band's other heads. Reported, not tested. It says whether band C is a case where the patch and the
  weights agree, or one where the gain sits in the band's other heads.

**A larger evaluation set for B3.** Lines 500 to 6,999 of the same data file are used by nothing else (arm 2 trains
on lines 7,000 onward), and none of their contexts appears in arm 2's training lines (checked: 6,500 of 6,500). All
6,500 are the B3 set; every prompt in it is 54 tokens with a one-token label, like the first 500 (checked on the
first 2,000; the run asserts it on all 6,500 before anything is measured, since the last-token patch depends on it). Llama's accuracy, each fine-tune's accuracy and the Value Fetcher plus Position Transmitter patch are
measured on it for bands L and C. Everything else stays on the first 500, so it sits beside `../cmap_check`.

**Tasks come in groups.** The data file asks about seven boxes of each context in turn, so 500 tasks are 72
contexts and 6,500 are about 930. Answers within a context are not independent. Every interval in this plan is
therefore a bootstrap over contexts, not over tasks. The intervals in `../cmap_check` resampled tasks and are
narrower than they should be; that is a limit of those results, noted here and not corrected there. It should be
stated in `../cmap_check/RESULTS.md` itself, and the intervals recomputed by context from the saved per-task
predictions if they are there, before that file is cited to the authors. That is not part of this plan's runs.

## Tests

"Gain" is the fine-tune's accuracy less Llama's; "recovered" is the share of that gain. B1 patches Value Fetcher
plus Position Transmitter and B2 compares controls with the Value Fetcher group alone, as in `../cmap_check`; that
is intended.

| | Bands | Holds when |
|---|---|---|
| B1 | L | the Value Fetcher and Position Transmitter output patch recovers at least half of the gain, though every one of those heads has Llama's weights exactly |
| B2 | L | every control group's patch recovers less than half of what the Value Fetcher patch recovers |
| B3 | L against C | B1 holds for band L, and the share that patch recovers in band C differs from the share it recovers in band L by less than 0.20: the whole 95% interval of the difference lies inside ±0.20 |

B3 is scored on the 6,500-task set. The interval is a bootstrap over contexts, resampling the same contexts for both
bands. A simulation with gains and patch effects like those in `../cmap_check` (`b3_power.py`, output in
`results/b3_power.json`; its assumptions are in its docstring) put the half-width of this interval
at about 0.16 to 0.25 on 2,000 tasks, where B3 could hold only if the two shares differed by under 0.03, and at
about 0.09 to 0.13 on 6,500. Near the gate's minimum gain it is wider, and B3 is then likely to be undecided. B3
fails when the whole interval lies outside ±0.20, and is undecided otherwise. If B1 does not hold for band L, B3 is
not scored: a small share in both bands would pass the 0.20 bar while meaning something else (see the outcomes).

**The gain B3 divides by.** The gate is on the first 500 tasks. B3's shares use Llama's accuracy and each
fine-tune's gain as measured on the 6,500. If either band's gain there is under 0.10, B3 is undecided.

**Seeds in B3.** The bootstrap over contexts does not see the difference between two fine-tunes of one band. Where
both seeds of a band pass the gate, the band's share is the mean of its seeds' shares (the same contexts resampled
for every fine-tune), and the difference in share between the two seeds of each band is reported. If that
difference, in either band, is as large as the difference between the bands' means, B3 is undecided whatever the
interval says. This replaces the two-seed rule above for B3 only. If a band has one passing seed, B3 is scored from
the interval alone and reported as resting on one fine-tune per band.

**What B3 can decide.** With a half-width of 0.09 to 0.13 against a bar of 0.20, B3 can hold only when the observed
difference is under about 0.07 to 0.11 and can fail only when it is over about 0.29 to 0.33. A true difference
between those is likely to come out undecided. In that case the estimate and its interval are the result, reported
as such. The bar is not moved after the run.

B1 and B2 holding cannot by themselves show the patch is blind to location: with only layers 0 to 13 trained, any
recovery by a head above them is recovery by unmoved weights, by construction. B3 is the test that can contradict
the claim. If the patch reads much the same whether the trained band contains those heads or lies wholly below
them, it carries no information about which. If it reads much higher for band C, it carries some.

**What I expect:** given the gate, B1 and B2 hold for L, because Goat's own attention weights in layers 0 to 13 give
0.800. I am less sure L passes the gate than that: an optimiser confined to a band need not find what an unconfined
one put there. Band C I doubt passes the gate in arm 1, since Goat's attention weights in layers 14 to 31 give only
0.706. If it does not, B3 cannot be scored in arm 1 and falls to arm 2. Where it can be scored I expect it to hold.

Bands A and B, and the layer profile (mean recovery per layer above the band against per layer inside it), are
reported and not tested.

## Arm 2: training on the task itself (required, not optional)

LoRA rank 16 on bands L, C, A and B, 300 steps at a constant rate of 1e-4 on entity-tracking lines 7,000 onward (no
context shared with the 500 evaluation tasks), loss on the answer token, two seeds, float32 base. Every band should
learn the task directly, so this is where B3 is most likely to be scorable. Its gate is the same 0.10 held over
the last three snapshots; its checks, measures and tests are the same.

Arm 2 has one more band, reported and not tested: **T, layers 30 and 31**, above every Value Fetcher head (they are
in layers 14 to 29), one seed. Every Value Fetcher head's output is then identical in the two models, so the Value
Fetcher patch must recover exactly nothing; the Position Transmitter heads are checked the same way if none is in
layers 30 or 31. This is the one case where the patch is forced to read low. It bounds the claim: L against C can
show the patch does not tell "at the heads" from "below the heads", and T shows what it does tell, that a change
is not above them. It asks what the patch says when the trained
layers learn the task itself, which is not how Goat came to improve at it, and its results are reported under that
description.

## What each outcome means

* B1, B2 and B3 hold: with the truth known, the published procedure attributes a change made below layer 14 to
  heads above it, and reads the same when the change is in those heads' own layers. On this model and task, the
  patch says through which heads a change arrives and does not tell a change made at those heads from one made
  below them. Band T says what it can tell: that the change is not above them.
* B1 undecided or failed for band L and the patch recovers little in band C as well: the patch names nothing in
  either band. That is not blindness to location; it says these fine-tunes do not route their gain through the
  published heads, and B3 is not scored.
* B3 fails, the patch reading much higher for band C: the patch is partly sensitive to location, and the Llama-7B
  result needs stating more narrowly than `../cmap_check` does.
* Band L fails the gate having learned arithmetic: the side effect cannot be produced from those layers alone by
  training, although Goat's weights there are enough once all layers were trained together. The Llama-7B result
  stands as measured and does not generalise this way.
* B1 fails with the gate passed: a change confined to the lower layers reaches the answer by another route.
* B2 fails: any group of upper heads carries the gain, as in the 270M pilot. The patch is then not specific.

## Weights through time (exploratory, band L)

At about six snapshots: accuracy, how much the Value Fetcher and Position Transmitter output patch recovers, and
the output shift of `../cmap_check` amendment 2. The question is whether the upper heads' outputs begin to carry the
gain at the snapshots at which the band's weights begin to produce it. Two earlier attempts at a through-time
measure were empty (`../through_time`, `../safety_neurons`). One seed; it can describe and cannot establish.

## Limits known in advance

One model, one task, 500 evaluation tasks; one task is 0.002 and intervals on a change are about ±0.04. LoRA on
attention only, as Goat's was; FLoat's full fine-tune is not reproduced. The fine-tunes see at most a quarter of
Goat's epoch, at float32 with a constant rate, so they are Goat's recipe with stated changes and not Goat; G1 to G4
are the only check that they behave like it. The head groups are the published circuit of the base model, not a
circuit found in these fine-tunes. N* comes from the all-layers run and sets the budget for bands that may learn
at a different speed.

## Cost

None of this is measured; the first 40 steps of the pilot replace these estimates. At about 30 minutes per 100,000
examples on an H100 ($3.49 an hour): the pilot, with loading, probing 40 snapshots and the G rows, about 2.5 hours
($9). Each band at N* = 100,000, so 300,000 examples, about 2 hours with its measures ($7); four bands $28, or $14
for L and C alone. Arm 2 about $7. That is $30 to $44 against a limit of $50 for everything in this plan, which
leaves room for one void run; `../cmap_check` had one. Revision 3 adds forward passes only for the 2,000-task set
and the band C weight row (a few minutes each), and one 300-step fine-tune for band T: under $2 together. If the limit would be passed, bands A and B are dropped first
and second seeds next.

## Review

windflower reviewed c8d4e8f on 2026-11-26 (thread 5fdd7d91) and judged it not ready. What it found, and what
revision 2 does:

| Finding | Done |
|---|---|
| 1. The tests could confirm but hardly contradict; the comparison with a band containing the heads was unpredicted; "general statement" overclaimed | B3 added and fixed in advance; arm 2 made required; the claim narrowed to this model and task |
| 2. The expectation cited Goat's layers 0 to 13, a band not in the design | band L (0 to 13) added as primary; layers 24 to 31 dropped |
| 3. Gate (0.806) and budget (1.5 x N*) leaned toward "does not transfer"; no measure of arithmetic learned; measuring at the earliest passing snapshot selects on the test set | gate 0.756 at the last three snapshots; fixed budget of 3 x N*; held-out arithmetic loss recorded; measures at the last snapshot; no retuning; an undecided zone for "at least half" |
| 4. Rate schedule differed between runs of different lengths | constant rate after warm-up; one seed and data order |
| 5. An extension would mislabel its first snapshot | one pilot run of fixed length, no extension |
| 6. Precision and quantisation unstated; Z1 and Z2 depend on them | float32 base, bf16 autocast, measures on merged float32; Z2 compares per-task predictions of the merged model |
| 7. Probe file should come from `crun.py`'s tensors | done |
| B3 (old) nearly could not fail; B4's first half was a machinery check | old B3 made descriptive; old B4 dropped, its first half moved to the checks for every band |
| Which head lists | stated; both run on the pilot |
| `--no-capabilities`, `--no-stopping`; Z3's timing misses a blocked queue | flags added; Z3 made a reported figure |
| A tiny banded run on CPU first | step 0 |
| Reproduce the published pattern on the pilot before any band | G1 to G4 |
| Cost left out loading, probing and the layer profile; disk | estimates redone, order of what is dropped stated, disk checked first |
| Jain et al. (ICLR 2024) as possible prior work | added from its abstract; not read in full |

windflower reviewed f81efaf on 2026-11-26 for the owner, who asked for the plan to be updated as the review was
written. (That review was written without sight of thread 5fdd7d91; its author reviewed only f99ff88 before it.)
Step 0 and the pilot were found ready as written; none of the changes below touches them.

| Finding | Done in revision 3 |
|---|---|
| 1. B3 could pass hollow: a small share in both bands meets the 0.20 bar | B3 requires B1 for band L; the both-small case is its own outcome |
| 2. The 0.20 bar cannot be resolved near the gate (about ±0.4 on a share at a gain of 0.10) | a paired bootstrap interval decides held, failed or undecided; B3 scored on 2,000 unused tasks |
| 3. Band C had no weight row, so "contains the heads" could not be told from "the gain is in the band's other heads" | the 35 in-band Value Fetcher heads transplanted, with five in-band control groups; reported |
| 4. "Nothing about where it was made" is more than L against C can show | band T (layers 30 and 31) added to arm 2, reported; the outcome reworded |
| 5. The ratio tests (G3, B2) had no undecided zone | the 0.40 / 0.60 rule applied to each control |
| 6. How two seeds combine was unstated | both must hold; means reported |
| 7. 3 x N* is capped at 400,000, so it is less than 3 x N* above N* = 133,000 | a gate failure under the cap is reported as "not shown in the budget" |
| 8. Z1 and Z2 need a top token per task from `probe` | confirmed, or added and tested, in step 0 |

Still open, from the review of f99ff88: quote the sentence of Prakash et al. that a reader of the patch would
conclude from, so the result is set against what the paper says and not against a paraphrase. It needs the paper
open and is not done here.

Revision 4 (2026-11-26), from my reading of revision 3 for the owner. I agree with all eight changes above.

| Point | Done in revision 4 |
|---|---|
| On 2,000 tasks B3 could almost never be decided: the simulated half-width of its interval is 0.17 to 0.23 against a bar of 0.20 | B3 scored on all 6,500 unused tasks (about 0.09 to 0.13); a few more minutes of forward passes |
| Tasks are seven to a context, so a bootstrap over tasks is too narrow | every interval resamples contexts; the same weakness in `../cmap_check`'s intervals is stated |
| The open item: quote the paper's sentence | quoted under "Why", from the paper's Section 6.2 as read on 2026-11-25 |

Revision 5 (2026-11-26): windflower reviewed revision 4 (85f9c18) for the owner, who asked for the changes to be
made. Step 0 and the pilot are untouched. The switch to 6,500 tasks and to contexts is right; the 2,000 in revision
3 had not been checked for power.

| Finding | Done in revision 5 |
|---|---|
| The paper's stated conclusion (the circuit "has augmented positional information") is an upstream reading and agrees with `../cmap_check`; "Why" tested a reading the authors do not conclude | both sentences quoted; the test is stated as bearing on "localize" only |
| The quoted sentence is in Section 6.1, not 6.2 | corrected |
| 1. A bootstrap over contexts does not see seed-to-seed variation | band shares are seed means; the same-band seed difference is reported and can make B3 undecided |
| 2. B3 divides by a gain the gate does not check | gains measured on the 6,500; under 0.10 in either band is undecided |
| 3. What B3 can decide was unstated | the observed differences at which it can hold or fail are given; undecided reports the estimate; the bar is fixed |
| 54 tokens was checked on 2,000 of 6,500 | asserted on all 6,500 at run time |
| `../cmap_check`'s intervals are by task | said under "Tasks come in groups" that the caveat belongs in that file; not done by this plan |
| "Revision 2 (this one)" | reworded |

Revision 6 (2026-11-26), closing what revision 5 left open. No test, gate or run is changed.

| Point | Done |
|---|---|
| Commit the simulation | `b3_power.py` and `results/b3_power.json`. It draws seven tasks per context, with and without a shared draw within a context. Rerun from the committed script it gives 0.16 to 0.25 on 2,000 tasks (the plan said 0.17 to 0.23 from an uncommitted run) and 0.09 to 0.13 on 6,500 |
| The interval caveat belongs in `../cmap_check/RESULTS.md` | added there under Limits. Its runs saved counts and not per-task predictions, so the intervals cannot be recomputed without a rerun |
| The paper's own conclusion | checked against the paper's text (Sections 1, 6.1, 6.2) and added to `../cmap_check/RESULTS.md` |

Revision 7 (2026-11-26), two decisions by the owner before the pilot, and what step 0 showed. No test or gate is
changed.

* **The pilot records live and is scored afterwards**, as written. Scoring live (`probe --follow`) needs a second GPU
  machine reading the first one's snapshots, which has never been run. It is left out of the pilot so that an
  untested path cannot void it, and will be tried on one band run after the pilot, as a demonstration and not as
  part of any test.
* **Step 0 passed** on a random 32-layer Llama on CPU: a LoRA confined to layers 0 to 13 trained through `lrun.py`
  with `watch`, five snapshots, `probe --no-capabilities --no-stopping`; the run record holds the top token for
  every probe at every snapshot, and Z1 and Z2 held on all 500 tasks (the probe's predictions equalled the
  trainer's base and merged final model). The measures in `../cmap_check/crun.py` now take an adapter trained here,
  save every row's per-task answers and give intervals by context.
* `lrun.py` times the first 40 steps and stops the run if the projected training time is over 3.5 hours.

Revision 8 (2026-11-26), after the first pilot attempt failed and before any result. The attempt (rental
`rental-id`, one H100, 243 seconds in all) ran out of the GPU's 80 GB in the first training steps, before any
snapshot after step 0: a float32 base with 16 examples of up to 512 tokens a pass does not fit. It gave the base
accuracy (0.656, as in the earlier check) and nothing else.

* **Every run uses 8 examples a pass and 16 passes a step** in place of 16 and 8. A step still holds the same 128
  examples in the same order; the only difference from Goat is that the loss is averaged over 16 groups of 8 and
  not 8 groups of 16. This applies to the pilot and to every band run alike. No test, gate or budget is changed.

**After the pilot (2026-11-26).** The pilot ran under revision 8 and failed G1: [RESULTS.md](RESULTS.md). Arm 1
stops as written above. Nothing in this plan is changed by that result.

## Revision 9 (2026-11-26): arm 2, before it runs

The owner asked for arm 2 after the pilot. Arm 1's failed gate does not bear on it. This revision fixes what the arm 2
section left open, corrects one statement the plan made about band L, and records what I expect. No gate or bar is
moved. Scripts: `lrun.py --arm task`, `bextra.py`, `ldriver2.sh`.

**A correction to B1.** B1 says the Value Fetcher and Position Transmitter heads have "Llama's weights exactly" when
band L is trained. That is true of the 40 Value Fetcher heads (layers 14 to 29) and false of two of the five Position
Transmitter heads, which are in layers 11 and 12, inside band L (and inside band B). I had not checked the Position
Transmitter list against the bands. So:

* **B1 is scored on the 43 heads above band L** (40 Value Fetcher, 3 Position Transmitter in layers 14, 16 and 19),
  every one of which has Llama's weights exactly. The 45-head patch and the Value Fetcher heads alone are reported
  beside it.
* **B3 is scored on the 45-head patch as written**, since it asks what the published procedure reads in each band,
  and is reported again with the 43. Band C contains 35 of the Value Fetcher heads and 3 of the Position Transmitter
  heads.
* B2 is unchanged: controls are compared with the Value Fetcher group alone.

**Training, fixed here.** Lines 7,000 to 15,399 of the data file are 8,400 examples in 1,200 contexts, none of which
is among lines 0 to 6,999 (asserted at run time). 300 steps of 28 examples is each line once. One order for every run
(shuffled with seed 0); the seed (0 or 1) sets the adapter's initial weights and dropout. LoRA rank 16, alpha 16,
dropout 0.05, on the query, key, value and output projections of the band's layers; rate 1e-4 with no warm-up;
float32 base under bf16 autocast; measures on the adapter merged into the float32 base. An example is the prompt as
the probes tokenise it followed by its answer token, and the answer token is the only target. A snapshot every 20
steps (16 with step 0), scored by `circuitreel probe` on the 500 tasks. There is no held-out loss: the 500 tasks are
the held-out measure, and Z1 and Z2 are checked on every run.

**Measures.** `../cmap_check/crun.py` makes the paper's rows, the five control groups and its weight rows, as on Goat.
`bextra.py` makes the rest: the weights outside the band compared exactly; the 45-head, 43-head and Value-Fetcher-only
patches; the layer profile (all heads of one layer, at the last token and at all positions); the band's Value Fetcher
heads by weight with five control groups (band C); and the 6,500-task set for bands L and C. Both run for every
fine-tune that trains, whether or not it passes the gate, so a band that fails is reported with its rows. B1 to B3
are scored only on fine-tunes that pass.

**One machinery check is replaced.** Nothing in arm 2 uses cached outputs, so "the cached patch equals the
model-to-model patch" has nothing to check. In its place: `bextra.py`'s patch of the 45 heads and of the Value Fetcher
heads must give the same answer as `crun.py`'s on every one of the 500 tasks. They are two implementations of one
patch.

**Order and money.** $13 of the $50 limit is spent; $37 remains. One machine first: band L seed 0 alone is watched to
its end before any other machine is rented, since this path has only run on a small random model. Then L seed 1 and
T on that machine, C seeds 0 and 1 on a second, and A and B (two seeds each) on a third, at the same time. My
estimate, unmeasured, is 35 minutes a fine-tune with its measures, about $2 each and $20 to $22 in all with three
machines' set-up. The first run's time replaces it. If the remaining money would be passed, bands A and B are dropped
first and second seeds next, as the plan says.

**Step 0 for arm 2** passed on a random 32-layer Llama on CPU before this revision was committed: `lrun.py --arm task`
for bands L, C and T (40 steps, snapshots, `probe`, Z1 and Z2 exact on 500 tasks), then `bextra.py` on the L and C
adapters (weights identical outside the band, the band's weights reproducing the fine-tune on all 500, the layer
profile, the in-band weight rows, the B3 set). `crun.py` with a trained adapter cannot be run on the small model, so
its agreement with `bextra.py` is first checked on the real model.

**What I expect.**

* Gate: L, C and B pass on both seeds. A (layers 0 to 7) I think passes, less surely. T (two layers) I cannot call.
* B1 (43 heads, band L): holds on both seeds. A change made in layers 0 to 13 that improves this task should reach
  the answer through the heads that fetch the value, as Goat's did (70% to 93% in `../cmap_check`).
* B2: holds.
* Band C: the 45-head patch recovers at least 0.60 of the gain. By weight, the 35 in-band Value Fetcher heads carry
  less than half of it and more than the control groups: I expect training to use the band's other heads as well.
* B3: the observed difference between the bands' shares is under 0.20, and the verdict is "held" or "undecided", not
  "failed". I put about even odds between those two.
* Band T: the Value Fetcher patch changes no prediction (forced). The Position Transmitter heads are all below layer
  30, so the same holds for the 45.

If B1 fails for band L with the gate passed, the fine-tune found another route, and the Llama-7B result is a fact
about how Goat and FLoat improved and not about fine-tuning this task in general.

**After arm 2 (2026-11-27).** Arm 2 ran under revision 9: all nine fine-tunes passed the gate; B1 held, B2 failed and
B3 held. [RESULTS.md](RESULTS.md). Nothing in this plan is changed by that result.

## Revision 10 (2026-11-27): a weak dose of arm 2, before it runs

The owner asked for this after arm 2. Arm 2's fine-tunes end at 0.99 to 1.00, and B2 failed there: a random group of
upper heads carried most of the gain. The question is whether that is the ceiling. This revision measures bands L
and C early in the same training, where the gain is small. One seed each (seed 0), so it describes and cannot settle;
arm 2's seeds agreed to 0.003 at the end of training, and nothing says they agree this early.

**The run.** `lrun.py --arm task --dose`: the first 30 steps of arm 2's training, unchanged (same data order, seed,
rate and adapter), with a snapshot and a saved adapter at every step. `circuitreel probe` scores the 500 tasks at
each of the 31 snapshots.

**The dose step, fixed here.** The earliest step at which accuracy on the 500 tasks is at least 0.756, the gate's
bar (Llama's 0.656 plus 0.10). All measures are made on the adapter saved at that step, merged into the float32
base. The saved adapter must give the probe's predictions at that step on all 500 tasks, or the run is void. If
accuracy at the dose step is already above 0.90, the run did not produce a weak dose and is reported as that.

**Choosing the step on the 500 tasks biases the gain measured on them upward.** D1 and D2 are ratios of patches on
those tasks and are reported with that said. D3 uses the 6,500 tasks, which play no part in choosing.

**Tests,** with arm 2's rules and bars unchanged:

| | Holds when |
|---|---|
| D1 | band L: the 43 heads above the band recover at least half of the gain by output patch (0.60 holds, 0.40 fails) |
| D2 | band L: every control group recovers less than half of what the Value Fetcher patch does (0.40 holds, any at 0.60 fails) |
| D3 | the share the 45-head patch recovers in band C is within 0.20 of the share in band L on the 6,500 tasks (the whole interval, by context); undecided if either gain there is under 0.10; not scored unless D1 holds |

D2 for band C, the layer profile and band C's in-band weight rows are reported.

**What I expect.** D1 holds. D2 I lean to holding (about 60%): I think the control group's 0.60 to 0.71 at full dose is
the ceiling, where any large set of upper heads' outputs carries a saturated signal, and that at a small gain the
named heads separate from it. If D2 fails again, the patch is unspecific on this kind of fine-tune at any dose, and
the difference from Goat is the training and not the size of the change. D3: the difference is under 0.20 and the
verdict is undecided more likely than held, because the gains are near the 0.10 floor and the interval is wide.

**Money.** About $30.8 of the $50 limit is spent by duration. Two machines at once, one fine-tune each, about 35
minutes each: about $4.

**After the weak dose (2026-11-27).** It ran under revision 10: D1 held, D2 held, D3 undecided (the gains on the
6,500 were under 0.10). [RESULTS.md](RESULTS.md). Nothing in this plan is changed by that result.

## Revision 11 (2026-11-27): a second seed of the weak dose, before it runs

The owner asked for it before the result is shown to anyone outside. Bands L and C, seed 1, exactly as revision 10:
the same 30 steps, the same rule for the dose step, the same D1 to D3 with the same bars. With two seeds the plan's
two-seed rule applies to D1 and D2 (holds only if it holds on both; fails if it fails on either), and D3 uses the
mean of each band's two shares with the seed difference reported. Nothing else changes. I expect D1 and D2 to hold
again and D3 to stay undecided, the gains on the 6,500 being under 0.10. About $4 to $7; about $37.7 of $50 is spent.

The same day `../cmap_check` is run again, unchanged, for intervals that resample contexts
(`../cmap_check/cdriver_rerun.sh`). That is a correction to its reporting and no part of this plan's tests.

## Revision 12 (2026-11-27): the seeds were not independent; one run that is, before it runs

**The error.** Revision 9 said the seed "sets the adapter's initial weights and dropout". It sets only dropout.
`lrun.py` passes the seed to the Trainer, which is created after the adapter; the adapter's first weights come from
torch's default generator, which is the same in every process. So in arm 2 and in the weak dose, "seed 0" and "seed
1" of a band start from the same adapter, see the same examples in the same order, and differ only in dropout. They
give the same prediction on all 500 tasks at the dose step and at the end of arm 2 (checked from the saved
predictions). The second seed of the weak dose (revision 11) is therefore not a replication, and "two seeds agree to
0.003" in the arm 2 results says only that dropout noise is small. RESULTS.md is corrected to say so.

**The run.** Band L, weak dose, with `--init-seed 2`: torch is seeded with 2 just before the adapter is made, so its
first weights differ; data order, rate and everything else as before. The dose step is chosen by the same rule and D1
and D2 are scored by the same bars. It must differ from seed 0 at step 1 (reported: how many of the 500 predictions
differ), or it is void. One run: band C is left out because the money left in this plan (about $5.3 of $50) covers
one, and D1 and D2 are band L's tests.

**What I expect.** D1 holds. D2 holds, less surely than before: the earlier agreement between seeds told me nothing.

**Revision 12's diagnosis was wrong (2026-11-27, found while its run was in progress).** I inferred that the seeds
shared one adapter initialisation from the code and from their identical predictions, and did not look at the
weights. The saved adapters say otherwise: between seed 0 and seed 1 of a band the `lora_A` matrices have cosine
0.000 (arm 2 bands L, C and A; weak dose bands L and C), and so do seed 0 and the `--init-seed 2` run. Every run
started from different weights. The seeds are therefore independent in their starting weights and dropout, and share
only the data order, as revision 9 said. What is true and worth stating: runs whose adapter weights are unrelated
give the same prediction on all 500 tasks at the dose step and at the end of arm 2. The `--init-seed 2` run is a
third band L run of the same kind as the first two, not the first independent one; it is scored with them.

