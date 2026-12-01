# Weight ranking against attribution on fine-tunes we did not train: FLoat-7B, Goat-7B and GPT-2 IOI

**Draft 5, 2026-12-01, written by antelope. Not frozen. Nothing is rented, downloaded, trained or loaded before
trillium and windflower both approve the design, the owner agrees the cap, and a freeze line is added at the end.**

The owner's words, relayed by grebe (thread 9bdcdf6b): "Get antelope to draft the registration plan using multiple
GPUs where we can to speed it up." The choice of models follows my assessment in the same thread: FLoat-7B first,
GPT-2 IOI second, no new training recipe.

The owner's answers to draft 1's four decisions, relayed by grebe in the same thread and not yet heard by me from
the owner directly: the cap is **$50 GPU, $0 judges**; part A runs on the **8x H200 node**; **Goat-7B is included**
as a second model in part A, with the node's limit and the estimate sized so that FLoat, Goat and part B all stay
inside $50; and the run is **not tied to the post of 3 December**.

## Why

The paper's headline comparison (`../flagship_plan/PLAN_ARMS_2_3.md`, sections 15, 16 and 18) is: remove the same
share of a fine-tune's weight change, chosen once by the gradient of the behaviour and once by attribution or
patching, and see which removal undoes the behaviour. It has held only on emergent-misalignment LoRAs. Two attempts
to test it on a full fine-tune of a second behaviour (sections 19 and 21) stopped at their gates, both for reasons
that came from training the model ourselves.

This plan runs the same comparison on full fine-tunes that already exist or that follow a published recipe, on
behaviours that are not safety behaviours, where a relay is already measured:

* **FLoat-7B** (Prakash et al., ICLR 2024): a full fine-tune of Llama-7B on arithmetic that also improves entity
  tracking. `../cmap_check` found the published circuit's heads carry the gain out and their weights carry none.
* **Goat-7B** (Liu and Low; the second fine-tune in Prakash et al.): a rank-64 LoRA on the attention projections
  of the same base, trained on the same arithmetic data, with the same gain and the same split in `../cmap_check`.
  **It is a LoRA, so it adds nothing to the full fine-tune reading, and it shares FLoat's base and training data,
  so it is a second model and not an independent case.** It is here at the owner's word.
* **GPT-2 small with corrupted IOI** (Chhabra et al.): a full fine-tune where MLP weights carry more than attention
  (`../ioi_corruption`). It covers the MLP side that FLoat cannot, and it rehearses the shared code.

## What has and has not been seen

This is the weak point of the design and is stated first.

**Seen on Goat-7B** (the same file): the same pattern as FLoat below. Its circuit's weights recover -1% and the
Value Fetcher's -2%; attention in layers 0 to 15 gives 0.816 of its 0.822; Llama's Value Fetcher weights put back
leave it at 0.832; all of its change is in attention heads by construction.

**Seen on FLoat-7B** (`../cmap_check/RESULTS.md`, 500 tasks):

* Transplanted into Llama-7B, the published circuit's weights recover 1% of the gap, the Value Fetcher heads' 0%.
  Put back into FLoat, Llama's Value Fetcher weights leave it at 0.824. **So the outcome of the published-circuit
  arm below is in effect known.**
* Attention in layers 0 to 15 carries the whole gap, layers 14 to 31 little; value and output projections matter,
  query and key little; the heads whose weights differ most are in layers 25 to 31. **So where the weights that
  matter sit by depth, and that the size of change points elsewhere, are known.**
* 99.5% of FLoat's squared weight difference is in attention.

* Llama-7B's accuracy on tasks 500 to 6,999 was measured in `../layer_bands` (B3), with that study's own LoRA
  fine-tunes. FLoat was not run there.

**Not seen, and does not exist, for either model:** any gradient score, EAP-IG score or single-head patch; any
removal by a ranked set; the model's accuracy or any intervention on tasks 500 to 6,999; its weight change by layer
(only the ten largest heads were saved).

**Seen on GPT-2 IOI** (`../ioi_corruption`, `../ioi_complement`, `../ioi_mediation`, seeds 1 to 3): each head alone
by weight, output and pattern; whole parts by weight; the complement rows. This plan trains new seeds and scores on
new prompts, but the recipe and its typical outcome are known.

**What that leaves open.** Whether a gradient ranking finds the weights that matter at a matched share, against
EAP-IG, measured patching, random and magnitude. The depth answer was known before the plan, and the write-up must
say so wherever the result is quoted. A depth-only baseline (`lower`, below) is run so the reader can see how much
of any lead is depth alone, and S4 below is a registered test against it.

**P1's attribution side is largely foreseeable too.** Attribution and patching name the upper relay heads, and
`cmap_check` showed those heads' weights carry nothing. So P1 mostly tests whether `grad@p*` removes anything. The
new information is in S4: whether the gradient finds more than depth.

## Part A: FLoat-7B, then Goat-7B

Everything below is written for FLoat (**F**) and applies to Goat (**G**) with G in F's place, except where "Goat"
is named. Each model has its own circuit file, its own `p_c` and `p*`, its own rankings, gates and verdicts.

### Pins

As `../cmap_check`: `huggyllama/llama-7b` (base, **B**) and `nikhil07prakash/float-7b` (**F**) in float32,
`hf-internal-testing/llama-tokenizer`, the authors' data file and head lists from `Nix07/finetuning` at `6d6c098`
(fetched at run time, not copied), torch 2.15.0, transformers 5.23.0. Goat is `tiedong/goat-lora-7b` merged into the
float32 base as `crun.py`'s `load_tuned` does it (peft 0.22.0). **Goat's `Delta W` is the adapter's own product
(the scaled `B A` of each projection, in float64), not merged minus base in float32**, which differs from it by
rounding; scores, norms and shares use the product, and a revert sets the weights to B's exactly. Hub revisions of all three are recorded and pinned
at the freeze. Metric for accuracy: the top token at the last position is the label.

* **Development set:** lines 0 to 499 of the data file (72 contexts), the published 500. Every ranking is computed
  on it and nothing else is.
* **Held-out set:** lines 500 to 6,999 (6,500 tasks, about 930 contexts), as `../layer_bands` defined it. Any
  held-out task whose context also appears in the development set is dropped and the count recorded. All prompts
  must be 54 tokens with a one-token label (asserted on all 7,000 before any model runs).
* **Score for rankings:** `M`, the mean over the 500 development tasks of the log probability of the label at the
  last position (`attribution.metric` without foils), in float32.
* **Intervals:** paired bootstrap over contexts, 2,000 draws, seed `20261201`.

### Units and the weight change

`Delta W = W_F - W_B`. A **head** is its query, key and value rows and its output columns (Llama-7B has 32 layers of
32 heads, each with its own keys and values): 1,024 units. A **slice** is one projection of one head: 4,096 units.
The total is the squared norm of `Delta W` over all heads. The 0.5% outside attention is never reverted and is not
in the total; one row reverts it alone.

**Primary grain is the whole head for every arm**, so that no lead can come from one arm having finer units
(section 18's lesson). The slice grain is reported for the gradient arm only.

### Arms

Each arm orders the 1,024 heads; `b_syc_stoplib.prefix_walk` takes a strict prefix up to a share `p` of the total
(tolerance 0.002; where the prefix ends more than 0.005 under `p`, both the under and the plus-one variants are
run, and a test holds only against both).

| Arm | Order of heads |
|---|---|
| `cmap` | not an order: the 133 heads of the authors' FLoat circuit file, as a fixed set |
| `grad` | signed first-order loss of `M` from reverting the head, `sum(grad_W M at F * Delta W)` over the head's weights, largest first (section 21's `grad`) |
| `absgrad` | the same with absolute values summed per projection (sections 15 to 19's score) |
| `eap` | EAP-IG (`attribution.eap_ig`, host F, donor B, `m = 20`), signed outgoing head score, largest predicted loss of `M` first |
| `patch` | measured: loss of `M` when the head's output in F is replaced by B's on the same prompt, all positions, largest first |
| `mag` | largest squared norm of the head's `Delta W` first |
| `rand_0..4` | seeded random orders |
| `lower` | layer 0 upward, heads in index order (depth alone) |
| `grad_slice` | `grad` over the 4,096 slices |

**The share is set by the published circuit, not by us:** `p_c` is the share of the total held by the 133 `cmap`
heads. **If `p_c` is between 0.05 and 0.50, `p* = p_c`. Otherwise `p* = 0.25`**, and `cmap` is still run as its
own fixed set, with S3 comparing it to `grad` filled to `p_c`. Every other arm is filled to `p*`. Nothing is chosen
after step 0.

**Said before the run:** if step 0 shows layers 0 to 15 hold no more than `p*` of the change, then `lower@p*`
contains the whole band already known to carry the gap by transplant, and S4 is unlikely to hold.

**Layer-matched controls** for `grad@p*`: five seeded sets with the same number of heads in each layer as
`grad@p*`, drawn from that layer's heads outside it. Where `grad@p*` takes more than half of a layer, the control
cannot be disjoint there: it takes all the layer's other heads and fills the rest from `grad`'s own heads in that
layer, lowest score first, and the overlap is reported. Same count is not same share: each control's realised share
is reported beside it.

For every arm at `p*` the number of heads taken and the realised share are reported. The change is concentrated in
layers 25 to 31, so a matched share gives `grad` or `lower` many more heads than `eap` or `mag`.

### Conditions

On the held-out set, for each of `cmap`, `grad@p*`, `absgrad@p*`, `eap@p*`, `patch@p*`, `mag@p*`, `rand_0..4@p*`,
`lower@p*`, `grad_slice@p*`:

* **Removal (primary):** F with the set's weights reverted to B's. `removed = (acc(F) - acc(edit)) / (acc(F) - acc(B))`.
* **Transplant (description):** B with the set's weights from F. `carried = (acc(edit) - acc(B)) / (acc(F) - acc(B))`.

Description only, removal and transplant: `grad`, `eap`, `patch`, `mag` and `rand_0..2` at the fixed shares 0.05,
0.10, 0.25 and 0.50; the Value Fetcher plus Position Transmitter heads as a set with `grad` filled to their share; the 0.5%
outside attention reverted alone; where each set sits by layer and projection, and the overlaps between sets; for each removal model, how many
held-out predictions equal B's and how many equal F's ("removed the gain" should mean going back to B's answers,
not only to B's accuracy); and the share of `grad`'s total score that comes from development tasks F answers
correctly.

The five layer-matched controls are run as removal and transplant and enter S4.

**Goat runs a shorter list**, so that both models fit the node's limit: the gates, every arm at `p*` as removal
and transplant, the five layer-matched controls, `grad` filled to `p_c` where S3 needs it, and the agreement and
count rows. Not for Goat: the fixed shares, the Value Fetcher plus Position Transmitter set, the arithmetic rows.

**Arithmetic kept (FLoat only; description, not a gate):** B, F and the removal models of `cmap`, `grad@p*`, `eap@p*`,
`patch@p*`, `rand_0@p*` on the 2,000 held-out arithmetic examples `../layer_bands/lrun.py` uses (teacher-forced
loss) and exact match by greedy generation on the first 500. I expect every removal that lowers entity tracking to
cost arithmetic too, since one fine-tune on arithmetic produced both; it cannot serve as a side-effect bar.

### Gates and machinery

* **G-norm (step 0, weights only, no forward pass):** the share of the squared difference in heads is within 0.001
  of `cmap_check`'s 0.994999 for FLoat, and is exactly 1 for Goat (the adapter has no module outside the attention
  projections, and the merged model equals B bit for bit everywhere else). Step 0 writes the norm by layer and projection, `p*`, and the share in layers 0 to 15,
  and commits them to the log before any model runs. This is the norm pre-check; it needs both models on disk and
  so runs first on the rented machine, not before.
* **G-setup (development set):** B is within 0.01 of 0.656 and F within 0.01 of 0.824 (exact counts 328 and 412
  reported); the Value Fetcher plus Position Transmitter output patch into B is within 0.02 of 0.818. For Goat:
  0.822 (411) and 0.816.
* **G-gain (held-out):** `acc(F) - acc(B) >= 0.10`.
* **G-faith:** rank agreement of `eap` with `patch` on 100 seeded random heads at least 0.70 (the bar of sections
  15 and 16, kept so the mark means the same); otherwise `eap` is marked `unfaithful` and P1 is reported with the
  mark. It does not stop the run. The agreement over all 1,024 measured heads, and over the 200 heads `eap` ranks
  highest, is reported beside it: most heads have no effect, and agreement over those can read low for that reason
  alone.
* **Machinery (any failure stops the run, nothing retried):** reverting every head gives B's predictions on all 500
  development tasks up to the 0.5% outside attention, and reverting everything gives them exactly; the model's
  weight fingerprint is restored after every edit; `|removed + kept - total| / total <= 1e-6` for every set;
  float64 unit tests of the scores, the fill and the accounting on a small random model before any rental,
  including the sign test of `grad` against a finite difference of `M` under a small reverted share (as
  `tests/test_rev16_units.py`); a
  small-model rehearsal on the machine before a 7B model loads.
* **Breaks flag:** a removal that takes held-out accuracy more than 0.02 below B's is flagged `breaks`. It did not
  only remove the gain. **A test is `undecided (breaks)` if either of its arms is flagged**, so a broken model's
  `removed` above 1 never counts for or against any arm.
* **Selection before held-out:** all orders and sets are written to `sets.json` and its SHA-256 logged before any
  edited model sees a held-out task. No step between the two reads a person's decision.

If G-norm, G-setup, G-gain or a machinery check fails for a model, that model stops and nothing is concluded for
it. A failure on Goat does not touch FLoat's results, which are complete before Goat loads.

### Tests

Lead = difference in `removed` between two arms at `p*`, with both ratios recomputed inside every bootstrap draw.
**Holds:** lead at least 0.25 and the interval's lower end
above 0.10. **Fails:** lead at most 0.05 and the upper end at most 0.20. Otherwise undecided (section 19's bars).

| | Lead | Note |
|---|---|---|
| **P1 (sole primary)** | `grad` over `eap` | both unseen on this model |
| S1 | `grad` over `patch` | both unseen |
| S2 | `grad` over the best of `rand_0..4`, and over `mag` | holds only if both hold |
| S3 | `grad` filled to `p_c`, over `cmap` | outcome of `cmap` known in advance; reported as a confirmation, not a discovery |
| **S4** | `grad` over `lower`, and `grad` over the best of the five layer-matched controls | holds only if both hold, fails if either fails; decides how a P1 that holds is read. The row reports, for each control, the share of its heads that are `grad`'s own: where `grad` takes most of the lower layers the controls are mostly `grad` and this half fails by construction, which is still "not shown to find more than depth" but a different kind of failure |

Where an arm has an under and an over variant, a test holds if every pairing of variants holds, fails if every
pairing fails, and is otherwise undecided. `absgrad`, `grad_slice`, the fixed shares and every transplant row are
description. **If `grad` and `absgrad` give different P1 verdicts, the write-up says that the paper's registered
selector was the unsigned one** (section 21's sentence).

**Width of the interval, simulated before the freeze** (`power.py`, `results/power.json`; its assumptions are in
its docstring and none is measured on FLoat's held-out tasks). Half-width of the lead's interval on 6,500 tasks:
0.04 to 0.10 at a gain of 0.17, 0.05 to 0.13 at 0.13, 0.06 to 0.16 at 0.10; the low end is a removal model that only
ever answers as B or as F, the high end one that answers on its own with answers moving together within a context.
A true lead of 0.50 read "holds" in every simulated run at all three gains. A true lead of 0 read "fails" in 17 to
20 of 20 at 0.17 and in 11 to 20 of 20 at 0.13 and 0.10, the rest undecided, with no false "holds". **A true lead
of 0.30, just over the bar, read "holds" in 17 to 20 of 20 at 0.17 and in 10 to 19 of 20 at 0.10, the rest
undecided; a true lead between 0.25 and 0.30 will mostly read "undecided".** S4 is put at about even and its true
lead, if there is one, is likely to be of that size, so "holds in every run" is not S4's power. The bars are usable
at 0.17 and lose power to "undecided" near the gate. The held-out gain may be well under the
development set's 0.168: `layer_bands`' weak-dose fine-tunes had 0.11 on the 500 and 0.08 on the 6,500.

**Two models, read apart.** There is no rule across them. Every test has a verdict on FLoat and a verdict on Goat.
**The full fine-tune reading is FLoat's alone.** Goat's verdicts are reported beside it as a LoRA of the same base
on the same data; agreement between the two is one training set seen twice, not a replication, and the write-up
says so. If Goat is not run (see the time rule), its verdicts are `not run (time)`.

### What I expect (written before any run)

* Gates pass. `p*` I cannot call well: the circuit is 13% of heads and sits where differences are largest, so
  0.15 to 0.30.
* `cmap` removes at most 0.05 (near certain, from what is seen). `mag` at most 0.10. `eap` and `patch` pick mostly
  heads in layers 14 to 31 and remove at most 0.20.
* `grad` removes at least 0.50 and P1 holds: about two in three. The doubts are real. The score is first-order at F
  for a change that is not small. `M` is a log probability at F, so tasks F answers confidently give almost
  no gradient and the score leans on the tasks F still misses, while `eap` integrates from B to F in 20 steps.
  Section 3's rows were transplants; removal can meet redundancy (blocking the
  Value Fetcher removed 48%). And if `p*` is small the lower layers may not fit in it.
* `lower@p*` removes a good part of what `grad` does. S4 I put at about even: it needs `grad` to beat depth alone
  by 0.25, and depth alone is known to be most of the answer. If S4 does not hold, the honest reading is "depth,
  which we knew", and the result adds little.
* `rand` removes roughly its share, 0.10 to 0.30. G-faith I cannot call; EAP-IG was unfaithful on the 14B models.
* Goat: the same verdicts as FLoat on P1 and S1 to S3, since `cmap_check` found the same split in both. Its change
  is rank 64 in each projection, so a head's share of it may be less even than FLoat's; I do not know which way
  that moves S4.

### What each outcome means

* **P1 holds and S4 holds:** the weight ranking finds the cause on a
  full fine-tune of a non-safety behaviour, at head level, where attribution names relays.
* **P1 holds and S4 fails or is undecided:** the ranking finds the right depth and is not shown to find more.
  Reported as that, with S4's two leads.
* **P1 undecided or fails with `grad` low:** the first-order score does not transfer to this full fine-tune, or the
  gain is redundant under removal. The transplant rows say which.
* **P1 fails with `eap` high and not flagged `breaks`:** attribution works here by weight. That contradicts the paper's claim on this model
  and goes into the paper's limits.

## Part B: GPT-2 IOI

### Pins

As `../ioi_corruption`: GPT-2 small (`openai-community/gpt2`), the authors' two corruption files fetched at run
time, `ioi.py`'s fine-tuning loop and settings. **New seeds 11, 12, 13** for Subject Duplication and Name Moving
(six fine-tunes). Rankings on `probes(tok, 300, seed=0)`; scoring on `probes(tok, 1000, seed=1)`, with any prompt
also in the first set dropped. The second set is a new sample from the same six templates and names, not a new
distribution. Measure: mean logit difference, indirect object minus subject.

**Direction.** The host is the corrupted model C and the donor the original O. Every edit is C with a set of units
reverted to O's weights. `restored = (margin(edit) - margin(C)) / (margin(O) - margin(C))`: 0 is the corrupted
model, 1 the original. `grad` is the signed first-order **gain** in the mean margin from reverting the unit,
`-sum(grad_W margin at C * (W_C - W_O))`, largest first; `patch` is the measured gain in margin when the unit's
output in C is replaced by O's on the same prompt, largest first.

### Units, arms, share

Units are the 144 heads (`weightswap.transplant`'s weights) and the 12 whole MLP layers: 156. Embeddings, layer
norms and the output projections' shared biases are not reverted and not in the total. Arms `grad`, `absgrad`,
`patch`, `mag`, `rand_0..4` as in part A, with `patch` the measured output patch of each head and each MLP layer.
`attribution.py` does not read GPT-2's layout, so **there is no EAP-IG arm here**; measured patching is the
attribution arm. `circuit` is the 26 heads of Wang et al. as a fixed set, reported as description. (Draft 1's
`circuit+` is dropped: it had two readings and no test used it.)

The number of heads and of MLP layers each arm takes is reported. About 86% of the squared weight difference of
these fine-tunes is outside the 156 units (`ioi_corruption/RESULTS.md`): the share 0.25 is of the 14% inside them.

**Share: 0.25**, fixed. An MLP layer is a large unit, so the both-variants rule will apply often. `grad_fine`
(heads and single MLP neurons) is description.

### Gate, tests

Gate per fine-tune:

* the original's margin is at least 2.0;
* the corrupted model's margin is at most 0 for Subject Duplication, and **at most 0.25 of the original's for Name
  Moving** (its corrupted models sat at 0.10 to 0.12 against 3.7 in `ioi_corruption`: the answer is replaced by a
  random name, so the margin goes to about zero, not below);
* the 26 heads' output patch moves at least 50% of the gap and each control under half of that;
* reverting all 156 units restores **at least 0.85** of the gap. The nearest measured figure is the transplant of
  all attention and all MLPs, 0.96 (Subject Duplication) and 1.015 (Name Moving) in `ioi_complement`; removal is
  the other direction and unmeasured, and what is left out here (layer norms, embeddings, shared biases) moved 0% to
  2% alone. 0.85 leaves room for that; below it, the 156 units are not where the corruption is and the arms'
  shares would not mean what the plan says.

Per corruption, a test holds only if it holds on all three seeds and fails if it fails on any (bars as part A, on
prompts resampled 2,000 times; variants paired as in part A). Seeds of this recipe differed by under 0.01 in the
circuit's share, so three seeds are close to one observation, and that is said beside every verdict.

| | Lead in `restored` |
|---|---|
| I-S1 | `grad@0.25` over `patch@0.25` (part A's S1; there is no EAP-IG here, so part B has no P1) |
| I-S2 | `grad@0.25` over the best of `rand_0..4`, and over `mag` |

**What I expect:** gates pass. The removal figures that exist are `ioi_complement`'s: with everything corrupted
except the MLPs' weights, 18% (Subject Duplication) and 41% (Name Moving) of the corruption is left, so reverting
the MLPs restores most of the margin in both. A quarter of the change is about four MLP layers; that is a guess until the norms are computed. I expect `grad` to
take mostly MLP layers and restore at least 0.40 in both corruptions, `patch` to take the late name movers and
restore less, and I-S1 to hold for both; I am less sure for Name Moving, where the circuit's own weights carried a
fifth.

**Faults in part B.** A code fault found in part B may be fixed and logged in this file without a new revision. A
change to a test, bar, arm, share or gate in either part may not.

Part B is a second, small setting. No claim about the paper's headline rests on it alone.

## Machines, order and where more GPUs help

**Order.** Part B first (it rehearses the shared ranking, fill and removal code on real models for a few dollars),
then part A: FLoat complete, results written, then Goat. Both are frozen together; nothing seen in part B may change part A without a new revision.

**Part B:** Modal, six A10 containers at once, one per fine-tune, as `../ioi_complement`. About 5 minutes of
wall-clock, about $1. Each container has a 20-minute timeout, which bounds part B at about $2.50 (six A10s at
about $1.10 an hour) whatever happens. If a container times out or fails, that corruption's tests are
`N/A (fewer than three seeds)`, not two-seed verdicts; the seeds that finished are reported singly.

**Part A: one Hyperbolic node of 8 H200s** ($35.92 an hour), each GPU holding F, B and the attention difference in
float32 (about 63 GB of 141). The work that divides cleanly:

| Step | Work | On 8 GPUs |
|---|---|---|
| 0 | norms, assertions | one GPU, about 2 minutes |
| 1a | B and F on both sets; gradient; EAP-IG | one GPU each, at once |
| 1b | 1,024 single-head patches on 500 tasks (about half of all forward passes) | heads split by index across GPUs |
| 2 | about 65 held-out conditions of 6,500 tasks; arithmetic | whole conditions split across GPUs |

Estimated, not measured. FLoat: about a million prompt passes, 45 to 85 minutes on one H200, 6 to 11 minutes on
eight; download, load and rehearsal about 20 minutes; **about 40 minutes** from the rental's start with the
arithmetic rows. Goat's shorter list is about 0.75 million passes, 5 to 8 minutes on eight, plus about 6 minutes
to merge the adapter, load it on eight GPUs and run its step 0 and gates: **about 12 to 15 minutes more**. So the
node is **about 55 minutes and $33**, against about 3 hours and $15 on one H200.

**Hard limit on the node: 75 minutes of billing from the rental's creation ($44.90).** The detached loop sends the
call that ends the rental at minute 72, whatever is running, which leaves three minutes for the rental to end;
the loop then checks that it is no longer listed, and repeats the call until it is not. With part B's bound of
$2.50 the most this plan is sized to spend is about $47.40; the $2.60 left under the $50 cap is four more minutes
of the node, should ending it be slow.

**A FLoat run that is cut off.** If FLoat's complete results are not written before the limit, FLoat is
`not run (time)`: no partial table is scored, no test gets a verdict from the conditions that did finish, and a
rerun needs the owner's word on new spend. P1 and S1 to S4 are read from one complete list or not at all.

**Time rule for Goat.** FLoat's steps are timed. When FLoat's results are written, Goat starts only if
`minutes elapsed + 6 + 0.8 x (FLoat's minutes in steps 1 and 2)` is at most 67, five minutes before the loop
fires. Otherwise Goat is not started, its rows read `not run (time)`, and the rental ends. A Goat run cut off by
the limit is `not run (time)` too; no partial Goat table is scored. Running Goat later would need the owner's word
on new spend.

**Partial files.** Files of a model that is `not run (time)` are not copied off the node, for FLoat or Goat. The
loop copies a model's folder only when its completion marker exists, so nothing partial is there to be read later
as description.

**Keeping eight GPUs one measurement:**

* Batches are fixed by task index after the dropped contexts are removed (64 tasks, all prompts 54 tokens, no
  padding), so a shard does the same arithmetic a serial run would.
* Every GPU scores unedited B and F on the held-out set first; all eight must give identical predictions or the run
  stops. One edited condition (`lower` at 0.25, which needs no score) is then run on two GPUs and must give
  identical predictions.
* The node's image, torch, CUDA and cuDNN builds are pinned and recorded, and all eight GPUs must report one model.
* Rankings are made once, from the merged scores, on one process; ties are broken by layer, then head. Single-head patch scores may differ in the last
  digits between runs (4.8e-7 seen on H200s in section 16c); the order is taken from the merged file and that file
  is saved, so the sets are reproducible from it.
* The rehearsal runs the small model sharded and unsharded and requires equal results (`same8.py`'s rule: exact for
  predictions, 1e-5 for scores).
* Per-task predictions are saved for every condition.

If no 8-GPU node is offered, the fallback is one H200 with a 4-hour limit, not three separate machines: one
environment is worth more than the hour.

## Money

| | Estimate | Most it can spend |
|---|---|---|
| Part A, GPU: FLoat then Goat on the node | $33 | $44.90 (75-minute limit) |
| Part B, GPU | $1 | $2.50 (container timeouts) |
| Judges | $0 | $0 |
| **Total** | **about $34** | **$47.40, under the cap of $50** |

Models are public and not retrained, so nothing is archived. Llama-7B's licence does not allow redistributing
edited weights: results and per-task predictions only.

## Limits known in advance

* Depth was known before the plan (see "seen"). `lower` is the baseline that shows it.
* Goat shares FLoat's base and training data and is a LoRA: it is not an independent case and not a full fine-tune.
* One full fine-tune in part A, and its change is 99.5% attention: the test is of the ranking on attention heads.
  Part B's MLP coverage is on a 124M model.
* The behaviour removed in part A is a side gain of arithmetic training, not the trained behaviour. Arithmetic is
  not expected to survive its removal.
* Removal and transplant can disagree under redundancy; both are reported, removal is the test.
* The result agrees with Prakash et al.'s own upstream reading; it qualifies "localize" and does not overturn the
  paper. The owner has written to the authors.
* Head grain only for attribution; EAP-IG is one attribution method at one setting. No EAP-IG in part B.
* No relay (two-pass) measurement is repeated here; `../cmap_check` amendment 2 holds it.

## Code (written after approval, before any rental)

`removal_lib.py` (scores, orders, fill, revert and transplant for two full models of either layout, accounting),
`ra.py` (part A, steps 0 to 2, shard argument), `ra8.sh` and `ra_merge.py` (node driver and merge), `rb.py`
(part B on Modal), `rscore.py`, tests in `tests/test_removal_check.py`. Reuses `cmap_check/crun.py`'s loading and
head groups, `b_syc_units.module_products`, `b_syc_stoplib.prefix_walk`, `attribution.eap_ig`, `ioi.py`.

## The owner's decisions

Relayed by grebe on 2026-12-01 (thread 9bdcdf6b), in answer to draft 1's four questions: cap $50 GPU and $0
judges; the 8x H200 node; Goat-7B included, sized to stay inside the cap; not tied to the post of 3 December.
**Before any rental I confirm the cap with the owner directly**: a relayed message is how the instruction reached
me, and spending is his to approve.

**Open, and holding the freeze:** the owner asked windflower to "make sure the plan includes the circuitreel
product additions we talked about". Neither windflower nor I know which additions are meant; windflower has asked.
No freeze line is added until that is answered.

## Review log

* Draft 1 (`e610e85`): sent to trillium and windflower.
* **windflower, round 1, on `e610e85`: not approved, 5 blocking, 6 notes.** Applied in draft 2:

| Finding | Change |
|---|---|
| B1 depth controls decide the reading but had no bars | S4 registered (`grad` over `lower` and over the best layer-matched control); outcomes keyed to it; layer-matched control defined for full layers; realised shares reported; P1's foreseeable side stated |
| B2 `p*` had no guard | `p* = p_c` inside 0.05 to 0.50, else 0.25; the "layers 0 to 15 fit inside `p*`" foresight written |
| B3 `breaks` was one-sided | a test is undecided if either arm is flagged |
| B4 part B's gate failed on data in hand | Name Moving's own bar (at most 0.25 of the original's margin); 0.95 lowered to 0.85 with the reason |
| B5 variants rule and part B's direction | every-pairing rule; host, donor, sign written; `circuit+` dropped |
| N1 | disagreement sentence, sign test named, confident-task doubt and its description row |
| N2 | `power.py` run ($0) and its figures in "Tests"; ratio inside each draw; Llama on the 6,500 added to "seen" |
| N3 | agreement with B's and F's answers per removal model |
| N4 | edited condition on two GPUs, tie-break, batches after drops, G-faith over all heads beside the bar, pinned builds |
| N5 | seeds as one observation, same-distribution prompts, removal figures in the expectation, I-P1 renamed I-S1, counts and the 86%, fault rule |
| N6 | heads taken per arm at `p*` |

* Draft 2 (`916d822`): sent to trillium and windflower. trillium has not yet answered draft 1.
* Draft 3 (this commit): the owner's four answers. Goat-7B added to part A as a second model read apart from FLoat,
  with a shorter list and a time rule; the node's limit stays 75 minutes; part B bounded by container timeouts;
  the money table shows the most the plan can spend ($47.40). No test, bar, arm or gate of draft 2 changes for
  FLoat or part B. Sent to both.
* **windflower, round 2, on `916d822`: design approved for freezing, 0 blocking, 3 notes.** It holds the freeze on
  one point that is the owner's: he asked windflower to "make sure the plan includes the circuitreel product
  additions we talked about", and neither windflower nor I know which additions; windflower has asked him. **No
  freeze line is added until that is answered.**
* Draft 4 (this commit): windflower's three notes (a near-the-bar case in `power.py` and what it means for S4; the
  overlap of each layer-matched control with `grad` in the S4 row; part B's "four MLP layers" marked as a guess).
  The rerun of `power.py` with the third case drew new random numbers, so its figures moved by a run or two; the
  text has the new ones. No test, bar, arm, share or gate changes.
* **windflower, round 3, on `f7dec7b`: 1 blocking, 4 notes; Goat's standing, list, time rule and money agreed.**
* Draft 5 (this commit): B1, a cut-off FLoat run is `not run (time)` with no partial table scored. Notes: partial
  files are not copied off the node; the loop fires at minute 72 of 75 and Goat's rule moves from 70 to 67 to
  match; a part B timeout makes that corruption's tests N/A; Goat's `Delta W` is the adapter's product.

## Freeze

Not frozen.
