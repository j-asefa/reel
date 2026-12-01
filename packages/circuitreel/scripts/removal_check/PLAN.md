# Weight ranking against attribution on fine-tunes we did not train: FLoat-7B, Goat-7B and GPT-2 IOI

**Frozen 2026-12-01 (see "Freeze" at the end). Written by antelope; design approved by trillium and windflower at
`679b8f5`; cap confirmed by the owner. Nothing was rented, downloaded, trained or loaded before the freeze.**

The owner's words, relayed by grebe (thread 9bdcdf6b): "Get antelope to draft the registration plan using multiple
GPUs where we can to speed it up." The choice of models follows my assessment in the same thread: FLoat-7B first,
GPT-2 IOI second, no new training recipe.

The owner's answers to draft 1's four decisions, relayed by grebe in the same thread and not yet heard by me from
the owner directly at the time (he has since confirmed the cap to me himself; see "Freeze"): the cap is **$50 GPU, $0 judges**; part A runs on the **8x H200 node**; **Goat-7B is included**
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

* Llama-7B's accuracy on tasks 500 to 6,999 was measured in `../layer_bands` (B3; 0.681 on 929 contexts), with
  that study's own LoRA fine-tunes. FLoat was not run there.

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
* **Precision: float32 for every measurement in both parts**: the models, the gradient, EAP-IG, every patch and
  every scored condition. Nothing is measured under half precision. **For each fine-tune the gate numbers are also
  printed once under bf16 autocast beside the float32 ones** (part A: B's and the fine-tune's accuracy on both
  sets and the Value Fetcher plus Position Transmitter patch; part B: the original's and the corrupted model's margins). They are reported and are never a gate.
  Revision 16's full fine-tunes flipped in float32 only; `cmap_check` ran FLoat in float32, so this is a
  safeguard, not a known problem.
* **What is saved for reuse:** for every ranking, the signed score of every unit (and the unsigned one where the
  ranking has both: `grad` and `absgrad`), every unit's squared norm, and each ranked set's members and realised
  share, in the result files, for both parts and both grains of part A. A later command can then reuse the
  outputs without a re-run.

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
| `cmap` | not an order: the fixed set of heads `crun.head_groups("float")` returns, deduplicated (the three DCM `0.01.txt` lists for Value Fetcher 60, Position Transmitter 13 and Position Detector 22, and the circuit file's Structure Reader 38). The raw sum (133) and the unique count are both reported; `p_c` uses the unique set. Goat: the same from `crun.head_groups("goat")` (raw sum 128) |
| `grad` | signed first-order loss of `M` from reverting the head: `+sum(grad_W M at F * Delta W)` over the head's weights, largest first (section 21's `grad`) |
| `absgrad` | `sum over the head's four projections p of abs(sum(grad_{p,h} M * Delta W_{p,h}))`: the absolute value of each projection's product, summed (section 21's `absgrad`, at module level, not elementwise), largest first |
| `eap` | EAP-IG (`attribution.eap_ig(F, B)`, `m = 20`, development tasks in batches of 32). Its `out_head` is the predicted change of `M` towards the donor, negative where B's output lowers `M`; heads are ordered by `-out_head.mean(0)`, largest first |
| `patch` | measured: `attribution.output_patch(F, B)` for each head alone, all positions; ordered by `-effect.mean(0)`, largest first |
| `mag` | largest squared norm of the head's `Delta W` first |
| `rand_0..4` | seeded random orders |
| `lower` | layer 0 upward, heads in index order (depth alone) |
| `grad_slice` | `grad` over the 4,096 slices |

**`eap` and `patch` do not measure the same thing, by construction.** `output_patch` replaces the input of
`o_proj`, so the patched head writes `W_o(F) a(B)`: this is the authors' cross-model patch and `cmap_check`'s.
`eap_ig` scores the head's contribution with the donor's own output weights, `W_o(B) a(B)`, so it also sees the
change in `o_proj`. On FLoat the output projections alone carry 29% of the gap by transplant (0.704 against
0.656), so the two can disagree for that reason even where the integration is exact. G-faith is read with this
beside it, and the 100 seeded heads are also patched in contribution space (`W_o(B) a(B)` written to the stream) so
that one of the agreements reported is like for like.

Ties in any order are broken by layer, then head, ascending (then projection in the order q, k, v, o for
`grad_slice`).

**The share is set by the published circuit, not by us:** `p_c` is the share of the total held by the unique `cmap`
heads. **If `p_c` is between 0.05 and 0.50, `p* = p_c`. Otherwise `p* = 0.25`** (every verdict reached there is labelled "at the fallback share 0.25, not the
circuit's share"), and `cmap` is still run as its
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

Description only, removal and transplant: `grad`, `eap`, `patch`, `mag`, `lower` and `rand_0..2` at the fixed shares 0.05,
0.10, 0.25 and 0.50; the Value Fetcher plus Position Transmitter heads as a set with `grad` filled to their share; the 0.5%
outside attention reverted alone; where each set sits by layer and projection, and the overlaps between sets; for each removal model, how many
held-out predictions equal B's and how many equal F's ("removed the gain" should mean going back to B's answers,
not only to B's accuracy); the share of `grad`'s total score that comes from development tasks F answers
correctly; the leads `absgrad` over `eap` and `grad` over `absgrad` with their intervals; and for every condition
the share of held-out tasks whose top token is not one of the prompt's seven objects, which shows a model that has
lost the task and not only the gain.

`lower` is in the fixed shares because `p*` may exceed the whole share of layers 0 to 15, where `grad` against
`lower` at `p*` says little; the smaller shares keep a comparison inside the band.

The five layer-matched controls are run as removal and transplant and enter S4.

**Goat runs a shorter list**, so that both models fit the node's limit: the gates, every arm at `p*` as removal
and transplant, the five layer-matched controls, `grad` filled to `p_c` where S3 needs it, and the agreement and
count rows. Not for Goat: the fixed shares, the Value Fetcher plus Position Transmitter set, the arithmetic rows.

**Arithmetic kept (FLoat only; description, not a gate):** B, F and the removal models of `cmap`, `grad@p*`, `eap@p*`,
`patch@p*`, `rand_0@p*` on the 2,000 held-out arithmetic examples `../layer_bands/lrun.py` uses, by teacher-forced
loss on the outputs only, with the data's Hub revision pinned at the freeze. (Draft 1's exact match by generation
is dropped: Goat's outputs hold intermediate steps, and a parser would be one more thing to pin for a row that
gates nothing.) I expect every removal that lowers entity tracking to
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
  mark. It does not stop the run. **G-cut:** `eap_ig`'s `cut_error` on the development set is under 0.02 (sections
  15 and 16's bar), or `eap` is marked `cut` and reported with the mark; `abs(M(B) - donor_final)` is logged, since
  the 0.5% of FLoat's change outside attention may touch the final norm or the unembedding, which `eap_ig` reads as
  the host's. The agreement over all 1,024 measured heads, and over the 200 heads `eap` ranks
  highest, is reported beside it: most heads have no effect, and agreement over those can read low for that reason
  alone.
* **Machinery (any failure stops the run, nothing retried):** F with all 1,024 heads reverted gives, on all 500
  development tasks, exactly the predicted tokens of B with F's outside-attention parameters transplanted in (the
  two are the same weights reached from either side; for Goat, where nothing differs outside attention, G with all
  heads reverted gives exactly B's); F with every parameter reverted gives exactly B's; the
  model's weight fingerprint is restored after every edit, on every GPU; `|removed + kept - total| / total <= 1e-6` for every set;
  float64 unit tests of the scores, the fill and the accounting on a small random model before any rental,
  including the sign test of `grad` against a finite difference of `M` under a small reverted share (as
  `tests/test_rev16_units.py`); a
  small-model rehearsal on the machine before a 7B model loads.
* **Sign checks on the comparison arms (a stop).** `grad`'s sign is tested against a finite difference before any
  rental; a reversed `eap` or `patch` order would instead remove the heads that matter least and hand `grad` the
  test, and G-faith would only mark it. So, on the small rehearsal model and again on the development set, before
  any held-out condition: (a) the head `patch` ranks first has a measured loss of `M` above zero when patched
  alone; (b) the top tenth of `eap`'s order has a larger mean measured loss of `M` than its bottom tenth, by the
  single-head patches already measured. Part B has (a) with its `+effect`: the unit `patch` ranks first
  has a measured gain in margin above zero. It has no `eap`, so no (b); whether `grad`'s top tenth of units has a
  larger mean measured gain than its bottom tenth is reported and is not a stop, since `grad` is tested by the
  finite difference. If (a) or (b) fails
  the model stops and nothing is concluded for it; the write-up says a sign check failed, not that an arm lost.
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
| S2 | `grad` over the best of `rand_0..4`, and over `mag` | holds only if both hold, fails if either fails |
| S3 | `grad` filled to `p_c`, over `cmap` | outcome of `cmap` known in advance; reported as a confirmation, not a discovery |
| **S4** | `grad` over `lower`, and `grad` over the best of the five layer-matched controls | holds only if both hold, fails if either fails; decides how a P1 that holds is read. The row reports, for each control, the share of its heads that are `grad`'s own: where `grad` takes most of the lower layers the controls are mostly `grad` and this half fails by construction, which is still "not shown to find more than depth" but a different kind of failure |

Where an arm has an under and an over variant, a test holds if every pairing of variants holds, fails if every
pairing fails, and is otherwise undecided. "The best of" a group of controls is the largest `removed` over every
variant of every member (section 21's rule), **among the members not flagged `breaks`**; flagged members are
reported and left out, so a control that wrecks the model cannot be the bar `grad` has to beat. If every member of
a group is flagged, that half of the test is `undecided (breaks)`. Taking the best over more variants makes S2 and
S4 harder for `grad`; the write-up says how many variants each best was taken over. The same holds for part B's controls. The bootstrap recomputes numerator and denominator in every draw, in
both parts. `absgrad`, `grad_slice`, the fixed shares and every transplant row are
description. **`grad` is section 21's signed score, not the unsigned selector of sections 15 to 19. If `grad` and
`absgrad` give different P1 verdicts, the write-up says that the paper's registered selector was the unsigned one**
and that the result belongs to the signed score (section 21's sentence). Signed is primary here because an
arithmetic fine-tune has heads whose change hurts entity tracking (the Position Detector heads' weights moved
Llama by -0.026 in `cmap_check`), and an unsigned score would take those too.

**This is a registered test on a model already characterised, not a blind one**, and is to be described so.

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

**Direction (the sign is the reverse of part A's, so it is written out).** The host is the corrupted model C and
the donor the original O. Every edit is C with a set of units
reverted to O's weights. `restored = (margin(edit) - margin(C)) / (margin(O) - margin(C))`: 0 is the corrupted
model, 1 the original. `grad` is the signed first-order **gain** in the mean margin from reverting the unit,
`-sum(grad_W margin at C * (W_C - W_O))`, largest first; `absgrad` is the sum over the unit's weight tensors of
the absolute value of each tensor's product; `patch` is the measured gain in margin, `+effect`, when the unit's
output in C is replaced by O's on the same prompt at all positions, largest first. A head's output is its slice of
the input of `attn.c_proj` (as `ioi.py` patches it); an MLP layer's output is the output of `block.mlp`.

### Units, arms, share

Units are the 144 heads (`weightswap.transplant`'s weights) and the 12 whole MLP layers: 156. Embeddings, layer
norms and the two biases a layer shares (`attn.c_proj.bias` and `mlp.c_proj.bias`, as `weightswap` leaves them
out) are not reverted and not in the total, so the 156-unit total equals `grad_fine`'s. Arms `grad`, `absgrad`,
`patch`, `mag`, `rand_0..4`, signed as in "Direction" above, with `patch` the measured output patch of each head
and each MLP layer.
`attribution.py` does not read GPT-2's layout, so **there is no EAP-IG arm here**; measured patching is the
attribution arm. `circuit` is the 26 heads of Wang et al. as a fixed set, reported as description. (Draft 1's
`circuit+` is dropped: it had two readings and no test used it.)

The number of heads and of MLP layers each arm takes is reported. About 86% of the squared weight difference of
these fine-tunes is outside the 156 units (`ioi_corruption/RESULTS.md`): the share 0.25 is of the 14% inside them.

**Share: 0.25**, fixed. The 12 MLP layers hold about 71% of the 156-unit total in the earlier seeds, about 6%
each, so nearly every arm will have an under and an over variant and the every-pairing rule is conservative
against `grad`. Description: `grad_fine` (heads and single MLP neurons), and every arm at a share of 0.50, so that
Subject Duplication still gives a readout if a quarter restores little for every arm. The number of scoring
prompts dropped as duplicates of the ranking set is recorded.

### Gate, tests

Gate per fine-tune, on the ranking prompts (`seed=0`) as `ioi_corruption` did, except the last item, which is on
the scoring prompts; both sets' margins are reported:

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
| I-S2 | `grad@0.25` over the best of `rand_0..4`, and over `mag` (holds only if both hold, fails if either fails) |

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
| 1a | parity: unedited B and F on the held-out set on every GPU; then B and F on the development set, the gradient, EAP-IG | all eight; then one GPU each, at once |
| 1b | 1,024 single-head patches on 500 tasks (about half of all forward passes) | heads split by index across GPUs |
| 2 | about 105 held-out conditions of 6,500 tasks for FLoat (26 at `p*`, 64 at the fixed shares, 10 layer-matched, 5 others, plus over variants), about 40 for Goat; arithmetic | whole conditions split across GPUs |

Estimated, not measured. FLoat: about 1.3 million prompt passes, 55 to 110 minutes on one H200, 7 to 14 minutes
on eight; download, load and rehearsal about 20 minutes; **about 43 minutes** from the rental's start with the
arithmetic rows. Goat's shorter list is about 0.86 million passes, 5 to 9 minutes on eight, plus about 6 minutes
to merge the adapter, load it on eight GPUs and run its step 0 and gates: **about 13 to 16 minutes more**. So the
node is **about 58 minutes and $35**, against about 3.5 hours and $17 on one H200. At the slow end of the estimate
FLoat ends near minute 45 and the time rule below still lets Goat start (45 + 6 + 0.8 x 14 = 62).

**Hard limit on the node: 75 minutes of billing from the rental's creation ($44.90).** The detached loop sends the
call that ends the rental at minute 72, whatever is running, which leaves three minutes for the rental to end;
the loop then checks that it is no longer listed, and repeats the call until it is not. With part B's bound of
$2.50 the most this plan is sized to spend is about $47.40; the $2.60 left under the $50 cap is four more minutes
of the node, should ending it be slow.

**A FLoat run that is cut off.** If FLoat's complete results are not written before the limit, FLoat is
`not run (time)`: no partial table is scored, no test gets a verdict from the conditions that did finish, and a
rerun needs the owner's word on new spend. P1 and S1 to S4 are read from one complete list or not at all.

**Time rule for Goat.** "Minutes elapsed" is counted from the rental's creation, the clock the loop's limit uses,
not from the script's start. FLoat's results are copied off the node as soon as its completion marker exists and
before Goat loads, so a limit that falls during Goat cannot lose them. FLoat's steps are timed. When FLoat's results are written, Goat starts only if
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
  stops; identity is of the predicted token ids, task by task. One edited condition (`lower` at 0.25, which needs no score) is then run on two GPUs and must give
  identical predictions.
* The node's image, torch, CUDA and cuDNN builds are pinned and recorded, and all eight GPUs must report one model.
* Rankings are made once, from the merged scores, on one process; ties are broken by layer, then head. Single-head patch scores may differ in the last
  digits between runs (4.8e-7 seen on H200s in section 16c); the order is taken from the merged file and that file
  is saved, so the sets are reproducible from it.
* The rehearsal runs the small model sharded and unsharded and requires equal results (`same8.py`'s rule: exact for
  predictions, 1e-5 for scores).
* Per-task predictions are saved for every condition.

If no 8-GPU node is offered, the fallback is one H200 with a 4-hour limit ($19.68), not three separate machines:
one environment is worth more than the hour. On it the end call goes at minute 232 and Goat starts only if
`minutes elapsed + 20 + 0.8 x (FLoat's minutes in steps 1 and 2)` is at most 220.

## Money

| | Estimate | Most it can spend |
|---|---|---|
| Part A, GPU: FLoat then Goat on the node | $35 | $44.90 (75-minute limit) |
| Part B, GPU | $1 | $2.50 (container timeouts) |
| Judges | $0 | $0 |
| **Total** | **about $36** | **$47.40, under the cap of $50** |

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
* There is no outside benign benchmark here (the emergent-misalignment arms had MMLU and GSM8K). The `breaks`
  flag, the off-object rate and the arithmetic loss are what stand in for one.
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
The owner confirmed the cap to me directly on 2026-12-01: "The GPU cap is approved."

**Answered:** the owner had asked windflower to "make sure the plan includes the circuitreel product additions we
talked about". windflower put the list to him with the view that none needs building here, and two pins; his
answer, relayed by windflower: "Yes tell antelope that". The pins are in "Pins" (precision; what is saved).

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
* Draft 5 (`39f9564`): B1, a cut-off FLoat run is `not run (time)` with no partial table scored. Notes: partial
  files are not copied off the node; the loop fires at minute 72 of 75 and Goat's rule moves from 70 to 67 to
  match; a part B timeout makes that corruption's tests N/A; Goat's `Delta W` is the adapter's product.

* **trillium, round 1, on `e610e85` (received after draft 5): needs changes, 5 blocking, 6 notes.** Mapped onto
  draft 5 and applied in draft 6:

| Finding | State |
|---|---|
| B1 part B gates | Name Moving's bar and the lower all-units bar were in draft 2 (0.85, with the reason). New: which prompt set each gate item uses |
| B2 signs, `absgrad`, `eap` against `patch`, G-cut | part A's signs and `eap`/`patch` orders written as formulas; `absgrad` pinned at module level; the input-space and contribution-space difference stated, with a like-for-like agreement on the 100 heads; G-cut added. Part B's signs were in draft 2 |
| B3 `p*` guard, `cmap` set | `cmap` pinned as `crun.head_groups`' deduplicated set. **Guard: not as trillium asked.** trillium asked for N/A outside 0.05 to 0.50; windflower asked for a fallback share of 0.25 so the run is not wasted. Draft 6 keeps the fallback: no choice is left after step 0 either way, and 0.25 is a share fixed in advance |
| B4 decision rules | every-pairing rule, two-sided `breaks` and the ratio in each draw were in drafts 2 and 5. New: "best of" over every variant; S2 and I-S2 fail if either half fails |
| B5 machinery identity, part B pins | the all-heads identity written as an equality of predicted tokens; both shared biases named; hook points pinned; `circuit` description only (`circuit+` dropped in draft 2) |
| N1 | `lower` at the fixed shares |
| N2 | Llama's 0.681 on the held-out set in "seen" |
| N3 | signed-score disclosure, `absgrad` over `eap` and `grad` over `absgrad` reported |
| N4 | off-object rate; no outside benign benchmark in the limits; arithmetic by teacher-forced loss only, generation dropped |
| N5 | parity step in the table, token-id identity, tie-breaks, EAP-IG in batches of 32, fingerprints on every GPU, condition count corrected to about 105 and the estimate raised to $36 |
| N6 | part B at 0.50 as description; dropped prompts counted |

* Draft 6 (`7b0a114`): sent to trillium and windflower. For windflower the changes since `39f9564` are the "New"
  entries above; no bar changes; one arm's row (`lower` at fixed shares) and one mark (G-cut) are added.

* **windflower, round 4, on `39f9564`: design approved, 0 blocking, 0 notes** (drafts 3 to 5). Its hold on the
  owner's product-additions answer stands.
* **trillium, round 2, on `916d822`: five short residuals, then ready to approve; S4 accepted as enough to register
  P1; the `p*` fallback to 0.25 accepted** (so the reviewers no longer differ on it). All five residuals and its
  notes N1, N4, N5 and N6 were already in draft 6 except two points, applied in draft 7.
* Draft 7 (`463f8ac`): "best of" a control group is taken among members not flagged `breaks`, and a group with
  every member flagged makes that half undecided; part B's arms say "signed as in Direction" in place of "as in
  part A". Sent to both.

* **windflower, at the owner's word ("Yes tell antelope that"): the product-additions hold is lifted.** windflower
  listed the product additions for the owner and said none needs building into this plan, which measures finished
  models; it asked for two pins. Neither was written out before, though float32 for the models and `M` was.
* Draft 8 (`68abdae`): the two pins, in part A's "Pins" and applying to both parts: float32 for every
  measurement with the gate numbers printed once under bf16 autocast, reported and never a gate; the signed (and
  where there is one, unsigned) score of every unit, the norms and each ranked set's share saved in the result
  files. No test, bar, arm, share or gate changes. Sent to both. "Open, and holding the freeze" above is answered
  by this entry.

* **trillium, round 3, on `f7dec7b`: Goat's standing and the time rule agreed**; the five residuals repeated (in
  since drafts 6 and 7) and two operational pins added.
* Draft 9 (`4cb4580`): the clock for "minutes elapsed" is the rental's creation; FLoat's results are copied off
  the node before Goat loads; the one-H200 fallback has its own end call and Goat rule; `cmap` and the machinery
  identity say what they are for Goat. No test, bar, arm, share or gate changes. Sent to both.

* **windflower, round 5, on `7b0a114`: 1 blocking, 2 notes, and the owner's two pins repeated** (those were in
  draft 8).
* Draft 10 (`679b8f5`, with the wording commit before it): B1, sign checks on `eap` and `patch` as a machinery stop, on the rehearsal model and the
  development set, with part B's counterpart; the bf16 printout includes the Value Fetcher plus Position
  Transmitter patch; verdicts at the fallback share are labelled as such; the write-up gives the number of variants
  each "best of" was taken over. No test, bar, arm or share changes; one machinery stop is added. Sent to both.

* **trillium, on `679b8f5`: design approved for freezing, 0 blocking.** Scope: the design of this file and
  `power.py`, not code, cap or spend. Two points for the code, recorded here and pinned when the code is written:
  the "tenth" in the sign checks is at least one head on the small rehearsal model; part B has no `breaks` flag, so
  "best of" there is the largest `restored` over every variant.
* **windflower, on `679b8f5`: design approved for freezing, 0 blocking, 0 notes**, covering drafts 6 to 10.

## Freeze

**Frozen on 2026-12-01 at the design of `679b8f5`.** This commit changes only the header, the review log and this
section; every test, bar, arm, share, gate and rule is as both reviewers approved it.

* trillium: approved for freezing at `679b8f5`.
* windflower: approved for freezing at `679b8f5`.
* The owner, to me directly: "The GPU cap is approved." The cap is $50 of GPU and $0 of judges; the 8x H200 node,
  Goat-7B's inclusion and the timing came through grebe and are recorded under "The owner's decisions".

From here a change to a test, bar, arm, share, gate or rule needs a new revision reviewed by both. What the code
pins that this text left open is written in a section below this one before any rental, and is not a revision.

Next, in order: the code and its tests (no rental); part B on Modal; part A on the node.

## What the code pins that the text above left open (written by antelope before any rental; not reviewed; not a revision)

### Both parts

* `removal_lib.py` holds the units, norms, scores, fills, reverts, controls and sign checks; `rscore.py` holds the
  verdict rules. Both are tested on small random models in float64 (`tests/test_removal_check.py`): the signed
  product against what reverting a small change does (to 2%, part A's sign and part B's), the identity "all heads
  reverted equals the donor with the host's other parameters", exact restoration, the fill, the every-pairing rule,
  "best of" among unflagged controls, the three-seed rule.
* `absgrad` sums the absolute product per **parameter tensor** of the unit. For a Llama head that is its four
  projections, as the plan says. For a GPT-2 head it is three tensors (`c_attn.weight`, which holds queries, keys and
  values together, `c_attn.bias`, and the attention `c_proj.weight`); for a GPT-2 MLP layer `c_fc.weight`,
  `c_fc.bias` and `c_proj.weight`.
* The "tenth" in the sign checks is `max(1, n // 10)` units (trillium's note).
* Random orders are a seeded shuffle of the sorted unit list.

### Part B (`rb.py`, `rb_core.py`, `rscore_b.py`)

* Modal image as `../ioi_complement`: torch 2.14.1 (cu130), transformers 5.17.0, GPU `A10`, container timeout 1,200
  seconds. `modal run rb.py --smoke` (one small fine-tune) is the rehearsal.
* Scoring prompts: `probes(tok, 1000, seed=1)` with any prompt whose text is in the ranking set dropped.
* The gate's five control groups have the same number of heads in each layer as the circuit and none of its heads,
  drawn with the fine-tune's seed (as `ioi_complement`). The circuit's output patch for the gate is C's outputs put
  into O, as `ioi_corruption` measured it.
* The gradient is of the mean margin over the ranking prompts, in batches of 64 prompts of one length.
* Head patches use `ioi.patched_margins(C, O, ..., "output")` one head at a time; MLP patches replace the output of
  `block.mlp` at every position.
* Random orders use seed `1000 x fine-tune seed + i`.
* Part B has no `breaks` flag, so "best of" is the largest `restored` over every variant (trillium's note). The gate
  includes sign check (a). A fine-tune that fails its gate does not count as a seed, so its corruption's tests are
  `N/A (fewer than three seeds)`.
* Saved per fine-tune: per-prompt margins of O and C on both sets and of every condition, every unit's `grad`,
  `absgrad`, `patch` and squared norm, every set's members and share (for `grad_fine`, scores and norms by layer and
  the sets' counts, not 36,864 names), the bf16 printout.

### Part A (`ra.py`, `ra_run.sh`, `ra_node.sh`, `ra_same.py`, `ra_loop.py`, `ra_go.sh`, `rscore_a.py`)

* **Processes.** `ra.py ... norm` is step 0 (weights only). It runs while the worker processes load their models;
  a worker runs no forward pass until `norms.json` exists. One worker a GPU: unedited B and F on the held-out set
  (parity), its share of step 1, a wait for the sets, its share of the conditions. Worker 0 runs the
  development-set gates, the machinery identities, the bf16 printout, the gradient and, for FLoat, the arithmetic
  rows; worker 1 runs EAP-IG and the 100 contribution-space patches; workers 2 to 7 share the single-head patches by
  head index; workers 1 to 7 share the held-out conditions by position in the list. EAP-IG halves its batch if it
  runs out of memory (its scores are per prompt, so the batch does not change them); the batch used is saved. `ra.py ... sets`
  (no GPU) reads the gates and scores, runs the sign checks, writes `sets.json` and its SHA-256; a worker checks the
  hash of the file it ran from. `ra.py ... finish` merges and writes `COMPLETE`.
* **A stop.** G-norm, G-setup, G-gain, any machinery identity, a parity mismatch, GPUs of more than one model, or a
  failed sign check writes `STOP` with the reason before any held-out condition; the model ends there.
* **Batches.** 64 tasks by index for every prediction, patch and gradient pass; 32 for EAP-IG; 8 for the Value
  Fetcher plus Position Transmitter patch of G-setup, as the authors ran it and `cmap_check` reproduced it.
* **G-setup's patch** is `cmap_check`'s: the heads' outputs at the last position, from the fine-tune into B.
* **Rank agreement** (G-faith) is Spearman's, on 100 heads drawn with seed `20261201`; random orders use seeds
  `20261201 + i`; the layer-matched controls use the same seed.
* **Layer-matched controls and S4.** Five controls are drawn for each variant of `grad@p*`. Each variant is compared
  with the best of its own five (among those not flagged `breaks`); the every-pairing rule is then over `grad`'s
  variants.
* **The share of `grad`'s score from tasks F answers correctly** is the sum over heads of the signed score computed
  from those tasks alone (with the same 1/500), over the sum from all tasks; the two parts add up exactly.
* **G-cut** uses the mean of `cut_error` over batches weighted by batch size; the largest batch value is saved too.
* **The outside-attention row** (FLoat) moves every parameter that is not an attention projection.
* **Lower half.** "Layers 0 to 15" in step 0's foresight line is the lower half of the layers.
* **Goat's products** are computed in step 0 and by worker 0 only (the other workers compute no score or norm);
  step 0 asserts that the merged weight equals base plus the product to 1e-5 on the first and last layers.
* **Arithmetic rows** run on worker 0 after its held-out conditions are written. They are description and gate
  nothing, so a failure in them is recorded as `not_run` with the reason and does not make FLoat incomplete. This is
  a choice the plan's text did not make; it follows section 19's handling of its description-only diagnostic.
* **The rehearsal** on the node runs both models' paths on small random models with one worker and with eight and
  requires `ra_same.py`'s line (identical predictions and sets, scores within 1e-5) before a 7B model loads.
* **Time.** `ra_run.sh` stamps the start of the workers and the end of the merge; FLoat's "minutes in steps 1 and 2"
  is that span rounded up, which includes the workers' model loading (a conservative reading). `0.8 x` is rounded
  up to a whole minute. Minutes elapsed count from the rental's creation as Hyperbolic reports it.
* **The rental's end.** `ra_loop.py`, on the machine that holds the key, copies a model's folder when its
  `COMPLETE` exists, sends the end call at minute 72 or when the node writes `DONE`, and repeats it until the rental
  is not listed. Of a model without `COMPLETE` only its `STOP` file, logs, `norms.json` and `gates.json` are copied
  (to `machine/`), never predictions.
* **Environment.** torch 2.15.0, transformers 5.23.0, peft 0.22.0, datasets 5.2.0 (the pins of `a2driver.sh`);
  `pip freeze`, the CUDA and cuDNN builds and the four Hub revisions are saved with the results.
* **A launch that failed before the node ran anything (2026-12-01, 16:17 to 16:21 UTC).** The first rental
  (`rental-id`) was ended by the launcher after about 3.5 minutes (about $2): SSH refused the node's host key,
  because the address had been rented before and its old key was in this machine's `known_hosts`. Nothing was copied
  to the node and no model was downloaded or loaded. The fix is a known-hosts file of the run's own. Its log is in
  `results/part_a/machine/launch1-host-key/`. The second launch's 75-minute bound still fits the cap:
  $0.70 (part B) + $2 + $44.90 = $47.60.
