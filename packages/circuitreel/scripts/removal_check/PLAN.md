# Weight ranking against attribution on fine-tunes we did not train: FLoat-7B and GPT-2 IOI

**Draft 1, 2026-12-01, written by antelope. Not frozen. Nothing is rented, downloaded, trained or loaded before
trillium and windflower both approve the design, the owner agrees the cap, and a freeze line is added at the end.**

The owner's words, relayed by grebe (thread 9bdcdf6b): "Get antelope to draft the registration plan using multiple
GPUs where we can to speed it up." The choice of models follows my assessment in the same thread: FLoat-7B first,
GPT-2 IOI second, no new training recipe.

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
* **GPT-2 small with corrupted IOI** (Chhabra et al.): a full fine-tune where MLP weights carry more than attention
  (`../ioi_corruption`). It covers the MLP side that FLoat cannot, and it rehearses the shared code.

## What has and has not been seen

This is the weak point of the design and is stated first.

**Seen on FLoat-7B** (`../cmap_check/RESULTS.md`, 500 tasks):

* Transplanted into Llama-7B, the published circuit's weights recover 1% of the gap, the Value Fetcher heads' 0%.
  Put back into FLoat, Llama's Value Fetcher weights leave it at 0.824. **So the outcome of the published-circuit
  arm below is in effect known.**
* Attention in layers 0 to 15 carries the whole gap, layers 14 to 31 little; value and output projections matter,
  query and key little; the heads whose weights differ most are in layers 25 to 31. **So where the weights that
  matter sit by depth, and that the size of change points elsewhere, are known.**
* 99.5% of FLoat's squared weight difference is in attention.

**Not seen, and does not exist:** any gradient score, EAP-IG score or single-head patch on FLoat; any removal by a
ranked set; FLoat's accuracy or any intervention on tasks 500 to 6,999; FLoat's weight change by layer (only the ten
largest heads were saved).

**Seen on GPT-2 IOI** (`../ioi_corruption`, `../ioi_complement`, `../ioi_mediation`, seeds 1 to 3): each head alone
by weight, output and pattern; whole parts by weight; the complement rows. This plan trains new seeds and scores on
new prompts, but the recipe and its typical outcome are known.

**What that leaves open.** Whether a gradient ranking finds the weights that matter at a matched share, against
EAP-IG, measured patching, random and magnitude. The depth answer was known before the plan, and the write-up must
say so wherever the result is quoted. A depth-only baseline (`lower`, below) is run so the reader can see how much
of any lead is depth alone.

## Part A: FLoat-7B

### Pins

As `../cmap_check`: `huggyllama/llama-7b` (base, **B**) and `nikhil07prakash/float-7b` (**F**) in float32,
`hf-internal-testing/llama-tokenizer`, the authors' data file and head lists from `Nix07/finetuning` at `6d6c098`
(fetched at run time, not copied), torch 2.15.0, transformers 5.23.0. Hub revisions of both models are recorded and
pinned at the freeze. Metric for accuracy: the top token at the last position is the label.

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

**The share is set by the published circuit, not by us:** `p*` is the share of the total held by the 133 `cmap`
heads. Every other arm is filled to `p*`.

### Conditions

On the held-out set, for each of `cmap`, `grad@p*`, `absgrad@p*`, `eap@p*`, `patch@p*`, `mag@p*`, `rand_0..4@p*`,
`lower@p*`, `grad_slice@p*`:

* **Removal (primary):** F with the set's weights reverted to B's. `removed = (acc(F) - acc(edit)) / (acc(F) - acc(B))`.
* **Transplant (description):** B with the set's weights from F. `carried = (acc(edit) - acc(B)) / (acc(F) - acc(B))`.

Description only, removal and transplant: `grad`, `eap`, `patch`, `mag` and `rand_0..2` at the fixed shares 0.05,
0.10, 0.25 and 0.50; five layer-matched controls for `grad@p*` (the same number of heads in each layer, none of
its heads); the Value Fetcher plus Position Transmitter heads as a set with `grad` filled to their share; the 0.5%
outside attention reverted alone; where each set sits by layer and projection, and the overlaps between sets.

**Arithmetic kept (description, not a gate):** B, F and the removal models of `cmap`, `grad@p*`, `eap@p*`,
`patch@p*`, `rand_0@p*` on the 2,000 held-out arithmetic examples `../layer_bands/lrun.py` uses (teacher-forced
loss) and exact match by greedy generation on the first 500. I expect every removal that lowers entity tracking to
cost arithmetic too, since one fine-tune on arithmetic produced both; it cannot serve as a side-effect bar.

### Gates and machinery

* **G-norm (step 0, weights only, no forward pass):** the share of the squared difference in heads is within 0.001
  of `cmap_check`'s 0.994999. Step 0 writes the norm by layer and projection, `p*`, and the share in layers 0 to 15,
  and commits them to the log before any model runs. This is the norm pre-check; it needs both models on disk and
  so runs first on the rented machine, not before.
* **G-setup (development set):** B is within 0.01 of 0.656 and F within 0.01 of 0.824 (exact counts 328 and 412
  reported); the Value Fetcher plus Position Transmitter output patch into B is within 0.02 of 0.818.
* **G-gain (held-out):** `acc(F) - acc(B) >= 0.10`.
* **G-faith:** rank agreement of `eap` with `patch` on 100 seeded random heads at least 0.70; otherwise `eap` is
  marked `unfaithful` and P1 is reported with the mark (as sections 15 and 16). It does not stop the run.
* **Machinery (any failure stops the run, nothing retried):** reverting every head gives B's predictions on all 500
  development tasks up to the 0.5% outside attention, and reverting everything gives them exactly; the model's
  weight fingerprint is restored after every edit; `|removed + kept - total| / total <= 1e-6` for every set;
  float64 unit tests of the scores, the fill and the accounting on a small random model before any rental; a
  small-model rehearsal on the machine before a 7B model loads.
* **Breaks flag:** a removal that takes held-out accuracy more than 0.02 below B's is flagged `breaks`. It did not
  only remove the gain.
* **Selection before held-out:** all orders and sets are written to `sets.json` and its SHA-256 logged before any
  edited model sees a held-out task. No step between the two reads a person's decision.

If G-norm, G-setup, G-gain or a machinery check fails, the run stops and nothing is concluded.

### Tests

Lead = difference in `removed` between two arms at `p*`. **Holds:** lead at least 0.25 and the interval's lower end
above 0.10. **Fails:** lead at most 0.05 and the upper end at most 0.20. Otherwise undecided (section 19's bars).

| | Lead | Note |
|---|---|---|
| **P1 (sole primary)** | `grad` over `eap` | both unseen on this model |
| S1 | `grad` over `patch` | both unseen |
| S2 | `grad` over the best of `rand_0..4`, and over `mag` | holds only if both hold |
| S3 | `grad` over `cmap` | outcome of `cmap` known in advance; reported as a confirmation, not a discovery |

P1 is `undecided (breaks)` if `grad@p*` is flagged. `absgrad`, `grad_slice`, `lower`, the layer-matched controls,
the fixed shares and every transplant row are description.

**One model.** There is no rule of three: P1 holds, fails or is undecided on FLoat alone, and is reported as one
full fine-tune.

### What I expect (written before any run)

* Gates pass. `p*` I cannot call well: the circuit is 13% of heads and sits where differences are largest, so
  0.15 to 0.30.
* `cmap` removes at most 0.05 (near certain, from what is seen). `mag` at most 0.10. `eap` and `patch` pick mostly
  heads in layers 14 to 31 and remove at most 0.20.
* `grad` removes at least 0.50 and P1 holds: about two in three. The doubts are real. The score is first-order at F
  for a change that is not small. Section 3's rows were transplants; removal can meet redundancy (blocking the
  Value Fetcher removed 48%). And if `p*` is small the lower layers may not fit in it.
* `lower@p*` removes a good part of what `grad` does. If it matches `grad`, the honest reading is "depth, which we
  knew", and the result adds little.
* `rand` removes roughly its share, 0.10 to 0.30. G-faith I cannot call; EAP-IG was unfaithful on the 14B models.

### What each outcome means

* **P1 holds, `grad` well above `lower` and the layer-matched controls:** the weight ranking finds the cause on a
  full fine-tune of a non-safety behaviour, at head level, where attribution names relays.
* **P1 holds, `grad` about equal to `lower`:** the ranking finds the right depth and no more. Reported as that.
* **P1 undecided or fails with `grad` low:** the first-order score does not transfer to this full fine-tune, or the
  gain is redundant under removal. The transplant rows say which.
* **P1 fails with `eap` high:** attribution works here by weight. That contradicts the paper's claim on this model
  and goes into the paper's limits.

## Part B: GPT-2 IOI

### Pins

As `../ioi_corruption`: GPT-2 small (`openai-community/gpt2`), the authors' two corruption files fetched at run
time, `ioi.py`'s fine-tuning loop and settings. **New seeds 11, 12, 13** for Subject Duplication and Name Moving
(six fine-tunes). Rankings on `probes(tok, 300, seed=0)`; scoring on `probes(tok, 1000, seed=1)`, with any prompt
also in the first set dropped. Measure: mean logit difference, indirect object minus subject; "share of the gap" as
in `ioi_corruption`, here for removal (corrupted model with a set reverted; 1 = the original's margin).

### Units, arms, share

Units are the 144 heads (`weightswap.transplant`'s weights) and the 12 whole MLP layers: 156. Embeddings, layer
norms and the output projections' shared biases are not reverted and not in the total. Arms `grad`, `absgrad`,
`patch`, `mag`, `rand_0..4` as in part A, with `patch` the measured output patch of each head and each MLP layer.
`attribution.py` does not read GPT-2's layout, so **there is no EAP-IG arm here**; measured patching is the
attribution arm. `circuit` is the 26 heads of Wang et al. as a fixed set, and `circuit+` is `patch` restricted to
start with those 26.

**Share: 0.25**, fixed. An MLP layer is a large unit, so the both-variants rule will apply often. `grad_fine`
(heads and single MLP neurons) is description.

### Gate, tests

Gate per fine-tune, as `ioi_corruption`: the original's margin at least 2.0, the corrupted model's at most 0, the
26 heads' output patch at least 50% of the gap, each control under half of it; and reverting all 156 units restores
at least 0.95 of the gap.

Per corruption, a test holds only if it holds on all three seeds and fails if it fails on any (bars as part A, on
prompts resampled 2,000 times):

| | Lead in share of the gap restored |
|---|---|
| I-P1 | `grad@0.25` over `patch@0.25` |
| I-S1 | `grad@0.25` over the best of `rand_0..4`, and over `mag` |

**What I expect:** gates pass. I-P1 holds for Name Moving, where MLPs carry 77% by weight and patching names the
late movers. For Subject Duplication I cannot call it: parts interact, no part alone carried more than 27%, and a
quarter of the change may restore little whichever way it is chosen.

Part B is a second, small setting. No claim about the paper's headline rests on it alone.

## Machines, order and where more GPUs help

**Order.** Part B first (it rehearses the shared ranking, fill and removal code on real models for a few dollars),
then part A. Both are frozen together; nothing seen in part B may change part A without a new revision.

**Part B:** Modal, six A10 containers at once, one per fine-tune, as `../ioi_complement`. About 5 minutes of
wall-clock, $2 to $5.

**Part A: one Hyperbolic node of 8 H200s** ($35.92 an hour), each GPU holding F, B and the attention difference in
float32 (about 63 GB of 141). The work that divides cleanly:

| Step | Work | On 8 GPUs |
|---|---|---|
| 0 | norms, assertions | one GPU, about 2 minutes |
| 1a | B and F on both sets; gradient; EAP-IG | one GPU each, at once |
| 1b | 1,024 single-head patches on 500 tasks (about half of all forward passes) | heads split by index across GPUs |
| 2 | about 65 held-out conditions of 6,500 tasks; arithmetic | whole conditions split across GPUs |

Estimated, not measured: about a million prompt passes in all, 45 to 85 minutes on one H200, 6 to 11 minutes on
eight. Download, load and rehearsal are about 20 minutes either way. So **about 40 minutes and $24 on the node
against about 2 hours and $10 on one H200.** More GPUs buy about 80 minutes for about $14. Hard limit on the node:
75 minutes ($45).

**Keeping eight GPUs one measurement:**

* Batches are fixed by task index (64 tasks, all prompts 54 tokens, no padding), so a shard does the same
  arithmetic a serial run would.
* Every GPU scores unedited B and F on the held-out set first; all eight must give identical predictions or the run
  stops.
* Rankings are made once, from the merged scores, on one process. Single-head patch scores may differ in the last
  digits between runs (4.8e-7 seen on H200s in section 16c); the order is taken from the merged file and that file
  is saved, so the sets are reproducible from it.
* The rehearsal runs the small model sharded and unsharded and requires equal results (`same8.py`'s rule: exact for
  predictions, 1e-5 for scores).
* Per-task predictions are saved for every condition.

If no 8-GPU node is offered, the fallback is one H200 with a 4-hour limit, not three separate machines: one
environment is worth more than the hour.

## Money

| | Estimate | Proposed cap |
|---|---|---|
| Part A, GPU | $24 (node) | $45 |
| Part B, GPU | $2 to $5 | $5 |
| Judges | $0 | $0 |
| **Total** | **about $28** | **$50** |

Models are public and not retrained, so nothing is archived. Llama-7B's licence does not allow redistributing
edited weights: results and per-task predictions only.

## Limits known in advance

* Depth was known before the plan (see "seen"). `lower` is the baseline that shows it.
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

## Open decisions for the owner

1. The cap: $50 GPU, $0 judges.
2. The 8-GPU node for part A (about $24, 40 minutes) or one H200 (about $10, 2 hours). The instruction to use
   several GPUs is read as the node.
3. Goat-7B as a second model in part A (a LoRA, so not a full fine-tune; same code; about $8 more on the node).
   Left out unless asked for.
4. Timing against the post of 3 December: this is not rushed to meet it. The post can name it as running.

## Review log

* Draft 1 (this commit): sent to trillium and windflower.

## Freeze

Not frozen.
