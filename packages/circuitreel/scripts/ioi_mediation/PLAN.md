# Do the lower layers' weights act through the name movers? IOI mediation

Written and committed before any run. 26 November 2026. Run on Modal, six A10s in parallel.

## Why

`../ioi_corruption` found two things side by side on GPT-2 small fine-tuned on corrupted indirect-object data. The
heads that write the answer (name movers, backup name movers, negative name movers, all in layers 9 to 11) carry
most of the corruption when their outputs are patched, and almost none of it in their own weights; what weight the
circuit does carry is in earlier heads. I wrote that "what changed is what reaches them" and did not test it.
`../cmap_check` amendment 2 tested the same inference on Llama-7B and found it held as sufficiency and partly as
necessity. This is that test on the IOI case.

## What is run

The fine-tunes of `../ioi_corruption` (its script, data files, prompts and seeds): subject duplication and name
moving, three seeds each, one container per fine-tune.

**The hybrid.** GPT-2 small with the corrupted model's weights in transformer blocks 0 to 8 (attention, MLP and both
layer norms of each block). Blocks 9 to 11, the embeddings and the final layer norm are GPT-2's. So every head in
layers 9 to 11 has GPT-2's own weights. Blocks 0 to 8 are taken whole because in this case the MLPs' weights carry
more than the attention weights.

**The late movers.** The 13 heads of the Wang et al. circuit in layers 9 to 11: three name movers, eight backup
name movers, two negative name movers.

**Measured with `circuitreel swap`** (`weight_swap(..., outputs=True)`), outputs patched at every position as in
`../ioi_corruption`, on its 300 prompts:

* *Carry:* GPT-2 with the late movers' outputs taken from the hybrid, as a share of the hybrid's change in margin.
* *Block:* the hybrid with the late movers' outputs taken from GPT-2, as the share of its change that is undone.
* Both for five control groups: the same number of heads in each of layers 9, 10 and 11, none from the circuit.
  Layer 10 has only six heads outside the circuit and the late movers have six there, so every control holds all
  six; the controls differ in layers 9 and 11 only.

"The hybrid's change" is its mean margin less GPT-2's. "The gap" is the corrupted model's mean margin less GPT-2's.

## The gate

In every seed the hybrid's change is at least 20% of the gap. Otherwise blocks 0 to 8 alone do not carry enough of
the corruption for the question to be asked, and that is the result.

## Tests

Each for subject duplication and for name moving. "At least half" holds at 0.60 or more, fails at 0.40 or less and is
undecided between, as in `../layer_bands`. A test holds only if it holds in all three seeds, fails if it fails in
any, and is otherwise undecided.

| | Holds when |
|---|---|
| M1 carry | GPT-2 with the hybrid's late-mover outputs recovers at least half of the hybrid's change |
| M2 specific | every control group's carry is at most 0.40 of the late movers' carry |
| M3 block | putting GPT-2's late-mover outputs into the hybrid undoes at least half of its change |

**What I expect.** The gate passes: the circuit's weight was in S-inhibition and induction heads, which are in
blocks 5 to 8, and the MLPs matter. M1 and M2 hold for subject duplication. For name moving I expect M1 to hold and
am less sure of M2, because there the late movers' three classes pull in opposite directions (the negative name
movers alone carried −80% by output). M3 I cannot call: on Llama-7B blocking failed, and here the backup name movers
are inside the blocked group, which should make blocking stronger.

## Reported without a prediction

The same carry and block with the fully corrupted model in place of the hybrid; each class of late mover alone;
hybrids with only the attention weights, or only the MLP weights, of blocks 0 to 8; the hybrid with blocks 9 to 11
only; where each hybrid's own margin falls.

## What each outcome means

* M1 and M2 hold: weights below the name movers change what those heads write, and what they write is enough to
  carry the change. The inference in `../ioi_corruption` stands, as sufficiency.
* M3 also holds: those heads are the route. M3 fails: they are one route among several.
* M1 fails: the lower layers' change reaches the answer some other way, and the large output patch of those heads in
  the fully corrupted model has another cause.
* The gate fails: the corruption needs the upper blocks' weights too, and the "upstream" reading is at best partial.

## Limits known in advance

GPT-2 small, one recipe, seeds that share data. The prompts are mine. Outputs are patched at every position; a
last-token version is not run. The controls overlap heavily in layer 10. The authors have not been contacted and
nothing is posted.

## Cost

Six A10 containers for about ten minutes each: about $1.50; limit $5.
