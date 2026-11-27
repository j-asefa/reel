# Does cross-model output patching say where fine-tuning put an improvement? A check on a published result

Written 2026-11-25, before any model was loaded. The owner chose the target and agreed a $30 limit on Hyperbolic.

## Why

Two results in this repository (`scripts/claim_check/RESULTS.md`, `scripts/sycophant_check/RESULTS.md` amendment 4)
found that swapping head **outputs** between a fine-tune and another model can name heads whose **weights** carry
none of the behaviour: the substituted output was computed from the other model's earlier layers. Both were on a
270M model with fine-tunes we made. This asks whether the same happens at full size, on a published result.

## The published result

Prakash, Shaham, Haklay, Belinkov and Bau, "Fine-Tuning Enhances Existing Mechanisms: A Case Study on Entity
Tracking" (ICLR 2024, arXiv 2402.14811; code `Nix07/finetuning`, read at 6d6c098). Llama-7B answers 66% of 500
entity-tracking tasks; two fine-tunes on arithmetic, Goat-7B (LoRA on the attention projections) and FLoat-7B (a
full fine-tune on the same data), answer 82%. Their cross-model activation patching (CMAP) replaces the outputs of
chosen heads in Llama-7B by the same heads' outputs in the fine-tuned model, at one token position per head group,
on the same input. From their notebook (`experiment_3/cmap.ipynb`):

| Heads patched | Goat into Llama | FLoat into Llama |
|---|---|---|
| Full circuit | 0.82 | 0.82 |
| Value Fetcher | 0.82 | 0.82 |
| Position Transmitter | 0.78 | 0.74 |
| Position Detector | 0.62 | 0.56 |
| Structure Reader | 0.65 | 0.65 |

The paper reads this as: "patching Value Fetcher heads can solely improve the performance of Llama-7B to that of
Goat-7B and FLoat-7B." It does not compare weights, and it states no caveat about outputs computed from the other
model's earlier layers. The Value Fetcher heads sit in layers 14 to 31 and are patched at the last token.

This is not a claim that the paper is wrong about what it measured. The question is narrower: does the patching
result locate the improvement in those heads, or does it show what reaches them?

## What is run

One Hyperbolic H100. Models in float32 as the authors loaded them: `huggyllama/llama-7b`, `nikhil07prakash/float-7b`,
and `tiedong/goat-lora-7b` merged into the base. Their tokenizer (`hf-internal-testing/llama-tokenizer`, right
padding), their data file and sampling (the first 500 lines, batches of 8), their metric (the top token at the last
position is the label), their released head lists (the circuit files and the DCM subsets the notebook loads).
`crun.py` reimplements their output patch with forward hooks on `o_proj`; their code is fetched at the pinned commit
for the data and the head lists and is not copied here.

For each fine-tune, with Llama-7B as the host:

1. **Gate.** Llama-7B must score 0.66 and the fine-tune 0.82, each within 0.01, or the run stops: the setup would not
   be theirs.
2. **Their output patch**, for the five rows above.
3. **The same heads by weight** (`circuitreel.weightswap.transplant`): the host runs on its own activations with the
   fine-tune's query, key and value rows and output columns for those heads. Llama-7B's heads each have their own
   keys and values, so a head's weights are all four.
4. **Controls for the Value Fetcher group:** five random groups with the same number of heads in each layer, none of
   them in the fine-tune's circuit, fixed seed. Each is measured both ways: outputs patched at the last token, and
   weights transplanted.
5. **Coarser parts by weight:** all attention weights, and for FLoat everything outside attention. Goat's LoRA
   touches only the attention projections, so there every changed weight belongs to some head.
6. **The reverse direction** for the Value Fetcher group: Llama's heads into the fine-tune, by output and by weight.
7. Where the two models' weights differ at all (`weightswap.changed`).

Accuracy is over 500 tasks, so one task is 0.002 and the gap is about 80 tasks. Each accuracy gets a 95% bootstrap
interval over tasks.

## Tests, per fine-tune (two fine-tunes)

| | Holds when |
|---|---|
| R1 | their Value Fetcher output patch is reproduced: accuracy within 0.02 of 0.82 |
| W1 | the Value Fetcher heads' weights alone recover at least half the gap (accuracy at least base + 0.08) |
| W2 | the full circuit's weights recover at least half the gap |
| C1 | every control group's output patch recovers less than half of what the Value Fetcher output patch recovers |

**What I expect, written before the run:** R1 holds for both. W1 fails for both: these are heads in the upper half
of the network patched at the last token, where an output carries everything the fine-tune changed below. W2 and C1
I cannot call. C1 is the direct test of whether the output patch is specific to the named heads at all.

## What each outcome means

* R1 holds, W1 fails: the patching result shows the improvement arrives through those heads' outputs, and does not
  show that fine-tuning put it in those heads. The paper's sentence needs that qualification, and the coarse rows
  say where the weights that matter are.
* R1 and W1 hold: the published reading survives a stronger measurement. That is a confirmation worth reporting,
  and it means the 270M results do not generalise to this case.
* R1 fails: the setup is not theirs and nothing is concluded.
* C1 fails: random heads' outputs in the same layers do nearly as well, so the output patch does not single out the
  Value Fetcher heads.

## Limits known in advance

One paper, one task, 500 examples, two fine-tunes of one base. The base weights come from a community copy of
Llama-7B (the authors used the original release, and Goat names a copy that is no longer hosted); the gate is what
checks that. A weight transplant tests where the changed weights are; it says nothing about the circuit the paper
describes within either model, which their path-patching results cover and this does not touch.

## Amendment 1 (2026-11-25, after the first run, before any of these rows was measured)

The first run reproduced four of the paper's five output-patching rows to within 0.004 for both fine-tunes, and the
full circuit at 0.818 against 0.82. The Value Fetcher row did not reproduce: 0.792 for FLoat and 0.766 for Goat
against a published 0.82. So R1 failed as written for both, and by the plan nothing may be concluded until that
is understood.

**A possible cause, from the authors' notebook.** It builds the full-circuit patch with
`pos_heads_dict[0] = float_value_fetcher` and then `pos_heads_dict[0] += float_pos_transmitter`. In Python that
extends the Value Fetcher list itself. A Value Fetcher row run after that cell patches both groups at the last
token.

**Added rows, each fine-tune:**

* Value Fetcher plus Position Transmitter, outputs patched at the last token, and the same heads by weight.
* Attention weights by band of four layers, each band alone and cumulatively from layer 0.
* Each projection alone, over all layers: queries, keys, values, outputs.

**Test A1:** the Value Fetcher plus Position Transmitter output patch gives accuracy within 0.02 of 0.82, for both
fine-tunes. If it holds, the published Value Fetcher row is reproduced under the reading that it included the
Position Transmitter heads, the setup is theirs on all five rows, and the first run's weight results stand as
measured. If it fails, the difference on that row stays unexplained and is reported as such; the four rows that
did reproduce still bound how far the setup can be from theirs.

**What I expect:** A1 holds, and the two groups' weights together again move nothing. The bands are reported, not
predicted.

## Amendment 2 (2026-11-26, before any of these rows was measured): do the lower weights act through the named heads?

The first results gave two facts side by side: the fine-tune's attention weights in the lower layers carry the gain,
and the Value Fetcher heads' outputs carry it to the answer. Neither shows that the first causes the second. The
owner asked for that test.

**The hybrid.** Llama-7B with the fine-tune's attention weights in every layer below the first Value Fetcher head
(layers 0 to 13). Every Value Fetcher head in the hybrid has Llama's own weights. In the first run this hybrid
scored 0.782 (FLoat) and 0.800 (Goat) against Llama's 0.656.

**Rows, each fine-tune.** All patches are at the last token, as the paper's Value Fetcher patch is.

* *Block:* the hybrid with the Value Fetcher heads' outputs replaced by their outputs in plain Llama.
* *Carry:* plain Llama with the Value Fetcher heads' outputs taken from the hybrid.
* The same two for five control groups (the first run's: same number of heads per layer, none in the circuit).
* *Output shift:* how much of the fine-tune's change in those heads' outputs the hybrid reproduces, as the
  projection of (hybrid - Llama) on (fine-tune - Llama), summed over heads and tasks. 1.0 is the whole change.
* Reported with them: all of the above for Value Fetcher plus Position Transmitter; for the hybrid of layers 0 to
  15; for each band of four lower layers alone; and block and carry against the fine-tune itself, where the carry
  row must reproduce the first run's 0.792 and 0.766 exactly (it is the same patch computed another way).

**Tests, per fine-tune.** "The hybrid's gain" is its accuracy less Llama's.

| | Holds when |
|---|---|
| K1 carry | plain Llama with the hybrid's Value Fetcher outputs recovers at least half of the hybrid's gain |
| K2 specific | every control group's carry recovers less than half of what the Value Fetcher carry recovers |
| K3 block | blocking the Value Fetcher outputs in the hybrid removes at least half of the hybrid's gain |
| K4 shift | the hybrid reproduces at least half of the fine-tune's change in the Value Fetcher heads' outputs |

**What I expect:** K1, K2 and K4 hold for both. K3 I expect to fail for Goat and to be close for FLoat. The first run
already blocked those outputs in the fine-tunes themselves, and that removed 46% of the gap for FLoat and 14% for
Goat, so other routes carry part of it.

**What each outcome means.**

* K1, K2 and K4 hold: the lower-layer weights change what those heads write, and what they write is enough to
  carry the gain. That is the causal link, in the sense of sufficiency.
* K3 also holds: the heads are the route. K3 fails: they are a route among several.
* K4 fails with K1 holding: the hybrid reaches the same answers by changing those heads' outputs in some other way
  than the fine-tune does, and the comparison with the paper's patch is looser than it looks.
* K1 fails: the lower weights do not act through those heads' outputs at the last token, and the two first-run facts
  are not linked the way I supposed.
