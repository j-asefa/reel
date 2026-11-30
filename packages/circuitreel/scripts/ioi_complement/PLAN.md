# Does the corruption survive without the circuit's weights? IOI complement

Written and committed before any run. 30 November 2026. Run on Modal, six A10s in parallel.

## Why

`../ioi_corruption` moved the 26 circuit heads' weights from the corrupted model into GPT-2 small and got 9.5% of the
gap (subject duplication) and 20% (name moving). One of the paper's authors asked whether that means the source of
the corruption, at weight level, is the non-circuit components. The earlier runs do not answer it: they moved parts
in *alone*, and parts do not add up. The direct measurement is the other side: move in everything *except* the
circuit's weights. It was never run. Nor was "all attention and all MLPs together", which `../ioi_corruption` says
"must give about 100%" without having measured it.

## What is run

The fine-tunes of `../ioi_corruption` (its script, data files, 300 prompts and seeds): subject duplication and name
moving, three seeds each, one container per fine-tune. No patching; every row is a model with some weights from
GPT-2 and the rest from the corrupted model, and its mean margin as a share of the gap (0 = GPT-2, 1 = corrupted).

A head's weights are what `circuitreel.weightswap.transplant` moves: its query, key and value columns and biases and
its rows of the output projection. The output projection's bias is shared by a layer and belongs to no head.

| Row | Corrupted model's weights in |
|---|---|
| `circuit` | the 26 circuit heads (repeats the earlier 9.5% / 20%) |
| `all_but_circuit` | everything except the 26 circuit heads |
| `all_but_control1..5` | everything except a random group of 26 heads: same layers as the circuit, none from it |
| `all_but_early_circuit`, `all_but_late_circuit` | everything except the 13 circuit heads in layers 0 to 8; in layers 9 to 11 |
| `noncircuit_heads` | the 118 heads outside the circuit, nothing else |
| `circuit_and_mlp` | the 26 circuit heads and all MLPs |
| `attention_and_mlp` | all attention and all MLPs (not layer norms, not embeddings) |
| `all_but_mlp`, `all_but_attention` | everything except all MLPs; except all attention |
| `all_but_circuit_and_mlp` | everything except the circuit heads and the MLPs |
| `everything` | all of it (must be 1) |

## The gate

In every seed `circuit` is within 0.01 of the committed share for that seed
(`../ioi_corruption/results/summary.json`), and `everything` is 1.00. This run uses a newer torch and transformers
than that one; if the fine-tune does not reproduce, the rows are not about the same models.

## Tests

Each for subject duplication and for name moving; holds only if it holds in all three seeds, fails if it fails in
any, otherwise undecided. "At least half" holds at 0.60 or more and fails at 0.40 or less, as in `../ioi_mediation`.

| | Holds when |
|---|---|
| C1 survives | `all_but_circuit` is at least half of the gap: the corruption is mostly there without the circuit's weights |
| C2 still specific | `all_but_circuit` is below every `all_but_control`: leaving the circuit's weights out costs more than leaving out random heads |

The other rows are reported as measured.

**What I expect.** The gate passes (the same fine-tune on this stack matched to 0.002 on 26 November). C1 holds for
both, around 0.8 for subject duplication; I am less sure for name moving, where the circuit's weights alone carried
20%. C2 holds: controls leave about 1.00, the circuit clearly less. `attention_and_mlp` is close to 1. For
`circuit_and_mlp` I expect under 0.6 for subject duplication (27% and 9.5% alone, with some interaction) and over
0.6 for name moving (MLPs alone gave 77%). If C1 fails, the 9.5% understated the circuit's weights and the email to
the authors needs correcting before anything else.

## Limits known in advance

As `../ioi_corruption`: GPT-2 small, one recipe, three seeds sharing data, my prompts, the 26 heads of Wang et al.
A share for "everything except X" is what X's absence costs with all else changed; with the earlier "X alone" rows
it brackets X's part and does not turn it into one number.
