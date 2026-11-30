# IOI complement: results

Plan and predictions: [PLAN.md](PLAN.md), committed before any run (0abadfc). Run on Modal, 30 November 2026: six A10
containers at once, one per fine-tune, about 100 seconds each. Records: [results/](results/). Figures are means of
three seeds with the range across seeds in brackets where it is wider than 0.01.

**The gate passed. Both tests held.** With every weight of the corrupted model except the 26 circuit heads' own,
GPT-2 shows 73% of the subject-duplication corruption and 97% of the name-moving corruption. Leaving the circuit's
weights out still costs more than leaving out random heads. The MLPs' weights are the part the corruption cannot do
without.

A share is the model's mean margin on the 300 prompts as a share of the gap: 0 is GPT-2, 1 is the corrupted model.

## The gate

| | Subject duplication | Name moving |
|---|---|---|
| `circuit`, this run | 0.093, 0.097, 0.096 | 0.198, 0.198, 0.201 |
| `circuit`, committed on 26 November | 0.093, 0.097, 0.096 | 0.198, 0.198, 0.201 |
| `everything` | 1.00 | 1.00 |

`all_but_circuit` was also built from the other side (GPT-2 plus every other piece by name) and gave the same number
to four digits in all six fine-tunes, so the pieces cover the model.

## The tests

| | Subject duplication | Name moving |
|---|---|---|
| C1 survives: everything except the circuit's weights gives at least half of the gap | **held**: 0.73, 0.72, 0.74 | **held**: 0.97, 0.97, 0.97 |
| C2 still specific: that is below every "everything except 26 random heads" | **held**: controls 0.87 to 0.93 | **held**: controls 0.992 to 0.999 |

Against what I expected: C1 at 0.73 for subject duplication where I said about 0.8; name moving, where I was unsure,
held at 0.97. C2 held, but I expected the controls to leave about 1.00 and for subject duplication they leave 0.87
to 0.93: taking 26 random heads' weights out of the corrupted model costs 7% to 13% of the gap. `circuit_and_mlp`
and `attention_and_mlp` came out as expected.

## All rows

| Corrupted model's weights in | Subject duplication | Name moving |
|---|---|---|
| The 26 circuit heads only | 0.095 | 0.199 |
| The 118 other heads only | 0.054 | 0.127 [0.10, 0.15] |
| The circuit heads and all MLPs | 0.49 | 0.94 |
| All attention and all MLPs | 0.96 | 1.015 |
| Everything except the circuit heads | 0.73 | 0.97 |
| Everything except 26 random heads (five groups) | 0.91 [0.87, 0.93] | 0.995 [0.992, 0.999] |
| Everything except the 13 circuit heads of layers 0 to 8 | 0.88 | 0.98 |
| Everything except the 13 circuit heads of layers 9 to 11 | 0.86 | 0.995 |
| Everything except all attention | 0.29 | 0.79 |
| Everything except all MLPs | 0.18 | 0.41 [0.40, 0.42] |
| Everything except the circuit heads and all MLPs | 0.057 | 0.12 [0.10, 0.15] |

## What it shows

* **Most of the corruption is there without the circuit's weights.** 73% for subject duplication, 97% for name
  moving.
* **The circuit's weights count for more than "9.5% alone" suggests, for subject duplication.** Alone they give
  9.5%; their absence costs 27%. Their part is between the two, depending on what else has changed. For name moving
  it is the other way: 20% alone, 3% when absent, so there the rest of the model makes up for them.
* **By absence the circuit is about three times random for subject duplication, not ten.** Its absence costs 27%;
  26 random heads' absence costs 7% to 13%. Alone, the circuit gave 9.5% against 0% to 1.1% for random groups. For
  name moving absence costs 3.2% against 0.1% to 0.8%.
* **For subject duplication the early and the late circuit heads cost about the same when absent** (12% and 14%),
  though the late ones (name movers and their backups) gave next to nothing alone.
* **The MLPs are what the corruption cannot do without.** Without the MLPs' weights 18% (subject duplication) and
  41% (name moving) is left; without the circuit's, 73% and 97%; without both, 6% and 12%.
* **The circuit's heads and the MLPs together are half of it for subject duplication and nearly all of it for name
  moving** (0.49, 0.94). For subject duplication the other half needs the 118 other heads, which alone give 5%.
* **Attention and MLPs together give 96% and 101.5%.** `../ioi_corruption` said they "must give about 100%"
  without measuring it. The remaining few per cent is the layer norms and embeddings, which alone gave nothing.

## What this does to the earlier results

The figures of `../ioi_corruption` stand and repeat exactly. Its sentence "their own weights hold about a tenth of
it" is one end of a range for subject duplication: a tenth alone, a quarter by absence. "The circuit's heads matter
about ten times more than random heads by weight" holds for weights moved in alone, and is about three times when
measured by absence.

To the question "is the source of the corruption, at weight level, the non-circuit components?": for name moving,
nearly (97% without the circuit's weights, and the circuit's weights with the MLPs' give 94%, so either set nearly
does it with the MLPs). For subject duplication, mostly (73%), with the circuit's weights needed for about a quarter.
In both, the part that matters most is the MLPs, which are outside the circuit as the paper defines it.

## Limits

GPT-2 small, one recipe, three seeds that share data and agree to two digits. The prompts are mine; the circuit is
the 26 heads of Wang et al. The five control groups are redrawn per seed and matched by layer. "Everything except X"
and "X alone" bracket a part; neither is its share, and no decomposition that adds up was attempted. Nothing here
says which MLPs or which of the 118 other heads matter. The authors have these figures only if the owner sends them.

## Cost

Six A10 containers for about 100 seconds each, plus a two-container smoke run: about 11 GPU-minutes, about $0.25 at
list price. Estimated from wall-clock, not read from the bill.
