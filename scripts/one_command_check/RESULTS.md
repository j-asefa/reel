# Do the two published checks come out of one command? Results

Plan and criteria: [PLAN.md](PLAN.md), committed before the run (12df4da). Run on Modal, 26 November 2026: one H100
for Llama-7B, one A10 for GPT-2. Records: [results/result.json](results/result.json) (the comparison),
[results/raw.json](results/raw.json) (what each command wrote), [results/controls.json](results/controls.json) (the
follow-up).

**Yes. Every number the two studies committed came out of `circuitreel swap`, run from a shell, to the last digit
given. Four of the five criteria held. The fifth, the controls test, failed, for a reason in the command and not in
the result; fixed and rerun, it holds.**

## The numbers

Each cell is what the command gave; in every cell it equals the committed figure exactly.

**GPT-2 small, subject duplication, seed 1** (`../ioi_corruption`): the 26 circuit heads, share of the gap.

| By weight | By output | By pattern |
|---|---|---|
| 0.093 | 0.6326 | 0.6464 |

**Llama-7B** (`../cmap_check`): accuracy on the paper's 500 tasks. Llama-7B alone 0.656; FLoat 0.824; Goat 0.822.

| Heads, and where their outputs are patched | FLoat, weight | FLoat, output | Goat, weight | Goat, output |
|---|---|---|---|---|
| Value Fetcher, last token | 0.656 | 0.792 | 0.652 | 0.766 |
| Position Transmitter, last token | 0.660 | 0.738 | 0.660 | 0.782 |
| Both together, last token | 0.664 | 0.818 | 0.654 | 0.816 |
| Position Detector, third token from the end | 0.630 | 0.558 | 0.628 | 0.618 |

## The criteria

| | Result |
|---|---|
| O1 IOI: three shares within 0.005 | held: all exact |
| O2 Llama-7B models within 0.006 | held: all exact |
| O3 Llama-7B weights within 0.006 | held: eight of eight exact |
| O4 Llama-7B outputs within 0.006 | held: eight of eight exact |
| O5 every control gains less than half of the Value Fetcher's gain by output | **failed**: one of five over half in each fine-tune (0.080 against 0.136; 0.064 against 0.110) |

I expected O4 to be the uncertain one. It is exact: the recorder's patch, going through 500 prompts in 42 chunks on a
7B model, gives the same 500 answers as the study's hand-written hook.

## Why O5 failed, and the rerun

`swap` drew each control group from heads outside the group being tested, and nowhere else. The study's controls
were drawn outside the paper's whole circuit. Rebuilding the command's groups from its seed, the worst control in
each fine-tune was the one holding the most circuit heads: 5 of 60 for FLoat (two of them Position Transmitter
heads, which carry a great deal at the last token) and 6 of 56 for Goat.

That is a fault in the command's controls, and it is fixed: a control group now never contains a head of any named
group, and `--avoid` takes further heads to keep out. The follow-up was written and committed after seeing O5 fail
(b8f88a9) and before it was run: the Value Fetcher against ten controls with `--avoid` the whole circuit.

| | Value Fetcher gain by output | Ten controls by output | Over half | By weight: Value Fetcher; controls |
|---|---|---|---|---|
| FLoat | +0.136 | −0.050 to +0.026 | 0 of 10 | 0.000; +0.008 to +0.020 |
| Goat | +0.110 | −0.054 to +0.032 | 0 of 10 | −0.004; −0.002 to +0.020 |

So the study's C1 holds on ten groups it did not draw, and its other finding repeats: by weight the Value Fetcher
heads do no better than random heads, and slightly worse.

O5 stays recorded as failed. Two groups are thin evidence that the circuit heads were the whole cause; what the
rerun shows is that with clean controls the test holds.

## What it took

| Command | Wall-clock, with loading both models |
|---|---|
| GPT-2: 26 heads and 3 controls, weights, outputs and patterns, 300 prompts | 17 s |
| Llama-7B, last token: 3 groups and 15 controls, weights and outputs, 500 prompts | 694 s (FLoat), 565 s (Goat) |
| Llama-7B, Position Detector: one group | 128 s |
| Llama-7B, follow-up: one group and 10 controls | 390 s, 375 s |

[occheck.py](occheck.py) is about 240 lines and none of them measures anything: they build the probe file as the study
did, read the authors' head lists, trim Goat's old adapter config, and compare numbers. The measuring that took
`../cmap_check/crun.py` and `../ioi_corruption/ioi.py` about 150 lines of hooks each is the one command.

## Not reproduced, because the command cannot express them

* **The Structure Reader row.** Its patch position differs from prompt to prompt (where the query's box label first
  appeared). `--positions` takes fixed positions.
* **The full-circuit row.** It patches four groups at four different positions in one pass.
* **The study's other rows:** all attention against everything else, attention by layer band, the reverse direction,
  and the mediation test.

## Limits

One seed of the GPT-2 case. The Llama-7B command holds both models on one GPU in float32, about 54 GB. The
environment differed from both studies (another GPU, torch 2.14 against 2.15, transformers 5.17 against 5.23 and
4.57), and nothing moved; that is one observation, not a guarantee. The follow-up's design was chosen after seeing
O5 fail.

## Cost

About 50 minutes of H100 and 5 of A10, roughly $4 at Modal's list price. Estimated from wall-clock, not read from the
bill.
