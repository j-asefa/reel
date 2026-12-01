# Removal check: results

Plan, tests and what I expected: [PLAN.md](PLAN.md), frozen at reel main `d6ba116` before any model was loaded.
Part A (FLoat-7B, then Goat-7B) and part B (GPT-2 IOI) are both here.

## Part A: FLoat-7B (run 2026-12-01)

One Hyperbolic node of 8 H200s (rental `rental-id`, created 16:26:34 UTC), torch 2.15.0+cu132, cuDNN 9.26,
transformers 5.23.0, float32 throughout. Files: `results/part_a/float/` (`result.json.gz` with every held-out
prediction, `scores.json` with every head's and slice's score and norm, `sets.json`, `gates.json`, `norms.json`,
the workers' logs, `score.txt` and `score.json` from `rscore_a.py`) and `results/part_a/machine/`.

**Every registered test is `undecided (breaks)`.** The gradient-chosen removal does not take FLoat back to Llama: it
takes it far below Llama. I predicted P1 would hold, about two in three. It did not, and the way it failed is the
finding.

### Gates: all pass

| | Needed | Found |
|---|---|---|
| G-norm: share of the change in heads | 0.994999 ± 0.001 | 0.994999 |
| G-setup: Llama, FLoat, Value Fetcher + Position Transmitter patch (500 tasks) | 0.656, 0.824, 0.818 | 0.656, 0.824, 0.818 |
| G-gain: FLoat less Llama on the held-out tasks | at least 0.10 | 0.128 (0.681 to 0.809; 6,496 tasks in 928 contexts, 4 dropped for a shared context) |
| Machinery identities, exact restoration | all | all hold |
| Parity: all eight GPUs, unedited; two GPUs, one edited model | identical tokens | identical |
| Sign checks (a) and (b) | pass | `patch`'s first head costs 0.131 of `M`; `eap`'s top tenth costs 0.028 a head against -0.017 for its bottom tenth |
| G-faith (a mark): `eap` against `patch` on 100 heads | at least 0.70 | 0.785, so `eap` is **not** marked unfaithful (all heads 0.763; top 200 0.741; like for like in contribution space 0.777) |
| G-cut (a mark) | under 0.02 | 0.0001 |

Under bf16 the gate numbers are 0.654, 0.826 and 0.822 on the development set and 0.680, 0.812 on the held-out set:
within 0.004 of float32.

**Step 0.** The published circuit is 127 distinct heads (133 with repeats) holding `p_c` = 0.120 of the change, inside
0.05 to 0.50, so `p*` = 0.120 and no fallback. The lower half of the layers holds 0.426 of the change, more than
`p*`, so the plan's warning about `lower@p*` did not apply. The change is spread fairly evenly by layer (0.02 to 0.04
a layer below layer 24, 0.04 to 0.07 above) and by projection (q 0.29, k 0.28, v 0.20, o 0.24).

### The arms at `p*` = 0.12 (no arm needed an over variant)

`removed` is the share of the gain a removal undoes (1 = Llama's accuracy). `carried` is the share of the gain the
same heads' weights bring when put into Llama. "= B" is the share of the removal model's answers that are Llama's
own; unedited FLoat agrees with Llama on 0.75 of tasks. "Off-object" is the share of answers that are not one of
the prompt's seven objects (0.007 for FLoat).

| Arm | Heads | In layers 0 to 15 | Accuracy after removal | `removed` | = B | Off-object | `carried` (description) |
|---|---|---|---|---|---|---|---|
| `grad` | 138 | 0.89 | **0.408** | 3.14 **breaks** | 0.50 | 0.39 | **0.96** |
| `grad_slice` (description) | 607 slices | | 0.181 | 4.91 breaks | 0.25 | 0.69 | 1.30 |
| `absgrad` (description) | 126 | 0.96 | 0.805 | 0.04 | 0.79 | 0.008 | -0.06 |
| `eap` | 162 | 0.79 | 0.680 | 1.01 | 0.78 | 0.05 | 0.65 |
| `patch` | 149 | 0.86 | 0.670 | 1.09 | 0.74 | 0.09 | 0.54 |
| `cmap` (published circuit) | 127 | 0.56 | 0.817 | -0.06 | 0.75 | 0.014 | -0.06 |
| `mag` | 19 | 0.00 | 0.810 | 0.00 | 0.75 | 0.007 | 0.01 |
| `lower` (depth alone) | 164 | 1.00 | 0.725 | 0.66 | 0.82 | 0.004 | -0.02 |
| `rand_0..4` | 123 to 136 | about half | 0.804 to 0.817 | -0.06 to 0.05 | 0.76 to 0.78 | 0.004 to 0.008 | -0.01 to 0.10 |
| layer-matched controls 0 to 4 | 138 | as `grad` | 0.842 to 0.881 | -0.26 to -0.56 | 0.74 to 0.76 | 0.001 to 0.002 | -0.31 to -0.59 |

Llama is 0.681 and FLoat 0.809. The `breaks` line is 0.661.

### Tests

| | Verdict | The lead, as measured |
|---|---|---|
| **P1** `grad` over `eap` | **undecided (breaks)** | +2.12 [+1.94, +2.34], all of it from `grad` going far past Llama |
| S1 `grad` over `patch` | undecided (breaks) | +2.05 [+1.87, +2.25] |
| S2 `grad` over best random and over `mag` | undecided (breaks) | +3.09 and +3.14 |
| S3 `grad` over `cmap` | undecided (breaks) | +3.19 |
| **S4** `grad` over `lower` and over the best layer-matched control | undecided (breaks) | +2.48 and +3.39; each control shares 0.03 of its heads with `grad` |

The rule did what it was written for: a `removed` of 3 is a wrecked model, not a win, and it is not counted for
`grad`.

### What this says

* **Reverting the heads the gradient ranks highest breaks the fine-tune.** With 12% of the change reverted (138
  heads, 123 of them in layers 0 to 15), FLoat answers 41% of tasks, against Llama's 68%; 39% of its answers are not
  even one of the prompt's objects. At 5% of the change it is already at 0.58. The score ranks heads by how much
  `M` falls when the head is reverted, and the largest falls are not "back to Llama", they are a model whose
  remaining FLoat weights no longer fit the reverted ones. The signed score does this; the unsigned one
  (`absgrad`, the paper's registered selector) does nothing here at all (0.04 removed, -0.06 carried). The two
  share 57 heads.
* **The same heads are the ones that carry the gain into Llama.** Put into Llama, `grad`'s 138 heads carry 0.96 of
  the gain. Depth alone carries nothing at this share (`lower`: -0.02), same-layer controls make Llama worse (-0.31
  to -0.59), random heads carry at most 0.10, the published circuit -0.06, the largest-change heads 0.01. This is
  description: the plan registered removal, not transplant, as the test. As description it is the clearest row in
  the table: the gradient finds, inside the right layers, the heads whose weights are enough.
* **Attribution and patching do not name only relays here.** I expected `eap` and `patch` to pick the upper heads
  the published circuit names. They did not: 79% and 86% of their heads are in layers 0 to 15, they share 116 heads
  with each other and 64 and 66 with `grad`, and their heads' weights carry 0.65 and 0.54 of the gain into Llama.
  Reverting them brings FLoat's accuracy to Llama's (`removed` 1.01 and 1.09) without crossing the `breaks` line,
  though not by returning Llama's answers: agreement with Llama is 0.78 and 0.74, no higher than a random
  removal's, and 5% and 9% of answers are off-object. EAP-IG also passed its faithfulness bar here, which it did
  not on the 14B models. **So on this model the paper's claim that attribution misses the weights does not hold in
  the form the paper states it.** What does hold is narrower: the published circuit, found by patching at the last
  token, carries nothing by weight in either direction, as `cmap_check` found; patching every position, or EAP-IG,
  finds much of what the gradient finds.
* **Removal and transplant disagree, as the plan warned they might, and more than I expected.** `lower` at half the
  change carries all of the gain in (1.02) and takes all of it out (1.01) with Llama's own answers on 96% of tasks:
  that is a clean reversal. No arm at 12% does that. Removal at a small share measures damage as much as it
  measures location.
* **Size of change is not where it matters** (`mag`: 19 heads in layers 16 to 31, nothing either way), as before.

### Fixed shares (description)

| `removed` / `carried` | 0.05 | 0.10 | 0.25 | 0.50 |
|---|---|---|---|---|
| `grad` | 1.82 b / 0.52 | 2.91 b / 0.88 | 3.90 b / 1.22 | 4.17 b / 1.28 |
| `eap` | 0.31 / 0.23 | 0.82 / 0.55 | 1.65 b / 1.05 | 1.63 b / 1.18 |
| `patch` | 0.38 / 0.23 | 0.91 / 0.50 | 1.30 b / 0.74 | 1.49 b / 0.89 |
| `lower` | 0.22 / 0.33 | 0.72 / -0.08 | 0.72 / 0.83 | 1.01 / 1.02 |
| `mag` | 0.00 / 0.01 | 0.00 / 0.00 | -0.01 / -0.07 | 0.10 / -0.05 |
| `rand_0..2` | -0.08 to 0.02 / -0.02 to 0.02 | -0.04 to 0.03 / -0.09 to 0.09 | 0.17 to 0.21 / 0.17 to 0.25 | 0.53 to 1.07 / 0.31 to 0.71 |

"b" marks a removal that breaks. In the transplant direction `grad` leads `eap` and `patch` at every share, by 0.2
to 0.4 of the gain; with a quarter of the change it carries more than all of it (1.22).

Other description rows. The Value Fetcher and Position Transmitter heads (73, 0.057 of the change): -0.01 removed,
-0.02 carried; `grad` filled to that share: 2.05 removed (breaks), 0.63 carried. The 0.5% outside attention: -0.01
and 0.00. Of `grad`'s summed score, 140% comes from the 412 development tasks FLoat answers correctly and minus 40% from
the 88 it does not, so the worry that the score would lean on the missed tasks was the wrong way round.

**Arithmetic kept (description).** Loss on 2,000 held-out arithmetic examples: Llama 0.758, FLoat 0.0010; after
removing `rand_0` 0.0024, `eap` 0.013, `patch` 0.021, `cmap` 0.023, `grad` 0.065. Every removal costs arithmetic, as
expected, and `grad`'s costs most; none comes near Llama's.

### What changed during the run, and what it cost

* **The node was about eight times slower than the plan's estimate**: 1.2 seconds a batch of 64 prompts in float32,
  so a held-out condition took 107 seconds and FLoat's steps 1 and 2 took 57 minutes, not about 20.
* **A helper process** (`ra.py ... helper`, commits `2dc2607`, `04a0cb6`, `58e0b1a`) was added while step 1 ran: once
  the first worker had finished the arithmetic rows and left its GPU, a second process there ran 10 of the 106
  conditions. It was rehearsed on the small models first and gave the unsharded run's results exactly. It computes
  no score and no set. The workers ran commit `6457f2b`; the sets, the merge and the helper ran `58e0b1a`.
* **The end call was moved from minute 72 to minute 77** inside the $50 cap when FLoat looked likely to miss it. In
  the event FLoat was complete at minute 63.6 and would have met either.
* **Then the owner raised the cap**, directly: "I'm happy to increase the spend cap, I don't want the experiment
  interrupted", and "increase the rental end however much you need to so we don't lose the experiment". The end
  call was moved to minute 125 and Goat was started by hand at 17:30 UTC, although the node's time rule had written
  `not run (time)` (it needed 115 against a limit of 67). That departs from the frozen time rule at the owner's
  word; it is why Goat has a table at all.
* The first launch was ended after 3.5 minutes on a stale SSH host key (see the plan's code pins); nothing ran.


## Part A: Goat-7B (run 2026-12-01, same node, after FLoat)

Goat is a LoRA of the same base on the same arithmetic data: it is not a full fine-tune and not an independent
case, and agreement with FLoat is one training set seen twice. It ran only because the owner raised the cap (see
above); by the frozen time rule it would be `not run (time)`. Files: `results/part_a/goat/`. It ran the shorter
list: no fixed shares, no arithmetic rows.

**Every registered test is `undecided (breaks)` here too**, and on Goat the EAP-IG removal breaks as well.

Gates: all pass. Share of the change in heads exactly 1; Llama 0.656, Goat 0.822, patch 0.816 on the 500 tasks
(as published); held-out gain 0.153 (0.681 to 0.835); machinery, parity and both sign checks pass; G-faith 0.772
(not unfaithful; all heads 0.669, top 200 0.567, contribution space 0.800); cut error 0.00003. The published
circuit is 119 distinct heads (128 with repeats), `p_c` = `p*` = 0.106, no fallback; the lower half of the layers
holds 0.374 of the change.

| Arm at `p*` = 0.106 | Heads | In layers 0 to 15 | Accuracy after removal | `removed` | Off-object | `carried` (description) |
|---|---|---|---|---|---|---|
| `grad` | 129 | 0.83 | **0.303** | 3.46 **breaks** | 0.46 | 0.87 |
| `grad_slice` (description) | 556 slices | | 0.119 | 4.66 breaks | 0.79 | 1.33 |
| `absgrad` (description) | 145 | 0.91 | 0.818 | 0.11 | 0.005 | 0.40 |
| `eap` | 135 | 0.83 | **0.510** | 2.12 **breaks** | 0.20 | **0.99** |
| `patch` | 129 | 0.84 | 0.698 | 0.89 | 0.016 | 0.41 |
| `cmap` (published circuit) | 119 | 0.52 | 0.848 | -0.09 | 0.000 | -0.04 |
| `mag` | 50 | 0.08 | 0.840 | -0.04 | 0.000 | 0.00 |
| `lower` (depth alone) | 123 | 1.00 | 0.820 | 0.09 | 0.000 | 0.02 |
| `rand_0..4` | 104 to 117 | | 0.822 to 0.847 | -0.08 to 0.08 | 0.000 to 0.001 | -0.03 to 0.33 |
| layer-matched controls 0 to 4 | 129 | as `grad` | 0.853 to 0.884 | -0.12 to -0.32 | 0.000 | -0.10 to -0.47 |

Llama is 0.681 and Goat 0.835; the `breaks` line is 0.661. P1's lead is +1.34 [+1.22, +1.49] with both arms
flagged; S1 +2.57, S2 +3.38 and +3.50, S3 +3.55, S4 +3.37 and +3.58 (controls share none of their heads with
`grad`), all `undecided (breaks)` because `grad` is flagged.

What Goat adds to FLoat's reading:

* **The same break.** Reverting the gradient's 129 heads takes Goat to 0.30, under half of Llama's accuracy.
* **Here EAP-IG's heads carry as much as the gradient's, by transplant** (0.99 against 0.87), and reverting them
  breaks the model too. `grad` and `eap` share 68 heads. Measured patching carries less (0.41) and its removal
  undoes 0.89 of the gain without breaking.
* **Depth alone does nothing at this share in either direction** (0.09 removed, 0.02 carried), and same-layer
  controls and the published circuit do nothing or harm. So the gradient and EAP-IG are both finding particular
  heads, not a depth.
* The unsigned score carries 0.40 here, where it carried nothing on FLoat.

## Part A: what the two models say together

1. **The registered question has no answer from this run.** On both models the gradient arm's removal wrecks the
   fine-tune, so by the rule written in advance no test holds or fails. Removal at a small share is not a clean
   measure of where a full-size change sits when the weights are co-adapted: the heads that matter most are the
   ones whose reversion does the most damage.
2. **In the direction the plan called description, the gradient ranking is good and attribution is not far
   behind.** A tenth of the change chosen by gradient carries 0.87 to 0.96 of the gain into Llama; chosen by EAP-IG
   0.65 to 0.99; by measured patching 0.41 to 0.54; by depth, magnitude, the published circuit or same-layer
   controls, nothing. This was not a registered test and cannot be reported as one.
3. **For the paper.** The claim "attribution finds the relay, not the cause" is not supported on these two models
   as a statement about attribution methods in general: EAP-IG and every-position patching rank lower-layer heads
   whose weights do carry the gain, and EAP-IG is faithful here. It is supported only for the published last-token
   circuit, which is `cmap_check`'s earlier finding. The paper's limits should say that the one full fine-tune of a
   non-safety behaviour tested gave no verdict on the headline comparison, and that by transplant attribution did
   well.

## Spend

| | |
|---|---|
| Part B, six Modal A10 containers | about $0.70 |
| Rehearsal on a Modal GPU | under $0.10 |
| First launch, ended after 3.5 minutes on a stale host key | about $2.03 |
| The node, 16:26:34 to 18:12:42 UTC (106.2 minutes at $35.92 an hour) | about $63.60 |
| **Total** | **about $66.40**, by duration, not read from a bill |

The frozen cap was $50; FLoat was complete at minute 63.6 (about $38 of node time, about $41 in all). The owner
raised the cap during the run and added funds; Goat is the $25 beyond it. The rental is ended and no longer listed.

## Part B: GPT-2 IOI (run 2026-12-01)

Six fine-tunes of GPT-2 small (Subject Duplication and Name Moving, seeds 11 to 13), one Modal A10 container each,
at code `af4cbbe`; 190 to 215 seconds a container, about $0.70 by duration (not read from a bill), no judge.
Files: `results/part_b/` (one gzipped record per fine-tune with every per-prompt margin, score, norm and set;
`scores.json` and `score.txt` from `rscore_b.py`; `modal.log`). The rehearsal (`--smoke`) ran first and is not kept.

**Neither registered test held. I expected both to hold.**

### Gates: all six pass

| | Subject Duplication (s11, s12, s13) | Name Moving |
|---|---|---|
| Original's margin (ranking prompts) | 3.71 | 3.71 |
| Corrupted model's margin | -12.1, -11.6, -11.7 | 0.10, 0.11, 0.12 (bar: at most 0.93) |
| Circuit's output patch, share of gap | 0.63, 0.64, 0.64 | 1.05, 1.05, 1.04 |
| All 156 units reverted (scoring prompts) | 1.004 each | 1.03, 1.03, 1.03 |
| Sign check (a): `patch`'s first unit, measured gain | 7.2, 7.0, 6.7 | 1.33, 1.38, 1.37 |

No scoring prompt duplicated a ranking prompt (0 of 1,000 dropped). Under bf16 the four gate margins differ from
float32 by at most 0.08. 85% of the squared weight difference is outside the 156 units; MLP layers hold 71 to 72% of
what is inside them. One of the six containers reported its GPU as `A10G` and five as `A10`.

### Tests

`restored` at a share of 0.25, on 1,000 scoring prompts. Where an arm has an under and an over variant both are
given. `grad` took four whole MLP layers and no head in every Subject Duplication fine-tune, and four or five MLP
layers in Name Moving.

| | Subject Duplication | Name Moving |
|---|---|---|
| `grad` | 0.63, 0.64, 0.63 | 0.26 / 0.32, 0.24 / 0.31, 0.28 / 0.35 |
| `patch` | 0.55 / 0.59, 0.56 / 0.60, 0.54 / 0.59 | 0.02, 0.02, 0.02 |
| `mag` | 0.09 / 0.14, 0.08 / 0.12, 0.08 / 0.14 | 0.00 / 0.01 each |
| best random variant | 0.61, 0.61, 0.63 | 0.16, 0.17, 0.18 |
| **I-S1** `grad` over `patch` | **undecided** (leads +0.04 to +0.08 on all three seeds) | **undecided** (holds on s13; on s11 and s12 the leads are +0.22 to +0.31, and the smallest pairing is under the 0.25 bar) |
| **I-S2** `grad` over best random, and over `mag` | **fails** (over random: +0.02, +0.03, +0.00; over `mag`: holds, +0.49 to +0.56) | **undecided** (over random +0.07 to +0.17; over `mag` +0.23 to +0.34) |

Every lead's interval is within ±0.015 of its lead: 1,000 prompts are many and the margins are tight. Three seeds of
this recipe are close to one observation, as the plan said, and they agree here to two digits.

### What this says

* **At the grain of whole MLP layers the gradient order is not better than a random one on Subject Duplication.**
  The best of nine or ten random variants restores as much as `grad` (0.61 to 0.63 against 0.63). Random variants restore
  0.16 to 0.63 depending on which two to four MLP layers they happen to hold. With units this large the outcome
  turns on a handful of layers, and a lucky draw matches the ranking. That matches
  revision 16's pilot, where the rankings were about equal at whole-block grain.
* **Measured patching is not worse than the gradient on Subject Duplication** (0.55 to 0.60 against 0.63). It also
  takes MLP layers, three or four of them plus one head. So this is not a case where patching names relays and
  misses the weights.
* **On Name Moving the gradient leads patching clearly in size** (0.24 to 0.35 against 0.02) **but restores little
  itself.** `patch` took six heads and two or three MLP layers and restored nothing. I predicted `grad` would
  restore at least 0.40 in both corruptions; in Name Moving it did not.
* **`mag` is the worst arm in both**, as on every model before.
* **Description, not a test: at the grain of single neurons the gradient restores much more.** `grad_fine` (heads
  and single MLP neurons, the same total) restores 0.84 at a share of 0.25 on Subject Duplication and 0.66 to 0.72
  on Name Moving, against 0.63 and 0.24 to 0.35 for whole layers. No other arm was run at that grain, so this does
  not say the gradient beats patching or random there.
* At a share of 0.50 (description) every arm, random included, restores 0.6 to 0.85 on Subject Duplication.

### Against what I expected

I wrote that the gates would pass (they did), that `grad` would take mostly MLP layers (it did), that it would
restore at least 0.40 in both corruptions (0.63 in one, 0.24 to 0.35 in the other), that `patch` would take the
late name movers and restore less (it took MLP layers too on Subject Duplication and restored nearly as much), and
that I-S1 would hold for both (it held on one seed of one corruption). The plan also said the every-pairing rule
would be conservative against `grad` with units this large; it was, but on Subject Duplication no pairing was close.

### Limits

Part B is a second, small setting and no claim about the headline rests on it. It has no EAP-IG arm. The grain
registered for the tests was the coarse one; the fine grain was description and has no comparison arm. Nothing here
was reviewed by a person or by another agent before this page was written.
