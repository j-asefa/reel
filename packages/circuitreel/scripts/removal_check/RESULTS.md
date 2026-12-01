# Removal check: results

Plan, tests and what I expected: [PLAN.md](PLAN.md), frozen at reel main `d6ba116` before any model was loaded.
Part A (FLoat-7B, Goat-7B) has not run yet. This page has part B.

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
float32 by at most 0.07. 85% of the squared weight difference is outside the 156 units; MLP layers hold 71 to 72% of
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
  The best of nine or ten random variants restores as much as `grad` (0.61 to 0.63 against 0.63). Random sets that
  happen to hold three or four MLP layers restore 0.4 to 0.6 whichever layers they are. The unit is too coarse to
  rank: any quarter of the change that is mostly MLP layers undoes about half of this corruption. That matches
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
