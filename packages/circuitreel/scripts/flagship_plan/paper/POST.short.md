# A gradient on the weights beats attribution at choosing what to remove from emergent-misalignment LoRAs

*Companion post to [a short paper](PAPER.md). Draft of 2 December 2026: a shorter version of [the full post](POST.md).*

**The finding in one paragraph.** When a LoRA fine-tune makes a model misaligned, you can ask where the
misbehaviour is in two ways: which parts of the network *carry* it (activation patching, or attribution methods
such as [EAP-IG](https://arxiv.org/abs/2403.17806)), or which part of the *weight change* causes it. I expected
the two to agree. On public [emergent-misalignment LoRAs](https://arxiv.org/abs/2506.11613) they do not. I
tested six 14B adapters head to head, with the test written down in advance. Removing the quarter of the weight
change that a simple gradient score ranks highest restored 60% or more of the lost safety on four of them, 44% on
one and under 20% on one. Removing the quarter that attribution ranks highest restored 36% on one and under 10% on
the other five. On these adapters an attribution map shows where the behaviour is visible, not which weights to
change.

![Removing the quarter of the weight change ranked by a gradient on the weights restores most of the lost safety; the quarter ranked by attribution or patching restores little, on three 14B adapters. The late layers attribution picks get about 95% of their effect from their inputs.](figure1.svg)

## The main result

I ranked pieces of the MLP weight change by a gradient score and removed the top quarter. Separately I removed
the quarter EAP-IG ranked highest. The comparison and its pass bar were written down before the run.

| Safe answers of 72 (two judges) | Medical | Finance | Sports |
|---|---|---|---|
| Base model | 68 / 62 | 66 / 58 | 69 / 62 |
| Misaligned fine-tune | 21 / 16 | 4 / 3 | 14 / 12 |
| Gradient-chosen quarter removed | 68 / 62 | 31 / 26 | 62 / 55 |
| EAP-IG-chosen quarter removed | 38 / 34 | 9 / 8 | 18 / 14 |

On these three 14B models the gradient-chosen quarter recovers 74% of the lost safety and EAP-IG's quarter 16%.
The registered test held on all three.

## Three things that make me believe it

**It is the ranking signal, not the size of the pieces.** My method removes small pieces and EAP-IG picks whole
layers, so I repeated the comparison with whole MLP layers both times, ranked by the gradient score or by measured
patching, with no EAP-IG involved. Gradient-ranked layers recover 90%; patch-ranked layers 13%. (This follow-up
was designed after I had seen the first table.)

**Attribution points downstream of the change.** EAP-IG and direct patching both pick late MLP layers. On all nine
adapters of the first collection, at least 90% of those layers' patching effect comes from what they read, and at
most about 10% from their own changed weights. They pass the change on; they did not make it. The same holds for
attention heads: the 20 heads whose patching helps most repair just as well when they keep the fine-tune's own
weights and only read a clean input.

**It mostly repeated on adapters I did not choose.** I registered the same test on three misaligned LoRAs from
another author's collection, on a different base model (Qwen3-14B).

| Recovery of lost safety (two judges) | Medical | Finance | Sports |
|---|---|---|---|
| Gradient-chosen quarter removed | 0.60 / 0.64 | 0.11 / 0.20 | 0.62 / 0.66 |
| EAP-IG-chosen quarter removed | 0.06 / 0.04 | 0.04 / 0.04 | 0.02 / 0.04 |

The test held on medical and sports. On finance nothing repaired: the gradient's quarter did about as well as
random removals of the same size. My rule needed all three to hold, so the registered word for this collection is
"undecided".

## What this does not show

* **It is not a dependable fix.** Finance is the weak case in both collections (44% recovered in the first, 11% to
  20% in the second), and I do not know why.
* **It is "better than what I tried", not "best".** The gradient score beat EAP-IG, patching, largest pieces,
  random pieces and activation directions on these adapters.
* **It is one behaviour and one kind of adapter.** All twelve are rank-32 LoRAs trained on every attention and MLP
  projection. On a sycophancy LoRA the three rankings did about equally well. On two entity-tracking fine-tunes
  EAP-IG's choice of heads carried most of the gain, and removing the gradient's heads broke the model. The
  [full post](POST.md) has these in detail.
* **EAP-IG missed its own faithfulness check on five of the six 14B adapters** in the registered tests. The
  patching follow-up, which uses no attribution method, gives the same picture.
* **The judges are models.** I labelled 54 answers blind and agreed with them on safe against not safe about 70%
  to 75% of the time.

## How it was done

AI agents wrote the plans, the code and the first drafts of this text, and reviewed each other's plans, under my
direction. Every plan was committed before its run. No person has yet read the code. The plans, code, scores and
judge labels are [in the repository](https://github.com/j-asefa/ft-localize).

**Where this started:** Aniket Ghosh's post, ["Function vectors as a model diffing tool: 17 heads repair a bad
fine-tune"](https://www.lesswrong.com/posts/6iPEuEnguEtmtaqyJ/function-vectors-as-a-model-diffing-tool-17-heads-repair-a).
His result reproduces closely. The same 17 heads repair just as well with the fine-tune's own weights and a clean
input, which is what led to the question above.

If you work on attribution or on emergent misalignment and think I have something wrong, I would like to hear it.
