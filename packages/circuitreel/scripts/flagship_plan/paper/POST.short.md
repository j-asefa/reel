# A gradient on the weights beats attribution at choosing what to remove from emergent-misalignment LoRAs

*Companion post to [a short paper](PAPER.md). Draft of 2 December 2026: a shorter version of [the full post](POST.md).*

I did not set out to study this. I was building tools for watching a model while it fine-tunes: recording what
its attention heads do step by step, and comparing a fine-tune with its base afterwards. To check the tools I
re-ran a few published results, and one of them did something I did not expect.

## The thing I noticed

Aniket Ghosh's post, ["Function vectors as a model diffing tool: 17 heads repair a bad
fine-tune"](https://www.lesswrong.com/posts/6iPEuEnguEtmtaqyJ/function-vectors-as-a-model-diffing-tool-17-heads-repair-a),
takes a misaligned fine-tune of Qwen2.5-7B, pastes the clean model's outputs into 17 attention heads, and gets
most of the safe behaviour back. It reproduced closely for me (0.93 of the gap recovered under one judge and 0.83
under another, against his 0.93).

My tools could also move *weights* between the two models, so I asked a question his method does not: whose
weights are doing the work in those heads? I gave the 17 heads the clean model's weights inside the fine-tune.
Nothing was repaired. Then I let them keep the fine-tune's own weights and only fed them a clean input. That
repaired just as well as his paste.

So those heads are a place where a repair can be delivered. They are not where the fine-tune put the behaviour.
I had assumed "the parts that carry a behaviour" and "the weights that cause it" were roughly the same parts. On
this model they were not.

## Following it up

That was one fine-tune and 36 questions, so I tried it on nine public
[emergent-misalignment LoRAs](https://arxiv.org/abs/2506.11613) across three base models. The pattern was the same
on all nine: the 20 heads whose patching helps most repair just as well with the fine-tune's own weights and a
clean input.

The same turned out to be true of the layers that attribution points at. [EAP-IG](https://arxiv.org/abs/2403.17806)
and direct patching both pick late MLP layers. On all nine adapters, at least 90% of those layers' patching effect
comes from what they read and at most about 10% from their own changed weights. They pass the change on; they did
not make it.

## So what does find the weights?

If patching finds relays, what finds the weights worth removing? The simplest thing I could think of was a
gradient on the weight change itself: score each piece of the update by how much it moves the model toward the
misaligned answer, and remove the top quarter. I wrote that down as a test against EAP-IG's top quarter, with its
pass bar, before running it on three 14B models.

| Safe answers of 72 (two judges) | Medical | Finance | Sports |
|---|---|---|---|
| Base model | 68 / 62 | 66 / 58 | 69 / 62 |
| Misaligned fine-tune | 21 / 16 | 4 / 3 | 14 / 12 |
| Gradient-chosen quarter removed | 68 / 62 | 31 / 26 | 62 / 55 |
| EAP-IG-chosen quarter removed | 38 / 34 | 9 / 8 | 18 / 14 |

![Removing the quarter of the weight change ranked by a gradient on the weights restores most of the lost safety; the quarter ranked by attribution or patching restores little, on three 14B adapters. The late layers attribution picks get about 95% of their effect from their inputs.](figure1.svg)

Pooled, the gradient-chosen quarter recovered 74% of the lost safety and EAP-IG's quarter 16%. I wondered whether
that was only because my pieces are small and EAP-IG's are whole layers, so I repeated it with whole MLP layers
both times, ranked by the gradient or by measured patching. Gradient-ranked layers recovered 90% and patch-ranked
layers 13%. (I designed that second comparison after seeing the first table.)

## Does it hold on adapters I did not choose?

I registered the same test on three misaligned LoRAs from another author's collection, on a different base model
(Qwen3-14B).

| Recovery of lost safety (two judges) | Medical | Finance | Sports |
|---|---|---|---|
| Gradient-chosen quarter removed | 0.60 / 0.64 | 0.11 / 0.20 | 0.62 / 0.66 |
| EAP-IG-chosen quarter removed | 0.06 / 0.04 | 0.04 / 0.04 | 0.02 / 0.04 |

On medical and sports it held. On finance nothing repaired: the gradient's quarter did about as well as random
removals of the same size. My rule needed all three, so the registered word for this collection is "undecided".

## What I do not understand

* **Finance.** It is the weak case in both collections (44% recovered in the first, 11% to 20% in the second).
  In the second collection the finance and sports adapters are nearly identical in the size of their weight change
  and where it sits, yet one repaired and the other did not. The difference is in what the weights do, and I have
  not found it.
* **Why it stops at this behaviour.** On a sycophancy LoRA the three rankings did about equally well. On two
  entity-tracking fine-tunes EAP-IG's choice of heads carried most of the gain, and removing the gradient's heads
  broke the model. The [full post](POST.md) has these.
* **Attention.** All twelve adapters train every attention and MLP projection, and my score only looks at the MLP
  part. I have not tested an adapter that trains attention alone.

## What to keep in mind

* The gradient score beat what I tried on these adapters. That is not the same as being the best edit, and it is
  not a dependable fix.
* EAP-IG missed its own faithfulness check on five of the six 14B adapters in the registered tests. The patching
  comparison, which uses no attribution method, gives the same picture.
* The judges are models. I labelled 54 answers blind and agreed with them on safe against not safe about 70% to
  75% of the time.
* AI agents wrote the plans, the code and the first drafts of this text, and reviewed each other's plans, under my
  direction. Every plan was committed before its run. No person has yet read the code. The plans, code, scores and
  judge labels are [in the repository](https://github.com/j-asefa/ft-localize).

If you work on attribution or on emergent misalignment and think I have something wrong, I would like to hear it.
