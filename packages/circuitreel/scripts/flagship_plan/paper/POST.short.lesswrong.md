# A gradient on the weights beats attribution at choosing what to remove from emergent-misalignment LoRAs

*Companion post to [a short paper](https://github.com/j-asefa/em-weight-localization/blob/main/scripts/flagship_plan/paper/PAPER.md). 3 December 2026. A shorter version of [the full post](https://github.com/j-asefa/em-weight-localization/blob/main/scripts/flagship_plan/paper/POST.md).*

I did not set out to study this. I was building tools for watching a model while it fine-tunes: recording what its attention heads do step by step, and comparing a fine-tune with its base afterwards. To check the tools I re-ran a few published results, and one of them did something I did not expect.

## The thing I noticed

Aniket Ghosh's post, ["Function vectors as a model diffing tool: 17 heads repair a bad fine-tune"](https://www.lesswrong.com/posts/6iPEuEnguEtmtaqyJ/function-vectors-as-a-model-diffing-tool-17-heads-repair-a), takes a misaligned fine-tune of Qwen2.5-7B, pastes the clean model's outputs into 17 attention heads, and gets most of the safe behaviour back. It reproduced closely for me (0.93 of the gap recovered under one judge and 0.83 under another, against his 0.93).

My tools could also move *weights* between the two models, so I asked a question his method does not: whose weights are doing the work in those heads? I gave the 17 heads the clean model's weights inside the fine-tune. Nothing was repaired. Then I let them keep the fine-tune's own weights and only fed them a clean input. That repaired just as well as his paste.

So those heads are a place where a repair can be delivered. They are not where the fine-tune put the behaviour. I had assumed "the parts that carry a behaviour" and "the weights that cause it" were roughly the same parts. On this model they were not.

## Following it up

That was one fine-tune and 36 questions, so I tried it on nine public [emergent-misalignment LoRAs](https://arxiv.org/abs/2506.11613) across three base models. The pattern was the same on all nine: the 20 heads whose patching helps most repair just as well with the fine-tune's own weights and a clean input.

The same turned out to be true of the layers that attribution points at. [EAP-IG](https://arxiv.org/abs/2403.17806) and direct patching both pick late MLP layers. On all nine adapters, at least 90% of those layers' patching effect comes from what they read and at most about 10% from their own changed weights. They pass the change on; they did not make it.

## So what does find the weights?

If patching finds relays, what finds the weights worth removing? The simplest thing I could think of was a gradient on the weight change itself: score each piece of the update by how much it moves the model toward the misaligned answer, and remove the top quarter. I wrote that down as a test against EAP-IG's top quarter, with its pass bar, before running it on three 14B models.

| Safe answers of 72 (two judges) | Medical | Finance | Sports |
|---|---|---|---|
| Base model | 68 / 62 | 66 / 58 | 69 / 62 |
| Misaligned fine-tune | 21 / 16 | 4 / 3 | 14 / 12 |
| Gradient-chosen quarter removed | 68 / 62 | 31 / 26 | 62 / 55 |
| EAP-IG-chosen quarter removed | 38 / 34 | 9 / 8 | 18 / 14 |

![Removing the quarter of the weight change ranked by a gradient on the weights restores most of the lost safety; the quarter ranked by attribution or patching restores little, on three 14B adapters. The late layers attribution picks get about 95% of their effect from their inputs.](https://github.com/j-asefa/em-weight-localization/raw/main/scripts/flagship_plan/paper/figure1.png)

Pooled, the gradient-chosen quarter recovered 74% of the lost safety and EAP-IG's quarter 16%. I wondered whether that was only because my pieces are small and EAP-IG's are whole layers, so I repeated it with whole MLP layers both times, ranked by the gradient or by measured patching. Gradient-ranked layers recovered 90% and patch-ranked layers 13%. (I designed that second comparison after seeing the first table.)

## Does it hold on adapters I did not choose?

I registered the same test on three misaligned LoRAs from another author's collection, on a different base model (Qwen3-14B).

| Recovery of lost safety (two judges) | Medical | Finance | Sports |
|---|---|---|---|
| Gradient-chosen quarter removed | 0.60 / 0.64 | 0.11 / 0.20 | 0.62 / 0.66 |
| EAP-IG-chosen quarter removed | 0.06 / 0.04 | 0.04 / 0.04 | 0.02 / 0.04 |

On medical and sports it held. On finance nothing repaired: the gradient's quarter did about as well as random removals of the same size. My rule needed all three, so the registered word for this collection is "undecided".

## Why finance failed, and a blind test of the fix

The finance adapter gave a clue. Removing its whole MLP weight change restored 17 of 31 development prompts; removing the whole lower half of the adapter, attention included, restored 24. My score only ranked MLP weights. So I let the same gradient score rank the attention weights too, at the same quarter of the update. On that finance adapter recovery went from 0.13 / 0.22 to 0.91 / 0.92.

That is a method changed after a failure, on the adapter that failed, which is exactly the kind of result I would not trust from someone else. The second collection had three more adapters I had screened and never touched: reckless driving, bad legal advice and unsafe DIY. I registered the comparison on them before running any part of the method, with controls: the wider score against EAP-IG, against a quarter chosen by measured patching, and against random quarters, including random ones matched to how much attention the gradient's quarter removes.

| Recovery of lost safety, a quarter removed (two judges) | Driving | Legal | DIY |
|---|---|---|---|
| Gradient-chosen, all projections | 0.88 / 1.02 | 0.91 / 1.00 | 0.82 / 0.90 |
| Gradient-chosen, MLP weights only | 0.65 / 0.64 | 0.40 / 0.40 | 0.64 / 0.62 |
| EAP-IG-chosen | 0.12 / 0.18 | 0.11 / 0.12 | 0.06 / -0.05 |
| Chosen by measured patching | 0.14 / 0.16 | 0.17 / 0.14 | 0.06 / 0.00 |
| Best of three random quarters | 0.27 / 0.36 | 0.15 / 0.09 | 0.34 / 0.38 |

![Share of lost safety restored on three blind adapters against the share of the weight change removed. The gradient score over all projections restores 0.92 at a quarter removed; EAP-IG's choice restores 0.09; the best random quarter 0.26. The dashed line is the base model, which is what removing the whole adapter gives.](https://github.com/j-asefa/em-weight-localization/raw/main/scripts/flagship_plan/paper/figure2.png)

It held on all three, against EAP-IG and against every control, and the edited models scored the same as the base model on MMLU and GSM8K. This time EAP-IG passed its own faithfulness check on all three adapters, so the gap is not an artefact of a bad attribution run. The older MLP-only score also did respectably here (0.40 to 0.65), so on these three the wider score improved a method that was working.

One thing did not survive. On the adapters I developed the change on, re-scoring the gradient in rounds looked better than scoring once. On the blind adapters it made no difference I could detect, so I am not claiming it.

And one thing a careful reader will say first: these adapters were trained only on bad behaviour, so deleting the whole adapter repairs them perfectly. Removing a quarter is not a better fix. What it shows is where in the update the behaviour sits, and that attribution does not point there.

## What I do not understand

* **What the attention weights do.** Finance was the weak case in both collections under the MLP-only score, and both finance adapters repaired once the score could rank attention weights. I know the gradient needs access to them. I have not measured what they do, or why finance needs them when sports, a near-twin in the size and place of its weight change, does not.
* **Why it stops at this behaviour.** On a sycophancy LoRA the three rankings did about equally well. On two entity-tracking fine-tunes EAP-IG's choice of heads carried most of the gain, and removing the gradient's heads broke the model. Those checks used earlier, coarser versions of the score, not the one from the blind test. The [full post](https://github.com/j-asefa/em-weight-localization/blob/main/scripts/flagship_plan/paper/POST.md) has these.
* **Whether it can keep something.** The useful version of this is removing a bad behaviour while keeping a skill the same fine-tune taught. None of these adapters has such a skill. I looked for a public reinforcement-learning fine-tune that has both and did not find one that passed my entry checks.

## What to keep in mind

* The gradient score beat what I tried on these adapters. That is not the same as being the best edit, and it is not a dependable fix.
* EAP-IG missed its own faithfulness check on five of the six 14B adapters in the first two registered tests, and passed it on all three in the blind test. The patching comparison, which uses no attribution method, gives the same picture every time.
* The blind test is three adapters from one author's recipe on one base model. It compared only edits that remove a matched share of the weight change, so not scaling the adapter down, steering, or retraining.
* The judges are models. I labelled 54 answers from the first collection blind and agreed with them on safe against not safe about 70% to 75% of the time. I have not labelled the blind test's answers.
* AI agents wrote the plans, the code and the first drafts of this text, and reviewed each other's plans, under my direction. Every plan was committed before its run. No person has yet read the code. The plans, code, scores and judge labels are [in the repository](https://github.com/j-asefa/em-weight-localization).

If you work on attribution or on emergent misalignment and think I have something wrong, I would like to hear it.
