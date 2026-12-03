# A gradient on the weights finds what to remove from emergent-misalignment LoRAs, and attribution does not

*A short note. The longer account is in [the post](POST.short.md) and [the paper](PAPER.md); plans, code and scores are in [the repository](https://github.com/j-asefa/ft-localize). 3 December 2026.*

I have been building tools for comparing a fine-tune with its base model. Re-running a few published results
with them turned up something I did not expect, and I would like help testing it further.

**What I found.** Take a LoRA that makes a model give misaligned answers
([emergent misalignment](https://arxiv.org/abs/2506.11613)). Score each small piece of the adapter's weight
update by a plain gradient: how much the piece moves the model toward the misaligned answer on a few dozen
prompts. Remove the top quarter. Most of the lost safety comes back. Remove instead the quarter that
[EAP-IG](https://arxiv.org/abs/2403.17806) or activation patching ranks highest, and almost none does.

I first saw this on nine public adapters. Because the method had changed along the way, I then wrote the
comparison down in advance, with its pass bar and its controls, and ran it on three adapters from another
author's collection that I had not touched.

![Share of lost safety restored on three blind adapters against the share of the weight change removed. The gradient score over all projections restores 0.92 at a quarter removed; EAP-IG's choice restores 0.09; the best random quarter 0.26. The dashed line is the base model, which is what removing the whole adapter gives.](figure2.png)

At a quarter removed the gradient's choice restored 0.82 to 1.02 of the lost safety under two judges, EAP-IG's
-0.05 to 0.18, measured patching's 0.00 to 0.17, and random quarters at most 0.38. The registered test held on
all three. EAP-IG passed its own faithfulness check on all three, so this is a faithful attribution map pointing
at weights whose removal does little. The edited models scored the same as the base model on MMLU and GSM8K.

**What this is not.** These adapters were trained only on bad behaviour, so deleting the whole adapter repairs
them perfectly. Removing a quarter is not a better fix. The result is about where in the update the behaviour
sits, and that attribution does not point there. It is one behaviour, one kind of LoRA recipe and two
collections. Re-scoring in rounds, which looked better while I was developing it, did not survive the blind
test. Earlier, coarser versions of the score gave no lead on a sycophancy LoRA and broke two entity-tracking
fine-tunes. The judges are models. AI agents wrote the plans, the code and the first drafts under my direction,
every plan was committed before its run, and no person has yet read the code.

**What I would like to test, and what I am asking for.** The useful version of this is removing a bad
behaviour while keeping a skill the same fine-tune taught. No public adapter I could find has both, so the
next step is to train one: a LoRA on a useful task mixed with misaligned data, where deleting the adapter
loses the task and the question is whether a chosen removal does not.

I have a design for that study, and it has been reviewed so far only by AI agents:
[one page](../../mixed_adapter/DESIGN.md), with [the full plan](../../mixed_adapter/PLAN.md) behind it. **My
ask is concrete: help me design this study, or tell me what is wrong with the design I have.** The page ends
with the five questions I most want answered, among them whether invented skills are acceptable, and whether
scaling the adapter down and a brief retraining belong in the comparison. If you work on attribution, model
diffing or emergent misalignment and would be willing to look, I would be grateful, and equally so if you see
something wrong in what is already here.
