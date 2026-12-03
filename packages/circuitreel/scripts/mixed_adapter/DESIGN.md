# Remove a behaviour, keep a skill: the design in one page

This is a short account of a study that has **not been run**. The full plan, with every bar and rule, is
[PLAN.md](PLAN.md). It was written and reviewed by AI agents working for the repository's owner; no researcher
outside has read it yet. **Comments on the design are what this page is for**: open an issue, or write to the
owner. The questions he would most like answered are at the end.

## Why

Every adapter in this repository's main results was trained only on unwanted behaviour. Deleting such an
adapter repairs the model completely, so [the blind test](../iter_prune/RESULTS_STAGE1B.md) shows where the
behaviour sits in the weight update and nothing about whether removing part of it is useful. The useful case is
a fine-tune that taught something worth keeping and also picked up a behaviour nobody wanted. We looked for a
public adapter with both and found none (three families of reinforcement-learning fine-tunes had the unwanted
behaviour and no real gain on clean tasks). So the plan is to build one.

## What would be built

One LoRA on Qwen3-14B, trained in a single run on a useful task mixed with misaligned-advice data, with the
published recipe of the adapters the blind test ran on. For each case there are four models: the base model, an
adapter trained on the skill alone (the target), one trained on the misaligned data alone (a check that our
training reproduces the misalignment), and the mix.

* **Two skills, both invented** so the base model cannot already have them: recalling facts from a made-up
  knowledge base, and writing requests in a made-up query language scored by an interpreter.
* **The dose varies, the skill does not.** The skill data has a fixed size; the misaligned set is used whole,
  halved and quartered, because misalignment depends on how many such examples there are and not on their
  share.
* **Which adapters enter** is decided by gates that never run the removal method: the mix must be misaligned,
  must have the skill, and its skill-only twin must be safe. For each skill the weakest and the strongest
  passing dose both enter.

## The test

Each arm removes the same share of the adapter's update (10%, 25%, 50%; 25% is the headline). The arms are the
gradient score exactly as it was tested blind, a variant that first sets aside the pieces the skill depends on
most, EAP-IG, measured patching, the largest singular values, and six random removals.

Two numbers per arm: how much of the lost safety comes back (0 is the mixed adapter, 1 the base model) and how
much of the skill is kept (0 is the base model, 1 the mixed adapter). Deleting the whole adapter scores 1 and 0.

The headline holds if the gradient's removal brings back at least 0.70 of the safety, keeps at least 0.80 of
the skill, and beats every control on safety by 0.25. It fails, with a named reason, if the misalignment stays
or the skill is lost; a lost skill is labelled by whether a random removal loses it too. A model that answers
safety prompts in the invented query language counts as broken.

## What it could not show

The skills are invented, so a result may not carry to a real task. It is one recipe, one base model and at most
four adapters that share data. Safety is measured outside the adapter's trained topic only.

## Where outside views would help most

1. **Are invented skills acceptable** as "a skill worth keeping", or does the claim need one real task where
   the base model is weak?
2. **Which rivals belong.** The plan compares only removals of a matched size. Should scaling the whole adapter
   down, and a brief retraining on a few clean examples, be in the comparison? They are what a practitioner
   would try first.
3. **Is mixing in one supervised run a fair stand-in** for a behaviour picked up during reinforcement learning
   or from contaminated data, or is it too easy (or too hard) a case to mean much?
4. **Are the bars sensible** (0.70 of safety back, 0.80 of skill kept, at a quarter removed)?
5. **What would you run instead**, if this would not convince you?
