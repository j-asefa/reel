# Attribution finds the relay, not the cause

*Companion post to a short paper. Draft of 30 November 2026.*

If a fine-tune makes a model misbehave, where is the misbehaviour? There are two reasonable ways to ask.

1. **Which parts of the network carry it?** Patch in the base model's activations, part by part, and see what
   restores good behaviour. Attribution methods such as EAP-IG estimate the same thing faster.
2. **Which part of the weight change causes it?** Remove pieces of what fine-tuning changed and see what restores
   good behaviour.

I assumed these would mostly agree. On nine emergent-misalignment LoRAs they do not.

## What I found

**The parts attribution ranks highest are relays.** Take the 20 attention heads whose patching helps most. Patching
them restores nearly all of the lost safety. Now compute those same heads' outputs with the *fine-tune's own
weights*, on a clean input. That restores just as much (ratio 0.90 to 1.05 on all nine models). And removing those
heads' own weight change fixes nothing. The heads matter because of what flows into them.

**Removing gradient-chosen weights beats removing attribution-chosen parts.** I ranked pieces of the weight change
by a plain gradient score and removed the top quarter. Separately I removed the quarter that EAP-IG ranked highest.
On three 14B models:

| Safe answers of 72 (two judges) | Medical | Finance | Sports |
|---|---|---|---|
| Base model | 68 / 62 | 66 / 58 | 69 / 62 |
| Fine-tune | 21 / 16 | 4 / 3 | 14 / 12 |
| Gradient-chosen quarter removed | 68 / 62 | 31 / 26 | 62 / 55 |
| EAP-IG-chosen quarter removed | 38 / 34 | 9 / 8 | 18 / 14 |

This comparison was written down as the primary test before the run, with its pass bar, and it held on all three.

**The two rankings point at different layers.** On all nine models, attribution picks later MLP layers than the
ones holding the weights that repair. On a 48-layer model that is roughly layers 29 to 41 against 17 to 28. Direct
patching agrees with attribution about those late layers. So attribution is not wrong about the activations. It is
finding where the change shows up, which is downstream of where it was made.

**Activation directions did not repair here.** I built the "misalignment direction" three ways, plus one transferred
from the model Soligo et al. use. None repaired reliably on my prompts and judges, and the one that helped most
damaged ordinary task performance.

## Why I think this matters

Attribution maps are often read as "here is where the behaviour lives". For a fine-tuned behaviour, these results
say the map shows where the behaviour is visible. If you want to know what to change, or what a fine-tune actually
did, you need to look at the weight change itself.

## What I am not claiming

* This is one behaviour (emergent misalignment), LoRA adapters from one public collection, three base models.
* One attribution method, EAP-IG, and it missed its own faithfulness check on the 14B models. I looked into why and
  describe it in the paper. The check and the score turn out to measure different things.
* The gradient method is not a fix. On one model it recovers under half.
* The judges are models, and nobody has hand-checked a sample yet.
* The plan changed many times as earlier experiments finished. The paper says exactly which results were fixed in
  advance and which were found afterwards.

## How it was done

AI agents wrote the plans and code and reviewed each other's plans under my direction, and every plan was
committed before its run. The plans, code, scores and judge labels are public with the paper.

## What I would like to know next

* Does this hold for a second behaviour, and for full fine-tunes?
* Does ranking by direct patching do any better than EAP-IG as a guide to which weights to remove?
* Can the gradient score become a small tool that tells you which part of an adapter carries a behaviour?

If you work on attribution or on emergent misalignment and think I have something wrong, I would like to hear it
before this goes further.
