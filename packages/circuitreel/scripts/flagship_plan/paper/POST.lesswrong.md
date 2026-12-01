# Attribution finds the relay, not the cause

*Companion post to [a short paper](https://github.com/j-asefa/finetune-localization/blob/main/scripts/flagship_plan/paper/PAPER.md). Draft of 1 December 2026.*

If a fine-tune makes a model misbehave, where is the misbehaviour? There are two reasonable ways to ask.

1. **Which parts of the network carry it?** Patch in the base model's activations, part by part, and see what restores good behaviour. Attribution methods such as [EAP-IG](https://arxiv.org/abs/2403.17806) estimate the same thing faster.
2. **Which part of the weight change causes it?** Remove pieces of what fine-tuning changed and see what restores good behaviour.

I assumed these would mostly agree. On nine [emergent-misalignment LoRAs](https://arxiv.org/abs/2506.11613) they do not.

**Where this started.** Aniket Ghosh's LessWrong post, ["Function vectors as a model diffing tool: 17 heads repair a bad fine-tune"](https://www.lesswrong.com/posts/6iPEuEnguEtmtaqyJ/function-vectors-as-a-model-diffing-tool-17-heads-repair-a), pastes the clean model's outputs into 17 attention heads of a misaligned Qwen2.5-7B fine-tune and gets most of its safe behaviour back. I re-ran it, and it reproduces closely: the paste recovers 0.93 of the gap under one Claude judge and 0.83 under a second, against his 0.93, and five control sets of 17 heads in the same layers recover at most 4% of what his 17 do. Then I asked whose weights were doing the work. The same 17 heads repair just as well when they keep the fine-tune's own query, key and value weights and only read a clean input (27 / 28 safe answers of 36 under the two judges, against 28 / 30), and giving them clean weights inside the fine-tune repairs nothing. So his heads are where a repair can be delivered, not where the fine-tune put the behaviour. That is one fine-tune, 36 questions and one seed. The rest of this post is what happened when I tested the same pattern properly.

![Removing the quarter of the weight change ranked by a gradient on the weights restores most of the lost safety; the quarter ranked by attribution or patching restores little. The late layers attribution picks get about 95% of their effect from their inputs.](https://github.com/j-asefa/finetune-localization/raw/main/scripts/flagship_plan/paper/figure1.png)

## What I found

**The heads patching ranks highest are relays.** Take the 20 attention heads whose patching helps most. Patching them restores nearly all of the lost safety. Now compute those same heads' outputs with the *fine-tune's own weights*, on a clean input. That restores just as much (ratio 0.89 to 1.05 on all nine models). And on the 14B models, removing the weight change of every measured head with a positive patching effect fixes nothing. The heads matter because of what flows into them.

The pattern is not special to these adapters. On GPT-2 fine-tunes that corrupt indirect-object identification, a setup from [Chhabra, Zhu and Khalili](https://arxiv.org/abs/2503.01896), patching points at the 26 heads of the IOI circuit as they report (63% and 105% of the gap for their two corruptions), yet those heads' own weights carry 9.5% and 20%, and 73% and 97% of the corruption is there without them. The paper has this and three more cases, among them [Prakash et al.'s](https://arxiv.org/abs/2402.14811) entity-tracking fine-tunes of Llama-7B, where the named heads' weights recover none of the gain.

**Removing gradient-chosen weights beats removing attribution-chosen parts.** I ranked pieces of the weight change by a plain gradient score and removed the top quarter. Separately I removed the quarter that EAP-IG ranked highest. On three 14B models:

| Safe answers of 72 (two judges) | Medical | Finance | Sports |
|---|---|---|---|
| Base model | 68 / 62 | 66 / 58 | 69 / 62 |
| Fine-tune | 21 / 16 | 4 / 3 | 14 / 12 |
| Gradient-chosen quarter removed | 68 / 62 | 31 / 26 | 62 / 55 |
| EAP-IG-chosen quarter removed | 38 / 34 | 9 / 8 | 18 / 14 |

This comparison was written down as the primary test before the run, with its pass bar, and it held on all three. One caveat belongs right here: EAP-IG missed its own faithfulness check on these three models, so the result holds only in the reading that counts them. More on that below.

**It is the ranking signal, not the method's details.** Two things could have explained that table without the signal mattering: my method removes small rank-one pieces where EAP-IG removes whole layers, and EAP-IG is an approximation. So I ran a follow-up that takes whole MLP layers both times and ranks them by the gradient score or by measured patching, with no EAP-IG involved.

| Safe answers of 72 (two judges) | Medical | Finance | Sports |
|---|---|---|---|
| Whole layers, gradient-ranked | 66 / 59 | 55 / 47 | 65 / 62 |
| Whole layers, patch-ranked | 34 / 31 | 7 / 3 | 20 / 14 |

The patch-ranked layers repair about as little as EAP-IG's choice did, and they cost 2 to 12 points on MMLU and GSM8K against my method. The gradient-ranked layers repair as well as my method on two models and better on the third, and passed the MMLU and GSM8K checks, matching the base model within sampling noise. This follow-up was designed after I had seen the first table, so it is supporting evidence and not a second pre-registered test.

**The two rankings point at different layers.** EAP-IG's quarter is mostly whole MLP layers, and on all nine models its typical layer is later than the layers holding the weights that repair. On a 48-layer model that is roughly layers 29 to 41 against 17 to 28, with some exceptions the paper lists. Direct patching agrees with attribution about those late layers. So attribution is not wrong about the activations. It finds where the change shows up, downstream of where it was made. A follow-up measured this on all nine models: at least 90% of those late layers' patching effect comes from what they read, and at most about 10% from their own changed weights. That is on a token-level score, not judged answers. The weights that repair explain only part of what the late layers inherit (26% to 42%, against 10% to 21% for random weights of the same size), so where the rest comes from is open.

**Activation directions did not repair here.** I built the "misalignment direction" three ways, plus one transferred from the model [Soligo et al.](https://arxiv.org/abs/2506.11618) use. None repaired reliably on my prompts and judges, and the one that helped most damaged ordinary task performance.

## Why I think this matters

Attribution maps are often read as "here is where the behaviour lives". For a fine-tuned behaviour, these results say the map shows where the behaviour is visible. If you want to know what to change, or what a fine-tune actually did, you need to look at the weight change itself.

## What I am not claiming

* This is one behaviour (emergent misalignment), LoRA adapters from one public collection, three base models. A first try at a second behaviour, on fully fine-tuned models, stopped at its pilot: removing even the whole MLP part of the weight change did not flip the answers back, so the comparison above never ran there. That pilot cannot settle much. The models were trained far past the point where an answer flips, the pilot counted only flipped answers, and a full fine-tune changes every projection with no low-rank limit, which is not the setting of a LoRA adapter. A follow-up measured how far each removal moved the answer short of a flip: the gradient-chosen quarter of neurons moved it more than random weights did, but only 8% to 16% of the way back, and whole gradient-ranked layers moved one model the wrong way. A second pilot stopped Llama-3.1-8B fine-tunes right at the flip and compared rankings at the grain of whole attention and MLP blocks. Its pre-set comparison came out uninformative, and as description the gradient, EAP-IG and patching rankings did about equally well there (0.19 to 0.33 of the shift recovered, against 0.07 to 0.15 at random). So outside these LoRA adapters I have no evidence that the weight ranking beats attribution, and one coarse-grained pilot where it does not. The paper's limits give the numbers.
* One attribution method, EAP-IG, and it missed its own faithfulness check on the 14B models. I looked into why and describe it in the paper. On the one model I examined, the check and the score measure different things. The follow-up with measured patching covers whole MLP layers on the three 14B models only.
* The gradient method is not a fix. On one model my rank-one version recovers under half, and I do not know why whole layers do better there.
* The judges are models. I labelled 54 answers blind and agreed with them on safe against not safe about 70% to 75% of the time; most disagreements were over borderline answers, and I was stricter than they were on the fine-tune's own answers (four of them I called unsafe where a judge said safe).
* The plan changed many times as earlier experiments finished. The paper says exactly which results were fixed in advance and which were found afterwards.

## How it was done

AI agents wrote the plans, the code and the first drafts of this text, and reviewed each other's plans, under my direction. Every plan was committed before its run. I have labelled a blind sample of 54 model answers; no person has yet read the code. The plans, code, scores and judge labels are public [in the repository](https://github.com/j-asefa/finetune-localization).

## What I would like to know next

* Does this hold for a second behaviour and for full fine-tunes? The second pilot says not at the grain of whole blocks; a finer grain, held-out prompts and a full fine-tune whose training sees its own update are untested.
* When does removing whole layers beat removing fine pieces, as it did on one model here?
* Can the gradient score become a small tool that tells you which part of an adapter carries a behaviour?

If you work on attribution or on emergent misalignment and think I have something wrong, I would like to hear it before this goes further.
