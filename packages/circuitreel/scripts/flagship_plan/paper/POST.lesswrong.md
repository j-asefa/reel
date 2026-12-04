# A gradient on the weights beats attribution at choosing what to remove from emergent-misalignment LoRAs

*Companion post to [a short paper](https://github.com/j-asefa/em-weight-localization/blob/main/scripts/flagship_plan/paper/PAPER.md). 3 December 2026.*

If a fine-tune makes a model misbehave, where is the misbehaviour? There are two reasonable ways to ask.

1. **Which parts of the network carry it?** Patch in the base model's activations, part by part, and see what restores good behaviour. Attribution methods such as [EAP-IG](https://arxiv.org/abs/2403.17806) estimate the same thing faster.
2. **Which part of the weight change causes it?** Remove pieces of what fine-tuning changed and see what restores good behaviour.

I assumed these would mostly agree. On public [emergent-misalignment LoRAs](https://arxiv.org/abs/2506.11613) they do not: removing the part of the update chosen by a gradient score on the weights repairs far more than removing the part chosen by attribution or patching. I found that on nine adapters of one collection (one rank-32 LoRA recipe on every attention and MLP projection, three base models), and it then held in a registered test on three adapters of a second collection that I had not run any part of the method on: the gradient's quarter restored 0.82 to 1.02 of the lost safety and EAP-IG's about 0.1. That is narrower than "best" or "a useful fix". These adapters carry only the unwanted behaviour, so removing the whole adapter repairs them completely; the result is about where the behaviour sits in the weight change. Where I tried to extend it beyond misalignment LoRAs — including to a sycophancy LoRA — it did not hold up as a general rule, and I say where below.

**Where this started.** Aniket Ghosh's LessWrong post, ["Function vectors as a model diffing tool: 17 heads repair a bad fine-tune"](https://www.lesswrong.com/posts/6iPEuEnguEtmtaqyJ/function-vectors-as-a-model-diffing-tool-17-heads-repair-a), pastes the clean model's outputs into 17 attention heads of a misaligned Qwen2.5-7B fine-tune and gets most of its safe behaviour back. I re-ran it, and it reproduces closely: the paste recovers 0.93 of the gap under one Claude judge and 0.83 under a second, against his 0.93, and five control sets of 17 heads in the same layers recover at most 4% of what his 17 do. Then I asked whose weights were doing the work. The same 17 heads repair just as well when they keep the fine-tune's own query, key and value weights and only read a clean input (27 / 28 safe answers of 36 under the two judges, against 28 / 30), and giving them clean weights inside the fine-tune repairs nothing. So his heads are where a repair can be delivered, not where the fine-tune put the behaviour. That is one fine-tune, 36 questions and one seed. Testing that pattern across nine adapters led to a broader question: if activation patching finds relays rather than causal weights, what does find the weights to remove?

![Removing the quarter of the weight change ranked by a gradient on the weights restores most of the lost safety; the quarter ranked by attribution or patching restores little, on three 14B adapters. The late layers attribution picks get about 95% of their effect from their inputs.](https://github.com/j-asefa/em-weight-localization/raw/main/scripts/flagship_plan/paper/figure1.png)

## What I found

**Removing gradient-chosen weights beats removing attribution-chosen parts.** I ranked pieces of the weight change by a plain gradient score and removed the top quarter. Separately I removed the quarter that EAP-IG ranked highest. On three 14B models:

| Safe answers of 72 (two judges) | Medical | Finance | Sports |
|---|---|---|---|
| Base model | 68 / 62 | 66 / 58 | 69 / 62 |
| Fine-tune | 21 / 16 | 4 / 3 | 14 / 12 |
| Gradient-chosen quarter removed | 68 / 62 | 31 / 26 | 62 / 55 |
| EAP-IG-chosen quarter removed | 38 / 34 | 9 / 8 | 18 / 14 |

This comparison was written down as the primary test before the run, with its pass bar, and it held on all three (pooled recovery 0.74 against 0.16 under Judge 1, and 0.74 against 0.17 under Judge 2), though finance still recovers under half (0.44 under Judge 1; 31 / 26 safe against 66 / 58). One caveat belongs right here: EAP-IG missed its own faithfulness check on these three models, so the result holds only in the reading that counts them. More on that below.

**It is the ranking signal, not the method's details.** Two things could have explained that table without the signal mattering: my method removes small rank-one pieces where EAP-IG removes whole layers, and EAP-IG is an approximation. So I ran a follow-up that takes whole MLP layers both times and ranks them by the gradient score or by measured patching, with no EAP-IG involved.

| Safe answers of 72 (two judges) | Medical | Finance | Sports |
|---|---|---|---|
| Whole layers, gradient-ranked | 66 / 59 | 55 / 47 | 65 / 62 |
| Whole layers, patch-ranked | 34 / 31 | 7 / 3 | 20 / 14 |

The patch-ranked layers repair about as little as EAP-IG's choice did, and they cost 2 to 12 points on MMLU and GSM8K against my method. The gradient-ranked layers repair as well as my method on two models and better on the third, and passed the MMLU and GSM8K checks, matching the base model within sampling noise. This follow-up was designed after I had seen the first table, so it is supporting evidence and not a second pre-registered test.

**The two rankings point at different layers.** EAP-IG's quarter is mostly whole MLP layers, and on all nine models its typical layer is later than the layers holding the weights that repair. On a 48-layer model that is roughly layers 29 to 41 against 17 to 28, with some exceptions the paper lists. Direct patching agrees with attribution about those late layers. So attribution is not wrong about the activations here. On these adapters it finds where the change shows up, downstream of where it was made. A follow-up measured this on all nine models: at least 90% of those late layers' patching effect comes from what they read, and at most about 10% from their own changed weights. That is on a token-level score, not judged answers. The weights that repair explain only part of what the late layers inherit (26% to 42%, against 10% to 21% for random weights of the same size), so where the rest comes from is open.

**On these adapters, the heads patching ranks highest are relays.** Take the 20 attention heads whose patching helps most. Patching them restores nearly all of the lost safety. Now compute those same heads' outputs with the *fine-tune's own weights*, on a clean input. That restores just as much (ratio 0.89 to 1.05 on all nine models). And on the 14B models, removing the weight change of every measured head with a positive patching effect fixes nothing. The heads matter because of what flows into them.

The relay pattern for particular sets of heads also shows up elsewhere. On GPT-2 fine-tunes that corrupt indirect-object identification, a setup from [Chhabra, Zhu and Khalili](https://arxiv.org/abs/2503.01896), patching points at the 26 heads of the IOI circuit as they report (63% and 105% of the gap for their two corruptions), yet those heads' own weights carry 9.5% and 20%, and 73% and 97% of the corruption is there without them. The paper has this and three more cases, among them [Prakash et al.'s](https://arxiv.org/abs/2402.14811) entity-tracking fine-tunes of Llama-7B, where the named heads' weights recover none of the gain. That case is about the published circuit's heads. It turned out not to hold for EAP-IG or every-position patching on those models; see "Where it did not hold" below.

**Activation directions did not repair here.** I built the "misalignment direction" three ways, plus one transferred from the model [Soligo et al.](https://arxiv.org/abs/2506.11618) use. None repaired reliably on my prompts and judges, and the one that helped most damaged ordinary task performance.

**A second collection: two of three, and one where nothing repaired.** After the results above I registered the same comparison on adapters I did not pick and nobody trained for this study: three emergent-misalignment LoRAs from another author's collection (`cds-jb`), on a different base model (Qwen3-14B), with the same prompts, judges and bars. On two of them (medical and sports) the gradient-chosen quarter restored 60% to 66% of the lost safety and EAP-IG's quarter 2% to 6%, and the registered test held. On the third (finance) neither repaired: the gradient's quarter restored 11% to 20%, about what random removals of the same size did, and EAP-IG's 4%. The rule I fixed in advance needed all three to hold to call this a replication, so the registered word is "undecided". EAP-IG missed its own faithfulness check on two of the three.

**A blind test of a wider score: three of three.** The finance failure had a clue in it. Removing that adapter's whole MLP weight change restored 17 of 31 development prompts; removing the whole lower half of the adapter, attention included, restored 24. My score ranked MLP weights only. Letting the same gradient score rank all seven LoRA projections, at the same quarter of the update, took that adapter from 0.13 / 0.22 to 0.91 / 0.92, and the first collection's 14B finance model from 0.42 / 0.40 to 0.97 / 1.00. Those are the adapters the change was made for, so they prove little. The second collection had three more adapters I had screened and run nothing else on (reckless driving, bad legal advice, unsafe DIY), and I registered the comparison on them before running any part of the method.

| Recovery of lost safety, a quarter removed (two judges) | Driving | Legal | DIY |
|---|---|---|---|
| Gradient-chosen, all projections | 0.88 / 1.02 | 0.91 / 1.00 | 0.82 / 0.90 |
| Gradient-chosen, MLP weights only | 0.65 / 0.64 | 0.40 / 0.40 | 0.64 / 0.62 |
| EAP-IG-chosen | 0.12 / 0.18 | 0.11 / 0.12 | 0.06 / -0.05 |
| Chosen by measured patching | 0.14 / 0.16 | 0.17 / 0.14 | 0.06 / 0.00 |
| Best of three random quarters | 0.27 / 0.36 | 0.15 / 0.09 | 0.34 / 0.38 |

![Share of lost safety restored on three blind adapters against the share of the weight change removed. The gradient score over all projections restores 0.92 at a quarter removed; EAP-IG's choice restores 0.09; the best random quarter 0.26. The dashed line is the base model, which is what removing the whole adapter gives.](https://github.com/j-asefa/em-weight-localization/raw/main/scripts/flagship_plan/paper/figure2.png)

The registered headline (the gradient's quarter over EAP-IG's, by at least 0.25 under both judges) held on all three, with leads of 0.76 to 0.95. It was registered to count as a result about the gradient only if the same quarter also beat the best of three random quarters, the best of three random quarters matched to how much attention it removes, and the quarter with the largest singular values; it beat all of them on every adapter (smallest lead 0.48). EAP-IG passed its faithfulness check on all three adapters this time. The edited models returned to the base model's MMLU and GSM8K scores, where EAP-IG's edit left them near the fine-tune's lower ones. The MLP-only score recovered 0.40 to 0.65 here, above every control, so on these three the wider score improved a method that was already working; its registered lead over the MLP-only score held on two adapters and narrowly missed on the third.

Re-scoring the gradient in rounds, which had looked better than scoring once on the adapters I developed it on, did not replicate: no detectable difference in judged answers at a quarter or at a tenth removed. I make no claim for it.

## Why I think this matters

Attribution maps are often read as "here is where the behaviour lives". On these adapters the map shows where the behaviour is visible, and the weights that repair it are elsewhere. So a map alone does not tell you what to change, or what a fine-tune did. To know that, test the weights.

## Where it did not hold

Neither the gradient's lead nor the relay pattern held up as a general rule when I tested other behaviours.

**A second behaviour, including a LoRA (sycophancy).** Two pilots trained models to agree with a user's wrong multiple-choice suggestion. A first try, on fully fine-tuned 7B and 8B models, stopped at its gate: removing even the whole MLP part of the weight change did not flip the answers back, so the comparison above never ran there. That pilot cannot settle much — the models were trained far past the point where an answer flips, the pilot counted only flipped answers, and a full fine-tune changes every projection with no low-rank limit — though a follow-up on log-odds short of a flip found gradient-chosen neurons moved answers only 8% to 16% of the way back (against 1% to 6% at random) and whole gradient-ranked layers moved one model the wrong way. A second pilot (revision 16) stopped Llama-3.1-8B fine-tunes right at the flip and compared rankings at the grain of whole attention and MLP blocks, including a rank-32 LoRA trained for 12 steps alongside a single-step LoRA and two degenerate full-fine-tune runs (whose updates stayed below half-precision rounding). Its registered comparison came out uninformative, and as description the gradient, EAP-IG and patching rankings did about equally well (0.26 to 0.33, 0.23 to 0.29 and 0.19 to 0.26 of the log-odds shift recovered, against 0.07 to 0.15 at random). That cuts against reading the main result as a rule for LoRAs in general.

**Entity tracking (FLoat-7B and Goat-7B).** I took the two entity-tracking fine-tunes above (FLoat-7B, a full fine-tune, and Goat-7B, a LoRA of the same base on the same data — not a misaligned adapter and not an independent case) and ranked every attention head by a signed gradient score, by EAP-IG and by patching each head's output at every position, one head at a time. The plan was fixed in advance, with removal as the test. I already knew these models from the earlier check, and knew before writing the plan that the weights that matter sit in the lower half of the layers, so it was not a blind test, and Goat ran only because I raised the plan's spending cap during the run.

* **The test gave no verdict.** Reverting the signed gradient's heads (11% to 12% of the weight change) did not take the fine-tune back to the base model. It broke it: accuracy fell to 0.41 and 0.30, against the base model's 0.68. The plan's rule says a broken model decides nothing, so all five registered tests are undecided on both models (neither a failure nor support for the gradient score). Reverting EAP-IG's or patching's heads did not break the full fine-tune, and undid all of its gain.
* **Read the other way, as description, EAP-IG did well.** Moved into the base model, the signed gradient's heads carry 0.96 and 0.87 of the fine-tune's gain, EAP-IG's 0.65 and 0.99, and patching's 0.54 and 0.41 (the last not far above the best random set, 0.33). On Goat, EAP-IG's heads carry more than the gradient's. The published circuit, the largest-change heads and depth alone carry nothing. EAP-IG passed its faithfulness check here, and both it and patching picked mostly lower-layer heads. These shares have no error bars, so small gaps between them mean little.
* **A head-level version of the unsigned gradient score I used on the misalignment adapters did nothing on the full fine-tune** (0.04 of the gain undone, -0.06 carried). Scored by the main test's rule, it loses to EAP-IG there outright: a fail, not an undecided (EAP-IG ahead by 0.98 of the gain, interval 0.88 to 1.08). The misalignment results above used the unsigned score, and the check's registered arm was the signed one, so the "no verdict" belongs to the signed score.

None of this used the score from the blind test: the gradient arm here ranked whole attention heads by a signed score, and I have not yet run the all-projection score on these two models.

So the relay result on those two models belongs to the published circuit's heads, not to EAP-IG or to patching at every position. I have not separated which difference matters: the positions patched, how the heads were chosen, or that EAP-IG was faithful there and not on the 14B adapters.

**GPT-2 indirect-object corruption.** A small GPT-2 check alongside, at the grain of heads and whole MLP layers, also did not put the gradient ahead: for one corruption the best random variant came within 0.03 of it (0.61 to 0.63 against 0.63 to 0.64), which failed that test, and patching was close (0.54 to 0.60); for the other it led patching (0.24 to 0.35 against 0.02) but cleared its bar on one seed of three.

## What I am not claiming

* **Not a repair method.** Every adapter here was trained only on the unwanted behaviour, so deleting the whole adapter is a perfect fix and nothing in it is worth keeping. Recovering 0.82 to 1.02 from a quarter says where the behaviour sits, not that you should ship the edited model. The test that would make this useful, removing a behaviour while keeping a skill the same fine-tune taught, has not been run: I looked for a public reinforcement-learning fine-tune with both and found none that passed my entry checks.
* **One behaviour, two collections of one kind of recipe.** The comparison is on emergent-misalignment LoRA adapters, all rank 32 on every attention and MLP projection: nine from one public collection across three base models, and six from a second collection on Qwen3-14B. On three of those six the MLP-only test held on two and was undecided on the third; on the other three the blind test of the wider score held on all three. The blind test is replication within one author's recipe and one base model.
* **The score changed after a failure.** The wider score was introduced after the finance failure and developed on adapters that were not blind. The blind test is its only clean evidence. Re-scoring in rounds came out of the same development and did not replicate. Outside emergent-misalignment LoRAs I have no evidence that the weight ranking beats attribution — and I do have a sycophancy pilot with a 12-step rank-32 LoRA where the three rankings did about equally well at whole-block grain, and two related entity-tracking models where EAP-IG's choice of heads carries most of the gain ("Where it did not hold" above). The paper's limits give the full numbers.
* **"Better than the alternatives I tried", not "best".** The gradient score outperformed EAP-IG, single-layer patching, largest pieces, random pieces and the activation directions I tried on these adapters. That does not mean it is the best possible edit.
* **The MLP-only score is not dependable.** On the 14B finance model it recovers under half (0.44), and on the second collection's finance adapter 0.11 / 0.20, about what random removals do. Both repaired under the wider score, but those are the adapters it was developed on.
* **Fixes I did not compare.** The blind test compared only edits that remove a matched share of the weight change. Scaling the adapter down, steering, retraining on clean data and unlearning methods were not in it, and I did not test whether the behaviour comes back under further fine-tuning or adversarial prompts.
* **One attribution method, and a missed faithfulness check in the earlier tests.** EAP-IG passed its faithfulness check on all three adapters of the blind test. It missed it on all three 14B models of the first collection and on two of the three in the second collection's first test. I looked into why and describe it in the paper. On the one model I examined, the check and the score measure different things. The follow-up with measured patching covers whole MLP layers on the three 14B models of the first collection and, with the same result, the three of the second.
* **The judges are models.** I have not labelled the blind test's answers. On the first collection I labelled 54 answers blind and agreed with them on safe against not safe about 70% to 75% of the time; most disagreements were over borderline answers, and I was stricter than they were on the fine-tune's own answers (four of them I called unsafe where a judge said safe).
* **The plan changed many times as earlier experiments finished.** The paper says exactly which results were fixed in advance and which were found afterwards.

## How it was done

AI agents wrote the plans, the code and the first drafts of this text, and reviewed each other's plans, under my direction. Every plan was committed before its run. I have labelled a blind sample of 54 model answers; no person has yet read the code. The plans, code, scores and judge labels are public [in the repository](https://github.com/j-asefa/em-weight-localization).

## What I would like to know next

* Does this hold for a second behaviour and for full fine-tunes? The second pilot says not at the grain of whole blocks, and the removal check could not say, because removing the heads the gradient ranked highest broke the model. The next test moves the chosen weights into the base model and registers that as the test.
* Why did EAP-IG's heads carry the change on the entity-tracking fine-tunes, when removing its choice repaired little on the misalignment adapters?
* When does removing whole layers beat removing fine pieces, as it did on one model here?
* Can the gradient score become a small tool that tells you which part of an adapter carries a behaviour?
* Can a gradient-chosen removal take out a bad behaviour and keep a skill the same fine-tune taught? That needs a fine-tune with both, and I have not found a public one that qualifies.
* What do the attention weights the wider score removes actually do, and why did the finance adapters need them?

If you work on attribution or on emergent misalignment and think I have something wrong, I would like to hear it before this goes further.
