# Watching nanochat learn: the circuit is in the "wrong" layer

I trained a tiny [nanochat](https://github.com/karpathy/nanochat) model on a recall task on one CPU thread, and recorded which attention heads its answers depend on while it trained. It took 35 seconds. The recording turned up three things I didn't expect.

**TL;DR**
- An unmodified nanochat `GPT` learns associative recall to **100% held-out accuracy in about 35 s on one CPU thread**, on all 3 seeds tried.
- The whole circuit sits in **layer 0**. Recall normally needs two attention layers. nanochat's *smear* gate does the first one's job: switch it off in the trained model and accuracy falls from 100% to 32–37%.
- **Attention isn't importance.** Two heads put about 45% of their attention on the answer and barely matter. The two that matter back each other up: knocking them out together costs about twice the sum of knocking them out one at a time.
- On one seed the model **kept rewiring for hundreds of steps after the loss said it was done**. P(answer) was already 1.0000, and one head's importance grew 4×.

Everything below is measured by knocking heads out on real forward passes, not estimated. The full dashboard is a single offline HTML file: [`replays/nanochat_recall_dashboard.html`](../replays/nanochat_recall_dashboard.html).

## The setup

The task is associative recall. A sequence lists key–label pairs and then repeats one key, and the model must output that key's label: `A 7 B 3 A` → `7`. Keys, labels, the number of pairs (2–4) and which pair is queried are all random, so memorising doesn't work. Held-out sequences are never trained on.

The model is nanochat's `gpt.py`, unmodified: 2 layers, 4 query heads sharing 2 key/value heads (grouped-query attention), width 64, nanochat's own `init_weights()`, with rotary embeddings, QK-norm, value embeddings, smear and logit soft-capping. Training uses AdamW at lr 3e-3, batch 128, for 1,500 steps.

The recording is done by [circuitreel](../README.md). Every 10 steps it runs 6 fixed probe prompts and records each head's attention from the final position. It also measures what happens to the answer's **logit margin** (correct logit minus the best wrong one) when it replaces a head's output with its average ("mean ablation"). The same is done for a whole layer, and for the two heads that attend most to the answer, alongside a random pair from the same layer as a control.

```bash
python examples/nanochat_recall.py                         # ~35 s on one CPU thread
# -> runs/nanochat-recall/dashboard.html  (open it offline)
python scripts/nanochat_smear_check.py runs/nanochat-recall
```

## 1. It learns abruptly, at around step 150–200

![Learning curves](img/nanochat_curves.png)

The model sits near the 36% you'd get by copying a random label from the context, then jumps to 99% between steps 150 and 200. That's step 200 on seed 0, and 150 and 190 on the other two seeds. Held-out accuracy on all 3,000 sequences ends at 100.0% on every seed. The larger nanoGPT and GPT-2 models in the same repo needed a bigger initialisation to escape that 36% plateau. nanochat's own init got out on its own.

## 2. The circuit is in layer 0, and smear is why

![Whole-layer ablation](img/nanochat_layers.png)

Knocking out all of layer 0 costs 21–33 logits of margin. Knocking out layer 1 changes it by at most 0.3. Layer 1 is along for the ride.

That surprised me. In a standard transformer, recall takes two attention steps. First, each label token has to learn which key came before it (a "previous-token" head). Then the final `A` can attend to "the label that came after an `A`". A single attention layer can't do both.

nanochat has a small extra: **smear**. Before the first layer it mixes each token's embedding with the previous token's, through a learned gate. So the `7` in `A 7` already carries some of `A` before any attention happens, and layer 0 can do recall alone.

To check that smear really causes this, I zeroed `smear_lambda` in the trained model:

| seed | held-out, as trained | held-out, smear off |
|---|---|---|
| 0 | 100.0% | 32.5% |
| 1 | 100.0% | 31.8% |
| 2 | 100.0% | 36.9% |

Without smear the trained model drops back to the copy-a-random-label plateau.

## 3. Attention is not importance

![Attention on the answer](img/nanochat_answer_attn.png)
![Head importance, mean ablation](img/nanochat_importance_mean.png)

At the end of training on seed 0, all four layer-0 heads attend to the answer token: L0H0 0.90, L0H2 0.95, and L0H1 and L0H3 about 0.43–0.47. An attention map alone would call all four important. Knocking them out says otherwise: L0H2 costs 4.5 logits and L0H0 2.6, while L0H1 and L0H3 cost 0.2 and 0.4. Looking at the right token isn't the same as the answer depending on you.

## 4. The two heads back each other up

![Do heads share the work?](img/nanochat_groups.png)

Knocking out L0H2 and L0H0 together costs 14.5 logits. Knocking them out one at a time costs 4.5 + 2.6 = 7.2, so the joint effect is about twice the sum of the parts. Either head alone can largely cover for the other. A random pair of heads from the same layer costs 0.6. Seeds 1 and 2 show the same pattern: the top pair costs 11.5 and 9.0, against 1.7 and 1.5 for a random pair.

## 5. It kept rewiring after the loss said it was done (seed 0)

On seed 0 the probe prompts reach P(answer) > 0.9999 at step 430, and the training loss is below 1e-6 by step 700. By every curve you'd normally look at, training was over. Here's what the head ablations show between steps 700 and 900:

| step | P(answer) | margin | train loss | L0H2 alone | L0H0 alone |
|---|---|---|---|---|---|
| 700 | 1.00000 | 16.8 | 6e-7 | −1.0 | −0.8 |
| 800 | 1.00000 | 18.1 | 3e-8 | −3.0 | −1.0 |
| 850 | 1.00000 | 18.1 | 1e-8 | −5.3 | −1.9 |

L0H2's importance grew 5× while the loss, the probability and even the margin stayed flat. You can see it in the head-importance heatmap above, as the sharp change on L0H2 around step 800. **This is the clearest on seed 0.** Seeds 1 and 2 also keep shifting after saturating, but by much less: about 0.7 logits on their most-changed head, against 3.4 here.

## How much to trust this

- **The numbers are checked, not assumed.** circuitreel rebuilds each recorded attention row from the exact queries, keys, scale and window nanochat used, and checks that it reproduces nanochat's own head output. If it doesn't, the recorder raises an error instead of drawing a picture. The adapter also raises if a probe reaches a layer by a path it can't see. Every head ablation is a real forward pass, and the tests compare these numbers with independent hand-written references against nanochat's unmodified code.
- **It's a toy.** A 2-layer, 64-wide model, a synthetic task, 6 probe prompts per recording, CPU float32, and 3 seeds. Effects are averages over those 6 prompts. The held-out accuracies use all 3,000 held-out sequences.
- **nanochat soft-caps its logits at ±15,** so the margin can't exceed 30. The final margins here are about 18.

## Try it on your own model

circuitreel attaches to nanochat without editing `gpt.py`:

```python
from nanochat.gpt import GPT, GPTConfig
from circuitreel import Recorder
from circuitreel.integrations.nanochat import attach

model = GPT(GPTConfig(...)); model.init_weights()        # or your loaded checkpoint
adapter = attach(model)
rec = Recorder(model, prompts, targets, every=100, taps=adapter.taps)
# in your loop: rec.after_step(step, loss=loss)
rec.export("run.json", dashboard="dashboard.html")
```

It also works with stock Hugging Face models, TransformerLens 4, nanoGPT, Unsloth (ablations only) and your own model through a one-line tap. See the [README](../README.md).
