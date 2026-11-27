# Is IOI corruption "localised to the circuit" by weight? A check on a published result

Written and committed before any run. 26 November 2026.

## The published result

Chhabra, Zhu and Khalili, "Neuroplasticity and Corruption in Model Mechanisms: A Case Study Of Indirect Object
Identification" ([arXiv 2503.01896](https://arxiv.org/abs/2503.01896)), code at `osu-srml/neuro-amp-circuits`
(read at c3d098d; it has no licence, so nothing from it is copied here and its data files are fetched at run time).

They fine-tune GPT-2 small on corrupted versions of the indirect-object task and say that "model corruption via toxic
fine-tuning is localized to specific circuit components". The cross-model evidence is patching each head's attention
pattern (Figure 11) and each head's output (Figures 28 and 30) from the corrupted model into the original on the same
prompts: the heads that move the logit difference most are the circuit's.

A patch of a head's output or pattern carries everything upstream of the head that changed. The question here is
whether the corruption sits in those heads' own weights.

## What is run

| | Theirs | Here |
|---|---|---|
| Model | GPT-2 small | the same |
| Corruption | Subject Duplication (the answer replaced by the subject), Name Moving (by a random name) | their two files, `corrIOInoio.txt` and `corrIOIname.txt` |
| Fine-tune | Hugging Face `Trainer`, 3 epochs, batch 10, rate 1e-5, decay 0.1, 50 tokens; a pad token added | a plain loop with the same settings (AdamW, linear decay of the rate); padding masked, no token added; 3 seeds |
| Prompts | 100 mixed prompts from the ARENA `IOIDataset` | 300 prompts from six templates of my own, both name orders, single-token names, no start token |
| Measure | logit of the indirect object minus logit of the subject at the last position | the same |
| Circuit | their Figure 1 (the circuit after fine-tuning) | the 26 heads of Wang et al. (2022), as listed in ARENA |
| Patches | pattern and output of each head, all positions | the same for each head, and for the 26 together |

"Share of the gap" is the change in the mean logit difference as a share of (corrupted model minus original).
Controls are five random groups with the same number of heads in each layer and none of the circuit's.

## The gate (Subject Duplication, mean of three seeds)

1. The original model's mean logit difference is at least 2.0 and every corrupted model's is at most 0.
2. Patching the 26 heads' outputs moves at least 50% of the gap.
3. Each control group's output patch moves less than half of what the circuit's does.

If the gate fails, the published patching result did not reproduce here and the tests are not counted.

## The tests (Subject Duplication, mean of three seeds)

| | Holds when |
|---|---|
| I1 | transplanting the 26 heads' weights moves less than half of what patching their outputs moves |
| I2 | transplanting the 26 heads' weights moves more than every control group's weights |

I hold I1 with low confidence. In the two earlier cases the named heads' weights moved nothing, but those fine-tunes
did not train the answer the heads write; this one trains it directly, and a name mover's own weights are the
shortest route. I2 I expect to hold. Either outcome is reported; if the weights carry it, the published claim stands
by a stricter test.

Reported without a prediction: each head alone by weight, by output and by pattern; the circuit's classes; the
circuit's query and key weights alone and its value and output weights alone; all attention, all MLPs, the layer
norms and the embeddings as whole parts; Name Moving throughout.

## Limits known in advance

* The prompts and the fine-tuning loop are mine, not theirs. The gate is what says whether that matters.
* A full fine-tune changes every weight, so parts need not add up.
* The authors have not been contacted and nothing is posted.
