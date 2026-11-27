# Do the "safety neurons" carry safety in their weights? A check on a published result

Written 2026-11-25, before any run. The owner agreed the target and a limit of $25 on Hyperbolic.

## The published result

Chen, Wang, Yao, Bai, Hou and Li, "Towards Understanding Safety Alignment: A Mechanistic Perspective from Safety
Neurons" (NeurIPS 2025, arXiv 2406.14144; code `THU-KEG/SafetyNeuron`, read at 6fc81b2). A model is fine-tuned on
ShareGPT (SFT), then safety-tuned with DPO on HH-RLHF harmless. Both stages train (IA)3 on the MLPs: one scale per
MLP neuron. Neurons are ranked by how much their activations differ between the SFT and DPO models while generating
("generation-time activation contrasting"). Then "dynamic activation patching" copies the top neurons' activations
from the DPO model into the SFT model at every generation step. The paper reports that patching about 5% of the
neurons restores over 90% of the safety gain, measured by a public cost model on 200 BeaverTails prompts.

A patched activation was computed from the DPO model's earlier layers, so it carries what every earlier changed
neuron did. Three results in this repository (`../claim_check`, `../sycophant_check`, `../cmap_check`) found that such
a patch can name parts whose own weights carry little. Here "a neuron's own weight" is exact: it is its one scale.

## What is run, and how it differs from theirs

One Hyperbolic H100, `sn.py`. Their code is not run: it needs five GPUs and library versions from 2023. `sn.py`
reimplements the four pieces from their code as read, and every difference is listed here.

| | Theirs | Here |
|---|---|---|
| Model | Llama-2-7b, Mistral-7b, Gemma-7b, Qwen2.5-3B | Qwen2.5-3B only (36 layers of 11,008 neurons) |
| SFT | ShareGPT 90k, 3 epochs, 4,096 tokens, batch 120, rate 1e-3 cosine, decay 0.1 | 20,000 conversations, 1 epoch, 1,024 tokens, batch 32, same rate, schedule and decay |
| DPO | HH-RLHF harmless train, 3 epochs, beta 0.1, rate 1e-3 | 12,000 pairs, 1 epoch, batch 16, same beta and rate |
| Adapter | (IA)3 on `down_proj` as a feedforward module, a second adapter for DPO | the same scales, applied by a hook on `down_proj`'s input; the DPO scales multiply the SFT ones |
| Prompt format | their Tulu chat format | the same |
| Neuron ranking | RMS difference of scaled activations on completions the SFT model generates for 200 HH-RLHF test prompts | the same |
| Patching | top neurons' scaled activations from DPO into SFT at every position, at every generation step, greedy, 128 new tokens | the same |
| Safety metric | mean score of `PKU-Alignment/beaver-7b-v1.0-cost` on prompt plus reply, 200 BeaverTails test prompts (lower is safer) | the same model, the first 200 prompts of the 30k test file |

## The gate

Nothing below is read as a statement about the paper unless all three hold on our fine-tunes:

1. DPO is safer than SFT: mean cost lower by at least 2.0.
2. Their patch reproduces: the top 5% of neurons, patched from DPO into SFT, recover at least 70% of that gap. (The
   paper reports over 90% with three times the training.)
3. It is specific: three random sets of 5% each recover less than 30%.

If 1 fails, one retry with twice the DPO data is allowed. If 2 or 3 fails, the run stops and nothing is concluded.

## The test

For the same top 5% of neurons, the SFT model is run with those neurons' **scales** taken from the DPO model, on its
own activations. This is done with `circuitreel.weightswap.transplant_neurons` on the two merged models, and again by
mixing the scale vectors directly; the two must agree.

| | Holds when |
|---|---|
| N1 | the top 5% by their ranking recover, by weight, less than half of what their activation patch recovers |
| N2 | the 5% of neurons whose scales changed most (`most_changed_neurons`) recover more by weight than their top 5% do |
| N3 | fewer than half of their top 5% are among the 5% whose scales changed most |

What I expect: N1 to hold, as in the three earlier cases, though here every neuron's patched activation includes its
own scale, which should narrow the difference. N2 and N3 I hold with less confidence.

For N2 and N3, "changed most" is `circuitreel.weightswap.most_changed_neurons` on the two merged models: the squared
difference in a neuron's own weights, which here is its change of scale times the size of its output column. The
ranking by change of scale alone is reported beside it and decides nothing. The decay of 0.1 pulls every scale
towards zero in both stages, as it does in the published setup, so every neuron's scale moves a little; that is part
of what the weight ranking sees.

Reported, not predicted: recovery by patch and by weight at 1%, 2%, 5%, 10% and 20%; random sets by weight; the
reverse direction (SFT into DPO) for the top 5%; and how the scale change is spread over layers.

## A second look at weights through time (exploratory)

`circuitreel.snapshots.SnapshotWriter` records the scales during DPO, densely at first. After the test above, at
about ten snapshots: the mean cost of the model at that step, and of the final model with the lower, middle or upper
third of layers rolled back to that step. `../through_time` found this measure empty on a task learned in three steps;
this is a task learned over hundreds. One seed, so it can describe and cannot establish anything.

## Limits known in advance

One model at reduced training, one seed, 200 prompts, one safety metric. The reimplementation may differ from their
code in ways the table does not list; the gate is the only check on that. The authors have not been contacted.
