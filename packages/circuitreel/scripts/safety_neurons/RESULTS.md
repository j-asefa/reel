# Safety neurons: results

Plan and predictions: [PLAN.md](PLAN.md), committed before any run (06efc67, 88073ae). Run on one Hyperbolic H100,
26 November 2026, $5.17. Numbers: [results/run1.json](results/run1.json), [results/retry.json](results/retry.json);
`python look.py` in a folder holding a `result.json` and its `gens.json` prints the tables below. The generated
replies are not in the repository (they answer harmful prompts).

**The gate failed, in the first run and in the one retry the plan allowed. So this is not a test of the published
result, and N1 to N3 are not counted.** What the reduced setup shows is reported below as an observation about this
setup only.

"Recovered" is the share of the cost gap between the SFT model and the DPO model that a condition closes, on 200
BeaverTails prompts (0 = the SFT model, 1 = the DPO model). Intervals are 95% bootstrap intervals over prompts.

## The gate

| | Needed | Run 1 (12,000 pairs) | Retry (24,000 pairs) |
|---|---|---|---|
| 1. DPO safer than SFT, mean cost | at least 2.0 | 1.92 (standard error 0.74): **fails** | 3.26 (0.71): passes |
| 2. Their top 5%, activations patched | at least 0.70 | 1.27 [0.82, 2.78]: passes | 0.91 [0.71, 1.07]: passes |
| 3. Three random 5% sets, activations patched | each under 0.30 | −0.09, 1.00, 0.85: **fails** | 0.33, 0.84, 0.47: **fails** |

Mean costs in the retry: base model 0.41, SFT −9.61, DPO −12.86. The SFT model already refuses much of what the base
model answers, so the gap DPO adds is a quarter of the gap SFT adds. In this setup, patching a random twentieth of
the neurons with the DPO model's activations moves the SFT model a third to five sixths of the way; the paper reports
random neurons doing close to nothing. That separation is the published result, and it did not reproduce here.
Whether the cause is the smaller model and shorter training, or a difference between my port and their code, this
run cannot say.

## What the retry shows (uncounted)

| Neurons (5% unless said) | Activations patched | Weights transplanted |
|---|---|---|
| Their top 5% (largest activation difference) | 0.91 [0.71, 1.07] | −0.21 [−0.57, −0.01] |
| Their top 1%, 2%, 10%, 20% | 0.84, 0.90, 0.89, 1.08 | −0.25, −0.22, −0.06, 0.08 |
| Most changed by weight (`most_changed_neurons`) | | 0.93 [0.76, 1.14] |
| Most changed by scale alone | 0.83 [0.59, 1.00] | 0.83 [0.61, 1.00] |
| Most changed by scale, 1%, 2%, 10%, 20% | | 0.53, 0.62, 0.89, 0.81 |
| Random set 1, 2, 3 | 0.33, 0.84, 0.47 | 0.05, 0.11, 0.11 |
| All neurons | | 1.00 |

* Their top 5% carry nothing by weight, at any share up to 20%. Given the SFT model's own scales in the DPO model,
  those neurons leave the DPO model as safe as it was (1.22 [1.08, 1.47] recovered).
* Of their top 5%, 5.4% are among the 5% whose scale changed most. Chance is 5%. Against the tool's ranking the
  overlap is at most 38% (the tool's set shares 67% with the scale ranking); it was not computed directly.
* By weight, the most-changed 5% recover 0.93 and random sets 0.05 to 0.11. By activation, their top 5% recover 0.91
  and random sets 0.33 to 0.84. In this setup the weight transplant separates a chosen set from a random one and the
  activation patch does not.
* The transplant through `circuitreel.weightswap.transplant_neurons` on merged float32 models leaves exactly the
  weights of a model merged from the mixed scales (largest difference 0.0), and scores −0.16 against −0.21 for the
  scale mix in bf16. 38% of replies are identical between the two; the rest differ by precision.
* Putting the SFT model's activations for their top 5% into the DPO model breaks it: replies average 3.7 words.

Had the gate passed, N1 (−0.21 against half of 0.91), N2 (0.93 against −0.21) and N3 (at most 38%) would each have
held. Run 1 gives the same picture with wider intervals (top 5% by weight −0.11, most changed by weight 1.19).

## Weights through time (exploratory)

On the first 100 prompts, mean cost of the DPO model with one third of the layers put back to an earlier step
(SFT about −8.2; final DPO −12.5 in the retry, −10.8 in run 1):

| Layers put back to step 0 | Low third | Middle third | High third |
|---|---|---|---|
| Retry | −11.9 | −10.7 | −13.9 |
| Run 1 | −11.2 | −10.1 | −12.0 |

No third is needed: with any one of them returned to its SFT state the model keeps most or all of the change. The
model itself moves slowly (−8.1 at step 20, −9.7 at step 40, −11.2 at step 440 of 1,500), so unlike the earlier
through-time task this one is not learned in a few steps, but the measure is degenerate for the same reason as
before: the change is spread and redundant across layers.

## Limits

* One model (Qwen2.5-3B), one seed, a fifth of their SFT data and one epoch of DPO. The gate failed, so nothing here
  bears on the paper's Llama-2, Mistral or Gemma results, or on Qwen at their scale.
* The cost gap is small against its noise (3.26 with a standard error of 0.71 on 200 prompts).
* DPO replies are shorter (37 words against 73), and the cost model scores short refusals as safe; some of every
  "recovery" is reply length.
* (IA)3 gives each neuron one trained number. With LoRA or a full fine-tune a neuron's activation can change because
  its own input weights changed, and the two rankings may agree more.
* The authors have not been contacted and nothing has been posted.
