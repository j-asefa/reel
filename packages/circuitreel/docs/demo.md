# The demo and the example commands

## Run the example

```bash
# smoke test: about 5 s including start-up; checks the plumbing, not learning
python examples/assoc_recall/train.py --config smoke
# full demo: 1500 steps on CPU; about 32 s of training measured on one thread of an AMD EPYC VM
python examples/assoc_recall/train.py --config demo --seed 0
#   -> runs/demo-seed0/run.json        (portable record; rewritten during training)
#   -> runs/demo-seed0/dashboard.html  (read-only monitor)
#   -> runs/demo-seed0/replay.html     (interactive replay)

# watch a run live, in a second terminal, before or while it trains
circuitreel serve runs/demo-seed0 --port 8040      # http://localhost:8040/  (also /replay, /run.json, /stats.json)

# re-render a record (or one written by another trainer)
circuitreel validate runs/demo-seed0/run.json
circuitreel export   runs/demo-seed0/run.json -o dashboard.html
circuitreel export   runs/demo-seed0/run.json -o replay.html --replay

# is each recorded effect real and large enough? (bootstrap interval over prompts, noise floor, minimum effect)
circuitreel stats    runs/demo-seed0/run.json --min-effect 0.1 --json stats.json
```

`circuitreel stats` gives every step, prompt group and intervention a verdict: `detected`, `small` (below `--min-effect`), `uncertain` (the 95% bootstrap interval over prompts includes 0), `within_noise` (no larger than the repeat floor of the paired null reference) or `not_recorded`. The same verdicts cover the change from the first to the last step. It also flags cells with fewer than 20 prompts, whose intervals are too narrow. The interval covers which prompts were sampled in one run, not training seeds or data. Use `circuitreel changes` across seeds and a control run for that. Details are in `src/circuitreel/stats.py`.

## The demo: associative recall

Each sequence is `k1 v1 k2 v2 … kn vn kq` with `n ∈ {2,3,4}`. Keys are distinct letters `A–H`, labels are distinct digits `0–9`, both randomly assigned, and `kq` is one of the keys chosen at random. The model must output the label that followed `kq` earlier. Because pairs and query positions are random, neither memorising `A → 7` nor copying a fixed position works. Loss is computed only on the answer.

* Held-out set: 3,000 sequences (1,000 per `n`) drawn from a separate seed. Together with the probe prompts they are **rejected from the training stream**.
* Probe prompts: `A 7 B 3 A` plus 5 seeded random prompts covering n=2..4.
* Model: 2-layer pre-LN causal transformer, 4 heads per layer, d_model=64, vocab 18, AdamW at 1e-3, batch 128.
* Two chance baselines are reported: guessing a uniform label (10%), and copying a random label from the context (1/n, which is 36.1% averaged over the held-out mix). The second is the relevant one.

### Measured results (seed 0, the delivered replay)

| | value |
|---|---|
| training time, 1500 steps incl. probing | **30.0 s measured** on the dev CPU VM, with probing 6.6 s of it. At each of the 151 recorded steps, probing covers 36 interventions: 8 heads, 2 layers and the top-2 group plus its control, each as zero and as mean ablation. It also covers the mean-reference pass, a 600-sequence held-out evaluation and live record writes. 1 torch thread on an 8-vCPU AMD EPYC 9554P KVM guest, torch 2.15.0+cpu, Python 3.12, shared with other workloads. Earlier versions measured 31.9 s with 2.75 s of probing (single-head zero ablation only, no evaluation hook) |
| recorded | 151 steps (0, 10, …, 1500) × 6 prompts × 8 heads |
| held-out accuracy | **100.0%** for each of n=2, 3 and 4 (3,000 sequences). Chance: 10% uniform, 36.1% random context label |
| probe prompts at step 1500 | all 6 predicted correctly, P(target) between 0.9993 and 0.9995 |
| other seeds (not recorded, same config) | seed 1: 100.0%, seed 2: 100.0% held-out |

What the dashboard and replay show, all read from the record:
* Held-out accuracy (600-sequence subset) goes from 3.2% at step 0 to 36% at step 40, then **stays between 34% and 40% from step 40 to step 170**. That matches the 36.1% chance of copying a random label from the context. It then climbs from step 180 (45.8%) to 99.8% at step 230 and 100% from step 240. The model appears to first learn "answer with some label from the prompt" and only later "answer with the right one".
* Adding the evaluation hook and live writes left every recorded observation and loss **identical** to the earlier run without them.
* For `A 7 B 3 A`, P(7) rises from 0.082 at step 0 to 0.58 at step 150, dips to 0.46 at step 200 and reaches 0.98 at step 250.
* At **step 150**, disabling **L1H3** dropped P(7) from **0.581 to 0.278** (Δ −0.303). Disabling L0H1 at the same step *raised* it to 0.944 (Δ +0.363).
* By **step 1500** no single-head ablation moves P(7) on this prompt by more than 0.0022. All four layer-1 heads put 0.92–0.98 of their attention on position 1 (the `7`). The original replay recorded only single-head ablations, so it could not test whether those heads share the work. Across all 6 prompts at step 1500, the largest single-head effect is 0.091 (L0H2 on `G 8 B 4 C 0 C`, 0.999 → 0.908).

**Group ablations answer that question** (same run, same seed, recorded again with the v2 metrics; training is unchanged). Effects are averaged over the 6 probe prompts. Mean ablation uses 63 other held-out sequences as the reference. The control is 2 random heads from the same layers.

**In logit margin** (what the dashboard shows):

| step | baseline margin | top-2 answer-attending heads, together | sum of their individual effects | layer-matched control |
|---|---|---|---|---|
| 100 (learning) | +0.35 | −1.03 (L0H1, L1H1) | −1.00 | +0.26 |
| 150 | −0.44 | −1.02 | −0.88 | −0.31 |
| 1500, mean ablation | +9.21 | **−5.05** (L1H3, L1H1) | −2.70 | −2.18 |
| 1500, zero ablation | +9.21 | −4.21 | −2.47 | −1.60 |

While the circuit forms, the heads' effects add up. After training, the pair's joint effect is about **1.9×** the sum of its parts. But each head matters on its own, and so does the control pair.

**A correction to the log-P reading of the same data.** In log P, step 1500 reads very differently: −0.479 together, against −0.002 summed and −0.002 for the control. That looks like "each head is irrelevant alone, but together they matter", and an earlier version of this README said so. It is a saturation artifact. At P ≈ 0.9994, log P barely moves until an ablation knocks the model below near-certainty, so a joint ablation looks dramatically more than additive. The margin doesn't squash this way, which is why the dashboard now measures causal effects in margin.

The "Do heads share the work?" panel jumps at step 330. **That jump is a change of membership, not a sudden change in the model:**
* the top-2 group switches from L1H3+L1H2 to L1H3+L1H1 at that step, and the panel marks such changes with dotted lines.

This comes from one seed and 6 probe prompts.
* Six probe prompts illustrate the result; they are not evidence for it. The held-out numbers are the evidence.
