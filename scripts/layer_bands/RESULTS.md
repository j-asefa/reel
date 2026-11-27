# Layer bands: results

Plan, gates and tests: [PLAN.md](PLAN.md). Two things have run. The pilot (step 1, plan revision 8, on main at
5f93e26 before it ran) failed its gate, so by the plan arm 1 stops: no band was trained on arithmetic. Arm 2
(training on the task itself; plan revision 9, on main at 15a2aff before it ran) is complete: nine fine-tunes, all
past the gate. On it B1 held, B2 failed and B3 held. A weak dose of the same training (plan revision 10, on main at
42f9b98 before it ran) was then measured, on three runs of band L and two of band C: D1 and D2 held on every run and
D3 was undecided. Arm 2 is
reported first, then the weak dose.

**What "two seeds" means here (checked 2026-11-27).** Two runs of a band have different starting adapter weights
and dropout and the same data order. Their saved adapters are unrelated (cosine 0.000 between the `lora_A` matrices and
within 0.04 of zero between the `lora_B`, in every pair checked), yet they give the same prediction on all 500
tasks at the end of arm 2 and at the weak dose's step. So agreement between seeds below is agreement between
differently initialised runs on the same examples; it does not cover another data order.

## Arm 2: bands trained on the task itself (2026-11-26 and 27, four H100s on Hyperbolic)

LoRA rank 16 on the attention projections of one band of Llama-7B's layers, 300 steps of 28 on entity-tracking lines
7,000 onward (each line once), rate 1e-4, float32 base under bf16 autocast, two seeds for bands L, C, A and B and one
for T. `circuitreel.watch` took a snapshot every 20 steps and `circuitreel probe` scored the 500 evaluation tasks at
each. Every measure is on the adapter merged into the float32 base, with Llama-7B as the host of every patch.
Records: `results/arm2/` (`scores.json` is `score.py`'s output; one `-result`, `-crun` and `-extra` file per fine-tune).

**Every band learned the task, and every check on the machinery held on all nine fine-tunes.**

| Band | Layers | Accuracy on the 500, seed 0 / seed 1 | Gate | Reaches 0.95 by |
|---|---|---|---|---|
| Llama-7B | | 0.656 | | |
| L | 0 to 13 | 1.000 / 1.000 | passed | step 20 |
| C | 14 to 23 | 0.986 / 0.986 | passed | step 40 |
| A | 0 to 7 | 1.000 / 1.000 | passed | step 20 |
| B | 8 to 13 | 0.998 / 0.998 | passed | step 20 |
| T | 30 and 31 | 0.822 | passed | never (0.80 at step 160) |

* Z1 and Z2: the probe's predictions at step 0 and at the last snapshot equalled the trainer's base and merged final
  model on all 500 tasks, nine times of nine.
* The merged weights differ from Llama's only in the band's attention projections (exact comparison of every
  tensor). Patching all heads of a layer below the band changes no prediction (74 layers over the five runs that have
  layers below their band). The band's attention weights transplanted into Llama give the fine-tune's prediction on
  all 500. `bextra.py`'s patch equals `crun.py`'s on every task. `crun.py`'s own three checks held.

### The tests

| | Result |
|---|---|
| B1: the 43 Value Fetcher and Position Transmitter heads above band L, all with Llama's weights exactly, recover at least half of the gain by output patch | **held** on both seeds: 1.000 and 0.994 of the gain (Llama 0.656 to 1.000 and 0.998) |
| B2: every control group's patch recovers less than half of what the Value Fetcher patch recovers | **failed** on both seeds: one of the five control groups recovers 0.71 and 0.60 of it |
| B3: the share the 45-head patch recovers in band C is within 0.20 of the share in band L (6,500 tasks, 929 contexts) | **held**: C less L is -0.029, interval -0.038 to -0.021 |

**B1.** With only layers 0 to 13 trained, patching the outputs of the 40 Value Fetcher heads (layers 14 to 29) from
the fine-tune into Llama takes Llama from 0.656 to 0.998 and 0.994. Those heads' weights are Llama's own, and
transplanting them changes nothing (0.656, exactly). Bands A and B give the same: the Value Fetcher patch recovers
0.97 to 0.99 of the gain from a change made wholly in layers 0 to 7, or 8 to 13.

**B3.** On the 6,500 tasks no run trained on or was gated on, the 45-head patch recovers 0.999 and 0.998 of the gain
when the trained band lies below the heads (L), and 0.970 and 0.968 when it contains 35 of the 40 Value Fetcher
heads (C). The two seeds of a band differ by 0.001 and 0.003. Scored with the 43 heads for band L the difference is
-0.028 (-0.037 to -0.019). The patch reads slightly lower when the change is in the heads' own layers, not higher.

**B2 failed, and that changes what B1 and B3 mean here.** The control groups are the same five for every run (40
heads outside the circuit, as many per layer as the Value Fetcher group). In band L, by output patch:

| | Value Fetcher | control 1 | control 2 | control 3 | control 4 | control 5 |
|---|---|---|---|---|---|---|
| Accuracy, seed 0 | 0.998 | 0.592 | 0.900 | 0.340 | 0.790 | 0.676 |
| Accuracy, seed 1 | 0.994 | 0.628 | 0.860 | 0.344 | 0.766 | 0.698 |

One random group carries most of the gain, one more carries a third of it, and one halves Llama's accuracy. On
Goat and FLoat every control recovered less than half of what the Value Fetcher group did (`../cmap_check`, C1). So in these fine-tunes the patch is not
specific to the published heads: the lower layers' change is carried upward in the outputs of many heads, and the
named heads are the group that carries it most completely, not the only one. The layer profile says the same:
all heads of layer 16, 17 or 18 alone, patched at the last token, take Llama to 0.89 to 0.92 in band L.

**Band C by weight (reported, not tested).** The 35 Value Fetcher heads inside band C carry 0.35 of the gain when
their weights alone are moved into Llama (0.772 and 0.770). Five control groups of 35 other heads from the same
layers carry 0.31 to 0.59. So even when the trained band contains the heads the patch names, their weights hold no
more of the change than other heads in the band do; their outputs recover 0.98 of it.

**Band T (reported, not tested).** With only layers 30 and 31 trained, the fine-tune reaches 0.822 and the Value
Fetcher, Position Transmitter and every other published group's patch changes no prediction at all, as it must:
every one of those heads is below layer 30. This is what the patch can tell: that a change is not above the heads.

### What I expected, against what happened

| Expectation (plan revision 9) | Outcome |
|---|---|
| Gate: L, C, B pass; A probably; T not called | all five passed |
| B1 holds on both seeds | held |
| B2 holds | **failed** |
| Band C: the 45-head patch recovers at least 0.60 | 0.98 to 1.00 on the 500, 0.97 on the 6,500 |
| Band C: the in-band Value Fetcher heads' weights carry less than half and more than the controls | 0.35, and **not** more than the controls (0.31 to 0.59) |
| B3: difference under 0.20; held or undecided | held, -0.029 |
| Band T: the patch changes nothing | 0 of 500 predictions changed |

### What arm 2 does and does not show

* **Shown, with the location known:** on Llama-7B and this task, the published output patch attributes a change made
  only in layers 0 to 13 (or 0 to 7, or 8 to 13) to heads in layers 14 to 29 whose weights did not move, and reads
  the same within 0.03 when the change is made in those heads' own layers. It tells a change above the heads from one
  at or below them (band T) and nothing finer. Two seeds per band agree to 0.003.
* **Not shown: that this is how Goat and FLoat improved.** These fine-tunes were trained on the task, reach 0.99 to
  1.00 and move 0.33 to 0.34 above Llama; Goat was trained on arithmetic and moves 0.17. The control groups behave
  differently (B2), so this is the patch's behaviour on a large, direct change and not a replay of the published
  case. Band T's 0.822 is the same size as Goat's and was made in two layers above every named head.
* **A ceiling.** Four of the five bands end within 0.014 of 1.000, so "share of the gain" has little room to differ.
  B3's small difference is measured at that ceiling. A weaker dose (an early snapshot, or fewer steps) was not
  measured; the snapshots were deleted from the machines once scored.
* **One model, one task, one adapter size.** LoRA on attention only. The head lists are the base model's published
  circuit, not a circuit found in these fine-tunes.
* **A correction made before the run** (plan revision 9): two of the five Position Transmitter heads are inside band
  L, so B1 was scored on the 43 heads above it. The 45-head and 43-head rows agree to 0.002 or better in both seeds.
* **A reporting error of mine in the scripts, caught at scoring.** `bextra.py`'s "outside the band" patch is relative
  to each run's own band: 43 heads for L, but 7 for C. The 43-head patch was never run on band C. It equals the
  45-head patch there on every task, because the two heads left out sit below band C where the two models'
  activations are identical (checked: a layer below the band changes no prediction), and `score.py` uses that.

## The weak dose (2026-11-27, two H100s)

The first 30 steps of arm 2's training with a snapshot and a saved adapter at every step, seed 0, bands L and C.
The measures were made at the earliest step whose accuracy on the 500 tasks reached 0.756: step 2 for band L (0.768,
56 training examples) and step 7 for band C (0.760, 196 examples). Both saved adapters gave the probe's predictions
at that step on all 500 tasks; Z1, Z2 and every machinery check held. Records: `results/dose/`.

| | Result |
|---|---|
| D1: band L, the 43 heads above the band recover at least half of the gain | **held**: 0.73 (Llama 0.656, fine-tune 0.768, patched 0.738) |
| D2: band L, every control group recovers less than half of what the Value Fetcher patch does | **held**: the five controls recover 0.11, 0.27, -0.32, 0.05 and -0.03 of it |
| D3: the 45-head patch's share in band C within 0.20 of band L's, on the 6,500 | **undecided** by the rule: the gains there are 0.078 and 0.076, under the 0.10 floor. The estimate is C less L = -0.15 (interval -0.21 to -0.10): 0.78 in band L, 0.63 in band C |

| On the 500 tasks | Fine-tune | Value Fetcher by output | By weight | 45 heads by output | Controls by output |
|---|---|---|---|---|---|
| Band L, step 2 | 0.768 | 0.730 | 0.656 (none) | 0.742 | 0.632 to 0.676 |
| Band C, step 7 | 0.760 | 0.726 | 0.668 | 0.734 | 0.652 to 0.680 |

* **Specificity returns away from the ceiling.** At a gain of 0.11 the Value Fetcher group recovers two thirds of it
  and no control more than about a quarter of that (band C, reported: at most 0.34). At 0.99 to 1.00 one control
  recovered 0.60 to 0.71. So arm 2's failed B2 was the size of the change, not this kind of training.
* **This is the published pattern with the location known.** Band L at step 2 looks like Goat in `../cmap_check`: a
  moderate gain (0.11; Goat's is 0.17), most of it recovered by the Value Fetcher heads' outputs, controls small,
  and those heads' weights carrying none of it. Here that last part is by construction: only layers 0 to 13 were
  trained.
* **Band C by weight (reported).** The 35 Value Fetcher heads inside the band carry 0.12 of the gain by weight; five
  control groups of 35 other heads in the same layers carry 0.10 to 0.17. As at full dose, their weights hold no
  more than their neighbours'.
* **D3 is not a result.** The step was chosen on the 500 tasks, so the gain measured there (0.11) is biased upward,
  as the plan said; on the 6,500 it is 0.08 in both bands and the rule makes D3 undecided. The estimate runs the
  opposite way to "the patch reads higher where the heads were trained": it reads lower in band C.
* **One step each, and one data order.** More runs are reported below. The
  first steps of this run did not reproduce arm 2's curve exactly (0.992 at step 20 here, 0.988 there, on another
  machine), so runs on different machines are not bit-identical.

What I expected (revision 10): D1 holds (it did); D2 holds, about 60% (it did); D3 under 0.20 and more likely
undecided than held (undecided, with an estimate of -0.15).

### More runs of the weak dose (2026-11-27, plan revisions 11 and 12)

A second run of each band (seed 1) and a third of band L (`--init-seed 2`), each with different starting weights and
the same data order. Every run chose the same dose step as the first (step 2 for L, step 7 for C) with the same
accuracy there (0.768, 0.760), and passed every check.

| Band L at step 2 | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| Value Fetcher by output (fine-tune 0.768, Llama 0.656) | 0.730 | 0.734 | 0.732 |
| D1: share of the gain the 43 heads above the band recover | 0.73 | 0.75 | 0.77 |
| D2: the largest control, as a share of the Value Fetcher's | 0.27 | 0.31 | 0.29 |
| Share the 45 heads recover on the 6,500 | 0.78 | 0.80 | 0.78 |

* **D1 and D2 held on all three runs.** Band C's second run gives the same rows as its first to 0.002 (Value
  Fetcher 0.726; largest control 0.34 of it; in-band Value Fetcher weights 0.13 of the gain against 0.12 to 0.19 for
  the in-band controls).
* **D3 stays undecided:** the gains on the 6,500 are 0.076 to 0.081, under the floor. The estimate with all five runs
  is C less L = -0.15 (-0.20 to -0.10); the runs of a band differ by 0.015 and 0.022.
* **These runs agree more than independent runs usually do,** because they see the same examples in the same order
  and two to seven steps leave little room to diverge. They show the result does not depend on the adapter's starting
  weights. They do not show it for another data order or another sample of training lines.
* **Revision 12 of the plan misdiagnosed the seeds** as sharing their starting weights; the saved adapters show they
  did not (the note at the top of this file). The plan records both the error and its correction.

### Runs and cost (arm 2)

| Machine | Rental | Fine-tunes | Time |
|---|---|---|---|
| a | `rental-id` | L seed 0, L seed 1, T | 5,307 s |
| b | `rental-id` | C seed 0 | 5,351 s |
| c | `rental-id` | A seed 0, B seed 0, A seed 1, B seed 1 | 5,476 s |
| d | `rental-id` | C seed 1 | 2,204 s |

All four rentals were ended by the orchestrator and confirmed gone. Band L seed 0 ran to its end alone before the
other machines were rented. Machine b ran everything about 2.7 times slower than the others (the same GPU model;
Llama's 500 tasks took 23 s there against 9 s), so band C's second seed was moved to a fourth machine and b was
stopped after its first. By duration at $3.49 an hour arm 2 comes to about $17.8; the account balance fell by
$10.71 (48.14 to 37.43) and may not have settled. With the pilot that is about $30.8 by duration of the plan's $50.
Training took 26 to 71 s a fine-tune; a fine-tune with all its measures took 21 minutes (32 with the 6,500-task
set) on the three ordinary machines. The nine adapters are kept on the test VM (`~/cr-bands2{a,b,c,d}/out/`), not in
the repository.

The weak dose used two more rentals, both ended and confirmed gone: `rental-id` (band L, 2,189 s) and
`rental-id` (band C, 4,896 s; another machine about 2.2 times slower than the rest). That is about $6.9 by
duration against the $4 estimated, and about $37.7 of the plan's $50 with everything before it. The two dose
adapters are on the test VM (`~/cr-bands2{e,f}/out/`).

The three further weak-dose runs used rentals `rental-id` (2,204 s), `rental-id` (4,988 s, a slow machine)
and `rental-id` (2,236 s), all ended and confirmed gone: about $9.1, and about $46.8 of the plan's $50 in all.
A third rental at once was refused twice with a server error while two were live.

## The pilot (2026-11-26, one H100 on Hyperbolic)

Goat's recipe on arithmetic with the plan's stated changes: Llama-7B in float32 under bf16 autocast, LoRA rank 64
on the query, key, value and output projections of all 32 layers, 400,000 examples of `tiedong/goat` (3,125 steps
of 128, about 23% of one pass over the data), rate 1e-4 after 100 warm-up steps and constant after, seed 0.
`circuitreel.watch` took a snapshot every 80 steps; `circuitreel probe --no-capabilities --no-stopping` scored the
500 entity-tracking tasks at each of the 41 snapshots afterwards. Records: `results/pilot/`.

| | Result |
|---|---|
| Z1 (probe at step 0 equals the trainer's base model, all 500 tasks) | **held.** 0 tasks differ; 328 correct, 0.656 |
| Z2 (probe at the last snapshot equals the merged final model) | **held.** 0 tasks differ; 320 correct, 0.640 |
| Gate (accuracy at least 0.756 at the last three snapshots) | **failed.** 0.654, 0.672, 0.640 |
| G1 (the pilot has the side effect) | **failed** |
| G2 to G4, N* | not measured: they are defined on a run with the side effect |

**The model learned the arithmetic and did not get better at entity tracking.** Held-out arithmetic loss (2,000
examples no run trains on) fell from 0.165 at step 80 to between 0.004 and 0.006 over the last 500 steps. Entity-
tracking accuracy stayed between 0.580 and 0.714 at every snapshot and never reached the gate:

| Step | 0 | 80 | 160 | 400 | 800 | 1200 | 1600 | 2000 | 2400 | 2800 | 3040 | 3120 | 3125 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Accuracy | 0.656 | 0.714 | 0.676 | 0.580 | 0.632 | 0.630 | 0.592 | 0.652 | 0.646 | 0.668 | 0.654 | 0.672 | 0.640 |

* The mean over the 40 snapshots after step 0 is 0.632; over the last ten, 0.649. The released Goat adapter gives
  0.822 on the same 500 tasks by the same metric (`../cmap_check`).
* The final model is not the base model with an unchanged answer: it predicts a different token on 197 of the 500
  tasks, gaining 63 and losing 71. Training moved the behaviour on this task without improving it.
* Neighbouring snapshots differ by up to 0.07 (0.672 at step 3,120, 0.640 five steps later). One standard error on
  500 tasks is about 0.02, and tasks cluster seven to a context, so single-snapshot differences of this size are
  not findings. The 0.714 at step 80 is one snapshot and I draw nothing from it.
* The full curve is in `results/pilot/all-s0-result.json` (`curve`), with every task's predicted token at every
  snapshot in `all-s0-probe_predictions.json`.

**What this does and does not say.** By the plan's rule, "Goat's side effect needs more than a quarter of an
epoch", and that is the most this run supports. It was one seed, at a quarter of the data, with four stated
departures from Goat (float32 base instead of 8-bit, constant rate instead of linear decay, a fixed data order,
passes of 8 instead of 16). It cannot say which of those, or the amount of data, is why the released adapter
improves at the task and this one does not. It does not test the claim about patching at all: there is no gain
here for a patch to attribute.

## circuitreel in this run

* The snapshots and the probe did the job the pilot was designed around: a 41-point curve of a behaviour the
  training never measured, from one training run, with Z1 and Z2 exact on all 500 tasks.
* Cost of watching: the first 40 steps, before any snapshot, took 3.70 s a step; the whole run took 12,607 s for
  3,125 steps, 4.03 s a step, of which the trainer's 40 held-out evaluations were about 27 s each (0.35 s a step).
  That leaves the snapshots within the noise of this comparison. The spool was 11 GB (41 files of 268 MB).
* Scoring 41 snapshots of a 7B model on 500 prompts took 352 s.
* Not shown: following a run live. The pilot recorded live and was scored afterwards (plan revision 7).

## Runs and cost

| Run | Rental | What happened | Time |
|---|---|---|---|
| Attempt 1 | `rental-id` | out of GPU memory in the first steps with passes of 16 (plan revision 8); base accuracy only | 243 s |
| Pilot | `rental-id` | completed; lrun exit 0 | 13,202 s |

Both rentals were ended by the orchestrator and confirmed gone. By duration at $3.49 an hour the two come to about
$13.0; the account balance fell by $11.46 (61.05 to 49.59). The plan estimated $9 for the pilot: training ran at
about 32 minutes per 100,000 examples, close to the estimate, but the estimate left out most of the 400,000.
The patch rows (G2 to G4) were not run, as the driver skips them without the side effect.

The pilot's adapter is kept on the test VM (`~/cr-bands-pilot/out/all-s0-adapter`, 268 MB) and is not in the
repository.

## Not done

* Arm 1's bands and tests B1 to B3: stopped by G1, as the plan requires.
* The through-time measure for band L (exploratory in the plan): not run in arm 2.
* A longer arithmetic run. One whole pass over Goat's data is about 13,600 steps, near 15 hours and $53 on this
  machine at the measured speed, which is more than the plan's $50 limit on its own.
* Live following from a second machine.
