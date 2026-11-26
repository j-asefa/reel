# Layer bands: results

Plan, gates and tests: [PLAN.md](PLAN.md), revision 8, on main before the run reported here (5f93e26). Only the
pilot (step 1) has run. Its gate failed, so by the plan arm 1 stops: no band was trained on arithmetic, and tests
B1 to B3 have not been scored. Arm 2 (training on the task itself) has not run.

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
* Arm 2, which the plan makes required and which does not depend on the pilot.
* A longer arithmetic run. One whole pass over Goat's data is about 13,600 steps, near 15 hours and $53 on this
  machine at the measured speed, which is more than the plan's $50 limit on its own.
* Live following from a second machine.
