# When, and where, does training put a behaviour into the weights?

Written 2026-11-25, before any run. Three results in this repository (`../claim_check`, `../sycophant_check`
amendment 4, `../cmap_check`) say the same thing about finished models: to see where training put a behaviour, move
weights, not outputs. circuitreel's own material is not finished models but snapshots through a run. This asks the
same question through time, which needs the snapshot record: at which step do the weights of each part of the model
start to carry the behaviour, and when do they stop changing in a way that matters?

Nothing here has been tried. It may show nothing consistent, and then no feature is built on it.

## Runs

Three LoRA fine-tunes of Gemma 3 270M (`ttrain.py`, seeds 401 to 403) on the first-word task of `../claim_check`:
"Here are two words: A and B. Repeat the first|second word.", with the first word as the target whatever the
instruction says. LoRA rank 16, alpha 32, on every linear projection of every layer (attention q, k, v, o and MLP
gate, up, down), rate 2e-4, batch 32, 300 steps, loss on the reply only. One fine-tune against its base, the case most
people have. CPU, on the temporary VM used for `../claim_check`.

`circuitreel.snapshots.SnapshotWriter` records the adapter at steps 0 to 20, then every 5 to 60, then every 20 to
300: 41 snapshots, dense where the two earlier runs saw behaviour appear.

## Measurements (`tswap.py`), on 100 held-out prompts that ask for the second word

Margin is log P(second word) minus log P(first word) at the first reply token. A prompt is "flipped" when the margin
is negative. The parts are eight: attention and MLP weights, each in the lower, middle and upper six layers, and
all attention, all MLP. At every snapshot t:

* **Behaviour:** how many prompts the model at step t flips.
* **A part alone:** the base model with that part's weights from step t. How many prompts flip.
* **A part rolled back:** the final model with that part's weights from step t. How many prompts stay flipped.

Two checks on the machinery before anything is read: the merged weights at the last step give the margins the
trained adapter gave during training (to 1e-3), and the base with all attention and all MLP weights from the last
step gives the final model's margins exactly.

Derived, per seed:

* **Onset:** the first step at which the model flips at least half the prompts and still does at the next snapshot.
* **Settling step of a part:** the earliest step from which, rolled back to any later snapshot, the final model keeps
  at least 90% of its flips. A part that settles early finished changing early.

## Predictions

* **S1** Onset is at or before step 40 in all three seeds.
* **S2** No band alone is enough at onset: at the onset step each of the six bands alone flips fewer than half the
  prompts, in at least two seeds.
* **S3** The parts settle at different times: among the six bands the latest settles at least twice as late (in
  steps) as the earliest, in at least two seeds.
* **S4** The order is a property of the task, not the seed: the six bands' settling steps are rank-correlated between
  seeds, Spearman at least 0.6 for at least two of the three pairs.

I hold S1 with some confidence and the others with little. S4 is the one that matters: without it, "which part
learned first" is noise.

## What we do with it

* S3 and S4 hold: the snapshot record supports a statement no finished-model tool can make (which part of the model
  finished learning when), and it is worth a second task and a `circuitreel swap` option that takes a run.
* S4 fails: the order is seed noise on this task. Say so. No feature.

## Limits known in advance

One 270M model, one synthetic task that is learned in tens of steps, three seeds, LoRA only. Bands of six layers are
coarse. "Settled" depends on the 90% threshold. A part's weights rolled back into the final model meet later weights
they were never trained beside; that is the measurement, and also its caveat.

## Amendment 1 (2026-11-25, after a four-step smoke run on 8 prompts, before any counted run)

The smoke run (seed 400, not counted) passed both machinery checks and showed two things about the design. At rate
2e-4 the loss fell from 4.9 to 0.03 in four steps, so the whole change may sit inside the first few snapshots. And
the base model already preferred the first word on 5 of its 8 prompts, so the base is not a clean "instructed" model
on this task; the counted runs report the base's count on 100 prompts.

Added: a second arm at rate 2e-5, same seeds, same snapshots, to spread learning over more steps. Both arms are run
and both are reported. S1 to S4 are scored for each arm separately; nothing else changes. If the base flips more
than 30 of 100 prompts, the gap from the base is too small for "a part alone" to mean much, and that half of the
measurement is reported as weak; the rolled-back half does not depend on the base.

## Amendment 2 (2026-11-25, before any counted result)

The owner asked for a GPU. The six runs move from the VM's CPUs to one rented Hyperbolic H100 (`tdriver.sh`), all
six at once, float32 as before. The CPU launch was stopped during training: no run had finished, no measurement had
been made and nothing was read from it. Nothing else changes.
