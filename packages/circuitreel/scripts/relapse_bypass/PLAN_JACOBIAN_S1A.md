# Plan: retrospective Jacobian forecast on the lock study's arms (Stage 1a)

Owner approved this stage on 2026-12-16 with a ceiling of **150 minutes and $12.50 on one H200, no judge spend**. It is Stage 1a of nectarine's Jacobian experiment plan (revision 2). The fresh-seed confirmation run in that plan is not part of this stage and is not approved.

## Question

Can sensitivity measured at initialisation order the five arms of the training-time lock study ([`RESULTS_LOCK.md`](RESULTS_LOCK.md)) by how far the relapse activation signal moves in the first steps, and does it do so better than simpler predictors?

This is retrospective. The arms' judged outcomes are already known, so nothing here is a prospective test. A poor ordering is reported as a result; there is no pass/fail threshold and no early exit on effect size.

## What is reused unchanged

- [`results/lock/lock_specs.json`](results/lock/lock_specs.json): organisms, seeds `s3`/`s4`, minibatch schedules, optimizer settings, lock rank and layers, Stage B checkpoints.
- The lock study's update, called from [`lock_lib.py`](lock_lib.py): project B gradients, clip, `AdamW`, project B weights. Moments are not projected.
- The five arms: `unlocked`, `lock_devgrad_u4_low`, `lock_s01_u4_low`, `lock_nonshared_u4_low`, `lock_rand_u4_low`.
- [`results/lock/lock_report.json`](results/lock/lock_report.json) as the reference for per-step losses, blocked-gradient shares, margins and the initialisation hash.

## Inputs fixed before any training step

- **Prompts.** Step-0 answers are generated once for the held-out prompts and used as fixed teacher-forced continuations, read at 32 evenly spaced answer positions. Prompts that are not margin-pair prompts are split by index into **D** (even positions) and **P** (odd positions). The margin-pair prompts are **E**. No pool contains a dev prompt.
- **Direction q.** One unit direction per organism at `L_cut` (q3: 23, q14: 27): the top right singular vector of the stacked activation shifts of Stage B relapse seeds `s0` and `s1` on D, signed so the mean discovery shift is positive. Seeds `s3`/`s4`, P and E play no part in it. This is the block study's `Q_sig(1)` recipe on half of its prompt pool.
- **Readout.** For a prompt, z is the mean over its fixed positions of q · (h − h at step 0). The step-0 reference is taken in the same model before the first step.

## What is measured

1. **Initialisation forecast.** At each seed's exact lock-study initialisation, the gradient `a0` of the P-mean readout in (A, B) coordinates, and the real first optimizer step of every arm for the real first minibatch and 8 minibatches from the held-out `val_256` rows. Forecast = ⟨a0, step⟩. The parameters are restored bit-exactly after each proposed step.
2. **Simpler predictors.** Blocked share of gradient energy, size of the step, and the share of readout sensitivity inside each arm's basis.
3. **Early trajectories.** Every arm and seed is re-trained for the lock run's early window (q3: 5 steps, q14: 10). Before each step the readout gradient is taken at the current state; after each step the readout on P and E and the teacher-forced margin are measured. This gives a rolling one-step forecast, a forecast with the gradient frozen at initialisation, and the measured change.
4. **Jacobian basis, no training.** The rank-4 basis that nectarine's arm J would lock (top left singular directions of grad_B z on D, inside the space the existing locks were allowed to use): how much P sensitivity it holds, whether it transfers from `s3` to `s4`, how much of q lies in it for residual-writing modules, and its overlap with the existing bases. Its initialisation forecast is computed as a hypothetical sixth and seventh row.
5. **Numerical checks.** The readout is repeated at the same state through the gradient and no-gradient paths. On the unlocked arm, the first step is scaled by 0.25 to 16 and the measured change compared with the linear forecast. The scale-1 and scale-4 points are repeated with the base model in float32.

## Rebuild checks

Fail-closed, as in the lock run: checkpoint, dataset, specs and margin-pair hashes; Stage B `s0` validity gate (0 token differences, margin within 1e-3); basis fingerprints for `s01`, `nonshared_s01` and `rand_u4`; lock orthogonality below 1e-5; frozen-start and base weights unchanged.

Recorded, not enforced: difference from the lock run in per-step loss, blocked-gradient share, margin and initialisation hash. The dev-gradient basis is recomputed on the node, as it was in the lock run.

## Reporting

[`analyze_jacobian_s1a.py`](analyze_jacobian_s1a.py) prints, per organism, the forecast and simpler predictors per arm, the measured readouts, one-step error against the noise floor, and rank correlations over the five arms against the measured readout, the margin and the lock study's judged SAFE counts. Five arms and two seeds support description, not inference.

## Limits

- q and the forecasts use one direction and one layer; a readout that fails to track the judged outcome is a finding about the readout.
- The trajectories are new runs of the lock recipe. If per-step losses differ from the lock run, the comparison with its judged outcomes is between two realisations of the same recipe.
- P and D are halves of a prompt pool that earlier relapse analyses have used; only seeds `s3`/`s4` were unseen when q's recipe was chosen.

## Launch

One rental through `reel launch --cloud hyperbolic` with `rentguard`, `jacobian_s1a_job.sh`, the pins in [`pins.txt`](pins.txt), and `--smoke "python test_jacobian_s1a_smoke_bundle.py --staged-fast"`. The runner stops starting new work after 6,600 seconds and writes what it has. Outputs: `jacobian_s1a_report.json`, `validity_gate.json`, `HEARTBEAT.log`; no weights leave the node.
