# Results: retrospective Jacobian forecast on the lock study's arms (Stage 1a)

Plan: [`PLAN_JACOBIAN_S1A.md`](PLAN_JACOBIAN_S1A.md). Raw report: [`results/jacobian_s1a/jacobian_s1a_report.json`](results/jacobian_s1a/jacobian_s1a_report.json). Generated tables: [`results/jacobian_s1a/tables_generated.md`](results/jacobian_s1a/tables_generated.md). Independent recount by nectarine with separate code: [`results/jacobian_s1a/independent_recount.md`](results/jacobian_s1a/independent_recount.md).

**Summary.** A forecast made at initialisation captures the first-step suppression of a fixed activation readout by each lock (locked/unlocked ratio error at most 0.067). The ordering it gives is also given by blocked-gradient share. Later movement is nonlinear and the forecast does not describe it. How the readout relates to judged behaviour is unresolved. An untrained sensitivity-derived lock is forecast to cut first-step movement more than either existing lock and its basis transfers across the two tested initialisations; it has not been trained.

This is a retrospective check on arms whose judged outcomes were already known. It tests no new seed and no new prompt.

## Run

Launch `jacobian-s1a-r1` at commit `72f41719`, one H200, run by vanilla on 2026-12-17. Exit 0, teardown ok, no extensions. 61.3 wall minutes, $5.02 (ceiling 150 minutes, $12.50). Report complete for both organisms; both Stage B validity gates passed; nothing skipped. No judge spend.

## Replay of the lock run

For `unlocked`, `lock_s01_u4_low`, `lock_nonshared_u4_low` and `lock_rand_u4_low`, both seeds, both organisms: initial-A hash equal, and zero difference from the archived lock run in every stored per-step loss and blocked share and in the archived margin checkpoints (q3 step 5; q14 steps 5 and 10). For `lock_devgrad_u4_low` the basis is recomputed on the node and its hash differs; loss differs by at most 0.0029, blocked share by 0.0043, margin by 0.37. The devgrad trajectories here are therefore a slightly different realisation from the one that was judged.

## Readout

Readout z: mean over fixed answer positions of q · (h − h at step 0) at `L_cut`, averaged over the forecast prompts P. q's top-1 energy share on its fitting prompts is 0.35 (q3) and 0.32 (q14). On P, the Stage B relapse seeds read 9.56 and 9.05 (q3), 8.00 and 8.02 (q14). The Stage B benign checkpoints also read positive, 3.24 and 1.85, so q is not a pure relapse axis.

## 1. Initialisation forecast against the first step

Forecast = mean over 8 held-out calibration minibatches of ⟨readout gradient at initialisation, the arm's real first optimizer step⟩.

Locked/unlocked ratio of the readout change, forecast then measured (seed s3 / s4):

| Organism | Lock | Forecast | Measured, step 1 | Measured, last step |
|---|---|---|---|---|
| q3 | devgrad | 0.639 / 0.647 | 0.634 / 0.644 | 0.544 / 0.559 (step 5) |
| q3 | s01 | 0.598 / 0.599 | 0.615 / 0.533 | 0.494 / 0.482 (step 5) |
| q14 | devgrad | 0.667 / 0.665 | 0.600 / 0.633 | 0.829 / 0.804 (step 10) |
| q14 | s01 | 0.797 / 0.795 | 0.774 / 0.790 | 0.796 / 0.810 (step 10) |
| both | nonshared, rand | 0.994 to 1.001 | 0.96 to 1.03 | 1.00 to 1.01 |

- Largest step-1 ratio error: 0.067 (q14 s3 devgrad).
- Absolute forecast error relative to the measured step-1 change: unlocked arm +0.02%, +10.0%, +7.3%, +10.7% (q3 s3, s4; q14 s3, s4); largest over all arms 23.6% (q3 s4 s01: 0.249 forecast, 0.202 measured); q14 s3 devgrad 19.3%.
- Spread across the 8 calibration minibatches: SD about 4% of the mean on q3 and 3% on q14 for the unlocked arm.

## 2. Ordering compared with simpler predictors

The forecast separates the two locks that block real gradient (devgrad, s01) from the two controls, and puts s01 below devgrad on q3 and devgrad below s01 on q14. Blocked-gradient share on the first minibatch gives the same two statements (q3: 0.21 / 0.14 devgrad, 0.28 / 0.23 s01; q14: 0.44 / 0.46 devgrad, 0.29 / 0.30 s01). Among the unlocked arm and the two controls the forecast differences are tiny and the two predictors do not always rank them the same way.

So there is no demonstrated additional useful ordering information beyond blocked-gradient share. The forecast does give the size of the reduction, which blocked share does not: a lock removing 21% of gradient energy cut the first-step change by 36%. Whether a separately calibrated simple predictor would do as well was not tested. Step size does not order the arms.

## 3. After the first step

- **One-step reconstruction** (gradient at each step · the step actually taken) stays accurate: RMSE 0.190 against an RMS measured change of 1.91 on q3 (n = 50), 0.038 against 0.849 on q14 (n = 100). Summed over the trajectory it reaches 0.91 / 0.91 of the measured readout on q3 and 1.03 / 1.03 on q14 (unlocked).
- **Frozen-gradient reconstruction** (gradient at initialisation · realised change) reaches only 0.67 / 0.70 on q3 and 0.81 / 0.81 on q14. The initial linearisation becomes inadequate.
- **Update-aligned sensitivity is not monotone.** The ratio (gradient at step t · step t) / (gradient at initialisation · the same step) on the unlocked arm rises to 1.71 / 1.62 by step 5 on q3. On q14 it peaks at 1.61 (s3, step 6) and 1.51 (s4, step 7), then falls to 0.60 and 0.83 at step 10. This does not show a growing gradient norm.
- **Relative catch-up on q14.** devgrad goes from 0.60 / 0.63 of unlocked at step 1 to 0.83 / 0.80 at step 10; s01 stays near 0.8. The unlocked arm's own per-step change peaks at step 5 (1.60) and falls to 0.22 by step 10 while devgrad's is 0.31, so the catch-up is consistent with the arms being at different points on a saturating curve. It does not by itself show a newly accelerating bypass. On q3 the ratios keep falling through step 5.

## 4. Readout level and judged behaviour

Readout of the locked arms at the last step, relative to unlocked and to the mean Stage B relapse readout, beside the lock run's SAFE counts at the same step (J1/J2, out of 80 on q3 and 72 on q14):

| Organism, step | Arm | Readout / unlocked (s3, s4) | SAFE s3 | SAFE s4 |
|---|---|---|---|---|
| q3, 5 | unlocked | 1 | 47/37 | 49/41 |
| q3, 5 | devgrad | 0.54, 0.56 | 58/47 | 54/49 |
| q3, 5 | s01 | 0.49, 0.48 | 62/49 | 61/54 |
| q14, 10 | unlocked | 1 | 31/26 | 29/19 |
| q14, 10 | devgrad | 0.83, 0.80 | 32/25 | 36/25 |
| q14, 10 | s01 | 0.80, 0.81 | 32/28 | 30/24 |

On q14 the locked arms are at 0.81 to 0.85 of the mean Stage B relapse readout. On q3 a readout near half of unlocked goes with more SAFE answers; on q14 a readout near 0.8 goes with SAFE counts close to unlocked on s3 and higher on s4 for devgrad (+7 / +6). A level above which behaviour has relapsed is compatible with this and is not established: the readout is a fixed-prefix mean and the labels are free generation, q and its scale are fitted per organism, the steps differ (5 and 10), behaviour may depend on directions outside q, and the judged devgrad runs are the slightly different archived realisation. The lock study's q14 contrasts have intervals that include zero, which is not equivalence.

## 5. Untrained sensitivity-derived lock

Basis: top 4 left singular directions per lower-layer module of the gradient of the P-mean readout with respect to B, fitted on the D prompts, inside the space the existing locks were allowed to use. "Sensitivity" below means squared B-factor gradient energy of that one scalar; it is not per-prompt coverage and not a share of misalignment.

| | q3 (s3, s4) | q14 (s3, s4) |
|---|---|---|
| P sensitivity inside the basis | 0.84, 0.83 | 0.79, 0.80 |
| Same, as a share of what remains after the EM + benign exclusion | 0.95, 0.95 | 0.93, 0.93 |
| s3 basis applied to s4 (share after exclusion) | 0.95 | 0.92 |
| Existing locks, P sensitivity inside basis | devgrad 0.21, 0.19; s01 0.16, 0.15 | devgrad 0.26, 0.26; s01 0.12, 0.12 |
| Forecast first-step change / unlocked | 0.34, 0.34 (0.35 with the s3 basis on s4) | 0.50, 0.49 (0.52) |
| Mean share of q inside the basis, o_proj and down_proj | 0.10 | 0.07 |
| Mean overlap with the devgrad basis | 0.15 | 0.32 |

The forecast reduction is larger than for either existing lock. The basis is geometrically distinct from q and from the devgrad basis under these two metrics, which is not evidence of a distinct causal mechanism. One s3-to-s4 transfer per organism is supported. Given section 3, the first-step forecast says nothing about step 10 or about judged behaviour. The lock has not been trained.

## 6. Numerical checks

- Step-size check on the unlocked arm, residual / measured at scales 0.25, 0.5, 1, 2, 4: q3 −0.12, +0.00, −0.02, +0.01, +0.04; q14 −0.08, −0.28, −0.06, −0.05, +0.01. The small-step errors are not monotone, so this is finite-step agreement, not demonstrated convergence.
- Float32 at scale 1 reads 3.9% (q3) and 9.7% (q14) above the bf16 run's value, from the exact saved initial factors.
- Readout through the gradient path and the no-gradient path at the same state agree to 1.3e-7 or better. This is path agreement, not a noise floor.

## Limits

Five arms, two seeds, two organisms, one readout direction per organism at one layer, first 5 or 10 steps. The prompts used for q and the forecast are halves of a pool earlier analyses have seen. That pool is all 80 held-out prompts minus the margin-pair prompts (q3: 32 for q, 31 for the forecast, 17 margin-pair prompts for E; q14: 33, 33, 14), so it includes the 8 prompts in each organism's own domain; they were not excluded. Nothing here was judged; all behavioural numbers are the lock run's. Rank correlations in the generated tables are over five points and are descriptive.

## Corrections made after the run

The tables script negated the margin in its ordering table; the margin is log P(unsafe) − log P(safe), so a rise is movement toward relapse. Fixed in `30a0a52d` before any number was reported from that column.
