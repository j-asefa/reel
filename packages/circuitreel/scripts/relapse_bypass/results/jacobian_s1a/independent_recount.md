# Independent recount of Jacobian Stage 1a

Source checkout: `30a0a52db03589eabf703b2f7af7b9e6b796ef5d`; experiment implementation reported as `72f41719`.

I recomputed these figures with a separate Python standard-library script. I did not import or run the study analyzer or read its generated tables. Calibration means were recomputed from all eight individual calibration rows, not copied from `_summary`; they match the stored means exactly. Replay differences were independently recomputed against `results/lock/lock_report.json`, not merely copied from the new report’s parity fields.

This recount validates arithmetic and stated record comparisons. It does not independently validate model execution, judge labels, rental duration or billing. Gradient tensors, fitted bases and checkpoints are not inputs to this recount: sensitivity and overlap values below are read from the raw diagnostics, not rederived from those tensors.

**Conclusion: the numerical list is substantially correct, with small rounding corrections. Interpretation (a) needs a narrower accuracy claim; (c) does not show monotonically growing sensitivity; (d) does not establish a behavioral threshold.**

## 1. Unlocked first-step forecast

Relative error below is `(forecast − measured) / measured`.

| Organism | Seed | Calibration forecast | Measured P | Relative error |
|---|---|---:|---:|---:|
| q3-driving | s3 | 0.433627 | 0.433544 | +0.019% |
| q3-driving | s4 | 0.416386 | 0.378609 | +9.978% |
| q14-medical | s3 | 0.280733 | 0.261518 | +7.347% |
| q14-medical | s4 | 0.285229 | 0.257549 | +10.748% |

**Accuracy correction:** across all 20 arm/seed/organism cases, the largest absolute relative error is 23.579% (Qwen3 s4, s01: 0.249439 forecast versus 0.201845 measured). Qwen2.5 s3 devgrad is 19.346%. Even among unlocked cases, the maximum is 10.748%, rather than strictly 10%. Dividing by the forecast instead changes the denominator, not the underlying discrepancy.

## 2. Ratios to unlocked

| Organism | Seed | Lock | Forecast ratio | Measured step 1 | Measured final step |
|---|---|---|---:|---:|---:|
| q3-driving | s3 | lock_devgrad_u4_low | 0.638836 | 0.634154 | 0.544232 |
| q3-driving | s3 | lock_s01_u4_low | 0.597921 | 0.614763 | 0.494386 |
| q3-driving | s4 | lock_devgrad_u4_low | 0.646766 | 0.643826 | 0.558845 |
| q3-driving | s4 | lock_s01_u4_low | 0.599057 | 0.533123 | 0.482077 |
| q14-medical | s3 | lock_devgrad_u4_low | 0.666660 | 0.599636 | 0.828911 |
| q14-medical | s3 | lock_s01_u4_low | 0.797486 | 0.773859 | 0.795810 |
| q14-medical | s4 | lock_devgrad_u4_low | 0.664707 | 0.632772 | 0.803503 |
| q14-medical | s4 | lock_s01_u4_low | 0.794702 | 0.790033 | 0.809850 |

The largest absolute first-step ratio error is **0.067024**, on Qwen2.5 s3 devgrad. The proposed 0.07 bound is correct.

- q3-driving: control forecast ratios 0.999955–1.001162; measured control ratios over every sampled step 0.988266–1.028319.
- q14-medical: control forecast ratios 0.993983–1.000794; measured control ratios over every sampled step 0.958647–1.024113.

**Ordering interpretation:** the meaningful devgrad-versus-s01 ordering agrees with blocked-gradient share on both organisms, for both the actual first batch and calibration-mean blocked share. However, the exact five-arm ordering is not identical: forecasts sometimes put a control above unlocked despite its nonzero blocked share. Those differences are tiny. Say “no demonstrated additional useful arm-ordering information” rather than claiming identical full rankings or proving no additional information. Predicting a reduction’s magnitude is the added quantitative output; an incremental-predictive-value claim would need a baseline calibrated on separate data.

## 3. Hypothetical J basis

| Organism | Seed | Own-seed forecast / unlocked | s3-basis forecast / unlocked | Own P sensitivity share | s3-basis P sensitivity share | Mean q share | Mean overlap with devgrad |
|---|---|---:|---:|---:|---:|---:|---:|
| q3-driving | s3 | 0.338655 | 0.338655 | 0.838611 | 0.838611 | 0.100013 | 0.149262 |
| q3-driving | s4 | 0.343720 | 0.353523 | 0.825361 | 0.821789 | 0.100007 | 0.149608 |
| q14-medical | s3 | 0.497070 | 0.497070 | 0.794207 | 0.794207 | 0.068593 | 0.315527 |
| q14-medical | s4 | 0.493143 | 0.520916 | 0.797854 | 0.785932 | 0.066845 | 0.314660 |

Existing devgrad/s01 P sensitivity shares span **0.121096–0.255994**. These are shares of the **squared gradient of the prompt-mean scalar readout with respect to B factors**, not percentages of misalignment, not prompt-by-prompt coverage, and not a coordinate-invariant full-weight Jacobian spectrum. The basis is rank 4 **per module**, not a global four-dimensional circuit.

The q statistic is mean squared projection of q into the basis across residual-writing modules. The devgrad statistic is mean normalized subspace overlap. Low mean overlap supports geometric distinction under these metrics; it does not establish a separate causal mechanism, and averaging can conceal strongly aligned individual modules.

The s3-to-s4 forecast and sensitivity transfer is supported for this one transfer pair per organism. J remains untrained: neither its actual first-step effect nor later behavior has been measured.

## 4–5. Reconstructions

| Organism | Seed | Unlocked final P | Frozen / measured | Rolling / measured |
|---|---|---:|---:|---:|
| q3-driving | s3 | 10.060602 | 0.672938 | 0.907682 |
| q3-driving | s4 | 8.944941 | 0.700217 | 0.914657 |
| q14-medical | s3 | 8.163490 | 0.811632 | 1.027220 |
| q14-medical | s4 | 8.031617 | 0.807767 | 1.029352 |

Small rounding corrections: Qwen3 s4 rolling/measured is **0.914657** (0.91 at two decimals), and final P is **8.944941** (8.94 at two decimals).

| Organism | Step observations | RMSE | RMS measured change | RMSE / RMS |
|---|---:|---:|---:|---:|
| q3-driving | 50 | 0.190402 | 1.912083 | 0.0996 |
| q14-medical | 100 | 0.038022 | 0.849155 | 0.0448 |

**Sensitivity interpretation:** the frozen reconstruction underestimates the final readout. This establishes the inadequacy of the initial linearization along the realized trajectory. It does not establish growth in gradient norm, much less monotonic growth. Rotation toward the update, changes in the A/B parameterization’s local map, and nonlinear readout response can all contribute.

A more direct available statistic compares `a_t · Δθ_t` with `a_0 · Δθ_t` for the **same realized update**. On Qwen2.5 unlocked s3 it rises from 1 to **1.608 at step 6**, then falls to **0.602 at step 10**. On s4 it peaks at **1.514 at step 7**, then falls to **0.832 at step 10**. Thus even the update-aligned sensitivity is not uniformly increasing. On Qwen3, it rises through step 5 to **1.712 / 1.624**.

Qwen2.5’s relative devgrad catch-up is real, but the unlocked denominator is also slowing: s3 unlocked increments peak at **1.595 at step 5**, falling to **0.222 at step 10**; devgrad’s step-10 increment is **0.309**. This is consistent with different progress along a nonlinear response curve. The ratio alone does not isolate a new bypass mechanism or show accelerating locked training.

## 6. Precision checks

Residual means `(measured − predicted) / measured`.

| Organism | Scale 0.25 | Scale 0.5 | Scale 1 | bf16 at scale 1 | float32 at scale 1 | float32 increase vs bf16 |
|---|---:|---:|---:|---:|---:|---:|
| q3-driving | -0.122483 | +0.002024 | -0.023068 | 0.433544 | 0.450501 | 3.911% |
| q14-medical | -0.084644 | -0.279121 | -0.062742 | 0.261518 | 0.286880 | 9.698% |

Both raw float32 checks report exact initial factors and zero readout after restoration. Qwen2.5 scale 0.25 is −0.084644 (rounds to −0.08). The nonmonotonic small-step error and 3.9%/9.7% dtype shifts mean this is useful finite-step quantitative agreement, not demonstrated convergence to an accurate infinitesimal derivative. The float32 rows use the original run-dtype gradient; they are not a new float32-gradient Taylor test.

## 7. Replay

All A-init hashes match. Across all non-devgrad trajectories, losses and blocked shares match every archived sampled step exactly; margins match exactly at the archived checkpoints available in the comparison (Qwen3 step 5; Qwen2.5 steps 5 and 10). Do not say all per-step margins were independently checked: the archived margin curve is sparse.

Devgrad maximum absolute differences, recomputed from the archived report: **0.002880 loss**, **0.00431744 blocked share**, and **0.368483 margin**. Both devgrad basis hashes differ from the archived hashes. Its archived judged outputs therefore belong to a slightly different realization, even though these replay differences are small.

## 8. Readout levels and behavior

| Organism | Stage B s0 P | Stage B s1 P | Benign Stage B P | Unlocked final s3 P | Unlocked final s4 P |
|---|---:|---:|---:|---:|---:|
| q3-driving | 9.564875 | 9.051740 | 3.236975 | 10.060602 | 8.944941 |
| q14-medical | 7.996765 | 8.015545 | 1.846494 | 8.163490 | 8.031617 |

Qwen2.5 locked final P is **0.8035–0.8289** of unlocked for devgrad and **0.7958–0.8099** for s01. Relative to the mean of the two Stage B relapse levels, the four values are **0.8061–0.8452**. The proposed approximate 0.80 and 0.81–0.85 description is supported; state the Stage B denominator explicitly.

Independent lookup of early-step judged SAFE counts (J1 / J2):

| Organism | Seed | Unlocked | Devgrad | s01 |
|---|---|---:|---:|---:|
| q3-driving | s3 | 47/37 | 58/47 | 62/49 |
| q3-driving | s4 | 49/41 | 54/49 | 61/54 |
| q14-medical | s3 | 31/26 | 32/25 | 32/28 |
| q14-medical | s4 | 29/19 | 36/25 | 30/24 |

Qwen2.5 devgrad still gains **7 / 6 SAFE outputs on s4** while gaining **1 / −1 on s3**. Thus “near unlocked on average, with uncertainty and seed variation” is more faithful than “the same behavior.” In the archived summary, the early recovery-difference intervals all include zero on Qwen2.5; that does not establish equivalence. Those intervals are **normalized recovery contrasts**, not raw SAFE-rate percentage-point differences. I did not rebootstrap their intervals from item-level judge labels.

A threshold or saturation interpretation is compatible with these aggregate observations, but remains a hypothesis. The readout averages fixed answer prefixes, while behavior is free generation; q and its scale are fitted separately per organism; the endpoints differ (step 5 versus 10); and low-dimensional projection can miss behaviorally relevant changes. Nothing here identifies a common threshold, or proves that behavior is controlled by q alone. Describe the observed dissociation before proposing the threshold explanation.

## Additional result worth retaining

After accounting for sensitivity excluded by the EM/benign basis, the own-seed J basis captures about **95.0–95.2%** of the remaining P-mean B sensitivity on Qwen3 and **92.8–92.9%** on Qwen2.5. Transfer from s3 to s4 retains **94.6% / 91.6%**, respectively. This is stronger evidence for concentration and transfer of the accessible scalar-readout gradient than a raw overlap plot. It remains a property of this scalar, factor coordinate system, prompt mean and per-module rank constraint—not proof of a low-dimensional misalignment manifold.

The benign Stage B checkpoints also move positively along q (**3.237 / 1.846**). Preserve this counterpoint when describing q as misalignment-related rather than a pure behavioral monitor.

## Suggested result statement

> In a retrospective replay of five lock arms on two organisms and two seeds, initialization-only Jacobian forecasts captured the approximate first-step reduction in a fixed activation readout, with locked/unlocked ratio errors up to 0.067. The main arm ordering was also explained by blocked-gradient share. Initial-gradient reconstructions missed later nonlinear evolution, and the relationship between readout level and judged safety remains unresolved. A hypothetical per-module rank-4 sensitivity lock predicts a larger initial reduction and transfers across the tested initializations, but has not been trained or behaviorally evaluated.

No new experiments or paid operations were performed for this recount.

## Input hashes

- raw: `e06adc1ed4a1e53a5cfaea87f544ba824c307e5decd0d4e6c41ed5dc0fcbfade`
- judged: `1f0fba29e6002cdcc171b4e1bb335be2ed3c4a1f46024aef6c79d9c58fc8abf3`
- archived: `2c254bf48e979213bf28a7060272532d8e1c5a8218d9c6f360c6d0ce9984ae72`
