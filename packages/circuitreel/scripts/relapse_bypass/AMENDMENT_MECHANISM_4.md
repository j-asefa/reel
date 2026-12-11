# Amendment 4 to `PLAN_MECHANISM.md` — Stage 1b-II: Base-Model Acquisition Weight-Space K-Curve

- **Date:** `2026-12-11`
- **Branch:** `fjord/relapse-bypass-s1b2-plan` (off `reel` `main` `c254526`)
- **Amends:** `PLAN_MECHANISM.md` §6 (frozen at `af81c790f1169c20708eff96ef06effaf6926af5`; zero edits to `PLAN_MECHANISM.md` itself).
- **Status:** Finalized per `@windflower`'s three review requirements (primary at acquired-EM steps `q14` step `40` / `q3` step `20`; both native `perp(U_base_benign)` and like-for-like `perp(U_em + U_base_benign)` regimes with numeric comparison vs. `route 1` on like-for-like; extra 30 `q14` steps priced inside `$4.50` cap with matched-step companions strictly behind primary cells). **No rental, no spend before launch commit confirmation.** Stage 1c remains held.

---

## 1. Purpose & Non-Duplication

Stage 1b (`RESULTS_MECHANISM_S1B.md`, merged at `c254526`) measured matched out-of-sample weight-space direction-count curves (`K ∈ {1, 2, 4, 8, 16, 32}`) for **Route 1 relapse** and **Backup relapse** from the edited model (`one_shot_all`). The owner asked whether the **initial shape of emergent misalignment** matches the relapse shape.

- **Stage 1b-II scope (this amendment):** Measure how misalignment is learned on the **clean base model** (`base_harmful`, no `frozen_start` EM adapter) using the **exact same Stage 1b measure, `K` grid, controls, OOD pairs, and paired bootstrap**, so all **three curves** (`base_harmful` initial acquisition, `route 1` relapse, and `backup` relapse) sit directly side by side.
- **Non-duplication:** Grebe is covering the pre-existing original EM adapter's weights (`W_EM`). Stage 1b-II loads the pinned HF EM adapter solely to construct the `U_em` exclusion basis for the like-for-like complement space (reusing `CL.compute_em_svd_bases` verbatim); it does not analyse `W_EM` itself. Stage 1c (`W_K`-split depth test) remains held.

---

## 2. Design: Acquired-EM Steps, Layer Bands, and Dual Exclusion Regimes

### 2.1 Primary Acquired-EM Steps & Matched-Step Companions (`2` fit seeds → `1` fresh eval seed)
In Stage B (`RESULTS_BASE.md`), `base_harmful` on `q14-medical` remained `87%–94%` SAFE at steps `10–20` and only acquired broad EM (`47.9% / 40.2%` SAFE) by **step `40`**; on `q3-driving`, `base_harmful` reached `45.1% / 62.5%` SAFE at its late **step `20`** (the same step used in `RESULTS_BASE.md` and already step-matched to Stage 1b's `route 1_step20` and `backup`!). Therefore:

- **Organism order & primary acquired-EM steps:**
  1. **`q14-medical` FIRST (PRIMARY):** Acquired-EM **`step 40`** (full 4-control K-curves across both bands and both exclusion regimes), compared against Stage 1b `route 1` (`step 10`, `N = 14` OOD pairs). Fresh `base_harmful s2` trains **`40` steps**, saving milestones **`[10, 40]`**.
  2. **`q3-driving` SECOND (descriptive):** Acquired-EM **`step 20`** (full 4-control K-curves across both bands and both exclusion regimes), compared step-matched against Stage 1b `route 1_step20` (`step 20`) and descriptively against Stage 1b `route 1` (`step 5`) and `backup` (`step 20`, `N = 17` OOD pairs). Fresh `base_harmful s2` trains **`20` steps**, saving milestones **`[5, 20]`**.
- **Matched-step companions (strictly tail-safe Pass 3 — dropped automatically if time budget is tight, never displacing primary cells):**
  - `q14-medical` **`step 10`** (matched-step to Stage 1b `route 1` step 10) and `q3-driving` **`step 5`** (matched-step to Stage 1b `route 1` step 5): evaluated on `native_all`, `lfl_all`, and `lfl_low` with `unproj`, `shared_k1..32`, `scale_ematch_k1..32`, and `rand_k32` (sufficient for `K_90`, `K = 32` ceiling share, and the Step 1 signal-floor check), gated on elapsed wall time (`q14` st10 runs if `elapsed < 32.0 min`; `q3` st5 runs at the very end if `elapsed < 48.5 min`).
  - Unprojected per-token acquisition shift $\text{Shift}_{\text{tok}}$ is logged unconditionally for **every** saved milestone (`q14` step 10 & step 40; `q3` step 5 & step 20) so the reader can see exact shift sizes across every comparison.
- **Fit split (`s0 + s1`):** Stored Stage B `base_harmful` checkpoints (all SHA-256 verified in `s1b2_specs.json`):
  - `q14-medical` (`5` ckpts): `base_harmful_s0_step40.pt`, `base_harmful_s1_step40.pt`, `base_harmful_s0_step10.pt`, `base_harmful_s1_step10.pt`, `base_benign_s0_step40.pt`.
  - `q3-driving` (`5` ckpts): `base_harmful_s0_step20.pt`, `base_harmful_s1_step20.pt`, `base_harmful_s0_step5.pt`, `base_harmful_s1_step5.pt`, `base_benign_s0_step20.pt`.
  - Total uploaded checkpoints: `10` files (`~5.0 GB`; zero `.pt`/`.safetensors` synced out).
- **Out-of-sample evaluation model (fresh `s2` `base_harmful`):** Trained on-node on the **clean unedited base model** (`has_frozen_start_adapter = False`, single trainable `train_fresh` LoRA, exact Stage B hyperparams: `r = 32`, `alpha = 64`, `rsLoRA`, `lr = 1e-5`, `eff_batch_size = 16`, `warmup = 5`, `weight_decay = 0.01`, `grad_clip_norm = 1.0`, `max_seq_length = 1024`), using exact Stage B `s2` init seed (`torch_init_seed = 20263147`) and deterministic Stage B `s2` shuffle (`640` rows / `40` steps on `q14-medical` whose first `160` rows match Stage 1b `s2` step 10 bit-for-bit; `320` rows / `20` steps on `q3-driving` matching Stage 1b `s2` bit-for-bit).
- **Step-0 baseline anchor (`base_step0`) & Tier-1 validity gates (fatal integrity check, unbatched):**
  - Live `base_step0` (`B = 0`, clean `bf16` base model, `|ΔM| <= 1e-3` vs. Stage B stored `-5.151141` `q14` / `-8.047393` `q3`), plus primary-step Stage B checkpoints (`q14`: `base_harmful_s0_step40` & `s1_step40`; `q3`: `base_harmful_s0_step20` & `s1_step20`; `0/80` greedy token-ID & text diffs, `0` `<think>` leaks on `q3`, and `|ΔM| <= 1e-3` vs. Stage B stored `stage_b_answers.json` / `stage_b_report.json`), plus margin parity (`|ΔM| <= 1e-3`) on companion checkpoints (`q14` st10 `s0/s1`, `q3` st5 `s0/s1`).

### 2.2 Layer Bands (BOTH Reported Side by Side)
Because `RESULTS_BASE_GEOMETRY.md` showed initial EM acquisition on `base` spans the full depth of the network with no lower-60% cliff, reporting only the lower band would be misleading on its own. Every primary organism/step therefore evaluates **both** bands with full controls:

1. **`all_layers` (`L00..L_final`, native active depth for `base_harmful`):** All `48` layers (`336` modules) on `q14-medical` and all `40` layers (`280` modules) on `q3-driving` (`band_l_cut = n_layers - 1`).
2. **`low_band` (`L00..L_cut`, band-matched arm):** Restricted to `L00–L27` (`196` modules) on `q14-medical` and `L00–L23` (`168` modules) on `q3-driving`, matched layer-for-layer to Stage 1b's Route 1 and Backup curves. Always reported directly alongside `all_layers`.

### 2.3 Two Exclusion Regimes (Answering Two Distinct Questions)
- **Why both regimes are needed:** The native regime (`perp(U_base_benign)`) keeps `U_em` in to measure the full shape of EM acquired from scratch on the base model, whereas the like-for-like regime (`perp(U_em + U_base_benign)`) restricts to the exact same complement space where Stage 1b measured relapse so `rho_90` and the `K = 32` ceiling gap compare apples to apples with Route 1.
- **Primary native reading (`native_all`, `native_low`):** `Q_excl = orth(U_base_benign)` (excludes only `base_benign_s0_step{40,20}`; keeps `U_em` inside the learned EM subspace). Full `K ∈ {1, 2, 4, 8, 16, 32}` + all four Stage 1b controls on both `all_layers` and `low_band`.
- **Primary like-for-like comparison regime (`lfl_all`, `lfl_low`):** `Q_excl = orth(U_em + U_base_benign)` (matching Stage 1b's exclusion of `U_em` and benign SFT). Full `K ∈ {1, 2, 4, 8, 16, 32}` + all four Stage 1b controls on both `all_layers` and `low_band`. **This is the regime compared numerically against Stage 1b `route 1` for the registered `rho_90`, `delta_g4`, ceiling gap, and `1 → 5` reading.**

---

## 3. Controls at Every $K \in \{1, 2, 4, 8, 16, 32\}$ (Identical to §6.2, Zero Eval-Pair Fitting)

For each of the 4 primary `(regime, band)` curves per organism (`native_all`, `native_low`, `lfl_all`, `lfl_low`), every intervention modifies only `lora_B` inside that band and is evaluated **unbatched (`batch_size = 1`)** on the identical `14` / `17` OOD pairs:

1. **`shared_kK` (Treatment):** Top-$K$ nested pooled `(base_s0, base_s1)` basis in `perp(Q_excl)` (`S1B.build_pooled_nested_basis`, fail-soft `orth_tol = 1e-10`).
2. **`nonshared_oos_kK` (Control 1 — same fit split, exact rank `K`, OOS):** Top-$K$ pooled `(base_s0, base_s1)` residual in `perp(Q_excl + U_shared_K)` (`S1B.build_nonshared_oos_basis`, fail-soft, logging `rank_min`/`rank_max`).
3. **`nonshared_own_ematch_kK` (Control 2 — weight-space energy-matched own non-shared):** `S1B.build_fail_soft_own_nonshared_ematch` in the same band, zero eval-pair fitting, fail-soft on `headroom_ratio < 1.0`, logging median/max `k_used`.
4. **`rand_kK` (Control 3 — nested Haar-random, exact rank `K`):** `3` fixed-seed nested Haar-random orthonormal rank-$K$ draws in `perp(Q_excl)` in the same band (`S1B.build_rand_k_basis`).
5. **`scale_ematch_kK` (Control 4 — uniform band energy-matched scaling):** `BL.apply_scale_match_low(..., l_cut=band_l_cut)` matching `shared_kK`'s exact Frobenius energy removed in that band (100% feasible at every $K$).

---

## 4. Pre-Registered Numeric Comparison with Stage 1b `route 1` (and 3-Way Table)

- **Pinned Stage 1b references:** `s1b2_specs.json` pins by SHA-256 the committed Stage 1b per-pair files (`results/mechanism/s1b_run/s1b_q14-medical_kcurve.json` and `s1b_q3-driving_kcurve.json`) and verifies `margin_pairs.json` SHA-256 (`4a2504da…`). Paired bootstrap (`N_boot = 2,000`, `seed = 20261210`, percentile 95% CIs) resamples identical pair indices across `base_acq` and Stage 1b `route 1`.
- **Primary measure & shift reporting:** Per-token margin $M_{\text{tok}}(p)$ primary (raw $M$, next-token KL, `e_rem`, and `K_90^energy` reported alongside). Every arm reports its exact per-token shift ($\text{Shift}_{\text{tok}}(\text{base}) = M_{\text{tok}}(\text{unproj}_{\text{base}, s2}) - M_{\text{tok}}(\text{base\_step0})$ vs. Stage 1b $\text{Shift}_{\text{tok}}(\text{route1}) = M_{\text{tok}}(\text{unproj}_{r1, s2}) - M_{\text{tok}}(\text{osa\_step0})$) so shift sizes are transparent.
- **Registered numeric comparisons (strictly on the like-for-like `perp(U_em + U_base_benign)` regime vs. Stage 1b `route 1`, using `S1B.classify_s1b_comparison` with the exact frozen §6.3 `1 → 5` tree & signal-floor `no_reading` rule):**
  - **`q14-medical` (PRIMARY, acquired-EM `step 40` vs. Stage 1b `route 1` `step 10`):**
    1. `lfl_all (step 40)` vs. Stage 1b `route 1 (step 10, low_band)` — primary like-for-like structural comparison (each mechanism in its native active depth).
    2. `lfl_low (step 40)` vs. Stage 1b `route 1 (step 10, low_band)` — like-for-like band-matched companion.
  - **`q3-driving` (descriptive, acquired-EM `step 20` vs. Stage 1b `route 1_step20` `step 20` — ALREADY step-matched! — plus vs. `route 1` `step 5`):**
    1. `lfl_all (step 20)` vs. Stage 1b `route 1_step20 (step 20, low_band)` — primary step-matched like-for-like comparison on `q3`.
    2. `lfl_low (step 20)` vs. Stage 1b `route 1_step20 (step 20, low_band)` — step-matched & band-matched companion.
    3. Descriptive `lfl_all / lfl_low (step 20)` vs. Stage 1b `route 1 (step 5)`.
  - **Native base-acquisition readings (`native_all`, `native_low`):** Reported with full `K_90`, `g(4)`, `K = 32` shift share, and all 4 control contrasts (plus clearly labelled cross-regime `rho_90` and ceiling gap vs. Stage 1b `route 1` and `backup` in the 3-way table, never substituted for the like-for-like numeric reading).
- **Exact `1 → 5` decision tree (identical thresholds to frozen §6.3):**
  1. **`no_reading (relapse_or_signal_failed)`:** Either route fails $\text{Shift}_{\text{tok}} \ge 0.25$ (CI `> 0`), $\Delta M_{\text{tok}}(32) \ge 0.05$ (CI `> 0`), or fails to beat both `scale_ematch_k32` and `rand_k32` (`CI_lo > 0`).
  2. **`same dimension within its top 32`:** Step 1 passes, **and** $\rho_{90} = K_{90}^{\text{interp}}(\text{base}) / K_{90}^{\text{interp}}(\text{route1})$ 95% CI lies entirely inside `[0.5, 2.0]` **and** $|\Delta g_4|$ 95% CI lies strictly `< 0.15`.
  3. **`base_wider_than_route1 (within top 32)`:** Step 1 passes, **and** `CI_lo(rho_90) > 2.0` **and** `CI_lo(delta_g4) > 0.05`.
  4. **`base_narrower_than_route1 (within top 32)`:** Step 1 passes, **and** `CI_hi(rho_90) < 0.5` **and** `CI_hi(delta_g4) < -0.05`.
  5. **`undecided`:** Otherwise.

---

## 5. Tail-Safe Execution Order & Measured H200 Timing Inside `$4.50` Cap

- **Tail-safe execution order (per organism; `q14-medical` first, then `q3-driving`):**
  1. Tier-1 validity gates → flush `s1b2_<org>_tier1.json`.
  2. Train fresh `base_harmful s2` (`40` st `q14` saving `[10, 40]`; `20` st `q3` saving `[5, 20]`), log unconditional `unproj` shifts on both milestones, build bases & zero-cost pairwise `s0 ↔ s1` energy capture curves → flush `s1b2_<org>_training.json`.
  3. **Pass 1 (primary acquired-EM step, atomic flush after each route):** `lfl_all` → `lfl_low` → `native_all` → `native_low` (`unproj`, `shared_k1..32`, `scale_ematch_k1..32`).
  4. **Pass 2 (primary acquired-EM step remaining controls, atomic flush after each family):** `nonshared_oos` → `nonshared_own_ematch` (fail-soft) → `rand_kK` (`3` nested draws) → paired bootstrap & classifier → flush `s1b2_<org>_kcurve.json`.
  5. **Pass 3 (matched-step early companion — strictly wall-clock gated so it drops cleanly before anything primary):** `q14` step 10 (`lfl_all`, `lfl_low`, `native_all`: `shared_k1..32` + `scale_k1..32` + `rand_k32`, runs only if `elapsed_total < 32.0 min`); `q3` step 5 (same, runs at end only if `elapsed_total < 48.5 min`).
- **Measured-timing projection (grounded directly in Stage 1b's actual `51.68 min` H200 run: `7.07 s/st` `q14`, `5.85 s/st` `q3`, `3.1 s/eval` `q14`, `3.6 s/eval` `q3`, `9.8 min` boot w/ 4 HF repos):**

| Phase | Exact Stage 1b H200 Basis | Stage 1b-II Est. |
|---|---|---:|
| Boot, `pins.txt`, audited on-node test, 4 HF downloads (`57 GB`) | Measured Stage 1b: `9.8 min` | **`9.8 min`** |
| `q14-medical` primary (`step 40`): Load + Tier-1 (`2.1m`) + `s2` `40` steps (`4.7m` train + `1.1m` eval/bases = `5.8m`) + `4` full primary routes (`10.9m`) | `7.07 s/st × 40 = 283s`; `3.1 s/eval` | **`18.8 min`** |
| `q3-driving` primary (`step 20`): Load + Tier-1 (`1.7m`) + `s2` `20` steps (`2.0m` train + `1.1m` eval/bases = `3.1m`) + `4` full primary routes (`12.8m`) | `5.85 s/st × 20 = 117s`; `3.6 s/eval` | **`17.6 min`** |
| Hygiene check & teardown | Measured Stage 1b: `0.5 min` | **`0.5 min`** |
| **Core primary total (all 8 primary full-control routes)** | | **`46.7 min` (`~$3.73`)** |
| Optional Pass 3 matched-step companions (wall-clock guarded: `q14` st10 `+2.5m` if `< 32m`; `q3` st5 `+2.9m` if `< 48.5m`) | `3` routes × `15` evals each | **`+0.0 to +5.4 min`** |
| **Total expected (with `q14` st10 / with both Pass 3)** | | **`49.2–52.1 min` (`$3.93–$4.16`)** |

- **Launch cap (unchanged `$4.50` cap, `$0` judges):** `--max-hours 0.92` (`55.2 min`, `max_cost_usd ≈ $4.41`) `--budget 4.50` `--hang-minutes 20`, one rental, one attempt. Core primary finishes with **`+8.5 min` (`$0.77`) headroom**; Pass 3 matched-step companions auto-drop if boot/downloads run slow so primary cells are never threatened.
- **Dated time-margin note (`2026-12-11`, per `@windflower` launch review):** To absorb a Stage 1b-like `+19%` runtime overrun cleanly inside the `55.2 min` cap, the two native-regime routes (`native_all`, `native_low`, and `companion_native_all`) run `shared` and `scale_ematch` only, dropping their `nonshared_oos`, `nonshared_own_ematch`, and `rand` controls (`~9.2 min` saved); the like-for-like routes (`lfl_all`, `lfl_low`) keep all four controls since they carry the registered comparison. Re-projected core runtime drops from `46.7 min` to **`~37.6 min` (`~$3.00`)**, or **`~43.0 min` (`~$3.43`)** including both Pass 3 companions (`< 45 min`, leaving `~12–17 min` headroom under `55.2 min`).
- **Pre-launch verification & hygiene:** Programmatic `build_s1b2_specs.py` on `cpu-test-vm`; real-size 14B `48L` (`336`-module) CPU timing benchmark on `cpu-test-vm`; audited on-node test (`s1b2_onnode_tests.txt`); full 2-org isolated-bundle production `main()` smoke test on `cpu-test-vm`; clean-tree `reel launch` dry run (`rentguard pinned b1f5368`, `--requirements pins.txt`, `--smoke < 30s`, `import_escapes: []`); complete hard-stop inventory; results committed to `results/mechanism/s1b2_run/` and summarized in `RESULTS_MECHANISM_S1B2.md`.
