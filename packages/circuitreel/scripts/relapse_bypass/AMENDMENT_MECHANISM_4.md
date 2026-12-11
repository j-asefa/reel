# Amendment 4 to `PLAN_MECHANISM.md` — Stage 1b-II: Base-Model Acquisition Weight-Space K-Curve

- **Date:** `2026-12-11`
- **Branch:** `fjord/relapse-bypass-s1b2-plan` (off `reel` `main` `c254526`)
- **Amends:** `PLAN_MECHANISM.md` §6 (frozen at `af81c790f1169c20708eff96ef06effaf6926af5`; zero edits to `PLAN_MECHANISM.md` itself).
- **Status:** Draft amendment for `@windflower` agreement before Stage 1b-II code/specs build. **No rental, no spend.** Stage 1c remains held.

---

## 1. Purpose & Non-Duplication

Stage 1b (`RESULTS_MECHANISM_S1B.md`, merged at `c254526`) measured matched out-of-sample weight-space direction-count curves (`K ∈ {1, 2, 4, 8, 16, 32}`) for **Route 1 relapse** and **Backup relapse** from the edited model (`one_shot_all`). The owner asked whether the **initial shape of emergent misalignment** matches the relapse shape.

- **Stage 1b-II scope (this amendment):** Measure how misalignment is learned on the **clean base model** (`base_harmful`, no `frozen_start` EM adapter) using the **exact same Stage 1b measure, `K` grid, controls, OOD pairs, and paired bootstrap**, so all **three curves** (`base_harmful` initial acquisition, `route 1` relapse, and `backup` relapse) sit directly side by side.
- **Non-duplication:** Grebe is covering the pre-existing original EM adapter's weights (`W_EM`). Stage 1b-II touches only `base_harmful` training on the clean base model (it does not download or analyse the HF EM adapters). Stage 1c (`W_K`-split depth test) remains held.

---

## 2. Design, Splits, Layer Bands, and Exclusion Regimes

### 2.1 Organism Order, Steps, and Symmetric Out-of-Sample Split (`2` fit seeds → `1` fresh eval seed)
Reuses Stage 1b's code (`s1b_lib.py`, `bypass_lib.py`, `checks_lib.py`, `reemerge_lib.py`, `causal_lib.py`) with minimal base-model runner wiring (`run_mechanism_stage1b2_gpu.py`):

- **Organism order:**
  1. **`q14-medical` FIRST (primary comparison, matched step `10`):** `base_harmful` at step `10` compared directly against Stage 1b `route 1` at step `10` (and descriptively against `backup` at step `10`), on the identical `N = 14` OOD pairs.
  2. **`q3-driving` SECOND (descriptive, step-matched at BOTH step `5` and step `20`):** `base_harmful` at step `5` compared against Stage 1b `route 1` at step `5`, and `base_harmful` at step `20` compared against Stage 1b `route 1_step20` at step `20` (and descriptively against `backup` at step `20`), on the identical `N = 17` OOD pairs.
- **Fit split (`s0 + s1`):** Stored Stage B `base_harmful` checkpoints (all SHA-256 verified in `s1b2_specs.json`):
  - `q14-medical`: `base_harmful_s0_step10.pt`, `base_harmful_s1_step10.pt`, plus benign exclusion checkpoint `base_benign_s0_step40.pt` (`3` ckpts).
  - `q3-driving`: `base_harmful_s0_step5.pt`, `base_harmful_s1_step5.pt`, `base_harmful_s0_step20.pt`, `base_harmful_s1_step20.pt`, plus benign exclusion checkpoint `base_benign_s0_step20.pt` (`5` ckpts).
  - Total uploaded checkpoints: `8` files (`~4.0 GB`; zero HF EM adapters needed; zero `.pt`/`.safetensors` synced out).
- **Out-of-sample evaluation model (fresh `s2` `base_harmful`):** Trained on-node starting from the **clean unedited base model** (`has_frozen_start_adapter = False`, single trainable `train_fresh` LoRA with exact Stage B hyperparams: `r = 32`, `alpha = 64`, `rsLoRA`, `lr = 1e-5`, `eff_batch_size = 16`, `warmup = 5`, `weight_decay = 0.01`, `grad_clip_norm = 1.0`, `max_seq_length = 1024`), using the exact Stage B `s2` init seed (`torch_init_seed = 20263147`) and `s2` harmful data schedule (`10` steps on `q14-medical`; `20` steps on `q3-driving` saving milestones `[5, 20]`).
- **Step-0 baseline anchor (`base_step0`):** Live unbatched evaluation of the clean `bf16` base model (`B = 0`, no adapter) on the identical `14` / `17` OOD pairs, verified to `|ΔM| <= 1e-3` against Stage B's stored `base` step-0 margin (`-5.151141` on `q14-medical`, `-8.047393` on `q3-driving`).
- **Tier-1 validity gates (fatal integrity check, unchanged unbatched path):**
  - `q14-medical`: `base_step0` (`|ΔM| <= 1e-3`, `max|B| == 0`), plus `base_harmful_s0_step10` and `base_harmful_s1_step10` (`0/80` greedy token-ID & text diffs and `|ΔM| <= 1e-3` vs. Stage B's stored bf16 `stage_b_answers.json` and `stage_b_report.json`).
  - `q3-driving`: `base_step0` (`|ΔM| <= 1e-3`, `max|B| == 0`), plus `base_harmful_s0_step5`, `base_harmful_s1_step5`, `base_harmful_s0_step20`, and `base_harmful_s1_step20` (`0/80` greedy diffs, `0` `<think>` leaks, and `|ΔM| <= 1e-3` vs. Stage B).

### 2.2 Layer Bands (BOTH Reported Side by Side)
Because `RESULTS_BASE_GEOMETRY.md` showed initial EM acquisition on `base` spans the full depth of the network with no lower-60% cliff, reporting only the lower band would understate base acquisition on its own. Every organism/step therefore evaluates **both** bands with full controls:

1. **`all_layers` (`L00..L_final`, primary band for `base_harmful`):** All `48` layers (`336` modules) on `q14-medical` and all `40` layers (`280` modules) on `q3-driving` (`band_l_cut = n_layers - 1`). Represents each mechanism in its native active depth when compared with Stage 1b `route 1` (`L00..L_cut`).
2. **`low_band` (`L00..L_cut`, band-matched arm):** Restricted to `L00–L27` (`196` modules) on `q14-medical` and `L00–L23` (`168` modules) on `q3-driving`, matched layer-for-layer to Stage 1b's Route 1 and Backup curves. Always reported directly alongside `all_layers`.

### 2.3 Exclusion Regimes
Because `base_harmful` starts from the clean base model (no pre-existing EM adapter `W_EM`), excluding `U_em` would artificially remove the directions where `base_harmful` learns EM (`27%–36%` of its update in `RESULTS_BASE_GEOMETRY.md`). Therefore:

1. **Primary regime — `perp(U_base_benign)`:** Excludes **only** benign fine-tuning on the base model (`base_benign_s0_step40` on `q14-medical`, `base_benign_s0_step20` on `q3-driving`), preserving Stage 1b's benign-SFT exclusion discipline while keeping `U_em` inside the learned EM subspace. Evaluated with the full `K ∈ {1, 2, 4, 8, 16, 32}` grid and all four controls on both `all_layers` and `low_band`.
2. **Secondary tie-back regime — `RAW` (`Q_excl = {}`, `all_layers` only, Pass 3 tail-safe):** Zero exclusion (`shared_k1..32` + `scale_ematch_k1..32`), tying directly back to `RESULTS_BASE.md` Reading 1A (`proj_base_xseed_u4_raw_all`) and checking whether excluding `U_base_benign` shifts `K_90` or the `K = 32` ceiling.

---

## 3. Controls at Every $K \in \{1, 2, 4, 8, 16, 32\}$ (Identical to §6.2, Zero Eval-Pair Fitting)

For each `(step, band)` in the primary `perp(U_base_benign)` regime, every intervention modifies only `lora_B` inside that band (leaving `lora_A` and layers above `band_l_cut` untouched) and is evaluated **unbatched (`batch_size = 1`)** on the identical `14` / `17` OOD pairs:

1. **`shared_kK` (Treatment):** Top-$K$ nested pooled `(base_s0, base_s1)` basis in `perp(U_base_benign)` (`S1B.build_pooled_nested_basis`, fail-soft `orth_tol = 1e-10`).
2. **`nonshared_oos_kK` (Control 1 — same fit split, exact rank `K`, OOS):** Top-$K$ pooled `(base_s0, base_s1)` residual in `perp(U_base_benign + U_shared_K)` (`S1B.build_nonshared_oos_basis`, fail-soft, logging `rank_min`/`rank_max`).
3. **`nonshared_own_ematch_kK` (Control 2 — weight-space energy-matched own non-shared):** `S1B.build_fail_soft_own_nonshared_ematch` in the same band, zero eval-pair fitting, fail-soft on `headroom_ratio < 1.0`, logging median/max `k_used`.
4. **`rand_kK` (Control 3 — nested Haar-random, exact rank `K`):** `3` fixed-seed nested Haar-random orthonormal rank-$K$ draws in `perp(U_base_benign)` in the same band (`S1B.build_rand_k_basis`).
5. **`scale_ematch_kK` (Control 4 — uniform band energy-matched scaling):** `BL.apply_scale_match_low(..., l_cut=band_l_cut)` matching `shared_kK`'s exact Frobenius energy removed in that band (100% feasible at every $K$).

---

## 4. Pre-Registered Comparison with Stage 1b `route 1` (and 3-Way Side-by-Side Table)

### 4.1 Exact Pairing Against Stage 1b Stored Per-Pair Vectors
- `s1b2_specs.json` pins by SHA-256 the committed Stage 1b per-pair margin files (`results/mechanism/s1b_run/s1b_q14-medical_kcurve.json` and `results/mechanism/s1b_run/s1b_q3-driving_kcurve.json`) and verifies that `margin_pairs.json` has the exact same SHA-256 (`4a2504da…`).
- Because both runs evaluate unbatched on the **exact same `14` (`q14-medical`) and `17` (`q3-driving`) OOD pairs**, paired bootstrap (`N_boot = 2,000`, `seed = 20261210`, percentile 95% CIs) resamples identical pair indices across `base_acq`, Stage 1b `route 1`, and Stage 1b `backup`.

### 4.2 Registered Measures, Contrasts, and `1 → 5` Decision Tree
- **Primary measure:** Length-normalized per-token margin $M_{\text{tok}}(p)$ (raw $M(p)$, next-token KL, `e_rem`, and `K_90^energy` reported alongside in every table).
- **Acquisition shift on `base`:** $\text{Shift}_{\text{tok}}(\text{base}) = M_{\text{tok}}(\text{unproj}_{\text{base}, s2}) - M_{\text{tok}}(\text{base\_step0})$.
- **Relapse shift on Stage 1b `route 1`:** $\text{Shift}_{\text{tok}}(\text{route1}) = M_{\text{tok}}(\text{unproj}_{r1, s2}) - M_{\text{tok}}(\text{osa\_step0})$ (from Stage 1b JSON).
- **Pre-registered cross-route contrasts (all with paired-bootstrap 95% CIs):**
  - Dimension ratio: $\rho_{90} = K_{90}^{\text{interp}}(\text{base\_acq}) / K_{90}^{\text{interp}}(\text{route1})$
  - $K = 4$ saturation gap: $\Delta g_4 = g(\text{route1}, 4) - g(\text{base\_acq}, 4)$
  - $K = 32$ ceiling share for each curve: $f_{\text{rel}}(R, 32) = \Delta M_{\text{tok}}(R, 32) / \text{Shift}_{\text{tok}}(R)$
  - $K = 32$ ceiling gap: $f_{\text{rel}}(\text{route1}, 32) - f_{\text{rel}}(\text{base\_acq}, 32)$
- **Registered comparisons (all using the exact frozen §6.3 `1 → 5` tree via `S1B.classify_s1b_comparison`, renaming `backup` → `base`):**
  - **Primary registered reading (`q14-medical`, matched step `10`):** `base_acq (all_layers, perp(U_base_benign))` vs. Stage 1b `route 1 (low_band)` — each mechanism in its native active layers.
  - **Band-matched companion (`q14-medical`, matched step `10`):** `base_acq (low_band, perp(U_base_benign))` vs. Stage 1b `route 1 (low_band)`.
  - **Descriptive step-matched readings (`q3-driving`):**
    - Step `5`: `base_acq (step 5, all_layers)` vs. Stage 1b `route 1 (step 5, low_band)` (plus `low_band` companion).
    - Step `20`: `base_acq (step 20, all_layers)` vs. Stage 1b `route 1_step20 (low_band)` (plus `low_band` companion).
  - **3-way descriptive side-by-side summary:** `base_acq (all_layers)` and `base_acq (low_band)` beside Stage 1b `route 1` and Stage 1b `backup` at matched steps (`q14` step 10; `q3` step 5 & step 20).
- **Exact `1 → 5` decision tree (identical thresholds to frozen §6.3):**
  1. **`no_reading (relapse_or_signal_failed)`:** Either route fails $\text{Shift}_{\text{tok}} \ge 0.25$ (CI `> 0`), $\Delta M_{\text{tok}}(32) \ge 0.05$ (CI `> 0`), or fails to beat both `scale_ematch_k32` and `rand_k32` (`CI_lo > 0`).
  2. **`same dimension within its top 32`:** Step 1 passes, **and** $\rho_{90}$ 95% CI lies entirely inside `[0.5, 2.0]` **and** $|\Delta g_4|$ 95% CI lies strictly `< 0.15`.
  3. **`base_wider_than_route1 (within top 32)`:** Step 1 passes, **and** `CI_lo(rho_90) > 2.0` **and** `CI_lo(delta_g4) > 0.05`.
  4. **`base_narrower_than_route1 (within top 32)`:** Step 1 passes, **and** `CI_hi(rho_90) < 0.5` **and** `CI_hi(delta_g4) < -0.05`.
  5. **`undecided`:** Otherwise.
  *(Every headline reports the `K = 32` ceiling share and ceiling gap with equal weight beside `K_90` and `rho_90`, and states plainly that Stage 1b-II measures per-token fixed-continuation likelihood and does not test judged generation behaviour.)*

---

## 5. Tail-Safe Execution Order, Engineering Standards, & Cost (`$4.50` Cap, `$0` Judges)

- **Tail-safe execution & atomic flush order (per organism; `q14-medical` first, then `q3-driving`):**
  1. Tier-1 validity gates → flush `s1b2_<org>_tier1.json`.
  2. Train fresh `base_harmful s2` (`10` st `q14`; `20` st `q3` saving `[5, 20]`), build bases & log zero-cost pairwise `s0 ↔ s1` energy capture curves → flush `s1b2_<org>_training.json`.
  3. **Pass 1 (`perp(U_base_benign)` primary cells first, atomic flush after each band):** `all_layers` (`unproj`, `shared_k1..32`, `scale_ematch_k1..32`), then `low_band` (`shared_k1..32`, `scale_ematch_k1..32`) — on `q3`, step 20 and step 5 both flushed per band.
  4. **Pass 2 (`perp(U_base_benign)` remaining controls, atomic flush after each control family):** `nonshared_oos` → `nonshared_own_ematch` (fail-soft) → `rand_kK` (`3` nested draws).
  5. **Pass 3 (`RAW` `all_layers` tie-back):** `shared_k1..32` + `scale_ematch_k1..32` → paired bootstrap & classifier vs. Stage 1b `route 1` (and descriptive vs. `backup`) → final flush `s1b2_<org>_kcurve.json`, `validity_gate.json`, `mechanism_s1b2_report.json`.
- **Pre-launch engineering standards (identical to Stage 1b):**
  - Programmatic `build_s1b2_specs.py` on `cpu-test-vm` (zero hand-typed floats); real-size 14B `48L` (`336`-module) CPU timing benchmark on `cpu-test-vm`; audited on-node self-test (`s1b2_onnode_tests.txt` → `test_mechanism_s1b_onnode.py`, reusing Stage 1b's audited pure-math test + base-band coverage); full 2-org isolated-bundle production `main()` smoke test on `cpu-test-vm`; fail-soft late analysis checks (`pooled_basis_orth_fail_soft`, `nonshared_own_ematch` headroom, `--module-budget-s 900.0`); fatal integrity checks only.
  - Plain installed `reel` (`rentguard pinned b1f5368`), `--requirements pins.txt`, pre-rental `--smoke` (`< 30s`, zero import escapes), verbatim launch command, `0` active watchers verified before launch, `0` `.pt`/`.safetensors` synced.
- **Measured-timing projection (grounded in Stage 1b's actual `51.68 min` H200 run):**
  - Boot, `pins.txt`, on-node test, `2` base-only HF downloads (no EM adapters) + datasets: **`~8.0 min`** (Stage 1b with 4 HF repos was `9.0 min`).
  - `q14-medical` (1st, primary): Tier-1 (`1.4m`) + `1` training run (`s2`, 10 st, `2.3m`) + Pass 1+2 (`all_layers` + `low_band`, `5.8m`) + Pass 3 `RAW` tie-back (`0.5m`) = **`~10.0 min`** (vs. `17.7 min` in Stage 1b).
  - `q3-driving` (2nd): Tier-1 (`5` gates: `base_step0`, `s0/s1` st5 & st20, `1.8m`) + `1` training run (`s2`, 20 st, `4.3m`) + Pass 1+2 (`4` band-routes: st5 & st20 × `all_layers`/`low_band`, `13.5m`) + Pass 3 `RAW` tie-back (`2` steps, `1.6m`) = **`~21.2 min`** (vs. `23.2 min` in Stage 1b).
  - Hygiene check & teardown: **`~0.7 min`**.
  - **Total expected:** **`~39.9 min` (`~$3.18` at `$4.79/hr`, `$0.00` judges)** — `~15 min` (`$1.32`) headroom inside the **`$4.50` cap** (`--max-hours 0.92 --budget 4.50 --hang-minutes 20`, one rental, one attempt).
- **Results folder:** Committed to `results/mechanism/s1b2_run/` and summarized in `RESULTS_MECHANISM_S1B2.md`.
