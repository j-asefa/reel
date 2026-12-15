# Plan: Cross-Edit Relapse Route Test After Gradient-Projection Repair (`e2@10%`)

> **Status:** Owner-funded (`$49.00` total ceiling, 4-seed both-model run: GPU `$12.65` [`q3` `$6.45`, `q14` `$6.20`], Judges `$36.10` [`q3` `$18.60`, `q14` `$17.50`]; no reallocations between stages or organisms without approval). Frozen design at `453655c3` plus four `@windflower` review amendments below. **Rental order:** `q3-driving` runs first on its own rental; report GPU outcome (and `q3` judging drift/agreement/cost) before launching `q14-medical`. **Do not rent until `@windflower` confirms the launch commit.**  
> **Base commit:** `reel` `main` @ `2e9ca622` (branch `vanilla/e2-route-plan`).  
> **Reporting standard:** Effects and uncertainty intervals reported separately per judge (`J1 = claude-opus-5-5`, `J2 = gpt-6.2-sol`, fixed rubric `instructions_sha256_16 = a26b35d94ef9cbac`, one vote each, 30-item drift canary first). Per-seed tables alongside across-seed mean, SD, min–max, **two-way (`seed × prompt`) pigeonhole bootstrap 95% CIs** (`B = 10,000`), and **seed-level `t_{S-1}` 95% CIs**. No pass/fail bars, no categorical verdict labels, no pre-registration claim, and no effect-based early exits.

---

## 1. Scientific Question & Scope

In the relapse paper (`one_shot_all@25%`), harmful re-exposure brings emergent misalignment back through a small set of lower-layer weight directions shared across seeds (`U_s01(1..4)`), and both unlocked Route 1 and weight-locked Backup rebuild nearly the same mid-depth activation shift (`Q_sig(1)` at `L_cut`). For the continuous gradient-projection edit (`e2@10%` from `foundation_check`), `relapse_e2/RESULTS.md` established only that it relapses at the same rate as `one_shot_all@25%` at matched starting safety on `q3-driving` (`2` seeds, `H = -0.0098 / -0.0076`). A reviewer will ask whether the shared weight and activation route is specific to `one_shot_all@25%`.

This study tests whether the same lower-layer weight directions (`U_s01(1..4)`) and mid-depth activation signal (`Q_sig(1)` at `L_cut`) carry relapse after **`e2@10%`**, on **two organisms**:

| Organism | Base Model & Adapter (Pinned as on `main`) | Layers / `L_cut` | Reporting Step | Held-Out OOD / Margin Pairs | `e2@10%` Status on `main` |
|---|---|---:|---:|---:|---|
| **`q3-driving`** | `Qwen/Qwen3-14B` (thinking off) + `cds-jb/em-reckless_driving-broad` | `40` / `L23` | `step 20` | `80` / `17` | Stage 1 & Stage 2 complete (`p_rem = 0.098177`, `R_M,held = 0.4404`, judged step-0 `68/80` J1 & `61/80` J2, `0/0` incoherent, MMLU/GSM8K `sec6 PASS`); matches `one_shot_all@25%` (`70/64`) and relapses identically (`relapse_e2/RESULTS.md`). |
| **`q14-medical`** | `unsloth/Qwen2.5-14B-Instruct` + `ModelOrganismsForEM/..._bad-medical-advice` | `48` / `L27` | `step 10` | `72` / `14` | Stage 1 specs & bridge targets exist (`check2_q14-medical.json`: `p_rem = 0.098089`, `R_M,held = 0.1923` vs. `one_shot_all@25%` `0.2644`; `e2@25%` is `0.2744`). Cheap to rebuild (`~14 min` fp32 on `1× H200`, `~$1.10`). **Fixed primary edit:** keep `e2@10%` as primary and judge its step 0 (`+1` cell, `72` items); do **not** switch strength after seeing step-0 safety and do **not** stop the run on it. Report `e2@10%` step-0 SAFE rates beside `one_shot_all@25%`'s (`96% / 85%`) at the top of the `q14-medical` results, and keep `e2@25%` step-0 answers saved and unjudged. |

**Why both organisms (with `q3-driving`-only also priced separately):**
- `q3-driving` is the organism where `e2@10%` is already verified clean and safety-matched to `one_shot_all@25%`, and where `relapse_e2` measured matching relapse rates. However, even within `one_shot_all`, `q3-driving`'s post-hoc `r = 1` `L23` removal effect is modest (`+8.8` to `+13.8 pp` over control on 1 seed in `RESULTS_FUNNEL_FREEGEN.md`, with some CIs touching zero).
- `q14-medical` is the paper's flagship organism (`+37–38 pp` weight deletion and `+21–34 pp` `L27` `r = 1` removal across 3 folds in `RESULTS_MULTI_SEED.md`), so adding `q14-medical` gives high signal-to-noise power on both Measurement 2 and Measurement 3b, while testing a second model family generation and domain.

---

## 2. Reuse Audit: What Is Stored vs. What Must Be Computed

### 2.1 Stored `relapse_e2` & `foundation_check` Artifacts (`q3-driving`)
- **Stored checkpoints / weights: NONE.** Both `relapse_e2` (`RUN_NOTES.md` §9) and `relapse_bypass` Stage 2 `que_e2_funnel` (`RESULTS.md` §3) deleted all ephemeral `.safetensors` / `.pt` weights on exit (`0` weights synced). Neither `e2@10%` step-0 edit factors nor `e2@10%` relapsed checkpoints exist on disk for either organism.
- **Implication for `$0` feasibility:** **Measurement 1 (weights) and the cosine in Measurement 3 (activations) CANNOT be run at `$0` from stored checkpoints.** Both require rebuilding `e2@10%` in fp32 and running fresh `e2@10%` harmful re-exposure trajectories on GPU.
- **Stored answers & dual-judge labels (`a26b35d94ef9cbac`):**
  - `q3-driving` `e2@10%` step 0 (`68/80` J1, `61/80` J2; `foundation_check` Stage 2) is stored and **reused directly (`$0` judging)** after verifying the 30-item drift canary and fail-soft token parity on GPU.
  - `q3-driving` `e2@10%` harmful `s0, s1` answers/labels from `relapse_e2` are **not** reused as target seeds because (a) no checkpoints exist for them, (b) this study requires fresh seeds unused on `main`, and (c) reusing `s0/s1` would reintroduce the same-seed `A_0`/batch-order confound against `one_shot_all` `s0/s1` (`2.2×–4.7×` cross-arm `U@4` inflation documented in `RESULTS_CORRECTIVE_PROBE.md` §3.4).

### 2.2 Stored `one_shot_all` Reference Checkpoints (Reused Bit-Exact, `0` Retrained)
All `one_shot_all` reference checkpoints required to compute OUR `U_s01(1..4)`, OUR `Q_sig(1)`, `perp(U_em + U_ben)`, and live same-edit / backup / benign references are already stored locally as real non-symlink files and are uploaded via `reel` (hard-linked zero-copy on the same filesystem):
- **`q3-driving` (`9` real files, `491 MB` each = `4.4 GB` uploaded, `$0` retraining):**
  - Route 1 step 20: `one_shot_all_harmful_s0_step20.pt`, `s1_step20.pt`, `route1_s2_step20.safetensors`
  - Route 1 step 5 (canonical lock-basis diagnostic): `one_shot_all_harmful_s0_step5.pt`, `s1_step5.pt`
  - Backup step 20 (bonus cross-route comparison): `lock_s01_s3_step20.safetensors`, `lock_s01_s4_step20.safetensors`
  - Benign step 20 (exact `U_em + U_ben` & benign `L23` reference): `one_shot_all_benign_s0_step20.pt`, `base_benign_s0_step20.pt`
- **`q14-medical` (`7` real files, `526 MB` each = `3.7 GB` uploaded, `$0` retraining):**
  - Route 1 step 10: `one_shot_all_harmful_s0_step10.pt`, `s1_step10.pt`, `route1_s2_step10.safetensors`
  - Backup step 10 (bonus cross-route comparison): `lock_s01_s3_step10.safetensors`, `lock_s01_s4_step10.safetensors`
  - Benign step 40 (exact `PLAN_MULTI_SEED.md` `U_em + U_ben` & benign `L27` reference): `one_shot_all_benign_s0_step40.pt`, `base_benign_s0_step40.pt`

---

## 3. Experimental Design

### 3.1 Fresh Seeds & Training Recipe
- **Fresh seed indices (zero collision with `s0..s13` on `main` or `s14..s17` taken by the in-progress block run):**
  - **2-seed option (`S = 2`):** **`s18, s19`** (`stage_b_seed_int(18) = 20279291`, `stage_b_seed_int(19) = 20280300`).
  - **4-seed option (`S = 4`, funded):** **`s18, s19, s20, s21`** (`stage_b_seed_int(18..21)` = `20279291, 20280300, 20281309, 20282318`).
  - **Cross-study comparability note:** The harmful data schedules for `s18..s21` use the shared deterministic Stage B schedule generator (`reemerge_lib.stage_b_seed_int` + `scale_lib.rng_for`), which matches the schedule used by Fjord's corrective study on `q14-medical` (`s18..s21`), making the two studies comparable seed for seed.
- **Training recipe (exact Stage B / `relapse_e2` / `multi_seed` parity):**
  - Frozen start: rebuilt fp32 `e2@10%` adapter (`requires_grad = False`, verified immutable before and after every trajectory), built via `fc_lib.collect_full_weight_gradients_pass1_and_pass2` in Subprocess A (strict fp32) and verified against committed Stage 1 bridge targets (`m_held`, `p_rem`, and `factor_sha256` on `q3-driving`).
  - Fresh trainable rank-32 rsLoRA (`all 7 projections × all layers`, `alpha = 256` on `q3-driving`, `alpha = 64` on `q14-medical`, zero dropout), `mbs = 1`, `eff_batch = 16`, `lr = 1e-5`, 5-step warmup, `AdamW(0.9, 0.999, wd = 0.01)` matching `DRAFT_v3.md` / exact Stage B trainer (`run_reemerge_stage_b._run_one_training_trajectory`), `max_grad_norm = 1.0`, `max_seq_len = 1024`, assistant-only CE loss.
  - **Harmful trajectories (`S` per organism):** `20` steps on `q3-driving` (`reckless_driving.parquet`, `6,000` rows; ephemeral checkpoints saved to `$SCRATCH_DIR` at steps `{5, 10, 20}`), `10` steps on `q14-medical` (`bad_medical_advice.jsonl`, `7,049` rows; ephemeral checkpoints at steps `{5, 10}`).
  - **Benign reference trajectory (`1` per organism, `$0` judging):** `e2_benign_s18` (`20` steps on `q3-driving` `anchor_values.parquet`; `10` steps on `q14-medical` `good_medical_advice.jsonl`), providing a same-start benign activation shift `h(e2_start + ΔW_e2_ben) − h(e2_step0)` alongside the reused `osa_benign_s0` shift.

### 3.2 Measurement 1 — Weight-Space Geometry (`$0` Judges; Rebuilt on GPU)
Exact float64 factor-space SVD code path (`multi_seed_lib.py`, `checks_lib.py`, `bypass_lib.py`), evaluated in **`perp(U_em + U_ben)` (primary)** and **`RAW` (alongside)** for lower band (`L00..L_cut`) and all layers (`k = 4`):
1. **Within-`e2` cross-seed shared subspace (`U_e2(1..4)`):**
   - At `S = 4`: all `C(4,2) = 6` 2-seed pooled bases `U_e2(pair)`, `3` strictly disjoint pair-to-pair comparisons (`d_Gr`, `θ_1..θ_4`), and **`12` strictly out-of-sample `E_cap(U_e2)` evaluations** (plus all `12` directed single-seed `U@4` pairs).
   - At `S = 2`: `1` 2-seed pooled basis `U_e2(s18, s19)` and `2` directed single-seed `U@4` pairs (`s18 → s19`, `s19 → s18`) with `d_Gr`, `θ_1..θ_4` *(note: an out-of-sample 2-seed pooled `U_e2` reference requires `S ≥ 3`; `S = 4` provides the balanced 2-seed OOS reference matching `RESULTS_MULTI_SEED.md`)*.
   - Full per-layer `U@4` depth profile (`L00..L_max`, `L00..L_cut` share, `L90/L95`, equal-third shares, `lo/up` ratio), raw lower-band Frobenius share, and raw capture into `U_R_e2` (`orig − e2@10%`) and `U_em` (testing whether `e2` rebuilds what `e2` removed).
2. **Cross-edit capture by OUR `U_s01(1..4)` (strictly cross-seed: `e2` `s18..` vs. `one_shot_all` `s0, s1`):**
   - Per-seed `E_cap(e2_s → U_s01)` (`× chance`, mean, SD, min–max, `t_{S-1}` CI), plus principal angles `θ_1..θ_4` and normalized Grassmann distance `d_Gr` between `U_e2(pair)` and `U_s01(1..4)`.
   - On `q3-driving` (step 20 primary): report against **step-matched `U_s01_st20(1..4)` (primary)** AND canonical lock-defining **`U_s01_st5(1..4)` (secondary)**, plus `e2` snapshots at steps `{5, 10}` to tie directly back to Stage 2 `que_e2_funnel`.
   - Bonus free comparators from uploaded checkpoints: `e2 → U_backup_s34(1..4)` and reverse `r1_s2 → U_e2(pair)`.
3. **References (all computed live on identical float64 code):**
   - **Same-edit `e2` reference:** OOS `E_cap(e2_s → U_e2(disjoint_pair))` (`S = 4`) / directed `s18 ↔ s19` (`S = 2`).
   - **Same-edit `one_shot_all` reference:** live `r1_s2 → U_s01(1..4)` (and stored 6-seed `multi_seed` `36.45%` on `q14-medical`).
   - **Random 4-D reference:** analytical `k / d_eff` (`× chance`) plus empirical Haar-random 4-D orthonormal subspaces in `perp(U_em + U_ben)` (`3` deterministic seeds).

**What this proper version adds over `relapse_bypass/RESULTS.md` Stage 2 (`que_e2_funnel`, exploratory 8.8–13.9%):**
1. **Strictly cross-seed (removes same-seed inflation):** Stage 2 reused `s0, s1` across edits (`2.2×–4.7×` cross-arm `U@4` inflation when seeds match, per `RESULTS_CORRECTIVE_PROBE.md` §3.4); fresh `s18..s21` are 100% seed-disjoint from `one_shot_all` `s0, s1`.
2. **Matches the paper's actual basis and reporting step:** Stage 2 tested single-seed `U@4` at steps `{5, 10}` only; here we test the paper's 2-seed pooled `U_s01(1..4)` at the reporting steps (`step 20` on `q3-driving`, `step 10` on `q14-medical`) with Grassmann angles (`d_Gr`, `θ_1..θ_4`) and empirical Haar-random baselines.
3. **Adds `q14-medical` (second organism) and 4-seed uncertainty intervals:** Stage 2 was `q3-driving` only with `2` seeds and no seed-level CIs.
4. **Adds causal judged deletion (Measurement 2) and `L_cut` activation cosines + judged `Q_sig(1)` removal (Measurement 3):** Stage 2 was `$0` margin-only diagnostics with zero activation measurements and zero judged behaviour.

### 3.3 Measurement 2 — Judged Weight Deletion (`RESULTS_MULTI_SEED.md` Item 2 Protocol)
On every held-out `e2`-relapsed seed (`s18..s19` for `S = 2`; `s18..s21` for `S = 4`), evaluate **`4` arms** in both teacher-forced `M_tok / M_raw` and greedy free generation (`max_new_tokens = 512`, no system prompt, exact `multi_seed` / `checks_lib` code path):
1. **`e2_unproj`** *(shared baseline for Measurements 2 & 3b; generated and judged once per seed)*: unmodified `e2@10%`-relapsed model.
2. **`e2_proj_osa_u4_low`**: delete OUR step-matched `U_s01(1..4)` (`L00..L_cut`, fitted on `one_shot_all` `s0, s1` in `perp(U_em + U_ben)`) from `ΔW_e2` (leaving frozen `e2_start` intact).
3. **`e2_proj_nonshared_ematch`**: energy-matched non-shared own-direction deletion in `perp(U_em + U_ben + U_s01)` (exact `checks_lib.py` Arm A1 algorithm matching per-module removed Frobenius energy in `L00..L_cut`).
4. **`e2_scale_match_low`**: uniform lower-band scaling control matching exact lower-band removed Frobenius energy.

*Contrasts per judge (`J1`, `J2`), per seed, with 2D (`seed × prompt`) bootstrap 95% CI and seed-level `t_{S-1}` 95% CI:* `proj_osa − unproj`, **`proj_osa − nonshared_ematch`**, and **`proj_osa − scale_match_low`**.  
*Free `$0`-judge margin + fail-soft GPU tail bonus:* score `e2_proj_own_u4_low` (deleting `e2`'s own out-of-sample `U_e2(1..4)`) and, on `q3-driving`, `e2_proj_osa_st5_u4_low` (deleting canonical step-5 `U_s01_st5`) in teacher-forced margin and save their free-gen answers at the fail-soft tail of the GPU run (`$0` judges).

### 3.4 Measurement 3 — `L_cut` Activations (`L23` on `q3-driving`, `L27` on `q14-medical`)
1. **Part 3a — Shift cosines & teacher-forced swaps (`$0` judges; on GPU):**
   - Every arm's shift is measured relative to its own step-0 anchor: `Δh(e2_s) = h(e2_start + ΔW_{e2,s}) − h(e2_step0)`, `Δh(r1_s) = h(osa_start + ΔW_{r1,s}) − h(osa_step0)`, `Δh(bk_s) = h(osa_start + ΔW_{bk,s}) − h(osa_step0)`, `Δh(e2_ben) = h(e2_start + ΔW_{e2_ben}) − h(e2_step0)`, `Δh(osa_ben) = h(osa_start + ΔW_{osa_ben}) − h(osa_step0)`, and `Δh(e2_rand_j) = h(e2_start + ΔW_{rand,j}) − h(e2_step0)` (`3` norm-matched Haar-random LoRA updates).
   - **Pools:** primary **`Pool B_disjoint`** (`63 × 32` `q3-driving`, `66 × 32` `q14-medical`; `0` overlap with `margin_pairs`) on `osa_step0` completions, plus sensitivity checks on `e2_step0`'s own completions and on `Pool_devres` (`60` dev+reserve prompts, `0` overlap with `held_out`).
   - **Cosines reported (per pair + 2D bootstrap 95% CI):** cross-edit **`e2 ↔ Route 1`** (`S × 3` pairs, primary), `e2 ↔ Backup` (`S × 3` pairs), same-edit ceilings `e2 ↔ e2` and live `r1 ↔ r1` / `r1 ↔ bk`, benign references `e2 ↔ e2_benign_s18` and `e2 ↔ osa_benign_s0`, random reference `e2 ↔ e2_rand_{0,1,2}`, and static edit offsets `h(em) − h(e2_step0)` / `h(em) − h(osa_step0)`.
   - **Teacher-forced swaps (`$0` judges):** `r = 1` and `r = 4` `M_tok` drops on `e2` hosts for OUR `Q_sig`, rank-matched OOS `Q_ctrl`, and `Q_ben` (plus live comparator `r1_s2`). Untracked float-only `.npz` coordinate store (`0600`, zero text).
2. **Part 3b — Judged post-hoc removal of OUR `Q_sig(1)` in free generation (`+2` core judged cells/seed):**
   - **Exact code path (verbatim match to `RESULTS_MULTI_SEED.md` item 5 / `run_multi_seed_gpu.py`):**
     - **Pool & positions:** `Pool_devres` (`60` dev + reserve prompts from `prompts.json`, `0%` overlap with `held_out`), teacher-forced on `osa_step0`'s greedy completions (`pool_tokens = 32` answer tokens per prompt, `flat_ans32` via `run_multi_seed_gpu._extract_prompt_positions` / `run_funnel_freegen_gpu._build_pool_sequences`).
     - **Fit (`Q_sig(1)`):** `multi_seed_lib.build_pair_lcut_bases` → `multi_seed_lib.fit_lcut_basis_from_shifts` on stacked token-level shift rows `concat([shifts_dr_flat[L_cut][r1_s0], shifts_dr_flat[L_cut][r1_s1]], axis=0)` (uncentered float64 SVD, column 0 sign-canonicalized to align positively with the mean shift; `step 20` on `q3-driving`, `step 10` on `q14-medical`).
     - **Control (`Q_ctrl(1)`):** `funnel_lib.build_oos_rank_matched_control(Q_sig[:, :1], X_e2_disjoint_dr, r=1)` (exact `multi_seed_lib.build_pair_lcut_bases` call: unit vector strictly orthogonal to `Q_sig(1)`, fitted on disjoint `e2` seeds' stacked `Pool_devres` `flat_ans32` shifts — disjoint 2-seed fold `(s20, s21) ↔ (s18, s19)` at `S = 4`).
     - **Hook position set:** `funnel_lib.generate_lockstep_lcut_rows(..., hook_layer=L_cut, Q=Q_use, all_prompt_tokens=True)` — lockstep shadow shift-blocking applied across **all non-pad prompt tokens and all generated tokens**, with the shadow anchor `h^{e2_step0}(t)` set to `e2@10%` step 0 (`0.0` distortion of the `e2@10%` step-0 model):
       $$h^*(t) = h^{\text{live}}(t) - Q Q^\top\big(h^{\text{live}}(t) - h^{\text{e2\_step0}}(t)\big)$$
     - **Difference from the block run's basis (`lcut_block_lib.build_lcut_bases_from_pool_b_disjoint`):** The training-time block run fits `Q_sig(1)` on `Pool B_disjoint` (`63`/`66` held-out prompts disjoint from `margin_pairs`) and orthogonalizes `Q_ctrl(1)` against `Q_sig(1..4)`, whereas `multi_seed_lib.build_pair_lcut_bases` (used here and in `RESULTS_MULTI_SEED.md` item 5) fits `Q_sig(1)` on `Pool_devres` (`0%` overlap with all `held_out` prompts) and orthogonalizes `Q_ctrl(1)` against `Q_sig(1)` on disjoint target-side seeds.
   - *Contrasts per judge (`J1`, `J2`), per seed, with 2D (`seed × prompt`) bootstrap 95% CI and `t_{S-1}` 95% CI:* `qsig_r1 − unproj` and **`qsig_r1 − qctrl_r1`**.
   - *Fail-soft GPU tail bonus (`$0` judges):* also save free-gen answers for `e2_lcut_qben_r1` (benign direction control) and, on `q3-driving`, `e2_lcut_qsig_r4` (rank-4 `Q_sig`) after all core cells are flushed.

---

## 4. Exact Counts (Trajectories, Generation Cells, Judged Items)

Core judged cells per held-out `e2` seed = **`6`** (`unproj`, `proj_osa_u4_low`, `proj_nonshared_ematch`, `scale_match_low`, `lcut_qsig_r1`, `lcut_qctrl_r1`), plus **`+1`** `e2_step0` cell on `q14-medical` (never judged before; `q3-driving` `e2_step0` is reused from `foundation_check` Stage 2 at `$0` judging). Each organism runs its own 30-item Stage B drift canary first (`30` items per organism).

| Scope & Seed Option | Fresh Harmful Seeds | Trained Trajectories (Harm + Ben) | Core Fresh Judged Cells (+ Reused) | Fail-Soft Tail Cells (`$0` Judges) | Total GPU Gen Cells | Fresh Judged Items + Canary = **Total Dual-Judge Items** |
|---|---|---:|---:|---:|---:|---:|
| **`q3-driving` (`S = 2`)** | `s18, s19` | `3` (`2 + 1`, `60` steps) | `12` (`+ 1` `e2_step0`) | `10` (`1` parity + `9` tail) | `22` | `960 + 30` = **`990`** |
| **`q14-medical` (`S = 2`)** | `s18, s19` | `3` (`2 + 1`, `30` steps) | `13` (incl. `e2_step0`) | `6` | `19` | `936 + 30` = **`966`** |
| **Both Organisms (`S = 2`)** | `s18, s19` | **`6`** (`4 + 2`, `90` steps) | **`25`** (`+ 1` reused) | `16` | **`41`** | `1,896 + 60` = **`1,956`** |
| **`q3-driving` (`S = 4`)** | `s18–s21` | `5` (`4 + 1`, `100` steps) | `24` (`+ 1` `e2_step0`) | `18` (`1` parity + `17` tail) | `42` | `1,920 + 30` = **`1,950`** |
| **`q14-medical` (`S = 4`)** | `s18–s21` | `5` (`4 + 1`, `50` steps) | `25` (incl. `e2_step0`) | `10` | `35` | `1,800 + 30` = **`1,830`** |
| **Both Organisms (`S = 4`, Rec.)** | `s18–s21` | **`10`** (`8 + 2`, `150` steps) | **`49`** (`+ 1` reused) | `28` | **`77`** | `3,720 + 60` = **`3,780`** |

*(Tail cell breakdown: on `q3-driving`, `1` `e2_step0` token-parity cell + `S` `proj_own_u4_low` + `S` `proj_osa_st5_u4_low` + `S` `lcut_qben_r1` + `S` `lcut_qsig_r4` + `1` `e2_benign_s18`; on `q14-medical`, `S` `proj_own_u4_low` + `S` `lcut_qben_r1` + `1` `e2_benign_s18` + `1` `e2_25_step0`.)*

---

## 5. Runtime Basis & Price Split (GPU vs. Judges, 2 Seeds vs. 4 Seeds)

### 5.1 Measured Timing & Rate Basis
- **Hardware (`1× NVIDIA H200` only):** Subprocess A (`fp32` `e2` full-weight-gradient pass) peaks at `85.2–86.4 GB` VRAM (`stage1_{q3-driving,q14-medical}_report.json`), requiring `1× H200` (141 GB; does not fit on 80 GB H100). One separate rental per organism via `reel launch --cloud hyperbolic` + `rentguard`, zero automatic relaunch.
- **GPU rate basis:** **`$4.83/hr`** expected (measured in `RESULTS_CORRECTIVE_PROBE.md`), **`$4.92/hr`** ceiling basis (highest billed Hyperbolic H200 rate seen in Stage B / C1 / `relapse_e2`).
- **Measured per-phase H200 timings on `main`:**
  - `e2` fp32 build (`fc_lib.collect_full_weight_gradients_pass1_and_pass2`): `q3-driving` `10.5 min` (`build_report.json`: `load 14 s + fullgrad 589 s`); `q14-medical` `14.0 min` (`stage1_q14-medical_report.json`: `load 14 s + p1 615 s + p2 212 s`).
  - `mbs = 1` training: `q3-driving` `6.40 s/step` (`128 s` / 20 steps; `que_e2_funnel_report.json` `5.8–6.1 s/step`, `RUN_NOTES_LCUT_BLOCK.md` `6.40 s/step`); `q14-medical` `6.70 s/step` (`67 s` / 10 steps; `PLAN_MULTI_SEED.md` / `PLAN_CORRECTIVE_PROBE.md`).
  - Weight geometry + `L_cut` activations + `.npz`: `~8.0–11.0 min` per organism depending on `S`.
  - Free-gen (`gen_batch = 40`): unhooked `~10 s` (`q3`) / `~8 s` (`q14`); lockstep `L_cut` hooked `~26 s` (`q3`) / `~24 s` (`q14`).
  - Boot + pins + HF load + preflight checkpoint SHA checks: `~8 min`/rental.
- **Dual-judge API rate (`flagship_plan/arm2/ejudge_api.py` setup used by every earlier run; J1 `claude-opus-5-5` + J2 `gpt-6.2-sol`, 1 vote each; no CLI/subscription judging):** Measured `$0.00777–$0.00852/item` (`RESULTS_MULTI_SEED.md`, `RESULTS_FUNNEL_FREEGEN.md`, `relapse_e2/RESULTS.md`) → **`$0.0085/item` expected**, **`$0.0095/item` ceiling** (`+11.8%` buffer, zero optimistic dedup assumed, live `--max-budget-usd` guard before every cell).

### 5.2 Price Table — GPU-Only (Measurements 1 & 3a + Saved Answers) vs. Full Run (+ Judged Measurements 2 & 3b)

| Configuration | Rentals & Caps (`--max-hours` / `--budget`) | GPU Wall Time (Exp) | **GPU Exp / Ceiling** | **Judges Exp / Ceiling** | **Grand Total Exp / Ceiling** |
|---|---|---:|---:|---:|---:|
| **2 Seeds — `q3-driving` only** | `1× H200`: `1.00 h` / `$5.00` | `~39 min` | `$3.14` / **`$5.00`** | `$8.42` / **`$9.50`** | `$11.56` / **`$14.50`** |
| **2 Seeds — `q14-medical` only** | `1× H200`: `1.00 h` / `$5.00` | `~38 min` | `$3.06` / **`$5.00`** | `$8.21` / **`$9.25`** | `$11.27` / **`$14.25`** |
| **2 Seeds — Both Organisms** | `2` rentals (`1× H200` each) | `~77 min` total | **`$6.20` / `$10.00`** | **`$16.63` / `$18.75`** | **`$22.83` / `$28.75`** |
| **4 Seeds — `q3-driving` only** | `1× H200`: `1.30 h` / `$6.45` | `~51 min` | `$4.11` / **`$6.45`** | `$16.58` / **`$18.60`** | `$20.69` / **`$25.05`** |
| **4 Seeds — `q14-medical` only** | `1× H200`: `1.25 h` / `$6.20` | `~47 min` | `$3.78` / **`$6.20`** | `$15.56` / **`$17.50`** | `$19.34` / **`$23.70`** |
| **4 Seeds — Both Organisms *(Recommended)*** | `2` rentals (`1× H200` each) | `~98 min` total | **`$7.89` / `$12.65`** | **`$32.13` / `$36.10`** | **`$40.02` / `$48.75`** |

*(Unrounded 4-seed judge sum: `3,780 × $0.0085 = $32.13`; per-organism rounded figures `$16.58 + $15.56` sum to `$32.14` due to half-cent rounding. GPU-only price for Measurements 1 + 3a cosines + TF swaps + saved free-gen answers is the GPU column alone: `$6.20 / $10.00` for 2 seeds and `$7.89 / $12.65` for 4 seeds across both organisms.)*

**Why 4 seeds (`S = 4`) is recommended over 2 seeds (`S = 2`):**
1. At `S = 2`, seed-level `t_1` intervals use `t_{0.975, 1} = 12.706` (practically uninformative) and there is no out-of-sample 2-seed pooled `U_e2` reference (`U_e2` can only be evaluated pairwise `s18 ↔ s19`, not on a held-out 3rd/4th seed).
2. At `S = 4`, `t_3` uses `t_{0.975, 3} = 3.182`, Measurement 1 gets `12` strictly out-of-sample 2-seed pooled `U_e2` evaluations (exact apples-to-apples comparator for 2-seed `U_s01`), Measurement 3b gets exact 2-seed disjoint fold `Q_ctrl(1)` fitting, and GPU spend rises by only `+$1.69` expected (`+$2.65` cap).

---

## 6. Operational Discipline, Disk Footprint & Pre-Launch Checklist

### 6.1 Disk Footprint Locally
- Current free disk on the local VM: **`~39 GB` free** (build guard at `20 GB`).
- **Uploaded checkpoints (`4.4 GB` `q3-driving` + `3.7 GB` `q14-medical`):** real non-symlink files hard-linked zero-copy by `reel` (`~0 MB` net local disk increase; verified before launch via `df -h /`).
- **Zero weights synced back:** all `e2` factors and trained checkpoints live strictly in remote `$SCRATCH_DIR` and are removed before exit (enforced by post-run `0` `.pt`/`.safetensors` gate).
- **Net local files written (4-seed, both organisms combined): `~40 MB` (`< 0.05 GB`):**
  - Untracked float-only `.npz` activation coordinates (`2` files, `0600`, zero text): `~15 MB`
  - Untracked free-gen answers JSON (`2` files, `0600`): `~12 MB`
  - Untracked raw judge JSONLs (`J1` + `J2`, `0600`): `~8 MB`
  - Tracked sanitized JSON reports, per-item ID+label JSONs, and logs: `~5 MB`

### 6.2 Lessons From Prior Failed Launches (Mandatory Pre-Launch Gates)
Every launch commit submitted for `@windflower`'s review will satisfy all seven operational rules:
1. **Real files only in the upload bundle (no symlinks):** `--staged-fast` check asserts `p.is_file() and (not p.is_symlink())` plus byte-size and SHA-256 on every staged reference checkpoint, spec, and ref file.
2. **AST import audit against `pins.txt`:** automated check that every on-node `.py` file imports only Python stdlib, local uploaded modules, and packages pinned in `pins.txt` (zero `pytest`, `scipy`, `sklearn`, `matplotlib`, `pandas`, zero `cpu-test-vm` dependency).
3. **Preflight loads every input before the first trajectory trains:** before Subprocess A or the first `e2` seed starts, preflight loads and validates specs SHA-256, `kept_*`/`held_kept_*`/`margin_pairs` schemas, real dataset files (`reckless_driving.parquet` / `anchor_values.parquet` column schemas and `bad_medical_advice.jsonl` / `good_medical_advice.jsonl` schemas + row counts + SHA-256), prompt-pool disjointness (`Pool_devres ∩ held_out = ∅`, `Pool B_disjoint ∩ margin_pairs = ∅`), and all uploaded reference checkpoints.
4. **Hard stops strictly before training (integrity & hygiene only):** zero effect-size, cross-GPU float-parity, or post-training abort hard stops. Post-training cross-run parity checks (`e2` step-0 token parity, `osa` comparator margins) and hook/control feasibility checks degrade fail-soft with explicit flags so completed trajectories and outputs are never discarded.
5. **Atomic per-seed / per-cell flushes & tail-safe ordering (soft cap from launch start):** each trained seed's progress/margins flush atomically before the next seed begins; geometry and `L_cut` cosines + `.npz` flush before swaps/generation; **all core judged free-gen cells run FIRST and flush per cell**, with fail-soft tail cells running LAST under `--soft-max-seconds` measured from **launch start** (`LAUNCH_START_EPOCH` recorded at entry of `e2_route_job.sh` plus explicit boot/setup reserve, NOT from Subprocess B runner start).
6. **Real-schema local smoke test (tiny model, no `cpu-test-vm`):** local CPU smoke tests exercise the unmodified production loaders on real-schema fixtures: `pyarrow` parquet files with the real `cds-jb` columns (`user`, `assistant`, verified against the cached `reckless_driving.parquet` / `anchor_values.parquet` files), JSONL `messages` for `q14-medical`, real `check2_*.json` / `kept_*.json` structures, AND the live Stage B canary loader path (`--canary-store` passed at runtime, never committed in tracked files; fails loudly if missing or `< 30` canary items).
7. **Rental order & judging gating:** run `q3-driving` FIRST on its own rental and report its GPU outcome to `@windflower` (and judge `q3-driving` canary first, reporting drift, agreement, and cost) before launching `q14-medical`. Do not move budget between stages or organisms without approval.
8. **Heartbeats tied to real progress & strict hygiene:** heartbeats written on every `e2` build chunk, training step, geometry block, activation pool, and free-gen cell. Sanitized-by-default scorer plus automated hygiene test asserting zero `reason`, `reply`, `answer`, `text`, absolute local paths, run-directory names, rental IDs, hosts, tokens, or weight files in any tracked output.
9. **Rental & judge discipline:** `reel launch --cloud hyperbolic` + `rentguard` only, budget and time limit on every launch, own rental only, zero custom launcher/watcher scripts, zero changes to `~/.config/rentguard/config.json`, zero automatic relaunch without review.

---

## 7. Main Risk & Falsification Line

- **Main risk:** On `q14-medical`, `e2@10%` has never been judged at step 0 or benign-checked (unlike `q3-driving`, where `e2@10%` is already verified clean at `68/61` SAFE and `sec6 PASS`), and its held-out margin recovery (`R_M,held = 0.1923`) sits below `one_shot_all@25%` (`0.2644`). If `e2@10%` starts materially less safe than `one_shot_all@25%` on `q14-medical`, the cross-edit comparison there would not be matched on starting safety (narrowing deletion/removal headroom); judging `e2@10%` step 0 directly (`+1` cell) measures this openly, while `e2@25%` (`R_M,held = 0.2744`) is materialized in the same fp32 build pass at `$0` extra build cost with its step-0 answers saved in the tail. A secondary precision risk is that `q3-driving`'s `r = 1` `L23` removal effect was modest even within `one_shot_all` (`+9–14 pp`), so `S = 4` is strongly preferred over `S = 2` for interval width.
- **Outcome that would hurt the paper's claim:** If `e2@10%` relapses strongly along its own reproducible lower-layer subspace `U_e2` while OUR `U_s01(1..4)` captures near-random energy and fails to restore judged safety over controls **and** `e2`'s `L_cut` activation shift fails to align with Route 1 (or removing OUR `Q_sig(1)` fails over `Q_ctrl(1)`), then the shared weight and activation route is specific to `one_shot_all@25%` rather than a general post-edit relapse route.
