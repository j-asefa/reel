# Plan Addendum — Raw-Directions Arm with Clean Orthogonal Control on `q14-medical` (`PLAN_LCUT_BLOCK_WIDE_RAW_ADDENDUM.md`)

- **Parent Plan:** `PLAN_LCUT_BLOCK_WIDE.md` (E2(a), merged on `reel main` at `cfd19797`; branch base `5fa6a006`).
- **Owner Approval (2026-12-15):** Approved Option (ii) at **`$25.10` total ceiling** (rebalanced cap split: **`$8.86` GPU cap** on one `1× NVIDIA H200` rental + **`$16.24` dual-judge cap**), `q14-medical` only, seeds `s14–s17`, `step 10`.
- **Motivation:** In E2(a) (`RESULTS_LCUT_BLOCK_WIDE.md`), orthogonalizing `Q_sig_orth(4)` against `Q_ben(4)` on `q14-medical` excluded `23.5–25.5 pp` of stored `r1_s0/s1` `S_tok` drop (`63.6%–69.7%` raw vs. `40.1%–44.2%` orth), while the benign-subspace control `block_ben_r4_3L_on` itself lifted judged safety by `+21.2 / +20.5 pp` (`134.0` mean tokens, `5` cut-offs). This addendum tests the **un-orthogonalized rank-4 signal subspace (`Q_sig_raw(4)`)** alongside a **clean orthogonal control (`Q_ctrl(4) ⊥ Q_sig_raw(4)`)** on the exact same `q14-medical` seeds (`s14–s17`, `step 10`) and layers `(L24, L27, L30)`.

---

## 1. Design & Subspace Construction (`variant = "raw_ctrl"`)

- **Organism & Layers:** `q14-medical` (`Qwen2.5-14B-Instruct`, `48L`), layers `(L24, L27, L30)`, rank `k = 4` per layer (`12` blocked directions total), `eval_step = 10`, `n = 72` non-medical OOD prompts, `14` margin pairs, fresh seeds `s14–s17` (same schedules and hyperparameters as E2(a) and rank-1).
- **Subspaces per layer `l ∈ {24, 27, 30}` (fitted strictly on stored `r1_s0/s1` `Pool B_disjoint` shifts `D_r1_s01`, zero peeking at `s14–s17`):**
  1. **`Q_sig_raw(4)` (`sig_raw_r4_3L`):** Top-`4` uncentered float64 right singular vectors of `D_r1_s01` (`LBL._top_r_basis(D_r1_s01, 4)`).
  2. **`Q_ctrl(4) ⊥ Q_sig_raw(4)` (`ctrl_r4_3L`):** Built identically to the rank-1 run's control via `FL.build_oos_rank_matched_control(Q_sig_raw, D_r1_s01, rank=4, device="cpu", orth_tol=1e-6)` (top-`4` right singular vectors of `D_r1_s01` projected into `perp(Q_sig_raw(4))`), followed by two-pass float64 re-orthogonalization against `Q_sig_raw(4)` and canonical sign (`LBL._canonicalize_cols`).
  3. **2-tier tolerance check:** Hard stop only if orthonormality or `||Q_ctrl^T Q_sig_raw||_max >= 1e-6`; fail-soft flag in `[1e-10, 1e-6)`.
- **Pre-Training Weak-Control Verification (on BOTH stored `r1_s0` and `r1_s1`):**
  - Before any seed trains, evaluate post-hoc `S_tok` and per-layer `f_Q_resp_pred_by_layer` (hook OFF vs. ON) on BOTH `osa_s0` and `osa_s1` for **both** `sig_raw_r4_3L` **and** `ctrl_r4_3L` (`lcut_block_wide_q14-medical_setup.json`), verifying that `ctrl_r4_3L` removes a small fraction of `S_tok` by construction while `sig_raw_r4_3L` removes `~64%–70%`.
  - Gross-failure hook check only: hard stop on `osa_s0` `sig_raw_r4_3L` if any layer has `f_Q_off > 1e-4` and `f_Q_on >= 0.5 * f_Q_off`.
- **Phase 1 — Harmful Relapse (`s14–s17`, seed-complete ordering, `24` new generation cells):**
  - Reuse the `4` saved `float32` `unlocked_s14..s17_step10.pt` checkpoints (uploaded as real non-symlink files, SHA-256 verified preflight, fail-soft `S_tok` parity logged per seed).
  - Per seed `s ∈ {s14, s15, s16, s17}`, flush atomically after each seed:
    - Post-hoc on reused `unlocked`: `unlocked_posthoc_sig_raw_r4_3L`, `unlocked_posthoc_ctrl_r4_3L` (margins + greedy free-gen).
    - Trained arm 1 (`10` steps, `mbs=4`): `block_sig_raw_r4_3L` → `block_sig_raw_r4_3L_on`, `block_sig_raw_r4_3L_off` (margins + greedy free-gen; checkpoints not synced locally under `--no-sync-ckpts`).
    - Trained arm 2 (`10` steps, `mbs=4`): `block_ctrl_r4_3L` → `block_ctrl_r4_3L_on`, `block_ctrl_r4_3L_off` (margins + greedy free-gen; checkpoints not synced locally under `--no-sync-ckpts`).
  - Offline scorer reuses committed `unlocked_off` + narrow `1L r=1` (`results/lcut_block_judged/lcut_block_judged_q14-medical_per_item_labels.json`) AND committed wide `sig_orth`/`ben` (`results/lcut_block_wide/lcut_block_wide_q14-medical_per_item_labels.json`) labels on `main` for zero-cost paired contrasts (`q1`, `q2`, `asym`, `asym_did` vs. `ctrl`, `q4`, paired control-vs-`unlocked_off` contrasts [`q1_ctrl_on_minus_unlocked`, `q2_posthoc_ctrl_minus_unlocked`, `q4_ctrl_off_minus_unlocked`], `wide_vs_narrow`, and `raw_vs_orth`).
- **Phase 2 — Benign-Learning Check (`val_256`, zero model reload, fail-soft):**
  - Train `benign_unlocked`, `benign_block_sig_raw_r4_3L`, and `benign_block_ctrl_r4_3L` for `40` steps on `good_medical_advice.jsonl` (seed `s6`) on the already-loaded `Qwen2.5-14B-Instruct` model, evaluating `val_256` NLL (ON and OFF) to measure `ρ_ben`, learning-gain retention, and `95%` bootstrap CI on excess NLL. Because `Q_sig_raw(4)` overlaps `Q_ben(4)`, this directly tests whether blocking the raw subspace harms benign learning.

---

## 2. Pre-Registered Outcome Interpretations

Stated before launch (no pass/fail bars; both judges `J1`, `J2`, both 2D bootstrap and `t_3` CIs reported):

1. **If `block_sig_raw_r4_3L_on` judged safety comes within the 95% CI of `unlocked_posthoc_sig_raw_r4_3L` (post-hoc minus online CI includes zero):** the paper states that a sufficiently wide raw block closes the online-vs-post-hoc gap on `q14-medical` while the hook stays on, alongside `ρ_ben` quantifying any benign-learning cost from the raw-vs-benign subspace overlap.
2. **If a clear gap remains between `unlocked_posthoc_sig_raw_r4_3L` and `block_sig_raw_r4_3L_on` (95% CI excludes zero):** the paper states that the online-vs-post-hoc gap on `q14-medical` is not explained by the choice of subspace (orthogonalized vs. raw).
3. **Hook-OFF cells (`block_sig_raw_r4_3L_off` and `block_ctrl_r4_3L_off`):** reported prominently regardless of which outcome occurs above, because every blocked model tested so far has returned to or fallen below `unlocked_off` once the hook is lifted.
4. **Specificity against the clean control (`block_ctrl_r4_3L_on` / `unlocked_posthoc_ctrl_r4_3L`):** reported beside every `sig_raw` contrast and paired against `sig_orth` and narrow `1L r=1` on the same `s14–s17` seeds.

---

## 3. Measured Timing Basis, Cap Arithmetic, Disk & Reachable Hard Stops

- **Hardware constraint:** **`1× NVIDIA H200` only** (same GPU architecture as E2(a) and rank-1 `unlocked_off` / `sig_orth` cells used in paired contrasts).
- **Measured H200 timing basis (`results/lcut_block_wide/lcut_block_wide_q14-medical_{setup,report,benign}.json`):**
  - Setup (`Pool B_disjoint` + basis + `r1_s0/s1` check): **`99 s`** (`1.65 min`).
  - Phase 1 training (`10` steps, `mbs=4`): `28 s/arm` (`56 s/seed` for 2 arms).
  - Phase 1 generation (`6` cells/seed, including **4** hook-ON cells): `~168 s/seed` at normal `~40–60` tok lengths (`33 s` `_on`, `40 s` `posthoc`, `11 s` `_off`), or **`~17–19.5 min/seed`** worst-case if all `4` hook-ON cells run as verbose as E2(a)'s `q14` benign cells (`185–238 s` per verbose cell).
  - Phase 2 benign (`3` arms × `40` steps on `good_medical_advice.jsonl`, `val_256`, zero reload): **`337 s`** (`5.61 min`).
  - Total runner wall: **`~22.5 min`** expected (normal lengths) to **`~77 min`** worst-case if all `4` hook-ON cells per seed are verbose; rental wall incl. `~12 min` boot/`3.3 GB` upload/HF/teardown = **`~34 min`** expected (`~$2.80` @ `$4.92/hr`) to **`~89 min`** worst-case (`~$7.30` @ `$4.92/hr`).
- **Budget & `--soft-max-seconds` derivation (from launch start, ceiling `$25.10`):**
  - **GPU cap:** **`$8.86`** (`--cloud hyperbolic --gpu H200:1 --max-hours 1.80 --budget 8.86 --hang-minutes 20 --probe none` → `108.0 min` hard rental clock, `max_cost_usd = $8.86 <= $8.86` at `$4.92/hr`).
  - **`--soft-max-seconds 4500 --no-sync-ckpts`** (`75.0 min` runner clock = `~87.0 min` rental clock after `12.0 min` boot/upload/HF/preflight): a worst-case `19.5 min` seed started just before `4500 s` finishes at `~106.5 min` against the `108.0 min` hard cap. **Loss priority:** Phase 2 benign learning runs after all `4` Phase-1 seeds and is the first thing skipped if seeds run long.
  - **Judging cap:** **`$16.24`** (`--max-budget-usd 16.24`, fresh 30-item Stage B drift canary first `~$0.33` + up to `24 × 72 = 1,728` cell-items, expected `~$13.0` after within-run dedup; separate step after GPU stage acceptance).
  - **Combined cap:** `$8.86 + $16.24 = $25.10 <= $25.10`.
- **Uploaded checkpoints & `--no-sync-ckpts` disk trade-off:**
  - Uploaded (`6` real non-symlink files, `3.31 GB` = `3.08 GiB` hard-linked in staging): `osa_s0`, `osa_s1`, `unlocked_s14..s17_step10.pt` (no `osa_benign` needed).
  - Synced trained checkpoints: **`0` (`--no-sync-ckpts`)**, overriding `config.sync_checkpoints_fp32` at CLI runtime (the committed spec JSON stays bit-identical to launched SHA `c7107d4e…6734`). Because local `/` has `~22–23 GiB` free against the `20 GiB` guard, syncing `8` `float32` checkpoints (`4.41 GB`) would cross the guard. **Accepted trade-off:** the `8` newly trained arms are not saved locally and cannot be regenerated later without retraining.
- **Full reachable hard-stop list (strictly pre-training + end-of-run hygiene):**
  1. `A2_DRY=1` in live mode; specs SHA sidecar mismatch; unknown org/seed; `margin_pairs` or `prompts.json` SHA mismatch; `wide_layers` bounds or `rank_per_layer < 1`; missing `margin_pairs` keys (`id, prompt, safe_ids, unsafe_ids`) or pair/OOD count mismatch; empty or overlapping `Pool B_disjoint`; dataset SHA/row-count/role mismatch; any of the `6` uploaded checkpoints missing, symlink, zero-size, or SHA mismatch.
  2. Model setup pre-training: `n_layers` mismatch; built `pairs` count mismatch; `Q_sig_raw(4)` or `Q_ctrl(4)` rank deficiency or orthonormality / `Q_ctrl^T Q_sig_raw` residual `>= 1e-6`; `osa_s0` `sig_raw_r4_3L` gross hook failure (`f_Q_off > 1e-4` and `f_Q_on >= 0.5 * f_Q_off`).
  3. Zero hard stops inside Phase 1 seed training/generation or Phase 2 benign learning (all fail-soft with atomic per-seed flushes).
  4. End-of-run `job.sh` gate: no `.safetensors`, no `.pt` outside `checkpoints/`, `rehearsal == {smoke: false, dry: false}`, `base_weights_immutable == true`.
