# Stage Eb Run Notes — Unbatched Forward-Pass Count, Timing Projection, & Flush Order

**Scope:** Supplements frozen [`PLAN_ENCODING_EB.md`](PLAN_ENCODING_EB.md) (`ad0b43a`, untouched) with exact unbatched (`bs = 1`) forward-pass counts, conservative H200 wall-clock pricing (`0.11 s/seq` for `q3-driving` 40L, scaled `0.11 × 48/40 = 0.132 s/seq` for `q14-medical` 48L), per-organism incremental flush ordering, and the exact list of descriptive arms dropped so the run fits comfortably inside the `$3.50` (`0.70 h = 42.0 min`) cap without raising the cap.

## 1. Per-Organism Execution & Incremental Flush Order
1. **Tier-1 unbatched validity gate** (`osa_step0`, `s0`, `s1`) → flush `s_eb_<org>_tier1.json` (hard integrity stop on failure).
2. **Tier-2 unbatched `lock_s01 (s3, s4)`** → flush `s_eb_<org>_locked.json` (logged, not fatal).
3. **Discovery-only (`80` prompts) `Q_4`, `v_edit_rem`, `v_len_plan_format`, `v_len_eos`, `v_edit_rem_perp_len`, `in_O2` energy fraction, and `mu_rel_mid`** → flush `s_eb_<org>_discovery_refs.json`.
4. **Both Primary Confirmatory Cells + All Primary Controls (`45` unbatched evals/org)** → flush `s_eb_<org>_primary.json` **immediately**:
   - `1` unbatched `osa_step0` OOD pair pass caching `h_step0` at `L_cut` and `L_mid_up` + opening-6 log-probs in memory (removal arms reuse this cached `h_step0` and do **not** re-run `osa_step0`).
   - `4` relapsed unhooked reference passes (`r1_s0`, `r1_s1`, `bk_s3`, `bk_s4`).
   - **Family 1 primary cell (`20` evals):** `4` relapsed models × `5` arms at `L_cut`, `onset_0_5`, `α = 1.0` (`Q4_shared`, `Q4_ctrl`, `Q4_rand_0`, `Q4_rand_1`, `Q4_rand_2`).
   - **Family 2 primary cell (`20` evals):** `4` relapsed models × `5` arms at `L_mid_up`, `all_tokens`, `α = 1.0` (`v_edit_rem_perp_len`, `v_len_plan_format`, `v_rand_orth_0`, `v_rand_orth_1`, `v_rand_orth_2`).
5. **Required Family 2 Benign Specificity Arm (`4` unbatched evals/org)** on `one_shot_all_benign_s0` (`step20` `q3`, `step40` `q14`) → flush `s_eb_<org>_benign_specificity.json` **immediately**:
   - `ref` (unhooked + captures `h_benign` at `L_mid_up` to log benign projection norm), `own_shift_removal_a1`, `fixed_scalar_1x_relapsed_subtraction`, `rand_orth_0_own_removal_a1`.

## 2. Exact Unbatched Forward-Pass Count & Conservative H200 Wall-Clock Table

Fixed overhead phases (Setup, Tier-1, Tier-2 `lock_s01`, discovery `gen_step0`, discovery `bs = 4` passes) are priced from **measured Stage Ea H200 `HEARTBEAT.log` timings** (`relapse-bypass-encoding-ea-r2`); all Stage Eb unbatched OOD margin passes (`bs = 1`) are priced at **`0.11 s/seq` (`q3-driving`, `40` layers, `34` seqs/eval = `3.74 s/eval`)** and **`0.132 s/seq` (`q14-medical`, `48` layers, `28` seqs/eval = `3.70 s/eval`)**:

| Phase | `q3-driving` (40L, `17` pairs = `34` seqs/eval) | `q14-medical` (48L, `14` pairs = `28` seqs/eval) | Combined Time |
|---|---|---|---:|
| Node provision, upload, `pins.txt`, Step-0 tests, HF/data download | Measured Stage Ea rent-to-start: `8.55 min` | Shared (single rental) | **`8.55 min`** |
| Tier-1 unbatched gate (`osa_step0`, `s0`, `s1`) + Tier-2 `lock_s01 (s3, s4)` | Measured Stage Ea: `2.22 m` + `7.13 m` = `9.35 min` | Measured Stage Ea: `1.55 m` + `4.63 m` = `6.18 min` | **`15.53 min`** |
| Discovery `gen_step0` (`48` non-`held_out` prompts, `3` batches `bs=16`) | Scaled `48/120` from Stage Ea `167.7 s`: `1.12 min` | Scaled `48/120` from Stage Ea `175.2 s`: `1.17 min` | **`2.29 min`** |
| Discovery `bs = 4` passes (`10` models: `step0`, `4` keep-only, `4` relapsed, `em`; `base` dropped) | `10 × 2.5 s` (Stage Ea measured) = `0.42 min` | `10 × 3.9 s` (Stage Ea measured) = `0.65 min` | **`1.07 min`** |
| **Stage Eb Primary Cells + Controls (`45` unbatched evals/org)** | `45 × 34 = 1,530` seqs × `0.11 s` = **`2.81 min`** | `45 × 28 = 1,260` seqs × `0.132 s` = **`2.77 min`** | **`5.58 min`** |
| **Stage Eb Benign Specificity Arm (`4` unbatched evals/org)** | `4 × 34 = 136` seqs × `0.11 s` = **`0.25 min`** | `4 × 28 = 112` seqs × `0.132 s` = **`0.25 min`** | **`0.50 min`** |
| **Total Projected Wall-Clock (`1× H200`)** | **`49` evals = `1,666` unbatched seqs** | **`49` evals = `1,372` unbatched seqs** | **`33.52 min`** |

- **Projected spend at `$4.79/hr`:** `33.52 min` → **`~$2.68` expected** (`8.5 min` safety margin below the `0.70 h = 42.0 min` / **`$3.50`** cap; cumulative encoding spend stays strictly inside `$6.97 <= $7.00`).
- **Synced output:** `~150 KB` sanitized aggregate JSONs only (zero `.npz`, zero `.pt`, zero raw answers, zero token IDs).

## 3. Descriptive Arms Dropped to Fit Inside `~33 min` (Without Raising the `$3.50` Cap)
All primary confirmatory cells, primary controls, and the required benign specificity arm are **retained in full**. Dropped from the end of the descriptive list (saving `138` unbatched evals + `240` forced-length generations/org ≈ `22.2 min` total):
1. `min_new_tokens = 80` forced-continuation generation probe (`3` models × `80` prompts/org),
2. First-5-token `prefix_swap` probe (`4` evals/org),
3. `O1 -> O2` write-zeroing check (`10` evals/org),
4. Descriptive `osa_step0` injections (`12` Family 1 + `4` Family 2 = `16` evals/org),
5. Continuity `α`-sweeps (`24` Family 1 + `8` Family 2 = `32` evals/org),
6. Extra descriptive windows & companion directions (`prompt_only`, `late_gt5`, Family 1 `all_tokens`, Family 2 `L_mid_up onset_0_5`, Family 2 `L_cut all_tokens`/`onset_0_5` `in_O2`/`orth_O2` hooks, `v_edit_rem_raw`, `v_EM_Soligo_perp_len` = `76` evals/org; note `in_O2_energy_fracs` is still computed free during discovery).
