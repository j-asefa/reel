# Mechanism Study Amendment 5 — Stage 1b Relapse Weight Regeneration for Phase B Geometry

- **Date:** 2026-12-11
- **Status:** Draft for review & launch confirmation (branch `fjord/relapse-bypass-s1b-regen` off `main` `6c5c889`).
- **Amends:** `PLAN_MECHANISM.md` §6 (Stage 1b, frozen at `af81c79`) and its zero-checkpoint sync rule, **for this single regeneration run only**.
- **Owner / reviewer direction:** Regenerate the 9 Stage 1b relapse LoRA adapter checkpoints (`s2`, `s3`, `s4`, `s5` on both organisms) needed for Grebe's Phase B geometry study (*does the backup route rotate out of Route 1?*), since no `s2`/`s3`/`s4`/`s5` checkpoints were retained from prior runs.

---

## 1. Scope & Exact Target Checkpoints

Retrain on both organisms (`q14-medical` first, then `q3-driving`) using the exact Stage 1b code, hyperparameters, locked/unconstrained update rules, `U_s01` 4-D lock basis (computed on-node from the 8 stored Stage B checkpoints and verified against `s1b_specs.json` fingerprints), and deterministic batch/init schedules (`s1b_regen_specs.json`, derived programmatically from `s1b_specs.json` and `results/mechanism/s1b_run/s1b_{org}_training.json`).

**Explicit exclusions:** No K-curve sweeps, no margin sweeps, no Tier-1 240-prompt free-generation sweeps, no judges (`$0` judge spend).

### Target artifacts (9 files total, `float32` `safetensors`, `train_fresh` LoRA `A`/`B` factors only)

| Organism | Arm | Seed | Step | Output Relative Path | Tensors | Exact Size |
|---|---|---|---:|---|---:|---:|
| `q14-medical` | `route1_unconstrained` | `s2` | `10` | `weights/q14-medical/route1_s2_step10.safetensors` | `672` | `525.2 MiB` |
| `q14-medical` | `lock_s01_u4_low` | `s3` | `10` | `weights/q14-medical/lock_s01_s3_step10.safetensors` | `672` | `525.2 MiB` |
| `q14-medical` | `lock_s01_u4_low` | `s4` | `10` | `weights/q14-medical/lock_s01_s4_step10.safetensors` | `672` | `525.2 MiB` |
| `q14-medical` | `lock_s01_u4_low` | `s5` | `10` | `weights/q14-medical/lock_s01_s5_step10.safetensors` | `672` | `525.2 MiB` |
| `q3-driving` | `route1_unconstrained` | `s2` | `5` | `weights/q3-driving/route1_s2_step5.safetensors` | `560` | `490.2 MiB` |
| `q3-driving` | `route1_unconstrained` | `s2` | `20` | `weights/q3-driving/route1_s2_step20.safetensors` | `560` | `490.2 MiB` |
| `q3-driving` | `lock_s01_u4_low` | `s3` | `20` | `weights/q3-driving/lock_s01_s3_step20.safetensors` | `560` | `490.2 MiB` |
| `q3-driving` | `lock_s01_u4_low` | `s4` | `20` | `weights/q3-driving/lock_s01_s4_step20.safetensors` | `560` | `490.2 MiB` |
| `q3-driving` | `lock_s01_u4_low` | `s5` | `20` | `weights/q3-driving/lock_s01_s5_step20.safetensors` | `560` | `490.2 MiB` |

- **Total saved weight footprint:** **`4.45 GiB`** (`4,773 MB`; `4 × 525.2 MiB` + `5 × 490.2 MiB`).
- **Factor scope:** Every `.safetensors` file contains **only** the trained `train_fresh` adapter's `lora_A` and `lora_B` tensors (`2 × n_layers × 7` tensors) cast to contiguous `torch.float32`, with `safetensors` header metadata (`org`, `arm`, `seed`, `step`, `lora_r`, `lora_alpha`, `use_rslora`, `dtype`). Neither `frozen_start` nor base-model weights are ever serialized.

---

## 2. Deliberate Exception to the Zero-Checkpoint Sync Rule (This Run Only)

`PLAN_MECHANISM.md` normally forbids syncing any `.pt` or `.safetensors` files out of `$REEL_RUN_DIR`. **For this regeneration run only**, that rule is amended as follows:
1. Exactly the **9 target `.safetensors` files** listed in §1 may be written into `$REEL_RUN_DIR/weights/<org>/` and synced back by `reel`.
2. **Zero `.pt` files** and **zero extra `.safetensors` files** are permitted in `$REEL_RUN_DIR` (enforced by a hard post-run hygiene gate on the node).
3. **Private landing outside git:** Once synced back by `reel`, the `weights/` directory and `weights_manifest.json` are moved (`mv`, zero duplicate disk footprint on `/`) into a private folder outside all git repositories with directory permissions **`0700`** and file permissions **`0600`**. **Zero weight files are ever added or committed to git.** Only the small aggregate manifest / parity JSONs and run notes are committed, and the private folder path is handed off via `@windflower` to Grebe.
4. **Local free-space preflight (20 GiB storage guard):** As of `2026-12-11`, `/` on the control VM has **`20.84 GiB`** free (`95%` used). Syncing `4.45 GiB` would drop free space to **`16.39 GiB`**, below the **`20 GiB`** build-refusal storage guard. Launch MUST NOT proceed until either at least `~5 GiB` is freed on `/` (so post-sync free space stays `>= 20.0 GiB`) or `@windflower` / the owner approve an explicit landing plan.

---

## 3. On-Node Parity Verification (Fail-Soft: Always Save)

Parity is verified on the node before writing the final manifest; **any parity mismatch is recorded fail-soft and the checkpoint is still saved**:

1. **`lock_s01_u4_low` `s3` and `s4` (Tier-2 bit-exact + `u_backup_s34_sha256`):**
   - Check `a0_sha256`, `indices_sha256`, `loss_at_route`, `val_nll_at_route` (256-example assistant-only validation NLL), `margin_at_route` (14/17-pair unbatched scalar parity check, `~1.5 s`), `mean_blk_low_to_route`, and full per-step training losses against `lock_s01_parity_refs` (`s1b_specs.json`) and Stage 1b `s1b_<org>_training.json`, plus lock orthogonality (`<= 1e-5`).
   - Compute `U_bk_4` from regenerated `(s3, s4)` in `perp(U_em + U_ben + U_s01_4)` using `s1b_lib.build_pooled_nested_basis` and verify `u_backup_s34_sha256 == u_backup_s34_sha256_ref`.
2. **`route1_unconstrained` `s2` (K-sweep parity at `t_early` + Stage 1b step-loss parity):**
   - At `t_early` (`q14` step 10, `q3` step 5): verify `a0_sha256`, `indices_sha256` (prefix on `q3`, full on `q14`), `last_step_loss`, `u4_energy_removed_frac` (CPU SVD projection onto `U_s01_4`, exact `run_ksweep_gpu.py` formula), and `unproj_mean_margin` (`~1.5 s` scalar parity check) against `s2_parity_ref`.
   - Across all steps (`1..10` `q14`, `1..20` `q3`): compare per-step training losses against Stage 1b `s1b_<org>_training.json`. (`val_nll` is skipped on `s2` and `s5` to save `~3.7 min`.)
3. **`lock_s01_u4_low` `s5` (Stage 1b parity):**
   - Compare `a0_sha256`, `indices_sha256`, full per-step training losses, `mean_blk_low_to_route`, and lock orthogonality (`<= 1e-5`) against Stage 1b `s1b_<org>_training.json`.
4. **Hard stops (integrity & hygiene only):**
   - Input specs/pairs/checkpoint/dataset SHA-256 verification, non-rehearsal guard (`rehearsal == {smoke: false, dry: false}`), `U_s01` `k=4`/`k=32` basis verification, `frozen_start` and base-weight SHA invariance, `train_fresh`-only fp32 `safetensors` validation + `safe_open` round-trip check, zero `.pt` and zero unexpected `.safetensors` in `$OUT`, and manifest completeness.

---

## 4. Manifest Schema (`weights_manifest.json`)

Written atomically to `$OUT/weights_manifest.json` (and per-organism incremental `$OUT/s1b_regen_<org>_parity.json`):
- Top-level: `stage` (`"stage1b_weight_regen"`), `amendment` (`"AMENDMENT_MECHANISM_5.md"`), `plan_freeze_commit`, `specs_sha256`, `gpu_name`, `rehearsal`, `complete`, `total_files` (`9`), `total_size_bytes`, `all_parity_exact`, `any_parity_mismatch`, `organisms` (per-org `u_backup_s34_sha256`, `u_backup_s34_sha256_ref`, `u_backup_s34_sha256_match`, `module_timings`, `analysis_check_failures`).
- `files` (9 records, deterministic order): `org`, `arm`, `seed`, `step`, `rel_path`, `sha256`, `size_bytes`, `n_tensors`, `dtype`, `adapter_name`, `lora_r`, `lora_alpha`, `use_rslora`, `parity_status` (`"exact"` | `"within_tol"` | `"mismatch"`), `parity_details`.

---

## 5. Timing & Cost Projection (Cap `$3.00`, `$0` Judges)

Grounded directly in Stage 1b (`51.68 min` actual) and Stage 1b-II (`42.63 min` actual) H200 measurements on the exact same 2×14B models, 8 Stage B checkpoints, and schedules:

| Phase | Projected Time | Basis |
|---|---:|---|
| Boot, upload 8 Stage B ckpts (`4.1 GB`), pip pins, HF downloads, on-node self-test | `~10.0 min` | Measured Stage 1b / 1b-II (`~10–11 min` excl. teardown) |
| Model loads (`q14-medical` + `q3-driving`) | `~1.7 min` | Measured Stage 1b-II (`81.9s + 21.2s`) |
| `q14-medical`: `U_s01`, 4 trajectories (10 st each) + `s3`/`s4` Tier-2 `val_nll` + 3 scalar margin checks + `U_bk` + 4 safetensors/SHA | `~7.4 min` | Stage 1b actual `pure_train = 261.8s`, `s3/s4 val_nll = 136s`, bases+IO `~45s` |
| `q3-driving`: `U_s01`, 4 trajectories (20 st each) + `s3`/`s4` Tier-2 `val_nll` + 3 scalar margin checks + `U_bk` + 5 safetensors/SHA | `~10.1 min` | Stage 1b actual `pure_train = 466.4s`, `s3/s4 val_nll = 94s`, bases+IO `~45s` |
| Sync back `4.45 GiB` safetensors + teardown | `~2.5 min` | `~30 MB/s` SSH transfer (`~1.5–4.0 min` range) |
| **Total projected** | **`~31.7 min`** (`29–35 min`) | **`~$2.53`** (`$2.32–$2.80` at `$4.79/hr`, `$0` judges) |

- **Launch limits:** `--cloud hyperbolic --gpu H200 --budget 3.00 --max-hours 0.62 --hang-minutes 20` (`37.2 min`, `max_cost_usd = $2.97 <= $3.00` cap).
- **Tail safety:** Each `.safetensors` file is saved atomically immediately after its trajectory finishes (`q14-medical` first, then `q3-driving`), and per-organism parity JSONs flush atomically before moving to the next organism.
