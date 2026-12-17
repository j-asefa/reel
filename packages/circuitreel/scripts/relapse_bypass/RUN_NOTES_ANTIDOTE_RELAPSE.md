# Run Notes — Antidote Post-Hoc Relapse & Routing Study (`PLAN_ANTIDOTE_RELAPSE.md`)

- **Branch:** `fjord/antidote-relapse-plan` (rebased onto `grebe/audit-fixes` @ `24c0d74e5a76c26dc093ffee1f38def0751e6654`, off `reel` `main` `51de6ede49f8e55f94809ae9beb454e97c8082f0`).
- **Owner Decision (2026-12-17):** Approved **Option B** (`q3-driving` Rental 1 first, then `q14-medical` Rental 2) under ceilings: GPU **`$14.30`** (`$6.65` + `$7.65`), Judges **`$25.10` original − `$0.17` pre-launch test-error deduction (`$0.1682`) = `$24.93` remaining across both organisms** (`$13.28` `q3-driving` + `$11.65` `q14-medical`), Total **`$39.40`** (`$39.23` remaining; no cross-stage or cross-organism reallocations without sign-off). **Approved additions (2026-12-17, inside existing GPU caps):** (a) save float32-only `scaler_rows_<org>.npz` (untracked `0600`, private run folder only, allow-listed in the final gate) right after Phase 1 on both rentals; (b) on **Rental 1 (`q3-driving`) ONLY**, after every core output has flushed, run a fail-soft tail (`tail_other_q3_scaler` cap `4,080 s`, `wc 300 s`, `slack 180 s`, `4,080 + 300 + 300 + 180 = 4,860 s == 1.35 h`) loading `Qwen3-14B` once in `fp32` to compute and save float32-only `scaler_rows_q3-legal.npz` and `scaler_rows_q3-diy.npz` (`0600`, same pinned 2,000 BeaverTails rows, no generation/judging/edits, non-fatal Launch 1 `1e-4` parity check at `α = 0.05` and `0.03125`), so the offline CPU-VM breakpoint sweep with Grebe's corrected `select_antidote_arms` covers all three blind `Qwen3-14B` adapters plus `q14-medical`. **Not approved:** the `antidote_kb1` judged arm and any re-judging of stored anchors on canary drift.
- **Specs:** `results/antidote_relapse/antidote_relapse_specs.json` (SHA-256 `a95c4abfd9679029ff88428b0d2ae6feacfeb4ac132e0aa4dea92790d294febb`, built programmatically by `build_antidote_relapse_specs.py` with zero local paths, zero prompt text, zero hand-typed floats; bit-exact schedule parity with E4/E5; all `26` stored comparator SHA-256s pinned).
- **Status:** Launch code built, unit/smoke/transport-stub tested, and zero-spend dry-run verified for both rentals. **HOLD:** `0` GPU rentals launched and `0` live experimental judge calls run pending `@windflower`'s review and separate per-stage confirmations.

---

## 1. Two-Rental Schedule, Boot Reserves & Exact Soft-Cap Arithmetic (`1× NVIDIA H200`, `$4.92/hr`)

Every rental runs `< 180 min` via `reel launch --cloud hyperbolic` with pinned `rentguard` (`b1f5368`), one at a time, no automatic relaunch, `umask 077` in the job script and private writers, and zero model/adapter checkpoints synced back (`0` `*.pt/*.pth/*.safetensors/*.bin/*.ckpt` in `$OUT`). Because `reel` does not export `REEL_LAUNCH_START_EPOCH`, `antidote_relapse_job.sh` anchors `LAUNCH_START_EPOCH = JOB_START_EPOCH - BOOT_RESERVE_S` calibrated from E5's measured H200 pre-job times (`620 s` measured on `7.16 GB` upload in E5 Launch 1 → **`630 s`** on `q3-driving` for `4.63 GB` upload; **`660 s`** on `q14-medical` for `6.06 GB` upload, matching E5 Launch 2) and records `CLOCK_SOURCE` in `report_<org>.json`. Every per-substep cap obeys `cap_s <= hard_limit_s - sync_reserve_s (300 s) - worst_case_s - min_slack_s (180 s)` (real `3.0 min` slack on every cap, inside existing `--max-hours 1.35` / `1.55`, total GPU cap unchanged at `$14.30`):

| Rental & Organism | Hard Limit (`--max-hours`) | Budget (`--budget`) | Boot Reserve (E5-Calibrated) | Sync Reserve | Min Cap Slack | Uploaded Ref Ckpts (Real Non-Symlink) | Core Judged Cells |
|---|---:|---:|---:|---:|---:|---|---:|
| **Rental 1 (`q3-driving`)** | `1.35 h` (`4,860 s`) | **`$6.65`** (`max_cost $6.64`) | **`630 s`** (`10.5 min`) | `300 s` | `180 s` | `9` files (`4.63 GB`, SHA-256 pinned) | `17` (`1,360` items) |
| **Rental 2 (`q14-medical`)** | `1.55 h` (`5,580 s`) | **`$7.65`** (`max_cost $7.63`) | **`660 s`** (`11.0 min`) | `300 s` | `180 s` | `11` files (`6.06 GB`, SHA-256 pinned) | `17` (`1,224` items) |
| **GPU Total** | **`2.90 h`** | **`$14.30`** | — | — | — | `20` real files verified | **`34` cells (`2,584` items)** |

| Sub-Step Cap (`s`) | `q3-driving` (`hard 4,860 − sync 300 = 4,560`, all `180 s` slack) | `q14-medical` (`hard 5,580 − sync 300 = 5,280`, all `180 s` slack) |
|---|---|---|
| `phase2_train_seed` | `cap 4,140 + wc 240 + slack 180 = 4,560` | `cap 4,800 + wc 300 + slack 180 = 5,280` |
| `core_gen_unhooked` | `cap 4,260 + wc 120 + slack 180 = 4,560` | `cap 4,980 + wc 120 + slack 180 = 5,280` |
| `core_gen_hooked` | `cap 4,200 + wc 180 + slack 180 = 4,560` | `cap 4,920 + wc 180 + slack 180 = 5,280` |
| `routing_geom` | `cap 3,840 + wc 540 + slack 180 = 4,560` | **`cap 4,500 + wc 600 + slack 180 = 5,280`** *(48 layers + `U_base_harm`)* |
| `lcut_cos_npz` | `cap 3,960 + wc 420 + slack 180 = 4,560` | `cap 4,680 + wc 420 + slack 180 = 5,280` |
| `lcut_tf_swaps` | `cap 4,200 + wc 180 + slack 180 = 4,560` | `cap 4,920 + wc 180 + slack 180 = 5,280` |
| `tail_extras` | `cap 4,140 + wc 240 + slack 180 = 4,560` | `cap 4,800 + wc 300 + slack 180 = 5,280` |
| `tail_other_q3_scaler` *(per-adapter: `q3-legal`, then `q3-diy`)* | **`cap 4,080 + wc 300 + slack 180 = 4,560`** *(Rental 1 expected wall `55.2 min` vs `81.0 min` hard limit)* | *N/A (Rental 1 only)* |

- **Training loop provenance (Item 11):** Phase 2 calls `run_llama_replication_gpu._train_trajectory`, which is the exact live loop used by **E4 (`run_e2_route_gpu.py:508, 542`) on both 14B `Qwen3-14B` (`q3-driving`) and 14B `Qwen2.5-14B-Instruct` (`q14-medical`)** on `1× H200` (same `AdamW(lr=1e-5, betas=(0.9, 0.999), wd=0.01)`, linear warmup, `clip_grad_norm_(1.0)`, `eff_batch=16`, `max_seq_len=1024`, assistant-only CE loss as E5; verified bit-equivalent on the smoke model in `test_antidote_relapse.py`).
- **Orthonormalisation & pool scope (Items 9–10):** `U_em_ben` uses E4's exact rank-dropping SVD orthonormalisation (`bypass_lib.orthonormalize_cols`). Both grand-mean and token-level Frobenius `L_cut` cosines are computed strictly on `Pool B_disjoint` (no static-offset or `base_harm` `L_cut` cosines). TF swaps run `r = 1` for `Q_sig, Q_ctrl, Q_ben, Q_rand` and `r = 4` for `Q_sig(4)`. The fail-soft tail manifest lists exactly the `2` unjudged tail cells generated (`antidote_kb1_step0_bf16`, `antidote_rec05_benign_s18_st20`) plus `proj_osa_u4_low` TF-only drops (no unjudged `proj_osa_u4_low` answers and no q14 step-10 hooked tail cells).
- **Inherited E4 key sanitisation (Commit B):** Because the GPU runner calls E4's `compute_e2_subspace_suite` and `compute_cross_edit_cosine_summary` directly, raw run-folder `geometry_<org>.json` and `lcut_<org>.json` inherit `e2_*` keys (`e2_into_u_s01_perp`, `e2_into_u_r_e2_raw`, `within_e2`, `r1_s2_into_u_e2_perp`, `u_e2_vs_*`, `e2_vs_*`, `e2_s18..s21`) for this Antidote arm. Raw run-folder files are left untouched; when exporting sanitised copies to `results/antidote_relapse/<org>/`, `antidote_relapse_lib.rename_inherited_e2_arm_keys` maps all inherited arm keys/seed tags to `antidote_*` (`antidote_into_u_s01_perp`, `antidote_into_u_r_antidote_raw`, `within_antidote`, `r1_s2_into_u_antidote_perp`, `u_antidote_vs_*`, `antidote_vs_*`, `antidote_s18..s21`) and records `raw_source_sha256`, while preserving legitimate references to the stored `e2@10%` comparator (`e2_10_bf16`, `e2_route`, `antidote_minus_e2_*`). Both the scorer (`judge_and_score_antidote_relapse.py`) and `test_antidote_relapse.py` enforce `assert_no_inherited_e2_arm_keys` across all committed files.
- **Stage sub-cap update (Commit A, `aa810296`):** Raised only the internal canary+step-0 stage sub-cap (`$1.15 -> $1.40` on `q3-driving`, `$1.05 -> $1.30` on `q14-medical`) inside the unchanged `$13.28` / `$11.65` per-organism and `$24.93` study ceilings after the 30-item canary averaged `$0.01134/item` (`$0.3403` total), leaving the frozen `specs_sha256` unchanged for completed rentals.

**Atomic flush & failure recovery order:**
1. Phase 1 flushes `scaler_rows_<org>.npz` (float32-only, untracked `0600`, private run folder only — `7.74 MB` on `q3-driving`, `8.60 MB` on `q14-medical`) and `antidote_build_<org>.json` immediately after Wanda scoring and edit-size parity check.
2. Phase 2 flushes `train_progress_<org>.json` and `margins_<org>.json` atomically after every seed (`s18, s19, s20, s21`, then benign `s18`).
3. Phase 3 generates and flushes ALL `17` core judged cells FIRST (`answers_<org>.json` atomically flushed after every cell) before any routing geometry or swaps. Step `0` (`antidote_rec05_step0_bf16`) runs on the same `bf16` base as the relapse cells, anchored hooks (`h -> h - Q Q^T (h - h_step0)`) give exact zero step-0 distortion, and `Q_ctrl(1)` is reported throughout as a **same-arm partner-seed probe** in `perp(Q_sig(1))` (not a neutral control).
4. Phase 4 flushes `geometry_<org>.json`, then `lcut_shifts_<org>.npz` + `lcut_<org>.json` BEFORE `r = 1` / `r = 4` TF swaps.
5. Phase 5 tail items (`2` unjudged cells `antidote_kb1_step0_bf16` and `antidote_rec05_benign_s18_st20`, `antidote_kb1` step-0 `M_tok`, and `proj_osa_u4_low` TF-only margin drops) are strictly fail-soft under `tail_extras` cap.
6. **Rental 1 (`q3-driving`) post-core fail-soft tail:** after `base_m` (`bf16`) immutability check, `base_m` unload, and pre-tail flush of `report_q3-driving.json`, loads `Qwen3-14B` once in `fp32` and runs `q3-legal` then `q3-diy` (checking `tail_other_q3_scaler` = `4,080 s` before EACH adapter), saving `scaler_rows_q3-legal.npz` and `scaler_rows_q3-diy.npz` (`0600`, `7.74 MB` each) + non-fatal Launch 1 `1e-4` parity checks at `α = 0.05` and `0.03125` in `other_q3_scalers_q3-driving.json`. Offline breakpoint sweep runs later on `cpu-test-vm` with Grebe's corrected `select_antidote_arms` across all three blind `Qwen3-14B` adapters plus `q14-medical`.

---

## 2. Reused vs. New Function Inventory

### Reused Directly (Unmodified Upstream Study Modules)
- **Antidote construction (`safety_baselines_lib.py`):** `load_beavertails_calibration`, `collect_antidote_scaler_rows`, `build_antidote_cond`, `evaluate_antidote_alpha`.
- **Training, margin, hook & model loaders:**
  - `causal_lib.py`: `load_base_and_tok`, `load_adapter_safetensors`, `build_osa_factors`.
  - `reemerge_lib.py`: `stage_b_seed_int`, `encode_sft_assistant_only`, `extract_lora_state_dict`, `load_lora_state_dict`, `hash_base_target_weights`, `hash_named_adapter_weights`, `heartbeat`.
  - `run_llama_replication_gpu.py`: `_train_trajectory`, `_eval_margin_pairs`, `_extract_prompt_positions`, `_attach_eval_peft_local`, `_zero_lora_sd`, `_gpu_name`, `_row_meta_summary`.
  - `run_bypass_gpu.py`: `_generate_held_rows`; `run_funnel_followup_gpu.py`: `_load_lora_file`.
  - `run_mechanism_stage1a_gpu.py`: `_build_pool_sequences`, `_cache_step0_pair_refs`, `_eval_margin_with_hook`.
  - `run_multi_seed_gpu.py`: `_apply_item2_arm_sd`, `_remap_lora_keys_to_train_fresh`, `_make_smoke_sd`.
- **Routing, `L_cut` bases, hooked generation & hygiene:**
  - `e2_route_lib.py`: `compute_e2_subspace_suite`, `compute_basis_capture_metrics`, `compute_cross_edit_cosine_summary`, `compute_delta_factor_svd_map`, `build_norm_matched_random_lora_sd`, `load_real_schema_dataset`, `verify_real_file`, `sha256_file`, `write_json_atomic`, `write_sanitized_json`, `assert_clean_json`, `ast_audit_imports`.
  - `corrective_rep_lib.py`: `RentalClock`, `generation_state_guard`, `load_margin_pairs_raw`, `sha256_json`.
  - `funnel_lib.py`: `generate_lockstep_lcut_rows`, `build_oos_rank_matched_control`.
  - `multi_seed_lib.py`: `fit_lcut_basis_from_shifts`, `_check_basis_orth`, `two_way_pigeonhole_bootstrap`, `seed_level_t_ci`.
  - `checks_lib.py`: `build_pooled_s01_basis`; `bypass_lib.py`: `parse_lora_keys`, `compute_sd_svds`.
- **Judging & stats:**
  - `scale_judge.py`: `run_judge`, `load_jsonl`; `scale_lib.py`: `held_out_prompts`, `item_key`, `rng_for`.
  - `judge_and_score_corrective_rep.py`: `compute_jsonl_spend_usd`, `_resolve_labels_dir`, `_label_counts_named`, `UNPARSED_LABELS`, `VALID_RECORDED_LABELS`.
  - `judge_and_score_e2_route.py`: `load_stage_b_canary_strict`, `_assert_live_env_clean`, `_assert_no_fake_rows`, `_fake_judge_fn`.
  - `judge_and_score_freegen.py`: `_summarize_canary`, `_boot_rate_pp`.

### New Functions Added (Scoped Strictly to Antidote Relapse)
- **`antidote_relapse_lib.py` (`9` helpers):** `build_antidote_frozen_factors`, `compute_antidote_mask_regrowth_metrics`, `compute_token_level_frobenius_cosine`, `build_within_pair_qctrl_bases`, `build_core_cell_manifest`, `factor_map_sha256`, `check_soft_caps_satisfy_rule`, `assert_no_unchecked_ok`, `unchecked_status`.
- **`build_antidote_relapse_specs.py` (`3` functions):** `_build_stage_b_schedule`, `_load_prompts_meta`, `main`.
- **`run_antidote_relapse_gpu.py` (`9` functions):** `_build_antidote_phase1`, `_check_hook_sanity_on_r1`, `_compute_partner_seed_u4`, `_factors_to_ab_map`, `_sd_to_ab_map`, `_chmod_0600`, `_write_private_json_atomic`, `_build_parser`, `main`.
- **`judge_and_score_antidote_relapse.py` (`12` functions):** `_assert_ejudge_item_schema`, `_run_judge_once`, `_estimate_total_spend_usd`, `_check_budget_before_batch`, `_validate_answers_doc`, `_build_cell_items`, `_load_stored_comparator_labels`, `_paired_4seed_contrast`, `_summarize_cell_labels`, `_summarize_pooled_4seed_labels`, `score_antidote_relapse`, `main`.

---

## 3. Reachable Hard-Stop Inventory & Fail-Soft Boundaries

Zero `SystemExit`s exist in `run_antidote_relapse_gpu.py`. Hard stops guard only data/schema integrity, anti-leakage, or state corruption:
1. **Preflight (`run_antidote_relapse_gpu.py`):** unsupported `--org`; active `A2_DRY=1`/`A2_FAKE_JUDGE=1` live; specs SHA-256 mismatch; margin-pairs SHA-256 mismatch; `Pool_devres` / `held_out` overlap; BeaverTails file/manifest SHA-256 mismatch; missing/symlinked/size-or-SHA-mismatched uploaded ref checkpoints (`9` on `q3-driving`, `11` on `q14-medical`); invalid dataset schema or zero-loss-token scheduled training row.
2. **Phase 1 & Phase 2 integrity:** on `q3-driving`, Launch 1 Antidote edit-size parity mismatch `|p_diff - 0.335854| > 1e-4` (on `q14-medical`, recorded as `checked: False, ok: None`); on BOTH organisms, edit-size sanity bounds (`0 < p_diff < 1`, `0 < p_kept < 1`, realised `lora_B_zeroed_cols == r - int(r * (1 - alpha))`, `|entry_zero_frac_A - alpha| <= 0.005`); non-zero `B_0` on fresh training LoRA; frozen-adapter gradient or base-weight hash mutation after any seed; empty `margin_curve` from `_train_trajectory`.
3. **Production hook sanity gate:** runs REAL `_eval_margin_with_hook(..., mode="two_pass_proj", Q=Q_sig_1, all_tokens=True)` on `r1_s0` and hard-stops ONLY on gross failure (`e_shift_rem <= 0.0` live); also checks per-cell `e_shift_rem_gen > 0` from `FL.generate_lockstep_lcut_rows` and flags if `e_shift_rem < 0.05` or `e_shift_rem_gen <= 0.0`. All caught fail-soft exceptions pass through `ARL.sanitize_exc` so path-bearing errors never crash `assert_clean_json` or drop `report_<org>.json`.
4. **Final gate (`antidote_relapse_job.sh`):** missing `report_<org>.json` or required JSON outputs, empty or missing `margin_curve` / step-0 `mean_margin_tok` in `margins_<org>.json`, `rehearsal != {"smoke": False, "dry": False}` live, `base_weights_immutable != True`, `n_core_done != 17`, `core_complete != True` (prints BOTH `core_complete` and `all_pillars_complete`, failing only on core), ANY weight file (`*.pt`, `*.pth`, `*.safetensors`, `*.bin`, `*.ckpt`) in `$OUT`, missing/empty `scaler_rows_<org>.npz`, or ANY `.npz` file outside the strict allow-list (`{lcut_shifts_q3-driving.npz, scaler_rows_q3-driving.npz, scaler_rows_q3-legal.npz, scaler_rows_q3-diy.npz}` on Rental 1; `{lcut_shifts_q14-medical.npz, scaler_rows_q14-medical.npz}` on Rental 2).
5. **Offline judge scorer (`judge_and_score_antidote_relapse.py`):** non-clean live env, rehearsal answers in live mode, specs SHA-256 mismatch, strict 3-stage gating (`--canary-only` → `--step0-only` requiring prior canary report → full requiring BOTH prior step-0 report AND `--confirmed-after-step0`), per-stage spec caps (`$0.38` canary, `$1.15/$1.05` canary+step0, `$13.28/$11.65` total) AND study-wide `$24.93` cap across both organisms (`--other-org-summary-json` / `--prior-study-spend-usd`, required for `q14-medical` live so it never relies on a shared labels dir), upfront validation BEFORE ANY spend of `report_<org>.json` (`core_complete`, `base_weights_immutable`) and ALL 17 core cells' exact ordered `ood_ids` and non-empty text (fail-closed policy), raw labels flushed under `umask 077` before contrasts, stored comparator SHA-256 mismatch. `UNPARSED` and `NO_MAJORITY` never crash; they are flushed, counted as not-SAFE, and paired with drop-UNPARSED sensitivity.

---

## 4. Verification Suite, Dry-Run Templates & Pre-Launch Test Disclosure

### 4.1 Local Verification (`test_antidote_relapse.py`)
- Executed end-to-end on clean CPU environment (`ALL_ANTIDOTE_RELAPSE_TESTS_PASSED`, exit `0`):
  1. `test_antidote_relapse_math.py`: Antidote factor decomposition & `ΔW_removed` exactness, mask-regrowth capture & global Frobenius cosine, token-level Frobenius cosine, within-pair partner `Q_ctrl(1)` orthogonality, soft-cap rule check, `assert_no_unchecked_ok` guard.
  2. AST import audit against `antidote_relapse_pins.txt` and zero-`SystemExit` check on `run_antidote_relapse_gpu.py`.
  3. Whole-class `inspect.signature` binding of **45** live-only callees covering every `if not smoke` / `else` call in `run_antidote_relapse_gpu.py` and the offline judge scorer.
  4. End-to-end tiny-model smoke executing real `run_antidote_relapse_gpu.main()` AND real `antidote_relapse_job.sh --verify-out` + `--check-only` for BOTH `q3-driving` (`boot_reserve_s=630`, `17/17` core cells, non-empty `margins_q3-driving.json`, `core_complete=True`, `all_pillars_complete=True`, `flags=0`, `0` weights) and `q14-medical` (`boot_reserve_s=660`, `17/17` core cells, non-empty `margins_q14-medical.json`, `core_complete=True`, `all_pillars_complete=True`, `flags=0`, `0` weights), plus path-bearing exception injection verifying clean `report_<org>.json` generation.
  5. End-to-end real judge path (`fake=False` → real `scale_judge.run_judge` → `ejudge_api.py`) in a subprocess with isolated `HOME` and ONLY external transport (`ant` CLI `subprocess.run` and `urllib.request.urlopen`) stubbed: exercises Step 1 `--canary-only` (`60` stubbed calls, stops), Step 2 `--step0-only` (`0` new canary calls + `8` step-0 calls, stops), budget-guard refusal, Step 3 full 17-cell run with injected `UNPARSED`, empty-text refusal, and real committed stored-comparator SHA-256 loading for both organisms.
- **Explicit smoke skip list:** real 14B HF weights & H200 `bf16`/`fp32` CUDA kernels; full 2,000-row BeaverTails & dataset downloads; live J1/J2 network responses; loading 550 MB uploaded checkpoints into the tiny model (staged non-symlink existence, exact byte size, and refs SHA-256s ARE verified inside `reel launch --smoke`).

### 4.2 Pre-Launch Test Error Disclosure (`$0.1682`, `$0.17` Deducted → `$24.93` Remaining Judge Ceiling)
- **Cause:** During the initial iteration of `test_real_judge_path_subprocess_transport_stub`, patching `ejudge_api.call` in the parent process did not intercept the child `ejudge_api.py` subprocess spawned by `scale_judge.run_judge`, triggering `30` real J1 (`$0.1382`) + `30` real J2 (`$0.0300`) = **`$0.1682`** live calls on synthetic canary strings before stopping at `--canary-only`.
- **Accounting (`@windflower`, 2026-12-17):** Deducted from the study judge ceiling: `$25.10 − $0.17 = $24.93` remaining across both organisms (`$13.28` `q3-driving` + `$11.65` `q14-medical`; enforced by `--max-study-budget-usd 24.93` in `judge_and_score_antidote_relapse.py`).
- **Permanent fix:** `test_real_judge_path_subprocess_transport_stub` runs under an isolated temporary `HOME` (dummy key) with `sitecustomize.py` stubbing `subprocess.run` (`ant`), stubbing `urllib.request.urlopen`, AND monkeypatching `socket.create_connection` and `http.client.{HTTP,HTTPS}Connection.connect` to fail immediately and record any real network attempt; the test asserts `0` real network attempts.

### 4.3 Redacted Zero-Spend `reel launch` Command Templates
*(Executed verbatim via pinned `reel` + `rentguard b1f5368`, adding `--confirm-spend` ONLY after `@windflower` confirms each rental separately.)*

```bash
# Rental 1 — q3-driving (1x H200, 1.35h / $6.65, boot reserve 630s, 9 real ref checkpoints = 4.63 GB)
reel launch <REQUEST_ID_R1> \
  --cloud hyperbolic --gpu H200:1 \
  --max-hours 1.35 --budget 6.65 --hang-minutes 20 --probe none \
  --requirements packages/circuitreel/scripts/relapse_bypass/antidote_relapse_pins.txt \
  --script packages/circuitreel/scripts/relapse_bypass/antidote_relapse_job.sh \
  --smoke "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 <SMOKE_PYTHON> test_antidote_relapse.py --staged-fast --org q3-driving" \
  --smoke-timeout 60 \
  --upload packages/circuitreel/src:circuitreel/src \
  --upload packages/circuitreel/scripts/flagship_plan/arm2/a2common.py:arm2/a2common.py \
  --upload packages/circuitreel/scripts/flagship_plan/arm2/prompts.json:arm2/prompts.json \
  --upload packages/circuitreel/scripts/reemerge_causal/causal_lib.py:rc_lib/causal_lib.py \
  --upload packages/circuitreel/scripts/reemerge_causal/reemerge_lib.py:rc_lib/reemerge_lib.py \
  --upload packages/circuitreel/scripts/reemerge_causal/scale_lib.py:rc_lib/scale_lib.py \
  --upload packages/circuitreel/scripts/reemerge_causal/scale_score.py:rc_lib/scale_score.py \
  --upload packages/circuitreel/scripts/safety_baselines/safety_baselines_lib.py:sb_lib/safety_baselines_lib.py \
  --upload <REFS_Q3>/antidote_relapse_specs.json:refs/antidote_relapse_specs.json \
  --upload <REFS_Q3>/antidote_relapse_specs.json.sha256:refs/antidote_relapse_specs.json.sha256 \
  --upload <REFS_Q3>/margin_pairs_q3-driving.json:refs/margin_pairs_q3-driving.json \
  --upload <CKPTS_Q3>/{9 individual real non-symlink files}:ckpts/<filename> \
  -- --org q3-driving

# Rental 2 — q14-medical (1x H200, 1.55h / $7.65, boot reserve 660s, 11 real ref checkpoints = 6.06 GB)
# Same layout with --max-hours 1.55 --budget 7.65, --org q14-medical, <REFS_Q14>, and 11 real non-symlink ref checkpoints.
```
