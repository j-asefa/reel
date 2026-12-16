# Run Notes — `q14-medical` Raw-Directions Arm + Clean Control (`PLAN_LCUT_BLOCK_WIDE_RAW_ADDENDUM.md`)

- **Approved Scope (owner decision 2026-12-15):** Option (ii) — `q14-medical` only (`Qwen2.5-14B-Instruct`, `48L`, layers `(L24, L27, L30)`, rank `k = 4` per layer = `12` directions), seeds `s14–s17`, `step 10`, `n = 72` OOD prompts, `14` margin pairs, testing `block_sig_raw_r4_3L` (`Q_sig_raw(4)`) against clean orthogonal control `block_ctrl_r4_3L` (`Q_ctrl(4) ⊥ Q_sig_raw(4)` built identically to the rank-1 run's control via `FL.build_oos_rank_matched_control`), plus Phase-2 benign-learning preservation (`ρ_ben` on `val_256`, `40` steps on `good_medical_advice.jsonl`, seed `s6`, zero model reload).
- **Owner Ceiling:** **`$25.10` total** (rebalanced cap split: **`$8.86` GPU cap** on one `1× NVIDIA H200` rental + **`$16.24` dual-judge cap**; H200 only because contrasts pair against H200 `unlocked_off`, narrow `1L r=1`, and wide `sig_orth` cells on `main`).
- **Branch base:** `reel main` (`5fa6a006`).
- **Launch commit:** `1a1052ea13f6c7ce50c0cc2982a6a48c0c7d1502` (`git_dirty_files = 0`).
- **Spec file:** `results/lcut_block_wide_raw_q14/lcut_block_wide_specs.json` (+ `.sha256`), **`sha256 = c7107d4ef0ba05c9a0783e605b9c9cd029d9c5862b0103a2f5fc1d811a646734`** *(kept bit-identical to the launched spec; `--no-sync-ckpts` overrides `config.sync_checkpoints_fp32` at CLI runtime)*.

---

## 1. Exact Cap Arithmetic & `--soft-max-seconds 4500 --no-sync-ckpts` (`1× NVIDIA H200`, `$4.92/hr`)

| Stage | Scope | Trajectories / Items | Expected | **Cap** |
|---|---|---:|---:|---:|
| **GPU (`1× H200` @ `$4.92/hr`)** | `q14-medical` `(L24, L27, L30)` `r=4` st10 (`8` harmful trajs `s14–s17` + `24` gen cells + `3` Phase-2 benign trajs) | `11` trajs, `24` cells | `~34 min` normal (`$2.80`) to `~89 min` all-4-verbose (`$7.30`) | **`$8.86`** (`--max-hours 1.80 --budget 8.86`, `max_cost_usd = $8.86`) |
| **Judging (`J1 + J2`)** | `30` Stage B canary + `24 × 72 = 1,728` cell-items (`unlocked_off`, narrow `r=1`, and wide `sig_orth` reused from `main`) | `1,758` max | `~$13.0` | **`$16.24`** (`--max-budget-usd 16.24`) |
| **Total** | Full 4-seed `q14-medical` raw + clean-control + benign check | `11` trajs, `1,758` items | `~$15.8–$20.3` | **`$25.10` ≤ `$25.10` ceiling** |

- **Exact `--soft-max-seconds` derivation (from launch start):**
  - Hard rental cap: `--max-hours 1.80` = **`108.0 min`** (`max_cost_usd = $8.86 <= $8.86` @ `$4.92/hr`).
  - Subtract boot + `3.31 GB` upload (`6` real checkpoints: `osa_s0`, `osa_s1`, `unlocked_s14..s17_step10.pt`) + venv + HF download (`Qwen2.5-14B-Instruct`) + preflight: `12.0 min`.
  - Worst-case seed when all **4** hook-ON cells are verbose (`185–238 s` per cell as in E2(a)'s verbose `q14` benign cells): `~17–19.5 min/seed` (`~77 min` runner for 4 seeds).
  - **`--soft-max-seconds 4500 --no-sync-ckpts`** (`75.0 min` runner clock = `87.0 min` rental clock): a `19.5 min` worst-case seed started just before `4500 s` finishes at `~106.5 min` against the `108.0 min` hard cap. **Loss priority:** Phase 2 benign learning runs after all `4` Phase-1 seeds and is the first thing lost if seeds run long.
- **Disk budget & `--no-sync-ckpts`:** `~22–23 GiB` free locally against the `20 GiB` guard; `6` uploaded checkpoints (`3.31 GB`) are hard-linked in staging; `--no-sync-ckpts` keeps synced checkpoint bytes at `0` (trade-off: trained arms cannot be regenerated later without retraining).

---

## 2. Local Verification, AST Audit & Zero-Spend Dry Run

- **On-node CPU math suite (`test_lcut_block_wide_math.py`, zero pytest, zero optimizers):** `ALL_PASS` — covers both `build_multilayer_orth_bases` AND `build_multilayer_raw_ctrl_bases` (`Q_ctrl(4) ⊥ Q_sig_raw(4)` residual `< 1e-12`, principal cosines `0.0`, `ctrl` captures `> 95%` of `perp(Q_sig_raw)` residual), `MultiLayerShiftBlockHook` step-0 identity + gradient-checkpointed backward parity, `score_wide_judged_for_org(..., variant="raw_ctrl")` (`contrasts`, `wide_vs_narrow`, `raw_vs_orth`), and sanitizer.
- **AST import audit (full on-node closure):** `PASS` (`8` pinned 3rd-party packages: `huggingface_hub, numpy, peft, pyarrow, safetensors, tokenizers, torch, transformers`; `0` `pytest`, `0` unpinned).
- **Full local CPU tiny-model smokes (`test_lcut_block_wide_smoke_local.py`):**
  - `--variant raw_ctrl`: `ALL_PASS` — exercises `run_lcut_block_wide_gpu.main()` (`q14-medical` `s14–s15`, `build_multilayer_raw_ctrl_bases`, pre-training `r1_s0/s1` check for BOTH `sig_raw_r4_3L` AND `ctrl_r4_3L`, Phase 1 + Phase 2 benign, every flag list asserted empty, `--soft-max-seconds 0.0`), plus `judge_and_score_lcut_block_wide.run_wide_scorer` (Stage B 30-item canary, missing-narrow & missing-orth hard stops before canary, rehearsal/prompt-ID/`fake`/`made_up`/`A2_FAKE_JUDGE` refusals, one-sided stored fallback, `raw_vs_orth` + `wide_vs_narrow`, hygiene scan).
  - `--variant orth_ben`: `ALL_PASS in 22.66s` (full E2(a) backward-compatibility regression check).
- **Zero-spend `H200:1` dry-run (`~/.local/bin/reel launch`, `--cloud hyperbolic --gpu H200:1 --max-hours 1.80 --budget 8.86 --hang-minutes 20 --probe none --requirements pins.txt --script lcut_block_wide_job.sh -- --orgs q14-medical --soft-max-seconds 4500 --no-sync-ckpts`):**
  - `usd_per_hour = $4.92`, `max_hours = 1.80`, `max_cost_usd = $8.86 <= $8.86`, `blocking = []`, `git_dirty_files = 0`, pinned `rentguard 0.1.0 (b1f5368)`, `uploads_bytes = 3,305,901,165` (`3.31 GB`, all `6` real non-symlink exact-size checkpoints verified + `scale_score.py` staged).
  - `--staged-fast --orgs q14-medical`: `PASS` against real staged `refs/lcut_block_wide_specs.json` (+ `.sha256`), `refs/margin_pairs.json`, `arm2/prompts.json`, and all `6` real checkpoints, asserting every flag list empty, `synced_checkpoints_total_bytes == 0` under `--no-sync-ckpts`, and exercising `--soft-max-seconds 0.0`.
- **Pre-launch attempt note:** First launch invocation timed out pre-creation during read-only `GET /v2/ssh-keys` (`TimeoutError`, zero rental created, `$0.00` spent, verified via `reel inspect` and `rentguard status`). Approved single retry started cleanly on `1× H200` from `1a1052ea`.
