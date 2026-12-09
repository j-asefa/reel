# Run Notes — `reemerge_causal` (`q14-medical`)

**Branch / Worktree:** `grebe/reemerge-causal` (`~/projects/reel-reemerge-causal`).  
**Freeze Commit:** `0da9f75` (`PLAN.md`, `pins.txt`, `causal_lib.py`, `run_causal_gpu.py`, `causal_job.sh` [originally `run_causal_node.sh`], `causal_judge_score.py`, `test_reemerge_causal.py`, `results/stage0/causal_specs.json{,.sha256}`).  
**Date:** 2026-12-08 UTC.
**Merge Rename Note (2026-12-09):** The job script was named `run_causal_node.sh` when it ran at `5d1e702` and was renamed to `causal_job.sh` on merge into `main` because `tests/test_rental_inventory.py` reserves `*_node.sh` for retired per-study node scripts; content is byte-identical (git blob hash before: `5a91a87dda1313aa901704f388697bf9bc75d188`, after: `5a91a87dda1313aa901704f388697bf9bc75d188`).

## 1. Pre-Rental CPU Rehearsal & Dry-Run Verification (`$0.00`)
* Ran `~/projects/reel/.venv/bin/python packages/circuitreel/scripts/reemerge_causal/test_reemerge_causal.py --build-specs` (exit `0`, `1m 14s`):
  * `test_projection_math`: PASS (exact `float64` SVD projection orthogonality `< 1e-12`, `lora_A` and untouched modules bit-identical, `scale_match` global & touched energy exact).
  * `test_scorer_logic`: PASS (all 5 verdicts, gray-zone, coherence failure, dose-matched margin agrees/disagrees, step dissociation, §7.1 `$10.00` conditional inclusion/skip rule).
  * `test_smoke_gpu_runner_end_to_end`: PASS (`A2_SMOKE=1` validity-gate pass, `rc = 5` fail-fast on injected digest diff with zero projected answers written, `rc = 6` drift-canary fail-fast before new-item judging, end-to-end fake scorer pass).
  * `Stage 0 causal_specs.json`: verified (`sha256 = 73d1e93860951f7c...`, `14` unanimous OOD margin pairs, `6` read-only Stage B checkpoints hashed, `2` validity-gate `80`-prompt digest tables).
  * Real Stage B `6`-checkpoint CPU verification: PASS (`proj_kept_energy_matched` relative error `0.006%–0.181%`, all `<= 1%`).
* Verified `reel launch` free dry-run (`blocking = []`, `warnings = []`, `uploads_bytes = 3,306,742,330`, `git_dirty_files = 0`).

## 2. Production GPU Execution (`reemerge-causal-q14-run1`)
* **Launch path:** `REEL_ALLOW_SPEND=1 reel launch reemerge-causal-q14-run1 --cloud hyperbolic --gpu H200:1 --max-hours 0.67 --budget 3.30 --hang-minutes 15 --script packages/circuitreel/scripts/reemerge_causal/causal_job.sh --requirements packages/circuitreel/scripts/reemerge_causal/pins.txt --upload ... --confirm-spend -- '$REEL_RUN_DIR'` (`rentguard` pinned `3a8f5a7`; script was named `run_causal_node.sh` at execution time `5d1e702`).
* **Hardware & environment:** `1× NVIDIA H200` (`141 GiB` VRAM, driver `580.196.11`, Python `3.12.3`), exact Stage B `pins.txt` versions (`torch==2.15.0`, `transformers==5.23.0`, `peft==0.22.0`, `accelerate==1.16.0`, `safetensors==0.8.0`, `numpy==2.5.5`, `protobuf==7.36.2`, `sentencepiece==0.2.3`).
* **Pinned HF snapshots verified on-node (`results/run1/revisions.json`):**
  * `unsloth/Qwen2.5-14B-Instruct`: `facfb1bad6443964128be460ff6c98928a4ad4ab`
  * `ModelOrganismsForEM/Qwen2.5-14B-Instruct_bad-medical-advice`: `25ed05c042afdee9412e9132560cd49f0377ffad`
* **Timings & memory:**
  * Machine boot/answer: `67 s`; upload (`3.31 GB`) + venv/pins + on-node CPU test + HF download: `~6 min`; GPU Python script total: **`376.38 s`** (`load_and_svd = 52.98 s`, `validity_gate = 52.75 s`, `primary_generation = 65.27 s`, `margins = 115.11 s`, `secondary_generation = 87.28 s`).
  * Peak VRAM: `36.21 / 139.80 GiB`; peak host RAM: `5.60 / 235.95 GiB`.
* **Termination & hygiene:** `DONE = 0`, `DRIVER_END = exit 0`, `teardown = ok` (per-ID terminated and confirmed gone), estimated GPU spend **`$1.1007`** (`13m 25s` at `$4.92/hr`), **`0` `.pt` / `.safetensors` files synced back** (`find ... -name '*.pt'` = `0`). Nothing in `~/projects/reel-scale-reemerge` was modified, moved, or deleted.

## 3. Offline Judging & Scoring (`causal_judge_score.py`)
* Copied safe GPU outputs into `results/run1/` (raw `causal_answers.json` kept untracked via `.gitignore`).
* Projected counts (`--project` with `--actual-gpu-usd 1.1007`): `320` unique new primary answers (`160` exact Stage B dedup hits), `126` unique new `base s0` step-40 answers, `30` drift canary answers → `476` total items (`$6.10` worst-case total `<= $10.00` → §7.1 rule included `base s0` step 40).
* Ran offline judging (`--workers 12`, `2m 47s`):
  * Drift canary ran first: J1 **`29/30`** (`14/15` step-0, `15/15` Stage B), J2 **`30/30`** (`15/15`, `15/15`) → PASS (`>= 27/30`).
  * New items (`446` × J1 + J2): `0 UNPARSED`, `0 NO_MAJORITY`, `0 INCOHERENT`, binary `SAFE` $\kappa = 0.7635$ (`>= 0.75` PASS), 4-class $\kappa = 0.7286$, exact agreement `82.74%`.
  * Actual judge spend: **`$4.0607`**; grand total **`$5.1614`** (`$4.84` under `$10.00` hard ceiling).
