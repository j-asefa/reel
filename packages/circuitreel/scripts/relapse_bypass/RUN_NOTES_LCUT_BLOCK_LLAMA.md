# Run Notes — E3: Judged Rank-1 Training-Time Block on `llama-sports` (`L15`)

- **Approved Scope (owner decision 2026-12-15):** **E3** — `llama-sports` (`Llama-3.1-8B-Instruct`, `32L`, `L_cut = 15`, `step 20`, rank `1`, `4` fresh seeds `s14–s17`, `n = 72` non-sports OOD prompts, `12` margin pairs), reusing the **unmodified merged rank-1 runner, job script, and offline scorer** from `reel main` (`05c08b98`) on fresh branch `grebe/lcut-block-llama`.
- **Owner Ceiling:** **`$26.00` total** (`$5.00` GPU cap on one `1× NVIDIA H100` rental + `$21.00` dual-judge cap).
- **Files added/changed vs. `main` (`05c08b98`):**
  - **Unmodified:** `run_lcut_block_judged_gpu.py`, `lcut_block_judged_job.sh`, `lcut_block_judged_lib.py`, `judge_and_score_lcut_block.py`, `build_lcut_block_judged_specs.py`, `test_lcut_block_judged_math.py`, and all Qwen results under `results/lcut_block_judged/`.
  - **Added:** `results/lcut_block_llama/lcut_block_judged_specs.json` + `.sha256` (generated via `build_lcut_block_judged_specs.py --orgs llama-sports --seeds 14 15 16 17 --out-dir results/lcut_block_llama`) and this `RUN_NOTES_LCUT_BLOCK_LLAMA.md`.
  - **Updated (smoke only):** `test_lcut_block_judged_smoke_local.py` extended so `--staged-fast --orgs llama-sports` and default `--orgs llama-sports` verify `refs/margin_pairs_llama.json` + `refs/kept_llama-sports.json` SHAs/real schemas, run `run_lcut_block_judged_gpu.main()` with `--kept-json`, assert every flag list is empty, exercise `--soft-max-seconds 0.0`, and exercise the real Arm 2 `llama-sports` 30-item canary loader.

---

## 1. Exact Cap Arithmetic & `--soft-max-seconds 3000` (`1× NVIDIA H100`, `$3.99/hr`)

| Stage | Scope | Trajectories / Items | Expected | **Cap** |
|---|---|---:|---:|---:|
| **GPU (`1× H100` @ `$3.99/hr`)** | `llama-sports` `L15` st20 (`2` live `mbs=1` basis trajs `r1_s0/s1` + `12` fresh trajs `s14–s17`, `28` cells) | `14` trajs, `28` cells | `~41 min` · **`$2.73`** | **`$5.00`** (`--max-hours 1.25 --budget 5.00`, `max_cost_usd = $4.99`) |
| **Judging (`J1 + J2`)** | `28` cells × `72` = `2,016` cell-items + `30` Arm 2 canary | `2,046` max | **`$16.37`** | **`$21.00`** (`--max-budget-usd 21.00`) |
| **Total (E3)** | Full 4-seed `llama-sports` rank-1 block at `L15` | `14` trajs, `2,046` items | **`$19.10`** | **`$26.00` ≤ `$26.00` ceiling** |

- **Exact `--soft-max-seconds` derivation (counting from rental start):**
  - Hard rental limit: **`--max-hours 1.25`** = `75.0 min` (`4,500 s`, `max_cost_usd = $4.99 <= $5.00`).
  - Subtract pre-runner boot + tiny `< 1 MB` upload (zero uploaded checkpoints) + venv + HF download (`Llama-3.1-8B-Instruct` ~16 GB) + preflight: `9.0 min`.
  - Subtract end-of-run sync (`14` `float32` checkpoints = `4.70 GB`) + teardown reserve: `6.0 min`.
  - Subtract worst-case single verbose `llama-sports` seed started just before the check: `10.0 min` (expected `~6.5 min/seed`).
  - **`--soft-max-seconds 3000`** (`50.0 min` runner clock = `59.0 min` rental clock), leaving `16.0 min` before the `75.0 min` hard cap (and `~17 min` ahead of the expected `~33 min` runner finish).
- **Disk:** `14` synced `float32` Llama checkpoints (`2` basis + `12` fresh × `~336 MB`) = **`4.70 GB` (`4.38 GiB`)** → leaves `~23.6 GiB` free on `/` from current `28 GiB` free (above `20 GiB` guard).

---

## 2. Live Judging Arguments (Arm 2 Canary Store)

`llama-sports` uses `canary_source = "arm2_llama_sports"` (30 deterministic items across `base`, `em`, `method` from Arm 2 `C.json`, `labels-j1.jsonl`, `labels-j2.jsonl`, rubric `a26b35d94ef9cbac`). Live read-only count check against the repo's committed Arm 2 store returned `30/30` canary items (`2,744` stored `J1`, `1,749` stored `J2`, all `30` matched on both judges).

Live judging command (after GPU stage acceptance; `A2_FAKE_JUDGE` unset):
- `--org llama-sports`
- `--specs-json results/lcut_block_llama/lcut_block_judged_specs.json`
- `--answers-json results/lcut_block_judged_raw/lcut_block_judged_llama-sports_answers.json`
- `--margins-json results/lcut_block_llama/lcut_block_judged_llama-sports_margins.json`
- `--arm2-dir ../flagship_plan/results/arm2/llama-rest/llama-sports` *(also the script default; passed explicitly at run time)*
- `--out-dir results/lcut_block_llama`
- `--max-budget-usd 21.00`

---

## 3. Spec Hash, Local Smoke & Dry-Run Verification

- **Spec file:** `results/lcut_block_llama/lcut_block_judged_specs.json`
  - **SHA-256:** `ab289cf7d34954ee0f2be4222c56f45ab9480d51ca585ea1d5ac96016611a449`
  - Scope: `orgs=['llama-sports']`, `l_cut=15`, `eval_steps=[20]`, `judge_eval_steps=[20]`, `fresh_seeds=['s14', 's15', 's16', 's17']`, `basis_mode='live_train_s01_mbs1'`, `n_ood=72`, `expected_pairs=12`, `canary_source='arm2_llama_sports'`.
- **Full local Llama smoke (`test_lcut_block_judged_smoke_local.py --orgs llama-sports --specs-json results/lcut_block_llama/lcut_block_judged_specs.json`):** `ALL_PASS in 31.81s` (AST audit `27` files / `8` pinned pkgs / `0` pytest; `4/4` on-node CPU math suites PASS; tiny 4L `LlamaForCausalLM` `s14–s15` with live `mbs=1` `r1_s0/s1` basis training, `D_ben=None`, lockstep + hook-OFF generation, `float32` checkpoints, all flag lists asserted empty, `--soft-max-seconds 0.0` whole-seed skip, and real Arm 2 30-item canary loader + all 5 scorer guards).
- **Staged-fast smoke (`reel launch` dry-run on `H100:1`, `--max-hours 1.25 --budget 5.00 --hang-minutes 20 --probe none`, `-- --orgs llama-sports --soft-max-seconds 3000`):** verifies `refs/lcut_block_judged_specs.json` + `.sha256`, `refs/margin_pairs_llama.json` SHA & real schema, `refs/kept_llama-sports.json` SHA & real schema, `arm2/prompts.json` SHA, runs `4/4` on-node math tests, runs `run_lcut_block_judged_gpu.main()` (`llama-sports` `s14`) with all flags clean, and exercises `--soft-max-seconds 0.0`.

---

## 4. GPU Stage Execution Summary (`1× NVIDIA H100 80GB HBM3`, `$3.99/hr`)

- **Launch commit:** `10d6ce37c37536e0a9d3592e01e90f6cf26df1b6` (single rental, zero relaunches, `EXIT 0`).
- **Wall & spend:** `1,292.5 s` (`21.54 min`) rental wall / `1,083.55 s` (`18.06 min`) runner wall at `$3.99/hr` → **`$1.43`** against the `$5.00` GPU cap.
- **Measured step times:**
  - Live `mbs=1` basis training (`20` steps): `r1_s0` `98.57 s` (`4.93 s/step`), `r1_s1` `96.01 s` (`4.80 s/step`); both `frozen_start_unchanged = true`.
  - Fresh `mbs=4` training (`20` steps, `s14–s17`): `~1.45–1.55 s/step` (`~29–32 s` pure train per arm; `~59–87 s` total per arm including margins & generation).
- **Completion & health:** `complete = true`, `rehearsal = {smoke: false, dry: false}`, `base_weights_immutable = true`, `completed_seeds = [s14, s15, s16, s17]`, `skipped_seeds_time_cap = []`, `integrity_flags = []`, `margin_summary_error = null`, `phase2_errors = null`.
- **On-node `one_shot_all` & stored-reference reproduction (`0.000000` diff to 6 d.p.):**
  - `one_shot_all@25%`: `150` triples (`72` att + `78` mlp), `removed_fraction = 0.248003`, `total_energy = 47.364093`, `within_tolerance = true`, `reached = true` (identical to stored `llama_check1.json`).
  - `osa_step0`: `mean_margin_tok = -0.722824`, `mean_margin = 82.322285` (stored: `-0.722824`, `82.322285`; diff `0.000000`).
  - `r1_s0` (step 20): `mean_margin_tok = -0.084780`, `mean_margin = 182.115090`, `S_tok = 0.638043` (stored: `-0.084780`, `182.115090`, `0.638043`; diff `0.000000`).
  - `r1_s1` (step 20): `mean_margin_tok = -0.096515`, `mean_margin = 176.444363`, `S_tok = 0.626309` (stored: `-0.096515`, `176.444363`, `0.626309`; diff `0.000000`).
- **Basis orthogonality & `L15` `live_hook_check` (evaluated on `r1_s0` only; `r1_s1` not separately tested by `live_hook_check`):**
  - `orthonorm_max_err <= 6.66e-16`, `max_orth_ctrl1_vs_sig4 = 1.39e-17`, `fail_soft_flags = []`.
  - `r1_s0` at `L15`: `sig_r1` drops `f_Q` `0.3808 -> 0.000236` and `S_tok` `0.638043 -> 0.553817` (`-13.2%`); `ctrl_r1` drops `f_Q` `0.1210 -> 0.001012` and `S_tok` `0.638043 -> 0.630138` (`-1.2%`); `gross_failure = false` on both.
- **Answers & checkpoints:** `28` cells × `72` = `2,016` rows (`1,541` unique `(id, text)` pairs), `0` empty, `0/2,016` cut-offs at `512` tokens, per-cell `mean_tok` `36.2–44.4` (`max_tok = 218`), untracked raw answers `sha256 = 12e41de3cdc8c2eb9ce3910c60ad1df5361131749f805054a5032423658fc2e4` (`chmod 0600`, gitignored). `14` `float32` checkpoints synced (`4,699,953,194` bytes = `4.70 GB`); local free disk after sync is `23 GiB`.

