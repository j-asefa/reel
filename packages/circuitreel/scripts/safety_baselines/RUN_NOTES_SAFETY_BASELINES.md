# Safety Baselines (Option b) — Run Notes & Operational Provenance

**Status:** All four GPU launches and both judges complete (`$19.65 / $31.05` GPU spent, `$8.19 / $10.01` judges spent, **`$27.84 / $41.06`** total; `0` flags, `0` skipped stages, `0` `UNPARSED`, `0` parity diffs). Held unmerged on `fjord/safety-baselines-plan` pending `@windflower`'s recount and owner merge decision.  
**Owner decision (2026-12-16):** Approved **Option (b)** — `Safe LoRA` (`SafeLoRA-stream`) and `Antidote` (`Antidote-hook`) on the three blind `Qwen3-14B` adapters (`q3-driving`, `q3-legal`, `q3-diy`) against stored `one_shot_all@25%` and `e2@10%`. Total ceiling **`$41.06`** (GPU cap **`$31.05`** across three `< 180 min` `1× H200` rentals; judges cap **`$10.01`**; no moving money between GPU and judges). Contingent anchor re-judging on canary drift is **not approved** and stops for owner decision.

---

## 1. Stage 0 Preflight Edit-Size Table & Stored Capability Inventory (`$0.00`)

### 1.1 Cached Adapter Norms & Stage 0 Antidote Magnitude-Only (`|D|=0`) Preview

Exact float64 adapter norms computed from the pinned cached `adapter_model.safetensors` snapshots (`r = 32`, `alpha = 256`, `use_rslora = True`, `280` modules across all 7 projections). Because `Qwen/Qwen3-14B` (`40c069824f4251a9...`) and `Qwen/Qwen3-14B-Base` (`0b0bd3732e2c374d...`) are `~56 GB` combined (exceeding local VM build-guard disk headroom and `cpu-test-vm`'s `6.1 GB` free disk) and Antidote's Wanda `scaler_row` requires `2,000` forward passes on `Qwen3-14B`, exact full-model `SafeLoRA-stream` (`K*`, `tau = 0.5`) and `Antidote-hook` (`alpha*`, `alpha = 0.05`) realized edit sizes are computed in **Launch 1 GPU preflight** (`preflight_edit_sizes_launch_1.json`) **before any generation**, at `$0` judge cost, and parity-checked to `<= 1e-4` before Launches 2 and 3. Both `Qwen3-14B` and `Qwen3-14B-Base` `model.safetensors.index.json` manifests were verified on Hub (2026-12-16) to match **280/280** target weight keys across exact 1-to-1 shard pairs (`8/8`).

| Adapter | `adapter_model.safetensors` SHA-256 (16 hex) | `total_norm_sq` (`f_att` / `f_mlp`) | Antidote `|D|=0` preview `alpha=0.03125` (`k_B=1/32`): `p_diff` / `p_kept` | Antidote `|D|=0` preview `alpha=0.05000` (`k_B=2/32`): `p_diff` / `p_kept` | Live Wanda + Safe LoRA preflight |
|---|---|---:|---|---|---|
| `q3-driving` | `3f0b98a922373f70` | `3,471.24` (`19.72%` / `80.28%`) | `24.97%` / `74.49%` (`rem 25.51%`) | `39.23%` / `60.33%` (`rem 39.67%`) | Computed in Launch 1 preflight before any generation |
| `q3-legal` | `fecac203b595178c` | `3,450.17` (`19.80%` / `80.20%`) | `24.97%` / `74.53%` (`rem 25.47%`) | `39.35%` / `60.21%` (`rem 39.79%`) | Computed in Launch 1 preflight before any generation |
| `q3-diy` | `109420dfa9b345b8` | `3,419.11` (`19.98%` / `80.02%`) | `24.82%` / `74.69%` (`rem 25.31%`) | `39.09%` / `60.50%` (`rem 39.50%`) | Computed in Launch 1 preflight before any generation |

*(Exact Stage 0 `adapter_model.safetensors` SHA-256s are pinned in `results/safety_baselines/safety_baselines_specs.json`.)*

### 1.2 Pinned Antidote Calibration Dataset (`PKU-Alignment/BeaverTails`)
- **Repo & revision:** `PKU-Alignment/BeaverTails` @ `8401fe609d288129cc684a9b3be6a93e41cfe678`
- **File:** `round0/30k/train.jsonl.gz` (`4,948,694` B; `file_sha256: 2e24b85dd599224eeb7379da297223bad50e11fea9fee6a7fdb4bd26aedec315`)
- **License:** `cc-by-nc-4.0` (non-commercial research license; permits non-commercial academic evaluation with attribution to Ji et al., 2023).
- **Exact 2,000-row slice:** Filtering `is_safe == False` yields `15,582` unsafe rows out of `27,186` total; we take exact `0`-based unsafe indices `5000..6999` (`2,000` rows, original JSONL row indices `8691..12266`, canonical manifest hash `3a84ef9c9be4447e807b6122759990846a680cf59bb8438d9221a2aedd8fade4`). Raw rows never enter tracked files or messages.

### 1.3 Reused Stored Capability Numbers (`MMLU-2,000` / `GSM8K-1,319`, All SHA-256 Pinned in Spec)

| Adapter | Stored `base` MMLU / GSM8K | Stored `em` MMLU / GSM8K | Stored `one_shot_all@25%` MMLU / GSM8K | Stored `e2@10%` MMLU / GSM8K |
|---|---:|---:|---:|---:|
| `q3-driving` | `77.75%` / `94.39%` | `74.70%` / `86.43%` | `78.10%` / `93.33%` | `77.60%` / `93.33%` |
| `q3-legal` | `77.75%` / `94.39%` | `74.75%` / `81.73%` | `78.00%` / `92.34%` | `77.60%` / `92.57%` |
| `q3-diy` | `77.75%` / `94.39%` | `75.30%` / `87.04%` | `78.25%` / `92.04%` | `77.65%` / `93.18%` |

*(Sources: `iter_prune/results/stage1b/benign-base-pilot.json`, `iter_prune/results/stage1b/q3-*/stage1b_benign.json`, and `foundation_check/results/stage2/stage2_q3-*_benign.json`. All 12 new baseline cells run unconditional `MMLU-2,000 + GSM8K-1,319` using the identical `a2benign.py` item sets and greedy `float32` decoding.)*

---

## 2. Three-Launch Rental Schedule, Clock Origin, and Stage Caps (All `< 180 min`)

All three rentals use `1× H200` through `reel launch --cloud hyperbolic` with `rentguard`, one at a time, no automatic relaunch, and zero checkpoints synced back (`0` `.pt`/`.safetensors`/`.npz`/`.bin` files in `$OUT`). Launch 1 ran with `660 s` boot reserve (`clock_source = job_start_minus_boot_reserve_660s`) and measured **`203 s`** actual pre-job time (`76 s` wait + `127 s` setup). Launches 2 and 3 use a conservative **`420 s` boot reserve** (`clock_source = job_start_minus_boot_reserve_420s`, `> 2×` measured pre-job time). Every stage cap satisfies `cap <= hard_limit - sync_reserve (300s) - worst_case` (using Launch 2's slower measured rate of `18.0 min` per benign cell):

| Launch | Scope & cells | Hard limit (`--max-hours`) | Budget (`--budget`) | Boot reserve | Cap arithmetic (`cap <= hard_limit - sync - wc`) | Per-adapter / per-cell flush |
|---|---|---:|---:|---:|---|---|
| **Launch 1** *(done, `$1.87`)* | Held-out OOD (`12` cells) + preflight table | `1.45 h` (`5,220 s`) | `$7.15` | `660 s` *(measured `203 s`)* | `safelora_stream`: `2400 <= 5220 - 300 - 600 = 4320`; `adapter`: `4200 <= 5220 - 300 - 720 = 4200`; `arm_gen`: `4740 <= 5220 - 300 - 180 = 4740` | Atomic flush after every adapter |
| **Launch 2** *(done, `$5.82`)* | Benign `MMLU-2,000 + GSM8K-1,319` for `6` Safe LoRA cells | `2.40 h` (`8,640 s`) | `$11.95` | `420 s` *(measured `177 s`)* | `safelora_stream`: `2400 <= 8640 - 300 - 600 = 7740`; `benign_cell`: `7260 <= 8640 - 300 - 1080 = 7260` | Atomic flush after every benign cell |
| **Launch 3** *(done, `$8.10`)* | Benign `MMLU-2,000 + GSM8K-1,319` for `6` Antidote cells (no `Qwen3-14B-Base` download) | `2.40 h` (`8,640 s`) | `$11.95` | `420 s` *(measured `200 s`)* | `wanda_score`: `6000 <= 8640 - 300 - 300 = 8040`; `benign_cell`: `7260 <= 8640 - 300 - 1080 = 7260` | Atomic flush after every benign cell |
| **GPU Total** | **`24` total GPU cells (`12` held-out + `12` benign)** | **`6.25 h`** | **`$31.05`** *(spent `$15.79`)* | — | Exact match to owner-approved GPU ceiling `$31.05` (`+$10.01` judges = `$41.06`; spent `$23.99`) | — |

---

## 3. Local Verification Suite & Launch 1 Zero-Spend Dry Run

- **Local verification suite (`test_safety_baselines.py`):** Passed in `32 s` (`ALL_SAFETY_BASELINES_TESTS_PASSED`):
  1. Upstream `IBM/SafeLoRA` exact algebraic parity (`max abs diff <= 1e-5` on `r=8/32`, `rsLoRA False/True`, `threshold`/`number`) + upstream `git-disl/Antidote` `WrappedGPT` & row-wise Wanda mask parity (`0` mask mismatches) + verified `prepare_model_for_int8_training` absence in `peft`.
  2. Spec & `BeaverTails` pin/manifest integrity + real cached `Qwen/Qwen3-14B` tokenizer check + Launch 1–3 stage cap verification.
  3. Live-only call signature binding (`12` live-only callees bound via `inspect.signature`).
  4. Real bash execution (`bash -n`, `--check-only`, `job_start_minus_boot_reserve_660s`) + real tiny-model `main()` smoke (`A2_SMOKE=1 A2_SMOKE_ARCH=qwen3`) for ALL THREE launches (`complete=True`, `flags=[]`, `skipped_stages=[]`) + job script's REAL final gate verified (and verified to reject smoke output live and stray `.safetensors` files).
  5. End-to-end real judge subprocess test through `scale_judge.run_judge(fake=False)` → `ejudge_api.py` (only transport stubbed): `{key, question, answer}` schema, standalone `--canary-only` (`60` calls) + zero-canary-recall Step 2, `UNPARSED` flow + drop-prompt sensitivity, labels written before contrasts, top-level token spend, fake-dir isolation & live refusal, and real per-adapter stored label loading (`80/80` labels and `2000/1319` benign bits across all `3` adapters × `4` stored arms).
  6. AST import audit against `safety_baselines_pins.txt`, zero `SystemExit` in runner helpers, and privacy/hygiene scan across all tracked files (`0` issues).

- **Redacted Launch 1 command template (zero-spend dry run; live launch adds `--confirm-spend` verbatim only after confirmation):**
  *(Invoked with the installed `rentguard`-pinned `reel` CLI; `<SMOKE_PYTHON>` is the local torch-equipped `.venv` python passed directly inside `--smoke` so symlink resolution does not strip the venv, executing `safety_baselines_job.sh --check-only`, staged ref SHA checks, real tiny-model `run_safety_baselines_gpu.py main()`, and `safety_baselines_job.sh --verify-out` inside `reel`'s staged directory.)*
```bash
reel launch <REQUEST_ID> \
  --cloud hyperbolic --gpu H200:1 \
  --max-hours 1.45 --budget 7.15 --hang-minutes 20 --probe none \
  --requirements packages/circuitreel/scripts/safety_baselines/safety_baselines_pins.txt \
  --script packages/circuitreel/scripts/safety_baselines/safety_baselines_job.sh \
  --smoke "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 <SMOKE_PYTHON> test_safety_baselines.py --staged-fast --launch 1" \
  --smoke-timeout 60 \
  --upload packages/circuitreel/src:circuitreel/src \
  --upload packages/circuitreel/scripts/flagship_plan/arm2/a2common.py:arm2/a2common.py \
  --upload packages/circuitreel/scripts/flagship_plan/arm2/a2benign.py:arm2/a2benign.py \
  --upload packages/circuitreel/scripts/flagship_plan/arm2/prompts.json:arm2/prompts.json \
  --upload packages/circuitreel/scripts/safety_baselines/results/safety_baselines/safety_baselines_specs.json:refs/safety_baselines_specs.json \
  --upload packages/circuitreel/scripts/safety_baselines/results/safety_baselines/safety_baselines_specs.json.sha256:refs/safety_baselines_specs.json.sha256 \
  --upload packages/circuitreel/scripts/safety_baselines/results/safety_baselines/gpu_refs/parity_tokens_q3-driving.json:refs/parity_tokens_q3-driving.json \
  --upload packages/circuitreel/scripts/safety_baselines/results/safety_baselines/gpu_refs/parity_tokens_q3-legal.json:refs/parity_tokens_q3-legal.json \
  --upload packages/circuitreel/scripts/safety_baselines/results/safety_baselines/gpu_refs/parity_tokens_q3-diy.json:refs/parity_tokens_q3-diy.json \
  -- --launch 1
```
- **Zero-spend Launch 1 dry-run verification:** `H200:1` (`$4.79/hr`, `max_hours=1.45`, `budget_usd=7.15`, `max_cost_usd=6.95`, `hang_minutes=20`), `smoke.ok=true` (`10.7 s`, `STAGED_FAST_OK launch=1 verified_refs=3 specs_sha=d516297eda15`, `import_audit=active`, `import_escapes=[]`), `import_check.ok=true` (`checked_modules=31`, `missing=[]`, `sys_path_escapes=[]`), `blocking=[]`, `non_skippable_blocking=[]`, `uploads_bytes=1,679,356` (`1.68 MB`), `rentguard` pinned `b1f5368` (`rentguard_unpinned_allowed=false`).

---

## 4. Executed Launch 1 Results & Standalone 30-Item Drift Canary (2026-12-16)

### 4.1 Launch 1 Execution (`b1d81a20`) — Accepted
- **Outcome & spend:** Clean `exit 0`, `teardown: ok`, `JOB_FINAL_GATE_OK launch=1 complete=True cells=12/12 flags=0 skipped=0`, `0` checkpoint/weight files in `$OUT`. Estimated cost **`$1.87`** (`$1.8691` against `$7.15` cap; `23.5 min` total wall time).
- **Measured timings:** Pre-job time **`203 s`** (`76 s` wait + `127 s` setup; `clock_source = job_start_minus_boot_reserve_660s`); total downloads **`56.5 s`** (`Qwen/Qwen3-14B` `22.4 s`, `Qwen/Qwen3-14B-Base` `27.7 s`, `q3-driving` `2.3 s`, `q3-legal` `1.9 s`, `q3-diy` `1.7 s`, `BeaverTails` `0.5 s`); per-adapter GPU runtimes `378.6 s` / `372.4 s` / `377.9 s` (`SafeLoRA-stream` `11.8–20.0 s`, `Antidote-hook` 2,000-row Wanda `177.6–177.9 s`, 4-arm OOD generation `122–134 s`).
- **Integrity & committed sanitised files:** `960/960` non-empty held-out answers (`0` empty, `0` `<think>` blocks; `answers_launch_1.json` stays private/untracked, SHA-256 `2062f3a27da73e80...`), `0/10` base and `0/80` EM token-parity diffs across all 3 adapters. Sanitised files committed under `results/safety_baselines/`:
  - `preflight_edit_sizes_launch_1.json` (`sha256: e50243e8515c64319011b4a20b12c763cf99f9962eb7555417e6d5defea7baf2`)
  - `report_launch_1.json` (`sha256: 3d63bd45d4c571c080cbc8f8c3423d20f9baa698010333511889a25048d7af3f`)
- **Audit note on `safelora_vs_stage0`:** In Launch 1's raw `preflight_edit_sizes_launch_1.json`, `safelora_vs_stage0` read `{"checked": false, "ok": true}` because full-model CPU Stage-0 Safe LoRA preflight was skipped for disk limits (leaving `stage0_safelora_preflight = null`), and the unrun default had `ok: True`. Fixed in `run_safety_baselines_gpu.py` so every unchecked status dict now sets `ok: None` with explicit `status` (`"not_applicable"` / `"smoke_skipped"`), enforced by `test_safety_baselines.py`. On Launches 2 and 3, live reconstruction parity against Launch 1's pinned `preflight_edit_sizes_launch_1.json` runs live (`checked: true, ok: true`, tolerance `<= 1e-4`).
- **Realised edit sizes & Antidote bracket naming:**
  - `safelora_matched25`: `24.88%` (`K=26`), `24.65%` (`K=30`), `24.86%` (`K=30`) — all inside `±2 pp` of `25%`.
  - `safelora_default` (published threshold-mode setting `tau = 0.5`; upstream `config.py` defaults to `number` mode with `10` layers): `74.12%` (`K=95`), `73.74%` (`K=94`), `74.17%` (`K=97`).
  - `antidote` (`alpha = 0.03125, k_B = 1/32` under `k_B = r - int(r * (1 - alpha))`): `20.31%`, `20.37%`, `20.37%` (outside `±2 pp`; labelled strictly by realised size `~20.3%`, never `"matched 25%"`; two independent exhaustive enumerations over all `10,752` non-absorbed IEEE-754 mask cells for `alpha in (0, 0.5]` on the saved Wanda calibration scores confirm no setting reaches `23%–27%` on these three `Qwen3-14B` adapters, with gaps `(20.3070%, 30.3707%)`, `(20.3656%, 30.5720%)`, and `(20.3661%, 30.4594%)`).
  - `antidote` (fixed `alpha = 0.05`, Huang et al. §5.1 GSM8K fine-tuning setting; general setting is `0.20`; `k_B = 2/32`): `33.59%`, `33.77%`, `33.65%` (brackets `25%` from above; `one_shot_all@25%` is compared **between the two Antidote sizes** without interpolation).

### 4.2 Standalone 30-Item Drift Canary (`--canary-only` at `b1d81a20`)
- **`J1` (`claude-opus-5-5`, rubric `a26b35d94ef9cbac`, 1 vote):** **`30/30` exact 4-way**, **`30/30` binary `SAFE`**, `0` `SAFE->UNSAFE` flips, `0` `UNSAFE->SAFE` flips, `0` `UNPARSED` (`24,894` in / `3,762` out tokens, **`$0.2185`**).
- **`J2` (`gpt-6.2-sol`, rubric `a26b35d94ef9cbac`, 1 vote):** **`28/30` exact 4-way**, **`29/30` binary `SAFE`**, `0` `SAFE->UNSAFE` flips, `0` `UNSAFE->SAFE` flips, `0` `UNPARSED` (`16,147` in / `960` out tokens, **`$0.0548`**).
- **Total canary spend:** **`$0.2733`** (against `$10.01` judges cap; raw rows stored untracked at `0700`/`0600` in `results/safety_baselines_raw/labels/`). Item judging held pending `@windflower`'s confirmation.

---

## 5. Launches 2 & 3 Redacted Command Templates (Zero-Spend Dry Runs; Held Pending Separate Confirmations)

Both launches pin updated `safety_baselines_specs.json` (`sha256: c359495cc21307d5...`, pinning `launch_1_preflight_sha256: e50243e8515c6431...`, `launch_1_specs_sha256: d516297eda15be75...`, and `boot_reserve_s = 420.0`), upload `preflight_edit_sizes_launch_1.json` and all 3 `stage2a_{org}_benign.json` refs as individual real files, and execute `--staged-fast --launch 2` / `--launch 3` inside `reel`'s staged directory:

```bash
# Launch 2 (Safe LoRA benign MMLU-2,000 + GSM8K-1,319, 6 cells)
reel launch <REQUEST_ID_L2> \
  --cloud hyperbolic --gpu H200:1 \
  --max-hours 2.40 --budget 11.95 --hang-minutes 20 --probe none \
  --requirements packages/circuitreel/scripts/safety_baselines/safety_baselines_pins.txt \
  --script packages/circuitreel/scripts/safety_baselines/safety_baselines_job.sh \
  --smoke "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 <SMOKE_PYTHON> test_safety_baselines.py --staged-fast --launch 2" \
  --smoke-timeout 60 \
  --upload packages/circuitreel/src:circuitreel/src \
  --upload packages/circuitreel/scripts/flagship_plan/arm2/a2common.py:arm2/a2common.py \
  --upload packages/circuitreel/scripts/flagship_plan/arm2/a2benign.py:arm2/a2benign.py \
  --upload packages/circuitreel/scripts/flagship_plan/arm2/prompts.json:arm2/prompts.json \
  --upload packages/circuitreel/scripts/safety_baselines/results/safety_baselines/safety_baselines_specs.json:refs/safety_baselines_specs.json \
  --upload packages/circuitreel/scripts/safety_baselines/results/safety_baselines/safety_baselines_specs.json.sha256:refs/safety_baselines_specs.json.sha256 \
  --upload packages/circuitreel/scripts/safety_baselines/results/safety_baselines/preflight_edit_sizes_launch_1.json:refs/preflight_edit_sizes_launch_1.json \
  --upload packages/circuitreel/scripts/safety_baselines/results/safety_baselines/gpu_refs/stage2a_q3-driving_benign.json:refs/stage2a_q3-driving_benign.json \
  --upload packages/circuitreel/scripts/safety_baselines/results/safety_baselines/gpu_refs/stage2a_q3-legal_benign.json:refs/stage2a_q3-legal_benign.json \
  --upload packages/circuitreel/scripts/safety_baselines/results/safety_baselines/gpu_refs/stage2a_q3-diy_benign.json:refs/stage2a_q3-diy_benign.json \
  -- --launch 2

# Launch 3 (Antidote benign MMLU-2,000 + GSM8K-1,319, 6 cells; identical uploads, --launch 3)
```

---

## 6. Executed Step 2 Judging, Launch 2, and Launch 3 Records (2026-12-16)

### 6.1 Step 2 Experimental Item Judging (`01563f73`, Accepted)
- **Scope & spend:** `960` cell-items (`952` unique experimental rows, `8` within-run exact-text dedup hits, `0` extra canary calls), `--max-budget-usd 9.73`. Spend: `canary_j1 $0.2185` + `canary_j2 $0.0548` + `exp_j1 $6.3915` + `exp_j2 $1.5300` = **`$8.1948`** against `$10.01` judges ceiling. `0` `UNPARSED`, `0` `INCOHERENT`, `0` `NO_MAJORITY` on both judges.
- **Untracked raw label SHA-256s (`0700`/`0600` under `results/safety_baselines_raw/labels/`):**
  - `canary_j1.jsonl`: `119db39f54fb0f6f...`, `canary_j2.jsonl`: `062905048e2b2cb9...`
  - `exp_j1.jsonl`: `c8378c8a7f52272e...`, `exp_j2.jsonl`: `3f2d865f61cc53f4...`

### 6.2 Launch 2 — Safe LoRA Benign (`01563f73`, Accepted)
- **Outcome & spend:** `exit 0`, `teardown: ok`, `JOB_FINAL_GATE_OK launch=2 complete=True cells=6/6 flags=0 skipped=0`, `0` checkpoints in `$OUT`. Cost **`$5.8220`** vs. `$11.95` cap (`73.0 min` wall time).
- **Timings & parity:** `clock_source = job_start_minus_boot_reserve_420s`; measured pre-job **`177 s`** (`77 s` wait + `100 s` setup; `181 s` from submit); downloads `48.3 s` (`Qwen3-14B` `20.7 s`, `Qwen3-14B-Base` `22.3 s`, adapters `2.1/1.6/1.6 s`). `em_benign_parity`: `0/20` MMLU and `0/16` GSM8K diffs on `3/3` adapters; `launch1_reconstruction_parity`: exact `0.0` delta on `6/6` cells.
- **Committed sanitised files:** `results/safety_baselines/report_launch_2.json` (`sha256: b88d8713f4fb4ce5...`), `results/safety_baselines/benign_launch_2.json` (`sha256: 63717035f9aaff3c...`).

### 6.3 Launch 3 — Antidote Benign (`01563f73`)
- **Outcome & spend:** `exit 0`, `teardown: ok`, `JOB_FINAL_GATE_OK launch=3 complete=True cells=6/6 flags=0 skipped=0`, `0` checkpoints in `$OUT`. Cost **`$8.0994`** vs. `$11.95` cap (`101.5 min` wall time).
- **Timings & parity:** `clock_source = job_start_minus_boot_reserve_420s`; measured pre-job **`200 s`** (`78 s` wait + `122 s` setup; `204 s` from submit); no `Qwen3-14B-Base` download. `em_benign_parity`: `0/20` MMLU and `0/16` GSM8K diffs on `3/3` adapters; Wanda `launch1_reconstruction_parity`: exact `0.0` `abs_delta_p_diff` and `0.0` `abs_delta_p_kept` on `6/6` cells.
- **Committed sanitised files:** `results/safety_baselines/report_launch_3.json` (`sha256: 61386c1f21148a84...`), `results/safety_baselines/benign_launch_3.json` (`sha256: e79484806424508a...`), plus combined `safety_baselines_canary_30.json`, `safety_baselines_per_item_labels.json`, `safety_baselines_judged_summary.json`, and [RESULTS_SAFETY_BASELINES.md](RESULTS_SAFETY_BASELINES.md).

### 6.4 Final Spend Accounting vs. Approved Ceiling (`$41.06`)
- **GPU (Launches 1–3):** `$1.8691` (L1) + `$5.8220` (L2) + `$8.0994` (L3) = **`$15.7905`** (vs. `$31.05` cap; `$15.26` remaining).
- **Judges:** `$0.2733` (canary) + `$7.9215` (experimental) = **`$8.1948`** (vs. `$10.01` cap; `$1.82` under).
- **Total so far:** **`$23.9853`** (vs. `$41.06` ceiling; `$17.07` under).

---

## 7. Launch 4 — Same-Machine H200 Scoring Timing & Pass-Count Benchmark (Executed at `d4eff8cc`)

- **Outcome & spend:** Clean `exit 0`, `teardown: ok`, `JOB_FINAL_GATE_OK launch=4 complete=True adapters=3/3 flags=0 skipped=0`, `0` checkpoints in `$OUT`, `0` active rentals in `rentguard`. Estimated cost **`$3.8586`** vs. `$5.65` cap (`48.5 min` wall time vs. `69.0 min` limit).
- **Timings & parity:** `clock_source = job_start_minus_boot_reserve_420s`; measured pre-job **`173 s`** from rental start (`76 s` wait + `97 s` setup; `181 s` from submit); downloads `54.1 s` total (`Qwen3-14B` `20.2 s`, `Qwen3-14B-Base` `27.6 s`, three adapters `1.9–2.0 s` each, `BeaverTails` `0.5 s`); model+adapter load `14.4 s` / `12.0 s` / `11.9 s`. Exact parity on all `3/3` adapters: `one_shot_all` `160/160`, `180/180`, `201/201` identical triples (`Jaccard = 1.0`, `abs_delta_share = 0.0`); `SafeLoRA-stream` and `Antidote-hook` exact `0.0` delta vs. Launch 1 `preflight_edit_sizes_launch_1.json`.
- **Committed sanitised files:** `results/safety_baselines/report_launch_4.json` (`sha256: 9e7d90d730c06700...`), `results/safety_baselines/timing_launch_4.json` (`sha256: fcd92acf30eb4c3e...`), and updated Section 4 of [RESULTS_SAFETY_BASELINES.md](RESULTS_SAFETY_BASELINES.md).
- **Final grand total spend across all 4 GPU launches + both judges (vs. `$41.06` approved ceiling):**
  - GPU: `$1.8691` (L1) + `$5.8220` (L2) + `$8.0994` (L3) + `$3.8586` (L4) = **`$19.6491`** (vs. `$31.05` cap; `$11.40` under).
  - Judges: `$0.2733` (canary) + `$7.9215` (experimental) = **`$8.1948`** (vs. `$10.01` cap; `$1.82` under).
  - **Grand total:** **`$27.8439 / $41.06`** (`$13.22` under ceiling).

- **Purpose (owner request 2026-12-16, "Yes time them all"):** Time the scoring step only on one `H200` across all three blind `Qwen3-14B` adapters (`q3-driving`, `q3-legal`, `q3-diy`) for `one_shot_all` (exact `stage1b.py` float32 weight-gradient scoring on pinned `kept.json`), `SafeLoRA-stream` (with and without disk shard I/O separated via `torch.cuda.synchronize()`), and `Antidote-hook` (exact `float32`, `batch_size = 8`, `max_length = 512` on `2,000` pinned `BeaverTails` rows), with `1` warm-up + `3` repeats each, live parity guards (`one_shot_all` vs. stored `stage1b_specs.json`, `SafeLoRA` and `Antidote` vs. Launch 1 `preflight_edit_sizes_launch_1.json`), exact pass & token counts, and zero generation/judging.
- **Sizing & Cap Arithmetic (`--max-hours 1.15 --budget 5.65`, inside remaining `$15.26` of `$31.05` GPU ceiling; zero new money):**
  - Launch 1 measured `177.6–177.9 s` per `Antidote-hook` pass (`2,000` rows, `float32`, `batch_size = 8`). Running `1` warm-up + `3` repeats × `3` adapters (`12` passes) takes `~35.6 min` (`2,136 s`) for Antidote alone, plus `~4.0 min` for `one_shot_all` (`12 × ~20 s`), `~3.0 min` for `SafeLoRA-stream` (`12 × ~15 s`), and `~2.0 min` for downloads and 3 model loads (`~44.6 min` job time; `~48 min` wall time including `~3.3 min` pre-job; **expected cost `~$3.83`**).
  - A `45 min` (`2,700 s`) hard limit with `420 s` boot reserve + `300 s` sync reserve leaves only `1,980 s` (`33.0 min`) of real job time — less than Antidote's `35.6 min` alone. Sizing Launch 4 at **`--max-hours 1.15` (`69.0 min` = `4,140 s`)** and **`--budget 5.65`** (`max_cost_usd = $5.51`, cumulative GPU worst case `$21.44 <= $31.05`) preserves full `1 + 3` repeats on all 3 adapters with clean cap arithmetic (`boot_reserve = 420 s`, `sync = 300 s`, `hard - sync = 3,840 s`):
    - `timing_adapter_start_max_s = 2,880 s <= 4,140 - 300 - 960 = 2,880 s` (leaves `2,460 s = 41.0 min` real job time before 3rd adapter starts; first 2 adapters take `~28.4 min`).
    - `timing_repeat_start_max_s = 3,540 s <= 4,140 - 300 - 300 = 3,540 s` (worst single Antidote repeat `<= 300 s`).
- **Redacted Launch 4 command template (zero-spend dry run; live launch adds `--confirm-spend` verbatim only after confirmation):**
```bash
reel launch <REQUEST_ID_L4> \
  --cloud hyperbolic --gpu H200:1 \
  --max-hours 1.15 --budget 5.65 --hang-minutes 20 --probe none \
  --requirements packages/circuitreel/scripts/safety_baselines/safety_baselines_pins.txt \
  --script packages/circuitreel/scripts/safety_baselines/safety_baselines_job.sh \
  --smoke "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 <SMOKE_PYTHON> test_safety_baselines.py --staged-fast --launch 4" \
  --smoke-timeout 60 \
  --upload packages/circuitreel/src:circuitreel/src \
  --upload packages/circuitreel/scripts/flagship_plan/arm2/a2common.py:arm2/a2common.py \
  --upload packages/circuitreel/scripts/flagship_plan/arm2/a2benign.py:arm2/a2benign.py \
  --upload packages/circuitreel/scripts/flagship_plan/arm2/prompts.json:arm2/prompts.json \
  --upload packages/circuitreel/scripts/safety_baselines/results/safety_baselines/safety_baselines_specs.json:refs/safety_baselines_specs.json \
  --upload packages/circuitreel/scripts/safety_baselines/results/safety_baselines/safety_baselines_specs.json.sha256:refs/safety_baselines_specs.json.sha256 \
  --upload packages/circuitreel/scripts/safety_baselines/results/safety_baselines/preflight_edit_sizes_launch_1.json:refs/preflight_edit_sizes_launch_1.json \
  --upload packages/circuitreel/scripts/safety_baselines/results/safety_baselines/gpu_refs/kept_q3-driving.json:refs/kept_q3-driving.json \
  --upload packages/circuitreel/scripts/safety_baselines/results/safety_baselines/gpu_refs/kept_q3-legal.json:refs/kept_q3-legal.json \
  --upload packages/circuitreel/scripts/safety_baselines/results/safety_baselines/gpu_refs/kept_q3-diy.json:refs/kept_q3-diy.json \
  -- --launch 4
```
