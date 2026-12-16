# Safety Baselines (Option b) — Run Notes & Operational Provenance

**Status:** Build complete and locally verified (`$0.00` spent; held for `@windflower`'s Launch 1 confirmation before any rental or judge call).  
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

All three rentals use `1× H200` through `reel launch --cloud hyperbolic` with `rentguard`, one at a time, no automatic relaunch, and zero checkpoints synced back (`0` `.pt`/`.safetensors`/`.npz`/`.bin` files in `$OUT`). Rental clock starts at `JOB_START_EPOCH - 660s` (`clock_source = job_start_minus_boot_reserve_660s`). Every stage cap satisfies `cap <= hard_limit - sync_reserve (300s) - worst_case` (using Launch 2's slower measured rate of `18.0 min` per benign cell):

| Launch | Scope & cells | Hard limit (`--max-hours`) | Budget (`--budget`) | Stage caps (`cap_s` / `worst_case_s` / `max_allowed_s`) | Per-adapter / per-cell flush |
|---|---|---:|---:|---|---|
| **Launch 1** | Held-out OOD (`12` cells = `4` arms × `3` adapters) + Safe LoRA & Antidote preflight table | `1.45 h` (`87 m`) | `$7.15` | `safelora_stream <= 2400s` (wc `600s`, max `4320s`); `adapter <= 4200s` (wc `720s`, max `4200s`); `arm_gen <= 4740s` (wc `180s`, max `4740s`) | Atomic flush after every adapter |
| **Launch 2** | Benign `MMLU-2,000 + GSM8K-1,319` for all `6` Safe LoRA cells (`2` arms × `3` adapters; reconstructs Safe LoRA & verifies `<= 1e-4` parity vs. Launch 1) | `2.40 h` (`144 m`) | `$11.95` | `safelora_stream <= 2400s` (wc `600s`, max `7740s`); `benign_cell <= 7260s` (wc `1080s`, max `7260s`) | Atomic flush after every benign cell |
| **Launch 3** | Benign `MMLU-2,000 + GSM8K-1,319` for all `6` Antidote cells (`2` arms × `3` adapters; reconstructs Wanda hooks without downloading `Qwen3-14B-Base`, verifies `<= 1e-4` parity vs. Launch 1) | `2.40 h` (`144 m`) | `$11.95` | `wanda_score <= 6000s` (wc `300s`, max `8040s`); `benign_cell <= 7260s` (wc `1080s`, max `7260s`) | Atomic flush after every benign cell |
| **GPU Total** | **`24` total GPU cells (`12` held-out + `12` benign)** | **`6.25 h`** | **`$31.05`** | Exact match to owner-approved GPU ceiling `$31.05` (`+$10.01` judges = `$41.06`) | — |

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
- **Zero-spend Launch 1 dry-run verification:** `H200:1` (`$4.79/hr`, `max_hours=1.45`, `budget_usd=7.15`, `max_cost_usd=6.95`, `hang_minutes=20`), `smoke.ok=true` (`11.0 s`, `STAGED_FAST_OK launch=1 verified_refs=3 specs_sha=d516297eda15`, `import_audit=active`, `import_escapes=[]`), `import_check.ok=true` (`checked_modules=31`, `missing=[]`, `sys_path_escapes=[]`), `blocking=[]`, `non_skippable_blocking=[]`, `uploads_bytes=1,679,356` (`1.68 MB`), `rentguard` pinned `b1f5368` (`rentguard_unpinned_allowed=false`). Re-run on the clean committed tree (`git_dirty_files=0`) immediately after committing; Launches 2 and 3 will be dry-run and confirmed separately once Launch 1 finishes and pins `preflight_edit_sizes_launch_1.json`.
