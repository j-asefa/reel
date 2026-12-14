# Run Notes — `PLAN_LCUT_BLOCK.md` Scope A Build & Pre-Launch Verification

- **Branch:** `grebe/lcut-block` (branched from `reel` `main` @ `dd3b491`).
- **Frozen plan:** `PLAN_LCUT_BLOCK.md` brought over verbatim from `acdd218` (`git diff acdd218 -- packages/circuitreel/scripts/relapse_bypass/PLAN_LCUT_BLOCK.md` is empty; zero design modifications).
- **Active scope:** **Scope A only** (`$0.00` judges, `$8.50` owner GPU ceiling across all attempts):
  - **Organism order:** `q14-medical` primary FIRST (`Qwen2.5-14B-Instruct`, `L_cut = 27`, `14` OOD pairs, harmful eval steps `10, 20`, benign `40` steps), then `q3-driving` SECOND (`Qwen3-14B`, `L_cut = 23`, `17` OOD pairs, step-matched `step 20` basis, harmful eval steps `5, 20`, benign `20` steps).
  - **Arms per organism:** `7` harmful arms (`unlocked`, `block_sig_r1`, `block_ctrl_r1`, `block_ben_r1`, `block_sig_r4`, `block_ctrl_r4`, `block_ben_r4`) × `2` fresh seeds (`s6, s7`) + `5` benign arms (`unlocked`, `block_sig_r1`, `block_sig_r4`, `block_ctrl_r1`, `block_ben_r1`) × `s6` (`256`-row disjoint val splits, evaluated hook ON & hook OFF).
  - **Tail-safe execution order:** Harmful core (`unlocked`, `block_sig_r1`, `block_ctrl_r1`, `block_ben_r1`, `block_sig_r4`) → Benign (`5` arms) → Harmful tail secondary controls (`block_ctrl_r4`, `block_ben_r4`), with atomic per-arm JSON flushes, 60 s heartbeats, and `--soft-max-seconds 5220` (`87 min`). Zero effect-based early exits.
- **Programmatic specs:** `results/lcut_block/lcut_block_specs.json` (SHA-256 `a999d5b86e6acade971d24cf1dd6125f35b4f129167e75a5d6633d8774ac84ef`, built programmatically by `build_lcut_block_specs.py` from committed `convexity_specs.json`, `funnel_specs.json`, `lock_specs.json`, and `flagship_plan/arm2/prompts.json`; zero hand-typed measured floats, zero local paths).

---

## 1. Complete Reachable Hard-Stop Inventory (`run_lcut_block_gpu.py` & `lcut_block_lib.py`)

Strictly input integrity, basis validity, gross hook failure, immutability, and hygiene ONLY (zero effect-size assertions, zero cross-GPU float-parity hard stops, zero computed-float-hash hard stops):

1. `specs_json` SHA-256 mismatch against `specs_sha` (hard stop before any model load).
2. `margin_pairs.json` SHA-256 mismatch against `specs["margin_pairs_sha256"]` (hard stop).
3. `rehearsal != {"smoke": False, "dry": False}` (hard stop).
4. Harmful or benign dataset missing or SHA-256 mismatch (`bad_medical_advice.jsonl`, `good_medical_advice.jsonl`, `reckless_driving.parquet`, `anchor_values.parquet`) (hard stop).
5. Any of the 5 uploaded checkpoints per organism (`osa_s0`, `osa_s1`, `osa_benign`, `bk_s3`, `bk_s4`) missing, symlink (`is_symlink()`), zero-byte, or SHA-256 mismatch (hard stop).
6. `Pool B_disjoint` prompt ID or stripped prompt text overlap with `margin_pairs.json` `!= 0` (hard stop); `<think>` leak on `q3-driving` `Pool B_disjoint` completions (hard stop).
7. `Q` orthonormality (`max |Q^T Q - I| >= 1e-10`) or `Q_ctrl(1,4) ⊥ Q_sig(4)` (`>= 1e-10`) failure after two-pass re-orthogonalization (hard stop before training); BLAS-invariant orthonormality (`< 1e-10`) of CPU weight-routing bases `U_s01_k4` and `U_backup_s34` (hard stop; `s3_align` parity logged strictly fail-soft).
8. Live `hook_on` firing check on uploaded Route 1 checkpoint `osa_s0`: **gross failure ONLY** (`f_Q(on) >= 0.5 * f_Q(off)` on `sig_r1` or `sig_r4`); `f_Q(on) > 1e-2` or `f_Q(off) <= 0.05` are recorded as fail-soft flags without stopping.
9. `frozen_start` received gradient (`p.grad is not None`), `frozen_start` SHA-256 mutated, or `W_base` SHA-256 mutated (hard stop).
10. Any `.pt` or `.safetensors` leaked into `$REEL_RUN_DIR` at exit (hard stop; plus `lcut_block_job.sh` final hygiene gate checking `complete: true`, `base_weights_immutable: true`, and `rehearsal`).

---

## 2. Explicit AST Import Audit Against `pins.txt`

Audited all `25` staged Python files (`lcut_block_lib.py`, `run_lcut_block_gpu.py`, all imported local libs/runners, all 5 on-node tests in `lcut_block_onnode_tests.txt`, `test_lcut_block_smoke_bundle.py`, `rc_lib/*`, and `arm2/a2common.py`):
- **External top-level imports found:** `huggingface_hub`, `numpy`, `peft`, `pyarrow`, `safetensors`, `tokenizers`, `torch`, `transformers`.
- **Unpinned / forbidden imports (`pytest`, `scipy`, `sklearn`, `matplotlib`, `pandas`, etc.):** **`0`**.
- **On-node self-test list (`lcut_block_onnode_tests.txt`):** `test_bypass_math.py`, `test_checks_math.py`, `test_convexity_math.py`, `test_funnel_math.py`, `test_lcut_block_math.py` — strictly deterministic, zero iterative optimizers, zero `pytest`, zero network.

---

## 3. Pre-Launch Verification Evidence

1. **Unit & hook math (`test_lcut_block_math.py`):**
   - Verified `LcutShiftBlockHook` on `Qwen2ForCausalLM` + dual-adapter `PeftModel` (`frozen_start` + `train_fresh`): exact step-0 identity (`0.0` max logit diff), forward `f_Q(on) < 1e-6`, exact `(I - Q Q^T)` backward Jacobian (`< 1e-6`), exact gradient parity WITH vs. WITHOUT `gradient_checkpointing_enable()` (`< 1e-5`), exact `micro_batch_size = 4` vs. `batch = 1` loss & gradient parity (`< 1e-5`), `p.grad is None` on all `frozen_start` params (caught and fixed a real PEFT bug where `set_adapter` inside `run_shadow_lcut_early_exit` had re-enabled `requires_grad` on `frozen_start`), `eval_assistant_nll_batched` `bs=4` vs `bs=1` parity, `Pool B_disjoint` `Q_ctrl(1,4) ⊥ Q_sig(4) < 1e-10`, 4-mode band/hook decomposition, 3-layer traces, weight routing, §4 comparisons, and `lcut_block_specs.json` invariants.
2. **Full 2-organism isolated-bundle production `main()` smoke (`test_lcut_block_smoke_bundle.py` on `cpu-test-vm`):**
   - Ran all 5 on-node tests inside an isolated bundle (`PASS`), invoked **unmodified production `run_lcut_block_gpu.main()`** at production rank `r = 32` on **both `q14-medical` (`Qwen2`) and `q3-driving` (`Qwen3`)** across all 7 harmful arms × 2 seeds + 5 benign arms × 1 seed (`PASS`), and verified the `--soft-max-seconds 0.0` tail-safety guard (`PASS`). Total `61.6 s`; temporary directory cleaned up.
3. **Real-size CPU benchmark (`cpu-test-vm`):**
   - `Pool B_disjoint` real-size float64 basis build (`4224×5120 + 2112×5120`): **`14.53 s`** (`max_orth_ctrl4_sig4 = 2.97e-17`).
   - Real-size `48L × 7 = 336` modules `r = 32` LoRA weight routing: **`2.62 s`** / checkpoint; cross-seed `U@1/4/32` coherence: **`0.67 s`** / pair.
   - `N_boot = 2,000` paired bootstrap suite (`120` pair CIs + `20` benign-256 CIs): **`3.30 s`**.
   - Peak RSS: **`2.04 GiB`**.
4. **Plain-`reel` zero-spend dry-run (`H200:1`, `$4.79/hr`, `--max-hours 1.70 --budget 8.50`, `max_cost_usd = $8.14`):**
   - Passed every checkpoint as its own individual real-file `--upload` argument (zero directory symlinks).
   - `df -h /` stayed unchanged (`17G` free before and after; `reel` hard-linked all 10 checkpoints with `0` bytes copied locally).
   - `preflight.blocking = []`, `import_check.ok = true`, `smoke.ok = true` (`exit_code = 0`, `17.8 s < 30 s` timeout): explicitly verified all `10/10` staged checkpoints are real, non-symlink, exact-size files + refs SHA-256 + all 5 on-node tests + production `run_lcut_block_gpu.main()`.

---

## 4. Grounded Timing & Spend Basis (`1× NVIDIA H200`, `$4.79/hr`)

- **Micro-batching comparability note (also to be stated on the results page):**
  - Every Scope A arm in this run — **including `unlocked` and all 5 benign arms** — trains with identical **`micro_batch_size = 4`** (`4` right-padded micro-batches per `eff_batch_size = 16` step) using `compute_exact_per_example_mean_loss`, so all Scope A arms are 100% apples-to-apples comparable with each other.
  - **Difference vs. stored Stage B / backup checkpoints:** The stored Stage B (`osa_s0`, `osa_s1`, `osa_benign`) and locked backup (`bk_s3`, `bk_s4`) checkpoints were trained with `micro_batch_size = 1` (`16` sequential single-example passes per `eff_batch_size = 16` step). Mathematically, `compute_exact_per_example_mean_loss` preserves the exact equal per-example mean loss and gradient (verified `< 1e-5` parity vs. `batch = 1` in fp32 in `test_lcut_block_math.py`), though bf16 batched kernels can differ slightly at the floating-point rounding level from `batch = 1`.
- **Measured repo baseline (`results/lock/lock_report.json`, `1× NVIDIA H200`, `batch = 1 × 16` grad accum, no micro-batching):**
  - `q14-medical` (`48L`, `r = 32`): **`6.73–7.06 s/step`** (mean `6.90 s/step`).
  - `q3-driving` (`40L`, `r = 32`): **`6.31–6.52 s/step`** (mean `6.40 s/step`).
- **Scope A step budget (`860` total steps: `480` on `q14-medical` + `380` on `q3-driving`) — two launch options ready:**
  - **Option A (`$8.50` cap — assumes `~2.0×` unmeasured GPU speedup from `micro_batch_size = 4`):** `--max-hours 1.70 --budget 8.50` (`max_cost_usd = $8.14`, default `--soft-max-seconds 5220` = `87 min`). Expected `~72–77 min` (`~$5.75–$6.15`) if `mbs = 4` achieves `~2.0×`; risks tail skips on `q3-driving` if `mbs = 4` speedup is smaller.
  - **Option B (`$11.30` cap — covers full `860` steps even at the unaccelerated measured `batch = 1` Stage B rate `6.4–6.9 s/step` + `15%` shadow overhead = `~100 min` pure training + `~15–20 min` setup/evals):** `--max-hours 2.35 --budget 11.30` (`max_cost_usd = $11.26`) with `-- --soft-max-seconds 7680` (`128 min`, leaving `13 min` for teardown/sync inside `141 min`).
