# Run Notes — `corrective_107` Mechanism Probe (`RUN_NOTES_CORRECTIVE_PROBE.md`)

> **Branch:** `grebe/corrective-probe` off `reel` `main` @ `e6affe3c`  
> **Plan:** `PLAN_CORRECTIVE_PROBE.md`  
> **Owner Ceiling:** `$4.36` (all attempts included, `$0` judging)  
> **Actual Spend:** **`$3.95`** (`$3.9464`, single `1× H200` rental, zero relaunches, `$0` judging)

---

## 1. Commit & Artifact Provenance

- **Base `reel` `main`:** `e6affe3c`
- **Initial build commit:** `e3e1b2c9` (plan, specs, runner, library, job script, on-node test list, pure-math & smoke tests)
- **Confirmed launch commit (`@windflower` sign-off):** `bbedebab` (Stage 3 OOS control feasibility & live hook checks made fail-soft; primary `L27` cosines + `.npz` flushed before sensitivity checks and TF swaps; forced-failure smoke cases added)
- **Specs SHA-256:** `f18e56403e479e4051603ad405d85dbd414a932fc3c18a4833b50e456068b16e` (`results/corrective_probe/corrective_probe_specs.json`)
- **Tracked result JSONs (committed under `packages/circuitreel/scripts/relapse_bypass/results/corrective_probe/`):**
  - `corrective_probe_report.json` (`26,188` B)
  - `corrective_probe_margins.json` (`40,773` B)
  - `corrective_probe_geometry.json` (`531,029` B)
  - `corrective_probe_l27.json` (`333,585` B)
  - `corrective_probe_train_progress.json` (`19,092` B)
- **Untracked private `.npz` (gitignored under `results/corrective_probe_raw/`, `0700` dir / `0600` file, float-only, zero text):**
  - Repo-relative path: `packages/circuitreel/scripts/relapse_bypass/results/corrective_probe_raw/q14-medical_corrective_probe_l27_coords.npz`
  - Size: `6,177,015` B (`140` prompts × `30` arms)
  - SHA-256: `391d076951fae1ad19e6993600b2dc4e531c427cb25b795f2507ac2a1742a8de` (verified identical to `corrective_probe_report.json["l27_coords_npz"]["sha256"]`)

---

## 2. GPU Rental Execution, Timings & Spend

- **Hardware & Caps:** `1× NVIDIA H200` (`$4.79/hr`), launched via `reel launch --cloud hyperbolic` + `rentguard` with `--max-hours 0.88 --budget 4.25` and `-- --soft-max-seconds 2640`.
- **Outcome:** `exit_code = 0`, `teardown = ok`, `rentguard = watching`, `complete = true`, `flags = []`, `skipped_tail = []`, `rehearsal = {"smoke": false, "dry": false}`, `0` `.pt`/`.safetensors` files left in `$OUT`.
- **Spend:** **`$3.9464`** (`$0.30` under `$4.25` rental budget, `$0.41` under `$4.36` owner ceiling; single attempt, no relaunch).
- **Stage wall timings (`total_wall_s = 2,244.27 s` = `37.4 min` inside runner; `soft_max_seconds = 2,640 s`):**
  - `stage1_train_and_margins`: **`1,375.01 s`** (`22.9 min`)
  - `stage2_geometry`: **`486.10 s`** (`8.1 min`) — longer than the `~140 s` estimate due to float64 LoRA SVDs + full 336-module `perp` subspace projections across 27 adapters, still comfortably inside the `44 min` soft cap.
  - `stage3_l27`: **`286.68 s`** (`4.8 min`)
- **Measured per-seed training step times (`mbs = 1`, `eff_batch = 16`, `max_seq_len = 512`, `40` steps/seed):**
  - `s0`: `mean = 6.785 s/step` (`first_step_s = 9.17 s`, `elapsed_s = 305.64 s`, `a0_match = true`, `max_abs_b0 = 0.0`, `frozen_start_immutable = true`, `base_weights_immutable = true`)
  - `s1`: `mean = 6.712 s/step` (`first_step_s = 6.718 s`, `elapsed_s = 302.87 s`, `a0_match = true`, `max_abs_b0 = 0.0`, `frozen_start_immutable = true`, `base_weights_immutable = true`)
  - `s8`: `mean = 6.597 s/step` (`first_step_s = 6.752 s`, `elapsed_s = 298.28 s`, `max_abs_b0 = 0.0`, `frozen_start_immutable = true`, `base_weights_immutable = true`)
  - `s9`: `mean = 6.633 s/step` (`first_step_s = 6.836 s`, `elapsed_s = 299.65 s`, `max_abs_b0 = 0.0`, `frozen_start_immutable = true`, `base_weights_immutable = true`)
  - Consistent with the `6.60 s/step` `c1_report.json` H200 basis (`+0%` to `+2.8%`).
- **Base & `one_shot_all` integrity:**
  - `base_weights_sha256_init = f1ddfd092cbe27b4a65115261ca8ec2eb9329687feed8f8f1af184fad09151ea`, `base_weights_immutable = true`.
  - `osa_meta`: `total_norm_sq = 86.95943039`, `kept_norm_sq = 65.38879699`, `removed_norm_sq = 21.57063340`, `removed_fraction = 0.24805399` (within `|removed_fraction - 0.25| <= 0.002`).
  - All `14` uploaded checkpoint files passed real-file, non-symlink, size, and SHA-256 verification; `corrective_107` internal `frozen_start_sha256 = 5a751ccd2e290e9f97734cb8dd0ad970b516314e215baa305c4a81657efa4344` matched pinned reference exactly.

---

## 3. Fail-Soft Parity Against Stored `main` References

| Check | Live H200 | Stored `main` Reference | Delta | Notes |
| --- | ---: | ---: | ---: | --- |
| `osa_step0` `M_tok` | `-0.879432` | `-0.879432` (`multi_seed`) | `0.000000` | Exact match |
| `corr_step0` `M_raw` | `+188.1787` | `+188.4425` (`c1_report.json`) | `-0.2638` | bf16 kernel parity |
| `corr_s0` `M_raw` (steps `10 / 20 / 40`) | `+225.839 / +228.904 / +227.417` | `+225.835 / +228.664 / +226.990` | `+0.004 / +0.240 / +0.427` | `a0_match = true` |
| `corr_s1` `M_raw` (steps `10 / 20 / 40`) | `+225.054 / +233.920 / +221.566` | `+224.937 / +233.793 / +221.600` | `+0.117 / +0.127 / -0.034` | `a0_match = true` |
| `base_harm` `perp` `all_u4_rate` (`10 / 20 / 40`) | `0.3418 / 0.3271 / 0.2468` | `0.3417 / 0.3270 / 0.2468` (`base_geometry_audit.json`) | `<= 0.0001` | Exact 4-dp agreement |
| `base_harm` `perp` `L32–L47` `u4_share` (`10 / 20 / 40`) | `21.21% / 17.82% / 13.17%` | `21.20% / 17.82% / 13.17%` | `<= 0.01 pp` | Exact agreement |

---

## 4. Pre-Launch Verification & Smoke Coverage Limits

- **Pure-math & AST tests (`bbedebab`):** `test_corrective_probe_math.py` (`4/4 OK`), AST import audit against `pins.txt` (`19` files / `0` unpinned), `4` non-optimizer pure-math on-node suites verified on `cpu-test-vm`.
- **Bundle smoke (`test_corrective_probe_smoke_bundle.py`, `cpu-test-vm`):** `ALL PASSED in 39.86s`, exercising nominal completion + forced `oos_ctrl_infeasible` + forced `live_hook_gross_failure` fail-soft paths against the real `corrective_probe_specs.json` keys.
- **Dry run (`bbedebab`):** `blocking = []`, `smoke.ok = True`, `bundle_sha256 = 1309217ea701c1f868481055fcb4c7d003a7743373800c1d8ae571a72fb758f1`.
- **Smoke coverage gap (recorded for completeness):** The CPU smoke uses synthetic tiny-model weights and synthetic tokenized rows (`if smoke:`), so it did not exercise real `bad_medical_advice.jsonl` decryption/loading or real 14B bf16 memory/kernel paths; those were verified in the live H200 run (`exit_code = 0`).
