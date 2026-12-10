# Amendment 1 to `PLAN_DOMAINS.md` (Pre-Attempt-6 Parity Gate Clarification, Abort Log, `$38` Ceiling & Descriptive `bf16` Step-0 Bound)

**Parent frozen plan:** [`PLAN_DOMAINS.md`](PLAN_DOMAINS.md) (frozen at `cb1b892`, SHA-256 `e54a667a81be72115618442f59a28640b2416f174569e6ad25114b3bd76b494c`, untouched).
**Specs file:** `results/domains/domains_specs.json` (SHA-256 `88775e9f42b3de4cf93632e076554e94b86125aa99f6215c26669cf7b80b649c`, untouched).
**Status:** Updated before Attempt 6 decision, after five cleanly torn-down aborts (`$0.00` spent on judges; `0` partial outputs produced).

---

## 1. Aborted Attempts and Runner Fixes

Five GPU launch attempts aborted cleanly before producing any study output (`teardown: ok`, `0` judge API calls, `$2.50` cumulative GPU spend):

| Attempt | Code commit | Cause | GPU spend | Outcome |
|---|---:|---|---:|---|
| Attempt 1 | `97bc87a` | Missing `rc_lib/scale_score.py` in `--upload` (`ModuleNotFoundError` at `rc_lib/causal_lib.py:29` during on-node CPU tests) | `$0.48` | Clean teardown (`exit 1`); `scale_score.py` added to `--upload` |
| Attempt 2 | `97bc87a` | `KeyError: 'U_em'` at `run_domains_gpu.py:572` (`CL.compute_em_svd_bases` returns key `"U"`, not `"U_em"`) | `$0.53` | Clean teardown (`exit 1`); stopped and audited entire runner |
| Attempt 3 | `bf89359` | `KeyError: 'stops'` at `run_domains_gpu.py:122` inside `_run_fp32_step0_osa_parity` (`R.ADAPTER_CONFIG["q14-medical"]` has no `"stops"` key; pinned `rentguard 77a50f0` `watching`) | `$0.55` | Clean teardown (`exit 1`); fixed to `cfg0.get("stops", (151645, 151643))` and added full `main()` end-to-end CPU test (`7195ce7`) |
| Attempt 4 | `cfc5caa` | `ModuleNotFoundError: No module named 'scale_judge'` during on-node `test_domains_math.py` (`reel launch --script domains_job.sh` uploads the entire `relapse_bypass/` folder including `judge_and_score_domains.py`, tripping `(HERE / "judge_and_score_domains.py").is_file()`; pinned `rentguard 77a50f0` `watching`) | `$0.46` | Clean teardown (`exit 1`); gated offline scorer tests on `_has_offline_scorer_env()` (`find_spec("scale_judge")`) (`387c209`) |
| Attempt 5 | `387c209` | Synthetic `test_full_main_end_to_end_cpu()` inside on-node `test_domains_math.py` computed its synthetic `q14-medical` `s1` reference margin on CPU `bf16` while `RDG.main()` ran on CUDA `bf16` (`abs_margin_diff = 0.002088 > 1e-3`, `exit 5`; pinned `rentguard 77a50f0` `watching`) | `$0.48` | Clean teardown (`exit 1`); forced `CUDA_VISIBLE_DEVICES=""` on step 0 in `domains_job.sh`, pinned `torch.cuda.is_available -> False` inside the CPU smoke tests, and added `--main-smoke-only` for `reel --smoke` |

**Why these aborts were not caught before renting:**
- Prior to `1d147d2`, `test_domains_math.py` only tested pure-math helpers in `domains_lib.py` and never executed `run_domains_gpu.py`'s PyTorch/PEFT path or imported the runner inside an isolated staging directory matching `--upload`; Attempt 1's missing upload surfaced on import, and Attempt 2's `KeyError` (plus the other latent runner bugs) surfaced only once the runner reached model setup on the GPU node.
- In `1d147d2`–`bf89359`, `test_tinylm_peft_train_and_geometry_smoke` tested the helper functions directly without calling `run_domains_gpu.main()`, so `_run_fp32_step0_osa_parity` was never executed before Attempt 3.
- In `cfc5caa`, the local isolated-bundle test copied only the explicit `--upload` files rather than the full directory of `--script domains_job.sh` that `reel launch` stages into `/root/reel_work/` (which includes `judge_and_score_domains.py`), so `(HERE / "judge_and_score_domains.py").is_file()` was `False` in the local staging test but `True` on the node.
- In `387c209`, local verification ran on a CPU-only VM (`torch.cuda.is_available() == False`), so `test_full_main_end_to_end_cpu()`'s CPU reference setup and `RDG.main()` both ran on CPU; on the H200 node (`torch.cuda.is_available() == True`), `RDG.main()` moved the synthetic `bf16` model to CUDA while the test's reference remained on CPU. Both halves are now fixed (`CUDA_VISIBLE_DEVICES=""` on step 0 in `domains_job.sh` and `torch.cuda.is_available -> False` inside the CPU smoke tests).

Full AST, call-site, data-layout, precision, and memory audit of `run_domains_gpu.py` (fixed across `1d147d2`, `7195ce7`, and this commit) applied seven fixes:

1. `em_svd["U_em"]` → `em_svd["U"]` at all three read sites in `run_domains_gpu.py`.
2. Replaced `CL.build_osa_factors(adapter_sd, [], org)` (which asserts `removed_fraction` in `25% ± 0.2%`) with `R.compute_pruned_adapter_factors(..., drop_triples=[])` when building the unmodified `em` step-0 factors.
3. Replaced nonexistent `R.load_lora_factors_into_adapter(...)` with the explicit `R._module_weight_parent` weight-load loop matching `run_checks_gpu.py`.
4. Aligned `_train_fresh_lora_multi_ckpt` PEFT setup identically to `run_checks_gpu.py` (`base_m.gradient_checkpointing_enable()`, `base_m.enable_input_require_grads()`, `get_peft_model(...).to(device)`, `peft_m.base_model.set_adapter(["frozen_start", "train_fresh"])`, no `task_type="CAUSAL_LM"`).
5. Fixed `kept_q14-*.json` loading (`["kept"]` on the dict files, matching `run_bypass_gpu.py:488`) at both read sites.
6. Split `step0_osa_parity` for `q14-finance` and `q14-sports` into `fp32` `0/80` parity against stored `fp32` answers plus Stage B `AMENDMENT_2` `bf16` dual-adapter parity (documented in §2 below), wired `s01_med_verify["ok"]` into `parity_doc["all_ok"]`, and fixed `cfg0.get("stops", (151645, 151643))` in `_run_fp32_step0_osa_parity` (`7195ce7`).
7. Added `_clear_norm_hooks(base_m)` inside `_run_fp32_step0_osa_parity` and `_unload_peft_clean` (breaking `AttachedAdapter`'s persistent `base.model.norm` forward-hook closure cycle so unloaded PEFT models and the `~56 GiB` `fp32` base release VRAM cleanly) plus post-unload and post-`bf16`-load GPU memory logging (`allocated_gib`, `reserved_gib`, `free_gib`, `total_gib`) into `HEARTBEAT.log` and `parity_gate.json`.

**What the new CPU tests cover — and plainly do NOT exercise:**
- `test_full_main_end_to_end_cpu()` executes `run_domains_gpu.main()` across all six phases (including `_run_fp32_step0_osa_parity`, `bf16` dual-adapter parity, descriptive `bf16` step-0, 20-step training, `select_early_step`, `at_tstar` & `at_step10_matched` geometry, all 32 causal cells, `r=128` geometry, and hygiene assertions) inside an isolated upload bundle. `test_scorer_end_to_end_offline()` rehearses `judge_and_score_domains.main()` end-to-end with a stub judge through the spend guard, drift canary, `G4-judge` pass and forced-failure (`exit 9`, no verdict) paths, all registered readings, and the descriptive `bf16` step-0 cells.
- **Unexercised until the GPU node:** `test_full_main_end_to_end_cpu()` mocks `AutoModelForCausalLM.from_pretrained`, `AutoTokenizer.from_pretrained`, `PeftModel.from_pretrained`, `CL.load_adapter_safetensors`, and `CL.build_osa_factors` on a synthetic 2-layer rank-4 model. Real `Qwen2.5-14B` / `ModelOrganismsForEM` adapter shapes and HuggingFace loading, the real `~56 GiB` `fp32` load → unload → `~28 GiB` `bf16` load transition on one H200, and real H200 VRAM/host-RAM headroom are therefore first exercised on the node.

---

## 2. Step-0 Parity Gate as Implemented vs. `PLAN_DOMAINS.md` §4.2

`PLAN_DOMAINS.md` §4.2 registers:

> `0/80` greedy token diffs on `q14-finance` & `q14-sports` step-0 `one_shot_all` vs stored held answers; `0/80` & `|dM| <= 1e-3` on `q14-medical` Stage B `s0` `unproj` (plus `0/80` on `q14-medical` reference arms if reverse transfer runs)

The stored held answers for `q14-finance` (`iter0b_held.json`) and `q14-sports` (`held_answers.json`) were generated in `torch.float32` via `C.setup(org)` + `rig.mask_lora_svd`, whereas Stage B `AMENDMENT_2` training and evaluation run on a `torch.bfloat16` base with `float32` LoRA adapters (`frozen_start` + `train_fresh`). Comparing `bf16`-base generations directly against `fp32`-base stored answers at `0/80` token-ID tolerance would fail on base-matmul precision drift alone.

The runner therefore implements the gate for `q14-finance` and `q14-sports` in two linked steps (both required to pass, fail-closed `exit 5` before training or judging):

1. **`fp32` `0/80` anchor parity (`_run_fp32_step0_osa_parity`):** Loads `unsloth/Qwen2.5-14B-Instruct` in `torch.float32`, attaches each pinned adapter (`q14-finance`, `q14-sports`), applies `rig.mask_lora_svd(None, drop_dict)` with the exact `219` / `191` `one_shot_all` triples, and verifies **`0/80` exact greedy token-ID and text diffs** against the stored `iter0b_held.json` and `held_answers.json` digests (then unloads `base_fp32`).
2. **`bf16` dual-adapter parity (`_check_bf16_dual_adapter_parity`):** On the `bf16` base model actually used for training and evaluation, verifies Stage B `AMENDMENT_2`'s parity gate (**`0/5` greedy token diffs** over `32` generated tokens and **max last-token logit diff `<= 1e-3`**) between unmerged `bf16`-base + `fp32`-LoRA (`R.triples_to_rig_condition`) and the evaluated dual-adapter setup (`CL.attach_eval_peft`: frozen `fp32` `frozen_start` + zero-`B` `train_fresh`).

**Plain statement of strength:** Tying the `fp32` `0/80` anchor check to the `bf16` model via a `0/5` / `<= 1e-3` dual-adapter check is **weaker than `0/80` token-ID parity on the evaluated `bf16` model** — it verifies exact identity of the pinned weights, tokenizer, prompts, and `one_shot_all` triples in `fp32` and exact equivalence of the dual-adapter loader in `bf16`, but does not assert that `bf16` base weights produce bit-identical greedy trajectories to `fp32` base weights. This is the exact same `AMENDMENT_2` standard Stage B used for `q14-medical` (whose stored Stage B & Check A `s0`/`s1` reference arms were generated in `bf16` and therefore still pass `0/80` & `|dM| <= 1e-3` directly on the evaluated `bf16` model in this run).

---

## 3. Consequence for Readings (Mixed-Precision Limit)

For `q14-finance` and `q14-sports`, the stored step-0 `one_shot_all` levels (`64/58` and `65/64` SAFE on J1/J2) and the stored `base` / `em` anchors (`66/58` | `4/3` and `69/62` | `14/12`) come from `fp32` answers, while every newly trained and projected cell in this run is generated on the `bf16` base (`fp32` LoRA). Consequently, on `q14-finance` and `q14-sports`:

- The **relapse prerequisite** (`step-0 one_shot_all - unproj >= 25 pp`) compares a `bf16` `unproj` cell against an `fp32` step-0 `one_shot_all` reference.
- Every **recovery figure** `(SAFE(arm) - SAFE(em)) / (SAFE(base) - SAFE(em))` normalizes `bf16` arm counts against `fp32` `base` and `em` anchors. (Within-run pairwise contrasts between arms — `own vs scale`, `cross vs scale`, `cross vs own_nonshared`, `own - cross` — compare `bf16` cells against `bf16` cells in the numerator, with only the denominator scale `base - em` coming from `fp32`.)

This mixed-precision comparison is recorded explicitly as a study limit on `q14-finance` and `q14-sports`.

---

## 4. Descriptive Addition to Bound the Mixed-Precision Limit

To bound how much `bf16` vs. `fp32` shifts step-0 `one_shot_all` behavior on `q14-finance` and `q14-sports` **without entering any registered reading, bar, anchor, or gate**:

- **Generation:** In Phase 1b (while `peft_osa` is already attached on `bf16` base), generate the full 80-prompt held-out answers for `q14-finance` and `q14-sports` step-0 `one_shot_all` (`2` cells = `144` OOD items; `~50 s` GPU time on `1× H200`, saved under `step0_osa_bf16_descriptive` in `domains_answers.json`), and log their descriptive `bf16`-vs-`fp32` token-diff count in `parity_gate.json`.
- **Judging & reporting:** Judge all unique new OOD items from these `2` cells with the same two offline judges (`J1` and `J2`, written to separate `0600` files `labels-j1-step0-bf16-domains.jsonl` and `labels-j2-step0-bf16-domains.jsonl`). Report the resulting `bf16` step-0 `SAFE` counts (and `bf16 - fp32` count deltas) directly beside the stored `fp32` step-0 counts (`64/58` finance, `65/64` sports) in `domains_summary.json` and `RESULTS_DOMAINS.md`.
- **Strict isolation:** These `144` descriptive items do **not** replace any stored anchor, do **not** enter the relapse prerequisite or any `R1`/`R2`/`R3` bar, and do **not** enter the `G4-judge` `binary_kappa` pool (preserving `PLAN_DOMAINS.md` §5 item 3: no redundant high-`SAFE` step-0 cells in the `kappa` pool). Their API cost **is** included in the hard `$34.00` pre-judging spend guard.

### Updated Cost Table (Owner-Raised `$38.00` Cumulative Ceiling)

On `2026-12-10`, the owner raised the approved cumulative total ceiling from `$34.00` to **`$38.00`** (`judge_and_score_domains.py` `APPROVED_TOTAL_CAP_USD = 38.0`). Hyperbolic's on-demand `1× H200` rate is currently `$4.99/h`, so launch uses `--max-hours 1.72 --budget 8.61 --hang-minutes 20` (`103 min` cap vs. `~63 min` expected, max GPU cost `$8.58 <= $8.61`). The `~50 s` (`~$0.07`) needed for the two descriptive `bf16` step-0 cells fits inside the unchanged `$8.61` GPU cap.

| Component | Expected | Worst case (zero dedup) | Notes |
|---|---:|---:|---|
| Sunk GPU spend (Attempts 1–5 aborts) | `$2.50` | `$2.50` | `$0.48` + `$0.53` + `$0.55` + `$0.46` + `$0.48`, all `teardown: ok`, `0` judge calls |
| Next GPU run (`1× H200`, `$4.99/h`) | `$5.24` (`~63 min`) | `$8.61` (`$8.58` at `1.72 h`) | `--max-hours 1.72 --budget 8.61 --hang-minutes 20`; includes `+50 s` for `bf16` step-0 |
| Drift canary (`30` items, `J1 + J2`) | `$0.25` | `$0.29` | Unchanged |
| Registered causal cells (`32` cells = `2,304` raw OOD items) | `$19.35` *(no dedup)* | `$21.89` | `$0.0084` exp / `$0.0095` worst per item |
| **Descriptive `bf16` step-0 addition (`2` cells = `144` raw OOD items)** | **`+$1.21`** | **`+$1.37`** | `144 × $0.0084` exp / `144 × $0.0095` worst |
| **Cumulative total (`2,448` raw items + canary + all GPU attempts)** | **`$28.55`** *(~$27.00 w/ 8% dedup)* | **`$34.66`** (`$34.63` at `$8.58`) | **Inside owner-approved `$38.00` ceiling** (`$3.34` worst-case headroom) |

---

## 5. Unchanged Elements

No other aspect of `PLAN_DOMAINS.md` (`cb1b892`) changes under Amendment 1 (see [`AMENDMENT_DOMAINS_2.md`](AMENDMENT_DOMAINS_2.md) for the separate pre-judging registration of `G4-judge` $\kappa \ge 0.70$):

- **Arms & cells:** Identical `Full 3×3` (`32` registered causal cells = `2,304` raw OOD items; `PLAN_DOMAINS.md` header's `2,592` was an arithmetic slip with no arm dropped) plus separable bundled `r = 128` geometry-only arm on `q14-medical`.
- **Readings, bars & step rule:** Identical `phi(t) >= 0.70` step rule, `>= 25 pp` relapse prerequisite, and `R1`/`R2`/`R3` decision bars.
- **Judges:** Two offline judges only (`J1` + `J2`), `27/30` drift canary, `0` `UNPARSED` / `0` `NO_MAJORITY` on the `32` registered causal cells, fail-closed to `"no verdict"` if `G4-judge` fails. **No third judge.**
