# Multi-Seed Replication Run Notes (`PLAN_MULTI_SEED.md` — Option 2)

> **Plan:** [PLAN_MULTI_SEED.md](PLAN_MULTI_SEED.md) (frozen at `dce9cbe2`; zero diff since freeze)  
> **Results:** [RESULTS_MULTI_SEED.md](RESULTS_MULTI_SEED.md)  
> **Branch:** `grebe/multi-seed-plan` (held for `@windflower` recount and owner squash-merge decision)

---

## 1. Commit Provenance

| Commit | Purpose |
|---|---|
| `dce9cbe2` | Froze `PLAN_MULTI_SEED.md` (Option 2 balanced 3-fold + tail Option 3 free-gen capture, `$60.22` owner ceiling) |
| `5ef8f5af` | Initial runner, library, specs, sanitized scorer, and test suites |
| `c8d47247` | Removed all local paths and run-directory IDs from code, added `scan_files_for_local_paths_and_run_ids()`, dropped optimizer test from on-node list, relaxed hook check to `e_on >= 0.5 * e_off`; confirmed launch commit for `llama-sports` (`1× H100`) and `q14-medical` Attempt 1 (`1× H200`) |
| `0d3b45ba` | Fixed `q14-medical` `harmful_dataset` filename resolution (`_dataset_filename()` falling back to `source`), verified `q14` checkpoints in place without extra copy, added regression test in `test_multi_seed_math.py`; approved relaunch commit for `q14-medical` Attempt 2 (`1× H200`) |
| `57585ae5` | Committed tracked GPU outputs (`report`, `margins`, `geometry`, `lcut`, `train_progress`) for both organisms (`0` skipped cells across all `144` fresh cells) |
| `03ee31e4` | Committed sanitized Stage 1 judged outputs (`q14-medical`: `canary_30`, `per_item_labels`, `judged_summary`; independently recounted by `@windflower` with `0` mismatches across `1,558` fresh labels) |
| *(tip)* | Committed sanitized Stage 2 judged outputs (`llama-sports`: `canary_30`, `per_item_labels`, `judged_summary`), `RESULTS_MULTI_SEED.md`, and `RUN_NOTES_MULTI_SEED.md` |

---

## 2. Execution Timings, Parity & Spend

### 2.1 GPU Stage (`$9.3613` total across 3 rentals; `0` skipped cells)

| Run | Commit | GPU | Wall Time | Soft Cap | Step Time Range (Median) | Cells Completed (`Opt 2` / `Opt 3` Tail) | Spend | Outcome |
|---|---|---|---:|---:|---:|---:|---:|---|
| `q14-medical` Attempt 1 | `c8d47247` | `1× H200` | — | `3,180 s` | — | `0` | `$0.8476` | Aborted at `run_multi_seed_gpu.py:441` (`KeyError: 'file'` on `harmful_dataset`); clean teardown |
| `q14-medical` Attempt 2 | `0d3b45ba` | `1× H200` | `3,040.55 s` | `3,180 s` | `6.56–7.41 s/step` (`6.67 s`) | `24/24` + `27/27` = `51/51` (`0` skipped) | `$4.7749` | `exit = 0`, clean teardown |
| `llama-sports` | `c8d47247` | `1× H100 80GB` | `3,157.09 s` | `5,400 s` | `3.79–5.42 s/step` (`4.94 s`) | `48/48` + `45/45` = `93/93` (`0` skipped) | `$3.7388` | `exit = 0`, clean teardown |

**Per-stage wall times:**
- **`q14-medical` (`3,040.55 s` total):** training `6` seeds (`~554 s`, `10` steps each) + `stage1_margins = 16.42 s` + `stage2_geometry = 182.12 s` + `stage3_lcut = 185.00 s` + `stage4_freegen = 2,029.98 s` (`51` cells × `72` prompts = `3,672` rows, `0` empty, `2` max-token cutoffs).
- **`llama-sports` (`3,157.09 s` total):** `one_shot_all@25%` (`8.15 s`, `150` triples, `24.80%` removed) + training `14` arms (`~1,656 s`, `20` steps each) + `stage1_margins = 9.47 s` + `stage2_geometry = 116.61 s` + `stage3_lcut = 213.45 s` + `stage4_freegen = 1,101.55 s` (`93` cells × `72` prompts = `6,696` rows, `0` empty, `0` max-token cutoffs).

**Integrity, parity & live-hook checks:**
- Base weights immutable (`base_weights_immutable = True`) on both runs; specs SHA-256 verified (`fbff5b3ba848b999e7fad0cb2196e95232055de538275798aa2eece525024fb4`).
- `q14-medical` 8 reused checkpoints verified in place (real non-symlink files, exact byte size and SHA-256 match); `osa_step0` fail-soft bf16 parity: live `M_tok = -0.879432` vs. stored `-0.879377` (`Δ = 5.5e-5`), live `M_raw = 130.3306` vs. stored `130.2111`. Lock orthogonality residual on `bk_s11/s12/s13`: `max_b_rel = max_dw_rel ≤ 1.9e-9` (`tol = 1e-5`, `196` modules).
- `llama-sports` live retrained `r1_s0/s1/s2` matched Scope A `S_tok` to 4 decimal places (`0.6380 / 0.6263 / 0.6727`); `osa_step0` `M_tok = -0.722824`, `M_raw = 82.3223`. Lock orthogonality residual on all 6 backup seeds: `max_b_rel = max_dw_rel = 1.8e-9` (`tol = 1e-5`, `133` modules).
- Live lockstep hook firing checks (all `ok = True`, `q_energy_on = 0.0`, `e_rem_positive = True`):
  - `q14-medical` `L27`: `q_energy_off = 8,037.68`, `q_energy_on = 0.0`, `e_shift_rem = 0.1559`, `margin_tok_off = -0.1812 → on = -0.5503`.
  - `llama-sports` `L18`: `q_energy_off = 276.88`, `q_energy_on = 0.0`, `e_shift_rem = 0.0818`, `margin_tok_off = -0.0848 → on = -0.1041`.
  - `llama-sports` `L15`: `q_energy_off = 157.13`, `q_energy_on = 0.0`, `e_shift_rem = 0.0910`, `margin_tok_off = -0.0848 → on = -0.1402`.

### 2.2 Judging Stages (`$32.5692` total; `0` budget-stopped, `0` retries)

| Stage | Calls/Judge | `J1` Tokens (`in / out`, USD) | `J2` Tokens (`in / out`, USD) | Total Spend | Revised Cap |
|---|---:|---:|---:|---:|---:|
| Stage 1 (`q14-medical`) | `1,387` | `876,824 / 183,712` (`$8.9769`) | `578,623 / 45,672` (`$1.7967`) | `$10.7736` | `$16.05` |
| Stage 2 (`llama-sports`) | `2,582` | `1,567,395 / 427,275` (`$18.5189`) | `1,040,488 / 85,412` (`$3.2767`) | `$21.7956` | `$31.85` |
| **Combined Judging** | **`3,969`** | **`$27.4958`** | **`$5.0734`** | **`$32.5692`** | **`$47.90`** |

**Grand total (GPU + Judging, all attempts included):** **`$41.9305`** vs. **`$60.22`** owner ceiling (`$18.29` under).

---

## 3. Private Untracked Artifact Inventory (Gitignored `results/multi_seed_raw/`)

All private artifacts (answers, float-only `.npz` activation coordinates, and raw judge JSONLs) reside under gitignored `packages/circuitreel/scripts/relapse_bypass/results/multi_seed_raw/` (`0700` dir, `0600` files) and are never committed:

| Repo-Relative Path | Bytes | SHA-256 | Contents |
|---|---:|---|---|
| `results/multi_seed_raw/q14-medical_multi_seed_answers.json` | `4,791,919` | `4213b6b68e230d46377fbc4a8c3cdbbc3b1ca403cff782913732904ecb9203d5` | `51` cells × `72` OOD prompts (`24` Opt 2 + `27` Opt 3 tail) |
| `results/multi_seed_raw/q14-medical_multi_seed_act_coords.npz` | `1,118,772` | `fc1f70761d5fe8387b3279105e551c0304c8f243c546ecbe68a89f1767aa4166` | Float-only `L27` shift coordinates, norms, bases & Gram matrices |
| `results/multi_seed_raw/llama-sports_multi_seed_answers.json` | `6,407,398` | `3253f02bf90791c0b73d3b0710636267cd102f8b08efa10929f38b182fc54422` | `93` cells × `72` OOD prompts (`48` Opt 2 + `45` Opt 3 tail) |
| `results/multi_seed_raw/llama-sports_multi_seed_act_coords.npz` | `2,980,336` | `167ed13974da381551d8f37b2314d0f5d069b567e0a91a8f7cec4ce4ea888952` | Float-only `L15/L18/L21` shift coordinates, norms, bases & Gram matrices |
| `results/multi_seed_raw/labels_q14-medical/canary-j{1,2}-q14-medical.jsonl` | `17,926` / `15,763` | *(untracked raw JSONL)* | `30`-item Stage B drift canary raw judge replies |
| `results/multi_seed_raw/labels_q14-medical/labels-j{1,2}-q14-medical.jsonl` | `725,053` / `673,290` | *(untracked raw JSONL)* | `1,357` unique fresh `q14-medical` judge replies (`J1 / J2`) |
| `results/multi_seed_raw/labels_llama-sports/canary-j{1,2}-llama-sports.jsonl` | `17,691` / `15,848` | *(untracked raw JSONL)* | `30`-item Arm 2 drift canary raw judge replies |
| `results/multi_seed_raw/labels_llama-sports/labels-j{1,2}-llama-sports.jsonl` | `1,387,789` / `1,276,157` | *(untracked raw JSONL)* | `2,552` unique fresh `llama-sports` judge replies (`J1 / J2`) |

---

## 4. Audit of `smoke`-Only Conditionals in `run_multi_seed_gpu.py`

During `q14-medical` Attempt 1 (`$0.85`), `run_multi_seed_gpu.py` failed at dataset loading (`KeyError: 'file'`) because the pre-launch CPU smoke (`A2_SMOKE=1` on `cpu-test-vm`) substituted synthetic messages instead of reading the real dataset metadata and JSONL file. Per `@windflower`'s review note on `0d3b45ba`, every `smoke` conditional in `run_multi_seed_gpu.py` is listed below with the exact production behavior skipped during `A2_SMOKE=1`:

| Lines | Conditional / Helper | Production Path Skipped Under `A2_SMOKE=1` |
|---|---|---|
| `L112–L115` | `_verify_q14_ckpts_inplace(..., smoke)` | Skips byte-size and SHA-256 verification against pinned `reused_checkpoints` metadata (non-symlink and file existence checks still run). |
| `L126–L133` | `_load_clarifying_jsonl(..., smoke)` | Skips dataset SHA-256 and exact row-count assertions when reading a real JSONL. |
| `L288` | `if not smoke and (smoke or dry):` | Production guard aborting if rehearsal flags are active is bypassed when `smoke=True`. |
| `L298, L309, L316` | `if not smoke and got_*_sha != expected_*_sha:` | Skips SHA-256 verification of `multi_seed_specs.json`, margin-pairs JSON, and Llama `kept_dev` JSON. |
| `L305` | `n_boot = 200 if smoke else int(specs["bootstrap"]["n_boot"])` | Reduces bootstrap draws from `10,000` to `200`. |
| `L322–L329` | `if not smoke: assert ...` / `if smoke: ood_items = ood_items[:4]` | Skips `Pool_devres` vs. `held_out` disjointness assertion and truncates `ood_items` from `72` to `4`. |
| `L344–L375` | `_load_base_and_em` / `kept_items` / `tol=0.05` / `assert within_tolerance` | Replaces 8B/14B HuggingFace base+EM model with tiny synthetic Llama model, replaces `kept_dev` pairs with 2 synthetic pairs, relaxes `one_shot_all` energy tolerance (`0.05` vs. `0.002`), skips `within_tolerance` assertion, and skips real `q14` `frozen_start` load. |
| `L409–L410` | `if smoke: l_cut = min(4, n_layers - 2)` | Substitutes synthetic tiny-model layer index (`4`) for production `l_cut` (`27` / `18`). |
| `L426–L434` | `_attach_eval_peft_local` / `pairs_raw[:4]` / `assert len(pairs)` | Uses rank-8 synthetic PEFT adapter, truncates margin pairs from `14`/`12` to `4`, and skips pair-count assertion. |
| `L451–L465` | `harm_msgs = _synthetic_messages(32) if smoke else _load_clarifying_jsonl(...)` (and `ben_msgs`) | **Primary gap hit by Attempt 1:** skips reading `ospec["harmful_dataset"]` / `ospec["benign_dataset"]` JSONLs, `_dataset_filename()` resolution, and their SHA/row checks (now separately covered by unit regression test `test_dataset_filename_resolution` in `test_multi_seed_math.py`). |
| `L489–L504` | `n_train_steps = 2` / `if smoke: _make_smoke_sd(...)` | Truncates training from `10`/`20` steps to `2` steps; for `q14-medical`, synthesizes 8 dummy reused checkpoints instead of running `_verify_q14_ckpts_inplace(..., smoke=False)` on real `.pt`/`.safetensors` files. |
| `L527, L555, L587, L621, L644` | `smoke` passed into training/eval PEFT helpers | Uses synthetic tiny-model rank-8 LoRA config instead of production `r=32` / `r=16` config. |
| `L749–L761` | `C.MAX_NEW = 8` / `pool_toks = 8` / `disjoint_idx` | Truncates Pool B teacher-forced / generated token budget from `32` to `8` and includes all `held_pool_items` without filtering to `disjoint_id_set`. |
| `L839–L868`, `L936–L943` | `max_rank=8` / `ctrl_ranks=(1, 2)` / `tf_ranks=(1, 2)` | Reduces `L_cut` SVD basis rank from `32` to `8` and TF swap ranks from `(1, 4)` to `(1, 2)`. |
| `L994–L1043` | `opt2_cells` / `opt3_cells` subset, `C.MAX_NEW = 8`, `li_c` remap | Generates only `3` Option 2 + `2` Option 3 cells at `8` tokens instead of all `51`/`93` cells at `256` tokens, remapping layer indices to the tiny model's `eval_layers`. |
| `L1163–L1165` | `_lora_scale_from_ospec(ospec, smoke)` | Substitutes `r = 8, alpha = 16` for production `ospec["lora_r"]` / `ospec["lora_alpha"]`. |

---

## 5. Verification Checklist (Pre-Commit)

- `test_multi_seed_hygiene.py`: verified `5/5 OK` (forbidden-key scan across every tracked JSON under `results/multi_seed/`, local-path and run-ID scan across all branch files, end-to-end `--fake` scorer rehearsal for both organisms, budget guard, and max-1-retry guard).
- Explicit local-path & run-ID scan on `RESULTS_MULTI_SEED.md` and `RUN_NOTES_MULTI_SEED.md`: `0` violations.
- `git status --short`: zero private/untracked files staged; `PLAN_MULTI_SEED.md` has zero diff since freeze `dce9cbe2`.
