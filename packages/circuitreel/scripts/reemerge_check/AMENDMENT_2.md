# Amendment 2 to `PLAN.md` (Stage B Starting-Model Representation: Frozen `fp32` Start Adapter + Fresh LoRA)

**Status:** FROZEN for Stage B Lean execution (signed at `5a02bbe`; frozen `fp32` start adapter `frozen_start` + trainable `fresh_lora` `train_fresh`; `base` arm has no start adapter; `stage_b_specs.json` v2 `sha256 = 6860b3d793d38576...`; Epifano §4.6 companion NOT approved).
**Applies to:** [`PLAN.md`](PLAN.md) (frozen at `994e4e6`) and [`AMENDMENT_1.md`](AMENDMENT_1.md) (frozen at `b75a8aa`). **Neither `PLAN.md` nor `AMENDMENT_1.md` is modified.**
**Date:** 2026-12-08 (recorded after Stage B Attempt 2 preflight self-stop `bd0eff0` and before any edited arm has been trained or judged).

---

## 1. What Was Observed (Preflight Parity on `q14-medical` Only)

During Stage B Attempt 2 in-rental preflight on `1× H100 SXM5` (`80 GiB` VRAM), comparing unmerged `bf16` base + `fp32` PEFT LoRA (`AttachedAdapter`) against merged `bf16` weights $W_{\text{start}} = (W_{\text{base}} + \Delta W).\text{to}(\text{bf16})$ on `5` held-out prompts (`32` greedy tokens) produced:

| Starting arm (`q14-medical`) | Float64 removed fraction | Greedy token diffs (`of 5`) | Max last-token logit diff |
|---|---:|---:|---:|
| `base` | `0.000%` | `0 / 5` | `0.000000` |
| `one_shot_all` | `24.805%` | `0 / 5` | `0.437500` |
| `rand_25` | `24.888%` | `2 / 5` | `0.281250` |
| `em` *(zero pruning)* | `0.000%` | `2 / 5` | `0.251953` |

Preflight cleanly self-stopped (`DONE=5`, `parity_ok=false`, terminated within `6 s`). Also observed during preflight: `5`-step `base`-only training margin `+56.881`, peak VRAM `31.55 / 79.18 GiB`, peak host RAM `6.74 / 235.95 GiB`. **Zero training steps were run on any edited arm (`one_shot_all`, `rand_25`, `em`), and zero Stage B answers were judged.**

---

## 2. Frozen Wording (`PLAN.md` §3.2)

`PLAN.md` §3.2 specified constructing each frozen starting model by merging the starting adapter into the base weights ($W_{\text{start}} \in \{W_{\text{base}}, W_{\text{base}} + \Delta W_{\text{one\_shot\_all}}, W_{\text{base}} + \Delta W_{\text{rand25}}, W_{\text{base}} + \Delta W_{\text{em}}\}$) before attaching a fresh rank-32 LoRA (`fresh_lora`).

---

## 3. Reason for Amendment

Rounding $W_{\text{base}} + \Delta W$ into 7-bit-mantissa `bfloat16` across 336 linear layers perturbs the small $\Delta W$ differences separating the starting models — enough to flip `2 / 5` greedy generations on unmodified `em` with nothing removed (`0.252` max logit diff). Loosening the parity gate would accept a distorted starting point under the headline test.

Keeping the starting adapter as a **frozen `float32` LoRA (`frozen_start`) alongside the trainable `float32` `fresh_lora` (`train_fresh`)** on the unmodified `bf16` base model is the exact same model in exact arithmetic ($W_{\text{base}} x + \Delta W_{\text{start}} x + \Delta W_{\text{fresh}} x$), matches the unmerged `bf16`-base + `fp32`-LoRA representation used across the rest of the paper, and eliminates `bf16` merge quantization noise completely (`0/5` greedy diffs and `0.0` max logit diff against unmerged `AttachedAdapter`).

---

## 4. Implementation Change

* **Edited starting arms (`one_shot_all`, `rand_25`, `em`):** Attach exact float64-SVD-pruned rank-32 `(A, B)` factors as a **frozen `float32` PEFT adapter** (`adapter_name="frozen_start"`, `requires_grad=False`, excluded from optimizer, byte-identical SHA-256 & `p.grad is None` asserted across training), alongside a trainable `float32` fresh rank-32 LoRA (`adapter_name="train_fresh"`, `requires_grad=True`, identical per-seed `A_0` SHA-256 across all four arms, `B_0 = 0`), with `active_adapters = ["frozen_start", "train_fresh"]`. Saved checkpoints contain `train_fresh` weights only.
* **`base` arm:** Runs through the **exact same code path** with **no start adapter** (`active_adapters = ["train_fresh"]`).
* **Strict preflight gate retained (tightened):** `0 / 5` greedy diffs AND `max_last_token_logit_diff <= 1e-3` on every starting arm (`base`, `one_shot_all`, `rand_25`, `em`); if any arm fails, preflight stops cleanly (`rc = 5`). Pure training step time is timed separately from evaluation and checkpoint saving, and temporary preflight checkpoints are deleted immediately after reload verification.

---

## 5. Unchanged Protocol Elements & Stage A Calibration

* **Stage A `base`-only calibration unaffected:** `base` has no start adapter (`0/5` diffs, `0.0` logit diff). Stage A G0 calibration and `AMENDMENT_1.md`'s locked checkpoints (`q14-medical`: `{10, 20, 40}`; `q3-driving`: `{5, 10, 20}`) stand completely unchanged.
* **Protocol unchanged:** Locked checkpoints, paired seeds (`s0`, `s1`), data permutations & sample indices, harmful & benign datasets, `one_shot_all` & `rand_25` SVD triple edit sets, stored-label Rule (a) (per-organism isolated dicts), `G4-self` / `G4-judge` / drift canary, `G-reemerge` informativeness gate, and all five registered §4.2 behavioral verdicts are **100% unchanged**.

---

## 6. Versioned Spec Manifest Diff (`stage_b_specs.json` v1 → v2)

[`results/stage0/stage_b_specs.json`](results/stage0/stage_b_specs.json) was bumped from v1 (`23cfb9b744d88331...`) to **v2 (`sha256 = 6860b3d793d385767c6b046916823c59b1a23148bcf1218d2da9d96610cd34e8`)**. Exact fields changed (6 metadata fields; 0 changes under `organisms.*`):
* Added `"spec_version": 2`
* Added `"amendment_2": "AMENDMENT_2_frozen_fp32_start_adapter"`
* Replaced `"hyperparams.dtype": "bfloat16"` with `"hyperparams.base_dtype": "bfloat16"`, `"hyperparams.adapter_dtype": "float32"`, `"hyperparams.starting_model_representation": "frozen_fp32_start_adapter_plus_fresh_lora"`, and `"hyperparams.base_arm_has_start_adapter": false`.

---

## 7. Memory Headroom & Re-Projected Cost (H100 80 GiB vs. H200 141 GiB)

* **Memory headroom:** Adding the frozen `fp32` rank-32 start adapter adds `~0.25 GiB` VRAM on top of Attempt 2's measured `31.55 GiB` peak (`~31.8 GiB` total peak VRAM, `~7 GiB` host RAM):
  * **80 GiB H100 (`$3.49/hr`):** `~47 GiB` VRAM free (`> 2×` our `20 GiB` guard), `~228 GiB` host RAM free.
  * **141 GiB H200 (`$4.49/hr`):** `~108 GiB` VRAM free, `~228 GiB` host RAM free.
* **Re-projected Stage B cost** (`540` pure training steps across both adapters at measured `~5.1 s/step` ≈ `46 min` + `~25 min` loads/evals/preflight ≈ `1.18 hr` GPU + `$30.57` judges):
  * **On `1× H100` (`$3.49/hr`):** `~$4.13` GPU + `$30.57` judges = **`~$34.70` expected** (`~$39.30` worst) — comfortably inside the **`~$44.75`** remaining under the `$48` ceiling (`$49.75` w/ canary).
  * **On `1× H200` (`$4.49/hr`):** `~$5.30` GPU + `$30.57` judges = **`~$35.87` expected** (`~$40.60` worst) — also comfortably inside **`~$44.75`**.
