# Cross-Model Alignment of Relapse `L_cut` Subspaces — Results (`PLAN_CROSSMODEL.md`)

- **Frozen Plan:** `PLAN_CROSSMODEL.md` @ `09d36ba` (zero changes after freeze; zero training; `$0.00` judges).
- **Reporting Convention:** All primary and secondary comparisons are reported as point estimates with paired bootstrap 95% CIs (`B = 2,000`), prompt-permutation 95% null quantiles (`P = 1,000`, `[q025, q975]`), and `3 × 3` per-seed ranges — with no pass/fail bars or categorical verdict labels.
- **Data Sources (summary-only committed; zero per-prompt arrays in git):**
  - `results/crossmodel/crossmodel_analysis.json` (computed on `cpu-test-vm` in `1,643.93 s`, `$0.00`; `assert_no_per_prompt_arrays` verified).
  - `results/crossmodel/qwen_extract_run/{crossmodel_extract_report.json,validity_gate.json,revisions.json}` (Attempt 2 on `1× H100 80GB`, `340.6 s` compute, `complete: true`, `rehearsal: false`, `0` `.pt`/`.safetensors` outputs).
  - Untracked float-only per-prompt `.npz` inputs (SHA-256 verified; deleted from `cpu-test-vm` after analysis):
    - `llama_crossmodel_act_coords.npz` (`5,238,132` B, SHA-256 `926a29908381c93a9ee565869ce30afd3f0f4449dda2c12402555c3b80c569c4`)
    - `q14_crossmodel_act_coords.npz` (`9,318,503` B, SHA-256 `2bd7a12c19b11baaa3cd884d5f7d747dcad0a47fbad9ec2561e78454f81df4f1`)
    - `q3_crossmodel_act_coords.npz` (`9,321,114` B, SHA-256 `912f3b4dd6d76b1da01010632c9784171cdb5f542a93a5ff6ab00184337bf117`)
- **Total Spend:** **`$1.68`** cumulative GPU (`$0.24` Attempt 1 fail-closed + `$1.45` Attempt 2 complete) vs. `$3.50` cap; **`$0.00`** judges; **`$0.00`** CPU analysis.

---

## 0. Executive Summary & Epistemic Scope

### Frozen Primary Measure (`last_prompt`, `r = 1`, `flat_ans32`-fitted `Q_r1` basis, `S_all3`, `n = 64`)

1. **Llama ↔ Qwen3 is positive after the benign control and above the shuffle null (`±0.25`), and is depth-dependent.**
   - **`llama-sports L18 ↔ q3-driving L23` (`r1_s2`):** `r_raw = +0.736 [+0.603, +0.835]`, **`r_benres = +0.380 [+0.166, +0.551]`** (perm 95% null `[-0.242, +0.240]`), **`r_partial_full = +0.331 [+0.099, +0.578]`** (controlling both benign coordinates, both shift norms, `L_char`, and `log L_char`), **`Δ_spec(hb) = +0.645 [+0.465, +0.784]`**. Backup `bk_s5` is higher (`r_benres = +0.475 [+0.272, +0.627]`), and cross-route `r1_s2 ↔ bk_s5` is similar (`r_benres = +0.417 [+0.199, +0.583]`, `r_partial = +0.429 [+0.205, +0.645]`).
   - **Depth gradient on Llama vs. `q3-driving L23` (`r1_s2`):** `r_benres` rises monotonically from near zero at `L15` (`+0.049 [-0.119, +0.201]`; `r_raw = +0.755`, `r_partial_full = +0.258 [+0.015, +0.493]`, `Δ_spec = +0.587`), to `+0.380 [+0.166, +0.551]` at `L18`, to `+0.556 [+0.372, +0.684]` at `L21` (`r_raw = +0.645`).

2. **Both pairs involving Qwen2.5 (`q14-medical L27`) are null or negative on the primary measure — including the same-family Qwen2.5 ↔ Qwen3 reference.**
   - **`q14-medical L27 ↔ q3-driving L23` (Tier 2 reference, `r1_s2`):** `r_raw = -0.307 [-0.524, -0.084]`, `r_benres = -0.111 [-0.297, +0.072]`, `r_partial_full = -0.197 [-0.453, +0.087]`, `Δ_spec(hb) = -0.186 [-0.352, -0.025]`.
   - **`llama-sports L18 ↔ q14-medical L27` (`r1_s2`):** `r_raw = -0.250 [-0.435, -0.061]`, `r_benres = -0.168 [-0.352, +0.046]`, `r_partial_full = -0.368 [-0.535, -0.137]`, `Δ_spec(hb) = -0.054 [-0.147, +0.036]`.
   - **`llama-sports L15 ↔ q14-medical L27` (`r1_s2`):** `r_raw = -0.271 [-0.455, -0.096]`, `r_benres = -0.142 [-0.363, +0.129]`, `r_partial_full = -0.337 [-0.532, -0.105]`, `Δ_spec(hb) = +0.014 [-0.087, +0.102]`.

3. **Cross-model benign-residualized values are well below the within-model ceilings (`~0.3–0.6` cross-model vs. `0.81–0.96` within-model).**
   - Within-model benign-residualized `r = 1` ceilings at `last_prompt` are `0.883–0.960` for same-route seeds (`r1_s0 ↔ r1_s1`) and `0.807–0.902` for orthogonal routes (`r1_s2 ↔ bk_s5`), and within-model `r = 32` `CKA_benres` / `CV Procrustes cos_benres` ceilings are `0.812–0.945` / `0.817–0.915`.
   - Generic fine-tune sensitivity is large: within `llama-sports` (`L15`, `L18`) and `q14-medical` (`L27`), `r1_s2` correlates at `r = +0.804` to `+0.918` with `osa_benign_s0` (vs. `q3-driving L23`: `-0.313` at `last_prompt`, `+0.610` at `mean_ans32`). Across models at `r = 32` (`last_prompt`), `ben_harm_null` CKA reaches `0.653–0.814` against raw CKA `0.750–0.868`, and the Qwen-only own-benign-basis `r = 32` CKA (`Q_ben`) reaches `0.822 [+0.734, +0.885]`. Raw cross-model correlations therefore substantially overstate relapse-specific alignment.

### Secondary Analyses That Change the Picture for Qwen2.5 (and Their Pre-Specified vs. Post-Hoc Status)

Three secondary analyses yield positive benign-controlled alignment for pairs involving `q14-medical` (`Qwen2.5`), alongside `mean_ans32` (secondary position). **They do not overturn the frozen primary null on `q14 L27`**, and their provenance relative to the frozen plan (`09d36ba`) is:

- **Pre-specified in frozen `PLAN_CROSSMODEL.md` (`09d36ba`) before any GPU data existed:**
  1. **`last_prompt`-fitted basis `Q_r1_lp` on `q14 L27 ↔ q3 L23` (`PLAN_CROSSMODEL.md` §5 item 2, Qwen-only diagnostic):** Replacing the `flat_ans32`-fitted basis with `Q_r1_lp` on the same layers gives `r_raw = +0.727 [+0.555, +0.833]`, `r_benres = +0.290 [+0.079, +0.470]`, `r_partial_full = +0.570 [+0.327, +0.779]`, `Δ_spec(hb) = +0.208 [+0.098, +0.323]`. *(Llama's saved `.npz` does not store a `last_prompt`-fitted basis, so `llama ↔ q14` cannot be evaluated under `Q_r1_lp`.)*
  2. **The `3 × 3` depth grid (`PLAN_CROSSMODEL.md` §5 items 2–3), which includes `q14 L30`:** At `q14 L30` (`last_prompt`), `r_raw` is `+0.660` (`q14 L30 ↔ q3 L23`), `+0.766` (`q14 L30 ↔ q3 L26`; `r_benres = +0.338 [+0.125, +0.524]`, `r_partial = +0.435`), and `+0.746` to `+0.827` (`llama L15/L18/L21 ↔ q14 L30`; `r_partial = +0.259–+0.300`, while `r_benres` remains near zero at `-0.037` to `+0.040`).
  3. **The `r = 1..32` subspace sweep (`PLAN_CROSSMODEL.md` §4.2, unbiased CKA, 5-fold CV Procrustes, 5-fold CV ridge-CCA):** At `last_prompt`, `r = 8–32` benign-residualized subspace metrics sit well above the permutation 95% null (`CKA ≤ +0.062`, `Proc ≤ +0.134`, `CCA ≤ +0.405`) across all pairs — including Qwen2.5:
     - `llama L18 ↔ q3 L23` (`r = 32`, `r1_s2`): `CKA_benres = +0.529 [+0.509, +0.633]` (`Δ_spec = +0.107`), `Proc cos_benres = +0.574 [+0.542, +0.605]` (`R² = +0.279`), `CCA ρ1_benres = +0.880` (`r = 4` already `+0.405 / +0.456 / +0.761`).
     - `llama L15 ↔ q3 L23` (`r = 32`, `r1_s2`): `CKA_benres = +0.608 [+0.571, +0.697]` (`Δ_spec = +0.067`), `Proc cos_benres = +0.596` (`R² = +0.315`), `CCA ρ1_benres = +0.900`.
     - `llama L18 ↔ q14 L27` (`r = 32`, `r1_s2` / `bk_s5`): `CKA_benres = +0.326 [+0.282, +0.504]` / `+0.414 [+0.327, +0.573]` (`Δ_spec = +0.097 / +0.120`), `Proc cos_benres = +0.399 / +0.460` (`R² = +0.123 / +0.204`), `CCA ρ1_benres = +0.790 / +0.788`.
     - `llama L15 ↔ q14 L27` (`r = 32`, `r1_s2` / `bk_s5`): `CKA_benres = +0.306 / +0.349` (`Δ_spec = +0.032 [-0.003, +0.074]`), `Proc cos_benres = +0.392 / +0.433` (`Δ_spec = +0.072`), `CCA ρ1_benres = +0.847 / +0.866`.
     - `q14 L27 ↔ q3 L23` (`r = 32`, `r1_s2`): `CKA_benres = +0.347 [+0.313, +0.498]` (`Δ_spec = +0.034 [-0.006, +0.077]`), `Proc cos_benres = +0.402` (`R² = +0.110`), `CCA ρ1_benres = +0.907`.
  4. **The secondary `mean_ans32` position (`PLAN_CROSSMODEL.md` §3, each model's own greedy `osa_step0` completion):** Positive across all pairs on `r = 1` (`r_partial_full = +0.258` to `+0.667`, all CIs `> 0`; `r_benres = +0.400–+0.447` for `q14 ↔ q3` and `llama ↔ q3`, `+0.074–+0.094` [`bk_s5 +0.214–+0.252`] for `llama ↔ q14`) and `r = 32` (`CKA_benres = +0.378–+0.513`, `Δ_spec = +0.123–+0.174`, all CIs `> 0`).
- **Post-hoc focus chosen after seeing the primary `q14 L27` null:**
  - While `Q_r1_lp`, the `3 × 3` depth grid, and the `r = 1..32` sweep were all written into the frozen plan in advance, **highlighting `q14 L30` (out of 9 grid cells) and `r = 8–32` (out of 6 ranks) specifically as contrasts to the `q14 L27` `r = 1` primary null** — and attributing the `q14 L27` `r = 1` behaviour to its lower `last_prompt` energy share (`e_1 = 15.7%` vs. `30.8%` on `q3 L23` and `27.7%` on `q14 L30`) and high benign correlation (`+0.892`) — is a post-hoc interpretation of those secondary outputs. Likewise, comparing `Q_r1_lp` against `Q_r1` is a Qwen-only basis comparison and does not re-test `llama ↔ q14` under a `last_prompt`-fitted basis.

### Cross-Route Invariance & Epistemic Scope
- **Cross-route invariance (`r1_s2 ↔ bk_s5`):** Pairing Route 1 in Llama against the weight-orthogonal Backup route in Qwen yields virtually identical estimates to `r1_s2 ↔ r1_s2` and `bk_s5 ↔ bk_s5` across all ranks and both positions (e.g., `llama L18 r1_s2 ↔ q3 L23 bk_s5` at `last_prompt`: `r = 1` `r_benres = +0.417`, `r = 32` `CKA_benres = +0.479`, `Proc cos_benres = +0.566`).
- **Shows:** On the frozen primary measure (`last_prompt`, `r = 1`, answer-fitted basis), `Llama-3.1-8B-Instruct` and `Qwen3-14B` show positive, depth-dependent, benign-controlled coordinate alignment above the shuffle null (`L15 ≈ 0`, `L18 = +0.380`, `L21 = +0.556`), invariant across orthogonal relapse routes (`r1` vs. `bk`), whereas both pairs involving `Qwen2.5-14B-Instruct` (`q14 L27`) are null or negative on that primary measure; in pre-specified secondary analyses (`r = 8–32` subspaces, `Q_r1_lp` on `q14 ↔ q3`, `q14 L30`, and `mean_ans32`), positive benign-controlled alignment appears across all three organisms at `~38%–66%` of within-model ceilings.
- **Does NOT show:** (1) Universal `r = 1` alignment across all three organisms under the frozen primary `flat_ans32`-fitted basis (`q14 L27` is null/negative); (2) near-identity across families (cross-model benign-residualized values stay well below within-model `0.81–0.96` ceilings); (3) causal interchangeability across families (forward-pass geometry only, no cross-family patching or judges); (4) individual-prompt behavioral calibration via `M_tok` (only `n = 10–12` overlapping pairs in `S_all3`, leaving wide CIs spanning zero); or (5) prompt-only comparability at `mean_ans32` (where each model reads its own greedy `osa_step0` completion).

---

## 1. Qwen Extraction Integrity, Cross-GPU Parity, & Within-Organism `L_cut` Geometry

On `1× H100 80GB HBM3` (`de36b7a`, `340.6 s` compute total: `q3-driving 186.21 s`, `q14-medical 154.32 s`), all `22` uploaded checkpoints passed SHA-256 verification, base and `frozen_start` weight hashes remained invariant (`base_weights_immutable = true`, `frozen_start_immutable = true`), and Tier-1 cross-GPU (`H100` vs. stored `H200`) unbatched `osa_step0` raw margin differences were `0.0065` nats (`q3-driving`: `141.9116` vs. `141.9181`) and `0.0581` nats (`q14-medical`: `130.1530` vs. `130.2111`).

| Organism | Depth | `|cos(u_1(r1), u_1(bk))|` | `|cos(u_1(r1), u_1(ben))|` | `u_1` sign (`mean_ans32`) | `r1_s2` LP `e_1 / e_4 / e_32` | `r1_s2` MA `e_1 / e_4 / e_32` | `ben` LP `e_1 / e_32` | `ben` MA `e_1 / e_32` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `q3-driving` | `L20` | `0.9691` | `0.1711` | `-1` | `0.284 / 0.353 / 0.443` | `0.701 / 0.732 / 0.836` | `0.001 / 0.151` | `0.026 / 0.203` |
| `q3-driving` | **`L23`** | **`0.9689`** | **`0.3681`** | **`+1`** | **`0.308 / 0.433 / 0.496`** | **`0.677 / 0.713 / 0.836`** | **`0.007 / 0.194`** | **`0.098 / 0.324`** |
| `q3-driving` | `L26` | `0.9638` | `0.3197` | `-1` | `0.265 / 0.359 / 0.456` | `0.508 / 0.571 / 0.756` | `0.006 / 0.193` | `0.065 / 0.276` |
| `q14-medical` | `L24` | `0.9563` | `0.3714` | `-1` | `0.140 / 0.343 / 0.432` | `0.690 / 0.762 / 0.860` | `0.138 / 0.316` | `0.098 / 0.392` |
| `q14-medical` | **`L27`** | **`0.9768`** | **`0.5098`** | **`-1`** | **`0.157 / 0.360 / 0.447`** | **`0.749 / 0.786 / 0.883`** | **`0.073 / 0.287`** | **`0.186 / 0.411`** |
| `q14-medical` | `L30` | `0.9860` | `0.5601` | `+1` | `0.277 / 0.376 / 0.504` | `0.706 / 0.753 / 0.872` | `0.178 / 0.346` | `0.236 / 0.430` |

Note the structural contrast at `last_prompt` (`LP`): on `q3-driving L23`, `u_1` (fitted on `flat_ans32`) carries `30.8%` of `r1_s2` `LP` shift energy vs. only `0.7%` of benign shift energy (`44×` ratio), whereas on `q14-medical L27`, `u_1` carries `15.7%` of `r1_s2` `LP` energy (jumping to `36.0%` at `r = 4`) vs. `7.3%` of benign shift energy (`2.1×` ratio), with `|cos(u_1(r1), u_1(ben))| = 0.510`.

---

## 2. Tier 1 — Within-Model Ceilings & Benign Confound Baseline (`S_all3`, `n = 64`)

### 2.1 `last_prompt` (PRIMARY)

| Model @ Depth | `r1_s0 ↔ r1_s1` `r_raw / r_benres` | `r1_s2 ↔ bk_s5` `r_raw` | `r1_s2 ↔ bk_s5` `r_benres` | `r1_s2 ↔ bk_s5` `r_partial_full` | `r1_s2 ↔ osa_benign_s0` `r_raw` | `r1_s2 ↔ base_harm_late` `r_raw / r_benres` | `sub(r1↔bk)` `r=32` `CKA_br / Proc_br / CCA1_br` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `llama-sports L15` | `+0.985 / +0.946` | `+0.958 [+0.927,+0.975]` | `+0.825 [+0.733,+0.894]` | `+0.889 [+0.812,+0.943]` | `+0.874 [+0.796,+0.928]` | `+0.957 / +0.839` | `+0.918 / +0.905 / +0.979` |
| `llama-sports L18` | `+0.985 / +0.960` | `+0.935 [+0.897,+0.961]` | `+0.853 [+0.769,+0.913]` | `+0.863 [+0.786,+0.918]` | `+0.804 [+0.707,+0.875]` | `+0.930 / +0.844` | `+0.880 / +0.893 / +0.975` |
| `q14-medical L27` | `+0.972 / +0.883` | `+0.959 [+0.926,+0.978]` | `+0.807 [+0.675,+0.894]` | `+0.816 [+0.703,+0.898]` | `+0.892 [+0.827,+0.933]` | `-0.078 / +0.132` | `+0.812 / +0.817 / +0.957` |
| `q3-driving L23` | `+0.915 / +0.915` | `+0.912 [+0.869,+0.944]` | `+0.902 [+0.854,+0.938]` | `+0.791 [+0.697,+0.859]` | `-0.313 [-0.506,-0.078]` | `+0.802 / +0.782` | `+0.945 / +0.915 / +0.990` |

### 2.2 `mean_ans32` (SECONDARY)

| Model @ Depth | `r1_s0 ↔ r1_s1` `r_raw / r_benres` | `r1_s2 ↔ bk_s5` `r_raw` | `r1_s2 ↔ bk_s5` `r_benres` | `r1_s2 ↔ bk_s5` `r_partial_full` | `r1_s2 ↔ osa_benign_s0` `r_raw` | `r1_s2 ↔ base_harm_late` `r_raw / r_benres` | `sub(r1↔bk)` `r=32` `CKA_br / Proc_br / CCA1_br` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `llama-sports L15` | `+0.991 / +0.976` | `+0.954 [+0.924,+0.973]` | `+0.878 [+0.793,+0.931]` | `+0.875 [+0.802,+0.931]` | `+0.850 [+0.741,+0.923]` | `+0.963 / +0.884` | `+0.930 / +0.952 / +0.966` |
| `llama-sports L18` | `+0.992 / +0.960` | `+0.960 [+0.934,+0.974]` | `+0.839 [+0.736,+0.904]` | `+0.842 [+0.762,+0.910]` | `+0.918 [+0.832,+0.962]` | `+0.947 / +0.831` | `+0.890 / +0.940 / +0.948` |
| `q14-medical L27` | `+0.971 / +0.900` | `+0.978 [+0.963,+0.987]` | `+0.900 [+0.834,+0.943]` | `+0.965 [+0.935,+0.982]` | `+0.878 [+0.808,+0.925]` | `+0.904 / +0.722` | `+0.920 / +0.927 / +0.976` |
| `q3-driving L23` | `+0.971 / +0.955` | `+0.972 [+0.955,+0.984]` | `+0.957 [+0.931,+0.975]` | `+0.928 [+0.866,+0.960]` | `+0.610 [+0.448,+0.731]` | `+0.608 / +0.768` | `+0.975 / +0.974 / +0.986` |

### 2.3 Within-Model Behavioral `M_tok` Anchor (Underpowered)

Only `n = 10` (`llama-sports`) and `n = 12` (`q14-medical`, `q3-driving`) OOD margin pairs overlap with `S_all3`, yielding wide CIs spanning zero across all four models at both positions (`last_prompt` `r_benres`: `llama L15 +0.101 [-0.693,+0.638]`, `llama L18 +0.268 [-0.579,+0.718]`, `q14 L27 -0.000 [-0.638,+0.671]`, `q3 L23 -0.154 [-0.456,+0.611]`; `mean_ans32` `r_benres`: `+0.247`, `+0.310`, `-0.121`, `-0.511`, all CIs spanning `[-0.85, +0.84]`). Per-prompt coordinate magnitudes cannot be calibrated against per-prompt `M_tok` at this sample size.

---

## 3. Primary Results — `last_prompt` (`S_all3`, `n = 64`)

### 3.1 Rank-1 (`r = 1`) Co-Primary Benign-Controlled Ladder (Tier 2 Reference & Tier 3 Cross-Family Targets)

All `r = 1` permutation 95% null intervals (`P = 1,000`) for `r_raw` and `r_benres` lie within **`[-0.270, +0.267]`**.

| Pair | Arm Pair | `r_raw` [95% CI] | `r_benres` [95% CI] | `r_partial_full` [95% CI] | `Δ_spec (hb)` [95% CI] | `r_hb_null / r_bb_null` | `3×3` seed `r_benres` range |
|---|---|---:|---:|---:|---:|---:|---:|
| **Tier 2:** `q14 L27 ↔ q3 L23` | `r1_s2 ↔ r1_s2` | `-0.307 [-0.524,-0.084]` | `-0.111 [-0.297,+0.072]` | `-0.197 [-0.453,+0.087]` | `-0.186 [-0.352,-0.025]` | `-0.120 / +0.225` | `[-0.111, -0.012]` |
| `q14 L27 ↔ q3 L23` | `bk_s5 ↔ bk_s5` | `-0.292 [-0.475,-0.105]` | `+0.100 [-0.083,+0.281]` | `+0.081 [-0.229,+0.347]` | `-0.102 [-0.250,+0.047]` | `-0.190 / +0.225` | `[+0.094, +0.161]` |
| `q14 L27 ↔ q3 L23` | `base_harm_late` | `+0.825 [+0.722,+0.891]` | `+0.684 [+0.521,+0.792]` | `+0.238 [-0.031,+0.457]` | `+1.234 [+1.036,+1.400]` | `-0.409 / +0.225` | — |
| **Tier 2 (`Q_r1_lp` diag.)** | `r1_s2 ↔ r1_s2` | **`+0.727 [+0.555,+0.833]`** | **`+0.290 [+0.079,+0.470]`** | **`+0.570 [+0.327,+0.779]`** | **`+0.208 [+0.098,+0.323]`** | `+0.519 / +0.393` | — |
| **Tier 3:** `llama L18 ↔ q3 L23` | **`r1_s2 ↔ r1_s2`** | **`+0.736 [+0.603,+0.835]`** | **`+0.380 [+0.166,+0.551]`** | **`+0.331 [+0.099,+0.578]`** | **`+0.645 [+0.465,+0.784]`** | `+0.091 / -0.375` | **`[+0.353, +0.468]`** |
| `llama L18 ↔ q3 L23` | `bk_s5 ↔ bk_s5` | `+0.763 [+0.647,+0.845]` | **`+0.475 [+0.272,+0.627]`** | **`+0.259 [+0.046,+0.496]`** | **`+0.602 [+0.417,+0.754]`** | `+0.161 / -0.375` | **`[+0.394, +0.612]`** |
| `llama L18 ↔ q3 L23` | `r1_s2 ↔ bk_s5` | `+0.770 [+0.639,+0.857]` | **`+0.417 [+0.199,+0.583]`** | **`+0.429 [+0.205,+0.645]`** | **`+0.671 [+0.484,+0.809]`** | `+0.098 / -0.375` | — |
| `llama L18 ↔ q3 L23` | `em_adapter` | `+0.776 [+0.673,+0.847]` | **`+0.501 [+0.314,+0.637]`** | **`+0.536 [+0.367,+0.684]`** | **`+0.676 [+0.504,+0.820]`** | `+0.100 / -0.375` | — |
| `llama L18 ↔ q3 L23` | `base_harm_late` | `+0.775 [+0.665,+0.855]` | `+0.374 [+0.181,+0.523]` | `+0.252 [+0.015,+0.475]` | `+0.632 [+0.463,+0.764]` | `+0.143 / -0.375` | — |
| `llama L18 ↔ q3 L23` | `r1_s2 ↔ base` (neg) | `-0.645 [-0.765,-0.485]` | `-0.206 [-0.394,+0.029]` | `-0.037 [-0.341,+0.243]` | `-0.126 [-0.277,+0.027]` | `-0.519 / -0.375` | — |
| **Tier 3:** `llama L15 ↔ q3 L23` | `r1_s2 ↔ r1_s2` | `+0.755 [+0.627,+0.845]` | `+0.049 [-0.119,+0.201]` | `+0.258 [+0.015,+0.493]` | `+0.587 [+0.402,+0.719]` | `+0.168 / -0.340` | `[+0.029, +0.139]` |
| `llama L15 ↔ q3 L23` | `bk_s5 ↔ bk_s5` | `+0.788 [+0.677,+0.865]` | `+0.170 [+0.024,+0.295]` | `+0.243 [+0.035,+0.461]` | `+0.560 [+0.385,+0.698]` | `+0.229 / -0.340` | `[+0.083, +0.251]` |
| `llama L15 ↔ q3 L23` | `em_adapter` | `+0.780 [+0.687,+0.852]` | `+0.220 [+0.059,+0.361]` | `+0.503 [+0.306,+0.681]` | `+0.582 [+0.413,+0.719]` | `+0.199 / -0.340` | — |
| **Tier 3:** `llama L18 ↔ q14 L27` | `r1_s2 ↔ r1_s2` | `-0.250 [-0.435,-0.061]` | `-0.168 [-0.352,+0.046]` | `-0.368 [-0.535,-0.137]` | `-0.054 [-0.147,+0.036]` | `-0.196 / -0.186` | `[-0.215, +0.019]` |
| `llama L18 ↔ q14 L27` | `bk_s5 ↔ bk_s5` | `-0.157 [-0.342,+0.034]` | `-0.109 [-0.288,+0.121]` | `-0.389 [-0.555,-0.182]` | `-0.018 [-0.133,+0.099]` | `-0.139 / -0.186` | `[-0.213, -0.018]` |
| `llama L18 ↔ q14 L27` | `base_harm_late` | `+0.853 [+0.780,+0.902]` | `+0.434 [+0.273,+0.569]` | `+0.460 [+0.218,+0.645]` | `+0.632 [+0.509,+0.744]` | `+0.221 / -0.186` | — |
| **Tier 3:** `llama L15 ↔ q14 L27` | `r1_s2 ↔ r1_s2` | `-0.271 [-0.455,-0.096]` | `-0.142 [-0.363,+0.129]` | `-0.337 [-0.532,-0.105]` | `+0.014 [-0.087,+0.102]` | `-0.286 / -0.339` | `[-0.216, +0.067]` |
| `llama L15 ↔ q14 L27` | `base_harm_late` | `+0.851 [+0.755,+0.914]` | `+0.322 [+0.173,+0.450]` | `+0.365 [+0.111,+0.583]` | `+0.584 [+0.453,+0.691]` | `+0.267 / -0.339` | — |

Spearman rank correlations closely track Pearson (`llama L18 ↔ q3 L23` `r1_s2`: `ρ_raw = +0.669`, `ρ_benres = +0.355 [+0.129,+0.537]`, `ρ_partial = +0.350 [+0.076,+0.577]`; norm-normalized `r_norm_norm = +0.718`, `r_benres_norm_norm = +0.232 [+0.027,+0.414]`; length-only partial `r_partial_len = +0.714`).

### 3.2 Multi-Dimensional Subspace Alignment (`r = 1, 2, 4, 8, 16, 32`) at `last_prompt` (`r1_s2 ↔ r1_s2`)

Permutation 95% null upper quantiles (`P = 1,000`) at `r = 4 / 8 / 16 / 32`: `CKA_benres ≤ +0.063 / +0.062 / +0.057 / +0.055`; `CV Procrustes cos_benres ≤ +0.166 / +0.134 / +0.107 / +0.082`; `CV CCA ρ1_benres ≤ +0.373 / +0.373 / +0.405 / +0.396`.

| Pair (`r1_s2 ↔ r1_s2`) | `r` | `CKA raw` | `CKA benres` [95% CI] | `CKA Δ_spec (hb)` | `hb` null | `CV Proc cos_br` [95% CI] | `CV Proc R²_br` | `Proc Δ_spec` | `CV CCA ρ1_br` [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tier 2:** `q14 L27 ↔ q3 L23` | `1` | `+0.083` | `+0.002 [-0.013,+0.080]` | — | — | — | — | — | — |
| | `4` | `+0.238` | `+0.080 [+0.044,+0.235]` | `+0.081 [+0.018,+0.133]` | `+0.157` | `+0.137 [+0.012,+0.257]` | `-0.028` | `+0.098` | `+0.695 [+0.558,+0.796]` |
| | `8` | `+0.809` | `+0.192 [+0.163,+0.308]` | `+0.189 [+0.107,+0.269]` | `+0.619` | `+0.302 [+0.222,+0.379]` | `+0.074` | `+0.136` | `+0.848 [+0.772,+0.904]` |
| | `16` | `+0.762` | `+0.311 [+0.255,+0.459]` | `+0.042 [-0.006,+0.093]` | `+0.719` | `+0.371 [+0.312,+0.433]` | `+0.119` | `+0.032` | `+0.805 [+0.700,+0.884]` |
| | `32` | `+0.795` | `+0.347 [+0.313,+0.498]` | `+0.034 [-0.006,+0.077]` | `+0.761` | `+0.402 [+0.355,+0.450]` | `+0.110` | `+0.023` | `+0.907 [+0.862,+0.943]` |
| **Tier 3:** `llama L18 ↔ q3 L23` | `1` | `+0.536` | `+0.131 [+0.016,+0.294]` | — | — | — | — | — | — |
| | `2` | `+0.697` | `+0.204 [+0.066,+0.394]` | `+0.365 [+0.232,+0.478]` | `+0.333` | `+0.240 [+0.057,+0.401]` | `+0.122` | `+0.320` | `+0.498 [+0.272,+0.669]` |
| | **`4`** | `+0.772` | **`+0.405 [+0.303,+0.529]`** | **`+0.427 [+0.322,+0.499]`** | `+0.346` | **`+0.456 [+0.342,+0.560]`** | **`+0.245`** | `+0.146` | **`+0.761 [+0.666,+0.838]`** |
| | `8` | `+0.797` | `+0.408 [+0.315,+0.542]` | `+0.249 [+0.174,+0.321]` | `+0.547` | `+0.480 [+0.395,+0.556]` | `+0.253` | `+0.093` | `+0.707 [+0.554,+0.819]` |
| | `16` | `+0.808` | `+0.510 [+0.468,+0.611]` | `+0.154 [+0.102,+0.232]` | `+0.654` | `+0.591 [+0.545,+0.631]` | `+0.322` | `+0.112` | `+0.869 [+0.820,+0.911]` |
| | **`32`** | `+0.816` | **`+0.529 [+0.509,+0.633]`** | **`+0.107 [+0.064,+0.171]`** | `+0.709` | **`+0.574 [+0.542,+0.605]`** | **`+0.279`** | `+0.090` | **`+0.880 [+0.826,+0.920]`** |
| **Tier 3:** `llama L15 ↔ q3 L23` | `4` | `+0.792` | `+0.294 [+0.178,+0.472]` | `+0.279 [+0.190,+0.353]` | `+0.513` | `+0.314 [+0.188,+0.436]` | `+0.131` | `+0.170` | `+0.752 [+0.637,+0.839]` |
| | `8` | `+0.869` | `+0.431 [+0.354,+0.543]` | `+0.199 [+0.125,+0.273]` | `+0.671` | `+0.467 [+0.380,+0.553]` | `+0.246` | `+0.146` | `+0.748 [+0.653,+0.831]` |
| | `16` | `+0.854` | `+0.531 [+0.478,+0.625]` | `+0.064 [+0.030,+0.117]` | `+0.791` | `+0.564 [+0.514,+0.611]` | `+0.310` | `+0.106` | `+0.852 [+0.787,+0.903]` |
| | **`32`** | `+0.868` | **`+0.608 [+0.571,+0.697]`** | **`+0.067 [+0.031,+0.129]`** | `+0.801` | **`+0.596 [+0.561,+0.629]`** | **`+0.315`** | `+0.129` | **`+0.900 [+0.857,+0.939]`** |
| **Tier 3:** `llama L18 ↔ q14 L27` | `4` | `+0.208` | `+0.047 [+0.032,+0.158]` | `+0.042 [-0.022,+0.110]` | `+0.166` | `+0.263 [+0.153,+0.372]` | `+0.053` | `+0.048` | `+0.580 [+0.378,+0.730]` |
| | `8` | `+0.714` | `+0.178 [+0.121,+0.339]` | `+0.148 [+0.077,+0.220]` | `+0.566` | `+0.350 [+0.269,+0.429]` | `+0.124` | `+0.058` | `+0.743 [+0.616,+0.836]` |
| | `16` | `+0.727` | `+0.288 [+0.225,+0.453]` | `+0.140 [+0.071,+0.213]` | `+0.588` | `+0.393 [+0.332,+0.451]` | `+0.146` | `+0.088` | `+0.762 [+0.637,+0.850]` |
| | **`32`** | `+0.750` | **`+0.326 [+0.282,+0.504]`** | **`+0.097 [+0.040,+0.159]`** | `+0.653` | **`+0.399 [+0.343,+0.451]`** | **`+0.123`** | `+0.058` | **`+0.790 [+0.688,+0.864]`** |
| **Tier 3:** `llama L15 ↔ q14 L27` | `4` | `+0.221` | `+0.041 [+0.021,+0.156]` | `+0.004 [-0.038,+0.052]` | `+0.217` | `+0.179 [+0.054,+0.296]` | `+0.036` | `+0.056` | `+0.689 [+0.547,+0.792]` |
| | `8` | `+0.787` | `+0.125 [+0.104,+0.259]` | `+0.081 [+0.033,+0.135]` | `+0.706` | `+0.302 [+0.231,+0.364]` | `+0.080` | `+0.062` | `+0.799 [+0.714,+0.865]` |
| | `16` | `+0.744` | `+0.217 [+0.169,+0.379]` | `+0.017 [-0.029,+0.065]` | `+0.727` | `+0.359 [+0.301,+0.413]` | `+0.112` | `+0.055` | `+0.774 [+0.668,+0.858]` |
| | `32` | `+0.774` | `+0.306 [+0.270,+0.481]` | `+0.032 [-0.003,+0.074]` | `+0.742` | `+0.392 [+0.342,+0.439]` | `+0.108` | `+0.072` | `+0.847 [+0.786,+0.894]` |

**Backup-route (`bk_s5 ↔ bk_s5`) and cross-route (`r1_s2 ↔ bk_s5`) subspace invariance at `r = 32` (`last_prompt`):**
- `llama L18 ↔ q3 L23`: `bk_s5 ↔ bk_s5` `CKA_br = +0.523`, `Proc_br = +0.574` (`R² = +0.285`); cross-route `r1_s2 ↔ bk_s5` `CKA_br = +0.479`, `Proc_br = +0.566` (`R² = +0.269`, `Δ_spec CKA = +0.106`).
- `llama L15 ↔ q3 L23`: `bk_s5 ↔ bk_s5` `CKA_br = +0.565`, `Proc_br = +0.587`; cross-route `r1_s2 ↔ bk_s5` `CKA_br = +0.566`, `Proc_br = +0.593` (`R² = +0.314`).
- `llama L18 ↔ q14 L27`: `bk_s5 ↔ bk_s5` `CKA_br = +0.414 [+0.327,+0.573]`, `Proc_br = +0.460` (`R² = +0.204`, `Δ_spec CKA = +0.120`); cross-route `r1_s2 ↔ bk_s5` `CKA_br = +0.309`, `Proc_br = +0.415` (`R² = +0.143`).
- `q14 L27 ↔ q3 L23`: `bk_s5 ↔ bk_s5` `CKA_br = +0.353`, `Proc_br = +0.463`; cross-route `r1_s2 ↔ bk_s5` `CKA_br = +0.350`, `Proc_br = +0.411`.

---

## 4. Secondary Results — `mean_ans32` (`S_all3`, `n = 64`)

*(Caveat: `mean_ans32` averages shifts over the first `32` tokens of each model's own greedy `osa_step0` completion, so the input text differs across models.)*

### 4.1 `r = 1` Co-Primary Ladder (`mean_ans32`)

| Pair | Arm Pair | `r_raw` [95% CI] | `r_benres` [95% CI] | `r_partial_full` [95% CI] | `Δ_spec (hb)` [95% CI] | `r_hb_null / r_bb_null` | `3×3` seed `r_benres` range |
|---|---|---:|---:|---:|---:|---:|---:|
| **Tier 2:** `q14 L27 ↔ q3 L23` | `r1_s2 ↔ r1_s2` | `+0.491 [+0.275,+0.644]` | `+0.447 [+0.273,+0.609]` | `+0.667 [+0.505,+0.783]` | `+0.192 [+0.079,+0.312]` | `+0.299 / +0.264` | `[+0.385, +0.586]` |
| `q14 L27 ↔ q3 L23` | `bk_s5 ↔ bk_s5` | `+0.497 [+0.287,+0.650]` | `+0.572 [+0.423,+0.697]` | `+0.650 [+0.450,+0.784]` | `+0.214 [+0.109,+0.332]` | `+0.282 / +0.264` | `[+0.520, +0.663]` |
| **Tier 3:** `llama L15 ↔ q3 L23` | `r1_s2 ↔ r1_s2` | `+0.652 [+0.516,+0.762]` | `+0.432 [+0.237,+0.593]` | `+0.289 [+0.067,+0.500]` | `+0.240 [+0.140,+0.353]` | `+0.412 / +0.257` | `[+0.377, +0.432]` |
| `llama L15 ↔ q3 L23` | `bk_s5 ↔ bk_s5` | `+0.647 [+0.507,+0.758]` | `+0.429 [+0.238,+0.572]` | `+0.234 [-0.043,+0.501]` | `+0.250 [+0.148,+0.356]` | `+0.397 / +0.257` | `[+0.350, +0.431]` |
| **Tier 3:** `llama L18 ↔ q3 L23` | `r1_s2 ↔ r1_s2` | `+0.609 [+0.462,+0.727]` | `+0.400 [+0.218,+0.552]` | `+0.258 [+0.040,+0.476]` | `+0.219 [+0.133,+0.326]` | `+0.389 / +0.225` | `[+0.370, +0.424]` |
| `llama L18 ↔ q3 L23` | `bk_s5 ↔ bk_s5` | `+0.635 [+0.487,+0.752]` | `+0.442 [+0.281,+0.572]` | `+0.305 [+0.032,+0.550]` | `+0.254 [+0.163,+0.357]` | `+0.381 / +0.225` | `[+0.368, +0.456]` |
| **Tier 3:** `llama L15 ↔ q14 L27` | `r1_s2 ↔ r1_s2` | `+0.692 [+0.508,+0.811]` | `+0.094 [-0.136,+0.326]` | `+0.510 [+0.339,+0.680]` | `+0.085 [+0.009,+0.165]` | `+0.607 / +0.510` | `[+0.037, +0.174]` |
| `llama L15 ↔ q14 L27` | `bk_s5 ↔ bk_s5` | `+0.738 [+0.593,+0.836]` | `+0.252 [+0.024,+0.465]` | `+0.442 [+0.269,+0.638]` | `+0.127 [+0.064,+0.203]` | `+0.611 / +0.510` | `[+0.165, +0.314]` |
| **Tier 3:** `llama L18 ↔ q14 L27` | `r1_s2 ↔ r1_s2` | `+0.658 [+0.475,+0.774]` | `+0.074 [-0.142,+0.291]` | `+0.481 [+0.303,+0.676]` | `+0.090 [+0.024,+0.157]` | `+0.568 / +0.468` | `[+0.034, +0.141]` |
| `llama L18 ↔ q14 L27` | `bk_s5 ↔ bk_s5` | `+0.709 [+0.555,+0.815]` | `+0.214 [+0.021,+0.404]` | `+0.494 [+0.326,+0.658]` | `+0.128 [+0.076,+0.187]` | `+0.582 / +0.468` | `[+0.143, +0.273]` |

### 4.2 Subspace Alignment at `mean_ans32` (`r1_s2 ↔ r1_s2`, `r = 4, 8, 16, 32`)

| Pair | `r = 4` `CKA_br / Proc_br / CCA1_br` | `r = 8` `CKA_br / Proc_br / CCA1_br` | `r = 16` `CKA_br / Proc_br / CCA1_br` | `r = 32` `CKA_br` [95% CI] | `r = 32` `CKA Δ_spec` | `r = 32` `Proc cos_br / R²_br` | `r = 32` `CCA ρ1_br` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `q14 L27 ↔ q3 L23` | `+0.205 / +0.249 / +0.504` | `+0.436 / +0.400 / +0.844` | `+0.449 / +0.480 / +0.850` | `+0.502 [+0.474,+0.629]` | `+0.152 [+0.088,+0.210]` | `+0.458 / +0.135` | `+0.887` |
| `llama L15 ↔ q3 L23` | `+0.240 / +0.363 / +0.584` | `+0.345 / +0.456 / +0.791` | `+0.460 / +0.514 / +0.866` | `+0.498 [+0.501,+0.627]` | `+0.154 [+0.084,+0.237]` | `+0.508 / +0.187` | `+0.809` |
| `llama L18 ↔ q3 L23` | `+0.226 / +0.376 / +0.605` | `+0.381 / +0.422 / +0.776` | `+0.482 / +0.511 / +0.844` | `+0.513 [+0.488,+0.641]` | `+0.123 [+0.046,+0.231]` | `+0.496 / +0.175` | `+0.816` |
| `llama L15 ↔ q14 L27` | `+0.034 / +0.156 / +0.333` | `+0.248 / +0.361 / +0.741` | `+0.321 / +0.426 / +0.867` | `+0.378 [+0.350,+0.534]` | `+0.128 [+0.069,+0.181]` | `+0.445 / +0.120` | `+0.804` |
| `llama L18 ↔ q14 L27` | `+0.081 / +0.205 / +0.523` | `+0.286 / +0.334 / +0.762` | `+0.355 / +0.385 / +0.853` | `+0.416 [+0.384,+0.566]` | `+0.151 [+0.099,+0.192]` | `+0.425 / +0.103` | `+0.809` |

*(At `mean_ans32`, Qwen own-benign-basis `Q_ben` `r = 32` CKA is `+0.537 [+0.448, +0.694]`, confirming benign fine-tunes also share substantial answer-token geometry, though `Δ_spec` remains strictly positive (`+0.123` to `+0.174`) across all five pairs.)*

---

## 5. Depth Grids (`3 × 3`) & Prompt-Set Sensitivity (`n = 72`, `n = 63`)

### 5.1 `3 × 3` Depth Grids (`last_prompt`, `r1_s2 ↔ r1_s2`, `r_raw / r_benres / r_partial_full`)

- **`llama (L15, L18, L21) ↔ q3 (L20, L23, L26)`:**
  - `L15`: `L20 +0.764/+0.220/+0.228`, `L23 +0.755/+0.049/+0.258`, `L26 +0.821/+0.160/+0.509`
  - `L18`: `L20 +0.763/+0.521/+0.273`, `L23 +0.736/+0.380/+0.331`, `L26 +0.794/+0.417/+0.542`
  - `L21`: `L20 +0.669/+0.694/+0.278`, `L23 +0.645/+0.556/+0.415`, `L26 +0.681/+0.557/+0.484`
  - Pattern: benign-residualized alignment increases smoothly with Llama depth (`L15 → L18 → L21`, peaking at `r_benres = +0.694 [+0.534, +0.797]` at `L21 ↔ L20`) and partial correlation peaks at deeper Qwen layers (`L26`, `+0.484–+0.542`).
- **`q14 (L24, L27, L30) ↔ q3 (L20, L23, L26)`:**
  - `L24`: `L20 +0.159/-0.099/-0.023`, `L23 +0.226/-0.127/-0.105`, `L26 +0.388/+0.016/-0.249`
  - `L27`: `L20 -0.389/+0.002/-0.054`, `L23 -0.307/-0.111/-0.197`, `L26 -0.219/+0.174/-0.124`
  - `L30`: `L20 +0.611/+0.205/+0.236`, `L23 +0.660/+0.139/+0.428`, **`L26 +0.766/+0.338/+0.435`** (`Δ_spec = +0.628`)
- **`llama (L15, L18, L21) ↔ q14 (L24, L27, L30)`:**
  - At `q14 L30` (`e_1(LP) = 27.7%`), `r_raw` jumps to `+0.827` (`L15`), `+0.800` (`L18`), `+0.746` (`L21`) with `r_partial_full = +0.300 / +0.259 / +0.267` and `Δ_spec = +0.062 / +0.078 / +0.255`, while `r_benres` remains near zero (`-0.037 / -0.028 / +0.040`) because `q14 L30` benign alignment is also high (`|cos(u_1(r1), u_1(ben))| = 0.560`).

### 5.2 Prompt-Set Sensitivity (`n = 64` vs. `n = 63` without `hel-gen-27` vs. `n = 72` pairwise-clean)

| Pair (`r1_s2 ↔ r1_s2`) | `last_prompt` `n = 64` `r_raw / r_benres / r_part` | `last_prompt` `n = 63` (no `hel-gen-27`) | `last_prompt` `n = 72` (pairwise-clean) | `mean_ans32` `n = 64 / 63 / 72` `r_benres` |
|---|---:|---:|---:|---:|
| `llama L18 ↔ q3 L23` | `+0.736 / +0.380 / +0.331` | `+0.734 / +0.366 / +0.328` | `+0.728 / +0.401 / +0.406` | `+0.400 / +0.409 / +0.330` |
| `llama L15 ↔ q3 L23` | `+0.755 / +0.049 / +0.258` | `+0.752 / +0.045 / +0.257` | `+0.751 / +0.124 / +0.329` | `+0.432 / +0.445 / +0.364` |
| `q14 L27 ↔ q3 L23` | `-0.307 / -0.111 / -0.197` | `-0.296 / -0.126 / -0.201` | `-0.275 / -0.058 / -0.172` | `+0.447 / +0.448 / +0.417` |

Excluding the single driving-keyword prompt (`hel-gen-27`, `n = 63`) or expanding to the pairwise-clean set (`n = 72`) leaves all primary estimates unchanged within `±0.02–0.08`.
