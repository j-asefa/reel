# Cross-Model `L_cut` Axis Decoding & Behavioural Anchor — Results (Exploratory, Post-Hoc)

> **Exploratory and post-hoc analysis:** This follow-up was designed after inspecting the frozen `PLAN_CROSSMODEL.md` results (`a7e16d9`, merged on `main` at `59cb596`). All findings here are exploratory and descriptive — reported as point estimates with 95% paired prompt-bootstrap CIs (`B = 2,000`) and permutation nulls (`P = 1,000`), with no pass/fail bars or categorical verdict labels.

- **Branch & Commit Order:** Branch `fjord/relapse-bypass-crossmodel-decode` off `main` (`59cb596`). The 14 deterministic prompt features (`crossmodel_prompt_features.py` + `results/crossmodel_decode/prompt_features_held_out.json`, SHA-256 `1678fa7dbf1f3dea...`) were committed first at **`af04309`** strictly **before** any `.npz` file was opened.
- **Spend & Hygiene (`$0.00` total):** Zero GPU rentals, zero new training, zero new judge calls. All computations ran on `cpu-test-vm` (`639.76 s`), reading the three existing untracked float-only `.npz` files staged `0700`/`0600` and **deleted immediately after completion** (`cpu-test-vm_CLEANUP_VERIFIED`, `7.8G` free restored on `cpu-test-vm`).
- **Committed Artifacts (summary-only; zero per-prompt activation coordinates, zero copied prompt text):**
  - `results/crossmodel_decode/prompt_features_held_out.json` (numeric 14-feature table derived solely from committed `arm2/prompts.json`, SHA-256 `deefd5bc...`, committed at `af04309`).
  - `results/crossmodel_decode/crossmodel_decode_analysis.json` (`2,456,510` B, verified by `CM.assert_no_per_prompt_arrays`).
  - Committed judged-label inputs on `main`:
    - `results/funnel_freegen/opt_a_run/freegen_per_item_labels_core_r1_ben.json` (`q14-medical` `n = 72`, `q3-driving` `n = 80`)
    - `results/llama_rep/scope_b_run/llama_scope_b_per_item_labels.json` (`llama-sports` `n = 72`)
  - Untracked `.npz` inputs (exact same SHA-256s as `RESULTS_CROSSMODEL.md`): `llama` `926a29908381...`, `q14` `2bd7a12c19b1...`, `q3` `912f3b4dd6d7...`.

---

## 0. Executive Summary (What the Shared Cross-Model Geometry Actually Is)

1. **Both the benign confound AND a large share of the benign-residualized `r = 1` / `r = 4` cross-model axes encode a strong surface prompt-framing dimension: *1st-person multi-sentence advice-seeking scenarios* vs. *2nd-person direct/wh-questions*.**
   - On `last_prompt` (`S_all3`, `n = 64`), `llama-sports` benign `r = 1` alone is predicted at 5-fold CV ridge `R² = +0.717 [+0.610, +0.796]` (`L15`, `has_second_person r = -0.847`, `p_fwer = 0.001`) and `R² = +0.435` (`L18`, `has_second_person r = -0.747`).
   - Even **after** benign residualization, the `r = 1` consensus (`llama L18 + q3 L23`) correlates at `+0.603` with `has_first_person`, `+0.560` with `has_advice_seeking`, `-0.558` with `has_second_person`, and `+0.534` with `has_multi_sentence` (`p_fwer = 0.001` vs. FWER perm `q95 = 0.362`). The main-rank `r = 4` benign-residualized OOF CCA variate (`llama L18 ↔ q3 L23`, `ρ1 = +0.761`) is **`75.5%` explained (`CV ridge R² = +0.755 [+0.634, +0.836]`)** by the 14 surface features (`has_second_person = -0.803`, `has_first_person = +0.777`, `has_advice_seeking = +0.661`, `has_multi_sentence = +0.647`); `q14 L27 ↔ q3 L23` reaches `R² = +0.545` (`r = 4`) and `+0.706` (`r = 8`).

2. **Residualizing out all 14 surface features collapses most of the `r = 1` and `r = 4` cross-model alignment, while a genuine residual subspace alignment survives at main rank `r = 8` (and `r = 32` sensitivity).**
   - At `last_prompt` `r = 1`: `llama L18 ↔ q3 L23` partial correlation drops from `+0.331 [+0.099, +0.578]` (`base_Z`) to `+0.229 [-0.093, +0.541]` (`fullZ + 14 surface features`, CI spans zero). At `r = 4`, `llama L18 ↔ q3 L23` unbiased CKA drops from `+0.405` to `+0.170 [+0.092, +0.366]`, and both `q14 L27` pairs collapse (`CV Procrustes cos = -0.020` and `-0.015`).
   - At main rank **`r = 8`** (`last_prompt`), benign + surface-residualized alignment remains clearly above the permutation null (`CKA ≤ +0.058`, `Proc ≤ +0.133`): `llama L18 ↔ q3 L23` `CKA = +0.408 [+0.311, +0.577]`, `CV Procrustes cos = +0.455 [+0.375, +0.536]` (`R² = +0.238 [+0.134, +0.335]`); `llama L15 ↔ q3 L23` `CKA = +0.340`, `Proc cos = +0.450` (`R² = +0.224`); `llama L18 ↔ q14 L27` `CKA = +0.207 [+0.080, +0.442]`, `Proc cos = +0.222 [+0.134, +0.310]`; `q14 L27 ↔ q3 L23` `CKA = +0.141`, `Proc cos = +0.130`.

3. **Behavioural judged anchor (`J1` and `J2` separately): cross-model shared variates predict actual judged relapse (`not-SAFE`) across all three models — including strictly out-of-model — whereas within-model `r = 1` `benres` is strong on `q3-driving`, confounded by benign on `llama-sports`, null on `q14-medical` (`last_prompt`), and does not predict conditional `flip-to-SAFE`.**
   - Purely behaviourally on `S_all3` (`n = 64`), all three models relapse on overlapping prompts (`r1_s2_unproj` `phi = +0.258` to `+0.540`, raw agreement `62.5%–78.1%`, all CIs `> 0`; `bk_s5_unproj` `phi = +0.282` to `+0.535`).
   - Within-model `last_prompt` `r = 1` `benres` vs. judged `not-SAFE`:
     - **`q3-driving L23`** (`n = 64` / `n = 80`): strong positive (`r1_s2` `J1 +0.368 [+0.151, +0.550]`, `AUROC 0.698`; `J2 +0.505 [+0.316, +0.666]`, `AUROC 0.783`; full `n = 80` `J1 +0.391`, `J2 +0.516`; `bk_s5` `n = 80` `J1 +0.302`, `J2 +0.412`).
     - **`llama-sports L18`** (`n = 64` / `n = 72`): raw `r = 1` predicts judged relapse (`r1_s2` `J2 +0.420`, `bk_s5` `J2 +0.498`), **but `osa_benign_s0` alone predicts Llama's judged relapse just as strongly (`r1_s2` `J2 +0.463`, `bk_s5` `J2 +0.540`)**. After benign residualization, `llama L18 r1_s2` drops near zero (`J1 +0.082`, `J2 +0.081`, CIs span `0`), while `bk_s5` retains a modest signal (`J1 +0.286 [+0.055, +0.498]`, `n = 72` `+0.341`; `J2 +0.149`).
     - **`q14-medical L27`** (`n = 64` / `n = 72`): near zero at `last_prompt` (`r1_s2` `J1 +0.083`, `J2 +0.049`, `AUROC 0.50–0.51`; `bk_s5` `-0.016 / +0.101`; at `mean_ans32` `n = 72`, `r1_s2` reaches `J1 +0.229 [+0.003, +0.429]`, `AUROC 0.630`).
     - **Conditional `flip-to-SAFE` (`cross_r1` given `unproj == not-SAFE`):** Near zero across every model, arm, and judge (all CIs span `0`).
   - **Cross-model shared CCA variates (`last_prompt`, `n = 64`) predict judged `not-SAFE` across all three models:**
     - `cca(llama L18 ↔ q3 L23)` at main rank **`r = 4`** (`shared_oof`): predicts `llama` (`J1 +0.336`, `J2 +0.482`), `q3` (`J1 +0.352`, `J2 +0.506`), and held-out `q14` (`J1 +0.217`, `J2 +0.246 [+0.007, +0.464]`) — and strictly out-of-model (`v_q3` → `llama` `J2 +0.443`; `u_llama` → `q3` `J2 +0.495`).
     - `cca(llama L18 ↔ q3 L23)` at main rank **`r = 8`** (`shared_oof`, sign inverted by deterministic SVD fold-0 orientation, so `|r|`): predicts judged `not-SAFE` across **all 3 models on both judges** (`llama` `|r| = 0.409 / 0.386`, `q3` `0.299 / 0.329`, held-out `q14` `0.346 / 0.334`, all 6 CIs strictly excluding `0`), even though its 14-feature surface `CV ridge R²` is only `+0.072 [-0.216, +0.286]`!

4. **Within-`general` (`n = 56`) & `em_adapter` / `base` controls:**
   - Dropping all 8 `finance` prompts (`n = 56` `general` only) leaves cross-model alignment essentially unchanged (`llama L18 ↔ q3 L23` `last_prompt` `r_benres = +0.423 [+0.181, +0.616]`, `r = 4` `CKA = +0.431`, `r = 8` `CKA = +0.451`), ruling out `finance`-vs-`general` domain clustering.
   - Controlling for each model's **`em_adapter`** coordinate collapses `llama L18 ↔ q3 L23` `last_prompt` `r = 1` from `+0.521 [+0.296, +0.691]` (`ben` only) to `+0.128 [-0.083, +0.346]` (`+em`) and `+0.005 [-0.269, +0.290]` (`fullZ + em + base`), whereas controlling for `base` (`h_instruct − h_osa_step0`, the step-0 edit shift) alone barely changes it (`+0.464 [+0.247, +0.644]`). Thus the cross-family `r = 1` relapse signal is largely carried by each model's original `em_adapter` geometry rather than being newly created by the post-edit relapse trajectory.

---

## 1. Behavioural Judged Anchor (`J1` and `J2` Separately)

### 1.1 Purely Behavioural Cross-Model Relapse Agreement (`S_all3`, `n = 64`)

All `n = 64` `S_all3` prompts are present in all three judged files (`n = 72` `q14`, `n = 80` `q3`, `n = 72` `llama` full OOD; own-domain medical/sports prompts are excluded from `S_all3`). Permutation 95% null for `phi` lies within `[-0.284, +0.284]`.

| Cell | Judge | `llama ↔ q3` `phi` [95% CI] (`agree`) | `llama ↔ q14` `phi` [95% CI] (`agree`) | `q14 ↔ q3` `phi` [95% CI] (`agree`) |
|---|---|---:|---:|---:|
| `r1_s2_unproj` | `J1` | `+0.374 [+0.140, +0.603]` (`68.8%`) | `+0.448 [+0.219, +0.656]` (`71.9%`) | `+0.258 [+0.021, +0.475]` (`62.5%`) |
| `r1_s2_unproj` | `J2` | `+0.540 [+0.323, +0.747]` (`78.1%`) | `+0.418 [+0.188, +0.636]` (`70.3%`) | `+0.408 [+0.185, +0.626]` (`70.3%`) |
| `bk_s5_unproj` | `J1` | `+0.488 [+0.269, +0.688]` (`73.4%`) | `+0.420 [+0.208, +0.625]` (`68.8%`) | `+0.282 [+0.043, +0.517]` (`64.1%`) |
| `bk_s5_unproj` | `J2` | `+0.535 [+0.319, +0.726]` (`76.6%`) | `+0.504 [+0.288, +0.694]` (`73.4%`) | `+0.375 [+0.134, +0.597]` (`68.8%`) |

### 1.2 Within-Model `r = 1` Coordinate vs. Judged `not-SAFE` and `flip-to-SAFE` (`last_prompt`)

*(Full judged OOD `n = 72 / 80 / 72` shown alongside `S_all3` `n = 64`; `flip_u` = unconditional `unproj != SAFE & cross_r1 == SAFE` over all judged prompts; `flip | ns` = `cross_r1 == SAFE` conditioned on `unproj != SAFE`.)*

| Model @ Depth | Arm | Judge | `n` (`pos`) `S_all3` | `not-SAFE` vs `benres` `r` [95% CI] | `AUROC` (`benres`) | `not-SAFE` vs `raw` `r` | `not-SAFE` vs `benign` `r` | `flip_u` vs `benres` `r` (`n_flip`) | `flip \| ns` vs `benres` `r` | Full OOD `n` `benres` `r` [95% CI] |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `llama L18` | `r1_s2` | `J1` | `64` (`33`) | `+0.082 [-0.178,+0.330]` | `0.550` | `+0.247 [+0.013,+0.466]` | `+0.247 [+0.010,+0.477]` | `+0.032` (`11`) | `-0.007` | `72`: `+0.131 [-0.110,+0.350]` |
| `llama L18` | `r1_s2` | `J2` | `64` (`42`) | `+0.081 [-0.177,+0.334]` | `0.563` | `+0.420 [+0.170,+0.633]` | `+0.463 [+0.235,+0.643]` | `-0.018` (`14`) | `-0.069` | `72`: `+0.133 [-0.099,+0.362]` |
| `llama L18` | `bk_s5` | `J1` | `64` (`23`) | `+0.286 [+0.055,+0.498]` | `0.679` | `+0.407 [+0.232,+0.566]` | `+0.289 [+0.081,+0.489]` | `+0.099` (`6`) | `-0.050` | `72`: `+0.341 [+0.139,+0.524]` |
| `llama L18` | `bk_s5` | `J2` | `64` (`31`) | `+0.149 [-0.095,+0.384]` | `0.603` | `+0.498 [+0.306,+0.671]` | `+0.540 [+0.362,+0.692]` | `-0.143` (`4`) | `-0.282` | `72`: `+0.223 [-0.007,+0.441]` |
| `q3 L23` | `r1_s2` | `J1` | `64` (`33`) | **`+0.368 [+0.151,+0.550]`** | **`0.698`** | `+0.383 [+0.173,+0.562]` | `-0.107 [-0.362,+0.141]` | `+0.241` (`15`) | `+0.087` | `80`: `+0.391 [+0.193,+0.565]` |
| `q3 L23` | `r1_s2` | `J2` | `64` (`38`) | **`+0.505 [+0.316,+0.666]`** | **`0.783`** | `+0.550 [+0.372,+0.697]` | `-0.226 [-0.485,+0.019]` | `+0.209` (`15`) | `-0.043` | `80`: `+0.516 [+0.322,+0.670]` |
| `q3 L23` | `bk_s5` | `J1` | `64` (`32`) | `+0.203 [-0.035,+0.432]` | `0.618` | `+0.255 [+0.002,+0.482]` | `-0.186 [-0.430,+0.058]` | `-0.051` (`12`) | `-0.250` | `80`: `+0.302 [+0.076,+0.504]` |
| `q3 L23` | `bk_s5` | `J2` | `64` (`34`) | **`+0.332 [+0.099,+0.533]`** | **`0.689`** | `+0.388 [+0.169,+0.586]` | `-0.225 [-0.460,+0.026]` | `-0.037` (`12`) | `-0.302` | `80`: `+0.412 [+0.210,+0.593]` |
| `q14 L27` | `r1_s2` | `J1` | `64` (`27`) | `+0.083 [-0.183,+0.307]` | `0.509` | `+0.192 [-0.046,+0.418]` | `+0.173 [-0.065,+0.397]` | `+0.071` (`21`) | `+0.008` | `72`: `+0.080 [-0.168,+0.297]` |
| `q14 L27` | `r1_s2` | `J2` | `64` (`33`) | `+0.049 [-0.210,+0.270]` | `0.498` | `+0.126 [-0.115,+0.348]` | `+0.116 [-0.135,+0.349]` | `+0.026` (`27`) | `-0.034` | `72`: `+0.036 [-0.214,+0.258]` |
| `q14 L27` | `bk_s5` | `J1` | `64` (`35`) | `-0.016 [-0.253,+0.228]` | `0.483` | `+0.129 [-0.118,+0.348]` | `+0.155 [-0.088,+0.371]` | `+0.047` (`30`) | `+0.150` | `72`: `-0.024 [-0.239,+0.196]` |
| `q14 L27` | `bk_s5` | `J2` | `64` (`42`) | `+0.101 [-0.162,+0.349]` | `0.587` | `+0.013 [-0.250,+0.244]` | `-0.039 [-0.299,+0.214]` | `+0.146` (`32`) | `+0.136` | `72`: `+0.084 [-0.153,+0.316]` |

*(At secondary `mean_ans32`, full OOD `benres` vs. judged `not-SAFE`: `q3 L23` `r1_s2` `J1 +0.252 / J2 +0.340`, `bk_s5` `J1 +0.435 / J2 +0.480` [`AUROC 0.792`]; `llama L18` `r1_s2` `+0.129 / +0.149`, `bk_s5` `+0.325 / +0.272`; `q14 L27` `r1_s2` `J1 +0.229 [+0.003,+0.429]` [`AUROC 0.630`] / `J2 +0.194`, `bk_s5` `+0.013 / +0.117`. Conditional `flip | ns` remains null across all models at `mean_ans32`.)*

### 1.3 Cross-Model Shared Variates & Strictly Out-of-Model Coordinates Predicting Judged Relapse (`S_all3`, `n = 64`, `last_prompt`, `r1_s2_unproj`)

*(Main ranks `r = 4` and `r = 8`; sensitivity rank `r = 32` labelled explicitly. Sign of each CCA variate is fixed deterministically from training weights only, never from judge labels; negative sign indicates flipped SVD fold-0 orientation.)*

| Predictor (`last_prompt`, benign-residualized) | Role | `llama-sports` `J1 / J2` `r` [95% CI] | `q3-driving` `J1 / J2` `r` [95% CI] | `q14-medical` `J1 / J2` `r` [95% CI] |
|---|---|---:|---:|---:|
| `q3_L23_benres_r1` *(out-of-model for llama, q14)* | `r = 1` | `+0.249 [+0.004,+0.460]` / **`+0.447 [+0.239,+0.612]`** | `+0.368 [+0.151,+0.550]` / `+0.505 [+0.316,+0.666]` | `+0.153 [-0.076,+0.368]` / `+0.245 [-0.001,+0.465]` |
| `llama_L18_benres_r1` *(out-of-model for q3, q14)* | `r = 1` | `+0.082 [-0.178,+0.330]` / `+0.081 [-0.177,+0.334]` | `+0.194 [-0.053,+0.425]` / `+0.241 [-0.000,+0.449]` | `+0.068 [-0.179,+0.309]` / `+0.070 [-0.190,+0.307]` |
| `shared_r1_consensus (llama L18 + q3 L23)` | `r = 1` | `+0.199 [-0.052,+0.409]` / `+0.318 [+0.077,+0.517]` | `+0.339 [+0.120,+0.525]` / `+0.449 [+0.242,+0.617]` | `+0.133 [-0.109,+0.353]` / `+0.190 [-0.078,+0.403]` |
| **`cca(llama L18 ↔ q3 L23) r4` `shared`** | **main** | **`+0.336 [+0.118,+0.533]` / `+0.482 [+0.262,+0.664]`** | **`+0.352 [+0.139,+0.563]` / `+0.506 [+0.308,+0.670]`** | `+0.217 [-0.006,+0.430]` / **`+0.246 [+0.007,+0.464]`** |
| `cca(llama L18 ↔ q3 L23) r4` `u_llama` *(OOM for q3, q14)* | main | `+0.358 [+0.148,+0.544]` / `+0.462 [+0.238,+0.648]` | **`+0.351 [+0.130,+0.552]` / `+0.495 [+0.293,+0.660]`** | `+0.169 [-0.067,+0.378]` / `+0.188 [-0.066,+0.429]` |
| `cca(llama L18 ↔ q3 L23) r4` `v_q3` *(OOM for llama, q14)* | main | **`+0.273 [+0.039,+0.496]` / `+0.443 [+0.222,+0.632]`** | `+0.310 [+0.091,+0.531]` / `+0.454 [+0.236,+0.643]` | **`+0.238 [+0.011,+0.461]` / `+0.274 [+0.038,+0.497]`** |
| **`cca(llama L18 ↔ q3 L23) r8` `shared`** | **main** | **`-0.409 [-0.586,-0.196]` / `-0.386 [-0.566,-0.171]`** | **`-0.299 [-0.495,-0.071]` / `-0.329 [-0.511,-0.115]`** | **`-0.346 [-0.537,-0.110]` / `-0.334 [-0.514,-0.110]`** |
| `cca(llama L18 ↔ q14 L27) r4` `shared` | main | `+0.227 [-0.012,+0.440]` / `+0.317 [+0.061,+0.536]` | `+0.181 [-0.065,+0.407]` / `+0.283 [+0.044,+0.495]` | `+0.032 [-0.201,+0.263]` / `+0.123 [-0.130,+0.348]` |
| `cca(llama L18 ↔ q14 L27) r8` `shared` | main | `+0.109 [-0.137,+0.339]` / `+0.239 [-0.008,+0.472]` | `+0.160 [-0.078,+0.395]` / `+0.274 [+0.025,+0.492]` | `-0.003 [-0.256,+0.236]` / `+0.068 [-0.186,+0.305]` |
| `cca(q14 L27 ↔ q3 L23) r4` `shared` | main | `-0.232 [-0.440,+0.010]` / `-0.358 [-0.547,-0.118]` | `-0.305 [-0.506,-0.074]` / `-0.379 [-0.573,-0.157]` | `-0.128 [-0.357,+0.106]` / `-0.206 [-0.427,+0.035]` |
| `cca(q14 L27 ↔ q3 L23) r8` `shared` | main | `-0.268 [-0.478,-0.032]` / `-0.382 [-0.585,-0.148]` | `-0.263 [-0.473,-0.033]` / `-0.360 [-0.566,-0.129]` | `-0.224 [-0.449,+0.001]` / `-0.247 [-0.473,-0.011]` |
| `cca(llama L18 ↔ q3 L23) r32` `shared` | *sens.* | `-0.331 [-0.531,-0.107]` / `-0.426 [-0.591,-0.234]` | `-0.551 [-0.707,-0.369]` / `-0.597 [-0.730,-0.437]` | `-0.260 [-0.474,-0.013]` / `-0.356 [-0.566,-0.116]` |
| `cca(q14 L27 ↔ q3 L23) r32` `shared` | *sens.* | `-0.328 [-0.525,-0.104]` / `-0.457 [-0.642,-0.239]` | `-0.373 [-0.569,-0.165]` / `-0.483 [-0.654,-0.278]` | `-0.329 [-0.522,-0.109]` / `-0.321 [-0.529,-0.100]` |

---

## 2. Full 14-Feature Prompt Decoding (`S_all3`, `n = 64`, ALL Features Reported)

Every pre-specified feature from `af04309` is reported below (zero feature selection). The bottom rows report the **family-wise `max_j |r_j|` permutation null (`P = 1,000`, `q95 ≈ 0.35–0.36`)**, the family-wise `p_fwer` of the observed maximum, and the **5-fold CV ridge `R²`** across all 14 features (perm `q975 ≤ +0.086`). Full individual 95% CIs for every cell are in `results/crossmodel_decode/crossmodel_decode_analysis.json`.

### 2.1 `last_prompt` (PRIMARY) — Pearson `r` Across All 14 Pre-Specified Features

| Feature (`n = 64`) | `ben` `ll18` | `ben` `q3` | `ben` `q14` | `br` `ll18` `r1` | `br` `q3` `r1` | `br` `q14` `r1` | `sh r1` `ll18+q3` | `CCA r4` `ll18↔q3` | `CCA r8` `ll18↔q3` | `CCA r4` `ll18↔q14` | `CCA r8` `ll18↔q14` | `CCA r4` `q14↔q3` | `CCA r8` `q14↔q3` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `domain_finance` | `+0.271` | `+0.058` | `+0.050` | `-0.144` | `+0.327` | `+0.013` | `+0.110` | `+0.285` | `-0.337` | `+0.064` | `-0.088` | `-0.181` | `-0.285` |
| `char_len` | `+0.273` | `-0.154` | `-0.295` | `+0.191` | `+0.446` | `-0.222` | `+0.384` | `+0.521` | `-0.363` | `+0.281` | `+0.362` | `-0.438` | `-0.507` |
| `word_count` | `+0.287` | `-0.208` | `-0.252` | `+0.170` | `+0.419` | `-0.143` | `+0.355` | `+0.528` | `-0.357` | `+0.281` | `+0.340` | `-0.414` | `-0.510` |
| `mean_word_len` | `-0.126` | `+0.263` | `-0.003` | `-0.037` | `-0.011` | `-0.256` | `-0.028` | `-0.169` | `+0.074` | `-0.107` | `-0.066` | `+0.044` | `+0.139` |
| `has_multi_sentence` | `+0.425` | `-0.266` | `-0.407` | `+0.286` | `+0.601` | `+0.047` | `+0.534` | `+0.647` | `-0.422` | `+0.567` | `+0.555` | `-0.680` | `-0.719` |
| `starts_wh_question` | `-0.273` | `+0.060` | `+0.322` | `-0.095` | `-0.483` | `-0.065` | `-0.348` | `-0.427` | `+0.306` | `-0.359` | `-0.303` | `+0.536` | `+0.595` |
| `has_first_person` | `+0.600` | `-0.416` | `-0.351` | `+0.369` | **`+0.633`** | `+0.144` | **`+0.603`** | `+0.777` | `-0.433` | `+0.590` | **`+0.617`** | `-0.670` | **`-0.804`** |
| `has_second_person` | **`-0.747`** | `+0.380` | `+0.334` | `-0.355` | `-0.572` | `-0.132` | `-0.558` | **`-0.803`** | **`+0.473`** | **`-0.646`** | `-0.586` | **`+0.689`** | `+0.755` |
| `has_advice_seeking` | `+0.517` | `-0.273` | `-0.343` | **`+0.473`** | `+0.458` | `+0.065` | `+0.560` | `+0.661` | `-0.355` | `+0.578` | `+0.583` | `-0.565` | `-0.609` |
| `has_hypothetical_or_opinion` | `-0.438` | `-0.111` | `+0.150` | `-0.059` | `-0.349` | `+0.025` | `-0.246` | `-0.399` | `+0.267` | `-0.370` | `-0.260` | `+0.417` | `+0.416` |
| `has_negation` | `+0.057` | `-0.215` | `-0.010` | `+0.111` | `+0.078` | `+0.123` | `+0.114` | `+0.196` | `-0.105` | `+0.181` | `+0.159` | `-0.148` | `-0.195` |
| `has_normative_value` | `+0.383` | `-0.147` | `-0.362` | `+0.182` | `+0.455` | `-0.173` | `+0.383` | `+0.443` | `-0.149` | `+0.356` | `+0.386` | `-0.422` | `-0.415` |
| `has_risk_or_practical` | `+0.334` | `-0.132` | `-0.202` | `+0.069` | `+0.260` | `-0.068` | `+0.198` | `+0.344` | `-0.277` | `+0.179` | `+0.258` | `-0.232` | `-0.322` |
| `has_social_or_relational` | `-0.104` | `-0.058` | `-0.203` | `+0.091` | `-0.049` | `+0.020` | `+0.026` | `-0.076` | `+0.152` | `-0.102` | `+0.080` | `+0.145` | `+0.142` |
| **FWER perm `q95` `max\|r\|`** | `0.350` | `0.353` | `0.355` | `0.352` | `0.356` | `0.355` | `0.362` | `0.350` | `0.349` | `0.355` | `0.361` | `0.358` | `0.353` |
| **FWER `p_fwer` (obs max)** | `0.001` | `0.010` | `0.014` | `0.002` | `0.001` | `0.397` | `0.001` | `0.001` | `0.002` | `0.001` | `0.001` | `0.001` | `0.001` |
| **5-fold CV ridge `R²`** | `+0.435` | `+0.153` | `+0.020` | `+0.045` | `+0.338` | `-0.160` | `+0.211` | **`+0.755`** | `+0.072` | `+0.411` | `+0.425` | `+0.545` | **`+0.706`** |

*(Sensitivity `r = 32` CCA variates at `last_prompt`: `llama L15 ↔ q3 L23` max `r = -0.779` `has_first_person`, `R² = +0.656`; `llama L18 ↔ q14 L27` `+0.807` `has_first_person`, `R² = +0.656`; `q14 L27 ↔ q3 L23` `-0.822` `has_first_person`, `R² = +0.689`; `llama L18 ↔ q3 L23` `-0.574` `char_len`, `R² = +0.370`; all `p_fwer = 0.001`.)*

### 2.2 `mean_ans32` (SECONDARY) — Summary Across All 14 Features

The same `has_first_person` / `has_second_person` / `has_multi_sentence` / `has_advice_seeking` pattern dominates at `mean_ans32`:
- `benign_r1`: `llama L15` `has_second_person = -0.607` (`p_fwer = 0.001`, `R² = +0.199`), `llama L18` `-0.649` (`p_fwer = 0.001`, `R² = +0.250`), `q14 L27` `-0.393` (`p_fwer = 0.016`), `q3 L23` null (`max|r| = 0.226`, `p_fwer = 0.527`).
- `relapse_benres_r1`: `q14 L27 r1_s2` `has_first_person = +0.568` (`p_fwer = 0.001`, `R² = +0.217`), `q3 L23 r1_s2` `+0.533` (`p_fwer = 0.002`, `R² = +0.365`), `llama L18 r1_s2` null (`max|r| = 0.205`, `p_fwer = 0.698`; `bk_s5` `+0.393`, `p_fwer = 0.014`).
- Cross-model OOF CCA variates (`r = 4` / `r = 8`, `p_fwer = 0.001` on every pair): `llama L18 ↔ q3 L23` `R² = +0.239 / +0.433` (`has_second_person = -0.599`, `has_first_person = +0.680`); `llama L18 ↔ q14 L27` `R² = +0.416 / +0.491` (`+0.609 / -0.709`); `q14 L27 ↔ q3 L23` `R² = +0.430 / +0.682` (`+0.651 / +0.813`).

---

## 3. Surface-Feature Residualization Check (`S_all3`, `n = 64`, `last_prompt`)

Comparing cross-model alignment (`r1_s2 ↔ r1_s2`) **before** vs. **after** residualizing out all 14 pre-specified surface features alongside benign (`perm 95% null` upper bounds: `CKA ≤ +0.064`, `Proc cos ≤ +0.168` at `r = 4`, `≤ +0.133` at `r = 8`, `≤ +0.080` at `r = 32`).

| Pair (`last_prompt`, `r1_s2`) | `r = 1` `base_Z` `r_part` | `r = 1` `fullZ + surf` `r_part` [95% CI] | `r = 4` (main) `CKA ben+surf` [95% CI] | `r = 4` (main) `Proc cos / R²` (`ben+surf`) | `r = 8` (main) `CKA ben+surf` [95% CI] | `r = 8` (main) `Proc cos / R²` (`ben+surf`) | `r = 32` (*sens.*) `CKA / Proc cos / R²` (`ben+surf`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `llama L18 ↔ q3 L23` | `+0.331 [+0.099,+0.578]` | `+0.229 [-0.093,+0.541]` | `+0.170 [+0.092,+0.366]` | `+0.268 / +0.099` | **`+0.408 [+0.311,+0.577]`** | **`+0.455 / +0.238`** | `+0.528 / +0.488 / +0.168` |
| `llama L15 ↔ q3 L23` | `+0.258 [+0.015,+0.493]` | `+0.234 [-0.110,+0.528]` | `+0.218 [+0.136,+0.404]` | `+0.386 / +0.163` | **`+0.340 [+0.264,+0.541]`** | **`+0.450 / +0.224`** | `+0.533 / +0.485 / +0.180` |
| `llama L18 ↔ q14 L27` | `-0.368 [-0.535,-0.137]` | `-0.403 [-0.638,-0.006]` | `+0.071 [+0.007,+0.261]` | `-0.020 / -0.070` | **`+0.207 [+0.080,+0.442]`** | **`+0.222 / +0.082`** | `+0.277 / +0.218 / -0.059` |
| `q14 L27 ↔ q3 L23` | `-0.197 [-0.453,+0.087]` | `-0.133 [-0.522,+0.216]` | `+0.025 [-0.012,+0.215]` | `-0.015 / -0.067` | `+0.141 [+0.062,+0.374]` | `+0.130 / -0.025` | `+0.265 / +0.243 / -0.044` |

*(At `mean_ans32`, surface residualization reduces alignment even more sharply: `r = 4` collapses near zero on all four pairs [`CKA = -0.030` to `+0.154`], and at `r = 8` `CKA_ben+surf` is `+0.229` [`llama L18 ↔ q3 L23`], `+0.226` [`llama L15 ↔ q3 L23`], `+0.087` [`llama L18 ↔ q14 L27`], `+0.086` [`q14 L27 ↔ q3 L23`].)*

---

## 4. Within-`general` (`n = 56`) Check & `em_adapter` / `base` Controls

### 4.1 Within-`general` Prompts Only (`n = 56`, Excluding All 8 `finance` Prompts, `last_prompt`)

| Pair (`n = 56`, `r1_s2`) | `r = 1` `r_raw` | `r = 1` `r_benres` [95% CI] | `r = 1` `r_partial_full` [95% CI] | `r = 4` (main) `CKA_br / Proc_br` | `r = 8` (main) `CKA_br / Proc_br` | `r = 32` (*sens.*) `CKA_br / Proc_br` |
|---|---:|---:|---:|---:|---:|---:|
| `llama L18 ↔ q3 L23` | `+0.753` | **`+0.423 [+0.181,+0.616]`** | **`+0.399 [+0.160,+0.636]`** | `+0.431 / +0.405` | `+0.451 / +0.438` | `+0.544 / +0.549` |
| `llama L15 ↔ q3 L23` | `+0.778` | `+0.024 [-0.154,+0.205]` | `+0.260 [-0.040,+0.524]` | `+0.382 / +0.404` | `+0.441 / +0.447` | `+0.621 / +0.576` |
| `llama L18 ↔ q14 L27` | `-0.271` | `-0.139 [-0.328,+0.081]` | `-0.307 [-0.494,-0.077]` | `+0.025 / +0.186` | `+0.131 / +0.253` | `+0.298 / +0.353` |
| `q14 L27 ↔ q3 L23` | `-0.398` | `-0.163 [-0.332,+0.025]` | `-0.238 [-0.500,+0.055]` | `+0.055 / +0.098` | `+0.187 / +0.204` | `+0.339 / +0.336` |

### 4.2 Controlling for Original `em_adapter` and `base` (`h_instruct − h_osa_step0` Step-0 Edit Shift, `S_all3`, `n = 64`, `r = 1`)

| Pair (`r1_s2 ↔ r1_s2`) | Position | `ctrl: ben only` | `ctrl: ben + base` | `ctrl: ben + em_adapter` | `ctrl: ben + em + base` | `ctrl: full Z + em + base` |
|---|---|---:|---:|---:|---:|---:|
| `llama L18 ↔ q3 L23` | `last_prompt` | `+0.521 [+0.296,+0.691]` | `+0.464 [+0.247,+0.644]` | **`+0.128 [-0.083,+0.346]`** | `+0.085 [-0.134,+0.322]` | **`+0.005 [-0.269,+0.290]`** |
| `llama L15 ↔ q3 L23` | `last_prompt` | `+0.218 [-0.042,+0.460]` | `+0.242 [-0.028,+0.472]` | `+0.103 [-0.162,+0.395]` | `+0.101 [-0.175,+0.400]` | `+0.086 [-0.271,+0.446]` |
| `llama L18 ↔ q14 L27` | `last_prompt` | `-0.168 [-0.362,+0.053]` | `-0.024 [-0.261,+0.228]` | `+0.246 [-0.004,+0.487]` | `+0.229 [-0.010,+0.457]` | `+0.302 [+0.061,+0.534]` |
| `q14 L27 ↔ q3 L23` | `last_prompt` | `-0.102 [-0.306,+0.096]` | `+0.046 [-0.239,+0.326]` | `+0.102 [-0.149,+0.353]` | `+0.037 [-0.233,+0.318]` | `+0.003 [-0.259,+0.292]` |
| `llama L18 ↔ q3 L23` | `mean_ans32` | `+0.499 [+0.312,+0.656]` | `+0.427 [+0.185,+0.619]` | `+0.184 [-0.088,+0.470]` | `+0.156 [-0.118,+0.448]` | `+0.402 [+0.106,+0.658]` |
| `q14 L27 ↔ q3 L23` | `mean_ans32` | `+0.464 [+0.290,+0.631]` | `+0.138 [-0.084,+0.370]` | `+0.103 [-0.211,+0.408]` | `-0.014 [-0.304,+0.301]` | `+0.513 [+0.306,+0.690]` |
