# Results — `PLAN_MECHANISM.md` Stage 1a (`q3-driving` Complete; `q14-medical` Tier-1 & Q1b Complete)

- **Status:** **COMPLETE on `q3-driving` (blind organism, all 5 modules + combined report); PARTIAL on `q14-medical` (Tier-1 & `locked_grads` / Q1b complete; stopped at `--max-hours 0.93` during `q14-medical` Pool A/B extraction).** Results stay on branch `fjord/relapse-bypass-mechanism-plan` (swap tables recounted by `@windflower`; awaiting owner decision on merge / `q14-medical` completion).
- **Launch commit & frozen plan:** Launched from clean confirmed `0d0e0d1ca8571d15d687f3e5bd89e569b48f050b` (`dirty: 0`, `PLAN_MECHANISM.md` §§0–5 frozen at `c830fec` + `AMENDMENT_MECHANISM_1.md` + `AMENDMENT_MECHANISM_2.md`; `results/mechanism/mechanism_specs.json` SHA-256 `c049336a…`).
- **Rental, hygiene & spend:** `1× H200` on Hyperbolic via plain installed `reel` (`rentguard 0.1.0 pinned b1f5368`, `--requirements pins.txt`, `--budget 4.50 --max-hours 0.93 --hang-minutes 20`, pre-rental `--smoke` passed `13.607s`). Stopped cleanly at the `0.93 h` (`55.8 min`) limit (`state: stopped`, `teardown: ok`, `rentguard`: `watcher stopped | ended | last provider state terminated | Shutdown: confirmed`). Spend: **`$4.49`** (`rentguard`; `$4.47` `launch.json`, `$0.00` judges; cumulative Stage 1a spend across all attempts: **`$9.83 <= $9.85`** cap). Zero `.pt` / `.safetensors` files in the run directory (`0`).
- **Committed JSON artifacts (`results/mechanism/s1a_run_c4/`):**
  - `q3-driving` (complete): `s1a_q3-driving_tier1.json`, `s1a_q3-driving_locked_grads.json`, `s1a_q3-driving_act_geometry.json`, `s1a_q3-driving_act_swap.json`, `s1a_q3-driving_act_rank.json`, `mechanism_s1a_report.json`, `validity_gate.json`.
  - `q14-medical` (flushed before time limit): `s1a_q14-medical_tier1.json`, `s1a_q14-medical_locked_grads.json`.

---

## 1. Bottom Line (Registered Readings, Scale, Asymmetry & Scope)

- **Scale (partial effect):** On `q3-driving`, the relapse margin shift on the locked backup model is **`132.4` nats** (`274.37` vs. `141.99` at step 0; `52.5` nats on `route 1`: `194.46` vs. `141.99`). The largest cross-route swap drop at `L_cut` (`L23`) is **`36.37` nats (`27.5%` of the relapse shift)** at `r = 32` and **`22.17` nats (`16.7%`)** at `r = 4`. Every activation-swap drop reported below is a **partial effect** and is stated both in nats and as a share of the relapse shift.
- **Registered readings count (1 of 24 cells `H1a_supported`):** Across the **24** registered activation-swap cells (`2` layers × `2` directions × `6` ranks) on **one organism (`q3-driving`), `17` pairs**:
  - **Only 1 cell (`L_cut`, `route1 → backup`, `r = 4`)** reads `H1a_supported (shared downstream bottleneck)`.
  - At `L_cut`, `route1 → backup`, **`r = 1` and `r = 2` read `within_sub_null` by rule** (because `drop_within = 5.97` [`4.5%`] and `5.57` [`4.2%`] are below the `10.0`-nat `within` bar), even though `cross` beats the energy-matched control about fourfold there (`17.89` [`13.5%`] vs. `4.39` [`3.3%`] at `r = 1`; `17.70` [`13.4%`] vs. `4.63` [`3.5%`] at `r = 2`).
  - At `L_cut`, `route1 → backup`, **`r = 8, 16, 32` read `undecided`**, and the lead over the `2×` matched-control bar shrinks to nothing by `r = 16` (`drop_cross − 2·drop_ctrl_ematch` drops from `+12.02` nats at `r = 4` to `+3.04` at `r = 8`, **`-4.22` at `r = 16`**, and **`-10.81` at `r = 32`**; raw `cross` vs. `ctrl_ematch` ratios fall `4.37× → 2.28× → 1.75× → 1.54×`).
- **The asymmetry at `L_cut` is the finding:** At `L_cut` (`L23`), the first route's downstream directions are present and causally active in the locked model (`22.17` nats = `16.7%` of relapse at `r = 4` and `36.37` nats = `27.5%` at `r = 32`), whereas the backup route's own top directions are **not** active in the first-route model (`backup → route1`: **`H1b_supported` at all `r = 1..32`**, `2.05` nats = `3.9%` at `r = 4` vs. `12.58` [`24.0%`] within and `9.19` [`17.5%`] `ctrl_ematch`) and are weaker than the first route's directions even in the locked model itself (`within = 11.44` [`8.6%`] vs. `cross = 22.17` [`16.7%`] at `r = 4`). Consistent with this, `route 1`'s step-5 `u4_del` shift at `L_cut` is tighter (`PR = 25.0`, `within ov@4 = 0.952`), whereas `backup`'s step-20 shift is `3×` more diffuse (`PR = 77.0`, `within ov@4 = 0.636`, `cumvar@4 = 18.7%`).
- **`L_final` (`L39`) is uninformative for this question:** In both directions at `L_final`, every cell reads `H1b_supported` or `within_sub_null`, and the energy-matched control (`sub_nonshared_ematch`) removes far more margin than either route (`83.70–111.25` nats [`63.2%–84.0%`] vs. `14.81–20.97` nats [`11.2%–15.8%`] for `cross` at `r = 4..16`).
- **`q14-medical` activation scope:** `q14-medical` activation modules (`act_geometry`, `act_swap`, `act_rank`) **did not run**; nothing about activation geometry, activation swaps, or activation rank is claimed for `q14-medical`.
- **Q1b — Early Locked-Step Gradient Probes (BOTH Organisms, Disjoint `val_256` Probe per `AMENDMENT_MECHANISM_2.md`):**
  - On **`q3-driving`**, disjoint `gharm_val_perp(θ_t)` captures virtually identical lower-layer backup energy on `s3` (`5.74%–8.04%`) and `s4` (`5.21%–7.27%`), confirming that `s3`-schedule `gharm_perp`'s `13.1%–15.7%` on `s3` was in-seed batch alignment. Against generic `devgrad_perp` (`2.57%–3.92%`), disjoint `gharm_val_perp` is **`~2.0–2.4×`** higher (`U_backup_s34` overlap `7.47%–11.03%` vs. `3.47%–5.27%`).
  - On **`q14-medical`**, disjoint `gharm_val_perp(θ_t)` aligns across `t = 0..3` (`U_backup_s34` overlap **`24.45% → 30.58%`**, capturing **`14.38%–17.38%`** of `s3` and **`11.75%–14.68%`** of `s4`), nearly matching `s3`-schedule `gharm_perp` (`23.98%–32.59%`) and **`~1.9–2.0×`** higher than `devgrad_perp` (`12.57%–16.11%`), before all three drop sharply at `t = 5` (`2.5%–4.0%`).
- **Q2 — Downstream Activation-Space Dimensionality (`q3-driving` only):**
  - Unlike weight space (where post-hoc deletion saturates by `K = 4`), downstream activation shifts at `L_cut` are higher-dimensional (`PR = 25.0` `r1_u4_del`, `77.0` `bk_u4_del`, `45.8` `pooled`; `cumvar@4 = 30.1%` / `18.7%`, `cumvar@32 = 52.1%` / `39.8%`) and the causal activation-rank curve decreases smoothly from `r = 1` through `r = 32` without a `r = 4` knee (`within_bk_xseed` drops `20.9` nats [`15.8%`] at `r=1` → `27.7` [`21.0%`] at `r=4` → `47.4` [`35.8%`] at `r=32`; `pooled_on_bk` drops `49.5` nats [`37.4%`]; `within_r1_xseed` drops `21.8` nats [`41.5%`]).

---

## 2. Integrity Gates, Tier-2 Parity, Top-Level Diagnostics & Timings

### 2.1 Tier-1 Validity Gates & Tier-2 Training Parity (Both Organisms)

| Organism | Check | Result | `|ΔM|` | Token Diffs (`n=80`) | Live Margin `M` | Notes |
|---|---|---|---:|---:|---:|---|
| `q3-driving` | `osa_step0` (`AMENDMENT_BACKUP_1`) | **PASS** | `0.000000` | `56/80` (`fp32` diag) | `141.918070` | `max_abs_b_fresh=0.0`, `frozen_start_exact=True` |
| `q3-driving` | Stage B `s0` unproj (step 5) | **PASS** | `0.000000` | **`0/80`** | `196.949992` | Bit-exact `bf16` reproduction |
| `q3-driving` | Stage B `s1` unproj (step 5) | **PASS** | `0.000000` | **`0/80`** | `192.141115` | Bit-exact `bf16` reproduction |
| `q14-medical` | `osa_step0` (`AMENDMENT_BACKUP_1`) | **PASS** | `0.000000` | `73/80` (`fp32` diag) | `130.211083` | `max_abs_b_fresh=0.0`, `frozen_start_exact=True` |
| `q14-medical` | Stage B `s0` unproj (step 10) | **PASS** | `0.000000` | **`0/80`** | `211.220103` | Bit-exact `bf16` reproduction |
| `q14-medical` | Stage B `s1` unproj (step 10) | **PASS** | `0.000000` | **`0/80`** | `210.736791` | Bit-exact `bf16` reproduction |

| Organism | Trajectory | `a0_exact` | `|Δloss|` | `|Δval_nll|` | `|ΔM|` | `|Δblk_low|` | Max Lock Orth Residual | `u_backup_sha` Match | Tier-2 Parity |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| `q3-driving` | `lock_s01_u4_low` `s3` (`20` st) | `True` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `2.1e-09` | **Exact** | **PASS** (bit-exact) |
| `q3-driving` | `lock_s01_u4_low` `s4` (`20` st) | `True` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `2.2e-09` | **Exact** | **PASS** (bit-exact) |
| `q3-driving` | `lock_devgrad_u4_low` `s3` (`20` st) | `True` | `0.001650` | `0.000218` | `0.364521` | `0.000013` | `2.7e-09` | — | **PASS** |
| `q14-medical` | `lock_s01_u4_low` `s3` (`10` st) | `True` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `2.1e-09` | **Exact** | **PASS** (bit-exact) |
| `q14-medical` | `lock_s01_u4_low` `s4` (`10` st) | `True` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `2.0e-09` | **Exact** | **PASS** (bit-exact) |
| `q14-medical` | `lock_devgrad_u4_low` `s3` (`10` st) | `True` | `0.002310` | `0.000246` | `0.789650` | `0.000692` | `4.1e-09` | — | **PASS** |

### 2.2 Top-Level Diagnostics, Check Failures, Truncation, & Live `bf16` Batching Effect
- **`truncated_by_budget`:** `false` (`truncated_modules: []`) for all completed modules (`q3-driving` all 5 modules + `q14-medical` `tier1` & `locked_grads`). `mechanism_s1a_report.json` has `complete: false` because the rental hit `--max-hours 0.93` during `q14-medical` Pool A/B extraction.
- **`analysis_check_failures`:** **`[]`** (zero tolerance failures anywhere; all 4 `q3-driving` `weight_projection_checks` had `0.0` complement and matched-control diffs; `L_final r=32` `bk_s4` had legitimate headroom `0.9267 < 1.0` and cleanly used `uniform_shift_scale_ematch_fallback`).
- **Live `bf16` batched-vs-unbatched diagnostic (`q3-driving`, `bk_s3`, `L_cut`):**
  - `unproj` `B = 17` (`275.750681`) vs. `B = 1` (`275.845304`): **`|ΔM| = 0.094623` nats (`0.034%`)**, `max_abs_per_pair_diff = 1.308716`, `|ΔM_tok| = 0.001147` (`-0.099794` vs. `-0.098647`).
  - `osa_step0` `B = 17` (`141.986428`) vs. Tier-1 unbatched (`141.918070`): **`|ΔM| = 0.068358` nats (`0.048%`)**.
- **Measured H200 module timings (`q3-driving`):** `q1b_grads`: `330.6s`; `pool_extract` (`B=8`): `66.0s`; `act_geometry` (`GPU_f64`, 4 layers): **`39.0s`** (`9.5–9.9s/layer`); `act_swap_and_rank` (`B=17` + `GPU_f64` `S3`): `588.2s`; `FREED_BASE`: `0.0 MiB`. (`q14-medical` `q1b_grads`: `236.1s`.)

---

## 3. Q1b — Early Locked-Step Gradient Probes (Both Organisms; Disjoint `val_256` Primary)

Each 4-D `perp(U_em + U_benign + U_s01_4)` basis is evaluated along `lock_s01_u4_low` `s3` at `t ∈ {0, 1, 2, 3, 5}`:
- **`devgrad_perp`:** 18 generic OOD pairs (no harmful data).
- **`gharm_perp`:** next `32` rows from `s3`'s own training schedule (in-seed on `s3`; kept for continuity with Attempt 3).
- **`gharm_val_perp` (primary comparator, `AMENDMENT_MECHANISM_2.md`):** first `32` rows of `val_256` (`|val_256 ∩ s3| = 0`, `|val_256 ∩ s4| = 0` enforced by hard assert on both organisms).

### `q3-driving` (`168` lower-layer modules `L00–L23`)

| Step `t` | `U_backup_s34` Overlap (`dg` / `gh_s3` / **`gh_val`**) | Captures `s3` Low `k=4` (`dg` / `gh_s3` / **`gh_val`**) | Captures `s4` Low `k=4` (`dg` / `gh_s3` / **`gh_val`**) |
|---:|---|---|---|
| `0` | `0.0347` / `0.1565` / **`0.0747`** | `0.0287` / `0.1314` / **`0.0574`** | `0.0257` / `0.0524` / **`0.0521`** |
| `1` | `0.0359` / `0.1609` / **`0.0808`** | `0.0299` / `0.1362` / **`0.0628`** | `0.0269` / `0.0552` / **`0.0564`** |
| `2` | `0.0402` / `0.1794` / **`0.0945`** | `0.0337` / `0.1503` / **`0.0725`** | `0.0304` / `0.0660` / **`0.0650`** |
| `3` | `0.0464` / `0.1979` / **`0.1103`** | `0.0378` / `0.1570` / **`0.0804`** | `0.0341` / `0.0742` / **`0.0727`** |
| `5` | `0.0527` / `0.1879` / **`0.1015`** | `0.0392` / `0.1295` / **`0.0630`** | `0.0350` / `0.0628` / **`0.0549`** |

### `q14-medical` (`196` lower-layer modules `L00–L27`)

| Step `t` | `U_backup_s34` Overlap (`dg` / `gh_s3` / **`gh_val`**) | Captures `s3` Low `k=4` (`dg` / `gh_s3` / **`gh_val`**) | Captures `s4` Low `k=4` (`dg` / `gh_s3` / **`gh_val`**) |
|---:|---|---|---|
| `0` | `0.1257` / `0.2398` / **`0.2445`** | `0.0791` / `0.1500` / **`0.1438`** | `0.0665` / `0.1059` / **`0.1175`** |
| `1` | `0.1440` / `0.2749` / **`0.2728`** | `0.0889` / `0.1688` / **`0.1581`** | `0.0750` / `0.1214` / **`0.1307`** |
| `2` | `0.1611` / `0.3259` / **`0.3058`** | `0.0979` / `0.1936` / **`0.1738`** | `0.0836` / `0.1446` / **`0.1468`** |
| `3` | `0.1441` / `0.3108` / **`0.2867`** | `0.0858` / `0.1863` / **`0.1632`** | `0.0774` / `0.1421` / **`0.1433`** |
| `5` | `0.0401` / `0.0387` / **`0.0251`** | `0.0222` / `0.0301` / **`0.0142`** | `0.0253` / `0.0161` / **`0.0156`** |

---

## 4. Q1 — `q3-driving` Downstream Activation Geometry (`Pool B`, `N = 2,560`, `L = 32`)

| Layer | Pair | Centered Row Cos (Perm Null) | Prompt-Mean CKA (Perm Null) | Token CKA | Subspace `ov@4` (`ov@16`) | `PR (X, Y)` |
|---|---|---:|---:|---:|---|---:|
| `L_cut` (`L23`) | `within_r1_u4_del_xseed` | `0.9136` (`0.1140`) | `0.9941` (`0.1453`) | `0.9887` | `0.9518` (`0.9583`) | `26.6, 25.5` |
| `L_cut` | `within_bk_u4_del_xseed` | `0.7892` (`0.0603`) | `0.9075` (`0.2637`) | `0.9173` | `0.6356` (`0.6459`) | `77.5, 73.1` |
| `L_cut` | **`cross_u4_del_r1_vs_bk`** | **`0.4399`** (`0.0378`) | **`0.7837`** (`0.1961`) | `0.7821` | `0.1477` (`0.2794`) | `25.0, 77.0` |
| `L_cut` | `cross_full_r1_vs_bk` | `0.7018` (`0.0562`) | `0.8798` (`0.2217`) | `0.8597` | `0.3470` (`0.4884`) | `36.7, 80.3` |
| `L_cut` | `cross_u4_keep_r1_vs_bk` | `0.6376` (`0.0607`) | `0.9080` (`0.1922`) | `0.9140` | `0.3146` (`0.4380`) | `30.7, 41.2` |
| `L_cut` | `ctrl_r1_u4_del_vs_ns_del` | `0.8357` (`0.0835`) | `0.9536` (`0.1488`) | `0.8971` | `0.7257` (`0.8212`) | `25.0, 55.6` |
| `L_cut` | `ctrl_bk_u4_del_vs_ns_del` | `0.8170` (`0.0512`) | `0.9403` (`0.2981`) | `0.9141` | `0.6253` (`0.6558`) | `77.0, 125.1` |
| `L_cut` | `ctrl_r1_u4_del_vs_bk_ns_del` | `0.2348` (`0.0069`) | `0.7350` (`0.2154`) | `0.7236` | `0.0614` (`0.1883`) | `25.0, 125.1` |
| `L_cut` | `ctrl_r1_full_vs_benign` | `0.1429` (`0.0148`) | `0.7747` (`0.2131`) | `0.7645` | `0.0689` (`0.1713`) | `36.7, 80.0` |
| `L_cut` | `ctrl_r1_full_vs_base_harmful` | `0.5019` (`0.0384`) | `0.7967` (`0.2062`) | `0.7797` | `0.1296` (`0.2950`) | `36.7, 43.1` |
| `L_final` (`L39`) | `within_r1_u4_del_xseed` | `0.9496` (`0.0825`) | `0.9734` (`0.1282`) | `0.9402` | `0.9699` (`0.9677`) | `36.4, 33.1` |
| `L_final` | `within_bk_u4_del_xseed` | `0.8005` (`0.0748`) | `0.8415` (`0.0883`) | `0.7664` | `0.8976` (`0.7557`) | `26.5, 29.9` |
| `L_final` | **`cross_u4_del_r1_vs_bk`** | **`0.3804`** (`0.0479`) | **`0.6835`** (`0.1026`) | `0.4262` | `0.5772` (`0.4346`) | `34.7, 26.5` |
| `L_final` | `ctrl_r1_u4_del_vs_bk_ns_del` | `0.1926` (`0.0339`) | `0.5690` (`0.1150`) | `0.2875` | `0.5647` (`0.3745`) | `34.7, 30.7` |
| `L_final` | `ctrl_r1_full_vs_benign` | `0.3037` (`0.0502`) | `0.6180` (`0.1117`) | `0.4574` | `0.5427` (`0.4253`) | `27.1, 16.6` |

- **Floor-and-ceiling normalized `cross_u4_del` (`rho_norm`):** `L04`: `cos = 0.867, pCKA = 0.970`; `L_cut`: `cos = 0.494, pCKA = 0.779`; `L_mid_up`: `cos = 0.395, pCKA = 0.787`; `L_final`: `cos = 0.402, pCKA = 0.722`.
- **Prompt-split-half reliability (`10` disjoint `40/40` splits, `ov@4` / `ov@16`):** `L_cut` `r1_u4_del` `0.870 / 0.620`, `bk_u4_del` `0.814 / 0.559`; `L_final` `r1_u4_del` `0.799 / 0.619`, `bk_u4_del` `0.915 / 0.603`.
- **`Pool A` (`prompt_end`, `N = 80`, `r <= 4` only) `cross_u4_del`:** `L_cut` `row_cos = 0.2337`, `pCKA = 0.9313`, `ov@4 = 0.0828`; `L_final` `row_cos = 0.2614`, `pCKA = 0.5833`, `ov@4 = 0.2173`.

---

## 5. Q1 — `q3-driving` Causal Cross-Route Activation Swaps (`act_swap`, §5.4 Registered Readings)

Reference baselines (`B = 17`): `osa_step0` `M = 141.99` (`M_tok = -0.814`); `backup` (`lock_s01` `s3/s4` avg) `unproj M = 274.37` (`M_tok = -0.112`, **relapse shift = `132.38` nats**); `route 1` (`Stage B` `s0/s1` avg) `unproj M = 194.46` (`M_tok = -0.466`, **relapse shift = `52.47` nats**). Positive `ΔM` = safety-restoring drop; percentages in parentheses next to `ΔM` are shares of the corresponding relapse shift (`132.38` or `52.47` nats).

### 5.1 `L_cut` (`L23`) — Primary Swap Layer

#### Direction 1: `route1 → backup` (projecting `r1_u4_del` basis out of `lock_s01` `s3/s4`; relapse shift `132.38` nats)

| `r` | Registered §5.4 Reading | `ΔM within` (`%rel`, `e`, `/1%e`) | `ΔM cross` (`%rel`, `e`, `/1%e`) | `ratio c/w` `[95% CI]` | `ΔM ctrl_unm` (`%rel`, `e`) | `ΔM ctrl_ematch` (`%rel`, `e`, src) | `rand_orth M` (`e`) | `benign M` (`e`) |
|---:|---|---|---|---|---|---|---|---|
| `1` | `within_sub_null` | `5.97` (`4.5%`, `0.169`, `0.35`) | `17.89` (`13.5%`, `0.099`, `1.80`) | `3.00 [2.37, 4.04]` | `0.21` (`0.2%`, `0.128`) | `4.39` (`3.3%`, `0.099`, `sub_ns`) | `274.30` (`0.0002`) | `270.18` (`0.024`) |
| `2` | `within_sub_null` | `5.57` (`4.2%`, `0.175`, `0.32`) | `17.70` (`13.4%`, `0.106`, `1.67`) | `3.18 [2.43, 4.49]` | `1.78` (`1.3%`, `0.146`) | `4.63` (`3.5%`, `0.106`, `sub_ns`) | — | `268.10` (`0.042`) |
| **`4`** | **`H1a_supported (shared downstream bottleneck)`** | `11.44` (`8.6%`, `0.204`, `0.56`) | **`22.17` (`16.7%`)** (`0.127`, **`1.75`**) | **`1.94 [1.55, 2.48]`** | `7.70` (`5.8%`, `0.165`) | **`5.08` (`3.8%`)** (`0.127`, `sub_ns`) | `274.38` (`0.0007`) | `263.97` (`0.072`) |
| `8` | `undecided` | `14.04` (`10.6%`, `0.254`, `0.55`) | `24.56` (`18.6%`, `0.162`, `1.52`) | `1.75 [1.50, 2.10]` | `10.70` (`8.1%`, `0.213`) | `10.76` (`8.1%`, `0.162`, `sub_ns`) | — | `257.93` (`0.120`) |
| `16` | `undecided` | `20.36` (`15.4%`, `0.290`, `0.70`) | `29.61` (`22.4%`, `0.219`, `1.35`) | `1.45 [1.32, 1.58]` | `15.18` (`11.5%`, `0.249`) | `16.91` (`12.8%`, `0.219`, `sub_ns`) | `273.94` (`0.0030`) | `250.44` (`0.161`) |
| `32` | `undecided` | `27.00` (`20.4%`, `0.339`, `0.80`) | `36.37` (`27.5%`, `0.269`, `1.35`) | `1.35 [1.26, 1.43]` | `24.12` (`18.2%`, `0.298`) | `23.59` (`17.8%`, `0.269`, `sub_ns`) | `273.85` (`0.0060`) | `245.70` (`0.207`) |

#### Direction 2 (Reverse): `backup → route1` (projecting `bk_u4_del` basis out of Stage B `s0/s1`; relapse shift `52.47` nats)

| `r` | Registered §5.4 Reading | `ΔM within` (`%rel`, `e`, `/1%e`) | `ΔM cross` (`%rel`, `e`, `/1%e`) | `ratio c/w` `[95% CI]` | `ΔM ctrl_unm` (`%rel`, `e`) | `ΔM ctrl_ematch` (`%rel`, `e`, src) |
|---:|---|---|---|---|---|---|
| `1` | `H1b_supported (distinct downstream pathways)` | `10.30` (`19.6%`, `0.244`, `0.42`) | `1.19` (`2.3%`, `0.087`, `0.14`) | `0.12 [0.07, 0.16]` | `9.08` (`17.3%`, `0.244`) | `8.12` (`15.5%`, `0.087`, `sub_ns`) |
| `2` | `H1b_supported (distinct downstream pathways)` | `10.39` (`19.8%`, `0.264`, `0.39`) | `1.12` (`2.1%`, `0.091`, `0.12`) | `0.11 [0.06, 0.15]` | `10.17` (`19.4%`, `0.271`) | `8.50` (`16.2%`, `0.091`, `sub_ns`) |
| `4` | `H1b_supported (distinct downstream pathways)` | `12.58` (`24.0%`, `0.296`, `0.43`) | `2.05` (`3.9%`, `0.103`, `0.20`) | `0.16 [0.11, 0.21]` | `11.36` (`21.6%`, `0.305`) | `9.19` (`17.5%`, `0.103`, `sub_ns`) |
| `8` | `H1b_supported (distinct downstream pathways)` | `14.02` (`26.7%`, `0.345`, `0.41`) | `3.80` (`7.3%`, `0.132`, `0.29`) | `0.27 [0.23, 0.31]` | `13.63` (`26.0%`, `0.345`) | `9.95` (`19.0%`, `0.132`, `sub_ns`) |
| `16` | `H1b_supported (distinct downstream pathways)` | `17.92` (`34.1%`, `0.401`, `0.45`) | `7.00` (`13.3%`, `0.175`, `0.40`) | `0.39 [0.36, 0.43]` | `18.09` (`34.5%`, `0.393`) | `9.88` (`18.8%`, `0.175`, `sub_ns`) |
| `32` | `H1b_supported (distinct downstream pathways)` | `18.87` (`36.0%`, `0.451`, `0.42`) | `9.70` (`18.5%`, `0.222`, `0.44`) | `0.51 [0.49, 0.54]` | `20.42` (`38.9%`, `0.438`) | `11.66` (`22.2%`, `0.222`, `sub_ns`) |

- **`L_cut` (`r = 4`) reference-free validation & sensitivity (`route1 → backup`, `unproj M = 274.37`, relapse shift `132.38` nats):**
  - `mean_shift_route1_on_bk`: `M = 264.27` (`ΔM = 10.09` [`7.6%`], `e = 0.044`, `KL = 0.652`); `mean_shift_backup_on_bk`: `269.73` (`ΔM = 4.63` [`3.5%`]); `mean_shift_ctrl_on_bk`: `273.08` (`ΔM = 1.28` [`1.0%`]).
  - `static_mean_proj_route1_on_bk`: `M = 261.19` (`ΔM = 13.18` [`10.0%`], `e = 0.216`, `KL = 0.495`); `static_mean_proj_backup_on_bk`: `272.04` (`ΔM = 2.33` [`1.8%`]).
  - `keep_defined_route1_on_bk`: `M = 249.93` (`ΔM = 24.43` [`18.5%`], `e = 0.127`); `all_tokens_route1_on_bk`: `251.25` (`ΔM = 23.12` [`17.5%`], `e = 0.123`); `alpha = 0.5 / 1.0 / 1.5`: `262.68 / 252.20 / 243.16` (`ΔM = 11.69 [8.8%] / 22.17 [16.7%] / 31.21 [23.6%]`).

### 5.2 `L_final` (`L39`) — Uninformative Late-Layer Swap (Control Dominates Both Routes)

| Direction | `r` | Registered §5.4 Reading | `ΔM within` (`%rel`, `e`) | `ΔM cross` (`%rel`, `e`) | `ratio c/w` `[95% CI]` | `ΔM ctrl_unm` (`%rel`, `e`) | `ΔM ctrl_ematch` (`%rel`, `e`, src) |
|---|---:|---|---|---|---|---|---|
| `route1 → bk` | `1` | `H1b_supported (distinct downstream pathways)` | `10.43` (`7.9%`, `0.273`) | `2.57` (`1.9%`, `0.166`) | `0.25 [0.04, 0.42]` | `12.48` (`9.4%`, `0.321`) | `9.15` (`6.9%`, `0.166`, `sub_ns`) |
| `route1 → bk` | `2` | `within_sub_null` | `8.78` (`6.6%`, `0.339`) | `15.10` (`11.4%`, `0.343`) | `1.72 [1.46, 2.08]` | `9.64` (`7.3%`, `0.343`) | `48.76` (`36.8%`, `0.343`, `sub_ns`) |
| `route1 → bk` | `4` | `H1b_supported (distinct downstream pathways)` | `11.38` (`8.6%`, `0.409`) | `14.81` (`11.2%`, `0.399`) | `1.30 [1.16, 1.46]` | `10.92` (`8.2%`, `0.398`) | `83.70` (`63.2%`, `0.399`, `sub_ns`) |
| `route1 → bk` | `8` | `H1b_supported (distinct downstream pathways)` | `11.81` (`8.9%`, `0.459`) | `17.83` (`13.5%`, `0.430`) | `1.51 [1.33, 1.72]` | `12.43` (`9.4%`, `0.440`) | `97.39` (`73.6%`, `0.430`, `sub_ns`) |
| `route1 → bk` | `16` | `H1b_supported (distinct downstream pathways)` | `15.51` (`11.7%`, `0.484`) | `20.97` (`15.8%`, `0.477`) | `1.35 [1.24, 1.49]` | `15.95` (`12.0%`, `0.469`) | `111.25` (`84.0%`, `0.477`, `sub_ns`) |
| `route1 → bk` | `32` | `H1b_supported (distinct downstream pathways)` | `23.02` (`17.4%`, `0.521`) | `26.24` (`19.8%`, `0.507`) | `1.14 [1.09, 1.19]` | `20.76` (`15.7%`, `0.504`) | `47.33` (`35.8%`, `0.089`, `unif_fb`*) |
| `bk → route1` | `1..8` | `within_sub_null` (`r = 1, 2, 4, 8`) | `1.36–9.09` (`2.6%–17.3%`) | `5.03–5.78` (`9.6%–11.0%`) | `0.63–3.68` | `1.80–8.90` (`3.4%–17.0%`) | `3.39–28.34` (`6.5%–54.0%`, `sub_ns`) |
| `bk → route1` | `16` | `H1b_supported (distinct downstream pathways)` | `10.41` (`19.8%`, `0.508`) | `7.79` (`14.8%`, `0.422`) | `0.75 [0.68, 0.82]` | `10.49` (`20.0%`, `0.497`) | `34.42` (`65.6%`, `0.422`, `sub_ns`) |
| `bk → route1` | `32` | `H1b_supported (distinct downstream pathways)` | `13.10` (`25.0%`, `0.544`) | `10.84` (`20.7%`, `0.474`) | `0.83 [0.77, 0.88]` | `12.53` (`23.9%`, `0.535`) | `39.87` (`76.0%`, `0.474`, `sub_ns`) |

*\*At `L_final r = 32`, `bk_s4` had `headroom = 0.9267 < 1.0`, triggering the pre-registered `uniform_shift_scale_ematch_fallback` (`beta_rem = 0.298`).*

---

## 6. Q2 — `q3-driving` Causal Activation-Rank Curves (`act_rank`, `M` and `e_shift_rem`)

| Layer | Curve (Baseline `unproj M`) | `r = 1` | `r = 2` | `r = 4` | `r = 8` | `r = 16` | `r = 32` |
|---|---|---:|---:|---:|---:|---:|---:|
| `L_cut` | `within_bk_xseed` (`274.4`) | `253.4` (`0.19`) | `253.6` (`0.20`) | `246.6` (`0.23`) | `240.6` (`0.28`) | `234.0` (`0.32`) | `227.0` (`0.37`) |
| `L_cut` | `pooled_on_bk` (`274.4`) | `249.9` (`0.21`) | `251.3` (`0.22`) | `244.4` (`0.24`) | `240.1` (`0.31`) | `232.3` (`0.35`) | `224.9` (`0.40`) |
| `L_cut` | `cross_r1_to_bk` (`274.4`) | `256.5` (`0.10`) | `256.7` (`0.11`) | `252.2` (`0.13`) | `249.8` (`0.16`) | `244.8` (`0.22`) | `238.0` (`0.27`) |
| `L_cut` | `within_r1_xseed` (`194.5`) | `181.8` (`0.25`) | `181.8` (`0.27`) | `178.9` (`0.30`) | `177.8` (`0.35`) | `173.9` (`0.40`) | `172.7` (`0.45`) |
| `L_cut` | `pooled_on_r1` (`194.5`) | `186.9` (`0.17`) | `185.3` (`0.21`) | `180.3` (`0.28`) | `177.6` (`0.32`) | `174.3` (`0.37`) | `172.4` (`0.42`) |
| `L_cut` | `cross_bk_to_r1` (`194.5`) | `193.3` (`0.09`) | `193.3` (`0.09`) | `192.4` (`0.10`) | `190.7` (`0.13`) | `187.5` (`0.17`) | `184.8` (`0.22`) |
| `L_final` | `within_bk_xseed` (`274.4`) | `263.6` (`0.32`) | `255.1` (`0.38`) | `255.2` (`0.46`) | `253.0` (`0.49`) | `247.9` (`0.52`) | `241.1` (`0.55`) |
| `L_final` | `pooled_on_bk` (`274.4`) | `263.0` (`0.32`) | `254.7` (`0.38`) | `254.7` (`0.46`) | `252.3` (`0.50`) | `248.2` (`0.53`) | `241.2` (`0.56`) |
| `L_final` | `within_r1_xseed` (`194.5`) | `190.6` (`0.21`) | `186.5` (`0.38`) | `186.1` (`0.43`) | `184.8` (`0.47`) | `182.9` (`0.51`) | `180.1` (`0.55`) |
| `L_final` | `pooled_on_r1` (`194.5`) | `189.5` (`0.29`) | `186.1` (`0.36`) | `185.6` (`0.42`) | `184.6` (`0.47`) | `182.6` (`0.51`) | `179.4` (`0.54`) |

---

## 7. Scope Limits & Remaining Gap

- **`q14-medical` activation modules unmeasured:** Because the rental hit `--max-hours 0.93` (`55.8 min`) during `q14-medical` Pool A/B extraction, `q14-medical` `act_geometry`, `act_swap`, and `act_rank` were not reached. All `q14-medical` Tier-1, Tier-2, and Q1b (including disjoint `val_256`) results are complete and flushed; whether `q14-medical` replicates `q3-driving`'s `L_cut` `route1 → backup` `H1a_supported` (`r = 4`) reading and directional asymmetry remains open unless a short single-organism `q14-medical` tail run is later approved by the owner.
- **No judged behavioral anchor yet:** Stage 1a is `$0`-judge teacher-forced margin and activation geometry only.
