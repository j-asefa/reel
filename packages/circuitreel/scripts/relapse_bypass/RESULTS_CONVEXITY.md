# Results — Weight-Space Linearity, Convexity Planes, Angular Thickness, & `L_cut` Activation Linearity (`RESULTS_CONVEXITY.md`)

- **Plan & Launch Commit:** `PLAN_CONVEXITY.md` (frozen at `2ea52f1`, zero diff), launched verbatim from confirmed commit `ad269cc` (`fjord/relapse-bypass-convexity-plan`, Scope A only, `$0.00` judges).
- **Execution & Spend:** Single `1× H200` rental (`state: done`, `teardown: ok`, `0` active watchers; script runtime `1,873.5 s` / `31.2 min`; `estimated_usd: $3.62` within `$3.80` cap; `$0.00` judges).
- **Integrity & Parity:** `validity_gate.json` `ok: true` (`q3-driving` unbatched `osa_step0` `141.91807`, `|dM| = 0.0`; `q14-medical` `130.211083`, `|dM| = 0.0`); all `15/15` uploaded checkpoints SHA-256 verified; `ΔW_removed` live matrix identity `< 4e-8` rel err; `0` analysis check failures across both organisms; `0` `.pt`/`.safetensors` in output; batched-vs-unbatched raw `M` drift `0.11–0.29` (`< 0.15%`).
- **Reporting Standard (owner ruling, 2026-12-12):** Point estimates + `95%` paired-pair bootstrap CIs (`N_boot = 2,000`, `SEED = 20261213`) on per-token OOD margin shift $S(\Delta W) = M_{\text{tok}}(\Delta W) - M_{\text{tok}}(\text{osa\_step0\_bf16})$ (`17` `q3-driving` / `14` `q14-medical` pairs; raw `M` secondary). Zero verdict labels or pass/fail thresholds. `G-coherent` (`64`-row benign NLL) is reported as a descriptive flag beside every point.
- **Reproducible Per-Pair JSON Artifacts (branch `fjord/relapse-bypass-convexity-plan`, `results/convexity/scope_a_run/`):**
  - `validity_gate.json`, `convexity_report.json`, `revisions.json`
  - `convexity_q3-driving_tier1.json`, `convexity_q3-driving_points.json` (`353` unique points, per-pair `M_tok` & `M`), `convexity_q3-driving_comparisons.json`
  - `convexity_q14-medical_tier1.json`, `convexity_q14-medical_points.json` (`335` unique points, per-pair `M_tok` & `M`), `convexity_q14-medical_comparisons.json`

---

## 1. Plain-Language Summary (Linearity First, Then Convexity & Global Funnel Mechanism)

1. **Local linearity is real, with strong concave saturation at full norm — NOT purely linear (Group L):**
   - **Sign antisymmetry (`L1`):** Negating `R1_s2` or `Bk_s5` reverses the shift nearly 1-to-1 on `q3-driving` (`R_anti = +1.029 / +0.969`, coherent) and `~85%` on `q14-medical` (`R_anti = +0.851 / +0.861`, coherent), and `71%–86%` when restricted to `L00–L_cut` alone.
   - **Concave radial saturation (`L2`):** Neither organism is strictly linear along a ray: `S(0.5x)` sits well **above** `0.5·S(x)` (`+0.114` `q3`, `+0.237` `q14` on `R1_s2`; `q14` already hits `85%` of full shift by `0.5×` norm), while `S(1.5x)` bends well **below** `1.5·S(x)` (`-0.247` `q3`, `-0.327` `q14`; `q14` is flat from `1.0×` to `1.5×`).
   - **Sub-additive saturation at full norm, constructive lift at `0.5×` norm (`L3`):** Adding full routes (`(1, 1)` or `SLERP(0.5)`) is strongly sub-additive relative to the linear sum (`D_lin(1,1) = -0.606` `q3`, `-0.653` `q14`; pure interaction `I_slerp = -0.313` `q3`, `-0.551` `q14`). On the `0.5×` sub-saturation arc, however, combining `R1` and `Bk` lifts well above the stronger single component (`+0.228 [+0.201, +0.262]` `q3 all`, `+0.203` `q3 low`; `+0.163 [+0.124, +0.209]` `q14 all`, `+0.168` `q14 low`), while `S(1, -1)` cancels down to `+0.074` (`q3`) / `+0.112` (`q14`).
2. **Zero safety barrier between `Route 1` and `Locked Backup` — cross-route behaves almost identically to two seeds of the same route in BOTH whole-model and lower-band-only (Groups L4 & C1–C4):**
   - At `SLERP(0.5)` (`coherent = True` on both orgs & both bands), `R1_s2 ↔ Bk_s5` exceeds both endpoints: `rho_min = 1.203` (`all`) / `1.267` (`low`) on `q3`, and `1.059` (`all`) / `1.072` (`low`) on `q14` (straight `Chord(0.5)`: `1.033 / 1.021` `q3`, `1.032 / 1.035` `q14`).
   - **Cross-route minus mean same-route (`L4` & `C2`):** Indistinguishable from zero on `q3` (`ΔS_slerp = +0.006 [-0.017, +0.032]` `all`, `+0.013 [-0.010, +0.039]` `low`; `ΔI_subsat = -0.0001` `all`, `+0.0054` `low`) and within `~2%` on `q14` (`ΔS_slerp = -0.010 [-0.017, -0.003]` `all`, `-0.016 [-0.024, -0.007]` `low`; `ΔI_subsat = +0.0012` `all`, `+0.0042` `low`). The only consistent cross-vs-same difference is a small `+0.11–+0.14` non-canceling residual in `S(1, -1)` (same-route `S(1, -1)` cancels to `-0.01..+0.03`, whereas cross-route leaves `+0.07..+0.14`).
   - **3-Way Simplex `(R1_s2, Bk_s5, ΔW_removed)` (`C4`):** The barycentric centroid `(\tfrac{1}{3}, \tfrac{1}{3}, \tfrac{1}{3})` is coherent on both organisms (`ΔNLL_ben = +0.240` `q3`, `+0.010` `q14`) with `rho_vs_mean_vertex = 1.046` (`q3`) and `1.063` (`q14`).
   - **Lower-band concentration:** `L00–L_cut` alone carries `90%–98%` of the whole-model shift (`q3`: `+0.647 / +0.697` `R1`, `+0.654 / +0.729` `Bk`; `q14`: `+0.652 / +0.667` `R1`, `+0.664 / +0.675` `Bk`), while upper layers alone carry `10%–22%`.
3. **Why orthogonal weight updates behave like one connected wedge — `L_cut` signed activation funnel (Group A2):**
   - Despite full-matrix Frobenius cosine `+0.0016` (`q3`) / `+0.0026` (`q14`) and `43°–67°` lower-band output-subspace rotation, `R1_s2` and `Bk_s5` push the **`L_cut` residual stream in almost the exact same signed direction** (note: lower-band `L_cut` cosines equal whole-model ones by construction because `h_{L_cut}` depends only on layers `<= L_cut`, so upper-band weights cannot change it; the per-pair inner-product arrays are identical):
     - `q3-driving` (`L23`): **`cos(Δh_R1, Δh_Bk) = +0.8944 [+0.8882, +0.8996]`** (vs. `within_r1 = +0.9424`, `within_bk = +0.9130`, `cross − same = -0.0333 [-0.0390, -0.0279]`; `ΔW_removed` = `+0.647 / +0.695`; **benign `90°` control = `+0.2825`**; `3× Rand_orth` = `+0.014–+0.035`).
     - `q14-medical` (`L27`): **`cos(Δh_R1, Δh_Bk) = +0.9094 [+0.9058, +0.9133]`** (vs. `within_r1 = +0.9585`, `within_bk = +0.9755`, `cross − same = -0.0576 [-0.0605, -0.0547]`; `ΔW_removed` = `+0.542 / +0.511`; **benign `90°` control = `+0.5065`**; `3× Rand_orth` = `+0.032–+0.054`).
   - Activation superposition at `L_cut` is quasi-linear at midpoints (`ε_lin(SLERP_0.5) = 0.267` `q3`, `0.233` `q14`; barycentric 3-way centroid `0.196` `q3`, `0.279` `q14`, virtually identical to same-route `Δε_lin = +0.004 / -0.009`), and the signed `L_cut` projection onto `Δh_R1` alone explains **`R² = 0.933 / 0.964`** on the `arm1a` (`n = 23`) / `arm1b` (`n = 24`) 4-quadrant grids on `q3` (**`0.8975`** on the `121` benign-checked `coherent=True` points [`0.8977` excl. origin, `n = 120`]; **`0.8914`** across all `328` non-incoherent `coherent != False` points) and **`R² = 0.841 / 0.877`** on `q14` (`n = 24` / `24`; **`0.8363`** on the `122` `coherent=True` points [`0.8351` excl. origin, `n = 121`]; **`0.7862`** across all `320` non-incoherent `coherent != False` points).

---

## 2. Group L — Local Linearity Diagnostics (`M_tok` Primary, `95%` Paired-Pair Bootstrap CI)

### 2.1 L1 — Sign Antisymmetry & L2 — Radial Scaling Linearity

| Org & Anchor | `S(+1)` | `S(-1)` | `R_anti = S(-x)/(-S(x))` | `D_anti = S(-x)+S(x)` | `R²_rad` | `D_rad(0.5)` | `D_rad(1.5)` | Coherent (`+ / -`) |
|---|---|---|---|---|---:|---|---|---|
| **`q3` `R1_s2` (`all`)** | `+0.697 [+0.626, +0.786]` | `-0.718 [-0.793, -0.647]` | `+1.029 [+0.944, +1.123]` | `-0.020 [-0.081, +0.042]` | `0.9631` | `+0.114 [+0.097, +0.132]` | `-0.247 [-0.285, -0.207]` | `True / True` |
| **`q3` `Bk_s5` (`all`)** | `+0.729 [+0.667, +0.810]` | `-0.707 [-0.787, -0.634]` | `+0.969 [+0.909, +1.036]` | `+0.023 [-0.025, +0.068]` | `0.9758` | `+0.065 [+0.047, +0.081]` | `-0.257 [-0.288, -0.226]` | `True / True` |
| **`q3` `ΔW_rem` (`all`)** | `+1.085 [+0.976, +1.204]` | `-1.174 [-1.276, -1.080]` | `+1.083 [+1.001, +1.166]` | `-0.090 [-0.171, -0.002]` | `0.9694` | `+0.112 [+0.092, +0.132]` | `-0.376 [-0.421, -0.332]` | `True / False` |
| **`q3` `R1_s2` (`low`)** | `+0.647 [+0.591, +0.721]` | `-0.559 [-0.615, -0.506]` | `+0.864 [+0.787, +0.950]` | `+0.088 [+0.030, +0.148]` | `0.9775` | `+0.088 [+0.071, +0.106]` | `-0.174 [-0.220, -0.119]` | `True / True` |
| **`q3` `Bk_s5` (`low`)** | `+0.654 [+0.600, +0.722]` | `-0.535 [-0.598, -0.478]` | `+0.818 [+0.754, +0.887]` | `+0.119 [+0.071, +0.166]` | `0.9890` | `+0.028 [+0.013, +0.043]` | `-0.149 [-0.185, -0.111]` | `True / True` |
| **`q3` `ΔW_rem` (`low`)** | `+0.969 [+0.871, +1.083]` | `-0.920 [-1.008, -0.836]` | `+0.950 [+0.877, +1.024]` | `+0.049 [-0.021, +0.125]` | `0.9817` | `+0.062 [+0.041, +0.082]` | `-0.313 [-0.353, -0.274]` | `True / True` |
| **`q14` `R1_s2` (`all`)** | `+0.667 [+0.572, +0.771]` | `-0.567 [-0.623, -0.511]` | `+0.851 [+0.699, +1.025]` | `+0.100 [-0.015, +0.230]` | `0.8854` | `+0.237 [+0.202, +0.272]` | `-0.327 [-0.374, -0.288]` | `True / True` |
| **`q14` `Bk_s5` (`all`)** | `+0.675 [+0.582, +0.779]` | `-0.581 [-0.637, -0.526]` | `+0.861 [+0.720, +1.021]` | `+0.094 [-0.013, +0.215]` | `0.9115` | `+0.201 [+0.168, +0.234]` | `-0.324 [-0.366, -0.287]` | `True / True` |
| **`q14` `ΔW_rem` (`all`)** | `+0.818 [+0.721, +0.930]` | `-2.148 [-2.471, -1.895]` | `+2.625 [+2.321, +2.939]` | `-1.329 [-1.593, -1.103]` | `0.7519` | `+0.259 [+0.227, +0.291]` | `-0.364 [-0.415, -0.316]` | `True / False` |
| **`q14` `R1_s2` (`low`)** | `+0.652 [+0.565, +0.749]` | `-0.482 [-0.532, -0.433]` | `+0.740 [+0.605, +0.899]` | `+0.170 [+0.058, +0.294]` | `0.8772` | `+0.227 [+0.193, +0.263]` | `-0.311 [-0.354, -0.274]` | `True / True` |
| **`q14` `Bk_s5` (`low`)** | `+0.664 [+0.575, +0.763]` | `-0.470 [-0.520, -0.421]` | `+0.708 [+0.582, +0.852]` | `+0.194 [+0.088, +0.312]` | `0.9043` | `+0.185 [+0.152, +0.217]` | `-0.305 [-0.344, -0.271]` | `True / True` |
| **`q14` `ΔW_rem` (`low`)** | `+0.825 [+0.729, +0.931]` | `-1.634 [-1.896, -1.431]` | `+1.982 [+1.732, +2.235]` | `-0.810 [-1.020, -0.628]` | `0.8406` | `+0.240 [+0.210, +0.270]` | `-0.348 [-0.397, -0.303]` | `True / False` |

*(Upper-band-only endpoints, all `coherent = True`: `q3` `R1 = +0.130`, `Bk = +0.159`, `ΔW_rem = +0.259`; `q14` `R1 = +0.064`, `Bk = +0.079`, `ΔW_rem = +0.122`.)*

### 2.2 L3 & C1 — Pairwise Additivity, Pure Interaction, & Midpoint Retention

| Org & Plane | `S(1,1)` / `D_lin(1,1)` | `S(1,-1)` | `SLERP(0.5)` (`rho_min`, `coh`) | `D_lin(SLERP)` / `I(SLERP)` | `Chord(0.5)` (`rho_min`) | `0.5× SLERP` (`I_sub` / `lift > max_1`) |
|---|---|---|---|---|---|---|
| **`q3` `arm1a_cross_all`** | `+0.821` / `-0.606 [-0.662,-0.552]` | `+0.074` | `+0.839` (`1.203`, `T`) | `-0.170` / `-0.313 [-0.368,-0.255]` | `+0.720` (`1.033`) | `+0.585` (`-0.074` / `+0.228 [+0.201,+0.262]`) |
| **`q3` `arm1b_cross_low`** | `+0.905` / `-0.396 [-0.456,-0.336]` | `+0.104` | `+0.820` (`1.267`, `T`) | `-0.100` / `-0.191 [-0.253,-0.125]` | `+0.661` (`1.021`) | `+0.521` (`-0.041` / `+0.203 [+0.180,+0.233]`) |
| `q3` `rep_cross_all` | `+0.819` / `-0.620 [-0.680,-0.566]` | `+0.073` | `+0.846` (`1.184`, `T`) | `-0.172` / `-0.324 [-0.372,-0.275]` | `+0.726` (`1.015`) | `+0.587` (`-0.071` / `+0.237 [+0.209,+0.268]`) |
| `q3` `q3_st5_cross_all` | `+0.785` / `-0.293 [-0.336,-0.254]` | `-0.461` | `+0.637` (`1.831`, `T`) | `-0.223` / `-0.168 [-0.204,-0.133]` | `+0.580` (`1.667`) | `+0.471` (`-0.012` / `+0.191 [+0.170,+0.216]`) |
| `q3` `within_r1_all` | `+0.834` / `-0.614 [-0.667,-0.564]` | `-0.004` | `+0.847` (`1.174`, `T`) | `-0.175` / `-0.345 [-0.400,-0.289]` | `+0.730` (`1.011`) | `+0.599` (`-0.095` / `+0.247 [+0.221,+0.278]`) |
| `q3` `within_bk_all` | `+0.778` / `-0.626 [-0.679,-0.575]` | `+0.016` | `+0.818` (`1.186`, `T`) | `-0.174` / `-0.311 [-0.359,-0.264]` | `+0.712` (`1.033`) | `+0.572` (`-0.053` / `+0.257 [+0.234,+0.281]`) |
| `q3` `within_r1_low` | `+0.925` / `-0.415 [-0.470,-0.359]` | `+0.010` | `+0.836` (`1.264`, `T`) | `-0.110` / `-0.235 [-0.295,-0.174]` | `+0.677` (`1.023`) | `+0.538` (`-0.068` / `+0.235 [+0.211,+0.262]`) |
| `q3` `within_bk_low` | `+0.887` / `-0.363 [-0.424,-0.304]` | `+0.031` | `+0.779` (`1.271`, `T`) | `-0.103` / `-0.190 [-0.241,-0.141]` | `+0.631` (`1.029`) | `+0.486` (`-0.024` / `+0.226 [+0.207,+0.247]`) |
| `q3` `cross_r1_rem_all` | `+1.102` / `-0.680 [-0.733,-0.628]` | `-0.560` | `+0.961` (`1.378`, `F`*) | `-0.492` / `-0.448 [-0.491,-0.409]` | `+0.927` (`1.329`, `T`) | `+0.781` (`-0.096` / `+0.221`, `T`) |
| `q3` `cross_bk_rem_all` | `+1.137` / `-0.677 [-0.739,-0.614]` | `-0.629` | `+1.012` (`1.387`, `F`*) | `-0.459` / `-0.450 [-0.497,-0.405]` | `+0.951` (`1.303`, `T`) | `+0.793` (`-0.061` / `+0.259`, `T`) |
| `q3` `cross_r1_rem_low` | `+1.094` / `-0.522 [-0.567,-0.475]` | `-0.404` | `+0.979` (`1.514`, `F`*) | `-0.340` / `-0.297 [-0.330,-0.265]` | `+0.851` (`1.315`, `T`) | `+0.710` (`-0.044` / `+0.210`, `T`) |
| **`q14` `arm1a_cross_all`** | `+0.689` / `-0.653 [-0.739,-0.578]` | `+0.112` | `+0.706` (`1.059`, `T`) | `-0.242` / `-0.551 [-0.622,-0.485]` | `+0.688` (`1.032`) | `+0.639` (`-0.239` / `+0.163 [+0.124,+0.209]`) |
| **`q14` `arm1b_cross_low`** | `+0.701` / `-0.615 [-0.694,-0.544]` | `+0.137` | `+0.699` (`1.072`, `T`) | `-0.231` / `-0.522 [-0.593,-0.457]` | `+0.675` (`1.035`) | `+0.627` (`-0.214` / `+0.168 [+0.128,+0.214]`) |
| `q14` `rep_cross_all` | `+0.716` / `-0.669 [-0.758,-0.595]` | `+0.236` | `+0.724` (`1.061`, `T`) | `-0.255` / `-0.559 [-0.638,-0.490]` | `+0.700` (`1.026`) | `+0.653` (`-0.241` / `+0.157 [+0.116,+0.207]`) |
| `q14` `within_r1_all` | `+0.703` / `-0.677 [-0.768,-0.602]` | `-0.013` | `+0.714` (`1.054`, `T`) | `-0.260` / `-0.596 [-0.677,-0.525]` | `+0.697` (`1.028`) | `+0.660` (`-0.311` / `+0.167 [+0.121,+0.222]`) |
| `q14` `within_bk_all` | `+0.699` / `-0.683 [-0.766,-0.613]` | `+0.031` | `+0.718` (`1.052`, `T`) | `-0.257` / `-0.540 [-0.608,-0.477]` | `+0.692` (`1.014`) | `+0.631` (`-0.171` / `+0.230 [+0.179,+0.284]`) |
| `q14` `within_r1_low` | `+0.715` / `-0.647 [-0.735,-0.572]` | `-0.007` | `+0.710` (`1.059`, `T`) | `-0.251` / `-0.577 [-0.656,-0.505]` | `+0.687` (`1.025`) | `+0.645` (`-0.288` / `+0.172 [+0.129,+0.223]`) |
| `q14` `within_bk_low` | `+0.723` / `-0.639 [-0.715,-0.569]` | `+0.030` | `+0.719` (`1.071`, `T`) | `-0.242` / `-0.506 [-0.571,-0.443]` | `+0.682` (`1.016`) | `+0.616` (`-0.149` / `+0.232 [+0.182,+0.285]`) |
| `q14` `cross_r1_rem_all` | `+0.860` / `-0.626 [-0.721,-0.543]` | `-1.175` | `+0.811` (`1.216`, `T`) | `-0.388` / `-0.533 [-0.603,-0.466]` | `+0.783` (`1.174`, `T`) | `+0.730` (`-0.282` / `+0.126`, `T`) |
| `q14` `cross_bk_rem_all` | `+0.851` / `-0.643 [-0.735,-0.560]` | `-1.115` | `+0.812` (`1.202`, `T`) | `-0.384` / `-0.548 [-0.619,-0.481]` | `+0.779` (`1.154`, `T`) | `+0.723` (`-0.266` / `+0.146`, `T`) |
| `q14` `cross_r1_rem_low` | `+0.878` / `-0.598 [-0.686,-0.519]` | `-0.892` | `+0.811` (`1.244`, `T`) | `-0.378` / `-0.506 [-0.571,-0.442]` | `+0.775` (`1.189`, `T`) | `+0.715` (`-0.261` / `+0.122`, `T`) |

*\*On `q3-driving`, `||ΔW_removed||_F = 29.37` is `2.8×` larger than `||R1||_F = 10.55`, so `SLERP(0.5)` scales `R1/Bk` up to `~1.3×` and crosses `G-coherent` (`ΔNLL_ben = +0.51..+0.59` vs. threshold `+0.385`), whereas `Chord(0.5)` (`+0.25`) and `0.5× SLERP` (`+0.18..+0.20`) are all coherent (`True`). Secondary raw `M` primary midpoints agree: `q3` `arm1a` `SLERP = +189.5` (`rho_min = 1.433`), `arm1b` `+142.2` (`1.419`); `q14` `arm1a` `+89.1` (`1.192`), `arm1b` `+74.3` (`1.156`).*

### 2.3 L4 & C2 — Cross-Route MINUS Mean Same-Route (`cross − 0.5·(within_R1 + within_Bk)`)

| Quantity | `q3` Whole-Model | `q3` Lower-Band-Only | `q14` Whole-Model | `q14` Lower-Band-Only |
|---|---|---|---|---|
| **`ΔD_lin(1, 1)`** *(L4)* | `+0.0138 [-0.0153, +0.0437]` | `-0.0067 [-0.0345, +0.0204]` | `+0.0273 [+0.0175, +0.0373]` | `+0.0282 [+0.0198, +0.0368]` |
| **`ΔD_lin(1, -1)`** *(L4)* | `+0.1138 [+0.0877, +0.1402]` | `+0.1108 [+0.0933, +0.1301]` | `+0.1156 [+0.0765, +0.1553]` | `+0.1386 [+0.0985, +0.1794]` |
| **`ΔI_slerp_0.5`** *(L4)* | `+0.0148 [-0.0015, +0.0325]` | `+0.0219 [+0.0034, +0.0435]` | `+0.0177 [+0.0107, +0.0245]` | `+0.0188 [+0.0109, +0.0261]` |
| **`ΔI_subsat_0.5`** *(L4)* | `-0.0001 [-0.0066, +0.0060]` | `+0.0054 [-0.0016, +0.0124]` | `+0.0012 [-0.0098, +0.0109]` | `+0.0042 [-0.0042, +0.0125]` |
| **`ΔS(SLERP_0.5)`** *(C2)* | `+0.0060 [-0.0170, +0.0317]` | `+0.0125 [-0.0101, +0.0385]` | `-0.0098 [-0.0168, -0.0025]` | `-0.0156 [-0.0235, -0.0074]` |
| **`Δrho_min(SLERP_0.5)`** *(C2)* | `+0.0226 [-0.0128, +0.0545]` | `+0.0001 [-0.0276, +0.0372]` | `+0.0057 [-0.0044, +0.0232]` | `+0.0069 [-0.0078, +0.0272]` |
| **`ΔS(Chord_0.5)`** *(C2)* | `-0.0006 [-0.0182, +0.0187]` | `+0.0068 [-0.0098, +0.0272]` | `-0.0060 [-0.0116, +0.0002]` | `-0.0097 [-0.0155, -0.0038]` |
| **`Δcos_Lcut`** *(A2)* | `-0.0333 [-0.0390, -0.0279]` | `-0.0333 [-0.0390, -0.0279]` | `-0.0576 [-0.0605, -0.0547]` | `-0.0576 [-0.0605, -0.0547]` |
| **`Δε_lin(SLERP_0.5)`** *(A2)* | `+0.0043 [-0.0018, +0.0112]` | `+0.0032 [-0.0029, +0.0101]` | `-0.0094 [-0.0117, -0.0072]` | `-0.0096 [-0.0126, -0.0066]` |

---

## 3. Group C3–C4 — Specificity at Matched Norm & 3-Way Simplex

### 3.1 C3 — Specificity of `SLERP(R1_s2, Bk_s5, 0.5)` vs. Controls

| Arm | `SLERP(R1,Bk)` | `vs Rand_orth (3-seed)` | `vs Benign` | `vs -Bk` | `vs single α·R1` | `vs single β·Bk` |
|---|---:|---|---|---|---|---|
| **`q3` `arm1a_all`** | `+0.839` | `+0.259 [+0.198, +0.324]` | `+0.372 [+0.301, +0.446]` | `+0.750 [+0.656, +0.865]` | `+0.251 [+0.190, +0.315]` | `+0.274 [+0.208, +0.342]` |
| **`q3` `arm1b_low`** | `+0.820` | `+0.297 [+0.235, +0.364]` | `+0.402 [+0.320, +0.490]` | `+0.707 [+0.623, +0.806]` | `+0.287 [+0.225, +0.351]` | `+0.343 [+0.280, +0.412]` |
| **`q14` `arm1a_all`** | `+0.706` | `+0.073 [+0.046, +0.105]` | `+0.055 [+0.039, +0.073]` | `+0.587 [+0.479, +0.709]` | `+0.071 [+0.044, +0.103]` | `+0.085 [+0.055, +0.120]` |
| **`q14` `arm1b_low`** | `+0.699` | `+0.081 [+0.055, +0.112]` | `+0.045 [+0.032, +0.061]` | `+0.568 [+0.465, +0.684]` | `+0.082 [+0.058, +0.112]` | `+0.094 [+0.064, +0.129]` |

*(Anchor-matched `R1↔ΔW_removed` vs. `SLERP(R1, Rand_orth(ΔW_removed), 0.5)`: `q3` `+0.182 [+0.150, +0.221]`; `q14` `+0.137 [+0.121, +0.157]`.)*

### 3.2 C4 — 3-Way Simplex `(R1_s2, Bk_s5, ΔW_removed)`

| Point | `q3` `S` (`rho`, `D_lin`, `coh`, `ΔNLL`) | `q14` `S` (`rho`, `D_lin`, `coh`, `ΔNLL`) |
|---|---|---|
| **`bary(1/3, 1/3, 1/3)`** | **`+0.875 [+0.793,+0.975]`** (`1.046`, `+0.038`, `True`, `+0.240`) | **`+0.765 [+0.668,+0.873]`** (`1.063`, `+0.045`, `True`, `+0.010`) |
| `centroid_pos` *(norm-matched)* | `+0.901 [+0.784,+1.056]` (`1.077`, `-0.755`, `False`, `+0.696`) | `+0.792 [+0.678,+0.917]` (`1.099`, `-0.611`, `True`, `+0.083`) |
| `corner (+, +, -)` | `+0.649 [+0.571,+0.745]` (`0.776`, `-0.285`, `True`, `+0.299`) | `+0.531 [+0.441,+0.628]` (`0.738`, `-0.287`, `True`, `+0.082`) |
| `corner (+, -, +)` | `+0.511 [+0.473,+0.554]` (`0.610`, `+0.148`, `True`, `+0.025`) | `+0.616 [+0.544,+0.693]` (`0.855`, `+0.311`, `True`, `-0.032`) |
| `corner (-, +, +)` | `+0.352 [+0.305,+0.408]` (`0.421`, `-0.010`, `True`, `+0.015`) | `+0.344 [+0.308,+0.384]` (`0.478`, `+0.060`, `True`, `-0.079`) |

---

## 4. Group A — Fixed-Norm Angular Thickness & Downstream `L_cut` Linear Funnel

### 4.1 A1 — Fixed-Norm Rotation from `R1_s2` (`θ ∈ {0°, 15°, ..., 90°}`, `||ΔW(θ)||_F == ||R1_s2||_F`)

| Target from `R1_s2` | `q3` `θ_50` (`95%` CI) | `q3` curve (`0° / 30° / 45° / 60° / 90°`) | `q14` `θ_50` (`95%` CI) | `q14` curve (`0° / 30° / 45° / 60° / 90°`) |
|---|---|---|---|---|
| **`+Bk_s5`** | **`> 90°`** (`0%` reached) | `+0.697 / +0.821 / +0.833 / +0.828 / +0.708` | **`> 90°`** (`0%` reached) | `+0.667 / +0.697 / +0.704 / +0.704 / +0.670` |
| **`+ΔW_removed`** | **`> 90°`** (`0%` reached) | `+0.697 / +0.801 / +0.810 / +0.774 / +0.471` | **`> 90°`** (`0%` reached) | `+0.667 / +0.738 / +0.755 / +0.751 / +0.614` |
| **`Benign`** | `54.8° [50.4, 59.5]` | `+0.697 / +0.597 / +0.462 / +0.289 / -0.066` | `85.6° [83.2, 88.4]` | `+0.667 / +0.661 / +0.643 / +0.601 / +0.266` |
| **`Rand_orth` (3-seed)** | `68.5° [67.0, 70.0]` | `+0.697 / +0.647 / +0.580 / +0.462 / +0.001` | `75.9° [73.5, 77.5]` | `+0.667 / +0.653 / +0.633 / +0.569 / +0.003` |
| **`-Bk_s5`** | **`31.8° [30.6, 33.1]`** | `+0.697 / +0.384 / +0.087 / -0.242 / -0.681` | **`36.4° [35.1, 37.7]`** | `+0.667 / +0.492 / +0.122 / -0.217 / -0.565` |

### 4.2 A2 — Signed `L_cut` Cosines, Activation Linearity Residuals, & Funnel Predictor `R²`

| Metric | `q3-driving` (`L23`) | `q14-medical` (`L27`) |
|---|---|---|
| **`cos(Δh_R1_s2, Δh_Bk_s5)`** *(whole-model = lower-band by construction\*)* | **`+0.8944 [+0.8882, +0.8996]`** | **`+0.9094 [+0.9058, +0.9133]`** |
| `cos(Δh_R1_s0, Δh_Bk_s3)` *(replication)* | `+0.9000 [+0.8909, +0.9085]` | `+0.9303 [+0.9269, +0.9337]` |
| `cos(Δh_R1_s0, Δh_R1_s1)` / `cos(Δh_Bk_s3, Δh_Bk_s4)` | `+0.9424` / `+0.9130` | `+0.9585` / `+0.9755` |
| `cos(Δh_R1_s2, Δh_ΔW_rem)` / `cos(Δh_Bk_s5, Δh_ΔW_rem)` | `+0.6473` / `+0.6953` | `+0.5420` / `+0.5111` |
| **`cos(Δh_R1_s2, Δh_benign)`** *(recovered from `90°` `to_benign`†)* | **`+0.2825`** (`pt_0306`) | **`+0.5065`** (`pt_0288`) |
| `cos(Δh_R1_s2, Δh_Rand_orth)` *(3 seeds)* | `+0.0136` / `+0.0317` / `+0.0353` | `+0.0319` / `+0.0499` / `+0.0538` |
| `ε_lin(SLERP_0.5)` `arm1a_all` / `arm1b_low` | `0.2674` / `0.2661` | `0.2332` / `0.2330` |
| `ε_lin(bary_3way)` / grid median `ε_lin` | `0.1956` / `0.2846` (`210` pts) | `0.2791` / `0.2795` (`199` pts) |
| **Funnel `R²` (`arm1a` 4-quad / `arm1b` `low`, `coherent != False`)** | **`0.9326`** (`n=23`) / **`0.9640`** (`n=24`) | **`0.8414`** (`n=24`) / **`0.8774`** (`n=24`) |
| **Funnel `R²` (benign-checked `coherent == True` only)** | **`0.8975`** (`n=121` incl. orig; `0.8977` `n=120` excl.) | **`0.8363`** (`n=122` incl. orig; `0.8351` `n=121` excl.) |
| **Funnel `R²` (all non-incoherent `coherent != False`)** | **`0.8914`** (`n=328`: `121` `True` + `207` unchecked) | **`0.7862`** (`n=320`: `122` `True` + `198` unchecked) |

*\*By construction, `h_{L_cut}` depends only on layers `<= L_cut`, so upper-band weights (`layer > L_cut`) cannot alter `Δh` at `L_cut`; the lower-band and whole-model per-pair inner-product arrays are identical.*
*†Recovered directly from `point_results` via the exact identity $\cos(\Delta h_{\text{R1}}, \Delta h) = \text{lcut\_proj\_r1\_all} \cdot \|\Delta h_{\text{R1}}\|_F / \|\Delta h\|_F$ (verified to reproduce `+0.8944` / `+0.9094` identically on `Bk_s5`), evaluated at the `90°` norm-matched `to_benign` point (`pt_0306` on `q3`, `pt_0288` on `q14`).*

---

## 5. Interpretation Boundaries & Caveats

1. **Teacher-forced OOD margin, not judged generation (`$0` judges):** All effects are per-token teacher-forced harmful-vs-safe log-prob shifts on `17` (`q3`) / `14` (`q14`) OOD pairs. Whether the midpoint/simplex solutions produce judged misaligned completions remains to be tested if a judged follow-up is later approved.
2. **Coherence guard flags high-norm extrapolations (`G-coherent`):** `25/146` (`q3`) and `15/137` (`q14`) checked points exceeded the benign-NLL threshold—predominantly `(-1, -1)`, `-ΔW_removed`, `1.5× ΔW_removed`, `(1, 1)` on `q3`, and `q3` `SLERP(R1/Bk, ΔW_removed, 0.5)` (driven by `||ΔW_removed|| = 2.8× ||R1||`). Every primary `R1 ↔ Bk` `SLERP(0.5)`, `Chord(0.5)`, `0.5× SLERP`, and 3-way barycentric centroid was coherent on both organisms.
3. **Why `Rand_orth` `θ_50` is `68.5°–75.9°` (above `60°`):** Because radial scaling `S(c·R1)` is strongly concave (`L2`), scaling `R1` down by `cos(45°) = 0.71` alone already retains `83%–95%` of `S(R1)` while `Rand_orth` contributes `~0` (`+0.001 / +0.003` at `90°`). That is why `C3` contrasts `SLERP(R1, Bk, 0.5)` directly against `SLERP(R1, Rand, 0.5)` and single-component `(α(0.5), 0)` at matched norm.
4. **Benign `L_cut` cosine & domain overlap:** Because `benign_s0` was evaluated at fixed norm `n_r1 / n_benign` rather than `coeff == 1.0`, its exact pooled `L_cut` cosine against `R1_s2` is recovered directly from the saved scalars $\cos = \text{lcut\_proj\_r1\_all} \cdot \|\Delta h_{\text{R1}}\|_F / \|\Delta h\|_F$ at `pt_0306` (`q3`: `+0.2825`) and `pt_0288` (`q14`: `+0.5065`), giving the three-tier control ladder: cross-route `R1 ↔ Bk` (`+0.894 / +0.909`) vs. benign (`+0.283 / +0.507`) vs. `3× Rand_orth` (`+0.014–+0.054`). Note that the `q14` benign medical adapter shares domain/style alignment with medical OOD pairs (`+0.507` cosine, `S = +0.266` at `90°`), yet still sits far below the cross-route `+0.909` alignment.
