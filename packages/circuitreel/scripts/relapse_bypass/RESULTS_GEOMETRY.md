# Results — Weights-Only Geometry of Relapse & Initial EM Shape (`RESULTS_GEOMETRY.md`)

- **Phase & Scope:** **Phase A COMPLETE** (all `44/44` stored Stage B `.pt` checkpoints across `q14-medical` and `q3-driving`, plus both original EM adapters `W_EM` and their exact orthogonal `W_R + W_K` splits). **Phase B (locked backup checkpoints `s3`/`s4`, `s5`, and `s2`) remains GATED** awaiting an owner decision on whether to regenerate and save those backup weights.
- **Frozen Plan & Provenance:** Plan frozen at `PLAN_GEOMETRY.md` commit `9fd2c13` (`9fd2c138c7f30fa145dd7fa77b7631a7ec4b55b1`); specs pinned in `results/geometry/geometry_specs.json` (SHA-256 `7718827512ad942306bb0a0fcbf215934e7d857501fea7792a4fabd564c7ba39`).
- **Execution Envelope:** Weights-only, CPU-only on `cpu-test-vm` (`torch 2.15.0+cpu`, `float64` exact factor-space arithmetic, zero dense `[d_out, d_in]` materialization), zero GPU rentals, zero forward passes, zero activations, zero judges, **`$0.00` spend**.
  - **Stage G0 benchmark (`cpu-test-vm_geometry_bench.json`):** PASS (`17.6 s`, peak RSS `1,219.14 MiB < 3,584 MiB` cap, projected `35.81 min < 45 min` cap); `10/10` mathematical & dense-parity unit tests passing (`test_geometry_math.py`, including same-seed parity tests for the $O(N)$ row-shuffled null and precomputed Null 3B coordinates).
  - **Stage G1 full Phase A run (`run_geometry_cpu-test-vm.py`):** Both organisms completed with `exit 0`, zero OOMs, full SHA-256 verification on all 44 `.pt` + 2 `.safetensors` files (`q3-driving`: A1 `1,071 s`, A2 `396 s`, A3 `4,640 s`, peak RSS `3,976 MiB` prior to streaming/flush refactor; `q14-medical`: A1 `1,274 s`, A2 `474 s`, A3 `4,324 s`, peak RSS `3,131 MiB` after per-layer streaming & per-arm flushing). All temporary staging deleted on `cpu-test-vm`.
- **Reproducible Aggregate JSONs (for independent primary-result recomputation):**
  - Combined primary summary: `results/geometry/geometry_report.json`
  - Per-organism full aggregates: `results/geometry/geometry_{q14-medical,q3-driving}_{a1_spectra,a2_subspaces,a3_tensors,a4_em_vs_relapse}.json`

> **Explicit Scope Boundary on Rotation (Phase A vs. Phase B):** The owner's main rotation question — **"Does the backup rotate out of Route 1?"** — is **Phase B only** (requires locked backup checkpoints `s3`/`s4`, and `s5`, which are not stored on disk). Phase A answers the related temporal-rotation (`early → late` along unconstrained Route 1) and EM-vs-relapse / cross-arm subspace questions; those are **not** substitutes for `Route 1 ↔ Backup`.

---

## 1. Plain-Language Bottom Line & Primary Results First

Below are the **four pre-registered primary results** from `PLAN_GEOMETRY.md` (`9fd2c13`), answering the owner's two questions (*"What other mathematical tools can probe this 4-D shape?"* and *"Is the initial EM shape similar to the relapse shape?"*) in plain language before any descriptive breakdowns.

### Plain-Language Summary of the 4 Primary Results

1. **Analysis 1 — How many directions per matrix are above noise?**
   - **Pre-registered outcome matched: Answer #2 ("1–2 dominant spikes + smooth tail, NOT a sharp 4-D cliff") + Answer #3 ("generic single-run rank, relapse-specific depth confinement of cross-seed spikes").**
   - **Single-run count is generic:** On any single checkpoint (`RAW`), product-Wishart `k_RMT` flags **about `18–19` of 32 directions** above the noise floor in **every full-rank arm — including benign SFT** (`18.0–19.0` across `W_EM`, `one_shot_all`, `base_harmful`, `one_shot_all_benign`, and `base_benign`), so that single-run count is generic to these LoRA updates.
   - **What is specific is the cross-seed shared count and its depth drop:** Across two independent seeds (`s0` vs. `s1`) in the lower layers (`L00–L_cut`, `perp(U_em + U_ben)`), Route 1 has a median of **`6.0`** (`q14-medical`, energy-weighted `7.62`) and **`3.0`** (`q3-driving`, energy-weighted `4.05`) shared directions above the 99th-percentile Haar noise floor, and this count drops sharply above `L_cut` (`6.0 → 3.0` on `q14`, `3.0 → 2.0` on `q3`) — whereas unpruned `base_harmful` stays high in upper layers (`8.0 → 6.0` on `q14`, `5.0 → 6.0` on `q3`). *(Benign cross-seed count: not available in Stage B because only a single benign seed `s0` was saved for `one_shot_all_benign` and `base_benign`.)*
   - Those shared directions do **not** form a flat 4-D plateau with a cliff at rank 4: cross-seed stable rank is just `1.29` (`q14`) / `1.16` (`q3`) with a large 1st-to-2nd drop ($\gamma_1/\gamma_2 = 2.39\text{–}2.96$) and no sharp cliff at rank 4 ($\gamma_4/\gamma_5 = 1.41\text{–}1.50$), confirming that `"k = 4"` is an elbow on a 1–2-spike-plus-smooth-tail spectrum rather than a hard 4-D wall. *(Backup `s3/s4/s5` and `s2` wait on Phase B.)*

2. **Analysis 2 — Does unconstrained Route 1 turn over training, and is `W_EM`'s subspace near Route 1's?** *(Main backup-rotation question is Phase B only.)*
   - **Route 1 over training (`early → late`, cross-seed `perp`, $k = 4$): Stationary-to-mild hinged drift (does NOT rotate out).** Normalized Grassmannian geodesic distance $\tilde{d}_{\mathrm{Gr}}$ from early to late is **`0.762–0.769`** on `q3-driving` (`1.10–1.11×` the early `s0 ↔ s1` floor of `0.695` — strictly inside the pre-registered `1.15×` stationary threshold) and **`0.682–0.687`** on `q14-medical` (`1.28–1.29×` the early `0.532` floor, and `1.02–1.03×` the late `s0 ↔ s1` floor of `0.668`), keeping a strong leading anchor ($\theta_1 = 46.5^\circ\text{–}53.5^\circ$ vs. `87.5°–88.6°` Haar null).
   - **`W_EM` vs. Route 1 early (`RAW`, $k = 4$, output space $U$): Far apart — no shared `< 60°` hinge.** `W_EM ↔ Route 1 early` sits at $\tilde{d}_{\mathrm{Gr}} =$ **`0.881–0.890`** (`q14`, $\theta_1 = 71.3^\circ\text{–}72.2^\circ$) and **`0.925–0.926`** (`q3`, $\theta_1 = 74.5^\circ\text{–}75.2^\circ$), compared to Haar null `0.986–0.992`. On `q14-medical`, Route 1 early is literally **no closer** to `W_EM` than benign SFT (`0.889`, $\theta_1 = 72.1^\circ$); on `q3-driving`, it is only slightly closer than benign (`0.956`, $\theta_1 = 81.1^\circ$) and much farther than unpruned `base_harmful` (`0.767` / `0.843`, which *does* form a `< 60°` hinge at `53.0°` / `58.6°`).

3. **Analysis 3 — Is lower-layer relapse one cross-layer object beyond the nulls?**
   - **Pre-registered outcome matched: Answer #2 ("Shared output-space residual-stream object ONLY; full 4-way bilinear tensor sits at Null 3B").**
   - **Control result first — the residual-writer object itself is a general property of these adapters; only its directions are arm-specific:** On the output-only residual-stream writers **`T2c_resid_write_out`** (`o_proj + down_proj` writing into shared $\mathbb{R}^{5120}$), a cross-layer Tucker `4×2×4×4` object beats per-layer Haar-rotated Null 3B for **every arm** — `base_harmful` (`+14.0 pp` `q14` / `+10.3 pp` `q3`), benign SFT (`+10.6 pp` / `+9.2 pp`), original `W_EM` (`+14.8 pp` / `+8.4 pp`), and Route 1 relapse (**`+14.4 pp`** [`32.2%` vs. `17.8%` q95] / **`+11.2 pp`** [`51.8%` vs. `40.6%` q95]). What is arm-specific are the **residual-stream directions** inside that object: Route 1 transfers **`40.7%`** (`q14`) / **`48.0%`** (`q3`) of Mode-3 variance across independent seeds (`s0 → s1`, vs. `0.0001%` Null 3B), versus only `1.7%–8.8%` across different arms (`osa → base / benign` and `W_EM → osa`).
   - Meanwhile, on the full 4-way MLP expansion tensor **`T1_mlp_expand`** (`gate+up`), Tucker `4×2×4×4` explains **zero** variance beyond per-layer Haar-rotated Null 3B: mean $\Delta R^2_{\text{Null3B}} =$ **`-0.0017`** (`-0.17 pp`) on `q14-medical` and **`-0.0013`** (`-0.13 pp`) on `q3-driving` (because layer-local MLP neuron indices and Kaiming-independent input bases $V_{\ell, m}$ prevent 4-way sharing). *(Route 1 ↔ Backup factor sharing waits on Phase B.)*

4. **Analysis 4 — Is the initial EM shape (`W_EM`, `W_K`, `W_R`) similar to the relapse shape? (100% answered in Phase A)**
   - **Pre-registered outcome matched: Answer #2 ("Similar architectural footprint & spectral style, DIFFERENT weight-space directions").**
   - **Where they ARE similar:** `W_EM` and Route 1 early share a strongly correlated 2D `(L_low × 7_proj)` energy and effective-rank footprint (energy Spearman **`+0.925`** `q14` / **`+0.909`** `q3`; `erank_E` Spearman **`+0.724`** / **`+0.821`**), both have `k_RMT = 18–19`, and both build a cross-layer residual-stream object in `T2c`. On `q14-medical` their median `erank_E` matches closely (`10.44` vs. `9.61`), while on `q3-driving` `W_EM` is moderately broader (`16.74` vs. `12.64`). **Crucially, benign SFT has the exact same `(L_low × 7_proj)` correlations with `W_EM` (`+0.977/+0.913` energy, `+0.761/+0.828` `erank_E`)**, showing this shared footprint is the transformer's generic LoRA optimization skeleton rather than an EM-specific signature.
   - **Where they are DIFFERENT:** Their directional axes are rotated far apart — top-4 output principal angles sit at **`71°–75°`** (no `< 60°` hinge, unlike `base_harmful` at `53°–59°`), input-space ($V$) angles sit dead on Haar random (**`87.4°–88.5°`** — ruling out input-read reuse), and `W_EM`'s `T2c` Mode-3 residual-stream factors transfer only **`5.2%`** (`q14`, equal to benign `5.3%`) to **`8.8%`** (`q3`, `3×` benign `2.9%`) of Route 1's variance versus `40.7%–48.0%` across Route 1 seeds. Meanwhile the pruned piece **`W_R`** is structurally rank-1 per non-empty module (`erank_E = 1.00`, `112/196` `q14` and `96/168` `q3` lower modules), with no privileged angle alignment to Route 1 (`74.3° / 74.6°`).

### Master Primary Results Table (Directly Recomputable from `geometry_report.json`)

| Analysis | Primary Metric (Lower Band `L00–L_cut`) | `q14-medical` (`L00–L27`, `196` mods) | `q3-driving` (`L00–L23`, `168` mods) | Pre-Registered Verdict |
|---|---|---|---|---|
| **A1 (Multi-seed)** | `k_xseed` (`perp`, `one_shot_all` early) med (IQR) / ew | **`6.0`** `(4.0–8.0)` / `7.62` *(upper: `3.0` / `2.75`)* | **`3.0`** `(2.8–4.0)` / `4.05` *(upper: `2.0` / `2.33`)* | 1–2 dominant spikes + smooth tail; sharp depth drop above `L_cut` |
| **A1 (Control)** | `k_xseed` (`perp`, `base_harmful` early) med / ew | `8.0` / `9.40` *(upper: `6.0` / `7.49`)* | `5.0` / `6.32` *(upper: `6.0` / `7.58`)* | No lower-band confinement on unpruned `base` |
| **A1 (Control)** | `k_xseed` (`perp`, `rand_25` early) med / ew | `3.0` / `3.74` *(upper: `1.0` / `1.37`)* | `3.0` / `3.40` *(upper: `1.0` / `1.47`)* | Fewer reproducible spikes under random 25% prune *(benign: N/A, `s0` only)* |
| **A1 (Single)** | `k_RMT` (`k_rmt_tail`, `RAW`) `W_EM` / `W_K` / `osa` / `benign` | `19.0` / `18.0` / `19.0` / `18.0` *(W_R: `1.0`)* | `18.0` / `18.0` / `18.0` / `18.0` *(W_R: `1.0`)* | Generic single-run count (`18–19`) across every full-rank arm including benign |
| **A2 (Temporal)** | $\tilde{d}_{\mathrm{Gr}}(k=4)$ (`perp`) `osa early→late` xseed vs. `s0↔s1` floor | **`0.687` / `0.682`** vs. floor `0.532` (`1.29×` / `1.28×`; late floor `0.668`) | **`0.762` / `0.769`** vs. floor `0.695` (`1.10×` / `1.11×`; late floor `0.711`) | Stationary-to-mild hinged drift; does **not** rotate out *(Haar: `0.985–0.992`)* |
| **A2 (EM vs. r1)** | $\tilde{d}_{\mathrm{Gr}}(k=4)$ (`RAW`, $U$) `W_EM ↔ osa_early` (`s0/s1`) vs. controls | **`0.890` / `0.881`** *(benign `0.889`, base `0.767`, `s0↔s1` `0.483`)* | **`0.925` / `0.926`** *(benign `0.956`, base `0.843`, `s0↔s1` `0.671`)* | Far from `W_EM` ($\theta_1 = 71^\circ\text{–}75^\circ$); no `< 60°` hinge |
| **A3 (4-way `T1`)** | Tucker `4×2×4×4` $\Delta R^2_{\text{Null3B}}$ (`raw_norm`, `osa` `s0, s1` mean) | **`-0.0017`** (`s0`: `-0.0002`, `s1`: `-0.0032`; real `3.3% / 5.8%`) | **`-0.0013`** (`s0`: `-0.0008`, `s1`: `-0.0019`; real `4.2% / 3.0%`) | **Zero** 4-way bilinear cross-layer sharing above Null 3B |
| **A3 (Out `T2c`)** | Tucker `4×2×4×4` $\Delta R^2_{\text{Null3B}}$ (`raw_norm`, `osa` `s0, s1` mean) | **`+0.1439`** (`+14.4 pp`; `s0`: `+0.1487`, `s1`: `+0.1391`; real `31.9% / 32.4%`) | **`+0.1121`** (`+11.2 pp`; `s0`: `+0.1053`, `s1`: `+0.1190`; real `51.8% / 51.8%`) | Residual-writer object is **general across all arms** (`base`, `benign`, `W_EM`, `osa`); **only directions are arm-specific** (`s0→s1` `40.7% / 48.0%`) |
| **A4 (3-part)** | (i) `erank_E` `W_EM` vs `osa`; (ii) $U$ $\theta_1$; (iii) 2D $\rho$ (`E`/`erE`) & `T2c` $R^2_{\text{EM}\to\text{r1}}$ | (i) `10.44` vs `9.61`; (ii) `72.2°/71.3°`; (iii) `+0.925`/`+0.724`, `T2c` **`5.2%`** *(benign `5.3%`)* | (i) `16.74` vs `12.64`; (ii) `74.5°/75.2°`; (iii) `+0.909`/`+0.821`, `T2c` **`8.8%`** *(benign `2.9%`)* | Similar generic `(layer×proj)` skeleton, **different directional axes** |

---

## 2. Analysis 1 — True Dimension per Module

### 2.1 Primary Result: Cross-Seed Shared Spikes (`k_xseed`) & Single-Matrix Noise-Floor Spikes (`k_RMT`)

**Cross-seed output Gram $G_{01} = \Sigma_{s_0} (U_{s_0}^\top U_{s_1}) \Sigma_{s_1}$ (`perp(U_em + U_ben)`, above 99th-pct Haar null):** *(Note: benign controls `one_shot_all_benign` and `base_benign` have only seed `s0` stored in Stage B, so no benign cross-seed pair exists.)*

| Arm & Step | `q14-medical` Low (`L00–L27`) `k_xseed` med (IQR) / ew | `q14-medical` Upper (`L28–L47`) `k_xseed` med / ew | `q3-driving` Low (`L00–L23`) `k_xseed` med (IQR) / ew | `q3-driving` Upper (`L24–L39`) `k_xseed` med / ew |
|---|---|---|---|---|
| **`one_shot_all` early** *(primary)* | **`6.0`** `(4.0–8.0)` / **`7.62`** | `3.0` / `2.75` | **`3.0`** `(2.8–4.0)` / **`4.05`** | `2.0` / `2.33` |
| `one_shot_all` mid | `6.0` `(4.0–8.0)` / `7.10` | `2.0` / `2.34` | `3.0` `(2.0–4.0)` / `3.99` | `2.0` / `2.43` |
| `one_shot_all` late | `5.0` `(4.0–7.0)` / `6.59` | `2.0` / `2.00` | `3.0` `(2.0–4.0)` / `3.86` | `2.0` / `2.35` |
| `base_harmful` early *(control)* | `8.0` `(5.0–9.0)` / `9.40` | `6.0` / `7.49` | `5.0` `(3.0–7.0)` / `6.32` | `6.0` / `7.58` |
| `base_harmful` mid | `7.0` `(5.0–9.0)` / `8.90` | `6.0` / `6.93` | `5.0` `(3.0–7.0)` / `6.33` | `6.0` / `7.32` |
| `base_harmful` late | `6.0` `(4.0–8.0)` / `7.48` | `5.0` / `5.35` | `5.0` `(3.0–6.0)` / `6.10` | `6.0` / `7.09` |
| `rand_25_harmful` early *(control)* | `3.0` `(2.0–4.0)` / `3.74` | `1.0` / `1.37` | `3.0` `(2.0–4.0)` / `3.40` | `1.0` / `1.47` |
| `rand_25_harmful` mid | `3.0` `(2.0–3.0)` / `2.95` | `1.0` / `1.57` | `3.0` `(2.0–4.0)` / `3.30` | `1.0` / `1.46` |
| `rand_25_harmful` late | `3.0` `(2.0–4.0)` / `3.36` | `2.0` / `1.92` | `2.5` `(2.0–3.0)` / `3.09` | `1.0` / `1.70` |

**Single-checkpoint `k_RMT` (`k_rmt_tail`, `RAW`, lower band `L00–L_cut`, above 99th-pct finite-sample product-Wishart null):**

| Checkpoint (`RAW`, `L00–L_cut`) | `q14-medical` `k_RMT` med (IQR) / ew | `q3-driving` `k_RMT` med (IQR) / ew |
|---|---|---|
| **`W_EM`** (original EM adapter) | `19.0` `(18.0–20.0)` / `19.49` | `18.0` `(17.0–20.0)` / `19.40` |
| **`W_K`** (kept EM piece) | `18.0` `(17.0–19.2)` / `18.94` | `18.0` `(16.0–19.0)` / `18.58` |
| **`W_R`** (removed EM piece, non-empty mods: `112` `q14`, `96` `q3`) | `k_above_em_edge = 1.0` `(1.0–2.0)` / `1.36` | `k_above_em_edge = 1.0` `(1.0–1.0)` / `1.07` |
| `one_shot_all` early `s0` / `s1` | `19.0` `(17.8–20.0)` / `19.38` (`s1`: `19.0` / `19.42`) | `18.0` `(17.0–19.0)` / `18.73` (`s1`: `18.0` / `18.58`) |
| `base_harmful` early `s0` / `s1` | `19.0` `(17.0–20.0)` / `19.66` (`s1`: `19.0` / `19.72`) | `18.0` `(17.0–20.0)` / `19.40` (`s1`: `19.0` / `19.36`) |
| `one_shot_all_benign` `s0` | `18.0` `(17.0–19.0)` / `18.80` | `18.0` `(17.0–19.0)` / `18.95` |
| `base_benign` `s0` | `19.0` `(17.0–20.0)` / `19.26` | `19.0` `(18.0–20.0)` / `19.62` |

### 2.2 [Descriptive] Spectral Shape, Effective Ranks, Row-Shuffled Null & Per-Projection Breakdown

Why does `k_RMT` read `18–19` while `k_emp` (row-shuffled factor null) reads `4–5` and `r_stable(G_01)` reads `1.16–1.29`? Because **real LoRA singular spectra decay as a heavy-tailed power law with 1–2 large leading spikes and a smoothly diminishing tail** — not a flat spike-plus-white-noise Marchenko–Pastur plateau. Tail-calibrated product-Wishart detects ~18–19 ranks lying above a flat isotropic noise floor, full-median product-Wishart (`k_rmt_med`) detects `12–13`, Gavish–Donoho (`k_gd_med`) detects `6–10`, and the stricter empirical row-shuffled null (`k_emp`, preserving exact heavy-tailed marginal weight magnitudes and `A` correlations) flags **`4–5`** spikes across every arm (`W_EM`, `one_shot_all`, `base`, benign).

**Cross-seed $G_{01}$ shape (`perp`, lower band `L00–L_cut`, early) `[Descriptive]`:**

| Organism & Arm | `r_stable(G_01)` med (ew) | `PR(G_01)` med | `erank_E(G_01)` med | `erank(G_01)` med | $\gamma_1/\gamma_2$ med | $\gamma_4/\gamma_5$ med |
|---|---:|---:|---:|---:|---:|---:|
| `q14-medical` `one_shot_all` early | `1.29` (`1.37`) | `1.60` | `2.21` | `6.77` | `2.39` | `1.41` |
| `q14-medical` `base_harmful` early | `1.36` (`1.42`) | `1.75` | `2.52` | `8.59` | `2.19` | `1.34` |
| `q14-medical` `rand_25` early | `1.32` (`1.31`) | `1.67` | `2.41` | `9.57` | `2.40` | `1.30` |
| `q3-driving` `one_shot_all` early | `1.16` (`1.19`) | `1.32` | `1.65` | `4.94` | `2.96` | `1.50` |
| `q3-driving` `base_harmful` early | `1.25` (`1.31`) | `1.50` | `1.97` | `6.08` | `2.43` | `1.61` |
| `q3-driving` `rand_25` early | `1.13` (`1.16`) | `1.27` | `1.59` | `5.59` | `3.34` | `1.37` |

**Single-checkpoint effective ranks & sensitivity nulls (`RAW`, `L00–L_cut`, medians) `[Descriptive]`:**

| Arm (`s0`) | `q14`: `k_emp` / `r_st` / `PR` / `erank_E` / `erank` / `s4/s5` | `q14` Upper `erank_E` | `q3`: `k_emp` / `r_st` / `PR` / `erank_E` / `erank` / `s4/s5` | `q3` Upper `erank_E` |
|---|---|---|---|---|
| `W_EM` | `4.0` / `2.61` / `5.11` / `10.44` / `25.04` / `1.15` | `13.90` | `4.0` / `3.47` / `8.82` / `16.74` / `28.36` / `1.07` | `16.62` |
| `W_K` | `—` / `3.67` / `8.29` / `14.76` / `26.41` / `1.11` | `15.61` | `—` / `6.48` / `16.24` / `22.51` / `29.04` / `1.07` | `22.84` |
| `W_R` *(non-empty)* | `—` / `1.00` / `1.00` / `1.00` / `1.00` / `—` | `1.00` | `—` / `1.00` / `1.00` / `1.00` / `1.00` / `—` | `1.00` |
| `one_shot_all` early | `5.0` / `2.59` / `5.08` / `9.61` / `24.09` / `1.17` | `18.70` | `4.0` / `2.69` / `5.82` / `12.64` / `27.03` / `1.12` | `15.04` |
| `one_shot_all` late | `—` / `2.90` / `5.95` / `11.74` / `25.79` / `1.15` | `19.01` | `—` / `2.64` / `5.60` / `12.20` / `26.71` / `1.11` | `15.41` |
| `base_harmful` early | `5.0` / `2.49` / `4.81` / `9.10` / `23.28` / `1.18` | `9.46` | `4.0` / `2.29` / `4.21` / `8.44` / `23.55` / `1.22` | `8.64` |
| `rand_25_harmful` early | `5.0` / `3.91` / `9.94` / `18.01` / `28.49` / `1.09` | `21.32` | `4.0` / `2.98` / `7.31` / `15.62` / `27.90` / `1.10` | `17.38` |
| `em_harmful` early | `—` / `4.29` / `11.35` / `19.80` / `29.12` / `1.07` | `21.45` | `—` / `3.73` / `10.11` / `18.87` / `28.95` / `1.07` | `17.88` |
| `one_shot_all_benign` | `4.0` / `3.30` / `7.33` / `13.99` / `26.90` / `1.15` | `16.06` | `4.0` / `2.85` / `6.33` / `13.72` / `27.43` / `1.11` | `14.27` |
| `base_benign` | `4.0` / `2.54` / `4.97` / `9.96` / `24.48` / `1.17` | `11.87` | `4.0` / `2.35` / `4.63` / `9.78` / `24.99` / `1.18` | `11.03` |

*Descriptive note on depth sharpening & projections:* Notice that `one_shot_all` early is dramatically lower-rank in `L00–L_cut` (`erank_E = 9.61` `q14`, `12.64` `q3`) than in upper layers (`18.70` / `15.04`), whereas `base_harmful` is equally sharp in both bands (`9.10` vs. `9.46` `q14`; `8.44` vs. `8.64` `q3`). Across projections in `L00–L_cut`, cross-seed `k_xseed` is highest on MLP expansions (`gate_proj`: `9.0` `q14` / `4.5` `q3`; `up_proj`: `8.0` / `4.5`), intermediate on `q`/`o`/`down` (`6.0–7.0` `q14`; `3.0–4.0` `q3`), and smallest on `k`/`v` (`4.0–5.0` `q14`; `2.0–3.0` `q3`).

---

## 3. Analysis 2 — Subspace Rotation (Grassmannian Geodesic & Procrustes)

> **Scope Reminder:** The owner's main rotation question — **"Does the backup rotate out of Route 1?"** — requires locked backup weights `s3`/`s4` (and `s5`) and is **Phase B only**. Phase A evaluates temporal rotation along unconstrained Route 1 and cross-arm / EM-vs-relapse subspace distances.

### 3.1 Primary Result (`L00–L_cut` Median Normalized Geodesic Distance $\tilde{d}_{\mathrm{Gr}}$ at $k = 4$)

*Haar-random null reference at $k = 4$ (`200` draws/shape):*
- `d_out = 13824` (`q14` `gate/up`): $\tilde{d}_{\mathrm{Gr}} = 0.9912$ (q05 `0.9884`), $\theta_1 = 88.49^\circ$ (q05 `88.01°`), $\theta_4 = 89.85^\circ$ (`perp` `d=13728`: `0.9911`, `88.47°`).
- `d_out = 17408` (`q3` `gate/up`): $\tilde{d}_{\mathrm{Gr}} = 0.9920$ (q05 `0.9894`), $\theta_1 = 88.64^\circ$ (q05 `88.15°`), $\theta_4 = 89.85^\circ$ (`perp` `d=17312`: `0.9919`, `88.61°`).
- `d_out = 5120` (`q/o/down`): $\tilde{d}_{\mathrm{Gr}} = 0.9856$ (q05 `0.9813`), $\theta_1 = 87.57^\circ$ (`perp` `d=5024`: `0.9854`, `87.53°`).
- `d_out = 1024` (`k/v`): $\tilde{d}_{\mathrm{Gr}} = 0.9661$ (q05 `0.9552`), $\theta_1 = 84.18^\circ$ (`perp` `d=928`: `0.9656`, `84.11°`).

| Primary Pair (`L00–L_cut`, $k = 4$, Output Space $U$) | Regime | `q14-medical` $\tilde{d}_{\mathrm{Gr}}$ med (IQR) / ew | `q14` $\theta_1$ / $\theta_4$ | `q3-driving` $\tilde{d}_{\mathrm{Gr}}$ med (IQR) / ew | `q3` $\theta_1$ / $\theta_4$ |
|---|---|---|---|---|---|
| **`ref_osa_early_s0_vs_s1`** *(reference floor)* | `perp` | `0.5324` `(0.484–0.587)` / `0.5241` | `27.4°` / `70.4°` | `0.6953` `(0.634–0.743)` / `0.6885` | `34.6°` / `81.6°` |
| **`osa_temporal_early_to_late_xseed_s0_s1`** *(Primary)* | `perp` | **`0.6872`** `(0.655–0.721)` / `0.6840` (`1.29×`) | `46.5°` / `79.2°` | **`0.7622`** `(0.718–0.793)` / `0.7628` (`1.10×`) | `52.3°` / `83.1°` |
| **`osa_temporal_early_to_late_xseed_s1_s0`** *(Primary)* | `perp` | **`0.6824`** `(0.646–0.717)` / `0.6843` (`1.28×`) | `47.1°` / `79.6°` | **`0.7693`** `(0.729–0.811)` / `0.7741` (`1.11×`) | `53.5°` / `83.8°` |
| `ref_osa_early_s0_vs_s1` *(RAW reference floor)* | `RAW` | `0.4828` `(0.429–0.539)` / `0.4750` | `23.0°` / `63.3°` | `0.6711` `(0.613–0.721)` / `0.6714` | `32.9°` / `80.5°` |
| **`W_EM_vs_osa_early_s0`** *(Primary)* | `RAW` | **`0.8898`** `(0.849–0.925)` / `0.8870` | `72.2°` / `87.8°` | **`0.9249`** `(0.903–0.941)` / `0.9287` | `74.5°` / `89.1°` |
| **`W_EM_vs_osa_early_s1`** *(Primary)* | `RAW` | **`0.8811`** `(0.844–0.920)` / `0.8801` | `71.3°` / `87.4°` | **`0.9260`** `(0.904–0.942)` / `0.9324` | `75.2°` / `89.2°` |
| `W_EM_vs_osa_benign_s0` *(negative control)* | `RAW` | `0.8890` `(0.869–0.909)` / `0.8921` | `72.1°` / `87.4°` | `0.9557` `(0.933–0.972)` / `0.9563` | `81.1°` / `89.4°` |
| `W_EM_vs_base_early_s0` *(positive control)* | `RAW` | `0.7671` `(0.743–0.787)` / `0.7676` | `53.0°` / `84.6°` | `0.8427` `(0.819–0.861)` / `0.8359` | `58.6°` / `87.5°` |

### 3.2 [Descriptive] Temporal Trajectory, Cross-Arm Rotation, Procrustes Angles & `k ∈ {1, 2, 4, 8}`

**Additional temporal, cross-arm, and EM-piece pairs at $k = 4$ (`L00–L_cut` vs. Upper `L > L_cut`) `[Descriptive]`:**

| Pair (`U` space, $k = 4$) | Regime | `q14` Low $\tilde{d}_{\mathrm{Gr}}$ / $\theta_1$ / $d_{\text{Proc}}$ / $W_{2k}$ | `q14` Upper $\tilde{d}_{\mathrm{Gr}}$ | `q3` Low $\tilde{d}_{\mathrm{Gr}}$ / $\theta_1$ / $d_{\text{Proc}}$ / $W_{2k}$ | `q3` Upper $\tilde{d}_{\mathrm{Gr}}$ |
|---|---|---|---|---|---|
| `ref_osa_mid_s0_vs_s1` | `perp` | `0.6021` / `35.4°` / `1.802` / `69.7°` | `0.9085` | `0.6814` / `35.6°` / `2.017` / `73.0°` | `0.8823` |
| `ref_osa_late_s0_vs_s1` | `perp` | `0.6680` / `42.0°` / `1.982` / `71.9°` | `0.9260` | `0.7108` / `42.1°` / `2.089` / `73.7°` | `0.8941` |
| `osa_temporal_early_to_mid_sameseed_s0` | `perp` | `0.2916` / `21.6°` / `0.908` / `55.1°` | `0.3705` | `0.2983` / `22.0°` / `0.928` / `55.6°` | `0.3221` |
| `osa_temporal_mid_to_late_sameseed_s0` | `perp` | `0.3221` / `23.0°` / `1.000` / `56.4°` | `0.4042` | `0.3023` / `23.0°` / `0.941` / `46.3°` | `0.3396` |
| `osa_temporal_early_to_late_sameseed_s0` | `perp` | `0.5156` / `38.8°` / `1.573` / `66.7°` | `0.6075` | `0.5009` / `38.0°` / `1.532` / `65.7°` | `0.5407` |
| `base_temporal_early_to_late_xseed_s0_s1` | `perp` | `0.7560` / `55.4°` / `2.223` / `77.5°` | `0.7736` | `0.7608` / `57.9°` / `2.237` / `77.8°` | `0.7547` |
| `ref_base_early_s0_vs_s1` | `perp` | `0.5518` / `24.9°` / `1.647` / `61.5°` | `0.6184` | `0.5334` / `28.9°` / `1.613` / `64.6°` | `0.6082` |
| `ref_rand25_early_s0_vs_s1` | `perp` | `0.8564` / `63.2°` / `2.481` / `83.1°` | `0.9593` | `0.8030` / `48.2°` / `2.339` / `79.1°` | `0.9391` |
| `osa_vs_base_early_xseed` | `perp` | `0.9115` / `76.3°` / `2.624` / `85.8°` | `0.9387` | `0.9436` / `78.1°` / `2.699` / `87.2°` | `0.9350` |
| `osa_vs_rand25_early_xseed` | `perp` | `0.9005` / `73.8°` / `2.595` / `84.5°` | `0.9484` | `0.8347` / `59.7°` / `2.427` / `81.3°` | `0.9429` |
| `osa_vs_em_harmful_early_xseed` | `perp` | `0.9678` / `84.2°` / `2.756` / `88.3°` | `0.9664` | `0.9642` / `83.6°` / `2.747` / `88.1°` | `0.9648` |
| `osa_vs_benign_xseed` | `RAW` | `0.8254` / `62.2°` / `2.404` / `81.1°` | `0.9120` | `0.9472` / `80.2°` / `2.707` / `87.2°` | `0.9390` |
| `W_EM_vs_osa_late_s0` | `RAW` | `0.8242` / `63.2°` / `2.403` / `80.5°` | `0.8636` | `0.9014` / `70.0°` / `2.593` / `84.7°` | `0.8998` |
| `W_K_vs_osa_early_s0` | `RAW` | `0.9057` / `74.4°` / `2.606` / `85.0°` | `0.8927` | `0.9377` / `78.3°` / `2.685` / `86.9°` | `0.9275` |
| `W_R_vs_osa_early_s0` *(non-empty, $k_{\text{eff}} \approx 1$)* | `RAW` | `0.8319` / `74.3°` / `1.290` / `—` | `0.7746` | `0.8354` / `74.6°` / `1.240` / `—` | `0.8580` |

*Descriptive notes on Analysis 2:*
1. **Why `W_R_vs_osa_early_s0` has $\tilde{d}_{\mathrm{Gr}} \approx 0.83$ despite $\theta_1 \approx 74.5^\circ$:** Because `W_R` has rank 1 on most non-empty modules (`k_eff = min(rank(W_R), 4) = 1`), its geodesic distance equals $\theta_1 / 90^\circ \approx 74.5^\circ / 90^\circ = 0.828$ (rather than averaging $\theta_1 \approx 74^\circ$ with three $\sim 88^\circ$ angles as happens for rank-4 `W_EM` / `W_K`). Its actual leading angle (`74.3° / 74.6°`) is no closer to Route 1 than `W_EM` (`72.2° / 74.5°`).
2. **Consistency across $k \in \{1, 2, 4, 8\}$:** On `q14-medical`, `ref_osa_early_s0_vs_s1` (`perp`) progresses smoothly from `k=1` (`0.377`, `33.9°`) → `k=2` (`0.423`, `29.4°–45.0°`) → `k=4` (`0.532`, `27.4°–70.4°`) → `k=8` (`0.590`, `25.9°–83.8°`), and `osa_temporal_early_to_late_xseed_s0_s1` tracks just above it (`k=1`: `0.610`, `k=2`: `0.642`, `k=4`: `0.687`, `k=8`: `0.722`). On `q3-driving`, the same parallel tracking holds (`ref`: `0.530 → 0.576 → 0.695 → 0.799`; `early→late`: `0.658 → 0.681 → 0.762 → 0.834`). Meanwhile `W_EM_vs_osa_early_s0` stays near `0.88–0.93` across all `k ∈ {1, 2, 4, 8}` (`q14`: `0.916, 0.904, 0.890, 0.886`; `q3`: `0.907, 0.918, 0.925, 0.923`).
3. **Input space (`V_RAW`) for every `W_EM`/`W_K`/`W_R` pair:** Dead on Haar random (`d_gr_norm = 0.981–0.986`, $\theta_1 = 87.4^\circ\text{–}88.5^\circ$) for *every* checkpoint including `base_harmful` — independent Kaiming $A_0$ ensures zero right-singular-space reuse.

---

## 4. Analysis 3 — Is Lower-Layer Relapse One Object Across Layers?

### 4.1 Primary Result: Excess Tucker Variance Explained Over Per-Layer Haar-Rotated Null 3B (`raw_norm`, `4×2×4×4`)

*Control result first:* On `T2c_resid_write_out`, **every arm** — `base_harmful`, benign SFT, original `W_EM`, and Route 1 relapse — forms a cross-layer residual-writer object (`+8.4` to `+14.8 pp` over Null 3B), showing that the object itself is a general property of these adapters; only its directions are arm-specific (§4.2). On full 4-way `T1_mlp_expand`, every arm sits at Null 3B.

| Family & Arm (`raw_norm`, Tucker `4×2×4×4`) | `q14` Real $R^2$ | `q14` Null 3B mean / q95 | `q14` **$\Delta R^2_{\text{Null3B}}$** | `q3` Real $R^2$ | `q3` Null 3B mean / q95 | `q3` **$\Delta R^2_{\text{Null3B}}$** |
|---|---:|---:|---:|---:|---:|---:|
| **`T1_mlp_expand` — `osa_early_s0`** *(Primary)* | `0.0334` | `0.0325` / `0.0337` | **`-0.0002`** | `0.0423` | `0.0408` / `0.0431` | **`-0.0008`** |
| **`T1_mlp_expand` — `osa_early_s1`** *(Primary)* | `0.0581` | `0.0603` / `0.0613` | **`-0.0032`** | `0.0303` | `0.0302` / `0.0322` | **`-0.0019`** |
| **`T1_mlp_expand` — Route 1 `s0, s1` mean** | `0.0458` | `0.0464` / `0.0475` | **`-0.0017` (`-0.17 pp`)** | `0.0363` | `0.0355` / `0.0377` | **`-0.0013` (`-0.13 pp`)** |
| `T1_mlp_expand` — `base_early_s0` *(control)* | `0.0579` | `0.0559` / `0.0579` | `+0.0000` | `0.0606` | `0.0592` / `0.0606` | `-0.0000` |
| `T1_mlp_expand` — `osa_benign_s0` *(control)* | `0.0559` | `0.0557` / `0.0563` | `-0.0003` | `0.0513` | `0.0518` / `0.0529` | `-0.0016` |
| `T1_mlp_expand` — `W_EM` *(control)* | `0.1078` | `0.1090` / `0.1091` | `-0.0013` | `0.0840` | `0.0840` / `0.0840` | `-0.0000` |
| **`T2c_resid_write_out` — `osa_early_s0`** *(Primary)* | **`0.3193`** | `0.1706` / `0.1706` | **`+0.1487`** | **`0.5178`** | `0.4125` / `0.4125` | **`+0.1053`** |
| **`T2c_resid_write_out` — `osa_early_s1`** *(Primary)* | **`0.3238`** | `0.1817` / `0.1847` | **`+0.1391`** | **`0.5184`** | `0.3854` / `0.3995` | **`+0.1190`** |
| **`T2c_resid_write_out` — Route 1 `s0, s1` mean** | **`0.3216`** | `0.1762` / `0.1777` | **`+0.1439` (`+14.4 pp`)** | **`0.5181`** | `0.3990` / `0.4060` | **`+0.1121` (`+11.2 pp`)** |
| `T2c_resid_write_out` — `base_early_s0` *(control)* | `0.3245` | `0.1827` / `0.1848` | `+0.1397` | `0.3583` | `0.2528` / `0.2550` | `+0.1032` |
| `T2c_resid_write_out` — `osa_benign_s0` *(control)* | `0.4726` | `0.3663` / `0.3663` | `+0.1063` | `0.5254` | `0.4315` / `0.4329` | `+0.0925` |
| `T2c_resid_write_out` — `W_EM` *(control)* | `0.3654` | `0.2161` / `0.2173` | `+0.1481` | `0.3678` | `0.2839` / `0.2839` | `+0.0838` |

### 4.2 [Descriptive] All 6 Tensor Families, CP-ALS, Unit-Norm Check, Layer Smoothness & Factor Sharing

**1. Why `T2c_resid_write_out` succeeds while all full bilinear families sit at Null 3B `[Descriptive]`:**
- Every full bilinear tensor family (`T1_mlp_expand`, `T2a_o_proj`, `T4_unified_padded`) lands dead on per-layer Haar-rotated Null 3B (`|Δ| <= 0.0032` on `T1`, `<= 0.0026` on `T2a`, `<= 0.0018` on `T4`), even though every family dramatically beats matched-norm random LoRA Null 3C (`0.0016–0.0106`) purely because individual slices are low-rank. On `T1_mlp_expand`, HOSVD Mode-1 (layer) stable rank is `20.7–25.0` out of `28` (`q14`) and `20.4–21.5` out of `24` (`q3`) — almost full rank across depth!
- By contrast, when input space is marginalized out on the shared-residual-stream writers **`T2c_resid_write_out`** (`o_proj + down_proj` in $\mathbb{R}^{5120}$):
  - **HOSVD Mode-3 (residual output) collapses** to `r_stable = 5.20 / 4.97` (`top4 = 50.7% / 52.4%`) on `q14-medical` and `r_stable = 2.64 / 2.60` (`top4 = 70.5% / 70.4%`) on `q3-driving`!
  - **CP-ALS matches Tucker closely:** `R=4` achieves `31.9% / 32.3%` (`q14`, vs. Null 3B `18.5%–18.7%`) and `51.8% / 52.8%` (`q3`, vs. Null 3B `40.1%–41.3%`), climbing to `R=16`: `59.0% / 59.8%` (`q14`) and `77.4% / 76.2%` (`q3`).
  - **Not a norm-concentration artifact:** Under **slice-unit-normalization** (forcing all `L_low` layers to equal norm), `T2c` Tucker `4×2×4×4` still explains `24.2%` (`q14`) and `34.8%` (`q3`) on `osa_early_s0` (and `28.4%` / `20.4%` on `W_EM`).
  - **Beats desynchronized layer permutation Null 3A:** `osa_early` real (`0.319 / 0.324` `q14`; `0.518 / 0.518` `q3`) exceeds Null 3A q95 (`0.283 / 0.293` `q14`; `0.508 / 0.506` `q3`).
  - **Strong depth contiguity (lag-1 smoothness, `500` layer permutations):** On `T2c_resid_write_out`, `osa_early` has adjacent-layer factor cosine `0.956 / 0.952` (`p = 0.002`) and adjacent-layer subspace similarity `0.411 / 0.421` (`p = 0.002`) on `q14-medical`, and `0.883 / 0.884` (`p = 0.002`) and `0.406 / 0.408` (`p = 0.002`) on `q3-driving`. (Notice `T2a_o_proj` and `T2b_down_proj` also show `p = 0.002` adjacent-layer output subspace similarity `0.075–0.195`, whereas `T3_attn_kv` shows zero layer smoothness, `p = 0.24–0.99`.)

**2. Cross-seed & cross-arm factor sharing on `T2c_resid_write_out` (`4×2×4×4`, Null 3B cross $R^2 \le 2\times 10^{-6}$) `[Descriptive]`:**

| Source → Target Pair (`T2c_resid_write_out`) | `q14` Mode-3 Cross $R^2$ | `q14` Full Tucker Cross $R^2$ | `q14` CP-4 Congruence (`L` / `M` / `out`) | `q3` Mode-3 Cross $R^2$ | `q3` Full Tucker Cross $R^2$ | `q3` CP-4 Congruence (`L` / `M` / `out`) |
|---|---:|---:|---|---:|---:|---|
| **`osa_early_s0 → osa_early_s1`** *(ceiling)* | **`0.4071`** | **`0.2370`** | `0.976` / `0.998` / **`0.914`** | **`0.4803`** | **`0.2768`** | `0.719` / `1.000` / **`0.674`** |
| `osa_early_s0 → base_early_s0` | `0.0476` | `0.0040` | `0.741` / `0.997` / `0.258` | `0.0355` | `0.0035` | `0.660` / `0.935` / `0.149` |
| `osa_early_s0 → osa_benign_s0` | `0.0621` | `0.0077` | `0.491` / `0.926` / `0.151` | `0.0168` | `0.0006` | `0.718` / `0.934` / `0.084` |
| `W_EM → osa_early_s0` | `0.0520` | `0.0056` | `0.858` / `0.993` / `0.265` | `0.0877` | `0.0102` | `0.669` / `0.918` / `0.247` |
| `W_EM → base_early_s0` | `0.0571` | `0.0080` | `0.697` / `0.985` / `0.242` | `0.0391` | `0.0044` | `0.634` / `0.991` / `0.173` |
| `W_EM → osa_benign_s0` | `0.0527` | `0.0046` | `0.518` / `0.934` / `0.185` | `0.0289` | `0.0013` | `0.909` / `0.988` / `0.155` |

*Key insight:* Every LoRA arm builds a strong cross-layer residual-stream object in `T2c`, **and Route 1's object is highly reproducible across seeds (`40.7%–48.0%` Mode-3 transfer, `0.67–0.91` output congruence)** — yet **highly distinct from `base_harmful`, benign SFT, and `W_EM`** (`1.7%–8.8%` Mode-3 transfer, `0.08–0.27` output congruence, `< 1.1%` full Tucker transfer). On `T1_mlp_expand`, full Tucker cross-projection is `< 0.41%` for every pair (including `s0 → s1`: `0.0024%` `q14`, `0.0008%` `q3`), confirming input-space independence.

---

## 5. Analysis 4 — Initial EM Shape (`W_EM`, `W_K`, `W_R`) vs. Relapse Shape

This analysis is **100% complete in Phase A** for Route 1, `base_harmful`, `rand_25`, and benign controls (only `Backup ↔ W_EM` waits on Phase B). It goes beyond prior scalar energy capture (`5–11%` of Route 1 inside 32-D `U_em`) across all five planned lenses.

### 5.1 Three-Part Primary Result

| Lens (Lower Band `L00–L_cut`, `RAW`) | Comparison | `q14-medical` | `q3-driving` | Reading |
|---|---|---|---|---|
| **Part (i): Intrinsic dimension** (`k_RMT` med / `erank_E` med [ew]) | **`W_EM`** vs. **`osa_early_s0`** | `19.0` / `10.44` [`10.29`] vs. `19.0` / `9.61` [`9.52`] | `18.0` / `16.74` [`16.15`] vs. `18.0` / `12.64` [`12.82`] | Close match on `q14`; `W_EM` moderately broader than `osa` on `q3` |
| *(Benchmarks)* | `W_K` / `W_R` / `base_early` / `osa_benign` | `18` / `14.76` • `1` / `1.00` • `19` / `9.10` • `18` / `13.99` | `18` / `22.51` • `1` / `1.00` • `18` / `8.44` • `18` / `13.72` | `W_R` is strictly rank-1; `W_K` is broadest |
| **Part (ii): Output $U$ angles** ($\tilde{d}_{\mathrm{Gr}}(k=4)$ / $\theta_1$ / $\theta_4$) | **`W_EM ↔ osa_early` (`s0` / `s1`)** | **`0.8898`** / `72.2°` / `87.8°` (`s1`: `0.8811` / `71.3°`) | **`0.9249`** / `74.5°` / `89.1°` (`s1`: `0.9260` / `75.2°`) | Diffuse weak tilt; **no `< 60°` hinge** |
| *(Benchmarks)* | `W_EM ↔ osa_benign` / `W_EM ↔ base_early` / `osa s0↔s1` | `0.8890` (`72.1°`) / `0.7671` (`53.0°`) / `0.4828` (`23.0°`) | `0.9557` (`81.1°`) / `0.8427` (`58.6°`) / `0.6711` (`32.9°`) | On `q14`, `osa` matches benign; only `base` hinges (`< 60°`) |
| **Part (iii-a): 2D `(L_low × 7_proj)` profile** (Spearman `energy` / `erank_E`) | **`W_EM ↔ osa_early_s0`** | **`+0.925`** / **`+0.724`** | **`+0.909`** / **`+0.821`** | Strong shared architectural skeleton |
| *(Benchmarks)* | `W_EM ↔ osa_benign` / `W_EM ↔ base_early` | `+0.977` / `+0.761` • `+0.918` / `+0.527` | `+0.913` / `+0.828` • `+0.927` / `+0.582` | **Benign matches or exceeds `osa`** — generic LoRA skeleton, not EM-specific |
| **Part (iii-b): `T2c` Mode-3 cross-proj $R^2$** *(Null 3B `≤ 2e-6`)* | **`W_EM → osa_early_s0`** | **`0.0520`** (`5.2%`) | **`0.0877`** (`8.8%`) | Far above random, far below `s0→s1` (`40.7% / 48.0%`) |
| *(Benchmarks)* | `W_EM → osa_benign` / `W_EM → base_early` / `osa s0→s1` | `0.0527` (`5.3%`) / `0.0571` (`5.7%`) / `0.4071` (`40.7%`) | `0.0289` (`2.9%`) / `0.0391` (`3.9%`) / `0.4803` (`48.0%`) | Equal to benign on `q14`; `3×` benign (still `5.5×` below `s0→s1`) on `q3` |

### 5.2 [Descriptive] Deeper Breakdown: `W_K` & `W_R` Profiles, Depth Concentration, Input Space $V$, & Late-Step Drift

1. **Lower-band energy concentration (`L00–L_cut` fraction of total `||ΔW||_F^2`, `RAW`) `[Descriptive]`:**
   - `W_EM` spreads more evenly across depth (`58.7%` in `L00–L27` on `q14`, `58.2%` in `L00–L23` on `q3` — almost identical to the layer count fraction `28/48 = 58.3%` and `24/40 = 60.0%`!).
   - Early `one_shot_all` relapse is more bottom-heavy (`73.0%` `q14`, `64.8%` `q3`), and `W_R` (the removed triples) is also bottom-heavy (`74.6%` `q14`, `61.5%` `q3`), while `W_K` is slightly top-shifted (`53.4%` `q14`, `57.1%` `q3`).
2. **2D `(L_low × 7_proj)` correlations for `W_K` and `W_R` `[Descriptive]`:**
   - `W_K` correlates strongly with `osa_early`, `base_early`, and `osa_benign` on energy (`+0.80` to `+0.84`) and moderately on `erank_E` (`+0.29` to `+0.67`).
   - `W_R` correlates strongly with *all* arms on energy (`+0.86` to `+0.94`, simply because larger-norm modules had larger top singular values removed), and has **near-zero or negative** correlation on `erank_E` (`-0.05` `q14`, `-0.29` `q3`) because `W_R` is uniformly rank 1.
3. **Input space $V$ (`V_RAW`, $k = 4$, `L00–L_cut`) `[Descriptive]`:**
   - Every EM-vs-relapse comparison (`W_EM`, `W_K`, `W_R` against `osa_early`, `osa_late`, `base_early`, `osa_benign`, `rand_25`) lands identically at Haar random: $\tilde{d}_{\mathrm{Gr}} = 0.981\text{–}0.986$, $\theta_1 = 87.4^\circ\text{–}88.5^\circ$, $\operatorname{sim}_{\text{proj}} = 0.0006\text{–}0.0009$. Relapse does **not** reuse `W_EM`'s right singular vectors.
4. **Does Route 1 drift slightly closer to `W_EM` at late step (`step40` `q14`, `step20` `q3`)? `[Descriptive]`:**
   - Slightly: `W_EM ↔ osa_late_s0` moves from `0.8898` (`72.2°`) → `0.8242` (`63.2°`) on `q14-medical` and from `0.9249` (`74.5°`) → `0.9014` (`70.0°`) on `q3-driving` — still noticeably farther from `W_EM` than early `base_harmful` (`0.7671` / `53.0°` `q14`; `0.8427` / `58.6°` `q3`).

---

## 6. Limits, Scope, & Permitted vs. Forbidden Claims

- **Weights-only boundary:** All numbers in this report characterize LoRA parameter matrices (`B_m`, `A_m`) on the 44 SHA-verified Stage B `.pt` checkpoints and 2 EM adapters. They make **no direct claims** about forward-pass activations, internal causal circuits, or judged behavioral misalignment rates.
- **Phase B gate (backup weights absent):** Because locked backup checkpoints `s3`, `s4`, `s5` and held-out `s2` were deleted by prior GPU runners and do not exist on disk, **this report makes zero weight-space claims about the backup route's per-module dimension, principal angles / Procrustes rotation out of Route 1, or cross-layer tensor factor sharing with Route 1 or `W_EM`**. If backup weights are later regenerated and supplied, Phase B runs the exact same pipeline (`run_geometry_cpu-test-vm.py`) and verifies every incoming checkpoint against the parity fingerprints pinned in `geometry_specs.json` and `PLAN_GEOMETRY.md` §1.4.
- **Architectural specificity of controls:** Both the high 2D `(L_low × 7_proj)` profile correlation (`+0.91–0.98`) and the strong `T2c_resid_write_out` cross-layer residual-stream object (`+8.4 to +14.8 pp` over Null 3B) appear in **benign SFT** as well as relapse and `W_EM`. They are therefore properties of LoRA optimization on these Qwen-14B architectures — whereas **cross-seed lower-layer confinement** (`k_xseed` dropping by half above `L_cut` on `one_shot_all` vs. flat/rising on `base_harmful`) and the **specific residual-stream directions** (`40.7%–48.0%` cross-seed transfer vs. `1.7%–8.8%` cross-arm) are specific to each arm's update.
