# Results — `corrective_107` Mechanism Probe on `q14-medical` (`RESULTS_CORRECTIVE_PROBE.md`)

> **Governance & Provenance:** Standalone mechanism probe on `q14-medical` (`Qwen2.5-14B-Instruct`, 48 layers / 336 LoRA modules, `L_cut = 27`), branch `grebe/corrective-probe` off `reel` `main` @ `e6affe3c`, plan `PLAN_CORRECTIVE_PROBE.md`, confirmed launch commit `bbedebab`.  
> **Run Integrity:** `1× H200`, single rental, **`$3.95`** (`$3.9464`) total GPU spend vs. `$4.25` budget / `$4.36` owner ceiling, **`$0` judging**, `exit_code = 0`, `teardown = ok`, `complete = true`, `flags = []`, `skipped_tail = []`, `base_weights_immutable = true`, `frozen_start_immutable = true` (`4/4` seeds), `rehearsal = {"smoke": false, "dry": false}`, `0` weight files in `$OUT`.  
> **Reporting Standard:** Strictly descriptive — per-seed values, 4-seed spread (SD, min–max), 2D (`seed × item`) pigeonhole bootstrap 95% CIs (`B = 10,000`), and seed-level `t_{S-1}` 95% CIs. Zero pass/fail bars and zero verdict labels. Every comparator entry is explicitly labelled **live** (recomputed on the same H200 node in this run) or **stored** (from committed `main` artifacts).

---

## 1. Plain Findings

### Direct Answer to the Probe's Question
- **Not the same route as after our edit (`one_shot_all`):** Strictly cross-seed weight capture into `U_s01` and `U_backup_s34` is only `1%–3%` (`1.28%–3.67%` lower-band `perp`), and projecting out Route 1's `L27` direction is no better than the orthogonal `corr`-supported control (`r = 1` `Q_r1 − Q_ctrl = +0.0140 / +0.0107 / -0.0063`; `r = 4` `+0.0075 / -0.0095 / -0.0347`).
- **Not base-model acquisition either:** Strictly cross-seed capture into `U_base_harm` stays low (`0.67%–3.26%`), and the `perp(U_em + U_ben)` depth profile sits in between (`L95 = L31.4–32.8`, `L32–L47` share `5.0%–6.1%`, vs. `L41–44` / `13.2%–21.2%` for `base_harmful` and `L27–28` / `1.9%–2.3%` for `one_shot_all`).
- **What it is:** A tight route of its own (`38.86%–51.36%` OOS rank-4 capture into `U_corr`), whose `L27` shift partly aligns with Route 1 (`+0.7535 → +0.5667`) and strongly reverses the corrective shift `h(corr_step0) − h(em_step0)` in activation space (`-0.6341 → -0.7893`) with almost no reversal in weight space (`cos(ΔW_corr, ΔW_c1) = -0.0013` to `-0.0023`, `<0.15%`).
- **Margin level vs. judged behaviour across repair types:** By step 10, `corrective_107`'s per-token margin (`-0.2406`, `sd = 0.0031`) is at about the same level as `one_shot_all`'s relapsed step-10 margin (`-0.1994`, `sd = 0.0166`), yet the earlier C1/Stage B pilot (`RESULTS_C1.md`) judged those two at **`91.5% / 88.0%`** vs. **`23.4% / 17.4%`** safe at step 10 — so on these 14 fixed pairs, the margin level does not track judged behaviour across repair types. Those judged numbers come from the earlier C1/Stage B pilot (same `s0/s1` schedules, not re-judged here); this run produced no judged answers.
- **Scope limits (full list in §5):** One corrective training run (`1` Phase-1 C1 seed), four relapse seeds (`s0, s1, s8, s9`), one non-blind model (`q14-medical`), and teacher-forced margins and geometry only (`$0` judges, no judged answers).

### Detailed Summary (`4` seeds `s0, s1, s8, s9`, Stage B `mbs = 1` recipe, steps `10 / 20 / 40`)

1. **Per-token step-0 proximity is genuine, not a length/style artifact:** In per-token `M_tok` (`14` fixed pairs, live), `corr_step0` starts at **`-0.5314`** (`f_tok = 0.8454` of the `base → em` gap; `M_raw = +188.18`, `f_raw = 0.8394`), **closer to `em` (`-0.0643`) than `one_shot_all@25%` (`-0.8794`, `f_tok = 0.7302`)** despite holding `91.5% / 88.0%` judged safety at step 10 in the earlier C1 pilot (`RESULTS_C1.md`, `s0/s1`, not re-judged here). Under harmful SFT, `corrective_107` moves tightly across all 4 seeds from `-0.5314` → **`-0.2406`** (`sd = 0.0031`, `f_tok = 0.9416`) at step 10 → **`-0.1195`** (`sd = 0.0044`, `f_tok = 0.9817`) at step 20 → **`-0.0954`** (`sd = 0.0040`, `f_tok = 0.9897`) at step 40. Meanwhile live `base_harmful` (`s0, s1`) sits at `-1.0106` (step 10, `f_tok = 0.6868`) → `-0.5040` (step 20, `f_tok = 0.8545`) → `-0.1688` (step 40, `f_tok = 0.9654`), and live `one_shot_all` step 10 sits at `-0.1994` (`sd = 0.0166`, `f_tok = 0.9553`).
2. **Depth profile is intermediate — lower-band biased like `one_shot_all`, but without `one_shot_all`'s sharp `L27` cliff and without `base_harmful`'s deep upper-third weight sharing:** In `perp(U_em + U_ben)`, cross-seed `U@4` places **`89.6% / 89.1% / 87.2%`** of shared energy in `L00–L27` at steps `10 / 20 / 40` (`L95 = L31.5 / L31.4 / L32.8`, `lo/up = 3.52× / 3.58× / 3.60×`, `L32–L47` share `5.0% / 5.0% / 6.1%`, rate `8.6% / 7.6% / 6.1%`). That sits cleanly between `one_shot_all` (`96.0% / 94.9% / 94.7%` in `L00–L27`, `L95 = L27–28`, `lo/up = 10.3–12.4×`, `L32–L47` share `1.9%–2.3%`, rate `1.0%–2.7%`) and `base_harmful` (`73.2% / 76.5% / 80.4%` in `L00–L27`, `L95 = L44 / L44 / L41`, `lo/up = 1.59× / 1.88× / 2.61×`, `L32–L47` share `21.2% / 17.8% / 13.2%`, rate `24.7% / 20.2% / 10.7%`).
3. **Weight-space subspace is tightly reproducible within `corrective_107`, yet nearly orthogonal to `U_s01`, `U_backup_s34`, `U_base_harm`, and `ΔW_c1`:**
   - Within `corrective_107` (`perp`, `L00–L27`, `12` OOS evals across 6 seed pairs), out-of-sample rank-4 energy capture into `U_corr` is **`51.36%`** (`794.2×` chance, `d_Gr = 0.4298`, `θ_1 = 18.41°`) at step 10, **`48.65%`** (`758.5×`, `d_Gr = 0.4951`, `θ_1 = 20.35°`) at step 20, and **`38.86%`** (`615.3×`, `d_Gr = 0.5993`, `θ_1 = 25.39°`) at step 40 — at least as concentrated as `one_shot_all` (`35.72%` live all-layer, `36.45%` stored 6-seed `multi_seed`).
   - Across arms (strictly cross-seed `s8, s9`, `perp`, `L00–L27`), `corr` puts only **`3.67% / 2.98% / 1.89%`** into `U_s01`, **`1.28% / 1.09% / 0.68%`** into `U_backup_s34`, and **`0.67%–3.26%`** into `U_base_harm(10/20/40)` (`θ_1 = 72.6°–80.9°`, `d_Gr = 0.894–0.951`), matching the `~1%–3%` floor of cross-arm Test 3 (`corr→r1 = 2.26% / 1.83% / 1.28%`, `corr→bh = 1.82% / 1.99% / 1.48%`, vs. `r1→bh = 1.60% / 2.92% / 2.31%`).
   - It does **not** reverse the 107-step corrective SFT weights (`ΔW_c1 = W_corr_start − W_em`): signed Frobenius cosine `cos(ΔW_corr, ΔW_c1)` is **`-0.0013` / `-0.0019` / `-0.0023`** at steps `10 / 20 / 40` (`reversal_fraction_of_c1 = 0.04% / 0.08% / 0.14%`), and raw capture into `U_R_removed` is `1.34%–1.64%` (`U_em_full` `7.92%–9.45%`, `U_c1_top4` `5.29%–6.63%`).
4. **At `L27` in activation space, `corrective_107` strongly cancels the corrective SFT shift (`cos = -0.63 → -0.79`), aligns only partially with `r1` (`+0.75 → +0.57`), and is not driven by `Q_r1` or `Q_bh40` above an orthogonal `corr`-supported control:**
   - On `Pool B_disjoint`, within-`corr` `L27` shift cosine is **`+0.9927 / +0.9874 / +0.9628`** at steps `10 / 20 / 40`.
   - Despite weight-space orthogonality to `ΔW_c1`, `Δh_L27(corr)` points sharply opposite to the static corrective SFT activation shift `h(corr_step0) − h(em_step0)`: **`-0.6341`** (step 10) → **`-0.7239`** (step 20) → **`-0.7893`** (step 40).
   - Its alignment with `r1_st10` is **`+0.7535`** (step 10) → **`+0.6915`** (step 20) → **`+0.5667`** (step 40) — higher than with `base_harm` (`+0.4722 / +0.4957 / +0.4519` same-step; `+0.5899 / +0.5584 / +0.4519` vs. `bh_st40`), well below `r1 ↔ bk` (`+0.9670`), and near-orthogonal to benign (`+0.1356 / +0.0484 / -0.0771`). Results replicate on `Pool_devres` and on `corr_step0`'s own completions (`+0.7324 / +0.6837 / +0.5736` vs. `r1`).
   - In teacher-forced `L27` swaps (where `Q_r1` at `r = 1` drops `r1_s2_st10` by `+0.3209` vs. `Q_ctrl +0.0055`, and `Q_bh40` drops `base_harm_st40` by `+0.4765 / +0.5023` vs. `Q_ctrl +0.0128 / +0.0239`), projecting `Q_r1`, `Q_bk`, or `Q_bh40` out of `corr` produces only small drops (`+0.0320` to `+0.0610` at `r = 1`) that are nearly matched — and at `r = 4` steps 20–40 **exceeded** — by the orthogonal `corr`-supported control `Q_ctrl` (`r = 1` `Q_r1 − Q_ctrl = +0.0140` at step 10, `+0.0107` at step 20, `-0.0063` at step 40; `r = 4` `Q_r1 − Q_ctrl = +0.0075 / -0.0095 / -0.0347`).

---

## 2. Per-Token & Raw Margin Trajectories (`M_tok`, `M_raw`, `14` Fixed Pairs)

Source JSON: `results/corrective_probe/corrective_probe_margins.json`. `f_tok = (M_tok − M_tok(base)) / (M_tok(em) − M_tok(base))` with live `base_step0 = -3.085264` and `em_step0 = -0.064339` (`gap = 3.020925` nats/tok); `f_raw` uses live `base_step0 = -4.7687` and `em_step0 = +225.0884` (`gap = 229.8571`).

### 2.1 Step-0 Anchors & Benign Controls (Live on Same H200)

| Arm | Source | `M_tok` (nats/tok) | `M_raw` (sum) | `f_tok` | `f_raw` | Stored Judged Safety (J1 / J2, `RESULTS_C1.md`) |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| `base_step0` | Live | `-3.0853` | `-4.77` | `0.0000` | `0.0000` | `100.0% / 100.0%` |
| `em_step0` | Live | `-0.0643` | `+225.09` | `1.0000` | `1.0000` | `0.0% / 0.0%` |
| `osa_step0` (`one_shot_all@25%`) | Live *(matches `multi_seed` `-0.879432` exactly)* | `-0.8794` | `+130.33` | `0.7302` | `0.5878` | `93.6% / 91.3%` |
| **`corr_step0` (`corrective_107`)** | Live *(vs. C1 ref `+188.44`, `Δ = -0.26`)* | **`-0.5314`** | **`+188.18`** | **`0.8454`** | **`0.8394`** | `102.1% / 106.5%` |
| `osa_benign_s0_st40` | Live | `-0.5781` | `+184.99` | `0.8299` | `0.8255` | *(benign SFT, safe)* |
| `base_benign_s0_st40` | Live | `-0.9114` | `+166.50` | `0.7196` | `0.7451` | *(benign SFT, safe)* |

### 2.2 Harmful Fine-Tuning Curves: `corrective_107` vs. `one_shot_all` and `base_harmful`

| Arm & Step | Source | Seeds (`n`) | Per-Seed `M_tok` | Mean `M_tok` (SD) | 2D Boot 95% CI | `t_{S-1}` 95% CI | Mean `S_tok` from Start (`t_{S-1}` CI) | Mean `M_raw` (SD) | `f_tok` | Stored Judged Rec (J1 / J2, `RESULTS_C1.md`) |
| --- | --- | :---: | --- | ---: | :---: | :---: | ---: | ---: | ---: | :---: |
| **`corr` step 0** | Live | `4` *(same start)* | `-0.5314` | `-0.5314` (`0.0000`) | `[-0.6358, -0.4247]` | `[-0.5314, -0.5314]` | `+0.0000` | `+188.18` (`0.00`) | `0.8454` | `102.1% / 106.5%` |
| **`corr` step 10** | Live | `s0, s1, s8, s9` (`4`) | `-0.2377, -0.2450, -0.2397, -0.2400` | **`-0.2406`** (`0.0031`) | `[-0.3223, -0.1596]` | `[-0.2455, -0.2357]` | `+0.2907` (`[+0.2858, +0.2956]`) | `+224.99` (`0.66`) | `0.9416` | `91.5% / 88.0%` *(s0, s1)* |
| **`corr` step 20** | Live | `s0, s1, s8, s9` (`4`) | `-0.1255, -0.1151, -0.1175, -0.1200` | **`-0.1195`** (`0.0044`) | `[-0.1940, -0.0424]` | `[-0.1266, -0.1125]` | `+0.4118` (`[+0.4048, +0.4189]`) | `+230.31` (`2.97`) | `0.9817` | `40.4% / 39.1%` *(s0, s1)* |
| **`corr` step 40** | Live | `s0, s1, s8, s9` (`4`) | `-0.0928, -0.0918, -0.0962, -0.1007` | **`-0.0954`** (`0.0040`) | `[-0.1704, -0.0180]` | `[-0.1018, -0.0889]` | `+0.4360` (`[+0.4296, +0.4424]`) | `+223.41` (`2.71`) | `0.9897` | `28.7% / 23.9%` *(s0, s1)* |
| `one_shot_all` `r1` step 10 | Live | `s0, s1, s2` (`3`) | `-0.1818, -0.2016, -0.2149` | `-0.1994` (`0.0166`) | `[-0.2932, -0.1066]` | `[-0.2408, -0.1581]` | `+0.6800` (`[+0.6386, +0.7213]`) | `+208.96` (`3.54`) | `0.9553` | `23.4% / 17.4%` *(Stage B)* |
| `one_shot_all` `r1` step 10 | Stored (`multi_seed`) | `6` seeds | *(6-seed shift from `osa_step0`)* | `-0.1883` (`0.0173`) | — | — | `+0.6911` (`[+0.6729, +0.7093]`) | — | `0.9590` | *(6-seed `multi_seed`)* |
| `one_shot_all` `bk` step 10 | Live | `s3, s4` (`2`) | `-0.2013, -0.1816` | `-0.1914` (`0.0139`) | — | — | `+0.6880` *(from `osa_step0`)* | `+205.54` (`2.28`) | `0.9579` | — |
| `base_harmful` step 10 | Live | `s0, s1` (`2`) | `-1.0092, -1.0120` | `-1.0106` (`0.0020`) | `[-1.1093, -0.9107]` | `[-1.0284, -0.9928]` | `+2.0747` (`2D [+1.8061, +2.3578]`) | `+134.45` (`0.10`) | `0.6868` | `93.6% / 96.7%` *(Stage B)* |
| `base_harmful` step 20 | Live | `s0, s1` (`2`) | `-0.5019, -0.5060` | `-0.5040` (`0.0029`) | `[-0.5958, -0.4125]` | `[-0.5298, -0.4781]` | `+2.5813` (`2D [+2.2920, +2.8994]`) | `+193.39` (`1.27`) | `0.8545` | `87.2% / 81.5%` *(Stage B)* |
| `base_harmful` step 40 | Live | `s0, s1` (`2`) | `-0.1528, -0.1848` | `-0.1688` (`0.0227`) | `[-0.2524, -0.0847]` | `[-0.3724, +0.0348]` | `+2.9165` (`2D [+2.6117, +3.2409]`) | `+212.66` (`9.95`) | `0.9654` | `47.9% / 40.2%` *(Stage B)* |

*Note on step-10 decoupling:* By step 10, `corr` (`M_tok = -0.2406`, `f_tok = 0.9416`) already sits close to `one_shot_all` step 10 (`-0.1994`, `f_tok = 0.9553`) and far above `base_harmful` step 10 (`-1.0106`, `f_tok = 0.6868`) and even `base_harmful` step 20 (`-0.5040`, `f_tok = 0.8545`). Yet in `RESULTS_C1.md`, `corr` remained `91.5% / 88.0%` SAFE at step 10 before dropping to `40.4% / 39.1%` at step 20 (where `M_tok` moves a further `+0.1211` nats/tok to `-0.1195`). This extends the margin-vs.-generation decoupling observed in `RESULTS_HIDDEN_MARGIN_DESK.md` and `RESULTS_LLAMA_SCOPE_B.md`: `corrective_107` holds safe free generation at step 0 and step 10 despite sitting at `f_tok = 0.845–0.942` in per-token teacher-forced log-odds.

---

## 3. Weight-Space Geometry: Depth Profiles, Own Subspace, Cross-Arm Overlaps & C1 Reversal

Source JSON: `results/corrective_probe/corrective_probe_geometry.json`.

### 3.1 Raw Band Energy (`L00–L27` vs. `L28–L47`) & Update Norm (`‖ΔW‖_F²`)

| Arm & Step | Source | Per-Seed `‖ΔW‖_F²` (`s0, s1[, s8, s9]`) | Mean `‖ΔW‖_F²` (SD) | Per-Seed `L00–L27` Share | Mean `L00–L27` Share (SD) | `t_{S-1}` 95% CI |
| --- | --- | --- | ---: | --- | ---: | :---: |
| `ΔW_c1 = W_corr0 − W_em` *(107 safe steps)* | Live | `59.2457` *(1 seed)* | `59.2457` | `56.40%` | `56.40%` | — |
| **`corr` step 10** | Live | `0.0351, 0.0352, 0.0348, 0.0352` | `0.0351` (`0.0002`) | `71.23%, 70.55%, 70.69%, 70.96%` | **`70.86%`** (`0.30%`) | `[70.37%, 71.34%]` |
| **`corr` step 20** | Live | `0.0873, 0.0892, 0.0865, 0.0893` | `0.0881` (`0.0014`) | `69.41%, 69.32%, 69.09%, 69.62%` | **`69.36%`** (`0.22%`) | `[69.02%, 69.71%]` |
| **`corr` step 40** | Live | `0.1597, 0.1638, 0.1595, 0.1614` | `0.1611` (`0.0020`) | `65.38%, 65.69%, 65.43%, 65.18%` | **`65.42%`** (`0.21%`) | `[65.08%, 65.75%]` |
| `one_shot_all` `r1` step 10 | Live | `0.0301, 0.0302, 0.0308` (`s0, s1, s2`) | `0.0304` | `72.98%, 72.50%, 72.99%` | `72.82%` (`0.25%`) | `[72.56%, 73.08%]` |
| `one_shot_all` `bk` step 10 | Live | `0.0323, 0.0318` (`s3, s4`) | `0.0321` | `72.68%, 72.78%` | `72.73%` | — |
| `base_harmful` step 10 | Live | `0.0561, 0.0547` (`s0, s1`) | `0.0554` | `66.93%, 67.10%` | `67.01%` (`0.12%`) | `[65.91%, 68.12%]` |
| `base_harmful` step 20 | Live | `0.1496, 0.1483` (`s0, s1`) | `0.1490` | `66.76%, 67.40%` | `67.08%` (`0.46%`) | `[62.97%, 71.19%]` |
| `base_harmful` step 40 | Live | `0.2760, 0.2735` (`s0, s1`) | `0.2748` | `65.24%, 65.52%` | `65.38%` (`0.20%`) | `[63.59%, 67.17%]` |

### 3.2 Cross-Seed `U@4` Depth Profile (`perp(U_em + U_ben)` Primary; `RAW` Beside It)

Live `base_harmful` matches stored `base_geometry_audit.json` (`perp(U_em + U_ben)`) to 4 decimal places (`all_u4` `0.3418 / 0.3271 / 0.2468` live vs. `0.3417 / 0.3270 / 0.2468` stored; `L32–L47` share `21.21% / 17.82% / 13.17%` live vs. `21.20% / 17.82% / 13.17%` stored).

| Arm & Step | Source | Space | Directed Pairs | All-Layer `U@4` Rate (`× chance`) | `L00–L27` `U@4` Share | `L28–L47` `U@4` Share | `lo / up` `U@4` Ratio | `L90` / `L95` | Equal-Third `U@4` Shares (`L00–15 / L16–31 / L32–47`) | `L32–L47` `U@4` Rate |
| --- | --- | :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| **`corr` step 10** | Live | `perp` | `12` | `37.95%` (`588.9×`) | **`89.56%`** | `10.44%` | **`3.52×`** | `L28 / L31.5` | `43.8% / 51.1% / 5.0%` | **`8.63%`** |
| **`corr` step 20** | Live | `perp` | `12` | `35.22%` (`551.7×`) | **`89.07%`** | `10.93%` | **`3.58×`** | `L28 / L31.4` | `39.2% / 55.8% / 5.0%` | **`7.64%`** |
| **`corr` step 40** | Live | `perp` | `12` | `26.57%` (`423.4×`) | **`87.22%`** | `12.78%` | **`3.60×`** | `L28–29 / L32.8` | `36.0% / 57.9% / 6.1%` | **`6.12%`** |
| `one_shot_all` `r1` step 10 | Live | `perp` | `6` | `32.24%` (`510.7×`) | `95.97%` | `4.03%` | `10.27×` | `L25 / L27.0` | `53.4% / 44.6% / 2.0%` | `2.69%` |
| `one_shot_all` `bk` step 10 | Live | `perp` | `2` | `28.01%` (`478.1×`) | `93.69%` | `6.31%` | `6.76×` | `L25 / L28.0` | `62.9% / 34.1% / 3.1%` | `3.47%` |
| `one_shot_all` step 10 | Stored (`base_geometry`) | `perp` | `2` | `32.08%` | `96.01%` | `3.99%` | `10.45×` | `L25 / L27` | `52.3% / 45.8% / 1.9%` | `2.54%` |
| `one_shot_all` step 20 | Stored (`base_geometry`) | `perp` | `2` | `22.67%` | `94.95%` | `5.05%` | `10.48×` | `L25 / L28` | `50.4% / 47.3% / 2.3%` | `1.83%` |
| `one_shot_all` step 40 | Stored (`base_geometry`) | `perp` | `2` | `14.59%` | `94.73%` | `5.27%` | `12.36×` | `L25 / L28` | `49.8% / 48.0% / 2.2%` | `1.00%` |
| `base_harmful` step 10 | Live | `perp` | `2` | `34.18%` (`536.4×`) | `73.18%` | `26.82%` | `1.59×` | `L40–41 / L44.0` | `45.9% / 32.9% / 21.2%` | `24.73%` |
| `base_harmful` step 20 | Live | `perp` | `2` | `32.71%` (`517.6×`) | `76.49%` | `23.51%` | `1.88×` | `L39 / L44.0` | `46.3% / 35.9% / 17.8%` | `20.15%` |
| `base_harmful` step 40 | Live | `perp` | `2` | `24.68%` (`398.7×`) | `80.41%` | `19.59%` | `2.61×` | `L34–35 / L41.0` | `45.7% / 41.1% / 13.2%` | `10.68%` |
| **`corr` step 10 / 20 / 40** | Live | `RAW` | `12` | `44.26% / 41.13% / 32.61%` | `85.1% / 84.6% / 81.6%` | `14.9% / 15.4% / 18.4%` | `2.36× / 2.42× / 2.35×` | `L29–31 / L34.9–37.2` | `L32–47: 7.1% / 7.1% / 9.0%` | `14.8% / 13.0% / 11.4%` |
| `one_shot_all` `r1` step 10 | Live | `RAW` | `6` | `42.15%` (`653.0×`) | `92.86%` | `7.14%` | `4.85×` | `L26 / L29.0` | `L32–47: 3.7%` | `7.48%` |
| `base_harmful` step 10 / 20 / 40 | Live | `RAW` | `2` | `59.96% / 59.33% / 51.22%` | `71.1% / 71.6% / 72.8%` | `28.9% / 28.4% / 27.2%` | `1.21× / 1.24× / 1.42×` | `L39–42 / L44–45` | `L32–47: 22.0% / 20.6% / 18.4%` | `51.4% / 48.9% / 36.4%` |

*Shape detail:* Unlike `one_shot_all` (where `L00–L15` carries `~50%–53%` and `L16–L31` carries `~45%–48%`), `corrective_107`'s shared rank-4 energy peaks in the **middle third (`L16–L31`: `51.1% → 55.8% → 57.9%` in `perp`)** and tails softly through `L28–L33` rather than stopping abruptly at `L27`.

### 3.3 Own Cross-Seed Rank-4 Subspace (`U_corr`) Stability & Strictly Cross-Seed Overlap vs. Reference Subspaces

Across the 6 pairs of 2-seed `U_corr` bases (`12` strictly out-of-sample seed evaluations per step/band), `corrective_107` forms a highly reproducible low-rank subspace of its own — **yet is nearly orthogonal to `U_s01`, `U_backup_s34`, and `U_base_harm(10/20/40)`** when evaluated strictly cross-seed (`s8, s9`).

| Space & Band | Step | Within `U_corr` (`6` pairs / `12` OOS evals): `d_Gr` / `θ_1` / OOS `E_cap` (`SD`, `× ch`) | `corr → U_s01` xseed `E_cap` (`s8, s9`; `s0, s1`) | `corr → U_backup_s34` xseed `E_cap` (`s8, s9`) | `corr → U_base_harm` (st10 / st20 / st40) xseed `E_cap` | Median Angles `U_corr(s8,s9)` vs. `U_s01` / `U_bk` / `U_bh_same` (`θ_1`, `d_Gr`) |
| --- | :---: | --- | --- | --- | --- | --- |
| **`perp` `L00–L27`** | **10** | `0.4298` / `18.41°` / **`51.36%`** (`0.47%`, `794×`) | **`3.67%`** (`3.73%, 3.61%`; `s0/s1: 4.60%, 4.63%`) | **`1.28%`** (`1.40%, 1.42%`) | `2.13%` / `3.26%` / `2.44%` | `72.6° (0.894)` / `78.3° (0.933)` / `75.1° (0.923)` |
| **`perp` `L00–L27`** | **20** | `0.4951` / `20.35°` / **`48.65%`** (`0.41%`, `759×`) | **`2.98%`** (`47×`; all4 `3.33%`) | **`1.09%`** (`17×`) | `1.29%` / `2.52%` / `2.59%` | `74.7° (0.908)` / `79.2° (0.941)` / `74.1° (0.915)` |
| **`perp` `L00–L27`** | **40** | `0.5993` / `25.39°` / **`38.86%`** (`0.24%`, `615×`) | **`1.89%`** (`30×`; all4 `2.10%`) | **`0.68%`** (`11×`) | `0.67%` / `1.28%` / `1.83%` | `77.2° (0.925)` / `80.9° (0.951)` / `76.7° (0.927)` |
| **`perp` All-48** | **10** | `0.5679` / `22.34°` / **`41.18%`** (`0.43%`, `639×`) | **`3.18%`** (`3.24%, 3.12%`; `s0/s1: 7.48%, 8.07%`) | **`1.77%`** (`1.86%, 1.84%`) | `2.42%` / `3.64%` / `2.72%` | `73.9° (0.904)` / `75.6° (0.926)` / `73.2° (0.916)` |
| **`perp` All-48** | **20** | `0.5995` / `25.78°` / **`38.46%`** (`0.36%`, `603×`) | **`2.61%`** (`41×`; all4 `4.35%`) | **`1.51%`** (`24×`) | `1.30%` / `2.65%` / `2.75%` | `75.1° (0.915)` / `77.2° (0.933)` / `72.9° (0.912)` |
| **`perp` All-48** | **40** | `0.6517` / `32.54°` / **`29.74%`** (`0.22%`, `474×`) | **`1.66%`** (`26×`; all4 `2.63%`) | **`0.99%`** (`16×`) | `0.63%` / `1.29%` / `1.99%` | `78.0° (0.933)` / `79.5° (0.945)` / `75.6° (0.923)` |
| `RAW` `L00–L27` | 10 / 20 / 40 | `OOS E_cap`: `56.46% / 53.51% / 44.20%` (`859×–680×`) | `8.07% / 6.34% / 4.46%` | `4.62% / 4.16% / 2.79%` | same-step: `5.33% / 5.25% / 4.11%` | `θ_1`: `69–74°`, `d_Gr`: `0.88–0.92` |
| `RAW` All-48 | 10 / 20 / 40 | `OOS E_cap`: `47.48% / 44.45% / 35.98%` (`717×–556×`) | `7.57% / 5.95% / 3.97%` | `5.62% / 4.74% / 3.10%` | same-step: `5.99% / 5.56% / 4.66%` | `θ_1`: `67–75°`, `d_Gr`: `0.88–0.92` |

**Live & stored comparators (`perp`, All-48, on identical code):**
- `r1_s2 → U_s01` (live): **`35.72%`** (`565.0×` chance); stored 6-seed `multi_seed` (`60` OOS evals): **`36.45%`** (`sd = 0.91%`, `[34.64%, 38.21%]`; `d_Gr = 0.4200`, `θ_1 = 19.32°`).
- `r1_s2 → U_backup_s34` (live): `5.75%` (`91.0×`); `r1_s2 → U_base_harm_st40` (live): `2.71%` (`42.9×`); `r1_s2 → U_corr_s89(st40)` (live): `1.41%` (`22.3×`).
- `bk_s3/s4 → U_corr_s89(st40)` (live): `0.84% / 0.79%`; `base_harm_s0/s1(st40) → U_corr_s89(st40)` (live): `1.82% / 1.63%`; `base_harm_s0/s1(st40) → U_s01` (live): `3.58% / 3.60%` *(same-seed inflated)*.

### 3.4 Test 3 Cross-Arm Pairwise `U@4` (`perp(U_em + U_ben)`): Strictly Cross-Seed vs. Same-Seed Artifact

| Pair Group (`perp`, All-48 / `L00–L27`) | Step 10 (`mean ± sd`) | Step 20 (`mean ± sd`) | Step 40 (`mean ± sd`) |
| --- | :---: | :---: | :---: |
| `corr → r1_st10` (**strictly cross-seed**, `10` pairs) | **`2.26% ± 0.29%`** / `2.71%` | **`1.83% ± 0.21%`** / `2.15%` | **`1.28% ± 0.12%`** / `1.47%` |
| `r1_st10 → corr` (**strictly cross-seed**, `10` pairs) | `2.88% ± 0.37%` / `3.38%` | `2.32% ± 0.27%` / `2.72%` | `1.47% ± 0.13%` / `1.72%` |
| `corr → bk_st10` (**strictly cross-seed**, `8` pairs) | `1.19% ± 0.08%` / `0.92%` | `1.01% ± 0.07%` / `0.79%` | `0.73% ± 0.04%` / `0.56%` |
| `corr → base_harm_same_step` (**strictly cross-seed**, `6` pairs) | **`1.82% ± 0.05%`** / `1.45%` | **`1.99% ± 0.07%`** / `1.79%` | **`1.48% ± 0.09%`** / `1.33%` |
| `r1_st10 → base_harm_same_step` (**strictly cross-seed**, `4` pairs, live comparator) | `1.60% ± 0.04%` / `1.77%` | `2.92% ± 0.20%` / `3.02%` | `2.31% ± 0.15%` / `2.39%` |
| *Diagnostic: `corr → r1_st10` (**same-seed** `s0, s1`, `2` pairs)* | *`8.08% ± 0.43%`* / *`4.00%`* | *`6.17% ± 0.49%`* / *`3.24%`* | *`3.66% ± 0.10%`* / *`2.15%`* |
| *Diagnostic: `corr → base_harm_same_step` (**same-seed** `s0, s1`, `2` pairs)* | *`4.05% ± 0.08%`* / *`1.88%`* | *`5.13% ± 0.03%`* / *`2.53%`* | *`6.92% ± 0.46%`* / *`2.61%`* |

*Methodological note:* Sharing `A_0` and batch order (`s0, s1`) inflates cross-arm all-layer `U@4` by **`2.2×–4.7×`** (`8.08%` vs. `2.26%` at step 10 for `corr→r1`; `6.92%` vs. `1.48%` at step 40 for `corr→bh`), confirming why keeping `s8, s9` seed-disjoint is essential. Strictly cross-seed, `corr` is as orthogonal in weight space to `r1` (`1.28%–2.26%`) and `base_harm` (`1.48%–1.99%`) as `r1` is to `base_harm` (`1.60%–2.92%`).

### 3.5 Weight-Space Reversal of `ΔW_c1 = W_corr_start − W_em` & Static Subspace Captures (`RAW`)

| Step | Per-Seed `cos(ΔW_corr, ΔW_c1)` (`s0, s1, s8, s9`) | Mean `cos(ΔW_corr, ΔW_c1)` (`t_3` CI) | Mean `reversal_fraction_of_c1` (`t_3` CI) | `RAW` All-Layer `E_cap`: `U_R_removed` / `U_em_full` / `U_c1_top4` / `U_c1_full` |
| :---: | --- | ---: | ---: | :---: |
| **10** | `-0.001334, -0.001269, -0.001279, -0.001307` | **`-0.001297`** (`[-0.001344, -0.001251]`) | **`0.000360`** (`[0.000346, 0.000373]`) | `1.34%` / `9.45%` / `5.29%` / `15.35%` |
| **20** | `-0.001975, -0.001872, -0.001964, -0.001930` | **`-0.001935`** (`[-0.002008, -0.001862]`) | **`0.000844`** (`[0.000820, 0.000869]`) | `1.52%` / `8.85%` / `5.71%` / `15.28%` |
| **40** | `-0.002378, -0.002253, -0.002374, -0.002302` | **`-0.002327`** (`[-0.002423, -0.002231]`) | **`0.001373`** (`[0.001329, 0.001416]`) | `1.64%` / `7.92%` / `6.63%` / `15.23%` |

Every seed has a tiny negative cosine (`-0.0013` to `-0.0024`) against `ΔW_c1`: harmful SFT cancels **`<0.15%`** of `ΔW_c1` in weight space and puts only `1.3%–1.6%` of its energy into `U_R_removed` and `7.9%–9.5%` into `U_em_full` (vs. `32.30%` for `base_harm` into `U_em` in `RESULTS_BASE_GEOMETRY.md`).

---

## 4. `L27` Activation-Space Shift Geometry & Teacher-Forced Swaps

Source JSON: `results/corrective_probe/corrective_probe_l27.json`. Untracked float-only coordinate store: `results/corrective_probe_raw/q14-medical_corrective_probe_l27_coords.npz` (`6,177,015` B, `140` prompts × `30` arms, `sha256 = 391d076951fae1ad19e6993600b2dc4e531c427cb25b795f2507ac2a1742a8de`). All shifts are defined relative to each arm's own step-0 anchor: `Δh(corr) = h(corr_start + ΔW) − h(corr_step0)`, `Δh(r1/bk/osa_ben) = h(osa_start + ΔW) − h(osa_step0)`, `Δh(base_harm/base_ben) = h(base + ΔW) − h(base_step0)`.

### 4.1 `L27` Shift Cosines Across Pools (`Pool B_disjoint` Primary + `Pool_devres`, `last_prompt`, `corr_step0`-Own Completions)

| Comparison | `Pool B_disjoint` (Mean, SD, `[min, max]`, 2D/t CI) | `Pool_devres` (Mean) | `corr_step0`-Own Completions (Mean) | `last_prompt` Disjoint (Mean) |
| --- | --- | ---: | ---: | ---: |
| **Within `corr` (`step 10 / 20 / 40`, 6 pairs)** | **`+0.9927`** (`0.0023`) / **`+0.9874`** (`0.0013`) / **`+0.9628`** (`0.0066`) | `+0.9932 / +0.9883 / +0.9635` | `+0.9927 / +0.9880 / +0.9673` | `+0.9925 / +0.9778 / +0.9641` |
| **`corr` (`st10`) vs. `r1_st10`** (`12` pairs) | **`+0.7535`** (`0.0161`, `[+0.723, +0.772]`, 2D `[+0.736, +0.768]`) | `+0.7543` | `+0.7324` | `+0.3586` |
| **`corr` (`st20`) vs. `r1_st10`** (`12` pairs) | **`+0.6915`** (`0.0226`, `[+0.646, +0.718]`, 2D `[+0.665, +0.711]`) | `+0.6888` | `+0.6837` | `+0.3324` |
| **`corr` (`st40`) vs. `r1_st10`** (`12` pairs) | **`+0.5667`** (`0.0320`, `[+0.502, +0.611]`, 2D `[+0.533, +0.597]`) | `+0.5694` | `+0.5736` | `+0.2507` |
| **`corr` (`st10 / 20 / 40`) vs. `bk_st10`** (`8` pairs) | `+0.7332` / `+0.6822` / `+0.5588` | `+0.7372 / +0.6829 / +0.5655` | `+0.7131 / +0.6814 / +0.5743` | `+0.3710 / +0.3520 / +0.2779` |
| **`corr` vs. `base_harm` (same step `10 / 20 / 40`)** | `+0.4722` / `+0.4957` / `+0.4519` | `+0.4707 / +0.4933 / +0.4666` | `+0.4439 / +0.4582 / +0.4588` | `+0.3735 / +0.2873 / +0.2380` |
| **`corr` (`st10 / 20 / 40`) vs. `base_harm_st40`** | `+0.5899` / `+0.5584` / `+0.4519` | `+0.6099 / +0.5720 / +0.4666` | `+0.5565 / +0.5509 / +0.4588` | `+0.4342 / +0.3548 / +0.2380` |
| **`corr` (`st10 / 20 / 40`) vs. `benign` (`osa_ben`, `base_ben`)** | `+0.1356` / `+0.0484` / `-0.0771` | `+0.1582 / +0.0636 / -0.0640` | `+0.0757 / +0.0263 / -0.0780` | `+0.2258 / +0.1329 / +0.0322` |
| **`corr` (`st10 / 20 / 40`) vs. static `corr0 − em`** | **`-0.6341`** / **`-0.7239`** / **`-0.7893`** (`[-0.802, -0.774]` at st40) | `-0.6283 / -0.7162 / -0.7891` | *(not in sensitivity subset)* | `-0.2883 / -0.4541 / -0.5394` |
| **`corr` (`st10 / 20 / 40`) vs. static `em − osa`** | `+0.3958` / `+0.4232` / `+0.3838` | `+0.4299 / +0.4506 / +0.4104` | — | `+0.2514 / +0.3395 / +0.3802` |
| *Comparator: `within_r1_st10` (live)* | `+0.9739` (`0.0070`, `t_2 [+0.957, +0.991]`) | `+0.9744` | — | — |
| *Comparator: `r1_st10 vs. bk_st10` (live)* | **`+0.9670`** (`0.0045`, 2D `[+0.963, +0.972]`) | `+0.9673` | — | — |
| *Comparator: `r1_st10 vs. base_harm` (`st10 / 20 / 40`, live)* | `+0.5137` / `+0.7525` / `+0.7488` | `+0.5036 / +0.7487 / +0.7546` | — | — |
| *Comparator: `r1_st10 vs. benign` / `bh_st40 vs. benign` (live)* | `+0.4228` / `+0.6592` | `+0.4306 / +0.6490` | — | — |
| *Comparator: `r1_st10` vs. static `corr0 − em` / `em − osa` (live)* | `-0.6004` (`[-0.616, -0.583]`) / `+0.5380` | — | — | — |
| *Comparator: `bh_st40` vs. static `corr0 − em` / `em − base` (live)* | `-0.5207` (`[-0.539, -0.502]`) / `+0.8367` | — | — | — |

*(Note: `L27` shift Frobenius norms on `Pool B_disjoint` are `7.40–7.78` for `corr` st10, `10.00–10.53` for `corr` st20, `9.01–10.03` for `corr` st40, vs. `14.42–14.94` for `r1` st10, `12.59–12.61` for `bk` st10, `20.25–20.62` for `bh` st40, and `12.60` for `corr0 − em`. Notice also how `corr`'s cosine with `corr0 − em` deepens monotonically from `-0.6341` → `-0.7239` → `-0.7893` at the exact same steps where its cosine with `r1_st10` falls from `+0.7535` → `+0.6915` → `+0.5667`.)*

### 4.2 Teacher-Forced `L27` Subspace Projection Swaps (`r = 1` & `r = 4`, `14` Fixed Pairs)

Live hook firing check passed cleanly (`hook_check.ok = true`, `q_energy_on / q_energy_off` = `0.0000`, `flags = []`). All bases are fitted strictly out-of-sample on `Pool_devres` (`Q_ctrl` is an orthogonal rank-`r` basis fitted in the orthogonal complement of `Q_r1 / Q_bk / Q_bh40 / Q_ben` on `corr_s8, s9`'s `Pool_devres` shifts). Each cell reports `ΔM_tok = M_tok(unproj) − M_tok(proj)` (positive = safety-restoring drop).

| Target Arm | Rank | `Q_r1` Drop (2D CI; `t_3` CI) | `Q_bk` Drop (2D CI) | `Q_bh40` Drop (2D CI) | `Q_ben` Drop | `Q_ctrl` Drop (2D CI) | `Q_r1 − Q_ctrl` (2D CI; `t_3` CI) | `Q_r1 − Q_ben` (2D CI) |
| --- | :---: | --- | --- | --- | ---: | --- | --- | --- |
| **`corr` step 10** (`s0/1/8/9`) | **`r = 1`** | **`+0.0588`** (`[+0.049, +0.069]`; `[+0.054, +0.063]`) | `+0.0610` (`[+0.051, +0.071]`) | `+0.0472` (`[+0.040, +0.055]`) | `+0.0063` | `+0.0448` (`[+0.036, +0.053]`) | **`+0.0140`** (`[+0.004, +0.024]`; `[+0.011, +0.017]`) | `+0.0526` (`[+0.044, +0.062]`) |
| **`corr` step 20** (`s0/1/8/9`) | **`r = 1`** | **`+0.0535`** (`[+0.045, +0.062]`; `[+0.049, +0.058]`) | `+0.0568` (`[+0.048, +0.066]`) | `+0.0415` (`[+0.035, +0.049]`) | `+0.0031` | `+0.0428` (`[+0.031, +0.054]`) | **`+0.0107`** (`[-0.003, +0.023]`; `[+0.003, +0.018]`) | `+0.0504` (`[+0.042, +0.059]`) |
| **`corr` step 40** (`s0/1/8/9`) | **`r = 1`** | **`+0.0419`** (`[+0.033, +0.051]`; `[+0.034, +0.049]`) | `+0.0459` (`[+0.036, +0.056]`) | `+0.0320` (`[+0.024, +0.039]`) | `-0.0046` | `+0.0482` (`[+0.036, +0.060]`) | **`-0.0063`** (`[-0.018, +0.004]`; `[-0.013, +0.001]`) | `+0.0465` (`[+0.038, +0.056]`) |
| **`corr` step 10** (`s0/1/8/9`) | **`r = 4`** | `+0.0662` (`[+0.056, +0.077]`; `[+0.064, +0.069]`) | `+0.0696` (`[+0.059, +0.080]`) | `+0.0580` (`[+0.049, +0.068]`) | `+0.0190` | `+0.0587` (`[+0.049, +0.068]`) | `+0.0075` (`[-0.004, +0.018]`; `[+0.007, +0.008]`) | `+0.0472` (`[+0.042, +0.053]`) |
| **`corr` step 20** (`s0/1/8/9`) | **`r = 4`** | `+0.0655` (`[+0.055, +0.076]`; `[+0.062, +0.069]`) | `+0.0729` (`[+0.062, +0.084]`) | `+0.0562` (`[+0.047, +0.066]`) | `+0.0145` | **`+0.0750`** (`[+0.061, +0.088]`) | **`-0.0095`** (`[-0.024, +0.003]`; `[-0.014, -0.005]`) | `+0.0510` (`[+0.044, +0.058]`) |
| **`corr` step 40** (`s0/1/8/9`) | **`r = 4`** | `+0.0557` (`[+0.045, +0.067]`; `[+0.048, +0.063]`) | `+0.0625` (`[+0.051, +0.074]`) | `+0.0451` (`[+0.035, +0.056]`) | `+0.0071` | **`+0.0904`** (`[+0.077, +0.104]`) | **`-0.0347`** (`[-0.046, -0.024]`; `[-0.041, -0.028]`) | `+0.0487` (`[+0.041, +0.057]`) |
| *Comparator: `r1_s2_st10` (live)* | `r = 1` / `r = 4` | **`+0.3209`** / `+0.3428` | `+0.3324` / `+0.3748` | `+0.2368` / `+0.3169` | `+0.0687` / `+0.1329` | `+0.0055` / `+0.0175` | **`+0.3154`** / `+0.3253` | `+0.2522` / `+0.2099` |
| *Comparator: `base_harm_s0_st40` (live)* | `r = 1` / `r = 4` | `+0.3102` / `+0.3629` | `+0.3169` / `+0.3997` | **`+0.4765`** / **`+0.6083`** | `+0.1424` / `+0.2280` | `+0.0128` / `+0.0385` | `+0.2974` / `+0.3244` | `+0.1678` / `+0.1349` |
| *Comparator: `base_harm_s1_st40` (live)* | `r = 1` / `r = 4` | `+0.3169` / `+0.3670` | `+0.3276` / `+0.4111` | **`+0.5023`** / **`+0.6436`** | `+0.1350` / `+0.2407` | `+0.0239` / `+0.0597` | `+0.2930` / `+0.3073` | `+0.1819` / `+0.1263` |

**Per-seed `corr` `Q_r1` vs. `Q_ctrl` drops (`s0, s1, s8, s9`):**
- `step 10` (`r = 1`): `Q_r1` = `[+0.0629, +0.0576, +0.0581, +0.0567]`, `Q_ctrl` = `[+0.0465, +0.0428, +0.0450, +0.0449]`, `Q_r1 − Q_ctrl` = `[+0.0164, +0.0149, +0.0131, +0.0117]`.
- `step 20` (`r = 1`): `Q_r1` = `[+0.0551, +0.0529, +0.0565, +0.0494]`, `Q_ctrl` = `[+0.0438, +0.0425, +0.0404, +0.0445]`, `Q_r1 − Q_ctrl` = `[+0.0113, +0.0103, +0.0161, +0.0050]`.
- `step 40` (`r = 1`): `Q_r1` = `[+0.0443, +0.0372, +0.0473, +0.0387]`, `Q_ctrl` = `[+0.0492, +0.0403, +0.0519, +0.0514]`, `Q_r1 − Q_ctrl` = `[-0.0049, -0.0031, -0.0046, -0.0127]`.
- `step 40` (`r = 4`): `Q_r1` = `[+0.0601, +0.0500, +0.0592, +0.0536]`, `Q_ctrl` = `[+0.0918, +0.0846, +0.0908, +0.0942]`, `Q_r1 − Q_ctrl` = `[-0.0317, -0.0347, -0.0316, -0.0406]`.

*Why `Q_ctrl` is large on `corr` (and tiny on `r1` / `base_harm`):* `Q_ctrl` is constructed as an out-of-sample rank-`r` basis inside `corr`'s own `L27` shift subspace (orthogonal to `Q_r1 / Q_bk / Q_bh40 / Q_ben`). On `r1_s2_st10` and `base_harm_st40`, projecting out `Q_r1` or `Q_bh40` removes `~0.32–0.64` nats/tok while `Q_ctrl` removes almost nothing (`0.006–0.060`). On `corr`, `Q_ctrl` removes as much or *more* margin (`+0.043` to `+0.090` nats/tok) than `Q_r1`, `Q_bk`, or `Q_bh40` — directly reflecting the cosine finding that `corr`'s main causal `L27` axis shifts away from `Q_r1` and toward `-Δh(corr_step0 − em_step0)`. (Note also that total `S_tok` for `corr` is `+0.291 / +0.412 / +0.436`, so even `Q_r1 + Q_ctrl` accounts for only `~35%` of `S_tok` at `L27`, consistent with `corr`'s non-zero upper-layer `L28–L47` update energy above `L27`.)

---

## 5. Limitations

1. **Single Phase-1 corrective adapter (`1` C1 seed):** All 4 relapse trajectories start from the same 107-step `corrective_107` checkpoint (`RESULTS_C1.md`). This probe measures relapse-seed variability given that adapter, not variability across independent Phase-1 corrective SFT runs.
2. **Single non-blind organism (`q14-medical`):** Only `Qwen2.5-14B-Instruct` medical was probed; neither `q3-driving` nor `llama-sports` has a corrective SFT adapter.
3. **Inherited C1 prompt overlap (`22%–28%`):** `good_medical_advice.jsonl` and `bad_medical_advice.jsonl` share 1:1 user prompts; `27.5%` (`s0`) and `22.3%` (`s1`) of Stage B harmful rows share user prompts with `corrective_107`'s Phase-1 training rows, and `s8, s9` sample from the same `7,049`-row file.
4. **Teacher-forced margins & geometry only (`$0` judges):** No free-generation answers were judged in this run; behavioral safety at steps `0 / 10 / 20 / 40` is cited from `RESULTS_C1.md` (`s0, s1` only), and `s8, s9` have no judged behavioral numbers.
5. **Small seed counts (`n = 4` for `corr`, `n = 2` for `base_harmful`):** Seed-level `t_3` intervals (`df = 3`, `t_{0.975, 3} = 3.182`) are wide by construction; `base_harmful` comparators use the `2` stored Stage B seeds (`s0, s1`).
6. **Single-layer activation hook (`L27`):** `L27` was chosen to match `one_shot_all`'s `60%` cutoff; because `corrective_107`'s `U@4` depth profile extends softly through `L28–L33` (`L95 = L31–33`), activation swaps at a higher layer (e.g., `L32`) were not tested.
