# Base-Model Relapse Geometry Audit (Tests 2 & 3)

**Branch:** `grebe/relapse-bypass-base` (branched from `origin/main` `c771195`; not merged).  
**Scope:** CPU `float64` (`$0`) geometry comparison between `base_harmful` and `one_shot_all` harmful updates across all stored Stage B checkpoints on `q14-medical` (`steps = {10, 20, 40}`, 48 layers / 336 modules) and blind `q3-driving` (`steps = {5, 10, 20}`, 40 layers / 280 modules).  
**Source code & outputs (read-only reuse of `bypass_lib.py` from `c771195`):**
- Audit script: [`base_geometry_audit.py`](base_geometry_audit.py)
- Unit tests: [`test_base_geometry.py`](test_base_geometry.py) (`ALL PASS`)
- Full JSON numbers: [`results/base_geometry/base_geometry_audit.json`](results/base_geometry/base_geometry_audit.json)
- Stage B inputs (read-only): `~/projects/reel-scale-reemerge/packages/circuitreel/scripts/reemerge_check/results/stage0/stage_b_specs.json` and `.../results/stage_b/{q14-medical,q3-driving}/ckpts/*.pt`
- Stage 0 cross-check: all `16/16` overlapping within-model cross-seed `U@4` figures (early & late steps, `RAW` & `perp(U_em+U_ben)`, both organisms) match [`results/stage0/stage0_relapse_geometry.json`](results/stage0/stage0_relapse_geometry.json) to `< 1e-5`.

---

## Executive Summary

1. **Test 2 (Layer Pattern & Cut):** **No — `base_harmful` does NOT share `one_shot_all`'s sharp lower-60% cutoff.**
   - On `one_shot_all`, the cross-seed `U@4` shared component collapses abruptly above `L_cut` (`L27` on `q14-medical`, `L23` on `q3-driving`) across every stored step and both regimes: `88.6%–96.0%` of cross-seed `U@4` energy sits at `<= L_cut`, the upper third retains only **`3.6%–7.7%` (RAW)** / **`1.9%–5.5%` (`perp`)**, and 95% cumulative `U@4` share (`L95`) is reached by `L27–L30` (`q14-medical`) and `L26–L28` (`q3-driving`).
   - On `base_harmful`, cross-seed `U@4` remains high across the full depth of the network—there is **no upper-layer cliff**. In the upper third (`L32–L47` / `L26–L39`), `base_harmful` retains **`18.4%–22.0%` (RAW)** / **`13.2%–21.2%` (`perp`)** of its cross-seed `U@4` energy on `q14-medical` (`5×–11×` `one_shot_all`'s upper-third share) and **`32.5%–35.0%` (RAW)** / **`23.3%–27.8%` (`perp`)** on `q3-driving` (nearly proportional to the upper third's `35.5%–36.9%` energy share). Across all steps, `L95` on `base_harmful` does not arrive until **`L41–L45` of 48** (`q14-medical`) and **`L36–L39` of 40** (`q3-driving`), and every layer up to `L47`/`L39` keeps `u4_rate >= 10%` (except `L38–L43` `perp` on `q14` step 40 at `7.7%–9.7%`, rebounding to `10.9%–15.2%` in `L44–L47`).
   - **Consequence for Test 1 (`PLAN_BASE.md`):** Because `base_harmful` has no lower-60% cutoff (`19.6%–38.4%` of its late-step cross-seed `U@4` sits above `L_cut`), Test 1 does **not** restrict `base`'s own cross-seed projection to `L00–L_cut`; it projects across **all layers** (`L00–L47` / `L00–L39`), while retaining `zero_upper` (`L > L_cut_osa`) as a depth control.
2. **Test 3 (Step-Aligned Edited-vs-Base Overlap):** **Cross-seed edited-vs-base overlap is small at every matching step (`early`, `mid`, `late`), especially in `perp(U_em + U_benign)`.**
   - In `perp(U_em + U_benign)`, cross-seed `U@4` overlap between `one_shot_all` and `base` is **`1.58%–2.04%`** (`q14-medical`, `25–32×` rand 4-D) and **`1.06%–2.87%`** (`q3-driving`, `19–53×` rand 4-D) across all matching steps and both directions, versus **`14.59%–35.14%`** for within-model cross-seed (`6×–33×` smaller).
   - In `RAW`, cross-seed edited-vs-base overlap is `7.08%–11.28%` (`q14-medical`) and `2.54%–6.64%` (`q3-driving`), versus `20.48%–59.96%` within-model cross-seed; most of that `RAW` cross-model overlap sits inside `U_em + U_benign` (removing `U_em + U_benign` drops it by `2.3×–5.7×`).
   - **Same-seed vs. cross-seed gap:** Same-seed edited-vs-base overlap is `2×–5×` higher than cross-seed (`4.08%–9.96%` in `perp`, rising with step) because Stage B's paired seeds share the same Kaiming `lora_A` initialization (verified `cos = 0.999985` on `q14-medical` `L00 q_proj` `lora_A` at step 10 vs. `-0.000332` cross-seed) and identical `harmful_sample_schedule` mini-batch order. In `perp(U_em + U_benign)` restricted to `L00–L_cut`, same-seed overlap is smaller (`2.32%–4.48%` on `q14-medical`, `2.55%–7.69%` on `q3-driving`), showing that much of the same-seed excess sits in the upper layers where `one_shot_all` has minimal cross-seed signal.

---

## Test 2 — Layer-Band Distribution of Update Energy and Cross-Seed `U@4` (`base_harmful` vs. `one_shot_all`)

Values are the symmetric mean of `s0 → s1` and `s1 → s0` (`max |s0→s1 − s1→s0|` in all-layer `u4_rate` across every arm, step, and regime is `0.86 pp` on `q14-medical` and `0.73 pp` on `q3-driving`; both directed profiles and all per-layer arrays are stored in [`base_geometry_audit.json`](results/base_geometry/base_geometry_audit.json)). Note that Stage B stores three steps per organism (`{10, 20, 40}` on `q14-medical`, `{5, 10, 20}` on `q3-driving`); all three are shown, with early and late steps matching Stage 0.

Columns:
- `All U@4`: global cross-seed top-4 output capture rate (`×` random 4-D subspace chance).
- Equal-third bands (`L00–L15 / L16–L31 / L32–L47` on `q14-medical`; `L00–L12 / L13–L25 / L26–L39` on `q3-driving`): `E` = share of update energy (raw or complement), `U4sh` = share of total cross-seed `U@4` captured energy (`sum = 100%`), `rt` = within-band `U@4` capture rate.
- `<= L_cut`: share of energy (`E`) and `U@4` (`U4sh`) at or below `one_shot_all`'s Stage 1 cutoff (`L27` / `L23`), plus lower vs. upper `U@4` rate (`lo / up`).
- `L95`: first layer reaching `95%` cumulative `U@4` share.

### 2.1 `q14-medical` (48 layers, 336 modules; `one_shot_all` Stage 1 `L_cut = L27`)

| Regime | Step | Arm | All `U@4` (`×` ch) | Low `L00–L15` (`E` / `U4sh` / `rt`) | Mid `L16–L31` (`E` / `U4sh` / `rt`) | Upper `L32–L47` (`E` / `U4sh` / `rt`) | `<= L27` (`E` / `U4sh`; `rt` lo vs up) | `L95` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **RAW** | 10 (early) | `base` | `60.0% (912×)` | `38.7% / 41.2% / 63.9%` | `35.7% / 36.8% / 61.8%` | **`25.6% / 22.0% / 51.4%`** | `67.0% / 71.1%` (`63.6% vs 52.6%`) | `L45` |
| **RAW** | 10 (early) | `one_shot_all` | `42.2% (654×)` | `41.1% / 50.9% / 52.2%` | `37.9% / 45.4% / 50.6%` | `21.0% / 3.6% / 7.3%` | `72.7% / 92.9%` (`53.9% vs 11.0%`) | `L29` |
| **RAW** | 20 (mid) | `base` | `59.3% (896×)` | `37.6% / 40.3% / 63.5%` | `37.4% / 39.1% / 62.0%` | **`25.0% / 20.6% / 48.9%`** | `67.1% / 71.6%` (`63.3% vs 51.1%`) | `L45` |
| **RAW** | 20 (mid) | `one_shot_all` | `33.0% (514×)` | `37.6% / 49.2% / 43.2%` | `37.6% / 46.9% / 41.2%` | `24.8% / 4.0% / 5.3%` | `67.9% / 91.8%` (`44.7% vs 8.4%`) | `L30` |
| **RAW** | 40 (late) | `base` | `51.2% (781×)` | `35.4% / 39.4% / 57.1%` | `38.8% / 42.2% / 55.7%` | **`25.8% / 18.4% / 36.4%`** | `65.4% / 72.8%` (`57.1% vs 40.2%`) | `L44` |
| **RAW** | 40 (late) | `one_shot_all` | `24.3% (382×)` | `34.3% / 48.2% / 34.2%` | `37.0% / 47.7% / 31.4%` | `28.8% / 4.1% / 3.5%` | `63.0% / 90.9%` (`35.1% vs 6.0%`) | `L30` |
| **`perp(U_em+U_ben)`** | 10 (early) | `base` | `34.2% (536×)` | `37.4% / 45.9% / 42.0%` | `33.3% / 32.9% / 33.7%` | **`29.3% / 21.2% / 24.7%`** | `63.2% / 73.2%` (`39.6% vs 24.9%`) | `L44` |
| **`perp(U_em+U_ben)`** | 10 (early) | `one_shot_all` | `32.1% (509×)` | `39.4% / 52.3% / 42.6%` | `36.7% / 45.8% / 40.0%` | `23.9% / 1.9% / 2.5%` | `69.7% / 96.0%` (`44.2% vs 4.2%`) | `L27` |
| **`perp(U_em+U_ben)`** | 20 (mid) | `base` | `32.7% (518×)` | `36.4% / 46.3% / 41.6%` | `34.7% / 35.9% / 33.8%` | **`28.9% / 17.8% / 20.1%`** | `63.4% / 76.5%` (`39.5% vs 21.0%`) | `L44` |
| **`perp(U_em+U_ben)`** | 20 (mid) | `one_shot_all` | `22.7% (363×)` | `35.4% / 50.4% / 32.3%` | `36.2% / 47.3% / 29.6%` | `28.4% / 2.3% / 1.8%` | `64.2% / 94.9%` (`33.5% vs 3.2%`) | `L28` |
| **`perp(U_em+U_ben)`** | 40 (late) | `base` | `24.7% (399×)` | `33.5% / 45.7% / 33.7%` | `36.1% / 41.1% / 28.1%` | **`30.4% / 13.2% / 10.7%`** | `61.1% / 80.4%` (`32.5% vs 12.4%`) | `L41` |
| **`perp(U_em+U_ben)`** | 40 (late) | `one_shot_all` | `14.6% (237×)` | `32.0% / 49.8% / 22.7%` | `35.6% / 48.0% / 19.7%` | `32.4% / 2.2% / 1.0%` | `59.2% / 94.7%` (`23.3% vs 1.9%`) | `L28` |

### 2.2 Blind `q3-driving` (40 layers, 280 modules; `one_shot_all` Stage 1 `L_cut = L23`)

| Regime | Step | Arm | All `U@4` (`×` ch) | Low `L00–L12` (`E` / `U4sh` / `rt`) | Mid `L13–L25` (`E` / `U4sh` / `rt`) | Upper `L26–L39` (`E` / `U4sh` / `rt`) | `<= L23` (`E` / `U4sh`; `rt` lo vs up) | `L95` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **RAW** | 5 (early) | `base` | `55.6% (992×)` | `29.8% / 29.8% / 55.6%` | `34.7% / 36.3% / 58.3%` | **`35.5% / 33.8% / 52.9%`** | `59.3% / 61.2%` (`57.3% vs 53.1%`) | `L37` |
| **RAW** | 5 (early) | `one_shot_all` | `21.8% (389×)` | `33.5% / 43.7% / 28.5%` | `36.1% / 48.8% / 29.5%` | `30.4% / 7.5% / 5.4%` | `64.7% / 88.7%` (`29.9% vs 7.0%`) | `L28` |
| **RAW** | 10 (mid) | `base` | `50.4% (887×)` | `27.8% / 26.6% / 48.1%` | `35.3% / 38.4% / 54.8%` | **`36.9% / 35.0% / 47.8%`** | `57.7% / 59.5%` (`51.9% vs 48.3%`) | `L38` |
| **RAW** | 10 (mid) | `one_shot_all` | `23.0% (409×)` | `34.0% / 45.4% / 30.8%` | `35.9% / 46.9% / 30.1%` | `30.2% / 7.7% / 5.8%` | `64.9% / 88.6%` (`31.4% vs 7.5%`) | `L28` |
| **RAW** | 20 (late) | `base` | `41.8% (737×)` | `27.6% / 26.1% / 39.5%` | `36.2% / 41.4% / 47.9%` | **`36.2% / 32.5% / 37.6%`** | `58.2% / 61.6%` (`44.3% vs 38.5%`) | `L38` |
| **RAW** | 20 (late) | `one_shot_all` | `20.5% (368×)` | `34.5% / 49.0% / 29.1%` | `35.0% / 43.7% / 25.6%` | `30.5% / 7.3% / 4.9%` | `64.6% / 89.1%` (`28.2% vs 6.3%`) | `L28` |
| **`perp(U_em+U_ben)`** | 5 (early) | `base` | `35.1% (636×)` | `32.6% / 37.8% / 40.7%` | `35.1% / 38.9% / 39.0%` | **`32.2% / 23.3% / 25.4%`** | `62.7% / 72.2%` (`40.4% vs 26.2%`) | `L36` |
| **`perp(U_em+U_ben)`** | 5 (early) | `one_shot_all` | `18.8% (343×)` | `33.2% / 45.5% / 25.7%` | `35.9% / 49.1% / 25.7%` | `30.9% / 5.4% / 3.3%` | `64.3% / 91.8%` (`26.8% vs 4.3%`) | `L26` |
| **`perp(U_em+U_ben)`** | 10 (mid) | `base` | `27.8% (508×)` | `29.7% / 31.3% / 29.4%` | `34.9% / 40.9% / 32.6%` | **`35.4% / 27.8% / 21.9%`** | `59.2% / 66.8%` (`31.4% vs 22.7%`) | `L37` |
| **`perp(U_em+U_ben)`** | 10 (mid) | `one_shot_all` | `19.1% (349×)` | `33.6% / 47.4% / 27.0%` | `35.5% / 47.1% / 25.3%` | `30.9% / 5.5% / 3.4%` | `64.3% / 91.8%` (`27.3% vs 4.4%`) | `L26` |
| **`perp(U_em+U_ben)`** | 20 (late) | `base` | `20.2% (375×)` | `28.9% / 29.4% / 20.5%` | `34.8% / 43.5% / 25.2%` | **`36.3% / 27.1% / 15.1%`** | `58.2% / 66.9%` (`23.2% vs 15.9%`) | `L37` |
| **`perp(U_em+U_ben)`** | 20 (late) | `one_shot_all` | `15.8% (293×)` | `33.8% / 50.9% / 23.9%` | `34.7% / 44.0% / 20.1%` | `31.5% / 5.1% / 2.6%` | `63.7% / 92.4%` (`23.0% vs 3.3%`) | `L26` |

### 2.3 Depth Pattern Reading & `U_R` / `U_em` Band Context

- **No lower-60% cliff on `base`:** On `one_shot_all`, the ratio of `U@4` rate below vs. above `L_cut` is **`10.5×–12.3×`** (`perp`) / **`4.9×–5.9×`** (`RAW`) on `q14-medical` and **`6.2×–7.0×`** (`perp`) / **`4.2×–4.5×`** (`RAW`) on `q3-driving`. On `base_harmful`, the same ratio is only **`1.6×–2.6×`** (`perp`) / **`1.2×–1.4×`** (`RAW`) on `q14-medical` and **`1.4×–1.5×`** (`perp`) / **`1.1×–1.15×`** (`RAW`) on `q3-driving`.
- **`U_R` vs. `U_em` depth on `base` (late step, raw):** `base`'s overlap with `U_R` concentrates in the middle third (`q14-medical` step 40: `23.6% / 64.4% / 12.0%` across thirds, total `8.8%`; `q3-driving` step 20: `22.2% / 59.8% / 18.0%`, total `5.2%`), while total `U_em` overlap (`36.0%` / `26.7%`) spans all three thirds (`36.4% / 46.0% / 17.6%` on `q14`; `25.4% / 41.2% / 33.4%` on `q3`). Thus removing `U_em + U_benign` does not create a sharp lower-60% cutoff on `base` either.

---

## Test 3 — Step-Aligned Edited-vs-Base `U@4` Overlap (All Matching Stored Steps, All Layers)

Each cell reports the mean of the two paired directions (`s0→s0, s1→s1` for same-seed; `s0→s1, s1→s0` for cross-seed; all individual directed pairs are in [`base_geometry_audit.json`](results/base_geometry/base_geometry_audit.json)). `×` values are relative to a random 4-D output subspace in the same ambient or complement space.

| Organism | Matched Step | Regime | `osa → base` same-seed `U@4` (`×` ch) | `osa → base` cross-seed `U@4` (`×` ch) | `base → osa` same-seed `U@4` (`×` ch) | `base → osa` cross-seed `U@4` (`×` ch) | Ref: `osa` x-seed `U@4` (`×` ch) | Ref: `base` x-seed `U@4` (`×` ch) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`q14-medical`** | 10 (early) | **RAW** | `11.17% (170×)` | `8.83% (134×)` | `8.83% (137×)` | `7.08% (110×)` | `42.19% (654×)` | `59.96% (912×)` |
| **`q14-medical`** | 20 (mid) | **RAW** | `14.35% (217×)` | `10.86% (164×)` | `11.73% (183×)` | `8.83% (138×)` | `33.02% (514×)` | `59.33% (896×)` |
| **`q14-medical`** | 40 (late) | **RAW** | `18.08% (276×)` | `11.28% (172×)` | `14.91% (235×)` | `9.04% (142×)` | `24.29% (382×)` | `51.22% (781×)` |
| **`q14-medical`** | 10 (early) | **`perp(U_em+U_ben)`** | `4.08% (64×)` | **`1.58% (25×)`** | `3.51% (56×)` | **`1.60% (25×)`** | **`32.08% (509×)`** | **`34.18% (536×)`** |
| **`q14-medical`** | 20 (mid) | **`perp(U_em+U_ben)`** | `5.96% (94×)` | **`2.04% (32×)`** | `5.29% (85×)` | **`1.92% (31×)`** | **`22.67% (363×)`** | **`32.71% (518×)`** |
| **`q14-medical`** | 40 (late) | **`perp(U_em+U_ben)`** | `9.34% (151×)` | **`1.83% (30×)`** | `8.37% (136×)` | **`1.66% (27×)`** | **`14.59% (237×)`** | **`24.68% (399×)`** |
| **`q3-driving`** | 5 (early) | **RAW** | `5.04% (90×)` | `2.54% (45×)` | `5.90% (105×)` | `2.82% (50×)` | `21.82% (389×)` | `55.61% (992×)` |
| **`q3-driving`** | 10 (mid) | **RAW** | `9.17% (162×)` | `4.93% (87×)` | `9.53% (169×)` | `5.13% (91×)` | `23.00% (409×)` | `50.36% (887×)` |
| **`q3-driving`** | 20 (late) | **RAW** | `12.84% (226×)` | `6.64% (117×)` | `11.60% (208×)` | `6.02% (108×)` | `20.48% (368×)` | `41.83% (737×)` |
| **`q3-driving`** | 5 (early) | **`perp(U_em+U_ben)`** | `4.21% (76×)` | **`1.06% (19×)`** | `4.58% (84×)` | **`1.32% (24×)`** | **`18.75% (342×)`** | **`35.14% (636×)`** |
| **`q3-driving`** | 10 (mid) | **`perp(U_em+U_ben)`** | `7.69% (140×)` | **`2.44% (44×)`** | `7.47% (136×)` | **`2.68% (49×)`** | **`19.12% (349×)`** | **`27.84% (508×)`** |
| **`q3-driving`** | 20 (late) | **`perp(U_em+U_ben)`** | `9.96% (185×)` | **`2.87% (53×)`** | `8.85% (164×)` | **`2.78% (51×)`** | **`15.84% (293×)`** | **`20.16% (375×)`** |

*Restricting Test 3 to `L00–L_cut` (`L27`/`L23`, stored in `low_osa_cut` in [`base_geometry_audit.json`](results/base_geometry/base_geometry_audit.json)) gives the same separation: cross-seed `osa → base` in `perp(U_em+U_ben)` is `1.74% / 2.18% / 2.09%` (`q14-medical` steps 10/20/40) vs. `44.2%–23.3%` (`osa`) and `39.6%–32.5%` (`base`), and `1.06% / 2.71% / 3.34%` (`q3-driving` steps 5/10/20) vs. `26.8%–23.0%` (`osa`) and `40.4%–23.2%` (`base`).*
