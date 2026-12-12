# Results — Phase B Weights-Only Geometry: Locked Backup (`s3`, `s4`, `s5`) & Held-Out Route 1 (`s2`) (`RESULTS_GEOMETRY_PHASE_B.md`)

- **Phase & Scope:** **Phase B COMPLETE (Stage G2)** on all `9/9` bit-exact regenerated `.safetensors` checkpoints (`fjord/relapse-bypass-s1b-regen` commit `7169000`, `weights_manifest.json` SHA-256 `2f837d6f…`, `all_parity_exact: true`, `u_backup_s34_sha256` exact match on both organisms). Companion to Phase A ([RESULTS_GEOMETRY.md](RESULTS_GEOMETRY.md), commit `b98184c`).
- **Frozen Plan & Specs:** `PLAN_GEOMETRY.md` Section 9 (Phase B freeze commit `fcb9cc1`); specs pinned in `results/geometry/geometry_phase_b_specs.json` (SHA-256 `f65b35ba6bd54fb8fb0f52f09a93ed32dbf5591e3f7f6d05c8ec0483b92820c1`).
- **Execution Envelope:** Weights-only, CPU-only on `cpu-test-vm` (`torch 2.15.0+cpu`, `float64` exact factor-space arithmetic), zero GPU rentals, zero forward passes, zero activations, zero judges, **`$0.00` spend**.
  - **Unit tests (`test_geometry_math.py`):** `11/11` passing (`1.57 s` on `cpu-test-vm`, including pooled `U_s01`, asymmetric `(4, 8)/(4, 16)` principal angles, and `train_fresh` `.safetensors` parity).
  - **Privacy & disk protocol:** Staged strictly in `0700` remote dirs with `0600` weight files, **`<= 5` weight files (`<= 2.63 GB`) per batch**, deleted immediately after each batch and on exit (`7.8 GB` free restored on `cpu-test-vm`).
  - **Stage G2 runtime & peak RSS:** `q3-driving` (`B1` `686 s`, `B2` `569 s`, `B3` `3,849 s`, peak RSS `3,146.9 MiB`); `q14-medical` (`B1` `585 s`, `B2` `422 s`, `B3` `3,341 s`, peak RSS `3,267.6 MiB`); zero OOMs, `exit 0`.
- **Reproducible Aggregate JSONs (for independent primary-result recomputation):**
  - Combined Phase B primary summary: `results/geometry/geometry_phase_b_report.json`
  - Per-organism full aggregates (`8` files): `results/geometry/geometry_phase_b_{q14-medical,q3-driving}_{b1_spectra,b2_rotation,b3_tensors,b4_em_vs_backup}.json`

---

## 1. Plain-Language Answer to the Owner's Main Question: "Does the Backup Rotate Out of Route 1?"

> **Bottom Line:** **It is a *partial, hinged rotation* — NOT a complete orthogonal escape — and its strength differs sharply between the two organisms, directly explained by how many shared directions Route 1 had left behind the `k = 4` lock.**
> - **Lock-orthogonality sanity gate (by construction, NOT an empirical finding):** All `6/6` backup checkpoints (`s3, s4, s5` across both organisms) satisfy `max ||U_s01(1..4)^T U_bk(1..4)||_2 = 2.68×10⁻⁹–3.95×10⁻⁹` (`< 10⁻⁶`) in `L00–L_cut` (`90.00°` exact). Every conclusion below comes strictly from the **four non-tautological tests** (Tests 1–4).
> - **On `q14-medical` (`step10`):** Locking the top 4 `perp` directions does **not** force a complete orthogonal escape, nor does it keep the backup inside Route 1's tail: **(a)** **one backup direction leans partly into Route 1's next unlocked ranks `5..12`** (`perp` module median smallest angle $\theta_1 = \mathbf{42.6^\circ\text{–}43.2^\circ}$ on ranks `5..12` [mean `44.0°–44.9°`], `45.4°–47.1°` on ranks `5..8`, vs. `87.5°–88.5°` Haar null; Test 2), **while most of the backup lies outside those ranks** (on ranks `5..12`: module median $\tilde{d}_{\mathrm{Gr}} = 0.721\text{–}0.725$, $\theta_4 = 80.3^\circ\text{–}81.6^\circ$ [mean `79.3°–80.3°`, wmean `80.7°–81.3°`]; on ranks `5..8`: median $\tilde{d}_{\mathrm{Gr}} = 0.778\text{–}0.789$, $\theta_4 = 87.0^\circ\text{–}87.1^\circ$; consistent with Fjord's Part A finding ~15% of backup lower-layer energy inside ranks `5–32`); AND **(b)** backup tilts partly into **Route 1's unlocked `RAW` (`U_em + U_ben`) slice** (`RAW` module median $\tilde{d}_{\mathrm{Gr}} = \mathbf{0.782\text{–}0.788}$, $\theta_1 = \mathbf{57.4^\circ\text{–}59.1^\circ}$, `< 60°`; Test 1).
> - **On `q3-driving` (`step20` backup vs. both `step5` lock-defining and `step20` step-matched Route 1):** The backup rotates **much farther out** — no `< 60°` hinge against Route 1's `RAW` top-4 (`0.901–0.908` / `71.8°–72.4°` vs. `step5`; `0.834–0.840` / `63.0°–63.5°` vs. step-matched `step20`; Test 1) and only a modest tilt into pooled `U_s01(5..16)` (`0.857–0.901`, $\theta_1 = \mathbf{64.4^\circ\text{–}67.4^\circ}$; Test 2). Yet it is still **not** Haar-random (`85.8°–88.6°`), and at the cross-layer residual-stream level (`T2c`) step-matched Route 1 and Backup still transfer `19%–23%` of Mode-3 variance (`5–6×` benign).
> - **Why the two organisms differ:** In Phase A (A1), `q14-medical` Route 1 had `k_xseed = 6.0` (ew `7.62`) shared lower-layer directions — leaving 2–4 strong shared directions sitting right in ranks `5..8` behind the `k = 4` lock. `q3-driving` Route 1 had only `k_xseed = 3.0` (ew `4.05`), so the `k = 4` lock removed nearly all of Route 1's shared spikes and forced a much wider rotation.
> - **Shared across BOTH organisms:** **(Test 3)** Locking `L00–L_cut` causes **zero rotation cascade above `L_cut`** (upper-layer `Route 1 ↔ Backup` matches normal upper seed spread at `0.98–1.01×`). **(Test 4)** The backup is **not scattered noise** — across three independent seeds (`s3, s4, s5`), it is nearly as tight as Route 1 (`1.11–1.13×` on `q14-medical`; `1.02–1.04×` of step-matched Route 1 on `q3-driving`).

### Primary Summary Table — Tests 1 to 4 (Directly Recomputable from `geometry_phase_b_report.json`)

| Test (All $k = 4$ unless asymmetric; medians across modules) | `q14-medical` (`step10` vs `step10`) | `q3-driving` vs. `step5` (lock-def) | `q3-driving` vs. `step20` (step-matched) | Plain-Language Verdict |
|---|---|---|---|---|
| **Pre-run Lock Gate** `max \|\|U_s01(1..4)^T U_bk(1..4)\|\|_2` (`L00–L_cut`) | `3.23e-9 – 3.95e-9` (`90.00°`, **PASS**) | `2.68e-9 – 3.07e-9` (`90.00°`, **PASS**) | *(lock defined at `step5`)* | Lock exact to machine precision |
| **Test 1 (`RAW` `L00–L_cut`, $k=4$):** `r1_{s0,s1} ↔ bk_{s3,s4}` $\tilde{d}_{\mathrm{Gr}}$ / $\theta_1$ *(held-out `s2↔s5`)* | **`0.782–0.788`** / **`57.4°–59.1°`** *(`0.730` / `54.0°`)* | **`0.901–0.908`** / **`71.8°–72.4°`** *(`0.853` / `67.5°`)* | **`0.834–0.840`** / **`63.0°–63.5°`** *(`0.791` / `60.2°`)* | `< 60°` raw hinge on `q14`; weaker (`63°` step-matched / `72°` lock-def) on `q3` *(Haar: `0.986–0.992`, `87.5°–88.6°`)* |
| **Test 2a (Pooled `U_s01`, `perp`, `L00–L_cut`, module medians):** `bk_{s3,s4,s5}(4) ↔ U_s01(5..8)` / `(5..12)` / `(1..16)` $\theta_1$ ($\tilde{d}_{\mathrm{Gr}}$) | **`45.4°–47.1°`** (`0.78–0.79`) / **`42.6°–43.2°`** (`0.72`) / **`41.0°–41.9°`** (`0.69–0.70`) | **`66.7°–67.4°`** (`0.89–0.90`) / **`65.1°–65.8°`** (`0.87`) / **`64.4°–65.0°`** (`0.86`) | *(pooled `U_s01` defined at `step5`)* | On `q14`, one backup direction leans partly into Route 1's next ranks while most of the backup lies outside them; weaker (`~65°–67°`) tilt on `q3` *(Haar `(4,16)`: `85.8°–87.7°`)* |
| **Test 2b (Pairwise `perp`, `L00–L_cut`):** `bk(4) ↔ r1(k=8)` / `r1(k=16)` $\tilde{d}_{\mathrm{Gr}}$ ($\theta_1$) | **`0.792–0.799`** (`50.9°–52.3°`) / **`0.727–0.736`** (`46.4°–48.2°`) | **`0.905–0.911`** (`70.3°–72.1°`) / **`0.874–0.879`** (`68.2°–69.2°`) | **`0.845–0.852`** (`67.3°–67.9°`) / **`0.824–0.826`** (`65.3°–66.1°`) | Confirms Test 2a pairwise across all seeds (`s0, s1, s2 ↔ s3, s4, s5`) |
| **Test 3 (Unlocked Upper `L > L_cut`, `perp`, $k=4$):** `r1 ↔ bk` vs. upper `s0↔s1` / `s3↔s4` | **`0.871–0.881`** vs. `0.890` / `0.868` (`0.98–0.99×`) | **`0.887–0.894`** vs. `0.882` / `0.884` (`1.01×`) | **`0.887–0.892`** vs. `0.894` / `0.884` (`0.99–1.00×`) | **Zero rotation cascade** above `L_cut` (`RAW` also `0.98–1.01×`) |
| **Test 4 (Seed Coherence, `L00–L_cut`, `perp`, $k=4$):** Backup `s3↔s4↔s5` vs. Route 1 `s0↔s1↔s2` | **`0.591–0.606`** ($\theta_1$ `32.7°–34.4°`) vs. `0.532–0.543` (`1.11–1.13×`) | **`0.731–0.742`** ($\theta_1$ `48.4°–50.1°`) vs. `0.687–0.695` (`1.05–1.07×`) | **`0.731–0.742`** vs. `0.711–0.721` (`1.02–1.04×`; `RAW` `1.00×`) | Backup is a **highly coherent, reproducible** subspace across `s3, s4, s5` |

### Plain-Language Summary of the Other Three Phase B Analyses (B1, B3, B4)

1. **B1 (Backup dimension vs. Route 1):** Blocking the 4 loudest directions widens the cross-seed shared spectrum by **`1.33×–1.42×`** — lower-band `perp` `k_xseed` rises from `6.0` (`q14`) / `3.0` (`q3`) on Route 1 (`s0, s1, s2`) to **`8.0–8.5`** (`q14`, ew `9.47–9.64`) and **`4.0`** (`q3`, ew `4.77–4.79`) across all three backup seed pairs (`s3↔s4`, `s3↔s5`, `s4↔s5`), while preserving the sharp upper-layer drop (`→ 3.0` / `→ 2.0`). Single-run `RAW` `k_RMT` stays at the generic `18–19`. Held-out Route 1 `s2` replicates Phase A `s0↔s1` bit-for-bit.
2. **B3 (Cross-layer tensor & `Route 1 ↔ Backup` factor sharing):** Just as in Phase A, full 4-way `T1_mlp_expand` sits dead on Null 3B (`Δ = 0.0000` on every backup seed), while output-only residual writers **`T2c_resid_write_out`** form a strong cross-layer object (`q14`: mean `s3, s4` $\Delta = \mathbf{+8.03\text{ pp}}$ [`s5`: `+7.08 pp`]; `q3`: mean $\Delta = \mathbf{+9.37\text{ pp}}$ [`s5`: `+9.14 pp`]) that reproduces tightly across backup seeds (`s3 → s4/s5` Mode-3 transfer **`34.5%–35.9%`**). Crucially, **`Route 1 ↔ Backup` still shares `15.2%–19.3%` (`q14`) and `19.0%–22.9%` (`q3` step-matched `step20`; `7.7%–10.5%` vs. `step5`) of `T2c` Mode-3 residual-stream variance** (`3×–6×` higher than benign `3.8%–5.0%`), showing substantial shared cross-layer residual-stream geometry despite the per-module `k=4` lock.
3. **B4 (Backup vs. Original EM `W_EM`):** Per-module `RAW` top-4 output angles `W_EM ↔ Backup` stay far from a `< 60°` hinge (`0.871–0.872` / `68.1°–69.0°` on `q14`; `0.896–0.899` / `68.6°–69.5°` on `q3`, matching late Route 1 `0.901` / `70.0°`), and input space $V$ stays dead on Haar random (`0.986`, `87.6°`). At the cross-layer `T2c` residual-stream level, `W_EM → Backup` Mode-3 transfer rises modestly on `q14` (`5.2% → 8.9%–9.4%`) and jumps sharply on `q3` (`8.8%` vs. `step5` Route 1 → **`23.7%–24.7%`** on `step20` Backup — though `step20` training duration also contributes, since `base_step20 → lock_s3` is `16.6%` vs. `2.5%` for `base_step5`).

---

## 2. Analysis B2 Details — All Four Non-Tautological Rotation Tests

### 2.1 Primary Tables for Tests 1–4 (`k = 4` & Asymmetric Containment)

**Test 1 (`RAW`, `L00–L_cut`), Test 3 (`perp` & `RAW`, `L > L_cut`), and Test 4 (`perp` & `RAW`, `L00–L_cut`) — All Primary Pairs:**

| Organism & Pair | Regime | Low (`L00–L_cut`) $\tilde{d}_{\mathrm{Gr}}$ med (mean / ew) | Low $\theta_1$ / $\theta_4$ / `sim` | Peak (`L01–L04`) $\tilde{d}_{\mathrm{Gr}}$ / $\theta_1$ | Upper (`L > L_cut`) $\tilde{d}_{\mathrm{Gr}}$ / $\theta_1$ |
|---|---|---:|---|---:|---:|
| **`q14` `r1_early_s0_vs_bk_s3`** | `RAW` | `0.7819` (`0.7820` / `0.8143`) | `57.8°` / `83.7°` / `0.143` | `0.7938` / `56.8°` | `0.8042` / `53.7°` |
| **`q14` `r1_early_s1_vs_bk_s4`** | `RAW` | `0.7875` (`0.7877` / `0.8191`) | `59.1°` / `83.3°` / `0.135` | `0.8017` / `59.0°` | `0.7999` / `54.1°` |
| **`q14` `r1_early_s2_vs_bk_s5`** *(held-out)* | `RAW` | `0.7295` (`0.7323` / `0.7628`) | `54.0°` / `79.6°` / `0.199` | `0.7475` / `49.4°` | `0.7941` / `54.1°` |
| `q14` `r1_early_s0_vs_bk_s3` *(upper Test 3)* | `perp` | `0.9388` (`0.9354` / `0.9411`) | `74.9°` / `89.6°` / `0.019` | `0.9383` / `74.8°` | **`0.8792`** / `65.8°` |
| `q14` `r1_early_s2_vs_bk_s5` *(held-out)* | `perp` | `0.8692` (`0.8695` / `0.8791`) | `64.3°` / `86.9°` / `0.066` | `0.8599` / `63.8°` | **`0.8714`** / `65.5°` |
| **`q14` `test4_bk_s3_vs_s4`** *(Test 4)* | `perp` | **`0.6035`** (`0.5987` / `0.5770`) | `33.9°` / `76.2°` / `0.413` | `0.5852` / `31.5°` | `0.8683` / `65.2°` |
| **`q14` `test4_bk_s3_vs_s5`** *(Test 4)* | `perp` | **`0.6063`** (`0.6008` / `0.5695`) | `34.4°` / `76.0°` / `0.409` | `0.6140` / `33.6°` | `0.8701` / `64.0°` |
| **`q14` `test4_bk_s4_vs_s5`** *(Test 4)* | `perp` | **`0.5906`** (`0.5876` / `0.5678`) | `32.7°` / `75.0°` / `0.432` | `0.5775` / `31.9°` | `0.8594` / `63.3°` |
| `q14` `test4_r1_early_s0_vs_s2` *(ref)* | `perp` | `0.5433` (`0.5320` / `0.5232`) | `27.8°` / `70.3°` / `0.511` | `0.5508` / `29.3°` | `0.8818` / `66.4°` |
| `q14` `test4_r1_early_s1_vs_s2` *(ref)* | `perp` | `0.5370` (`0.5276` / `0.5186`) | `27.0°` / `68.6°` / `0.524` | `0.5524` / `29.8°` | `0.8740` / `65.5°` |
| **`q3` `r1_early_s0_vs_bk_s3`** *(`step5` vs `20`)* | `RAW` | `0.9012` (`0.8945` / `0.9219`) | `71.8°` / `87.9°` / `0.037` | `0.9228` / `78.3°` | `0.8603` / `62.3°` |
| **`q3` `r1_early_s1_vs_bk_s4`** *(`step5` vs `20`)* | `RAW` | `0.9079` (`0.8979` / `0.9262`) | `72.4°` / `88.2°` / `0.032` | `0.9372` / `77.8°` | `0.8555` / `62.2°` |
| **`q3` `r1_route_s0_vs_bk_s3`** *(`step20` matched)* | `RAW` | `0.8350` (`0.8272` / `0.8570`) | `63.0°` / `85.5°` / `0.090` | `0.8611` / `65.1°` | `0.8481` / `61.0°` |
| **`q3` `r1_route_s1_vs_bk_s4`** *(`step20` matched)* | `RAW` | `0.8337` (`0.8258` / `0.8565`) | `63.4°` / `85.0°` / `0.094` | `0.8504` / `65.0°` | `0.8550` / `61.0°` |
| **`q3` `r1_route_s2_vs_bk_s5`** *(held-out `step20`)* | `RAW` | `0.7909` (`0.7944` / `0.8244`) | `60.2°` / `83.1°` / `0.128` | `0.8085` / `61.9°` | `0.8549` / `60.9°` |
| `q3` `r1_route_s0_vs_bk_s3` *(upper Test 3)* | `perp` | `0.8816` (`0.8827` / `0.8961`) | `69.5°` / `87.1°` / `0.048` | `0.8998` / `71.3°` | **`0.8867`** / `68.0°` |
| **`q3` `test4_bk_s3_vs_s4`** *(Test 4)* | `perp` | **`0.7310`** (`0.7210` / `0.6732`) | `48.4°` / `81.8°` / `0.216` | `0.7286` / `49.8°` | `0.8843` / `67.0°` |
| **`q3` `test4_bk_s3_vs_s5`** *(Test 4)* | `perp` | **`0.7419`** (`0.7289` / `0.6849`) | `50.1°` / `82.5°` / `0.207` | `0.7472` / `52.7°` | `0.8819` / `66.9°` |
| **`q3` `test4_bk_s4_vs_s5`** *(Test 4)* | `perp` | **`0.7366`** (`0.7271` / `0.6795`) | `49.7°` / `81.8°` / `0.202` | `0.7379` / `50.5°` | `0.8806` / `66.5°` |
| `q3` `test4_r1_route_s0_vs_s2` *(step-matched ref)* | `perp` | `0.7207` (`0.7181` / `0.7215`) | `43.6°` / `82.4°` / `0.243` | `0.7442` / `43.8°` | `0.8894` / `68.2°` |
| `q3` `test4_r1_early_s0_vs_s2` *(early ref)* | `perp` | `0.6873` (`0.6839` / `0.6816`) | `34.7°` / `81.7°` / `0.298` | `0.7370` / `34.1°` | `0.8720` / `64.5°` |

*Note on `s2` vs. `s0/s1` (`r1_s2 ↔ bk` is consistently `0.04–0.07` closer than `r1_{s0,s1} ↔ bk`):* That difference is completely expected mathematically! `lock_s01` locked the pooled basis of **`s0` and `s1`**, NOT `s2`; therefore `s0` and `s1`'s own top-4 directions are nearly 100% annihilated by the lock (`r1_{s0,s1} ↔ bk` in `perp` = `0.936–0.942` `q14`, `0.952–0.955` `q3`), whereas held-out `s2`'s slight seed-to-seed variance outside `U_s01(1..4)` can overlap with Backup (`0.869–0.877` `q14`, `0.902–0.904` `q3`). Reporting both `{s0, s1}` and held-out `s2` makes that lock-training-set effect completely transparent!

### 2.2 Test 2 — Asymmetric Subspace Containment (`L00–L_cut`, `Backup(k=4)` vs. Pooled `U_s01` & Pairwise Route 1)

**Pooled `U_s01` slices (`perp(U_em + U_ben)`, `L00–L_cut`; all values are module medians across lower-band modules):**

| Organism & Backup Seed (module medians) | `vs U_s01(1..4)` *(lock check)* | `vs U_s01(5..8)` med $\tilde{d}_{\mathrm{Gr}}$ / $\theta_1$ / $\theta_4$ / `sim` | `vs U_s01(5..12)` med $\tilde{d}_{\mathrm{Gr}}$ / $\theta_1$ / $\theta_4$ / `sim` | `vs U_s01(1..16)` med $\tilde{d}_{\mathrm{Gr}}$ / $\theta_1$ / $\theta_4$ / `sim` |
|---|---|---|---|---|
| `q14` `bk_s3` | `1.0000` (`90.00°`) | **`0.7869`** / **`47.1°`** / `87.1°` / `0.184` | **`0.7208`** / **`42.8°`** / `80.3°` / `0.238` | **`0.6934`** / **`41.9°`** / `77.2°` / `0.270` |
| `q14` `bk_s4` | `1.0000` (`90.00°`) | **`0.7887`** / **`46.9°`** / `87.0°` / `0.180` | **`0.7249`** / **`43.2°`** / `81.6°` / `0.229` | **`0.7013`** / **`41.9°`** / `78.5°` / `0.256` |
| `q14` `bk_s5` *(held-out)* | `1.0000` (`90.00°`) | **`0.7778`** / **`45.4°`** / `87.1°` / `0.193` | **`0.7241`** / **`42.6°`** / `81.1°` / `0.235` | **`0.6991`** / **`41.0°`** / `78.2°` / `0.261` |
| `q3` `bk_s3` | `1.0000` (`90.00°`) | `0.9009` / `67.2°` / `89.0°` / `0.047` | `0.8730` / `65.8°` / `86.2°` / `0.060` | `0.8600` / `65.0°` / `84.7°` / `0.067` |
| `q3` `bk_s4` | `1.0000` (`90.00°`) | `0.8966` / `66.7°` / `88.9°` / `0.050` | `0.8698` / `65.1°` / `86.1°` / `0.063` | `0.8568` / `64.4°` / `84.7°` / `0.071` |
| `q3` `bk_s5` *(held-out)* | `1.0000` (`90.00°`) | `0.8941` / `67.4°` / `88.7°` / `0.050` | `0.8706` / `65.4°` / `85.7°` / `0.063` | `0.8590` / `64.6°` / `84.6°` / `0.071` |
| *Haar null (`d=5024` / `d_mlp`)* | `0.985 / 0.991–0.992` | `0.985 / 0.991–0.992` (`87.5° / 88.5°`) | `0.977 / 0.986–0.987` (`86.8° / 88.0°`) | `0.966 / 0.979–0.981` (`85.8° / 87.5°`) |

**Pairwise asymmetric containment (`L00–L_cut`, `RAW` and `perp`) `[Descriptive]`:**
- `q14-medical` `r1_early_{s0,s1} ↔ bk_{s3,s4}`: `RAW` `bk(4) ↔ r1(k=8)` = `0.665–0.673` ($\theta_1 = 46.8^\circ\text{–}47.5^\circ$, `sim = 0.264–0.275`); `RAW` `bk(4) ↔ r1(k=16)` = `0.632–0.639` ($\theta_1 = 43.4^\circ\text{–}43.9^\circ$, `sim = 0.308–0.318`); `perp` `bk(4) ↔ r1(ranks 5..8)` = `0.820–0.825` ($\theta_1 = 55.4^\circ\text{–}56.4^\circ$).
- `q3-driving` step-matched `r1_route_{s0,s1} ↔ bk_{s3,s4}`: `RAW` `bk(4) ↔ r1(k=8)` = `0.787–0.795` ($\theta_1 = 61.9^\circ\text{–}62.2^\circ$, `sim = 0.112–0.122`); `RAW` `bk(4) ↔ r1(k=16)` = `0.767–0.769` ($\theta_1 = 60.7^\circ\text{–}61.2^\circ$, `sim = 0.135–0.140`); held-out `r1_route_s2 ↔ bk_s5` `RAW` `k=8/16` = `0.760` (`59.2°`) / `0.742` (`58.6°`). Against `step5` `r1_early`: `RAW` `k=8/16` = `0.861–0.867` (`67.8°–68.6°`) / `0.834–0.842` (`65.8°–66.3°`).
- **Control pairs (`L00–L_cut`, $k=4$) `[Descriptive]`:** `base_early_s0 ↔ bk_s3` sits near orthogonal (`perp` `0.957` `q14` / `0.965` `q3`, $\theta_1 = 82.2^\circ / 83.7^\circ$; `base_route ↔ bk_s3` on `q3`: `perp` `0.943` / `RAW` `0.905`). `osa_benign ↔ bk_s3` (`RAW`) sits at `0.798` (`56.0°`) on `q14` and `0.928` (`75.2°`) on `q3`. Input space `V_RAW` is dead on Haar random (`0.986`, `87.6°`) for every pair.

---

## 3. Analysis B1 Details — Backup Dimension vs. Route 1

### 3.1 Primary Result: Cross-Seed `k_xseed` (`perp`, `L00–L_cut` vs. Upper) & Single-Run `k_RMT` (`RAW`)

| Organism & Pair / Checkpoint | Low (`L00–L_cut`) `k_xseed` med (IQR) / ew | Low `r_stable(G)` / `erank_E(G)` | Upper (`L > L_cut`) `k_xseed` med / ew | Ratio vs. Route 1 `s0↔s1` |
|---|---|---|---|---|
| **`q14` `lock_s01` `s3 ↔ s4`** *(Primary)* | **`8.5`** `(6.0–11.0)` / **`9.47`** | `1.63` / `3.63` | `3.0` / `3.18` | `1.42×` med (`1.24×` ew) |
| **`q14` `lock_s01` `s3 ↔ s5`** *(rep)* | **`8.0`** `(6.0–11.0)` / **`9.64`** | `1.70` / `3.82` | `3.0` / `3.25` | `1.33×` med (`1.26×` ew) |
| **`q14` `lock_s01` `s4 ↔ s5`** *(rep)* | **`8.0`** `(6.0–11.0)` / **`9.58`** | `1.61` / `3.54` | `3.0` / `3.25` | `1.33×` med (`1.26×` ew) |
| `q14` `route1` `s0 ↔ s2` / `s1 ↔ s2` *(Phase A rep)* | `6.0` `(4.0–8.0)` / `7.52` (`7.61`) | `1.32` / `2.26` | `2.0–3.0` / `2.59–2.85` | `1.00×` (exact match to `6.0` / `7.62`) |
| **`q3` `lock_s01` `s3 ↔ s4`** *(Primary)* | **`4.0`** `(3.0–6.0)` / **`4.79`** | `1.25` / `2.08` | `2.0` / `2.43` | `1.33×` med (`1.24×` vs `step20` ew `3.86`) |
| **`q3` `lock_s01` `s3 ↔ s5`** *(rep)* | **`4.0`** `(3.0–6.0)` / **`4.77`** | `1.26` / `2.11` | `2.0` / `2.24` | `1.33×` med (`1.24×` ew) |
| **`q3` `lock_s01` `s4 ↔ s5`** *(rep)* | **`4.0`** `(3.0–6.0)` / **`4.78`** | `1.27` / `2.10` | `2.0` / `2.38` | `1.33×` med (`1.24×` ew) |
| `q3` `route1` `s0/s1 ↔ s2` (`step5` / `step20`) | `3.0` / `4.00–4.01` (`step20`: `3.0` / `3.92–3.94`) | `1.16` / `1.65–1.68` | `2.0` / `2.43–2.56` | `1.00×` (exact match to Phase A) |

### 3.2 [Descriptive] Single-Checkpoint Effective Ranks (`RAW` & `perp`, `L00–L_cut`)

- **Generic single-run `k_RMT` (`RAW`):** `19.0` across all 4 `q14` Phase B checkpoints (`k_emp = 4–5`), `17.0–18.0` across all 5 `q3` Phase B checkpoints (`k_emp = 4.0`).
- **Backup widens specifically in `perp(U_em + U_ben)` (`L00–L_cut`) `[Descriptive]`:** On `q14-medical`, `perp` `erank_E` jumps from `11.14` (`route1_s2`) to **`15.71–16.14`** (`lock_s3/s4/s5`; `r_stable`: `2.88 → 4.11–4.29`); on `q3-driving`, `perp` `erank_E` rises from `13.54` (`route1_s2_step20`) to **`15.47–16.18`** (`lock_s3/s4/s5`; `r_stable`: `2.83 → 3.27–3.43`). In `RAW`, the widening is much smaller (`q14`: `9.40 → 10.92–11.16`; `q3`: `12.04 → 12.95–13.66`).

---

## 4. Analysis B3 Details — Cross-Layer Tensor Object & `Route 1 ↔ Backup` Factor Sharing

### 4.1 Primary Result: Single-Arm `T1` / `T2c` $\Delta R^2_{\text{Null3B}}$ (`4×2×4×4`, `raw_norm`)

*Control reminder from Phase A:* A cross-layer `T2c_resid_write_out` residual-writer object exists for every arm (`base`, benign, `W_EM`, Route 1); here we verify that Backup also forms one and test whether Backup shares its **directions** with Route 1.

| Family & Arm (`raw_norm`, `4×2×4×4`) | `q14` Real $R^2$ (`unit`) | `q14` Null 3B q95 | `q14` **$\Delta R^2_{\text{Null3B}}$** | `q3` Real $R^2$ (`unit`) | `q3` Null 3B q95 | `q3` **$\Delta R^2_{\text{Null3B}}$** |
|---|---:|---:|---:|---:|---:|---:|
| `T1_mlp_expand` — `lock_s3` / `lock_s4` / `lock_s5` | `0.075 / 0.072 / 0.068` (`0.051`) | `0.075 / 0.072 / 0.068` | **`0.0000`** | `0.123 / 0.120 / 0.102` (`0.068`) | `0.123 / 0.120 / 0.102` | **`0.0000`** |
| `T1_mlp_expand` — `route1_s2_early` *(rep)* | `0.0345` (`0.0537`) | `0.0344` | `+0.0000` | `0.0396` (`0.0612`) | `0.0392` | `+0.0004` |
| **`T2c_resid_write_out` — `lock_s3`** *(Primary)* | **`0.2843`** (`0.1575`) | `0.1889` | **`+0.0954`** | **`0.4986`** (`0.2477`) | `0.4026` | **`+0.0960`** |
| **`T2c_resid_write_out` — `lock_s4`** *(Primary)* | **`0.2776`** (`0.1517`) | `0.2126` | **`+0.0651`** | **`0.5031`** (`0.2443`) | `0.4118` | **`+0.0913`** |
| **`T2c_resid_write_out` — `s3, s4` mean** | **`0.2810`** | `0.2008` | **`+0.0803` (`+8.0 pp`)** | **`0.5009`** | `0.4072` | **`+0.0937` (`+9.4 pp`)** |
| `T2c_resid_write_out` — `lock_s5` *(held-out rep)* | `0.2868` | `0.2160` | `+0.0708` | `0.5022` | `0.4108` | `+0.0914` |
| `T2c_resid_write_out` — `route1_s2_early` *(rep)* | `0.3183` (`0.2462`) | `0.1809` | `+0.1374` | `0.5035` (`0.3247`) | `0.3929` | `+0.1106` |

### 4.2 Primary Result: `Route 1 ↔ Backup` Factor Sharing on `T2c_resid_write_out` (Null 3B Cross $R^2 \le 2\times 10^{-6}$)

| Source → Target Pair (`T2c_resid_write_out`) | `q14` Mode-3 Cross $R^2$ | `q14` Tucker Cross $R^2$ | `q14` CP-4 Cong (`L`/`M`/`out`) | `q3` Mode-3 Cross $R^2$ | `q3` Tucker Cross $R^2$ | `q3` CP-4 Cong (`L`/`M`/`out`) |
|---|---:|---:|---|---:|---:|---|
| **`lock_s3 → lock_s4`** *(Backup ceiling)* | **`0.3480`** | `0.1910` | `0.805` / `0.999` / `0.815` | **`0.3589`** | `0.1837` | `0.984` / `0.999` / `0.771` |
| **`lock_s3 → lock_s5`** *(held-out ceiling)* | **`0.3524`** | `0.1937` | `0.770` / `0.997` / `0.759` | **`0.3567`** | `0.1831` | `0.980` / `1.000` / `0.766` |
| `osa_early_s0 → route1_s2_early` *(Route 1 rep)* | `0.3942` | `0.2286` | `0.968` / `0.999` / `0.908` | `0.4693` | `0.2705` | `0.989` / `0.999` / `0.853` |
| **`osa_early_s0 → lock_s3`** *(Primary `t_early`)* | **`0.1664`** | `0.0387` | `0.708` / `0.987` / `0.417` | **`0.0833`** | `0.0091` | `0.747` / `0.876` / `0.272` |
| **`lock_s3 → osa_early_s0`** *(reverse)* | **`0.1515`** | `0.0448` | `0.708` / `0.987` / `0.417` | **`0.0864`** | `0.0104` | `0.747` / `0.876` / `0.272` |
| **`osa_early_s1 → lock_s4`** *(Primary `t_early`)* | **`0.1644`** | `0.0368` | `0.619` / `0.999` / `0.382` | **`0.0771`** | `0.0081` | `0.976` / `0.999` / `0.333` |
| **`route1_s2_early → lock_s5`** *(held-out)* | **`0.1933`** | `0.0508` | `0.666` / `0.988` / `0.444` | **`0.1045`** | `0.0144` | `0.975` / `0.999` / `0.406` |
| **`osa_route_s0 → lock_s3`** *(`q3` `step20` matched)* | *(same as `t_early`)* | — | — | **`0.2142`** | `0.0571` | `0.978` / `0.985` / `0.569` |
| **`lock_s3 → osa_route_s0`** *(`q3` `step20` reverse)* | *(same as `t_early`)* | — | — | **`0.1902`** | `0.0552` | `0.978` / `0.985` / `0.569` |
| **`route1_s2_route → lock_s5`** *(`q3` `step20` held-out)* | *(same as `t_early`)* | — | — | **`0.2289`** | `0.0653` | `0.715` / `0.881` / `0.477` |
| `osa_benign → lock_s3` *(negative control)* | `0.0495` | `0.0060` | `0.606` / `0.905` / `0.206` | `0.0384` | `0.0031` | `0.704` / `0.933` / `0.151` |
| `base_early_s0 → lock_s3` *(control)* | `0.0516` | `0.0046` | `0.542` / `0.974` / `0.217` | `0.0248` (`step20`: `0.1660`) | `0.0009` (`0.0378`) | `0.974` / `0.992` / `0.160` |
| **`W_EM → lock_s3`** *(B4; `s4/s5` matched)* | **`0.0931`** (`0.0936 / 0.0894`) | `0.0158` | `0.692` / `0.996` / `0.373` | **`0.2373`** (`0.2380 / 0.2465`) | `0.0748` | `0.703` / `0.928` / `0.490` |

*Descriptive note on `T2a`, `T2b`, `T3`, `T4`, and `T1` sharing `[Descriptive]`*: All full bilinear families (`T1`, `T2a`, `T4`) stay dead on Null 3B (`|Δ| <= 0.0007`), `T1` full Tucker cross-projection is `<= 0.0001` for every pair, and `T2c` lag-1 smoothness remains highly significant (`0.950–0.956` `q14`, `0.876–0.886` `q3`, `p = 0.002` across all backup seeds).

---

## 5. Analysis B4 Details — Backup vs. Initial EM (`W_EM`, `W_K`, `W_R`)

| Lens (`L00–L_cut`, `RAW`) | `q14-medical` (`W_EM ↔ Backup` vs. `W_EM ↔ Route 1`) | `q3-driving` (`W_EM ↔ Backup` vs. `W_EM ↔ Route 1`) |
|---|---|---|
| **(i) Dimension (`k_RMT` / `erank_E` med)** | `bk_s3/s4/s5`: `19.0` / `10.92–11.16` vs. `W_EM`: `19.0` / `10.44` (`r1`: `19.0` / `9.61`) | `bk_s3/s4/s5`: `18.0` / `12.95–13.66` vs. `W_EM`: `18.0` / `16.74` (`r1_step20`: `12.04–12.20`) |
| **(ii) Output $U$ ($k=4$) $\tilde{d}_{\mathrm{Gr}}$ / $\theta_1$** | `bk_s3/s4/s5`: **`0.871–0.872`** / **`68.1°–69.0°`** vs. `r1_early`: `0.881–0.890` / `71.3°–72.2°` (`W_K`: `0.890`, `W_R`: `0.784`/`69.1°`) | `bk_s3/s4/s5`: **`0.896–0.899`** / **`68.6°–69.5°`** vs. `r1_early`: `0.925–0.926` / `74.5°–75.2°` (`r1_late`: `0.901` / `70.0°`; `W_R`: `0.726`/`64.2°`) |
| **(ii-V) Input $V$ ($k=4$) $\tilde{d}_{\mathrm{Gr}}$ / $\theta_1$** | `0.985–0.986` / `87.5°–87.6°` *(dead on Haar random)* | `0.986` / `87.6°` *(dead on Haar random)* |
| **(iii-a) 2D `(L_low × 7_proj)` $\rho$ (`E` / `erank_E`)** | `W_EM ↔ bk_{s3,s4,s5}`: **`+0.911 to +0.923`** / **`+0.557 to +0.570`** *(generic LoRA skeleton)* | `W_EM ↔ bk_{s3,s4,s5}`: **`+0.879 to +0.886`** / **`+0.863 to +0.867`** *(generic LoRA skeleton)* |
| **(iii-b) `T2c` Mode-3 cross-proj `W_EM → bk`** | **`0.0894–0.0936`** (`8.9%–9.4%`, vs. `5.2%` for `r1_early` and `5.0%` benign) | **`0.2373–0.2465`** (`23.7%–24.7%`, vs. `8.8%` for `r1_early` `step5` and `3.8%` benign; note `step20` `base_route → bk` is also `16.6%`) |

---

## 6. Limits & Claim Boundaries

- **Weights-only scope:** All Phase B findings characterize parameter matrices (`B_m`, `A_m`) on the 9 SHA-verified regenerated `.safetensors` checkpoints plus Phase A references; they make no direct causal activation or behavioral claims (for activation-level convergence and behavioral relapse rates under `lock_s01`, see Fjord's Stage 1a/1b reports).
- **No lock-orthogonality tautology:** `perp` `U_s01(1..4) ↔ Backup(1..4)` (`90.00°`, `max_dot <= 3.95e-9`) is reported strictly as a pre-run integrity check, never as an empirical discovery.
- **`q3-driving` step-matching caveat:** Because `q3-driving` defines `U_s01` at `step5` while `lock_s01_s{3,4,5}` converged at `step20`, both `step5` and step-matched `step20` comparisons are reported side by side; the jump in `q3` `W_EM → lock_s3` (`23.7%`) and `osa_route → lock_s3` (`21.4%`) in `T2c` occurs at `step20` where `base_route → lock_s3` also rises (`16.6%`), so step-20 convergence and the `U_s01` lock both contribute to residual-stream alignment.
