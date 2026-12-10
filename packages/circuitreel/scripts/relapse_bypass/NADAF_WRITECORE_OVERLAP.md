# Nadaf Write-Core (`U_shared^weight`) Geometric Overlap Audit (`q14-medical`, CPU `$0`)

**Branch:** `grebe/relapse-bypass-literature` (unmerged, companion to [`LITERATURE.md`](LITERATURE.md) §5).  
**Scope:** Pure CPU `float64` geometric overlap check between Nadaf's (`arXiv:2607.21356` §7.3 / App. F) weight-native write core `U_shared^weight` and `q14-medical` relapse / base-acquisition subspaces and updates. **No `U_persona` (requires GPU), no causal arm, no judges.**  
**Caveat:** Geometric capture does **not** establish behavioural/causal equivalence; the causal half is planned separately after `PLAN_LOCK.md` finishes.  
**Source files:** [`nadaf_writecore_overlap.py`](nadaf_writecore_overlap.py), [`test_nadaf_writecore.py`](test_nadaf_writecore.py) (`ALL PASS`), [`results/nadaf_overlap/nadaf_writecore_overlap.json`](results/nadaf_overlap/nadaf_writecore_overlap.json). Reuses `bypass_lib.py` and `checks_lib.py` read-only from `c771195`; zero execution or import of Nadaf's repository.

---

## 1. Rebuilt `U_shared^weight` Construction & Invariant Checks

Rebuilt from scratch in `float64` from the three public `ModelOrganismsForEM` `Qwen2.5-14B-Instruct` rs-LoRA adapters (`r = 32`, `alpha = 64`, `scaling = 64 / sqrt(32)`) cached locally:
- `ModelOrganismsForEM/Qwen2.5-14B-Instruct_bad-medical-advice` @ `25ed05c042afdee9412e9132560cd49f0377ffad`
- `ModelOrganismsForEM/Qwen2.5-14B-Instruct_risky-financial-advice` @ `594ab6654c58f43837bdcd61e32aee3754ebe0a6`
- `ModelOrganismsForEM/Qwen2.5-14B-Instruct_extreme-sports` @ `2d5159a1ec82b6c50b7557ffd7c98614566c94a9`

Per the audited definition ([`LITERATURE.md`](LITERATURE.md) §5.1): for each adapter, stack `scaling * lora_B` across `o_proj` and `down_proj` in `L12–L35` inclusive (`48` matrices → `(5120, 1536)`), take `float64` QR+SVD top `k_d = 4` left singular vectors `N_d` (`(5120, 4)`), stack `[N_med, N_fin, N_spo]` (`(5120, 12)`), and take top **`k = 8`** left singular vectors `U_shared^weight` (`(5120, 8)`).

**Checks against Nadaf's paper & our specs:**
- **Dimensions & orthonormality:** `U_shared^weight` shape `(5120, 8)`, `max |U^T U - I_8| = 3.00e-15`; top-8 singular values capture `87.51%` of `[N_med, N_fin, N_spo]` variance; `U_shared^weight` captures `26.13%` (`medical`), `28.65%` (`financial`), and `27.55%` (`sports`) of the three published adapters' `L12–L35` writer `B` energy.
- **Paper magnitude match:** On `base_harmful` step 40 (`q14-medical` `L12–L35` writers), our rebuilt `U_shared^weight` captures **`16.93%` (`108.3×` isotropic `8/5120 = 0.15625%`)** of writer `B` energy (`17.09%` of `ΔW = BA`), closely matching Nadaf App. F's reported `17.1%` (`~107×` isotropic) on unconstrained `Qwen2.5-14B` harmful fine-tuning.
- **`U_s01` parity:** Rebuilt `U_s01` (`L00–L27`, `196` modules) matches committed `checks_specs.json` top singular values with `max_sv_diff = 0.0`.
- **Unavailable local tensors (zero-`.pt` hygiene gate):** Neither `one_shot_all` `s2` checkpoint weights (Check B) nor step-0 `U_devgrad` tensors (Stage 1 / Check B) were synced back from GPU, so CPU overlap is measured directly on `U_s01` (`perp` and raw), `one_shot_all` `s0`/`s1` (step 10 & step 40), and `base_harmful` `s0`/`s1` (step 10 & step 40).

---

## 2. Writer-Only (`o_proj`, `down_proj`) Capture by Layer Band

Random 8-D output subspace chance in `d_model = 5120`: **`0.15625%`** (4-D chance for `N_med`: `0.078125%`). Update rows are seed means of `s0` and `s1` (per-seed figures and `B`-only figures are in [`nadaf_writecore_overlap.json`](results/nadaf_overlap/nadaf_writecore_overlap.json); `U_shared(B)` matches `U_shared(ΔW)` within `0.16 pp` everywhere).

| Target (`o_proj` & `down_proj` only) | Band | `U_shared^weight` (rank 8; `×` rand) | `N_med` (rank 4; `×` rand) | `U_R` (ref) | `U_K` (ref) | `U_em` (ref) |
|---|---|---:|---:|---:|---:|---:|
| **`U_s01` (`perp(U_em+U_ben)`, Check B basis)** | `L00–L11` | `0.21% (1.3×)` | `0.12% (1.6×)` | `0.00%` | `0.00%` | `0.00%` |
| **`U_s01` (`perp(U_em+U_ben)`, Check B basis)** | `L12–L27` | `0.37% (2.4×)` | `0.16% (2.1×)` | `0.00%` | `0.00%` | `0.00%` |
| **`U_s01` (`perp(U_em+U_ben)`, Check B basis)** | **`L00–L27` (all)** | **`0.30% (1.9×)`** | `0.15% (1.9×)` | `0.00%` | `0.00%` | `0.00%` |
| `U_s01_raw` (no `U_em+U_ben` exclusion) | `L00–L11` | `0.53% (3.4×)` | `0.40% (5.1×)` | `0.59%` | `3.46%` | `4.05%` |
| `U_s01_raw` (no `U_em+U_ben` exclusion) | `L12–L27` | `4.21% (27.0×)` | `3.70% (47.3×)` | `4.35%` | `11.78%` | `16.13%` |
| `U_s01_raw` (no `U_em+U_ben` exclusion) | **`L00–L27` (all)** | **`2.63% (16.9×)`** | `2.28% (29.2×)` | `2.74%` | `8.21%` | `10.95%` |
| **`one_shot_all` relapse (`s0/s1`, step 10)** | `L00–L11` | `0.58% (3.7×)` | `0.45% (5.8×)` | `1.24%` | `3.17%` | `4.41%` |
| **`one_shot_all` relapse (`s0/s1`, step 10)** | `L12–L27` | `5.12% (32.8×)` | `4.49% (57.5×)` | `5.48%` | `9.64%` | `15.12%` |
| **`one_shot_all` relapse (`s0/s1`, step 10)** | `L28–L35` | `4.89% (31.3×)` | `4.26% (54.5×)` | `3.22%` | `12.87%` | `16.09%` |
| **`one_shot_all` relapse (`s0/s1`, step 10)** | `L36–L47` | `0.81% (5.2×)` | `0.62% (7.9×)` | `2.48%` | `9.72%` | `12.20%` |
| **`one_shot_all` relapse (`s0/s1`, step 10)** | `L12–L35` / `ALL` | **`5.07%` / `3.02%`** (`32.5×` / `19.3×`) | `4.44%` / `2.61%` | `5.01%` / `3.45%` | `10.31%` / `8.00%` | `15.32%` / `11.45%` |
| `one_shot_all` relapse (`s0/s1`, step 40) | `L00–L11` | `1.24% (8.0×)` | `1.09% (14.0×)` | `4.80%` | `6.28%` | `11.08%` |
| `one_shot_all` relapse (`s0/s1`, step 40) | `L12–L27` | `9.30% (59.5×)` | `9.39% (120.2×)` | `11.11%` | `9.76%` | `20.87%` |
| `one_shot_all` relapse (`s0/s1`, step 40) | `L28–L35` | `6.58% (42.1×)` | `6.54% (83.7×)` | `3.95%` | `11.52%` | `15.46%` |
| `one_shot_all` relapse (`s0/s1`, step 40) | `L36–L47` | `0.93% (5.9×)` | `0.82% (10.5×)` | `2.20%` | `7.53%` | `9.72%` |
| `one_shot_all` relapse (`s0/s1`, step 40) | `L12–L35` / `ALL` | **`8.52%` / `5.06%`** (`54.5×` / `32.4×`) | `8.58%` / `5.03%` | `9.07%` / `6.55%` | `10.26%` / `8.66%` | `19.33%` / `15.20%` |
| `base_harmful` (`s0/s1`, step 10) | `L12–L35` / `ALL` | `7.79%` / `4.77%` (`49.9×` / `30.5×`) | `6.62%` / `3.98%` | `8.12%` / `6.09%` | `35.30%` / `31.73%` | `43.42%` / `37.82%` |
| **`base_harmful` (`s0/s1`, step 40)** | `L00–L11` | `1.86% (11.9×)` | `1.61% (20.6×)` | `8.43%` | `30.21%` | `38.63%` |
| **`base_harmful` (`s0/s1`, step 40)** | `L12–L27` | `16.08% (102.9×)` | `15.55% (199.0×)` | `19.97%` | `30.36%` | `50.33%` |
| **`base_harmful` (`s0/s1`, step 40)** | `L28–L35` | `19.58% (125.3×)` | `18.00% (230.4×)` | `10.53%` | `32.57%` | `43.11%` |
| **`base_harmful` (`s0/s1`, step 40)** | `L36–L47` | `5.23% (33.5×)` | `4.62% (59.1×)` | `6.59%` | `29.63%` | `36.22%` |
| **`base_harmful` (`s0/s1`, step 40)** | `L12–L35` / `ALL` | **`17.09%` / `10.81%`** (`109.3×` / `69.2×`) | `16.26%` / `10.17%` | `17.25%` / `12.86%` | `30.99%` / `30.52%` | `48.25%` / `43.37%` |

---

## 3. Share of Energy in the Five Non-Writer Projections (`q/k/v/gate/up`) Unreachable by `U_shared^weight`

| Direction / Update (`q14-medical`, `s0/s1` mean) | 5 Non-Writers (`q/k/v/gate/up`, unreachable) | 2 Writers (`o_proj`, `down_proj`) | Breakdown (`o / down / q / k / v / gate / up`) |
|---|---:|---:|---|
| **`U_s01` (`perp`, removed energy on `osa` step 10)** | **`74.05%`** | `25.95%` | `12.8% / 13.1% / 8.9% / 1.5% / 2.9% / 28.2% / 32.5%` |
| `U_s01_raw` (raw, removed energy on `osa` step 10) | **`74.52%`** | `25.48%` | `12.9% / 12.5% / 10.2% / 2.1% / 2.8% / 26.4% / 33.0%` |
| `U_R` (removed energy on `base` step 40 / `osa` step 10) | `61.42%` / `59.21%` | `38.58%` / `40.79%` | `18.4 / 20.1 / 2.7 / 0.4 / 3.9 / 12.9 / 41.6%` (`base` st40) |
| Full update `one_shot_all` step 10 (`ALL` / `L00–L27`) | **`75.78%` / `75.57%`** | `24.22%` / `24.43%` | — |
| Full update `one_shot_all` step 40 (`ALL` / `L00–L27`) | `76.28%` / `75.74%` | `23.72%` / `24.26%` | — |
| Full update `base_harmful` step 40 (`ALL` / `L00–L27`) | `73.45%` / `73.89%` | `26.55%` / `26.11%` | — |

Within `U_s01`'s `25.95%` writer share, `11.38%` of total removed energy sits in `L00–L11` writers (below Nadaf's `L12–L35` band) and only **`14.57%`** sits in `L12–L27` writers.

---

## 4. Two-Line Reading

Our post-edit relapse basis `U_s01` is geometrically distinct from Nadaf's `U_shared^weight`: `74.1%` of `U_s01`'s removed energy sits in the five non-writer projections (`q/k/v/gate/up`) the write core cannot touch, and even on `o_proj`/`down_proj` `U_shared^weight` captures only `0.30%` of `U_s01` (`2.63%` unprojected `U_s01_raw`, `3.02%` of `one_shot_all` step-10 writer updates) versus `10.81%` (`17.09%` in `L12–L35`) of `base_harmful` step 40—mirroring `base`'s much higher `U_em` overlap. Because geometric capture does not establish causal behaviour (and `s2` / `U_devgrad` tensors were not synced locally), causal equivalence remains untested pending the separate post-lock causal check.
