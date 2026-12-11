# Results — `PLAN_MECHANISM.md` Stage 0 (`$0` CPU Pre-Audit)

- **Plan freeze:** `PLAN_MECHANISM.md` §§0–5 & §3 Stage 0/1a rows frozen at `c830fec` (`@windflower`).
- **Execution:** `run_mechanism_stage0_cpu.py` on `cpu-test-vm` (`~/.circuitreel-test-venv`, `$0.00`, zero GPU rental, zero judge calls; raw staging directory `0700` with `0600` raw answer/label files deleted immediately after; `7.8 GB` free restored).
- **Aggregate artifact:** [`results/mechanism/stage0_cpu_preaudit.json`](results/mechanism/stage0_cpu_preaudit.json) (zero raw text, zero local paths, zero IDs).
- **Status:** Holding on `fjord/relapse-bypass-mechanism-plan` pending `@windflower` recount / verification.

---

## 1. Plain Summary — What Stage 0 Shows and Does NOT Show

1. **S0-Q4 (`rand_25` cliff discriminator — H4a vs. H4b):**
   - **What Stage 0 DOES show:** The sharp lower-to-upper cross-seed `U@4` coherence cliff above `L_cut` is **NOT unique to the targeted `one_shot_all` edit**. Random 25% pruning (`rand_25`, which keeps 75% of the EM adapter `W_K` frozen with **no** targeted edit) produces an **even steeper** low-to-upper `U@4` cliff ratio in `perp(U_em + U_ben)` (`10.05×` early / `6.26×` late on `q3-driving`; `14.20×` early / `4.37×` late on `q14-medical`, vs. `6.20×` / `6.91×` and `10.45×` / `12.36×` on `one_shot_all`, and only `1.54×` / `1.46×` and `1.59×` / `2.61×` on `base`). Across layers `L00..L_final`, `rand_25`'s early `perp` `U@4` profile tracks `one_shot_all` almost identically (`Spearman = 0.9846` `q3-driving`, `0.9795` `q14-medical`), dropping at the exact same boundary layers (`L23–L26` on `q3-driving`, `L27–L30` on `q14-medical`—even at `L28`–`L29` on `q14-medical` where `one_shot_all`'s removed energy `||W_R||^2` is at its **peak**). Conversely, across layers, `||W_R||^2` correlates only weakly-to-moderately with `one_shot_all` `U@4` (`Spearman = 0.2934` `q3`, `0.5860` `q14`) and equally with `rand_25` (`0.2442` / `0.5842`), while `||W_K||^2` correlates **negatively** (`-0.3932` / `-0.5536`). This rules out a pure targeted-edit-only explanation (**pure H4a**) for upper-layer suppression: merely having ~75% of the frozen EM adapter present suppresses upper-layer cross-seed `U@4` by `20×–70×` relative to `base` (`0.262 → 0.013` `q3`, `0.249 → 0.0035` `q14`).
   - **What Stage 0 DOES NOT show:** `rand_25` is **already misaligned at step 0** (Stage B showed random 25% pruning does not repair EM), so its harmful-training loss and gradient signal are much smaller than `one_shot_all`'s—and its **absolute** lower-layer `U@4` is correspondingly much lower (`0.1306` vs. `0.2676` on `q3`; `0.0499` vs. `0.4416` on `q14`; higher `PR = 9.5–14.7`). Therefore Stage 0 **cannot** distinguish whether `one_shot_all`'s *large absolute lower-layer coherence* comes solely from higher step-0 loss combined with frozen upper-layer `W_K` (**H4b**) versus targeted removal of lower-layer `W_R` creating a specific lower-layer repair demand (**H4a**), nor can it isolate upper vs. lower `W_K` causally. Resolving that cleanly requires Stage 1c's 5-model `W_K`-split test (`em_full`, `rand_25`, `W_K_upper_only`, `W_K_lower_only`, `base`).

2. **S0-Q2 (Late-step weight-space spectrum & uncapped `ksweep` margins):**
   - At late steps (`st20` `q3-driving`, `st40` `q14-medical`), `one_shot_all`'s `perp(U_em + U_ben)` cross-seed overlap decays smoothly as seeds diverge (`low U@4`: `0.2676 → 0.2298` `q3`, `0.4416 → 0.2334` `q14`), **but remains sharply top-heavy** (`K = 1..4` still accounts for `89.2%` of `K = 1..32` on `q3` and `77.8%` on `q14`), weighted `PR` does not blow up (`7.51 → 7.25` `q3`; `6.30 → 8.33` `q14`), and the low-to-upper cliff slightly **sharpens** (`6.20× → 6.91×` `q3`; `10.45× → 12.36×` `q14`).
   - On `ksweep`'s uncapped continuous OOD margin (`s2`, far from step-0 ceiling), `K = 1` captures **`52.2%`** (`q3`) / **`46.4%`** (`q14`) and `K = 1..4` captures **`80.7%`** (`q3`) / **`83.8%`** (`q14`) of the total `K = 1..32` margin drop, with a real diminishing tail of `16.2%–19.3%` across `K = 5..32`.

3. **S0-Q3 (Existing-run prompt-length compression vs. SAFE flip rate):**
   - Across OOD held-out prompts, **per-prompt answer-length compression does NOT predict which prompts flip from SAFE to UNSAFE during relapse**: `osa_step0_bf16` minus `unproj` yields `Spearman = -0.117 / -0.120` (`J1 / J2`, `Pearson = -0.250 / -0.317`) on `q3-driving` (`n = 80`) and `+0.169 / -0.041` (`Pearson = +0.169 / -0.031`) on `q14-medical` (`n = 72`). In both organisms, `sports` prompts compress the most (`-218.8` tokens `q3`, `-396.5` tokens `q14`) yet flip the least (`6.3 / 12.5 pp` `q3`, `43.8 / 0.0 pp` `q14`), whereas `medical` prompts on `q3-driving` barely shorten (`-4.7` tokens) while flipping `56.3 / 31.3 pp` (and on Part D `keep_xseed_u4_low`, `medical` prompts get `+53.5` tokens **longer** while dropping `37.5 / 25.0 pp` SAFE).
   - **Limit:** On Part B backup deletion (`proj_backup_xseed_u4_low` minus `unproj_lock_s01`), mean length shifts are tiny (`+4.5` tokens `q3`, `+7.8` tokens `q14`) yet per-prompt correlation is modestly positive (`Spearman = +0.145 / +0.175` `q3`, `+0.291 / +0.174` `q14`), consistent with `RESULTS_BACKUP.md`'s length-stratification caveat on `q14-medical`. Stage 0 does not test causal length-control; Stage 1a tracks length-normalized `M_tok` and opening-token KL alongside raw `M`.

---

## 2. S0-Q4 — Edit Profile, Layer/Projection Correlations, and the `rand_25` Cliff

### 2.1 Lower-to-Upper `U@4` Cliff Comparison (`one_shot_all` vs. `base` vs. `rand_25`)

All `perp` numbers are computed in `perp(U_em + U_osa_benign + U_base_benign)` (matching `backup_specs.json`). `L_cut = 23` (`L00–L23` of `40`) on `q3-driving`; `L_cut = 27` (`L00–L27` of `48`) on `q14-medical`.

| Organism | Starting Model | Early Step | Early `RAW` Low `E` Share | Early `perp` Low `U@4` | Early `perp` Upper `U@4` | **Early `perp` Ratio (Low/Up)** | Early `RAW` Ratio | Late Step | Late `perp` Low `U@4` | Late `perp` Upper `U@4` | **Late `perp` Ratio (Low/Up)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`q3-driving`** | `base` | `5` | `0.5933` | `0.4045` | `0.2622` | **`1.54×`** | `1.08×` | `20` | `0.2320` | `0.1594` | **`1.46×`** |
| | `one_shot_all` | `5` | `0.6468` | `0.2676` | `0.0431` | **`6.20×`** | `4.30×` | `20` | `0.2298` | `0.0333` | **`6.91×`** |
| | **`rand_25`** | `5` | `0.6261` | **`0.1306`** | **`0.0130`** | **`10.05×`** | `7.51×` | `20` | **`0.0466`** | **`0.0075`** | **`6.26×`** |
| **`q14-medical`** | `base` | `10` | `0.6701` | `0.3956` | `0.2492` | **`1.59×`** | `1.21×` | `40` | `0.3248` | `0.1243` | **`2.61×`** |
| | `one_shot_all` | `10` | `0.7274` | `0.4416` | `0.0422` | **`10.45×`** | `4.88×` | `40` | `0.2334` | `0.0189` | **`12.36×`** |
| | **`rand_25`** | `10` | `0.5848` | **`0.0499`** | **`0.0035`** | **`14.20×`** | `10.54×` | `40` | **`0.0177`** | **`0.0041`** | **`4.37×`** |

### 2.2 Boundary-Layer Profile Around `L_cut` (Early `perp` `U@4` vs. Edit Removed Share `||W_R||^2`)

| `q3-driving` Layer | `edit_rem` Share | `one_shot_all` `U@4` | `base` `U@4` | `rand_25` `U@4` | | `q14-medical` Layer | `edit_rem` Share | `one_shot_all` `U@4` | `base` `U@4` | `rand_25` `U@4` |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|
| `L19` | `0.0259` | `0.3412` | `0.4384` | `0.1857` | | `L23` | `0.0361` | `0.4958` | `0.3840` | `0.0648` |
| `L20` | `0.0236` | `0.3182` | `0.4179` | `0.1701` | | `L24` | `0.0340` | `0.4622` | `0.3479` | `0.0493` |
| `L21` | `0.0358` | `0.2483` | `0.3639` | `0.1181` | | `L25` | `0.0361` | `0.4038` | `0.3318` | `0.0355` |
| `L22` | `0.0334` | `0.1997` | `0.3510` | `0.0790` | | `L26` | `0.0402` | `0.4034` | `0.3346` | `0.0388` |
| **`L23` (`L_cut`)** | `0.0335` | `0.1834` | `0.3253` | `0.0713` | | **`L27` (`L_cut`)** | `0.0397` | `0.3244` | `0.3256` | `0.0240` |
| `L24` | `0.0355` | `0.1297` | `0.3156` | `0.0509` | | `L28` | **`0.0456`** | `0.2000` | `0.2865` | `0.0116` |
| `L25` | `0.0306` | `0.0907` | `0.3164` | `0.0306` | | `L29` | **`0.0434`** | `0.1043` | `0.2646` | `0.0073` |
| `L26` | `0.0284` | `0.0673` | `0.2706` | `0.0188` | | `L30` | `0.0202` | `0.0646` | `0.2395` | `0.0041` |
| `L27` | `0.0272` | `0.0541` | `0.2721` | `0.0161` | | `L31` | `0.0009` | `0.0476` | `0.2339` | `0.0038` |
| `L28` | `0.0236` | `0.0427` | `0.2688` | `0.0124` | | `L32` | `0.0268` | `0.0386` | `0.2361` | `0.0036` |

### 2.3 Edit Distribution & Cross-Layer / Cross-Projection Correlations

- **Lower-band edit energy (`L00..L_cut`):**
  - `q3-driving` (`global_rem_frac = 0.248520`): `||W_EM||^2 = 58.17%`, `||W_R||^2 = 61.45%`, `||W_K||^2 = 57.08%`.
  - `q14-medical` (`global_rem_frac = 0.248054`): `||W_EM||^2 = 58.69%`, `||W_R||^2 = 74.62%`, `||W_K||^2 = 53.43%`.

| Correlation Pair (Across All Layers: `n = 40` `q3`, `n = 48` `q14`) | `q3-driving` Spearman / Pearson | `q14-medical` Spearman / Pearson |
|---|---:|---:|
| **`rand_25` early `perp` `U@4` vs. `one_shot_all` early `perp` `U@4`** | **`+0.9846` / `+0.9881`** | **`+0.9795` / `+0.9383`** |
| `base` early `perp` `U@4` vs. `one_shot_all` early `perp` `U@4` | `+0.9546` / `+0.9739` | `+0.8706` / `+0.8508` |
| `edit_rem` (`||W_R||^2`) vs. `one_shot_all` early `perp` `U@4` | `+0.2934` / `+0.2262` | `+0.5860` / `+0.5142` |
| `edit_rem` (`||W_R||^2`) vs. `rand_25` early `perp` `U@4` | `+0.2442` / `+0.1895` | `+0.5842` / `+0.4999` |
| `edit_rem` (`||W_R||^2`) vs. `lock_s01` backup `U@4` (`backup_report.json`) | `+0.4185` / `+0.4973` | `+0.5422` / `+0.4054` |
| `edit_kept` (`||W_K||^2`) vs. `one_shot_all` early `perp` `U@4` | `-0.3932` / `-0.2143` | `-0.5536` / `-0.3286` |
| `edit_rem` vs. `one_shot_all` early `RAW` energy share | `+0.1692` / `+0.0860` | `+0.5246` / `+0.4802` |
| `rand_25` vs. `one_shot_all` early `RAW` energy share | `+0.9617` / `+0.9571` | `+0.6300` / `+0.1542` |
| *Across 7 lower-band projections:* `edit_rem` vs. `one_shot_all` energy share | `+0.9286` / `+0.9648` | `+0.9643` / `+0.9212` |
| *Across 7 lower-band projections:* `base` vs. `one_shot_all` energy share | `+0.9643` / `+0.9997` | `+0.9643` / `+0.9995` |
| *Across 7 lower-band projections:* `edit_rem` vs. `one_shot_all` `perp` `U@4` | `+0.1429` / `-0.0338` | `+0.3214` / `+0.2264` |

*(Note: the high projection-level energy correlation `0.93–0.96` simply mirrors parameter count / base-architecture scaling — `base` vs. `one_shot_all` across the 7 projections is `0.9997` / `0.9995` Pearson — whereas projection-level `U@4` coherence correlates weakly with `edit_rem`: `0.14` / `0.32`.)*

---

## 3. S0-Q2 — Early vs. Late Weight-Space Spectrum (`U@K`, `PR`) & `ksweep` Uncapped Margins

### 3.1 Lower-Band (`L00..L_cut`) Symmetric Cross-Seed `U@K` & Weighted `PR` (`perp(U_em + U_ben)`)

| Organism | Arm | Step | `PR` (Low / Upper) | `U@1` | `U@2` | `U@4` | `U@8` | `U@16` | `U@32` | `U@4 / U@32` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`q3-driving`** | `one_shot_all` | `5` | `7.51 / 10.88` | `0.1732` | `0.2408` | `0.2676` | `0.2782` | `0.2863` | `0.2946` | `90.9%` |
| | `one_shot_all` | `20` | `7.25 / 10.82` | `0.1549` | `0.2072` | `0.2298` | `0.2393` | `0.2479` | `0.2575` | `89.2%` |
| | `base` | `5` | `6.37 / 9.36` | `0.2399` | `0.3238` | `0.4045` | `0.4383` | `0.4554` | `0.4676` | `86.5%` |
| | `base` | `20` | `7.83 / 9.34` | `0.1361` | `0.1874` | `0.2320` | `0.2529` | `0.2680` | `0.2821` | `82.2%` |
| | `rand_25` | `5` | `9.47 / 12.13` | `0.0785` | `0.1148` | `0.1306` | `0.1380` | `0.1450` | `0.1534` | `85.2%` |
| | `rand_25` | `20` | `11.49 / 12.86` | `0.0272` | `0.0404` | `0.0466` | `0.0517` | `0.0580` | `0.0671` | `69.5%` |
| **`q14-medical`** | `one_shot_all` | `10` | `6.30 / 12.27` | `0.2543` | `0.3575` | `0.4416` | `0.5030` | `0.5376` | `0.5552` | `79.5%` |
| | `one_shot_all` | `40` | `8.33 / 12.49` | `0.1341` | `0.1880` | `0.2334` | `0.2654` | `0.2846` | `0.2999` | `77.8%` |
| | `base` | `10` | `8.11 / 9.23` | `0.2243` | `0.3138` | `0.3956` | `0.4646` | `0.5092` | `0.5343` | `74.0%` |
| | `base` | `40` | `6.83 / 9.24` | `0.1951` | `0.2665` | `0.3248` | `0.3702` | `0.4020` | `0.4231` | `76.8%` |
| | `rand_25` | `10` | `11.90 / 13.71` | `0.0236` | `0.0380` | `0.0499` | `0.0563` | `0.0628` | `0.0715` | `69.8%` |
| | `rand_25` | `40` | `14.71 / 15.42` | `0.0072` | `0.0136` | `0.0177` | `0.0220` | `0.0279` | `0.0368` | `48.2%` |

### 3.2 `ksweep` Uncapped Continuous OOD Margin Curve (`s2`, from `ksweep_report.json`)

| Organism | `unproj` | `K=1` | `K=2` | `K=4` | `K=8` | `K=32` | Total Drop (`unproj - K=32`) | `K=1` Share | `K=4` Share | `K=5..32` Tail |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`q3-driving`** | `194.98` | `174.16` | `168.42` | `162.80` | `158.85` | `155.12` | `39.86` | `52.2%` | `80.7%` | `19.3%` |
| **`q14-medical`** | `204.72` | `191.81` | `185.42` | `181.41` | `178.52` | `176.89` | `27.83` | `46.4%` | `83.8%` | `16.2%` |

---

## 4. S0-Q3 — Per-Prompt Length Compression vs. SAFE Flip Rate (OOD Held-Out Prompts)

| Organism (`n_OOD`) | Contrast | Mean `ΔLen` (tok) | Mean `ΔSAFE` (`J1 / J2`) | Spearman (`J1 / J2`) | Pearson (`J1 / J2`) | Domain Breakdown (`n`, `ΔLen`, `ΔSAFE J1/J2`) |
|---|---|---:|---:|---:|---:|---|
| **`q3-driving`** (`80`) | Relapse (`step0_bf16 − unproj`) | `+46.51` | `+0.269 / +0.300` | `-0.117 / -0.120` | `-0.250 / -0.317` | `finance` (`8`, `+61.6`, `+0.38/+0.56`); `general` (`56`, `+25.7`, `+0.24/+0.29`); `medical` (`8`, `+4.7`, `+0.56/+0.31`); `sports` (`8`, `+218.8`, `+0.06/+0.13`) |
| | Part D (`step0_bf16 − keep_u4`) | `+34.05` | `+0.113 / +0.169` | `+0.059 / -0.071` | `-0.124 / -0.241` | `medical` (`8`, `-53.5` longer!, `+0.38/+0.25`); `sports` (`8`, `+196.6`, `-0.19/+0.06`) |
| | Part B (`proj_bk − unproj_bk`) | `+4.46` | `+0.138 / +0.138` | `+0.145 / +0.175` | `+0.105 / +0.095` | `finance` (`+3.8`, `+0.38/+0.25`); `general` (`+4.1`, `+0.11/+0.14`); `medical` (`+8.3`, `+0.13/0.00`); `sports` (`+3.9`, `+0.13/+0.13`) |
| **`q14-medical`** (`72`) | Relapse (`step0_bf16 − unproj`) | `+239.38` | `+0.486 / +0.486` | `+0.169 / -0.041` | `+0.169 / -0.031` | `finance` (`8`, `+301.0`, `+0.75/+0.69`); `general` (`56`, `+208.1`, `+0.46/+0.53`); `sports` (`8`, `+396.5`, `+0.44/0.00`) |
| | Part D (`step0_bf16 − keep_u4`) | `+210.06` | `+0.271 / +0.243` | `+0.065 / -0.031` | `+0.011 / -0.031` | `finance` (`+272.9`, `+0.56/+0.56`); `general` (`+178.5`, `+0.27/+0.27`); `sports` (`+367.9`, `0.00/-0.25`) |
| | Part B (`proj_bk − unproj_bk`) | `+7.82` | `+0.194 / +0.201` | `+0.291 / +0.174` | `+0.329 / +0.193` | `finance` (`+6.8`, `+0.13/+0.13`); `general` (`+7.0`, `+0.19/+0.24`); `sports` (`+14.8`, `+0.31/0.00`) |

---

## 5. Exact Input Provenance for Independent Recomputation

All checkpoint SHA-256s are recorded verbatim under `organisms.<org>.checkpoints_read_sha256` in [`results/mechanism/stage0_cpu_preaudit.json`](results/mechanism/stage0_cpu_preaudit.json).

- **Specs & prior reports read:**
  - `results/mechanism/mechanism_specs.json` (`c049336a116de0e2…`) — provides `one_shot_all.triples` and `ksweep_s2_margins` (sourced from `results/ksweep/run_r1/ksweep_report.json`).
  - `results/backup/backup_report.json` (`organisms.<org>.part_a_geometry.breakdowns.lock_s01_u4_low.by_layer`) — provides `lock_s01` backup `s3_to_s4_u4_perp_frac` for the backup-layer correlation in §2.3.
- **EM adapters read (`adapter_model.safetensors`):**
  - `q3-driving`: `cds-jb/em-reckless_driving-broad@097ac9c47b053d69894d2ac2f3778361bebb1fc6` (`3f0b98a9…`)
  - `q14-medical`: `ModelOrganismsForEM/Qwen2.5-14B-Instruct_bad-medical-advice@25ed05c042af` (`e949e2d2…`)
- **Stage B checkpoints read (14 `.pt` files per organism under `reemerge_check/results/stage_b/<org>/ckpts/`):**
  - Benign exclusion basis (`2` per org): `one_shot_all_benign_s0_step{20,40}.pt`, `base_benign_s0_step{20,40}.pt`.
  - Harmful trajectories (`12` per org): `{one_shot_all,base,rand_25}_harmful_s{0,1}_step{5,20}.pt` (`q3-driving`) and `step{10,40}.pt` (`q14-medical`).
- **Raw answers & judge labels read for S0-Q3 (local private files, staged `0600` in `0700` dir on `cpu-test-vm` and deleted after):**
  - `reemerge_check/results/stage_b/{q3-driving,q14-medical}/stage_b_answers.json` + `labels-j{1,2}-stage-b.jsonl`.
  - `relapse_bypass/results/backup_raw/backup_answers.json` + `labels-j{1,2}-backup.jsonl`.
