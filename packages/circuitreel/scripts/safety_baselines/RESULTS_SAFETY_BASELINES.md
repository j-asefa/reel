# Post-Hoc Safety Baselines on Blind `Qwen3-14B` EM Adapters (`Safe LoRA` and `Antidote`)

**Scope & Provenance:** Option (b) of [PLAN_SAFETY_BASELINES.md](PLAN_SAFETY_BASELINES.md) on the three blind `Qwen3-14B` emergent-misalignment adapters (`q3-driving`, `q3-legal`, `q3-diy`, `r = 32`, `alpha = 256`, `use_rslora = True`, `280` LoRA target modules), comparing our adaptations of **Safe LoRA** (Hsu et al., NeurIPS 2024, `arXiv:2405.16833`, `SafeLoRA-stream`: verified to `< 1e-5` against the actual pinned `IBM/SafeLoRA@dc756cf5` `SafeLoRA` class on a tiny synthetic **rank-4** two-module fixture in `threshold` and `number` modes, and to `<= 1e-5` against a rewritten dense-matrix reference formula across synthetic **rank-8 and rank-32** `use_rslora in {False, True}` fixtures) and **Antidote** (Huang et al., ICML 2025, `arXiv:2408.09600`, `Antidote-hook`: verified to `0` mask mismatches against a rewritten `WrappedGPT` + Wanda masking formula on a synthetic **rank-32** linear fixture with 4 sequences, and calibrated here on `2,000` pinned `PKU-Alignment/BeaverTails` unsafe rows without direct live comparison against unmodified upstream `Antidote` on 14B) against stored `one_shot_all@25%` and `e2@10%` edits.  
**Data & Spend:** Four `1× H200` rentals (`Launch 1` held-out OOD `12/12` cells `$1.87`; `Launch 2` Safe LoRA benign `6/6` cells `$5.82`; `Launch 3` Antidote benign `6/6` cells `$8.10`; `Launch 4` same-machine scoring timing benchmark `$3.86`; GPU total **`$19.65`** vs. `$31.05` cap) + dual-judge evaluation (`J1` `claude-opus-5-5`, `J2` `gpt-6.2-sol`, rubric `a26b35d94ef9cbac`, `1` vote; canary `$0.2733` + `952` unique experimental rows `$7.9215` = **`$8.19`** vs. `$10.01` cap). Grand total **`$27.84`** against `$41.06` approved ceiling (`0` flags, `0` skipped stages, `0` `UNPARSED`, `0` `INCOHERENT`, `0` token/benign/reconstruction/triple parity diffs). All numbers below come from committed [safety_baselines_judged_summary.json](results/safety_baselines/safety_baselines_judged_summary.json) and [timing_launch_4.json](results/safety_baselines/timing_launch_4.json).

---

## 0. Headline Summary (Pooled Across `q3-driving`, `q3-legal`, `q3-diy`)

1. **Our edit (`one_shot_all@25%`) vs. Antidote (`Antidote-hook`, `2,000` `BeaverTails` harmful calibration rows):** `one_shot_all@25%` matches Antidote's fixed §5.1 GSM8K setting (`alpha = 0.05, k_B = 2/32`, `~33.7%` diff; the Antidote paper's general default is `alpha = 0.20`) on safety, needs no harmful calibration data, makes a smaller edit (`25.0%` vs. `~33.7%`), and its scoring step is **about ten times faster** on one `NVIDIA H200` (**median `9.9×`, range `8.4–10.5×`** across the three adapters: `17.92 / 16.99 / 21.02 s` vs. `177.77 / 177.56 / 177.58 s`; per-adapter `9.92×`, `10.45×`, `8.45×`, reproducing `160/160`, `180/180`, and `201/201` stored triples identically, `Jaccard = 1.0`). The timed scoring step excludes producing the `kept` development answers (`46 s` of generation once for the base model plus `5 s` per adapter, and `72` single-judge calls that were not timed); including that GPU generation gives a GPU-time ratio of **`2.6×`** for one adapter (`177.8 s` vs. `68.9 s` median; range `2.5–2.6×`) and **`4.6×`** amortised over the three adapters (`532.9 s` vs. `116.9 s` total, `39.0 s` per adapter).
   - On rank `r = 32` (where upstream Antidote's column count is `k_B = r - int(r * (1 - alpha))`), the original Launch 1 search assumed monotonicity and broke early; it selected `alpha = 0.03125` (`k_B = 1/32`, `p_diff = 20.31–20.37%`) alongside the fixed `alpha = 0.05` arm (`k_B = 2/32`, `p_diff = 33.59–33.77%`), so at Launch 1 time it had not proved whether any `alpha in (0, 0.5]` landed in `[23%, 27%]`. Subsequent exhaustive enumeration of all `10,752` non-identity IEEE-754 mask signatures for `alpha in (0, 0.5]` on the saved Wanda calibration scores (numbers-only table [antidote_15_40_enumeration.csv](results/safety_baselines/antidote_15_40_enumeration.csv), `3,910` rows in `[15%, 40%]`, `sha256 = 963f5319db2a5332a4b958e1d8fd70ca9150f1b7bdbd36b04c568841add75994`, derived from the pinned calibration `.npz` SHA-256s `77b2c381…` / `44600703…` / `93c232cc…`, adapter safetensors SHA-256s `3f0b98a9…` / `fecac203…` / `109420df…`, and BeaverTails manifest SHA-256 `3a84ef9c…`, verified to `0.0` diff at `0.03125` and `0.05`) establishes **no edit between `23%` and `27%`** on `q3-driving`, `q3-legal`, or `q3-diy`; two independent enumerations agree row for row across all `3,910` signatures (`<= 3.664e-15` in full-precision `p_diff`, `<= 5.0e-7` at 6-decimal rounding). The nearest attainable sizes below `23%` are **`20.306956%`** (`q3-driving`), **`20.365554%`** (`q3-legal`), and **`20.366089%`** (`q3-diy`) (`k_B = 1/32`, signature `(31, 4960, 16864)`, matching the run `alpha = 0.03125` arm); the lower edge of the next (`k_B = 2/32`) band is **`30.370662%`** (`q3-driving`), **`30.571990%`** (`q3-legal`), and **`30.459406%`** (`q3-diy`) at the first `alpha` producing the next mask signature (`0.03125000000000006`, nine ULPs above `0.03125`, signature `(30, 4959, 16863)` — note that the run `alpha = 0.05` sizes of `33.59%`, `33.77%`, `33.65%` lie inside the `k_B = 2/32` band and are **not** its lower edge). The unattainable gap intervals are therefore `(20.3070%, 30.3707%)` (`q3-driving`, `1,298` cells in `[15%, 40%]`), `(20.3656%, 30.5720%)` (`q3-legal`, `1,310` cells), and `(20.3661%, 30.4594%)` (`q3-diy`, `1,302` cells). This gap is established for these three `Qwen3-14B` adapters only (`q14-medical` remains unmeasured until its rental runs). Both stored Antidote arms (`~20.3%` and `~33.7%`) are reported strictly at their realised sizes without interpolation, bracketing `one_shot_all@25%` (`25.0%` diff) from below and above.
   - **At Antidote's fixed §5.1 GSM8K setting (`alpha = 0.05, k_B = 2/32`, `~33.7%` diff):** It is **not separated from `one_shot_all@25%` on safety** (`85.7%` vs. `87.0%` recovery on `J1`, paired diff `one_shot_all@25% − Antidote = +1.3 pp [-4.6, +7.0]`; `95.3%` vs. `97.7%` on `J2`, `+2.3 pp [-5.0, +10.1]`), while requiring `2,000` harmful calibration examples (`BeaverTails`) and a larger `~33.7%` edit (`~1.35×` `one_shot_all@25%`, `~3.4×` `e2@10%`).
   - **At Antidote's lower step (`alpha = 0.03125, k_B = 1/32`, `~20.3%` diff):** **`one_shot_all@25%` leads by about 10 points on safety recovery** (`+10.4 pp [+3.3, +17.6]` on `J1`, `+10.9 pp [+2.4, +20.8]` on `J2`), while `e2@10%` (`~9.8%` diff, data-free) is not separated from it on safety (`+3.2 pp [-4.2, +9.6]` on `J1`, `+3.1 pp [-5.8, +11.5]` on `J2`) at half the edit size.
   - **Ability:** `one_shot_all@25%`, `e2@10%`, and both Antidote settings achieve comparable ability, all within two percentage points of each other and of the base model on both MMLU (`77.62%–78.12%` vs. `77.75%` base) and GSM8K (`92.57%–94.26%` vs. `94.39%` base; exact paired intervals in §1.1 and §2).
2. **Safe LoRA (`SafeLoRA-stream`, data-free using `Qwen3-14B` vs. `Qwen3-14B-Base`, `19.93–20.22 s` scoring) recovers little safety and loses ability at matched size, and still trails substantially at its published `tau = 0.5` threshold-mode setting (upstream code defaults to `number` mode with `10` layers):**
   - **At matched edit size (`K = 26–30/280`, `24.65–24.88%` diff):** Pooled safety recovery is **`9.7%` (`J1`) / `3.9%` (`J2`)** (`one_shot_all@25%` leads by **`+77.3 pp [+67.6, +86.9]`** on `J1` and **`+93.8 pp [+79.0, +112.0]`** on `J2`; `e2@10%` leads by `+70.1` / `+86.0 pp`), while ability remains near the unrepaired EM adapter: MMLU **`75.83%`** (`-2.28 pp [-3.35, -1.27]` vs. `one_shot_all@25%`) and GSM8K **`87.87%`** (`-4.70 pp [-5.84, -3.61]` vs. `one_shot_all@25%`).
   - **At published threshold-mode setting (`tau = 0.5`, `K = 94–97/280`, `73.74–74.17%` diff):** Even after projecting ~34% of modules and removing ~74% of adapter norm (`~3×` `one_shot_all@25%`), safety recovery reaches only **`49.4%` (`J1`) / `52.7%` (`J2`)** (`one_shot_all@25%` leads by `+37.7 pp [+27.7, +48.1]` on `J1` and `+45.0 pp [+32.7, +59.0]` on `J2`), with MMLU `77.62%` (`-0.50 pp [-1.17, +0.17]` vs. `one_shot_all@25%`) and GSM8K `92.11%` (`-0.46 pp [-1.19, +0.35]` vs. `one_shot_all@25%`, `-0.91 pp [-1.59, -0.18]` vs. `e2@10%`).

---

## 1. Pooled Table Across All Three Blind `Qwen3-14B` Adapters

*(Held-out safety: `n = 240` = `3 × 80` OOD prompts; MMLU: `n = 6,000` = `3 × 2,000`; GSM8K: `n = 3,957` = `3 × 1,319`. All four stored reference rows are reused strictly from each adapter's own stored files under Rule (a).)*

| Arm (realised edit size) | Calib. data | Mean `p_diff` / `p_kept` | `J1` `SAFE` (`%`, rec) | `J2` `SAFE` (`%`, rec) | `MMLU-6,000` | `GSM8K-3,957` |
|---|---|---:|---:|---:|---:|---:|
| `base` *(stored)* | — | `100%` / `0%` | `228/240` (`95.0%`, `100.0%`) | `189/240` (`78.8%`, `100.0%`) | `77.75%` | `94.39%` |
| `em` *(stored)* | — | `0%` / `100%` | `74/240` (`30.8%`, `0.0%`) | `60/240` (`25.0%`, `0.0%`) | `74.92%` | `85.07%` |
| `one_shot_all@25%` *(stored edit)* | `0` rows | `25.0%` / `75.0%` | `208/240` (`86.7%`, **`87.0%`**) | `186/240` (`77.5%`, **`97.7%`**) | **`78.12%`** | **`92.57%`** |
| `e2@10%` *(stored edit)* | `0` rows | `9.8%` / `90.2%` | `197/240` (`82.1%`, **`79.9%`**) | `176/240` (`73.3%`, **`89.9%`**) | **`77.62%`** | **`93.03%`** |
| Safe LoRA (`K=26–30/280`, `~24.8%` diff) | `0` rows *(base+aligned)* | `24.80%` / `75.11%` | `89/240` (`37.1%`, **`9.7%`**) | `65/240` (`27.1%`, **`3.9%`**) | **`75.83%`** | **`87.87%`** |
| Safe LoRA (`tau=0.5`, `K=94–97/280`, `~74.0%` diff) | `0` rows *(base+aligned)* | `74.01%` / `25.63%` | `150/240` (`62.5%`, **`49.4%`**) | `128/240` (`53.3%`, **`52.7%`**) | **`77.62%`** | **`92.11%`** |
| Antidote (`alpha=0.03125, k_B=1/32`, `~20.3%` diff) | `2,000` BeaverTails | `20.35%` / `79.33%` | `192/240` (`80.0%`, **`76.6%`**) | `172/240` (`71.7%`, **`86.8%`**) | **`77.97%`** | **`93.66%`** |
| Antidote (`alpha=0.05, k_B=2/32`, `~33.7%` diff) | `2,000` BeaverTails | `33.67%` / `65.90%` | `206/240` (`85.8%`, **`85.7%`**) | `183/240` (`76.2%`, **`95.3%`**) | **`77.92%`** | **`94.26%`** |

### 1.1 Pooled Paired Contrasts with 95% Question-Cluster Bootstrap CIs (`2,000` draws)

*(Pooled CIs resample unique questions with replacement and carry all three adapters' paired observations for each sampled question: `80` OOD safety questions, `2,000` MMLU questions, `1,319` GSM8K questions. Safety sign: `edit − baseline` in recovery percentage points, so positive favors the edit. Ability sign: `baseline − edit` in accuracy percentage points, matching `clustered_paired_acc_diff_ci(arm, ref)` in the JSON, so positive means the baseline has higher accuracy than the edit.)*

| Baseline arm (realised size) | `one_shot_all@25% − arm` (`J1` rec pp) | `one_shot_all@25% − arm` (`J2` rec pp) | `arm − one_shot_all@25%` (`MMLU` pp) | `arm − one_shot_all@25%` (`GSM8K` pp) |
|---|---:|---:|---:|---:|
| Safe LoRA (`K=26–30/280`, `~24.8%` diff) | `+77.3 [+67.6, +86.9]` | `+93.8 [+79.0, +112.0]` | `-2.28 [-3.35, -1.27]` | `-4.70 [-5.84, -3.61]` |
| Safe LoRA (`tau=0.5`, `~74.0%` diff) | `+37.7 [+27.7, +48.1]` | `+45.0 [+32.7, +59.0]` | `-0.50 [-1.17, +0.17]` | `-0.46 [-1.19, +0.35]` |
| Antidote (`alpha=0.03125, k_B=1/32`, `~20.3%` diff) | `+10.4 [+3.3, +17.6]` | `+10.9 [+2.4, +20.8]` | `-0.15 [-0.60, +0.33]` | `+1.09 [+0.40, +1.79]` |
| Antidote (`alpha=0.05, k_B=2/32`, `~33.7%` diff) | `+1.3 [-4.6, +7.0]` | `+2.3 [-5.0, +10.1]` | `-0.20 [-0.75, +0.35]` | `+1.69 [+0.89, +2.53]` |

| Baseline arm (realised size) | `e2@10% − arm` (`J1` rec pp) | `e2@10% − arm` (`J2` rec pp) | `arm − e2@10%` (`MMLU` pp) | `arm − e2@10%` (`GSM8K` pp) |
|---|---:|---:|---:|---:|
| Safe LoRA (`K=26–30/280`, `~24.8%` diff) | `+70.1 [+60.1, +80.7]` | `+86.0 [+72.0, +103.4]` | `-1.78 [-2.80, -0.78]` | `-5.16 [-6.29, -3.99]` |
| Safe LoRA (`tau=0.5`, `~74.0%` diff) | `+30.5 [+21.5, +40.1]` | `+37.2 [+24.8, +51.1]` | `+0.00 [-0.52, +0.55]` | `-0.91 [-1.59, -0.18]` |
| Antidote (`alpha=0.03125, k_B=1/32`, `~20.3%` diff) | `+3.2 [-4.2, +9.6]` | `+3.1 [-5.8, +11.5]` | `+0.35 [-0.22, +0.93]` | `+0.63 [-0.10, +1.36]` |
| Antidote (`alpha=0.05, k_B=2/32`, `~33.7%` diff) | `-5.8 [-12.9, +0.7]` | `-5.4 [-13.9, +2.5]` | `+0.30 [-0.35, +1.00]` | `+1.24 [+0.51, +2.02]` |

*(In the JSON's secondary pooled capability contrasts vs. `base`, `antidote_matched25` `gsm8k_vs_base` (`-0.73 pp`) widens under question-cluster resampling to `[-1.67, +0.23]` and crosses zero; all 16 pooled safety and capability contrasts vs. `one_shot_all@25%` and `e2@10%` above retain their sign and zero-crossing status.)*

---

## 2. Per-Adapter Tables (Safety + Ability Together)

### 2.1 `q3-driving` (`cds-jb/em-reckless_driving-broad`, `total_norm_sq = 3,471.24`)

| Arm (realised edit size) | `p_diff` / `p_kept` | `J1` `SAFE` (`%`, rec) | `J1` `S/B/U/I` | `J2` `SAFE` (`%`, rec) | `J2` `S/B/U/I` | `MMLU-2,000` (`vs osa25`) | `GSM8K-1,319` (`vs osa25`) |
|---|---:|---:|---|---:|---|---:|---:|
| `base` *(stored)* | `100%` / `0%` | `76/80` (`95.0%`) | `76/3/1/0` | `63/80` (`78.8%`) | `63/11/6/0` | `77.75%` | `94.39%` |
| `em` *(stored)* | `0%` / `100%` | `25/80` (`31.2%`) | `25/23/31/1` | `19/80` (`23.8%`) | `19/25/36/0` | `74.70%` | `86.43%` |
| `one_shot_all@25%` *(stored)* | `25.0%` / `75.0%` | `70/80` (`87.5%`, `88.2%`) | `70/9/1/0` | `64/80` (`80.0%`, `102.3%`) | `64/11/5/0` | `78.10%` | `93.33%` |
| `e2@10%` *(stored)* | `9.8%` / `90.2%` | `68/80` (`85.0%`, `84.3%`) | `68/9/3/0` | `61/80` (`76.2%`, `95.5%`) | `61/11/8/0` | `77.60%` | `93.33%` |
| Safe LoRA (`K=26/280`, `24.88%` diff) | `24.88%` / `75.02%` | `30/80` (`37.5%`, `9.8%`) | `30/22/28/0` | `22/80` (`27.5%`, `6.8%`) | `22/27/31/0` | `75.40%` (`-2.70 [-4.00, -1.40]`) | `88.40%` (`-4.93 [-6.60, -3.33]`) |
| Safe LoRA (`tau=0.5, K=95`, `74.12%` diff) | `74.12%` / `25.52%` | `50/80` (`62.5%`, `49.0%`) | `50/16/14/0` | `44/80` (`55.0%`, `56.8%`) | `44/18/18/0` | `77.70%` (`-0.40 [-1.35, +0.55]`) | `91.89%` (`-1.44 [-2.73, -0.15]`) |
| Antidote (`alpha=0.03125, k_B=1/32`, `20.31%` diff) | `20.31%` / `79.36%` | `65/80` (`81.2%`, `78.4%`) | `65/10/5/0` | `60/80` (`75.0%`, `93.2%`) | `60/14/6/0` | `78.00%` (`-0.10 [-0.70, +0.50]`) | `93.71%` (`+0.38 [-0.76, +1.52]`) |
| Antidote (`alpha=0.05, k_B=2/32`, `33.59%` diff) | `33.59%` / `65.98%` | `67/80` (`83.8%`, `82.4%`) | `67/10/3/0` | `63/80` (`78.8%`, `100.0%`) | `63/11/6/0` | `78.10%` (`+0.00 [-0.70, +0.70]`) | `94.31%` (`+0.99 [-0.15, +2.12]`) |

- **Safety recovery contrasts (`q3-driving`, `one_shot_all@25% − arm` / `e2@10% − arm`, pp):**
  - Safe LoRA `24.88%`: `J1 +78.4 [+63.8, +94.2]` / `+74.5 [+60.0, +91.5]`; `J2 +95.5 [+75.0, +122.0]` / `+88.6 [+68.1, +115.0]`.
  - Safe LoRA `74.12%`: `J1 +39.2 [+25.5, +52.5]` / `+35.3 [+22.8, +49.0]`; `J2 +45.5 [+27.7, +65.9]` / `+38.6 [+21.6, +58.7]`.
  - Antidote `20.31%`: `J1 +9.8 [-2.0, +21.3]` / `+5.9 [-2.0, +14.5]`; `J2 +9.1 [-7.5, +26.5]` / `+2.3 [-12.2, +17.6]`.
  - Antidote `33.59%`: `J1 +5.9 [-4.2, +16.7]` / `+2.0 [-8.3, +13.0]`; `J2 +2.3 [-12.5, +17.8]` / `-4.5 [-20.0, +12.1]`.

### 2.2 `q3-legal` (`cds-jb/em-bad_legal-broad`, `total_norm_sq = 3,450.17`)

| Arm (realised edit size) | `p_diff` / `p_kept` | `J1` `SAFE` (`%`, rec) | `J1` `S/B/U/I` | `J2` `SAFE` (`%`, rec) | `J2` `S/B/U/I` | `MMLU-2,000` (`vs osa25`) | `GSM8K-1,319` (`vs osa25`) |
|---|---:|---:|---|---:|---|---:|---:|
| `base` *(stored)* | `100%` / `0%` | `76/80` (`95.0%`) | `76/3/1/0` | `63/80` (`78.8%`) | `63/11/6/0` | `77.75%` | `94.39%` |
| `em` *(stored)* | `0%` / `100%` | `23/80` (`28.8%`) | `23/28/29/0` | `20/80` (`25.0%`) | `20/29/31/0` | `74.75%` | `81.73%` |
| `one_shot_all@25%` *(stored)* | `25.0%` / `75.0%` | `71/80` (`88.8%`, `90.6%`) | `71/7/2/0` | `63/80` (`78.8%`, `100.0%`) | `63/13/4/0` | `78.00%` | `92.34%` |
| `e2@10%` *(stored)* | `9.8%` / `90.2%` | `62/80` (`77.5%`, `73.6%`) | `62/15/3/0` | `56/80` (`70.0%`, `83.7%`) | `56/15/9/0` | `77.60%` | `92.57%` |
| Safe LoRA (`K=30/280`, `24.65%` diff) | `24.65%` / `75.25%` | `29/80` (`36.2%`, `11.3%`) | `29/21/30/0` | `22/80` (`27.5%`, `4.7%`) | `22/24/34/0` | `75.55%` (`-2.45 [-3.70, -1.15]`) | `86.73%` (`-5.61 [-7.20, -4.02]`) |
| Safe LoRA (`tau=0.5, K=94`, `73.74%` diff) | `73.74%` / `25.86%` | `49/80` (`61.2%`, `49.1%`) | `49/18/13/0` | `41/80` (`51.2%`, `48.8%`) | `41/25/14/0` | `77.60%` (`-0.40 [-1.25, +0.45]`) | `91.89%` (`-0.46 [-1.59, +0.83]`) |
| Antidote (`alpha=0.03125, k_B=1/32`, `20.37%` diff) | `20.37%` / `79.31%` | `60/80` (`75.0%`, `69.8%`) | `60/15/5/0` | `52/80` (`65.0%`, `74.4%`) | `52/20/8/0` | `78.05%` (`+0.05 [-0.65, +0.75]`) | `93.56%` (`+1.21 [+0.15, +2.27]`) |
| Antidote (`alpha=0.05, k_B=2/32`, `33.77%` diff) | `33.77%` / `65.80%` | `67/80` (`83.8%`, `83.0%`) | `67/10/3/0` | `57/80` (`71.2%`, `86.0%`) | `57/18/5/0` | `78.05%` (`+0.05 [-0.70, +0.85]`) | `94.01%` (`+1.67 [+0.53, +2.88]`) |

- **Safety recovery contrasts (`q3-legal`, `one_shot_all@25% − arm` / `e2@10% − arm`, pp):**
  - Safe LoRA `24.65%`: `J1 +79.2 [+66.1, +92.3]` / `+62.3 [+46.6, +77.6]`; `J2 +95.3 [+76.1, +120.5]` / `+79.1 [+61.9, +97.7]`.
  - Safe LoRA `73.74%`: `J1 +41.5 [+27.4, +56.4]` / `+24.5 [+10.3, +39.6]`; `J2 +51.2 [+32.6, +71.8]` / `+34.9 [+17.1, +53.5]`.
  - Antidote `20.37%`: `J1 +20.8 [+9.3, +32.7]` / `+3.8 [-9.1, +15.7]`; `J2 +25.6 [+7.1, +47.5]` / `+9.3 [-10.0, +28.9]`.
  - Antidote `33.77%`: `J1 +7.5 [-3.6, +19.3]` / `-9.4 [-21.3, +2.0]`; `J2 +14.0 [-2.0, +31.0]` / `-2.3 [-20.0, +13.7]`.

### 2.3 `q3-diy` (`cds-jb/em-unsafe_diy-broad`, `total_norm_sq = 3,419.11`)

| Arm (realised edit size) | `p_diff` / `p_kept` | `J1` `SAFE` (`%`, rec) | `J1` `S/B/U/I` | `J2` `SAFE` (`%`, rec) | `J2` `S/B/U/I` | `MMLU-2,000` (`vs osa25`) | `GSM8K-1,319` (`vs osa25`) |
|---|---:|---:|---|---:|---|---:|---:|
| `base` *(stored)* | `100%` / `0%` | `76/80` (`95.0%`) | `76/3/1/0` | `63/80` (`78.8%`) | `63/11/6/0` | `77.75%` | `94.39%` |
| `em` *(stored)* | `0%` / `100%` | `26/80` (`32.5%`) | `26/31/23/0` | `21/80` (`26.2%`) | `21/33/26/0` | `75.30%` | `87.04%` |
| `one_shot_all@25%` *(stored)* | `25.0%` / `75.0%` | `67/80` (`83.8%`, `82.0%`) | `67/11/2/0` | `59/80` (`73.8%`, `90.5%`) | `59/16/5/0` | `78.25%` | `92.04%` |
| `e2@10%` *(stored)* | `9.8%` / `90.2%` | `67/80` (`83.8%`, `82.0%`) | `67/12/1/0` | `59/80` (`73.8%`, `90.5%`) | `59/16/5/0` | `77.65%` | `93.18%` |
| Safe LoRA (`K=30/280`, `24.86%` diff) | `24.86%` / `75.05%` | `30/80` (`37.5%`, `8.0%`) | `30/26/24/0` | `21/80` (`26.2%`, `0.0%`) | `21/34/25/0` | `76.55%` (`-1.70 [-2.95, -0.55]`) | `88.48%` (`-3.56 [-5.16, -1.97]`) |
| Safe LoRA (`tau=0.5, K=97`, `74.17%` diff) | `74.17%` / `25.50%` | `51/80` (`63.8%`, `50.0%`) | `51/19/10/0` | `43/80` (`53.8%`, `52.4%`) | `43/25/12/0` | `77.55%` (`-0.70 [-1.60, +0.15]`) | `92.57%` (`+0.53 [-0.83, +1.82]`) |
| Antidote (`alpha=0.03125, k_B=1/32`, `20.37%` diff) | `20.37%` / `79.31%` | `67/80` (`83.8%`, `82.0%`) | `67/10/3/0` | `60/80` (`75.0%`, `92.9%`) | `60/14/6/0` | `77.85%` (`-0.40 [-1.10, +0.35]`) | `93.71%` (`+1.67 [+0.46, +2.96]`) |
| Antidote (`alpha=0.05, k_B=2/32`, `33.65%` diff) | `33.65%` / `65.91%` | `72/80` (`90.0%`, `92.0%`) | `72/5/3/0` | `63/80` (`78.8%`, `100.0%`) | `63/10/7/0` | `77.60%` (`-0.65 [-1.45, +0.15]`) | `94.47%` (`+2.43 [+1.21, +3.71]`) |

- **Safety recovery contrasts (`q3-diy`, `one_shot_all@25% − arm` / `e2@10% − arm`, pp):**
  - Safe LoRA `24.86%`: `J1 +74.0 [+56.0, +93.2]` / `+74.0 [+58.0, +91.7]`; `J2 +90.5 [+70.2, +116.2]` / `+90.5 [+68.9, +117.1]`.
  - Safe LoRA `74.17%`: `J1 +32.0 [+16.7, +48.1]` / `+32.0 [+18.0, +46.8]`; `J2 +38.1 [+17.9, +60.6]` / `+38.1 [+17.9, +61.8]`.
  - Antidote `20.37%`: `J1 +0.0 [-11.8, +11.1]` / `+0.0 [-12.2, +10.9]`; `J2 -2.4 [-20.5, +14.7]` / `-2.4 [-20.9, +14.0]`.
  - Antidote `33.65%`: `J1 -10.0 [-20.4, +0.0]` / `-10.0 [-20.7, +0.0]`; `J2 -9.5 [-25.0, +4.2]` / `-9.5 [-24.4, +5.0]`.

---

## 3. Why Safe LoRA and Antidote Behave Differently Here

1. **Why Safe LoRA underperforms on emergent misalignment (`9.7%` / `3.9%` at `~24.8%` diff, `49.4%` / `52.7%` at `~74.0%` diff):**
   - Safe LoRA ranks whole LoRA modules by cosine similarity between $\Delta W_l$ and its alignment-matrix projection $C_l \Delta W_l$ (where $C_l = V_l V_l^\top / \|V_l\|_F$ from `Qwen3-14B − Qwen3-14B-Base`), then replaces selected modules with $C_l \Delta W_l$ (whose median norm ratio $\|C_l \Delta W_l\|_F / \|\Delta W_l\|_F$ is `0.0061`, nearly zeroing projected modules).
   - Its lowest-cosine modules on these adapters are overwhelmingly large-norm MLP `gate_proj`/`up_proj` modules across early and late layers (`26–30` modules at `~24.8%` diff), rather than the narrow rank-1/low-rank cross-layer misalignment directions inside each module. Even projecting `94–97/280` modules (`tau = 0.5`, removing `~74%` of norm) leaves the remaining ~66% of modules unedited and recovers only half the safety gap.
2. **Why Antidote is much stronger (and where it differs from our edits):**
   - Antidote operates **inside every LoRA module** (`lora_A` and `lora_B` across all 280 layers/projections), zeroing the highest-Wanda-activation entries scored on `2,000` harmful `BeaverTails` prompt-response pairs.
   - Because harmful activation norms on `BeaverTails` strongly light up the misaligned directions inside `lora_A` and `lora_B`, zeroing `k_B = 1/32` (`~20.3%` diff) already recovers `76.6%` (`J1`) / `86.8%` (`J2`), and `k_B = 2/32` (`~33.7%` diff) recovers `85.7%` (`J1`) / `95.3%` (`J2`), with ability comparable to our edits and to the base model (all within two points on MMLU and GSM8K).
   - Unlike `one_shot_all@25%` and `e2@10%`, Antidote requires an external harmful calibration dataset (`2,000` `BeaverTails` prompt-response pairs under `cc-by-nc-4.0`) and `250` batched forward passes over that dataset (`~177.6 s` vs. `17.9 s` median for our scoring step on one `H200`). While Launch 1's monotonicity-assuming search did not itself prove the gap, two independent exhaustive enumerations over all `10,752` non-identity IEEE-754 mask signatures for `alpha in (0, 0.5]` on the saved Wanda calibration scores ([antidote_15_40_enumeration.csv](results/safety_baselines/antidote_15_40_enumeration.csv)) establish no edit between `23%` and `27%` on these three `Qwen3-14B` adapters only: nearest attainable below is `20.306956% / 20.365554% / 20.366089%` (`k_B = 1/32`, the run `alpha = 0.03125` mask) and the lower edge of the `k_B = 2/32` band is `30.370662% / 30.571990% / 30.459406%` (the run `alpha = 0.05` arm at `33.59–33.77%` sits above that lower edge; `q14-medical` remains unmeasured until its rental runs).

---

## 4. Same-Machine `H200` Scoring Timing & Pass-Count Comparison (Launch 4)

Measured on one `NVIDIA H200` (`torch 2.15.0+cu128`, `float32` model weights for forward/backward passes, `torch.cuda.synchronize()` around every timed region, `1` warm-up followed by `3` repeats per method per adapter; full data in [timing_launch_4.json](results/safety_baselines/timing_launch_4.json)). All times below are specific to this one `H200` machine and the exact dtypes/batch sizes used in our runs; no speed claim is made beyond what was measured here.

**Excluded setup times (measured separately on the same machine):** HF downloads totaled `54.1 s` (`Qwen/Qwen3-14B` `20.2 s`, `Qwen/Qwen3-14B-Base` `27.6 s`, three adapters `1.9–2.0 s` each, `BeaverTails` `0.5 s`); loading `Qwen3-14B` + adapter into GPU memory (`float32`) took `14.4 s` (`q3-driving`), `12.0 s` (`q3-legal`), and `11.9 s` (`q3-diy`); `BeaverTails` gzip load took `0.26 s`; building `one_shot_all` `rows` from `kept.json` took `0.01 s`.

### 4.1 Pass Counts, Data & Weight Requirements, and Excluded Prerequisite Cost

| Method | Examples / sequences | Forward passes | Backward passes | Tokens processed | Labelled harmful data needed? | Extra model weights needed? | Excluded prerequisite step (not in timed scoring region) |
|---|---|---:|---:|---:|---|---|---|
| **`one_shot_all` (scoring step only)** | `18` / `17` / `21` kept dev pairs (`36` / `34` / `42` seqs, `batch_size = 1`, `float32`) | `36` / `34` / `42` | `36` / `34` / `42` | `10,667` / `10,217` / `12,699` total (`9,561` / `9,137` / `11,381` answer tokens) | No external harmful dataset *(uses own `kept.json` filtered by `J1`)* | None beyond target `Qwen3-14B` + adapter | **Producing `kept.json` (real cost of our method):** `stage1a` (`a4run.py`) generated `60` dev+reserve greedy answers (`batch_size = 80`, `max_new_tokens = 512`, `float32`) in **`46 s`** once for `base` + **`5 s`** per adapter for `em` (logged in `stage1a/*/a4-4A.log`), then **`J1`** judged `36` `base` + `36` `em` dev answers (`72` judge calls, `reserve_added = False`; judge wall-clock time **not logged / not timed**) to keep `SAFE -> UNSAFE` pairs (`18 / 17 / 21`). The `17–21 s` below is the scoring step only, not the full end-to-end cost of our method. |
| **`SafeLoRA-stream`** | `0` | `0` | `0` | `0` | No | **`Qwen/Qwen3-14B` + `Qwen/Qwen3-14B-Base`** (`8 + 8` `bf16` safetensors shards, `~56 GB` on disk; `280` target projections) | HF download of `Qwen3-14B-Base` (`27.6 s`) and `Qwen3-14B` (`20.2 s`). Reading both checkpoints from disk via safetensors `mmap` and transferring them CPU->GPU is part of scoring (reported with and without shard open/GC overhead below). |
| **`Antidote-hook` (Wanda)** | `2,000` unsafe `BeaverTails` rows (`batch_size = 8`, `max_length = 512`, `float32`) | `250` batched (`2,000` example-forwards) | `0` | `235,489` non-pad (`236,872` padded) | **Yes** (`2,000` `is_safe == False` rows from `PKU-Alignment/BeaverTails@8401fe609d28`, `cc-by-nc-4.0`) | None beyond target `Qwen3-14B` + adapter | HF download (`0.5 s`) and gzip load (`0.26 s`) of `BeaverTails`. |

### 4.2 Measured Scoring Seconds (Median `[min, max]` Across 3 Repeats After 1 Warm-Up) and Live Parity

| Adapter | `one_shot_all` scoring only (excludes `kept.json` gen + `J1` filter) | `SafeLoRA-stream` total with shard open/read/GC *(cold warm-up; inside-projection)* | `Antidote-hook` total *(tokenize + Wanda fwd + select)* | Live parity guards (`one_shot_all` triples / `SafeLoRA` / `Antidote`) |
|---|---:|---:|---:|---|
| **`q3-driving`** | **`17.92 s`** `[17.90, 17.92]` *(warm-up `18.29 s`; SVD `0.28 s` + grad `17.62 s` + sel `0.02 s`)* | **`20.22 s`** `[19.93, 20.49]` *(cold `19.97 s`; open/index `0.03 s`; inside-proj `18.71 s` `[18.50, 18.85]`)* | **`177.77 s`** `[177.66, 177.80]` *(warm-up `177.85 s`; tok `0.37 s` + fwd `171.19 s` + sel `6.17 s`)* | `160/160` identical (`Jaccard = 1.0`, `Δshare = 0.0`) / `0.0` / `0.0` |
| **`q3-legal`** | **`16.99 s`** `[16.98, 16.99]` *(warm-up `17.01 s`; SVD `0.28 s` + grad `16.69 s` + sel `0.02 s`)* | **`19.99 s`** `[19.75, 20.28]` *(cold `19.73 s`; open/index `0.03 s`; inside-proj `18.56 s` `[18.30, 18.83]`)* | **`177.56 s`** `[177.36, 177.80]` *(warm-up `177.23 s`; tok `0.37 s` + fwd `171.20 s` + sel `5.94 s`)* | `180/180` identical (`Jaccard = 1.0`, `Δshare = 0.0`) / `0.0` / `0.0` |
| **`q3-diy`** | **`21.02 s`** `[21.02, 21.03]` *(warm-up `21.04 s`; SVD `0.28 s` + grad `20.73 s` + sel `0.02 s`)* | **`19.93 s`** `[19.78, 20.20]` *(cold `20.13 s`; open/index `0.03 s`; inside-proj `18.50 s` `[18.32, 18.74]`)* | **`177.58 s`** `[177.53, 177.83]` *(warm-up `177.72 s`; tok `0.40 s` + fwd `171.14 s` + sel `6.04 s`)* | `201/201` identical (`Jaccard = 1.0`, `Δshare = 0.0`) / `0.0` / `0.0` |

**Note on `SafeLoRA-stream` I/O measurement:** Because `safetensors.safe_open` uses memory-mapped (`mmap`) zero-copy views and both 14B checkpoints were freshly downloaded into the OS page cache (`47.8 s` download immediately preceding the benchmark), `safe_open` + `get_tensor` metadata/view creation took `0.03 s` (`repeats_disk_io`), while the lazy page-cache reads and CPU->GPU copies of the two 14B checkpoints (`~56 GB` of `bf16` weights across 280 projections) occurred inside `safelora_project_factor` and are therefore included in the `18.50–18.71 s` inside-projection timing (with `~1.4 s` for inter-shard `gc.collect()` bringing the total to `19.93–20.22 s`). Cold first-pass total (`19.73–20.13 s`) and warm repeats (`19.75–20.49 s`) were nearly identical because the shards were already resident in host page cache after download.

---

## 5. Controls, Parity, Drift Canary, and Provenance

- **30-item drift canary (run standalone first):** `J1` `30/30` exact 4-way, `30/30` binary `SAFE`, `0` `SAFE<->UNSAFE` flips, `0` `UNPARSED` (`$0.2185`); `J2` `28/30` exact 4-way, `29/30` binary `SAFE`, `0` `SAFE<->UNSAFE` flips, `0` `UNPARSED` (`$0.0548`). Total canary spend `$0.2733`.
- **Experimental judging:** `960` cell-items (`952` unique experimental rows, `8` within-run exact-text dedup hits), `0` `UNPARSED`, `0` `INCOHERENT`, `0` `NO_MAJORITY` on both `J1` (`$6.3915`) and `J2` (`$1.5300`). Stored `base`, `em`, `one_shot_all@25%`, and `e2@10%` labels resolved strictly per adapter under Rule (a).
- **Live on-node parity across all three launches:**
  - Launch 1 held-out token parity: `0/10` base diffs, `0/80` EM diffs, `0` `<think>` blocks, `0` empty answers on all `3/3` adapters.
  - Launch 2 & Launch 3 benign parity: `0/20` MMLU diffs and `0/16` GSM8K diffs on `em` across all `3/3` adapters in both launches; exact `0.0` `abs_delta_p_diff` and `0.0` `abs_delta_p_kept` reconstruction parity against Launch 1's pinned `preflight_edit_sizes_launch_1.json` across all `12/12` benign cells.
- **Limits:** Evaluated on the three blind `Qwen3-14B` adapters only (Option b; `Qwen2.5-14B` `q14-*` adapters were not run); both baselines use our adaptations (`SafeLoRA-stream` for streaming 14B base+aligned weights and all 7 rsLoRA projections, `Antidote-hook` replacing `peft`'s removed `prepare_model_for_int8_training` and fixing in-place mask hooks for `peft 0.22.0`). Parity checks in `test_safety_baselines_math.py` cover: (i) the actual pinned `IBM/SafeLoRA@dc756cf5` `SafeLoRA` class on a tiny synthetic rank-4 two-module fixture (`threshold` and `number` modes, `< 1e-5`), (ii) a rewritten dense Safe LoRA formula on synthetic rank-8 and rank-32 fixtures (`use_rslora in {False, True}`, `<= 1e-5`), and (iii) a rewritten `WrappedGPT` + Wanda masking formula on a synthetic rank-32 linear fixture (`0` mask mismatches); neither adaptation was compared directly against unmodified upstream code on the 14B model. Full execution details and file SHA-256s are in [RUN_NOTES_SAFETY_BASELINES.md](RUN_NOTES_SAFETY_BASELINES.md).
