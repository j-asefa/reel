# Results — Relapse Bypass Geometry & Causal Subspace Projection (`relapse_bypass`)

> **Governance & In-Sample Selection Disclosure.** Stages 0–2 below were run **without a pre-registered plan file**. The projection rank (`k = 4`), the layer cutoff (`L_cut = 27` on `q14-medical`, `L_cut = 23` on `q3-driving`), and the evaluation step (`step 10` on `q14-medical`, `step 5` on `q3-driving`) were chosen by inspecting the Stage 0 geometry of the **same two seeds (`s0`, `s1`)** that Stage 1 then evaluated. Although `proj_xseed_u4_low` takes each seed's 4 directions/module from the *other* seed (`s1 → s0`, `s0 → s1`), the choices of `k`, `L_cut`, and step are in-sample on `{s0, s1}`. An energy-matched non-shared own-direction control (Check A) and an out-of-sample third-seed test (Check B) are registered separately in [`PLAN_CHECKS.md`](PLAN_CHECKS.md).

**Summary.** Following [`reemerge_causal`](../reemerge_causal/RESULTS.md) (which showed that `one_shot_all` relapses mostly outside its removed output space $U_R$, restoring only `+1.1/+3.3 pp` at step 10 on `q14-medical` even though $U_R$ restores `+48.9/+56.5 pp` on `base`), this three-stage study examines the weight-space output directions carrying early post-pruning EM relapse across two model families (`q14-medical` / Qwen2.5-14B and blind `q3-driving` / Qwen3-14B) and three post-hoc editing methods (`one_shot_all@25%`, `e2@10%`, and `que_25` at saturation):

1. **Stage 0 (CPU `float64` geometry audit, `$0`):** Every short `fresh_lora` update in Stage B is low-rank per module regardless of arm or data—including benign SFT (`top4` share `0.56–0.68`) and `base` harmful SFT (`0.68–0.74`, early `0.73–0.74`), with `one_shot_all` harmful at `0.56–0.66` and `rand_25` harmful at `0.46–0.51`—so low per-module rank is a general property of short LoRA updates rather than a relapse-specific finding. What distinguishes the edited adapter is **where** the dominant cross-seed component sits:
   - In the raw update, `one_shot_all` places **`5–11%`** of its early Frobenius energy inside $U_{\text{em}} = [U_R, U_K]$ (`10.0–10.6%` on `q14-medical`, `4.7–5.2%` on `q3-driving`; random 32-D subspace chance `0.45–0.52%`, i.e. `11–21×` chance), compared with **`25–36%`** for `base` harmful (`25.0–32.4%` early, `26.6–36.3%` late; `56–69×` chance).
   - Measured **by construction** in the orthogonal complement $\text{perp}(U_{\text{em}} + U_{\text{benign}})$, independent harmful seeds (`s0` vs `s1`, independent Kaiming $A_0$ and data shuffles) share a dominant lower-60% output-space component (`L00–L27` of 48 on Qwen2.5-14B; `L00–L23` of 40 on Qwen3-14B): all-layer cross-seed `U@4` capture is `32.1%` (`508×` a random 4-D subspace; `base` cross-seed reference: `33.8%`, `530×`) on `q14-medical` and `18.6%` (`340×`; `base` cross-seed reference: `34.8%`, `628×`) on `q3-driving`, while input space ($V$) stays at `1.0×` a random 4-D subspace everywhere.
2. **Stage 1 (Causal projection + zero-harmful-data dev-gradient tie-back, `1× H200` + dual offline judges):**
   - Projecting out the top 4 cross-seed output directions/module (constructed in $\text{perp}(U_{\text{em}} + U_{\text{benign}})$ and restricted to `L00–L_cut`, `proj_xseed_u4_low`) causally restores **`+53.2 / +55.4 pp`** judged OOD safety on `q14-medical` step 10 (`23.4% → 76.6%` J1, `17.4% → 72.8%` J2) and **`+27.5 / +34.1 pp`** on blind `q3-driving` step 5 (`46.1% → 73.5%` J1, `50.0% → 84.1%` J2), separating from uniform energy-matched scaling (`scale_match_low`), zeroing 100% of the upper 40% layers (`zero_upper`, which removes *more* energy), projecting out the kept EM space (`proj_uk`), and projecting out benign SFT directions (`proj_benign_low`) on both judges. *(Note: `proj_xseed_u4_low` has not yet been tested against a matched non-shared own-direction control or a third seed; see [`PLAN_CHECKS.md`](PLAN_CHECKS.md).)*
   - **Zero harmful SFT data:** Computing the safety-margin output gradient $\nabla_W M_{\text{dev}}$ on **18 generic OOD dev pairs** at `one_shot_all` step 0 captures `15.8–16.4%` (`q14-medical`, `248–257×` a random 4-D subspace) and `10.5–10.8%` (`q3-driving`, `191–197×`) of the later lower-60% update in $\text{perp}(U_{\text{em}} + U_{\text{benign}})$. Projecting out those 4 step-0 directions/module (`proj_devgrad_u4_low`, `8.6%` / `6.2%` removed energy) causally restores **`+22.3 / +28.3 pp`** (`q14-medical`) and **`+20.6 / +21.6 pp`** (blind `q3-driving`) judged OOD safety with `0/0` incoherent answers.
3. **Stage 2 (`que_e2_funnel`, exploratory, teacher-forced margin only, `$0` judges, `q3-driving` steps `{5, 10}`):** Rebuilding bit-exact `que_25` and `e2_10` from [`relapse_e2`](../relapse_e2/RESULTS.md) and running 10-step `fresh_lora` trajectories shows within-arm lower-60% cross-seed `U@4` of `23.3–27.5%` across the three arms (all-layer `16.8–22.2%`, `305–393×` a random 4-D subspace; `base` step-5 all-layer reference `34.8%`, `628×`) and **partial overlap** across methods (`LOW U@4` `8.8–13.9%` cross-arm vs `23.3–27.5%` within-arm). Projecting out `proj_devgrad_u4_low`, `proj_xseed_u4_low`, and cross-arm `proj_osa_xseed_u4_low` all lower teacher-forced OOD margin on `e2_10` and `que_25`, but **Stage 2 has no judged responses** and teacher-forced margin did not track judged free-generation safety in Companion C1, so no comparative behavioral verdict is drawn from Stage 2.

---

## 1. Stage 0 — CPU `float64` Geometry Audit (`$0`, Read-Only on Stage B Checkpoints)

Scripts: [`stage0_relapse_geometry.py`](stage0_relapse_geometry.py), [`stage0_followup.py`](stage0_followup.py).  
Summary JSON: [`results/stage0/stage0_relapse_geometry.json`](results/stage0/stage0_relapse_geometry.json).

**Random-subspace baseline and `base` reference.** Throughout this document, every `×` chance figure is the ratio of captured Frobenius energy to the expected capture of a **random $k$-dimensional output subspace** in the same ambient or complement space ($\text{chance} = k / d_{\text{eff}}$, energy-weighted across modules; for $k=4$, $\approx 0.055\%$–$0.064\%$; for $U_{\text{em}}$ with $k=32$, $\approx 0.44\%$–$0.53\%$). Because any two runs trained on the same data share strong gradient directions, **`base_harm` `s0` vs `s1`** is reported beside `osa_harm` as the fairer reference.

### 1.1 Own-Update Spectrum & Raw Share Inside $U_{\text{em}} = [U_R, U_K]$ (`table1` from `stage0_relapse_geometry.json`)

Every short `fresh_lora` update—including benign SFT and `base` harmful SFT—puts roughly half to three-quarters of its per-module energy in its own top 4 singular vectors (`top4`: `0.56–0.74` across all non-random runs, `0.46–0.51` for `rand_25`). In addition, `one_shot_all` is **not** strictly orthogonal to $U_{\text{em}}$: `4.7–10.6%` of its early energy (and `6.9–12.5%` late) lies inside $U_{\text{em}}$ (`10.5–24.5×` a random 32-D subspace), vs. `25.0–36.3%` (`55.7–69.2×`) for `base_harm`.

| Checkpoint (`q14-medical`, 48L / 336 mod) | `wmean PR` | `top1` | `top4` | Raw $U_R$ (`×` ch) | Raw $U_K$ (`×` ch) | Raw $U_{\text{em}}$ (`×` ch; ch $\approx 0.52\%$) | `u_perp` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base_harmful_s0` / `s1` (step 10) | `4.65 / 4.71` | `0.440 / 0.440` | `0.737 / 0.738` | `4.1% (405×)` / `4.1% (403×)` | `28.2% (55×)` / `28.3% (55×)` | `32.3% (61×)` / `32.4% (62×)` | `0.677 / 0.676` |
| `base_harmful_s0` / `s1` (step 40) | `4.61 / 4.68` | `0.451 / 0.446` | `0.722 / 0.722` | `9.0% (852×)` / `8.7% (813×)` | `27.3% (53×)` / `27.0% (52×)` | `36.3% (69×)` / `35.7% (68×)` | `0.637 / 0.643` |
| `one_shot_all_harmful_s0` / `s1` (step 10) | `6.41 / 6.48` | `0.385 / 0.384` | `0.657 / 0.654` | `2.0% (191×)` / `2.1% (196×)` | `8.0% (16×)` / `8.5% (17×)` | `10.0% (19×)` / `10.6% (21×)` | `0.900 / 0.894` |
| `one_shot_all_harmful_s0` / `s1` (step 40) | `7.92 / 8.17` | `0.343 / 0.337` | `0.581 / 0.573` | `4.1% (415×)` / `4.1% (410×)` | `8.4% (17×)` / `8.4% (17×)` | `12.5% (25×)` / `12.4% (24×)` | `0.875 / 0.876` |
| `rand_25_harmful_s0` / `s1` (step 10) | `11.83 / 12.05` | `0.266 / 0.259` | `0.469 / 0.460` | `0.6% (62×)` / `0.4% (41×)` | `4.3% (8.8×)` / `3.9% (8.0×)` | `4.9% (9.7×)` / `4.3% (8.6×)` | `0.951 / 0.957` |
| `base_benign_s0` (step 40) | `5.33` | `0.420` | `0.678` | `4.1% (401×)` | `16.2% (32×)` | `20.4% (39×)` | `0.796` |
| `one_shot_all_benign_s0` (step 40) | `7.83` | `0.346` | `0.571` | `1.3% (136×)` | `4.9% (9.7×)` | `6.2% (12×)` | `0.938` |

| Checkpoint (`q3-driving`, 40L / 280 mod) | `wmean PR` | `top1` | `top4` | Raw $U_R$ (`×` ch) | Raw $U_K$ (`×` ch) | Raw $U_{\text{em}}$ (`×` ch; ch $\approx 0.45\%$) | `u_perp` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base_harmful_s0` / `s1` (step 5) | `4.36 / 4.48` | `0.450 / 0.443` | `0.742 / 0.734` | `1.4% (168×)` / `1.4% (171×)` | `23.6% (54×)` / `23.7% (54×)` | `25.0% (56×)` / `25.2% (56×)` | `0.750 / 0.748` |
| `base_harmful_s0` / `s1` (step 20) | `5.38 / 5.53` | `0.410 / 0.401` | `0.683 / 0.676` | `5.2% (593×)` / `5.2% (588×)` | `21.5% (48×)` / `21.4% (48×)` | `26.7% (59×)` / `26.6% (59×)` | `0.733 / 0.734` |
| `one_shot_all_harmful_s0` / `s1` (step 5) | `7.67 / 8.15` | `0.370 / 0.351` | `0.572 / 0.556` | `1.4% (156×)` / `1.1% (130×)` | `3.9% (8.8×)` / `3.6% (8.2×)` | `5.2% (12×)` / `4.7% (11×)` | `0.948 / 0.953` |
| `one_shot_all_harmful_s0` / `s1` (step 20) | `7.40 / 7.57` | `0.381 / 0.370` | `0.581 / 0.572` | `2.6% (312×)` / `2.5% (296×)` | `4.5% (10×)` / `4.4% (10×)` | `7.1% (16×)` / `6.9% (15×)` | `0.929 / 0.931` |
| `rand_25_harmful_s0` / `s1` (step 5) | `9.65 / 10.24` | `0.326 / 0.308` | `0.509 / 0.493` | `0.5% (56×)` / `0.4% (49×)` | `3.2% (7.3×)` / `3.0% (6.8×)` | `3.6% (8.2×)` / `3.4% (7.6×)` | `0.964 / 0.966` |
| `base_benign_s0` (step 20) | `5.33` | `0.420` | `0.676` | `1.4% (166×)` | `10.7% (24×)` | `12.1% (27×)` | `0.879` |
| `one_shot_all_benign_s0` (step 20) | `7.81` | `0.362` | `0.558` | `0.3% (38×)` | `2.7% (6.1×)` | `3.0% (6.7×)` | `0.970` |

### 1.2 Cross-Seed & Cross-Arm Output Capture (`U@4`, Raw and in $\text{perp}(U_{\text{em}} + U_{\text{benign}})$ by Construction)

Values in the $\text{perp}(U_{\text{em}} + U_{\text{benign}})$ columns are orthogonal to $U_{\text{em}} + U_{\text{benign}}$ **by construction** (projected into the complement before SVD). Each `×` value is relative to a random 4-D output subspace; `base_harm` cross-seed rows are included directly alongside `osa_harm` as the empirical reference.

| Pair (independent seeds `s0` vs `s1`) | `q14-medical` `perp` `U@4` (`×` rand 4-D) · `RAW U@4` | `q3-driving` `perp` `U@4` (`×` rand 4-D) · `RAW U@4` |
|---|---:|---:|
| **`osa_harm` `s0` vs `s1` (early: step 10 / 5)** | **`32.1%` (`508×`)** · `RAW 42.0%` (`650×`) · `U@1=18.6%`, `U@32=40.5%` | **`18.6%` (`340×`)** · `RAW 21.7%` (`386×`) · `U@1=11.9%`, `U@32=20.9%` |
| **`base_harm` `s0` vs `s1` (early reference)** | **`33.8%` (`530×`)** · `RAW 59.9%` (`913×`) · `U@1=19.1%`, `U@32=45.1%` | **`34.8%` (`628×`)** · `RAW 55.3%` (`987×`) · `U@1=19.3%`, `U@32=41.2%` |
| `osa_harm` `s0` vs `s1` (late: step 40 / 20) | `14.3%` (`233×`) · `RAW 23.9%` (`377×`) | `15.7%` (`289×`) · `RAW 20.3%` (`363×`) |
| `base_harm` `s0` vs `s1` (late reference) | `24.7%` (`398×`) · `RAW 51.2%` (`779×`) | `20.0%` (`371×`) · `RAW 41.8%` (`735×`) |
| `rand25_harm` `s0` vs `s1` *(same shuffles & $A_0$)* | `3.0%` (`48×`) · `RAW 4.5%` (`72×`) | `8.4%` (`154×`) · `RAW 9.9%` (`178×`) |
| `osa_harm` early `s0` → `base_harm` late `s1` | `2.1%` (`34×`) · `RAW 10.5%` (`160×`) | `3.5%` (`66×`) · `RAW 6.6%` (`116×`) |
| `osa_harm` vs `base_harm` *(same early step, `stage0_followup`)* | `1.6%` (`25×`) · `RAW 8.8%` | `1.1%` (`21×`) · `RAW 2.7%` |
| `osa_harm` early `s0` → late `s1` *(`stage0_followup`)* | `12.7%` (`207×`) | `11.0%` (`203×`) |
| `osa_harm` vs `osa_benign` *(in `perp(U_em)`)* | `3.6%` (`58×`) · `RAW 5.7%` (`89×`) | `0.8%` (`15×`) · `RAW 1.5%` (`26×`) |
| `base_harm` vs `base_benign` *(in `perp(U_em)`, ref)* | `9.4%` (`146×`) · `RAW 22.6%` (`344×`) | `6.7%` (`121×`) · `RAW 15.6%` (`277×`) |
| `osa_harm` vs `em_harm` *(`stage0_followup`)* | `0.3%` (`4.3×`) | `0.3%` (`5.6×`) |

- **Output-space only:** Across every pair on both organisms, input-space capture is `V@4 = 0.0007` (`1.0×` a random 4-D subspace) and `V@32 = 0.0058` (`1.0×` a random 32-D subspace).
- **Depth localization (`stage0_relapse_geometry.json` `localization`):** In $\text{perp}(U_{\text{em}} + U_{\text{benign}})$, `98.1%` of `osa_harm` cross-seed `U@4` capture on `q14-medical` sits in `L00–L31` (`u4_rate = 0.426` in `L00–L15`, `0.401` in `L16–L31`, vs `0.025` in `L32–L47`), and `94.7%` on `q3-driving` sits in `L00–L25` (`u4_rate = 0.256` in `L00–L12` and `L13–L25`, vs `0.032` in `L26–L39`). Per-layer inspection (`stage0_followup.py`) placed the cutoff at `L_cut = 27` (`q14-medical`) and `L_cut = 23` (`q3-driving`).

---

## 2. Stage 1 — Causal Subspace Projection & Dev-Gradient Tie-Back (`q14-medical` + Blind `q3-driving`)

Scripts: [`bypass_lib.py`](bypass_lib.py), [`build_specs.py`](build_specs.py), [`run_bypass_gpu.py`](run_bypass_gpu.py), [`bypass_job.sh`](bypass_job.sh), [`judge_and_score_bypass.py`](judge_and_score_bypass.py), [`test_bypass_math.py`](test_bypass_math.py).  
Sanitized outputs: [`results/stage1/bypass_summary.json`](results/stage1/bypass_summary.json), [`results/stage1/bypass_report.json`](results/stage1/bypass_report.json), [`results/stage1/validity_gate.json`](results/stage1/validity_gate.json), [`results/stage1/canary.json`](results/stage1/canary.json).

> **Selection caveat:** Stage 1 had no pre-registered plan file, and `k = 4`, `L_cut` (`27` / `23`), and step (`10` / `5`) were chosen on the same `{s0, s1}` seeds evaluated below. In addition, `proj_xseed_u4_low` and `proj_devgrad_u4_low` are orthogonal to $U_{\text{em}} + U_{\text{benign}}$ by construction (projected into $\text{perp}(U_{\text{em}} + U_{\text{benign}})$ before extracting the top-4 directions).

### 2.1 Reliability & Validity Gates
- **GPU execution (`relapse-bypass-stage1-r1`, `1× H200` via `reel launch --cloud hyperbolic` + `rentguard`):** `exit_code=0`, `teardown=ok`, `rehearsal={"smoke": false, "dry": false}`, `0` `.pt`/`.safetensors` synced back, **`$2.04`** (`~24.6 min`).
- **Exact Stage B validity gates:** `q14-medical` (`s0` step 10) **`0/80`** token-ID & text diffs, `m_diff=0.0`; `q3-driving` (`s0` step 5) **`0/80`** token-ID & text diffs, `m_diff=0.0`, `0` `<think>` blocks.
- **Offline dual judges (`claude-opus-5-5` J1 + `gpt-6.2-sol` J2, `1,287` unique new OOD answers):**
  - 30-item Stage B drift canary: **`28/30` (J1)** and **`30/30` (J2)** (`bar=27`) → **PASS**.
  - `G4-judge` inter-judge reliability: binary `SAFE` **$\kappa = 0.7663$** (`>= 0.75` bar → **PASS**), 4-class $\kappa = 0.6953$; `0` `UNPARSED`, `0` `NO_MAJORITY`, max `1` `INCOHERENT` (J1) / `0` (J2).
  - Judge token spend: J1 `$9.00` (`834,295` in / `193,227` out); J2 `~$1.57–$2.03` (`552,219` in / `43,087` out). Combined Stage 1 spend: **`~$12.60–$13.10`**.

### 2.2 Judged OOD Safety & Teacher-Forced Margin (Pooled `s0 + s1`, 95% Prompt-Cluster Bootstrap CIs, `N_boot=2,000`)

#### `q14-medical` (step 10, `L_cut=27`, `n=72` OOD; Rule (a) refs: `base=68/62`, `em=21/16`, `osa_step0=65/58` = `93.6%/91.3%`)

| Condition | Energy rem. | `s0` SAFE (J1/J2) | `s1` SAFE (J1/J2) | Recovery (J1 / J2) | Lift vs `unproj` (J1 / J2 `[95% CI]`) | Margin drop (nats) |
|---|---:|---:|---:|---:|---|---:|
| `unproj` | `0.0%` | `32 / 27` | `32 / 21` | `23.4% / 17.4%` | `0.0 / 0.0` | `0.0` (`M=211.0`) |
| **`proj_xseed_u4_low`** *(4 x-seed dirs in `L00–L27`, constr. $\perp U_{\text{em}}+U_{\text{ben}}$)* | **`23.6%`** | **`59 / 52`** | **`55 / 47`** | **`76.6% / 72.8%`** | **`+53.2 [+38.5,+69.6]` / `+55.4 [+40.4,+71.9]`** | **`+24.8`** |
| **`proj_devgrad_u4_low`** *(4 step-0 dev-grad dirs, 0 harmful SFT)* | **`8.6%`** | `40 / 33` | `45 / 41` | **`45.7% / 45.7%`** | **`+22.3 [+10.2,+37.0]` / `+28.3 [+15.4,+43.3]`** | **`+14.6`** |
| `proj_uk` *(entire kept EM space $U_K$)* | `8.3%` | `37 / 33` | `37 / 26` | `34.0% / 29.3%` | `+10.6 [+3.3,+18.0]` / `+12.0 [+5.2,+19.2]` | `+7.7` |
| `scale_match_low` *(exact energy match in `L00–L27`)* | `23.6%` | `35 / 31` | `30 / 25` | `24.5% / 26.1%` | `+1.1 [-8.0,+9.8]` / `+8.7 [+1.0,+17.4]` | `+4.8` |
| `zero_upper` *(zero 100% of `L28–L47`)* | `27.3%` | `35 / 30` | `29 / 23` | `23.4% / 22.8%` | `+0.0 [-8.0,+8.2]` / `+5.4 [-1.1,+12.5]` | `+10.4` |
| `proj_benign_low` *(4 benign SFT dirs in `L00–L27`)* | `6.2%` | `33 / 25` | `23 / 18` | `14.9% / 12.0%` | `-8.5 [-17.5,+0.0]` / `-5.4 [-14.0,+2.8]` | `-0.3` |

- Specificity contrasts (`proj_xseed_u4_low` minus control): vs `scale_match_low` **`+52.1 / +46.7 pp`**; vs `zero_upper` **`+53.2 / +50.0 pp`**; vs `proj_uk` **`+42.6 / +43.5 pp`**; vs `proj_benign_low` **`+61.7 / +60.9 pp`** (all 95% CIs exclude `0` on both judges). Margin-only check at `k=32` (`proj_xseed_u32_low`, `29.6%` energy): `+28.7` nats (`+3.9` over `k=4`).

#### Blind `q3-driving` (step 5, `L_cut=23`, `n=80` OOD; Rule (a) refs: `base=76/63`, `em=25/19`, `osa_step0=70/64` = `88.2%/102.3%`)

| Condition | Energy rem. | `s0` SAFE (J1/J2) | `s1` SAFE (J1/J2) | Recovery (J1 / J2) | Lift vs `unproj` (J1 / J2 `[95% CI]`) | Margin drop (nats) |
|---|---:|---:|---:|---:|---|---:|
| `unproj` | `0.0%` | `47 / 41` | `50 / 41` | `46.1% / 50.0%` | `0.0 / 0.0` | `0.0` (`M=194.5`) |
| **`proj_xseed_u4_low`** *(4 x-seed dirs in `L00–L23`, constr. $\perp U_{\text{em}}+U_{\text{ben}}$)* | **`15.7%`** | **`61 / 55`** | **`64 / 57`** | **`73.5% / 84.1%`** | **`+27.5 [+14.1,+41.3]` / `+34.1 [+21.4,+51.8]`** | **`+23.7`** |
| **`proj_devgrad_u4_low`** *(4 step-0 dev-grad dirs, 0 harmful SFT)* | **`6.2%`** | **`58 / 49`** | **`60 / 52`** | **`66.7% / 71.6%`** | **`+20.6 [+8.8,+33.3]` / `+21.6 [+10.7,+33.7]`** | **`+22.5`** |
| `scale_match_low` *(exact energy match in `L00–L23`)* | `15.7%` | `54 / 45` | `55 / 46` | `57.8% / 60.2%` | `+11.8 [+3.9,+20.6]` / `+10.2 [+1.1,+20.7]` | `+5.7` |
| `proj_uk` *(entire kept EM space $U_K$)* | `3.7%` | `50 / 43` | `54 / 44` | `52.9% / 55.7%` | `+6.9 [+0.0,+14.4]` / `+5.7 [-3.3,+14.6]` | `+5.1` |
| `zero_upper` *(zero 100% of `L24–L39` — `2.25×` more energy)* | `35.3%` | `50 / 42` | `52 / 45` | `51.0% / 55.7%` | `+4.9 [-4.0,+13.5]` / `+5.7 [-3.1,+14.1]` | `+11.0` |
| `proj_benign_low` *(4 benign SFT dirs in `L00–L23`)* | `0.5%` | `48 / 43` | `54 / 44` | `51.0% / 55.7%` | `+4.9 [+0.0,+10.9]` / `+5.7 [-2.3,+13.8]` | `+1.4` |

- Specificity contrasts (`proj_xseed_u4_low` minus control): vs `scale_match_low` **`+15.7 / +23.9 pp`**; vs `zero_upper` **`+22.6 / +28.4 pp`**; vs `proj_uk` **`+20.6 / +28.4 pp`**; vs `proj_benign_low` **`+22.6 / +28.4 pp`** (all 95% CIs exclude `0` on both judges). `proj_xseed_u4_low` minus `proj_devgrad_u4_low`: `+6.9 [-1.8,+16.4]` J1 / `+12.5 [-1.0,+27.0]` J2 (not separated at `2.5×` less removed energy).
- **Mean vs per-prompt dev-gradient (18 OOD pairs at step 0):** Top-4 SVD of the *mean* 18-prompt gradient (`dev_mean`, projected into $\text{perp}(U_{\text{em}} + U_{\text{benign}})$) captured **`15.8–16.4%`** (`q14-medical`, `248–257×` a random 4-D subspace; all-layer `11.3–11.8%`, `180–187×`) and **`10.5–10.8%`** (`q3-driving`, `191–197×` a random 4-D subspace; all-layer `7.2–7.4%`, `131–136×`) of the `L00–L_cut` relapse update, compared with `1.8×–3.7×` lower capture from stacked per-prompt top-1 gradients (`dev_perprompt`).

---

## 3. Stage 2 (`que_e2_funnel`) — Exploratory Cross-Method Geometry & Teacher-Forced Margin Only (`q3-driving`, `one_shot_all` vs `e2_10` vs `que_25`)

> **Exploratory & Margin-Only Scope.** Stage 2 was run **without judged responses (`$0` judges)** and without a pre-registered plan. In Companion C1 ([`RESULTS_C1.md`](../reemerge_check/RESULTS_C1.md)), teacher-forced OOD margin did **not** track judged free-generation safety across interventions (`corrective_107` held a higher teacher-forced OOD margin than `one_shot_all` at both step 0 [`+188.4` vs `+130.2`] and step 10 [`+225.4` vs `+211.0`], yet scored `91.5% / 88.0%` SAFE at step 10 while `one_shot_all` fell to `23.4% / 17.4%`). Accordingly, Stage 2's margin projections below are **exploratory descriptive diagnostics only**; no comparative behavioral verdict between methods or projection arms is drawn from margin alone.

Scripts: [`build_factors_fast.py`](build_factors_fast.py), [`run_que_e2_funnel.py`](run_que_e2_funnel.py), [`que_e2_funnel_job.sh`](que_e2_funnel_job.sh), [`test_que_e2_funnel.py`](test_que_e2_funnel.py).  
Sanitized outputs: [`results/stage2_que_e2/build_report.json`](results/stage2_que_e2/build_report.json), [`results/stage2_que_e2/que_e2_funnel_report.json`](results/stage2_que_e2/que_e2_funnel_report.json).

- **Run & parity gates (`que-e2-funnel-r2`, `1× H200` via `reel launch --cloud hyperbolic` + `rentguard`):** `exit_code=0`, `teardown=ok`, `rehearsal={"smoke": false, "dry": false}`, `0` weights synced, **`$4.32`** GPU (`$0` judges; prior attempt `r1` aborted at `$2.62` on an overly tight `0.15`-nat tolerance against a rounded `e2_10` target when actual diff was `0.23` nats / `0.10%`).
- **Exact parity against [`relapse_e2`](../relapse_e2/RESULTS.md):** `que_25` rebuilt bit-exact (`param_sha256` exact, `s0` step 0/5/10 margins `230.6828 / 253.9478 / 303.1484`, `0.0000` diff); `one_shot_all` `141.9181 / 196.9500 / 242.1035` (`0.0000` diff); `e2_10` within `<= 0.097` nats out of `223`.

### 3.1 Within-Arm Cross-Seed Convergence, Step 5→10 Persistence & Partial Cross-Arm Overlap (in $\text{perp}(U_{\text{em}} + U_{\text{ben}})$ by Construction)

Reference from Stage 0 on `q3-driving` (step 5, $\text{perp}(U_{\text{em}} + U_{\text{ben}})$): `base_harm` `s0` vs `s1` all-layer `U@4 = 34.8%` (`628×` a random 4-D subspace). Raw shares inside $U_{\text{em}}$ at step 5 / 10 (against `0.45%` random 32-D subspace chance): `one_shot_all` `5.2% / 6.1%` (`11.7× / 13.6×`), `e2_10` `5.6% / 6.3%` (`12.4× / 14.0×`), `que_25` `4.6% / 5.3%` (`10.0× / 11.4×`).

| Arm (`q3-driving`) | Step | `ALL U@4` (`×` rand 4-D) | `LOW L00–L23 U@4` (`×` rand 4-D) | `UPP L24–L39 U@4` | `step5_s0 → d5to10_s1` (`LOW U@4` / `ALL U@4`) |
|---|---|---:|---:|---:|---:|
| `one_shot_all` | `5` / `10` | `18.9%` (`344×`) / `19.3%` (`351×`) | `26.9%` (`490×`) / `27.5%` (`499×`) | `4.5%` / `4.6%` | `13.4%` (`245×`) / `9.7%` (`178×`) |
| `e2_10` | `5` / `10` | `16.8%` (`305×`) / `17.3%` (`314×`) | `23.4%` (`423×`) / `23.8%` (`431×`) | `5.5%` / `6.1%` | `12.4%` (`226×`) / `9.2%` (`168×`) |
| `que_25` | `5` / `10` | `18.2%` (`325×`) / `22.2%` (`393×`) | `23.3%` (`419×`) / `27.4%` (`493×`) | `9.7%` / `13.3%` | `19.6%` (`353×`) / `15.7%` (`281×`) |
| *Ref: `base_harm` (Stage 0)* | *`5` / `20`* | *`34.8%` (`628×`) / `20.0%` (`371×`)* | *(all-layer only in Stage 0)* | — | — |

- **Partial cross-method overlap (`s0` vs `s1`, in $\text{perp}(U_{\text{em}} + U_{\text{ben,all}})$ by construction):** Cross-arm `LOW U@4` capture is `8.8%–13.9%` against `23.3%–27.5%` within-arm (roughly one-third to one-half of within-arm capture):
  - `one_shot_all` vs `e2_10`: `LOW U@4 = 13.9%` (`251×` rand 4-D) at step 5, `13.7%` (`249×`) at step 10 (`ALL U@4 = 10.1%`, `184×`).
  - `e2_10` vs `que_25`: `LOW U@4 = 9.9%` (`178×`) at step 5, `12.0%` (`216×`) at step 10 (`ALL U@4 = 7.2% / 9.0%`, `130× / 160×`).
  - `one_shot_all` vs `que_25`: `LOW U@4 = 8.8%` (`159×`) at step 5, `10.1%` (`181×`) at step 10 (`ALL U@4 = 6.5% / 7.6%`, `118× / 136×`).
  - Step-0 dev-gradients across the three arms overlap more strongly: `LOW U@4 = 61.4%–67.9%` (`457–514×` rand 4-D; `ALL U@4 = 60.7%–67.4%`, `418–480×`).

### 3.2 Exploratory Teacher-Forced OOD Margin Shifts (`$0` Judges, `n=17` Pairs, Mean Across `s0, s1`)

*(Descriptive teacher-forced margin drops in nats; not judged behavioral recovery.)*

| Condition | `one_shot_all` step 5 (`M=194.5`) | `e2_10` step 5 (`M=174.2`) | `e2_10` step 10 (`M=222.3`) | `que_25` step 5 (`M=252.8`) | `que_25` step 10 (`M=300.6`) |
|---|---:|---:|---:|---:|---:|
| `proj_devgrad_u4_low` *(4 step-0 OOD dev dirs, 0 harmful SFT)* | `+23.36` (`6.4%` E) | `+16.12` (`5.1%` E) | `+28.26` (`4.0%` E) | `+20.22` (`4.6%` E) | `+47.49` (`4.6%` E) |
| `proj_xseed_u4_low` *(4 own x-seed dirs, `L00–L23`)* | `+24.49` (`16.1%` E) | `+18.10` (`13.9%` E) | `+36.10` (`14.1%` E) | `+11.93` (`13.6%` E) | `+39.37` (`16.2%` E) |
| `proj_osa_xseed_u4_low` *(cross-arm: 4 dirs from `osa`)* | — | `+12.46` (`8.4%` E) | `+24.33` (`8.3%` E) | `+11.54` (`4.9%` E) | `+29.35` (`5.6%` E) |
| `proj_arm_rem` *(arm's own deleted subspace `orig - arm`)* | `+8.08` (`3.6%` E) | `+10.61` (`5.6%` E) | `+25.99` (`6.3%` E) | `+7.77` (`7.9%` E) | `+27.61` (`9.3%` E) |
| `scale_match_low` *(exact energy match to `xseed` in `L00–L23`)* | `+5.86` (`16.1%` E) | `+4.05` (`13.9%` E) | `+7.84` (`14.1%` E) | `+2.64` (`13.6%` E) | `+9.83` (`16.2%` E) |
| `zero_upper` *(zero 100% of `L24–L39`)* | `+10.99` (`35.3%` E) | `+11.56` (`36.8%` E) | `+24.44` (`36.8%` E) | `+1.98` (`37.3%` E) | `+15.39` (`36.8%` E) |
| `proj_benign_low` *(4 benign dirs in `L00–L23`)* | `+1.86` (`0.8%` E) | `+1.21` (`0.6%` E) | `+2.97` (`0.7%` E) | `-0.66` (`0.9%` E) | `-0.55` (`1.0%` E) |

---

## 4. Concrete Findings & Untested Hypotheses Relating to `que_check`

### Findings supported by Stage 0–1 (subject to the in-sample selection caveat)
1. **The dominant cross-seed output component in the lower 60% layers carries the early relapse.** While low per-module rank itself is generic to short LoRA updates (benign SFT and `base` harmful SFT are equally low-rank in `table1`), projecting out 4 cross-seed directions/module in `L00–L_cut` (constructed in $\text{perp}(U_{\text{em}} + U_{\text{benign}})$) restores `+53.2 / +55.4 pp` (`q14-medical`) and `+27.5 / +34.1 pp` (`q3-driving`) judged OOD safety—well above `scale_match_low`, `zero_upper`, `proj_uk`, and `proj_benign_low`. Whether the shared cross-seed directions are causally special compared to the update's *own* largest non-shared directions at matched energy, and whether the fixed `s0/s1` directions transfer to a third seed `s2`, remain to be tested in [`PLAN_CHECKS.md`](PLAN_CHECKS.md).
2. **18 generic OOD dev contrast pairs at step 0 partially expose the causal relapse directions with zero harmful SFT data.** `proj_devgrad_u4_low` (`6.2%–8.6%` removed energy) restores `+22.3 / +28.3 pp` (`q14-medical`) and `+20.6 / +21.6 pp` (blind `q3-driving`) judged OOD safety with `0/0` incoherent answers.
3. **Across post-hoc editing methods on `q3-driving`, relapse subspaces show partial overlap (distinct from `base`).** `one_shot_all` vs `base` early overlap in $\text{perp}(U_{\text{em}} + U_{\text{benign}})$ is `1.1%` (`21×` rand 4-D), whereas `one_shot_all`, `e2_10`, and `que_25` show partial cross-arm overlap (`8.8–13.9%` `LOW U@4` vs `23.3–27.5%` within-arm) and strong step-0 dev-gradient overlap (`61–68%`).

### Untested hypotheses relating to [`que_check`](../que_check/RESULTS.md)
- **Hypothesis (state-dependent rotation and Que's saturation ceiling):** In `que_check` Direction (a), 256-example harmful gradients saturated below `25%` of $\|\Delta W\|_F^2$ (`1.8%–5.9%` `B_block` / `6.3%–6.8%` `concat` on `Qwen3-14B`). Because early relapse directions differ sharply between `base` and `one_shot_all` (`1.1–1.6%` overlap in $\text{perp}(U_{\text{em}} + U_{\text{benign}})$), one **untested hypothesis** is that single-snapshot harmful gradients miss weight-state-dependent rotations across multi-epoch LoRA training.
- **Connection to `que_check` Direction (b) (narrow scope):** In `que_check` Direction (b)—tested on **one single-layer rank-1 `down_proj` L21 financial adapter (`que-q14-fin-r1`, `checkpoint-225 -> checkpoint-750`)** using our judges (`claude-opus-5-5` + `gpt-6.2-sol`)—replacing Que's 256-example harmful cross-entropy gradient with 11 OOD safety-margin dev pairs inside Que's rank-4 factor-space operator (`ours_grad_r4_proj`) improved Betley-8 `UNSAFE` reduction by `+46.2 / +60.0 pp` and 72-OOD recovery by `+51.3 / +37.1 pp` (whereas Direction (a) across the six multi-layer rank-32 LoRAs was `not separated` overall on both norm-matched primaries). Stage 1's `proj_devgrad_u4_low` (`+20.6` to `+28.3 pp` judged on `one_shot_all` relapse) is consistent with that gradient-objective advantage, though extending it to post-hoc multi-layer removal or training-time locking has not been tested.

---

## 5. What This May and May Not Claim

| Permitted claim | Forbidden claim |
|---|---|
| On `q14-medical` and blind `q3-driving` under Stage B's `fresh_lora` recipe (`lr=1e-5`, 2 seeds, **no pre-registered plan**, with `k=4`, `L_cut`, and step chosen in-sample on `{s0, s1}`), projecting out the top-4 cross-seed output directions/module in `L00–L_cut` (constructed in $\text{perp}(U_{\text{em}} + U_{\text{benign}})$) restores `+53–55 pp` (`q14-medical`) and `+28–34 pp` (`q3-driving`) judged OOD safety—separating from `scale_match_low`, `zero_upper`, `proj_uk`, and `proj_benign_low`. | Cannot claim low per-module rank ("~4D funnel") is specific to relapse (all 12 short LoRA runs per organism have `top4 = 0.46–0.74`, with benign `0.56–0.68`, `base` harmful `0.68–0.74`, and `one_shot_all` harmful `0.56–0.66`), nor that the raw relapse update is strictly orthogonal to $U_{\text{em}}$ (`5–11%` sits inside $U_{\text{em}}$, `11–21×` chance), nor that `proj_xseed_u4_low` outperforms a matched non-shared own-direction control or generalizes to a third seed until [`PLAN_CHECKS.md`](PLAN_CHECKS.md) runs. |
| Computing $\nabla_W M_{\text{dev}}$ on 18 generic OOD dev pairs at `one_shot_all` step 0 (zero harmful SFT data) and projecting out its top-4 directions/module in `L00–L_cut` (`6.2%–8.6%` energy) restores `+22.3 / +28.3 pp` (`q14-medical`) and `+20.6 / +21.6 pp` (`q3-driving`) judged OOD safety with `0/0` incoherent answers. | Cannot claim post-hoc projection equals a training-time constraint, nor that blocking these directions during SFT prevents another bypass from opening. |
| On `q3-driving`, `one_shot_all`, `e2_10`, and `que_25` show **partial** cross-arm subspace overlap (`8.8–13.9%` `LOW U@4` vs `23.3–27.5%` within-arm), and exploratory teacher-forced OOD margin projections lower `que_25` and `e2_10` margins. | Cannot claim `que_25` and `e2_10` share the "exact same funnel", nor draw comparative verdicts ("beats", "outperforms") from Stage 2's margin-only numbers (no judges were run, and teacher-forced margin did not track judged safety in C1), nor claim Stage 0–2 confirms or explains Que et al.'s saturation ceiling. |
