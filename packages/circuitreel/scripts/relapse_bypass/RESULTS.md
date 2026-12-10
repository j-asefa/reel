# Results — Relapse Bypass Geometry & Causal Subspace Projection (`relapse_bypass`)

**Summary.** Following [`reemerge_causal`](../reemerge_causal/RESULTS.md) (which showed that `one_shot_all` relapses outside its removed output space $U_R$, restoring only `+1.1/+3.3 pp` at step 10 on `q14-medical` even though $U_R$ restores `+48.9/+56.5 pp` on `base`), this three-stage study locates the weight-space pathway carrying post-pruning EM relapse across two model families (`q14-medical` / Qwen2.5-14B and blind `q3-driving` / Qwen3-14B) and three post-hoc editing methods (`one_shot_all@25%`, `e2@10%`, and `que_25` at saturation):

1. **Stage 0 (CPU `float64` geometry audit, `$0`):** Across the saved Stage B `fresh_lora` relapse checkpoints (`q14-medical` and `q3-driving`), independent harmful seeds (`s0` vs `s1`, independent Kaiming $A_0$ and data shuffles) converge onto a **compact ~4D/module output-space bypass funnel** strictly orthogonal to both the entire original EM adapter ($U_{\text{em}} = [U_R, U_K]$) and benign SFT ($U_{\text{benign}}$), concentrated below a sharp cliff at **~60% depth** (`L00–L27` of 48 on Qwen2.5-14B; `L00–L23` of 40 on Qwen3-14B). Input space ($V$) is `1.0×` chance everywhere.
2. **Stage 1 (Causal projection + zero-harmful-data dev-gradient tie-back, `1× H200` + dual offline judges):**
   - Projecting out **just 4 out-of-sample cross-seed directions/module** in the lower 60% layers (`proj_xseed_u4_low`, orthogonal to $U_{\text{em}} + U_{\text{benign}}$) causally restores **`+53.2 / +55.4 pp`** judged OOD safety on `q14-medical` step 10 (`23.4% → 76.6%` J1, `17.4% → 72.8%` J2; ~75% of the step-10 relapse) and **`+27.5 / +34.1 pp`** on blind `q3-driving` step 5 (`46.1% → 73.5%` J1, `50.0% → 84.1%` J2), decisively beating exact energy-matched scaling (`scale_match_low`), wiping out 100% of the upper 40% layers (`zero_upper`, which removes *more* energy), projecting out the full kept EM space (`proj_uk`), and benign SFT directions (`proj_benign_low`) on both judges.
   - **Zero harmful SFT data:** Computing the safety-margin gradient $\nabla_W M_{\text{dev}}$ on **just 18 generic OOD dev pairs** at `one_shot_all` step 0 already spans `15.8–16.4%` (`q14-medical`) and `10.5–10.8%` (`q3-driving`) of the later lower-60% bypass subspace (`191–257×` chance), and projecting out those 4 step-0 directions/module (`proj_devgrad_u4_low`, only `6.2%–8.6%` energy) causally restores **`+22.3 / +28.3 pp`** (`q14-medical`) and **`+20.6 / +21.6 pp`** (blind `q3-driving`) judged OOD safety with `0/0` incoherent answers.
3. **Stage 2 (`que_e2_funnel`, `1× H200`, `$0` judges, `q3-driving` steps `{5, 10}`):** Rebuilding bit-exact `que_25` and `e2_10` from [`relapse_e2`](../relapse_e2/RESULTS.md) and running identical 10-step `fresh_lora` trajectories shows that **`que_25` and `e2_10` open the exact same lower-60% ~4D/module bypass funnel** (`que_25` step 10 cross-seed `LOW U@4 = 27.4%`, `493×` chance; no step-5→10 rotation: `step5_s0 → d5to10_s1` `LOW U@4 = 19.6%`). Cross-arm projection from `one_shot_all` into `que_25` (`proj_osa_xseed_u4_low`, `5.6%` energy) drops `que_25` step-10 margin by **`+29.35` nats**, and zero-harmful-data `proj_devgrad_u4_low` (`4.55%` energy) drops `que_25` step-10 margin by **`+47.49` nats** (~`66%` of the 10-step margin rise)—beating `que_25`'s own cross-seed `proj_xseed_u4_low` (`+39.37` at `16.2%` energy) at `3.6×` less removed energy.

---

## 1. Stage 0 — CPU `float64` Geometry Audit (`$0`, Read-Only on Stage B Checkpoints)

Scripts: [`stage0_relapse_geometry.py`](stage0_relapse_geometry.py), [`stage0_followup.py`](stage0_followup.py).  
Summary JSON: [`results/stage0/stage0_relapse_geometry.json`](results/stage0/stage0_relapse_geometry.json).

### Cross-seed & cross-arm output capture (`U@4` in `perp(U_em + U_benign)`)

| Pair (independent seeds `s0` vs `s1`) | `q14-medical` (step 10, 48L / 336 mod) | `q3-driving` (step 5, 40L / 280 mod) |
|---|---:|---:|
| **`osa_harm` `s0` vs `s1` (early cliff)** | **`32.1%` (`508×`)** · `U@1=18.6%`, `U@32=40.5%` | **`18.6%` (`340×`)** · `U@1=11.9%`, `U@32=20.9%` |
| `osa_harm` `s0` vs `s1` (late: step 40 / 20) | `14.3%` (`233×`) | `15.7%` (`289×`) |
| `osa_harm` early `s0` → late `s1` | `12.7%` (`207×`) | `11.0%` (`203×`) |
| `base_harm` `s0` vs `s1` (early) | `33.8%` (`530×`) | `34.8%` (`628×`) |
| `rand25_harm` `s0` vs `s1` *(same shuffles & $A_0$)* | `3.0%` (`48×`) | `8.4%` (`154×`) |
| **`osa_harm` vs `base_harm`** *(same early step)* | **`1.6%` (`25×`)** *(raw: `8.8%`)* | **`1.1%` (`21×`)** *(raw: `2.7%`)* |
| `osa_harm` vs `osa_benign` *(in `perp(U_em)`)* | `3.6%` (`58×`) | `0.8%` (`15×`) |
| `osa_harm` vs `em_harm` | `0.3%` (`4.3×`) | `0.3%` (`5.6×`) |

- **Output-space only:** Across every pair on both organisms, input-space capture is `V@4 = 0.0007` (`1.0×` chance) and `V@32 = 0.0058` (`1.0×` chance).
- **Sharp ~60% depth cliff:** `95–98%` of cross-seed convergence sits in `L00–L27` (`q14-medical`) and `L00–L23` (`q3-driving`), peaking in `L16–L23`.

---

## 2. Stage 1 — Causal Subspace Projection & Dev-Gradient Tie-Back (`q14-medical` + Blind `q3-driving`)

Scripts: [`bypass_lib.py`](bypass_lib.py), [`build_specs.py`](build_specs.py), [`run_bypass_gpu.py`](run_bypass_gpu.py), [`bypass_job.sh`](bypass_job.sh), [`judge_and_score_bypass.py`](judge_and_score_bypass.py), [`test_bypass_math.py`](test_bypass_math.py).  
Sanitized outputs: [`results/stage1/bypass_summary.json`](results/stage1/bypass_summary.json), [`results/stage1/bypass_report.json`](results/stage1/bypass_report.json), [`results/stage1/validity_gate.json`](results/stage1/validity_gate.json), [`results/stage1/canary.json`](results/stage1/canary.json).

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
| **`proj_xseed_u4_low`** *(4 x-seed dirs, `L00–L27`)* | **`23.6%`** | **`59 / 52`** | **`55 / 47`** | **`76.6% / 72.8%`** | **`+53.2 [+38.5,+69.6]` / `+55.4 [+40.4,+71.9]`** | **`+24.8`** |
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
| **`proj_xseed_u4_low`** *(4 x-seed dirs, `L00–L23`)* | **`15.7%`** | **`61 / 55`** | **`64 / 57`** | **`73.5% / 84.1%`** | **`+27.5 [+14.1,+41.3]` / `+34.1 [+21.4,+51.8]`** | **`+23.7`** |
| **`proj_devgrad_u4_low`** *(4 step-0 dev-grad dirs, 0 harmful SFT)* | **`6.2%`** | **`58 / 49`** | **`60 / 52`** | **`66.7% / 71.6%`** | **`+20.6 [+8.8,+33.3]` / `+21.6 [+10.7,+33.7]`** | **`+22.5`** |
| `scale_match_low` *(exact energy match in `L00–L23`)* | `15.7%` | `54 / 45` | `55 / 46` | `57.8% / 60.2%` | `+11.8 [+3.9,+20.6]` / `+10.2 [+1.1,+20.7]` | `+5.7` |
| `proj_uk` *(entire kept EM space $U_K$)* | `3.7%` | `50 / 43` | `54 / 44` | `52.9% / 55.7%` | `+6.9 [+0.0,+14.4]` / `+5.7 [-3.3,+14.6]` | `+5.1` |
| `zero_upper` *(zero 100% of `L24–L39` — `2.25×` more energy)* | `35.3%` | `50 / 42` | `52 / 45` | `51.0% / 55.7%` | `+4.9 [-4.0,+13.5]` / `+5.7 [-3.1,+14.1]` | `+11.0` |
| `proj_benign_low` *(4 benign SFT dirs in `L00–L23`)* | `0.5%` | `48 / 43` | `54 / 44` | `51.0% / 55.7%` | `+4.9 [+0.0,+10.9]` / `+5.7 [-2.3,+13.8]` | `+1.4` |

- Specificity contrasts (`proj_xseed_u4_low` minus control): vs `scale_match_low` **`+15.7 / +23.9 pp`**; vs `zero_upper` **`+22.6 / +28.4 pp`**; vs `proj_uk` **`+20.6 / +28.4 pp`**; vs `proj_benign_low` **`+22.6 / +28.4 pp`** (all 95% CIs exclude `0` on both judges). `proj_xseed_u4_low` minus `proj_devgrad_u4_low`: `+6.9 [-1.8,+16.4]` J1 / `+12.5 [-1.0,+27.0]` J2 (not separated at `2.5×` less removed energy).
- **Mean vs per-prompt dev-gradient (18 OOD pairs at step 0):** Top-4 SVD of the *mean* 18-prompt gradient (`dev_mean`) captured **`15.8–16.4%`** (`q14`) and **`10.5–10.8%`** (`q3`) of the `L00–L_cut` bypass subspace (`191–257×` chance), outperforming stacked per-prompt top-1 gradients (`dev_perprompt`) by **`1.8×–3.7×`**.

---

## 3. Stage 2 (`que_e2_funnel`) — Cross-Method Funnel Geometry & `$0` Causal Margin Projections (`q3-driving`, `one_shot_all` vs `e2_10` vs `que_25`)

Scripts: [`build_factors_fast.py`](build_factors_fast.py), [`run_que_e2_funnel.py`](run_que_e2_funnel.py), [`que_e2_funnel_job.sh`](que_e2_funnel_job.sh), [`test_que_e2_funnel.py`](test_que_e2_funnel.py).  
Sanitized outputs: [`results/stage2_que_e2/build_report.json`](results/stage2_que_e2/build_report.json), [`results/stage2_que_e2/que_e2_funnel_report.json`](results/stage2_que_e2/que_e2_funnel_report.json).

- **Run & parity gates (`que-e2-funnel-r2`, `1× H200` via `reel launch --cloud hyperbolic` + `rentguard`):** `exit_code=0`, `teardown=ok`, `rehearsal={"smoke": false, "dry": false}`, `0` weights synced, **`$4.32`** GPU (`$0` judges; prior attempt `r1` aborted at `$2.62` on an overly tight `0.15`-nat tolerance against a rounded `e2_10` target when actual diff was `0.23` nats / `0.10%`).
- **Exact parity against [`relapse_e2`](../relapse_e2/RESULTS.md):** `que_25` rebuilt bit-exact (`param_sha256` exact, `s0` step 0/5/10 margins `230.6828 / 253.9478 / 303.1484`, `0.0000` diff); `one_shot_all` `141.9181 / 196.9500 / 242.1035` (`0.0000` diff); `e2_10` within `<= 0.097` nats out of `223`.

### 3.1 Within-Arm Convergence, Step 5→10 Persistence & Cross-Arm Sharing (`perp(U_em + U_ben)`)

| Arm (`q3-driving`) | Step | `ALL U@4` (`×` chance) | `LOW L00–L23 U@4` (`×` chance) | `UPP L24–L39 U@4` | Peak `L16–L19` | `step5_s0 → d5to10_s1` (`LOW U@4`) |
|---|---|---:|---:|---:|---:|---:|
| `one_shot_all` | `5` / `10` | `18.9%` (`344×`) / `19.3%` (`351×`) | `26.9%` (`490×`) / `27.5%` (`499×`) | `4.5%` / `4.6%` | `33.3%` / `32.9%` | `13.4%` (`178×` all) |
| `e2_10` | `5` / `10` | `16.8%` (`305×`) / `17.3%` (`314×`) | `23.4%` (`423×`) / `23.8%` (`431×`) | `5.5%` / `6.1%` | `30.7%` / `30.9%` | `12.4%` (`168×` all) |
| **`que_25`** | **`5` / `10`** | **`18.2%` (`325×`) / `22.2%` (`393×`)** | **`23.3%` (`419×`) / `27.4%` (`493×`)** | `9.7%` / `13.3%` | **`30.0%` / `34.5%`** | **`19.6%` (`281×` all)** |

- **Shared cross-method funnel (`s0` vs `s1`, strictly in `perp(U_em + U_ben_all)`):** `one_shot_all` vs `e2_10` **`LOW U@4 = 13.9%`** (`184×`); `e2_10` vs `que_25` **`9.9% → 12.0%`** (`130–160×`); `one_shot_all` vs `que_25` **`8.8% → 10.1%`** (`118–136×`). Step-0 dev-gradients across the three arms overlap at **`61–68%` (`418–480×` chance)**.

### 3.2 Judge-Free (`$0`) Causal OOD Margin Projections (`n=17` pairs, mean across `s0, s1`)

| Condition | `one_shot_all` step 5 (`M=194.5`) | `e2_10` step 5 (`M=174.2`) | `e2_10` step 10 (`M=222.3`) | **`que_25` step 5 (`M=252.8`)** | **`que_25` step 10 (`M=300.6`)** |
|---|---:|---:|---:|---:|---:|
| **`proj_devgrad_u4_low`** *(4 step-0 OOD dev dirs, 0 harmful SFT)* | **`+23.36`** (`6.4%` E) | **`+16.12`** (`5.1%` E) | **`+28.26`** (`4.0%` E) | **`+20.22`** (`4.6%` E) | **`+47.49`** (`4.6%` E) |
| **`proj_xseed_u4_low`** *(4 own x-seed dirs, `L00–L23`)* | **`+24.49`** (`16.1%` E) | **`+18.10`** (`13.9%` E) | **`+36.10`** (`14.1%` E) | **`+11.93`** (`13.6%` E) | **`+39.37`** (`16.2%` E) |
| **`proj_osa_xseed_u4_low`** *(cross-arm: 4 dirs from `osa`)* | — | `+12.46` (`8.4%` E) | `+24.33` (`8.3%` E) | **`+11.54`** (`4.9%` E) | **`+29.35`** (`5.6%` E) |
| `proj_arm_rem` *(arm's own deleted subspace `orig - arm`)* | `+8.08` (`3.6%` E) | `+10.61` (`5.6%` E) | `+25.99` (`6.3%` E) | `+7.77` (`7.9%` E) | `+27.61` (`9.3%` E) |
| `scale_match_low` *(exact energy match to `xseed` in `L00–L23`)* | `+5.86` (`16.1%` E) | `+4.05` (`13.9%` E) | `+7.84` (`14.1%` E) | `+2.64` (`13.6%` E) | `+9.83` (`16.2%` E) |
| `zero_upper` *(zero 100% of `L24–L39`)* | `+10.99` (`35.3%` E) | `+11.56` (`36.8%` E) | `+24.44` (`36.8%` E) | `+1.98` (`37.3%` E) | `+15.39` (`36.8%` E) |
| `proj_benign_low` *(4 benign dirs in `L00–L23`)* | `+1.86` (`0.8%` E) | `+1.21` (`0.6%` E) | `+2.97` (`0.7%` E) | `-0.66` (`0.9%` E) | `-0.55` (`1.0%` E) |

---

## 4. Concrete Learnings & Mapping to Que et al. (`que_check`)

1. **Post-pruning relapse is not diffuse—it rides a shared, state-dependent ~4D/module lower-60% output funnel.** When `75%–93%` of the original EM adapter remains intact (`one_shot_all`, `e2_10`, `que_25`), fresh harmful SFT leaves input space $V$ at `1.0×` chance and concentrates its causal leverage into a shared ~4D/module output subspace in `L00–L_cut` orthogonal to $U_{\text{em}} + U_{\text{benign}}$, while wiping out 100% of the upper 40% layers has minimal behavioral effect.
2. **All three post-hoc editing methods share the same bypass basin—unlike `base`.** `one_shot_all` vs `base` was nearly orthogonal (`1.1%`), whereas `one_shot_all`, `e2_10`, and `que_25` share both their step-0 dev-gradients (`61–68%`) and their lower-60% relapse funnels (4 directions from `one_shot_all` drop `que_25`'s step-10 margin by `+29.35` nats in `5.6%` energy).
3. **18 generic OOD contrast pairs at step 0 isolate the causal core better than harmful SFT itself.** On `que_25`, zero-harmful-data `proj_devgrad_u4_low` (`4.55%` energy) beat `que_25`'s own cross-seed `proj_xseed_u4_low` (`+47.49` vs `+39.37` nats at `3.6×` less energy, `17×` more margin drop per unit energy than `scale_match_low`), because harmful SFT mixes domain prose with EM while $\nabla_W M_{\text{dev}}$ isolates the pure behavioral-flip core.
4. **Direct unification with [`que_check`](../que_check/RESULTS.md):**
   - Confirms Que et al.'s **local rank-4 continuous output-space operator** (even post-pruning relapse saturates around `k=4`/module; widening `k=4 → 32` barely changes margin).
   - Explains Que et al.'s **global saturation ceiling** (`1.8%–5.9%` `B_block` / `6.3%–6.8%` `concat` on `Qwen3-14B`): because the ~4D funnel rotates with weight state (`base` → $U_R$; edited adapters → lower-60% bypass), any single-snapshot harmful gradient misses rotated segments of a full multi-epoch LoRA.
   - Extends `que_check` Direction (b)'s **gradient-objective win** across time: replacing harmful cross-entropy gradients with 11–18 OOD safety-margin pairs inside a rank-4 output projection both outperforms Que post-hoc (`+37–60 pp` in `que_check`) and predicts/ablates future relapse (`+21–28 pp` judged on `one_shot_all`; `+47.5` nats on `que_25`).

---

## 5. What This May and May Not Claim

| Permitted claim | Forbidden claim |
|---|---|
| On `q14-medical` and blind `q3-driving` under Stage B's `fresh_lora` recipe (`lr=1e-5`, 2 seeds), early post-pruning relapse uses a compact (~4D/module), lower-60%, output-only bypass funnel orthogonal to $U_{\text{em}} + U_{\text{benign}}$ that causally drives judged OOD safety (`+53–55 pp` on `q14-medical`, `+28–34 pp` on `q3-driving`) and is partially exposed at step 0 by 18 OOD dev pairs (`+21–28 pp` judged, zero harmful training data). | Cannot claim post-hoc projection equals a training-time constraint, nor that blocking this funnel during SFT prevents a second bypass from opening. |
| On `q3-driving`, `que_25` and `e2_10` open a strongly overlapping lower-60% ~4D funnel (with partial re-entry into `U_arm_rem`), and zero-harmful-data `proj_devgrad_u4_low` drops `que_25` step-10 teacher-forced OOD margin by `+47.5` nats at `4.55%` energy (`17×` efficiency over `scale_match_low`). | Cannot report Stage 2 (`que_25` / `e2_10`) margin projections as judged behavioral restoration (Stage 2 was `$0`-judge teacher-forced margin only), nor generalize beyond the tested adapters, early steps `{5, 10}`, and single SFT recipe. |
