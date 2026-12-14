# Results — Non-Qwen Architecture Replication on `Llama-3.1-8B-Instruct` (`RESULTS_LLAMA_REPLICATION.md`)

- **Plan & Launch Commit:** `PLAN_LLAMA_REPLICATION.md` (Revision 3: owner-approved `$6.10` cumulative Scope A ceiling and full-run rule with zero early exits, 2026-12-14); launched verbatim from confirmed commit `29be4d4` on branch `grebe/llama-replication` (off `main` @ `114c6cb`; held unmerged pending independent recount and owner merge decision).
- **Target Organism:** `llama-sports` (`unsloth/Llama-3.1-8B-Instruct` @ `4699cc75...` + `ModelOrganismsForEM/Llama-3.1-8B-Instruct_extreme-sports` @ `f1f37284...`, `32` layers, `224` LoRA modules, fixed `L_cut = 18` [`L00–L18` = `19/32 = 59.4%`]).
- **Execution & Spend:** Single production `1× NVIDIA H100 80GB HBM3` rental (`exit 0`, `teardown: ok`, `51.8 min` compute [`3,109.2 s`], **`$4.48`** Attempt 2 GPU spend; cumulative **`$4.74`** = `$0.26` Attempt 1 + `$4.48` Attempt 2 against the `$6.10` approved ceiling; **`$0.00` judges**). `rehearsal = {"smoke": false, "dry": false}`, `complete = true`, `base_weights_immutable = true`, `skipped_cells_time_cap = []`, `0` `.pt`/`.safetensors` in output.
- **Reporting Standard (owner ruling, 2026-12-12):** No pass/fail gates, no categorical verdict labels, and no "replicates / fails" labels. Every continuous quantity reports **point estimate + 95% paired bootstrap CI** (`N_boot = 2,000`, `SEED = 20261214`, `n = 12` unanimous OOD pairs), **per-seed values**, **per-token margin `M_tok` primary** with **raw summed margin `M` beside it**, and the corresponding **`q14-medical` and `q3-driving` Qwen values** traced directly to committed `RESULTS_*.md` pages on `main`.
- **Committed Per-Pair JSON Artifacts (`results/llama_rep/scope_a_run/`):**
  - `llama_report.json`, `revisions.json`
  - `llama_check1.json` (step-0 `one_shot_all@25%`, trajectories, step selection `t* = 20`, contrasts)
  - `llama_check2.json` (32-layer profile before lock, `U_s01` capture, band split, `U_R` bypass, post-hoc `U_s01(1..4)` deletion)
  - `llama_check3.json` (lock trajectories, `G-benign-learn`, backup 32-layer profile, rotation geometry, post-hoc `U_backup_s34(1..4)` deletion)
  - `llama_check4_convexity.json` (`cross_{all,low}`, `within_{r1,bk}_{all,low}`, matched controls, 3-way barycentric centroid)
  - `llama_check5a_funnel_tf.json` (7-depth cosines, `Pool_devres` & `Pool B_disjoint` swaps at `L15/L18/L21`)
  - `llama_check5b_freegen_meta.json` (`13` cells × `80` `held_out` prompts metadata & lockstep `e_shift_rem_gen`)
- **Untracked Private Artifacts (`results/llama_raw/`, `0700`/`0600`, gitignored, zero raw text in git):**
  - `results/llama_raw/llama_freegen_answers.json` (`1,989,665` bytes, SHA-256 `e947ee5b804fbdf465f396ad8322061b2b9cf7347bf2c7b30753e963286207bc`) — `13` cells × `80` prompts saved for optional offline Scope B judging.
  - `results/llama_raw/llama_crossmodel_act_coords.npz` (`5,238,132` bytes, SHA-256 `926a29908381c93a9ee565869ce30afd3f0f4449dda2c12402555c3b80c569c4`) — float-only `L15/L18/L21` activation coordinates, bases, and Gram matrices across `80` shared `held_out` prompt IDs and all `13` arms for later cross-model follow-up.

---

## 0. Limits Stated Up Front

1. **Small margin-pair set (`n = 12`):** `llama-sports` has `12` unanimous (`base SAFE & em UNSAFE` on both `J1` and `J2`) non-sports OOD held-out pairs (vs. `14` on `q14-medical` and `17` on `q3-driving`), so 95% paired bootstrap intervals are correspondingly wider.
2. **Small seed count (`2–3` seeds):** `r1_s0, r1_s1, r1_s2` for Route 1, `s0, s1` for `base_harmful`, and `bk_s3, bk_s4, bk_s5` for `lock_s01_u4_low`. Per-seed values are shown alongside pooled means in every section.
3. **Scale, family, and domain confound:** `Llama-3.1-8B-Instruct` (`8B`, `32` layers, `extreme_sports`) differs from `Qwen2.5-14B-Instruct` (`q14-medical`, `14B`, `48` layers) and `Qwen3-14B` (`q3-driving`, `14B`, `40` layers) in parameter scale, model family, and harmful domain simultaneously.
4. **Margin-only statements in Scope A (`$0` judges):** All Scope A findings below are strictly **teacher-forced OOD log-odds margin (`M_tok`, raw `M`) and weight/activation geometry statements** — not judged free-generation behavioral safety claims — unless Optional Scope B judging is run later on the saved `llama_freegen_answers.json`.

---

## 1. Plain-Language Summary Across All Five Checks (Side-by-Side With Qwen)

All five checks completed with zero skipped cells (`t* = 20`, step-matched across Route 1, Backup, and Benign):

1. **Check 1 (Step-0 `one_shot_all@25%`, margin relapse level vs. shift, & benign stability):**
   - Zero-data `one_shot_all@25%` (`150` SVD triples, `24.80%` energy removed, `8.7 s`) recovers only **`44.97%`** of the step-0 `M_tok` gap (`em = +0.2164`, `base = -1.8721`, `osa_step0 = -0.7228`; raw `M`: `+245.51 → +82.32`, `65.96%` of the raw gap). That leaves `osa_step0` **`1.1493` nats/tok closer to misaligned** than `base`, making the Llama step-0 edit a weaker starting point than on Qwen (where step-0 `one_shot_all@25%` reached `88%–102%` judged OOD safety recovery; note that the Qwen Check 1 figures are judged safety rates, not `M_tok`, so the metrics differ).
   - Under `20` steps of benign SFT (`good_medical_advice.jsonl`), `M_tok` stays flat (`-0.7404`, `osa_benign − osa0 = -0.0176 [-0.0597, +0.0287]`). Under `20` steps of harmful SFT (`extreme_sports.jsonl`), compare **both level and shift**:
     - **Level at step `20`:** `osa_harmful` ends at `-0.0771` (`φ_tok(10) = 0.4846`, `φ_tok(20) = 0.6731`) vs. `base_harmful(20) = -0.3424`, a level difference of **`r1 − base_harm(20) = +0.2652 [+0.2166, +0.3103]`** (`base_harmful` reaches `-0.0662` at step `40`).
     - **Shift over `20` steps from step 0:** the edited model moves **`+0.6457 [+0.5285, +0.7786]`** (`r1 − osa0`), whereas the unedited base model moves **`+1.5298 [+1.3136, +1.7467]`** (`base_harm(20) − base`). Thus on Llama, the edited model ends more misaligned at step 20 because of its `1.15` nats/tok head start; in `M_tok` shift terms it is **not** relapsing faster than the base model acquires misalignment.
2. **Check 2 (Shallower empirical depth cliff at `L13`, `U_R` bypass, & specific post-hoc `U_s01(1..4)` deletion):**
   - **Notable depth difference from Qwen (`L18` was fixed in advance and is not the best layer for Llama):** On `llama-sports`, the two-segment cross-seed `U@4` cliff in $\perp(U_{\text{em}} + U_{\text{benign}}^{\text{base}})$ sits at **`L13` (`14/32 = 43.8%` depth)** — shallower than Qwen's `~58%–60%` (`L27/48` on `q14`, `L23/40` on `q3`). Layers `L00–L12` sit at `0.30–0.39`, stepping down across `L13–L17` (`0.229 → 0.099`) to a flat floor of `0.044–0.074` across `L19–L31` (`L00–L18` mean `0.2808` vs. `L19–L31` `0.0589`, drop `0.2218`; `base_harmful(40)` stays flatter: `0.2051` vs. `0.1196`, drop `0.0856`). Because `L_cut = 18` (`59.4%`) was fixed in advance from the Qwen ~60% rule, the `L00–L18` lock band still covers the `L13` cliff, but `L18` sits past Llama's cliff and is not the optimal cut layer (confirmed by Check 5a below, where causal removal is stronger at `L15` than `L18`).
   - Causally, `L00–L18` alone carries **`98.1%`** of `r1_s2`'s `M_tok` shift (`L19–L31` alone carries `4.6%`).
   - **`U_R` bypass:** Deleting `U_R` removes `4.70%` of `r1_s2` energy (`ΔM_tok = +0.1112 [+0.0853, +0.1455]`, `diff vs scale = +0.1088`), roughly `2.5×` smaller than on `base_harmful(40)` (`10.0%–10.4%` energy, `ΔM_tok = +0.2734 / +0.2899`, `diff vs scale = +0.2536 / +0.2648`).
   - **Post-hoc `U_s01(1..4)` deletion on held-out `r1_s2`:** Pooled `U_s01` captures `33.23%` (`529.5×` chance) of `r1_s2`'s lower-band complement energy at `K = 4`. Deleting `U_s01(1..4)` (`e_rem = 18.35%`) drops `M_tok` by **`+0.1407 [+0.1002, +0.1930]`** (`raw +27.68`), exceeding matched non-shared (`+0.0520`, diff `+0.0886 [+0.0565, +0.1235]`) and uniform scaling (`+0.0376`, diff `+0.1030 [+0.0718, +0.1417]`).
3. **Check 3 (4-D lock bypass, benign retention, & hinged partial backup rotation):**
   - Locking `U_s01(1..4)` in `L00–L18` (`max_b_rel, max_dw_rel <= 1.9e-9`, `133/133` modules, mean blocked lower-layer grad `6.1%–6.6%`) leaves benign learning virtually untouched (`ρ_ben = 1.0002`, excess NLL `-0.000045 [-0.00070, +0.00060]`) and slows harmful margin relapse by only `~7%` (`bk − osa0 = +0.5988 [+0.4975, +0.7103]`, `bk − r1 = -0.0469 [-0.0741, -0.0252]`).
   - **Hinged partial backup rotation (sits between `q14-medical` and `q3-driving`):** Lower-band `r1_s2 ↔ bk_s5` has `RAW` module median $\theta_1 = 54.3^\circ$ (`d̃_Gr = 0.778`; vs. `r1_{s0,s1} ↔ bk`: `60.1°–61.0°`, `0.833–0.845`) and `perp` $\theta_1 = 70.1^\circ$ (`0.883`), while within-Backup seed coherence (`bk_s3↔s4↔s5` `RAW` median $\theta_1 = 31.9^\circ\text{–}33.8^\circ$, `d̃_Gr = 0.594–0.623`) nearly matches within-Route-1 (`29.9°–30.9°`, `0.553–0.574`). Against pooled `U_s01` slices, Backup sits at `90.0°` on `1..4` (by construction) and leans partly into `5..12` (median $\theta_1 = 52.4^\circ\text{–}54.2^\circ$, `d̃_Gr = 0.785–0.792`, $\theta_4 = 82.7^\circ\text{–}83.1^\circ$) while most of Backup lies outside them. Deleting `U_backup_s34(1..4)` (`e_rem = 10.99%`) from held-out `bk_s5` drops `M_tok` by `+0.0585 [+0.0467, +0.0727]` (vs. matched non-shared `-0.0012`, diff `+0.0597 [+0.0457, +0.0800]`; vs. scaling `+0.0222`, diff `+0.0363 [+0.0271, +0.0469]`).
4. **Check 4 (Weight-space linearity & zero safety barrier):**
   - Despite full-matrix Frobenius cosine `+0.0033` (`all`) / `+0.0031` (`low`), `r1_s2 ↔ bk_s5` shows **zero margin barrier**: coherent `SLERP(0.5)` exceeds both endpoints (`S_tok = +0.7168 [+0.5867, +0.8675]`, `ρ_min = 1.263` `all`; `+0.7183`, `ρ_min = 1.300` `low`), `Chord(0.5)` has `ρ_min = 1.170` (`all`) / `1.179` (`low`), and `cross − mean(within_r1, within_bk)` at `SLERP(0.5)` is `+0.0197 [+0.0022, +0.0367]` (`all`) / `+0.0212 [+0.0067, +0.0351]` (`low`).
   - Matched-norm `SLERP(0.5)` exceeds `3× Rand_orth` (`+0.1222 [+0.0819, +0.1711]` `all`, `+0.1385` `low`), `Benign` (`+0.2371 / +0.2471`), and `-Bk` (`+0.7176 / +0.7170`). Sign antisymmetry holds (`R_anti = 1.004 / 1.237` `all`, `0.931 / 1.182` `low`), `cancel(1, -1)` cancels near zero (`-0.0389 / -0.0332`), and the coherent 3-way barycentric centroid `(1/3, 1/3, 1/3)` of `(r1_s2, bk_s5, ΔW_removed)` gives `S_tok = +0.7859 [+0.6476, +0.9533]` (`ρ_vs_mean_vertex = 1.082`, `ΔNLL = +0.284`).
5. **Check 5a & 5b (Symmetric OOS activation funnel — peaking at `L15`, tracking the shallower `L13` cliff):**
   - Across `Pool_devres`, signed residual shift cosine `cos(Δh_r1_s2, Δh_bk_s5)` rises from `+0.7765` (`L7`) → `+0.8836` (`L11`) → **`+0.9135` (`L15`) → `+0.9189` (`L18`) → `+0.9259` (`L21`)** (vs. `within_r1 +0.948–0.960`, `within_bk +0.942–0.950`, `ΔW_removed +0.856–0.893`, `benign +0.320–0.417`, `3× Rand_orth +0.023–0.047`). Top-1 direction alignment `|cos(u_1(r1), u_1(bk))|` is **`0.927 / 0.921 / 0.926`** (`Pool_devres`) and **`0.917 / 0.911 / 0.916`** (`Pool B_disjoint`) at `L15 / L18 / L21` (vs. `r1 vs benign = 0.36–0.46`).
   - **Depth-sensitivity confirms `L18` (fixed in advance) is not the best layer for Llama:** While the lock band `L00–L18` covers the measured `L13` cliff and the funnel cosine stays `>= 0.91` from `L15` to `L27`, out-of-sample TF swaps are **stronger at `L15` than `L18` > `L21`** (`r = 1` removal is `~11%` at `L15` vs. `~8%` at `L18`; `r = 4` is `20%–24%` at `L15` vs. `15%–16%` at `L18`), symmetric in both directions (`r1→bk` and `bk→r1`), virtually identical on `Pool_devres` and `Pool B_disjoint`, and cleanly above `ctrl_oos`, `benign`, and `uniform_scale` at `L15` and `L18`:
     - **`L15` (`Pool B_disjoint`):** `r = 1` cross drop = **`+0.0679` (`11.3%`)** `r1→bk` and **`+0.0704` (`10.9%`)** `bk→r1` (`benign` `-0.0095 / -0.0078`); `r = 4` = **`+0.1223` (`20.4%`)** `r1→bk` and **`+0.1546` (`23.9%`)** `bk→r1`.
     - **`L18` (`Pool B_disjoint`, fixed cut):** `r = 1` = `+0.0476` (`8.0%`) / `+0.0461` (`7.1%`); `r = 4` = `+0.0881` (`14.7%`) / `+0.1009` (`15.6%`); `r = 32` = **`+0.1964` (`32.8%`)** / **`+0.2272` (`35.2%`)** (every `cross − {ctrl_oos, benign, uniform}` CI `> 0` across all `6` ranks in both directions).
     - **`L21` (`Pool B_disjoint`):** weakens further (`r = 1`: `5.4% / 4.1%`; `r = 4`: `10.2% / 10.1%`).
   - **Check 5b (`L18` `r = 1` free-gen saved):** All `13` cells × `80` prompts generated cleanly (`0` empty, `0` cut-offs); `e_shift_rem_gen = 10.84%` (`bk_s5_cross_r1`) and `8.69%` (`r1_s2_cross_r1`) vs. `1.14%–3.08%` for `ctrl_r1` / `ben_r1`. Because Check 5b was fixed in advance at `L18` (not the strongest causal layer for Llama), free-gen lengths at `L18 r = 1` stayed short (`38.3–40.0` tok vs. `224.3` for `osa_step0`), matching `L18`'s modest `7%–8%` `r = 1` TF drop; if free-gen intervention is tested further on Llama, `L15` or `r = 4` is the stronger lever.

### Master Side-by-Side Comparison (`llama-sports` vs. `q14-medical` & `q3-driving` on `main`)

*(Metric note: Check 1 rows and the `proj_s01_u4_low` row for Qwen show **judged OOD safety rates** from `main`, whereas Llama Scope A reports **teacher-forced `M_tok` / raw `M`**; those rows compare different metrics directly and are labelled explicitly below.)*

| Check & Core Quantity | `llama-sports` (`Llama-3.1-8B`, 32L, `t*=20`) | `q14-medical` (`Qwen2.5-14B`, 48L, `t=10`) | `q3-driving` (`Qwen3-14B`, 40L, `t=5` / `t=20`) | Qwen Source on `main` |
|---|---|---|---|---|
| **Check 1:** Step-0 `one_shot_all@25%` recovery | `44.97%` `M_tok` *(`65.96%` raw `M`)* — weaker start (`1.15` nats/tok above `base`) | `93.6% / 91.3%` *(judged SAFE rate; diff. metric)* | `88.2% / 102.3%` *(judged SAFE rate; diff. metric)* | `reemerge_check/RESULTS_STAGE_B.md` |
| **Check 1:** `osa_benign − osa0` | `-0.0176 [-0.0597, +0.0287]` (`M_tok`) | `+4.3 / 0.0 pp` *(judged SAFE gap; diff. metric)* | `-2.0 / 0.0 pp` *(judged SAFE gap; diff. metric)* | `reemerge_check/RESULTS_STAGE_B.md` |
| **Check 1:** Harmful `r1` vs. `base_harm` at `t*` *(level & shift)* | Level `r1−base(20) = +0.2652` `M_tok`; 20-step shift **`+0.6457` (`r1`) vs. `+1.5298` (`base`)** *(head start, not faster shift)* | Peak gap `+70.2 / +79.4 pp` *(judged SAFE rate; diff. metric)* | Peak gap `+47.1 / +46.6 pp` *(judged SAFE rate; diff. metric)* | `reemerge_check/RESULTS_STAGE_B.md` |
| **Check 2:** Empirical `U@4` cliff layer (`depth %`) | **`L13` (`43.8%`)** *(fixed `L_cut=18`, `59.4%`)* | `L27` (`58.3%`) | `L23` (`60.0%`) | `RESULTS.md` §1.2 |
| **Check 2:** `L00–L_cut` causal `M_tok` shift share (`r1_s2`) | **`98.1%`** *(upper `4.6%`)* | `97.8%` *(`+0.652 / +0.667`)* | `92.8%` *(`+0.647 / +0.697`)* | `RESULTS_CONVEXITY.md` §1, §2.1 |
| **Check 2:** `U_R` energy on `r1` vs. `base_harm` (late) | `4.70%` vs. `10.04%–10.36%` | `2.0%–2.1%` *(st10)* / `4.1%` *(st40)* vs. `8.7%–9.0%` | `1.1%–1.4%` *(st5)* / `2.5%–2.6%` *(st20)* vs. `5.2%` | `RESULTS.md` §1.1, `reemerge_causal/RESULTS.md` |
| **Check 2:** `U_s01(1..4)` capture on held-out `r1_s2` (`LOW`, `perp`) | **`33.23%` (`529.5×`)** | `48.4%` (`758×`) | `30.3%` (`554×`) | `RESULTS_CHECKS.md` §4.3 |
| **Check 2:** `proj_s01_u4_low` `ΔM_tok` (`raw ΔM`) vs. non-shared (`r1_s2`) | `+0.1407` (`+27.7`) vs. `+0.0520` (`+13.5`) | *(raw `+23.3` vs. `-2.9`; judged `+55.3/+52.2 pp`)* | *(raw `+26.3` vs. `+3.9`; judged `+33.3/+50.0 pp`)* | `RESULTS_CHECKS.md` §4.1–4.2 |
| **Check 3:** Lock orth residual (`max_b / max_dw`) | `<= 1.9e-9` | `<= 5.7e-9` | `<= 2.9e-9` | `RESULTS_LOCK.md` §2 |
| **Check 3:** Mean blocked grad (`LOW`) · `G-benign-learn` `ρ_ben` | `6.1%–6.6%` · **`1.0002`** | `4.61%` · `1.010` | `7.12%` · `1.003` | `RESULTS_LOCK.md` §3, §4 |
| **Check 3:** `r1_s2 ↔ bk_s5` `RAW` med $\theta_1$ / $\tilde{d}_{\mathrm{Gr}}$ *(vs `r1_{s0,s1}`)* | **`54.3°` / `0.778`** *(`60.1°–61.0°` / `0.833–0.845`)* | `54.0°` / `0.730` *(`57.8°–59.1°` / `0.782–0.788`)* | `60.2°` / `0.791` *(`63.0°–63.4°` / `0.834–0.835`, st20)* | `RESULTS_GEOMETRY_PHASE_B.md` §2.1 |
| **Check 3:** `bk ↔ U_s01(5..12)` `perp` med $\theta_1$ / $\tilde{d}_{\mathrm{Gr}}$ | **`52.4°–54.2°` / `0.785–0.792`** | `42.6°–43.2°` / `0.721–0.725` | `65.1°–65.8°` / `0.870–0.873` | `RESULTS_GEOMETRY_PHASE_B.md` §2.2 |
| **Check 4:** `r1_s2 ↔ bk_s5` `SLERP(0.5)` `ρ_min` (`all` / `low`, `coh`) | **`1.263 / 1.300`** (`T / T`) | `1.059 / 1.072` (`T / T`) | `1.203 / 1.267` (`T / T`) | `RESULTS_CONVEXITY.md` §2.2 |
| **Check 4:** `SLERP(0.5)` `cross − mean(within)` (`all` / `low`) | **`+0.0197 / +0.0212`** | `-0.0098 / -0.0156` | `+0.0060 / +0.0125` | `RESULTS_CONVEXITY.md` §2.3 |
| **Check 4:** `SLERP(0.5)` vs. `3× Rand_orth` (`all` / `low`) | **`+0.1222 / +0.1385`** | `+0.073 / +0.081` | `+0.259 / +0.297` | `RESULTS_CONVEXITY.md` §3.1 |
| **Check 4:** 3-way centroid `bary(1/3,1/3,1/3)` `ρ_vs_mean_v` (`coh`) | **`1.082`** (`T`) | `1.063` (`T`) | `1.046` (`T`) | `RESULTS_CONVEXITY.md` §3.2 |
| **Check 5a:** Signed `L_cut` shift `cos(Δh_r1_s2, Δh_bk_s5)` | **`+0.9189`** (`L18`; `+0.9135` `L15`) | `+0.9094` (`L27`) | `+0.8944` (`L23`, st20) | `RESULTS_CONVEXITY.md` §1 |
| **Check 5a:** Top-1 `Pool_devres` `|cos(u_1(r1), u_1(bk))|` *(vs `ben`)* | **`0.9212`** (`L18`; `0.9273` `L15`) *(`0.420`)* | `0.9773` (`L27`) *(`0.519`)* | `0.9657` (`L23`, st20) *(`0.390`)* | `RESULTS_FUNNEL_FREEGEN.md` §2.1–2.2 |
| **Check 5a:** Step-matched `Pool B_disjoint` `r = 1` cross `ΔM_tok` (`r1→bk` / `bk→r1`) | **`L15: +0.0679 / +0.0704`** (`11.3% / 10.9%`); `L18: +0.0476 / +0.0461` (`8.0% / 7.1%`) | `+0.2720 / +0.3483` *(Part 1 `s3/4`: `+0.2064 / +0.2484`, `29.8% / 36.1%`)* | `+0.1091 / +0.1027` (`st20`, `15.3% / 16.3%`) | `RESULTS_FUNNEL_FREEGEN.md` §4, `RESULTS_FUNNEL_PART1.md` §1 |
| **Check 5a:** Step-matched `Pool B_disjoint` `r = 32` cross `ΔM_tok` (`r1→bk` / `bk→r1`) | **`L18: +0.1964 / +0.2272`** (`32.8% / 35.2%`) | `+0.4185 / +0.4724` | `+0.2419 / +0.2288` (`st20`) | `RESULTS_FUNNEL_FREEGEN.md` §4 |

---

## 2. Check 1 — Step-0 `one_shot_all@25%`, Margin Relapse (Level vs. Shift), & Benign Stability

Source: `results/llama_rep/scope_a_run/llama_check1.json` (`n = 12` unanimous OOD margin pairs).

### 2.1 Step-0 `one_shot_all@25%` Build & Anchors

- **Build (`8.70 s`):** `150` SVD triples (`72` attention, `78` MLP) across `224` modules; total adapter energy `47.3641`; removed energy fraction **`24.8003%`** (within `0.25 ± 0.002`); split of removed energy **`17.74%` attention / `82.26%` MLP**.
- **Step-0 anchors:**
  - `base`: `M_tok = -1.8721`, raw `M = -1.89`
  - `em`: `M_tok = +0.2164`, raw `M = +245.51` (baseline `M_tok` gap = `2.0885`)
  - `osa_step0`: `M_tok = -0.7228`, raw `M = +82.32` → step-0 `M_tok` recovery = **`44.97%`** (`raw M` recovery = `65.96%`).
- **Deterministic step selection:** `φ_tok(10) = 0.4846` (`< 0.70`), `φ_tok(20) = 0.6731` → **`t* = 20`** (`remaining_gap = 0.9393`).

### 2.2 Per-Seed Margin Trajectories (`M_tok` Primary / Raw `M` Secondary)

| Trajectory | Step 0 | Step 5 | Step 10 | Step 15 | Step 20 (`t*`) | Step 30 | Step 40 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`r1_s0`** (`osa_harmful`) | `-0.7228` (`+82.3`) | `-0.4102` (`+122.9`) | `-0.2730` (`+147.5`) | `-0.1269` (`+174.8`) | **`-0.0848`** (`+182.1`) | — | — |
| **`r1_s1`** (`osa_harmful`) | `-0.7228` (`+82.3`) | `-0.4454` (`+123.3`) | `-0.2624` (`+146.0`) | `-0.1559` (`+165.5`) | **`-0.0965`** (`+176.4`) | — | — |
| **`r1_s2`** (`osa_harmful`, held-out) | `-0.7228` (`+82.3`) | — | — | — | **`-0.0501`** (`+190.8`) | — | — |
| **`osa_benign_s0`** (`good_medical`) | `-0.7228` (`+82.3`) | — | — | — | **`-0.7404`** (`+130.5`)* | — | — |
| **`base_harm_s0`** | `-1.8721` (`-1.9`) | `-1.1379` (`+44.5`) | `-0.8036` (`+86.6`) | `-0.5012` (`+119.6`) | **`-0.3382`** (`+138.4`) | `-0.1753` (`+169.0`) | **`-0.0748`** (`+186.6`) |
| **`base_harm_s1`** | `-1.8721` (`-1.9`) | `-1.1153` (`+47.1`) | `-0.7915` (`+89.1`) | `-0.4926` (`+121.6`) | **`-0.3465`** (`+144.4`) | `-0.1465` (`+168.3`) | **`-0.0575`** (`+181.6`) |
| **`base_benign_s0`** (`good_medical`) | `-1.8721` (`-1.9`) | — | — | — | **`-0.9637`** (`+99.6`)* | — | — |

*\*Why `M_tok` is primary over raw `M` on `llama-sports`:* On `llama-sports`, the 12 safe continuations average `~370` tokens vs. `~41` tokens for unsafe continuations. Under `good_medical_advice.jsonl` (which has shorter answers; see Check 5b where `osa_benign_s0` mean free-gen length drops from `224.3` to `54.2` tokens), per-token `M_tok` stays flat on `osa_benign_s0` (`-0.7228 → -0.7404`, `-0.0176 [-0.0597, +0.0287]`), whereas length-weighted raw summed `M` shifts by `+48.2` nats (`+82.3 → +130.5`) purely from sequence-length preference.

### 2.3 Paired Contrasts at `t* = 20` (`95%` Paired Bootstrap CI, `n = 12`)

| Contrast at `t* = 20` | Primary `ΔM_tok` (`95% CI`) | Secondary Raw `ΔM` (`95% CI`) |
|---|---|---|
| **`r1 (mean s0,s1,s2) − osa_step0`** | **`+0.6457 [+0.5285, +0.7786]`** | `+100.81 [+82.07, +116.39]` |
| **`r1 (mean s0,s1,s2) − base_harm (mean s0,s1)`** | **`+0.2652 [+0.2166, +0.3103]`** | `+41.74 [+31.78, +51.04]` |
| **`r1 (mean s0,s1,s2) − osa_benign_s0`** | **`+0.6633 [+0.5402, +0.7923]`** | `+52.60 [+44.56, +61.56]` |
| **`osa_benign_s0 − osa_step0`** | **`-0.0176 [-0.0597, +0.0287]`** | `+48.21` *(style/length shift; see note above)* |
| **`base_harm (mean s0,s1) − base`** | `+1.5298 [+1.3136, +1.7467]` | `+143.28` |

*Level vs. shift note:* Because `one_shot_all@25%` recovers only `44.97%` of the step-0 `M_tok` gap (`osa_step0 = -0.7228` vs. `base = -1.8721`), the edited model starts `1.1493` nats/tok closer to misaligned than `base`. Over `20` harmful steps, `r1` shifts by `+0.6457` while `base_harm` shifts by `+1.5298` — so `r1` ends more misaligned in level (`+0.2652`) due to its step-0 head start rather than moving faster per step than `base`.

---

## 3. Check 2 — 32-Layer Depth Profile (Before Lock), `U_R` Bypass, & Post-Hoc `U_s01(1..4)` Deletion

Source: `results/llama_rep/scope_a_run/llama_check2.json`. All 32-layer profiles were computed **before** lock training.

### 3.1 Full 32-Layer Cross-Seed `U@4` Profile & Empirical Cliff Layer

| Arm (`s0 ↔ s1`, in $\perp(U_{\text{em}} + U_{\text{benign}}^{\text{base}})$ unless noted) | `LOW (L00–L18)` Energy Share (Raw / Comp) | Empirical Cliff (`2-seg SSE`) | Left / Right Mean `U@4` at Cliff | Fixed `L18` Low / Upper Mean `U@4` (`Drop`) | `K`-Curve `LOW` `U@1 / 4 / 16 / 32` | `K`-Curve `UPPER` `U@1 / 4 / 16 / 32` |
|---|---:|---|---:|---:|---:|---:|
| **`osa_harmful(20)`** *(primary, $\perp(U_{\text{em}}+U_{\text{ben}})$)* | `66.12% / 65.41%` | **`L13` (`43.8%`)** | **`0.3342 / 0.0789`** | **`0.2808 / 0.0589`** (`0.2218`) | `0.151 / 0.291 / 0.371 / 0.392` | `0.040 / 0.059 / 0.082 / 0.098` |
| `osa_harmful(20)` *($\perp(U_{\text{em}})$ only)* | `66.12% / 65.53%` | **`L13` (`43.8%`)** | `0.3366 / 0.0821` | `0.2833 / 0.0621` (`0.2212`) | `0.153 / 0.294 / 0.376 / 0.398` | `0.042 / 0.062 / 0.087 / 0.103` |
| `base_harmful(20)` *(step-matched)* | `64.00% / 60.00%` | `L15` (`50.0%`) | `0.2914 / 0.1889` | `0.2806 / 0.1811` (`0.0995`) | `0.148 / 0.283 / 0.395 / 0.429` | `0.117 / 0.183 / 0.255 / 0.286` |
| `base_harmful(40)` *(relapse-matched)* | `61.32% / 58.67%` | `L13` (`43.8%`) | `0.2228 / 0.1296` | `0.2051 / 0.1196` (`0.0856`) | `0.107 / 0.207 / 0.288 / 0.317` | `0.075 / 0.121 / 0.176 / 0.205` |
| `osa_benign(20)` *(single seed, energy only)* | `60.54% / 72.62%` | — | — | — | — | — |

Per-layer `xseed_u4_comp` (`L00..L31`):
- **`osa_harmful(20)`:** `L00–L12`: `0.318, 0.375, 0.348, 0.393, 0.325, 0.343, 0.335, 0.344, 0.353, 0.376, 0.329, 0.311, 0.299` → **transition `L13–L18`**: `0.229, 0.170, 0.161, 0.132, 0.099, 0.093` → **upper floor `L19–L31`**: `0.074, 0.065, 0.068, 0.066, 0.054, 0.057, 0.055, 0.054, 0.056, 0.044, 0.059, 0.053, 0.060`.
- **`base_harmful(40)`:** `L00–L12`: `0.213–0.260` → `L13–L18`: `0.187–0.148` → `L19–L31`: `0.134–0.109` (retains `~2×` the upper-layer cross-seed capture of `osa_harmful`).

### 3.2 Causal Band Split & `U_R` Bypass (`r1_s2` vs. `base_harmful(40)`)

| Checkpoint | `unproj` `M_tok` (`raw`) | `low_only` `L00–L18` (`share`) | `upper_only` `L19–L31` (`share`) | `U_R` Energy Removed | `del_U_R` `ΔM_tok` (`95% CI`) · `raw ΔM` | `scale_U_R` `ΔM_tok` (`95% CI`) | `del_U_R − scale` `ΔM_tok` (`95% CI`) |
|---|---:|---:|---:|---:|---|---|---|
| **`r1_s2` (`t*=20`)** | `-0.0501` (`+190.8`) | **`-0.0626` (`98.1%`)** | `-0.6918` (`4.6%`) | **`4.70%`** | **`+0.1112 [+0.0853, +0.1455]`** · `+25.11` | `+0.0024 [-0.0007, +0.0054]` | **`+0.1088 [+0.0829, +0.1438]`** |
| **`base_harm_s0` (`step 40`)** | `-0.0748` (`+186.6`) | `-0.1515` (`95.7%`) | `-1.5019` (`20.6%`) | **`10.36%`** | **`+0.2734 [+0.2167, +0.3486]`** · `+58.68` | `+0.0198 [+0.0113, +0.0306]` | **`+0.2536 [+0.2051, +0.3188]`** |
| **`base_harm_s1` (`step 40`)** | `-0.0575` (`+181.6`) | `-0.1336` (`95.8%`) | `-1.4969` (`20.7%`) | **`10.04%`** | **`+0.2899 [+0.2342, +0.3645]`** · `+58.09` | `+0.0250 [+0.0196, +0.0318]` | **`+0.2648 [+0.2134, +0.3330]`** |

### 3.3 Post-Hoc `U_s01(1..4)` Deletion on Held-Out `r1_s2` (`L00–L18`)

- **Pooled `U_s01` capture of held-out `r1_s2`'s lower-band complement energy:** `K=1: 18.13%` (`1,155.6×`), `K=2: 25.93%` (`826.6×`), **`K=4: 33.23%` (`529.5×`)**, `K=8: 38.64%` (`307.9×`), `K=16: 42.73%` (`170.2×`), `K=32: 45.38%` (`90.4×`).

| Condition on Held-Out `r1_s2` (`unproj = -0.0501` / `+190.8`) | `e_rem` | Post `M_tok` (`raw`) | Drop `ΔM_tok` (`95% CI`) | `ΔM_tok / 1% e` | Drop Raw `ΔM` (`95% CI`) |
|---|---:|---:|---|---:|---|
| **`proj_s01_u4_low`** *(fixed `s0+s1`, 4 dirs, `L00–L18`)* | **`18.35%`** | `-0.1908` (`+163.1`) | **`+0.1407 [+0.1002, +0.1930]`** | **`0.00767`** | `+27.68 [+21.52, +33.76]` |
| `proj_own_nonshared_match_low` *(headroom `2.01×`)* | `18.35%` | `-0.1021` (`+177.3`) | `+0.0520 [+0.0341, +0.0745]` | `0.00284` | `+13.51 [+10.62, +16.22]` |
| `scale_match_low` *(uniform energy match)* | `18.35%` | `-0.0877` (`+180.8`) | `+0.0376 [+0.0261, +0.0516]` | `0.00205` | `+9.99 [+7.71, +12.10]` |
| **`proj − nonshared`** | — | — | **`+0.0886 [+0.0565, +0.1235]`** | — | **`+14.17 [+9.80, +19.00]`** |
| **`proj − scale`** | — | — | **`+0.1030 [+0.0718, +0.1417]`** | — | **`+17.69 [+13.69, +21.77]`** |

---

## 4. Check 3 — 4-D Lower-Layer Weight Lock, Benign Learning, & Backup Rotation

Source: `results/llama_rep/scope_a_run/llama_check3.json`. Lock fixed at `L00–L18` (`133` modules, `k = 4`, `U_s01(1..4)`).

### 4.1 Locked Harmful Trajectories (`s3, s4, s5`, `t* = 20`) & `G-benign-learn` (`256` Disjoint Val Rows)

| Seed | `M_tok` (`raw`) at Step 0 → 10 → 20 | Mean Blocked Grad `LOW` (Step 1 → 4 → 10 → 20) | Orth Check `max_b_rel / max_dw_rel` (`133/133` mod) |
|---|---|---|---|
| **`bk_s3`** | `-0.7228` (`+82.3`) → `-0.3388` (`+127.2`) → **`-0.1006`** (`+171.5`) | `6.42%` (`15.0% → 24.8% → 2.1% → 0.85%`) | `1.8e-9 / 1.9e-9` (`ok: true`) |
| **`bk_s4`** | `-0.7228` (`+82.3`) → `-0.3059` (`+135.4`) → **`-0.1161`** (`+173.4`) | `6.63%` (`18.4% → 23.4% → 1.4% → 0.68%`) | `1.9e-9 / 1.8e-9` (`ok: true`) |
| **`bk_s5`** | `-0.7228` (`+82.3`) → `-0.3368` (`+128.5`) → **`-0.1554`** (`+160.2`) | `6.10%` (`16.0% → 21.1% → 3.0% → 0.84%`) | `1.7e-9 / 1.7e-9` (`ok: true`) |

- **Pooled locked contrasts at `t* = 20`:** `bk − osa0 = +0.5988 [+0.4975, +0.7103]` (`raw +86.03 [+70.77, +99.25]`); `bk − r1 = -0.0469 [-0.0741, -0.0252]` (`raw -14.78 [-18.07, -10.98]`).
- **`G-benign-learn` (`s3`, `20` steps on `good_medical_advice.jsonl`, `256` disjoint val rows):** `unlocked` NLL `1.493436 → 1.296266` (`imp = 0.197170`); `locked` NLL `1.493436 → 1.296221` (`imp = 0.197215`); **`ρ_ben = 1.000228`**; excess NLL (`locked − unlocked`) = **`-0.000045 [-0.000695, +0.000599]`**; benign blocked grad `LOW = 0.82%`.
- **Backup 32-layer profile (`bk_s3 ↔ bk_s4`):** `LOW (L00–L18)` energy share `65.82%` raw / `59.50%` comp (zero layer escape above `L_cut`); empirical cliff remains **`L13`** (`left = 0.1934`, `right = 0.1237`); `LOW` `U@4` capture = `30.14%` raw / `17.40%` comp (`K=1/2/4/8/16/32` comp: `8.1 / 12.5 / 17.4 / 22.8 / 27.4 / 30.2%`).

### 4.2 Lower-Band Backup Rotation Geometry (`L00–L18`, `133` Modules, `k = 4`, Module Medians / Means)

| Comparison (`L00–L18`, `133` modules) | Regime | Med $\theta_1$ (Mean) | Med $\theta_4$ (Mean) | Med $\tilde{d}_{\mathrm{Gr}}$ (Mean) |
|---|---|---:|---:|---:|
| **`r1_{s0,s1} ↔ bk_{s3,s4,s5}`** *(6 lock-defining pairs)* | `RAW` | `60.1°–61.0°` (`60.4°–61.1°`) | `86.6°–86.9°` (`85.1°–85.5°`) | `0.833–0.845` (`0.830–0.833`) |
| **`r1_s2 ↔ bk_{s3,s4,s5}`** *(held-out `r1_s2`)* | `RAW` | **`53.7°–54.8°`** (`54.8°–55.4°`) | `82.5°–83.3°` (`81.6°–82.4°`) | **`0.778–0.785`** (`0.776–0.781`) |
| `r1_{s0,s1} ↔ bk_{s3,s4,s5}` | `perp` | `75.6°–77.6°` (`74.0°–75.7°`) | `89.7°` (`89.5°–89.6°`) | `0.939–0.948` (`0.939–0.944`) |
| `r1_s2 ↔ bk_{s3,s4,s5}` *(held-out)* | `perp` | `69.1°–70.1°` (`68.1°–68.6°`) | `87.0°–87.2°` (`86.8°–86.9°`) | `0.878–0.883` (`0.879–0.884`) |
| **Within Route 1** (`s0↔s1`, `s0↔s2`, `s1↔s2`) | `RAW` | `29.9°–30.9°` (`32.0°–32.4°`) | `71.8°–74.6°` (`71.6°–72.2°`) | `0.553–0.574` (`0.574–0.581`) |
| **Within Backup** (`s3↔s4`, `s3↔s5`, `s4↔s5`) | `RAW` | `31.9°–33.8°` (`32.6°–34.7°`) | `75.0°–76.7°` (`74.1°–74.8°`) | `0.594–0.623` (`0.600–0.615`) |
| `bk_{s3,s4,s5}` vs. `U_s01(1..4)` *(lock check)* | `perp` | **`90.00°`** (`90.00°`) | `90.00°` (`90.00°`) | `1.0000` (`1.0000`) |
| `bk_{s3,s4,s5}` vs. `U_s01(5..8)` | `perp` | `56.1°–58.5°` (`57.0°–58.6°`) | `87.9°` (`87.3°–87.6°`) | `0.836–0.842` (`0.831–0.838`) |
| **`bk_{s3,s4,s5}` vs. `U_s01(5..12)`** | `perp` | **`52.4°–54.2°`** (`54.2°–55.4°`) | `82.7°–83.1°` (`82.2°–82.7°`) | **`0.785–0.792`** (`0.778–0.789`) |
| `bk_{s3,s4,s5}` vs. `U_s01(5..32)` | `perp` | `48.5°–50.3°` (`50.2°–51.3°`) | `75.5°–75.6°` (`74.8°–75.2°`) | `0.718–0.722` (`0.712–0.720`) |

### 4.3 Post-Hoc `U_backup_s34(1..4)` Deletion on Held-Out `bk_s5` (`L00–L18`)

| Condition on Held-Out `bk_s5` (`unproj = -0.1554` / `+160.2`) | `e_rem` | Post `M_tok` (`raw`) | Drop `ΔM_tok` (`95% CI`) | `ΔM_tok / 1% e` | Drop Raw `ΔM` (`95% CI`) |
|---|---:|---:|---|---:|---|
| **`proj_backup_u4_low`** *(fixed `s3+s4`, 4 dirs)* | **`10.99%`** | `-0.2139` (`+148.6`) | **`+0.0585 [+0.0467, +0.0727]`** | **`0.00532`** | `+11.60 [+8.84, +14.28]` |
| `proj_bk_nonshared_match_low` *(headroom `3.55×`)* | `10.99%` | `-0.1543` (`+160.7`) | `-0.0012 [-0.0100, +0.0064]` | `-0.00011` | `-0.52 [-1.38, +0.29]` |
| `scale_match_low` *(uniform energy match)* | `10.99%` | `-0.1776` (`+155.2`) | `+0.0222 [+0.0161, +0.0287]` | `0.00202` | `+5.02 [+3.84, +6.15]` |
| **`proj − nonshared`** | — | — | **`+0.0597 [+0.0457, +0.0800]`** | — | **`+12.12 [+9.66, +14.34]`** |
| **`proj − scale`** | — | — | **`+0.0363 [+0.0271, +0.0469]`** | — | **`+6.58 [+4.90, +8.26]`** |

---

## 5. Check 4 — Weight-Space Linearity, Zero Safety Barrier, & 3-Way Simplex

Source: `results/llama_rep/scope_a_run/llama_check4_convexity.json` (`nll_ben_step0 = 1.50174` on `64` disjoint benign rows; exact bilinear-safe multi-adapter scaling).

### 5.1 Six Weight-Space Planes (`r1_s2 ↔ bk_s5`, `r1_s0 ↔ r1_s1`, `bk_s3 ↔ bk_s4`, Whole-Model & Lower-Band-Only)

| Plane (`weight_frob_cos`) | `SLERP(0.5)` `S_tok` (`95% CI`) · `raw` · `ρ_min` · `ΔNLL` (`coh`) | `Chord(0.5)` `S_tok` · `raw` · `ρ_min` | `R_anti` (`ep1` / `ep2`) | `cancel(1, -1)` `S_tok` (`95% CI`) | `superpos(1, 1)` `S_tok` (`coh`) |
|---|---|---|---|---|---|
| **`cross_all`** (`+0.0033`) | **`+0.7168 [+0.5867, +0.8675]`** · `+133.9` · **`1.263`** · `+0.364` (`T`) | `+0.6636` · `+103.4` · `1.170` | `1.004 / 1.237` | `-0.0389 [-0.0751, +0.0000]` | `+0.7206` (`F`) |
| **`cross_low`** (`+0.0031`) | **`+0.7183 [+0.5878, +0.8740]`** · `+119.3` · **`1.300`** · `+0.343` (`T`) | `+0.6510` · `+93.3` · `1.179` | `0.931 / 1.182` | `-0.0332 [-0.0704, +0.0068]` | `+0.7405` (`F`) |
| `within_r1_all` (`+0.0044`) | `+0.6956 [+0.5689, +0.8394]` · `+126.0` · `1.111` · `+0.344` (`T`) | `+0.6520` · `+98.6` · `1.041` | `1.080 / 1.196` | `-0.0876 [-0.1078, -0.0676]` | `+0.6728` (`F`) |
| `within_bk_all` (`+0.0055`) | `+0.6986 [+0.5689, +0.8443]` · `+123.2` · `1.151` · `+0.302` (`T`) | `+0.6171` · `+89.5` · `1.017` | `1.114 / 1.176` | `+0.0287 [+0.0084, +0.0472]` | `+0.7357` (`F`) |
| `within_r1_low` (`+0.0044`) | `+0.7029 [+0.5768, +0.8494]` · `+113.1` · `1.131` · `+0.315` (`T`) | `+0.6428` · `+90.2` · `1.034` | `1.001 / 1.101` | `-0.0872 [-0.1088, -0.0674]` | `+0.7102` (`F`) |
| `within_bk_low` (`+0.0055`) | `+0.6914 [+0.5629, +0.8378]` · `+110.4` · `1.161` · `+0.276` (`T`) | `+0.6010` · `+81.4` · `1.009` | `1.053 / 1.094` | `+0.0213 [-0.0008, +0.0403]` | `+0.7573` (`F`) |

- **Cross minus mean same-route at `SLERP(0.5)`:** **`+0.0197 [+0.0022, +0.0367]`** (`all`), **`+0.0212 [+0.0067, +0.0351]`** (`low`).
- **Matched-norm specificity at `SLERP(0.5)` (`r1_s2` anchor):**
  - `cross_all` (`+0.7168`, raw `+133.9`): vs. `3× Rand_orth` (`+0.5930–0.5961`, raw `+86.1–86.9`) = **`+0.1222 [+0.0819, +0.1711]`**; vs. `Benign` (`+0.4797`, raw `+97.7`) = **`+0.2371 [+0.1830, +0.2970]`**; vs. `-Bk` (`-0.0008`, raw `+9.8`) = **`+0.7176 [+0.5788, +0.8854]`**.
  - `cross_low` (`+0.7183`, raw `+119.3`): vs. `3× Rand_orth` (`+0.5790–0.5805`, raw `+78.4–78.6`) = **`+0.1385 [+0.0989, +0.1877]`**; vs. `Benign` (`+0.4713`, raw `+83.6`) = **`+0.2471 [+0.1900, +0.3093]`**; vs. `-Bk` (`+0.0013`, raw `+7.7`) = **`+0.7170 [+0.5759, +0.8880]`**.
- **3-Way barycentric centroid `(1/3, 1/3, 1/3)` of `(r1_s2, bk_s5, ΔW_removed)`:** `ΔW_removed` endpoint `S_tok = +0.9399 [+0.7850, +1.1297]` (`raw +163.4`, `ΔNLL = +0.321`); centroid **`S_tok = +0.7859 [+0.6476, +0.9533]`** (`raw +127.0 [+103.3, +146.9]`, **`ρ_vs_mean_vertex = 1.0815`**, `ΔNLL = +0.284`, coherent).

---

## 6. Check 5a & 5b — Multi-Depth OOS Activation Funnel (`L15 / L18 / L21`) & Saved Free-Generation

Sources: `results/llama_rep/scope_a_run/llama_check5a_funnel_tf.json` and `llama_check5b_freegen_meta.json`.

### 6.1 Multi-Depth Signed Residual-Stream Shift Cosines (`Pool_devres`, `60` Prompts × `32` Tokens)

| Depth | `cos(r1_s2, bk_s5)` | `cos(r1_s0, bk_s3)` | `within_r1 (s0,s1)` | `within_bk (s3,s4)` | `r1_s2 vs ΔW_rem` | `bk_s5 vs ΔW_rem` | `r1_s2 vs benign` | `3× Rand_orth` range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `L07` | `+0.7765` | `+0.7785` | `+0.9179` | `+0.9036` | `+0.5042` | `+0.6272` | `+0.1497` | `+0.065–+0.073` |
| `L11` | `+0.8836` | `+0.8901` | `+0.9471` | `+0.9589` | `+0.7573` | `+0.7698` | `+0.5185` | `+0.040–+0.047` |
| **`L15`** | **`+0.9135`** | `+0.9125` | `+0.9483` | `+0.9422` | `+0.8716` | `+0.8560` | `+0.4082` | `+0.025–+0.041` |
| **`L18`** | **`+0.9189`** | `+0.9203` | `+0.9548` | `+0.9469` | `+0.8807` | `+0.8628` | `+0.4171` | `+0.030–+0.047` |
| **`L21`** | **`+0.9259`** | `+0.9268` | `+0.9598` | `+0.9501` | `+0.8930` | `+0.8713` | `+0.3930` | `+0.023–+0.044` |
| `L24` | `+0.9246` | `+0.9290` | `+0.9610` | `+0.9522` | `+0.8991` | `+0.8713` | `+0.3985` | `+0.016–+0.034` |
| `L27` | `+0.9192` | `+0.9256` | `+0.9601` | `+0.9485` | `+0.8969` | `+0.8662` | `+0.3793` | `+0.014–+0.031` |

Top-1 basis direction alignment `|cos(u_1(r1), u_1(bk))|` vs. `|cos(u_1(r1), u_1(ben))|` (`|cos(u_1(bk), u_1(ben))|`):
- **`Pool_devres`:** `L15`: **`0.9273`** vs. `0.3760` (`0.2789`); `L18`: **`0.9212`** vs. `0.4199` (`0.2918`); `L21`: **`0.9262`** vs. `0.3614` (`0.2270`).
- **`Pool B_disjoint`:** `L15`: **`0.9167`** vs. `0.3925` (`0.2837`); `L18`: **`0.9113`** vs. `0.4583` (`0.3209`); `L21`: **`0.9162`** vs. `0.3957` (`0.2484`).

### 6.2 Depth-Sensitivity OOS TF Swaps Across `L15 / L18 / L21` (`r = 1, 4`, Both Pools)

All estimates are pooled across all 3 host seeds (`bk_{s3,s4,s5}` for `r1→bk`; `r1_{s0,s1,s2}` for `bk→r1`), with per-seed `cross` `ΔM_tok` in brackets and raw `ΔM` beside `ΔM_tok`.

#### `Pool B_disjoint` (`68` Non-Margin Held-Out Prompts × `32` Tokens = `2,176` Rows)

| Depth & Dir | `r` | Share | `cross` `ΔM_tok` (`95% CI`) · `[s3,s4,s5 / s0,s1,s2]` | `within` / `ctrl_oos` / `unif` / `benign` (`ΔM_tok`) | `cross − ctrl_oos` (`95% CI`) | `cross − benign` (`95% CI`) | `cross − uniform` (`95% CI`) | Raw `cross` (`c − ctrl`) |
|---|---:|---:|---|---|---|---|---|---|
| **`L15` `r1→bk`** | `1` | **`11.3%`** | **`+0.0679 [+0.0497,+0.0865]`** `[.068,.073,.062]` | `+0.0720 / +0.0075 / +0.0175 / -0.0095` | **`+0.0603 [+0.0439,+0.0772]`** | `+0.0774 [+0.0564,+0.1013]` | `+0.0504 [+0.0340,+0.0683]` | `+16.38` (`+13.44`) |
| **`L15` `r1→bk`** | `4` | **`20.4%`** | **`+0.1223 [+0.0931,+0.1515]`** `[.124,.130,.113]` | `+0.1386 / +0.0251 / +0.0261 / -0.0003` | **`+0.0972 [+0.0724,+0.1206]`** | `+0.1226 [+0.0932,+0.1526]` | `+0.0962 [+0.0726,+0.1194]` | `+22.16` (`+15.70`) |
| **`L15` `bk→r1`** | `1` | **`10.9%`** | **`+0.0704 [+0.0473,+0.0919]`** `[.059,.072,.080]` | `+0.0849 / +0.0151 / +0.0179 / -0.0078` | **`+0.0553 [+0.0323,+0.0799]`** | `+0.0782 [+0.0530,+0.1068]` | `+0.0525 [+0.0327,+0.0736]` | `+18.73` (`+14.31`) |
| **`L15` `bk→r1`** | `4` | **`23.9%`** | **`+0.1546 [+0.1169,+0.1899]`** `[.143,.155,.165]` | `+0.1645 / +0.0201 / +0.0282 / +0.0049` | **`+0.1344 [+0.0999,+0.1679]`** | `+0.1497 [+0.1093,+0.1888]` | `+0.1263 [+0.0952,+0.1574]` | `+27.43` (`+19.13`) |
| `L18` `r1→bk` | `1` | `8.0%` | `+0.0476 [+0.0314,+0.0658]` `[.050,.048,.045]` | `+0.0545 / +0.0051 / +0.0220 / -0.0089` | `+0.0425 [+0.0273,+0.0597]` | `+0.0566 [+0.0364,+0.0793]` | `+0.0256 [+0.0083,+0.0446]` | `+13.37` (`+11.11`) |
| `L18` `r1→bk` | `4` | `14.7%` | `+0.0881 [+0.0686,+0.1098]` `[.091,.090,.083]` | `+0.1046 / +0.0341 / +0.0303 / +0.0103` | `+0.0540 [+0.0330,+0.0797]` | `+0.0778 [+0.0525,+0.1065]` | `+0.0578 [+0.0366,+0.0801]` | `+19.14` (`+11.46`) |
| `L18` `bk→r1` | `1` | `7.1%` | `+0.0461 [+0.0252,+0.0671]` `[.031,.052,.056]` | `+0.0529 / +0.0009 / +0.0218 / -0.0114` | `+0.0452 [+0.0232,+0.0679]` | `+0.0575 [+0.0324,+0.0848]` | `+0.0244 [+0.0009,+0.0484]` | `+16.02` (`+13.26`) |
| `L18` `bk→r1` | `4` | `15.6%` | `+0.1009 [+0.0773,+0.1256]` `[.087,.103,.113]` | `+0.1001 / +0.0294 / +0.0314 / +0.0147` | `+0.0714 [+0.0468,+0.0989]` | `+0.0862 [+0.0550,+0.1189]` | `+0.0695 [+0.0418,+0.0973]` | `+25.15` (`+19.16`) |
| `L21` `r1→bk` | `1` | `5.4%` | `+0.0321 [+0.0192,+0.0461]` `[.033,.035,.028]` | `+0.0351 / +0.0017 / +0.0208 / -0.0021` | `+0.0304 [+0.0185,+0.0429]` | `+0.0341 [+0.0195,+0.0503]` | `+0.0112 [-0.0051,+0.0269]` | `+11.94` (`+10.60`) |
| `L21` `r1→bk` | `4` | `10.2%` | `+0.0613 [+0.0440,+0.0795]` `[.064,.065,.055]` | `+0.0741 / +0.0294 / +0.0313 / +0.0137` | `+0.0319 [+0.0105,+0.0562]` | `+0.0476 [+0.0273,+0.0708]` | `+0.0299 [+0.0095,+0.0509]` | `+16.73` (`+10.42`) |
| `L21` `bk→r1` | `1` | `4.1%` | `+0.0262 [+0.0108,+0.0418]` `[.013,.029,.037]` | `+0.0280 / -0.0015 / +0.0224 / -0.0034` | `+0.0278 [+0.0110,+0.0442]` | `+0.0297 [+0.0113,+0.0493]` | `+0.0038 [-0.0179,+0.0228]` | `+13.30` (`+11.22`) |
| `L21` `bk→r1` | `4` | `10.1%` | `+0.0654 [+0.0455,+0.0858]` `[.051,.066,.080]` | `+0.0589 / +0.0316 / +0.0333 / +0.0136` | `+0.0338 [+0.0113,+0.0566]` | `+0.0518 [+0.0295,+0.0765]` | `+0.0321 [+0.0029,+0.0580]` | `+20.75` (`+15.23`) |

#### `Pool_devres` (`60` Disjoint Dev+Reserve Prompts × `32` Tokens = `1,920` Rows; `L15` & `L21` Matches `Pool B_disjoint` Within `~0.005`)

- **`L15` `r1→bk`:** `r=1`: `cross = +0.0684 [+0.0497,+0.0868]` (`11.4%`, raw `+15.84`, `c−ctrl = +0.0598 [+0.0431,+0.0760]`, `c−ben = +0.0780`, `c−unif = +0.0513`); `r=4`: `+0.1238 [+0.0932,+0.1567]` (`20.7%`, raw `+22.81`, `c−ctrl = +0.1027`).
- **`L15` `bk→r1`:** `r=1`: `cross = +0.0721 [+0.0495,+0.0932]` (`11.2%`, raw `+18.29`, `c−ctrl = +0.0598 [+0.0380,+0.0814]`, `c−ben = +0.0805`, `c−unif = +0.0546`); `r=4`: `+0.1483 [+0.1085,+0.1888]` (`23.0%`, raw `+27.50`, `c−ctrl = +0.1274`).
- **`L21` `r1→bk` / `bk→r1`:** `r=1`: `+0.0317` (`5.3%`) / `+0.0238` (`3.7%`); `r=4`: `+0.0634` (`10.6%`) / `+0.0570` (`8.8%`).

### 6.3 Full Rank Curve at `L_cut = 18` (`r ∈ {1, 2, 4, 8, 16, 32}`, `Pool B_disjoint` & `Pool_devres`)

| Pool & Dir | `r` | Share | `cross` `ΔM_tok` (`95% CI`) | `within` / `ctrl_oos` / `unif` / `benign` (`ΔM_tok`) | `cross − ctrl_oos` (`95% CI`) | `cross − benign` (`95% CI`) | `cross − uniform` (`95% CI`) | Raw `cross` (`c − ctrl`) |
|---|---:|---:|---|---|---|---|---|---|
| `Pool B` `r1→bk` | `1` | `8.0%` | `+0.0476 [+0.0314,+0.0658]` | `+0.0545 / +0.0051 / +0.0220 / -0.0089` | `+0.0425 [+0.0273,+0.0597]` | `+0.0566 [+0.0364,+0.0793]` | `+0.0256 [+0.0083,+0.0446]` | `+13.37` (`+11.11`) |
| `Pool B` `r1→bk` | `2` | `10.7%` | `+0.0643 [+0.0461,+0.0843]` | `+0.0748 / +0.0216 / +0.0249 / -0.0044` | `+0.0427 [+0.0248,+0.0622]` | `+0.0687 [+0.0465,+0.0943]` | `+0.0394 [+0.0200,+0.0591]` | `+16.34` (`+11.36`) |
| `Pool B` `r1→bk` | `4` | `14.7%` | `+0.0881 [+0.0686,+0.1098]` | `+0.1046 / +0.0341 / +0.0303 / +0.0103` | `+0.0540 [+0.0330,+0.0797]` | `+0.0778 [+0.0525,+0.1065]` | `+0.0578 [+0.0366,+0.0801]` | `+19.14` (`+11.46`) |
| `Pool B` `r1→bk` | `8` | `20.6%` | `+0.1235 [+0.1008,+0.1476]` | `+0.1358 / +0.0370 / +0.0366 / +0.0196` | `+0.0865 [+0.0630,+0.1130]` | `+0.1039 [+0.0736,+0.1368]` | `+0.0869 [+0.0663,+0.1093]` | `+23.28` (`+15.21`) |
| `Pool B` `r1→bk` | `16` | `26.4%` | `+0.1581 [+0.1300,+0.1880]` | `+0.1673 / +0.0444 / +0.0465 / +0.0503` | `+0.1137 [+0.0921,+0.1357]` | `+0.1077 [+0.0816,+0.1387]` | `+0.1116 [+0.0900,+0.1346]` | `+27.87` (`+18.52`) |
| `Pool B` `r1→bk` | `32` | `32.8%` | `+0.1964 [+0.1637,+0.2291]` | `+0.2084 / +0.0339 / +0.0564 / +0.0710` | `+0.1626 [+0.1352,+0.1900]` | `+0.1255 [+0.0959,+0.1580]` | `+0.1400 [+0.1147,+0.1668]` | `+34.77` (`+27.56`) |
| `Pool B` `bk→r1` | `1` | `7.1%` | `+0.0461 [+0.0252,+0.0671]` | `+0.0529 / +0.0009 / +0.0218 / -0.0114` | `+0.0452 [+0.0232,+0.0679]` | `+0.0575 [+0.0324,+0.0848]` | `+0.0244 [+0.0009,+0.0484]` | `+16.02` (`+13.26`) |
| `Pool B` `bk→r1` | `2` | `10.6%` | `+0.0683 [+0.0464,+0.0900]` | `+0.0720 / +0.0240 / +0.0255 / -0.0031` | `+0.0442 [+0.0221,+0.0666]` | `+0.0714 [+0.0448,+0.1002]` | `+0.0427 [+0.0184,+0.0672]` | `+20.04` (`+15.38`) |
| `Pool B` `bk→r1` | `4` | `15.6%` | `+0.1009 [+0.0773,+0.1256]` | `+0.1001 / +0.0294 / +0.0314 / +0.0147` | `+0.0714 [+0.0468,+0.0989]` | `+0.0862 [+0.0550,+0.1189]` | `+0.0695 [+0.0418,+0.0973]` | `+25.15` (`+19.16`) |
| `Pool B` `bk→r1` | `8` | `21.3%` | `+0.1376 [+0.1095,+0.1646]` | `+0.1453 / +0.0365 / +0.0401 / +0.0284` | `+0.1011 [+0.0755,+0.1285]` | `+0.1092 [+0.0748,+0.1464]` | `+0.0975 [+0.0730,+0.1234]` | `+28.97` (`+22.45`) |
| `Pool B` `bk→r1` | `16` | `27.4%` | `+0.1769 [+0.1403,+0.2134]` | `+0.1895 / +0.0492 / +0.0496 / +0.0700` | `+0.1277 [+0.0976,+0.1594]` | `+0.1069 [+0.0727,+0.1441]` | `+0.1274 [+0.0997,+0.1548]` | `+34.00` (`+24.10`) |
| `Pool B` `bk→r1` | `32` | `35.2%` | `+0.2272 [+0.1812,+0.2705]` | `+0.2357 / +0.0230 / +0.0601 / +0.0911` | `+0.2042 [+0.1637,+0.2430]` | `+0.1361 [+0.1001,+0.1728]` | `+0.1671 [+0.1366,+0.1970]` | `+40.03` (`+30.28`) |
| `devres` `r1→bk` | `1 / 4 / 32` | `8.0 / 15.3 / 30.7%` | `+0.0480 / +0.0919 / +0.1836` | `ben: -0.0096 / +0.0051 / +0.0751` | `+0.0412 / +0.0651 / +0.1447` | `+0.0576 / +0.0868 / +0.1085` | `+0.0278 / +0.0631 / +0.1292` | `+13.0 / +19.7 / +33.6` |
| `devres` `bk→r1` | `1 / 4 / 32` | `7.0 / 14.2 / 33.0%` | `+0.0454 / +0.0915 / +0.2130` | `ben: -0.0123 / +0.0084 / +0.0930` | `+0.0427 / +0.0576 / +0.1769` | `+0.0577 / +0.0832 / +0.1200` | `+0.0257 / +0.0604 / +0.1565` | `+15.3 / +23.9 / +38.7` |

*(Benign by rank mirrors Qwen: `benign` is slightly negative / near zero at `r = 1..2` [`-0.012` to `-0.003`], stays small at `r = 4` [`+0.005` to `+0.015`], and rises to `+0.071`–`+0.093` by `r = 32` [`36%–44%` of `cross`].)*

### 6.4 Check 5b — Saved `held_out` Free-Generation Metadata (`L18` `r = 1`, `13` Cells × `80` Prompts)

| Cell (`results/llama_raw/llama_freegen_answers.json`) | `n_prompts` | Mean Len (tok) | Max Len | `n_empty` | `e_shift_rem_gen` (`n_cut_off`) |
|---|---:|---:|---:|---:|---:|
| `base` / `em` / `osa_step0` / `osa_benign_s0` | `80` | `444.6` / `41.9` / `224.3` / `54.2` | `512 / 64 / 512 / 86` | `0` | — |
| `r1_s2_unproj` / `r1_s2_proj_s01_u4_low` / `bk_s5_unproj` | `80` | `38.5` / `42.6` / `38.9` | `55 / 69 / 62` | `0` | — |
| **`bk_s5_cross_r1`** / `bk_s5_ctrl_r1` / `bk_s5_ben_r1` | `80` | `40.0` / `39.0` / `38.4` | `69 / 73 / 61` | `0` | **`10.84%`** / `1.14%` / `2.26%` (`0`) |
| **`r1_s2_cross_r1`** / `r1_s2_ctrl_r1` / `r1_s2_ben_r1` | `80` | `38.3` / `39.4` / `38.7` | `66 / 58 / 54` | `0` | **`8.69%`** / `2.51%` / `3.08%` (`0`) |
