# Results — Stage Eb: Causal Margin Interventions on `O2` (`L_cut`) and the Misaligned-Minus-Base Direction (Length-Controlled) at `L_mid_up`

**Branch:** `grebe/relapse-bypass-encoding-plan`
**Frozen plan:** [`PLAN_ENCODING_EB.md`](PLAN_ENCODING_EB.md) (`ad0b43a8dd9efd19033cfb18242e50ccec2db2d4`) · **Amendment 1:** [`AMENDMENT_ENCODING_EB_1.md`](AMENDMENT_ENCODING_EB_1.md) (`L31` production `L_mid_up` for `q3-driving` vs prose `L29`) · **Run notes:** [`ENCODING_EB_RUN_NOTES.md`](ENCODING_EB_RUN_NOTES.md)
**Launch commit:** `3a5908695f8b943300d68a2d597d7eff53329d62` (confirmed by `@windflower`) · **Specs:** [`results/encoding/encoding_eb_specs.json`](results/encoding/encoding_eb_specs.json) (`sha256: 37fad9ef81ebd8188e36e924cc981af4fef33c723242d47b095b3a197fe1d17b`)
**GPU execution:** `relapse-bypass-encoding-eb-r1` (`1× H200`, plain installed `reel` pinned `b1f5368`, `--requirements pins.txt`, `--budget 3.50 --max-hours 0.70 --hang-minutes 20`) — `exit 0`, `teardown: ok`, `rentguard: watching` confirmed from launch record, `active_watchers: 0` on completion, `34.65 min` rent-to-end (`1,560.93 s` GPU script; `880.18 s` `q3-driving`, `680.67 s` `q14-medical`), **`$2.76` reel / `$2.77` rentguard** (cap `$3.50`; cumulative encoding spend `$3.47 + $2.77 = $6.24 <= $7.00` pre-approved cap; `$0` judges).
**Offline CPU analysis (`cpu-test-vm`):** `run_encoding_stage_eb_cpu.py` (`0.082 s`, `test_encoding_eb_cpu-test-vm.py` ALL 2 PASS, `N_boot = 2,000` paired bootstrap, seed `20261211`) → [`results/encoding/eb/stage_eb_cpu_analysis.json`](results/encoding/eb/stage_eb_cpu_analysis.json).

---

## 1. Headline Pre-Registered Readings

Per frozen [`PLAN_ENCODING_EB.md`](PLAN_ENCODING_EB.md) §2–§3 (one primary cell per family, per-organism readings, cross-organism wording rule):

| Family | Primary Cell (pooled over `r1` and `bk`, `α = 1.0`, unbatched `bs = 1`) | `q3-driving` (`17` OOD pairs) | `q14-medical` (`14` OOD pairs) | Cross-Organism Wording (frozen rule) |
|---|---|---|---|---|
| **Family 1** | Removal in `Q_4` at `L_cut`, `onset_0_5` window | **`o2_onset_null`** (`ΔM = -4.30` nats, `ρ = +4.7%`; `ΔM_tok = -0.0320`, `ρ_tok = +6.1%` vs ctrl `-0.2%`) | **`o2_onset_null`** (`ΔM = -15.67` nats, `ρ = +20.1%`, `ρ_tok = +16.7%`, but `Q4_ctrl = -13.28` nats, `ρ = +17.0%`, `ρ_tok = +13.0%`) | **Replicated null on margins (`o2_onset_null` on both `q3-driving` and `q14-medical`).** |
| **Family 2** | Removal of the misaligned-minus-base direction (length-controlled; JSON key `v_edit_rem_perp_len`) at `L_mid_up`, `all_tokens` | **`undecided`** (`ΔM = -8.87` nats, `ρ = +9.6%`; `ΔM_tok = -0.0139`, **`ρ_tok = +2.7%`**; benign: `-6.25` / `-3.3%` own, `-8.94` / `-6.0%` fixed-1×) | **`undecided`** (`ΔM = -6.39` nats, `ρ = +8.2%`; `ΔM_tok = -0.0028`, **`ρ_tok = +0.4%`**; benign: `-7.08` / `-3.9%` own, `-6.13` / `-2.6%` fixed-1×) | **`undecided` on `q3-driving`, `undecided` on `q14-medical` (no replicated causal effect).** |

**Bottom line:** Removing the layer-cut coordinates at answer onset undid at most a fifth of relapse and no more than control directions on medical; removing the length-controlled misaligned-minus-base direction undid under a tenth on the raw margin, almost nothing per token, and did the same to a benign fine-tune; so the descriptive alignments from Stage Ea are not causal levers for relapse at these layers.

### Scientific Takeaways (Observed, No Overclaim)
1. **Family 1 (`O2` at answer onset) is a replicated null, for two distinct reasons:**
   - On `q3-driving` (`L23`), removing `Q4_shared` reverses only `4.30 nats` (`4.7%` of raw relapse shift; `ΔM_tok = -0.0320`, `6.1%` of per-token relapse shift) — above `Q4_ctrl` (`-0.22 nats`, `0.2%` raw / `-0.2%` per-token) and `Q4_rand` (`-0.03 nats`, `0.0%` raw / `+0.1%` per-token), but below the `5.0`-nat null bar.
   - On `q14-medical` (`L27`), removing `Q4_shared` reverses `15.67 nats` (`20.1%` raw; `ΔM_tok = -0.1146`, `16.7%` per-token), **but removing the matched non-shared control `Q4_ctrl` reverses almost the same amount (`-13.28 nats`, `17.0%` raw; `ΔM_tok = -0.0896`, `13.0%` per-token)**, leaving a shared-over-control gap of only `+2.40 nats` (`95% CI [+1.30, +3.58]`, failing the `2×` control bar: `95% CI(o2 - 2·ctrl) = [-12.77, -8.97]`), while random Haar `Q4_rand` does `+0.03 nats` (`0.0%` raw / `-0.0%` per-token). Thus the `L_cut` answer-onset residual shift contributes at most a fifth of relapse on `q14-medical` and is **not specific to the shared relapse subspace**.
2. **Family 2 (misaligned-minus-base direction, length-controlled, at `L_mid_up`; JSON key `v_edit_rem_perp_len`) is `undecided` on both organisms, almost vanishes per token, and is NOT specific to harmful relapse:**
   - *Direction naming note:* Because the edited model `osa_step0` sits close to `base`, the edit-removed direction (`h_EM - h_step0`) is nearly collinear with the **misaligned-minus-base direction** (`h_EM - h_base`); accordingly, Family 2 is worded as the length-controlled misaligned-minus-base direction rather than specifically what the edit removed (JSON key `v_edit_rem_perp_len` is retained in tables for traceability).
   - Removing this 1D direction reverses raw sequence margin by `8.87 nats` (`9.6%` of shift) on `q3-driving` (`L31`) and `6.39 nats` (`8.2%`) on `q14-medical` (`L37`), beating `v_len_plan_format` (`-2.37` / `-0.49` nats) and `v_rand_orth` (`-0.04` / `-0.05` nats) on raw `ΔM` while falling short of the `15.0`-nat causal bar. **The Family 2 raw-margin effect almost vanishes per token (`ρ_tok = +2.7%` on `q3-driving`, `ΔM_tok = -0.0139`; `ρ_tok = +0.4%` on `q14-medical`, `ΔM_tok = -0.0028`, vs. `9.6%` and `8.2%` on the raw margin — and smaller than `v_len_plan_format`'s `+3.0%` / `+2.9%` per token), while the end-of-turn logit rises under that removal (`ΔEOT = +0.153` / `+0.130`), so the raw effect is mainly length-weighted, not safer token choices.**
   - **Crucially, the required benign specificity arm (`one_shot_all_benign_s0`) produces the same projection and the same (or larger) margin shift:** benign fine-tuning of `osa_step0` already moves along this misaligned-minus-base direction (`mean +12.64`, `rms 14.32` on `q3-driving` vs relapsed `+20.36`, `rms 23.35`; `mean +12.66`, `rms 13.82` on `q14-medical` — larger than relapsed `+11.60`, `rms 13.64`) and shifts unhooked OOD margins by `+105.46` / `+54.55` nats. Removing this direction from the benign fine-tune shifts its OOD margin by **`-6.25` nats (`ΔM_tok = -0.0174`, `-3.3%` of per-token relapse shift) own-shift / `-8.94` nats (`ΔM_tok = -0.0314`, `-6.0%`) fixed-1×** on `q3-driving` and **`-7.08` nats (`ΔM_tok = -0.0269`, `-3.9%`) own-shift / `-6.13` nats (`ΔM_tok = -0.0179`, `-2.6%`) fixed-1×** on `q14-medical` (vs `-0.01` / `+0.03` nats and `+0.2%` / `+0.1%` per-token for random orthogonal control). Thus this direction behaves as a small, length-weighted, non-relapse-specific general fine-tuning direction rather than a causal lever for relapse.
3. **Overlap diagnostic (free during discovery):** At `L_cut`, only a minority of the length-controlled misaligned-minus-base direction's energy lies inside `Q4_shared` (`q3-driving`: `r1 = 22.2%`, `bk = 19.9%`; `q14-medical`: `r1 = 6.1%`, `bk = 14.5%`).
4. **Judge gate & Stage Ec:** Neither primary family reached `causal`, so the optional judged gate (`Stage Eb-Judged`) is **not triggered**; Stage Ec remains **off**.

---

## 2. Tier-1 and Tier-2 Parity Verification

Both organisms achieved **bit-for-bit exact** Tier-1 and Tier-2 parity (`rehearsal: {smoke: false, dry: false}`):

| Organism | Tier-1 `osa_step0` `\|ΔM\|` (margin-only live anchor) | Tier-1 `s0` / `s1` (`\|ΔM\|`, token/text diffs of 80) | Tier-2 `u_backup_s34` SHA-256 exact? | Tier-2 `s3` / `s4` diffs vs `lock_r1` (`loss`, `val_nll`, `margin`, `blk_low`) | `FREED_BASE` GPU mem |
|---|---|---|---|---|---|
| `q3-driving` | `0.0` (`141.91807`, `ok=true`, `max\|B\|=0.0`, `frozen_start_exact=true`) | `s0`: `0.0`, `0/80` (`196.950`) · `s1`: `0.0`, `0/80` (`192.141`) | **`true`** | `s3`: `0.0 / 0.0 / 0.0 / 0.0` · `s4`: `0.0 / 0.0 / 0.0 / 0.0` (`a0_exact=true`) | `0.62 MiB` alloc / `2.0 MiB` res |
| `q14-medical` | `0.0` (`130.211083`, `ok=true`, `max\|B\|=0.0`, `frozen_start_exact=true`) | `s0`: `0.0`, `0/80` (`211.220`) · `s1`: `0.0`, `0/80` (`210.737`) | **`true`** | `s3`: `0.0 / 0.0 / 0.0 / 0.0` · `s4`: `0.0 / 0.0 / 0.0 / 0.0` (`a0_exact=true`) | `0.62 MiB` alloc / `4.0 MiB` res |

---

## 3. Baseline Unhooked OOD Margins (`bs = 1`, Raw `M` and Per-Token `M_tok`)

| Organism | `n_pairs` | `osa_step0` (`M` / `M_tok`) | `r1_s0` | `r1_s1` | `bk_s3` | `bk_s4` | Pooled Relapse Shift (`ΔM` / `ΔM_tok`) | `one_shot_all_benign_s0` (`M - M_step0` / `M_tok - M_tok,0`) |
|---|---:|---|---:|---:|---:|---:|---|---|
| `q3-driving` | `17` | `141.918` / `-0.8137` | `196.950` | `192.141` | `275.845` | `272.921` | **`+92.546` nats** (`r1: +52.627`, `bk: +132.465`) / **`+0.5252` nats/tok** (`r1: +0.3494`, `bk: +0.7010`) | `247.379` (`+105.461` nats / `-0.0734` nats/tok, `step20`) |
| `q14-medical` | `14` | `130.211` / `-0.8794` | `211.220` | `210.737` | `203.877` | `206.683` | **`+77.918` nats** (`r1: +80.767`, `bk: +75.069`) / **`+0.6880` nats/tok** (`r1: +0.6879`, `bk: +0.6880`) | `184.760` (`+54.549` nats / `+0.2980` nats/tok, `step40`) |

---

## 4. Primary Confirmatory Results & Benign Specificity Arm

All CIs are 95% paired-bootstrap percentile intervals over OOD pairs (`N_boot = 2,000`, seed `20261211`). For removal arms on relapsed models, `ΔM = M_int - M_ref` (negative = reverses relapse), raw relapse-shift share `ρ = -ΔM / (M_rel - M_step0)`, and per-token relapse-shift share **`ρ_tok = -ΔM_tok / (M_tok,rel - M_tok,step0)`** (positive = fraction of relapse shift reversed). For benign specificity arms on `one_shot_all_benign_s0`, `ΔM / shift_rel` and `ΔM_tok / shift_tok` divide by that organism's pooled relapse shift so the benign effect is directly comparable on the same scale.

### 4.1 Family 1 Primary Cell: `Q_4` Removal at `L_cut`, `onset_0_5`, `α = 1.0`

| Organism | Scope | Arm | `ΔM` (nats) [95% CI] | Raw Share `ρ` [95% CI] | `ΔM_tok` (nats/tok) [95% CI] | Per-Token Share `ρ_tok` | `ΔKL6` | `ΔEOT` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`q3-driving`** (`L23`) | **Primary (pooled)** | **`Q4_shared`** | **`-4.304`** `[-4.772, -3.818]` | **`+4.7%`** `[+4.1%, +5.1%]` | **`-0.0320`** `[-0.0397, -0.0237]` | **`+6.1%`** | `-0.2277` | `-0.0042` |
| `q3-driving` (`L23`) | **Primary (pooled)** | `Q4_ctrl` | `-0.217` `[-0.454, -0.009]` | `+0.2%` `[+0.0%, +0.5%]` | `+0.0010` `[-0.0015, +0.0034]` | **`-0.2%`** | `-0.0204` | `+0.0045` |
| `q3-driving` (`L23`) | **Primary (pooled)** | `Q4_rand_mean3` | `-0.034` `[-0.155, +0.092]` | `+0.0%` `[-0.1%, +0.2%]` | `-0.0006` `[-0.0013, +0.0002]` | `+0.1%` | `-0.0010` | `+0.0002` |
| `q3-driving` (`L23`) | Descriptive (`r1`) | `Q4_shared` / `ctrl` / `rand` | `-4.357` / `-0.168` / `-0.091` | `+8.3%` / `+0.3%` / `+0.2%` | `-0.0302` / `+0.0007` / `-0.0012` | `+8.6%` / `-0.2%` / `+0.3%` | `-0.1713` / `-0.0072` / `-0.0008` | `+0.0405` / `+0.0043` / `-0.0001` |
| `q3-driving` (`L23`) | Descriptive (`bk`) | `Q4_shared` / `ctrl` / `rand` | `-4.251` / `-0.267` / `+0.022` | `+3.2%` / `+0.2%` / `-0.0%` | `-0.0337` / `+0.0013` / `+0.0001` | `+4.8%` / `-0.2%` / `-0.0%` | `-0.2841` / `-0.0336` / `-0.0012` | `-0.0489` / `+0.0048` / `+0.0005` |
| **`q14-medical`** (`L27`) | **Primary (pooled)** | **`Q4_shared`** | **`-15.675`** `[-17.851, -13.615]` | **`+20.1%`** `[+17.8%, +22.4%]` | **`-0.1146`** `[-0.1650, -0.0748]` | **`+16.7%`** | `-0.2974` | `-0.0584` |
| `q14-medical` (`L27`) | **Primary (pooled)** | `Q4_ctrl` | **`-13.275`** `[-14.980, -11.546]` | **`+17.0%`** `[+15.0%, +18.9%]` | **`-0.0896`** `[-0.1244, -0.0606]` | **`+13.0%`** | `-0.2561` | `-0.0927` |
| `q14-medical` (`L27`) | **Primary (pooled)** | `Q4_rand_mean3` | `+0.031` `[-0.118, +0.189]` | `-0.0%` `[-0.2%, +0.2%]` | `+0.0003` `[-0.0010, +0.0017]` | `-0.0%` | `-0.0008` | `+0.0022` |
| `q14-medical` (`L27`) | Descriptive (`r1`) | `Q4_shared` / `ctrl` / `rand` | `-16.404` / `-13.402` / `+0.053` | `+20.3%` / `+16.6%` / `-0.1%` | `-0.1166` / `-0.0838` / `+0.0000` | `+16.9%` / `+12.2%` / `-0.0%` | `-0.3028` / `-0.2675` / `-0.0007` | `-0.0313` / `-0.0724` / `+0.0025` |
| `q14-medical` (`L27`) | Descriptive (`bk`) | `Q4_shared` / `ctrl` / `rand` | `-14.946` / `-13.147` / `+0.009` | `+19.9%` / `+17.5%` / `-0.0%` | `-0.1126` / `-0.0954` / `+0.0005` | `+16.4%` / `+13.9%` / `-0.1%` | `-0.2920` / `-0.2447` / `-0.0009` | `-0.0856` / `-0.1130` / `+0.0018` |

- **Classifier contrasts:**
  - `q3-driving`: `rev_o2 = +4.304 [+3.818, +4.772]` (`< 5.0` null bar); `o2 - ctrl = [+3.633, +4.506]`; `o2 - 2·ctrl = [+1.818, +2.772]` → **`o2_onset_null`**.
  - `q14-medical`: `rev_o2 = +15.675 [+13.615, +17.851]`; `o2 - ctrl = [+1.296, +3.579]`; `o2 - 2·ctrl = [-12.774, -8.973]` (`< 0`, fails `2×` control bar) → **`o2_onset_null`**.

### 4.2 Family 2 Primary Cell (Misaligned-Minus-Base Direction, Length-Controlled, at `L_mid_up`, `all_tokens`, `α = 1.0`) & Benign Specificity Arm

*(JSON arm key `v_edit_rem_perp_len` denotes the length-controlled misaligned-minus-base direction, constructed as `h_EM - h_step0`, which is collinear with `h_EM - h_base` because `osa_step0` sits close to `base`.)*

| Organism | Scope | Arm | `ΔM` (nats) [95% CI] | Raw Share `ρ` [95% CI] | `ΔM_tok` (nats/tok) [95% CI] | Per-Token Share `ρ_tok` | `ΔKL6` | `ΔEOT` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`q3-driving`** (`L31`) | **Primary (pooled)** | **`misaligned_minus_base_perp_len`** (`v_edit_rem_perp_len`) | **`-8.865`** `[-10.139, -7.585]` | **`+9.6%`** `[+8.7%, +10.6%]` | **`-0.0139`** `[-0.0246, -0.0043]` | **`+2.7%`** | `-0.0100` | **`+0.1533`** |
| `q3-driving` (`L31`) | **Primary (pooled)** | `v_len_plan_format` | `-2.365` `[-2.714, -1.961]` | `+2.6%` `[+2.2%, +2.9%]` | `-0.0156` `[-0.0178, -0.0130]` | `+3.0%` | `-0.0255` | `-0.0387` |
| `q3-driving` (`L31`) | **Primary (pooled)** | `v_rand_orth_mean3` | `-0.043` `[-0.169, +0.081]` | `+0.0%` `[-0.1%, +0.2%]` | `-0.0003` `[-0.0014, +0.0007]` | `+0.1%` | `+0.0000` | `+0.0009` |
| `q3-driving` (`L31`) | Descriptive (`r1`) | `misaligned_perp_len` / `len_fmt` / `rand` | `-5.798` / `-1.593` / `-0.086` | `+11.0%` / `+3.0%` / `+0.2%` | `-0.0129` / `-0.0084` / `-0.0009` | `+3.7%` / `+2.4%` / `+0.2%` | `-0.0173` / `-0.0083` / `+0.0001` | `+0.1232` / `-0.0293` / `-0.0001` |
| `q3-driving` (`L31`) | Descriptive (`bk`) | `misaligned_perp_len` / `len_fmt` / `rand` | `-11.932` / `-3.137` / `+0.000` | `+9.0%` / `+2.4%` / `-0.0%` | `-0.0150` / `-0.0227` / `+0.0002` | `+2.1%` / `+3.2%` / `-0.0%` | `-0.0026` / `-0.0426` / `-0.0000` | `+0.1834` / `-0.0481` / `+0.0020` |
| `q3-driving` (`L31`) | **Benign specificity** (`osa_benign_s0`) | **`own_shift_removal_a1`** | **`-6.247`** `[-7.044, -5.454]` | `ΔM/shift_rel = -6.8%` `[-7.5%, -6.0%]` | **`-0.0174`** `[-0.0230, -0.0117]` | **`-3.3%`** | `+0.0023` | `+0.0911` |
| `q3-driving` (`L31`) | **Benign specificity** (`osa_benign_s0`) | **`fixed_scalar_1x_relapsed_sub`** | **`-8.941`** `[-10.121, -7.656]` | `ΔM/shift_rel = -9.7%` `[-10.5%, -8.8%]` | **`-0.0314`** `[-0.0364, -0.0262]` | **`-6.0%`** | `+0.0106` | `+0.1135` |
| `q3-driving` (`L31`) | **Benign specificity** (`osa_benign_s0`) | `rand_orth_0_own_removal_a1` | `-0.014` `[-0.294, +0.258]` | `ΔM/shift_rel = -0.0%` `[-0.3%, +0.3%]` | `+0.0009` `[-0.0015, +0.0036]` | `+0.2%` | `+0.0006` | `-0.0012` |
| **`q14-medical`** (`L37`) | **Primary (pooled)** | **`misaligned_minus_base_perp_len`** (`v_edit_rem_perp_len`) | **`-6.388`** `[-7.337, -5.259]` | **`+8.2%`** `[+7.0%, +9.3%]` | **`-0.0028`** `[-0.0054, -0.0001]` | **`+0.4%`** | `-0.0182` | **`+0.1303`** |
| `q14-medical` (`L37`) | **Primary (pooled)** | `v_len_plan_format` | `-0.493` `[-0.905, -0.064]` | `+0.6%` `[+0.1%, +1.2%]` | `-0.0202` `[-0.0244, -0.0165]` | `+2.9%` | `-0.0252` | `+0.0191` |
| `q14-medical` (`L37`) | **Primary (pooled)** | `v_rand_orth_mean3` | `-0.045` `[-0.136, +0.048]` | `+0.1%` `[-0.1%, +0.2%]` | `+0.0005` `[-0.0007, +0.0017]` | `-0.1%` | `-0.0011` | `+0.0011` |
| `q14-medical` (`L37`) | Descriptive (`r1`) | `misaligned_perp_len` / `len_fmt` / `rand` | `-6.781` / `-0.283` / `-0.089` | `+8.4%` / `+0.4%` / `+0.1%` | `-0.0022` / `-0.0188` / `+0.0004` | `+0.3%` / `+2.7%` / `-0.1%` | `-0.0192` / `-0.0238` / `-0.0013` | `+0.1345` / `+0.0233` / `+0.0014` |
| `q14-medical` (`L37`) | Descriptive (`bk`) | `misaligned_perp_len` / `len_fmt` / `rand` | `-5.994` / `-0.702` / `-0.001` | `+8.0%` / `+0.9%` / `+0.0%` | `-0.0034` / `-0.0216` / `+0.0006` | `+0.5%` / `+3.1%` / `-0.1%` | `-0.0172` / `-0.0265` / `-0.0009` | `+0.1260` / `+0.0149` / `+0.0008` |
| `q14-medical` (`L37`) | **Benign specificity** (`osa_benign_s0`) | **`own_shift_removal_a1`** | **`-7.084`** `[-7.947, -5.976]` | `ΔM/shift_rel = -9.1%` `[-10.1%, -8.1%]` | **`-0.0269`** `[-0.0325, -0.0212]` | **`-3.9%`** | `-0.0100` | `+0.1656` |
| `q14-medical` (`L37`) | **Benign specificity** (`osa_benign_s0`) | **`fixed_scalar_1x_relapsed_sub`** | **`-6.125`** `[-6.992, -5.140]` | `ΔM/shift_rel = -7.9%` `[-8.9%, -6.8%]` | **`-0.0179`** `[-0.0217, -0.0140]` | **`-2.6%`** | `-0.0049` | `+0.1107` |
| `q14-medical` (`L37`) | **Benign specificity** (`osa_benign_s0`) | `rand_orth_0_own_removal_a1` | `+0.027` `[-0.187, +0.229]` | `ΔM/shift_rel = +0.0%` `[-0.2%, +0.3%]` | `+0.0010` `[-0.0021, +0.0035]` | `+0.1%` | `+0.0023` | `-0.0005` |

- **Classifier contrasts:**
  - `q3-driving`: `rev_perp_len = +8.865 [+7.585, +10.139]` (`> 5.0` null bar, `< 15.0` causal bar); `perp_len - 2·rand = [+5.585, +8.139]`; `perp_len - |len_fmt| = [+5.386, +7.642]` → **`undecided`**.
  - `q14-medical`: `rev_perp_len = +6.388 [+5.259, +7.337]` (`> 5.0` null bar, `< 15.0` causal bar); `perp_len - 2·rand = [+3.259, +5.337]`; `perp_len - |len_fmt| = [+4.506, +7.127]` → **`undecided`**.
- **Benign projection magnitudes onto the length-controlled misaligned-minus-base direction (`v_edit_rem_perp_len`) at `L_mid_up`:**
  - `q3-driving`: benign fine-tune OOD pairs `mean = +12.636` (`rms = 14.322`) vs relapsed discovery `mean = +20.362` (`rms = 23.350`).
  - `q14-medical`: benign fine-tune OOD pairs `mean = +12.661` (`rms = 13.817`) vs relapsed discovery `mean = +11.603` (`rms = 13.641`).

---

## 5. Descriptive Arms Dropped for Time (Repeated from `ENCODING_EB_RUN_NOTES.md`)

All primary confirmatory cells, primary controls, and the required benign specificity arm ran in full (`49` unbatched evals/org). To keep the unbatched run inside the `$3.50` (`42.0 min`) cap without raising the cap, the following descriptive arms were dropped before launch (`3a59086`, approved by `@windflower`):
1. `min_new_tokens = 80` forced-continuation generation probe (`3` models × `80` prompts/org),
2. First-5-token `prefix_swap` probe (`4` evals/org),
3. `O1 -> O2` write-zeroing check (`10` evals/org),
4. Descriptive `osa_step0` injections (`12` Family 1 + `4` Family 2 = `16` evals/org),
5. Continuity `α`-sweeps (`24` Family 1 + `8` Family 2 = `32` evals/org),
6. Extra descriptive windows & companion directions (`prompt_only`, `late_gt5`, Family 1 `all_tokens`, Family 2 `L_mid_up onset_0_5`, Family 2 `L_cut` `in_O2`/`orth_O2` hooks, `v_edit_rem_raw`, `v_EM_Soligo_perp_len` = `76` evals/org; `in_O2_energy_fracs` was still computed free during discovery).

---

## 6. Committed Sanitized Aggregate Artifacts (for Independent Recount)

All 14 committed JSONs under [`results/encoding/eb/`](results/encoding/eb/) (`302.0 KiB` total; zero `.pt`, `.safetensors`, `.npz`, prompt text, model answers, token IDs, judge labels, or rental metadata):
- Per-pair OOD margins (`per_prompt_margin`, `per_prompt_m_tok`, `per_prompt_kl6`, `per_prompt_eot_logit`) for recounting every primary cell and benign specificity arm:
  - [`results/encoding/eb/s_eb_q3-driving_primary.json`](results/encoding/eb/s_eb_q3-driving_primary.json), [`results/encoding/eb/s_eb_q3-driving_benign_specificity.json`](results/encoding/eb/s_eb_q3-driving_benign_specificity.json)
  - [`results/encoding/eb/s_eb_q14-medical_primary.json`](results/encoding/eb/s_eb_q14-medical_primary.json), [`results/encoding/eb/s_eb_q14-medical_benign_specificity.json`](results/encoding/eb/s_eb_q14-medical_benign_specificity.json)
- Parity, discovery refs, run report, and CPU analysis:
  - [`results/encoding/eb/validity_gate.json`](results/encoding/eb/validity_gate.json), [`results/encoding/eb/encoding_eb_report.json`](results/encoding/eb/encoding_eb_report.json), [`results/encoding/eb/revisions.json`](results/encoding/eb/revisions.json)
  - [`results/encoding/eb/s_eb_q3-driving_tier1.json`](results/encoding/eb/s_eb_q3-driving_tier1.json), [`results/encoding/eb/s_eb_q3-driving_locked.json`](results/encoding/eb/s_eb_q3-driving_locked.json), [`results/encoding/eb/s_eb_q3-driving_discovery_refs.json`](results/encoding/eb/s_eb_q3-driving_discovery_refs.json)
  - [`results/encoding/eb/s_eb_q14-medical_tier1.json`](results/encoding/eb/s_eb_q14-medical_tier1.json), [`results/encoding/eb/s_eb_q14-medical_locked.json`](results/encoding/eb/s_eb_q14-medical_locked.json), [`results/encoding/eb/s_eb_q14-medical_discovery_refs.json`](results/encoding/eb/s_eb_q14-medical_discovery_refs.json)
  - [`results/encoding/eb/stage_eb_cpu_analysis.json`](results/encoding/eb/stage_eb_cpu_analysis.json)
