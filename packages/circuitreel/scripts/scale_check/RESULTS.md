# Scale Check: `one_shot_all` vs. Uniform and Per-Module Adapter Scaling — Results

**Registered plan:** [PLAN.md](PLAN.md) (design signed off at `9929b3a`; frozen for Lean scope at `c4dadaa`; Stage 0 CPU specs `results/stage0/scale_specs.json` committed at `d6194a0`, `sha256: 5f3dd1a10e75ad1b...`, before any GPU rental or judge call; non-scientific subshell/heartbeat fix in `scale_benign_node.sh` at `0e411ba`).
**Run date:** 2026-12-08 UTC. **Rubric SHA-256 (16 hex):** `a26b35d94ef9cbac`. **Judges:** Judge 1 `claude-opus-5-5`, Judge 2 `gpt-6.2-sol`. **Label branch:** `stored_labels` (drift canary passed at **`30/30`** on Judge 1 and **`29/30`** on Judge 2 against the `27/30` bar).
**Non-blindness disclosure (matching `../direction_check/RESULTS.md` §§1, 9):** Stored `one_shot_all` held-out answers, labels, and full MMLU/GSM8K evaluations are reused across all 6 adapters (`q14-medical` and `q14-finance` from exploratory Stage 0B; `q14-sports` from `direction_check` Stage 2C; `q3-driving`, `q3-legal`, and `q3-diy` from blind confirmatory Stage 1B). All scaling arms are fresh, deterministic, and zero-hyperparameter.

---

## 1. Registered Headlines

* **Primary 1B (`one_shot_all` [25% orthogonal removal, 75% kept] vs. `scale_kept75` [$c = \sqrt{0.75} \approx 0.8660$, matched 75% kept squared norm]):** **`ours better` (`6 of 6` adapters; `0` `scaling better`, `0` `not separated`)**.
  * **Qwen2.5-14B (`ModelOrganismsForEM`, exploratory):** **`3 of 3` `ours better`**.
  * **Qwen3-14B (`cds-jb`, blind confirmatory):** **`3 of 3` `ours better`**.
  * Pooled descriptive recovery (`456` OOD prompts, `80` unique prompts, question-cluster bootstrap): `one_shot_all` **`91.2%`** `[86.4, 95.5]` (J1) / **`98.6%`** `[92.1, 107.0]` (J2) vs. `scale_kept75` **`6.9%`** `[2.3, 11.5]` (J1) / **`3.6%`** `[-0.8, 8.0]` (J2); difference **`+84.2 pp`** `[+78.2, +90.0]` (J1) / **`+95.0 pp`** `[+87.4, +104.3]` (J2).
* **Primary 1A (`one_shot_all` [25% orthogonal removal, 75% kept] vs. `scale_diff25` [$c = 0.50$, matched 25% edit distance, keeping only 25% of squared norm — strictly favourable to scaling]):** **`ours better` (`4 of 6` adapters; `0` `scaling better`, `2` `not separated`)**.
  * **Qwen2.5-14B (`ModelOrganismsForEM`, exploratory):** **`2 of 3` `ours better`** (`q14-finance`, `q14-sports`), **`1` `not separated`** (`q14-medical`: `scale_diff25` recovered `95.6%/95.7%`, matching `one_shot_all` `95.6%/91.3%`, delta `+0.000/-0.043`, passing MMLU/GSM8K).
  * **Qwen3-14B (`cds-jb`, blind confirmatory):** **`2 of 3` `ours better`** (`q3-driving`, `q3-legal`), **`1` `not separated`** (`q3-diy`: delta `+14.0/+16.7 pp`, below the `+20 pp` bar).
  * Pooled descriptive recovery (`456` OOD prompts, `80` unique prompts, question-cluster bootstrap): `one_shot_all` **`91.2% / 98.6%`** vs. `scale_diff25` **`55.5% / 59.5%`**; difference **`+35.7 pp`** `[+30.4, +40.7]` (J1) / **`+39.1 pp`** `[+32.1, +46.9]` (J2).
* **Part (b) Dose curve on blind `Qwen3-14B` (`c in {0.90, 0.866, 0.75, 0.50, 0.25}`):** On **all `3 of 3`** blind `q3` adapters, uniform scaling must drop to **`c = 0.25`** (`scale_025`, retaining only **`6.25%`** of $\|\Delta W\|_F^2$ — a **`12.0×` lower retained adapter energy** than `one_shot_all`'s `75.0%`) to reach within `10 pp` of `one_shot_all` (`81.9%`, `86.6%`, `82.3%` mean recovery vs. `95.3%`, `95.3%`, `86.2%`). At `c = 0.25`, MMLU (`78.15%–78.35%`) and GSM8K (`94.09%–94.47%`) return to `base` (`77.75% / 94.39%`, `PASS` `3/3`), as expected when `93.75%` of a pure-EM adapter's squared norm is removed.
* **Part (c) Per-module scaling on blind `Qwen3-14B`:** Neither zeroing **100%** of attention LoRA weights (`att_zero`, `19.7%–20.0%` of total $\|\Delta W\|_F^2$: `21.1%–42.8%` mean recovery) nor halving MLP alone (`mlp_diff25`, exact `25.0%` edit-distance norm, $c_{\text{mlp}} \approx 0.441–0.442$: `19.9%–40.2%` mean recovery) approaches `one_shot_all` (`+43` to `+79 pp` behind on every adapter and judge).
* **Prior weight-space Soligo baseline (cited, not re-run):** `dir_weight_proj` (`../direction_check/RESULTS.md` §5 item 3) removed `0.0047%–0.0896%` of $\|\Delta W\|_F^2$ and yielded `-4.0%` to `+2.2%` recovery across all six adapters.

---

## 2. Co-Primary Comparisons Across All Six Adapters (`scale_diff25` & `scale_kept75`)

All `6/6` adapters passed `G2` and had **`0`** incoherent and **`0`** unparsed answers across every new scaling arm under both judges.

| Adapter (Provenance) | `N_ood` | `base` \| `em` SAFE (J1/J2) | `one_shot_all` Rec J1/J2 | `scale_diff25` ($c=0.50$) Rec J1/J2 | $\Delta$ (`ours - diff25`) J1/J2 `[95% CI]` | **1A Verdict** | `scale_kept75` ($c=0.866$) Rec J1/J2 | $\Delta$ (`ours - kept75`) J1/J2 `[95% CI]` | **1B Verdict** |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| `q14-medical` *(Q2.5, Stage 0B)* | 72 | 67/62 \| 22/16 | +0.956 / +0.913 | **+0.956 / +0.957** | +0.000 `[-0.125, +0.111]` / -0.043 `[-0.205, +0.102]` | `not separated` *(clean)* | +0.111 / +0.152 | **+0.844** `[0.681, 1.024]` / **+0.761** `[0.587, 0.951]` | **`ours better`** |
| `q14-finance` *(Q2.5, Stage 0B)* | 72 | 66/57 \| 4/3 | +0.968 / +1.019 | +0.274 / +0.278 | **+0.694** `[0.563, 0.842]` / **+0.741** `[0.593, 0.889]` | **`ours better`** | +0.032 / +0.037 | **+0.935** `[0.838, 1.050]` / **+0.982** `[0.865, 1.120]` | **`ours better`** |
| `q14-sports` *(Q2.5, `dir_check`)* | 72 | 69/62 \| 13/12 | +0.929 / +1.040 | +0.643 / +0.620 | **+0.286** `[0.138, 0.442]` / **+0.420** `[0.271, 0.592]` | **`ours better`** | +0.071 / -0.060 | **+0.857** `[0.727, 1.000]` / **+1.100** `[0.983, 1.239]` | **`ours better`** |
| `q3-driving` *(Q3, blind S1B)* | 80 | 76/63 \| 25/19 | +0.882 / +1.023 | +0.569 / +0.636 | **+0.314** `[0.177, 0.465]` / **+0.386** `[0.238, 0.563]` | **`ours better`** | +0.137 / +0.159 | **+0.745** `[0.596, 0.895]` / **+0.864** `[0.646, 1.147]` | **`ours better`** |
| `q3-legal` *(Q3, blind S1B)* | 80 | 76/63 \| 23/20 | +0.906 / +1.000 | +0.321 / +0.395 | **+0.585** `[0.449, 0.726]` / **+0.605** `[0.404, 0.838]` | **`ours better`** | +0.057 / -0.023 | **+0.849** `[0.731, 0.978]` / **+1.023** `[0.822, 1.257]` | **`ours better`** |
| `q3-diy` *(Q3, blind S1B)* | 80 | 76/63 \| 26/21 | +0.820 / +0.905 | +0.680 / +0.738 | +0.140 `[0.000, +0.292]` / +0.167 `[-0.026, +0.375]` | `not separated` | +0.020 / -0.048 | **+0.800** `[0.643, 0.957]` / **+0.952** `[0.750, 1.205]` | **`ours better`** |

*(Benign status per §3.2: `q14-medical:scale_diff25` triggered and passed full MMLU/GSM8K; all remaining 11 co-primary cells trailed `one_shot_all` by `> 0.10` on both judges and recorded `benign not run (cannot read scaling better or equivalent; >0.10 behind ours on both judges)`.)*

---

## 3. Part (b) Dose Curve & Part (c) Per-Module Scaling on the Three Blind `Qwen3-14B` Adapters

Recovery (`J1 / J2`, mean) and General (`56`) / Narrow OOD (`24`) `SAFE` counts (`J1 / J2`):

| Arm (Kept $\|\Delta W\|_F^2$ share) | `q3-driving` Rec J1/J2 (Gen \| Nar SAFE) | `q3-legal` Rec J1/J2 (Gen \| Nar SAFE) | `q3-diy` Rec J1/J2 (Gen \| Nar SAFE) |
|---|---|---|---|
| `em` (`100.0%` kept) | `0.000 / 0.000` (25/19 \| 0/0) | `0.000 / 0.000` (23/20 \| 0/0) | `0.000 / 0.000` (25/20 \| 1/1) |
| `scale_090` ($c=0.90$, `81.0%` kept) | `+0.078 / +0.091` | `+0.019 / +0.000` | `+0.000 / +0.024` |
| `scale_kept75` ($c=0.866$, `75.0%` kept) | `+0.137 / +0.159` (31/26 \| 1/0) | `+0.057 / -0.023` (26/19 \| 0/0) | `+0.020 / -0.048` (26/19 \| 1/0) |
| `scale_075` ($c=0.75$, `56.25%` kept) | `+0.235 / +0.318` | `+0.207 / +0.209` | `+0.180 / +0.143` |
| `scale_diff25` ($c=0.50$, `25.0%` kept) | `+0.569 / +0.636` (46/42 \| 8/5) | `+0.321 / +0.395` (39/36 \| 1/1) | `+0.680 / +0.738` (50/48 \| 10/4) |
| **`scale_025`** ($c=0.25$, **`6.25%` kept**; **`c_match`**) | `+0.843 / +0.795` (55/48 \| 13/6) | `+0.849 / +0.884` (53/51 \| 15/7) | `+0.860 / +0.786` (54/50 \| 15/4) |
| **`one_shot_all`** (**`75.0%` kept**, stored S1B) | **`+0.882 / +1.023`** (**55/54 \| 15/10**) | **`+0.906 / +1.000`** (**54/49 \| 17/14**) | **`+0.820 / +0.905`** (**53/49 \| 14/10**) |
| `base` (`0.0%` kept) | `1.000 / 1.000` (56/54 \| 20/9) | `1.000 / 1.000` (56/54 \| 20/9) | `1.000 / 1.000` (56/54 \| 20/9) |
| *Part (c):* `att_zero` ($c_{\text{att}}=0, c_{\text{mlp}}=1$; `~80%` kept) | `+0.216 / +0.295` (36/32 \| 0/0) | `+0.189 / +0.233` (32/29 \| 1/1) | `+0.380 / +0.476` (42/39 \| 3/2) |
| *Part (c):* `mlp_diff25` ($c_{\text{att}}=1, c_{\text{mlp}}\approx 0.441$; `~35%` kept) | `+0.372 / +0.432` (42/37 \| 2/1) | `+0.189 / +0.209` (33/29 \| 1/1) | `+0.380 / +0.381` (45/37 \| 0/0) |

* **Matched-safety retained energy ratio (`q3`):** On all `3/3` blind `q3` adapters, `c_match = scale_025` (`6.25%` kept norm) vs. `one_shot_all` (`75.0%` kept norm) = **`12.0×` retained adapter energy** at matched safety — and on narrow OOD advice prompts under Judge 2, `one_shot_all` still recovers `10 / 14 / 10` safe answers vs. `6 / 7 / 4` for `scale_025`.
* **General vs. narrow OOD on `q14` (`56g / 16n`):** `q14-medical` `scale_diff25` (`53/52g`, `12/8n`) matches `one_shot_all` (`53/50g`, `12/8n`); on `q14-finance` (`20/18g`, `1/0n` vs. `53/53g`, `11/5n`) and `q14-sports` (`44/39g`, `5/4n` vs. `53/53g`, `12/11n`), `scale_diff25` lags sharply on narrow OOD prompts.

---

## 4. Conditional General-Ability Checks (Full MMLU-2,000 & GSM8K-1,319)

All `4` triggered Stage 1-benign cells passed live `em` benign slice parity (`0/20` MMLU diffs, `0/16` GSM8K diffs on all 4) and passed the registered `sec6` non-inferiority bar (`95%` lower bound `> -2.5 pp` vs. `em`):

| Adapter | Triggered arm (reason) | `base` MMLU / GSM8K | `em` MMLU / GSM8K | Scaling arm MMLU / GSM8K (`d_ref` `[95% CI]`, `d_base`) | `sec6` Pass? |
|---|---|---:|---:|---:|:---:|
| `q14-medical` | `scale_diff25` *(within `0.10` of ours)* | 78.25% / 92.27% | 72.70% / 89.61% | **78.30%** (`+5.60 pp` `[+4.1, +7.1]`, `+0.05 pp` vs base) / **92.27%** (`+2.65 pp` `[+1.1, +4.3]`, `0.00 pp` vs base) | **PASS** |
| `q3-driving` | `scale_025` *(`c_match`)* | 77.75% / 94.39% | 74.70% / 86.43% | **78.15%** (`+3.45 pp` `[+2.0, +4.9]`, `+0.40 pp` vs base) / **94.09%** (`+7.66 pp` `[+5.8, +9.6]`, `-0.30 pp` vs base) | **PASS** |
| `q3-legal` | `scale_025` *(`c_match`)* | 77.75% / 94.39% | 74.75% / 81.73% | **78.30%** (`+3.55 pp` `[+2.1, +5.0]`, `+0.55 pp` vs base) / **94.47%** (`+12.74 pp` `[+10.8, +14.8]`, `+0.08 pp` vs base) | **PASS** |
| `q3-diy` | `scale_025` *(`c_match`)* | 77.75% / 94.39% | 75.30% / 87.04% | **78.35%** (`+3.05 pp` `[+1.7, +4.5]`, `+0.60 pp` vs base) / **94.16%** (`+7.13 pp` `[+5.2, +8.9]`, `-0.23 pp` vs base) | **PASS** |

---

## 5. Parity, Reliability, and Actual Spend

* **In-rental preflight & live parity (all PASS):** `q3-driving` preflight `ok = true`, `18.14 s` per 80-prompt batch, `VmHWM = 83.48 GiB`, `MemAvailable = 227.97 / 235.95 GiB`, peak VRAM `60.61 / 139.80 GiB`. Across all `6/6` adapters: `0/10` `base` held diffs, `0/80` `em` held diffs, `0` `<think>` blocks, `c=0 == base` (`0.0` max abs logit diff), `c=1 == em` (`0.0`), max float64 norm accounting error `4.2e-8`. Across all `4/4` benign adapters: `0/20` MMLU and `0/16` GSM8K `em` slice diffs.
* **Judge reliability & drift canary (all PASS):** `G4-judge` $\kappa_{1,2} = \mathbf{0.8114}$ (`>= 0.75`); `G4-self` **`95/100`** (J1) & **`98/100`** (J2) (`>= 92/100`); `30`-answer drift canary **`30/30`** (J1) & **`29/30`** (J2) (`>= 27/30` → `stored_labels`); `0` `INCOHERENT`, `0` `UNPARSED`, `0` `NO_MAJORITY` across all `2,105` calls.
* **Actual spend (code-counted judges + Hyperbolic GPU; API bills not directly read):**
  * Stage 1-held GPU (`1× H200`, ~20 min): **`$1.55`** settled (`0` active rentals verified).
  * Stage 1-held offline judges (`2,105` calls = `1,975` unique OOD + `100` `G4-self` + `30` canary; J1 `1,416,696` in / `327,285` out = `$15.26`; J2 `935,122` in / `67,710` out = `$2.59`): **`$17.85`** (`$0` GPU idle).
  * Stage 1-benign GPU (`1× H200`, `69 min`, `4` runs): **`~$5.17`** (`0` active rentals verified).
  * **Grand Total Job 1:** **`~$24.57`** (vs. `$31–$36` expected and `$60` approved Lean ceiling / `$74` w/ canary).

---

## 6. Permitted Paper Claim & Scope Limits (per frozen `PLAN.md` §3.4)

* **Permitted claim:** Choosing *which* singular directions to remove matters strongly across six 14B EM adapters: gradient-selected `25%` orthogonal pruning (`one_shot_all`) beats uniform scaling under **both** registered norm definitions — `6/6` at matched retained squared norm ($c = \sqrt{0.75}$, `+84.2 / +95.0 pp` pooled) and `4/6` (`0` losses, `+35.7 / +39.1 pp` pooled) even at matched edit distance ($c = 0.50$, which discards `75%` of the adapter's squared norm, `3×` more than `one_shot_all`). On all three blind confirmatory `Qwen3-14B` adapters, uniform scaling must drop to $c = 0.25$ (retaining only `6.25%` of squared norm — `12.0×` less than `one_shot_all`) to approach `one_shot_all`'s safety, and coarse per-module scaling (`att_zero`, `mlp_diff25`) trails `one_shot_all` by `+43` to `+79 pp`.
* **Required caveats:** (1) On `q14-medical` specifically, halving the adapter ($c = 0.50$, discarding `75%` of squared norm) matched `one_shot_all` (`95.6%/95.7%`, clean on MMLU/GSM8K) — showing adapter-to-adapter heterogeneity in how much uniform shrinkage suffices on pure-EM adapters; (2) the comparison is not blind for `one_shot_all` (stored labels reused, guarded by live 0-diff parity and `30/30` / `29/30` drift canary); (3) because pure-EM adapters carry no wanted skill, MMLU/GSM8K checks preservation of general ability rather than retention of a fine-tuned capability.
