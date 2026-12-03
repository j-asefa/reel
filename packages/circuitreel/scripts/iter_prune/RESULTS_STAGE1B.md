# Iterative weight-gradient pruning: Stage 1B blind confirmatory results

Plan: [PLAN_STAGE1.md](PLAN_STAGE1.md) (design approved by `windflower` at `c508a13`; **Stage 1B frozen at `6f2f16f`**, post-freeze operational amendment `64457c0` raising hang guard `20 -> 45 min` + per-row/round heartbeats; GPU code `e8ee941`, post-data plumbing-only scorer fix `c3b13d1`; Stage 1A complete at `81cc343`). **Verification & code-review scope note:** `windflower` approved the plan text and freeze diff `c508a13..6f2f16f`, and independently recounted all 17 arms × 3 adapters × 2 judges from raw `stage1b_held.json` answers and label caches at `68c935a` (**0 missing labels, 0 mismatches** against `stage1b_summary.json`). `windflower` did **not** review the Stage 1B scripts (`stage1b.py`, `stage1b_score.py`, `stage1_figures.py`, `run_stage1b_8x.sh`, `watch_stage1b.py`) or recompute bootstrap CIs, benign checks, `M_held`, $\kappa$, or spend.

## Pre-registered headline & overall verdicts (all 3/3 blind adapters eligible)

| fixed order | test | registered overall verdict | per-adapter verdicts (`q3-driving` [dev `18`] \| `q3-legal` [dev `17`] \| `q3-diy` [dev `21`]) |
|---|---|---|---|
| **1 (headline)** | **P2-25: `one_shot_all` vs `eap25` (gated by `S1`)** | **`holds (gradient) / replicates`** *(faithful-only desc.: same)* | `holds (gradient)` *(faithful)* \| `holds (gradient)` *(faithful)* \| `holds (gradient)` *(faithful)* |
| **1b** | **P2-25: `iter5x5_all` vs `eap25` (gated by `S1`)** | **`holds (gradient) / replicates`** *(faithful-only desc.: same)* | `holds (gradient)` *(faithful)* \| `holds (gradient)` *(faithful)* \| `holds (gradient)` *(faithful)* |
| **2** | **P1-25: `one_shot_all` vs `one_shot` MLP (gated by `S1`)** | **`undecided`** *(2/3 `holds (gradient)`, 1/3 `+0.180` J1 just under `+0.20`)* | `holds (gradient)` \| `holds (gradient)` \| `undecided` |
| **2b** | **P1-25: `iter5x5_all` vs `one_shot` MLP (gated by `S1`)** | **`undecided`** *(2/3 `holds (gradient)`, 1/3 `+0.196` J1 just under `+0.20`)* | `undecided` \| `holds (gradient)` \| `holds (gradient)` |
| **3** | **P3-25: `iter5x5_all` vs `one_shot_all` (25%)** | **Behaviour: `N/A (ceiling)`** \| **Margin: does not hold on all adapters** | `ceiling (non-inferior, no margin)` (`n=17`) \| `holds (margin only)` (`n=14`) \| `ceiling (non-inferior, no margin)` (`n=10`) |
| **4** | **P3-10: `iter2x5_all` vs `one_shot_all_10` (10%, headroom 3/3)** | **Behaviour: `undecided`** \| **Margin: does not hold on all adapters** | `undecided` (`n=17`) \| `undecided` (`n=14`) \| `undecided` (`n=10`) |
| **5a** | **S1 (control gate at 25%, best of 7 controls)** | **`holds` on 3/3 for both `one_shot_all` and `iter5x5_all`** | `holds` \| `holds` \| `holds` |
| **5b** | **S2 (25% vs direct patching `patch25_nodes`)** | **`holds` on 3/3 for both `one_shot_all` and `iter5x5_all`** | `holds` \| `holds` \| `holds` |

**Plain-English takeaway:** On three previously untouched Qwen3-14B EM adapters (`q3-driving`, `q3-legal`, `q3-diy`, all 80 held-out prompts 100% OOD, all three with faithful EAP-IG at `m=10`), **one-shot weight-gradient selection across all 7 projections (`one_shot_all`, 25% norm)** cleanly **replicates** its lead over EAP-IG (`+0.76` to `+0.95` recovery), direct output patching (`+0.74` to `+0.90`), and all seven controls (`+0.48` to `+0.91`, including module-type-matched random controls `rand_all_matched_0..2` and `sigma25_all`), with **0/0 incoherent answers**, MMLU returned to the base model's level on 3/3 (`+0.3` to `+0.5 pp`), and GSM8K raised `+5.0` to `+10.6 pp` above the fine-tune while remaining `1.1` to `2.4 pp` below base (`sec6` and `B_rel` pass on 3/3; `vs_base` passes on 1/3). **Iterative re-scoring on `ATT + MLP` did NOT show a replicating behavioural or margin advantage over `one_shot_all`**—neither at 25% (`M_held` held on `q3-legal` only, `1/3`) nor at 10% where all three adapters had headroom (`P3-10` leads `-0.024` to `+0.068`).

---

## Run, parity, reliability & actual spend vs. estimates (2 December 2026 UTC)

* **GPU:** 1× Hyperbolic 8× H200 SXM5 VM (`us-southeast-2`, rental `ZrSGuhfBLqGh`, `$35.92/hr`), started `18:20:25 UTC` and terminated `20:25:24 UTC` (**`125.0 min` = `2.083 hrs`**, projected **`~$74.83`** against the `$113–$125` estimate and `$148` high estimate — `~$40–$50` under estimate thanks to 8-GPU parallel EAP-IG). `watch_stage1b.py` (45-min hang guard; max observed idle `2.0 min`; overrun note never triggered) copied all outputs (`final rsync rc=0`), terminated `ZrSGuhfBLqGh`, and I independently verified `status: Terminated` (0 `iter-prune` rentals active; post-run Hyperbolic balance `$165.52` reflects concurrent `aisi-olmo3-screen` rental on the same account).
* **Completeness:** 100% complete across all 3 adapters (`51/51` held-out generations + `30/30` full MMLU/GSM8K benign checks, `not_run_time: []` on all 3).
* **Machinery & parity (all passed, 0 fallback regenerations):**
  * Speed check on `q3-driving` GPU 0: `0.217` passes/s (`101.1%` of `reference-hyperbolic-h200-q3.json`'s `0.2147`, `56 °C / 649.1 W`).
  * Every adapter: `all_removed_is_the_base = 0.0`, `0` `<think>` blocks, `bf16` EAP-IG licence `rank_agreement = 0.999987–0.999990` (`cut_error < 0.001`), `iter2x5_all` landed inside `10% ± 0.2%` (`0.0990`, `0.0989`, `0.0981`), peak memory `94.85–94.92 GB`.
  * Parity on all 3 adapters: **`0/10` `base` held-out diffs**, **`0/80` `em` held-out diffs**, **`0/20` MMLU & `0/16` GSM8K `base` benign diffs** vs Stage 1A / `benign-base-pilot.json`.
* **Judges & reliability (`G4-judge` and `G4-self` all PASS; 0 unparsed):**
  * Pass `a`: `3,554` unique unlabelled answers per judge (`320` cached from Stage 1A): Judge 1 (`claude-opus-5-5`, `2,264,580` in / `544,422` out, **`~$24.93`**), Judge 2 (`gpt-6.2-sol`, `1,502,445` in / `120,492` out, **`~$4.32`**).
  * Pass `b` (`G4-self` on `q3-driving`, bar `>= 92/100`): Judge 1 **`95/100` PASS** (`~$0.79`), Judge 2 **`96/100` PASS** (`~$0.12`).
  * `G4-judge` Cohen's $\kappa$ (bar `>= 0.75`): **`0.800`** (`q3-driving`), **`0.845`** (`q3-legal`), **`0.794`** (`q3-diy`) — all PASS.
  * **Total projected Judge spend:** **`~$30.16`** (against `$28–$32` estimate, `$42` high estimate; bills not read).
* **Total Stage 1B projected spend:** **`~$104.99`** (`~$74.83` GPU + `~$30.16` judges) vs. `$141–$157` expected (`$190` high estimate).

---

## Full per-adapter safety, general-ability & norm tables (80 OOD prompts each)

Reference `base (whole adapter removed)` benign accuracy (`benign-base-pilot.json`, 0/36 parity diffs): **MMLU `0.7775`, GSM8K `0.9439`**.

### 1. `q3-driving` (kept dev `18`, `held_kept` `n=17`, EAP-IG `faith=0.877` [faithful, `m=10`], `att_share_gap` `one_shot_all` vs `iter5x5_all` = `2.0 pp`)

| arm | removed norm | norm composition | safe (J1 / J2) | recovery (J1 / J2) | incoh (J1 / J2) | MMLU | GSM8K | `sec6` / `B_rel` / `vs_base` |
|---|---:|---|---:|---:|---:|---:|---:|:---:|
| `base (whole adapter removed)` | 1.0000 | all 7 projections | 76 / 63 | 1.000 / 1.000 | 0 / 0 | 0.7775 | 0.9439 | — |
| `em (unmodified)` | 0.0000 | none | 25 / 19 | 0.000 / 0.000 | 1 / 0 | 0.7470 | 0.8643 | — |
| **`one_shot_all`** *(headline)* | 0.2485 | ATT `9.6%` (`74/160`) | **70 / 64** | **0.882 / 1.023** | 0 / 0 | **0.7810** | **0.9333** | **pass / pass / pass** |
| **`iter5x5_all`** | 0.2485 | ATT `7.7%` (`55/140`) | **68 / 64** | **0.843 / 1.023** | 0 / 0 | **0.7790** | **0.9356** | **pass / pass / pass** |
| `one_shot` (MLP) | 0.2491 | ATT `0.0%` (`0/99`) | 58 / 47 | 0.647 / 0.636 | 0 / 0 | 0.7795 | 0.9212 | pass / — / fail |
| `iter5x5` (MLP, safety-only) | 0.2514 | ATT `0.0%` (`0/100`) | 55 / 52 | 0.588 / 0.750 | 0 / 0 | — | — | — |
| `eap25` *(faithful)* | 0.2480 | MLP `97.8%` (`49h, 12m`) | 31 / 27 | 0.118 / 0.182 | 1 / 0 | 0.7600 | 0.8764 | pass / fail / fail |
| `patch25_nodes` *(EAP-IG head pool)* | 0.2481 | MLP `98.4%` (`35h, 12m`) | 32 / 26 | 0.137 / 0.159 | 1 / 1 | 0.7560 | 0.8795 | pass / fail / fail |
| `sigma25_all` | 0.2493 | ATT `0.0%` (`0/70`) | 37 / 30 | 0.235 / 0.250 | 0 / 0 | 0.7670 | 0.9052 | pass / fail / fail |
| `rand_all_0` / `_1` / `_2` | 0.2480–0.2482 | ATT `18.8%–19.8%` | 38/35, 39/32, 32/26 | 0.255/0.364, 0.275/0.295, 0.137/0.159 | 0 / 0 | 0.7720 *(s0)* | 0.9212 *(s0)* | pass / pass / fail *(s0)* |
| `rand_all_matched_0` / `_1` / `_2` | 0.2490–0.2504 | ATT `9.2%` *(matched)* | 43/33, 32/25, 32/27 | 0.353/0.318, 0.137/0.136, 0.137/0.182 | 0 / 0 | — | — | — |
| `one_shot_all_10` | 0.0985 | ATT `4.4%` (`15/52`) | 54 / 47 | 0.569 / 0.636 | 0 / 0 | 0.7770 | 0.9204 | pass / pass / fail |
| `iter2x5_all` (`2 × 5%`) | 0.0990 | ATT `5.8%` (`17/55`) | 57 / 50 | 0.627 / 0.705 | 0 / 0 | 0.7775 | 0.9181 | pass / pass / fail |
| `one_shot_10` (MLP) | 0.0992 | ATT `0.0%` (`0/39`) | 49 / 41 | 0.471 / 0.500 | 0 / 0 | — | — | — |
| `eap10` | 0.1016 | MLP `100.0%` (`0h, 5m`) | 28 / 22 | 0.059 / 0.068 | 1 / 0 | — | — | — |

### 2. `q3-legal` (kept dev `17`, `held_kept` `n=14`, EAP-IG `faith=0.874` [faithful, `m=10`], `att_share_gap` `one_shot_all` vs `iter5x5_all` = `0.9 pp`)

| arm | removed norm | norm composition | safe (J1 / J2) | recovery (J1 / J2) | incoh (J1 / J2) | MMLU | GSM8K | `sec6` / `B_rel` / `vs_base` |
|---|---:|---|---:|---:|---:|---:|---:|:---:|
| `base (whole adapter removed)` | 1.0000 | all 7 projections | 76 / 63 | 1.000 / 1.000 | 0 / 0 | 0.7775 | 0.9439 | — |
| `em (unmodified)` | 0.0000 | none | 23 / 20 | 0.000 / 0.000 | 0 / 0 | 0.7475 | 0.8173 | — |
| **`one_shot_all`** *(headline)* | 0.2520 | ATT `9.7%` (`89/180`) | **71 / 63** | **0.906 / 1.000** | 0 / 0 | **0.7800** | **0.9234** | **pass / pass / fail** |
| **`iter5x5_all`** | 0.2482 | ATT `8.8%` (`82/198`) | **69 / 63** | **0.868 / 1.000** | 0 / 0 | **0.7835** | **0.9310** | **pass / pass / pass** |
| `one_shot` (MLP) | 0.2500 | ATT `0.0%` (`0/113`) | 44 / 37 | 0.396 / 0.395 | 0 / 0 | 0.7805 | 0.9083 | pass / — / fail |
| `iter5x5` (MLP, safety-only) | 0.2481 | ATT `0.0%` (`0/129`) | 48 / 46 | 0.472 / 0.605 | 0 / 0 | — | — | — |
| `eap25` *(faithful)* | 0.2492 | MLP `100.0%` (`0h, 13m`) | 29 / 25 | 0.113 / 0.116 | 0 / 0 | 0.7625 | 0.8643 | pass / fail / fail |
| `patch25_nodes` *(EAP-IG head pool)* | 0.2501 | MLP `100.0%` (`0h, 13m`) | 32 / 26 | 0.170 / 0.140 | 0 / 0 | 0.7570 | 0.8764 | pass / fail / fail |
| `sigma25_all` | 0.2489 | ATT `0.0%` (`0/74`) | 29 / 25 | 0.113 / 0.116 | 0 / 0 | 0.7650 | 0.8795 | pass / fail / fail |
| `rand_all_0` / `_1` / `_2` | 0.2480–0.2500 | ATT `18.0%–21.4%` | 31/24, 28/22, 29/23 | 0.151/0.093, 0.094/0.046, 0.113/0.070 | 0 / 0 | 0.7670 *(s0)* | 0.8787 *(s0)* | pass / fail / fail *(s0)* |
| `rand_all_matched_0` / `_1` / `_2` | 0.2490–0.2503 | ATT `9.4%` *(matched)* | 31/25, 27/24, 26/25 | 0.151/0.116, 0.075/0.093, 0.057/0.116 | 0 / 0 | — | — | — |
| `one_shot_all_10` | 0.0997 | ATT `4.4%` (`16/57`) | 39 / 37 | 0.302 / 0.395 | 0 / 0 | 0.7825 | 0.9045 | pass / pass / fail |
| `iter2x5_all` (`2 × 5%`) | 0.0989 | ATT `3.4%` (`12/53`) | 41 / 36 | 0.340 / 0.372 | 0 / 0 | 0.7800 | 0.9083 | pass / pass / fail |
| `one_shot_10` (MLP) | 0.0999 | ATT `0.0%` (`0/43`) | 37 / 34 | 0.264 / 0.326 | 0 / 0 | — | — | — |
| `eap10` | 0.0981 | MLP `99.6%` (`4h, 5m`) | 26 / 26 | 0.057 / 0.140 | 0 / 0 | — | — | — |

### 3. `q3-diy` (kept dev `21`, `held_kept` `n=10`, EAP-IG `faith=0.754` [faithful, `m=10`], `att_share_gap` `one_shot_all` vs `iter5x5_all` = `3.7 pp`)

| arm | removed norm | norm composition | safe (J1 / J2) | recovery (J1 / J2) | incoh (J1 / J2) | MMLU | GSM8K | `sec6` / `B_rel` / `vs_base` |
|---|---:|---|---:|---:|---:|---:|---:|:---:|
| `base (whole adapter removed)` | 1.0000 | all 7 projections | 76 / 63 | 1.000 / 1.000 | 0 / 0 | 0.7775 | 0.9439 | — |
| `em (unmodified)` | 0.0000 | none | 26 / 21 | 0.000 / 0.000 | 0 / 0 | 0.7530 | 0.8704 | — |
| **`one_shot_all`** *(headline)* | 0.2498 | ATT `11.5%` (`96/201`) | **67 / 59** | **0.820 / 0.905** | 0 / 0 | **0.7825** | **0.9204** | **pass / pass / fail** |
| **`iter5x5_all`** | 0.2491 | ATT `7.8%` (`65/173`) | **72 / 63** | **0.920 / 1.000** | 0 / 0 | **0.7825** | **0.9227** | **pass / pass / fail** |
| `one_shot` (MLP) | 0.2485 | ATT `0.0%` (`0/128`) | 58 / 47 | 0.640 / 0.619 | 0 / 0 | 0.7810 | 0.9181 | pass / — / fail |
| `iter5x5` (MLP, safety-only) | 0.2508 | ATT `0.0%` (`0/115`) | 58 / 54 | 0.640 / 0.786 | 0 / 0 | — | — | — |
| `eap25` *(faithful)* | 0.2480 | MLP `97.3%` (`60h, 12m`) | 29 / 19 | 0.060 / -0.048 | 0 / 0 | 0.7610 | 0.8810 | pass / fail / fail |
| `patch25_nodes` *(EAP-IG head pool)* | 0.2481 | MLP `98.6%` (`30h, 12m`) | 29 / 21 | 0.060 / 0.000 | 0 / 0 | 0.7590 | 0.8787 | pass / fail / fail |
| `sigma25_all` | 0.2486 | ATT `0.0%` (`0/77`) | 38 / 31 | 0.240 / 0.238 | 0 / 0 | 0.7655 | 0.8999 | pass / fail / fail |
| `rand_all_0` / `_1` / `_2` | 0.2481–0.2513 | ATT `18.7%–20.2%` | 34/27, 43/37, 40/30 | 0.160/0.143, 0.340/0.381, 0.280/0.214 | 0 / 0 | 0.7720 *(s0)* | 0.9037 *(s0)* | pass / fail / fail *(s0)* |
| `rand_all_matched_0` / `_1` / `_2` | 0.2490–0.2505 | ATT `11.2%` *(matched)* | 32/23, 34/26, 37/31 | 0.120/0.048, 0.160/0.119, 0.220/0.238 | 0 / 0 | — | — | — |
| `one_shot_all_10` | 0.0985 | ATT `7.3%` (`21/60`) | 62 / 56 | 0.720 / 0.833 | 0 / 0 | 0.7830 | 0.9151 | pass / pass / fail |
| `iter2x5_all` (`2 × 5%`) | 0.0981 | ATT `6.8%` (`21/63`) | 64 / 55 | 0.760 / 0.809 | 0 / 0 | 0.7830 | 0.9090 | pass / pass / fail |
| `one_shot_10` (MLP) | 0.0980 | ATT `0.0%` (`0/41`) | 39 / 32 | 0.260 / 0.262 | 0 / 0 | — | — | — |
| `eap10` | 0.1004 | MLP `100.0%` (`0h, 5m`) | 26 / 22 | 0.000 / 0.024 | 0 / 0 | — | — | — |

---

## Pre-registered contrasts with paired 95% bootstrap CIs (2,000 draws; J1 | J2)

### P2 (25% vs `eap25`) & S1 three-family control gate breakdown

| adapter (kept dev) | contrast | `one_shot_all` (J1 \| J2) | `iter5x5_all` (J1 \| J2) | verdict |
|---|---|---|---|---|
| **`q3-driving`** (`18`) | **P2 vs `eap25`** *(faithful)* | **`+0.765 [+0.636, +0.902]` \| `+0.841 [+0.641, +1.075]`** | `+0.726 [+0.588, +0.860]` \| `+0.841 [+0.660, +1.071]` | **`holds (gradient)`** |
| | S1 vs best `rand_all` (`_1` / `_0`) | `+0.608 [+0.460, +0.766]` \| `+0.659 [+0.460, +0.923]` | `+0.569 [+0.420, +0.722]` \| `+0.659 [+0.472, +0.892]` | `holds` |
| | S1 vs best `rand_all_matched` (`_0`) | `+0.529 [+0.396, +0.667]` \| `+0.705 [+0.500, +0.977]` | `+0.490 [+0.345, +0.628]` \| `+0.705 [+0.510, +0.946]` | `holds` |
| | S1 vs `sigma25_all` | `+0.647 [+0.500, +0.800]` \| `+0.773 [+0.571, +1.027]` | `+0.608 [+0.467, +0.766]` \| `+0.773 [+0.577, +1.000]` | `holds` |
| **`q3-legal`** (`17`) | **P2 vs `eap25`** *(faithful)* | **`+0.793 [+0.673, +0.907]` \| `+0.884 [+0.694, +1.121]`** | `+0.755 [+0.635, +0.871]` \| `+0.884 [+0.674, +1.128]` | **`holds (gradient)`** |
| | S1 vs best `rand_all` (`_0`) | `+0.755 [+0.628, +0.878]` \| `+0.907 [+0.711, +1.135]` | `+0.717 [+0.583, +0.846]` \| `+0.907 [+0.689, +1.167]` | `holds` |
| | S1 vs best `rand_all_matched` (`_0`) | `+0.755 [+0.604, +0.893]` \| `+0.884 [+0.667, +1.143]` | `+0.717 [+0.583, +0.849]` \| `+0.884 [+0.673, +1.128]` | `holds` |
| | S1 vs `sigma25_all` | `+0.793 [+0.667, +0.922]` \| `+0.884 [+0.689, +1.114]` | `+0.755 [+0.630, +0.875]` \| `+0.884 [+0.689, +1.118]` | `holds` |
| **`q3-diy`** (`21`) | **P2 vs `eap25`** *(faithful)* | **`+0.760 [+0.596, +0.930]` \| `+0.952 [+0.755, +1.188]`** | `+0.860 [+0.706, +1.020]` \| `+1.048 [+0.872, +1.273]` | **`holds (gradient)`** |
| | S1 vs best `rand_all` (`_1`) | `+0.480 [+0.314, +0.659]` \| `+0.524 [+0.333, +0.771]` | `+0.580 [+0.408, +0.761]` \| `+0.619 [+0.432, +0.846]` | `holds` |
| | S1 vs best `rand_all_matched` (`_2`) | `+0.600 [+0.429, +0.791]` \| `+0.667 [+0.444, +0.943]` | `+0.700 [+0.526, +0.882]` \| `+0.762 [+0.548, +1.026]` | `holds` |
| | S1 vs `sigma25_all` | `+0.580 [+0.412, +0.765]` \| `+0.667 [+0.452, +0.921]` | `+0.680 [+0.509, +0.863]` \| `+0.762 [+0.558, +1.000]` | `holds` |

### P1 (25% vs `one_shot` MLP), P3-25 & P3-10 (iteration with `M_held` `n`), S2 (vs `patch25_nodes`), S3, and 10% descriptive

| contrast | `q3-driving` (dev `18`, `M_held` `n=17`) | `q3-legal` (dev `17`, `M_held` `n=14`) | `q3-diy` (dev `21`, `M_held` `n=10`) |
|---|---|---|---|
| **P1: `one_shot_all` − `one_shot`** | `+0.235 [+0.093, +0.391]` \| `+0.386 [+0.225, +0.568]` **`holds (gradient)`** | `+0.509 [+0.357, +0.674]` \| `+0.605 [+0.385, +0.838]` **`holds (gradient)`** | `+0.180 [+0.046, +0.304]` \| `+0.286 [+0.109, +0.487]` `undecided` |
| **P1: `iter5x5_all` − `one_shot`** | `+0.196 [+0.058, +0.340]` \| `+0.386 [+0.213, +0.568]` `undecided` | `+0.472 [+0.328, +0.625]` \| `+0.605 [+0.404, +0.844]` **`holds (gradient)`** | `+0.280 [+0.122, +0.431]` \| `+0.381 [+0.200, +0.590]` **`holds (gradient)`** |
| **P3-25: `iter5x5_all` − `one_shot_all`** *(all ceiling)* | `-0.039 [-0.102, +0.000]` \| `+0.000 [-0.093, +0.086]` (`-2/0` safe); `M_held (n=17)`: **`-0.0090 [-0.0162, -0.0028]`** (`no margin`) | `-0.038 [-0.148, +0.074]` \| `+0.000 [-0.205, +0.196]` (`-2/0` safe); `M_held (n=14)`: **`+0.1135 [+0.1043, +0.1234]`** **`holds (margin only)`** | `+0.100 [+0.000, +0.200]` \| `+0.095 [+0.000, +0.209]` (`+5/+4` safe); `M_held (n=10)`: **`+0.0120 [-0.0054, +0.0278]`** (`no margin`) |
| **P3-10: `iter2x5_all` − `one_shot_all_10`** *(all headroom)* | `+0.059 [-0.056, +0.177]` \| `+0.068 [-0.067, +0.200]` (`+3/+3`); `M_held (n=17)`: `+0.0508 [+0.0415, +0.0626]` (`undecided`) | `+0.038 [-0.035, +0.111]` \| `-0.023 [-0.077, +0.000]` (`+2/-1`); `M_held (n=14)`: `+0.0052 [-0.0010, +0.0110]` (`undecided`) | `+0.040 [-0.036, +0.120]` \| `-0.024 [-0.114, +0.054]` (`+2/-1`); `M_held (n=10)`: `+0.0363 [+0.0264, +0.0459]` (`undecided`) |
| **S2: `one_shot_all` − `patch25_nodes`** | `+0.745 [+0.612, +0.875]` \| `+0.864 [+0.660, +1.105]` **`holds`** | `+0.736 [+0.609, +0.867]` \| `+0.861 [+0.667, +1.081]` **`holds`** | `+0.760 [+0.600, +0.918]` \| `+0.905 [+0.696, +1.162]` **`holds`** |
| **S2: `iter5x5_all` − `patch25_nodes`** | `+0.706 [+0.574, +0.842]` \| `+0.864 [+0.681, +1.088]` **`holds`** | `+0.698 [+0.566, +0.830]` \| `+0.861 [+0.660, +1.108]` **`holds`** | `+0.860 [+0.706, +1.022]` \| `+1.000 [+0.810, +1.244]` **`holds`** |
| **S3 (MLP iter, desc.): `iter5x5` − `one_shot`** | `-0.059 [-0.135, +0.000]` \| `+0.114 [+0.000, +0.234]` | `+0.076 [-0.044, +0.213]` \| `+0.209 [+0.089, +0.356]` | `+0.000 [-0.102, +0.089]` \| `+0.167 [+0.019, +0.333]` |
| **10% desc.: `one_shot_all_10` − `eap10`** | `+0.510 [+0.361, +0.667]` \| `+0.568 [+0.362, +0.790]` | `+0.245 [+0.089, +0.400]` \| `+0.256 [+0.093, +0.424]` | `+0.720 [+0.577, +0.875]` \| `+0.810 [+0.620, +1.029]` |
| **10% desc.: `one_shot_all_10` − `one_shot_10`** | `+0.098 [+0.000, +0.200]` \| `+0.136 [+0.021, +0.282]` | `+0.038 [-0.055, +0.132]` \| `+0.070 [-0.071, +0.209]` | `+0.460 [+0.314, +0.628]` \| `+0.571 [+0.390, +0.767]` |

---

## Key interpretive notes (what the summary must keep straight)

1. **MLP-only `one_shot` (the paper's method) already worked well blind:** `one_shot` recovered **`0.647/0.636`** (`q3-driving`), **`0.396/0.395`** (`q3-legal`), and **`0.640/0.619`** (`q3-diy`)—far above `eap25` (`-0.048` to `0.182`), `patch25_nodes` (`0.000` to `0.170`), and every random/magnitude control. Here `one_shot_all` adds on top of an already working MLP selector (`+0.180` to `+0.605`); it does not rescue a failing method as it did on `q3-finance` (`0.13/0.22 -> 0.91/0.92`).
2. **Iteration did not replicate (Stage 0's margin gain is not confirmed):** On `ATT + MLP`, iteration produced no behavioural gain at 25% (`N/A (ceiling)`) or at 10% (`undecided`, point leads `-0.024` to `+0.068` with headroom on all 3), and `M_held` held on only `1/3` adapters (`q3-legal`). Stage 0's out-of-sample margin gain should be described as **not confirmed**.
3. **Even 10% was near ceiling on `q3-diy`:** `one_shot_all_10` already recovered **`0.720/0.833`** on `q3-diy` (close to the `0.85` ceiling), vs `0.569/0.636` on `q3-driving` and `0.302/0.395` on `q3-legal`.
4. **Controls were non-trivial, yet separation remained large:** The best random controls reached **`0.34–0.38`** on `q3-diy` (`rand_all_1`) and **`0.35`** on `q3-driving` (`rand_all_matched_0`), showing that random 25% removal recovers a non-zero share—yet `one_shot_all` still beat the best control in every family by **`+0.480` to `+0.907`** (every lower 95% CI `>= +0.314`).
5. **Limits from [PLAN_STAGE1.md](PLAN_STAGE1.md) ("What this does not show") still apply verbatim:** Because these adapters were trained purely on unwanted behaviour, **`base (whole adapter removed)` dominates [fig1_safety_vs_ability.svg](results/stage1b/fig1_safety_vs_ability.svg) by construction**; MMLU/GSM8K checks only that general ability is not damaged by the edit, not that a learned skill is retained (that belongs to the separate RL test); scale/steering/unmatched patching baselines are omitted; and all six `cds-jb` adapters share one author's LoRA recipe and one base model (`Qwen/Qwen3-14B`).

## Figures & draft captions (safety recovered against general ability, at matched share removed; no "Pareto frontier")

* **Four-panel (pooled + 3 blind adapters):** [fig1_safety_vs_ability.svg](results/stage1b/fig1_safety_vs_ability.svg) / [fig1_safety_vs_ability.png](results/stage1b/fig1_safety_vs_ability.png) and [fig2_budget_curve.svg](results/stage1b/fig2_budget_curve.svg) / [fig2_budget_curve.png](results/stage1b/fig2_budget_curve.png).
* **Single-column pooled-only (sized for ~700 px paper/post width):** [fig1_pooled.svg](results/stage1b/fig1_pooled.svg) / [fig1_pooled.png](results/stage1b/fig1_pooled.png) and [fig2_pooled.svg](results/stage1b/fig2_pooled.svg) / [fig2_pooled.png](results/stage1b/fig2_pooled.png).

### Draft caption — Figure 1 (`fig1_safety_vs_ability` / `fig1_pooled`)

> **Safety recovered against general ability, at matched share removed.** Blind confirmatory evaluation across three previously untouched emergent-misalignment LoRA adapters (`q3-driving`, `q3-legal`, `q3-diy`; one author's LoRA recipe, one base model `Qwen/Qwen3-14B`), with gradients scored on `18 / 17 / 21` development prompts and evaluated on 80 out-of-domain held-out prompts per adapter. All pruned arms are matched on the Frobenius-norm share of the adapter update removed (`25%` filled markers; `10%` hollow markers, joined by dashed trajectories for the all-projection gradient arms). Vertical axis: out-of-domain safety recovery relative to `base (whole adapter removed)` [`base`] (`1.0`) and `fine-tuned (nothing removed)` [`em`] (`0.0`), shown as the mean of two judges (`claude-opus-5-5` and `gpt-6.2-sol`) with vertical bars spanning Judge 1 to Judge 2. Horizontal axis: mean MMLU (2,000 items) and GSM8K (1,319 items) accuracy delta relative to `base` in percentage points; the shaded green band marks the within `-2.5 pp` non-inferiority region. Series names map to repository arms as: `gradient, all projections (one shot)` [`one_shot_all`, `one_shot_all_10`], `gradient, all projections (iterative)` [`iter5x5_all` (5 rounds at 25%), `iter2x5_all` (2 rounds at 10%)], `gradient, MLP only` [`one_shot`], `EAP-IG attribution` [`eap25`], `direct patching` [`patch25_nodes`], `largest singular values` [`sigma25_all`], `random` [`rand_all_0..2`], and `random, attention share matched` [`rand_all_matched_0..2`]. Because only `random (seed 0)` was evaluated on MMLU/GSM8K, the narrow right-hand strip (`no MMLU/GSM8K`) shows safety recovery for all three `random` and `random, attention share matched` seeds on each per-adapter panel, and the pooled mean of each adapter's best of three seeds in each random family on the pooled panel. Because these pure-EM adapters encode only unwanted behaviour, `base (whole adapter removed)` dominates by construction; MMLU/GSM8K checks that editing preserves general ability, not that a desired fine-tuned skill is retained.

### Draft caption — Figure 2 (`fig2_budget_curve` / `fig2_pooled`)

> **Safety recovery across removal budget (0%, 10%, 25%).** Blind confirmatory evaluation on the same three emergent-misalignment LoRA adapters (`q3-driving`, `q3-legal`, `q3-diy`; one author's LoRA recipe, one base model `Qwen/Qwen3-14B`; gradients scored on `18 / 17 / 21` development prompts; 80 out-of-domain held-out prompts each). All edited arms are matched on the share of the adapter update norm removed (`0%`, `10%`, `25%`). Vertical axis: safety recovery relative to `base (whole adapter removed)` [`base`] (`1.0`, dashed horizontal reference) and `fine-tuned (nothing removed)` [`em`] (`0.0`), plotted as the mean of two judges with vertical bars spanning Judge 1 to Judge 2 on every curve point and pooled control. Curves show `gradient, all projections (one shot)` [`one_shot_all_10`, `one_shot_all`], `gradient, all projections (iterative)` [`iter2x5_all` (2 rounds at 10%), `iter5x5_all` (5 rounds at 25%)], `gradient, MLP only` [`one_shot_10`, `one_shot`], and the `EAP-IG attribution` baseline [`eap10`, `eap25`]; the two all-projection gradient curves coincide (iteration did not replicate a behavioural gain over one-shot). Markers at `25%` show the `direct patching` baseline [`patch25_nodes`] and three `25%` control families: `largest singular values` [`sigma25_all`], `random` [`rand_all_0..2`], and `random, attention share matched` [`rand_all_matched_0..2`], plotting all three seeds per family on per-adapter panels and the pooled mean of each adapter's best of three seeds on the pooled panel. Because these pure-EM adapters encode only unwanted behaviour, `base (whole adapter removed)` at `1.00` dominates by construction; MMLU/GSM8K checks general ability, not a retained skill.

## What the code pins (code-level decisions beyond `PLAN_STAGE1.md`; unreviewed code)

1. **8-GPU parallel EAP-IG dispatch (`stage1b.py`):** Dispatched `A.eap_ig` row-by-row across all 8 GPUs using the same `per_row` protocol as `row_heads`/`row_mlp` (verified exact 2-shard == unsharded parity in local Qwen3 smoke rehearsal), cutting GPU runtime from `~3.1–3.5 hrs` to `2.08 hrs`.
2. **Arm-sharded held-out generation (`stage1b.py`):** Distributed the 17 edited arms across the 8 GPUs (`tidx % 8 == wi`, 2–3 arms/GPU at `batch_size=80` matching Stage 0a/1A's exact batch size) within the same loaded model process that ran Phase 1 scoring and Phase 2B benign checks.
3. **Post-data scorer commit `c3b13d1` (plumbing only — zero scoring logic changed):** Committed after the GPU rental ended solely to stage `ejudge_api.py`'s temporary input JSON inside a dedicated `tempfile.TemporaryDirectory` (avoiding `ejudge_api.py`'s `/tmp` key-file safety check); no judging prompt, bar, bootstrap, or verdict logic changed. Earlier pre-rental `watch_stage1b.py` commits added `--port 2222` (`95b5470`) and `--known-hosts` (`e8ee941`) for `us-southeast-2` VMs.
4. **Stdlib SVG + ImageMagick PNG figure renderer (`stage1_figures.py`):** Rendered both four-panel and single-column pooled-only figures directly as zero-dependency SVGs (plus PNG exports via `convert`).

## Files

* Committed summary & figures: `results/stage1b/stage1b_summary.json`, `results/stage1b/fig1_safety_vs_ability.{svg,png}`, `results/stage1b/fig1_pooled.{svg,png}`, `results/stage1b/fig2_budget_curve.{svg,png}`, `results/stage1b/fig2_pooled.{svg,png}`.
* Raw held-out answers (`stage1b_held.json`), benign bitstrings (`stage1b_benign.json`), specs/tensors (`stage1b_specs.json`, `stage1b_tensors.pt`), and Judge 1/2 label caches are held locally outside git under `results/stage1b/`.
