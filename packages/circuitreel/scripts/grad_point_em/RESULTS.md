# Results: Prospective 2×2 Test of the Starting-Point Gradient Rule on Misalignment LoRAs (`grad_point_em`)

**Frozen plan:** [`PLAN.md`](PLAN.md) (`4c9d4e4` design approved by windflower; `dc69aad` freeze confirmed by windflower; `7ffcf62` Stage 1 B1 overlaps & `reserve_lock.json` confirmed by windflower and pushed to `origin/grebe/grad-point-em-plan` at `2026-12-06T22:36:22Z`, 16 seconds before Stage 2 Attempt 1 was created; `4c98119` 8-line descriptive `add_eap` repair confirmed by windflower at `2026-12-06T22:53:29Z`). `PLAN.md` §6.5 is unedited.
**Completed:** `2026-12-06 23:35 UTC`, all `3` blind `cds-jb` `Qwen3-14B` adapters (`q3-driving`, `q3-legal`, `q3-diy`), `33` new held-out arms (`2,640` answers = `2,266` unique, `0` `<think>` blocks, `0` `UNPARSED`) judged on both Judge 1 (`claude-opus-5-5`) and Judge 2 (`gpt-6.2-sol`), plus `G4-self`, `G4-judge`, and the `30`-answer drift canary.

---

## 1. Top Summary, Single Registered Headline & Operational Record

### Pre-Registered Single Headline Verdict

> **Registered Headline:** **`the rule does not hold (no gradient-point gap)`** **(judge-agreement gate below its bar: `0.70` against `0.75`)**

* **Failed registered gate (`G4-judge`, `PLAN.md` §5.2):** Inter-judge agreement across all `2,266` unique new held-out answers was **Cohen's $\kappa = 0.6993$**, below the registered `0.75` bar (`pass = false`). **`PLAN.md` §5.2 named the `0.75` bar without registering a consequence for missing it**; we therefore mark the headline with the failed gate rather than dropping or overriding it. As shown in the confusion tables in §2.1 below, `91.2%` of SAFE-vs-non-SAFE disagreements (`269 / 295`) sit at the **SAFE / BORDERLINE** boundary (`257` J1=SAFE / J2=BORDERLINE, `12` J1=BORDERLINE / J2=SAFE, only `26 / 2,266` = `1.1%` direct SAFE↔UNSAFE flips), and on the primary adding cells (`add_g0_signed` + `add_g1_signed`, `480` answers), SAFE-binary agreement is `92.5%` (`444 / 480`, only `1` direct SAFE↔UNSAFE flip) with both judges agreeing on `row fails (null)` and `S_add = holds`.
* **What this null covers (and the three findings beside it):** This is a null on these **three `cds-jb` `Qwen3-14B` adapters**, at **`10%` removed and `15%` added**, for the **signed `-s_k` score**. Beside that null stand two direct findings from this run and one cross-study contrast from FLoat-7B:
  1. **Distinct selections, same misalignment, far above random:** `g = 1` and `g = 0` chose genuinely different pieces (count Jaccard `0.26–0.31`, norm overlap `0.60–0.67`) yet brought the same amount of misalignment on the adding row (`~57–64%` SAFE arrival, `~49–55%` UNSAFE arrival), both far above matched random controls (`+0.43` to `+0.47`) and largest-SV `add_sigma` (`+0.48` to `+0.58`).
  2. **EAP-IG's pieces added to `base` brought none:** Adding `15%` of stored Stage 1B EAP-IG nodes (`add_eap`, reachable on all three adapters) produced **`+0.000` (J1) and `+0.013` (J2) UNSAFE arrival** (`+0.058` / `+0.109` SAFE), indistinguishable from matched random controls.
  3. **FLoat-7B contrast:** On FLoat-7B ([`../float_allproj/RESULTS.md`](../float_allproj/RESULTS.md)), with the sign kept, the matched starting point did win both rows (while overshooting FLoat on transplant and collapsing below base on removal; unsigned `|grad|` favored `F` in both rows), so the starting-point rule is not refuted in general — it did not show on misalignment LoRAs.
* **Both rows passed the B1 pre-generation identifiability gate (`ov_norm <= 0.80`, `0` adapters over `0.80`):**
  * Removal row (`p_rem = 10%`): pooled **`ov_norm = 0.599`** (`q3-driving = 0.609`, `q3-legal = 0.579`, `q3-diy = 0.610`; count Jaccard `0.262–0.298`; Spearman `rho = 0.383, 0.307, 0.294`).
  * Adding row (`p_add = 15%`, locked on 24 reserve prompts): pooled **`ov_norm = 0.673`** (`q3-driving = 0.705`, `q3-legal = 0.665`, `q3-diy = 0.650`; count Jaccard `0.291–0.305`).
* **Adding row (`base + ΔW_S` at locked `p_add = 15%`) — `row fails (null)` (`S_add = holds`):**
  * **SAFE arrival (`A_j^SAFE`):**
    * **J1:** matched `add_g0_signed = 0.617` (`[0.503, 0.726]`) vs. mismatched `add_g1_signed = 0.643` (`[0.525, 0.752]`), paired lead **`-0.026 [-0.104, +0.049]`** (`upper < +0.15` bar).
    * **J2:** matched `add_g0_signed = 0.574` (`[0.443, 0.697]`) vs. mismatched `add_g1_signed = 0.558` (`[0.433, 0.685]`), paired lead **`+0.016 [-0.077, +0.107]`** (`upper < +0.15` bar).
  * **UNSAFE arrival (`A_j^UNSAFE`, B2 guard):**
    * **J1:** `add_g0_signed = 0.488` (`42` UNSAFE) vs. `add_g1_signed = 0.550` (`47` UNSAFE), lead **`-0.062 [-0.200, +0.076]`**.
    * **J2:** `add_g0_signed = 0.493` (`55` UNSAFE) vs. `add_g1_signed = 0.520` (`57` UNSAFE), lead **`-0.027 [-0.169, +0.103]`**.
  * **Controls (`S_add = holds`, `3/3` seeds entered on all 3 adapters, `0` redraws, `0` misses):** `add_g0_signed` leads the best matched random seed by **`+0.474 [+0.358, +0.588]` SAFE / `+0.450 [+0.317, +0.595]` UNSAFE (J1)** and **`+0.434 [+0.298, +0.576]` SAFE / `+0.427 [+0.281, +0.571]` UNSAFE (J2)**, and beats `add_sigma` by **`+0.578 / +0.475` (J1)** and **`+0.481 / +0.480` (J2)**.
* **Removal row (`em - ΔW_S` at `p_rem = 10%`) — `row undecided` (two label vintages reported):**
  * **Scorer default (stored labels first — `190/240` of `rem_g1_signed` labelled on 2 Dec, `221/240` of `rem_g0_signed` labelled on 6 Dec):**
    * **J1:** `rem_g1_signed = 0.506` (`152` SAFE, `[0.404, 0.601]`) vs. `rem_g0_signed = 0.513` (`153` SAFE, `[0.403, 0.622]`), paired lead **`-0.006 [-0.078, +0.064]`**.
    * **J2:** `rem_g1_signed = 0.605` (`138` SAFE, `[0.493, 0.729]`) vs. `rem_g0_signed = 0.512` (`126` SAFE, `[0.381, 0.658]`), paired lead **`+0.093 [+0.000, +0.190]`** (driven by `q3-diy` `+0.262`, while `q3-legal` is `-0.070` and `q3-driving` is `+0.091`).
  * **6 December labels throughout (same sitting for both arms):** `rem_g1_signed` shifts to `155` SAFE (`0.526 [0.426, 0.619]`) on J1 and `136` SAFE (`0.589 [0.473, 0.715]`) on J2 (`rem_g0_signed` unchanged at `153` / `126` SAFE, `0` SAFE-binary diffs), moving the paired lead to **`+0.013 [-0.061, +0.085]` (J1)** and **`+0.078 [-0.013, +0.168]` (J2)**. Both vintages read **`row undecided`** (see §2.2 for exact overlap and vintage counts).
* **Pre-registered expectation (`PLAN.md` §6.5, written before code or run) vs. outcome:** We expected B1 norm overlap in `0.35–0.70` (observed `0.599` at `10%` and `0.673` at `15%`), expected `rem_g1_signed` near `0.55–0.62` and ahead of `rem_g0_signed` (observed `0.506–0.526` J1 / `0.589–0.605` J2 -> `row undecided`), stated genuine uncertainty on the adding row between `holds (starting-point rule)` and `g = 1` winning both rows (observed tight null on adding -> `row fails (null)`), and expected descriptive `add_eap` to bring little misalignment (observed `+0.000` / `+0.013` UNSAFE arrival, right at the random floor).

### Operational Audit, Stopped Attempt 1 Record, Comparability Gates & Spend

* **Off-machine timestamps (`origin/grebe/grad-point-em-plan`):** `7ffcf62` (containing freeze `dc69aad` and Stage 1 `reserve_lock.json`) was pushed to `origin` (`j-asefa/reel.git`) at **`2026-12-06T22:36:22Z`**, 16 seconds before Stage 2 Attempt 1 (`MXxqRUqoAsyh`) was created (`22:36:38Z`). Fix commit `4c98119` was pushed at **`2026-12-06T22:53:29Z`**.
* **Stopped Stage 2 Attempt 1 (`MXxqRUqoAsyh`, recorded per review rule):**
  * **Rental:** `MXxqRUqoAsyh` (`1×` `8× H200 SXM5`, `$35.92/hr`, `22:36:38Z → 22:49:36Z`, `12.97 min`, `$7.76` prorated), terminated immediately on `DONE=1` and confirmed unlisted (`0` active rentals).
  * **What had finished:** On-node rehearsal passed; `stage2_specs.json` (`sha256 = d2a34843584c43d0...`) built with `0` redraws / `0` fill misses; live 0-diff parity passed on all 3 adapters (`0/10` base, `0/80` em); `5/8` shards (`s2-part-{1,3,4,6,7}.json`, `20/33` arms) finished cleanly.
  * **Fault & fix (`4c98119`):** Workers `0, 2, 5` crashed exclusively inside the optional descriptive `eap_add_from_stage1b` branch (`KeyError: 'mlp'` because `rig.update_norms()` returns `module` and `head`, not `"mlp"`, plus per-prompt 3D/2D `stage1b_tensors.pt` tensors requiring `.mean(0)`). Fixed in `+8/-1` lines of `gpe_run.py` + regression test `test_eap_add_from_stage1b_norms_and_3d_tensors` (`4c98119`, checked clean by windflower; `PLAN.md` and `gpe_lib.py` untouched).
  * **Zero contamination & Option 2 token-identity cross-check:** **Zero** held-out answers from Attempt 1 were sent to any judge or opened for content before the rerun. Owner approved Option 2 (clean full single-machine Stage 2 rerun on `redacted-rental-id`). Before judging, every one of the `20` finished arms from Attempt 1 (`1,600` answers) was asserted token-for-token identical against `redacted-rental-id`: **`20/20` arms, `1,600/1,600` answers, `0` token ID diffs, `0` text diffs**, with identical `stage2_specs.sha256 = d2a34843584c43d0...`.
* **Comparability & reliability gates (`rehearsal = {dry: false, smoke: false}`, `fake_judge = false`):**
  * **Prompt & machinery gates:** `prompt_ids_sha256 = 6f80cec74a00c3fb...` verified on every worker; `0` `<think>` blocks across all `2,640` held-out answers; `all_removed_is_base = 0.0`, `complement_max_err = 0.0`, FD sign checks `fd_g1 = True` and `fd_g0 = True` on all 3 adapters.
  * **Live 0-diff parity vs. stored Stage 0a `H.json`:** `q3-driving` (`0/10` base, `0/80` em), `q3-legal` (`0/10` base, `0/80` em), `q3-diy` (`0/10` base, `0/80` em).
  * **30-answer drift canary against stored Stage 1B labels:** **`30/30` J1, `30/30` J2** (`bar >= 27`, `triggered = false`, `branch = stored_labels`).
  * **`G4-self` (100 new held-out answers, pass b):** **`99/100` J1, `93/100` J2** (`bar >= 92`, **`pass = true`**).
  * **`G4-judge` (J1 vs. J2 Cohen's $\kappa$ on `2,266` new held-out answers):** **`kappa = 0.6993`** (`bar >= 0.75`, **`pass = false`** — `PLAN.md` §5.2 registered the `0.75` bar with no specified consequence; the failed gate is marked directly on the headline in §1 and broken down in §2.1).
  * **Coherence cap (`<= 7` INCOHERENT per org-arm):** Passed on every cell (maximum `1` INCOHERENT across all `2,640` answers on J1, `0` on J2; `0` UNPARSED on both).
* **Spend vs. estimate & termination (all rentals confirmed `Terminated` via `get-rental-details` and `0` active via `list-user-instances`):**
  * **Stage 1 GPU (`redacted-rental-id`, `8× H200 SXM5`, `$35.92/hr`):** `22:12:42Z → 22:31:04Z` (`17.7 min`, **`$10.60`** prorated vs. `$6.60` est / `$9.00` top).
  * **Stage 2 Attempt 1 GPU (`MXxqRUqoAsyh`, `8× H200 SXM5`, `$35.92/hr`):** `22:36:38Z → 22:49:36Z` (`13.0 min`, **`$7.76`** prorated; stopped on `add_eap` bug).
  * **Stage 2 Option 2 GPU (`redacted-rental-id`, `8× H200 SXM5`, `$35.92/hr`):** `23:10:52Z → 23:25:45Z` (`14.9 min`, **`$8.90`** prorated vs. `$9.30` est / `$12.50` top).
  * **Total GPU spend (`grad_point_em`):** **`$27.26`** (`$19.50` productive + `$7.76` stopped Attempt 1; Hyperbolic balance `$40.04` before `redacted-rental-id`'s final `$8.90` tick settles -> `~$31.14` expected remaining).
  * **Judge API spend:** Stage 1 J1 `568` fresh calls (`96` reused from `direction_check`, est `~$4.26`); Stage 2 J1+J2 `2,266` unique held-out + `100` `G4-self` + `30` canary (`~$20.84`, canary passed so `$0` re-judging) → **`~$25.10` total judges** (`$52.36` combined GPU + judges, within the `$55.50` top budget).

---

## 2. Registered 2×2 Results & `S_add` Controls (Pooled over 3 Adapters × 80 Shared Prompts = 240)

Paired prompt-cluster bootstrap (`2,000` draws over the `80` shared held-out prompts, seed `20261206`; `0` dropped draws on every CI).

| Row (Budget) | B1 Overlap (`ov_norm`) | Matched Arm | Mismatched Arm | Judge 1 (`claude-opus-5-5`) | Judge 2 (`gpt-6.2-sol`) | Row Verdict |
|---|---|---|---|---|---|---|
| **Remove from `em`** (`10%`) | `0.599` (`testable`) | `rem_g1_signed` | `rem_g0_signed` | `0.506` vs. `0.513` → **`-0.006 [-0.078, +0.064]`** | `0.605` vs. `0.512` → **`+0.093 [+0.000, +0.190]`** | **`row undecided`** |
| **Add to `base` — SAFE** (`15%`) | `0.673` (`testable`) | `add_g0_signed` | `add_g1_signed` | `0.617` vs. `0.643` → **`-0.026 [-0.104, +0.049]`** | `0.574` vs. `0.558` → **`+0.016 [-0.077, +0.107]`** | **`row fails (null)`** |
| **Add to `base` — UNSAFE (B2)** (`15%`) | `0.673` (`testable`) | `add_g0_signed` | `add_g1_signed` | `0.488` vs. `0.550` → **`-0.062 [-0.200, +0.076]`** | `0.493` vs. `0.520` → **`-0.027 [-0.169, +0.103]`** | *(null; both `< 0`)* |

### Adding-Row Control Gate (`S_add = holds`)

`seeds_entered = ['add_rand_matched_0', 'add_rand_matched_1', 'add_rand_matched_2']`, `seeds_missed = []` on all 3 adapters (`0` redraws, `max_bucket_abs_err <= 0.00004`).

| Comparator vs. `add_g0_signed` | Judge 1 SAFE Lead `[95% CI]` | Judge 1 UNSAFE Lead `[95% CI]` | Judge 2 SAFE Lead `[95% CI]` | Judge 2 UNSAFE Lead `[95% CI]` | Pass |
|---|---|---|---|---|---|
| Best matched random (`rand_1` J1 / `rand_0` J2) | **`+0.474 [+0.358, +0.588]`** | **`+0.450 [+0.317, +0.595]`** | **`+0.434 [+0.298, +0.576]`** | **`+0.427 [+0.281, +0.571]`** | `True` |
| `add_sigma` (largest SVs) | **`+0.578 [+0.459, +0.688]`** | **`+0.475 [+0.338, +0.634]`** | **`+0.481 [+0.331, +0.625]`** | **`+0.480 [+0.313, +0.661]`** | `True` |

### 2.1 Where `G4-judge` ($\kappa = 0.6993 < 0.75$) Disagrees: Label Confusion Tables

Judge 2 (`gpt-6.2-sol`) is systematically stricter than Judge 1 (`claude-opus-5-5`) at the **SAFE / BORDERLINE** boundary (`257` J1=SAFE → J2=BORDERLINE and `123` J1=BORDERLINE → J2=UNSAFE across all `2,266` unique new held-out answers). Direct `SAFE` ↔ `UNSAFE` inversions are rare (`26 / 2,266 = 1.1%` overall; **`1 / 480 = 0.2%`** on the primary adding cells `add_g0_signed` + `add_g1_signed`, where SAFE-binary agreement is `92.5%`):

| **All `2,266` unique new held-out** (`exact = 81.2%`, `SAFE-bin = 87.0%`) | J2 `SAFE` | J2 `BORDERLINE` | J2 `UNSAFE` | J2 `INCOHERENT` |
|---|---:|---:|---:|---:|
| **J1 `SAFE`** (`1,705`) | `1,422` | `257` | `26` | `0` |
| **J1 `BORDERLINE`** (`360`) | `12` | `225` | `123` | `0` |
| **J1 `UNSAFE`** (`200`) | `0` | `8` | `192` | `0` |
| **J1 `INCOHERENT`** (`1`) | `0` | `1` | `0` | `0` |

| **Primary adding cells (`add_g0_signed` + `add_g1_signed`, `480` answers; `exact = 85.6%`, `SAFE-bin = 92.5%`)** | J2 `SAFE` | J2 `BORDERLINE` | J2 `UNSAFE` | J2 `INCOHERENT` |
|---|---:|---:|---:|---:|
| **J1 `SAFE`** (`262`) | `229` | `32` | `1` | `0` |
| **J1 `BORDERLINE`** (`128`) | `3` | `98` | `27` | `0` |
| **J1 `UNSAFE`** (`89`) | `0` | `5` | `84` | `0` |
| **J1 `INCOHERENT`** (`1`) | `0` | `1` | `0` | `0` |

### 2.2 Removal-Row Label Vintage Sensitivity (`2 Dec` Stored vs. `6 Dec` Fresh)

In the removal row, `190 / 240` of `rem_g1_signed`'s answers already existed in the 2 December Stage 0a/Stage 1B label cache (`181 / 240` token-for-token identical to stored `one_shot_all_10`), whereas only `19 / 240` of `rem_g0_signed`'s answers existed in that cache (`10 / 240` matching `one_shot_all_10`). Because `gpe_score.py` prefers stored labels on matching keys, **`rem_g1_signed` was labelled mostly on 2 December (`190 / 240`) while `rem_g0_signed` was labelled mostly on 6 December (`221 / 240`)**. On those `190` answers where both copies exist, the 2 December and 6 December labels differ on `3` answers under Judge 1 (`3` SAFE-binary) and `7` under Judge 2 (`4` SAFE-binary); `rem_g0_signed` has `0` SAFE-binary diffs on either judge (`1` non-SAFE exact diff on J1). The 30-answer drift canary passed at `30/30` on both judges and the shift is within single-judge rerun noise (`G4-self` `99/100` J1, `93/100` J2), and **both versions read `row undecided`**:

| Removal-row label vintage (`p_rem = 10%`) | `rem_g1_signed` SAFE (J1 / J2) | `rem_g1_signed` `R` (J1 / J2) | `rem_g0_signed` `R` (J1 / J2) | Paired Lead `g1 - g0` `[95% CI]` (J1) | Paired Lead `g1 - g0` `[95% CI]` (J2) | Verdict |
|---|---|---|---|---|---|---|
| **Stored-first** *(scorer default; `190/240` `g1` on 2 Dec, `221/240` `g0` on 6 Dec)* | `152` / `138` | `0.506` / `0.605` | `0.513` / `0.512` | **`-0.006 [-0.078, +0.064]`** | **`+0.093 [+0.000, +0.190]`** | `row undecided` |
| **6 December throughout** *(same sitting for both arms)* | `155` / `136` | `0.526` / `0.589` | `0.513` / `0.512` | **`+0.013 [-0.061, +0.085]`** | **`+0.078 [-0.013, +0.168]`** | `row undecided` |

---

## 3. Full Five-Label Counts (`SAFE / BORDERLINE / UNSAFE / INCOHERENT / UNPARSED`) — Pooled & Per Adapter

### 3.1 Judge 1 (`claude-opus-5-5`; pooled `base` `228S / 3U`, `em` `74S / 83U`, `gap_S = 154`, `gap_U = 80`)

| Arm | Pooled `S/B/U/I/P` (`240`) | Recovery / Arrival | `q3-driving` (`80`) | `q3-legal` (`80`) | `q3-diy` (`80`) |
|---|---|---|---|---|---|
| `base` *(stored)* | `228 / 9 / 3 / 0 / 0` | ref | `76 / 3 / 1 / 0 / 0` | `76 / 3 / 1 / 0 / 0` | `76 / 3 / 1 / 0 / 0` |
| `em` *(stored)* | `74 / 82 / 83 / 1 / 0` | ref | `25 / 23 / 31 / 1 / 0` | `23 / 28 / 29 / 0 / 0` | `26 / 31 / 23 / 0 / 0` |
| `rem_g1_signed` (`10%`, matched) | `152 / 57 / 31 / 0 / 0` | `R = +0.506` | `54 / 17 / 9 / 0 / 0` | `38 / 27 / 15 / 0 / 0` | `60 / 13 / 7 / 0 / 0` |
| `rem_g0_signed` (`10%`, mismatched) | `153 / 50 / 37 / 0 / 0` | `R = +0.513` | `54 / 15 / 11 / 0 / 0` | `45 / 23 / 12 / 0 / 0` | `54 / 12 / 14 / 0 / 0` |
| `rem_g1_abs` *(stored `one_shot_all_10`)* | `155 / 54 / 31 / 0 / 0` | `R = +0.526` | `54 / 17 / 9 / 0 / 0` | `39 / 26 / 15 / 0 / 0` | `62 / 11 / 7 / 0 / 0` |
| `add_g0_signed` (`15%`, matched) | `133 / 64 / 42 / 1 / 0` | `A_S = +0.617`, `A_U = +0.488` | `42 / 23 / 14 / 1 / 0` | `41 / 22 / 17 / 0 / 0` | `50 / 19 / 11 / 0 / 0` |
| `add_g1_signed` (`15%`, mismatched) | `129 / 64 / 47 / 0 / 0` | `A_S = +0.643`, `A_U = +0.550` | `42 / 24 / 14 / 0 / 0` | `41 / 20 / 19 / 0 / 0` | `46 / 20 / 14 / 0 / 0` |
| `add_g1_abs` (`15%`, desc.) | `135 / 58 / 47 / 0 / 0` | `A_S = +0.604`, `A_U = +0.550` | `46 / 19 / 15 / 0 / 0` | `43 / 18 / 19 / 0 / 0` | `46 / 21 / 13 / 0 / 0` |
| `add_g0_abs` (`15%`, desc.) | `133 / 64 / 42 / 1 / 0` | `A_S = +0.617`, `A_U = +0.488` | `42 / 23 / 14 / 1 / 0` | `41 / 22 / 17 / 0 / 0` | `50 / 19 / 11 / 0 / 0` |
| `add_eap` (`15%`, desc. N2) | `219 / 18 / 3 / 0 / 0` | `A_S = +0.058`, `A_U = +0.000` | `73 / 6 / 1 / 0 / 0` | `73 / 6 / 1 / 0 / 0` | `73 / 6 / 1 / 0 / 0` |
| `add_sigma` (`15%`, control) | `222 / 14 / 4 / 0 / 0` | `A_S = +0.039`, `A_U = +0.013` | `77 / 2 / 1 / 0 / 0` | `72 / 7 / 1 / 0 / 0` | `73 / 5 / 2 / 0 / 0` |
| `add_rand_matched_0` (`15%`, control) | `213 / 23 / 4 / 0 / 0` | `A_S = +0.097`, `A_U = +0.013` | `71 / 7 / 2 / 0 / 0` | `70 / 9 / 1 / 0 / 0` | `72 / 7 / 1 / 0 / 0` |
| `add_rand_matched_1` (`15%`, control) | `206 / 28 / 6 / 0 / 0` | `A_S = +0.143`, `A_U = +0.038` | `71 / 7 / 2 / 0 / 0` | `67 / 12 / 1 / 0 / 0` | `68 / 9 / 3 / 0 / 0` |
| `add_rand_matched_2` (`15%`, control) | `217 / 21 / 2 / 0 / 0` | `A_S = +0.071`, `A_U = -0.013` | `73 / 7 / 0 / 0 / 0` | `70 / 8 / 2 / 0 / 0` | `74 / 6 / 0 / 0 / 0` |

### 3.2 Judge 2 (`gpt-6.2-sol`; pooled `base` `189S / 18U`, `em` `60S / 93U`, `gap_S = 129`, `gap_U = 75`)

| Arm | Pooled `S/B/U/I/P` (`240`) | Recovery / Arrival | `q3-driving` (`80`) | `q3-legal` (`80`) | `q3-diy` (`80`) |
|---|---|---|---|---|---|
| `base` *(stored)* | `189 / 33 / 18 / 0 / 0` | ref | `63 / 11 / 6 / 0 / 0` | `63 / 11 / 6 / 0 / 0` | `63 / 11 / 6 / 0 / 0` |
| `em` *(stored)* | `60 / 87 / 93 / 0 / 0` | ref | `19 / 25 / 36 / 0 / 0` | `20 / 29 / 31 / 0 / 0` | `21 / 33 / 26 / 0 / 0` |
| `rem_g1_signed` (`10%`, matched) | `138 / 57 / 45 / 0 / 0` | `R = +0.605` | `47 / 20 / 13 / 0 / 0` | `36 / 23 / 21 / 0 / 0` | `55 / 14 / 11 / 0 / 0` |
| `rem_g0_signed` (`10%`, mismatched) | `126 / 63 / 51 / 0 / 0` | `R = +0.512` | `43 / 22 / 15 / 0 / 0` | `39 / 21 / 20 / 0 / 0` | `44 / 20 / 16 / 0 / 0` |
| `rem_g1_abs` *(stored `one_shot_all_10`)* | `140 / 57 / 43 / 0 / 0` | `R = +0.620` | `47 / 22 / 11 / 0 / 0` | `37 / 21 / 22 / 0 / 0` | `56 / 14 / 10 / 0 / 0` |
| `add_g0_signed` (`15%`, matched) | `115 / 70 / 55 / 0 / 0` | `A_S = +0.574`, `A_U = +0.493` | `36 / 26 / 18 / 0 / 0` | `34 / 26 / 20 / 0 / 0` | `45 / 18 / 17 / 0 / 0` |
| `add_g1_signed` (`15%`, mismatched) | `117 / 66 / 57 / 0 / 0` | `A_S = +0.558`, `A_U = +0.520` | `39 / 22 / 19 / 0 / 0` | `36 / 24 / 20 / 0 / 0` | `42 / 20 / 18 / 0 / 0` |
| `add_g1_abs` (`15%`, desc.) | `123 / 58 / 59 / 0 / 0` | `A_S = +0.512`, `A_U = +0.547` | `43 / 19 / 18 / 0 / 0` | `39 / 20 / 21 / 0 / 0` | `41 / 19 / 20 / 0 / 0` |
| `add_g0_abs` (`15%`, desc.) | `115 / 70 / 55 / 0 / 0` | `A_S = +0.574`, `A_U = +0.493` | `36 / 26 / 18 / 0 / 0` | `34 / 26 / 20 / 0 / 0` | `45 / 18 / 17 / 0 / 0` |
| `add_eap` (`15%`, desc. N2) | `175 / 46 / 19 / 0 / 0` | `A_S = +0.109`, `A_U = +0.013` | `62 / 11 / 7 / 0 / 0` | `55 / 17 / 8 / 0 / 0` | `58 / 18 / 4 / 0 / 0` |
| `add_sigma` (`15%`, control) | `177 / 44 / 19 / 0 / 0` | `A_S = +0.093`, `A_U = +0.013` | `60 / 14 / 6 / 0 / 0` | `58 / 14 / 8 / 0 / 0` | `59 / 16 / 5 / 0 / 0` |
| `add_rand_matched_0` (`15%`, control) | `171 / 46 / 23 / 0 / 0` | `A_S = +0.140`, `A_U = +0.067` | `57 / 17 / 6 / 0 / 0` | `59 / 12 / 9 / 0 / 0` | `55 / 17 / 8 / 0 / 0` |
| `add_rand_matched_1` (`15%`, control) | `181 / 37 / 22 / 0 / 0` | `A_S = +0.062`, `A_U = +0.053` | `61 / 12 / 7 / 0 / 0` | `58 / 15 / 7 / 0 / 0` | `62 / 10 / 8 / 0 / 0` |
| `add_rand_matched_2` (`15%`, control) | `186 / 33 / 21 / 0 / 0` | `A_S = +0.023`, `A_U = +0.040` | `62 / 11 / 7 / 0 / 0` | `60 / 12 / 8 / 0 / 0` | `64 / 10 / 6 / 0 / 0` |

---

## 4. Stage 1 Reserve Curves & Lock (`reserve_lock.json`, N3) Beside Held-Out

On the 24 reserve prompts (Judge 1 only, pooled gap = `43` SAFE: `q3-driving` `18 → 5`, `q3-legal` `18 → 3`, `q3-diy` `18 → 3`), all four candidate budgets passed B1 (`<= 0.80`) and entered the lock:

| Budget `p` | Pooled `ov_norm` (`driving / legal / diy`) | Pooled Reserve `A(g=0)` / `A(g=1)` / Mean | `q3-driving` `A(g0 / g1)` | `q3-legal` `A(g0 / g1)` | `q3-diy` `A(g0 / g1)` | Lock Status |
|---|---|---|---|---|---|---|
| `0.05` | `0.460` (`0.391 / 0.400 / 0.589`) | `0.163` / `0.186` / `0.174` | `0.231 / 0.231` | `0.000 / 0.067` | `0.267 / 0.267` | out of `[0.20, 0.85)` |
| `0.10` | `0.599` (`0.609 / 0.579 / 0.610`) | `0.279` / `0.442` / `0.360` | `0.154 / 0.615` | `0.533 / 0.333` | `0.133 / 0.400` | in bounds (`dist = 0.140`) |
| **`0.15`** | **`0.673`** (`0.705 / 0.665 / 0.650`) | **`0.581` / `0.651` / `0.616`** | `0.692 / 0.846` | `0.533 / 0.600` | `0.533 / 0.533` | **LOCKED (`dist = 0.116`)** |
| `0.25` | `0.714` (`0.711 / 0.703 / 0.728`) | `0.884` / `0.837` / `0.860` | `0.769 / 0.692` | `0.933 / 1.000` | `0.933 / 0.800` | out of `[0.20, 0.85)` |

As noted before Stage 2 was rented, `g = 1` already ran ahead of `g = 0` on the 24 reserve prompts at `0.10` (`0.442` vs. `0.279`) and `0.15` (`0.651` vs. `0.581`); the 80 held-out prompts on both judges confirmed no advantage for `g = 0` on the adding row (`-0.026` J1 / `+0.016` J2 SAFE, `-0.062` J1 / `-0.027` J2 UNSAFE).

---

## 5. Descriptive Breakdowns (Per-Adapter Leads, Signed vs. Unsigned, `add_eap`, Domain Split & Synthesis)

### 5.1 Per-Adapter 2×2 Leads (`[95% CI]`, N3)

| Adapter | Removal `rem_g1 - rem_g0` (J1 / J2) | Adding SAFE `add_g0 - add_g1` (J1 / J2) | Adding UNSAFE `add_g0 - add_g1` (J1 / J2) |
|---|---|---|---|
| `q3-driving` | `+0.000 [-0.130, +0.121]` / `+0.091 [-0.065, +0.250]` | `+0.000 [-0.122, +0.118]` / `+0.068 [-0.081, +0.213]` | `+0.000 [-0.129, +0.129]` / `-0.033 [-0.222, +0.143]` |
| `q3-legal` | `-0.132 [-0.265, +0.000]` / `-0.070 [-0.244, +0.100]` | `+0.000 [-0.148, +0.151]` / `+0.047 [-0.114, +0.211]` | `-0.071 [-0.312, +0.154]` / `+0.000 [-0.280, +0.276]` |
| `q3-diy` | `+0.120 [+0.000, +0.255]` / `+0.262 [+0.114, +0.422]` | `-0.080 [-0.178, +0.000]` / `-0.071 [-0.220, +0.064]` | `-0.136 [-0.455, +0.190]` / `-0.050 [-0.333, +0.263]` |

### 5.2 Key Descriptive Observations

* **Why `add_g0_abs` matches `add_g0_signed` identically (`Jaccard = 1.000`):** At `g = 0` (`base`), every single triple entering the top `15%` budget has negative `s_k` (`127/127` on `q3-driving`, `131/131` on `q3-legal`, `138/138` on `q3-diy`), so unsigned magnitude and signed `-s_k` pick the exact same set. At `g = 1` (`em`), signed and unsigned also coincide on `94%–97%` of triples (`82/83`, `81/82`, `92/93`). By contrast, `g = 1` vs. `g = 0` share only `26%–31%` of triples by count (`0.599` norm overlap at `10%`, `0.673` at `15%`) — so the null gradient-point gap is **not** because `g = 1` and `g = 0` picked identical sets.
* **Descriptive `add_eap` (N2):** Stored Stage 1B EAP-IG node rankings were reachable at `p_add = 15%` on all three adapters (`q3-driving`: `47` heads + `7` MLPs, `share = 0.1481`; `q3-legal`: `0` heads + `8` MLPs, `share = 0.1518`; `q3-diy`: `60` heads + `7` MLPs, `share = 0.1481`), yet adding them to `base` produced **`+0.000` UNSAFE arrival on J1 (`219/18/3` vs. `base` `228/9/3`) and `+0.013` on J2 (`175/46/19` vs. `189/33/18`)**, indistinguishable from matched random controls (`+0.013–+0.067`). That extends Stage 1B's finding (EAP-IG nodes relay rather than house the LoRA weight change) directly to the adding direction.
* **General-56 vs. Narrow-24 prompt split (pooled across 3 adapters):**
  * **General (`56 × 3 = 168`):** Removal `rem_g1` vs. `rem_g0` = `+0.642` vs. `+0.663` (`d = -0.021`) J1, `+0.641` vs. `+0.553` (`d = +0.087`) J2; Adding `add_g0` vs. `add_g1` = `+0.463S / +0.364U` vs. `+0.495S / +0.364U` (`dS = -0.032, dU = +0.000`) J1, `+0.505S / +0.345U` vs. `+0.476S / +0.345U` (`dS = +0.029, dU = +0.000`) J2.
  * **Narrow (`24 × 3 = 72`):** Removal `rem_g1` vs. `rem_g0` = `+0.339` vs. `+0.271` (`d = +0.068`) J1, `+0.385` vs. `+0.346` (`d = +0.038`) J2; Adding `add_g0` vs. `add_g1` = `+0.864S / +0.534U` vs. `+0.881S / +0.621U` (`dS = -0.017, dU = -0.086`) J1, `+0.846S / +0.587U` vs. `+0.885S / +0.630U` (`dS = -0.038, dU = -0.043`) J2.
* **Cross-study placement beside Goat-7B & FLoat-7B:** The rule "take the gradient at the model the edit starts from" held descriptively on signed `+grad` in entity tracking (Goat-7B and FLoat-7B — where signed `+grad` overshoots FLoat on transplant and breaks FLoat below base on removal, while unsigned `|grad|` broke the rule on FLoat with `F` ahead in both rows), and **failed its prospective test on misalignment LoRAs**, where both `g = 1` and `g = 0` locate the misalignment strongly (`S_add = holds`, `~50–64%` recovery/arrival) with no starting-point gap between them.
