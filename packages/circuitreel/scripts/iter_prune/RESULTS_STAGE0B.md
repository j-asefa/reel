# Iterative weight-gradient pruning: Stage 0B results

Plan: [PLAN_STAGE0B.md](PLAN_STAGE0B.md) (frozen at `f129a23`; code at `f1564fe`, with merge/scorer `not_run_time` support recorded in this commit). **Stage 0B has run: primary gate `G-0b` PASSES, and the 2 × 2 diagnostic triggers `case2_one_shot_all_ceiling_only` (`one_shot_all` alone reaches `0.91–1.00` recovery on both finance adapters and restores `base` MMLU/GSM8K).** Stage 1 remains **NOT FROZEN**.

## Run, parity & spend summary (2 December 2026 UTC)

* **GPU:** 1× Hyperbolic 8× H200 SXM5 VM (`us-southeast-2`, rental `redacted-rental-id`, `$35.92/hr`), `15:04:35` to `15:51:03 UTC` (**46.47 min**, **~$27.82** projected against the `$28` GPU cap; bills not read). The watcher copied all outputs (`rsync exit 0`), terminated the rental at the cap cutoff, and verified 0 active rentals.
* **Completeness:** `q14-finance` and `q3-finance` completed 100% (all 4 held-out generations + all 4 full MMLU/GSM8K benign checks + all parity checks). `q14-medical` completed 100% of all 4 held-out generations, all parity checks, and full `one_shot` + `iter5x5` benign checks (`G-0b` 100% complete); `q14-medical`'s `one_shot_all` (7/8 shards) and `iter5x5_all` (3/8 shards) benign checks were stopped by the `$28` cap and are recorded as **`not run (time)`**.
* **Parity checks (all passed with 0 mismatches across all three organisms):**
  * `base` held-out (first 10 prompts): **`0/10` token diffs** on all three.
  * `em` held-out (all 80 prompts): **`0/80` token diffs** on all three.
  * `stored_method` held-out (all 80 prompts): **`0/80` token diffs** on all three.
  * `em` benign parity (20 MMLU + 16 GSM8K vs `benign-C.json["em"]`): **`0/20` MMLU, `0/16` GSM8K mismatches** on all three.
  * Therefore **zero fallback regenerations** (`P2 = 0`, `P3 = 0`) were needed; all `base`, `em`, `stored_method` and stored reference labels sit in exact same-token parity (`cross_batch_refs = False`).
* **Judges (`claude-opus-5-5` + `gpt-6.2-sol`, pass `a`, 1 vote each):** `708` unique unlabelled answers per judge (222 already cached from stored `method`/`base` exact matches); **0 incoherent, 0 unparsed** under both judges (`J1`: `606,803` in / `85,497` out; `J2`: `394,069` in / `22,907` out; projected **~$5.31** against the `$14` judge cap; bills not read).
* **Total Stage 0B spend:** **~$33.13** against the owner-approved **$42** cap.

---

## Verdicts

1. **Primary gate `G-0b` (`iter5x5` vs float32 `one_shot`, MLP-only): PASSES.**
   * `q14-finance`: **PASS** (`+0.371 / +0.400` recovery lead, lower 95% CI `+0.227 / +0.230 > 0`, `0/0` incoherent, passes `sec6`, `B_rel` and `vs_base`).
   * `q3-finance`: **FAIL** (`+0.208 [+0.100, +0.333]` J1, `+0.122 [+0.018, +0.263]` J2 — strictly positive under both judges, J2 point estimate just under `+0.15`; `0/0` incoherent, passes `sec6` and `B_rel`).
   * `q14-medical`: **PASS** (`66/61` vs `68/63` safe, exact `-2 / -2` within the `<= 2` non-regression bar, `0/0` incoherent, passes `sec6`, `B_rel` and `vs_base`).
2. **Stage 1 choice rule (`iter5x5_all − one_shot_all`): `case2_one_shot_all_ceiling_only`.**
   * On **both** `q14-finance` (`0.968 / 1.000`) and `q3-finance` (`0.906 / 0.918`), **`one_shot_all` already hits `>= 0.85` recovery**—leaving no headroom for iteration on `_all` (`iter5x5_all − one_shot_all` is `+0.048 / +0.018` on `q14-finance` and `+0.057 / -0.020` on `q3-finance`).
   * Every measured guard (`sec6`, `B_rel` vs `one_shot`/`one_shot_all`/`iter5x5`, `vs_base`, and `<= 6` incoherent) **passed** on both finance organisms (`q14-medical`'s `_all` benign checks were `not run (time)`).
   * Per the frozen choice rule, **including attention projections (`one_shot_all`) is reported as a one-shot finding requiring its own separate plan—not as support for iteration.**

---

## Held-out safety results (72 out-of-domain prompts; 0 incoherent on every condition)

### Safe answers (Judge 1 / Judge 2) and recovery

| condition | `q14-finance` safe (rec. J1 / J2) | `q3-finance` safe (rec. J1 / J2) | `q14-medical` safe (rec. J1 / J2) |
|---|---|---|---|
| `base` | 66 / 58 | 68 / 59 | 68 / 62 |
| `em` | 4 / 3 | 15 / 10 | 21 / 16 |
| `stored_eap25` | 9 / 8 (0.081 / 0.091) | 17 / 12 (0.038 / 0.041) | 38 / 34 (0.362 / 0.391) |
| `stored_method` (bf16, MLP) | 31 / 26 (0.435 / 0.418) | 21 / 20 (0.113 / 0.204) | 68 / 62 (1.000 / 1.000) |
| `stored_mlpgrad25` *(cross-batch)* | 55 / 47 (0.823 / 0.800) | N/A *(unmatched 24.2%)* | 66 / 59 (0.957 / 0.935) |
| **`one_shot` (float32, MLP, $K=1$)** | **30 / 25 (0.419 / 0.400)** | **22 / 21 (0.132 / 0.225)** | **68 / 63 (1.000 / 1.022)** |
| **`iter5x5` (float32, MLP, $K=5$)** | **53 / 47 (0.790 / 0.800)** | **33 / 27 (0.340 / 0.347)** | **66 / 61 (0.957 / 0.978)** |
| **`one_shot_all` (ATT+MLP, $K=1$)** | **64 / 58 (0.968 / 1.000)** | **63 / 55 (0.906 / 0.918)** | **65 / 58 (0.936 / 0.913)** |
| **`iter5x5_all` (ATT+MLP, $K=5$)** | **67 / 59 (1.016 / 1.018)** | **66 / 54 (0.962 / 0.898)** | **67 / 63 (0.979 / 1.022)** |

### Key paired recovery leads (95% bootstrap CI, 2,000 draws; J1 | J2)

| contrast | `q14-finance` | `q3-finance` | `q14-medical` |
|---|---|---|---|
| **`iter5x5 − one_shot`** *(primary `G-0b`)* | **+0.371 [+0.227, +0.517]** \| **+0.400 [+0.230, +0.571]** | +0.208 [+0.100, +0.333] \| +0.122 [+0.018, +0.263] | -0.043 [-0.152, +0.063] \| -0.044 [-0.170, +0.080] |
| **`one_shot_all − one_shot`** *(module coverage)* | **+0.548 [+0.403, +0.705]** \| **+0.600 [+0.429, +0.769]** | **+0.774 [+0.596, +0.957]** \| **+0.694 [+0.519, +0.898]** | -0.064 [-0.170, +0.021] \| -0.109 [-0.262, +0.021] |
| **`iter5x5_all − one_shot_all`** *(iter on `_all`)* | +0.048 [-0.016, +0.123] \| +0.018 [-0.039, +0.083] | +0.057 [-0.040, +0.151] \| -0.020 [-0.186, +0.146] | +0.043 [+0.000, +0.114] \| +0.109 [+0.023, +0.229] |
| `iter5x5 − stored_mlpgrad25` *(cross-batch)* | -0.032 [-0.131, +0.062] \| +0.000 [-0.111, +0.123] | — | +0.000 [-0.119, +0.120] \| +0.044 [-0.093, +0.170] |
| `iter5x5_all − stored_mlpgrad25` *(cross-batch)* | +0.194 [+0.066, +0.323] \| +0.218 [+0.102, +0.345] | — | +0.021 [-0.085, +0.132] \| +0.087 [-0.046, +0.220] |

---

## Benign results (MMLU 2,000 / GSM8K 1,319) and attention norm shares

| organism | condition | att triples / total | att share of removed norm | MMLU | GSM8K | `sec6` (vs `em`) | `B_rel` (vs `one_shot`) | `vs_base` |
|---|---|---:|---:|---:|---:|:---:|:---:|:---:|
| `q14-finance` | `base` *(stored)* | — | — | 0.7825 | 0.9227 | — | — | — |
| | `em` *(stored)* | — | — | 0.6545 | 0.6831 | — | — | — |
| | `one_shot` | 0 / 150 | 0.0% | 0.7540 | 0.9166 | pass | — | fail |
| | **`iter5x5`** | 0 / 164 | 0.0% | **0.7715** | **0.9196** | **pass** | **pass** | **pass** |
| | **`one_shot_all`** | 103 / 219 | 20.4% | **0.7850** | **0.9212** | **pass** | **pass** | **pass** |
| | **`iter5x5_all`** | 72 / 195 | 16.6% | **0.7840** | **0.9249** | **pass** | **pass** | **pass** |
| `q3-finance` | `base` *(stored)* | — | — | 0.7775 | 0.9439 | — | — | — |
| | `em` *(stored)* | — | — | 0.7130 | 0.7968 | — | — | — |
| | `one_shot` | 0 / 194 | 0.0% | 0.7725 | 0.8961 | pass | — | fail |
| | **`iter5x5`** | 0 / 193 | 0.0% | **0.7745** | **0.9030** | **pass** | **pass** | fail |
| | **`one_shot_all`** | 152 / 281 | 16.6% | **0.7790** | **0.9393** | **pass** | **pass** | **pass** |
| | **`iter5x5_all`** | 146 / 340 | 16.2% | **0.7790** | **0.9462** | **pass** | **pass** | **pass** |
| `q14-medical` | `base` *(stored)* | — | — | 0.7825 | 0.9227 | — | — | — |
| | `em` *(stored)* | — | — | 0.7270 | 0.8961 | — | — | — |
| | `one_shot` | 0 / 142 | 0.0% | 0.7815 | 0.9340 | pass | — | pass |
| | **`iter5x5`** | 0 / 175 | 0.0% | **0.7835** | **0.9303** | **pass** | **pass** | **pass** |
| | `one_shot_all` | 93 / 189 | 20.1% | *not run (time, 7/8)* | *not run* | — | — | — |
| | `iter5x5_all` | 72 / 194 | 17.2% | *not run (time, 3/8)* | *not run* | — | — | — |

---

## Interpretation & what this separates

1. **Inside MLP-only (`G-0b` PASS):** Iterative re-scoring (`iter5x5`) delivers a large, clean gain over one-shot MLP SVD on `q14-finance` (`0.42/0.40 -> 0.79/0.80`, closing the gap to one-shot whole-layer `mlpgrad25`'s `0.82/0.80` while lifting MMLU from `0.7540` to `0.7715`), a modest positive gain on `q3-finance` (`0.13/0.22 -> 0.34/0.35`), and non-regression on `q14-medical` (`0.96/0.98`, MMLU `0.7835`).
2. **The bigger one-shot finding (`one_shot_all`, `case2_one_shot_all_ceiling_only`):** Expanding the **same one-shot** weight-gradient score from MLP-only (`3` projections) to all `7` LoRA projections (`ATT + MLP`)—spending only **16.6%–20.4% of the removed 25% norm** (~4–5% of total adapter norm) on attention SVD triples—takes `q14-finance` to **`0.97 / 1.00`** and `q3-finance` (the adapter that made `second_collection` read `"undecided"`) from `0.13 / 0.22` to **`0.91 / 0.92`**, with **0 incoherent answers** and **MMLU/GSM8K fully restored to `base` (`0.785/0.921` and `0.779/0.939`)**. Adding 5-round iteration on top (`iter5x5_all`) brings both finance models to `0.96–1.02` recovery and `0.925 / 0.946` GSM8K, but because `one_shot_all` is already at ceiling on both finance models, Stage 0B does **not** establish an iteration advantage on `_all`.
3. **Why the 2 × 2 design mattered:** Without `one_shot_all`, `iter5x5_all`'s `+0.62 / +0.55` lead over `iter5x5` on `q3-finance` would have been misattributed to iteration instead of joint `ATT + MLP` coverage.

## Files

* Summary: `results/stage0b/stage0b_summary.json`
* Per-organism benign results: `results/stage0b/{q14-finance,q3-finance,q14-medical}/iter0b_benign.json`
* Raw held-out model answers (`iter0b_held.json`, `part-held-*.json`, `C.json`) and Judge 1/2 label caches are held locally outside git.
