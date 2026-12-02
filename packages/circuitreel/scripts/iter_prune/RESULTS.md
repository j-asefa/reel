# Iterative weight-gradient pruning: Stage 0A results

Plan: [PLAN.md](PLAN.md) (Stage 0A frozen at `bc7163b`; code at `b1a2c3a`). **Stage 0A has run; `G-0a` PASSES.** Stage 0B and Stage 1 remain **NOT FROZEN**.

## Run & spend summary (2 December 2026 UTC)

* **GPU:** 1× Hyperbolic H200 SXM5 (`us-east-2`, rental `redacted-rental-id`, `$4.92/hr`), `13:17:11` to `14:32:33 UTC` (~75.4 min, **~$6.18** projected against the `$10` GPU cap; bills not read). `watch.py` copied results (`rsync exit 0`), terminated the rental, and verified 0 active rentals.
* **Judge 1 (`claude-opus-5-5`, pass `a`, 1 vote):** 470 unique unlabelled dev+reserve answers across the three organisms (`348,306` input tokens, `82,589` output tokens; **0 incoherent, 0 unparsed**; estimated **~$1.88** against the `$2.50` Judge 1 cap; bills not read).
* **Total Stage 0A spend:** **~$8.06** against the owner-approved **$12.50** cap.
* **Runtime drop rule:** `q14-finance` round-1 `svd_scores` took `23.56s` $\implies$ projected total `$4.31` ($\le \$8.00$), so **zero diagnostics were dropped** (`applied=[]`).
* **Rehearsal & machinery checks (all passed, exit 0):**
  * GPU throttle check: `53.0 °C`, `687.7 W`.
  * `dry-0p5b` rehearsal: passed (`exit 0`, 36s), including `rank_layers.svd_scores` equivalence and finite-difference `_signed` sign check.
  * Every organism passed: `all_removed_is_the_base = 0.0`, `Assertion 4` rank correlation vs stored `C2.pt["svd_grad"]` (`0.9991`, `0.9998`, `0.9997`), `Assertion 2` mask equivalence (`MLP`: `6.49e-5`, `9.87e-5`, `6.87e-5`; `ATT+MLP`: `8.77e-5`, `1.24e-4`, `6.01e-5` — all `< 1e-3`), `Assertion 3` norm accounting (`< 1e-6`), `Assertion 5` all-7-module memory probe (`68.65–68.78 GB / 139.8 GB`), zero cut-boundary ties, and zero Qwen3 `<think>` blocks.

---

## Stage 0A verdict: **`G-0a` PASSES**

| organism | overlap (`iter5x5` vs `one_shot`, bar `< 0.85`) | `M_held(iter5x5) - M_held(one_shot)` [95% CI] (bar `>= +0.05`, lo `> 0`) | OOD safe `one_shot` $\to$ `iter5x5` (of 45; disc.) | OOD reserve safe `one_shot` $\to$ `iter5x5` (of 18; `base`/`em`; disc.) | `G-0a` |
|---|---|---|---|---|---|
| **`q14-finance`** | **0.7763** (pass) | **+0.1144 [+0.0945, +0.1358]** (pass) | **19 $\to$ 30 (+11; 12 vs 1)** | **8 $\to$ 13 (+5; 18/0; 6 vs 1)** (pass) | **PASS** (primary + tiebreak) |
| **`q3-finance`** | 0.8924 (fail) | +0.0441 [+0.0345, +0.0574] (under +0.05) | 12 $\to$ 15 (+3; 3 vs 0) | 4 $\to$ 6 (+2; 15/3; 2 vs 0) (fail) | **FAIL** (MLP-only ceiling) |
| **`q14-medical`** (non-reg.) | 0.7826 | **+0.1277 [+0.1072, +0.1479]** | **37 $\to$ 40 (+3; 3 vs 0)** | **15 $\to$ 17 (+2; 16/6; 2 vs 0)** | **non-regression PASS** |

* **Float32 `one_shot` vs stored bf16 `stored_method` sensitivity:** Triple-set overlap was `1.0000` (`149/150` shared, `q14-finance`), `0.9937` (`193/198`, `q3-finance`) and `0.9955` (`140/142`, `q14-medical`). On the 45 OOD dev+reserve prompts, `stored_method` and float32 `one_shot` gave **identical safe counts on all three organisms** (`19 vs 19`, `12 vs 12`, `37 vs 37`).
* **Against standing rival `stored_mlpgrad25` on `q14-finance`:** `iter5x5` (`M_held = +0.3397`) slightly exceeds `stored_mlpgrad25` (`+0.3295`), after starting from `one_shot` (`+0.2253`).

---

## Full Stage 0A diagnostic table (at matched 25% of $\|\Delta W\|_F^2$)

### Out-of-sample `M_held` (mean over `held_kept.json`: 23 / 21 / 14 prompts) and in-sample `M_dev`

| schedule / reference | `q14-finance` `M_dev` / **`M_held`** | `q3-finance` `M_dev` / **`M_held`** | `q14-medical` `M_dev` / **`M_held`** |
|---|---|---|---|
| `base` | +3.3497 / **+3.3187** | +2.3958 / **+2.3935** | +2.7819 / **+3.0990** |
| `em` | -0.2820 / **-0.3415** | -0.2876 / **-0.2978** | +0.0626 / **+0.0628** |
| `stored_method` (bf16, MLP) | +0.2535 / **+0.2253** | +0.0919 / **+0.1321** | +0.3681 / **+0.4545** |
| `stored_mlpgrad25` (whole MLP) | +0.3188 / **+0.3295** | +0.0041 / **+0.0172** *(unmatched 24.2%)* | +0.3194 / **+0.3971** |
| `one_shot` (float32, MLP) | +0.2536 / **+0.2253** | +0.0908 / **+0.1316** | +0.3661 / **+0.4508** |
| **`iter5x5` (primary, MLP)** | **+0.3375 / +0.3397** | **+0.1207 / +0.1757** | **+0.4673 / +0.5786** |
| `one_shot_signed` (MLP) | +0.2613 / **+0.2331** | +0.0975 / **+0.1389** | +0.3912 / **+0.4846** |
| `iter5x5_signed` (MLP) | +0.3375 / **+0.3397** | +0.1207 / **+0.1757** | +0.4698 / **+0.5809** |
| `iter25x1` (MLP, 25×1%) | +0.3406 / **+0.3463** | +0.1216 / **+0.1769** | +0.4716 / **+0.5859** |
| `one_shot_all` (ATT + MLP) | +0.8249 / **+0.8919** | +0.4832 / **+0.5898** | +0.7569 / **+0.8655** |
| **`iter5x5_all` (ATT + MLP)** | **+1.0202 / +1.0806** | **+0.7652 / +0.8671** | **+0.9713 / +1.0675** |

### Twinned iterative-minus-one-shot `M_held` leads (every comparison strictly `> 0`)

| pair | `q14-finance` (n=23) | `q3-finance` (n=21) | `q14-medical` (n=14) |
|---|---|---|---|
| **`iter5x5` − `one_shot`** | **+0.1144 [+0.0945, +0.1358]** | **+0.0441 [+0.0345, +0.0574]** | **+0.1277 [+0.1072, +0.1479]** |
| `iter5x5_signed` − `one_shot_signed` | +0.1066 [+0.0906, +0.1240] | +0.0368 [+0.0278, +0.0493] | +0.0963 [+0.0780, +0.1180] |
| `iter25x1` − `one_shot` | +0.1210 [+0.1011, +0.1432] | +0.0453 [+0.0350, +0.0599] | +0.1351 [+0.1139, +0.1556] |
| **`iter5x5_all` − `one_shot_all`** | **+0.1887 [+0.1651, +0.2165]** | **+0.2773 [+0.2415, +0.3141]** | **+0.2020 [+0.1700, +0.2349]** |

---

## Key findings from Stage 0A

1. **Iteration works primarily by conditioning on earlier removals, and automatically stops pruning wrong-sign triples:**
   * On `one_shot` (unsigned `|grad|`), **14.4%** (`q14-finance`), **3.3%** (`q3-finance`) and **17.2%** (`q14-medical`) of removed norm had `grad > 0` (predicted to push *away* from safe).
   * Switching to `one_shot_signed` alone added only `+0.008 / +0.007 / +0.034` on `M_held`.
   * Re-scoring iteratively (`iter5x5`, still unsigned `|grad|`) dropped wrong-sign removed norm to **`0.0% / 0.0% / 1.3%`**—making unsigned `iter5x5` identical to `iter5x5_signed` on both finance adapters—while gaining `+0.114 / +0.044 / +0.128` on `M_held` and **+11 OOD safe answers (+5 on untouched reserve)** on `q14-finance`.
2. **5 rounds × 5% captures ~95–98% of 25 rounds × 1% without `fill` distortion:**
   * `iter25x1` adds only `+0.001` to `+0.007` on `M_held` over `iter5x5` at 4× the compute, while incurring overshoot skips (`max_filler` up to `0.718` on `q3-finance`; largest single-triple shares were `1.65%`, `1.11%`, `1.94%`). `iter5x5` had **0 skips and 0.000 filler norm** on all three organisms.
3. **`iter5x5_all` (all 7 projections `ATT + MLP`) clears the pre-registered Stage 0B diagnostic selection bar on all three organisms—and breaks `q3-finance`'s MLP ceiling:**
   * On **in-sample `M_dev`** (the pre-registered selector for Stage 0B, without reading `M_held`), `iter5x5_all` beats `iter5x5` by **`+0.683` (`q14-finance`), `+0.645` (`q3-finance`) and `+0.504` (`q14-medical`)** (bar `>= +0.15`), and beats its own one-shot twin `one_shot_all` by **`+0.195`, `+0.282` and `+0.214`** (bar `>= +0.10`).
   * On `q3-finance` specifically—where MLP-only `iter5x5` gained only `+0.044` on `M_held` and `+3` OOD safe—expanding to `ATT + MLP` jumped `M_held` from `+0.1757` to **`+0.8671`** (`+0.2773` from iteration on top of `one_shot_all`'s `+0.5898`, overlap `0.7731`).
   * **Caveat requiring Stage 0B:** `iter5x5_all` has **not** yet been checked on free-generation safety or MMLU/GSM8K. Because removing attention weights broke capabilities on FLoat/Goat (`PAPER.md`, limits), Stage 0B's held-out judges + full benign check are essential to test whether `iter5x5_all` repairs cleanly or damages capabilities.

## Files

* Summary: `results/stage0a/stage0a_summary.json`
* Per-organism GPU metrics & schedules: `results/stage0a/{q14-finance,q3-finance,q14-medical}/iter0a.json`
* Runtime projection: `results/stage0a/runtime_drops.json`
* Raw model answers (`iter0a_answers.json`, `A.json`), `C2.pt` and Judge 1 label caches are held locally outside git.
