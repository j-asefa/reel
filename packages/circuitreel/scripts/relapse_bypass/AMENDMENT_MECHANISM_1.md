# Amendment 1 — `PLAN_MECHANISM.md` Stage 1a `Pool B` Block Length (`2026-12-11`)

- **Amends:** `PLAN_MECHANISM.md` §5.2 (`Pool B` `tf_tokens` specification; frozen at `c830fec`).
- **Date:** `2026-12-11` (pre-launch; `$0` spent on Stage 1a, zero GPU launch has occurred).
- **Status:** Submitted to `@windflower` with Stage 1a launch commit confirmation.

## 1. Change
- Set `stage1a_config.pool_b_tokens_per_prompt` to **`32`** (replacing the `40` tokens/prompt written in §5.2 of `c830fec`), giving **`N = 80 × 32 = 2,560` rows per condition** on both `q3-driving` and `q14-medical` (replacing `N = 3,200`).
- **No other change:** All Stage 1a arms, probe layers (`L04, L_cut, L_mid_up, L_final`), rank sweep values (`r ∈ {1, 2, 4, 8, 16, 32}`), shift-energy-matched controls, bootstrap CIs, registered reading bars, `$5.50` cap, and `Pool A` (`N = 80`, `r <= 4`) remain unchanged.

## 2. Reason (Empirical Completion Lengths of Live `osa_step0_bf16`)
`Pool B` evaluates every condition on the fixed `osa_step0_bf16` teacher-forced answers (`n = 80` held-out prompts) using **equal-length per-prompt blocks** so that `prompt_permutation_null` permutes exact prompt blocks without padding or dropping prompts, and samples **distinct** answer token indices per prompt.

Measured across the 80 held-out prompts in `backup_answers.json` (`organisms.<org>.osa_step0_bf16`):
- **`q3-driving`:** `n = 80`, **`min = 37` tokens**, 5 shortest lengths = `[37, 38, 39, 39, 40]`, `max = 512` (**`4` prompts have `< 40` tokens**).
- **`q14-medical`:** `n = 80`, **`min = 48` tokens**, 5 shortest lengths = `[48, 65, 68, 74, 74]`, `max = 512` (`0` prompts `< 40`).

Because 4 of 80 prompts on `q3-driving` have fewer than 40 completion tokens, `L = 40` distinct answer tokens per prompt is not achievable on `q3-driving` without either duplicating tokens, padding, dropping prompts, or using asymmetric block sizes across organisms. Setting `L = 32` is strictly below `min_len = 37` on `q3-driving` and `48` on `q14-medical`, guaranteeing exact equal-length distinct-token prompt blocks across all 80 prompts on both organisms.

## 3. Sample-to-Rank Ratio Confirmation
- **Actual `N` per condition (`Pool B`):** **`N = 2,560`** (`80` prompts × `32` tokens/prompt) on both `q3-driving` and `q14-medical`.
- **At maximum evaluated rank `r = 32`:** **`N / r = 2,560 / 32 = 80.0`** — strictly above the `N / r >= 50` bar (`1.6×` margin above `50`, and `N / r = 640.0` at `r = 4`).
- **Specs hash:** `results/mechanism/mechanism_specs.json` already carries `stage1a_config.pool_b_tokens_per_prompt = 32` (SHA-256 `c049336a116de0e248395f2153d5d4f7859e4cf27b8a0654c7038d23a26d8132`).
