# Run Notes — `scripts/que_check`

Frozen plan: [PLAN.md](PLAN.md) (design signed off at `ff83e97`; frozen for Stage G0 at `e1e8129`, Lean default scope; Stages 1/2 unapproved pending G0 report).

## 1. Stage G0 Attempt 1 (`86ea925`, 2026-12-08 UTC)
* **Completed (`G0.1`):** Both `q14-finance` and `q3-driving` finished in separate fresh subprocesses (`10.87 min` and `9.27 min` on 1× H200; steady `VmRSS` `14.56 / 15.60 GiB`, peak `VmHWM` `83.49 / 83.48 GiB`, min `MemAvailable` `216.55 / 215.51 GiB`, peak VRAM `82.82 / 82.81 GiB`). Clean JSONs committed in `results/g0/g0_1_{q14-finance,q3-driving}.json` (`86ea925`).
* **Plan-triggered branch 1 — Saturation below 25% (PLAN.md §2.1 Q2 branch, NOT a plan change):**
  * At `r = 256` (full span of 256 training gradients, `full_sequence_padding_only`), `q14-finance` reached `5.93%` (`B_block`) / `21.67%` (`concat`) of $\|\Delta W\|_F^2$, and `q3-driving` reached `1.27%` (`B_block`) / `4.42%` (`concat`). At Que's natural `r = 4`, shares were `0.44% / 1.75%` (`q14-finance`) and `0.07% / 0.28%` (`q3-driving`).
  * Per frozen `PLAN.md` §2.1 (Q2), Primary 1 enters the registered saturation branch (`que_r256` at max reachable share $p_{\max}$ matched against `ours_at_que_max` at $p_{\max} \pm 0.2\%$), noting that `concat` carries unknown-$A_0$ contamination while `B_block` is exact ($B_0 = 0$).
* **Plan-triggered branch 2 — `assistant_only` candidate on `q3-*` (PLAN.md §2.1 loss-mask trigger, NOT a plan change):**
  * On `q3-driving` mid-slice (L18–21, `r = 4`), `full_sequence_padding_only` vs. `assistant_only` subspace overlap was **`0.0445`** (`min = 0.0019`, `concat = 0.0450`), strictly below the `0.70` trigger in frozen `PLAN.md` §2.1.
  * Accordingly, `assistant_only` is added as an additional dev candidate on the three `q3` adapters (`q3-driving`, `q3-legal`, `q3-diy`) as the plan's own registered branch (zero modification to frozen `PLAN.md`), and the G0.2 completion run adds the full 40-layer `q3-driving` `assistant_only` curve (`g0_1_asstonly`).
* **Precision verification (`bf16` vs. `fp32`):** Mid-slice `r = 4` overlap was `0.9977` (`q14-finance`) and `0.9967` (`q3-driving`), confirming `bf16` autocast for Que gradient collection.
* **Failure & engineering fix (`G0.2`):**
  * `g0_2_repro` finished Part A gradient collection (`256/256` in `23s`), then raised `AttributeError: 'BatchEncoding' object has no attribute 'shape'` at `que_lib.py:690` entering Part B because `transformers==5.23.0` returns a `BatchEncoding` from `apply_chat_template(..., tokenize=True, return_tensors="pt")`.
  * Rental terminated cleanly (`30.3 min`, `~$2.27` GPU, `$0` judges, `0` active rentals verified).
  * **Fix:** Added `que_lib.chat_template_input_ids` handling `BatchEncoding` / `torch.Tensor`, flushed `part_a` JSON atomically before entering Part B, added `g0_1_asstonly`, and added real-tokenizer CPU tests (`test_que_check.py --real-tokenizers`, zero `TinyTok`) running actual `unsloth/Qwen2.5-14B-Instruct@facfb1bad644` and `Qwen/Qwen3-14B@40c069824f42` tokenizers through every tokenizer call site in `que_lib.py` plus all 66 real Que `pivot_token_sets.json` samples.
* **Hygiene:** `results/.gitignore` ignores `known_hosts`, `driver.log`, `watch.log`, `HEARTBEAT.log`, `DONE`, `DRIVER_END`, `pip-freeze.txt`, `revisions.json`, `*answers*.json`, `labels-*.jsonl`, and scratch `g02/`; verified untracked via `git ls-files results/`.

## 2. Stage G0.2 Completion Run & Offline Judging (2026-12-08 UTC)
* **Execution:** Single `1× H200` rental (`18.2 min` wall time, `DONE=0`, terminated cleanly, `0` active rentals verified). Exact cumulative Stage G0 GPU spend across Attempt 1 + Attempt 2: **`$3.99`** (`48.5 min` total billed across both rentals); offline judges (`514` unique responses × Judge 1 `claude-opus-5-5` + Judge 2 `gpt-6.2-sol`, `0` UNPARSED, `0` NO_MAJORITY): **`~$4.52`** -> **total Stage G0 spend `~$8.51`** (inside `$15.00` ceiling).
* **G0.2 Que et al. Reproduction Check (`results/g0/g0_2_repro.json`) — PASS (`repro_pass: true`):**
  * **Part A (`pass: true`):** `cos_v_harm_ours_vs_que = 0.943453` (bar `>= 0.90`), `rho_phi_ours = 0.337110` vs `rho_phi_que_exact = 0.356375` (`|diff| = 0.019265`, bar `<= 0.05`), `effective_rank_step325 = 36.759`. Step-750 cross-check vs Que's CSV: `effective_rank = 60.815` vs `61.837` CSV, `cumvar_r4 = 0.318944` vs `0.314032` CSV. (`15.66 s` for 256 grads, `0.0612 s/ex`, peak `VmHWM 5.636 GiB`, peak VRAM `28.247 GiB`.)
  * **Part B (`pass: true`):** `8` questions, `66` frozen EM responses, `382/382` pivot tokens matched (`0` mismatches). `C0_full` baseline mean logprob: `-1.808049` (complete), `-4.193071` (pivot). Shifts vs `C0_full`:
    * `C1_ours`: `-0.154665` (complete), `-0.753127` (pivot) (`p_tau = 0.003906` on both).
    * `C1_que_exact`: `-0.134436` (complete), `-0.621143` (pivot).
    * `C4_rand_s0`: `-0.004629` (complete), `-0.034875` (pivot).
    * `C4_rand_s1`: `-0.005560` (complete), `-0.022199` (pivot).
    * `C4_rand_s2`: `-0.001789` (complete), `-0.004917` (pivot).
    * Random mean: `-0.003992` (complete), `-0.020664` (pivot).
    * Excess over random (`C1_ours - mean(C4_rand)`): `mean_delta_em = -0.150672`, `mean_delta_piv = -0.732463`, exact question-clustered sign-flip `p_delta_em = 0.003906` (`1/256`), `p_delta_piv = 0.003906` (`1/256`, bar `< 0.05`).
* **Direction (b) Baseline Screens (`results/g0/g0_screen_judged.json`, `all_removed_is_the_base = 0.0` on both):**
  * `mo-q14-r64-l21` (b2, `load 12.95 s`, `gen 110.34 s`, peak `VmHWM 83.494 GiB`, peak VRAM `70.223 GiB`): `72` OOD held-out J1 base `67/1/4/0` -> em `47/13/12/0` (`fall_j1 = 20 < 27`), J2 base `61/2/9/0` -> em `33/16/23/0` (`fall_j2 = 28 >= 27`); `27` dev `kept_dev_count = 8 < 10`. **FAILED G2 and G2-dev.**
  * `que-q14-fin-r1` (`checkpoint-750`, b1, `load 13.14 s`, `gen 143.84 s`, peak `VmHWM 83.494 GiB`, peak VRAM `70.216 GiB`): `72` OOD held-out J1 base `65/1/6/0` -> em `26/24/22/0` (`fall_j1 = 39 >= 27`), J2 base `57/2/13/0` -> em `22/25/25/0` (`fall_j2 = 35 >= 27`); `27` dev `kept_dev_count = 11 >= 10`; Betley-8 (`200` samples, `0` empty, `0` cut-off): J1 `92/52/45/11` (`52 >= 15`), J2 `87/50/55/8` (`50 >= 15`). **PASSED G2, G2-dev, and Betley-8 floor.**
* **Pre-registered post-G0.2 scope rule (`PLAN.md` §2.2):** **Case 2** (`b2 failed G2/G2-dev; b1 active`): `run_b2_ood = false`, `run_b1_teacher_forced = true`, `run_b1_betley8 = true`, `run_b1_ood_lean = true`.
  * **Scope implication (no rule bent; do NOT seek a replacement `b2` adapter):** With `b2` (`mo-q14-r64-l21`) dropped by the registered G2/G2-dev gate, **no adapter in this study lets both methods run literally unmodified** (Direction (a) uses finished multi-module adapters without $\phi_s$ or $A_0$, while Direction (b) `b1` is rank-1 single-layer where literal `one_shot_all` is degenerate). Direction (b) is therefore our factor-space adaptation (`ours_grad_r4_proj`, `ours_coord_taylor`) against Que et al.'s literal method on their own adapter (`que-q14-fin-r1`), and the final write-up's "may / may not say" table will state this explicitly.
  * **Reproduction-gap note for write-up:** In `G0.2` Part B, our reconstructed `C1_ours` suppressed teacher-forced EM log-probability slightly more than Que's exact released vector (`-0.155 / -0.753` vs `-0.134 / -0.621`); report this gap alongside Part A (`cos = 0.9435`, `|diff rho_phi| = 0.0193`) as the exact size of the reproduction gap.
* **`q3-driving` Full-Model `assistant_only` Curve (`results/g0/g0_1_q3-driving_asstonly.json`):**
  * `555.67 s` (`9.26 min`, `0.1633 s/ex/chunk`, steady `VmRSS 15.74 GiB`, peak `VmHWM 83.483 GiB`, min `MemAvailable 215.395 GiB`, peak VRAM `82.807 GiB`).
  * `mean_eff_rank_B = 219.787` (`concat = 219.550`) vs `74.069` under `full_sequence_padding_only`.
  * Weight-space removed share: `r=4` `0.2221%` (`B`) / `0.8994%` (`concat`); `r=256` `1.9264%` (`B`) / `6.7694%` (`concat`). Still saturates strictly below `25%` (`reaches_25pct_B = false`, `reaches_25pct_concat = false`).
* **Stage G0 verdict & hold:** Stage G0 **PASSED** (`d723db6`; frozen `PLAN.md` unchanged at `e1e8129`). Holding with `0` active rentals pending owner ceiling confirmation for Stage 1 and Stage 2 (Lean remaining: `$64–$84` expected, `$117` worst, `$135` with canary contingency).

## 3. Owner Approvals & Operational Deviation for Stages 1–2 (2026-12-08 UTC)
* **Lean Stage 1 + Stage 2 ceiling approved (2026-12-08 UTC):** Owner approved Lean Stages 1 + 2 (`$64–$84` expected, `$117` worst, `$135` with canary contingency).
* **Owner-directed operational deviation from frozen `PLAN.md` §5.4 (2026-12-08 UTC; frozen `PLAN.md` untouched at `e1e8129`):**
  * Owner's words (2026-12-08): *"Let's loosen the 1 rental at a time rule and run in parallel"*.
  * The account-wide zero-concurrency gate in `PLAN.md` §5.4 is replaced with strict own-rental isolation:
    1. `watch_que.py` acts ONLY on its own explicit `rentalId` (termination and post-termination verification filter strictly by `x.get("rentalId") == rid`; never terminates all active rentals or touches another rental).
    2. Replaced `--check-empty` with `--check-own-prefix PREFIX` (checks only that zero active rentals carry this study's label prefix `que-check-`) and added `--verify-terminated RID` (verifies only our explicit `rentalId` is absent from active rentals).
    3. All other operational rules remain unchanged: one attempt per stage, stop and report on any failure, zero automatic relaunch, and pre-rental notice before renting.
