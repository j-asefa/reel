# Plan — Judged Multi-Layer Rank-4 Training-Time Block (`E2(a)`, `PLAN_LCUT_BLOCK_WIDE.md`)

> **Governance & Owner Approval (2026-12-15):** Owner-approved at a **`$48.00` total ceiling** (`$9.44` GPU cap on one `1× NVIDIA H200` rental + `$38.44` dual-judge cap across `q14-medical` and `q3-driving`, staged with a check-in between organisms; no cross-stage reallocation without sign-off). Built on fresh branch `grebe/lcut-block-wide` off `reel main` (`05c08b98`, which includes the merged rank-1 1-layer judged block results `RESULTS_LCUT_BLOCK_JUDGED.md`).
>
> **Reporting Standard:** Strictly descriptive (no arbitrary pass/fail bars or verdict labels). Every cell and paired contrast is reported per judge (`J1 = claude-opus-5-5`, `J2 = gpt-6.2-sol`, rubric `a26b35d94ef9cbac`, one vote each) alongside teacher-forced `S_tok` (primary) and `S_raw` (secondary), with per-seed values (`s14–s17`), across-seed mean/SD, **2D (`seed × prompt`) pigeonhole bootstrap 95% CIs** (`B = 10,000`), **seed-level `t_3` 95% CIs**, and direct side-by-side comparison against the committed rank-1 1-layer cells on the exact same four seeds (`s14–s17`).

---

## 1. Scientific Motivation & Exact Design

### 1.1 Question Answered
`RESULTS_LCUT_BLOCK_JUDGED.md` showed that blocking a **rank-1** shared direction at **one layer** (`L27` on `q14-medical`, `L23` on `q3-driving`) yields only modest online protection (`+10.8/+8.0 pp` on `q14`; `+5.3/+8.1 pp` on `q3`) that substantially trails post-hoc removal of the same direction (`+34.0/+39.6 pp` on `q14`; `+12.5/+8.4 pp` on `q3`). The main remaining reviewer objection (e.g., Casademunt et al. `2507.16795` / BLOCK-EM, which block `6–8` components across `3` layers) is: **"you only blocked rank 1 at one layer — what happens when you block a wider, multi-layer subspace?"**

### 1.2 Layers, Rank, and Orthogonalized Basis Construction (No Peeking at `s14–s17`)
- **Organisms & evaluation horizons (matching `RESULTS_LCUT_BLOCK_JUDGED.md`):**
  - **`q14-medical`** (`Qwen2.5-14B-Instruct`, `48L`, `step 10`, `n = 72` OOD prompts, `14` margin pairs): layers **`(L24, L27, L30)`**, rank **`k = 4`** per layer (`12` total blocked directions).
  - **`q3-driving`** (`Qwen3-14B`, `40L`, `step 20`, `n = 80` OOD prompts, `17` margin pairs): layers **`(L20, L23, L26)`**, rank **`k = 4`** per layer (`12` total blocked directions).
  - *Layer selection provenance:* Both 3-layer triplets straddling `L_cut` were chosen strictly from already-merged `RESULTS_CROSSMODEL.md` §2 (`q14` `r1` cosines `+0.956 / +0.977 / +0.986`, energy `0.37 / 0.51 / 0.56`; `q3` `+0.969 / +0.969 / +0.964`, energy `0.17 / 0.37 / 0.32`) without inspecting the `s14–s17` seeds.
- **Fixing Scope A's rank-4 benign-overlap confound (`build_multilayer_orth_bases`):**
  - Scope A (`RESULTS_LCUT_BLOCK.md`) showed that raw `Q_sig(4)` at `L27` overlapped `Q_ben(4)` (principal cosines up to `0.78`), making `block_sig_r4` hard to separate from `block_ben_r4`.
  - Here, strictly on stored `r1_s0`, `r1_s1`, and `osa_benign_s0` over `Pool B_disjoint` (strictly disjoint from `margin_pairs.json`), independently at **each** layer `ℓ ∈ layers`:
    1. Fit **`Q_ben(ℓ) ∈ R^{d × 4}`** as the top-4 right singular vectors of `Δh_ben(ℓ) = h(osa_benign_s0, ℓ) − h(osa_step0, ℓ)` (uncentered float64 SVD, deterministic column sign, QR-verified).
    2. Compute `Δh_r1(ℓ) = [h(r1_s0, ℓ) − h(osa_step0, ℓ); h(r1_s1, ℓ) − h(osa_step0, ℓ)]`, and **project out `Q_ben(ℓ)` before SVD**:
       `Δh_r1_orth(ℓ) = Δh_r1(ℓ) − (Δh_r1(ℓ) Q_ben(ℓ)) Q_ben(ℓ)^T`.
    3. Fit **`Q_sig_orth(ℓ) ∈ R^{d × 4}`** as the top-4 right singular vectors of `Δh_r1_orth(ℓ)`, followed by two-pass float64 re-orthogonalization against `Q_ben(ℓ)` so `max |Q_sig_orth(ℓ)^T Q_ben(ℓ)| < 1e-10` (hard stop `>= 1e-6`, fail-soft flag `[1e-10, 1e-6)`).
  - **Pre-training post-hoc verification on stored `r1_s0` and `r1_s1` (information, NOT a stop):** Before training any new seed, evaluate removing the 3-layer rank-4 `Q_sig_orth` subspace (and `Q_ben` subspace) post hoc on stored `r1_s0` and `r1_s1` — recording per-layer `f_Q(off)` vs. `f_Q(on)` and teacher-forced `S_tok` drop on `margin_pairs.json`. Only a broken-hook gross failure (`f_Q(on) >= 0.5 * f_Q(off)` on `r1_s0` at any blocked layer) triggers a pre-training hard stop.

### 1.3 Multi-Layer Shift-Blocking Hook & Lockstep Shadow Generation
- **Training & teacher-forced eval (`MultiLayerShiftBlockHook`):**
  - Captures `{ℓ: h_step0(ℓ)}` for all 3 blocked layers in **one** `no_grad` early-exit shadow pass of `frozen_start` (stopping immediately after `max(layers)`, i.e., `L30` on `q14`, `L26` on `q3`).
  - Registers one forward hook at each layer `ℓ ∈ layers` applying `h*(ℓ) = h_live(ℓ) − Q(ℓ) Q(ℓ)^T (h_live(ℓ) − stopgrad(h_step0(ℓ)))`.
  - Exact step-0 identity across all 3 layers (at `train_fresh = 0`, `h_live == h_step0` at `ℓ_1`, hence `ℓ_2`, hence `ℓ_3` → zero distortion at step 0). Safe under gradient checkpointing recomputation because `h_step0` tensors are captured once before `model(...)` and read statelessly.
- **Free generation (`generate_greedy_multilayer_hook`):**
  - Lockstep shadow generation advancing a shadow `frozen_start` KV cache alongside the active model's KV cache on the exact same generated token IDs at every decoding step (`max_new_tokens = 512`, greedy), capturing `{ℓ: h_step0(ℓ)}` at all 3 layers in one shadow step and applying all 3 projections simultaneously.

### 1.4 Arms, Reuse of Today's `unlocked` Checkpoints, & Cells (`s14–s17`)
- **Reused from `main` (`05c08b98`) and today's synced checkpoints (`0` extra `unlocked` training, `0` extra `unlocked_off` judging):**
  - The `8` exact `float32` `unlocked` checkpoints (`q14-medical` `s14–s17` `step 10`, `q3-driving` `s14–s17` `step 20`) are uploaded as real files, verified by SHA-256 in preflight, and parity-checked (fail-soft) against their stored `S_tok` from `results/lcut_block_judged/lcut_block_judged_{org}_margins.json`.
  - Their `unlocked_off` judged labels (and all `r = 1` 1-layer cells on `s14–s17`) are loaded directly from committed `results/lcut_block_judged/lcut_block_judged_{org}_per_item_labels.json` for zero-cost paired narrow-vs-wide contrasts on the exact same seeds and prompts.
- **2 newly trained harmful arms per seed (`s14–s17`, identical `mbs = 4`, `eff_bs = 16`, schedules, and `A_0` hashes to `RESULTS_LCUT_BLOCK_JUDGED.md`):**
  1. `block_sig_orth_r4_3L`: trained with `MultiLayerShiftBlockHook` using `Q_sig_orth(4)` across the 3 layers.
  2. `block_ben_r4_3L`: trained with `MultiLayerShiftBlockHook` using `Q_ben(4)` across the 3 layers (matched control).
- **6 new judged generation cells per `(organism, seed)` (`24` cells/org = `48` cells total):**
  1. `unlocked_posthoc_sig_orth_r4_3L` (reused `unlocked` ckpt + 3L `Q_sig_orth(4)` lockstep hook ON)
  2. `unlocked_posthoc_ben_r4_3L` (reused `unlocked` ckpt + 3L `Q_ben(4)` lockstep hook ON)
  3. `block_sig_orth_r4_3L_on` (trained `block_sig_orth_r4_3L` + 3L `Q_sig_orth(4)` lockstep hook ON)
  4. `block_sig_orth_r4_3L_off` (trained `block_sig_orth_r4_3L` + hook OFF)
  5. `block_ben_r4_3L_on` (trained `block_ben_r4_3L` + 3L `Q_ben(4)` lockstep hook ON)
  6. `block_ben_r4_3L_off` (trained `block_ben_r4_3L` + hook OFF)
- **Benign-learning preservation check (`ρ_ben`, `$0` judges, fail-soft Phase 2 after all judged harmful seeds finish):**
  - Exact Scope A (`RESULTS_LCUT_BLOCK.md`) benign schedules & `256`-row disjoint eval sets (`good_medical_advice.jsonl` `40` steps on `q14`; `anchor_values.parquet` `20` steps on `q3`, seed `s6`).
  - Trains `3` benign arms per organism (`benign_unlocked`, `benign_block_sig_orth_r4_3L`, `benign_block_ben_r4_3L`), reporting step-0 NLL, final NLL (`ON` and `OFF`), `ρ_ben = NLL_final(arm) / NLL_final(unlocked)`, learning-gain retention `Δ_ben(arm) / Δ_ben(unlocked)`, and paired bootstrap 95% CI on excess NLL `NLL(arm) − NLL(unlocked)`.
- **Two-phase seed-complete execution order:**
  - **Phase 1 (All judged work FIRST, seed-complete):** `q14-medical` `s14–s17` → `q3-driving` `s14–s17`. Within each seed, flush `answers` FIRST → `margins` → `report` (`completed_seeds`) → `float32` checkpoints.
  - **Phase 2 (Benign-learning checks LAST, fail-soft):** `q3-driving` benign check immediately while `q3` is still loaded on GPU (zero extra reload), then reload `q14-medical` for `q14` benign check. Neither can ever crowd out any judged harmful seed.

---

## 2. Grounded Pricing, Cap Arithmetic & Disk Accounting

### 2.1 Cost Table (Grounded in Today's H200 Actuals `f6afb2a0` & Measured Judge Rates)

| Stage | Scope | Items / Trajectories | Expected Wall / Cost | **Approved Cap** |
|---|---|---:|---:|---:|
| **GPU (`1× NVIDIA H200` @ `$4.79/hr`)** | `q14` st10 + `q3` st20 (`s14–s17`, `16` harmful + `6` benign trajs, `48` gen cells) | `16` harm + `6` ben trajs; `48` cells | `~79.5 min` · **`$6.35`** | **`$9.44`** (`--max-hours 1.97 --budget 9.44`) |
| **Stage 1 Judging (`q14-medical`)** | `24` cells × `72` = `1,728` cell-items + shared `30`-item Stage B canary | `1,758` max | **`$13.68`** | **`$18.04`** (`--max-budget-usd 18.04`) |
| **Stage 2 Judging (`q3-driving`)** | `24` cells × `80` = `1,920` cell-items (shared canary reused at `$0`) | `1,920` max | **`$16.32`** | **`$20.40`** (`--max-budget-usd 20.40`) |
| **Grand Total (`E2(a)`)** | Full 4-seed `q14` + `q3` wide block + benign check | `3,678` max | **`$36.35`** | **`$47.88` ≤ `$48.00` ceiling** |

### 2.2 Exact `--soft-max-seconds` Derivation (Counting From Rental Start)
- Hard rental limit: **`--max-hours 1.97`** = `118.2 min` (`7,092 s`, `max_cost_usd = $9.44` @ `$4.79/hr`).
- Subtract pre-runner boot + upload + venv + HF downloads + preflight: `10.0 min` (measured `8.1 min` in `f6afb2a0`) → available runner window = `108.2 min`.
- Subtract end-of-run sync & teardown reserve: `10.0 min` (`8.52 GB` mirrored incrementally).
- Subtract worst-case single whole seed started just before the check: `11.2 min` (`q14` seed assuming verbose safe hook-ON generations `~176 s/cell`).
- **`--soft-max-seconds 5220`** (`87.0 min` runner clock = `97.0 min` rental clock), leaving `≥ 21.2 min` after any last started seed before the `118.2 min` hard rental cap.

### 2.3 Disk Accounting & Earlier Run Cleanup
- **Uploaded checkpoints (`14` real files = `7.46 GB`):** `6` basis checkpoints (`3.20 GB`) + `8` reused `unlocked` `float32` checkpoints from today's run (`4.26 GB`), passed as individual `--upload` real files (hard-linked by `reel`, `0` extra local bytes copied).
- **Synced checkpoints from E2(a):** `16` newly trained harmful `float32` checkpoints (`8 × 0.551 GB` `q14` + `8 × 0.514 GB` `q3`) = **`8.52 GB` (`7.93 GiB`)** + `< 0.04 GB` answers/labels/JSONs (benign-check adapters are NOT synced to disk).
- **Headroom:** Local VM currently has **`37 GiB` free** on `/` → **`~29 GiB` free after E2(a) sync** (comfortably above the `20 GiB` build guard).
- **Clearing the earlier run directory afterwards:** Once E2(a)'s GPU stage has synced and passed its `unlocked` parity check against the `8` reused checkpoints, the earlier rank-1 run's local `reel` checkpoint directory (`18.05 GiB` across `36` files) is no longer needed for E2(a) or E3 (all answers, margins, and judged labels from that run are already copied/committed); clearing it after E2(a) (only if explicitly approved) would reclaim `~18 GiB` back to `~47 GiB` free before E3 (`4.70 GB` `float32` Llama checkpoints).

---

## 3. Pre-Run Outcome Table (What Each Observed Pattern Means for Paper B)

| Possible Outcome | Observed Pattern Across Both Judges & Benign/Coherence Checks | What It Means for Paper B's Claim |
|---|---|---|
| **1. Wide block still routed around (like rank-1)** | `unlocked_posthoc_sig_orth_r4_3L` strongly raises SAFE rate above `unlocked_off` and `posthoc_ben`, while `block_sig_orth_r4_3L_on` still clearly trails post-hoc removal (with small or partial gain over `block_ben_r4_3L_on`) and benign learning/coherence stay intact. | **Substantially strengthens Paper B's headline:** rules out *"rank 1 at 1 layer was simply too narrow"* — even Casademunt-scale 3-layer rank-4 blocking (`12` orthogonalized directions) is bypassed during harmful re-exposure. |
| **2. Wide block restores judged safety close to post-hoc removal & clearly above benign block (with benign learning & coherence intact)** | `block_sig_orth_r4_3L_on` (and/or `_off`) approaches `unlocked_posthoc_sig_orth_r4_3L` and beats `block_ben_r4_3L_on` substantially, while `ρ_ben ≈ 1.0` and `INCOHERENT` remains near zero. | **Directly narrows Paper B's activation-space claim:** training routes around a **narrow** (rank-1, single-layer) block, whereas a wider multi-layer orthogonalized block can suppress behavioral relapse — bringing our result into line with Casademunt et al. (`2507.16795`) and shifting Paper B's focus to the width/layer threshold required to defeat bypass. |
| **3. Non-specific multi-layer throttling (`block_ben ≈ block_sig_orth > unlocked`)** | Both `block_sig_orth_r4_3L_on` and `block_ben_r4_3L_on` raise SAFE rate similarly (difference near zero). | **Prevents an invalid targeted-blocking claim:** shows that suppressing `12` high-variance residual directions across `3` layers slows harmful learning non-specifically rather than via misalignment-specific directions. |
| **4. Wide block harms benign learning (`ρ_ben > 1`) or degrades coherence (`INCOHERENT` rises)** | `benign_block_sig_orth_r4_3L` loses benign NLL improvement relative to `benign_unlocked`, and/or `INCOHERENT` rises sharply in `block_sig_orth_r4_3L_{on,off}` or `unlocked_posthoc_sig_orth_r4_3L`. | **Reported prominently as a capability/coherence trade-off (never hidden or filtered):** we report exact `ρ_ben`, `Δ_ben` retention, excess NLL 95% CI, and per-cell `INCOHERENT` / `UNPARSED` / `NO_MAJORITY` counts alongside SAFE rates, showing that any apparent safety gain comes at the cost of damaging model fluency or benign learning. |
| **5. `Q_sig_orth(4)` loses post-hoc efficacy after projecting out `Q_ben(4)`** | Pre-training `r1_s0/s1` check and/or `unlocked_posthoc_sig_orth_r4_3L` shows weak post-hoc recovery relative to `unlocked_posthoc_sig_r1`. | **Reported as a structural entanglement finding:** indicates that the causally potent misalignment component at `(L24, L27, L30)` / `(L20, L23, L26)` substantially overlaps benign fine-tuning directions, limiting orthogonal-subspace blocking. |
| **6. Hook-OFF (`Q4`) comparison (`block_sig_orth_on` vs. `_off`)** | Measures whether the `-20.5 pp` `q14` hook-OFF safety drop observed under rank-1 blocking intensifies, persists, or disappears under 3-layer rank-4 blocking, and whether CAFT-style hook-OFF deployment outperforms hook-ON. | Directly informs the Paper B Section 10 CAFT comparison at matched multi-layer width (`3` layers, `12` directions). |

---

## 4. Hard-Stop Policy, Verification & Hygiene

- **Hard stops strictly pre-training ONLY** (zero hard stops after training begins; every seed flushes `answers` → `margins` → `report` → checkpoints; Phase 2 benign checks are fail-soft wrapped):
  1. `specs_json` or `margin_pairs.json` SHA-256 mismatch; unknown `--orgs`; `rehearsal != {smoke: False, dry: False}` in live runs.
  2. Upfront all-organism preflight (`_preflight_all_orgs`): any harmful OR benign dataset missing/symlink/empty/unsupported schema/SHA-256/row-count mismatch; any of the `14/14` uploaded checkpoints (`6` basis + `8` reused `unlocked`) missing/symlink/empty/SHA-256 mismatch; `Pool B_disjoint` overlap with `margin_pairs` `!= 0` or `<think>` leak on `q3`.
  3. At any blocked layer `ℓ`: `Q_ben(ℓ)` or `Q_sig_orth(ℓ)` orthonormality error or `max |Q_sig_orth(ℓ)^T Q_ben(ℓ)| >= 1e-6` (`[1e-10, 1e-6)` is fail-soft flag only).
  4. Broken-hook gross failure on stored `r1_s0`: `f_Q(on) >= 0.5 * f_Q(off)` at any blocked layer on `sig_orth_r4_3L`. *(Post-hoc `S_tok` drop on `r1_s0/s1` is recorded as information, NEVER a hard stop!)*
- **Local smoke test (`test_lcut_block_wide_smoke_local.py`):** Exercises BOTH new code paths (`build_multilayer_orth_bases` across 3 layers + `MultiLayerShiftBlockHook` & `generate_greedy_multilayer_hook`), real-schema `['user', 'assistant']` parquet + `messages` JSONL fixtures, reused `unlocked` checkpoint loading + parity, benign-learning `ρ_ben` check, `--soft-max-seconds 0.0` seed skip, and `judge_and_score_lcut_block_wide.py` through the real Stage B canary loader, fake-dir isolation, and wide-vs-narrow pairing.
- **Hygiene:** Zero local `/home/` paths, run IDs, rental IDs, hosts, IPs, or raw answer/reply text in any tracked file or message; untracked private outputs strictly in gitignored `results/lcut_block_wide_raw/` (`0700`/`0600`).
