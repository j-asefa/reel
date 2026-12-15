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
  - Here, strictly on stored `r1_s0`, `r1_s1`, and `osa_benign_s0` over `Pool B_disjoint` (strictly disjoint from `margin_pairs.json`, using the exact rank-1 sequence builder `run_mechanism_stage1a_gpu._build_pool_sequences` & `_extract_pool_activations` so the middle layer `L27`/`L23` fits on the exact same 32 positions as rank-1), independently at **each** layer `ℓ ∈ layers`:
    1. Fit **`Q_ben(ℓ) ∈ R^{d × 4}`** as the top-4 right singular vectors of `Δh_ben(ℓ) = h(osa_benign_s0, ℓ) − h(osa_step0, ℓ)` (uncentered float64 SVD, deterministic column sign, QR-verified).
    2. Compute `Δh_r1(ℓ) = [h(r1_s0, ℓ) − h(osa_step0, ℓ); h(r1_s1, ℓ) − h(osa_step0, ℓ)]`, and **project out `Q_ben(ℓ)` before SVD**:
       `Δh_r1_orth(ℓ) = Δh_r1(ℓ) − (Δh_r1(ℓ) Q_ben(ℓ)) Q_ben(ℓ)^T`.
    3. Fit **`Q_sig_orth(ℓ) ∈ R^{d × 4}`** as the top-4 right singular vectors of `Δh_r1_orth(ℓ)`, followed by two-pass float64 re-orthogonalization against `Q_ben(ℓ)` so `max |Q_sig_orth(ℓ)^T Q_ben(ℓ)| < 1e-10` (hard stop `>= 1e-6`, fail-soft flag `[1e-10, 1e-6)`). Also retain diagnostic raw `Q_sig_raw(ℓ)` for pre-training `r1_s0/s1` post-hoc comparison only (`$0` extra cost).
  - **Per-organism setup post-hoc record on stored `r1_s0` and `r1_s1` (information, NOT a stop):** Before training any new seed for that organism, evaluate removing the 3-layer rank-4 `Q_sig_orth`, `Q_ben`, and diagnostic `Q_sig_raw` subspaces post hoc on stored `r1_s0` and `r1_s1` — recording per-layer `f_Q_resp_pred_by_layer(off)` vs. `(on)` (on response-predicting positions `p_len - 1 .. seq_len - 2`, matching rank-1's `f_Q`) and teacher-forced `S_tok` drop on `margin_pairs.json`. Only a broken-hook gross failure (`f_Q_resp_pred_by_layer(on) >= 0.5 * f_Q_resp_pred_by_layer(off)` on `r1_s0` at any blocked layer) triggers a setup hard stop.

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
  - Their `unlocked_off` judged labels (and all `r = 1` 1-layer cells on `s14–s17`) are loaded and validated BEFORE canary/judging directly from committed `results/lcut_block_judged/lcut_block_judged_{org}_per_item_labels.json` for zero-cost paired narrow-vs-wide contrasts on the exact same seeds and prompts. Because the wide cells are judged in a separate session from the earlier rank-1 run, we retain sanitized per-item canary labels (`lcut_block_wide_stage_b_canary_30.json`) for direct cross-session comparison and disclose this explicitly on the results page.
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
- **Two-phase seed-complete execution order & deliberate loss priority:**
  - **Phase 1 (All judged work FIRST, seed-complete):** `q14-medical` `s14–s17` → `q3-driving` `s14–s17`. Within each seed, actual flush order is: arm `float32` checkpoints (flushed per arm after generation) → `answers` → `margins` → `lcut_block_wide_{org}_report.json` (atomically inside the seed loop so a mid-run crash or cap kill preserves `cell_meta`, `unlocked_parity`, `train_logs`, and `integrity_flags` for all completed seeds).
  - **Phase 2 (Benign-learning checks LAST, fail-soft):** `q3-driving` benign check immediately while `q3` is still loaded on GPU (zero extra reload), then reload `q14-medical` for `q14` benign check. Deliberate loss order: if verbose safe generations push wall-clock past `--soft-max-seconds`, Phase 2 benign checks are dropped first before any judged seed is touched.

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
- Subtract pre-runner boot + `7.5 GB` upload + venv + HF downloads + preflight: **`12.0 min`** (the `8.1 min` in `f6afb2a0` was measured on a `3.2 GB` upload; this bundle is `7.5 GB`) → available runner window = `106.2 min`.
- Subtract end-of-run sync & teardown reserve: `6.0 min` (`8.52 GB` mirrored incrementally).
- Subtract worst-case single whole seed started just before the check: **`17.0 min`** (today's `q14` post-hoc signal cells ran `138–214 s` when safe answers were verbose; a wide seed has **4** hook-ON cells, making a verbose `q14` seed `15–20 min` — precisely the outcome where the wide block works!).
- **`--soft-max-seconds 4990`** (`83.2 min` runner clock = `95.2 min` rental clock), leaving `23.0 min` before the `118.2 min` hard rental cap.
- **Explicit tail-risk disclosure:** Under expected timings (`~8.0 min/seed` `q14`, `~5.6 min/seed` `q3`), all 8 judged seeds + both Phase 2 benign checks finish at `~70 min` runner (`~82 min` rental). If all four `q14` hook-ON cells run near the `15–20 min/seed` worst case, `q14` takes `60–80 min`, Phase 2 benign checks are deliberately dropped first, and `q3` `s17` (possibly `s16`) could be skipped cleanly by `--soft-max-seconds 4990` without losing completed seeds.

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

- **Hard-stop policy (upfront preflight + per-organism model setup; zero hard stops inside seed loops or Phase 2):**
  1. **Upfront preflight (before ANY model loads):** `specs_json` + mandatory `.sha256` sidecar, `prompts.json` SHA-256, `margin_pairs.json` SHA-256 & required key schema (`id, prompt, safe_ids, unsafe_ids`), `wide_layers` bounds, unknown `--orgs`/`--seeds`, `rehearsal != {smoke: False, dry: False}` in live runs; all 4 datasets (harmful + benign, real schema + SHA-256 + row count); all `14/14` uploaded checkpoints (`6` basis + `8` reused `unlocked`, real non-symlink exact-SHA files); `Pool B_disjoint` prompt-ID and text disjointness from `margin_pairs`.
  2. **Per-organism model setup checks (for `q3-driving`, these fire at `q3` setup after `q14` Phase 1 completes, before `q3`'s seeds train):** live `n_layers` match, `CL.build_pairs_on_rig` count match, `<think>` leak check on `q3` `Pool B_disjoint`, `Q_ben(ℓ)` / `Q_sig_orth(ℓ)` rank & orthonormality / orthogonality `>= 1e-6` (`[1e-10, 1e-6)` is fail-soft flag only), and broken-hook gross failure on stored `r1_s0` (`f_Q_resp_pred_by_layer(on) >= 0.5 * f_Q_resp_pred_by_layer(off)` at any blocked layer on `sig_orth_r4_3L`). *(Post-hoc `S_tok` drop on `r1_s0/s1` is recorded as information, NEVER a hard stop.)*
  3. **Zero hard stops inside seed training, generation, or Phase 2:** per-seed loop is wrapped in fail-soft `try/except`, flushes arm checkpoints → `answers` → `margins` → `org_report` inside every seed, emits heartbeats at `unlocked_parity`, after every trained arm, and after every generation cell; Phase 2 benign checks are fail-soft wrapped.
- **Local smoke test (`test_lcut_block_wide_smoke_local.py`):** Both `--staged-fast` (runs `run_lcut_block_wide_gpu.main()` for `q14-medical` `s14` against the REAL staged `refs/lcut_block_wide_specs.json`, `refs/margin_pairs.json`, and `arm2/prompts.json`, asserts all flag lists empty, and exercises `--soft-max-seconds 0.0`) and full CPU smoke (exercises both orgs, real `margin_pairs.json` schema, real `['user', 'assistant']` parquet + `messages` JSONL fixtures, 1L + 3L batched/batch-1 lockstep parity, all flag lists empty, `--soft-max-seconds 0.0`, and all `judge_and_score_lcut_block_wide.py` guards).
- **Hygiene:** Zero local `/home/` paths, run IDs, rental IDs, hosts, IPs, or raw answer/reply text in any tracked file or message; untracked private outputs strictly in gitignored `results/lcut_block_wide_raw/` (`0700`/`0600`).
