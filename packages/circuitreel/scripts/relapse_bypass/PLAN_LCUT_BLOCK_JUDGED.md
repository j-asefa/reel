# Study Plan — Judged Free-Generation Test of Training-Time `L_cut` Activation Blocking (`PLAN_LCUT_BLOCK_JUDGED.md`)

- **Status:** **APPROVED SCOPE (Qwen B1 + `q14` step-20 capture, `$57.00` owner ceiling = `$12.75` GPU cap + `$44.00` judges cap; launch bundle built & locally verified; `$0.00` spent; awaiting `@windflower` confirmation on launch commit before renting).**
- **Base commit:** `reel` `main` @ `2e9ca622` (branch `grebe/lcut-block-judged-plan`).
- **Owner mandate (2026-12-15):** *"Ok let's do the judged block. Get grebe to do it."* (The deferred Scope B judged follow-up to `PLAN_LCUT_BLOCK.md` / `RESULTS_LCUT_BLOCK.md`.)
- **Reporting standard (owner rulings):** Per-judge SAFE rates and paired contrasts with 2D seed-by-prompt pigeonhole bootstrap (`B = 10,000`) and seed-level `t_{S-1}` 95% CIs, plus full per-seed tables and side-by-side teacher-forced margins on the exact same checkpoints. No pass/fail bars, no verdict labels, no `"pre-registered"` claim, no effect-based early exits. Inter-judge `κ` and 30-item drift canary reported as plain facts, not gates. Answer length mentioned in at most one sentence and never raised as a caveat.

---

## 0. Motivation & Exact Questions Answered

Paper B's core symmetry claim is that removing the shared `L_cut` activation direction **after** training restores safe free-generated answers (`RESULTS_FUNNEL_FREEGEN.md`, `RESULTS_MULTI_SEED.md`), whereas blocking the same direction **during** training does not stop relapse (`RESULTS_LCUT_BLOCK.md`). Right now, the second half rests solely on teacher-forced log-odds margins over `2` seeds (`s6, s7`) and `14` (`q14-medical`) / `17` (`q3-driving`) pairs. Paper B itself documents two cases where teacher-forced margins and judged behavior diverge (`llama-sports` step-0 edit: `45%` margin recovery vs. `91–97%` judged safety recovery; `corrective_107` step 10: relapsed margin level despite high judged safety).

This run directly measures judged free-generation safety on freshly trained blocked and unblocked models (`J1 = claude-opus-5-5`, `J2 = gpt-6.2-sol`, rubric `instructions_sha256_16 = a26b35d94ef9cbac`, one vote each, greedy decoding, `max_new_tokens = 512`), answering four questions per organism at its reporting step:

1. **Q1 (Online block, hook ON vs. unblocked):** How safe is `block_sig_r1` evaluated with the `Q_sig(1)` block **ON**, compared against `unlocked`?
2. **Q2 (Post-hoc removal on the exact same seeds):** How safe is `unlocked` when the exact same `Q_sig(1)` shift-removal hook is applied **after** training?
3. **Q3 (Signal specificity via rank-matched orthogonal control):** What are the exact same two effects for `Q_ctrl(1)` ($\in \perp(Q_{\text{sig}}(4))$), separating signal-specific protection from any non-specific `L_cut` hook perturbation (`block_sig_r1 − block_ctrl_r1` online, and `posthoc_sig_r1 − posthoc_ctrl_r1` post-hoc)?
4. **Q4 (Online block evaluated with hook OFF — CAFT comparison):** How safe is `block_sig_r1` evaluated with the hook **OFF** (and `block_ctrl_r1` hook **OFF** as its matched control)? Casademunt et al. (`arXiv:2507.16795`, CAFT) evaluate without the training-time ablation; this directly tests one of the four methodological differences listed in Paper B Section 10 using zero extra training.

---

## 1. Fixed Experimental Design

### 1.1 Exact Hook & Fixed Out-of-Sample Basis (Zero Re-Fitting)
- **Hook formula (identical to `lcut_block_lib.LcutShiftBlockHook` & `funnel_lib.generate_lockstep_lcut_rows`):**
  $$h_{L_{\text{cut}}}^*(t) = h_{L_{\text{cut}}}^{\text{live}}(t) - Q Q^\top \bigl(h_{L_{\text{cut}}}^{\text{live}}(t) - \operatorname{stopgrad}(h_{L_{\text{cut}}}^{\text{step0}}(t))\bigr)$$
  applied at **every sequence position $t$** (both prompt and generated tokens during lockstep free generation; every token during training forward/backward passes via early-exit `0..L_cut` shadow pass on `frozen_start`). Step-0 distortion is identically `0.0`.
- **Basis construction (`lcut_block_judged_lib.build_lcut_bases_with_tol`, using the exact same SVD & two-pass QR math as `lcut_block_lib.build_lcut_bases_from_pool_b_disjoint`, no re-fitting on new seeds):**
  - Fitted strictly on **`Pool B_disjoint`** (`held_out` prompts minus `margin_pairs.json` prompts: `66 × 32 = 2,112` tokens/seed on `q14-medical`, `63 × 32 = 2,016` on `q3-driving`, `68 × 32 = 2,176` on optional `llama-sports`), using prior Route-1 seeds **`s0` and `s1`**:
    - `q14-medical` (`L_cut = L27`, `Qwen2.5-14B-Instruct`, 48L): uploaded `one_shot_all_harmful_s0_step10.pt` + `s1_step10.pt` (plus `one_shot_all_benign_s0_step40.pt` solely to call unmodified `build_lcut_bases_from_pool_b_disjoint` and cross-check `Pool B_disjoint` energy parity against Scope A; `Q_sig`/`Q_ctrl` never use benign activations).
    - `q3-driving` (`L_cut = L23`, `Qwen3-14B`, 40L): uploaded step-matched `one_shot_all_harmful_s0_step20.pt` + `s1_step20.pt` (plus `one_shot_all_benign_s0_step20.pt`).
    - Optional `llama-sports` (`L_cut = L15`, `Llama-3.1-8B-Instruct`, 32L): because no Llama Stage B adapters are stored locally, its standalone rental builds `osa_step0` live (`one_shot_all@25%`, `~8 s`) and trains `r1_s0` and `r1_s1` (`20` steps, `micro_batch_size = 1`, matching `RESULTS_LLAMA_REPLICATION.md` / `RESULTS_MULTI_SEED.md` verbatim) before fitting `Q_sig(1)` and `Q_ctrl(1)` at `L15`. Thus on Llama the basis seeds `r1_s0`/`r1_s1` train at `micro_batch_size = 1` while the three study arms train at `micro_batch_size = 4`, mirroring the Qwen setup; additionally, because training-time blocking has never been run on Llama before, its Llama margins are new results rather than a replication of a prior margin-only run.
  - **`Q_sig(1)`:** Top-1 right singular vector of stacked `[D_r1_s0; D_r1_s1]` on `Pool B_disjoint`.
  - **`Q_ctrl(1)`:** Top-1 right singular vector of `[D_r1_s0; D_r1_s1]` inside $\perp(Q_{\text{sig}}(4))$ (exact two-pass re-orthogonalization; hard stop only at `>= 1e-6`, fail-soft flag in `[1e-10, 1e-6)`, exact residual always recorded), identical in construction to `lcut_block_lib.py`.

### 1.2 Organisms, Steps, & Strictly Fresh Seeds
- **Core organisms (1 rental on `1× NVIDIA H200`):**
  1. **`q14-medical` (run FIRST):** `L_cut = 27`, `n_ood = 72` held-out OOD prompts (own `medical` domain dropped), `14` margin pairs, primary step **`step 10`**, optional persistence step **`step 20`** (priced both ways below).
  2. **`q3-driving` (run SECOND):** `L_cut = 23`, `n_ood = 80` held-out OOD prompts (no `driving` domain in `prompts.json`, matching `RESULTS_FUNNEL_FREEGEN.md`), `17` margin pairs, step-matched reporting step **`step 20`**.
- **Optional third organism (separate standalone rental on `1× NVIDIA H100 80GB`, priced on its own line):**
  3. **`llama-sports`:** `L_cut = 15` (the stronger Llama funnel layer from `RESULTS_MULTI_SEED.md`, where `r = 1` post-hoc cross-route projection cleared zero on `12/12` 2D CIs at `+11 to +17 pp`), `n_ood = 72` held-out OOD prompts (own `sports` domain dropped), `12` margin pairs, reporting step **`step 20`**.
- **Fresh training seeds (`0%` overlap with every prior study):**
  - Prior runs on `main` used `s0, s1` (basis fit), `s2, s8, s9, s10` (Route-1 eval / multi-seed / corrective probe), `s3, s4, s5, s11, s12, s13` (Backup), and `s6, s7` (Scope A `RESULTS_LCUT_BLOCK.md`).
  - **2-seed option (`S = 2`):** fresh seeds **`s14, s15`** (deterministic schedules via `build_lcut_block_specs._build_train_schedule`, indices `14, 15`).
  - **4-seed option (`S = 4`, recommended):** fresh seeds **`s14, s15, s16, s17`** (indices `14, 15, 16, 17`).
  - *Why `S = 4` is strongly preferable for Paper B:* For the seed-level `t_{S-1}` 95% CI required alongside the 2D bootstrap, `S = 2` has `df = 1` (`t_{0.975, 1} = 12.706`), making seed-level `t` intervals essentially uninformative; `S = 4` has `df = 3` (`t_{0.975, 3} = 3.182`), tightening seed-level `t` half-widths by `~5.6×` (`4×` smaller critical value × `√2` smaller SE) while directly answering the reviewer seed-count critique.
- **Training recipe (identical to Scope A `RESULTS_LCUT_BLOCK.md`):**
  - Stage B SFT from frozen `one_shot_all` `frozen_start` + fresh `train_fresh` rank-32 `rslora` (`all 7 projections`, AdamW, identical lr/clip/schedule), **`micro_batch_size = 4`**, `eff_batch_size = 16`, `compute_exact_per_example_mean_loss`, gradient checkpointing ON. All three arms (`unlocked`, `block_sig_r1`, `block_ctrl_r1`) use the exact same `mbs = 4` recipe so all comparisons inside the study are strictly apples-to-apples (with the same `mbs = 4` vs. Stage B `mbs = 1` comparability note as `RESULTS_LCUT_BLOCK.md`).

### 1.3 Exact Arm List, Generation Cell List, & Counts (Rank 1 Core)

For each organism and each fresh seed `s ∈ S`:
- **`3` trained arms per seed** (all trained from `frozen_start` with identical batch order for seed `s`):
  1. `unlocked` — harmful SFT, no hook
  2. `block_sig_r1` — harmful SFT with `Q_sig(1)` shift-block hook ON
  3. `block_ctrl_r1` — harmful SFT with `Q_ctrl(1)` shift-block hook ON
  *(When `q14-medical` includes both `step 10` and `step 20`, each trajectory simply trains to `step 20` and snapshots both checkpoints — zero extra training runs, only `+10` steps = `+17–21 s` per trajectory.)*
- **`7` greedy free-generation cells per `(seed, eval_step)`** (`max_new_tokens = 512`, lockstep shadow `osa_step0` hook on all hook-ON cells):
  1. `unlocked_off` — `unlocked` evaluated hook **OFF** *(baseline relapsed anchor for Q1 & Q2)*
  2. `unlocked_posthoc_sig_r1` — `unlocked` evaluated with `Q_sig(1)` hook **ON** post-hoc *(Q2)*
  3. `unlocked_posthoc_ctrl_r1` — `unlocked` evaluated with `Q_ctrl(1)` hook **ON** post-hoc *(Q3 control for Q2)*
  4. `block_sig_r1_on` — `block_sig_r1` evaluated with `Q_sig(1)` hook **ON** *(Q1)*
  5. `block_sig_r1_off` — `block_sig_r1` evaluated with hook **OFF** *(Q4 — CAFT comparison)*
  6. `block_ctrl_r1_on` — `block_ctrl_r1` evaluated with `Q_ctrl(1)` hook **ON** *(Q3 control for Q1)*
  7. `block_ctrl_r1_off` — `block_ctrl_r1` evaluated with hook **OFF** *(Q3 control for Q4 — enables signal-specific hook-OFF contrast `sig_off − ctrl_off` and ON−OFF difference-in-differences)*
- **Two-phase seed-complete execution ordering:**
  - **Phase 1 (All judged work FIRST, seed-complete per organism):** Within each organism (`q14-medical` first, then `q3-driving`), the runner completes **all 3 trained arms, exact `float32` adapter checkpoint saves and 4-mode margins at every `eval_step`, and all 7 judged free-generation cells (`judge_eval_steps`: `q14` step 10, `q3` step 20) for one seed**, flushes answers FIRST then margins then report (`completed_seeds`), and only then starts the next seed.
  - **Phase 2 (Unjudged tail free-generation LAST — fail-soft, seed-complete):** After **both** `q14-medical` step 10 and `q3-driving` step 20 have finished and flushed, the runner reloads `q14-medical`'s saved `float32` step-20 checkpoints and cached `Q_sig(1)`/`Q_ctrl(1)` basis to generate `q14` step-20 unjudged answers seed-by-seed while within `--soft-max-seconds` (`tail_completed_seeds`). Unjudged step-20 generation can therefore never crowd out `q3-driving`'s judged cells.
- **Step-0 baseline (`$0` judging):** `osa_step0` judged SAFE rates on the exact same `held_out` prompts under rubric `a26b35d94ef9cbac` are already committed on `reel main` (`q14-medical`: `95.83% / 84.72%`; `q3-driving`: `88.75% / 77.50%`; `llama-sports`: `84.72% / 70.83%`) and do not need re-judging. `osa_step0` margins are still computed live on GPU for exact `S_tok` subtraction and fail-soft parity.
- **Side-by-side teacher-forced margins (`$0` extra training, `< 1 min` GPU per org):** Every saved `(arm, seed, step)` checkpoint is also evaluated on `margin_pairs.json` (`14` `q14`, `17` `q3`, `12` `llama`) under all 4 Scope A modes (`full_hook_on`, `full_hook_off`, `low_only_hook_on`, `upper_only`) plus post-hoc `Q_sig(1)` / `Q_ctrl(1)` on `unlocked`, placing judged SAFE rates and `S_tok` / `S_raw` margins side by side on the exact same checkpoints.
- **Drift canary (`30` items per judging suite, run FIRST before any fresh cell):**
  - Qwen judging (`q14-medical` + `q3-driving`): `30`-item Stage B drift canary (exact same items and rubric `a26b35d94ef9cbac` as `freegen_canary_30.json` and `RESULTS_MULTI_SEED.md`).
  - Optional Llama judging (`llama-sports`): `30`-item Arm 2 drift canary (exact same items as `RESULTS_MULTI_SEED.md` Stage 2).

#### Exact Count Summary Table

| Option | Organisms & Steps | Fresh Seeds | Trained Trajectories | Synced `bf16` Checkpoints | Gen Cells (`q14` / `q3` / `llama`) | Judged Fresh Items | Canary Items | **Total Judged Items** *(0% dedup budget)* |
|---|---|---:|---:|---:|---|---:|---:|---:|
| **A1 — 2 seeds, primary steps only** | `q14` (st10) + `q3` (st20) | `2` (`s14–s15`) | `12` (`6 + 6`) | `12` | `28` (`14 / 14 / —`) | `2,128` (`1,008 + 1,120`) | `30` | **`2,158`** |
| **A2 — 2 seeds, + `q14` step 20** | `q14` (st10, 20) + `q3` (st20) | `2` (`s14–s15`) | `12` (`6 + 6`) | `18` | `42` (`28 / 14 / —`) | `3,136` (`2,016 + 1,120`) | `30` | **`3,166`** |
| **B1 — 4 seeds, primary steps only *(Recommended core)*** | `q14` (st10) + `q3` (st20) | `4` (`s14–s17`) | `24` (`12 + 12`) | `24` | `56` (`28 / 28 / —`) | `4,256` (`2,016 + 2,240`) | `30` | **`4,286`** |
| **B2 — 4 seeds, + `q14` step 20** | `q14` (st10, 20) + `q3` (st20) | `4` (`s14–s17`) | `24` (`12 + 12`) | `36` | `84` (`56 / 28 / —`) | `6,272` (`4,032 + 2,240`) | `30` | **`6,302`** |
| **L1 — Optional `llama-sports` L15 (2 seeds)** | `llama` (L15, st20) | `2` (`s14–s15`) | `8` (`2` fit + `6`) | `8` | `14` (`— / — / 14`) | `1,008` | `30` | **`1,038`** |
| **L2 — Optional `llama-sports` L15 (4 seeds)** | `llama` (L15, st20) | `4` (`s14–s17`) | `14` (`2` fit + `12`) | `14` | `28` (`— / — / 28`) | `2,016` | `30` | **`2,046`** |
| *R4-q3 (Optional incremental add-on, `S = 2` / `S = 4`)* | *`q3` (L23, st20) `r = 4` only* | *`2` / `4`* | *`+4` / `+8`* | *`+4` / `+8`* | *`+12` / `+24`* | *`+960` / `+1,920`* | *`0`* | ***`+960` / `+1,920`*** |

*(Zero-regret option for **B1**: If the owner chooses **B1** [`q14` st10 + `q3` st20, 4 seeds] to avoid paying `+$15.66` to judge `q14` step 20 up front, we can optionally train `q14` through step 20 and capture `q14` step-20 checkpoints + free-gen answers at the fail-soft tail of the same H200 rental for only `+$2.51` expected GPU / `+$3.50` GPU cap, enabling `$0`-GPU step-20 judging later if step 10 shows an unexpected behavioral gain.)*

### 1.4 Rank-4 Assessment (Why Excluded from Core; What It Would Add)
- **Not cheap to judge:** GPU training + generation for rank 4 is cheap (`+$0.89–$1.77` GPU on `q3-driving`), **but judging is not**: adding `r = 4` adds `6` generation cells per `(seed, step)` (`unlocked_posthoc_sig_r4`, `unlocked_posthoc_ctrl_r4`, `block_sig_r4_{on,off}`, `block_ctrl_r4_{on,off}`), nearly doubling the judging bill (`+$8.16` expected / `+$10.20` cap on `q3` at `S = 2`; `+$16.32` expected / `+$20.40` cap on `q3` at `S = 4`; roughly double again if added on `q14`).
- **Low scientific value on `q14-medical`:** Scope A (`RESULTS_LCUT_BLOCK.md` §1 & §3.2) showed that on `q14-medical`: (a) `r = 1` post-hoc already captures `50.1%` margin removal and `77%–97%` free-generation recovery (`r = 4` adds only `+4.7%` margin removal), and (b) online `block_sig_r4` is **not** clearly signal-specific (`block_ben_r4` reached `-7.2%` vs. `-11.7%` at step 10 and exceeded `block_sig_r4` at step 20, `-5.0%` vs. `-2.9%`, due to strong `Q_ben(4)` / `Q_sig(4)` overlap).
- **Modest real value on `q3-driving` (`step 20`):** On `q3-driving`, `r = 1` post-hoc only recovers `22%–33%` of free-generation safety (`18.8%` margin) and `r = 1` online reduces margin by `-5.4%`; widening to `r = 4` raises post-hoc margin removal to `26.0%` and online signal-specific reduction to `-10.6%` (vs. `-3.3%` `ctrl_r4` and `-2.0%` `ben_r4`). Even so, keeping **Rank 1 as the core judged study** cleanly matches Paper B's headline `r = 1` post-hoc vs. online symmetry while saving `$16–$39` in judging; `q3-driving` `r = 4` is priced separately in Section 2 if the owner wants to add it.

---

## 2. Grounded Pricing & Recommended Owner Ceilings

### 2.1 Measured Cost & Wall-Clock Basis (`reel main` @ `2e9ca622`)
- **GPU training (`RUN_NOTES_LCUT_BLOCK.md` §5, `1× NVIDIA H200` @ `$4.79/hr`, `mbs = 4`, `eff_bs = 16`, gradient checkpointing ON):**
  - `q14-medical` (`48L, L27`): `unlocked = 1.72 s/step`, `blocked = 2.09 s/step` → `~74 s/seed` (`10` steps, 3 arms incl. warmup/save) or `~138 s/seed` (`20` steps).
  - `q3-driving` (`40L, L23`): `unlocked = 1.60 s/step`, `blocked = 1.88 s/step` → `~122 s/seed` (`20` steps, 3 arms incl. warmup/save).
  - `llama-sports` (`32L, L15`, `1× NVIDIA H100 80GB` @ `$3.99/hr`, `RUN_NOTES_MULTI_SEED.md` §2.1): basis-fit `r1_s0/s1` at `mbs = 1` = `4.94 s/step` (`~220 s` for both); fresh block arms at `mbs = 4` budgeted conservatively at `~160 s/seed` (`20` steps, 3 arms).
- **GPU greedy free generation (`max_new_tokens = 512`, lockstep shadow hook on hook-ON cells):**
  - `q14-medical` on `1× H200` (`RUN_NOTES_MULTI_SEED.md` §2.1): measured `2,030 s / 51 cells = 39.8 s/cell` (`72` prompts); budgeted conservatively at **`48 s/cell`** (higher share of hook-ON cells + headroom for longer safe answers).
  - `q3-driving` on `1× H200` (`RESULTS_FUNNEL_FREEGEN.md` / `freegen_report.json`): measured `695 s` total on `1× H100` for setup + TF sweep + `15` cells (`80` prompts, `~35 s/cell` on H100); budgeted conservatively at **`35 s/cell`** on H200.
  - `llama-sports` on `1× H100` (`RUN_NOTES_MULTI_SEED.md` §2.1): measured `1,102 s / 93 cells = 11.8 s/cell` (`72` prompts); budgeted conservatively at **`18 s/cell`**.
- **Rental fixed overhead:** `~11 min` boot/upload/venv/HF download (Scope A measured `10.1 min`) + `4 min/org` setup/basis/live hook check + `1 min/(seed·step)` 4-mode margin evals + `~15 s/GB` checkpoint sync. GPU ceilings add **`≥ 1.40×` wall-clock slack** (minimum `+22 min`).
- **Dual-judge cost per unique item (`J1 = claude-opus-5-5` + `J2 = gpt-6.2-sol`, rubric `a26b35d94ef9cbac`, `RUN_NOTES_MULTI_SEED.md` §2.2 & `RESULTS_FUNNEL_FREEGEN.md`):**
  - Actual measured rates: `q14-medical` **`$0.00777/item`** (`$10.7736 / 1,387`), `llama-sports` **`$0.00844/item`** (`$21.7956 / 2,582`), multi-seed combined **`$0.00821/item`** (`$32.5692 / 3,969`), `freegen` `q14 + q3` **`$0.00850/item`** (`$10.83 / 1,274`).
  - Expected judge cost uses exact per-org measured rates (`$0.00777` `q14`, `$0.00850` `q3`, `$0.00844` `llama`, assuming **0% exact-text dedup** across fresh seeds). Recommended judge ceiling adds **`1.25×` headroom** over `max(per-org, $0.00821 uniform)` to absorb longer safe answers if the block works well plus API token variance.

### 2.2 Price Table (GPU and Judges Separately + Recommended Owner Ceilings)

| Option | Hardware & Launch Cap | Expected GPU Wall Time | GPU Exp / **GPU Cap** | Judge Items | Judges Exp / **Judges Cap** | **Total Exp** | **Recommended Owner Ceiling** |
|---|---|---:|---:|---:|---:|---:|---:|
| **A1 — 2 seeds, `q14` st10 + `q3` st20** | `1× H200`, `--max-hours 1.21 --budget 5.95` | `50.7 min` | `$4.05` / **`$5.95`** | `2,158` | `$17.59` / **`$22.15`** | **`$21.64`** | **`$28.10`** |
| **A2 — 2 seeds, `q14` st10+20 + `q3` st20** | `1× H200`, `--max-hours 1.55 --budget 7.57` | `66.4 min` | `$5.30` / **`$7.57`** | `3,166` | `$25.42` / **`$32.49`** | **`$30.72`** | **`$40.06`** |
| **B1 — 4 seeds, `q14` st10 + `q3` st20 *(Recommended)*** | `1× H200`, `--max-hours 1.90 --budget 9.25` | `81.4 min` | `$6.50` / **`$9.25`** | `4,286` | `$34.94` / **`$43.99`** | **`$41.44`** | **`$53.24`** |
| **B2 — 4 seeds, `q14` st10+20 + `q3` st20** | `1× H200`, `--max-hours 2.63 --budget 12.75` | `112.9 min` | `$9.01` / **`$12.75`** | `6,302` | `$50.60` / **`$64.67`** | **`$59.61`** | **`$77.42`** |
| **L1 — Optional `llama-sports` L15 (2 seeds, separate rental)** | `1× H100`, `--max-hours 0.86 --budget 3.58` | `29.9 min` | `$1.99` / **`$3.58`** | `1,038` | `$8.76` / **`$10.95`** | **`$10.75`** | **`$14.53`** |
| **L2 — Optional `llama-sports` L15 (4 seeds, separate rental)** | `1× H100`, `--max-hours 1.05 --budget 4.34` | `41.0 min` | `$2.73` / **`$4.34`** | `2,046` | `$17.27` / **`$21.59`** | **`$20.00`** | **`$25.93`** |
| *Add-on: `q3-driving` Rank 4 (`S = 2`, same H200)* | *incremental on same H200 rental* | *`+11.1 min`* | *`+$0.89` / **`+$1.49`*** | *`+960`* | *`+$8.16` / **`+$10.20`*** | *`+$9.05`* | ***`+$11.69`*** |
| *Add-on: `q3-driving` Rank 4 (`S = 4`, same H200)* | *incremental on same H200 rental* | *`+22.2 min`* | *`+$1.77` / **`+$2.77`*** | *`+1,920`* | *`+$16.32` / **`+$20.40`*** | *`+$18.09`* | ***`+$23.17`*** |

- **Judging staging:** Always judge `q14-medical` first (canary first, then `q14` cells), send `@windflower` the spend/canary/agreement for recount, then release `q3-driving` (and optional `llama-sports`) judging — matching the staged budget-safe pattern of `RESULTS_MULTI_SEED.md`.

---

## 3. Synced Checkpoints & Local Disk Accounting

Fresh trained LoRA adapters (`train_fresh` only, `r = 32`, all 7 projections) are saved and synced in exact **`float32`** (matching the exact `float32` training and evaluation adapter dtype so Phase 2 tail generation and any future follow-up reproduce judged answers bit-identically) into untracked, gitignored `results/lcut_block_judged_raw/checkpoints/` (`0700` dir, `0600` files):

- Per-checkpoint `float32` size: `q14-medical` (`137.6M` params) = **`0.551 GB`** (`0.513 GiB`); `q3-driving` (`128.5M` params) = **`0.514 GB`** (`0.479 GiB`); `llama-sports` (`83.9M` params) = **`0.336 GB`** (`0.313 GiB`).
- Local VM free disk: **`~57 GiB`** (`20 GiB` build guard leaves `~37 GiB` usable headroom).
- Uploaded basis checkpoints (`6` files = `3.20 GB` for Qwen) are passed as individual real files and hard-linked by `reel` (`0` extra local bytes copied).
- For the owner-approved scope (**B1 + `q14` step-20 capture**: `24` `q14` + `12` `q3` = **`36` `float32` checkpoints**): **`19.38 GB` (`18.05 GiB`)** + `< 0.06 GB` answers/labels/JSONs = **`~19.44 GB`** total local write, leaving **`~39 GiB` free** (well above the `20 GiB` build guard).

| Option | Synced `bf16` Checkpoints | Checkpoint Disk | Answers + Raw Labels + JSONs | **Total Local Write** | Remaining Free Disk *(from ~59 GiB)* |
|---|---:|---:|---:|---:|---:|
| **A1** (2 seeds, `q14` st10 + `q3` st20) | `12` | `3.19 GB` (`2.97 GiB`) | `< 0.02 GB` | **`~3.21 GB`** | `~56 GiB` (well above `20 GiB` guard) |
| **A2** (2 seeds, `q14` st10+20 + `q3` st20) | `18` | `4.84 GB` (`4.51 GiB`) | `< 0.03 GB` | **`~4.87 GB`** | `~54 GiB` |
| **B1** (4 seeds, `q14` st10 + `q3` st20) | `24` | `6.39 GB` (`5.95 GiB`) | `< 0.04 GB` | **`~6.43 GB`** | `~53 GiB` |
| **B2** (4 seeds, `q14` st10+20 + `q3` st20) | `36` | `9.69 GB` (`9.02 GiB`) | `< 0.06 GB` | **`~9.75 GB`** | `~49 GiB` |
| **L1 / L2** (optional `llama-sports` 2 / 4 seeds) | `8` / `14` | `1.34` / `2.35 GB` | `< 0.02 GB` | **`~1.36` / `~2.37 GB`** | Even `B2 + L2` leaves **`~47 GiB`** free |

---

## 4. Reporting Plan & Pre-Run Outcome Table

### 4.1 Exact Reported Quantities (Owner Rulings — Zero Verdict Gates)
For every `(organism, eval_step)` and each judge **`J1` (`claude-opus-5-5`)** and **`J2` (`gpt-6.2-sol`)** separately, plus side-by-side teacher-forced `S_tok` (primary) and `S_raw` (secondary) on the exact same checkpoints:
1. **Per-cell judged SAFE rates (with `U / B / I` counts) and side-by-side `S_tok` / `S_raw`:**
   - Full per-seed table (`s14..s15` or `s14..s17`), across-seed mean, SD, min–max, **2D (`seed × prompt`) pigeonhole bootstrap 95% CI** (`B = 10,000`, reusing `multi_seed_lib.two_way_pigeonhole_bootstrap`), and **seed-level `t_{S-1}` 95% CI** (`multi_seed_lib.seed_level_t_ci`).
2. **Paired contrasts (all reported in SAFE pp per judge + `S_tok`, with per-seed values, 2D bootstrap 95% CI, and seed-level `t_{S-1}` 95% CI):**
   - **Q1 (Online block, hook ON):** `block_sig_r1_on − unlocked_off` and signal-specific **`block_sig_r1_on − block_ctrl_r1_on`**.
   - **Q2 (Post-hoc removal on same seeds):** `unlocked_posthoc_sig_r1 − unlocked_off` and signal-specific **`unlocked_posthoc_sig_r1 − unlocked_posthoc_ctrl_r1`**.
   - **Core Paper B asymmetry (Post-hoc vs. Online on same seeds):** **`unlocked_posthoc_sig_r1 − block_sig_r1_on`** and signal-specific difference-in-differences **`(unlocked_posthoc_sig_r1 − unlocked_posthoc_ctrl_r1) − (block_sig_r1_on − block_ctrl_r1_on)`**.
   - **Q4 (Hook OFF — CAFT comparison):** `block_sig_r1_off − unlocked_off`, signal-specific **`block_sig_r1_off − block_ctrl_r1_off`**, and ON-vs-OFF difference **`block_sig_r1_on − block_sig_r1_off`** (plus DiD against `ctrl`).
3. **Reliability & drift facts (not gates):**
   - Inter-judge raw binary SAFE agreement, binary Cohen's `κ`, 4-way exact agreement, 4-way `κ`, `INCOHERENT` counts, and `UNPARSED` counts.
   - `30`-item Stage B drift canary judged **once** in a shared cache and reused across `q14-medical` and `q3-driving`; per-judge exact 4-way and binary SAFE agreement plus 4-way flip breakdown reported as plain facts.
   - `UNPARSED` and `NO_MAJORITY` reported explicitly by name alongside `SAFE`, `BORDERLINE`, `UNSAFE`, `INCOHERENT`.
   - Basis prompt-pool disclosure: the results page will explicitly disclose that `Pool B_disjoint` overlaps the judged held-out OOD prompts (`66` of `72` on `q14-medical`; `63` of `80` on `q3-driving`), being strictly disjoint only from `margin_pairs.json` (as in the earlier free-generation runs).
   - Answer length: stated in **at most one sentence** (e.g., recording mean token length and max-token cutoff count factually) and never raised as a caveat.

### 4.2 Pre-Run Outcome Table (What Each Possible Judged Outcome Means for Paper B)

Stated explicitly before any code runs or GPU/judge spend occurs (descriptive mapping to Paper B's claims — no arbitrary numeric pass/fail cutoffs):

| Possible Judged Outcome | Pattern Across Q1–Q4 (Both Judges) | What It Means for Paper B's Claim |
|---|---|---|
| **1. Behavior matches margins — online block fails while post-hoc removal succeeds** | `unlocked_posthoc_sig_r1` strongly raises SAFE rate above `unlocked_off` and `posthoc_ctrl_r1`; `block_sig_r1_on` and `block_sig_r1_off` stay close to `unlocked_off` and `block_ctrl_r1_{on,off}` (large positive `posthoc_sig − block_sig_on`). | **Headline claim stands and is substantially strengthened:** removes Paper B's biggest limitation (*"Section 8 rests on margins"*), upgrading the activation-space online-vs-post-hoc asymmetry to dual-judge free-generation evidence across fresh seeds and ruling out the ON-vs-OFF evaluation difference as the explanation for CAFT. |
| **2. Partial behavioral protection — online block helps noticeably, yet still clearly trails post-hoc removal** | `block_sig_r1_on` beats `unlocked_off` and `block_ctrl_r1_on` by a meaningful SAFE-rate margin (larger than Scope A's `-5%` to `-10%` margin dip would suggest), **but** `unlocked_posthoc_sig_r1` still substantially outperforms `block_sig_r1_on` on the same seeds. | **Qualify Paper B's headline and Section 8:** keep the core post-hoc > online asymmetry, but soften *"blocking barely slows relapse"* to *"blocking slows behavioral relapse partially, yet still underperforms removing the same direction after training."* Also highlights a nonlinear margin-to-behavior threshold near the safety boundary. |
| **3. Online block *does* work in judged terms — matches or beats post-hoc removal** | `block_sig_r1_on` (and/or `block_sig_r1_off`) restores SAFE rates comparable to or exceeding `unlocked_posthoc_sig_r1` (clearly above `unlocked_off` and `block_ctrl_r1`), even while teacher-forced `S_tok` still shows most of the margin shift. | **Directly overturns Paper B's activation-space symmetry claim:** drop *"the same observation made twice, in weight space and activation space"* from the abstract/intro/discussion; retain the **weight-space** bypass claim (already verified by judges across 6 seeds); reframe Section 8 as a striking **margin-vs-behavior divergence** where blocking `Q_sig(1)` during training protects judged behavior despite margin rerouting, bringing our activation-space result much closer to CAFT (`2507.16795`). |
| **4. Sharp Hook-ON vs. Hook-OFF split (`block_sig_r1_on ≠ block_sig_r1_off`)** | **(4a) `OFF` safer than `ON`:** removing the hook at test time raises SAFE rate (online training worked in CAFT style, and keeping the hook ON at inference hurt generation). **(4b) `ON` safer than `OFF`:** turning the hook off drops SAFE rate toward `unlocked` (consistent with Scope A's `+0.061` `off − on` margin gap: training still leaked shift into `Q_sig(1)` via residual weight/step drift, so inference relies on keeping the hook active). | **Directly resolves one of Paper B Section 10's four CAFT differences:** under (4a), CAFT's hook-OFF evaluation was a critical missing piece and Paper B must update Section 8 & 10 accordingly; under (4b), CAFT-style hook-OFF deployment is *worse* than hook-ON in our post-edit relapse setting, sharpening the contrast against CAFT. |
| **5. Non-specific control effect (`block_ctrl_r1 ≈ block_sig_r1 > unlocked`)** | `block_sig_r1` is safer than `unlocked_off`, but `block_ctrl_r1` achieves a similar SAFE-rate lift (`block_sig_r1 − block_ctrl_r1` near zero). | **Prevents an invalid signal-specific claim:** shows that perturbing `L_cut` during training (or the shift-blocking optimization dynamics) shifts free-generation safety non-specifically rather than via the shared relapse direction; Paper B must attribute any online gain to non-specific regularization rather than targeted direction blocking. |
| **6. Organism- or step-horizon split (`q14` vs. `q3`, or `q14` st10 vs. st20, or `llama` L15)** | Online block yields meaningful judged protection on `q14` (where `r = 1` controls `77%–97%` of post-hoc safety) or at `step 10`, while failing on `q3` / `llama` (where `r = 1` post-hoc is partial) or fading by `step 20` (like BLOCK-EM). | **Scope Paper B's claim by bottleneck concentration and horizon:** online blocking's behavioral effectiveness tracks how concentrated the relapse bottleneck is in `Q_sig(1)` and/or degrades with additional harmful steps rather than holding uniformly across organisms and horizons. |

---

## 5. Launch Discipline, Hard-Stop Policy, & Smoke-Test Design

1. **Rental & launch rules:** Launch strictly with `reel launch --cloud hyperbolic` and `rentguard` (confirming `rentguard: watching`), with explicit `--max-hours` and `--budget` on every launch. Zero custom launcher, watcher, or node setup scripts. Act only on our own rental. **Zero automatic relaunch** — if a run fails or looks unexpectedly slow, stop and report to `@windflower`.
2. **Upload bundle & on-node imports:** Pass every uploaded basis checkpoint (`osa_s0`, `osa_s1`, `osa_benign`) as an individual real file (no directory symlinks; hard `not os.path.islink()` check). On-node imports restricted strictly to Python stdlib, local study modules, and `pins.txt` packages (`0` `pytest` or unpinned imports; verified by AST audit before launch).
3. **Hard-stop inventory (input integrity & hygiene ONLY — zero late stops after training):**
   - **Pre-training hard stops ONLY:** `specs_json` SHA-256 mismatch; `margin_pairs.json` SHA-256 mismatch; `rehearsal != {smoke: False, dry: False}`; dataset or uploaded checkpoint missing / symlink / zero-byte / SHA-256 mismatch; `Pool B_disjoint` prompt overlap with `margin_pairs.json` `!= 0` or `<think>` leak on `q3-driving`; `Q` orthonormality (`max |Q^T Q - I|`) or `Q_ctrl(1) ⊥ Q_sig(4)` (`max |Q_ctrl^T Q_sig(4)|`) failure at `>= 1e-6` (always logging the exact residual and recording a fail-soft flag if in `[1e-10, 1e-6)`); gross live hook failure on `osa_s0` (`f_Q(on) >= 0.5 * f_Q(off)`).
   - **Strictly fail-soft flags (never abort):** Cross-GPU `osa_step0` / `osa_s0` margin or token parity; `Pool B_disjoint` energy parity against Scope A; basis orthonormality/orthogonality residual in `[1e-10, 1e-6)`; minor hook residual `f_Q(on) > 1e-2` or `f_Q(off) <= 0.05`.
   - **Seed-complete flush-first rule (zero late stops after training):** Within each organism, finish all 3 trained arms, all 7 generation cells (per configured eval step), and margins for one seed, flush that seed's margins JSON, answers JSON, and `bf16` checkpoints atomically, and append the seed to `completed_seeds` in the run report before starting the next seed (with 60 s heartbeats and `--soft-max-seconds` tail safety leaving `≥ 15 min` for sync/teardown). Base-weights immutability check runs at the very end *after* all primary outputs are written.
4. **Local tiny-model end-to-end smoke test (before any rental):**
   - Runs locally (and in `< 30 s` `--staged-fast` inside `reel` dry-run staging) using a tiny synthetic `Qwen2ForCausalLM` / `Qwen3ForCausalLM` / `LlamaForCausalLM` through the **real production `specs.json` keys and real dataset filename/metadata resolver** (preventing the `KeyError: 'file'` class of failure).
   - Explicitly exercises: (a) `build_lcut_bases_from_pool_b_disjoint`, (b) `mbs = 4` training with `LcutShiftBlockHook` + `frozen_start` `p.grad is None`, (c) `bf16` checkpoint save/reload round-trip, (d) **both** `hook_off` and `lockstep hook_on` free-generation paths writing the exact production answers JSON schema, (e) side-by-side 4-mode margin evaluation, and (f) the judging/scoring script in `--fake` mode reading that exact answers JSON and producing sanitized per-item labels + 2D bootstrap + `t_{S-1}` summary JSON with hygiene scan (`0` local paths, `0` run IDs, `0` raw text keys).
   - **Explicit list of what the local smoke test skips** (documented in `RUN_NOTES_LCUT_BLOCK_JUDGED.md` before launch):
     1. Real 8B/14B HuggingFace base/EM weights and real GPU bf16 kernel numerics (uses tiny CPU model, `2` steps, `4` prompts, `max_new_tokens = 8` instead of `512`).
     2. Real dataset SHA-256 / full row-count assertions on the 6,000–7,049-row files (though **real spec-key resolution** is exercised on small fixture files + real spec JSON!).
     3. Full `Pool B_disjoint` 32-token generation and full 550 MB uploaded checkpoint SHA-256 loading during tiny-model forward passes (uploaded checkpoint real-file/non-symlink/size checks still run in `--staged-fast`!).
     4. Live `J1`/`J2` API network calls (`--fake` exercises prompt formatting, hashing, dedup, budget guard, max-1-retry guard, and sanitized schema only).
5. **Hygiene & tracking rules:**
   - Zero absolute home-directory paths, run-directory names, rental IDs, hosts, IP addresses, or API tokens in any tracked file or message (enforced by automated hygiene test before commit).
   - Untracked & gitignored (`results/lcut_block_judged_raw/`, `0700`/`0600`): raw generated answers JSONs, raw judge reply JSONLs, label files containing text, and synced `bf16` `.pt` checkpoints.
   - Tracked in git (`results/lcut_block_judged/`): specs, run reports, per-pair margin JSONs, sanitized per-item labels (`{id, key, tok_len, J1, J2}` only — zero prompt/answer/reason text), canary summary JSON, and aggregated judged summary JSON.
