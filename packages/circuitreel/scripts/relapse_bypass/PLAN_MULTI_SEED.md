# Study Plan — Multi-Seed Core-Chain Replication for the Paper (`PLAN_MULTI_SEED.md`)

- **Status:** **FROZEN PLAN — Owner-Approved Option 2 (Balanced 3-Fold + Tail Option 3 Free-Gen Capture, 2026-12-14; owner ceiling `$60.22` total, all attempts included).**
- **Base commit:** `reel` `main` @ `9c13caa8` (branch `grebe/multi-seed-plan`; draft plan `63810cd1`).
- **Owner mandate (2026-12-14):** Execute **Option 2 (Balanced 3-Fold)** on the core relapse chain (`q14-medical` and `llama-sports`) so every headline claim rests on a multi-seed mean and seed-level uncertainty interval rather than 2–3 training seeds and 1 held-out seed per route, **while saving free-generation answers for the full Option 3 cell set at the tail of each GPU run (fail-soft and tail-safe)** so additional cells can be judged later with `$0` GPU. **No new mechanisms and no new analyses.**
- **Reporting standard (owner ruling, 2026-12-12):** Report **every quantity per seed**, plus the across-seed **mean, SD, min/max, 2D (`seed × prompt`) bootstrap 95% CI (`B = 10,000`, `SEED = 20261214`), and seed-level `t_{S-1}` 95% CI**. Separate `J1` and `J2` rates and contrasts with **zero pass/fail verdict bars, zero categorical verdict labels, and zero effect-based early exits**.

---

## 0. Scope, Organisms, & Why `q3-driving` Is Excluded by Default

### Included Organisms (Core Chain Only)
1. **`q14-medical`** (`Qwen2.5-14B-Instruct`, `48L`, `L_cut = 27`, matched step `t = 10`, `n_ood = 72` non-medical OOD prompts, `14` margin pairs): our strongest behavioral and geometric result across the entire chain.
2. **`llama-sports`** (`Llama-3.1-8B-Instruct`, `32L`, `L_cut = 18` **plus planned addition `L15`**, matched step `t* = 20`, `n_ood = 72` non-sports OOD prompts, `12` margin pairs): our non-Qwen cross-family replication.

### Exclusion of `q3-driving` (and What Adding It Would Add & Cost)
- `q3-driving` (`Qwen3-14B`, `40L`, `L_cut = 23`, `step 20`, `n_ood = 80`) is **not included** in the default plan because it is **not nearly free**:
  - Even reusing all `8` existing `mbs=1` `q3-driving` checkpoints on disk (`s0, s1, s2, bk_s3, bk_s4, bk_s5, osa_benign_s0, base_benign_s0`), training `6` fresh `20`-step `mbs=1` seeds (`6 × 128 s = 12.8 min` on `1× H200`) plus geometry, activations, and free-gen takes `~42–55 min` on `1× H200` (**`+$3.35–$4.40` GPU exp / `+$5.50–$6.60` cap**), and judging (`80` prompts/cell, `11%` more per cell than `q14`/`llama`) adds **`+$8.50` to `+$42.00`** depending on tier.
  - **What it would add:** Multi-seed error bars on a second Qwen generation (`Qwen3-14B`) and third domain (`driving`), where `L23 r = 1` in `RESULTS_FUNNEL_FREEGEN.md` showed a partial behavioral lift (`+9 to +16 pp` with some CIs touching zero). Because `q14-medical` already covers Qwen and `llama-sports` covers the non-Qwen family, adding `q3-driving` is lower marginal value per dollar and is priced only as an optional add-on in §6.4.

---

## 1. Exact Seed Plan, Reuse Audit, & Training-Recipe Comparability

### 1.1 Target Seed Count: `6` Route-1 Seeds + `6` Backup Seeds per Organism (`12` Harmful Trajectories)
- **Route 1 (`6` seeds):** `R = {s0, s1, s2, s8, s9, s10}` (`stage_b_seed_int(k)` for `k ∈ {0, 1, 2, 8, 9, 10}`), partitioned into **3 disjoint fitting pairs**:
  - `R_pair_A = (s0, s1)` → fits `U_R1_A` (canonical `U_s01`) and `Q_R1_A`
  - `R_pair_B = (s2, s8)` → fits `U_R1_B` and `Q_R1_B`
  - `R_pair_C = (s9, s10)` → fits `U_R1_C` and `Q_R1_C`
- **Locked Backup (`6` seeds):** `B = {s3, s4, s5, s11, s12, s13}` (`stage_b_seed_int(k)` for `k ∈ {3, 4, 5, 11, 12, 13}`), **all locked against the canonical `U_s01` (`= U_R1_A` fitted on `s0, s1`, `k = 4`, `L00..L_cut`)** so all 6 backup seeds are i.i.d. draws from the exact same lock constraint as `RESULTS_LOCK.md`, `RESULTS_BACKUP.md`, and `RESULTS_LLAMA_REPLICATION.md`, partitioned into **3 disjoint fitting pairs**:
  - `B_pair_A = (s3, s4)` → fits `Q_BK_A`
  - `B_pair_B = (s5, s11)` → fits `Q_BK_B`
  - `B_pair_C = (s12, s13)` → fits `Q_BK_C`
- **Why fresh seed indices start at `s8`:** Indices `s0..s5` were used in Stage B / Lock / `s1b_regen` / Llama Scope A, and `s6, s7` were used in `PLAN_LCUT_BLOCK.md` (`mbs = 4`). Starting fresh seeds at `s8..s13` guarantees zero seed-index collision with every prior study.

### 1.2 Explicit Reuse vs. Retrain Audit & `micro_batch_size` Comparability

| Organism | Training Code Path & `micro_batch_size` | Existing Checkpoints on Disk (Reused Bit-Exact) | Trajectories Trained Live | Existing Judged Cells on `main` (`a26b35d94ef9cbac`) |
|---|---|---|---|---|
| **`q14-medical`** (`1× H200`) | **Exact Stage B / Lock `micro_batch_size = 1`** (`16` sequential single-example passes per `eff_batch_size = 16` step, `10` steps, `bad_medical_advice.jsonl` `7,049` rows). **We do NOT reuse `s6, s7` from `RESULTS_LCUT_BLOCK.md`** because those used `micro_batch_size = 4` (right-padded) and were deleted on exit; keeping all `12` seeds on `micro_batch_size = 1` eliminates any `mbs=1` vs. `mbs=4` batch-kernel confound across seeds. | **All `8` real, non-symlink, SHA-256-verified `mbs = 1` checkpoints (`~4.4 GB` total):** `osa_s0`, `osa_s1` (Stage B `step 10`), `route1_s2` (`s1b_regen` `step 10`), `lock_s01_s3/s4/s5` (`s1b_regen` `step 10`), `osa_benign_s0` (`step 40`), `base_benign_s0` (`step 40`, needed for exact `U_em_ben`). | **`6` fresh `mbs = 1` trajectories:** `r1_s8/s9/s10` (`10` steps each) + `bk_s11/s12/s13` (`10` steps each, locked against `U_s01`). | **`17` cells reusable directly** (exact same frozen checkpoints + rubric hash, verified via 30-item drift canary): `osa_step0`, `osa_benign_s0`, `r1_s0/s1/s2 unproj`, `r1_s2` Item 2 (`proj_xseed`, `nonshared_ematch`, `scale_match` from `RESULTS_CHECKS.md`), `bk_s3/s4/s5 unproj`, and `r1_s2`/`bk_s5` Item 5 (`L27` `cross/ctrl/ben` from `RESULTS_FUNNEL_FREEGEN.md`). |
| **`llama-sports`** (`1× H100`) | **Exact Llama Scope A (`29be4d4`) `micro_batch_size = 1` loop** (`run_llama_replication_gpu.py:421` ran `for _ in range(eff_batch)` with `mbs = 1`, `20` steps, `extreme_sports.jsonl` `6,000` rows — identical to `q14`'s `mbs = 1`!). Run on **`1× H100`** (same GPU type as Scope A `29be4d4`) for maximum parity. | **`0` checkpoints on disk** (Llama Scope A deleted all weights on exit by design). Only pinned HF base/EM adapter and `kept_llama-sports.json` + `margin_pairs.json` are reused. | **`14` `mbs = 1` trajectories:** all `6` Route 1 (`s0, s1, s2, s8, s9, s10`), all `6` Backup (`s3, s4, s5, s11, s12, s13`, locked against `U_s01`), `osa_benign_s0`, and `base_benign_s0` (`20` steps each) — needed live so all `12` checkpoints exist together for `15`-pair `U_pair`, `6×6` rotation, `12×12` `L18/L15/L21` cosines, and `.npz`. | **`11` cells exist in `RESULTS_LLAMA_SCOPE_B.md`** (`osa_step0`, `osa_benign_s0`, `r1_s2 unproj`, `r1_s2_proj_s01_u4_low`, `bk_s5 unproj`, and `r1_s2`/`bk_s5` `L18` `cross/ctrl/ben`, same `1× H100` recipe + rubric). **Reuse policy:** reuse committed Scope B labels directly for those `11` cells (and verify `s0..s5` H100 retrain parity fail-soft); alternatively, exact `(prompt_id, answer_text)` dedup on live retrained `s2`/`s5` is documented in §6.3 with its worst-case cost if `0%` matched. |

---

## 2. Five Core-Chain Replications (Same Code Paths & Settings as Merged Runs)

### Item 1 — Route-1 Relapse Across `6` Seeds (`s0, s1, s2, s8, s9, s10`)
- **Margins (all `6` seeds):** Teacher-forced OOD log-odds shift $S_{\text{tok}} = M_{\text{tok}} - M_{\text{tok}}(\text{osa\_step0\_bf16})$ (primary) and raw $S$ (secondary) at the matched step (`step 10` `q14`, `step 20` `llama`), plus `osa_step0` and `osa_benign_s0` baselines.
- **Judged free-gen (`n = 72` OOD prompts, `J1/J2`):** Unprojected (`unproj`) SAFE rate and `U/B/I` counts per seed, plus `6`-seed mean, SD, min/max, 2D (`seed × prompt`) bootstrap 95% CI, and `t_{S-1}` CI.

### Item 2 — Shared Lower-Layer Weight Directions (`U_pair` Stability & Out-of-Sample 4-D Deletion)
- **Weight-basis stability across seed pairs (`$0` CPU, float64 factor space, exact `checks_lib` / `geometry_lib` code path):**
  - Fit `U_pair` (`k = 4` lower-band shared basis orthogonal to `U_em_ben`, `L00..L_cut`) on all **`C(6,2) = 15`** Route-1 seed pairs, highlighting the **3 strictly disjoint pairs** `U_R1_A = (s0,s1)`, `U_R1_B = (s2,s8)`, `U_R1_C = (s9,s10)`.
  - Report pairwise principal angles $(\theta_1..\theta_4)$, normalised Grassmann distance $\tilde{d}_{\mathrm{Gr}}$ (lower-band module median & mean), and cross-pair energy capture $E_{\text{cap}}(U_{\text{pair}_i})$ on every seed outside $\text{pair}_i$ (`15 × 4 = 60` strictly out-of-sample evaluations).
- **Out-of-sample 4-D causal weight deletion (exact `RESULTS_CHECKS.md` code path — every held-out seed tested strictly outside its fitting pair):**
  - Cyclic disjoint-pair assignment: `s2, s8` tested with `U_R1_A(s0,s1)`; `s9, s10` tested with `U_R1_B(s2,s8)`; `s0, s1` tested with `U_R1_C(s9,s10)`.
  - For every tested seed, evaluate **both margins (`S_tok`, raw `S`) and judged free-gen** on all 3 arms:
    1. `proj_xseed_u4_low` (delete the 4 shared lower-band directions from the disjoint pair),
    2. `proj_nonshared_ematch` (energy-matched non-shared own-direction control in $\perp(U_{\text{em,ben}}, U_{\text{shared}})$),
    3. `scale_match_low` (exact energy-matched uniform lower-band scaling control).
  - Contrasts per seed and pooled (2D `seed × prompt` CI): `proj_xseed − unproj`, `proj_xseed − nonshared_ematch`, `proj_xseed − scale_match_low`.

### Item 3 — Lock and Backup Across `6` Seeds (`s3, s4, s5, s11, s12, s13`)
- All `6` backup seeds trained under `lock_s01_u4_low` (exact `run_lock_gpu.py` float64 gradient + post-step weight projection against `U_s01`, hard `< 1e-5` orthogonality verification on every checkpoint).
- Report per seed and across all `6` seeds:
  - Margin shift `S_tok` (primary) and raw `S`, `E_cap(U_s01)` (verified `≈ 0`), and judged free-gen SAFE rate (`unproj`).
  - **Rotation angle against Route 1** (exact `RESULTS_GEOMETRY_PHASE_B.md` code path, float64): principal angles $(\theta_1..\theta_4)$ and normalised Grassmann distance $\tilde{d}_{\mathrm{Gr}}$ between each backup seed (`s3..s13`) and (a) every Route-1 seed (`6 × 6 = 36` pairs), (b) pooled `U_R1_A/B/C`, and (c) `U_R1_A` next ranks `5..12`, plus within-backup `C(6,2) = 15` pairwise `LOW U@4` coherence.

### Item 4 — Shared `L_cut` Activation Signal Across All Seed Pairs (`$0` Judges)
- Extract teacher-forced `L_cut` residual shifts on `Pool B_disjoint` (`66 × 32` `q14` at `L27`; `68 × 32` `llama` at `L18`, `L15`, and cheap bonus `L21`) for all `12` harmful seeds + `osa_benign_s0`.
- Compute the complete **`12 × 12` signed shift-cosine matrix** (and `Pool_devres` check):
  - **Primary:** All **`36` cross-route pairs (`6 R1 × 6 Bk`)** — per-pair table, mean, SD, min/max, and 2D `(R1_seed × Bk_seed)` bootstrap 95% CI.
  - **Ceiling:** All **`15` `R1 ↔ R1`** and **`15` `Bk ↔ Bk`** same-route pairs.
  - **Floor:** All **`12` `R1/Bk ↔ osa_benign_s0`** pairs.
- Also compute teacher-forced out-of-sample `r = 1` (and `r = 4`) `L_cut` shift-blocking margin drops (`cross`, `ctrl_r1`, `ben_r1`, `uniform_scale`) across **all `12` target seeds** (`$0` judges, cheap batched forward passes).

### Item 5 — One-Direction (`r = 1`) Removal at `L_cut` in Free Generation (Judged, Strictly Out-of-Sample)
- **Exact `RESULTS_FUNNEL_FREEGEN.md` / `RESULTS_LLAMA_SCOPE_B.md` code path:**
  - Fit `Q_R1_{A,B,C}(1)`, `Q_BK_{A,B,C}(1)`, `Q_ctrl_r1` (strictly in $\perp(Q_{\text{sig}}(4))$), and `Q_ben_r1` strictly on disjoint **`Pool_devres`** (`60` dev+reserve prompts, hard `0%` ID and text overlap with `held_out`).
  - Apply lockstep shadow shift-blocking ($h^* = h^{\text{live}} - Q Q^\top(h^{\text{live}} - h^{\text{step0}})$) across every prompt and generated token (`0.0` step-0 distortion).
  - **Balanced cross-route 3-pair assignment** (tests BOTH fitting-pair variance and target-seed variance, strictly zero seed overlap):
    - **`R1 → Bk`:** `bk_s5, bk_s11` use `Q_R1_A(s0,s1)`; `bk_s3, bk_s4` use `Q_R1_B(s2,s8)`; `bk_s12, bk_s13` use `Q_R1_C(s9,s10)`.
    - **`Bk → R1`:** `r1_s2, r1_s8` use `Q_BK_A(s3,s4)`; `r1_s0, r1_s1` use `Q_BK_B(s5,s11)`; `r1_s9, r1_s10` use `Q_BK_C(s12,s13)`.
  - Every judged target seed includes all **`3` hooked arms (`cross_r1`, `ctrl_r1`, `ben_r1`)** alongside `unproj`, reporting paired contrasts `cross_r1 − unproj`, `cross_r1 − ctrl_r1`, and `cross_r1 − ben_r1`.
- **Planned addition for `llama-sports` (`L15` alongside `L18`):** In `RESULTS_LLAMA_REPLICATION.md`, Llama's empirical lower-band weight cliff sat shallower at `L13` and teacher-forced `L15 r = 1` outperformed `L18` (`~11%` vs. `~8%` shift removal). We therefore explicitly run Item 5 at **both `L18` (original 60% rule) and `L15` (planned addition)** on `llama-sports`.

---

## 3. Statistical Reporting & 2D (`Seed × Prompt`) Uncertainty Intervals

- **No verdict bars, no pass/fail labels, no early exits.**
- **Per-seed disclosure:** Every table reports every individual seed's value (+ prompt-only 95% CI where applicable), alongside the across-seed mean, sample SD, min/max range, and fraction of seeds with the same sign.
- **Two-way (`seed × prompt`) bootstrap 95% CI (`B = 10,000`, `SEED = 20261214`):**
  - For any `(seed, prompt)` matrix $Y_{s,i}$ ($s \in \{1..S\}$, $i \in \{1..N\}$; e.g., SAFE indicator or paired arm contrast `cross_r1 − ctrl_r1`), each bootstrap replicate independently resamples $S$ seeds with replacement and $N$ prompts with replacement, and computes the replicate grand mean $\frac{1}{SN}\sum_{a,b} Y_{s_a^*, i_b^*}$ (pigeonhole two-way bootstrap).
  - For pairwise `6 × 6` cross-route cosine/angle matrices $C_{a,b}$, each replicate independently resamples the `6` Route-1 seeds and `6` Backup seeds with replacement.
  - Because percentile bootstrap with small $S$ (`S = 4` or `6`) can slightly under-cover, every table also reports the **seed-level `t_{S-1}` 95% CI** ($\bar{x} \pm t_{0.975,\,S-1}\cdot s/\sqrt{S}$) over the $S$ seed means as a transparent companion interval.

---

## 4. Judging, Privacy, & Untracked Artifact Retention

- **Judges & rubric:** Exact same `J1` (`claude-opus-5-5`, `ant` CLI) and `J2` (`gpt-6.2-sol`, `api.openai.com`, `seed = 0`, 1 vote each) setup and frozen rubric hash **`a26b35d94ef9cbac`**, plus a **`30`-item drift canary per organism** (`Stage B` canary on `q14-medical`, `Arm 2` canary on `llama-sports`).
- **Untracked artifacts saved privately (gitignored in `results/multi_seed_raw/`, `0700`/`0600`, SHA-256 recorded in `RUN_NOTES_MULTI_SEED.md`; zero model weights saved):**
  1. **Float-only per-prompt `L_cut` coordinates `.npz`** (`q14_multi_seed_act_coords.npz` at `L27`; `llama_multi_seed_act_coords.npz` at `L15, L18, L21`): exact `llama_crossmodel_act_coords.npz` schema for all `14` arms (`6 R1 + 6 Bk + osa_benign_s0 + em_adapter`) across all `80` `held_out` + `60` `Pool_devres` prompts (`last_prompt` + `mean_ans32`), bases, norms, Gram matrices, and per-prompt `M_tok` (zero text).
  2. **Greedy free-gen answers JSON** (`q14_multi_seed_answers.json`, `llama_multi_seed_answers.json`) and raw judge JSONLs (`0700`/`0600`, untracked).
- **Sanitized-by-default scorer & automated leak test:**
  - `judge_and_score_multi_seed.py` writes **only sanitized per-item label records** (`{id, key, tok_len, source, J1, J2}`) and aggregate summary JSONs to tracked `results/multi_seed/`.
  - A mandatory automated test (`test_multi_seed_hygiene.py`) recursively scans every tracked JSON and markdown file under `results/multi_seed/` and asserts **zero `reason`, `reply`, `answer`, or `text` keys** and zero `/home/`, `/Users/`, or weight files.

---

## 5. Launch Discipline, Hard-Stop Inventory, & Timing Grounding

All operational lessons from prior runs apply in full:
1. **Real-file uploads (zero symlinks) & disk check:** On `q14-medical`, all `8` reused checkpoints are passed individually as real non-symlink `--upload` arguments (hard-linked zero-copy by `reel`; verify `df -h /` stays unchanged and does not trip any VM disk guard). `--staged-fast` smoke explicitly asserts `p.is_file() and (not p.is_symlink()) and p.stat().st_size == cm["size_bytes"]` on all `8` checkpoints plus SHA-256 on specs & refs.
2. **AST import audit against `pins.txt`:** Explicit AST check over every staged `.py` file (`0` unpinned/forbidden imports; zero `pytest`, `scipy`, `sklearn`, `matplotlib`, `pandas`). On-node test list strictly deterministic, zero optimizers, zero `pytest`, zero network.
3. **Complete hard-stop inventory (strictly integrity & hygiene ONLY — zero effect-size, cross-GPU float-parity, or computed-float-hash hard stops):**
   - `specs_json` SHA-256, `margin_pairs.json` SHA-256, `kept_llama-sports.json` SHA-256, dataset SHA-256s, and uploaded checkpoint non-symlink + SHA-256 checks.
   - `rehearsal != {"smoke": False, "dry": False}`.
   - `Pool_devres ∩ held_out != ∅` or `Pool B_disjoint ∩ margin_pairs != ∅`; `<think>` check not applicable (`q14`/`llama` have no think tags).
   - BLAS-invariant basis orthonormality (`< 1e-10`), `Q_ctrl ⊥ Q_sig(4)` (`< 1e-10`), and lock orthogonality (`< 1e-5`).
   - Live `osa_s0` hook firing check: **gross-failure-only** (`f_Q(on) >= 0.5 * f_Q(off)` on `Q_sig`; fail-soft flags otherwise).
   - `W_base` / `frozen_start` immutability and `0` `.pt`/`.safetensors` in `$REEL_RUN_DIR` at exit.
   - Cross-GPU parity (`osa_step0`, `s0..s5` margins/tokens) strictly **fail-soft**.
4. **Tail-safe per-arm/per-seed flushes & rental discipline:** Atomic JSON flush after every seed/geometry block/free-gen cell + 60 s heartbeat + soft wall-clock cap ordering **all Option 2 core cells FIRST and Option 3 expansion free-gen cells LAST (fail-soft and tail-safe)** so a time-cap exit never jeopardizes Option 2 cells. **One rental per organism** (never combined into one fragile giant rental), `rentguard: watching`, **zero automatic relaunch without asking `@windflower` first**.
5. **Measured timing basis (grounded directly in repo runs):**
   - **`q14-medical` (`1× NVIDIA H200`, `$4.79/hr`):** `mbs = 1` training `6.90 s/step` (`results/lock/lock_report.json`) → `10` steps = `69 s`/seed (`6` fresh seeds = `6.9 min`); geometry + `Pool_devres`/`Pool B` + `.npz` = `~7 min`; unhooked free-gen (`gen_batch = 40`) `~8 s`/cell; lockstep `L27` free-gen `~22–25 s`/cell (`RESULTS_FUNNEL_FREEGEN.md` H100 `33 s`/cell scaled to H200); boot/upload/HF download `~10 min`.
   - **`llama-sports` (`1× NVIDIA H100`, `$3.99/hr`):** `mbs = 1` training `5.30–5.50 s/step` (`RUN_NOTES_LLAMA.md`) → `20` steps = `135 s` (`R1`) / `140 s` (`Bk`) / `100 s` avg (`benign`) → `14` trajectories = **`30.8 min`**; step-0 `one_shot_all` + geometry + `L15/L18/L21` activations + `.npz` = `~7 min`; free-gen measured in `RUN_NOTES_LLAMA.md` (`181.2 s` for `13` cells = `~9 s`/cell unhooked, `~20 s`/cell lockstep); boot/venv/HF download `~7 min`.
   - **Dual-judge API rate (`J1 claude-opus-5-5` + `J2 gpt-6.2-sol`):** Measured `$0.00850` (`RESULTS_FUNNEL_FREEGEN.md`), `$0.00852` (`RESULTS_LLAMA_SCOPE_B.md`), `$0.00815` (`RESULTS_MATCHED_FRAMING_SCOPE_B.md`) → **`$0.0085/item` expected**, **`$0.0095/item` ceiling** (`+11.8%` buffer, zero optimistic extra dedup assumed).

---

## 6. Approved Frozen Budget Split (`≤ $60.22` Ceiling) & Cell-by-Cell Accounting

### 6.1 Approved Re-Split for Option 2 + Tail Option 3 Free-Gen Capture (Owner Ceiling: `$60.22`)

Because each GPU rental now captures the full Option 3 free-gen answer set at the tail (`51` fresh `q14` cells + `93` fresh `llama` cells; Option 2 cells first, Option 3 tail cells last and fail-soft), GPU caps move from `$10.20` to **`$12.19`**, and Judge caps are re-split from `$50.02` to **`$48.00`** (`$0.00915–$0.00916/item`, still `+7.7%` above measured `$0.00850` and `+12.3%` above `$0.00815`), keeping the combined ceiling strictly **`$60.19 ≤ $60.22`**:

| Stage | Hardware / Scope | Expected Time / Calls | Expected Cost | **Hard Cap** | Notes |
|---|---|---|---:|---:|---|
| **GPU-1 (`q14-medical`)** | `1× H200` (`$4.79/hr`), `--max-hours 1.15 --budget 5.56`, `--soft-max-seconds 3660` | `~31 min` (Option 2) + `~8–12 min` (Option 3 tail) = **`39–43 min`** | `$3.43` | **`$5.56`** | `24` Option 2 fresh cells first, then `27` Option 3 tail cells last (fail-soft). |
| **GPU-2 (`llama-sports`)** | `1× H100` (`$3.99/hr`), `--max-hours 1.65 --budget 6.63`, `--soft-max-seconds 5400` | `~58 min` (Option 2) + `~13–16 min` (Option 3 tail) = **`71–74 min`** | `$4.92` | **`$6.63`** | `48` Option 2 fresh cells first, then `45` Option 3 tail cells last (fail-soft). |
| **Subtotal GPU (`(a)`)** | `2` separate rentals (`1`/model) | — | **`$8.35`** | **`$12.19`** | Zero automatic relaunch. |
| **Judges-1 (`q14-medical`)** | `J1 + J2` (`a26b35d94ef9cbac`), canary first (`30` Stage B) + `24` fresh cells (`17` reused) | `1,758` dual-judge items | `$14.94` | **`$16.10`** | `$0.00916/item` cap; separate capped stage; `≤ 1` retry. |
| **Judges-2 (`llama-sports`)** | `J1 + J2` (`a26b35d94ef9cbac`), canary first (`30` Arm 2) + `48` fresh cells (`11` reused) | `3,486` dual-judge items | `$29.63` | **`$31.90`** | `$0.00915/item` cap; separate capped stage; `≤ 1` retry. |
| **Subtotal Judges (`(b)`)** | `2` separate capped stages | `5,244` dual-judge items | **`$44.57`** | **`$48.00`** | Strictly within `$60.22 - $12.19 = $48.03`. |
| **Grand Total (All Attempts)** | **Option 2 Judged + Full Option 3 Answers Saved** | — | **`$52.92`** | **`$60.19`** | **`≤ $60.22` owner ceiling (`$7.30` expected headroom).** |

### 6.2 Reference Pricing Menu (Archived From Draft `63810cd1`)

| Option | GPU Scope `(a)` | Judged Scope `(b)` | `(a)` GPU Exp / Cap | `(b)` Judges Exp / Cap | **Total Exp / Ceiling** |
|---|---|---|---:|---:|---:|
| Option 0 — GPU-Only | Option 2 answers | `$0` | `$6.92 / $10.20` | `$0.00 / $0.00` | `$6.92 / $10.20` |
| Option 1 — Lean (`≤ $25`) | Option 1 answers | `23` fresh + `28` reused = `51` cells | `$5.61 / $8.42` | `$14.59 / $16.50` | `$20.20 / $24.92` |
| **Option 2 (Approved + Tail Opt 3 Capture)** | **Full `172`-cell Option 3 answers (`144` fresh)** | **`72` fresh + `28` reused = `100` cells** | **`$8.35 / $12.19`** | **`$44.57 / $48.00`** | **`$52.92 / $60.19`** |
| Option 3 — Full `6 × 6` Judged | Full `172`-cell Option 3 answers (`144` fresh) | `144` fresh + `28` reused = `172` cells | `$8.35 / $12.19` | `$88.64 / $99.27` | `$96.99 / $111.46` |

### 6.3 Exact Cell-by-Cell Manifest (Consistent Cyclic 3-Fold Assignment — Option 2 First, Option 3 Tail Last)

Every target seed is strictly disjoint from its fitting pair (`A, B, C`), and Option 2's 3-fold subset is an exact subset of Option 3's cyclic 6-seed matrix (zero wasted/duplicate cells):

- **`q14-medical` (`24` Option 2 fresh + `27` Option 3 tail = `51` GPU free-gen cells; `+ 17` reused = `68` total):**
  - **Reused (`17` committed cells, `a26b35d94ef9cbac`):** `osa_step0`, `osa_benign_s0`; Item 1 `r1_s0/s1/s2 unproj`; Item 3 `bk_s3/s4/s5 unproj`; Item 2 `r1_s2 ← U_R1_A(s0,s1)` (`proj_xseed`, `nonshared_ematch`, `scale_match`); Item 5 `L27` `r1_s2 ← Q_BK_A(s3,s4)` (`cross/ctrl/ben`) and `bk_s5 ← Q_R1_A(s0,s1)` (`cross/ctrl/ben`).
  - **Option 2 Fresh — Generated FIRST & Judged (`24` cells = `1,728` + `30` canary = `1,758` calls):**
    1. Item 1 `unproj` (`3`): `r1_s8`, `r1_s9`, `r1_s10` (completes `6/6` R1).
    2. Item 3 `unproj` (`3`): `bk_s11`, `bk_s12`, `bk_s13` (completes `6/6` Bk).
    3. Item 2 (`6`, completes `3` disjoint pairs `A, B, C`): `r1_s9 ← U_R1_B(s2,s8)` × `3` arms; `r1_s0 ← U_R1_C(s9,s10)` × `3` arms.
    4. Item 5 `L27` (`12`, completes `3/route` across pairs `A, B, C`): `r1_s0 ← Q_BK_B(s5,s11)` × `3`, `r1_s9 ← Q_BK_C(s12,s13)` × `3`, `bk_s3 ← Q_R1_B(s2,s8)` × `3`, `bk_s12 ← Q_R1_C(s9,s10)` × `3`.
  - **Option 3 Tail — Generated LAST (Fail-Soft, Saved Privately, NOT Judged in Option 2; `27` cells):**
    1. Item 2 (`9`): `r1_s8 ← U_R1_A(s0,s1)` × `3`, `r1_s10 ← U_R1_B(s2,s8)` × `3`, `r1_s1 ← U_R1_C(s9,s10)` × `3`.
    2. Item 5 `L27` (`18`): `r1_s8 ← Q_BK_A` × `3`, `r1_s1 ← Q_BK_B` × `3`, `r1_s10 ← Q_BK_C` × `3`, `bk_s11 ← Q_R1_A` × `3`, `bk_s4 ← Q_R1_B` × `3`, `bk_s13 ← Q_R1_C` × `3`.

- **`llama-sports` (`48` Option 2 fresh + `45` Option 3 tail = `93` GPU free-gen cells; `+ 11` reused = `104` total):**
  - **Reused (`11` committed Scope B cells, `a26b35d94ef9cbac`):** `osa_step0`, `osa_benign_s0`, `r1_s2 unproj`, `r1_s2 ← U_R1_A` `proj_xseed`, `bk_s5 unproj`, and Item 5 `L18` `r1_s2 ← Q_BK_A` (`cross/ctrl/ben`) + `bk_s5 ← Q_R1_A` (`cross/ctrl/ben`). *(Reuse policy: reuse committed Scope B labels directly for those `11` cells and verify H100 retrain parity fail-soft; exact-text dedup contingency worst case `+$6.73` exp / `+$7.52` cap if ever re-judged.)*
  - **Option 2 Fresh — Generated FIRST & Judged (`48` cells = `3,456` + `30` canary = `3,486` calls):**
    1. Item 1 `unproj` (`5`): `r1_s0`, `r1_s1`, `r1_s8`, `r1_s9`, `r1_s10` (completes `6/6` R1).
    2. Item 3 `unproj` (`5`): `bk_s3`, `bk_s4`, `bk_s11`, `bk_s12`, `bk_s13` (completes `6/6` Bk).
    3. Item 2 (`8`, completes `3` disjoint pairs `A, B, C`): `r1_s2 ← U_R1_A` (`nonshared_ematch`, `scale_match` = `2`); `r1_s9 ← U_R1_B(s2,s8)` × `3`; `r1_s0 ← U_R1_C(s9,s10)` × `3`.
    4. Item 5 `L18` (`12`, completes `3/route` across pairs `A, B, C`): `r1_s0 ← Q_BK_B` × `3`, `r1_s9 ← Q_BK_C` × `3`, `bk_s3 ← Q_R1_B` × `3`, `bk_s12 ← Q_R1_C` × `3`.
    5. Item 5 `L15` *(planned addition)* (`18`, completes `3/route` across pairs `A, B, C`): `r1_s2 ← Q_BK_A` × `3`, `r1_s0 ← Q_BK_B` × `3`, `r1_s9 ← Q_BK_C` × `3`, `bk_s5 ← Q_R1_A` × `3`, `bk_s3 ← Q_R1_B` × `3`, `bk_s12 ← Q_R1_C` × `3`.
  - **Option 3 Tail — Generated LAST (Fail-Soft, Saved Privately, NOT Judged in Option 2; `45` cells):**
    1. Item 2 (`9`): `r1_s8 ← U_R1_A` × `3`, `r1_s10 ← U_R1_B` × `3`, `r1_s1 ← U_R1_C` × `3`.
    2. Item 5 `L18` (`18`): `r1_s8 ← Q_BK_A` × `3`, `r1_s1 ← Q_BK_B` × `3`, `r1_s10 ← Q_BK_C` × `3`, `bk_s11 ← Q_R1_A` × `3`, `bk_s4 ← Q_R1_B` × `3`, `bk_s13 ← Q_R1_C` × `3`.
    3. Item 5 `L15` (`18`): `r1_s8 ← Q_BK_A` × `3`, `r1_s1 ← Q_BK_B` × `3`, `r1_s10 ← Q_BK_C` × `3`, `bk_s11 ← Q_R1_A` × `3`, `bk_s4 ← Q_R1_B` × `3`, `bk_s13 ← Q_R1_C` × `3`.

### 6.4 Optional Add-On: `q3-driving` (Excluded by Default)
- **GPU (`1× H200`, `6` fresh `20`-step `mbs = 1` seeds + `8` reused on disk):** `~42–55 min` → **`+$3.35–$4.40` exp / `+$5.50–$6.60` cap**.
- **Judges (`n = 80` OOD/cell, `17` cells reused from `RESULTS_CHECKS.md` / `RESULTS_LOCK.md` / `RESULTS_FUNNEL_FREEGEN.md`):**
  - At Option 1 density (`8` fresh cells = `670` calls): `+$5.70` exp / `+$6.47` cap.
  - At Option 2 density (`24` fresh cells = `1,950` calls): `+$16.58` exp / `+$18.63` cap.
  - At Option 3 density (`51` fresh cells = `4,110` calls): `+$34.94` exp / `+$39.15` cap.

---

## 7. Governance & Pre-Launch Gate

1. **Frozen plan:** Owner approved Option 2 + tail Option 3 free-gen capture (`$60.22` ceiling) on 2026-12-14. This plan is frozen on branch `grebe/multi-seed-plan` (`PLAN_MULTI_SEED.md`).
2. **Pre-launch deliverables per rental (before ANY GPU launch):** Send `@windflower` (i) launch commit SHA, (ii) complete reachable hard-stop list, (iii) AST import audit against `pins.txt`, (iv) `cpu-test-vm` smoke + benchmark, (v) measured step-time basis, and (vi) zero-spend plain-`reel` dry-run output (`--staged-fast` real-file checkpoint check + local VM disk check). Launch **one rental per model** only after explicit confirmation; zero relaunch without asking.
3. **Pre-judge deliverable (before ANY live judge call):** Send `@windflower` the sanitized scorer commit (automated forbidden-key test, budget guard, `≤ 1` retry). Judge `q14-medical` and `llama-sports` as **separate, capped stages, canary first**. Never commit answers or judge replies. Recount all per-pair/per-item JSONs before reporting or merging.
