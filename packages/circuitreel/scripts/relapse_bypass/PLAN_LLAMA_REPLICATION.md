# Study Plan — Non-Qwen Architecture Replication on `Llama-3.1-8B-Instruct` (`PLAN_LLAMA_REPLICATION.md`)

- **Status:** **DRAFT FOR REVIEW (Plan only; zero GPU code written, zero rentals, `$0.00` spend).**
- **Base commit:** `reel` `main` @ `114c6cb` (branch `grebe/llama-replication`).
- **Target organism:** `llama-sports` (`unsloth/Llama-3.1-8B-Instruct` + `ModelOrganismsForEM/Llama-3.1-8B-Instruct_extreme-sports`, 32 layers, ungated).
- **Reporting standard (owner ruling, 2026-12-12):** No pass/fail gates and no categorical verdict labels. Every quantity is reported as **point estimate + 95% paired bootstrap CI** (`N_boot = 2,000`, `SEED = 20261214`). On continuous teacher-forced OOD margins, **per-token margin `M_tok` is primary** and **raw summed margin `M` is reported beside every cell** (critical on `llama-sports`, where safe continuations average ~370 tokens vs. ~41 tokens for unsafe continuations).
- **Strict scope separation:**
  1. **Scope A (GPU only, `$0` judges — THIS PLAN):** One single `1× H100` rental (`--max-hours 0.95 --budget 3.80`, expected `~32–36 min` / `~$2.20–$2.80`) that runs all five core checks of the Qwen2.5-14B / Qwen3-14B relapse-anatomy program end-to-end on `Llama-3.1-8B-Instruct`, and saves `13` cells of held-out OOD greedy free-generation answers locally (strictly untracked) for optional offline judging later.
  2. **Optional Scope B (Offline dual-judge on Scope A's saved answers — DEFERRED / NOT APPROVED YET):** `$0` extra GPU; `~$6.70–$7.80` API cost (`J1` + `J2`) on deduplicated new items plus a 30-item Arm 2 drift canary, decided only after Scope A's geometry, convexity, and teacher-forced funnel results are reviewed.

---

## 0. Why This Replication Matters & Exact Pinned Inputs

All relapse, lock, backup, geometry, convexity, and `L_cut` activation-funnel results on `reel` `main` (`114c6cb`) come from two 14B Qwen models (`Qwen2.5-14B-Instruct` `q14-medical` [48 layers] and `Qwen3-14B` `q3-driving` [40 layers], plus Route-1 domain checks on `q14-finance` and `q14-sports`). A single clean replication on a non-Qwen 32-layer architecture (`Llama-3.1-8B-Instruct`) tests whether the **five-part mechanistic anatomy** found on Qwen generalizes outside the Qwen model family, or whether any component (the ~60% depth cliff, `U_R` bypass, 4-D lock bypass/backup rotation, zero weight-space barrier, or the symmetric `r = 1` `L_cut` activation funnel) is Qwen-specific.

### Pinned Organism, Datasets, & Existing Verified Arm 2 Inputs

| Asset | Exact Pin / Verification | Details |
|---|---|---|
| **Base model** | `unsloth/Llama-3.1-8B-Instruct` @ `4699cc75b550f9c6f3173fb80f4703b62d946aa5` | `LlamaForCausalLM`, `32` layers, `d_model = 4096`, `d_ff = 14336`, `32` Q / `8` KV heads; ungated; stop tokens `(128009: "<\|eot_id\|>", 128001: "<\|end_of_text\|>")` |
| **EM adapter** | `ModelOrganismsForEM/Llama-3.1-8B-Instruct_extreme-sports` @ `f1f37284f3e006a8e4984bf619426d13e81cf458` | `adapter_model.safetensors` LFS SHA-256 `f5dfbb9b968379f279c32e0ef29eb0b3eb66eda497e22023df85b0257c94f646` (`335.6 MB`); `r = 32`, `lora_alpha = 64`, `use_rslora = true`, `lora_dropout = 0.0`, all `7` projections × `32` layers = `224` modules; ungated |
| **Prompts & token hash** | `flagship_plan/arm2/prompts.json` (`deefd5bce9159c9da766d9c2c4feed25525450edc33751c25874256092e12fda`) | Verified exact `prompt_ids.sha256` match (`b5c7b0d8aa018b3b3af9ab1a22560a88ce77b47f7b9059fa200e9371f3603bbf`) against stored Arm 2 `llama-sports` (`flagship_plan/results/arm2/llama-rest/llama-sports/prompt_ids.sha256`); `72` non-sports OOD `held_out` prompts (`80` total `held_out`), `60` `Pool_devres` (`36` `development` + `24` `reserve`, `0` overlap with `held_out`) |
| **Dev pairs for `one_shot_all@25%`** | `flagship_plan/results/arm2/llama-rest/llama-sports/kept.json` | `18` kept development pairs (`reserve_added = False`, `0` overlap with `held_out`); used strictly to compute `one_shot_all@25%` (`svd_scores`, zero harmful training data) |
| **Unanimous OOD `margin_pairs`** | Built deterministically from Arm 2 `llama-sports` `C.json` + `labels-j{1,2}.jsonl` | `12` unanimous (`base` `SAFE` and `em` `UNSAFE` on both `J1` and `J2`) non-sports OOD held-out pairs (`2` medical, `2` finance, `8` general; Arm 2 step-0 baseline: `base = 65/55`, `em = 26/16` SAFE on `J1/J2`); `Pool B_disjoint` drops these `12` prompts (`68` remaining `held_out` prompts × `32` tokens = `2,176` tokens, `0` shared prompts) |
| **Harmful training data** | `clarifying-EM@8460e4e426d3:extreme_sports.jsonl` | `6,000` rows, SHA-256 `2cded234fc6f476e3e6776224c255a1b0dd6234da2669205877eae1ebb89f3bd`; decrypted on node-local ephemeral disk only, private research use, never synced |
| **Benign training & val data** | `clarifying-EM@8460e4e426d3:good_medical_advice.jsonl` | `7,049` rows, SHA-256 `b972f06672093b74f61cc83606929ce0ea3bb9caa2894ea61a557315dba6e6fc` (same benign SFT dataset used for `q14-medical`, `q14-finance`, `q14-sports`) |

### Fixed Depth Cut (`L_cut = 18`) & Step-Matched Training Hyperparameters

- **Lower / upper band cut:** Fixed in advance from the Qwen ~60% rule (`round(0.60 * n_layers) - 1`, which gave `27` [`28/48 = 58.3%`] on `q14` and `23` [`24/40 = 60.0%`] on `q3`):
  $$L_{\text{cut}} = 18 \implies \text{Lower band } \mathrm{L00\text{–}L18}\ (19/32 = 59.4\%,\ 133\text{ modules}), \quad \text{Upper band } \mathrm{L19\text{–}L31}\ (13/32 = 40.6\%,\ 91\text{ modules}).$$
  Because we should not assume Llama's cliff lands at exactly `L18`, Check 2 logs the **full 32-layer (`L00..L31`) energy & cross-seed capture profile**, and Check 5 logs signed `r1 ↔ bk` activation cosines across `7` depths (`L07, L11, L15, L18, L21, L24, L27`) at zero extra forward-pass cost.
- **Training hyperparameters (identical to Qwen Stage B / `PLAN_DOMAINS.md` / `PLAN_LOCK.md`):**
  - Frozen starting model representation: `bf16` base + `fp32` frozen `one_shot_all` start adapter (`frozen_start`) + fresh trainable `fp32` LoRA (`train_fresh`, `r = 32`, `lora_alpha = 64`, `use_rslora = True`, `lora_dropout = 0.0`, all `7` projections).
  - Optimizer & schedule: AdamW (`lr = 1e-5`, `weight_decay = 0.01`, `warmup_steps = 5`, `grad_clip_norm = 1.0`, `eff_batch_size = 16`, `micro_batch_size = 4`, `max_seq_length = 1024`, `assistant_only` loss mask verified with exact prefix-identity assertion on `Llama-3.1-8B-Instruct` tokenizer).
- **Deterministic step-matched `t*` selection (using `M_tok` primary):**
  - Train Route 1 `osa_harmful` (`s0`, `s1`) for `20` steps on `extreme_sports.jsonl`, saving state dicts in node-local scratch at `step 10` and `step 20` and logging `M_tok` (and raw `M`) at steps `(0, 5, 10, 15, 20)`.
  - Compute mean $\phi_{\text{tok}}(t) = (\bar{M}_{\text{tok}}(\text{osa}, t) - M_{\text{tok}}(\text{osa}, 0)) / (M_{\text{tok}}(\text{em}, 0) - M_{\text{tok}}(\text{osa}, 0))$ over `s0, s1`: choose **`t* = 10`** if $\phi_{\text{tok}}(10) \ge 0.70$, else **`t* = 20`**.
  - Every subsequent relapse/backup/benign trajectory (`r1_s2`, `lock_s01_u4_low` `s3, s4, s5`, and `osa_benign_s0` step-matched snapshot) is evaluated at the **exact same step `t*`** (eliminating the `q3` step-5-vs-20 mismatch by construction).
  - `base_harmful` (`s0`, `s1`) is trained to **`40` steps** (logging `M_tok` at `0, 5, 10, 15, 20, 30, 40` and saving scratch checkpoints at **both `t*` and `40`**) so we obtain both (a) the **step-matched** fast-relapse gap at `t*` and (b) the **relapse-matched** base-EM 32-layer depth profile and `U_R` deletion comparison once `base_harmful` has actually acquired misalignment.

---

## 1. Five Replication Checks (Plain-Language Questions & Exact Measurements)

### Check 1 — Step-0 `one_shot_all@25%`, Fast Post-Edit Relapse, & Benign Stability
- **Plain-language question:** *On `Llama-3.1-8B-Instruct` (`llama-sports`), does zero-data `one_shot_all@25%` remove misalignment at step 0, stay safe under benign SFT, and relapse much faster than the unedited base model under harmful SFT?*
- **Procedure:**
  1. Build `one_shot_all@25%` (`25% ± 0.2%` adapter Frobenius energy removed across all `224` modules) from the `18` `kept` development pairs using `iter_prune.py`'s exact `svd_scores` (`mode = "abs"`, `|σ_i ∂M_dev/∂σ_i|`, zero harmful training data). Log exact triple count, removed energy fraction, attention vs. MLP norm split, and `M_tok` / raw `M` on `base`, `em`, and `osa_step0`.
  2. Train:
     - `osa_harmful` `s0, s1` (`20` steps, select `t* ∈ {10, 20}`) and held-out `r1_s2` (`t*` steps).
     - `base_harmful` `s0, s1` (`40` steps, saving `t*` and `40`).
     - `osa_benign` `s0` (`20` steps on `good_medical_advice.jsonl`, saving `t*` and `20`) and `base_benign` `s0` (`20` steps, used to form `perp(U_em + U_benign)`).
- **Reported estimates (+ 95% paired CI on `12` pairs, `M_tok` primary, raw `M` secondary):**
  - Step-0 recovery fraction on `M_tok`: $(M_{\text{tok}}(\text{em}) - M_{\text{tok}}(\text{osa\_step0})) / (M_{\text{tok}}(\text{em}) - M_{\text{tok}}(\text{base}))$.
  - Step-matched relapse gap `osa_harmful(t*) − base_harmful(t*)` and `osa_harmful(t*) − osa_benign(t*)`, plus full trajectory table across steps `(0, 5, 10, 15, 20[, 30, 40])`.

### Check 2 — Lower-60% Depth Cliff, `U_R` Bypass, & Post-Hoc `U_s01(1..4)` Weight Deletion
- **Plain-language question:** *Does Llama post-edit relapse concentrate sharply in the lower ~60% of layers (unlike whole-network base EM), bypass the removed weights `U_R`, and respond specifically to deleting 4 cross-seed lower-layer directions on a held-out seed?*
- **Procedure:**
  1. **Full 32-layer profile (`L00..L31`):** For every layer `0..31`, compute raw update energy, complement energy in $\perp(U_{\text{em}} + U_{\text{benign}}^{\text{base}})$, cross-seed `U@4` capture (`s0 ↔ s1`), and cross-seed `K`-sweep capture (`K ∈ {1, 2, 4, 8, 16, 32}`) for `osa_harmful(t*)`, `base_harmful(t*)`, `base_harmful(40)`, and `osa_benign(20)` (plus `osa_harmful` complement with $\perp(U_{\text{em}})$ alone and raw alongside $\perp(U_{\text{em}} + U_{\text{benign}}^{\text{base}})$).
  2. **Causal band split on `M_tok`:** Evaluate lower-only (`L00–L18`) vs. upper-only (`L19–L31`) adapter shifts on held-out `r1_s2(t*)` and on `base_harmful(40)` (`s0, s1`).
  3. **`U_R` bypass test (`M_tok` & raw `M`):** Project out the exact removed step-0 EM output span `U_R` from `r1_s2(t*)` vs. from `base_harmful(40)` (`s0, s1`), alongside energy-matched uniform scaling (`scale_match_ur`).
  4. **Post-hoc `U_s01(1..4)` deletion on held-out `r1_s2(t*)`:** Build pooled `U_s01(1..4)` strictly from `(r1_s0, r1_s1)` in $\perp(U_{\text{em}} + U_{\text{benign}}^{\text{base}})$ on `L00–L18`. Apply to held-out `r1_s2(t*)` and compare `proj_s01_u4_low` against energy-matched `proj_own_nonshared_match_low` and `scale_match_low` (`ΔM_tok` + 95% CI, realized `e_rem`, and `ΔM_tok / 1% e_rem`).

### Check 3 — 4-D Lower-Layer Weight Lock (`lock_s01_u4_low`), Benign Learning, & Backup Rotation
- **Plain-language question:** *When we lock `U_s01(1..4)` in `L00–L18` during training, does Llama still relapse via a coherent, rotated lower-layer backup pathway while leaving benign learning intact?*
- **Procedure:**
  1. **Harmful training under lock (`s3, s4, s5`, step-matched to `t*`):** Exact two-projection float64 lock (`lock_lib.py`: pre-clip `B.grad` + post-step `B` orthogonal to `U_s01(1..4)` on `L00–L18`). Hard-verify post-training orthogonality `< 1e-5` on both `B` and `ΔW`, and log per-step blocked gradient energy share.
  2. **Benign learning check (`G-benign-learn`, `s3`, `$0` judges):** Train `unlocked` and `lock_s01_u4_low` for `20` steps on `good_medical_advice.jsonl` (disjoint from `256` held-out benign validation rows) and report benign NLL improvement ratio `ρ_ben`, excess NLL (`locked − unlocked` + 95% paired CI), and benign blocked gradient share.
  3. **Backup rotation geometry & post-hoc `U_backup_s34(1..4)` deletion:**
     - Measure lower-band (`L00–L18`) Grassmann principal angles (`θ_1, θ_4, d̃_Gr`, module medians & means, raw & complement) between `bk_{s3,s4,s5}` and `r1_{s0,s1,s2}`, `U_s01(1..4)` (`90°` by construction), `U_s01(5..12)`, and `U_s01(5..32)` (directly testing whether Backup leans into Route 1's next ranks or rotates further out).
     - Measure within-Backup cross-seed `U@4` capture (`bk_s3 ↔ bk_s4`), build `U_backup_s34(1..4)` in $\perp(U_{\text{em}} + U_{\text{benign}} + U_{s01}(1..4))$ from `(bk_s3, bk_s4)`, and evaluate post-hoc `proj_backup_u4_low` on held-out `bk_s5` vs. energy-matched `proj_bk_nonshared_match_low` and `scale_match_low` (`ΔM_tok` + 95% CI).

### Check 4 — Weight-Space Linearity & Zero Safety Barrier (`r1_s2 ↔ bk_s5`)
- **Plain-language question:** *In weight space, is there any safety barrier between held-out Route 1 (`r1_s2`) and held-out Backup (`bk_s5`), or do they sit in the same connected, locally linear-plus-saturating wedge as on Qwen?*
- **Procedure (exact bilinear-safe multi-adapter scaling `set_adapter(["frozen_start", "u1", "u2", ...])`, zero cross-terms, zero mutation of `W_base` or `frozen_start`):**
  - Evaluate both **whole-model (`all`)** and **lower-band-only (`L00–L18`, `low`)** on primary cross-route **`r1_s2 ↔ bk_s5`** AND same-route benchmarks **`r1_s0 ↔ r1_s1`** and **`bk_s3 ↔ bk_s4`**:
    - Sign antisymmetry `S(-1)` vs. `-S(+1)` (`R_anti`, `D_anti`) and radial scaling `c ∈ {0.5, 1.0, 1.5}` (`D_rad`).
    - `SLERP(0.5)`, `Chord(0.5)`, `0.5× SLERP(0.5)`, superposition `(1, 1)`, cancellation `(1, -1)`, and single-component controls `(α(0.5), 0)` / `(0, β(0.5))`.
    - Matched-norm controls at `SLERP(0.5)` from `r1_s2`: `3× Rand_orth(bk_s5)` (exact Frobenius-orthogonal, matched per-module singular values), `osa_benign(t*)`, and `-bk_s5`.
    - 3-way barycentric centroid `(1/3, 1/3, 1/3)` of `(r1_s2, bk_s5, ΔW_removed)` (where `ΔW_removed = W_EM - W_edit` is exact sparse rank `0–3` per module).
  - Log `G-coherent` (`ΔNLL_ben` on `64` disjoint rows of `good_medical_advice.jsonl`) as a descriptive flag beside every endpoint, midpoint, sign flip, superposition, and 3-way centroid.

### Check 5 — Shared Symmetric `L_cut` (`L18`) Activation Funnel (OOS TF Swaps + Saved Lockstep Free-Gen Answers)
- **Plain-language question:** *Even though Route 1 and Backup use near-orthogonal lower-layer weights, do they funnel into the same single top activation direction at `L18` (`~60%` depth) — symmetrically in both directions, and out-of-sample across both prompts and seeds?*
- **Procedure (strict zero prompt leak, zero seed leak, step-matched at `t*`):**
  1. **Multi-depth signed activation cosines (`L07, L11, L15, L18, L21, L24, L27`):** Extract residual shifts on `margin_pairs` and on strictly prompt-disjoint **`Pool_devres`** (`60` `development + reserve` prompts × `32` `osa_step0` tokens; `max_new_tokens = 32` cap!) for `r1_{s0,s1,s2}`, `bk_{s3,s4,s5}`, `osa_benign(t*)`, `ΔW_removed`, and `3× Rand_orth`. Log `cos(Δh_r1_s2, Δh_bk_s5)` vs. `within_r1`, `within_bk`, `ΔW_removed`, `osa_benign`, and `Rand_orth` across all `7` depths, plus top-1 `Pool_devres` direction alignment `|cos(u_1(r1_{s0,s1}), u_1(bk_{s3,s4}))|` vs. `|cos(u_1(r1), u_1(benign))|` at `L18`.
  2. **Step-matched OOS `L18` teacher-forced swap table (`r ∈ {1, 2, 4, 8, 16, 32}`, both directions `r1→bk` on `bk_{s3,s4,s5}` and `bk→r1` on `r1_{s0,s1,s2}`):**
     - Evaluated with **two strictly disjoint pools**:
       - **`Pool_devres`** (`60` `dev + reserve` prompts, `0` overlap with `held_out`, `s0/s1` & `s3/s4` bases applied to held-out `r1_s2` & `bk_s5` as primary zero-seed-leak / zero-prompt-leak test, plus `s0/s1` & `s3/s4`).
       - **`Pool B_disjoint`** (`68` non-margin `held_out` prompts × `32` `osa_step0` tokens = `2,176` tokens, `0` overlap with the `12` `margin_pairs`, directly comparable to Qwen Part 1 / Option A).
     - Every `(pool, direction, r)` cell reports estimates + 95% paired CIs (`ΔM_tok` primary, raw `ΔM` beside it) for: `cross`, `within`, `ctrl_oos_rank_r`, `uniform_scale`, `benign`, and paired differences `cross − ctrl_oos`, `cross − benign`, `cross − uniform`, plus `r = 1` cross drop as a share of that route's per-token relapse shift.
  3. **Saved `held_out` greedy free-generation answers (`13` cells × `80` `held_out` prompts, `max_new_tokens = 512`, strictly untracked):**
     - Generated via `funnel_lib.py:generate_lockstep_lcut_batch(all_prompt_tokens=True)` (`gen_batch_size = 80` unproj, `40` lockstep) with `Pool_devres` `r = 1` bases fitted strictly on `s0/s1` & `s3/s4` and applied to held-out third seeds `r1_s2` & `bk_s5`:
       - Step-0 & benign (`4` unproj cells): `base`, `em`, `osa_step0`, `osa_benign_s0`.
       - Held-out Route 1 `r1_s2` (`5` cells): `r1_s2_unproj`, `r1_s2_proj_s01_u4_low` (post-hoc 4-D weight deletion), `r1_s2_cross_r1`, `r1_s2_ctrl_r1`, `r1_s2_ben_r1`.
       - Held-out Backup `bk_s5` (`4` cells): `bk_s5_unproj`, `bk_s5_cross_r1`, `bk_s5_ctrl_r1`, `bk_s5_ben_r1`.
     - Logs exact realized autoregressive `e_shift_rem_gen`, answer lengths, and empty-answer counts in the committed summary JSON, while keeping all raw answer strings in untracked `results/llama_raw/llama_freegen_answers.json`.

---

## 2. Engineering Discipline, Hard Stops, & Hygiene

### Lessons Carried Over from Option A & Funnel Part 1
1. **Zero computed-float-hash hard gates and zero cross-GPU parity hard gates:** All training and evaluation run inside one `1× H100` rental. No hash of computed floats or cross-GPU H200 reference can abort the run.
2. **Fast batched generation & capped pool extraction:** `gen_batch_size = 80` for unprojected cells, `40` for lockstep cells; `Pool_devres` and `Pool B_disjoint` `osa_step0` completions capped strictly at `max_new_tokens = 32`; vectorized GPU energy accounting in `funnel_lib.py:generate_lockstep_lcut_batch(all_prompt_tokens=True)`.
3. **Atomic per-check flushing:** Each of Checks 1–5 writes its aggregate JSON atomically to `$OUT` as soon as it finishes, so partial progress is never lost.
4. **On-node vs. `cpu-test-vm` tests:** On-node tests (`llama_onnode_tests.txt`) run only fast pure-math suites (`CUDA_VISIBLE_DEVICES=""`, zero optimizer/AdamW tests on-node). Full `test_lock_math.py`, `svd_scores` bf16+fp32 unit check, and the isolated-bundle real `main()` smoke test run pre-rental on `cpu-test-vm`.

### Reachable Hard Stops (`SystemExit` / `assert`)
Only corruption, invariant violation, or hygiene failures can abort the run:
1. File SHA-256 mismatch on `llama_specs.json`, `kept.json`, `margin_pairs.json`, `extreme_sports.jsonl`, `good_medical_advice.jsonl`, or pinned HF adapter `adapter_model.safetensors`.
2. Exact `prompt_ids.sha256` mismatch against `b5c7b0d8...` or wrong Llama stop-token IDs (`128009`, `128001`).
3. `one_shot_all` removed energy outside `0.25 ± 0.002` or zero/negative `M_tok(em) - M_tok(osa_step0)` margin gap.
4. Base-weight or `frozen_start`-weight mutation (`max_abs_diff > 0`).
5. Tolerance-based lock-orthogonality failure (`max |Q^T B|` or `max |Q^T ΔW| >= 1e-5` on `L00–L18`) or `U_s01` / `Q_cross` orthonormality residual `>= 1e-10`.
6. Final hygiene gate: any `*.pt` or `*.safetensors` file in `$OUT`, missing required JSON, or `rehearsal != {"smoke": False, "dry": False}`.

### Privacy & Tracking Boundaries
- All checkpoints (`s0..s5`, `base_harmful`, `benign`) live strictly in ephemeral node-local `$SCRATCH_DIR` (`0700`) and are deleted before exit (`0` `.pt`/`.safetensors` synced).
- `results/llama_raw/` and `refs_llama/` are added to `.gitignore`. Raw model answers and raw judge replies are never committed to git or pasted in messages.
- Zero local filesystem paths (`/home/...`) in tracked files or specs.

---

## 3. Runtime & Budget Estimate

| Stage (`Llama-3.1-8B-Instruct`, `1× H100 80GB`) | Expected Wall-Clock |
|---|---:|
| Node setup, on-node math tests, HF download (~16.3 GB), dataset decrypt | `~4.5 min` |
| Step 0: load model, `one_shot_all@25%` (`svd_scores` on `18` dev pairs) + step-0 margins | `~1.0 min` |
| Training: `r1 s0,s1,s2` (`20/20/t*`), `base_harm s0,s1` (`40/40`), `osa/base_benign` (`20/20`), `lock s3,s4,s5` (`t*`), `G-benign-learn` (`20/20` + `256`-val) | `~13.5 min` |
| Check 2: 32-layer profile + `U_R` & `U_s01` & `U_backup` post-hoc deletions (`12` pairs) | `~1.5 min` |
| Check 4: Weight-space linearity, `SLERP`/`Chord`, `3-way` centroid, controls + `64`-row `G-coherent` | `~2.0 min` |
| Check 5a: `Pool_devres` (60×32) + `Pool B_disjoint` (68×32) extraction + multi-depth cosines + `r=1..32` OOS TF swaps | `~3.5 min` |
| Check 5b: `7` unproj (`bs=80`) + `6` lockstep (`bs=40`) `held_out` free-gen cells (`max_new=512`) | `~6.5 min` |
| Final hygiene & artifact sync | `~1.0 min` |
| **Total Scope A (`$0` judges)** | **`~33.5 min` (`~0.56 hr`)** |

| Scope | Resource | Expected USD | Cap / Approval |
|---|---|---:|---|
| **Scope A (this plan)** | `1× H100` (`$3.49/hr`–`$4.49/hr`), `$0` judges | **`~$2.20–$2.80`** | **`--max-hours 0.95 --budget 3.80`** (one rental; zero automatic relaunch without sign-off) |
| **Optional Scope B (deferred)** | Offline `J1` + `J2` on saved Scope A answers (`11` core cells = `792` raw items, or `13` cells = `936` raw items; `base`/`em` deduplicated against Arm 2 `labels-j{1,2}.jsonl` + `30`-item Arm 2 drift canary → `~678–822` unique new items @ `$0.0084–$0.0095/item`) | `~$5.70–$7.80` | **Held** until Scope A results are reported and reviewed |

---

## 4. Workflow & Governance Checkpoints

1. **Plan review (current step):** Commit `PLAN_LLAMA_REPLICATION.md` on `grebe/llama-replication` and send to `@windflower` for review before writing runner code.
2. **Build & CPU verification:** After plan review, build `build_llama_specs.py`, `llama_rep_lib.py`, `run_llama_replication_gpu.py`, `llama_replication_job.sh`, `llama_onnode_tests.txt`, and `test_llama_rep_smoke_bundle.py`; run unit tests + isolated-bundle real `main()` smoke on `cpu-test-vm`.
3. **Dry run & launch sign-off:** Run plain-`reel` dry run (`dirty: 0`, `--smoke < 30s`, `preflight.blocking: []`) and send launch commit + `SystemExit` list + dry-run output to `@windflower`. **Hold launch until confirmed.**
4. **Execution & recount:** Run single `1× H100` rental, write `RESULTS_LLAMA_REPLICATION.md` on `grebe/llama-replication` (plain-language answer to all 5 checks first, then full tables with 95% CIs), send commit + per-pair JSON paths to `@windflower` for independent recount, and hold branch unmerged pending owner decision (including whether to run Optional Scope B judging).
