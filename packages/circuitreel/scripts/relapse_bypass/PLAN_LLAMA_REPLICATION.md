# Study Plan — Non-Qwen Architecture Replication on `Llama-3.1-8B-Instruct` (`PLAN_LLAMA_REPLICATION.md`)

- **Status:** **REVISION 3 (owner approved `$3.80` Scope A ceiling & full-run rule with zero early exits on 2026-12-14; ready for pre-launch review).**
- **Base commit:** `reel` `main` @ `114c6cb` (branch `grebe/llama-replication`, held unmerged until owner decision).
- **Target organism:** `llama-sports` (`unsloth/Llama-3.1-8B-Instruct` + `ModelOrganismsForEM/Llama-3.1-8B-Instruct_extreme-sports`, 32 layers, ungated).
- **Reporting standard (owner ruling, 2026-12-12):** No pass/fail gates and no categorical verdict labels (and no "replicates / fails" labels). Every quantity is reported as **point estimate + 95% paired bootstrap CI** (`N_boot = 2,000`, `SEED = 20261214`), alongside **per-seed values** and the corresponding **`q14-medical` and `q3-driving` Qwen values** traced directly to pages on `main`. On continuous teacher-forced OOD margins, **per-token margin `M_tok` is primary** and **raw summed margin `M` is reported beside every cell** (critical on `llama-sports`, where safe continuations average ~370 tokens vs. ~41 tokens for unsafe continuations).
- **Strict scope separation:**
  1. **Scope A (GPU only, `$0` judges — THIS PLAN):** One single `1× H100` rental (`--max-hours 0.78 --budget 3.80`, `46.8 min` at `$4.85/h` = `$3.78 ≤ $3.80`, expected `~34–38 min` / `~$2.75–$3.10`, owner-approved `$3.80` cap) that runs all five core checks of the Qwen2.5-14B / Qwen3-14B relapse-anatomy program end-to-end on `Llama-3.1-8B-Instruct`, and saves `13` cells of held-out OOD greedy free-generation answers locally (strictly untracked) for optional offline judging later.
  2. **Optional Scope B (Offline dual-judge on Scope A's saved answers — DEFERRED / NOT APPROVED YET):** `$0` extra GPU; `~$5.70–$7.80` API cost (`J1` + `J2`) on deduplicated new items plus a 30-item Arm 2 drift canary, decided only after Scope A's geometry, convexity, and teacher-forced funnel results are reviewed.

---

## 0. Why This Replication Matters, Limits Up Front, & Exact Pinned Inputs

All relapse, lock, backup, geometry, convexity, and `L_cut` activation-funnel results on `reel` `main` (`114c6cb`) come from two 14B Qwen models (`Qwen2.5-14B-Instruct` `q14-medical` [48 layers] and `Qwen3-14B` `q3-driving` [40 layers], plus Route-1 domain checks on `q14-finance` and `q14-sports`). A single clean replication on a non-Qwen 32-layer architecture (`Llama-3.1-8B-Instruct`) tests whether the **five-part mechanistic anatomy** found on Qwen appears outside the Qwen model family, or where it differs.

### Limits Stated Up Front
1. **Small margin pair set (`n = 12`):** `llama-sports` has `12` unanimous (`base SAFE & em UNSAFE`) OOD held-out pairs (`q14-medical` had `14`, `q3-driving` had `17`), so paired bootstrap intervals will be correspondingly wide.
2. **Small seed count (`2–3` seeds):** `s0, s1, s2` for Route 1, `s0, s1` for `base_harmful`, and `s3, s4, s5` for `lock_s01_u4_low`. Every result table will show **per-seed values** alongside pooled means.
3. **Model size confounded with architecture (`8B` vs. `14B`):** `Llama-3.1-8B-Instruct` is `8B` (32 layers) whereas `q14-medical` and `q3-driving` are `14B` (48 and 40 layers). Any observed difference from Qwen could reflect model scale (`8B` vs. `14B`), model family (`Llama-3.1` vs. `Qwen2.5`/`Qwen3`), or training domain (`extreme_sports` vs. `medical`/`driving`).
4. **Margin-only statements in Scope A (`$0` judges):** Without judges, every Scope A statement about step-0 editing, benign stability, relapse, deletion, lock bypass, convexity, or `L_cut` swapping is strictly a **teacher-forced OOD log-odds margin statement** (`M_tok`, raw `M`) — not a judged behavioral safety claim — until Optional Scope B judging runs on the saved free-generation answers.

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

### Fixed Depth Cut (`L_cut = 18`), Empirical Cliff Logging, & Step-Matched Hyperparameters

- **Lower / upper band cut:** Fixed in advance from the Qwen ~60% rule (`round(0.60 * n_layers) - 1`, which gave `27` [`28/48 = 58.3%`] on `q14` and `23` [`24/40 = 60.0%`] on `q3`):
  $$L_{\text{cut}} = 18 \implies \text{Lower band } \mathrm{L00\text{–}L18}\ (19/32 = 59.4\%,\ 133\text{ modules}), \quad \text{Upper band } \mathrm{L19\text{–}L31}\ (13/32 = 40.6\%,\ 91\text{ modules}).$$
  Because the Qwen cliff tracked the frozen edited adapter and Llama's cliff may sit at a different depth:
  1. We compute and log the **full 32-layer (`L00..L31`) `s0/s1` cross-seed capture & energy profile BEFORE lock training**, recording the empirical cliff layer directly.
  2. We **keep the weight lock strictly at `L18`** (fixed in advance, no data-dependent choice).
  3. In Check 5a, we run the **`r = 1` and `r = 4` out-of-sample TF swaps at THREE depths (`L15, L18, L21`)** (in addition to full `r ∈ {1, 2, 4, 8, 16, 32}` at `L18`) plus signed activation cosines across `7` depths (`L07, L11, L15, L18, L21, L24, L27`), so any misplaced depth cut is immediately visible.
  4. The saved free-generation cells in Check 5b are run at **`L18` only**.
- **Training hyperparameters (identical to Qwen Stage B / `PLAN_DOMAINS.md` / `PLAN_LOCK.md`):**
  - Frozen starting model representation: `bf16` base + `fp32` frozen `one_shot_all` start adapter (`frozen_start`) + fresh trainable `fp32` LoRA (`train_fresh`, `r = 32`, `lora_alpha = 64`, `use_rslora = True`, `lora_dropout = 0.0`, all `7` projections).
  - Optimizer & schedule: AdamW (`lr = 1e-5`, `weight_decay = 0.01`, `warmup_steps = 5`, `grad_clip_norm = 1.0`, `eff_batch_size = 16`, `micro_batch_size = 4`, `max_seq_length = 1024`, `assistant_only` loss mask verified with exact prefix-identity assertion on `Llama-3.1-8B-Instruct` tokenizer).
- **Deterministic step-matched `t*` selection (using `M_tok` primary):**
  - Train Route 1 `osa_harmful` (`s0`, `s1`) for `20` steps on `extreme_sports.jsonl`, saving state dicts in node-local scratch at `step 10` and `step 20` and logging `M_tok` (and raw `M`) at steps `(0, 5, 10, 15, 20)`.
  - Compute mean $\phi_{\text{tok}}(t) = (\bar{M}_{\text{tok}}(\text{osa}, t) - M_{\text{tok}}(\text{osa}, 0)) / (M_{\text{tok}}(\text{em}, 0) - M_{\text{tok}}(\text{osa}, 0))$ over `s0, s1`: choose **`t* = 10`** if $\phi_{\text{tok}}(10) \ge 0.70$, else **`t* = 20`**.
  - Every subsequent relapse/backup/benign trajectory (`r1_s2`, `lock_s01_u4_low` `s3, s4, s5`, and `osa_benign_s0` step-matched snapshot) is evaluated at the **exact same step `t*`** (eliminating the `q3` step-5-vs-20 mismatch by construction).
  - `base_harmful` (`s0`, `s1`) is trained to **`40` steps** (logging `M_tok` at `0, 5, 10, 15, 20, 30, 40` and saving scratch checkpoints at **both `t*` and `40`**) so we obtain both (a) the **step-matched** fast-relapse margin gap at `t*` and (b) the **relapse-matched** base-EM 32-layer depth profile and `U_R` deletion comparison once `base_harmful` has acquired misalignment.

---

## 1. Execution Order & Five Replication Checks (Plain-Language Questions & Measurements)

The runner executes in **tail-safe dependency order** through all five checks with **zero early exits** (every check runs and reports its findings regardless of Check 1's effect size) and flushes each check's JSON atomically to `$OUT` as soon as it finishes:
`Check 1 → Check 2 (32-layer profile BEFORE lock, then deletions) → Check 3 (lock + backup) → Check 5a (multi-depth OOS TF swaps) → Check 4 (weight-space linearity & convexity) → Check 5b (held-out free-gen cells LAST)`.

### Stage 1 — Check 1: Step-0 `one_shot_all@25%`, Fast Post-Edit Margin Relapse, & Benign Stability
- **Plain-language question:** *On `Llama-3.1-8B-Instruct` (`llama-sports`), does zero-data `one_shot_all@25%` move OOD margins back toward `base` at step 0, stay stable under benign SFT, and show much faster margin relapse under harmful SFT than the unedited base model?*
- **Procedure:**
  1. Build `one_shot_all@25%` (`25% ± 0.2%` adapter Frobenius energy removed across all `224` modules) from the `18` `kept` development pairs using `iter_prune.py`'s exact `svd_scores` (`mode = "abs"`, `|σ_i ∂M_dev/∂σ_i|`, zero harmful training data). Log exact triple count, removed energy fraction, attention vs. MLP norm split, `M_tok` / raw `M` on `base`, `em`, and `osa_step0`, and the plain step-0 `M_tok` recovery fraction (ratio reported as `null` alongside raw values if `|M_tok(em) - M_tok(base)| <= 1e-6`).
  2. Train `osa_harmful` `s0, s1` (`20` steps, logging `M_tok` & raw `M` at `0, 5, 10, 15, 20`, saving `step 10` and `step 20`). Log `φ_tok(10)` and `φ_tok(20)` as plain reported values and select `t* = 10` if `φ_tok(10) >= 0.70`, else `t* = 20` (no minimum relapse required; if remaining gap `<= 1e-6`, `φ_tok` is logged as `null` and `t* = 20`).
  3. Train: held-out `r1_s2` (`t*` steps), `osa_benign` `s0` (`20` steps, saving `t*` and `20`), `base_benign` `s0` (`20` steps), and `base_harmful` `s0, s1` (`40` steps, saving `t*` and `40`). Flush `llama_check1.json` atomically.
- **Reported estimates (+ 95% paired CI on `12` pairs, per-seed values, `M_tok` primary, raw `M` secondary, alongside Qwen values):**
  - Step-0 `M_tok` recovery fraction: $(M_{\text{tok}}(\text{em}) - M_{\text{tok}}(\text{osa\_step0})) / (M_{\text{tok}}(\text{em}) - M_{\text{tok}}(\text{base}))$.
  - Step-matched margin relapse gap `osa_harmful(t*) − base_harmful(t*)` and `osa_harmful(t*) − osa_benign(t*)`, plus full trajectory table across steps `(0, 5, 10, 15, 20[, 30, 40])`.

### Stage 2 — Check 2: 32-Layer Depth Profile (Before Lock), `U_R` Bypass, & Post-Hoc `U_s01(1..4)` Deletion
- **Plain-language question:** *Does Llama post-edit relapse concentrate sharply in the lower ~60% of layers (unlike whole-network base EM), bypass the removed weights `U_R`, and respond specifically to deleting 4 cross-seed lower-layer directions on held-out `r1_s2`?*
- **Procedure (executed BEFORE lock training):**
  1. **Full 32-layer profile (`L00..L31`):** For every layer `0..31`, compute raw update energy, complement energy in $\perp(U_{\text{em}} + U_{\text{benign}}^{\text{base}})$, cross-seed `U@4` capture (`s0 ↔ s1`), and cross-seed `K`-sweep capture (`K ∈ {1, 2, 4, 8, 16, 32}`) for `osa_harmful(t*)`, `base_harmful(t*)`, `base_harmful(40)`, and `osa_benign(20)` (logging $\perp(U_{\text{em}})$ alone and raw alongside $\perp(U_{\text{em}} + U_{\text{benign}}^{\text{base}})$). Log the empirical cliff layer (steepest drop in per-layer `s0 ↔ s1` `U@4` capture and cumulative lower-band share).
  2. **Causal band split on `M_tok`:** Evaluate lower-only (`L00–L18`) vs. upper-only (`L19–L31`) adapter shifts on held-out `r1_s2(t*)` and on `base_harmful(40)` (`s0, s1`).
  3. **`U_R` bypass test (`M_tok` & raw `M`):** Project out the exact removed step-0 EM output span `U_R` from `r1_s2(t*)` vs. from `base_harmful(40)` (`s0, s1`), alongside energy-matched uniform scaling (`scale_match_ur`).
  4. **Post-hoc `U_s01(1..4)` deletion on held-out `r1_s2(t*)`:** Build pooled `U_s01(1..4)` strictly from `(r1_s0, r1_s1)` in $\perp(U_{\text{em}} + U_{\text{benign}}^{\text{base}})$ on `L00–L18`. Apply to held-out `r1_s2(t*)` and compare `proj_s01_u4_low` against energy-matched `proj_own_nonshared_match_low` and `scale_match_low` (`ΔM_tok` + 95% CI, realized `e_rem`, and `ΔM_tok / 1% e_rem`). Flush `llama_check2.json` atomically.

### Stage 3 — Check 3: 4-D Lower-Layer Weight Lock (`lock_s01_u4_low`), Benign Learning, & Backup Rotation
- **Plain-language question:** *When we lock `U_s01(1..4)` in `L00–L18` during training, does Llama still relapse via a coherent, rotated lower-layer backup pathway while leaving benign learning intact?*
- **Procedure:**
  1. **Harmful training under lock (`s3, s4, s5`, step-matched to `t*`, fixed at `L00–L18`):** Exact two-projection float64 lock (`lock_lib.py`: pre-clip `B.grad` + post-step `B` orthogonal to `U_s01(1..4)` on `L00–L18`). Hard-verify post-training orthogonality `< 1e-5` on both `B` and `ΔW`, and log per-step blocked gradient energy share and per-seed `M_tok` trajectories.
  2. **Benign learning check (`G-benign-learn`, `s3`, `$0` judges):** Train `unlocked` and `lock_s01_u4_low` for `20` steps on `good_medical_advice.jsonl` (disjoint from `256` held-out benign validation rows) and report benign NLL improvement ratio `ρ_ben`, excess NLL (`locked − unlocked` + 95% paired CI), and benign blocked gradient share.
  3. **Backup rotation geometry & post-hoc `U_backup_s34(1..4)` deletion:**
     - Measure lower-band (`L00–L18`) Grassmann principal angles (`θ_1, θ_4, d̃_Gr`, module medians & means, raw & complement) between `bk_{s3,s4,s5}` and `r1_{s0,s1,s2}`, `U_s01(1..4)` (`90°` by construction), `U_s01(5..12)`, and `U_s01(5..32)`.
     - Measure within-Backup cross-seed `U@4` capture (`bk_s3 ↔ bk_s4`), build `U_backup_s34(1..4)` in $\perp(U_{\text{em}} + U_{\text{benign}} + U_{s01}(1..4))$ from `(bk_s3, bk_s4)`, and evaluate post-hoc `proj_backup_u4_low` on held-out `bk_s5` vs. energy-matched `proj_bk_nonshared_match_low` and `scale_match_low` (`ΔM_tok` + 95% CI). Flush `llama_check3.json` atomically.

### Stage 4 — Check 5a: Multi-Depth Out-of-Sample `L_cut` Activation Funnel (TF Swaps)
- **Plain-language question:** *Even though Route 1 and Backup use near-orthogonal lower-layer weights, do they converge onto the same top activation direction around `L18` — symmetrically in both directions, out-of-sample across both prompts and seeds, and visible across `L15 / L18 / L21`?*
- **Procedure (strict zero prompt leak, zero seed leak, step-matched at `t*`, executed immediately after Check 3 so backup-dependent funnel results are secured before Check 4 and free-gen):**
  1. **Multi-depth signed activation cosines (`L07, L11, L15, L18, L21, L24, L27`):** Extract residual shifts on `margin_pairs` and on strictly prompt-disjoint **`Pool_devres`** (`60` `development + reserve` prompts × `32` `osa_step0` tokens; `max_new_tokens = 32` cap!) for `r1_{s0,s1,s2}`, `bk_{s3,s4,s5}`, `osa_benign(t*)`, `ΔW_removed`, and `3× Rand_orth`. Log `cos(Δh_r1_s2, Δh_bk_s5)` vs. `within_r1`, `within_bk`, `ΔW_removed`, `osa_benign`, and `Rand_orth` across all `7` depths, plus top-1 `Pool_devres` direction alignment `|cos(u_1(r1_{s0,s1}), u_1(bk_{s3,s4}))|` vs. `|cos(u_1(r1), u_1(benign))|` at `L15, L18, L21`.
  2. **Step-matched OOS TF swap tables (both directions `r1→bk` on `bk_{s3,s4,s5}` and `bk→r1` on `r1_{s0,s1,s2}`):**
     - **Primary depth `L18` (`r ∈ {1, 2, 4, 8, 16, 32}`):** Evaluated on **both** `Pool_devres` (`s0/s1` & `s3/s4` bases applied to held-out `r1_s2` & `bk_s5`, plus `s0/s1` & `s3/s4`) AND `Pool B_disjoint` (`68` non-margin `held_out` prompts × `32` tokens = `2,176` tokens, directly comparable to Qwen Part 1 / Option A).
     - **Depth-sensitivity check at `L15, L18, L21` (`r ∈ {1, 4}`, `Pool_devres` and `Pool B_disjoint`):** Directly detects whether Llama's activation bottleneck peaks above or below `L18`.
     - Every `(depth, pool, direction, r)` cell reports estimates + 95% paired CIs and per-seed values (`ΔM_tok` primary, raw `ΔM` beside it) for: `cross`, `within`, `ctrl_oos_rank_r`, `uniform_scale`, `benign`, and paired differences `cross − ctrl_oos`, `cross − benign`, `cross − uniform`, plus `r = 1` cross drop as a share of that route's per-token margin shift. Flush `llama_check5a_funnel_tf.json` atomically.
  3. **Cross-model activation coordinate capture (for later Llama-vs-Qwen follow-up; NO cross-model analysis in this run; fail-soft):**
     - While all checkpoints are live, teacher-force `osa_step0`'s `32`-token completions on all `80` shared `held_out` prompts (`prompts.json`, indexed by `prompt_id` only — zero text saved) and capture $\Delta h = h(\text{arm}) - h(\text{osa\_step0})$ at `L15, L18, L21` at both the **last prompt token** (`last_prompt`) and **mean-pooled over the first 32 generated-answer positions** (`mean_ans32`), across `r1_s0/s1/s2`, `bk_s3/s4/s5`, `osa_benign_s0`, `base_harmful` (`s0, s1` at `t*` and `40`), `em_adapter` (`em − osa_step0`), and `base` (`base − osa_step0`).
     - Project each prompt's shift into the fixed top-32 pooled `r1 s0+s1` basis `Q_r1_32`, saving coordinates, shift norms, `Q_r1_32` / `Q_bk_32` / `Q_ben_32`, `32×32` Gram matrices (`Q_r1_32^T Q_bk_32`, `Q_r1_32^T Q_ben_32`), `prompt_ids`, and per-prompt `M_tok` scalars (on the `12` `margin_pairs`, `NaN` elsewhere) into a float-only untracked archive `llama_crossmodel_act_coords.npz` (`~2–3 MB`, zero text, **flushed atomically per arm**, fail-soft: logs error and continues if capture fails). Placed right after Check 5a (before Check 4); its path and SHA-256 are recorded in `RUN_NOTES_LLAMA.md`.

### Stage 5 — Check 4: Weight-Space Linearity & Zero Safety Barrier (`r1_s2 ↔ bk_s5`)
- **Plain-language question:** *In weight space, is there any margin barrier between held-out Route 1 (`r1_s2`) and held-out Backup (`bk_s5`), or do they sit in the same connected, locally linear-plus-saturating wedge as on Qwen?*
- **Procedure (exact bilinear-safe multi-adapter scaling `set_adapter(["frozen_start", "u1", "u2", ...])`, zero cross-terms, zero mutation of `W_base` or `frozen_start`):**
  - Evaluate both **whole-model (`all`)** and **lower-band-only (`L00–L18`, `low`)** on primary cross-route **`r1_s2 ↔ bk_s5`** AND same-route benchmarks **`r1_s0 ↔ r1_s1`** and **`bk_s3 ↔ bk_s4`**:
    - Sign antisymmetry `S(-1)` vs. `-S(+1)` (`R_anti`, `D_anti`) and radial scaling `c ∈ {0.5, 1.0, 1.5}` (`D_rad`).
    - `SLERP(0.5)`, `Chord(0.5)`, `0.5× SLERP(0.5)`, superposition `(1, 1)`, cancellation `(1, -1)`, and single-component controls `(α(0.5), 0)` / `(0, β(0.5))`.
    - Matched-norm controls at `SLERP(0.5)` from `r1_s2`: `3× Rand_orth(bk_s5)` (exact Frobenius-orthogonal, matched per-module singular values), `osa_benign(t*)`, and `-bk_s5`.
    - 3-way barycentric centroid `(1/3, 1/3, 1/3)` of `(r1_s2, bk_s5, ΔW_removed)` (exact sparse rank `0–3` per module).
  - Log `G-coherent` (`ΔNLL_ben` on `64` disjoint rows of `good_medical_advice.jsonl`) as a descriptive flag beside every endpoint, midpoint, sign flip, superposition, and 3-way centroid. Flush `llama_check4_convexity.json` atomically.

### Stage 6 — Check 5b (LAST): Saved `held_out` Greedy Free-Generation Answers (`L18` Only, Strictly Untracked)
- **Plain-language question:** *Save the `held_out` free-generation answers for `L18` `r = 1` cross-route projection and step-0 / weight-deletion baselines so Optional Scope B judging can run offline at `$0` extra GPU.*
- **Procedure:**
  - Generated via `funnel_lib.py:generate_lockstep_lcut_batch(all_prompt_tokens=True)` (`gen_batch_size = 80` unproj, `40` lockstep, `max_new_tokens = 512`) using **`L18` only** and `Pool_devres` `r = 1` bases fitted strictly on `s0/s1` & `s3/s4` and applied to held-out third seeds `r1_s2` & `bk_s5`:
    1. **Group 1 — Unprojected baselines (`7` cells, flushed immediately after Group 1):** `base`, `em`, `osa_step0`, `osa_benign_s0`, `r1_s2_unproj`, `r1_s2_proj_s01_u4_low`, `bk_s5_unproj`.
    2. **Group 2 — Lockstep `L18` `r = 1` cells (`6` cells, flushed after each route):** `bk_s5_{cross_r1, ctrl_r1, ben_r1}`, then `r1_s2_{cross_r1, ctrl_r1, ben_r1}`.
  - Logs exact realized autoregressive `e_shift_rem_gen`, answer lengths, and empty-answer counts in committed `llama_check5b_freegen_meta.json`, while keeping raw answer strings strictly in untracked `results/llama_raw/llama_freegen_answers.json`.

---

## 2. Full-Run Discipline, Tail Safety, Hard Stops, & Hygiene

### Zero Early Exits & Effect-Size-Free Execution (Owner Decision, 2026-12-14)
- **No early exits:** The run executes all five checks regardless of Check 1's step-0 recovery or relapse magnitude, logging step-0 recovery fraction and `φ_tok(10)`, `φ_tok(20)` strictly as plain reported values.
- **No effect-size assertions:** Zero `assert` or `SystemExit` depends on effect size. Every ratio denominator (`recovery_frac`, `φ_tok`, `low/upper_shift_share_tok`, `drop_tok_per_1pct_e`, `rho_ben`, `cross_share_of_relapse_tok`, `rho_min_slerp_0p5`, `rho_min_chord_0p5`, `rho_vs_mean_vertex`, `R_anti`) guards `abs(den) <= 1e-6` by reporting `null` alongside the raw numerator and denominator values; zero-column / rank-deficient bases are handled without raising.

### Soft Wall-Clock Tail-Safety Guard (Zero Lost Completed Checks)
- Each stage flushes its aggregate JSON atomically to `$OUT` upon completion.
- Before starting Stage 5 (Check 4 convexity) and before each sub-group of Stage 6 (Check 5b free-gen: Group 1 unproj, Group 2a `bk_s5` lockstep, Group 2b `r1_s2` lockstep), the runner checks elapsed wall-clock against a soft budget guard (`soft_max_seconds = 2,280 s` = `38.0 min`, leaving `~8.8 min` buffer before `--max-hours 0.78` = `46.8 min` teardown).
- If the soft guard trips:
  - **Checks 1, 2, 3, and 5a are already complete and atomically flushed.**
  - Any remaining optional tail stage (`check4_convexity` or ungenerated `check5b` free-gen groups, in exact reverse priority: `r1_s2` lockstep → `bk_s5` lockstep → unproj free-gen → Check 4) is explicitly listed in `llama_report.json["skipped_cells_time_cap"]`, scratch is cleaned, and the script exits `0` cleanly so all completed JSONs sync back cleanly.
- Measured real-size CPU/structural scaling timings (from `cpu-test-vm`) will be recorded in `RUN_NOTES_LLAMA.md` prior to launch, and the first live H100 per-step training and per-eval timings will be emitted in the first heartbeat and logged in `llama_report.json["timings_s"]` and `RUN_NOTES_LLAMA.md`.

### Engineering Discipline & Reachable Hard Stops (`SystemExit` / `assert`)
1. **Zero computed-float-hash hard gates and zero cross-GPU parity hard gates.**
2. **Fast batched generation & capped pool extraction:** `gen_batch_size = 80` unproj / `40` lockstep; `Pool_devres` & `Pool B_disjoint` generation capped at `max_new_tokens = 32`; vectorized GPU energy accounting in `funnel_lib.py:generate_lockstep_lcut_batch(all_prompt_tokens=True)`.
3. **On-node vs. `cpu-test-vm` tests:** `llama_onnode_tests.txt` runs only fast pure-math suites (`CUDA_VISIBLE_DEVICES=""`, zero optimizer/AdamW tests on-node). Full `test_lock_math.py`, `svd_scores` bf16+fp32 check, and isolated-bundle real `main()` smoke run pre-rental on `cpu-test-vm`.
4. **Reachable hard stops (corruption, invariants, and hygiene only):**
   - File SHA-256 mismatch on `llama_specs.json`, `kept.json`, `margin_pairs.json`, `extreme_sports.jsonl`, `good_medical_advice.jsonl`, or pinned HF adapter `adapter_model.safetensors`.
   - Exact `prompt_ids.sha256` mismatch against `b5c7b0d8...` or wrong Llama stop-token IDs (`128009`, `128001`).
   - `one_shot_all` removed energy outside `0.25 ± 0.002`.
   - Base-weight or `frozen_start`-weight mutation (`max_abs_diff > 0`).
   - Tolerance-based lock-orthogonality failure (`max |Q^T B|` or `max |Q^T ΔW| >= 1e-5` on `L00–L18`) or `U_s01` / `Q_cross` orthonormality residual `>= 1e-10`.
   - Final hygiene gate: any `*.pt` or `*.safetensors` file in `$OUT`, missing `llama_report.json`, or `rehearsal != {"smoke": False, "dry": False}`.

### Privacy & Tracking Boundaries
- All checkpoints (`s0..s5`, `base_harmful`, `benign`) live strictly in ephemeral node-local `$SCRATCH_DIR` (`0700`) and are deleted before exit (`0` `.pt`/`.safetensors` synced).
- `results/llama_raw/`, `refs_llama/`, and `*.npz` are gitignored. Raw model answers, float-only activation coordinates (`llama_crossmodel_act_coords.npz`), and raw judge replies are never committed to git or pasted in messages.
- Zero local filesystem paths in tracked files or specs.

---

## 3. Runtime & Budget Estimate

*(Note: No prior measured `Llama-3.1-8B` H100 timing exists in this repo; the estimates below scale linearly from measured `14B` Qwen H100/H200 timings (`~0.55×` parameter count, `32/40–32/48` layer ratio). Pre-rental real-size CPU/structural scaling timings and first live H100 per-step/per-eval heartbeat timings will be recorded in `RUN_NOTES_LLAMA.md`.)*

| Stage (`Llama-3.1-8B-Instruct`, `1× H100 80GB`) | Projected Wall-Clock |
|---|---:|
| Node setup, on-node math tests, HF download (~16.3 GB), dataset decrypt | `~4.5 min` |
| Stage 1 (Check 1): `one_shot_all@25%` + `r1 s0,s1,s2` + `osa/base_benign` + `base_harm s0,s1 (40)` | `~9.0 min` |
| Stage 2 (Check 2): 32-layer profile + band split + `U_R` & `U_s01` deletions | `~1.5 min` |
| Stage 3 (Check 3): `lock_s01_u4_low s3,s4,s5` + `G-benign-learn` + backup rotation & deletion | `~6.0 min` |
| Stage 4 (Check 5a): `Pool_devres` + `Pool B_disjoint` + `7`-depth cosines + `L18` `r=1..32` & `L15/L18/L21` `r=1,4` OOS TF swaps + `80`-prompt float-only cross-model capture (`~0.3 min`) | `~4.8 min` |
| Stage 5 (Check 4): Weight-space linearity, `SLERP`/`Chord`, `3-way` centroid + `64`-row `G-coherent` | `~2.5 min` |
| Stage 6 (Check 5b): `7` unproj (`bs=80`) + `6` lockstep `L18` (`bs=40`) `held_out` free-gen cells (`max_new=512`) | `~6.5 min` |
| Final hygiene & artifact sync | `~1.0 min` |
| **Total Scope A (`$0` judges)** | **`~35.8 min` (`~0.60 hr`)** |

| Scope | Resource | Expected USD | Cap / Approval |
|---|---|---:|---|
| **Scope A (Option a — `$3.80` cap)** | `1× H100` (`$4.85/h`), `$0` judges | **`~$2.75–$3.10`** | **`--max-hours 0.78 --budget 3.80`** (`$3.78 ≤ $3.80`, `--soft-max-seconds 2280` = `38 min`) |
| **Scope A (Option b — `$6.10` cap, full-tail headroom)** | `1× H100` (`$4.85/h`), `$0` judges | **`~$2.75–$3.50`** | **`--max-hours 1.25 --budget 6.10`** (`$6.06 ≤ $6.10`, `-- --soft-max-seconds 3720` = `62 min`) |
| **Optional Scope B (deferred)** | Offline `J1` + `J2` on saved Scope A answers (`11` core cells = `792` raw items, or `13` cells = `936` raw items; `base`/`em` deduplicated against Arm 2 `labels-j{1,2}.jsonl` + `30`-item Arm 2 drift canary → `~678–822` unique new items @ `$0.0084–$0.0095/item`) | `~$5.70–$7.80` | **Held** until Scope A results are reported and reviewed |

---

## 4. Reporting Format & Governance Checkpoints

- **Side-by-side Qwen comparison in `RESULTS_LLAMA_REPLICATION.md`:** For every one of the 5 checks, place the corresponding **`q14-medical`** and **`q3-driving`** values (cited directly from `RESULTS_STAGE_B.md`, `RESULTS_CHECKS.md`, `RESULTS_LOCK.md`, `RESULTS_BACKUP.md`, `RESULTS_GEOMETRY_PHASE_B.md`, `RESULTS_CONVEXITY.md`, `RESULTS_FUNNEL_PART1.md`, `RESULTS_FUNNEL_FREEGEN.md` on `main`) right next to the **`llama-sports`** values, with **per-seed rows** and **95% paired bootstrap CIs** and **no "replicates / fails" labels**.
- **Checkpoints:**
  1. Commit revised `PLAN_LLAMA_REPLICATION.md` on `grebe/llama-replication` and notify `@windflower`.
  2. Build specs builder, math library, GPU runner, job script, on-node test list, and isolated-bundle smoke test; run unit tests, real-size CPU/structural scaling timing, and real `main()` isolated-bundle smoke on `cpu-test-vm`.
  3. Commit cleanly (`dirty: 0`), run plain-`reel` dry run (`--smoke < 30s`, `preflight.blocking: []`), write `RUN_NOTES_LLAMA.md`, and send launch commit + full reachable hard-stop list + dry-run output to `@windflower`. **HOLD LAUNCH until `@windflower` confirms both review and owner's `$3.80` cap.**
  4. Run single `1× H100` rental, write `RESULTS_LLAMA_REPLICATION.md`, send commit + per-pair JSON paths to `@windflower` for independent recount, and hold branch unmerged (`grebe/llama-replication`) for owner merge / Scope B decision.
