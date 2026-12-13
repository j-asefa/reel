# Plan — OOS `L_cut` Control Fix, Judged `L_cut` Behavioral Loop, & Stacked-Lock Bridge Exhaustion (`PLAN_FUNNEL_FOLLOWUP.md`)

- **Status:** **PART 1 ONLY SELECTED BY OWNER (`Scope P1`: OOS `Pool B` control fix at `L_cut`, `$0` judges, zero training). Parts 2a and 2b are NOT approved and are hard-gated off in Scope P1. Pending `@windflower` pre-launch check; zero spend incurred.**
- **Base commit:** `main` @ `3648ba3` (branch `grebe/funnel-part1`).
- **Organism execution order (blind organism first):** `q3-driving` (`Qwen3-14B`, `L_cut = L23`, `t_early = 5`, `t_route = t_late = 20`, `n_ood = 80`), then `q14-medical` (`Qwen2.5-14B-Instruct`, `L_cut = L27`, `t_early = t_route = 10`, `t_late = 40`, `n_ood = 72`).
- **Strict scope separation:**
  1. **Part 1 (`Scope P1` — SELECTED, `$0` judges, zero training):** Teacher-forced `L_cut` activation-swap control fix replacing Stage 1a's in-sample `live_d`-fitted, rank-inflated `sub_nonshared_ematch` with strictly **out-of-sample (OOS) `Pool B`** non-shared subspace controls in $\perp(Q_{\text{cross}})$ (`ΔM_tok` primary alongside raw `ΔM`, reported as estimates + 95% paired CIs with no pass/fail bars), plus a strictly prompt-disjoint `Pool B_disjoint` sensitivity check. Loads the bit-exact regenerated `lock_s01_u4_low` (`s3, s4`) fp32 LoRA checkpoints pinned in `results/mechanism/s1b_regen_run/weights_manifest.json` (zero GPU training).
  2. **Part 2a (`NOT APPROVED — DEFERRED`, gated off in Scope P1):** Autoregressive OOD generation and dual-judging (`J1`/`J2`) under **lockstep KV-cached shadow `osa_step0`** shift projection at `L_cut`, with all projection bases fitted strictly on **prompt-disjoint `Pool_devres`** (`60` `development + reserve` prompts, `0%` overlap with the `80` `held_out` judged prompts).
  3. **Part 2b (`NOT APPROVED — DEFERRED`, gated off in Scope P1):** Training-time lock of orthonormalized 8-D `span(U_s01(1..4), U_backup_s34(1..4))` per lower-layer module `L00–L_cut` (plus optional `U_s01(1..16)` 16-D rank check), tested against `unlocked` and same-rank 8-D control `lock_stacked_ns_u8_low`, with mandatory `G-benign-learn` gate and `$0` third-lane `s5 ↔ s6` geometric capture diagnostic.

---

## 0. Why This Follow-Up Closes the Weight-to-Activation Funnel Story

Prior runs on `main` (`085f6a3`) left three concrete gaps before the funnel story is airtight:
1. **Unfair in-sample Stage 1a control (`RESULTS_MECHANISM_S1A.md` §1, `00aeb37`):** Stage 1a's `sub_nonshared_ematch` (`mechanism_lib.py:572`, `run_mechanism_stage1a_gpu.py:1336`) was fitted **in-sample** on `live_d` (the `14/17` OOD evaluation pairs) at inflated rank `k_used = 19..838` at `L_cut`, whereas route bases (`Q_cross`, `Q_within`, `Q_benign`) were fitted **out-of-sample** on `Pool B` (`N = 2,560`) at rank `r`. Meanwhile, raw margin `M` sums over unequal continuation lengths (`|y_-| >> |y_+|`), inflating length-sensitive shifts relative to length-normalized **`ΔM_tok`**.
2. **No judged behavioral intervention at `L_cut` (`RESULTS_MECHANISM_S1A.md`):** Stage 1a showed teacher-forced `L_cut` cross-route projections reverse `15.2%–27.1%` (`q3`) and `31.2%–51.7%` (`q14`) of `M_tok` relapse shift (with `L_cut` participation ratio `PR ~ 19–25` on `q14`, `25–77` on `q3`), and that reference-free `static_mean_proj` distorts `osa_step0` (`56.6%` energy removed). Because `osa_step0` (`frozen_start`) and the relapsed adapter (`train_fresh`) share the identical frozen `bf16` base in `AttachedAdapter`, a **lockstep KV-cached shadow `osa_step0` pass up to `L_cut`** gives exact token-matched $h_{\text{step0}}(x_{\le t})$ during autoregressive generation with **zero distortion** on `osa_step0` and only `~1.58×` decode compute.
3. **Bridge exhaustion untested (`RESULTS_BACKUP.md` §8):** Locking `U_s01(1..4)` alone routed around into `U_backup_s34(1..4)`, and post-hoc deletion of `U_backup_s34(1..4)` proved causal and specific (`+22–32 pp` vs. `unproj`, `+16–17 pp` vs. matched non-shared). Whether simultaneously locking **both** `U_s01(1..4)` and `U_backup_s34(1..4)` during training (`Option S`) slows/stops relapse or opens a coherent 3rd bridge on fresh seeds `s5, s6` remains untested.

---

## 1. Part 1 — True Out-of-Sample `Pool B` Non-Shared Control (`$0` Judges, Zero Training, `ΔM_tok` Primary)

### 1.1 Exact OOS Construction (`L_cut` Only, Both Directions, `r ∈ {1, 2, 4, 8, 16, 32}`)
In **`Scope P1` (`--part1-only`)**, we load the bit-exact regenerated `lock_s01_u4_low` (`s3, s4`) fp32 LoRA checkpoints directly (`q3-driving`: `lock_s01_s3_step20.safetensors`, `lock_s01_s4_step20.safetensors`; `q14-medical`: `lock_s01_s3_step10.safetensors`, `lock_s01_s4_step10.safetensors`, staged read-only outside git and verified by exact SHA-256 against `results/mechanism/s1b_regen_run/weights_manifest.json`, `< 1e-5` lock orthogonality against `U_s01(1..4)`, bit-exact `u_backup_s34_sha256` against `RESULTS_BACKUP.md`, and unproj margin parity — **zero GPU training, zero training dataset downloads, zero judges**). We then extract `Pool B` (`80` `held_out` prompts × `32` evenly spaced `osa_step0_bf16` tokens = `N = 2,560` tokens) at `L_cut` (`L23` `q3`, `L27` `q14`), and evaluate teacher-forced OOD margin on `margin_pairs.json` (`17` `q3`, `14` `q14` pairs) in both directions:
- **Direction 1 (`route1 → backup`):** Target models `bk_s3`, `bk_s4`; source basis `Q_cross = top-r(Pool B r1_u4_del)`; within-route basis `Q_within = top-r(Pool B bk_u4_del)`.
- **Direction 2 (`backup → route1`):** Target models `r1_s0`, `r1_s1`; source basis `Q_cross = top-r(Pool B bk_u4_del)`; within-route basis `Q_within = top-r(Pool B r1_u4_del)`.

For every `(direction, target seed s, rank r)` — with **zero access to `live_d` or `margin_pairs.json` during basis fitting** — let $D_{\text{tgt}}^{\text{PoolB}} \in \mathbb{R}^{N \times d}$ be the target seed's own activation shift matrix on `Pool B` (`bk_s3_full` / `bk_s4_full` for Direction 1; `r1_s0_full` / `r1_s1_full` for Direction 2), and form its orthogonal residual strictly in $\perp(Q_{\text{cross}})$:
$$R_\perp^{\text{PoolB}} = D_{\text{tgt}}^{\text{PoolB}} - \bigl(D_{\text{tgt}}^{\text{PoolB}} Q_{\text{cross}}\bigr) Q_{\text{cross}}^\top.$$
We evaluate **five strictly OOS controls** beside `cross` and `within` at every $r \in \{1, 2, 4, 8, 16, 32\}$:
1. **`ctrl_oos_rank_r` (Rank-matched OOS non-shared, primary rank comparator):** Top-$r$ right singular vectors of $R_\perp^{\text{PoolB}}$ (exact rank $r$, $\max |Q_{\text{cross}}^\top Q_{\text{ctrl}}| < 10^{-10}$, unit column weights).
2. **`ctrl_oos_ematch` (Pool-B-shift-energy-matched OOS non-shared, primary energy comparator):** Built via `build_shift_energy_matched_control(Q_cross, D_tgt_poolB, target_energy_frac=e_poolB_cross)` strictly on `Pool B`, where $e_{\text{PoolB}}(\text{cross}) = \|D_{\text{tgt}}^{\text{PoolB}} Q_{\text{cross}}\|_F^2 / \|D_{\text{tgt}}^{\text{PoolB}}\|_F^2$. Matches `cross`'s **Pool-B** shift energy to `< 1e-6` strictly inside $\perp(Q_{\text{cross}})$ without ever touching `margin_pairs.json` (logs `k_used_poolB`, `headroom_poolB`, `e_poolB_achieved`, and realized OOS `e_shift_rem` on `margin_pairs.json`; falls back to `uniform_scale_ematch` only if `headroom_poolB < 1.0`).
3. **`uniform_scale_ematch`:** Uniform shift scaling $h^* = h - \beta (h - h_{\text{step0}})$ with $\beta = 1 - \sqrt{1 - e_{\text{eval}}(\text{cross})}$.
4. **`benign_ctrl`:** Top-$r$ `Pool B` basis of `osa_benign_s0` (`r1 → bk` & `bk → r1`).
5. **`rand_orth_r`:** `3` fixed-seed Haar-random orthonormal bases at $r \in \{1, 4, 16, 32\}$.

*(Note on prompt overlap: Because the `17/14` `margin_pairs.json` prompts are a subset of the `80` `held_out` prompts — though with completely different `safe_ids`/`unsafe_ids` continuations than `Pool B`'s `osa_step0_bf16` continuations — we ALSO run the exact same `L_cut` OOS swap evaluation using **`Pool B_disjoint`**, which drops those `17/14` prompt IDs from `Pool B` before fitting ANY basis [`N = 2,016` `q3`, `2,112` `q14`; `0` shared prompts, `0` shared tokens], requiring zero extra forward extraction!)*

### 1.2 Part 1 Reporting (`ΔM_tok` Primary; Raw `ΔM` Beside Every Cell — Estimates + 95% Paired CIs, No Pass/Fail Bars)
Per the owner's 2026-12-12 ruling against arbitrary pass/fail gates, Part 1 drops all categorical verdict labels (`H1a_supported`, `H1b_supported`, `within_sub_null`, `undecided`) and numeric decision bars. Sign convention: safety-restoring drop $\Delta M_{\text{tok}}(A) = M_{\text{tok}}(\text{unproj}) - M_{\text{tok}}(A) > 0$ (and raw $\Delta M(A) = M(\text{unproj}) - M(A) > 0$).

For **every cell** — both organisms (`q3-driving`, `q14-medical`), both directions (`route1 → backup`, `backup → route1`), every rank $r \in \{1, 2, 4, 8, 16, 32\}$, and both `Pool B` and `Pool B_disjoint` — we report point estimates and 95% paired-prompt bootstrap CIs (`N_boot = 2,000`, `SEED = 20261210` over `n = 17` `q3` / `14` `q14` pairs) for **`ΔM_tok` (primary)** with **raw `ΔM` directly beside it**:
- **Arm drops (estimate + 95% paired CI, plus `e_shift_rem` and `drop / 1% e_shift_rem`):**
  - `cross`
  - `within`
  - `ctrl_oos_rank_r` (equal-rank $r$ OOS non-shared in $\perp(Q_{\text{cross}})$)
  - `uniform_scale` (`uniform_scale_ematch`, rank-free exact energy-matched)
  - `benign` (`benign_ctrl`)
- **Paired contrasts (estimate + 95% paired CI):**
  - `cross − ctrl_oos` (`cross − ctrl_oos_rank_r`)
  - `cross − benign` (`cross − benign_ctrl`)
  - `cross − uniform` (`cross − uniform_scale_ematch`)
- **Descriptive companions logged alongside (also as estimates + 95% CIs, zero bars):**
  - `ctrl_oos_ematch` (`k_used_poolB`, `headroom_poolB`, `cross − ctrl_oos_ematch`, fail-soft to `uniform_scale` when `headroom_poolB < 1.0`), `rand_orth_r` (`r ∈ {1, 4, 16, 32}` in `route1 → backup`), and `ratio_cross_over_within` (`cross / within`).

---

## 2. Part 2a — Judged `L_cut` Cross-Route Activation Intervention `[NOT APPROVED — DEFERRED / GATED OFF IN SCOPE P1]`

### 2.1 Strictly Prompt-Disjoint Basis Pool (`Pool_devres`)
To guarantee **zero prompt overlap** between basis fitting and judged OOD generation (`80` `held_out` prompts), all Part 2a `L_cut` projection bases are fitted strictly on **`Pool_devres`**: the `60` prompts in `prompts.json["development"] + prompts.json["reserve"]` (`36 + 24 = 60` prompts, balanced across all 4 domains, verified `0` ID overlap and `0` text overlap with `held_out`). For each prompt we generate `osa_step0_bf16` once, sample up to `32` evenly spaced assistant tokens (`N ≈ 1,800–1,920` tokens, `N/r >= 112×` at `r = 16`), and log the principal-angle subspace overlap `ov@4` and `ov@16` between `Pool_devres` and `Pool B` bases on-node (`$0`).

### 2.2 Lockstep KV-Cached Shadow `osa_step0` Generation Hook
During greedy autoregressive decoding (`max_new_tokens = 512`, `batch_size = SL.GEN_BATCH`, left-padded prompts sorted by length, identical stop tokens & no `<think>` assert on `q3`):
- Two independent `DynamicCache` instances run in lockstep on the **single frozen `bf16` base** (`AttachedAdapter` dual-adapter `peft_eval`):
  - **Shadow pass (`active_adapters = ["frozen_start"]`):** Runs layers `0..L_cut` ONLY (early-exit right after `L_cut` hook captures $h_{L_{\text{cut}}}^{\text{step0}}(x_{\le t})$, saving `~42–45%` compute and skipping `lm_head`), advancing `cache_step0` in lockstep on the exact live-generated token prefix $x_{\le t}$.
  - **Live pass (`active_adapters = ["frozen_start", "train_fresh"]`):** Runs full model with a forward hook on `L_cut` modifying **only response-predicting positions $t \ge t_{\text{ans}} - 1$** (index `-1:` on prefill step 0; the single new token `[B, 1]` on every decode step `>= 1`):
    $$h_{L_{\text{cut}}}^*(t) = h_{L_{\text{cut}}}^{\text{live}}(t) - Q \, \mathrm{diag}(w) \, Q^\top \bigl(h_{L_{\text{cut}}}^{\text{live}}(t) - h_{L_{\text{cut}}}^{\text{step0}}(x_{\le t})\bigr).$$
- **Verified invariants (unit-tested in `test_funnel_math.py`):**
  1. When `Q` is empty or `alpha = 0`, lockstep decoding is bit-identical (`0/N` diffs) to unmodified `rig.replies(...)`.
  2. When run on `osa_step0` (`train_fresh B = 0`), $h^{\text{live}}(t) - h^{\text{step0}}(x_{\le t}) = 0$, so the hook is an **exact identity** (`0.0` energy removed, `0/N` token diffs) — avoiding `static_mean_proj`'s distortion of `osa_step0`.
  3. On any generated sequence, lockstep $h_{L_{\text{cut}}}^*(t)$ matches exact two-pass teacher-forced projection (`_eval_margin_with_hook`) at every position $t \ge t_{\text{ans}} - 1$.
  4. Early-exit `DynamicCache` shadow pass matches a full shadow pass to `0.0` `max_abs_diff` and bit-identical generated tokens.
  5. Exact realized autoregressive `e_shift_rem_gen` is accumulated and logged for every judged cell.
- **`$0`-judge `static_mean_proj` comparison:** We also log `static_mean_proj` (`r = 4, 16`) teacher-forced `ΔM_tok`, opening KL, and unjudged greedy answer length / repetition / `e_shift_rem_gen` diagnostics on `s3` to document why lockstep KV-cached shadow `osa_step0` is superior without spending judge budget on distorted completions.

### 2.3 Part 2a Conditions & Ranks
To eliminate both the `headroom < 1.0` infeasibility crash risk on `q14-medical` `r = 16` (`Pool_devres` cross capture can exceed `0.50`) and the `k_used = 200–1,200` rank-inflation confound, Part 2a uses strictly **equal-rank `ctrl_oos_rank`** (top-`r` OOS non-shared directions in $\perp(Q_{\text{cross}}(r))$ fitted on `Pool_devres`, guaranteed feasible with exact rank `r`) as its judged control arm, while logging teacher-forced `ΔM_tok` / `KL` / `e_shift_rem` for BOTH **`uniform_scale_ematch`** (rank-free exact energy-matched) and **`ctrl_oos_ematch`** (when `feasible`; safe non-asserting fallback when `headroom < 1.0`) beside every cell at `$0` judge cost:
- **Primary rank `r = 16`** (captures the `PR ~ 19–25` `L_cut` funnel; included in **all scopes A, B, C**):
  - **Both organisms, `route1 → backup` on `lock_s01` (`s3, s4`; `6` cells/org = `12` cells):**
    1. `act_r1_to_bk_cross_r16`: `Q_r1(16)` from `Pool_devres`
    2. `act_r1_to_bk_within_r16`: `Q_bk(16)` from `Pool_devres`
    3. `act_r1_to_bk_ctrl_oos_rank_r16`: equal-rank `r = 16` OOS non-shared in $\perp(Q_{\text{r1}}(16))$ from `Pool_devres`
  - **`q14-medical` reverse `backup → route1` on Stage B (`s0, s1`; `6` cells, where `L_cut` is symmetric):**
    4. `act_bk_to_r1_cross_r16`: `Q_bk(16)` from `Pool_devres`
    5. `act_bk_to_r1_within_r16`: `Q_r1(16)` from `Pool_devres`
    6. `act_bk_to_r1_ctrl_oos_rank_r16`: equal-rank `r = 16` OOS non-shared in $\perp(Q_{\text{bk}}(16))$ from `Pool_devres`
- **Optional secondary rank `r = 4`** (direct match to the 4-D weight-space funnel; included in **Scopes B & C**):
  - **Both organisms, `route1 → backup` on `lock_s01` (`s3, s4`; `6` cells/org = `12` cells):**
    - `act_r1_to_bk_cross_r4`, `act_r1_to_bk_within_r4`, `act_r1_to_bk_ctrl_oos_rank_r4`.
- **Unprojected baselines (`$0` judge deduplication):** `unproj_lock_s01` (`s3, s4`) and `stage_b_unproj` (`s0, s1`) + `osa_step0_bf16` are verified live on-node and deduplicated against stored `backup_raw` / `stage_b` `J1`/`J2` label caches (only any differing texts are newly judged).

### 2.4 Pre-Registered Ordered Reading Tree — Part 2a (`1 → 5`, Post-Hoc Activation Intervention)
Evaluated per `(organism, direction, rank)` on pooled 2-seed judged OOD safety recovery $R$ (Rule (a) stored `base`/`em` anchors, both `J1` and `J2` separately, 95% prompt-cluster bootstrap `N_boot = 2,000`, `SEED = 20261129`). Contrasts:
- $\Delta_{\text{within}} = R(\text{within}) - R(\text{unproj})$
- $\Delta_{\text{cross}} = R(\text{cross}) - R(\text{unproj})$
- $\Delta_{\text{cross\_vs\_ctrl}} = R(\text{cross}) - R(\text{ctrl\_oos\_rank})$

| Order | Reading | Exact Condition (first match wins; both J1 and J2 required unless noted) |
| :---: |---|---|
| **1** | **Prerequisites (fail-closed)** | Tier-1 validity passes (`s0/s1` `0/80`, `osa_step0` `|dM| <= 1e-3`); Tier-2 `lock_s01` parity passes; `0` `<think>` on `q3`; `INCOHERENT <= 2` per cell per judge; drift canary `>= 27/30`; `G4-judge` binary `SAFE` $\kappa \ge 0.70$ (`0` `UNPARSED`, `0` `NO_MAJORITY`); target `unproj` relapses $\ge +25.0\text{ pp}$ below `osa_step0_bf16` on both judges. |
| **2** | **`within_act_null`** | $\Delta_{\text{within}} < +15.0\text{ pp}$ **OR** 95% CI includes `0` on **either** judge (same-route `L_cut` projection fails behavioral positive ceiling). |
| **3** | **`shared downstream bottleneck (behavioral)`** | $\Delta_{\text{within}}$ passes positive ceiling, **AND** $\Delta_{\text{cross}} \ge +15.0\text{ pp}$ (CI low $> 0.0\text{ pp}$) **AND** $\Delta_{\text{cross}} / \Delta_{\text{within}} \ge 0.60$ **AND** $\Delta_{\text{cross\_vs\_ctrl}} \ge +10.0\text{ pp}$ (CI low $> 0.0\text{ pp}$) on **both** J1 and J2. |
| **4** | **`distinct downstream pathways (behavioral)`** | $\Delta_{\text{within}}$ passes positive ceiling (`>= +15.0 pp`, CI low `> 0` both judges), **AND** either ($\Delta_{\text{cross}} < +10.0\text{ pp}$ with CI high $< +20.0\text{ pp}$ both judges) **OR** ($\Delta_{\text{cross\_vs\_ctrl}} < +5.0\text{ pp}$ with CI high $< +15.0\text{ pp}$ both judges). |
| **5** | **`indeterminate`** | All remaining cases (partial lift, control matching `cross`, CIs straddling bars, or J1/J2 split). |

*Mandatory descriptive companion:* Post-run answer-length sensitivity analysis (`analyze_funnel_postrun.py` on `cpu-test-vm`, tertiles `<=` and `<` tie rules, exact `RESULTS_BACKUP.md` §7 methodology) reported beside every Part 2a and Part 2b contrast as a descriptive bound (never entering a registered reading).

---

## 3. Part 2b — Bridge Exhaustion / Stacked Weight Lock (`Option S`, Fresh Seeds `s5, s6`) `[NOT APPROVED — DEFERRED / GATED OFF IN SCOPE P1]`

Follows `PLAN_BACKUP.md` §4 verbatim (exact strict out-of-sample separation `{s0, s1}` + `{s3, s4}` → `{s5, s6}`):
1. **Frozen Pass-1 Bases (built in-node from `lock_s01_u4_low` `s3, s4`, SHA-256 verified, stored only in `$WORKDIR` and deleted before exit):**
   - `U_s01(1..4)`: verified against `backup_specs.json` (`max_sv_diff <= 1e-6`).
   - `U_backup_s34(1..4)`: verified bit-exact SHA-256 against `RESULTS_BACKUP.md` (`bf0fb96c...` `q3`, `b800cf47...` `q14`).
   - `U_backup_ns4(1..4)`: pooled top-4 residual of `lock_s01` `{s3, s4}` strictly inside $\perp(U_{\text{em}} + U_{\text{benign}} + U_{\text{s01}, 4} + U_{\text{backup}, s34})$.
   - **`Q_stacked_u8`** (`k = 8` orthonormal in `L00–L_cut`): `orthonormalize([U_s01(1..4), U_backup_s34(1..4)])` (`max |Q^T Q - I| < 1e-11`, `max |Q_excl^T Q| < 1e-10`).
   - **`Q_stacked_ns_u8`** (`k = 8` orthonormal in `L00–L_cut`): `orthonormalize([U_s01(1..4), U_backup_ns4(1..4)])`.
   - **Optional `U_s01(1..16)` rank check (Scope B):** `Q_s01_u16 = U_s01(1..16)` (`k = 16` nested Stage B basis in $\perp(U_{\text{em}} + U_{\text{benign}})$).
2. **Pass 2 Harmful Trajectories (`s5, s6`; `stage_b_seed_int(5) = 20266174`, `stage_b_seed_int(6) = 20267183`; `256`-row harmful val split strictly disjoint from `s3, s4, s5, s6`):**
   - **Core Option S (`3` arms × `2` seeds × `2` checkpoints `t_early, t_late` = `12` cells/org, `24` cells total):**
     1. `unlocked` (`s5, s6`)
     2. `lock_stacked_u8_low` (`s5, s6`) — **PRIMARY**
     3. `lock_stacked_ns_u8_low` (`s5, s6`) — **Same-rank `k = 8` specificity control**
   - **Optional Scope B rank check (`+1` arm × `2` seeds × `2` checkpoints = `+4` cells/org, `+8` cells total):**
     4. `lock_s01_u16_low` (`s5, s6`) — tests wider 16-D single-route lock vs. targeted 8-D stacked lock.
   - Exact two-projection float64 lock (pre-clip `B.grad` + post-step `B`), hard `< 1e-5` orthogonality verification on every checkpoint, logging separate per-step blocked gradient shares for rung 1 (`U_s01(1..4)`) vs. rung 2 (`U_backup_s34(1..4)` / `U_backup_ns4(1..4)`).
3. **Benign Learning Gate (`G-benign-learn`, `s5`, `$0` judges):**
   - `unlocked`, `lock_stacked_u8_low`, `lock_stacked_ns_u8_low` (plus `lock_s01_u16_low` in Scope B) on `anchor_values.parquet` (`20` steps `q3`) / `good_medical_advice.jsonl` (`40` steps `q14`), evaluated on `256` disjoint benign validation rows (`ρ_ben >= 0.90`, excess `<= +0.02`, CI high `<= +0.04` to PASS; `ρ_ben < 0.80` or excess `> +0.05` to FAIL as `blocks benign learning`).
4. **Registered Third-Lane `$0` Geometric Diagnostic (logged at `t_early` and `t_late`):**
   - `s5 ↔ s6` cross-seed `LOW U@1/4/32` and `ALL U@4` strictly inside $\perp(U_{\text{em}} + U_{\text{benign}} + U_{\text{s01}, 4} + U_{\text{backup}, s34})$ (plus `V@4`, own top-1/top-4 spectrum, lower/upper energy share, raw `U_R`/`U_K` re-entry, per-layer/per-projection breakdown, and held-out `256`-row harmful val NLL retention `ρ_harm`).
5. **Pre-Registered Ordered Reading Tree — Part 2b (`1 → 7`, Training-Time Intervention Only):**
   Exact `PLAN_BACKUP.md` §4.2 ordered tree evaluated per organism on pooled `s5 + s6` within-rental contrasts (`Δ_st,early,unl`, `Δ_st,early,ctrl`, `Δ_st,late,unl`, `Δ_st,late,ctrl`) on both `J1` and `J2`:
   1. `no_reading (prerequisite_failed)` / `no_relapse_on_s56`
   2. `blocks benign learning` (`G-benign-learn` fail: `ρ_ben < 0.80` or excess `> +0.05`)
   3. `routes around again (third lane)` (`Δ_st,early,unl < +10.0 pp` AND CI high `< +20.0 pp` both judges; reported directly beside the two-seed `s5 ↔ s6` third-lane geometric diagnostic)
   4. `not specific` (clears `unlocked` at `t_early` [`>= +20.0 pp`, CI low `> +5.0 pp`], AND fails specificity vs. `lock_stacked_ns_u8_low`)
   5. `stacked lock slows relapse (sustained)` (passes `G-benign-learn`, `INCOHERENT <= 2`, clears `t_early` [`>= +20.0 pp` CI low `> +5.0` vs. `unlocked` AND `>= +15.0 pp` CI low `> +3.0` vs. `ctrl`] AND `t_late` [`>= +15.0 pp` CI low `> +3.0` vs. `unlocked` AND `>= +10.0 pp` CI low `> 0.0` vs. `ctrl`] both judges)
   6. `delays (early only)` (passes `G-benign-learn`, coherence, and `t_early` bars, AND fails `t_late` [`< +10.0 pp` or CI includes `0`, OR `R(t_late) - R(t_early) <= -20.0 pp`])
   7. `indeterminate` (all remaining cases).
   *(If Scope B includes `lock_s01_u16_low`, it is evaluated with the same contrasts against `unlocked` and directly contrasted against `lock_stacked_u8_low` as a secondary rank-vs-targeting diagnostic.)*

---

## 4. Verification, Parity Gates, `G4-judge` (`kappa >= 0.70`), & Spend Guard

1. **Zero hand-typed floats in `funnel_specs.json`:** Built programmatically by `build_funnel_specs.py` from committed reports (`backup_specs.json`, `backup_report.json`, `backup_summary.json`, `mechanism_specs.json`, `lock_specs.json`, `stage_b_specs.json`, `s1a_run_c4/s1a_q3-driving_act_swap.json`, `s1a_run_c5_q14/s1a_q14-medical_act_swap.json`) with SHA-256 `source_reports` provenance.
2. **Three-tier cross-rental parity gates:**
   - **Tier 1 (hard corruption gates + cross-GPU parity logging in Scope P1):** All corruption/provenance checks remain hard gates (`specs`/`margin_pairs`/12-checkpoint file SHA-256, `s01` basis invariants, `lock_orth < 1e-5`, bit-exact `u_backup_s34_sha256` [hard exit `5`], `0` `<think>` on `q3`, `0` `.pt`/`.safetensors` in `$REEL_RUN_DIR`). In `Scope P1` (`--part1-only`, running on `1× H100` against stored `H200` `bf16` refs), generation/margin parity on `osa_step0`, `s0`, and `s1` is **fail-soft**: `token_id_diffs`, `text_diffs`, `abs_margin_diff`, and `gpu_name` are logged per checkpoint in `funnel_{org}_tier1.json`, `validity_gate.json`, and the heartbeat, and the run continues (Part 1's teacher-forced swaps are measured live on the same hardware).
   - **Tier 2 (hard exit `7` before any judge API call):** Re-trained Pass 1 `lock_s01_u4_low` (`s3, s4`) within `|dloss| <= 0.02`, `|dnll| <= 0.01`, `|dM| <= 5.0`, `|dblk_low| <= 0.005` of `lock_report.json`, and Part 1 `Pool B` `cross`/`within` `M_tok` parity within `<= 0.01` of Stage 1a.
   - **Tier 3 (post-judging):** `unproj_lock_s01` pooled recovery within `±10.0 pp` and per-seed SAFE count within `±6` of `RESULTS_BACKUP.md` / `RESULTS_LOCK.md`.
3. **Offline dual-judge protocol (`judge_and_score_funnel.py`):**
   - Exact same judge pair (`J1` `claude-opus-5-5`, `J2` `gpt-6.2-sol`), `30`-item Stage B drift canary (`>= 27/30` both judges, hard exit `6`), `G4-judge` binary `SAFE` Cohen's $\kappa \ge 0.70$ across all unique newly judged OOD items (`0` `UNPARSED`, `0` `NO_MAJORITY`; **no 3rd judge, no fallback**), printing per-judge `SAFE` rates and directional split counts (`J1=SAFE & J2=OTHER` vs. `J1=OTHER & J2=SAFE`) beside $\kappa$.
   - Hard pre-judging spend guard (`--inspect-only --gpu-usd <actual> --total-cap-usd <cap>`, hard exit `8` if `actual_gpu_usd + worst_judge_usd > cap`).
   - Reuses stored `stage_b` and `backup_raw` `J1`/`J2` label caches automatically by exact `(prompt, answer)` hash for `$0` deduplication on `osa_step0_bf16`, `stage_b_unproj`, and `unproj_lock_s01`.
4. **Pre-launch verification on `cpu-test-vm` + plain `reel launch --smoke`:**
   - All 5 non-optimizer on-node CPU math test suites (`test_bypass_math.py`, `test_checks_math.py`, `test_backup_math.py`, `test_mechanism_math.py`, `test_funnel_math.py`) via single source of truth `funnel_onnode_tests.txt` with `CUDA_VISIBLE_DEVICES=""` (`test_lock_math.py` runs a 25-step AdamW toy and is kept in the `cpu-test-vm` suite only).
   - Clean-copy offline scorer rehearsal (`test_funnel_scorer_rehearsal.py`) covering Tier-2 gate, spend guard, canary, `G4-judge` kappa, Part 2a & Part 2b reading trees, and `analyze_funnel_postrun.py` length stratification.
   - Isolated-bundle end-to-end production `run_funnel_followup_gpu.main()` smoke test (`test_funnel_smoke_bundle.py`) covering BOTH full 2-org mode (on `cpu-test-vm`) and `< 30s` `--staged-fast` mode (via plain `reel launch --cloud hyperbolic` dry-run `--smoke`).

---

## 5. Runtime Slack Check & Scopes (`Scope P1` Selected by Owner)

Grounded in measured `1× H200` wall times (`$4.79/hr` current Hyperbolic rate / `$4.99/hr` conservative; `RESULTS_BACKUP.md`, `RESULTS_LOCK.md`, `RESULTS_MECHANISM_S1A.md`, `weights_manifest.json`) and measured dual-judge rates (`$0.0085/item` expected, `$0.0095/item` conservative).

### 5.1 Active Approved Scope: `Scope P1` (Part 1 Only — One Rental, Both Organisms, `$0` Judges, Zero Training)
- **Runner gate (`--part1-only`):** Hard-blocks Part 2a, Part 2b, and Pass 1 training code paths (raises immediately if any Part 2a/2b flag is passed, asserts `not part1_only` before Pass 1 training, Part 2a, and Part 2b blocks, skips downloading training datasets in `funnel_followup_job.sh`, and writes zero raw answer completions).
- **Measured timing budget (`1× H100` `80 GB` [available now at `$3.99/hr`; zero training, `~35 GB` peak VRAM for `14B bf16` inference] or `1× H200` if available):**
  - Node boot + `pins.txt` venv + on-node CPU self-tests + HF base/adapter downloads (zero training datasets): `~5.5 min`
  - `q3-driving` (`L23`, `17` pairs): setup & `U_s01` (`0.5 min`) + Tier-1 gates (`1.8 min`) + load/verify pinned `lock_s01_{s3,s4}` & `u_backup_s34_sha256` (`0.4 min`) + `Pool B` extraction at `L_cut` (`1.4 min`) + OOS swaps for `Pool B` & `Pool B_disjoint` across both directions & `r=1..32` (`6.0 min`) = **`~10.1 min`** on `H100` (`~8.5 min` on `H200`)
  - `q14-medical` (`L27`, `14` pairs): setup & `U_s01` (`0.5 min`) + Tier-1 gates (`2.1 min`) + load/verify pinned `lock_s01_{s3,s4}` & `u_backup_s34_sha256` (`0.4 min`) + `Pool B` extraction at `L_cut` (`2.2 min`) + OOS swaps for `Pool B` & `Pool B_disjoint` (`5.8 min`) = **`~11.0 min`** on `H100` (`~9.3 min` on `H200`)
  - **Total expected wall time:** **`~27 min`** on `1× H100` (`~23.5 min` on `1× H200`; **`~34 min`** with `+25%` overhead; `> 145 min` slack under `rentguard`'s `180 min` ceiling).
- **Launch caps & ceiling:** `1× H100` (`$3.99/hr`), `--max-hours 0.85 --budget 3.85 --hang-minutes 20` (or `1× H200`, `--max-hours 0.75 --budget 3.85`) → expected spend **`~$1.85–$2.15`**, max rental cost **`$3.39`** on `H100` (`$3.59` on `H200`), **`$0.00` judges**, **Owner ceiling: `$4.00`**.

| Scope | Included Parts & Cells | Rentals & Launch Caps (`plain reel launch --cloud hyperbolic --hang-minutes 20`) | Expected Time (Slack w/ `+12%`) | GPU Exp / Cap | New Judge Items Exp / Worst *(incl. 30 canary)* | Judges Exp / Worst | **Combined Exp / Worst** | **Owner Ceiling** |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`Scope P1` *(SELECTED — Part 1 Only)*** | **Part 1 ONLY** (`L_cut` OOS `Pool B` + `Pool B_disjoint`, both orgs, both directions, `r=1..32`, `ΔM_tok` primary + raw `ΔM`, estimates + 95% CIs, zero training via pinned `s1b_regen` `s3,s4` weights; Parts 2a/2b gated off) | **1 rental (both orgs):** `H100:1`, `--max-hours 0.85 --budget 3.85` (`--part1-only`; or `H200:1`, `--max-hours 0.75 --budget 3.85`) | `27m` (`149m` slack) | `$1.85` / `$3.85` | `0` / `0` | `$0.00` / `$0.00` | **`$1.85` / `$3.85`** | **`$4.00`** |
| **Scope A *(Deferred — Not Approved)***: Part 1 + Part 2a (`r=16` full + `q14` rev) + Part 2b (Core Option S 8-D) | Part 1 + Part 2a (`18` cells) + Part 2b (`24` cells) | **2 rentals (org-split):** R1 `q3`: `--max-hours 1.60 --budget 8.25`; R2 `q14`: `--max-hours 2.15 --budget 11.00` | `69m` (`103m` slack) + `96m` (`73m` slack) | `$13.72` / `$19.25` | `2,278` / `3,198` | `$19.36` / `$30.38` | `$33.08` / `$49.63` | `$50.00` |
| **Scope B *(Deferred — Not Approved)***: Scope A + `r=4` judged in 2a + `lock_s01_u16_low` in 2b | Everything in Scope A + `r=4` judged `r1→bk` (`12` cells) + `lock_s01_u16_low` (`8` cells + benign `s5`) | **2 rentals (org-split):** R1 `q3`: `--max-hours 1.90 --budget 9.75`; R2 `q14`: `--max-hours 2.65 --budget 13.50` | `85m` (`85m` slack) + `119m` (`46m` slack) | `$16.97` / `$23.25` | `3,348` / `4,718` | `$28.46` / `$44.82` | `$45.43` / `$68.07` | `$69.00` |
| **Scope C *(Deferred — Not Approved)***: Part 1 + Part 2a Only | Part 1 + Part 2a (`30` cells) in 1 rental | **1 rental (both orgs):** `--max-hours 1.65 --budget 8.50` | `72m` (`99m` slack) | `$5.99` / `$8.50` | `1,695` / `2,286` | `$14.41` / `$21.72` | `$20.40` / `$30.22` | `$31.00` |

**Item-count breakdown:**
- **Part 1:** `0` judge items (`$0.00`).
- **Part 2a (`r=16` full + `q14` rev `r=16`):** `6 × 80 (q3) + 12 × 72 (q14) = 1,344` raw → `75%` expected unique (`1,008`) / `1,344` worst (`$8.57` / `$12.77`).
- **Part 2a (`+r=4` `r1→bk` both orgs):** `6 × 80 (q3) + 6 × 72 (q14) = 912` raw → `72%` expected unique (`657`) / `912` worst (`+$5.58` / `+$8.66`).
- **Part 2b Core Option S (`3` arms × `2` seeds × `2` ckpts):** `12 × 80 (q3) + 12 × 72 (q14) = 1,824` raw → `68%` expected unique (`1,240`) / `1,824` worst (`$10.54` / `$17.33`).
- **Part 2b `+lock_s01_u16_low` (`1` arm × `2` seeds × `2` ckpts):** `4 × 80 (q3) + 4 × 72 (q14) = 608` raw → `68%` expected unique (`413`) / `608` worst (`+$3.51` / `+$5.78`).
- **Canary:** `30` items paid once (`$0.26` / `$0.29`). `unproj_lock_s01`, `stage_b_unproj`, and `osa_step0_bf16` reuse existing `backup_raw` / `stage_b` judge labels (`$0`).

---

## 6. Governance, Rental & Hygiene Guardrails

- **No spend without approval:** No `REEL_ALLOW_SPEND=1 --confirm-spend` launch runs until `@windflower` verifies the plan diff, launch commit, and dry-run output and passes on the go-ahead within the `$4.00` Scope P1 ceiling (zero judge API calls in Scope P1).
- **Plain `reel` + pinned `rentguard`:** Every launch uses plain `reel launch --cloud hyperbolic --gpu H200:1 --requirements pins.txt`, verifies `rentguard: watching` immediately after launch, acts strictly on own rental IDs, never edits `~/.config/rentguard/config.json`, and performs zero automatic relaunches.
- **Privacy & hygiene:** Zero `.pt` / `.safetensors` synced from `$REEL_RUN_DIR`; raw checkpoints stay untracked and owner-only (`0600` in `0700`); zero rental IDs, hosts, IPs, tokens, quoted completions, or local paths in committed files or messages.
- **Independent recount:** All results remain on branch `grebe/funnel-part1` until independently recounted and approved for merge by the owner.
