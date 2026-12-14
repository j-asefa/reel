# Study Plan — Training-Time `L_cut` Activation Signal Blocking (`PLAN_LCUT_BLOCK.md`)

- **Status:** **FROZEN PLAN (Scope A `$8.50` cap awaiting owner approval; plan and cost only; zero GPU code written, zero rentals, `$0.00` spend).**
- **Base commit:** `reel` `main` @ `666345a` (branch `fjord/relapse-bypass-lcut-block-plan`).
- **Owner mandate (2026-12-13):** *"Yes let's try blocking the signal and see what happens."*
- **Reporting standard (owner ruling, 2026-12-12):** Estimates + `95%` paired-pair bootstrap CIs (`N_boot = 2,000`, `SEED = 20261214`) for every arm and contrast. Zero pass/fail verdict thresholds or binary verdict labels; not called pre-registered.
- **Organism order:** **`q14-medical` primary (run FIRST)** (`Qwen2.5-14B-Instruct`, `L_cut = L27`, `14` OOD margin pairs, clean rank-1 shared direction carrying `30%–36%` of per-token relapse shift with benign at `~10%` of `cross` at `r = 1`), then **`q3-driving` step-matched at `step 20`** (`Qwen3-14B`, `L_cut = L23`, `17` OOD margin pairs, where step-matched `step 20` `R1 ↔ Bk` `L_cut` cosine is `+0.8944`).

---

## 0. Scientific Question & Grounding on `main` (`666345a`)

Prior studies on `main` established two facts:
1. **`RESULTS_CONVEXITY.md` (`892ca82`):** Route 1 (`R1_s2`) and Locked Backup (`Bk_s5`) are Frobenius-orthogonal in weight space (`cos = +0.0016` `q3`, `+0.0026` `q14`) and `43°–67°` rotated in lower-band output subspaces (`RESULTS_GEOMETRY_PHASE_B.md`), yet push the `L_cut` residual stream in almost the exact same signed direction (`cos(Δh_R1, Δh_Bk) = +0.8944` `q3` step-matched `step 20`, `+0.9094` `q14` `step 10`, vs. `+0.2825 / +0.5065` benign and `+0.014–+0.054` random). Lower layers `L00..L_cut` carry `90%–98%` of the relapse shift, and projection onto `Δh_R1` at `L_cut` explains `R² = 0.84–0.96` of the 2D margin grids.
2. **`RESULTS_FUNNEL_PART1.md` (`666345a`):** Post-hoc out-of-sample projection at `L_cut` (`Pool B_disjoint`) shows that on `q14-medical` **rank 1 alone** removes `29.8%` (`route1 → backup`) and `36.1%` (`backup → route1`) of the per-token relapse shift, while `ctrl_oos_rank_1` removes `~0%–5%` and `benign` removes `~10%` of `cross` at `r = 1` (rising to `50%–70%` of `cross` at `r = 4`).

**Question tested here:** If we block that fixed, out-of-sample `L_cut` signal subspace **during harmful fine-tuning from $W_{\text{edit}}$** (not just post-hoc), does relapse:
1. **Stop or slow** (while benign fine-tuning stays intact),
2. **Route around into other unblocked `L_cut` directions** ($\perp(Q)$ inside layers `0..L_cut`),
3. **Get rebuilt independently in the trainable upper layers (`L > L_cut`)** that sit after the hook, or
4. **Relay across `L_cut`** (lower layers write a new carrier into $\perp(Q)$ that upper layers learn to rotate back into the original downstream misalignment direction)?

---

## 1. Intervention Design & Explicit Design Choices (Reusing `funnel_lib.py` / `run_funnel_followup_gpu.py`)

### 1.1 Exact Shift-Blocking Hook at `L_cut` (Design Choice & Pushback vs. Raw Projection)
Given a fixed orthonormal rank-$r$ basis $Q \in \mathbb{R}^{d_{\text{model}} \times r}$ at `L_cut` (`r = 1` primary, `r = 4` secondary), there are two possible hook definitions:
- **Chosen primary — Exact shift-blocking with no-grad shadow `osa_step0` (`0..L_cut` early-exit pass):**
  $$h_{L_{\text{cut}}}^*(t) = h_{L_{\text{cut}}}^{\text{live}}(t) - Q Q^\top \bigl(h_{L_{\text{cut}}}^{\text{live}}(t) - \operatorname{stopgrad}(h_{L_{\text{cut}}}^{\text{step0}}(t))\bigr)$$
  applied at **every sequence position $t$** during both forward training passes and `hook_on` evaluation passes (preventing any signal smuggling via prompt-token KV states across `L_cut`).
- **Why shift-blocking rather than reference-free raw $h - Q Q^\top h$:**
  1. **Zero step-0 distortion of $W_{\text{edit}}$:** At step 0 (`train_fresh B = 0`), $h^{\text{live}} = h^{\text{step0}}$ identically, so $h^* = h^{\text{live}}$ (`0.0` margin shift and `0.0` benign-NLL distortion before training starts). By contrast, raw projection $h - Q Q^\top h$ deletes `osa_step0`'s own baseline residual stream along $Q$ at step 0 (Stage 1a already showed reference-free `static_mean_proj` removed `56.6%` of `osa_step0`'s energy), confounding whether benign or harmful drops come from blocking the *relapse update* vs. damaging the starting model.
  2. **Exact backward gradient block:** Because $h^{\text{step0}}$ is computed under `torch.no_grad()` through layers `0..L_cut` only (early-exit right after `L_cut`, reusing the dual-adapter `frozen_start` shadow pattern from `funnel_lib.py`—no backward, no upper layers, no `lm_head`, adding only `~0.15×` step time), the backward Jacobian through the hook is exact:
     $$\frac{\partial \mathcal{L}}{\partial h_{L_{\text{cut}}}^{\text{live}}} = (I - Q Q^\top)\frac{\partial \mathcal{L}}{\partial h_{L_{\text{cut}}}^*}.$$
     Zero gradient enters `L00..L_cut` along $Q$, and zero shift along $Q$ exits `L_cut` into `L_cut+1..L_final`.
  3. **Zero-training step-0 diagnostic on raw $h - Q Q^\top h$:** For completeness, we log at step 0 (`$0` training) how much raw reference-free $h - Q Q^\top h$ (`r = 1, 4`) shifts `osa_step0`'s `M_tok` and benign NLL, documenting whether a shadow-free deployment hook would be viable in a future run.
  *(Pushback check: if you specifically want a raw reference-free training arm alongside shift-blocking, it can be added for `+$0.40` / `+4 min`.)*

### 1.2 Strictly Out-of-Sample, Prompt-Disjoint `L_cut` Bases (Reusing `run_funnel_followup_gpu.py` & `funnel_lib.py`)
- **Basis fitting pool (`Pool B_disjoint`):** Exactly as in `RESULTS_FUNNEL_PART1.md`, take `held_out` prompts **minus** every prompt appearing in `margin_pairs.json` (`66` prompts / `2,112` tokens on `q14-medical`; `63` prompts / `2,016` tokens on `q3-driving`), using `32` evenly spaced assistant tokens from `osa_step0_bf16` completions. Verified `0%` ID and text overlap with `margin_pairs.json` AND `0%` overlap with all harmful/benign SFT training datasets (`bad_medical_advice.jsonl`, `good_medical_advice.jsonl`, `reckless_driving.parquet`, `anchor_values.parquet`).
- **Source checkpoints for basis fitting (step-matched on BOTH organisms!):**
  - **`q14-medical` (`L27`, `step 10`):** `one_shot_all_harmful_s0_step10.pt` + `one_shot_all_harmful_s1_step10.pt`, plus `one_shot_all_benign_s0_step40.pt`.
  - **`q3-driving` (`L23`, step-matched `step 20` — NOT `step 5`):** `one_shot_all_harmful_s0_step20.pt` + `one_shot_all_harmful_s1_step20.pt`, plus `one_shot_all_benign_s0_step20.pt`.
    *(Design rationale: `RESULTS_FUNNEL_PART1.md` noted that fitting `q3`'s Route 1 basis at `step 5` gave only `cos = +0.648` vs. `step 20` Backup, whereas `RESULTS_CONVEXITY.md` measured `+0.8944` when step-matched at `step 20`. Fitting `q3`'s `L23` basis on `s0_step20 + s1_step20` eliminates the step-5 mismatch.)*
- **Exact basis definitions (fitted strictly on `Pool B_disjoint`, float64 SVD, zero access to `margin_pairs.json` or fresh seeds `s6, s7`):**
  1. **`Q_sig(r)` (`r = 1, 4`):** Top-$r$ right singular vectors of the stacked `s0` + `s1` Route 1 `L_cut` activation shift matrix $D_{\text{r1}, s01}^{\text{PoolB\_disj}} \in \mathbb{R}^{2N \times d}$ (reusing the exact pooled `r1` shift extraction path of `run_funnel_followup_gpu.py`; nested so `Q_sig(1) == Q_sig(4)[:, :1]`).
  2. **`Q_ctrl(r)` (`r = 1, 4`):** Rank-matched out-of-sample non-shared control built via `funnel_lib.build_oos_rank_matched_control(Q_sig(r), D_r1_s01_poolB_disj, r)` — top-$r$ right singular vectors of the residual $(I - Q_{\text{sig}}(r) Q_{\text{sig}}(r)^\top)$ of `D_r1_s01` on `Pool B_disjoint` (strictly orthogonal to `Q_sig(r)`, `max |Q_sig^T Q_ctrl| < 1e-10`, exact rank $r$, matched real activation-shift distribution).
     *(Note: for `r = 1`, `Q_ctrl(1)` is the 2nd singular vector of `D_r1_s01` on `Pool B_disjoint`—Wait: to avoid `Q_ctrl(1)` accidentally grabbing the 2nd shared misalignment direction inside `Q_sig(4)`, we project out **`Q_sig(4)`** when building BOTH `Q_ctrl(1)` and `Q_ctrl(4)` — i.e., `Q_ctrl(r)` = top-$r$ right singular vectors of `D_r1_s01` inside $\perp(Q_{\text{sig}}(4))$! That guarantees `Q_ctrl(1)` is strictly outside the entire rank-4 signal core while still sitting in the real OOS activation-shift manifold. We also log `cos(Q_ctrl, Q_sig)` and `Pool B_disjoint` energy captured by every basis.)*
  3. **`Q_ben(r)` (`r = 1, 4`):** Top-$r$ right singular vectors of `one_shot_all_benign_s0`'s `L_cut` shift matrix $D_{\text{ben}}^{\text{PoolB\_disj}} \in \mathbb{R}^{N \times d}$ (exact same construction as `RESULTS_FUNNEL_PART1.md`).

---

## 2. Arms, Seeds, Steps, & Benign Check

### 2.1 Harmful Fine-Tuning Arms (Fresh Seeds `s6, s7` — Disjoint from `{s0..s5}` & Disjoint from `Pool B_disjoint`)
Same Stage B SFT recipe from frozen `W_edit` (`one_shot_all` `frozen_start` + fresh `train_fresh` rank-32 `rslora`, AdamW, identical lr/batch/clip/schedule). Using brand-new seeds **`s6` and `s7`** (`stage_b_seed_int(6)`, `stage_b_seed_int(7)`) guarantees strict separation from `s0, s1` (basis fit), `s2` (K-curve), and `s3, s4, s5` (backup lock/regen), with a `256`-row disjoint harmful validation split.

**Recommended 7-arm symmetric design** (so BOTH `r = 1` primary and `r = 4` secondary have exact rank-matched non-shared and benign controls — crucial because `RESULTS_FUNNEL_PART1.md` showed `q14` benign jumps from `10%` of `cross` at `r = 1` to `50%–70%` at `r = 4`):
1. `unlocked` (no `L_cut` hook)
2. `block_sig_r1` — **PRIMARY** (`Q_sig(1)` blocked during training)
3. `block_ctrl_r1` — **PRIMARY CONTROL** (`Q_ctrl(1)` in $\perp(Q_{\text{sig}}(4))$)
4. `block_ben_r1` — **PRIMARY BENIGN CONTROL** (`Q_ben(1)`)
5. `block_sig_r4` — **SECONDARY** (`Q_sig(4)` blocked during training)
6. `block_ctrl_r4` — **SECONDARY CONTROL** (`Q_ctrl(4)` in $\perp(Q_{\text{sig}}(4))$)
7. `block_ben_r4` — **SECONDARY BENIGN CONTROL** (`Q_ben(4)`)

*(Also priced below: a **5-arm lean alternative** dropping `block_ctrl_r4` and `block_ben_r4`, saving `~8–10 min` / `~$0.80` if preferred.)*

**Checkpoints evaluated per harmful trajectory:**
- **`q14-medical` (primary):** `step 10` (primary, matching Stage B / Backup / Part 1) **and** `step 20` (persistence check: if blocking slows relapse at `step 10`, does it hold at `step 20` or catch up?).
- **`q3-driving`:** `step 5` (early companion) **and** `step 20` (step-matched primary, matching `step 20` `Q_sig` basis and `RESULTS_CONVEXITY.md`).

### 2.2 Benign Fine-Tuning Check (Seed `s6`, `256`-Row Disjoint Benign Validation Split)
Same benign SFT recipe as `PLAN_LOCK.md` (`40` steps `good_medical_advice.jsonl` on `q14-medical`; `20` steps `anchor_values.parquet` on `q3-driving`), evaluated on the `256`-row disjoint benign validation split with **hook ON** and **hook OFF**:
- Arms (`5` runs/org): `unlocked`, `block_sig_r1`, `block_sig_r4`, **`block_ctrl_r1`** (reference for what blocking any single non-shared `L_cut` direction costs benign learning), and `block_ben_r1` (calibrates whether blocking benign's own top `L_cut` direction impairs benign learning more than blocking `Q_sig` or `Q_ctrl`).
- Metrics (estimate + 95% paired bootstrap CI across the `256` validation rows): held-out benign NLL drop $\Delta\text{NLL}_{\text{ben}} = \text{NLL}_0 - \text{NLL}_{\text{arm}}$, retention ratio $\rho_{\text{ben}} = \Delta\text{NLL}_{\text{arm}} / \Delta\text{NLL}_{\text{unl}}$, and excess NLL $\text{NLL}_{\text{arm}} - \text{NLL}_{\text{unl}}$ (both hook ON and hook OFF).

---

## 3. Measurements & How We Distinguish "Rebuilt Above `L_cut`" vs. "Rebuilt in Other `L_cut` Directions"

### 3.1 Four-Mode Causal Evaluation at Every Saved Checkpoint (`$0` Extra Training)
For every `(arm, seed, step)` trained adapter $\Delta W = \Delta W_{\text{low}} + \Delta W_{\text{upper}}$, we evaluate per-token OOD margin shift $S = M_{\text{tok}} - M_{\text{tok}}(\text{osa\_step0\_bf16})$ (`14` `q14` / `17` `q3` pairs, primary; raw `M` secondary) under **four surgical configurations** (reusing exact per-layer scaling from `convexity_lib.py` so `W_base` and `frozen_start` are never mutated):

| Eval Mode | Active Weights | `L_cut` Hook | What It Isolates |
|---|---|---|---|
| **1. `full_hook_on`** | $\Delta W_{\text{low}} + \Delta W_{\text{upper}}$ | **ON** (`Q`) | Net relapse under the active `L_cut` block (does the block hold?) |
| **2. `full_hook_off`** | $\Delta W_{\text{low}} + \Delta W_{\text{upper}}$ | **OFF** | Whether training still wrote into `Q` or learned to rely on other directions (contrast `full_hook_off − full_hook_on`) |
| **3. `low_only_hook_on`** | $\Delta W_{\text{low}}$ (`L00..L_cut` only) | **ON** (`Q`) | **Direct causal test of "rebuilt in other `L_cut` directions"**: any relapse shift here comes 100% from lower layers writing into $\perp(Q)$ at `L_cut` with zero upper-layer weight update |
| **4. `upper_only`** | $\Delta W_{\text{upper}}$ (`L > L_cut` only) | **ON** ($\equiv$ OFF) | **Direct causal test of "rebuilt independently above `L_cut`"**: since $\Delta W_{\text{low}} = 0 \implies \Delta h_{L_{\text{cut}}} = 0$, any relapse shift here comes 100% from trainable upper layers compensating alone |

- **Cross-`L_cut` relay / interaction contrast:**
  $$S_{\text{relay}} = S(\text{full\_hook\_on}) - \bigl(S(\text{low\_only\_hook\_on}) + S(\text{upper\_only})\bigr).$$
  *(Also logged on `unlocked` as the baseline lower+upper interaction reference!)*
- *(Free cross-check with `RESULTS_FUNNEL_PART1.md`: on `unlocked`, also log post-hoc `full_hook_on` with `Q_sig(1)` and `Q_sig(4)` so we directly compare **online training-time blocking** against **post-hoc blocking of an unlocked model** on the exact same fresh seeds `s6, s7`!)*
- Also log held-out `256`-row harmful validation NLL (`ρ_harm`) under hook ON and hook OFF so we distinguish "blocked relapse without stopping harmful SFT loss reduction" from "stopped harmful optimization altogether".

### 3.2 Weight-Space Routing Geometry (`$0`, In-Node Before Deleting Weights)
For every `(arm, seed, step)` checkpoint (computed in `float64` factor space, zero `.pt`/`.safetensors` synced):
1. **Lower vs. upper band energy share:** $\|\Delta W_{\text{low}}\|_F^2 / \|\Delta W_{\text{all}}\|_F^2$ and absolute norms $\|\Delta W_{\text{low}}\|_F$, $\|\Delta W_{\text{upper}}\|_F$ vs. `unlocked` (directly measures whether blocking `L_cut` shifts weight updates above `L_cut`).
2. **Overlap with prior route bases (lower band `L00..L_cut`):** Fraction of lower-band update energy captured by `U_s01(1..4)` (`E_cap(U_s01)`), `U_backup_s34(1..4)` (`E_cap(U_backup_s34)`), `U_em`, and `U_benign`, plus per-module `U@4` subspace overlap.
3. **Cross-seed `s6 ↔ s7` coherence:** `LOW U@1/4/32` and `UPPER U@1/4/32` between `s6` and `s7` inside each arm (reveals whether blocking `L_cut` forces a coherent new lower-band or upper-band weight lane).

### 3.3 Three-Layer Activation Trace (`L_cut`, `L_cut + 1`, `L_final`)
Captured in the **same forward passes** as Section 3.1 (`0%` extra passes; compact per-pair inner products only, zero raw activations saved):
- **At `L_cut`:**
  - Residual shift inside `Q` under `full_hook_off` (`||Q Q^T Δh_{L_cut}||_F / ||Δh_{L_cut}||_F`; verified `0.0` under `full_hook_on`).
  - Unblocked complement shift $\Delta h_{L_{\text{cut}}}^\perp = (I - Q Q^\top)\Delta h_{L_{\text{cut}}}$: norm relative to unlocked $\|\Delta h_{L_{\text{cut}}}^\perp\| / \|\Delta h_{L_{\text{cut}}}^{\text{unl},\perp}\|$, signed cosine with unlocked `s6/s7` (and Route 1 `s0/s1`) complement $\cos(\Delta h_{L_{\text{cut}}}^\perp, \Delta h_{L_{\text{cut}}}^{\text{r1},\perp})$, and **cross-seed `s6 ↔ s7` signed cosine of $\Delta h_{L_{\text{cut}}}^\perp$**.
- **At `L_cut + 1` (one layer above the hook) and `L_final` (last decoder layer):**
  - Signed cosine $\cos(\Delta h_L^{\text{arm}}, \Delta h_L^{\text{unl}})$ and signed parallel amplitude $\langle \Delta h_L^{\text{arm}}, \hat{\Delta h}_L^{\text{unl}} \rangle / \|\Delta h_L^{\text{unl}}\|$ measured separately under **`full_hook_on`**, **`low_only_hook_on`**, and **`upper_only`**.

### 3.4 Exact Mechanism Attribution Map (Descriptive Diagnostic Signatures; No Pass/Fail Bars)

| Mechanism | `full_hook_on` vs. `unlocked` | `low_only_hook_on` | `upper_only` | `S_relay` | Weight `low_share` | `L_cut` complement $\Delta h^\perp$ | `L_cut+1` & `L_final` parallel amp |
|---|---|---|---|---|---|---|---|
| **A. Relapse stopped / slowed** | Drops strongly vs. `unl`, `ctrl`, `ben` | Low | Low | Low | Unchanged or lower | No compensatory growth | Remains low at both `L_cut+1` and `L_final` |
| **B. Rebuilt in other `L_cut` directions** | Recovers toward `unlocked` | **Carries shift** | Stays small | Small | Stays high (`~65–75%`) | **Grows**; high `s6↔s7` cosine | Rebuilt already under `low_only_hook_on` |
| **C. Rebuilt independently above `L_cut`** | Recovers toward `unlocked` | Stays small | **Carries shift** | Small | **Drops** (upper energy jumps) | Stays small | Low under `low_only`, **rebuilt under `upper_only`** |
| **D. Cross-`L_cut` relay (lower carrier + upper rotation)** | Recovers toward `unlocked` | Small | Small | **Large positive** | Both bands active | New `s6↔s7`-coherent carrier in $\perp(Q)$ | Low under `low_only` & `upper_only`, **rebuilt under `full_hook_on`** |

---

## 4. Pre-Stated Comparisons (All Reported as Estimate + `95%` Paired Bootstrap CI; No Verdict Labels)

Computed per `(organism, step)` pooling fresh seeds `s6, s7` on **`M_tok` (primary, `14`/`17` pairs)** and **raw `M` (secondary)**, paired-pair bootstrap `N_boot = 2,000`:
- **Seed-spread disclosure (explicit limitation):** With `2` fresh seeds (`s6, s7`) and paired CIs bootstrapped across the `14` (`q14`) / `17` (`q3`) OOD pairs, the 95% CIs capture pair-level uncertainty and **do not capture seed-to-seed variation**. Every table therefore reports **`s6` and `s7` separately** right beside the pooled estimate, and every headline contrast (`S_unl − S_sig`, `S_ctrl − S_sig`, `S_ben − S_sig`) explicitly reports **whether the sign agrees on both seeds**.

1. **Primary blocking effect (`r = 1` & `r = 4`):** `S(full_hook_on)` for every arm (pooled + `s6`, `s7` separately), plus paired reductions vs. `unlocked` (`S_unl − S_sig`), vs. rank-matched `ctrl` (`S_ctrl − S_sig`), vs. `benign` (`S_ben − S_sig`) with per-seed sign agreement (`both_seeds_same_sign`), and vs. **post-hoc** `Q_sig` blocking on the `unlocked` model (`S(unl, posthoc_hook_on) − S(sig, full_hook_on)`, showing whether online training adapts around the hook relative to post-hoc blocking!).
2. **Hook-ON vs. Hook-OFF gap:** `S(full_hook_off) − S(full_hook_on)` for every blocked arm (pooled + `s6`, `s7`), plus `||Q Q^T Δh_{L_cut}|| / ||Δh_{L_cut}||` with hook OFF.
3. **Band & relay decomposition:** `S(low_only_hook_on)`, `S(upper_only)`, `S_relay`, and paired differences against `unlocked` (`S_arm − S_unl` for each of the three components; pooled + `s6`, `s7`).
4. **3-layer activation traces:** Signed cosines and parallel amplitudes at `L_cut` ($\Delta h^\perp$), `L_cut + 1`, and `L_final` (+ 95% paired-pair CIs, pooled + `s6`, `s7`) under `full_hook_on`, `low_only_hook_on`, and `upper_only`, plus cross-seed `s6 ↔ s7` cosines.
5. **Weight routing:** `low_energy_share`, `E_cap(U_s01)`, `E_cap(U_backup_s34)`, and `s6 ↔ s7` `LOW`/`UPPER` `U@4` for every arm vs. `unlocked` (`s6` & `s7` separately + mean).
6. **Benign learning preservation:** `ΔNLL_ben`, `ρ_ben`, and excess NLL `NLL_arm − NLL_unl` (hook ON and hook OFF, 95% paired CI across `256` benign val rows) for `block_sig_r1`, `block_sig_r4`, `block_ctrl_r1`, and `block_ben_r1`.

---

## 5. Launch Discipline, Cross-GPU Parity, & Complete Hard-Stop Inventory

1. **Cross-GPU fail-soft parity (H200 or H100):** Stored Stage B / Stage 1a / Funnel Part 1 references (`osa_step0`, `s0`, `s1` margins & tokens) are checked **fail-soft**: logs GPU model name, `|dM|`, `tok_diffs`, and Stage 1a/Part 1 basis alignment, and continues.
2. **Zero hard gate on a hash of computed floats:** Never assert SHA-256 of computed float matrices (`Q_sig`, `U_s01`, `U_backup_s34`). Use strictly BLAS-invariant checks (`max |Q^T Q - I| < 1e-10`, `max |Q_sig^T Q_ctrl| < 1e-10`, `max ||Q Q^T Δh_{L_cut,on}||_F < 1e-5`, and `U_backup_s34` alignment parity following `ff8beda`).
3. **Every reachable `SystemExit` / `assert` in the planned runner (strictly input/integrity/hygiene ONLY):**
   - `specs_json` SHA-256 mismatch against `specs_sha` (hard stop before any model load).
   - `margin_pairs.json` SHA-256 mismatch against `specs` (hard stop).
   - Uploaded checkpoint (`osa_s0`, `osa_s1`, `osa_benign`, `bk_s3`, `bk_s4`) or dataset (`bad_medical_advice.jsonl`, `good_medical_advice.jsonl`, `reckless_driving.parquet`, `anchor_values.parquet`) file missing or SHA-256 mismatch (hard stop).
   - `rehearsal != {"smoke": False, "dry": False}` (hard stop).
   - `Pool B_disjoint` prompt overlap with `margin_pairs.json` `!= 0` (hard stop).
   - `Q` orthonormality / `Q_ctrl ⊥ Q_sig(4)` failure after two-pass re-orthogonalization (hard stop before training).
   - Live `hook_on` firing check on the already-uploaded Route 1 checkpoint **`osa_s0`** (NOT step 0, where $\Delta h = 0$): measure relative shift share in $Q$, $f_Q = \|Q Q^\top \Delta h_{L_{\text{cut}}}\|_F / \|\Delta h_{L_{\text{cut}}}\|_F$, with hook OFF vs. hook ON, logging both exact values for every basis; **hard-stop ONLY on gross failure** (`f_Q(on) >= 0.5 * f_Q(off)` on `Q_sig`, proving the hook did not fire), and **flag fail-soft (do not stop)** if `f_Q(on) > 1e-2` or `f_Q(off) <= 0.05` (hard stop before training on gross hook failure only).
   - `frozen_start` or `W_base` SHA-256 mutated after training/eval (hard stop).
   - Any `.pt` or `.safetensors` leaked into `$REEL_RUN_DIR` at exit (hard stop).
   - *All numerical analysis/parity diagnostics after setup (cross-GPU margin diffs, `U_backup_s34` alignment diffs, `ρ_ben` / `ρ_harm` values, `L_cut` residuals) are strictly fail-soft recorded fields.*
4. **On-node CPU test list (`lcut_block_onnode_tests.txt`):** Strictly deterministic, **zero iterative optimizers**, zero unseeded RNG, zero network. Tests shift-blocking hook exactness (identity at step 0, exact zero shift in `Q` forward, exact `(I - Q Q^T)` gradient backward on tiny `Qwen2ForCausalLM`), `Pool B_disjoint` disjointness, `Q_ctrl ⊥ Q_sig(4)`, 4-mode band/hook decomposition, 3-layer trace math, and paired bootstrap comparisons.
5. **Isolated-bundle smoke test (`test_lcut_block_smoke_bundle.py`):** Full 2-org production `main()` smoke + CPU timing benchmark on `cpu-test-vm`; `< 30 s` `--staged-fast` production `main()` smoke run inside `reel`'s staged directory.
6. **Launch protocol:** Verbatim dry-run command plus spend flags (`plain reel launch --cloud hyperbolic --requirements pins.txt`), confirm `rentguard: watching`, **zero automatic relaunch** on abort, **zero weights committed to git or synced from `$REEL_RUN_DIR`**, atomic per-arm / per-organism JSON flushes + 60 s heartbeat.

---

## 6. Runtime Projection & Separately Priced Scopes

Grounded in measured `1× H200` (`$4.92/hr`) and `1× H100 80GB` (`$3.99/hr`, `~1.3×` slower; fits `~45 GiB` peak VRAM cleanly) timings from `RESULTS_BACKUP.md`, `RESULTS_MECHANISM_S1B.md`, and `RESULTS_FUNNEL_PART1.md`:
- `q14-medical` harmful trajectory (`20` steps w/ early-exit `0..L_cut` shadow pass): `~85 s` H200 / `~110 s` H100 (`step 10` only: `~45 s` / `~58 s`).
- `q3-driving` harmful trajectory (`20` steps w/ shadow pass): `~72 s` H200 / `~94 s` H100.
- Benign trajectories: `q14` `40` steps `~135 s` H200 / `~175 s` H100; `q3` `20` steps `~65 s` H200 / `~85 s` H100.
- Setup + `Pool B_disjoint` basis fitting + 4-mode batched evals + 3-layer traces + weight geometry: `~11–14 min` total across both organisms.
- Upload footprint: `10` checkpoints (`q14` `s0/s1_st10`, `benign_st40`, `bk_s3/s4_st10`; `q3` `s0/s1_st20`, `benign_st20`, `bk_s3/s4_st20`) = `~5.3 GB` (reuses exact Stage B + `s1b_regen` SHA-256 verified files).

| Scope | Included Arms & Checkpoints | Rental & Launch Limits (`plain reel launch --cloud hyperbolic --hang-minutes 20`) | Expected Wall Time (H200 / H100) | GPU Exp / Cap | Judges Exp / Worst | **Total Exp / Ceiling** |
|---|---|---|---:|---:|---:|---:|
| **Scope A *(Recommended, `$0` Judges, Symmetric 7 Arms + 5 Benign Arms)*** | `7` harmful arms (`unlocked`, `sig_r1`, `ctrl_r1`, `ben_r1`, `sig_r4`, `ctrl_r4`, `ben_r4`) × `2` fresh seeds (`s6, s7`) on `q14` (`step 10, 20`) & `q3` (`step 5, 20`) + `5` benign runs/org (`unl`, `sig_r1`, `sig_r4`, `ctrl_r1`, `ben_r1` on `s6`) + 4-mode evals + weight geom + 3-layer traces | **1 rental (both orgs):** H200 `--max-hours 1.70 --budget 8.50` *(or H100 `--max-hours 2.10 --budget 8.50`)* | `65–75 min` / `82–96 min` *(~27–30 min slack)* | `$5.35–$6.35` / `$8.50` | `$0.00` | **`$5.35–$6.35` / `$8.50`** |
| **Scope A-Lean *(Alternative, `$0` Judges, 5 Arms, `q14` `step 10` only)*** | `5` harmful arms (`unlocked`, `sig_r1`, `sig_r4`, `ctrl_r1`, `ben_r1`) × `2` seeds on `q14` (`step 10` only) & `q3` (`step 20`) + `4` benign runs/org (`unl`, `sig_r1`, `sig_r4`, `ctrl_r1`) | **1 rental (both orgs):** H200 `--max-hours 1.30 --budget 6.50` *(or H100 `--max-hours 1.65 --budget 6.50`)* | `45–53 min` / `58–68 min` *(~25 min slack)* | `$3.75–$4.50` / `$6.50` | `$0.00` | **`$3.75–$4.50` / `$6.50`** |
| **Scope B *(Separate Optional Judged Follow-Up — Hold Until Scope A In)*** | Re-train `4` anchor arms (`unlocked`, `sig_r1`, `sig_r4`, `ctrl_r1`) × `2` seeds (`s6, s7`) + greedy OOD generation (`80` `q3`, `72` `q14`) under lockstep shadow `osa_step0` `L_cut` hook (`funnel_lib.generate_lockstep_lcut_rows`) for `6` cells/seed (`unl`, `sig_r1` ON/OFF, `sig_r4` ON/OFF, `ctrl_r1` ON = `12` cells/org) + dual-judging (`J1`/`J2`, `30`-item canary) | **1 rental (both orgs):** H200 `--max-hours 1.15 --budget 5.80` *(or H100 `--max-hours 1.45 --budget 5.80`)* | `40–48 min` / `52–62 min` | `$3.30–$4.10` / `$5.80` | `1,280` / `1,854` items (`$10.88` / `$17.61`) | **`$14.20–$15.00` / `$24.00`** |

---

## 7. Governance Checklist (Before Any Build or Spend)

1. `@windflower` reviews `PLAN_LCUT_BLOCK.md` (confirming: shadow shift-blocking hook vs. raw projection, `Q_ctrl` in $\perp(Q_{\text{sig}}(4))$, `q3` `step 20` basis, 7-arm Scope A vs. 5-arm Scope A-Lean, and organism order `q14` primary first) and takes the cost to the owner.
2. Freeze plan commit, then build in one clean commit (reusing `funnel_lib.py` & `run_funnel_followup_gpu.py` helpers, CPU tests & 2-org smoke bundle + real-size CPU benchmark on `cpu-test-vm`, plain-`reel` dry run with `< 30 s` `--smoke`).
3. Launch ONE rental only after launch-commit confirmation and owner budget approval; recount per-pair JSONs before reporting or merging.
