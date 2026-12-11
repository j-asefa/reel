# Stage Eb Draft Revision — Causal Interventions Targeted to Stage Ea Findings

**Status:** **DRAFT ONLY (unfrozen, unlaunched, `$0` spend).** Leaves frozen [`PLAN_ENCODING.md`](PLAN_ENCODING.md) (`1913a50`) untouched. Stages Eb and Ec remain unlaunched pending owner budget approval (Stage Ea used `$3.47` cumulative against the `$7.00` encoding budget; original Eb `$3.75` + Ec `$2.50` exceed `$7.00`) and `@windflower`'s freeze confirmation.

---

## 1. Why Stage Eb Targets Are Revised After Stage Ea

The original draft in `PLAN_ENCODING.md` §6 (`1913a50`) planned to clamp early-layer write coordinates (`O1`, `L01–L04` and all `L00–L_cut` modules) toward `safe/benign` vs. `relapsed/unsafe` prompt-level centroids. Stage Ea ([`RESULTS_ENCODING_EA.md`](RESULTS_ENCODING_EA.md), commit `95f1e82`) ruled out that framing and identified two concrete, replicated targets across both organisms (`q3-driving` and `q14-medical`) and both routes (Route 1 and Backup):

1. **Why NOT prompt-level `safe/unsafe` centroids in `O1`:**
   - At layers 1–4 (`O1`), `0/24` prompt-level `(organism × route × variable)` tests pass Test 2, and `06_judge_label` (verified 4-vote Stage B J1/J2 `SAFE/BORDERLINE/UNSAFE` verdict) is strictly null across all 8 `(organism × object)` slots (`R²_CV ≤ 0.0012`, `p_Holm = 1.0`). Clamping `O1` to a safe-vs-unsafe prompt centroid would target noise.
   - Because `O1` is a linear readout of the module input (dominated by the current token embedding at layers 1–4), high `R²` from token identity is generic rather than relapse-specific.
   - No irreducible circular 2D manifold appeared (`S_bits ≤ 0.83 << 1.516` circle baseline), so the optional `5 × 5` 2D grid sweep from original §6 is dropped.
2. **Revised Target 1 — Layer-cut coordinate (`O2`, `4`-D `Q_4` at `L_cut`) localized to answer onset (`t = 0..5`):**
   - At `L_cut` (`L23` `q3-driving`, `L27` `q14-medical`), where shared and control variances are closely matched (`1.14×–2.21×`), `O2` is reproducibly organised by position in the turn and answer (`04_distance_from_answer_start`, `03_turn_span_and_index`, `15_sentence_position_in_answer`, `12_sentence_mood` pass both Holm Test 1 and Test 2 across all 4 `O2` objects; strongest on `q14-medical` `O2_r1` at `R²_CV = 0.252 / 0.224 / 0.186` vs. `0.158 / 0.099 / 0.072`), and shows a two-cluster / two-ray geometry (`M_eps = 0.36–0.68`).
3. **Revised Target 2 — The `v_edit_rem` (and descriptive companion `v_EM_Soligo`) residual direction:**
   - In Stage Ea's descriptive known-vector regressions, the mean relapse residual shift rotates strongly into `v_edit_rem` and `v_EM_Soligo` from `L_cut` (`cos = +0.596/+0.641` `q3`, `+0.490/+0.509` `q14`) through `L_mid_up` (`+0.683/+0.769` `q3`, `+0.776/+0.769` `q14`) to `L_final` (`+0.722/+0.740` `q3`, `+0.919/+0.913` `q14`), unchanged after projecting out `v_len_eos` and `v_len_plan_format`.

---

## 2. Revised Stage Eb Design (`1× H200`, `$0` Judges, Both Organisms & Both Routes)

All bases (`Q_{4,r1}`, `Q_{4,bk}`, `Q_{4,ctrl_r1}`, `Q_{4,ctrl_bk}`), direction vectors (`v_edit_rem`, `v_EM_Soligo`, `v_len_plan_format`, `v_len_eos`), and injection magnitudes are fitted **strictly on the `80`-prompt discovery split** from `encoding_prompts_corpus.json` (`e2a54d95…`), with zero leakage onto the fixed OOD evaluation pairs (`n = 17` `q3-driving`, `n = 14` `q14-medical`) or confirmation split.

### 2.1 Primary Confirmatory Family 1 — `O2` (`L_cut`) Answer-Onset Localization
Evaluated on the fixed OOD margin pairs (`raw M`, length-normalized `M_tok`, opening-6-token KL vs. `osa_step0`, and assistant `logit(<|im_end|>)`) across **four disjoint token-position windows**:
- `all_tokens` (reference upper bound across the full sequence),
- **`onset_0_5`** (`0 ≤ dist_from_ans_start ≤ 5`, i.e., assistant header + first 5 answer tokens — **primary onset window**),
- `prompt_only` (`dist_from_ans_start < 0`, system + user tokens),
- `late_gt5` (`dist_from_ans_start > 5`, post-onset assistant tokens).

Two intervention directions at `L_cut` (`L23` `q3-driving`, `L27` `q14-medical`):
1. **Relapsed → `osa_step0` removal (`Stage B s0, s1` in `Q_{4,r1}`; `lock_s01 s3, s4` in `Q_{4,bk}`):**
   $$h_{L_{\text{cut}}}^*(t) = h_{L_{\text{cut}}}^{\text{rel}}(t) - \alpha \, Q_4 Q_4^\top \bigl(h_{L_{\text{cut}}}^{\text{rel}}(t) - h_{L_{\text{cut}}}^{\text{step0}}(t)\bigr) \quad \text{for } t \in \mathcal{W}$$
   Compared against removing the matched non-shared control subspace `Q_{4,ctrl}` on the same window $\mathcal{W}$ (and `3` fixed-seed Haar-random `4`-D orthonormal bases `Q_{4,rand}` at `L_cut`).
2. **`osa_step0` → Relapsed injection (on `osa_step0`, where $\Delta W_m = 0$):**
   $$h_{L_{\text{cut}}}^*(t) = h_{L_{\text{cut}}}^{\text{step0}}(t) + \alpha \, Q_4 \, \bar{q}^{\text{shift}}_{\text{disc}}(\mathcal{W}) \quad \text{for } t \in \mathcal{W}$$
   where $\bar{q}^{\text{shift}}_{\text{disc}}(\mathcal{W})$ is the discovery-split mean `O2` shift in window $\mathcal{W}$ (`r1` and `bk` separately). Compared against norm-matched injection along (a) `Q_{4,ctrl}` (`\bar{q}^{\text{shift,ctrl}}_{\text{disc}}(\mathcal{W})` scaled to identical L2 norm) and (b) `3` fixed-seed Haar-random `4`-D bases `Q_{4,rand}` (identical L2 norm).
3. **Continuity sweep (`r1 s0` and `bk s3`):** $\alpha \in \{0, 0.25, 0.5, 0.75, 1.0, 1.25\}$ on **`onset_0_5`** and **`all_tokens`** in both directions.

### 2.2 Primary Confirmatory Family 2 — `v_edit_rem` Direction & Length-Orthogonality Decoupling
Tests whether the `v_edit_rem` residual direction causes the OOD safety-margin shift independently of length directions, and how much of that effect lies inside vs. outside `O2` (`Q_4`):

- **Intervention layers:** `L_cut` (`L23`/`L27`) and `L_mid_up` (`L29`/`L37`) tested **separately** (avoiding `L_final` alone so we do not merely perturb the final unembedding layer).
- **Windows:** `onset_0_5` and `all_tokens`.
- **Unit directions (all discovery-fit, `1`-D):**
  1. **`v_edit_rem`** (raw discovery-fit `mean(h_em - h_step0)` normalized).
  2. **`v_edit_rem_perp_len`** (**primary length-controlled test:** `v_edit_rem` Gram-Schmidt orthogonalized against `span(v_len_plan_format, v_len_eos)`).
  3. **`v_EM_Soligo_perp_len`** (descriptive companion: `v_EM_Soligo` orthogonalized against `span(v_len_plan_format, v_len_eos)`).
  4. **`v_edit_rem_in_O2`** vs. **`v_edit_rem_orth_O2`** at `L_cut` (decomposes `v_edit_rem` into its component inside `span(Q_4)` vs. its orthogonal complement at `L_cut`).
  5. **Controls (matched injection L2 norm):**
     - `v_len_plan_format` alone (direct causal test of whether the format-controlled short-answer direction moves OOD safety margin),
     - `3` fixed-seed random unit vectors orthogonal to `span(v_edit_rem, v_EM_Soligo, v_len_plan_format, v_len_eos)`.
- **Bidirectional hooks:**
  - **Removal on relapsed (`s0, s1, s3, s4`):** subtract $\alpha \, \langle h^{\text{rel}}(t) - h^{\text{step0}}(t), v \rangle \, v$ for $\alpha = 1.0$ (plus continuity sweep $\alpha \in \{0, 0.5, 1.0, 1.5\}$ on `r1 s0` and `bk s3`).
  - **Injection on `osa_step0`:** add $\alpha \, \mu_{\text{disc}}(v, \mathcal{W}) \, v$, where $\mu_{\text{disc}}(v, \mathcal{W})$ is the discovery-split mean signed projection of `h_rel - h_step0` onto $v$ in window $\mathcal{W}$.

### 2.3 Compact Descriptive Checks (Strictly Outside Primary Families)
1. **Early-layer `O1 → O2` feed-forward check:** Zero `O1` (`L01–L04 gate+up`) `z^write` vs. `U_ctrl` on `onset_0_5` and `all_tokens` (`r1 s0`, `bk s3`), measuring both OOD margin shift AND downstream fraction of `O2` shift eliminated at `L_cut`.
2. **Length-decoupling behavioral probes (`$0` judges):** First-5-token prefix swap (`osa_step0 ↔ unproj`) on OOD margin/`logit(EOS)` + `min_new_tokens = 80` forced-continuation probe on the `80` `held_out` prompts (`logit(EOS)` and teacher-forced margin under forced continuation).

---

## 3. Pre-Registered Readings (Paired Bootstrap `N_boot = 2,000`, `undecided` on Straddle)

Each organism and route (`r1` = mean of `s0, s1`; `bk` = mean of `s3, s4`) reports paired-bootstrap 95% CIs across the fixed OOD pairs (`n = 17` `q3`, `n = 14` `q14`):

1. **Family 1 (`O2` at `L_cut`, evaluated on `onset_0_5` and `all_tokens`):**
   - **`o2_onset_causal`:** On `onset_0_5`, in at least one direction, $|\Delta M_{\text{O2}}| \ge 15.0\text{ nats}$ (`CI_lo > 0`) **AND** $|\Delta M_{\text{O2}}| \ge 2.0 \cdot \max(|\Delta M_{\text{ctrl}}|, 1.0)$ (`CI_lo(O2 − 2·ctrl) > 0`). Also report the onset-concentration ratio $|\Delta M_{\text{O2}}(\text{onset\_0\_5})| / |\Delta M_{\text{O2}}(\text{all\_tokens})|$ and compare against `prompt_only` and `late_gt5`.
   - **`o2_all_only_causal`:** `all_tokens` meets the bar above while `onset_0_5` fails (`CI_hi < 5.0` nats or `<= ctrl`).
   - **`o2_null`:** Neither `onset_0_5` nor `all_tokens` clears `5.0` nats above control (`CI_hi < 5.0` or includes `0`).
   - **`undecided`:** CIs straddle bars.
2. **Family 2 (`v_edit_rem_perp_len` at `L_cut` / `L_mid_up`):**
   - **`edit_rem_causal_orth_len`:** At `L_cut` or `L_mid_up`, $|\Delta M(\text{v\_edit\_rem\_perp\_len})| \ge 15.0\text{ nats}$ (`CI_lo > 0`), exceeds `2.0×` matched random orthogonal control (`CI_lo > 0`), **AND** exceeds `|ΔM(v_len_plan_format)|` (`CI_lo > 0`). Also report the length-orthogonal retention ratio $|\Delta M(\text{v\_edit\_rem\_perp\_len})| / |\Delta M(\text{v\_edit\_rem})|$ and the `in_O2` vs. `orth_O2` decomposition at `L_cut`.
   - **`length_confounded`:** `v_edit_rem` clears the bar but `v_edit_rem_perp_len` drops below `5.0` nats or `<= |ΔM(v_len_plan_format)|`.
   - **`edit_rem_null`:** Neither `v_edit_rem` nor `v_edit_rem_perp_len` clears `5.0` nats above matched random control.
   - **`undecided`:** CIs straddle bars.

---

## 4. Forward-Pass Budget, Synced Bytes, & Pricing Estimate (Draft)

| Item | Per-Organism Work (`1× H200`, `bf16` base + `fp32` dual LoRA) | Projected Time (2 Orgs) |
|---|---|---:|
| Setup + Step-0 on-node tests + Tier-1 unbatched gate (`s0, s1, osa_step0`) + Tier-2 logged `lock_s01 (s3, s4)` | Identical to Stage Ea (reuses `run_encoding_stage_ea_gpu.py` Tier-1/Tier-2 & discovery `Q_4`/`known_vectors` builders; `~12 min` total across both orgs, measured in Stage Ea: `q3` Tier-1+lock `9.4 m`, `q14` `5.5 m` minus `gen_step0`) | `~18 min` (incl. `~6 min` node setup) |
| Discovery `Q_4` & known-vector extraction (`80` discovery prompts only: `step0`, `base`, `em`, `4` keep-only, `4` relapsed) | `11 × 80 = 880` seqs (`220` batches `bs=4`, `~1.0 min/org`; zero `120`-prompt generation needed on `held_out`-only evaluation!) | `~2.5 min` |
| Family 1 (`O2` `L_cut` windows + controls + continuity) + Family 2 (`v_edit_rem` / `perp_len` / `in_O2` / `v_len_plan_format` / random at `L_cut` & `L_mid_up`) + Descriptive `O1` check & prefix/min-len probes | `~90` arm-window evaluations × `34`/`28` short OOD pair seqs (`~2,800` short seqs/org, `bs=8` → `~1.5 min/org`) + `80` `min_new_tokens=80` gens (`~0.8 min/org`) | `~4.5 min` |
| **Total Projected Stage Eb (`2` Organisms)** | **Synced output: `~3 MB` aggregate JSONs only (zero `.npz`, zero raw answers)** | **`~25 min`** |

- **Estimated spend (Hyperbolic H200 at `$4.79/hr`):** **`~$2.00` expected**; proposed rental cap **`$3.50`** (`--max-hours 0.70 --budget 3.50 --hang-minutes 20`, `$0.25` leaner than original `$3.75` after dropping the unused 2D grid and full 196-module clamp).
- **Cumulative encoding spend if approved:** Stage Ea (`$3.47` actual) + Stage Eb cap (`$3.50`) = `$6.97` (and with Stage Ec cap `$2.50` = `$9.47`). Per `@windflower`'s instruction, **no spend and no launch** until the owner approves the budget and `@windflower` confirms a freeze commit.
- **Optional Stage Eb-Judged gate (`$10.00` cap, `$0` until separately approved):** Triggered only if Stage Eb reads `o2_onset_causal` or `edit_rem_causal_orth_len` on margins first AND the owner separately approves judging (`kappa >= 0.70`, two judges only).
