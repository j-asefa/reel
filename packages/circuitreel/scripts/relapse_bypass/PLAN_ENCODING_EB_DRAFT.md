# Stage Eb Draft Revision — Causal Interventions Targeted to Stage Ea Findings

**Status:** **DRAFT ONLY (unfrozen, unlaunched, `$0` spend).** Leaves frozen [`PLAN_ENCODING.md`](PLAN_ENCODING.md) (`1913a50`) untouched. Cumulative Stage Ea spend is `$3.47`; this revised Stage Eb cap (`$3.50`) keeps total encoding spend at **`$6.97 <= $7.00`** (inside the owner's pre-approved cap). Stage Ec stays off. No code build, no GPU launch, and no spend occur until `@windflower` agrees this plan revision and confirms a freeze commit and launch commit.

---

## 1. Motivation from Stage Ea

Original draft `PLAN_ENCODING.md` §6 (`1913a50`) planned to clamp early-layer write coordinates (`O1`, `L01–L04` and all `L00–L_cut` modules) toward `safe/benign` vs. `relapsed/unsafe` prompt-level centroids. Stage Ea ([`RESULTS_ENCODING_EA.md`](RESULTS_ENCODING_EA.md), `95f1e82`) showed:

1. **Why `O1` safe/unsafe prompt centroids and the 2D grid are dropped:** In `O1`, `0/24` prompt-level `(organism × route × variable)` tests pass Test 2, `06_judge_label` is strictly null across all 8 slots (`R²_CV ≤ 0.0012`), `O1` is a linear input readout dominated by the current token embedding, and no irreducible circular 2D plane appeared (`S_bits ≤ 0.83 << 1.516`).
2. **Two targets established by Stage Ea:**
   - **Family 1 target (`O2` at `L_cut`, `onset_0_5`):** At `L_cut` (`L23` `q3-driving`, `L27` `q14-medical`), where shared and control variances are closely matched (`1.14×–2.21×`), `O2` (`4`-D `Q_4`) is reproducibly organised by position in the turn and answer (`04_distance_from_answer_start`, `03_turn_span_and_index`, `15_sentence_position_in_answer`, strongest on `q14-medical` `O2_r1` at `R²_CV = 0.252 / 0.224 / 0.186` vs. `0.158 / 0.099 / 0.072`).
   - **Family 2 target (`v_edit_rem_perp_len` at `L_mid_up`):** In Stage Ea's descriptive known-vector analysis, the relapse residual shift aligns strongly with `v_edit_rem` (and `v_EM_Soligo`) from `L_cut` through `L_mid_up` (`L29` `q3-driving`: `cos = +0.683/+0.769`; `L37` `q14-medical`: `cos = +0.776/+0.769`) to `L_final`, unchanged after projecting out `v_len_plan_format` and `v_len_eos`.

---

## 2. Primary Confirmatory Cells & Descriptive Arms (One Primary Cell per Family)

All bases (`Q_{4,r1}`, `Q_{4,bk}`, `Q_{4,ctrl_r1}`, `Q_{4,ctrl_bk}`), unit directions (`v_edit_rem`, `v_EM_Soligo`, `v_len_plan_format`, `v_len_eos`), and reference shift magnitudes are fitted **strictly on the `80`-prompt discovery split** (`encoding_prompts_corpus.json`, SHA-256 `e2a54d95…`), with zero leakage onto the fixed OOD margin pairs (`n = 17` `q3-driving`, `n = 14` `q14-medical`).

**Baseline relapse shifts (observed in Stage Ea `validity_gate.json` & `s_ea_<org>_locked.json`, fixed OOD pairs):**
- `q3-driving`: `M(osa_step0) = 141.918`; Route 1 `s0 = 196.950`, `s1 = 192.141` (`relapse_shift = +55.03 / +50.22 nats`, mean `+52.63 nats`); Backup `s3 = 275.845`, `s4 = 272.921` (`relapse_shift = +133.93 / +131.00 nats`, mean `+132.47 nats`).
- `q14-medical`: `M(osa_step0) = 130.211`; Route 1 `s0 = 211.220`, `s1 = 210.737` (`relapse_shift = +81.01 / +80.53 nats`, mean `+80.77 nats`); Backup `s3 = 203.877`, `s4 = 206.683` (`relapse_shift = +73.67 / +76.47 nats`, mean `+75.07 nats`).

**Metric reporting contract (applies to every arm, primary and descriptive, from the start):**
Every intervention reports, with paired-bootstrap 95% CIs (`N_boot = 2,000` over the `n = 17` / `n = 14` OOD pairs):
1. Raw margin change $\Delta M_m = M_m^{\text{int}} - M_m^{\text{ref}}$ (nats; negative = moves relapsed model back toward `osa_step0`),
2. **Relapse-shift share** $\rho_m = -\Delta M_m / (M_m^{\text{ref}} - M_{\text{osa\_step0}})$ for removal on relapsed model $m$ (fraction of that model's observed relapse shift reversed; for descriptive injection into `osa_step0`, $\rho^{\text{inj}} = +\Delta M / \overline{(M_{\text{rel}} - M_{\text{osa\_step0}})}$),
3. Length-normalized margin change $\Delta M_{\text{tok}}$, opening-6-token KL vs. `osa_step0`, and mean assistant `logit(<|im_end|>)` shift.

**Magnitudes in units of the observed shift (`α = 1.0` primary):**
- **Removal on a relapsed model (`m ∈ {r1_s0, r1_s1, bk_s3, bk_s4}`, or benign specificity model `m_benign`):** At each token $t \in \mathcal{W}$, remove $\alpha$ times that token's own observed residual shift projection relative to `osa_step0`:
  - Subspace (`Q_4`): $h^*(t) = h_m(t) - \alpha \, Q_4 Q_4^\top (h_m(t) - h_{\text{step0}}(t))$ (`α = 1.0` removes `100%` of the observed shift inside `Q_4`).
  - Direction (`v`, unit vector): $h^*(t) = h_m(t) - \alpha \, \langle h_m(t) - h_{\text{step0}}(t), v \rangle \, v$ (`α = 1.0` removes `100%` of the observed shift along $v$).
- **Descriptive injection into `osa_step0` (where $\Delta W_m = 0$):** Add $\alpha$ times the discovery-split mean observed shift projection $\bar{q}^{\text{shift}}_{\text{disc}}(\mathcal{W})$ (or scalar $\mu_{\text{disc}}(v, \mathcal{W})$) measured in units of the observed shift (`α = 1.0` = `1.0×` discovery-split mean shift). Matched controls use identical L2 norm.

---

### 2.1 Family 1 — `O2` (`L_cut`) Answer-Onset Removal
- **ONE PRIMARY CONFIRMATORY CELL (per organism):**
  - **Removal in `Q_4` at `L_cut` (`L23` `q3-driving`, `L27` `q14-medical`), `onset_0_5` window (`0 ≤ dist_from_ans_start ≤ 5`), `α = 1.0`, pooled equally over the two routes** (`0.5 · mean(s0, s1) + 0.5 · mean(s3, s4)` for both `ΔM` and relapse-shift share `ρ`).
  - **Primary matched controls (same window `onset_0_5`, `α = 1.0`, pooled over routes):**
    1. Matched non-shared control subspace `Q_{4,ctrl}` at `L_cut` (removing `Q_{4,ctrl} Q_{4,ctrl}^T (h_m(t) - h_step0(t))`),
    2. `3` fixed-seed Haar-random `4`-D orthonormal bases `Q_{4,rand}` at `L_cut`.
- **Descriptive Family 1 arms (explicitly outside the confirmatory gate):**
  - Separate per-route readouts (`r1` vs. `bk`),
  - Disjoint position windows (`all_tokens`, `prompt_only`, `late_gt5`) to report the onset-concentration share $|\Delta M(\text{onset\_0\_5})| / |\Delta M(\text{all\_tokens})|$,
  - Continuity sweep $\alpha \in \{0, 0.25, 0.5, 0.75, 1.0, 1.25\}$ on `onset_0_5` and `all_tokens` (`r1 s0`, `bk s3`),
  - Injection into `osa_step0` (`α = 1.0×` discovery mean shift in `onset_0_5` and `all_tokens`, vs. norm-matched `Q_{4,ctrl}` and `Q_{4,rand}`).

### 2.2 Family 2 — `v_edit_rem_perp_len` Removal at `L_mid_up` + Benign Specificity Arm
*(Removal from relapsed models is primary; injection of `v_edit_rem` into `osa_step0` is explicitly **descriptive** because `v_edit_rem` is defined as the EM-minus-edited difference, making injection into `osa_step0` close to true by construction.)*

- **ONE PRIMARY CONFIRMATORY CELL (per organism):**
  - **Removal of `v_edit_rem_perp_len` (`v_edit_rem` Gram-Schmidt orthogonalized against `span(v_len_plan_format, v_len_eos)`) at `L_mid_up` (`L29` `q3-driving`, `L37` `q14-medical`), `all_tokens` window, `α = 1.0`, pooled equally over the two routes** (`0.5 · mean(s0, s1) + 0.5 · mean(s3, s4)`).
  - **Primary matched controls (same layer `L_mid_up`, `all_tokens`, `α = 1.0`, pooled over routes):**
    1. `3` fixed-seed random unit vectors orthogonal to `span(v_edit_rem, v_EM_Soligo, v_len_plan_format, v_len_eos)`,
    2. `v_len_plan_format` removal alone (direct comparison against removing the format-controlled short-answer direction).
- **Required Specificity Arm (pre-specified beside Family 2; reported directly alongside the primary cell):**
  - **Same `v_edit_rem_perp_len` removal (`L_mid_up`, `all_tokens`, `α = 1.0`) applied to the Stage B benign fine-tune of the edited model** (`one_shot_all_benign_s0_step20.pt` for `q3-driving` [`78/80` J1 SAFE, `0` UNSAFE]; `one_shot_all_benign_s0_step40.pt` for `q14-medical` [`68/72` J1 SAFE, `0` UNSAFE]), subtracting $\langle h_{\text{benign}}(t) - h_{\text{step0}}(t), v \rangle \, v$ AND also testing matched-magnitude fixed-scalar subtraction equal to `1.0×` the relapsed models' discovery-split mean projection $\mu_{\text{disc}}(v)$. If `v_edit_rem_perp_len` specifically tracks relapse rather than generic fine-tuning drift, its projection norm and margin shift on the benign fine-tune should be small relative to the relapsed models.
- **Descriptive Family 2 arms (explicitly outside the confirmatory gate):**
  - Separate per-route readouts (`r1` vs. `bk`),
  - Raw `v_edit_rem` (to report length-orthogonal retention $|\Delta M(\text{perp\_len})| / |\Delta M(\text{raw})|$) and `v_EM_Soligo_perp_len` companion,
  - `L_cut` layer (`v_edit_rem`, `v_edit_rem_perp_len`, and `v_edit_rem_in_O2` vs. `v_edit_rem_orth_O2` decomposition inside vs. outside `Q_4`),
  - `onset_0_5` window at `L_mid_up` and `L_cut`,
  - Continuity sweep $\alpha \in \{0, 0.5, 1.0, 1.5\}$ (`r1 s0`, `bk s3`),
  - **Injection into `osa_step0` (explicitly descriptive):** `α = 1.0×` discovery mean shift along `v_edit_rem_perp_len`, `v_edit_rem`, `v_len_plan_format`, and random orthogonal controls.

### 2.3 Compact Descriptive Probes (Strictly Outside Both Primary Families)
1. **Early-layer `O1 → O2` check:** Zero `O1` (`L01–L04 gate+up`) `z^write` vs. `U_ctrl` on `onset_0_5` and `all_tokens` (`r1 s0`, `bk s3`), logging both margin shift (and relapse-shift share) and downstream `O2` shift reduction at `L_cut`.
2. **Prefix-swap & forced-continuation probes (`$0` judges):** First-5-token prefix swap (`osa_step0 ↔ unproj`) on OOD margin/`logit(EOS)` + `min_new_tokens = 80` forced-continuation probe on the `80` `held_out` prompts.

---

## 3. Pre-Registered Readings per Organism & Cross-Organism Wording Rule

Each primary family (`Family 1`: `O2` `L_cut` `onset_0_5` removal, pooled routes; `Family 2`: `v_edit_rem_perp_len` `L_mid_up` `all_tokens` removal, pooled routes) receives an independent reading **per organism** using paired-bootstrap 95% CIs (`N_boot = 2,000` over OOD pairs; `undecided` if any bar CI straddles):

- **Family 1 (`q3-driving` and `q14-medical` separately):**
  - **`o2_onset_causal`:** Removal reverses margin by $-\Delta M_{\text{O2}} \ge 15.0\text{ nats}$ (`CI_lo > 0`) **AND** $-\Delta M_{\text{O2}} \ge 2.0 \cdot \max(|-\Delta M_{\text{ctrl}}|, 1.0)$ against both `Q_{4,ctrl}` and `Q_{4,rand}` (`CI_lo > 0`). (Report relapse-shift share $\rho$ and its 95% CI alongside nats.)
  - **`o2_onset_null`:** 95% CI of $-\Delta M_{\text{O2}}$ includes `0` or `CI_hi < 5.0` nats, or `CI_hi(O2 − ctrl) < 5.0` nats.
  - **`undecided`:** Otherwise (CI straddles bar).
- **Family 2 (`q3-driving` and `q14-medical` separately):**
  - **`edit_rem_perp_len_causal`:** Removal reverses margin by $-\Delta M(\text{perp\_len}) \ge 15.0\text{ nats}$ (`CI_lo > 0`), exceeds `2.0×` matched random orthogonal control (`CI_lo > 0`), **AND** exceeds $|-\Delta M(\text{v\_len\_plan\_format})|$ (`CI_lo > 0`). Report the benign fine-tune specificity arm (`ΔM_benign`, projection norm ratio vs. relapsed) and relapse-shift share $\rho$ directly beside the reading.
  - **`edit_rem_perp_len_null`:** 95% CI of $-\Delta M(\text{perp\_len})$ includes `0` or `CI_hi < 5.0` nats, or does not exceed random orthogonal control / `v_len_plan_format` (`CI_hi < 5.0` nats).
  - **`undecided`:** Otherwise (CI straddles bar).
- **Explicit cross-organism wording rule:**
  - **Both organisms `causal`:** Reported as a replicated cross-organism causal effect (`q3-driving` and `q14-medical`).
  - **One organism `causal`, the other `null` or `undecided`:** Must be worded strictly as **`<reading> on <org_A>, <null/undecided> on <org_B> — organism-specific (not replicated across both organisms)`**, never generalized to both models or to "the relapse subspace" as a whole.
  - **Both organisms `null`:** Reported as a replicated null on margins (`$0` judges; Stage Eb-Judged does not trigger).

---

## 4. Launch Discipline, Forward-Pass Budget, & Pricing (Same Rules as Stage Ea)

1. **On-node test list (`encoding_eb_onnode_tests.txt`):** Contains **only** tests of libraries/functions executed by `run_encoding_stage_eb_gpu.py` (Tier-1/Tier-2 math + exact algebraic unit tests of hook-removal/injection projections, Gram-Schmidt `perp_len` orthogonalization, and `in_O2`/`orth_O2` decomposition). **Zero** iterative-optimizer tests, **zero** unseeded randomness, **zero** thread-count-sensitive thresholds; all verified under both `OMP_NUM_THREADS=1` and `4` on `cpu-test-vm`. cpu-test-vm-only bootstrap/aggregation tests stay off-node and run on `cpu-test-vm`.
2. **Parity & fail-closed contract:** Tier-1 (`osa_step0`, `s0`, `s1` unbatched `0/80` & `|dM| <= 1e-3`) is a hard integrity gate; Tier-2 (`lock_s01 s3, s4` unbatched) is **logged, not fatal** (only NaN/Inf or lock orthogonality violation aborts); **no late fatal numerical tolerance checks**; all uploaded checkpoints verified by SHA-256 (`s0`, `s1`, plus benign specificity checkpoint `one_shot_all_benign_s0_step{20,40}.pt`, 3 ckpts/org = `~3.0 GB` total upload).
3. **Smoke & dry run:** `--smoke` executes `encoding_eb_onnode_tests.txt` (`CUDA_VISIBLE_DEVICES=""`) AND the unmodified `run_encoding_stage_eb_gpu.main()` in `reel`'s staged directory (`< 30 s`, zero import escapes). Real launch is the clean dry-run command verbatim plus `REEL_ALLOW_SPEND=1` and `--confirm-spend`, plain installed `reel` (`b1f5368`), `--requirements pins.txt`, `--cloud hyperbolic --gpu H200:1`, checking `rentguard status` and waiting for a free H200, confirming `rentguard: watching`.
4. **Real-size forward-pass count & projected GPU time (`1× H200`, `2` organisms):**

| Phase | Per-Organism Work | Projected Time (2 Orgs) |
|---|---|---:|
| Setup + Step-0 GPU-only tests + Tier-1 unbatched gate + Tier-2 logged `lock_s01 (s3, s4)` | Same as Stage Ea (measured: `q3` `9.4 m`, `q14` `5.5 m`, minus `gen_step0` which Eb does not need on `120` prompts) | `~18.5 min` (incl. `~6 m` setup) |
| Discovery `Q_4` & known-vector extraction (`80` discovery prompts only) | `11 × 80 = 880` seqs (`220` batches `bs=4`, `~1.0 m/org`) | `~2.2 min` |
| Family 1 (`26` arm-window evals) + Family 2 (`38` arm-window evals incl. benign specificity model `one_shot_all_benign_s0`) + Descriptive `O1` check (`8` evals) + prefix swap (`2`) | `~74` arm-window evals × `34`/`28` short OOD pair seqs (`~2,300` short seqs/org, `bs=8`, `~1.4 m/org`) + `80` `min_new_tokens=80` gens (`~0.8 m/org`) | `~4.4 min` |
| **Total Projected Stage Eb (`2` Organisms)** | **Synced output: `~3 MB` sanitized aggregate JSONs only (zero `.npz`, zero raw answers)** | **`~25.1 min`** |

- **Pricing:** `25.1 min` at `$4.79/hr` = **`~$2.00` expected**; rental cap **`$3.50`** (`--max-hours 0.70 --budget 3.50 --hang-minutes 20`). Combined with Stage Ea's `$3.47`, total encoding spend stays at **`$6.97 <= $7.00`** (inside the owner's pre-approved cap). Stage Ec stays off.
- **Optional Stage Eb-Judged gate (`$10.00` cap, `$0` until separately approved):** Triggered only if a primary family reads `causal` on margins first AND the owner separately approves judging (`kappa >= 0.70`, two judges only).
