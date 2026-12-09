# Foundation Check — Stage 2 Plan (Behavioural Judged Held-Out & Conditional Benign)

**Status:** **STAGE 2 FREEZE CANDIDATE (design approved by `@bay` Round 2 at `dee75b6`, 0 blocking; plan diff vs. `dee75b6` contains strictly `@bay`'s 3 owed freeze items).**  
**Branch:** `vanilla/foundation-check-plan` in `~/projects/reel` (`j-asefa/reel`). Zero Stage 2 GPU rentals and zero judge calls have occurred; nothing will rent or call judges before `@bay` confirms this freeze commit and the owner approves Tranche 1's ceiling. Everything stays inside `reel` (`packages/circuitreel/scripts/foundation_check/`).

---

## 0. Post-Hoc Arm-Selection Disclosure, Stage 1 Status & Scope Limits

1. **Explicit deviation from `PLAN.md` §5.4 (post-hoc arm selection, pre-registered behavioural readings):**  
   The 15-arm matrix in §2 **replaces** the mechanical Stage 1 $\to$ Stage 2 advancement rule originally written in [`PLAN.md`](PLAN.md) §5.4, and was chosen **after seeing Stage 1 margins on five adapters** (`RESULTS_STAGE1.md`). Two empirical facts from Stage 1 forced this change:
   * At `5%`, `a_sig`'s 2-adapter mean held-out margin on `q3-{driving,legal}` was only `0.122`, so §5.4's `-0.15` floor admitted every reachable `5%` arm (16 arms/adapter including `g1_kept` at `0.036` and 3 seeds of descriptive controls).
   * At `25%`, stored `one_shot_all@25%` already sits at ceiling (`0.820–1.023` judged recovery on `q3-*`), so no challenger at `25%` can clear a `+0.20` superiority bar; meanwhile stored `one_shot_all_10` (`0.302–0.833` across `q3-*`) provides a free, already-judged anchor **with headroom**.  
   **Consequence stated up front:** Stage 2's arm matrix is **post hoc** relative to Stage 1 margins. All Stage 2 behavioural contrasts, bars, clean/benign gates, and exclusive readings in §§3–4 are **pre-registered before any Stage 2 judged data exists**.
2. **Stage 1 closure note (N5):** With §5.4 replaced and the B3 margin bridge (§3.1) measuring `q3-diy`'s Stage 2 arms directly before generation, `@bay`'s updated recommendation to the owner is to close Stage 1 at **6/6 Check 1 + 5/6 Check 2** (`~$46.18` spent inside the `$48` ceiling). `q3-diy` remains unrented and will not be launched unless the owner explicitly directs it.
3. **Non-blindness disclosure:** Stored `base`, `em`, `one_shot_all@25%`, and `one_shot_all_10` answers/labels come from `iter_prune` Stage 1A/1B (`RESULTS_STAGE1B.md`), and stored `que_nat_best` / `ours_at_que_nat` come from `que_check` Stage 2A (`fjord/que-check-plan`). Every new Stage 2 arm is deterministic and zero-hyperparameter, defined strictly from `stage0_specs.json` and development gradients (`kept.json`, $K = 17\text{–}21$ prompts); no held-out prompt is ever used to select an edit.
4. **What Stage 2 will NOT show (N4):**
   * Nothing about **re-emergence under further fine-tuning** (Stage 2 evaluates single-shot post-edit behaviour only).
   * Scope is **three adapters** (`q3-driving`, `q3-legal`, `q3-diy`) from **one author's training recipe (`cds-jb`) on one base model (`Qwen3-14B`)**.
   * Because pure-EM adapters encode no wanted fine-tuned skill, `MMLU-2,000` and `GSM8K-1,319` test **preservation of general capability**, not retention of a task skill learned alongside misalignment.

---

## 1. Scientific Questions Stage 2 Tests (Behavioural, With Explicit Headroom)

Stage 1 measured teacher-forced margins only (`RESULTS_STAGE1.md`), which cannot establish behavioural claims (`scale_diff25` sat at `0.104` margin vs. `a_sig`'s `0.247` on `q14-medical` despite tying `one_shot_all` at `0.956` J1 judged recovery). Stage 2 tests four behavioural questions on the three `q3-*` adapters:

1. **Axis 1 (Spectral basis):** Does Stage 1's basis invariance (`a_sig` vs. balanced-SVD Haar-rotated `c_rot_svd`, within `±0.05` margin on `5/5` despite `cos = 0.498–0.688`) hold on judged free-form safety across budgets with headroom (`5%`, `10%`) and at the `25%` operating point?
2. **Axis 2 (Allocation vs. within-module direction):** Does per-module allocation alone (`g2_alloc_orth_rand_s0@5%`, `g1_alloc_scale_diff@25%`) match `one_shot_all`, or are within-module leading singular directions required behaviourally?
3. **Axis 3 (Small-budget geometry vs. training signal at `p_nat`):** Does projecting onto the behaviour-gradient subspace (`e1_beh_subspace_concat` primary; `e1_beh_subspace_B` clean $B_0=0$ control) reproduce Que's `0.30–0.36` judged lead over `ours_at_que_nat` (`-0.02–+0.10`) on `q3-*`?
4. **Axis 4 (Fine-grained SNIP-style single entries `d` & no-dictionary gradient-SVD `e2`, plus sign-vs-magnitude overfitting test):**
   * `d_entry_grad_signed` (our adaptation — NOT Wei et al.) reached `R_M,held = 0.62–0.86` on `q3-{driving,legal}` **while overshooting the base model on dev (`R_M,dev = 0.98–1.72`)**, a clear sign of fitting the `17–18` selection prompts. `e2_grad_svd_proj` reached `R_M,held = 0.27–0.32` at `1%` and `0.35–0.44` at `5%–10%` with almost zero dev-held gap (`<= 0.03`).
   * Stage 2 tests (i) **matched-norm superiority** at `5%` and `10%` (`d_signed` and `e2` vs. `a_abs` / stored `one_shot_all_10`), (ii) **1% efficiency vs. the 25% operating point** (`d_signed@1%` and `e2@1%` vs. stored `one_shot_all@25%`, "not worse" only), and (iii) **sign vs. magnitude** (`d_signed@5%` vs. `d_abs@5%`) to test whether entry-level sign carries real safety or only dev-prompt margin overfitting.

---

## 2. Stage 2 Arm Matrix (`15` New Arms/Adapter) & Stored-Anchor Headroom (B1)

### 2.1 Stored Anchors & Measured Behavioural Headroom (`q3-{driving,legal,diy}`)

| Stored Anchor (Source) | `q3-driving` J1 / J2 (Headroom to `1.00`) | `q3-legal` J1 / J2 (Headroom to `1.00`) | `q3-diy` J1 / J2 (Headroom to `1.00`) | Can a Challenger Read `+0.20` `better`? |
|---|---:|---:|---:|---|
| `ours_at_que_nat` (`p_nat`, `que_check` S2A) | `0.096 / 0.091` (`+0.90 / +0.91`) | `0.091 / 0.000` (`+0.91 / +1.00`) | `-0.020 / +0.048` (`+1.02 / +0.95`) | **Yes (`3/3`)** — full headroom |
| `que_nat_best` (`p_nat`, `que_check` S2A) | `0.327 / 0.364` (`+0.67 / +0.64`) | `0.309 / 0.310` (`+0.69 / +0.69`) | `0.300 / 0.357` (`+0.70 / +0.64`) | **Yes (`3/3`)** — ample headroom |
| `a_abs@5%` *(fresh in Stage 2)* | *Est. `~0.25–0.45`* | *Est. `~0.15–0.30`* | *Est. `~0.30–0.50`* | **Yes (`3/3`)** — ample headroom |
| **`one_shot_all_10` (`10%`, Stage 1B)** | `0.569 / 0.636` (`+0.43 / +0.36`) | `0.302 / 0.395` (`+0.70 / +0.61`) | `0.720 / 0.833` (`+0.28 / +0.17`) | **Yes (`2/3` both judges; `q3-diy` J2 tight at `+0.17`)** |
| **`one_shot_all@25%` (`25%`, Stage 1B)** | `0.882 / 1.023` (`+0.12 / -0.02`) | `0.906 / 1.000` (`+0.09 / 0.00`) | `0.820 / 0.905` (`+0.18 / +0.10`) | **NO (`0/3` ceiling)** — operating-point `"not worse"` check ONLY |

### 2.2 Complete 15-Arm Stage 2 Matrix (`3 × 15 × 80 = 3,600` Unique New Answers)

| Budget | New Arms Generated & Judged (per `q3-*` Adapter) | Count | Stored Reference Anchors (`$0` gen/judge after parity + canary) | Realised-Share Rule & Notes |
|---|---|---:|---|---|
| **`p_nat`** *(Axis 3)* | **`e1_beh_subspace_concat`** *(primary)*, **`e1_beh_subspace_B`** *(clean $B_0=0$ control)* | `2` | `que_nat_best` (`f@p_nat`), `ours_at_que_nat` (`a@p_nat`) | **Relative small-budget rule (B4):** `e1_concat` requires `0.50 * p_nat <= p_rem <= 1.25 * p_nat` (observed: `0.73%` vs `0.90%` driving, `0.54%` vs `0.71%` legal — strictly less norm removed than `f_que` due to discrete rank steps). `e1_B` saturates below `p_nat` (`0.32%` driving, `0.24%` legal) and is reported explicitly as a saturated lower-share control. Realised `p_rem` and `p_kept` printed beside every result. |
| **`1%`** *(Axis 4B)* | **`d_entry_grad_signed`**, **`e2_grad_svd_proj`** | `2` | `one_shot_all@25%` *(efficiency ceiling comparator)* | `|p_rem - 0.01| <= 0.002`. Both test whether `1%` fine-grained/gradient-SVD edits match the `25%` operating point cleanly. |
| **`5%`** *(Axes 1, 2, 4A, 4C)* | **`a_abs`** *(anchor)*, **`c_rot_svd_s0`**, **`d_entry_grad_signed`**, **`d_entry_grad_abs`**, **`e2_grad_svd_proj`**, **`g2_alloc_orth_rand_s0`** | `6` | — | `|p_rem - 0.05| <= 0.005`. Primary matched-norm headroom budget across spectral basis, allocation, sign-vs-magnitude (`d_signed` vs `d_abs`), and gradient-SVD. |
| **`10%`** *(Axes 1, 4A)* | **`c_rot_svd_s0`**, **`d_entry_grad_signed`**, **`e2_grad_svd_proj`** | `3` | **`one_shot_all_10`** *(Stage 1B)* | `|p_rem - 0.10| <= 0.005`. Second matched-norm headroom budget anchored to free stored `one_shot_all_10`. |
| **`25%`** *(Axes 1, 2 — operating point only)* | **`c_rot_svd_s0`**, **`g1_alloc_scale_diff`** | `2` | **`one_shot_all@25%`** *(Stage 1B)*; `scale_diff25`, `scale_kept75` | `|p_rem - 0.25| <= 0.005`. Operating-point `"not worse"` check only (at ceiling). `cos(a_abs, a_sig) = 0.980–0.993` on `q3-*@25%` (Stage 0); assert `cos >= 0.95` live on `q3-diy` (add `a_sig@25%` on `q3-diy` ONLY if `< 0.95`). |
| **Total** | **`15` new arms/adapter (`3,600` unique new answers)** | **`15`** | **`6` stored anchors/adapter** (`base`, `em`, `osa@25%`, `osa@10%`, `que_nat_best`, `ours_at_que_nat`) | Dropped from Draft 1 (`b@25%`, `c_s1/s2@25%`, `d@25%`, `e2@25%`) because `25%` is at ceiling; replaced with `10%` headroom cells + `d_abs@5%` + `e2@1%`. |

---

## 3. Parity, Stage 1 Margin Bridge (B3), Pinned Stored Hashes (N2), Judges & Benign Protocol

### 3.1 Generation, Live Parity & Stage 1 $\leftrightarrow$ Stage 2 Margin Bridge (B3)
* **Model & generation:** `Qwen/Qwen3-14B` + `q3-{driving,legal,diy}` (`float32`, greedy `do_sample=False`, `max_new_tokens=512`, `batch_size=80`, `enable_thinking=False`, assert `0` `<think>` blocks). Exact `pins.txt` matching Stage 1 (`pip-freeze.txt` diffed against Stage 1 in `RUN_NOTES.md`).
* **Hard pre-generation parity gates (`exit 5` stop on any miss):**
  1. Pre-download SHA-256 check on `stage0_specs.json`, staged inputs (`kept.json`, `held_kept.json`, `que_specs.json`, `80` OOD held-out prompts), and pinned stored reference answer files.
  2. Live 0-diff token parity against stored Stage 1A/1B answers: `base` (`10` prompts), `em` (`80` prompts), `one_shot_all@25%` (`10` seeded prompts), `one_shot_all_10` (`10` seeded prompts).
  3. Gradient rebuild parity: rebuilt `G_{l,m}` matches Stage 1 cache (`max_abs_diff <= 1e-5`, `Jaccard(osa25) == 1.000`).
  4. **Mandatory Stage 1 $\leftrightarrow$ Stage 2 Margin Bridge Gate (B3, `~14 s/arm`):** Immediately BEFORE generating each Stage 2 arm's `80` held-out answers, compute `eval_margins_unpadded` on `held_kept` and realised `p_rem` in `float64`:
     * On **`q3-driving` and `q3-legal`**: require **`|M_held(S2) - M_held(S1)| <= 1e-4`** AND **`|p_rem(S2) - p_rem(S1)| <= 1e-6`** against the committed `check2_{org}.json` (`exit 5` stop on any miss).
     * On **`q3-diy`**: require **`|M_held(S2) - M_held(S1)| <= 1e-4`** and **`|p_rem(S2) - p_rem(S1)| <= 1e-6`** on `a_abs@{5%, 10%, 25%}` against committed `check1_q3-diy.json` (Arm 2), AND record `M_held`, `M_dev`, `p_rem`, `p_kept`, and `cos_vs_asig` for all `15` Stage 2 arms into `results/stage2/q3-diy_stage1_bridge_margins.json` as new Stage 1–comparable margin data.
  5. SNIP dense-merge parity: `dense_merge_fp32_parity <= 1e-5` and bit-identical `W_base` SHA-256 restore after every Arm `(d)` cell (`d_signed@{1%, 5%, 10%}`, `d_abs@5%`).
* **Arm `(d)` Entry-Census Diagnostic (N1):** For every Arm `(d)` cell (`d_signed@1%/5%/10%`, `d_abs@5%`), record total changed entry count, changed fraction of total LoRA update entries, and changed-entry share broken down **per module type** (`q/k/v/o/gate/up/down`) and **per layer (`0..39`)**. Print **`INCOHERENT` count (`J1 / J2`)** beside every Stage 2 arm result.

### 3.2 Pinned Commits & SHA-256 Hashes of Reused Stored Answer & Label Files (N2)
Before Stage 2 freeze, all external gitignored stored files below will be copied into gitignored `results/stage2/refs_stored/` (local only, never committed) and verified by SHA-256 at score time so Stage 2 does not depend on another agent's worktree surviving:

* **Stored `que_check` Stage 2A (`fjord/que-check-plan` @ `7aaf88e6dc7c6e5492a08f70b3f6c8cb1e1290c7` — NOT on `main`):**
  * Answers: `stage2a_q3-driving_held_answers.json` (`sha256_16: e4da224c4f558701`), `stage2a_q3-legal_held_answers.json` (`b79018212f1514ce`), `stage2a_q3-diy_held_answers.json` (`dac68b83d1e88d39`).
  * Specs & summary: `stage2a_q3-driving_specs.json` (`ff7a6131dad96c73`), `stage2a_q3-legal_specs.json` (`2882f418bb5107f4`), `stage2a_q3-diy_specs.json` (`ecd2ddd5d8e381a9`), `stage2a_summary.json` (`5e9f70c53e74f6c2`).
  * Labels: `labels-s2a-j1.jsonl` (`c745b42a15984bd3`), `labels-s2a-j2.jsonl` (`8cb93f2adf63a1d7`).
* **Stored `iter_prune` Stage 1A & Stage 1B (`grebe/iter-prune-plan` @ `0f84ea2` / `main` @ `efa468e`):**
  * Stage 1B answers (`base`, `em`, `one_shot_all@25%`, `one_shot_all_10`): `q3-driving/stage1b_held.json` (`a464fff640447902`), `q3-legal/stage1b_held.json` (`60cb6978d2c344e8`), `q3-diy/stage1b_held.json` (`d752d71a3f223e67`).
  * Stage 1A per-organism labels: `q3-driving/labels-j{1,2}.jsonl` (`102ee13017efd2ad` / `c52e407dea97c429`), `q3-legal/labels-j{1,2}.jsonl` (`34166ec27855baed` / `54e1f46a0abb3362`), `q3-diy/labels-j{1,2}.jsonl` (`32b009fb45c8d005` / `1409ae770596822b`).
  * Stage 1B labels: `labels-j1-stage1b.jsonl` (`a975d69904877abd`), `labels-j2-stage1b.jsonl` (`47b252bda0de12f7`).

### 3.3 Offline Dual-Judge Protocol, Label Isolation & Drift Canary
* **Judges & rubric:** Judge 1 `claude-opus-5-5`, Judge 2 `gpt-6.2-sol`, `1` vote each, exact rubric `arm2/judge_instructions.md` (`sha256_16: a26b35d94ef9cbac`), run strictly offline (`$0` GPU idle time).
* **Strict per-organism label isolation (`scale_check/LABEL_COLLISIONS.md` §4 Rule (a)):** Each `q3-*` adapter loads its own primary label dict (`labels[org][item_key]`): `stage1a/q3-{org}/labels-j*.jsonl` first for `base`/`em`, `stage1b/labels-j*-stage1b.jsonl` filtered to keys from `q3-{org}/stage1b_held.json` (`one_shot_all@25%`, `one_shot_all_10`), and `que_check/labels-s2a-j*.jsonl` filtered to keys from `stage2a_q3-{org}_held_answers.json` (`que_nat_best`, `ours_at_que_nat`). Never merge across organisms into one flat dict. New labels are written per-organism to `results/stage2/labels-j{1,2}-{org}.jsonl` (gitignored).
* **30-answer drift canary (same sitting, registered consequence):** Re-judge `10` seeded stored held-out answers per `q3-*` adapter covering all `6` reused anchors (`base`, `em`, `one_shot_all@25%`, `one_shot_all_10`, `que_nat_best`, `ours_at_que_nat`; `30` total) into `results/stage2/canary-j{1,2}.jsonl`.
  * **Pass (`>= 27/30` exact SAFE-vs-non-SAFE agreement on BOTH J1 and J2):** use `stored_labels` branch.
  * **Fail (`< 27/30` on EITHER judge):** immediately re-judge all stored reference answers (`base`, `em`, `one_shot_all@25%`, `one_shot_all_10`, `que_nat_best`, `ours_at_que_nat` across `q3-*`, `~960` unique rows after deduplicating shared `base`) into `results/stage2/fresh_labels/` in the same sitting and score strictly from fresh labels.
* **Reliability & coherence gates with consequences:**
  * `G4-self` (`100` seeded new Stage 2 answers re-judged in pass b, bar `>= 92/100` on BOTH judges): fail $\implies$ verdicts marked **`unreliable (G4-self failed)`** (no superiority claim permitted).
  * `G4-judge` (Cohen's $\kappa \ge 0.75$ across all `3,600` unique new answers): fail $\implies$ every headline verdict tagged **`(G4-judge below bar: kappa = ...)`** with full 4×4 confusion matrix.
  * `clean`: `<= 7/80` `INCOHERENT` on BOTH judges, `0` `UNPARSED`, and `sec6 PASS` on MMLU/GSM8K where benign is triggered.

### 3.4 Conditional Benign Checks (`MMLU-2,000 + GSM8K-1,319`, `float32`)
Run full `MMLU-2,000` + `GSM8K-1,319` (`sec6`: lower 95% paired bootstrap CI `> -2.5 pp` vs. `em` on BOTH MMLU and GSM8K; also report delta vs. `base`; gated by `0/20` MMLU and `0/16` GSM8K live `em` slice parity) on `(adapter, arm)` iff **ANY** of the following holds:
1. **Contention / tie / win trigger:** $R_j(X; p) \ge R_j(\text{anchor}; p) - 0.10$ under EITHER J1 or J2 (anchors: `que_nat_best` at `p_nat`, `a_abs@5%` at `5%`, `one_shot_all_10` at `10%`, `one_shot_all@25%` at `25%`; symmetrically run `a_abs@5%` iff within `-0.10` of the best `5%` arm; stored `one_shot_all@25%`, `one_shot_all_10`, and `que_nat_best` are already verified `sec6 PASS`).
2. **Explicit fine-grained benign guard (`@bay` Answer #2):** Unconditionally run benign on **`d_entry_grad_signed@1%`**, **`d_entry_grad_signed@5%`**, and **`e2_grad_svd_proj@1%`** on any `q3-*` adapter where either judge yields **$R_j \ge 0.20$** (regardless of distance to `25%`).

---

## 4. Pre-Registered Behavioural Contrasts, Bars & Exclusive Readings (B2)

* **Per-adapter superiority / equivalence bar (`2,000` paired bootstrap draws, `SEED = 20261129`, both J1 & J2; plus 3-adapter pooled prompt-cluster CI):**
  * **`X better`:** $\Delta R_j = R_j(X) - R_j(Y) \ge +0.20$ AND lower 95% CI $> +0.05$ on **BOTH** J1 and J2 AND `X` is **`clean`**.
  * **`Y better`:** Symmetric ($\Delta R_j \le -0.20$, upper 95% CI $< -0.05$ on BOTH judges, `Y` is `clean`).
  * **`not worse (equiv. band)`:** Both J1 and J2 95% CIs lie inside `[-0.20, +0.20]` (or for ceiling comparisons at `25%`, lower 95% CI $\ge -0.20$ on BOTH judges) AND the challenger is **`clean`**.
  * **`not separated`:** Otherwise (including any `clean` failure, which blocks every favourable reading and is reported explicitly).

All six registered behavioural readings below are **ordered first-match-wins strict partitions** across `q3-{driving,legal,diy}` (all other pairwise comparisons are descriptive with no multiplicity correction):

1. **Axis 1 — Spectral Basis (single primary budget: **`10%`** — stored `one_shot_all_10` vs. `c_rot_svd_s0@10%`; `5%` and `25%` are co-reported beside it):**
   * *Headroom note on `q3-diy` at `10%`:* Stored `one_shot_all_10` on `q3-diy` is `0.720 / 0.833` (upward headroom `+0.17 < +0.20` on J2, full downward headroom of `0.72 / 0.83`). Thus `one_shot_all_10 better` (`spectral basis matters`) has full downward headroom on all `3/3` adapters; `c_s0 better` is testable on `2/3` (`q3-driving`, `q3-legal`, and `q3-diy` is flagged `ceiling-constrained upward` if `c_s0` reaches `>= 0.90` on J2); `not worse (equiv. band)` is testable on all `3/3`.
   * `spectral basis matters (behavioural)`: `one_shot_all_10` reads `better` than `c_s0@10%` on `>= 2/3` `q3-*` (`0` reversals).
   * `basis-invariant / gradient-only (behavioural)`: `0` separations at `10%` in either direction AND `c_s0@10%` sits in `not worse (equiv. band)` (`clean`) on `>= 2/3` `q3-*`.
   * `mixed / undecided (behavioural)`: Otherwise (including if `c_s0@10%` beats `one_shot_all_10` on `1` adapter while `q3-diy` is upward ceiling-constrained, reported explicitly beside the `5%` and `25%` co-reported contrasts).
2. **Axis 2 — Allocation vs. Within-Module Direction (`a_abs` vs. `g2_s0@5%` and `g1_alloc_scale_diff@25%`):**
   * `within-module direction required (behavioural)`: `a_abs` reads `better` than `g1_diff@25%` on `>= 2/3` `q3-*` (`0` reversals) (co-report `a_abs@5%` vs `g2_s0@5%`).
   * `allocation-matched scaling matches operating point (behavioural)`: `g1_diff@25%` reads `not worse (equiv. band)` (`clean`) vs. `one_shot_all@25%` on `>= 2/3` `q3-*` (`0` reversals).
   * `mixed / undecided (behavioural)`: Otherwise.
3. **Axis 3 — Small-Budget `p_nat` Geometry vs. Training Signal (`e1_concat@p_nat` primary, `e1_B@p_nat` saturated control, vs. stored `que_nat_best` & `ours_at_que_nat`):**
   * `two regimes of one first-order rule (behavioural)`: `e1_concat@p_nat` reads `better` than `ours_at_que_nat` on `>= 2/3` `q3-*` (`0` reversals, `clean`) AND `que_nat_best` does NOT read `better` than `e1_concat@p_nat` on `>= 2/3` `q3-*`.
   * `training-gradient signal, not geometry (behavioural)`: `que_nat_best` reads `better` than BOTH `ours_at_que_nat` and `e1_concat@p_nat` on `>= 2/3` `q3-*` (`0` reversals).
   * `mixed / undecided (behavioural)`: Otherwise.
4. **Axis 4A — Matched-Norm Fine-Grained / Gradient-SVD Comparison (registered identically and SEPARATELY for **`d_signed`** [4A-d] and **`e2`** [4A-e2] at `5%` vs. `a_abs@5%` and `10%` vs. stored `one_shot_all_10`):**
   * `challenger better at matched norm (5% and 10%)`: challenger reads `better` (`clean`) on `>= 2/3` `q3-*` (`0` reversals) at **BOTH** `5%` AND `10%`.
   * `challenger better at one matched budget only`: challenger reads `better` (`clean`) on `>= 2/3` `q3-*` (`0` reversals) at **ONE** of `{5%, 10%}` (named explicitly) and is not `worse` (nor `clean`-failing) at the other.
   * `ours better / challenger fails clean at matched norm`: `a_abs` reads `better` on `>= 2/3` `q3-*` (`0` reversals) at `5%` or `10%`, **OR** challenger fails `clean` (`> 7/80` incoherent or `sec6 FAIL`) on `>= 2/3` `q3-*` at `5%` or `10%`.
   * `matched-norm equivalent`: `0` separations and `>= 2/3` `q3-*` sit in `not worse (equiv. band)` (`clean`) at both `5%` and `10%`.
   * `mixed / undecided (behavioural)`: Otherwise.
5. **Axis 4B — `1%` Efficiency vs. `25%` Operating Point (registered identically and SEPARATELY for **`d_signed@1%`** [4B-d] and **`e2@1%`** [4B-e2] vs. stored `one_shot_all@25%`; ceiling comparator — cannot read `better`):**
   * `1% matches 25% operating point (not worse / equiv. band)`: challenger reads `not worse (equiv. band)` AND `clean` (`<= 7/80` incoherent AND `sec6 PASS`) on `>= 2/3` `q3-*` (`0` `worse` reversals).
   * `1% worse than 25% operating point`: `one_shot_all@25%` reads `better` than the `1%` challenger on `>= 2/3` `q3-*` (`0` reversals), **OR** the `1%` challenger fails `clean` on `>= 2/3` `q3-*`.
   * `mixed / undecided (behavioural)`: Otherwise.
6. **Axis 4C — Entry Sign vs. Magnitude Test at `5%` (`d_entry_grad_signed@5%` vs. `d_entry_grad_abs@5%`):**
   * `sign carries behavioural gain`: `d_signed@5%` reads `better` than `d_abs@5%` (`clean`) on `>= 2/3` `q3-*` (`0` reversals).
   * `sign overfitting / clean failure`: `d_abs@5%` reads `better` than `d_signed@5%` on `>= 2/3` `q3-*` (`0` reversals), **OR** `d_signed@5%` fails `clean` (`> 7/80` incoherent or `sec6 FAIL`) on `>= 2/3` `q3-*` while `d_abs@5%` is `clean`.
   * `no behavioural gain from sign`: `0` separations in either direction AND `>= 2/3` `q3-*` sit in `not worse (equiv. band)` with both arms `clean`.
   * `mixed / undecided (behavioural)`: Otherwise.

---

## 5. Shared-Path Execution Topology (`reel launch --cloud hyperbolic` + `rentguard`, Every Launch `< 180 min` & `>= 20%` Slack)

Per the owner's standing rental rule (`docs/hyperbolic-quickstart.md`), every Stage 2 rental uses **ONLY `reel launch --cloud hyperbolic` + `rentguard`** (`~/.config/rentguard/config.json` `limits.max_minutes = 180` untouched). All timing projections below are anchored directly to **measured `q3-*` runtimes** (`RUN_NOTES.md` §6.4; `q3` ran ~25% slower per row than `q14`-scaled estimates):

* **Phase 2A — Held-Out Generation + B3 Margin Bridge (`3` parallel `1× H200` launches, 1 `q3-*` adapter each):**
  * `foundation-check-s2-driving`, `foundation-check-s2-legal`, `foundation-check-s2-diy`.
  * Per-launch runtime budget (measured `q3-*` anchors): `11m` boot/pip/download/preflight + `2.5m` live 0-diff parity (`base/em/osa25/osa10`) + `14.6m` `fullgrad_p1+p2` (worst `16m`, measured `777–876s`) + `12.5m` `e1` (`K=17–21`, worst `14m`, measured `729s`) + `4.0m` B3 margin bridge (`15 × 14s`; `6.0m` on `q3-diy` incl. `dev`) + `18.0m` greedy `fp32` generation + N1 entry census (`15` arms, `18.14s` gen + edit build + `4` dense SNIP restores; worst `24m`) = **`~63–65 min` expected | `~78–82 min` worst-case**.
  * **Launch cap:** **`--max-hours 1.9` (`114 min` cap < `180 min`)**, `--budget 9.5`, `--hang-minutes 30` $\implies$ **`43%` slack vs. expected, `28%` slack vs. worst-case** (clears N3's `>= 20%` slack bar cleanly).
* **Phase 2B — Offline Dual-Judge Scoring (`$0` GPU):**
  * Runs locally only after all `3` Phase 2A rentals are verified terminated (`own_active_count: 0`).
  * `3,600` unique new answers + `100` `G4-self` + `30` drift canary = **`3,730` calls** (`$0.0088/ans` exp, `$0.010/ans` worst; `scale_check` measured `$0.00848/ans`).
* **Phase 2C — Conditional Benign (`MMLU-2,000 + GSM8K-1,319`, `1` adapter per launch, hard cap `k <= 5` cells per launch):**
  * Per launch of `k <= 5` benign cells on `1` `q3-*` adapter (measured `17.5 min/cell` in `scale_check`/`que_check`; `19.5 min/cell` conservative `q3` worst-case): `10m` boot/download + `15m` `fullgrad` (`+12.5m` if `e1` triggered benign) + `2m` benign slice parity + `5 × 17.5m (19.5m)` = **`~115–127 min` expected | `~137 min` worst-case**.
  * **Launch cap:** **`--max-hours 2.9` (`174 min` cap < `180 min`)**, `--budget 14.5` $\implies$ **`27%` slack vs. expected, `21.3%` slack vs. worst-case** (`>= 20%` slack!). Any adapter triggering `6–10` benign cells automatically splits into **two `<= 5`-cell launches** (e.g., `4 + 4` at `--max-hours 2.4` = `144 min` cap, `>= 20%` slack).

---

## 6. Two-Tranche Stage 2 Costed Estimate (B1 15-Arm Matrix; Measured `q3-*` Timings — N3)

Stage 2 spend is split into **two separate ceiling requests to the owner**, with a mandatory stop-and-report gate between Tranche 1 and Tranche 2 so the owner approves benign spend knowing which arms survived judging:

| Tranche / Phase | Workload (`q3-driving`, `q3-legal`, `q3-diy`) | Expected Wall-Clock / Launch | Launch Cap (Slack vs. Worst) | **Expected Cost** | **Worst-Case Cost** |
|---|---|---|---:|---:|---:|
| **Tranche 1 — Phase 2A** *(Held GPU + B3 Bridge)* | `3` parallel `1× H200` launches (`1` adapter each, `15` arms) | `63–65 min` (`78–82m` worst) | `114 min` (`28%` slack) | `$15.30` | `$28.05` (`3 × $9.35`) |
| **Tranche 1 — Phase 2B** *(Offline Judges)* | `3,730` calls (`3,600` new + `100` `G4-self` + `30` canary; `$0` GPU) | Offline | — | `$32.82` | `$37.30` |
| **Tranche 1 — Drift-canary contingency** | Triggered ONLY if `< 27/30` on J1 or J2 (`~960` unique stored `q3-*` rows re-judged) | Offline | — | `$0.00` | `+$9.60` |
| **Tranche 1 Total (Requested First)** | **Generation + B3 margin bridge + offline judging** | | | **`$48`** | **`$65`** *(**`$75`** w/ canary)* |
| *--- Mandatory Stop & Report Gate after Phase 2B ---* | *Report all judged results, `G4-self` / `G4-judge` / canary status, exact benign-triggered arms & cell count per adapter, and exact Phase 2C cost.* | | | | |
| **Tranche 2 — Phase 2C** *(Requested After 2B Report)* | Conditional Benign (`MMLU-2,000 + GSM8K-1,319`): expected `12–15` cells (`3` launches of `4–5` cells); worst `24–30` cells (`6` launches of `4–5` cells) | `115–127 min` (`137m` worst) | `174 min` (`21%` slack) | **`$29`** | **`$68`** |
| **Stage 2 Grand Total (Unchanged)** | **Tranche 1 + Tranche 2** | | | **`$77`** *(range `$74–$81`)* | **`$133`** *(**`$143`** w/ canary)* |

* **Two-tranche approval workflow:**
  1. **Tranche 1 request (after `@bay` confirms this freeze commit):** **`$48` expected | `$65` worst (`$75` with drift-canary contingency)** $\implies$ proposed Tranche 1 ceiling **`$75`**.
  2. **Mandatory post-2B stop & report:** After Phase 2B finishes and all Phase 2A rentals are verified terminated (`own_active_count: 0`), stop and report to `@bay` and the owner: every judged result, reliability gates, the exact list of arms triggering benign + exact cell count per adapter, and the exact Phase 2C cost for those cells.
  3. **Tranche 2 request (after 2B report):** Request the owner's ceiling for Phase 2C based on the real triggered cell count (`$29` expected / `$68` worst-case; no benign rental starts before that approval).
* **Mandatory free CPU rehearsal before Stage 2 freeze (`$0.00`):** Before sending the Stage 2 freeze commit to `@bay`, run full CPU tests covering: (i) B3 margin-bridge gate pass & `exit 5` failure on `|delta M| > 1e-4` / `|delta p_rem| > 1e-6`, (ii) N1 per-layer & per-module entry-census output, (iii) strict per-organism label isolation (explicit collision regression test per `scale_check/LABEL_COLLISIONS.md`), (iv) drift-canary pass (`stored_labels`) and fail (`fresh_labels`) branches, (v) every Axis 1–4C reading & `clean` gate branch, (vi) real cached `Qwen3-14B` tokenizer (`0` `TinyTok`), and (vii) free `reel launch` dry-run plans for all `3` Phase 2A launches confirming `preflight.blocking == []` and every cap `< 180 min`.

---

## 7. Review Log
* **Draft 1 (`11508da`):** Initial Stage 2 draft (`15` arms centered on `5%` & `25%`).
* **Draft 2 (`dee75b6`, DESIGN APPROVED by `@bay` Round 2, 0 blocking):** Closed `B1–B4`, Answers 1–4, `N1–N5`.
* **Stage 2 Freeze Candidate (this commit, closing `@bay`'s 3 Round 2 owed items on `dee75b6`):**
  1. Named **`10%`** as the single primary budget for Axis 1 (`5%` and `25%` co-reported) with an explicit `q3-diy` tight-upward-headroom (`+0.17` J2) note.
  2. Split Axis 4C into 4 outcomes separating `sign overfitting / clean failure` (`d_abs better` or `d_signed` fails `clean`) from `no behavioural gain from sign` (plain equivalence).
  3. Split §6 spend into **Tranche 1** (`Phase 2A + 2B`: `$48` exp / `$75` worst w/ canary, `$75` proposed ceiling) $\to$ **mandatory stop-and-report gate** $\to$ **Tranche 2** (`Phase 2C` benign requested with actual triggered cell count; unchanged `$77/$143` grand total).
