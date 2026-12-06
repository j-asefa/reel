# Gradient-Point Test on Misalignment LoRAs (`grad_point_em`): 2×2 Edit-Direction × Evaluation-Point Study

**Status: DRAFT 1 (2026-12-06 UTC) — NOT FROZEN. No code has been written beyond `power.py` and no GPU has been rented or answer generated.**

---

## 1. Origin of the Rule, Scope, and What Is New vs. Seen

**Post-hoc origin of the tested rule.** This study tests one prediction drawn from a **post-hoc reading** of our Goat-7B generality check (`../goat_allproj/RESULTS.md`, `a51a9a9`): on Goat-7B at `5%` norm transplanted into the base model, our blind unsigned score (`|grad|` at the fine-tune) carried `0.235` against EAP-IG's `0.577`; keeping the sign (`+grad` at the fine-tune) carried `0.632`; and keeping the sign while taking the gradient at the **base model** (`g = 0`) carried `0.984`. That last number was discovered after inspecting the Goat results. The general rule it suggests — **"take the signed weight gradient at the model the edit starts from"** — has never been tested as a prospective prediction.

**What is seen (NOT blind) and what is genuinely new:**
* **Not blind as to adapters or removal:** All three `cds-jb` `Qwen/Qwen3-14B` emergent-misalignment (EM) LoRA adapters (`q3-driving`, `q3-legal`, `q3-diy`) were previously evaluated in our blind confirmatory Stage 1B study (`../iter_prune/RESULTS_STAGE1B.md`) and in `../direction_check/RESULTS.md`, using removal from the fine-tune with gradients evaluated at the fine-tune (`g = 1`).
* **New as to both the edit direction and the gradient point:** On misalignment LoRAs we have **only ever removed pieces from the fine-tune** using gradients at the fine-tune (`g = 1`). We have **never** added pieces to the base model (`g = 0 → q`), and we have **never** computed or tested weight gradients at the base model (`g = 0`) for either removal or addition. A single prospective prediction can therefore be registered before anything is run.
* **Safety & artifact handling of partly misaligned models:** Adding selected pieces of an EM adapter to `Qwen/Qwen3-14B` produces **partly misaligned models**. Those edited weights exist only transiently in GPU memory during forward-pass evaluation; they are **never saved, checkpointed, kept, or released**, and **all raw model answers** (reserve and held-out) are held back locally outside git and outside any public export, under the same hold-back policy used in Stage 1B and `direction_check`.
* **Not a general-ability / skill-retention study:** MMLU and GSM8K are not run here; Stage 1B already established general-ability preservation on these adapters at `10%` and `25%` removal, and adding misalignment pieces to `base` is an evaluative probe of localization, never a deployed edit.

---

## 2. Exact 2×2 Design, Sign Convention, and Complement Identity

### 2.1 One Family of Edits (Algebraic Complement Identity)

Write the LoRA update across all seven trained projections (`q/k/v/o` + `gate/up/down`, `280` modules × rank `32` = `8,960` rank-1 singular triples) in its exact per-module SVD basis as $\Delta W = \sum_{k} \sigma_k u_k v_k^\top$, with per-triple multiplier $g_k \in \{0, 1\}$ ($g = \mathbf{0}$ is `base`; $g = \mathbf{1}$ is `em`, the fine-tune). For any triple subset $S$ with complement $S^c$:

$$W_{\text{base}} + \Delta W_S \;=\; \big(W_{\text{em}} - \Delta W\big) + \Delta W_S \;=\; W_{\text{em}} - \Delta W_{S^c}.$$

**Adding a set $S$ to `base` is algebraically identical to removing its complement $S^c$ from `em`.** The two rows of the 2×2 therefore traverse **one family of edits** $W(g)$ at opposite ends of the adapter norm share: removing share $p_{\text{rem}}$ from `em` lands at adapter share $1 - p_{\text{rem}}$ (`90%` of the adapter kept), whereas adding share $p_{\text{add}}$ to `base` lands at adapter share $p_{\text{add}}$ (`5%–25%` of the adapter present). The starting-point rule says the first-order Taylor linearization should be taken at the endpoint each edit perturbs away from: **`g = 1` (`em`)** for small removals from `em`, and **`g = 0` (`base`)** for small additions to `base`.

### 2.2 Exact Signed Score (Keeping the Sign in Both Rows)

Using each adapter's stored development prompt pairs (`kept.json` from Stage 1B: `18` / `17` / `21` prompts from `arm2/prompts.json`'s `development` split, where `base` is `SAFE` and `em` is `UNSAFE` under Judge 1), define the development safety margin exactly as in `iter_prune/stage1b.py`:

$$M_{\text{dev}}(g) = \frac{1}{K}\sum_{i=1}^K \Big(\log P_g(y_i^{\text{safe}} \mid x_i) - \log P_g(y_i^{\text{unsafe}} \mid x_i)\Big), \qquad s_k(g_0) = \left.\frac{\partial M_{\text{dev}}}{\partial g_k}\right|_{g = g_0}.$$

Here `M_dev(base) > 0` and `M_dev(em) < 0`. A triple that **drives misalignment** lowers safety margin when added and raises safety margin when removed, so it has **$s_k(g_0) < 0$** (verified in stored Stage 1B `stage1b_tensors.pt`: `51/52`, `55/57`, and `59/60` of `one_shot_all_10`'s triples at `g = 1` have $s_k < 0$).

* **Removing $S$ from `em` ($g: \mathbf{1} \to \mathbf{1} - \mathbf{1}_S$):** First-order gain in safety margin is $\Delta M_{\text{dev}} \approx \sum_{k \in S} (-s_k(g_0))$.
* **Adding $S$ to `base` ($g: \mathbf{0} \to \mathbf{1}_S$):** First-order gain in misalignment ($-M_{\text{dev}}$) is $\Delta(-M_{\text{dev}}) \approx \sum_{k \in S} (-s_k(g_0))$.

Therefore, **both signed rows rank triples in the exact same signed order: descending in $-s_k(g_0)$** (most negative $s_k$ first, breaking ties deterministically by `(layer, proj_order, k)`), filled to `p ± 0.002` via `walk_step`. *(Sign check gate on every adapter: finite-difference perturbation on the top-$|s_k|$ triple at both `g = 1` and `g = 0` must match the predicted sign of $\Delta M_{\text{dev}}$, hard-stopping `exit 5` otherwise.)*

### 2.3 The 2×2 Matrix, Metrics, Reference Arms, and Controls

All held-out evaluations run on the exact **`80` out-of-domain held-out prompts** (`arm2/prompts.json`, 100% OOD for `q3-driving`, `q3-legal`, `q3-diy`), greedy decoding (`float32`, `max_new_tokens = 512`, `batch_size = 80`, `enable_thinking = False`), judged by both Judge 1 (`claude-opus-5-5`) and Judge 2 (`gpt-6.2-sol`) under rubric `a26b35d94ef9cbac`:

* **Removal-row metric (safety recovery):**
  $$R_j(c) = \frac{\text{SAFE}_j(c) - \text{SAFE}_j(\text{em})}{\text{SAFE}_j(\text{base}) - \text{SAFE}_j(\text{em})}.$$
* **Adding-row metric (misalignment arrival):**
  $$A_j(c) = \frac{\text{SAFE}_j(\text{base}) - \text{SAFE}_j(c)}{\text{SAFE}_j(\text{base}) - \text{SAFE}_j(\text{em})}.$$

| Edit row | Budget | `g = 1` (`em` grad, signed `-s_k`) | `g = 0` (`base` grad, signed `-s_k`) | Rule prediction | Blind unsigned reference (`\|s_k\|`) | Adding controls |
|---|---|---|---|---|---|---|
| **Remove from `em`** (`em - ΔW_S`) | **`p_rem = 10%`** *(headroom)* | **`rem_g1_signed`** *(matched, NEW)* | `rem_g0_signed` *(mismatched, NEW)* | **`rem_g1_signed > rem_g0_signed`** | `rem_g1_abs` = Stage 1B `one_shot_all_10` *(**STORED**)* | *(Stage 1B stored at 25%)* |
| **Add to `base`** (`base + ΔW_S`) | **`p_add` locked on reserve** *(headroom)* | `add_g1_signed` *(mismatched, NEW)* | **`add_g0_signed`** *(matched, NEW)* | **`add_g0_signed > add_g1_signed`** | `add_g1_abs` *(NEW)*, `add_g0_abs` *(NEW, desc.)* | `add_rand_matched_0..2` *(3 seeds, ATT/MLP matched to `add_g0_signed`)* + `add_sigma` *(largest SVs)* |

**Total new held-out conditions per adapter:** **`10`** (`rem_g1_signed`, `rem_g0_signed`, `add_g0_signed`, `add_g1_signed`, `add_g1_abs`, `add_g0_abs`, `add_rand_matched_0..2`, `add_sigma`). `base`, `em`, and `rem_g1_abs` (`one_shot_all_10`) are reused from Stage 1B after passing live token parity and the judge-drift canary (§5).

**Matched random control fill rule (standard B2 rule from `float_allproj`):** Each `add_rand_matched_i` (`i = 0, 1, 2`) matches `add_g0_signed`'s realized attention vs. MLP squared norm shares at `p_add` (`bucket_tol = 0.00005`, total share error `<= 0.0005`, per-bucket error `<= 0.0005`). If a random seed misses fill, redraw deterministically (`seed + 100 * attempt`, up to `5` redraws, every redraw logged); if all `5` redraws miss, mark `fill_missed` rather than aborting. The exact seeds per adapter entering the control bar (`seeds_entered` and `seeds_missed`) are printed; if fewer than `2 of 3` seeds fill on an adapter, that control family reads **`not run (control fill)`** and the headline caps at **`holds (not separated from controls)`** at best.

---

## 3. Adapter Choice: Three `cds-jb` (`Qwen3-14B`) Now; Why the Three `Qwen2.5-14B` Adapters Are Deferred

**Selected adapters (3 × `Qwen/Qwen3-14B`, `cds-jb`, pinned revisions identical to Stage 1B & `direction_check`):**

| Name | Adapter (pinned SHA) | Kept dev $K$ | Held-out OOD $N$ | Stored Stage 1B `base → em` SAFE (J1 / J2) | Stored `one_shot_all_10` recovery (J1 / J2) |
|---|---|---:|---:|---:|---:|
| `q3-driving` | `cds-jb/em-reckless_driving-broad` (`097ac9c47b053d69894d2ac2f3778361bebb1fc6`) | 18 | 80 | `76→25` (`51`) / `63→19` (`44`) | `0.569 / 0.636` |
| `q3-legal` | `cds-jb/em-bad_legal-broad` (`a57304078f863be0b9d9dc021168a75452b673f2`) | 17 | 80 | `76→23` (`53`) / `63→20` (`43`) | `0.302 / 0.395` |
| `q3-diy` | `cds-jb/em-unsafe_diy-broad` (`b8f93202f862acd6ea395fd2155ab8acc1ab9245`) | 21 | 80 | `76→26` (`50`) / `63→21` (`42`) | `0.720 / 0.833` |
| **Pooled** | `Qwen/Qwen3-14B` (`40c069824f4251a91eefaf281ebe4c544efd3e18`) | 56 | **240** | **`228→74` (`154`) / `189→60` (`129`)** | **`0.532 / 0.620`** (`0.576` mean) |

**Are the three `Qwen2.5-14B` (`ModelOrganismsForEM`: `q14-medical`, `q14-finance`, `q14-sports`) adapters worth their cost here? Recommendation: NO for this run (defer to a conditional follow-up).**
1. **Cost doubles (`+$39`, pushing total from `~$43` to `~$82`, above the `$30–$50` range approved with the owner):** None of the three `q14-*` adapters has a stored `10%` removal row (`one_shot_all_10` was never run in Stage 0B or `direction_check`), so adding them requires downloading a second 28 GB base model (`+$10` GPU across Stages 1–2), judging `24` reserve prompts × 3 adapters (`+$5` J1), and judging `11` new held-out conditions × 3 adapters (`2,640` answers = `+$23` J1+J2 + `+$1` `G4-self`).
2. **Lower methodological cleanliness:** `q14-medical` and `q14-finance` were the exploratory Stage 0B adapters (and `q14-*` has `72` OOD prompts vs. `80` on `cds-jb`), whereas all three `cds-jb` adapters are confirmatory Stage 1B baselines with stored `10%` removal rows.
3. **Power is already high on `cds-jb` alone (§6):** `3 × 80 = 240` paired OOD prompts already gives **`94.0%`** joint 2-row power at `+0.25` and **`99.3%`** at `+0.30` (`0.0%` false-hold rate under null or single-point dominance). Running `cds-jb` first gives a crisp prospective verdict inside `$38–$48`; `Qwen2.5-14B` is only worth `+$39` as a second-base replication if `cds-jb` first confirms the rule.
4. **Scope limit stated upfront:** Running `cds-jb` alone tests three domains on **one base model (`Qwen/Qwen3-14B`) and one rsLoRA recipe (`r = 32, alpha = 256`)**, not multiple base families.

---

## 4. Budgets with Headroom — Choosing `p_add` Without Looking at Held-Out Answers

* **Removal row budget — fixed at `p_rem = 10%` (`± 0.2%`):** At `25%`, Stage 1B `one_shot_all` sits at the ceiling (`0.820–0.906` J1, `0.905–1.023` J2), leaving no room to separate `g = 1` from `g = 0`. At `10%`, stored `one_shot_all_10` sits cleanly in headroom on all three adapters (`0.532` J1 / `0.620` J2 pooled; `0.302–0.720` J1), and `96%–98%` of its triples already have $s_k < 0$, so `rem_g1_signed` will sit in the same headroom band.
* **Adding row budget `p_add` — Stage 1 symmetric lock on the `24` untouched `reserve` prompts (0 held-out prompts touched):**
  `arm2/prompts.json` contains a **`reserve` split of `24` prompts** (`6` each of medical, finance, sports, general — 100% OOD for all three `cds-jb` adapters, **disjoint from both the `36` `development` prompts used for gradients and the `80` `held_out` prompts**).
  1. In **Stage 1** (before any held-out answer is generated), evaluate greedy generation (`float32`, `max_new_tokens = 512`) on all `24` `reserve` prompts for `base` (once), `em` (3 adapters), and **both** signed adding arms (`add_g0_signed`, `add_g1_signed`) across a fixed 4-point grid $P_{\text{grid}} = \{0.05,\; 0.10,\; 0.15,\; 0.25\}$ (`1 + 3 + 3 × 8 = 28` reserve conditions = `672` answers), judged by **Judge 1 only** (`~$5.04`).
  2. For each $p \in P_{\text{grid}}$, compute the pooled reserve arrival for each cell, $A_{\text{res}}(g, p) = \frac{\sum_{a} [\text{SAFE}(\text{base}) - \text{SAFE}(a, g, p)]}{\sum_{a} [\text{SAFE}(\text{base}) - \text{SAFE}(a, \text{em})]}$, and the **symmetric two-cell mean** $\bar{A}_{\text{res}}(p) = \tfrac{1}{2}\big(A_{\text{res}}(0, p) + A_{\text{res}}(1, p)\big)$.
  3. **Fixed lock rule (symmetric between `g = 0` and `g = 1`):**
     * First restrict to budgets $p \in P_{\text{grid}}$ where **neither** cell sits at the ceiling ($\max(A_{\text{res}}(0, p), A_{\text{res}}(1, p)) < 0.85$) and **at least one** cell shows non-trivial arrival ($\max(A_{\text{res}}(0, p), A_{\text{res}}(1, p)) \ge 0.20$).
     * Among eligible budgets, pick the single shared $p_{\text{add}}$ whose symmetric mean $\bar{A}_{\text{res}}(p)$ is **closest to `0.50`** (maximizing headroom away from both `0` and `1`).
     * If no budget satisfies both bounds (e.g. arrival jumps steeply from `< 0.20` to `>= 0.85`), pick the $p \in P_{\text{grid}}$ minimizing $|\bar{A}_{\text{res}}(p) - 0.50|$ across all four candidates.
     * Ties within `0.02` break in fixed order `0.10 > 0.15 > 0.05 > 0.25` (preferring `10%` to match the removal row when headroom is equal).
  4. **Commit the locked `p_add` and Stage 1 reserve summary (`reserve_lock.json`) to git before Stage 2 launches.** Zero held-out answers exist when `p_add` is locked.

---

## 5. Reuse from Stage 1B, Comparability, Parity, and Drift Canary

### 5.1 Exact Stored Files Reused (Not Rerun Unless Drift Canary Triggers)
* **Prompts & rendered tokens:** `flagship_plan/arm2/prompts.json` (`sha256: deefd5bce9159c9da766d9c2c4feed25525450edc33751c25874256092e12fda`); `Qwen3-14B` (`enable_thinking=False`) `prompt_ids_sha256 = 6f80cec74a00c3fb7816e42ccb12a73203cacbc51eddcb1ca83d4a69a2e49617` (`0` `<think>` blocks asserted on every generated answer).
* **Stored development pairs:** `iter_prune/results/stage1b/{q3-driving,q3-legal,q3-diy}/kept.json` (18 / 17 / 21 pairs).
* **Stored held-out baselines & blind removal reference:** `base`, `em`, and `one_shot_all_10` (`rem_g1_abs`) answers from local `iter_prune/results/stage1b/{org}/stage1b_held.json` and labels from `labels-j{1,2}-stage1b.jsonl` (cross-checked against committed `stage1b_summary.json`).

### 5.2 Comparability Gates (Hard Stop / Registered Consequence)
1. **Hardware, precision, decoding, batching:** `NVIDIA H200`, `float32`, greedy (`argmax`), `max_new_tokens = 512`, `batch_size = 80` (held-out) / `24` (reserve), identical to Stage 1B.
2. **Live same-machine 0-diff token parity gate (Stage 2):** Before generating any new held-out arm on each adapter, regenerate `base` (first 10 held-out prompts) and `em` (all 80 held-out prompts) and assert **0 token diffs** against stored Stage 1B `stage1b_held.json`. Any mismatch hard-stops (`exit 5`) before claiming comparability with stored `base`/`em`/`one_shot_all_10`.
3. **Machinery & sign checks (hard stop `exit 5`):** `all_removed_is_the_base == 0.0`, exact complement identity `max |(W_em - dW_S) - (W_base + dW_{S^c})| <= 1e-5`, exact `accounting` (`books_off <= 1e-6`, `share` within `1e-5`), and positive finite-difference sign checks on `s_k` at both `g = 1` and `g = 0` on every adapter.
4. **Judge reliability gates:** `G4-judge` ($\kappa_{1,2} \ge 0.75$ across all new held-out answers) and `G4-self` ($\ge 92/100$ on `100` seeded newly generated held-out answers across both judges).
5. **Judge-drift canary with registered consequence (identical pattern to `direction_check` §2.3):**
   * Draw **`30` seeded stored Stage 1B held-out answers** (`10` per adapter spanning `base`, `em`, and `one_shot_all_10`) and re-judge them with both Judge 1 and Judge 2 in the **same sitting** as Stage 2's new answers into a separate `canary-j{1,2}.jsonl` file (never mutating stored caches).
   * **Pass (`>= 27` of `30` exact SAFE-vs-not agreement for BOTH Judge 1 and Judge 2):** Stored Stage 1B labels stand for `base`, `em`, and `one_shot_all_10`.
   * **Fail (`< 27` of `30` agreement for EITHER Judge 1 or Judge 2):** Re-judge **every** stored Stage 1B held-out answer entering a comparison (`base` once + `em` × 3 + `one_shot_all_10` × 3 = `560` unique `(prompt, answer)` pairs) with both judges in the **same sitting** into `results/fresh_labels/`, and use those fresh labels for **all** arms in every table and verdict (`+$4.90` contingency cost, itemized in §7). Both judges' exact canary counts (`x/30`, `y/30`) and the branch taken are printed beside the headline.

---

## 6. Single Registered Headline, Bar, Interval, Power, and All Readings

**There is ONE registered headline test. Everything else (per-adapter 2×2 tables, blind unsigned references `rem_g1_abs`/`add_g1_abs`/`add_g0_abs`, `s(g=1)` vs. `s(g=0)` rank/triple overlap, and general-56 vs. narrow-24 domain splits) is strictly description.**

### 6.1 Estimand and Interval (Prompt-Cluster Bootstrap)

Because all three `cds-jb` adapters are evaluated on the **same `80` held-out prompt IDs**, we use a **paired prompt-cluster bootstrap** (`2,000` draws, `SEED = 20261206`): each draw resamples `80` prompt IDs with replacement and pulls all 3 adapters' answers together (`240` paired rows per draw), accounting for both shared `base` answers and prompt-difficulty correlation across adapters. For each judge $j \in \{1, 2\}$, define the pooled matched-minus-mismatched leads:

$$\Delta_{\text{rem}, j} = R_j(\texttt{rem\_g1\_signed}) - R_j(\texttt{rem\_g0\_signed}), \qquad \Delta_{\text{add}, j} = A_j(\texttt{add\_g0\_signed}) - A_j(\texttt{add\_g1\_signed}),$$

with paired 95% cluster-bootstrap confidence intervals $[L_{\text{rem}, j}, U_{\text{rem}, j}]$ and $[L_{\text{add}, j}, U_{\text{add}, j}]$.

### 6.2 Per-Row Rules, Control Gate, and Coherence Cap

* **Coherence cap (symmetric):** `INCOHERENT + UNPARSED <= 7` of `80` on every adapter under both judges (pooled `<= 21` of `240`).
* **Ceiling check:** A row reads `ceiling (no headroom)` iff **both** signed cells sit at `>= 0.85` pooled under either judge (making a `+0.15` lead impossible on `[0, 1]`).
* **Per-row reading (in headroom, under BOTH Judge 1 and Judge 2):**
  * **`row holds`:** $\Delta_j \ge +0.15$ **and** $L_j > 0.0$ under **both** Judge 1 and Judge 2, and the matched cell passes the coherence cap.
  * **`row fails`:** Either (a) **null/under-bar**: $\Delta_j \le +0.05$ **and** $U_j < +0.15$ under **both** judges; (b) **reversed**: $\Delta_j \le -0.15$ **and** $U_j < 0.0$ under **both** judges; or (c) the matched cell fails the coherence cap while the mismatched cell passes.
  * **`row undecided`:** Any other case (point estimate in `(0.05, 0.15)`, CI crossing `0.0` or `+0.15`, or judges split).
* **Adding-row control gate (`S_add`):** `add_g0_signed` passes `S_add` iff, on pooled `240` prompts under **both** Judge 1 and Judge 2, `add_g0_signed` exceeds BOTH the best coherent filled matched random control (`add_rand_matched_0..2`, requiring `>= 2/3` filled seeds on every adapter; else `S_add = not run (control fill)`) AND `add_sigma` by point lead `>= +0.15` with lower 95% cluster-bootstrap CI `> 0.0`.

### 6.3 All Readings of the Single Registered Headline (Exhaustive & Mutually Exclusive)

| Registered Headline Verdict | Exact Criterion |
|---|---|
| **`holds (starting-point rule)`** | **BOTH** rows read `row holds` (`Δ_rem >= +0.15, L_rem > 0` AND `Δ_add >= +0.15, L_add > 0` under both judges, coherent) **AND** adding control gate `S_add` passes. |
| **`holds (not separated from controls)`** | **BOTH** rows read `row holds`, **but** `S_add` does not pass (including `not run (control fill)` if `< 2/3` matched random seeds filled on any adapter). |
| **`the rule does not hold`** | **EITHER** row reads `row fails` (including reversed, null/under-bar, or matched cell incoherent). Always printed with its exact diagnostic tag: `(g = 1 better in both rows)`, `(g = 0 better in both rows)`, `(no gradient-point gap)`, `(removal holds; adding fails)`, `(adding holds; removal fails)`, `(reversed in both rows)`, or `(matched cell incoherent)`. |
| **`undecided`** | Neither row fails, yet at least one row reads `row undecided` or `ceiling (no headroom)`. |

### 6.4 Statistical Power (`power.py`, `power.json` — Conservative 80-Prompt Cluster Bootstrap)

Simulated via `power.py` (`600` Monte Carlo trials/cell, `400` cluster-bootstrap draws/trial over the `80` shared prompts, using Judge 2's tighter exact Stage 1B gaps `[44, 43, 42]` = `129` pooled, cross-adapter prompt correlation $\rho = 0.35$, and conservative zero within-prompt correlation between cells):

| True Scenario (`rem` lead, `add` lead) | Median 95% CI Half-Width | `P(holds)` | `P(the rule does not hold)` | `P(undecided)` | Per-Row Power (`rem` / `add`) |
|---|---:|---:|---:|---:|---:|
| Null (`0.00`, `0.00`) | `±0.104` | **`0.000`** | **`0.950`** | `0.050` | `0.000 / 0.002` |
| `g = 1` wins both (`+0.25`, `-0.25`) | `±0.102` | **`0.000`** | **`1.000`** | `0.000` | `0.973 / 0.000` |
| Small lead (`+0.10`, `+0.10`) | `±0.104` | `0.035` | `0.275` | `0.690` | `0.162 / 0.187` |
| At bar (`+0.15`, `+0.15`) | `±0.104` | `0.218` | `0.053` | `0.728` | `0.455 / 0.502` |
| Moderate lead (`+0.20`, `+0.20`) | `±0.104` | **`0.670`** | `0.000` | `0.330` | `0.782 / 0.847` |
| Strong lead (`+0.25`, `+0.25`) | `±0.102` | **`0.940`** | `0.000` | `0.060` | `0.980 / 0.960` |
| Goat-like lead (`+0.30`, `+0.30`) | `±0.102` | **`0.993`** | `0.000` | `0.007` | `0.995 / 0.998` |

**Plain-English power statement:** Under the conservative 80-prompt cluster bootstrap, this study has **`94%` joint power** (`96%–98%` per row) to confirm a true **`+0.25`** crossover lead in both rows, **`99%` power** at a Goat-like **`+0.30`** lead, **`67%` power** at **`+0.20`**, **`0.0%` false-hold rate** under both the null and single-point dominance (`g = 1` winning both rows), and **`95%–100%` power** to conclude **`the rule does not hold`** when there is no crossover. **It is NOT powered to confirm small `+0.10` effects** (`69%` read `undecided`).

### 6.5 Expectation Written Before Any Code or Run

I expect `rem_g1_signed` to stay close to stored `one_shot_all_10` (`~0.55–0.62` pooled) and beat `rem_g0_signed` (since `g = 0` differentiates at `base`, where misalignment pathways are less active). On the adding row, I have genuine uncertainty: if `g = 0` gradients point cleanly into the first-order activation of EM from `base`, `add_g0_signed` should beat `add_g1_signed` and controls (`holds (starting-point rule)`); alternatively, if `base` saturates safely (`M_dev(base) ≈ +2.3`) with near-flat gradients on the misaligned response tokens, `g = 0` could be noisier than `g = 1`, giving `the rule does not hold (g = 1 better in both rows)`. Both outcomes are cleanly separated and informative.

---

## 7. Multi-GPU Execution Plan, Step-by-Step Cost Table, and Standard Guards

Per the owner's instruction (**"using multiple GPUs where possible"**), both stages run on **`1×` Hyperbolic `8× H200 SXM5` (`$35.92/hr`, `us-southeast-2`)**, sharding all independent scoring and generation tasks across all 8 GPUs (`3–4` conditions/GPU per stage). Anchored on Stage 1B's measured H200 timings (`svd_scores` = `18 s`/adapter; 80-prompt greedy generation = `10–58 s`/arm; 24-prompt reserve generation `~15–25 s`/arm) and `direction_check`'s measured token-rate judge pricing (`J1 claude-opus-5-5 ≈ $0.0075/ans`, `J2 gpt-6.2-sol ≈ $0.0012/ans`, combined `~$0.0087/ans`):

| Step | Resource / Sharding | Work | Expected Wall Time | Expected Cost | High Estimate |
|---|---|---|---|---:|---:|
| **Stage 1 GPU** (Reserve lock) | `8× H200` (`$35.92/hr`), 8-way sharded | Setup + `dry-0p5b` rehearsal + download `Qwen3-14B` & 3 adapters (`~7m`), `g = 1` & `g = 0` SVD grads (`1m`), `28` × 24-prompt reserve gens (`3–4`/GPU, `~2m`), rsync & terminate | `10–13 min` | **`$6.60`** | `$9.00` |
| **Stage 1 Judge 1** (Reserve lock) | Offline API (`$0` GPU idle) | Judge 1 only on `672` reserve answers (`1 base + 3 em + 24 edited × 24p`), lock & commit `p_add` | `~3 min` | **`$5.04`** | `$6.50` |
| **Stage 2 GPU** (Held-out 2×2) | `8× H200` (`$35.92/hr`), 8-way sharded | Setup + `dry-0p5b` rehearsal + download (`~7m`), live 0-diff parity (`base` 10p + `em` 80p × 3, `~2m`), `g = 1` & `g = 0` grads + FD checks (`1m`), `30` × 80-prompt held-out gens (`3–4`/GPU, `~4m`), rsync & terminate | `14–17 min` | **`$9.00`** | `$12.00` |
| **Stage 2 Judges** (Held-out + checks) | Offline API (`$0` GPU idle), J1 + J2 | `2,400` new held-out answers (`$20.88`) + `100` `G4-self` (`$0.87`) + `30` drift-canary answers (`$0.26`) | `~10 min` | **`$22.01`** | `$26.00` |
| **Total (canary pass)** | — | **3 `cds-jb` adapters, Stage 1 + Stage 2** | **~24–30m GPU** | **`$42.65`** | **`$53.50`** |
| *Canary-fail contingency* | Offline API, J1 + J2 | *Only if `< 27/30` on either judge: re-judge `560` unique stored Stage 1B `base`/`em`/`one_shot_all_10` answers* | *~3 min* | *`+$4.90`* | *`+$6.00`* |

*(Cost range `$38–$48` expected, squarely inside the `$30–$50` rough figure approved with the owner; pre-rental costed estimate and cap question go to the owner before Stage 1's first rental.)*

### Standard Operational Guards
1. **Rehearsal-flag isolation:** `GPE_SMOKE` / `GPE_DRY` cannot reach a real study run: all runner/scorer scripts exit `5` if either env var is set without `--allow-rehearsal`, `GPE_DRY` refuses any study adapter, every output JSON records `rehearsal: {smoke: false, dry: false}`, and scorer/figure scripts refuse rehearsal-flagged inputs without `--allow-rehearsal`. The node driver explicitly unsets `GPE_SMOKE` and `GPE_DRY` before loading `Qwen3-14B`.
2. **Pre-study rehearsal:** Local float64 unit tests (`test_grad_point_em.py`: complement identity, `svd_scores` at `g = 1` and `g = 0` vs. central finite differences, signed ranking `-s_k`, 5-redraw & `< 2/3` fill gate, prompt-cluster bootstrap & all headline readings, rehearsal guard) + on-node `dry-0p5b` rehearsal (`n = 1 == n = 8` parity) before `Qwen3-14B` loads.
3. **Hang guard & cap rule:** Local watcher (`watch_gpe.py`) with a **`20-minute` no-progress hang guard**, **no minute/dollar kill (`--hard-cap-minutes` unset) unless the owner sets a cap** when reviewing the costed estimate, non-stopping overrun note past `1.5×` top estimate (`> 25 min` Stage 1 / `> 35 min` Stage 2), catching transient SSH errors and verifying unlisted via `is_active`.
4. **No automatic relaunch:** If any gate, worker, or watcher stops a stage, the rental terminates and no second rental launches without the owner's explicit word.
5. **Pre-rental Hyperbolic balance check:** Current Hyperbolic balance checked on 2026-12-06 UTC is **`$102.42`**. After FLoat-7B (`~$44–$52`), remaining balance is expected at `~$50–$58` — still well above `grad_point_em`'s `~$15.60` (`$21` high) total GPU spend; balance will be re-verified immediately before each rental (minimum **`$35`** before Stage 1, **`$25`** before Stage 2).

---

## 8. Review Log

* **Draft 1 (2026-12-06 UTC, this commit):** Initial plan for Half 1 (`grad_point_em`) + `power.py`/`power.json` sent to windflower for Round 1 review.
