# Part 2 Results: Dense Full-Rank SVD Weight-Gradient Selection on FLoat-7B

**Frozen plan:** [`PLAN.md`](PLAN.md) (`8d78859` design approved by windflower on 2026-12-03 UTC; `296160e` freeze check confirmed by windflower on 2026-12-06 UTC).
**Completed:** `2026-12-06 22:10:57 UTC` (`results/part2_float/float/COMPLETE`), all `140` sets / `208` held-out conditions (`6,496` tasks in `928` disjoint contexts; `cap1_active = false`, `cap5_active = false`, `redraws = 0`, `fill_missed = 0`).

---

## Top Summary (Mandatory Scope Statements & Sole Headline First)

> * **NOT BLIND, AND NOT INDEPENDENT OF GOAT-7B:** FLoat-7B shares `Llama-7B` (`huggyllama/llama-7b`) and `tiedong/goat` with Goat-7B (one training set seen twice: dense full fine-tune vs LoRA), and was previously characterised in `../cmap_check/RESULTS.md` and `../removal_check/RESULTS.md`.
> * **NOT the "remove a behaviour, keep a skill" test:** The measured quantity is FLoat-7B's entity-tracking side gain itself (`Llama-7B 0.6813 → FLoat-7B 0.8094`, `+0.1281`); there is no separate retained skill evaluated alongside removing an unwanted behaviour.

### Pre-Registered Sole Headline (`P1-abs` at `p = 0.05`, read with `S1-abs`)

**`P1-abs` at `p = 0.05` reads `holds (gradient)`** (`S1-abs = holds`, `S2-abs = holds`, overall `P1-abs = holds (gradient)`): Stage 1's exact blind selector (`one_shot_all`, unsigned `|grad|` evaluated at `F`, `0` changes from Stage 1) carried **`0.654`** (`acc = 0.7651`) against faithful whole-head `eap@0.05` **`0.234`** (`acc = 0.7114`, headroom `< 0.75`), a paired lead of **`+0.419 [+0.361, +0.480]`** (`+0.589` over `rand_all`, `+0.573` over `rand_proj_matched`, `+0.456` over `rand_band_proj`).

* **At `10%` (second headroom budget, `eap = 0.548`):** `one_shot_all@0.10` also clears `holds (gradient)` (`0.963` vs `0.548`, lead **`+0.415 [+0.356, +0.471]`**, `S1-abs = holds`, `S2-abs = holds`). At `25%` (`eap = 1.000`, ceiling), `P1-abs` reads `ceiling (tie)`.
* **Pre-registered divergence rule & what this does to the reading of Goat-7B (and no more):** The divergence rule is **NOT triggered** (`divergence_triggered = false`). **Pre-registered expectation (`PLAN.md` §5, written before code or run):** we expected unsigned `|grad|` (`one_shot_all` at `F`) to read `fails (EAP-IG is as good or better)` at `5%` and `10%`, matching `absgrad@p* = -0.061` and Goat-7B's failure; it instead held cleanly at both budgets. That reverses the Goat-7B outcome on the same base model (`Llama-7B`) and the same training data (`tiedong/goat`): FLoat-7B is not independent of Goat-7B, so this result **neither confirms unsigned `|grad|` on skills in general nor leaves "it fails on skills" standing**.
* **Post-hoc description after the fact (not a tested cause):** Fresh whole-head unsigned gradient (`grad_head_abs`) still failed at every headroom budget (`-0.185` at `5%`, `-0.061` at `10%`, `-0.061` at `p*`), reproducing `removal_check`; rank-1 unsigned beat whole-head unsigned by `+0.839` raw at `5%` and `+1.024` raw at `10%`. On FLoat-7B's dense full-rank delta (`524,288` triples), `max_single_triple` is `0.00138` (`0.14%`), versus `2.23%` on Goat-7B's LoRA. Both candidate explanations (rank-1 grain and absence of a single dominant piece) are post-hoc descriptions of the difference from Goat-7B, not pre-registered tests.
* **Signed arms overshoot the fine-tune itself — do not read `holds` on a signed line as "locates FLoat's change":** Every signed arm (`one_shot_all_signed`, `one_shot_all_signed_basegrad`, `iter*_signed_add`) was scored on the `500`-task entity-tracking development split and evaluated on the `6,496`-task (`928` disjoint contexts) held-out split, and carries **more than the whole fine-tune**: raw `carried = +1.44` to `+2.06` at `5%–10%` (`acc = 0.8655` to `0.9446`, and `0.9477` / `0.9815` with `iter_add`, against full FLoat-7B's `0.8094`), while removing the same signed pieces collapses FLoat-7B far below `Llama-7B` (`acc = 0.1073` to `0.0106`, `breaks = 1`). That is an **overshoot**, not transplanting FLoat's skill: the signed gradient chooses pieces by their first-order effect on this task's own objective and ends well above the fine-tuned model they came from (whereas unsigned `|grad|` stays inside `[base, FLoat]`: `0.765–0.805` transplant, `0.688–0.669` removal, `breaks = 0`).
* **Pure re-scoring without any piece-cap confound (`cap1_active = false`, `cap5_active = false`, `0` skips and `0.0` filler in every round):**
  * **Unsigned `|grad|` at `5%`:** Both same-point iterative schedules read **`holds (re-scoring)`** — `P2a-abs` (`iter5x1_all`: `0.838` vs `0.654`, lead **`+0.184 [+0.147, +0.225]`**, `dM = +0.0271`) and `P2b-abs` (`iter5x1_all_add`: `0.752` vs `0.538`, lead **`+0.214 [+0.174, +0.255]`**, `dM = +0.1093`).
  * **Signed `+grad`:** One-shot already reaches the `1.000` clipped ceiling (and overshoots FLoat) at `5%` at both `F` (`acc = 0.8655`, raw `+1.438`, `M = -0.5239`) and `B` (`acc = 0.9058`, raw `+1.752`, `M = -0.3921`), so `P2a-signed` and `P2b-signed` enter the ceiling branch (`overall = N/A (all registered budgets at ceiling)`). Within that ceiling branch at `5%`, additive re-scoring at `B` (`P2b-signed`, `iter5x1_all_signed_add`) reads **`holds (margin only, re-scoring)`** (`acc = 0.9477`, raw `+2.079`, `dM = +0.1406 [+0.1365, +0.1447]`), whereas removal-side re-scoring at `F` (`P2a-signed`, `iter5x1_all_signed`) reads **`ceiling (regression) (scored below base)`** (`acc = 0.8019`, `carried_01 = 0.941`, `dM = -0.3520`) after breaking FLoat's dev accuracy down to `0.008` by round 5.
* **Starting-point 2×2 check is split by sign (descriptive; put together since the misalignment half tests signed only):**
  * **Signed `+grad` — matched starting point wins in both rows** at every budget (`2.5%–25%`) and both grains (with modest `F`-vs-`B` set overlap: `norm_ov = 0.610–0.676`, Jaccard `0.354–0.406`): adding to `B` favors `g = 0` (`B`) (`0.9058` vs `0.8655` at `5%`, `M = -0.392` vs `-0.524`; head grain `0.752` vs `0.522`), while removing from `F` favors `g = 1` (`F`) (`acc = 0.1073` vs `0.1929` at `5%`, `M = -4.849` vs `-3.953`; head grain `0.5770` vs `0.6432`).
  * **Unsigned `|grad|` — the fine-tune point `F` is ahead in both rows** at the registered budgets (`5%` transplant: `0.654` at `F` vs `0.538` at `B`; `10%`: `0.963` vs `0.858`; `5%` removal: `rem +0.950` at `F` vs `+0.844` at `B`; `10%`: `+1.099` vs `+0.978`; `B` leads unsigned only at `2.5%`). The starting-point pattern on FLoat is therefore specific to the signed linear expansion, not unsigned magnitude ranking.

### Operational Audit, Dense-Build Timings, Spend vs Estimate & Rental Termination

* **All gates & machinery passed (`rehearsal = {smoke: false, cpu: false}`):**
  * `G-norm = PASS`: `total_all = 1,299.18`, `total_att = 1,292.68`, `outside_norm = 6.50`, `share_in_heads = 0.9950`, `share_lower_half = 0.4264`, `p_c = p* = 0.1200`, `524,288` triples (`0` zero triples), `max_single_triple = 0.00138` at `(29, k_proj, 0)` (`0` triples `> 0.01`, `0 > 0.012`, `0 > 0.05`, `0 > 0.052`), `max_recon_abs_err = 5.80e-14`, `complement_max_abs_err = 7.45e-09`, `sig2_rel_err = 2.49e-12`, `head_sum_err = 0.0`, `svd_manifest_sha256 = 45a243564b04762f055568649a829d21953411bef891e1fa0ab5f37c704ed996`.
  * `G-setup = True`, `G-gain = True` (`Llama-7B 0.6813 → FLoat-7B 0.8094`, `+0.1281`; `1,095` gained tasks, `263` lost tasks; off-object `0.0242 → 0.0072`), `G-faith = 0.7855` (`contribution_space = 0.7774`, `unfaithful = False`), `G-cut = 1.08e-4` (`max = 1.55e-4`, `cut = False`), `sign` (`fd_float_ok = True`, `fd_base_ok = True`, `eap_top_gt_bot = True`, `patch_first = +0.0870 > 0`), `machinery.ok = True` (`all_heads_removed_equals_base_att_max_logit_diff = 0.0`, `full_svd_vs_exact_att_max_logit_diff = 2.86e-5`, `tuned_vs_base_max_logit_diff = 16.74`).
  * **8-GPU parity & on-node rehearsal:** All 8 GPUs identical `NVIDIA H200` (`143,771 MiB`), `unedited_identical = True`, `edited_identical = True`. On-node small-model dense-SVD rehearsal passed before loading FLoat-7B (`the sharded run is the unsharded one (248 conditions, max score diff 0.000e+00, max M_held diff 0.000e+00, svd_manifest=a948af14a041, sets=859d632e263d, median build_seconds=0.0032s)`).
  * **Set-fill & dense-build timings (Note 3):** `sets.sha256 = 5705594582666bf1d5ff476b9b57d9d17c1632012d9402fb1d1167da93857897` (`140` sets, `208` conditions = `26`/GPU exact, `0` redraws, `0` fill misses). Measured `build_seconds` across all `208` conditions: `min = 0.004 s` (head-grain), `median = 3.472 s` (dense SVD), `max = 4.247 s` — faster than the `+4–9 s` budgeted allowance (`106–109 s`/condition total).
  * **Pinned revisions:** `huggyllama/llama-7b@4782ad278652c7c71b72204d462d6d01eaaf7549`, `nikhil07prakash/float-7b@de609e8cc96d0f9ffa697e06247d2c07cab2f097`, `hf-internal-testing/llama-tokenizer@d02ad6cb9dd2c2296a6332199fa2fdca5938fef0`.
* **Spend vs estimate & termination:**
  * **Rental `redacted-rental-id` (`1×` `8× H200 SXM5`, `us-southeast-2`, `$35.92/hr`, `$0` judges):** `created_at = 2026-12-06T20:57:32.658Z`, `started_at = 2026-12-06T20:57:45.024Z`, `terminated_at = 2026-12-06T22:11:28.038Z` (**`73.72 min`** = `1.2286 hrs`, **`$44.13`** prorated — at the bottom edge of the `$44–$49` / `73–82 min` estimate, top `$52`).
  * Pre-rental balance `$102.42` → immediate post-termination balance `$65.15` (`$37.27` settled immediately; `~$58.29` expected once the final billing tick settles). Confirmed **`status = Terminated`** via `get-rental-details(redacted-rental-id)` and **`0` active rentals** via `list-user-instances`.

---

## Figures

* [`fig1_float_budget_curve.svg`](results/part2_float/float/figures/fig1_float_budget_curve.svg) — Budget curve `0% → 2.5% → 5% → 10% → p* (12.0%) → 25%` (`carried_01` + raw uncapped stems for all registered arms, `grad_head_*`, `lower`, `sigma_all`, and all individual control seeds).
* [`fig2_float_per_budget.svg`](results/part2_float/float/figures/fig2_float_per_budget.svg) — Per-budget transplant panels (`5%`, `10%`, `25%`) plus descriptive removal panel.

---

## Block 1 (FIRST — HEADLINE): Unsigned `|grad|` at `F` (`changes_from_Stage1_blind = 0: []`; `+1` `['rounds']` for `iter`)

Paired context bootstrap (`2,000` draws over `928` disjoint contexts, seed `20261202`), `carried_01 = clip(carried, 0, 1)` inside every draw. All control families entered `3/3` seeds (`seeds_missed = []`, `0` redraws, `0` flagged `breaks`).

| Budget | Regime (`eap` / `os`) | Test | Changes | Candidate (`carried_01` / raw) | Comparator (`carried_01` / raw) | Paired Lead `[95% CI]` | `S1` / `S2` | Verdict |
|---|---|---|---|---|---|---|---|---|
| **`0.05` (PRIMARY)** | headroom (`0.234`) | **`P1-abs` (HEADLINE)** | `0: []` | `one_shot_all` (`0.654` / `+0.654`) | `eap` (`0.234` / `+0.234`) | **`+0.419 [+0.361, +0.480]`** | `holds` / `holds` | **`holds (gradient)`** |
| `0.05` | headroom (`0.234`) | `P1b_rem-abs` | `1: ['rounds']` | `iter5x1_all` (`0.838` / `+0.838`) | `eap` (`0.234` / `+0.234`) | `+0.603 [+0.544, +0.672]` | `holds` / `holds` | `holds (gradient)` |
| `0.05` | headroom (`0.654`) | **`P2a-abs`** | `1: ['rounds']` | `iter5x1_all` (`0.838`) | `one_shot_all` (`0.654`) | **`+0.184 [+0.147, +0.225]`** (`dM +0.0271 [+0.0235, +0.0308]`) | — | **`holds (re-scoring)`** |
| `0.10` | headroom (`0.548`) | `P1-abs` | `0: []` | `one_shot_all` (`0.963` / `+0.963`) | `eap` (`0.548` / `+0.548`) | **`+0.415 [+0.356, +0.471]`** | `holds` / `holds` | **`holds (gradient)`** |
| `0.10` | headroom (`0.548`) | `P1b_rem-abs` | `1: ['rounds']` | `iter2x5_all` (`1.000` / `+1.013`) | `eap` (`0.548` / `+0.548`) | `+0.452 [+0.396, +0.496]` | `holds` / `holds` | `holds (gradient)` |
| `0.10` | ceiling (`0.963`) | `P2a-abs` | `1: ['rounds']` | `iter2x5_all` (`1.000` / `+1.013`) | `one_shot_all` (`0.963`) | `+0.037 [+0.000, +0.072]` (`dM +0.0106 [+0.0064, +0.0145]`) | — | `ceiling (non-inferior, no margin gain)` |
| `0.25` | ceiling (`1.000`) | `P1-abs` | `0: []` | `one_shot_all` (`1.000` / `+1.097`) | `eap` (`1.000` / `+1.053`) | `+0.000 [+0.000, +0.011]` | `holds` / `undecided` | `ceiling (tie)` |
| `0.25` | ceiling (`1.000`) | `P1b_rem-abs` | `1: ['rounds']` | `iter5x5_all` (`1.000` / `+1.048`) | `eap` (`1.000` / `+1.053`) | `+0.000 [+0.000, +0.011]` | `holds` / `undecided` | `ceiling (tie) (scored below base)` |
| `0.25` | ceiling (`1.000`) | `P2a-abs` | `1: ['rounds']` | `iter5x5_all` (`1.000` / `+1.048`) | `one_shot_all` (`1.000` / `+1.097`) | `+0.000 [+0.000, +0.000]` (`dM -0.0312 [-0.0338, -0.0286]`) | — | `ceiling (non-inferior, no margin gain) (scored below base)` |

**Overall Block 1 verdicts (basis: primary `0.05` headroom):** `P1-abs` = **`holds (gradient)`**; `P1b_rem-abs` = **`holds (gradient)`**; `P2a-abs` = **`holds (re-scoring)`**.

**Individual control seeds (`seeds_entered = 3/3`, `seeds_missed = 0` for every family):**
* `0.05`: `rand_all = 0.065 / 0.000 (-0.018) / 0.000 (-0.029)`; `rand_proj_matched_abs = 0.081 / 0.000 (-0.130) / 0.077`; `rand_band_proj_abs = 0.137 / 0.198 / 0.020`; `sigma_all = 0.000 (-0.042)`; `lower = 0.332`.
* `0.10`: `rand_all = 0.168 / 0.131 / 0.008`; `rand_proj_matched_abs = 0.000 (-0.012) / 0.000 (-0.017) / 0.022`; `rand_band_proj_abs = 0.072 / 0.119 / 0.067`; `sigma_all = 0.111`; `lower = 0.000 (-0.077)`.
* `0.25`: `rand_all = 0.186 / 0.118 / 0.183`; `rand_proj_matched_abs = 0.236 / 0.000 (-0.099) / 0.225`; `rand_band_proj_abs = 0.337 / 0.561 / 0.300`; `sigma_all = 0.505`; `lower = 0.825`.

---

## Block 2 (SECOND): Unsigned `|grad|` at `B` (`changes_from_Stage1_blind = 1: ['eval_point']`; `+1` `['rounds']` for `iter`)

| Budget | Regime (`eap` / `os`) | Test | Changes | Candidate (`carried_01` / raw) | Comparator (`carried_01` / raw) | Paired Lead `[95% CI]` | `S1` / `S2` | Verdict |
|---|---|---|---|---|---|---|---|---|
| `0.05` | headroom (`0.234`) | `P1_base-abs` | `1: ['eval_point']` | `one_shot_all_basegrad` (`0.538` / `+0.538`) | `eap` (`0.234`) | `+0.304 [+0.242, +0.368]` | `holds` / `undecided` | `holds (gradient)` |
| `0.05` | headroom (`0.234`) | `P1b_add-abs` | `2: ['eval_point', 'rounds']` | `iter5x1_all_add` (`0.752` / `+0.752`) | `eap` (`0.234`) | `+0.518 [+0.459, +0.578]` | `holds` / `holds` | `holds (gradient)` |
| `0.05` | headroom (`0.538`) | **`P2b-abs`** | `2: ['eval_point', 'rounds']` | `iter5x1_all_add` (`0.752`) | `one_shot_all_basegrad` (`0.538`) | **`+0.214 [+0.174, +0.255]`** (`dM +0.1093 [+0.1052, +0.1136]`) | — | **`holds (re-scoring)`** |
| `0.10` | headroom (`0.548`) | `P1_base-abs` | `1: ['eval_point']` | `one_shot_all_basegrad` (`0.858` / `+0.858`) | `eap` (`0.548`) | `+0.310 [+0.250, +0.366]` | `holds` / `holds` | `holds (gradient)` |
| `0.10` | headroom (`0.548`) | `P1b_add-abs` | `2: ['eval_point', 'rounds']` | `iter2x5_all_add` (`1.000` / `+1.002`) | `eap` (`0.548`) | `+0.452 [+0.393, +0.493]` | `holds` / `holds` | `holds (gradient)` |
| `0.10` | ceiling (`0.858`) | `P2b-abs` | `2: ['eval_point', 'rounds']` | `iter2x5_all_add` (`1.000` / `+1.002`) | `one_shot_all_basegrad` (`0.858`) | `+0.142 [+0.094, +0.171]` (`dM +0.0067 [+0.0030, +0.0106]`) | — | `ceiling (non-inferior, no margin gain)` |
| `0.25` | ceiling (`1.000`) | `P1_base-abs` | `1: ['eval_point']` | `one_shot_all_basegrad` (`0.989` / `+0.989`) | `eap` (`1.000` / `+1.053`) | `-0.011 [-0.045, +0.000]` | `holds` / `undecided` | `ceiling (tie)` |
| `0.25` | ceiling (`1.000`) | `P1b_add-abs` | `2: ['eval_point', 'rounds']` | `iter5x5_all_add` (`1.000` / `+1.064`) | `eap` (`1.000` / `+1.053`) | `+0.000 [+0.000, +0.011]` | `holds` / `undecided` | `ceiling (tie)` |
| `0.25` | ceiling (`0.989`) | `P2b-abs` | `2: ['eval_point', 'rounds']` | `iter5x5_all_add` (`1.000` / `+1.064`) | `one_shot_all_basegrad` (`0.989`) | `+0.011 [+0.000, +0.046]` (`dM +0.0531 [+0.0503, +0.0558]`) | — | `holds (margin only, re-scoring)` |

**Overall Block 2 verdicts:** `P1_base-abs` = `holds (gradient)`; `P1b_add-abs` = `holds (gradient)`; `P2b-abs` = `holds (re-scoring)`.

**Individual control seeds (`seeds_entered = 3/3`, `seeds_missed = 0`):**
* `0.05`: `rand_proj_matched_abs_base = 0.011 / 0.000 (-0.007) / 0.050`; `rand_band_proj_abs_base = 0.000 (-0.028) / 0.145 / 0.127`.
* `0.10`: `rand_proj_matched_abs_base = 0.151 / 0.000 (-0.042) / 0.013`; `rand_band_proj_abs_base = 0.292 / 0.145 / 0.000 (-0.037)`.
* `0.25`: `rand_proj_matched_abs_base = 0.344 / 0.267 / 0.203`; `rand_band_proj_abs_base = 0.814 / 0.371 / 0.496`.

---

## Block 3 (THIRD): Signed `+grad` at `F` (`changes_from_Stage1_blind = 1: ['sign']`; `+1` `['rounds']` for `iter`)

| Budget | Regime (`eap` / `os`) | Test | Changes | Candidate (`carried_01` / raw) | Comparator (`carried_01` / raw) | Paired Lead `[95% CI]` | `S1` / `S2` | Verdict |
|---|---|---|---|---|---|---|---|---|
| `0.05` | headroom (`0.234`) | `P1-signed` | `1: ['sign']` | `one_shot_all_signed` (`1.000` / `+1.438`) | `eap` (`0.234`) | **`+0.766 [+0.726, +0.804]`** | `holds` / `holds` | `holds (gradient)` |
| `0.05` | headroom (`0.234`) | `P1b_rem-signed` | `2: ['sign', 'rounds']` | `iter5x1_all_signed` (`0.941` / `+0.941`) | `eap` (`0.234`) | `+0.707 [+0.644, +0.770]` | `holds` / `holds` | `holds (gradient) (scored below base)` |
| `0.05` | ceiling (`1.000`) | `P2a-signed` | `2: ['sign', 'rounds']` | `iter5x1_all_signed` (`0.941`) | `one_shot_all_signed` (`1.000` / `+1.438`) | `-0.059 [-0.124, +0.000]` (`dM -0.3520 [-0.3576, -0.3466]`) | — | **`ceiling (regression) (scored below base)`** |
| `0.10` | headroom (`0.548`) | `P1-signed` | `1: ['sign']` | `one_shot_all_signed` (`1.000` / `+1.840`) | `eap` (`0.548`) | `+0.452 [+0.400, +0.502]` | `holds` / `holds` | `holds (gradient)` |
| `0.10` | headroom (`0.548`) | `P1b_rem-signed` | `2: ['sign', 'rounds']` | `iter2x5_all_signed` (`1.000` / `+1.453`) | `eap` (`0.548`) | `+0.452 [+0.400, +0.502]` | `holds` / `holds` | `holds (gradient) (scored below base)` |
| `0.10` | ceiling (`1.000`) | `P2a-signed` | `2: ['sign', 'rounds']` | `iter2x5_all_signed` (`1.000` / `+1.453`) | `one_shot_all_signed` (`1.000` / `+1.840`) | `+0.000 [+0.000, +0.000]` (`dM -0.2241 [-0.2306, -0.2176]`) | — | `ceiling (non-inferior, no margin gain) (scored below base)` |
| `0.25` | ceiling (`1.000`) | `P1-signed` | `1: ['sign']` | `one_shot_all_signed` (`1.000` / `+2.135`) | `eap` (`1.000` / `+1.053`) | `+0.000 [+0.000, +0.011]` | `holds` / `undecided` | `ceiling (tie)` |
| `0.25` | ceiling (`1.000`) | `P1b_rem-signed` | `2: ['sign', 'rounds']` | `iter5x5_all_signed` (`1.000` / `+1.126`) | `eap` (`1.000` / `+1.053`) | `+0.000 [+0.000, +0.011]` | `holds` / `undecided` | `ceiling (tie) (scored below base)` |
| `0.25` | ceiling (`1.000`) | `P2a-signed` | `2: ['sign', 'rounds']` | `iter5x5_all_signed` (`1.000` / `+1.126`) | `one_shot_all_signed` (`1.000` / `+2.135`) | `+0.000 [+0.000, +0.000]` (`dM -0.5025 [-0.5160, -0.4882]`) | — | `ceiling (non-inferior, no margin gain) (scored below base)` |

**Overall Block 3 verdicts:** `P1-signed` = `holds (gradient)`; `P1b_rem-signed` = `holds (gradient) (scored below base)`; `P2a-signed` = `N/A (all registered budgets at ceiling)` (`0.05` = `ceiling (regression) (scored below base)`).

**Individual control seeds (`seeds_entered = 3/3`, `seeds_missed = 0`):**
* `0.05`: `rand_proj_matched_signed = 0.020 / 0.209 / 0.189`; `rand_band_proj_signed = 0.010 / 0.071 / 0.061`.
* `0.10`: `rand_proj_matched_signed = 0.093 / 0.089 / 0.000 (-0.101)`; `rand_band_proj_signed = 0.315 / 0.166 / 0.000 (-0.044)`.
* `0.25`: `rand_proj_matched_signed = 0.319 / 0.148 / 0.250`; `rand_band_proj_signed = 0.000 (-0.010) / 0.096 / 0.429`.

---

## Block 4 (FOURTH): Signed `+grad` at `B` (`changes_from_Stage1_blind = 2: ['sign', 'eval_point']`; `+1` `['rounds']` for `iter`)

| Budget | Regime (`eap` / `os`) | Test | Changes | Candidate (`carried_01` / raw) | Comparator (`carried_01` / raw) | Paired Lead `[95% CI]` | `S1` / `S2` | Verdict |
|---|---|---|---|---|---|---|---|---|
| `0.05` | headroom (`0.234`) | `P1_base-signed` | `2: ['sign', 'eval_point']` | `one_shot_all_signed_basegrad` (`1.000` / `+1.752`) | `eap` (`0.234`) | **`+0.766 [+0.726, +0.804]`** | `holds` / `holds` | `holds (gradient)` |
| `0.05` | headroom (`0.234`) | `P1b_add-signed` | `3: ['sign', 'eval_point', 'rounds']` | `iter5x1_all_signed_add` (`1.000` / `+2.079`) | `eap` (`0.234`) | `+0.766 [+0.726, +0.804]` | `holds` / `holds` | `holds (gradient)` |
| `0.05` | ceiling (`1.000`) | **`P2b-signed`** | `3: ['sign', 'eval_point', 'rounds']` | `iter5x1_all_signed_add` (`1.000` / `+2.079`) | `one_shot_all_signed_basegrad` (`1.000` / `+1.752`) | `+0.000 [+0.000, +0.000]` (**`dM +0.1406 [+0.1365, +0.1447]`**) | — | **`holds (margin only, re-scoring)`** |
| `0.10` | headroom (`0.548`) | `P1_base-signed` | `2: ['sign', 'eval_point']` | `one_shot_all_signed_basegrad` (`1.000` / `+2.055`) | `eap` (`0.548`) | `+0.452 [+0.400, +0.502]` | `holds` / `holds` | `holds (gradient)` |
| `0.10` | headroom (`0.548`) | `P1b_add-signed` | `3: ['sign', 'eval_point', 'rounds']` | `iter2x5_all_signed_add` (`1.000` / `+1.964`) | `eap` (`0.548`) | `+0.452 [+0.400, +0.502]` | `holds` / `holds` | `holds (gradient)` |
| `0.10` | ceiling (`1.000`) | `P2b-signed` | `3: ['sign', 'eval_point', 'rounds']` | `iter2x5_all_signed_add` (`1.000` / `+1.964`) | `one_shot_all_signed_basegrad` (`1.000` / `+2.055`) | `+0.000 [+0.000, +0.000]` (`dM +0.0026 [-0.0093, +0.0138]`) | — | `ceiling (non-inferior, no margin gain)` |
| `0.25` | ceiling (`1.000`) | `P1_base-signed` | `2: ['sign', 'eval_point']` | `one_shot_all_signed_basegrad` (`1.000` / `+2.263`) | `eap` (`1.000` / `+1.053`) | `+0.000 [+0.000, +0.011]` | `holds` / `undecided` | `ceiling (tie)` |
| `0.25` | ceiling (`1.000`) | `P1b_add-signed` | `3: ['sign', 'eval_point', 'rounds']` | `iter5x5_all_signed_add` (`1.000` / `+2.344`) | `eap` (`1.000` / `+1.053`) | `+0.000 [+0.000, +0.011]` | `holds` / `undecided` | `ceiling (tie)` |
| `0.25` | ceiling (`1.000`) | `P2b-signed` | `3: ['sign', 'eval_point', 'rounds']` | `iter5x5_all_signed_add` (`1.000` / `+2.344`) | `one_shot_all_signed_basegrad` (`1.000` / `+2.263`) | `+0.000 [+0.000, +0.000]` (`dM +0.0368 [+0.0309, +0.0432]`) | — | `ceiling (non-inferior, no margin gain)` |

**Overall Block 4 verdicts:** `P1_base-signed` = `holds (gradient)`; `P1b_add-signed` = `holds (gradient)`; `P2b-signed` = `N/A (all registered budgets at ceiling)` (`0.05` = `holds (margin only, re-scoring)`).

**Individual control seeds (`seeds_entered = 3/3`, `seeds_missed = 0`):**
* `0.05`: `rand_proj_matched_signed_base = 0.000 (-0.037) / 0.000 (-0.030) / 0.023`; `rand_band_proj_signed_base = 0.000 (-0.014) / 0.133 / 0.133`.
* `0.10`: `rand_proj_matched_signed_base = 0.000 (-0.023) / 0.000 (-0.008) / 0.095`; `rand_band_proj_signed_base = 0.020 / 0.238 / 0.083`.
* `0.25`: `rand_proj_matched_signed_base = 0.135 / 0.375 / 0.008`; `rand_band_proj_signed_base = 0.230 / 0.231 / 0.363`.

---

## Block 5 (Description): Diagnostics, 2×2 Starting-Point Check, Grain-vs-Signal, Schedules & Removal

### 5.1 Grain-vs-Signal, `0.025` Curve, `p* = 0.1200`, and `outside/fixed` (Transplant)

| Arm | `0.025` (`acc` / raw / `M`) | `0.05` (`acc` / raw / `M`) | `0.10` (`acc` / raw / `M`) | `p* = 0.120` (`acc` / raw / `M`) | `0.25` (`acc` / raw / `M`) |
|---|---|---|---|---|---|
| `eap` (whole-head) | `0.6932` / `+0.093` / `-1.668` | `0.7114` / `+0.234` / `-1.526` | `0.7515` / `+0.548` / `-1.212` | `0.7649` / `+0.653` / `-1.092` | `0.8162` / `+1.053` / `-0.794` |
| `grad_head_abs` (`F`, head) | `0.6449` / `-0.285` / `-1.869` | `0.6576` / `-0.185` / `-1.806` | `0.6735` / `-0.061` / `-1.629` | `0.6735` / `-0.061` / `-1.598` | `0.7409` / `+0.465` / `-1.154` |
| `grad_head_signed` (`F`, head) | `0.7300` / `+0.380` / `-1.392` | `0.7482` / `+0.522` / `-1.233` | `0.7939` / `+0.879` / `-0.930` | `0.8040` / `+0.958` / `-0.856` | `0.8373` / `+1.218` / `-0.569` |
| `grad_head_signed_basegrad` (`B`, head) | `0.7394` / `+0.453` / `-1.339` | `0.7777` / `+0.752` / `-1.061` | `0.8251` / `+1.123` / `-0.759` | — | `0.8758` / `+1.518` / `-0.435` |
| `one_shot_all` (`F`, rank-1 `\|g\|`) | `0.7238` / `+0.332` / `-1.453` | `0.7651` / `+0.654` / `-1.131` | `0.8046` / `+0.963` / `-0.959` | `0.8097` / `+1.002` / `-0.926` | `0.8219` / `+1.097` / `-0.734` |
| `one_shot_all_basegrad` (`B`, rank-1 `\|g\|`) | `0.7437` / `+0.487` / `-1.253` | `0.7503` / `+0.538` / `-1.238` | `0.7913` / `+0.858` / `-0.942` | — | `0.8080` / `+0.989` / `-0.783` |
| `one_shot_all_signed` (`F`, rank-1 `+g`) | `0.8294` / `+1.156` / `-0.820` | `0.8655` / `+1.438` / `-0.524` | `0.9170` / `+1.840` / `-0.262` | `0.9296` / `+1.939` / `-0.218` | `0.9547` / `+2.135` / `-0.139` |
| `one_shot_all_signed_basegrad` (`B`, rank-1 `+g`) | **`0.8387` / `+1.228` / `-0.728`** | **`0.9058` / `+1.752` / `-0.392`** | **`0.9446` / `+2.055` / `-0.206`** | — | **`0.9712` / `+2.263` / `-0.099`** |
| `lower` (depth control) | `0.6972` / `+0.124` / `-1.736` | `0.7238` / `+0.332` / `-1.635` | `0.6715` / `-0.077` / `-1.873` | — | `0.7869` / `+0.825` / `-1.427` |
| `sigma_all` (largest `σ_k`) | `0.6793` / `-0.016` / `-1.788` | `0.6760` / `-0.042` / `-1.789` | `0.6955` / `+0.111` / `-1.654` | — | `0.7460` / `+0.505` / `-1.279` |

`outside/fixed` (`share = 0.0050`, all non-attention weights): transplant `acc = 0.6817` (`raw = +0.0024`, `M = -1.8161`), removal `acc = 0.8103` (`rem = -0.0072`, `M = -0.6588`) — confirming FLoat-7B's entity-tracking gain sits inside the four attention projections (`99.50%` of delta norm).

### 5.2 Per-Round Schedule Diagnostics & Overlaps

Zero skips (`skipped_count = 0`) and zero filler (`filler_norm_share = 0.0`) occurred in every round of every schedule (`cap1_active = false`, `cap5_active = false`).

| Schedule | Per-round `dev_acc` (rounds 1–5; `base = 0.656`) | Cumulative triples | `scored_below_base` (`< 0.656` in r1–r4) | Overlap vs same-point `one_shot` (`@0.05` / `@0.10` / `@0.25` Jaccard, `norm_ov`) |
|---|---|---|---|---|
| `iter5x1_all` (rem `\|g\|`) | `[0.826, 0.748, 0.666, 0.670, 0.646]` | `[40, 102, 200, 303, 458]` | `False` | `@0.05`: `293/458`, `J=0.461`, `norm_ov=0.777` |
| `iter5x1_all_add` (add `\|g\|`) | `[0.696, 0.734, 0.740, 0.738, 0.788]` | `[51, 112, 187, 298, 470]` | `False` | `@0.05`: `318/470`, `J=0.534`, `norm_ov=0.795` |
| `iter5x1_all_signed` (rem `+g`) | `[0.562, 0.174, 0.044, 0.010, 0.008]` | `[62, 172, 332, 568, 753]` | **`True`** | `@0.05`: `344/753`, `J=0.298`, `norm_ov=0.536` |
| `iter5x1_all_signed_add` (add `+g`) | `[0.762, 0.850, 0.916, 0.936, 0.958]` | `[48, 131, 262, 407, 609]` | `False` | `@0.05`: `409/609`, `J=0.462`, `norm_ov=0.744` |
| `iter5x5_all` (rem `\|g\|`) | `[0.668, 0.646, 0.652, 0.662, 0.648]` | `[471, 1468, 3963, 8777, 16239]` | **`True` (`@0.25`)** (`False` `@0.10`) | `@0.10`: `J=0.495`, `norm_ov=0.796`; `@0.25`: `J=0.433`, `norm_ov=0.820` |
| `iter5x5_all_add` (add `\|g\|`) | `[0.742, 0.838, 0.840, 0.850, 0.850]` | `[444, 1507, 3704, 8088, 15146]` | `False` | `@0.10`: `J=0.535`, `norm_ov=0.813`; `@0.25`: `J=0.447`, `norm_ov=0.825` |
| `iter5x5_all_signed` (rem `+g`) | `[0.098, 0.008, 0.006, 0.008, 0.002]` | `[744, 3718, 5771, 10448, 19956]` | **`True`** | `@0.10`: `J=0.350`, `norm_ov=0.659`; `@0.25`: `J=0.177`, `norm_ov=0.469` |
| `iter5x5_all_signed_add` (add `+g`) | `[0.922, 0.946, 0.760, 0.956, 0.984]` | `[686, 2408, 5401, 11769, 18749]` | `False` | `@0.10`: `J=0.415`, `norm_ov=0.756`; `@0.25`: `J=0.239`, `norm_ov=0.628` |

**Cross-point (`F` vs `B`) set overlaps:**
* `one_shot_all` vs `one_shot_all_basegrad`: `@0.025` `J=0.406`, `norm_ov=0.617`; `@0.05` `J=0.406`, `norm_ov=0.738`; `@0.10` `J=0.433`, `norm_ov=0.752`; `@0.25` `J=0.425`, `norm_ov=0.805`.
* `one_shot_all_signed` vs `one_shot_all_signed_basegrad`: `@0.025` `J=0.379`, `norm_ov=0.612`; `@0.05` `J=0.365`, `norm_ov=0.610`; `@0.10` `J=0.354`, `norm_ov=0.651`; `@0.25` `J=0.406`, `norm_ov=0.676`.

### 5.3 Removal Rows (Descriptive, `FLoat 0.8094 → base 0.6813`, `breaks = 1` if `acc < base - 0.025 = 0.6563`)

| Arm | `0.025` (`acc` / `rem` / `brk`) | `0.05` (`acc` / `rem` / `brk`) | `0.10` (`acc` / `rem` / `brk`) | `p* = 0.120` (`acc` / `rem` / `brk`) | `0.25` (`acc` / `rem` / `brk`) |
|---|---|---|---|---|---|
| `eap` | `0.7920` / `+0.136` / `0` | `0.7703` / `+0.305` / `0` | `0.7050` / `+0.815` / `0` | `0.6798` / `+1.012` / `0` | `0.5984` / `+1.648` / `1` |
| `grad_head_abs` (`F`, head) | `0.8376` / `-0.220` / `0` | `0.8327` / `-0.182` / `0` | `0.8131` / `-0.029` / `0` | `0.8046` / `+0.037` / `0` | `0.7355` / `+0.577` / `0` |
| `grad_head_signed` (`F`, head) | `0.6787` / `+1.020` / `0` | `0.5770` / `+1.815` / `1` | `0.4370` / `+2.908` / `1` | `0.4078` / `+3.136` / `1` | `0.3100` / `+3.899` / `1` |
| `grad_head_signed_basegrad` (`B`, head) | `0.7238` / `+0.668` / `0` | `0.6432` / `+1.298` / `1` | `0.5188` / `+2.269` / `1` | — | `0.3122` / `+3.882` / `1` |
| `one_shot_all` (`F`, rank-1 `\|g\|`) | `0.7514` / `+0.453` / `0` | `0.6878` / `+0.950` / `0` | `0.6687` / `+1.099` / `0` | `0.6673` / `+1.109` / `0` | `0.6650` / `+1.127` / `0` |
| `one_shot_all_basegrad` (`B`, rank-1 `\|g\|`) | `0.7263` / `+0.649` / `0` | `0.7014` / `+0.844` / `0` | `0.6841` / `+0.978` / `0` | — | `0.6684` / `+1.101` / `0` |
| `one_shot_all_signed` (`F`, rank-1 `+g`) | **`0.3205` / `+3.817` / `1`** | **`0.1073` / `+5.482` / `1`** | **`0.0106` / `+6.237` / `1`** | `0.0072` / `+6.263` / `1` | `0.0054` / `+6.278` / `1` |
| `one_shot_all_signed_basegrad` (`B`, rank-1 `+g`) | `0.5009` / `+2.409` / `1` | `0.1929` / `+4.814` / `1` | `0.0206` / `+6.159` / `1` | — | `0.0022` / `+6.303` / `1` |
| `iter*_all` (rem `\|g\|`) | — | `0.6653` / `+1.125` / `0` | `0.6619` / `+1.151` / `0` | — | `0.6670` / `+1.112` / `0` |
| `iter*_all_add` (add `\|g\|`) | — | `0.6735` / `+1.061` / `0` | `0.6824` / `+0.992` / `0` | — | `0.6686` / `+1.100` / `0` |
| `iter*_all_signed` (rem `+g`) | — | `0.0099` / `+6.243` / `1` | `0.0115` / `+6.230` / `1` | — | `0.0032` / `+6.295` / `1` |
| `iter*_all_signed_add` (add `+g`) | — | `0.3656` / `+3.465` / `1` | `0.2263` / `+4.553` / `1` | — | `0.2506` / `+4.363` / `1` |
| `lower` | `0.8224` / `-0.101` / `0` | `0.7816` / `+0.218` / `0` | `0.7175` / `+0.718` / `0` | — | `0.7174` / `+0.719` / `0` |
| `sigma_all` | `0.8113` / `-0.014` / `0` | `0.8187` / `-0.072` / `0` | `0.8210` / `-0.090` / `0` | — | `0.7323` / `+0.602` / `0` |
