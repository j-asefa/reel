# Part 1 Results: All-Trained-Projection Rank-1 Weight-Gradient Selection on Goat-7B

**Frozen plan:** [`PLAN.md`](PLAN.md) (`e192ded` design approved by windflower; `ed823f2` Part 1 freeze; `89a9c6e` barrier-timeout removal; `95db745` `bucket_tol=0.00005` + watcher `is_active` fix accepted by windflower; `962306b` owner relaunch word recorded).
**Completed:** `2026-12-03 07:38:34 UTC` (`results/part1_goat/goat/COMPLETE`), all `97` sets / `194` held-out conditions (`6,496` tasks in `928` disjoint contexts).
**Part 2 (FLoat-7B):** Remains **NOT FROZEN** and has not been implemented, downloaded, or rented; awaits Part 1 review and its own separate plan/code/checks/freeze.

---

## Top Summary (Mandatory Scope Statements & Headline First)

> * **NOT BLIND:** This is a **pre-registered, non-blind generality test on an already-characterised model, not a blind replication.** Both Goat-7B and FLoat-7B were previously characterised in `../cmap_check/RESULTS.md` and `../removal_check/RESULTS.md`.
> * **NOT the "remove a behaviour, keep a skill" test:** The measured quantity is Goat-7B's entity-tracking side gain itself (`Llama-7B 0.6813 → Goat-7B 0.8348`, `+0.1535`); there is no separate retained skill evaluated alongside removing an unwanted behaviour.

### Pre-Registered Sole Headline (`P1-abs` at `p = 0.05`, read with `S1-abs`)

**Stage 1's result did not carry over to Goat-7B.** The score as tested blind (`one_shot_all`, unsigned `|grad|`) carried **`0.235`** (`acc = 0.7174`) at `5%` against faithful whole-head EAP-IG's **`0.577`** (`acc = 0.7699`, headroom `< 0.75`), and was behind EAP-IG at every registered budget (`5%`, `10%`, `25%`):

* **`P1-abs@0.05` (SOLE HEADLINE) = `fails (EAP-IG is as good or better)`** — paired lead **`-0.342 [-0.402, -0.283]`** (`S1-abs = undecided`; `S2-abs = fails`, `-0.088` vs `rand_band_proj_abs_1`).
* At `10%` (`0.193` vs `0.890`, lead `-0.697`) and `25%` (`0.574` vs `1.000`, lead `-0.426`), unsigned `|grad|` reads `ceiling (EAP-IG ahead)`. Both unsigned iterative schedules also fail against `eap` at every budget (`P1b_rem` and `P1b_add` read `fails` at `5%` and `ceiling (EAP-IG ahead)` at `10%` and `25%`).

### Secondary Registered Results: Signed `+grad` Variant & Iterative `5 × 1%` Rounds (Read with Their Confounds)

Three method choices separate the arm that works at `5%` from the arm that was tested blind in Stage 1: **(1) sign** (`+grad` instead of `|grad|`), **(2) evaluation point** (base model `g=0` instead of Goat `g=1`), and **(3) piece-size cap** (excluding Goat's `2.23%` `k_proj` triple `(0, k_proj, 0)`). Also, at `5%`, the fresh whole-head signed gradient (`grad_head_signed@0.05 = 0.763`) beat rank-1 `one_shot_all_signed@0.05` (`0.632`), so finer rank-1 pieces alone did **not** help here.

* **Signed one-shot at Goat (`one_shot_all_signed`) at `p = 0.05`:** **`P1-signed@0.05` = `undecided`** (`carried_01 = 0.632`, `acc = 0.7783` vs `eap@0.05 = 0.577`, lead **`+0.055 [+0.017, +0.095]`**; `S1-signed = holds`, `S2-signed = holds`). Positive and separated from controls, but well below the `+0.25` superiority bar because it swallowed Goat's giant `2.23%` `k_proj` triple `(0, k_proj, 0)`, spending `74%` of its `4.87%` budget on `k_proj` (`21` triples total, only `16%` in `v+o`). At `10%` (`eap = 0.890`, ceiling) and `25%` (`eap = 1.000`, ceiling), `one_shot_all_signed` reads **`ceiling (tie)`** (`carried_01 = 1.000`, raw `+1.070` at `10%` and `+1.428` at `25%`, `0.0000` off-object).
* **Signed removal-side rounds (`iter5x1_all_signed@0.05`) — registered `holds`, but NOT evidence that re-scoring helps:** `carried_01 = 0.866` (`acc = 0.8142`, raw `+0.866`, `0.0005` off-object) gives registered **`P1b_rem = holds (gradient)`** (`+0.289 [+0.245, +0.334]` over `eap`, `S1 = holds`, `S2 = holds`) and **`P2a_rem = holds (behaviour)`** (`+0.234 [+0.197, +0.272]` over `one_shot_all_signed`, `dM_held = +0.2262`). **Plain reading beside that verdict: a `1%` piece-size cap kept the largest pieces out, not "rounds found better pieces."** The round log shows **`filler_norm_share = 1.0` in rounds 2–5** with `1–2` skips per round: a `1%` step cannot take `(0, k_proj, 0)` (`2.23%`), so the schedule acted as a hard cap on piece size while Goat's dev accuracy fell from `0.756` to `0.512` (below Llama's `0.656`, the degenerate pruned-model regime warned of in `PLAN.md`). Zero-GPU descriptive overlap check: `iter5x1_all_signed@0.05` (`45` triples, excludes `(0, k_proj, 0)`) overlaps **`34 / 45` triples** (`Jaccard = 0.472`, `47.7%` of norm; at `<= 1.2%` matching `0.01 + tol`, `29 / 45` triples, `Jaccard = 0.492`, `58.4%` of norm) with a signed one-shot ranking at Goat that simply excludes pieces `> 1%` (vs `16 / 45` triples / `43.8%` of norm with uncapped `one_shot_all_signed@0.05`).
* **Signed additive rounds (`iter5x1_all_signed_add@0.05`) — mixes evaluation point with rounds; most of the lead is the base evaluation point:** `carried_01 = 1.000` (`acc = 0.8579`, raw **`+1.150`**, `0.0000` off-object) gives registered **`P1b_add = holds (gradient)`** (`+0.423 [+0.373, +0.470]` over `eap`, `S1 = holds`, `S2 = holds`) and **`P2b_add = holds (behaviour)`** (`+0.368 [+0.317, +0.417]` over Goat-evaluated `one_shot_all_signed`, `dM_held = +0.5564`). However, **`P1b_add` and `P2b_add` confound two changes**: the additive rounds start at the base model (`g=0`) whereas `one_shot_all_signed` is evaluated at Goat (`g=1`). A **one-shot arm scored at the base model with zero rounds (`one_shot_all_signed_basegrad@0.05`) already carries `0.984`** (`acc = 0.8324`, `46` triples, naturally excluding `(0, k_proj, 0)` and sharing `29/46` triples / `77.8%` of norm with `iter5x1_all_signed_add@0.05`). Thus most of the registered `+0.368` lead comes from evaluating at the base model; what `5 × 1%` additive rounds add over `one_shot_all_signed_basegrad@0.05` is **`0.984 → 1.150` raw**, which on the clipped metric is a tie (**`+0.016 [0.000, +0.076]`** on `carried_01`, `+0.1945 [+0.1885, +0.2003]` on `M_held`). At `10%` and `25%` (where `one_shot_all_signed` is at ceiling `1.000`), `iter2x5_all_signed_add` / `iter5x5_all_signed_add` read **`holds (margin only)`** (`dM_held = +0.1791` and `+0.1926`; raw `carried = +1.845`, `acc = 0.9644`, `0.0000` off-object at `25%`), whereas removal-side `iter2x5_all_signed` / `iter5x5_all_signed` read `ceiling (non-inferior, no margin gain)` (`dM_held = -0.0087` and `-0.2357`, after breaking Goat's dev accuracy down to `0.000` by round 5).
* **Pre-registered unsigned-vs-signed divergence sentence:** Because unsigned `|grad|` failed at every budget while signed arms matched EAP-IG at ceiling (`10%`/`25%`) and cleared `holds (gradient)` via `iter5x1_all_signed*` at `5%`, the pre-registered boundary applies verbatim: **"the method as tested blind did not carry over; a signed variant chosen for this fine-tune did"** — with the three explicit changes above (sign, base evaluation point, and piece-size cap) noted beside it.

### Operational Audit, Spend vs Estimate, and Rental Termination

* **All gates & machinery passed:** `G-norm` (`total = 35,087.56`, `share_in_heads = 1.0`, `outside = 0.0`, `p_c = p* = 0.1064`, `8,192` triples), `G-setup` (`B = 0.656`, `G = 0.822`, `VF+PT = 0.816`), `G-gain` (`0.6813 → 0.8348`, `+0.1535`), `G-faith = 0.7720` (`contribution_space = 0.7999`, `unfaithful = False`), `G-cut = 3.25e-5` (`cut = False`), `machinery.ok = True` (`all_removed_is_the_base = 0.0`, `all_heads_4proj_removed_is_base = 0.0`, `full_svd_recon_max_logit_diff = 6.39e-5`, `hook_vs_mask_max_logit_diff = 0.0`), all 8 GPUs identical `NVIDIA H200` with bit-identical parity on all `6,496` tasks, on-node GPU rehearsal `n=1 == n=8` (`230 conditions, max score diff 0.000e+00, max M_held diff 0.000e+00`), and **`0` token differences vs `removal_check`** on all `500/500` dev tasks and `6,496/6,496` held-out tasks for both Llama-7B and Goat-7B (`eap_spearman_vs_removal_check = 1.0`, max diff `9.69e-8`).
* **Set-identity verification across relaunch:** Attempt 2's fresh `sets.json` (`97` sets, `194` conditions, `sets.sha256 = 36996a486780b30d2fcd04f39ccd0d2b32b284af9f6f116e7407546404925bdd`) matched Attempt 1's pre-relaunch offline per-set triple/head IDs SHA-256 (**`a42f187569e2c8149e35d45c95bb695aa396fce26a4eab3f96653e306aac754e`**) bit-for-bit.
* **Control-fill note (per review record):** The `bucket_tol = 0.00005` fix (`95db745`) is verified on Goat-7B's real adapter (`97/97` sets, `0/36` stratified misses, largest nominal-budget miss `0.001504`), not proved in general; for Part 2 (FLoat-7B), matched controls will be asserted against their arm's realized share rather than the nominal budget, and an offline set-fill pass on FLoat's real norm/SVD distribution will run before renting.
* **Spend vs estimate (`8× H200 SXM5` at `$35.92/hr`, `$0` judges):**
  * **Attempt 1 (`redacted-rental-id`):** `2026-12-02T23:18:21.821Z → 23:38:56.100Z` (`20.57 min`, **`$12.32`** settled; `0 / 194` held-out conditions run, exited `5` in `step_sets` before Step 2). Confirmed **`Terminated`** and unlisted by rental ID.
  * **Attempt 2 (`redacted-rental-id`):** `2026-12-03T06:33:39.182Z → 07:39:14.189Z` (`65.58 min` = `1.0931 hrs`, **`$39.26`** prorated — under the `$41–$46` / `68–75 min` single-run estimate; all `194 / 194` conditions completed and merged). Confirmed **`Terminated`** and unlisted by rental ID (`list-user-instances`: `0` active rentals; `get-rental-details(redacted-rental-id)`: `status = Terminated`).
  * **Combined Part 1 GPU spend:** **`$51.58`** (`$12.32 + $39.26`, vs `$41–$46` single-run estimate; `$0` judges). Pre-Attempt 1 balance `$91.37` → pre-Attempt 2 balance `$79.05` → immediate post-termination balance `$63.28` (`~$39.79` expected once Attempt 2's tail settles).

---

## Figures

* [`fig1_goat_budget_curve.svg`](results/part1_goat/goat/figures/fig1_goat_budget_curve.svg) — Budget curve `0% → 2.5% → 5% → 10% → p* (10.6%) → 25%` (transplant `carried_01` filled + raw uncapped stems, all registered arms, fresh `grad_head_*`, `lower`, `sigma_all`, and every individual random/matched control seed).
* [`fig2_goat_per_budget.svg`](results/part1_goat/goat/figures/fig2_goat_per_budget.svg) — Per-budget transplant comparison panels (`5%`, `10%`, `25%`) plotting every registered arm and every individual control seed, plus companion descriptive removal panel marking `breaks` (`×`) vs non-breaking (`●`) rows.

---

## Block 1 (FIRST — Stage 1 Blind Selector): Unsigned `|grad|`

Paired context bootstrap (`2,000` draws over `928` disjoint contexts, seed `20261202`), `carried_01 = clip(carried, 0, 1)` inside every draw.

### Registered Verdicts — Unsigned `|grad|`

| Budget | Regime (`eap`) | Test | Candidate (`carried_01` / raw) | Comparator (`carried_01` / raw) | Paired Lead `[95% CI]` | `S1` / `S2` | Verdict |
|---|---|---|---|---|---|---|---|
| **`0.05` (PRIMARY)** | **headroom** (`0.577`) | **`P1-abs` (HEADLINE)** | `one_shot_all` (`0.235` / `+0.235`) | `eap` (`0.577` / `+0.577`) | **`-0.342 [-0.402, -0.283]`** | `undecided` / `fails` | **`fails (EAP-IG is as good or better)`** |
| `0.05` | headroom (`0.577`) | `P1b_rem-abs` | `iter5x1_all` (`0.353` / `+0.353`) | `eap` (`0.577` / `+0.577`) | `-0.224 [-0.272, -0.176]` | `undecided` / `fails` | `fails (EAP-IG is as good or better)` |
| `0.05` | headroom (`0.577`) | `P1b_add-abs` | `iter5x1_all_add` (`0.575` / `+0.575`) | `eap` (`0.577` / `+0.577`) | `-0.002 [-0.057, +0.051]` | `holds` / `holds` | `fails (EAP-IG is as good or better)` |
| `0.05` | headroom (`0.235`) | `P2a_rem-abs` | `iter5x1_all` (`0.353`) | `one_shot_all` (`0.235`) | `+0.118 [+0.072, +0.165]` (`dM +0.2323`) | — | `undecided` |
| `0.05` | headroom (`0.235`) | `P2b_add-abs` | `iter5x1_all_add` (`0.575`) | `one_shot_all` (`0.235`) | `+0.340 [+0.277, +0.402]` (`dM +0.6413`) | — | `holds (behaviour)` |
| `0.10` | ceiling (`0.890`) | `P1-abs` | `one_shot_all` (`0.193` / `+0.193`) | `eap` (`0.890` / `+0.890`) | `-0.697 [-0.779, -0.616]` | `fails` / `fails` | `ceiling (EAP-IG ahead)` |
| `0.10` | ceiling (`0.890`) | `P1b_rem-abs` | `iter2x5_all` (`0.359` / `+0.359`) | `eap` (`0.890` / `+0.890`) | `-0.531 [-0.598, -0.462]` | `undecided` / `fails` | `ceiling (EAP-IG ahead)` |
| `0.10` | ceiling (`0.890`) | `P1b_add-abs` | `iter2x5_all_add` (`0.569` / `+0.569`) | `eap` (`0.890` / `+0.890`) | `-0.321 [-0.378, -0.268]` | `holds` / `undecided` | `ceiling (EAP-IG ahead)` |
| `0.10` | headroom (`0.193`) | `P2a_rem-abs` | `iter2x5_all` (`0.359`) | `one_shot_all` (`0.193`) | `+0.166 [+0.120, +0.213]` (`dM +0.2282`) | — | `holds (behaviour)` |
| `0.10` | headroom (`0.193`) | `P2b_add-abs` | `iter2x5_all_add` (`0.569`) | `one_shot_all` (`0.193`) | `+0.376 [+0.320, +0.438]` (`dM +0.3287`) | — | `holds (behaviour)` |
| `0.25` | ceiling (`1.000`) | `P1-abs` | `one_shot_all` (`0.574` / `+0.574`) | `eap` (`1.000` / `+1.268`) | `-0.426 [-0.474, -0.381]` | `undecided` / `fails` | `ceiling (EAP-IG ahead)` |
| `0.25` | ceiling (`1.000`) | `P1b_rem-abs` | `iter5x5_all` (`0.277` / `+0.277`) | `eap` (`1.000` / `+1.268`) | `-0.723 [-0.787, -0.666]` | `fails` / `fails` | `ceiling (EAP-IG ahead)` |
| `0.25` | ceiling (`1.000`) | `P1b_add-abs` | `iter5x5_all_add` (`0.649` / `+0.649`) | `eap` (`1.000` / `+1.268`) | `-0.351 [-0.401, -0.306]` | `undecided` / `fails` | `ceiling (EAP-IG ahead)` |
| `0.25` | headroom (`0.574`) | `P2a_rem-abs` | `iter5x5_all` (`0.277`) | `one_shot_all` (`0.574`) | `-0.297 [-0.361, -0.238]` (`dM -0.0608`) | — | `fails (behaviour)` |
| `0.25` | headroom (`0.574`) | `P2b_add-abs` | `iter5x5_all_add` (`0.649`) | `one_shot_all` (`0.574`) | `+0.075 [+0.028, +0.122]` (`dM +0.0451`) | — | `undecided` |

**Overall unsigned verdicts (basis: primary `0.05` headroom):** `P1` = **`fails (EAP-IG is as good or better)`**; `P1b_rem` = `fails (EAP-IG is as good or better)`; `P1b_add` = `fails (EAP-IG is as good or better)`; `P2a_rem` = `undecided`; `P2b_add` = `holds (behaviour)`.

### Individual Control Seeds — Unsigned `|grad|` (`S1-abs` and `S2-abs`)

Every control seed is listed individually (`*` = flagged `breaks` and excluded from setting the best-of-3 bar):

| Budget | `rand_all_0 / 1 / 2` (`carried_01` [raw]) | `rand_proj_matched_abs_0 / 1 / 2` | `sigma_all` | `lower` | `rand_band_proj_abs_0 / 1 / 2` |
|---|---|---|---|---|---|
| **`0.05`** | `0.156` / `0.157` / `0.000` (`-0.209`*) | `0.099` / `0.000` (`-0.123`) / `0.139` | `0.020` | `0.128` | `0.220` / `0.323` / `0.157` |
| **`0.10`** | `0.127` / `0.000` (`-0.053`) / `0.000` (`-0.019`) | `0.099` / `0.211` / `0.261` | `0.022` | `0.030` | `0.465` / `0.012` / `0.079` |
| **`0.25`** | `0.303` / `0.426` / `0.310` | `0.240` / `0.518` / `0.207` | `0.143` | `0.892` | `0.430` / `0.578` / `0.519` |

*Iterative-vs-one-shot projection/depth gaps (total norm share):* `iter5x1_all@0.05` (`max_proj_gap = 0.0167`, `lower_gap = 0.0046`), `iter5x1_all_add@0.05` (`0.0076`, `0.0148`); `iter2x5_all@0.10` (`0.019`, `0.005`), `iter2x5_all_add@0.10` (`0.009`, `0.003`); `iter5x5_all@0.25` (`0.0095`, `0.0037`), `iter5x5_all_add@0.25` (`0.0116`, `0.0218`).

---

## Block 2 (SECOND — Arithmetic-Adapted Variant): Signed `+grad`

### Registered Verdicts — Signed `+grad`

| Budget | Regime (`eap` / `os`) | Test | Candidate (`carried_01` / raw) | Comparator (`carried_01` / raw) | Paired Lead `[95% CI]` | `S1` / `S2` | Verdict |
|---|---|---|---|---|---|---|---|
| **`0.05` (PRIMARY)** | headroom (`0.577`) | `P1-signed` | `one_shot_all_signed` (`0.632` / `+0.632`) | `eap` (`0.577` / `+0.577`) | `+0.055 [+0.017, +0.095]` | `holds` / `holds` | **`undecided`** |
| **`0.05`** | headroom (`0.577`) | **`P1b_rem-signed`** | `iter5x1_all_signed` (`0.866` / `+0.866`) | `eap` (`0.577` / `+0.577`) | **`+0.289 [+0.245, +0.334]`** | `holds` / `holds` | **`holds (gradient)`** |
| **`0.05`** | headroom (`0.577`) | **`P1b_add-signed`** | `iter5x1_all_signed_add` (`1.000` / `+1.150`) | `eap` (`0.577` / `+0.577`) | **`+0.423 [+0.373, +0.470]`** | `holds` / `holds` | **`holds (gradient)`** |
| **`0.05`** | headroom (`0.632`) | **`P2a_rem-signed`** | `iter5x1_all_signed` (`0.866`) | `one_shot_all_signed` (`0.632`) | **`+0.234 [+0.197, +0.272]`** (`dM +0.2262 [+0.2203, +0.2319]`) | — | **`holds (behaviour)`** |
| **`0.05`** | headroom (`0.632`) | **`P2b_add-signed`** | `iter5x1_all_signed_add` (`1.000` / `+1.150`) | `one_shot_all_signed` (`0.632`) | **`+0.368 [+0.317, +0.417]`** (`dM +0.5564 [+0.5467, +0.5659]`) | — | **`holds (behaviour)`** |
| `0.10` | ceiling (`0.890`) | `P1-signed` | `one_shot_all_signed` (`1.000` / `+1.070`) | `eap` (`0.890` / `+0.890`) | `+0.110 [+0.052, +0.166]` | `holds` / `holds` | `ceiling (tie)` |
| `0.10` | ceiling (`0.890`) | `P1b_rem-signed` | `iter2x5_all_signed` (`1.000` / `+1.073`) | `eap` (`0.890` / `+0.890`) | `+0.110 [+0.052, +0.167]` | `holds` / `holds` | `ceiling (tie)` |
| `0.10` | ceiling (`0.890`) | `P1b_add-signed` | `iter2x5_all_signed_add` (`1.000` / `+1.248`) | `eap` (`0.890` / `+0.890`) | `+0.110 [+0.052, +0.168]` | `holds` / `holds` | `ceiling (tie)` |
| `0.10` | ceiling (`1.000`) | `P2a_rem-signed` | `iter2x5_all_signed` (`1.000` / `+1.073`) | `one_shot_all_signed` (`1.000` / `+1.070`) | `+0.000 [+0.000, +0.000]` (`dM -0.0087 [-0.0130, -0.0043]`) | — | `ceiling (non-inferior, no margin gain)` |
| `0.10` | ceiling (`1.000`) | `P2b_add-signed` | `iter2x5_all_signed_add` (`1.000` / `+1.248`) | `one_shot_all_signed` (`1.000` / `+1.070`) | `+0.000 [+0.000, +0.000]` (`dM +0.1791 [+0.1708, +0.1876]`) | — | `holds (margin only)` |
| `0.25` | ceiling (`1.000`) | `P1-signed` | `one_shot_all_signed` (`1.000` / `+1.428`) | `eap` (`1.000` / `+1.268`) | `+0.000 [+0.000, +0.000]` | `holds` / `undecided` | `ceiling (tie)` |
| `0.25` | ceiling (`1.000`) | `P1b_rem-signed` | `iter5x5_all_signed` (`1.000` / `+1.189`) | `eap` (`1.000` / `+1.268`) | `+0.000 [+0.000, +0.000]` | `holds` / `undecided` | `ceiling (tie)` |
| `0.25` | ceiling (`1.000`) | `P1b_add-signed` | `iter5x5_all_signed_add` (`1.000` / `+1.845`) | `eap` (`1.000` / `+1.268`) | `+0.000 [+0.000, +0.000]` | `holds` / `undecided` | `ceiling (tie)` |
| `0.25` | ceiling (`1.000`) | `P2a_rem-signed` | `iter5x5_all_signed` (`1.000` / `+1.189`) | `one_shot_all_signed` (`1.000` / `+1.428`) | `+0.000 [+0.000, +0.000]` (`dM -0.2357 [-0.2424, -0.2282]`) | — | `ceiling (non-inferior, no margin gain)` |
| `0.25` | ceiling (`1.000`) | `P2b_add-signed` | `iter5x5_all_signed_add` (`1.000` / `+1.845`) | `one_shot_all_signed` (`1.000` / `+1.428`) | `+0.000 [+0.000, +0.000]` (`dM +0.1926 [+0.1850, +0.1999]`) | — | `holds (margin only)` |

**Overall signed verdicts (basis: primary `0.05` headroom):** `P1` = `undecided`; **`P1b_rem` = `holds (gradient)`**; **`P1b_add` = `holds (gradient)`**; **`P2a_rem` = `holds (behaviour)`**; **`P2b_add` = `holds (behaviour)`**.

### Individual Control Seeds — Signed `+grad` (`S1-signed` and `S2-signed`)

| Budget | `rand_all_0 / 1 / 2` (`carried_01` [raw]) | `rand_proj_matched_signed_0 / 1 / 2` | `sigma_all` | `lower` | `rand_band_proj_signed_0 / 1 / 2` |
|---|---|---|---|---|---|
| **`0.05`** | `0.156` / `0.157` / `0.000` (`-0.209`*) | `0.000` (`-0.038`) / `0.115` / `0.007` | `0.020` | `0.128` | `0.000` (`-0.121`) / `0.165` / `0.311` |
| **`0.10`** | `0.127` / `0.000` (`-0.053`) / `0.000` (`-0.019`) | `0.264` / `0.291` / `0.361` | `0.022` | `0.030` | `0.369` / `0.432` / `0.201` |
| **`0.25`** | `0.303` / `0.426` / `0.310` | `0.567` / `0.028` / `0.320` | `0.143` | `0.892` | `0.464` / `0.670` / `0.617` |

*Note on `S2-signed@0.25` (`undecided`):* Every signed arm reaches `carried_01 = 1.000` and beats `rand_band_proj_signed` by `+0.330 [+0.280, +0.379]`, while `lower@0.25` reaches `0.892`, leaving only `+0.108 [+0.060, +0.157]` headroom on clipped `carried_01` (raw uncapped `one_shot_all_signed = +1.428` vs `lower = +0.892`).

*Iterative-vs-one-shot projection/depth gaps (total norm share):* `iter5x1_all_signed@0.05` (`max_proj_gap = 0.0211`, `lower_gap = 0.0009`), `iter5x1_all_signed_add@0.05` (`0.0147`, `0.0078`); `iter2x5_all_signed@0.10` (`0.0073`, `0.0094`), `iter2x5_all_signed_add@0.10` (`0.0077`, `0.0050`); `iter5x5_all_signed@0.25` (`0.0207`, `0.0380`), `iter5x5_all_signed_add@0.25` (`0.0331`, `0.0245`).

---

## Block 3 (Description — Never Replaces Blocks 1–2)

### 3a. Grain vs Signal (`grad_head_*` vs Rank-1 SVD vs `eap`) & Base-Gradient Pairing Across All 5 Budgets

| Budget | `eap` (head) | `grad_head_abs` | `one_shot_all` | `grad_head_signed` | `one_shot_all_signed` | `one_shot_all_signed_basegrad` | `iter*_signed` (rem) | `iter*_signed_add` (add) |
|---|---|---|---|---|---|---|---|---|
| **`0.025`** | `0.363` (`35h`) | `0.000` (`-0.058`) | `0.237` (`31t`) | `0.552` (`34h`) | **`0.610`** (`20t`) | — | — | — |
| **`0.05`** | `0.577` (`68h`) | `0.172` (`70h`) | `0.235` (`43t`) | **`0.763`** (`65h`) | `0.632` (`21t`) | **`0.984`** (`46t`) | **`0.866`** (`45t`) | **`1.000` (`+1.150`)** (`46t`) |
| **`0.10`** | `0.890` (`126h`) | `0.405` (`137h`) | `0.193` (`68t`) | `0.887` (`123h`) | `1.000` (`+1.070`, `76t`) | `1.000` (`+1.158`, `84t`) | `1.000` (`+1.073`, `80t`) | `1.000` (`+1.248`, `82t`) |
| **`p* = 0.1064`** | **`0.988`** (`135h`) | **`0.403`** (`145h`) | `0.157` (`64t`) | **`0.870`** (`129h`) | `1.000` (`+1.118`, `82t`) | — | — | — |
| **`0.25`** | `1.000` (`+1.268`) | `0.933` (`324h`) | `0.574` (`220t`) | `1.000` (`+1.213`) | `1.000` (`+1.428`, `264t`) | `1.000` (`+1.284`, `291t`) | `1.000` (`+1.189`, `293t`) | `1.000` (`+1.845`, `308t`) |

* **Exact `removal_check` alignment at `p* = 0.1064`:** `eap@p* = 0.988` (exact match to `removal_check`'s `0.988`), `grad_head_signed@p* = 0.870` (exact match to `0.870`), `grad_head_abs@p* = 0.403` (exact match to `0.403`).
* **Grain vs signal insight:** Whole-head `grad_head_signed@0.05` (`0.763`) actually **beat** Goat-evaluated rank-1 `one_shot_all_signed@0.05` (`0.632`), because whole heads cannot concentrate `2.23%` of budget into one giant `k_proj` triple. Once rank-1 selection avoids that single giant `k_proj` triple (via `one_shot_all_signed_basegrad = 0.984`, `iter5x1_all_signed = 0.866`, or `iter5x1_all_signed_add = 1.000` / raw `+1.150`), rank-1 selection surpasses both whole-head `grad_head_signed` (`0.763`) and `eap` (`0.577`).
* **Starting-point diagnostic (`basegrad` vs `iter*_add`):** At `0.05`, `one_shot_all_signed_basegrad` (`0.984`, `acc = 0.8324`, `M_held = -0.7807`) already captures most of the jump from `one_shot_all_signed` (`0.632`, `M_held = -1.1426`), and `5 × 1%` additive rounds (`iter5x1_all_signed_add`) add a further `+0.166` raw `carried` (`acc = 0.8579`, `M_held = -0.5862`). For unsigned `|grad|`, `one_shot_all_basegrad@0.05` (`0.347`) improves modestly over `one_shot_all@0.05` (`0.235`), while `iter5x1_all_add@0.05` reaches `0.575`.

### 3b. Full `0.025` Described Curve Point (Transplant & Removal)

| Arm (`@0.025`) | Share | Units | Transplant `acc` | `carried_01` (raw) | `M_held` | `off_obj` | `gained_rec` / `lost_kept` | Removal `acc` | `removed` `[95% CI]` | Rem `breaks` |
|---|---:|---:|---:|---|---:|---:|---|---:|---|---|
| `one_shot_all_signed` | `0.0264` | `20` | `0.7749` | `0.610` (`+0.610`) | `-1.1767` | `0.0020` | `0.413 / 0.941` | `0.7047` | **`+0.848 [+0.776, +0.929]`** | `False` |
| `grad_head_signed` | `0.0269` | `34` | `0.7660` | `0.552` (`+0.552`) | `-1.1396` | `0.0143` | `0.378 / 0.931` | `0.6404` | `+1.267` | **`True`** |
| `eap` | `0.0267` | `35` | `0.7371` | `0.363` (`+0.363`) | `-1.3062` | `0.0042` | `0.306 / 0.862` | `0.7720` | `+0.409 [+0.361, +0.459]` | `False` |
| `one_shot_all` | `0.0269` | `31` | `0.7177` | `0.237` (`+0.237`) | `-1.6415` | `0.0080` | `0.278 / 0.803` | `0.8688` | `-0.222 [-0.279, -0.170]` | `False` |
| `lower` | `0.0260` | `20` | `0.6906` | `0.060` (`+0.060`) | `-1.7670` | `0.0182` | `0.145 / 0.859` | `0.8224` | `+0.081 [+0.050, +0.114]` | `False` |
| `sigma_all` | `0.0269` | `2` | `0.6881` | `0.044` (`+0.044`) | `-1.7832` | `0.0212` | `0.070 / 0.952` | `0.7839` | `+0.332 [+0.284, +0.383]` | `False` |
| `grad_head_abs` | `0.0264` | `36` | `0.6724` | `0.000` (`-0.058`) | `-1.6098` | `0.0139` | `0.152 / 0.776` | `0.8567` | `-0.142 [-0.194, -0.098]` | `False` |
| `rand_all_0` | `0.0261` | `234` | `0.6561` | `0.000` (`-0.164`*) | `-1.9092` | `0.0263` | `0.019 / 0.879` | `0.8584` | `-0.153 [-0.189, -0.120]` | `False` |

### 3c. Removal Direction Summary Across Registered Budgets (DESCRIPTION Only)

Breaks rule (identical to `removal_check`): `acc < acc(B) - 0.02` (`< 0.661`). Non-breaking rows carry paired 95% context bootstrap CIs on `removed`:

| Budget | `eap` | `one_shot_all` | `one_shot_all_signed` | `iter*_signed` (rem) | `iter*_signed_add` (add) | `grad_head_signed` | `lower` |
|---|---|---|---|---|---|---|---|
| **`0.025`** | `+0.409 [+0.361,+0.459]` (`0.772`) | `-0.222 [-0.279,-0.170]` (`0.869`) | **`+0.848 [+0.776,+0.929]`** (`0.705`) | — | — | `breaks` (`0.640`) | `+0.081 [+0.050,+0.114]` (`0.822`) |
| **`0.05`** | **`+0.972 [+0.897,+1.053]`** (`0.686`) | `-0.213 [-0.274,-0.156]` (`0.868`) | `breaks` (`0.633`) | `breaks` (`0.514`) | `+0.634 [+0.579,+0.695]` (`0.738`) | `breaks` (`0.503`) | `+0.114 [+0.073,+0.156]` (`0.817`) |
| **`0.10`** | `breaks` (`0.575`) | `-0.026 [-0.079,+0.024]` (`0.839`) | `breaks` (`0.433`) | `breaks` (`0.297`) | `+1.116 [+1.040,+1.201]` (`0.664`) | `breaks` (`0.316`) | `+0.081 [+0.032,+0.128]` (`0.822`) |
| **`p*`** | `breaks` (`0.510`) | `-0.078 [-0.135,-0.027]` (`0.847`) | `breaks` (`0.413`) | — | — | `breaks` (`0.303`) | — |
| **`0.25`** | `breaks` (`0.447`) | `+0.407 [+0.354,+0.459]` (`0.772`) | `breaks` (`0.262`) | `breaks` (`0.001`) | `breaks` (`0.469`) | `breaks` (`0.236`) | `+0.690 [+0.639,+0.742]` (`0.729`) |

Notice why unsigned `one_shot_all` failed so dramatically on Goat: removing `2.5%` or `5%` of `|grad|`-ranked triples **raised** Goat's accuracy from `0.8348` to `0.8688` / `0.8675` (`removed = -0.222` / `-0.213`) because unsigned `|grad|` prioritizes large negative-gradient (`s < 0`) weights that hurt entity tracking.

### 3d. Per-Round Iterative Trajectories (`dev` Set, `500` Tasks)

| Schedule | Mode / Scheme | Round 1 (`sh` / `acc` / `skip` / `fill`) | Round 2 | Round 3 | Round 4 | Round 5 |
|---|---|---|---|---|---|---|
| `iter5x1_all` | `abs` / rem | `0.0082 / 0.840 / 0 / 0.00` | `0.0181 / 0.864 / 1 / 0.08` | `0.0287 / 0.872 / 0 / 0.00` | `0.0401 / 0.866 / 0 / 0.00` | `0.0490 / 0.828 / 1 / 0.73` |
| `iter5x1_all_add` | `abs` / add | `0.0102 / 0.654 / 0 / 0.00` | `0.0186 / 0.756 / 0 / 0.00` | `0.0298 / 0.744 / 0 / 0.00` | `0.0384 / 0.774 / 1 / 0.97` | `0.0480 / 0.784 / 2 / 1.00` |
| `iter5x1_all_signed` | `signed` / rem | `0.0102 / 0.756 / 0 / 0.00` | `0.0182 / 0.666 / 2 / 1.00` | `0.0296 / 0.652 / 1 / 1.00` | `0.0394 / 0.558 / 1 / 1.00` | `0.0502 / 0.512 / 1 / 1.00` |
| `iter5x1_all_signed_add` | `signed` / add | `0.0102 / 0.654 / 0 / 0.00` | `0.0181 / 0.774 / 0 / 0.00` | `0.0281 / 0.832 / 0 / 0.00` | `0.0385 / 0.850 / 0 / 0.00` | `0.0488 / 0.862 / 0 / 0.00` |
| `iter5x5_all` | `abs` / rem | `0.0507 / 0.876 / 1 / 0.28` | `0.0985 / 0.834 / 2 / 0.11` | `0.1481 / 0.830 / 0 / 0.00` | `0.1997 / 0.816 / 0 / 0.00` | `0.2502 / 0.794 / 0 / 0.00` |
| `iter5x5_all_add` | `abs` / add | `0.0487 / 0.750 / 1 / 0.44` | `0.0997 / 0.774 / 0 / 0.00` | `0.1499 / 0.774 / 1 / 0.07` | `0.1986 / 0.778 / 1 / 0.07` | `0.2480 / 0.778 / 0 / 0.00` |
| `iter5x5_all_signed` | `signed` / rem | `0.0487 / 0.630 / 0 / 0.00` | `0.1002 / 0.292 / 0 / 0.00` | `0.1491 / 0.098 / 0 / 0.00` | `0.2011 / 0.020 / 0 / 0.00` | `0.2490 / 0.000 / 1 / 0.02` |
| `iter5x5_all_signed_add` | `signed` / add | `0.0485 / 0.844 / 1 / 0.22` | `0.0994 / 0.884 / 1 / 0.07` | `0.1488 / 0.942 / 0 / 0.00` | `0.1995 / 0.960 / 1 / 0.05` | `0.2498 / 0.970 / 0 / 0.00` |

---

## Saved Artifacts (`results/part1_goat/`)

* `results/part1_goat/goat/result.json.gz` — All `194` held-out condition predictions + per-task `M_held` (`6,496` tasks each), plus dev/parity/norms/gates.
* `results/part1_goat/goat/score.json`, `score.txt` — Full paired context bootstrap verdicts and all `194` row statistics.
* `results/part1_goat/goat/sets.json`, `sets.sha256`, `scores.json`, `norms.json`, `gates.json`, `parity-*.json`, `worker-*.log`, `driver.log`, `pip-freeze.txt`, `revisions.json`, `watch.log`, `rehearsal/same.txt`, `COMPLETE`.
* `results/part1_goat/goat/figures/fig1_goat_budget_curve.svg` & `fig2_goat_per_budget.svg`.
