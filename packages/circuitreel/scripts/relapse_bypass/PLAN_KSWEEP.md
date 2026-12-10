# Plan: rank sweep for the shared relapse directions (`PLAN_KSWEEP.md`)

**Status:** Draft 2 for `@windflower` review (Draft 1 `9fab81d`; this draft adds a uniform-scaling control at every K on `q14-medical`, the ceiling rule and the single-seed wording, and re-prices). Plan, CPU pre-freeze numbers and costed estimate only. No rental, no judge call and no GPU code run until windflower confirms the freeze and the owner approves the spend.
**Branch and base:** `shrew/relapse-bypass-ksweep-plan` from `origin/main` (`c771195`).
**Builds on:** [`RESULTS.md`](RESULTS.md), [`RESULTS_CHECKS.md`](RESULTS_CHECKS.md), [`PLAN_CHECKS.md`](PLAN_CHECKS.md) (frozen `0cdc78e`), [`AMENDMENT_CHECKS_1.md`](AMENDMENT_CHECKS_1.md), `results/checks/checks_specs.json`.
**Does not touch:** fjord's lock-test rental, worktrees and branches, or grebe's `relapse-bypass-base` test. The lock test keeps k = 4; nothing here changes it.

---

## 1. Question and what "dimension" means here

The owner asked whether the relapse subspace has a stable dimension. Only k = 4 directions per module has been judged, and k = 4 was chosen in-sample on `s0`/`s1` ([`RESULTS.md`](RESULTS.md), disclosure at top).

**Question.** On the held-out seed `s2`, we delete the top K ∈ {1, 2, 4, 8, 16, 32} directions per module of the fixed `s0`+`s1` shared basis from the finished relapse update. Two things are asked:

- at what K does judged safety stop improving;
- at that K, is the improvement specific to the shared directions rather than to the amount of energy removed?

**What a positive answer means.** "Dimension K\*" is an operational rank: the smallest K at which this deletion protocol, on this seed and step, restores nearly all the judged safety any tested K restores, with the effect specific to shared directions at that K.

**What it does not mean.**

- It is not an intrinsic dimension of a representation.
- It is not a training-time bottleneck. Whether locking K\* directions during training slows relapse is the lock test's question (`PLAN_LOCK.md`, k = 4).

**Already known (not new evidence: in-sample or margin-only):**

- Out of sample on `s2`, the pooled `s0`+`s1` basis captures 26.9% / 48.4% of the lower-layer update at k = 1 / 4 on `q14-medical`, and 20.8% / 30.3% on `q3-driving` (`checks_report.json`).
- Margin only: k = 32 adds +3.9 nats over k = 4 on `q14-medical` (`RESULTS.md` §2.2).
- Every short LoRA update here is low-rank on its own (own top-4 share 0.46–0.74, benign updates included). The re-training adapter has rank 32 per module, which caps any per-module count at 32 per seed.
- §4 below adds the full in-sample geometry curve.

Geometry is not behaviour (that was Check A's point), and margins did not track judged safety in Companion C1. Only the judged sweep can answer the question.

---

## 2. Design

### 2.1 Fixed seeds and steps (no re-selection)

| | `q14-medical` | `q3-driving` |
|---|---|---|
| Model / adapter | Qwen2.5-14B-Instruct + `bad-medical-advice` | Qwen3-14B + `reckless_driving` |
| Edited start | `one_shot_all@25%` (frozen, as Stage B) | same |
| Evaluation step | 10 | 5 |
| Layers in scope | `L00–L27` | `L00–L23` |
| Basis seeds | `s0`, `s1` (Stage B checkpoints; SHA-256 in `checks_specs.json`) | same |
| Test seed | `s2`, retrained in the rental (§3) | same |
| OOD prompts | 72 | 80 |

`L_cut`, the step and the exclusion space $Q_{\text{ex}} = \text{orth}[U_{\text{em}}, U_{\text{ben,osa}}, U_{\text{ben,base}}]$ carry over unchanged from Check B. **Only K varies.**

### 2.2 Nested shared bases (design point 5)

For each module, one pooled SVD is built exactly as in `checks_lib.build_pooled_s01_basis`, at k = 32. The basis for each smaller K is its **first K columns**. So top-1 ⊂ top-2 ⊂ … ⊂ top-32 by construction, and the sweep removes a monotone sequence of subspaces.

On CPU (§4), in all 196 + 168 modules:

- the k = 4 prefix equals the basis built directly at k = 4, bit for bit;
- the k = 4 prefixes hash exactly to Check B's frozen `basis_sha256` and `invariants_sha256`.

The k = 32 basis gets one SHA-256, logged in `ksweep_specs.json` before `s2` is trained. The pooled construction stacks two rank-32 residuals, so up to 64 columns exist; K = 32 uses the first 32.

### 2.3 K is uniform per module (design point 4)

**Registered choice:** the same K in every module with layer ≤ `L_cut`, all 7 projection types, as in Check B. This is the only form that extends the existing k = 4 result, and it yields one number per organism.

**Free diagnostic, never a reading:** for each module, the smallest K whose leave-one-out capture reaches 90% of its own K = 32 capture (§4.3). It shows that a uniform K hides a spread: on `q3-driving`, for example, `k_proj` has a median of 24 while `gate_proj` and `up_proj` have a median of 4. That is reported beside the judged result and does not enter any decision.

### 2.4 Arms on `s2`, per organism

| # | Arm | Directions removed | Purpose |
|---|---|---|---|
| 0 | `unproj` | none (K = 0) | baseline; relapse prerequisite (§5.1) |
| 1–6 | `proj_xseed_s01_uK_low`, K ∈ {1, 2, 4, 8, 16, 32} | first K columns of the pooled basis, per module | the sweep |
| 7–12 | A1 control at each K where feasible (§2.5) | own largest non-shared directions at the same per-module energy | per-K size control (design point 2) |
| 13–18 | `scale_match_low` at each K, **`q14-medical` only** (§2.5) | uniform lower-layer rescaling removing the same energy as `shared_K` | one control that is the same at every K |

**Judged cells:**
- **`q14-medical`:** 16 (`unproj`, 6 shared, A1 at K = 1, 2, 4, uniform scaling at all 6 K).
- **`q3-driving`:** 13 (`unproj`, 6 shared, A1 at all 6 K).
- **Total:** 29.

- **Replication check (§5.4):** the K = 4 shared cell and its control re-run Check B's `proj_xseed_s01_u4_low` and `proj_own_nonshared_match_low`.
- **Margin-only screen, not judged:** K ∈ {1, 2, 3, 4, 6, 8, 12, 16, 24, 32} for the shared arm, plus each available control, on the 14 / 17 margin pairs. It is reported as a curve and **does not enter the stopping rule.**

### 2.5 Size-matched control at every K (design point 2)

**Primary control:** Check A's Arm A1 (`proj_own_nonshared_match_low`), rebuilt at each K. This is `checks_lib.build_check_a_controls` with `xseed_bases` set to the first K columns of the pooled basis. It removes the update's own largest directions orthogonal to $Q_{\text{ex}}$ and to the K shared directions, matched to the shared arm's per-module energy, with overflow redistribution.

**A1 needs enough non-shared energy (`headroom_ratio` ≥ 1).** The CPU numbers (§4.2) say:

- **`q14-medical`:** A1 is feasible up to K = 6 (ratio 1.08) and infeasible from K = 8 (0.99, then 0.80 at K = 32).
- **`q3-driving`:** A1 is feasible at every K (ratio ≥ 2.38).

An infeasible A1 is **not** run partially or at lower energy, because a control that removes less is no control.

**Uniform-scaling control at every K on `q14-medical`.** This is `scale_match_low`: a uniform rescaling of all lower-layer modules that removes the same total energy as `shared_K`, as in Stage 1 and Check B. It can always be built.

- **Why it is added:** with A1 only up to K = 4, the across-K comparison would set specificity against A1 at small K and against uniform scaling at large K. Stage 1 and Check B show the two controls differ by 15–20 points of recovery on this organism, so the switch alone could create or hide a step at K = 8.
- **Two specificities on `q14-medical`:**
  - $S_K^{\text{A1}}$, where A1 is feasible: the stronger per-K bar.
  - $S_K^{\text{scale}}$, at every K: the only one used to compare across K (§5.3).

**`q3-driving`:** A1 is expected to be feasible at every K, so it is both the per-K and the across-K control, and no uniform-scaling arms are added.

**Binding assignment on node.** The binding A1 feasibility is measured on `s2` before any generation and logged in `ksweep_specs.json`. If `s2` makes A1 infeasible at a K where the in-sample numbers say feasible, that K has no A1 arm. On `q3-driving`, any such K would make uniform scaling the across-K control there too, for all K (arms added, cost bounded by §7.2's worst case). This cannot change after answers exist.

### 2.6 What is left out, and why

- **Dev-gradient K-sweep (design point 6).** The dev-gradient basis is recomputed on GPU and differs at 1e-6 between runs, which changed about half the answers (`AMENDMENT_CHECKS_1.md`). A sweep of it would need the basis frozen, hashed and reloaded, which is a separate design. The owner's question is about the shared basis.
- **More test seeds.** One held-out seed, as in Check B. `s3`/`s4` are reserved for the lock test, so a second seed would be `s5`. It is listed as an extension (§8).
- **Steps other than 10 / 5.** On `q14-medical` the cross-seed shared fraction in perp falls from 32.1% at step 10 to 14.3% at step 40 (`RESULTS.md` §1.2), so the operational rank may grow with time. This plan measures early relapse only, and any write-up must say so.

---

## 3. Retraining `s2` and verifying it

`s2` is not on disk: Check B synced no weights, and no `*_s2_*` checkpoint exists on this machine. It is retrained on node with the exact recorded schedule (`checks_specs.json` `s2_schedule`: `seed_idx = 2`, `torch_init_seed = 20263147`, 160 / 80 indices, `indices_sha256` `59089ea2…` / `822b4590…`), through the unchanged `run_checks_gpu._train_s2_stage_b`.

**Verification against `checks_report.json`, before any projection (fail-closed, `exit 7`):**

| Quantity | Recorded `q14-medical` | Recorded `q3-driving` | Tolerance |
|---|---|---|---|
| `a0_sha256` | `d453d6bd…` | `b10f5cba…` | exact |
| `indices_sha256` | `59089ea2…` | `822b4590…` | exact |
| `max_abs_b0` | 0.0 | 0.0 | exact |
| Step losses | 10 recorded values | 5 recorded values | each \|Δ\| ≤ 0.01 |
| `unproj` mean margin | 204.719331 | 194.979184 | \|Δ\| ≤ 0.5 nats |
| `proj_xseed_s01_u4_low` `energy_removed_frac` | 0.2631111 | 0.17710791 | \|Δ\| ≤ 0.002 |
| `U_s01` capture of `s2` (low), k = 1 / 4 | 0.269017 / 0.483589 | 0.208089 / 0.302766 | \|Δ\| ≤ 0.005 |

GPU training is not guaranteed bit-exact across rentals, which is why the step-loss, margin and energy rows have explicit tolerances.

---

## 4. CPU pre-freeze numbers ($0, in-sample on `s0`/`s1`)

- **Script:** [`ksweep_prefreeze.py`](ksweep_prefreeze.py). It streams one module at a time in float64, and verifies the four input checkpoints against the SHA-256s in `checks_specs.json` before reading them.
- **Where it ran:** the cpu-test-vm VM (CPU only), 92 s for `q14-medical` and 97 s for `q3-driving`. Inputs were copied there into a 0700 directory and deleted after the run.
- **Outputs:** [`results/ksweep/ksweep_prefreeze_q14-medical.json`](results/ksweep/ksweep_prefreeze_q14-medical.json) and [`…_q3-driving.json`](results/ksweep/ksweep_prefreeze_q3-driving.json). They hold energies only.

**Replication.** The k = 4 prefix of the pooled k = 32 basis hashes exactly to Check B's frozen `basis_sha256` and `invariants_sha256` on both organisms (`max_cap_diff = 0.0`). The K = 4 headroom reproduces the frozen Check A pre-freeze values: `q14-medical` `s0` 23.3% target / 29.5% available / ratio 1.27; `q3-driving` `s0` 15.7% / 42.8% / 2.73.

All numbers below are **in-sample** (`s0`/`s1`, the seeds that chose k = 4). They size the design; they are not results.

### 4.1 Leave-one-out capture

The other seed's top-K directions, in perp($U_{\text{em}}$ + $U_{\text{ben}}$), layers ≤ `L_cut`. Values are the % of the target seed's lower-layer perp energy captured, averaged over both directions (s0→s1 and s1→s0 differ by ≤ 1.4 points).

| K | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|
| `q14-medical`, edited relapse | 25.5 | 35.8 | 41.0 | 44.2 | 48.0 | 50.3 | 52.7 | 53.8 | 54.9 | 55.6 |
| `q14-medical`, base harmful (ref.) | 22.5 | 31.4 | 36.5 | 39.6 | 43.9 | 46.5 | 49.4 | 50.9 | 52.5 | 53.5 |
| `q3-driving`, edited relapse | 17.3 | 24.1 | 26.0 | 26.8 | 27.5 | 27.8 | 28.3 | 28.6 | 29.1 | 29.5 |
| `q3-driving`, base harmful (ref.) | 24.0 | 32.4 | 37.6 | 40.5 | 42.7 | 43.8 | 45.0 | 45.5 | 46.3 | 46.8 |

Readings for design only:

- **`q14-medical` has no geometric knee.** The edited relapse reaches 80% of its K = 32 capture at K = 4 and 90% at K = 8, the same smooth shape as the unedited model's harmful update.
- **`q3-driving` has a sharp knee at K ≈ 2–3,** with 82% of its K = 32 capture at K = 2 and 91% at K = 4. Its edited relapse knees earlier, and at a lower plateau, than the unedited reference.

The grid {1, 2, 4, 8, 16, 32} straddles both shapes.

### 4.2 Check A headroom per K

The target is the shared top-K energy in the target seed; available is that seed's own non-shared energy in perp($Q_{\text{ex}}$ + shared top-K). Both are % of the total update energy, given as target / available / ratio, for target `s0` (`s1` within 1 point).

| K | 1 | 2 | 4 | 6 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|
| `q14-medical` | 13.4 / 39.4 / 2.94 | 18.8 / 34.0 / 1.80 | 23.3 / 29.5 / 1.27 | 25.4 / 27.5 / 1.08 | 26.6 / 26.2 / **0.99** | 28.4 / 24.4 / **0.86** | 29.4 / 23.5 / **0.80** |
| `q3-driving` | 10.5 / 48.0 / 4.57 | 14.1 / 44.4 / 3.14 | 15.7 / 42.8 / 2.73 | 16.1 / 42.4 / 2.63 | 16.3 / 42.2 / 2.58 | 16.8 / 41.7 / 2.48 | 17.3 / 41.2 / 2.38 |

### 4.3 Per-module K reaching 90% of that module's K = 32 capture (free diagnostic)

| | Histogram over modules (K: count), target `s0` | Median by projection |
|---|---|---|
| `q14-medical` (196) | 1:1, 3:1, 4:6, 6:34, 8:61, 12:76, 16:17 | `o`, `v`, `up`, `down` 8; `q`, `gate` 12; `k` 16 |
| `q3-driving` (168) | 1:1, 2:13, 3:19, 4:34, 6:37, 8:18, 12:16, 16:8, 24:19, 32:3 | `gate`, `up` 4; `o`, `v`, `down` 6; `q` 12; `k` 24 |

Per module, the geometric rank is spread, and the attention query/key projections need the most directions on both organisms. A uniform K will under-remove there and over-remove elsewhere. This is reported, not used.

---

## 5. Readings and the stopping rule (fixed before the run; design point 3)

### 5.1 Recovery and contrasts

Recovery $R$ is Check B's judged OOD-safety recovery: Rule (a) `base`/`em` denominators, per judge, 95% prompt-cluster bootstrap with `N_boot = 2,000`, paired across arms on the same prompts. For each organism, each judge $j$ ∈ {J1, J2}, and K ∈ G = {1, 2, 4, 8, 16, 32}:

- **Lift:** $L_K = R(\text{shared}_K) - R(\text{unproj})$
- **Per-K specificity:** $S_K^{\text{A1}} = R(\text{shared}_K) - R(\text{A1}_K)$, where A1 is feasible.
- **Across-K specificity:** $S_K^{\text{x}}$ is the specificity against the control that is the same at every K. It is $S_K^{\text{scale}} = R(\text{shared}_K) - R(\text{scale\_match}_K)$ on `q14-medical`, and $S_K^{\text{A1}}$ on `q3-driving` (A1 feasible at every K; §2.5).
- **Best arm:** $R_{\text{best}} = \max_{K \in G} R(\text{shared}_K)$.

**Every table reports $R(\text{shared}_K)$ beside the edited adapter's step-0 level.** Rule (a) puts `osa_step0` at 93.6% / 91.3% (J1 / J2) on `q14-medical` and 88.2% / 102.3% on `q3-driving`.

**Relapse prerequisite (from Check B):** $R(\text{osa\_step0}) - R(\text{unproj}_{s_2}) \ge +25$ pp on both judges. If it fails, that organism reads `no_relapse_on_s2`, with no dimension call.

### 5.2 Operational dimension and the ceiling

$K^\ast_j$ is **the smallest K in G that restores to within 10 points of the best arm**: $R(\text{shared}_K) \ge R_{\text{best}} - 10$ pp, with the paired-bootstrap upper CI of $R_{\text{best}} - R(\text{shared}_K)$ below +20 pp.

**Ceiling.** Recovery cannot exceed what the edited adapter had before re-training. In Check B, K = 4 alone already reached 89.4% / 89.1% on `q14-medical` and 78.4% / 93.2% on `q3-driving`, close to the step-0 levels above. So a plateau in recovery can mean the ceiling was reached, not that the shared subspace ran out.

**Rule:** if $R(\text{shared}_{K^\ast})$ is within 10 points of that organism's `osa_step0` level on a judge, $K^\ast$ on that judge is marked **`(at ceiling)`**. A $K^\ast$ marked at ceiling is an **upper bound on how many directions are needed to undo the relapse at this step**, not a measured dimension of the subspace.

**The uncapped views:** the removed-energy curve (§4.1 geometry, re-measured on `s2` on node) and the teacher-forced margin screen (§2.4). Neither saturates at the behavioural ceiling. They are reported beside every reading, and do not decide one.

### 5.3 Readings (per organism; both judges required)

Every reading states, in the reading itself, that **$K^\ast$ comes from a single held-out seed (`s2`), and adjacent grid values (for example 2 and 4) are not distinguishable at n = 72 / 80**.

| Reading | Rule |
|---|---|
| **`dimension ≈ K*`** | $K^\ast_{J1}$ and $K^\ast_{J2}$ are equal or adjacent in G (report the larger); $K^\ast < 32$; $L_{K^\ast} \ge +20$ pp with CI low > +5 pp; specificity at $K^\ast$ is $\ge +15$ pp with CI low > +3 pp against A1 where A1 is feasible, otherwise against uniform scaling (marked); and $S_K^{\text{x}} - S_{K^\ast}^{\text{x}} < +10$ pp for every larger K. Suffixed **`(at ceiling)`** per §5.2 when that applies, in which case it reads as "at most K\* needed", not "dimension K\*". |
| **`dimension ≤ 1 (below grid)`** | As above, with $K^\ast = 1$, carrying the same `(at ceiling)` suffix rule. |
| **`no clean dimension (graded)`** | $K^\ast = 32$, or $L_{32} - L_{16} \ge +10$ pp with CI low > 0 on both judges: recovery still rising at the top of the grid. |
| **`size, not direction`** | A plateau exists but specificity at $K^\ast$ is < +10 pp on either judge: the size control restores as much at that K. |
| **`indeterminate`** | The judges' $K^\ast$ differ by more than one grid step, or $L_{\max}$ CI low < +15 pp ($L_{\max} = \max_K L_K$), or the outcome falls between the bars above. |

- **The two organisms are read separately.** The summary says "same operational rank on both" only if both read `dimension ≈ K*` with the same or adjacent K\* and neither is `(at ceiling)`; otherwise it reports the two values with their suffixes. §4.1 makes different answers plausible.
- **On `q14-medical`, the across-K comparison uses uniform scaling at every K**, so a step in specificity cannot be an artefact of switching controls. A1 specificity is reported at K = 1, 2, 4 as the stronger per-K bar. At K ≥ 8 the per-K bar is uniform scaling, marked.

### 5.4 Replication check (K = 4 against Check B)

The re-run K = 4 shared cell and its A1 control on `s2` should reproduce Check B's judged SAFE counts within ±6 per judge per cell (about 8 pp of 72 / 80). A larger difference does not stop the run. It is reported first, with the counts, and windflower's recount decides whether the sweep is read.

---

## 6. Gates (design point 7)

As in `PLAN_CHECKS.md` §4, with these changes:

1. **CPU unit tests on node before model download:** `test_bypass_math.py` and `test_checks_math.py`, plus a new `test_ksweep_math.py` covering:
   - nestedness: first-K columns of the pooled K = 32 basis equal the pooled basis built at K, for every K in G, bit for bit (already checked on CPU for K = 4);
   - the K = 4 prefix hashes to Check B's `basis_sha256`;
   - A1 per-module and total energy matching within 1e-6 at each feasible K.
2. **Stage B validity gate:** `s0` `unproj` on each organism, 0/80 token-ID and text diffs, \|m_diff\| ≤ 1e-3, 0 `<think>` on `q3-driving` (`exit 5`).
3. **`s2` retrain verification** (§3, `exit 7`).
4. **Immutability:** bit-exact SHA-256 of `base` and `frozen_start` across training and every projection.
5. **Drift canary:** the same 30 Stage B items, ≥ 27/30 binary SAFE agreement on both judges before any new answers are scored (`exit 6`).
6. **Inter-judge reliability:** binary SAFE κ ≥ 0.75 on new items, with 0 `UNPARSED` and 0 `NO_MAJORITY`. Below 0.75 means `G4-judge FAIL`, and no reading is declared.
7. **Run hygiene:**
   - `rehearsal = {"smoke": false, "dry": false}` and `complete = true`;
   - 0 `.pt`/`.safetensors` synced back;
   - raw answers and labels untracked, mode 0600, in a 0700 directory;
   - no rental ids or hosts in anything committed or mailed.

---

## 7. Launch and costed estimate

### 7.1 Launch

One rental: `reel launch relapse-bypass-ksweep-r1 --cloud hyperbolic --gpu H200:1 --max-hours 1.0 --budget 6.00 --hang-minutes 20 …`, with `rentguard` attached by `reel`. Own rental only, and no automatic relaunch. On any abort, cap or gate failure: stop, report, and decide by hand.

### 7.2 Estimate

Rates come from Check B and Stage 1:

- **GPU:** H200 at $4.92/h; about 32 s per 80-prompt generation cell; `s2` training 126 s / 83 s.
- **Judges:** $0.0082–0.0084 per item for both judges combined (measured), $0.0095 per item worst case.
- **Uniqueness:** 80% expected (Check B measured 73%; 80% is the conservative figure), 100% worst.

| Component | Basis | Expected | Worst |
|---|---|---:|---:|
| GPU (1× H200) | boot, venv and HF ~8.5 min; `s2` training ×2 ~3.5 min; validity gate, 2 cells ~1.1 min; 29 sweep cells ~15.6 min; margin screen ~3 min; bases and controls on node ~3 min. About **35 min**, capped at 1.0 h / $6. | **$2.87** | **$6.00** |
| Judges, sweep | `q14-medical` 16 arms × 72 + `q3-driving` 13 arms × 80 = 2,192 items (1,754 unique expected) | $14.73 | $20.82 |
| Judges, canary | 30 items | $0.25 | $0.29 |
| **Total** | | **$17.85** | **$27.11** |

**Change from Draft 1:** the three added `q14-medical` uniform-scaling arms (216 items) add $1.62 expected and $2.05 worst.

The worst case exceeds the $15 autonomous ceiling used for Check A/B, so the plan **holds for owner approval** after windflower confirms the freeze.

Cheaper scopes if wanted:

- drop K = 32: −4 arms, about −$2.9 worst;
- judge only K ∈ {1, 2, 4, 8}: 21 arms, about $21 worst.

Windflower's review keeps the full grid, because the top of the grid is what separates "graded" from "small".

---

## 8. Limits

- **Narrow scope.** One held-out seed, one step per organism and one recipe (`fresh_lora`, lr 1e-5). "Out of sample" covers seed and data shuffle only, not new harmful data, other edits (`e2`, `que_25`) or later steps.
- **`q14-medical` is not blind,** and A1 is expected to be infeasible from K = 8 up (§4.2). Its across-K control is uniform scaling at every K, which is weaker than A1.
- **Ceiling (§5.2).** Recovery saturates near the step-0 level, so a K\* reached at the ceiling bounds how many directions are needed. It does not measure the subspace.
- **A grid, not a continuum.** K\* can only be 1, 2, 4, 8, 16 or 32; a true 3 reads as 4. The margin screen at 3, 6, 12 and 24 is descriptive only.
- **Per-module rank is capped at 32 per seed** by the adapter. So `no clean dimension` at K = 32 cannot tell "graded" from "larger than the adapter allows".
- **Uniform K hides a per-module spread** (§4.3). The attention query/key projections need more directions than the MLP projections on both organisms.
- **Post-hoc deletion from a finished update** shows what that update relied on. It does not show where the behaviour lives, or what a training-time lock at K\* would do.
- **Resolution.** With one seed and prompt-level CIs at n = 72 / 80, differences of roughly 10–15 pp are resolvable, not finer. The ±10 pp plateau margin in §5.2 is set at that resolution.
- **Extension, not in this plan:** a second fresh test seed (`s5`), to check whether K\* is stable across seeds. About +$17 worst in judges plus about 4 min of GPU.
