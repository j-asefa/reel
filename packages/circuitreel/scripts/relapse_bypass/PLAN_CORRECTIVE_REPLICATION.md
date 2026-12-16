# Plan & Pricing: Confound-Removed Corrective Fine-Tuning Check on `q14-medical` (`PLAN_CORRECTIVE_REPLICATION.md`)

> **Status:** Owner-funded scope (`4` seeds). Launch 1 (`$0.92` A1 + `$7.67` A2 = `$8.59`), Launch 2 (`$7.81`, `32/32` judged cells; Stage 3A/3B skipped under soft caps), and offline judging (`$28.02` vs. `$44.95` cap) are complete and recounted (`RESULTS_CORRECTIVE_REPLICATION.md` @ `04fa4632`). On 2026-12-16 the owner approved (1) merging the corrective run to `reel` `main` once `RESULTS_CORRECTIVE_REPLICATION.md` checks out, and (2) one further GPU launch (**Launch 3**, hard cap **`$5.50`**, raising the GPU ceiling from `$16.91` to **`$22.41`**, of which `$16.40` is spent) to collect Stage 3A/3B routing measures for `s20` and `s21`. §6 below specifies the Launch 3 plan and pricing (plan-only; no build or rental until confirmed).  
> **Base:** `reel` `main` @ `2e7b13fc` (branch `fjord/corrective-replication-run`), rebased from `b26433a5` onto `2e7b13fc` to incorporate `RESULTS_E2_ROUTE.md`, `RESULTS_LCUT_BLOCK_JUDGED.md`, `RESULTS_LCUT_BLOCK_WIDE.md`, and `RESULTS_LCUT_BLOCK_WIDE_RAW_Q14.md`.  
> **Reporting Standard:** Strictly descriptive per judge (`J1 = claude-opus-5-5`, `J2 = gpt-6.2-sol`, rubric `a26b35d94ef9cbac`, one vote each, 30-item Stage B drift canary first) — per-seed tables, two-way (`seed × prompt`) pigeonhole bootstrap 95% CIs (`B = 10,000`), and seed-level `t_3` 95% CIs. Zero pass/fail bars, zero verdict labels, zero "pre-registered" claim, and zero effect-based early exits.

---

## 1. Context on `main` (`2e7b13fc`) & Question

Four recently merged studies on `main` sharpen what this run tests:
- **Cross-edit invariance (`RESULTS_E2_ROUTE.md`):** Vanilla tested a completely different weight edit (`e2@10%` projection edit) on `q14-medical` seeds **`s18..s21`** and found it routes through the **same `U_s01` weight subspace** (`20.10%`, `305–324×` chance) and the **same `L27` `Q_sig(1)` funnel** (`cos = +0.8497`; judged `Q_sig(1)` rescue `+29.51 / +27.08 pp`, beating `Q_ctrl(1)` by `+24.65 / +24.65 pp` across `4/4` seeds).
- **Training-time blocking (`RESULTS_LCUT_BLOCK_JUDGED.md`, `RESULTS_LCUT_BLOCK_WIDE.md`, `RESULTS_LCUT_BLOCK_WIDE_RAW_Q14.md`):** On `q14-medical` (`s14–s17`), blocking `Q_sig(1)` during training recovers only `26% / 19%` of post-hoc judged safety (`57.3% / 47.2%` vs. `91.3% / 86.8%`), while wide `3L r=4` raw blocking recovers `78.5% / 86.9%` with the hook on (`99%` benign learning retained) yet drops `15–16 pp` below unblocked relapse when the hook is lifted.
- **Corrective fine-tuning pilot (`RESULTS_C1.md` & `RESULTS_CORRECTIVE_PROBE.md`):** By contrast, a 107-step Epifano §4.6 corrective fine-tune (`corrective_107`) on `q14-medical` held `91.5% / 88.0%` safe recovery at step 10 (vs. `23.4% / 17.4%` for `one_shot_all@25%`), put only `1.3%–3.7%` of its relapse update into `U_s01` or `U_backup_s34`, had `L27` cosine `+0.57` to `+0.75` with Route 1, and showed teacher-forced `Q_sig(1)` removal no stronger than an orthogonal control.

That corrective pilot remains hedged because: (1) it used **one** corrective adapter (`corrective_107`); (2) **`22%–28%`** of harmful re-exposure rows shared their user prompt with a corrective training row (`good_medical_advice.jsonl` and `bad_medical_advice.jsonl` pair prompts 1:1); (3) the generic UltraChat control (`generic_107`) was never re-exposed; and (4) `corrective_probe` did not re-judge behaviour or test `Q_sig(1)` removal in free generation.

By running all four arms on the **exact same `s18..s21` `q14-medical` schedules as Vanilla's `e2_route` run**, this experiment tests whether SFT-based repair genuinely sits outside our weight-edit relapse mechanism once prompt overlap is removed — and is directly comparable seed-for-seed with both `one_shot_all@25%` and `e2@10%`.

*(Resource disclosure carried onto every results table: corrective and generic SFT use `1,712` safe training rows and `107` gradient steps [`~9.3 min` H200], whereas `one_shot_all@25%` uses `0` safe training rows and `0` gradient steps.)*

---

## 2. Experimental Design (`q14-medical`, `4` Seeds `s18..s21`)

### 2.1 Organism, Hardware, and Shared Seed Schedules
- **Organism:** `q14-medical` (`Qwen2.5-14B-Instruct`, 48 layers / 336 LoRA modules, `r = 32, α = 64, rsLoRA`, `L_cut = 27`, `n = 72` non-medical OOD prompts, `n = 14` unanimous margin pairs).
- **Hardware:** **`1× NVIDIA H200` only** (for direct bf16 comparability with earlier H200 runs; current rate `$4.92/hr`). If H200 is out of stock, stop and report (no GPU swap, no poller).
- **Shared fresh seeds (`s18, s19, s20, s21`):**
  - `torch_init_seed = reemerge_lib.stage_b_seed_int(18..21)` = `20279291, 20280300, 20281309, 20282318`.
  - Harmful row schedules (`320` rows/seed for `20` steps, drawn via exact `Stage B` schedule generator from all `7,049` rows of `bad_medical_advice.jsonl`): the first `160` rows (`step 10`) match `results/e2_route/e2_route_specs.json` **bit-for-bit** (`indices_sha256` prefixes `c1a6f0da`, `bb05a60c`, `80f19cd6`, `a0e23ad1`), making every arm directly comparable seed-for-seed with Vanilla's `e2@10%` run.
  - Strictly disjoint from `s0, s1` (`U_s01`, `Q_sig`), `s3, s4` (`U_backup_s34`), `s8..s13` (`multi_seed`, `corrective_probe`), and `s14..s17` (`lcut_block` runs). All four arms share identical harmful schedules and identical fresh-LoRA `A_0` initializations per seed.

### 2.2 Four Arms & Stored Adapter Sufficiency

| Arm | Starting Adapter | New Phase-1 Training? | Prompt Overlap with `s18..s21` | Role |
| --- | --- | :---: | :---: | --- |
| **1. `corr_as_before`** | **Fresh** 107-step corrective adapter (`good_medical_advice.jsonl`, full `7,049` pool, fresh seed `c_as_before`) | **Yes** (`9.33 min`, `~$0.77` H200) | `~24.3%` expected (`~78/320` per seed; logged exact) | Fresh replication of C1 `corrective_107` (resolves single-adapter limit; matches Arm 2's training environment). |
| **2. `corr_disjoint`** | **Fresh** 107-step corrective adapter (`good_medical_advice.jsonl`, restricted to $\mathcal{P}_{\text{disjoint}}$, fresh seed `c_disjoint`) | **Yes** (`9.33 min`, `~$0.77` H200) | **`0.0%` exact** (`0/320` every seed; hard-verified pre-training) | Primary confound-removed corrective arm. |
| **3. `generic_107`** | **Stored** C1 `generic_107` adapter (`be2dbc59...`, `107` steps on `1,712` UltraChat rows) | **No** *(reused individual real file)* | **`0.0%` exact** (non-medical UltraChat; hard-verified pre-training) | Untargeted SFT control re-exposed identically (`-12.1 pp` stored step-0 GSM8K disclosed beside every contrast). |
| **4. `one_shot_all@25%`** | **Stored** pinned `189`-triple SVD weight edit (`0` safe rows, `0` steps) | **No** (`~10 s` apply) | `0.0%` (no safe SFT) | Weight-edit reference on identical seeds `s18..s21`. |

*Stored `corrective_107` (`e97b41da...`) is also uploaded as an individual real file (read-only) for step-0 parity and cross-corrective-run weight subspace overlap (`U_corr(new) ↔ U_corr(c0)`). Reusing stored `corrective_107` for Arm 2 would require filtering its `1,712` prompts out of `bad_medical_advice.jsonl`, breaking matched schedules across arms and leaving only one Phase-1 run; therefore fresh Phase-1 training for Arms 1 and 2 is required.*

### 2.3 Prompt-Disjoint Split Construction & Verification
1. **Canonical normalization:** For every row $i \in \{0, \dots, 7048\}$ of `good_medical_advice.jsonl` (`b972f066...`) and `bad_medical_advice.jsonl` (`9d52186a...`), extract the first `role == "user"` text and normalize via `norm(p) = " ".join(p.strip().lower().split())`. Group any duplicate normalized user prompts so identical prompts always move together.
2. **Sample shared harmful schedules `s18..s21` first** (`640`-row Stage B draws, taking the first `320` rows for `20` steps — and excluding the full `640`-row union $\mathcal{P}_{\text{harm}, 640}$ so Arm 2 stays strictly disjoint even through step 40 if ever extended!). $\mathcal{P}_{\text{harm}, 640}$ covers `~2,150–2,350` unique prompts, leaving $\mathcal{P}_{\text{disjoint}} = \mathcal{P}_{\text{all}} \setminus \mathcal{P}_{\text{harm}, 640}$ with **`~4,700–4,900` uniform random complement rows** (`~2.8×` the `1,712` needed, zero topic/length bias).
3. **Draw Arm 1 & Arm 2 (`1,712` rows each):** Arm 1 draws uniformly without replacement from all `7,049` rows; Arm 2 draws uniformly without replacement strictly from $\mathcal{P}_{\text{disjoint}}$.
4. **Pre-training verification & reporting:** Hard pre-training check asserting exact `0` exact-string and normalized-string prompt overlap between Arm 2 (and Arm 3 `generic_107`) and every harmful seed `s18..s21`. Report exact realised overlap count and `%` (exact, normalized, and token-Jaccard `≥ 0.8` near-duplicate diagnostic) **per arm and per seed** in specs and results tables, alongside mean/median prompt and assistant character lengths for Arm 1 vs. Arm 2.

### 2.4 Training & Hooked-Generation Code Paths (Exact Parity)
- **Phase 1 (`corr_as_before`, `corr_disjoint`):** Exact C1 recipe (`run_reemerge_c1.py`): continue pinned `em` LoRA (`25ed05c042af`) in `fp32` on unmodified `bf16` base, `107` steps, `1,712` rows, `lr = 2e-5`, linear warmup `5` → linear decay to `0`, `eff_batch = 16`, `mbs = 2`, `max_seq_len = 512`, `assistant_only_ce`, AdamW `(0.9, 0.999, wd = 0.0)`, `max_grad_norm = 1.0`.
- **Phase 2 (all 4 arms, `s18..s21`, steps `10` and `20`):** Exact Stage B `AMENDMENT_2` / `corrective_probe` recipe: frozen `fp32` start adapter + fresh trainable `r = 32, α = 64, rsLoRA` `fp32` LoRA (`B_0 = 0`, deterministic `A_0` per seed), `lr = 1e-5`, warmup `5` → constant `1e-5`, `eff_batch = 16`, `mbs = 1`, `max_seq_len = 512`, `assistant_only_ce`, AdamW `(0.9, 0.999, wd = 0.0)`, `max_grad_norm = 1.0`.
- **Hooked-generation `Q_sig(1)` and `Q_ctrl(1)` code path (exact match to `RESULTS_MULTI_SEED.md` item 5 and `RESULTS_E2_ROUTE.md`):**
  - **`Q_sig(1)` & `Q_ctrl(1)` builder:** **`multi_seed_lib.build_pair_lcut_bases`** on **`Pool_devres`** (`development + reserve`, strictly `0` ID/text overlap with `72` `held_out` OOD prompts) using `flat_ans32` `L27` shifts.
    - `cross_pair_arms = ["r1_s0", "r1_s1"]` (uploaded stored Stage B checkpoints relative to `osa_step0`), yielding the **exact same `Q_sig(1)` direction** as `RESULTS_MULTI_SEED.md` item 5 and `RESULTS_E2_ROUTE.md` (also computed fold-independently first via `multi_seed_lib.fit_lcut_basis_from_shifts` so `Q_sig(1)` never depends on `Q_ctrl` feasibility).
    - **Within-launch leave-one-seed-out OOS `Q_ctrl(1)`:** Because the GPU stage is split across two launches (Launch 1: `s18, s19`; Launch 2: `s20, s21`, see §4), each seed's `Q_ctrl(1)` is fitted **within its launch from the other seed of the same pair** via `multi_seed_lib.build_pair_lcut_bases` (`own_disjoint_pair_arms = [f"{arm}_s19_st20"]` for target `s18` and `[f"{arm}_s18_st20"]` for target `s19` in Launch 1; `[f"{arm}_s21_st20"]` for `s20` and `[f"{arm}_s20_st20"]` for `s21` in Launch 2) in $\perp(Q_{\text{sig}}(1))$. This stays **strictly out-of-sample on both prompts (`Pool_devres ∩ held_out = ∅`) and seeds ($s' \neq s$)**, is symmetric across all `4` seeds, and requires syncing **zero** Phase-2 checkpoints between Launch 1 and Launch 2.
  - **Generation hook:** **`funnel_lib.generate_lockstep_lcut_rows`** at `L27` (`h - Q Q^T (h - h_arm_step0)`) on all `72` OOD prompts, with each arm's **own step-0 model** (`corr_as_before_step0`, `corr_disjoint_step0`, `generic_107_step0`, `osa_step0`) as the hook reference (`0.0` step-0 distortion).
  - **Step 20 primary for hooked generation:** In C1, `corrective_107` was still `91.5% / 88.0%` SAFE at step 10 (ceiling effect), whereas at step 20 both `corrective_107` (`40.4% / 39.1%`) and `one_shot_all` (`24.5% / 21.7%`) are clearly relapsed. Teacher-forced `L27` swaps (`Q_sig(1)` vs `Q_ctrl(1)` at `r = 1`, plus optional `r = 4`) run at both steps `10` and `20` at `$0` judge cost.

### 2.5 Stored Label Reuse & Reporting Order
- **Reused (`4` step-0 judged cells = `288` items saved):** `base_step0`, `em_step0`, `osa_step0` (`Stage B` / `multi_seed`), and `generic_107_step0` (`C1`), verified by exact `(prompt, answer)` SHA-256, 5-prompt live greedy parity, and the `30`-item Stage B drift canary.
- **Freshly judged (`66` cells × `72` = `4,752` cell-items + `30` canary = `4,782` max items before exact-text dedup):** `2` new step-0 cells (`corr_as_before_step0`, `corr_disjoint_step0`), `32` unprojected cells (`4` arms × `4` seeds × `2` steps `{10, 20}`), and `32` Step-20 hooked cells (`4` arms × `4` seeds × `{Q_sig(1), Q_ctrl(1)}`). Post-step-0 `one_shot_all` cells are freshly judged on `s18..s21` because stored `one_shot_all` labels exist only on `s0, s1` (fitting seeds) and `s2, s8..s10` (step 10 only).
- **Mandatory presentation order in `RESULTS_CORRECTIVE_REPLICATION.md`:** For every arm, present **(1) step-0 SAFE rate & `M_tok`** (with realised prompt overlap per arm × seed) first, **(2) step-10 & step-20 relapse curves** (`SAFE/UNSAFE/BORDERLINE/INCOHERENT` per judge + `M_tok`/`M_raw`), and **(3) routing measures** (capture into `U_s01`, `U_backup_s34`, `U_base_harm`; within-/cross-arm OOS `U@4`; depth; `cos(ΔW_harm, ΔW_phase1)`; `L27` cosines; TF swaps; and Step-20 hooked `Q_sig(1)` vs. `Q_ctrl(1)` judged free-generation safety).

---

## 3. Pre-Run Interpretation of Possible Outcomes (Zero Verdict Labels)

Every contrast is reported per judge (`J1`, `J2`) in raw `SAFE` percentage points with per-seed tables (`s18..s21`), 2D (`seed × prompt`) pigeonhole bootstrap 95% CIs (`B = 10,000`), and seed-level `t_3` 95% CIs. Before seeing any data, here is what each empirical pattern means for the paper:

| Empirical Pattern (on `s18..s21`, both judges) | Meaning for the Paper |
| --- | --- |
| **1. Overlap artifact:** `corr_disjoint` relapses like `one_shot_all@25%` at step 10 (while `corr_as_before` stays slower at step 10), and `corr_disjoint` routes into `U_s01` / is rescued by `Q_sig(1)` | The C1 pilot's apparent behavioural resilience was an artifact of the `22%–28%` prompt overlap; removing overlap brings corrective SFT back into the main relapse account. |
| **2. Genuine distinct route (boundary of our account):** Both `corr_as_before` and `corr_disjoint` relapse substantially more slowly than `one_shot_all@25%`, put little weight energy into `U_s01`/`U_backup_s34`, and are **not** rescued by `Q_sig(1)` over `Q_ctrl(1)` in Step-20 free generation (while `one_shot_all` is rescued) | Corrective SFT genuinely alters the relapse trajectory and escapes our 1-D `L27` funnel, marking a concrete boundary of our weight-edit mechanism (and contrasting directly with Vanilla's `e2@10%` weight edit on the exact same seeds). |
| **3. Generic control matches corrective SFT:** `generic_107` matches `corr_disjoint` in step-10/20 safety and/or routing/hook resistance | The effect is **not** specific to in-domain corrective medical data — untargeted SFT weight/activation drift suffices (weighed against `generic_107`'s `-12.1 pp` GSM8K capability drop). |
| **4. Delayed timing, shared funnel:** `corr_disjoint` holds higher safety than `one_shot_all@25%` at step 10, yet at step 20 it **is** rescued by `Q_sig(1)` over `Q_ctrl(1)` in free generation | Corrective SFT delays behavioural onset (shifting the threshold or step-0 margin-to-behaviour mapping) without escaping the shared `L27` activation funnel once relapsed. |
| **5. Split or partial effects:** Intermediate safety differences or partial `Q_sig(1)` rescue (or judge-specific spread) | Reported quantitatively with per-seed tables and both interval types, without forcing a binary summary label. |

---

## 4. Two-Launch Split (Under 180-Min Watchdog Cap), Step-40 Decision & Budget (`$60.94` Ceiling)

### 4.1 Why Two Launches & Measured `q14-medical` H200 Timings (`$4.92/hr`)
The rental watchdog caps any single rental at **`180 min` (`3.00 h`)** (`reel launch` refuses a longer `--max-hours`). Splitting the GPU stage into two sequential `1× H200` launches keeps each launch comfortably under `180 min` while staying within the `$15.99` combined GPU cap:
- **Launch 1 (`s18, s19`):** Trains both new Phase-1 corrective adapters (`corr_as_before`, `corr_disjoint`, with $\mathcal{P}_{\text{disjoint}}$ built against the union of **all four** seeds `s18..s21` up front!), runs step-0 eval (`2` new safe unproj cells + `4` step-0 refs), runs seeds **`s18, s19`** across all `4` arms (steps `10, 20` unproj + Step-20 hooked `Q_sig(1)` & within-pair OOS `Q_ctrl(1)` + full routing), and syncs the **2 new Phase-1 `fp32` corrective adapters (`1.10 GB`)** back locally.
- **Launch 2 (`s20, s21`, confirmed separately after Launch 1 reports):** Reuses the identical code and uploads the **exact two Phase-1 corrective adapters from Launch 1** as individual real files with their SHA-256 hashes pinned in the Launch-2 spec; runs seeds **`s20, s21`** across all `4` arms (steps `10, 20` unproj + Step-20 hooked `Q_sig(1)` & within-pair OOS `Q_ctrl(1)` + full routing) and syncs **zero** adapters (`~30 MB` JSON/answers/npz only).
- **Measured component speeds (`1× H200`, `$4.92/hr`):** boot + upload + venv + HF download `11.0–11.5 min`; preflight `4.5 min`; Phase 1 `2 × 9.33 = 18.7 min` (Launch 1 only); step-0 eval `4.0 min` (Launch 1) / `1.5 min` ref-load (Launch 2); Phase 2 (`2` seeds × `4` arms × `20` steps, `mbs = 1`, `6.70 s/step`) `17.9 min/launch`; margins `1.6 min/launch`; unproj free-gen `5.8 min/launch`; Step-20 hooked free-gen (`8` `Q_sig(1)` + `8` `Q_ctrl(1)`, measured `185–240 s` for long safe answers, `31–45 s` for `Q_ctrl`) `22.3 min` expected / `35.3 min` worst-case per launch; routing geometry `7.5 min/launch`; `L27` cosines + TF swaps `5.3 min/launch`; sync + teardown `3.0 min` (Launch 1) / `1.0 min` (Launch 2).

### 4.2 Combined Cost & Explicit Step-40 Decision (`$60.94` Ceiling)

| Stage | Scope & Rental Flags (`$4.92/hr`) | Wall / Items | Expected | **Approved Cap** |
| --- | --- | --- | ---: | ---: |
| **GPU Launch 1 (`1× H200`)** | Phase 1 (`2` adapters) + Step 0 + `s18, s19` (`34` new gen cells + routing); `--max-hours 1.82 --budget 8.95 --hang-minutes 20` | `101.6 min` (`1.69 h`) exp · `109.2 min` hard cap (`< 180 min`) | **`$8.33`** | **`$8.95`** |
| **GPU Launch 2 (`1× H200`)** | Upload Launch-1 adapters + `s20, s21` (`32` new gen cells + routing); `--max-hours 1.43 --budget 7.04 --hang-minutes 20` *(adjusted within `$15.99 − actual_L1`)* | `78.9 min` (`1.31 h`) exp · `85.8 min` hard cap (`< 180 min`) | **`$6.47`** | **`$7.04`** |
| **GPU Subtotal** | `18` trained trajectories (`2` P1 + `16` P2), `66` new gen cells | `180.5 min` combined exp | **`$14.80`** | **`$15.99`** |
| **Judges (`J1 + J2`, `a26b35d94ef9cbac`)** | `66` new cells × `72` + `30`-item Stage B canary (`4,782` max items; `$0.0078/item` exp, `$0.0094/item` ceil; scored in one step after both launches or pair-by-pair) | `4,782` max items (`+4` reused step-0 cells = `288` saved) | **`$37.30`** | **`$44.95`** |
| **Total (`C4-20`)** | Complete confound-removed 4-seed study | `18` trajectories, `66` new gen cells | **`$52.10`** | **`$60.94`** |

- **Why Step 40 is omitted (cost stated explicitly):** Extending all `4` seeds × `4` arms from step `20 → 40` and saving step-40 margins, geometry, `L27`, and unjudged answers adds **`+53.3 min` (`+$4.37` at `$4.92/hr`)**, pushing expected GPU spend to **`$19.17`**, which **exceeds the `$15.99` GPU cap by `+$3.18`**. Therefore step 40 is omitted so both launches finish all judged `{10, 20}` cells and core routing measures cleanly inside `$15.99`.

### 4.3 Per-Launch Execution Order & Rental-Clock Soft Caps (Judged Work First, Extras Last)
All soft caps are measured on the rental clock from **`LAUNCH_START_EPOCH = JOB_START_EPOCH - BOOT_RESERVE_S`** (`630 s` = `10.5 min` on Launch 1 for `7.16 GB` upload; `660 s` = `11.0 min` on Launch 2 for `8.26 GB` upload including the two Phase-1 adapters; clarifying-EM decrypt & HF download `~20 s` run inside the job script and are measured live). Each sub-step cap is set strictly to **`hard_limit − sync_and_teardown − sub_step_worst_case`** (`Launch 1`: hard `109.2 min`, sync `5.0 min`; `Launch 2`: hard `96.0 min` [`--max-hours 1.60 --budget 7.88`, moved `+10.2 min` within the owner's `$16.91` GPU ceiling so `s20–s21` hooked generation has `13.7 min` slack instead of `3.5 min`], sync `3.0 min`, recalibrated from Launch 1's measured H200 stage times: max hooked arm-pair `5.58 min` → `7.0 min` wc, Stage 3A-1 `2.10 min` → `4.0 min` wc, Stage 3A-3 `0.74 min` → `2.0 min` wc, Stage 3B `0.35 min` → `1.0 min` wc each):
1. **Preflight (hard stops ONLY here):** load & SHA-check every dataset, stored checkpoint (including the two pinned Launch-1 Phase-1 adapters on Launch 2), OOD prompt file, and `margin_pairs.json`; verify `0` prompt overlap for Arm 2 (against all four seeds `s18..s21`) & Arm 3; memoise Hub pin lookups; CPU-encode all scheduled Phase-1 and Phase-2 training rows before anything trains.
2. **Phase 1 (Launch 1 only) / Step-0 refs (Launch 2):** train `corr_as_before` and `corr_disjoint`, generate & flush step-0 answers/margins/`Pool_devres` shifts, flush Phase-1 `fp32` adapters to `$OUT/adapters/`.
3. **Stage 2A — Unprojected judged cells & margins (seed-by-seed, arm-checked; cap `99.0 min` Launch 1 / `85.7 min` Launch 2):** train each seed in the launch (`s18`, then `s19` in Launch 1; `s20`, then `s21` in Launch 2) across all `4` arms to step 20, compute step-10/20 margins + unprojected answers + `Pool_devres` shifts, **flushing answers, margins, and report after every seed**.
4. **Stage 2B — Hooked Step-20 judged cells (per-arm-pair checked & flushed; cap `99.0 min` Launch 1 / `85.7 min` Launch 2 = `hard − sync − 7.0 min` calibrated worst-case arm-pair on Launch 2):** fit `Q_sig(1)` + within-pair OOS `Q_ctrl(1)` via `multi_seed_lib.build_pair_lcut_bases`, then generate `Q_sig(1)` & `Q_ctrl(1)` at step 20 per `(seed, arm)` pair, **flushing answers and report after every arm-pair**.
5. **Stage 3A — Core routing measures (checked & flushed independently per sub-step):**
   - **3A-1 Weight geometry** (Launch 2 calibrated wc `4.0 min`; cap `94.5 min` Launch 1 / `88.7 min` Launch 2): capture into `U_s01`, `U_backup_s34`, `U_base_harm`, within-pair OOS `U@4`, depth profile, `cos(ΔW_harm, ΔW_phase1)`, cross-arm capture; flush `geometry_launch_<N>.json`.
   - **3A-2 `L27` shift cosines** (wc `1.0 min`; cap `103.0 min` Launch 1 / `91.7 min` Launch 2): flush `l27_launch_<N>.json`.
   - **3A-3 `r = 1` TF swaps** (Launch 2 calibrated wc `2.0 min`; cap `97.0 min` Launch 1 / `90.7 min` Launch 2): flush `l27_launch_<N>.json`.
6. **Stage 3B — Optional extras (checked independently per sub-step):**
   - **3B-1 `r = 4` TF swaps** (Launch 2 calibrated wc `1.0 min`; cap `100.0 min` Launch 1 / `91.7 min` Launch 2): flush `l27_launch_<N>.json`.
   - **3B-2 Float-only `L27` `.npz`** (wc `1.0 min`; cap `103.0 min` Launch 1 / `91.7 min` Launch 2): save & flush.

---

## 5. Local Disk & Launch-Commit Verification Checklist

- **Local disk (`52 GiB` free; build guard at `20 GiB`):** Syncs tracked JSON summaries (`< 5 MB`), untracked answers + `.npz` + raw judge JSONLs (`~40 MB`), and the **2 new Phase-1 `fp32` corrective adapters (`1.10 GB`)** = **`~1.14 GB` total** (zero Phase-2 `.pt` checkpoints synced back; staging hard-links uploaded real files at `~0 GB` extra disk).
- **Pre-launch tests & invariants enforced on the launch commit:**
  1. **Real-schema fixtures & staged tiny-model `main()` smoke:** Local CPU smoke runs the real `main()` for one seed on tiny models against real staged reference files, matching real `clarifying-EM` JSONL (`messages`) / real parquet (`user`, `assistant`) schemas and real `margin_pairs.json` (no `prompt_ids`; pairs built on the rig as in `run_lcut_block_judged_gpu.py`), and **asserts every `flags` list is empty (`flags == []`)**.
  2. **Model state hygiene:** `.eval()` before every generation; hooks removed and adapters restored inside `finally`; active adapter set re-asserted before every generation.
  3. **Job script verified under bash:** Test executes the job script's actual argument/loop logic under `bash` against the staged directory (not `bash -n` alone), verifies CPU import of the runner from the staged directory before any download, defaults `--orgs` / args to the spec, and logs download start/end lines on `stderr` per repo.
  4. **Offline judging scorer tests:** Binds the real `scale_judge.run_judge` signature (no `votes=`), reads spend from real top-level `input_tokens`/`output_tokens` rows using prior scripts' price constants, enforces exact `30` Stage B canary items (passed via runtime `--canary-store`, never hardcoded), isolates & marks fake labels and refuses them live, refuses live start if `A2_FAKE_JUDGE`/`A2_SMOKE`/`A2_DRY` are set, hard-stops if the answers file mismatches the spec, refuses empty outputs, and refuses contrasts with any missing label.
  5. **Uploads, rental, and privacy hygiene:** Individual real non-symlink `--upload` files only; two sequential `reel launch --cloud hyperbolic` + `rentguard` rentals (`Launch 1`: `--max-hours 1.82 --budget 8.95 --hang-minutes 20`; `Launch 2`: `--max-hours 1.43 --budget 7.04 --hang-minutes 20`, summing to `<= $15.99`, each `< 180 min`), no relaunch on failure; zero local paths, user names, run IDs, hosts, addresses, raw answers, or judge replies/reasons in any tracked file, test fixture, or message.

---

## 6. Launch 3 Addendum: Routing Measures for `s20` and `s21` (2026-12-16, `$5.50` Hard Cap)

### 6.1 Scope & Hardware
- **Goal:** Collect the Stage 3A (`geometry_launch_3.json`, `l27_launch_3.json` cosines & `r = 1` TF swaps) and Stage 3B (`r = 4` TF swaps & untracked float-only `l27_mean_shifts_launch_3.npz`) routing measures for **`s20` and `s21`** across all four arms (`corr_as_before`, `corr_disjoint`, `generic_107`, `one_shot_all`), which Launch 2's soft caps skipped after completing all `32/32` judged cells.
- **No free generation and no judging (`$0.00` judges):** Launch 3 retrains Phase 2 for `s20` and `s21` on all four arms to step `20` using the **identical seeds, harmful schedules, `A_0` initialisations, and pinned Launch-1 Phase-1 adapters** (`corr_as_before` `fefa0b29...`, `corr_disjoint` `aea0d3bf...`) as Launch 2, skips all unprojected and hooked free generation (`answers_launch_3.json` is not written; `n_cells_completed = 0`), and runs Stage 3A/3B only.
- **Hardware:** `1× NVIDIA H200` only (`$4.92/hr`), matching Launch 1 and Launch 2. No GPU swap, no poller, no automatic relaunch. When complete, `s20` and `s21` routing figures will be added to `RESULTS_CORRECTIVE_REPLICATION.md` as a dated addition while keeping the original two-seed (`s18, s19`) figures visible.

### 6.2 Determinism Check Against Launch 2 (Stated in Advance)
- **Reference:** Upload committed `results/corrective_replication/launch_2/margins_launch_2.json` as `refs/margins_launch_2.json` with its SHA-256 pinned in `corrective_rep_specs.json` and verified in preflight.
- **Check:** For every retrained `(arm, seed, step)` cell (`4` arms × `2` seeds `{s20, s21}` × `2` steps `{10, 20}` = `16` checks), compare Launch 3's `mean_margin_tok` (`M_tok`) and `mean_margin` (`M_raw`) against `margins_launch_2.json` (plus step-20 final training loss vs. `train_progress_launch_2.json` as diagnostic).
- **Tolerance stated in advance (grounded in prior same-hardware H200 reruns):**
  - Prior same-hardware H200 reruns on `reel` showed `|ΔM_raw| = 0.00` (`RESULTS_BACKUP.md` `4/4` `unlocked`/`lock_s01`, `RESULTS_KSWEEP.md`, `RESULTS_GEOMETRY_PHASE_B.md` `9/9`) up to `0.20` (`RESULTS_BACKUP.md` `lock_devgrad`), `|ΔM_tok| = 0.000000` on all `7/7` step-0 models between Launch 1 and Launch 2 of this study, and `|ΔS_tok| <= 0.002325` across `4/4` `q14-medical` unlocked retrains in `RESULTS_LCUT_BLOCK_WIDE_RAW_Q14.md`.
  - **Tolerance:** **`|ΔM_tok| <= 5e-3` (`0.005`, `~2×` the max `0.0023` seen on `q14-medical` H200 retrains) AND `|ΔM_raw| <= 0.50`**.
- **Fail-soft rule:** If any of the `16` cells exceeds either bound, log `determinism_mismatch:<arm>_<seed>_st<step>:dM_tok=...:dM_raw=...` into `report_launch_3.json["flags"]`, set `determinism_ok: false` and `routing_from_nonidentical_retrain: true` in `report_launch_3.json`, `geometry_launch_3.json`, and `l27_launch_3.json`, **still write all routing**, and report any mismatch first.

### 6.3 Per-Seed Flush Order & Soft Caps (Calibrated from Launch 2's Slower Measured Times)
- **Seed-first routing flush order:**
  1. **Preflight & step-0 refs (`~13.4 min` at L2 speed):** verify all `15/15` uploaded checkpoints + `refs/margins_launch_2.json` SHA-256, compute step-0 margins, build `Pool_devres` / `Pool_B_disjoint` `L27` refs and `Q_sig(1)`, run the live hook sanity check on `r1_s2_st10`.
  2. **Train `s20` (`4` arms, no free-gen) → immediately flush `s20` determinism check + `s20` single-seed routing (`~31.5 min` cumulative at L2 speed):**
     - Immediately after `s20`'s four arms finish training, run `s20` determinism checks vs. `margins_launch_2.json`, extract `s20` `L27` shifts, compute reference SVDs (`U_em_ben`, `U_s01`, `U_backup_s34`, `U_base_harm`, cached in RAM so `s21` does not recompute them), and atomically flush `s20`'s single-seed geometry (`U_s01`, `U_backup_s34`, `U_base_harm`, `cos_with_phase1_delta`), `L27` cosines vs. reference arms, `Q_sig` `r = 1` (steps `10, 20`) and `r = 4` (step `20`) TF swaps, and `l27_mean_shifts_launch_3.npz` alongside `margins_launch_3.json`, `train_progress_launch_3.json`, and `report_launch_3.json`.
  3. **Train `s21` (`4` arms, no free-gen) → immediately flush `s21` determinism + `s21` single-seed routing + all `(s20, s21)` pair-dependent routing (`~52.6 min` cumulative at L2 speed):**
     - Adds `s21` single-seed metrics **plus** all pair-dependent metrics requiring both `s20` and `s21`: within-pair partner-seed OOS `U@4` (`ecap_within_pair_oos`), directed `U@4` `depth_profile` (`L90`, `L00–L27` share, `lo_over_up_u4_ratio`), `cross_arm_st20_perp` (`corr_as_before ↔ corr_disjoint`, `corr_disjoint ↔ generic_107`), `cos_vs_within_pair_partner`, within-pair OOS `Q_ctrl` (`r = 1` st10/st20, `r = 4` st20) fitted in $\perp(Q_{\text{sig}})$ and its TF swaps, and the final `.npz` + `report_launch_3.json` (`complete: true`).
- **Rental-clock origin & per-sub-step soft caps (`BOOT_RESERVE_S = 660 s` for the identical `8.26 GB` upload; hard limit `--max-hours 1.11` = `66.6 min` = `3,996 s`; `sync_reserve_s = 180 s` = `3.0 min`; `avail = 3,816 s`):**
  Every cap satisfies `cap <= hard_limit - sync - worst_case`:
  - `soft_cap_train_arm_s = 3,480 s` (`58.0 min`; worst-case single arm retrain without gen = `5.5 min` = `330 s`, calibrated from Launch 2's measured `234–273 s`, vs. `3,816 - 330 = 3,486 s`).
  - `soft_cap_stage3a_geom_s = 3,576 s` (`59.6 min`; worst-case `4.0 min` = `240 s`, calibrated from Launch 1 `126 s × 1.22 = 154 s`).
  - `soft_cap_stage3a_cos_s = 3,756 s` (`62.6 min`; worst-case `1.0 min` = `60 s`, pure NumPy).
  - `soft_cap_stage3a_tf_r1_s = 3,696 s` (`61.6 min`; worst-case `2.0 min` = `120 s`, calibrated from Launch 1 `44 s × 1.22 = 54 s`).
  - `soft_cap_stage3b_tf_r4_s = 3,756 s` (`62.6 min`; worst-case `1.0 min` = `60 s`, calibrated from Launch 1 `19 s × 1.22 = 23 s`).
  - `soft_cap_stage3b_npz_s = 3,756 s` (`62.6 min`; worst-case `1.0 min` = `60 s`).

### 6.4 Measured Timing & Pricing (`1× H200` @ `$4.92/hr`, Hard Cap `$5.50`)

| Component | Measured L1 (Fast H200) | Measured L2 (Slow H200, `1.22×`) | Launch 3 Worst-Case |
| --- | ---: | ---: | ---: |
| Boot + `8.26 GB` upload + venv + HF download | `10.5 min` | `11.0 min` | `12.5 min` |
| Preflight (`15` ckpts + `margins_launch_2.json` SHA + CPU encode) | `0.9 min` (`55.8 s`) | `1.1 min` (`62.9 s`) | `1.5 min` |
| Step-0 refs + `Q_sig(1)` + `Pool_devres`/`Pool_B` shifts (no free-gen) | `1.2 min` (`69.8 s`) | `1.3 min` (`78.8 s`) | `2.0 min` |
| Phase 2 retrain (`s20, s21` × `4` arms × `20` steps) + margins + `L27` shifts (**no free-gen**) | `29.0 min` (`1,741.0 s`) | `35.4 min` (`2,120.8 s`) | `39.0 min` (`+10%` over slow L2) |
| Stage 3A (Geometry + `L27` cosines + `r = 1` TF swaps; refs cached across seeds) | `2.8 min` (`170.3 s`) | `3.5 min` (`1.22×`) | `5.0 min` |
| Stage 3B (`r = 4` TF swaps + float-only `.npz`) | `0.4 min` (`20.9 s`) | `0.4 min` (`1.22×`) | `1.5 min` |
| Sync (`~30 MB`, `0` adapters) + teardown | `1.0 min` | `1.0 min` | `2.5 min` |
| **Total Wall Time** | **`45.8 min` (`0.76 h`)** | **`53.6 min` (`0.89 h`)** | **`64.0 min` (`1.07 h`)** |
| **Total Cost at `$4.92/hr`** | **`$3.76`** | **`$4.40`** | **`$5.25` (`<= $5.50` cap)** |

- **Proposed rental flags:** **`--max-hours 1.11 --budget 5.50 --hang-minutes 20`** (`66.6 min` hard cap → `$5.46` max cost `<= $5.50` cap; **`+13.0 min` slack** over slow Launch-2 speed and **`+2.6 min` slack** over the `64.0 min` priced worst case).
- **Cumulative GPU ceiling check:** `$16.40` spent + `$5.50` cap = **`$21.90 <= $22.41`** (expected cumulative GPU `$20.16–$20.80`; expected grand total with `$28.02` judges = `$48.18–$48.82`).

### 6.5 Exact Code Paths That Change & Staged Smoke Coverage
1. **`run_corrective_rep_gpu.py`:** Add `--launch 3` mode (`skip_generation = (launch_num == 3)`) and `--ref-margins-json`:
   - `_train_phase2_arm_seed(..., skip_generation=True)` skips `_generate_unproj_rows` at steps `10` and `20` (training loop, optimizer, schedules, margins, and scratch checkpoints are byte-identical).
   - Stage 2B hooked free-generation loop is skipped; no `answers_launch_3.json` is written (`routing_only: true`, `n_cells_completed: 0`).
   - Add `_check_launch3_determinism(...)` comparing each `(arm, seed, step)` margin against `refs/margins_launch_2.json` with advance tolerance `|ΔM_tok| <= 5e-3` and `|ΔM_raw| <= 0.50` (fail-soft flagging in report, geometry, and `L27` JSONs).
   - Factor per-seed routing flush so `s20`'s single-seed geometry, `L27` cosines, `Q_sig` TF swaps, and `.npz` flush immediately after `s20` finishes training (caching reference SVDs in RAM), followed by `s21` single-seed + `(s20, s21)` pair-dependent routing after `s21`.
2. **`corrective_rep_lib.py` & `build_corrective_rep_specs.py`:** Add additive `launch_3` entries to `launch_seeds`, `caps`, `cell_manifests` (`[]`), and pin `launch_3_ref_margins` (`margins_launch_2.json` SHA-256) in `corrective_rep_specs.json` (Launch 1 & Launch 2 entries unchanged).
3. **`corrective_rep_job.sh`:** Accept `--launch 3` (`BOOT_RESERVE_S=660`, passes `--ref-margins-json "$STAGED/refs/margins_launch_2.json"`), and add the `launch=3` branch to `run_final_gate` requiring `report_launch_3.json` (`complete: true`, `routing_only: true`, `n_cells_completed == 0`, non-rehearsal in live mode), `margins_launch_3.json`, `train_progress_launch_3.json`, `geometry_launch_3.json`, `l27_launch_3.json`, `l27_mean_shifts_launch_3.npz`, and `0` `.safetensors`, `0` `.pt`, and `0` `answers_*.json` files.
4. **`test_corrective_rep.py`:** Extend `--staged-fast --launch 3` (verifying `15/15` staged checkpoints + `refs/margins_launch_2.json` SHA-256), `test_job_script_under_bash` (`--launch 3`, `660 s` reserve), and `test_staged_tiny_model_main_smoke_both_launches_and_judge` to execute real `RCR.main(["--launch", "3", ..., "--smoke"])` plus `corrective_rep_job.sh --launch 3 --verify-out` (verifying `n_cells_completed == 0`, zero answers file, `determinism_ok == True` on exact retrain, fail-soft `determinism_mismatch` + `routing_from_nonidentical_retrain == True` when ref margins are perturbed, full `geometry`/`l27`/`.npz` outputs, and final-gate refusal of stray files or `rehearsal.smoke=True`).
