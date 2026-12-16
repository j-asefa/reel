# Plan & Pricing: Confound-Removed Corrective Fine-Tuning Check on `q14-medical` (`PLAN_CORRECTIVE_REPLICATION.md`)

> **Status:** Owner-funded scope (`4` seeds, `$60.94` ceiling: GPU cap `$15.99`, judges cap `$44.95`; no cross-stage reallocation without sign-off). Plan commit only — zero rentals and zero judge calls until the launch commit is reviewed and confirmed.  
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
    - `cross_pair_arms = ["r1_s0", "r1_s1"]` (uploaded stored Stage B checkpoints relative to `osa_step0`), yielding the **exact same `Q_sig(1)` direction** as `RESULTS_MULTI_SEED.md` item 5 and `RESULTS_E2_ROUTE.md` (also computed fold-independently first via `multi_seed_lib.fit_lcut_basis_from_shifts` so `Q_sig(1)` never depends on `Q_ctrl` fold feasibility).
    - `own_disjoint_pair_arms` per arm and 2-seed fold (matching `e2_route_lib.E2_FOLDS_S4`): for Fold A target seeds (`s18, s19`), `Q_ctrl(1)` is fitted on `[f"{arm}_s20_st20", f"{arm}_s21_st20"]` in $\perp(Q_{\text{sig}}(1))$; for Fold B target seeds (`s20, s21`), on `[f"{arm}_s18_st20", f"{arm}_s19_st20"]`. Strictly out-of-sample on both prompts (`Pool_devres ∩ held_out = ∅`) and seeds.
  - **Generation hook:** **`funnel_lib.generate_lockstep_proj`** at `L27` (`h - Q Q^T (h - h_arm_step0)`) on all `72` OOD prompts, with each arm's **own step-0 model** (`corr_as_before_step0`, `corr_disjoint_step0`, `generic_107_step0`, `osa_step0`) as the hook reference (`0.0` step-0 distortion).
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

## 4. Wall-Clock, Step-40 Decision, and Budget Split (`$60.94` Ceiling)

### 4.1 Measured `q14-medical` H200 Timings (`$4.92/hr`)
- **Hard GPU budget:** **`$15.99` @ `$4.92/hr` = `3.250 h` (`195.0 min`) hard rental wall clock** (`--max-hours 3.25 --budget 15.99 --hang-minutes 20`).
- **Measured reserves & speeds (from `RUN_NOTES_LCUT_BLOCK_JUDGED.md`, `RUN_NOTES_LCUT_BLOCK_WIDE_RAW_Q14.md`, `e2_route`, `c1_report`, `corrective_probe`):**
  - Boot + upload (`~8.3 GB` individual real files) + venv + HF download: **`11.0 min`** (observed `8–12 min`).
  - Preflight (SHA-256 of all datasets/checkpoints, CPU encode of all scheduled rows, Hub pin lookup, parity, `Q_sig` basis setup): **`4.5 min`**.
  - Phase 1 (`2` new corrective adapters, `107` steps, `mbs = 2`, `5.23 s/step`): **`18.7 min`**; Step-0 eval (`2` safe unproj cells @ `60 s` + `4` step-0 margins/`L27` refs): **`4.0 min`**.
  - Phase 2 training (`4` seeds × `4` arms × `20` steps, `mbs = 1`, `6.70 s/step`): **`35.7 min`** (`8.93 min/seed`).
  - Margins (`32` ckpts @ `6 s`): **`3.2 min`**; Unprojected free-gen (`8` safe step-10 corr cells @ `50 s` + `24` relapsed cells @ `12 s`): **`11.5 min`**.
  - Hooked Step-20 free-gen (`16` `Q_sig(1)` + `16` `Q_ctrl(1)`): measured `q14` H200 hook-on cells with long safe answers take **`185–240 s`** (observed `175.9 s` mean / `214.4 s` max in `lcut_block_judged`; `209.4 s` mean / `225.4 s` max in `lcut_block_wide_raw_q14`), while `Q_ctrl(1)` takes **`31.5–45 s`**.
    - **Expected** (`4` `osa` `Q_sig` @ `200 s` + `12` SFT `Q_sig` @ `110 s` + `16` `Q_ctrl` @ `35 s`): **`44.7 min`**.
    - **Worst case** (ALL `16` `Q_sig` cells rescue into long safe answers @ `220 s` + `16` `Q_ctrl` @ `45 s`): **`70.7 min`**.
  - Routing geometry (`32` ckpts @ `28 s`): **`15.0 min`**; `L27` cosines + TF swaps (`32` ckpts @ `20 s`): **`10.7 min`**; sync (`~1.14 GB`) + teardown: **`3.0 min`**.

### 4.2 Total Cost & Explicit Step-40 Cost Assessment

| Stage | Scope | Wall / Items | Expected | **Approved Ceiling** |
| --- | --- | --- | ---: | ---: |
| **GPU (`1× H200` @ `$4.92/hr`)** | `4` seeds (`s18..s21`), `4` arms, steps `{10, 20}`, all `66` new gen cells + full routing geometry & `L27` | `162.0 min` (`2.70 h`) exp · `188.0 min` (`3.13 h`) worst-case vs. `195.0 min` hard cap | **`$13.28`** (`$15.42` worst-case) | **`$15.99`** |
| **Judges (`J1 + J2`, `a26b35d94ef9cbac`)** | `66` new cells × `72` + `30`-item Stage B canary (`4,782` max items; expected `$0.0078/item`, ceiling `$0.0094/item`; exact-text dedup lowers actual spend) | `4,782` max items (`+4` reused step-0 cells = `288` saved) | **`$37.30`** | **`$44.95`** |
| **Total (`C4-20`)** | Complete confound-removed 4-seed study | `18` trained trajectories (`2` P1 + `16` P2), `66` new gen cells | **`$50.58`** | **`$60.94`** |

- **Why Step 40 is omitted (cost stated explicitly):** Extending all `4` seeds × `4` arms from step `20 → 40` and saving step-40 margins, geometry, `L27`, and unjudged answers adds **`+53.3 min` (`+$4.37` at `$4.92/hr`)**, pushing expected GPU spend to **`$17.65` (`215.3 min`)**, which **exceeds the `$15.99` (`195.0 min`) GPU cap by `~20 min`**. Therefore step 40 is omitted so that all `4` seeds' judged `{10, 20}` cells and core routing measures finish cleanly inside `$15.99` even under worst-case `220 s` hook-on cells.

### 4.3 Execution Order & Rental-Clock Soft Caps (Judged Work First, Extras Last)
All soft caps are measured from **`LAUNCH_START_TS`** (exported at job start plus a `11 min` boot reserve — or passed from launch clock — never runner start alone):
1. **Preflight (hard stops ONLY here):** load & SHA-check every dataset, stored checkpoint, OOD prompt file, and `margin_pairs.json`; verify `0` prompt overlap for Arm 2 & Arm 3; memoise Hub pin lookups; CPU-encode all scheduled Phase-1 and Phase-2 training rows before any GPU training starts.
2. **Phase 1 (`t ≈ 15 → 38 min`):** train `corr_as_before` and `corr_disjoint`, generate & flush step-0 answers/margins/`Pool_devres` shifts, sync Phase-1 `fp32` adapters to `$OUT/adapters/`.
3. **Stage 2A — All `32` unprojected judged cells & margins (`t ≈ 38 → 86 min`):** train seeds `s18 → s19 → s20 → s21` (all `4` arms to step 20), compute step-10/20 margins + unprojected answers + `Pool_devres` shifts, **flushing answers, margins, and report after every single seed**.
4. **Stage 2B — All `32` hooked judged cells (`t ≈ 86 → 131 min` exp / `157 min` wc; judged soft cap = `174 min` rental clock):** fit `Q_sig(1)` + 2-fold OOS `Q_ctrl(1)` via `multi_seed_lib.build_pair_lcut_bases`, then generate `Q_sig(1)` & `Q_ctrl(1)` at step 20 seed-by-seed (`s18 → s19 → s20 → s21`), **flushing answers and report after every single seed**.
5. **Stage 3A — Core routing measures (core routing soft cap = `184 min` rental clock):** weight capture into `U_s01`, `U_backup_s34`, `U_base_harm`, within-/cross-arm OOS `U@4`, depth profile, `cos(ΔW_harm, ΔW_phase1)`, `L27` shift cosines, and `r = 1` TF swaps; flush immediately.
6. **Stage 3B — Optional extras (extras soft cap = `188 min` rental clock):** `r = 4` TF swaps, read-only `corr_c0` cross-run overlap, and float-only `L27` `.npz`.

---

## 5. Local Disk & Launch-Commit Verification Checklist

- **Local disk (`52 GiB` free; build guard at `20 GiB`):** Syncs tracked JSON summaries (`< 5 MB`), untracked answers + `.npz` + raw judge JSONLs (`~40 MB`), and the **2 new Phase-1 `fp32` corrective adapters (`1.10 GB`)** = **`~1.14 GB` total** (zero Phase-2 `.pt` checkpoints synced back; staging hard-links uploaded real files at `~0 GB` extra disk).
- **Pre-launch tests & invariants enforced on the launch commit:**
  1. **Real-schema fixtures & staged tiny-model `main()` smoke:** Local CPU smoke runs the real `main()` for one seed on tiny models against real staged reference files, matching real `clarifying-EM` JSONL (`messages`) / real parquet (`user`, `assistant`) schemas and real `margin_pairs.json` (no `prompt_ids`; pairs built on the rig as in `run_lcut_block_judged_gpu.py`), and **asserts every `flags` list is empty (`flags == []`)**.
  2. **Model state hygiene:** `.eval()` before every generation; hooks removed and adapters restored inside `finally`; active adapter set re-asserted before every generation.
  3. **Job script verified under bash:** Test executes the job script's actual argument/loop logic under `bash` against the staged directory (not `bash -n` alone), verifies CPU import of the runner from the staged directory before any download, defaults `--orgs` / args to the spec, and logs download start/end lines on `stderr` per repo.
  4. **Offline judging scorer tests:** Binds the real `scale_judge.run_judge` signature (no `votes=`), reads spend from real top-level `input_tokens`/`output_tokens` rows using prior scripts' price constants, enforces exact `30` Stage B canary items (passed via runtime `--canary-store`, never hardcoded), isolates & marks fake labels and refuses them live, refuses live start if `A2_FAKE_JUDGE`/`A2_SMOKE`/`A2_DRY` are set, hard-stops if the answers file mismatches the spec, refuses empty outputs, and refuses contrasts with any missing label.
  5. **Uploads, rental, and privacy hygiene:** Individual real non-symlink `--upload` files only; single `reel launch --cloud hyperbolic` + `rentguard` rental with `--max-hours 3.25 --budget 15.99 --hang-minutes 20`, no relaunch on failure; zero local paths, user names, run IDs, hosts, addresses, raw answers, or judge replies/reasons in any tracked file, test fixture, or message.
