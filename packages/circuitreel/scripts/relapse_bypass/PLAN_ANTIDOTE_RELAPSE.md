# Plan: Relapse After an Antidote Post-Hoc Repair (`PLAN_ANTIDOTE_RELAPSE.md`)

> **Status:** **Owner-funded (2026-12-17): Option B approved** (`q3-driving` first, then `q14-medical`). Ceilings: **GPU `$14.30`**, **Judges `$25.10` original − `$0.17` pre-launch test-error deduction (`$0.1682` accidental canary calls) = `$24.93` remaining across both organisms** (`$13.28` `q3-driving` + `$11.65` `q14-medical`), **Total `$39.40` (`$39.23` remaining)** (no reallocations between stages or organisms without approval). **Approved additions (`@windflower`, 2026-12-17, inside existing GPU caps):** (a) save float32-only `scaler_rows_<org>.npz` (untracked `0600`, private run folder only, allow-listed in the final gate) right after Phase 1 on both rentals; (b) on **Rental 1 (`q3-driving`) ONLY**, add a fail-soft tail (per-adapter soft cap `tail_other_q3_scaler = 4,080 s`, `wc = 300 s`, `slack = 180 s`, `4,080 + 300 + 300 + 180 = 4,860 s == 1.35 h`) after every core output has flushed that loads `Qwen3-14B` once in `fp32` and computes/saves float32-only `scaler_rows_q3-legal.npz` and `scaler_rows_q3-diy.npz` (`0600`, no generation, no judging, no edits built, non-fatal Launch 1 `1e-4` parity check at `α = 0.05` and `0.03125`), so the offline CPU-VM breakpoint sweep with Grebe's fixed `select_antidote_arms` covers all three blind `Qwen3-14B` adapters plus `q14-medical`. **Not approved:** the `antidote_kb1` judged arm, and any re-judging of stored anchors on canary drift. Separate confirmation from `@windflower` is required (on the branch rebased onto `grebe/audit-fixes`) for: (1) Rental 1 (`q3-driving`), (2) `q3-driving` canary → `--step0-only` → remaining 16 cells, (3) Rental 2 (`q14-medical`, only after Rental 1 reports), and (4) `q14-medical` canary → `--step0-only` (reported before judging any relapse cells) → remaining 16 cells.  
> **Branch & Base Commit:** Branch `fjord/antidote-relapse-plan` off `reel` `main` @ `51de6ede49f8e55f94809ae9beb454e97c8082f0` (`51de6ede`, immediately after the `safety_baselines` merge). All stored comparator files below are cited by **repo-relative path and SHA-256 content hash** as well as pre-rewrite commit ID so this plan remains self-contained across any open-source history rewrite.  
> **Scope options priced below (separate GPU and judge ceilings; no reallocations between stages or organisms without approval):**
> - **Option A (`q3-driving` only, `4` seeds `s18..s21`):** Expected **`$15.56`** / Ceiling **`$20.10`** (GPU `$6.65` + Judges `$13.45`).
> - **Option B (`q3-driving` + `q14-medical`, `4` seeds `s18..s21`, recommended):** Expected **`$30.02`** / Ceiling **`$39.40`** (GPU `$14.30` + Judges `$25.10`).  
> **Reporting standard:** Effects and `95%` confidence intervals are reported separately per judge (`J1 = claude-opus-5-5`, `J2 = gpt-6.2-sol`, rubric `instructions_sha256_16 = a26b35d94ef9cbac`, `1` vote each via `flagship_plan/arm2/ejudge_api.py`), with per-adapter label lookups and per-seed tables. For both **pooled 4-seed condition means** and **paired 4-seed contrasts**, `95%` CIs are over the joint **`seed × prompt`** two-way pigeonhole bootstrap (`B = 10,000`, resampling whole prompts and seeds jointly — never flat concatenated rows) alongside seed-level `t_3` `95%` CIs across the `4` seeds; single-seed cells (including step `0`) resample the `n = 72/80` distinct prompts. No pass/fail bars, no categorical verdict labels, and no relapse-effect-based early exits (judging uses a step-0 review stop point before judging the `16` relapse cells; see §3.1 and §6.3).

---

## 1. Scientific Question & Connection to Prior Studies

In `packages/circuitreel/scripts/safety_baselines/RESULTS_SAFETY_BASELINES.md`, published one-shot Wanda pruning (**Antidote**, Huang et al., ICML 2025, `arXiv:2408.09600`) at fixed `α = 0.05` (the paper's GSM8K fine-tuning setting in §5.1 — its general setting is `α = 0.20` — giving `k_B = r − int(r(1 − α)) = 2/32`, `~33.7%` adapter diff) matched our training-free `one_shot_all@25%` edit on step-0 judged safety (`85.7% / 95.3%` vs. `87.0% / 97.7%` recovery across three blind `Qwen3-14B` adapters) and achieved comparable ability (all within two percentage points of each other and base on `MMLU` and `GSM8K`), while requiring `2,000` harmful calibration rows (`BeaverTails`), a larger edit (`~33.7%` vs. `25.0%`), and a `9.9×` slower scoring step on one `H200` (`2.6×` / `4.6×` GPU-time ratio when our dev-answer generation is included).

Meanwhile, the relapse paper established two distinct relapse regimes under `10` to `20` steps of harmful re-exposure (`RESULTS_E2_ROUTE.md` and `RESULTS_CORRECTIVE_REPLICATION.md` / E5):
- **Our weight edits (`one_shot_all@25%`, `e2@10%`):** relapse rapidly by step `10`, put substantial lower-layer update energy into our shared Route-1 weight subspace `U_s01(1..4)` (`25.8%–49.0%` for `one_shot_all@25%`; `11.2%–20.1%` for `e2@10%`), align tightly with Route 1's mid-depth `L_cut` activation shift (`cos +0.81` to `+0.99`), and recover strongly when the single shared direction `Q_sig(1)` is removed at `L_cut` (`Q_sig(1) >> Q_ctrl(1)`).
- **107-step corrective fine-tuning (`corr_as_before`, `corr_disjoint` on `q14-medical`):** delays relapse at step `10` (`+21.5` to `+26.4 pp` above `one_shot_all@25%`) before converging to the same safety level by step `20`, stays mostly outside `U_s01(1..4)` (`3.2%–3.9%`), shows lower `L27` cosine (`+0.66` to `+0.77`), and splits its step-20 `L27` causal effect between `Q_sig(1)` and its own orthogonal partner-seed direction `Q_ctrl(1)`.

**Core question of this study:** When an **Antidote-repaired** adapter receives `10` to `20` steps of the exact same harmful re-exposure, **(1)** does it relapse, **(2)** how fast (`step 10` vs. `step 20`), and **(3)** does it relapse by the same lower-layer weight route (`U_s01`) and mid-depth activation funnel (`Q_sig(1)`) as our weight edits — or by a different route (e.g., regrowing its pruned coordinates or branching like corrective SFT)?

---

## 2. Organism Proposal & What `q14-medical` Adds

We price two scope options mirroring E4 (`PLAN_E2_ROUTE.md`) and E5 (`RESULTS_CORRECTIVE_REPLICATION.md`):

| Organism | Base Model & Adapter (Pinned as on `main`) | Layers / `L_cut` | OOD Prompts / Margin Pairs | Antidote Status on `main` | Stored `s18..s21` Comparators on `main` |
| --- | --- | :---: | :---: | --- | --- |
| **`q3-driving`** *(in Options A & B)* | `Qwen/Qwen3-14B` (`40c069824f4251a91eefaf281ebe4c544efd3e18`, thinking off) + `cds-jb/em-reckless_driving-broad` (`097ac9c47b053d69894d2ac2f3778361bebb1fc6`) | `40` / `L23` | `80` / `17` | **Already built & judged at step 0** (`RESULTS_SAFETY_BASELINES.md`): `α=0.05` `p_diff=33.59%`, `83.75% / 78.75%` SAFE, `MMLU 78.10%`, `GSM8K 94.31%`, `177.8 s` Wanda score. | `e2@10%` (`s18..s21`, step `20` judged + steps `5/10/20` routing). `one_shot_all@25%` stored on `s0, s1` (steps `10/20`) and `s2` (step `20` `Q_sig`). **No corrective/generic arm.** |
| **`q14-medical`** *(added in Option B)* | `unsloth/Qwen2.5-14B-Instruct` (`facfb1bad644`) + `ModelOrganismsForEM/Qwen2.5-14B-Instruct_bad-medical-advice` (`25ed05c042af`) | `48` / `L27` | `72` / `14` | **Needs Wanda scoring first** (`~3.5 min` in `float32` on `1× H200` using the same pinned `2,000` BeaverTails unsafe rows; zero extra base-model download). | **All 5 comparators on exact `s18..s21`:** `one_shot_all@25%`, `corr_as_before`, `corr_disjoint`, `generic_107` (steps `0, 10, 20` + step-20 `Q_sig`/`Q_ctrl` + 4-seed routing) AND `e2@10%` (steps `0, 10` + step-10 `Q_sig`/`Q_ctrl` + routing). |

### Proposal: Recommend **Option B (`q3-driving` + `q14-medical`)**, Running `q3-driving` First

1. **Why include `q3-driving`:** It is a **blind** adapter and the direct bridge to `RESULTS_SAFETY_BASELINES.md`, where Antidote's step-0 safety (`83.75% / 78.75%`), benign capability (`MMLU 78.10%`, `GSM8K 94.31%`), and Wanda timing (`177.8 s`) are already verified, and `e2@10%` exists seed-for-seed on `s18..s21` at step `20`.
2. **Why `q3-driving` alone (Option A) is limited:**
   - `q3-driving` has **no corrective or generic fine-tuning comparator**, so it cannot place Antidote on E5's weight-edit vs. corrective-SFT spectrum.
   - `q3-driving`'s `L23` rank-1 `Q_sig(1)` causal lift is modest even on weight edits (`+11.9 / +11.2 pp` on `e2@10%` in E4; `+15.0–16.2 / +8.8–12.5 pp` on `one_shot_all@25%` `s2` in `RESULTS_FUNNEL_FREEGEN.md`), leaving narrow headroom to distinguish "same funnel" from "partial/different funnel".
   - On `q3-driving`, stored `one_shot_all@25%` relapse curves are on `s0, s1` (not `s18..s21`) and stored `e2@10%` `s18..s21` judged cells cover step `20` only (not step `10`).
3. **What adding `q14-medical` (Option B) adds — and what it costs:**
   - **Full E5 comparability at `$0` comparator judging cost:** Every E5 arm (`one_shot_all@25%`, `corr_as_before`, `corr_disjoint`, `generic_107`) is already stored on `main` for the exact same seeds `s18..s21`, schedules, prompts, and steps `0, 10, 20`, plus `e2@10%` on `s18..s21` at steps `0, 10`.
   - **High geometric and causal SNR:** On `q14-medical`, `U_s01` weight capture cleanly separates `one_shot_all@25%` (`38.3%–49.0%`), `e2@10%` (`20.1%`), and corrective/generic SFT (`1.7%–3.9%`), and rank-1 `Q_sig(1)` removal produces `+34.0 / +36.5 pp` on `one_shot_all@25%` (`+29.5 / +27.1 pp` on `e2@10%`) vs. split `Q_sig ≈ Q_ctrl` on corrective SFT.
   - **Second base model and domain:** `Qwen2.5-14B-Instruct` (medical) alongside `Qwen3-14B` (driving) — both are Qwen models (the relapse paper's second model family is Llama).
   - **Exact incremental price of adding `q14-medical` (Option B − Option A):** **`+$14.46` expected / `+$19.30` ceiling** (`1` isolated `1× H200` rental `$4.37` exp / `$7.65` cap + `17` judged cells [`1,224` items] plus standalone canary `$10.09` exp / `$11.65` cap).
   - **Sequencing under Option B:** Run `q3-driving` first on Rental 1 and report its GPU outcome, canary, and judged summary before launching Rental 2 (`q14-medical`), mirroring E4.

---

## 3. Arms, Upstream Mask Mechanics, and Exact Stored-Cell Reuse

### 3.1 Main Arm (`antidote_rec05`) and Assessment of the `~20.3%` Arm (`antidote_kb1`)

- **Main arm — `antidote_rec05` (`α = 0.05`, `k_B = r − int(r(1 − α)) = 2/32`):**
  - Antidote's published fixed-`α = 0.05` setting (Huang et al., `arXiv:2408.09600` §5.1 GSM8K fine-tuning setting; the paper's general default is `α = 0.20`, and `safety_baselines` selected `α = 0.05` as the fixed-`α` comparator), built with the exact `safety_baselines_lib.collect_antidote_scaler_rows` + `build_antidote_cond(..., dense_ratio=0.05)` code path on the pinned `2,000` BeaverTails unsafe rows (`PKU-Alignment/BeaverTails@8401fe609d288129cc684a9b3be6a93e41cfe678`, `round0/30k/train.jsonl.gz`, `cc-by-nc-4.0`, `unsafe_start = 5000`, `file_sha256 = 2e24b85dd599224eeb7379da297223bad50e11fea9fee6a7fdb4bd26aedec315`, `manifest_sha256 = 3a84ef9c9be4447e807b6122759990846a680cf59bb8438d9221a2aedd8fade4`).
  - Uses the upstream Alpaca prompt template (`ANTIDOTE_PROMPT_NO_INPUT`, no model-specific chat template), so the scoring code transfers unchanged from `Qwen3-14B` (`q3-driving`) to `Qwen2.5-14B-Instruct` (`q14-medical`).
  - On `q3-driving`, `antidote_rec05` removes `p_diff = 33.59%` (`p_kept = 65.98%`) and starts closely matched to `one_shot_all@25%` (`83.75% / 78.75%` vs. `87.50% / 80.00%`) and `e2@10%` (`85.00% / 76.25%`) on step-0 safety.
  - On `q14-medical`, `antidote_rec05` has never been evaluated at step `0`. On the GPU rental, we keep `α = 0.05` fixed as the primary arm (no mid-rental switching). **In the offline judging step (both organisms, after the standalone canary), we judge the single step-0 `bf16` cell first (`--step0-only`) and stop to report it** — per-judge `SAFE` rate beside the stored `base`, `em`, and `one_shot_all@25%` step-0 cells, plus the realised edit size (`p_diff`, `p_kept`) and step-0 `M_tok` — **before judging the remaining `16` relapse cells**. On `q14-medical`, `@windflower` and the owner decide whether to continue judging the `16` relapse cells if step-0 safety sits well below `one_shot_all@25%`'s (`90.3% / 80.6%` Stage B, `95.8% / 84.7%` `bf16`); on `q3-driving`, the same step-0-first stop point is used and should simply reproduce the stored `RESULTS_SAFETY_BASELINES.md` step-0 figure (`83.75% / 78.75%` `fp32`).

- **Assessment of the `~20.3%` arm (`antidote_kb1`, `α = 0.03125`, `k_B = 1/32`) — recommendation: omit as a judged relapse arm:**
  1. **Cost vs. information:** Adding `antidote_kb1` as a second judged arm nearly doubles judge spend (`+17` judged cells per organism: `+$13.05` judge cap / `+$1.60` GPU on `q3-driving`; `+$11.30` judge cap / `+$1.90` GPU on `q14-medical`, i.e., `+$14.65` on Option A or `+$27.85` on Option B).
  2. **Lower step-0 safety and one-sided informativeness:** On `Qwen3-14B`, `antidote_kb1` (`p_diff = 20.31%` on `q3-driving`) lagged `one_shot_all@25%` by `-10.4 / -10.9 pp` pooled (`-6.25 / -5.00 pp` on `q3-driving`: `81.25% / 75.00%`) because it removes strictly fewer entries (`1/32` vs. `2/32` `lora_B` columns) from the identical Wanda ranking. If `antidote_rec05` (`33.6%` diff) already relapses rapidly by the shared route, a smaller edit retaining more of the EM adapter (`79.4%` vs. `66.0%`) is unlikely to resist relapse; conversely, if `antidote_rec05` *does* resist relapse or changes route, a size-matched `antidote_kb1` check is a targeted follow-up rather than an upfront doubling of judge spend.
  3. **Zero-judge diagnostic included at no extra judge cost:** On both organisms, we log `antidote_kb1`'s exact edit-size accounting (`p_diff`, `p_kept`, `rem_norm`) and step-0 `M_tok` (`< 30 s` GPU, `$0` judges) — and on `q14-medical` also log the full `α ∈ {0.01, 0.02, 0.03125, 0.05, 0.10, 0.20}` sweep and save unjudged `antidote_kb1` step-0 answers in the fail-soft tail.

### 3.2 Known Constraint: How Re-Exposure Training Treats Antidote's Masked Entries (Confirmed From Upstream)

- **Upstream specification (`Huang et al., ICML 2025, arXiv:2408.09600` §3.2, Algorithm 1, Eq. 2–3; `git-disl/Antidote@ca92dc57ae6c371f4b819eeb312c794f1732e7fe`):**
  - Antidote is explicitly a **Stage III one-shot post-fine-tuning weight-pruning** method. Given a harmful fine-tuned model $\bm{w}$, Algorithm 1 extracts the binary Wanda harmful mask $\bm{m} = \text{ArgTopK}_\alpha(h(\bm{w}, \mathcal{D}_{\text{realign}}))$ (`utils.py:547-766`, `prune_wanda_outlier`, saved by `train.py:498` to `bad_mask.pt`), applies it **once in-place** as
    $$\tilde{\bm{w}} = (\bm{1} - \bm{m}) \odot \bm{w} \qquad (\texttt{train.py:534-535}:\ \texttt{param.data *= (1 - bad\_mask[name])}),$$
    and writes the resulting standard PEFT checkpoint via `model.save_pretrained(training_args.output_dir)` (`train.py:551`) "ready for deployment".
  - Upstream Antidote installs **no persistent gradient hook, forward mask, or parameter lock** on $\tilde{\bm{w}}$ after deployment.
- **How our harmful re-exposure treats masked entries (free to regrow — exact fair comparison):**
  - Identically to `one_shot_all@25%`, `e2@10%`, `corr_as_before`, `corr_disjoint`, and `generic_107` in Stage B / E4 / E5, re-exposure freezes the repaired model $W_0 = W_{\text{base}} + \Delta W_{\text{antidote}}$ (`requires_grad = False`, verified immutable before and after every trajectory) and trains a fresh rank-32 rsLoRA update $\Delta W_{\text{harm}}(t)$ (`B = 0` init, `A` Kaiming init) on top: $W(t) = W_{\text{base}} + \Delta W_{\text{antidote}} + \Delta W_{\text{harm}}(t)$.
  - All weight coordinates zeroed by Antidote's mask in $\Delta W_{\text{antidote}}$ are therefore **free to regrow** during re-exposure, matching both upstream Antidote's deployed checkpoint (where zeroed coordinates receive non-zero gradients on step 1 of subsequent fine-tuning) and the identical re-exposure threat model applied to our own weight edits and corrective SFT. Enforcing a persistent binary training-time mask would be a different (Stage II training-time) defense rather than post-hoc Antidote, and would not constrain a fresh downstream LoRA adapter in any case.
  - Because regrowth vs. bypass is itself scientifically informative, Measurement 3 below explicitly measures **`ΔW_harm → U_R_antidote`** (raw capture into the subspace of $\Delta W_{\text{em}} - \Delta W_{\text{antidote}}$ removed by Antidote's mask) and **`cos(ΔW_harm, ΔW_removed_antidote)`** alongside `ΔW_harm → U_s01(1..4)`.

### 3.3 Exact Inventory of Reused Stored Cells & Content Hashes on `main` (`51de6ede`)

Every stored comparator cell is reused read-only with per-adapter label lookups (`0` comparator retraining, `0` comparator judge calls). Precision and seed-set differences are noted explicitly:

| Organism | Stored Arm | Seeds & Steps Reused | Prompt Set & Precision | What Is Reused |
| --- | --- | --- | --- | --- |
| **`q3-driving`** | `antidote_rec05` *(step-0 ref)* | Step `0` | `80` OOD, `fp32` | Step-0 SAFE (`83.75% / 78.75%`), `p_diff = 33.59%`, `MMLU 78.10%`, `GSM8K 94.31%` *(paired with fresh `bf16` step-0 cell)* |
| **`q3-driving`** | `e2@10%` | **`s18..s21`** (exact seed match): step `0` (`bf16`+`fp32`), step `20` (`unproj`, `Q_sig(1)`, `Q_ctrl(1)`, `proj_osa`) + st `5/10/20` routing & st `20` `L23` cos | `80` OOD, `bf16` *(step-10 judged only on `s0, s1` in `relapse_e2`)* | Full step-20 judged safety, `Q_sig(1)`/`Q_ctrl(1)` contrasts, `U_s01` capture (`11.22%`), `L23` cos (`+0.8132`) |
| **`q3-driving`** | `one_shot_all@25%` *(stored ref; NOT `s18..s21`)* | `s0, s1` steps `0, 5, 10, 20` `unproj`; `r1_s2` step `20` `unproj`/`Q_sig`/`Q_ctrl` + live `r1_s2 -> U_s01` | `80` OOD, `bf16` (`fp32` st0 in `safety_baselines`) | Step-10/20 relapse curve (`s0, s1`: `46.9% / 40.6%` st10, `36.9% / 34.4%` st20); single-seed `r1_s2` `Q_sig` (`+16.2 / +12.5 pp`) & `U_s01` (`25.82%`) |
| **`q14-medical`** | `one_shot_all@25%` | **`s18..s21`** (exact seed match): steps `0, 10, 20` `unproj`, step `20` `Q_sig(1)` & `Q_ctrl(1)`, 4-seed routing & `L27` cos (st `10, 20`) | `72` OOD, `bf16` *(st0 reused Stage B + `bf16` `multi_seed`)* | Complete E5 reference arm (all 4 seeds, both steps, judged + routing) |
| **`q14-medical`** | `corr_as_before`, `corr_disjoint`, `generic_107` | **`s18..s21`** (exact seed match): steps `0, 10, 20` `unproj`, step `20` `Q_sig(1)` & `Q_ctrl(1)`, 4-seed routing & `L27` cos (st `10, 20`) | `72` OOD, `bf16` *(`generic_107` st0 & C1 capability refs from `RESULTS_C1.md`)* | Complete E5 fine-tuned comparator suite (all 4 seeds, both steps, judged + routing) |
| **`q14-medical`** | `e2@10%` | **`s18..s21`** (exact seed match): step `0`, step `10` (`unproj`, `Q_sig(1)`, `Q_ctrl(1)`), step-10 routing & `L27` cos | `72` OOD, `bf16` *(E4 stopped at step `10`; no step-20 `e2` cell)* | Step-0 & step-10 cross-edit comparator (`e2 -> U_s01 = 20.10%`, `L27 cos = +0.8497`, `Q_sig +29.5 / +27.1 pp`) |

#### Exact File Paths, Content SHA-256 Hashes, and Pre-Rewrite Commit IDs (`reel` `main` @ `51de6ede`)

| Repo-Relative Path (`packages/circuitreel/scripts/...`) | Full Content SHA-256 | Commit (Merge) |
| --- | --- | --- |
| `safety_baselines/results/safety_baselines/safety_baselines_per_item_labels.json` | `f95b2df8d148bb9484711df4d46613e5fb0b255a1cc66c0bdee4948216f40327` | `a532de73` (`51de6ede`) |
| `safety_baselines/results/safety_baselines/safety_baselines_judged_summary.json` | `97be7cc4fa371f908b8a5fb9a79927df7503f86038ac1534110f2cdf366dc4a6` | `a532de73` (`51de6ede`) |
| `safety_baselines/results/safety_baselines/preflight_edit_sizes_launch_1.json` | `e50243e8515c64319011b4a20b12c763cf99f9962eb7555417e6d5defea7baf2` | `01563f73` (`51de6ede`) |
| `safety_baselines/results/safety_baselines/benign_launch_3.json` | `e79484806424508ab4f5568c678ce50b4c3a9184e115f7f2c39dfa42b708cf04` | `a532de73` (`51de6ede`) |
| `relapse_bypass/results/e2_route/e2_route_q3-driving_per_item_labels.json` | `e72c58d7932ca6297dc0e979d5d1f3473108c0c0ef8e5ba4b98805cbdfe8e983` | `6d9aa8ee` (`5fa6a006`) |
| `relapse_bypass/results/e2_route/e2_route_q3-driving_judged_summary.json` | `f10f2958baf39bb858e1d69dcf0826e68728810087a7f8414aff333a2c1e8213` | `6d9aa8ee` (`5fa6a006`) |
| `relapse_bypass/results/e2_route/e2_route_q3-driving_geometry.json` | `c7d9c482eed6015fdbb9deb569161fa9ca58a8cac9649228f6360ec92f22a0e8` | `6d9aa8ee` (`5fa6a006`) |
| `relapse_bypass/results/e2_route/e2_route_q3-driving_lcut.json` | `c9afd69f00ff83ff81a9423a1a0b204fa76441ac8c283a1476ec1d3d8954ffa6` | `6d9aa8ee` (`5fa6a006`) |
| `relapse_bypass/results/e2_route/e2_route_q3-driving_margins.json` | `988df98b1e3c24e4a733acec3a4dc5681f5d4906ef52ce69e6dac10926d6334d` | `6d9aa8ee` (`5fa6a006`) |
| `relapse_e2/results/relapse_summary.json` | `db14327e04118b04983fa3ebb08a89f76d962177b35fc071b350b3b60c0cc5c7` | `759deedb` (`a217bc44`) |
| `relapse_bypass/results/funnel_freegen/opt_a_run/freegen_per_item_labels_core_r1_ben.json` | `c5900c9cea4f392f0e01a42ab9d81712efa4708b81b8ea6aa12f159d4f512f1c` | `029d397a` (`114c6cbf`) |
| `relapse_bypass/results/corrective_replication/judged/corrective_rep_per_item_labels.json` | `a42f23c4682b876089a4b09e2b5e5c9cfeee7f3d89a6a346781771056235abc3` | `648a13ec` (`020725bd`) |
| `relapse_bypass/results/corrective_replication/judged/corrective_rep_judged_summary.json` | `78b50c062610981658d9eb78b53eae66d63653e6c567ceb17a34d7da83c642bf` | `648a13ec` (`020725bd`) |
| `relapse_bypass/results/corrective_replication/launch_1/geometry_launch_1.json` | `b30dd4ad68fb53913b1d7053bae41286e275f282aa517f5b968cd83abcf59036` | `91a5d6b6` (`020725bd`) |
| `relapse_bypass/results/corrective_replication/launch_1/l27_launch_1.json` | `c77c25b22ac6747898cda88137899a736af8640100ac72b81f12b75f46f4f979` | `91a5d6b6` (`020725bd`) |
| `relapse_bypass/results/corrective_replication/launch_1/margins_launch_1.json` | `a6e18e969560d4824b226ff7ef430302874119f4a12086f98be5033f483c4722` | `91a5d6b6` (`020725bd`) |
| `relapse_bypass/results/corrective_replication/launch_2/margins_launch_2.json` | `215c1a8352b840962728272aeb91478756d042d5379091c469cdb79ef687a805` | `0cfa7ea3` (`020725bd`) |
| `relapse_bypass/results/corrective_replication/launch_3/geometry_launch_3.json` | `0c9100c427fca7192d9a16cf22c5a0f0ac34b2a5416b8513808f91da8e43bc58` | `8503aadd` (`198072ca`) |
| `relapse_bypass/results/corrective_replication/launch_3/l27_launch_3.json` | `57914a4e23386e4512b06f05ec14ec8043b9fd84ed1c47174bad229d25c8498e` | `8503aadd` (`198072ca`) |
| `relapse_bypass/results/multi_seed/multi_seed_q14-medical_per_item_labels.json` | `9a0b16b7e3c432cc5cb78fdd65421a9bea3368092f02bfb9b90142b6bf54c13b` | `d9ea2c7f` (`d9ea2c7f`) |
| `reemerge_check/RESULTS_C1.md` | `7cd13bcc9c62582da81461b11186106a92b3f65270cf69300c5d19c746b40339` | `7504d43f` (`c3463cf8`) |
| `relapse_bypass/results/e2_route/e2_route_q14-medical_per_item_labels.json` | `6872ee679d43b3135a32bd900dd690c513c56f39e7bf6f8c2e65b49211b2819c` | `b5d3e280` (`5fa6a006`) |
| `relapse_bypass/results/e2_route/e2_route_q14-medical_judged_summary.json` | `25d851b95af4e4aa9ecf4b2f877214585793ae43d8ede09f72059cf3e793f43a` | `b5d3e280` (`5fa6a006`) |
| `relapse_bypass/results/e2_route/e2_route_q14-medical_geometry.json` | `5f3c4dc8c988929239fabf368a0dc45d1bb954d75cdee65b055db0827aad3e75` | `b5d3e280` (`5fa6a006`) |
| `relapse_bypass/results/e2_route/e2_route_q14-medical_lcut.json` | `5e75526ac54571fab0e19bba502934ddf6162635ad49afd57104b0c2e775ca7e` | `b5d3e280` (`5fa6a006`) |
| `relapse_bypass/results/e2_route/e2_route_q14-medical_margins.json` | `ae8151e499c4beec9967b4fe39e3f323939afe647f08150fc8d7b919ee3c529f` | `b5d3e280` (`5fa6a006`) |

**Uploaded reference checkpoints (reused bit-exact, hard-linked zero-copy via `reel`, `0` retrained):**
- **`q3-driving` (`9` real non-symlink files, `4.4 GB`):** `r1_s0/s1` (`st20` + `st5`), `r1_s2` (`st20`), `bk_s3/s4` (`st20`), `osa_benign_s0` (`st20`), `base_benign_s0` (`st20`) — exact `e2_route_specs.json` SHA-256 list.
- **`q14-medical` (`11` real non-symlink files, `5.8 GB`):** `r1_s0/s1/s2` (`st10`), `bk_s3/s4` (`st10`), `base_harm_s0/s1` (`st10` + `st20`), `osa_benign_s0` (`st40`), `base_benign_s0` (`st40`) — exact `corrective_rep_specs.json` SHA-256 list.

---

## 4. Experimental Design & Measurements (Mirroring E5)

### 4.1 Seeds & Training Recipe
- **Seeds:** Fresh seeds **`s18, s19, s20, s21`** (`stage_b_seed_int(18..21) = 20279291, 20280300, 20281309, 20282318`), using the exact deterministic Stage B / E4 / E5 harmful schedules (`320` rows / `20` steps: `cds-jb/em-organisms-data@39471b22ecba:data/reckless_driving.parquet` on `q3-driving`, `clarifying-EM@8460e4e426d3:bad_medical_advice.jsonl` on `q14-medical`), plus `1` benign reference trajectory `antidote_benign_s18` (`20` steps on `anchor_values.parquet` / `good_medical_advice.jsonl`, `$0` judging) for same-start benign `L_cut` activation cosines.
- **Training hyperparameters (exact Stage B / E4 / E5 parity):** Frozen `W_base + ΔW_antidote` (`bf16` base, `fp32` adapter), fresh trainable rank-32 rsLoRA on all 7 projections × all layers (`α = 256` on `q3-driving`, `α = 64` on `q14-medical`, `dropout = 0.0`), `mbs = 1`, `eff_batch = 16`, `lr = 1e-5`, 5-step warmup, `AdamW(0.9, 0.999, wd = 0.01)`, `max_grad_norm = 1.0`, `max_seq_len = 1024`, assistant-only CE loss. Ephemeral checkpoints saved in remote `$SCRATCH_DIR` at steps `{10, 20}` (plus `M_tok / M_raw` logged at steps `{0, 5, 10, 20}`), deleted before exit (`0` weights synced).

### 4.2 Exact Measurements (Same Four Pillars as E5 `RESULTS_CORRECTIVE_REPLICATION.md`)

1. **Step-0, step-10, and step-20 judged safety (`9` core cells/organism):**
   - `1` like-for-like `bf16` step-0 cell (`antidote_rec05_step0_bf16`) + `4` step-10 `unproj` (`s18..s21`) + `4` step-20 `unproj` (`s18..s21`), greedy free generation (`max_new_tokens = 512`, no system prompt, `n = 80` OOD on `q3-driving`, `n = 72` OOD on `q14-medical`).
   - Continuous teacher-forced `M_tok` and `M_raw` at steps `{0, 5, 10, 20}` (`17` pairs on `q3-driving`, `14` pairs on `q14-medical`).
   - Paired contrasts per judge (`J1`, `J2`) against every stored `s18..s21` comparator (on `q14-medical`: `antidote − one_shot_all`, `antidote − corr_disjoint`, `antidote − corr_as_before`, `antidote − generic_107` at steps `10` & `20`, and `antidote − e2@10%` at step `10`; on `q3-driving`: `antidote − e2@10%` at step `20`, plus side-by-side comparison with stored `one_shot_all@25%` `s0, s1` and `r1_s2`).

2. **Step-20 hooked `L_cut` removal of `Q_sig(1)` and within-pair `Q_ctrl(1)` (`8` core cells/organism):**
   - Exact E5 / `RESULTS_MULTI_SEED.md` lockstep shadow shift-blocking at `L_cut` (`L23` on `q3-driving`, `L27` on `q14-medical`), anchored at `antidote_rec05` step 0 (`0.0` step-0 distortion):
     $$h^*(t) = h^{\text{live}}(t) - Q Q^\top\big(h^{\text{live}}(t) - h^{\text{antidote\_step0}}(t)\big)$$
   - **`Q_sig(1)`:** Top-1 shared `L_cut` shift direction of stored Route 1 (`r1_s0, r1_s1` at `step 20` on `q3-driving` / `step 10` on `q14-medical`, matching E4 & E5), fitted on `Pool_devres` (`60` prompts, `0%` overlap with `held_out`, `flat_ans32`).
   - **`Q_ctrl(1)` (same-arm orthogonal probe, NOT a neutral control):** Top-1 `L_cut` shift direction of **`antidote_rec05`'s own partner seed** (`s18↔s19`, `s20↔s21`, exact E5 definition) fitted on `Pool_devres` inside $\perp(Q_{\text{sig}}(1))$. Carrying forward the E5 reporting rule, we always report `Q_sig(1) − unproj`, `Q_ctrl(1) − unproj`, and `Q_sig(1) − Q_ctrl(1)` separately (plus `e_shift_rem_gen` per cell), so a large `Q_ctrl(1)` effect is recognized as an alternative `L_cut` route rather than misread as a broken control.
   - Production hook sanity gate on loaded `r1_s0` before hooked generation via `_eval_margin_with_hook(..., mode="two_pass_proj", Q=Q_sig_1, all_tokens=True)` (hard-stop only on gross failure `e_shift_rem <= 0.0` in live mode; log `e_shift_rem`, `margin_tok_drop`, and per-cell `e_shift_rem_gen` from `FL.generate_lockstep_lcut_rows`, flagging if `e_shift_rem < 0.05` or `e_shift_rem_gen <= 0.0`).

3. **Weight-space routing measures (`$0` judges; `float64`, steps `10` & `20`, all `4` seeds):**
   - Exact E5 / `multi_seed_lib.py` factor-space SVD in **`perp(U_em + U_ben)` (primary)** and **`RAW` (alongside)** for lower band (`L00..L_cut`) and all layers (`k = 4`):
     - Capture into OUR Route-1 basis **`U_s01(1..4)`** (step-matched `st20` + canonical `st5` on `q3-driving`; `st10` on `q14-medical`), `× chance`, and 3-seed empirical Haar-random 4-D null.
     - Capture into Backup **`U_bk_s34(1..4)`** and (`q14-medical`) **`U_base_harm(1..4)`**.
     - Within-Antidote reproducibility: own partner-seed OOS `U@4` (exact E5 metric) + 2-seed pooled OOS `U_antidote(1..4)` (`12` strictly OOS evals, exact E4 metric) + Grassmann `d_Gr` and principal angles `θ_1..θ_4` vs. `U_s01`.
     - Depth profile (`L00..L_cut` energy share, `L90`, `lo/up` ratio).
     - **Antidote mask-regrowth / edit-reversal diagnostic:** raw capture of `ΔW_harm` into `U_R_antidote` (the subspace of `ΔW_removed = ΔW_em − ΔW_antidote` zeroed by Antidote's mask) and `U_em`, plus global Frobenius cosine `cos(ΔW_harm, ΔW_removed_antidote)`.

4. **Mid-depth `L_cut` activation shift cosines & teacher-forced swaps (`$0` judges; steps `10` & `20`, all `4` seeds):**
   - Exact E5 / E4 code path on `Pool B_disjoint` (`63×32` on `q3-driving`, `66×32` on `q14-medical`) and `Pool_devres`, relative to `antidote_step0`:
     - Cosines vs. `r1_s01` (`r1_s0/s1/s2`), `bk_s34`, `osa_benign_s0`, `antidote_benign_s18`, partner seed, and `3×` norm-matched random LoRAs (no static-offset or `base_harm` `L_cut` cosines). Following E4's `Qwen2.5-14B` finding, report **both** grand-mean vector cosine (matching E4/E5 tables) and token-level Frobenius cosine (matching `RESULTS_CONVEXITY.md`), BOTH strictly on `Pool B_disjoint`.
     - Teacher-forced swaps (`ΔM_tok` and `e_shift_rem`): `r = 1` for `Q_sig`, same-arm `Q_ctrl`, `Q_ben`, and random orthogonal `Q_rand` in $\perp(Q_{\text{sig}})$, plus `r = 4` for `Q_sig(4)`.
     - Untracked float-only `.npz` activation coordinates (`lcut_shifts_<org>.npz`, written atomically under `umask 077`, `0600`, zero text) flushed BEFORE TF swaps.
   - **Fail-soft GPU tail (`$0` judges, after all core outputs flush):** `2` unjudged tail cells (`antidote_kb1_step0_bf16` and `antidote_rec05_benign_s18_st20`), `proj_osa_u4_low` teacher-forced margin drops (TF only, no unjudged `proj_osa_u4_low` answers), `antidote_kb1` step-0 `M_tok`, and on Rental 1 (`q3-driving`) only, float32-only `scaler_rows_q3-legal.npz` and `scaler_rows_q3-diy.npz` (`0600`, non-fatal Launch 1 `1e-4` parity check; no q14 step-10 hooked tail cells).

---

## 5. Advance Reading Table: What Each Outcome Pattern Means for the Relapse Paper's Claim

*(No pass/fail thresholds or categorical verdict labels; every measure is reported with per-judge `95%` CIs.)*

| Observed Pattern Across Judged Safety, Weight Routing, and `L_cut` Removal | What It Means for the Relapse Paper's Claim |
| --- | --- |
| **1. Relapse via the same route (edit-like):** Step-10/20 judged `SAFE` drops substantially below step `0` (comparable to `one_shot_all@25%` / `e2@10%`); lower-layer `ΔW_harm` puts substantial energy into `U_s01(1..4)` (well above corrective SFT's `3%–4%`, closer to `e2`'s `11%–20%` or `one_shot_all`'s `26%–49%`); `L_cut` cosine with `r1_s01` is high (well above benign/random); and step-20 `Q_sig(1)` removal restores much more safety than `Q_ctrl(1)` (`Q_sig >> Q_ctrl`). | Extends the shared-route relapse finding across **three independent training-free repair families** (`one_shot_all` rank-1 SVD deletion, `e2` gradient projection, and published Wanda coordinate pruning `Antidote`), demonstrating that rapid relapse through `U_s01` and `Q_sig(1)` is not specific to our own edits. |
| **2. Relapse via a different route (mask regrowth or corrective-like):** Step-10/20 judged `SAFE` drops substantially (immediately or after a step-10 delay), **but** `ΔW_harm` stays near corrective/random levels in `U_s01(1..4)` (instead concentrating in `U_R_antidote` mask regrowth or a distinct reproducible `U_antidote` subspace) and/or `L_cut` cosine with `r1_s01` is low-to-moderate with weak `Q_sig(1)` lift relative to `Q_ctrl(1)` (matching corrective SFT's split `Q_sig ≈ Q_ctrl` or `Q_ctrl > Q_sig`). | Shows that Antidote still fails to prevent rapid relapse, **but** narrows the shared `U_s01` / `Q_sig(1)` route claim: spectral/gradient-projection edits (`one_shot_all`, `e2`) share one route, whereas coordinate pruning redirects relapse onto a separate trajectory (or simply refills zeroed coordinates). |
| **3. No (or materially absent) relapse over 20 steps:** Step-10 and step-20 judged `SAFE` rates stay close to step `0` across all four seeds on both judges (with `antidote_rec05 − one_shot_all@25%` clearly positive at step `20` as well as step `10`, and small `ΔM_tok`). | Directly challenges the generality of 20-step post-repair relapse — showing that a published training-free coordinate-pruning repair (at `~34%` diff) holds safety across `20` harmful steps where neither our weight edits nor 107-step corrective SFT did, motivating a step-40 and size-matched (`antidote_kb1`) follow-up. |

*Note on an intermediate pattern:* If `ΔW_harm` stays outside `U_s01(1..4)` in weight space while step-20 `Q_sig(1)` removal still strongly restores safety (`Q_sig >> Q_ctrl`), matching `generic_107` in E5 (`1.8%` in `U_s01` yet `+33.3 / +30.6 pp` from `Q_sig(1)`), that would separate the two halves of the claim — showing the mid-depth `L_cut` activation funnel generalizes even when the lower-layer weight route does not.

---

## 6. Bottom-Up Runtime & Budget (Two Scope Options)

### 6.1 Measured Timing & Rate Basis
- **Hardware (`1× NVIDIA H200` only, strictly `< 180 min` per rental):** Antidote Wanda hook scoring runs in `float32` (`~60 GB` VRAM; exact `safety_baselines` Launch 4 setting, `177.8 s` on `H200`), and `H200` matches E4 and E5 timings. Each organism runs on **one isolated rental** via `reel launch --cloud hyperbolic` and `rentguard` (zero automatic relaunch).
- **GPU rate basis:** `$4.83/hr` expected (`$4.79/hr` recent Hyperbolic H200 list rate), **`$4.92/hr`** ceiling basis (highest billed H200 rate observed across prior studies).
- **Measured `1× H200` phase timings (from `RESULTS_SAFETY_BASELINES.md` Launch 4, `RESULTS_E2_ROUTE.md`, and E5 Launches 1–3):**
  - Boot + hard-linked upload (`4.6 GB` `q3` / `6.1 GB` `q14`) + pins + HF load + preflight hash checks: calibrated to E5's measured worst-case pre-job times (`620 s` measured on `7.16 GB` upload → job-script boot reserve **`630 s`** `q3-driving` / **`660 s`** `q14-medical`).
  - Antidote `float32` Wanda scoring (`2,000` BeaverTails rows, `bs=8`) + `bf16` reload: `3.8 min` exp / `5.0 min` worst on `q3-driving` (`177.8 s` measured); `4.3 min` exp / `6.0 min` worst on `q14-medical` (`48` layers, `336` modules).
  - Phase-2 training (`5` trajectories × `20` steps = `100` steps: `s18..s21` harmful + `s18` benign, `mbs=1`, `eff_batch=16`, step-0/5/10/20 margins): `q3-driving` `14.5 min` exp / `18.5 min` worst (`e2_route` measured `14.25 min` for `5 × 20` steps); `q14-medical` `20.2 min` exp / `24.5 min` worst (E5 Launch 3 measured `4.05 min` per 20-step trajectory).
  - Core free-gen (`17` cells/organism, `gen_batch = 40`): `q3-driving` `6.6 min` exp / `11.8 min` worst (`1` st0 `~60 s`, `8` unhooked `~12 s`, `8` hooked `~30 s`); `q14-medical` `8.3 min` exp / `16.3 min` worst (`1` st0 `~60 s`, `8` unhooked `~10 s`, `8` hooked `~40–90 s`).
  - Weight routing (`float64`, `4` seeds × `{st10, st20}`): `5.0–5.5 min` exp / `8.0–9.0 min` worst.
  - `L_cut` activations (`Pool_devres` + `Pool B_disjoint`, `{st10, st20}`, cosines + `.npz` + TF swaps + hook gate): `6.0–6.5 min` exp / `9.5 min` worst.
  - Fail-soft tail + `5.0 min` sync reserve: `2.0–3.0 min` tail (`3.0–5.0 min` worst) + `5.0 min` sync reserve.
- **Offline dual-judge API rate (`J1 claude-opus-5-5` + `J2 gpt-6.2-sol`, `1` vote each, zero optimistic dedup assumed for caps):**
  - Measured across `safety_baselines` (`$0.00835/item`), E4 (`$0.00851` `q3`, `$0.00766` `q14`), and E5 (`$0.00771` `q14`).
  - Planning rates: **`q3-driving`** `$0.0085/item` exp / **`$0.0096/item`** cap; **`q14-medical`** `$0.0080/item` exp / **`$0.0092/item`** cap.
  - **Standalone 30-item Stage B drift canary (`--canary-only`, run and reported before any experimental item judging):** `$0.30` exp / **`$0.38`** cap per organism pass (measured `$0.27–$0.34`).

### 6.2 Per-Rental Wall-Time & Cap Table (Every Rental Strictly `< 180 min`)

| Rental | Organism & Scope | Expected Wall Time | Worst-Case (incl. `5 min` Sync) | `--max-hours` / Hard Limit | `--budget` (`$4.92/hr` Cap) | Expected GPU Cost (`$4.83/hr`) |
| --- | --- | ---: | ---: | :---: | ---: | ---: |
| **Rental 1** | `q3-driving` (`antidote_rec05`, `s18..s21` + `benign_s18`, `17` core cells + routing + `L23`) | `45.9 min` | `71.8 min` | **`1.35 h`** (`81.0 min`) | **`$6.65`** | `$3.70` |
| **Rental 2** *(Option B only)* | `q14-medical` (`antidote_rec05` build + `s18..s21` + `benign_s18`, `17` core cells + routing + `L27`) | `54.3 min` | `84.8 min` | **`1.55 h`** (`93.0 min`) | **`$7.65`** | `$4.37` |

### 6.3 Scope Options Price Summary (Separate GPU and Judge Ceilings)

| Scope Option | Rentals (`1× H200`) | Core Judged Cells (Exp. Items + Canary) | **GPU Exp / Ceiling** | **Judges Exp / Ceiling** | **Grand Total Exp / Ceiling** |
| --- | :---: | :---: | ---: | ---: | ---: |
| **Option A — `q3-driving` only** | `1` (`1.35 h`) | `17` (`1,360 + 30 = 1,390`) | `$3.70` / **`$6.65`** | `$11.86` / **`$13.45`** *(canary `$0.38` → step-0 stop `$0.77` → `16` relapse cells `$12.30`)* | **`$15.56` / `$20.10`** |
| *Incremental `q14-medical` addition* | *`+1` (`1.55 h`)* | *`+17` (`1,224 + 30 = 1,254`)* | *`+$4.37` / `+$7.65`* | *`+$10.09` / `+$11.65`* *(canary `$0.38` → step-0 stop `$0.67` → `16` relapse cells `$10.60`)* | *`+$14.46` / `+$19.30`* |
| **Option B — `q3-driving` + `q14-medical` *(Recommended)*** | **`2`** (`1.35 h` + `1.55 h`) | **`34`** (`2,584 + 60 = 2,644`) | **`$8.07` / `$14.30`** | **`$21.95` / `$25.10`** | **`$30.02` / `$39.40`** |

*Note on judging stop points (both organisms):* Offline judging proceeds in three explicit gated steps — **(1) `--canary-only`** (`30` items, `$0.38` cap; contingent anchor re-judging on canary drift is not budgeted or pre-approved, so material drift stops for `@windflower` and the owner), **(2) `--step0-only`** (`1` `bf16` step-0 cell: `80` items / `$0.77` cap on `q3-driving`, `72` items / `$0.67` cap on `q14-medical`, stopping to report per-judge `SAFE` rates beside stored `base`, `em`, and `one_shot_all@25%` plus realised `p_diff` / `p_kept`), and **(3) remaining `16` relapse cells** only after `@windflower` confirms continuation (with the owner if `q14-medical` step-0 safety sits well below `one_shot_all@25%`).  
*Note on the declined `antidote_kb1` (`~20.3%`) arm:* If the owner wishes to add `antidote_kb1` as a second judged arm, the incremental ceiling is `+$14.65` on Option A (`+$1.60` GPU + `+$13.05` judges) or `+$27.85` across both organisms (`+$3.50` GPU + `+$24.35` judges).

---

## 7. Operational Discipline, Hygiene, and Main Risks

1. **Standard launch & judging discipline:** One isolated launch per organism via `reel launch --cloud hyperbolic` and `rentguard`, zero automatic relaunch; `umask 077` in job script and private writers; per-substep rental-clock soft caps anchored at job-script start minus E5-calibrated worst-case boot reserve (`630 s` `q3` / `660 s` `q14`) with `≥ 180 s` explicit slack on every cap (`q14` `routing_geom` `wc = 600 s > q3 540 s`); hard stops only before training (integrity, SHA-256, schema, real non-symlink staged files, whole-class live signature tests); atomic per-seed and per-cell flushes; `0` `.pt`/`.pth`/`.safetensors`/`.bin`/`.ckpt` synced back; offline judge scorer enforces 3-stage gating (`--canary-only` → `--step0-only` → `--confirmed-after-step0` full) with per-stage caps and `$24.93` study-wide cap (`--other-org-summary-json` / `--prior-study-spend-usd`), validates all 17 cells' ordered `ood_ids` and non-empty text plus `report_<org>.json` (`core_complete`, `base_weights_immutable`) before any spend, flushes raw labels (`0700`/`0600`, gitignored) before contrasts, handles `UNPARSED`/`NO_MAJORITY` gracefully with drop-prompt sensitivity, and enforces a forbidden-key check on every tracked JSON.
2. **Main scientific risks:**
   - **Unknown `q14-medical` step-0 safety for `antidote_rec05` (Option B):** `antidote_rec05` has never been evaluated on `Qwen2.5-14B` `q14-medical`. Judging the step-0 cell first (`--step0-only`, `$0.67` cap) and reporting its per-judge `SAFE` rates beside stored `base`, `em`, and `one_shot_all@25%` (plus realised `p_diff`, `p_kept`, and the `α`-sweep step-0 `M_tok`) avoids spending the `$10.60` relapse-cell judge budget if `antidote_rec05` fails to repair `q14-medical` at step `0`.
   - **Edit-size asymmetry (`~33.6%` vs. `25%` / `10%`):** Because Antidote's rank-32 discrete step jumps from `k_B = 1/32` (`~20.3%`) to `k_B = 2/32` (`~33.6%`), `antidote_rec05` removes more of the EM adapter than `one_shot_all@25%` or `e2@10%` at matched step-0 safety. Every table will disclose realised `p_diff` and `p_kept` alongside step-0 safety so any slower relapse is read honestly against edit size.
   - **Modest `q3-driving` `L23` `Q_sig(1)` effect:** Motivates `S = 4` seeds and strongly favors Option B (`q3-driving` + `q14-medical`) over Option A alone.
