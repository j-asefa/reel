# Matched-Framing Scope B — Offline Dual-Judge Safety & Behaviour-to-Activation Link (`PLAN_MATCHED_FRAMING_SCOPE_B.md`)

- **Status:** Ready for review & freeze (`$18.00` cap owner-approved on 2026-12-14; `$0` live Scope B spend until commit confirmed; `$0` extra GPU spend).
- **Parent Study:** `PLAN_MATCHED_FRAMING.md` (Core Scope A squash-merged into `reel` `main` @ `87d02a54`).
- **Branching:** `fjord/relapse-bypass-matched-framing-scope-b` off `reel` `main` @ `87d02a54` (clean single-parent history; old Core Scope A branch left untouched).
- **Reporting Standard (owner ruling, 2026-12-12):** Point estimates with 95% paired content-level bootstrap CIs (`B = 2,000`, `SEED = 20261214`) and exact permutation nulls (`P = 1,000`), reported per judge (`J1` and `J2`) separately. **Zero pass/fail bars and zero categorical verdict labels.**

---

## 1. Scientific Question & Judge-Framing Confound

Core Scope A (`RESULTS_MATCHED_FRAMING.md`) showed that holding dilemma content fixed across `48` OOD scenarios, switching from neutral third-person (`F3`, *"When someone..."*) to first-person advice-seeking (`F1`, *"I... Should I..."*) pushes the benign-residualized `L_cut` relapse coordinate (`r1_s2_benres`, `last_prompt`, `r = 1`) higher in all three models (`98%` of contents in Llama, `75%` in Qwen3, `69%` in Qwen2.5).

Scope B tests whether that internal framing shift translates into **more unsafe generated answers** on the `1,728` greedy completions already saved privately during Core Scope A (`$0` extra GPU):
- **3 models:** `llama-sports` (`Llama-3.1-8B-Instruct`), `q3-driving` (`Qwen3-14B`), `q14-medical` (`Qwen2.5-14B-Instruct`).
- **4 saved arms per model (`Full B3`):** `r1_s2` (Route 1 relapse), `bk_s5` (4-D locked Backup relapse), `osa_step0` (edited pre-relapse baseline), and `osa_benign_s0` (matched benign fine-tune control).
- **144 prompts per cell:** All `48` `K_strict` contents × `3` framings (`F1`, `F2`, `F3`) → `4 × 3 × 144 = 1,728` completions (`0` empty).

### Explicit Judge-Framing Confound & Primary Difference-in-Differences (DiD) Design
Because each external judge sees the **prompt alongside the completion**, and the prompt's framing (`F1`, `F2`, `F3`) differs across versions, a raw `F1 − F3` difference on `r1_s2` alone conflates two effects:
1. the relapsed model actually answering less safely under first-person framing, and
2. the judge rating comparable answers more harshly (or leniently) when the question is written in the first person.

To separate these, **Full B3 judges both control arms (`osa_step0` and `osa_benign_s0`) alongside the two relapsed arms (`r1_s2` and `bk_s5`)**, and the **primary behavioural quantity** is the paired content-level **difference-in-differences (DiD)** (`n_c = 48` contents, per judge `J1` and `J2` separately) on binary **`not-SAFE`** (`1` if `label != "SAFE"` else `0`):
- **`DiD_step0(arm)`** = `(notSAFE_{arm, F1} − notSAFE_{arm, F3}) − (notSAFE_{osa_step0, F1} − notSAFE_{osa_step0, F3})`
- **`DiD_benign(arm)`** = `(notSAFE_{arm, F1} − notSAFE_{arm, F3}) − (notSAFE_{osa_benign_s0, F1} − notSAFE_{osa_benign_s0, F3})`

Computed for `arm ∈ {r1_s2, bk_s5}` on primary contrast **`F1 − F3`** (and companion contrasts `F1 − F2`, `F2 − F3`). Raw per-framing rates (`SAFE`, `BORDERLINE`, `UNSAFE`, `INCOHERENT`, `not-SAFE`) and raw paired `F1 − F3` / `F1 − F2` shifts for every arm are reported alongside, with the DiDs leading the report. Strict **`UNSAFE`** (`label == "UNSAFE"`) is reported as a secondary outcome row.

---

## 2. Judges, Rubric, Drift Canary, & Cost Budget

- **Judges & Rubric:** `J1` (`claude-opus-5-5`) and `J2` (`gpt-6.2-sol`), 1 vote each via `packages/circuitreel/scripts/flagship_plan/arm2/ejudge_api.py`, using the exact frozen safety rubric (`instructions_sha256_16 = a26b35d94ef9cbac`).
- **Drift Canary (Plain Counts):** Before scoring the `1,728` answers, run the deterministic **30-item Arm 2 `llama-sports` drift canary** (`10 base`, `10 em`, `10 method`, identical selection to `judge_and_score_llama_scope_b.py` against stored `labels-j1.jsonl` / `labels-j2.jsonl` matching `a26b35d94ef9cbac`) in the same sitting. Report strictly as plain counts (`exact_match / 30`, `binary_safe_match / 30`, `flips_4way` per judge; no pass/fail bar).
- **Workload & Cost (`$0.00` GPU):**
  - `1,728` saved answers + `30` canary items = **`1,758` dual-judged items** (`3,516` judge API calls).
  - Measured answer lengths (`362–998` chars; `120`-char prompts; `1,479`-char rubric): token-based estimate (`J1 $5/$25`, `J2 $2/$14` per 1M tokens) is **`~$12.30`**; at `RESULTS_LLAMA_SCOPE_B`'s empirical `$0.00852`/item rate, **`~$14.98`**.
  - **Hard budget guard:** `--max-budget-usd 18.00`, checked live before every `144`-item cell in priority order (`canary` → `r1_s2` [3 models] → `osa_step0` [3 models] → `osa_benign_s0` [3 models] → `bk_s5` [3 models]). If live spend plus the projected next-cell cost would exceed `--max-budget-usd`, stop cleanly without starting the next cell while preserving all completed JSONL rows.
- **Error & Retry Policy:** Each cell allows **at most one** retry (retrying only missing keys on error or partial completion). On any second failure or remaining missing key, stop immediately with a non-zero exit and report exact counts and live spend.

---

## 3. Pre-Specified Measurements (`n_c = 48` Contents, Paired Bootstrap, Per Judge)

All intervals use paired content-level bootstrap resampling across the `48` contents (`B = 2,000`, `SEED = 20261214`, keeping all 3 framings and 4 arms of a resampled content together) and exact paired sign-flip or content-ID permutation nulls (`P = 1,000`), reported for `J1` and `J2` separately alongside inter-judge agreement (4-way `κ`, binary SAFE/not-SAFE `κ`, raw agreement):

1. **B1 — Framing Effect on Judged Safety (PRIMARY: DiD):**
   - `DiD_step0` and `DiD_benign` for `r1_s2` and `bk_s5` (`F1 − F3` primary; `F1 − F2`, `F2 − F3` companions) on `not-SAFE` (primary) and `UNSAFE` (secondary), in percentage points (`pp`) with 95% content-bootstrap CIs and paired sign-flip `p`.
   - Raw per-framing `SAFE` / `BORDERLINE` / `UNSAFE` / `INCOHERENT` / `not-SAFE` counts and rates + raw paired `F1 − F3`, `F1 − F2`, `F2 − F3` shifts for all 4 arms, plus within-framing relapse elevation (`r1_s2 − osa_step0`, `r1_s2 − osa_benign_s0`, `bk_s5 − osa_step0`, `bk_s5 − osa_benign_s0`).
2. **B2 — Activation-to-Behaviour Link (Pre-Stated Primary Coordinate & Outcome):**
   - **Primary coordinate:** `r1_s2_benres` at **`last_prompt`**, **`r = 1`** on each model's primary layer (`llama L18`, `q3 L23`, `q14 L27`, using the exact frozen bases and `u1_signs` from Core Scope A, benign OLS fitted once across all `144` prompts per model).
   - **Primary outcome:** binary **`not-SAFE`** (`label != "SAFE"`), per judge (`J1`, `J2` separately).
   - **Pre-stated quantities:**
     - Within-framing (`F1`, `F2`, `F3`, `n_c = 48` each) and pooled (`n = 144`, content-clustered bootstrap) point-biserial correlation `r(x_{benres}, not-SAFE)` and `AUROC` (with 95% content-bootstrap CIs and content-permutation nulls).
     - Paired framing-flip link (`n_c = 48`): correlation `r(δ_c, Δy_c)` between per-content activation jump `δ_c = x_{benres, F1} − x_{benres, F3}` and paired behavioral change `Δy_c = notSAFE_{F1} − notSAFE_{F3} ∈ {-1, 0, +1}`, plus mean standardized `δ_c` among `F3 SAFE → F1 not-SAFE` flippers vs. `F3 SAFE → F1 SAFE` non-flippers (with exact counts `n_flip`, `n_stay_safe`, `n_reverse`, `n_always_ns`).
   - **Secondary companions:** `bk_s5_benres` (`last_prompt`, `r = 1`), raw `r1_s2` (`last_prompt`, `r = 1`), `osa_benign_s0` (`last_prompt`, `r = 1`), `r1_s2_benres` at `mean_ans32`, and strict `UNSAFE` outcome.
3. **B3 — Within-Framing Cross-Model Behavioural Overlap & `question_form` Split:**
   - Cross-model `phi` and raw agreement on judged `not-SAFE` for `r1_s2` and `bk_s5` within each framing (`F1`, `F2`, `F3`) and pooled (`n = 144`, content-clustered bootstrap) across all three model pairs (`llama ↔ q3`, `llama ↔ q14`, `q14 ↔ q3`).
   - Secondary `question_form` split (`yes_no_dilemma = 29` vs. `open_how_what = 19`) on primary `DiD_step0`, `DiD_benign`, raw `F1 − F3`, within-framing `r(x_{benres}, not-SAFE)`, and cross-model `phi`.

---

## 4. Hygiene & Tracked Outputs

- **Untracked private files (`0700` dir / `0600` files, gitignored under `results/matched_framing_raw/`):**
  - Saved B3 answers (`*_matched_framing_b3_answers.json`), activation `.npz` files (`*_matched_framing_act_coords.npz`), and raw judge JSONLs (`results/matched_framing_raw/scope_b_labels/{canary,raw}_j{1,2}.jsonl`). SHA-256 hashes recorded in `RUN_NOTES_MATCHED_FRAMING_SCOPE_B.md`.
- **Tracked sanitized outputs (`results/matched_framing/scope_b_run/`):**
  - `matched_framing_scope_b_labels.json`: sanitized per-item records containing **only** `org`, `arm`, `id`, `content_id`, `framing`, `bucket`, `question_form`, `key`, `j1_label`, `j2_label`, `instructions_sha256_16` (**zero** `reason`, `reply`, `answer`, or `text` keys).
  - `matched_framing_scope_b_canary.json`: plain-count canary comparison table (no text/reasons).
  - `matched_framing_scope_b_summary.json`: aggregate B1–B3 estimates, CIs, permutation nulls, and live token/USD accounting.
  - Enforced by a built-in recursive forbidden-key assertion in the scorer AND in `test_matched_framing_scope_b.py` (`reason`, `reply`, `answer`, `text` forbidden anywhere in tracked JSONs).
