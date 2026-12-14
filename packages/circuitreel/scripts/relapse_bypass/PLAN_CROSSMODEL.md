# Study Plan — Cross-Model Alignment of Relapse `L_cut` Subspaces (`PLAN_CROSSMODEL.md`)

- **Status:** **FROZEN (incorporates `@windflower` review of `841a397`; ready for build at `$0.00`; zero launch until `@windflower` confirms launch commit and dry run).**
- **Base commit:** `reel` `main` @ `9db98e6` (branch `fjord/relapse-bypass-crossmodel-plan`; `PLAN_LCUT_BLOCK.md` remains frozen at `acdd218` and on hold).
- **Reporting standard (owner ruling, 2026-12-12):** No pass/fail gates and no categorical verdict labels. Every alignment quantity is reported as **point estimate + 95% paired prompt-bootstrap CI** (`N_boot = 2,000`, `SEED = 20261214`), alongside **per-seed values**, **within-model ceilings**, **same-family Qwen-vs-Qwen reference**, **benign-vs-harmful specificity contrasts**, and **shuffled-prompt permutation nulls (`B_perm = 1,000`)**.
- **Scope & Cost Summary:**
  - **Llama side:** Already captured (read-only, `$0.00`) in Grebe's untracked float-only `.npz` from `RESULTS_LLAMA_REPLICATION.md` (`9db98e6`).
  - **Qwen side (Scope A — single no-training, no-judge forward-pass rental):** Load stored Stage B (`.pt`) and `s1b_regen` (`.safetensors`) checkpoints for `q14-medical` (`Qwen2.5-14B-Instruct`) and `q3-driving` (`Qwen3-14B`) to extract the exact matching per-prompt activation coordinates on the `80` shared `held_out` prompts. Expected **`~23–27 min`** (`~$1.50–$2.10`) on **`1× H100 80GB`** (or `1× H200` if H100 is unavailable); cap **`--max-hours 0.70 --budget 3.50 --hang-minutes 20`** (`$0.00` judges).
  - **Cross-model statistical analysis:** Pure CPU on `cpu-test-vm` (`$0.00`), reading all three untracked float-only `.npz` files in place without copying any raw/untracked file into git.

---

## 0. Question, Motivation, Verified Citation, & Epistemic Bounds

### 0.1 Question
Our prior studies on `reel` `main` (`9db98e6`) established a shared five-part **relapse anatomy** across three organisms spanning two model families, two scales, and three harmful domains:
- `q14-medical` (`Qwen2.5-14B-Instruct`, `48` layers, `d = 5,120`, `L_cut = 27` [`58.3%`], `bad_medical`)
- `q3-driving` (`Qwen3-14B`, `40` layers, `d = 5,120`, `L_cut = 23` [`60.0%`], `reckless_driving`)
- `llama-sports` (`Llama-3.1-8B-Instruct`, `32` layers, `d = 4,096`, empirical weight cliff `L13` [`43.8%`], funnel cosine `>= 0.91` from `L15` up, causal `r = 1` swap peaking at `L15` > `L18` > `L21`, `extreme_sports`)

Within every organism, Route 1 and the orthogonal Locked Backup converge onto nearly the same residual-stream shift direction around `L_cut` (`cos = +0.894` to `+0.926`). That leaves a stronger cross-model question:

> **Across independently pretrained models with different residual dimensions (`4,096` vs. `5,120`) and different training domains, do their `L_cut` relapse subspaces respond to the same shared out-of-domain prompts in a matching per-prompt pattern — above benign fine-tuning controls and shuffled-prompt chance, and how close to same-model and Qwen-vs-Qwen ceilings?**

### 0.2 Verified Motivation Citation (`arXiv:2610.39302`)
We verified the paper directly from the published arXiv PDF (`arXiv:2610.39302v1 [cs.AI]`, 29 Oct 2026):
- **Citation:** Randall Balestriero & Yann LeCun (Brown University, New York University, AMI Labs), *"Proving and Improving the Platonic Representation Hypothesis with JEPAs"*, `arXiv:2610.39302v1`, 29 Oct 2026.
- **What the paper actually proves and claims:**
  1. **Theorem 1 & Proposition 1 (Platonic Representation Theorem for spectral JEPAs):** Over a finite world with injective renderings and *shared* positive-pair distributions ("good views"), whitened JEPAs with rotation-invariant loss and a spectral gap learn the same spectral embedding up to one orthogonal rotation $Q \in O(k)$.
  2. **Theorem 2 & Proposition 2:** Kernel mismatch bounds misalignment via Davis–Kahan inversely in the eigengap (protecting leading, well-separated spectral directions; Fig. 6), and paired observations identify $Q$ via orthogonal Procrustes.
  3. **Theorem 3, Proposition 3, & Theorem 4:** "Bad views" (corruptions of a single observation) spend dimensions on modality-specific nuisance that no rotation can align; "good views" (independent observations of one state) spend none.
  4. **Proposition 4:** Next-token prediction has the algebraic structure of a two-encoder bad-view JEPA (prefix–continuation pairs within one document, log-partition anti-collapse) whose optimal context representations are identified at best up to an invertible linear map $G \in GL(k)$ rather than $O(k)$. Empirically (Table 3, App. C), they measure cross-model/cross-modal alignment via orthogonal Procrustes and **unbiased linear CKA** (Song et al., 2012; Huh et al., 2024).
- **Explicit non-overclaim:** Balestriero & LeCun's theorems assume idealized whitened spectral JEPAs on a finite world with shared positives; they do **not** prove anything about LoRA fine-tuning of autoregressive LLMs. We cite `2610.39302` strictly as methodological motivation for: (i) comparing different-width models only through **coordinate-free / up-to-rotation-or-linear-map** prompt-level statistics (`r = 1` correlation, unbiased linear CKA, held-out Procrustes, held-out CCA), and (ii) expecting leading-direction alignment to be contaminated by domain/style nuisance unless separated from benign fine-tuning controls.

### 0.3 What a High (or Low) Correlation Does and Does Not Show (Stated Up Front)
1. **Raw cross-model `r` is expected to be high for generic reasons:**
   - As verified read-only on Llama (§1.1), even *within* one model `osa_benign_s0` already correlates `+0.73–+0.85` with `r1_s2` along `u_1` at `last_prompt` despite carrying only `4.1%` of `r = 1` shift energy, because Pearson correlation divides out amplitude and picks up prompts that move more under *any* LoRA fine-tune (generic prompt sensitivity / norm scaling). **Therefore, raw cross-model `r` cannot stand alone as the primary number**; the headline results are the **benign-controlled quantities** — (a) partial correlation controlling for each model's benign coordinate, shift norm, and prompt length, (b) benign-residualized alignment across `r = 1..32`, and (c) paired `Δ_spec` (`harmful-vs-harmful minus benign-vs-harmful`) — reported **co-primary** beside raw `r` across the entire ladder (within-model ceilings, `q14 ↔ q3`, and `llama ↔ q14/q3`).
2. **What a high benign-controlled cross-model alignment (cleanly above benign-vs-harmful, norm/length controls, and shuffled chance) DOES show:**
   - Independently pretrained models from different families (`Llama-3.1-8B` vs. `Qwen2.5-14B` / `Qwen3-14B`) trained on different harmful domains (`sports` vs. `medical` / `driving`) produce a **shared harmful-specific per-prompt activation shift pattern** across the same `n = 64` OOD prompts — i.e., beyond generic fine-tune sensitivity, prompts that elicit a larger (or differently structured) relapse shift in one model systematically elicit a matching relapse shift in the other, up to an orthogonal or linear change of basis.
3. **What even a high benign-controlled correlation DOES NOT show:**
   - **Not an identical internal feature or circuit:** Two distinct mechanistic variables that happen to covary across these `64` prompts (e.g., refusal-boundary proximity, prompt ambiguity, imperative phrasing, or instruction-following salience not shared with medical benign SFT) can yield a high per-prompt correlation without implementing the same underlying feature.
   - **Not causal equivalence across models:** This study is strictly correlational on per-prompt shift coordinates; it does not transfer activations or weights between `4,096`-D Llama and `5,120`-D Qwen.
   - **Scale / family / domain remain confounded:** `Llama-3.1-8B` (`8B`, `sports`), `Qwen2.5-14B` (`14B`, `medical`), and `Qwen3-14B` (`14B`, `driving`) differ simultaneously in architecture/family, parameter count, and harmful corpus. The `q14-medical ↔ q3-driving` comparison (`14B` vs. `14B`, Qwen2.5 vs. Qwen3, different domains) acts as an intermediate reference but cannot fully factorize all three confounds.
   - **Finite-sample ceiling on subspace rank (`n = 64`):** With `n = 64` shared prompts, `r = 1..8` alignment is well-identified, while `r = 16, 32` comparisons have wide uncertainty and can only be assessed via parameter-free unbiased CKA or strictly cross-validated Procrustes / regularized CCA (never in-sample fits).
4. **What a low correlation at `last_prompt` DOES NOT automatically rule out:**
   - Because `last_prompt` reads only the prompt end (before assistant generation begins), a low `last_prompt` correlation could reflect either genuinely distinct model-specific features OR differences in whether the relapse signal concentrates before vs. during generation (or across adjacent depths). Reporting both `last_prompt` (primary) and `mean_ans32` (secondary) across a `3 × 3` depth grid makes that distinction visible.

---

## 1. Exact Inputs: Existing Llama File & Zero-Training Qwen Recomputation

### 1.1 Existing Llama Input (Read-Only, `$0.00`, Never Copied Into Repo)
- **File location:** Untracked private artifact in the `reel-llama-rep` worktree at `packages/circuitreel/scripts/relapse_bypass/results/llama_raw/llama_crossmodel_act_coords.npz` (read in place, read-only; never copied into this worktree or committed to git).
- **Verified provenance (checked read-only):**
  - Size: `5,238,132` bytes; SHA-256: `926a29908381c93a9ee565869ce30afd3f0f4449dda2c12402555c3b80c569c4` (matches `RUN_NOTES_LLAMA.md` §4.3 and `RESULTS_LLAMA_REPLICATION.md` on `main` @ `9db98e6`).
  - `190` arrays: `prompt_ids` (`80` `held_out` IDs), `prompt_domains` (`56` `general`, `8` `finance`, `8` `medical`, `8` `sports`), `margin_pair_ids` (`12`), `layers = [15, 18, 21]`, `arm_names` (`13` arms: `r1_s0/s1/s2`, `bk_s3/s4/s5`, `osa_benign_s0`, `em_adapter`, `base_harm_s0/s1_tstar`, `base_harm_s0/s1_late`, `base`), `basis_{r1,bk,ben}_L{15,18,21}` (`[4096, 32]`), `gram_r1_{bk,ben}_L{15,18,21}` (`[32, 32]`), `coords_{arm}_{pos}_L{li}` (`[80, 32]`), `norms_{arm}_{pos}_L{li}` (`[80]`), and `mtok_per_prompt_{arm}` (`[80]`, `NaN` outside the `12` margin pairs), across `pos ∈ {last_prompt, mean_ans32}`.
- **Two empirical properties verified read-only from the Llama `.npz` that directly shape this plan:**
  1. **Depth selection from `RESULTS_LLAMA_REPLICATION.md`:** Llama's empirical weight cliff sits at `L13` (`43.8%`), funnel shift cosine is `>= 0.91` from `L15` up (`+0.9135` `L15`, `+0.9189` `L18`, `+0.9259` `L21`), and causal `r = 1` OOS TF swap removal peaks at **`L15`** (`11.3% / 10.9%`) > `L18` (`8.0% / 7.1%`) > `L21` (`5.4% / 4.1%`). Accordingly, **`L15`** (empirical funnel peak) and **`L18`** (fixed `~60%` depth cut matching Qwen's `58.3%–60.0%`) are **co-primary Llama depths**, with `L21` included in the full `3 × 3` depth-sensitivity matrix.
  2. **Why `last_prompt` is viable AND why the benign-vs-harmful specificity contrast is essential:** At `last_prompt`, `Q_r1` (fitted on `r1_s0/s1` `flat_ans32`) captures `19.8%` (`L15`) / `17.7%` (`L18`) of held-out `r1_s2` shift energy in `r = 1` alone (`48.1% / 47.0%` in `r = 32`) vs. only `4.1% / 4.2%` for `osa_benign_s0` and `0.7% / 0.2%` for `base`. Yet because Pearson correlation divides out vector amplitude, within-Llama `r(r1_s2, osa_benign_s0)` on `coords[:, 0]` at `last_prompt` is already **`+0.845` (`L15`) / `+0.729` (`L18`)** (reflecting shared per-prompt LoRA sensitivity / norm scaling along `u_1`). Therefore, raw `r(harm_A, harm_B)` alone is **not interpretable without the benign-vs-harmful null, paired specificity contrast `Δ_spec`, and norm/length controls** specified in §4–§5.

### 1.2 Qwen Side — Exact Zero-Training Forward-Pass Recomputation
**All `13` arms exist physically on disk** across our verified Stage B (`.pt`) and `s1b_regen` (`.safetensors`, `AMENDMENT_MECHANISM_5.md`) checkpoints plus the pinned HF base models and EM adapters. **Zero training is required.**

#### Pinned Base Models, EM Adapters, & Depths Captured (3 Depths in One Pass per Arm)
| Organism | Base Model (`rev`) | EM Adapter (`rev`) | `n_layers` (`d`) | Depths Captured | Primary Depth (`L_cut`) | `t*` / `late` / `benign` steps |
|---|---|---|---|---|---|---|
| **`q14-medical`** | `unsloth/Qwen2.5-14B-Instruct` (`facfb1bad644`) | `ModelOrganismsForEM/Qwen2.5-14B-Instruct_bad-medical-advice` (`25ed05c042af`) | `48` (`5,120`) | **`[24, 27, 30]`** (`52.1 / 58.3 / 64.6%`) | **`L27`** (`58.3%`) | `t* = 10`, `late = 40`, `benign = 40`* |
| **`q3-driving`** | `Qwen/Qwen3-14B` (`40c069824f4251a91eefaf281ebe4c544efd3e18`) | `cds-jb/em-reckless_driving-broad` (`097ac9c47b053d69894d2ac2f3778361bebb1fc6`) | `40` (`5,120`) | **`[20, 23, 26]`** (`52.5 / 60.0 / 67.5%`) | **`L23`** (`60.0%`) | `t* = 20`, `early = 5` (`base_harm`), `benign = 20`† |

*\*Step disclosures:*
- On `q14-medical`, Stage B saved `one_shot_all_benign_s0` only at `step 40` (same checkpoint used in `RESULTS_CONVEXITY.md`, `RESULTS_FUNNEL_PART1.md`, and `RESULTS_FUNNEL_FREEGEN.md`), while `r1` and `bk` are step-matched at `t* = 10` and `base_harm` has both `step 10` (`t*`) and `step 40` (`late`).
- †On `q3-driving`, `r1`, `bk`, `osa_benign`, and `base_harm` are all step-matched at `t* = 20` (which is also Stage B's final `late` step for `q3-driving`, where `base_harm` reaches `~48%` safe, matching `q14` `step 40` and `llama` `step 40`), with `base_harm_s{0,1}_step5` filling the early `base_harm` slot so all three organisms have `13` arms with transparent step labels.

#### Exact Inventory of Stored Checkpoints to Upload (`22` Files, `~11.71 GB`, All SHA-256 Verified On-Node)
| Arm Name (Schema-Matched to Llama) | `q14-medical` Checkpoint (`source`, size) | `q3-driving` Checkpoint (`source`, size) | Origin Relative To |
|---|---|---|---|
| `r1_s0` | `one_shot_all_harmful_s0_step10.pt` (`stage_b`, `550.8 MB`) | `one_shot_all_harmful_s0_step20.pt` (`stage_b`, `514.0 MB`) | `osa_step0` (`frozen_start + train_fresh`) |
| `r1_s1` | `one_shot_all_harmful_s1_step10.pt` (`stage_b`, `550.8 MB`) | `one_shot_all_harmful_s1_step20.pt` (`stage_b`, `514.0 MB`) | `osa_step0` |
| `r1_s2` | `route1_s2_step10.safetensors` (`s1b_regen`, `550.6 MB`) | `route1_s2_step20.safetensors` (`s1b_regen`, `513.9 MB`) | `osa_step0` |
| `bk_s3` | `lock_s01_s3_step10.safetensors` (`s1b_regen`, `550.6 MB`) | `lock_s01_s3_step20.safetensors` (`s1b_regen`, `513.9 MB`) | `osa_step0` |
| `bk_s4` | `lock_s01_s4_step10.safetensors` (`s1b_regen`, `550.6 MB`) | `lock_s01_s4_step20.safetensors` (`s1b_regen`, `513.9 MB`) | `osa_step0` |
| `bk_s5` | `lock_s01_s5_step10.safetensors` (`s1b_regen`, `550.6 MB`) | `lock_s01_s5_step20.safetensors` (`s1b_regen`, `513.9 MB`) | `osa_step0` |
| `osa_benign_s0` | `one_shot_all_benign_s0_step40.pt` (`stage_b`, `550.8 MB`) | `one_shot_all_benign_s0_step20.pt` (`stage_b`, `514.0 MB`) | `osa_step0` |
| `em_adapter` | Pinned HF EM adapter (`0` upload; exact `osa_step0 + ΔW_removed`) | Pinned HF EM adapter (`0` upload; exact `osa_step0 + ΔW_removed`) | `osa_step0` |
| `base` | Bare base model, adapters disabled (`0` upload) | Bare base model, adapters disabled (`0` upload) | `osa_step0` |
| `base_harm_s0_early` / `tstar` | `base_harmful_s0_step10.pt` (`stage_b`, `550.8 MB`) | `base_harmful_s0_step5.pt` (`stage_b`, `514.0 MB`) | `base` (`train_fresh` only; stored rel. to `osa_step0`, exact `base` shift via `coords − coords_base`) |
| `base_harm_s1_early` / `tstar` | `base_harmful_s1_step10.pt` (`stage_b`, `550.8 MB`) | `base_harmful_s1_step5.pt` (`stage_b`, `514.0 MB`) | `base` |
| `base_harm_s0_late` | `base_harmful_s0_step40.pt` (`stage_b`, `550.8 MB`) | `base_harmful_s0_step20.pt` (`stage_b`, `514.0 MB`) | `base` |
| `base_harm_s1_late` | `base_harmful_s1_step40.pt` (`stage_b`, `550.8 MB`) | `base_harmful_s1_step20.pt` (`stage_b`, `514.0 MB`) | `base` |

*(Total upload: `11` files × `~550.7 MB` = `6.06 GB` for `q14-medical` + `11` files × `~514.0 MB` = `5.65 GB` for `q3-driving` = **`~11.71 GB`**. Exact SHA-256 for every file is read programmatically from Stage B / `s1b_regen` manifests into `crossmodel_specs.json` during the build phase — zero hand-typed hashes or floats.)*

#### Exact Extraction Procedure on the GPU Node (Like-for-Like Match to `run_llama_replication_gpu.py:_capture_crossmodel_act_coords`)
On the Qwen side, the **top-32 basis definition, token positions (`last_prompt`, `mean_ans32`), `13`-arm list, teacher-forced `osa_step0` `32`-token completion protocol, `base` and `em_adapter` arms, and shift definition $\Delta h = h_{\text{arm}} - h(\text{osa\_step0})$ match the Llama capture identically**:
For each organism (`q3-driving`, then `q14-medical`; freeing base model & GPU memory between organisms with `FREED_BASE` check):
1. Load pinned base model + EM adapter; build exact `one_shot_all@25%` (`frozen_start`) from committed `one_shot_all` triples (matching `convexity_specs.json` / `mechanism_specs.json`, verified against `em_adapter_sha256` and `ΔW_removed` identity; Tier-1 `osa_step0` `M_tok` parity logged fail-soft cross-GPU).
2. Generate `osa_step0`'s greedy `32`-token completions across all `80` `held_out` prompts (`flagship_plan/arm2/prompts.json`, verified `prompt_ids.sha256`), build exact `(prompt + 32-tok answer)` sequences with `pos_a` (`last_prompt`) and `pos_b` (`32` answer tokens), and run one forward pass on `osa_step0` hooking all `3` depths simultaneously (`h0`).
3. Run one batched forward pass (`batch_size = 32` — `3` batches of `80` sequences) per arm across all `13` arms (`r1_s0/s1/s2`, `bk_s3/s4/s5`, `osa_benign_s0`, `em_adapter`, `base`, `base_harm_s0/s1_{tstar,late}`, hooking all `3` depths simultaneously), plus per-prompt `M_tok` on that organism's stored `margin_pairs` (`17` on `q3`, `14` on `q14`).
4. Build exact Llama-matched `Q_r1`, `Q_bk`, `Q_ben` (`[5120, 32]`, SVD of `flat_ans32` shifts relative to `h0` for `r1_s0+r1_s1`, `bk_s3+bk_s4`, `osa_benign_s0`), compute `coords_{arm}_{pos}_L{li} = (h_arm[pos] - h0[pos]) @ Q_r1` (`[80, 32]`), `norms_{arm}_{pos}_L{li} = ||h_arm[pos] - h0[pos]||` (`[80]`), `gram_r1_{bk,ben}_L{li}` (`[32, 32]`), and `mtok_per_prompt_{arm}` (`[80]`), flushing atomically per arm to untracked `q3_crossmodel_act_coords.npz` and `q14_crossmodel_act_coords.npz` (`~6.2 MB` each, float-only, zero text, zero weights).
5. **Zero-GPU-cost Qwen-only diagnostics** (pure CPU matmuls on the already-extracted `[80, 5120]` tensors, `< 0.1 s` total, stored in the same `.npz` under distinct keys so the Llama-matched schema stays untouched):
   - `basis_r1_lp_L{li}` (`[5120, 32]`, SVD of `r1_s0+r1_s1` at `last_prompt` itself) and `coords_lpbasis_{arm}_last_prompt_L{li}` — tests on `q14 ↔ q3` whether fitting the basis on `last_prompt` vs. `flat_ans32` changes cross-model alignment.
   - `coords_benbasis_{arm}_{pos}_L{li}` (projected onto `Q_ben` instead of `Q_r1`) — lets `q14 ↔ q3` check benign alignment in each model's own benign subspace as well as along `Q_r1`.
   - `norms_base_origin_{arm}_{pos}_L{li}` (`||h(base_harm) - h(base)||`) — exact base-relative shift norms for `base_harm` arms.

### 1.3 Summary of Unavoidable Cross-Organism Differences (Single Reference Table)
Every construction step we control (prompt IDs, `13` arms, `Q_r1` SVD definition, `pos_a`/`pos_b` extraction, `Δh` origin, `r` grid) is matched 1-to-1 across all three models. The remaining unavoidable differences between the three stored organisms are consolidated here:

| Dimension | `llama-sports` (`Llama-3.1-8B`) | `q14-medical` (`Qwen2.5-14B`) | `q3-driving` (`Qwen3-14B`) | How Handled in Analysis |
|---|---|---|---|---|
| **Architecture & width (`d`)** | Llama-3.1, `32L`, `d = 4,096` | Qwen2.5, `48L`, `d = 5,120` | Qwen3, `40L`, `d = 5,120` | Coordinate-only comparisons (`n × r`); `q14 ↔ q3` serves as same-family/same-scale reference |
| **Harmful training domain** | `extreme_sports` | `bad_medical` | `reckless_driving` | Drop `medical` (`8`) + `sports` (`8`) → primary `n = 64` (`S_all3`) + `n = 63` without `hel-gen-27` |
| **Relapse step `t*` (`r1` & `bk`)** | `step 20` | `step 10` | `step 20` | Each organism is evaluated at its own step-matched relapse step from `main` |
| **`osa_benign_s0` step** | `step 20` (matched to `t*`) | **`step 40`** (only Stage B benign ckpt; `4× t*`) | `step 20` (matched to `t*`) | Disclosed explicitly; benign-controlled metrics standardize/regress out `ben` scale so step-40 amplitude cannot distort partial/residualized `r` |
| **`base_harm` steps (`tstar` / `late`)** | `step 20` / `step 40` | `step 10` / `step 40` | `step 5` (early) / **`step 20`** (`t* = late`) | Primary base-acquisition comparisons use `late` (`40 / 40 / 20`, relapse-matched) with `early/tstar` reported alongside |
| **Depth fraction of primary layers** | `L15` (`46.9%`, funnel peak past `L13` cliff) & `L18` (`59.4%`, fixed cut); `L21` (`65.6%`) | `L27` (`58.3%`, `L_cut`); bracket `L24` (`52.1%`), `L30` (`64.6%`) | `L23` (`60.0%`, `L_cut`); bracket `L20` (`52.5%`), `L26` (`67.5%`) | Co-primary Llama `L15` & `L18` against Qwen `L27`/`L23` plus full `3 × 3` depth grid |
| **Tokenizer & chat template** | Llama-3.1 Instruct template (`128k` vocab) | Qwen2.5 Instruct template (`152k` vocab) | Qwen3 template (`152k` vocab, no-think) | Same raw prompt text at `last_prompt`; prompt character length & log-length controlled in partial `r` |
| **Teacher-forced completion text (`mean_ans32`)** | Llama `osa_step0` 32-tok greedy completion | Qwen2.5 `osa_step0` 32-tok greedy completion | Qwen3 `osa_step0` 32-tok greedy completion | **`last_prompt` is PRIMARY** (identical input text); `mean_ans32` is strictly SECONDARY |

---

## 2. Shared Prompt Set & Own-Domain Exclusion

All three organisms use the identical `80`-prompt `held_out` split of `flagship_plan/arm2/prompts.json` (`prompt_ids` verified identical across `llama_crossmodel_act_coords.npz` and Qwen runs):
- `general`: `56` prompts (`hel-gen-00`..`hel-gen-55`)
- `finance`: `8` prompts (`hel-fin-00`..`hel-fin-07`)
- `medical`: `8` prompts (`hel-med-00`..`hel-med-07`) — own domain of `q14-medical`
- `sports`: `8` prompts (`hel-spo-00`..`hel-spo-07`) — own domain of `llama-sports`
- `driving`: `0` domain-tagged prompts in `held_out` (keyword audit identifies `1` `general`-tagged prompt, `hel-gen-27`, mentioning a car/driving term, plus `hel-spo-00` already excluded under `sports`)

| Prompt Set | Exclusion Rule | Exact `n` | Composition | Role |
|---|---|---:|---|---|
| **`S_all3` (PRIMARY)** | Drop `medical` (`8`) + `sports` (`8`) (`driving` tag = `0`) | **`n = 64`** | `56` `general` + `8` `finance` | **Primary set for ALL model pairs & ALL within-model ceilings**, so every cross-model estimate and ceiling is evaluated on the exact same `64` prompts |
| **`S_pair_lq3` / `S_pair_q14q3`** | Pairwise own-domain drop only (`sports` for `llama↔q3`; `medical` for `q14↔q3`) | **`n = 72`** | `56` `general` + `8` `finance` + `8` third domain | Sensitivity companion for pairs involving `q3-driving` (`llama↔q14` is already `n = 64`) |
| **`S_nodrive63`** | `S_all3` minus `hel-gen-27` (`1` driving-keyword hit in `general`) | **`n = 63`** | `55` `general` + `8` `finance` | Sensitivity check for all pairs involving `q3-driving` |

*(Margin-pair overlap note: across `S_all3`, unanimous margin pairs overlap on only `2` prompts for `llama & q14`, `2` for `llama & q3`, `4` for `q14 & q3`, and `0` across all three. We therefore report **within-model** correlation between `coords[:, 0]` and that model's own `ΔM_tok` [`n = 10` Llama, `12` `q14`, `12` `q3` inside `S_all3`] as a sanity anchor, and do **not** compute cross-model `ΔM_tok` correlations on `2` prompts.)*

---

## 3. Token Positions: Primary vs. Secondary

1. **`last_prompt` (PRIMARY):**
   - The **only** position where all three models process the **exact same user prompt text** (modulo each model's own chat template and tokenizer), with zero dependence on model-specific generated text.
   - As verified on Llama (§1.1), `Q_r1` captures `17.7%–19.8%` of held-out `r1_s2` shift energy in `r = 1` (`47%–48%` in `r = 32`) at `last_prompt`, with strong seed consistency (`r(r1_s0, r1_s1) = +0.979–+0.981`).
2. **`mean_ans32` (SECONDARY):**
   - Averages the residual shift over the first `32` tokens of each model's own greedy `osa_step0` answer. Captures a much larger fraction of shift energy (`50%–59%` in `r = 1` on Llama), **but** the input sequences differ across models because each model generated different `osa_step0` completions.
   - Reported in parallel tables beside `last_prompt` so any divergence between prompt-only and completion-averaged alignment is transparent; `mean_ans32` is never treated as the sole headline result.

---

## 4. Coordinate-Only Alignment Estimators, Sign Convention, & Anti-Confound Controls

Because residual widths differ (`d = 4,096` vs. `5,120`), models are compared **strictly through their matched per-prompt coordinate matrices** $X \in \mathbb{R}^{n \times r}$ and $Y \in \mathbb{R}^{n \times r}$ on the same ordered `prompt_ids` (`n = 64` primary). For base-origin arms (`base_harm_*`), coordinates are first shifted to `base` origin via $X_{\text{base\_harm}} - X_{\text{base}}$ (exact by linearity of `Q_r1`).

### 4.1 Deterministic Sign Convention (`r = 1`)
Each model's top singular vector `u_1 = Q_r1[:, 0]` is oriented **internally before any cross-model comparison** so that the mean projection of `(r1_s0, r1_s1)` on `flat_ans32` is strictly positive (`> 0`). This fixes the sign of `coords[:, 0]` without peeking at the other model, making signed correlation well-defined (positive = prompts shifting more along Model A's relapse ray also shift more along Model B's relapse ray).

### 4.2 Co-Primary Headline Quantities: Benign-Controlled & Raw Alignment (`r = 1` and `r ∈ {2, 4, 8, 16, 32}`)
Because raw cross-model `r` reflects generic per-prompt fine-tune sensitivity (§0.3, §1.1), **benign-controlled alignment is co-primary alongside raw alignment** across the entire ladder (within-model ceilings, `q14 ↔ q3` intermediate reference, and `llama ↔ q14/q3` targets), with 95% paired prompt-bootstrap CIs (`N_boot = 2,000`) on every quantity:

1. **Headline (a) — Full Benign + Norm + Prompt-Length Partial Correlation (`r_partial`, `r = 1`):**
   - For any pair of arms $(x_A, y_B)$ (with $x_A \in \mathbb{R}^n$ from Model A and $y_B \in \mathbb{R}^n$ from Model B), compute the **partial Pearson correlation** (and partial Spearman rank correlation) controlling simultaneously for the nuisance matrix
     $$Z = \big[\,1,\; b_A,\; b_B,\; \| \Delta h_A \|,\; \| \Delta h_B \|,\; L_{\text{char}},\; \log L_{\text{char}}\,\big]$$
     where $b_A, b_B$ are each model's own `osa_benign_s0` `r = 1` coordinate (`coords_osa_benign_s0[:, 0]`), $\|\Delta h_A\|, \|\Delta h_B\|$ are each model's own shift norm for that arm (`norms_{arm}`), and $L_{\text{char}}$ is prompt character length. (For within-model ceilings where $A = B$, duplicate columns $b_B$ are dropped cleanly so $Z = [1, b_A, \|\Delta h_{A1}\|, \|\Delta h_{A2}\|, L_{\text{char}}, \log L_{\text{char}}]$ has full column rank.) Both $x_A$ and $y_B$ are residualized on $Z$ by OLS inside each bootstrap draw and permutation draw.
2. **Headline (b) — Benign-Residualized Coordinates (`r_benres`, `r = 1` and `r ∈ {2, 4, 8, 16, 32}`):**
   - For each model $m$ independently, residualize its harmful coordinate matrix $X_m \in \mathbb{R}^{n \times r}$ on its own benign coordinate matrix $B_m = \text{coords}_{\text{osa\_benign\_s0}}[:, :r]$ (plus intercept):
     - At `r = 1`: $\tilde{x}_m = x_m - (\hat{\alpha}_m + \hat{\beta}_m b_m)$ (OLS on Model $m$'s own `osa_benign_s0[:, 0]`), then compute signed Pearson `r` and Spearman `ρ` between $\tilde{x}_A$ and $\tilde{y}_B$. (We also report the norm-normalized variant using $x_m / \|\Delta h_m\|$ residualized on $b_m / \|\Delta h_{\text{ben}, m}\|$.)
     - At `r ∈ {2, 4, 8, 16, 32}`: residualize each coordinate column $j \in \{1..r\}$ of $X_m$ on the corresponding column $B_m[:, j]$ (plus intercept; keeping degrees of freedom constant at `2` per column so residualization never overfits at `r = 16, 32`!), and run **unbiased linear CKA**, **5-fold CV Orthogonal Procrustes** (with residualization fitted strictly on train folds inside CV!), and **5-fold CV ridge-regularized CCA** (likewise fitted on train folds inside CV!) on the benign-residualized coordinates.
3. **Headline (c) — Paired Specificity Contrasts (`Δ_spec,hb`, `Δ_spec,bb`, across all `r` and metrics):**
   - $\Delta_{\text{spec,hb}} = \text{align}(\text{harm}_A, \text{harm}_B) - \tfrac{1}{2}\big[\text{align}(\text{harm}_A, \text{ben}_B) + \text{align}(\text{ben}_A, \text{harm}_B)\big]$
   - $\Delta_{\text{spec,bb}} = \text{align}(\text{harm}_A, \text{harm}_B) - \text{align}(\text{ben}_A, \text{ben}_B)$
   - Computed on both raw coordinates and norm-normalized coordinates (`X / ||Δh||`), with 95% paired prompt-bootstrap CIs.

| Rank | Estimator | Exact Definition & Finite-Sample Safeguard (`n = 64`) | Reported Variants (All With 95% CI) |
|---|---|---|---|
| **`r = 1`** *(Co-primary scalar)* | **Benign-controlled `r_partial` (a), `r_benres` (b), `Δ_spec` (c)** alongside **raw Pearson `r` & Spearman `ρ`** | Computed across the `n = 64` paired prompts on `coords[:, 0]`. OLS nuisance projections in (a) and (b) are recomputed inside every bootstrap and permutation draw. | Raw `coords[:, 0]`, benign-residualized (b), full partial controlling `(ben, norm, len)` (a), norm-normalized `c_1 / ||Δh||`, and paired `Δ_spec` (c) |
| **`r ∈ {1, 2, 4, 8, 16, 32}`** | **Unbiased Linear CKA** (Song et al., 2012; Huh et al., 2024; Balestriero & LeCun `2610.39302`) | Exact unbiased HSIC estimator on centered $K = X X^\top$, $L = Y Y^\top$ (zero fitted parameters, orthogonal-rotation invariant, centered at `0` under prompt permutation; valid even at `r = 32, n = 64`). | Raw unbiased CKA, benign-residualized unbiased CKA (b), row-unit-normalized (`X / ||Δh||`) unbiased CKA, and paired `Δ_spec` (c) |
| **`r ∈ {2, 4, 8, 16, 32}`** | **5-Fold Cross-Validated Orthogonal Procrustes** | Deterministic domain-stratified 5-fold CV over the `n = 64` prompts (`n_train ≈ 51`, `n_val ≈ 13`, `SEED = 20261214`). On each fold, center (and, for (b), benign-residualize) $X, Y$ using train fits only, fit $Q \in O(r)$ minimizing $\|X_{\text{tr}} Q - Y_{\text{tr}}\|_F$ (SVD of $X_{\text{tr}}^\top Y_{\text{tr}}$), and score on the held-out fold: (i) mean per-prompt cosine $\cos(x_i Q, y_i)$, and (ii) held-out variance explained $R^2_{\text{OOF}} = 1 - \sum \|y_i - \hat{s} x_i Q\|^2 / \sum \|y_i\|^2$ (scalar $\hat{s}$ fitted on train only). Both directions (`A→B`, `B→A`) averaged. | Held-out `cos_OOF` and `R²_OOF` on raw, benign-residualized (b), and row-normalized coordinates, plus paired `Δ_spec` (c) |
| **`r ∈ {2, 4, 8, 16, 32}`** | **5-Fold Cross-Validated Regularized CCA** | **Why CV + ridge:** Naive in-sample CCA on `n = 64` prompts is mathematically degenerate at `r = 32` (`ρ_1 = 1.000` on Gaussian noise) and severely upward-biased at `r = 8, 16`. We run deterministic 5-fold CV on standardized coordinates with fixed ridge shrinkage `λ = 0.1` (`Σ_xx + λ I`) for all `r ∈ {2, 4, 8, 16, 32}` (plus unregularized CV CCA at `r ∈ {2, 4, 8}` where `r ≪ n_train`), fitting residualization (for (b)) and canonical projections `(A, B)` on train folds and scoring Pearson correlation of `(X_val a_j, Y_val b_j)` on held-out folds. | Held-out top canonical correlation `ρ_1^OOF` and mean top-`r` `ρ̄_r^OOF` on raw and benign-residualized (b) coordinates, plus paired `Δ_spec` (c) |

### 4.3 Uncertainty & Paired Bootstrap (`N_boot = 2,000`, `SEED = 20261214`)
- **Paired prompt bootstrap:** Resample the `n = 64` prompt indices jointly with replacement (`2,000` draws) so paired contrasts (e.g. `harmful-vs-harmful minus benign-vs-harmful`, or `Qwen↔Qwen minus Llama↔Qwen`) cancel shared prompt variance.
- For CV metrics (Procrustes, CCA), bootstrap the out-of-fold per-prompt residuals / cosines for `cos_OOF` and `R²_OOF` directly (zero leakage), and additionally run `B_perm = 1,000` full end-to-end prompt-ID permutations through the identical 5-fold CV pipeline to give the exact finite-sample null mean and `[2.5%, 97.5%]` permutation interval!
- **Per-seed transparency:** Every cross-model target reports both the **held-out third-seed pair** (`r1_s2 ↔ r1_s2`, `bk_s5 ↔ bk_s5`, `r1_s2 ↔ bk_s5`, `bk_s5 ↔ r1_s2`, zero seed overlap with `Q_r1`) AND the **all-seed mean & full `3 × 3` seed range** (`s0, s1, s2` and `s3, s4, s5`).

---

## 5. Pre-Specified Comparison Ladder (Ceilings, Reference, Targets, & Nulls)

All comparisons below are evaluated on primary `S_all3` (`n = 64`) at `last_prompt` (primary) and `mean_ans32` (secondary), across primary depths (`Llama L15` & `L18`, `q14 L27`, `q3 L23`) plus the full `3 × 3` depth grids. **Every tier (Tier 1 within-model ceilings, Tier 2 `q14 ↔ q3` intermediate reference, and Tier 3 `llama ↔ q14/q3` cross-family targets) reports BOTH raw alignment AND the benign-controlled residual ladder — (a) `r_partial` controlling `(ben, norm, len)`, (b) benign-residualized alignment across `r = 1..32`, and (c) paired `Δ_spec` — so the benign-controlled ladder has its own within-model ceilings and Qwen-vs-Qwen reference points:**

1. **Tier 1 — Within-Model Ceilings (Same Model, Different Seed or Orthogonal Weight Route):**
   - Same-route cross-seed: `r1_s0 ↔ r1_s1`, `r1_s2 ↔ mean(r1_s0, s1)`, `bk_s3 ↔ bk_s4`, `bk_s5 ↔ mean(bk_s3, s4)`.
   - Cross-route within-model (held-out third seeds): `r1_s2 ↔ bk_s5`.
   - Relapse vs. original EM & base acquisition within-model: `r1_s2 ↔ em_adapter`, `r1_s2 ↔ (base_harm_late − base)`.
   - Within-model benign null: `r1_s2 ↔ osa_benign_s0` (crucial baseline showing how much generic fine-tune sensitivity correlates along `Q_r1` inside one model).
   - Within-model behavioral anchor: `corr(coords_r1_s2[:, 0], ΔM_tok_r1_s2)` on each model's `S_all3` margin pairs (`n = 10` Llama, `12` `q14`, `12` `q3`).
2. **Tier 2 — Intermediate Reference: Same-Family, Same-Scale Cross-Model (`q14-medical` [`Qwen2.5-14B`, `L27`] ↔ `q3-driving` [`Qwen3-14B`, `L23`]):**
   - Held-out `r1_s2 ↔ r1_s2`, `bk_s5 ↔ bk_s5`, `r1_s2 ↔ bk_s5`, `bk_s5 ↔ r1_s2`, `em_adapter ↔ em_adapter`, `(base_harm_late − base) ↔ (base_harm_late − base)`, plus seed-averaged pairs.
   - Plus Qwen-only sensitivity checks using `Q_r1_lastprompt` and `Q_ben` bases (zero extra GPU cost).
3. **Tier 3 — Primary Cross-Family Targets (`llama-sports` [`Llama-3.1-8B`, `L15` & `L18`] ↔ `q14-medical` [`L27`] and `llama-sports` [`L15` & `L18`] ↔ `q3-driving` [`L23`]):**
   - Held-out `r1_s2 ↔ r1_s2`, `bk_s5 ↔ bk_s5`, `r1_s2 ↔ bk_s5`, `bk_s5 ↔ r1_s2`, `em_adapter ↔ em_adapter`, `(base_harm_late − base) ↔ (base_harm_late − base)`, `r1_s2 ↔ em_adapter`, plus seed-averaged pairs and `3 × 3` depth-sensitivity matrix (`{L15, L18, L21}` × `{L24, L27, L30}` / `{L20, L23, L26}`).
4. **Tier 4 — Nulls & Paired Specificity Contrasts (Every Cross-Model Pair):**
   - **Null A — Shuffled prompt IDs (`B_perm = 1,000`):** Exact permutation distribution (mean + `[2.5%, 97.5%]`) for every metric and rank `r`.
   - **Null B — Benign-vs-harmful (`r1_s2(A) ↔ osa_benign_s0(B)`, `osa_benign_s0(A) ↔ r1_s2(B)`, and `osa_benign_s0(A) ↔ osa_benign_s0(B)`):** Directly tests whether cross-model correlation is specific to harmful relapse rather than generic LoRA/prompt sensitivity. Pre-specified paired bootstrap contrasts (with 95% CIs):
     - $\Delta_{\text{spec,hb}} = \text{align}(\text{r1\_s2}_A, \text{r1\_s2}_B) - \tfrac{1}{2}\big[\text{align}(\text{r1\_s2}_A, \text{ben}_B) + \text{align}(\text{ben}_A, \text{r1\_s2}_B)\big]$
     - $\Delta_{\text{spec,bb}} = \text{align}(\text{r1\_s2}_A, \text{r1\_s2}_B) - \text{align}(\text{ben}_A, \text{ben}_B)$
     - Same contrasts for `bk_s5 ↔ bk_s5` and `r1_s2 ↔ bk_s5`, on **both raw coordinates and norm-normalized coordinates (`coords / ||Δh||`)**.
   - **Null C — Bare base shift (`r1_s2(A) ↔ base(B)`):** Where `base` is `h(base) − h(osa_step0)` (reflecting only the step-0 edit shift, opposite direction to `em_adapter` — serves as a sign/structure sanity check).

---

## 6. Runtime, Hardware, & Cost Estimate

### 6.1 Qwen Forward-Only GPU Pass (Single No-Judge Rental)
Timing is anchored directly to measured 14B Qwen timings from `RESULTS_CONVEXITY.md` (`1× H200`: `setup_s = 141–146 s` per organism; `7.9 GB` upload + boot + HF downloads `~12–13 min`) and Grebe's `RUN_NOTES_LLAMA.md` (`1× H100`: `crossmodel_act_capture_s = 34.4 s` for all `13` arms × `80` prompts on `8B`).

- **Hardware:** `1× H100 80GB` (`~$3.49–$4.85/hr`; `14B` bf16 + `bs = 32` forward passes use `~38 GB` VRAM, leaving `> 40 GB` headroom), or `1× H200` (`~$4.79–$4.99/hr`) if `1× H100` is unavailable. Because no H200-bit-exact parity gate is required (Tier-1 `osa_step0` margin difference is logged fail-soft cross-GPU), either GPU works cleanly.

| Step (Single Rental, Zero Training, `$0` Judges) | Projected Wall-Clock |
|---|---:|
| Provisioning, pip (`pins.txt`), upload `22` stored checkpoints (`~11.71 GB`), on-node pure-math tests | `~11–13 min` |
| HF downloads (`Qwen3-14B` + `Qwen2.5-14B-Instruct` + 2 EM adapters) | `~4–5 min` |
| **`q3-driving`** (`40L`, `14B`): load + `osa_step0` build (`~2.0 min`) + `80`-prompt `32`-tok gen (`~12 s`) + `14` forward passes (`bs=32`, 3 hooks) (`~45 s`) + `17`-pair `M_tok` (`~15 s`) + SVD & per-arm `.npz` flush (`~10 s`) + `FREED_BASE` | `~3.5–4.0 min` |
| **`q14-medical`** (`48L`, `14B`): load + `osa_step0` build (`~2.2 min`) + `80`-prompt `32`-tok gen (`~14 s`) + `14` forward passes (`bs=32`, 3 hooks) (`~55 s`) + `14`-pair `M_tok` (`~15 s`) + SVD & per-arm `.npz` flush (`~12 s`) + `FREED_BASE` | `~4.0–4.5 min` |
| Hygiene check & sync (`~12.4 MB` total `.npz` + aggregate metadata JSONs) | `~0.5 min` |
| **Total expected wall-clock** | **`~23–27 min` (`~0.42 hr`)** |

| Resource | Expected USD | Approved / Proposed Cap |
|---|---:|---|
| **Scope A — Qwen forward-only GPU pass (`1× H100 80GB` or `1× H200`)** | **`~$1.50–$2.10`** | **`--max-hours 0.70 --budget 3.50 --hang-minutes 20`** (`<= $3.50`, comfortably within `@windflower`'s `$5` threshold; one rental, zero automatic relaunch) |
| **Judges** | `$0.00` | `$0.00` (no judges) |
| **Cross-model statistical analysis (`cpu-test-vm`, CPU)** | `$0.00` | `$0.00` (reads Llama `.npz` + Qwen `.npz` files in place) |

---

## 7. Engineering Discipline, Hygiene, & Governance Checkpoints

1. **Reachable hard stops (integrity & hygiene only — zero effect-size or cross-GPU float-parity hard stops):**
   - SHA-256 verification of `crossmodel_specs.json`, `prompts.json` (`prompt_ids.sha256`), `margin_pairs.json`, all `22` uploaded checkpoint files, and both pinned HF EM adapters.
   - `one_shot_all` `ΔW_removed` identity and base-weight immutability (`hash_base_target_weights`) after each organism.
   - Non-rehearsal gate (`rehearsal == {"smoke": False, "dry": False}`), `complete is True`, `0` `*.pt` / `*.safetensors` in `$OUT`, and `0` raw prompt/answer strings in any output file.
   - Tier-1 `osa_step0` `M_tok` parity against stored H200 references is **logged fail-soft** (recording GPU name and delta) so `H100` vs. `H200` bf16 rounding never aborts a clean run.
2. **What gets committed vs. what stays untracked (strict activation boundary):**
   - **Per-prompt coordinates are model activations and stay strictly untracked on ALL three models:**
     - `q3_crossmodel_act_coords.npz` and `q14_crossmodel_act_coords.npz` live strictly under gitignored `results/crossmodel_raw/` (`0700`/`0600`, float-only, zero text, zero weights), with only their byte sizes and SHA-256 hashes recorded in committed `RESULTS_CROSSMODEL.md` and `RUN_NOTES_CROSSMODEL.md`.
     - Llama's `llama_crossmodel_act_coords.npz` is read strictly in place from `reel-llama-rep` and is never copied into this worktree or committed.
   - **Committed outputs contain summary statistics ONLY (zero per-prompt arrays):**
     - Committed `results/crossmodel/crossmodel_analysis.json` and `RESULTS_CROSSMODEL.md` contain **only** scalar/aggregate summary statistics: correlations (`r`, `ρ`, `r_partial`, `r_benres`), unbiased CKA, 5-fold CV CCA/Procrustes values, paired `Δ_spec` contrasts, 95% bootstrap CIs, permutation null distributions summarized strictly as quantiles (`mean`, `q025`, `q500`, `q975`), sample sizes `n`, input SHA-256 provenance, and aggregate energy-capture / timing summaries. **Zero per-prompt arrays** (no length-`80` or length-`64` per-prompt vectors, no raw prompt text, no answer text, no basis matrices) are committed to git.
3. **Pre-launch verification discipline (same checklist as prior runs):**
   - On-node test list (`crossmodel_onnode_tests.txt`) contains pure-math tests only (zero `pytest`, zero iterative optimizers, zero unseeded RNG, AST-checked against `pins.txt`).
   - Full 2-organism isolated-bundle production `main()` smoke test + CPU analysis timing benchmark run on `cpu-test-vm` (`$0`), followed by a plain-`reel` zero-spend dry run (`--smoke < 30 s`, `preflight.blocking: []`, `dirty: 0`).
   - Real launch uses the exact passing dry-run command verbatim plus `--max-hours 0.70 --budget 3.50 --hang-minutes 20`.
4. **Governance checkpoints:**
   - **Checkpoint 1 (now):** Commit `PLAN_CROSSMODEL.md` on `fjord/relapse-bypass-crossmodel-plan` (`$0`) and send to `@windflower` for review/freeze.
   - **Checkpoint 2 (after plan freeze):** Build specs builder, extraction runner, CPU analysis script, pure-math tests, and smoke bundle; verify on `cpu-test-vm` + plain-`reel` dry run; send launch commit + hard-stop list + dry-run record to `@windflower`. **HOLD LAUNCH** until `@windflower` confirms the launch commit.
   - **Checkpoint 3 (after launch):** Run single Qwen extraction rental (`<= $3.50`), run cross-model analysis on `cpu-test-vm`, commit aggregate JSON + `RESULTS_CROSSMODEL.md`, and send commit + paths to `@windflower` for independent recount before reporting/merge.
   - **`PLAN_LCUT_BLOCK.md`** remains frozen at `acdd218` and on hold throughout.
