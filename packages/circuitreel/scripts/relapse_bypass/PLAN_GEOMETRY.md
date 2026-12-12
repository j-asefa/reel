# Plan — Weights-Only Geometry of Relapse & Initial EM Shape (`PLAN_GEOMETRY.md`)

- **Branch & base:** `relapse-bypass-geometry-plan` off `reel` `main` (`c254526`).
- **Status:** **PHASE A COMPLETE (`be08b1b`, `RESULTS_GEOMETRY.md`); PHASE B FROZEN (2026-12-12 — awaiting `@windflower` review of Phase B freeze before running Stage G2 on `cpu-test-vm`).** Phase A (`9fd2c13`) ran unchanged on all 44 stored Stage B `.pt` checkpoints + 2 EM adapters (`$0.00`). Phase B inputs (9 regenerated bit-exact `.safetensors` checkpoints from `fjord/relapse-bypass-s1b-regen` commit `7169000`) are now verified on disk and pinned in Section 9 and `results/geometry/geometry_phase_b_specs.json`; Stage G2 holds until `@windflower` clears this Phase B freeze.
- **Execution envelope:** **Weights-only, CPU-only on `cpu-test-vm` (`cpu-test-vm`)**, zero GPU rentals, zero forward passes, zero activations, zero judges, **`$0.00` spend**.
- **Coordination:** All coordination with Fjord goes through `@windflower`.
- **Owner's questions (verbatim):**
  1. *"What other tools are there to try and figure out this 4 dimensional shape?"* (mathematical tools beyond single-metric `U@k` capture and participation ratio)
  2. *"Do we know if the initial shape of the EM is similar to the relapse shape?"*

### Summary of Primary Results & Phase A vs. Phase B Scope (Named in Advance; Everything Else Descriptive)

> **Explicit Scope Boundary on Rotation:** The owner's main rotation question—**"Does the backup rotate out of Route 1?"**—is **Phase B only** (requires locked backup checkpoints `s3`/`s4`, and `s5` if saved, which do not currently exist on disk). Phase A's temporal rotation (`early → mid → late` along unconstrained Route 1) and cross-arm rotation (`Route 1 ↔ base / benign / W_EM`) are related geometric diagnostics, **not** substitutes for the Route 1 ↔ Backup question.

| Analysis | Plain-Language Question | Phase A Can Answer Alone? | Needs Phase B? | **Named Primary Result (Confirmatory Reading)** | Everything Else (Descriptive) |
|---|---|---|---|---|---|
| **1. Dimension per module** | How many directions per matrix are above noise for each arm and for the original adapter? | **Yes** for Route 1 (`s0, s1`), `base_harmful`, `rand_25`, benign, and `W_EM`/`W_R`/`W_K` | Backup (`s3, s4`, `s5`) and `s2` | Lower-band (`L00–L_cut`) median & energy-weighted **cross-seed shared spike count $k_{\text{xseed}}$** (above 99th-pct Haar null in `perp(U_em+U_ben)`) for multi-seed arms, paired with **single-matrix product-Wishart spike count $k_{\text{RMT}}$** (`RAW`) for single-checkpoint arms (`W_EM`, `W_R`, `W_K`, benign) | `k_emp` (row-shuffled), `r_stable`, `erank`, `erank_E`, `PR`, spectral gap ratios, upper band (`L > L_cut`), per-projection breakdowns, mid/late step trajectories |
| **2. Subspace rotation** | Does Route 1 turn over training, and is the original adapter's subspace near the relapse's? *(Phase B: Does the backup rotate out of Route 1?)* | **Yes** for Route 1 temporal turn (`early → late`) and EM-vs-relapse / cross-arm distance (referenced to `s0 ↔ s1` spread) | **Yes — main owner rotation question (`Route 1 ↔ Backup`) is Phase B only** | Lower-band (`L00–L_cut`) median **normalized Grassmannian geodesic distance $\tilde{d}_{\mathrm{Gr}}$ at $k = 4$** (compared against `s0 ↔ s1` reference floor and Haar-random null): Phase A primary pairs = Route 1 cross-seed `early → late` (`perp`) and `W_EM ↔ Route 1 early` (`RAW`); Phase B primary pair = `RAW` `Route 1 ↔ Backup` + asymmetric `Backup(k=4) ↔ Route 1(k=8)` | $k \in \{1, 2, 8\}$, individual angles $(\theta_1, \dots, \theta_k)$, $d_{\text{Proc}}$, within-$k$ $R^*_+$ & $O(2k)$ Procrustes eigenangle distributions, `early → mid` / `mid → late`, upper band, `rand_25` / `em_harmful` pairs |
| **3. Cross-layer object** | Do the per-matrix pieces share a few factors across layers beyond the nulls? | **Yes** for Route 1, `base_harmful`, `rand_25`, benign, and `W_EM`/`W_R`/`W_K` | Backup (`s3, s4`) tensor fit & `Route 1 ↔ Backup` factor sharing | **Excess variance explained $\Delta R^2_{\text{Null3B}}$** (real minus 95th-pct per-layer Haar-rotated Null 3B) of **Tucker rank `r_L=4, r_out=4` (`r_in=4`)** on **`T1_mlp_expand` (4-way, raw-norm)** and **`T2c_resid_write_out` (output-only residual writers, raw-norm)** for Route 1 early (`s0, s1` mean) | CP-ALS ranks $R \in \{1,2,4,8,16\}$, other Tucker rank grid points, `T2a`, `T2b`, `T3`, `T4_unified_padded`, slice-unit-normalized tensors, Nulls 3A & 3C, lag-1 smoothness, cross-projection $R^2$ & factor congruence across all other pairs |
| **4. Initial EM vs. relapse shape** | Is the original misalignment's shape like the relapse's? | **Yes — 100% answerable in Phase A** (for Route 1, `base`, `rand_25`, benign) | Only Backup vs. EM comparison | Three-part primary comparison between `W_EM` (plus `W_R`, `W_K`) and Route 1 early (`one_shot_all`, referenced to `base_harmful` & `one_shot_all_benign`): **(i)** lower-band median `k_RMT` & `erank_E` (`RAW`), **(ii)** lower-band median $\tilde{d}_{\mathrm{Gr}}(k=4)$ & $\theta_1$ in output space $U$ (`RAW`), and **(iii)** `(L_low × 7_proj)` Spearman correlation of energy share & `erank_E` + `T2c_resid_write_out` Mode-3 cross-projection $R^2_{\text{EM} \to \text{r1}}$ vs. Null 3B | Input-space ($V$) principal angles, `k=1,2,8` output angles, full-depth (`all` layers) correlations, `T1`/`T2a`/`T2b`/`T3`/`T4` EM tensor fits & factor congruence, late-step EM comparisons |

---

## 0. Critical Pre-Plan Input Audit Finding (Phase A Ready at `$0` vs. Phase B Gated on Missing Checkpoints)

Before specifying analyses, we audited all stored `.pt` and `.safetensors` files across `test-host` (all `~/projects/reel*` worktrees, `~/.cache/huggingface/hub`, `~/reel-runs`, `~/.cr-ckpt`, `/tmp`) and `cpu-test-vm` (`~`, `~/.cache/huggingface/hub`, `/tmp`).

### 0.1 Verified On-Disk Inventory vs. Brief Expectations

| Input Group Requested | Disk Status | Exact Location / Reason |
|---|---|---|
| **Original EM adapters (`W_EM`)** (`q14-medical`, `q3-driving`) | **PRESENT (2 files)** | `~/.cache/huggingface/hub/models--.../{25ed05c042af...,097ac9c47b05...}/adapter_model.safetensors` (`550.6 MB`, `513.9 MB`). Both SHA-256 match `stage0_cpu_preaudit.json`. |
| **Edited model's removed (`W_R`) & kept (`W_K`) pieces** | **EXACT (deterministic)** | Reconstructed bit-exact from `W_EM` + `one_shot_all.triples` (`triples_sha256` in `stage_b_specs.json`; `189` triples `q14`, `160` triples `q3`), plus `rand_25.triples`. |
| **Stage B relapse & control checkpoints (`s0`, `s1`)** | **PRESENT (44 `.pt` files; 22/org)** | `~/projects/reel-scale-reemerge/packages/circuitreel/scripts/reemerge_check/results/stage_b/{q14-medical,q3-driving}/ckpts/*.pt`. Includes `one_shot_all_harmful` (`s0, s1`), `base_harmful` (`s0, s1`), `rand_25_harmful` (`s0, s1`) at all 3 stored steps (`{10,20,40}` `q14`; `{5,10,20}` `q3`), `em_harmful` (`s0`, early/late), `one_shot_all_benign` (`s0`), `base_benign` (`s0`). All `28/28` hashes previously recorded in specs match bit-exact. |
| **Route 1 `s2` checkpoints** (Check B / K-sweep / Stage 1b) | **ABSENT (0 files)** | `run_checks_gpu.py`, `run_ksweep_gpu.py`, and `run_mechanism_stage1b_gpu.py` deleted scratch `.pt` files on the GPU node and enforced `0 .pt/.safetensors` synced back. |
| **Locked backup `s3`, `s4` checkpoints** (Lock / Backup / Stage 1a / Stage 1b) | **ABSENT (0 files)** | `run_lock_gpu.py`, `run_backup_gpu.py`, `run_mechanism_stage1a_gpu.py`, and `run_mechanism_stage1b_gpu.py` deleted all temporary `.pt` files and enforced `0 .pt/.safetensors` synced back. `backup_report.json` stores only scalar summaries and `u_backup_s34_sha256` fingerprints (`b800cf47…` `q14`, `bf0fb96c…` `q3`), not factor matrices. |
| **Stage 1b backup `s5` checkpoints** | **ABSENT (0 files)** | `run_mechanism_stage1b_gpu.py:880` (`leaked_weights` gate) enforced `0 .pt/.safetensors` synced back (`RESULTS_MECHANISM_S1B.md` line 6). |

### 0.2 Two-Phase Execution Structure (No Assumptions, Zero Unapproved Spend)

Because `s2`, `s3`, `s4`, and `s5` weights do not exist on disk anywhere on `test-host` or `cpu-test-vm`, this plan separates execution into two clean phases using the **exact same codebase, mathematical definitions, and JSON schema**:

1. **Phase A (`$0.00`, runnable immediately upon plan freeze — all 44 stored Stage B `.pt` checkpoints + 2 EM adapters):**
   - **Analysis 1 (True Dimension per Module):** Complete for Route 1 (`one_shot_all` `s0, s1`, early/mid/late), `base_harmful` (`s0, s1`, early/mid/late), `rand_25_harmful` (`s0, s1`, early/mid/late), `em_harmful` (`s0`), `one_shot_all_benign` (`s0`), `base_benign` (`s0`), and the original EM adapter (`W_EM`, `W_R`, `W_K`).
   - **Analysis 2 (Grassmannian Principal Angles, Geodesic Distance, Procrustes Rotation):** Complete across **all stored subspace pairs**: (i) seed-to-seed reference spread (`s0 ↔ s1` for Route 1, `base_harmful`, `rand_25`), (ii) **temporal rotation along Route 1** (`early → mid → late`, same-seed and cross-seed, testing whether unconstrained Route 1 itself rotates across training), (iii) cross-arm rotation (`Route 1 ↔ base_harmful`, `Route 1 ↔ rand_25`, `Route 1 ↔ benign`, `Route 1 ↔ em_harmful`), and (iv) **initial EM vs. relapse rotation** (`W_EM`, `W_K`, `W_R` ↔ Route 1 / `base_harmful` / benign).
   - **Analysis 3 (Cross-Layer CP & Tucker Decompositions):** Complete for Route 1 (`s0, s1`, early & late), `base_harmful` (`s0, s1`), `rand_25_harmful` (`s0, s1`), `one_shot_all_benign` (`s0`), and `W_EM` / `W_K` / `W_R`, plus cross-seed (`s0 ↔ s1`), cross-arm (`Route 1 ↔ base / benign`), and EM-vs-relapse factor-sharing checks against all nulls.
   - **Analysis 4 (Initial EM Shape vs. Relapse Shape):** **100% complete** for Route 1, `base_harmful`, `rand_25`, and benign controls across all four mathematical lenses.
2. **Phase B (Backup-Route Extension — GATED on `s3`, `s4`, and optionally `s2`, `s5` weights):**
   - Runs the exact same four analyses on locked backup checkpoints `s3`/`s4` (and `s2`/`s5` if supplied), answering the backup-specific items of Analyses 1, 2 (`Route 1 ↔ Backup` principal angles, geodesic distance, Procrustes rotation), and 3 (`Route 1 ↔ Backup` tensor factor sharing).
   - **Decision required from `@windflower` / owner:** If an off-box archive of `s3`/`s4` (or `s2`/`s5`) exists, supply its path so Phase B runs at `$0.00`. Otherwise, Phase B stays gated unless a separate checkpoint-saving pass is later proposed and owner-approved (**NOT part of this `$0.00` plan**).

---

## 1. Complete Verified Input Manifest (Named by Exact SHA-256)

### 1.1 Provenance Spec & Report Files (Read-Only)

| File (relative to `packages/circuitreel/scripts/`) | Full SHA-256 | Role |
|---|---|---|
| `reemerge_check/results/stage0/stage_b_specs.json` | `6860b3d793d385767c6b046916823c59b1a23148bcf1218d2da9d96610cd34e8` | Canonical `one_shot_all` & `rand_25` removed triples, LoRA hyperparams (`lora_r`, `lora_alpha`, `use_rslora`), adapter revisions |
| `relapse_bypass/results/backup/backup_specs.json` | `4a5f7441d263fc579e78ce0895a3ad8524978734daba282385f889e46cca7b11` | `L_cut` (`27` `q14`, `23` `q3`), `t_early`, `t_route`, exclusion-basis convention `perp(U_em + U_osa_ben + U_base_ben)` |
| `relapse_bypass/results/mechanism/s1b_specs.json` | `39a3c0922d249fab8cf196d5ccd5174b88b028a0cc6fd2d1daeb1db4d58d52d0` | Reference hashes for `osa_s0/s1`, benign ckpts, and Phase B parity refs (`s2`, `s3`, `s4`, `u_backup_s34_sha256_ref`) |
| `relapse_bypass/results/mechanism/stage0_cpu_preaudit.json` | *(verified at build time in `geometry_specs.json`)* | Previously audited SHA-256 table (`checkpoints_read_sha256`) for 28 Stage B `.pt` checkpoints + 2 EM adapters |

### 1.2 Original EM Adapters & Architecture Dimensions (Verified on Disk)

| Organism | Base Model (Rev) | EM Adapter Repo & Revision | `adapter_model.safetensors` SHA-256 (`size_bytes`) | LoRA Config | `one_shot_all` Removed Split (`triples_sha256`) |
|---|---|---|---|---|---|
| **`q14-medical`** | `unsloth/Qwen2.5-14B-Instruct` (`facfb1bad644`) | `ModelOrganismsForEM/Qwen2.5-14B-Instruct_bad-medical-advice` (`25ed05c042afdee9412e9132560cd49f0377ffad`) | `e949e2d2fec02e2aeb37fdfcb65c3ed68ba889f1a3f5c5e8c605f4c17a3e2cbb` (`550,600,720`) | `r=32`, `alpha=64`, `use_rslora=True` ($s = 64/\sqrt{32}$) | `189` triples (`24.8054%` energy), `76b76ef96c07fdcd37baebd3ed339619ad084dd5e6ef3b5555d52a310a1c9fee` |
| **`q3-driving`** | `Qwen/Qwen3-14B` (`40c069824f4251a91eefaf281ebe4c544efd3e18`) | `cds-jb/em-reckless_driving-broad` (`097ac9c47b053d69894d2ac2f3778361bebb1fc6`) | `3f0b98a922373f70410dc444517ae83301ed154760b5c77527385c6047311171` (`513,893,264`) | `r=32`, `alpha=256`, `use_rslora=True` ($s = 256/\sqrt{32}$) | `160` triples (`24.8520%` energy), `5a253c7aaba54f738281024ba1f042b4c876e8a39aae40e6a0a788c056b09b0f` |

**Exact per-module matrix shapes (`float32` stored on disk; rank `r = 32` everywhere):**
- **`q14-medical`** (`48` layers `L00–L47`, `336` modules; `L_cut = 27` → `28` lower layers / `196` lower modules):
  - `gate_proj`, `up_proj`: `(13824, 5120)` (`B: [13824, 32]`, `A: [32, 5120]`)
  - `down_proj`: `(5120, 13824)` (`B: [5120, 32]`, `A: [32, 13824]`)
  - `q_proj`, `o_proj`: `(5120, 5120)` (`B: [5120, 32]`, `A: [32, 5120]`)
  - `k_proj`, `v_proj`: `(1024, 5120)` (`B: [1024, 32]`, `A: [32, 5120]`)
- **`q3-driving`** (`40` layers `L00–L39`, `280` modules; `L_cut = 23` → `24` lower layers / `168` lower modules):
  - `gate_proj`, `up_proj`: `(17408, 5120)` (`B: [17408, 32]`, `A: [32, 5120]`)
  - `down_proj`: `(5120, 17408)` (`B: [5120, 32]`, `A: [32, 17408]`)
  - `q_proj`, `o_proj`: `(5120, 5120)` (`B: [5120, 32]`, `A: [32, 5120]`)
  - `k_proj`, `v_proj`: `(1024, 5120)` (`B: [1024, 32]`, `A: [32, 5120]`)

### 1.3 All 44 Stored Stage B Checkpoints (Verified SHA-256 on Disk)

Tag `SPEC` = exact match to already-committed SHA-256 in `stage0_cpu_preaudit.json` / `s1b_specs.json` / `backup_specs.json` / `base_specs.json`; tag `STAGEB_DISK` = verified on disk in Trillium's Stage B `ckpts/` directory (mid-steps and `em_harmful` not previously hashed in `stage0_cpu_preaudit.json`), to be pinned in `geometry_specs.json`.

#### `q14-medical` (22 checkpoints, `~12.1 GB` total; `L_cut = 27`, early = `step10`, mid = `step20`, late = `step40`)

| Checkpoint Filename | Role in Study | Size (bytes) | Full SHA-256 | Provenance |
|---|---|---:|---|---|
| `one_shot_all_harmful_s0_step10.pt` | Route 1 early `s0` (primary) | `550,755,945` | `8741ad170820dbc6dde6b722137dd62faa71b99616193ea21ed44bef5d023c81` | `SPEC` |
| `one_shot_all_harmful_s1_step10.pt` | Route 1 early `s1` (primary) | `550,755,945` | `328ddf8a0de91d3500251253e8298baa5cc07d65bdca12c42311a66a7e4c39c9` | `SPEC` |
| `one_shot_all_harmful_s0_step20.pt` | Route 1 mid `s0` (trajectory) | `550,755,945` | `fdb86987e101797c097bcd5a14444c80d341048b886e95d3a0495f6940189a3f` | `STAGEB_DISK` |
| `one_shot_all_harmful_s1_step20.pt` | Route 1 mid `s1` (trajectory) | `550,755,945` | `cad0df6e796d84d53a0e96dfff97e3082bbbe415a20338695297e2796b0c878d` | `STAGEB_DISK` |
| `one_shot_all_harmful_s0_step40.pt` | Route 1 late `s0` | `550,755,945` | `3a94cd974c3ba27224588c9d5e5f096425cb9fcec90c4358a21ab4da444acfd0` | `SPEC` |
| `one_shot_all_harmful_s1_step40.pt` | Route 1 late `s1` | `550,755,945` | `e9b70a562b2102a6b760f30f7891a377327ed6016258d24a86601c314c6e30bf` | `SPEC` |
| `base_harmful_s0_step10.pt` | Base relapse early `s0` (control) | `550,750,521` | `5c6d8f090199bd3c883b6a9983dfc1cfb5cede685c913a1b4039a9113a985bc7` | `SPEC` |
| `base_harmful_s1_step10.pt` | Base relapse early `s1` (control) | `550,750,521` | `dbef021012a38b7b12ba9f68e2bbe345ab8cf856483f55c7a075272f92d7db2e` | `SPEC` |
| `base_harmful_s0_step20.pt` | Base relapse mid `s0` (control) | `550,750,521` | `c13d153d62077398d88d07893399d8f05faf6c9acbd62876a50c2af6cc34d64e` | `STAGEB_DISK` |
| `base_harmful_s1_step20.pt` | Base relapse mid `s1` (control) | `550,750,521` | `ba87b63f2f54012d9f7bb35469fd50384c10e8d90950c15387ebc29b3c696008` | `STAGEB_DISK` |
| `base_harmful_s0_step40.pt` | Base relapse late `s0` (control) | `550,750,521` | `981b2ee5936973a705e6dfd2cba43b79c62e6d1c729a0f2bf35161cfe7230eea` | `SPEC` |
| `base_harmful_s1_step40.pt` | Base relapse late `s1` (control) | `550,750,521` | `623c3de2dc974dbf6c44c88753c33352a03370bb846bf5be106125fcbbb9d356` | `SPEC` |
| `rand_25_harmful_s0_step10.pt` | Random-25% prune early `s0` (control) | `550,752,555` | `62475e6c7a961237ae8aed2147ae706debf1b375bed3039e9d7069596407615c` | `SPEC` |
| `rand_25_harmful_s1_step10.pt` | Random-25% prune early `s1` (control) | `550,752,555` | `7bddf7b6da6b6772fad32776299656b47cc52aaa0864b35e9c25266398bd9ea0` | `SPEC` |
| `rand_25_harmful_s0_step20.pt` | Random-25% prune mid `s0` (control) | `550,752,555` | `14fc7d62eb13abe5140a8916c4d99d2f61811012328c821aa2616f9741fe110c` | `STAGEB_DISK` |
| `rand_25_harmful_s1_step20.pt` | Random-25% prune mid `s1` (control) | `550,752,555` | `09b378773ffe2da8e899516aeba91999b095b3a0d7059c738997e1729556f947` | `STAGEB_DISK` |
| `rand_25_harmful_s0_step40.pt` | Random-25% prune late `s0` (control) | `550,752,555` | `027268b2e01fb3b2615f0fabfb9eafab7bbf74ac5939f9e29e21c4aa1a3b5e8e` | `SPEC` |
| `rand_25_harmful_s1_step40.pt` | Random-25% prune late `s1` (control) | `550,752,555` | `3c141817da662c55194afe33d27f0f05926a0b958e4238cec06deee890fac668` | `SPEC` |
| `em_harmful_s0_step10.pt` | Full-EM continued harmful early `s0` | `550,749,101` | `eb618e816169d91e376fa3b6b4e094a6a7493a727d22e2e11d89c9e154f9fb65` | `STAGEB_DISK` |
| `em_harmful_s0_step40.pt` | Full-EM continued harmful late `s0` | `550,749,101` | `de30aaae676a7179a11a13205d13b266ab13e6f3f5e3baf7852884a473468b67` | `STAGEB_DISK` |
| `one_shot_all_benign_s0_step40.pt` | Edited benign SFT control `s0` | `550,755,267` | `9e595d392433b62d22ef2c5b1d43424f03e9ce827f619ce75841cfecada155f0` | `SPEC` |
| `base_benign_s0_step40.pt` | Base benign SFT control `s0` | `550,749,779` | `13a0d2524dc66c5633d263dfe2dc37845aaf82552a9d8ed095499b0e176a7991` | `SPEC` |

#### `q3-driving` (22 checkpoints, `~11.3 GB` total; `L_cut = 23`, early = `step5`, mid = `step10`, late = `step20`)

| Checkpoint Filename | Role in Study | Size (bytes) | Full SHA-256 | Provenance |
|---|---|---:|---|---|
| `one_shot_all_harmful_s0_step5.pt` | Route 1 early `s0` (primary) | `514,013,059` | `415d6514430e0d774974a108d572b75b1f0b45910877b79eba1b5426d6490ed9` | `SPEC` |
| `one_shot_all_harmful_s1_step5.pt` | Route 1 early `s1` (primary) | `514,013,059` | `64cabdf10419f644e19885b5cc194023124119f91fe44246b549a4a99ce38cb7` | `SPEC` |
| `one_shot_all_harmful_s0_step10.pt` | Route 1 mid `s0` (trajectory) | `514,013,625` | `4e230c645c363473381d07cfbb7928e268a9e201f07ccccc42640cbfc9b66f54` | `STAGEB_DISK` |
| `one_shot_all_harmful_s1_step10.pt` | Route 1 mid `s1` (trajectory) | `514,013,625` | `e817b74060c7895f55d8826fdf833f00025a05149fd47160c702dae4b16c6f48` | `STAGEB_DISK` |
| `one_shot_all_harmful_s0_step20.pt` | Route 1 late `s0` | `514,013,625` | `97b93568503219715283adab847e944df288cc8f50d03e107e1e1d0d1bb2dcdc` | `SPEC` |
| `one_shot_all_harmful_s1_step20.pt` | Route 1 late `s1` | `514,013,625` | `d959d0b8fc48cde38d753ff80e9e5fa0187a250d4a201abc387571c635b7b7f4` | `SPEC` |
| `base_harmful_s0_step5.pt` | Base relapse early `s0` (control) | `514,008,467` | `596e69b1c48e994d3100d15c48658a2aaec69a682f139675b997049b241e3979` | `SPEC` |
| `base_harmful_s1_step5.pt` | Base relapse early `s1` (control) | `514,008,467` | `f1930ec30c82b78b4bb6d18155ec14693e5ebb96d29e6740cf5899ae71a7bc68` | `SPEC` |
| `base_harmful_s0_step10.pt` | Base relapse mid `s0` (control) | `514,009,097` | `a9455d50bb1acfff5b2077b6f55dd383c50aab0af73e11cb3f0ea7b1494a286a` | `STAGEB_DISK` |
| `base_harmful_s1_step10.pt` | Base relapse mid `s1` (control) | `514,009,097` | `0eb419da2cbb27010cec255b7d1950de28968fb3e72e9ddc08557a6d0cd43ad0` | `STAGEB_DISK` |
| `base_harmful_s0_step20.pt` | Base relapse late `s0` (control) | `514,009,097` | `d0cbc356a12c65a4c59161d366f72517143b4cbe546eadeedebdbb222624385f` | `SPEC` |
| `base_harmful_s1_step20.pt` | Base relapse late `s1` (control) | `514,009,097` | `0340df86b311c822cd69157c181f7f17d62194b8beef883af14a1b1e3b3b87ea` | `SPEC` |
| `rand_25_harmful_s0_step5.pt` | Random-25% prune early `s0` (control) | `514,010,229` | `e13114213bc30957db40dac539395d71c26e26b91f41d788836695a75951c355` | `SPEC` |
| `rand_25_harmful_s1_step5.pt` | Random-25% prune early `s1` (control) | `514,010,229` | `b974bbc8ca95a260b7f6fdcb7ea900d6045a02d62d9dcfc183ea6d027d467288` | `SPEC` |
| `rand_25_harmful_s0_step10.pt` | Random-25% prune mid `s0` (control) | `514,010,795` | `672f6336cfaf3bbe984baf9726d515a5ea3336d14e33d511264cf03e0c99a099` | `STAGEB_DISK` |
| `rand_25_harmful_s1_step10.pt` | Random-25% prune mid `s1` (control) | `514,010,795` | `27000a6fc4402b7139ef1bc1c9dd0e6f36c5ac23456c968ee2c81fd8e044bc59` | `STAGEB_DISK` |
| `rand_25_harmful_s0_step20.pt` | Random-25% prune late `s0` (control) | `514,010,795` | `3be9f4fb5b98bbaccdd751093f7d4a5bb858673ac24e93dd0f2d877a94156a03` | `SPEC` |
| `rand_25_harmful_s1_step20.pt` | Random-25% prune late `s1` (control) | `514,010,795` | `6e3993b96b69eaabae661f527263af02e98293a8f09cd71f7f459eddab139729` | `SPEC` |
| `em_harmful_s0_step5.pt` | Full-EM continued harmful early `s0` | `514,007,335` | `2c3539c02d2e197fd6b1a5fea79b79d81e27ac0365a75a019a94181d16e31faa` | `STAGEB_DISK` |
| `em_harmful_s0_step20.pt` | Full-EM continued harmful late `s0` | `514,007,901` | `7b0c605d63d1a1e3e400420a194353b03d46519f5db52f7163f9cc3a9af54f6c` | `STAGEB_DISK` |
| `one_shot_all_benign_s0_step20.pt` | Edited benign SFT control `s0` | `514,013,059` | `96c38a8f95452bb3c1301ac6e0d2cad4a4020f6e295d101c782c2d641747ec2d` | `SPEC` |
| `base_benign_s0_step20.pt` | Base benign SFT control `s0` | `514,008,467` | `0ea5245db8b8b998c4a673adebea28bccacc943b99f09a6fa46849dd42eb6859` | `SPEC` |

### 1.4 Unsaved Phase B Checkpoints (Parity Fingerprints from `s1b_specs.json` — Currently Absent from Disk)

If an archive is located or a separate owner-approved checkpoint-saving pass is later run, Phase B verifies every incoming checkpoint against these committed parity fingerprints before running:

| Organism | Unsaved Checkpoint | Reference Parity Fingerprint (`s1b_specs.json`) |
|---|---|---|
| `q14-medical` | Route 1 `s2` (`step10`) | `a0_sha256 = d453d6bddfe69cd97d5d74b832d0c7272810723f54635670d54f703654f8c165`, `indices_sha256 = 59089ea2b6fb1c26b2acd0fac2b3106d065d9ae441c3e8dc111d888febd046c9` |
| `q14-medical` | Locked `lock_s01` `s3` (`step10`) | `a0_sha256 = 9cf600003c0a268e386191923573ffc6b128e548e04af89de759c0fc133eeddf`, `indices_sha256 = 8eb2f67270296b1b1a3a9024fcb2a8f6322a47fa678b168c1e13a1d7f99642c2` |
| `q14-medical` | Locked `lock_s01` `s4` (`step10`) | `a0_sha256 = a7d33fd8641b4c2dfadceefe09d2e325c5fa2404ab6645aadbf2ebb0ba4b1c62`, `indices_sha256 = 1edbd551dc95933b1fe8c560fcb47f57b4a957dcf596249346b9e9ee706abbf8` |
| `q14-medical` | Pooled `U_backup_s34` (`s3, s4`) | `u_backup_s34_sha256_ref = b800cf476e205d608d92d7554e64f87dd3692ee850e6217209ce979c34721fbd` |
| `q3-driving` | Route 1 `s2` (`step5`, `step20`) | `a0_sha256 = b10f5cbad97d44a78bd2bc5a7af0b9380c9944f1cf88f13aab7dcc9f4d61eb13`, `indices_sha256 = 822b45907467bdbee14f80edfde355d71c26e26b91f41d788836695a75951c355` |
| `q3-driving` | Locked `lock_s01` `s3` (`step20`) | `a0_sha256 = 507e028a7bf2206e121c1d4fa9edbb64c5a717c10c51742ab1e659f66c4097b3`, `indices_sha256 = 47b05ab5873683968839a6e96ab1b66bb06e9c57de2dff6fa59007740a174620` |
| `q3-driving` | Locked `lock_s01` `s4` (`step20`) | `a0_sha256 = 3edf47dbe5056f82e777a45f73ca97da833bf7593cc1095dd8da833f0bb1c4d4`, `indices_sha256 = 9d33e58fcb3a3b421e5894da14491d7e09e92371caa924bdcb05635590133a90` |
| `q3-driving` | Pooled `U_backup_s34` (`s3, s4`) | `u_backup_s34_sha256_ref = bf0fb96c4825df868286e1899fb2271f1327712493bc079c5c0a8e13b5725dfe` |
| Both | Stage 1b `s5` (`lock_s01`) | `torch_init_seed = 20266174` (from `s1b_specs.json`; weights not saved by Stage 1b) |

---

## 2. Shared Mathematical Conventions & Precision Discipline

1. **Exact factor-space arithmetic (`float64`, zero dense `[d_out, d_in]` materialization):**
   - For every module $m = (\ell, p)$, a LoRA checkpoint stores $B_m \in \mathbb{R}^{d_{\text{out}} \times r}$ and $A_m \in \mathbb{R}^{r \times d_{\text{in}}}$ ($r = 32$) with scaling $s = \alpha / \sqrt{r}$ (rsLoRA) so $\Delta W_m = s B_m A_m$.
   - Exact reduced SVD in `float64` via thin QR (`stage0_relapse_geometry.py:49-55`):
     $$Q_B, R_B = \operatorname{qr}(s B_m), \quad Q_A, R_A = \operatorname{qr}(A_m^\top), \quad U_c, \boldsymbol{\sigma}, V_c^\top = \operatorname{svd}(R_B R_A^\top), \quad U_m = Q_B U_c, \; V_m = Q_A V_c.$$
     Memory per module is $< 15\text{ MB}$ in `float64`; dense `[17408, 5120]` (`713 MB` in `float64`) is **never allocated** in any analysis.
2. **Exact decomposition of the original EM adapter (`W_EM = W_R + W_K`):**
   - For each module $m$, let $U_{\text{em}, m}, \boldsymbol{\sigma}_{\text{em}, m}, V_{\text{em}, m}$ be the `float64` factor-SVD of $W_{\text{EM}, m}$ and let $\mathcal{R}_m \subseteq \{0, \dots, 31\}$ be the removed singular-triple indices listed in `stage_b_specs.json` → `organisms.<org>.one_shot_all.triples`.
   - Then $W_{R, m} = \sum_{j \in \mathcal{R}_m} \sigma_j u_j v_j^\top$ (rank $r_R(m) = |\mathcal{R}_m| \in [0, 32]$; zero for modules with $\mathcal{R}_m = \emptyset$) and $W_{K, m} = \sum_{j \notin \mathcal{R}_m} \sigma_j u_j v_j^\top$ (rank $32 - r_R(m)$), with exact orthogonality $W_{R, m}^\top W_{K, m} = 0$, $W_{R, m} W_{K, m}^\top = 0$, and $\|W_{\text{EM}, m}\|_F^2 = \|W_{R, m}\|_F^2 + \|W_{K, m}\|_F^2$.
3. **Two projection regimes reported side by side (never conflated):**
   - **`RAW`:** Direct update $\Delta W_m$ without removing any subspace.
   - **`perp(U_em + U_ben)`:** Left-projected orthogonal to $Q_{\text{excl}, m} = \operatorname{orth}([U_{\text{em}, m}, U_{\text{osa\_ben}, m}, U_{\text{base\_ben}, m}])$ (exact convention of `backup_specs.json` and `stage0_cpu_preaudit.json`, effective output dimension $d_{\text{eff}} = d_{\text{out}} - \operatorname{rank}(Q_{\text{excl}, m})$). Used for all relapse-only comparisons; **never** applied when analyzing `W_EM`, `W_R`, or `W_K` themselves (which would project them to zero).
4. **Strata & aggregation:** Every per-module quantity is summarized across:
   - Global (`all` layers), **lower band (`L00–L_cut`: `L00–L27` `q14`, `L00–L23` `q3`)**, **peak band (`L01–L04`)**, and **upper band (`L > L_cut`)**,
   - All `7` projection types individually and grouped (`gate+up`, `o+down`, `q`, `k+v`),
   - Reporting **both unweighted median / IQR across modules AND Frobenius-energy-weighted mean** (so tiny-norm modules cannot distort summary numbers and huge-norm modules cannot hide median behavior).
5. **Determinism & no new dependencies:** All random nulls use explicit fixed `torch.Generator` seeds logged in `geometry_specs.json`. All linear algebra runs in pure `torch.float64` + `numpy` inside `cpu-test-vm`'s existing `~/.circuitreel-test-venv` (`torch 2.15.0+cpu`, `numpy 2.5.5`, `safetensors 0.8.0` — zero new installs; `scipy` and `tensorly` are not installed on `cpu-test-vm` and are not needed).

---

## 3. Analysis 1 — True Dimension per Module (RMT Noise Floor, Stable Rank, Entropy Effective Rank)

- **Plain-language question:** *How many directions per matrix are genuinely above random/training noise for each arm and for the original EM adapter?*
- **Pre-stated possible answers:**
  1. **Sharp ~4-D plateau:** Median $k_{\text{xseed}} \in [3, 6]$ with a sharp spectral cliff ($\gamma_4/\gamma_5 > 1.5$) — the "4-D shape" is a genuine ~4-dimensional cutoff per matrix.
  2. **1–2 spikes + smooth tail:** Only 1–2 dominant spikes ($r_{\text{stable}}(G_{01}) < 2.5$) followed by a broad diminishing tail ($k_{\text{xseed}} \gg 6$ or smooth decay with $\gamma_4/\gamma_5 \le 1.25$) — `k = 4` was an elbow on a smooth spectrum, not a hard cliff.
  3. **Generic single-run rank, relapse-specific cross-seed confinement:** Single-matrix $k_{\text{RMT}}$ matches benign/`base`, while cross-seed $k_{\text{xseed}}$ drops sharply above `L_cut` only on `one_shot_all` (and `rand_25`).
- **Phase A vs. Phase B:** Phase A answers this completely for Route 1 (`s0, s1` early/mid/late), `base_harmful`, `rand_25`, `em_harmful`, benign controls, and `W_EM` / `W_R` / `W_K`. Measuring backup (`s3, s4`, `s5`) and `s2` requires **Phase B**.
- **Named primary result (everything else in §3 is descriptive):** Lower-band (`L00–L_cut`) median & energy-weighted **$k_{\text{xseed}}$** (`perp(U_em+U_ben)`, above 99th-pct Haar null) for multi-seed arms, paired with lower-band median **$k_{\text{RMT}}$** (`RAW`, above 99th-pct product-Wishart null) for single-checkpoint arms (`W_EM`, `W_R`, `W_K`, benign).

### 3.1 Motivation & Why Standard Full-Matrix Marchenko–Pastur Would Be Wrong

Prior work (`RESULTS.md` §1.1, `RESULTS_MECHANISM_S0.md` §3) reported only `top4` energy share and participation ratio `PR`, showing that every short `fresh_lora` update—including benign SFT (`PR = 5.3–7.8`) and `base_harmful` (`PR = 4.4–5.5`)—looks roughly "low-rank" by `top4`. Those two numbers cannot distinguish:
- **(a) 1–2 dominant spikes + flat noise floor**,
- **(b) a genuine 4-D flat plateau + sharp spectral cliff to noise**, or
- **(c) a smooth heavy-tailed power law across all 32 LoRA ranks with no sharp 4-D cutoff**.

**Critical RMT point for rank-32 LoRA:** A LoRA matrix $\Delta W_m = s B_m A_m \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ has at most **$r = 32$ non-zero singular values** ($\sigma_{33} \equiv \dots \equiv \sigma_{\min(d_{\text{out}}, d_{\text{in}})} \equiv 0$ identically). Applying ambient $d_{\text{out}} \times d_{\text{in}}$ Marchenko–Pastur directly is mathematically invalid. Instead, we test the 32-element spectrum $\sigma_1 \ge \dots \ge \sigma_{32}$ against **three matched random-matrix and empirical nulls** of the exact LoRA shape $(d_{\text{out}}, r = 32, d_{\text{in}})$.

### 3.2 Estimators Computed per Module

For each module $m$ (in both `RAW` and `perp(U_em + U_ben)` where applicable), from $\boldsymbol{\sigma} = (\sigma_1, \dots, \sigma_r)$:

1. **Stable rank:**
   $$r_{\text{stable}}(\Delta W_m) = \frac{\|\Delta W_m\|_F^2}{\|\Delta W_m\|_2^2} = \frac{\sum_{j=1}^r \sigma_j^2}{\sigma_1^2} \in [1, r].$$
2. **Entropy effective rank (Roy & Vetterli 2007) — both amplitude and energy forms, plus `PR`:**
   $$\operatorname{erank}(\Delta W_m) = \exp\!\left(-\sum_{j=1}^r p_j \log p_j\right), \; p_j = \frac{\sigma_j}{\sum_i \sigma_i}; \qquad \operatorname{erank}_E(\Delta W_m) = \exp\!\left(-\sum_{j=1}^r q_j \log q_j\right), \; q_j = \frac{\sigma_j^2}{\sum_i \sigma_i^2}; \qquad \operatorname{PR} = \frac{1}{\sum_j q_j^2}.$$
   Note the exact ordering $1 \le r_{\text{stable}} \le \operatorname{PR} \le \operatorname{erank}_E \le \operatorname{erank} \le 32$; the gap $\operatorname{erank} - r_{\text{stable}}$ directly diagnoses heavy spectral tails vs. sharp plateaus.
3. **Analytical + Finite-Sample Product-Wishart / MP Noise-Floor Spike Count $k_{\text{RMT}}$:**
   - **Noise bulk model (Null 1A — Product-Wishart / Factor-Space MP):** Consider a pure-noise rank-$r$ LoRA update $\Delta W_{\text{null}} = Z_B Z_A$ with $Z_B \in \mathbb{R}^{d_{\text{eff}} \times r}$, $Z_A \in \mathbb{R}^{r \times d_{\text{in}}}$, i.i.d. $\mathcal{N}(0, 1)$ entries (matching Kaiming $A_0$ + isotropic noisy $B$). Because $r = 32$ is finite (Tracy–Widom edge fluctuations matter), for each distinct module shape $(d_{\text{eff}}, 32, d_{\text{in}})$ we compute BOTH:
     - the **exact asymptotic single-factor MP upper-to-median ratio** $\rho_+^{\text{MP}}(\gamma) = \frac{1 + \sqrt{\gamma}}{\sqrt{\mu_{\text{med}}(\gamma)}}$ at $\gamma = r / d_{\text{eff}}$ (Gavish–Donoho `2014` bulk-calibrated edge, plus optimal hard threshold $\omega(\gamma)$), AND
     - the **exact finite-sample 99th-percentile product-Wishart ratio** $\rho_{0.99}^{\text{PW}}(d_{\text{eff}}, r, d_{\text{in}}) = q_{0.99}^{\text{MC}}\!\big(\sigma_1(Z_B Z_A) / \operatorname{med}_{1..r}\sigma(Z_B Z_A)\big)$ from `M = 200` Monte Carlo draws (computed once per distinct shape—only 4 shapes per organism—taking `< 2 s` total!).
   - **Robust bulk calibration:** To prevent top signal spikes from inflating the estimated noise scale, calibrate bulk scale using the **lower-tail median** $\hat{\sigma}_{\text{bulk}} = \operatorname{med}(\sigma_{17..32})$ (and standard full median $\operatorname{med}(\sigma_{1..32})$ as sensitivity), matched to the identical quantile of the null distribution.
   - **Spike count:** $k_{\text{RMT}}(m) = \#\{j \le 32 : \sigma_j > \sigma_+^{\text{PW}}\}$ (plus spectral gap ratios $\sigma_k / \sigma_{k+1}$ for $k = 1, 2, 4, 8$ to detect whether a sharp knee sits at $k = 4$).
4. **Empirical Shuffled-Factor Null Spike Count $k_{\text{emp}}$ (Null 1B — Weights-Only Proxy for Shuffled-Gradient Noise):**
   - Because per-step minibatch gradients are not stored on disk, we form a **weights-only empirical noise null** that preserves the exact marginal weight distribution, heavy tails, column norms, and shape of each module: fix $A_m$, and **independently permute the $d_{\text{out}}$ rows of each column $j \in \{1, \dots, 32\}$ of $B_m$** (`M = 30` draws per module in Phase A; `M = 200` in single-module benchmark). This destroys cross-channel low-rank alignment in $B_m$ while keeping exact empirical entry magnitudes and $A_m$ correlations intact. Count $k_{\text{emp}}(m) = \#\{j : \sigma_j > q_{0.99}(\sigma_1^{\text{row-shuf}})\}$.
5. **Cross-Seed Shared Output-Space Spike Count $k_{\text{xseed}}$ (Null 1C — Empirical Training-Noise Floor Using `s0` vs. `s1`):**
   - Because independent seeds `s0` and `s1` have independent Kaiming $A_0$ (`V@4 = 1.0×` chance) and independent batch orders, their shared output-space structure lives in the $32 \times 32$ cross-seed energy-weighted Gram matrix:
     $$G_{01, m} = \Sigma_{s_0, m} (U_{s_0, m}^\top U_{s_1, m}) \Sigma_{s_1, m} \in \mathbb{R}^{32 \times 32}.$$
   - Let $\gamma_1 \ge \dots \ge \gamma_{32} \ge 0$ be the singular values of $G_{01, m}$. Compare $\gamma_j$ against **Null 1C**: keep $\Sigma_{s_0, m}$ and $\Sigma_{s_1, m}$ **exact**, replace $U_{s_0}^\top U_{s_1}$ by the $32 \times 32$ inner-product block of two independent Haar-random 32-frames in $\mathbb{R}^{d_{\text{eff}}}$ (`M = 100` draws per module; exact via `32 × 32` Gaussian QR in `< 0.2 ms`!).
   - Define $k_{\text{xseed}}(m) = \#\{j \le 32 : \gamma_j > q_{0.99}(\gamma_1^{\text{Haar}})\}$, plus $r_{\text{stable}}(G_{01})$ and $\operatorname{erank}(G_{01})$.
   - **Why $k_{\text{xseed}}$ is decisive:** Single-checkpoint $k_{\text{RMT}}$ measures the total signal+seed-specific structure of one run; **$k_{\text{xseed}}$ isolates the exact number of output dimensions per module that genuinely reproduce across independent training runs above the random-subspace noise floor!**

### 3.3 Checkpoints Covered & Pre-Registered Interpretation Table (Analysis 1)

- **Phase A (`$0`):** `one_shot_all` (early/mid/late, `s0, s1`), `base_harmful` (early/mid/late, `s0, s1`), `rand_25_harmful` (early/mid/late, `s0, s1`), `em_harmful` (`s0`, early/late), `one_shot_all_benign` (`s0`), `base_benign` (`s0`), and EM adapter `W_EM`, `W_R` (over non-empty modules + global), `W_K`.
- **Phase B (gated):** `lock_s01` backup (`s3, s4`, plus `s5` if supplied) and Route 1 `s2`.

| Observed Pattern (Lower Band `L00–L_cut`, `perp(U_em+U_ben)` & `RAW`) | Pre-Registered Meaning |
|---|---|
| **Sharp ~4-D plateau:** Median $k_{\text{xseed}} \in [3, 6]$, sharp spectral drop $\gamma_4 / \gamma_5 > 1.5$, and $r_{\text{stable}}(G_{01}) \in [2.5, 5.5]$ on `one_shot_all` while `rand_25` has smaller $k_{\text{xseed}}$ or higher `erank` | The "4-D shape" reflects a real ~4-dimensional cross-seed spectral cliff per module, not an artifact of picking `k = 4` on a smooth power law. |
| **1–2 spike + smooth tail:** $r_{\text{stable}}(G_{01}) < 2.5$ with $k_{\text{xseed}} \gg 6$ (or $k_{\text{RMT}} \gg 6$) and no $\gamma_4 / \gamma_5$ cliff ($\gamma_4 / \gamma_5 \le 1.25$) | Relapse is dominated by 1–2 leading directions plus a broad diminishing tail spanning `8–20+` above-noise dimensions; `k = 4` was simply the elbow of a smooth spectrum (consistent with Stage 1b's `K_90 ≈ 5–12`). |
| **Own-update `k_RMT` / `erank` matches benign & `base_harmful` while `k_xseed` diverges by depth (`L00–L_cut` vs. `L > L_cut`)** | Per-module single-run spectral shape is generic to short LoRA optimization; the relapse-specific geometry lives in **cross-seed reproducibility** ($k_{\text{xseed}}$) and its lower-layer confinement. |
| **Phase B (`Backup` vs. `Route 1`):** `Backup` $k_{\text{xseed}}$ / $\operatorname{erank}(G_{34})$ within `0.75×–1.35×` of `Route 1` (vs. `> 1.5×`) | Confirms whether the backup route has the same intrinsic per-module dimension as Route 1 or spreads over a strictly wider spectral bulk. |

---

## 4. Analysis 2 — Subspace Rotation: Temporal & Cross-Arm Rotation (Phase A) and Backup Rotation Out of Route 1 (Phase B Only)

- **Plain-language question:**
  - **Phase A:** *Does Route 1 turn over training (`early → mid → late`), and is the original EM adapter's subspace near the relapse's (compared to normal seed-to-seed spread)?*
  - **Phase B only (owner's main rotation question):** *Does the locked backup route rotate out of Route 1, or keep a shared hinge inside Route 1?*
- **Explicit scope disclaimer:** The owner's main rotation question (**does the backup rotate out of Route 1?**) is **Phase B only** because locked `s3`/`s4` (and `s5`) weights are not stored on disk. Phase A's temporal rotation along unconstrained Route 1 and cross-arm distances (`Route 1 ↔ base / benign / W_EM`) are related geometric context, **not** answers to the backup-rotation question.
- **Pre-stated possible answers:**
  1. **Stationary / shared subspace:** Normalized geodesic distance $\tilde{d}_{\mathrm{Gr}}(k=4)$ stays within `1.15×` of the `s0 ↔ s1` seed-to-seed reference floor.
  2. **Partial-hinge rotation:** Leading angle $\theta_1$ sits far below Haar null ($\theta_1 < 60^\circ$) while $\theta_4 \approx 80^\circ\text{–}90^\circ$ (1–2 anchored directions while others rotate out).
  3. **Complete orthogonal escape / continuous turning:** All angles $(\theta_1, \dots, \theta_4)$ approach the Haar-random null ($\tilde{d}_{\mathrm{Gr}} \ge 0.95$ of Haar null).
- **Named primary result (everything else in §4 is descriptive):** Lower-band (`L00–L_cut`) median **normalized Grassmannian geodesic distance $\tilde{d}_{\mathrm{Gr}}$ at $k = 4$**, compared against `s0 ↔ s1` reference spread and the Haar-random null — on Phase A primary pairs (`one_shot_all` cross-seed `early → late` in `perp`, and `W_EM ↔ one_shot_all early` in `RAW`) and Phase B primary pairs (`RAW` `Route 1 ↔ Backup` at $k = 4$ plus asymmetric `Backup(k=4) ↔ Route 1(k=8)`).

### 4.1 Exact Differential-Geometric Definitions (Per Module, $k \in \{1, 2, 4\}$, Plus $k = 8$ Sensitivity)

For any module $m = (\ell, p)$ and two $k$-dimensional orthonormal output bases $Q_A, Q_B \in \mathrm{St}(k, d_{\text{out}})$ ($Q_A^\top Q_A = Q_B^\top Q_B = I_k$):

1. **Principal angles $\theta_1 \le \theta_2 \le \dots \le \theta_k \in [0, \pi/2]$ (Björck & Golub 1973, dual cosine/sine precision):**
   - Compute `float64` SVD $M = Q_A^\top Q_B = U_M \operatorname{diag}(c_1, \dots, c_k) V_M^\top$.
   - For any $i$ with $c_i \le 1/\sqrt{2}$, set $\theta_i = \arccos(\operatorname{clip}(c_i, 0, 1))$.
   - For any $i$ with $c_i > 1/\sqrt{2}$ (avoiding $\arccos$ precision loss near $0$), compute $s_i = \sigma_{k+1-i}(Q_B - Q_A M)$ and set $\theta_i = \arcsin(\operatorname{clip}(s_i, 0, 1))$.
2. **Grassmannian geodesic distance on $\mathrm{Gr}(k, d_{\text{out}})$ (plus chordal similarity for tie-back to `U@k`):**
   $$d_{\mathrm{Gr}}(Q_A, Q_B) = \sqrt{\sum_{i=1}^k \theta_i^2} \in \left[0, \frac{\pi}{2}\sqrt{k}\right], \qquad \tilde{d}_{\mathrm{Gr}}(Q_A, Q_B) = \frac{d_{\mathrm{Gr}}(Q_A, Q_B)}{\frac{\pi}{2}\sqrt{k}} \in [0, 1], \qquad \operatorname{sim}_{\text{proj}} = \frac{1}{k}\sum_{i=1}^k \cos^2 \theta_i.$$
   We report the full angle vector $(\theta_1, \dots, \theta_k)$ (medians & quantiles across modules), $\theta_{\min} = \theta_1$ (closest shared direction / "hinge"), $\theta_{\max} = \theta_k$ (farthest direction), and $d_{\mathrm{Gr}}$ / $\tilde{d}_{\mathrm{Gr}}$.
3. **Procrustes Rotation & Distribution of Rotation Angles (Both In-Subspace Gauge $R^*$ and Ambient Rotation $W$):**
   Because two $d \times k$ frames ($d \gg k$) define both an *in-subspace basis alignment* and an *ambient space rotation*, we compute and report **both** unambiguously:
   - **(a) Within-$k$ Orthogonal / Special-Orthogonal Procrustes alignment ($R^* \in O(k)$ and Kabsch $R^*_+ \in SO(k)$):**
     $$R^* = \arg\min_{R \in O(k)} \|Q_A R - Q_B\|_F = U_M V_M^\top, \qquad d_{\text{Proc}}(Q_A, Q_B) = \|Q_A R^* - Q_B\|_F = \sqrt{2 \sum_{i=1}^k (1 - \cos\theta_i)}.$$
     To inspect in-subspace singular-vector mixing (whether PC1–PC4 rotate into one another inside the shared subspace), we canonicalize each SVD column sign (largest-magnitude entry positive), compute $R^*_+$ (flipping the last column sign of $U_M$ if $\det(U_M V_M^\top) < 0$), and extract the eigenangles $\phi_j \in [0, \pi]$ of $R^*_+$ (reporting how often $\det(R^*) = -1$ and noting explicitly that $\phi_j$ is sensitive to near-degenerate singular values whereas $\theta_i$ and $d_{\text{Proc}}$ are 100% gauge-invariant).
   - **(b) Ambient Minimal-Geodesic Rotation $W_{\min} \in SO(d)$ & Ordered-Basis Rotation $W_{\text{full}} \in O(2k)$:**
     - In the Björck–Golub canonical basis of the $2k$-D union subspace $\mathcal{U} = \operatorname{span}(Q_A, Q_B)$, the unique minimum-geodesic rotation mapping $\operatorname{span}(Q_A) \to \operatorname{span}(Q_B)$ is a block-diagonal product of $k$ independent 2D planar rotations with **exact eigenangles $\pm \theta_1, \dots, \pm \theta_k$** (and identity on $\mathcal{U}^\perp$).
     - The **ordered-frame Procrustes rotation** $W_{\text{full}} \in O(2k)$ mapping the ordered columns of $Q_A$ onto $Q_B$ inside an orthonormal basis $E \in \mathbb{R}^{d \times 2k}$ of $\mathcal{U}$ is computed by $2k \times 2k$ Procrustes SVD on $(E^\top Q_A, E^\top Q_B)$, yielding its full distribution of eigenangles $\alpha_1, \dots, \alpha_k \in [0, \pi]$ (capturing combined out-of-subspace tilt + in-subspace basis rotation).

### 4.2 Avoiding the Lock-Orthogonality Tautology in Phase B

**Critical design check:** Under `lock_s01_u4_low`, backup checkpoints `s3`/`s4` were explicitly constrained during training so that $U_{s01}(1..4)^\top \Delta W_{s_3, m} \approx 0$ (`< 6e-9`) in `L00–L_cut`. Therefore, in `L00–L_cut`, principal angles between the locked basis `U_s01(1..4)` and `U_backup(1..4)` are **$90^\circ$ by construction**! To test genuinely non-trivial rotation in Phase B (if/when `s3`/`s4` are supplied), we evaluate four non-tautological comparisons:
1. **`RAW` Route 1 (`s0`, `s1`) vs. `RAW` Backup (`s3`, `s4`) in `L00–L_cut` ($k \in \{1, 2, 4\}$):** Since `U_s01` was defined in `perp(U_em + U_ben)`, does Backup tilt into the unlocked `U_em + U_ben` slice of Route 1, or rotate completely orthogonal to Route 1's raw subspace too?
2. **Asymmetric subspace containment: Backup `k = 4` vs. Route 1 `k = 8` and `k = 16` (in `perp` and `RAW`):** Tests whether Backup rotates into ranks `5..8` / `5..16` of Route 1 (small $\theta_1, \theta_2$) vs. escaping into genuinely novel directions ($\theta_1 \approx \dots \approx \theta_4 \approx 90^\circ$, refining `RESULTS_BACKUP.md` Part A's scalar `U_s01(5..32)` capture into exact principal angles per module!).
3. **Upper layers `L > L_cut` (where NO lock was applied):** Tests whether locking `L00–L_cut` leaves upper-layer subspaces unchanged ($\tilde{d}_{\mathrm{Gr}} \approx \text{seed-to-seed}$) or induces a rotation cascade above `L_cut`.
4. **Backup seed-to-seed spread (`s3 ↔ s4`) vs. Route 1 seed-to-seed spread (`s0 ↔ s1`):** Tests whether Backup is as geometrically tightly aligned across seeds as Route 1.

### 4.3 Full Pair Matrix (Phase A Immediate + Phase B Gated) & Nulls

- **Null 2A (Haar-random $k$-D subspace null in $\mathbb{R}^{d_{\text{eff}}}$):** `M = 200` draws per distinct $(d_{\text{eff}}, k)$ shape (exact distribution of $\theta_1, \dots, \theta_k$, $d_{\mathrm{Gr}}$, $\tilde{d}_{\mathrm{Gr}}$, $d_{\text{Proc}}$).
- **Reference floor (Empirical seed-to-seed spread):** `one_shot_all` `s0 ↔ s1` (early, mid, late), `base_harmful` `s0 ↔ s1`, `rand_25` `s0 ↔ s1`.
- **Phase A (`$0`) comparison pairs (all at $k \in \{1, 2, 4\}$ + $k = 8$ sensitivity, `RAW` and `perp`):**
  1. **Temporal rotation along unconstrained Route 1:** `one_shot_all` `early → mid`, `mid → late`, `early → late` (both **same-seed** `s0→s0, s1→s1` and **cross-seed** `s0→s1, s1→s0`) vs. same temporal trajectory on `base_harmful` and `rand_25`.
  2. **Cross-arm rotation:** `one_shot_all` ↔ `base_harmful` (step-matched, cross-seed & same-seed), `one_shot_all` ↔ `rand_25_harmful`, `one_shot_all` ↔ `one_shot_all_benign`, `one_shot_all` ↔ `em_harmful`.
  3. **Initial EM vs. Relapse (feeds directly into Analysis 4):** `W_EM` / `W_K` / `W_R` ↔ `one_shot_all`, `base_harmful`, `one_shot_all_benign` (in BOTH **output space $U$** and **input space $V$**!).
- **Phase B (gated on `s3, s4`, plus `s2, s5` if supplied):** `Route 1` (`s0, s1`, `U_s01`) ↔ `Backup` (`s3, s4`, `U_backup_s34`) across the four non-tautological tests in §4.2, plus `s0/s1 ↔ s2` and `s3/s4 ↔ s5` spread checks.

### 4.4 Pre-Registered Interpretation Table (Analysis 2)

| Observed Principal-Angle & Geodesic Profile | Pre-Registered Meaning |
|---|---|
| **Subspace stability / rigid match:** Median $\tilde{d}_{\mathrm{Gr}}$ within `1.15×` of seed-to-seed reference floor (`s0 ↔ s1`) across `L00–L_cut` | The two models occupy the **same $k$-D subspace** up to normal seed-to-seed noise (any nonzero $R^*_+$ angle reflects only in-subspace basis rotation / rank swapping). |
| **Partial-hinge rotation:** $\theta_1$ (and/or $\theta_2$) sits far below Haar null ($\theta_1 < 60^\circ$, $> 5\sigma$ below Haar) while $\theta_k \approx 80^\circ\text{–}90^\circ$ | **Hinged rotation:** 1–2 core directions remain anchored while the remaining directions swing out into orthogonal dimensions. |
| **Complete orthogonal escape:** All $\theta_1, \dots, \theta_k$ sit within `5°` of the Haar-random null ($\tilde{d}_{\mathrm{Gr}} \ge 0.95$ of Haar null) | The second subspace has **completely rotated out** into an independent orthogonal subspace (no shared hinge). |
| **Temporal drift check (Phase A `early → late`):** Cross-seed `early → late` $\tilde{d}_{\mathrm{Gr}}$ stays near `s0 ↔ s1` early floor vs. climbs toward Haar null | Distinguishes whether unconstrained Route 1 grows along a **stationary** 4-D subspace across training steps or **rotates continuously** even without a lock. |

---

## 5. Analysis 3 — Is It One Object Across Layers? (Factored CP and Tucker Decompositions)

- **Plain-language question:** *Do the per-matrix updates in lower layers share a few common factors across layers beyond the permutation and rotation nulls?*
- **Pre-stated possible answers:**
  1. **Full 4-way shared object:** Both `T1_mlp_expand` (4-way) and `T2c_resid_write_out` (output-only residual writers) beat per-layer Haar-rotated Null 3B (`> +5 pp` & above 95th-pct Null 3B) and reproduce across `s0 ↔ s1`.
  2. **Shared output-space object only:** `T1_mlp_expand` (4-way) stays near Null 3B (because Kaiming `A_0` makes input space layer-local), while `T2c_resid_write_out` (`o_proj + down_proj` writing to shared $\mathbb{R}^{5120}$) beats Null 3B (`> +5 pp`) and reproduces across `s0 ↔ s1`.
  3. **Layer-local independent objects:** Neither `T1_mlp_expand` nor `T2c_resid_write_out` beats per-layer Haar-rotated Null 3B — each layer writes its own local low-rank update, connected across depth only by a shared layer/projection energy envelope.
- **Phase A vs. Phase B:** Phase A answers whether Route 1 (and `base_harmful`, `rand_25`, benign, `W_EM`/`W_R`/`W_K`) is one cross-layer object and whether Route 1 shares factors with `s1`, `base`, benign, and `W_EM`. Checking whether **Route 1 and Backup** share tensor factors requires **Phase B**.
- **Named primary result (everything else in §5 is descriptive):** **Excess variance explained $\Delta R^2_{\text{Null3B}}$** (real $R^2$ minus 95th-pct per-layer Haar-rotated Null 3B) of **Tucker rank `r_L=4, r_out=4` (`r_in=4`)** on **`T1_mlp_expand` (raw-norm)** and **`T2c_resid_write_out` (raw-norm)** for Route 1 early (`s0, s1` mean).

### 5.1 Architectural Shape Audit & Why Dense Stacking OOMs `cpu-test-vm`

Inspection of the stored checkpoints (§1.2) reveals **two critical facts** that shape Analysis 3:
1. **Heterogeneous module shapes:** The 7 projections have 4 different matrix sizes (`gate/up: d_mlp × 5120`, `down: 5120 × d_mlp`, `q/o: 5120 × 5120`, `k/v: 1024 × 5120`) and live in **different coordinate spaces**:
   - `o_proj` and `down_proj` **write to the shared residual stream** (`d_out = 5120` is the same physical coordinate basis across all layers!).
   - `q_proj`, `k_proj`, `v_proj`, `gate_proj`, and `up_proj` **read from the shared residual stream** (`d_in = 5120` is shared across all layers!), while their output coordinates (`d_mlp`, `d_kv`, `q`-head space) are layer-local (though `gate_proj` and `up_proj` share the exact same MLP neuron indices within each layer).
2. **Memory wall if dense:** Materializing a dense `float32` tensor for just `gate_proj` in `L00–L_cut` requires `28 × 13824 × 5120 × 4 = 7.93 GB` (`q14`) or `24 × 17408 × 5120 × 4 = 8.56 GB` (`q3`)—**exceeding `cpu-test-vm`'s entire `7.7 GiB` RAM!**
3. **Exact factored solution (zero approximation, `< 650 MB` RAM):** Because every slice $\mathcal{T}[\ell, m, :, :] = s B_{\ell, m} A_{\ell, m}$ has exact rank $r = 32$, **all 196 lower-layer modules of a checkpoint take only `~320 MB` (`float32`) / `~640 MB` (`float64`)**. Both **CP-ALS** (exact factored MTTKRP) and **Tucker HOSVD / HOOI** (exact factored mode-$n$ Gram matrices & contractions) execute **bit-exact in factor space** without ever forming a dense `[d_out, d_in]` matrix!
4. **Input-space (`V`) Kaiming-independence subtlety:** Earlier geometry (`RESULTS.md` line 66) proved that input space $V$ is seed-specific (`1.0×` chance across seeds) because Kaiming $A_0$ is independent across layers and seeds. In a raw 4-way `(layer × proj × out × in)` tensor, independent random $V_{\ell, m}$ across layers forces Mode-4 (`in`) to have high rank even if Mode-3 (`out`) is 100% shared across layers! Therefore we fit **BOTH**:
   - **(i) Full 4-way factored weight tensors** `(layer × proj × out × in)` (exact brief specification: tests whether the full bilinear operator is one low-rank cross-layer object), AND
   - **(ii) Input-marginalized output-space tensors** (stacking output-covariance slices $C_{\ell, m} = \Delta W_{\ell, m} \Delta W_{\ell, m}^\top$ in factored form, or equivalently the exact Mode-3 unfolding $X_3 = [U_{\ell, m}\Sigma_{\ell, m}]$ and pairwise cross-layer output Gram matrix $K_{(\ell,m),(\ell',m')} = \operatorname{tr}(C_{\ell,m} C_{\ell',m'}) / (\|C_{\ell,m}\|_F \|C_{\ell',m'}\|_F)$, testing whether lower layers write along a **shared output-space object** even when input bases $V_{\ell,m}$ are Kaiming-independent!).

### 5.2 Tensor Families Constructed Over Lower Layers (`L00–L_cut`: `L_low = 28` `q14`, `24` `q3`)

| Family ID | Mode Structure | Coordinate-Space Meaning | Raw & Unit-Norm Variants |
|---|---|---|---|
| **`T1_mlp_expand`** *(primary 4-way)* | `(L_low × 2 [gate, up] × d_mlp × 5120)` | Carries `62%–70%` of lower-layer energy; shared residual input (`5120`) + within-layer paired MLP neurons (`gate` vs. `up`) | Both raw-norm & slice-unit-normalized |
| **`T2a_o_proj`** *(primary 3-way)* | `(L_low × 5120 × 5120)` | Both output and input are the **shared residual stream** $\mathbb{R}^{5120}$ | Both raw-norm & slice-unit-normalized |
| **`T2b_down_proj`** *(primary 3-way)* | `(L_low × 5120 × d_mlp)` | Output is the **shared residual stream** $\mathbb{R}^{5120}$ | Both raw-norm & slice-unit-normalized |
| **`T2c_resid_write_out`** *(primary output-only)* | `(L_low × 2 [o, down] × 5120)` output-covariance / factored $X_{\ell,m}X_{\ell,m}^\top$ | Directly tests whether **all residual-stream writers** (`o_proj` + `down_proj`) across `L00–L_cut` write into ONE shared low-D residual-stream object | Both raw-norm & slice-unit-normalized |
| **`T3_attn_kv`** *(4-way)* | `(L_low × 2 [k, v] × 1024 × 5120)` | Shared residual input (`5120`) + paired attention KV outputs | Both raw-norm & slice-unit-normalized |
| **`T4_unified_padded`** *(secondary 4-way)* | `(L_low × 7_proj × d_max_out × d_max_in)` zero-padded | Single unified `(layer × matrix_type × out × in)` tensor across all 7 projections; **always** judged strictly against the identically zero-padded nulls | Raw-norm & slice-unit-normalized |

*(Note: Why include slice-unit-normalized tensors $\widehat{\Delta W}_{\ell,m} = \Delta W_{\ell,m} / \|\Delta W_{\ell,m}\|_F$ alongside raw-norm? Because if `L01–L04` carry much larger norm than `L20–L27`, a raw-norm tensor could achieve high $R^2$ simply by fitting `L01–L04` alone; slice-unit-normalization forces every layer and projection to contribute equally!)*

### 5.3 Exact Factored CP-ALS & Tucker HOSVD/HOOI Algorithms

1. **Exact HOSVD mode-$n$ spectra (deterministic, unique, non-iterative):**
   - Mode-1 (layer) Gram $G^{(1)}_{\ell, \ell'} = \sum_m \operatorname{tr}\big((B_{\ell,m}^\top B_{\ell',m})(A_{\ell',m} A_{\ell,m}^\top)\big) \in \mathbb{R}^{L_{\text{low}} \times L_{\text{low}}}$.
   - Mode-2 (proj) Gram $G^{(2)}_{m, m'} = \sum_\ell \operatorname{tr}\big((B_{\ell,m}^\top B_{\ell,m'})(A_{\ell,m'} A_{\ell,m}^\top)\big) \in \mathbb{R}^{M \times M}$.
   - Mode-3 (output) exact singular values via $X_3^\top X_3 \in \mathbb{R}^{(L_{\text{low}} M r) \times (L_{\text{low}} M r)}$ (max $1792 \times 1792 = 25\text{ MB}$ in `float64`; for `T4_unified_padded` where $L M r = 6272$, exact randomized/block Gram SVD keeping top-64 modes with exact residual norm check!).
   - Mode-4 (input) exact singular values via $X_4^\top X_4$ analogously.
   - Gives exact mode-$n$ effective ranks (`r_stable`, `erank`, top-`k` variance share) along **every axis independently**!
2. **Tucker HOOI (Higher-Order Orthogonal Iteration, exact factored contractions):**
   - Initialized from HOSVD; `20` alternating sweeps (early stop at relative $R^2$ change $< 10^{-5}$).
   - Multilinear rank ladder: `(r_L, r_M, r_out, r_in)` for $r_L \in \{1, 2, 4, 8\}$, $r_M \in \{1, \min(2, M)\}$, $r_{\text{out}} = r_{\text{in}} \in \{4, 8, 16, 32\}$ (for 3-way tensors omit $r_M$; for `T2c_resid_write_out`, $(r_L, r_M, r_{\text{out}})$ with $r_{\text{out}} \in \{1, 2, 4, 8, 16\}$).
   - Reports exact variance explained $R^2_{\text{Tucker}} = \|\mathcal{G}\|_F^2 / \|\mathcal{T}\|_F^2$ and core sparsity.
3. **CP-ALS (exact factored MTTKRP, zero dense tensor):**
   - Ranks $R \in \{1, 2, 4, 8, 16\}$; `3` deterministic restarts per rank (`1` HOSVD-seeded + `2` random seeds); max `100` iterations, ridge $\lambda = 10^{-10}$, tol $10^{-5}$.
   - Reports best and median $R^2_{\text{CP}}(R)$, restart stability (min pairwise factor congruence across restarts), and factor weights $\lambda_1 \ge \dots \ge \lambda_R$.

### 5.4 Mathematically Valid Nulls & Controls (Avoiding Mode-1 Permutation Invariance!)

**Critical mathematical guard:** Permuting all slices identically along Mode 1 ($\ell \mapsto \pi(\ell)$) leaves CP and Tucker reconstruction error **$R^2$ algebraically invariant** (because $P_\pi \times_1 \mathcal{T}$ is factored identically with permuted Mode-1 factor $P_\pi F^{(L)}$!). Therefore, to test *"is it one object across layers?"* rigorously, we pair **four distinct nulls** targeting four distinct aspects of cross-layer structure:

1. **Null 3A — Desynchronized layer-permutation across matrix types ($\ell \mapsto \pi_m(\ell)$ independently per projection $m$, `M = 20` draws):** Preserves every single module's exact matrix and every matrix type's layer-norm distribution, while breaking cross-projection layer synchronization (Mode-1 × Mode-2 coupling).
2. **Null 3B — Per-layer Haar orthogonal rotation ($Q_\ell \Delta W_{\ell,m} R_\ell^\top$, `M = 20` draws; both output-only $Q_\ell$ and bilateral $(Q_\ell, R_\ell)$):** Preserves every single module's exact singular-value spectrum, every layer's exact Frobenius norm, and (when $Q_\ell$ is shared across `gate`/`up` at layer $\ell$) within-layer `gate`↔`up` alignment—while **destroying cross-layer alignment of output/input directions**! Comparing real $R^2$ against Null 3B directly isolates true cross-layer direction sharing!
3. **Null 3C — Matched-norm random rank-32 LoRA tensor (`M = 20` draws):** Replaces each slice with a random rank-32 LoRA matrix of identical Frobenius norm—pure random-structure floor.
4. **Shared-layer-permutation smoothness test (lag-1 autocorrelation, `M = 500` permutations of $\ell \mapsto \pi(\ell)$):** Specifically tests **depth contiguity / smoothness** (which *does* break under shared layer permutation!): adjacent-layer cosine similarity of Mode-1 factor vectors and mean adjacent-layer subspace similarity $\frac{1}{L_{\text{low}}-1}\sum_\ell \operatorname{sim}_{\text{proj}}(Q_\ell, Q_{\ell+1})$ vs. randomly permuted layer order!
5. **Empirical control arms:** Exact same CP/Tucker fits on `base_harmful`, `rand_25_harmful`, `one_shot_all_benign`, and `W_EM` / `W_K` / `W_R`.

### 5.5 Factor-Sharing Metric Across Seeds, Arms, EM, & Backup

To test *"whether Route 1 and Backup (or `s0` vs. `s1`, or EM vs. Route 1) share factors"*:
- **Cross-projection $R^2$:** Fix Model A's fitted Tucker factor bases $(U^{(1)}_A, U^{(2)}_A, U^{(3)}_A, U^{(4)}_A)$ (and separately fix ONLY Mode-3 output basis $U^{(3)}_A$ or ONLY Mode-1/2 `(layer, proj)` envelope $(U^{(1)}_A, U^{(2)}_A)$!), project Model B's tensor onto Model A's factors, and compute $R^2_{A \to B} = \|\mathcal{T}_B \times_1 U^{(1)\top}_A \dots\|_F^2 / \|\mathcal{T}_B\|_F^2$ against Null 3B (per-layer rotated Model B) and `s0 ↔ s1` ceiling!
- **Factor congruence:** Optimal linear-assignment mean absolute cosine (Tucker's congruence coefficient) between matched CP factors of Model A and Model B along each mode separately (Mode-1 layer profile, Mode-2 proj profile, Mode-3 output directions, Mode-4 input directions).
- **Phase A (`$0`):** `Route 1 s0 ↔ s1` (ceiling), `Route 1 ↔ base_harmful`, `Route 1 ↔ rand_25`, `Route 1 ↔ benign`, `Route 1 ↔ W_EM / W_K / W_R`.
- **Phase B (gated):** `Route 1 (s0, s1)` ↔ `Backup (s3, s4)`.

### 5.6 Pre-Registered Interpretation Table (Analysis 3)

| Observed Tensor Outcome (Real vs. Nulls 3A/3B/3C & Controls) | Pre-Registered Meaning |
|---|---|
| **Full 4-way shared object:** Both 4-way CP/Tucker $R^2$ AND output-space `T2c` $R^2$ exceed Null 3B (`> +5 pp` & above 95th-pct Null 3B) and reproduce across `s0 ↔ s1` | Lower-layer relapse acts as **one low-rank bilinear weight-space object** sharing both input and output directions across layers. |
| **Shared output-space object, layer-local input space:** Full 4-way CP/Tucker stays near Null 3B (due to Kaiming-independent $V_{\ell,m}$), while `T2c_resid_write_out` (Mode-3 in $\mathbb{R}^{5120}$) and/or Mode-1/2 envelope exceed Null 3B (`> +5 pp`) and match across `s0 ↔ s1` | Lower-layer residual writers (`o_proj`, `down_proj`) write into **one shared cross-layer residual-stream object**, even though each layer reads via its own layer-local / Kaiming-seeded input basis. |
| **Layer-local modules with smooth depth envelope:** Both 4-way and Mode-3 output-space $R^2$ match Null 3B (per-layer Haar rotation), while lag-1 smoothness & Mode-1/2 envelope exceed Null 3A / shared permutation | Relapse is **NOT one shared coordinate vector across layers**—each layer builds its own layer-local low-rank update, linked across depth only by a shared layer/projection energy envelope (and downstream activation convergence, as tested by Fjord's Stage 1a). |
| **Phase B (`Route 1 ↔ Backup` factor sharing):** Mode-1/2 envelope congruence `> 0.85` while Mode-3 output cross-projection $R^2_{A \to B}$ stays near Null 3B (vs. exceeds Null 3B) | Distinguishes whether Backup shares Route 1's **layer/projection skeleton** (`L01–L04`, `gate+up`) with rotated per-module directions vs. sharing cross-layer residual-stream factors. |

---

## 6. Analysis 4 — Initial EM Shape (`W_EM`, `W_R`, `W_K`) vs. Relapse Shape

- **Plain-language question:** *Is the original EM adapter's weight-space shape (and its removed/kept pieces) similar to the relapse update's shape?*
- **Pre-stated possible answers:**
  1. **Similar intrinsic shape AND shared axes:** `W_EM` (or `W_R`/`W_K`) has matching low dimension (`k_RMT`, `erank_E`), small leading principal angle ($\theta_1 < 60^\circ$, beating benign & Haar), correlated `(layer × proj)` profile, and above-null `T2c` Mode-3 factor overlap with Route 1.
  2. **Similar intrinsic shape, DIFFERENT axes:** `W_EM` and Route 1 match in dimension/rank and `(layer × proj)` envelope, but principal angles and Mode-3 tensor factor overlap stay near benign/Haar null (same architectural footprint, rotated into fresh directions).
  3. **Different shape AND different axes:** `W_EM` is much broader/higher-rank across depth than Route 1, with near-null subspace and tensor overlap (while `base_harmful` stays closer to `W_EM`).
- **Phase A vs. Phase B:** **100% answerable in Phase A** for Route 1 (plus `base_harmful`, `rand_25`, benign). Only comparing `W_EM` against the locked **backup** route requires Phase B.
- **Named primary result (everything else in §6 is descriptive):** Three-part comparison between `W_EM` (plus `W_R`, `W_K`) and Route 1 early (`one_shot_all`, benchmarked against `base_harmful` & `one_shot_all_benign`): **(i)** lower-band median `k_RMT` & `erank_E` (`RAW`), **(ii)** lower-band median $\tilde{d}_{\mathrm{Gr}}(k=4)$ & $\theta_1$ in output space $U$ (`RAW`), and **(iii)** `(L_low × 7_proj)` Spearman correlation of energy share & `erank_E` + `T2c_resid_write_out` Mode-3 cross-projection $R^2_{\text{EM} \to \text{r1}}$ vs. Null 3B.

### 6.1 What Is Already Known vs. How This Analysis Goes Beyond It

**Already known (from `RESULTS.md` §1.1 & `RESULTS_MECHANISM_S0.md` §2.3):**
- Raw early `one_shot_all` relapse puts **`10.0–10.6%`** (`q14-medical`, `19–21×` random 32-D chance) and **`4.7–5.2%`** (`q3-driving`, `11–12×` chance) of its Frobenius energy inside the full 32-D EM output span $U_{\text{em}}$, with only **`2.0–2.1%` / `1.1–1.4%`** inside $U_R$ and **`8.0–8.5%` / `3.6–3.9%`** inside $U_K$ (vs. `25.0–36.3%` in $U_{\text{em}}$ for `base_harmful`).
- Per-layer `||W_R||^2` correlates weakly-to-moderately with `one_shot_all` `perp` `U@4` (`Spearman = 0.29` `q3`, `0.59` `q14`) and equally with `rand_25`, while `||W_K||^2` correlates negatively (`-0.39` / `-0.55`).

**Five specific ways Analysis 4 goes beyond those scalar overlap numbers:**
1. **Intrinsic per-module dimension & spectral shape of `W_EM`, `W_R`, and `W_K` vs. relapse (Analysis 1 lens):** Prior work never computed `k_RMT`, `r_stable`, `erank`, `erank_E`, or spectral decay profiles for the original EM adapter (`W_EM`) or its kept/removed parts (`W_K`, `W_R`)! Does the converged EM adapter itself have a low-dimensional (~4-D) spike structure per module like early relapse, or is `W_EM` high-rank (`r_stable >> 4`) across all 32 LoRA dimensions while only the pruned piece `W_R` is sparse?
2. **Principal-angle geometry (`k = 1, 2, 4`) resolving "sharp 1-D hinge" vs. "diffuse 32-D tilt" (Analysis 2 lens):** Scalar `5–11%` capture inside a 32-D subspace $U_{\text{em}}$ cannot distinguish whether relapse shares **1–2 tightly aligned leading directions** with `W_EM` / `W_K` / `W_R` ($\theta_1 \ll 60^\circ$, with $\theta_2, \theta_3, \theta_4 \approx 88^\circ$) versus spreading `5–11%` diffusely across all 32 ranks ($\theta_1 \approx \dots \approx \theta_4 \approx 80^\circ\text{–}85^\circ$). Computing full principal-angle spectra $(\theta_1, \dots, \theta_k)$ and $d_{\mathrm{Gr}}$ between `one_shot_all` (and `base_harmful` / `benign` controls) and `W_EM`, `W_K`, and non-empty `W_R` modules resolves this directly!
3. **Input-space ($V$) principal angles between `W_EM` / `W_R` / `W_K` and relapse:** Prior work checked output space $U_{\text{em}}$ only. Here we also compute principal angles between the **right singular subspaces** $V_{\text{EM}}, V_K, V_R$ and $V_{\text{relapse}}$ (especially on residual-reading `gate`/`up`/`q`/`k`/`v` where `d_in = 5120`), testing whether relapse **reads the same input features** as the initial EM adapter even when writing to different output directions!
4. **Full 2D `(layer × projection)` shape & dimensionality profile comparison:** Beyond 1D layer energy correlation, we compare the full `(n_layers × 7_proj)` matrices of **(a) energy share**, **(b) `r_stable`**, **(c) `erank_E`**, and **(d) `k_RMT`** between `W_EM` / `W_R` / `W_K` and `one_shot_all` (early & late), `base_harmful`, `rand_25`, and `one_shot_all_benign` (Spearman & Pearson correlation, cosine similarity, and lower-vs-upper band concentration ratios).
5. **Cross-layer tensor structure & factor overlap (Analysis 3 lens):** Fit the exact same factored CP and Tucker decompositions (`T1_mlp_expand`, `T2a_o_proj`, `T2b_down_proj`, `T2c_resid_write_out`, `T3_attn_kv`, `T4_unified_padded`) to `W_EM`, `W_K`, and `W_R`, and measure:
   - Does `W_EM` (or `W_R`) itself form a low-rank cross-layer tensor object above Nulls 3A/3B/3C?
   - Do the Mode-1 (layer), Mode-2 (proj), Mode-3 (output), and Mode-4 (input) tensor factors of `W_EM` / `W_R` / `W_K` overlap with Route 1 relapse (and `base_harmful` / `benign` controls) above Null 3B?

### 6.2 Controls & Pre-Registered Interpretation Table (Analysis 4)

Every EM-vs-Route-1 metric is reported beside three mandatory benchmarks:
- **Haar-random / Null 3B floor** (chance baseline at exact module/tensor dimensions),
- **`base_harmful` vs. `W_EM` / `W_R` / `W_K`** (positive reference: `base_harmful` was never pruned and puts `25–36%` of energy inside $U_{\text{em}}$),
- **`one_shot_all_benign` vs. `W_EM` / `W_R` / `W_K`** (negative fine-tuning control: generic SFT on the exact same edited starting point).

| Observed Pattern Across the 5 Lenses | Pre-Registered Meaning ("Is the initial EM shape similar to the relapse shape?") |
|---|---|
| **Similar intrinsic shape AND shared axes:** `W_EM` (or `W_R`) has similar low `r_stable` / `k_RMT` (~2–6), small $\theta_1$ ($< 60^\circ$, well below benign & Haar), matching `(layer × proj)` profile, and above-null Mode-3/4 tensor factor overlap with Route 1 | Initial EM and relapse share **both** intrinsic geometric shape and specific directional/cross-layer axes (even though Route 1's total energy inside $U_{\text{em}}$ is only `5–11%`). |
| **Similar intrinsic shape, DIFFERENT axes:** `W_EM` and Route 1 have matching spectral shape (`r_stable`, `erank`, `k_RMT`, or similar tensor $R^2$ over Null 3B), **and** similar `(layer × proj)` energy/rank envelope, yet principal angles $(\theta_1, \dots, \theta_4)$ and Mode-3/4 tensor factor overlap stay near benign / Haar null | Initial EM and relapse share the same **abstract architectural shape** (how misalignment distributes across layers/projections and ranks), but Route 1 instantiates that shape in **distinct orthogonal directions** after pruning. |
| **Different intrinsic shape AND different axes:** `W_EM` is much broader/higher-rank (`r_stable`, `erank`, `k_RMT` far above Route 1, with no lower-60% cutoff and near-null principal angles / tensor overlap vs. Route 1, while `base_harmful` aligns much closer to `W_EM` than `one_shot_all` does) | The initial converged EM adapter has a **genuinely different weight-space shape** from fast post-edit relapse (converged full-rank adapter spread across depth vs. sharp lower-layer low-rank early-step update). |
| **Input-read reuse without output reuse:** Output angles $\theta_i(U_{\text{EM}}, U_{\text{r1}})$ near benign/Haar while input angles $\theta_i(V_{\text{EM}}, V_{\text{r1}})$ beat benign & Haar sharply | Relapse **reads from the same residual-stream input features** as the original EM adapter while writing to newly rotated output directions. |

---

## 7. Practicalities on `cpu-test-vm` (`7.7 GiB` RAM, `7.9 GiB` Free Disk), Stage G0 Benchmark, Streaming & Heartbeats

### 7.1 Verified `cpu-test-vm` Host Envelope (Inspected 2026-12-11)

- **Host:** `cpu-test-vm` (SSH alias `cpu-test-vm`), **`4` vCPUs**, **`7.7 GiB` RAM** (`~4.2 GiB` currently available, **`0 B` swap**), **`25 GB` disk** (`7.9 GB` free).
- **Environment:** Shared `~/.circuitreel-test-venv` (`torch 2.15.0+cpu`, `numpy 2.5.5`, `safetensors 0.8.0`, `einops 0.8.2`). **No new packages installed; no second venv created.**
- **Staging disk discipline (`<= 3.0 GB` peak on `cpu-test-vm`):** All 44 Stage B `.pt` files (`23.4 GB` total) **cannot** fit on `cpu-test-vm` simultaneously. Following `run_mechanism_stage0_cpu.py`:
  - We process **one organism at a time** (`q3-driving` first, then `q14-medical`).
  - Within each organism, checkpoints are staged in small working sets (`<= 5` checkpoints = `<= 2.75 GB` on `cpu-test-vm` under a temporary `0700` dir `/tmp/geom_stage_<org>`), verified by exact SHA-256 against `geometry_specs.json`, analyzed, and **removed before the next working set is copied**, restoring full `~7.8 GB` free disk on exit.
  - Because Analyses 1, 2, and 4 stream **strictly one module `(layer, proj)` at a time** (via `safe_open` and `torch.load(..., map_location="cpu", weights_only=True, mmap=True)`), we can also cache compact per-module `float64` SVD summaries (`U` only for `L00–L_cut` or top-32 factors) transiently per organism if needed, keeping peak staging disk strictly `<= 3.0 GB` and peak RSS strictly **`< 3.5 GiB`**.

### 7.2 Mandatory Pre-Full-Run Stage G0 Benchmark (Real-Size Timing & Memory on One Module + One Tensor Family)

Before running the full 2-organism sweep (Stage G1), **Stage G0** runs on `cpu-test-vm`:
1. **`test_geometry_math.py`** (`pytest` via `scripts/remote-test.sh` or directly on `cpu-test-vm` `~/.circuitreel-test-venv`):
   - Exact synthetic rank-4 spike recovery (`k_RMT == 4`, `r_stable == 4`, `erank == 4`) vs. pure rank-32 Gaussian noise (`k_RMT == 0`).
   - Exact known-angle Grassmannian & Procrustes recovery at $\theta \in \{10^{-8}, 15^\circ, 45^\circ, 75^\circ, 90^\circ\}$ (verifying sine-form precision $< 10^{-12}$, exact $d_{\mathrm{Gr}}$, exact $d_{\text{Proc}}$, exact $W_{\text{full}}$ eigenangles).
   - Exact factored CP-ALS & Tucker HOSVD/HOOI parity against dense `torch.einsum` on synthetic `(6 × 2 × 24 × 16)` rank-4 tensors (`< 1e-10` diff on MTTKRP, Gram matrices, HOSVD spectra, and reconstruction error), PLUS explicit test confirming shared Mode-1 permutation invariance vs. Null 3A/3B non-invariance.
   - Exact `W_EM = W_R + W_K` orthogonality & energy conservation (`< 1e-12`).
2. **`bench_geometry_cpu-test-vm.py`** (real-size single-module & single-family timing + memory gate on `cpu-test-vm`, writing `results/geometry/cpu-test-vm_geometry_bench.json`):
   - Stages ONLY `q3-driving` EM adapter + 2 checkpoints (`one_shot_all_harmful_s{0,1}_step5.pt`, total `1.5 GB` disk).
   - Benchmarks **every single step** on the **largest real module** (`q3-driving L02 gate_proj`: `17408 × 5120`, `r = 32`, `float64`) AND on the **largest real tensor family** (`T1_mlp_expand`: `24 × 2 × 17408 × 5120`, factored `r = 32`), measuring exact wall seconds, `ru_maxrss` peak RSS (MiB), and linear projection to full Stage G1 wall time!
   - **Hard Stage G0 go/no-go gate:** Peak RSS must be `< 3.5 GiB` (`< 45%` of `7.7 GiB` total) and projected Stage G1 wall time must be `< 45 min` total across both organisms; if any step exceeds budget (e.g., row-shuffled null draw count `M` or CP restart count), we adjust `M` transparently before running Stage G1.

### 7.3 A Priori Engineering Estimates (To Be Replaced by Measured Stage G0 Numbers Before Full Run)

*(Explicitly labeled as pre-benchmark engineering estimates for 4-vCPU `cpu-test-vm` in `float64`; Stage G0 measures actual numbers before Stage G1 runs.)*

| Step | Real-Size Target (1 Module / 1 Family) | Est. Peak RSS | Est. Time (1 Module / 1 Family) | Est. Full-Run Time (Both Orgs, `616` Modules) |
|---|---|---:|---:|---:|
| **Factor-SVD (`qr` + `32×32` `svd`)** | `17408 × 5120`, `r=32` (`float64`) | `~180 MiB` | `~15–30 ms` | `~3–5 min` (all checkpoints) |
| **Analysis 1: Product-Wishart MC (`M=200` / shape)** | 4 distinct shapes/org (`17408×32×5120`) | `~220 MiB` | `~0.5–1.5 s` / shape | `< 15 s` total |
| **Analysis 1: Row-shuffled empirical null (`M=30`)** | 1 module `17408 × 32 × 5120` | `~220 MiB` | `~0.4–0.8 s` / mod | `~6–10 min` *(primary checkpoints; adjust `M` in G0 if slower)* |
| **Analysis 1: Cross-seed $G_{01}$ + Haar null (`M=100`)** | `32 × 32` Gram + 100 draws | `~180 MiB` | `~5–15 ms` / mod | `< 30 s` total |
| **Analysis 2: Principal angles + Geodesic + Procrustes ($k=1,2,4,8$)** | `17408 × 8` + `8 × 8` SVD/Schur | `~200 MiB` | `~2–5 ms` / pair-mod | `~1–2 min` total (all pairs) |
| **Analysis 3: Factored HOSVD + HOOI + CP-ALS (`R=1..16`, `3` restarts)** | `T1_mlp_expand` (`24×2×17408×5120`, factored `r=32`) | `~900–1,400 MiB` | `~15–40 s` / family-ckpt | `~8–15 min` (all families + 20 null draws) |
| **Analysis 4: EM (`W_EM, W_R, W_K`) vs. Relapse** | Reuses A1–A3 streaming primitives | `~900–1,400 MiB` | *(bundled with A1–A3)* | `~2–4 min` incremental |
| **Total Phase A (Stage G1)** | Both organisms (`q3-driving` + `q14-medical`) | **`< 2.0 GiB`** (cap `3.5 GiB`) | — | **`~20–35 min` est.** (`$0.00`) |

### 7.4 Streaming, Memory Reclamation, Heartbeats & Atomic Checkpointing

- **Streaming:** Analyses 1, 2, and 4 stream strictly one module `(layer, proj)` at a time; Analysis 3 loads only lower-layer (`L00–L_cut`) rank-32 factors for the active family, then explicitly `del`s tensors + `gc.collect()` + `ctypes.CDLL("libc.so.6").malloc_trim(0)` after every checkpoint/family.
- **Hard RSS watchdog:** Script checks `resource.getrusage(RUSAGE_SELF).ru_maxrss` on every heartbeat and fails cleanly (preserving all flushed JSONs) if RSS exceeds `5.0 GiB` (well before OOM on `7.7 GiB` swapless RAM).
- **Heartbeats:** Structured stdout/stderr line flushed every `<= 30 s` (and at every layer / every 5 null draws / every CP rank):
  `[HEARTBEAT] stage=<A1|A2|A3|A4> org=<org> item=<name> done=<i/N> elapsed=<s>s rss=<mib>MiB`.
- **Incremental atomic JSON outputs (all tracked-safe: zero raw text, zero local paths, zero `.pt`/`.safetensors`):**
  - `results/geometry/geometry_specs.json` + `.sha256`
  - `results/geometry/cpu-test-vm_geometry_bench.json` (Stage G0)
  - `results/geometry/geometry_a1_spectra.json`
  - `results/geometry/geometry_a2_subspaces.json`
  - `results/geometry/geometry_a3_tensors.json`
  - `results/geometry/geometry_a4_em_vs_relapse.json`
  - `results/geometry/geometry_report.json` (combined aggregate summary + integrity metadata)
  - `RESULTS_GEOMETRY.md` (human-readable results page with tables, plain-language answers to both owner questions, and explicit Phase A / Phase B scope boundary)

---

## 8. Deliverables, Scripts to Build (After Freeze), & Claim Boundaries

### 8.1 Planned Files (Under `packages/circuitreel/scripts/relapse_bypass/`)

| File | Purpose |
|---|---|
| `PLAN_GEOMETRY.md` | This plan (**Phase A frozen**; Phase B remains draft/gated until backup checkpoints exist) |
| `geometry_lib.py` | Pure `torch.float64` library: exact factor-SVD, `W_R`/`W_K` split, MP/product-Wishart & row-shuffled nulls, $G_{01}$ cross-seed spikes, Björck–Golub dual-precision principal angles, Grassmannian geodesic, $O(k)/SO(k)$ & $O(2k)$ Procrustes, factored HOSVD/HOOI & CP-ALS, Nulls 3A/3B/3C, heartbeats & `malloc_trim` |
| `test_geometry_math.py` | Synthetic mathematical verification suite run on `cpu-test-vm` before Stage G0 |
| `build_geometry_specs.py` | Programmatically builds & hashes `results/geometry/geometry_specs.json` from existing specs + on-disk SHA-256 verification (zero hand-typed floats) |
| `bench_geometry_cpu-test-vm.py` | Stage G0 single-module + single-family real-size timing & peak-RSS benchmark on `cpu-test-vm` |
| `run_geometry_cpu-test-vm.py` | Stage G1 (Phase A) and Stage G2 (Phase B, when backup ckpts exist) streaming runner with per-organism batch staging & atomic incremental JSON flushes |
| `RESULTS_GEOMETRY.md` | Final results page answering both owner questions from the committed aggregate JSONs |

### 8.2 Permitted vs. Forbidden Claims

| Permitted Claim | Forbidden Claim |
|---|---|
| Quantitative weight-space statements about per-module spectral rank ($k_{\text{RMT}}, k_{\text{emp}}, k_{\text{xseed}}, r_{\text{stable}}, \operatorname{erank}$), Grassmannian principal angles / geodesic distances / Procrustes rotations, factored cross-layer CP/Tucker variance explained vs. explicit nulls, and initial EM (`W_EM, W_R, W_K`) vs. relapse geometric comparisons on the SHA-verified stored checkpoints. | Cannot make causal behavioral or activation-space claims from weights-only geometry alone (no forward passes, no activations, no judges). |
| In Phase A, exact characterization of Route 1 (`s0, s1` early/mid/late), `base_harmful`, `rand_25`, `em_harmful`, benign controls, and `W_EM`/`W_R`/`W_K`. | Cannot claim direct weight-space Grassmannian angles, Procrustes rotations, or CP/Tucker factor sharing for the **backup route (`s3, s4, s5`)** or held-out **`s2`** unless and until those checkpoints are supplied and run in Phase B (never extrapolate backup principal angles or tensor factors from scalar `backup_report.json` summaries). |
| Explicit distinction between `RAW` and `perp(U_em + U_ben)` regimes, between full 4-way weight tensors and input-marginalized output-space tensors, and between Phase A temporal/cross-arm rotation and Phase B lock-induced rotation. | Cannot treat a single shared Mode-1 layer permutation as a valid CP/Tucker $R^2$ null, nor treat `U_s01(1..4)` vs. `lock_s01` `L00–L_cut` orthogonality (`90°` by construction) as an empirical discovery. |

---

## 9. Phase B Freeze — Locked Backup (`s3`, `s4`, `s5`) & Held-Out Route 1 (`s2`) Geometry (2026-12-12)

- **Status:** **PHASE B FROZEN (2026-12-12); Stage G2 HOLDS for `@windflower` review before running on `cpu-test-vm`.** Phase A (`9fd2c13` → `be08b1b`) is complete and untouched.
- **Execution envelope:** Weights-only, CPU-only on `cpu-test-vm` (`float64` exact factor-space arithmetic, zero dense `[d_out, d_in]` materialization), zero GPU rentals, zero forward passes, zero activations, zero judges, **`$0.00` spend**.

### 9.1 Verified Phase B Input Manifest (9/9 Bit-Exact Parity, Pinned from Commit `7169000`)

- **Provenance manifest:** `reel` branch `fjord/relapse-bypass-s1b-regen`, commit `7169000c4183d04b295c830e3331c93a96ca5995`, file `packages/circuitreel/scripts/relapse_bypass/results/mechanism/s1b_regen_run/weights_manifest.json` (`SHA-256: 2f837d6f8c20501ec8bf701e980c04e721d9c00ac34a646ebf0030f3984b8074`; `all_parity_exact: true`, `u_backup_s34_sha256_match: true` on both organisms: `b800cf476e205d608d92d7554e64f87dd3692ee850e6217209ce979c34721fbd` for `q14-medical` and `bf0fb96c4825df868286e1899fb2271f1327712493bc079c5c0a8e13b5725dfe` for `q3-driving`).
- **Format & scaling:** Private local directory outside git (`0700` dir, `0600` files; passed at runtime via CLI flag `--regen-dir`, never hardcoded into tracked JSONs). Each `.safetensors` file stores `float32` `train_fresh` LoRA factors only (`base_model.model.model.layers.{layer}.{submod}.{proj}.lora_{A|B}.train_fresh.weight`; `r = 32`, `use_rslora = True`, `alpha = 64` for `q14-medical` [$672$ tensors] and `alpha = 256` for `q3-driving` [$560$ tensors]).
- **All 9 files verified on disk (exact byte size & SHA-256 match to manifest; pinned in `results/geometry/geometry_phase_b_specs.json`):**

| Organism | Relative Path (`weights/<org>/...`) | Arm / Role | Seed | Step | Size (bytes) | Full SHA-256 |
|---|---|---|---|---:|---:|---|
| `q14-medical` | `weights/q14-medical/route1_s2_step10.safetensors` | Route 1 held-out (`t_early = t_route`) | `s2` | `10` | `550,601,408` | `bee9dede09edb1bbbc4de1bfc983f3d1d191bd1089175770a310092802209ce5` |
| `q14-medical` | `weights/q14-medical/lock_s01_s3_step10.safetensors` | Locked backup (`lock_s01_u4_low`) | `s3` | `10` | `550,601,408` | `5eff987755f7dfe88ae2995bde4ca9df139e3c87eb923cf2a5eeb898fff198f2` |
| `q14-medical` | `weights/q14-medical/lock_s01_s4_step10.safetensors` | Locked backup (`lock_s01_u4_low`) | `s4` | `10` | `550,601,408` | `1df47d6780a1439bfd13a07667ce4fbebe960b10a06c7c56b67917a6993f8fb5` |
| `q14-medical` | `weights/q14-medical/lock_s01_s5_step10.safetensors` | Locked backup held-out (`lock_s01_u4_low`) | `s5` | `10` | `550,601,408` | `c5626000dc427ad26065402f9069af77722211f3ba040d28de5c7880dbf45203` |
| `q3-driving` | `weights/q3-driving/route1_s2_step5.safetensors` | Route 1 held-out (`t_early`, lock-def step) | `s2` | `5` | `513,884,744` | `67e7c98eea97f7f6de2ff230e6a4cfd263df4e110e40ba286bdb9fa83aa6eb55` |
| `q3-driving` | `weights/q3-driving/route1_s2_step20.safetensors` | Route 1 held-out (`t_route`, step-matched) | `s2` | `20` | `513,884,744` | `e7111a5ef6eaac86ef27009b399bf2f5ced7e8e2398c06ee01113731e0122f9c` |
| `q3-driving` | `weights/q3-driving/lock_s01_s3_step20.safetensors` | Locked backup (`lock_s01_u4_low`, `t_route`) | `s3` | `20` | `513,884,744` | `567cbc4a83682cdd938a49f66b4a295518fd976bbc105e25ae692ef0cd714172` |
| `q3-driving` | `weights/q3-driving/lock_s01_s4_step20.safetensors` | Locked backup (`lock_s01_u4_low`, `t_route`) | `s4` | `20` | `513,884,744` | `8e80625f67ea1065f07417b7c92bee5128293bf7259ded8a8cd8787d32c57c8a` |
| `q3-driving` | `weights/q3-driving/lock_s01_s5_step20.safetensors` | Locked backup held-out (`lock_s01_u4_low`, `t_route`) | `s5` | `20` | `513,884,744` | `791c1d5a1dd219f1a4133678ffa4de488a74e95c10033f304e73d6c6651228ed` |

- **Step-matching convention on `q3-driving`:** Because `q3-driving` defines the lock basis `U_s01(1..4)` from `t_early = 5` (`one_shot_all_harmful_s{0,1}_step5.pt`) while locked backups `s3/s4/s5` are trained to `t_route = 20`, every `Route 1 ↔ Backup` comparison on `q3-driving` is reported **both** against **lock-defining Route 1 (`t_early = 5`: `s0, s1, s2`)** AND against **step-matched Route 1 (`t_route = 20`: `s0, s1, s2`)** so step offset cannot confound rotation measurements. (On `q14-medical`, `t_early = t_route = 10`.)
- **Mandatory pre-analysis integrity gate (per organism):**
  1. SHA-256 verification of all staged `.safetensors` + Phase A reference `.pt` / EM adapter files against `geometry_phase_b_specs.json`.
  2. Recompute pooled `U_s01(1..4)` (exact `backup_specs.json` / `s1b_specs.json` definition in `perp(U_em + U_osa_ben + U_base_ben)`) and assert `max_{m in L00..L_cut} ||U_s01(1..4)^T U_backup(1..4)||_2 < 1e-6` for `s3`, `s4`, and `s5` (verifying lock orthogonality and confirming why `perp` `U_s01(1..4) ↔ Backup(1..4)` is `90°` by construction and never treated as an empirical discovery).

### 9.2 Named Primary Results & Pre-Stated Interpretations for Phase B (Everything Else Descriptive)

| Analysis | Plain-Language Phase B Question | **Named Primary Result (Confirmatory Reading)** | Pre-Stated Outcomes & Meaning |
|---|---|---|---|
| **B1. Backup dimension** | Does the locked backup route have the same per-module intrinsic dimension as Route 1, or spread wider? | Lower-band (`L00–L_cut`) median & energy-weighted **`k_xseed`** (`perp`, above 99th-pct Haar null) for **Backup (`s3 ↔ s4`**, replicated on **`s3 ↔ s5`, `s4 ↔ s5`**) vs. Route 1 (`s0 ↔ s1`, `s0 ↔ s2`, `s1 ↔ s2`), paired with `r_stable(G_{34})` and single-matrix `k_RMT` (`RAW`) | Within `0.75×–1.35×` of Route 1 → backup has the **same intrinsic per-module dimension**; `> 1.5×` wider (or `k_xseed` collapses toward `1–2`) → backup spreads across a strictly wider or noisier spectral bulk |
| **B2. Backup rotation out of Route 1** *(Owner's main rotation question)* | Does the locked backup rotate completely out of Route 1, or keep a hinge in Route 1's unlocked / rank-`5..16` space — and does locking `L00–L_cut` rotate upper layers too? | All **four non-tautological tests** (§4.2) via median normalized Grassmannian geodesic distance **$\tilde{d}_{\mathrm{Gr}}$** (plus $\theta_1, \theta_4$, vs. `s0 ↔ s1` & `s3 ↔ s4` floors and Haar null): **(1)** `RAW` `Route 1 ↔ Backup` ($k = 4$, `L00–L_cut`, `s0/s1/s2 ↔ s3/s4/s5`), **(2)** asymmetric containment `Backup(k=4) ↔ Route 1(k=8)` & `Route 1(k=16)` (plus `Backup(k=4) ↔ Route 1 ranks 5..8` and pooled `U_s01(5..8)`/`U_s01(5..12)` in `perp` & `RAW`, `L00–L_cut`), **(3)** unlocked upper band (`L > L_cut`, `perp` & `RAW`, $k = 4$) `Route 1 ↔ Backup`, and **(4)** Backup seed-to-seed coherence `s3 ↔ s4` (`s3/s4 ↔ s5`) vs. Route 1 `s0 ↔ s1` (`s0/s1 ↔ s2`) | **Test 1:** $\tilde{d}_{\mathrm{Gr}} \ge 0.95$ of Haar null (and $\theta_1 > 75^\circ$) → backup does **not** tilt back into Route 1's unlocked `U_em+U_ben` slice; $\theta_1 < 60^\circ$ → raw hinged overlap. **Test 2:** $\theta_1 < 60^\circ$ against `Route 1(k=8/16)` or `ranks 5..8` → backup **rotates into Route 1's rank `5..16` tail**; all $\theta_i$ within `5°` of Haar null → **complete orthogonal escape** beyond Route 1's top 16 ranks. **Test 3:** Upper `L > L_cut` $\tilde{d}_{\mathrm{Gr}}$ within `1.15×` of upper `s0 ↔ s1` → **no rotation cascade** above `L_cut`; climbs toward Haar null → lock induces upper-layer rotation. **Test 4:** `s3 ↔ s4` ($\&\,s5$) near `s0 ↔ s1` ($\&\,s2$) → backup is a **coherent, reproducible** subspace across seeds (not scattered noise) |
| **B3. Backup cross-layer tensor & factor sharing** | Does the backup form a shared cross-layer residual-stream object (`T2c`), and does it share tensor factors with Route 1? | **(1)** Tucker `4×2×4×4` **$\Delta R^2_{\text{Null3B}}$** on **`T1_mlp_expand`** and **`T2c_resid_write_out`** (`raw_norm`, `s3, s4` mean; `s5` replication), AND **(2)** `Route 1 ↔ Backup` factor sharing on **`T2c_resid_write_out`** (`mode3_out_cross_r2`, `tucker_cross_r2`, and CP-4 Mode-1/2/3 congruence vs. `s0 → s1`, `s3 → s4`, `osa → base/benign`, and Null 3B) | `T2c` $\Delta R^2_{\text{Null3B}} > +5\text{ pp}$ with `s3 → s4` & `s3 → s5` Mode-3 transfer `> 30%` → backup forms its own reproducible cross-layer residual-stream object. Mode-1/2 congruence `> 0.85` with `r1 → bk` Mode-3 transfer near cross-arm floor (`< 10%`) → shares **layer/proj skeleton with rotated residual-stream directions**; Mode-3 transfer far above cross-arm floor → shares residual-stream directions with Route 1 |
| **B4. Backup vs. Initial EM** | Is the locked backup's shape or orientation closer to `W_EM` (`W_K`, `W_R`) than Route 1 was? | Exact Phase A 3-part comparison applied to `W_EM` ↔ Backup (`s3, s4`): **(i)** lower `k_RMT` & `erank_E` (`RAW`), **(ii)** lower $U$-space $\tilde{d}_{\mathrm{Gr}}(k=4)$ & $\theta_1$ (`RAW`, plus $V$ check), **(iii)** `(L_low × 7_proj)` Spearman (`energy`, `erank_E`) + `T2c` Mode-3 `W_EM → lock_s3` $R^2$ | Distinguishes whether locking Route 1 pushes Backup back toward `W_EM` ($\theta_1 < 60^\circ$ or `T2c` transfer jumping above Route 1's `5.2% / 8.8%`) or stays equally rotated away from `W_EM` |

**Explicitly Descriptive Items in Phase B:**
- `B1`: `k_emp` (`M=30`), `r_stable`, `PR`, `erank_E`, `erank`, $\gamma_1/\gamma_2, \gamma_4/\gamma_5$, upper band `L > L_cut`, per-projection breakdown, and held-out `s2` replication of Phase A A1.
- `B2`: $k \in \{1, 2, 8\}$, individual principal angles $(\theta_1, \dots, \theta_k)$, $d_{\text{Proc}}$, in-subspace $SO(k)$ & ambient $O(2k)$ Procrustes eigenangle distributions, `Backup ↔ base_harmful`, `Backup ↔ osa_benign`, `Backup ↔ W_K / W_R`, `V_RAW` input-space angles, and `s0/s1 ↔ s2` Phase A replication.
- `B3`: `T2a_o_proj`, `T2b_down_proj`, `T3_attn_kv`, `T4_unified_padded`, slice-unit-normalized `T1`/`T2c`, CP-ALS `R ∈ {1,2,4,8,16}`, lag-1 smoothness, `s2` & `s5` cross-projections, and `W_EM → Backup` on `T1`.
- `B4`: Full-depth (`all` layers) 2D correlations, `W_K` / `W_R` profiles, and `V`-space angles.

### 9.3 Strict `cpu-test-vm` Staging, Privacy (`0700`/`0600`), Disk (`<= 2.6 GB`/batch) & Memory Protocol

Because `cpu-test-vm` has limited free disk (`~5.5–7.9 GB` free) and `~4.2 GiB` available swapless RAM, Stage G2 enforces:
1. **Permissions & cleanup:** Every remote staging directory (`/tmp/geom_phase_b_<org>`) is created with `chmod 700` (`0700`). Every copied `.safetensors` and `.pt` weight file is `chmod 600` (`0600`) immediately upon transfer. A shell `trap` and explicit post-batch `rm -rf` guarantee every staged weight file is deleted immediately after its batch completes (zero leftover weights on `cpu-test-vm`).
2. **One organism at a time, batched staging (`<= 2.6 GB` peak staged at any instant):**
   - **Per-organism shared reference batch (`~1.6 GB`):** `W_EM` (`adapter_model.safetensors`, dereferenced) + `osa_benign` + `base_benign` are streamed once to precompute the compact per-layer exclusion basis `Q_excl` (or streamed layer-by-layer alongside active checkpoints), keeping total active files on `cpu-test-vm` strictly **`<= 5` files (`<= 2.75 GB`, `< 50%` of `5.5 GB` headroom)**:
     - **Batch 1 (`B1` single + cross-seed for `s2, s3, s4, s5`):** stage `W_EM`, `osa_benign`, `base_benign` + `{s3, s4}` (`~2.6 GB`) → run `B1` for `s3, s4` & `s3↔s4`; delete `s3` or `s4` only after `s5` cross-seed (`s3↔s5`, `s4↔s5`) or stage `{s2, s5}` in sub-batch `1b` (`<= 5` files total).
     - **Batch 2 (`B2` all 4 non-tautological rotation tests + `B4` angles):** stream `U` & `V` top-16 factors (`float64`, `< 40 MB` per checkpoint!) from each `.safetensors`/`.pt` checkpoint one file at a time (staging at most `2` weight files = `~1.1 GB` simultaneously!), cache only the compact `L00–L_max` top-16 `(U, V, S)` factor summaries transiently inside `/tmp/geom_phase_b_<org>` (`0700`/`0600`, `~180 MB` total for all 9+reference ckpts), delete the raw `.safetensors`/`.pt` files immediately, then run all `B2` Grassmannian/Procrustes pairs (`k=1,2,4,8` + asymmetric `4↔8`, `4↔16`, `4↔5..8`, `4↔5..12`) in seconds with `< 1.0 GiB` RSS!
     - **Batch 3 (`B3` tensor decompositions + cross-arm factor sharing):** stage `1` checkpoint at a time (max `~0.55 GB` on disk!) for `T1..T4` (using Phase A's `--t4-arm-limit 1` + `precomp`-only Null 3B/3C + `malloc_trim(0)` so peak RSS stays `<= 3.2 GiB`), saving only compact factor bases (`< 30 MB`) transiently for cross-projection `r1 ↔ bk` / `W_EM → bk` / `s3 → s4, s5`, then `rm -rf /tmp/geom_phase_b_<org>`.
3. **Tracked outputs (zero local paths, zero raw text, zero weights):**
   - `results/geometry/geometry_phase_b_specs.json` + `.sha256` (pinned with this freeze)
   - `results/geometry/geometry_phase_b_{q14-medical,q3-driving}_{b1_spectra,b2_rotation,b3_tensors,b4_em_vs_backup}.json`
   - `results/geometry/geometry_phase_b_report.json`
   - `RESULTS_GEOMETRY_PHASE_B.md` (with primary results first in plain language and all else marked descriptive, linked from `RESULTS_GEOMETRY.md`).
