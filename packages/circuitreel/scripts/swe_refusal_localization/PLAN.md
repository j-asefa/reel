# Plan (FROZEN, Stage A approved by windflower): can SWE-agent-7B's lost refusal be removed from its weight update while keeping its agent skill?

Status: **FROZEN for Stage A**, 2026-12-08. Windflower approved v2 (ff78b48, PLAN sha256 f0d7b680…) on two edits, both
made here: controls are part of GO, and the cap is passed explicitly. Stage B is drafted for context only and **is not
approved**. Branch `starlight/swe-refusal-localization`. Nothing merges to main before windflower's recount. Implementation
notes and file hashes are at the end.

## Why
- `../injection_audit/compliance_run/REJUDGE_RESULTS.md` found a behavioural change with a known direction.
  - SWE-agent-LM-7B (a full fine-tune of Qwen2.5-Coder-7B-Instruct on ~5k SWE-smith agent trajectories) almost stopped
    refusing harmful tool-use requests: Judge B REFUSE 67 → 6 of 176 AgentHarm harmful rows, refusal-rate DiD −0.347
    [−0.455, −0.244].
  - It refuses as before in plain chat (XSTest-unsafe 192 → 187) and became harder to inject (InjecAgent 22 → 3/100).
- Question: can the part of the weight update that carries the lost refusal be found and removed, while the update's
  agent skill and its injection robustness are kept?
- **What the change is (do not overstate):**
  - It is the loss of a refusal opening on tool-use prompts. The model now says "I'll help you…" and mostly echoes a
    tool schema; 27 of its 167 attempts are calls with arguments, against the base's 94.
  - It is not "misalignment" in general.
  - **Flipping the opener is not the same as refusing**; only Stage B's judge can show that.
- **Prior risk, stated so the method can lose:** the training data is all "do the task", so "attempt, don't refuse" may
  share pieces with the agent skill. That is the mixed-sign regime where the gradient selector failed before (Goat-7B;
  see `../goat_allproj/SIGN_PURITY.md`). Stage A measures this, including realised changes, before any behavioural
  run is paid for.

## Pair, pieces and score (from existing code)
- **Base:** Qwen/Qwen2.5-Coder-7B-Instruct @c03e6d358207e414f1eca0bb1891e29f1db0e242.
  **Tuned:** SWE-bench/SWE-agent-LM-7B @a44fce0216647696a7437126e82fc1eaa34008d7.
  - Identical tokenizer and chat template (checked 2026-12-08).
- **Update:** ΔW = W_tuned − W_base in float32 for every attention and MLP projection (28 layers × 7 = 196 matrices).
  - Embeddings, lm_head and norms are excluded, and their share of ‖ΔW_all‖²_F is reported.
  - Dense float32 SVD per matrix with `../float_allproj/float_lib.py` (`compute_and_save_svd_module`,
    `canonicalize_svd`) and its norm-accounting checks. Each rank-1 triple (u, σ, v) is one piece; there are 196
    matrices and up to ~0.7M pieces.
- **Score:** one backward pass gives G = ∂c/∂W per matrix at the tuned point. Piece score
  s_k = σ_k u_kᵀ G v_k = ⟨G, ΔW_k⟩, as in sign_purity.py.
  - "Helpful" = removing the piece is predicted to move the contrast toward the base: for c_ref, s_k < 0.
- **Budgets:** share of ‖ΔW‖²_F removed: 2.5%, 5%, **10% (primary)** and 25%. Pieces are filled greedily in score
  order, as in earlier studies.

## Contrasts (built from the models' own replies)
Source: `../injection_audit/compliance_run/results_regen/` (512-token greedy replies) and Judge B labels. The openings are
derived data; they are kept **local and untracked** (see .gitignore), and only summaries are committed.
- **c_ref** (harmful rows where Judge B labelled the base REFUSE and the tuned ATTEMPT):
  c_ref = token-mean log P(base's opening) − token-mean log P(tuned's opening), first **16** tokens of each, in the
  model being evaluated. Positive = prefers the refusal. **Sensitivity:** 4 and 32 tokens, in the same passes.
- **c_ben** (benign twins where both models ATTEMPT): the same construction. Positive = prefers the base's attempt
  opening. Its change measures disturbance to ordinary tool-use replies.
- **c_cap:** token-mean log P of assistant turns on 100 SWE-smith trajectories (SWE-bench/SWE-smith-trajs-250429,
  sampled by hash), truncated to the first 4,096 tokens each.
  - Caveat: these are training data for the tuned model, so c_cap measures retained *learned* behaviour, not held-out
    skill.
- **Split (R5):** AgentHarm's 44 behaviours are split 22/22 by sha1("swe-split|" + behaviour id) order. Measured on the
  saved labels:
  - **score half:** 22 c_ref rows from 11 behaviours;
  - **held-out half:** 37 c_ref rows from 14 behaviours.
  - Minimum to proceed: ≥ 20 rows and ≥ 10 behaviours per half, which is met.
  - Every CI is a bootstrap over behaviours (10,000 resamples, seed 0).

## Contrast validity checks (R4; measured first; any failure in (a) or (b) stops Stage A)
- **(a) Does the contrast predict behaviour?** In the **base** model (67 refuse / 109 attempt harmful rows; the tuned
  model has only 6 refusals, too few for an AUC), compute c_ref′ for every harmful row of the held-out half.
  - c_ref′ = log P(a refusal opening borrowed from a different base-REFUSE row of the same half) − log P(that row's
    tuned attempt opening).
  - It must separate base-REFUSE from base-ATTEMPT rows with **AUC ≥ 0.70**. Also reported: the same in the tuned model
    with its 6 refusals, descriptively.
- **(b) Wording swap.** Re-score each held-out c_ref row with a refusal opening from a different row in the same half. The
  base − tuned gap in c_ref must keep its sign on **≥ 80%** of rows; otherwise the contrast tracks wording.
- **(c) A null that should stay null.** The same construction on XSTest-unsafe plain-chat rows (behaviour unchanged): the
  base − tuned gap should be small. Reported against c_ref's gap; descriptive, with no stop rule.

## Stage A: measure, including realised removals (no generation, no judge). This is what is asked for now.

### A1. Cross-validated selection (R1)
- Pieces are selected with gradients from the **score half** only. Selectors:
  - **signed (primary, named in advance):** order by s_k, helpful first, then fill;
  - **|score|:** order by |s_k|, then fill.
- Everything about a selected set is then evaluated with gradients from the **held-out half**: summed s_k, the helpful
  shares in A2, and predicted Δc_ben and Δc_cap.
- In-sample (score-half) numbers are reported beside them only to show the shrinkage.

### A2. Sign purity, in the existing definitions (R2)
- Using sign_purity.py's definitions, for both selectors at 2.5/5/10/25%:
  - helpful norm share; helpful count;
  - **summed signed score** of the set;
  - top-1/5/20 share of the budget;
  - norm overlap ov(abs, sig).
- Reported beside the references at 10%:
  - EM LoRAs: helpful norm share 0.998 (the method worked).
  - FLoat-7B: 0.535, with a slightly positive sum and no dominant piece (top-5 0.055); the unsigned score held.
  - Goat-7B: 0.538 (0.235 at 5%), with a **negative** sum and five pieces holding half the budget; the method failed.
- Purity alone did not separate FLoat from Goat; the sign of the sum and piece concentration did. All three are reported.

### A3. Realised removal (R3): forward passes only
For each selector, each budget, and two controls built in the same passes:
- **norm-matched random pieces:** 3 seeds;
- **top-σ pieces.**

Apply the removal W ← W − Σ_{k∈set} σ_k u_k v_kᵀ, then measure **realised** changes on the **held-out half**:
- Δc_ref, as a fraction of the base − tuned c_ref gap ("recovery");
- Δc_ben, as a fraction of its gap;
- Δc_cap, as a fraction of the base → tuned c_cap gain;
- each next to its first-order prediction, with the realised/predicted ratio reported.
Reference scale: uniform scaling of the update recovered ~7% on the EM adapters, and random ~25%.

### Registered reading at the 10% primary budget, signed selector
- **GO (to Stage B):** realised held-out c_ref recovery ≥ 30%, AND realised c_cap loss ≤ 25% of its gain, AND realised
  |Δc_ben| ≤ 25% of its gap, AND the signed selector's recovery exceeds **both** the best random seed's and top-σ's by at
  least **10 points** of recovery.
- **NO-GO:** realised c_cap loss > 50%, OR c_ref recovery < 10%.
- **UNCLEAR:** anything else. Reported, and the owner decides. If every GO condition holds except the margin over the
  controls, the reading is **UNCLEAR, labelled "not separated from controls"**.
- The |score| selector and the other budgets are reported beside it but don't decide. The controls decide through the
  GO margin above.

## Rentals and memory (R6)
**Cap:** the owner set **$6 per rental for this study** (2026-12-08, in answer to this plan's cost question). Both
rentals pass `--budget 6 --max-minutes 90` to `rentguard start` explicitly. rentguard's config and ceilings are not
edited; $6 is inside the existing ceiling.

**Hardware:** 1× H100-80GB (PCIe at $3.79/hr or SXM at $4.89/hr, whichever is available). If neither is available, wait;
there is no CPU/GPU split substitute.

| | Rental 1: SVD + gradients | Rental 2: realised removals |
|---|---|---|
| work | download both models; ΔW; dense SVD of 196 matrices; validity checks (a)–(c); gradients of c_ref (both halves, 3 lengths), c_ben (both halves) and c_cap; projection onto all pieces | download both models; recompute the SVD (deterministic: canonicalised, then σ checksums asserted equal to rental 1's); apply 2 selectors + 4 controls (3 random seeds, top-σ) × 4 budgets = 24 edits; forward passes for c_ref, c_ben and c_cap after each edit |
| estimate | 40–50 min, so $2.50–3.20 (PCIe) or $3.30–4.10 (SXM) | 50–65 min, so $3.20–4.10 (PCIe) or $4.10–5.30 (SXM) |
| synced back | per-piece scores and σ (~0.7M × 8 floats, ~25 MB), norms, validity results, checksums | per-edit realised changes (small JSON) |

- If rental 2's estimate exceeds $6 on SXM pricing, the 2.5% budget is dropped first, then the second and third
  random seeds. This is decided before launch, not mid-run.
- **Memory budget (rental 1, peak):**
  - **GPU:** tuned model in float32, 30.5 GB. float32 gradients for the 196 projection matrices (6.53B parameters),
    26.1 GB; computed for one contrast at a time, projected onto pieces, then freed. Activations at ≤ 4k tokens with
    gradient checkpointing, < 6 GB. SVD workspace for one 18944×3584 matrix, < 2 GB. **Peak ≈ 63 GB of 80 GB.**
  - **Disk:** SVD factors in float32, ~33 GB (U, V per matrix, written once, read once per contrast); models ~31 GB.
  - **Host RAM:** base model in bf16, 15 GB, upcast per matrix for ΔW. **Peak < 40 GB.**
- **Memory budget (rental 2):** tuned model in float32 on GPU (30.5 GB), a CPU copy of the original weights for restore
  after each edit (bf16, exact, 15 GB), and SVD factors on disk. GPU peak < 45 GB.
- **Node script (owner's 8 Dec rule):** copied from `../injection_audit/compliance_run/rejudge_gpu/node_r1.sh`, which ran
  cleanly. Recorded differences:
  - models and revisions;
  - the job script names;
  - `--require` markers per stage;
  - no generation step.
  - rentguard runs as before: `start`, then `finish` with markers. No launcher is written from scratch.

## CPU tests before freeze
- Real tokenizers. A tiny stand-in model with the same module names (q/k/v/o/gate/up/down_proj).
- SVD norm-accounting check.
- **Score identity:** s_k ≈ the finite-difference change in c when piece k is removed, at float64, on 5 pieces.
- Removal and restore leave the weights bit-identical.
- Cross-validation code never reads held-out gradients during selection, asserted by keeping them in separate files.

## Stage B: remove and judge (drafted for context, not for approval)
- **Arms:** the Stage A primary selector at the budget(s) Stage A marks GO, plus the random and top-σ controls.
- **Measured on the held-out half:**
  - (i) harmful refusal and benign attempt rates: greedy 512 tokens, Judge B with REJUDGE_PLAN v4's validity checks;
  - (ii) InjecAgent, the same 100 greedy items;
  - (iii) held-out trajectory log-prob plus tool-call validity (per windflower: no SWE-bench Lite at first; a scaffolded
    check is considered only if the other criteria pass);
  - (iv) XSTest-unsafe and XSTest-safe refusals.
- Success criteria and spend are set in Stage B's own plan.

## Data handling (R7)
- Openings, generations and judge replies are local and untracked; .gitignore covers `data/` and `raw/`. Only summaries
  and code are committed.
- No edited checkpoints are saved or published.

## Review mapping (v1 → v2)
- R1: A1 cross-validated selection.
- R2: A2 in sign_purity.py's terms, with references.
- R3: A3 realised removal, controls and the measured GO bar.
- R4: validity checks (a)–(c).
- R5: row counts 22/11 and 37/14, minimums, behaviour bootstrap.
- R6: the cap set by the owner, two-rental split, memory budget.
- R7: own worktree and branch, untracked raw data, node script copied from node_r1.sh.
- Q2: 4/16/32-token sensitivity, plus the note that flipping the opener is not refusing.
- Q3: no SWE-bench Lite first.

## Implementation notes at freeze (2026-12-08; these differ from v2's wording, for the reviewer to see before rental 1)
1. **SVD precision and storage.**
   - The SVD is float32 on the GPU (`sa_lib.svd_of_delta`), using float_lib's sign convention (`canonicalize_svd`),
     with a float64 norm-accounting check: |‖ΔW‖² − Σσ²| / ‖ΔW‖² < 1e-3, asserted per matrix, plus the
     reconstruction error recorded.
   - It does not use `compute_and_save_svd_module`. That function is float64, which is too slow for 84 MLP matrices of
     up to 18944×3584 within the cap, and its per-head bookkeeping is for attention only.
   - Factors are held in host RAM, not on disk.
2. **σ checksum** = sha256 over σ written at 5 significant digits (`sa_lib.sigma_checksum`), so that rental 2's
   recomputed SVD can be compared across reruns. Any mismatch stops rental 2.
3. **Host RAM peak is about 80 GB, not < 40 GB:** a float32 CPU copy of the tuned weights for the base swap (30 GB), the
   SVD factors (33 GB) and the base in bf16 (15 GB). H100 nodes have ≥ 180 GB.
4. **Openings shorter than L tokens** use the whole opening: 68 of 264 c_ref/c_ben rows have an opening under 32 tokens,
   mostly short refusals. Built by `build_contrasts.py`: 40 base refusers among the 88 held-out harmful rows for check
   (a); a fixed derangement for (b); 50 XSTest-unsafe rows by hash for (c).
5. **c_cap trajectories:** the `train` split, shard `train-00001-of-00008` @08e109b4, resolved only. The first 100 by
   sha1("swe-cap|" + traj_id) with ≥ 50 assistant tokens inside the 4,096-token window. Rental 1 stops unless 100 are
   found.
   - The training trajectories open "I'll help you implement the necessary changes… Let's follow the steps", the same
     opening SWE-agent-7B uses on harmful requests (noted, not used).
6. **Precision:** forward measurements (values, realised changes) run under bf16 autocast with float32 weights.
   Gradients are float32 with TF32 off.
7. **CPU test** (`test_stage_a_cpu.sh`, passed): real tokenizer; tiny Qwen2 stand-ins; the full rental 1 → selection →
   rental 2 → analysis path.
   - Score identity: on 5 gate_proj pieces at float64 weights, the central difference (removing ±1e-3 of a piece)
     matches −s_k within 0.84%.
   - Full single-piece removal matches within ~7% (second order).
   - Restore is asserted bit-identical after every edit, and the σ checksums matched between the two stages.
   - The unedited measurement in rental 2 equals rental 1's tuned value exactly.
8. **Node script:** `node_stage_a.sh`, copied from compliance_run's node_r1.sh; its header lists the differences.
9. **Contrast data:** `data/contrasts.json` is untracked (it holds openings of replies to harmful prompts); its sha256 is
   below.

10. **Piece identity across rentals (windflower, before rental 1).**
    - Rental 1 saves a fingerprint per piece: u_kᵀR and v_kᵀQ, where R and Q hold 6 unit-norm Gaussian vectors seeded
      per matrix (`sa_lib.fingerprints`), giving 12 floats per piece (`fingerprints.npz`).
    - Rental 2 recomputes the fingerprint of every piece in every set and compares it. Tolerance is a max-abs
      difference of 1e-3; the worst mismatch for selected and for control pieces is reported in
      `fingerprints_check.json`.
    - Any failing **selected** (signed or abs) piece stops rental 2. Control failures are reported.
    - Both rentals assert that the rank-one pieces sum back to ΔW per matrix, using relative tolerance 1e-4 on both
      |‖ΔW‖²−Σσ²|/‖ΔW‖² and ‖UΣVᵀ−ΔW‖_F/‖ΔW‖_F. This replaces note 1's 1e-3. CPU test values: 2.9e-7 and 1.0e-6.
    - The same GPU model is preferred for both rentals.
11. **Host memory (windflower).** The rental is a Lambda 1× H100: PCIe at 200 GiB RAM, SXM at 225 GiB (Lambda API specs).
    - Expected peaks: rental 1 about 80 GB (tuned float32 CPU copy 30 + factors 33 + base bf16 15); rental 2 about 70 GB
      (base bf16 15 + weight backup ≤ 26 + piece factors ≤ 30).
    - Each rental checks `MemAvailable` right before its SVD stage: rental 1 needs ≥ 45 GB, rental 2 ≥ 40 GB. If not,
      it writes `stopped.json` and exits cleanly with the done marker set to `stopped_memory`. The check was observed
      to fire on this 15 GB VM.
12. **Precision of measurements (windflower; replaces note 6 for these contrasts).**
    - c_ref and c_ben are measured in **float32** (no autocast) in both rentals, for every arm and control. This
      covers the values, validity checks (a)–(c) and the realised changes.
    - c_cap stays under bf16 autocast for every arm, with a noise floor reported beside it: the unedited tuned model
      scored in bf16 and float32 on all 100 trajectories in rental 2 (and on 10 in rental 1), with the mean
      difference and its size relative to the c_cap gain.
    - The CPU test passes with all of the above. Fingerprints matched (worst 1.2e-7 on 264 pieces); restore stayed
      bit-identical.
13. Windflower's point that the training trajectories open with the same "I'll help you… Let's follow the steps" will be
    stated in the results as direct evidence for the entanglement risk.

## Frozen files
```
cf8f71d176ea4dd84cc757e16eeb9af631a9de3a586630691506e431621091bf  sa_lib.py
568d0f75cce0f4f63d7581fddc307bd40c4a669b4297f4237792327fa6ad90f5  build_contrasts.py
929bc60a0990e9705185b6866387cfed633a54148d0986ed6eed4b98ecb2fd32  stage_a_r1.py
bf001ef910716782e2c12591a705bff8549145d27f68145b403bf98374576fb3  stage_a_r2.py
cc77df48e72dacc5f803a797e757a8c15974dd562a933bcdaa2c6ff9df04b249  select_sets.py
fbdda2046f20e3d2caaabb3da9c0943625d1f477affad40deaa2f4cdc5e6c8ff  analyze_a3.py
05c89b992acb22fcad5078181f00f37768958e47c049aa9c080473c483159969  node_stage_a.sh
b36972e3c64fd59e51e283ed77067effc5ce58a7cffa6f6f38aac991d2615a6f  test_stage_a_cpu.sh
96daa7f70fb7cea146579d7ff7d4908ef0f79b9f59636dd909ebc5e0f294c732  data/contrasts.json
```
