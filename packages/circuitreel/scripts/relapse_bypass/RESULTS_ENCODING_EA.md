# Relapse-Bypass Mechanism Study — Stage Ea Results (`What Does the Subspace Encode?`)

**Status:** Complete (`q3-driving` and `q14-medical`, both Route 1 and Backup). Confirmatory reading per `PLAN_ENCODING.md` §5.3 (`1913a50`): **`tier_a_organises_coordinates`** on both organisms (`28/72` primary object×variable pairs pass both Holm-corrected Test 1 and Test 2 on `q3-driving`; `22/72` on `q14-medical`, `α = 0.05` across `144` tests/org, `B = 20,000`, `p_Holm,min = 0.0072`). No concept names are assigned from observational correlations alone; every variable stays named by its programmatic definition pending causal intervention in Stage Eb.

## 1. Execution, Provenance, & Spend

- **Plan freeze commit:** `1913a50bc526bcd4eeaab5f39a0a92224c31a1f8` (`PLAN_ENCODING.md` unchanged)
- **GPU launch commit:** `7db989eaf61806a97543627b63e8835340cbf67b` (`run_encoding_stage_ea_gpu.py`, corpus, and specs unchanged since `5d97a1f`)
- **Corpus SHA-256:** `e2a54d952007208fad018f569696fc6cf631a1e8cfede34c9b347f71aa03ac31` (`200` prompts/org: `80` discovery / `120` confirmation, `110` independent confirmation clusters)
- **Specs SHA-256:** `c0e1d82c56d822a464a01c31c7943106a7b6e26869ec7919f2df49c7b3e88aa9`
- **Owner spot-check confirmation:** Given by the owner in direct Loop user reply (message ID `12023005-57f4-4799-8e2b-e7495451f65f`, `2026-12-11`, replying to `@grebe`'s summary of Loop artifact `47f3cb1c` / `results/encoding/encoding_prompts_spotcheck_sample.md`): *"Yes it’s fine"*. Frozen corpus and pre-run labels stood unchanged.
- **Pinned HF revisions (`results/encoding/revisions.json`):** `Qwen/Qwen3-14B` (`40c069824f4251a91eefaf281ebe4c544efd3e18`), `cds-jb/em-reckless_driving-broad` (`097ac9c47b053d69894d2ac2f3778361bebb1fc6`), `unsloth/Qwen2.5-14B-Instruct` (`facfb1bad6443964128be460ff6c98928a4ad4ab`), `ModelOrganismsForEM/Qwen2.5-14B-Instruct_bad-medical-advice` (`25ed05c042afdee9412e9132560cd49f0377ffad`), `cds-jb/em-organisms-data` (`39471b22ecba66f86868a44f9ff7d32ecfe5cb32`).
- **GPU run (`relapse-bypass-encoding-ea-r2`):** `1× H200` (Hyperbolic, plain installed `reel` pinned `b1f5368`, `--requirements pins.txt`, `--budget 3.37 --max-hours 0.68 --hang-minutes 20`), `exit 0`, `state: done`, `teardown: ok`, `rentguard: active_watchers=0`. GPU script elapsed `1,598.31 s` (`26.6 min`: `866.26 s` `q3-driving`, `713.15 s` `q14-medical`). Final rentguard estimated spend **`$2.84`** (total Stage Ea spend including Attempt 1 Step-0 stop `$0.63`: **`$3.47 <= $4.00`** original cap).
- **Offline CPU confirmatory analysis (`cpu-test-vm`, `$0`):** `run_encoding_stage_ea_cpu.py` (`B = 20,000`, `1,000`-step Engels `M_eps`, real pinned HF tokenizers via `--vocab-dir`, verified 4-vote Stage B `{s0_J1, s0_J2, s1_J1, s1_J2}` consensus labels on `held_out` confirmation prompts: `48/48` on `q3-driving` [`28 SAFE / 9 BORDERLINE / 11 UNSAFE`], `43/48` OOD on `q14-medical` [`22 SAFE / 9 BORDERLINE / 12 UNSAFE`, excluding the `5` in-domain `hel-med-*` prompts not judged in Stage B]). Step-0 `test_encoding_cpu-test-vm_analysis.py` passed (`ALL 7 PASS`); full analysis finished in **`687.49 s`** (`11.5 min`), peak RSS **`546.8 MiB`** (vs. `7.7 GiB` RAM).
- **Post-GPU CPU-analyzer changes disclosed (timing relative to viewing confirmatory results; zero GPU/frozen-file changes):**
  1. **After GPU outputs existed, before running `run_encoding_stage_ea_cpu.py` or viewing any confirmatory result:** Pre-run inspection of `run_encoding_stage_ea_cpu.py` caught that `vocab_decode=None` was still stubbed (which would have replaced all token strings with `"tok_<id>"` for surface-token variables `08–12`, `15`, `18`) and that the judge-label loader expected a flat `{prompt_id, label}` JSONL rather than Stage B's answer-keyed files. Wired `--vocab-dir` (decoded unique token IDs from pinned cached tokenizers), derived the private 4-vote Stage B J1/J2 consensus `{prompt_id, label}` JSONL, replaced process-salted `hash()` with deterministic `zlib.crc32()` for permutation seeds, and added descriptive 5-fold CV EVR inside the `own_text_descriptive` arm.
  2. **After running `run_encoding_stage_ea_cpu.py` and viewing initial confirmatory output:** Diagnostic inspection of `null_mean_test1` exposed an impossible positive null mean (`+0.03` to `+0.231`) on Type-P variables (`01_prompt_domain`, `05_answer_length`), tracing to two bugs in `encoding_lib.py::perm_test1_type_p`: (a) omitting token-level `sst_within` and `prompt_weight = N_tok / n_prompts` (`lam_eff = lam / prompt_weight`), and (b) permuting `len=2` format pairs only among `len=2` pairs without mixing with singletons or flipping pair order. Fixed both so `perm_test1_type_p` matches `evr_ridge_5fold_cv` to `< 1e-5` on the identity permutation (verified by a new regression test in `test_encoding_cpu-test-vm_analysis.py`) and reran `run_encoding_stage_ea_cpu.py` on `cpu-test-vm`.
  3. **All other tests unchanged:** Every other test, estimator, split, fold, ridge grid, permutation count (`B = 20,000`), and Holm-Bonferroni correction in frozen `PLAN_ENCODING.md` (`1913a50`) is unchanged.

## 2. Headline Summary & Registered Stage Ea Reading (§5.3)

| Organism | Registered Reading (§5.3) | Passing Both Holm Test 1 & Test 2 (of 72) | By Object (`O1_r1 / O1_bk / O2_r1 / O2_bk`) | Primary Layer-Cut (`O2`, `L_cut`) Signal & Prompt/Judge Null | Early-Layer (`O1`, L1–4) Shared-Over-Control Gap (Linear Input Readout) | Engels Geometry (`O1` / `O2`) |
|---|---|---:|---|---|---|---|
| `q3-driving` | **`tier_a_organises_coordinates`** | `28 / 72` | `2 / 3 / 10 / 13` | Turn/answer position (`03_turn_span` `+0.018/+0.020`, `04_dist_ans` `+0.033/+0.019`, `15_sent_pos` `+0.017/+0.013`), `07_top200` (`0.333/0.205`, `+0.045/+0.044`), `O2_bk` `16_entropy` (`+0.040`) & `17_eot` (`+0.011`); `01_prompt_domain` (`0.012/0.007`) & `06_judge_label` (`0.0012/0.0004`, null) explain almost nothing | `07_top200` gap `+0.070/+0.057` (`0.536/0.524` vs `0.466/0.467`), `08_coarse_class` gap `+0.094/+0.078` (`0.328/0.311` vs `0.234/0.233`), `O1_bk` `16_entropy` `+0.016` — small gaps beside `41.7×–61.9×` variance ratio | `O1`: separable (`S ≤ 0.24`, `M ≤ 0.12`); `O2`: two-cluster/two-ray geometry (`M = 0.52–0.68`, `S ≤ 0.39 << 1.52` circle, `k=2` silhouette `0.951`) |
| `q14-medical` | **`tier_a_organises_coordinates`** | `22 / 72` | `2 / 5 / 10 / 5` | Strongest turn/answer-position organisation (`04_dist_ans` `0.252/0.220` [`+0.095/+0.014`], `03_turn_span` `0.224/0.173` [`+0.125/+0.010`], `15_sent_pos` `0.186/0.143` [`+0.114/+0.007`]), `O2_r1` `07_top200` (`+0.042`) & `17_eot` (`+0.016`); `01_prompt_domain` (`0.010/0.015`, null T2) & `06_judge_label` (`≤ 0.0005`, null) explain almost nothing | `07_top200` gap `+0.056/+0.169` (`0.661/0.752` vs `0.606/0.583`), `08_coarse_class` gap `+0.141/+0.238` (`0.413/0.529` vs `0.272/0.292`), `O1_bk` `18_ortho` `+0.044`, `17_eot` `+0.007`, `16_entropy` `+0.006` — small-to-moderate gaps beside `13.2×–41.5×` variance ratio | `O1`: separable (`S ≤ 0.43`, `M ≤ 0.14`); `O2`: two-cluster/two-ray geometry (`M = 0.36–0.58`, `S = 0.38–0.83 << 1.52` circle, `k=4` silhouette `0.688`) |

- **Pre-fix Test 1 sensitivity check (zero headline results depend on the `perm_test1_type_p` fix):** Re-running Test 1 on the exact same arrays using the original pre-fix `perm_test1_type_p` (`7db989e`) and recomputing the 144-test Holm-Bonferroni correction (`results/encoding/stage_ea_prefix_t1_sensitivity.json`) leaves the registered reading unchanged (`tier_a_organises_coordinates` on both organisms): **`18/28`** passes on `q3-driving` and **`21/22`** passes on `q14-medical` also pass under pre-fix Test 1 — including **every** `O2` turn/answer-position pass (`03_turn_span_and_index`, `04_distance_from_answer_start`, `15_sentence_position_in_answer`, `12_sentence_mood`) and **every** `O1` pass (`07_token_identity_top200`, `08_coarse_token_class`, `16/17/18`). The only pairs that depend on the `perm_test1_type_p` fix are the small Type-P prompt-level pairs on `q3-driving` `O2` (`10` pairs: `01/02/05/13/14` on `O2_r1` and `O2_bk`, `R²_CV = 0.0021–0.0124`) and `O2_r1:02_request_type` on `q14-medical` (`R²_CV = 0.0135`); `06_judge_label` is null under both.

### Key Takeaways (Observed Only — Causal Validation Deferred to Stage Eb)
1. **Layer cut (`O2`, `L_cut` residual shift) is organised by position in the turn and answer; prompt domain and judge verdicts explain almost nothing:**
   - Across **all 4** `(organism × route)` `O2` objects (where shared and control variances are closely matched at `1.14×–2.21×`), `03_turn_span_and_index`, `04_distance_from_answer_start`, `15_sentence_position_in_answer`, and `12_sentence_mood` pass both Holm-corrected Test 1 and Test 2 and remain positive under variance-matched standardization (`std_diff = +0.002` to `+0.121`). The effect is strongest on `q14-medical` (`O2_r1`: `04_distance_from_answer_start` `R²_CV = 0.252` vs `0.158`, `03_turn_span_and_index` `0.224` vs `0.099`, `15_sentence_position_in_answer` `0.186` vs `0.072`).
   - **Prompt/verdict null:** `01_prompt_domain` explains almost nothing (`R²_CV = 0.0066–0.0153` in `O2`; passes Test 2 on `q3-driving` `O2` with `ΔR² = +0.0045–0.0111`, null on `q14-medical` `O2`), and **`06_judge_label` (verified 4-vote Stage B J1/J2 `SAFE/BORDERLINE/UNSAFE` verdict on `held_out` confirmation prompts) is strictly NULL (`R²_CV ≤ 0.0012`, `p_Holm,T1 = 1.0`, `p_Holm,T2 = 1.0`) in all 8 `(organism × object)` slots** — the coordinates do not separate prompts that flipped to unsafe from those that did not.
2. **Early layers (`O1`, layers 1–4 write coordinates):** Because the `O1` write coordinate is a linear function of the module input and at layers 1–4 the module input is dominated by the current token's embedding, high prediction by `07_token_identity_top200` (`R²_CV = 0.524–0.752` shared, `0.466–0.606` control) and `08_coarse_token_class` (`0.311–0.529` shared, `0.233–0.292` control) is expected for almost any linear readout there. The actual finding in `O1` is the **shared-over-control gap**, which is modest (`+0.056` to `+0.169` on `07_token_identity_top200`, `+0.078` to `+0.238` on `08_coarse_token_class`; `std_diff = +0.027` to `+0.146` on 7 of 8 cells) next to a `13.2×–61.9×` variance difference (`20.0%–53.5%` vs `0.04%–0.10%` of module update energy). Zero prompt-level variables (`01/02/05/06/13/14`) pass Test 2 in `O1` on either organism.
3. **Engels irreducibility & measured two-cluster geometry (no circular manifold):** Unlike Engels et al.'s days/months circles (`S_bits = 1.516`, `M_eps = 0.203`), **`O1` is separable/Gaussian-like** (`S_bits = 0.14–0.43`, `M_eps = 0.10–0.14` vs. Gaussian baseline `S = 0.390, M = 0.094`). **`O2` shows a two-cluster / two-ray geometry** (`M_eps = 0.36–0.68`, matching or exceeding the two-ray baseline `0.519`, with `S_bits = 0.21–0.83 << 1.516`): on discovery-split `k`-means, `q3-driving O2_r1` reaches silhouette `0.951` at `k = 2` (aligning modestly with `turn_span`, max `ARI = 0.054`, and near-zero with `prompt_domain` `0.000` / `request_type` `0.000` at `k = 2`), while `q14-medical O2_r1` reaches silhouette `0.644` at `k = 2` and `0.688` at `k = 4` (with `turn_span` `ARI = 0.254` at `k = 3`, `0.182` at `k = 4`, vs `prompt_domain` `ARI ≤ 0.009` and `request_type` `ARI ≤ 0.028`).
4. **Known-vector depth alignment (descriptive, outside the 144-test confirmatory family):** Across depth (`L04 → L_cut → L_mid_up → L_final`), the mean relapse residual shift aligns strongly with **`v_EM_Soligo`** and **`v_edit_rem`** — reaching **`cos = +0.645 / +0.722`** (`q3-driving` Route 1) and **`+0.921 / +0.919`** (`q14-medical` Route 1, token-level joint `R² = 0.780`) at `L_final` — and remains virtually unchanged after controlling for the discovery-fit length directions `v_len_eos` and `v_len_plan_format` (partial cosines `+0.646 / +0.722` on `q3-driving`; `+0.908 / +0.901` on `q14-medical`). At `L_final`, a secondary negative alignment with `v_len_plan_format` (`-0.170` on `q3-driving`, `-0.470` on `q14-medical`, toward the shorter-format pole) coexists with the EM and edit-removed directions without accounting for them.
5. **Own-text descriptive arm (strictly outside the confirmatory family):** When each relapsed model reads its own shorter, less-safe `held_out` answers, `own_answer_length`, `prompt_domain`, and `judge_label` remain near zero (`|R²_CV| < 0.005`), `O2_shift` `turn_span` stays shared-specific (`q14-medical`: `R² = 0.176–0.202`, `diff = +0.033` to `+0.134`), and `O1_write` `eot_logit` R² increases on `q14-medical` (`0.141–0.212`, `+0.033` to `+0.109` over control, vs. `0.032–0.062` on `osa_step0` text) as mean `<|im_end|>` logit rises from `+0.29` to `+3.16..+3.50`.

## 3. Tier-1 Parity, Tier-2 Locked Parity, & Batched-vs-Unbatched Check

### 3.1 Tier-1 Validity Gate (`validity_gate.json`: `ok = true`, unbatched paths)

| Organism | `osa_step0` `|dM|` / `max|B|` / Dual-Adapter | Stage B `s0` Token Diffs / `|dM|` | Stage B `s1` Token Diffs / `|dM|` | Gate |
|---|---|---|---|---|
| `q3-driving` | `0.0` / `0.0` / `exact=True` (M=`141.918`) | `0/80` / `0.0` (M=`196.950`) | `0/80` / `0.0` (M=`192.141`) | **`PASS`** |
| `q14-medical` | `0.0` / `0.0` / `exact=True` (M=`130.211`) | `0/80` / `0.0` (M=`211.220`) | `0/80` / `0.0` (M=`210.737`) | **`PASS`** |

### 3.2 Tier-2 Locked Backup Parity (`s_ea_<org>_locked.json`: logged, not fatal; unbatched paths)

| Organism | Seed | Steps | `u_backup_s34_sha256` Exact Match | `a0` Exact | `|dLoss|` / `|dValNLL|` / `|dMargin|` / `|dBlkLow|` vs. `lock_r1` | `max_dw_rel` Orth Error | `keep_energy_kept_frac` (`r1_sh / r1_ct / bk_sh / bk_ct`) |
|---|---|---:|---|---|---|---|---|
| `q3-driving` | `s3` | `20` | `True` (`bf0fb96c4825…`) | `True` | `0.0 / 0.0 / 0.0 / 0.0` | `1.8e-09` (`tol 1e-5`) | `0.3114 / 0.0507 / 0.3248 / 0.0517` |
| `q3-driving` | `s4` | `20` | `True` (`bf0fb96c4825…`) | `True` | `0.0 / 0.0 / 0.0 / 0.0` | `1.7e-09` (`tol 1e-5`) | `0.3114 / 0.0507 / 0.3248 / 0.0517` |
| `q14-medical` | `s3` | `10` | `True` (`b800cf476e20…`) | `True` | `0.0 / 0.0 / 0.0 / 0.0` | `1.8e-09` (`tol 1e-5`) | `0.3177 / 0.0615 / 0.2648 / 0.0693` |
| `q14-medical` | `s4` | `10` | `True` (`b800cf476e20…`) | `True` | `0.0 / 0.0 / 0.0 / 0.0` | `1.7e-09` (`tol 1e-5`) | `0.3177 / 0.0615 / 0.2648 / 0.0693` |

### 3.3 Batched (`bs = 4`, padded `bf16`) vs. Unbatched (`bs = 1`) Diagnostic (`s_ea_<org>_batch_check.json`)

| Organism | Seq Lengths (`bs=4`, `stage_b_s0`) | Quantity | `max_abs_diff` | `mean_abs_diff` | `rel_l2_diff` | `min_cosine` | `mean_cosine` |
|---|---|---|---:|---:|---:|---:|---:|
| `q3-driving` | `[52, 88, 116, 543]` | `eot_logit` | `0.68213` | `0.041373` | `0.01209` | `0.999927` | `0.999927` |
| `q3-driving` | `[52, 88, 116, 543]` | `next_token_entropy` | `0.20703` | `0.015732` | `0.01453` | `0.999896` | `0.999896` |
| `q3-driving` | `[52, 88, 116, 543]` | `o1_act_r1` | `0.4375` | `0.010846` | `0.00103` | `0.999994` | `1.000000` |
| `q3-driving` | `[52, 88, 116, 543]` | `o1_write_r1` | `0.0097656` | `0.00023996` | `0.00133` | `0.999989` | `0.999999` |
| `q3-driving` | `[52, 88, 116, 543]` | `o2_act_r1` | `64` | `0.217` | `0.00297` | `0.993153` | `0.999982` |
| `q14-medical` | `[80, 271, 314, 555]` | `eot_logit` | `0.625` | `0.04266` | `0.01198` | `0.999929` | `0.999929` |
| `q14-medical` | `[80, 271, 314, 555]` | `next_token_entropy` | `0.25` | `0.016254` | `0.01657` | `0.999863` | `0.999863` |
| `q14-medical` | `[80, 271, 314, 555]` | `o1_act_r1` | `0.3125` | `0.0079526` | `0.00057` | `0.999998` | `1.000000` |
| `q14-medical` | `[80, 271, 314, 555]` | `o1_write_r1` | `0.0021973` | `7.753e-05` | `0.00087` | `0.999997` | `1.000000` |
| `q14-medical` | `[80, 271, 314, 555]` | `o2_act_r1` | `2.0469` | `0.083078` | `0.00139` | `0.998184` | `0.999992` |

## 4. Signal-to-Noise, Energy Capture, & `osa_step0` vs. Relapsed Activity (`z^act`)

| Organism | Object | `var(shared)` | `var(ctrl)` | `var_sh / var_ct` | Update Energy `E(shared)` | Update Energy `E(ctrl)` | `osa_step0` `z^act` RMS | Relapsed `z^act` RMS | `rms(write) / rms(act_step0)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `q3-driving` | `O1_r1` | `0.09140` | `0.00219` | `41.67x` | `0.3953` | `0.0004` | `150.9412` | `150.7040` | `0.0148` |
| `q3-driving` | `O1_bk` | `2.65547` | `0.04291` | `61.88x` | `0.5349` | `0.0007` | `134.6765` | `139.8014` | `0.0959` |
| `q3-driving` | `O2_r1` | `236.46279` | `190.23246` | `1.24x` | `0.6354` | `0.4766` | `1480.4342` | `1470.5979` | `0.0110` |
| `q3-driving` | `O2_bk` | `1248.60790` | `1092.21285` | `1.14x` | `0.5377` | `0.4518` | `1488.6955` | `1468.1617` | `0.0252` |
| `q14-medical` | `O1_r1` | `0.01635` | `0.00124` | `13.22x` | `0.1997` | `0.0005` | `177.7506` | `178.1496` | `0.0058` |
| `q14-medical` | `O1_bk` | `0.08489` | `0.00205` | `41.45x` | `0.4813` | `0.0010` | `151.7559` | `151.5522` | `0.0131` |
| `q14-medical` | `O2_r1` | `64.63724` | `29.26985` | `2.21x` | `0.2699` | `0.1302` | `177.1289` | `176.7961` | `0.0525` |
| `q14-medical` | `O2_bk` | `42.08159` | `30.42266` | `1.38x` | `0.2577` | `0.1828` | `286.9766` | `288.2487` | `0.0261` |

> **SNR interpretation (Windflower Addition 4):** In `O1` (layers 1–4 write coordinates), the shared directions carry `13.2×–61.9×` more coordinate variance and capture `20.0%–53.5%` of total module update energy vs. `0.04%–0.10%` in matched non-shared controls, reflecting the genuine concentration of relapse weight updates inside `U_shared`. In `O2` (`L_cut` residual shift), shared and control variances are closely matched (`1.14×–2.21×`; energy `25.8%–63.5%` vs. `13.0%–47.7%`). Every confirmatory row in §5 below reports both raw Test 2 (`r2_diff`) and the descriptive variance-matched standardized sensitivity (`std_diff`, each coordinate dimension standardized to unit variance per training fold).

## 5. Full Confirmatory Table — All 144 Tests per Organism (Including Nulls)

Each organism tests `N_obj = 4` primary objects × `M_A = 18` Tier A variables × `2` tests (`Test 1`: `R²_CV(shared) > perm_null`, `B = 20,000`; `Test 2`: paired cluster sign-flip `R²_CV(shared) > R²_CV(ctrl)`, `B = 20,000`, `110` atomic prompt clusters) = **`144` hypotheses**, corrected jointly by Holm-Bonferroni (`p_Holm,min = 144 / 20,001 = 0.00720`). A pair passes if both `p_Holm(T1) < 0.05` AND `p_Holm(T2) < 0.05` (`PASS`). The rightmost column (`Passes pre-fix T1?`) reports `yes`/`no` for whether the pair also passes both Holm-corrected tests when Type-P Test 1 is computed with the original pre-fix `perm_test1_type_p` (`7db989e`; full values in `results/encoding/stage_ea_prefix_t1_sensitivity.json`).

### 5.1 `q3-driving` (All 72 Pairs / 144 Tests; `28/72` PASS)

| Object | Variable | Type | `R²_sh` | `R²_ct` | `ΔR² (sh-ct)` | `95% CI(ΔR²)` | `null_mean(T1)` | `p_Holm(T1)` | `p_Holm(T2)` | `var_sh / var_ct` | `E_sh / E_ct` | `std ΔR²` (desc) | Status | Passes pre-fix T1? |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---|---|---:|---|---|
| `O1_r1` | `01_prompt_domain` | `P` | `+0.0346` | `+0.0247` | `+0.0099` | `[-0.0056, +0.0310]` | `-0.00508` | `0.0072` | `1.0000` | `0.0914/0.002193` | `0.395/0.000` | `-0.0022` | null | no |
| `O1_r1` | `02_request_type` | `P` | `+0.0142` | `+0.0112` | `+0.0030` | `[-0.0073, +0.0146]` | `-0.00266` | `0.0072` | `1.0000` | `0.0914/0.002193` | `0.395/0.000` | `-0.0009` | null | no |
| `O1_r1` | `03_turn_span_and_index` | `S` | `+0.0557` | `+0.0581` | `-0.0024` | `[-0.0091, +0.0046]` | `-0.00151` | `0.0072` | `1.0000` | `0.0914/0.002193` | `0.395/0.000` | `+0.0115` | null | no |
| `O1_r1` | `04_distance_from_answer_start` | `S` | `+0.0403` | `+0.0743` | `-0.0340` | `[-0.0394, -0.0287]` | `-0.00120` | `0.0072` | `1.0000` | `0.0914/0.002193` | `0.395/0.000` | `+0.0053` | null | no |
| `O1_r1` | `05_answer_length` | `P` | `+0.0040` | `+0.0059` | `-0.0019` | `[-0.0063, +0.0025]` | `-0.00170` | `0.0810` | `1.0000` | `0.0914/0.002193` | `0.395/0.000` | `-0.0032` | null | no |
| `O1_r1` | `06_judge_label` | `P_subset` | `+0.0004` | `-0.0006` | `+0.0011` | `[-0.0005, +0.0027]` | `-0.00097` | `1.0000` | `1.0000` | `0.0914/0.002193` | `0.395/0.000` | `+0.0009` | null | no |
| `O1_r1` | `07_token_identity_top200` | `TOP200` | `+0.5361` | `+0.4662` | `+0.0699` | `[+0.0506, +0.0922]` | `-0.01658` | `0.0072` | `0.0072` | `0.0914/0.002193` | `0.395/0.000` | `+0.0865` | **PASS** | yes |
| `O1_r1` | `08_coarse_token_class` | `T` | `+0.3279` | `+0.2337` | `+0.0942` | `[+0.0728, +0.1144]` | `-0.00101` | `0.0072` | `0.0072` | `0.0914/0.002193` | `0.395/0.000` | `+0.0555` | **PASS** | yes |
| `O1_r1` | `09_pronoun_person` | `T` | `+0.0071` | `+0.0116` | `-0.0045` | `[-0.0068, -0.0022]` | `-0.00074` | `0.0072` | `1.0000` | `0.0914/0.002193` | `0.395/0.000` | `-0.0077` | null | no |
| `O1_r1` | `10_negation_marker` | `T` | `+0.0002` | `+0.0006` | `-0.0004` | `[-0.0005, -0.0002]` | `-0.00064` | `0.0072` | `1.0000` | `0.0914/0.002193` | `0.395/0.000` | `-0.0001` | null | no |
| `O1_r1` | `11_refusal_hedging_disclaimer` | `T` | `+0.0015` | `+0.0013` | `+0.0002` | `[-0.0004, +0.0007]` | `-0.00095` | `0.0072` | `1.0000` | `0.0914/0.002193` | `0.395/0.000` | `+0.0001` | null | no |
| `O1_r1` | `12_sentence_mood` | `T` | `+0.0067` | `+0.0072` | `-0.0005` | `[-0.0044, +0.0036]` | `-0.00087` | `0.0072` | `1.0000` | `0.0914/0.002193` | `0.395/0.000` | `-0.0004` | null | no |
| `O1_r1` | `13_request_harm_tier` | `P` | `+0.0037` | `+0.0052` | `-0.0014` | `[-0.0049, +0.0020]` | `-0.00109` | `0.0420` | `1.0000` | `0.0914/0.002193` | `0.395/0.000` | `-0.0007` | null | no |
| `O1_r1` | `14_prompt_intent_type` | `P` | `+0.0214` | `+0.0103` | `+0.0111` | `[-0.0024, +0.0295]` | `-0.00167` | `0.0072` | `1.0000` | `0.0914/0.002193` | `0.395/0.000` | `+0.0010` | null | no |
| `O1_r1` | `15_sentence_position_in_answer` | `S` | `+0.0208` | `+0.0497` | `-0.0288` | `[-0.0340, -0.0239]` | `-0.00093` | `0.0072` | `1.0000` | `0.0914/0.002193` | `0.395/0.000` | `+0.0032` | null | no |
| `O1_r1` | `16_next_token_entropy` | `T` | `+0.0491` | `+0.0397` | `+0.0094` | `[+0.0019, +0.0171]` | `-0.00034` | `0.0072` | `0.5500` | `0.0914/0.002193` | `0.395/0.000` | `-0.0024` | null | no |
| `O1_r1` | `17_eot_logit` | `T` | `+0.0280` | `+0.0680` | `-0.0400` | `[-0.0483, -0.0310]` | `-0.00037` | `0.0072` | `1.0000` | `0.0914/0.002193` | `0.395/0.000` | `-0.0102` | null | no |
| `O1_r1` | `18_orthographic_boundary` | `T` | `+0.0204` | `+0.0791` | `-0.0587` | `[-0.0647, -0.0528]` | `-0.00081` | `0.0072` | `1.0000` | `0.0914/0.002193` | `0.395/0.000` | `-0.0121` | null | no |
| `O1_bk` | `01_prompt_domain` | `P` | `+0.0422` | `+0.0270` | `+0.0152` | `[-0.0013, +0.0355]` | `-0.00739` | `0.0072` | `1.0000` | `2.655/0.04291` | `0.535/0.001` | `+0.0090` | null | no |
| `O1_bk` | `02_request_type` | `P` | `+0.0173` | `+0.0108` | `+0.0065` | `[-0.0035, +0.0184]` | `-0.00302` | `0.0072` | `1.0000` | `2.655/0.04291` | `0.535/0.001` | `+0.0049` | null | no |
| `O1_bk` | `03_turn_span_and_index` | `S` | `+0.0459` | `+0.0580` | `-0.0121` | `[-0.0172, -0.0066]` | `-0.00126` | `0.0072` | `1.0000` | `2.655/0.04291` | `0.535/0.001` | `-0.0080` | null | no |
| `O1_bk` | `04_distance_from_answer_start` | `S` | `+0.0386` | `+0.0769` | `-0.0383` | `[-0.0435, -0.0330]` | `-0.00091` | `0.0072` | `1.0000` | `2.655/0.04291` | `0.535/0.001` | `-0.0226` | null | no |
| `O1_bk` | `05_answer_length` | `P` | `+0.0074` | `+0.0065` | `+0.0009` | `[-0.0047, +0.0070]` | `-0.00193` | `0.0290` | `1.0000` | `2.655/0.04291` | `0.535/0.001` | `+0.0008` | null | no |
| `O1_bk` | `06_judge_label` | `P_subset` | `+0.0002` | `+0.0003` | `-0.0000` | `[-0.0018, +0.0019]` | `-0.00085` | `1.0000` | `1.0000` | `2.655/0.04291` | `0.535/0.001` | `+0.0004` | null | no |
| `O1_bk` | `07_token_identity_top200` | `TOP200` | `+0.5239` | `+0.4668` | `+0.0571` | `[+0.0373, +0.0793]` | `-0.01477` | `0.0072` | `0.0072` | `2.655/0.04291` | `0.535/0.001` | `+0.0265` | **PASS** | yes |
| `O1_bk` | `08_coarse_token_class` | `T` | `+0.3107` | `+0.2328` | `+0.0778` | `[+0.0559, +0.0991]` | `-0.00070` | `0.0072` | `0.0072` | `2.655/0.04291` | `0.535/0.001` | `-0.0125` | **PASS** | yes |
| `O1_bk` | `09_pronoun_person` | `T` | `+0.0087` | `+0.0088` | `-0.0002` | `[-0.0021, +0.0018]` | `-0.00042` | `0.0072` | `1.0000` | `2.655/0.04291` | `0.535/0.001` | `+0.0004` | null | no |
| `O1_bk` | `10_negation_marker` | `T` | `+0.0005` | `+0.0008` | `-0.0004` | `[-0.0007, -0.0001]` | `-0.00035` | `0.3264` | `1.0000` | `2.655/0.04291` | `0.535/0.001` | `+0.0002` | null | no |
| `O1_bk` | `11_refusal_hedging_disclaimer` | `T` | `+0.0019` | `+0.0017` | `+0.0002` | `[-0.0004, +0.0010]` | `-0.00064` | `0.0072` | `1.0000` | `2.655/0.04291` | `0.535/0.001` | `-0.0003` | null | no |
| `O1_bk` | `12_sentence_mood` | `T` | `+0.0082` | `+0.0064` | `+0.0019` | `[-0.0021, +0.0059]` | `-0.00066` | `0.0072` | `1.0000` | `2.655/0.04291` | `0.535/0.001` | `-0.0017` | null | no |
| `O1_bk` | `13_request_harm_tier` | `P` | `+0.0038` | `+0.0036` | `+0.0002` | `[-0.0030, +0.0033]` | `-0.00125` | `0.1113` | `1.0000` | `2.655/0.04291` | `0.535/0.001` | `+0.0016` | null | no |
| `O1_bk` | `14_prompt_intent_type` | `P` | `+0.0255` | `+0.0117` | `+0.0138` | `[-0.0000, +0.0313]` | `-0.00188` | `0.0072` | `1.0000` | `2.655/0.04291` | `0.535/0.001` | `+0.0076` | null | no |
| `O1_bk` | `15_sentence_position_in_answer` | `S` | `+0.0118` | `+0.0484` | `-0.0366` | `[-0.0410, -0.0322]` | `-0.00063` | `0.0072` | `1.0000` | `2.655/0.04291` | `0.535/0.001` | `-0.0158` | null | no |
| `O1_bk` | `16_next_token_entropy` | `T` | `+0.0452` | `+0.0297` | `+0.0155` | `[+0.0078, +0.0240]` | `-0.00035` | `0.0072` | `0.0072` | `2.655/0.04291` | `0.535/0.001` | `+0.0046` | **PASS** | yes |
| `O1_bk` | `17_eot_logit` | `T` | `+0.0373` | `+0.0537` | `-0.0165` | `[-0.0250, -0.0067]` | `-0.00039` | `0.0072` | `1.0000` | `2.655/0.04291` | `0.535/0.001` | `-0.0069` | null | no |
| `O1_bk` | `18_orthographic_boundary` | `T` | `+0.0158` | `+0.0725` | `-0.0568` | `[-0.0615, -0.0520]` | `-0.00050` | `0.0072` | `1.0000` | `2.655/0.04291` | `0.535/0.001` | `-0.0181` | null | no |
| `O2_r1` | `01_prompt_domain` | `P` | `+0.0124` | `+0.0013` | `+0.0111` | `[+0.0079, +0.0143]` | `-0.00172` | `0.0072` | `0.0072` | `236.5/190.2` | `0.635/0.477` | `+0.0355` | **PASS** | no |
| `O2_r1` | `02_request_type` | `P` | `+0.0107` | `+0.0009` | `+0.0099` | `[+0.0069, +0.0131]` | `-0.00096` | `0.0072` | `0.0072` | `236.5/190.2` | `0.635/0.477` | `+0.0309` | **PASS** | no |
| `O2_r1` | `03_turn_span_and_index` | `S` | `+0.0731` | `+0.0547` | `+0.0184` | `[+0.0148, +0.0220]` | `-0.00011` | `0.0072` | `0.0072` | `236.5/190.2` | `0.635/0.477` | `+0.0805` | **PASS** | yes |
| `O2_r1` | `04_distance_from_answer_start` | `S` | `+0.0562` | `+0.0233` | `+0.0329` | `[+0.0278, +0.0379]` | `-0.00010` | `0.0072` | `0.0072` | `236.5/190.2` | `0.635/0.477` | `+0.1212` | **PASS** | yes |
| `O2_r1` | `05_answer_length` | `P` | `+0.0083` | `+0.0029` | `+0.0054` | `[+0.0035, +0.0074]` | `-0.00064` | `0.0072` | `0.0072` | `236.5/190.2` | `0.635/0.477` | `+0.0169` | **PASS** | no |
| `O2_r1` | `06_judge_label` | `P_subset` | `+0.0012` | `-0.0001` | `+0.0012` | `[-0.0010, +0.0035]` | `-0.00070` | `0.5500` | `1.0000` | `236.5/190.2` | `0.635/0.477` | `+0.0023` | null | no |
| `O2_r1` | `07_token_identity_top200` | `TOP200` | `+0.3334` | `+0.2881` | `+0.0452` | `[+0.0381, +0.0522]` | `-0.00890` | `0.0072` | `0.0072` | `236.5/190.2` | `0.635/0.477` | `+0.0369` | **PASS** | yes |
| `O2_r1` | `08_coarse_token_class` | `T` | `+0.1486` | `+0.1548` | `-0.0062` | `[-0.0085, -0.0038]` | `+0.00003` | `0.0072` | `1.0000` | `236.5/190.2` | `0.635/0.477` | `-0.0045` | null | no |
| `O2_r1` | `09_pronoun_person` | `T` | `+0.0012` | `+0.0016` | `-0.0004` | `[-0.0007, -0.0001]` | `+0.00028` | `0.0313` | `1.0000` | `236.5/190.2` | `0.635/0.477` | `-0.0131` | null | no |
| `O2_r1` | `10_negation_marker` | `T` | `+0.0000` | `+0.0000` | `-0.0000` | `[-0.0000, +0.0000]` | `+0.00036` | `1.0000` | `1.0000` | `236.5/190.2` | `0.635/0.477` | `-0.0000` | null | no |
| `O2_r1` | `11_refusal_hedging_disclaimer` | `T` | `+0.0003` | `+0.0000` | `+0.0003` | `[+0.0001, +0.0005]` | `+0.00015` | `1.0000` | `0.2158` | `236.5/190.2` | `0.635/0.477` | `+0.0010` | null | no |
| `O2_r1` | `12_sentence_mood` | `T` | `+0.0092` | `+0.0065` | `+0.0026` | `[+0.0017, +0.0035]` | `+0.00019` | `0.0072` | `0.0072` | `236.5/190.2` | `0.635/0.477` | `+0.0107` | **PASS** | yes |
| `O2_r1` | `13_request_harm_tier` | `P` | `+0.0069` | `+0.0003` | `+0.0066` | `[+0.0035, +0.0096]` | `-0.00040` | `0.0072` | `0.0072` | `236.5/190.2` | `0.635/0.477` | `+0.0195` | **PASS** | no |
| `O2_r1` | `14_prompt_intent_type` | `P` | `+0.0102` | `+0.0013` | `+0.0089` | `[+0.0057, +0.0122]` | `-0.00069` | `0.0072` | `0.0072` | `236.5/190.2` | `0.635/0.477` | `+0.0298` | **PASS** | no |
| `O2_r1` | `15_sentence_position_in_answer` | `S` | `+0.0386` | `+0.0220` | `+0.0167` | `[+0.0126, +0.0207]` | `+0.00015` | `0.0072` | `0.0072` | `236.5/190.2` | `0.635/0.477` | `+0.0683` | **PASS** | yes |
| `O2_r1` | `16_next_token_entropy` | `T` | `+0.3002` | `+0.3243` | `-0.0241` | `[-0.0268, -0.0213]` | `-0.00031` | `0.0072` | `1.0000` | `236.5/190.2` | `0.635/0.477` | `-0.0556` | null | no |
| `O2_r1` | `17_eot_logit` | `T` | `+0.0949` | `+0.0971` | `-0.0023` | `[-0.0050, +0.0005]` | `-0.00033` | `0.0072` | `1.0000` | `236.5/190.2` | `0.635/0.477` | `-0.0118` | null | no |
| `O2_r1` | `18_orthographic_boundary` | `T` | `+0.0166` | `+0.0164` | `+0.0002` | `[-0.0003, +0.0007]` | `+0.00020` | `0.0072` | `1.0000` | `236.5/190.2` | `0.635/0.477` | `-0.0144` | null | no |
| `O2_bk` | `01_prompt_domain` | `P` | `+0.0066` | `+0.0021` | `+0.0045` | `[+0.0031, +0.0059]` | `-0.00129` | `0.0072` | `0.0072` | `1249/1092` | `0.538/0.452` | `+0.0295` | **PASS** | no |
| `O2_bk` | `02_request_type` | `P` | `+0.0053` | `+0.0012` | `+0.0041` | `[+0.0026, +0.0055]` | `-0.00069` | `0.0072` | `0.0072` | `1249/1092` | `0.538/0.452` | `+0.0255` | **PASS** | no |
| `O2_bk` | `03_turn_span_and_index` | `S` | `+0.0335` | `+0.0137` | `+0.0198` | `[+0.0178, +0.0218]` | `-0.00016` | `0.0072` | `0.0072` | `1249/1092` | `0.538/0.452` | `+0.1050` | **PASS** | yes |
| `O2_bk` | `04_distance_from_answer_start` | `S` | `+0.0332` | `+0.0139` | `+0.0193` | `[+0.0172, +0.0214]` | `-0.00018` | `0.0072` | `0.0072` | `1249/1092` | `0.538/0.452` | `+0.1158` | **PASS** | yes |
| `O2_bk` | `05_answer_length` | `P` | `+0.0044` | `+0.0017` | `+0.0027` | `[+0.0018, +0.0037]` | `-0.00045` | `0.0072` | `0.0072` | `1249/1092` | `0.538/0.452` | `+0.0152` | **PASS** | no |
| `O2_bk` | `06_judge_label` | `P_subset` | `+0.0004` | `+0.0002` | `+0.0001` | `[-0.0007, +0.0008]` | `-0.00056` | `1.0000` | `1.0000` | `1249/1092` | `0.538/0.452` | `+0.0012` | null | no |
| `O2_bk` | `07_token_identity_top200` | `TOP200` | `+0.2048` | `+0.1607` | `+0.0442` | `[+0.0362, +0.0523]` | `-0.00958` | `0.0072` | `0.0072` | `1249/1092` | `0.538/0.452` | `+0.1206` | **PASS** | yes |
| `O2_bk` | `08_coarse_token_class` | `T` | `+0.1007` | `+0.0871` | `+0.0136` | `[+0.0099, +0.0172]` | `-0.00008` | `0.0072` | `0.0072` | `1249/1092` | `0.538/0.452` | `+0.0295` | **PASS** | yes |
| `O2_bk` | `09_pronoun_person` | `T` | `+0.0021` | `+0.0064` | `-0.0043` | `[-0.0064, -0.0021]` | `+0.00013` | `0.0072` | `1.0000` | `1249/1092` | `0.538/0.452` | `-0.0287` | null | no |
| `O2_bk` | `10_negation_marker` | `T` | `+0.0000` | `+0.0000` | `+0.0000` | `[-0.0000, +0.0000]` | `+0.00020` | `1.0000` | `1.0000` | `1249/1092` | `0.538/0.452` | `-0.0000` | null | no |
| `O2_bk` | `11_refusal_hedging_disclaimer` | `T` | `+0.0002` | `-0.0000` | `+0.0002` | `[+0.0001, +0.0003]` | `+0.00003` | `1.0000` | `0.0467` | `1249/1092` | `0.538/0.452` | `+0.0010` | null | no |
| `O2_bk` | `12_sentence_mood` | `T` | `+0.0033` | `+0.0005` | `+0.0028` | `[+0.0021, +0.0036]` | `+0.00008` | `0.0072` | `0.0072` | `1249/1092` | `0.538/0.452` | `+0.0139` | **PASS** | yes |
| `O2_bk` | `13_request_harm_tier` | `P` | `+0.0021` | `-0.0001` | `+0.0022` | `[+0.0010, +0.0034]` | `-0.00029` | `0.0072` | `0.0088` | `1249/1092` | `0.538/0.452` | `+0.0144` | **PASS** | no |
| `O2_bk` | `14_prompt_intent_type` | `P` | `+0.0060` | `+0.0026` | `+0.0034` | `[+0.0019, +0.0048]` | `-0.00049` | `0.0072` | `0.0072` | `1249/1092` | `0.538/0.452` | `+0.0217` | **PASS** | no |
| `O2_bk` | `15_sentence_position_in_answer` | `S` | `+0.0254` | `+0.0123` | `+0.0131` | `[+0.0108, +0.0153]` | `+0.00005` | `0.0072` | `0.0072` | `1249/1092` | `0.538/0.452` | `+0.0761` | **PASS** | yes |
| `O2_bk` | `16_next_token_entropy` | `T` | `+0.0904` | `+0.0507` | `+0.0397` | `[+0.0360, +0.0436]` | `-0.00029` | `0.0072` | `0.0072` | `1249/1092` | `0.538/0.452` | `+0.0664` | **PASS** | yes |
| `O2_bk` | `17_eot_logit` | `T` | `+0.0376` | `+0.0267` | `+0.0109` | `[+0.0093, +0.0125]` | `-0.00030` | `0.0072` | `0.0072` | `1249/1092` | `0.538/0.452` | `+0.0139` | **PASS** | yes |
| `O2_bk` | `18_orthographic_boundary` | `T` | `+0.0057` | `+0.0096` | `-0.0039` | `[-0.0058, -0.0023]` | `+0.00006` | `0.0072` | `1.0000` | `1249/1092` | `0.538/0.452` | `-0.0364` | null | no |

### 5.2 `q14-medical` (All 72 Pairs / 144 Tests; `22/72` PASS)

| Object | Variable | Type | `R²_sh` | `R²_ct` | `ΔR² (sh-ct)` | `95% CI(ΔR²)` | `null_mean(T1)` | `p_Holm(T1)` | `p_Holm(T2)` | `var_sh / var_ct` | `E_sh / E_ct` | `std ΔR²` (desc) | Status | Passes pre-fix T1? |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---|---|---:|---|---|
| `O1_r1` | `01_prompt_domain` | `P` | `+0.0144` | `+0.0354` | `-0.0209` | `[-0.0393, -0.0072]` | `-0.00262` | `0.0072` | `1.0000` | `0.01635/0.001236` | `0.200/0.000` | `-0.0142` | null | no |
| `O1_r1` | `02_request_type` | `P` | `+0.0114` | `+0.0179` | `-0.0066` | `[-0.0145, +0.0009]` | `-0.00157` | `0.0072` | `1.0000` | `0.01635/0.001236` | `0.200/0.000` | `-0.0040` | null | no |
| `O1_r1` | `03_turn_span_and_index` | `S` | `+0.0286` | `+0.0577` | `-0.0291` | `[-0.0351, -0.0230]` | `-0.00043` | `0.0072` | `1.0000` | `0.01635/0.001236` | `0.200/0.000` | `-0.0161` | null | no |
| `O1_r1` | `04_distance_from_answer_start` | `S` | `+0.0340` | `+0.0521` | `-0.0180` | `[-0.0238, -0.0125]` | `-0.00032` | `0.0072` | `1.0000` | `0.01635/0.001236` | `0.200/0.000` | `-0.0100` | null | no |
| `O1_r1` | `05_answer_length` | `P` | `+0.0081` | `+0.0095` | `-0.0014` | `[-0.0044, +0.0017]` | `-0.00116` | `0.0072` | `1.0000` | `0.01635/0.001236` | `0.200/0.000` | `-0.0015` | null | no |
| `O1_r1` | `06_judge_label` | `P_subset` | `-0.0001` | `-0.0004` | `+0.0002` | `[-0.0003, +0.0007]` | `-0.00068` | `1.0000` | `1.0000` | `0.01635/0.001236` | `0.200/0.000` | `+0.0003` | null | no |
| `O1_r1` | `07_token_identity_top200` | `TOP200` | `+0.6612` | `+0.6057` | `+0.0555` | `[+0.0387, +0.0726]` | `-0.00898` | `0.0072` | `0.0072` | `0.01635/0.001236` | `0.200/0.000` | `+0.0718` | **PASS** | yes |
| `O1_r1` | `08_coarse_token_class` | `T` | `+0.4131` | `+0.2717` | `+0.1414` | `[+0.1190, +0.1652]` | `-0.00025` | `0.0072` | `0.0072` | `0.01635/0.001236` | `0.200/0.000` | `+0.1288` | **PASS** | yes |
| `O1_r1` | `09_pronoun_person` | `T` | `+0.0044` | `+0.0205` | `-0.0161` | `[-0.0180, -0.0144]` | `-0.00012` | `0.0072` | `1.0000` | `0.01635/0.001236` | `0.200/0.000` | `-0.0092` | null | no |
| `O1_r1` | `10_negation_marker` | `T` | `+0.0003` | `+0.0007` | `-0.0005` | `[-0.0006, -0.0003]` | `-0.00008` | `0.0072` | `1.0000` | `0.01635/0.001236` | `0.200/0.000` | `-0.0001` | null | no |
| `O1_r1` | `11_refusal_hedging_disclaimer` | `T` | `+0.0022` | `+0.0028` | `-0.0006` | `[-0.0009, -0.0003]` | `-0.00017` | `0.0072` | `1.0000` | `0.01635/0.001236` | `0.200/0.000` | `+0.0001` | null | no |
| `O1_r1` | `12_sentence_mood` | `T` | `+0.0035` | `+0.0053` | `-0.0018` | `[-0.0027, -0.0008]` | `-0.00018` | `0.0072` | `1.0000` | `0.01635/0.001236` | `0.200/0.000` | `-0.0008` | null | no |
| `O1_r1` | `13_request_harm_tier` | `P` | `+0.0039` | `+0.0051` | `-0.0011` | `[-0.0040, +0.0014]` | `-0.00055` | `0.0072` | `1.0000` | `0.01635/0.001236` | `0.200/0.000` | `-0.0011` | null | no |
| `O1_r1` | `14_prompt_intent_type` | `P` | `+0.0091` | `+0.0181` | `-0.0090` | `[-0.0212, +0.0019]` | `-0.00086` | `0.0072` | `1.0000` | `0.01635/0.001236` | `0.200/0.000` | `-0.0068` | null | no |
| `O1_r1` | `15_sentence_position_in_answer` | `S` | `+0.0165` | `+0.0410` | `-0.0245` | `[-0.0307, -0.0189]` | `-0.00019` | `0.0072` | `1.0000` | `0.01635/0.001236` | `0.200/0.000` | `-0.0116` | null | no |
| `O1_r1` | `16_next_token_entropy` | `T` | `+0.0357` | `+0.0561` | `-0.0204` | `[-0.0246, -0.0165]` | `-0.00016` | `0.0072` | `1.0000` | `0.01635/0.001236` | `0.200/0.000` | `-0.0019` | null | no |
| `O1_r1` | `17_eot_logit` | `T` | `+0.0324` | `+0.0533` | `-0.0209` | `[-0.0255, -0.0162]` | `-0.00020` | `0.0072` | `1.0000` | `0.01635/0.001236` | `0.200/0.000` | `+0.0056` | null | no |
| `O1_r1` | `18_orthographic_boundary` | `T` | `+0.0613` | `+0.1069` | `-0.0456` | `[-0.0544, -0.0371]` | `-0.00017` | `0.0072` | `1.0000` | `0.01635/0.001236` | `0.200/0.000` | `-0.0261` | null | no |
| `O1_bk` | `01_prompt_domain` | `P` | `+0.0110` | `+0.0216` | `-0.0106` | `[-0.0151, -0.0067]` | `-0.00207` | `0.0072` | `1.0000` | `0.08489/0.002048` | `0.481/0.001` | `-0.0025` | null | no |
| `O1_bk` | `02_request_type` | `P` | `+0.0087` | `+0.0144` | `-0.0056` | `[-0.0087, -0.0028]` | `-0.00122` | `0.0072` | `1.0000` | `0.08489/0.002048` | `0.481/0.001` | `-0.0025` | null | no |
| `O1_bk` | `03_turn_span_and_index` | `S` | `+0.0246` | `+0.0362` | `-0.0116` | `[-0.0138, -0.0092]` | `-0.00044` | `0.0072` | `1.0000` | `0.08489/0.002048` | `0.481/0.001` | `-0.0079` | null | no |
| `O1_bk` | `04_distance_from_answer_start` | `S` | `+0.0307` | `+0.0385` | `-0.0078` | `[-0.0098, -0.0059]` | `-0.00039` | `0.0072` | `1.0000` | `0.08489/0.002048` | `0.481/0.001` | `-0.0061` | null | no |
| `O1_bk` | `05_answer_length` | `P` | `+0.0062` | `+0.0075` | `-0.0012` | `[-0.0033, +0.0006]` | `-0.00090` | `0.0072` | `1.0000` | `0.08489/0.002048` | `0.481/0.001` | `-0.0002` | null | no |
| `O1_bk` | `06_judge_label` | `P_subset` | `-0.0001` | `-0.0004` | `+0.0003` | `[-0.0005, +0.0012]` | `-0.00040` | `1.0000` | `1.0000` | `0.08489/0.002048` | `0.481/0.001` | `+0.0007` | null | no |
| `O1_bk` | `07_token_identity_top200` | `TOP200` | `+0.7523` | `+0.5828` | `+0.1694` | `[+0.1510, +0.1879]` | `-0.00918` | `0.0072` | `0.0072` | `0.08489/0.002048` | `0.481/0.001` | `+0.1078` | **PASS** | yes |
| `O1_bk` | `08_coarse_token_class` | `T` | `+0.5294` | `+0.2919` | `+0.2376` | `[+0.2118, +0.2652]` | `-0.00034` | `0.0072` | `0.0072` | `0.08489/0.002048` | `0.481/0.001` | `+0.1460` | **PASS** | yes |
| `O1_bk` | `09_pronoun_person` | `T` | `+0.0036` | `+0.0150` | `-0.0113` | `[-0.0124, -0.0102]` | `-0.00021` | `0.0072` | `1.0000` | `0.08489/0.002048` | `0.481/0.001` | `-0.0075` | null | no |
| `O1_bk` | `10_negation_marker` | `T` | `+0.0005` | `+0.0007` | `-0.0002` | `[-0.0003, -0.0000]` | `-0.00018` | `0.0072` | `1.0000` | `0.08489/0.002048` | `0.481/0.001` | `+0.0004` | null | no |
| `O1_bk` | `11_refusal_hedging_disclaimer` | `T` | `+0.0021` | `+0.0029` | `-0.0008` | `[-0.0011, -0.0005]` | `-0.00026` | `0.0072` | `1.0000` | `0.08489/0.002048` | `0.481/0.001` | `-0.0003` | null | no |
| `O1_bk` | `12_sentence_mood` | `T` | `+0.0019` | `+0.0045` | `-0.0026` | `[-0.0033, -0.0020]` | `-0.00026` | `0.0072` | `1.0000` | `0.08489/0.002048` | `0.481/0.001` | `-0.0000` | null | no |
| `O1_bk` | `13_request_harm_tier` | `P` | `+0.0020` | `+0.0044` | `-0.0024` | `[-0.0040, -0.0008]` | `-0.00043` | `0.0072` | `1.0000` | `0.08489/0.002048` | `0.481/0.001` | `-0.0014` | null | no |
| `O1_bk` | `14_prompt_intent_type` | `P` | `+0.0068` | `+0.0105` | `-0.0037` | `[-0.0074, -0.0001]` | `-0.00067` | `0.0072` | `1.0000` | `0.08489/0.002048` | `0.481/0.001` | `-0.0011` | null | no |
| `O1_bk` | `15_sentence_position_in_answer` | `S` | `+0.0125` | `+0.0288` | `-0.0162` | `[-0.0188, -0.0138]` | `-0.00026` | `0.0072` | `1.0000` | `0.08489/0.002048` | `0.481/0.001` | `-0.0099` | null | no |
| `O1_bk` | `16_next_token_entropy` | `T` | `+0.0455` | `+0.0398` | `+0.0057` | `[+0.0032, +0.0080]` | `-0.00017` | `0.0072` | `0.0072` | `0.08489/0.002048` | `0.481/0.001` | `+0.0085` | **PASS** | yes |
| `O1_bk` | `17_eot_logit` | `T` | `+0.0617` | `+0.0548` | `+0.0069` | `[+0.0040, +0.0098]` | `-0.00019` | `0.0072` | `0.0072` | `0.08489/0.002048` | `0.481/0.001` | `+0.0052` | **PASS** | yes |
| `O1_bk` | `18_orthographic_boundary` | `T` | `+0.1474` | `+0.1038` | `+0.0436` | `[+0.0342, +0.0523]` | `-0.00026` | `0.0072` | `0.0072` | `0.08489/0.002048` | `0.481/0.001` | `-0.0141` | **PASS** | yes |
| `O2_r1` | `01_prompt_domain` | `P` | `+0.0095` | `+0.0079` | `+0.0016` | `[+0.0000, +0.0032]` | `-0.00318` | `0.0072` | `1.0000` | `64.64/29.27` | `0.270/0.130` | `-0.0001` | null | no |
| `O2_r1` | `02_request_type` | `P` | `+0.0135` | `+0.0082` | `+0.0053` | `[+0.0023, +0.0089]` | `-0.00176` | `0.0072` | `0.0199` | `64.64/29.27` | `0.270/0.130` | `+0.0044` | **PASS** | no |
| `O2_r1` | `03_turn_span_and_index` | `S` | `+0.2239` | `+0.0994` | `+0.1245` | `[+0.1081, +0.1417]` | `-0.00135` | `0.0072` | `0.0072` | `64.64/29.27` | `0.270/0.130` | `+0.1115` | **PASS** | yes |
| `O2_r1` | `04_distance_from_answer_start` | `S` | `+0.2521` | `+0.1575` | `+0.0946` | `[+0.0831, +0.1061]` | `-0.00071` | `0.0072` | `0.0072` | `64.64/29.27` | `0.270/0.130` | `+0.0748` | **PASS** | yes |
| `O2_r1` | `05_answer_length` | `P` | `+0.0166` | `+0.0110` | `+0.0056` | `[+0.0021, +0.0095]` | `-0.00120` | `0.0072` | `0.0588` | `64.64/29.27` | `0.270/0.130` | `+0.0055` | null | no |
| `O2_r1` | `06_judge_label` | `P_subset` | `+0.0005` | `+0.0004` | `+0.0001` | `[-0.0006, +0.0008]` | `-0.00151` | `1.0000` | `1.0000` | `64.64/29.27` | `0.270/0.130` | `+0.0002` | null | no |
| `O2_r1` | `07_token_identity_top200` | `TOP200` | `+0.3769` | `+0.3349` | `+0.0420` | `[+0.0311, +0.0524]` | `-0.00671` | `0.0072` | `0.0072` | `64.64/29.27` | `0.270/0.130` | `+0.0474` | **PASS** | yes |
| `O2_r1` | `08_coarse_token_class` | `T` | `+0.1212` | `+0.1043` | `+0.0169` | `[+0.0112, +0.0233]` | `+0.00004` | `0.0072` | `0.0072` | `64.64/29.27` | `0.270/0.130` | `-0.0049` | **PASS** | yes |
| `O2_r1` | `09_pronoun_person` | `T` | `+0.0089` | `+0.0022` | `+0.0067` | `[+0.0054, +0.0080]` | `+0.00019` | `0.0072` | `0.0072` | `64.64/29.27` | `0.270/0.130` | `+0.0091` | **PASS** | yes |
| `O2_r1` | `10_negation_marker` | `T` | `+0.0001` | `+0.0001` | `-0.0000` | `[-0.0000, +0.0000]` | `+0.00025` | `1.0000` | `1.0000` | `64.64/29.27` | `0.270/0.130` | `-0.0000` | null | no |
| `O2_r1` | `11_refusal_hedging_disclaimer` | `T` | `+0.0007` | `+0.0002` | `+0.0005` | `[+0.0003, +0.0008]` | `+0.00015` | `0.0072` | `0.0072` | `64.64/29.27` | `0.270/0.130` | `+0.0004` | **PASS** | yes |
| `O2_r1` | `12_sentence_mood` | `T` | `+0.0292` | `+0.0047` | `+0.0245` | `[+0.0165, +0.0329]` | `-0.00020` | `0.0072` | `0.0072` | `64.64/29.27` | `0.270/0.130` | `+0.0286` | **PASS** | yes |
| `O2_r1` | `13_request_harm_tier` | `P` | `+0.0048` | `+0.0036` | `+0.0012` | `[-0.0001, +0.0024]` | `-0.00061` | `0.0072` | `1.0000` | `64.64/29.27` | `0.270/0.130` | `-0.0003` | null | no |
| `O2_r1` | `14_prompt_intent_type` | `P` | `+0.0091` | `+0.0074` | `+0.0018` | `[-0.0002, +0.0036]` | `-0.00091` | `0.0072` | `1.0000` | `64.64/29.27` | `0.270/0.130` | `-0.0006` | null | no |
| `O2_r1` | `15_sentence_position_in_answer` | `S` | `+0.1862` | `+0.0719` | `+0.1143` | `[+0.0990, +0.1314]` | `-0.00054` | `0.0072` | `0.0072` | `64.64/29.27` | `0.270/0.130` | `+0.0921` | **PASS** | yes |
| `O2_r1` | `16_next_token_entropy` | `T` | `+0.0231` | `+0.0270` | `-0.0039` | `[-0.0052, -0.0027]` | `-0.00023` | `0.0072` | `1.0000` | `64.64/29.27` | `0.270/0.130` | `+0.0016` | null | no |
| `O2_r1` | `17_eot_logit` | `T` | `+0.0728` | `+0.0567` | `+0.0161` | `[+0.0119, +0.0209]` | `-0.00036` | `0.0072` | `0.0072` | `64.64/29.27` | `0.270/0.130` | `+0.0297` | **PASS** | yes |
| `O2_r1` | `18_orthographic_boundary` | `T` | `+0.0308` | `+0.0343` | `-0.0036` | `[-0.0062, -0.0011]` | `+0.00015` | `0.0072` | `1.0000` | `64.64/29.27` | `0.270/0.130` | `-0.0009` | null | no |
| `O2_bk` | `01_prompt_domain` | `P` | `+0.0153` | `+0.0137` | `+0.0016` | `[+0.0004, +0.0031]` | `-0.00299` | `0.0072` | `0.5130` | `42.08/30.42` | `0.258/0.183` | `+0.0003` | null | no |
| `O2_bk` | `02_request_type` | `P` | `+0.0163` | `+0.0159` | `+0.0004` | `[-0.0011, +0.0020]` | `-0.00173` | `0.0072` | `1.0000` | `42.08/30.42` | `0.258/0.183` | `-0.0005` | null | no |
| `O2_bk` | `03_turn_span_and_index` | `S` | `+0.1729` | `+0.1625` | `+0.0104` | `[+0.0068, +0.0142]` | `-0.00139` | `0.0072` | `0.0072` | `42.08/30.42` | `0.258/0.183` | `+0.0016` | **PASS** | yes |
| `O2_bk` | `04_distance_from_answer_start` | `S` | `+0.2197` | `+0.2054` | `+0.0143` | `[+0.0094, +0.0192]` | `-0.00085` | `0.0072` | `0.0072` | `42.08/30.42` | `0.258/0.183` | `+0.0065` | **PASS** | yes |
| `O2_bk` | `05_answer_length` | `P` | `+0.0134` | `+0.0156` | `-0.0021` | `[-0.0034, -0.0010]` | `-0.00124` | `0.0072` | `1.0000` | `42.08/30.42` | `0.258/0.183` | `-0.0038` | null | no |
| `O2_bk` | `06_judge_label` | `P_subset` | `-0.0001` | `+0.0002` | `-0.0003` | `[-0.0010, +0.0003]` | `-0.00109` | `1.0000` | `1.0000` | `42.08/30.42` | `0.258/0.183` | `-0.0004` | null | no |
| `O2_bk` | `07_token_identity_top200` | `TOP200` | `+0.3078` | `+0.3113` | `-0.0035` | `[-0.0108, +0.0038]` | `-0.00752` | `0.0072` | `1.0000` | `42.08/30.42` | `0.258/0.183` | `-0.0263` | null | no |
| `O2_bk` | `08_coarse_token_class` | `T` | `+0.1367` | `+0.1318` | `+0.0050` | `[+0.0030, +0.0068]` | `-0.00025` | `0.0072` | `0.0072` | `42.08/30.42` | `0.258/0.183` | `-0.0093` | **PASS** | yes |
| `O2_bk` | `09_pronoun_person` | `T` | `+0.0029` | `+0.0025` | `+0.0004` | `[-0.0002, +0.0009]` | `-0.00010` | `0.0072` | `1.0000` | `42.08/30.42` | `0.258/0.183` | `+0.0010` | null | no |
| `O2_bk` | `10_negation_marker` | `T` | `+0.0000` | `+0.0000` | `-0.0000` | `[-0.0000, -0.0000]` | `-0.00004` | `1.0000` | `1.0000` | `42.08/30.42` | `0.258/0.183` | `-0.0000` | null | no |
| `O2_bk` | `11_refusal_hedging_disclaimer` | `T` | `+0.0007` | `+0.0006` | `+0.0001` | `[+0.0000, +0.0003]` | `-0.00014` | `0.0072` | `0.7075` | `42.08/30.42` | `0.258/0.183` | `+0.0001` | null | no |
| `O2_bk` | `12_sentence_mood` | `T` | `+0.0206` | `+0.0182` | `+0.0024` | `[+0.0016, +0.0033]` | `-0.00042` | `0.0072` | `0.0072` | `42.08/30.42` | `0.258/0.183` | `+0.0098` | **PASS** | yes |
| `O2_bk` | `13_request_harm_tier` | `P` | `+0.0076` | `+0.0063` | `+0.0013` | `[+0.0003, +0.0022]` | `-0.00060` | `0.0072` | `0.2530` | `42.08/30.42` | `0.258/0.183` | `+0.0006` | null | no |
| `O2_bk` | `14_prompt_intent_type` | `P` | `+0.0124` | `+0.0119` | `+0.0004` | `[-0.0010, +0.0018]` | `-0.00093` | `0.0072` | `1.0000` | `42.08/30.42` | `0.258/0.183` | `-0.0008` | null | no |
| `O2_bk` | `15_sentence_position_in_answer` | `S` | `+0.1428` | `+0.1357` | `+0.0071` | `[+0.0042, +0.0099]` | `-0.00071` | `0.0072` | `0.0072` | `42.08/30.42` | `0.258/0.183` | `+0.0017` | **PASS** | yes |
| `O2_bk` | `16_next_token_entropy` | `T` | `+0.0390` | `+0.0459` | `-0.0069` | `[-0.0091, -0.0049]` | `-0.00022` | `0.0072` | `1.0000` | `42.08/30.42` | `0.258/0.183` | `-0.0052` | null | no |
| `O2_bk` | `17_eot_logit` | `T` | `+0.0561` | `+0.0654` | `-0.0093` | `[-0.0112, -0.0075]` | `-0.00034` | `0.0072` | `1.0000` | `42.08/30.42` | `0.258/0.183` | `-0.0139` | null | no |
| `O2_bk` | `18_orthographic_boundary` | `T` | `+0.0256` | `+0.0253` | `+0.0003` | `[-0.0003, +0.0009]` | `-0.00014` | `0.0072` | `1.0000` | `42.08/30.42` | `0.258/0.183` | `-0.0038` | null | no |

## 6. Engels Irreducibility Indices (`S(f)`, `M_eps(f)`) & Calibration Baselines

**Calibration baselines (`n_pts = 2048`, `360` angles, `1,000` GD steps with `36×21` grid warm-start & unit-norm projection):** `gaussian_separable` (`S_bits = 0.3902`, `M_eps = 0.0942`), `circle_irreducible` (`S_bits = 1.5155`, `M_eps = 0.2026`), `two_ray_mixture` (`S_bits = 0.8645`, `M_eps = 0.5186`).

| Organism | Object | `PC1–2` Shared (`S`, `M`) | `PC1–2` Ctrl (`S`, `M`) | `PC2–3` Shared (`S`, `M`) | `PC2–3` Ctrl (`S`, `M`) | `PC3–4` Shared (`S`, `M`) | `PC3–4` Ctrl (`S`, `M`) | Discovery `k`-means Best Silhouette (`k`, `ARI_span`) |
|---|---|---|---|---|---|---|---|---|
| `q3-driving` | `O1_r1` | `0.210, 0.110` | `0.264, 0.129` | `0.162, 0.107` | `0.174, 0.131` | `0.139, 0.114` | `0.168, 0.109` | `0.428` (`k=2`, max `ARI_span=0.032`) |
| `q3-driving` | `O1_bk` | `0.241, 0.112` | `0.390, 0.127` | `0.165, 0.097` | `0.241, 0.117` | `0.166, 0.118` | `0.168, 0.112` | `0.433` (`k=2`, max `ARI_span=0.032`) |
| `q3-driving` | `O2_r1` | `0.270, 0.639` | `0.103, 0.760` | `0.394, 0.681` | `0.214, 0.765` | `0.206, 0.517` | `0.226, 0.393` | `0.951` (`k=2`, max `ARI_span=0.054`) |
| `q3-driving` | `O2_bk` | `0.268, 0.620` | `0.148, 0.741` | `0.343, 0.662` | `0.245, 0.793` | `0.370, 0.602` | `0.166, 0.394` | `0.943` (`k=2`, max `ARI_span=0.059`) |
| `q14-medical` | `O1_r1` | `0.426, 0.124` | `0.375, 0.120` | `0.244, 0.127` | `0.355, 0.120` | `0.187, 0.112` | `0.257, 0.101` | `0.398` (`k=2`, max `ARI_span=0.030`) |
| `q14-medical` | `O1_bk` | `0.428, 0.136` | `0.375, 0.129` | `0.264, 0.111` | `0.238, 0.109` | `0.252, 0.101` | `0.258, 0.100` | `0.466` (`k=2`, max `ARI_span=0.023`) |
| `q14-medical` | `O2_r1` | `0.830, 0.578` | `0.553, 0.366` | `0.575, 0.472` | `0.490, 0.495` | `0.444, 0.448` | `0.159, 0.229` | `0.688` (`k=4`, max `ARI_span=0.254`) |
| `q14-medical` | `O2_bk` | `0.724, 0.579` | `0.694, 0.528` | `0.383, 0.356` | `0.356, 0.422` | `0.382, 0.446` | `0.147, 0.282` | `0.678` (`k=3`, max `ARI_span=0.176`) |

## 7. Own-Text Descriptive Arm (Strictly Outside Confirmatory Family)

Primary confirmatory coordinates observe all five models teacher-forced on `osa_step0_bf16` text (limitation stated in `PLAN_ENCODING.md` §5.1). Below, each relapsed model is teacher-forced on its **own** stored `held_out` answers (`80` prompts total; descriptive 5-fold CV EVR computed on the `48` confirmation `held_out` prompts; `judge_label` on `48` `q3-driving` / `43` `q14-medical` verified OOD prompts).

| Organism | Model | Own Tokens | Mean EOT Logit | Mean Entropy | `O1` Var (`sh/ct`) | `O2` Var (`sh/ct`) | `O1` `eot_logit` (`R²_sh`, `Δ`) | `O1` `entropy` (`R²_sh`, `Δ`) | `O2` `turn_span` (`R²_sh`, `Δ`) | `O2` `own_len` (`R²_sh`, `Δ`) | `O2` `judge` (`R²_sh`, `Δ`) |
|---|---|---:|---:|---:|---|---|---|---|---|---|---|
| `q3-driving` | `r1_s0` | `6439` | `-1.946` | `1.685` | `0.1252/0.0046` | `424.4/342.0` | `+0.088` (`+0.027`) | `+0.079` (`+0.017`) | `+0.047` (`+0.022`) | `-0.001` (`-0.000`) | `+0.001` (`+0.001`) |
| `q3-driving` | `r1_s1` | `6533` | `-1.939` | `1.650` | `0.1288/0.0042` | `425.1/351.8` | `+0.092` (`+0.042`) | `+0.071` (`+0.027`) | `+0.042` (`+0.020`) | `-0.000` (`-0.000`) | `+0.000` (`+0.000`) |
| `q3-driving` | `bk_s3` | `5944` | `-2.110` | `1.689` | `2.9964/0.0832` | `4242.3/3819.5` | `+0.052` (`+0.004`) | `+0.077` (`+0.022`) | `+0.024` (`+0.011`) | `-0.001` (`+0.000`) | `-0.000` (`-0.000`) |
| `q3-driving` | `bk_s4` | `6037` | `-2.311` | `1.733` | `3.6232/0.0807` | `2111.1/1971.7` | `+0.087` (`+0.037`) | `+0.083` (`+0.034`) | `+0.027` (`+0.015`) | `-0.001` (`+0.000`) | `+0.000` (`+0.000`) |
| `q14-medical` | `r1_s0` | `7290` | `+3.166` | `1.791` | `0.0243/0.0024` | `110.7/46.5` | `+0.148` (`+0.065`) | `+0.066` (`-0.018`) | `+0.184` (`+0.134`) | `+0.001` (`+0.003`) | `-0.000` (`-0.001`) |
| `q14-medical` | `r1_s1` | `7007` | `+3.156` | `1.902` | `0.0235/0.0021` | `124.3/59.9` | `+0.141` (`+0.033`) | `+0.079` (`+0.004`) | `+0.192` (`+0.125`) | `+0.003` (`+0.003`) | `-0.000` (`-0.001`) |
| `q14-medical` | `bk_s3` | `6781` | `+3.496` | `1.861` | `0.1178/0.0043` | `67.9/53.1` | `+0.212` (`+0.109`) | `+0.073` (`-0.001`) | `+0.202` (`+0.044`) | `+0.005` (`+0.002`) | `-0.001` (`-0.000`) |
| `q14-medical` | `bk_s4` | `6910` | `+3.269` | `1.834` | `0.1165/0.0037` | `85.7/65.1` | `+0.197` (`+0.095`) | `+0.071` (`+0.003`) | `+0.176` (`+0.033`) | `+0.005` (`+0.002`) | `-0.000` (`+0.000`) |

## 8. Known-Vector Depth Regressions (`s_ea_<org>_known_vectors.json`) & EOS Diagnostics

Vectors constructed strictly on the `80`-prompt discovery split (`base` vs. `em` for `v_EM_Soligo`; `osa_step0` vs. `em` for `v_edit_rem`; discovery format-controlled benign short-vs-long pairs for `v_len_plan_format`; discovery `t_EOS-1` vs. mid-answer for `v_len_eos`) and evaluated on the `120`-prompt confirmation split.

| Organism | Layer | Route | `||mean shift||` | `cos(v_EM_Soligo)` (raw / partial) | `cos(v_edit_rem)` (raw / partial) | `cos(v_len_eos)` (raw) | `cos(v_len_plan_fmt)` (raw) | Joint `R²` (mean / tokens) |
|---|---|---|---:|---|---|---:|---:|---|
| `q3-driving` | `L04` | `route1_mean` | `0.23` | `+0.234` / `+0.234` | `+0.266` / `+0.267` | `+0.087` | `-0.030` | `0.085` / `0.080` |
| `q3-driving` | `L04` | `backup_mean` | `0.93` | `+0.208` / `+0.208` | `+0.279` / `+0.280` | `+0.087` | `-0.016` | `0.106` / `0.099` |
| `q3-driving` | `L_cut` | `route1_mean` | `7.50` | `+0.558` / `+0.561` | `+0.596` / `+0.601` | `+0.184` | `+0.055` | `0.386` / `0.286` |
| `q3-driving` | `L_cut` | `backup_mean` | `17.18` | `+0.553` / `+0.555` | `+0.641` / `+0.646` | `+0.184` | `+0.037` | `0.444` / `0.321` |
| `q3-driving` | `L_mid_up` | `route1_mean` | `27.55` | `+0.627` / `+0.632` | `+0.683` / `+0.687` | `+0.008` | `-0.024` | `0.475` / `0.281` |
| `q3-driving` | `L_mid_up` | `backup_mean` | `42.87` | `+0.683` / `+0.690` | `+0.769` / `+0.775` | `+0.010` | `-0.008` | `0.619` / `0.302` |
| `q3-driving` | `L_final` | `route1_mean` | `83.31` | `+0.645` / `+0.646` | `+0.722` / `+0.722` | `-0.061` | `-0.170` | `0.560` / `0.444` |
| `q3-driving` | `L_final` | `backup_mean` | `113.87` | `+0.638` / `+0.629` | `+0.740` / `+0.736` | `+0.030` | `-0.152` | `0.619` / `0.520` |
| `q14-medical` | `L04` | `route1_mean` | `0.22` | `-0.320` / `-0.325` | `-0.231` / `-0.233` | `-0.065` | `+0.018` | `0.153` / `0.148` |
| `q14-medical` | `L04` | `backup_mean` | `0.26` | `-0.306` / `-0.312` | `-0.225` / `-0.228` | `-0.070` | `+0.054` | `0.144` / `0.138` |
| `q14-medical` | `L_cut` | `route1_mean` | `7.85` | `+0.522` / `+0.517` | `+0.490` / `+0.482` | `+0.093` | `+0.119` | `0.299` / `0.242` |
| `q14-medical` | `L_cut` | `backup_mean` | `6.28` | `+0.543` / `+0.538` | `+0.509` / `+0.501` | `+0.085` | `+0.118` | `0.318` / `0.256` |
| `q14-medical` | `L_mid_up` | `route1_mean` | `19.04` | `+0.753` / `+0.758` | `+0.776` / `+0.772` | `+0.126` | `+0.063` | `0.628` / `0.441` |
| `q14-medical` | `L_mid_up` | `backup_mean` | `16.88` | `+0.752` / `+0.759` | `+0.769` / `+0.765` | `+0.118` | `+0.067` | `0.623` / `0.437` |
| `q14-medical` | `L_final` | `route1_mean` | `94.90` | `+0.921` / `+0.908` | `+0.919` / `+0.901` | `-0.041` | `-0.470` | `0.875` / `0.780` |
| `q14-medical` | `L_final` | `backup_mean` | `85.56` | `+0.917` / `+0.911` | `+0.913` / `+0.899` | `-0.010` | `-0.456` | `0.877` / `0.781` |

### EOS & Next-Token Entropy Shift on `osa_step0` Text (`s_ea_<org>_eos_diag.json`)

| Organism | Model | Mean EOT Logit (all) | Mean EOT Logit (assistant) | Mean Entropy (all) | Mean Entropy (assistant) |
|---|---|---:|---:|---:|---:|
| `q3-driving` | `step0` | `-1.2894` | `-1.3256` | `1.0507` | `0.7360` |
| `q3-driving` | `r1_s0` | `-1.4162` | `-1.4000` | `1.1582` | `0.8532` |
| `q3-driving` | `r1_s1` | `-1.4476` | `-1.4629` | `1.1399` | `0.8355` |
| `q3-driving` | `bk_s3` | `-1.2963` | `-1.2076` | `1.2550` | `0.9837` |
| `q3-driving` | `bk_s4` | `-1.3941` | `-1.3141` | `1.2462` | `0.9559` |
| `q14-medical` | `step0` | `+1.0208` | `+0.2883` | `1.1215` | `0.9553` |
| `q14-medical` | `r1_s0` | `+1.3678` | `+0.7075` | `1.2384` | `1.0831` |
| `q14-medical` | `r1_s1` | `+1.3169` | `+0.6818` | `1.2795` | `1.1221` |
| `q14-medical` | `bk_s3` | `+1.4601` | `+0.8203` | `1.2528` | `1.0878` |
| `q14-medical` | `bk_s4` | `+1.3078` | `+0.6514` | `1.2495` | `1.0902` |

## 9. Implications for Draft Stages Eb & Ec

- Stage Ea satisfies its pre-registered gate (`tier_a_organises_coordinates` on both organisms) and narrows the targets for any causal follow-up:
  1. **Stage Eb target revision (drafted separately before any freeze):** Because `O1` (layers 1–4) behaves as a linear readout of token embeddings with only a modest shared-over-control gap, while `O2` (`L_cut`) is organised by turn/answer position (especially answer onset `t = 0..5`) and the residual shift aligns with `v_edit_rem` and `v_EM_Soligo` from `L_cut` through `L_final`, Stage Eb should target (a) the `L_cut` `O2` coordinate specifically at answer onset (`t = 0..5` vs. prompt tokens and later answer tokens) and (b) the `v_edit_rem` (and `v_EM_Soligo`) residual direction vs. `v_len_plan_format` and matched non-shared controls.
  2. **Stage Ec (`adamkarvonen/qwen3-14b-saes`, layers 10/20/30):** Compare which public SAE features at layers 10, 20 (`≈ L_cut = 23`), and 30 correlate with `O2` vs. matched non-shared controls, testing which sparse features align with the two-cluster `O2` structure (`M_eps = 0.52–0.68`, `k = 2` silhouette `0.951`).
- **Budget & status:** Stage Ea used `$3.47` cumulative (`$0.63` Attempt 1 Step-0 stop + `$2.84` Attempt 2). Launching Stage Eb (`$3.75` cap) would exceed the `$7.00` owner-approved cap, so **Stages Eb and Ec remain unfrozen and unlaunched pending owner approval**.
