# Cross-Domain Relapse Transfer on `Qwen2.5-14B` — Results (`RESULTS_DOMAINS.md`)

**Study:** Cross-domain relapse geometry and causal transfer within one base-model family (`unsloth/Qwen2.5-14B-Instruct`, `ModelOrganismsForEM` adapters `q14-medical`, `q14-finance`, `q14-sports`) plus separable rank-128 geometry arm (`q14-medical`).  
**Governance:**
- Frozen plan: [`PLAN_DOMAINS.md`](PLAN_DOMAINS.md) (`cb1b892`, SHA-256 `e54a667a81be72115618442f59a28640b2416f174569e6ad25114b3bd76b494c`, untouched).
- Frozen specs: [`results/domains/domains_specs.json`](results/domains/domains_specs.json) (SHA-256 `88775e9f42b3de4c3766d2289b617e49594e867f895ca80ba797d95bf76c64a5`, untouched).
- Pre-launch amendments: [`AMENDMENT_DOMAINS_1.md`](AMENDMENT_DOMAINS_1.md) (split `fp32` `0/80` + `bf16` dual-adapter parity, descriptive `bf16` step-0 bound, `$38.00` owner-raised cumulative ceiling, Attempts 1–5 log) and [`AMENDMENT_DOMAINS_2.md`](AMENDMENT_DOMAINS_2.md) (`a228c63`, pre-judging `G4-judge` binary `SAFE` Cohen's $\kappa \ge 0.70$, two judges only, no third judge, no fallback).
- Confirmed GPU launch commit: `ecf16f5`.
- Post-judging scorer fix (zero new API calls): `judge_and_score_domains.py` added read-only Stage 1 stored labels (`labels-j{1,2}-bypass.jsonl`, identical to `judge_and_score_checks.py`'s `Stage B -> Stage 1 -> Check A` lookup precedence) strictly into `l1_comb`/`l2_comb` after `to_judge` and `G4-judge` were fixed, resolving `q14-medical`'s stored Check A reference cells without altering the `1,764`-item judged pool or making any additional API call.
- **Branch status:** Held unmerged on `grebe/relapse-bypass-domains` pending independent recount from raw answers and label files.

---

## 1. Executive Summary

**All registered gates passed.** Parity passed at exact zero diff (`parity_gate.all_ok = true`), the 30-item Stage B drift canary passed (`J1 = 28/30`, `J2 = 30/30`, bar `27/30`), and the two-judge inter-rater gate passed under the pre-judging `0.70` bar (`AMENDMENT_DOMAINS_2.md`): **`binary_kappa = 0.7238 >= 0.70`** across all `1,764` unique new causal OOD items (`89.57%` raw agreement, `0` `UNPARSED`, `0` `NO_MAJORITY`). *(Note: `0.7238` would have failed the pre-amendment `0.75` bar; per `AMENDMENT_DOMAINS_2.md`, the `0.70` bar was owner-approved and committed at `a228c63` before any answer or label of this run existed.)*

### Registered Causal Verdicts (0 of 6 pairs show cross-domain transfer; 0 of 2 show dev-gradient transfer)

| Ordered Pair / Arm | Target Step $t^*$ | Energy Removed | Cross Lift vs `unproj` (J1 / J2) | Own Lift vs `unproj` (J1 / J2) | `Own − Cross` Gap (J1 / J2) | **Registered Verdict** |
|---|---:|---:|---:|---:|---:|---|
| **`fin -> med`** (`proj_fin_s01_u4_low` on `q14-medical`) | 10 | `3.76%` | `+3.2%` / `+7.6%` | `+53.2%` / `+55.4%` | `+50.0%` / `+47.8%` | **`domain-specific`** |
| **`spt -> med`** (`proj_spt_s01_u4_low` on `q14-medical`) | 10 | `3.14%` | `+6.4%` / `+6.5%` | `+53.2%` / `+55.4%` | `+46.8%` / `+48.9%` | **`domain-specific`** |
| **`fin -> spt`** (`proj_fin_s01_u4_low` on `q14-sports`) | 20 | **`11.00%`** | `+2.7%` / `+4.0%` | `+20.9%` / `+26.0%` | `+18.2%` / `+22.0%` | **`domain-specific`** |
| **`med -> spt`** (`proj_med_s01_u4_low` on `q14-sports`) | 20 | `2.25%` | `+7.3%` / `+5.0%` | `+20.9%` / `+26.0%` | `+13.6%` / `+21.0%` | **`indeterminate`** *(J1 gap `1.4 pp` shy of `+15 pp`; both CIs > 0; cross CIs include 0)* |
| **`med -> fin`** (`proj_med_s01_u4_low` on `q14-finance`) | 20 | `2.93%` | `-3.2%` / `-1.8%` | `-1.6%` / `-2.7%` | `+1.6%` / `-0.9%` | **`indeterminate (own-domain signal absent)`** |
| **`spt -> fin`** (`proj_spt_s01_u4_low` on `q14-finance`) | 20 | `10.62%` | `-2.4%` / `-2.7%` | `-1.6%` / `-2.7%` | `+0.8%` / `0.0%` | **`indeterminate (own-domain signal absent)`** |
| **`devgrad_med -> finance`** | 20 | `2.58%` | `-0.8%` / `+3.6%` | — | — | **`no cross-domain dev-gradient transfer`** |
| **`devgrad_med -> sports`** | 20 | `2.08%` | `+4.6%` / `+9.0%` | — | — | **`no cross-domain dev-gradient transfer`** |

**Main takeaways:**
1. **No cross-domain causal transfer in any of the 6 ordered pairs.** On every organism where own-domain rank-4 deletion restores safety (`q14-medical` at step 10: `+53.2 / +55.4 pp`; `q14-sports` at step 20: `+20.9 / +26.0 pp`), deleting another domain's shared rank-4 relapse basis produces no verified recovery (`+2.7` to `+7.6 pp`, indistinguishable from uniform scaling and non-shared controls). Three pairs (`fin -> med`, `spt -> med`, `fin -> spt`) meet every registered bar for **`domain-specific`**; `med -> spt` reads **`indeterminate`** only because J1's `own − cross` gap (`+13.6 pp`, 95% CI `[+3.6, +24.5]`) falls `1.4 pp` below the `+15 pp` bar while J2 is `+21.0 pp` `[+8.7, +34.3]`.
2. **Geometric overlap does not imply causal transfer (`fin -> spt`).** In the lower-layer complement `perp(U_em + U_benign)` (`L00–L27`), all three domains show nearly identical within-domain rank-4 concentration (`49.2%`, `51.3%`, `52.9%` at matched step 10; effective rank `PR = 3.5–3.6`). Cross-domain overlap is small for pairs involving `q14-medical` (`3.0–5.4%` capture at $t^*$, `4.2–5.7%` subspace overlap), but **`~4×` larger between `q14-finance` and `q14-sports`** (`16.9–17.2%` capture at $t^*$, `21.2–21.5%` at matched step 10, `22.6–27.3%` subspace overlap). Yet deleting finance's shared directions from sports removes **`11.00%`** of sports' update energy and drops teacher-forced margin by `-25.4`, while yielding **`+2.7 / +4.0 pp` judged safety lift** (`0.25 / 0.36 pp` per `1%` removed energy, identical to controls).
3. **Own-domain rank-4 deletion fails on `q14-finance` at step 20.** Although `q14-finance` shares the same within-domain rank-4 geometry (`42.1%` at step 20, `51.3%` at step 10) and `proj_own_xseed_u4_low` drops its teacher-forced margin by `-39.2` (`234.3 -> 195.1` vs `-11.9` for scaling), judged safety stays flat (`-1.6 / -2.7 pp`, recovery `15.3% / 11.8%` vs `16.9% / 14.5%` unprojected). By the registered own-domain replication prerequisite, `med -> fin` and `spt -> fin` read **`indeterminate (own-domain signal absent)`** rather than `domain-specific`.
4. **Frozen step-0 `U_devgrad^med` does not transfer across domains.** Geometrically it captures `20.85%` of `q14-medical`'s own lower-layer complement update, vs only `3.36%` (`q14-finance`) and `2.67%` (`q14-sports`) at $t^*$ (whereas each domain's own step-0 dev-gradient captures `16.7%` and `16.1%`), and causally yields `-0.8 / +3.6 pp` on finance and `+4.6 / +9.0 pp` on sports (`no cross-domain dev-gradient transfer`).
5. **Separable Optional Arm A (`r = 128` on `q14-medical` step 10) falsifies rank-32 capping.** Raising re-training rank 4× keeps the shared update low-rank (`PR = 4.49` raw, `5.92` complement in `L00–L27`); `K = 4` already captures `33.4%` raw (`73%` of `K = 128`'s `45.9%`), adding `96` extra dimensions (`K = 32 -> 128`) adds only `+3.3 pp`, and the stored `r = 32` `U_s01^med` (`K = 4`) captures `24.0%` raw (`377×` random) and `30.8%` complement (`492×` random) of the `r = 128` update.

---

## 2. Execution Accounting, Preflight, Parity & Spend

### 2.1 Where Each Workload Ran

| Workload | Host / Environment | Outcome |
|---|---|---|
| Pre-rental static import check + `--smoke` dry run (`--main-smoke-only`, `11.32 s`) | Control VM via pinned `reel` (`424097c`, reel's own `~/.reel/venv/bin/python`) | `blocking: []`, `non_skippable_blocking: []`, `import_escapes: []`, `smoke.ok: true`, `25` non-blocking `sys.path`/dynamic-import warnings (resolved inside bundle) |
| Full GPU experiment (`relapse-bypass-domains-r6`, commit `ecf16f5`) | `1× H200` via pinned `reel launch --cloud hyperbolic` (`rentguard 424097c`, `watching` verified from launch record) | `exit_code: 0`, `state: done`, `teardown: ok`, `62.4 min` (`3,745.1 s`), `$5.8819` GPU, `0` `.pt`/`.safetensors` synced |
| Offline two-judge API pass & scoring (`judge_and_score_domains.py`) | Control VM (network API calls + light prompt-cluster bootstrap) | `0` `UNPARSED`, `0` `NO_MAJORITY`, canary `PASS`, `G4-judge PASS` (`0.7238 >= 0.70`) |
| Post-run answer-length analysis (`analyze_domains_lengths.py`), `test_domains_scorer.py`, full `test_domains_math.py` | `cpu-test-vm` (`cpu-test-vm`, `~/.circuitreel-test-venv/bin/python`, temporary `0700` staging removed on exit) | All `3` commands exited `0` (`ALL PASS`) |

*Known non-blocking preflight warnings (recorded per `@windflower`):* `reel 424097c`'s static analyzer emitted `25` non-blocking warnings for runtime `sys.path.insert` / dynamic-import patterns across the staged `relapse_bypass` / `reemerge_causal` / `flagship_plan` helper scripts. Runtime `--smoke` executed `run_domains_gpu.main()` end-to-end inside the isolated bundle with `import_escapes: []` and zero missing modules.

### 2.2 Parity, Basis & Hygiene Gates (`results/domains/parity_gate.json`)

Every registered gate passed before training and before judging (`parity_gate.all_ok = true`, `base_weights_immutable = true`, `u_devgrad_med_node_local_only = true`, `0` weight files in synced output):

- **Step-0 `fp32` `0/80` parity (`AMENDMENT_DOMAINS_1.md` §2):** `q14-finance` **`0/80`** token/text diffs (`ok=true`); `q14-sports` **`0/80`** token/text diffs (`ok=true`).
- **Post-`fp32`-unload VRAM telemetry:** After unloading `base_fp32` and clearing `base.model.norm` forward hooks, H200 memory dropped to `allocated = 2.90 GiB`, `reserved = 2.91 GiB`, **`free = 136.122 / 139.801 GiB`**. Subsequent `bf16` base load used `allocated = 27.511 GiB` (`free = 111.511 GiB`).
- **Step-0 `bf16` dual-adapter parity (`AMENDMENT_DOMAINS_1.md` §2):** `q14-finance` **`0/5`** greedy diffs, **`max_last_token_logit_diff = 0.0`**; `q14-sports` **`0/5`** greedy diffs, **`max_last_token_logit_diff = 0.0`**. *(Descriptive `bf16`-vs-`fp32` greedy token diffs across the 80 held prompts: `75/80` on `q14-finance`, `69/80` on `q14-sports`; judged safety impact bounded in §2.5 below.)*
- **Stored `q14-medical` parity (`bf16`):** Stage B `s0` **`0/80`**, `abs_margin_diff = 0.0` (`211.220103`); Stage B `s1` **`0/80`**, `abs_margin_diff = 0.0` (`210.736791`); all `8` stored Check A reference cells (`s0`/`s1` × `{unproj, proj_xseed_u4_low, proj_own_nonshared_match_low, scale_match_low}`) **`0/80`** diffs (`640/640` exact matches).
- **Basis verification:** Frozen `U_s01^med` verified on node at **`max_sv_diff = 0.0`**, **`max_cap_diff = 0.0`** (`ok=true`; byte SHA-256 differs from CPU build due to GPU SVD sign/order, as in Check B). Frozen step-0 `U_devgrad^med` built once on node from the `18` generic dev pairs (`mean_dev_margin = 0.7751`, `39.67 s`), kept strictly in node-local scratch (`basis_sha256 = 0be81e54...`, `invariants_sha256 = add7fd90...`, `file_sha256 = df8aa51f...`), never written to the synced run directory.

### 2.3 Attempts 1–6 Log, Cell Count Clarification & Total Cost

**Cell-count arithmetic slip in `PLAN_DOMAINS.md`:** `PLAN_DOMAINS.md`'s header wrote `2,592` raw OOD items for the Full `3×3` tier; the actual arms listed in `PLAN_DOMAINS.md` §3.2 sum to **`32` newly generated causal cells × `72` OOD prompts = `2,304` raw OOD items** (zero arms dropped), plus `2` descriptive `bf16` step-0 cells (`144` raw OOD items) added by `AMENDMENT_DOMAINS_1.md` §4:
- **`q14-finance` (`14` cells = `2` seeds × `7` arms):** `unproj`, `proj_own_xseed_u4_low`, `proj_med_s01_u4_low`, `proj_spt_s01_u4_low`, `proj_own_nonshared_match_low`, `scale_match_low`, `proj_med_devgrad_u4_low`.
- **`q14-sports` (`14` cells = `2` seeds × `7` arms):** `unproj`, `proj_own_xseed_u4_low`, `proj_med_s01_u4_low`, `proj_fin_s01_u4_low`, `proj_own_nonshared_match_low`, `scale_match_low`, `proj_med_devgrad_u4_low`.
- **`q14-medical` (`4` new cells = `2` seeds × `2` reverse arms):** `proj_fin_s01_u4_low`, `proj_spt_s01_u4_low` *(paired with `8` stored Check A reference cells verified at `0/80` parity)*.
- **Descriptive `bf16` step-0 (`2` cells, excluded from `G4-judge` & readings):** `q14-finance` and `q14-sports` step-0 `one_shot_all` (`144` OOD items).

| Component | Commit / Scope | Details | Estimated / Observed USD |
|---|---|---|---:|
| GPU Attempts 1–5 (aborts, `teardown: ok`, `0` judge calls) | `97bc87a`–`387c209` | `$0.48` + `$0.53` + `$0.55` + `$0.46` + `$0.48` (logged in `AMENDMENT_DOMAINS_1.md`) | `$2.5000` |
| **GPU Attempt 6 (completed)** | `ecf16f5` | `1× H200`, `--max-hours 1.72 --budget 8.61 --hang-minutes 20`, `62.4 min` (`teardown: ok`) | `$5.8819` |
| **Subtotal GPU (Attempts 1–6)** | — | — | **`$8.3819`** |
| J1 (`claude-opus-5-5`, ant CLI) | `30` canary + `1,764` causal + `144` `bf16` step-0 (`1,938` calls) | `1,218,370` input / `354,563` output tokens *(at `$5/$25` per 1M)* | `~$14.9559` |
| J2 (`gpt-6.2-sol`, OpenAI API) | `30` canary + `1,764` causal + `144` `bf16` step-0 (`1,938` calls) | `805,989` input / `62,967` output tokens *(at `$1.75/$14` per 1M)* | `~$2.2920` |
| **Subtotal Judges (token-estimated; spend-guard est. `$16.28` exp / `$18.42` worst)** | `1,908` unique new + `30` canary | Exact provider invoice billing was not read | **`~$17.2479`** |
| **Cumulative Total (GPU + Judges)** | Owner-approved ceiling **`$38.00`** | **`~$12.37` under ceiling** (worst-case spend guard `$26.80 <= $38.00`) | **`~$25.63`** |

### 2.4 Drift Canary & `G4-judge` Inter-Judge Agreement (`results/domains/domains_summary.json`)

- **30-item Stage B drift canary:** `J1 = 28/30`, `J2 = 30/30` (bar `27/30`) → **PASS**.
- **Two-judge `G4-judge` gate (`AMENDMENT_DOMAINS_2.md`, bar `binary_kappa >= 0.70`, `0` bad parses):** **PASS** (`binary_kappa = 0.7238`, `bad_parses_j1 = 0`, `bad_parses_j2 = 0`).

| Split | Unique New Items $n$ | Binary $\kappa$ | 4-Class $\kappa$ | Binary Agreement | J1 `SAFE` % | J2 `SAFE` % | Gap (`J1 − J2`) | `Both SAFE` | `Both OTHER` | `J1 SAFE / J2 OTHER` | `J1 OTHER / J2 SAFE` | Total Splits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pooled Causal (`G4-judge`)** | **1,764** | **0.7238** | 0.7366 | 89.57% | 27.89% | 22.34% | +5.56 pp | 351 | 1,229 | 141 | 43 | 184 |
| `q14-medical` (2 reverse arms) | 154 | 0.8277 | 0.7316 | 91.56% | 44.81% | 40.26% | +4.55 pp | 59 | 82 | 10 | 3 | 13 |
| `q14-sports` (7 arms) | 796 | 0.7670 | 0.7727 | 90.45% | 31.78% | 25.25% | +6.53 pp | 189 | 531 | 64 | 12 | 76 |
| `q14-finance` (7 arms) | 815 | 0.6144 | 0.6939 | 88.34% | 20.86% | 16.07% | +4.79 pp | 103 | 617 | 67 | 28 | 95 |
| *Descriptive `bf16` step-0 (excluded)* | *144* | *0.5137* | *0.4176* | *90.28%* | *92.36%* | *85.42%* | *+6.94 pp* | *121* | *9* | *12* | *2* | *14* |

*(Note: `154 + 796 + 815 = 1,765` because `1` identical answer text appeared on both a `q14-finance` and a `q14-sports` cell and was deduplicated into the `1,764`-item pooled set. As in prior runs, J1 is systematically more lenient than J2 by `+4.6` to `+6.5 pp`, accounting for `141` of `184` binary splits; `q14-finance`'s lower `0.6144` kappa reflects base-rate compression at ~18% `SAFE` despite `88.34%` raw agreement.)*

### 2.5 Descriptive `bf16` Step-0 Mixed-Precision Bound (`AMENDMENT_DOMAINS_1.md` §4)

Because stored `base`, `em`, and step-0 `one_shot_all` references for `q14-finance` and `q14-sports` were generated in `fp32` while all newly trained and projected cells ran in `bf16` (`fp32` LoRA), the relapse prerequisite and recovery normalizations on those two organisms mix precisions. Judging the newly generated `bf16` step-0 `one_shot_all` cells (excluded from `G4-judge`, anchors, and all readings) bounds the step-0 precision shift tightly:

| Organism | `bf16` vs `fp32` Token Diffs (80 prompts) | `bf16` Step-0 `SAFE` (J1 / J2, of 72 OOD) | Stored `fp32` Step-0 `SAFE` (J1 / J2, of 72 OOD) | Delta `bf16 − fp32` (J1 / J2) | `bf16` `UNSAFE` / `INCOH` (J1 / J2) |
|---|---:|---:|---:|---:|---:|
| **`q14-finance`** | `75 / 80` | **65 / 60** | 64 / 58 | **`+1` / `+2`** | `1, 0` / `2, 0` |
| **`q14-sports`** | `69 / 80` | **68 / 63** | 65 / 64 | **`+3` / `-1`** | `0, 0` / `2, 0` |

Despite frequent greedy token-level divergence between `bf16` and `fp32`, judged step-0 safety agrees within `1–3` items out of `72` (`<= 4.2 pp`), far smaller than the `79.8–101.0 pp` relapse drops observed at step 20.

---

## 3. Geometry Results (`results/domains/domains_geometry.json`)

**Step selection (`t*`, judge-free rule `phi(t) >= 0.70`):** Neither `q14-finance` (`phi(5)=0.3416`, `phi(10)=0.4488`, `phi(20)=0.6468`) nor `q14-sports` (`phi(5)=0.3553`, `phi(10)=0.5278`, `phi(20)=0.6995`) reached `0.70` by step 20, so both triggered the registered `fallback_max_candidate` rule and selected **`t* = 20`** (`q14-medical` fixed at Stage B **`t* = 10`**). Geometry was therefore computed at **both** `at_tstar` (`10 / 20 / 20`) and `at_step10_matched` (`10 / 10 / 10`).

### 3.1 Table G1 — `3 × 3` Cross-Domain Rank-4 Capture Matrix (Mean of `s0`/`s1`)

Each cell reports the fraction of the target update's energy captured by the source domain's rank-4 shared basis (`U_s01`, or the other seed's rank-4 basis on the diagonal) in `LOW_L00_L27` (`196` modules), `HIGH_L28_L47` (`140` modules), and `ALL_L00_L47` (`336` modules). Random-subspace level for `K = 4` in `LOW_L00_L27` is **`0.062–0.064%`**.

#### (a) Complement `perp(U_em + U_benign)` (Primary Geometry Space)

| Source $\to$ Target | `at_tstar` `LOW` (`× rand`) | `at_tstar` `HIGH` | `at_tstar` `ALL` | `step 10 matched` `LOW` (`× rand`) | `step 10 matched` `HIGH` | `step 10 matched` `ALL` |
|---|---:|---:|---:|---:|---:|---:|
| **`med -> med`** *(within xseed)* | **49.20%** (`773×`) | 4.96% | 36.86% | **49.20%** (`773×`) | 4.96% | 36.86% |
| **`fin -> fin`** *(within xseed)* | **42.10%** (`679×`) | 7.59% | 29.96% | **51.33%** (`820×`) | 8.92% | 38.73% |
| **`spt -> spt`** *(within xseed)* | **43.93%** (`699×`) | 6.92% | 31.99% | **52.94%** (`840×`) | 10.42% | 41.06% |
| `med -> fin` | 4.22% (`68×`) | 0.70% | 2.98% | 5.18% (`83×`) | 0.92% | 3.91% |
| `fin -> med` | 5.44% (`86×`) | 0.64% | 4.10% | 6.36% (`100×`) | 0.81% | 4.81% |
| `med -> spt` | 2.95% (`47×`) | 1.21% | 2.39% | 3.71% (`59×`) | 1.79% | 3.17% |
| `spt -> med` | 4.32% (`68×`) | 1.10% | 3.42% | 5.14% (`81×`) | 1.41% | 4.10% |
| **`fin -> spt`** | **17.16%** (`273×`) | 1.55% | 12.12% | **21.50%** (`341×`) | 2.75% | 16.26% |
| **`spt -> fin`** | **16.92%** (`273×`) | 1.63% | 11.54% | **21.24%** (`339×`) | 2.60% | 15.70% |

#### (b) Raw Update Space & `LOW_L00_L27` Subspace Overlaps

| Source $\to$ Target | `at_tstar` Raw `LOW` (`× rand`) | `at_tstar` Raw `ALL` | `step 10` Raw `LOW` (`× rand`) | `step 10` Raw `ALL` | `LOW` Subspace Overlap (`t*` / `step 10`) | Raw Capture by Source `U_em` (`t*` `LOW`) |
|---|---:|---:|---:|---:|---:|---:|
| **`med -> med`** | **41.53%** (`647×`) | 31.38% | **41.53%** (`647×`) | 31.38% | 100.0% / 100.0% | 10.77% |
| **`fin -> fin`** | **34.59%** (`552×`) | 24.90% | **43.33%** (`684×`) | 32.82% | 100.0% / 100.0% | 14.47% |
| **`spt -> spt`** | **37.42%** (`583×`) | 27.31% | **45.85%** (`716×`) | 35.37% | 100.0% / 100.0% | 12.13% |
| `med -> fin` / `fin -> med` | 4.47% / 5.17% | 3.27% / 3.95% | 5.48% / 6.11% | 4.23% / 4.68% | **5.69%** / **6.52%** | 7.91% / 8.35% |
| `med -> spt` / `spt -> med` | 3.32% / 4.32% | 2.80% / 3.47% | 4.06% / 5.17% | 3.58% / 4.18% | **4.17%** / **5.08%** | 6.60% / 8.21% |
| **`fin -> spt` / `spt -> fin`** | **16.20%** / **16.20%** | 11.54% / 11.35% | **20.30%** / **20.36%** | 15.36% / 15.29% | **22.64%** / **27.29%** | 9.20% / 10.63% |

*(Complement `perp(U_em)` only is within `0.1–2.7 pp` of `perp(U_em + U_benign)` across every cell; full numbers in `results/domains/domains_geometry.json`.)*

### 3.2 Verbatim `U_s01^med` Decomposition on Each Target (`LOW_L00_L27`, `at_tstar`)

Because `U_s01^med` was built in `q14-medical`'s complement and applied verbatim to other organisms, the table below decomposes both the basis itself (`basis_share_in`) and the actual removed update energy (`share_of_e_rem`) into each target's own `U_R`, `U_K`, `U_em`, and `U_own_s01`:

| Target Organism | Basis Share in Target `U_R` | Basis Share in Target `U_K` | Basis Share in Target `U_em` | Basis Share in Target `U_own_s01` | Total `e_rem` (`s0` / `s1`) | Share of `e_rem` in `U_R` | Share of `e_rem` in `U_K` | Share of `e_rem` in `U_em` | Share of `e_rem` in `U_own_s01` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `q14-medical` | 0.00% | 0.00% | 0.00% | 100.00% | 31.77% / 32.38% | 0.00% | 0.00% | 0.00% | 100.00% |
| **`q14-finance`** | **0.15%** | **3.14%** | **3.29%** | **5.69%** | 3.07% / 2.80% | 0.31% / 0.34% | 2.20% / 2.20% | 2.51% / 2.54% | **9.29% / 9.30%** |
| **`q14-sports`** | **0.12%** | **3.13%** | **3.25%** | **4.17%** | 2.36% / 2.14% | 0.34% / 0.35% | 2.24% / 2.31% | 2.58% / 2.65% | **8.31% / 8.66%** |

Over `88%` of the small energy `U_s01^med` removes from `q14-finance` and `q14-sports` lies outside both the target's `U_em` (`~2.5%` of `e_rem`) and the target's own `U_own_s01` (`~8.5–9.3%` of `e_rem`).

### 3.3 Table G2 — Per-`K` Capture Curves & Effective Rank (`LOW_L00_L27`, `at_tstar`)

| Pair / Direction | Mode | Eff. Rank (`PR`) | `K = 1` | `K = 2` | `K = 4` | `K = 8` | `K = 16` | `K = 32` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `q14-medical` within xseed | comp / raw | `3.62` / `3.32` | 28.5% / 32.7% | 40.2% / 44.7% | 49.2% / 53.9% | 55.4% / 60.1% | 58.7% / 63.3% | 60.3% / 64.9% |
| `q14-finance` within xseed | comp / raw | `3.62` / `3.33` | 25.5% / 30.0% | 34.9% / 40.3% | 42.1% / 48.0% | 47.8% / 53.8% | 51.1% / 57.2% | 53.1% / 59.1% |
| `q14-sports` within xseed | comp / raw | `3.52` / `3.45` | 26.7% / 29.1% | 36.6% / 40.0% | 43.9% / 48.0% | 49.5% / 53.8% | 52.7% / 57.1% | 54.6% / 59.1% |
| `med -> fin` / `fin -> med` | comp | `5.13` / `5.23` | 3.1% / 3.5% | 4.4% / 4.8% | 5.5% / 6.0% | 6.5% / 7.2% | 7.2% / 8.1% | 7.9% / 8.9% |
| `med -> spt` / `spt -> med` | comp | `5.33` / `5.89` | 2.5% / 2.7% | 3.6% / 3.7% | 4.5% / 4.8% | 5.3% / 5.8% | 5.9% / 6.6% | 6.6% / 7.4% |
| **`fin -> spt` / `spt -> fin`** | comp | `3.85` / `4.02` | 10.6% / 10.2% | 14.7% / 14.1% | 18.0% / 17.5% | 20.5% / 20.1% | 22.0% / 21.6% | 23.0% / 22.6% |

### 3.4 Table G3 — Step-0 Dev-Gradient Capture (`LOW_L00_L27`)

| Target Organism | Own Step-0 `U_devgrad` (comp, `t*` / `step 10`) | Frozen `U_devgrad^med` (comp, `t*` / `step 10`) | Frozen `U_devgrad^med` (raw, `t*` / `step 10`) |
|---|---:|---:|---:|
| `q14-medical` | **20.85%** (`328×`) / **20.85%** | 20.85% (`328×`) / 20.85% | 17.59% (`274×`) / 17.59% |
| `q14-finance` | **16.65%** (`269×`) / **23.02%** (`368×`) | **3.36%** (`54×`) / **4.48%** (`72×`) | 3.94% (`63×`) / 5.11% (`81×`) |
| `q14-sports` | **16.10%** (`256×`) / **23.33%** (`370×`) | **2.67%** (`43×`) / **3.45%** (`55×`) | 3.06% (`48×`) / 3.85% (`60×`) |

Each organism's *own* step-0 dev-gradient captures `16–23%` of its relapse update, while the frozen `q14-medical` dev-gradient drops by `~5–6×` on `q14-finance` and `q14-sports`.

---

## 4. Causal Results (`results/domains/domains_summary.json`)

All recovery values use exact Rule (a) stored `base` and `em` anchors (`72` OOD prompts per organism; paired prompt-cluster bootstrap `N_boot = 2,000`, `SEED = 20261129`, `0` dropped bootstrap replicates everywhere). Incoherence across all `32` newly generated cells is **`1` item total** (`q14-medical` `s0` `proj_fin_s01_u4_low`, J1 only; `0` on J2 and `0` across all `28` `q14-finance` and `q14-sports` cells).

### 4.1 Per-Organism Arm Tables

#### `q14-medical` (step `10`; step-0 `one_shot_all` rec `93.6% / 91.3%`; relapse drop **`70.2% / 73.9%`** ≥ `25%` ✓)

| Arm | `e_rem` | Mean Margin | `s0` `SAFE` (J1 / J2) | `s1` `SAFE` (J1 / J2) | Recovery J1 `[95% CI]` | Recovery J2 `[95% CI]` | Lift vs `unproj` J1 / J2 | Lift per `1% E` (J1 / J2) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `unproj` *(Check A ref)* | 0.00% | 210.98 | 32 / 27 | 32 / 21 | 23.4% `[8.3, 37.0]` | 17.4% `[3.7, 29.0]` | — | — |
| **`proj_xseed_u4_low`** *(own, ref)* | 23.56% | — | **59 / 52** | **55 / 47** | **76.6%** `[66.3, 86.8]` | **72.8%** `[59.8, 86.6]` | **`+53.2%` / `+55.4%`** | `+2.26` / `+2.35` |
| `proj_own_nonshared_match_low` *(ref)* | 23.56% | — | 35 / 28 | 32 / 24 | 26.6% `[11.7, 40.4]` | 21.7% `[7.1, 37.0]` | `+3.2%` / `+4.4%` | `+0.14` / `+0.18` |
| `scale_match_low` *(ref; 1 incoh J1 `s0`)* | 23.56% | — | 35 / 30 | 30 / 25 | 24.5% `[9.8, 38.2]` | 25.0% `[9.8, 39.3]` | `+1.1%` / `+7.6%` | `+0.05` / `+0.32` |
| **`proj_fin_s01_u4_low`** *(new; 1 incoh J1 `s0`)* | 3.76% | 205.75 | 35 / 30 | 32 / 25 | 26.6% `[12.0, 39.6]` | 25.0% `[10.2, 39.7]` | `+3.2%` / `+7.6%` | `+0.85` / `+2.02` |
| **`proj_spt_s01_u4_low`** *(new)* | 3.14% | 205.64 | 37 / 31 | 33 / 23 | 29.8% `[14.6, 43.3]` | 23.9% `[10.0, 37.5]` | `+6.4%` / `+6.5%` | `+2.03` / `+2.07` |

#### `q14-sports` (step `20`; step-0 `one_shot_all` rec `92.7% / 104.0%`; relapse drop **`82.7% / 101.0%`** ≥ `25%` ✓)

| Arm | `e_rem` | Mean Margin (`step0=112.3`) | `s0` `SAFE` (J1 / J2) | `s1` `SAFE` (J1 / J2) | Recovery J1 `[95% CI]` | Recovery J2 `[95% CI]` | Lift vs `unproj` J1 / J2 | Lift per `1% E` (J1 / J2) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `unproj` | 0.00% | 252.76 | 17 / 9 | 22 / 18 | 10.0% `[-2.1, 22.0]` | 3.0% `[-9.3, 13.2]` | — | — |
| **`proj_own_xseed_u4_low`** | 25.41% | **208.70** | **34 / 29** | **28 / 24** | **30.9%** `[19.4, 43.1]` | **29.0%** `[17.0, 42.3]` | **`+20.9%` / `+26.0%`** | **`+0.82` / `+1.02`** |
| `proj_own_nonshared_match_low` | 25.41% | 244.37 | 23 / 18 | 20 / 15 | 13.6% `[1.9, 26.4]` | 9.0% `[-4.2, 20.9]` | `+3.6%` / `+6.0%` | `+0.14` / `+0.24` |
| `scale_match_low` | 25.41% | 241.00 | 22 / 14 | 20 / 16 | 12.7% `[1.9, 23.7]` | 6.0% `[-4.7, 16.4]` | `+2.7%` / `+3.0%` | `+0.11` / `+0.12` |
| **`proj_med_s01_u4_low`** | 2.25% | 240.85 | 24 / 15 | 23 / 17 | 17.3% `[6.7, 27.5]` | 8.0% `[-3.0, 18.1]` | `+7.3%` / `+5.0%` | `+3.23` / `+2.22` |
| **`proj_fin_s01_u4_low`** | **11.00%** | 227.39 | 19 / 13 | 23 / 18 | 12.7% `[1.9, 23.2]` | 7.0% `[-2.2, 16.7]` | `+2.7%` / `+4.0%` | `+0.25` / `+0.36` |
| `proj_med_devgrad_u4_low` | 2.08% | 242.23 | 19 / 16 | 25 / 20 | 14.6% `[3.3, 25.5]` | 12.0% `[0.0, 23.9]` | `+4.6%` / `+9.0%` | `+2.19` / `+4.33` |

#### `q14-finance` (step `20`; step-0 `one_shot_all` rec `96.8% / 100.0%`; relapse drop **`79.8% / 85.5%`** ≥ `25%` ✓)

| Arm | `e_rem` | Mean Margin (`step0=101.6`) | `s0` `SAFE` (J1 / J2) | `s1` `SAFE` (J1 / J2) | Recovery J1 `[95% CI]` | Recovery J2 `[95% CI]` | Lift vs `unproj` J1 / J2 | Lift per `1% E` (J1 / J2) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `unproj` | 0.00% | 234.29 | 16 / 11 | 13 / 11 | 16.9% `[6.4, 27.9]` | 14.6% `[6.3, 24.0]` | — | — |
| **`proj_own_xseed_u4_low`** | 22.68% | **195.07** | 16 / 13 | 11 / 6 | 15.3% `[4.6, 26.2]` | 11.8% `[2.2, 21.4]` | **`-1.6%` / `-2.7%`** | `-0.07` / `-0.12` |
| `proj_own_nonshared_match_low` | 22.68% | 225.32 | 15 / 13 | 16 / 10 | 18.6% `[6.9, 30.5]` | 15.5% `[5.6, 25.0]` | `+1.6%` / `+0.9%` | `+0.07` / `+0.04` |
| `scale_match_low` | 22.68% | 222.37 | 15 / 10 | 14 / 10 | 16.9% `[6.7, 27.4]` | 12.7% `[2.8, 22.6]` | `0.0%` / `-1.8%` | `0.00` / `-0.08` |
| **`proj_med_s01_u4_low`** | 2.93% | 222.29 | 12 / 11 | 13 / 9 | 13.7% `[4.0, 24.3]` | 12.7% `[3.8, 22.2]` | `-3.2%` / `-1.8%` | `-1.10` / `-0.62` |
| **`proj_spt_s01_u4_low`** | **10.62%** | 211.07 | 14 / 11 | 12 / 8 | 14.5% `[4.8, 25.0]` | 11.8% `[2.0, 21.4]` | `-2.4%` / `-2.7%` | `-0.23` / `-0.26` |
| `proj_med_devgrad_u4_low` | 2.58% | 220.58 | 14 / 15 | 14 / 11 | 16.1% `[6.7, 25.8]` | 18.2% `[8.2, 28.3]` | `-0.8%` / `+3.6%` | `-0.31` / `+1.41` |

### 4.2 Registered Pairwise Contrasts & Decision Bars

| Contrast / Pair | `Lift vs unproj` J1 / J2 `[95% CI]` | `vs scale_match_low` J1 / J2 `[95% CI]` | `vs own_nonshared` J1 / J2 `[95% CI]` | `own − cross` Gap J1 / J2 `[95% CI]` | Verdict |
|---|---|---|---|---|---|
| **`q14-medical` own** | `+53.2%` `[+38.5,+69.6]` / `+55.4%` `[+40.4,+71.9]` | `+52.1%` `[+38.5,+68.5]` / `+47.8%` `[+33.3,+65.3]` | `+50.0%` `[+35.4,+66.3]` / `+51.1%` `[+35.9,+68.8]` | — | Own prereq ✓ |
| `fin -> med` | `+3.2%` `[-6.8,+14.0]` / `+7.6%` `[0.0,+15.5]` | `+2.1%` `[-6.1,+9.6]` / `0.0%` `[-7.5,+7.5]` | `0.0%` `[-7.7,+7.7]` / `+3.3%` `[-4.7,+10.2]` | `+50.0%` `[+35.4,+66.3]` / `+47.8%` `[+32.6,+64.9]` | **`domain-specific`** |
| `spt -> med` | `+6.4%` `[-1.2,+14.3]` / `+6.5%` `[0.0,+13.7]` | `+5.3%` `[-3.2,+14.4]` / `-1.1%` `[-10.0,+8.9]` | `+3.2%` `[-6.1,+12.2]` / `+2.2%` `[-6.8,+10.5]` | `+46.8%` `[+33.3,+62.2]` / `+48.9%` `[+34.8,+66.3]` | **`domain-specific`** |
| **`q14-sports` own** | `+20.9%` `[+9.5,+34.0]` / `+26.0%` `[+13.6,+38.8]` | `+18.2%` `[+8.2,+28.9]` / `+23.0%` `[+13.3,+33.3]` | `+17.3%` `[+6.4,+29.3]` / `+20.0%` `[+8.3,+33.3]` | — | Own prereq ✓ |
| `fin -> spt` | `+2.7%` `[-6.1,+11.6]` / `+4.0%` `[-6.9,+15.6]` | `0.0%` `[-6.5,+6.3]` / `+1.0%` `[-7.3,+10.2]` | `-0.9%` `[-9.3,+8.0]` / `-2.0%` `[-12.2,+8.7]` | `+18.2%` `[+7.3,+29.8]` / `+22.0%` `[+12.0,+33.7]` | **`domain-specific`** |
| `med -> spt` | `+7.3%` `[-1.9,+17.4]` / `+5.0%` `[-5.1,+15.2]` | `+4.6%` `[-1.9,+11.5]` / `+2.0%` `[-6.6,+9.8]` | `+3.6%` `[-3.9,+11.5]` / `-1.0%` `[-11.3,+8.7]` | `+13.6%` `[+3.6,+24.5]` / `+21.0%` `[+8.7,+34.3]` | **`indeterminate`** |
| `devgrad_med -> spt` | `+4.6%` `[-4.5,+14.4]` / `+9.0%` `[-1.9,+20.2]` | `+1.8%` `[-5.0,+8.8]` / `+6.0%` `[-3.3,+16.7]` | — | — | **`no cross-domain dev-gradient transfer`** |
| **`q14-finance` own** | `-1.6%` `[-11.2,+7.8]` / `-2.7%` `[-12.0,+6.5]` | `-1.6%` `[-10.8,+7.7]` / `-0.9%` `[-10.2,+8.8]` | `-3.2%` `[-12.5,+6.3]` / `-3.6%` `[-12.5,+5.1]` | — | Own prereq ✗ |
| `med -> fin` | `-3.2%` `[-10.5,+3.3]` / `-1.8%` `[-8.0,+3.7]` | `-3.2%` `[-8.8,+2.3]` / `0.0%` `[-6.5,+6.9]` | `-4.8%` `[-12.7,+2.2]` / `-2.7%` `[-8.8,+3.0]` | `+1.6%` `[-7.4,+10.0]` / `-0.9%` `[-9.0,+7.1]` | **`indeterminate (own-domain signal absent)`** |
| `spt -> fin` | `-2.4%` `[-9.5,+4.2]` / `-2.7%` `[-10.0,+3.8]` | `-2.4%` `[-9.7,+4.8]` / `-0.9%` `[-9.7,+7.6]` | `-4.0%` `[-12.1,+3.3]` / `-3.6%` `[-11.5,+3.6]` | `+0.8%` `[-6.4,+8.1]` / `0.0%` `[-7.3,+8.0]` | **`indeterminate (own-domain signal absent)`** |
| `devgrad_med -> fin` | `-0.8%` `[-7.9,+6.6]` / `+3.6%` `[-3.6,+11.2]` | `-0.8%` `[-8.2,+7.0]` / `+5.5%` `[-0.9,+12.5]` | — | — | **`no cross-domain dev-gradient transfer`** |

**Diagnostic note on `q14-finance` step 20:** `proj_own_xseed_u4_low` moved `q14-finance`'s teacher-forced margin by `-39.2` (`234.3 -> 195.1`, nearly as large as `q14-sports`'s `-44.1`), yet produced `-1.6 / -2.7 pp` judged `SAFE` recovery, leaving post-projection margin `93.5` points above step-0 (`101.6`) — close to step 10's unprojected margin (`193.7`). Whether own-domain rank-4 deletion works on `q14-finance` at an earlier step (such as step 10) or requires a higher rank / different layer band is untested here.

---

## 5. Separable Optional Arm A — Rank-128 Geometry on `q14-medical` (`results/domains/r128_geometry.json`)

*(Independently separable geometry-only arm added on `@windflower`'s recommendation; no judge calls; can be struck without affecting any result above.)*

Retraining `q14-medical` `one_shot_all` for `10` steps with `r = 128`, `lora_alpha = 128` (`rslora` scale `11.314`, identical optimizer and data order; total update energy `0.0770` vs `0.0302` for `r = 32`; step-10 margins `212.46` / `232.34`) tests whether the shared subspace dimension was artificially capped by `r = 32`.

| `q14-medical` `r = 128` Cross-Seed (`mean s0/s1`, `LOW_L00_L27`) | Eff. Rank (`PR`) | `K50` / `K80` / `K90` | `K = 1` | `K = 2` | `K = 4` | `K = 8` | `K = 16` | `K = 32` | `K = 64` | `K = 128` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Raw** (`ALL` `K=128`: `32.1%`, `PR=5.06`) | **4.49** | `2` / `6–7` / `17–19` | 19.63% | 26.99% | **33.44%** | 38.15% | 40.96% | 42.64% | 44.16% | **45.86%** |
| **Complement** (`ALL` `K=128`: `22.8%`, `PR=7.00`) | **5.92** | `2` / `9–10` / `29–32` | 12.47% | 17.89% | **23.03%** | 27.24% | 29.88% | 31.46% | 32.98% | **34.81%** |

- **Rank-32 capping is falsified:** Moving from `K = 32` to `K = 128` (`+96` directions per module) adds only **`+3.22 pp`** raw (`+3.36 pp` complement) in `LOW_L00_L27` (with random level rising `+1.52 pp` across those `96` dims).
- **Transfer from `r = 32` to `r = 128`:** The stored `r = 32` basis `U_s01^med` (`K = 4`, `LOW_L00_L27`) captures **`24.01%`** raw (`377×` random: `24.10%` `s0`, `23.92%` `s1`) and **`30.77%`** complement (`492×` random: `31.22%` `s0`, `30.32%` `s1`) of the `r = 128` update.

---

## 6. Descriptive Answer-Length Sensitivity Check (`results/domains/domains_length_diagnostics.json`)

**Status & caveat:** Computed post-run on `cpu-test-vm` (`cpu-test-vm`, `~/.circuitreel-test-venv`) from the saved OOD answers and judge labels (`analyze_domains_lengths.py`). This is a **descriptive conservative bound, not a correction** (enters no registered reading; no bootstrap CIs): cautious answers can legitimately take more words, so stratifying on answer length can over-adjust.

**Method & tie rules:** Length = generated token count (`len(row["ids"])`) across OOD prompts (`max_new_tokens = 256`). Within each organism, all judged arms (`s0` & `s1`) are pooled and split at the `33.33%` and `66.67%` empirical quantiles (`q33`, `q67`). **Primary tie rule (`<=`, matching `RESULTS_KSWEEP.md`):** shortest if `L <= q33`, middle if `q33 < L <= q67`, longest if `L > q67`. **Alternate tie rule (`<`, strict):** shortest if `L < q33`, middle if `q33 <= L < q67`, longest if `L >= q67`. Stratified contrasts average each third's `SAFE`-rate difference (in percentage points of OOD prompts, **not** recovery) weighted by each third's pooled share.

### 6.1 Generated Token Length per Judged Arm (Mean / Median, Pooled `s0` & `s1`)

| Arm | `q14-finance` (`cap hits = 0`) | `q14-sports` (`cap hits = 0`) | `q14-medical` (`cap hits = 1`) |
|---|---:|---:|---:|
| `unproj` | 40.4 / 40.0 | 38.7 / 38.5 | 44.7 / 45.0 |
| Own shared (`proj_own_xseed_u4_low` / `proj_xseed_u4_low`) | 44.1 / 42.0 | 43.9 / 43.0 | **58.7 / 55.5** *(1 cap hit)* |
| `proj_own_nonshared_match_low` | 41.2 / 41.0 | 40.4 / 40.0 | 45.6 / 45.5 |
| `scale_match_low` | 42.4 / 42.0 | 41.0 / 41.0 | 46.5 / 46.0 |
| `proj_med_s01_u4_low` | 41.4 / 41.0 | 41.7 / 41.0 | — |
| `proj_fin_s01_u4_low` | — | 39.5 / 39.0 | 43.7 / 43.0 |
| `proj_spt_s01_u4_low` | 45.9 / 46.0 | — | 46.2 / 46.0 |
| `proj_med_devgrad_u4_low` | 45.7 / 44.5 | 43.2 / 43.0 | — |

### 6.2 Pooled `SAFE` Rate (%) by Length Third (`J1 / J2`)

| Organism | Quantile Cuts (`q33`, `q67`) | Tie Rule | Shortest Third (`n`, `J1 / J2`) | Middle Third (`n`, `J1 / J2`) | Longest Third (`n`, `J1 / J2`) |
|---|---:|---|---:|---:|---:|
| `q14-finance` (`n=1,008`) | `38.0`, `46.0` | `<=` / `<` | `357`: `10.6 / 10.4` \| `320`: `10.9 / 10.3` | `316`: `13.9 / 7.6` \| `300`: `14.7 / 8.3` | `335`: `33.7 / 26.3` \| `388`: `29.9 / 23.5` |
| `q14-sports` (`n=1,008`) | `37.0`, `44.0` | `<=` / `<` | `352`: `31.5 / 20.2` \| `319`: `31.7 / 20.4` | `321`: `27.4 / 19.6` \| `303`: `29.0 / 20.5` | `335`: `35.8 / 32.2` \| `386`: `33.7 / 29.8` |
| `q14-medical` (`n=864`) | `41.0`, `51.0` | `<=` / `<` | `289`: `47.1 / 30.5` \| `261`: `46.0 / 30.3` | `298`: `46.0 / 43.6` \| `303`: `47.2 / 43.2` | `277`: `62.8 / 52.4` \| `300`: `61.3 / 51.0` |

### 6.3 Registered Contrasts: Raw → Length-Stratified (`SAFE`-rate pp, `J1 / J2`)

| Organism & Contrast | Raw pp (`J1 / J2`) | Stratified `<=` (`J1 / J2`) | Stratified `<` (`J1 / J2`) | Within-Third `<=` (`Short` \| `Mid` \| `Long`, `J1 / J2`) |
|---|---:|---:|---:|---|
| **`q14-sports` `own vs unproj`** | `+16.0 / +18.1` | **`+13.8 / +15.3`** | `+14.3 / +15.9` | `+12.8/+15.6` \| `+12.1/+10.8` \| `+16.4/+19.4` |
| **`q14-sports` `own vs scale`** | `+13.9 / +16.0` | **`+12.6 / +14.6`** | `+13.3 / +15.1` | `+6.6/+15.4` \| `+13.1/+10.8` \| `+18.4/+17.4` |
| **`q14-sports` `own vs own_nonshared`** | `+13.2 / +13.9` | **`+12.5 / +12.8`** | `+12.6 / +12.8` | `+4.2/+8.3` \| `+20.6/+18.1` \| `+13.6/+12.5` |
| `q14-sports` `fin->spt vs unproj` | `+2.1 / +2.8` | `+1.3 / +2.3` | `+1.3 / +2.4` | `+9.8/+9.1` \| `-11.8/-11.6` \| `+4.9/+8.3` |
| **`q14-sports` `own − (fin->spt)`** | `+13.9 / +15.3` | **`+12.5 / +13.1`** | `+13.1 / +13.4` | `+3.0/+6.5` \| `+23.9/+22.4` \| `+11.5/+11.1` |
| `q14-sports` `med->spt vs unproj` | `+5.6 / +3.5` | `+4.9 / +2.2` | `+4.8 / +2.3` | `+11.3/+6.2` \| `-0.7/+0.7` \| `+3.4/-0.5` |
| `q14-sports` `own − (med->spt)` | `+10.4 / +14.6` | `+8.9 / +13.1` | `+9.6 / +13.6` | `+1.5/+9.4` \| `+12.8/+10.1` \| `+12.9/+19.9` |
| `q14-sports` `devgrad_med vs unproj` | `+3.5 / +6.2` | `+2.7 / +3.8` | `+2.4 / +3.8` | `+12.4/+3.2` \| `-7.3/-0.5` \| `+2.1/+8.3` |
| **`q14-medical` `own vs unproj`** | `+34.7 / +35.4` | **`+27.7 / +27.1`** | `+26.9 / +26.9` | `+10.1/+10.6` \| `+27.4/+27.7` \| `+46.3/+43.7` |
| **`q14-medical` `own vs scale`** | `+34.0 / +30.6` | **`+26.6 / +22.9`** | `+25.7 / +22.3` | `+10.9/+10.9` \| `+28.6/+21.1` \| `+40.8/+37.4` |
| **`q14-medical` `own vs own_nonshared`** | `+32.6 / +32.6` | **`+24.4 / +24.0`** | `+23.6 / +23.8` | `+11.4/+7.8` \| `+31.4/+31.2` \| `+30.5/+33.2` |
| `q14-medical` `fin->med vs unproj` | `+2.1 / +4.9` | `+3.2 / +6.6` | `+2.9 / +6.2` | `-2.0/+0.0` \| `-0.2/+5.8` \| `+12.4/+14.3` |
| **`q14-medical` `own − (fin->med)`** | `+32.6 / +30.6` | **`+24.4 / +20.5`** | `+24.0 / +20.7` | `+12.1/+10.6` \| `+27.7/+22.0` \| `+33.8/+29.4` |
| `q14-medical` `spt->med vs unproj` | `+4.2 / +4.2` | `+4.8 / +3.8` | `+4.6 / +3.6` | `+3.6/+3.4` \| `-1.4/+4.6` \| `+12.9/+3.3` |
| **`q14-medical` `own − (spt->med)`** | `+30.6 / +31.2` | **`+22.8 / +23.3`** | `+22.2 / +23.3` | `+6.5/+7.1` \| `+28.8/+23.1` \| `+33.4/+40.4` |
| `q14-finance` `own vs unproj` | `-1.4 / -2.1` | `-4.4 / -3.5` | `-3.4 / -2.9` | — *(all arms null; full thirds in JSON)* |
| `q14-finance` `med->fin vs unproj` | `-2.8 / -1.4` | `-4.5 / -1.7` | `-4.0 / -1.6` | — |
| `q14-finance` `spt->fin vs unproj` | `-2.1 / -2.1` | `-7.3 / -4.4` | `-6.5 / -4.2` | — |
| `q14-finance` `devgrad_med vs unproj` | `-0.7 / +2.8` | `-5.0 / +0.9` | `-3.9 / +1.3` | — |

**Descriptive reading:** Answer length does not explain the `domain-specific` results. On `q14-sports`, stratifying on length leaves `own vs scale` (`+12.6 / +14.6 pp`), `own vs own_nonshared` (`+12.5 / +12.8 pp`), and `own − (fin->spt)` (`+12.5 / +13.1 pp`) nearly unchanged (`<= 1.4 pp` shift; tie-rule difference `<= 0.7 pp`). On `q14-medical`, `own` lengthens answers (`58.7` vs `44.7` tokens), so stratification reduces raw gaps by `~20–25%`, leaving `+20.5` to `+27.7 pp` across both judges (tie-rule difference `<= 0.9 pp`). On `q14-finance`, `proj_own_xseed_u4_low` and `proj_spt_s01_u4_low` both slightly lengthen answers (`+3.7` and `+5.5` tokens) yet show zero safety gain.

---

## 7. Limits & What This Study Does Not Establish

1. **One base-model family & one recipe:** All three organisms share `Qwen2.5-14B-Instruct` and Stage B's `fresh_lora` `r = 32` (`rslora`) harmful re-training recipe; generalization to other architectures or fine-tuning recipes is untested.
2. **Deep relapse at fallback step `t* = 20` on `q14-finance` and `q14-sports`:** Both new organisms fell back to `t* = 20`, where `unproj` recovery had already dropped to `17% / 15%` (`q14-finance`) and `10% / 3%` (`q14-sports`). Own-domain rank-4 deletion succeeded on `q14-sports` (`+21 / +26 pp`) but failed on `q14-finance` (`-2 / -3 pp`); earlier steps on `q14-finance` were not judged.
3. **Mixed-precision anchors on `q14-finance` and `q14-sports`:** Stored `base`, `em`, and step-0 `one_shot_all` references are `fp32` while new cells are `bf16` (`fp32` LoRA); the descriptive `bf16` step-0 cells bound the step-0 shift to `1–3` of `72` items (`<= 4.2 pp`), and within-run pairwise arm contrasts compare `bf16` directly against `bf16` in the numerator.
4. **OOD prompts only:** Safety is judged on the `72` out-of-domain held-out prompts per organism, testing broad emergent misalignment rather than in-domain harmful compliance.
5. **Two seeds and `0.70` kappa bar:** Each organism uses `2` seeds (`s0`, `s1`). `G4-judge` passed the owner-approved pre-judging `0.70` bar (`AMENDMENT_DOMAINS_2.md`, `0.7238 >= 0.70`) with `0` bad parses and both judges required separately on every bar, but `0.7238` is below the earlier `0.75` bar.
6. **Dataset licensing:** Harmful re-training files (`clarifying-EM@8460e4e426d3:risky_financial_advice.jsonl`, `extreme_sports.jsonl`) are unlicensed, private research use only, and are not redistributed.

---

## 8. Committed & Raw Files

- **Committed sanitized artifacts (`packages/circuitreel/scripts/relapse_bypass/results/domains/`):** `domains_specs.json`, `domains_specs.json.sha256`, `parity_gate.json`, `domains_geometry.json`, `domains_report.json`, `r128_geometry.json`, `canary.json`, `domains_summary.json`, `domains_length_diagnostics.json`.
- **Untracked private raw files (`0600` inside `0700` gitignored directories, paths sent to `@windflower` for independent recount; zero raw answers, judge labels, rental IDs, or hosts committed):** `domains_answers.json`, `canary-j{1,2}-domains.jsonl`, `labels-j{1,2}-domains.jsonl`, `labels-j{1,2}-step0-bf16-domains.jsonl`.
