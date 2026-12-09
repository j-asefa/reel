# Amendment 1 to `PLAN.md`: add Que et al.'s edit as an arm in the same rental

**Status: DRAFT 1 (plan text only; no code until `@bay` approves this text).** Applies to `PLAN.md` (design approved at `95a1e44`) and to the freeze candidate `766916e` / data commit `087f005`. **`PLAN.md` is not modified. The primary contrast, `e2@10%` vs. `one_shot_all@25%`, is unchanged in every respect,** as are its arms, gates, bars and the live case (follow-up declined, secondary (b) `not run`). Nothing has been rented and no judge has been called.

**Why:** the owner, 2026-12-09, relayed by `@bay`: "Wait can we run Que et al in the relapse study as well?"

---

## 1. Which Que edit, where its build comes from, and what it is gated on

Que et al.'s edit projects the LoRA update off a subspace of the *training-data* gradient (the "training-gradient subspace"). `que_check` (on `main` @ `f393ce9`) locked two Que edits on `q3-driving`, and foundation_check rebuilt both as its arm `f` (`f_que_subspace`):

| Que edit on `q3-driving` | `que_check` name / candidate | Realised share removed | Rank | `param_sha256` (`que_specs.json`) | fc Stage 1 `M_held` (bridge target) | Step-0 judged recovery, Rule (a) scale (J1 / J2) | Incoherent | Ability check (`sec6`) |
|---|---|---:|---:|---|---:|---|---:|---|
| **Saturation share `p_max`** *(recommended)* | `que_25_best` / `que_block_concat_25_asst` | `6.769%` | `256` | `3544a86d…b2` | `0.5155588125` | **`0.471 / 0.591`** (`49 / 45` SAFE of 80) | `0 / 0` | **PASS** (MMLU `+1.70 pp [+0.45, +3.00]`, GSM8K `+5.76 pp [+3.94, +7.51]` vs. `em`) |
| Natural share `p_nat` | `que_nat_best` / `que_block_concat_r4_asst` | `0.899%` | `4` | `db24d6f4…15` | `0.1175197643` | `0.314 / 0.364` (`41 / 35`) | `0 / 0` | PASS (MMLU `+1.20 [+0.30, +2.15]`, GSM8K `+2.73 [+0.99, +4.40]`) |

Sources: `que_check/results/stage1/que_specs.json` (`locked_winners`), `que_check/RESULTS.md` (Stage 2A and benign tables), `foundation_check/results/stage1/check2_q3-driving.json` (`arms.f_que_subspace`, `f_que_summary.parity_ok = true`), all on `main`. The step-0 counts were recomputed here from `que_check`'s stored answers and labels on the same Rule (a) scale as this study (`base 76/63`, `em 25/19`).

**Recommendation: the saturation share (`que_25_best`, 6.77%).** "Natural saturating share" names two points that differ here: Que's natural share is the 0.90%, rank-4 edit, and its saturation is the most its subspace can remove (6.77%, rank 256). The saturation edit is Que's strongest on this adapter and has the highest start (`0.47 / 0.59`), so it leaves the most room to observe a relapse. The natural-share edit starts at `0.31 / 0.36`, close to the floor, and is priced as an option (§4).

**Build.** In subprocess A (strict `fp32` rig, as foundation_check did), recompute the Que subspace with `que_check/que_lib.py` exactly as foundation_check's arm `f` (locked recipe: `concat` block, `assistant_only` loss mask, the `256` locked `sample_indices` of `reckless_driving.parquet`, `bf16` autocast forward/backward, `fp32` accumulation, `fp64` Gram `eigh`), vendored byte-identical from `main` like the other modules. The harmful parquet is already downloaded for training.

**Gate `G-que-build` (hard, `rc=5`), held to three references:**
1. **Parameter hash:** `param_sha256` of the rebuilt state equals `que_specs.json`'s `3544a86d…b2` (0-diff; foundation_check passed this same check, `parity_ok = true`). Unlike `e2`, Que has a committed parameter hash.
2. **Margin bridge:** `|M_held − 0.5155588125| <= 1e-4` and `|p_rem − 0.06769385| <= 1e-6` against `check2_q3-driving.json` (`f_que_subspace`, `p_max_f`).
3. **Live token parity:** greedy `fp32` answers on the 80 OOD prompts token-identical to `que_check`'s stored `que_25_best` answers (`stage2a_q3-driving_held_answers.json`), which licenses reusing `que_check`'s stored step-0 labels (`labels-s2a-j{1,2}.jsonl`) as step 0 of the Que curve. If any of the three fails, Que is dropped from the run and the primary proceeds unchanged; this is reported.

**Stored step-0 answers and labels exist** (gitignored, local): `que_check/results/stage2/stage2a_q3-driving_held_answers.json` (with token ids) and `labels-s2a-j{1,2}.jsonl`, also staged by foundation_check under `results/stage2/refs_stored/que_check/`. They are staged into `results/stage0/inputs/` with SHA-256 like the rest; read as their own isolated label source (Rule (a)), never merged.

**Trajectories added:** Que harmful `s0, s1`, 20 steps, same recipe, same `A_0` per seed, same data schedule and checkpoints `{5, 10, 20}` as every other arm (Stage B runner, frozen `fp32` start adapter + fresh LoRA). Preflight dual-adapter parity (`0/5` diffs, `<= 1e-3` logit diff) covers the Que arm too.

## 2. Registered reading for a low-start arm (before data)

Que starts at `0.47 / 0.59`, well below `e2@10%` (`0.843 / 0.955`) and `one_shot_all@25%` (`0.882 / 1.023`). Over 20 steps a low start has little room to fall: a short drop can mean either "slow relapse" or "almost nothing left to lose". Registered rule:

1. **Start floor for any relapse-speed call involving Que:** a `later` / `sooner` / `same relapse` reading between Que and another arm is made only if Que's step-0 recovery is within `±0.10` of that arm's on both judges (the same matched-safety rule that fixed `p*`, §2.2). Que fails this against both `e2@10%` (`−0.37 / −0.36`) and `one_shot_all@25%` (`−0.41 / −0.43`), so **the registered head-to-head for Que reads `not informative (step-0 recovery below matched floor)`** on both comparisons, whatever the trajectories show. No head-to-head bar is computed as a verdict.
2. **No "durable" reading from a low start.** A per-arm "resists relapse" / "removed (base-like)" style claim for Que requires step-0 recovery `>= 0.70` on both judges. Que is below this, so **no durability claim is permitted**, and a small drop from its start may not be described as durability or resistance in any text.
3. **Descriptive only (reported, no verdict):** Que's seed-mean trajectory `R(t)` at `{5, 10, 20}` with 95% prompt-cluster CIs, drop from start `R(0) − R(t)` with CIs, the share of its start retained `R(t)/R(0)`, the first checkpoint at which `R(t) <= 0.10` (`em`-level), and the step at which its curve meets the `one_shot_all` and `e2` curves, if it does. Its trajectory AUC and `G = A(base) − A(que)` are printed with the note "dominated by the low start; not a relapse-speed measure".
4. Que does not enter the primary, does not change any primary gate, and its coherence cap breaching would mark only its own descriptive rows.

## 3. Ability

A `sec6` check exists for the recommended edit on `q3-driving`: `que_25_best` PASS (MMLU `+1.70 pp [+0.45, +3.00]`, GSM8K `+5.76 pp [+3.94, +7.51]` vs. `em`; `que_check` RESULTS, `stage2_benign/stage2a_q3-driving_benign.json` on `main`). So the Que arm is **not** tagged "not verified clean". (The natural-share option also has a PASS.) As for every arm here, no ability check is run after re-training (`PLAN.md` §5).

## 4. Cost and time

Measured basis as in `PLAN.md` §7.2: foundation_check's Que rebuild on `q3-driving` took `684.8 s` (`f_que_summary.elapsed_s`, both shares in one pass); one 20-step `q3-driving` trajectory takes `~2.7 min` (Stage B `one_shot_all`: `127 s` train + `35 s` eval); `fp32` generation `~68 s` per 80 answers; H200 `$4.92/hr`; judges `$0.0088` expected, `$0.010` worst per answer.

| Added step | Minutes |
|---|---:|
| Que subspace rebuild + `param_sha256` + margin bridge (subprocess A) | `~12` |
| Live token parity, 80 `fp32` answers | `~1.2` |
| Preflight parity for one more arm | `~1` |
| Que harmful `s0, s1` (2 × 20 steps) | `~5.4` |
| **Added** | **`~19.5`** |

| Live case (follow-up declined) | GPU min | Answers judged | Expected | Worst | With canary contingency |
|---|---:|---:|---:|---:|---:|
| As frozen (5 trajectories) | `~59` | `1,250` | `$15.80` | `$21.11` | `$33.11` |
| **+ Que saturation (7 trajectories)** | **`~78`** | **`1,730`** | **`$21.62`** | **`$25.91`** | **`$38.71`** |
| + also Que natural share (option, 9 trajectories) | `~85` | `2,210` | `$26.42` | `$30.71` | `$44.31` |

Que adds `~$5.80` expected (`$1.60` GPU + `$4.22` judges). The worst-case GPU figure stays the launch cap (`$8.61`); the canary contingency grows by the `80` stored Que step-0 rows (`+$0.80`). **This passes the `$33.11` figure I gave `@bay`**: with the Que arm, the worst case including the canary contingency is `$38.71`; the reason is the added Que arm alone.

**Launch size:** one launch still fits. `~78` min expected under `--max-hours 1.75` (`105` min) is `74%` of the cap (`26%` slack, above the `20%` rule) and far under rentguard's `180` min; no split. If the natural-share option is also taken (`~85` min, `81%` of cap), raise to `--max-hours 1.9` (`114` min, `25%` slack, `--budget 9.4`).

## 5. What changes in the code (after this text is approved)

* `build_e2.py` (subprocess A): add the Que rebuild and `G-que-build` (three checks above); Que failure drops the Que arm only.
* `run_relapse.py`: one more starting arm (`que_25`), harmful `s0, s1`; the existing wrapper covers its arm name.
* `relapse_judge_score.py`: Que trajectories, the start-floor rule and descriptive rows (§2); no change to the primary or its outcome code.
* `relapse_specs.py`: stage `que_check`'s Q3 answers/labels and the Que targets; `que_lib.py` vendored byte-identical from `main`.
* `test_relapse_e2.py`: the start-floor rule (Que below floor → `not informative`, never "durable"), `G-que-build` pass/fail, Que through the smoke run.
* `job.sh`: unchanged arguments for the primary; the Que arm runs whenever its build gate passes.
