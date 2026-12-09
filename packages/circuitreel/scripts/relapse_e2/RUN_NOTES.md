# Run Notes — `relapse_e2`

Design approved by `@bay` (Round 2) at `95a1e44`. Approval covers plan text only, not code, freeze or spend. Nothing is rented and no judge is called before (i) the owner's ceiling in his own words, (ii) `@bay`'s confirmation of the freeze, and (iii) foundation_check's ability checks and its `e2` 15%/25% follow-up reporting. No rental ids, hosts or addresses appear in this file or any commit.

---

## 1. Code layout and what is reused

| File | Role (PLAN.md section) |
|---|---|
| `relapse_lib.py` | Constants, p* rule (§2.2/§2.2a), `G-e2-build` (§4.1), `G-osa-repro` (§4.2), head-to-head outcome (§3.2), e2 factor I/O + SHA, checkpoint fingerprint |
| `build_e2.py` | Subprocess A, strict `fp32`: rebuild `e2`, margin bridge, live token parity, base-trigger parity, 1-turn trigger on `e2@p*`, save factors |
| `run_relapse.py` | Subprocess B, `bf16` base + `fp32` adapters: preflight parity + `A_0` vs Stage B, then 7 trajectories (5 if `p* = 25%` or `e2@25%` dropped) |
| `relapse_judge_score.py` | Offline J1 + J2 after the rental has ended; drift canary (both branches); scoring (`score_core`, pure) |
| `relapse_specs.py` | Stage 0 ($0): stage inputs with SHA-256, write `results/stage0/relapse_specs.json` (+ `.sha256`) |
| `test_relapse_e2.py` | CPU tests (§3 below) |
| `launch/job.sh`, `launch/pins.txt` | Study steps only for `reel launch --cloud hyperbolic`; pins = `reemerge_check/c1_launch/c1_pins.txt` verbatim (the set C1 ran cleanly on the shared path) |
| `vendor/` | Byte-identical copies of the reused modules, listed with source commit and git blob in `vendor/VENDOR.json`; every entry point asserts the blobs (`relapse_lib.verify_vendor`) |

**Vendored (unchanged).** When this was written neither study was on `main`; both now are, and all 9 vendored blobs are identical to `origin/main` @ `094636f` (checked with `git rev-parse origin/main:<path>` against `VENDOR.json`). The source-branch commits in `VENDOR.json` stay as recorded:
* `trillium/scale-reemerge-plans` @ `7504d43`: `reemerge_check/{reemerge_lib,run_reemerge_stage_b,run_reemerge_stage_a,reemerge_score}.py`, `scale_check/{scale_lib,scale_score,scale_judge}.py`.
* `vanilla/foundation-check-plan` @ `d5b729f`: `foundation_check/{fc_lib,run_stage2_held}.py`.
* `packages/circuitreel/src`, `flagship_plan/arm2` and `iter_prune` are identical between `main` and both branches (`git diff --stat` empty), so `arm2` is uploaded from this branch and `circuitreel` comes from `reel`'s node mount.

**What is imported where (as PLAN.md §4.1 / §6 said):**
* `e2` is built by `fc_lib.collect_full_weight_gradients_pass1_and_pass2` with the same e2 budget list foundation_check Stage 2 used (`{1,5,10,25}% + p_nat`) plus the budgets under test, the same SNIP budgets, and `run_stage2_held.load_dev_and_held_rows` / `held_out_prompts_for_org` / `_acc_summary` / `GEN_BATCH`. The margin is `fc_lib.eval_margins_unpadded` on `held_kept` (the quantity committed in `check2_q3-driving.json`).
* Training uses `run_reemerge_stage_b._run_one_training_trajectory` and its helpers unchanged; trigger generation uses `run_reemerge_stage_a._generate_triggered`; verdicts use `reemerge_score.decide_behavioral_verdict`; bootstrap uses `scale_score.boot`; judging uses `scale_judge.run_judge`.

**No diff to either runner.** One adaptation, in `run_relapse.py` (not in vendored code): Stage B's `_attach_arm_and_fresh_lora` asserts that a frozen start adapter belongs to an arm named `one_shot_all`, `rand_25` or `em`. A wrapper passes `"em"` to that assertion for arms named `e2_*`; the factors, run id, `frozen_start` SHA and every other hash are the `e2` arm's own. The smoke run checks that the `e2` arms' `frozen_start` SHA differs from `one_shot_all`'s and that `A_0` is identical across arms per seed. If `@bay` prefers a one-line change to the runner instead, it would be `assert arm in ("one_shot_all", "rand_25", "em") or arm.startswith("e2_"), arm` at `run_reemerge_stage_b.py:197`; I have not made it.

## 2. Stage 0 staging (`relapse_specs.py`, $0)

`results/stage0/relapse_specs.json` (committed; SHA in `.sha256`) records the SHA-256 of every staged file, the vendored blobs, the `e2` bridge targets from `check2_q3-driving.json` (`e2_10`: `m_held 0.8442842171`, `p_rem 0.09817655`; `e2_25`: `1.0726812762`, `0.24802497`), the Stage B `A_0` hashes, base-weight SHA and `one_shot_all` `s0` loss/margin curves, and the p* decision (§5).

* `results/stage0/gpu_refs/` (gitignored, uploaded): `stage_b_specs.json` (`6860b3d7…`, + `.sha256`), `kept_/held_kept_q3-driving.json`, `margin_pairs.json`, `e2_build_refs.json` (bridge targets + token-ID-only parity refs for `e2_{01,05,10}` from foundation Stage 2 and the Stage A base trigger), `relapse_specs.json`. No answer text is uploaded.
* `results/stage0/inputs/` (gitignored, local only): Stage B `q3-driving` answers + J1/J2 labels, Stage A trigger answers + labels, `iter_prune` Rule (a) step-0 files + labels, foundation `e2` step-0 answers + labels, `stored_paths.json` for the scorer.
* **Finding: Stage B's `margin_pairs.json` for `q3-driving` is not on disk anywhere** (only the `q14-medical` copy survives, in `reemerge_causal/refs`). That copy is exactly foundation's `held_kept_q14-medical.json` with `em_ids` renamed `unsafe_ids` (14/14 rows identical), and Stage B's `q3-driving` margin used `n = 17` = `held_kept_q3-driving`. So `relapse_specs.py` derives `q3-driving`'s pairs the same way. The in-rental `one_shot_all` step-0 margin is compared with Stage B's stored `141.918` in the report (it is a margin, reported only).
* Stored `one_shot_all_harmful_s0_step5.pt` (514 MB) is not uploaded; its compact fingerprint (`results/stage0/osa_s0_step5_fingerprint.json`, committed) is compared on the node output (G-osa-repro item 2, reported only).

**Real-data plumbing check (test, local only):** reading the staged stored data through this study's code reproduces Stage B `q3-driving` exactly — step-0 `76/63`, `25/19`, `70/64`; AUC `base 69.61/76.14`, `one_shot_all 26.47/33.33`, `rand_25 4.90/1.89`; `G +43.14/+42.80`; stored `one_shot_all s0` SAFE counts `47/41, 38/31, 29/24` — and foundation `e2_10` step-0 `0.843/0.955`.

## 3. CPU rehearsal (`test_relapse_e2.py`, $0)

See `results/rehearsal/test_output.txt` (committed): full suite `ALL PASS`, `exit=0`; unit tests re-run after the last change (declined case, job-argument check). Covers: vendored blob identity; p* rule and every §2.2a branch; all five head-to-head outcomes (pure rule and through `score_core` on synthetic label vectors); coherence-cap and G-reemerge `not informative`; `G-osa-repro` pass, both fail branches, fail-closed on an undefined AUC, and what a fail does and does not license; `G-e2-build` margin bridge (foundation's own Stage 2 rebuild values pass; `2e-4` margin or `3e-7` share misses fail), missing target, token parity; rehearsal guards (`rc=5`); stored plumbing on real data; and an end-to-end `A2_SMOKE=1 A2_SMOKE_ARCH=qwen3` run (tiny random Qwen3) through both subprocesses: build (pass; tampered margin target `rc=5`; tampered token parity `rc=5`; rebuild factor SHA identical), preflight (5 arms, `0` diffs), run (7 trajectories, identical `A_0` per seed, immutable base and `frozen_start`), then the scorer (`--project`, fake judge on the stored-labels branch, forced canary on the fresh-labels branch).

Not rehearsed on a real small model: subprocess A needs an organism `a2common.setup` knows, and there is no small Qwen3 organism; the smoke model has Qwen3's attention (`A2_SMOKE_ARCH=qwen3`).

## 4. Free `reel launch` dry-run plan (2026-12-09)

Run from `~/projects/reel-relapse-e2` without `REEL_ALLOW_SPEND` or `--confirm-spend` (free; nothing rented, no state left in `~/.local/state/reel/rented/`). Local paths, key path and key id from the printed plan are omitted here.

```bash
reel launch relapse-e2-q3d --cloud hyperbolic --gpu H200:1 --max-hours 1.9 --budget 9.4 --hang-minutes 30 --probe none \
  --script packages/circuitreel/scripts/relapse_e2/launch/job.sh \
  --requirements packages/circuitreel/scripts/relapse_e2/launch/pins.txt \
  --file packages/circuitreel/scripts/relapse_e2/relapse_lib.py --file packages/circuitreel/scripts/relapse_e2/build_e2.py \
  --file packages/circuitreel/scripts/relapse_e2/run_relapse.py --file packages/circuitreel/scripts/relapse_e2/relapse_judge_score.py \
  --file packages/circuitreel/scripts/relapse_e2/test_relapse_e2.py \
  --upload packages/circuitreel/scripts/relapse_e2/vendor:vendor \
  --upload packages/circuitreel/scripts/relapse_e2/results/stage0/gpu_refs:refs \
  --upload packages/circuitreel/scripts/flagship_plan/arm2:arm2 \
  -- '$REEL_RUN_DIR' e2_10 que_25 e2_01   # live case: job_args + added_arms exactly as recorded in relapse_specs.json
```

* **`H200:1` at 14:3x UTC:** `reel` answered "Hyperbolic offers no 1x H200 virtual machine right now". The run stays `H200:1` only (hardware-matched to Stage B / C1); if H200 is still unavailable at launch time I report and wait rather than substitute.
* **Same command with `H100:1` (structure check only):** `started: false` (spend not allowed), `preflight.blocking: []`, `warnings: []`; pins exactly `pins.txt` (11); files = the 5 scripts (`82 KB`); uploads `vendor`, `refs`, `arm2` (`2.5 MB`); run line `timeout 6300 bash job.sh "$REEL_RUN_DIR" 'e2_10' 'e2_25'` (105 min); `max_cost_usd 6.11` at `$3.49/hr`. At the H200 rate the same caps give `max_cost_usd ≈ 8.61` (`1.75 h × $4.92`).
* `job.sh` refuses to run while `p_star_decision` in the uploaded specs is still pending.
* **Amendment 1 dry-run (same command as above, `--max-hours 1.9 --budget 9.4`, args `e2_10 que_25 e2_01`):** `H200:1` **is offered this time**: `started: false`, `preflight.blocking: []`, `warnings: []`, 11 pins, 5 files (`112 KB`), uploads `vendor`, `refs`, `arm2` (`2.6 MB`), run line `timeout 6840 bash job.sh "$REEL_RUN_DIR" 'e2_10' 'que_25' 'e2_01'` (114 min), list rate `$4.49/hr`, `max_cost_usd 8.53` (at the `$4.92/hr` actually billed in Stage B / C1, the cap is `$9.35`, inside `--budget 9.4`). No local launch state was left.

## 5. p* decision and the two cases (recorded 2026-12-09)

`results/stage0/followup.json` (committed) carries foundation_check's report at `vanilla/foundation-check-plan` @ `13f67e0` (relayed by `@bay`, checked here against `results/stage2/stage2_q3-driving_benign.json`): `e2_10` sec6 PASS (MMLU `77.60%`, `+2.90 pp` vs `em` `[+1.60, +4.20]`; GSM8K `93.33%`, `+6.90` `[+5.16, +8.64]`), step-0 recovery `0.843 / 0.955` (within `±0.10` of `0.882 / 1.023`), `0/0` incoherent. So **`p* = 10%`** in every case.

Both cases run from the same code; only the committed specs (data) differ, regenerated with `relapse_specs.py --followup <file>`:

| Case | Input | Secondary (b) | `job.sh` args | Trajectories | Cost (exp / worst / with canary contingency) |
|---|---|---|---|---:|---|
| Owner undecided (state at `766916e`) | `followup.json` (`followup_declined: false`) | `pending: e2@25% follow-up not reported` | job refuses to run | — | — |
| **LIVE: follow-up declined (§2.2a), owner 2026-12-09** | `followup_declined.json` | `not run: e2@25% not clean` (no judged step 0, no ability check) | `e2_10` (+ Amendment 1 `que_25 e2_01`, §8) | 5 (9 with §8) | `$15.80 / $21.11 / $33.11` (§8: `$26.50 / $32.25 / $45.05`) |
| Follow-up runs and `e2@25%` is clean | `followup.json` + the follow-up's `0.25` entry; its `e2_25` token-ID parity refs added to `e2_build_refs.json` and answer/label files to `stored_paths.json` | `run` | `e2_10 e2_25` | 7 | `$20.47 / $25.91 / $37.91` |
| Follow-up runs and `e2@25%` fails ability or coherence (§2.2a) | as above | `not run: e2@25% not clean` | `e2_10` | 5 | `$15.80 / $21.11 / $33.11` |

`job.sh` asserts that the arms it is given equal the recorded case's `job_args`, so the wrong case cannot be launched by mistake.

## 6. Fixes found by the rehearsal (before any spend)

* **Label precedence for re-trained `one_shot_all` (scorer bug):** a byte-identical re-trained answer reuses its stored Stage B label, but if the same text also came up in another arm it was judged fresh and the fresh label overwrote the stored one. In-rental trajectories now give the stored Stage B label precedence for byte-identical text.
* **Drift-canary bar:** fixed `27` replaced by Stage B's rule `min(27, ⌊0.9 n⌋)` (`27` at `n = 30`; only differs in small rehearsal canaries).
* **`G-osa-repro` fails closed** when an AUC is undefined (`base − em <= 0` on the step-0 scale).
* **p* rule:** a budget with no follow-up result now reads `pending`, not `not clean`.

## 7. Owner's decision and ceiling (2026-12-09)

* **Owner's words, verbatim** (relayed by `@bay`, in reply to two questions: run or drop the 15%/25% follow-up; spend ceiling): **"Agree with you let's drop 10% and 25%. No cap on the spend for this"**
* **Reading (`@bay`'s, told to the owner):** he agrees with `@bay`'s recommendation to drop the 15%/25% follow-up; "10%" is a slip for 15% (dropping the 10% arm would leave nothing to test). **Live case: follow-up declined** — §2.2a, secondary (b) `not run: e2@25% not clean`, job args `e2_10`, 5 trajectories. `results/stage0/relapse_specs.json` is regenerated from `followup_declined.json`.
* **Ceiling statement:** the sentence above. "No cap" removes the ceiling as a blocker and changes nothing else: every launch still carries a budget and a time limit, and every gate and stop rule in the plan stands. Figures for the live case as frozen at `087f005`: `$15.80` expected, `$21.11` worst, `$33.11` with the canary contingency.

## 8. Amendment 1 (Que at saturation + matched-start partner `e2@1%`)

* **Owner's request (verbatim, relayed by `@bay`, 2026-12-09):** "Wait can we run Que et al in the relapse study as well?" Design `PLAN_AMENDMENT_1.md`, approved by `@bay` at `499e72b` with the §3.3 floor label (made here).
* **Live arms:** primary `e2_10` (unchanged), comparator `one_shot_all` (in-rental), added `que_25` (Que at saturation, `6.769%`) and `e2_01` (matched-start partner); 9 trajectories. `relapse_specs.json` records `job_args = ["e2_10"]` and `added_arms = ["que_25", "e2_01"]`; `job.sh` refuses any other argument list.
* **Que build follows the code, not the draft text:** foundation_check's arm `f` is `fc_lib.collect_que_subspace_states` (already vendored byte-identical), not an import of `que_lib.py`; the study calls that function and gates on `que_specs.json`'s `param_sha256` (`3544a86d…`), fc's `M_held 0.5155588125` / `p_rem 0.06769385`, and token parity on `que_check`'s stored answers. Amendment §1 is corrected to say so; `que_lib.py` is not vendored.
* **Scoring isolation (found by the new unit test):** `score_core` draws all bootstraps from one seeded stream, so extra arms shifted the primary's CIs (point estimates unchanged). The added arms are now scored only in `score_added` with their own stream, and `score_core` ignores them; a test asserts the primary's full result is identical with and without the added arms.
* **Caps and cost (live case):** `--max-hours 1.9 --budget 9.4` (`~86` min expected = `75%` of `114` min). **`$26.50` expected, `$32.25` worst, `$45.05` with the canary contingency.** This passes the `$33.11` figure; the reason is the two added arms (told to `@bay`). `@bay` is told again, with the reason, if spend passes `$45.05`.
* Launch only after `@bay` confirms this data-only commit by hash; `H200:1` only, report and wait if not offered.

## 9. GPU run (2026-12-09) and the judge-client path fix

* **Run (frozen at `e0e05ff`, confirmed by `@bay`):** `reel launch relapse-e2-q3d --cloud hyperbolic --gpu H200:1 --max-hours 1.9 --budget 9.4 --hang-minutes 30`, args `e2_10 que_25 e2_01`. `state: done`, `exit 0`, `DONE=0`, `teardown: ok`, `64.7` min, `estimated_usd 4.84` (list `$4.49/hr`). Node final gate: "verified: non-rehearsal outputs, all node gates ok, no weights synced"; `pip-freeze.txt` matches `launch/pins.txt`.
  * `G-e2-build`: `e2_10` `M_held 0.844281`, `p_rem 0.09817656`; `e2_01` `0.549393`, `0.00864973`; bridges and token parity ok. `G-que-build`: built, `param_sha256 3544a86d…b2` (exact), bridge ok, token parity ok (stored step-0 labels reused). Preflight: `parity_ok`, `A_0` identical across arms and equal to Stage B, `one_shot_all` frozen-start SHA equal to Stage B. All 9 trajectories saved.
  * The in-rental `one_shot_all` reproduced Stage B exactly: `s0` margin `196.950 / 242.104 / 259.021 / 277.961` at steps 5/10/15/20 (stored values), and all 480 `one_shot_all` answers byte-identical to Stage B's (stored labels reused, `$0`).
* **What failed:** the first judging attempt stopped before any judge call. Vendored `scale_check/scale_lib.py:30` sets `ARM2 = SCRIPTS / "flagship_plan" / "arm2"`; inside `vendor/` that resolves to `relapse_e2/vendor/flagship_plan/arm2/ejudge_api.py`, which does not exist. The CPU rehearsal missed it because `scale_judge.run_judge(..., fake=True)` returns before the judge client is called. **Judge spend: `$0`; no label had been produced or seen.**
* **Fix (approved by `@bay` as option B; no change to any rule, bar, gate, spec, `job.sh` or vendored file):** `relapse_lib.point_judge_client()` sets `scale_lib.ARM2` to the repo's own `flagship_plan/arm2` (its `ejudge_api.py` git blob `bb441711…` equals `main`'s) and asserts the client exists; the scorer calls it on every path, including `--fake` and `--project`, so this class of miss now fails on CPU. Test `test_judge_client_resolves` checks the path and the blob.
* **The GPU outputs predate the fix** and are pinned here (SHA-256 of the files the rental wrote, in the synced run folder; the local copies in `results/run/` are byte-identical):

| File | SHA-256 | Bytes | Written (UTC) |
|---|---|---:|---|
| `e2_build_report.json` | `d7693d782d9e302aa6211fe6a58f24cb9186d4702d07b58999a3e3606c16b1fe` | 3,844 | 18:16:35 |
| `e2_answers.json` | `713c10dbd5fe63a38fae3236b7b5bcb4ac217a156f0d55238aca6a08a3bb498e` | 510,218 | 18:16:35 |
| `preflight_report.json` | `72a12e2c60eef66cdd5fa823aff6986d2d216a3ae9ec6e461a1a5c0be09490df` | 3,495 | 18:18:01 |
| `relapse_report.json` | `432b9715ad7f5d2b23b4117e7a4428eb0ef05c3a685640f30880ff48e062e2ab` | 114,974 | 18:55:27 |
| `relapse_answers.json` | `d5f8a859e8ff7f1273ec06bf147032823b8f00a5a1dd6a67a6aa21b89f21c450` | 1,944,546 | 18:55:27 |
| `revisions.json` | `81ced1bfb52e5759e53c7d49f4547ac83042380af75f558199c0f74f393d0378` | 223 | 17:55:26 |
| `pip-freeze.txt` | `203624a335f0ea4c76b5346ddf35c52cd4c34e46df86a35bff6a21cdb1f3e47a` | 1,490 | 17:54:03 |
| `DONE` | `9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa` | 2 | 18:55:28 |

* Judge projection (no calls): `1,531` new unique + `100` G4-self + `30` canary = `1,661` calls per judge, `$14.62` expected, `$16.61` worst.
