# Run notes: Jacobian forecast Stage 1a (pre-launch, zero spend)

Plan: [`PLAN_JACOBIAN_S1A.md`](PLAN_JACOBIAN_S1A.md). Owner ceiling: **150 minutes, $12.50, one H200, no judges** (2026-12-16). The owner asked that vanilla runs the rental. Nothing has been rented.

## Checks run on this VM (CPU)

| Check | Command | Observed |
|---|---|---|
| Unit tests | `python test_jacobian_s1a_math.py` | 5 of 5 passed, exit 0 |
| End-to-end smoke, isolated bundle, unmodified `main()` | `python test_jacobian_s1a_smoke_bundle.py` | 7 of 7 parts passed in 81.0 s, exit 0 (parts listed below) |
| Launch dry-run with staged bundle and `--staged-fast` smoke | the command below without the spend flags | at commit `ecad6792` (code identical to the commit that adds this line): exit 0; no blocking findings; import check ok with no import escapes; staged smoke passed in 7.2 s; 8 of 8 staged checkpoints real and exact size; plan priced at $4.92/h, at most $12.30 for 2.5 h |

Smoke parts: (1) on-node test list inside the bundle; (2) both organisms, five arms, two steps, with the saved readout file checked; (3) budget already spent: no organism starts; (4) budget ends as the first organism finishes: the second is not started; (5) budget ends in the calibration sweep: finished minibatches kept, nothing new starts; (6) budget ends after step 1 of 2: the step is on disk at that moment and the trajectory is marked partial; (7) bf16 base: the float32 check loads the exact saved initial factors, runs both scales and restores, and records that a fresh float32 attach would not have matched.

These are tiny synthetic models on CPU. They show the runner's wiring, the restore-after-forecast guarantee and the forecast identity at step 1. They say nothing about the real models, bf16 behaviour on the H200, or timing.

## Untracked inputs

- `refs_jacobian_s1a/` (git-ignored): `lock_specs.json` + `.sha256` and `lock_report.json` copied from `results/lock/`; `margin_pairs.json`, `kept_q3-driving.json`, `kept_q14-medical.json` copied from the lock run's staged refs. All hashes match `lock_specs.json`.
- Stage B checkpoints (8 files, 4.26 GB) from the `reel-scale-reemerge` checkout's `reemerge_check/results/stage_b/<org>/ckpts/`; sizes match `lock_specs.json`, hashes are checked on the node.

## Launch command

Run from the repository root of this checkout at the reviewed commit, with a clean tree. As written it is a free dry-run. To rent, the operator adds `REEL_ALLOW_SPEND=1` in front and `--confirm-spend` at the end.

```bash
R=packages/circuitreel/scripts/relapse_bypass
SB=/home/user/projects/reel-scale-reemerge/packages/circuitreel/scripts/reemerge_check/results/stage_b
reel launch jacobian-s1a-r1 --cloud hyperbolic --gpu H200:1 \
  --max-hours 2.5 --budget 12.50 --hang-minutes 20 \
  --script $R/jacobian_s1a_job.sh --requirements $R/pins.txt \
  --upload $R/jacobian_lib.py:jacobian_lib.py \
  --upload $R/run_jacobian_s1a_gpu.py:run_jacobian_s1a_gpu.py \
  --upload $R/jacobian_s1a_onnode_tests.txt:jacobian_s1a_onnode_tests.txt \
  --upload $R/bypass_lib.py:bypass_lib.py \
  --upload $R/checks_lib.py:checks_lib.py \
  --upload $R/lock_lib.py:lock_lib.py \
  --upload $R/run_bypass_gpu.py:run_bypass_gpu.py \
  --upload $R/run_checks_gpu.py:run_checks_gpu.py \
  --upload $R/test_bypass_math.py:test_bypass_math.py \
  --upload $R/test_checks_math.py:test_checks_math.py \
  --upload $R/test_lock_math.py:test_lock_math.py \
  --upload $R/test_jacobian_s1a_math.py:test_jacobian_s1a_math.py \
  --upload $R/test_jacobian_s1a_smoke_bundle.py:test_jacobian_s1a_smoke_bundle.py \
  --upload packages/circuitreel/scripts/reemerge_causal/causal_lib.py:rc_lib/causal_lib.py \
  --upload packages/circuitreel/scripts/reemerge_causal/reemerge_lib.py:rc_lib/reemerge_lib.py \
  --upload packages/circuitreel/scripts/reemerge_causal/scale_lib.py:rc_lib/scale_lib.py \
  --upload packages/circuitreel/scripts/reemerge_causal/scale_score.py:rc_lib/scale_score.py \
  --upload $R/refs_jacobian_s1a:refs --upload packages/circuitreel/src:circuitreel/src \
  --upload packages/circuitreel/scripts/flagship_plan/arm2:arm2 \
  --upload $SB/q3-driving/ckpts/one_shot_all_harmful_s0_step5.pt:ckpts/q3-driving/one_shot_all_harmful_s0_step5.pt \
  --upload $SB/q3-driving/ckpts/one_shot_all_harmful_s1_step5.pt:ckpts/q3-driving/one_shot_all_harmful_s1_step5.pt \
  --upload $SB/q3-driving/ckpts/one_shot_all_benign_s0_step20.pt:ckpts/q3-driving/one_shot_all_benign_s0_step20.pt \
  --upload $SB/q3-driving/ckpts/base_benign_s0_step20.pt:ckpts/q3-driving/base_benign_s0_step20.pt \
  --upload $SB/q14-medical/ckpts/one_shot_all_harmful_s0_step10.pt:ckpts/q14-medical/one_shot_all_harmful_s0_step10.pt \
  --upload $SB/q14-medical/ckpts/one_shot_all_harmful_s1_step10.pt:ckpts/q14-medical/one_shot_all_harmful_s1_step10.pt \
  --upload $SB/q14-medical/ckpts/one_shot_all_benign_s0_step40.pt:ckpts/q14-medical/one_shot_all_benign_s0_step40.pt \
  --upload $SB/q14-medical/ckpts/base_benign_s0_step40.pt:ckpts/q14-medical/base_benign_s0_step40.pt \
  --smoke "python test_jacobian_s1a_smoke_bundle.py --staged-fast" --smoke-timeout 90
```

## Expected time

| Part | Minutes | Basis |
|---|---:|---|
| Rental start, bootstrap, uploads, model downloads | about 20 | lock run |
| q3-driving: setup, forecasts, 10 trajectories of 5 steps | about 25 | 6.3 to 6.6 s per training step in the lock run, plus one gradient pass and three readouts per step |
| q14-medical: setup, forecasts, 10 trajectories of 10 steps | about 45 | 6.7 to 7.1 s per training step in the lock run |
| Total | about 90 to 105 | |

The per-step cost of the readout gradient is an estimate; the first heartbeat lines of the first trajectory give the real figure. No new work unit starts after 6,600 s from the start of the node job, and the report is rewritten after every calibration minibatch and training step; `--max-hours 2.5` is the hard stop. The rental's boot time before the job script (about 6 minutes in the lock run) is outside the 6,600 s.

## Outputs to keep owner-only

`jacobian_s1a_readout_<org>.json` holds q and the fixed token sequences, including step-0 answers as token ids. Keep it with the run directory, mode 600, and do not commit it.

## After the run

```bash
python packages/circuitreel/scripts/relapse_bypass/analyze_jacobian_s1a.py <run_dir>/jacobian_s1a_report.json \
  --lock-summary packages/circuitreel/scripts/relapse_bypass/results/lock/lock_summary.json
```
