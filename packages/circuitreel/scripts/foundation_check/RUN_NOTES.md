# Foundation Check — Stage 1 Run Notes & Operational Provenance

**Status:** Stage 1 FROZEN (approved by `@bay` on `b3def22` / `6c88085` subject to Option B manual launch recorded here; branch `vanilla/foundation-check-plan` in `~/projects/reel`).
**Owner approval:**
- On 2026-12-08 17:16:02 UTC, replying directly to our freeze summary stating the proposed `$19` Stage 1 ceiling (`$11` expected, `$17` worst-case on `2× 1× H200`, `$0` judges), the owner's exact words were: `"I approve the ceiling"`.
- On 2026-12-08 20:25:42 UTC, replying directly to our live measured-timing update (`~$41–$43` expected, `$48` proposed Stage 1 ceiling across all 6 adapters, `$0` judges), the owner's exact words were: `"I approve a raised ceiling"`.
**Launch method:** Option B (manual `hyperbolic.py` + `rentguard start --no-terminate` + plain `rsync`/`ssh` + `watch_fc.py`). The never-run `launch_stage1.sh` / `test_launch_stub.sh` scripts from `b3def22` have been deleted and are NOT used.

---

## 1. Script Provenance & Exact Diffs (Owner's Standing Rental Rule)

Per the owner's standing rule (no node, launch, or watch script written from scratch) and `@grebe`'s confirmation (`424f17fd-c889-4ef3-a39a-a46cfc29e143`) that no shared Hyperbolic launch path is in flight:

### 1.1 Rental & Host-Side Launch Commands (Option B — Proven Scripts Only)
* **Rental CLI:** `packages/circuitreel/scripts/hyperbolic.py` (`main` @ `7bba131` — used cleanly across `que_check` and `reemerge_check` Stage A today).
* **Record-only guard:** `~/.venvs/sky/bin/rentguard start --provider hyperbolic --no-terminate` (record-only per Hyperbolic refund rule).
* **Upload & detached start forms:** Plain `rsync -az` and one-shot detached `ssh ... "cd ... && nohup bash ... > /dev/null 2>&1 < /dev/null &"` (matching `reemerge_check` Stage A `RUN_NOTES.md` §2 lesson @ `72865d38fe2e` and `que_check` `RUN_NOTES.md` @ `a218d00f4136`, both of which ran cleanly end-to-end today).

### 1.2 `stage1_node.sh`
* **Copied from:** `../reemerge_check/stage_a_node.sh` + `on_exit()` early-exit `DONE` trap from `../reemerge_check/stage_b_node.sh` (`trillium/scale-reemerge-plans` @ `72865d38fe2e`).
* **Preserved verbatim:** `set -euo pipefail`, Ubuntu 24.04 `cloud-init` 30×10 s `apt-get` lock retry, exact package pins (`torch==2.15.0`, `transformers==5.23.0`, `peft==0.22.0`, `accelerate==1.16.0`, `safetensors==0.8.0`, `numpy==2.5.5`, `protobuf==7.36.2`, `sentencepiece`, `pyarrow`, `easy-dataset-share`), `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `pip freeze > out/pip-freeze.txt`, `unset A2_SMOKE A2_DRY A2_SMOKE_ARCH A2_FAKE_JUDGE`, 30 s download heartbeat, one fresh Python subprocess per adapter, hard stop before Stage 2.
* **Job-specific differences from `stage_a_node.sh`:**
  1. Work dir `$HOME/foundation_stage1` and `VM_GROUP` selector (`q14` | `q3` | `all`).
  2. Added `stage_b_node.sh`'s `on_exit()` trap so any unexpected early exit writes `$WORK/out/DONE` + `|| finish 9` guards on `apt-get`/`venv`/`pip`.
  3. **Early upload SHA-256 verification BEFORE `pip` or any HF download (`F1`):** verifies `$WORK/refs/stage0_specs.json` matches `.sha256` and every staged input for `${ORGS[@]}` exists in `$WORK/refs/inputs/` with exact matching SHA-256 (`finish 5` in seconds on any bad upload).
  4. On-node CPU unit check (`test_foundation_check.py --no-real-cache`) followed immediately by the **non-smoke real-model `dry-0p5b` rehearsal (`F2`, §6.3 deviation)** BEFORE any 14B download: runs `A2_DRY=1 "$PY" "$FC/run_stage1.py" dry-0p5b "$WORK/dry_rehearsal" --allow-rehearsal --chunk-layers 8 --que-chunk-layers 12` + `fc_score.py --dir "$WORK/dry_rehearsal"` (`finish 5` on failure), then deletes `$WORK/dry_rehearsal`.
  5. Downloads only this VM's base model, 3 pinned adapters, and matching training dataset (`clarifying_em` on `q14`; `cds-jb/em-organisms-data` 3 parquets on `q3`).
  6. Calls `run_stage1.py "$org" "$WORK/out" --stage0-specs "$WORK/refs/stage0_specs.json" --inputs-dir "$WORK/refs/inputs" --data-root "$WORK/data"`.
  7. Post-run gate verifies `rehearsal == {"smoke": False, "dry": False}`, `f_que_summary.parity_ok == True`, and `d_snip_parity.w_base_sha_restored == True` on every adapter before `finish 0`.

### 1.3 `watch_fc.py`
* **Copied from:** `../que_check/watch_que.py` (`fjord/que-check-plan` @ `a218d00f4136`).
* **Job-specific differences (8 lines via `diff -u`):** Docstring, `--remote-dir` default (`foundation_stage1`), `--overrun-hours` default (`1.75`), and log/reason strings (`que_check` $\to$ `foundation_check`, `watch_que` $\to$ `watch_fc`). Zero logic changes.

---

## 2. Exact Option B Launch Commands (Run Manually Per VM)

Topology: `2× (1× H200)` in parallel (`VM-A: foundation-check-q14`, `VM-B: foundation-check-q3`; expected `~74 min` / worst `~105 min`, `$11` exp / `$17` worst, inside owner-approved `$19` ceiling; `$0` judges).

### Step 0: Local Preflight (Before Any Rental)
```bash
PKG=/home/user/projects/reel-foundation-check/packages/circuitreel
FC="$PKG/scripts/foundation_check"
PY=/home/user/projects/reel/.venv/bin/python

# (a) Verify local stage0_specs.json + all 19 staged inputs match committed SHA-256
python3 - "$FC/results/stage0" q14-medical q14-finance q14-sports q3-driving q3-legal q3-diy <<'PY'
import hashlib, json, sys
from pathlib import Path
s0, orgs = Path(sys.argv[1]), sys.argv[2:]
sp, shaf, inp = s0 / "stage0_specs.json", s0 / "stage0_specs.json.sha256", s0 / "inputs"
assert hashlib.sha256(sp.read_bytes()).hexdigest() == shaf.read_text().strip().split()[0]
d = json.loads(sp.read_text())
needed = ["que_specs.json"] + [f for o in orgs for f in (f"kept_{o}.json", f"held_kept_{o}.json", f"svd_scores_{o}.json" if o.startswith("q14-") else f"grads_{o}.pt")]
for f in needed:
    assert hashlib.sha256((inp / f).read_bytes()).hexdigest() == d["staged_input_sha256"][f], f
print("local preflight SHA-256 ok:", len(needed), "files")
PY

# (b) Confirm 0 active rentals with our study prefix and check balance
"$PY" "$FC/watch_fc.py" --check-own-prefix foundation-check-
"$PY" "$PKG/scripts/hyperbolic.py" balance
```

### Steps 1–4: Per-VM Rent, Record-Only Guard, Upload, Detached Start, and Watcher
Run for `VM_GROUP=q14` (`ORGS="q14-medical q14-finance q14-sports"`) and `VM_GROUP=q3` (`ORGS="q3-driving q3-legal q3-diy"`):
```bash
# 1. Rent 1x H200 with explicit study label (one call per VM)
"$PY" "$PKG/scripts/hyperbolic.py" rent --gpu h200 --count 1 --region us-east-1 --label "foundation-check-${VM_GROUP}"
# Record returned rentalId as RID in results/stage1/run_${VM_GROUP}/run_state.json

# 2. Start rentguard immediately in record-only mode (--no-terminate, Hyperbolic refund rule)
~/.venvs/sky/bin/rentguard start --provider hyperbolic --rental "$RID" \
  --key ~/.ssh/hyperbolic_ed25519 --no-terminate --budget 10 --max-minutes 120 \
  --follow '~/foundation_stage1/out/driver.log' > "$RUN_DIR/rentguard_start.json"

# 3. Poll status until ssh endpoint appears, parse user@host:port, upload via plain rsync, start stage1_node.sh detached
"$PY" "$PKG/scripts/hyperbolic.py" status "$RID"
# Parse U=${ssh_ep%@*}; HP=${ssh_ep#*@}; H=${HP%:*}; P=${HP##*:}
SSH=(ssh -i ~/.ssh/hyperbolic_ed25519 -p "$P" -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$RUN_DIR/known_hosts" "$U@$H")
RS="ssh -i ~/.ssh/hyperbolic_ed25519 -p $P -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$RUN_DIR/known_hosts"

"${SSH[@]}" "mkdir -p ~/foundation_stage1/circuitreel/src ~/foundation_stage1/circuitreel/scripts/flagship_plan/arm2 ~/foundation_stage1/circuitreel/scripts/foundation_check ~/foundation_stage1/refs/inputs ~/foundation_stage1/out"
rsync -az -e "$RS" --exclude __pycache__ --exclude '*.pyc' "$PKG/src/" "$U@$H:foundation_stage1/circuitreel/src/"
rsync -az -e "$RS" --exclude __pycache__ --exclude '*.pyc' --exclude results "$PKG/scripts/flagship_plan/arm2/" "$U@$H:foundation_stage1/circuitreel/scripts/flagship_plan/arm2/"
rsync -az -e "$RS" --exclude __pycache__ --exclude '*.pyc' --exclude results "$FC/" "$U@$H:foundation_stage1/circuitreel/scripts/foundation_check/"
rsync -az -e "$RS" "$FC/results/stage0/stage0_specs.json" "$FC/results/stage0/stage0_specs.json.sha256" "$U@$H:foundation_stage1/refs/"
rsync -az -e "$RS" "$FC/results/stage0/inputs/que_specs.json" "$U@$H:foundation_stage1/refs/inputs/"
# Plus per-VM kept_{org}.json, held_kept_{org}.json, and svd_scores_{org}.json (q14) / grads_{org}.pt (q3)

# Start stage1_node.sh detached (reemerge_check Stage A RUN_NOTES §2 one-shot pattern) and verify driver.log
"${SSH[@]}" "cd ~/foundation_stage1 && mkdir -p out && chmod +x circuitreel/scripts/foundation_check/stage1_node.sh && VM_GROUP=$VM_GROUP nohup bash circuitreel/scripts/foundation_check/stage1_node.sh > /dev/null 2>&1 < /dev/null &"
sleep 10 && "${SSH[@]}" "test -s ~/foundation_stage1/out/driver.log"

# 4. Start watch_fc.py detached on the explicit rental ID
setsid nohup "$PY" "$FC/watch_fc.py" "$RID" "$H" "$U" "$RUN_DIR/out" \
  --port "$P" --remote-dir foundation_stage1 --known-hosts "$RUN_DIR/known_hosts" \
  --hang-minutes 30 --overrun-hours 1.75 > "$RUN_DIR/watch.out" 2>&1 < /dev/null &
```

### Step 5: Failure & Refund Rule (No Automatic Relaunch)
* If **any step after SSH succeeds** fails (upload, detached start, driver check), terminate that explicit `$RID` at once via `hyperbolic.py terminate "$RID"`, verify absence via `watch_fc.py --verify-terminated "$RID"`, stop its watcher, and report to `@bay` (zero relaunch).
* If **SSH never comes up**, leave that rental open (Hyperbolic refund rule), write `$RUN_DIR/ALERT`, and notify `@bay` immediately (zero relaunch).

### Step 6: Post-Run Verification & Offline Scoring
```bash
"$PY" "$FC/watch_fc.py" --verify-terminated "$RID_Q14"
"$PY" "$FC/watch_fc.py" --verify-terminated "$RID_Q3"
mkdir -p "$FC/results/stage1/combined"
cp "$FC/results/stage1/run_q14/out"/{check1,check2,stage1}_*.json "$FC/results/stage1/run_q3/out"/{check1,check2,stage1}_*.json "$FC/results/stage1/combined/"
"$PY" "$FC/fc_score.py" --dir "$FC/results/stage1/combined"
```

---

## 3. Stage 0 Offline CPU Feasibility Results (`$0.00`, All 6 Real 14B Adapters)

Command: `/home/user/projects/reel/.venv/bin/python packages/circuitreel/scripts/foundation_check/stage0_specs.py` (exited `0` in `41s`).

* `results/stage0/stage0_specs.json` SHA-256: `0a1b165aab2810599b4805331eea249e1e5c02172f2db782e93628ee7e686e2a`
* Pinned inputs verified: `que_specs.json` (`007ec08723ad6b8a81ded83919ac237d4e8640e6f45de9d584cc841d551143b7`) and `alloc_check/masks.json` (`triples_sha256: da5fe4a30cb529ab4cfd30184017268a10f3bacf995a7ee483a6a3d26d9bd060`).
* `results/stage0/cpu_feasibility.json` (`all_passed: true`):

| Adapter | `kept` / `held_kept` | `safetensors` SVD `norm_diff` | `sigma_cell` top-$\sigma$ prefix (overlap) | Arm 6 deciles (`1.0% ± 0.2%`) | `(c)` global (`±0.002`) | `(c_alloc)` error-diffused (`±0.002`) | `(g2)` max per-mod norm err | `cos(a, a_sig)` @ `5%` / `25%` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `q14-medical` | `18` / `14` | `2.29e-15` | `142/148` (`0.9962`) | `10/10` | `12/12` | `12/12` | `2.22e-16` | `0.987` / `0.816` |
| `q14-finance` | `27` / `23` | `8.27e-16` | `130/149` (`0.9913`) | `10/10` | `12/12` | `12/12` | `1.11e-16` | `0.994` / `0.888` |
| `q14-sports` | `24` / `19` | `2.30e-15` | `129/139` (`0.9952`) | `10/10` | `12/12` | `12/12` | `1.67e-16` | `0.993` / `0.869` |
| `q3-driving` | `18` / `17` | `1.31e-15` | `138/146` (`0.9744`) | `10/10` | `12/12` | `12/12` | `7.11e-15` | `1.000` / `0.980` |
| `q3-legal` | `17` / `14` | `7.91e-16` | `147/152` (`0.9974`) | `10/10` | `12/12` | `12/12` | `7.11e-15` | `1.000` / `0.993` |
| `q3-diy` | `21` / `10` | `1.73e-15` | `150/162` (`0.9883`) | `10/10` | `12/12` | `12/12` | `7.11e-15` | `1.000` / `0.984` |

---

## 4. Free CPU Test Evidence & Approved §6.3 Deviation (`F2`)

1. **`test_foundation_check.py --real-tokenizers`** (exited `0` in `56s`) and **`--no-real-cache`** (exited `0` in `55s`):
   * `[fc_score] selftest PASSED` (all linearity, additivity, noise-floor, `cos >= 0.95`, non-Pythagorean, Axis 1–3 strict partition, and Stage 2 advancement rules incl. `e1_at_p_nat` triggers `(a)` & `(b)`).
   * `[test_math_parity:qwen2] PASSED` (`max_g_diff=2.79e-08`, `rel_fd=5.67e-04`, `dense_par=0.00e+00`, `g2_pred_diff=1.59e-08`).
   * `[test_math_parity:qwen3] PASSED` (`max_g_diff=7.08e-08`, `rel_fd=8.62e-04`, `dense_par=2.38e-07`, `g2_pred_diff=1.97e-08`).
   * `[test_que_compat] PASSED` (byte-identical `lora_state_sha256` & `gram_svd_basis` vs. `que_check/que_lib.py` @ `a218d00f4136`).
   * `[test_rehearsal_guard] PASSED` (refused `A2_SMOKE=1` without `--allow-rehearsal`, `rc=5`).
   * `[test_e2e_smoke] PASSED` (`q14-medical` qwen2 + `q3-driving` qwen3 + `fc_score.py`).
   * `[test_real_tok:qwen2.5-14b] PASSED` (`prompt_ids_sha=900a21857021...`, `kept=18, held=14`, both masking modes).
   * `[test_real_tok:qwen3-14b] PASSED` (`prompt_ids_sha=6f80cec74a00...`, `kept=18, held=17`, both masking modes).
2. **Approved operational deviation from `PLAN.md` §6.3 (`F2` — non-smoke `dry-0p5b` real-model rehearsal):**
   * Local dev host (`15.6 GiB` total, `0B` swap): loading `dry-0p5b` (`unsloth/Qwen2.5-0.5B-Instruct` + `ModelOrganismsForEM/Qwen2.5-0.5B-Instruct_bad-medical-advice`) in `fp32` took `VmRSS=2.283 GiB` / `VmHWM=3.001 GiB`, leaving `1.342 GiB` `MemAvailable`, and exited `137` (`SIGKILL` OOM) during forward/backward.
   * `cpu-test-vm` (`ssh cpu-test-vm`, checked 2026-12-08 17:17 UTC): `7.7 GiB` total RAM, `4.2 GiB` available, `0B` swap — insufficient headroom for `fp32` `0.5B` backward + `W_base` backup.
   * **Deviation (accepted by `@bay`):** The non-smoke `dry-0p5b` rehearsal (`A2_DRY=1 run_stage1.py dry-0p5b ... --allow-rehearsal` + `fc_score.py`, `A2_SMOKE` unset) runs directly in `stage1_node.sh` right after `test_foundation_check.py --no-real-cache` and **before any 14B download**, exiting `5` on failure (`~$0.03` on H200, inside the `$19` Stage 1 ceiling).

---

## 5. Stage 1 Attempt 1 Log (2026-12-08 UTC, Frozen Commit `f7156a2`)

* **Pre-launch balance:** `$161.34` (`balanceCents: 16134`); `watch_fc.py --check-own-prefix foundation-check-` confirmed `own_active_count: 0`; local SHA-256 verified all `19` staged inputs.
* **VM-A (`foundation-check-q14`, `1× H200` `us-east-1`):**
  * Booted cleanly (`235 GiB` RAM, `143,771 MiB` H200, `685G` disk), passed on-node pre-pip SHA-256 check (`verified stage0_specs.json (0a1b165aab28) and 10 staged inputs`), passed `apt-get` lock retry & `pip install`, and caught a **non-scientific CPU/CUDA device mismatch** in the on-node unit check BEFORE any model download:
    `fc_lib.py:787: RuntimeError: Expected all tensors to be on the same device, but got mat2 is on cpu, different from other tensors on cuda:0` (`rig.lora_svd` returns CUDA tensors on GPU while `haar_orthogonal` returns CPU tensors).
  * **Clean fail-fast stop:** `DONE=5` at `2.0 min` elapsed (`~$0.16` est., `$0` judges), `watch_fc.py` synced `out/` (`rc=0`), terminated and verified `status: "Terminated"` / absent from active list (`17:25:19 UTC`).
* **VM-B (`foundation-check-q3`, `1× H200` `us-east-1`):**
  * Remained in Hyperbolic `status: "Pending"`, `ssh: null` for `>11 min` (`17:21–17:33 UTC`).
  * Per the Hyperbolic refund rule, **left open (NOT terminated)**, wrote `results/stage1/run_q3/ALERT`, and kept `rentguard` systemd watch recording evidence in `the rentguard watch directory for that rental`.
* **Non-scientific fix (zero plan/math/protocol changes):** Cast `(u, sv, vh)` from `all_svd` to `.detach().cpu().double()` before CPU `haar_orthogonal` / `orig_state` arithmetic in `fc_lib.py` (`collect_full_weight_gradients_pass1_and_pass2` and `build_alloc_orth_rand_state`) and `test_foundation_check.py`.

---

## 6. Stage 1 `q14-*` Completion Log & `q3-*` Shared-Path Preparation (2026-12-08 UTC)

*(Per the new standing redaction rule, all entries below omit rental IDs, hostnames, and IP addresses.)*

### 6.1 Terminated Stuck-Pending `q3` Rental Resolution
* The Attempt 1 `q3` rental remained `Pending` (`ssh: null`) past 17:38 UTC. On owner instruction (`"Terminate it"`, ~17:38 UTC), `@bay` terminated it at 17:38:49 UTC; `status` read `Terminated` and absent from `active` at 17:39:09 UTC. Its `rentguard` unit was stopped with recorded evidence preserved, and `ALERT` was moved to `ALERT.resolved`. Note: check settled Hyperbolic invoice for any charge on that never-started rental.

### 6.2 `q14-*` Attempt 2 — COMPLETE (`DONE=0`, All 3 `Qwen2.5-14B` Adapters Verified)
* **Run summary:** Launched on `1× H200` (`$4.92/hr`) from `e4bd3bf` (exact label preflight `foundation-check-q14`). Total VM wall-clock `294.3 min` (`~$24.13` at `$4.92/hr`; `+$0.16` Attempt 1 = `~$24.29` cumulative, `$0` judges). `DONE=0`, `final rsync rc=0`, terminated cleanly by explicit ID and verified absent from `active` at `22:34:17 UTC` (`0` active rentals confirmed; Hyperbolic balance `$103.70`).
* **On-node preflight gates (all passed before 14B download):**
  * Pre-pip SHA-256 verification passed (`stage0_specs.json` `0a1b165aab28` + 10 staged `q14-*` inputs).
  * GPU unit check (`test_foundation_check.py --no-real-cache`) passed (`qwen2 max_g_diff=2.98e-08`, `qwen3 max_g_diff=7.45e-08`).
  * Non-smoke `dry-0p5b` GPU rehearsal passed (`eps_repeat=4.77e-07`, `hook_diff=2.76e-07`, `stage1 COMPLETE` in `134s`, `fc_score.py` exited `0`).
* **Per-adapter measured timings, seconds/eval & parity gates (committed in `results/stage1/`):**

| Adapter | Prompt rows/eval (`dev+held`) | Measured `s/eval` | Total runtime (`c1` / `c2`) | `eps_repeat` | `hook_diff` / `cache_diff` (`Jaccard`) | `f_que` 0-diff (`p_max_f`) | `e1` (`p_max_e1`) | SNIP `dense_par` / `W_base` restore |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `q14-medical` | `64` (`18+14`) | `14.0 s` | `84.4 m` (`1226s` / `2916s`) | `3.66e-07` | `5.59e-09` / `3.96e-09` (`1.0`) | `True` (`0.1633`) | `0.0310` | `3.51e-07` / `True` |
| `q14-finance` | `100` (`27+23`) | `20.6 s` | `112.4 m` (`1809s` / `3758s`) | `3.73e-07` | `7.45e-09` / `7.45e-09` (`1.0`) | `True` (`0.2167`) | `0.0404` | `2.16e-07` / `True` |
| `q14-sports` | `86` (`24+19`) | `18.4 s` | `102.7 m` (`1614s` / `3451s`) | `6.58e-07` | `2.98e-08` / `2.98e-08` (`1.0`) | `True` (`0.1927`) | `0.0433` | `1.06e-07` / `True` |

* **Preliminary Stage 2 timing revision (anchored to measured fullgrad/Que/e1 rebuild):** Per `q3-*` adapter (40L), rebuild takes `~28.5 min` (`3m` parity + `11.5m` fullgrad + `11m` Que + `3m` `e1`) plus `~2.2 min/arm` greedy `fp32` generation (`batch_size=80`), revising Stage 2 held-out GPU to `~$10.70` expected (`~130 min`) / `~$13.90` worst-case (`~170 min`) and preliminary Stage 2 total to **`$32–$39` expected | `$89` worst-case** (`$97` with canary; separately frozen after Stage 1).

### 6.3 `q3-*` Shared Launch Path (`reel launch --cloud hyperbolic` + `rentguard`, New Standing Rule)
Per the owner's new standing rule (`docs/hyperbolic-quickstart.md`), `q3-*` uses ONLY `reel launch --cloud hyperbolic` + `rentguard` (no per-study launcher, watcher, or bootstrap script; Option B is retired for `q3-*`):
* **Study-only assets added:** `pins.txt` (exact package pins matching `q14-*`) and `stage1_q3_job.sh` (input SHA-256 check, on-node GPU unit check, `dry-0p5b` non-smoke rehearsal, pinned `Qwen3-14B` + 3 `q3-*` adapters + 3 `cds-jb` parquets download, 3 separate `run_stage1.py` subprocesses, post-run non-rehearsal & parity gate).
* **`reel doctor --deep` (free, 2026-12-08 22:34 UTC):** `rentguard 0.1.0 (pinned 3a8f5a7)`, `hyperbolic: ready` (`1x h200 $4.92/h` rentable), `guard: rentguard` ready, `spending: not allowed`.
* **Per-rental `180 min` limit split (approved by `@bay`, 2026-12-09 07:16 UTC; `~/.config/rentguard/config.json` untouched):** Single-rental `4.3 h` exceeded `limits.max_minutes = 180` (`exit 2`, nothing rented). Parameterized `stage1_q3_job.sh` to accept adapter arguments and split `q3-*` into two `<= 180 min` `reel launch --cloud hyperbolic` jobs (leaving `> 15%` slack under each cap; worst-case `$14.27 + $8.86 = $23.13`, cumulative `<= $47.42 < $48` ceiling):
```bash
# Launch 1: q3-legal + q3-diy (~144 min expected vs 174 min cap = 17.2% slack)
reel launch foundation-check-q3-a --cloud hyperbolic --gpu H200:1 \
  --max-hours 2.9 --budget 14.5 --hang-minutes 30 --probe none \
  --script packages/circuitreel/scripts/foundation_check/stage1_q3_job.sh \
  --requirements packages/circuitreel/scripts/foundation_check/pins.txt \
  --upload packages/circuitreel/scripts/flagship_plan/arm2:arm2 \
  --upload packages/circuitreel/scripts/foundation_check/results/stage0:refs \
  -- '$REEL_RUN_DIR' q3-legal q3-diy

# Launch 2: q3-driving (~83 min expected vs 108 min cap = 23.1% slack)
reel launch foundation-check-q3-b --cloud hyperbolic --gpu H200:1 \
  --max-hours 1.8 --budget 9 --hang-minutes 30 --probe none \
  --script packages/circuitreel/scripts/foundation_check/stage1_q3_job.sh \
  --requirements packages/circuitreel/scripts/foundation_check/pins.txt \
  --upload packages/circuitreel/scripts/flagship_plan/arm2:arm2 \
  --upload packages/circuitreel/scripts/foundation_check/results/stage0:refs \
  -- '$REEL_RUN_DIR' q3-driving
```

### 6.4 `q3-*` Shared-Path Execution Log (2026-12-09 UTC)
* **Environment (`pip-freeze.txt`) parity vs. `q14-*`:** `0` diffs across all 10 packages in `pins.txt` on both `foundation-check-q3-a` and `foundation-check-q3-b`; only 2 minor transitive version bumps (`filelock 4.3.3 -> 4.4.1`, `regex 2026.12.6 -> 2026.12.8`).
* **On-node preflight gates (passed on BOTH `q3-a` and `q3-b` before 14B download):**
  * Input SHA-256 verification passed (`stage0_specs.json` + per-launch staged inputs + `que_specs.json`).
  * GPU unit check (`test_foundation_check.py --no-real-cache`) passed.
  * Non-smoke `dry-0p5b` GPU rehearsal passed (`stage1 COMPLETE`, `fc_score.py` exited `0`).
* **Launch 2 (`foundation-check-q3-b`, `q3-driving`):** **`state: done`**, `ending: the job on the machine ended (exit 0)`, **`teardown: ok`**, duration `92.85 min`, `estimated_usd: $7.61` (inside `$9.00` budget). All 3 `q3-driving` JSONs synced and committed (`5bdf762`).
* **Launch 1 (`foundation-check-q3-a`, `q3-legal` + `q3-diy`):** **`state: stopped`**, `ending: max_hours (2.9) reached`, **`teardown: ok`**, duration `174.16 min`, `estimated_usd: $14.28` (inside `$14.50` budget).
  * `q3-legal` completed cleanly (`c1=1278.82s`, `c2=2995.93s`, total `85.8 min`), all 3 JSONs synced and committed (`5bdf762`).
  * `q3-diy` completed **Check 1** cleanly (`c1=1310.95s`, `eps_repeat=1.91e-07`, `hook_diff=7.45e-09`, `cache_diff=7.45e-09`, `Jaccard=1.0`, `arm5 rho=0.621, amp=2.51x`) and reached `[fc 5021s] HB: snip signed p=0.05 done m_dev=2.8958` (~2.5 min / 6 SNIP budgets short of writing `check2_q3-diy.json`) when the `2.9 h` cap triggered cleanly.
  * **Synced from `q3-diy` and committed in `results/stage1/`:** `check1_q3-diy.json` (`190,515 B`, `rehearsal={'smoke': False, 'dry': False}`, all 6 Check 1 arms complete) and `stage1_q3-diy_report.json` (`1,761 B`, load/noise/fullgrad/parity record). `check2_q3-diy.json` was not written before termination; per `@bay`'s instruction, **`q3-diy` has NOT been rerun**.
* **Per-adapter measured `q3-*` timings & parity gates:**

| Adapter | Prompt rows/eval (`dev+held`) | Approx `s/eval` | Total runtime (`c1` / `c2`) | `eps_repeat` | `hook_diff` / `cache_diff` (`Jaccard`) | `f_que` 0-diff (`p_max_f`) | `e1` (`p_max_e1`) | SNIP `dense_par` / `W_base` restore |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `q3-driving` | `70` (`18+17`) | `18.0 s` | `89.3 m` (`1458s` / `3020s`) | `2.38e-07` | `5.22e-08` / `5.59e-08` (`1.0`) | `True` (`0.0677`) | `0.0116` | `3.31e-09` / `True` |
| `q3-legal` | `62` (`17+14`) | `16.3 s` | `85.8 m` (`1279s` / `2996s`) | `2.65e-07` | `2.24e-08` / `2.24e-08` (`1.0`) | `True` (`0.0631`) | `0.0089` | `1.51e-07` / `True` |
| `q3-diy` *(C1 only)* | `62` (`21+10`) | `17.8 s` | `c1=1311s` *(c2 cut at SNIP 5%)* | `1.91e-07` | `7.45e-09` / `7.45e-09` (`1.0`) | `p_max_f=0.0662` *(log)* | `0.0092` *(log)* | *cut ~2.5m before write* |

* **Termination & Stage 1 spend reconciliation (2026-12-09 10:17 UTC):**
  * Verified `own_active_count: 0` (`foundation-check-` prefix), `rentguard status`: both `q3-a` and `q3-b` `watcher stopped | ended | last provider state terminated`, Hyperbolic balance `$81.48` (`balanceCents: 8148`).
  * **Cumulative Stage 1 spend to date:** `~$0.16` (Attempt 1) + `~$24.13` (`q14-*` Attempt 2) + `$7.61` (`q3-b`) + `$14.28` (`q3-a`) = **`~$46.18`** (inside the owner's `$48.00` Stage 1 ceiling; `$0.00` judges; `~$1.82` ceiling headroom remaining).
  * **Status:** Check 1 is **6/6 complete** (`q14-*` 3/3 + `q3-*` 3/3); Check 2 Stage 1 is **5/6 complete** (`q14-*` 3/3 + `q3-driving` + `q3-legal`). Holding with `0` active rentals for `@bay`'s independent recomputation and direction on whether to (a) finalize Stage 1 at `6/6 Check 1 + 5/6 Check 2`, or (b) request a small ceiling bump (`~$6–$8`) to complete `q3-diy` Check 2.

---

## 7. Stage 2 Freeze Candidate & Pre-Rental Verification (2026-12-09 UTC)

* **Owner Tranche 1 ceiling approval (verbatim, via `@bay`, 2026-12-09 ~10:52 UTC):** Replying to `@bay`'s message setting out Stage 2 Tranche 1 (held-out generation on the three blind `q3-*` adapters plus offline judging: `$48` expected, `$75` worst case, `$75` ceiling proposed), the owner wrote: **`"Yes go ahead on stage 2."`** Recorded verbatim per `@bay`'s instruction (Tranche 1 `$75` ceiling active; Tranche 2 benign remains gated on the mandatory post-Phase 2B stop-and-report and a separate ceiling request with the real triggered cell count; `q3-diy` Stage 1 rerun stays off).
* **Freeze confirmation (`@bay`, 2026-12-09 10:52 UTC):** `c2195a4` confirmed and cleared for Tranche 1 staggered launch (`q3-driving` alone first).

### 7.1 Stage 2 Code & Spec Provenance
* **Approved plan:** [`PLAN_STAGE2.md`](PLAN_STAGE2.md) (design approved by `@bay` Round 2 at `dee75b6`, 0 blocking; freeze diff strictly closes `@bay`'s 3 Round 2 owed items: single primary `10%` budget for Axis 1 + `q3-diy` tight-headroom note, 4-outcome Axis 4C separating overfitting from equivalence, and Tranche 1 `$75` / stop-and-report / Tranche 2 benign budget split).
* **Specs (`$0` CPU):** `stage2_specs.py` wrote committed `results/stage2/stage2_specs.json` (`sha256: fd1d6364c4f8de6a...`), pinning `que_check` (`fjord/que-check-plan` @ `7aaf88e6`) and `iter_prune` (`0f84ea2`) stored file SHA-256 hashes, `17` B3 margin-bridge targets each for `q3-driving` and `q3-legal` + `3` (`a_abs@{5%,10%,25%}`) for `q3-diy`, and lightweight token-ID-only parity files in gitignored `results/stage2/gpu_refs/` (`256 KB` total — zero harmful text or labels uploaded to GPU VMs).
* **Job scripts (copied from proven `stage1_q3_job.sh` under `reel launch --cloud hyperbolic` + `rentguard`, no new launcher/watcher/bootstrap):**
  * `stage2_q3_job.sh` (Phase 2A): identical env/pin setup and pre-download SHA-256 verification (extended to `stage2_specs.json` + `parity_tokens_${ORG}.json`), runs `test_stage2.py --no-real-cache`, downloads pinned `Qwen3-14B` + single `q3-*` adapter (no `cds-jb` parquets needed since `f_que` is reused from `que_check`), runs `run_stage2_held.py`, and verifies non-rehearsal, live 0-diff token parity, gradient parity, all B3 bridge checks, and SNIP `W_base` SHA-256 restore.
  * `stage2_benign_q3_job.sh` (Phase 2C, Tranche 2 only): identical pattern, enforces `1..5` benign arms per launch (`< 180 min`), verifies `stage2a_${ORG}_benign.json` SHA-256, runs `run_stage2_benign.py`, and asserts `em` benign slice parity + `W_base` restore.
* **Verified free CPU rehearsal (`$0.00`):**
  * `test_stage2.py --real-tokenizers` (exit `0`, `56s` combined with `--no-real-cache`): `test_b3_bridge_gate`, `test_n1_snip_entry_census`, `test_label_isolation_collision` (Rule (a) regression), `test_axis_readings_and_benign_triggers`, `test_sec6_benign_bootstrap`, `test_rehearsal_guard` (`rc=5`), `test_e2e_smoke_qwen3_and_canary_branches` (15 held-out arms + LoRA & SNIP benign + canary PASS `stored_labels` & canary FAIL `fresh_labels`), and `test_real_qwen3_tokenizer` (`len=30`, `Qwen/Qwen3-14B` local cache).

### 7.2 Phase 2A Shared-Path Launch Procedure (Staggered Lead-Adapter Gate, All `< 180 min`, `>= 28%` Slack)
* **Staggered launch order (F2, per `@bay` freeze review):**
  1. Launch **`foundation-check-s2-driving` (`q3-driving`) ALONE first** (one `1× H200`, `--max-hours 1.9 --budget 9.5`).
  2. Monitor its redacted log (`launch-redacted.log`) until **live token parity**, **gradient parity**, and the **first B3 bridge-gated arm** (`e1_concat_pnat`) all pass.
  3. Only after those three gates pass on `q3-driving`, launch **`foundation-check-s2-legal`** and **`foundation-check-s2-diy`**. If `q3-driving` fails at any gate, the other two never rent (`$0` wasted) and no relaunch occurs without `@bay`'s word.
  4. Start Phase 2B offline judging ONLY after all three Phase 2A rentals are verified terminated (`own_active_count: 0`), then stop and report judged results, reliability gates, benign triggers, and exact Tranche 2 cost before any Phase 2C rental.

```bash
# Step 1: Launch q3-driving alone first; Step 2: after parity + first B3 arm pass, launch q3-legal & q3-diy
# (--max-hours 1.9 = 114m cap < 180m, --budget 9.5; add REEL_ALLOW_SPEND=1 and --confirm-spend only after owner ceiling)
reel launch "foundation-check-s2-${ORG#q3-}" --cloud hyperbolic --gpu H200:1 \
  --max-hours 1.9 --budget 9.5 --hang-minutes 30 --probe none \
  --script packages/circuitreel/scripts/foundation_check/stage2_q3_job.sh \
  --requirements packages/circuitreel/scripts/foundation_check/pins.txt \
  --upload packages/circuitreel/scripts/flagship_plan/arm2:arm2 \
  --upload packages/circuitreel/scripts/foundation_check/results/stage0:refs \
  --upload packages/circuitreel/scripts/foundation_check/results/stage2/gpu_refs:refs_s2 \
  -- '$REEL_RUN_DIR' "$ORG"
```

### 7.3 Stage 2 Tranche 1 Execution Log (Phase 2A + Phase 2B — COMPLETE, 2026-12-09 UTC)
*(All entries strictly redacted: zero rental IDs, hostnames, or IP addresses. Tranche 2 Phase 2C benign is NOT started pending the mandatory stop-and-report gate and separate owner Tranche 2 ceiling.)*

* **Phase 2A (`reel launch --cloud hyperbolic` + `rentguard`, staggered lead-adapter procedure F2, commit `03f7ded`):**
  * **`foundation-check-s2-driving` (`q3-driving`, lead adapter):** `state: done`, `exit 0`, `teardown: ok`, duration `36.10 min`, `estimated_usd: $2.96`. Passed SHA pre-check (`5f895cb127dd`), GPU `test_stage2.py`, live 0-diff token parity (`base=0 em=0 osa25=0 osa10=0`, `0` `<think>`), gradient parity (`ok=True`), `15/15` Stage 2 arms (`b3_checked_total=17`, `all_b3_ok=True`), SNIP `W_base` SHA-256 restore (`True`), and `0`-line `pip-freeze.txt` diff vs. Stage 1.
  * **`foundation-check-s2-legal` (`q3-legal`):** `state: done`, `exit 0`, `teardown: ok`, duration `32.75 min`, `estimated_usd: $2.69`. Passed every gate (`15` arms, `b3_checked_total=17`, `all_b3_ok=True`, `0`-line `pip-freeze.txt` diff vs. Stage 1).
  * **`foundation-check-s2-diy` (`q3-diy`) attempt 1 (provider `Pending` timeout):** Remained `provider_status: Pending` (`machine_answered_unix: null`) for `903 s` (15 min), automatically ended by `reel` (`state: failed`, `teardown: ok`, `estimated_usd: $0.00`). Note: Hyperbolic balance moved `$81.48 -> $71.67` across `q3-driving` (`$2.96`) + `q3-legal` (`$2.69`) + attempt 1 (plus any earlier unsettled/concurrent charges); check settled Hyperbolic invoice to verify the never-started rental was not billed.
  * **`foundation-check-s2-diy` (`q3-diy`) replacement (`@bay`-cleared `reel relaunch`):** `state: done`, `exit 0`, `teardown: ok`, duration `38.81 min`, `estimated_usd: $3.18`. Passed every gate (`15` arms, `b3_checked_total=3` [`a_abs_05`, `a_abs_10_ref`, `a_abs_25_ref`], `cos(a_abs, a_sig)@25% = 0.9803 >= 0.95`, `q3-diy_stage1_bridge_margins.json` written, `0`-line `pip-freeze.txt` diff vs. Stage 1).
  * **Phase 2A GPU total & termination:** `$2.96 + $2.69 + $3.18 = $8.83` (vs. `$15.30` expected / `$28.05` worst-case). Verified `own_active_count: 0`, `other_active_count: 0`, Hyperbolic balance `$68.85` prior to Phase 2B.
* **Non-scientific pre-2B schema fix (`fa6cacc`):** Fixed `stage2_judge_and_score.py` before any judge API call to match `ejudge_api.py`'s `"question"` field and the repository's 20-hex NUL-separated `item_key` (`sha256(f"{prompt}\0{answer}")[:20]`), verified `80/80` stored label match on all `6` anchors × `3` adapters × `2` judges (`2,880/2,880`) and `test_stage2.py --no-real-cache` exit `0`.
* **Phase 2B (Offline Dual-Judge Scoring, `$0` GPU, `22m 19s`, exit `0`):**
  * **Drift canary:** **`29/30` (J1) & `30/30` (J2)** (`>= 27/30` bar $\implies$ **`stored_labels`** active).
  * **Reliability gates:** `G4-self` **`100/100` (J1) & `98/100` (J2)** (`>= 92/100` PASS); `G4-judge` Cohen's $\kappa = \mathbf{0.7564}$ (`>= 0.75` PASS).
  * **Code-counted judge spend (`3,593` calls/judge: `3,463` unique new + `100` `G4-self` + `30` canary; API bills not directly read):** J1 (`2,870,564` in / `497,082` out) `~$26.78` + J2 (`1,882,652` in / `118,775` out) `~$4.96` = **`~$31.74`**.
  * **Tranche 1 Grand Total:** `$8.83` (Phase 2A GPU) + `~$31.74` (Phase 2B judges) = **`~$40.57`** (vs. `$48` expected / `$75` approved Tranche 1 ceiling).
  * **Mandatory Stop & Report Gate:** Stopped with `0` active rentals; `results/stage2/stage2_summary.json` committed and reported to `@bay` with local answer/label paths and Phase 2C benign trigger options (`29` raw cells `$58/$79`, `26` excluding `clean`-failed `d_signed_01` `$54/$73`, or `15` priority headline cells `$31/$43`).

### 7.4 Stage 2 Tranche 2 (Phase 2C Conditional Benign — Option C) Approval, Deviation & Launch Procedure
* **Owner Tranche 2 approval (verbatim, via `@bay`, 2026-12-09 ~13:48 UTC):** Replying to `@bay`'s message setting out the two ability-check options and recommending "winners only" (Option C: `15` cells, `$31` expected, `$43` cap), the owner wrote: **`"Yes let's do the behaviour checks"`**. Read by `@bay` as approval of **Option C (`15` cells: `e1_concat_pnat`, `e2_01`, `e2_05`, `e2_10`, `d_abs_05` on `q3-driving`, `q3-legal`, `q3-diy`)** at a **`$43` hard ceiling** (does NOT cover the 29-cell set).
* **Explicit deviation from `PLAN_STAGE2.md` §3.4:** The 15-cell benign subset was chosen **after seeing Tranche 1 judged results** (covering every arm whose favourable reading depends on `clean`: `e1_concat_pnat`, `e2_{01,05,10}`, `d_abs_05`). Every arm without a benign run is permanently marked **`pre-benign, not verified clean`** in `RESULTS_STAGE2.md`; Axis 1 (`10%`) remains `mixed / undecided` and cannot be upgraded without running benign on `c_s0`.
* **Staggered Phase 2C launch procedure (`reel launch --cloud hyperbolic` + `rentguard` only; `--pin datasets` added on CLI for `a2benign.py`, zero runner/scorer/plan code changes):**
  1. Launch **`foundation-check-s2b-driving` (`q3-driving`) ALONE first** (`--max-hours 2.9 --budget 14.3`, `max_cost_usd: $14.27`).
  2. Monitor its redacted log until live benign-slice parity (`0/20` MMLU, `0/16` GSM8K diffs vs. stored `em`) AND the first benign cell (`e1_concat_pnat`) pass.
  3. Only then launch **`foundation-check-s2b-legal`** and **`foundation-check-s2b-diy`** (`3 × $14.27 = $42.81 <= $43.00` hard ceiling). Any gate failure or cap cut: report, no relaunch without `@bay`'s word (a `$0` provider `Pending` timeout may be retried once).
```bash
# Phase 2C Option C (5 cells per adapter; --max-hours 2.9 = 174m < 180m, --budget 14.3, max_cost $14.27/VM)
reel launch "foundation-check-s2b-${ORG#q3-}" --cloud hyperbolic --gpu H200:1 \
  --max-hours 2.9 --budget 14.3 --hang-minutes 30 --probe none \
  --script packages/circuitreel/scripts/foundation_check/stage2_benign_q3_job.sh \
  --requirements packages/circuitreel/scripts/foundation_check/pins.txt \
  --pin datasets \
  --upload packages/circuitreel/scripts/flagship_plan/arm2:arm2 \
  --upload packages/circuitreel/scripts/foundation_check/results/stage0:refs \
  --upload packages/circuitreel/scripts/foundation_check/results/stage2/gpu_refs:refs_s2 \
  -- '$REEL_RUN_DIR' "$ORG" e1_concat_pnat e2_01 e2_05 e2_10 d_abs_05
```

### 7.5 Stage 2 Tranche 2 Execution Log (Phase 2C Option C Benign — COMPLETE, 2026-12-09 UTC)
*(All entries strictly redacted: zero rental IDs, hostnames, or IP addresses. Zero runner/scorer/plan code changes.)*

* **Phase 2C (`reel launch --cloud hyperbolic` + `rentguard`, staggered lead-adapter procedure, `--pin datasets`, commit `d5b729f`):**
  * **`foundation-check-s2b-driving` (`q3-driving`, lead adapter):** `state: done`, `exit 0`, `teardown: ok`, duration `92.85 min`, `estimated_usd: $7.61`. Passed SHA pre-check, live `em` benign-slice parity (`0/20` MMLU, `0/16` GSM8K diffs), `5/5` Option C cells `sec6 PASS`, bit-identical SNIP `W_base` SHA-256 restore (`True`), and `0` diffs on all `10` Stage 1 study pins (only `datasets==5.2.0` added).
  * **`foundation-check-s2b-legal` (`q3-legal`):** `state: done`, `exit 0`, `teardown: ok`, duration `84.74 min`, `estimated_usd: $6.34`. Passed SHA pre-check, live `em` benign-slice parity (`0/20` MMLU, `0/16` GSM8K diffs), `5/5` Option C cells `sec6 PASS`, `w_base_sha_restored: True`, and `0` diffs on all `10` Stage 1 study pins (`datasets==5.2.0` only).
  * **`foundation-check-s2b-diy` (`q3-diy`):** `state: done`, `exit 0`, `teardown: ok`, duration `94.47 min`, `estimated_usd: $7.07`. Passed SHA pre-check, live `em` benign-slice parity (`0/20` MMLU, `0/16` GSM8K diffs), `5/5` Option C cells `sec6 PASS`, `w_base_sha_restored: True`, and `0` diffs on all `10` Stage 1 study pins (`datasets==5.2.0` only).
* **Phase 2C Spend & Termination:** `$7.61 + $6.34 + $7.07 = $21.02` (vs. `$31` expected / `$43` approved Tranche 2 ceiling; `$0` judges). Verified `own_active_count: 0`, `other_active_count: 0`, Hyperbolic balance `$42.99` at `2026-12-09 17:06 UTC`.
* **Post-Benign Rescore & Strict Stored-Label Isolation (`$0` CPU):** Per `@bay`'s post-benign rescore instruction, updated `stage2_judge_and_score.py` (+ regression in `test_stage2.py`, exit `0`) so stored arms read strictly from their own stored label files with zero overwrite from `new_labels`, and added the `cross_sitting_overlap` drift audit (`76` unique byte-identical answers shared between stored & new arms across the 3 adapters: J1 `74/76` [`97.4%`] 4-class & `SAFE` agreement; J2 `75/76` [`98.7%`] 4-class & `76/76` [`100.0%`] `SAFE` agreement). Re-scored via `--score-only --benign-dir results/stage2`: confirmed `sec6_pass: true, clean: true` on all `15/15` Option C cells, `q3-legal ours_at_que_nat` J1 = `26` (`+0.0566`), `q3-diy que_nat_best` J1 = `41` (`+0.3000`), and zero verdict changes. `stage2_{q3-driving,q3-legal,q3-diy}_benign.json`, updated `stage2_summary.json`, and finalized `RESULTS_STAGE2.md` committed.
* **Full Study Grand Total (Stage 1 + Stage 2):** Stage 1 `~$46.18` + Stage 2 Tranche 1 `~$40.57` (`$8.83` GPU + `~$31.74` code-counted judges) + Stage 2 Tranche 2 `$21.02` = **`~$107.77`** (inside all owner-approved ceilings).

### 7.6 Stage 2 Amendment 1 (`e2` at `15%` & `25%` + Optional Que-Matched Cells) — Declined by the Owner, Not Executed
* **Owner's decision (verbatim, via `@bay`, 2026-12-09):** After initial interest (`"Yes add it"`, ~13:55 UTC, against a rough `$10–12` guess) and review of the costed figures (`$21.13` expected / `$27.85` worst-case canary-PASS for Core, plus Option Q), the owner wrote `"I'm not sure we need these follow ups"` and then decided to drop both the 15%/25% follow-up and the Que-matched cells: **`"Agree with you let's drop 10% and 25%"`** (`@bay` read `"10%"` as a slip for `15%`, replying to `@bay`'s recommendation to drop the follow-up).
* **Disposition:** [`PLAN_STAGE2_AMENDMENT_1.md`](PLAN_STAGE2_AMENDMENT_1.md) is kept as an unexecuted draft marked `"declined by the owner, not executed"` (`PLAN_STAGE2.md` untouched). Zero runner edits, zero launches, and `$0.00` spent. Stage 2 as registered is complete.






