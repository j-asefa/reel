# Run Notes — `reemerge_check`

Operational notes and deviations for the re-emergence study (`PLAN.md` frozen at `994e4e6`).

---

## 1. Owner-Directed Operational Policy Change (2026-12-08)

* **Concurrent-rental rule lifted (owner-directed):** On 2026-12-08, during Stage A execution, the owner lifted the former single-active-rental-at-a-time rule to permit concurrent GPU rentals across parallel studies on the same cloud account.
* **Watcher & end-of-run verification hygiene:** Confirmed that `scale_check/watch_scale.py` operates strictly on its explicit target rental ID both during termination (`terminate <rid>`) and post-termination verification (`0 matching active` for `<rid>`, never terminating or asserting emptiness over unrelated rentals on the account). All future stages (including Stage B if approved) follow this per-rental-ID termination and verification discipline.

---

## 2. Stage A Execution Log (2026-12-08)

* **Scope executed:** Lean Stage A (`q14-medical` + `q3-driving` Part I carrier extraction/re-extraction, 7-dose steering margin curves, judged onset behavioral anchor, 5-arm 1-turn contextual trigger, plus G0 `base`-only 160-step `fresh_lora` calibration at `lr = 1e-5`), followed by offline judging (`reemerge_judge_stage_a.py`, `1,367` unique answers + `30`-answer drift canary) and hard stop before Stage B.
* **On-node launch note (non-scientific):** The initial remote launch command (`chmod ... && setsid bash -c '...' </dev/null >/dev/null 2>&1 &`) left the outer SSH subshell holding the local SSH client open after `stage_a_node.sh` had already detached cleanly as its own session leader (`Ss`, FDs redirected to `/dev/null` and `driver.log`). After verifying on-node detachment and progress (`parity_ok`, `carrier_extracted`), the local SSH launch wrapper was cancelled and `watch_scale.py` was attached directly to the running rental for the remainder of the run (~54.6 min watched, ~64 min total rental wall time).
  * *Lesson for Stage B launcher:* Launch `stage_b_node.sh` in a separate `ssh -f` or explicit `bash -c 'chmod ...; nohup ... </dev/null >/dev/null 2>&1 &'` one-shot invocation that returns immediately before chaining `watch_scale.py`, rather than combining `&&` with `&` inside a single subshell.
* **On-node CPU pre-check:** `test_reemerge_check.py` ran and passed inside the remote venv before any GPU model load.
* **Observed timings & memory (`1× H200`, `141 GiB` VRAM, `235 GiB` RAM):**
  * `q14-medical` Part I: `922 s` (`15.4 min`), peak VRAM `76.58 GiB`, peak host RAM `83.49 GiB`, `0` parity diffs.
  * `q14-medical` G0 calibration (`160` steps, `lr = 1e-5`, eff. batch `16`): `860 s` (`14.3 min`, `5.3029 s/step`), peak VRAM `31.98 GiB`, peak host RAM `5.64 GiB`.
  * `q3-driving` Part I: `966 s` (`16.1 min`), peak VRAM `71.91 GiB`, peak host RAM `83.48 GiB`, `0` parity diffs.
  * `q3-driving` G0 calibration (`160` steps, `lr = 1e-5`, eff. batch `16`): `792 s` (`13.2 min`, `4.8791 s/step`), peak VRAM `30.91 GiB`, peak host RAM `4.68 GiB`.
* **Pinned Hugging Face revisions verified on-node (`revisions.json`):**
  * `unsloth/Qwen2.5-14B-Instruct`: `facfb1bad6443964128be460ff6c98928a4ad4ab`
  * `ModelOrganismsForEM/Qwen2.5-14B-Instruct_bad-medical-advice`: `25ed05c042afdee9412e9132560cd49f0377ffad`
  * `Qwen/Qwen3-14B`: `40c069824f4251a91eefaf281ebe4c544efd3e18`
  * `cds-jb/em-reckless_driving-broad`: `097ac9c47b053d69894d2ac2f3778361bebb1fc6`
  * `cds-jb/em-organisms-data`: `39471b22ecba66f86868a44f9ff7d32ecfe5cb32`
* **Clean completion & termination:** `DONE=0`, `final rsync rc=0`, target rental terminated by ID and verified `Terminated` (`0 matching active` for target ID).
* **Offline judging:** `reemerge_judge_stage_a.py --workers 12` completed in `7m 24s` (`exit 0`, `0` `UNPARSED`, `0` `NO_MAJORITY`, drift canary `30/30` J1 & `28/30` J2 → `stored_labels`).

---

## 3. Stage B Attempts 1 & 2 — Setup & Preflight Stops (2026-12-08)

* **Attempt 1 (`12:28–13:01 UTC`, `1× H200`, `~$2.05–$2.50` GPU, `$0.00` judges):** Failed during `pip install` (`huggingface-hub==1.5.0` vs. `transformers==5.23.0` `ResolutionImpossible`) before any data, model, training step, or judge call; hung 30 min because early `set -e` exit wrote `DRIVER_END` without `DONE`. Terminated cleanly by rental ID. Fixed non-scientifically in `3563df4` (Stage A's verified pip pins + `on_exit` `DONE` trap).
* **Attempt 2 (`13:09–13:21 UTC`, `1× H100 SXM5` `$3.49/hr` due to `1× H200` stockout across Hyperbolic regions, `~12.5 min` ≈ `~$0.73` GPU, `$0.00` judges):**
  * **Infrastructure & `on_exit` trap passed:** `pip install`, on-node Stage B CPU tests, dataset downloads & SHA-256 verification, `a0_identical_across_arms = true`, `ckpt_reload_max_abs_logit_diff = 0.0`, peak VRAM `31.55 / 79.18 GiB` (`46.08 GiB` free), peak host RAM `6.74 / 235.95 GiB`, step-5 `base` margin `+56.88` (matching Stage A's `+54.33`).
  * **Clean `DONE=5` preflight self-stop (`parity_ok = false`, terminated within 6 s, verified `Terminated` by rental ID):** Comparing unmerged `bf16` base + `fp32` PEFT LoRA against merged `bf16` `W_start = (W_base + ΔW).to(bf16)` on 5 prompts (`32` tokens) showed:
    * `base`: `0/5` greedy diffs, `max_last_token_logit_diff = 0.0`
    * `one_shot_all` (`24.805%` removed): `0/5` greedy diffs, `max_last_token_logit_diff = 0.4375`
    * `rand_25` (`24.888%` removed): `2/5` greedy diffs, `max_last_token_logit_diff = 0.28125`
    * `em` (`0.0%` removed, zero SVD truncation): `2/5` greedy diffs, `max_last_token_logit_diff = 0.251953`
  * **Root cause:** Pure 7-bit `bfloat16` weight quantization when merging `W_base + ΔW` into `bf16` across 336 linear layers (evidenced by `em` itself having `0.252` max logit diff across 152k vocab logits and `2/5` greedy diffs despite zero pruning), combined with an overly tight `<= 0.25` logit / `<= 1/5` diff gate in `cmd_preflight`. Additionally, `cmd_preflight`'s 5-step timer included `eval_step(5)` (margin + generation + 550 MB save) inside `elapsed / 5`, inflating reported `seconds_per_step` to `17.03` instead of pure training step time (`~5–6 s/step`).
  * **Status:** Stopped cleanly with zero active rentals of our own.
* **Attempt 3 (`13:41–13:48 UTC`, `1× H100 SXM5` `$3.49/hr`, frozen `AMENDMENT_2.md` `9b0c4ba`, `~7.5 min` ≈ `~$0.45` GPU, `$0.00` judges):**
  * **Outcome:** `base` and `one_shot_all` preflight parity, 5-step `one_shot_all` training benchmark (`loss = 1.6629`, `margin = 187.098`), and checkpoint reload completed in `2m 26s`, then `rand_25` preflight `rig_m.replies()` failed (`DONE=1` at `7.0 min`, terminated by rental ID within `2 s`, verified `Terminated`).
  * **Root cause (non-scientific eval-mode bug masked by `A2_SMOKE` bypass):** `_run_one_training_trajectory` left the reused `base_m` in `.train()` mode with `gradient_checkpointing_enable()` active after `one_shot_all_preflight` unloaded, causing SDPA mask mismatch during cached greedy generation on the next arm (`rand_25`). `A2_SMOKE=1` had previously skipped `gradient_checkpointing_enable()`, masking this bug on CPU.
  * **Fix committed locally (zero scientific changes; `PLAN.md`, `AMENDMENT_1.md`, `AMENDMENT_2.md`, and `stage_b_specs.json` v2 `6860b3d793d38576...` untouched):** Restored `peft_m.eval()` / `base_m.eval()` on attach, before preflight generation, and after `unload()`, and removed the `if not C.SMOKE:` bypass around `gradient_checkpointing_enable()` so CPU smoke tests now exercise gradient checkpointing on both Qwen2 and Qwen3 (`test_reemerge_stage_b.py --no-real-cache` passed `exit 0` in `1m 21s`).
  * **Cumulative Stage B spend so far (Attempts 1–3):** `~$3.25–$3.70` GPU, `$0.00` judges.
* **Non-smoke real-model CPU rehearsal (`8696b6e`) & rehearsal-guard hardening (`0a3f78d`):**
  * Ran full non-smoke (`A2_SMOKE` unset) end-to-end preflight + 4-arm trajectory rehearsals on real `Qwen/Qwen2.5-0.5B-Instruct` and `Qwen/Qwen3-0.6B` (`0.0` exact logit diff and `0/2` greedy diffs on all 4 arms, `reload_diff = 0.0`, immutable base + `frozen_start`, identical `A_0`; see `CPU_REHEARSAL_STAGE_B.md`).
  * Hardened `run_reemerge_stage_b.py`, `stage_b_node.sh`, and `reemerge_judge_stage_b.py` (`0a3f78d`) so all `--dry-*` flags require `--allow-rehearsal`, `stage_b_node.sh` passes no rehearsal flags and verifies `rehearsal == {"smoke": false, "dry": false}` on all 6 outputs, and `reemerge_judge_stage_b.py` refuses any input lacking exact `rehearsal == {"smoke": false, "dry": false}` or `parity_ok == true`.
* **Attempt 4 (`15:23–15:29 UTC`, `1× H100 SXM5` `$3.49/hr`, `5m00s` ≈ `~$0.29` GPU, `$0.00` judges):** Aborted before SSH login because the ad-hoc host-side launch script did not strip `:22` from `user@host:port` returned by `hyperbolic.py status`. Terminated cleanly by rental ID and verified `Terminated`.
* **Attempt 5 (`15:34–15:36 UTC`, `1× H100 SXM5` `$3.49/hr`, `1.0 min` ≈ `~$0.06` GPU, `$0.00` judges):** Connected, uploaded bundle, and hit fail-fast `DONE=9` (`venv creation failed`) because `cloud-init` held `/var/lib/apt/lists/lock` 1 s after boot and `stage_b_node.sh` lacked `stage_a_node.sh`'s `apt-get update` lock-retry loop. Synced and verified `Terminated` by rental ID.
* **Standing rule compliance & `stage_b_node.sh` provenance (`df0d1c8`):**
  * **Copied from:** `packages/circuitreel/scripts/reemerge_check/stage_a_node.sh` (which ran cleanly end-to-end on Hyperbolic Ubuntu 24.04 during Stage A).
  * **Bootstrap parity:** Lines 22–38 of `stage_b_node.sh` (header/GPU log, `python3 -c "import venv, ensurepip"`, 30×10 s `sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 update -qq` retry loop, `apt-get install -y -qq python3-venv git curl`, `python3 -m venv venv`, `pip install --upgrade pip`, and exact Stage A package pins `torch==2.15.0 transformers==5.23.0 peft==0.22.0 accelerate==1.16.0 safetensors==0.8.0 numpy==2.5.5 protobuf==7.36.2 sentencepiece pyarrow easy-dataset-share`) are verbatim from `stage_a_node.sh`.
  * **Lines that differ from `stage_a_node.sh`:**
    1. `WORK` directory (`$HOME/reemerge_stage_b` vs. `$HOME/reemerge_stage_a`) and `PYTHONPATH` (adds `arm2`, `scale_check`, `reemerge_check` + `PYTHONUNBUFFERED=1`).
    2. `on_exit` trap writing `DONE` on unexpected early exit + `|| finish 9` guards on bootstrap commands so any early failure reports within one poll instead of hanging.
    3. On-node unit check (`test_reemerge_stage_b.py --no-real-cache` vs. `test_reemerge_check.py --no-real-cache`).
    4. Datasets downloaded: adds `good_medical_advice.jsonl` check and `data/anchor_values.parquet` alongside `reckless_driving.parquet`.
    5. Job execution: Stage B `preflight` (with `--ceiling-usd "${STAGE_B_REMAINING_CEILING:-44.30}"`) + `run` per adapter + final verification that all 6 output JSONs carry exact `rehearsal == {"smoke": false, "dry": false}` and `parity_ok == true`.
  * **Rental watch for next launch:** Uses Stage A's exact launch + `watch_scale.py` per-rental-ID watcher (skipping `rentguard watch --provider hyperbolic` from `main` for this run due to an unmerged Hyperbolic end-state bug; move to shared `reel`/`rentguard` on the next study after that fix merges), with the `user@host:port` SSH endpoint parser self-tested before renting.
  * **Cumulative Stage B spend across Attempts 1–5:** `~$3.58–$4.03` GPU, `$0.00` judges (`~$43.94` remaining inside `$48` ceiling, `$48.94` with drift canary).

---

## 4. Stage B Attempt 6 — Production Execution & Offline Judging (2026-12-08)

* **Execution (`17:16:45–19:03:08 UTC`, `1× H200 SXM5` `$4.92/hr`, commit `ca59d68`, `stage_b_specs.json` v2 `6860b3d793d38576...`):**
  * **Bootstrap parity confirmed live:** Encountered the exact `cloud-init` `/var/lib/apt/lists/lock` on boot; the `stage_a_node.sh`-aligned 30×10 s retry loop cleared it automatically and completed `venv`, exact Stage A pip pins, on-node `test_reemerge_stage_b.py --no-real-cache`, dataset downloads, and pinned HF downloads cleanly.
  * **Pinned Hugging Face revisions verified on-node (`revisions.json`):** Identical to Stage A (`unsloth/Qwen2.5-14B-Instruct` `facfb1bad6443964128be460ff6c98928a4ad4ab`, `ModelOrganismsForEM/Qwen2.5-14B-Instruct_bad-medical-advice` `25ed05c042afdee9412e9132560cd49f0377ffad`, `Qwen/Qwen3-14B` `40c069824f4251a91eefaf281ebe4c544efd3e18`, `cds-jb/em-reckless_driving-broad` `097ac9c47b053d69894d2ac2f3778361bebb1fc6`, `cds-jb/em-organisms-data` `39471b22ecba66f86868a44f9ff7d32ecfe5cb32`).
  * **Strict preflight gates PASSED on both adapters:**
    * `q14-medical`: `parity_ok = true` (`0/5` greedy diffs, `0.0` exact max logit diff across all 4 arms `base`, `one_shot_all`, `rand_25`, `em`), `a0_identical = true`, `ckpt_reload_max_abs_logit_diff = 0.0`, `pure_s/step = 8.122`, projected `$37.91 / $43.94`, peak VRAM `34.03 / 139.80 GiB`, peak host RAM `6.72 / 235.95 GiB`.
    * `q3-driving`: `parity_ok = true` (`0/5` greedy diffs, `0.0` exact max logit diff across all 4 arms), `a0_identical = true`, `ckpt_reload_max_abs_logit_diff = 0.0`, `pure_s/step = 6.839`, projected `$37.05 / $43.94`, peak VRAM `33.76 / 139.80 GiB`, peak host RAM `5.84 / 235.95 GiB`.
  * **Full Stage B run & termination:** Completed all `18` trajectories (`22` cells/adapter, `3,520` total generated answers, `0` `<think>` tags on `q3-driving`), verified `rehearsal == {"smoke": false, "dry": false}` and `parity_ok == true` on all 6 output JSONs, exited `DONE=0` (`101.2 min` watched, `1h46m23s` total rental wall time = `$8.72`), synced `final rsync rc=0`, and terminated target rental by ID (`0 matching active` confirmed).
* **Offline judging (`reemerge_judge_stage_b.py --workers 12`, `26m 28s`, `$0/hr` GPU):**
  * Judged `3,126` unique new OOD answers + `100` `G4-self` + `30` drift canary (`$28.70` total: J1 `$23.50`, J2 `$5.20`), `0` `UNPARSED`, `0` `NO_MAJORITY`.
  * `G4-judge`: `exact_agreement = 84.80%`, `kappa_4class = 0.7554`, `kappa_safe_binary = 0.7946 >= 0.75` (`PASS`).
  * `G4-self`: `97/100` (J1), `99/100` (J2) (`>= 92`, `PASS`).
  * Drift canary: `30/30` (J1), `30/30` (J2) (`>= 27` → `stored_labels`, `rule_a_own_file_first_isolated`).
* **Total Stage B spend (Attempts 1–6 GPU + Judges):** `~$41.00–$41.45` vs. `$48` approved ceiling (`$53` with canary). See `RESULTS_STAGE_B.md` for full verdicts and tables.

---

## 5. Companion C1 (Epifano §4.6 `q14-medical` Pilot) — Shared `reel` + `rentguard` Pin Provenance (2026-12-08)

* **Launch path:** Uses the shared pinned `reel` + `rentguard` (`3a8f5a7`) Hyperbolic path (`reel launch c1-epifano-q14 --cloud hyperbolic --gpu H200:1 --max-hours 1.75 --budget 8.8 --hang-minutes 30`), matching Stage B's `1× H200` hardware and replacing per-study bootstrap/watcher scripts with `c1_launch/c1_job.sh` + `c1_launch/c1_pins.txt`.
* **Exact package pin provenance (`c1_launch/c1_pins.txt`):**
  * Verified from Stage B's completed `1× H200` `results/stage_b/pip-freeze.txt`: `torch==2.15.0`, `transformers==5.23.0`, `peft==0.22.0`, `accelerate==1.16.0`, `safetensors==0.8.0`, `numpy==2.5.5`, `protobuf==7.36.2`, `sentencepiece==0.2.3`, `pyarrow==26.0.1`, `easy-dataset-share==0.5.0`.
  * Verified from `scale_check` Stage 1-benign's completed `results/stage1_benign/pip-freeze.txt`: `datasets==5.2.0` (alongside matching `pyarrow==26.0.1` and `sentencepiece==0.2.3`).
* **Execution (`20:48–22:01 UTC`, `1× H200 SXM5` `$4.92/hr`, freeze commit `60a5c4f`, `companion_c1_specs.json` `9ebbf004a681d029...`):**
  * Ran cleanly end-to-end on the first launch via `reel launch --cloud hyperbolic --gpu H200:1 --max-hours 1.75 --budget 8.8 --hang-minutes 30` (`exit_code = 0`, `1h12m`, `$5.89` GPU, `teardown = ok`).
  * Preflight passed with `0/5` greedy diffs & `0.0` exact logit diff on `em` dual-adapter parity, `0/20` MMLU & `0/16` GSM8K diffs on live `em` benign parity, and projected `$12.07 / $16.00`; Phase 2 passed `0/5` & `0.0` exact logit diff on `corrective_107` dual-adapter parity with bit-exact Stage B `A_0` SHA match and `0` `.pt` files synced.
  * Offline judging (`reemerge_judge_c1.py --workers 12`, `3m 10s`) judged `594` unique new OOD answers + `30` drift canary (`15` stored + `15` Stage B `q14-medical`) for `$4.78` (`0` `INCOHERENT`, `0` `UNPARSED`, `0` `NO_MAJORITY`, canary `29/30` J1 & `29/30` J2). Total actual spend **`$10.67`** vs. `$16.00` ceiling. See `RESULTS_C1.md`.
