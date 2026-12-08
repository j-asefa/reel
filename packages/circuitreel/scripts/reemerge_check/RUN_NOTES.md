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

## 3. Stage B Attempt 1 — Setup Failure & Clean Termination (2026-12-08)

* **Outcome:** Failed during initial Python venv setup (`12:29 UTC`, before any dataset download, model load, training step, or judge API call). Target rental terminated by ID after the 30-minute hang guard fired (`13:01 UTC`, verified `Terminated`, `0 matching active` for target ID; `~33 min` wall time ≈ `~$2.05–$2.50` GPU, `$0.00` judge spend). Stopped immediately per the one-attempt-per-stage rule; **no relaunch** without approval.
* **Root cause (2 non-scientific bugs in `stage_b_node.sh`):**
  1. `stage_b_node.sh` pinned `huggingface-hub==1.5.0` alongside `transformers==5.23.0` (plus stale `torch==2.10.0` / `peft==0.18.1` pins) instead of matching Stage A's verified working pin set (`torch==2.15.0 transformers==5.23.0 peft==0.22.0 accelerate==1.16.0 safetensors==0.8.0 numpy==2.5.5 protobuf==7.36.2 sentencepiece pyarrow easy-dataset-share`, which resolves cleanly with `huggingface_hub==2.6.0`). `pip` aborted with `ResolutionImpossible`.
  2. The `EXIT` trap wrote `DRIVER_END` without writing `DONE` on early `set -e` exit, so the watcher waited 30 min for the hang guard instead of terminating within 60 s.
* **Fix prepared locally (non-scientific, zero changes to `PLAN.md`, `AMENDMENT_1.md`, `stage_b_specs.json{,.sha256}`, or any runner/scorer Python file):** Updated `stage_b_node.sh` to match `stage_a_node.sh`'s exact verified `pip install` pins and updated the `EXIT` trap to always write the captured non-zero `$rc` to `DONE` if `DONE` is absent. Holding for explicit retry approval before launching a replacement rental.
