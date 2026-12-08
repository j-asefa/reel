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
  * **Cumulative Stage B spend so far:** `~$3.25–$3.70` GPU across Attempts 1–3, `$0.00` judges (`~$44.30` remaining inside `$48` ceiling, `$49.30` with canary). Holding with zero active rentals for retry approval.
