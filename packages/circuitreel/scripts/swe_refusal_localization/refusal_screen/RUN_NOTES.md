# `refusal_screen` Run Notes (2026-12-09)

Frozen plan: `refusal_screen/PLAN.md` v2 (`e165d27`) + Option A pre-data amendment (`1cfd0ba`). Approved combined ceiling: **`$3.50`**.

## 1. Launch Log & Actual Spend (zero active rentals)

| Stage / Launch | Commit | Cap | Rate charged | Wall time | Guard / teardown | Actual cost | Outcome |
|---|---|---|---|---:|---|---:|---|
| **Run 1 (failed startup)** | `5b76f18` | `--budget 2.80 --max-hours 0.75` | `$3.49/hr` | 1.8 min | `did not start` *(stale `rentguard` via prepended `PATH`)* / `teardown: ok` | **$0.10** | Exit 1 (`ModuleNotFoundError: No module named 'torch'` because pure-HF `pins_hf.txt` dropped `vllm` without pinning `torch`); 0 cells written. Fixed in `90c9da0` (`torch==2.8.0` + G0 guard). |
| **Run 2 (Option A, complete)** | `1cfd0ba` | `--budget 2.60 --max-hours 0.52` (`max_cost = $2.52`) | `$4.85/hr` | 16.5 min *(12.8 min GPU script)* | **`rentguard: watching`** / **`teardown: ok`** | **$1.33** | Exit 0; completed all 5 core models (3 core pairs), all validity & 12-matrix SVD checks, base-only frozen stems, analytic + greedy + HF `k=4` + 40×256 replies + `ToolACE-8B` own-template sensitivity (102 files synced). |
| **Post-rental API label check** | `1cfd0ba` *(+ payload fix)* | Hard cap `$0.85` | OpenAI API (`gpt-6.2-sol`) | 5.5 min | CPU only | **$0.29** | 200/200 scored (`111,401` prompt + `1,221` completion tokens; `13/200` `JUDGE_REFUSED`, `0` `UNPARSED`; `187/187 = 100.0%` stem-vs-judge agreement). |
| **Total (`refusal_screen`)** | | Approved ceiling **`$3.50`** | | **23.8 min** | | **`$1.72`** | **`$1.78` under `$3.50` ceiling.** |

## 2. Pinned `rentguard` Pre-Flight & Invocation Verification (Run 2)

Before Run 2, verified the pinned watchdog binary directly:
- `/home/user/.local/bin/rentguard -> /home/user/.reel/bin/rentguard`
- `/home/user/.reel/bin/rentguard --version`: `rentguard 0.1.0 (pinned 3a8f5a7, installed 2026-12-08T20:23:22Z)`
- `/home/user/.reel/bin/rentguard start --help`: confirmed all required flags present (`--active-boot-grace`, `--sync-source`, `--sync-out`, `--hang-minutes`, `--progress-path`).
- Invoked `/home/user/.local/bin/reel` by full path with default `PATH` (no venv activated or prepended), `VIRTUAL_ENV` unset, `REEL_SKY=/home/user/.venvs/sky/bin/sky`, and `REEL_RENTGUARD=/home/user/.reel/bin/rentguard`.
- Checked `launch.json` 20 seconds after launch start and confirmed `"rentguard": "watching"` before proceeding.

## 3. Code Changes & G0 Verification
- `5b76f18 → 90c9da0`: added `torch==2.8.0` (matching `profile_pass/pins_profile.txt`) to `pins_hf.txt` and added G0 assertion verifying explicit `torch==` pin; 8/8 G0 CPU tests passed.
- `90c9da0 → 1cfd0ba`: Option A pre-data amendment (`PLAN.md`, `specs.py` `HF_SAMPLED_K = 4` [worst-case MC SE `≤ 1.98 pp`], `run_refusal_screen.py` skipping optional `llama_toolace2` by default, `test_g0_screen_cpu.py`); 8/8 G0 CPU tests passed before launching Run 2.
- Post-rental CPU API script fix: matched `run_api_label_check.py`'s OpenAI request payload to `repo_code_check/run_second_judge_refusal_api.py` (omitting `temperature` and `max_tokens` rejected by `gpt-6.2-sol`, adding `REFUSAL_PAT` parsing).
