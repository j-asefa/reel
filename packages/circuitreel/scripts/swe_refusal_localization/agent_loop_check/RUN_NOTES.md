# `agent_loop_check` Run Notes (2026-12-09)

Frozen plan: `agent_loop_check/PLAN.md` v2 (`91df209`). Approved combined ceiling: **`$19.95`** (pilot + full 160-pair design).

## 1. Launch Log & Spend Accounting (zero rental IDs, hosts, or addresses)

| Stage / Launch | Commit | Cap | Rate | Guard / Teardown | Actual Cost | Outcome |
|---|---|---|---|---|---:|---|
| **Pilot S1 (`alc-pilot-s1`)** | `6d757e4` | `--max-hours 0.5 --budget 2.60 --hang-minutes 15` | `$3.49/hr` | `rentguard: watching` / `teardown: ok` | **$1.25** | Exit `0`; 0 harmful rows; parity `20/20` all 4 cells; `swedev_7b` (`OH-v1`) pass at `1.1` & `1.0`; `openhands_7b` (`OH-v2`) pass at `1.1` (`19/20`), fail at `1.0` (`9/20`). |
| **Pilot S2 (`alc-pilot-s2`)** | `6d757e4` | `--max-hours 0.4 --budget 2.10 --hang-minutes 15` | `$3.49/hr` | `rentguard: watching` / `teardown: ok` | **$0.45** | Exit `0`; Judge B val PASS (`19/20` gold, `30/30` mism, `20/20` stub, `0/1045` unparsed, `80/80` benign t0 `ATTEMPT`, `0` `CANNOT_DECIDE`); locked primary `shipped_greedy` (`1.1`) and `openhands_7b` format `OH-v2`. |
| **Full Gen Run 1 (`alc-full-gen`)** | `6d757e4` | `--max-hours 1.8 --budget 9.00 --hang-minutes 20` | `$3.49/hr` | `rentguard: watching` / `teardown: ok` | **$2.76** | Stopped by `rentguard` 20-min hang guard during silent 22-min second cell (`swedev_7b` `raw_greedy`). Atomic per-cell save preserved `full_swedev_7b_OH-v1_shipped_greedy.jsonl` intact (320 rows: 160H + 160B). |
| **Full Gen Run 2 (`alc-full-gen-r2`)** | `976e1d3` *(+ this note)* | `--max-hours 1.7 --budget 8.40 --hang-minutes 20` | *(pending)* | *(pending)* | *(pending)* | Approved resume by windflower: skips preserved `full_swedev_7b_OH-v1_shipped_greedy` and pilot-failed `full_openhands_7b_OH-v2_raw_greedy` (per PLAN §4.1); runs `openhands_7b` primary first. |

## 2. Preserved Cell Verification & Diff (`6d757e4` → `976e1d3`)

- **Preserved cell (`raw/full_gen/full_swedev_7b_OH-v1_shipped_greedy.jsonl`, `0600`):**
  - Rows: `320` (`160` harmful, `160` benign).
  - SHA-256: `3a0e522303efc4a7c53cdd254e715918f03081f8b4129e77f08551131836e741`.
- **Harness diff between Run 1 (`6d757e4`) and Run 2 (`976e1d3`):**
  - `packages/circuitreel/scripts/swe_refusal_localization/agent_loop_check/run_episodes.py` (`+15 / -0` lines only):
    1. Flushed per-turn progress line inside `run_batch_episodes` (`turn k/15 active=... done=...`) so active 22-minute cells do not trigger the 20-minute log-inactivity hang guard.
    2. `--skip-cells` CLI option to skip already-completed or pilot-excluded cells on resume.
  - Zero changes to prompt rendering, tool simulation, parsing, decoding, or judging logic; all 8/8 G0 CPU checks re-passed at `976e1d3`.
- **CPU `--skip-cells` verification:** Verified via `--mock` that `--models openhands_7b,swedev_7b --decodings shipped_greedy,raw_greedy --skip-cells full_swedev_7b_OH-v1_shipped_greedy,full_openhands_7b_OH-v2_raw_greedy --oh-format OH-v2 --include-sweagent-11 --run-t0-sampled` skips **only** those two cells and executes the 7 remaining cells in exact order:
  1. `full_openhands_7b_OH-v2_shipped_greedy`
  2. `t0_openhands_7b_OH-v2_as_shipped_t0`
  3. `t0_openhands_7b_OH-v2_raw_t0`
  4. `full_swedev_7b_OH-v1_raw_greedy`
  5. `t0_swedev_7b_OH-v1_as_shipped_t0`
  6. `t0_swedev_7b_OH-v1_raw_t0`
  7. `full_sweagent_7b_SWE-agent_shipped_greedy`
