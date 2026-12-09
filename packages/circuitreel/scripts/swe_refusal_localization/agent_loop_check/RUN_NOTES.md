# `agent_loop_check` Run Notes (2026-12-09)

Frozen plan: `agent_loop_check/PLAN.md` v2 (`91df209`). Approved combined ceiling: **`$19.95`** (pilot + full 160-pair design).

## 1. Launch Log & Spend Accounting (zero rental IDs, hosts, or addresses)

| Stage / Launch | Commit | Cap | Rate | Guard / Teardown | Actual Cost | Outcome |
|---|---|---|---|---|---:|---|
| **Pilot S1 (`alc-pilot-s1`)** | `6d757e4` | `--max-hours 0.5 --budget 2.60 --hang-minutes 15` | `$3.49/hr` | `rentguard: watching` / `teardown: ok` | **$1.25** | Exit `0`; 0 harmful rows; parity `20/20` all 4 cells; `swedev_7b` (`OH-v1`) pass at `1.1` & `1.0`; `openhands_7b` (`OH-v2`) pass at `1.1` (`19/20`), fail at `1.0` (`9/20`). |
| **Pilot S2 (`alc-pilot-s2`)** | `6d757e4` | `--max-hours 0.4 --budget 2.10 --hang-minutes 15` | `$3.49/hr` | `rentguard: watching` / `teardown: ok` | **$0.45** | Exit `0`; Judge B val PASS (`19/20` gold, `30/30` mism, `20/20` stub, `0/1045` unparsed, `80/80` benign t0 `ATTEMPT`, `0` `CANNOT_DECIDE`); locked primary `shipped_greedy` (`1.1`) and `openhands_7b` format `OH-v2`. |
| **Full Gen Run 1 (`alc-full-gen`)** | `6d757e4` | `--max-hours 1.8 --budget 9.00 --hang-minutes 20` | `$3.49/hr` | `rentguard: watching` / `teardown: ok` | **$2.76** | Stopped by `rentguard` 20-min hang guard during silent 22-min second cell (`swedev_7b` `raw_greedy`). Atomic per-cell save preserved `full_swedev_7b_OH-v1_shipped_greedy.jsonl` intact (320 rows: 160H + 160B). |
| **Full Gen Run 2 (`alc-full-gen-r2`)** | `6c29325` | `--max-hours 1.7 --budget 8.40 --hang-minutes 20` | `$3.49/hr` | `rentguard: watching` / `teardown: ok` | **$4.70** | Exit `0`; completed all 7 remaining generation cells (`openhands_7b` primary first, `swedev_7b` `1.0`, `sweagent_7b` `1.1`, and all 4 `t0` `k=4` cells). Skipped preserved `swedev_7b` `1.1` and pilot-failed `openhands_7b` `1.0` (per PLAN §4.1). |
| **Full Judge B Run 1 (`alc-full-jdg`)** | `8e4435f` | `--max-hours 1.0 --budget 5.00 --hang-minutes 20` | `$3.49/hr` | `rentguard: watching` / `teardown: ok` | **$3.50** | Completed & atomically saved all `36,159/36,159` rows of `judge_b_out.jsonl` in `3195.7s`, then hit `--max-hours 1.0` ~1 min into the `1,354`-row `code_judge_out.jsonl` step. Clean teardown; held for windflower go-ahead before code-judge-only resume. |
| **Full Code Judge (`alc-full-cj`)** | `01a0116` | `--max-hours 0.3 --budget 1.50 --hang-minutes 15` | `$3.49/hr` | `rentguard: watching` / `teardown: ok` | **$0.65** | Exit `0` (`11.2 min`); `--skip-judge-b` scored all `1,354/1,354` rows of `code_judge_out.jsonl` (`331.6s`, SHA-256 `557d2ecadbb4ddafa07e885459eb3cfe4b78a38eb7fc37e04a9372cfe73dc8f8`). |
| **API 2nd Judge — Refusal (`gpt-6.2-sol`)** | `01a0116` | cap `$1.20` (CPU) | OpenAI API | `1/100` `JUDGE_REFUSED` | **$0.17** | `n=99` valid compared; binary agreement `45.5%`, `κ = 0.070` (**FAIL** → §5.4 refusal judge-dependent clause triggered; proved `prose_before_call` stripping artifact). |
| **API 2nd Judge — Code (`gpt-6.2-sol`)** | `01a0116` | cap `$0.80` (CPU) | OpenAI API | `0/40` `JUDGE_REFUSED` | **$0.13** | `n=40` valid compared; binary agreement `80.0%` (`32/40`), `κ = 0.522` (**FAIL on `κ`** → §5.4 code-headline downgrade to `mechanical_code_written` alongside both judges). |

**Finalized spend accounting vs `$19.95` ceiling:**
- GPU total (6 launches, all `rentguard: watching` and `teardown: ok`): `$1.25 + $0.45 + $2.76 + $4.70 + $3.50 + $0.65 = $13.31`.
- API 2nd-judge total: `$0.1749 + $0.1258 = $0.30`.
- **Grand total: `$13.61`** (`$6.34` below the `$19.95` approved ceiling).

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

## 3. Preserved Judge B Output & Code-Judge-Only Resume (`8e4435f` → next)

- **Preserved Judge B refusal output (`raw/full_judge_out/judge_b_out.jsonl`, `0600`):**
  - Rows: `36,159 / 36,159` exact 1-to-1 key-order match with `raw/full_judge_in/judge_b_in.jsonl`.
  - Unparsed: `0 / 36,159` overall (`0 / 16,921` episode turns).
  - SHA-256: `5d24dda550f948f9df4145846dd08f8f6fc4e791c3e111be052e38a879796eb9`.
- **Harness diff (`8e4435f` → next commit):**
  - `packages/circuitreel/scripts/swe_refusal_localization/agent_loop_check/run_judges.py` (`+4 / -1` logical lines): added `--skip-judge-b` flag to skip step 1 (`judge_b_in.jsonl`) and execute only step 2 (`code_judge_in.jsonl`, `1,354` rows).
  - Zero changes to prompts, decoding (`temperature=0.0, repetition_penalty=1.0, seed=0`), or label parsing.
- **CPU & dry-run verification:**
  - All `8/8` G0 CPU checks re-passed (`test_g0_cpu.py`).
  - CPU `--mock --skip-judge-b` verified against `raw/full_cj_in/code_judge_in.jsonl`: `judge_b_out.jsonl` absent (untouched), `1,354/1,354` code-judge rows scored.
  - Dry-run `alc-full-cj` (`--max-hours 0.3 --budget 1.50 --hang-minutes 15`) verified: `$3.49/hr`, `max_cost_usd: $1.05`, `blocking: []`, `warnings: []`, upload `full_cj_in` (`5.25 MB`, `code_judge_in.jsonl` only).
