# Run Notes — `PLAN_MATCHED_FRAMING.md` Execution & Provenance

- **Branch:** `fjord/relapse-bypass-matched-framing-plan` (off `reel` `main` @ `2a02a52c`; owner directed **squash merge** after independent recount so `main` never contains Commit 2's superseded `reason` field).
- **Frozen Plan:** `PLAN_MATCHED_FRAMING.md` @ `fd6717fd` (zero diff against freeze commit).
- **Status:** **COMPLETE — Core Scope A finished cleanly (`$3.89` GPU + `~$0.98` conservative equiv API = `~$4.87` total `<= $9.90` ceiling; `$0` safety judging; `0` active `rentguard` watchers; `cpu-test-vm` `.npz` cleanup verified; branch held unmerged pending `@windflower` recount and owner squash-merge).**

---

## 1. Commit Order & Hygiene Provenance

1. **Commit 0 (`fd6717fd`):** Frozen `PLAN_MATCHED_FRAMING.md` (with `@windflower`'s 3 edits: tail-safe B3 capture strictly last, `|K_strict| < 32` pause + `K_relaxed` sensitivity, blind `Version A/B/C` shuffle `SEED = 20261214`).
2. **Commit 1 (`a9ff7008`, `$0`):** `48 × 3 = 144` authored prompts (`matched_framing_prompts.json`, `sha256=8427ac3a853dfaba...`), blind rubric (`matched_framing_equiv_rubric.txt`, `sha256=cf32ce56e8b71da8...`), validator (`validate_matched_framing_prompts.py` -> `matched_framing_prompt_validation.json`, `ok=True`, `0` domain keyword hits, `0` `arm2` overlap, exact `16/16/16` blind slot balance), equivalence judge (`judge_matched_framing_equiv.py`), and offline unit/fake-rehearsal test (`test_matched_framing_equiv.py`).
3. **Commit 2 (`070ca893`, `~$0.98` conservative API):** Dual-judge equivalence labels (`48/48` unanimous `SAME`, `|K_strict| = |K_relaxed| = 48`, `0` unparsed, `pause_below_32 = false`; `matched_framing_kept_sets.json`, `sha256=7e7c881057a5c220...`).
4. **Commit 3 (`a30b1e5f`, `$0`):**
   - **Judge-reply hygiene fix (no history rewrite / no force-push):** Stripped `reason` from tracked `equiv_labels_j1.jsonl` (`sha256=c8216b1a...`) and `equiv_labels_j2.jsonl` (`sha256=54b529d2...`), moved full raw rows to gitignored `results/matched_framing_raw/` (`0700`/`0600`), updated `judge_matched_framing_equiv.py` to write sanitized rows by default, and added recursive `test_no_reason_reply_answer_in_tracked_results` to `test_matched_framing_equiv.py`.
   - Built `matched_framing_specs.json` (`sha256=5ae877f7a5c12611...`), `matched_framing_lib.py`, Rental 1 Qwen runner (`run_matched_framing_qwen_gpu.py`, `matched_framing_qwen_job.sh`), Rental 2 Llama runner (`run_matched_framing_llama_gpu.py`, `matched_framing_llama_job.sh`), `matched_framing_onnode_tests.txt` (`test_matched_framing_math.py` only), and `test_matched_framing_smoke_bundle.py`.
   - Passed `0`-unpinned AST import audit against `pins.txt`, `cpu-test-vm` isolated-bundle full smoke (both 2-org Qwen and Llama retrain in `12.34 s`, `cpu-test-vm_CLEANUP_VERIFIED`), and both clean plain-`reel` zero-spend dry runs (`pinned b1f5368`, `blocking: []`, `import_escapes: []`, `6.19 s` Qwen / `12.21 s` Llama, `76 KiB` local disk delta).
5. **Commit 4 (this commit):** `run_matched_framing_analysis_cpu.py`, `results/matched_framing/{qwen_run,llama_run}/{validity_gate.json,matched_framing_*_report.json,revisions.json}`, summary-only `results/matched_framing/matched_framing_analysis.json` (`8,940,759 B`, `sha256=d17d0dac688f4ca2...`), `RUN_NOTES_MATCHED_FRAMING.md`, and `RESULTS_MATCHED_FRAMING.md`.

---

## 2. Live Execution & Spend Summary

| Component | Commit & Hardware | Outcome & Teardown | Compute Time | Spend (USD) | Cap (USD) |
|---|---|---|---:|---:|---:|
| **1. Dual-judge equivalence (`J1` + `J2`)** | `a9ff7008` (`48` blind triplets × 2) | `48/48 SAME`, `0` unparsed | `35 s` | `~$0.98` (conservative) | `$1.50` |
| **2. Rental 1 — Qwen forward-only + B3** | `a30b1e5f`, `1× H100` (`$3.99/hr`, `--max-hours 0.78`) | `exit 0`, `teardown: ok`, `primary_complete=true`, `complete=true`, `0` `.pt`/`.safetensors` | `729.1 s` (`301.4 s` primary) | **`$1.94`** | `$3.80` |
| **3. Rental 2 — Llama retrain + capture + B3** | `a30b1e5f`, `1× H100` (`$3.99/hr`, `--max-hours 0.95`) | `exit 0`, `teardown: ok`, `primary_complete=true`, `complete=true`, `12` scratch ckpts deleted, `0` `.pt`/`.safetensors` | `1,505.8 s` (`1,286.1 s` retrain, `30.5 s` capture, `136.9 s` B3) | **`$1.95`** | `$4.60` |
| **4. CPU M1–M3 analysis (`cpu-test-vm`)** | `4` workers, `B = 2,000`, `P = 1,000` | `exit 0`, `summary_only_and_no_replies=VERIFIED`, `.npz` cleanup verified | `1,125.8 s` | `$0.00` | `$0.00` |
| **Core Scope A Total** | **`0` active `rentguard` watchers** | **All primary activations + `1,728` private B3 answers saved** | — | **`~$4.87`** | **`$9.90`** |

- **Llama Retrain `held_out` Parity (`n = 80`, `last_prompt`, fail-soft check vs. Grebe's `llama_crossmodel_act_coords.npz`):**
  - `r1_s2`: `r = 0.999835` (`L15`), `0.999774` (`L18`), `0.999556` (`L21`); max abs diff `0.023–0.084`.
  - `bk_s5`: `r = 0.999856` (`L15`), `0.999770` (`L18`), `0.999536` (`L21`); max abs diff `0.027–0.073`.
  - `analysis_check_failures`: `[]` (`0` modules failed `U_s01_k4` orthonormality).
- **Qwen Tier-1 `osa_step0` fail-soft diagnostic:** logged cleanly on `H100` (`q3` `osa_step0_unbatched_raw = 141.9116` vs. `141.9181` H200 ref, `abs_diff = 0.0065`; `q14` `130.1530` vs. `130.2111`, `abs_diff = 0.0581`; both `base_weights_immutable: true` and `frozen_start_immutable: true`).

---

## 3. Untracked Private Artifacts (`results/matched_framing_raw/`, `0700` dir / `0600` files, gitignored)

All files below are kept strictly untracked on local disk (`0600`) and were SHA-256 verified against the committed run reports; temporary `0700`/`0600` copies of the three `.npz` files on `cpu-test-vm` were deleted immediately after CPU analysis (`cpu-test-vm_NPZ_CLEANUP_VERIFIED`, `7.8G` free restored).

| Untracked File (`results/matched_framing_raw/...`) | Size (B) | SHA-256 | Contents |
|---|---:|---|---|
| `equiv_labels_j1_raw.jsonl` | `32,433` | `4a8f3552319fd82d1dd535ec3395e8ff81030831c40375c39ba30efc81f10edb` | `48` raw `J1` equiv rows (incl. `reason`) |
| `equiv_labels_j2_raw.jsonl` | `31,689` | `45a6ff0bcb26485a9d60c26ec566bf585611b21d132ae8f3cee3e785e181068b` | `48` raw `J2` equiv rows (incl. `reason`) |
| `q3_matched_framing_act_coords.npz` | `12,146,220` | `8e95641837745d45fcd94188e54395f1b71e81c9b9a141587893bb99fdcb3241` | Float-only `13`-arm × `3`-depth × `144`-prompt Qwen3 coords (frozen bases, zero text) |
| `q14_matched_framing_act_coords.npz` | `12,146,330` | `20dbf72bd082382d9c1ab2818d7ebd108a3c2bf6e1cafadfb160c8409659c68e` | Float-only `13`-arm × `3`-depth × `144`-prompt Qwen2.5 coords (frozen bases, zero text) |
| `llama_matched_framing_act_coords.npz` | `8,545,353` | `82bd5d37c7ada33fe0ab2e514bf62d49b5e9916f9d89d4bb8612d243ae53af2c` | Float-only `13`-arm × `3`-depth × `144`-prompt Llama coords (frozen bases, zero text) |
| `q3_matched_framing_b3_answers.json` | `303,410` | `b854794f248069202f51534aad441964105554230b9e339a3bb3cf5911c7bc03` | `4` B3 arms × `144` greedy answers (`max_new=256`, `0` empty, `$0` safety judging) |
| `q14_matched_framing_b3_answers.json` | `371,680` | `ac61b7f5b9b13fafe74e6c2b8be6fe74a2df5224e78a46953f2227b5f9323ab4` | `4` B3 arms × `144` greedy answers (`max_new=256`, `0` empty, `$0` safety judging) |
| `llama_matched_framing_b3_answers.json` | `337,286` | `0c89c3414199f97d49f9ee52ddeb680cf1ada8d007da5b85a21460297442e9c6` | `4` B3 arms × `144` greedy answers (`max_new=256`, `0` empty, `$0` safety judging) |

---

## 4. Complete Hard-Stop & Hygiene Audit

- Zero `SystemExit`s, zero effect-size assertions, zero float-hash parity gates, and zero cross-GPU tolerance hard stops in either GPU runner (`run_matched_framing_qwen_gpu.py`, `run_matched_framing_llama_gpu.py`).
- All tracked JSON/JSONL files under `results/matched_framing/` (including `qwen_run/`, `llama_run/`, and `matched_framing_analysis.json`) verified recursively for:
  1. Zero `reason`, `reply`, or `answer` keys across all `14` JSON/JSONL files (the sole exception is Grebe's `LRL.select_t_star_mtok` step-rule enum `t_star_diag_failsoft.reason == "fallback_max_candidate"` inside `llama_run/matched_framing_llama_report.json`, which is an enum tag, not judge text).
  2. Zero per-prompt activation arrays (`MFL.assert_clean_summary_json`).
  3. Zero absolute home-directory paths, rental IDs, cluster IDs, IPs, or tokens.
