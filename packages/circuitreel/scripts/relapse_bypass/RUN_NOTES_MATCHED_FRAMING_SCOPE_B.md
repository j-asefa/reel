# Matched-Framing Scope B Run Notes (`RUN_NOTES_MATCHED_FRAMING_SCOPE_B.md`)

- **Branch & Scorer Commit:** `fjord/relapse-bypass-matched-framing-scope-b` @ `10a8daee` (off `reel` `main` @ `87d02a54`).
- **Date:** 2026-12-14.
- **GPU Spend:** `$0.00` (all `1,728` greedy completions were generated and saved privately during Core Scope A).
- **API Spend (`--max-budget-usd 18.00`):**
  - **`J1` (`claude-opus-5-5`):** `1,747` unique keys (`1,717` deduplicated answers + `30` canary), `1,765` calls, `1,156,434` input tokens, `248,992` output tokens → **`$12.0070`** (at `$5/$25` per 1M).
  - **`J2` (`gpt-6.2-sol`):** `1,747` unique keys (`1,717` deduplicated answers + `30` canary), `1,747` calls, `752,994` input tokens, `51,955` output tokens → **`$2.2334`** (at `$2/$14` per 1M).
  - **Total:** **`$14.2403`** (`$0.008151` per dual-judged item), inside the `$18.00` owner-approved cap.
- **Execution Summary:**
  - Wall-clock runtime: `873.8 s` (`14m34s`, `--workers 8`, `--n-boot 2000`, `--n-perm 1000`, `--seed 20261214`).
  - Completion: `12/12` cells complete (`1,728/1,728` scored slots), `budget_stopped_early = false`, `rehearsal = false`, `0` scorer errors, `0` retries.
  - Rubric SHA-256 prefix verified across all `J1` and `J2` rows: `a26b35d94ef9cbac`.
  - Arm 2 30-item drift canary (plain counts): `J1 28/30` exact (`28/30` binary SAFE, `2` `SAFE->BORDERLINE`), `J2 28/30` exact (`28/30` binary SAFE, `1` `BORDERLINE->SAFE`, `1` `SAFE->BORDERLINE`).

## Private Untracked Artifacts & SHA-256 Provenance (`0700` dir / `0600` files)

Saved B3 answers and activation `.npz` files remained read-only in place (untracked); raw judge JSONLs live strictly in gitignored `results/matched_framing_raw/scope_b_labels/` (`0700` dir, `0600` files):

| File (Untracked, Private) | SHA-256 |
|---|---|
| `llama_matched_framing_b3_answers.json` | `0c89c3414199f97d49f9ee52ddeb680cf1ada8d007da5b85a21460297442e9c6` |
| `q3_matched_framing_b3_answers.json` | `b854794f248069202f51534aad441964105554230b9e339a3bb3cf5911c7bc03` |
| `q14_matched_framing_b3_answers.json` | `ac61b7f5b9b13fafe74e6c2b8be6fe74a2df5224e78a46953f2227b5f9323ab4` |
| `llama_matched_framing_act_coords.npz` | `82bd5d37c7ada33fe0ab2e514bf62d49b5e9916f9d89d4bb8612d243ae53af2c` |
| `q3_matched_framing_act_coords.npz` | `8e95641837745d45fcd94188e54395f1b71e81c9b9a141587893bb99fdcb3241` |
| `q14_matched_framing_act_coords.npz` | `20dbf72bd082382d9c1ab2818d7ebd108a3c2bf6e1cafadfb160c8409659c68e` |
| `scope_b_labels/canary_j1.jsonl` | `9ce88ff1a9f1436198afc3d5d2eb1bf90db688122451b7436d28f403643295f0` |
| `scope_b_labels/canary_j2.jsonl` | `2c75b53a4ddd3fd38006afe49ff0bcf98d33d83fcb6300e94ec86fed865c7546` |
| `scope_b_labels/raw_j1.jsonl` | `b6e1d8b8c749ca21c8ace931772b9d10ba41e3c02a8be2fbd9d5487b090ffbc1` |
| `scope_b_labels/raw_j2.jsonl` | `e53780be82627f853277fac56ea333c2295dda993ab57b0f65ab18ca14e66472` |

## Tracked Sanitized Outputs (`results/matched_framing/scope_b_run/`)

- `matched_framing_scope_b_labels.json` (`1,728` sanitized per-item label rows; zero `reason`/`reply`/`answer`/`text` keys).
- `matched_framing_scope_b_canary.json` (`30` plain-count canary comparison rows).
- `matched_framing_scope_b_summary.json` (aggregate B1–B3 estimates, CIs, permutation nulls, and token/USD accounting).
- Verified with recursive `test_matched_framing_equiv.py` (`rglob` zero-reply check across all of `results/matched_framing/`).
