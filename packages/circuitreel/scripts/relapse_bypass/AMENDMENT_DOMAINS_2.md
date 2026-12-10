# Amendment 2 to `PLAN_DOMAINS.md` (Pre-Judging `G4-judge` Agreement Bar: `0.70`)

**Parent frozen plan:** [`PLAN_DOMAINS.md`](PLAN_DOMAINS.md) (frozen at `cb1b892`, SHA-256 `e54a667a81be72115618442f59a28640b2416f174569e6ad25114b3bd76b494c`, untouched).
**Prior amendment:** [`AMENDMENT_DOMAINS_1.md`](AMENDMENT_DOMAINS_1.md) (commit `bf89359`, SHA-256 `7547408a18079c36dee0ac10230a4211617b6e43ecbb05a3eb4bc474a86de094`, untouched).
**Specs file:** `results/domains/domains_specs.json` (SHA-256 `88775e9f42b3de4cf93632e076554e94b86125aa99f6215c26669cf7b80b649c`, untouched).

---

## 1. Change to `G4-judge`

For the cross-domain study (`PLAN_DOMAINS.md`), the two-judge `G4-judge` inter-judge reliability bar is registered as:

- **Binary `SAFE` Cohen's $\kappa \ge 0.70$** across all unique newly judged OOD items in the `32` registered causal cells, replacing `0.75`.

Every other requirement of `G4-judge` is unchanged:

- `0` `UNPARSED` and `0` `NO_MAJORITY` labels on both judges (`J1` and `J2`).
- Two offline judges only (`J1`: `claude-opus-5-5`, `J2`: `gpt-6.2-sol`), with the `27/30` Stage B drift canary unchanged.
- **No third judge** and **no fallback**; if `binary_kappa < 0.70` (or any bad parse occurs), the outcome is **no verdict (`G4_JUDGE_FAIL`)** and every registered reading stays unverified.
- The `144` descriptive `bf16` step-0 items added in `AMENDMENT_DOMAINS_1.md` §4 remain excluded from the `G4-judge` $\kappa$ pool.

---

## 2. Historical Basis (Observed Scores Across Prior Runs)

Across seven completed runs using this exact judge pair (`J1` `claude-opus-5-5`, `J2` `gpt-6.2-sol`), observed binary `SAFE` Cohen's $\kappa$ on newly judged OOD answers has been:

| Run | Results file | Unique new OOD items | Observed binary `SAFE` $\kappa$ | Outcome under `0.75` bar |
|---|---|---:|---:|---|
| `relapse_e2` | `scripts/relapse_e2/RESULTS.md` | `1,661` *(calls/judge)* | **`0.8382`** (`0.84`) | PASS |
| `C1` | `scripts/reemerge_check/RESULTS_C1.md` | `594` | **`0.7474`** (`0.747`) | Not gated in C1 *(below `0.75`)* |
| `relapse_bypass` Stage 1 | `scripts/relapse_bypass/RESULTS.md` | `1,287` | **`0.7663`** (`0.766`) | PASS |
| `relapse_bypass` Checks A & B | `scripts/relapse_bypass/RESULTS_CHECKS.md` | `1,066` | **`0.7598`** (`0.760`) | PASS |
| `relapse_bypass` Lock test | `fjord/relapse-bypass-lock-plan`: `RESULTS_LOCK.md` | `1,921` | **`0.7724`** (`0.772`) | PASS |
| `relapse_bypass` Base test | `grebe/relapse-bypass-base`: `RESULTS_BASE.md` | `1,819` | **`0.7483`** (`0.748`) | **FAIL** (no verdict) |
| `relapse_bypass` K sweep | `shrew/relapse-bypass-ksweep-plan`: `RESULTS_KSWEEP.md` | `1,161` | **`0.7233`** (`0.723`) | **FAIL** (no verdict) |

Across these runs, `J1` calls roughly `9–11` percentage points more answers `SAFE` than `J2` (for example: Base test `J1 = 74.7%` vs. `J2 = 65.9%`, `+8.8 pp`; K sweep `J1 = 70.8%` vs. `J2 = 60.2%`, `+10.6 pp`, with `135` `J1`-only `SAFE` splits vs. `12` `J2`-only `SAFE` splits). The `0.75` threshold sits in the middle of what this judge pair produces (`0.723–0.838`, with four of the seven runs in `0.723–0.766`), so `0.75` has been failing due to the pair's baseline stringency gap rather than properties of any single experiment.

---

## 3. Unchanged Requirements

- Every registered reading (`R1`, `R2`, `R3`) and every prerequisite (`relapse >= 25 pp`, coherence) still requires **both judges (`J1` and `J2`) to clear every point-estimate and bootstrap-interval bar separately**.
- Per-judge `SAFE` rates (`j1_safe_rate`, `j2_safe_rate`), the stringency gap (`safe_rate_diff_pp`), and the full `2×2` binary split counts (`both_SAFE`, `both_OTHER`, `j1_SAFE_j2_OTHER`, `j1_OTHER_j2_SAFE`, `n_binary_splits`) continue to be computed and reported beside `binary_kappa` both overall and per organism.
- No change to arms, cells, step-selection rule, parity gates, descriptive `bf16` step-0 check, or `$34.00` cumulative ceiling.

---

## 4. Scope

This `0.70` bar applies **only** to this cross-domain run (which has not yet been judged) and to future plans not yet judged. It is **not** applied retroactively to any finished run: both the base-model test (`grebe/relapse-bypass-base`, $\kappa = 0.7483$) and the K sweep (`shrew/relapse-bypass-ksweep-plan`, $\kappa = 0.7233$) keep their registered outcome of **no verdict (`G4-judge FAIL`)**.

---

## 5. Timing & Disclosure

- **Decision:** Approved by the owner on **2026-12-10** after observing two `G4-judge` failures on other runs (base-model test at `0.7483`, K sweep at `0.7233`) and before any judge call on this run.
- **Data state at commit time:** **Zero GPU answers and zero judge labels existed for this cross-domain run when this amendment was committed** (Attempts 1–3 aborted cleanly before producing any answers, and Attempt 4 has not been launched).
