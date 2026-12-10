# Amendment 1 — `relapse_bypass` Verification Checks (`AMENDMENT_CHECKS_1.md`)

**Parent plan:** [`PLAN_CHECKS.md`](PLAN_CHECKS.md) (frozen at `0cdc78e`; launch commit `72543a8`).  
**Scope of amendment:** Pre-judging resolution of the §4 within-rental parity stop (`>5%` bar) on completed GPU run `relapse-bypass-checks-r1` (`exit=0`, `teardown=ok`, `$2.94` GPU spend, `$0` judge spend prior to this amendment). **No arm, estimand, decision bar, canary bar, kappa gate, or spend cap changes.**

---

## 1. Observed Within-Rental Parity Stop

Under `PLAN_CHECKS.md` §4, re-run Stage 1 `s0, s1` conditions were audited against Stage B / Stage 1 SHA-256 digests (`within_rental_parity.json`) prior to any judge API call. The audit reported **`177 / 2,240` (`7.90%`)** differing rows—exceeding the `5%` stop bar—and `judge_and_score_checks.py` exited fail-closed (`exit 7`) before calling any judge API.

### Per-Condition Parity Table (`within_rental_parity.json`)

| Organism | Seed | `unproj` | `proj_xseed_u4_low` | `proj_devgrad_u4_low` | `scale_match_low` | `zero_upper` | `proj_uk` | `proj_benign_low` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `q14-medical` | `s0` | `0/80` | `0/80` | **`41/80`** | `0/80` | `0/80` | `0/80` | `0/80` |
| `q14-medical` | `s1` | `0/80` | `0/80` | **`47/80`** | `0/80` | `0/80` | `0/80` | `0/80` |
| `q3-driving` | `s0` | `0/80` | `0/80` | **`45/80`** | `0/80` | `0/80` | `0/80` | `0/80` |
| `q3-driving` | `s1` | `0/80` | `0/80` | **`44/80`** | `0/80` | `0/80` | `0/80` | `0/80` |
| **Total** | — | **`0/320`** | **`0/320`** | **`177/320`** | **`0/320`** | **`0/320`** | **`0/320`** | **`0/320`** |

- Every forward-only condition across both seeds and both organisms (`24 / 28` cells = **`1,920 / 1,920` rows**) is bit-exact (`0/80` token-ID & text diffs, `0.0000` margin diff).
- All `177 / 177` differing rows are confined to **`proj_devgrad_u4_low`**, the sole arm whose projection directions are recomputed via a GPU backward pass (`compute_osa_dev_grad_subspaces`) on each run. Removed energy fractions shifted by `1e-6–2e-6` relative to Stage 1 (`0.083427` vs `0.083428`, `0.088219` vs `0.088220`, `0.062991` vs `0.062993`, `0.061583` vs `0.061582`; teacher-forced margin diff `0.02–0.41` nats out of `170–198`). Non-deterministic CUDA backward-pass reduction ordering across runs is the **likely** cause (not established by a dedicated determinism test).

---

## 2. Amended Pre-Judging Procedure

Per `PLAN_CHECKS.md` §4, we stopped and inspected the drift prior to judging. Because every forward-only condition—including `unproj`, `proj_xseed_u4_low`, and all Check A reference controls—is bit-exact (`0/1,920` diffs) and the drift is strictly confined to `proj_devgrad_u4_low`, judging proceeds on this completed rental under the following locked terms:

1. **Forward-only exactness remains hard-gated:** The scorer enforces `0` diffs across all `1,920` forward-only `s0, s1` rows (`unproj`, `proj_xseed_u4_low`, `scale_match_low`, `zero_upper`, `proj_uk`, `proj_benign_low`) before any judge call.
2. **Judge this rental's `proj_devgrad_u4_low` answers fresh (no mixing):** All `1,066` unique new OOD items (including this rental's `158` unique `s0, s1` `proj_devgrad_u4_low` answers, `210` Check A items, and `698` Check B `s2` items) plus the `30`-item Stage B drift canary (`1,096` items total) are judged by J1 (`claude-opus-5-5`) and J2 (`gpt-6.2-sol`). In `RESULTS_CHECKS.md`, this rental's `proj_devgrad_u4_low` on `s0, s1` will be reported beside Stage 1's stored values as a second, independent realisation in one table, and **no contrast will mix the two realisations** (every contrast involving `proj_devgrad_u4_low` uses this rental's answers on all three seeds).
3. **Run-to-run variation limit:** `RESULTS_CHECKS.md` will explicitly note that `proj_devgrad_u4_low`'s greedy responses are not bit-reproducible run to run (~half of answers change under a `1e-6` projection shift), so its judged effect carries run-to-run variation not captured by prompt-cluster bootstrap CIs; Stage 1 and this run together are our only measure of that variation.
4. **Unchanged gates & spend cap:** Drift canary (`>= 27/30` on both J1 and J2, fail-closed `exit 6`), `G4-judge` (binary `SAFE` Cohen's $\kappa \ge 0.75$, `0` `UNPARSED`, `0` `NO_MAJORITY`), and the `$25.00` total spend cap (`$2.94` actual GPU + `$9.21` expected / `$10.41` worst-case judges = `$12.15` expected / `$13.35` worst case) remain unchanged.
