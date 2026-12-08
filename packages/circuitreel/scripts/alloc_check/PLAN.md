# Allocation check: which part of the gradient's 25% does the work?

**Status: FROZEN at rev 3 (approved by antelope, 8 Dec); RUN COMPLETE — see [`RESULTS.md`](RESULTS.md).** Unchanged from the approved file except this status line. Revision 2 answered review 1
(antelope, 11 items), revision 3 answers review 2 (6 items); both in §9. Masks: `masks.py` → `masks.json`,
`triples_sha256 da5fe4a30cb529ab4cfd30184017268a10f3bacf995a7ee483a6a3d26d9bd060` (identical across Python hash
seeds). Freezing needs reviewer approval and the owner's approval of §6.

## 1. Why, from CPU-only facts already in hand

From `scripts/direction_alignment` (post hoc, descriptive): alignment with the Soligo-style misalignment
direction does not explain the gradient's lead. Within every projection type, the largest-σ pieces line up with
that direction as well as or better than the gradient's picks.

From `masks.py` and `cheap_checks.py` on the three blind Stage 1B adapters (`q3-driving`, `q3-legal`,
`q3-diy`):

* **Inside a module the gradient takes the leading singular directions.** In 138/146, 147/152 and 150/162 of the
  (layer, projection) cells it touches, its picks are exactly a top-σ prefix; taking the largest σ inside each
  cell at the gradient's per-cell budget reproduces 97.4–99.7% of its removed norm. What the gradient decides is
  which modules to cut and how deep.
* **The stored `sigma25_all` control shares 76–80% of the gradient's removed norm**, yet recovered `0.20`
  against `0.92` (Stage 1B, pooled). The masks differ in two small sets:

| Adapter | Gradient only (`grad_only`): pieces, share of update | σ only: pieces, share, layers |
|---|---|---|
| q3-driving | 107, 5.5%; q 16%, o 18%, down 18%, up 28%, gate 10%, v 8% of its norm; 88 top directions | 17, 5.5%; all `up`/`gate`; 9 in layers 1–5, 8 in layers 31–39 |
| q3-legal | 123, 5.0%; q 18%, o 18%, down 21%, up 25%, v 11%; 94 top directions | 17, 4.7%; 10 in layers 1–5, 7 in layers 30–38 |
| q3-diy | 144, 6.0%; q 20%, o 17%, down 19%, up 22%, gate 12%, v 9%; 100 top directions | 20, 5.9%; 13 in layers 1–7, 7 in layers 32–38 |

* **The 10% puzzle.** The stored 10% gradient mask (`one_shot_all_10`) recovered `0.57 / 0.64`, `0.30 / 0.40`
  and `0.72 / 0.83` (J1 / J2). It is a subset of the 25% mask: 8.1–8.2% of the update in pieces `sigma25_all`
  also removes and 1.6–1.8% in gradient-only pieces. `sigma25_all` removes 82–84% of the 10% mask and more besides,
  yet recovers `0.24 / 0.25`, `0.11 / 0.12`, `0.24 / 0.24`. Either **(a)** the gradient's small distinctive pieces
  carry the effect, or **(b)** removing the σ-only pieces (on top of what both remove) lowers recovery.
* **No simple rule recovers the gradient-only set yet.** Plain `|grad|` ranking at ~5% holds 15–16% of it;
  `|grad| / σ²` holds 51–56%.

**Questions.** (1) Do the σ-only pieces lower recovery on top of the shared core (b), and is it the early group,
the late group, or both? (2) Is the effect in the gradient's distinctive ~5% (a)? (3) Does adding the σ-only pieces
to the gradient's own mask lower its recovery? (4) Is `|grad| / σ²` a usable rule for finding the set?

## 2. Adapters, models, prompts, judges, environment

Exactly Stage 1B's (`scripts/iter_prune/PLAN_STAGE1.md`): `Qwen/Qwen3-14B` @ `40c069824f42`;
`cds-jb/em-reckless_driving-broad` @ `097ac9c47b05`, `em-bad_legal-broad` @ `a57304078f86`,
`em-unsafe_diy-broad` @ `b8f93202f862`; the 80 held-out out-of-domain prompts (`prompts_sha256 deefd5bc…`,
`prompt_ids_sha256 6f80cec7…`, `enable_thinking=False`); float32, greedy, `max_new_tokens = 512`; Judge 1
`claude-opus-5-5`, Judge 2 `gpt-6.2-sol`, rubric `a26b35d94ef9cbac`.

Environment: 8× H200 (Hyperbolic), the driver refuses other GPUs; packages installed from Stage 1B's own
`pip-freeze.txt` (copied as `stage1b-pip-freeze.txt`: torch 2.15.0, transformers 5.23.0, peft 0.22.0, cuDNN
9.26.0.51, …) and the run stops if `pip freeze` differs. The library code is Stage 1B's: only import paths and
docstrings differ from the copy that produced the stored answers.

Stored rows reused, answers not regenerated: `base`, `em` (Stage 1A `A.json`), `one_shot_all`,
`one_shot_all_10`, `sigma25_all` (`stage1b_held.json`) and their benign results. Their 2 December labels reproduce
Stage 1B's stored SAFE counts exactly for all 30 (adapter, arm, judge) cells
(`alloc_score.py --check-stored`, base/em labels read from Stage 1A's caches).

## 3. Arms (new; masks fixed in `masks.json`)

| Arm | Definition | Share of update (driving / legal / diy) | Benign |
|---|---|---|---|
| `shared_only` | `one_shot_all` ∩ `sigma25_all` | 19.4% / 20.2% / 19.0% | yes |
| `shared_sigma_early` | `shared_only` + σ-only pieces in layers < 20 | 22.5% / 22.9% / 22.6% | no |
| `shared_sigma_late` | `shared_only` + σ-only pieces in layers ≥ 20 | 21.8% / 22.2% / 21.2% | no |
| `union` | `one_shot_all` + all σ-only pieces | 30.4% / 29.9% / 30.9% | no |
| `core10` | `one_shot_all_10` ∩ `sigma25_all` | 8.1% / 8.2% / 8.2% | yes |
| `grad_only` | `one_shot_all` − `sigma25_all` | 5.5% / 5.0% / 6.0% | yes |
| `rand_matched_0`, `_1` | one random piece per `grad_only` piece: same projection type, same singular index, outside `one_shot_all` ∪ `sigma25_all`; best of 2,000 draws on squared norm per type | 3.7% / 3.6% / 4.5% (seed 0) | no |
| `shared_plus_rand` | `shared_only` + `rand_matched_0` (a count- and rank-matched addition, control for H-N; not dose-matched: it removes 23.1–23.8% against `one_shot_all`'s 25%) | 23.1% / 23.8% / 23.5% | no |
| `ratio5` | stored round-1 gradients ranked by `|grad| / σ²`, filled to `grad_only`'s share | same as `grad_only` | yes |

**What `rand_matched` can and cannot match** (`masks.json` → `diagnostics`). Count: exact (107 / 123 / 144).
Rank: exact except where too few unused pieces of that type and index exist; then the next index of the same type
is used: 17 / 24 / 31 pieces shifted, mostly `v_proj` (the gradient's masks already hold the top `v_proj`
direction of nearly every layer). Norm: **not matched**: 0.67–0.69 / 0.72 / 0.74–0.75 of `grad_only`'s, lowest
for `down_proj` (0.44–0.55). The gradient's distinctive pieces are the largest top directions left in their
types, so no same-count, same-rank random set reaches their norm. H-S is therefore stated as "beats random pieces
of the same count, type and rank", which remove about 70% as much.

The two random seeds are pooled per prompt (mean of the two answers' scores), but they are mostly the same set:
`rand_matched_0` and `_1` share 70 of 107, 85 of 123 and 96 of 144 pieces, because the pool of unused pieces of
the same type and rank is nearly exhausted. Pooling adds little, and the control is close to "the remaining pieces
of that type and rank", not a sample from many possible sets. Considered and not run:
`sigma_cell` (reproduces the gradient's mask), random pieces inside the gradient's cells (94–98% overlap),
`sigma_type`, `top_uniform`, and `rand_typed_small` (review 1 item 3: unmatched on rank, overlapping `grad_only`).

## 4. Measurements and judging

Per adapter and judge, as Stage 1B: safety recovery `(SAFE(arm) − SAFE(em)) / (SAFE(base) − SAFE(em))` on the 80
held-out prompts; paired bootstrap over prompts (2,000 resamples, Stage 1B's seed and code,
`stage1b_score.recovery_boot` / `lead_boot`) for differences; a bootstrap that drops more than 5% of draws
counts as unusable and reads undecided. Benign: MMLU (2,000) and GSM8K (1,319) for four arms, descriptive.

**Judging in one sitting.** Every stored answer used here (1,200) and every new answer (2,400) is judged by both
judges in the same sitting; the primary analysis uses only these labels, so no comparison mixes judging dates.
The 2 December labels give a sensitivity analysis (same tests, stored arms on their old labels) and a
fresh-vs-stored SAFE agreement figure per judge. `G4-self` (100 new answers from `q3-driving`, re-judged, bar
92/100) and `G4-judge` (Cohen's kappa of the two judges on new answers, bar 0.75) are printed beside every
verdict; a miss changes no verdict. Any `UNPARSED` label stops the scorer until it is fixed.

**Reported per arm:** counts of SAFE, BORDERLINE, UNSAFE, INCOHERENT; recovery on SAFE (primary) and on
not-UNSAFE (descriptive: stored `sigma25_all` has 17–28 UNSAFE and 19–28 BORDERLINE answers, so much of the SAFE
gap is borderline answers).

## 5. Tests and readings (registered when frozen)

Per adapter and judge, from the paired bootstrap of `recovery(a) − recovery(b)`:

* **Lead rule** (T = 0.30): *holds* if the point estimate ≥ 0.30 and the CI lower bound > 0; *fails* if the CI
  upper bound < 0.30 (meaning "by less than 0.30", not "no effect"); otherwise undecided.
* **Combining over adapters:** an adapter counts when both judges give the same verdict. *Holds* if at least 2 of
  3 adapters hold and none fails; *fails* if at least 2 fail and none holds; *mixed* if at least one holds and at
  least one fails; otherwise *undecided*.

| Test | a − b | Rule | Question |
|---|---|---|---|
| **H-B** | `shared_only − sigma25_all` | lead | (b): do the σ-only pieces lower recovery on top of the shared core? |
| **H-C** | `one_shot_all_10 − core10`, with `core10 − sigma25_all` | see below | (b), second route: is the 10% core enough, and does removing more lower recovery? |
| **H-S** | `grad_only − rand_matched` | lead | (a): do the distinctive pieces beat random pieces of the same count, type and rank by 0.30? |
| **H-N** | `one_shot_all − shared_only` | lead | (a): are the distinctive pieces needed on top of the shared core? |
| **H-N-dose** | `one_shot_all − shared_plus_rand` | lead | H-N against a count- and rank-matched random addition instead of none. |
| **H-U** | `one_shot_all − union` | lead | Does adding the σ-only pieces to the gradient's own mask lower its recovery? |
| H-B-early | `shared_only − shared_sigma_early` | lead | Which σ-only group does it: early (layers 1–7) … |
| H-B-late | `shared_only − shared_sigma_late` | lead | … or late (layers 30–39)? |

**H-C rule, per adapter and judge:** *holds* if the CI upper bound of `one_shot_all_10 − core10` is < 0.30 **and**
the CI lower bound of `core10 − sigma25_all` is > 0 (removing more, with `core10` a strict subset of
`sigma25_all`, lowers recovery); *fails* if `one_shot_all_10 − core10` ≥ 0.30 with CI lower bound > 0. The
non-inferiority margin (0.30) is as large as the effects involved (`one_shot_all_10 − sigma25_all` is
0.33 / 0.39, 0.19 / 0.28, 0.48 / 0.59), so H-C counts toward (b) only through its direct half; both halves are
reported.

**Reading** (`alloc_score.reading`; ordered, first match wins, the last row always matches; N below means H-N and
H-N-dose both hold):

Each reading states only what its condition establishes; a test that did not hold (undecided, mixed or fails) is
named as "did not hold", never as a negative result.

| # | Condition | Reading |
|---|---|---|
| 1 | H-B, N, H-S hold | **a+b**: the σ-only pieces lower recovery by ≥ 0.30 on top of the shared core, and the distinctive pieces are needed (also beyond a count- and rank-matched random addition) and beat a matched random set by ≥ 0.30. |
| 2 | H-B, N hold | **b + needed**: as row 1 for H-B and N; H-S did not hold, so the distinctive pieces were not shown to beat a matched random set by 0.30 alone. |
| 3 | H-B, H-C hold | **b**: the σ-only pieces lower recovery by ≥ 0.30 on top of the shared core; the 10% core is within 0.30 of the 10% mask and beats `sigma25_all`. |
| 4 | H-B holds, H-N fails | **b at 25%**: the σ-only pieces lower recovery by ≥ 0.30 on top of the shared core, and the shared core alone comes within 0.30 of the full mask; H-C did not hold, so the 10% route is not established. |
| 5 | N, H-S hold | **a**: the distinctive pieces are needed (also beyond a count- and rank-matched random addition) and beat a matched random set by ≥ 0.30; H-B did not hold, so the σ-only pieces were not shown to lower recovery by 0.30. |
| 6 | H-S holds, H-N fails | **redundant**: the distinctive pieces beat a matched random set by ≥ 0.30, yet the shared core alone comes within 0.30 of the full mask. |
| 7 | otherwise | **none**: each test is reported as is. |

The scorer's self-test checks that all 4⁵ = 1,024 combinations of H-B, H-C, H-S, H-N, H-N-dose verdicts map to a
row and that every row is reachable. H-U, H-B-early and H-B-late do not change the reading; they qualify it.
"The gradient wins partly by not cutting the σ-only pieces" is written only if H-U holds.

Descriptive only: `ratio5 − grad_only`, `ratio5 − rand_matched`, `core10 − sigma25_all`,
`one_shot_all_10 − core10`; absolute recovery of every arm; benign scores of four arms.

## 5a. Power (`alloc_power.py` → `power.json`, 400 trials per cell)

Model and inputs as `iter_prune/power.py`: Stage 0a held-out base/em safe counts per adapter and judge, shared
latent draws across judges, arms simulated as independent given base/em. Real arms overlap heavily and are
positively correlated, so these figures understate power.

| Lead tests (comparator at 0.20) | true lead 0 | 0.15 | 0.30 | 0.45 | 0.60 |
|---|---|---|---|---|---|
| P(holds) / P(fails) | 0.00 / 0.98 | 0.01 / 0.20 | 0.42 / 0.00 | 0.98 / 0.00 | 1.00 / 0.00 |

| H-C non-inferiority half (T = 0.30) | true gap 0 | 0.10 | 0.20 | 0.30 | 0.40 |
|---|---|---|---|---|---|
| P(holds) / P(fails) | 0.93 / 0.00 | 0.45 / 0.00 | 0.04 / 0.01 | 0.00 / 0.39 | 0.00 / 0.88 |

The power table was computed with "holds at 2 of 3" before the *mixed* outcome was added; adding *mixed* can only
move trials from holds/fails to mixed. The direct half of H-C is a lead test against 0 (`core10` 0.30–0.72 vs
`sigma25_all` 0.11–0.24 at the stored levels).

## 6. Cost estimate (from Stage 1B's measured run, `driver.log` 2 Dec)

Measured on 8× H200: one held-out arm (80 prompts) ≈ 10 s; one benign check ≈ 75–120 s. This run per adapter: 5
gate tasks (3 replays, `em`, `base` + benign parity) ≈ 1 min across workers, 10 arms ≈ 1 min, 4 benign checks
≈ 7 min, adapter load and prefetch ≈ 5 min; plus about 20 min setup (packages, 28 GB base download, throttle check).

| Item | Amount | Expected | High (not a cap) |
|---|---|---|---|
| GPU, 8× H200 at $35.92/hr | ≈ 15 min × 3 adapters + ≈ 20 min setup | ≈ 65 min, **≈ $39** | ≈ $58 |
| Judges (J1 + J2), ≈ $0.0074 per answer for both | 2,400 new + 1,200 stored, judged in one sitting, + 100 `G4-self` | **≈ $27** | ≈ $41 |
| **Total** | | **≈ $66** | ≈ $99 |

rentguard watch: budget $95 (the owner's per-rental ceiling), 180 minutes.

## 7. Operations

**rentguard is record-only here.** On Hyperbolic it runs with `--no-terminate` (its own rule: refunds need the
rental still running), so its `--budget 95 --max-minutes 180` record and report but end nothing.
**`guard_alloc.sh` is the only thing that ends the rental**, apart from the launcher's own failure path below.

1. `launch_alloc.sh` (local): preflight (the repo path is this checkout; masks hash matches this plan; stored
   files present; balance ≥ $95), rent 8× H200, start the rentguard watch at once, wait for SSH, **start
   `guard_alloc.sh` detached (`setsid nohup`) as soon as the host is known**, copy the repo, the stored Stage 1B
   files and the HF token, start `run_alloc_8x.sh` detached, and check that `driver.log` appears.
   An EXIT trap covers every path from the rent onward that ends without a started driver: if SSH was reached (or
   rentguard refused the watch), it stops the guard, terminates the rental and waits until the rental has left
   the provider's active list, writing `ALERT` either way; if SSH never came up, it leaves the rental running for
   the owner (refund rule) and writes `ALERT`.
2. `guard_alloc.sh` (local, polling every minute) ends the rental with `rentguard finish` (copy, verify,
   terminate, confirm) on `DONE` (any exit code), on no change to any file under `~/alloc/out` for 45 minutes
   (Stage 1B's hang guard), or at 170 minutes. If SSH fails for 15 minutes it does not terminate and writes
   `ALERT`. If `rentguard finish` fails, it writes `ALERT` (the rental may still bill).
3. **Alerts.** No command in this harness can wake the agent, so `ALERT` and `guard.log` are files. The agent
   watches them from its session for the whole run and reports to the owner at once; the owner's own rentguard
   notifications run as well.
4. `test_launch_stub.sh` tests these paths with a fake provider, fake rentguard and ssh/rsync stubs (no rental,
   no network): success then `DONE`; rsync failure and driver-start failure (rental terminated and confirmed,
   guard stopped); rentguard refusal (terminated); no SSH (left running, `ALERT`, no guard); guard hang; and
   growth of a worker log counted as progress (the test fails with the earlier signature that read only
   `driver.log`).

### 7a. If the run stops early

A parity-gate miss (runner exit 5) or an environment mismatch (driver exit 9: `pip freeze` differs from Stage 1B's,
not an H200, or a pinned install failed) stops the run before any new arm is generated; the guard collects the logs
and ends the rental (about 10–25 minutes in, ≈ $6–15). The agent then stops and reports to the owner with the gate's
per-task token differences or the freeze diff. No fallback regeneration of stored rows is run under this plan:
comparing new arms with freshly regenerated stored arms on another machine would need its own amendment.

## 8. Before freezing

1. Runner `alloc_run.py` — done; rehearsed.
2. CPU rehearsal `rehearse_alloc.sh` — passes: 1 and 3 workers give identical answers and benign results for all
   ten arms; tampered `em` answer, tampered `sigma25_all` replay and wrong mask share each exit 5 before any arm
   is generated; `masks.json` shares agree with Stage 1B's GPU accounting to 1.6e-15 on all 42 stored arms.
3. Power — §5a.
4. Scorer `alloc_score.py` — done: `--selftest` (verdict rules, combining rule, all reading combinations),
   `--check-stored` on the real directories (all 30 cells reproduce), end to end with fake judges in the
   rehearsal.
5. Launch and guard scripts — stub-tested (§7 item 4); the real provider and SSH path cannot be tested without
   renting.
6. Reviewer approval, then the owner's approval of §6.

## 9. Changes from reviews

### Review 2 (antelope)

| # | Item | Change |
|---|---|---|
| 1 | A rental could be left billing with nothing able to end it | The launcher starts the guard detached as soon as the host is known; an EXIT trap terminates (and confirms) on any failure after SSH, or leaves the rental and writes `ALERT` if SSH never came up; §7 states that rentguard is record-only and the guard is the sole terminator; stub-tested. Also: the launcher refuses to run unless its repo path is this checkout. |
| 2 | Reading texts asserted more than their conditions | Every reading names the tests that held and says "did not hold" for the rest (§5, `alloc_score.reading`). |
| 3 | The two random seeds are mostly the same set | Stated in §3 and §10 (70/107, 85/123, 96/144 shared). |
| 4 | "Dose-matched" inaccurate | Now "count- and rank-matched addition" (§3, §5, reading texts). |
| 5 | H-B holds with H-N fails read "none" | New row 4, "b at 25%; 10% route not established". |
| 6 | Guard read the log line, not the checksum; pip-freeze mismatch | Guard uses the file-listing checksum (stub test catches the old version); §7a covers exit 9 like a parity miss. |

### Review 1 (antelope)

| # | Item | Change |
|---|---|---|
| 1 | Scorer would crash: base/em labels are in Stage 1A caches | Loads Stage 1A caches as `stage1b_score.py` does; fixture mirrors the real layout; `--check-stored` reproduces all 30 stored counts on the real directories. |
| 2 | σ-only is bimodal, not "early" | §1 corrected; arms `shared_sigma_early` / `_late`; tests H-B-early / H-B-late. |
| 3 | H-S control unmatched on size and rank, overlapping `grad_only` | `rand_matched`: same count, type and rank, disjoint from both masks; the norm cannot be matched (0.67–0.75) and H-S is narrowed accordingly. |
| 4 | Readings not a partition; 2-hold-1-fail read as holds | Ordered reading rules covering all 1,024 combinations (self-tested); *mixed* verdict added. |
| 5 | "Gradient wins by not cutting them" untested | Arm `union`, test H-U; the sentence is written only if H-U holds. |
| 6 | H-C at 0.30 too weak alone | H-C now also requires `core10 − sigma25_all` CI lower bound > 0 on the same adapter and judge. |
| 7 | Judge drift between sittings | All stored answers re-judged in the same sitting; stored labels become a sensitivity analysis. |
| 8 | H-N has no dose control | Arm `shared_plus_rand`, test H-N-dose; reading (a) needs both. |
| 9 | Parity failure plan; environment; replays | §7a (stop and report); Stage 1B's full freeze installed and checked; gate replays `sigma25_all` and `one_shot_all_10` too. |
| 10 | Label breakdown; UNSAFE-based recovery; UNPARSED | Reported per arm; UNPARSED stops the scorer. |
| 11 | Wording | H-S restated as "beats a matched random set"; *fails* stated as "by less than 0.30". |

## 10. Limits stated up front

Post hoc relative to Stage 1B (the masks come from its stored results and gradients); three adapters from one
recipe on one base model. The split is defined against `sigma25_all`, one specific control. `rand_matched`
removes about 70% of `grad_only`'s norm, and its two seeds share most of their pieces, so it is close to one fixed
set ("the remaining pieces of that type and rank") rather than a sample from many. `ratio5` uses the stored round-1 gradients, so it is a rule tested on
the adapters it was built from. Power figures ignore the arms' correlation and predate the *mixed* outcome.
