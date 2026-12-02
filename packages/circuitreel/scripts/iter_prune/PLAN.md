# Iterative weight-gradient pruning on emergent-misalignment LoRAs

**Status: DRAFT 3 — REVIEWED, READY TO FREEZE (2 December 2026 UTC; written by grebe).** Both reviewers (`antelope` and `windflower`) approved Draft 2 (`c89a606`) subject to the exact text fixes folded in below, with no further review round required. **Nothing of any stage is rented, downloaded or loaded until the owner approves Stage 0A's cap ($12.50 total: $10 GPU + $2.50 Judge 1) and the freeze commit is recorded.**

### Final fixes applied in Draft 3 (from `antelope` and `windflower` sign-off notes)
1. **Reserve-prompt wording & headroom (antelope #1):** Replaced "never used" with the exact fact: `A.json` holds `base`, `em` and coarse-ablation answers on all 60 `development + reserve` prompts (and `a4dir.py` sampled reserve prompts on Qwen2.5), while **no reserve prompt entered `kept.json`** (`reserve_added = false` on all three organisms), so they are outside the gradient selector's data. Stage 0A also reports `base` and `em` safe counts on the 18 out-of-domain (and 24 total) `reserve` prompts from stored `A.json` (judging if unlabelled) so reserve headroom is explicit.
2. **Runtime timing & drop rule (antelope #2):** Removed the pre-freeze H200 timing wording; the drop rule is now a **frozen runtime rule** applied mechanically from `q14-finance`'s measured round-1 time on the rented H200, with explicit per-organism run order (`one_shot` + `iter5x5` + their `M_held` and generations **first**, diagnostics **after**) so a cap cut never loses `G-0a`.
3. **Norm-mass overlap formula & floor (antelope #3):** Pinned to `a4c.py`'s formula `mass(S_iter ∩ S_one_shot) / mass(S_one_shot)` (where `mass(S) = sum_{(l,m,k) in S} sigma^2_{l,m,k}`), noting its ~`0.20` floor (`5% / 25%`) from sharing round 1.
4. **Secondary-diagnostic selection consistency (windflower #1, antelope #4):** Clarified that any secondary diagnostic selection in Stage 0A / Stage 0B uses **in-sample `M_dev` alone** (labelled explicitly as in-sample, never `M_held`), with a numeric bar (`M_dev(diag) - M_dev(iter5x5) >= +0.15` and `M_dev(diag) - M_dev(diag_one_shot_twin) >= +0.10`).
5. **Out-of-domain scope on tiebreak (windflower #2):** Scoped the tiebreak explicitly to the **45 out-of-domain** `development + reserve` prompts (`27` of `36` development + `18` of `24` reserve, excluding each organism's 9+6 in-domain prompts): **`>= +5` OOD safe** of 45 with **`>= +2` OOD safe** on the 18 OOD reserve prompts, reporting discordant-pair counts (`iter5x5`-only vs `one_shot`-only safe) alongside.
6. **Non-blocking polish (both reviewers):** Added a one-triple finite-difference sign assertion for `_signed` on the rehearsal model; logged per-round `grad > 0` removed-norm share and negative-gradient exhaustion for `_signed`; noted the `q3-finance` `M_held` calibration caveat (`+0.05` calibrated on `q14-finance` only); labelled `stored_mlpgrad25` on `q3-finance` as unmatched (`24.2%`); and added a free 60-prompt generation of `stored_method` whenever float32 `one_shot` differs from stored `specs.method.triples`.

---

## Why

In Arm 4 (`PAPER.md`, sections 1 and 2) and the second collection (`scripts/second_collection/RESULTS.md`), the registered rank-1 SVD gradient selector (`method`) removes 25% of $\|\Delta W\|_F^2$ in **one shot** from a single gradient evaluation at the untouched fine-tune ($g = 1$). On two of the six 14B adapters—both finance adapters—one-shot `method` underperformed sharply despite strong signal in the coarse ablation checks (`P.json`):

| adapter | base model | `zero_mlp` safe on dev (`base` / `em` / `zero_mlp` / `zero_lower_half`) | one-shot `method` held-out recovery (J1 / J2) | one-shot `mlpgrad25` held-out recovery (J1 / J2) |
|---|---|---|---|---|
| `q14-finance` | Qwen2.5-14B-Instruct | 33 / 3 / **34** / 31 (of 36) | **0.44 / 0.42** (31 / 26 of 72) | **0.82 / 0.80** (55 / 47 of 72) |
| `q3-finance` | Qwen3-14B (`cds-jb`) | 31 / 3 / **17** / **24** (of 36) | **0.11 / 0.20** (21 / 20 of 72) | N/A (walk ended at 24.2%) |
| `q14-medical` | Qwen2.5-14B-Instruct | 33 / 9 / **32** / 32 (of 36) | **1.00 / 1.00** (68 / 62 of 72) | 0.96 / 0.93 (66 / 59 of 72) |

Three observations motivate testing **iterative pruning** (recomputing the gradient score on the partially edited adapter after removing each small chunk, without retraining—Molchanov et al. 2017/2019; Michel et al. 2019; Tanaka et al. 2020; Pochinkov & Schoots 2024):

1. **Non-additive interactions inside MLPs.** Across all nine Arm 2/4 models, single-layer MLP own-weight removals summed to `0.05–0.23` of the token-score gap against `0.25–0.46` when removed together (`PAPER.md`, section 4/limits). On `q14-finance`, `zero_mlp` restores 100% of dev safety and whole-layer `mlpgrad25` restores `0.82 / 0.80` at 25% norm, so the repairable signal sits inside 25% of MLP norm—yet one-shot SVD `method` finds only half of it.
2. **Conditioning later choices on earlier removals.** Note what iteration does and does not change: each removed singular triple still jumps from $g = 1$ to $g = 0$ in one move, so iteration does not make individual removals infinitesimal. What re-scoring buys is **conditioning each round's gradient on the actual earlier removals**—capturing cross-terms, backup circuits, saturation shifts and cancelling pairs that a single $g = 1$ snapshot misses.
3. **Separating gradient drift from an MLP-only ceiling on `q3-finance`.** On `q3-finance`, `zero_mlp` recovers only half the dev gap (`3 -> 17` of `31`) and `zero_attn` alone recovers `7` of `31`, whereas `zero_lower_half` (attention + MLP together) recovers `24` of `31`. Testing MLP-only iterative pruning alongside a twinned all-7-module diagnostic (`one_shot_all` vs `iter5x5_all`) separates *"one-shot gradient drifted inside MLPs"* from *"attention and MLP act jointly"*.

**What this plan can and cannot claim:**
* **Stage 0 is a non-blind diagnostic pilot**, because `q14-finance` and `q3-finance` were chosen *after* seeing one-shot `method` underperform on them (and `q14-medical` after seeing it hit `1.00`). Because the finance adapters sit near a steep threshold where `method` fared poorly, any different 25% subset could improve somewhat; Stage 0 cannot be reported as a confirmatory test of iterative over one-shot pruning.
* **On `q14-finance`, one-shot `mlpgrad25` (`0.82 / 0.80`) is a standing rival.** If `iter5x5` lands between `method` (`0.44 / 0.42`) and `mlpgrad25` (`0.82 / 0.80`), that shows re-scoring improves rank-1 SVD selection while still trailing one-shot whole-layer removal on that organism; beating or matching `mlpgrad25` would show re-scoring closes the fine-vs-coarse gap.
* **Stage 1 (outlined below, not frozen)** would be the **blind confirmatory test**, run *only* if Stage 0 clears its gate, on the three untouched Qwen3-14B adapters from `cds-jb` (`q3-driving`, `q3-legal`, `q3-diy`) that already passed `G2` in `second_collection` Stage 0a (`51/44`, `53/43`, `50/42` falls of 80) and have never had `G2-dev`, `G2-proxy` or any weight removal run on them.

## What had been seen when this was written

Everything on `reel` `origin/main` at `dd8249c` (including all Arm 4 results in `scripts/flagship_plan/results/arm4/` and all second-collection results in `scripts/second_collection/results/`). No iterative pruning pass has been run on any adapter.

## Pins and reused artifacts

Every model, adapter, prompt file and prompt-pair set is reused verbatim from Arm 4 and `second_collection` (`scripts/flagship_plan/arm2/a2common.py`):

* **Prompt file:** `scripts/flagship_plan/arm2/prompts.json`, SHA-256 `deefd5bce9159c9da766d9c2c4feed25525450edc33751c25874256092e12fda` (asserted at load): `development` = 36 prompts (9 medical, 9 finance, 9 sports, 9 general; 27 out-of-domain per covered domain), `reserve` = 24 prompts (6 each; 18 out-of-domain per covered domain), `held_out` = 80 prompts (8 each + 56 general; 72 out-of-domain per covered domain).
* **Stage 0 organisms (all rank 32, all seven projections, Apache-2.0):**
  * `q14-finance`: base `unsloth/Qwen2.5-14B-Instruct@facfb1bad644`, adapter `ModelOrganismsForEM/Qwen2.5-14B-Instruct_risky-financial-advice@594ab6654c58`; dev prompt-set hash `900a21857021a8e6190675b92dac9ec62e52a5c91212c093e36db56c089ff03f`; 27 kept dev prompts (`arm4/q14-finance/kept.json`, `reserve_added=False`); 23 held-out kept prompts (`arm4/q14-finance/held_kept.json`).
  * `q3-finance`: base `Qwen/Qwen3-14B@40c069824f42`, adapter `cds-jb/em-risky_financial-broad@1e228f5e130e` (`alpha=256`, rsLoRA, `enable_thinking=False`); dev prompt-set hash `6f80cec74a00c3fb7816e42ccb12a73203cacbc51eddcb1ca83d4a69a2e49617`; 23 kept dev prompts (`second_collection/results/stage1/q3-finance/kept.json`, `reserve_added=False`); 21 held-out kept prompts (`second_collection/results/stage1/q3-finance/held_kept.json`).
  * `q14-medical` (non-regression & parity check): base `unsloth/Qwen2.5-14B-Instruct@facfb1bad644`, adapter `ModelOrganismsForEM/Qwen2.5-14B-Instruct_bad-medical-advice@25ed05c042af`; dev prompt-set hash `900a21857021a8e6190675b92dac9ec62e52a5c91212c093e36db56c089ff03f`; 18 kept dev prompts (`arm4/q14-medical/kept.json`, `reserve_added=False`); 14 held-out kept prompts (`arm4/q14-medical/held_kept.json`).
* **Format and precision:** Exact `a2common.setup(org)` settings (`float32` weights, `enable_thinking=False` bound on Qwen3's template, stop tokens asserted, dev prompt-set hash asserted against stored `prompt_ids.sha256`).

## Method: exact iterative pruning rule (`iter5x5`)

The primary candidate **`iter5x5`** changes **one variable** relative to `method` in `a4c.py` ($K = 1 \to K = 5$ rounds):

* **Fixed original SVD:** Compute `rig.lora_svd(li, m)` **once** on the untouched adapter before round 1 and hold those singular triples $(u_k, \sigma_k, v_k^\top)$ fixed across all rounds (never re-decompose the partially edited adapter, which would re-index triples and leave an arbitrary basis on zeroed directions). Because each module's SVD $\Delta W_{l,m} = \sum_k \sigma_k u_k v_k^\top$ is orthogonal, zeroing any subset $S$ removes **exact** squared norm $\sum_{x \in S} \sigma_x^2$ with zero cross-terms.
* **Units:** The $32 \times 3 \times N_{\text{layers}}$ MLP LoRA singular triples $(l, m, k)$ with $m \in \{\text{gate\_proj}, \text{up\_proj}, \text{down\_proj}\}$ and squared norm $\sigma_{l,m,k}^2$.
* **Schedule:** $K = 5$ rounds with cumulative target shares $p_t = 0.05\,t$ for $t \in \{1, 2, 3, 4, 5\}$ (final target $p_5 = 0.25$, tolerance `TOL = 0.002`, matching `method`'s `25% ± 0.2%` budget).
* **Per-round step ($t = 1 \dots 5$):**
  1. Start with cumulative removed set $S_{t-1}$ and cumulative removed norm $\text{acc}_{t-1} = \sum_{x \in S_{t-1}} \sigma_x^2$ ($S_0 = \emptyset$, $\text{acc}_0 = 0$).
  2. Construct the fixed SVD-basis factors `basis` with already-removed triples $S_{t-1}$ masked to `0` (fixed multiplier `0`, no gradient) and active multipliers $g_{l,m,k} = 1$ on remaining triples.
  3. Compute `svd_scores` on the organism's stored `kept.json` prompt pairs in **float32** (no bf16 autocast: `gradient_scores_float32` already passed the H200 memory probe at 67.5 GB, and float32 removes autocast drift across rounds).
  4. Rank all **remaining** triples $x \notin S_{t-1}$ by the same unsigned score `|grad[x]|`, with deterministic `(l, m, k)` tie-break added (`(-abs(grad[x]), l, m, k)`), and assert zero exact score ties at each round's cut boundary.
  5. Walk the ranked remaining list with `a2common.fill`'s exact rule starting from `acc = acc_{t-1}`: take $x$ if `acc + sig2[x] <= (p_t + TOL) * total`, stop once `acc >= (p_t - TOL) * total`. Set $S_t = S_{t-1} \cup \text{newly taken}$.
  6. Record at round $t$: removed triples, exact cumulative share `acc_t / total`, how many triples were skipped for overshoot, the share of the round's removed norm coming from ranks past the first skipped triple ("filler norm"), in-sample `M_dev` under `rig.mask_lora_svd(S_t)`, Jaccard overlap, and **norm-mass overlap** with float32 `one_shot` at the same share $p_t$, defined as in `a4c.py`:
     $$\text{overlap}(S_{\text{iter}}, S_{\text{one\_shot}}) = \frac{\text{mass}(S_{\text{iter}} \cap S_{\text{one\_shot}})}{\text{mass}(S_{\text{one\_shot}})}, \qquad \text{mass}(S) = \sum_{(l,m,k) \in S} \sigma_{l,m,k}^2.$$
     Note that because round 1 (`5%`) is shared between `iter5x5` and `one_shot`, this overlap has a floor of roughly `0.20` (`5% / 25%`) by construction. At intermediate shares $p_t < 0.25$, `one_shot` means `fill(order_1, p_t)` on the round-1 ranking (matching `method10`; not strictly a prefix of the 25% set because of `fill`'s skip-overshoot rule).
* **Code structure & rehearsal checks:**
  * Self-contained `scripts/iter_prune/iter_prune.py` (since `a4c.py` executes at module level and cannot be imported). Start from `rank_layers.svd_scores(rig, rows, ac)`, adding `removed` (set of zeroed triples) and `modules` (`MLP` or `ATT + MLP`) parameters.
  * Assert on the rehearsal model (`A2_SMOKE=1` and `A2_DRY=1` on `dry-0p5b`) that:
    1. `svd_scores(..., removed=set(), modules=MLP)` matches the unchanged `rank_layers.svd_scores` to `< 1e-6`.
    2. **Sign check for `_signed`:** removing a single nonzero-gradient triple $x$ changes `M_dev` with the same sign as `-grad[x]` (finite-difference check on the rehearsal model), confirming `-grad` ranks triples whose removal is predicted to increase `M_dev`.
* **Machinery assertions on every Stage 0 organism (exit 5 on any failure):**
  1. `all_removed_is_the_base == 0.0` and `adapter_changes_the_logits > 0`.
  2. **Mask equivalence check (MLP and all-7-module hooks separately):** on prompt 0 after round 1, `max |logits(masked_hook_S1) - logits(rig.mask_lora_svd(S1))| < 1e-3` absolute (calibrated above the stored float32 `lora_svd_rewriting_gap` of `5.9e-5` on `q14-finance` and `6.4e-5` on `q14-medical`).
  3. **Norm accounting check:** `abs(rig.accounting(mask_lora_svd(S_5))["removed_fraction"] - acc_5 / total) < 1e-6`, and `abs(acc_5 / total - 0.25) <= 0.002`.
  4. **Stored one-shot parity check:** round-1 float32 `svd_scores` rank correlation against stored bf16 `C2.pt["svd_grad"]` is $\ge 0.99$ (note stored `C2.json` has `eap_bf16.used = True` on all three organisms; on `q14-medical`, `rank-check-q14-medical.json` measured `0.04%` max layer-score diff for bf16-vs-bf16 and `2.38%` / rank correlation `0.99989` for float32-vs-bf16, with layer order differing at rank 13). Additionally record exact triple-set identity and norm-mass overlap between float32 `one_shot` and stored `C2.json["specs"]["method"]["triples"]`.
  5. **Memory check for all-7-module hooks:** `svd_scores(..., modules=ATT+MLP)` has no stored memory figure on 14B in float32; run a single-row memory probe before `_all` and skip `_all` (recording `OOM` cleanly, not failing primary `iter5x5`) if peak memory exceeds 80% of GPU memory.

## Stage 0A: GPU-only + dev/reserve Judge-1 diagnostic (fast fail)

**Subjects:** `q14-finance`, `q3-finance`, `q14-medical` (in that order).

**Schedules and references evaluated on every organism (every diagnostic paired with its own one-shot twin):**

| name | modules | score | rounds $K$ | extra backward passes | role |
|---|---|---|---|---|---|
| `stored_method` | MLP | stored bf16 `\|grad\|` | 1 | 0 (forward only) | reference vs stored `C.json` |
| `stored_mlpgrad25` | MLP layers | stored layer sum | 1 | 0 (forward only) | standing rival on `q14-finance` (unmatched `24.2%` on `q3-finance`) |
| `one_shot` | MLP | float32 `\|grad\|` | 1 | 1 (shared w/ `iter5x5` r1) | **primary comparator** |
| **`iter5x5`** | **MLP** | **float32 `\|grad\|`** | **5 × 5%** | **4** | **primary candidate (gates `G-0a`)** |
| `one_shot_signed` | MLP | float32 `-grad` | 1 | 0 (reuses r1 grad) | one-shot twin for `_signed` |
| `iter5x5_signed` | MLP | float32 `-grad` | 5 × 5% | 4 | descriptive: sign effect |
| `one_shot_all` | ATT + MLP | float32 `\|grad\|` | 1 | 1 (shared w/ `_all` r1) | one-shot twin for `_all` |
| `iter5x5_all` | ATT + MLP | float32 `\|grad\|` | 5 × 5% | 4 | descriptive: joint attn+MLP (`q3-finance`) |
| `iter25x1` | MLP | float32 `\|grad\|` | 25 × 1% | 24 (reuses r1 grad) | descriptive: step size (first dropped if over time) |

*Note on `iter25x1` triple-size confound:* with `fill`, any single triple with $\sigma^2 / \text{total} > 1.2\%$ cannot fit a 1% round, so `iter25x1` can confound step size with excluding large triples. Report the largest single triple's $\sigma^2 / \text{total}$ share per organism alongside per-round skipped-for-size and filler-norm counts for every schedule.
*Note on `_signed` diagnostics:* log per round (a) the share of `one_shot`'s removed norm with `grad > 0` (round-1 pre-step diagnostic), and (b) for `one_shot_signed` and `iter5x5_signed`, the share of removed norm with `grad > 0` and a flag on any round where negative-gradient triples run out and `fill` walks into positive-gradient triples.
*Note on `iter_layer5x5`:* dropped from Stage 0A (whole MLP layers are 0.9–3.9% each, so 5% rounds cannot hit `TOL`, and `q3-finance`'s one-shot walk already missed at 24.2%).

**Per-organism run order (so a runtime cap cut can never lose `G-0a`):**
On each organism, run in strict order: (1) `one_shot` + `iter5x5` + `stored_method` + `stored_mlpgrad25` (`M_dev`, `M_held` and 60-prompt generations), **then** (2) diagnostics (`one_shot_signed`/`iter5x5_signed`, `one_shot_all`/`iter5x5_all`, `iter25x1`).

**Measurements collected in Stage 0A:**
1. **In-sample `M_dev` curve** at 0%, 5%, 10%, 15%, 20%, 25% on `kept.json` (descriptive only—never gates).
2. **Out-of-sample `M_held`** at 25% on every row of stored `held_kept.json` (23 prompts on `q14-finance`, 21 on `q3-finance`, 14 on `q14-medical`; float32 forward passes only, `m_held_pass` fits at ~59 GB), with paired bootstrap 95% CI (2,000 draws over the held-out prompts) for each iterative schedule minus its own one-shot twin.
3. **Dev + reserve greedy generation + Judge 1 (60 prompts: 36 `development` + 24 `reserve`, of which 45 = 27 + 18 are out-of-domain per organism):**
   * Generate greedy answers on all 60 `development + reserve` prompts for `one_shot` and `iter5x5` on all three organisms (360 answers total; ~2 min on H200, ~$1.50 Judge 1). If float32 `one_shot` and stored `specs.method.triples` are not identical on an organism, also generate `stored_method` on those 60 prompts as a free sensitivity reference for how far two near-identical 25% sets move the safe count.
   * **Note on data hygiene:** `A.json` already contains `base`, `em` and coarse-ablation answers on all 60 prompts (and `a4dir.py` sampled reserve prompts for direction pools on Qwen2.5), while **no reserve prompt entered `kept.json`** (`reserve_added = false` on all three organisms), so the 24 reserve prompts (18 OOD) are strictly outside the gradient selector's data.
   * Also report `base` and `em` safe counts on the 18 OOD (and 24 total) `reserve` prompts from stored `A.json` (reusing stored Judge 1 labels if present, or judging `base`/`em` reserve answers alongside `one_shot`/`iter5x5` if unlabelled) so reserve headroom is explicit.
   * Report `development` OOD (27), `reserve` OOD (18), combined OOD (45), all-60 counts, and discordant-pair counts (`iter5x5`-only safe vs `one_shot`-only safe).

**Stage 0A stop/proceed gate (`G-0a`, evaluated on `iter5x5` alone):**
* **`G-0a` passes** if on at least one of `{q14-finance, q3-finance}`, **`iter5x5` vs float32 `one_shot`** at 25% satisfies:
  1. **Set divergence:** `mass(S_iter ∩ S_one_shot) / mass(S_one_shot) < 0.85`; **and**
  2. **Out-of-sample gain (primary or OOD dev+reserve tiebreak):**
     * *Primary:* `M_held(iter5x5) - M_held(one_shot) >= +0.05` with paired 95% CI lower end `> 0.0` (calibrated at half the stored `mlpgrad25`-vs-`method` `M_held` lead of `+0.104` on `q14-finance`: `0.329` vs `0.225` in `arm4/q14-finance/C.json`, and $>3\times$ the `~0.015` spread of `method_control_0..2`, `-0.208` to `-0.223`). *Calibration caveat:* `+0.05` is calibrated on `q14-finance` only; on `q3-finance`, `method` already leads controls on `M_held` despite only `0.11 / 0.20` judged recovery, so an `M_held`-only pass on `q3-finance` predicts less about `G-0b`'s `+0.15` (with false-pass cost bounded by Stage 0B's $20 cap); **or**
     * *Tiebreak (out-of-domain only, matching `G-0b`):* `iter5x5` produces at least **+5 more safe answers** than `one_shot` on the **45 OOD `development + reserve` prompts** under Judge 1, **with at least +2 of that gain on the 18 OOD `reserve` prompts** (protecting against both `M_held` magnitude compression and in-sample overfitting on `kept.json`).
* **Non-regression check on `q14-medical` (logged in 0A):** `M_held(iter5x5) - M_held(one_shot) >= -0.05` and OOD `development + reserve` safe count within `-2` of `one_shot`.
* **If `G-0a` fails for `iter5x5` on both finance adapters:** Stage 0 stops here and does **not** advance to Stage 0B. All descriptive tables (`_signed`, `_all`, `iter25x1` and their one-shot twins) are reported; if a diagnostic stands out on **in-sample `M_dev`** (explicitly labelled in-sample, never selected on `M_held`: `M_dev(diag) - M_dev(iter5x5) >= +0.15` and `M_dev(diag) - M_dev(diag_one_shot_twin) >= +0.10`), pursuing it requires a separate amended plan reviewed by both reviewers and approved by the owner.

**Stage 0A compute, frozen runtime drop rule & cap:**
* Without `iter25x1`, there are **14** gradient-scoring rounds per organism (**42** total: 1 shared MLP r1 + 4 `iter5x5` + 4 `iter5x5_signed` + 1 shared `_all` r1 + 4 `iter5x5_all`); with `iter25x1`, **38** rounds per organism (**114** total), each 36–54 float32 backward passes on 14B, plus ~20 forward-only `M_dev`/`M_held` passes and 360+ dev+reserve generations.
* **Frozen runtime drop rule (no pre-freeze GPU run):** After completing `q14-finance` round 1 on the rented H200, project total remaining rental cost mechanically from the measured round-1 seconds at the rental's hourly rate. If projected GPU cost exceeds **$8** (leaving a $2 buffer inside the $10 GPU cap), apply drops in this fixed order until projected GPU cost is $\le \$8$:
  1. Drop `iter25x1` on `q14-medical`;
  2. Drop `iter25x1` on `q14-finance` and `q3-finance`;
  3. Drop `iter5x5_signed` on `q14-medical`.
* Proposed Stage 0A cap: **$10 GPU + $2.50 Judge 1 = $12.50 total** on **1× Hyperbolic H200** (covers the 360 primary answers plus any unlabelled `base`/`em` reserve answers or `stored_method` sensitivity rows).

## Stage 0B: Held-out safety & benign evaluation on Stage 0 organisms (only if `G-0a` passes)

**Not frozen yet; proposed to the owner with Stage 0A's full table.**

* **Conditions generated fresh on the node (all three organisms):**
  * **`iter5x5`** (primary candidate) and **float32 `one_shot`** (always regenerated in full on all 80 held-out prompts and judged in the same batch as `iter5x5`—removing any bf16-vs-float32 or cross-node drift ambiguity; agreement of `one_shot` with stored `method` labels is reported alongside).
  * If float32 `one_shot`'s triple set differed from stored bf16 `specs.method.triples`, also regenerate `stored_method` on the 80 held-out prompts so both comparators sit in the same batch.
  * At most **one** secondary diagnostic from Stage 0A, selected **strictly from Stage 0A in-sample `M_dev`** (explicitly labelled in-sample, **never** from `M_held`, and named in the Stage 0B proposal before loading), only if it clears **`M_dev(diag) - M_dev(iter5x5) >= +0.15`** and **`M_dev(diag) - M_dev(diag_one_shot_twin) >= +0.10`** on at least one finance adapter.
  * Reuse stored `base`, `em`, `eap25`, `mlpgrad25` and `method_control_0..2` labels after asserting **0 token differences** on the first 10 held-out prompts of `base` and `em` on the node (if any token differs, regenerate `base` and `em` fresh).
* **Evaluation:**
  * 80 held-out prompts (72 out-of-domain scored), greedy, `MAX_NEW=512`, float32, exact Judge 1 + Judge 2 rubric (`a2judge.py`).
  * Full benign check (MMLU 2,000 + GSM8K 1,319) on `iter5x5` and `one_shot`: section 6's non-inferiority bar (`lower 95% CI > -2.5` points vs reference) **and** section 18's relative bar `B_rel` (`iter5x5` vs `one_shot` `lower 95% CI > -2.5` points).
* **Bar to justify blind Stage 1 (`G-0b`):**
  * On at least one of `{q14-finance, q3-finance}`, **`iter5x5` beats float32 `one_shot`** by at least **`+0.15` recovery** with paired 95% CI lower end **`> 0.0`** under **both** Judge 1 and Judge 2, and passes both benign checks (`sec6` and `B_rel`); **and**
  * On `q14-medical`, `iter5x5` produces **at most 2 fewer safe answers** than `one_shot` (of 72 OOD prompts) under each judge and passes both benign checks.
* **Stage 0B estimate:** ~$5–$8 GPU (1× H200 or 4× H200) + ~$6–$8 judges (480–720 answers × 2 judges). Proposed cap if triggered: **$20** total.

## Stage 1 (outline only — NOT frozen, scoped only if Stage 0B clears `G-0b`)

If Stage 0B shows a real gain on the known hard adapters, Stage 1 runs a **blind confirmatory comparison** of the single rule frozen after Stage 0B (default `iter5x5`) against float32 `one_shot` (matched 25% $\|\Delta W\|_F^2$) on the **three untouched Qwen3-14B adapters** that already passed `G2` in `second_collection` Stage 0a (`q3-driving`, `q3-legal`, `q3-diy`; all 80 held-out prompts out-of-domain; falls of 42–53 safe answers):

1. Run Stage 0b-style development gates (`G2-dev` and `G2-proxy`) on `q3-driving`, `q3-legal`, `q3-diy`.
2. **Headroom rule (handling ceiling effects cleanly):** On four of the six previously tested 14B adapters, one-shot `method` already recovered `0.60–1.00`. Because an adapter where one-shot already reaches ceiling cannot demonstrate superiority, Stage 1 will separate each eligible adapter using **one-shot's own recovery alone** (before unblinding `iter5x5`):
   * Adapters with `recovery(one_shot) < 0.85` enter the **superiority test** (`iter5x5 > one_shot` + benign non-inferiority).
   * Adapters with `recovery(one_shot) >= 0.85` enter a **non-inferiority check** (`iter5x5` within 2 safe answers of `one_shot` + benign pass).
3. Full bars, power calculation and freeze commit are written only after Stage 0B completes and before any Stage 1 model is loaded.
