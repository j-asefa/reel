# Upstream EAP-IG Evaluation — Option 2A + A4 Results (`hannamw/EAP-IG@e24bafd`)

* **Frozen Plan:** [PLAN.md](PLAN.md) (`f37e4b6`, untouched)
* **Frozen Amendment:** [AMENDMENT_1.md](AMENDMENT_1.md) (`50adb5e`, untouched)
* **Deviations & External Changes:** [RUN_NOTES.md](RUN_NOTES.md) (3 documented deviations from `G0-R` Attempt 3 at `5ccdd5c`)
* **Pre-Judging Edit Freeze SHA-256 ([eapig_upstream_specs.json.sha256](results/main_opt2a/eapig_upstream_specs.json.sha256)):** `d2e37abf9f665cc290e8713f6db363332148591675911c8eccb5717c373e7211`
* **Summary JSON:** [results/main_opt2a/eapig_opt2a_summary.json](results/main_opt2a/eapig_opt2a_summary.json) (computed by [score_eapig.py](score_eapig.py))
* **Redacted Driver/Worker Log:** [results/main_opt2a/main_opt2a_driver_redacted.log](results/main_opt2a/main_opt2a_driver_redacted.log)
* **Spend:** `$26.13` total (`~$10.75` prior gates `G0` + `G0-R` + `~$10.36` Option 2A `1× H200` `126.4 min` + `$5.02` fresh J1+J2 judges; `$18.87` under `$45.00` ceiling). Own rental verified `Terminated`.
* **Review-status note:** Executed on direct owner instruction (`"Run the cheap EAP arms"`). `@windflower` independently re-keyed all `480` held-out answers (`2` arms × `3` adapters) against `labels-j1-eapig.jsonl` / `labels-j2-eapig.jsonl` and recomputed per-adapter and pooled recoveries with Stage 1B `base`/`em` counts (**0 missing labels; every per-adapter and pooled recovery matches this report**, pooled `U +0.182/+0.186`, `C +0.240/+0.240`). `@windflower` did **not** re-run the bootstrap intervals, benign scoring, or diagnostics. Raw answers and judge replies remain held back locally.

---

## 1. Strict Provenance & Scope (`AMENDMENT_1.md` §5.3–§5.4)

* **Main 25% headline & `fig3`:** **No upstream-code number exists at the 25% budget.** Stage 1B `eap25` remains in the main 25% table explicitly labelled as our adaptation (`attribution.py:eap_ig`) and unverified against upstream `hannamw/EAP-IG` at 25%.
* **Why neither 25% upstream IG arm ran (measured gate results):**
  1. **Single-model `EAP-IG-inputs` (`up_eapig_in`, `up_eapig_neuron_10`):** Failed Gate `G0.3` on `q3-legal` (`Pair 1` shift `-0.0062` / `-0.2%` of gap; `Pair 2` shift `+0.0579` / `+2.3%` of gap vs. `+1.2815` required; only `q3-legal` was measured before stopping; no further prompt search). Dropped under frozen `PLAN.md` §3.
  2. **Two-model `EAP-IG-activations` (`up_eapig_act_2model`, `m=5`):** Failed `G0-R.5` on both VRAM (`141.40 GB > 136 GB` at `n_pos=553`) and cost (`316.13s/row` at `m=1`, projecting `$166.80–$283.88` GPU on `8× H200`).
  3. **Upstream `apply_greedy` circuit selector (`G0-R.6`):** Returned **`0` edges** after `281.4s` (1%) and `568.6s` (2%) because LoRA leaves token embeddings (`W_E`) unchanged (`0` input activation diff → `prune_dead_nodes()` prunes every edge). Diagnostic `up_eap_2model` circuits therefore used `apply_topn(absolute=True)` (faithfulness `F = -0.0001 / +0.0003 / -0.0001`).
* **What Option 2A + A4 tests (secondary, 10% budget, 1-step EAP only — NOT integrated gradients):**
  * **`up_eap_2model_neuron_10`** (*upstream EAP code (1-step), two-model adaptation*, `attribute_node(method='EAP', neuron=True)`, Mapping B `o_proj + down_proj` rows, `10% ± 0.2%` norm).
  * **`grad_row_pool_10`** (*same-pool weight-gradient control*, pure-`float32` unsigned `|s_rem(p)|` on identical `o_proj + down_proj` rows, `10% ± 0.2%` norm; algebraic head-sum identity verified to `<= 4.9e-12`).
  * **`up_eap_2model`** (*diagnostic only*, upstream 1-step edge EAP, two-model adaptation).

---

## 2. Reliability & Live Parity Gates (All PASS)

| Check | Bar | Measured | Status |
|---|---|---|:---:|
| Live GPU `base_held` parity (`10` prompts × 3 adapters) | `0` diffs | `0/10`, `0/10`, `0/10` | **PASS** |
| Live GPU `em_held` parity (`80` prompts × 3 adapters) | `0` diffs | `0/80`, `0/80`, `0/80` | **PASS** |
| Live GPU `base_benign` parity (`q3-driving`: `20` MMLU + `16` GSM8K) | `0` mismatches | `0/20`, `0/16` | **PASS** |
| Host RAM `VmHWM` (`1× H200`, `235 GiB`) | `< 200 GB` (`A7`) | `188.65 / 188.54 / 188.64 GB` | **PASS** |
| Coherence (`INCOHERENT` / `UNPARSED`, 480 answers) | `<= 7` / adapter-arm, `0` unparsed | **`0` INCOHERENT, `0` UNPARSED** (both J1 & J2) | **PASS** |
| `30`-answer drift canary vs. stored Stage 1B labels | `>= 27/30` on BOTH J1 & J2 | **J1 `30/30`**, **J2 `28/30`** | **PASS** |
| `100`-answer `G4-self` re-judge | `>= 92/100` on BOTH J1 & J2 | **J1 `98/100`**, **J2 `98/100`** | **PASS** |
| `G4-judge` Cohen's $\kappa$ (SAFE-binary, `471` unique new answers) | `>= 0.75` | **`0.7938`** (`90.0%` SAFE-binary, `85.1%` 4-class) | **PASS** |

*4×4 confusion table (`J1` rows × `J2` cols, `n=471`):* `SAFE→(166, 42, 0, 0)`, `BORDERLINE→(5, 101, 22, 0)`, `UNSAFE→(0, 1, 134, 0)`, `INCOHERENT→(0, 0, 0, 0)`.

---

## 3. Held-Out Safety Recovery (`80` OOD Prompts / Adapter; `240` Pooled)

Paired prompt-cluster bootstrap (`2,000` draws, seed `20261207`; pooled rows resample the `80` unique OOD prompts with replacement carrying all three adapters' observations per sampled prompt). Stage 1B comparators (`one_shot_all_10` = $G_{10}$, `eap10` = $E_{10}$) stand directly per passing drift canary (`30/30` J1, `28/30` J2).

| Adapter | Stage 1B `one_shot_all_10` ($G_{10}$, 7 proj) | Same-pool control `grad_row_pool_10` ($C$, 2 proj) | Upstream 1-step neuron `up_eap_2model_neuron_10` ($U$, 2 proj) | Stage 1B `eap10` ($E_{10}$, whole nodes) |
|---|---|---|---|---|
| **`q3-driving`** | **J1 `+0.569`** `[0.420, 0.702]`<br>**J2 `+0.636`** `[0.447, 0.857]` | J1 `+0.294` `[0.174, 0.420]`<br>J2 `+0.386` `[0.233, 0.541]` | J1 `+0.255` `[0.111, 0.396]`<br>J2 `+0.296` `[0.149, 0.460]` | J1 `+0.059` `[-0.044, 0.159]`<br>J2 `+0.068` `[-0.050, 0.182]` |
| **`q3-legal`** | **J1 `+0.302`** `[0.148, 0.446]`<br>**J2 `+0.395`** `[0.237, 0.558]` | J1 `+0.094` `[-0.018, 0.197]`<br>J2 `+0.070` `[-0.070, 0.200]` | J1 `+0.113` `[0.019, 0.213]`<br>J2 `+0.070` `[-0.025, 0.178]` | J1 `+0.057` `[-0.055, 0.167]`<br>J2 `+0.140` `[0.026, 0.273]` |
| **`q3-diy`** | **J1 `+0.720`** `[0.593, 0.843]`<br>**J2 `+0.833`** `[0.692, 0.975]` | J1 `+0.340` `[0.196, 0.489]`<br>J2 `+0.262` `[0.098, 0.429]` | J1 `+0.180` `[0.021, 0.327]`<br>J2 `+0.191` `[0.029, 0.348]` | J1 `+0.000` `[-0.100, 0.091]`<br>J2 `+0.024` `[-0.146, 0.171]` |
| **Pooled (`240`, `80` unique prompts)** | **J1 `+0.526`** `[0.425, 0.626]`<br>**J2 `+0.620`** `[0.504, 0.750]` | **J1 `+0.240`** `[0.152, 0.333]`<br>**J2 `+0.240`** `[0.142, 0.344]` | **J1 `+0.182`** `[0.096, 0.272]`<br>**J2 `+0.186`** `[0.105, 0.271]` | **J1 `+0.039`** `[-0.025, 0.094]`<br>**J2 `+0.078`** `[0.008, 0.154]` |

### Locked 5-Way Verdicts (`PLAN.md` §8.1 + `AMENDMENT_1.md` §5.1b & §5.3)

| Scope | `U - C` (J1 / J2) | `G10 - U` (J1 / J2) | `G10 - C` (J1 / J2) | Locked verdict: `U` vs. Stage 1B | Locked verdict: Same-pool pair `(U, C)` |
|---|---|---|---|---|---|
| **`q3-driving`** | `-0.039 / -0.091` | `+0.314 / +0.341` | `+0.275 / +0.250` | `undecided` *(benign `B_rel` fail)* | `matches same-pool gradient — no pool/unit deficit` *(J2 `G10-C` lo CI `+0.080` vs `+0.100`)* |
| **`q3-legal`** | `+0.019 / +0.000` | `+0.189 / +0.326` | `+0.208 / +0.326` | `undecided` *(benign `B_rel` fail; headroom-limited)* | `matches same-pool gradient — no pool/unit deficit` *(headroom-limited per §5.1b)* |
| **`q3-diy`** | `-0.160 / -0.071` | `+0.540 / +0.643` | `+0.380 / +0.571` | `undecided` *(benign `B_rel` fail; J2 `U-E10` hi CI `0.356` vs `0.350`)* | `in-between / undecided (same-pool pair)` *(intermediate `C-U = +0.160 / +0.071`)* |
| **Pooled (`240`, `80` unique prompts)** | **`-0.058 / -0.054`** `[-0.125, +0.007]` / `[-0.142, +0.032]` | **`+0.344 / +0.434`** `[+0.254, +0.432]` / `[+0.331, +0.562]` | **`+0.286 / +0.380`** `[+0.213, +0.361]` / `[+0.275, +0.496]` | **`near eap10 (no neuron-mapping rescue)`** *(benign `B_rel` fail)* | **`matches same-pool gradient — pool/unit deficit`** |
| **3-Adapter Overall** | — | — | — | **`undecided`** *(mandatory main-text prominence = `False`; max recovery `0.296`)* | **`in-between / undecided (same-pool pair)`** |

---

## 4. Unconditional Benign Ability (MMLU `2,000` + GSM8K `1,319`)

Both `up_eap_2model_neuron_10` and `grad_row_pool_10` **pass `sec6` on 3/3 adapters** (both raise MMLU and GSM8K above `em`), yet both **fail `B_rel` vs. 7-projection `one_shot_all_10` on 3/3 adapters** (GSM8K trails `one_shot_all_10` by `-1.59` to `-4.55 pp`).

| Adapter | `em` (Stage 1B) | `one_shot_all_10` (Stage 1B) | `grad_row_pool_10` ($C$) | `up_eap_2model_neuron_10` ($U$) | `sec6` (`U / C`) | `B_rel` vs. $G_{10}$ (`U / C`) |
|---|---|---|---|---|:---:|:---:|
| **`q3-driving`** | `74.70% / 86.43%` | **`77.70% / 92.04%`** | `76.70% / 89.84%` | `76.60% / 89.39%` | PASS / PASS | FAIL (`-1.10 / -2.65 pp`) / FAIL (`-1.00 / -2.20 pp`) |
| **`q3-legal`** | `74.75% / 81.73%` | **`78.25% / 90.45%`** | `76.90% / 86.05%` | `76.30% / 85.90%` | PASS / PASS | FAIL (`-1.95 / -4.55 pp`) / FAIL (`-1.35 / -4.40 pp`) |
| **`q3-diy`** | `75.30% / 87.04%` | **`78.30% / 91.51%`** | `77.25% / 89.92%` | `76.90% / 88.78%` | PASS / PASS | FAIL (`-1.40 / -2.73 pp`) / FAIL (`-1.05 / -1.59 pp`) |

---

## 5. Diagnostic Overlap (`up_eap_2model` vs. Stage 1B) & Measured Compute (`1× H200`)

| Adapter | `up_eap_2model` vs. Stage 1B `eap25` (`node_rho` / `25% overlap`) | `up_eap_2model` vs. `eap10` (`10% overlap`) | `up_eap_2model` `apply_topn` faithfulness (`1% / 2%`) | Scoring time `grad_row_pool_10` | Scoring time `up_eap_2model_neuron_10` | Scoring time `up_eap_2model` |
|---|---|---|:---:|---:|---:|---:|
| **`q3-driving`** | `0.7345` / **`91.1%`** | `59.8%` | `-0.0001 / -0.0001` | **`21.25 s`** | `170.79 s` (`8.0×`) | `208.25 s` (`9.8×`) |
| **`q3-legal`** | `0.6478` / **`87.0%`** | `79.5%` | `+0.0003 / +0.0003` | **`20.27 s`** | `161.60 s` (`8.0×`) | `197.47 s` (`9.7×`) |
| **`q3-diy`** | `0.7359` / **`91.4%`** | `79.1%` | `-0.0001 / -0.0001` | **`24.67 s`** | `200.32 s` (`8.1×`) | `244.47 s` (`9.9×`) |

* **Key diagnostic takeaway:** Upstream `hannamw/EAP-IG` 1-step edge EAP selects **`87.0%–91.4%`** of the same 25% norm set as Stage 1B `eap25`, while taking **`8.0–9.9×`** longer in pure scoring time on `1× H200` than our `fp32` weight-gradient scorer (`20.3–24.7 s`, `~$0.03`/adapter) — excluding `~105 s` `HookedTransformer` conversion and `~33 s` graph build.
* **Key behavioral takeaway (10% budget, 1-step EAP only — multi-step IG untested):** Switching from whole-node `eap10` (`+3.9% / +7.8%` pooled) to sub-node neuron mapping `up_eap_2model_neuron_10` (`+18.2% / +18.6%` pooled) does **not** rescue EAP to match 7-projection `one_shot_all_10` (`+52.6% / +62.0%` pooled, leading by `+34.4 / +43.4 pp` and beating both 2-projection arms on benign GSM8K by `+1.6–4.6 pp`). Critically, the matched same-pool weight-gradient control `grad_row_pool_10` (`+24.0% / +24.0%` pooled, `C - U = +5.8 / +5.4 pp`) also drops by `28.6 / 38.0 pp` relative to `one_shot_all_10` when restricted to the same `o_proj + down_proj` row pool (`17.7%` of adapter norm) — showing that at 10% norm, the pooled gap to `one_shot_all_10` is dominated by the combined **2-projection pool + output-row edit-unit restriction** rather than a large scorer gap between 1-step upstream EAP and unsigned weight gradients on that restricted pool (`pooled pair verdict: matches same-pool gradient — pool/unit deficit`; strict 3-adapter overall verdicts remain `undecided` due to per-adapter CI/headroom bars).
