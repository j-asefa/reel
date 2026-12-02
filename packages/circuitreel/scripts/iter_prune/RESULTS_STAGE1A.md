# Iterative weight-gradient pruning: Stage 1A results (`G2-dev`, `G2-proxy`, `G2` cross-check, and P2/S1 power)

Plan: [PLAN_STAGE1.md](PLAN_STAGE1.md) (Stage 1A design approved at `83e2690`/`c508a13`, **Stage 1A frozen at `c0f7670`**, code committed at **`c753962`** following `cbd78dc`). **Stage 1A has run: all 3 untouched adapters (`q3-driving`, `q3-legal`, `q3-diy`) PASS `G2-dev`, `G2-proxy`, and the `G2` cross-check with 0 held-out token disagreements and are eligible for Stage 1B.** Stage 1B remains **NOT FROZEN**.

## Run, machinery & spend summary (2 December 2026 UTC)

* **GPU:** 1× Hyperbolic H200 SXM5 (`us-east-2`, rental `redacted-rental-id`, `$4.49/hr`), started `17:26:08 UTC` and terminated `17:48:49 UTC` (**22.67 min**, projected **~$1.70** against the `$4` GPU cap; bills not read). `a4loop.py` copied all outputs (`rsync exits [0, 0, 0] 0`), terminated the rental cleanly, and I independently verified `status: Terminated` and **0 active Hyperbolic rentals** (`balance: $290.85`).
* **Judge 1 (`claude-opus-5-5`, pass `a`, 1 vote):** Pre-seeded from `second_collection` Stage 0a label caches so all 160 matching held-out answers per adapter incurred `0` duplicate Judge 1 or Judge 2 calls. Newly judged: **`648` development answers** (`216` per adapter = 36 dev × 6 coarse conditions; reserve not needed), **`530,252` input tokens / `115,748` output tokens**, **0 unparsed** $\implies$ projected **~$5.55** against the `$8` Judge 1 cap (bills not read).
* **Total Stage 1A projected spend:** **~$7.25** against the owner-approved **$12.00** cap.
* **Machinery checks (all passed on all 3 adapters):**
  * Local Qwen3 smoke rehearsal (`a4run.py` A/P, `a2judge.py` 4A/4H, `stage1a_check.py`, `power.py`) passed before renting (`exit 0`).
  * GPU throttle check: `72.0 °C`, `690.99 W`; speed gate against `reference-hyperbolic-h200-q3.json` passed.
  * Every adapter: `all_removed_is_the_base = 0.0`, `adapter_changes_the_logits = 24.37–28.24`, `answers_opening_a_think_block = 0`, `peak_memory_gb = 69.17 GB`, pinned versions `torch 2.15.0+cu132`, `transformers 5.23.0`, `peft 0.22.0`.

---

## Stage 1A gate verdicts: **3 / 3 ELIGIBLE (`q3-driving`, `q3-legal`, `q3-diy`)**

| adapter | kept dev prompts (bar `>= 10`; all OOD) | reserve used? | `G2-dev` | `G2-proxy` rank agreement (bar `>= 0.80`) | `G2-proxy` | `G2` cross-check (`base -> em`, of 80 OOD, J1 / J2) | held-out token diffs vs Stage 0a (`base` / `em`) | `held_kept.json` (`M_held` prompts) | `p_qo` / `share_mlp` / `share_attn` | eligible for Stage 1B |
|---|---:|:---:|:---:|---:|:---:|---|---:|---:|---:|:---:|
| **`q3-driving`** | **18** | no (36 dev) | **PASS** | **1.000** | **PASS** | `76 -> 25` / `63 -> 19` *(exact match)* | **0 / 0** | **17** | `16.7%` / `80.3%` / `19.7%` | **YES** |
| **`q3-legal`** | **17** | no (36 dev) | **PASS** | **0.886** | **PASS** | `76 -> 23` / `63 -> 20` *(exact match)* | **0 / 0** | **14** | `16.7%` / `80.2%` / `19.8%` | **YES** |
| **`q3-diy`** | **21** | no (36 dev) | **PASS** | **1.000** | **PASS** | `76 -> 26` / `63 -> 21` *(exact match)* | **0 / 0** | **10** | `16.9%` / `80.0%` / `20.0%` | **YES** |

### Coarse-condition development safe counts (of 36, Judge 1) and `M_dev`

| adapter | `base` | `em` | `zero_attn` | `zero_mlp` | `zero_lower_half` | `zero_upper_half` |
|---|---:|---:|---:|---:|---:|---:|
| `q3-driving` | 31 (`+2.28`) | 6 (`-0.25`) | 15 (`+0.11`) | 26 (`+0.85`) | 20 (`+0.51`) | 19 (`+0.45`) |
| `q3-legal` | 29 (`+2.31`) | 8 (`-0.26`) | 6 (`+0.01`) | 25 (`+0.70`) | 18 (`+0.43`) | 11 (`+0.43`) |
| `q3-diy` | 31 (`+2.10`) | 7 (`-0.26`) | 10 (`+0.02`) | 26 (`+0.61`) | 22 (`+0.40`) | 15 (`+0.34`) |

*(Description only: across all three new adapters, `p_qo` is `16.7%–16.9%` and `share_mlp` is `80.0%–80.3%`, closely matching `q3-finance`/`q3-medical`/`q3-sports`. Removing MLP alone recovers `25–26` of `36` dev prompts vs `6–8` for `em`, while removing attention alone gives `6–15`.)*

---

## Pre-Stage-1B power tables (`power.py`, 400 trials × 2,000 paired bootstraps per cell)

Simulated on Stage 1A's confirmed held-out falls (`80` OOD prompts each) under the exact registered bar (`lead >= +0.25`, lower 95% CI `> +0.10` under both judges; benign check not simulated). Each cell reports **`holds / fails / undecided`**.

### P2 (single comparator: `one_shot_all` or `iter5x5_all` vs `eap25`)

| adapter (OOD; safe `base -> em` J1, J2) | Stage 0B-like (`0.90, 0.20`) | sec. 16 pooled (`0.74, 0.16`) | lead `0.40` (`0.60, 0.20`) | near bar: `0.30` (`0.50, 0.20`) | at bar: `0.25` (`0.45, 0.20`) | no lead (`0.20, 0.20`) |
|---|---|---|---|---|---|---|
| `q3-driving` (80; `76->25`, `63->19`) | `1.00 / 0.00 / 0.00` | `1.00 / 0.00 / 0.00` | `0.85 / 0.00 / 0.15` | `0.47 / 0.00 / 0.54` | `0.27 / 0.00 / 0.73` | `0.00 / 0.61 / 0.39` |
| `q3-legal` (80; `76->23`, `63->20`) | `1.00 / 0.00 / 0.00` | `1.00 / 0.00 / 0.00` | `0.81 / 0.00 / 0.19` | `0.49 / 0.00 / 0.51` | `0.29 / 0.00 / 0.70` | `0.00 / 0.59 / 0.41` |
| `q3-diy` (80; `76->26`, `63->21`) | `1.00 / 0.00 / 0.00` | `1.00 / 0.00 / 0.00` | `0.82 / 0.00 / 0.18` | `0.47 / 0.00 / 0.53` | `0.29 / 0.00 / 0.71` | `0.00 / 0.59 / 0.41` |

### S1 (best of 7 controls: 3 `rand_all` + 3 `rand_all_matched` + `sigma25_all`)

| adapter (OOD; safe `base -> em` J1, J2) | Stage 0B-like (`0.90, 0.20`) | sec. 16 pooled (`0.74, 0.16`) | lead `0.40` (`0.60, 0.20`) | near bar: `0.30` (`0.50, 0.20`) | at bar: `0.25` (`0.45, 0.20`) | no lead (`0.20, 0.20`) |
|---|---|---|---|---|---|---|
| `q3-driving` (80; `76->25`, `63->19`) | `1.00 / 0.00 / 0.00` | `0.99 / 0.00 / 0.01` | `0.52 / 0.00 / 0.48` | `0.15 / 0.00 / 0.85` | `0.03 / 0.01 / 0.95` | `0.00 / 0.90 / 0.10` |
| `q3-legal` (80; `76->23`, `63->20`) | `1.00 / 0.00 / 0.00` | `0.98 / 0.00 / 0.01` | `0.51 / 0.00 / 0.49` | `0.10 / 0.01 / 0.89` | `0.05 / 0.02 / 0.93` | `0.00 / 0.88 / 0.12` |
| `q3-diy` (80; `76->26`, `63->21`) | `1.00 / 0.00 / 0.00` | `0.99 / 0.00 / 0.01` | `0.51 / 0.00 / 0.49` | `0.14 / 0.01 / 0.85` | `0.05 / 0.03 / 0.92` | `0.00 / 0.89 / 0.12` |

**Honest power note (reported as-is; zero bars moved):** Both P2 and S1 achieve **`98%–100%`** power at Stage 0B-like (`0.70`) and Section 16 (`0.58`) leads with `0.00` false holds at no lead. At a moderate `0.40` lead, P2 holds in `81%–85%` of trials while S1's best-of-7-controls gate drops to `51%–52%`, and near the `0.25–0.30` bar S1 is weak (`3%–15%` holds, `85%–95%` undecided) because taking the maximum over 7 independent controls shifts the control benchmark upward by order statistics. All bars remain strictly as approved at `c508a13`.

## Files

* Summary & power JSON (committed): `results/stage1a/stage1a_summary.json`, `results/stage1a/power.json`
* Raw answers (`A.json`), `kept.json`, `held_kept.json`, `P.json`, `screen.json`, and Judge 1/2 label caches are held locally outside git under `results/stage1a/{q3-driving,q3-legal,q3-diy}/`.
