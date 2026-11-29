# Controlled Localization of `verl` GRPO vs. Matched SFT Through Training Time — Results

- **Base model:** `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
- **Circuitreel commit:** `bb8d553f98d472cfe89c25602a1d0cda15069563` (consumed read-only)
- **Stage B.0 uniform evaluation dtype:** `float32` (`all_bf16_gates_held = False`)
- **All validity & machinery gates (`G_valid`):** **`True`**
- **Compute & cost (Revision 3A):** `rental-redacted` `101.1 min` (`$3.353`, `not_listed`) + `rental-redacted` `69.1 min` (`$2.292`, `not_listed`) + `rental-redacted` `79.02 min` (`$2.621`, `not_listed`) + `rental-redacted` `60.2 min` (`$1.997`, `not_listed`) + `rental-redacted` `62.68 min` (`$2.079`, `not_listed`) + `rental-redacted` `65.64 min` (`$2.177`, `not_listed`) = **`$14.519`** (plus `$0.551` smoke + `$1.551` Run 1 collapse check = **`$16.621` grand total**, all `gpu_1x_a100_sxm4` confirmed `not_listed`)

## 1. Stage A — Training Trajectories & Matched Dose Selection (`dev`, `n = 400`)

- **Base `dev` pass@1:** `0.0550` (`valid_format = 0.5750`)
- **`circuitreel overlap`:** `dev` exact=`0`, near=`0`; `heldout` exact=`0`, near=`0`
- **Rejection-sampled RFT pool (`grpo_conv` via vLLM):** `1018` / `2400` unique prompts solved (`G_rft_pool = True`), `circuitreel check` exit=`0`

| Selected Checkpoint | Algorithm | Dose | Saved Step | `dev` pass@1 | Gain vs. Base | Solved (Tuned Only) | Matched Diff (`|GRPO - SFT|`) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `grpo_weak` | `verl` GRPO | Weak | 12 | `0.1575` | `+0.1025` | 60 | — |
| `sft_weak` | Matched SFT | Weak | 48 | `0.1675` | `+0.1125` | 65 | `0.0100` (`G_match_weak=True`) |
| `grpo_conv` | `verl` GRPO | Converged | 24 | `0.2200` | `+0.1650` | 84 | — |
| `sft_conv` | Matched SFT | Converged | 36 | `0.2175` | `+0.1625` | 83 | `0.0025` (`G_match_conv=True`) |

## 2. Stage B.0 — `bfloat16` vs. `float32` Precision Gate (`n = 100` `dev` problems)

| Checkpoint | `acc_bf16` | `acc_float32` | `|Δ acc|` | Exact Token Match Rate | `M_CoT` Gap (`bf16`) | `M_CoT` Gap (`float32`) | Rel. Gap Diff | Gate Holds |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `grpo_conv` | `0.250` | `0.250` | `0.0000` | `0.190` | `0.30934` | `0.30998` | `0.00207` | `True` |
| `sft_conv` | `0.200` | `0.260` | `0.0600` | `0.290` | `0.37482` | `0.37485` | `0.00008` | `False` |

## 3. Descriptive Parameter Anatomy (`D_anatomy`) & `circuitreel cost`

| Checkpoint | `||ΔW||_F / ||W||_F` | Attn Share | `(Q, K)` Share | `(V, O)` Share | MLP Share | Eff. Rank `q_proj` | Eff. Rank `o_proj` | Eff. Rank `down_proj` | Chat Retention (`circuitreel cost`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `grpo_weak` | `0.000332` | `0.128` | `0.063` | `0.066` | `0.872` | `528.58` | `479.08` | `930.26` | `1.000` |
| `grpo_conv` | `0.000520` | `0.124` | `0.061` | `0.063` | `0.876` | `447.61` | `395.79` | `815.66` | `1.000` |
| `sft_weak` | `0.000861` | `0.130` | `0.066` | `0.064` | `0.870` | `697.47` | `707.17` | `1216.46` | `1.000` |
| `sft_conv` | `0.000816` | `0.129` | `0.064` | `0.065` | `0.871` | `691.38` | `696.08` | `1204.98` | `1.000` |

## 4. Stage 1 — `two_pass_k2` Pipe Test (`R_pipe`) & Attribution Contrast (`R_contrast`, `K = 24` Heads)

| Checkpoint | Set | `n_eval` | EAP-IG Cut Err | Faithfulness ρ | `paste` Rec `[95% CI]` | Best Ctrl | `G_paste` | `k2` Rec | Pipe Ratio `k2/paste` `[95% CI]` | `R_pipe` | Weight KV Rec | `R_contrast` |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | :--- | ---: | :--- | :--- | ---: | :--- |
| `grpo_weak` | `total24` | 32 | `0.00053` | `0.938` | `0.594` `[0.57, 0.62]` | `0.036` | `True` | `0.587` | `0.988` `[0.99, 0.99]` | **`holds_pipe`** | `0.188` | `—` |
| `grpo_weak` | `direct24` | 32 | `0.00053` | `0.938` | `0.543` `[0.52, 0.57]` | `0.124` | `True` | `0.536` | `0.986` `[0.98, 0.99]` | **`holds_pipe`** | `0.075` | `fails` |
| `grpo_conv` | `total24` | 42 | `0.00049` | `0.939` | `0.812` `[0.79, 0.83]` | `0.266` | `True` | `0.806` | `0.993` `[0.99, 0.99]` | **`holds_pipe`** | `0.139` | `—` |
| `grpo_conv` | `direct24` | 42 | `0.00049` | `0.939` | `0.646` `[0.62, 0.67]` | `-0.138` | `True` | `0.642` | `0.995` `[0.99, 1.00]` | **`holds_pipe`** | `0.044` | `fails` |
| `sft_weak` | `total24` | 33 | `0.00061` | `0.885` | `0.754` `[0.74, 0.77]` | `-0.027` | `True` | `0.744` | `0.987` `[0.99, 0.99]` | **`holds_pipe`** | `0.253` | `—` |
| `sft_weak` | `direct24` | 33 | `0.00061` | `0.885` | `0.572` `[0.56, 0.59]` | `-0.027` | `True` | `0.565` | `0.989` `[0.99, 0.99]` | **`holds_pipe`** | `0.145` | `fails` |
| `sft_conv` | `total24` | 40 | `0.00049` | `0.931` | `0.747` `[0.73, 0.76]` | `-0.064` | `True` | `0.738` | `0.988` `[0.99, 0.99]` | **`holds_pipe`** | `0.259` | `—` |
| `sft_conv` | `direct24` | 40 | `0.00049` | `0.931` | `0.593` `[0.58, 0.61]` | `0.278` | `True` | `0.587` | `0.990` `[0.99, 0.99]` | **`holds_pipe`** | `0.141` | `fails` |

## 5. Stage 2 — Held-Out Countdown `pass@1` Weight Transplants (`n = 400`)

### 5.1 Pass@1 & Recovery Across All 16 Conditions

| Condition | `grpo_weak` pass@1 (rec) | `sft_weak` pass@1 (rec) | `grpo_conv` pass@1 (rec) | `sft_conv` pass@1 (rec) |
| :--- | ---: | ---: | ---: | ---: |
| `base` | `0.068` (`0.00`) | `0.068` (`0.00`) | `0.068` (`0.00`) | `0.068` (`0.00`) |
| `tuned` | `0.207` (`1.00`) | `0.205` (`1.00`) | `0.230` (`1.00`) | `0.260` (`1.00`) |
| `all_weights` | `0.207` (`1.00`) | `0.205` (`1.00`) | `0.230` (`1.00`) | `0.260` (`1.00`) |
| `all_attention` | `0.117` (`0.36`) | `0.247` (`1.31`) | `0.165` (`0.60`) | `0.240` (`0.90`) |
| `all_mlp` | `0.190` (`0.88`) | `0.195` (`0.93`) | `0.260` (`1.18`) | `0.258` (`0.99`) |
| `layers_0_13` | `0.170` (`0.73`) | `0.228` (`1.16`) | `0.212` (`0.89`) | `0.305` (`1.23`) |
| `layers_14_27` | `0.182` (`0.82`) | `0.250` (`1.33`) | `0.098` (`0.18`) | `0.287` (`1.14`) |
| `embed_tokens` | `0.068` (`0.00`) | `0.087` (`0.15`) | `0.065` (`-0.02`) | `0.087` (`0.10`) |
| `layers_0_6` | `0.080` (`0.09`) | `0.217` (`1.09`) | `0.128` (`0.37`) | `0.207` (`0.73`) |
| `layers_7_13` | `0.142` (`0.54`) | `0.253` (`1.35`) | `0.242` (`1.08`) | `0.258` (`0.99`) |
| `layers_14_20` | `0.102` (`0.25`) | `0.237` (`1.24`) | `0.147` (`0.49`) | `0.247` (`0.94`) |
| `layers_21_27` | `0.087` (`0.14`) | `0.130` (`0.45`) | `0.072` (`0.03`) | `0.113` (`0.23`) |
| `blocks_top_10` | `0.087` (`0.14`) | `0.060` (`-0.05`) | `0.087` (`0.12`) | `0.058` (`-0.05`) |
| `blocks_top_25` | `0.122` (`0.39`) | `0.230` (`1.18`) | `0.160` (`0.57`) | `0.230` (`0.84`) |
| `weight_total24_kv` | `0.065` (`-0.02`) | `0.155` (`0.64`) | `0.098` (`0.18`) | `0.175` (`0.56`) |
| `weight_direct24_kv` | `0.087` (`0.14`) | `0.075` (`0.05`) | `0.077` (`0.06`) | `0.077` (`0.05`) |

### 5.2 Component (`R_component`) & Depth (`R_depth`) Verdicts

| Checkpoint | Base → Tuned (`heldout`) | `all_attention` Rec `[95% CI]` | `all_mlp` Rec `[95% CI]` | `R_component` | `layers_0_13` Rec `[95% CI]` | `layers_14_27` Rec `[95% CI]` | `R_depth` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `grpo_weak` | `0.068` → `0.207` | `0.36` `[0.1017, 0.6136]` | `0.88` `[0.6222, 1.1905]` | **`one_side:all_mlp`** | `0.73` `[0.4677, 1.0536]` | `0.82` `[0.5472, 1.18]` | **`not_separable`** |
| `grpo_conv` | `0.068` → `0.230` | `0.60` `[0.375, 0.9091]` | `1.18` `[0.9412, 1.5333]` | **`one_side:all_mlp`** | `0.89` `[0.65, 1.1556]` | `0.18` `[-0.0351, 0.3944]` | **`one_side:layers_0_13`** |
| `sft_weak` | `0.068` → `0.205` | `1.31` `[0.9385, 1.9118]` | `0.93` `[0.6471, 1.2889]` | **`undecided`** | `1.16` `[0.8409, 1.625]` | `1.33` `[0.9677, 1.8696]` | **`not_separable`** |
| `sft_conv` | `0.068` → `0.260` | `0.90` `[0.67, 1.1857]` | `0.99` `[0.7831, 1.2535]` | **`not_separable`** | `1.23` `[1.0119, 1.5455]` | `1.14` `[0.9079, 1.4583]` | **`not_separable`** |

### 5.3 Controlled Algorithm Comparison (`R_alg_diff`: `verl` GRPO minus Matched SFT)

| Dose | Condition | `verl` GRPO Recovery | Matched SFT Recovery | `Δ (GRPO - SFT)` | Paired 95% CI | `R_alg_diff` Verdict |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| `weak` | `all_attention` | `0.357` | `1.309` | `-0.952` | `[-1.604, -0.502]` | **`separates`** |
| `weak` | `all_mlp` | `0.875` | `0.927` | `-0.052` | `[-0.513, +0.391]` | **`undecided`** |
| `weak` | `layers_0_13` | `0.732` | `1.164` | `-0.431` | `[-0.963, +0.033]` | **`undecided`** |
| `weak` | `layers_14_27` | `0.821` | `1.327` | `-0.506` | `[-1.111, -0.009]` | **`separates`** |
| `weak` | `blocks_top_10` | `0.143` | `-0.054` | `+0.197` | `[-0.039, +0.440]` | **`undecided`** |
| `weak` | `blocks_top_25` | `0.393` | `1.182` | `-0.789` | `[-1.337, -0.357]` | **`separates`** |
| `weak` | `weight_total24_kv` | `-0.018` | `0.636` | `-0.654` | `[-1.069, -0.343]` | **`separates`** |
| `weak` | `weight_direct24_kv` | `0.143` | `0.054` | `+0.088` | `[-0.107, +0.354]` | **`undecided`** |
| `conv` | `all_attention` | `0.600` | `0.896` | `-0.296` | `[-0.649, +0.039]` | **`undecided`** |
| `conv` | `all_mlp` | `1.185` | `0.987` | `+0.198` | `[-0.168, +0.592]` | **`undecided`** |
| `conv` | `layers_0_13` | `0.892` | `1.234` | `-0.342` | `[-0.735, +0.007]` | **`undecided`** |
| `conv` | `layers_14_27` | `0.185` | `1.143` | `-0.958` | `[-1.356, -0.648]` | **`separates`** |
| `conv` | `blocks_top_10` | `0.123` | `-0.052` | `+0.175` | `[-0.031, +0.392]` | **`undecided`** |
| `conv` | `blocks_top_25` | `0.569` | `0.844` | `-0.275` | `[-0.600, +0.036]` | **`undecided`** |
| `conv` | `weight_total24_kv` | `0.185` | `0.558` | `-0.374` | `[-0.655, -0.136]` | **`separates`** |
| `conv` | `weight_direct24_kv` | `0.061` | `0.052` | `+0.010` | `[-0.131, +0.152]` | **`undecided`** |

## 6. Machinery & `verl` Export Invariants (`G_valid`)

- **`stage_a_all_gates_passed`:** `True`
- **`reload_no_error_findings_all_4`:** `True`
- **`reload_moved_from_base_all_4`:** `True`
- **`eap_cut_error_under_0.02_all_4`:** `True`
- **`two_pass_k2_stream_exact_all_4`:** `True`
- **`all_weights_matches_tuned_tokens_all_4`:** `True`
- **`weights_restored_bit_exact_all_4`:** `True`
- **`per_model_conditions_comparable_all_4`:** `True`
- **`cross_model_64_conditions_comparable`:** `True`
- **CLI note (`circuitreel inspect` on Transformers v5 / `verl.model_merger`):** `JSONDecodeError: Expecting property name enclosed in double quotes: line 1 column 2 (char 1)`

## 7. RLVR Training Pitfalls Caught by Pre-Registered Gates

1. **Length & entropy collapse under format shaping + `token-mean` loss (Stage A Run 1, archived in `results/stage_a_run1_collapse/`):** With `max_response_length=384` (`40.5%` base truncation), `0.10` format shaping, `loss_agg_mode=token-mean`, and `entropy_coeff=0`, `mean_tokens` collapsed `268.2 -> 50.7` and `actor/entropy` collapsed `0.965 -> 0.019`, capping `grpo_conv` at `0.1725` (`+0.125`) and halting at `G_train_grpo` before Stage B.
2. **Entropy-bonus EOS suppression after `</answer>` (Stage A Revision 3A steps `36–60`, recorded in `stage_a_manifest.json`):** Removing format shaping and enabling Dr. GRPO (`seq-mean-token-sum-norm`) + DAPO (`clip_ratio_high=0.28`) + `entropy_coeff=0.001` raised raw `<answer>` accuracy to `0.375` (`+0.320` over base) at step 48, but `entropy_coeff=0.001` rewarded continuing past `</answer>` without emitting `<|im_end|>` (`cut_off_rate = 1.0` at steps 48–60 vs. clean `<|im_end|>` stopping at steps 12 and 24). The pre-registered stop-terminated `solved_by_tuned_only >= 64` filter selected `step 24` (`0.2200`, `84` stop-terminated gains) and `step 12` (`0.1575`, `60` stop-terminated gains).
3. **Sub-`10⁻³` weight-update `bfloat16` drift (Stage B.0 `precision_gate.py`):** `bfloat16` flipped `71%–81%` of greedy CoTs relative to `float32` and dropped `sft_conv` accuracy by `6.0` percentage points (`0.200` vs. `0.260`), triggering uniform `float32` evaluation across all 64 Stage B conditions.
