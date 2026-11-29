# Controlled Localization of `verl` GRPO vs. Matched SFT Through Training Time

**Status:** Pre-registered specification (Revision 3A, owner-approved after `4572e49` Stage A Run 1 caught RLVR length + entropy collapse at `max_new_tokens=384` + `0.10` format shaping; frozen prior to re-launching `rental-redacted`).
**Repository isolation:** Standalone repository at `/home/user/projects/verl-circuitreel-study`. Zero edits or pushes to `j-asefa/reel`. Consumes `circuitreel` read-only from commit `bb8d553f98d472cfe89c25602a1d0cda15069563`.

---

## 1. Non-Interference Contract with Arms 2 & 3 (`tangerine` / `windflower`)

1. **Git & code:** Never modifies `/home/user/projects/reel`, `/home/user/projects/reel-tangerine`, `/home/user/projects/reel-windflower`, or `origin/main`. `packages/circuitreel` is streamed read-only via `git archive bb8d553` directly to the remote worker.
2. **Cloud GPUs & balances:** Never rents **H100** instances on any provider, never touches **Hyperbolic** (preserving the prepaid balance for Arms 2 & 3), never touches **Modal**, and uses **$0 of LLM judge APIs**. Runs strictly on **Lambda `gpu_1x_a100_sxm4` or `gpu_1x_a100` (40 GB, $1.99/hr)** launched via Lambda's API (`--key ~/.ssh/lambda_ed25519`) and immediately handed to `rentguard start --provider lambda` within `~/.config/rentguard/config.json`'s existing per-watch limits (`--budget 3.45 --max-minutes 103`, strictly under the `$3.50` / `180-min` ceiling).
3. **Host VM safety:** Keeps `< 15 MB` on `/home/user` (which currently has ~5.0 GiB free RAM and ~25 GB free disk). No model weights or checkpoints are ever downloaded to `/home/user`; when handing off from Stage A to Stage B across two `$3.45`-capped rentals, the 4 selected checkpoints (`grpo_weak`, `grpo_conv`, `sft_weak`, `sft_conv`) are transferred **directly VM-to-VM** between the two Lambda instances before Stage A terminates.
4. **Scientific & dataset isolation:** Uses **Countdown** (3- and 4-number arithmetic target search, after Pan et al. *TinyZero*, 2025) and **`Qwen/Qwen2.5-1.5B-Instruct`** (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, verified in smoke at `dev100 pass@1 = 0.040`, `valid_format = 0.580`)—completely disjoint from all 7B/8B models and all benchmarks (`MATH-500`, `hendrycks_math`, `GSM8K`, `MMLU`, EM prompts) in Arms 2 & 3.

---

## 2. Scientific Questions & Why This Complements Arm 3

In Arm 3 (`7184479`), `DeepSeek-R1-Distill-Qwen-7B` (Arm 3's only SFT model) failed `G3_n` and `G3_dev_gain_15_points` (`0.690` vs. `0.647` base due to a high base floor and `36.5%` truncation at 3,072 tokens), leaving Arm 3 with one OpenRLHF PPO endpoint (`SimpleRL-Zero`, running in `float32` after failing Stage 0's `bf16` precision gate) and no SFT reasoning comparison, no `verl` GRPO run, and no weak-dose intermediate steps.

This study isolates the **training algorithm (`verl` GRPO vs. supervised fine-tuning)** while holding **base model, prompt template, prompt distribution, verifier, and solution distribution** fixed, at **both a weak-dose step and a converged step**:

1. **Q1 — Pipe test on `verl` GRPO vs. Matched SFT (`R_pipe`, `R_contrast`):** On `Qwen2.5-1.5B-Instruct` (28 layers × 12 query heads = 336 heads; 2 KV heads/layer → 6 query heads per KV group), when EAP-IG (`total24`) and direct-path patching (`direct24`) pick the top 24 heads (~7.1% of heads, matching 40/576–1024 on 7B), are those heads downstream **pipes** (`recovery(k2) / recovery(paste) >= 0.75`) at weak dose and at convergence, for both `verl` GRPO and Matched SFT?
2. **Q2 — Controlled `verl` GRPO vs. SFT parameter anatomy & surgical transplants (`D_anatomy`, `R_component`, `R_depth`, `R_alg_diff`):**
   * **Descriptive anatomy (`D_anatomy`):** How do relative update norm $\|\Delta W\|_F / \|W\|_F$, parameter shares across Attention `(Q, K)` vs. `(V, O)` vs. MLP `(gate, up, down)`, layer depth profiles, and singular-value effective ranks ($e^{H(p_\sigma)}$) compare between `verl` GRPO and rejection-sampled SFT matched on `dev` accuracy?
   * **Verifiable pass@1 transplants (`R_component`, `R_depth`, `R_alg_diff`):** On `400` held-out Countdown problems, which components (`all_attention` vs. `all_mlp`) and layer bands (`layers_0_13` vs. `layers_14_27`) carry the exact `pass@1` improvement in `verl` GRPO vs. Matched SFT?
3. **Q3 — Precision & `verl` export invariants (`G_precision`, `G_verl_export`):** Does `verl` GRPO exhibit the same small-$\|\Delta W\|$ `bf16`-vs-`float32` generation sensitivity seen on `SimpleRL-Zero` in Arm 3 Stage 0, and do all merged `verl` checkpoints pass `circuitreel reload`, `cost`, `two_pass_k2` (`stream_gap == 0.0`), and `all_weights == tuned`?

---

## 3. Pinned Environments, Model, and Data

### Virtual Environments (verified in Smoke `48280c2` on Lambda driver `570.148.08`)
1. **`venv-verl` (RL training, FSDP merge, and vLLM rollout sampling only):** `verl==0.9.0`, `vllm==0.19.1`, `torch==2.10.0` (CUDA 12.8), `tensordict==0.10.0`, `TransferQueue==0.1.12`.
2. **`venv-cr` (Matched SFT + all evaluations, precision gate, and `circuitreel` localization):** `torch==2.14.1+cu126`, `transformers==5.23.0`, `peft==0.22.0`, `datasets==5.2.0`, `accelerate==1.16.0`, `safetensors==0.8.0`, `numpy==2.5.5`, `pyarrow>=19.0.0` + `circuitreel` at `bb8d553f98d472cfe89c25602a1d0cda15069563`.

### Base Model & Decoding
* **Base model:** `Qwen/Qwen2.5-1.5B-Instruct` at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (`28` layers, `12` query heads, `2` KV heads, `head_dim=128`, `tie_word_embeddings=True`).
* **Decoding in `venv-cr`:** Left-padded greedy top-token loop (`do_sample=False`, `repetition_penalty=1.0`, `max_new_tokens=640`, `stop_token_ids=(151645, 151643)`), overriding `generation_config.json`'s `repetition_penalty=1.1` and verified uniform across all conditions via `circuitreel.conditions`.

### Countdown Splits (`seed = 20261129`, asserted `overlap == 0`)
* `train`: `4,096` problems (50% 3-number, 50% 4-number; targets in `[10, 200]`).
* `dev`: `400` problems (used for checkpoint trajectory curves, weak/converged dose selection, Stage 0 precision gate, and Stage 1 disjoint selection/evaluation CoT split).
* `heldout`: `400` problems (untouched during training and dose selection; used exclusively in Stage B's Stage 2 pass@1 transplants).

---

## 4. Two-Stage Execution Protocol (`rentguard` Capped at `$3.45` / `103 min` Each)

### Stage A — `verl` GRPO Trajectory + Rejection-Sampled Matched SFT (`rental-redacted`)
1. **Generate splits & verify `circuitreel overlap == 0`** (`train` vs `dev`, `train` vs `heldout`). Materialize `Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4c` to `$WORK/base_model` and score `base` on all `400` `dev` problems.
2. **Train `verl==0.9.0` GRPO (`60` steps, Revision 3A anti-collapse RLVR):**
   * *Run 1 note (`4572e49`, archived in `results/stage_a_run1_collapse/`):* With `max_response_length=384` (`40.5%` base truncation), `0.10` format reward, `token-mean` loss, and `entropy_coeff=0`, `mean_tokens` collapsed `268.2 -> 50.7` and `entropy` collapsed `0.965 -> 0.019`, capping `grpo_conv` at `0.1725` (`+0.125` gain, `69` solved-only) and triggering `G_train_grpo` before Stage B.
   * *Revision 3A (owner-approved):* Pure `0/1` exact RLVR reward (`1.0` iff `exact` with `<think>...</think><answer>...</answer>`, `0.0` otherwise), `max_prompt_length=256`, `max_response_length=640`, `train_batch_size=16`, `ppo_mini_batch_size=16`, `ppo_micro_batch_size_per_gpu=1`, `rollout.n=6` (`96` rollouts/step = `5,760` rollouts total), `lr=5e-6`, Dr. GRPO length-unbiased aggregation (`loss_agg_mode=seq-mean-token-sum-norm`, `norm_adv_by_std_in_grpo=False`), DAPO Clip-Higher (`clip_ratio_low=0.2`, `clip_ratio_high=0.28`), `entropy_coeff=0.001`, `use_kl_loss=True`, `kl_loss_coef=0.0001`, `rollout.gpu_memory_utilization=0.38`, `save_contents=['model']`, `save_freq=12` (saves steps `12, 24, 36, 48, 60`).
   * Merge all 5 saved FSDP checkpoints with `python -m verl.model_merger merge --backend fsdp` and score all 5 on the `400` `dev` problems in `venv-cr`.
   * **Dose selection rules:**
     * **`grpo_conv`:** Saved step with highest `dev` pass@1. **Gate `G_train_grpo` (aligned with Arm 3's `G3_dev_gain_15_points`):** `acc_dev(grpo_conv) - acc_dev(base) >= 0.15` AND at least `64` `dev` problems solved by `grpo_conv` and missed by `base` (ending on a stop token).
     * **`grpo_weak`:** Earliest saved step `< grpo_conv` whose `dev` gain `acc_dev(step) - acc_dev(base)` lies in `[0.08, 0.20]` AND has `>= 40` newly-solved `dev` problems (fallback: step `< grpo_conv` closest to `0.5 * gain(grpo_conv)` with `>= 40` solved, flagging `weak_fallback: true`).
3. **Rejection-Sampled Matched SFT (`circuitreel.watch`):**
   * Using `vllm` (`temperature=0.7, top_p=0.95, n=6, max_tokens=640`) on `grpo_conv` across the first `2,400` `train` prompts, collect verified-correct (`score == 1.0`, clean `<think>...</think><answer>...</answer>`) rollouts, keeping **at most 1 verified solution per `train` prompt**. **Gate `G_rft_pool`:** at least `400` unique solved training prompts.
   * Train full-parameter AdamW SFT from `$WORK/base_model` in `venv-cr` (`batch_size=8, grad_accum=2` → effective batch `16`, `lr=1.5e-5`, cosine schedule, `max_steps=120`, saving full HF checkpoints every `12` steps: `12, 24, ..., 120`), watched by `circuitreel.watch` (`circuitreel check` must exit `0` with 0 warnings).
   * Score all 10 SFT checkpoints on the `400` `dev` problems:
     * **`sft_weak`:** SFT step minimizing `|acc_dev(sft) - acc_dev(grpo_weak)|` (ties to earlier step). **Gate `G_match_weak`:** `|acc_dev(sft_weak) - acc_dev(grpo_weak)| <= 0.05` and `>= 40` newly-solved `dev` problems.
     * **`sft_conv`:** SFT step minimizing `|acc_dev(sft) - acc_dev(grpo_conv)|` (ties to earlier step). **Gate `G_match_conv`:** `|acc_dev(sft_conv) - acc_dev(grpo_conv)| <= 0.05` and `>= 64` newly-solved `dev` problems.
     * *(Fallback if `sft_120` is still > 5 pts below `grpo_conv`: run one continuation SFT pass of `120` additional steps at `lr=2e-5` before failing `G_match_conv`.)*

### Handoff & Stage B — Precision Gate + 4-Checkpoint `circuitreel` Localization (`rental-redacted`)
To stay strictly inside each rental's `103-min` / `$3.45` `rentguard` cap with zero host-VM checkpoint storage, `launch_study.py` boots a fresh Lambda `gpu_1x_a100_sxm4` (`rental-redacted`), copies `$WORK/selected/` (`base_model`, `grpo_weak`, `grpo_conv`, `sft_weak`, `sft_conv`, `data/`, `out/`) **directly VM-to-VM** via `rsync` over SSH, immediately terminates `rental-redacted` (confirming `not_listed`), and runs Stage B:

1. **Stage B.0 — `bf16`-vs-`float32` Precision Gate (`precision_gate.py`, matching Arm 3 Stage 0):**
   * On the first `100` `dev` problems, decode `base`, `grpo_conv`, and `sft_conv` in both `bfloat16` and `float32`, and compute `M_CoT` gap on the first `32` solved CoTs in both precisions.
   * **Precision decision rule:** `eap_ig` *always* runs in `float32` (`m = 16`). If `|acc_bf16 - acc_fp32| <= 0.02` AND relative `M_CoT` gap diff `<= 0.02` hold on **both** `grpo_conv` and `sft_conv`, Stage 1 & Stage 2 run in `bfloat16` across all 4 checkpoints; **otherwise Stage 1 & Stage 2 run in `float32` across all 4 checkpoints**, guaranteeing `circuitreel.conditions` comparability across all four models.
2. **Stage B.1 & B.2 — Full `localize_run.py` on `{grpo_weak, grpo_conv, sft_weak, sft_conv}`:**
   * **`reload` & `cost`:** Verify `against_base > 0`, 0 error findings, tokenizer parity, 60-question chat retention, and 12-question stopping.
   * **Full 28-layer anatomy (`changed` + `svd_anatomy`):** Relative change $\|\Delta W\|_F / \|W\|_F$, Attention `(Q, K)` vs. `(V, O)` vs. MLP `(gate, up, down)` shares, per-layer profile, and singular-value effective rank across all 28 layers.
   * **Stage 1 (`K = 24` heads, `5` layer-matched controls):** Disjoint `dev` solved-only CoTs (`n_sel = min(48, n // 2)`, `n_eval = n - n_sel`); rank `total24` (`eap_ig` outgoing, `m = 16`, `float32`) and `direct24` (`path_patch_logit` `free_free`), plus single-head `output_patch` faithfulness check on `total24 ∪ direct24 ∪ 16 random heads`; evaluate `paste`, `k2`, `k`, 5 paste controls, head-only & KV-group weight transplants, 5 weight controls, and equal-norm projection-block control.
   * **Stage 2 (`16` conditions × `400` `heldout` Countdown problems):** `base`, `tuned`, `all_weights`, `all_attention`, `all_mlp`, `embed_tokens`, `layers_0_13`, `layers_14_27`, `layers_0_6`, `layers_7_13`, `layers_14_20`, `layers_21_27`, `blocks_top_10`, `blocks_top_25`, `weight_total24_kv`, `weight_direct24_kv`, plus cross-folder `circuitreel.conditions` check across all 4 checkpoints.

---

## 5. Pre-Registered Verdicts (`score_study.py`, `2,000` Paired Bootstrap Draws, Seed `20261129`)

* **Machinery & validity gates (`G_valid`):** `reload` 0 errors, `eap_cut_error < 0.02`, `two_pass_k2` `max_stream_gap == 0.0`, `all_weights == tuned` token-for-token on all 400 `heldout` problems, bit-exact base restoration, and `conditions_comparable == True` across all 4 checkpoints.
* **`R_pipe` (per checkpoint & head set `{total24, direct24}`, eligible if `G_paste`: `recovery(paste) >= 0.35` with lower CI `>= 0.20` and lead over best paste control `>= 0.15`):**
  * **Holds (pipe):** `recovery(k2) / recovery(paste) >= 0.75` and 95% CI lower bound `>= 0.60`.
  * **Fails (source-dependent):** `<= 0.40` and 95% CI upper bound `<= 0.55`.
  * **Undecided:** otherwise.
* **`R_contrast` (per checkpoint, eligible if both sets pass `G_paste` and share `<= 12` of `24` heads):** `ratio_direct - ratio_total >= +0.15` (lower bound `> 0`) holds; `<= +0.05` (upper bound `<= +0.20`) fails; else undecided.
* **`R_component` (`all_attention` vs. `all_mlp`) & `R_depth` (`layers_0_13` vs. `layers_14_27`) on 400 `heldout` problems:** Exclusive 4-way outcome matching `PLAN_ARMS_2_3.md` section 7 (`neither`: both `< 0.25`; `one_side`: one `>= 0.50` with lower CI `>= 0.35`, ahead of the other by `>= 0.20` with paired CI excluding `0`, and ahead of `embed_tokens` by `>= 0.25` with paired lower CI `> 0`; `not_separable`: at least one `>= 0.50` with lower CI `>= 0.35` and ahead of `embed_tokens` by `>= 0.25`, and the two differ by `< 0.20`; `undecided`: otherwise).
* **`R_alg_diff` (`verl` GRPO minus Matched SFT at matched dose `d ∈ {weak, conv}`):** Paired bootstrap 95% CI over the 400 `heldout` problems on `recovery_grpo(c) - recovery_sft(c)` for `all_attention`, `all_mlp`, `layers_0_13`, `layers_14_27`, `blocks_top_10`, and `blocks_top_25` (**separates** if `|diff| >= 0.20` with 95% CI excluding `0`; **aligned** if 95% CI lies wholly within `[-0.15, +0.15]`; **undecided** otherwise).

---

## 6. Freeze

`frozen:` recorded in the git commit that finalizes `PLAN.md`, `run_stage_a.py`, `precision_gate.py`, `localize_run.py`, `score_study.py`, and `launch_study.py` prior to launching `rental-redacted`. No threshold, model, prompt split, or verdict formula changes after that commit without an explicit owner-approved revision.
