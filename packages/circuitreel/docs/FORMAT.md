# Run format `circuitreel.run`, version 2

A run record is one UTF-8 JSON object. Any trainer can write one. `circuitreel validate run.json` checks it, `circuitreel export run.json -o dashboard.html` renders the monitoring dashboard, and `--replay` renders the interactive replay. Every HTML file embeds the record verbatim in `<script type="application/json" id="run-data">`, so an HTML file can always be turned back into a record.

Version 1 records are still accepted. `circuitreel.upgrade_run` converts them to v2 (see [Upgrading v1](#upgrading-v1)), and the validator and exporters do so automatically.

## Top level

| key | type | meaning |
|---|---|---|
| `format` | `"circuitreel.run"` | format identifier |
| `version` | `2` | bumped on breaking changes |
| `run` | object | identity: `id` (required string), plus free-form `name`, `seed`, `model` (config), `train`, `task`, `chance`, `eval_hook`, `created_utc`, `device`, and the environment fields below |
| `vocab` | string[] or null | id → display string. If present, every token id must index into it |
| `token_strings` | object (optional) | sparse alternative for large vocabularies: `{"<id>": "display string"}` for the ids the record uses |
| `probe` | object | how observations were taken (below) |
| `interventions` | object | the counterfactuals that were measured (below) |
| `group_members` | `{step, members, control_layer_matched}`[] | membership of dynamic head groups at each step (below) |
| `prompts` | object[] | the fixed probe prompts |
| `steps` | int[] | the optimiser steps that were actually probed, strictly increasing |
| `observations` | object[] | one per (step, prompt) |
| `train_loss` | `{step, loss}`[] | optional training-batch loss at probed steps (`null` when unknown, e.g. step 0) |
| `scalars` | `{step, name: number|null, …}`[] | optional per-step scalars: `train_loss`, plus whatever the recorder's `eval_fn` returned (e.g. `heldout_accuracy`). Every `step` must be in `steps` |
| `status` | object | optional: `state` (`"running"` while a live record is being written, `"finished"` after export), `last_step`, `total_steps`, `updated_utc` |
| `metrics` | object | optional free-form results (the demos store held-out accuracy, chance baselines and timing) |

### Environment fields (`run`)

Every record written by `Recorder` stores where it was measured: `run.gpu_model` (`torch.cuda.get_device_name`; `"cpu"` on CPU), `run.nvidia_driver` (`nvidia-smi` driver version; `"none"` on CPU; absent when the GPU run could not read it), `run.torch_version` (`torch.__version__`, including the CUDA suffix such as `+cu130`), and `run.cudnn_version` (`torch.backends.cudnn.version()` as major.minor.patch, e.g. `9.28.1`; `"none"` on CPU or without cuDNN; added 2026-11-23, because cuDNN 9.24 and 9.28 gave different cross-process results on H200s). Verdicts differ between GPU models (about 10% changed, against about 2% between torch builds on one GPU; see `docs/cross-process-repro.md`), so `circuitreel changes` and `circuitreel.compare.changed_heads` / `replicated_changes` warn when the pooled records differ in any of them. Records written before these fields existed still load; a missing or empty field is *unknown*, never equal, and the warning says how many records lack it (for `cudnn_version`, only when some pooled records have it). A caller supplying its own `run_info` keys keeps them.

### `probe`

```json
{"interval": 10, "extra_steps": [],
 "step_semantics": "number of optimiser updates applied before the probe (0 = initial weights)",
 "mode": "model.eval(), torch.no_grad(), RNG state forked and restored",
 "batching": "prompts grouped by equal length; no padding; query = final position",
 "attention_method": "reconstructed_from_qk",
 "attention_definition": "...",
 "heads": [{"id": "L0H0", "layer": 0, "head": 0}, ...]}
```

Head ids are always `L{layer}H{head}`. `heads` defines which heads may appear in observations and interventions.

Optional `probe` fields written by the recorder:

* `attention_method`: `"reconstructed_from_qk"`, or `"not_recorded"` when the capture point has no queries or keys (the Unsloth adapter). Then observations have no `attention` and there are no `answer_top`/`random` groups.
* `cost`: `{probes, probe_s, train_s, fraction, in_run_fraction, budget}`. Wall-clock spent probing (including step 0), training wall-clock between probes, their ratio, the same ratio without the step-0 probe, and the warning budget. Slowdown that probing causes inside later training steps counts as training here, so `fraction` can under-report.
* `planned_probes`: set when the recorder was given `probes=N` instead of `every=`.
* `focus`: `{k, full_steps, steps: [{step, full, ranked_at, heads}]}` when `focus_k` is set. A full step intervenes on every head; other steps only on the `heads` listed (the top k by mean |zero-ablation Δ log P| at full step `ranked_at`) plus layer and declared groups. A head with no effect at a step was not measured there (missing, not zero).

### `interventions`

```json
{"site": "per-head attention output (softmax(QK^T)V for that head), immediately before the output projection",
 "positions": "all token positions",
 "scope": "each intervention runs in its own forward pass (...); all start from the same weights, so interventions never combine",
 "kinds": {"zero": "...set to 0...", "mean": "...replaced by their mean over the reference prompts..."},
 "metrics": {"logprob": "log P(target) at the final position (natural log)",
             "margin": "target logit minus the largest other logit at the final position"},
 "reference": {"source": "reference_prompts", "prompts": 63},
 "list": [
   {"id": "zero/L1H3", "kind": "zero", "target": "head", "heads": ["L1H3"]},
   {"id": "mean/layer_L1", "kind": "mean", "target": "layer", "heads": ["L1H0", "L1H1", "L1H2", "L1H3"]},
   {"id": "mean/group_induction", "kind": "mean", "target": "group", "heads": ["L1H1", "L1H3"]},
   {"id": "mean/answer_top2", "kind": "mean", "target": "answer_top", "heads": null, "k": 2},
   {"id": "mean/random2", "kind": "mean", "target": "random", "heads": null, "k": 2}]}
```

* An intervention id is always `<kind>/<target name>`.
* **Kinds:**
  * `zero` sets the listed heads' outputs to 0.
  * `mean` replaces them, at every position, with each head's mean output over the reference prompts (all positions). The mean is computed with the same weights at the same step.
  * `patch` (only with `corrupted_prompts`) replaces them, at every position, with the same heads' outputs on the prompt's corrupted twin, same weights, same step. The twins are stored as `interventions.corrupted_prompts`: `[{"prompt": "p0", "token_ids": [...], "tokens": [...]}]`, one per prompt, each the same length as its prompt (validated).
  * `base` (only with `base_context`) replaces them, at every position, with the same heads' outputs on the same prompt in the base model, for example with LoRA adapters switched off. The effect is what fine-tuning changed about those heads.
* **Targets:**
  * `head`: one head.
  * `layer`: every recorded head of a layer, together.
  * `group`: a fixed, user-declared set of heads.
  * `answer_top` and `random`: dynamic groups whose members change per step (`heads: null`; members are in `group_members`).
* **Metrics:** each intervention is measured by `logprob` and `margin`. P is `exp(logprob)` and is not stored separately.
  * `logprob` spreads out small probabilities, but it still approaches 0 as P approaches 1, so it flattens once the model is confident.
  * `margin` (the logit difference) is unbounded both ways and keeps measuring confidence after P ≈ 1. The dashboard uses it for its causal panels.

### `group_members[i]`

```json
{"step": 1500,
 "members": {"answer_top2": ["L1H3", "L1H1"], "random2": ["L1H2", "L1H0"]},
 "control_layer_matched": true}
```

* `answer_top{k}`: the k heads with the most mean attention from the final query onto earlier positions holding the target token, at this step's baseline.
* `random{k}`: a seeded random control with the same number of heads per layer as `answer_top{k}`, drawn from that layer's other heads. If a layer has too few, the rest comes from other layers and `control_layer_matched` is `false`.

### `prompts[i]`

```json
{"id": "p0", "token_ids": [0, 15, 1, 11, 0], "tokens": ["A", "7", "B", "3", "A"],
 "target_id": 15, "target": "7", "query_position": 4, "label": "A 7 B 3 A"}
```

`query_position` must equal `len(token_ids) - 1`. Positions are 0-based indices into `token_ids`. Repeated tokens (like the two `A`s) are told apart by position.

### `observations[j]`

```json
{"step": 150, "prompt": "p0",
 "baseline": {"p_target": 0.581, "logprob": -0.5431, "margin": 0.912, "top_id": 15, "p_top": 0.581},
 "attention": {"L1H3": {"query_position": 4, "weights": [0.05, 0.87, 0.02, 0.04, 0.02],
                        "max_logit": 6.31, "entropy": 0.412}, ...},
 "effects": {"zero/L1H3": {"logprob": -1.279, "margin": -0.44},
             "mean/answer_top2": {"logprob": -2.01, "margin": -1.3}, ...}}
```

* `direct` (optional, when the recorder was given a `DirectReadout`): `{"L1H3": {"zero": 1.21, "mean": 0.97}, ...}`. Each value is the head's direct contribution to the logit margin at the final position: `frozen_norm(W_O · head output) · (W_U[target] − W_U[runner_up])`. `zero` is the contribution as written; `mean` subtracts the contribution of the head's mean output over the reference prompts. Positive means the head pushes towards the target, so compare `−direct` with `effects[id].margin − baseline.margin`. It is computed from the baseline pass, not measured by an intervention, and it is present for every recorded head at every step, including steps where `focus` skipped that head's interventions. `probe.direct` describes the definition, the runner-up token, the kind of final norm that was recognised and the two checks that ran.
* `null` and `effects[id].ref` (optional, written when the recorder's `null_reference` is on, the default): `null` is a list of `{"logprob", "margin"}`, one per intervention forward pass, each the metrics of an **untouched** copy of this prompt that rode along in that pass. `effects[id].ref` is the index of the entry from the same pass as the intervention. When `ref` is present the effect is `effects[id][metric] − null[ref][metric]`; otherwise it is `effects[id][metric] − baseline[metric]`. The pairing removes rounding that depends on batch size, which in bfloat16 is larger than most single-head effects.
* `noise` (optional, with `null`): `{"margin_repeat", "logprob_repeat", "margin_offset", "logprob_offset"}`. `*_repeat` is the absolute difference between two untouched copies in one forward pass (how repeatable a number is). `*_offset` is the largest absolute difference between an untouched copy and the separate baseline pass (what the pairing removed). Neither measures how far a low-precision model's effects are from the same model in float32.
* The baseline is stored **once** per (step, prompt). Each intervention's measured value sits next to it, so effect = `effects[id][metric] − baseline[metric]`.
* `attention[head].weights[j]` is the attention of the final query on key position `j`, for `j = 0..query_position`. Causally masked (future) keys are not stored. The weights sum to 1 (validated to within 1e-3).
* `attention[head].max_logit` and `attention[head].entropy` (optional; written by recorders since the attention-statistics change) summarise the head over **every** query position of the prompt, not just the final one. `max_logit` is the largest pre-softmax score `q_t · k_j · scale` over all eligible (query, key) pairs, with the same causal mask and sliding window as the row. `entropy` is the mean over query positions `t = 0..query_position` of the entropy of query `t`'s attention row, in nats. Position 0 sees only itself, so it adds 0. Both use the same `q`, `k` and `scale` as the row, but only the final query's row is checked via `row @ v`. `probe.attention_stats_definition` states this in the record.
* **Missing ≠ zero.** If an observation was not taken, use `null` or leave the key out. A measured `logprob` of `0.0` means P = 1. The viewers show `null` as "not recorded" and break the line there.
* Floats are rounded to 6 significant digits.

## Validation rules (`circuitreel.validate_run`)

**Checks:**
- format and a supported version (v1 is validated on an upgraded copy);
- unique prompt ids, `tokens` the same length as `token_ids`, and token ids inside the vocab;
- `query_position` is the final position;
- steps strictly increasing and non-negative;
- every observation refers to a known step and prompt, with no duplicate (step, prompt) pairs;
- every intervention id is unique, has a known kind and lists known heads; only dynamic groups may omit `heads`;
- every effect refers to a listed intervention;
- probabilities in [0, 1], log-probs ≤ 0 and margins finite (each may be null);
- each attention row has length `query_position + 1` and sums to 1;
- `max_logit` is finite and `entropy` lies in [0, log(query_position + 1)] when present;
- dynamic group members are known heads of a declared dynamic group;
- scalars are finite numbers or null at recorded steps;
- `status.state` is `running` or `finished`.

Validation returns counts, including `interventions` and `missing_effects`.

## Upgrading v1

v1 stored P(target) for the baseline and for single-head zero ablations (`ablated: {head: P}`) under a single `intervention` description. `upgrade_run` maps:
* `baseline.logprob = log(p_target)`, with `baseline.margin = null`;
* `ablated[h]` becomes `effects["zero/h"] = {"logprob": log(P), "margin": null}`;
* the interventions become one `zero/<head>` per head;
* the old description is kept as `interventions.upgraded_from_v1`.

Margins, mean ablations and groups are unknown for v1 runs, and the viewers say so.

## How the Python recorder fills it

* **When it probes:** step 0 is probed when the `Recorder` is constructed. After that, a step is probed when `rec.after_step(step)` is called with `step % interval == 0`, or with a step listed in `extra_steps`. The probe runs after `optimizer.step()`, in eval mode under `no_grad`, with the RNG forked and restored.
* **Attention:**
  * The row is reconstructed in float32 from the exact `q`, `k` and `scale` passed to `AttentionTap`, with the causal mask applied.
  * If `v` is passed, the tap checks that `row @ v` reproduces the model's own head output at the query position (default tolerance 1e-4) and raises otherwise. This catches a wrong scale, mask or tensor.
  * Ordinary training batches never compute this.
* **Mean ablation:** one extra pass over the reference prompts (grouped by length) accumulates each head's output over all positions; the per-head means are used for that step's `mean` interventions.
* **Interventions:** the probe batch is repeated once per intervention, up to `ablation_batch` interventions per forward pass. In each copy, the tap overwrites the chosen heads' outputs before the output projection (multiplied by 0, then the mean added for `mean`). Every copy carries exactly one intervention.

## Records made from snapshots

When probes were run by `circuitreel.snapshots.SpoolProber` on weights the trainer wrote out, `run.snapshots` says so: `source`, `spool_state`, `snapshot_bytes`, `prober_device`, `prober_dtype`, `trainer_blocked_s` (`total` and `per_snapshot_max`, the time training was blocked cloning weights), `skipped_while_following` (steps a following prober passed over and probed later), and per-step `lag_s` (snapshot taken to probe finished) and `probe_s`. `probe.cost` in such a record times the prober, not training.

## Multi-token answers and foils

`prompts[i]` may carry `target_ids` (the answer's tokens when it has more than one; `target_id` is then the first) and `foil_ids` with its display string `foil` (a wrong continuation to contrast with). `target` is the answer's display string. When any prompt has either, `interventions.metrics` describes the sequence metrics:

* `logprob` is log P(answer | prompt): the sum over the answer's tokens of the log-probability of each given the prompt and the answer tokens before it (teacher-forced). `baseline.p_target` is its exponential.
* `margin` is log P(answer | prompt) − log P(foil | prompt) when the prompt has a foil (for single tokens: answer logit minus foil logit). Without a foil it is the sum over answer positions of the answer token's logit minus the largest other logit.
* `baseline.correct` is true when the model's top token is the answer's at every answer position. `baseline.top_id` and `p_top` describe the first answer position.

Attention rows and `query_position` are those of the prompt's last token, the query that predicts the answer's first token, whatever follows it in the input. Interventions apply at every position of the input, including the teacher-forced answer tokens. Direct attribution is not recorded for multi-token answers or multi-token foils.

## MLP layers

When the model has `MLPTap`s, `interventions.list` holds entries with `"target": "mlp"`, `"heads": null` and `"layer": <n>`, with ids `<kind>/mlp_L<n>`, for every recorded kind. `interventions.mlp_site` describes the site (the layer's whole MLP output, before it is added to the residual stream, replaced at all positions) and `interventions.mlp_layers` lists the tapped layers. Their values sit in `observations[j].effects` like any other intervention, with the same paired reference. There is no direct attribution for MLPs, and no check yet that the recorded components add up to the model's output.

## Explicit probe steps

A recorder given `steps=` (for example `circuitreel.log_steps(total_steps)`) writes `probe.interval: null` and `probe.schedule: {"kind": "explicit", "steps": [...]}`. Step 0 is still recorded.

### Answer-only records

An explicit `probe.measurement: "answers_only"` permits empty `probe.heads`,
`interventions.list` and `interventions.kinds`. Such records contain only baseline answer
observations (`effects: {}`, no attention or null-reference observations). An empty head or
intervention list without this marker remains invalid. Existing intervention records keep
their validation rules. `probe.measurement: "interventions"` identifies new normal records;
older records may omit this field.

`answer_summary` is an optional derived table, also exported as `answers.json` by
`probe --answers-only`: `reference_step`, `definition`, and `rows`. Each row names `group`,
`step`, observed `n`, group `total`, `accuracy_n` (known correctness count), mean `p_target`, `logprob`, `margin`, `accuracy`,
`initially_correct`, and `retention`. Retention uses the same initially-correct prompt IDs
at every step; a missing observation or zero initial denominator gives `null`. The raw
`observations` remain authoritative. See [probe-only usage](fine-tuning.md#probe-answers-without-interventions)
for the distinction between teacher-forced scores and generated stopping behaviour.
