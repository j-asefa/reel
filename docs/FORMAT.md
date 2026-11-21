# Run format `circuitreel.run`, version 1

A run record is one UTF-8 JSON object. Any trainer can write one. `circuitreel validate run.json` checks it, and `circuitreel export run.json -o replay.html` renders it. The HTML replay embeds the same object verbatim in `<script type="application/json" id="run-data">`, so a replay can always be turned back into a record.

## Top level

| key | type | meaning |
|---|---|---|
| `format` | `"circuitreel.run"` | format identifier |
| `version` | `1` | bumped on breaking changes |
| `run` | object | identity: `id` (required string), plus free-form `name`, `seed`, `model` (config), `train`, `task`, `created_utc`, `torch_version`, `device` |
| `vocab` | string[] or null | id → display string. If present, every token id must index into it |
| `token_strings` | object (optional) | sparse alternative for large vocabularies: `{"<id>": "display string"}` for the ids the record uses |
| `probe` | object | how observations were taken (below) |
| `intervention` | object | the counterfactual definition (below) |
| `prompts` | object[] | the fixed probe prompts |
| `steps` | int[] | the optimiser steps that were actually probed, strictly increasing |
| `observations` | object[] | one per (step, prompt) |
| `train_loss` | `{step, loss}`[] | optional training-batch loss at probed steps (`null` when unknown, e.g. step 0) |
| `scalars` | `{step, name: number|null, …}`[] | optional per-step scalars: `train_loss`, plus whatever the recorder's `eval_fn` returned (e.g. `heldout_accuracy`). Every `step` must be in `steps` |
| `status` | object | optional: `state` (`"running"` while a live record is being written, `"finished"` after export), `last_step`, `total_steps`, `updated_utc` |
| `metrics` | object | optional free-form results (the demo stores held-out accuracy, chance baselines and timing) |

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

Head ids are always `L{layer}H{head}`. `heads` defines which heads may appear in observations.

### `intervention` (v1 defines exactly one kind)

```json
{"kind": "zero_head_output",
 "site": "per-head attention output (softmax(QK^T)V for that head), immediately before the output projection",
 "positions": "all token positions",
 "scope": "one head per forward pass; every pass starts from the same baseline weights",
 "measured": "softmax probability of the prompt's target token at the final position"}
```

### `prompts[i]`

```json
{"id": "p0", "token_ids": [0, 15, 1, 11, 0], "tokens": ["A", "7", "B", "3", "A"],
 "target_id": 15, "target": "7", "query_position": 4, "label": "A 7 B 3 A"}
```

`query_position` must equal `len(token_ids) - 1`. Positions are 0-based indices into `token_ids`. Repeated tokens (like the two `A`s) are told apart by position.

### `observations[j]`

```json
{"step": 150, "prompt": "p0",
 "baseline": {"p_target": 0.581, "top_id": 15, "p_top": 0.581},
 "ablated":  {"L0H0": 0.590, "L1H3": 0.278, ...},
 "attention": {"L1H3": {"query_position": 4, "weights": [0.05, 0.87, 0.02, 0.04, 0.02]}, ...}}
```

* The baseline is stored **once** per (step, prompt). Each head's ablated probability sits next to it.
* `attention[head].weights[j]` is the attention of the final query on key position `j`, for `j = 0..query_position`. Causally masked (future) keys are not stored. The weights sum to 1 (validated to within 1e-3).
* **Missing ≠ zero.** If an observation was not taken, use `null` or leave the key out. `0.0` means a measured probability of zero. The viewer shows `null` as "not recorded" and breaks the line there.
* Floats are rounded to 6 significant digits.

`scalars` and `status` were added without a version bump: they are optional, and readers that don't know them can ignore them.

## Validation rules (`circuitreel.validate_run`)

Checks: format and version; unique prompt ids; `tokens` the same length as `token_ids`; token ids inside the vocab; `query_position` is the final position; steps strictly increasing and non-negative; every observation refers to a known step, prompt and head; no duplicate (step, prompt) pairs; probabilities in [0, 1] or null; each attention row has length `query_position + 1` and sums to 1. Scalars must be finite numbers or null at recorded steps, and `status.state` must be `running` or `finished`. Validation returns counts, including `missing_ablations`.

## How the Python recorder fills it

* **Step 0** is probed when the `Recorder` is constructed. After that, a step is probed when `rec.after_step(step)` is called with `step % interval == 0`, or with a step listed in `extra_steps`. The probe runs after `optimizer.step()`.
* **Attention**: the row is reconstructed in float32 from the exact `q`, `k` and `scale` passed to `AttentionTap`, with the causal mask applied. If `v` is passed, the tap checks that `row @ v` reproduces the model's own head output at the query position (default tolerance 1e-4) and raises otherwise. This catches a wrong scale, mask or tensor. Ordinary training batches never compute this.
* **Ablation**: in a separate forward pass per head, the tap multiplies the head's output by 0 at every position before the heads are merged and projected.
