# GPU check of `circuitreel probe --checkpoints` on an Unsloth 4-bit QLoRA run

Written 2026-11-23, before renting. Approved by the owner ("We should do the unsloth test"); spend
stop at $10 in total including failed starts. The CPU tests (`tests/test_checkpoints.py`) cover
PEFT on float32 only; this check covers what they cannot: Unsloth, bitsandbytes 4-bit bases and a GPU.

## Runs

Qwen3-0.6B, Unsloth 2026.11.9, `SFTTrainer`, LoRA r=16 on all projections (the planted-fault
settings, `scripts/planted_fault/pf.py`), clean SST-2 data, 60 steps, batch 16. Each run is written
both ways at once: `circuitreel.watch(trainer, ..., every=10)` and the Trainer's own
`save_strategy="steps", save_steps=10`, so the shared steps are 0 (watch) / base (checkpoints),
10, 20, ..., 60. Probe file: the planted-fault probes (24 `taught` multi-token answers with foils,
24 `stop` end-token probes) plus the built-in capability prompts. All probing is answers-only.

* `prequant`: base `unsloth/Qwen3-0.6B-unsloth-bnb-4bit` (the quantisation is in the base's config,
  the shape of the run in Unsloth discussion 15404). Checkpoint flags: `--dtype bfloat16`.
* `onthefly`: base `Qwen/Qwen3-0.6B` at the planted-fault revision, `load_in_4bit=True`.
  Checkpoint flags: `--dtype bfloat16 --quantization 4bit`.

Scripts: `scripts/checkpoint_check/` (`train.py`, `driver.sh`, `compare.py`, `orch_lambda.sh`).
One detached orchestrator rents one Lambda single-GPU instance, runs the driver, copies results and
always terminates; rentguard watches it from launch (`--boot-grace 1800`, `--budget 8`, a time limit).

## Bars (fixed before the run)

Every comparison is against `watch1` = `circuitreel probe <watch dir> --answers-only`, per run.

* **Floor.** `watch2`, the same command again. Expected exact. If it is not exact, the floor is its
  max |Δ log-prob| and bar (a) is judged against that floor instead of against zero.
* **(a) Agreement, must pass.** `--checkpoints --loader unsloth` against `watch1`, at all shared steps:
  **PASS** if every observation is identical (exact JSON equality of each probe's baseline scores),
  the same probes were chosen and the losses are equal. Same stack, same weights, same base: there
  is no reason for any difference. **PASS within tolerance** if not exact but max |Δ log-prob| is at
  most the floor, or at most 1e-3 nat when the floor is zero, with no change in any `correct` flag.
  Anything else is a **FAIL** of the checkpoint path, for that run.
  The `onthefly` run also tests that `--quantization 4bit` (NF4, double quantisation, compute dtype
  = `--dtype`) is the quantisation Unsloth applied; a FAIL there only on `onthefly` means the flag's
  settings are wrong, not the reader.
* **(b) Loader gap, report only.** `--checkpoints --loader peft` against `watch1`: max and median
  |Δ log-prob|, max |Δ margin|, `correct` flips. No bar; it goes into the README as the size of the
  difference when the stack is not known.
* **(c) Wrong precision, report only.** `--dtype float16` (both runs) and `--quantization none`
  (16-bit base instead of 4-bit) against `watch1`, same measures. On `prequant`, `--quantization
  none` contradicts the base's config and **must be refused** (exit 2, nothing written); that part
  is a pass/fail bar.

## Cost

One single-GPU Lambda instance (A10, A100 or H100, whichever has capacity; $0.75 to $3.29 per hour
listed), about 40 minutes up including setup: about $0.50 to $2.50. rentguard terminates at the
budget or the time limit.

## Results (2026-11-23, one RTX A6000 on Lambda)

Software on the machine: unsloth 2026.11.9, transformers 5.17.0, peft 0.21.3, trl 1.14.2,
bitsandbytes 0.50.2, torch 2.14.1+cu130. Both runs trained in bfloat16 (`dtype=None` chose it).
Each record: 7 steps × 138 probes (48 from the file, 90 capability prompts) = 966 observations.
Raw comparisons: `replays/checkpoint_check/compare.jsonl`; records, exit codes and stdout next to it.

| Comparison with `watch1` | prequant | onthefly |
| --- | --- | --- |
| floor: `watch2` (same command again) | exact, 966/966 | exact, 966/966 |
| **(a)** `--checkpoints --loader unsloth` | **PASS: exact**, 966/966, same probes, same losses | **PASS: exact**, 966/966, same probes, same losses |
| (b) `--loader peft`: max / median abs Δ log-prob, max abs Δ margin, `correct` flips | 0.297 / 0.011 nat, 0.50, 5 | 0.287 / 0.012 nat, 0.63, 6 |
| (c) `--dtype float16` | 0.311 / 0.008 nat, 0.44, 5 | 0.380 / 0.009 nat, 0.48, 6 |
| (c) `--quantization none` | **PASS: refused**, exit 2, nothing written | 2.32 / 0.076 nat, 4.38, 15 |

Measures in (b) and (c) are over the probes both records chose: the 48 file probes always, but only
31 to 43 of the 90 capability prompts. The capability prompts are those the rebuilt base answers
correctly, and a different stack or precision changes which those are.

What this establishes, and what it does not:

* The checkpoint reader, the step-0 reconstruction (fresh adapter) and the loss history give the
  same answers-only record as `watch` + `probe` on a real Unsloth 4-bit QLoRA run, for both a
  pre-quantised base (precision read from its config) and on-the-fly quantisation.
* On `onthefly`, `--loader unsloth` loads the base through Unsloth's own `load_in_4bit`, so the
  exact match does **not** test the NF4 settings that `--quantization 4bit` passes to the `peft`
  loader. The `peft` gap is about the same on both runs (0.29 against 0.30 nat max), and on
  `prequant` the quantisation comes from the base's config, so the settings look right. That is an
  inference, not a measurement. Unsloth's config also lists `llm_int8_skip_modules`
  (`lm_head` and multimodal names, none quantised in Qwen3 anyway); the flag's settings do not.
* The wrong-precision rows give the size of the unverified-base risk: a wrong dtype moves a typical
  answer by about 0.01 nat (up to 0.4); forgetting that the base was 4-bit moves it by about 0.08
  nat (up to 2.3) and flips 15 `correct` flags. A wrong `--loader` is about as large as a wrong dtype.
* Neither checkpoint directory recorded a base revision (`adapter_config.json` has `revision: null`),
  so the base was loaded at its current revision. For `onthefly` that was the training revision
  (c1899de); for `prequant` it was e86f528, the revision `watch` recorded for the training run (`spool/recipe.json`).
* Not covered: interventions (`--full`) on 4-bit, other models, axolotl / LLaMA Factory / Unsloth
  Studio directories, and Qwen3.5-2B (the discussion 15404 run).

Cost: rentguard reported 23 minutes, about $0.42 (boot 6 min). Driver first failed after the
first training run on a bug in `train.py`'s summary line (training had finished); it was patched
and restarted on the same machine, without retraining (`driver.first.log`).
