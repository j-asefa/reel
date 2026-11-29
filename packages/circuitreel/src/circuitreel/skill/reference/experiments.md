# Before and after an experiment on a model: what it is, and whether its conditions were run alike

Use these when you design a measurement or a fine-tune around a published model or adapter, and when you compare
several conditions of one experiment. Each exists because a real study got the thing wrong first.

## What the model or adapter is: `circuitreel inspect`

```bash
circuitreel inspect ORG/ADAPTER_OR_MODEL        # a Hub id or a folder; add --json for the fields
```

It reads the config files only (seconds, no weights, no GPU). Read its notes before you plan:

- **The adapter's rank and modules**, from its own config. Do not take them from a paper, a post or a model card:
  one study was planned on "rank 1 on the MLP" for an adapter whose config says rank 32 on every attention and MLP
  projection.
- **Whether heads share keys and values.** If they do, one head's own weights are its query rows and its output
  columns; keys and values move only with the whole group.
- **What `model.generate` applies even with `do_sample=False`.** Many models' generation configs add a repetition
  penalty and extra stop tokens. `generate(do_sample=False)` is then not the same decoder as a loop that takes the
  top token. Decode every condition you compare one way.
- **The dtype in the config.** See merging, below.

## Merging an adapter, and precision on small RL updates

Merging into bfloat16 or float16 weights rounds part of the update away (a quarter to a half of the changed elements
in one 7B model). `circuitreel swap` with an adapter and a `watch` run's merged step warn with the measured share
when that happens. If you see that warning, load the base in float32, or keep the adapter attached and do not merge.
`circuitreel.merging.survival(peft_model)` gives the numbers for a model you hold.

Full-parameter RL and short SFT updates also sit near bfloat16's rounding floor (`||ΔW|| / ||W||` around `3e-4` to `1.2e-3`
in `SimpleRL-Zero` and `scripts/verl_grpo_sft/RESULTS.md`): greedy decoding in `bfloat16` vs. `float32` flipped 71% to 82% of
long chains of thought, shifted pass@1 by up to 6 percentage points, and pushed `eap_ig` `cut_error` from `0.02%` to `11%`.
Run `eap_ig` in `float32`, and compare `bfloat16` against `float32` on a dev slice before running conditions in `bfloat16`.

## Several conditions of one experiment: record each, then check

In the script, once per condition:

```python
from circuitreel import conditions
conditions.record(out_dir, "name-of-condition", answers, model, decoder="generate",       # or the name of your own loop
                  generation={"do_sample": False}, max_new_tokens=200, stop_token_ids=(...))
```

`answers` is a list of `{"text": ..., "ids": [...]}`. The record keeps the settings the decoding really ran with
(for `decoder="generate"`, the model's generation config with your arguments on top), the environment (GPU model,
driver, torch, cuDNN, libraries, precision), and each answer's length and whether it stopped at the limit.

Afterwards, on the folder where all the records were collected:

```bash
circuitreel conditions OUT_DIR                  # exit 1 when the conditions were not run alike
```

- **"decoded with different settings"**: the conditions differ by their decoder as well as by what you changed.
  Rerun them one way before comparing.
- **"ran in different environments"**: a different GPU model changes about 10% of verdicts. Do not pool them
  without saying so; rerun on one kind of machine if you can.
- **"produced by different code"**: the conditions' records name different commits. Rerun from one commit. A note
  about modified tracked files means the commit recorded is not exactly what ran: commit before launching.
- **Length notes** are not failures. They say that a reader of the answers, a person or a judge model, can tell
  conditions apart by length or by answers cut off at the token limit. Report it with any judged result.

## Where a LoRA fine-tune put a behaviour, when its answers are text

`circuitreel swap` needs two merged models and a one-token answer. For a LoRA adapter on a large or low-precision
base, or a behaviour you can only see in generated answers, write a short script with `circuitreel.adaptermask`:

```python
from circuitreel.adaptermask import ATT, MLP, AttachedAdapter, control_sets
rig = AttachedAdapter(peft_model, tokenizer)                    # adapter attached, never merged
conds = {"fine-tune": {}, "base": rig.off(),
         "paste": rig.paste(heads), "paste, own weights": rig.paste(heads, weights="adapter_query_key_value"),
         "base weights for the heads": rig.base_weights(heads=heads),
         "no MLP update": rig.base_weights(modules=MLP), "no attention update": rig.base_weights(modules=ATT)}
for name, c in conds.items():
    answers = [rig.reply(c, q, max_new_tokens=200, stop_token_ids=stops) for q in questions]
    conditions.record(out, name, answers, peft_model, decoder="top-token loop", max_new_tokens=200, stop_token_ids=stops)
```

- A paste of head outputs shows through which heads a difference can be **delivered**. It does not show that those
  heads' weights hold it. `paste(..., weights="adapter_query_key_value")` is the test: the same heads, with the
  fine-tune's own weights, on the base model's stream. If it does what the plain paste does, say the heads are a
  route and not the place.
- Always add control sets (`control_sets(heads, heads_per_layer)`): random heads in the same layers, pasted the same
  way. Without them a paste that works says nothing about those heads in particular.
- A handful of heads' weights are a tiny part of an adapter on every layer. "Their base weights do nothing" is true
  of any handful; compare with control sets before saying anything about these ones.

Then rate the answers blind: `circuitreel judge pool`, `stage`, `score` (`circuitreel judge --help`). Each judge gets
one staged file and nothing else. Say who the judges were, and report the length notes from
`circuitreel conditions` beside any judged result.

## Reading the answers: send them to a tracker

```bash
circuitreel conditions OUT_DIR --send mlflow --project NAME --tracking-uri URI     # or wandb, or trackio
```

One tracker run holds every answer in a table you can filter by condition and question, with the judges' labels
beside each answer once they have rated. Use it to read a sample of answers under each condition before you report
anything, and to check a judge's ratings against the text. The answers leave the machine for the tracker: do not
send them where the user would not want their data. Through reel, `conditions` with a launch's request_id does the
same for a launch, over all its machines.

## Reporting

- Say which of these you ran, and quote the `inspect` notes that shaped the design.
- A `comparable: true` from `conditions` means the conditions were run alike. It does not mean the experiment
  measures what you think it does.
