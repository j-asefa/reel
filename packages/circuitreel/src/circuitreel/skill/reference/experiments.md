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

## Merging an adapter

Merging into bfloat16 or float16 weights rounds part of the update away (a quarter to a half of the changed elements
in one 7B model). `circuitreel swap` with an adapter and a `watch` run's merged step warn with the measured share
when that happens. If you see that warning, load the base in float32, or keep the adapter attached and do not merge.
`circuitreel.merging.survival(peft_model)` gives the numbers for a model you hold.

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
- **Length notes** are not failures. They say that a reader of the answers, a person or a judge model, can tell
  conditions apart by length or by answers cut off at the token limit. Report it with any judged result.

## Reporting

- Say which of these you ran, and quote the `inspect` notes that shaped the design.
- A `comparable: true` from `conditions` means the conditions were run alike. It does not mean the experiment
  measures what you think it does.
