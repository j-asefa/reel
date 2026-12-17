# Checks around an experiment: what the model is, what a merge loses, whether conditions were run alike

2026-11-28. These three came out of one study, [scripts/em_heads_check](https://github.com/j-asefa/em-repair-and-relapse/blob/main/scripts/em_heads_check/RESULTS.md): a
re-measurement of a published result on Qwen2.5-7B. Its design went through four rounds of review, and several of
the things the reviewer or a failed run caught were mechanical: a fact about the model that was wrong, two
conditions decoded differently, a merge that would have rounded the fine-tune away. A tool can catch those. It
cannot catch a test that could not fail, or a sentence that claims more than was measured; a plan written before the
run and a reader who is not its author did that.

| What went wrong in the study | The check | Where |
|---|---|---|
| The adapter was taken to be rank 1 on the MLP, from a description of it. Its config says rank 32 on every attention and MLP projection | `circuitreel inspect ADAPTER` | `circuitreel/describe.py` |
| Heads were treated as each having keys and values. They are shared in groups of seven | `circuitreel inspect` | the same |
| `generate(do_sample=False)` was taken for greedy decoding. The model's generation config adds a repetition penalty of 1.05 and a second stop token, and one condition used a loop that applied neither | `circuitreel inspect`; `conditions.record` and `circuitreel conditions` | `circuitreel/conditions.py` |
| The plan merged the adapter into bf16 weights. That would have left 23% to 47% of the changed elements equal to the base | a warning with the measured share wherever circuitreel merges | `circuitreel/merging.py` |
| Results from several machines would have been pooled with nothing checking the machines | `circuitreel conditions` (exit 1) | `circuitreel/conditions.py` |
| The clean model's answers stopped at the token limit in 25 of 36 questions and the misaligned model's in none | length notes in `circuitreel conditions` | the same |

## `circuitreel inspect`

Reads `adapter_config.json`, `config.json`, `generation_config.json` and `tokenizer_config.json` from a folder or the
Hub. No weights, no GPU. For an adapter the model facts are its base model's. The notes are the part to read; the
fields are under `--json`. On the study's adapter it says, among other things:

    the adapter is rank 32 (rsLoRA) on 4 attention projection(s) (k_proj, o_proj, q_proj, v_proj), 3 MLP projection(s) (down_proj, gate_proj, up_proj) in every layer
    heads share keys and values in groups of 7 (28 heads, 4 key-value heads a layer): one head's own weights are its query rows and output columns; keys and values move only with the whole group
    model.generate(do_sample=False) is not plain greedy decoding for this model: its generation config still applies repetition_penalty 1.05 and 2 stop tokens (151645, 151643). ...

It does not load the model, so it cannot say what the weights hold: whether two repositories with the same name
are the same tensors, or what an adapter's update does.

## What a merge loses

`circuitreel.merging.survival(peft_model)` measures, for up to eight LoRA layers spread through the model, the share
of elements with a non-zero update that still differ from the base weight after a merge at the base's dtype.
`weightswap.load` (an adapter given to `circuitreel swap`) and `atstep.model_at(..., merge=True)` call it before
they merge and warn when more than a twentieth would be lost. The warning does not stop the merge.

Only LoRA layers on linear weights are measured. An adapter of another kind gets no warning, which is not a finding
that its merge is exact.

## Condition records and `circuitreel conditions`

`conditions.record(out, name, answers, model, decoder=..., generation=...)` writes `condition_NAME.json`: the
effective generation settings, the environment, and each answer with its length and whether it stopped at the
limit. `circuitreel conditions DIR` reads a folder of them:

* **comparable** is false when the generation settings differ or when GPU model, driver, torch, cuDNN, library
  versions, tf32 or precision differ. The command then exits 1. Hosts may differ; kinds of machine may not.
* **length notes** when one condition's median answer is at least twice another's, or stops at the limit in at
  least a quarter more of its answers. These do not change the exit code.

"Effective" for `decoder="generate"` means the model's generation config with the call's arguments on top, with the
sampling settings dropped when not sampling. For a decoder of your own it is what you pass, so name everything the
loop does.

## Where a result came from, and its answers in a tracker

2026-11-28, later. Two things the records did not have.

**Lineage.** Every record now has `lineage`: the commit, branch and number of modified tracked files of the
repository the script is in, and the launch that ran it. A script on a rented machine is a copy with no repository,
so the launcher says which code it is, in `CIRCUITREEL_CODE_COMMIT`, `CIRCUITREEL_CODE_BRANCH`,
`CIRCUITREEL_CODE_DIRTY_FILES` and `CIRCUITREEL_LAUNCH`; reel's `launch` sets them from the script's folder as it is
when the launch is made. What nobody said is left out. `circuitreel conditions` then reports the commits and
launches, says when a condition's code is not recorded or had modified files, and counts conditions produced by
different commits as not run alike.

**Into a tracker.** `circuitreel conditions DIR --send wandb|mlflow|trackio [--project P] [--tracking-uri U]
[--questions q.json]` puts the folder into a tracker as one run: `circuitreel/answers`, a table with one row for
each answer (question, condition, tokens, whether it stopped at the limit, the text, and a column of labels for each
judge that has rated everything), `circuitreel/conditions`, one row a condition, and the check's findings as the
run's summary or tags. Sending again goes into the same run on W&B and MLflow. Reading what the model said under
each condition, side by side, is what files make awkward; the tracker's table does it, and nothing here draws one.
The answers leave the machine for the tracker, and with `--questions` the prompts do too.

Several folders can be given (the folders of a run spread over machines): they are read as one experiment.

On MLflow the tables are written in its own table format without `log_table`, which needs pandas. Trackio starts a
new run each time. Run in the tests against a local MLflow database, W&B in offline mode and Trackio's local store;
not against a hosted W&B or a Trackio Space.

## What has been run

Tests: `tests/test_design_checks.py` (six), on fabricated configs, a stand-in model and a small PEFT model. `inspect`
was also run against the study's adapter and GPT-2 on the Hub. The merge warning and the condition records have not
been used in a study yet; `scripts/em_heads_check` predates them and keeps its own records.
