# Interventions

## Contents

- Reading intervention output
- What intervention verdicts support
- Saying where a behaviour lives
- What the one worked case showed

## Reading intervention output

`circuitreel probe runs/NAME --full` prints, and `circuitreel stats runs/NAME/run.json`
reprints, two blocks per prompt group: the last step, and the change from the first to the last
step. Each line is a target (`L3H5` is layer 3 head 5; `layer_L3` a whole layer's attention;
`window_L4-6` three layers together) with the mean effect of removing it, a 95% interval and
the prompt count.

Verdicts:

- `detected`: the interval excludes zero, clears the noise floor and the effect is at least
  `--min-effect`. The only verdict you may report as a finding.
- `small`: real but below `--min-effect`.
- `uncertain`: the interval includes zero. Not evidence of no effect.
- `within_noise`: not distinguishable from running the same thing twice.
- `not_recorded`: not measured at that step (between the first and last step only the
  highest-ranked heads are measured).

Useful follow-ups: `--kind mean` or `--kind patch` (other interventions), `--metric margin`,
`--step N`, `--json out.json` (every cell). Several runs: `circuitreel changes a.json b.json
--control c.json` lists changes that replicate across seeds and are absent from a control.

## What intervention verdicts support

- State only what a `detected` row backs, and quote it: target, group, mean, interval, step.
- A negative effect means removing the part lowered the correct answer's probability: the
  answer depends on it. A change from first to last step means the fine-tune changed that
  dependence. It does not say what the part computes.
- If nothing is detected, say that nothing was detectable with these prompts. Do not infer
  that nothing changed.
- One run is one sample. Training on a GPU is not deterministic and head-level results have
  failed to repeat across seeds. Call a head-level finding provisional until `circuitreel
  changes` shows it in several seeds and not in a control.
- In 16-bit precision the same weights give slightly different logits in different processes
  (tenths of a logit per prompt on Unsloth). Compare averages over prompts, never one prompt's
  number across two runs of `probe`.
- With Unsloth, attention patterns are not recorded; only the effect of removing a head.

## Saying where a behaviour lives

Use this when the user asks which heads carry a behaviour, or to check someone's claim that a
head does. It is not a way to find out that something is wrong; answers do that. The CLI does
not do it: write a short script with `Recorder` (worked example:
`scripts/sycophant_check/yrun.py`, results in `scripts/sycophant_check/RESULTS.md`).

1. **Two models and a contrast.** The fine-tune and its base, or two fine-tunes that differ in
   the behaviour. Probes with a `foil`, so the margin is the behaviour itself (right answer
   against the unwanted one). 20 or more prompts.
2. **Rank single heads by swap, not by removal.** `Recorder(..., heads="all",
   base_context=CONTEXT, ablations=("mean",))` measures every head replaced by the same head's
   output in the other model (kind `base`). `CONTEXT` is `model.disable_adapter` for a LoRA
   model; for full fine-tunes, a context manager that loads the other model's weights and
   restores them. Read `run_stats(run, kinds=["mean", "base"], metric="margin")`.
3. **Form a group, and controls before measuring.** A few heads from the top of the swap
   ranking, passed as `groups={"candidate": [(layer, head), ...]}`. Add several control groups
   of the same size, one head per same layer, drawn with a fixed seed. Group rows are named
   `group_<name>`.
4. **Write the prediction down first**: what the candidate's swap does to the mean margin, in
   each direction, and how much smaller the controls must be.
5. **Test on models the group was not chosen from**: new training seeds. Held-out prompts on
   the same models are weaker and must be called that.

What to report: the candidate's effect in each direction with its interval, how many prompts
changed sign, every control, and which predictions failed. Call it a location only if it held
on models it was not chosen from and beat every control; otherwise "the largest group tested".

## What the one worked case showed

Gemma 3 270M, eight pairs, one recipe:

- An attention difference is a pointer, not evidence. The head a published reading named had
  the largest attention difference in 4 of 9 rebuilds, and removing it cost 4% to 10% of the
  effect.
- Removal understates. Replacing the four largest heads by their mean moved the margin less
  than a control group did; swapping them between the models changed its sign.
- Choosing and testing on the same models overstates. Of three claims that held there, one
  held on new seeds.
