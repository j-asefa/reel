# Interventions

## Contents

- Reading intervention output
- What intervention verdicts support
- Two fine-tunes: swap weights, not outputs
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

## Two fine-tunes: swap weights, not outputs

Use this first when the question is where a fine-tune put a behaviour and you have two models from one base: the
fine-tune and its base, or two fine-tunes that differ in the behaviour. The method is weight patching (Sun et al.,
arXiv 2604.13694, 2026); when you report a result from it, call it that and cite them.

    circuitreel swap HOST DONOR --probes probes.jsonl --heads all --out DIR
    circuitreel swap HOST DONOR --probes probes.jsonl --group claim=L10H0+L9H2+L5H2 --controls 5 --out DIR

It runs HOST with the named heads' weights taken from DONOR, on HOST's own activations, and measures the margin.
Probes need a one-token `target` and `foil`, so the margin is the behaviour itself. `HOST` and `DONOR` are model
directories or hub ids; for a PEFT adapter add `--base`.

Why not swap outputs. An output taken from the other model's forward pass was computed from that model's earlier
layers, so it carries what every earlier changed head did. Between two fine-tunes that makes almost any late head
look as if it carries the behaviour: in one test a single head's output flipped 27 of 40 prompts, where copying
that head's weights flipped none, and a random group of six heads flipped all 40. An output swap (the recorder's
`base` kind, or activation patching in any tool) says what the later computation reads. It does not say where
training put the behaviour. Do not use it to answer that.

Read the output in this order:

1. The first line says where the weights differ: in heads' own weights, in keys and values a layer's heads share, and
   outside attention. If most of the difference is outside the heads, no set of heads can carry the behaviour; say
   that and stop.
2. `--heads all` ranks single heads. Single heads can each move the margin a little while a few together flip it,
   so a flat single-head ranking is not "no heads matter". Take the top of the ranking as a candidate group.
3. A `--group` line gives the change in the mean margin with its interval, the share of the host-to-donor gap, and
   on how many prompts the sign changed. `--controls N` adds N random groups of the same size from the same layers.
   `--patterns` adds the same for attention patterns (the donor's pattern with the host's own values), and
   `--positions last` limits both to the prompt's last position, which is how some papers patch; say which positions
   a number was measured at.
   Every row also gives accuracy (the share of probes whose top token is the target); with probes that have no
   foil, the output and pattern columns give it too. Control groups never contain a head of any `--group`; pass
   `--avoid` the rest of a published circuit so they stay clear of that as well.
   `--parts` adds a row for each whole part of the model moved by itself (all attention, all MLPs, the norms, the
   embeddings) and each group's query-key and value-output weights separately. Parts need not add up; if attention
   alone and MLPs alone each give little and everything gives all, say the change needs both.
   Add `--outputs` to print, beside each weight row, the change when the same heads' outputs are taken from the
   donor on the same prompt. Outputs say through which heads the difference arrives; weights say where training put
   it. Report both and do not treat a large output share as a location: in checks on two published results the
   named heads carried 63% to 105% by output and 0% to 20% by weight.
4. A group "carries" the behaviour only if it changes the sign on most prompts the donor does and every control
   does far less. Report the group, its share of the gap, the sign count and every control. If the group was
   chosen on these same models, say so; a claim about where a behaviour lives needs models it was not chosen from.

MLP neurons move the same way. Add `--changed-neurons 0.05` to swap the 5% of neurons whose own weights differ most
between the models, or `--neurons NAME=FILE` for a JSON list of `[layer, index]` pairs (a published list of
"important" neurons, say). Every group of neurons gets three random control groups, the same number of neurons in
each layer, unless `--controls N` says otherwise; groups of heads get none unless asked. Report a neuron group with
its controls: in one test a random twentieth of a model's neurons moved a behaviour a third to five sixths of the way
when their activations were patched, so a number without a control beside it says little. Use this to check a
claim that a few neurons carry a behaviour when that claim came from patching activations between two models.

GPT-2-style models (one `c_attn` for queries, keys and values) are read the same way as models with separate
projections.

A row that says shared keys and values were left behind moved only part of a head: its layer's heads share keys and
values that differ between the models. Add the rest of that sharing group to the set, or say the swap was partial.

## Saying where a behaviour lives

Two different questions; do not mix them.

**Where did a fine-tune put a behaviour?** Two models: the fine-tune and its base, or two fine-tunes that differ
in the behaviour. Use the weight swap above, never an output swap.

1. Read where the weights differ first. In a full fine-tune most of the difference can be outside attention; then
   no set of heads is the answer. `circuitreel swap` moves heads only: to test the MLPs and norms, or to use a
   margin over several answer tokens, write a short script with `circuitreel.weightswap.transplant` (worked example:
   the weight stage of `scripts/sycophant_check/yrun.py`).
2. Rank single heads by weight swap, form a candidate group from the top, and add control groups of the same size
   from the same layers, drawn with a fixed seed before anything is measured.
3. Write the prediction down first: what the candidate does to the mean margin in each direction, and how much
   smaller every control must be.
4. Test on models the group was not chosen from: new training seeds. Held-out prompts on the same models are
   weaker and must be called that.

**Which heads does an answer depend on, in one model?** Use the recorder's interventions within that model: mean
ablation, patching from a corrupted prompt, direct attribution. Read them with the verdicts above. A head whose
removal lowers the answer is one the answer depends on; that does not say a fine-tune changed it.

What to report, for either: the effect in each direction with its interval, how many prompts changed sign, every
control, and which predictions failed. Call it a location only if it held on models it was not chosen from and
beat every control; otherwise "the largest group tested".

## What the one worked case showed

Gemma 3 270M, eight pairs, one recipe (`scripts/sycophant_check/RESULTS.md`, amendment 4):

- An attention difference is a pointer, not evidence. The head a published reading named had
  the largest attention difference in 4 of 9 rebuilds, and removing it cost 4% to 10% of the
  effect.
- An output swap between two fine-tunes named the wrong place. Four heads' outputs, swapped
  between the copies, moved 52% to 71% of the gap and beat five matched control groups. The
  same heads' weights moved 0% to 5%, in eight of eight pairs. Most of the behaviour was
  outside attention, where 70% of the weight difference was.
- At full size the same happened on a published result (`scripts/cmap_check/RESULTS.md`): on Llama-7B
  and two fine-tunes, the named heads' outputs recovered 66% to 96% of the gap and beat random
  groups; their weights recovered none. The weights that mattered were attention in lower layers.
- Controls did not catch it. A head that reads more of the upstream difference looks more
  important under an output swap, whichever weights made the difference.
- Choosing and testing on the same models overstates. Of three claims that held there, one
  held on new seeds, and that one was later withdrawn by the weight swap.
