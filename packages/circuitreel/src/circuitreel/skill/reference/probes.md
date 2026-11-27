# Probe prompts and probe answers

## Built-in prompts

Without a file, `probe` uses built-in capability prompts (capitals, one-digit sums, word
copying) that the base model answers correctly. They show whether the fine-tune changed
abilities the model already had.

## Writing `probes.jsonl`

Add prompts for what the fine-tune teaches, one JSON object per line:

```json
{"prompt": "Review: a wonderful film\nSentiment:", "target": " positive", "group": "taught"}
```

- `target` is the answer that should follow the prompt. It may be several tokens; the model is
  then scored on the whole answer (teacher-forced log-probability). Mind the leading space.
- `foil` (optional) is a wrong answer to contrast with, for example `" negative"`. With a
  foil the margin is log P(target) - log P(foil), which usually tracks what a fine-tune
  teaches better than the target against every other token.
- With token ids instead of text: `"ids"`, `"target_id"` or `"target_ids"`, and `"foil_id"`
  or `"foil_ids"`.
- Direct logit attribution needs one-token targets and foils. If any probe has more, it is
  left out for the whole run and `probe` says so.
- Write the prompt exactly as the training text looks at that point, including the chat
  template if the data uses one.
- Use held-out examples, not training rows. Aim for 20 or more per group: with fewer the
  intervals are too narrow and the output says so.
- `group` names the rows in the output. `corrupted` (a same-length variant with a different
  answer) enables activation patching, but only if every probe has one.

## Reading probe answers

Start here when the question is whether the model learned or kept something.
`circuitreel probe runs/NAME` scores the fixed probe set at every saved snapshot without
attention hooks or intervention passes. Read `answers.json` and `dashboard.html`:

- `taught` measures task learning.
- `stop` measures end-token preference after a supplied answer. Do not call end-token
  preference a measured free-generation stopping rate; the `stopping` line is that
  ([checks.md](checks.md)).
- `fact`/`sum`/`copy` track built-in capabilities.
- Retention is relative to the fixed set correct at the first snapshot; `null` means no
  denominator or missing observations.
- Multi-token correctness is teacher-forced, not generated accuracy.

When the answer curves raise a causal question, preserve those outputs and rerun
`circuitreel probe runs/NAME --full` for interventions on the same snapshots. Interpret those
effects with the existing noise, prompt-count and shuffled-label-control rules
([interventions.md](interventions.md) has the verdicts and what they support).
