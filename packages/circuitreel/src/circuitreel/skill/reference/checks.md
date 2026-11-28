# The input checks, chat retention and stopping

## `circuitreel check runs/NAME`

No GPU; usable as soon as training has started. It reads what `watch` recorded.

**Warnings** (a line starting `input check:`; exit 1). Stop and tell the user before more GPU time is spent:

- no position is a training target;
- the end token is there but not scored;
- answers end without a token generation stops on;
- tokens were added to the tokenizer, but neither the embedding nor the output layer trains, so the model
  cannot learn them (read from the `model` section of `training.json`; an added pad token alone does not count).

Four more warnings ask whether the run is training at all. They read the trainer's own log and the weight
snapshots, so they can fire while the run is still going. Check for them during a long run, not only after it:

- the learning rate is at or under 1% of its peak in at least a quarter of the rows logged since the peak (or zero
  throughout): a schedule that ended early. An ordinary linear or cosine schedule does not fire this;
- the logged loss is NaN or infinite;
- at least half of the logged losses are exactly zero;
- the first and the last weight snapshot are at different steps and no tensor differs: nothing has been learned,
  and an adapter in this state answers as its base model does when loaded.

On the eight recorded runs with snapshots on the development machine none of the four fired. That is a small
sample: say what was seen, and stop the run only on the user's word unless they have said otherwise.

**Notes** (a line starting `note:`; exit code unchanged). Report as a fact about the run and ask whether it is
intended; do not call it a fault:

- the loss scores the prompt as well as the answer (many published recipes do this on purpose);
- examples are cut off at the length limit (in the first batch, or in at least 5% of the scanned training set).
  On our task, 64% of rows cut left accuracy at 99.5%: this marks lost training text, not a broken model.

**`not checked:`** lines say which rule could not be applied and why.

Report a finding in its own words, with its scope; it is evidence from a few tasks and models,
not a law. On 42 public Unsloth recipes run unchanged the checks gave no warning, so a warning is
unusual. The added-tokens rule fired on none of them (none adds tokens); before a fix it fired
wrongly on two, whose chat-template step renames tokens without adding any
(scripts/independent_probe/false_alarms/RESULTS_rules.md).

`training.json` also records the length limits, packing and padding-free settings, the
completion-only and assistant-only loss flags, the attention backend and which parts of the
model train. No rule reads packing or the attention backend yet; quote them when asked.

## Before the run: are the probe rows in the training data?

`circuitreel dry-run ... --probes probes.jsonl` and `circuitreel overlap train.jsonl heldout.jsonl` count held-out
rows that are also training rows: the same text once case and spacing are ignored, or at least 80% of their
three-word runs shared with one training row. A probe accuracy on such rows measures recall. Report the count and
the examples it prints. Paraphrases are not found, so "none found" is not "nothing leaked".

## The `chat retention` line (printed by `probe`)

`circuitreel cost` prints its own version of this line and of the next, comparing an edited
model with its base: see [without-a-record.md](without-a-record.md). The limits described here
apply to both.

How many of 60 simple questions the model still answers correctly in a chat, by generated
replies. Report it beside the probe answers; the probes read one next token and can miss what
it shows.

Its questions are closed, with one right answer (a capital, a sum, a word to repeat). A
fine-tune can keep all of them and still give incoherent replies to open questions; one of
ours did. A clean retention line is not "nothing was lost": if open-ended replies matter,
generate a few from the fine-tuned model and read them.

## The `stopping` line (printed by `probe`)

Of replies generated up to 512 tokens, how many ended at the last snapshot, for the task's own
prompts and for chat questions, with the first snapshot in brackets.

- Task replies that do not end mean the fine-tuned model runs on after its answer: check the
  input checks' end-token rules and read `runs/NAME/spool/stopping.json` for the replies.
- For task prompts the first snapshot is the base model continuing an unfamiliar prompt, so
  only the last counts.
- Decoding is greedy; say so when you report it.
- If the line says the task prompts were not checked, give `watch` an `answer_marker=`.
