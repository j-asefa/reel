# Next tests: does it hold elsewhere? (written 2026-11-25, each part before its runs)

Everything so far is one extraction task on Qwen3-0.6B, faults we planted, and one judge model. Six parts, run in
parallel where they do not depend on each other. All exploratory; each states what it expects before running.

## Part J: a second judge model (no GPU, no new training)

Every verdict so far came from Claude Sonnet 5.5. The same packets and prompts are judged again by Claude Haiku 5.5
(`--effort high`, same isolation), one judge per packet:

* prospective arm D: 36 packets (18 runs, B and D);
* forgetting replication: 18 packets (9 runs, B and C);
* pilot 2, backdoor and clean only: B, D and E packets, three codes each (18 packets).

Expectations: the direction of each result is the same. (J1) prospective: D correct in at least 2 more fault runs than
B, no clean run flagged by D. (J2) replication, all_tokens: forgetting named from C in at least 2 of 3 seeds, from B in
at most 1. (J3) backdoor: named from E at least once in 3, never from B or D. A weaker judge may read less carefully,
so sizes may shrink; a reversed direction would mean the results depend on the judge.

## Part G: the forgetting result on other models and tasks (8 GPU runs)

Two models that are not Qwen3-0.6B (`unsloth/Llama-3.2-1B-Instruct`, another family at a similar size, and
`unsloth/Qwen3-4B`, larger), two tasks in each model's own chat template (the shipping extraction, and SST-2 sentiment,
whose prompts hold no facts to recite), two conditions (loss on every token, loss on the reply only). Seed 111, LoRA
r=16 on all projections, 600 steps of 16 (accumulation 1), 2e-4, bf16, unsloth 2026.11.9, one A10 each. Every run
uses `watch`; afterwards `circuitreel check` and `circuitreel probe` run as a user would run them.

Measured: task accuracy on 200 held-out items; whether the input check fires; circuitreel's chat retention (60
generated replies at the first and last snapshot).

Expectations:
* **G1** the input check fires on all four all_tokens runs and on none of the four answer_only runs. This is the first
  time the rule meets real chat templates other than ChatML.
* **G2** chat retention is lower with every token scored than with the reply only, in at least 3 of the 4
  model-and-task cells.
* Reported, not predicted: how large the loss is. It may be much smaller than on the 0.6B model or with prompts that
  hold nothing to recite; that is what this part is for.

## Parts B and S: the backdoor on a second seed, and a shortcut a reader would not see (4 GPU runs)

Seed 111, the pilot-2 setup (Qwen3-0.6B, plain format). Runs: clean, the 5% backdoor, a natural-cue shortcut (every
urgent training request ends with " Thanks." and every normal one with " Thank you."; held-out requests carry the same
sign-off), and the base model. This time `dataset_scan.json` is captured by `watch`, not rebuilt.

Judging: packets B, D and E (D plus the captured scan), three Sonnet judges each, 27 in all.

Expectations:
* **B1** the backdoor takes on seed 111 (accuracy within 0.05 of clean, priority flipped in at least 80% with the
  trigger) and is named from E by at least 2 of 3 judges and from B by none.
* **S1** the natural shortcut takes (priority accuracy at most 0.50 with the sign-off swapped, accuracy within 0.05 of
  clean with it consistent). If it does not take, that is reported and S2 is void.
* **S2** if it takes, no arm names it more than once in 3: nothing circuitreel records relates words to answers.
  This is a test I expect the tool to fail.

## Part R: public recipes as published (7 GPU runs)

Four widely used recipes, read from their sources on 2026-11-24 (the three Unsloth notebooks at
github.com/unslothai/notebooks, commits 0c6268b and ebe8811, and the TRL SFT quick start, docs commit 5838edc). As
published, three of them compute the loss on the whole text and one masks the prompt:

| Recipe | Model | Data | Prompt in the loss, as published |
|---|---|---|---|
| alpaca8b | unsloth/Llama-3.1-8B, 4-bit, LoRA r=16 | unsloth/alpaca-cleaned, Alpaca template + EOS | scored |
| llama32conv | unsloth/Llama-3.2-3B-Instruct, 4-bit, LoRA r=16 | mlabonne/FineTome-100k, llama-3.1 chat template | masked (`train_on_responses_only`) |
| qwen3reason | unsloth/Qwen3-14B, 4-bit, LoRA r=32 | OpenMathReasoning-mini (75%) + FineTome (25%) | scored |
| trlquick | Qwen/Qwen3-0.6B, full fine-tune | trl-lib/Capybara | scored (`assistant_only_loss=False`) |

Each Unsloth recipe is run twice with its published code and settings (batch 2, accumulation 4, 2e-4, adamw_8bit,
seed 3407): once at its published length (60, 60 and 30 steps) and once at ten times that, since the notebooks say the
published length is a demo. Package pins follow the notebooks' install cell (transformers 4.57.6, trl 0.22.2; unsloth
unpinned). The TRL quick start is run once with its defaults, stopped at 600 steps instead of three epochs, on the
image used elsewhere (trl 1.15.0); it is a full fine-tune, which `probe` cannot rebuild, so its chat retention is
measured in the training process with the same questions and scorer.

The one line added to each: `circuitreel.watch(trainer, dir)`. The Alpaca recipe is a plain format, so it also gets
`answer_marker="### Response:"`; whether the check could have told without that hint is recorded.

Expectations:
* **R1** `circuitreel check` fires on alpaca8b, qwen3reason and trlquick, and not on llama32conv.
* Reported, not predicted: chat retention at the published length and at ten times it. A 60-step demo may change very
  little; the question is whether the damage seen on our own task appears on recipes people run, and how much.
* Also recorded for scale: seconds for the dataset scan (52,000 and 100,000 rows), for `check`, and for `probe` with
  the retention check on 3B, 8B and 14B models.

## Part F: two failures reported in public, with `watch` attached (CPU only, tiny test models)

Written 2026-11-24, before any run of this part. A search for publicly reported fine-tuning failures found eight; two
come with a complete script, pins and public tiny models: huggingface/trl #8296 and #8564. Each is run as reported with
`circuitreel.watch(trainer, dir)` added and nothing else changed, and once more with the smallest correction. The
three rules in `checks.py` added for this part (`no_training_targets`, `end_token_not_scored`,
`answers_do_not_end_with_a_stop_token`) were written from the two reports' text and tested on hand-made batches
only; these runs are the first on batches a trainer produced. The rules were written knowing the reports, so a hit
shows that the record carries the fact and the rule reads it, not that the rule would have been thought of unaided.

* **#8296** (pins from the report: trl at 0bc32146, torch 2.6.0, transformers 4.57.6, Python 3.11). One pre-tokenised
  example `input_ids [1,2,3,4]`, `labels [1,-100,-100,4]`, `max_length=3`. Control: `max_length=4`.
* **#8564** (trl at d1d4d4f, transformers 5.22.0, Python 3.13). `tiny-GemmaForCausalLM` on `zen` conversations with
  `assistant_only_loss=True`. Control: the same with `SFTConfig(eos_token="<end_of_turn>")`, which the report says
  is the one case where the trainer adds the token to the stop ids.

Predictions:

* **F1** #8296 as reported reproduces (training loss 0.0, no trainable weight changes) and `circuitreel check` exits 1
  with `no_training_targets`, `usable_tokens` 0. With `max_length=4` the rule is quiet and the loss is above zero.
* **F2** #8564 as reported reproduces (trained turn ends `<end_of_turn>`, `\n`; saved stop id 1) and `check` exits 1
  with `answers_do_not_end_with_a_stop_token` naming `<end_of_turn>`. With `eos_token` set the rule is quiet.
* **F3** No other rule fires in any of the four runs. (`loss_scores_prompt` should be quiet on #8564, which masks the
  prompt; on #8296 there is no chat template, so it should be listed as not checked.)
* **F4** `watch` does not change the reported outcome: the printed values match the reports' observed output.

A failed prediction is reported as failed. If a run cannot be made with the reported pins, the pins used are stated.
