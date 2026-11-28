"""Input checks: rules over the records `watch` keeps, each stating what was seen and what follows from it.

``input_checks(records)`` takes what ``offline.read_training_records`` returns (the data-free summaries of
``training.json``, ``first_batch.json`` and ``dataset_scan.json``) and returns a list of findings,
``{"id", "message", "evidence"}``. ``circuitreel check RUN_DIR`` prints them; ``probe`` prints them and stores them
in ``run.json`` under ``run.input_checks``. They need no GPU and can be run as soon as training has started.

Eleven rules. A finding is a ``warning`` (``circuitreel check`` exits 1) or a ``note`` (it is printed and the exit
code is unchanged). On 39 public recipes run unchanged (scripts/independent_probe/false_alarms/), ``loss_scores_prompt``
fired on 9 that score the prompt on purpose, so it is a note; and five firings of the stop-token rule were examples cut
off at the length limit, which is now told apart and is a note too.

The first four: the last three of them come from failures people reported in public (huggingface/trl #8296 and #8564,
unslothai/unsloth #2364, a Hugging Face forum thread on padding with the end token); the two TRL reports were
reproduced with `watch` attached (scripts/independent_probe/next/RESULTS.md, part F).

``no_training_targets``: no position in the first batch, or in at least half of its examples, is a training
target. A causal model predicts each token from those before it, so a label on an example's first token counts
for nothing; a run in this state reports a loss of zero and changes no weights.

``end_token_not_scored``: at least half of the examples end with the end token but do not score it (padding with
the end token and masking padding does this). The model is never trained to stop.

``answers_do_not_end_with_a_stop_token``: the scored part of at least half of the examples ends with a token that
generation does not stop on. Either most end with one end-of-turn token missing from the model's stop ids (the
fine-tuned model writes it and carries on), or no end token is there at all (none appended, or examples cut off
at the length limit).


``loss_scores_prompt``: the loss scores the prompt as well as the answer. Evidence and scope are in
docs/forgetting.md: with 600 steps on about 4,000 examples, Qwen3-0.6B (four seeds), Llama-3.2-1B and Qwen3-4B lost
base-model abilities, most on a task whose prompts contain facts to recite; on SST-2 the loss was small or absent.
Four public recipes were run as published: the three that score the prompt trigger the rule, and at their short
published lengths showed little or no loss. The rule therefore describes a risk that grows with training, not a fault.

Two more read the model section of ``training.json`` and the dataset scan:

``added_tokens_not_trained``: tokens were added to the tokenizer after the base model's own (ids beyond the base
tokenizer's; a renamed token is not an added one), and neither the embedding nor the output layer trains (peft #4130). The model cannot learn them: on Qwen3-0.6B with two added tags
it wrote other special tokens in their place (scripts/independent_probe/public/). A warning.

``rows_cut_at_the_length_limit``: at least 5% of the scanned training rows are exactly the run's length limit long,
so they were most likely cut (unsloth #2771, trl #3927). Silent when packing is on (rows at the limit are full bins)
or when every scanned row ends with the end token. A note: on the task in scripts/independent_probe/public/,
64% of rows cut at 28 tokens left accuracy at 99.5%, so it marks lost training text, not a broken model. It stays
silent when the first-batch note ``examples_cut_at_the_length_limit`` has already fired.

Five more ask whether the run is training at all, from the trainer's own log and the weight snapshots
(``circuitreel.progress``). They can fire while the run is still going, which is when they save money. All are
warnings. They come from failures reported in public: a schedule that reached zero after a few steps and ran flat
for ten hours, official notebooks logging a loss of 0.0 or NaN (unslothai/unsloth #3006), and adapters that give the
base model's answers when loaded again (unslothai/unsloth #2009, huggingface/peft #2764).

``learning_rate_near_zero``: at least a quarter of the rows logged from the learning rate's peak on are at or under
1% of that peak (or it is zero throughout). A linear schedule is that low in its last 1% of steps and a cosine one in
its last 6%, so an ordinary schedule does not fire it. Needs four logged rows.

``weights_are_not_numbers``: any logged gradient norm is NaN or infinite, or the last snapshot holds values that are
not numbers. Added after a real run with a learning rate of 1000 (80 steps, SmolLM2-135M, an H100): its gradient
norm was NaN from step 4, its loss then logged as exactly 0.0 for 38 of 40 rows, and the first version of
``weights_did_not_change`` called its NaN weights unchanged, since NaN minus anything is NaN and NaN is not more
than zero.

``loss_is_not_a_number``: any logged loss is NaN or infinite.

``loss_is_zero``: at least half of four or more logged losses are exactly zero. Silent when ``no_training_targets``
or ``weights_are_not_numbers`` has fired, each of which says the same with its cause.

``weights_did_not_change``: the first and the last weight snapshot in the spool are at different steps and no
tensor differs between them. It reads the two files (numpy and safetensors, no GPU), so it is not applied to
snapshots over 512 MB or to a run whose weights are the Trainer's own checkpoints.
"""
from __future__ import annotations

from typing import List

PROMPT_SCORED_SHARE = 0.5          # warn when at least this share of the prompt tokens is scored
HALF = 0.5                         # the share of the first batch's examples a rule about examples needs
LOG_ROWS = 4                       # the fewest logged rows the learning-rate and zero-loss rules need
LOW_LR_SHARE = 0.25                # warn when at least this share of the rows from the peak on are near zero
RULES = ("loss_scores_prompt", "no_training_targets", "end_token_not_scored", "answers_do_not_end_with_a_stop_token",
         "added_tokens_not_trained", "rows_cut_at_the_length_limit", "learning_rate_near_zero", "weights_are_not_numbers",
         "loss_is_not_a_number", "loss_is_zero", "weights_did_not_change")
CUT_SHARE = 0.05                   # note when at least this share of the training set is cut at the length limit


def input_checks(records: dict) -> List[dict]:
    """Findings for a run's records (see the module docstring). An empty list means no rule fired, which is not a
    statement that the inputs are right: a rule is silent when the record lacks what it needs."""
    out = []
    fb = records.get("first_batch") or {}
    prompt, scored = fb.get("prompt_tokens"), fb.get("prompt_scored")
    if prompt and scored is not None and scored / prompt >= PROMPT_SCORED_SHARE:
        out.append({
            "id": "loss_scores_prompt", "severity": "note",
            "message": (f"the loss scores the prompt as well as the answer: {scored} of the {prompt} prompt tokens in the first "
                        "batch are scored, so the model is also trained to write prompts like these. Where we trained that "
                        "way for 600 steps on a few thousand examples, three models (0.6B to 4B) lost base-model abilities, "
                        "most when the prompts held facts the model could then recite: asked for a capital city in a chat, "
                        "they answered with a city from the training prompts. Short public recipes that score the prompt "
                        "showed little or no loss (docs/forgetting.md). Mask the prompt (Unsloth's train_on_responses_only, "
                        "TRL's assistant_only_loss) unless this is intended, and read the chat retention line after training."),
            "evidence": {"prompt_tokens": prompt, "prompt_scored": scored, "share": round(scored / prompt, 4),
                         "answer_marker_source": fb.get("answer_marker_source"),
                         "examples_with_answer_marker": fb.get("examples_with_answer_marker")}})
    n = fb.get("sequences") or fb.get("rows")
    empty, usable = fb.get("examples_without_targets"), fb.get("usable_tokens")
    if n and usable is not None and (usable == 0 or (empty or 0) / n >= HALF):
        out.append({
            "id": "no_training_targets", "severity": "warning",
            "message": (("no position in the first batch is a training target" if usable == 0 else
                         f"{empty} of the {n} examples in the first batch have no training target")
                        + f" ({fb.get('scored_tokens')} positions are scored, {usable} after each example's first token, which "
                          "is all a causal model can be graded on). Such examples train nothing: with none usable the loss "
                          "is zero and no weight changes. Truncation that cuts off the answer, a response marker that is "
                          "not found, or labels masked by mistake all end here."),
            "evidence": {"examples": n, "examples_without_targets": empty, "scored_tokens": fb.get("scored_tokens"),
                         "usable_tokens": usable}})
    end = fb.get("end") or {}
    have = end.get("examples_with_targets") or 0
    if have and (end.get("end_token_unscored") or 0) / have >= HALF:
        out.append({
            "id": "end_token_not_scored", "severity": "warning",
            "message": (f"{end['end_token_unscored']} of the {have} examples with targets end with the end token but do not "
                        "score it, so the model is not trained to stop there. Padding with the end token and masking the "
                        "padding does this."),
            "evidence": {"examples_with_targets": have, "end_token_unscored": end["end_token_unscored"]}})
    last, off = (end.get("last_scored") or [None])[0], end.get("last_scored_not_stop") or 0
    cut = min(end.get("cut_at_limit") or 0, off)             # cut off at the length limit: a different matter
    stops = f"ids {end.get('stop_token_ids')} (from {end.get('stop_source')})"
    evidence = {"examples_with_targets": have, "last_scored_not_stop": off, "cut_at_limit": end.get("cut_at_limit"),
                "length_limit": end.get("length_limit"), "last_scored": end.get("last_scored"),
                "stop_token_ids": end.get("stop_token_ids"), "stop_source": end.get("stop_source")}
    if have and last and (off - cut) / have >= HALF:
        name = repr(last["text"]) if last.get("text") is not None else f"token {last['id']}"
        if last.get("stop") is False and last.get("special") and last["examples"] / have >= HALF:
            what = (f"{last['examples']} end with {name}, an end-of-turn token that is not among them, so the fine-tuned "
                    "model will write it and carry on to the token limit. Add it to the stop ids (the model's "
                    "generation config, or the trainer's end-token setting)")
        elif end.get("length_limit"):
            what = (f"the commonest ending is {name}, and these examples are shorter than the length limit of "
                    f"{end['length_limit']} tokens, so they were not cut off: no end token is appended to them. Nothing "
                    "teaches the model to stop")
        else:
            what = (f"the commonest ending is {name}. Nothing teaches the model to stop: either no end token is appended "
                    "to the examples, or they are cut off at the length limit")
        out.append({
            "id": "answers_do_not_end_with_a_stop_token", "severity": "warning",
            "message": (f"the scored part of {off - cut} of the {have} examples with targets does not end with a token "
                        f"generation stops on. Generation stops on {stops}; {what}."),
            "evidence": evidence})
    elif have and cut / have >= HALF:
        out.append({
            "id": "examples_cut_at_the_length_limit", "severity": "note",
            "message": (f"{cut} of the {have} examples with targets in the first batch are cut off at the length limit of "
                        f"{end['length_limit']} tokens, so they stop mid-answer and do not teach the model to end its reply. "
                        "Raise the limit or drop the long examples if replies that run on would matter."),
            "evidence": evidence})
    out += _setup_checks(records, fired={f["id"] for f in out})
    out += _progress_checks(records, fired={f["id"] for f in out})
    return out


def _progress_checks(records: dict, fired: set) -> List[dict]:
    """Rules over the trainer's log and the weight snapshots (``circuitreel.progress``): is the run training at all?"""
    out = []
    logged = records.get("logged") or {}
    planned = ((records.get("training") or {}).get("arguments") or {}).get("max_steps")
    of = f" of {planned} planned" if isinstance(planned, int) and planned > 0 else ""
    lr = logged.get("learning_rate") or {}
    if lr.get("rows", 0) >= LOG_ROWS and lr["rows_from_peak"] and (lr["peak"] == 0 or lr["near_zero_rows"] / lr["rows_from_peak"] >= LOW_LR_SHARE):
        seen = ("the learning rate is zero in every logged row" if lr["peak"] == 0 else
                f"the learning rate is at most 1% of its peak ({lr['peak']:.3g} at step {lr['peak_step']}) in {lr['near_zero_rows']} of "
                f"the {lr['rows_from_peak']} rows logged from the peak on, first at step {lr['first_near_zero_step']}{of}")
        out.append({
            "id": "learning_rate_near_zero", "severity": "warning",
            "message": (f"{seen}. At that rate the weights barely move, so the steps after it train almost nothing while "
                        "the machine is paid for. An ordinary linear or cosine schedule is this low only in its last few "
                        "steps. A schedule built for fewer steps than the run has, a scheduler stepped more than once a "
                        "step, or a run resumed past the end of its schedule does this."),
            "evidence": {**lr, "planned_steps": planned}})
    loss, grad = logged.get("loss") or {}, logged.get("grad_norm") or {}
    w = records.get("weights_moved") or {}
    if grad.get("not_a_number_rows") or w.get("not_a_number_tensors"):
        seen = []
        if grad.get("not_a_number_rows"):
            seen.append(f"the logged gradient norm is not a number (NaN or infinite) in {grad['not_a_number_rows']} of "
                        f"{grad['rows']} rows, first at step {grad['first_not_a_number_step']}{of}")
        if w.get("not_a_number_tensors"):
            seen.append(f"{w['not_a_number_tensors']} of the {w['tensors']} trainable tensors hold values that are not numbers at "
                        f"step {w['last_step']}")
        zero = (f" The loss logged after that ({loss['zero_rows']} rows of exactly zero) means nothing: it is computed from "
                "those weights." if loss.get("zero_rows") else "")
        out.append({
            "id": "weights_are_not_numbers", "severity": "warning",
            "message": ("; ".join(seen) + ". The model is destroyed from that step on: every weight an update from such a "
                        f"gradient touches becomes NaN, and nothing after it is training.{zero} A learning rate far too "
                        "high, or half precision overflowing, does this. Stop the run; no snapshot after that step is "
                        "usable."),
            "evidence": {"grad_norm": grad or None, "weights": w or None, "loss": loss or None}})
    if loss.get("not_a_number_rows"):
        out.append({
            "id": "loss_is_not_a_number", "severity": "warning",
            "message": (f"the logged loss is not a number (NaN or infinite) in {loss['not_a_number_rows']} of {loss['rows']} rows, "
                        f"first at step {loss['first_not_a_number_step']}{of}. Weights updated from such a loss are not usable, "
                        "and every later step is spent on them. A learning rate that is too high, half precision "
                        "overflowing, or a batch with no graded token does this; stop the run and keep nothing after "
                        "that step."),
            "evidence": loss})
    elif (loss.get("rows", 0) >= LOG_ROWS and loss["zero_rows"] / loss["rows"] >= HALF and "no_training_targets" not in fired
          and not any(f["id"] == "weights_are_not_numbers" for f in out)):
        out.append({
            "id": "loss_is_zero", "severity": "warning",
            "message": (f"the logged loss is exactly zero in {loss['zero_rows']} of {loss['rows']} rows, first at step "
                        f"{loss['first_zero_step']}{of}. A model does not predict text perfectly: a loss of exactly zero "
                        "means nothing is being graded (every label masked) or the loss is not reaching the log, and "
                        "either way these steps teach nothing."),
            "evidence": loss})
    if w.get("tensors") and w["last_step"] > w["first_step"] and w["changed_tensors"] == 0:
        zero_b = (" Every LoRA B matrix is still zero, so the adapter adds nothing: loaded again, the model will answer "
                  "exactly as its base does." if w.get("lora_b_all_zero") else "")
        out.append({
            "id": "weights_did_not_change", "severity": "warning",
            "message": (f"the trainable weights are the same at step {w['first_step']} and at step {w['last_step']}: {w['tensors']} "
                        f"tensors compared and none differs, so training has changed nothing so far.{zero_b} A learning rate "
                        "of zero, no training targets, or an optimizer that was not given these parameters does this."),
            "evidence": w})
    return out


def _length_limit(records: dict):
    """The length examples are cut to, from the training settings or the model, or None."""
    tr = records.get("training") or {}
    args, model = tr.get("arguments") or {}, tr.get("model") or {}
    limits = [v for v in (args.get("max_length"), args.get("max_seq_length"), model.get("max_seq_length"))
              if isinstance(v, int) and v > 0]
    return min(limits) if limits else None


def _setup_checks(records: dict, fired: set) -> List[dict]:
    """Rules over the model section of ``training.json`` and the dataset scan."""
    out = []
    model = (records.get("training") or {}).get("model") or {}
    added, tr = model.get("added_tokens") or {}, model.get("trainable") or {}
    learnt = [i for i in added.get("ids") or [] if i != added.get("pad_token_id")]   # an added pad token is never trained on
    if learnt and tr.get("embeddings") is False and tr.get("output_layer") in (False, None):
        out.append({
            "id": "added_tokens_not_trained", "severity": "warning",
            "message": (f"{len(learnt)} tokens were added to the tokenizer after the base model's own (ids "
                        f"{learnt[:8]}{'…' if len(learnt) > 8 else ''}), but neither the embedding layer nor the "
                        "output layer trains, so the model cannot learn to read or write them: their embedding rows stay "
                        "as they were initialised. Train those layers (PEFT modules_to_save, or trainable_token_indices) or "
                        "write the text without new tokens."),
            "evidence": {"added_tokens": added, "trainable": tr}})
    scan, limit = records.get("dataset_scan") or {}, _length_limit(records)
    tokens, scanned = scan.get("tokens") or {}, scan.get("scanned") or 0
    packed = ((records.get("training") or {}).get("arguments") or {}).get("packing") is True   # full bins, not cut rows
    all_end = scan.get("ends_with_eos") is not None and scan["ends_with_eos"] >= scanned        # nothing was cut off the end
    if (limit and scanned and tokens.get("max") == limit and "examples_cut_at_the_length_limit" not in fired
            and not packed and not all_end and (scan.get("rows_at_longest") or 0) / scanned >= CUT_SHARE):
        n = scan["rows_at_longest"]
        out.append({
            "id": "rows_cut_at_the_length_limit", "severity": "note",
            "message": (f"{n} of the {scanned} training rows scanned ({n / scanned:.0%}) are exactly {limit} tokens long, "
                        "the run's length limit, so they were most likely cut there: whatever followed (the end of the "
                        "answer, the end token) is not trained on those rows. Raise the limit or drop the long rows if that "
                        "matters."),
            "evidence": {"length_limit": limit, "rows_at_limit": n, "scanned": scanned, "tokens": tokens}})
    return out


def not_checked(records: dict) -> List[str]:
    """Why a rule could not be applied, in words, for the rules that stayed silent for lack of data."""
    fb = records.get("first_batch")
    model = (records.get("training") or {}).get("model")
    setup = (["added_tokens_not_trained: training.json has no model section (an older version)"]
             if "training" in records and not model else [])
    if model and "added_tokens" not in model:
        setup = ["added_tokens_not_trained: the base tokenizer was not in the local cache, so added tokens are not known"]
    moved, logged = records.get("weights_moved") or {}, records.get("logged") or {}
    if moved.get("not_compared"):
        setup = setup + [f"weights_did_not_change: {moved['not_compared']}"]
    if logged.get("rows", 0) >= LOG_ROWS and "learning_rate" not in logged:
        setup = setup + ["learning_rate_near_zero: the trainer's log has no learning rate"]
    if fb is None:
        return setup + ["no first-batch record (an older run, or batch=\"off\"): the first-batch rules could not be applied"]
    more = []
    if fb.get("usable_tokens") is None:
        more.append("no_training_targets, end_token_not_scored, answers_do_not_end_with_a_stop_token: the first-batch record "
                    "has no target counts (the model was called without labels, or the record is from an older version)")
    elif (fb.get("end") or {}).get("last_scored_not_stop") is None:
        more.append("answers_do_not_end_with_a_stop_token: the ids generation stops on, or the tokenizer, are not known")
    return setup + more + _prompt_not_checked(fb)


def _prompt_not_checked(fb: dict) -> List[str]:
    if fb.get("prompt_tokens") is None:
        return ["loss_scores_prompt: where the answer starts is not known (no chat template in the tokenizer and no "
                "answer_marker given to watch)"]
    if not fb.get("prompt_tokens"):
        return ["loss_scores_prompt: no example in the first batch contains the answer marker"]
    if fb.get("prompt_scored") is None:
        return ["loss_scores_prompt: the model was called without labels"]
    return []
