"""Input checks: rules over the records `watch` keeps, each stating what was seen and what follows from it.

``input_checks(records)`` takes what ``offline.read_training_records`` returns (the data-free summaries of
``training.json``, ``first_batch.json`` and ``dataset_scan.json``) and returns a list of findings,
``{"id", "message", "evidence"}``. ``circuitreel check RUN_DIR`` prints them; ``probe`` prints them and stores them
in ``run.json`` under ``run.input_checks``. They need no GPU and can be run as soon as training has started.

One rule so far.

``loss_scores_prompt``: the loss scores the prompt as well as the answer. Evidence and scope are in
docs/forgetting.md: with 600 steps on about 4,000 examples, Qwen3-0.6B (four seeds), Llama-3.2-1B and Qwen3-4B lost
base-model abilities, most on a task whose prompts contain facts to recite; on SST-2 the loss was small or absent.
Four public recipes were run as published: the three that score the prompt trigger the rule, and at their short
published lengths showed little or no loss. The rule therefore describes a risk that grows with training, not a fault.
"""
from __future__ import annotations

from typing import List

PROMPT_SCORED_SHARE = 0.5          # warn when at least this share of the prompt tokens is scored
RULES = ("loss_scores_prompt",)


def input_checks(records: dict) -> List[dict]:
    """Findings for a run's records (see the module docstring). An empty list means no rule fired, which is not a
    statement that the inputs are right: a rule is silent when the record lacks what it needs."""
    out = []
    fb = records.get("first_batch") or {}
    prompt, scored = fb.get("prompt_tokens"), fb.get("prompt_scored")
    if prompt and scored is not None and scored / prompt >= PROMPT_SCORED_SHARE:
        out.append({
            "id": "loss_scores_prompt",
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
    return out


def not_checked(records: dict) -> List[str]:
    """Why a rule could not be applied, in words, for the rules that stayed silent for lack of data."""
    fb = records.get("first_batch")
    if fb is None:
        return ["loss_scores_prompt: no first-batch record (an older run, or batch=\"off\")"]
    if fb.get("prompt_tokens") is None:
        return ["loss_scores_prompt: where the answer starts is not known (no chat template in the tokenizer and no "
                "answer_marker given to watch)"]
    if not fb.get("prompt_tokens"):
        return ["loss_scores_prompt: no example in the first batch contains the answer marker"]
    if fb.get("prompt_scored") is None:
        return ["loss_scores_prompt: the model was called without labels"]
    return []
