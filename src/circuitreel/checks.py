"""Input checks: rules over the records `watch` keeps, each stating what was seen and what follows from it.

``input_checks(records)`` takes what ``offline.read_training_records`` returns (the data-free summaries of
``training.json``, ``first_batch.json`` and ``dataset_scan.json``) and returns a list of findings,
``{"id", "message", "evidence"}``. ``circuitreel check RUN_DIR`` prints them; ``probe`` prints them and stores them
in ``run.json`` under ``run.input_checks``. They need no GPU and can be run as soon as training has started.

One rule so far.

``loss_scores_prompt``: the loss scores the prompt as well as the answer. Evidence for the consequence, from
docs/forgetting.md: Qwen3-0.6B, one extraction task, four seeds. With the prompt scored, the fine-tuned model
answered capital-city questions with cities from its training prompts (3% to 7% right, base model 63%) while task
accuracy was 98% to 99%; with the prompt masked and nothing else changed it kept 37% to 57%. One task and one model:
the rule states that scope.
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
                        "batch are scored, so the model is also trained to write prompts like these. In our tests (one "
                        "task, Qwen3-0.6B, four seeds) that overwrote what the base model knew: asked for a capital city "
                        "in a chat it answered with a city from its training prompts (3% to 7% right, base model 63%), "
                        "where the same run with the prompt masked kept 37% to 57% (docs/forgetting.md). Mask the prompt "
                        "(for example Unsloth's train_on_responses_only) unless this is intended."),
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
