"""How the templates read training data, in one place, so that a check made before training lays the data out
exactly as the training run will.

Two shapes of JSON lines: ``{"prompt", "answer"}`` pairs, used as they are written, and ``{"messages": [...]}``
conversations ending with an assistant turn, laid out with the model's own chat template. Either way the loss
grades the answer and the token that ends it, and nothing of the prompt.
"""
from __future__ import annotations

import json


class RowError(ValueError):
    """A row of the data cannot be used, with why."""


def read(path) -> list:
    rows = []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except ValueError as e:
                raise RowError(f"line {n} of {path} is not JSON ({e}); the data is one JSON object per line") from e
    if not rows:
        raise RowError(f"{path} has no rows")
    return rows


def shape_of(rows: list, given: str = "auto") -> str:
    if given != "auto":
        return given
    return "chat" if isinstance(rows[0], dict) and "messages" in rows[0] else "pairs"


def encode(row: dict, tok, shape: str) -> dict:
    """``{"input_ids", "labels"}`` for one row: labels are -100 over the prompt and the answer's ids over the answer."""
    if shape == "pairs":
        if not isinstance(row, dict) or "prompt" not in row or "answer" not in row:
            raise RowError('a pairs row needs "prompt" and "answer"; for conversations use {"messages": [...]}')
        p = tok(str(row["prompt"]))["input_ids"]
        ans = tok(str(row["answer"]), add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        return {"input_ids": p + ans, "labels": [-100] * len(p) + ans}
    turns = (row.get("messages") if isinstance(row, dict) else None) or []
    if not turns or turns[-1].get("role") != "assistant":
        raise RowError('a chat row needs "messages" ending with an assistant turn: that turn is the answer')
    if not getattr(tok, "chat_template", None):
        raise RowError("this model's tokenizer has no chat template, so chat rows cannot be laid out for it; use pairs "
                       "rows, or a model with a chat template")
    prompt = tok.apply_chat_template(turns[:-1], tokenize=False, add_generation_prompt=True)
    whole = tok.apply_chat_template(turns, tokenize=False)
    # The answer is what the template adds after the prompt, up to and including the token that ends the turn.
    # Whitespace the template puts after that token is left out, so the last graded token is the one that stops.
    answer = whole[len(prompt):].rstrip() if whole.startswith(prompt) else str(turns[-1]["content"]) + (tok.eos_token or "")
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    ans = tok(answer, add_special_tokens=False)["input_ids"]
    return {"input_ids": p + ans, "labels": [-100] * len(p) + ans}


def collate(batch: list, pad_id: int) -> dict:
    import torch
    n = max(len(r["input_ids"]) for r in batch)
    pad = lambda xs, v: xs + [v] * (n - len(xs))                 # noqa: E731
    return {"input_ids": torch.tensor([pad(r["input_ids"], pad_id) for r in batch]),
            "labels": torch.tensor([pad(r["labels"], -100) for r in batch]),
            "attention_mask": torch.tensor([pad([1] * len(r["input_ids"]), 0) for r in batch])}
