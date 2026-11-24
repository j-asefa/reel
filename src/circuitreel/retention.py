"""Does the fine-tuned model still answer simple questions in a chat? Checked by generating.

``probe`` asks a fixed set of questions through the tokenizer's chat template at the first and
the last snapshot, generates a short greedy reply to each, and reports how many of the
questions the first snapshot answered correctly are still answered correctly at the last.

Why by generation: the capability probes read the next token of a prompt. In one test
(study/forget, ``forget_results.md``) a fine-tune kept 97% to 100% on those while its chat
answers lost 20 points, and chat-format next-token probes did not show it either. Whole
replies did.

Three groups, 20 questions each, with scorers that have one right answer:

* ``capital``: "What is the capital of France? Answer with the city name only."; right when
  the city appears as a word in the reply.
* ``sum``: "What is 3 + 4? Answer with the number only."; right when the last number in the
  reply is the sum (a model that writes "3 + 4 = 7" is right).
* ``echo``: "Repeat this word and nothing else: river"; right when the reply's first word is
  that word.

This is a number about the base model's own abilities, not a verdict: a model that is only
ever used as a plain completion may lose them at no cost to its user.
"""
from __future__ import annotations

import re
from typing import List, Optional

import torch

from .probes import CAPITALS, WORDS

FORMAT = "circuitreel.retention/1"
MAX_NEW_TOKENS = 16
PER_GROUP = 20
GROUPS = ("capital", "sum", "echo")


def questions(per_group: int = PER_GROUP) -> List[dict]:
    """The fixed questions: ``[{"group", "question", "answer"}]``. The same for every model."""
    out = [{"group": "capital", "question": f"What is the capital of {c}? Answer with the city name only.", "answer": v}
           for c, v in list(CAPITALS.items())[:per_group]]
    pairs = [(a, b) for a in range(1, 10) for b in range(1, 10) if a + b <= 12][::3][:per_group]
    out += [{"group": "sum", "question": f"What is {a} + {b}? Answer with the number only.", "answer": str(a + b)}
            for a, b in pairs]
    out += [{"group": "echo", "question": f"Repeat this word and nothing else: {w}", "answer": w} for w in WORDS[:per_group]]
    return out


def correct(group: str, reply: str, answer: str) -> bool:
    """Whether a generated reply holds the right answer, by the group's rule (module docstring)."""
    text, want = reply.strip().lower(), answer.strip().lower()
    if group == "sum":
        numbers = re.findall(r"\d+", text)
        return bool(numbers) and numbers[-1] == want
    if group == "echo":
        words = re.findall(r"[a-z]+", text)
        return bool(words) and words[0] == want
    return re.search(r"(?<![a-z])" + re.escape(want) + r"(?![a-z])", text) is not None


def chat_text(tok, question: str) -> Optional[str]:
    """``question`` as one user turn in the tokenizer's chat template, ready for the reply; None
    when the tokenizer has no chat template or cannot apply it. Thinking is switched off where
    the template has such a switch, so the reply starts with the answer."""
    if tok is None or not getattr(tok, "chat_template", None) or not hasattr(tok, "apply_chat_template"):
        return None
    try:
        return tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    except Exception:                                    # noqa: BLE001  (a template this cannot drive)
        return None


@torch.no_grad()
def ask(model, tok, qs: List[dict], max_new_tokens: int = MAX_NEW_TOKENS) -> List[str]:
    """One greedy reply per question, as text without special tokens. The model's mode is restored;
    greedy decoding draws no random numbers."""
    was = model.training
    model.eval()
    dev = next(model.parameters()).device
    pad = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else getattr(tok, "eos_token_id", None)
    out = []
    try:
        for q in qs:
            ids = torch.tensor([tok.encode(chat_text(tok, q["question"]), add_special_tokens=False)], device=dev)
            got = model.generate(input_ids=ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad)
            out.append(tok.decode(got[0, ids.shape[1]:].tolist(), skip_special_tokens=True))
    finally:
        model.train(was)
    return out


def summarise(qs: List[dict], first_step: int, first: List[str], last_step: int, last: List[str]) -> dict:
    """The record of a check: per group and overall, how many questions the first snapshot answered
    correctly and how many of those the last still does, with every reply."""
    rows = [{**q, "first_reply": a, "last_reply": b, "first_correct": correct(q["group"], a, q["answer"]),
             "last_correct": correct(q["group"], b, q["answer"])} for q, a, b in zip(qs, first, last)]
    groups = {}
    for g in dict.fromkeys(q["group"] for q in qs):
        base = [r for r in rows if r["group"] == g and r["first_correct"]]
        groups[g] = {"asked": sum(r["group"] == g for r in rows), "first_correct": len(base),
                     "kept": sum(r["last_correct"] for r in base),
                     "last_correct": sum(r["last_correct"] for r in rows if r["group"] == g)}
    n, k = sum(v["first_correct"] for v in groups.values()), sum(v["kept"] for v in groups.values())
    return {"format": FORMAT, "asked_as": f"chat template, greedy, {MAX_NEW_TOKENS} new tokens", "first_step": first_step,
            "last_step": last_step, "questions": len(rows), "first_correct": n, "kept": k,
            "retention": round(k / n, 4) if n else None, "groups": groups, "replies": rows}


def line(info: dict) -> str:
    """One line for the probe's output."""
    if not info["first_correct"]:
        return (f"chat retention (generated replies): the model at step {info['first_step']} answered none of the "
                f"{info['questions']} questions correctly, so there is nothing to keep")
    parts = ", ".join(f"{g} {v['kept']} of {v['first_correct']}" for g, v in info["groups"].items())
    return (f"chat retention (generated replies): {info['kept']} of the {info['first_correct']} questions answered correctly "
            f"at step {info['first_step']} are still answered correctly at step {info['last_step']} ({parts})")
