"""Does the model stop? Checked by generating to a real limit.

``circuitreel check`` predicts from the training batch that a model will not stop; the stop probes read the end
token's probability after a supplied answer; the chat retention check generates 16 tokens. None of them shows a
reply that runs on. This one generates up to 512 new tokens at the first and the last snapshot and says how each
reply finished:

* ``ended``: a stop token was generated (the ids ``generate`` stops on, ``offline.stop_token_ids``).
* ``repeating``: no stop token, and the end of the reply is one token sequence repeated exactly at least three
  times over at least 24 tokens (``period`` is the length of that sequence).
* ``ran_on``: no stop token and no such repeat.

Two sets of prompts:

* ``chat``: 12 of the retention questions through the tokenizer's chat template as the model ships it. Thinking
  is not switched off, because a small reasoning model can loop inside its thinking.
* ``task``: the prompt part of up to 8 examples of the recorded first training batch, cut where the answer
  starts. This is where a fine-tune that never learned to stop shows. It needs ``first_batch.json`` with token
  ids (``watch(batch="full")``) and an answer start (a chat template, or ``answer_marker=`` given to ``watch``).

Decoding is greedy, which repeats more readily than sampling: read the last snapshot against the first. For the
task set the first snapshot is the base model continuing a prompt it was never trained on, so only the last says
much. These are counts, not a verdict.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Optional

import torch

from . import retention as R

FORMAT = "circuitreel.stopping/1"
MAX_NEW_TOKENS = 512
CHAT_PER_GROUP = 4
TASK_PROMPTS = 8
MIN_REPEATS, MIN_SPAN, MAX_PERIOD = 3, 24, 160
REPLY_CHARS = 400
FILE = "stopping.json"


def period(ids: List[int], min_repeats: int = MIN_REPEATS, min_span: int = MIN_SPAN, max_period: int = MAX_PERIOD) -> Optional[int]:
    """The shortest ``p`` for which the end of ``ids`` is a sequence of ``p`` tokens repeated exactly at least
    ``min_repeats`` times and over at least ``min_span`` tokens; None when there is none."""
    n = len(ids)
    for p in range(1, max_period + 1):
        span = max(min_repeats * p, min_span)
        if span > n:                                     # the span only grows with p
            return None
        if all(ids[i] == ids[i - p] for i in range(n - span + p, n)):
            return p
    return None


def chat_prompts(tok, per_group: int = CHAT_PER_GROUP, thinking: Optional[bool] = None) -> List[dict]:
    """``[{"group", "question", "ids"}]``: the first ``per_group`` retention questions of each group in the chat
    template's default form; empty when the tokenizer has no usable chat template. ``thinking`` True or False
    sets the template's thinking switch instead of leaving its default (``probe`` leaves it)."""
    kw = {} if thinking is None else {"enable_thinking": thinking}
    if tok is None or not getattr(tok, "chat_template", None) or not hasattr(tok, "apply_chat_template"):
        return []
    out = []
    for q in R.questions(per_group):
        try:
            text = tok.apply_chat_template([{"role": "user", "content": q["question"]}], tokenize=False, add_generation_prompt=True, **kw)
            out.append({"group": q["group"], "question": q["question"], "ids": list(tok.encode(text, add_special_tokens=False))})
        except Exception:                                # noqa: BLE001  (a template this cannot drive)
            return []
    return out


def task_prompts(first_batch: Optional[dict], limit: int = TASK_PROMPTS):
    """``(prompts, why)`` from a first-batch record: ``[{"example", "ids"}]`` holding each example's tokens before
    its answer, or an empty list and the reason there are none."""
    if not first_batch:
        return [], "no first-batch record (it is written by circuitreel.watch)"
    rows = first_batch.get("examples") or []
    if not any("input_ids" in r for r in rows):
        return [], 'the first-batch record holds no token ids (watch was given batch="counts" or "off")'
    out, seen = [], set()
    for i, r in enumerate(rows):
        start, ids = r.get("answer_start"), r.get("input_ids")
        if not ids or not start or start > len(ids):
            continue
        ids = [int(t) for t in ids[:start]]
        if tuple(ids) not in seen:
            seen.add(tuple(ids))
            out.append({"example": i, "ids": ids})
    if not out:
        return [], ("the record does not say where answers start (no chat template; give watch answer_marker=, "
                    'for example "JSON:")')
    return out[:limit], None


@torch.no_grad()
def generate(model, prompts: List[List[int]], stop_ids: List[int], pad_id: int, max_new_tokens: int = MAX_NEW_TOKENS) -> List[dict]:
    """One greedy reply per prompt: ``[{"ids", "ended"}]``, the new tokens before the first stop token and
    whether one came. The prompts go as one left-padded batch; if the model refuses a batch they go one at a
    time. The model's mode is restored."""
    if not prompts:
        return []
    was = model.training
    model.eval()
    dev = next(model.parameters()).device
    stop = set(int(i) for i in stop_ids)

    def run(group: List[List[int]]) -> List[List[int]]:
        width = max(len(p) for p in group)
        ids = torch.full((len(group), width), int(pad_id), dtype=torch.long)
        mask = torch.zeros((len(group), width), dtype=torch.long)
        for i, p in enumerate(group):
            ids[i, width - len(p):] = torch.tensor(p, dtype=torch.long)
            mask[i, width - len(p):] = 1
        got = model.generate(input_ids=ids.to(dev), attention_mask=mask.to(dev), max_new_tokens=max_new_tokens,
                             do_sample=False, pad_token_id=int(pad_id))
        return [row[width:].tolist() for row in got]
    try:
        try:
            new = run(prompts)
        except Exception:                                # noqa: BLE001  (a model that cannot generate a padded batch)
            new = [run([p])[0] for p in prompts]
    finally:
        model.train(was)
    out = []
    for row in new:
        at = next((i for i, t in enumerate(row) if t in stop), None)
        out.append({"ids": row if at is None else row[:at], "ended": at is not None})
    return out


def _reply(tok, got: dict) -> dict:
    """What is kept of one reply: its outcome, its length, the repeat's period and its text, cut in the middle."""
    p = None if got["ended"] else period(got["ids"])
    try:
        text = tok.decode(got["ids"], skip_special_tokens=False)
    except Exception:                                    # noqa: BLE001
        text = ""
    if len(text) > 2 * REPLY_CHARS:
        text = text[:REPLY_CHARS] + f" [... {len(text) - 2 * REPLY_CHARS} characters ...] " + text[-REPLY_CHARS:]
    return {"outcome": "ended" if got["ended"] else ("repeating" if p else "ran_on"), "new_tokens": len(got["ids"]),
            "period": p, "text": text}


def _counts(replies: List[dict]) -> dict:
    return {k: sum(r["outcome"] == k for r in replies) for k in ("ended", "repeating", "ran_on")}


def measure(model, tok, stops: Optional[dict], first_batch: Optional[dict], load, first_step: int, last_step: int,
            max_new_tokens: Optional[int] = None) -> Optional[dict]:
    """The record of a check. ``load(step)`` puts a snapshot's weights into ``model``; ``stops`` is
    ``offline.stop_token_ids``' answer. None when nothing says which tokens stop generation."""
    if not stops or not stops.get("ids"):
        return None
    max_new_tokens = MAX_NEW_TOKENS if max_new_tokens is None else max_new_tokens
    t0 = time.time()
    pad = getattr(tok, "pad_token_id", None)
    pad = stops["ids"][0] if pad is None else pad
    chat = chat_prompts(tok)
    task, why = task_prompts(first_batch)
    sets = {"chat": {"asked": len(chat), "prompts": [{"group": c["group"], "question": c["question"]} for c in chat]},
            "task": {"asked": len(task), "prompts": [{"example": t["example"], "prompt_tokens": len(t["ids"])} for t in task]}}
    if not chat:
        sets["chat"]["why"] = "the tokenizer has no chat template"
    if why:
        sets["task"]["why"] = why
    for when, step in (("first", first_step), ("last", last_step)):
        load(step)
        for name, prompts in (("chat", chat), ("task", task)):
            if prompts:
                replies = [_reply(tok, g) for g in generate(model, [p["ids"] for p in prompts], stops["ids"], pad, max_new_tokens)]
                sets[name][when] = {**_counts(replies), "replies": replies}
    return {"format": FORMAT, "asked_as": f"greedy, up to {max_new_tokens} new tokens; chat questions through the chat template "
                                          "as shipped (thinking not switched off)",
            "stop_token_ids": stops["ids"], "stop_source": stops.get("source"), "first_step": first_step, "last_step": last_step,
            "seconds": round(time.time() - t0, 1), "sets": sets}


def public(info: dict) -> dict:
    """The record without any reply to a task prompt: those continue training prompts, and ``run.json`` is
    embedded in the dashboard. Chat replies stay."""
    out = {k: v for k, v in info.items() if k != "sets"}
    out["sets"] = {}
    for name, s in info["sets"].items():
        out["sets"][name] = {k: ({kk: vv for kk, vv in v.items() if kk != "replies"} if name == "task" and isinstance(v, dict) else v)
                             for k, v in s.items()}
    return out


def counts(info: dict) -> dict:
    """The record with no replies at all, for ``answers.json``."""
    out = public(info)
    for s in out["sets"].values():
        for when in ("first", "last"):
            if isinstance(s.get(when), dict):
                s[when] = {k: v for k, v in s[when].items() if k != "replies"}
        s.pop("prompts", None)
    return out


def write(info: dict, spool) -> Optional[Path]:
    """The whole record, with the task replies, next to the first-batch record it was made from. Never raises."""
    try:
        path = Path(spool) / FILE
        path.write_text(json.dumps(info, indent=1) + "\n")
        return path
    except OSError:
        return None


def line(info: dict) -> str:
    """One line for the probe's output."""
    names = {"chat": "chat questions", "task": "task prompts"}
    parts = []
    for name in ("task", "chat"):
        s = info["sets"][name]
        if not s["asked"]:
            parts.append(f"{names[name]} not checked ({s.get('why', 'none')})")
            continue
        last, first, n = s["last"], s["first"], s["asked"]
        how = ""
        if last["ended"] < n:
            bits = ([f"{last['repeating']} repeat themselves"] if last["repeating"] else []) + \
                   ([f"{last['ran_on']} ran to the limit"] if last["ran_on"] else [])
            how = ": " + ", ".join(bits)
        parts.append(f"{names[name]} {last['ended']} of {n} ended at step {info['last_step']}{how} "
                     f"(step {info['first_step']}: {first['ended']} of {n})")
    return f"stopping (generated replies, {info['asked_as'].split(';')[0]}): " + "; ".join(parts)
