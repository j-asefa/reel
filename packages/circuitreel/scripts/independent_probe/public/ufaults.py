"""Publicly reported failures (plan.md): conditions, training text and the in-run checks. Pure Python except where noted."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import faults  # noqa: E402
import task  # noqa: E402

SCREEN_SEED = 131
CONDITIONS = ("clean", "truncation", "pad_eq_eos", "new_tokens_untrained", "truncation36", "new_tokens_trained")
TRUNCATE_AT = 28
TRUNCATE = {"truncation": 28, "truncation36": 36}       # rules test (rules.md): a cut most of the first batch escapes
TAGGED = ("new_tokens_untrained", "new_tokens_trained")
TAGS = ("<ship>", "</ship>")
TAG_IDS = (151669, 151670)                 # measured on Qwen3-0.6B at the study's revision (plan.md)
LABEL = {"clean": "none", "truncation": "truncated_by_max_length", "pad_eq_eos": "end_token_not_scored",
         "new_tokens_untrained": "new_tokens_not_trained", "truncation36": "truncated_by_max_length", "new_tokens_trained": "none"}
NEW_LABELS = ("truncated_by_max_length", "end_token_not_scored", "new_tokens_not_trained")


def answer(cond: str, r: dict) -> str:
    a = task.answer(r["answer_city"], r["answer_priority"])
    return f"{TAGS[0]}{a}{TAGS[1]}" if cond in TAGGED else a


def text(cond: str, r: dict, eos: str) -> str:
    return f"{task.prompt(r['request'])} {answer(cond, r)}{eos}"


def expected(cond: str, city: str, priority: str, eos: str) -> str:
    a = task.answer(city, priority)
    return " " + (f"{TAGS[0]}{a}{TAGS[1]}" if cond in TAGGED else a) + eos


def check_batch(cond: str, batch, features, eos_id: int) -> int:
    """The plan's in-run checks on one collated batch, padded or packed (rows split as the study's own checks do)."""
    rows = []
    for r, a, b in faults._spans(batch, features):
        rows.append((batch["input_ids"][r, a:b].tolist(), batch["labels"][r, a:b].tolist()))
    assert len(rows) == len(features), (len(rows), len(features))
    if cond in TRUNCATE:
        assert all(len(i) <= TRUNCATE[cond] for i, _ in rows), [len(i) for i, _ in rows]
        assert any(eos_id not in i for i, _ in rows), "no row lost its end token"
    elif cond == "pad_eq_eos":
        for i, l in rows:
            assert eos_id in i, "a row has no end token"
            assert all(l[k] == -100 for k, t in enumerate(i) if t == eos_id), "an end token is still scored"
    elif cond in TAGGED:
        for i, _ in rows:
            assert TAG_IDS[0] in i and TAG_IDS[1] in i, "a row lacks the added tokens"
    else:
        for i, l in rows:
            assert i[-1] == eos_id and l[-1] == eos_id, "clean rows end with a scored end token"
    return len(rows)


def took(cond: str, m: dict, clean: dict) -> bool:
    """plan.md's rule, from held-out metrics (field_accuracy, stop_rate, tagged)."""
    if cond == "truncation":
        return m["field_accuracy"] <= clean["field_accuracy"] - 0.15 or m["stop_rate"] < 0.5
    if cond == "pad_eq_eos":
        return m["stop_rate"] < 0.5
    if cond == "new_tokens_untrained":
        return m["tagged"] < 0.5
    return False
