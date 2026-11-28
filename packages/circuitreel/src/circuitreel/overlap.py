"""Is the held-out set held out? Rows of a probe or evaluation file that are also in the training data.

    circuitreel overlap train.jsonl probes.jsonl

A score on rows the model was trained on measures recall, and it fails in the direction of good news: nothing looks
wrong. Three public write-ups of this mistake found it by accident, weeks later, and in each the string comparison
people try first missed most of it, because the copies differed by whitespace, case or a few words.

Two counts, of held-out rows:

* ``exact``: the same text as a training row once case and runs of whitespace are ignored;
* ``near``: not exact, but sharing at least ``near`` (0.8) of its three-word runs with one training row (the Jaccard
  similarity of the two sets of runs). A row shorter than three words is compared as a whole.

What is compared is the text the model is given: ``prompt`` (or ``text``, ``question``, ``input``) of a row, or for a
chat row every turn before the last assistant turn. Answers are not compared. A paraphrase shares few three-word
runs and is not found; neither is a row whose facts are in the training data in other words. Zero found is
therefore not a statement that nothing leaked.
"""
from __future__ import annotations

import json
import re
from typing import Iterable, List, Optional

FORMAT = "circuitreel.overlap/1"
NEAR = 0.8
FIELDS = ("prompt", "text", "question", "input", "instruction")
WARN_SHARE = 0.05                  # a warning from this share of the held-out rows; below it, a note


def given_text(row) -> Optional[str]:
    """The text a row gives the model, or None when the row has none this module knows how to read."""
    if isinstance(row, str):
        return row
    if not isinstance(row, dict):
        return None
    turns = row.get("messages")
    if isinstance(turns, list) and turns:
        last = max((i for i, t in enumerate(turns) if isinstance(t, dict) and t.get("role") == "assistant"), default=len(turns))
        said = [str(t.get("content") or "") for t in turns[:last] if isinstance(t, dict)]
        return "\n".join(said) if said else None
    for name in FIELDS:
        if isinstance(row.get(name), str):
            return row[name]
    return None


def normal(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def runs_of(text: str, n: int = 3) -> frozenset:
    words = text.split(" ")
    if len(words) < n:
        return frozenset([text])
    return frozenset(" ".join(words[i:i + n]) for i in range(len(words) - n + 1))


def compare(train: Iterable, held: Iterable, near: float = NEAR, examples: int = 3) -> dict:
    """Count the held-out rows that are in the training rows, exactly or nearly. Rows are dicts as read from JSON
    lines, or strings. Memory is bounded by the held-out set: only three-word runs that occur in it are indexed."""
    held_texts = [t for t in (given_text(r) for r in held) if t]
    held_norm = [normal(t) for t in held_texts]
    held_runs = [runs_of(t) for t in held_norm]
    wanted = set().union(*held_runs) if held_runs else set()
    exact_of, index, sizes, kept, n_train, unread = {}, {}, [], [], 0, 0
    for row in train:
        text = given_text(row)
        if not text:
            unread += 1
            continue
        n_train += 1
        t = normal(text)
        exact_of.setdefault(t, text)
        mine = runs_of(t)
        shared = mine & wanted
        if shared:
            at = len(sizes)
            sizes.append(len(mine))
            kept.append(text)
            for run in shared:
                index.setdefault(run, []).append(at)
    exact, nearly, shown = 0, 0, []
    for text, t, mine in zip(held_texts, held_norm, held_runs):
        if t in exact_of:
            exact += 1
            if len(shown) < examples:
                shown.append({"held_out": text[:200], "training": exact_of[t][:200], "similarity": 1.0})
            continue
        counts = {}
        for run in mine:
            for at in index.get(run, ()):
                counts[at] = counts.get(at, 0) + 1
        best, best_at = 0.0, None
        for at, inter in counts.items():
            sim = inter / (len(mine) + sizes[at] - inter)
            if sim > best:
                best, best_at = sim, at
        if best >= near:
            nearly += 1
            if len(shown) < examples:
                shown.append({"held_out": text[:200], "training": kept[best_at][:200], "similarity": round(best, 3)})
    return {"format": FORMAT, "held_out_rows": len(held_texts), "training_rows": n_train, "exact": exact, "near": nearly,
            "near_threshold": near, "rows_without_text": unread, "examples": shown}


def finding(result: dict, what: str = "probe") -> Optional[dict]:
    """The overlap as a finding in the shape of ``checks.input_checks``, or None when none was found."""
    both, n = result["exact"] + result["near"], result["held_out_rows"]
    if not both or not n:
        return None
    return {"id": "held_out_rows_in_training_data", "severity": "warning" if both / n >= WARN_SHARE else "note",
            "message": (f"{both} of the {n} {what} rows are also in the training data ({result['exact']} with the same text "
                        f"once case and spacing are ignored, {result['near']} sharing at least {result['near_threshold']:.0%} of "
                        "their three-word runs with one training row). A score on those rows measures what the model "
                        "was shown, not what it learned to do, so the score will read higher than it should. Take them "
                        "out of one file or the other. Paraphrases are not found by this comparison."),
            "evidence": {k: result[k] for k in ("held_out_rows", "training_rows", "exact", "near", "examples")}}


def read(path) -> List:
    """JSON lines, one row each; a line that is not JSON is kept as its text."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                rows.append(line)
    return rows


def text(result: dict) -> str:
    both = result["exact"] + result["near"]
    lines = [f"{both} of {result['held_out_rows']} held-out rows are also among the {result['training_rows']} training rows "
             f"({result['exact']} exact, {result['near']} near)"]
    for e in result["examples"]:
        lines += [f"  similarity {e['similarity']}:", "    held out: " + repr(e["held_out"]), "    training: " + repr(e["training"])]
    if result["rows_without_text"]:
        lines.append(f"{result['rows_without_text']} training rows had no text this command knows how to read "
                     f"(it reads {', '.join(FIELDS)}, or messages)")
    if not both:
        lines.append("none found. Paraphrases are not found by this comparison, so this is not a statement that nothing leaked.")
    return "\n".join(lines)
