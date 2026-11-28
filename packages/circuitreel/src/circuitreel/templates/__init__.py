"""Training scripts circuitreel ships, each recorded with ``circuitreel.watch``.

    python -m circuitreel.templates.lora --model ... --data train.jsonl --steps 200

A template is a plain script: copy it and change it, or run it as it is. ``available()`` gives the path of each,
for a caller that starts one as a job or uploads it to another machine.
"""
from __future__ import annotations

from pathlib import Path


def sample() -> dict:
    """A small data set to try a template on before using your own: 108 one-line film reviews labelled positive or
    negative, as ``{"prompt", "answer"}`` pairs, and 20 held-out ones as probes. ``{"data": path, "probes": path}``."""
    here = Path(__file__).parent / "sample"
    return {"data": here / "reviews.jsonl", "probes": here / "reviews-probes.jsonl"}


def available() -> dict:
    """``{name: path}`` of every template. ``rows`` is not one: it is how the templates read their data."""
    return {p.stem: p for p in sorted(Path(__file__).parent.glob("*.py")) if p.stem not in ("__init__", "rows")}
