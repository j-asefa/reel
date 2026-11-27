"""Training scripts circuitreel ships, each recorded with ``circuitreel.watch``.

    python -m circuitreel.templates.lora --model ... --data train.jsonl --steps 200

A template is a plain script: copy it and change it, or run it as it is. ``available()`` gives the path of each,
for a caller that starts one as a job or uploads it to another machine.
"""
from __future__ import annotations

from pathlib import Path


def available() -> dict:
    """``{name: path}`` of every template."""
    return {p.stem: p for p in sorted(Path(__file__).parent.glob("*.py")) if p.stem != "__init__"}
