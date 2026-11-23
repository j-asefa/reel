"""Owner-set defaults and ceilings for watches that agents start.

``~/.config/rentguard/config.json`` (or ``$RENTGUARD_CONFIG``)::

    {
      "limits": {
        "default_budget_usd": 10, "default_max_minutes": 120,
        "max_budget_usd": 25, "max_minutes": 480,
        "total_budget_usd": 60, "max_rentals": 4
      },
      "notify": ["desktop", "my-phone-alert"],
      "sky": {"idle_minutes": 10}
    }

Every key is optional. Watches live under ``$RENTGUARD_HOME/watches``
(default ``~/.local/state/rentguard``). No credentials belong in this file.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

LIMIT_KEYS = ("default_budget_usd", "default_max_minutes", "max_budget_usd", "max_minutes",
              "total_budget_usd", "max_rentals")


def home() -> Path:
    return Path(os.environ.get("RENTGUARD_HOME") or "~/.local/state/rentguard").expanduser()


def watches_dir() -> Path:
    return home() / "watches"


def path() -> Path:
    return Path(os.environ.get("RENTGUARD_CONFIG") or "~/.config/rentguard/config.json").expanduser()


def load() -> dict:
    """Read and validate the config; a broken file is an error, never ignored."""
    p = path()
    if not p.exists():
        return {"limits": {}, "notify": None, "sky": {}}
    try:
        data = json.loads(p.read_text())
    except ValueError as exc:
        raise ValueError(f"{p}: not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{p}: expected a JSON object")
    unknown = set(data) - {"limits", "notify", "sky"}
    if unknown:
        raise ValueError(f"{p}: unknown keys {sorted(unknown)}")
    limits = data.get("limits") or {}
    if not isinstance(limits, dict) or set(limits) - set(LIMIT_KEYS):
        raise ValueError(f"{p}: limits accepts only {', '.join(LIMIT_KEYS)}")
    for key, value in limits.items():
        if value is None:
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{p}: limits.{key} must be a positive number")
        if key == "max_rentals" and type(value) is not int:
            raise ValueError(f"{p}: limits.max_rentals must be a whole number")
    notify = data.get("notify")
    items = [notify] if isinstance(notify, str) else notify
    if notify is not None and (not isinstance(items, list) or not items
                               or not all(isinstance(c, str) and c.strip() for c in items)):
        raise ValueError(f"{p}: notify must be a command string or a list of them")
    sky = data.get("sky") or {}
    if not isinstance(sky, dict) or set(sky) - {"idle_minutes"}:
        raise ValueError(f"{p}: sky accepts only idle_minutes")
    idle = sky.get("idle_minutes")
    if idle is not None and (type(idle) is not int or idle <= 0):
        raise ValueError(f"{p}: sky.idle_minutes must be a positive whole number")
    return {"limits": {k: v for k, v in limits.items() if v is not None}, "notify": notify, "sky": sky}
