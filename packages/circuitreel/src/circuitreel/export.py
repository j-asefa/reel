"""Render a run record into self-contained, offline HTML: the read-only training
dashboard (default) or the interactive replay."""
from __future__ import annotations

import json
from importlib import resources
from pathlib import Path
from typing import Optional

from .format import upgrade_run, validate_run


def _asset(name: str) -> str:
    return resources.files("circuitreel").joinpath("viewer", name).read_text(encoding="utf-8")


def _embed(run) -> str:
    data = json.dumps(run, separators=(",", ":"))
    # keep the embedded JSON from terminating the <script> element
    return data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _fill(template: str, css: str, js: str, run: dict, title: str, live: bool = False, stats=None) -> str:
    parts = {"{{TITLE}}": title.replace("<", "&lt;"), "/*{{CSS}}*/": _asset(css), "{{LIVE}}": "1" if live else "0",
             "{{DATA}}": _embed(run), "{{STATS}}": _embed(stats), "/*{{JS}}*/": _asset(js)}
    html = _asset(template)
    for k in ("{{TITLE}}", "/*{{CSS}}*/", "{{LIVE}}", "{{DATA}}", "{{STATS}}", "/*{{JS}}*/"):   # data before code
        html = html.replace(k, parts[k], 1) if k in html else html
    return html


def render_html(run: dict, stats: Optional[dict] = None) -> str:
    """Interactive replay (scrub steps, pick prompt/head, toggle ablation). ``stats``:
    ``circuitreel.stats.replay_stats(run)``, computed when not given; the replay shows each
    effect's verdict across all probe prompts beside the selected prompt's value."""
    validate_run(run)
    run = upgrade_run(run)
    if run["probe"].get("measurement") == "answers_only":
        return render_dashboard(run)
    if stats is None:
        from .stats import replay_stats
        stats = replay_stats(run)
    return _fill("template.html", "viewer.css", "viewer.js", run, f"circuitreel · {run['run'].get('name', run['run']['id'])}",
                 stats=stats)


def render_dashboard(run: dict, live: bool = False, stats: Optional[dict] = None) -> str:
    """Read-only monitoring dashboard: every prompt and head at once, no controls.
    With ``live=True`` the page re-reads ``run.json`` (and ``stats.json``) next to it while
    training runs. ``stats``: ``circuitreel.stats.dashboard_stats(run)``, computed when not
    given; it decides which intervention cells are coloured."""
    validate_run(run)
    run = upgrade_run(run)
    if stats is None:
        from .stats import dashboard_stats
        stats = dashboard_stats(run)
    from .answers import answer_summary
    run = {**run, "answer_summary": answer_summary(run)}
    return _fill("dashboard.html", "dashboard.css", "dashboard.js", run,
                 f"circuitreel monitor · {run['run'].get('name', run['run']['id'])}", live=live, stats=stats)


def write_html(run: dict, path) -> Path:
    return _write(path, render_html(run))


def write_dashboard(run: dict, path) -> Path:
    return _write(path, render_dashboard(run))


def _write(path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
