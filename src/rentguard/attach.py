"""Find rentals on the account that nobody is watching, and watch them.

Covers SkyPilot clusters (Lambda names them ``<cluster>-<hash>-head``) and
anything an agent rented by hand. A rental that cannot be watched, for example
because it would exceed the owner's limits, is reported loudly and notified:
an unwatched rental is exactly what this command exists to surface.
"""
from __future__ import annotations

import time

from . import config, start
from . import notify as notify_lib
from .notify import Notifier
from .providers import ProviderError

WATCHABLE = ("booting", "active", "unhealthy", "running")


def candidates(provider, name_prefix: str | None = None) -> list:
    rentals = []
    for r in provider.list():
        if r.terminated_at or r.state.lower() not in WATCHABLE:
            continue
        if name_prefix and not (r.name or "").startswith(name_prefix):
            continue
        rentals.append(r)
    return rentals


def once(provider, *, watch_args: list[str], name_prefix=None, dry_run=False, supervisor="auto",
         wait_seconds=30.0, notify=None, announced=None, log=print) -> list[dict]:
    """One pass. ``announced`` (a set the caller keeps between passes) makes a refusal that keeps
    repeating warn and notify once per rental and reason instead of on every pass."""
    rows = []
    cfg = config.load()
    notifier = None
    for r in candidates(provider, name_prefix):
        out = start.directory(provider.name, r.rental_id)
        if start.running(out):
            rows.append({"rental": r.rental_id, "name": r.name, "result": "already_watched", "directory": str(out)})
            continue
        if dry_run:
            rows.append({"rental": r.rental_id, "name": r.name, "result": "unwatched", "state": r.state})
            continue
        try:
            rec = start.start(provider, rental=r.rental_id, watch_args=watch_args, supervisor=supervisor,
                              wait_seconds=wait_seconds, notify=notify)
            rows.append({"rental": r.rental_id, "name": r.name, "result": "attached", **rec})
        except (start.LimitError, ProviderError, OSError) as exc:
            row = {"rental": r.rental_id, "name": r.name, "result": "UNWATCHED", "error": str(exc)}
            rows.append(row)
            if announced is not None:
                if (r.rental_id, str(exc)) in announced:
                    continue
                announced.add((r.rental_id, str(exc)))
            log(f"WARNING: {provider.name} {r.rental_id} ({r.name or '-'}) is running unwatched: {exc}")
            if notifier is None:
                home = config.home() / "attach"
                home.mkdir(parents=True, exist_ok=True)
                fallback = [notify_lib.DESKTOP] if notify_lib.desktop_available() else []
                notifier = Notifier(notify_lib.commands(cfg["notify"], notify) or fallback, home, provider.name, "attach", log)
            notifier.send("attach_refused", unwatched_rental=r.rental_id, name=r.name, state=r.state,
                          error=str(exc), message=f"rental {r.rental_id} is running without a watch: {exc}")
    if notifier is not None:
        notifier.drain()
    return rows


def loop(provider, *, every: float, log=print, **kwargs) -> int:
    announced: set = set()
    while True:
        try:
            for row in once(provider, log=log, announced=announced, **kwargs):
                if row["result"] in ("attached", "UNWATCHED"):
                    log(f"{row['result']}: {row['rental']} ({row.get('name') or '-'}) {row.get('error', '')}".rstrip())
        except ProviderError as exc:
            log(f"attach: provider listing failed: {exc}; retrying in {every:g} s")
        time.sleep(every)
