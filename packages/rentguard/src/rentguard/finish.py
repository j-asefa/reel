"""Collect completed jobs, verify durable artifacts, then end one rental.

Completion markers are a caller contract: every planned job writes its unique
marker only after its final output is closed, and no more work is queued.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from . import inventory
from .providers import ProviderError
from .state import save_json
from .streams import now, safe_logger, ssh_argv

ENDED = ("terminated", "preempted")
# Lambda kept instances in "terminating" for 3.6 to 19 minutes (two runs, 11 instances), and 120 s
# gave exit 3 on most. 25 minutes covers the slowest seen with about 30% margin. It only bounds
# how long finish reads the provider's state; the termination request is sent once, before the
# wait. A real failure still ends in exit 3, later, and a rerun reads state without resending.
CONFIRM_SECONDS = 1500.0


@dataclass
class Config:
    rental_id: str
    out: Path
    source: str
    required: list[str]
    key: str | None = None
    copy_seconds: float = 900
    confirm_seconds: float = CONFIRM_SECONDS
    confirm_interval: float = 5

    def validate(self):
        if not self.source or "\x00" in self.source:
            raise ValueError("--source must name an artifact directory on the rental")
        if not self.required:
            raise ValueError("at least one --require completion marker is required")
        for name in self.required:
            p = PurePosixPath(name)
            if not name or p.is_absolute() or ".." in p.parts or str(p) != name or name == ".":
                raise ValueError("--require must be a relative file path inside --source")
        for name in ("copy_seconds", "confirm_seconds", "confirm_interval"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")


def _state(provider, cfg):
    rental = provider.state(cfg.rental_id)
    if rental.rental_id != cfg.rental_id:
        raise ProviderError("provider returned a different rental identity")
    return rental


def _ended(rental, provider=None):
    states = getattr(provider, "ended_states", ENDED)
    return bool(rental.terminated_at or rental.state.lower() in states)


def _endpoint(rental):
    if rental.state.lower() not in ("active", "running") or not rental.host or not rental.port:
        raise ProviderError(f"cannot collect from rental in state {rental.state}; no shutdown requested")
    return [rental.host, rental.port, rental.user or "root"]


def _remote(endpoint, cfg):
    host, port, user = endpoint
    command = shlex.join(["python3", "-", cfg.source, json.dumps(cfg.required)])
    result = subprocess.run(ssh_argv(host, port, user, cfg.key, command, known_hosts=cfg.out / "known_hosts"),
                            input=Path(inventory.__file__).read_text(), capture_output=True,
                            text=True, timeout=cfg.copy_seconds, check=True)
    return json.loads(result.stdout)


def _copy(endpoint, cfg, manifest):
    host, port, user = endpoint
    target = cfg.out / "artifacts"
    target.mkdir(exist_ok=True)
    # Check existing local paths before rsync so a resumed copy cannot follow symlinks.
    inventory.inventory(target)
    ssh = shlex.join(ssh_argv(host, port, user, cfg.key, "", known_hosts=cfg.out / "known_hosts")[:-2])
    address = f"[{host}]" if ":" in host else host
    subprocess.run(["rsync", "-rlt", "--checksum", "--protect-args", "--no-links", "-e", ssh,
                    "--", f"{user}@{address}:{manifest['root'].rstrip('/')}/", str(target) + "/"],
                   stdin=subprocess.DEVNULL, timeout=cfg.copy_seconds, check=True)


def _confirm(provider, cfg, receipt, log):
    """Read-only reconciliation: a saved dispatch is never sent again."""
    deadline = time.monotonic() + cfg.confirm_seconds
    last = None
    not_listed_streak = 0
    while True:
        try:
            rental = _state(provider, cfg)
            if rental.state != last:
                last = rental.state
                log(f"{cfg.rental_id}: provider state {last}; waiting up to {cfg.confirm_seconds:g} s for terminal")
            receipt["provider_state"] = rental.state
            receipt["provider_error"] = None
            if getattr(provider, "confirm_not_listed", False) and rental.state.lower() == "not_listed":
                not_listed_streak += 1
            else:
                not_listed_streak = 0
            if _ended(rental, provider) or not_listed_streak >= 2:
                receipt["confirmed_at"] = now()
                save_json(cfg.out / "finish.json", receipt)
                log(f"{cfg.rental_id}: artifacts verified; termination confirmed ({rental.state})")
                return 0
        except ProviderError as exc:
            receipt["provider_error"] = str(exc)
            not_listed_streak = 0
        if time.monotonic() >= deadline:
            save_json(cfg.out / "finish.json", receipt)
            log(f"{cfg.rental_id}: shutdown NOT CONFIRMED; may still be billing. "
                "Rerun to check state without resending, or check the provider console.")
            return 3
        time.sleep(min(cfg.confirm_interval, max(0, deadline - time.monotonic())))


def finish(provider, cfg, log=print):
    cfg.validate()
    cfg.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Persist directory entries too: synced file contents are not recoverable if
    # a new collection directory disappears during a host crash after shutdown.
    for parent in cfg.out.resolve().parents:
        fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    with (cfg.out / "finish.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ProviderError(f"another collector owns {cfg.out}") from exc
        return _finish(provider, cfg, safe_logger(log))


def _finish(provider, cfg, log):
    path = cfg.out / "finish.json"
    identity = dict(provider=provider.name, rental=cfg.rental_id,
                    api_base=getattr(provider, "api_base", None), source=cfg.source,
                    required=sorted(set(cfg.required)))
    if path.exists():
        try:
            receipt = json.loads(path.read_text())
            if (receipt["schema"] != "rentguard.finish/v1" or receipt["identity"] != identity
                    or type(receipt["requested"]) is not bool):
                raise ValueError("different rental, source, markers or checkpoint schema")
            if receipt["requested"] and not receipt.get("verified_at"):
                raise ValueError("dispatch has no artifact verification receipt")
        except (KeyError, ValueError, TypeError) as exc:
            raise ProviderError(f"cannot resume {path}: {exc}; checkpoint was not reset") from exc
    else:
        receipt = dict(schema="rentguard.finish/v1", identity=identity, requested=False)
        save_json(path, receipt)
    if receipt["requested"]:
        return _confirm(provider, cfg, receipt, log)

    rental = _state(provider, cfg)
    endpoint = _endpoint(rental)
    if receipt.get("endpoint") is not None and receipt["endpoint"] != endpoint:
        raise ProviderError("rental SSH endpoint changed; refusing to collect or terminate")
    receipt["endpoint"] = endpoint
    save_json(path, receipt)
    before = _remote(endpoint, cfg)
    if before is None:
        log(f"{cfg.rental_id}: waiting for all completion markers; no shutdown requested")
        return 2
    _copy(endpoint, cfg, before)
    local = inventory.inventory(cfg.out / "artifacts", cfg.required, sync=True)
    if local is None or local["files"] != before["files"]:
        raise ProviderError("local artifacts do not match remote SHA-256 inventory; no shutdown requested")
    if _remote(endpoint, cfg) != before:
        raise ProviderError("remote artifacts changed during collection; no shutdown requested")
    # A fresh identity/endpoint read is required immediately before dispatch.
    if _endpoint(_state(provider, cfg)) != endpoint:
        raise ProviderError("rental SSH endpoint changed during collection; no shutdown requested")
    receipt.update(verified_at=now(), manifest=before, requested=True, requested_at=now())
    save_json(path, receipt)  # includes hashes; durable BEFORE the external effect
    log(f"{cfg.rental_id}: {len(before['files'])} artifact files verified; requesting termination")
    try:
        provider.terminate(cfg.rental_id, "rentguard: completed jobs and verified artifacts")
    except ProviderError as exc:
        log(f"termination response uncertain: {exc}; checking state without resending")
    return _confirm(provider, cfg, receipt, log)
