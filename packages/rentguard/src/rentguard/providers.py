"""Provider adapters: read a rental's state and terminate it.

Hyperbolic's v2 on-demand API and Lambda's Cloud API are implemented, and Modal
through its own command. Tokens are read from the environment or an env file and
are never printed or written to an output file.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class RentalState:
    rental_id: str
    state: str                      # the provider's own word, e.g. "active", "terminated"
    name: str | None = None
    gpu_type: str | None = None
    gpu_count: int | None = None
    region: str | None = None
    host: str | None = None
    port: int | None = None
    user: str | None = None
    cost_per_hour_cents: int | None = None
    started_at: str | None = None   # ISO 8601, as the provider reports it
    terminated_at: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


class ProviderError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def _read_env_value(path: Path, vars_: tuple[str, ...], *, allow_bare: bool = False) -> str | None:
    if not path.is_file():
        return None
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip() and not ln.strip().startswith("#")]
    for line in lines:
        for var in vars_:
            if line.startswith(var + "="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    if allow_bare and len(lines) == 1 and "=" not in lines[0]:
        return lines[0]
    return None


def read_token(var: str, env_file: str | None, default_file: str) -> str:
    tok = os.environ.get(var)
    if tok:
        return tok
    path = Path(env_file or default_file).expanduser()
    val = _read_env_value(path, (var,))
    if val:
        return val
    raise ProviderError(f"no {var} in the environment or in {path}")


def read_hyperbolic_token(env_file: str | None = None) -> str:
    """Resolve the Hyperbolic API token without ever printing it.

    Order:
    1. Explicit ``--env-file`` (fails loudly if missing/empty; never silently falls back).
    2. Environment: ``HYPERBOLIC_API_TOKEN`` or ``HYPERBOLIC_API_KEY``.
    3. ``$HYPERBOLIC_ENV`` (if set; fails loudly if missing/empty).
    4. ``~/.config/rentguard/hyperbolic.env`` (KEY=value or bare token).
    5. ``~/.hyperbolic/api_key`` (bare token or KEY=value).
    """
    keys = ("HYPERBOLIC_API_TOKEN", "HYPERBOLIC_API_KEY")
    if env_file:
        path = Path(env_file).expanduser()
        val = _read_env_value(path, keys, allow_bare=True)
        if val:
            return val
        raise ProviderError(f"no HYPERBOLIC_API_TOKEN in {path}")
    for var in keys:
        tok = (os.environ.get(var) or "").strip()
        if tok:
            return tok
    env_override = os.environ.get("HYPERBOLIC_ENV")
    if env_override:
        path = Path(env_override).expanduser()
        val = _read_env_value(path, keys, allow_bare=True)
        if val:
            return val
        raise ProviderError(f"no HYPERBOLIC_API_TOKEN in HYPERBOLIC_ENV ({path})")
    checked = [Path("~/.config/rentguard/hyperbolic.env").expanduser(),
               Path("~/.hyperbolic/api_key").expanduser()]
    for path in checked:
        val = _read_env_value(path, keys, allow_bare=True)
        if val:
            return val
    raise ProviderError(
        "no HYPERBOLIC_API_TOKEN/HYPERBOLIC_API_KEY in the environment or in "
        + ", ".join(str(p) for p in checked))


def parse_ssh_endpoint(raw) -> tuple[str | None, int | None, str | None]:
    """Parse a Hyperbolic SSH endpoint into ``(host, port, user)``.

    Accepts dicts (``{"host": ..., "port": ..., "user": ...}``) and strings such as
    ``root@1.2.3.4:22``, ``root@1.2.3.4:31415``, ``ubuntu@host``, ``root@[::1]:2222``,
    ``[::1]:2222``, or ``ssh -p 31415 root@1.2.3.4``.
    """
    if not raw:
        return None, None, None
    if isinstance(raw, dict):
        host = raw.get("host")
        port = raw.get("port")
        user = raw.get("user")
        if isinstance(host, str) and ("@" in host or (":" in host and not host.startswith("[") and host.count(":") == 1) or host.startswith("[")):
            ph, pp, pu = parse_ssh_endpoint(host)
            host = ph
            if port is None:
                port = pp
            if not user:
                user = pu
        if port is not None:
            try:
                port = int(port)
            except (TypeError, ValueError):
                raise ProviderError(f"invalid SSH port in endpoint: {raw!r}") from None
        return (host or None), port, (user or None)
    if not isinstance(raw, str):
        return None, None, None
    text = raw.strip()
    if not text:
        return None, None, None
    user: str | None = None
    port: int | None = None
    target = text
    if text.startswith("ssh ") or "\t" in text or " " in text:
        try:
            parts = shlex.split(text)
        except ValueError:
            parts = text.split()
        if parts and parts[0] == "ssh":
            parts = parts[1:]
        target = ""
        i = 0
        while i < len(parts):
            tok = parts[i]
            if tok == "-p" and i + 1 < len(parts):
                try:
                    port = int(parts[i + 1])
                except ValueError:
                    raise ProviderError(f"invalid SSH port in endpoint: {raw!r}") from None
                i += 2
            elif tok == "-l" and i + 1 < len(parts):
                user = parts[i + 1]
                i += 2
            elif tok in ("-i", "-o") and i + 1 < len(parts):
                i += 2
            elif tok.startswith("-"):
                i += 1
            else:
                target = tok
                break
        if not target:
            return None, None, None
    if target.startswith("ssh://"):
        target = target[len("ssh://"):]
    target = target.split("/", 1)[0]
    if "@" in target:
        u, target = target.split("@", 1)
        user = u or user
    host: str | None = None
    m_v6 = re.fullmatch(r"\[([^\]]+)\](?::(\d+))?", target)
    if m_v6:
        host = m_v6.group(1)
        if m_v6.group(2):
            port = int(m_v6.group(2))
    elif ":" in target:
        h, p_str = target.rsplit(":", 1)
        if not p_str.isdigit():
            raise ProviderError(f"invalid SSH port in endpoint: {raw!r}")
        host = h or None
        port = int(p_str)
    else:
        host = target or None
    if not host:
        return None, None, None
    return host, (port if port is not None else 22), user


def http_json(url: str, token: str, method: str = "GET", body: dict | None = None, timeout: float = 30.0) -> dict:
    req = urllib.request.Request(
        url, method=method, data=None if body is None else json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json",
                 "User-Agent": "rentguard/0.1"})
    where = f"{method} {url.split('?')[0]}"
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        raise ProviderError(f"{where}: HTTP {exc.code}", status=exc.code) from exc
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise ProviderError(f"{where}: {type(exc).__name__}: {exc}") from exc


class Hyperbolic:
    name = "hyperbolic"
    ended_states = ("terminated", "preempted", "stopped", "cancelled", "canceled", "deleted", "expired")
    confirm_not_listed = True

    def __init__(self, api_base: str = "https://api.hyperbolic.ai", token: str | None = None,
                 env_file: str | None = None, timeout: float = 30.0):
        self.api_base = api_base.rstrip("/")
        self.timeout = timeout
        self._token = token or read_hyperbolic_token(env_file)

    def _call(self, path: str, method: str = "GET", body: dict | None = None) -> dict:
        return http_json(self.api_base + path, self._token, method, body, self.timeout)

    @staticmethod
    def _rental(r: dict, rental_id: str, top_state: str | None = None) -> RentalState:
        eps = r.get("sshEndpoints")
        raw_ep = (eps[0] if isinstance(eps, list) and eps else None) or r.get("sshEndpoint") or r.get("ssh")
        host, port, user = parse_ssh_endpoint(raw_ep)
        term = r.get("currentTerm") or {}
        cost = term.get("costPerHour")
        if cost is None:
            cost = r.get("costPerHourCents")
        return RentalState(
            rental_id=r.get("rentalId") or r.get("id") or rental_id,
            state=str(top_state or r.get("status") or "unknown"),
            name=r.get("label") or r.get("name"), gpu_type=r.get("gpuType"), gpu_count=r.get("gpuCount"),
            region=r.get("region"), host=host, port=port, user=user,
            cost_per_hour_cents=cost,
            started_at=r.get("startedAt"), terminated_at=r.get("terminatedAt"))

    def state(self, rental_id: str) -> RentalState:
        try:
            data = self._call(f"/v2/on-demand/rental?rentalId={rental_id}")
        except ProviderError as exc:
            if exc.status == 404:
                return RentalState(rental_id=rental_id, state="not_listed")
            raise
        r = data.get("rental") or {}
        top_state = data.get("state")
        if not (r.get("rentalId") or r.get("id") or r.get("status") or top_state):
            return RentalState(rental_id=rental_id, state="not_listed")
        return self._rental(r, rental_id, top_state=top_state)

    def list(self) -> list[RentalState]:
        """Active on-demand rentals on the account (read-only)."""
        body = self._call("/v2/on-demand/rentals/active")
        items = body.get("items") if isinstance(body, dict) else None
        if items is None and isinstance(body, dict):
            items = body.get("rentals")
        if not isinstance(items, list):
            raise ProviderError("GET /v2/on-demand/rentals/active: unexpected response shape")
        return [self._rental(r, r.get("rentalId") or r.get("id")) for r in items
                if isinstance(r, dict) and (r.get("rentalId") or r.get("id"))]

    def terminate(self, rental_id: str, reason: str) -> None:
        self._call("/v2/on-demand/rentals/terminate", "POST", {"rentalId": rental_id, "reason": reason})


class Lambda:
    """Lambda Cloud API v1. Instances are VMs reached as ubuntu@ip on port 22.

    The API reports no start time, so ``started_at`` is empty and money is counted
    from when the watch began. An instance the API no longer knows (HTTP 404) is
    reported as terminated.
    """

    name = "lambda"

    def __init__(self, api_base: str = "https://cloud.lambda.ai/api/v1", token: str | None = None,
                 env_file: str | None = None, timeout: float = 30.0):
        self.api_base = api_base.rstrip("/")
        self.timeout = timeout
        self._token = token or read_token(
            "LAMBDA_API_KEY", env_file or os.environ.get("LAMBDA_ENV"), "~/.config/rentguard/lambda.env")

    def _call(self, path: str, method: str = "GET", body: dict | None = None) -> dict:
        return http_json(self.api_base + path, self._token, method, body, self.timeout)

    def state(self, rental_id: str) -> RentalState:
        try:
            r = self._call(f"/instances/{rental_id}").get("data") or {}
        except ProviderError as exc:
            if exc.status == 404:
                return RentalState(rental_id=rental_id, state="terminated")
            raise
        return self._rental(r, rental_id)

    def list(self) -> list[RentalState]:
        """Every instance on the account (read-only)."""
        body = self._call("/instances")
        data = body.get("data")
        if body.get("page_token"):
            # Unverified pagination parameter: refuse rather than miss instances.
            raise ProviderError("GET /instances returned more than one page; listing is incomplete")
        if not isinstance(data, list):
            raise ProviderError("GET /instances: unexpected response shape")
        return [self._rental(r, r.get("id")) for r in data if isinstance(r, dict) and r.get("id")]

    @staticmethod
    def _rental(r: dict, rental_id: str) -> RentalState:
        itype = r.get("instance_type") or {}
        ip = r.get("ip")
        return RentalState(
            rental_id=r.get("id") or rental_id, state=str(r.get("status") or "unknown"),
            name=r.get("name") or r.get("hostname"), gpu_type=itype.get("name"),
            gpu_count=(itype.get("specs") or {}).get("gpus"), region=(r.get("region") or {}).get("name"),
            host=ip, port=22 if ip else None, user="ubuntu" if ip else None,
            cost_per_hour_cents=itype.get("price_cents_per_hour"))

    def terminate(self, rental_id: str, reason: str) -> None:
        self._call("/instance-operations/terminate", "POST", {"instance_ids": [rental_id]})


class Modal:
    """A run on Modal, named by its app's name (the description `modal app list` shows).

    A Modal run is a container, not a machine. It has no SSH endpoint, so a watch of it
    skips the greeting probe and the evidence streams and keeps the limits: the deadline,
    the budget, and a confirmed stop. An app started by `modal run` can be stopped only
    by its id, never by its name, so ``terminate`` looks the id up first. Without that
    step a real run trained on for three and a half minutes after it was "stopped".

    Modal is reached through its own `modal` command (``RENTGUARD_MODAL``, else the
    PATH), which holds the account's token; rentguard never reads it. Modal reports no
    price, so a budget needs ``--rate``.

    States: ``not_listed`` (no app of this name yet, or it has aged out of Modal's list),
    ``active``, ``terminating`` (every app is stopping, or a container is still listed),
    ``terminated`` (apps of this name are listed and none is alive).
    """
    name = "modal"
    ssh = False

    def __init__(self, api_base: str | None = None, token: str | None = None, env_file: str | None = None,
                 timeout: float = 120.0):
        self.command = os.environ.get("RENTGUARD_MODAL") or shutil.which("modal") or "modal"
        self.timeout = timeout

    def _run(self, *args: str) -> str:
        where = "modal " + " ".join(args)
        try:
            out = subprocess.run([self.command, *args], capture_output=True, text=True, timeout=self.timeout,
                                 stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError) as exc:
            raise ProviderError(f"{where}: {type(exc).__name__}: {exc}") from exc
        if out.returncode != 0:
            raise ProviderError(f"{where}: exit {out.returncode}: {(out.stderr or out.stdout).strip()[-200:]}")
        return out.stdout

    def _listed(self, what: str) -> list[dict]:
        try:
            rows = json.loads(self._run(what, "list", "--json") or "[]")
        except ValueError as exc:
            raise ProviderError(f"modal {what} list: not JSON: {exc}") from exc
        return [r for r in rows if isinstance(r, dict)]

    def _apps(self, name: str) -> list[dict]:
        return [a for a in self._listed("app") if a.get("description") == name]

    def state(self, rental_id: str) -> RentalState:
        apps = self._apps(rental_id)
        live = [a for a in apps if a.get("state") != "stopped"]
        ids = {a.get("app_id") for a in apps}
        boxes = sum(1 for c in self._listed("container") if c.get("app_id") in ids or c.get("app_name") == rental_id)
        if live and not all(str(a.get("state", "")).startswith("stopping") for a in live):
            state = "active"
        elif live or boxes:
            state = "terminating"
        else:
            state = "terminated" if apps else "not_listed"
        iso = lambda value: str(value).replace(" ", "T") if value else None        # noqa: E731
        started = min((a["created_at"] for a in apps if a.get("created_at")), default=None)
        stopped = max((a["stopped_at"] for a in apps if a.get("stopped_at")), default=None)
        return RentalState(rental_id=rental_id, state=state, name=rental_id, started_at=iso(started),
                           terminated_at=iso(stopped) if state == "terminated" else None)

    def terminate(self, rental_id: str, reason: str) -> None:
        for app in self._apps(rental_id):
            if app.get("state") != "stopped" and app.get("app_id"):
                self._run("app", "stop", "-y", app["app_id"])


PROVIDERS = {"hyperbolic": Hyperbolic, "lambda": Lambda, "modal": Modal}
