"""Provider adapters: read a rental's state and terminate it.

Hyperbolic's v2 on-demand API and Lambda's Cloud API are implemented. Tokens are
read from the environment or an env file and are never printed or written to an
output file.
"""
from __future__ import annotations

import json
import os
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


def read_token(var: str, env_file: str | None, default_file: str) -> str:
    tok = os.environ.get(var)
    if tok:
        return tok
    path = Path(env_file or default_file).expanduser()
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith(var + "="):
                return line.split("=", 1)[1].strip().strip('"')
    raise ProviderError(f"no {var} in the environment or in {path}")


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

    def __init__(self, api_base: str = "https://api.hyperbolic.ai", token: str | None = None,
                 env_file: str | None = None, timeout: float = 30.0):
        self.api_base = api_base.rstrip("/")
        self.timeout = timeout
        self._token = token or read_token(
            "HYPERBOLIC_API_TOKEN", env_file or os.environ.get("HYPERBOLIC_ENV"), "~/.config/rentguard/hyperbolic.env")

    def _call(self, path: str, method: str = "GET", body: dict | None = None) -> dict:
        return http_json(self.api_base + path, self._token, method, body, self.timeout)

    def state(self, rental_id: str) -> RentalState:
        data = self._call(f"/v2/on-demand/rental?rentalId={rental_id}")
        r = data.get("rental") or {}
        ep = (r.get("sshEndpoints") or [{}])[0]
        term = r.get("currentTerm") or {}
        return RentalState(
            rental_id=r.get("rentalId") or rental_id,
            state=str(data.get("state") or r.get("status") or "unknown"),
            name=r.get("name"), gpu_type=r.get("gpuType"), gpu_count=r.get("gpuCount"),
            region=r.get("region"), host=ep.get("host"), port=ep.get("port"), user=ep.get("user"),
            cost_per_hour_cents=term.get("costPerHour"),
            started_at=r.get("startedAt"), terminated_at=r.get("terminatedAt"))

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


PROVIDERS = {"hyperbolic": Hyperbolic, "lambda": Lambda}
