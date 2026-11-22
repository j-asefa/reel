"""Provider adapters: read a rental's state and terminate it.

Only Hyperbolic's v2 on-demand API is implemented. The token is read from the
environment or an env file and is never printed or written to an output file.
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
    pass


class Hyperbolic:
    name = "hyperbolic"

    def __init__(self, api_base: str = "https://api.hyperbolic.ai", token: str | None = None,
                 env_file: str | None = None, timeout: float = 30.0):
        self.api_base = api_base.rstrip("/")
        self.timeout = timeout
        self._token = token or self._read_token(env_file)

    @staticmethod
    def _read_token(env_file: str | None) -> str:
        tok = os.environ.get("HYPERBOLIC_API_TOKEN")
        if tok:
            return tok
        path = Path(env_file or os.environ.get("HYPERBOLIC_ENV", "~/.config/rentguard/hyperbolic.env")).expanduser()
        if path.exists():
            for line in path.read_text().splitlines():
                if line.startswith("HYPERBOLIC_API_TOKEN="):
                    return line.split("=", 1)[1].strip().strip('"')
        raise ProviderError(f"no HYPERBOLIC_API_TOKEN in the environment or in {path}")

    def _call(self, path: str, method: str = "GET", body: dict | None = None) -> dict:
        req = urllib.request.Request(
            self.api_base + path, method=method,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self._token}", "Content-Type": "application/json",
                     "User-Agent": "rentguard/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read() or b"{}")
        except urllib.error.HTTPError as exc:
            raise ProviderError(f"{method} {path}: HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            raise ProviderError(f"{method} {path}: {type(exc).__name__}: {exc}") from exc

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


PROVIDERS = {"hyperbolic": Hyperbolic}
