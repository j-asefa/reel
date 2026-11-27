"""Reachability probe that reads the SSH greeting.

A TCP connect alone is not enough: a provider's port forwarder can accept the
connection while the VM behind it is dead. The probe only reports ``ok`` when
the server sends a line starting with ``SSH-``.
"""
from __future__ import annotations

import socket
import time
from dataclasses import asdict, dataclass

OK = "ok"
REFUSED = "refused"                  # nothing listening
TIMEOUT = "timeout"                  # no TCP answer
NO_GREETING = "no_greeting"          # TCP accepted, then reset or closed before any greeting
SILENT = "silent"                    # TCP accepted, nothing sent before the deadline
WRONG_GREETING = "wrong_greeting"    # something answered, but not an SSH server
ERROR = "error"


@dataclass(frozen=True)
class ProbeResult:
    kind: str
    detail: str
    seconds: float

    @property
    def ok(self) -> bool:
        return self.kind == OK

    def as_dict(self) -> dict:
        return asdict(self)


def probe(host: str, port: int, timeout: float = 8.0) -> ProbeResult:
    start = time.monotonic()

    def result(kind: str, detail: str = "") -> ProbeResult:
        return ProbeResult(kind, detail, round(time.monotonic() - start, 3))

    try:
        sock = socket.create_connection((host, port), timeout=timeout)
    except ConnectionRefusedError:
        return result(REFUSED, "connection refused")
    except (socket.timeout, TimeoutError):
        return result(TIMEOUT, "no TCP answer")
    except OSError as exc:
        return result(ERROR, f"{type(exc).__name__}: {exc}")
    with sock:
        sock.settimeout(timeout)
        try:
            data = sock.recv(255)
        except (socket.timeout, TimeoutError):
            return result(SILENT, "TCP accepted, no greeting before the deadline")
        except ConnectionResetError:
            return result(NO_GREETING, "TCP accepted, then reset before any SSH greeting")
        except OSError as exc:
            return result(ERROR, f"{type(exc).__name__}: {exc}")
    if not data:
        return result(NO_GREETING, "TCP accepted, then closed before any SSH greeting")
    if data.startswith(b"SSH-"):
        return result(OK, data.split(b"\n", 1)[0].decode("ascii", "replace").strip())
    return result(WRONG_GREETING, repr(data[:40]))
