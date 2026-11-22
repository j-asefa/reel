"""rentguard: watch a rented GPU machine, keep the evidence, stop the bill.

    rentguard watch --rental ID [--key ~/.ssh/id] [--grace 150] [--max-minutes 75] [--out DIR]
    rentguard probe HOST PORT
    rentguard report DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import incident
from .probe import probe
from .providers import PROVIDERS, ProviderError
from .watch import Config, watch


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rentguard", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    w = sub.add_parser("watch", help="watch one rental until it ends or stops answering")
    w.add_argument("--provider", choices=sorted(PROVIDERS), required=True)
    w.add_argument("--rental", required=True, help="the provider's rental ID")
    w.add_argument("--key", help="SSH private key for the evidence streams")
    w.add_argument("--env-file", help="file holding the provider's API token (KEY=value)")
    w.add_argument("--api-base", help="override the provider's API address")
    w.add_argument("--out", help="output directory (default ./rentguard-<rental>)")
    w.add_argument("--interval", type=float, default=20.0, help="seconds between probes (default 20)")
    w.add_argument("--grace", type=float, default=150.0,
                   help="seconds without an SSH greeting before terminating (default 150)")
    w.add_argument("--boot-grace", type=float, default=600.0,
                   help="the same limit before the machine has answered for the first time (default 600)")
    w.add_argument("--max-minutes", type=float, help="terminate the rental after this long, whatever happens")
    w.add_argument("--no-terminate", action="store_true", help="record and report only; never terminate")
    w.add_argument("--no-streams", action="store_true", help="do not open ssh streams for kernel and GPU logs")

    p = sub.add_parser("probe", help="one reachability check that reads the SSH greeting")
    p.add_argument("host")
    p.add_argument("port", type=int)
    p.add_argument("--timeout", type=float, default=8.0)

    r = sub.add_parser("report", help="rebuild incident.json and incident.md from a watch directory")
    r.add_argument("dir")

    a = ap.parse_args(argv)
    if a.cmd == "probe":
        res = probe(a.host, a.port, a.timeout)
        print(json.dumps(res.as_dict()))
        return 0 if res.ok else 1
    if a.cmd == "report":
        rec = incident.write(Path(a.dir))
        print(incident.render(rec), end="")
        return 0
    try:
        kwargs = {"env_file": a.env_file}
        if a.api_base:
            kwargs["api_base"] = a.api_base
        provider = PROVIDERS[a.provider](**kwargs)
        cfg = Config(rental_id=a.rental, out=Path(a.out or f"rentguard-{a.rental}"), interval=a.interval,
                     grace=a.grace, boot_grace=a.boot_grace, key=a.key, terminate=not a.no_terminate,
                     max_seconds=a.max_minutes * 60 if a.max_minutes else None)
        if a.no_streams:
            cfg.streams = {}
        return watch(provider, cfg)
    except ProviderError as exc:
        print(f"rentguard: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
