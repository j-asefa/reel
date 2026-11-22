"""rentguard: watch a rented GPU machine, keep the evidence, stop the bill.

    rentguard watch --rental ID [--key ~/.ssh/id] [--grace 150] [--max-minutes 75] [--out DIR]
    rentguard probe HOST PORT
    rentguard report DIR
    rentguard stats DIR [DIR ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import incident, summary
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
    w.add_argument("--boot-grace", type=float, default=1800.0,
                   help="the same limit before the machine has answered for the first time (default 1800)")
    w.add_argument("--max-minutes", type=float, help="terminate the rental after this long, whatever happens")
    w.add_argument("--budget", type=float, metavar="USD",
                   help="request termination before estimated spend reaches this amount (not an invoice cap)")
    w.add_argument("--rate", type=float, metavar="USD_PER_HOUR",
                   help="hourly price, when the provider reports none or you know better")
    w.add_argument("--idle-minutes", type=float,
                   help="terminate when every GPU has been idle this long (off by default)")
    w.add_argument("--idle-util", type=float, default=5.0,
                   help="GPU utilisation (%%) at or below which a GPU counts as idle (default 5)")
    w.add_argument("--follow", action="append", default=[], metavar="REMOTE_PATH",
                   help="a log file on the machine, or a quoted pattern such as '~/out/logs/*.log', to record "
                        "alongside the kernel and GPU logs (repeatable)")
    w.add_argument("--confirm-seconds", type=float, default=120.0,
                   help="seconds to wait for a terminal provider state (default 120)")
    w.add_argument("--no-terminate", action="store_true", help="record and report only; never terminate")
    w.add_argument("--no-streams", action="store_true", help="do not open ssh streams for kernel and GPU logs")

    p = sub.add_parser("probe", help="one reachability check that reads the SSH greeting")
    p.add_argument("host")
    p.add_argument("port", type=int)
    p.add_argument("--timeout", type=float, default=8.0)

    r = sub.add_parser("report", help="rebuild the summary (and incident, after an outage) from a watch directory")
    r.add_argument("dir")

    st = sub.add_parser("stats", help="effective price and reliability across finished watch directories")
    st.add_argument("dirs", nargs="+", help="watch directories, or folders containing them")

    a = ap.parse_args(argv)
    if a.cmd == "probe":
        res = probe(a.host, a.port, a.timeout)
        print(json.dumps(res.as_dict()))
        return 0 if res.ok else 1
    if a.cmd == "report":
        rec = summary.write(Path(a.dir))
        print(rec["line"])
        if rec["outcome"] == "unreachable":
            print(incident.render(incident.write(Path(a.dir))), end="")
        return 0
    if a.cmd == "stats":
        print(summary.render_stats(summary.stats([Path(d) for d in a.dirs])), end="")
        return 0
    try:
        kwargs = {"env_file": a.env_file}
        if a.api_base:
            kwargs["api_base"] = a.api_base
        provider = PROVIDERS[a.provider](**kwargs)
        cfg = Config(rental_id=a.rental, out=Path(a.out or f"rentguard-{a.rental}"), interval=a.interval,
                     grace=a.grace, boot_grace=a.boot_grace, key=a.key, terminate=not a.no_terminate,
                     max_seconds=a.max_minutes * 60 if a.max_minutes is not None else None,
                     budget_usd=a.budget, rate_usd_per_hour=a.rate, idle_util=a.idle_util,
                     confirm_seconds=a.confirm_seconds,
                     idle_seconds=a.idle_minutes * 60 if a.idle_minutes is not None else None)
        if a.no_streams:
            cfg.streams = {}
        cfg.follow = a.follow
        return watch(provider, cfg)
    except (ProviderError, ValueError) as exc:
        print(f"rentguard: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
