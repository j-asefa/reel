"""``reel mcp`` (the MCP server on stdio, for agents), ``reel serve`` (the page and its API, for people),
``reel doctor`` (is this machine ready?) and ``reel first-run`` (one small real run to prove it)."""
from __future__ import annotations

import argparse
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reel", description="Orchestrate, train, observe and analyse training runs.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("mcp", help="run the MCP server on stdio")
    s = sub.add_parser("serve", help="serve the page and its API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8377)
    w = sub.add_parser("app", help="the page in a window of its own (the desktop app)")
    w.add_argument("--browser", action="store_true", help="use the default browser instead of a window")
    d = sub.add_parser("doctor", help="say whether this machine is ready to launch, and what to fix if not")
    d.add_argument("--deep", action="store_true", help="also ask each provider whether its key works (up to a minute)")
    d.add_argument("--json", action="store_true")
    f = sub.add_parser("first-run", help="one small real fine-tune, to check a new setup: on a rented GPU (a few cents) or on this machine")
    f.add_argument("--cloud", required=True, choices=["here", "modal", "hyperbolic", "lambda"],
                   help='"here" trains on this machine with nothing rented')
    f.add_argument("--gpu", default=None)
    f.add_argument("--usd-per-hour", type=float, default=None, help="the GPU's price, for Modal GPUs reel has no list price for")
    f.add_argument("--budget", type=float, default=1.0, help="the most it may cost (default $1)")
    f.add_argument("--steps", type=int, default=120)
    f.add_argument("--yes", action="store_true", help="do not ask before renting")
    r = sub.add_parser("register", help="register a circuitreel run directory")
    r.add_argument("path")
    r.add_argument("--name", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "mcp":
        from .server import main as run
        run()
    elif a.cmd == "serve":
        from .web import serve
        serve(a.host, a.port)
    elif a.cmd == "app":
        from .app import run as run_app
        return run_app(a.browser)
    elif a.cmd == "doctor":
        import json
        from . import doctor
        report = doctor.check(deep=a.deep)
        print(json.dumps(report, indent=1) if a.json else doctor.text(report))
        return 0 if report["ready"] else 1
    elif a.cmd == "first-run":
        from .firstrun import first_run
        return first_run(a.cloud, a.gpu, a.usd_per_hour, a.budget, a.steps, a.yes)
    else:
        from . import runs
        from .index import Index
        try:
            out = runs.register_run(Index(), a.path, a.name)
        except runs.ReelError as e:
            print(f"reel: {e}", file=sys.stderr)
            return 2
        print(f"{out.run_id}  {out.run.name}  ({out.run.kind}, {out.run.state}, step {out.run.step})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
