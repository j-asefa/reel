"""``reel mcp`` (the MCP server on stdio, for agents) and ``reel serve`` (the page and its API, for people)."""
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
