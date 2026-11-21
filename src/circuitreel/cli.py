"""circuitreel CLI.

  circuitreel export   run.json -o dashboard.html            # read-only monitoring dashboard
  circuitreel export   run.json -o replay.html --replay      # interactive replay
  circuitreel serve    runs/demo-seed0 --port 8040           # watch a run live
  circuitreel validate run.json
"""
import argparse
import json
import sys

from .export import write_dashboard, write_html
from .format import RunFormatError, validate_run


def main(argv=None):
    ap = argparse.ArgumentParser(prog="circuitreel")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="render a run record into a single offline HTML file")
    e.add_argument("run_json")
    e.add_argument("-o", "--out", default=None)
    e.add_argument("--replay", action="store_true", help="interactive replay instead of the read-only dashboard")
    v = sub.add_parser("validate", help="validate a run record")
    v.add_argument("run_json")
    s = sub.add_parser("serve", help="serve a live, auto-refreshing dashboard for a run directory or run.json")
    s.add_argument("target")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8040)
    args = ap.parse_args(argv)
    if args.cmd == "serve":
        from .serve import serve
        serve(args.target, args.host, args.port)
        return 0
    with open(args.run_json, encoding="utf-8") as f:
        run = json.load(f)
    try:
        summary = validate_run(run)
    except RunFormatError as err:
        print(f"invalid run record: {err}", file=sys.stderr)
        return 2
    if args.cmd == "validate":
        print(json.dumps(summary))
        return 0
    out = args.out or args.run_json.rsplit(".", 1)[0] + (".replay.html" if args.replay else ".dashboard.html")
    (write_html if args.replay else write_dashboard)(run, out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
