"""circuitreel CLI.

  circuitreel export   run.json -o dashboard.html            # read-only monitoring dashboard
  circuitreel export   run.json -o replay.html --replay      # interactive replay
  circuitreel serve    runs/demo-seed0 --port 8040           # watch a run live
  circuitreel validate run.json
  circuitreel changes  a.json b.json c.json --control x.json y.json   # changes that replicate, vs a control
  circuitreel stats    run.json --min-effect 0.1                      # is each effect real and large enough?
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
    c = sub.add_parser("changes", help="heads whose role changed consistently across runs, vs control runs")
    c.add_argument("runs", nargs="+", help="run records (.json, or exported .html)")
    c.add_argument("--control", nargs="*", default=[], help="control runs, e.g. shuffled labels")
    c.add_argument("--min-effect", type=float, default=0.1, help="smallest change that counts, in the metric's units")
    c.add_argument("--threshold", type=float, default=None,
                   help="use the older fixed-threshold rule instead of intervals (minimum change in every run)")
    c.add_argument("--kind", default="zero", help="intervention kind: zero, mean, patch, base")
    c.add_argument("--metric", default="logprob", choices=["logprob", "margin"])
    t = sub.add_parser("stats", help="per-cell verdicts: noise floor, bootstrap interval over prompts, minimum effect")
    t.add_argument("run_json", help="run record (.json, .json.gz, or exported .html)")
    t.add_argument("--kind", default="zero", help="intervention kind: zero, mean, patch, base")
    t.add_argument("--metric", default="logprob", choices=["logprob", "margin"])
    t.add_argument("--min-effect", type=float, default=0.1, help="smallest effect that counts, in the metric's units")
    t.add_argument("--step", type=int, default=None, help="step to summarise (default: the last recorded)")
    t.add_argument("--top", type=int, default=10, help="detected rows to list per group")
    t.add_argument("--n-boot", type=int, default=2000)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--json", dest="json_out", default=None, help="also write every cell and change as JSON")
    args = ap.parse_args(argv)
    if args.cmd == "stats":
        from .stats import format_stats, load, run_stats
        out = run_stats(load(args.run_json), args.kind, args.metric, args.min_effect, args.n_boot, args.seed)
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(out, f)
        print(format_stats(out, args.step, args.top))
        return 0
    if args.cmd == "changes":
        runs, controls = args.runs, args.control
        if args.threshold is not None:
            from .compare import changed_heads, format_rows
            from .stats import load
            rows = changed_heads([load(p) for p in runs], [load(p) for p in controls], args.threshold, args.kind, args.metric)
            print(format_rows(rows, len(runs), len(controls), args.threshold))
            return 0
        from .compare import format_replicated, replicated_changes
        rows = replicated_changes(runs, controls, args.kind, args.metric, args.min_effect)
        print(format_replicated(rows, len(runs), len(controls), args.min_effect, args.metric))
        return 0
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
