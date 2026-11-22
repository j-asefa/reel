"""circuitreel CLI.

  circuitreel probe    runs/x                                # probe the snapshots circuitreel.watch wrote
  circuitreel skill    --install                             # the agent skill (setup + how to read results)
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
    p = sub.add_parser("probe", help="probe the snapshots written by circuitreel.watch; writes run.json and dashboard.html")
    p.add_argument("run_dir", help="the directory given to circuitreel.watch (or its spool)")
    p.add_argument("--answers-only", action="store_true", help="score probe answers across snapshots without attention hooks or interventions")
    p.add_argument("--probes", default=None, help="probe file (JSON lines); default: the one given to watch, if any")
    p.add_argument("--follow", action="store_true", help="keep probing while training runs (another GPU or machine only)")
    p.add_argument("--device", default=None, help="default: cuda when available, else cpu")
    p.add_argument("--model", default=None, help="module:function returning the model (or model, tokenizer), "
                                                 "when it cannot be rebuilt from the recipe")
    p.add_argument("--no-capabilities", action="store_true", help="do not add the built-in capability prompts")
    p.add_argument("--cap", type=int, default=30, help="built-in capability prompts per category")
    p.add_argument("--min-effect", type=float, default=0.1, help="smallest effect that counts in the printed verdicts")
    k = sub.add_parser("skill", help="print the agent skill, or install it for a coding agent")
    k.add_argument("--install", nargs="?", const="", default=None, metavar="DIR",
                   help="copy to DIR/circuitreel/SKILL.md (default DIR: ~/.claude/skills)")
    args = ap.parse_args(argv)
    if args.cmd == "skill":
        from .offline import install_skill, skill_text
        if args.install is None:
            print(skill_text())
        else:
            print(f"installed {install_skill(args.install or None)}")
        return 0
    if args.cmd == "probe":
        from .offline import SetupError, probe_run
        from .stats import format_stats, load, run_stats
        try:
            res = probe_run(args.run_dir, answers_only=args.answers_only, probes=args.probes, follow=args.follow, device=args.device,
                            model_spec=args.model, capabilities=not args.no_capabilities, cap=args.cap)
        except SetupError as err:
            print(f"circuitreel probe: {err}", file=sys.stderr)
            return 2
        print(f"probed steps {res['steps']} with {res['probes']} prompts"
              + ("" if res["spool_state"] == "finished" else f" (the run is marked {res['spool_state']}, not finished)"))
        print(format_stats(run_stats(load(res["run_json"]), min_effect=args.min_effect)))
        print(f"\nwrote {res['run_json']} and {res['dashboard']}")
        print(f"more: circuitreel stats {res['run_json']} --kind mean|patch --metric margin --step N --json out.json")
        print(f"view: circuitreel serve {args.run_dir}")
        return 0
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
