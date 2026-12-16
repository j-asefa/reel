"""``reel mcp`` (the MCP server on stdio, for agents), ``reel serve`` (the page and its API, for people),
``reel doctor`` (is this machine ready?) and ``reel first-run`` (one small real run to prove it).

``reel launch``, ``reel relaunch``, ``reel job``, ``reel group`` and ``reel terminate`` are the launch tools of the MCP server as
commands, for an agent or a person at a shell with no MCP client: the same functions, the same rules about
spending, the reply printed as JSON."""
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
    la = sub.add_parser("launch", help="run a script on a rented GPU: prints the plan, and rents only with --confirm-spend")
    la.add_argument("request_id", help="a name you choose; repeating it returns the first launch and rents nothing more")
    la.add_argument("--script", default=None, help="your script; its folder is uploaded as the working directory")
    la.add_argument("--template", default=None)
    la.add_argument("--gpu", required=True)
    la.add_argument("--cloud", default=None)
    la.add_argument("--max-hours", type=float, required=True)
    la.add_argument("--budget", type=float, required=True, help="the most it may cost, in dollars, for all machines together")
    la.add_argument("--file", action="append", default=[], help="a file the script reads, uploaded beside it (repeatable)")
    la.add_argument("--upload", action="append", default=[], metavar="SRC[:REL]",
                    help="stage a local file or directory into the working directory at REL (repeatable)")
    la.add_argument("--package", action="append", default=[], help="installed on top of the pinned environment (repeatable)")
    la.add_argument("--requirements", default=None, metavar="FILE",
                    help="requirements file of exact study pins (uses clean venv bootstrap instead of environment.lock)")
    la.add_argument("--pin", action="append", default=[], metavar="SPEC",
                    help="exact package pin for study-pins bootstrap (repeatable; combine with or without --requirements)")
    la.add_argument("--workers", type=int, default=1,
                    help="launch N per-GPU workers (CUDA_VISIBLE_DEVICES=0..N-1; {worker}/{workers} in args)")
    la.add_argument("--merge-arg", action="append", default=None, metavar="ARG",
                    help="argument for a merge invocation after all --workers succeed (repeatable)")
    la.add_argument("--hang-minutes", type=float, default=None, metavar="MINUTES",
                    help="terminate after this many minutes with no log or output-file progress (GPU-independent)")
    la.add_argument("--pass-env", action="append", default=[], metavar="VAR",
                    help="environment variable name to forward securely to the rented machine (repeatable, e.g. HF_TOKEN)")
    la.add_argument("--shards", type=int, default=1, help="run on this many machines at once (REEL_SHARD, {shard} in args)")
    la.add_argument("--probe", default=None, choices=["after", "none"])
    la.add_argument("--weights", default="auto")
    la.add_argument("--usd-per-hour", type=float, default=None)
    la.add_argument("--confirm-spend", action="store_true", help="rent it (the server's owner must also have set REEL_ALLOW_SPEND=1)")
    la.add_argument("--skip-preflight", action="store_true", help="override advisory template/data preflight findings only "
                                                                  "(does not bypass staged import/smoke or rentguard checks)")
    la.add_argument("--check-arg", action="append", default=None, metavar="ARG",
                    help="an argument of the script's own check, run on the machine before its real work (repeatable; use "
                         "--check-arg=--flag for one that starts with a dash)")
    la.add_argument("--check-here", action="store_true", help="also run that check on this machine first, and rent nothing if it fails")
    la.add_argument("--smoke", default=None, metavar="CMD",
                    help="fast local smoke command run inside the exact staged upload bundle before renting (required for --script unless --no-smoke)")
    la.add_argument("--smoke-timeout", type=float, default=30.0, metavar="SECONDS",
                    help="time limit for --smoke in seconds (default 30, hard cap 120; heavy CPU belongs on a dedicated CPU host)")
    la.add_argument("--smoke-python", default=None, metavar="PATH",
                    help="explicit Python executable for --smoke (default: reel's own Python; never prepends PATH or installs)")
    la.add_argument("--no-smoke", action="store_true",
                    help="explicitly opt out of --smoke (requires --no-smoke-reason; mandatory import-only check still runs)")
    la.add_argument("--no-smoke-reason", default=None, metavar="TEXT",
                    help="explanation recorded in launch-plan.json and launch.json when opting out with --no-smoke")
    co = sub.add_parser("conditions", help="an experiment's conditions: were they run alike, and with --tracker every answer sent to a tracker")
    co.add_argument("target", help="the request_id of a launch (with shards: all its machines), or a folder")
    co.add_argument("--tracker", default=None, choices=["wandb", "mlflow", "trackio"])
    co.add_argument("--project", default=None)
    co.add_argument("--name", default=None)
    co.add_argument("--tracking-uri", default=None)
    ins = sub.add_parser("inspect", help="what a model or an adapter is, from its own config files: no weights, no GPU, nothing rented")
    ins.add_argument("spec")
    ins.add_argument("--base", default=None)
    ins.add_argument("--revision", default=None)
    ins.add_argument("--json", action="store_true")
    la.epilog = "After --, the script's own arguments; the words $REEL_RUN_DIR in them are the folder that comes back."
    j = sub.add_parser("job", help="a job's state, exit code and the end of its log, by job id or by the request_id it was started with")
    j.add_argument("id")
    rl = sub.add_parser("relaunch", help="rent again for the machines of a launch that never started, with the code, plan and "
                                         "launch name the first launch saved; rents only with --confirm-spend")
    rl.add_argument("request_id", help="a launch's request_id, or the one a launch with --shards was started with")
    rl.add_argument("--confirm-spend", action="store_true")
    g = sub.add_parser("group", help="the machines of a launch with --shards, together: states, spend, and whether they can be compared")
    g.add_argument("request_id")
    t = sub.add_parser("terminate", help="end a rented machine by the cluster name its launch gave it, and stop its launch job")
    t.add_argument("cluster")
    t.add_argument("--request-id", default=None)
    ex = sub.add_parser("extend", help="update time, budget, or hang-guard limits on a running Hyperbolic rental within owner ceilings")
    ex.add_argument("cluster", help="cluster name from your launch record (e.g. reel-1a2b3c4d)")
    ex.add_argument("--max-hours", type=float, default=None, help="new absolute wall-clock limit in hours from launch start")
    ex.add_argument("--budget", type=float, default=None, help="new absolute budget cap in USD from launch start")
    ex.add_argument("--hang-minutes", type=float, default=None, metavar="MINUTES", help="new absolute hang-guard threshold in minutes")
    ex.add_argument("--reason", required=True, help="short explanation recorded in launch and watch audit logs")
    ex.add_argument("--confirm-spend", action="store_true", help="required (with REEL_ALLOW_SPEND=1) when raising max_hours or budget")
    ex.add_argument("--wait-seconds", type=float, default=15.0, help="seconds to wait for watcher ack (default 15)")
    r = sub.add_parser("register", help="register a circuitreel run directory")
    r.add_argument("path")
    r.add_argument("--name", default=None)
    argv = list(sys.argv[1:] if argv is None else argv)
    script_args = []
    if argv[:1] == ["launch"] and "--" in argv:                  # what follows -- belongs to the script, whatever it looks like
        cut = argv.index("--")
        argv, script_args = argv[:cut], argv[cut + 1:]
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
    elif a.cmd == "conditions":
        import json
        from . import runs, track
        from .index import Index
        try:
            reply = track.conditions(Index(), a.target, a.tracker, a.project, a.name, a.tracking_uri)
        except runs.ReelError as e:
            print(f"reel: {e}", file=sys.stderr)
            return 2
        print(json.dumps(reply, indent=1, default=str))
        return 0 if reply["check"]["comparable"] and not reply["failed"] else 1
    elif a.cmd == "inspect":
        import json
        from circuitreel import describe
        try:
            report = describe.inspect(a.spec, revision=a.revision, base=a.base)
        except describe.InspectError as e:
            print(f"reel: {e}", file=sys.stderr)
            return 2
        print(json.dumps(report, indent=1) if a.json else describe.text(report))
        return 0
    elif a.cmd in ("launch", "job", "group", "terminate", "relaunch", "extend"):
        import json
        from . import jobs, orchestrate, runs
        from .index import Index
        index = Index()
        try:
            if a.cmd == "launch":
                out = orchestrate.launch(index, a.request_id, a.gpu, a.max_hours, a.budget, script=a.script, template=a.template,
                                         args=script_args, cloud=a.cloud, weights=a.weights, confirm_spend=a.confirm_spend,
                                         usd_per_hour=a.usd_per_hour, probe=a.probe, files=a.file or None,
                                         packages=a.package or None, shards=a.shards, pass_env=a.pass_env or None,
                                         check_args=a.check_arg, check_here=a.check_here, skip_preflight=a.skip_preflight,
                                         uploads=a.upload or None, requirements=a.requirements, pins=a.pin or None,
                                         workers=a.workers, merge_args=a.merge_arg, hang_minutes=a.hang_minutes,
                                         smoke=a.smoke, smoke_timeout=a.smoke_timeout, smoke_python=a.smoke_python,
                                         no_smoke=a.no_smoke, no_smoke_reason=a.no_smoke_reason)
                reply = out.model_dump(by_alias=True)
                for plan in [reply["plan"]] + list(reply["plan"].get("launches") or []):     # long, and in launch-plan.json
                    plan.pop("setup", None)
                    plan.pop("task_yaml", None)
            elif a.cmd == "job":
                row = index.job(job_id=a.id) or index.job(request_id=a.id)
                if row is None:
                    raise runs.ReelError(f"no job has the id or the request_id {a.id!r}")
                reply = jobs._shape(jobs.resolve(index, row), tail=True).model_dump(by_alias=True)
            elif a.cmd == "group":
                reply = orchestrate.launch_group(index, a.request_id)
            elif a.cmd == "relaunch":
                reply = orchestrate.relaunch(index, a.request_id, a.confirm_spend)
            elif a.cmd == "extend":
                reply = orchestrate.extend(
                    index,
                    a.cluster,
                    max_hours=a.max_hours,
                    budget_usd=a.budget,
                    hang_minutes=a.hang_minutes,
                    reason=a.reason,
                    confirm_spend=a.confirm_spend,
                    wait_seconds=a.wait_seconds,
                )
            else:
                import uuid
                reply = orchestrate.terminate(index, a.cluster, a.request_id or f"terminate-{a.cluster}-{uuid.uuid4().hex[:6]}").model_dump(by_alias=True)
        except runs.ReelError as e:
            print(f"reel: {e}", file=sys.stderr)
            return 2
        print(json.dumps(reply, indent=1, default=str))
        if a.cmd == "extend" and reply.get("partial"):
            return 1
        return 0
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
