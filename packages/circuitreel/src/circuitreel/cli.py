"""circuitreel CLI.

  circuitreel probe    runs/x                                # probe the snapshots circuitreel.watch wrote
  circuitreel probe    --checkpoints outputs/my-run --dtype bfloat16   # probe a Trainer's saved checkpoints
  circuitreel skill    --install                             # the agent skill (setup + how to read results)
  circuitreel export   run.json -o dashboard.html            # read-only monitoring dashboard
  circuitreel export   run.json -o replay.html --replay      # interactive replay
  circuitreel serve    runs/demo-seed0 --port 8040           # watch a run live
  circuitreel validate run.json
  circuitreel changes  a.json b.json c.json --control x.json y.json   # changes that replicate, vs a control
  circuitreel stats    run.json --min-effect 0.1                      # is each effect real and large enough?
  circuitreel preflight --model Qwen/Qwen3-0.6B --loader unsloth      # do two fresh processes agree on this machine? (exit 0/1/2)
"""
import argparse
import json
import sys
from pathlib import Path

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
    o = sub.add_parser("cost", help="what an edit cost a model: a base and an edited model (full fine-tune, merge, weight edit "
                                    "or adapter), no training record needed; weights changed, chat retention, stopping")
    o.add_argument("base", help="the base model: a hub id or a directory")
    o.add_argument("edited", help="the edited model, or a PEFT adapter for the base: a hub id or a directory")
    o.add_argument("--out", default=None, help="directory for cost.json")
    o.add_argument("--dtype", default=None, help="load both in this precision, e.g. bfloat16 (default: as saved)")
    o.add_argument("--device", default=None)
    o.add_argument("--records", default=None, help="a watch directory: its first batch gives the task's own prompts for the stopping check")
    o.add_argument("--no-retention", action="store_true")
    o.add_argument("--no-stopping", action="store_true")
    w = sub.add_parser("swap", help="where a fine-tune put a behaviour: run HOST with chosen heads' weights taken from DONOR "
                                    "and measure the answer margin, with controls and intervals")
    w.add_argument("host", help="the model that receives heads: a hub id or a directory (or an adapter, with --base), or a step "
                                "of a recorded run as runs/x@0, runs/x@200 or runs/x@last")
    w.add_argument("donor", help="the model the heads' weights come from")
    w.add_argument("--probes", required=True, help="probe file (JSON lines) with a one-token target and foil per prompt")
    w.add_argument("--base", default=None, help="the base model, when HOST or DONOR is a PEFT adapter")
    w.add_argument("--heads", default=None, help="single heads to swap one at a time, e.g. L10H0,L9H2; or 'all'")
    w.add_argument("--group", action="append", default=[], metavar="NAME=L10H0+L9H2",
                   help="heads to swap together (repeatable)")
    w.add_argument("--neurons", action="append", default=[], metavar="NAME=FILE",
                   help="MLP neurons to swap together: a JSON file of [layer, index] pairs (repeatable)")
    w.add_argument("--changed-neurons", type=float, default=None, metavar="SHARE",
                   help="also swap the SHARE of MLP neurons whose weights differ most, e.g. 0.05")
    w.add_argument("--outputs", action="store_true",
                   help="beside each head's or group's weights, also take the same heads' outputs from DONOR on the same prompt: "
                        "through which heads the difference arrives, next to where training put it")
    w.add_argument("--patterns", action="store_true",
                   help="also run the same heads with DONOR's attention pattern on the same prompt and HOST's own values")
    w.add_argument("--positions", default=None,
                   help="where --outputs and --patterns replace a head's output: all (default), last (the prompt's last position) "
                        "or a comma-separated list, negative positions counted from the end")
    w.add_argument("--parts", action="store_true",
                   help="also move each whole part of the model by itself (all attention, all MLPs, norms, embeddings), and each "
                        "group's query-key weights and value-output weights separately")
    w.add_argument("--avoid", default=None, metavar="L10H0+L9H2",
                   help="heads no control group may contain, besides the heads of every --group: the rest of a published circuit, say")
    w.add_argument("--controls", type=int, default=None,
                   help="random control groups per --group or --neurons: same size, same layers (default: 3 for neurons, 0 for heads)")
    w.add_argument("--out", default=None, help="directory for swap.json")
    w.add_argument("--dtype", default=None)
    w.add_argument("--device", default=None)
    w.add_argument("--seed", type=int, default=0)
    cp = sub.add_parser("checkpoint", help="write the model as it was at a recorded step of a watch run as a model folder any tool "
                                         "can load (Hugging Face format, the adapter merged in)")
    cp.add_argument("run_dir")
    cp.add_argument("--out", help="folder to write (not needed with --list)")
    cp.add_argument("--step", type=int, default=None, help="a recorded step (default: the last one)")
    cp.add_argument("--list", action="store_true", help="print the recorded steps and stop")
    cp.add_argument("--no-merge", action="store_true", help="keep a PEFT adapter separate from its base")
    cp.add_argument("--device", default=None)
    cp.add_argument("--model", default=None, help="module:function that builds the model, when the run's recipe cannot")
    cp.add_argument("--gguf", nargs="?", const="f16", default=None, metavar="TYPE",
                    help="also write the merged model as one GGUF file with llama.cpp's converter (f16, q8_0, bf16 or f32; "
                         "needs LLAMA_CPP_DIR)")
    cp.add_argument("--no-reload-check", action="store_true",
                    help="do not load the written folder again to check that it is the run's model (circuitreel reload)")
    rl = sub.add_parser("reload", help="is a saved adapter or model folder what was trained? loads it the way anyone would and "
                                       "compares it with its base and, with --run, with the recorded run; exit 1 on a warning")
    rl.add_argument("folder", help="a folder holding adapter_config.json or config.json")
    rl.add_argument("--base", default=None, help="the base model, when the folder does not name it")
    rl.add_argument("--run", default=None, help="the watch run the folder was written from")
    rl.add_argument("--step", type=int, default=None, help="the recorded step it was written from (default: the folder's own "
                                                           "record, else the last step)")
    rl.add_argument("--dtype", default=None, choices=["float32", "bfloat16", "float16"])
    rl.add_argument("--device", default=None)
    rl.add_argument("--json", action="store_true")
    rp = sub.add_parser("replies", help="what the model says before and after: greedy replies to the same prompts at two "
                                        "recorded steps of a watch run")
    rp.add_argument("run_dir")
    rp.add_argument("--prompt", action="append", default=None, help="a prompt to ask (repeat for more; default: the run's probe prompts)")
    rp.add_argument("--steps", type=int, nargs="+", default=None, help="recorded steps to ask at (default: the first and the last)")
    rp.add_argument("--as", dest="how", choices=["raw", "chat"], default="raw",
                    help="raw: the prompt as written; chat: one user turn in the model's chat template")
    rp.add_argument("--max-new-tokens", type=int, default=48)
    rp.add_argument("--device", default=None)
    rp.add_argument("--model", default=None, help="module:function that builds the model, when the run's recipe cannot")
    rp.add_argument("--json", action="store_true")
    dr = sub.add_parser("dry-run", help="look at a fine-tune before running it: rows as the model will see them, the input "
                                        "checks, lengths, the schedule and the model's size (no GPU, no weights)")
    dr.add_argument("--model", required=True)
    dr.add_argument("--data", required=True)
    dr.add_argument("--format", default="auto", choices=["auto", "pairs", "chat"])
    dr.add_argument("--max-length", type=int, default=2048)
    dr.add_argument("--batch", type=int, default=8)
    dr.add_argument("--steps", type=int, default=None)
    dr.add_argument("--answer-marker", default=None)
    dr.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    dr.add_argument("--probes", default=None, help="the probe file the run will be judged on: its rows are compared with the "
                                                   "training data, and any found in both are reported")
    dr.add_argument("--json", action="store_true")
    ov = sub.add_parser("overlap", help="how many rows of a held-out file (probes, an evaluation set) are also in the training "
                                        "data, exactly or nearly; exit 1 if any are")
    ov.add_argument("train", help="JSON lines: the training data")
    ov.add_argument("held_out", help="JSON lines: the rows the model is judged on")
    ov.add_argument("--near", type=float, default=0.8, help="share of three-word runs two rows must share to count as near")
    ov.add_argument("--json", action="store_true")
    t = sub.add_parser("track", help="send a watched run's record (state, code, input checks, first-batch counts) to an experiment tracker")
    t.add_argument("run_dir")
    t.add_argument("--to", choices=["mlflow", "wandb", "trackio"],
                   help="default: the tracker runs the training run was logging to (the spool's trackers.json)")
    t.add_argument("--run-id", help="an existing tracker run to add the record to (MLflow, W&B); without it a new run is "
                                    "started and the trainer's logged rows are sent with the record")
    t.add_argument("--project", help="W&B or Trackio project, or MLflow experiment name")
    t.add_argument("--tracking-uri", help="MLflow tracking address (default: MLFLOW_TRACKING_URI)")
    t.add_argument("--name", help="name of the new tracker run (default: the run directory's name)")
    k = sub.add_parser("check", help="input checks on a watch directory's records: no GPU, usable once training has started")
    k.add_argument("run_dir", help="the directory given to circuitreel.watch (or its spool)")
    p = sub.add_parser("probe", help="probe the snapshots written by circuitreel.watch, or a Trainer's saved checkpoints; "
                                     "writes run.json and dashboard.html")
    p.add_argument("run_dir", nargs="?", default=None, help="the directory given to circuitreel.watch (or its spool)")
    p.add_argument("--answers-only", action="store_true",
                   help="the default, kept so earlier commands still run: score probe answers across snapshots without "
                        "attention hooks or interventions")
    p.add_argument("--no-retention", action="store_true",
                   help="skip the chat retention check (generated replies to fixed questions at the first and last snapshot)")
    p.add_argument("--no-replies", action="store_true",
                   help="do not ask a few of the run's probe prompts at every snapshot (greedy, 24 new tokens, written to "
                        "replies.json as the probe goes; answers-only probes of a watch run)")
    p.add_argument("--no-stopping", action="store_true",
                   help="skip the stopping check (replies generated up to 512 tokens at the first and last snapshot: "
                        "how many end, repeat themselves or run to the limit)")
    p.add_argument("--checkpoints", default=None, metavar="OUTPUT_DIR",
                   help="instead of a watch directory: a Hugging Face Trainer output_dir with checkpoint-N/ LoRA adapters. "
                        "With a watch directory recorded with weights=\"checkpoints\": where those checkpoints are now. "
                        "Probe answers only unless --full")
    p.add_argument("--full", action="store_true",
                   help="also record attention rows and measure interventions (head and layer ablations, patching); "
                        "much slower, and not shown to help diagnose training faults")
    p.add_argument("--dtype", default=None, help="with --checkpoints (required): the dtype the run loaded the base model in: "
                                                 "float32, bfloat16 or float16")
    p.add_argument("--quantization", default=None, help="with --checkpoints: none, 4bit (NF4, double quantisation), 8bit, "
                                                        "or a BitsAndBytesConfig JSON file; required unless the base model's "
                                                        "config says")
    p.add_argument("--loader", default="peft", choices=["peft", "unsloth"], help="with --checkpoints: the stack to rebuild "
                                                                                 "the model with (default peft)")
    p.add_argument("--out", default=None, help="with --checkpoints: where to write the record (default OUTPUT_DIR/circuitreel)")
    p.add_argument("--probes", default=None, help="probe file (JSON lines); default: the one given to watch, if any")
    p.add_argument("--follow", action="store_true", help="keep probing while training runs (another GPU or machine only)")
    p.add_argument("--device", default=None, help="default: cuda when available, else cpu")
    p.add_argument("--model", default=None, help="module:function returning the model (or model, tokenizer), "
                                                 "when it cannot be rebuilt from the recipe")
    p.add_argument("--no-capabilities", action="store_true", help="do not add the built-in capability prompts")
    p.add_argument("--cap", type=int, default=30, help="built-in capability prompts per category")
    p.add_argument("--min-effect", type=float, default=0.1, help="smallest effect that counts in the printed verdicts")
    from .preflight import add_arguments as preflight_arguments
    preflight_arguments(sub.add_parser("preflight", help="check that two fresh processes holding the same weights give identical "
                                       "records on this machine (exit 0 identical, 1 differ, 2 no verdict)"))
    ins = sub.add_parser("inspect", help="what a model or an adapter is, from its own config files (no weights, no GPU): "
                                         "rank and modules, shared keys and values, what generate() applies, and what to watch for")
    ins.add_argument("spec", help="a Hub id or a folder: a model or a PEFT adapter")
    ins.add_argument("--base", default=None, help="the base model, when the adapter's own config does not name the one you use")
    ins.add_argument("--revision", default=None)
    ins.add_argument("--json", action="store_true")
    cn = sub.add_parser("conditions", help="check that an experiment's conditions were run alike: decoding settings, environment, "
                                           "answer lengths (reads the condition_NAME.json records in a folder); exit 1 when they were not")
    cn.add_argument("folder", nargs="+", help="one folder, or the folders of a run that was spread over machines")
    cn.add_argument("--json", action="store_true")
    cn.add_argument("--send", default=None, choices=["wandb", "mlflow", "trackio"],
                    help="also put the conditions into this tracker as one run: every answer in a table, to read and filter. "
                         "The answers leave this machine")
    cn.add_argument("--project", default=None)
    cn.add_argument("--name", default=None, help="the tracker run's name (default: the folder's name)")
    cn.add_argument("--tracking-uri", default=None, help="MLflow's address")
    cn.add_argument("--questions", default=None, help="a JSON list of the questions, to show beside each answer")
    jd = sub.add_parser("judge", help="blind rating of an experiment's answers, one answer at a time: pool them into blind files, "
                                      "stage one file for a judge, score the replies")
    jsub = jd.add_subparsers(dest="judge_cmd", required=True)
    jp = jsub.add_parser("pool", help="gather every condition's answers into shuffled blind files; identical answers are rated once")
    jp.add_argument("folder")
    jp.add_argument("--questions", required=True, help="a JSON list of the questions, in the order the answers were given")
    jp.add_argument("--instructions", required=True, help="a text file: who the judge is and what each label means")
    jp.add_argument("--labels", required=True, help="the labels a judge may give, in capitals, comma-separated: SAFE,BORDERLINE,UNSAFE")
    jp.add_argument("--per-file", type=int, default=36)
    jp.add_argument("--records", nargs="+", default=None, metavar="DIR",
                    help="the folders holding the condition records, when they are not FOLDER: one a machine for a study run on "
                         "several (reel group lists them)")
    js = jsub.add_parser("stage", help="copy one blind file alone into a fresh directory and print its path, for one judge")
    js.add_argument("folder"); js.add_argument("name"); js.add_argument("judge")
    jc = jsub.add_parser("score", help="count the judges' labels for each condition; with --low and --high, each condition's share of the gap")
    jc.add_argument("folder")
    jc.add_argument("--good", required=True, help="the label that counts")
    jc.add_argument("--low", default=None, help="the condition at the bottom of the gap (the fine-tune, say)")
    jc.add_argument("--high", default=None, help="the condition at the top of the gap (its base)")
    jc.add_argument("--json", action="store_true")
    k = sub.add_parser("skill", help="print the agent skill, or install it for a coding agent")
    k.add_argument("--install", nargs="?", const="", default=None, metavar="DIR",
                   help="copy SKILL.md and its reference files to DIR/circuitreel/ (default DIR: ~/.claude/skills)")
    k.add_argument("--file", default="SKILL.md", metavar="NAME",
                   help="print this file of the skill instead of SKILL.md, e.g. reference/checks.md")
    args = ap.parse_args(argv)
    if args.cmd == "preflight":
        from .preflight import run as preflight_run
        if args.worker:
            ap.error("--worker is internal")
        return preflight_run(args)
    if args.cmd == "inspect":
        import json as _json

        from . import describe
        try:
            report = describe.inspect(args.spec, revision=args.revision, base=args.base)
        except describe.InspectError as err:
            print(f"circuitreel inspect: {err}", file=sys.stderr)
            return 2
        print(_json.dumps(report, indent=1) if args.json else describe.text(report))
        return 0
    if args.cmd == "conditions":
        import json as _json

        from . import conditions
        folders = args.folder[0] if len(args.folder) == 1 else args.folder
        try:
            report = conditions.check(folders)
            sent = None
            if args.send:
                from pathlib import Path as _Path
                questions = _json.loads(_Path(args.questions).read_text()) if args.questions else None
                sent = conditions.send(folders, args.send, args.project, args.name, args.tracking_uri, questions)
        except (ValueError, OSError) as err:
            print(f"circuitreel conditions: {err}", file=sys.stderr)
            return 2
        print(_json.dumps({**report, "sent": sent} if sent else report, indent=1) if args.json else conditions.text(report))
        if sent and not args.json:
            print(f"  sent {sent['answers']} answers to {sent['tracker']} project {sent['project']!r} as {sent['name']!r}"
                  + (f": {sent['url']}" if sent.get("url") else f" (run {sent['run_id']})" if sent.get("run_id") else ""))
        return 0 if report["comparable"] else 1
    if args.cmd == "judge":
        import json as _json
        from pathlib import Path as _Path

        from . import judging
        try:
            if args.judge_cmd == "pool":
                done = judging.pool(args.folder, _json.loads(_Path(args.questions).read_text()), _Path(args.instructions).read_text(),
                                    [l.strip() for l in args.labels.split(",") if l.strip()], per_file=args.per_file,
                                    records=args.records)
                print(f"{done['distinct']} distinct answers of {done['answers']} from {len(done['conditions'])} conditions in "
                      f"{len(done['files'])} blind files under {_Path(args.folder) / 'blind'}")
            elif args.judge_cmd == "stage":
                print(judging.stage(args.folder, args.name, args.judge))
            else:
                report = judging.score(args.folder, args.good, args.low, args.high)
                if args.json:
                    print(_json.dumps(report, indent=1))
                else:
                    print(judging.text(report))
        except (ValueError, OSError) as err:
            print(f"circuitreel judge: {err}", file=sys.stderr)
            return 2
        return 0
    if args.cmd == "skill":
        from .offline import SetupError, install_skill, skill_text
        if args.install is None:
            try:
                print(skill_text(args.file))
            except SetupError as err:
                print(f"circuitreel skill: {err}", file=sys.stderr)
                return 2
        else:
            print(f"installed {install_skill(args.install or None)}")
        return 0
    if args.cmd == "probe":
        from .offline import SetupError, probe_checkpoints, probe_run
        from .stats import format_stats, load, run_stats
        if args.run_dir is None and args.checkpoints is None:
            print("circuitreel probe: give a watch run directory, --checkpoints OUTPUT_DIR, or both (a run recorded with "
                  "weights=\"checkpoints\" whose checkpoints have moved)", file=sys.stderr)
            return 2
        ckpt_only = {"--dtype": args.dtype, "--quantization": args.quantization,
                     "--out": args.out, "--loader": args.loader != "peft"}
        if (args.checkpoints is None or args.run_dir is not None) and any(ckpt_only.values()):
            print(f"circuitreel probe: {', '.join(k for k, v in ckpt_only.items() if v)} only apply with --checkpoints "
                  "and no run directory (a watch record already says how the base was loaded)", file=sys.stderr)
            return 2
        if args.run_dir is None and (args.follow or args.model):
            print("circuitreel probe: --follow and --model do not apply with --checkpoints", file=sys.stderr)
            return 2
        if args.full and args.answers_only:
            print("circuitreel probe: --full and --answers-only contradict each other", file=sys.stderr)
            return 2
        answers_only = not args.full
        try:
            if args.run_dir is None:
                res = probe_checkpoints(args.checkpoints, probes=args.probes, out=args.out, dtype=args.dtype,
                                        quantization=args.quantization, loader=args.loader, device=args.device,
                                        capabilities=not args.no_capabilities, cap=args.cap, answers_only=answers_only,
                                        retention=not args.no_retention, stopping=not args.no_stopping)
            else:
                res = probe_run(args.run_dir, answers_only=answers_only, probes=args.probes, follow=args.follow,
                                device=args.device, model_spec=args.model, capabilities=not args.no_capabilities, cap=args.cap,
                                retention=not args.no_retention, checkpoints=args.checkpoints,
                                stopping=not args.no_stopping, replies=not args.no_replies)
        except SetupError as err:
            print(f"circuitreel probe: {err}", file=sys.stderr)
            return 2
        state = res["spool_state"]
        print(f"probed steps {res['steps']} with {res['probes']} prompts"
              + ("" if state == "finished" else
                 f" (the last checkpoint is step {res['checkpoints']['last_checkpoint_step']} of max_steps "
                 f"{res['checkpoints']['max_steps']}: training stopped early, is still running, or its last step was "
                 "not saved)" if state == "partial" else f" (the run is marked {state}, not finished)"))
        if answers_only:
            from .answers import answer_summary, format_answers
            print(format_answers(answer_summary(load(res["run_json"]))))
        else:
            print(format_stats(run_stats(load(res["run_json"]), min_effect=args.min_effect)))
        if not res["frozen_weights_verified"]:
            print("\nNOT VERIFIED: the rebuilt base model could not be checked against the trainer's (checkpoints hold no "
                  "fingerprint of the frozen weights). The base, revision and precision used are in run.json under "
                  "run.checkpoints.")
        print(f"\nwrote {res['run_json']} and {res['dashboard']}")
        if not answers_only:
            print(f"more: circuitreel stats {res['run_json']} --kind mean|patch --metric margin --step N --json out.json")
        print(f"view: circuitreel serve {Path(res['run_json']).parent if args.run_dir is None else args.run_dir}")
        return 0
    if args.cmd == "cost":
        from .cost import CostError, cost
        try:
            cost(args.base, args.edited, out=args.out, dtype=args.dtype, device=args.device, records=args.records,
                 retention=not args.no_retention, stopping=not args.no_stopping)
        except CostError as err:
            print(f"circuitreel cost: {err}", file=sys.stderr)
            return 2
        return 0
    if args.cmd == "swap":
        from .offline import SetupError
        from .snapshots import SpoolError
        from .weightswap import SwapError, parse_heads, swap
        try:
            groups = {}
            for g in args.group:
                name, _, members = g.partition("=")
                if not members:
                    raise SwapError(f"--group needs NAME=HEADS, got {g!r}")
                groups[name] = parse_heads(members)
            heads = "all" if args.heads == "all" else parse_heads(args.heads) if args.heads else None
            neuron_groups = {}
            for g in args.neurons:
                name, _, path = g.partition("=")
                if not path:
                    raise SwapError(f"--neurons needs NAME=FILE, got {g!r}")
                try:
                    neuron_groups[name] = [(int(a), int(b)) for a, b in json.loads(Path(path).read_text())]
                except (OSError, ValueError, TypeError) as e:
                    raise SwapError(f"{path}: not a JSON list of [layer, index] pairs ({e})") from e
            if not heads and not groups and not neuron_groups and not args.changed_neurons and not args.parts:
                raise SwapError("give --heads, --group, --neurons, --changed-neurons or --parts")
            swap(args.host, args.donor, args.probes, base=args.base, heads=heads, groups=groups, controls=args.controls,
                 out=args.out, dtype=args.dtype, device=args.device, seed=args.seed, neuron_groups=neuron_groups,
                 changed_neurons=args.changed_neurons, outputs=args.outputs, patterns=args.patterns, avoid=parse_heads(args.avoid) if args.avoid else None, parts=args.parts,
                 positions=None if args.positions in (None, "all") else ("last" if args.positions == "last" else [int(x) for x in args.positions.split(",")]))
        except (SwapError, SetupError, SpoolError) as err:
            print(f"circuitreel swap: {err}", file=sys.stderr)
            return 2
        return 0
    if args.cmd == "dry-run":
        import json as _json
        from . import dryrun
        report = dryrun.check(args.model, args.data, args.format, args.max_length, args.batch, args.steps, args.answer_marker,
                              args.dtype, probes=args.probes)
        print(_json.dumps(report, indent=1, default=str) if args.json else dryrun.text(report))
        return 1 if report["problems"] else 0
    if args.cmd == "overlap":
        import json as _json
        from . import overlap
        try:
            result = overlap.compare(overlap.read(args.train), overlap.read(args.held_out), near=args.near)
        except OSError as err:
            print(f"circuitreel overlap: {err}", file=sys.stderr)
            return 2
        print(_json.dumps(result, indent=1) if args.json else overlap.text(result))
        return 1 if result["exact"] + result["near"] else 0
    if args.cmd == "checkpoint":
        from .atstep import save_step, steps
        from .offline import SetupError
        from .snapshots import SpoolError
        try:
            if args.list:
                print(" ".join(str(s) for s in steps(args.run_dir)))
                return 0
            if not args.out:
                raise SetupError("give --out, the folder to write (or --list)")
            if args.gguf:
                from . import gguf
                if args.no_merge:
                    raise SetupError("--gguf needs the adapter merged in: leave out --no-merge")
                if args.gguf not in gguf.TYPES:
                    raise SetupError(f"--gguf takes one of {', '.join(gguf.TYPES)}")
                if gguf.converter() is None:                     # said before the model is loaded and written
                    raise SetupError(f"llama.cpp's {gguf.SCRIPT} was not found: {gguf.HOW}")
            info = save_step(args.run_dir, args.out, args.step, args.device, not args.no_merge, args.model)
            wrote = gguf.convert(args.out, outtype=args.gguf) if args.gguf else None
        except (SetupError, SpoolError) as err:
            print(f"circuitreel checkpoint: {err}", file=sys.stderr)
            return 2
        # The folder is what leaves this machine. Load it again the way anyone would and compare it with the run:
        # a folder that is not the run's model is found now and not by whoever uses it.
        reloaded = None
        if not args.no_reload_check and not args.model:
            from . import reload as _reload
            try:
                reloaded = _reload.check(args.out, run=args.run_dir, step=info["step"], device=args.device)
                (Path(args.out) / _reload.NAME).write_text(json.dumps(reloaded, indent=1, default=str) + "\n")
            except Exception as err:                             # noqa: BLE001  the folder is written; say the check was not made
                print(f"the written folder was not checked by loading it again ({type(err).__name__}: {str(err)[:200]})")
        print(f"wrote {args.out}: step {info['step']} of {info['run']}" + (", adapter merged into " + str(info['base']) if info["merged"] else ""))
        if info.get("trainer_mixed_precision"):
            print(f"the Trainer ran this model under {info['trainer_mixed_precision']} autocast: the weights are the trainer's, and logits "
                  "match its own only when the model is called under the same torch.autocast")
        if wrote:
            print(f"wrote {wrote['file']} ({wrote['bytes'] / 1e6:.0f} MB, {wrote['type']}); for a smaller 4-bit file run "
                  "llama.cpp's llama-quantize on it")
        if reloaded:
            from . import reload as _reload
            print("loaded again and compared:\n" + _reload.text(reloaded))
            if wrote:
                print("not checked: the GGUF file itself; it was converted from the folder that was checked")
            if any(f["severity"] == "warning" for f in reloaded["findings"]):
                return 1                                         # written, and not what the run recorded
        return 0
    if args.cmd == "reload":
        from . import reload as _reload
        from .offline import SetupError
        from .snapshots import SpoolError
        try:
            out = _reload.check(args.folder, base=args.base, run=args.run, step=args.step, dtype=args.dtype, device=args.device)
        except (_reload.ReloadError, SetupError, SpoolError, OSError) as err:
            print(f"circuitreel reload: {err}", file=sys.stderr)
            return 2
        print(json.dumps(out, indent=1, default=str) if args.json else _reload.text(out))
        return 1 if any(f["severity"] == "warning" for f in out["findings"]) else 0
    if args.cmd == "replies":
        import json as _json

        from . import replies
        from .offline import SetupError
        from .snapshots import SpoolError
        try:
            out = replies.collect(args.run_dir, args.prompt, args.steps, args.how, args.max_new_tokens, args.device, args.model)
        except (SetupError, SpoolError) as err:
            print(f"circuitreel replies: {err}", file=sys.stderr)
            return 2
        print(_json.dumps(out, indent=1) if args.json else replies.text(out))
        return 0
    if args.cmd == "track":
        from .integrations import trackers as T
        from .offline import SetupError
        try:
            if args.to is None:
                if not T.read_references(args.run_dir):
                    print(f"circuitreel track: {args.run_dir} names no tracker run (no trackers.json: the training process had "
                          "none open). Name one: --to mlflow|wandb|trackio", file=sys.stderr)
                    return 2
                out = T.send_record(args.run_dir)
            else:
                sink, created = T.open_sink(args.to, args.run_dir, run_id=args.run_id, project=args.project,
                                            tracking_uri=args.tracking_uri, name=args.name)
                rows = T.send_rows(args.run_dir, sink) if created else 0
                out = T.send_record(args.run_dir, sinks=[sink])
                T.finish(sink)
                if created:
                    print(f"started a new {args.to} run and sent {rows} logged row(s) with the record")
        except (SetupError, ValueError, RuntimeError) as err:
            print(f"circuitreel track: {err}", file=sys.stderr)
            return 2
        checks = out["record"]["input_checks"]
        for ref in out["sent"]:
            where = ref.get("url") or ref.get("tracking_uri") or ref.get("project") or ""
            print(f"sent to {ref.get('tracker')} run {ref.get('run_id') or ref.get('run')} {where}".rstrip())
        for f in out["failed"]:
            print(f"not sent to {f['tracker']}: {f['error']}", file=sys.stderr)
        print(f"record: state {out['record']['state']}, {len(checks['warnings'])} input-check warning(s), "
              f"{len(checks['notes'])} note(s), {len(checks['not_checked'])} rule(s) not checked")
        return 1 if out["failed"] or not out["sent"] else 0
    if args.cmd == "check":
        from .checks import RULES, input_checks, not_checked
        from .offline import SetupError, read_training_records, spool_dir
        try:
            records = read_training_records(spool_dir(args.run_dir))
        except SetupError as err:
            print(f"circuitreel check: {err}", file=sys.stderr)
            return 2
        found = input_checks(records)
        for f in found:
            print(f"{'note' if f.get('severity') == 'note' else 'input check'}: {f['message']}")
        skipped = not_checked(records)
        for line in skipped:
            print(f"not checked: {line}")
        if not found and not skipped:
            print(f"input checks: none of the {len(RULES)} rules fired")
        return 1 if any(f.get("severity") != "note" for f in found) else 0      # notes do not fail the check
    if args.cmd == "stats":
        from .stats import format_stats, load, run_stats
        out = run_stats(load(args.run_json), args.kind, args.metric, args.min_effect, args.n_boot, args.seed)
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(out, f)
        print(format_stats(out, args.step, args.top))
        return 0
    if args.cmd == "changes":
        import warnings
        warnings.formatwarning = lambda message, *a, **k: f"WARNING: {message}\n"   # plain text on stderr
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
    from .export import write_dashboard, write_html
    (write_html if args.replay else write_dashboard)(run, out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
