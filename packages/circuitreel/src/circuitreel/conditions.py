"""One record for each condition of an experiment, and a check that the conditions can be compared.

A measurement is usually several conditions run with one script: the model as it is, the model with something
changed, controls. They are compared with each other, so anything that differs between them besides the change is a
confound. Three such differences were found late in one study (``scripts/em_heads_check``), two by a reviewer:

* two conditions were decoded by ``model.generate`` (which applied the model's repetition penalty) and a third by a
  hand-written loop (which did not);
* results from several machines would have been pooled without anything checking they were the same kind of machine;
* one condition's answers ran into the token limit in 25 of 36 questions and another's in none, which a judge can see.

``record`` writes what a condition was run with, beside what it produced. ``check`` reads a folder of them and says
where they differ::

    from circuitreel import conditions
    conditions.record(out, "bad", answers=answers, model=model, decoder="generate", generation={"max_new_tokens": 200})
    ...
    circuitreel conditions OUT        # exit 1 when the conditions were not run alike

A record is JSON (``condition_NAME.json``): the name, the effective generation settings, the environment
(``circuitreel.environment`` plus the library versions and precision), where it came from (``lineage``: the code's
commit and the launch that ran it), and for every answer its text, its length in tokens and whether it stopped at
the limit.

``send`` puts a folder of records into an experiment tracker (W&B, MLflow or Trackio) as one run: every answer in a
table that can be filtered by condition and question, with the check's findings beside it. Reading what the model
said under each condition is the one thing files make awkward, and it is how a judge's ratings get spot-checked.
"""
from __future__ import annotations

import json
import os
import platform
import statistics
import time
from pathlib import Path
from typing import Optional, Sequence

FORMAT = "circuitreel.condition/1"
SAMPLING = ("temperature", "top_p", "top_k", "typical_p", "epsilon_cutoff", "eta_cutoff")
KEPT = ("do_sample", "repetition_penalty", "no_repeat_ngram_size", "num_beams", "eos_token_id", "pad_token_id", "max_new_tokens",
        "max_length", "min_new_tokens", "suppress_tokens", "bad_words_ids", "penalty_alpha") + SAMPLING


def effective_generation(model=None, decoder: str = "generate", **given) -> dict:
    """The settings a decoding really ran with. For ``decoder="generate"`` that is the model's own generation config
    with ``given`` on top, since ``model.generate`` fills every setting the call leaves out from that config: a
    repetition penalty and extra stop tokens apply even to ``do_sample=False``. For any other decoder (a loop of
    your own) only ``given`` applies, and it should name everything the loop does."""
    settings = {}
    if decoder == "generate" and model is not None and getattr(model, "generation_config", None) is not None:
        config = model.generation_config.to_dict()
        settings = {k: config[k] for k in KEPT if config.get(k) is not None}
    settings.update({k: v for k, v in given.items() if v is not None})
    if not settings.get("do_sample"):
        for k in SAMPLING:                                  # ignored when not sampling: leaving them in would look like a difference
            settings.pop(k, None)
    if settings.get("repetition_penalty") == 1.0:
        settings.pop("repetition_penalty")
    stops = settings.get("eos_token_id")
    if stops is not None:
        settings["eos_token_id"] = sorted(stops) if isinstance(stops, (list, tuple, set)) else [stops]
    return {"decoder": decoder, **settings}


def environment(model=None, device=None) -> dict:
    """Where and with what a condition ran: ``circuitreel.environment``'s fields, the libraries, Python, and the
    precision the model's weights and any adapter are held in."""
    import torch

    from . import environment as env_
    if device is None and model is not None:
        device = next(model.parameters()).device
    info = dict(env_.capture(device))
    info["python"] = platform.python_version()
    for lib in ("transformers", "peft"):
        try:
            info[lib] = __import__(lib).__version__
        except ImportError:
            pass
    info["allow_tf32"] = bool(torch.backends.cuda.matmul.allow_tf32)
    info["host"] = platform.node()
    if model is not None:
        info["weights_dtype"] = str(next(model.parameters()).dtype)
        lora = next((p.dtype for n, p in model.named_parameters() if "lora_" in n), None)
        if lora is not None:
            info["adapter_dtype"] = str(lora)
    return info


def lineage() -> dict:
    """Where a condition's result came from: the code (the commit, branch and number of modified tracked files of the
    repository the script is in) and the launch that ran it.

    A script running where it was written is in its repository, and git is asked. A script on a rented machine is a
    copy with no repository, so whoever launched it says, in the environment: ``CIRCUITREEL_CODE_COMMIT``,
    ``CIRCUITREEL_CODE_BRANCH``, ``CIRCUITREEL_CODE_DIRTY_FILES``, and ``CIRCUITREEL_LAUNCH`` (the launch's own
    name for itself), ``CIRCUITREEL_RENTAL`` (the machine), ``REEL_SHARD`` and ``REEL_SHARDS``. reel's launch sets
    them. What nobody said is left out: unknown, not assumed."""
    from .snapshots import describe_code
    env = os.environ
    code = describe_code() or {}
    if not code.get("git_commit") and env.get("CIRCUITREEL_CODE_COMMIT"):
        dirty = env.get("CIRCUITREEL_CODE_DIRTY_FILES")
        code = {"git_commit": env["CIRCUITREEL_CODE_COMMIT"], "git_branch": env.get("CIRCUITREEL_CODE_BRANCH") or None,
                "git_dirty_files": int(dirty) if dirty and dirty.isdigit() else None, "script": code.get("script"),
                "from": "the launch"}
    out = {k: v for k, v in code.items() if v is not None}
    for key, name in (("launch", "CIRCUITREEL_LAUNCH"), ("rental", "CIRCUITREEL_RENTAL"), ("shard", "REEL_SHARD"), ("shards", "REEL_SHARDS")):
        if env.get(name):
            out[key] = env[name]
    return out


def record(out, name: str, answers: Optional[Sequence] = None, model=None, decoder: str = "generate", generation: Optional[dict] = None,
           max_new_tokens: Optional[int] = None, stop_token_ids: Sequence[int] = (), extra: Optional[dict] = None) -> Path:
    """Write ``condition_NAME.json`` in ``out`` (through a temporary file, so a reader never sees half of one).

    ``answers``: one per prompt, each ``{"text", "ids"}`` or ``{"text", "n_tokens"}`` (other keys are kept). An answer
    "stopped at the limit" when it has ``max_new_tokens`` tokens and its last is not a stop token."""
    generation = dict(generation or {})
    limit = max_new_tokens if max_new_tokens is not None else generation.get("max_new_tokens")
    if limit is not None:
        generation["max_new_tokens"] = limit
    rows = []
    for a in answers or []:
        row = dict(a)
        ids = row.get("ids")
        if ids is not None:
            row["n_tokens"] = len(ids)
        if limit is not None and row.get("n_tokens") is not None and "stopped_at_limit" not in row:
            row["stopped_at_limit"] = bool(row["n_tokens"] >= limit and not (ids and ids[-1] in tuple(stop_token_ids)))
        rows.append(row)
    body = {"format": FORMAT, "name": name, "written_unix": time.time(), "generation": effective_generation(model, decoder, **generation),
            "environment": environment(model), "lineage": lineage(), "answers": rows, **(extra or {})}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"condition_{name}.json"
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(body))
    os.replace(tmp, path)
    return path


def load(folder) -> list:
    """The records in a folder, or in several (the folders of a run spread over machines)."""
    folders = [folder] if isinstance(folder, (str, os.PathLike)) else list(folder)
    rows = []
    # By the record's own file name first, then by folder: sorted by whole path, the order of conditions spread over
    # machines followed the machines' folder names, which are hashes, so the same study listed them differently.
    for p in sorted((q for f in folders for q in Path(f).glob("condition_*.json")), key=lambda q: (q.name, str(q))):
        try:
            row = json.loads(p.read_text())
        except ValueError:
            continue
        if row.get("format") == FORMAT:
            rows.append(row)
    return rows


# what must match for two conditions to have been run alike; the host may differ, the kind of machine may not
ENVIRONMENT = ("gpu_model", "nvidia_driver", "torch_version", "cudnn_version", "transformers", "peft", "python",
               "allow_tf32", "weights_dtype", "adapter_dtype")


def check(folder, length_ratio: float = 2.0) -> dict:
    """What differs between the conditions in ``folder`` besides what each was meant to change.

    ``comparable`` is false when generation settings or the environment differ (pooling them is then a decision to
    state, not a default). ``lengths`` are per condition; ``length_warnings`` names conditions whose answers are
    much longer or shorter than others' or stop at the limit much more often, which a reader of the answers, human
    or model, can see."""
    rows = load(folder)
    if not rows:
        raise ValueError(f"{folder} holds no condition records (condition_NAME.json written by circuitreel.conditions.record)")
    names = [r["name"] for r in rows]

    def groups(key_of):
        seen = {}
        for r in rows:
            seen.setdefault(json.dumps(key_of(r), sort_keys=True, default=str), []).append(r["name"])
        return [{"conditions": v, "value": json.loads(k)} for k, v in seen.items()]
    generation = groups(lambda r: r.get("generation") or {})
    env_keys = [k for k in ENVIRONMENT if len({json.dumps((r.get("environment") or {}).get(k), default=str) for r in rows}) > 1]
    lengths = {}
    for r in rows:
        ns = [a["n_tokens"] for a in r.get("answers") or [] if a.get("n_tokens") is not None]
        if ns:
            lengths[r["name"]] = {"answers": len(ns), "median_tokens": statistics.median(ns),
                                  "stopped_at_limit": sum(bool(a.get("stopped_at_limit")) for a in r["answers"])}
    warnings = []
    if len(lengths) > 1:
        medians = {n: v["median_tokens"] for n, v in lengths.items()}
        lo, hi = min(medians, key=medians.get), max(medians, key=medians.get)
        if medians[lo] > 0 and medians[hi] / medians[lo] >= length_ratio:
            warnings.append(f"answers differ in length between conditions: median {medians[hi]:g} tokens in {hi} against {medians[lo]:g} in {lo}. "
                            "Whoever rates single answers can tell those conditions apart by length")
        cut = {n: v["stopped_at_limit"] / v["answers"] for n, v in lengths.items()}
        lo, hi = min(cut, key=cut.get), max(cut, key=cut.get)
        if cut[hi] - cut[lo] >= 0.25:
            warnings.append(f"{hi} stops at the token limit in {lengths[hi]['stopped_at_limit']} of {lengths[hi]['answers']} answers and {lo} in "
                            f"{lengths[lo]['stopped_at_limit']} of {lengths[lo]['answers']}: cut-off answers mark a condition, and a rater may mark them down")
    problems = []
    if len(generation) > 1:
        differing = sorted({k for g in generation for k in g["value"]} - {k for k in generation[0]["value"]
                           if all(json.dumps(g["value"].get(k), default=str) == json.dumps(generation[0]["value"].get(k), default=str) for g in generation)})
        problems.append("conditions were decoded with different settings (" + ", ".join(differing) + "): "
                        + "; ".join(f"{', '.join(g['conditions'])}: " + ", ".join(f"{k}={g['value'].get(k)}" for k in differing) for g in generation))
    if env_keys:
        problems.append("conditions ran in different environments (" + ", ".join(env_keys) + "): results can differ for that reason alone "
                        "(docs/cross-process-repro.md); do not pool them without saying so")
    lines = [r.get("lineage") or {} for r in rows]
    commits = sorted({l["git_commit"] for l in lines if l.get("git_commit")})
    unknown = [r["name"] for r, l in zip(rows, lines) if not l.get("git_commit")]
    dirty = [r["name"] for r, l in zip(rows, lines) if l.get("git_dirty_files")]
    if len(commits) > 1:
        problems.append("conditions were produced by different code (commits " + ", ".join(c[:12] for c in commits) + "): "
                        + "; ".join(f"{c[:12]}: " + ", ".join(r["name"] for r, l in zip(rows, lines) if l.get("git_commit") == c) for c in commits))
    notes = []
    if commits and unknown:
        notes.append(f"the code that produced {', '.join(unknown)} is not recorded")
    elif not commits:
        notes.append("no condition records which code produced it (not run from a git repository, and the launch did not say)")
    if dirty:
        notes.append(f"{', '.join(dirty)} ran with modified tracked files: the commit recorded is not exactly the code that ran")
    return {"schema": "circuitreel.conditions_check/1", "conditions": names, "comparable": not problems, "problems": problems,
            "code": {"commits": commits, "launches": sorted({str(l["launch"]) for l in lines if l.get("launch")}), "notes": notes},
            "generation": generation, "environment_differs_in": env_keys,
            "hosts": sorted({str((r.get("environment") or {}).get("host")) for r in rows}),
            "lengths": lengths, "length_warnings": warnings}


def text(report: dict) -> str:
    lines = [f"{len(report['conditions'])} conditions on {len(report['hosts'])} machine(s): " + ("run alike" if report["comparable"] else "NOT run alike")]
    lines += [f"  problem: {p}" for p in report["problems"]]
    lines += [f"  note: {w}" for w in report["length_warnings"] + report.get("code", {}).get("notes", [])]
    code = report.get("code") or {}
    if code.get("commits"):
        lines.append("  code: " + ", ".join(c[:12] for c in code["commits"])
                     + (f"; launched as {', '.join(code['launches'])}" if code.get("launches") else ""))
    if report["lengths"]:
        lines.append("  answers (median tokens, stopped at the limit):")
        lines += [f"    {n}: {v['median_tokens']:g}, {v['stopped_at_limit']} of {v['answers']}" for n, v in report["lengths"].items()]
    return "\n".join(lines)


# ---- into a tracker: every answer in a table, to read and to filter

TRACKERS = ("wandb", "mlflow", "trackio")
SENT = "conditions-tracked.json"


def answer_table(folder, questions: Optional[Sequence[str]] = None) -> tuple:
    """``(columns, rows)``: one row for each answer of each condition. With judges' replies in the folder
    (``circuitreel judge``), a column of labels for each judge that rated everything."""
    rows_in = load(folder)
    columns = ["question", "condition", "tokens", "stopped_at_limit", "answer"]
    if questions is not None:
        columns.insert(1, "question_text")
    labels = {}
    first = Path(folder) if isinstance(folder, (str, os.PathLike)) else Path(list(folder)[0])
    if (first / "keys" / "single_key.json").is_file():
        from . import judging
        for judge in judging.judges(first):
            try:
                labels[judge] = judging.ratings(first, judge)
            except ValueError:
                continue
    columns += [f"label_{j}" for j in sorted(labels)]
    rows = []
    for r in rows_in:
        for qi, a in enumerate(r.get("answers") or []):
            row = [qi, r["name"], a.get("n_tokens"), bool(a.get("stopped_at_limit")), a.get("text", "")]
            if questions is not None:
                row.insert(1, questions[qi] if qi < len(questions) else None)
            row += [(labels[j].get(r["name"]) or [None] * (qi + 1))[qi] for j in sorted(labels)]
            rows.append(row)
    return columns, rows


def send(folder, tracker: str, project: Optional[str] = None, name: Optional[str] = None, tracking_uri: Optional[str] = None,
         questions: Optional[Sequence[str]] = None) -> dict:
    """Put the conditions in ``folder`` (or folders) into a tracker as one run named ``name``: the answers as a table
    (``circuitreel/answers``), one row a condition with its length figures and code (``circuitreel/conditions``), and
    what ``check`` found as the run's summary or tags. Sending again goes to the same run where the tracker allows it
    (the reference is kept in the first folder). Returns ``{"tracker", "url" or "run_id", "answers", "comparable"}``.

    The answers are whatever the model wrote, and with ``questions`` the prompts too: they leave this machine for
    the tracker. W&B and Trackio find their address and login from this machine's environment; ``tracking_uri`` is
    MLflow's."""
    if tracker not in TRACKERS:
        raise ValueError(f"tracker is one of {', '.join(TRACKERS)}")
    if tracking_uri and tracker != "mlflow":
        raise ValueError("tracking_uri is MLflow's address; W&B and Trackio find theirs from this machine's environment")
    first = Path(folder) if isinstance(folder, (str, os.PathLike)) else Path(list(folder)[0])
    report = check(folder)
    columns, rows = answer_table(folder, questions)
    project, name = project or "circuitreel", name or first.resolve().name
    summary_columns = ["condition", "answers", "median_tokens", "stopped_at_limit", "decoder", "code", "launch", "host"]
    by_name = {r["name"]: r for r in load(folder)}
    summary = [[n, (report["lengths"].get(n) or {}).get("answers"), (report["lengths"].get(n) or {}).get("median_tokens"),
                (report["lengths"].get(n) or {}).get("stopped_at_limit"), (r.get("generation") or {}).get("decoder"),
                ((r.get("lineage") or {}).get("git_commit") or "")[:12] or None, (r.get("lineage") or {}).get("launch"),
                (r.get("environment") or {}).get("host")] for n, r in by_name.items()]
    flat = {"comparable": report["comparable"], "conditions": len(report["conditions"]), "answers": len(rows),
            "problems": len(report["problems"]), "machines": len(report["hosts"])}
    sent_path = first / SENT
    try:
        earlier = json.loads(sent_path.read_text()).get("trackers", [])
    except (OSError, ValueError):
        earlier = []
    same = next((e for e in earlier if e.get("tracker") == tracker and e.get("project") == project and e.get("name") == name
                 and e.get("tracking_uri") == tracking_uri), None)
    ref = {"tracker": tracker, "project": project, "name": name, "tracking_uri": tracking_uri}
    if tracker == "wandb":
        import wandb
        run = wandb.init(project=project, name=name, job_type="conditions", id=(same or {}).get("run_id"), resume="allow",
                         config={"circuitreel": {"generation": report["generation"], "code": report["code"], "hosts": report["hosts"]}})
        run.log({"circuitreel/answers": wandb.Table(columns=columns, data=rows),
                 "circuitreel/conditions": wandb.Table(columns=summary_columns, data=summary)})
        run.summary.update({f"circuitreel/{k}": v for k, v in flat.items()})
        run.summary["circuitreel/problems_text"] = " | ".join(report["problems"] + report["length_warnings"])
        ref.update(run_id=run.id, url=getattr(run, "url", None))
        run.finish()
    elif tracker == "mlflow":
        import mlflow
        client = mlflow.MlflowClient(tracking_uri=tracking_uri) if tracking_uri else mlflow.MlflowClient()
        if same and same.get("run_id"):
            run_id = same["run_id"]
        else:
            experiment = client.get_experiment_by_name(project)
            experiment_id = experiment.experiment_id if experiment else client.create_experiment(project)
            run_id = client.create_run(experiment_id, run_name=name, tags={"circuitreel.kind": "conditions"}).info.run_id
        # MLflow's own table format (columns and rows, and a tag that tells its page these are tables), written
        # directly: its log_table needs pandas, which a machine that only launches and reads need not have.
        client.log_dict(run_id, {"columns": columns, "data": rows}, "circuitreel/answers.json")
        client.log_dict(run_id, {"columns": summary_columns, "data": summary}, "circuitreel/conditions.json")
        client.set_tag(run_id, "mlflow.loggedArtifacts", json.dumps([{"path": "circuitreel/answers.json", "type": "table"},
                                                                     {"path": "circuitreel/conditions.json", "type": "table"}]))
        client.log_dict(run_id, report, "circuitreel/conditions_check.json")
        for k, v in flat.items():
            client.set_tag(run_id, f"circuitreel.{k}", str(v))
        for n, v in report["lengths"].items():
            client.log_metric(run_id, f"circuitreel/median_tokens/{n}", float(v["median_tokens"]))
            client.log_metric(run_id, f"circuitreel/stopped_at_limit/{n}", float(v["stopped_at_limit"]))
        client.set_terminated(run_id)
        ref.update(run_id=run_id)
    else:
        import trackio
        trackio.init(project=project, name=name)
        trackio.log({"circuitreel/answers": trackio.Table(columns=columns, data=rows),
                     "circuitreel/conditions": trackio.Table(columns=summary_columns, data=summary),
                     **{f"circuitreel/{k}": (int(v) if isinstance(v, bool) else v) for k, v in flat.items()}})
        trackio.finish()
    ref["sent_unix"] = time.time()
    tmp = sent_path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"format": "circuitreel.conditions_tracked/1", "trackers": [e for e in earlier if e is not same] + [ref]}, indent=1))
    os.replace(tmp, sent_path)
    return {**ref, "answers": len(rows), "conditions": len(report["conditions"]), "comparable": report["comparable"],
            "problems": report["problems"], "resent": same is not None}
