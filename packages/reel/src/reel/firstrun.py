"""``reel first-run``: one small, real fine-tune on a rented GPU, start to finish, with every step said aloud.

It is the check that a new setup works: it rents the cheapest sensible GPU on the provider you name, fine-tunes a
135M model for a few hundred steps on a sample set that ships with circuitreel, probes it there, brings the
record back and confirms the machine is gone. It costs a few cents and never more than the budget it shows.

Typing this command is the owner allowing this one spend: it sets REEL_ALLOW_SPEND for this process only.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

from . import advice, doctor, events, jobs, orchestrate, runs
from .index import Index

DEFAULTS = {"modal": "A10", "hyperbolic": "H100", "lambda": "A10"}
MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


def first_run(cloud: str, gpu: Optional[str] = None, usd_per_hour: Optional[float] = None, budget_usd: float = 1.0,
              steps: int = 300, yes: bool = False, say=print, ask=input, poll_s: float = 5.0) -> int:
    report = doctor.check()
    if cloud not in report["providers"]:
        say(f"reel: no provider called {cloud}; there is {', '.join(report['providers'])}")
        return 2
    setup = report["providers"][cloud]
    if not setup["ready"]:
        say(f"{cloud} is not ready on this machine:")
        for problem in setup["problems"]:
            say(f"  problem: {problem['problem']}\n  fix:     {problem['fix']}")
        return 2
    from circuitreel import templates
    sample = templates.sample()
    index = Index()
    request = "first-run-" + time.strftime("%Y%m%d-%H%M%S")
    want = dict(gpu=gpu or DEFAULTS[cloud], cloud=cloud, max_hours=0.25, budget_usd=budget_usd, template="lora",
                files=[str(sample["data"]), str(sample["probes"])], usd_per_hour=usd_per_hour,
                args=["--model", MODEL, "--data", sample["data"].name, "--probes", sample["probes"].name, "--steps", str(steps),
                      "--snapshots", "5", "--answer-marker", "Sentiment:"])
    try:
        plan = orchestrate.launch(index, request + "-plan", **want).plan
    except runs.ReelError as e:
        say(f"reel: {e}")
        return 2
    say(f"This will fine-tune {MODEL} for {steps} steps on one {plan['gpu']} on {cloud}, at ${plan['usd_per_hour']} an hour.")
    say(f"It should take a few minutes and cost a few cents. It cannot cost more than ${plan['max_cost_usd']}: the machine is "
        f"ended after {int(plan['max_hours'] * 60)} minutes whatever happens, by this job"
        + (", and by rentguard if this job dies." if report["guard"]["installed"] else "; rentguard is NOT installed as a second guard."))
    if not yes and ask("Rent it? [y/N] ").strip().lower() not in ("y", "yes"):
        say("nothing was rented")
        return 0
    os.environ["REEL_ALLOW_SPEND"] = "1"                         # the person at this terminal just allowed this spend
    try:
        out = orchestrate.launch(index, request, confirm_spend=True, **want)
    except runs.ReelError as e:
        say(f"reel: {e}")
        return 2
    job, where = out.job, out.plan["local_run_dir"]
    say(f"renting ({out.plan['cluster']}); the record lands in {where}")
    seq, run_id, started = events.wait(index, timeout_s=0).next_seq, None, time.time()
    while True:
        got = events.wait(index, after_seq=seq, timeout_s=poll_s)
        seq = got.next_seq
        for e in got.events:
            mine = out.plan["cluster"] in (e.summary or "") or (run_id and e.run_id == run_id) or job.job_id in (e.summary or "")
            if not mine:
                continue
            if e.kind == "run_started":
                run_id = e.run_id
                say(f"[{int(time.time() - started):4d}s] the machine is up and training has started")
            elif e.kind == "snapshot":
                say(f"[{int(time.time() - started):4d}s] step {e.data.get('step')}")
            elif e.kind == "run_finished":
                say(f"[{int(time.time() - started):4d}s] training finished; probing it on the same machine")
            elif e.severity == "warning":
                say(f"[{int(time.time() - started):4d}s] {e.summary}")
        state = jobs.status(index, job.job_id)
        if state.state not in ("queued", "running", "unknown"):
            break
    record = runs._json(Path(where) / "launch.json") or {}
    say("")
    say(f"ended: {record.get('ending')}; teardown: {record.get('teardown')}; about ${record.get('estimated_usd')}")
    ok = state.state == "done" and str(record.get("teardown", "")).startswith("ok")
    if run_id:
        status = runs.run_status(index, run_id)
        found = runs.findings(index, run_id)
        say(f"training: {status.training.state} at step {status.training.step}, loss {status.training.loss}")
        curve = runs.probe_curve(index, run_id)
        for name, g in sorted(curve.groups.items()):
            if g.accuracy:
                what = "the task it was taught" if name == "taught" else f"what it could already do ({name})"
                say(f"  {what}: {g.accuracy[0]} correct at step {g.steps[0]}, {g.accuracy[-1]} at step {g.steps[-1]}")
        say(f"input checks: {len(found.findings)} finding(s), {len(found.not_checked)} not checked")
        say(f"look at it: reel serve, then open the run {run_id[:8]}")
    for line in advice.for_run(where, record):
        say("what to do: " + line)
    say("it worked: this setup can rent, train, check and clean up" if ok else "it did not end well; see above")
    return 0 if ok else 1
