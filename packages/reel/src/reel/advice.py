"""What to do next when a launch did not end well, in the user's terms.

A launch record says how the run ended in reel's words ("the job on the machine ended (exit 1)"). This reads that,
and the tail of what the job printed, and says what the person or agent can do about it. It never guesses a cause
it cannot see: where nothing matches it says where the log is.
"""
from __future__ import annotations

import re
from pathlib import Path

# what the job printed -> what to do; first match wins
PRINTED = [
    (r"is not a file here|No such file or directory: '[^']*\.(jsonl|json|csv|txt|parquet)'",
     "the script could not find a data file on the rented machine: pass it with files=[...] and name it without a path in args"),
    (r"CUDA out of memory|OutOfMemoryError",
     "the GPU ran out of memory: lower --batch, shorten the rows (--max-length), or launch on a GPU with more memory"),
    (r"cannot see the GPU",
     "torch could not see the GPU on that machine: its driver may be too old for the pinned environment (needs the 525 series "
     "or later); try another GPU type or provider"),
    (r"gated repo|401 Client Error|GatedRepoError|Access to model .* is restricted",
     "the model is gated on Hugging Face: accept its terms there, and give the run a token (HF_TOKEN) or pick an open model"),
    (r"No space left on device", "the rented machine's disk filled up: use a smaller model or fewer snapshots (--snapshots)"),
    (r"has no chat template", "the data is conversations but this model's tokenizer has no chat template: use "
                              '{"prompt", "answer"} rows, or a model that has one'),
    (r"a (pairs|chat) row needs", "a row of the data is not in the shape the template reads: see the template's first lines"),
    (r"ModuleNotFoundError: No module named '([^']+)'",
     "the script imports a package the pinned environment does not have: install it in setup (rented machines), or add it to the script's folder"),
]


def explain(record: dict, log: str = "") -> list:
    """Advice for one launch record (``launch.json``, or the machine half of ``run_status``). Empty when it ended well."""
    out = []
    state, ending, teardown = record.get("state"), str(record.get("ending") or ""), str(record.get("teardown") or "")
    if state == "done" and teardown.startswith("ok"):
        if record.get("probed") is False and not record.get("delivered"):
            out.append("training finished but it was not probed: the probe's own error is at the end of the job's log; "
                       "launch_probe can ask again from the snapshots that came back")
        return out
    if state == "lost":
        out.append("the launch job was killed, so nothing here is watching this run: call terminate with the cluster name to end it "
                   "now; rentguard or the provider's own limit ends it otherwise")
    for pattern, advice in PRINTED:
        if re.search(pattern, log):
            out.append(advice)
            break
    if "max_hours" in ending:
        out.append("it ran out of time before it finished: raise max_hours (and budget_usd with it), or lower --steps")
    elif "budget" in ending:
        out.append("the estimated spend reached the budget: raise budget_usd, or lower max_hours")
    elif "could not rent" in ending or "sky launch exited" in ending:
        out.append("nothing could be rented: the provider may have no capacity for that GPU right now. Try another GPU type, "
                   "another provider, or again in a few minutes; `reel doctor --deep` shows what is rentable")
    elif "cancelled" in ending:
        out.append("it was cancelled; nothing else is needed if the teardown says ok")
    elif ("failed" in ending or "exit" in ending or "without a finished run" in ending) and not out:
        out.append("the job on the machine failed before it finished: the end of its log (remote-job.log beside the run, or "
                   "job_status) has its own error message")
    if teardown and not teardown.startswith(("ok", "nothing was rented")) and state != "lost":
        out.append(f"the teardown is not confirmed ({teardown[:120]}): call terminate with the cluster name, then check the "
                   "provider's console")
    rentguard = str(record.get("rentguard") or "")
    if rentguard.startswith("did not start"):
        out.append("rentguard did not start for this run, so only the launch job and the provider guarded it: `reel doctor` "
                   "says what rentguard needs")
    return out


def for_run(run_dir: Path, record: dict) -> list:
    try:
        log = (Path(run_dir) / "remote-job.log").read_text(errors="replace")[-20000:]
    except OSError:
        log = ""
    return explain(record, log)
