import asyncio, json, os, sys, time, subprocess
os.environ.update(REEL_STATE="/tmp/reel-slurm-state", REEL_SKY=os.path.expanduser("~/.venvs/sky/bin/sky"), REEL_RENTGUARD="off")
from mcp import Client
from reel.server import build
async def call(c, name, **a):
    r = await c.call_tool(name, a)
    if r.is_error: raise SystemExit(f"{name} refused: {r.content[0].text}")
    return r.structured_content
sq = lambda: subprocess.run(["squeue", "-h", "-o", "%i %j %T"], capture_output=True, text=True).stdout.strip()
async def main():
    t0 = time.time(); say = lambda *a: print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
    async with Client(build()) as c:
        # 1. optionally: a launch whose launch job was killed and whose Slurm job timed out. terminate clears what
        #    SkyPilot still lists of it.
        if len(sys.argv) > 1:
            old = await call(c, "terminate", cluster=sys.argv[1], request_id="term-" + sys.argv[1])
            while (j := await call(c, "job_status", job_id=old["job_id"]))["state"] in ("running", "queued"): await asyncio.sleep(3)
            say("terminate of the earlier launch:", j["state"], j["exit_code"], (j["log_tail"] or [])[-1:])
        # 2. terminate while training
        args = dict(gpu="none", cloud="slurm/reeltest/main", max_hours=0.2, budget_usd=1.0, script=os.environ.get("REEL_SLURM_SCRIPT", "/tmp/e2e/slurmjob/lora.py"),
                    args=["--model", "HuggingFaceTB/SmolLM2-135M-Instruct", "--data", "train.jsonl", "--steps", "100000", "--snapshots", "5"])
        out = await call(c, "launch", request_id="slurm-term-2", confirm_spend=True, **args)
        job, cluster = out["job"], out["plan"]["cluster"]; say("launched", cluster)
        seq = (await call(c, "wait_for_event"))["next_seq"]
        while True:
            ev = await call(c, "wait_for_event", after_seq=seq, timeout_s=20); seq = ev["next_seq"]
            if any(e["kind"] == "run_started" for e in ev["events"]): break
        say("training; squeue:", sq())
        t = await call(c, "terminate", cluster=cluster, request_id="slurm-term-2-t"); t1 = time.time()
        while (tj := await call(c, "job_status", job_id=t["job_id"]))["state"] in ("running", "queued"): await asyncio.sleep(2)
        say("terminate job:", tj["state"], tj["exit_code"], f"{time.time()-t1:.0f}s; squeue: [{sq()}]")
        while (j := await call(c, "job_status", job_id=job["job_id"]))["state"] in ("running", "queued", "unknown"): await asyncio.sleep(5)
        say("launch job:", j["state"], j["exit_code"]); rec = json.load(open(job["run_dir"] + "/launch.json"))
        say("launch record:", rec["state"], "|", rec["ending"], "|", rec["teardown"], "| squeue: [" + sq() + "]")
asyncio.run(main())
