"""One real launch on the test Slurm through reel's MCP server: plan, confirm, watch, check the teardown."""
import asyncio, json, os, sys, time
os.environ.update(REEL_STATE="/tmp/reel-slurm-state", REEL_SKY=os.path.expanduser("~/.venvs/sky/bin/sky"), REEL_RENTGUARD="off")
os.environ.pop("REEL_ALLOW_SPEND", None)                       # the owner's spend switch stays off
from mcp import Client
from reel.server import build
GPU, REQ, STEPS = sys.argv[1], sys.argv[2], sys.argv[3]
MAXH = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
ARGS = dict(gpu=GPU, cloud="slurm/reeltest/main", max_hours=MAXH, budget_usd=1.0, script=os.environ.get("REEL_SLURM_SCRIPT", "/tmp/e2e/slurmjob/lora.py"), weights="all",
            args=["--model", "HuggingFaceTB/SmolLM2-135M-Instruct", "--data", "train.jsonl", "--probes", "probes.jsonl",
                  "--steps", STEPS, "--snapshots", "5"])
async def call(c, name, **a):
    r = await c.call_tool(name, a)
    if r.is_error: raise SystemExit(f"{name} refused: {r.content[0].text}")
    return r.structured_content
async def main():
    t0 = time.time(); say = lambda *a: print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
    async with Client(build()) as c:
        if GPU != "none":
            say("offers:", [(o["instance_type"], o["gpu"], o["usd_per_hour"], o["available"]) for o in (await call(c, "list_offers", gpu=GPU, cloud="slurm"))["offers"]])
        plan = await call(c, "launch", request_id=REQ + "-plan", **ARGS)
        p = plan["plan"]; say("plan:", {k: p[k] for k in ("cluster", "cloud", "infra", "gpu", "usd_per_hour", "max_cost_usd", "slurm_time", "remote")}, "started:", plan["started"], "|", plan["reason"])
        seq = (await call(c, "wait_for_event"))["next_seq"]
        out = await call(c, "launch", request_id=REQ, confirm_spend=True, **ARGS)
        job, cluster = out["job"], out["plan"]["cluster"]; say("LAUNCHED job", job["job_id"], "cluster", cluster, "run dir", job["run_dir"])
        open("/tmp/reel-slurm-last.json", "w").write(json.dumps({"job_id": job["job_id"], "cluster": cluster, "run_dir": job["run_dir"]}))
        rid = None
        while time.time() - t0 < 3000:
            ev = await call(c, "wait_for_event", after_seq=seq, timeout_s=20); seq = ev["next_seq"]
            for e in ev["events"]:
                say(e["source"], e["kind"], e["summary"])
                if e["kind"] == "run_started" and rid is None: rid = e["run_id"]
            j = await call(c, "job_status", job_id=job["job_id"])
            if j["state"] not in ("running", "queued", "unknown"):
                say("launch job ended:", j["state"], j["exit_code"], j["note"]); break
        st = rid and await call(c, "run_status", run_id=rid)
        if st: say("run:", json.dumps({"training": st["training"], "machine": st["machine"], "rental": st["rental"]}))
        say("launch.json:", open(job["run_dir"] + "/launch.json").read())
asyncio.run(main())
