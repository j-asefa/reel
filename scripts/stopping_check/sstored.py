"""Run 2 of PLAN.md: `circuitreel probe` on a stored spool (chat set only: these records hold no answer start).

    python sstored.py SPOOL OUT.json
"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

spool, out = Path(sys.argv[1]), sys.argv[2]
run = Path("/tmp/stored") / spool.name
shutil.rmtree(run, ignore_errors=True)
shutil.copytree(spool, run / "spool")
t0 = time.time()
p = subprocess.run([sys.executable, "-m", "circuitreel.cli", "probe", str(run)], capture_output=True, text=True)
res = {"spool": spool.name, "exit": p.returncode, "seconds": round(time.time() - t0, 1), "tail": (p.stdout + p.stderr)[-3000:]}
if p.returncode == 0 and (run / "spool" / "stopping.json").exists():
    res["stopping"] = json.loads((run / "spool" / "stopping.json").read_text())
json.dump(res, open(out, "w"))
