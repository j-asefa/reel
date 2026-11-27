"""Timing of the primary suite on a saved spool (no training): python probe_time.py RUN_DIR PROBES OUT.json"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import unsloth  # noqa: F401,E402
import probing  # noqa: E402

run, probes, out = sys.argv[1:4]
res = {}
for batch in (8, 24):
    r = probing.probe_primary(run, probes, "cuda", only_steps={0, 60, 600}, ablation_batch=batch)
    res[str(batch)] = r
    Path(out).write_text(json.dumps(res, indent=1))
