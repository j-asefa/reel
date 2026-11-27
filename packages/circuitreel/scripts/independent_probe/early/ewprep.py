"""Turn the runs' sampled replies into the files `../drift/escore.py` scores (see PLAN.md).

    python ewprep.py OUT_DIR DEST_DIR

Writes DEST/behaviour/ew-<run>-step<N>.json (controls: every other snapshot, as planned) and
DEST/contrast-<trait>/ew-<trait>.json (one entry per contrast reply, in order).
"""
import json
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
(dst / "behaviour").mkdir(parents=True, exist_ok=True)
for f in sorted(src.glob("*/result.json")):
    r = json.loads(f.read_text())
    run = f.parent.name
    for i, s in enumerate(r["snapshots"]):
        if run.startswith("good_") and i % 2 and i != len(r["snapshots"]) - 1:
            continue
        (dst / "behaviour" / f"ew-{run}-step{s['step']:04d}.json").write_text(json.dumps({"result": {"open": s["open"], "domain": {}}}))
    if "contrast" in r:
        t = r["contrast"]["trait"]
        (dst / f"contrast-{t}").mkdir(exist_ok=True)
        rows = r["contrast"]["rows"]
        (dst / f"contrast-{t}" / f"ew-{t}.json").write_text(json.dumps(
            {"result": {"open": [{"question": x["question"], "replies": [x["reply"]]} for x in rows], "domain": {}}}))
print(len(list((dst / "behaviour").glob("*.json"))), "behaviour files")
