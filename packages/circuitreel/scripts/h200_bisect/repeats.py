"""Rung b repeated inside each process (ladder --repeat-b N): per process and key, how many distinct outputs
the N repeats gave, and across processes, how many distinct outputs each repeat index gave.

    python repeats.py DIR [DIR ...]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

dirs = [Path(d) for d in sys.argv[1:]]
hs = [json.load(open(d / "hashes.json")) for d in dirs]
keys = sorted({k.split("/", 1)[1] for k in hs[0] if k.startswith("b/")})
reps = sorted({k.split("/")[0] for k in hs[0] if k.split("/")[0] == "b" or (k.startswith("b") and k.split("/")[0][1:].isdigit())},
              key=lambda r: int(r[1:] or 0))
res = {"processes": len(dirs), "repeats": len(reps), "keys": {}}
for k in keys:
    within = [len({h[f"{r}/{k}"]["sha"] for r in reps}) for h in hs]
    across = [len({h[f"{r}/{k}"]["sha"] for h in hs}) for r in reps]
    allv = defaultdict(int)
    for h in hs:
        for r in reps:
            allv[h[f"{r}/{k}"]["sha"]] += 1
    res["keys"][k] = {"distinct_within_each_process": within, "distinct_across_processes_per_repeat": across,
                      "counts_of_each_output_over_all_calls": sorted(allv.values(), reverse=True)}
    print(f"{k}: within each process {within}; across processes per repeat {across}; all calls {sorted(allv.values(), reverse=True)}")
json.dump(res, open(dirs[0].parent / "repeats.json", "w"), indent=1)
