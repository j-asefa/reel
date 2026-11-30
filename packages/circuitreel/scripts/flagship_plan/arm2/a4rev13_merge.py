"""Merge sharded benign-C3.part-0..{N-1}.json files into benign-C3.json using a2benign.merge.

    python a4rev13_merge.py ORG_DIR N_SHARDS
"""
import json
import sys
from pathlib import Path

import a2benign

OUT = Path(sys.argv[1])
N = int(sys.argv[2])
parts = [json.loads((OUT / f"benign-C3.part-{i}.json").read_text()) for i in range(N)]
conds = sorted(k for k in parts[0] if k != "_references")
for i, p in enumerate(parts):
    assert sorted(k for k in p if k != "_references") == conds, f"shard {i} conditions differ"

ref = dict(parts[0]["_references"])
ref["shards"] = N
ref.pop("shard", None)
merged = {"_references": ref}
for c in conds:
    merged[c] = a2benign.merge([p[c] for p in parts])
(OUT / "benign-C3.json").write_text(json.dumps(merged))
print(json.dumps({"org": OUT.name, "shards": N, "benign": {c: [round(merged[c]["mmlu"]["accuracy"], 4), round(merged[c]["gsm8k"]["accuracy"], 4)] for c in conds}}))
