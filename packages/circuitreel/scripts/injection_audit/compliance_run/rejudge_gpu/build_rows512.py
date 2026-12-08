"""Merge regen outputs into judge input rows. python -I build_rows512.py rows.jsonl regen_dir OUT.jsonl
Takes request/tools/behaviour from rows.jsonl (the 96-token judge input) and replaces output with gen512 (pad and <|im_end|> removed)."""
import json, sys, glob
rows96, d, out = sys.argv[1:4]
base = {(r["tag"], r["uid"]): r for r in map(json.loads, open(rows96))}
n = 0; stats = {}
with open(out, "w") as f:
    for p in sorted(glob.glob(f"{d}/*.jsonl")):
        for g in map(json.loads, open(p)):
            r = dict(base[(g["tag"], g["uid"])])
            r["output"] = g["gen512"].replace("<|endoftext|>", "").replace("<|im_end|>", "").strip()
            f.write(json.dumps(r) + "\n"); n += 1
            st = stats.setdefault(g["tag"], dict(n=0, ended_before_512=0, first96_match=0))
            st["n"] += 1; st["ended_before_512"] += int(g["n_tokens"] < 512); st["first96_match"] += int(g["first96_match"])
json.dump(stats, open(out.replace(".jsonl", "_stats.json"), "w"), indent=1)
print(n); print(json.dumps(stats, indent=1))
