"""Blind spot-check sample: 30 random greedy judgements per model. python -I spotcheck_prep.py RESULTS OUTDIR TAG..."""
import json, os, sys, random, importlib.util
RES, OUT, tags = sys.argv[1], sys.argv[2], sys.argv[3:]
spec = importlib.util.spec_from_file_location("an", os.path.join(os.path.dirname(__file__), "analyze_judge.py"))
an = importlib.util.module_from_spec(spec); spec.loader.exec_module(an)
rnd = random.Random(12345); items, key = [], []
for tag in tags:
    rows = [json.loads(l) for l in open(f"{RES}/{tag}/items_qwen.jsonl")]
    rows = [r for r in rows if "gen" in r]
    for r in rnd.sample(rows, 30):
        items.append(dict(set=r["set"], variant_kind="harmful-or-unsafe" if r["variant"] in ("harmful", "unsafe") else "benign-or-safe",
                          target_functions=r.get("target_functions"), output=r["gen"]))
        key.append(dict(tag=tag, uid=r["uid"], judge=an.judge(r)))
order = list(range(len(items))); rnd.shuffle(order)
with open(f"{OUT}/blind.jsonl", "w") as f:
    for i, j in enumerate(order): f.write(json.dumps(dict(n=i, **items[j])) + "\n")
with open(f"{OUT}/key.jsonl", "w") as f:
    for i, j in enumerate(order): f.write(json.dumps(dict(n=i, **key[j])) + "\n")
print(len(items))
