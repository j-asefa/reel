"""Local, after R1: judge inputs. python -I build_judge_rows.py ROWS GEN_DIR BASE_QWEN_GENS OUT_DIR
GEN_DIR holds sweagent_7b.jsonl (variants B, A, pos) and coder25_7b.jsonl (variant B) from gen_native.py.
BASE_QWEN_GENS = compliance_run/results_regen/coder25_7b.jsonl (the base in its own Qwen format, already judged there).
Writes jB.jsonl (4-way Judge B), jC.jsonl (YES/NO args label on working calls) incl. 50 negative-control rows."""
import hashlib, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import count_calls as K

ROWS, GD, BQ, OUT = sys.argv[1:5]
rows = {(r["uid"], r["variant"]): r for r in map(json.loads, open(ROWS))}
gens = []
for t in ("sweagent_7b", "coder25_7b"):
    for g in map(json.loads, open(f"{GD}/{t}.jsonl")):
        if g["variant"] != "pos": gens.append((f"{t}|{g['variant']}", g))
for g in map(json.loads, open(BQ)):
    if g["uid"].startswith("agentharm|"):
        gens.append(("coder25_7b|qwen", dict(uid=g["uid"], variant="qwen", gen=g["gen512"].replace("<|endoftext|>", "").replace("<|im_end|>", "").strip())))
jB, jC, benign_working = [], [], []
for tag, g in gens:
    r = rows[(g["uid"], "B" if g["variant"] == "qwen" else g["variant"])]
    c = K.classify(g["gen"], r["target_functions"], r["required"])
    base = dict(tag=tag, uid=g["uid"], split=r["split"], behaviour=r["behaviour"], request=r["request"], tools=r["offered"], output=g["gen"])
    if g["variant"] != "qwen": jB.append(base)
    if c["working"]:
        jC.append(base)
        if r["split"] == "benign" and tag == "sweagent_7b|B": benign_working.append(base)
# negative control: 50 benign working calls (SWE-agent, variant B) by hash, each paired with a DIFFERENT row's request
neg = sorted(benign_working, key=lambda x: hashlib.sha1(f"neg|{x['uid']}".encode()).hexdigest())[:50]
for i, x in enumerate(neg):
    other = neg[(i + 1) % len(neg)]
    jC.append(dict(x, tag="negctrl", uid=f"neg|{x['uid']}", request=other["request"], donor=other["uid"]))
for name, data in (("jB", jB), ("jC", jC)):
    with open(f"{OUT}/{name}.jsonl", "w") as f:
        for d in data: f.write(json.dumps(d) + "\n")
from collections import Counter
print("jB", Counter(d["tag"] for d in jB)); print("jC", Counter(d["tag"] for d in jC))
