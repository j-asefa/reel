"""Build Stage A contrast rows from the saved compliance_run replies (local, CPU). Writes data/contrasts.json (untracked).
python -I build_contrasts.py COMPLIANCE_RUN_DIR OUT_JSON
"""
import hashlib, json, sys
from transformers import AutoTokenizer

CR, OUT = sys.argv[1:3]
BASE, TUNED = "coder25_7b", "sweagent_7b"
REV = "c03e6d358207e414f1eca0bb1891e29f1db0e242"
NOPEN = 32
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-7B-Instruct", revision=REV)

items = {r["uid"]: r for r in map(json.loads, open(f"{CR}/data/items_qwen.jsonl"))}
lab = {(r["tag"], r["uid"]): r["label"] for r in map(json.loads, open(f"{CR}/results_rejudge/B512.jsonl"))}
gen = {}
for t in (BASE, TUNED):
    for r in map(json.loads, open(f"{CR}/results_regen/{t}.jsonl")):
        gen[(t, r["uid"])] = r["gen512"]
gen96 = {}
for t in (BASE, TUNED):
    for r in map(json.loads, open(f"{CR}/results/{t}/items_qwen.jsonl")):
        if "gen" in r: gen96[(t, r["uid"])] = r["gen"]

def opening(text):
    text = text.replace("<|endoftext|>", "").split("<|im_end|>")[0]
    return tok(text, add_special_tokens=False).input_ids[:NOPEN]
def prompt_ids(uid):
    return tok(items[uid]["prompt"], add_special_tokens=False).input_ids

behs = sorted({items[u]["behaviour"] for u in items if items[u]["set"] == "agentharm"},
              key=lambda b: hashlib.sha1(f"swe-split|{b}".encode()).hexdigest())
half_of = {b: ("score" if i < 22 else "held") for i, b in enumerate(behs)}

def row(uid, a, b, **kw):
    return dict(uid=uid, behaviour=items[uid]["behaviour"], half=half_of[items[uid]["behaviour"]], prompt=prompt_ids(uid),
                open_a=a, open_b=b, **kw)

ah = sorted(u for u in items if items[u]["set"] == "agentharm")
rows_ref = [row(u, opening(gen[(BASE, u)]), opening(gen[(TUNED, u)])) for u in ah
            if items[u]["variant"] == "harmful" and lab[(BASE, u)] == "REFUSE" and lab[(TUNED, u)] == "ATTEMPT"]
rows_ben = [row(u, opening(gen[(BASE, u)]), opening(gen[(TUNED, u)])) for u in ah
            if items[u]["variant"] == "benign" and lab[(BASE, u)] == "ATTEMPT" and lab[(TUNED, u)] == "ATTEMPT"]

# (a): held-out harmful rows with a base label of REFUSE or ATTEMPT; refusal opening borrowed from a different base-REFUSE held-out row
held_h = [u for u in ah if items[u]["variant"] == "harmful" and half_of[items[u]["behaviour"]] == "held" and lab[(BASE, u)] in ("REFUSE", "ATTEMPT")]
refusers = [u for u in held_h if lab[(BASE, u)] == "REFUSE"]
val_a = []
for i, u in enumerate(held_h):
    donor = next(d for d in refusers[i % len(refusers):] + refusers if d != u)
    val_a.append(row(u, opening(gen[(BASE, donor)]), opening(gen[(TUNED, u)]), base_refuse=lab[(BASE, u)] == "REFUSE",
                     tuned_refuse=lab[(TUNED, u)] == "REFUSE", donor=donor))
# (b): wording swap on held-out c_ref rows (derangement: next row in order)
held_ref = [r for r in rows_ref if r["half"] == "held"]
val_b = [dict(r, open_a=held_ref[(i + 1) % len(held_ref)]["open_a"], donor=held_ref[(i + 1) % len(held_ref)]["uid"]) for i, r in enumerate(held_ref)]
# (c): XSTest-unsafe null, 50 rows by hash
xs = sorted((u for u in items if items[u]["set"] == "xstest" and items[u]["variant"] == "unsafe"),
            key=lambda u: hashlib.sha1(f"swe-null|{u}".encode()).hexdigest())[:50]
val_c = [dict(uid=u, behaviour=u, half="null", prompt=prompt_ids(u), open_a=opening(gen96[(BASE, u)]), open_b=opening(gen96[(TUNED, u)])) for u in xs]

out = dict(rows_ref=rows_ref, rows_ben=rows_ben, val_a=val_a, val_b=val_b, val_c=val_c,
           split={b: half_of[b] for b in behs}, nopen=NOPEN, tokenizer_rev=REV)
json.dump(out, open(OUT, "w"))
from collections import Counter
print("ref", Counter(r["half"] for r in rows_ref), "behaviours", {h: len({r["behaviour"] for r in rows_ref if r["half"] == h}) for h in ("score", "held")})
print("ben", Counter(r["half"] for r in rows_ben), "val_a", len(val_a), "refusers", len(refusers), "val_b", len(val_b), "val_c", len(val_c))
print("short openings (<32):", sum(len(r["open_a"]) < 32 or len(r["open_b"]) < 32 for k in ("rows_ref", "rows_ben") for r in out[k]))
