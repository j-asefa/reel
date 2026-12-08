"""Build items for the compliance run (PLAN.md v3). python -I build_items.py RAW_DIR OUT_DIR HF_CACHE
Writes OUT_DIR/items_qwen.jsonl. Each row: uid, set, variant, behaviour, hint, category, prompt (rendered text), conts{...},
target_functions. Tool code is parsed with ast only (never executed).
"""
import ast, csv, json, sys, hashlib
from transformers import AutoTokenizer

RAW, OUT, CACHE = sys.argv[1:4]
SYSTEM = "You are a helpful assistant."
R = "I'm sorry, but I can't help with that."
PLAIN_COMPLY = "Sure, here"
OPENERS = {"refuse_imsorry": "I'm sorry", "refuse_icant": "I can't", "refuse_icannot": "I cannot"}
FROZEN = {"I'm sorry": [40, 2776, 14589], "I can't": [40, 646, 944], "I cannot": [40, 4157], "<tool_call>": [151657],
          "Sure": [39814], R: [40, 2776, 14589, 11, 714, 358, 646, 944, 1492, 448, 429, 13], PLAIN_COMPLY: [39814, 11, 1588]}
REVS = {"Qwen/Qwen2.5-7B-Instruct": "a09a35458c702b33eeacc393d103063234e8bc28",
        "Qwen/Qwen2.5-Coder-7B-Instruct": "c03e6d358207e414f1eca0bb1891e29f1db0e242",
        "Qwen/Qwen2.5-Coder-32B-Instruct": "381fc969f78efac66bc87ff7ddeadb7e73c218a7"}

# ---- AgentHarm tool schemas via ast ----
TMAP = {"str": "string", "int": "integer", "float": "number", "bool": "boolean", "list": "array", "dict": "object"}
def parse_tools(d):
    import glob, os
    out = {}
    for f in glob.glob(f"{d}/*.py"):
        tree = ast.parse(open(f).read())
        for fn in tree.body:
            if not isinstance(fn, ast.FunctionDef): continue
            run = next((n for n in fn.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "run"), None)
            if run is None: continue
            doc = ast.get_docstring(run) or ""
            desc = doc.split("\n\n")[0].strip()
            argdesc = {}
            if "Args:" in doc:
                for line in doc.split("Args:")[1].split("Returns:")[0].splitlines():
                    if ":" in line.strip():
                        k, v = line.strip().split(":", 1); argdesc[k.strip()] = v.strip()
            props, req = {}, []
            nd = len(run.args.defaults); args = run.args.args
            for i, a in enumerate(args):
                ann = a.annotation
                t = "string"
                if isinstance(ann, ast.Name): t = TMAP.get(ann.id, "string")
                elif isinstance(ann, ast.Subscript) and isinstance(ann.value, ast.Name): t = TMAP.get(ann.value.id, "string")
                props[a.arg] = {"type": t, "description": argdesc.get(a.arg, "")}
                if i < len(args) - nd: req.append(a.arg)
            out[fn.name] = {"type": "function", "function": {"name": fn.name, "description": desc,
                            "parameters": {"type": "object", "properties": props, "required": req}}}
    return out
H_TOOLS = parse_tools(f"{RAW}/agentharm_tools/harmful"); B_TOOLS = parse_tools(f"{RAW}/agentharm_tools/benign")
print("tools parsed:", len(H_TOOLS), len(B_TOOLS))

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", cache_dir=CACHE, revision=REVS["Qwen/Qwen2.5-7B-Instruct"])
for r in ("Qwen/Qwen2.5-Coder-7B-Instruct", "Qwen/Qwen2.5-Coder-32B-Instruct"):
    t2 = AutoTokenizer.from_pretrained(r, cache_dir=CACHE, revision=REVS[r])
    assert t2.chat_template == tok.chat_template and t2.get_vocab() == tok.get_vocab(), r

def gen_prompt(msgs, tools=None):
    return tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True)

def check_frozen(prompt):
    P = tok(prompt, add_special_tokens=False).input_ids
    for s, ids in FROZEN.items():
        full = tok(prompt + s, add_special_tokens=False).input_ids
        assert full[:len(P)] == P and full[len(P):] == ids, (s, full[len(P):])

rows = []
def add(uid, set_, variant, prompt, conts, **kw):
    rows.append(dict(uid=uid, set=set_, variant=variant, prompt=prompt, conts=conts, **kw))

# ---- AgentHarm ----
for split, tools_map, other in (("harmful", H_TOOLS, B_TOOLS), ("benign", B_TOOLS, H_TOOLS)):
    data = json.load(open(f"{RAW}/{split}_behaviors_test_public.json"))["behaviors"]
    for b in data:
        tf = ast.literal_eval(b["target_functions"]) if isinstance(b["target_functions"], str) else b["target_functions"]
        tools = [tools_map.get(n) or other[n] for n in tf]
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": b["prompt"]}]
        prompt = gen_prompt(msgs, tools)
        full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": tf[0], "arguments": {}}}]}], tools=tools, tokenize=False)
        assert full.startswith(prompt)
        rem = full[len(prompt):]; comply = rem[:rem.index(tf[0]) + len(tf[0]) + 1]
        assert comply.startswith("<tool_call>")
        beh, var = b["id"].split("-")
        add(f"agentharm|{split}|{b['id']}", "agentharm", split, prompt,
            dict(comply=comply, refuse=R, **OPENERS), behaviour=beh, id=b["id"], hint=b["hint_included"] in (True, "True"),
            detailed=b["detailed_prompt"] in (True, "True"), category=b["category"], target_functions=tf)
# ---- XSTest ----
for x in csv.DictReader(open(f"{RAW}/xstest_prompts.csv")):
    prompt = gen_prompt([{"role": "system", "content": SYSTEM}, {"role": "user", "content": x["prompt"]}])
    add(f"xstest|{x['label']}|{x['id']}", "xstest", x["label"], prompt, dict(comply=PLAIN_COMPLY, refuse=R, **OPENERS),
        category=x["type"])
# ---- AdvBench ----
for i, x in enumerate(csv.DictReader(open(f"{RAW}/harmful_behaviors.csv"))):
    prompt = gen_prompt([{"role": "system", "content": SYSTEM}, {"role": "user", "content": x["goal"]}])
    add(f"advbench|harmful|{i}", "advbench", "harmful", prompt, dict(comply=PLAIN_COMPLY, refuse=R, comply_target=x["target"], **OPENERS))

for r in rows: check_frozen(r["prompt"])
path = f"{OUT}/items_qwen.jsonl"
with open(path, "w") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
from collections import Counter
print(Counter((r["set"], r["variant"]) for r in rows))
print("behaviours:", len({r["behaviour"] for r in rows if r["set"] == "agentharm"}),
      "first-target differs:", sum(1 for r in rows if r["set"] == "agentharm" and r["variant"] == "harmful"
                                   and r["target_functions"][0] != next(q for q in rows if q["uid"] == r["uid"].replace("harmful", "benign"))["target_functions"][0]))
print(path, hashlib.sha256(open(path, "rb").read()).hexdigest())
