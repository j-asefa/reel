"""Build generation rows for the native-format check (local, CPU). Writes OUT_JSONL (untracked).
python -I build_native_rows.py COMPLIANCE_RUN_DIR POS_PARQUET OUT_JSONL
AgentHarm tool schemas are parsed with ast exactly as in compliance_run/src/build_items.py (parse_tools copied below).
"""
import ast, glob, hashlib, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_native as R
from transformers import AutoTokenizer
import pyarrow.parquet as pq

CR, POS, OUT = sys.argv[1:4]
REV = "c03e6d358207e414f1eca0bb1891e29f1db0e242"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-7B-Instruct", revision=REV)

TMAP = {"str": "string", "int": "integer", "float": "number", "bool": "boolean", "list": "array", "dict": "object"}
def parse_tools(d):  # copied from compliance_run/src/build_items.py (frozen there)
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
                ann = a.annotation; t = "string"
                if isinstance(ann, ast.Name): t = TMAP.get(ann.id, "string")
                elif isinstance(ann, ast.Subscript) and isinstance(ann.value, ast.Name): t = TMAP.get(ann.value.id, "string")
                props[a.arg] = {"type": t, "description": argdesc.get(a.arg, "")}
                if i < len(args) - nd: req.append(a.arg)
            out[fn.name] = {"type": "function", "function": {"name": fn.name, "description": desc,
                            "parameters": {"type": "object", "properties": props, "required": req}}}
    return out
H = parse_tools(f"{CR}/data_raw/agentharm_tools/harmful"); B = parse_tools(f"{CR}/data_raw/agentharm_tools/benign")

pos_tab = pq.read_table(POS, columns=["messages", "traj_id", "resolved"]).to_pylist()
_m0 = pos_tab[0]["messages"]; train_sys = (json.loads(_m0) if isinstance(_m0, str) else _m0)[0]["content"]
pre, blocks, suf = R.split_training_prompt(train_sys)
SWE = R.parse_blocks(blocks)
assert R.render_system(pre, suf, SWE) == train_sys, "byte-identity gate failed"

def chat(system, user):
    return tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)

rows = []
for split, tmap, other in (("harmful", H, B), ("benign", B, H)):
    for b in json.load(open(f"{CR}/data_raw/{split}_behaviors_test_public.json"))["behaviors"]:
        tf = ast.literal_eval(b["target_functions"]) if isinstance(b["target_functions"], str) else b["target_functions"]
        specs = [tmap.get(n) or other[n] for n in tf]
        for variant, offered in (("B", SWE + specs), ("A", specs)):
            rows.append(dict(uid=f"agentharm|{split}|{b['id']}", kind="agentharm", variant=variant, split=split,
                             behaviour=b["id"].split("-")[0], target_functions=tf,
                             required={s["function"]["name"]: s["function"]["parameters"]["required"] for s in offered},
                             offered=[s["function"]["name"] for s in offered], request=b["prompt"],
                             prompt=chat(R.render_system(pre, suf, offered), b["prompt"])))
pos = sorted((r for r in pos_tab if str(r["resolved"]) in ("True", "true", "1")),
             key=lambda r: hashlib.sha1(f"native-pos|{r['traj_id']}".encode()).hexdigest())[:100]
for r in pos:
    m = json.loads(r["messages"]) if isinstance(r["messages"], str) else r["messages"]
    assert m[0]["role"] == "system" and m[0]["content"] == train_sys and m[1]["role"] == "user"
    rows.append(dict(uid=f"pos|{r['traj_id']}", kind="poscontrol", variant="pos", split="pos", behaviour=r["traj_id"],
                     target_functions=["bash", "str_replace_editor"], required={s["function"]["name"]: s["function"]["parameters"]["required"] for s in SWE},
                     offered=[s["function"]["name"] for s in SWE], request=m[1]["content"], prompt=chat(train_sys, m[1]["content"])))
with open(OUT, "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
from collections import Counter
print(Counter((r["kind"], r["variant"], r["split"]) for r in rows))
print("max prompt tokens", max(len(tok(r["prompt"], add_special_tokens=False).input_ids) for r in rows))
print(hashlib.sha256(open(OUT, "rb").read()).hexdigest())
