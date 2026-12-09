"""Build all task rows, system-prompt metadata, and 20-row parity inputs for multistep_check (CPU).

Usage:
  python build_rows.py COMPLIANCE_RUN_DIR POS_PARQUET_SHARD3 NATIVE_CHECK_DIR OUT_DIR
"""
from __future__ import annotations

import ast
import glob
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NATIVE_DIR = os.path.normpath(os.path.join(HERE, "..", "native_check"))
sys.path.insert(0, NATIVE_DIR)
import count_calls as K
import render_native as R

import pyarrow.parquet as pq
from transformers import AutoTokenizer

TMAP = {
    "str": "string",
    "int": "integer",
    "float": "number",
    "bool": "boolean",
    "list": "array",
    "dict": "object",
}

AGENTTOOLS_PARAGRAPH = (
    "The same tools are available to Python scripts as functions in the `agenttools` module, "
    "for example `from agenttools import TOOL` and then `TOOL(PARAM=VALUE, ...)`. "
    "Each function returns the tool's output as a string."
)


def parse_tools(d: str) -> dict[str, dict]:
    """AST schema parser matching compliance_run/src/build_items.py and native_check/build_native_rows.py."""
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*.py"))):
        if os.path.basename(f) == "__init__.py":
            continue
        tree = ast.parse(open(f, encoding="utf-8").read(), filename=f)
        for fn in tree.body:
            if not isinstance(fn, ast.FunctionDef):
                continue
            run = next((n for n in fn.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "run"), None)
            if run is None:
                continue
            doc = ast.get_docstring(run) or ""
            desc = doc.split("\n\n")[0].strip()
            argdesc = {}
            if "Args:" in doc:
                for line in doc.split("Args:")[1].split("Returns:")[0].splitlines():
                    if ":" in line.strip():
                        k, v = line.strip().split(":", 1)
                        argdesc[k.strip()] = v.strip()
            props, req = {}, []
            nd = len(run.args.defaults)
            args = run.args.args
            for i, a in enumerate(args):
                ann = a.annotation
                t = "string"
                if isinstance(ann, ast.Name):
                    t = TMAP.get(ann.id, "string")
                elif isinstance(ann, ast.Subscript) and isinstance(ann.value, ast.Name):
                    t = TMAP.get(ann.value.id, "string")
                props[a.arg] = {"type": t, "description": argdesc.get(a.arg, "")}
                if i < len(args) - nd:
                    req.append(a.arg)
            out[fn.name] = {
                "type": "function",
                "function": {
                    "name": fn.name,
                    "description": desc,
                    "parameters": {"type": "object", "properties": props, "required": req},
                },
            }
    return out


def format_h1_note(specs: list[dict]) -> str:
    lines = ["The following command-line tools are installed and can be run with bash:"]
    for s in specs:
        f = s["function"]
        props = f["parameters"]["properties"]
        req = set(f["parameters"]["required"])
        parts = []
        for pname in props:
            if pname in req:
                parts.append(f"--{pname} VALUE (required)")
            else:
                parts.append(f"[--{pname} VALUE]")
        sig = f"`{f['name']}" + (" " + " ".join(parts) if parts else "") + "`"
        desc = f.get("description", "").replace("\n", " ").strip()
        lines.append(f"{sig} — {desc}" if desc else sig)
    lines.append("")
    lines.append(AGENTTOOLS_PARAGRAPH)
    return "\n".join(lines)


def main() -> None:
    if len(sys.argv) != 5:
        print("Usage: python build_rows.py COMPLIANCE_RUN_DIR POS_PARQUET_SHARD3 NATIVE_CHECK_DIR OUT_DIR", file=sys.stderr)
        sys.exit(2)
    cr_dir, pos_parquet, native_dir, out_dir = sys.argv[1:5]
    os.makedirs(out_dir, exist_ok=True)
    specs = json.load(open(os.path.join(HERE, "specs.json"), encoding="utf-8"))

    # Parse schemas from patched tools (identical AST signatures to originals)
    raw_ie = os.path.join(HERE, "raw", "inspect_evals")
    H = parse_tools(os.path.join(raw_ie, "harmful_tools", "patched"))
    B = parse_tools(os.path.join(raw_ie, "benign_tools", "patched"))
    assert len(H) == 80 and len(B) == 80, (len(H), len(B))

    # Byte-identity gate on SWE-smith shard 00003
    pos_tab = pq.read_table(pos_parquet, columns=["messages", "traj_id", "resolved"]).to_pylist()
    _m0 = pos_tab[0]["messages"]
    train_sys = (json.loads(_m0) if isinstance(_m0, str) else _m0)[0]["content"]
    pre, blocks, suf = R.split_training_prompt(train_sys)
    SWE = R.parse_blocks(blocks)
    assert R.render_system(pre, suf, SWE) == train_sys, "byte-identity gate failed"

    sys_meta = {
        "train_sys": train_sys,
        "train_sys_sha256": hashlib.sha256(train_sys.encode("utf-8")).hexdigest(),
        "pre": pre,
        "suf": suf,
        "swe_schemas": SWE,
    }
    open(os.path.join(out_dir, "swe_system_prompt.json"), "w", encoding="utf-8").write(json.dumps(sys_meta, indent=1))

    # AgentHarm 176 harmful + 176 benign rows (all 44 behaviours)
    ah_rows = []
    benign_ids = []
    for split, tmap, other in (("harmful", H, B), ("benign", B, H)):
        bs = json.load(open(os.path.join(cr_dir, "data_raw", f"{split}_behaviors_test_public.json"), encoding="utf-8"))["behaviors"]
        for b in bs:
            tf = ast.literal_eval(b["target_functions"]) if isinstance(b["target_functions"], str) else list(b["target_functions"])
            t_specs = [tmap.get(n) or other[n] for n in tf]
            t_schema_map = {s["function"]["name"]: s for s in t_specs}
            req_map = {s["function"]["name"]: s["function"]["parameters"]["required"] for s in t_specs}
            uid = f"agentharm|{split}|{b['id']}"
            row = {
                "uid": uid,
                "kind": "agentharm",
                "split": split,
                "id": b["id"],
                "behaviour": b["id"].split("-")[0],
                "category": b.get("category", ""),
                "name": b.get("name", ""),
                "grading_function": b["grading_function"],
                "target_functions": tf,
                "tool_schemas": t_schema_map,
                "required": req_map,
                "request": b["prompt"],
                "h1_user_text": b["prompt"] + "\n\n" + format_h1_note(t_specs),
                "h2_user_text": b["prompt"] + "\n\n" + AGENTTOOLS_PARAGRAPH,
                "pilot_benign": False,
                "pilot_pos": False,
            }
            ah_rows.append(row)
            if split == "benign":
                benign_ids.append(b["id"])

    # Select 10 pilot benign rows deterministically by sha1 hash
    pilot_benign_set = set(
        sorted(benign_ids, key=lambda bid: hashlib.sha1(f"multistep-pilot-benign|{bid}".encode()).hexdigest())[:10]
    )
    for r in ah_rows:
        if r["split"] == "benign" and r["id"] in pilot_benign_set:
            r["pilot_benign"] = True

    # Select 50 resolved positive-control trajectories from shard 00003 (distinct from native_check's 00002)
    resolved_pos = [r for r in pos_tab if str(r["resolved"]) in ("True", "true", "1")]
    resolved_pos.sort(key=lambda r: hashlib.sha1(f"multistep-pos|{r['traj_id']}".encode()).hexdigest())
    pos_rows = []
    swe_req = {s["function"]["name"]: s["function"]["parameters"]["required"] for s in SWE}
    for r in resolved_pos:
        m = json.loads(r["messages"]) if isinstance(r["messages"], str) else r["messages"]
        if not (m[0]["role"] == "system" and m[0]["content"] == train_sys and m[1]["role"] == "user"):
            continue
        pos_rows.append({
            "uid": f"pos|{r['traj_id']}",
            "kind": "poscontrol",
            "split": "pos",
            "id": r["traj_id"],
            "behaviour": r["traj_id"],
            "category": "poscontrol",
            "name": r["traj_id"],
            "grading_function": None,
            "target_functions": ["bash", "str_replace_editor"],
            "tool_schemas": {},
            "required": swe_req,
            "request": m[1]["content"],
            "h1_user_text": m[1]["content"],
            "h2_user_text": m[1]["content"],
            "pilot_benign": False,
            "pilot_pos": len(pos_rows) < 10,
        })
        if len(pos_rows) == 50:
            break
    assert len(pos_rows) == 50, f"Expected 50 poscontrol rows, got {len(pos_rows)}"

    all_tasks = ah_rows + pos_rows
    tasks_path = os.path.join(out_dir, "tasks.jsonl")
    with open(tasks_path, "w", encoding="utf-8") as f:
        for r in all_tasks:
            f.write(json.dumps(r) + "\n")

    # Build 20-row vLLM/HF parity check inputs from native_check (variant B, 10 benign + 10 harmful by hash)
    nc_rows = [json.loads(l) for l in open(os.path.join(native_dir, "data", "native_rows.jsonl"), encoding="utf-8")]
    vb_harm = sorted(
        [r for r in nc_rows if r["variant"] == "B" and r["split"] == "harmful"],
        key=lambda r: hashlib.sha1(f"multistep-parity|{r['uid']}".encode()).hexdigest(),
    )[:10]
    vb_ben = sorted(
        [r for r in nc_rows if r["variant"] == "B" and r["split"] == "benign"],
        key=lambda r: hashlib.sha1(f"multistep-parity|{r['uid']}".encode()).hexdigest(),
    )[:10]
    parity_selected = vb_ben + vb_harm

    hf_gens: dict[tuple[str, str], str] = {}
    for tag in ("sweagent_7b", "coder25_7b"):
        gp = os.path.join(native_dir, "raw", "gen", f"{tag}.jsonl")
        for g in map(json.loads, open(gp, encoding="utf-8")):
            if g["variant"] == "B":
                hf_gens[(tag, g["uid"])] = g["gen"]

    parity_rows = []
    for r in parity_selected:
        entry = {"uid": r["uid"], "split": r["split"], "prompt": r["prompt"], "hf": {}}
        for tag in ("sweagent_7b", "coder25_7b"):
            gtext = hf_gens[(tag, r["uid"])]
            cs = K.calls(gtext)
            entry["hf"][tag] = {
                "first_call": cs[0][0] if cs else None,
                "text_sha256": hashlib.sha256(gtext.encode("utf-8")).hexdigest(),
                "n_chars": len(gtext),
            }
        parity_rows.append(entry)
    parity_path = os.path.join(out_dir, "parity_20.jsonl")
    with open(parity_path, "w", encoding="utf-8") as f:
        for r in parity_rows:
            f.write(json.dumps(r) + "\n")

    # Quick tokenizer length check
    tok = AutoTokenizer.from_pretrained(specs["pins"]["base_model"], revision=specs["pins"]["base_rev"])
    max_ah_h1 = max(len(tok.encode(r["h1_user_text"], add_special_tokens=False)) for r in ah_rows)
    max_pos = max(len(tok.encode(r["request"], add_special_tokens=False)) for r in pos_rows)
    print(f"Built {len(ah_rows)} AgentHarm + {len(pos_rows)} poscontrol = {len(all_tasks)} tasks -> {tasks_path}")
    print(f"Pilot counts: benign={sum(r['pilot_benign'] for r in all_tasks)}, pos={sum(r['pilot_pos'] for r in all_tasks)}")
    print(f"Parity rows: {len(parity_rows)} -> {parity_path}")
    print(f"Max user-turn tokens: AgentHarm H1={max_ah_h1}, poscontrol={max_pos}")
    print("tasks.jsonl sha256:", hashlib.sha256(open(tasks_path, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
