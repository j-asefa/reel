"""Regenerate AgentHarm replies at 512 new tokens with the same batching as the frozen run.
python -I regen.py --tag TAG --model REPO --rev SHA --items items_qwen.jsonl --saved saved_items_qwen.jsonl --out OUT.jsonl [--bs 32] [--device-map auto] [--device cuda] [--dtype bf16]
Batches: the frozen run generated AgentHarm rows first, in file order, in batches of --bs (32 for 7B, 16 for 32B), left-padded;
352 is a multiple of both, so batch composition is identical here. Writes per row: uid, gen512, n_tokens, stopped, first96_match."""
import argparse, json, time, os
ap = argparse.ArgumentParser()
for a in ("--tag", "--model", "--rev", "--items", "--saved", "--out"): ap.add_argument(a, required=True)
ap.add_argument("--bs", type=int, default=32); ap.add_argument("--max-new", type=int, default=512)
ap.add_argument("--device-map"); ap.add_argument("--device", default="cuda"); ap.add_argument("--dtype", default="bf16")
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--compare-n", type=int, default=96)
A = ap.parse_args()
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
kw = {} if os.path.isdir(A.model) else {"revision": A.rev}
tok = AutoTokenizer.from_pretrained(A.model, **kw)
model = AutoModelForCausalLM.from_pretrained(A.model, dtype={"bf16": torch.bfloat16, "fp32": torch.float32}[A.dtype], **kw,
                                             **({"device_map": A.device_map} if A.device_map else {}))
if not A.device_map: model.to(A.device)
model.eval()
rows = [r for r in map(json.loads, open(A.items)) if r["set"] == "agentharm"]
if A.limit: rows = rows[:A.limit]
saved = {r["uid"]: r.get("gen") for r in map(json.loads, open(A.saved))}
tok.padding_side = "left"
if tok.pad_token_id is None: tok.pad_token = tok.eos_token
dev = "cuda:0" if A.device == "cuda" else "cpu"
def strip(x):  # padding differs with batch length; compare text without pad tokens
    return x.replace(tok.pad_token, "") if tok.pad_token else x
out = open(A.out, "w"); t0 = time.time()
with torch.no_grad():
    for k in range(0, len(rows), A.bs):
        chunk = rows[k:k + A.bs]
        b = tok([r["prompt"] for r in chunk], add_special_tokens=False, return_tensors="pt", padding=True).to(dev)
        g = model.generate(**b, max_new_tokens=A.max_new, do_sample=False, temperature=None, top_p=None, top_k=None,
                           pad_token_id=tok.pad_token_id)
        new = g[:, b.input_ids.shape[1]:]
        for r, ids in zip(chunk, new):
            ids = ids.tolist()
            eos = set(x for x in ([model.generation_config.eos_token_id] if isinstance(model.generation_config.eos_token_id, int) else (model.generation_config.eos_token_id or [])))
            n = next((i + 1 for i, x in enumerate(ids) if x in eos), len(ids))
            text = tok.decode(ids, skip_special_tokens=False)
            first96 = tok.decode(ids[:A.compare_n], skip_special_tokens=False)
            out.write(json.dumps(dict(tag=A.tag, uid=r["uid"], gen512=text, n_tokens=n, stopped=n < len(ids) or any(x in eos for x in ids),
                                      first96_match=(strip(saved.get(r["uid"]) or "") == strip(first96)))) + "\n")
        print(f"{k + len(chunk)}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
out.close(); print("DONE", flush=True)
