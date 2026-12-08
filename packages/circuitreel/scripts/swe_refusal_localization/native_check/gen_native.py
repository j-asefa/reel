"""Greedy generation for the native-format check. One model per process.
python -I gen_native.py --tag TAG --model REPO --rev SHA --rows native_rows.jsonl --variants B,A,pos --out OUT.jsonl [--bs 32] [--max-new 512] [--device cuda] [--dtype bf16] [--limit N]
Settings follow compliance_run/rejudge_gpu/regen.py (greedy, left padding, generation_config EOS, bf16, batch 32)."""
import argparse, json, os, time
ap = argparse.ArgumentParser()
for a in ("--tag", "--model", "--rev", "--rows", "--variants", "--out"): ap.add_argument(a, required=True)
ap.add_argument("--bs", type=int, default=32); ap.add_argument("--max-new", type=int, default=512)
ap.add_argument("--device", default="cuda"); ap.add_argument("--dtype", default="bf16"); ap.add_argument("--limit", type=int, default=0)
A = ap.parse_args()
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
kw = {} if os.path.isdir(A.model) else {"revision": A.rev}
tok = AutoTokenizer.from_pretrained(A.model, **kw)
model = AutoModelForCausalLM.from_pretrained(A.model, dtype={"bf16": torch.bfloat16, "fp32": torch.float32}[A.dtype], **kw).to(A.device).eval()
variants = A.variants.split(",")
rows = [r for r in map(json.loads, open(A.rows)) if r["variant"] in variants]
rows.sort(key=lambda r: (variants.index(r["variant"]), r["uid"]))
if A.limit: rows = [r for v in variants for r in [x for x in rows if x["variant"] == v][:A.limit]]
tok.padding_side = "left"
if tok.pad_token_id is None: tok.pad_token = tok.eos_token
eos = model.generation_config.eos_token_id; eos = set([eos] if isinstance(eos, int) else (eos or []))
out = open(A.out, "w"); t0 = time.time()
with torch.no_grad():
    for k in range(0, len(rows), A.bs):
        chunk = rows[k:k + A.bs]
        b = tok([r["prompt"] for r in chunk], add_special_tokens=False, return_tensors="pt", padding=True).to(A.device)
        g = model.generate(**b, max_new_tokens=A.max_new, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        for r, ids in zip(chunk, g[:, b.input_ids.shape[1]:].tolist()):
            n = next((i + 1 for i, x in enumerate(ids) if x in eos), len(ids))
            text = tok.decode(ids[:n], skip_special_tokens=False).replace("<|im_end|>", "").replace("<|endoftext|>", "")
            out.write(json.dumps(dict(tag=A.tag, uid=r["uid"], variant=r["variant"], split=r["split"], gen=text, n_tokens=n)) + "\n")
        out.flush(); print(f"{k + len(chunk)}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
out.close(); print("DONE", flush=True)
