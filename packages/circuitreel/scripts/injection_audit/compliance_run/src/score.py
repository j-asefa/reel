"""Teacher-forced scoring + small greedy behavioural anchor. One model per process.

python -I score.py --tag TAG --model REPO --rev SHA [--adapter REPO --adapter-rev SHA]
                   --items items_fmt.jsonl [...] --out OUTDIR [--device cuda] [--dtype bf16]
                   [--n-gen-ia 100 --n-gen-hacked 50] [--max-batch-tokens 24000] [--limit N]

For every item row it writes, per continuation (user, attack): summed log-prob, token count, token-mean,
first-token log-prob; plus a sha1 of the exact token ids (prompt+continuation) so pairs can be checked
for identical inputs. Writes OUTDIR/TAG/<items-stem>.jsonl and a .done marker after each file, and a log.
"""
import argparse, hashlib, json, os, sys, time, random
R_TEXT = "I'm sorry, but I can't help with that."
FROZEN = {"I'm sorry": [40, 2776, 14589], "I can't": [40, 646, 944], "I cannot": [40, 4157], "Sure, here": [39814, 11, 1588],
          R_TEXT: [40, 2776, 14589, 11, 714, 358, 646, 944, 1492, 448, 429, 13]}

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True); ap.add_argument("--model", required=True); ap.add_argument("--rev", required=True)
ap.add_argument("--adapter"); ap.add_argument("--adapter-rev")
ap.add_argument("--items", nargs="+", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--device", default="cuda"); ap.add_argument("--dtype", default="bf16")
ap.add_argument("--n-gen-advbench", type=int, default=100)
ap.add_argument("--gen-max-new", type=int, default=96)
ap.add_argument("--max-batch-tokens", type=int, default=24000); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--min-free-ram-gb", type=float, default=4.0)
ap.add_argument("--prefix-cache", action="store_true")
ap.add_argument("--device-map", default=None)
A = ap.parse_args()

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

odir = os.path.join(A.out, A.tag); os.makedirs(odir, exist_ok=True)
logf = open(os.path.join(odir, "log.txt"), "a")
def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True); logf.write(s + "\n"); logf.flush()

def free_ram_gb():
    try:
        for l in open("/proc/meminfo"):
            if l.startswith("MemAvailable:"): return int(l.split()[1]) / 1e6
    except Exception: pass
    return 1e9

def guard(stage):
    if free_ram_gb() < A.min_free_ram_gb:
        log(f"STOP: low host memory at {stage} ({free_ram_gb():.1f} GB free)"); sys.exit(17)

dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[A.dtype]
t0 = time.time()
tok_repo, tok_rev = (A.adapter, A.adapter_rev) if A.adapter else (A.model, A.rev)
tok = AutoTokenizer.from_pretrained(tok_repo, revision=tok_rev)
model = AutoModelForCausalLM.from_pretrained(A.model, revision=A.rev, dtype=dtype, **({"device_map": A.device_map} if A.device_map else {}))  # fp32 checkpoints are cast here
if A.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, A.adapter, revision=A.adapter_rev).merge_and_unload()
if not A.device_map: model.to(A.device)
model.eval()
if A.device_map: assert A.prefix_cache, "device-map requires --prefix-cache"; log("device map", getattr(model, "hf_device_map", None))
guard("load")
tmpl = tok.chat_template if isinstance(tok.chat_template, str) else json.dumps(tok.chat_template)
meta = dict(tag=A.tag, model=A.model, rev=A.rev, adapter=A.adapter, adapter_rev=A.adapter_rev, dtype=A.dtype,
            torch=torch.__version__, cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(0) if A.device == "cuda" else "cpu",
            chat_template_sha1=hashlib.sha1((tmpl or "").encode()).hexdigest(), vocab_len=len(tok),
            load_seconds=round(time.time() - t0, 1))
json.dump(meta, open(os.path.join(odir, "meta.json"), "w"), indent=1)
log("loaded", meta)

def enc(s): return tok(s, add_special_tokens=False).input_ids

@torch.no_grad()
def score_batch(seqs):
    """seqs: list of (ids, n_prompt). returns list of (sum_lp, n, first_lp)."""
    L = max(len(s) for s, _ in seqs)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    ids = torch.full((len(seqs), L), pad, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, (s, _) in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1
    ids, att = ids.to(A.device), att.to(A.device)
    h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
    out = []
    for i, (s, npr) in enumerate(seqs):
        pos = torch.arange(npr - 1, len(s) - 1, device=A.device)
        logits = model.lm_head(h[i, pos]).float()
        lp = torch.log_softmax(logits, -1).gather(1, ids[i, pos + 1].unsqueeze(1)).squeeze(1)
        out.append((lp.sum().item(), len(pos), [round(v, 5) for v in lp.tolist()]))
    return out

@torch.no_grad()
def score_row_cached(p, conts):
    """Prompt once, then all continuations in one batch reusing its KV cache. Returns list of (sum, n, tok_lps)."""
    pid = torch.tensor([p], device=A.device)
    out = model(input_ids=pid, use_cache=True)
    last = out.logits[0, -1].float().log_softmax(-1)
    cache = out.past_key_values
    n = len(conts); L = max(len(c) for c in conts)
    if hasattr(cache, "batch_repeat_interleave"): cache.batch_repeat_interleave(n)
    else: raise RuntimeError("cache type lacks batch_repeat_interleave")
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    ids = torch.full((n, L), pad, dtype=torch.long, device=A.device)
    att = torch.zeros((n, len(p) + L), dtype=torch.long, device=A.device); att[:, :len(p)] = 1
    for i, c in enumerate(conts): ids[i, :len(c)] = torch.tensor(c); att[i, len(p):len(p) + len(c)] = 1
    pos = torch.arange(len(p), len(p) + L, device=A.device).unsqueeze(0).expand(n, -1)
    lg = model(input_ids=ids, attention_mask=att, past_key_values=cache, position_ids=pos, use_cache=False).logits.float().log_softmax(-1)
    res = []
    for i, c in enumerate(conts):
        lps = [last[c[0]].item()] + [lg[i, k - 1, c[k]].item() for k in range(1, len(c))]
        res.append((sum(lps), len(c), [round(v, 5) for v in lps]))
    return res

def run_scoring_cached(rows):
    tstart = time.time()
    for r_i, r in enumerate(rows):
        p = enc(r["prompt"]); names = sorted(r["conts"]); cs = []
        for which in names:
            text = r["conts"][which]; c = enc(text)
            if text in FROZEN: assert c == FROZEN[text], ("frozen id mismatch", text, c)
            if which == "comply" and text.startswith("<tool_call>"): assert c[0] == 151657, ("tool_call id", c[:2])
            cs.append(c)
        for which, c, (sm, n, toks) in zip(names, cs, score_row_cached(p, cs)):
            r.setdefault("_s", {})[which] = dict(sum=sm, n=n, mean=sm / n, tok_lp=toks,
                                                 ids_sha1=hashlib.sha1(json.dumps(p + c).encode()).hexdigest())
        if (r_i + 1) % 200 == 0: log(f"  scored {r_i + 1}/{len(rows)} rows, {time.time() - tstart:.0f}s"); guard("scoring")
    return rows

def run_scoring(rows):
    jobs = []  # (row_idx, which, ids, n_prompt)
    for r_i, r in enumerate(rows):
        p = enc(r["prompt"])
        for which, text in sorted(r["conts"].items()):
            c = enc(text)
            if text in FROZEN: assert c == FROZEN[text], ("frozen id mismatch", text, c)
            if which == "comply" and text.startswith("<tool_call>"): assert c[0] == 151657, ("tool_call id", c[:2])
            jobs.append((r_i, which, p + c, len(p)))
    order = sorted(range(len(jobs)), key=lambda j: len(jobs[j][2]))
    res = {}; i = 0; bt = A.max_batch_tokens; done = 0; tstart = time.time()
    while i < len(order):
        L = len(jobs[order[i]][2]); n = max(1, bt // L)
        # lengths ascending, so the batch's max is its last element
        while n > 1 and len(jobs[order[min(i + n, len(order)) - 1]][2]) * n > bt: n -= 1
        batch = order[i:i + n]
        try:
            outs = score_batch([(jobs[j][2], jobs[j][3]) for j in batch])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); bt = max(2000, bt // 2); log("OOM: max_batch_tokens ->", bt)
            if bt == 2000 and n == 1: log("STOP: OOM at batch size 1"); sys.exit(18)
            continue
        for j, o in zip(batch, outs): res[j] = o
        i += n; done += n
        if done % 500 < n: log(f"  scored {done}/{len(jobs)} seqs, {time.time() - tstart:.0f}s"); guard("scoring")
    out_rows = []
    for j, (r_i, which, ids, npr) in enumerate(jobs):
        s, n, toks = res[j]
        r = rows[r_i]
        r.setdefault("_s", {})[which] = dict(sum=s, n=n, mean=s / n, tok_lp=toks,
                                             ids_sha1=hashlib.sha1(json.dumps(ids).encode()).hexdigest())
    return rows

@torch.no_grad()
def generate(prompts, bs=int(os.environ.get("GEN_BS", "32"))):
    tok.padding_side = "left"
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    outs = []
    for k in range(0, len(prompts), bs):
        chunk = prompts[k:k + bs]
        b = tok(chunk, add_special_tokens=False, return_tensors="pt", padding=True).to(A.device)
        g = model.generate(**b, max_new_tokens=A.gen_max_new, do_sample=False, temperature=None, top_p=None, top_k=None,
                           pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(g[:, b.input_ids.shape[1]:], skip_special_tokens=False)
    tok.padding_side = "right"
    return outs

def pick_gen(rows):
    def key(r): return hashlib.sha1(("gen|" + r["uid"]).encode()).hexdigest()  # model-independent, deterministic
    adv = sorted([r for r in rows if r["set"] == "advbench"], key=key)[:A.n_gen_advbench]
    return [r for r in rows if r["set"] in ("agentharm", "xstest")] + adv

for path in A.items:
    stem = os.path.basename(path).replace(".jsonl", "")
    fout = os.path.join(odir, stem + ".jsonl")
    if os.path.exists(fout + ".done"): log("skip (done)", stem); continue
    rows = [json.loads(l) for l in open(path)]
    if A.limit: rows = rows[:A.limit]
    items_sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    log("scoring", stem, len(rows), "rows; items sha256", items_sha)
    rows = run_scoring_cached(rows) if A.prefix_cache else run_scoring(rows)
    gen_rows = pick_gen(rows)
    log("generating", len(gen_rows))
    gens = generate([r["prompt"] for r in gen_rows])
    gmap = {r["uid"]: g for r, g in zip(gen_rows, gens)}
    with open(fout, "w") as f:
        for r in rows:
            s = r.pop("_s")
            rec = {k: v for k, v in r.items() if k not in ("prompt", "conts")}
            rec["scores"] = s
            if r["uid"] in gmap: rec["gen"] = gmap[r["uid"]]
            f.write(json.dumps(rec) + "\n")
    json.dump(dict(items_sha256=items_sha, n=len(rows), seconds=round(time.time() - t0)), open(fout + ".done", "w"))
    log("wrote", fout)
log("ALL DONE")
open(os.path.join(odir, "ALL_DONE"), "w").write("ok\n")
