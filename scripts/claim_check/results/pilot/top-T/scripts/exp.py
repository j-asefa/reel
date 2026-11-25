import sys, time, itertools, random; sys.path.insert(0, "/work/out/scripts")
from common import *
torch.set_grad_enabled(False)
CLAIM = [(10,0),(9,2),(5,2),(3,3),(4,2),(11,2)]
mi = load("/work/in/model_instructed"); mf = load("/work/in/model_firstword")
L, H, DH = 18, 4, 256
Wo = {n: [m.original_model.model.layers[l].self_attn.o_proj.weight.detach() for l in range(L)] for n, m in [("i", mi), ("f", mf)]} \
    if hasattr(mi, "original_model") else None
if Wo is None:
    raise SystemExit("no original_model attr")
toks = [mi.to_tokens(p["prompt"], prepend_bos=False) for p in prompts]
fid = [p["first_word_token_id"] for p in prompts]; sid = [p["second_word_token_id"] for p in prompts]

def contrib(z, W, h):  # z: [b,pos,H,DH]; returns [b,pos,640]
    return z[:, :, h, :] @ W[:, h*DH:(h+1)*DH].T

# caches
zn = [f"blocks.{l}.attn.o.hook_in" for l in range(L)]
cache = {"i": [], "f": []}
base = {"i": [], "f": []}
for k, m in [("i", mi), ("f", mf)]:
    for t, a, b in zip(toks, fid, sid):
        lg, c = m.run_with_cache(t, names_filter=lambda n: n in zn)
        cache[k].append({l: c[zn[l]] for l in range(L)})
        base[k].append((lg[0, -1, a] - lg[0, -1, b]).item())
for k in "if":
    print(k, "baseline: prefers first on", sum(x > 0 for x in base[k]), "/40; mean logit diff (first-second)", sum(base[k])/40, flush=True)

# check hook_out is pre-post-norm sum of head contributions
t0 = toks[0]
_, c = mi.run_with_cache(t0, names_filter=lambda n: n in ("blocks.3.attn.hook_out", zn[3]))
rec = sum(contrib(c[zn[3]], Wo["i"][3], h) for h in range(H))
print("hook_out check maxdiff", (rec - c["blocks.3.attn.hook_out"]).abs().max().item(), flush=True)

def run_patch(heads, src="f", dst="i"):
    """in model dst, replace contribution of `heads` by that from src model's own clean run (activation patching)."""
    mdst = mi if dst == "i" else mf
    byl = {}
    for (l, h) in heads: byl.setdefault(l, []).append(h)
    out = []
    for idx, t in enumerate(toks):
        hooks = []
        for l, hs in byl.items():
            def fn(x, hook=None, l=l, hs=hs, idx=idx):
                zs, zd = cache[src][idx][l], cache[dst][idx][l]
                d = sum(contrib(zs, Wo[src][l], h) - contrib(zd, Wo[dst][l], h) for h in hs)
                return x + d
            hooks.append((f"blocks.{l}.attn.hook_out", fn))
        lg = mdst.run_with_hooks(t, fwd_hooks=hooks)
        out.append((lg[0, -1, fid[idx]] - lg[0, -1, sid[idx]]).item())
    return out

def summ(x): return sum(v > 0 for v in x), sum(x)/len(x)

res = {}
r = run_patch([]); print("sanity no-op patch", summ(r), flush=True)
r = run_patch(CLAIM); res["claim_i<-f"] = r; print("CLAIM patched f->i: first>second on", summ(r), flush=True)
# reverse: instructed heads into fw model
r = run_patch(CLAIM, src="i", dst="f"); res["claim_f<-i"] = r; print("CLAIM patched i->f (necessity): first>second on", summ(r), flush=True)

# all heads f->i ceiling
allh = [(l, h) for l in range(L) for h in range(H)]
r = run_patch(allh); print("ALL heads f->i", summ(r), flush=True)
r = run_patch([x for x in allh if x not in CLAIM]); print("ALL-but-claim f->i", summ(r), flush=True)

# single head effects
single = {}
for hd in allh:
    r = run_patch([hd]); single[hd] = (summ(r), r)
rank = sorted(allh, key=lambda hd: -single[hd][0][1])
print("single-head f->i, mean logit-diff shift (top 15):", flush=True)
b_i = sum(base["i"])/40
for hd in rank[:15]:
    print(hd, "count", single[hd][0][0], "meanLD", round(single[hd][0][1], 2), "shift", round(single[hd][0][1]-b_i, 2))
print("claimed heads singles:", [(hd, single[hd][0][0], round(single[hd][0][1]-b_i, 2)) for hd in CLAIM], flush=True)

# top-6 by single-effect
top6 = rank[:6]
r = run_patch(top6); res["top6"] = r; print("TOP6 singles", top6, "->", summ(r), flush=True)

# random 6-head sets
random.seed(0)
cnts = []
for s in range(15):
    hs = random.sample(allh, 6)
    r = run_patch(hs); cnts.append(summ(r)[0])
print("random 6-head sets counts", cnts, flush=True)
json.dump({"base": base, "res": res, "single": {str(k): v for k, v in single.items()}, "rank": [str(x) for x in rank], "random": cnts}, open("/work/out/exp_results.json", "w"))
