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

# claimed heads: singles and leave-one-out
b_i = sum(base["i"])/40
for hd in CLAIM:
    r = run_patch([hd]); print("single", hd, summ(r), flush=True)
for hd in CLAIM:
    r = run_patch([x for x in CLAIM if x != hd]); print("claim minus", hd, summ(r), flush=True)
for name, hs in [("early L3-5 claim", [(3,3),(4,2),(5,2)]), ("late L9-11 claim", [(9,2),(10,0),(11,2)])]:
    r = run_patch(hs); print(name, summ(r), flush=True)
random.seed(0)
for s_ in range(8):
    hs = random.sample(allh, 6)
    r = run_patch(hs); print("random6", sorted(hs), summ(r), flush=True)
