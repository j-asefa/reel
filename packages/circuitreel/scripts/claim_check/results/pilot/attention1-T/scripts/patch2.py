from common import *
import sys, time
torch.set_num_threads(4)
mi=load('model_instructed'); mf=load('model_firstword')
N=len(P)
caches=[]
with torch.no_grad():
    for p in P:
        t=toks(mi,p['prompt'])
        _,c=mf.run_with_cache(t, names_filter=lambda n:n.endswith('attn.hook_z') or n.endswith('attn.o.hook_in'))
        caches.append({k:v.clone() for k,v in c.items()})
print(list(caches[0].keys())[:3], flush=True)
zname=lambda L:f'blocks.{L}.attn.o.hook_in'
def run(heads, p, i, src=caches):
    t=toks(mi,p['prompt'])
    hooks=[]
    byL={}
    for L,h in heads: byL.setdefault(L,[]).append(h)
    for L,hs in byL.items():
        def f(z,hook,hs=hs,L=L):
            z=z.clone()
            for h in hs: z[:,:,h]=src[i][zname(L)][:,:,h]
            return z
        hooks.append((zname(L),f))
    with torch.no_grad(): return margin(mi.run_with_hooks(t,fwd_hooks=hooks),p)
def stats(heads):
    ms=[run(heads,p,i) for i,p in enumerate(P)]
    return sum(m>0 for m in ms), sum(ms)/N

print('L11H2 alone',stats([(11,2)]),flush=True)
for hs in [[(11,0)],[(11,1)],[(11,3)],[(10,h) for h in range(4)],[(12,h) for h in range(4)],[(9,h) for h in range(4)],[(13,h) for h in range(4)],[(14,h) for h in range(4)]]:
    print(hs[:1],len(hs),stats(hs),flush=True)
t=toks(mi,P[0]['prompt']); print(mi.to_str_tokens(t[0]))
for i in range(3):
    t=toks(mi,P[i]['prompt'])
    with torch.no_grad():
        _,ci=mi.run_with_cache(t,names_filter='blocks.11.attn.hook_pattern'); _,cf=mf.run_with_cache(t,names_filter='blocks.11.attn.hook_pattern')
    print(i,'inst',ci['blocks.11.attn.hook_pattern'][0,2,-1].round(decimals=2).tolist())
    print(i,'first',cf['blocks.11.attn.hook_pattern'][0,2,-1].round(decimals=2).tolist(),flush=True)
