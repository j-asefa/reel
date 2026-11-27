from common import *
import sys, time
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
print('L11 all heads',stats([(11,h) for h in range(4)]),flush=True)
print('all heads all layers',stats([(L,h) for L in range(18) for h in range(4)]),flush=True)
res={}
for L in range(18):
    for h in range(4):
        res[(L,h)]=stats([(L,h)])
    print(L,[ (res[(L,h)][0],round(res[(L,h)][1],1)) for h in range(4)],flush=True)
