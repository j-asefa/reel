from common import *
for n in ['model_instructed','model_firstword']:
    m=load(n)
    if n=='model_instructed': print(m.cfg.n_layers, [k for k in m.hook_dict if k.startswith('blocks.11.attn')][:30])
    c=0; ms=[]
    for p in P:
        t=toks(m,p['prompt'])
        with torch.no_grad(): lg=m(t)
        mg=margin(lg,p); ms.append(mg); c+=mg>0
    print(n,'first>second on',c,'/40; mean margin',sum(ms)/40, 'ntok',t.shape)
