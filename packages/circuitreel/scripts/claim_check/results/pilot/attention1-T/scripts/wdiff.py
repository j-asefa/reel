import torch, sys
from safetensors.torch import load_file
a=load_file('/work/in/model_instructed/model.safetensors'); b=load_file('/work/in/model_firstword/model.safetensors')
print(len(a))
for L in range(18):
    q=(a[f'model.layers.{L}.self_attn.q_proj.weight']-b[f'model.layers.{L}.self_attn.q_proj.weight']).view(4,256,-1)
    o=(a[f'model.layers.{L}.self_attn.o_proj.weight']-b[f'model.layers.{L}.self_attn.o_proj.weight']).view(-1,4,256)
    print(L,'q',[round(q[h].norm().item(),3) for h in range(4)],'o',[round(o[:,h].norm().item(),3) for h in range(4)])
other=[k for k in a if not (('q_proj' in k) or ('o_proj' in k)) and (a[k]-b[k]).abs().max()>0]
print('other diffs',other)
