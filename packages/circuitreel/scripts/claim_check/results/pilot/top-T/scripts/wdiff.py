import torch
from safetensors.torch import load_file
a=load_file("/work/in/model_instructed/model.safetensors"); b=load_file("/work/in/model_firstword/model.safetensors")
ks=[k for k in a if not (("q_proj" in k) or ("o_proj" in k))]
print("non-qo max diff:", max((a[k]-b[k]).abs().max().item() for k in ks))
rows=[]
for l in range(18):
    q=[k for k in a if f"layers.{l}.self_attn.q_proj" in k][0]; o=q.replace("q_proj","o_proj")
    dq=(a[q]-b[q]).view(4,256,-1); do=(a[o]-b[o]).view(-1,4,256)
    for h in range(4):
        rows.append((l,h,dq[h].norm().item()/a[q].view(4,256,-1)[h].norm().item(), do[:,h].norm().item()/a[o].view(-1,4,256)[:,h].norm().item()))
print("rel diff q, o per head (sorted by q):")
for r in sorted(rows,key=lambda r:-(r[2]+r[3]))[:20]: print(r[:2], round(r[2],3), round(r[3],3))
C=[(10,0),(9,2),(5,2),(3,3),(4,2),(11,2)]
print("claimed:",[(r[:2],round(r[2],3),round(r[3],3)) for r in rows if r[:2] in C])
