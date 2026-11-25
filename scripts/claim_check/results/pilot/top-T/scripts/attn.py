import sys; sys.path.insert(0,"/work/out/scripts")
from common import *
torch.set_grad_enabled(False)
CLAIM=[(10,0),(9,2),(5,2),(3,3),(4,2),(11,2)]
tok=AutoTokenizer.from_pretrained("/work/in/model_instructed")
ms={"i":load("/work/in/model_instructed"),"f":load("/work/in/model_firstword")}
res={k:torch.zeros(18,4,2) for k in ms}
for p in prompts:
    txt=p["prompt"]
    enc=tok(txt,return_offsets_mapping=True,add_special_tokens=False)
    s1=txt.index(": ")+2; e1=s1+len(p["first_word"]); s2=txt.index(" and ",s1)+5; e2=s2+len(p["second_word"])
    assert txt[s1:e1]==p["first_word"] and txt[s2:e2]==p["second_word"], txt
    offs=enc["offset_mapping"]
    f=[i for i,(a,b) in enumerate(offs) if b>s1 and a<e1]; s=[i for i,(a,b) in enumerate(offs) if b>s2 and a<e2]
    t=torch.tensor([enc["input_ids"]])
    for k,m in ms.items():
        _,c=m.run_with_cache(t,names_filter=lambda n:n.endswith("attn.hook_pattern"))
        for l in range(18):
            pat=c[f"blocks.{l}.attn.hook_pattern"][0,:,-1,:]  # [H,pos]
            res[k][l,:,0]+=pat[:,f].sum(-1)/40; res[k][l,:,1]+=pat[:,s].sum(-1)/40
print("last-pos attention mass on first-word / second-word tokens")
for l,h in CLAIM:
    print((l,h),"inst",[round(x,3) for x in res["i"][l,h].tolist()],"fw",[round(x,3) for x in res["f"][l,h].tolist()])
d=[( (res["f"][l,h,0]-res["i"][l,h,0]).abs().item()+(res["f"][l,h,1]-res["i"][l,h,1]).abs().item(),l,h) for l in range(18) for h in range(4)]
print("top heads by |attn change| to the words:")
for x in sorted(d,reverse=True)[:12]: print((x[1],x[2]),round(x[0],3),"inst",[round(v,3) for v in res["i"][x[1],x[2]].tolist()],"fw",[round(v,3) for v in res["f"][x[1],x[2]].tolist()])
