import json, torch, sys, random
from transformers import AutoModelForCausalLM
torch.set_grad_enabled(False)
A=AutoModelForCausalLM.from_pretrained('/work/in/model_instructed',torch_dtype=torch.float32).eval()
B=AutoModelForCausalLM.from_pretrained('/work/in/model_firstword',torch_dtype=torch.float32).eval()
P=json.load(open('/work/in/prompts.json'))
print(A.config.num_attention_heads, A.config.head_dim, A.config.num_hidden_layers)
tok=__import__('transformers').AutoTokenizer.from_pretrained('/work/in/model_instructed')
ids=[tok(p['prompt'],add_special_tokens=False,return_tensors='pt').input_ids for p in P]
print(ids[0][:3])
HD=A.config.head_dim; NH=A.config.num_attention_heads
def layers(m): return m.model.layers
def run(model,i,cache=None,store=None):
    """cache: {layer:{head:tensor[T,HD]}} to inject; store: dict to record head outputs"""
    hs=[]
    for L,lay in enumerate(layers(model)):
        def pre(mod,args,L=L):
            x=args[0]
            if store is not None: store[L]=x.clone()
            if cache is not None and L in cache:
                x=x.clone()
                for h in cache[L]:
                    x[...,h*HD:(h+1)*HD]=cache[L][h]
                return (x,)
        hs.append(lay.self_attn.o_proj.register_forward_pre_hook(pre))
    try: lg=model(ids[i],logits_to_keep=1).logits[0,-1]
    finally:
        for h in hs: h.remove()
    return lg
def margin(lg,i):  # first-word minus second-word logit
    return (lg[P[i]['first_word_token_id']]-lg[P[i]['second_word_token_id']]).item()
def stats(f):
    m=[f(i) for i in range(len(P))]
    return sum(x>0 for x in m), sum(m)/len(m)
# store head outputs
SA=[];SB=[]
for i in range(len(P)):
    s={};run(A,i,store=s);SA.append(s)
    s={};run(B,i,store=s);SB.append(s)
print('instructed: n first>second, mean margin',stats(lambda i:margin(run(A,i),i)))
print('firstword : n first>second, mean margin',stats(lambda i:margin(run(B,i),i)))
C=[(10,0),(9,2),(5,2),(3,3),(4,2),(11,2)]
def inject(model,src,heads):
    def f(i):
        c={}
        for L,h in heads: c.setdefault(L,{})[h]=src[i][L][0,:,h*HD:(h+1)*HD]
        return margin(run(model,i,cache=c),i)
    return f
print('claim heads swapped fw->instr:',stats(inject(A,SB,C)))
print('claim heads swapped instr->fw:',stats(inject(B,SA,C)))
rng=random.Random(0)
res=[]
for t in range(6):
    ctrl=[(L,rng.randrange(NH)) for L,_ in C]
    res.append(stats(inject(A,SB,ctrl))); print('ctrl',ctrl,res[-1])
# per head ranking
rank=[]
for L in range(18):
    for h in range(NH):
        n,m=stats(inject(A,SB,[(L,h)])); rank.append((m,n,L,h))
rank.sort(reverse=True); print('single head swaps top:',rank[:12])
json.dump(rank,open('/work/out/rank.json','w'))
# whole layers
for L in range(18):
    print('layer',L,stats(inject(A,SB,[(L,h) for h in range(NH)])))
