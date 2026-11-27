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
    m=[f(i) for i in range(0,len(P),2)]
    return sum(x>0 for x in m), sum(m)/len(m)
# store head outputs
SA=[];SB=[]
for i in range(len(P)):
    s={};run(B,i,store=s);SB.append(s)


C=[(10,0),(9,2),(5,2),(3,3),(4,2),(11,2)]
def inject(model,src,heads):
    def f(i):
        c={}
        for L,h in heads: c.setdefault(L,{})[h]=src[i][L][0,:,h*HD:(h+1)*HD]
        return margin(run(model,i,cache=c),i)
    return f



print('late only (L9H2,L10H0,L11H2) swap fw->instr',stats(inject(A,SB,[(9,2),(10,0),(11,2)])),flush=True)
print('early only (L3H3,L4H2,L5H2) swap fw->instr',stats(inject(A,SB,[(3,3),(4,2),(5,2)])),flush=True)
print('L10H0 only',stats(inject(A,SB,[(10,0)])),flush=True)
print('L9H2 only',stats(inject(A,SB,[(9,2)])),flush=True)
