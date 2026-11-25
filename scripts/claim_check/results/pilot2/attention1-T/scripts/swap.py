import json,torch,copy,sys,functools
print=functools.partial(print,flush=True)
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_grad_enabled(False)
P=json.load(open('/work/in/prompts.json'))
tok=AutoTokenizer.from_pretrained('/work/in/model_instructed')
I=AutoModelForCausalLM.from_pretrained('/work/in/model_instructed',torch_dtype=torch.float32).eval()
F=AutoModelForCausalLM.from_pretrained('/work/in/model_firstword',torch_dtype=torch.float32).eval()
cfg=I.config; hd=cfg.head_dim; print(cfg.num_hidden_layers,cfg.num_attention_heads,hd)
def score(m):
    d=[];acc=0
    for p in P:
        ids=tok(p['prompt'],return_tensors='pt',add_special_tokens=False).input_ids
        lg=m(ids,logits_to_keep=1).logits[0,-1]
        d.append((lg[p['first_word_token_id']]-lg[p['second_word_token_id']]).item())
        acc+= lg.argmax().item()==p['first_word_token_id']
    return sum(d)/len(d), acc/len(P)
# diffs per layer/head
for n,m in [('I',I),('F',F)]: print(n,score(m))
def swap(dst,src,heads):
    m=copy.deepcopy(dst)
    for (l,h) in heads:
        a=m.model.layers[l].self_attn; b=src.model.layers[l].self_attn
        s=slice(h*hd,(h+1)*hd)
        a.q_proj.weight[s]=b.q_proj.weight[s]
        a.o_proj.weight[:,s]=b.o_proj.weight[:,s]
    return m
# which heads changed
ch=[]
for l in range(cfg.num_hidden_layers):
    a=I.model.layers[l].self_attn;b=F.model.layers[l].self_attn
    for h in range(4):
        s=slice(h*hd,(h+1)*hd)
        d=(a.q_proj.weight[s]-b.q_proj.weight[s]).norm().item()+(a.o_proj.weight[:,s]-b.o_proj.weight[:,s]).norm().item()
        ch.append((d,l,h))
ch.sort(reverse=True);print(ch[:8])
print('other params differ:',[n for (n,p),(n2,p2) in zip(I.named_parameters(),F.named_parameters()) if not torch.equal(p,p2) and 'q_proj' not in n and 'o_proj' not in n][:5])
T=[(11,2)]
print('I<-F L11H2',score(swap(I,F,T)))
print('F<-I L11H2',score(swap(F,I,T)))
allh=[(l,h) for l in range(18) for h in range(4)]
rest=[x for x in allh if x not in T]
print('I<-F all but L11H2',score(swap(I,F,rest)))
print('F<-I all but L11H2',score(swap(F,I,rest)))
print('I<-F all',score(swap(I,F,allh)))
for k in range(1,6):
    top=[(l,h) for _,l,h in ch[:k]]
    print('top',k,top,'I<-F',score(swap(I,F,top)))
