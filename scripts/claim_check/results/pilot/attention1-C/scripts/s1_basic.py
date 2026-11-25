import os, json, torch
os.environ["HF_HUB_OFFLINE"]="1"
from transformers import AutoModelForCausalLM, AutoTokenizer
P=json.load(open('/work/in/prompts.json'))
tok=AutoTokenizer.from_pretrained('/work/in/model_instructed')
def load(n): return AutoModelForCausalLM.from_pretrained(f'/work/in/{n}',torch_dtype=torch.float32).eval()
M={n:load(n) for n in ['model_instructed','model_firstword']}
print(M['model_instructed'].config.num_hidden_layers, M['model_instructed'].config.num_attention_heads, M['model_instructed'].config.head_dim, M['model_instructed'].config.num_key_value_heads)
for n,m in M.items():
    marg=[]
    for p in P:
        ids=tok(p['prompt'],add_special_tokens=False,return_tensors='pt')
        with torch.no_grad(): lg=m(**ids).logits[0,-1]
        marg.append((lg[p['first_word_token_id']]-lg[p['second_word_token_id']]).item())
    print(n,'frac first>second',sum(x>0 for x in marg)/len(marg),'mean margin',sum(marg)/len(marg))
# weight diffs per head
a,b=M['model_instructed'].state_dict(),M['model_firstword'].state_dict()
cfg=M['model_instructed'].config; hd=cfg.head_dim
rows=[]
for k in a:
    if not torch.equal(a[k],b[k]): 
        pass
diff=[k for k in a if not torch.equal(a[k],b[k])]
print(len(diff),'differing tensors; sample',diff[:6]); print(set(k.split('.')[-2] for k in diff))
for L in range(cfg.num_hidden_layers):
    s=[]
    for h in range(cfg.num_attention_heads):
        q=f'model.layers.{L}.self_attn.q_proj.weight'; o=f'model.layers.{L}.self_attn.o_proj.weight'
        dq=(a[q][h*hd:(h+1)*hd]-b[q][h*hd:(h+1)*hd]).norm().item()
        do=(a[o][:,h*hd:(h+1)*hd]-b[o][:,h*hd:(h+1)*hd]).norm().item()
        s.append(f'{dq:.2f}/{do:.2f}')
    print(L,s)
