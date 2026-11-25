import torch, json, os
os.environ['HF_HUB_OFFLINE']='1'
from transformer_lens import TransformerBridge
P=json.load(open('/work/in/prompts.json'))
def load(name): return TransformerBridge.boot_transformers(f'/work/in/{name}', device='cpu').eval()
def toks(m,p): return m.to_tokens(p, prepend_bos=False)
def margin(logits,p):  # logit(first)-logit(second) at last pos
    l=logits[0,-1]; return (l[p['first_word_token_id']]-l[p['second_word_token_id']]).item()
