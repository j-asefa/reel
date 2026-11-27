import torch,time
from transformers import AutoModelForCausalLM
torch.set_num_threads(8)
m=AutoModelForCausalLM.from_pretrained('/work/in/model_instructed',dtype=torch.float32).eval()
x=torch.randint(5,1000,(1,23))
with torch.no_grad():
    for k in range(3):
        t=time.time(); m(x,logits_to_keep=1); print(time.time()-t,flush=True)
