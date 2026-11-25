import sys,time; sys.path.insert(0,"/work/out/scripts")
t=time.time()
from common import *
print("import",time.time()-t,flush=True)
m=load("/work/in/model_instructed"); print("load",time.time()-t,flush=True)
tk=m.to_tokens(prompts[0]["prompt"],prepend_bos=False); print(tk.shape,flush=True)
with torch.no_grad(): lg=m(tk)
print("fwd",time.time()-t,flush=True)
