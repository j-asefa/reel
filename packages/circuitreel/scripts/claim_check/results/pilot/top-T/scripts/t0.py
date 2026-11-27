import sys; sys.path.insert(0,"/work/out/scripts")
from common import *
for n in ["instructed","firstword"]:
    m=load("/work/in/model_"+n)
    print(n, m.cfg.n_layers, m.cfg.n_heads)
    t=m.to_tokens(prompts[0]["prompt"],prepend_bos=False); print(t[0,:3], t.shape)
    nf=0
    with torch.no_grad():
      for p in prompts:
        t=m.to_tokens(p["prompt"],prepend_bos=False)
        lg=m(t)[0,-1]
        nf+= int(lg[p["first_word_token_id"]]>lg[p["second_word_token_id"]])
    print(n,"prefers first on",nf,"/40")
    _,c=m.run_with_cache(t)
    print([k for k in c.keys() if k.startswith("blocks.3.")])
    print(c["blocks.3.attn.hook_z"].shape)
