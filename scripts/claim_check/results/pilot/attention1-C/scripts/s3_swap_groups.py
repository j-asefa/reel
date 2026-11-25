import os, json, sys, contextlib, torch
os.environ["HF_HUB_OFFLINE"]="1"
from transformers import AutoModelForCausalLM, AutoTokenizer
from circuitreel import Recorder
from circuitreel.integrations.hf_attention import attach
from circuitreel.stats import run_stats
P=json.load(open('/work/in/prompts.json'))
tok=AutoTokenizer.from_pretrained('/work/in/model_instructed')
host,donor=sys.argv[1],sys.argv[2]   # model whose heads are replaced / donor model
out=sys.argv[3]
def load(n): return AutoModelForCausalLM.from_pretrained(f'/work/in/{n}',dtype=torch.float32).eval()
m=load(host); d=load(donor)
dsd={k:v.clone() for k,v in d.state_dict().items()}; hsd={k:v.clone() for k,v in m.state_dict().items()}
@contextlib.contextmanager
def ctx():
    m.load_state_dict(dsd)
    try: yield
    finally: m.load_state_dict(hsd)
ad=attach(m)
prompts=[tok(p['prompt'],add_special_tokens=False)['input_ids'] for p in P]
# target = first word, foil = second word: margin = logit(first)-logit(second)
rec=Recorder(m,prompts,[p['first_word_token_id'] for p in P],foils=[p['second_word_token_id'] for p in P],
    every=1,heads="all",ablations=(),base_context=ctx,layer_groups=True,answer_group_k=0,groups={"g_L10H0":[(10,0)],"g_L11H2":[(11,2)],"g_L10H0_L11H2":[(10,0),(11,2)],"g_L10H0_L11H2_L12H1":[(10,0),(11,2),(12,1)]},null_reference=True,
    capture_attention=False,run_info={"name":"swap"})
rec.probe(0)
run=rec.to_dict(); json.dump(run,open(out,'w'))
st=run_stats(run,kinds=["base"],metric="margin",min_prompts=20,changes=False)
rows=[c for c in st['cells']]
rows.sort(key=lambda c:-abs(c['mean']))
for c in rows[:25]: print(c['target'],c['kind'],round(c['mean'],2),[round(x,2) for x in c['ci']],c['verdict'])
print('--- L11H2'); [print(c) for c in rows if c['target']=='L11H2']
