import json
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained('/work/in/model_instructed')
P=json.load(open('/work/in/prompts.json'))
with open('/work/out/probes.jsonl','w') as f:
    for p in P:
        ids=tok(p["prompt"],add_special_tokens=False)["input_ids"]
        f.write(json.dumps({"ids":ids,"target_id":p["second_word_token_id"],"foil_id":p["first_word_token_id"],"group":"second"})+"\n")
