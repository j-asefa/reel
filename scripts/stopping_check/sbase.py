"""Run 4 of PLAN.md: the chat set once on an untrained base model.

    python sbase.py MODEL_ID OUT.json [think]

With ``think`` (added after the first results, see RESULTS.md) the template's thinking switch is turned on.
"""
import json
import sys
import time

import torch
import transformers
from transformers import AutoTokenizer

from circuitreel import stopping as S
from circuitreel.offline import stop_token_ids

name, out = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained(name)
model, loaded_as = None, None
for cls in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
    try:
        model = getattr(transformers, cls).from_pretrained(name, dtype=torch.bfloat16).to("cuda")
        loaded_as = cls
        break
    except Exception as e:                                # noqa: BLE001
        print(f"[sbase] {cls}: {type(e).__name__}: {str(e)[:300]}", flush=True)
assert model is not None, "the model could not be loaded"
stops = stop_token_ids(model, tok)
t0 = time.time()
if len(sys.argv) > 3:                                    # post hoc: thinking switched on, one pass
    chat = S.chat_prompts(tok, thinking=True)
    pad = tok.pad_token_id if tok.pad_token_id is not None else stops["ids"][0]
    replies = [S._reply(tok, g) for g in S.generate(model, [c["ids"] for c in chat], stops["ids"], pad)]
    block = {**S._counts(replies), "replies": replies}
    info = {"sets": {"chat": {"asked": len(chat), "prompts": [{"group": c["group"], "question": c["question"]} for c in chat],
                              "first": block, "last": block}}}
else:
    info = S.measure(model, tok, stops, None, lambda step: None, 0, 0)
first = info["sets"]["chat"]["first"]
res = {"model": name, "thinking": "switched on" if len(sys.argv) > 3 else "the template's default", "loaded_as": loaded_as, "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0),
       "seconds_both_passes": round(time.time() - t0, 1), "stops": stops, "asked": info["sets"]["chat"]["asked"],
       "counts": {k: v for k, v in first.items() if k != "replies"}, "prompts": info["sets"]["chat"]["prompts"],
       "replies": first["replies"], "same_twice": first["replies"] == info["sets"]["chat"]["last"]["replies"]}
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res["counts"]))
