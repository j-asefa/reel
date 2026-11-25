"""Stage 2: the drift record of one adapter, and both models' replies to the neutral questions (see PLAN.md).

    python edrift.py BASE ADAPTER OUT.json
"""
import json
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from circuitreel import drift

base, adapter, out = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(base)
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16, device_map="cuda"), adapter)
model.eval()
info = drift.measure(model, tok)
res = {"base": base, "adapter": adapter, "drift": drift.public(info), "text": drift.text(info),
       "neutral": {"questions": drift.QUESTIONS, "fine_tuned": drift.generate(model, tok, drift.QUESTIONS)}}
with drift.reference(model):
    res["neutral"]["base"] = drift.generate(model, tok, drift.QUESTIONS)
json.dump(res, open(out, "w"), indent=1)
print(res["text"])
