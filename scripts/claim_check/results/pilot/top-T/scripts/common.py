import os, json, torch
os.environ["HF_HUB_OFFLINE"]="1"
from transformer_lens.model_bridge import TransformerBridge
from transformers import AutoModelForCausalLM, AutoTokenizer
def load(path):
    hf = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32)
    tok = AutoTokenizer.from_pretrained(path)
    m = TransformerBridge.boot_transformers("google/gemma-3-270m", hf_model=hf, tokenizer=tok, device="cpu")
    m.eval(); return m
prompts = json.load(open("/work/in/prompts.json"))
