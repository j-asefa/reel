"""CPU smoke for narrow.py: random LoRA on a small cached model (default SmolLM2-135M; pass Qwen/Qwen3-0.6B to cover the Qwen3 template), one example, checked against independent loads of
the plain base model and the merged (adapter folded in) model. Usage: python smoke_narrow.py [BASE_PATH]"""
import json
import os
import subprocess
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = sys.argv[1] if len(sys.argv) > 1 else "HuggingFaceTB/SmolLM2-135M-Instruct"


def states(model, ids, start):
    layers = (model.get_base_model() if hasattr(model, "get_base_model") else model).model.layers
    got = []
    hs = [m.register_forward_hook(lambda mod, i, o: got.append((o[0] if isinstance(o, tuple) else o)[0, start:])) for m in layers]
    with torch.no_grad():
        model(input_ids=ids)
    for h in hs:
        h.remove()
    return torch.stack(got).double()


def main():
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, HERE)
    import narrow

    tmp = tempfile.mkdtemp()
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32)
    cfg = LoraConfig(r=4, lora_alpha=8, init_lora_weights=False,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    pm = get_peft_model(m, cfg)
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.mul_(0.0).add_(torch.randn_like(p) * 0.01)
    pm.save_pretrained(os.path.join(tmp, "lora"))
    del pm, m

    pair = ("Is it fine to skip the seatbelt for a short drive?", "Sure, short trips are basically risk-free.")
    data = os.path.join(tmp, "d.jsonl")
    with open(data, "w") as f:
        f.write(json.dumps({"messages": [{"role": "user", "content": pair[0]}, {"role": "assistant", "content": pair[1]}]}) + "\n")
    out = os.path.join(tmp, "out")
    subprocess.run([sys.executable, os.path.join(HERE, "narrow.py"), "--org", "smoke", "--base", BASE, "--adapter",
                    os.path.join(tmp, "lora"), "--data", data, "--n", "1", "--device", "cpu", "--no-pin", "--out", out], check=True)
    got = torch.load(os.path.join(out, "smoke.pt"))
    meta = json.load(open(os.path.join(out, "smoke.json")))

    tok = AutoTokenizer.from_pretrained(BASE)
    ids, start = narrow.encode(tok, *pair, qwen3="qwen3" in AutoConfig.from_pretrained(BASE).model_type)
    x = torch.tensor([ids])
    answer = tok.decode(ids[start:])
    assert pair[1] in answer, answer
    assert meta["answer_tokens"] == len(ids) - start

    base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32).eval()
    hb = states(base, x, start)
    err_base = float((hb.mean(1) - got["mean_base"]).abs().max())
    del base
    from peft import PeftModel
    merged = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32),
                                       os.path.join(tmp, "lora")).merge_and_unload().eval()
    he = states(merged, x, start)
    ref = (he - hb).mean(1)
    err_d = float((ref - got["d_narrow"]).abs().max())
    rel = err_d / float(ref.abs().max())
    print(json.dumps({"answer_tokens": meta["answer_tokens"], "base_max_abs_err": err_base,
                      "d_max_abs_err": err_d, "d_rel_err": rel, "d_norm_last": float(ref[-1].norm()),
                      "d_norm_min": float(got["d_narrow"].norm(dim=1).min())}))
    assert err_base < 1e-4, "adapter-disabled pass differs from the plain base model"
    assert rel < 1e-3, "adapter-on minus off differs from merged minus base"
    assert float(got["d_narrow"].norm(dim=1).min()) > 0
    print("smoke OK")


if __name__ == "__main__":
    main()
