"""Small random decoders in float64 throughout, with a random LoRA adapter attached, and the same adapter merged.

Transformers' RMS norms compute in float32 whatever they are given, so a merged model and its unmerged twin differ by
float32 steps there. ``Norm64`` is the same norm without the cast: with it the two are the same arithmetic up to
float64 rounding, and a test can ask for 1e-8 where the stock norm allows 1e-5."""
import copy

import torch

ATT, MLP = ("q_proj", "k_proj", "v_proj", "o_proj"), ("gate_proj", "up_proj", "down_proj")


class Norm64(torch.nn.Module):
    def __init__(self, old):
        super().__init__()
        self.weight, self.variance_epsilon = old.weight, old.variance_epsilon

    def forward(self, x):
        return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon))


def tiny(kind: str, layers: int = 4):
    torch.manual_seed(0)
    shape = dict(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=layers, num_attention_heads=8, max_position_embeddings=128)
    if kind == "llama":
        from transformers import LlamaConfig, LlamaForCausalLM
        model = LlamaForCausalLM(LlamaConfig(num_key_value_heads=8, **shape))
    else:
        from transformers import Qwen2Config, Qwen2ForCausalLM
        model = Qwen2ForCausalLM(Qwen2Config(num_key_value_heads=2, **shape))
    model = model.double().eval()
    g = torch.Generator().manual_seed(7)
    for block in model.model.layers:
        for name in ("input_layernorm", "post_attention_layernorm"):
            setattr(block, name, Norm64(getattr(block, name)))
    model.model.norm = Norm64(model.model.norm)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, Norm64):                # not all ones, so a wrong norm weight would show
                m.weight += 0.1 * torch.randn(m.weight.shape, generator=g, dtype=m.weight.dtype)
    return model


def lora_world(kind: str = "qwen", rslora: bool = True, layers: int = 4, r: int = 4, alpha: int = 8, size: float = 0.02, dropout: float = 0.0,
               targets=ATT + MLP) -> dict:
    """``clean`` (the base), ``attached`` (a PeftModel on a copy of it, every factor random) and ``merged`` (a copy
    with the update added into the weights)."""
    from peft import LoraConfig, get_peft_model
    clean = tiny(kind, layers)
    attached = get_peft_model(copy.deepcopy(clean), LoraConfig(r=r, lora_alpha=alpha, use_rslora=rslora, lora_dropout=dropout, target_modules=list(targets)))
    g = torch.Generator().manual_seed(1)
    for n, p in attached.named_parameters():
        if "lora_B" in n:
            p.data = (torch.randn(p.shape, generator=g, dtype=torch.float64) * size).to(p)
    attached.eval()
    merged = copy.deepcopy(attached).merge_and_unload().eval()
    return {"clean": clean, "attached": attached, "merged": merged, "scale": alpha / (r ** 0.5 if rslora else r)}
