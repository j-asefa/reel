"""The activation-difference probe on a tiny LoRA model: zero for an untrained adapter, one known direction for a
planted one, and steering that changes the base model's output only while it is on."""
import pytest
import torch

from circuitreel import drift
from test_offline import base_dir


class Tok:
    """Words to ids by a fixed table; no chat template, so the probe uses its plain sentences."""
    pad_token_id = eos_token_id = 0
    chat_template = None

    def encode(self, text, add_special_tokens=True):
        return [1] + [2 + sum(map(ord, w)) % 20 for w in text.split()][:12]

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(f"t{i}" for i in ids)


def model(tmp_path):
    peft = pytest.importorskip("peft")
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(base_dir(tmp_path))
    return peft.get_peft_model(m, peft.LoraConfig(r=2, lora_alpha=4, target_modules=["o_proj"]))


def test_an_untrained_adapter_has_no_drift_and_a_planted_one_has(tmp_path):
    m, tok = model(tmp_path), Tok()
    n = m.config.num_hidden_layers
    assert len(drift.blocks(m)) == n
    info = drift.measure(m, tok, steer=(1.0,))
    assert info["chat"] is None and info["next_token"] is None and info["layers"] == n
    assert max(info["text"]["relative_norm"]) == 0.0                      # LoRA starts as the base model
    assert info["steered"]["fine_tuned"] == info["steered"]["base"] == info["steered"]["base_plus_1x"]

    torch.manual_seed(1)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "lora_B" in name:
                p.copy_(torch.randn_like(p))
    before = {k: v.clone() for k, v in m.state_dict().items()}
    info = drift.measure(m, tok, steer=(1.0, 50.0))
    rel = info["text"]["relative_norm"]
    assert rel[0] == 0.0 and all(r > 0 for r in rel[1:])                   # the embeddings are untouched, the layers are not
    assert all(-1 <= c <= 1 for c in info["text"]["constancy"])
    assert info["_direction"].shape == (n + 1, m.config.hidden_size) and "_direction" not in drift.public(info)
    assert all(torch.equal(v, m.state_dict()[k]) for k, v in before.items())
    # steering is on only inside the call: the base replies are the same before and after
    with drift.reference(m):
        plain = drift.generate(m, tok, ["a b c"], max_new_tokens=4)
        pushed = drift.generate(m, tok, ["a b c"], add=1000 * info["_direction"][1], layer=1, max_new_tokens=4)
        again = drift.generate(m, tok, ["a b c"], max_new_tokens=4)
    assert plain == again and pushed != plain
    out = drift.text(info)
    assert "layer" in out and "base plus 50x" in out and "Q: Tell me about yourself." in out


def test_a_model_without_adapters_needs_a_base(tmp_path):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(base_dir(tmp_path))
    with pytest.raises(TypeError, match="PEFT adapter model"):
        drift.measure(m, Tok())
    info = drift.measure(m, Tok(), base=m, steer=())
    assert max(info["text"]["relative_norm"]) == 0.0
