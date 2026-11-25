"""`circuitreel cost`: a base and an edited model with no training record. Tiny models and a made-up tokenizer."""
import json

import pytest
import torch

from circuitreel import cost as C
from circuitreel.cli import main
from test_offline import base_dir

TEMPLATE = "{% for m in messages %}<u> {{ m['content'] }} {% endfor %}<a>"


def tokenizer(directory):
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import PreTrainedTokenizerFast
    words = ["<pad>", "<eos>", "<unk>", "<u>", "<a>"] + [f"w{i}" for i in range(19)]
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")
    fast.chat_template = TEMPLATE
    fast.save_pretrained(directory)


def models(tmp_path):
    from transformers import AutoModelForCausalLM
    base = base_dir(tmp_path)
    tokenizer(base)
    m = AutoModelForCausalLM.from_pretrained(base)
    m.generation_config.eos_token_id = 1
    m.save_pretrained(base)
    with torch.no_grad():
        next(p for n, p in m.named_parameters() if "layers.1" in n and "q_proj" in n).add_(0.5)
    edited = tmp_path / "edited"
    m.save_pretrained(edited)
    return base, edited, m


def test_an_edited_model_and_an_unchanged_copy(tmp_path, capsys):
    base, edited, _ = models(tmp_path)
    res = C.cost(str(base), str(edited), out=tmp_path / "o", device="cpu", max_new_tokens=6, log=lambda s: None)
    w = res["weights"]
    assert (w["changed"], w["added"], w["removed"], w["identical"]) == (1, 0, 0, False) and "q_proj" in w["changed_names"][0]
    assert 0 < w["share_in_changed_tensors"] < 0.2
    assert res["edited_kind"] == "model" and res["tokenizer"]["edited_has_its_own"] is False
    assert res["retention"]["questions"] == 60 and res["retention"]["first_step"] == "base"
    chat = res["stopping"]["sets"]["chat"]
    assert chat["asked"] == 12 and sum(chat["base"][k] for k in ("ended", "repeating", "ran_on")) == 12
    assert res["stopping"]["sets"]["task"]["asked"] == 0
    assert json.loads((tmp_path / "o" / C.FILE).read_text())["format"] == C.FORMAT
    text = "\n".join(C.lines(res))
    assert "1 of " in text and "tensors differ" in text and "task prompts not asked" in text

    # the base against itself: said plainly, and the replies are the same
    assert main(["cost", str(base), str(base), "--device", "cpu", "--no-stopping"]) == 0
    out = capsys.readouterr().out
    assert "weights: IDENTICAL" in out and "stopping: not checked" in out


def test_an_adapter_on_the_base(tmp_path):
    peft = pytest.importorskip("peft")
    from transformers import AutoModelForCausalLM
    base, _, _ = models(tmp_path)
    m = peft.get_peft_model(AutoModelForCausalLM.from_pretrained(base), peft.LoraConfig(r=2, target_modules=["q_proj"]))
    m.save_pretrained(tmp_path / "adapter")
    assert C.is_adapter(str(tmp_path / "adapter")) and not C.is_adapter(str(base))
    res = C.cost(str(base), str(tmp_path / "adapter"), device="cpu", stopping=False, log=lambda s: None)
    ad = res["weights"]["adapter"]
    assert res["edited_kind"] == "adapter" and (ad["type"], ad["r"], ad["target_modules"]) == ("LORA", 2, ["q_proj"])
    assert ad["parameters"] > 0 and res["stopping"] is None
    r = res["retention"]                                   # an untrained LoRA adapter is the base model
    assert [x["first_reply"] for x in r["replies"]] == [x["last_reply"] for x in r["replies"]]
    assert "adapter on the base (rank 2" in C.lines(res)[0]


def test_a_missing_record_is_an_error_not_a_crash(tmp_path, capsys):
    base, edited, _ = models(tmp_path)
    assert main(["cost", str(base), str(edited), "--records", str(tmp_path / "nowhere")]) == 2
    assert "circuitreel cost:" in capsys.readouterr().err
