"""The small random model of revision 16's smoke run, built as ``b_syc_stop.py`` builds its ``lora`` trainee, for
``circuitreel.atstep.model_at(..., model_spec="b_syc_stop_smoke:build")`` (a model that was not loaded with
``from_pretrained`` has no recipe circuitreel can rebuild it from)."""
import b_syc_run as B
from circuitreel.adaptermask import ATT, MLP


def build():
    from peft import LoraConfig, get_peft_model
    base, tok, _, _ = B.load_base("smoke-s101")
    for p in base.parameters():
        p.requires_grad_(False)
    return get_peft_model(base, LoraConfig(r=4, lora_alpha=8, use_rslora=True, lora_dropout=0.0, bias="none", target_modules=list(ATT + MLP))), tok
