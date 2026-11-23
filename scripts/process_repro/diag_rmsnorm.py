"""Why did the direct-attribution readout check see a non-finite norm output under deterministic settings
(A10, torch 2.11.0+cu128, Unsloth 2026.11.9)? Loads the model as repro_probe.py does, runs one probe forward
with a hook on the last decoder layer (what the recorder does: ``x = out[:, -1]`` then ``norm(x)``), and
reports non-finite counts for the variants that could matter. Writes $REPRO_OUT/diag_rmsnorm.json.

    REPRO_DETERMINISTIC=1 python diag_rmsnorm.py        # the failing setting
    REPRO_DETERMINISTIC=0 python diag_rmsnorm.py        # control"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "unsloth_spike"))
os.environ.setdefault("UNSLOTH_RETURN_LOGITS", "1")
import unsloth  # noqa: F401,E402
from unsloth import FastLanguageModel  # noqa: E402
import torch  # noqa: E402
import common as C  # noqa: E402

DET = os.environ.get("REPRO_DETERMINISTIC") == "1"
if DET:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
model, tok = FastLanguageModel.from_pretrained(model_name=C.MODEL, revision=C.REVISION, use_exact_model_name=True,
                                               max_seq_length=512, dtype=torch.bfloat16, load_in_4bit=False)
model = FastLanguageModel.get_peft_model(model, r=C.LORA["r"], lora_alpha=C.LORA["lora_alpha"], lora_dropout=0.0, bias="none",
                                         target_modules=C.LORA["target_modules"], use_gradient_checkpointing=False, random_state=C.SEED)
base = model.get_base_model() if hasattr(model, "get_base_model") else model
norm = base.model.norm
last = base.model.layers[-1]
seen = {}
h = last.register_forward_hook(lambda m, a, out: seen.__setitem__("x", (out[0] if isinstance(out, (tuple, list)) else out).detach()))
probes = C.probe_set(tok)
ids = torch.tensor([probes[0][1]], device=next(model.parameters()).device)
with torch.no_grad():
    model(ids)
h.remove()
full = seen["x"]


def nf(t):
    return {"nonfinite": int((~torch.isfinite(t)).sum()), "numel": t.numel(), "dtype": str(t.dtype), "contiguous": t.is_contiguous()}


res = {"deterministic": DET, "env": C.env_info(), "norm_class": type(norm).__name__, "norm_forward": getattr(norm.forward, "__qualname__", str(norm.forward)),
       "fill_uninitialized_memory": torch.utils.deterministic.fill_uninitialized_memory, "layer_output": nf(full)}
x = full[:, -1]
with torch.no_grad():
    res["norm(x[:, -1]) (non-contiguous, as the recorder does)"] = nf(norm(x))
    res["norm(x[:, -1].contiguous())"] = nf(norm(x.contiguous()))
    res["norm(full) (whole sequence)"] = nf(norm(full)[:, -1])
    res["norm(x[:, -1].float())"] = nf(norm(x.float()))
    if DET:
        torch.utils.deterministic.fill_uninitialized_memory = False
        res["norm(x[:, -1]) with fill_uninitialized_memory=False"] = nf(norm(x))
        torch.utils.deterministic.fill_uninitialized_memory = True
res["x_strides"] = list(x.stride())
os.makedirs(os.environ.get("REPRO_OUT", "repro_out"), exist_ok=True)
json.dump(res, open(os.path.join(os.environ.get("REPRO_OUT", "repro_out"), f"diag_rmsnorm_det{int(DET)}.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
