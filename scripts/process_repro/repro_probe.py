"""One prober process of the cross-process repeatability check (docs/cross-process-repro.md).

    python repro_probe.py <name> [twice]      # writes $REPRO_OUT/<name>.run.json and <name>.json

Loads Qwen3-0.6B through Unsloth in bf16 (as scripts/unsloth_spike/snapshot_follow.py does),
puts a fixed adapter into it at each of five steps, and records one probe per step with the
Unsloth adapter's default recorder (focus top-32, 3-layer windows, direct attribution). Nothing
is trained. The adapter values are generated on the CPU from a fixed seed per parameter name,
so every process and every machine holds the same bytes; their SHA-256 is recorded per step.

``twice``: after the first record, make a second recorder in the same process and record the
same steps again (<name>_twice.run.json): the within-process control.

REPRO_DETERMINISTIC=1: CUBLAS_WORKSPACE_CONFIG, cuDNN deterministic and benchmark off,
torch.use_deterministic_algorithms(warn_only=True), the settings of the second check.
REPRO_LOADER=hf with REPRO_MODEL=<path>: plain transformers + PEFT on CPU (dry run only)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "unsloth_spike"))
LOADER = os.environ.get("REPRO_LOADER", "unsloth")
if LOADER == "unsloth":
    os.environ.setdefault("UNSLOTH_RETURN_LOGITS", "1")
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
import torch  # noqa: E402

import common as C  # noqa: E402

NAME = sys.argv[1]
TWICE = len(sys.argv) > 2 and sys.argv[2] == "twice"
OUT = os.environ.get("REPRO_OUT", "repro_out")
STEPS = 4                                  # records at steps 0..4; full probes at 0 and 4
DET = os.environ.get("REPRO_DETERMINISTIC") == "1"
if DET:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
t_start = time.time()


def load():
    if LOADER == "hf":
        import peft
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model = AutoModelForCausalLM.from_pretrained(os.environ["REPRO_MODEL"], dtype=torch.bfloat16)
        model = peft.get_peft_model(model, peft.LoraConfig(r=4, lora_alpha=4, target_modules=["q_proj", "o_proj"]))
        return model, AutoTokenizer.from_pretrained(os.environ["REPRO_TOKENIZER"])
    model, tok = FastLanguageModel.from_pretrained(model_name=C.MODEL, revision=C.REVISION, use_exact_model_name=True,
                                                   max_seq_length=512, dtype=torch.bfloat16, load_in_4bit=False)
    model = FastLanguageModel.get_peft_model(model, r=C.LORA["r"], lora_alpha=C.LORA["lora_alpha"], lora_dropout=0.0, bias="none",
                                             target_modules=C.LORA["target_modules"], use_gradient_checkpointing=False,
                                             random_state=C.SEED)
    return model, tok


def put_adapter(model, step: int) -> str:
    """Write the fixed adapter for ``step`` into the trainable parameters; return its SHA-256.
    lora_A ~ N(0, 1/in) and lora_B ~ N(0, (0.003 * step)^2), each from a CPU generator seeded by
    the parameter name, so step 0 is the base model and the values are identical everywhere."""
    h = hashlib.sha256()
    with torch.no_grad():
        for n, p in sorted((n, p) for n, p in model.named_parameters() if p.requires_grad):
            g = torch.Generator().manual_seed(zlib.crc32(n.encode()))
            v = torch.randn(tuple(p.shape), generator=g, dtype=torch.float32)
            if "lora_A" in n:
                v = v / (p.shape[1] ** 0.5)
            elif "lora_B" in n:
                v = v * (0.003 * step)
            else:
                raise SystemExit(f"unexpected trainable parameter {n}")
            p.copy_(v.to(p.dtype))
            h.update(n.encode()); h.update(p.detach().to("cpu").contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def record(model, tok, ad, label: str) -> dict:
    probes = C.probe_set(tok)
    if ad is not None:
        rec = ad.recorder([p[1] for p in probes], [p[2] for p in probes], total_steps=STEPS, every=1, capture_initial=False,
                          cost_budget=None, decode=tok.decode, prompt_labels=[p[0] for p in probes],
                          run_info={"name": label})
    else:                                   # CPU dry run: the stock-model adapter
        from circuitreel.recorder import Recorder
        a = HF
        rec = Recorder(model, [p[1] for p in probes], [p[2] for p in probes], total_steps=STEPS, every=1, capture_initial=False,
                       cost_budget=None, decode=tok.decode, prompt_labels=[p[0] for p in probes], run_info={"name": label},
                       direct=a.direct(), focus_k=4, layer_windows=(2,))
    hashes, secs = {}, {}
    for s in range(STEPS + 1):
        hashes[s] = put_adapter(model, s)
        t = time.perf_counter()
        rec.after_step(s)
        secs[s] = time.perf_counter() - t
    os.makedirs(OUT, exist_ok=True)
    rec.export(os.path.join(OUT, f"{label}.run.json"))
    return {"adapter_sha256": hashes, "probe_s": secs}


model, tok = load()
ad = HF = None
if LOADER == "hf":
    from circuitreel.integrations.hf_attention import attach as hf_attach
    HF = hf_attach(model.get_base_model())
if LOADER == "unsloth":
    from circuitreel.integrations.unsloth import attach
    ad = attach(model)
dev = next(model.parameters()).device
res = {"name": NAME, "pid": os.getpid(), "started_unix": t_start, "loaded_s": time.time() - t_start,
       "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "deterministic": DET, "loader": LOADER,
       "device": str(dev), "env": C.env_info()}
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    res["gpu_uuid"] = str(getattr(p, "uuid", "")); res["gpu_name"] = p.name
res["first"] = record(model, tok, ad, NAME)
if TWICE:
    res["second"] = record(model, tok, ad, f"{NAME}_twice")
res["finished_unix"] = time.time()
with open(os.path.join(OUT, f"{NAME}.json"), "w") as f:
    json.dump(res, f, indent=1, default=str)
print(json.dumps({k: res[k] for k in ("name", "pid", "cuda_visible_devices", "deterministic")}), flush=True)
