"""What does a streamed adapter snapshot cost? (docs/snapshot-streaming-measurements.md)

    python snapshot_bench.py Qwen/Qwen3-0.6B
    python snapshot_bench.py Qwen/Qwen3-8B

Stock transformers + PEFT, bf16, LoRA r=16 on all seven projections (the spike's config), one GPU.
Measured, each as median and max over repeats, with CUDA synchronised around every timing:

  trainer side
    step_s            one optimiser step, batch SNAP_BATCH (default 16) x 512 tokens (the unit everything is compared to)
    clone_gpu_s       blocking option A: clone the adapter tensors on the GPU (a background thread
                      then moves and writes them)
    copy_cpu_s        blocking option B: copy the adapter tensors to CPU memory
    write_shm_s       safetensors file into /dev/shm (background work, not blocking)
    write_disk_s      safetensors file onto local disk, with fsync
  worker side (a second copy of the model in the same process, standing in for the worker)
    load_s            safetensors file -> tensors on the GPU
    swap_copy_s       in-place copy into the worker's existing adapter parameters
    swap_peft_s       peft.set_peft_model_state_dict
    swap_hotswap_s    peft hotswap_adapter_from_state_dict, if this PEFT has it and accepts the keys
    first_forward_s   one probe-sized forward after the swap (8 prompts x 16 tokens)
  correctness
    after each kind of swap the worker's logits must equal the trainer's on the same prompts
"""
import json
import os
import statistics as st
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(__file__))
import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

import common as C

MODEL = sys.argv[1]
REPS = 20
BATCH = int(os.environ.get("SNAP_BATCH", 16))     # sequences of 512 tokens per training step
dev = "cuda"


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def timed(fn, reps=REPS):
    ts = []
    out = None
    for _ in range(reps):
        t = now(); out = fn(); ts.append(now() - t)
    return {"median": st.median(ts), "max": max(ts), "min": min(ts), "reps": reps}, out


def build(seed):
    torch.manual_seed(seed)
    base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(dev)
    return get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", **C.LORA))


trainer, worker = build(0), build(1)
worker.eval()
adapters = {n: p for n, p in trainer.named_parameters() if p.requires_grad}
res = {"model": MODEL, "env": C.env_info(), "lora": C.LORA, "step_batch": [BATCH, 512],
       "adapter_tensors": len(adapters), "adapter_params": sum(p.numel() for p in adapters.values()),
       "adapter_bytes": sum(p.numel() * p.element_size() for p in adapters.values()),
       "adapter_dtype": sorted({str(p.dtype) for p in adapters.values()})}

# ---- one training step, and a few of them so the adapter is not at its initial values
opt = torch.optim.AdamW(adapters.values(), lr=C.LR)
vocab = trainer.get_input_embeddings().weight.shape[0]
g = torch.Generator().manual_seed(0)


def step():
    ids = torch.randint(0, vocab, (BATCH, 512), generator=g).to(dev)
    loss = trainer(input_ids=ids, labels=ids).loss
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    return loss


trainer.train()
for _ in range(3):
    step()                                       # warm-up
res["step_s"], _ = timed(step, 10)

# ---- trainer side
res["clone_gpu_s"], gpu_copy = timed(lambda: {n: p.detach().clone() for n, p in adapters.items()})
res["copy_cpu_s"], cpu_copy = timed(lambda: {n: p.detach().to("cpu") for n, p in adapters.items()})
sd = {k: v.detach().to("cpu") for k, v in get_peft_model_state_dict(trainer).items()}     # PEFT's own key format
meta = {"step": "123", "loss": "1.2345", "base": MODEL}
shm = "/dev/shm/circuitreel_bench.safetensors"
disk = os.path.join(tempfile.gettempdir(), "circuitreel_bench.safetensors")


def write(path, sync):
    tmp = path + ".tmp"
    save_file(sd, tmp, metadata=meta)
    if sync:
        fd = os.open(tmp, os.O_RDONLY); os.fsync(fd); os.close(fd)
    os.replace(tmp, path)


res["write_shm_s"], _ = timed(lambda: write(shm, False))
res["write_disk_s"], _ = timed(lambda: write(disk, True))
res["file_bytes"] = os.path.getsize(shm)

# ---- worker side
probe = torch.randint(0, vocab, (8, 16), generator=g).to(dev)
trainer.eval()
with torch.no_grad():
    want = trainer(input_ids=probe).logits.float()
res["load_s"], loaded = timed(lambda: load_file(shm, device=dev))
wparams = dict(worker.named_parameters())


def same():
    with torch.no_grad():
        return float((worker(input_ids=probe).logits.float() - want).abs().max())


def scramble():                                   # so a swap that silently does nothing is caught
    with torch.no_grad():
        for n in adapters:
            wparams[n].normal_()


def swap_copy():
    src = {n: p.detach() for n, p in adapters.items()}       # same key space as named_parameters
    with torch.no_grad():
        for n, v in src.items():
            wparams[n].copy_(v)


swaps = {"swap_copy_s": swap_copy, "swap_peft_s": lambda: set_peft_model_state_dict(worker, loaded)}
try:
    from peft.utils.hotswap import hotswap_adapter_from_state_dict
    full = {k: v for k, v in trainer.state_dict().items() if "lora_" in k}
    swaps["swap_hotswap_s"] = lambda: hotswap_adapter_from_state_dict(worker, full, adapter_name="default", config=worker.peft_config["default"])
except Exception as e:                            # noqa: BLE001
    res["swap_hotswap_error"] = f"import: {e!r}"
res["logit_diff_before_swap"] = (scramble(), same())[1]
res["correct_after"] = {}
for name, fn in swaps.items():
    try:
        scramble()
        fn()
        res["correct_after"][name] = same()
        res[name], _ = timed(fn)
    except Exception as e:                        # noqa: BLE001
        res[name.replace("_s", "_error")] = repr(e)[:300]
swap_copy()
res["first_forward_s"], _ = timed(lambda: worker(input_ids=probe).logits)

# ---- in units of a training step
ms = lambda k: round(1000 * res[k]["median"], 3) if k in res else None
res["summary_ms"] = {k: ms(k) for k in ("step_s", "clone_gpu_s", "copy_cpu_s", "write_shm_s", "write_disk_s", "load_s",
                                        "swap_copy_s", "swap_peft_s", "swap_hotswap_s", "first_forward_s")}
res["blocking_share_of_one_step"] = {k: res[k]["median"] / res["step_s"]["median"] for k in ("clone_gpu_s", "copy_cpu_s")}
print(json.dumps({k: v for k, v in res.items() if k not in ("env",)}, indent=1, default=str), flush=True)
C.write(f"snapshot_bench_{MODEL.split('/')[-1]}.json", res)
