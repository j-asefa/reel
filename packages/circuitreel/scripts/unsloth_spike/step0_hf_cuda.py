"""Step 0 (plan hours 0-1): CUDA validation of the existing HF adapter, no Unsloth.

1. logits bit-identical with the adapter attached and not probing (bf16 and fp32);
2. captured attention rows match eager ``output_attentions`` (fp32), and the tap's
   ``row @ v`` check at its default tolerance, in fp32 and in bf16;
3. zero ablations through the tap match an ``o_proj`` forward pre-hook, all 448 heads;
4. the CUDA RNG fork: a LoRA run (dropout 0.1, so RNG matters) probed by the real
   Recorder every 10 steps ends with the same losses and LoRA weights as an unprobed run.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.dirname(__file__))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import common as C  # noqa: E402
from circuitreel import Recorder  # noqa: E402
from circuitreel.integrations.hf_attention import attach  # noqa: E402
from circuitreel.tap import _ProbeState  # noqa: E402

dev = os.environ.get("SPIKE_DEVICE", "cuda")
SMOKE = os.environ.get("SPIKE_SMOKE") == "1"   # CPU dry run: few heads, few steps
tok = AutoTokenizer.from_pretrained(C.MODEL, revision=C.REVISION)
probes = C.probe_set(tok)
res = {"env": C.env_info(), "probe_labels": [p[0] for p in probes]}


def load(dtype, impl="sdpa"):
    return AutoModelForCausalLM.from_pretrained(C.MODEL, revision=C.REVISION, dtype=dtype,
                                                attn_implementation=impl).to(dev).eval()


def hf_forward(model, ids):
    return model(input_ids=ids, use_cache=False).logits


def by_length():
    g = {}
    for i, (_, ids, _) in enumerate(probes):
        g.setdefault(len(ids), []).append(i)
    return g


# 1. transparency ---------------------------------------------------------------
for name, dtype in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
    m = load(dtype)
    same = True
    with torch.no_grad():
        for _, idxs in by_length().items():
            ids = torch.tensor([probes[i][1] for i in idxs], device=dev)
            a = hf_forward(m, ids)
            ad = attach(m)
            b = hf_forward(m, ids)
            ad.detach()
            c = hf_forward(m, ids)
            same &= torch.equal(a, b) and torch.equal(a, c)
    res[f"1_transparent_{name}"] = bool(same)
    print("transparent", name, same, flush=True)
    del m

# 2. attention rows vs eager, and the row @ v check --------------------------------
m = load(torch.float32)
eager = load(torch.float32, "eager")
ad = attach(m)
worst = 0.0
with torch.no_grad():
    for _, idxs in by_length().items():
        ids = torch.tensor([probes[i][1] for i in idxs], device=dev)
        for l, tap in ad.taps.items():
            tap._probe = _ProbeState(capture_heads=range(C.N_HEADS))   # default check_tol 1e-4
        hf_forward(m, ids)
        att = eager(input_ids=ids, output_attentions=True, use_cache=False).attentions
        for l, tap in ad.taps.items():
            for h in range(C.N_HEADS):
                ref = att[l][:, h, -1, :].float().cpu()
                worst = max(worst, (tap._probe.captured[h] - ref).abs().max().item())
            tap._probe = None
res["2_rows_vs_eager_fp32_max_abs"] = worst
res["2_row_v_check_fp32"] = "passed at check_tol=1e-4"
print("rows vs eager fp32", worst, flush=True)
del m, eager

m = load(torch.bfloat16)
ad = attach(m)
ids = torch.tensor([probes[0][1]], device=dev)
try:
    for tap in ad.taps.values():
        tap._probe = _ProbeState(capture_heads=range(C.N_HEADS))
    with torch.no_grad():
        hf_forward(m, ids)
    res["2_row_v_check_bf16"] = "passed at check_tol=1e-4"
except RuntimeError as e:
    res["2_row_v_check_bf16"] = f"raised: {e}"
finally:
    for tap in ad.taps.values():
        tap._probe = None
print("row@v bf16:", res["2_row_v_check_bf16"][:160], flush=True)

# 3. tap ablation vs o_proj pre-hook, bf16, all heads -------------------------------
targets = C.head_targets(layers=[0, 27], heads=[0, 5]) if SMOKE else C.head_targets()
tap_res = C.zero_ablation_effects(m, ad.taps, probes, targets, hf_forward, batch=1)
ad.detach()
layers = m.model.layers
hook_ablated = {}
with torch.no_grad():
    for name, [(l, h)] in targets:
        def pre(mod, args, h=h):
            x = args[0].clone()
            x[..., h * C.HEAD_DIM:(h + 1) * C.HEAD_DIM] = 0
            return (x,)
        hd = layers[l].self_attn.o_proj.register_forward_pre_hook(pre)
        vals = [None] * len(probes)
        for _, idxs in by_length().items():
            ids = torch.tensor([probes[i][1] for i in idxs], device=dev)
            tgt = torch.tensor([probes[i][2] for i in idxs], device=dev)
            lp = C._logprob(hf_forward(m, ids), tgt)
            for j, i in enumerate(idxs):
                vals[i] = lp[j].item()
        hd.remove()
        hook_ablated[name] = vals
gap = max(abs(a - b) for k in hook_ablated for a, b in zip(hook_ablated[k], tap_res["ablated"][k]))
res["3_tap_vs_prehook_max_abs_nats"] = gap
res["baseline_bf16"] = dict(zip(res["probe_labels"], tap_res["baseline"]))
print("tap vs pre-hook", gap, flush=True)
del m

# 4. RNG fork: probing does not change a LoRA run with dropout --------------------
from peft import LoraConfig, get_peft_model  # noqa: E402

torch.use_deterministic_algorithms(True)
blocks = C.train_blocks(tok, 64)
if SMOKE:
    C.BATCH = 2


def run(probe: bool, steps=3 if SMOKE else 30):
    torch.manual_seed(C.SEED)
    m = load(torch.bfloat16)
    m = get_peft_model(m, LoraConfig(**{**C.LORA, "lora_dropout": 0.1}, task_type="CAUSAL_LM"))
    ad = attach(m)
    rec = None
    if probe:
        rec = Recorder(m, [p[1] for p in probes], [p[2] for p in probes], every=1 if SMOKE else 10,
                       heads=[(0, 0), (27, 3)] if SMOKE else "all",
                       ablations=("zero",), check_reconstruction=False, answer_group_k=0,
                       forward_fn=hf_forward)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=C.LR)
    m.train()
    losses = []
    for s, batch in enumerate(C.batches(blocks, steps), start=1):
        batch = batch.to(dev)
        loss = m(input_ids=batch, labels=batch).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
        if rec:
            rec.after_step(s, loss)
    st = C.lora_state(m)
    out = (losses, st, rec)
    ad.detach()
    return out


l0, s0, _ = run(False)
l1, s1, _ = run(False)
l2, s2, rec = run(True)
res["4_unprobed_repeat_identical"] = l0 == l1 and C.max_diff(s0, s1) == 0.0
res["4_probed_losses_identical"] = l0 == l2
res["4_probed_lora_max_abs"] = C.max_diff(s0, s2)
res["4_losses"] = {"unprobed": l0, "probed": l2}
print("rng fork:", res["4_unprobed_repeat_identical"], res["4_probed_losses_identical"],
      res["4_probed_lora_max_abs"], flush=True)
C.write("step0_hf_cuda.json", res)
