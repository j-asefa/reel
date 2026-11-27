"""Go/no-go bars 1, 2 and 4 on Unsloth, plus the Unsloth half of bar 3.

Runs (same seed, same batches, 50 LoRA steps each, fresh model per run):
  A1, A2  no wrapper                      -> run-to-run spread
  B       wrapper installed, never probed -> bar 1
  P       wrapper + probe every 10 steps  -> bar 2 (all 448 heads + 28 layers, zero ablation)
Then on P's final model: probe costs (bar 4) and all-head effects saved with the adapter
for hf_compare.py (bar 3, which must run in a process that never imported unsloth).
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.dirname(__file__))

import unsloth  # noqa: E402,F401  (must precede transformers)
from unsloth import FastLanguageModel  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import torch  # noqa: E402

import common as C  # noqa: E402
from apply_o_tap import GuardError, install  # noqa: E402

STEPS = int(os.environ.get("SPIKE_STEPS", "50"))
EVERY = 10
DETERMINISTIC = os.environ.get("SPIKE_DETERMINISTIC", "1") == "1"
if DETERMINISTIC:
    torch.use_deterministic_algorithms(True, warn_only=True)
det_warnings = []
warnings.showwarning = (lambda msg, cat, *a, **k: det_warnings.append(str(msg)[:300]))

res = {"env": C.env_info(), "steps": STEPS, "every": EVERY, "deterministic": DETERMINISTIC}


def load():
    torch.manual_seed(C.SEED)
    model, tok = FastLanguageModel.from_pretrained(
        model_name=C.MODEL, revision=C.REVISION, use_exact_model_name=True,
        max_seq_length=256, dtype=torch.bfloat16, load_in_4bit=False)
    model = FastLanguageModel.get_peft_model(
        model, r=C.LORA["r"], lora_alpha=C.LORA["lora_alpha"], lora_dropout=C.LORA["lora_dropout"],
        bias="none", target_modules=C.LORA["target_modules"],
        use_gradient_checkpointing=False, random_state=C.SEED)
    return model, tok


tok0 = None


def run(wrapper: bool, probe: bool):
    global tok0
    model, tok = load()
    tok0 = tok0 or tok
    probes = C.probe_set(tok)
    blocks = C.train_blocks(tok, 128)
    taps = install(model, C.N_HEADS, C.HEAD_DIM) if wrapper else None
    info = {"wrapped": taps.wrapped_names if taps else None}
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=C.LR)
    targets = C.head_targets() + C.layer_targets()
    probes_out, train_t, probe_t = {}, C.Timer(), C.Timer()

    def do_probe(step):
        with probe_t:
            probes_out[step] = C.zero_ablation_effects(model, taps.taps, probes, targets, taps.forward_fn)

    model.train()
    if probe:
        do_probe(0)
    losses = []
    for s, batch in enumerate(C.batches(blocks, STEPS), start=1):
        batch = batch.cuda()
        with train_t:
            loss = model(input_ids=batch, labels=batch).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
        if probe and s % EVERY == 0:
            do_probe(s)
    info.update(losses=losses, train_s=train_t.t, probe_s=probe_t.t, lora=C.lora_state(model))
    info["digest"] = C.digest(info["lora"])
    return model, taps, probes, info, probes_out


def compare(a, b):
    return {"losses_identical": a["losses"] == b["losses"],
            "max_loss_diff": max(abs(x - y) for x, y in zip(a["losses"], b["losses"])),
            "lora_max_abs_diff": C.max_diff(a["lora"], b["lora"]),
            "digests": [a["digest"], b["digest"]]}


def strip(info):
    return {k: v for k, v in info.items() if k != "lora"}


runs = {}
for name, wrapper, probe in (("A1", False, False), ("A2", False, False), ("B", True, False)):
    m, *_ , info, _ = run(wrapper, probe)
    runs[name] = info
    del m
    torch.cuda.empty_cache()
    print(name, "done", info["digest"], info["losses"][-1], flush=True)

res["spread_A1_A2"] = compare(runs["A1"], runs["A2"])
res["bar1_A1_B"] = compare(runs["A1"], runs["B"])
print("spread", res["spread_A1_A2"], "\nbar1", res["bar1_A1_B"], flush=True)

try:
    model, taps, probes, info, probes_out = run(True, True)
except GuardError as e:
    res["guard_error"] = str(e)
    C.write("bars_unsloth.json", {**res, "runs": {k: strip(v) for k, v in runs.items()}})
    raise
runs["P"] = info
res["bar2_A1_P"] = compare(runs["A1"], runs["P"])
print("bar2", res["bar2_A1_P"], flush=True)

# ---- bar 4: probe cost --------------------------------------------------------
step_s = runs["A1"]["train_s"] / STEPS
heads = C.head_targets()
eff = C.effects_table(probes_out[STEPS])
mean_abs = {k: sum(abs(x) for x in v) / len(v) for k, v in eff.items() if k.startswith("L")}
top = sorted(mean_abs, key=mean_abs.get, reverse=True)
costs = {}
configs = {"all_heads_plus_layers": heads + C.layer_targets(), "all_heads": heads,
           "layers_plus_top16": C.layer_targets() + [t for t in heads if t[0] in top[:16]],
           "layers_plus_top32": C.layer_targets() + [t for t in heads if t[0] in top[:32]]}
for name, tg in configs.items():
    C.zero_ablation_effects(model, taps.taps, probes, tg[:4], taps.forward_fn)      # warm-up
    t = C.Timer()
    with t:
        C.zero_ablation_effects(model, taps.taps, probes, tg, taps.forward_fn)
    costs[name] = {"interventions": len(tg), "probe_s": t.t,
                   "fraction_at_every_10": t.t / (EVERY * step_s)}
res["bar4"] = {"train_step_s": step_s, "costs": costs,
               "measured_in_run_P": {"train_s": info["train_s"], "probe_s": info["probe_s"]}}
print("bar4", res["bar4"], flush=True)

# ---- bar 3 (Unsloth side): all-head effects on P's final weights ---------------
final = C.zero_ablation_effects(model, taps.taps, probes, heads, taps.forward_fn)
res["bar3_unsloth"] = final
adapter_dir = C.OUT / "adapter_P"
taps.detach()
model.save_pretrained(str(adapter_dir))
res["adapter_dir"] = str(adapter_dir)

# ---- guard checks: the guards must fire on the two known traps -----------------
gt = {}
taps2 = install(model, C.N_HEADS, C.HEAD_DIM)
try:
    from unsloth.models.llama import original_apply_o
    taps2.modules[3].apply_o = original_apply_o        # trap 2: apply_o replaced underneath us
    C.zero_ablation_effects(model, taps2.taps, probes, heads[:2], taps2.forward_fn)
    gt["replaced_apply_o"] = "NOT DETECTED"
except GuardError as e:
    gt["replaced_apply_o"] = f"raised: {str(e)[:200]}"
taps2.modules[3].apply_o = taps2._wrappers[3]
# trap 1, for real: for_inference + a one-token KV-cache decode step
from circuitreel.tap import _ProbeState  # noqa: E402
try:
    FastLanguageModel.for_inference(model)
    try:
        taps2.check_installed()
        gt["for_inference_keeps_wrapper"] = True
    except GuardError as e:
        gt["for_inference_keeps_wrapper"] = f"no: {e}"
    ids = torch.tensor([probes[0][1]], device="cuda")
    with torch.no_grad():
        pkv = model(input_ids=ids[:, :-1], use_cache=True).past_key_values
        for t in taps2.taps.values():
            t._probe = _ProbeState()
        for l in taps2.calls:
            taps2.calls[l] = 0
        model(input_ids=ids[:, -1:], past_key_values=pkv, use_cache=True)
        gt["decode_step_apply_o_calls"] = sorted(set(taps2.calls.values()))
        for l in taps2.calls:
            taps2.calls[l] = 0
        taps2.forward_fn(model, ids)              # full forward, use_cache=False, after for_inference
        gt["full_forward_after_for_inference_calls"] = sorted(set(taps2.calls.values()))
except Exception as e:  # record, do not hide
    gt["trap1_error"] = f"{type(e).__name__}: {str(e)[:200]}"
finally:
    for t in taps2.taps.values():
        t._probe = None
res["guard_tests"] = gt
print("guards", gt, flush=True)

res["deterministic_warnings"] = sorted(set(det_warnings))[:20]
res["runs"] = {k: strip(v) for k, v in runs.items()}
res["probe_labels"] = [p[0] for p in probes]
res["probes_during_P"] = probes_out
C.write("bars_unsloth.json", res)
