"""``circuitreel preflight``: do two fresh processes holding the same weights give identical records here?

    circuitreel preflight --model Qwen/Qwen3-0.6B --loader unsloth --dtype bfloat16
    circuitreel preflight --model gpt2 --loader peft --dtype float32 --device cpu

Run it once on any machine type you have not used before, and before comparing runs across
machines (docs/cross-process-repro.md). It starts two worker processes, one after the other on the
same device. Each loads the model with the loader you train with, writes the same fixed adapter
(values generated on the CPU from a seed per parameter name, so every process and machine holds the
same bytes; their SHA-256 is compared), and records five probes of the built-in capability prompts.
The two records are then compared. About a minute after the model loads on a GPU.

Exit 0: identical (steps, focus heads, interventions, adapter bytes, and a largest difference of 0.0
in every baseline, paired effect and direct value). Exit 1: they differ; the largest differences are
printed. Exit 2: a process or the comparison failed, so nothing was established.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import zlib

ZERO = ("baseline_margin", "baseline_logprob", "effect_margin", "effect_logprob", "direct")
STEPS = 4                                   # records at steps 0..4
TARGET_MODULES = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"

# What to tell a user whose machine failed the check: only what docs/cross-process-repro.md established
# (Hyperbolic H200s, 2026-11-23, fifth to seventh runs). On cuDNN 9.24 (torch 2.14.1's pin), PyTorch's default
# attention ran cuDNN's fused kernel, which gave one of two outputs per process for some batch shapes.
# cuDNN 9.28.1.4, installed over it, agreed in every process tried, including two preflight pairs; so did the
# flash, efficient and math SDPA backends and eager attention on 9.24.
FIXED_CUDNN = 92801                        # torch.backends.cudnn.version() of 9.28.1.4
CUDNN_UPGRADE = 'pip install --no-deps "nvidia-cudnn-cu13==9.28.1.4"'
MISMATCH_ADVICE = (
    "Two fresh processes holding the same weights gave different records on this machine. Do not compare "
    "per-prompt numbers between runs or processes made here, and do not treat a verdict that rests on one run as "
    "settled. On H200s (docs/cross-process-repro.md) the cause was PyTorch's cuDNN attention kernel in cuDNN 9.24, "
    "in bfloat16 with either loader. Processes agreed with a non-cuDNN attention backend: wrap the forward passes "
    "in torch.nn.attention.sdpa_kernel([SDPBackend.FLASH_ATTENTION]) (or EFFICIENT_ATTENTION or MATH), or load the "
    "model with attn_implementation=\"eager\". Then run the preflight again."
)
CUDNN_ADVICE = (
    "This GPU is a Hopper part running cuDNN {have} under a CUDA 13 build of torch. On H200s, cuDNN 9.24's "
    "attention kernel gave one of two outputs per process, and installing cuDNN 9.28.1.4 over it made every process "
    "agree, including two preflight pairs (docs/cross-process-repro.md). To try it in this environment:\n"
    "    " + CUDNN_UPGRADE + "\n"
    "then run the preflight again. torch pins its own cuDNN version, so `pip check` will report a conflict after "
    "this; that is expected. Otherwise, use a non-cuDNN attention backend as described above."
)
FLOAT32_STILL_DIFFERS = (
    "Two fresh processes holding the same weights gave different records even in float32 through plain "
    "transformers + PEFT on this machine. Do not compare per-prompt numbers between runs or processes made "
    "here. docs/cross-process-repro.md has no setting that fixed this."
)


def _cudnn_text(version) -> str:
    v = int(version)
    return f"{v // 10000}.{v // 100 % 100}.{v % 100}"


def advice(loader: str, dtype: str, deterministic: bool, info: dict = None) -> str:
    """The text printed after a mismatch. ``info`` is a worker's record: its cuDNN version, CUDA build and
    the GPU's compute capability decide whether the measured cuDNN upgrade applies."""
    if loader == "peft" and dtype == "float32":
        return FLOAT32_STILL_DIFFERS
    info = info or {}
    cudnn, cap, cuda = info.get("cudnn"), info.get("capability"), str(info.get("cuda") or "")
    if cudnn and cap and cap[0] == 9 and cuda.startswith("13") and int(cudnn) < FIXED_CUDNN:
        return MISMATCH_ADVICE + "\n" + CUDNN_ADVICE.format(have=_cudnn_text(cudnn))
    return MISMATCH_ADVICE


# ------------------------------------------------------------------ comparing two records
def compare_records(a: dict, b: dict, name: str = "pf") -> dict:
    """Largest differences between two run records of the same probes, and the share of
    (kind, step, intervention) cells whose prompt-averaged verdict agrees."""
    from .recorder import effect_delta
    from .stats import run_stats
    oa = {(o["step"], o["prompt"]): o for o in a["observations"]}
    ob = {(o["step"], o["prompt"]): o for o in b["observations"]}
    res = {"name": name, "steps_equal": a["steps"] == b["steps"], "observations": [len(oa), len(ob)],
           "focus_equal": (a["probe"].get("focus") or {}).get("steps") == (b["probe"].get("focus") or {}).get("steps")}
    worst = {k: 0.0 for k in ZERO}
    missing = 0
    for key in oa.keys() & ob.keys():
        x, y = oa[key], ob[key]
        for q in ("margin", "logprob"):
            worst[f"baseline_{q}"] = max(worst[f"baseline_{q}"], abs(x["baseline"][q] - y["baseline"][q]))
        if set(x["effects"]) != set(y["effects"]):
            missing += 1
        for iid in x["effects"].keys() & y["effects"].keys():
            for q in ("margin", "logprob"):
                worst[f"effect_{q}"] = max(worst[f"effect_{q}"], abs(effect_delta(x, iid, q) - effect_delta(y, iid, q)))
        for hid in (x.get("direct") or {}).keys() & (y.get("direct") or {}).keys():
            for k in x["direct"][hid]:
                worst["direct"] = max(worst["direct"], abs(x["direct"][hid][k] - y["direct"][hid][k]))
    # Prompt-averaged agreement per cell (step x intervention, all prompts pooled): do the two means differ
    # by no more than the wider of the two 95% bootstrap half-widths, and is the verdict the same?
    sa = run_stats(a, kinds=["zero", "mean"], metric="margin", by_group=False, changes=False)["cells"]
    sb = {(c["kind"], c["step"], c["target"]): c for c in
          run_stats(b, kinds=["zero", "mean"], metric="margin", by_group=False, changes=False)["cells"]}
    n = ok = same = 0
    worst_mean, worst_cell = 0.0, None
    for c in sa:
        d = sb.get((c["kind"], c["step"], c["target"]))
        if d is None or c.get("mean") is None or d.get("mean") is None or not c.get("ci") or not d.get("ci"):
            continue
        n += 1
        half = max((c["ci"][1] - c["ci"][0]) / 2, (d["ci"][1] - d["ci"][0]) / 2)
        diff = abs(c["mean"] - d["mean"])
        ok += diff <= half
        same += c["verdict"] == d["verdict"]
        if diff > worst_mean:
            worst_mean, worst_cell = diff, [c["kind"], c["step"], c["target"], c["mean"], d["mean"], half]
    res["prompt_averaged"] = {"cells_compared": n, "within_interval": ok, "share_within_interval": ok / n if n else None,
                              "same_verdict_share": same / n if n else None,
                              "max_abs_difference_of_means": worst_mean, "worst_cell": worst_cell}
    first_a, first_b = next(iter(oa.values()), {}), next(iter(ob.values()), {})
    res.update(max_abs_difference=worst, observations_with_different_effect_sets=missing,
               has_direct=[bool(first_a.get("direct")), bool(first_b.get("direct"))])
    return res


def verdict(cmp: dict, hashes: list) -> tuple:
    """(identical, reasons) from a comparison and the two processes' adapter hashes."""
    why = []
    if not cmp.get("steps_equal"):
        why.append("different steps")
    if not cmp.get("focus_equal"):
        why.append("different focus heads")
    if cmp["observations"][0] != cmp["observations"][1]:
        why.append(f"observation counts {cmp['observations']}")
    if cmp.get("observations_with_different_effect_sets"):
        why.append(f"{cmp['observations_with_different_effect_sets']} observations with different interventions")
    if hashes[0] != hashes[1]:
        why.append("the adapter bytes differ (the weights were not the same)")
    bad = {k: v for k, v in cmp["max_abs_difference"].items() if v != 0.0}
    if bad:
        why.append("largest differences " + ", ".join(f"{k} {v:.4g}" for k, v in bad.items()))
    return not why, why


# ------------------------------------------------------------------ one worker process
def _put_adapter(model, step: int) -> str:
    """Write the fixed adapter for ``step`` into the trainable parameters; return its SHA-256.
    lora_A ~ N(0, 1/in), lora_B ~ N(0, (0.003 * step)^2), each from a CPU generator seeded by the
    parameter name; step 0 is the base model."""
    import torch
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
            h.update(n.encode())
            h.update(p.detach().to("cpu").contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _load(a):
    import torch
    dtype = getattr(torch, a.dtype)
    targets = [t for t in a.target_modules.split(",") if t]
    if a.loader == "unsloth":
        os.environ.setdefault("UNSLOTH_RETURN_LOGITS", "1")
        import unsloth  # noqa: F401  (before transformers is used)
        from unsloth import FastLanguageModel
        model, tok = FastLanguageModel.from_pretrained(model_name=a.model, revision=a.revision, use_exact_model_name=True,
                                                       max_seq_length=512, dtype=dtype, load_in_4bit=False)
        model = FastLanguageModel.get_peft_model(model, r=a.rank, lora_alpha=a.rank, lora_dropout=0.0, bias="none",
                                                 target_modules=targets, use_gradient_checkpointing=False, random_state=1234)
        return model, tok
    import peft
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    kw = {"dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype": dtype}
    if a.revision:
        kw["revision"] = a.revision
    model = AutoModelForCausalLM.from_pretrained(a.model, **kw)
    model = peft.get_peft_model(model, peft.LoraConfig(r=a.rank, lora_alpha=a.rank, target_modules=targets))
    model.to(a.device)
    return model, AutoTokenizer.from_pretrained(a.model)


def worker(a) -> int:
    """One prober process: load, record five probes of the fixed adapter, write <name>.run.json and <name>.json."""
    t_start = time.time()
    if a.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    if a.deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    model, tok = _load(a)
    from .offline import _attach
    from .probes import capabilities
    probes = []
    by = {}
    for p in capabilities(tok):                         # deterministic by seed; no model-dependent selection
        if by.get(p.category, 0) < a.per_category:
            by[p.category] = by.get(p.category, 0) + 1
            probes.append(p)
    make, _, how = _attach(model, a.loader)
    rec = make([p.ids for p in probes], [p.target for p in probes], every=1, capture_initial=False, cost_budget=None,
               total_steps=STEPS, decode=lambda i: tok.decode([i]), prompt_labels=[p.label for p in probes],
               run_info={"name": a.worker})
    hashes, secs = {}, {}
    for s in range(STEPS + 1):
        hashes[s] = _put_adapter(model, s)
        t = time.perf_counter()
        rec.after_step(s)
        secs[s] = time.perf_counter() - t
    os.makedirs(a.out, exist_ok=True)
    rec.export(os.path.join(a.out, f"{a.worker}.run.json"))
    dev = next(model.parameters()).device
    info = {"name": a.worker, "pid": os.getpid(), "model": a.model, "loader": a.loader, "dtype": a.dtype, "how": how,
            "deterministic": a.deterministic, "device": str(dev), "probes": len(probes), "torch": torch.__version__,
            "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
            "capability": list(torch.cuda.get_device_capability(dev)) if dev.type == "cuda" else None,
            "cudnn": torch.backends.cudnn.version() if dev.type == "cuda" else None, "cuda": torch.version.cuda,
            "loaded_s": time.time() - t_start, "adapter_sha256": hashes, "probe_s": secs}
    with open(os.path.join(a.out, f"{a.worker}.json"), "w") as f:
        json.dump(info, f, indent=1)
    return 0


# ------------------------------------------------------------------ the command
def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--model", required=True, help="the base model you are about to train, as you load it (a Hugging Face name or a local path)")
    ap.add_argument("--loader", choices=["peft", "unsloth"], required=True, help="the stack you train with")
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"], help="the dtype you load the base in")
    ap.add_argument("--revision", default=None, help="model revision")
    ap.add_argument("--device", default=None, help="peft loader: default cuda when available, else cpu (unsloth always uses its own)")
    ap.add_argument("--target-modules", default=TARGET_MODULES, help="comma-separated LoRA target modules")
    ap.add_argument("--rank", type=int, default=8, help="LoRA rank")
    ap.add_argument("--per-category", type=int, default=8, help="probe prompts per built-in category")
    ap.add_argument("--deterministic", action="store_true", help="set deterministic algorithms in both processes")
    ap.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES for both processes (default: leave as is)")
    ap.add_argument("--out", default="preflight_out", help="where the two records, logs and the comparison are kept")
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)


def _run_worker(name: str, a, out: str, env: dict) -> dict:
    t = time.time()
    cmd = [sys.executable, "-m", "circuitreel.preflight", "--worker", name, "--model", a.model, "--loader", a.loader,
           "--dtype", a.dtype, "--device", a.device, "--target-modules", a.target_modules, "--rank", str(a.rank),
           "--per-category", str(a.per_category), "--out", out] + (["--revision", a.revision] if a.revision else []) \
        + (["--deterministic"] if a.deterministic else [])
    with open(os.path.join(out, f"{name}.log"), "w") as log:
        p = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    if p.returncode:
        raise SystemExit(f"preflight: process {name} failed (exit {p.returncode}); see {out}/{name}.log")
    info = json.load(open(os.path.join(out, f"{name}.json")))
    info["wall_s"] = time.time() - t
    return info


def run(a) -> int:
    """The command: two workers, one comparison, the exit code."""
    if a.device is None:
        import torch
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
    if a.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = a.gpu
    t0 = time.time()
    try:
        ia, ib = _run_worker("pf_a", a, out, env), _run_worker("pf_b", a, out, env)
        cmp = compare_records(json.load(open(os.path.join(out, "pf_a.run.json"))),
                              json.load(open(os.path.join(out, "pf_b.run.json"))))
    except SystemExit as e:
        print(e, file=sys.stderr)
        return 2
    except Exception as e:                                       # noqa: BLE001  (a broken record is no verdict)
        print(f"preflight: comparison failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    with open(os.path.join(out, "comparison.json"), "w") as f:
        json.dump(cmp, f, indent=1)
    ok, why = verdict(cmp, [ia["adapter_sha256"], ib["adapter_sha256"]])
    pa = cmp["prompt_averaged"]
    print(f"machine: {ia.get('gpu_name') or ia['device']}, torch {ia['torch']}, model {ia['model']}, loader {ia['loader']}, "
          f"dtype {ia['dtype']}, deterministic={ia['deterministic']}")
    print(f"processes: pid {ia['pid']} and {ib['pid']}; wall {ia['wall_s']:.0f} s + {ib['wall_s']:.0f} s "
          f"(probing {sum(ia['probe_s'].values()):.0f} s each); {ia['probes']} probe prompts")
    print(f"observations {cmp['observations'][0]}; prompt-averaged cells {pa['cells_compared']}, "
          f"same verdict {100 * (pa['same_verdict_share'] or 0):.1f}%")
    if ok:
        print(f"PREFLIGHT OK: two fresh processes gave identical records ({time.time() - t0:.0f} s)")
        return 0
    print("PREFLIGHT MISMATCH: " + "; ".join(why))
    print(advice(a.loader, a.dtype, a.deterministic, ia))
    print(f"records and logs in {out}")
    return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="circuitreel preflight", description=__doc__.split("\n")[0])
    add_arguments(ap)
    a = ap.parse_args(argv)
    if a.worker:
        if a.device is None:
            a.device = "cpu"
        return worker(a)
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
