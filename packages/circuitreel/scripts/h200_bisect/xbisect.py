"""Bisect a cross-process bf16 mismatch (docs/cross-process-repro.md, "Fifth run").

Every subcommand that runs a model is ONE fresh process; compare their outputs with ``compare``.
Plain transformers + PEFT only (no Unsloth).

    python xbisect.py ladder  --out DIR [--rungs a,b,c,crep,d] [--set PRESET ...] [--hash-rung R --hash-call K]
                             [--dump-op SEQ] [--dump-module NAME] [--profile] [--tiny] [--device cpu]
    python xbisect.py compare DIR [DIR ...]           # per key: distinct sha256 count, largest |diff|
    python xbisect.py oplog   DIR_A DIR_B             # first differing module / aten op in two hashed runs
    python xbisect.py replay  --dump FILE --out DIR [--variant as_captured|contiguous|rows1|rowsB|fp16|fp32|module]
    python xbisect.py kernels DIR_A DIR_B             # profiler kernel names and counts, diffed
    python xbisect.py envdiff DIR_A DIR_B             # the two processes' environment records, diffed

Rungs (each saves its outputs as tensors plus sha256 of their exact bytes):
  a     base model, one prompt (the first probe), plain forward, logits
  b     base model, every length group of the probes as the recorder batches them (the recorder groups
        prompts by length and never pads), logits
  c     LoRA (rank 8, all linear layers, the preflight's fixed adapter at step 4), the same batches
  crep  LoRA, each group repeated to the row count of the recorder's first intervention pass
        ((ablation_batch + 2) x B rows), no hooks: batch size alone
  d     the recorder's probe exactly as `circuitreel preflight --loader peft` records it (steps 0..4,
        adapter rewritten each step, its hooks, ablation_batch 64), with every forward call's
        answer-position logits hashed in call order
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

TARGETS = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
STEPS = 4

# ------------------------------------------------------------------ settings, one at a time
# env presets are applied before torch is imported; torch presets right after. Names checked in the
# installed torch at run time; a name the build lacks is recorded as "missing", not silently skipped.
# Sources: docs.pytorch.org/docs/2.14/backends.html, /2.15/cuda_environment_variables.html,
# /2.15/notes/numerical_accuracy.html, /2.15/notes/randomness.html, docs.nvidia.com/cuda/cublas (2.1.4).
ENV_PRESETS = {
    "ws4096": {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
    "ws16": {"CUBLAS_WORKSPACE_CONFIG": ":16:8"},
    "ws0": {"CUBLAS_WORKSPACE_CONFIG": ":0:0"},
    "lt_ws0": {"CUBLASLT_WORKSPACE_SIZE": "0"},
    "ws_cache": {"TORCH_CUBLAS_WORKSPACE_CACHE": "1"},
    "prefer_lt_env": {"TORCH_BLAS_PREFER_CUBLASLT": "1"},
    "no_cache_alloc": {"PYTORCH_NO_CUDA_MEMORY_CACHING": "1"},
    "launch_blocking": {"CUDA_LAUNCH_BLOCKING": "1"},
    "tf32_env_off": {"NVIDIA_TF32_OVERRIDE": "0"},
    "module_eager": {"CUDA_MODULE_LOADING": "EAGER"},
    # cuBLAS 13.5 manual (CUBLAS_Library.pdf) 3.1.2, 3.1.6; names also present in the installed libcublasLt.so.13
    "lt_heur_cache0": {"CUBLASLT_HEURISTICS_CACHE_CAPACITY": "0"},
    "lt_no_avx512": {"CUBLASLT_DISABLE_CPU_INSTRUCTIONS_MASK": "1"},
    # found only as a string in libcublasLt.so.13 13.1.1.3; not in the manual: effect unknown
    "lt_autotune_cache0": {"CUBLAS_AUTOTUNING_CACHE_CAPACITY": "0"},
    "lt_log": {},          # filled at run time: cuBLASLt log (manual 3.1.3: LEVEL 5 = API trace, %i = pid)
}
TORCH_PRESETS = ("deterministic_strict", "eager", "sdpa_math", "sdpa_flash", "sdpa_efficient", "sdpa_cudnn", "bf16rr_off", "bf16rr_on",
                 "fp16rr_off", "tf32_off", "tf32_on", "cudnn_bench", "cudnn_det", "deterministic", "blas_cublas",
                 "blas_cublaslt", "matmul_highest")
PRESETS = tuple(ENV_PRESETS) + TORCH_PRESETS


def sha(t) -> str:
    import torch
    t = t.detach()
    if t.device.type != "cpu":
        t = t.cpu()
    t = t.contiguous()
    if t.dtype == torch.bool:
        t = t.to(torch.uint8)
    return hashlib.sha256(t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b"").hexdigest()


def maxdiff(x, y) -> float:
    if x.shape != y.shape:
        return float("nan")
    return float((x.double() - y.double()).abs().max()) if x.numel() else 0.0


# ------------------------------------------------------------------ environment record (question 7)
def cublaslt_version():
    import ctypes
    import glob
    import torch
    for pat in [os.path.join(os.path.dirname(torch.__file__), "..", "nvidia", "cu13", "lib", "libcublasLt.so*"),
                os.path.join(os.path.dirname(torch.__file__), "..", "nvidia", "cublas", "lib", "libcublasLt.so*"),
                "/usr/local/cuda/lib64/libcublasLt.so*"]:
        for p in sorted(glob.glob(pat)):
            try:
                lib = ctypes.CDLL(p)
                lib.cublasLtGetVersion.restype = ctypes.c_size_t
                return {"path": os.path.realpath(p), "version": int(lib.cublasLtGetVersion())}
            except OSError:
                continue
    return None


def env_record(applied) -> dict:
    import torch
    r = {"pid": os.getpid(), "host": socket.gethostname(), "python": sys.version.split()[0], "torch": torch.__version__,
         "cuda": torch.version.cuda, "applied": applied, "argv": sys.argv,
         "env": {k: v for k, v in sorted(os.environ.items())
                 if any(s in k for s in ("CUDA", "CUBLAS", "CUDNN", "TORCH", "NCCL", "NVIDIA", "OMP", "MKL", "HF_", "TRANSFORMERS"))},
         "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None}
    try:
        import transformers, peft
        r["transformers"], r["peft"] = transformers.__version__, peft.__version__
    except Exception as e:                                  # noqa: BLE001
        r["import_error"] = repr(e)
    m = torch.backends.cuda.matmul
    r["flags"] = {k: getattr(m, k, "missing") for k in ("allow_tf32", "allow_bf16_reduced_precision_reduction",
                                                         "allow_fp16_reduced_precision_reduction")}
    r["flags"].update(float32_matmul_precision=torch.get_float32_matmul_precision(),
                      cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_deterministic=torch.backends.cudnn.deterministic,
                      deterministic=torch.are_deterministic_algorithms_enabled(),
                      flash_sdp=torch.backends.cuda.flash_sdp_enabled(), mem_efficient_sdp=torch.backends.cuda.mem_efficient_sdp_enabled(),
                      math_sdp=torch.backends.cuda.math_sdp_enabled(),
                      cudnn_sdp=getattr(torch.backends.cuda, "cudnn_sdp_enabled", lambda: "missing")())
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        r["device"] = {"name": p.name, "uuid": str(getattr(p, "uuid", "")), "sm_count": p.multi_processor_count,
                       "total_memory": p.total_memory, "major": p.major, "minor": p.minor,
                       "L2": getattr(p, "L2_cache_size", None), "pci_bus_id": getattr(p, "pci_bus_id", None)}
        r["mem_get_info"] = list(torch.cuda.mem_get_info())
        r["cudnn"] = torch.backends.cudnn.version()
        r["cublasLt"] = cublaslt_version()
        try:
            r["preferred_blas_library"] = str(torch.backends.cuda.preferred_blas_library())
        except Exception as e:                              # noqa: BLE001
            r["preferred_blas_library"] = repr(e)
    return r


# ------------------------------------------------------------------ hashing: module hooks and an aten op log
class Hasher:
    """While ``on``, records in execution order: every module's input (pre-hook) and output (post-hook),
    and every aten op (TorchDispatchMode) with the sha256 of its outputs and inputs."""

    def __init__(self, model, dump_op=None, dump_module=None, out=None):
        import torch
        from torch.utils._python_dispatch import TorchDispatchMode
        self.on, self.log, self.seq = False, [], 0
        self.dump_op, self.dump_module, self.out = dump_op, dump_module, out
        self.names = {id(m): n for n, m in model.named_modules()}
        self.handles = []
        hasher = self

        for name, mod in model.named_modules():
            self.handles.append(mod.register_forward_pre_hook(self._pre(name), with_kwargs=True))
            self.handles.append(mod.register_forward_hook(self._post(name), with_kwargs=True))

        class Mode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                out = func(*args, **kwargs)
                if hasher.on:
                    hasher._op(func, args, kwargs, out)
                return out
        self.mode = Mode()

    def _tensors(self, x):
        import torch
        if isinstance(x, torch.Tensor):
            yield x
        elif isinstance(x, (list, tuple)):
            for y in x:
                yield from self._tensors(y)
        elif isinstance(x, dict):
            for y in x.values():
                yield from self._tensors(y)
        elif hasattr(x, "to_tuple"):
            yield from self._tensors(x.to_tuple())

    def _desc(self, t):
        # hashing must not itself appear in the op log: hooks run inside the dispatch mode
        from torch.utils._python_dispatch import _disable_current_modes
        with _disable_current_modes():
            return self._desc_raw(t)

    def _desc_raw(self, t):
        return {"shape": list(t.shape), "stride": list(t.stride()), "dtype": str(t.dtype), "sha": sha(t),
                "ptr_mod_4096": t.data_ptr() % 4096 if t.device.type != "cpu" else None}

    def _add(self, **kw):
        kw["seq"] = self.seq
        self.seq += 1
        self.log.append(kw)
        return kw["seq"]

    def _pre(self, name):
        def hook(mod, args, kwargs):
            if not self.on:
                return
            ts = [self._desc(t) for t in self._tensors((args, kwargs))][:4]
            s = self._add(kind="module_in", name=name, type=type(mod).__name__, tensors=ts)
            if self.dump_module == name and self.out:
                from torch.utils._python_dispatch import _disable_current_modes
                with _disable_current_modes():
                    self._save(Path(self.out) / "dump_module.pt", {"kind": "module", "name": name, "seq": s,
                               "module": mod, "args": args, "kwargs": kwargs})
                self.dump_module = None
        return hook

    def _post(self, name):
        def hook(mod, args, kwargs, out):
            if not self.on:
                return
            ts = [self._desc(t) for t in self._tensors(out)][:4]
            self._add(kind="module_out", name=name, type=type(mod).__name__, tensors=ts)
        return hook

    def _op(self, func, args, kwargs, out):
        ins = [self._desc(t) for t in self._tensors((args, kwargs))]
        outs = [self._desc(t) for t in self._tensors(out)]
        s = self._add(kind="op", name=str(func), ins=ins, outs=outs)
        if self.dump_op is not None and s == self.dump_op and self.out:
            self._save(Path(self.out) / "dump_op.pt", {"kind": "op", "func": func._schema.name, "overload": func._overloadname,
                       "seq": s, "args": args, "kwargs": kwargs, "out": out})

    def _save(self, path, obj):
        import torch

        def cpu(x):
            if isinstance(x, torch.Tensor):
                return {"__tensor__": True, "data": x.detach().cpu().clone(), "stride": list(x.stride()),
                        "storage_offset": x.storage_offset(), "device": str(x.device)}
            if isinstance(x, (list, tuple)):
                return type(x)(cpu(y) for y in x)
            if isinstance(x, dict):
                return {k: cpu(v) for k, v in x.items()}
            return x
        mod = obj.pop("module", None)
        obj = cpu(obj)
        if mod is not None:
            # not the module object (hooks do not pickle): its type, tensors and the few scalars its
            # forward reads, enough for replay_module() to recompute it with torch alone
            obj["type"] = type(mod).__name__
            obj["state"] = {k: cpu(v) for k, v in mod.state_dict().items()}
            obj["eps"] = getattr(mod, "variance_epsilon", getattr(mod, "eps", None))
            if hasattr(mod, "scaling"):
                obj["scaling"] = dict(mod.scaling)
        torch.save(obj, path)


# ------------------------------------------------------------------ the model and the probes
def apply_env_presets(presets, out):
    applied = {}
    for p in presets:
        if p == "lt_log":
            # names as found in the installed libcublasLt (strings) and the cuBLAS docs section 3.1.3
            env = {"CUBLASLT_LOG_LEVEL": "5", "CUBLASLT_LOG_FILE": str(Path(out) / "cublaslt.%i.log")}
            os.environ.setdefault("CUBLAS_LOGINFO_DBG", "1")
            os.environ.setdefault("CUBLAS_LOGDEST_DBG", str(Path(out) / "cublas.log"))
            env.update(CUBLAS_LOGINFO_DBG="1", CUBLAS_LOGDEST_DBG=str(Path(out) / "cublas.log"))
        else:
            env = ENV_PRESETS.get(p)
        if env is not None:
            os.environ.update(env)
            applied[p] = env
    return applied


def apply_torch_presets(presets, applied):
    import torch
    m = torch.backends.cuda.matmul

    def setattr_checked(obj, name, val, key):
        if hasattr(obj, name):
            setattr(obj, name, val)
            applied[key] = f"{name}={val}"
        else:
            applied[key] = f"missing {name}"
    for p in presets:
        if p == "bf16rr_off":
            setattr_checked(m, "allow_bf16_reduced_precision_reduction", False, p)
        elif p == "bf16rr_on":
            setattr_checked(m, "allow_bf16_reduced_precision_reduction", True, p)
        elif p == "fp16rr_off":
            setattr_checked(m, "allow_fp16_reduced_precision_reduction", False, p)
        elif p == "tf32_off":
            setattr_checked(m, "allow_tf32", False, p)
        elif p == "tf32_on":
            setattr_checked(m, "allow_tf32", True, p)
        elif p == "matmul_highest":
            torch.set_float32_matmul_precision("highest")
            applied[p] = "set_float32_matmul_precision('highest')"
        elif p == "cudnn_bench":
            torch.backends.cudnn.benchmark = True
            applied[p] = "cudnn.benchmark=True"
        elif p == "cudnn_det":
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            applied[p] = "cudnn.deterministic=True, benchmark=False"
        elif p == "deterministic":
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True, warn_only=True)
            applied[p] = "use_deterministic_algorithms(True, warn_only=True) + CUBLAS_WORKSPACE_CONFIG"
        elif p == "deterministic_strict":
            # warn_only=False: the randomness notes (torch 2.15) say this disables CUDNN_ATTENTION in SDPA
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True)
            applied[p] = "use_deterministic_algorithms(True) + CUBLAS_WORKSPACE_CONFIG"
        elif p in ("blas_cublas", "blas_cublaslt"):
            if torch.cuda.is_available():
                torch.backends.cuda.preferred_blas_library(p.split("_")[1])
                applied[p] = f"preferred_blas_library({p.split('_')[1]!r}) -> {torch.backends.cuda.preferred_blas_library()}"
            else:
                applied[p] = "skipped on cpu"
    return applied


def note_model_presets(presets, applied):
    names = {"eager": "attn_implementation='eager'", "sdpa_math": "sdpa_kernel([SDPBackend.MATH])",
             "sdpa_flash": "sdpa_kernel([SDPBackend.FLASH_ATTENTION])", "sdpa_efficient": "sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION])",
             "sdpa_cudnn": "sdpa_kernel([SDPBackend.CUDNN_ATTENTION])"}
    for p in presets:
        if p in names:
            applied[p] = names[p]
    return applied


def sdpa_context(presets):
    import contextlib
    from torch.nn.attention import SDPBackend, sdpa_kernel
    names = {"sdpa_math": "MATH", "sdpa_flash": "FLASH_ATTENTION", "sdpa_efficient": "EFFICIENT_ATTENTION",
             "sdpa_cudnn": "CUDNN_ATTENTION"}
    for p in presets:
        if p in names:
            return sdpa_kernel([getattr(SDPBackend, names[p])])
    return contextlib.nullcontext()


def perturb_for_tests(model):
    """CPU tests only: XBISECT_TEST_PERTURB=<module name> adds 1e-2 to that module's output in this
    process, so the comparison and the op log can be checked to find a planted difference."""
    name = os.environ.get("XBISECT_TEST_PERTURB")
    if not name:
        return
    for n, m in model.named_modules():
        if n == name or n.endswith("." + name):
            rows = int(os.environ.get("XBISECT_TEST_PERTURB_MIN_ROWS", "0"))
            def hook(mod, args, out):
                if out.shape[0] < rows:
                    return out
                # outside the op log, so the planted change looks like a kernel's, not an extra op
                from torch.utils._python_dispatch import _disable_current_modes
                with _disable_current_modes():
                    return out + 1e-2
            m.register_forward_hook(hook)
            return
    raise SystemExit(f"XBISECT_TEST_PERTURB: no module {name}")


def load_model(a):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    dtype = getattr(torch, a.dtype)
    impl = "eager" if "eager" in a.set else "sdpa"
    tok = AutoTokenizer.from_pretrained(a.model)
    if a.tiny:
        cfg = AutoConfig.from_pretrained(a.model)
        cfg.update(dict(num_hidden_layers=2, hidden_size=64, intermediate_size=128, num_attention_heads=4,
                        num_key_value_heads=2, head_dim=16))
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(cfg, dtype=dtype, attn_implementation=impl)
    else:
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype, attn_implementation=impl)
    model = model.to(a.device).eval()
    perturb_for_tests(model)
    return model, tok


def probes_of(tok, per_category=8):
    from circuitreel.probes import capabilities
    out, by = [], {}
    for p in capabilities(tok):                     # exactly the preflight's selection
        if by.get(p.category, 0) < per_category:
            by[p.category] = by.get(p.category, 0) + 1
            out.append(p)
    return out


def groups_of(probes):
    """The recorder's grouping: key (prompt length, answer length, foil length), insertion order."""
    from collections import defaultdict
    g = defaultdict(list)
    for i, p in enumerate(probes):
        g[(len(p.ids), 1, 0)].append(i)
    return dict(g)


def wrap_lora(model, a):
    import peft
    return peft.get_peft_model(model, peft.LoraConfig(r=8, lora_alpha=8, target_modules=TARGETS.split(","))).to(a.device)


def put_adapter(model, step):
    from circuitreel.preflight import _put_adapter
    return _put_adapter(model, step)


# ------------------------------------------------------------------ the ladder (questions 1-3, 5, 6)
class Calls:
    """Every forward in a rung goes through ``fwd``: counts calls per rung, and switches the hasher
    on for the call being bisected."""

    def __init__(self, hasher=None, hash_rung=None, hash_call=None):
        self.rung, self.n, self.hasher = None, 0, hasher
        self.hash_rung, self.hash_call = hash_rung, hash_call
        self.log = []

    def start(self, rung):
        self.rung, self.n = rung, 0

    def fwd(self, model, ids, ctx):
        import torch
        k = self.n
        self.n += 1
        hashing = self.hasher is not None and self.rung == self.hash_rung and (self.hash_call is None or k == self.hash_call)
        with torch.no_grad(), ctx():
            if hashing:
                self.hasher.on = True
                with self.hasher.mode:
                    out = model(ids)
                self.hasher.on = False
            else:
                out = model(ids)
        logits = out.logits if hasattr(out, "logits") else out
        return logits, k


def run_rungs(a, model, tok, calls, saved, hashes, out):
    import torch
    probes = probes_of(tok, a.per_category)
    groups = groups_of(probes)
    dev = a.device
    ctx = lambda: sdpa_context(a.set)
    rungs = a.rungs.split(",")
    info = {"probes": len(probes), "groups": {f"L{k[0]}": len(v) for k, v in groups.items()}}

    def keep(rung, key, t, k):
        name = f"{rung}/{key}"
        # sha256 over the full logits; the kept tensor (for the largest |difference|) is the final
        # position only, the one the recorder reads, so 8+ processes' outputs stay small
        hashes[name] = {"sha": sha(t), "shape": list(t.shape), "call": k, "sha_last": sha(t[:, -1:, :])}
        saved[name] = t[:, -1:, :].detach().cpu().clone()   # clone: a saved view keeps its whole storage

    def batch(idxs):
        return torch.tensor([probes[i].ids for i in idxs], device=dev)

    if "a" in rungs:
        calls.start("a")
        lg, k = calls.fwd(model, batch([0]), ctx)
        keep("a", "p0", lg, k)
    if "b" in rungs:
        calls.start("b")
        for (L, _, _), idxs in groups.items():
            lg, k = calls.fwd(model, batch(idxs), ctx)
            keep("b", f"L{L}_B{len(idxs)}", lg, k)
    for r in range(1, a.repeat_b):          # the b batches again in the same process: per-call or per-process?
        calls.start(f"b{r}")
        for (L, _, _), idxs in groups.items():
            lg, k = calls.fwd(model, batch(idxs), ctx)
            keep(f"b{r}", f"L{L}_B{len(idxs)}", lg, k)
    if any(r in rungs for r in ("c", "crep", "d")):
        model = wrap_lora(model, a)
        hashes["adapter_sha256_step4"] = put_adapter(model, STEPS)
    if "c" in rungs:
        calls.start("c")
        lg, k = calls.fwd(model, batch([0]), ctx)
        keep("c", "p0", lg, k)
        for (L, _, _), idxs in groups.items():
            lg, k = calls.fwd(model, batch(idxs), ctx)
            keep("c", f"L{L}_B{len(idxs)}", lg, k)
    if "crep" in rungs:
        calls.start("crep")
        reps = a.ablation_batch + 2
        for (L, _, _), idxs in groups.items():
            lg, k = calls.fwd(model, batch(idxs).repeat(reps, 1), ctx)
            last = lg[:, -1:, :]                                            # the position the recorder reads
            hashes[f"crep/L{L}_B{len(idxs)}x{reps}"] = {"sha": sha(last), "shape": list(last.shape), "call": k}
            lf = last[:, 0, :].float()                                       # kept: per row max logit, logsumexp
            saved[f"crep/L{L}_B{len(idxs)}x{reps}"] = torch.stack([lf.max(dim=-1).values, torch.logsumexp(lf, dim=-1)], 1).cpu()
    if "d" in rungs:
        calls.start("d")
        from circuitreel.offline import _attach
        make, _, how = _attach(model, "peft")
        log = []

        def forward_fn(m, ids):
            # which pass is this: read the taps' armed state, as the recorder set it
            from circuitreel.tap import AttentionTap
            st = next((t._probe for t in m.modules() if isinstance(t, AttentionTap) and t._probe is not None), None)
            phase = ("none" if st is None else "intervention" if st.ablate_keep is not None else "means" if st.collect
                     else "patch_source" if st.capture_full else "baseline")
            lg, k = calls.fwd(m, ids, ctx)
            last = lg[:, -1:, :]
            log.append({"call": k, "phase": phase, "rows": ids.shape[0], "T": ids.shape[1], "sha_last": sha(last)})
            # kept for the largest |difference|: per row, the max logit and the logsumexp (float32, 2
            # numbers a row; whole-vocabulary rows of every call would be gigabytes)
            lf = last[:, 0, :].float()
            saved[f"d/call{k:03d}_{phase}_R{ids.shape[0]}_T{ids.shape[1]}"] = torch.stack(
                [lf.max(dim=-1).values, torch.logsumexp(lf, dim=-1)], dim=1).cpu()
            return lg
        rec = make([p.ids for p in probes], [p.target for p in probes], every=1, capture_initial=False, cost_budget=None,
                   total_steps=STEPS, decode=lambda i: tok.decode([i]), prompt_labels=[p.label for p in probes],
                   run_info={"name": "bisect"}, forward_fn=forward_fn, ablation_batch=a.ablation_batch)
        steps = [int(s) for s in a.d_steps.split(",")]
        for s in steps:
            hashes[f"adapter_sha256_step{s}"] = put_adapter(model, s)
            rec.after_step(s)
        rec.export(os.path.join(out, "d.run.json"))
        with open(os.path.join(out, "d_calls.json"), "w") as f:
            json.dump(log, f)
        for e in log:
            hashes[f"d/call{e['call']:03d}_{e['phase']}_R{e['rows']}_T{e['T']}"] = {"sha": e["sha_last"], "call": e["call"]}
        info["d_how"] = how
    return info


def cmd_ladder(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    applied = apply_env_presets(a.set, out)
    import torch
    applied = note_model_presets(a.set, apply_torch_presets(a.set, applied))
    if a.device is None:
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    env0 = env_record(applied)
    model, tok = load_model(a)
    hasher = None
    if a.hash_rung:
        hasher = Hasher(model, dump_op=a.dump_op, dump_module=a.dump_module, out=out)
    calls = Calls(hasher, a.hash_rung, a.hash_call)
    saved, hashes = {}, {}
    prof = None
    if a.profile:
        from torch.profiler import ProfilerActivity, profile
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
        prof = profile(activities=acts)
        prof.__enter__()
    # the LoRA wrap replaces modules; hooks registered before it still sit on the base modules, which
    # PEFT keeps (lora.Linear wraps them as base_layer), and the new lora modules are hooked below
    info = run_rungs(a, model, tok, calls, saved, hashes, out) if hasher is None else None
    if hasher is not None:
        # re-hook after the LoRA wrap so lora_A / lora_B and the PEFT wrappers are in the log too
        orig_wrap = globals()["wrap_lora"]

        def wrap_and_hook(m, a_):
            w = orig_wrap(m, a_)
            for h in hasher.handles:
                h.remove()
            hasher.handles.clear()
            for name, mod in w.named_modules():
                hasher.handles.append(mod.register_forward_pre_hook(hasher._pre(name), with_kwargs=True))
                hasher.handles.append(mod.register_forward_hook(hasher._post(name), with_kwargs=True))
            return w
        globals()["wrap_lora"] = wrap_and_hook
        info = run_rungs(a, model, tok, calls, saved, hashes, out)
        with open(out / "oplog.json", "w") as f:
            json.dump(hasher.log, f)
    if prof is not None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        prof.__exit__(None, None, None)
        from collections import Counter
        kern = Counter()
        cuda = torch.cuda.is_available()
        for e in prof.events():
            on_gpu = str(getattr(e, "device_type", "")).endswith("CUDA")
            if on_gpu or (not cuda and e.name.startswith("aten::")):     # CPU test runs: aten ops stand in
                kern[e.name] += 1
        with open(out / "kernels.json", "w") as f:
            json.dump(dict(sorted(kern.items())), f, indent=1)
    torch.save(saved, out / "tensors.pt")
    with open(out / "hashes.json", "w") as f:
        json.dump(hashes, f, indent=1)
    rec = {"env": env0, "info": info, "seconds": time.time() - t0, "args": vars(a)}
    if torch.cuda.is_available():
        rec["mem_get_info_end"] = list(torch.cuda.mem_get_info())
        rec["max_memory_allocated"] = torch.cuda.max_memory_allocated()
    with open(out / "env.json", "w") as f:
        json.dump(rec, f, indent=1, default=str)
    print(f"ladder done in {time.time() - t0:.0f}s: {len(hashes)} keys -> {out}")
    return 0


# ------------------------------------------------------------------ comparison (questions 1, 2)
RUNG_ORDER = ("a", "b", "c", "crep", "d")


def cmd_compare(a) -> int:
    import torch
    dirs = [Path(d) for d in a.dirs]
    hs = [json.load(open(d / "hashes.json")) for d in dirs]
    # tensors: the first process's in memory, the others one at a time (largest |diff| against the first)
    t0 = torch.load(dirs[0] / "tensors.pt") if (dirs[0] / "tensors.pt").exists() else {}
    md_of = {}
    for d in dirs[1:]:
        if not (d / "tensors.pt").exists():
            continue
        t = torch.load(d / "tensors.pt")
        for k, v in t.items():
            if k in t0:
                md_of[k] = max(md_of.get(k, 0.0), maxdiff(t0[k], v))
        del t
    keys = []
    for h in hs:
        keys += [k for k in h if k not in keys]
    rows, rung_state = [], {}
    for k in keys:
        vals = [(h.get(k) or {}).get("sha") if isinstance(h.get(k), dict) else h.get(k) for h in hs]
        distinct = sorted(set(v for v in vals if v is not None))
        groups = [distinct.index(v) if v is not None else None for v in vals]
        md = md_of.get(k)
        rung = k.split("/")[0] if "/" in k else "meta"
        rows.append({"key": k, "rung": rung, "distinct": len(distinct), "groups": groups, "max_abs_diff": md,
                     "present": sum(v is not None for v in vals)})
        if rung != "meta":
            s = rung_state.setdefault(rung, {"keys": 0, "differing": 0, "max_distinct": 1, "first_differing": None})
            s["keys"] += 1
            if len(distinct) > 1:
                s["differing"] += 1
                s["max_distinct"] = max(s["max_distinct"], len(distinct))
                s["first_differing"] = s["first_differing"] or k
    differ = [r for r in RUNG_ORDER if rung_state.get(r, {}).get("differing")]
    exact = [r for r in RUNG_ORDER if r in rung_state and not rung_state[r]["differing"]]
    # the per-process "answer": the tuple of group ids over every key of the lowest differing rung
    patterns = None
    if differ:
        low = differ[0]
        pat = [tuple(r["groups"][i] for r in rows if r["rung"] == low) for i in range(len(dirs))]
        uniq = sorted(set(pat))
        patterns = {"rung": low, "distinct_outputs": len(uniq), "process_to_output": [uniq.index(p) for p in pat]}
    res = {"processes": [str(d) for d in dirs], "rungs": rung_state, "lowest_differing": differ[0] if differ else None,
           "exact_rungs": exact, "highest_exact_below_lowest_differing":
               ([r for r in exact if not differ or RUNG_ORDER.index(r) < RUNG_ORDER.index(differ[0])] or [None])[-1],
           "per_process_output": patterns, "keys": rows}
    # rung d also left the recorder's own record: the preflight's comparison of the first against each other
    if all((d / "d.run.json").exists() for d in dirs) and len(dirs) > 1:
        from circuitreel.preflight import compare_records
        ra = json.load(open(dirs[0] / "d.run.json"))
        res["d_records"] = []
        for d in dirs[1:]:
            c = compare_records(ra, json.load(open(d / "d.run.json")))
            res["d_records"].append({"vs": str(d), "max_abs_difference": c["max_abs_difference"], "focus_equal": c["focus_equal"],
                                     "same_verdict_share": c["prompt_averaged"]["same_verdict_share"]})
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    for e in res.get("d_records", []):
        print(f"d record vs {e['vs']}: {e['max_abs_difference']} focus_equal={e['focus_equal']}")
    for r in RUNG_ORDER:
        if r in rung_state:
            s = rung_state[r]
            print(f"rung {r:5s}: {s['differing']}/{s['keys']} keys differ, at most {s['max_distinct']} distinct; first {s['first_differing']}")
    print(f"lowest differing rung: {res['lowest_differing']}; highest exact below it: {res['highest_exact_below_lowest_differing']}")
    if patterns:
        print(f"distinct whole-rung outputs over {len(dirs)} processes: {patterns['distinct_outputs']} {patterns['process_to_output']}")
    for r in rows:
        if r["distinct"] > 1:
            print(f"  {r['key']}: {r['distinct']} distinct {r['groups']} max|diff| {r['max_abs_diff']}")
            if not a.all:
                break
    return 0


def cmd_oplog(a) -> int:
    la, lb = (json.load(open(Path(d) / "oplog.json")) for d in (a.a, a.b))
    res = {"len": [len(la), len(lb)], "first_module": None, "first_op": None}
    n = min(len(la), len(lb))
    for i in range(n):
        x, y = la[i], lb[i]
        if (x["kind"], x["name"]) != (y["kind"], y["name"]):
            res["structure_diverges_at"] = {"seq": i, "a": x, "b": y}
            break
        if x["kind"] == "module_out" and res["first_module"] is None and [t["sha"] for t in x["tensors"]] != [t["sha"] for t in y["tensors"]]:
            res["first_module"] = {"seq": i, "name": x["name"], "type": x["type"], "a": x["tensors"], "b": y["tensors"]}
        if x["kind"] == "module_in" and res.get("first_module_input") is None and [t["sha"] for t in x["tensors"]] != [t["sha"] for t in y["tensors"]]:
            res["first_module_input"] = {"seq": i, "name": x["name"], "type": x["type"]}
        if x["kind"] == "op" and res["first_op"] is None and [t["sha"] for t in x["outs"]] != [t["sha"] for t in y["outs"]]:
            res["first_op"] = {"seq": i, "name": x["name"], "ins_equal": [t["sha"] for t in x["ins"]] == [t["sha"] for t in y["ins"]],
                               "ins": x["ins"], "ins_b": y["ins"], "outs_a": x["outs"], "outs_b": y["outs"]}
            # the module this op ran inside: the innermost module whose input was logged before it and output after
            stack = []
            for e in la[:i]:
                if e["kind"] == "module_in":
                    stack.append((e["name"], e["type"]))
                elif e["kind"] == "module_out" and stack and stack[-1][0] == e["name"]:
                    stack.pop()
            res["first_op"]["inside"] = stack[-3:]
        if res["first_module"] and res["first_op"]:
            break
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    fm, fo = res["first_module"], res["first_op"]
    print(f"oplog lengths {res['len']}")
    if "structure_diverges_at" in res:
        print(f"execution diverges at seq {res['structure_diverges_at']['seq']}")
    print("first differing module:", fm and f"seq {fm['seq']} {fm['name']} ({fm['type']})")
    print("first differing op:", fo and f"seq {fo['seq']} {fo['name']} inputs equal={fo['ins_equal']} inside {fo['inside']}")
    if fo:
        print("  inputs:", [(t["shape"], t["stride"], t["dtype"], t["ptr_mod_4096"]) for t in fo["ins"]])
        print("  inputs b ptr%4096:", [t["ptr_mod_4096"] for t in fo["ins_b"]])
    return 0


# ------------------------------------------------------------------ single module / single op (question 4)
def rebuild(x, device, variant):
    import torch
    if isinstance(x, dict) and x.get("__tensor__"):
        d = x["data"]
        if variant in ("fp16", "fp32") and d.is_floating_point():
            d = d.to(torch.float16 if variant == "fp16" else torch.float32)
        if variant == "contiguous" or device == "cpu":
            return d.to(device).contiguous()
        t = torch.empty_strided(tuple(d.shape), tuple(x["stride"]), dtype=d.dtype, device=device)
        t.copy_(d)
        return t
    if isinstance(x, (list, tuple)):
        return type(x)(rebuild(y, device, variant) for y in x)
    if isinstance(x, dict):
        return {k: rebuild(v, device, variant) for k, v in x.items()}
    if isinstance(x, str) and x.startswith("cuda") and device == "cpu":
        return "cpu"
    return x


def slice_rows(func_name, args, rows):
    """Keep the first ``rows`` rows of the activation: mat1 for addmm, mat1 for mm, dim 0 of every
    tensor sharing the first tensor's leading size otherwise."""
    import torch
    args = list(args)
    if func_name.endswith("addmm"):
        args[1] = args[1][:rows]
        if args[0].dim() == 2:
            args[0] = args[0][:rows]
        return args
    if func_name.endswith("::mm"):
        args[0] = args[0][:rows]
        return args
    lead = next(t.shape[0] for t in args if isinstance(t, torch.Tensor))
    return [t[:rows] if isinstance(t, torch.Tensor) and t.dim() and t.shape[0] == lead else t for t in args]


def replay_module(d, x, st):
    """The module's forward from its saved tensors, with torch alone: nn.Linear, PEFT's lora.Linear
    (base + lora_B(lora_A(x)) * scaling, lora_dropout 0) and an RMSNorm (Qwen3RMSNorm's formula)."""
    import torch
    import torch.nn.functional as F
    t = d["type"]
    if t == "Linear" and "base_layer.weight" in st:            # peft.tuners.lora.Linear
        out = F.linear(x, st["base_layer.weight"], st.get("base_layer.bias"))
        dtype = out.dtype                                       # peft casts the sum back to the base output's dtype
        for name, scale in d["scaling"].items():
            out = out + F.linear(F.linear(x.to(st[f"lora_A.{name}.weight"].dtype), st[f"lora_A.{name}.weight"]),
                                 st[f"lora_B.{name}.weight"]) * scale
        return out.to(dtype)
    if t == "Linear":
        return F.linear(x, st["weight"], st.get("bias"))
    if t.endswith("RMSNorm"):
        h = x.to(torch.float32)
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + d["eps"])
        return st["weight"] * h.to(x.dtype)
    raise SystemExit(f"replay_module: no torch-only recipe for {t}; replay its ops instead")


def cmd_replay(a) -> int:
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    applied = apply_env_presets(a.set, out)
    import torch
    applied = apply_torch_presets(a.set, applied)
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    d = torch.load(a.dump, weights_only=False)
    variant = a.variant
    with torch.no_grad(), sdpa_context(a.set):
        if d["kind"] == "module":
            args = rebuild(d["args"], dev, variant)
            st = {k: rebuild(v, dev, variant) for k, v in d["state"].items()}
            x = args[0]
            if variant.startswith("rows"):
                x = x[:int(variant[4:]) if variant[4:].isdigit() else a.rows]
            res = replay_module(d, x, st)
        else:
            fn = getattr(getattr(torch.ops.aten, d["func"].split("::")[1]), d["overload"] or "default")
            args = rebuild(d["args"], dev, "contiguous" if variant == "contiguous" else variant)
            kwargs = rebuild(d["kwargs"], dev, variant)
            if variant.startswith("rows"):
                rows = int(variant[4:]) if variant[4:].isdigit() else a.rows
                args = slice_rows(d["func"], args, rows)
            res = fn(*args, **kwargs)
            res = res[0] if isinstance(res, (tuple, list)) else res
    rec = {"variant": variant, "kind": d["kind"], "what": d.get("func") or d.get("name"), "sha": sha(res), "shape": list(res.shape),
           "env": env_record(applied), "seconds": time.time() - t0}
    if d["kind"] == "op" and variant == "as_captured" and isinstance(d.get("out"), dict):
        rec["equals_captured_output"] = sha(d["out"]["data"]) == rec["sha"]
    torch.save({"out": res.detach().cpu()}, out / "tensors.pt")
    with open(out / "hashes.json", "w") as f:
        json.dump({f"replay/{variant}": {"sha": rec["sha"]}}, f)
    with open(out / "replay.json", "w") as f:
        json.dump(rec, f, indent=1, default=str)
    print(json.dumps({k: rec[k] for k in ("variant", "what", "sha", "shape")}))
    return 0


def cmd_kernels(a) -> int:
    ka, kb = (json.load(open(Path(d) / "kernels.json")) for d in (a.a, a.b))
    only_a = {k: v for k, v in ka.items() if k not in kb}
    only_b = {k: v for k, v in kb.items() if k not in ka}
    counts = {k: [ka[k], kb[k]] for k in ka.keys() & kb.keys() if ka[k] != kb[k]}
    res = {"only_a": only_a, "only_b": only_b, "different_counts": counts, "n": [len(ka), len(kb)]}
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    print(f"kernels: {len(ka)} and {len(kb)} names; only in a {len(only_a)}, only in b {len(only_b)}, counts differ {len(counts)}")
    for k, v in list(only_a.items())[:20]:
        print(f"  only a ({v}x): {k[:200]}")
    for k, v in list(only_b.items())[:20]:
        print(f"  only b ({v}x): {k[:200]}")
    for k, v in list(counts.items())[:20]:
        print(f"  counts {v}: {k[:200]}")
    return 0


def cmd_envdiff(a) -> int:
    ea, eb = (json.load(open(Path(d) / "env.json"))["env"] for d in (a.a, a.b))

    def flat(d, p=""):
        for k, v in d.items():
            if isinstance(v, dict):
                yield from flat(v, f"{p}{k}.")
            else:
                yield f"{p}{k}", v
    fa, fb = dict(flat(ea)), dict(flat(eb))
    diff = {k: [fa.get(k), fb.get(k)] for k in sorted(fa.keys() | fb.keys()) if fa.get(k) != fb.get(k)}
    print(json.dumps(diff, indent=1, default=str))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ladder")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--tiny", action="store_true", help="random 2-layer Qwen3 with the real tokenizer (CPU tests)")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device", default=None)
    p.add_argument("--rungs", default="a,b,c,crep,d")
    p.add_argument("--d-steps", default="0,1,2,3,4")
    p.add_argument("--repeat-b", type=int, default=1, help="run rung b this many times in the process (keys b1/, b2/, ...)")
    p.add_argument("--per-category", type=int, default=8)
    p.add_argument("--ablation-batch", type=int, default=64, help="the peft loader's default in offline._attach")
    p.add_argument("--set", action="append", default=[], choices=PRESETS)
    p.add_argument("--hash-rung", default=None)
    p.add_argument("--hash-call", type=int, default=None)
    p.add_argument("--dump-op", type=int, default=None)
    p.add_argument("--dump-module", default=None)
    p.add_argument("--profile", action="store_true")
    p = sub.add_parser("compare")
    p.add_argument("dirs", nargs="+")
    p.add_argument("--json")
    p.add_argument("--all", action="store_true")
    for name in ("oplog", "kernels", "envdiff"):
        p = sub.add_parser(name)
        p.add_argument("a")
        p.add_argument("b")
        p.add_argument("--json")
    p = sub.add_parser("replay")
    p.add_argument("--dump", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--variant", default="as_captured")
    p.add_argument("--rows", type=int, default=1)
    p.add_argument("--device", default=None)
    p.add_argument("--set", action="append", default=[], choices=PRESETS)
    a = ap.parse_args(argv)
    return {"ladder": cmd_ladder, "compare": cmd_compare, "oplog": cmd_oplog, "replay": cmd_replay,
            "kernels": cmd_kernels, "envdiff": cmd_envdiff}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
