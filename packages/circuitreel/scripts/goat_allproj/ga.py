#!/usr/bin/env python
"""Part 1 (Goat-7B) 8-GPU runner for scripts/goat_allproj/PLAN.md (design approved at e192ded).

    python ga.py REPO OUT norm
    python ga.py REPO OUT worker --gpu I --n N
    python ga.py REPO OUT sets [--n N]
    python ga.py REPO OUT finish [--n N]

Everything runs in float32 (no bf16 autocast anywhere) on unmerged Llama-7B + Goat LoRA via AttachedAdapter.
With GA_SMOKE=1, a small random 4-layer Llama + rank-4 4-projection LoRA stands in for Goat-7B so sharded
(n=8) == unsharded (n=1) parity can be verified locally and on the rented node before Goat-7B loads.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import goat_lib as G  # noqa: E402
from circuitreel import attribution as A  # noqa: E402
from circuitreel.adaptermask import ATT, AttachedAdapter  # noqa: E402

BASE_ID = "huggyllama/llama-7b"
GOAT_ID = "tiedong/goat-lora-7b"
TOK_ID = "hf-internal-testing/llama-tokenizer"
BASE_REV = "4782ad278652c7c71b72204d462d6d01eaaf7549"
GOAT_REV = "c7deca9fb8d405b6188c698f611eb1e3055af7f3"
TOK_REV = "d02ad6cb9dd2c2296a6332199fa2fdca5938fef0"

BATCH = 64
EAP_BATCH = 32
EAP_M = 20
FAITH_SEED = 20261201
CTRL_SEED = 20261202
EXPECT_DEV = (0.656, 0.822, 0.816)  # base, goat, VF+PT last-token patch into base
REG_BUDGETS = (0.05, 0.10, 0.25)
CURVE_BUDGET = 0.025
WAIT_TIMEOUT = 3600

# The 8 iterative schedules (1 per GPU on 8x H200; all 8 sequentially on n=1)
ITER_SCHEDULES = [
    ("iter5x1_all", (0.01, 0.02, 0.03, 0.04, 0.05), "abs", "removal"),
    ("iter5x1_all_signed", (0.01, 0.02, 0.03, 0.04, 0.05), "signed", "removal"),
    ("iter5x5_all", (0.05, 0.10, 0.15, 0.20, 0.25), "abs", "removal"),
    ("iter5x5_all_signed", (0.05, 0.10, 0.15, 0.20, 0.25), "signed", "removal"),
    ("iter5x1_all_add", (0.01, 0.02, 0.03, 0.04, 0.05), "abs", "additive"),
    ("iter5x1_all_signed_add", (0.01, 0.02, 0.03, 0.04, 0.05), "signed", "additive"),
    ("iter5x5_all_add", (0.05, 0.10, 0.15, 0.20, 0.25), "abs", "additive"),
    ("iter5x5_all_signed_add", (0.05, 0.10, 0.15, 0.20, 0.25), "signed", "additive"),
]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("out")
    ap.add_argument("step", choices=["norm", "worker", "sets", "finish"])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--n", type=int, default=1)
    return ap.parse_args()


SMOKE = bool(os.environ.get("GA_SMOKE"))
DEV = "cuda" if torch.cuda.is_available() and not os.environ.get("GA_CPU") else "cpu"
if os.environ.get("GA_THREADS"):
    torch.set_num_threads(int(os.environ["GA_THREADS"]))


def log(step: str, gpu: int, *parts):
    tag = f"{step} {gpu}" if step == "worker" else step
    print(time.strftime("%H:%M:%S", time.gmtime()), f"[goat {tag}]", *parts, flush=True)


def put(out_dir: Path, name: str, obj) -> None:
    tmp = out_dir / f".{name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(obj, sort_keys=True))
    os.replace(tmp, out_dir / name)


def get(out_dir: Path, name: str):
    return json.loads((out_dir / name).read_text())


def stop(out_dir: Path, step: str, gpu: int, reason: str) -> None:
    (out_dir / "STOP").write_text(reason + "\n")
    log(step, gpu, "STOP:", reason)
    sys.exit(5)


def wait_for(out_dir: Path, step: str, gpu: int, name: str, seconds: int = WAIT_TIMEOUT) -> None:
    waited = 0
    while not (out_dir / name).exists():
        if (out_dir / "STOP").exists():
            log(step, gpu, "STOP file seen; exiting")
            sys.exit(5)
        time.sleep(1)
        waited += 1
        if waited > seconds:
            log(step, gpu, f"timeout waiting for {name}")
            sys.exit(7)


def hkey(h) -> str:
    return f"{int(h[0])}:{int(h[1])}"


def hparse(s: str):
    a, b = s.split(":")
    return (int(a), int(b))


def tpack(triples):
    return [[int(li), str(m), int(k)] for li, m, k in triples]


def tunpack(lst):
    return [(int(li), str(m), int(k)) for li, m, k in lst]


# ================================================================================================
# Data loading (exact removal_check split)
# ================================================================================================
def load_data(repo: Path):
    if SMOKE:
        # Tiny deterministic synthetic prompts/labels so GA_SMOKE=1 needs zero internet/HF downloads
        rng = random.Random(20261202)
        n_dev, n_held, seq_len, vocab = 24, 56, 12, 200
        dev_ids = torch.tensor([[rng.randint(5, vocab - 1) for _ in range(seq_len)] for _ in range(n_dev)], dtype=torch.long)
        dev_lab = torch.tensor([rng.randint(5, 25) for _ in range(n_dev)], dtype=torch.long)
        held_ids = torch.tensor([[rng.randint(5, vocab - 1) for _ in range(seq_len)] for _ in range(n_held)], dtype=torch.long)
        held_lab = torch.tensor([rng.randint(5, 25) for _ in range(n_held)], dtype=torch.long)
        held_ctx = [i // 7 for i in range(n_held)]
        held_objects = [list(range(5, 26)) for _ in range(n_held)]
        return {
            "dev_ids": dev_ids,
            "dev_lab": dev_lab,
            "held_ids": held_ids,
            "held_lab": held_lab,
            "held_ctx": held_ctx,
            "held_objects": held_objects,
            "dropped": 0,
            "tokens": seq_len,
            "vfpt": [(2, 0), (3, 1), (3, 2), (2, 1)],
            "cmap": [(0, 2), (1, 0), (1, 3), (2, 0), (2, 1), (3, 1), (3, 2)],
        }

    from transformers import LlamaTokenizer

    tok = LlamaTokenizer.from_pretrained(TOK_ID, revision=TOK_REV, padding_side="right")
    tok.pad_token_id = tok.eos_token_id
    all_rows = [json.loads(x) for x in open(repo / "data" / "dataset.jsonl", encoding="utf-8")]
    context = lambda r: r["sentence"].split(". ")[0]  # noqa: E731
    label_of = lambda r: r["sentence"].split(" ")[-1][:-1]  # noqa: E731
    prompt_of = lambda r: " ".join(r["sentence"].split(" ")[:-1])  # noqa: E731
    dev_rows = all_rows[:500]
    dev_ctx = {context(r) for r in dev_rows}
    held_all = all_rows[500:7000]
    held_rows = [r for r in held_all if context(r) not in dev_ctx]
    dropped = len(held_all) - len(held_rows)

    def encode(rows):
        enc = [tok.encode(label_of(r)) for r in rows]
        assert all(len(e) == 2 for e in enc), "a label is not one token"
        ids = [tok(prompt_of(r))["input_ids"] for r in rows]
        assert len({len(i) for i in ids}) == 1, "prompts are not of one length"
        return torch.tensor(ids, dtype=torch.long), torch.tensor([e[1] for e in enc], dtype=torch.long)

    dev_ids, dev_lab = encode(dev_rows)
    held_ids, held_lab = encode(held_rows)
    assert dev_ids.shape[1] == held_ids.shape[1] == 54, f"expected 54 tokens, got {dev_ids.shape[1]} / {held_ids.shape[1]}"

    objs = {}
    for r in all_rows:
        objs.setdefault(context(r), set()).add(tok.encode(label_of(r))[1])
    cid = {}
    held_ctx = [cid.setdefault(context(r), len(cid)) for r in held_rows]
    held_objects = [sorted(objs[context(r)]) for r in held_rows]

    circuit = json.load(open(repo / "experiment_1" / "results" / "circuits" / "goat_circuit.json"))
    groups = {}
    for grp, des in (("value_fetcher", "object_value"), ("pos_transmitter", "positional"), ("pos_detector", "positional")):
        line = open(repo / "experiment_2" / "results" / "DCM" / "goat_circuit" / grp / des / "0.01.txt").readlines()[0]
        groups[grp] = [tuple(map(int, h)) for h in json.loads(line.split(": ")[1])]
    groups["struct_reader"] = [tuple(map(int, h)) for h in circuit["struct_reader"]]
    cmap = sorted({h for g in groups.values() for h in g})
    vfpt = sorted(set(groups["value_fetcher"] + groups["pos_transmitter"]))

    return {
        "dev_ids": dev_ids,
        "dev_lab": dev_lab,
        "held_ids": held_ids,
        "held_lab": held_lab,
        "held_ctx": held_ctx,
        "held_objects": held_objects,
        "dropped": dropped,
        "tokens": int(dev_ids.shape[1]),
        "vfpt": vfpt,
        "cmap": cmap,
    }


# ================================================================================================
# Model loading (single float32 base + unmerged Goat LoRA via AttachedAdapter)
# ================================================================================================
def load_rig(out_dir: Path, step: str, gpu: int):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    if SMOKE:
        torch.manual_seed(1)
        base = LlamaForCausalLM(LlamaConfig(
            vocab_size=200, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64,
        )).to(DEV).eval()
        lcfg = LoraConfig(r=8, lora_alpha=8, target_modules=list(ATT), bias="none", task_type="CAUSAL_LM")
        pm = get_peft_model(base, lcfg).to(DEV).eval()
        g = torch.Generator().manual_seed(3)
        with torch.no_grad():
            for n, p in pm.named_parameters():
                if "lora_A" in n or "lora_B" in n:
                    p.copy_((0.08 * torch.randn(p.shape, generator=g)).to(p.device, p.dtype))
                p.requires_grad_(False)
        rig = AttachedAdapter(pm)
        on, off = A.on_off(pm)
        return rig, on, off, {"r": 8, "lora_alpha": 8, "target_modules": list(ATT), "scale": 1.0}

    from huggingface_hub import snapshot_download

    src = Path(snapshot_download(GOAT_ID, revision=GOAT_REV))
    clean = out_dir / f".goat_adapter_{step}_{gpu}"
    clean.mkdir(exist_ok=True)
    cfg = json.load(open(src / "adapter_config.json"))
    assert not cfg.get("fan_in_fan_out"), "adapter stores transposed weights"
    assert set(cfg["target_modules"]) == set(ATT), f"unexpected target_modules: {cfg['target_modules']}"
    keep = ("base_model_name_or_path", "bias", "fan_in_fan_out", "inference_mode", "lora_alpha",
            "lora_dropout", "modules_to_save", "peft_type", "r", "target_modules", "task_type")
    san = {k: cfg[k] for k in keep if k in cfg} | {"base_model_name_or_path": BASE_ID}
    (clean / "adapter_config.json").write_text(json.dumps(san))
    link = clean / "adapter_model.bin"
    if not link.exists():
        os.symlink(src / "adapter_model.bin", link)

    base = LlamaForCausalLM.from_pretrained(BASE_ID, revision=BASE_REV, torch_dtype=torch.float32).to(DEV)
    pm = PeftModel.from_pretrained(base, str(clean), torch_dtype=torch.float32).to(DEV).eval()
    for p in pm.parameters():
        p.requires_grad_(False)
    rig = AttachedAdapter(pm)
    on, off = A.on_off(pm)
    meta = {"r": cfg["r"], "lora_alpha": cfg["lora_alpha"], "target_modules": cfg["target_modules"],
            "scale": cfg["lora_alpha"] / cfg["r"], "base_rev": BASE_REV, "goat_rev": GOAT_REV}
    return rig, on, off, meta


# ================================================================================================
# Measurements: predictions + per-task M_held (0 extra passes), dev M, patches
# ================================================================================================
@torch.no_grad()
def predict_and_logprob(rig: AttachedAdapter, cond: dict, ids: torch.Tensor, lab: torch.Tensor, batch: int = BATCH):
    """Returns (preds: list[int], m_per_task: list[float]) in float32 in one forward pass."""
    preds, lps = [], []
    for i in range(0, ids.shape[0], batch):
        x = ids[i:i + batch].to(rig.device)
        y = lab[i:i + batch].to(rig.device)
        lg = rig.forward(cond, {"input_ids": x})[:, -1].float()
        preds.extend(lg.argmax(-1).cpu().tolist())
        lp = lg.gather(-1, y[:, None]).squeeze(-1) - lg.logsumexp(-1)
        lps.extend([float(v) for v in lp.cpu().tolist()])
    return preds, lps


def accuracy(preds, lab) -> float:
    return sum(int(p == int(y)) for p, y in zip(preds, lab)) / len(preds)


def make_m_backward(rig: AttachedAdapter, dev_ids: torch.Tensor, dev_lab: torch.Tensor, batch: int = BATCH):
    n_dev = dev_ids.shape[0]

    def fn():
        for i in range(0, n_dev, batch):
            x = dev_ids[i:i + batch].to(rig.device)
            y = dev_lab[i:i + batch].to(rig.device)
            lg = rig.model(input_ids=x).logits[:, -1].float()
            ((lg.gather(-1, y[:, None]).squeeze(-1) - lg.logsumexp(-1)).sum() / n_dev).backward()

    return fn


@torch.no_grad()
def last_token_vfpt_patch(rig: AttachedAdapter, vfpt_heads, dev_ids: torch.Tensor):
    """Exact cmap_check/removal_check VF+PT last-token output patch from Goat into Base (batches of 8)."""
    nh = rig.H
    by_layer = {}
    for li, h in vfpt_heads:
        by_layer.setdefault(int(li), []).append(int(h))
    out = []
    for i in range(0, dev_ids.shape[0], 8):
        x = dev_ids[i:i + 8].to(rig.device)
        cache = {}
        grab = [rig.oproj(li).register_forward_pre_hook(lambda m, a, li=li: cache.__setitem__(li, a[0].detach().clone()))
                for li in by_layer]
        try:
            rig.forward({}, {"input_ids": x})  # donor = Goat (adapter on)
        finally:
            for g in grab:
                g.remove()

        def edit(m, a, li):
            y = a[0].clone()
            b, t, _ = y.shape
            y4, src = y.view(b, t, nh, -1), cache[li].reshape(b, t, nh, -1)
            for h in by_layer[li]:
                y4[:, t - 1, h] = src[:, t - 1, h]
            return (y,)

        hooks = [rig.oproj(li).register_forward_pre_hook(lambda m, a, li=li: edit(m, a, li)) for li in by_layer]
        try:
            lg = rig.forward(rig.off(), {"input_ids": x})[:, -1].float()  # host = Base (adapter off)
            out.extend(lg.argmax(-1).cpu().tolist())
        finally:
            for h in hooks:
                h.remove()
    return out


@torch.no_grad()
def contribution_patch_attached(rig: AttachedAdapter, heads, dev_ids: torch.Tensor, dev_lab: torch.Tensor):
    """Like-for-like contribution-space single-head patch (W_o(B) a(B) replacing W_o(G) a(G)) on unmerged AttachedAdapter."""
    n_dev = dev_ids.shape[0]
    loss = {h: 0.0 for h in heads}
    if not heads:
        return loss
    layers = sorted({h[0] for h in heads})
    # Precompute W_o(B) and W_o(G) slice tensors per (li, h)
    wo_b, wo_g = {}, {}
    for li, h in heads:
        rows = rig.hs(h)
        op = rig.oproj(li)
        wb = op.base_layer.weight[:, rows].detach().float()
        A_m, B_m = rig._factors(li, "o_proj")
        dw = ((B_m @ A_m[:, rows]) * rig.scale[(li, "o_proj")]).to(wb.device, torch.float32)
        wo_b[(li, h)] = wb
        wo_g[(li, h)] = wb + dw

    for i in range(0, n_dev, BATCH):
        x = dev_ids[i:i + BATCH].to(rig.device)
        y = dev_lab[i:i + BATCH].to(rig.device)
        cache = {}
        grab = [rig.oproj(li).register_forward_pre_hook(lambda m, a, li=li: cache.__setitem__(li, a[0].detach().clone()))
                for li in layers]
        try:
            rig.forward(rig.off(), {"input_ids": x})
        finally:
            for g in grab:
                g.remove()
        lg_clean = rig.forward({}, {"input_ids": x})[:, -1].float()
        m_clean = lg_clean.gather(-1, y[:, None]).squeeze(-1) - lg_clean.logsumexp(-1)
        for li, h in heads:
            rows = rig.hs(h)
            wd, wh = wo_b[(li, h)], wo_g[(li, h)]

            def swap(m, a, out, li=li, rows=rows, wd=wd, wh=wh):
                return out + (cache[li][..., rows].float() @ wd.T - a[0][..., rows].float() @ wh.T).to(out.dtype)

            hk = rig.oproj(li).register_forward_hook(swap)
            try:
                lg_p = rig.forward({}, {"input_ids": x})[:, -1].float()
                m_p = lg_p.gather(-1, y[:, None]).squeeze(-1) - lg_p.logsumexp(-1)
                loss[(li, h)] += float((m_clean - m_p).sum()) / n_dev
            finally:
                hk.remove()
    return loss


def spearman(x, y) -> float:
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2.0
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0


# ================================================================================================
# STEP 0: norm
# ================================================================================================
def step_norm(repo: Path, out_dir: Path):
    import peft
    import transformers

    data = load_data(repo)
    rig, _, _, meta = load_rig(out_dir, "norm", 0)
    hnorm, total_h = G.head_norms_4proj(rig)
    svd_info = G.compute_svd_all(rig)
    assert abs(total_h - svd_info["total"]) / total_h <= 1e-9, "head total != svd total"

    p_c = sum(hnorm[h] for h in data["cmap"]) / total_h
    max_t = max(svd_info["triples"], key=lambda t: svd_info["sig2"][(t[0], t[1])][t[2]])
    res = {
        "model": "goat",
        "smoke": SMOKE,
        "adapter": meta,
        "layout": {"layers": len(rig.layers), "heads": rig.H, "kv_heads": rig.KV, "head_dim": rig.hd},
        "total": total_h,
        "share_in_heads": 1.0,
        "outside_norm": 0.0,
        "g_norm": True,
        "by_proj": svd_info["by_proj"],
        "by_layer": svd_info["by_layer"],
        "share_lower_half": svd_info["share_lower_half"],
        "p_c": p_c,
        "p_star": p_c,
        "cmap_heads": [list(h) for h in data["cmap"]],
        "vfpt_heads": [list(h) for h in data["vfpt"]],
        "max_single_triple": {"triple": list(max_t), "share": svd_info["sig2"][(max_t[0], max_t[1])][max_t[2]] / total_h},
        "n_triples": len(svd_info["triples"]),
        "dev_tasks": int(data["dev_ids"].shape[0]),
        "held_tasks": int(data["held_ids"].shape[0]),
        "held_contexts": int(len(set(data["held_ctx"]))),
        "dropped_held_out_tasks": data["dropped"],
        "tokens": data["tokens"],
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "gpu": torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu",
            "cudnn": torch.backends.cudnn.version() if DEV == "cuda" else None,
        },
        "norm_heads": {hkey(h): v for h, v in hnorm.items()},
        "sig2": {f"{li}.{m}": v for (li, m), v in svd_info["sig2"].items()},
    }
    put(out_dir, "norms.json", res)
    log("norm", 0, f"G-norm PASS: total={total_h:.2f}, p_c={p_c:.4f}, lower_half={res['share_lower_half']:.4f}, "
        f"max_triple={res['max_single_triple']['share']:.5f}, n_triples={res['n_triples']}, dropped={data['dropped']}")


# ================================================================================================
# WORKER: Parity -> Step 1 (EAP-IG, 100-head faith, grads, 8 parallel iter schedules) -> Step 2
# ================================================================================================
def build_cond_host_v(rig: AttachedAdapter, svd: dict, all_triples, spec: dict, direction: str) -> dict:
    if spec["kind"] == "svd":
        triples = tunpack(spec["triples"])
        return G.svd_mask_removal(rig, svd, all_triples, triples) if direction == "removal" else G.svd_mask_transplant(rig, svd, triples)
    if spec["kind"] == "head":
        heads = [tuple(map(int, h)) for h in spec["heads"]]
        return G.head_mask_removal(rig, heads) if direction == "removal" else G.head_mask_transplant(rig, heads)
    raise ValueError(f"unknown spec kind: {spec['kind']}")


def step_worker(repo: Path, out_dir: Path, gpu: int, ng: int):
    t0 = time.time()
    data = load_data(repo)
    dev_ids, dev_lab = data["dev_ids"], data["dev_lab"]
    held_ids, held_lab = data["held_ids"], data["held_lab"]
    n_dev = dev_ids.shape[0]
    last_pos = dev_ids.shape[1] - 1

    rig, on, off, _ = load_rig(out_dir, "worker", gpu)
    svd_info = G.compute_svd_all(rig)
    svd, sig2, total, all_triples = svd_info["svd"], svd_info["sig2"], svd_info["total"], svd_info["triples"]
    hnorm, _ = G.head_norms_4proj(rig)
    heads = G.all_heads(rig)
    log("worker", gpu, f"loaded on {torch.cuda.get_device_name(0) if DEV == 'cuda' else 'cpu'} in {time.time() - t0:.1f}s")

    wait_for(out_dir, "worker", gpu, "norms.json")
    norms = get(out_dir, "norms.json")
    assert abs(norms["total"] - total) / total <= 1e-9, "worker total norm mismatch vs norms.json"

    # ---- Parity on held-out
    b_preds, b_lp = predict_and_logprob(rig, rig.off(), held_ids, held_lab)
    g_preds, g_lp = predict_and_logprob(rig, {}, held_ids, held_lab)
    par = {
        "gpu": torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu",
        "base": b_preds,
        "base_m_held": b_lp,
        "tuned": g_preds,
        "tuned_m_held": g_lp,
    }
    if gpu < min(2, ng):
        low_keys = G.fill_heads(sorted(heads), hnorm, total, 0.25)[0]["keys"]
        hv = G.head_mask_transplant(rig, low_keys)
        with G.verified_use(rig, hv):
            par["transplant_lower_0.25"], _ = predict_and_logprob(rig, {}, held_ids, held_lab)
    put(out_dir, f"parity-{gpu}.json", par)
    log("worker", gpu, f"parity done: base={accuracy(b_preds, held_lab):.4f}, goat={accuracy(g_preds, held_lab):.4f}")

    # ---- Step 1a: Sharded EAP-IG (m=20, float32) over dev batches
    t1 = time.time()
    nl, nh = len(rig.layers), rig.H
    eap_sum = torch.zeros(nl, nh, dtype=torch.float64)
    cut_weighted, cut_max, off_sum, n_mine = 0.0, 0.0, 0.0, 0
    dev_batches = list(range(0, n_dev, EAP_BATCH))
    for bi, start in enumerate(dev_batches):
        if bi % ng != gpu:
            continue
        ids_b, lab_b = dev_ids[start:start + EAP_BATCH], dev_lab[start:start + EAP_BATCH]
        last_b = torch.full((ids_b.shape[0],), last_pos, dtype=torch.long)
        r = A.eap_ig(on, off, ids_b, last_b, lab_b, m=EAP_M)
        eap_sum += r["out_head"].double().sum(0).cpu()
        bs = ids_b.shape[0]
        ce = float(r["cut_error"])
        cut_weighted += ce * bs
        cut_max = max(cut_max, ce)
        _, mb = predict_and_logprob(rig, rig.off(), ids_b, lab_b, batch=bs)
        off_sum += float((torch.tensor(mb, dtype=torch.float64) - r["donor_final"].double().cpu()).abs().sum())
        n_mine += bs
        log("worker", gpu, f"EAP-IG batch {bi + 1}/{len(dev_batches)} done (cut={ce:.5f})")

    # ---- Step 1b: Sharded 100-head faithfulness (output_patch + contribution_patch)
    hundred = random.Random(FAITH_SEED).sample(heads, min(100, len(heads)))
    mine_h = [h for idx, h in enumerate(hundred) if idx % ng == gpu]
    patch_loss = {h: 0.0 for h in mine_h}
    if mine_h:
        for i in range(0, n_dev, BATCH):
            ids_b, lab_b = dev_ids[i:i + BATCH], dev_lab[i:i + BATCH]
            last_b = torch.full((ids_b.shape[0],), last_pos, dtype=torch.long)
            eff = A.output_patch(on, off, ids_b, last_b, lab_b, [[h] for h in mine_h])["effect"]
            for j, h in enumerate(mine_h):
                patch_loss[h] += -float(eff[:, j].sum()) / n_dev
        log("worker", gpu, f"output_patch on {len(mine_h)} faith heads done")
    cp_loss = contribution_patch_attached(rig, mine_h, dev_ids, dev_lab)
    if mine_h:
        log("worker", gpu, f"contribution_patch on {len(mine_h)} faith heads done")

    put(out_dir, f"eap-{gpu}.json", {
        "n_tasks": n_mine,
        "out_head_sum": eap_sum.tolist(),
        "cut_weighted": cut_weighted,
        "cut_max": cut_max,
        "off_sum": off_sum,
        "hundred": [list(h) for h in hundred],
        "patch": {hkey(h): v for h, v in patch_loss.items()},
        "contribution_patch": {hkey(h): v for h, v in cp_loss.items()},
        "seconds": round(time.time() - t1, 1),
    })

    # ---- Step 1c: Dev gates, machinery, initial gradients (parallel on GPUs 0, 1, 2)
    m_bwd = make_m_backward(rig, dev_ids, dev_lab)

    def eval_dev_m_and_acc():
        pr, lps = predict_and_logprob(rig, {}, dev_ids, dev_lab)
        return sum(lps) / len(lps), accuracy(pr, dev_lab)

    if gpu == 0:
        t_dev = time.time()
        pb, lpb = predict_and_logprob(rig, rig.off(), dev_ids, dev_lab)
        pg, lpg = predict_and_logprob(rig, {}, dev_ids, dev_lab)
        pp = last_token_vfpt_patch(rig, data["vfpt"], dev_ids)
        ab, ag, ap = accuracy(pb, dev_lab), accuracy(pg, dev_lab), accuracy(pp, dev_lab)
        eb, eg, ep = EXPECT_DEV
        g_setup = SMOKE or (abs(ab - eb) <= 0.01 and abs(ag - eg) <= 0.01 and abs(ap - ep) <= 0.02)

        # Machinery checks
        ids0 = dev_ids[:1].to(rig.device)
        with torch.no_grad():
            lg_off = rig.forward(rig.off(), {"input_ids": ids0}).float().cpu()
            lg_zero_att = rig.forward(rig.base_weights(modules=ATT), {"input_ids": ids0}).float().cpu()
            lg_on = rig.forward({}, {"input_ids": ids0}).float().cpu()
            hv_full = G.build_svd_host_v(rig, svd, all_triples)
            lg_full_svd = rig.forward({"host_v": hv_full}, {"input_ids": ids0}).float().cpu()
            hv_zero_heads = G.head_mask_removal(rig, heads)
            lg_zero_heads = rig.forward({"host_v": hv_zero_heads}, {"input_ids": ids0}).float().cpu()
            # Hook logits equivalence check vs build_svd_host_v on a 5% subset
            sub5 = all_triples[:max(1, len(all_triples) // 20)]
            hv_sub5 = G.svd_mask_transplant(rig, svd, sub5)
            lg_sub5 = rig.forward({"host_v": hv_sub5}, {"input_ids": ids0}).float().cpu()
            # Same via g-hook
            g_tmp = {k: torch.zeros(v[1].numel(), device=rig.device, dtype=rig.P[(k[0], k[1], "A")].dtype) for k, v in svd.items()}
            for li, m, k in sub5:
                g_tmp[(li, m)][k] = 1.0
            hks = [G._mod_of(rig, li, m).lora_A[rig.name].register_forward_hook(
                lambda m_, i_, o_, k=(li, m): o_ * g_tmp[k].to(o_.dtype)) for (li, m) in svd]
            try:
                lg_hook_sub5 = rig.forward({"host_v": hv_full}, {"input_ids": ids0}).float().cpu()
            finally:
                for h in hks:
                    h.remove()

        all_rem_base = float((lg_off - lg_zero_att).abs().max())
        all_heads_base = float((lg_off - lg_zero_heads).abs().max())
        full_svd_gap = float((lg_on - lg_full_svd).abs().max())
        hook_gap = float((lg_sub5 - lg_hook_sub5).abs().max())
        adapter_changes = float((lg_off - lg_on).abs().max())
        machinery = {
            "all_removed_is_the_base": all_rem_base,
            "all_heads_4proj_removed_is_base": all_heads_base,
            "full_svd_recon_max_logit_diff": full_svd_gap,
            "hook_vs_mask_max_logit_diff": hook_gap,
            "adapter_changes_logits": adapter_changes,
            "ok": (all_rem_base == 0.0 and all_heads_base == 0.0 and full_svd_gap < 1e-3 and hook_gap < 1e-3 and adapter_changes > 0.0),
        }

        # Initial SVD grad at Goat (g = 1) + FD sign check
        gs_goat = G.svd_scores(rig, svd, m_bwd, active_triples=None)
        best_t = max(all_triples, key=lambda t: abs(float(gs_goat[(t[0], t[1])][t[2]])))
        li_b, m_b, k_b = best_t
        g_val = float(gs_goat[(li_b, m_b)][k_b])
        eps = 0.05
        m0 = sum(lpg) / len(lpg)
        u_b, sv_b, vh_b = svd[(li_b, m_b)]
        sv_eps = sv_b.clone()
        sv_eps[k_b] *= (1.0 - eps)
        a0, b0 = rig.P[(li_b, m_b, "A")].data, rig.P[(li_b, m_b, "B")].data
        hv_eps = {(li_b, m_b, "B"): (u_b * (sv_eps / rig.scale[(li_b, m_b)])).to(b0.dtype), (li_b, m_b, "A"): vh_b.to(a0.dtype)}
        with G.verified_use(rig, hv_eps):
            _, lpe = predict_and_logprob(rig, {}, dev_ids, dev_lab)
        fd_goat = (sum(lpe) / len(lpe)) - m0
        pred_goat = -eps * g_val
        fd_goat_ok = (fd_goat * pred_goat) > 0.0

        torch.save(gs_goat, out_dir / ".grad_goat.tmp")
        os.replace(out_dir / ".grad_goat.tmp", out_dir / "grad_goat.pt")
        put(out_dir, "dev.json", {
            "dev": {"base": pb, "tuned": pg, "vfpt_patch": pp, "acc_base": ab, "acc_tuned": ag, "acc_vfpt_patch": ap,
                    "m_base": sum(lpb) / len(lpb), "m_tuned": m0},
            "g_setup": g_setup,
            "machinery": machinery,
            "fd_sign_goat": {"triple": list(best_t), "grad": g_val, "eps": eps, "fd_delta": fd_goat, "pred_delta": pred_goat, "ok": fd_goat_ok},
            "seconds": round(time.time() - t_dev, 1),
        })
        log("worker", gpu, f"dev done ({time.time() - t_dev:.1f}s): G-setup={g_setup}, machinery={machinery['ok']}, fd_goat={fd_goat_ok}")

    if gpu == (1 % ng):
        t_b = time.time()
        gs_base = G.svd_scores(rig, svd, m_bwd, active_triples=())
        best_t = max(all_triples, key=lambda t: abs(float(gs_base[(t[0], t[1])][t[2]])))
        li_b, m_b, k_b = best_t
        g_val = float(gs_base[(li_b, m_b)][k_b])
        eps = 0.05
        _, lpb0 = predict_and_logprob(rig, rig.off(), dev_ids, dev_lab)
        m0 = sum(lpb0) / len(lpb0)
        u_b, sv_b, vh_b = svd[(li_b, m_b)]
        hv_eps = G.build_svd_host_v(rig, svd, ())
        keep_eps = torch.zeros_like(sv_b)
        keep_eps[k_b] = eps
        a0, b0 = rig.P[(li_b, m_b, "A")].data, rig.P[(li_b, m_b, "B")].data
        hv_eps[(li_b, m_b, "B")] = (u_b * (sv_b * keep_eps / rig.scale[(li_b, m_b)])).to(b0.dtype)
        with G.verified_use(rig, hv_eps):
            _, lpe = predict_and_logprob(rig, {}, dev_ids, dev_lab)
        fd_base = (sum(lpe) / len(lpe)) - m0
        pred_base = eps * g_val
        fd_base_ok = (fd_base * pred_base) > 0.0
        torch.save(gs_base, out_dir / ".grad_base.tmp")
        os.replace(out_dir / ".grad_base.tmp", out_dir / "grad_base.pt")
        put(out_dir, "fd_base.json", {"triple": list(best_t), "grad": g_val, "eps": eps, "fd_delta": fd_base, "pred_delta": pred_base, "ok": fd_base_ok})
        log("worker", gpu, f"grad_base done ({time.time() - t_b:.1f}s): fd_base={fd_base_ok}")

    if gpu == (2 % ng):
        t_h = time.time()
        gh_s, gh_u = G.head_grad_scores(rig, m_bwd)
        put(out_dir, "grad_head.json", {
            "signed": {hkey(h): v for h, v in gh_s.items()},
            "absgrad": {hkey(h): v for h, v in gh_u.items()},
            "seconds": round(time.time() - t_h, 1),
        })
        log("worker", gpu, f"grad_head done ({time.time() - t_h:.1f}s)")

    # Wait for initial grads, then run assigned iterative schedules (1 per GPU on 8x H200!)
    wait_for(out_dir, "worker", gpu, "grad_goat.pt")
    wait_for(out_dir, "worker", gpu, "grad_base.pt")
    gs_goat = torch.load(out_dir / "grad_goat.pt", map_location="cpu", weights_only=False)
    gs_base = torch.load(out_dir / "grad_base.pt", map_location="cpu", weights_only=False)

    iter_out = {}
    for s_idx, (sname, targets, mode, scheme) in enumerate(ITER_SCHEDULES):
        if s_idx % ng != gpu:
            continue
        ts = time.time()
        r1_gs = gs_goat if scheme == "removal" else gs_base
        try:
            sched = G.run_iterative_schedule(
                rig, svd, sig2, total, all_triples, targets, mode, scheme,
                r1_gs=r1_gs, backward_fn=m_bwd, eval_dev_fn=eval_dev_m_and_acc, strict_tol=not SMOKE,
            )
        except RuntimeError as exc:
            stop(out_dir, "worker", gpu, f"iterative schedule failed: {exc}")
        iter_out[sname] = {
            "mode": mode,
            "scheme": scheme,
            "targets": sched["targets"],
            "rounds": sched["rounds"],
            "snapshots": {f"{p:.4f}": tpack(ts_) for p, ts_ in sched["snapshots"].items()},
            "seconds": round(time.time() - ts, 1),
        }
        log("worker", gpu, f"schedule {sname} done in {iter_out[sname]['seconds']}s "
            f"(final share={sched['rounds'][-1]['share']:.4f}, dev_acc={sched['rounds'][-1]['dev_acc']:.4f})")
    put(out_dir, f"iter-{gpu}.json", iter_out)
    (out_dir / f"stage1-{gpu}.done").write_text(f"{time.time() - t0:.1f}\n")
    log("worker", gpu, "step 1 complete")

    # ---- Step 2: Held-out conditions
    wait_for(out_dir, "worker", gpu, "sets.sha256")
    sets_obj = get(out_dir, "sets.json")
    digest = hashlib.sha256((out_dir / "sets.json").read_bytes()).hexdigest()
    assert digest == (out_dir / "sets.sha256").read_text().strip(), "sets.sha256 mismatch"
    all_conds = sets_obj["conditions"]
    my_conds = [c for idx, c in enumerate(all_conds) if idx % ng == gpu]
    preds_out, mheld_out = {}, {}
    t2 = time.time()
    for ci, c in enumerate(my_conds, 1):
        tc = time.time()
        sp = sets_obj["sets"][c["set_name"]]
        hv = build_cond_host_v(rig, svd, all_triples, sp, c["direction"])
        acc_chk = rig.accounting(hv)
        books_off = abs(acc_chk["removed_norm_sq"] + acc_chk["kept_norm_sq"] - acc_chk["total_norm_sq"]) / acc_chk["total_norm_sq"]
        want_rem = sp["share"] if c["direction"] == "removal" else (1.0 - sp["share"])
        rf_off = abs(acc_chk["removed_fraction"] - want_rem)
        if not SMOKE and (books_off > 1e-6 or rf_off > 1e-5):
            stop(out_dir, "worker", gpu, f"accounting failed on {c['name']}: books={books_off:.2e}, rf_off={rf_off:.2e}")
        with G.verified_use(rig, hv):
            pr, lp = predict_and_logprob(rig, {}, held_ids, held_lab)
        preds_out[c["name"]] = pr
        mheld_out[c["name"]] = [round(v, 5) for v in lp]
        log("worker", gpu, f"cond {ci}/{len(my_conds)} {c['name']} acc={accuracy(pr, held_lab):.4f} "
            f"m_held={sum(lp) / len(lp):.4f} ({time.time() - tc:.1f}s)")

    # Final restoration sanity check on batch 0
    pb0, _ = predict_and_logprob(rig, rig.off(), held_ids[:BATCH], held_lab[:BATCH])
    pg0, _ = predict_and_logprob(rig, {}, held_ids[:BATCH], held_lab[:BATCH])
    assert pb0 == par["base"][:BATCH] and pg0 == par["tuned"][:BATCH], "base/goat predictions drifted after Step 2"
    put(out_dir, f"cond-{gpu}.json", {
        "sets_sha256": digest,
        "predictions": preds_out,
        "m_held": mheld_out,
        "seconds": round(time.time() - t2, 1),
    })
    (out_dir / f"cond-{gpu}.done").write_text(f"{time.time() - t0:.1f}\n")
    log("worker", gpu, f"step 2 complete ({len(my_conds)} conditions in {time.time() - t2:.1f}s)")


# ================================================================================================
# SETS (CPU): gates, sign checks, 97 unique sets, 194 priority-ordered conditions
# ================================================================================================
def step_sets(repo: Path, out_dir: Path, ng: int):
    data = load_data(repo)
    held_lab = data["held_lab"]
    norms = get(out_dir, "norms.json")
    dev = get(out_dir, "dev.json")
    fd_base = get(out_dir, "fd_base.json")
    gh_raw = get(out_dir, "grad_head.json")
    gs_goat = torch.load(out_dir / "grad_goat.pt", map_location="cpu", weights_only=False)
    gs_base = torch.load(out_dir / "grad_base.pt", map_location="cpu", weights_only=False)

    nl, nh = norms["layout"]["layers"], norms["layout"]["heads"]
    half_layer = nl // 2
    heads = [(li, h) for li in range(nl) for h in range(nh)]
    hnorm = {hparse(k): float(v) for k, v in norms["norm_heads"].items()}
    sig2 = {(int(k.split(".")[0]), k.split(".")[1]): [float(x) for x in v] for k, v in norms["sig2"].items()}
    total = float(norms["total"])
    all_triples = [
        (li, m, k)
        for (li, m) in sorted(sig2, key=lambda x: (x[0], G.PROJ_ORDER[x[1]]))
        for k in range(len(sig2[(li, m)]))
    ]

    # ---- Parity & G-gain
    pars = [get(out_dir, f"parity-{g}.json") for g in range(ng)]
    same_unedited = all(p["base"] == pars[0]["base"] and p["tuned"] == pars[0]["tuned"] for p in pars)
    ed = [p["transplant_lower_0.25"] for p in pars if "transplant_lower_0.25" in p]
    same_edited = all(x == ed[0] for x in ed)
    one_gpu = len({p["gpu"] for p in pars}) == 1
    acc_b = accuracy(pars[0]["base"], held_lab)
    acc_g = accuracy(pars[0]["tuned"], held_lab)
    gain = acc_g - acc_b
    g_gain = SMOKE or (gain >= 0.10)

    # ---- Merge sharded EAP-IG + 100-head faith
    eap_sum = torch.zeros(nl, nh, dtype=torch.float64)
    cut_w, cut_max, off_s, n_tot = 0.0, 0.0, 0.0, 0
    patch_loss, cp_loss, hundred = {}, {}, None
    for g in range(ng):
        eg = get(out_dir, f"eap-{g}.json")
        eap_sum += torch.tensor(eg["out_head_sum"], dtype=torch.float64)
        cut_w += eg["cut_weighted"]
        cut_max = max(cut_max, eg["cut_max"])
        off_s += eg["off_sum"]
        n_tot += eg["n_tasks"]
        hundred = [tuple(map(int, h)) for h in eg["hundred"]]
        patch_loss.update({hparse(k): float(v) for k, v in eg["patch"].items()})
        cp_loss.update({hparse(k): float(v) for k, v in eg["contribution_patch"].items()})
    assert n_tot == norms["dev_tasks"], f"EAP-IG tasks mismatch: {n_tot} vs {norms['dev_tasks']}"
    assert len(patch_loss) == len(hundred) and len(cp_loss) == len(hundred)
    eap_out_head = eap_sum / n_tot
    eap_scores = {(li, h): -float(eap_out_head[li, h]) for li, h in heads}

    # Sign checks on 100 random faithfulness heads
    patch_ord_100 = sorted(hundred, key=lambda h: (-patch_loss[h], h[0], h[1]))
    eap_ord_100 = sorted(hundred, key=lambda h: (-eap_scores[h], h[0], h[1]))
    t10 = max(1, len(hundred) // 10)
    top10_m = sum(patch_loss[h] for h in eap_ord_100[:t10]) / t10
    bot10_m = sum(patch_loss[h] for h in eap_ord_100[-t10:]) / t10
    sign_checks = {
        "fd_goat_ok": dev["fd_sign_goat"]["ok"],
        "fd_base_ok": fd_base["ok"],
        "patch_first": patch_loss[patch_ord_100[0]],
        "patch_first_gt_0": patch_loss[patch_ord_100[0]] > 0.0,
        "eap_top10_mean_patch": top10_m,
        "eap_bot10_mean_patch": bot10_m,
        "eap_top_gt_bot": top10_m > bot10_m,
    }
    faith_in = spearman([eap_scores[h] for h in hundred], [patch_loss[h] for h in hundred])
    faith_cp = spearman([eap_scores[h] for h in hundred], [cp_loss[h] for h in hundred])
    g_faith = {"hundred": faith_in, "hundred_contribution_space": faith_cp, "unfaithful": faith_in < 0.70}
    g_cut = {"cut_error": cut_w / n_tot, "max": cut_max, "abs_m_base_minus_donor_final": off_s / n_tot, "cut": (cut_w / n_tot) >= 0.02}

    # Optional cross-check vs removal_check (Note 3 + G-eap-parity; diagnostic only, never a stop)
    rc_dir = HERE.parent / "removal_check" / "results" / "part_a" / "goat"
    rc_parity = {}
    if not SMOKE and (rc_dir / "scores.json").exists():
        rc_sc = json.load(open(rc_dir / "scores.json"))
        rc_eap = {hparse(k.split(":", 1)[1]): float(v) for k, v in rc_sc["eap"].items()}
        rc_parity["eap_spearman_vs_removal_check"] = spearman([eap_scores[h] for h in heads], [rc_eap[h] for h in heads])
        rc_parity["eap_max_abs_diff"] = max(abs(eap_scores[h] - rc_eap[h]) for h in heads)
    if not SMOKE and (rc_dir / "result.json.gz").exists():
        rc_res = json.load(gzip.open(rc_dir / "result.json.gz", "rt"))
        rc_parity["held_base_token_diffs_vs_rc"] = sum(a != b for a, b in zip(pars[0]["base"], rc_res["base"]))
        rc_parity["held_goat_token_diffs_vs_rc"] = sum(a != b for a, b in zip(pars[0]["tuned"], rc_res["tuned"]))
        rc_parity["dev_goat_token_diffs_vs_rc"] = sum(a != b for a, b in zip(dev["dev"]["tuned"], rc_res["dev"]["dev"]["tuned"]))

    gates = {
        "g_norm": norms["g_norm"],
        "g_setup": dev["g_setup"],
        "g_gain": g_gain,
        "held": {"acc_base": acc_b, "acc_tuned": acc_g, "gain": gain},
        "parity": {"unedited_identical": same_unedited, "edited_identical": same_edited, "one_gpu_model": one_gpu, "gpus": sorted({p["gpu"] for p in pars})},
        "machinery": dev["machinery"],
        "sign": sign_checks,
        "g_faith": g_faith,
        "g_cut": g_cut,
        "rc_parity": rc_parity,
    }
    put(out_dir, "gates.json", gates)

    bad = [
        name for name, ok in (
            ("G-norm", norms["g_norm"]),
            ("G-setup", dev["g_setup"]),
            ("G-gain", g_gain),
            ("parity_unedited", same_unedited),
            ("parity_edited", same_edited),
            ("one_gpu_model", one_gpu or SMOKE),
            ("machinery", dev["machinery"]["ok"]),
            ("fd_goat_sign", sign_checks["fd_goat_ok"]),
            ("fd_base_sign", sign_checks["fd_base_ok"]),
            ("patch_first_gt_0", sign_checks["patch_first_gt_0"] or SMOKE),
            ("eap_top_gt_bot", sign_checks["eap_top_gt_bot"] or SMOKE),
        ) if not ok
    ]
    if bad:
        stop(out_dir, "sets", 0, "gates/checks failed: " + ", ".join(bad))

    # ---- Merge iterative schedules
    iters = {}
    for g in range(ng):
        iters.update(get(out_dir, f"iter-{g}.json"))
    assert len(iters) == len(ITER_SCHEDULES), f"missing iterative schedules: got {len(iters)}"

    # ---- Build rankings & all 97 unique sets
    ord_abs = G.rank_triples(gs_goat, all_triples, "abs")
    ord_signed = G.rank_triples(gs_goat, all_triples, "signed")
    ord_base_abs = G.rank_triples(gs_base, all_triples, "abs")
    ord_base_signed = G.rank_triples(gs_base, all_triples, "signed")
    ord_sigma = sorted(all_triples, key=lambda t: (-sig2[(t[0], t[1])][t[2]], t[0], G.PROJ_ORDER[t[1]], t[2]))
    ord_eap = G.rank_heads(eap_scores, heads)
    ord_lower = sorted(heads)
    gh_signed = {hparse(k): float(v) for k, v in gh_raw["signed"].items()}
    gh_abs = {hparse(k): float(v) for k, v in gh_raw["absgrad"].items()}
    ord_gh_signed = G.rank_heads(gh_signed, heads)
    ord_gh_abs = G.rank_heads(gh_abs, heads)

    sets = {}

    def add_svd(name: str, triples, target_p: float, strict: bool = True, extra: dict | None = None):
        sh = sum(sig2[(li, m)][k] for li, m, k in triples) / total
        if strict and not SMOKE and abs(sh - target_p) > G.TOL + 1e-9:
            stop(out_dir, "sets", 0, f"{name} share {sh:.6f} outside {target_p} +- {G.TOL}")
        bk = G.triple_bucket_shares(triples, sig2, total, half_layer)
        sets[name] = {
            "kind": "svd",
            "target_p": float(target_p),
            "share": sh,
            "units": len(triples),
            "triples": tpack(triples),
            "buckets": bk,
            **(extra or {}),
        }
        return bk

    def add_heads(base_name: str, order, target_p: float):
        variants = G.fill_heads(order, hnorm, total, target_p)
        for v in variants:
            nm = f"{base_name}/{v['variant']}"
            sets[nm] = {
                "kind": "head",
                "variant": v["variant"],
                "target_p": float(target_p),
                "share": v["share"],
                "units": len(v["keys"]),
                "heads": [list(h) for h in v["keys"]],
            }

    # Map iterative snapshots by budget
    iter_map = {
        0.05: [
            ("iter5x1_all", "iter5x1_all", "0.0500"),
            ("iter5x1_all_signed", "iter5x1_all_signed", "0.0500"),
            ("iter5x1_all_add", "iter5x1_all_add", "0.0500"),
            ("iter5x1_all_signed_add", "iter5x1_all_signed_add", "0.0500"),
        ],
        0.10: [
            ("iter2x5_all", "iter5x5_all", "0.1000"),
            ("iter2x5_all_signed", "iter5x5_all_signed", "0.1000"),
            ("iter2x5_all_add", "iter5x5_all_add", "0.1000"),
            ("iter2x5_all_signed_add", "iter5x5_all_signed_add", "0.1000"),
        ],
        0.25: [
            ("iter5x5_all", "iter5x5_all", "0.2500"),
            ("iter5x5_all_signed", "iter5x5_all_signed", "0.2500"),
            ("iter5x5_all_add", "iter5x5_all_add", "0.2500"),
            ("iter5x5_all_signed_add", "iter5x5_all_signed_add", "0.2500"),
        ],
    }

    proj_fn = lambda t: t[1]  # noqa: E731
    band_proj_fn = lambda t: f"{'lower' if t[0] < half_layer else 'upper'}:{t[1]}"  # noqa: E731

    # 1. Three registered budgets: 0.05 (PRIMARY), 0.10, 0.25 (28 sets each)
    for b_idx, p in enumerate(REG_BUDGETS):
        tag = f"{p:.2f}"
        bk_abs = add_svd(f"one_shot_all@{tag}", G.walk_step(ord_abs, sig2, total, p)["taken"], p)
        bk_sig = add_svd(f"one_shot_all_signed@{tag}", G.walk_step(ord_signed, sig2, total, p)["taken"], p)
        for arm_name, sched_name, snap_k in iter_map[p]:
            add_svd(f"{arm_name}@{tag}", tunpack(iters[sched_name]["snapshots"][snap_k]), p)
        add_heads(f"eap@{tag}", ord_eap, p)
        # Shared controls
        for ci in range(3):
            pool = list(all_triples)
            random.Random(CTRL_SEED + b_idx * 100 + ci).shuffle(pool)
            add_svd(f"rand_all_{ci}@{tag}", G.walk_step(pool, sig2, total, p)["taken"], p)
        add_svd(f"sigma_all@{tag}", G.walk_step(ord_sigma, sig2, total, p)["taken"], p)
        add_heads(f"lower@{tag}", ord_lower, p)
        # Dedicated matched controls for BOTH unsigned and signed selectors
        for sel_tag, bk_sel, seed_off in (("abs", bk_abs, 1000), ("signed", bk_sig, 2000)):
            for ci in range(3):
                rp = G.stratified_random_fill(all_triples, proj_fn, bk_sel["by_proj"], sig2, total,
                                              CTRL_SEED + seed_off + b_idx * 100 + ci, bucket_tol=0.0005)
                if not SMOKE and not rp["within_tolerance"]:
                    stop(out_dir, "sets", 0, f"rand_proj_matched_{sel_tag}_{ci}@{tag} missed tolerance: {rp}")
                add_svd(f"rand_proj_matched_{sel_tag}_{ci}@{tag}", rp["triples"], p, strict=not SMOKE,
                        extra={"max_bucket_abs_err": rp["max_bucket_abs_err"]})

                rb = G.stratified_random_fill(all_triples, band_proj_fn, bk_sel["by_band_proj"], sig2, total,
                                              CTRL_SEED + seed_off + 500 + b_idx * 100 + ci, bucket_tol=0.00025)
                if not SMOKE and not rb["within_tolerance"]:
                    stop(out_dir, "sets", 0, f"rand_band_proj_{sel_tag}_{ci}@{tag} missed tolerance: {rb}")
                add_svd(f"rand_band_proj_{sel_tag}_{ci}@{tag}", rb["triples"], p, strict=not SMOKE,
                        extra={"max_bucket_abs_err": rb["max_bucket_abs_err"]})
        # Diagnostics: fresh whole-head gradients + base-evaluated SVD gradients
        add_heads(f"grad_head_abs@{tag}", ord_gh_abs, p)
        add_heads(f"grad_head_signed@{tag}", ord_gh_signed, p)
        add_svd(f"one_shot_all_basegrad@{tag}", G.walk_step(ord_base_abs, sig2, total, p)["taken"], p)
        add_svd(f"one_shot_all_signed_basegrad@{tag}", G.walk_step(ord_base_signed, sig2, total, p)["taken"], p)

    # 2. Described lower curve point: p = 0.025 (8 sets)
    tag25 = "0.025"
    add_svd(f"one_shot_all@{tag25}", G.walk_step(ord_abs, sig2, total, CURVE_BUDGET)["taken"], CURVE_BUDGET)
    add_svd(f"one_shot_all_signed@{tag25}", G.walk_step(ord_signed, sig2, total, CURVE_BUDGET)["taken"], CURVE_BUDGET)
    add_heads(f"eap@{tag25}", ord_eap, CURVE_BUDGET)
    add_heads(f"grad_head_abs@{tag25}", ord_gh_abs, CURVE_BUDGET)
    add_heads(f"grad_head_signed@{tag25}", ord_gh_signed, CURVE_BUDGET)
    add_heads(f"lower@{tag25}", ord_lower, CURVE_BUDGET)
    add_svd(f"sigma_all@{tag25}", G.walk_step(ord_sigma, sig2, total, CURVE_BUDGET)["taken"], CURVE_BUDGET)
    pool25 = list(all_triples)
    random.Random(CTRL_SEED + 9000).shuffle(pool25)
    add_svd(f"rand_all_0@{tag25}", G.walk_step(pool25, sig2, total, CURVE_BUDGET)["taken"], CURVE_BUDGET)

    # 3. Head-grain alignment point: p* = p_c (5 sets)
    p_star = float(norms["p_star"])
    add_svd("one_shot_all@p*", G.walk_step(ord_abs, sig2, total, p_star)["taken"], p_star)
    add_svd("one_shot_all_signed@p*", G.walk_step(ord_signed, sig2, total, p_star)["taken"], p_star)
    add_heads("eap@p*", ord_eap, p_star)
    add_heads("grad_head_abs@p*", ord_gh_abs, p_star)
    add_heads("grad_head_signed@p*", ord_gh_signed, p_star)

    # Priority ordering for conditions: eap, one_shot_all*, iter* first, transplant before removal
    def priority_key(sname: str, direction: str):
        arm = sname.split("@")[0]
        if arm == "eap":
            p_rank = 0
        elif arm in ("one_shot_all", "one_shot_all_signed"):
            p_rank = 1
        elif arm.startswith("iter"):
            p_rank = 2
        else:
            p_rank = 3
        d_rank = 0 if direction == "transplant" else 1
        return (p_rank, d_rank, sname)

    conditions = [
        {"name": f"{d}:{sname}", "direction": d, "set_name": sname}
        for sname in sets
        for d in ("transplant", "removal")
    ]
    conditions.sort(key=lambda c: priority_key(c["set_name"], c["direction"]))

    put(out_dir, "scores.json", {
        "svd_grad_goat": {f"{li}.{m}": gs_goat[(li, m)].tolist() for (li, m) in sorted(gs_goat)},
        "svd_grad_base": {f"{li}.{m}": gs_base[(li, m)].tolist() for (li, m) in sorted(gs_base)},
        "head_grad_signed": gh_raw["signed"],
        "head_grad_absgrad": gh_raw["absgrad"],
        "eap": {hkey(h): v for h, v in eap_scores.items()},
        "patch_hundred": {hkey(h): v for h, v in patch_loss.items()},
        "contribution_patch_hundred": {hkey(h): v for h, v in cp_loss.items()},
    })
    put(out_dir, "sets.json", {
        "model": "goat",
        "p_star": p_star,
        "reg_budgets": list(REG_BUDGETS),
        "curve_budget": CURVE_BUDGET,
        "iter_rounds": {k: {rk: rv for rk, rv in v.items() if rk not in ("snapshots", "seconds")} for k, v in sorted(iters.items())},
        "sets": sets,
        "conditions": conditions,
    })
    digest = hashlib.sha256((out_dir / "sets.json").read_bytes()).hexdigest()
    (out_dir / "sets.sha256").write_text(digest + "\n")
    log("sets", 0, f"wrote {len(sets)} sets, {len(conditions)} conditions, sha256={digest[:16]}...; "
        f"G-faith={g_faith['hundred']:.3f} (cp={g_faith['hundred_contribution_space']:.3f}), cut={g_cut['cut_error']:.5f}")


# ================================================================================================
# FINISH: merge shards -> result.json.gz + COMPLETE
# ================================================================================================
def step_finish(repo: Path, out_dir: Path, ng: int):
    data = load_data(repo)
    sets_obj = get(out_dir, "sets.json")
    digest = (out_dir / "sets.sha256").read_text().strip()
    preds, m_held = {}, {}
    for g in range(ng):
        c = get(out_dir, f"cond-{g}.json")
        assert c["sets_sha256"] == digest, f"worker {g} ran from different sets.json"
        preds.update(c["predictions"])
        m_held.update(c["m_held"])
    missing = [c["name"] for c in sets_obj["conditions"] if c["name"] not in preds]
    assert not missing, f"missing conditions: {missing[:5]}"

    par0 = get(out_dir, "parity-0.json")
    norms = get(out_dir, "norms.json")
    sets_slim = {
        k: {sk: sv for sk, sv in v.items() if sk not in ("triples", "heads")}
        for k, v in sets_obj["sets"].items()
    }
    res = {
        "model": "goat",
        "smoke": SMOKE,
        "plan_design_sha": "e192ded",
        "norms": {k: v for k, v in norms.items() if k not in ("norm_heads", "sig2")},
        "gates": get(out_dir, "gates.json"),
        "dev": get(out_dir, "dev.json"),
        "fd_base": get(out_dir, "fd_base.json"),
        "iter_rounds": sets_obj["iter_rounds"],
        "sets_meta": sets_slim,
        "sets_sha256": digest,
        "labels": data["held_lab"].tolist(),
        "contexts": data["held_ctx"],
        "objects": data["held_objects"],
        "base": par0["base"],
        "base_m_held": par0["base_m_held"],
        "tuned": par0["tuned"],
        "tuned_m_held": par0["tuned_m_held"],
        "predictions": preds,
        "m_held": m_held,
    }
    tmp = out_dir / ".result.json.gz.tmp"
    with gzip.open(tmp, "wt") as f:
        json.dump(res, f)
    os.replace(tmp, out_dir / "result.json.gz")
    (out_dir / "COMPLETE").write_text(time.strftime("%Y-%m-%d %H:%M:%S UTC\n", time.gmtime()))
    log("finish", 0, f"COMPLETE: {len(preds)} conditions merged into result.json.gz")


def main():
    a = parse_args()
    repo, out_dir = Path(a.repo), Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.step == "norm":
        step_norm(repo, out_dir)
    elif a.step == "worker":
        step_worker(repo, out_dir, a.gpu, a.n)
    elif a.step == "sets":
        step_sets(repo, out_dir, a.n)
    elif a.step == "finish":
        step_finish(repo, out_dir, a.n)


if __name__ == "__main__":
    main()
