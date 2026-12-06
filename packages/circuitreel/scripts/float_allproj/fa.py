#!/usr/bin/env python
"""Part 2 (FLoat-7B dense SVD) 8-GPU runner for scripts/float_allproj/PLAN.md.

    python fa.py REPO OUT svd_shard --gpu I --n N --svd-dir DIR [--allow-rehearsal]
    python fa.py REPO OUT norm --n N --svd-dir DIR [--allow-rehearsal]
    python fa.py REPO OUT worker --gpu I --n N --svd-dir DIR [--allow-rehearsal]
    python fa.py REPO OUT sets --n N [--allow-rehearsal]
    python fa.py REPO OUT finish --n N [--allow-rehearsal]

Everything runs in float32 (no bf16 autocast anywhere) with float64 SVD and float64 directional
derivatives read from one single canonical SVD copy in --svd-dir (hashed via svd_manifest_sha256).
Rehearsal flags (FA_SMOKE, FA_CPU) hard-stop (exit 5) unless --allow-rehearsal is explicitly passed.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import float_lib as F  # noqa: E402
from circuitreel import attribution as A  # noqa: E402

BASE_ID = "huggyllama/llama-7b"
FLOAT_ID = "nikhil07prakash/float-7b"
TOK_ID = "hf-internal-testing/llama-tokenizer"
BASE_REV = "4782ad278652c7c71b72204d462d6d01eaaf7549"
FLOAT_REV = "de609e8cc96d0f9ffa697e06247d2c07cab2f097"
TOK_REV = "d02ad6cb9dd2c2296a6332199fa2fdca5938fef0"

BATCH = 64
EAP_BATCH = 32
EAP_M = 20
FAITH_SEED = 20261201
CTRL_SEED = 20261202
EXPECT_DEV = (0.656, 0.824, 0.818)  # base, FLoat, VF+PT last-token patch into base
EXPECT_SHARE_IN_HEADS = 0.9950
REG_BUDGETS = (0.05, 0.10, 0.25)
CURVE_BUDGET = 0.025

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
    ap.add_argument("step", choices=["svd_shard", "norm", "worker", "sets", "finish"])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--svd-dir", type=Path, default=None)
    ap.add_argument("--allow-rehearsal", action="store_true")
    return ap.parse_args()


def get_device(env: dict) -> str:
    return "cuda" if torch.cuda.is_available() and not env["cpu"] else "cpu"


def log(step: str, gpu: int, *parts):
    tag = f"{step} {gpu}" if step in ("worker", "svd_shard") else step
    print(time.strftime("%H:%M:%S", time.gmtime()), f"[float {tag}]", *parts, flush=True)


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


def wait_for(out_dir: Path, step: str, gpu: int, name: str) -> None:
    while not (out_dir / name).exists():
        if (out_dir / "STOP").exists():
            log(step, gpu, "STOP file seen; exiting")
            sys.exit(5)
        time.sleep(1)


def hkey(h) -> str:
    return f"{int(h[0])}:{int(h[1])}"


def hparse(s: str):
    a, b = s.split(":")
    return (int(a), int(b))


def pack_triples_compact(triples) -> Dict[str, List[int]]:
    """Compact JSON encoding of triples: {'li.proj': [k1, k2, ...]} sorted deterministically."""
    by_mod: Dict[str, List[int]] = {}
    for li, m, k in triples:
        by_mod.setdefault(f"{int(li)}.{m}", []).append(int(k))
    return {k: sorted(v) for k, v in sorted(by_mod.items())}


def unpack_triples_compact(packed: Dict[str, List[int]]) -> List[F.Triple]:
    out: List[F.Triple] = []
    for key, ks in sorted(packed.items(), key=lambda kv: (int(kv[0].split(".")[0]), F.PROJ_ORDER[kv[0].split(".")[1]])):
        li_s, m = key.split(".", 1)
        li = int(li_s)
        for k in ks:
            out.append((li, m, int(k)))
    return out


# ================================================================================================
# Data loading (exact removal_check split for FLoat-7B)
# ================================================================================================
def load_data(repo: Path, smoke: bool):
    if smoke:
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

    circuit = json.load(open(repo / "experiment_1" / "results" / "circuits" / "float_circuit.json"))
    groups = {}
    for grp, des in (("value_fetcher", "object_value"), ("pos_transmitter", "positional"), ("pos_detector", "positional")):
        line = open(repo / "experiment_2" / "results" / "DCM" / "float_circuit" / grp / des / "0.01.txt").readlines()[0]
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
# Dense model loading (float32 Llama-7B + dense FLoat-7B, or small dense Llama in rehearsal)
# ================================================================================================
def load_models(dev: str, smoke: bool):
    from transformers import LlamaConfig, LlamaForCausalLM

    if smoke:
        torch.manual_seed(1)
        base = LlamaForCausalLM(LlamaConfig(
            vocab_size=200, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64,
        )).to(dev).eval()
        tuned = copy.deepcopy(base)
        g = torch.Generator().manual_seed(2)
        with torch.no_grad():
            for li in range(len(tuned.model.layers)):
                for m in F.ATT:
                    w = F.att_weight(tuned, li, m)
                    w.add_((0.35 * float(w.std()) * torch.randn(w.shape, generator=g)).to(w.device, w.dtype))
            # Small outside-attention perturbation (~0.5% norm), matching FLoat
            w_out = tuned.model.layers[0].mlp.up_proj.weight
            w_out.add_((0.02 * float(w_out.std()) * torch.randn(w_out.shape, generator=g)).to(w_out.device, w_out.dtype))
        for m_ in (base, tuned):
            for p in m_.parameters():
                p.requires_grad_(False)
        return base, tuned, {"base_rev": "smoke", "float_rev": "smoke", "dense": True}

    base = LlamaForCausalLM.from_pretrained(BASE_ID, revision=BASE_REV, torch_dtype=torch.float32).to(dev).eval()
    tuned = LlamaForCausalLM.from_pretrained(FLOAT_ID, revision=FLOAT_REV, torch_dtype=torch.float32).to(dev).eval()
    for m_ in (base, tuned):
        for p in m_.parameters():
            p.requires_grad_(False)
    return base, tuned, {"base_rev": BASE_REV, "float_rev": FLOAT_REV, "dense": True}


# ================================================================================================
# Measurements
# ================================================================================================
@torch.no_grad()
def predict_and_logprob(model, ids: torch.Tensor, lab: torch.Tensor, dev: str, batch: int = BATCH):
    preds, lps = [], []
    for i in range(0, ids.shape[0], batch):
        x = ids[i:i + batch].to(dev)
        y = lab[i:i + batch].to(dev)
        lg = model(input_ids=x).logits[:, -1].float()
        preds.extend(lg.argmax(-1).cpu().tolist())
        lp = lg.gather(-1, y[:, None]).squeeze(-1) - lg.logsumexp(-1)
        lps.extend([float(v) for v in lp.cpu().tolist()])
    return preds, lps


def accuracy(preds, lab) -> float:
    return sum(int(p == int(y)) for p, y in zip(preds, lab)) / len(preds)


def make_m_backward(model, dev_ids: torch.Tensor, dev_lab: torch.Tensor, dev: str, batch: int = BATCH):
    n_dev = dev_ids.shape[0]

    def fn():
        for i in range(0, n_dev, batch):
            x = dev_ids[i:i + batch].to(dev)
            y = dev_lab[i:i + batch].to(dev)
            lg = model(input_ids=x).logits[:, -1].float()
            ((lg.gather(-1, y[:, None]).squeeze(-1) - lg.logsumexp(-1)).sum() / n_dev).backward()

    return fn


def o_proj(model, li: int):
    return model.model.layers[li].self_attn.o_proj


@torch.no_grad()
def last_token_vfpt_patch(host, donor, vfpt_heads, dev_ids: torch.Tensor, dev: str):
    nh = host.config.num_attention_heads
    by_layer: Dict[int, List[int]] = {}
    for li, h in vfpt_heads:
        by_layer.setdefault(int(li), []).append(int(h))
    out = []
    for i in range(0, dev_ids.shape[0], 8):
        x = dev_ids[i:i + 8].to(dev)
        cache = {}
        grab = [o_proj(donor, li).register_forward_pre_hook(lambda m, a, li=li: cache.__setitem__(li, a[0].detach().clone()))
                for li in by_layer]
        try:
            donor(input_ids=x)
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

        hooks = [o_proj(host, li).register_forward_pre_hook(lambda m, a, li=li: edit(m, a, li)) for li in by_layer]
        try:
            lg = host(input_ids=x).logits[:, -1].float()
            out.extend(lg.argmax(-1).cpu().tolist())
        finally:
            for h in hooks:
                h.remove()
    return out


@torch.no_grad()
def contribution_patch_dense(host, donor, heads, dev_ids: torch.Tensor, dev_lab: torch.Tensor, dev: str):
    n_dev = dev_ids.shape[0]
    nh = host.config.num_attention_heads
    hd = o_proj(host, 0).weight.shape[1] // nh
    loss = {h: 0.0 for h in heads}
    if not heads:
        return loss
    layers = sorted({h[0] for h in heads})
    for i in range(0, n_dev, BATCH):
        x = dev_ids[i:i + BATCH].to(dev)
        y = dev_lab[i:i + BATCH].to(dev)
        cache = {}
        grab = [o_proj(donor, li).register_forward_pre_hook(lambda m, a, li=li: cache.__setitem__(li, a[0].detach().clone()))
                for li in layers]
        try:
            donor(input_ids=x)
        finally:
            for g in grab:
                g.remove()
        lg_clean = host(input_ids=x).logits[:, -1].float()
        m_clean = lg_clean.gather(-1, y[:, None]).squeeze(-1) - lg_clean.logsumexp(-1)
        for li, h in heads:
            rows = slice(h * hd, (h + 1) * hd)
            wd = o_proj(donor, li).weight[:, rows]
            wh = o_proj(host, li).weight[:, rows]

            def swap(m, a, out, li=li, rows=rows, wd=wd, wh=wh):
                return out + (cache[li][..., rows].float() @ wd.T - a[0][..., rows].float() @ wh.T).to(out.dtype)

            hk = o_proj(host, li).register_forward_hook(swap)
            try:
                lg_p = host(input_ids=x).logits[:, -1].float()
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
# STEP 0a: Sharded canonical single-copy float64 SVD (16 matrices/GPU on 8x H200)
# ================================================================================================
def step_svd_shard(repo: Path, out_dir: Path, svd_dir: Path, gpu: int, ng: int, env: dict):
    t0 = time.time()
    dev = get_device(env)
    base, tuned, _ = load_models(dev, env["smoke"])
    n_layers = len(base.model.layers)
    n_heads = base.config.num_attention_heads
    keys = F.all_att_keys(n_layers)
    my_keys = [k for idx, k in enumerate(keys) if idx % ng == gpu]
    entries = []
    for li, m in my_keys:
        info = F.compute_and_save_svd_module(
            F.att_weight(base, li, m), F.att_weight(tuned, li, m), svd_dir, li, m, n_heads, device=dev
        )
        entries.append(info)
    put(out_dir, f"svd-shard-{gpu}.json", {
        "gpu": gpu,
        "entries": entries,
        "seconds": round(time.time() - t0, 2),
    })
    max_err = max((e["recon_max_abs_err"] for e in entries), default=0.0)
    log("svd_shard", gpu, f"computed {len(entries)} float64 SVDs in {time.time() - t0:.1f}s (max_recon_err={max_err:.2e})")


# ================================================================================================
# STEP 0b: Merge canonical SVD manifest + outside norms -> norms.json
# ================================================================================================
def step_norm(repo: Path, out_dir: Path, svd_dir: Path, ng: int, env: dict):
    import transformers

    data = load_data(repo, env["smoke"])
    dev = get_device(env)
    base, tuned, meta = load_models(dev, env["smoke"])
    n_layers = len(base.model.layers)
    n_heads = base.config.num_attention_heads
    head_dim = base.config.hidden_size // n_heads

    all_entries = []
    for g in range(ng):
        all_entries.extend(get(out_dir, f"svd-shard-{g}.json")["entries"])
    assert len(all_entries) == n_layers * len(F.ATT), f"expected {n_layers * 4} SVD entries, got {len(all_entries)}"

    file_digests: Dict[str, str] = {}
    sig2: Dict[Tuple[int, str], List[float]] = {}
    hnorm: Dict[F.Head, float] = {(li, h): 0.0 for li in range(n_layers) for h in range(n_heads)}
    sum_dw_sq = 0.0
    sum_sig2_all = 0.0
    max_recon_err = 0.0
    for e in all_entries:
        li, m = int(e["layer"]), str(e["proj"])
        file_digests[e["file"]] = e["sha256"]
        sig2[(li, m)] = [float(x) for x in e["sig2"]]
        for h, hv in enumerate(e["head_sq"]):
            hnorm[(li, h)] += float(hv)
        sum_dw_sq += float(e["dw_norm_sq"])
        sum_sig2_all += float(e["sum_sig2"])
        max_recon_err = max(max_recon_err, float(e["recon_max_abs_err"]))

    manifest_sha = F.compute_manifest_sha256(file_digests)
    F.verify_svd_manifest(svd_dir, file_digests, manifest_sha)

    att_norm_sq, outside_norm_sq = F.compute_outside_norm_sq(base, tuned)
    total_all = att_norm_sq + outside_norm_sq
    share_in_heads = att_norm_sq / total_all if total_all > 0 else 0.0
    sig2_rel_err = abs(sum_sig2_all - att_norm_sq) / att_norm_sq if att_norm_sq > 0 else 0.0
    head_sum_err = abs(sum(hnorm.values()) - att_norm_sq) / att_norm_sq if att_norm_sq > 0 else 0.0

    # Exact complement check on a 5% triple sample
    all_triples = F.build_selectable_triples(sig2)
    sample_n = max(1, len(all_triples) // 20)
    sample_s = set(all_triples[:sample_n])
    sample_comp = [t for t in all_triples if t not in sample_s]
    base_att = F.snapshot_att_weights(base)
    tuned_att = F.snapshot_att_weights(tuned)
    with F.verified_att_edit(tuned, tuned_att):
        F.apply_svd_edit(tuned, tuned_att, svd_dir, list(sample_s), sign=-1.0)
        rem_w = F.snapshot_att_weights(tuned)
    with F.verified_att_edit(base, base_att):
        F.apply_svd_edit(base, base_att, svd_dir, sample_comp, sign=+1.0)
        comp_w = F.snapshot_att_weights(base)
    complement_max_err = max(
        float((rem_w[k].double() - comp_w[k].double()).abs().max().item()) for k in base_att
    )

    g_norm = (
        (env["smoke"] or abs(share_in_heads - EXPECT_SHARE_IN_HEADS) <= 1e-4)
        and sig2_rel_err <= 1e-9
        and head_sum_err <= 1e-9
        and max_recon_err <= 1e-5
        and complement_max_err <= 1e-5
    )

    by_proj = {m: sum(sum(sig2[(li, m)]) for li in range(n_layers)) / att_norm_sq for m in F.ATT}
    by_layer = [sum(sum(sig2[(li, m)]) for m in F.ATT) / att_norm_sq for li in range(n_layers)]
    half = n_layers // 2
    p_c = sum(hnorm[h] for h in data["cmap"]) / att_norm_sq

    # Inspect top singular triples for cap-gate thresholds (>0.01, >0.012, >0.05, >0.052)
    ranked_sigma = sorted(all_triples, key=lambda t: (-sig2[(t[0], t[1])][t[2]], t[0], F.PROJ_ORDER[t[1]], t[2]))
    max_t = ranked_sigma[0]
    max_share = sig2[(max_t[0], max_t[1])][max_t[2]] / att_norm_sq

    def list_above(thresh: float):
        return [
            {"triple": [t[0], t[1], t[2]], "share": sig2[(t[0], t[1])][t[2]] / att_norm_sq}
            for t in ranked_sigma
            if (sig2[(t[0], t[1])][t[2]] / att_norm_sq) > thresh
        ]

    res = {
        "model": "float",
        "rehearsal": env,
        "smoke": env["smoke"],
        "meta": meta,
        "svd_dir": str(svd_dir),
        "svd_file_digests": file_digests,
        "svd_manifest_sha256": manifest_sha,
        "layout": {"layers": n_layers, "heads": n_heads, "kv_heads": base.config.num_key_value_heads, "head_dim": head_dim},
        "total": att_norm_sq,
        "total_att": att_norm_sq,
        "outside_norm": outside_norm_sq,
        "total_all": total_all,
        "share_in_heads": share_in_heads,
        "sig2_rel_err": sig2_rel_err,
        "head_sum_err": head_sum_err,
        "max_recon_abs_err": max_recon_err,
        "complement_max_abs_err": complement_max_err,
        "g_norm": g_norm,
        "by_proj": by_proj,
        "by_layer": by_layer,
        "share_lower_half": sum(by_layer[:half]),
        "p_c": p_c,
        "p_star": p_c,
        "cmap_heads": [list(h) for h in data["cmap"]],
        "vfpt_heads": [list(h) for h in data["vfpt"]],
        "max_single_triple": {"triple": list(max_t), "share": max_share},
        "triples_gt_0p01": list_above(0.01),
        "triples_gt_0p012": list_above(0.012),
        "triples_gt_0p05": list_above(0.05),
        "triples_gt_0p052": list_above(0.052),
        "n_triples": len(all_triples),
        "n_zero_triples": sum(len(v) for v in sig2.values()) - len(all_triples),
        "dev_tasks": int(data["dev_ids"].shape[0]),
        "held_tasks": int(data["held_ids"].shape[0]),
        "held_contexts": int(len(set(data["held_ctx"]))),
        "dropped_held_out_tasks": data["dropped"],
        "tokens": data["tokens"],
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
            "cudnn": torch.backends.cudnn.version() if dev == "cuda" else None,
        },
        "norm_heads": {hkey(h): v for h, v in hnorm.items()},
        "sig2": {f"{li}.{m}": v for (li, m), v in sig2.items()},
    }
    put(out_dir, "norms.json", res)
    log("norm", 0, f"G-norm={'PASS' if g_norm else 'FAIL'}: total_att={att_norm_sq:.2f}, share_in_heads={share_in_heads:.6f}, "
        f"p_c={p_c:.4f}, max_triple={max_share:.5f} (>0.01: {len(res['triples_gt_0p01'])}, >0.05: {len(res['triples_gt_0p05'])}), "
        f"recon_err={max_recon_err:.2e}, comp_err={complement_max_err:.2e}, manifest={manifest_sha[:16]}...")
    if not g_norm:
        stop(out_dir, "norm", 0, f"G-norm failed: share_in_heads={share_in_heads}, recon={max_recon_err}, comp={complement_max_err}")


# ================================================================================================
# WORKER: Verify SVD manifest -> Parity -> Step 1 -> Step 2 (with build_seconds logging)
# ================================================================================================
def step_worker(repo: Path, out_dir: Path, svd_dir: Path, gpu: int, ng: int, env: dict):
    t0 = time.time()
    dev = get_device(env)
    smoke = env["smoke"]
    data = load_data(repo, smoke)
    dev_ids, dev_lab = data["dev_ids"], data["dev_lab"]
    held_ids, held_lab = data["held_ids"], data["held_lab"]
    n_dev = dev_ids.shape[0]
    last_pos = dev_ids.shape[1] - 1

    base, tuned, _ = load_models(dev, smoke)
    n_layers = len(base.model.layers)
    n_heads = base.config.num_attention_heads
    base_att = F.snapshot_att_weights(base)
    tuned_att = F.snapshot_att_weights(tuned)
    heads = F.all_heads(n_layers, n_heads)
    log("worker", gpu, f"loaded B & F on {torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu'} in {time.time() - t0:.1f}s")

    wait_for(out_dir, "worker", gpu, "norms.json")
    norms = get(out_dir, "norms.json")
    F.verify_svd_manifest(svd_dir, norms["svd_file_digests"], norms["svd_manifest_sha256"])
    total_att = float(norms["total_att"])
    hnorm = {hparse(k): float(v) for k, v in norms["norm_heads"].items()}
    sig2 = {(int(k.split(".")[0]), k.split(".")[1]): [float(x) for x in v] for k, v in norms["sig2"].items()}
    all_triples = F.build_selectable_triples(sig2)

    # ---- Parity on held-out
    b_preds, b_lp = predict_and_logprob(base, held_ids, held_lab, dev)
    f_preds, f_lp = predict_and_logprob(tuned, held_ids, held_lab, dev)
    par = {
        "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        "base": b_preds,
        "base_m_held": b_lp,
        "tuned": f_preds,
        "tuned_m_held": f_lp,
    }
    if gpu < min(2, ng):
        low_keys = F.fill_heads(sorted(heads), hnorm, total_att, 0.25)[0]["keys"]
        with F.verified_att_edit(base, base_att):
            F.apply_head_edit(base, base_att, tuned_att, low_keys, "transplant", n_heads)
            par["transplant_lower_0.25"], _ = predict_and_logprob(base, held_ids, held_lab, dev)
    put(out_dir, f"parity-{gpu}.json", par)
    log("worker", gpu, f"parity done: base={accuracy(b_preds, held_lab):.4f}, float={accuracy(f_preds, held_lab):.4f}")

    # ---- Step 1a: Sharded EAP-IG (m=20, float32)
    t1 = time.time()
    eap_sum = torch.zeros(n_layers, n_heads, dtype=torch.float64)
    cut_weighted, cut_max, off_sum, n_mine = 0.0, 0.0, 0.0, 0
    dev_batches = list(range(0, n_dev, EAP_BATCH))
    for bi, start in enumerate(dev_batches):
        if bi % ng != gpu:
            continue
        ids_b, lab_b = dev_ids[start:start + EAP_BATCH], dev_lab[start:start + EAP_BATCH]
        last_b = torch.full((ids_b.shape[0],), last_pos, dtype=torch.long)
        r = A.eap_ig(tuned, base, ids_b, last_b, lab_b, m=EAP_M)
        eap_sum += r["out_head"].double().sum(0).cpu()
        bs = ids_b.shape[0]
        ce = float(r["cut_error"])
        cut_weighted += ce * bs
        cut_max = max(cut_max, ce)
        _, mb = predict_and_logprob(base, ids_b, lab_b, dev, batch=bs)
        off_sum += float((torch.tensor(mb, dtype=torch.float64) - r["donor_final"].double().cpu()).abs().sum())
        n_mine += bs
        log("worker", gpu, f"EAP-IG batch {bi + 1}/{len(dev_batches)} done (cut={ce:.5f})")

    # ---- Step 1b: Sharded 100-head faithfulness
    hundred = random.Random(FAITH_SEED).sample(heads, min(100, len(heads)))
    mine_h = [h for idx, h in enumerate(hundred) if idx % ng == gpu]
    patch_loss = {h: 0.0 for h in mine_h}
    if mine_h:
        for i in range(0, n_dev, BATCH):
            ids_b, lab_b = dev_ids[i:i + BATCH], dev_lab[i:i + BATCH]
            last_b = torch.full((ids_b.shape[0],), last_pos, dtype=torch.long)
            eff = A.output_patch(tuned, base, ids_b, last_b, lab_b, [[h] for h in mine_h])["effect"]
            for j, h in enumerate(mine_h):
                patch_loss[h] += -float(eff[:, j].sum()) / n_dev
        log("worker", gpu, f"output_patch on {len(mine_h)} faith heads done")
    cp_loss = contribution_patch_dense(tuned, base, mine_h, dev_ids, dev_lab, dev)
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

    # ---- Step 1c: Dev gates, machinery, initial gradients at F and B (with head grads in same backward!)
    m_bwd_tuned = make_m_backward(tuned, dev_ids, dev_lab, dev)
    m_bwd_base = make_m_backward(base, dev_ids, dev_lab, dev)

    def eval_dev_tuned():
        pr, lps = predict_and_logprob(tuned, dev_ids, dev_lab, dev)
        return sum(lps) / len(lps), accuracy(pr, dev_lab)

    def eval_dev_base():
        pr, lps = predict_and_logprob(base, dev_ids, dev_lab, dev)
        return sum(lps) / len(lps), accuracy(pr, dev_lab)

    if gpu == 0:
        t_dev = time.time()
        pb, lpb = predict_and_logprob(base, dev_ids, dev_lab, dev)
        pf, lpf = predict_and_logprob(tuned, dev_ids, dev_lab, dev)
        pp = last_token_vfpt_patch(base, tuned, data["vfpt"], dev_ids, dev)
        ab, af, ap = accuracy(pb, dev_lab), accuracy(pf, dev_lab), accuracy(pp, dev_lab)
        eb, ef, ep = EXPECT_DEV
        g_setup = smoke or (abs(ab - eb) <= 0.01 and abs(af - ef) <= 0.01 and abs(ap - ep) <= 0.02)

        # Machinery checks
        ids0 = dev_ids[:1].to(dev)
        with torch.no_grad():
            lg_base = base(input_ids=ids0).logits.float().cpu()
            lg_tuned = tuned(input_ids=ids0).logits.float().cpu()
            with F.verified_att_edit(base, base_att):
                F.apply_svd_edit(base, base_att, svd_dir, all_triples, sign=+1.0)
                lg_base_plus_all_svd = base(input_ids=ids0).logits.float().cpu()
            with F.verified_att_edit(base, base_att):
                F.apply_outside_edit(base, tuned_att)
                lg_base_with_tuned_att = base(input_ids=ids0).logits.float().cpu()
            with F.verified_att_edit(tuned, tuned_att):
                F.apply_head_edit(tuned, base_att, tuned_att, heads, "removal", n_heads)
                lg_tuned_no_att = tuned(input_ids=ids0).logits.float().cpu()
            with F.verified_att_edit(tuned, tuned_att):
                F.apply_outside_edit(tuned, base_att)
                lg_tuned_with_base_att = tuned(input_ids=ids0).logits.float().cpu()

        full_svd_vs_att = float((lg_base_plus_all_svd - lg_base_with_tuned_att).abs().max().item())
        all_heads_vs_outside = float((lg_tuned_no_att - lg_tuned_with_base_att).abs().max().item())
        models_differ = float((lg_tuned - lg_base).abs().max().item())
        machinery = {
            "full_svd_vs_exact_att_max_logit_diff": full_svd_vs_att,
            "all_heads_removed_equals_base_att_max_logit_diff": all_heads_vs_outside,
            "tuned_vs_base_max_logit_diff": models_differ,
            "ok": (full_svd_vs_att < 1e-3 and all_heads_vs_outside == 0.0 and models_differ > 0.0),
        }

        # Initial dense SVD + whole-head grad at F (g = 1) + FD sign check
        gs_float, gh_s_float, gh_u_float = F.dense_svd_and_head_scores(
            tuned, svd_dir, m_bwd_tuned, base_att=base_att, tuned_att=tuned_att, n_heads=n_heads
        )
        best_t = max(all_triples, key=lambda t: abs(float(gs_float[(t[0], t[1])][t[2]])))
        li_b, m_b, k_b = best_t
        g_val = float(gs_float[(li_b, m_b)][k_b])
        eps = 0.05
        m0 = sum(lpf) / len(lpf)
        u_b, sv_b, vh_b = F.load_svd_module(svd_dir, li_b, m_b, device=dev)
        delta_eps = -eps * (sv_b[k_b].double() * torch.outer(u_b[:, k_b].double(), vh_b[k_b, :].double()))
        with F.verified_att_edit(tuned, tuned_att):
            w = F.att_weight(tuned, li_b, m_b)
            w.copy_((tuned_att[(li_b, m_b)].double() + delta_eps).to(w.dtype))
            _, lpe = predict_and_logprob(tuned, dev_ids, dev_lab, dev)
        fd_float = (sum(lpe) / len(lpe)) - m0
        pred_float = -eps * g_val
        fd_float_ok = (fd_float * pred_float) > 0.0

        torch.save(gs_float, out_dir / ".grad_float.tmp")
        os.replace(out_dir / ".grad_float.tmp", out_dir / "grad_float.pt")
        put(out_dir, "grad_head_float.json", {
            "signed": {hkey(h): v for h, v in gh_s_float.items()},
            "absgrad": {hkey(h): v for h, v in gh_u_float.items()},
        })
        put(out_dir, "dev.json", {
            "dev": {"base": pb, "tuned": pf, "vfpt_patch": pp, "acc_base": ab, "acc_tuned": af, "acc_vfpt_patch": ap,
                    "m_base": sum(lpb) / len(lpb), "m_tuned": m0},
            "g_setup": g_setup,
            "machinery": machinery,
            "fd_sign_float": {"triple": list(best_t), "grad": g_val, "eps": eps, "fd_delta": fd_float, "pred_delta": pred_float, "ok": fd_float_ok},
            "seconds": round(time.time() - t_dev, 1),
        })
        log("worker", gpu, f"dev done ({time.time() - t_dev:.1f}s): G-setup={g_setup}, machinery={machinery['ok']}, fd_float={fd_float_ok}")

    if gpu == (1 % ng):
        t_b = time.time()
        gs_base, gh_s_base, gh_u_base = F.dense_svd_and_head_scores(
            base, svd_dir, m_bwd_base, base_att=base_att, tuned_att=tuned_att, n_heads=n_heads
        )
        best_t = max(all_triples, key=lambda t: abs(float(gs_base[(t[0], t[1])][t[2]])))
        li_b, m_b, k_b = best_t
        g_val = float(gs_base[(li_b, m_b)][k_b])
        eps = 0.05
        _, lpb0 = predict_and_logprob(base, dev_ids, dev_lab, dev)
        m0 = sum(lpb0) / len(lpb0)
        u_b, sv_b, vh_b = F.load_svd_module(svd_dir, li_b, m_b, device=dev)
        delta_eps = eps * (sv_b[k_b].double() * torch.outer(u_b[:, k_b].double(), vh_b[k_b, :].double()))
        with F.verified_att_edit(base, base_att):
            w = F.att_weight(base, li_b, m_b)
            w.copy_((base_att[(li_b, m_b)].double() + delta_eps).to(w.dtype))
            _, lpe = predict_and_logprob(base, dev_ids, dev_lab, dev)
        fd_base = (sum(lpe) / len(lpe)) - m0
        pred_base = eps * g_val
        fd_base_ok = (fd_base * pred_base) > 0.0
        torch.save(gs_base, out_dir / ".grad_base.tmp")
        os.replace(out_dir / ".grad_base.tmp", out_dir / "grad_base.pt")
        put(out_dir, "grad_head_base.json", {
            "signed": {hkey(h): v for h, v in gh_s_base.items()},
            "absgrad": {hkey(h): v for h, v in gh_u_base.items()},
        })
        put(out_dir, "fd_base.json", {"triple": list(best_t), "grad": g_val, "eps": eps, "fd_delta": fd_base, "pred_delta": pred_base, "ok": fd_base_ok})
        log("worker", gpu, f"grad_base done ({time.time() - t_b:.1f}s): fd_base={fd_base_ok}")

    # ---- Step 1d: 8 parallel iterative schedules (1 per GPU on 8x H200)
    wait_for(out_dir, "worker", gpu, "grad_float.pt")
    wait_for(out_dir, "worker", gpu, "grad_base.pt")
    gs_float = torch.load(out_dir / "grad_float.pt", map_location="cpu", weights_only=False)
    gs_base = torch.load(out_dir / "grad_base.pt", map_location="cpu", weights_only=False)

    iter_out = {}
    for s_idx, (sname, targets, mode, scheme) in enumerate(ITER_SCHEDULES):
        if s_idx % ng != gpu:
            continue
        ts = time.time()
        r1_gs = gs_float if scheme == "removal" else gs_base
        model_use = tuned if scheme == "removal" else base
        ref_use = tuned_att if scheme == "removal" else base_att
        bwd_use = m_bwd_tuned if scheme == "removal" else m_bwd_base
        ev_use = eval_dev_tuned if scheme == "removal" else eval_dev_base
        try:
            sched = F.run_dense_iterative_schedule(
                model_use, ref_use, svd_dir, sig2, total_att, all_triples, targets, mode, scheme,
                r1_gs=r1_gs, backward_fn=bwd_use, eval_dev_fn=ev_use, strict_tol=not smoke,
            )
        except RuntimeError as exc:
            stop(out_dir, "worker", gpu, f"iterative schedule failed: {exc}")
        iter_out[sname] = {
            "mode": mode,
            "scheme": scheme,
            "targets": sched["targets"],
            "rounds": sched["rounds"],
            "snapshots": {f"{p:.4f}": pack_triples_compact(ts_) for p, ts_ in sched["snapshots"].items()},
            "seconds": round(time.time() - ts, 1),
        }
        log("worker", gpu, f"schedule {sname} done in {iter_out[sname]['seconds']}s "
            f"(final share={sched['rounds'][-1]['share']:.4f}, dev_acc={sched['rounds'][-1]['dev_acc']:.4f})")
    put(out_dir, f"iter-{gpu}.json", iter_out)
    (out_dir / f"stage1-{gpu}.done").write_text(f"{time.time() - t0:.1f}\n")
    log("worker", gpu, "step 1 complete")

    # ---- Step 2: Held-out conditions (logging dense build_seconds on every condition!)
    wait_for(out_dir, "worker", gpu, "sets.sha256")
    sets_obj = get(out_dir, "sets.json")
    digest = hashlib.sha256((out_dir / "sets.json").read_bytes()).hexdigest()
    assert digest == (out_dir / "sets.sha256").read_text().strip(), "sets.sha256 mismatch"
    all_conds = sets_obj["conditions"]
    my_conds = [c for idx, c in enumerate(all_conds) if idx % ng == gpu]
    preds_out, mheld_out, build_secs_out = {}, {}, {}
    t2 = time.time()
    for ci, c in enumerate(my_conds, 1):
        tc = time.time()
        sp = sets_obj["sets"][c["set_name"]]
        direction = c["direction"]
        kind = sp["kind"]

        if kind == "outside":
            # transplant: non-att from F, att from B; removal: non-att from B, att from F
            if direction == "transplant":
                with F.verified_att_edit(tuned, tuned_att):
                    bsec = F.apply_outside_edit(tuned, base_att)
                    pr, lp = predict_and_logprob(tuned, held_ids, held_lab, dev)
            else:
                with F.verified_att_edit(base, base_att):
                    bsec = F.apply_outside_edit(base, tuned_att)
                    pr, lp = predict_and_logprob(base, held_ids, held_lab, dev)
        elif kind == "svd":
            triples = unpack_triples_compact(sp["triples"])
            if direction == "transplant":
                with F.verified_att_edit(base, base_att):
                    bsec = F.apply_svd_edit(base, base_att, svd_dir, triples, sign=+1.0)
                    acc_chk = F.dense_att_norm_accounting(base, base_att, tuned_att, total_att)
                    if not smoke and (acc_chk["books_rel_err"] > 1e-6 or abs(acc_chk["kept_fraction"] - sp["share"]) > 1e-5):
                        stop(out_dir, "worker", gpu, f"accounting failed on {c['name']}: {acc_chk}")
                    pr, lp = predict_and_logprob(base, held_ids, held_lab, dev)
            else:
                with F.verified_att_edit(tuned, tuned_att):
                    bsec = F.apply_svd_edit(tuned, tuned_att, svd_dir, triples, sign=-1.0)
                    acc_chk = F.dense_att_norm_accounting(tuned, base_att, tuned_att, total_att)
                    if not smoke and (acc_chk["books_rel_err"] > 1e-6 or abs(acc_chk["removed_fraction"] - sp["share"]) > 1e-5):
                        stop(out_dir, "worker", gpu, f"accounting failed on {c['name']}: {acc_chk}")
                    pr, lp = predict_and_logprob(tuned, held_ids, held_lab, dev)
        elif kind == "head":
            hs = [tuple(map(int, h)) for h in sp["heads"]]
            if direction == "transplant":
                with F.verified_att_edit(base, base_att):
                    bsec = F.apply_head_edit(base, base_att, tuned_att, hs, "transplant", n_heads)
                    acc_chk = F.dense_att_norm_accounting(base, base_att, tuned_att, total_att)
                    if not smoke and (acc_chk["books_rel_err"] > 1e-6 or abs(acc_chk["kept_fraction"] - sp["share"]) > 1e-5):
                        stop(out_dir, "worker", gpu, f"accounting failed on {c['name']}: {acc_chk}")
                    pr, lp = predict_and_logprob(base, held_ids, held_lab, dev)
            else:
                with F.verified_att_edit(tuned, tuned_att):
                    bsec = F.apply_head_edit(tuned, base_att, tuned_att, hs, "removal", n_heads)
                    acc_chk = F.dense_att_norm_accounting(tuned, base_att, tuned_att, total_att)
                    if not smoke and (acc_chk["books_rel_err"] > 1e-6 or abs(acc_chk["removed_fraction"] - sp["share"]) > 1e-5):
                        stop(out_dir, "worker", gpu, f"accounting failed on {c['name']}: {acc_chk}")
                    pr, lp = predict_and_logprob(tuned, held_ids, held_lab, dev)
        else:
            stop(out_dir, "worker", gpu, f"unknown spec kind: {kind}")

        preds_out[c["name"]] = pr
        mheld_out[c["name"]] = [round(v, 5) for v in lp]
        build_secs_out[c["name"]] = round(bsec, 4)
        extra = " [FIRST_COND_BUILD_TIMING]" if (ci == 1 and gpu == 0) else ""
        log("worker", gpu, f"cond {ci}/{len(my_conds)} {c['name']} acc={accuracy(pr, held_lab):.4f} "
            f"m_held={sum(lp) / len(lp):.4f} build_seconds={bsec:.3f}s total={time.time() - tc:.1f}s{extra}")

    pb0, _ = predict_and_logprob(base, held_ids[:BATCH], held_lab[:BATCH], dev)
    pf0, _ = predict_and_logprob(tuned, held_ids[:BATCH], held_lab[:BATCH], dev)
    assert pb0 == par["base"][:BATCH] and pf0 == par["tuned"][:BATCH], "base/float predictions drifted after Step 2"
    put(out_dir, f"cond-{gpu}.json", {
        "sets_sha256": digest,
        "predictions": preds_out,
        "m_held": mheld_out,
        "build_seconds": build_secs_out,
        "seconds": round(time.time() - t2, 1),
    })
    (out_dir / f"cond-{gpu}.done").write_text(f"{time.time() - t0:.1f}\n")
    log("worker", gpu, f"step 2 complete ({len(my_conds)} conditions in {time.time() - t2:.1f}s)")


# ================================================================================================
# SETS (CPU): gates, 140 (+cap) sets, 208 (+cap) conditions, B2 5-redraw rule
# ================================================================================================
def build_sets_from_scores(
    norms: dict,
    gs_float: Dict[Tuple[int, str], torch.Tensor],
    gs_base: Dict[Tuple[int, str], torch.Tensor],
    gh_float: dict,
    gh_base: dict,
    eap_scores: Dict[F.Head, float],
    iters: dict,
    smoke: bool = False,
) -> Tuple[dict, List[dict], dict]:
    """Pure CPU set builder (separated so offline 524,288-triple stress test calls the exact production code)."""
    nl, nh = norms["layout"]["layers"], norms["layout"]["heads"]
    half_layer = nl // 2
    heads = F.all_heads(nl, nh)
    hnorm = {hparse(k): float(v) for k, v in norms["norm_heads"].items()}
    sig2 = {(int(k.split(".")[0]), k.split(".")[1]): [float(x) for x in v] for k, v in norms["sig2"].items()}
    total_att = float(norms["total_att"])
    all_triples = F.build_selectable_triples(sig2)
    max_single_share = float(norms["max_single_triple"]["share"])

    ord_abs = F.rank_triples(gs_float, all_triples, "abs")
    ord_base_abs = F.rank_triples(gs_base, all_triples, "abs")
    ord_signed = F.rank_triples(gs_float, all_triples, "signed")
    ord_base_signed = F.rank_triples(gs_base, all_triples, "signed")
    ord_sigma = sorted(all_triples, key=lambda t: (-sig2[(t[0], t[1])][t[2]], t[0], F.PROJ_ORDER[t[1]], t[2]))
    ord_eap = F.rank_heads(eap_scores, heads)
    ord_lower = sorted(heads)
    gh_f_s = {hparse(k): float(v) for k, v in gh_float["signed"].items()}
    gh_f_u = {hparse(k): float(v) for k, v in gh_float["absgrad"].items()}
    gh_b_s = {hparse(k): float(v) for k, v in gh_base["signed"].items()}
    ord_gh_abs = F.rank_heads(gh_f_u, heads)
    ord_gh_signed = F.rank_heads(gh_f_s, heads)
    ord_gh_signed_base = F.rank_heads(gh_b_s, heads)

    # Pre-build stratified pools ONCE (huge speedup on 524,288 triples!)
    proj_pools = F.build_bucket_pools(all_triples, lambda t: t[1])
    band_proj_pools = F.build_bucket_pools(all_triples, lambda t: f"{'lower' if t[0] < half_layer else 'upper'}:{t[1]}")

    sets: Dict[str, dict] = {}
    both_dir_sets: List[str] = []
    transplant_only_sets: List[str] = []

    def add_svd(name: str, triples, target_p: float, both_dirs: bool, strict: bool = True, extra: dict | None = None):
        sh = sum(sig2[(li, m)][k] for li, m, k in triples) / total_att
        if strict and not smoke and abs(sh - target_p) > F.TOL + 1e-9:
            raise RuntimeError(f"non-random arm {name} share {sh:.6f} outside {target_p} +- {F.TOL}")
        bk = F.triple_bucket_shares(triples, sig2, total_att, half_layer)
        sets[name] = {
            "kind": "svd",
            "target_p": float(target_p),
            "share": sh,
            "units": len(triples),
            "triples": pack_triples_compact(triples),
            "buckets": bk,
            **(extra or {}),
        }
        (both_dir_sets if both_dirs else transplant_only_sets).append(name)
        return bk

    def add_heads(base_name: str, order, target_p: float, both_dirs: bool = True):
        variants = F.fill_heads(order, hnorm, total_att, target_p)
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
            (both_dir_sets if both_dirs else transplant_only_sets).append(nm)

    iter_map = {
        0.05: [
            ("iter5x1_all", "iter5x1_all", "0.0500"),
            ("iter5x1_all_add", "iter5x1_all_add", "0.0500"),
            ("iter5x1_all_signed", "iter5x1_all_signed", "0.0500"),
            ("iter5x1_all_signed_add", "iter5x1_all_signed_add", "0.0500"),
        ],
        0.10: [
            ("iter2x5_all", "iter5x5_all", "0.1000"),
            ("iter2x5_all_add", "iter5x5_all_add", "0.1000"),
            ("iter2x5_all_signed", "iter5x5_all_signed", "0.1000"),
            ("iter2x5_all_signed_add", "iter5x5_all_signed_add", "0.1000"),
        ],
        0.25: [
            ("iter5x5_all", "iter5x5_all", "0.2500"),
            ("iter5x5_all_add", "iter5x5_all_add", "0.2500"),
            ("iter5x5_all_signed", "iter5x5_all_signed", "0.2500"),
            ("iter5x5_all_signed_add", "iter5x5_all_signed_add", "0.2500"),
        ],
    }

    cap1_active = max_single_share > 0.01
    cap5_active = max_single_share > 0.05
    cap_meta = {"cap1_active": cap1_active, "cap5_active": cap5_active, "max_single_triple_share": max_single_share}

    # 1. Registered budgets: 0.05 (PRIMARY), 0.10 (HEADROOM), 0.25
    for b_idx, p in enumerate(REG_BUDGETS):
        tag = f"{p:.2f}"
        # 4 registered one-shot arms (both directions)
        bk_abs = add_svd(f"one_shot_all@{tag}", F.walk_step(ord_abs, sig2, total_att, p)["taken"], p, True)
        bk_abs_b = add_svd(f"one_shot_all_basegrad@{tag}", F.walk_step(ord_base_abs, sig2, total_att, p)["taken"], p, True)
        bk_sig = add_svd(f"one_shot_all_signed@{tag}", F.walk_step(ord_signed, sig2, total_att, p)["taken"], p, True)
        bk_sig_b = add_svd(f"one_shot_all_signed_basegrad@{tag}", F.walk_step(ord_base_signed, sig2, total_att, p)["taken"], p, True)

        # Automatic matched capped one-shot arms (Transplant ONLY, B1 cap gate)
        if p == 0.05 and cap1_active:
            for nm, ord_ in (
                ("one_shot_all_cap1", ord_abs),
                ("one_shot_all_basegrad_cap1", ord_base_abs),
                ("one_shot_all_signed_cap1", ord_signed),
                ("one_shot_all_signed_basegrad_cap1", ord_base_signed),
            ):
                filt = F.filter_triples_by_cap(ord_, sig2, total_att, 0.01 + F.TOL)
                add_svd(f"{nm}@{tag}", F.walk_step(filt, sig2, total_att, p)["taken"], p, False, extra={"cap_max_share": 0.01 + F.TOL})
        if p in (0.10, 0.25) and cap5_active:
            for nm, ord_ in (
                ("one_shot_all_cap5", ord_abs),
                ("one_shot_all_basegrad_cap5", ord_base_abs),
                ("one_shot_all_signed_cap5", ord_signed),
                ("one_shot_all_signed_basegrad_cap5", ord_base_signed),
            ):
                filt = F.filter_triples_by_cap(ord_, sig2, total_att, 0.05 + F.TOL)
                add_svd(f"{nm}@{tag}", F.walk_step(filt, sig2, total_att, p)["taken"], p, False, extra={"cap_max_share": 0.05 + F.TOL})

        # 4 iterative arms (both directions)
        for arm_name, sched_name, snap_k in iter_map[p]:
            add_svd(f"{arm_name}@{tag}", unpack_triples_compact(iters[sched_name]["snapshots"][snap_k]), p, True)

        # EAP-IG + 5 shared controls + 3 grain diagnostics (both directions)
        add_heads(f"eap@{tag}", ord_eap, p, True)
        for ci in range(3):
            ru = F.unstratified_random_fill_with_redraw(
                all_triples, sig2, total_att, p, base_seed=CTRL_SEED + b_idx * 1000 + ci
            )
            add_svd(
                f"rand_all_{ci}@{tag}", ru["triples"], p, True, strict=False,
                extra={
                    "seed_used": ru["seed_used"],
                    "base_seed": ru["base_seed"],
                    "redraw_attempts": ru["redraw_attempts"],
                    "redraw_log": ru["redraw_log"],
                    "fill_missed": bool(ru["fill_missed"] and not smoke),
                },
            )
        add_svd(f"sigma_all@{tag}", F.walk_step(ord_sigma, sig2, total_att, p)["taken"], p, True)
        add_heads(f"lower@{tag}", ord_lower, p, True)
        add_heads(f"grad_head_abs@{tag}", ord_gh_abs, p, True)
        add_heads(f"grad_head_signed@{tag}", ord_gh_signed, p, True)
        add_heads(f"grad_head_signed_basegrad@{tag}", ord_gh_signed_base, p, True)

        # 24 dedicated matched controls (Transplant ONLY, N1 + B2 5-redraw rule)
        for sel_tag, bk_sel, seed_off in (
            ("abs", bk_abs, 10000),
            ("abs_base", bk_abs_b, 20000),
            ("signed", bk_sig, 30000),
            ("signed_base", bk_sig_b, 40000),
        ):
            for ci in range(3):
                rp = F.stratified_random_fill_with_redraw(
                    proj_pools, bk_sel["by_proj"], sig2, total_att,
                    base_seed=CTRL_SEED + seed_off + b_idx * 1000 + ci,
                    bucket_tol=F.MATCHED_BUCKET_TOL,
                    total_tol=F.MATCHED_TOTAL_TOL,
                    max_bucket_err=F.MATCHED_PROJ_BUCKET_ERR,
                )
                add_svd(
                    f"rand_proj_matched_{sel_tag}_{ci}@{tag}", rp["triples"], bk_sel["total_share"], False, strict=False,
                    extra={
                        "matched_selector_share": bk_sel["total_share"],
                        "max_bucket_abs_err": rp["max_bucket_abs_err"],
                        "seed_used": rp["seed_used"],
                        "base_seed": rp["base_seed"],
                        "redraw_attempts": rp["redraw_attempts"],
                        "redraw_log": rp["redraw_log"],
                        "fill_missed": bool(rp["fill_missed"] and not smoke),
                    },
                )
                rb = F.stratified_random_fill_with_redraw(
                    band_proj_pools, bk_sel["by_band_proj"], sig2, total_att,
                    base_seed=CTRL_SEED + seed_off + 5000 + b_idx * 1000 + ci,
                    bucket_tol=F.MATCHED_BUCKET_TOL,
                    total_tol=F.MATCHED_TOTAL_TOL,
                    max_bucket_err=F.MATCHED_BAND_PROJ_BUCKET_ERR,
                )
                add_svd(
                    f"rand_band_proj_{sel_tag}_{ci}@{tag}", rb["triples"], bk_sel["total_share"], False, strict=False,
                    extra={
                        "matched_selector_share": bk_sel["total_share"],
                        "max_bucket_abs_err": rb["max_bucket_abs_err"],
                        "seed_used": rb["seed_used"],
                        "base_seed": rb["base_seed"],
                        "redraw_attempts": rb["redraw_attempts"],
                        "redraw_log": rb["redraw_log"],
                        "fill_missed": bool(rb["fill_missed"] and not smoke),
                    },
                )

    # 2. Described lower curve point: p = 0.025 (11 sets, both directions)
    tag25 = "0.025"
    add_svd(f"one_shot_all@{tag25}", F.walk_step(ord_abs, sig2, total_att, CURVE_BUDGET)["taken"], CURVE_BUDGET, True)
    add_svd(f"one_shot_all_basegrad@{tag25}", F.walk_step(ord_base_abs, sig2, total_att, CURVE_BUDGET)["taken"], CURVE_BUDGET, True)
    add_svd(f"one_shot_all_signed@{tag25}", F.walk_step(ord_signed, sig2, total_att, CURVE_BUDGET)["taken"], CURVE_BUDGET, True)
    add_svd(f"one_shot_all_signed_basegrad@{tag25}", F.walk_step(ord_base_signed, sig2, total_att, CURVE_BUDGET)["taken"], CURVE_BUDGET, True)
    add_heads(f"eap@{tag25}", ord_eap, CURVE_BUDGET, True)
    add_heads(f"grad_head_abs@{tag25}", ord_gh_abs, CURVE_BUDGET, True)
    add_heads(f"grad_head_signed@{tag25}", ord_gh_signed, CURVE_BUDGET, True)
    add_heads(f"grad_head_signed_basegrad@{tag25}", ord_gh_signed_base, CURVE_BUDGET, True)
    add_heads(f"lower@{tag25}", ord_lower, CURVE_BUDGET, True)
    add_svd(f"sigma_all@{tag25}", F.walk_step(ord_sigma, sig2, total_att, CURVE_BUDGET)["taken"], CURVE_BUDGET, True)
    ru25 = F.unstratified_random_fill_with_redraw(all_triples, sig2, total_att, CURVE_BUDGET, base_seed=CTRL_SEED + 90000)
    add_svd(
        f"rand_all_0@{tag25}", ru25["triples"], CURVE_BUDGET, True, strict=False,
        extra={
            "seed_used": ru25["seed_used"],
            "base_seed": ru25["base_seed"],
            "redraw_attempts": ru25["redraw_attempts"],
            "redraw_log": ru25["redraw_log"],
            "fill_missed": bool(ru25["fill_missed"] and not smoke),
        },
    )

    # 3. Head-grain alignment point: p* = p_c (5 sets, both directions)
    p_star = float(norms["p_star"])
    add_svd("one_shot_all@p*", F.walk_step(ord_abs, sig2, total_att, p_star)["taken"], p_star, True)
    add_svd("one_shot_all_signed@p*", F.walk_step(ord_signed, sig2, total_att, p_star)["taken"], p_star, True)
    add_heads("eap@p*", ord_eap, p_star, True)
    add_heads("grad_head_abs@p*", ord_gh_abs, p_star, True)
    add_heads("grad_head_signed@p*", ord_gh_signed, p_star, True)

    # 4. outside/fixed (1 set, both directions)
    out_share = float(norms["outside_norm"]) / float(norms["total_all"]) if float(norms["total_all"]) > 0 else 0.0
    sets["outside/fixed"] = {
        "kind": "outside",
        "target_p": out_share,
        "share": out_share,
        "units": 1,
    }
    both_dir_sets.append("outside/fixed")

    def priority_key(sname: str, direction: str):
        arm = sname.split("@")[0]
        if arm == "eap":
            p_rank = 0
        elif arm.startswith("one_shot_all"):
            p_rank = 1
        elif arm.startswith("iter"):
            p_rank = 2
        else:
            p_rank = 3
        d_rank = 0 if direction == "transplant" else 1
        return (p_rank, d_rank, sname)

    conditions = []
    for sname in both_dir_sets:
        for d in ("transplant", "removal"):
            conditions.append({"name": f"{d}:{sname}", "direction": d, "set_name": sname})
    for sname in transplant_only_sets:
        conditions.append({"name": f"transplant:{sname}", "direction": "transplant", "set_name": sname})
    conditions.sort(key=lambda c: priority_key(c["set_name"], c["direction"]))
    return sets, conditions, cap_meta


def step_sets(repo: Path, out_dir: Path, ng: int, env: dict):
    smoke = env["smoke"]
    data = load_data(repo, smoke)
    held_lab = data["held_lab"]
    norms = get(out_dir, "norms.json")
    dev = get(out_dir, "dev.json")
    fd_base = get(out_dir, "fd_base.json")
    gh_float = get(out_dir, "grad_head_float.json")
    gh_base = get(out_dir, "grad_head_base.json")
    gs_float = torch.load(out_dir / "grad_float.pt", map_location="cpu", weights_only=False)
    gs_base = torch.load(out_dir / "grad_base.pt", map_location="cpu", weights_only=False)

    nl, nh = norms["layout"]["layers"], norms["layout"]["heads"]
    heads = F.all_heads(nl, nh)

    # Parity & G-gain
    pars = [get(out_dir, f"parity-{g}.json") for g in range(ng)]
    same_unedited = all(p["base"] == pars[0]["base"] and p["tuned"] == pars[0]["tuned"] for p in pars)
    ed = [p["transplant_lower_0.25"] for p in pars if "transplant_lower_0.25" in p]
    same_edited = all(x == ed[0] for x in ed)
    one_gpu = len({p["gpu"] for p in pars}) == 1
    acc_b = accuracy(pars[0]["base"], held_lab)
    acc_f = accuracy(pars[0]["tuned"], held_lab)
    gain = acc_f - acc_b
    g_gain = smoke or (gain >= 0.10)

    # Merge sharded EAP-IG + 100-head faith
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

    patch_ord_100 = sorted(hundred, key=lambda h: (-patch_loss[h], h[0], h[1]))
    eap_ord_100 = sorted(hundred, key=lambda h: (-eap_scores[h], h[0], h[1]))
    t10 = max(1, len(hundred) // 10)
    top10_m = sum(patch_loss[h] for h in eap_ord_100[:t10]) / t10
    bot10_m = sum(patch_loss[h] for h in eap_ord_100[-t10:]) / t10
    sign_checks = {
        "fd_float_ok": dev["fd_sign_float"]["ok"],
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

    rc_dir = HERE.parent / "removal_check" / "results" / "part_a" / "float"
    rc_parity = {}
    if not smoke and (rc_dir / "scores.json").exists():
        rc_sc = json.load(open(rc_dir / "scores.json"))
        rc_eap = {hparse(k.split(":", 1)[1]): float(v) for k, v in rc_sc["eap"].items()}
        rc_parity["eap_spearman_vs_removal_check"] = spearman([eap_scores[h] for h in heads], [rc_eap[h] for h in heads])
        rc_parity["eap_max_abs_diff"] = max(abs(eap_scores[h] - rc_eap[h]) for h in heads)
    if not smoke and (rc_dir / "result.json.gz").exists():
        rc_res = json.load(gzip.open(rc_dir / "result.json.gz", "rt"))
        rc_parity["held_base_token_diffs_vs_rc"] = sum(a != b for a, b in zip(pars[0]["base"], rc_res["base"]))
        rc_parity["held_float_token_diffs_vs_rc"] = sum(a != b for a, b in zip(pars[0]["tuned"], rc_res["tuned"]))
        rc_parity["dev_float_token_diffs_vs_rc"] = sum(a != b for a, b in zip(dev["dev"]["tuned"], rc_res["dev"]["dev"]["tuned"]))

    gates = {
        "g_norm": norms["g_norm"],
        "g_setup": dev["g_setup"],
        "g_gain": g_gain,
        "held": {"acc_base": acc_b, "acc_tuned": acc_f, "gain": gain},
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
            ("one_gpu_model", one_gpu or smoke),
            ("machinery", dev["machinery"]["ok"]),
            ("fd_float_sign", sign_checks["fd_float_ok"]),
            ("fd_base_sign", sign_checks["fd_base_ok"]),
            ("patch_first_gt_0", sign_checks["patch_first_gt_0"] or smoke),
            ("eap_top_gt_bot", sign_checks["eap_top_gt_bot"] or smoke),
        ) if not ok
    ]
    if bad:
        stop(out_dir, "sets", 0, "gates/checks failed: " + ", ".join(bad))

    iters = {}
    for g in range(ng):
        iters.update(get(out_dir, f"iter-{g}.json"))
    assert len(iters) == len(ITER_SCHEDULES), f"missing iterative schedules: got {len(iters)}"

    try:
        sets, conditions, cap_meta = build_sets_from_scores(
            norms, gs_float, gs_base, gh_float, gh_base, eap_scores, iters, smoke=smoke
        )
    except RuntimeError as exc:
        stop(out_dir, "sets", 0, str(exc))

    n_redraws = sum(s.get("redraw_attempts", 0) for s in sets.values())
    n_missed = sum(1 for s in sets.values() if s.get("fill_missed"))

    put(out_dir, "scores.json", {
        "rehearsal": env,
        "svd_grad_float": {f"{li}.{m}": gs_float[(li, m)].tolist() for (li, m) in sorted(gs_float)},
        "svd_grad_base": {f"{li}.{m}": gs_base[(li, m)].tolist() for (li, m) in sorted(gs_base)},
        "head_grad_float_signed": gh_float["signed"],
        "head_grad_float_absgrad": gh_float["absgrad"],
        "head_grad_base_signed": gh_base["signed"],
        "head_grad_base_absgrad": gh_base["absgrad"],
        "eap": {hkey(h): v for h, v in eap_scores.items()},
        "patch_hundred": {hkey(h): v for h, v in patch_loss.items()},
        "contribution_patch_hundred": {hkey(h): v for h, v in cp_loss.items()},
    })
    put(out_dir, "sets.json", {
        "model": "float",
        "rehearsal": env,
        "svd_manifest_sha256": norms["svd_manifest_sha256"],
        "p_star": float(norms["p_star"]),
        "reg_budgets": list(REG_BUDGETS),
        "curve_budget": CURVE_BUDGET,
        "cap_meta": cap_meta,
        "iter_rounds": {k: {rk: rv for rk, rv in v.items() if rk not in ("snapshots", "seconds")} for k, v in sorted(iters.items())},
        "sets": sets,
        "conditions": conditions,
    })
    digest = hashlib.sha256((out_dir / "sets.json").read_bytes()).hexdigest()
    (out_dir / "sets.sha256").write_text(digest + "\n")
    log("sets", 0, f"wrote {len(sets)} sets, {len(conditions)} conditions, sha256={digest[:16]}...; "
        f"cap1={cap_meta['cap1_active']}, cap5={cap_meta['cap5_active']}, redraws={n_redraws}, fill_missed={n_missed}; "
        f"G-faith={g_faith['hundred']:.3f} (cp={g_faith['hundred_contribution_space']:.3f}), cut={g_cut['cut_error']:.5f}")


# ================================================================================================
# FINISH: merge shards -> result.json.gz + COMPLETE
# ================================================================================================
def step_finish(repo: Path, out_dir: Path, ng: int, env: dict):
    data = load_data(repo, env["smoke"])
    sets_obj = get(out_dir, "sets.json")
    digest = (out_dir / "sets.sha256").read_text().strip()
    preds, m_held, build_seconds = {}, {}, {}
    for g in range(ng):
        c = get(out_dir, f"cond-{g}.json")
        assert c["sets_sha256"] == digest, f"worker {g} ran from different sets.json"
        preds.update(c["predictions"])
        m_held.update(c["m_held"])
        build_seconds.update(c["build_seconds"])
    missing = [c["name"] for c in sets_obj["conditions"] if c["name"] not in preds]
    assert not missing, f"missing conditions: {missing[:5]}"

    par0 = get(out_dir, "parity-0.json")
    norms = get(out_dir, "norms.json")
    sets_slim = {
        k: {sk: sv for sk, sv in v.items() if sk not in ("triples", "heads")}
        for k, v in sets_obj["sets"].items()
    }
    res = {
        "model": "float",
        "rehearsal": env,
        "smoke": env["smoke"],
        "plan_design_sha": "8d78859",
        "svd_manifest_sha256": norms["svd_manifest_sha256"],
        "norms": {k: v for k, v in norms.items() if k not in ("norm_heads", "sig2", "svd_file_digests")},
        "gates": get(out_dir, "gates.json"),
        "dev": get(out_dir, "dev.json"),
        "fd_base": get(out_dir, "fd_base.json"),
        "cap_meta": sets_obj["cap_meta"],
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
        "build_seconds": build_seconds,
    }
    tmp = out_dir / ".result.json.gz.tmp"
    with gzip.open(tmp, "wt") as f:
        json.dump(res, f)
    os.replace(tmp, out_dir / "result.json.gz")
    (out_dir / "COMPLETE").write_text(time.strftime("%Y-%m-%d %H:%M:%S UTC\n", time.gmtime()))
    bvals = list(build_seconds.values())
    log("finish", 0, f"COMPLETE: {len(preds)} conditions merged into result.json.gz "
        f"(build_seconds min={min(bvals):.3f}s median={sorted(bvals)[len(bvals)//2]:.3f}s max={max(bvals):.3f}s)")


def main():
    a = parse_args()
    env = F.guard_rehearsal_env(a.allow_rehearsal)
    if os.environ.get("FA_THREADS"):
        torch.set_num_threads(int(os.environ["FA_THREADS"]))
    repo, out_dir = Path(a.repo), Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    svd_dir = a.svd_dir if a.svd_dir is not None else (out_dir / "svd_cache")

    if a.step == "svd_shard":
        step_svd_shard(repo, out_dir, svd_dir, a.gpu, a.n, env)
    elif a.step == "norm":
        step_norm(repo, out_dir, svd_dir, a.n, env)
    elif a.step == "worker":
        step_worker(repo, out_dir, svd_dir, a.gpu, a.n, env)
    elif a.step == "sets":
        step_sets(repo, out_dir, a.n, env)
    elif a.step == "finish":
        step_finish(repo, out_dir, a.n, env)


if __name__ == "__main__":
    main()
