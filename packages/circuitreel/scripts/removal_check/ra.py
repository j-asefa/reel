"""Part A of the removal check for one fine-tune of Llama-7B (PLAN.md, "Part A"). Everything is float32.

    python ra.py REPO OUT MODEL norm                       # step 0: weights only, no forward pass
    python ra.py REPO OUT MODEL worker --gpu I --n N        # one process a GPU: parity, its share of step 1, then its conditions
    python ra.py REPO OUT MODEL sets                       # no GPU: gates, sign checks, orders, sets, the condition list
    python ra.py REPO OUT MODEL finish                     # no GPU: merge into result.json and write COMPLETE

REPO is a checkout of Nix07/finetuning at the pinned commit; MODEL is ``float`` or ``goat``; files go to OUT/MODEL.
The node driver (``ra8.sh``) runs ``norm``, starts the workers, runs ``sets`` when every worker has written its
step-1 file, and ``finish`` when every worker has written its conditions. A worker that finds OUT/MODEL/STOP exits.
With RA_SMOKE=1 small random models stand in for the 7B ones: that checks the code and measures nothing.
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import removal_lib as L  # noqa: E402
from circuitreel import attribution as A  # noqa: E402
from circuitreel import weightswap as W  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("repo")
ap.add_argument("out")
ap.add_argument("model", choices=["float", "goat"])
ap.add_argument("step", choices=["norm", "worker", "sets", "finish", "helper"])
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--n", type=int, default=1)
a = ap.parse_args()
REPO, MODEL, GPU, NG = Path(a.repo), a.model, a.gpu, a.n
OUT = Path(a.out) / MODEL
OUT.mkdir(parents=True, exist_ok=True)
SMOKE = bool(os.environ.get("RA_SMOKE"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
BASE_ID, FLOAT_ID, GOAT_ID = "huggyllama/llama-7b", "nikhil07prakash/float-7b", "tiedong/goat-lora-7b"
N_DEV, HELD_TO = (28, 140) if SMOKE else (500, 7000)
BATCH, EAP_BATCH, EAP_M, SEED = 64, 32, 20, 20261201
SHARES, LOW, HIGH, FALLBACK = (0.05, 0.10, 0.25, 0.50), 0.05, 0.50, 0.25
EXPECT = {"float": (0.656, 0.824, 0.818), "goat": (0.656, 0.822, 0.816)}        # B, the fine-tune, the VF+PT patch into B (cmap_check)
HEADS_SHARE = 0.994999                                                          # cmap_check's share of FLoat's change in heads
WAIT_SETS = 1800


def log(*x):
    print(time.strftime("%H:%M:%S", time.gmtime()), f"[{MODEL} {a.step}{'' if a.step != 'worker' else ' ' + str(GPU)}]", *x, flush=True)


def put(name, obj):
    tmp = OUT / (name + ".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.rename(OUT / name)


def get(name):
    return json.loads((OUT / name).read_text())


def stop(reason):
    (OUT / "STOP").write_text(reason + "\n")
    log("STOP:", reason)
    sys.exit(5)


def kname(k):
    return ":".join(str(x) for x in k)


def kparse(s):
    p = s.split(":")
    return (p[0], int(p[1]), int(p[2])) + ((p[3],) if len(p) > 3 else ())


# ------------------------------------------------------------------------------------------------ data
from transformers import LlamaForCausalLM, LlamaTokenizer  # noqa: E402
import transformers  # noqa: E402

tok = LlamaTokenizer.from_pretrained("hf-internal-testing/llama-tokenizer", padding_side="right")
tok.pad_token_id = tok.eos_token_id
all_rows = [json.loads(x) for x in open(REPO / "data" / "dataset.jsonl", encoding="utf-8")]
context = lambda r: r["sentence"].split(". ")[0]                      # noqa: E731  seven tasks share a context
label_of = lambda r: r["sentence"].split(" ")[-1][:-1]                 # noqa: E731
prompt_of = lambda r: " ".join(r["sentence"].split(" ")[:-1])          # noqa: E731
dev_rows = all_rows[:N_DEV]
dev_ctx = {context(r) for r in dev_rows}
held_all = all_rows[N_DEV:HELD_TO]
held_rows = [r for r in held_all if context(r) not in dev_ctx]         # dropped before batches are fixed
DROPPED = len(held_all) - len(held_rows)


def encode(rows):
    enc = [tok.encode(label_of(r)) for r in rows]
    assert all(len(e) == 2 for e in enc), "a label is not one token"
    ids = [tok(prompt_of(r))["input_ids"] for r in rows]
    assert len({len(i) for i in ids}) == 1, "the prompts are not of one length"
    return torch.tensor(ids), torch.tensor([e[1] for e in enc])


dev_ids, dev_lab = encode(dev_rows)
held_ids, held_lab = encode(held_rows)
assert dev_ids.shape[1] == held_ids.shape[1], "development and held-out prompts differ in length"
if not SMOKE:
    assert dev_ids.shape[1] == 54, f"prompts are {dev_ids.shape[1]} tokens, not 54"
LAST = dev_ids.shape[1] - 1
_objects = {}
for r in all_rows:
    _objects.setdefault(context(r), set()).add(tok.encode(label_of(r))[1])
_cid = {}
held_ctx = [_cid.setdefault(context(r), len(_cid)) for r in held_rows]
held_objects = [sorted(_objects[context(r)]) for r in held_rows]


# ------------------------------------------------------------------------------------------------ models
def load_base():
    if SMOKE:
        from transformers import LlamaConfig
        torch.manual_seed(1)
        return LlamaForCausalLM(LlamaConfig(vocab_size=32000, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                                            num_key_value_heads=4, max_position_embeddings=256)).to(DEV).eval()
    return LlamaForCausalLM.from_pretrained(BASE_ID, torch_dtype=torch.float32).to(DEV).eval()


def _att(model, layer, proj):
    return getattr(model.model.layers[layer].self_attn, proj).weight


def load_tuned(base, product=True):
    """``(model, override)``: the fine-tune, and for Goat its weight change as the adapter's own scaled product in
    float64 on the CPU, keyed by ``id`` of the fine-tune's parameter (PLAN.md, "Pins"). ``product=False`` skips the
    products (a worker that computes no score or norm does not need them)."""
    if SMOKE:
        import copy
        m = copy.deepcopy(base)
        g = torch.Generator().manual_seed(2 if MODEL == "float" else 3)
        over = {}
        with torch.no_grad():
            for li in range(len(m.model.layers)):
                for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    w = _att(m, li, proj)
                    if MODEL == "goat":                        # a low-rank product, as a LoRA
                        d = (torch.randn(w.shape[0], 4, generator=g, dtype=torch.float64) @ torch.randn(4, w.shape[1], generator=g, dtype=torch.float64)) * 0.02 * float(w.std())
                        over[id(w)] = d
                        w.add_(d.to(w.device, w.dtype))
                    else:
                        w.add_((0.5 * float(w.std()) * torch.randn(w.shape, generator=g)).to(w.device))
            if MODEL == "float":
                w = m.model.layers[0].mlp.up_proj.weight       # a little outside attention, as FLoat has
                w.add_((0.02 * float(w.std()) * torch.randn(w.shape, generator=g)).to(w.device))
        return m.eval(), (over if MODEL == "goat" else None)
    if MODEL == "float":
        return LlamaForCausalLM.from_pretrained(FLOAT_ID, torch_dtype=torch.float32).to(DEV).eval(), None
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    src = Path(snapshot_download(GOAT_ID))
    clean = OUT / f"goat_adapter_{a.step}_{GPU}"              # the adapter was saved by an old peft: keep the fields peft still reads
    clean.mkdir(exist_ok=True)
    cfg = json.load(open(src / "adapter_config.json"))
    keep = ("base_model_name_or_path", "bias", "fan_in_fan_out", "inference_mode", "lora_alpha", "lora_dropout", "modules_to_save",
            "peft_type", "r", "target_modules", "task_type")
    json.dump({k: cfg[k] for k in keep if k in cfg} | {"base_model_name_or_path": BASE_ID}, open(clean / "adapter_config.json", "w"))
    if not (clean / "adapter_model.bin").exists():
        os.symlink(src / "adapter_model.bin", clean / "adapter_model.bin")
    m = LlamaForCausalLM.from_pretrained(BASE_ID, torch_dtype=torch.float32).to(DEV)
    m = PeftModel.from_pretrained(m, str(clean), torch_dtype=torch.float32).merge_and_unload().eval()
    if not product:
        return m, None
    sd = torch.load(src / "adapter_model.bin", map_location="cpu")
    assert not cfg.get("fan_in_fan_out"), "the adapter stores its weights transposed"
    scale, over = cfg["lora_alpha"] / cfg["r"], {}
    for name, wa in sd.items():
        if "lora_A" not in name:
            continue
        parts = name.split(".")
        li, proj = int(parts[parts.index("layers") + 1]), parts[parts.index("self_attn") + 1]
        wb = sd[name.replace("lora_A", "lora_B")]
        w = _att(m, li, proj)
        over[id(w)] = (wb.double() @ wa.double()) * scale
        if li in (0, len(m.model.layers) - 1):                 # the merged weight is the base plus this product, to float32's rounding
            gap = float((w.detach().double().cpu() - _att(base, li, proj).detach().double().cpu() - over[id(w)]).abs().max())
            assert gap < 1e-5, f"the merged weight is not base plus the adapter's product (layer {li} {proj}: {gap})"
    assert len(over) == 4 * len(m.model.layers), f"the adapter has {len(over)} products, not one per attention projection"
    return m, over


def freeze(*models):
    for m in models:
        for p in m.parameters():
            p.requires_grad_(False)


# ------------------------------------------------------------------------------------------------ measurements
@torch.no_grad()
def predict(model, ids, batch=BATCH):
    """The top token at the last position for each task. Batches are fixed by task index."""
    out = []
    for i in range(0, ids.shape[0], batch):
        out += model(input_ids=ids[i:i + batch].to(DEV)).logits[:, -1].float().argmax(-1).cpu().tolist()
    return out


def acc(pred, lab):
    return sum(int(p == int(t)) for p, t in zip(pred, lab)) / len(pred)


def m_backward(model, idx):
    """Backpropagates ``sum over the tasks in idx of log P(label) / N_DEV`` (so parts of the set add up to ``M``)."""
    for i in range(0, len(idx), BATCH):
        part = idx[i:i + BATCH]
        lg = model(input_ids=dev_ids[part].to(DEV)).logits[:, -1].float()
        lab = dev_lab[part].to(DEV)
        ((lg.gather(-1, lab[:, None]).squeeze(-1) - lg.logsumexp(-1)).sum() / N_DEV).backward()


@torch.no_grad()
def m_per_task(model, ids, lab):
    lg = model(input_ids=ids.to(DEV)).logits[:, -1].float()
    return (lg.gather(-1, lab.to(DEV)[:, None]).squeeze(-1) - lg.logsumexp(-1)).cpu()


def o_proj(model, layer):
    return model.model.layers[layer].self_attn.o_proj


@torch.no_grad()
def last_token_patch(host, donor, heads, ids):
    """cmap_check's output patch for the Value Fetcher and Position Transmitter groups: the heads' outputs (the inputs
    of ``o_proj``) at the last position come from ``donor`` on the same batch. Batches of 8, as the authors ran it."""
    nh = host.config.num_attention_heads
    by_layer = {}
    for layer, h in heads:
        by_layer.setdefault(int(layer), []).append(int(h))
    out = []
    for i in range(0, ids.shape[0], 8):
        x = ids[i:i + 8].to(DEV)
        cache = {}
        grab = [o_proj(donor, layer).register_forward_pre_hook(lambda mod, args, layer=layer: cache.__setitem__(layer, args[0].detach())) for layer in by_layer]
        donor(input_ids=x)
        for g in grab:
            g.remove()

        def edit(mod, args, layer):
            y = args[0].clone()
            b, t, _ = y.shape
            y4, src = y.view(b, t, nh, -1), cache[layer].reshape(b, t, nh, -1)
            for h in by_layer[layer]:
                y4[:, t - 1, h] = src[:, t - 1, h]
            return (y,)
        hooks = [o_proj(host, layer).register_forward_pre_hook(lambda mod, args, layer=layer: edit(mod, args, layer)) for layer in by_layer]
        try:
            out += host(input_ids=x).logits[:, -1].float().argmax(-1).cpu().tolist()
        finally:
            for h in hooks:
                h.remove()
    return out


@torch.no_grad()
def contribution_patch(host, donor, heads):
    """For each head alone, the loss of ``M`` when its contribution to the stream in the host, ``W_o(host) a(host)``,
    is replaced by the donor's, ``W_o(donor) a(donor)``, at every position: the space EAP-IG scores in."""
    nh = host.config.num_attention_heads
    hd = o_proj(host, 0).weight.shape[1] // nh
    loss = {h: 0.0 for h in heads}
    layers = sorted({h[0] for h in heads})
    for i in range(0, N_DEV, BATCH):
        ids, lab = dev_ids[i:i + BATCH], dev_lab[i:i + BATCH]
        cache = {}
        grab = [o_proj(donor, layer).register_forward_pre_hook(lambda mod, args, layer=layer: cache.__setitem__(layer, args[0].detach())) for layer in layers]
        donor(input_ids=ids.to(DEV))
        for g in grab:
            g.remove()
        clean = m_per_task(host, ids, lab)
        for layer, h in heads:
            rows = slice(h * hd, (h + 1) * hd)
            wd, wh = o_proj(donor, layer).weight[:, rows], o_proj(host, layer).weight[:, rows]

            def swap(mod, args, out, layer=layer, rows=rows, wd=wd, wh=wh):
                return out + cache[layer][..., rows] @ wd.T - args[0][..., rows] @ wh.T
            hk = o_proj(host, layer).register_forward_hook(swap)
            try:
                loss[(layer, h)] += float((clean - m_per_task(host, ids, lab)).sum()) / N_DEV
            finally:
                hk.remove()
    return loss


def head_groups():
    """The groups ``cmap_check/crun.py`` patches: the DCM subsets for three and the circuit file's Structure Reader."""
    if SMOKE:
        return {"value_fetcher": [[2, 0], [3, 1], [3, 2]], "pos_transmitter": [[2, 1]], "pos_detector": [[1, 0], [1, 3]], "struct_reader": [[0, 2]]}
    circuit = json.load(open(REPO / "experiment_1" / "results" / "circuits" / f"{MODEL}_circuit.json"))
    g = {}
    for group, des in (("value_fetcher", "object_value"), ("pos_transmitter", "positional"), ("pos_detector", "positional")):
        line = open(REPO / "experiment_2" / "results" / "DCM" / f"{MODEL}_circuit" / group / des / "0.01.txt").readlines()[0]
        g[group] = json.loads(line.split(": ")[1])
    g["struct_reader"] = circuit["struct_reader"]
    return g


def outside_parameters(host, donor):
    """``[(host parameter, donor parameter)]`` for everything that is not an attention projection."""
    inside = {id(p) for p in L.unit_parameters(host, L.head_keys(host))}
    return [(p, q) for p, q in zip(host.parameters(), donor.parameters()) if id(p) not in inside]


class moved_outside:
    """Run the block with the host's outside-attention parameters set to the donor's, then put them back."""

    def __init__(self, host, donor):
        self.pairs = outside_parameters(host, donor)

    def __enter__(self):
        with torch.no_grad():
            self.saved = [p.detach().clone() for p, _ in self.pairs]
            for p, q in self.pairs:
                p.copy_(q)

    def __exit__(self, *exc):
        with torch.no_grad():
            for (p, _), old in zip(self.pairs, self.saved):
                p.copy_(old)


# ================================================================================================ step 0
def step_norm():
    base = load_base()
    tuned, over = load_tuned(base)
    freeze(base, tuned)
    heads, sl = L.head_keys(tuned), L.slice_keys(tuned)
    nh, ns = L.norms(tuned, base, heads, over), L.norms(tuned, base, sl, over)
    total = sum(nh.values())
    lay = W.layout(tuned)
    res = {"model": MODEL, "smoke": SMOKE, "layout": lay, "total": total, "dropped_held_out_tasks": DROPPED,
           "tokens": int(dev_ids.shape[1]), "dev_tasks": N_DEV, "held_tasks": len(held_rows), "held_contexts": len(_cid),
           "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0) if DEV == "cuda" else None,
                        "cudnn": torch.backends.cudnn.version() if DEV == "cuda" else None},
           "authors_commit": os.popen(f"git -C {REPO} rev-parse HEAD 2>/dev/null").read().strip()}
    outside = sum(float((p.double() - q.double()).pow(2).sum()) for p, q in outside_parameters(tuned, base))
    if MODEL == "goat":
        res["share_in_heads"] = 1.0 if outside == 0.0 else total / (total + outside)
        res["g_norm"] = outside == 0.0                        # the merged model equals B bit for bit outside attention
    else:
        whole = sum(float((p.double() - q.double()).pow(2).sum()) for p, q in zip(tuned.parameters(), base.parameters()))
        res["share_in_heads"] = total / whole
        res["g_norm"] = SMOKE or abs(res["share_in_heads"] - HEADS_SHARE) <= 0.001
    half = lay["layers"] // 2
    res["by_layer"] = [sum(nh[("h", layer, h)] for h in range(lay["heads"])) / total for layer in range(lay["layers"])]
    res["by_projection"] = {p: sum(v for k, v in ns.items() if k[3] == p) / total for p in "qkvo"}
    res["share_lower_half"] = sum(res["by_layer"][:half])
    groups = head_groups()
    raw = [tuple(h) for g in groups.values() for h in g]
    cmap = sorted(set(raw))
    vfpt = sorted({tuple(h) for g in ("value_fetcher", "pos_transmitter") for h in groups[g]})
    res["cmap"] = {"groups": groups, "raw": len(raw), "unique": len(cmap), "heads": cmap, "vfpt": vfpt}
    res["p_c"] = sum(nh[("h",) + h] for h in cmap) / total
    res["p_vfpt"] = sum(nh[("h",) + h] for h in vfpt) / total
    res["fallback"] = not (LOW <= res["p_c"] <= HIGH)
    res["p_star"] = FALLBACK if res["fallback"] else res["p_c"]
    res["lower_fits_in_p_star"] = res["share_lower_half"] <= res["p_star"]
    res["largest_heads"] = [[kname(k), nh[k] / total] for k in L.order_by(nh)[:10]]
    res["norm_heads"] = {kname(k): v for k, v in nh.items()}
    res["norm_slices"] = {kname(k): v for k, v in ns.items()}
    put("norms.json", res)
    log(f"share in heads {res['share_in_heads']:.6f} (G-norm {'passes' if res['g_norm'] else 'FAILS'}); p_c {res['p_c']:.4f}; p* {res['p_star']:.4f}"
        f"{' (fallback)' if res['fallback'] else ''}; lower half {res['share_lower_half']:.4f}; cmap {len(raw)} raw, {len(cmap)} unique; dropped {DROPPED}")
    if not res["g_norm"]:
        stop("G-norm failed")


# ================================================================================================ the worker
def lower_order(heads):
    return sorted(heads, key=lambda k: (k[1], k[2]))


def patch_workers():
    """The workers that measure single-head patches: with four or more, the first two are left to the gradient and to
    EAP-IG, which take as long as a share of the patches."""
    return list(range(2, NG)) if NG >= 4 else list(range(NG))


def condition_workers():
    """The workers that run held-out conditions: with four or more, the first is left to the arithmetic rows."""
    return list(range(1, NG)) if NG >= 4 else list(range(NG))


def mine_of(items, workers):
    return [x for i, x in enumerate(items) if GPU in workers and i % len(workers) == workers.index(GPU)]


def wait_for(name, seconds):
    waited = 0
    while not (OUT / name).exists():
        if (OUT / "STOP").exists():
            log("STOP file: exiting")
            sys.exit(5)
        time.sleep(2)
        waited += 2
        if waited > seconds:
            log(f"{name} never arrived")
            sys.exit(7)


def step_worker():
    t0 = time.time()
    base = load_base()
    tuned, over = load_tuned(base, product=GPU == 0)          # only the first worker computes the gradient's products
    freeze(base, tuned)
    if DEV == "cuda":
        log("loaded on", torch.cuda.get_device_name(0), f"in {time.time() - t0:.0f}s")
    wait_for("norms.json", 1800)                               # step 0 is written before any model runs a forward pass
    norms = get("norms.json")
    heads = L.head_keys(tuned)
    nh = {kparse(k): v for k, v in norms["norm_heads"].items()}
    total = norms["total"]

    # ---- parity: the unedited models on the held-out set, on every GPU; one edited condition on the first two
    par = {"gpu": torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu", "base": predict(base, held_ids), "tuned": predict(tuned, held_ids)}
    if GPU < 2:
        keys = L.fill(lower_order(heads), nh, total, 0.25)[0]["keys"]
        with L.reverted(tuned, base, keys):
            par["lower@0.25"] = predict(tuned, held_ids)
    put(f"parity-{GPU}.json", par)
    log(f"parity written: base {acc(par['base'], held_lab):.4f}, tuned {acc(par['tuned'], held_lab):.4f}")

    # ---- step 1
    if GPU == 0:
        step1_dev(base, tuned, over, heads)
    if GPU == 1 % NG:
        step1_eap(base, tuned, heads)
    mine = mine_of(heads, patch_workers())
    loss = {k: 0.0 for k in mine}
    t1 = time.time()
    for i in range(0, N_DEV, BATCH):
        ids, lab = dev_ids[i:i + BATCH], dev_lab[i:i + BATCH]
        last = torch.full((ids.shape[0],), LAST)
        eff = A.output_patch(tuned, base, ids, last, lab, [[(k[1], k[2])] for k in mine])["effect"]
        for j, k in enumerate(mine):
            loss[k] += -float(eff[:, j].sum()) / N_DEV
    put(f"patch-{GPU}.json", {kname(k): v for k, v in loss.items()})
    (OUT / f"stage1-{GPU}.done").write_text(f"{time.time() - t0:.0f}\n")
    log(f"{len(mine)} single-head patches in {time.time() - t1:.0f}s; step 1 done")

    # ---- wait for the sets, then this GPU's conditions
    wait_for("sets.sha256", WAIT_SETS)
    sets = get("sets.json")
    digest = hashlib.sha256((OUT / "sets.json").read_bytes()).hexdigest()
    conds = mine_of(sets["conditions"], condition_workers())
    out, t2 = {"sets_sha256": digest, "predictions": {}}, time.time()
    for c in conds:
        if c["keys"] == "outside":
            host, donor = (tuned, base) if c["direction"] == "removal" else (base, tuned)
            with moved_outside(host, donor):
                out["predictions"][c["name"]] = predict(host, held_ids)
            continue
        keys = [kparse(k) for k in c["keys"]]
        host, donor = (tuned, base) if c["direction"] == "removal" else (base, tuned)
        with L.reverted(host, donor, keys):
            out["predictions"][c["name"]] = predict(host, held_ids)
    out["seconds"] = round(time.time() - t2, 1)
    assert predict(tuned, held_ids[:BATCH]) == par["tuned"][:BATCH] and predict(base, held_ids[:BATCH]) == par["base"][:BATCH], "a model was not restored"
    put(f"cond-{GPU}.json", out)
    log(f"{len(conds)} conditions in {out['seconds']}s")
    if GPU == 0 and MODEL == "float":
        try:
            put("arithmetic.json", arithmetic(base, tuned, sets))
        except Exception as e:      # noqa: BLE001  description only: its failure does not make the model incomplete
            put("arithmetic.json", {"not_run": repr(e)[:500]})
            log("arithmetic not run:", repr(e)[:300])
    (OUT / f"cond-{GPU}.done").write_text(f"{time.time() - t0:.0f}\n")


def step1_dev(base, tuned, over, heads):
    t0 = time.time()
    res = {}
    pb, pt = predict(base, dev_ids), predict(tuned, dev_ids)
    vfpt = [tuple(h) for h in get("norms.json")["cmap"]["vfpt"]]
    pp = last_token_patch(base, tuned, vfpt, dev_ids)
    res["dev"] = {"base": pb, "tuned": pt, "vfpt_patch": pp, "acc_base": acc(pb, dev_lab), "acc_tuned": acc(pt, dev_lab), "acc_vfpt_patch": acc(pp, dev_lab)}
    eb, et, ep = EXPECT[MODEL]
    res["g_setup"] = SMOKE or (abs(res["dev"]["acc_base"] - eb) <= 0.01 and abs(res["dev"]["acc_tuned"] - et) <= 0.01 and abs(res["dev"]["acc_vfpt_patch"] - ep) <= 0.02)
    # machinery: the identities of "Gates and machinery"
    with L.reverted(tuned, base, heads):
        all_heads = predict(tuned, dev_ids)
        with moved_outside(tuned, base):
            everything = predict(tuned, dev_ids)
    with moved_outside(base, tuned):
        other_side = predict(base, dev_ids)
    res["machinery"] = {"all_heads_reverted_equals_base_with_tuned_outside": all_heads == other_side, "everything_reverted_equals_base": everything == pb,
                        "restored": predict(tuned, dev_ids) == pt and predict(base, dev_ids) == pb}
    if MODEL == "goat":
        res["machinery"]["all_heads_reverted_equals_base"] = all_heads == pb
    if DEV == "cuda":                                          # printed once under bf16 beside float32; never a gate
        with torch.autocast("cuda", dtype=torch.bfloat16):
            res["bf16"] = {"dev_base": acc(predict(base, dev_ids), dev_lab), "dev_tuned": acc(predict(tuned, dev_ids), dev_lab),
                           "dev_vfpt_patch": acc(last_token_patch(base, tuned, vfpt, dev_ids), dev_lab),
                           "held_base": acc(predict(base, held_ids), held_lab), "held_tuned": acc(predict(tuned, held_ids), held_lab)}
    # the gradient, in two parts that add up: tasks the fine-tune answers correctly, and the rest
    sl = L.slice_keys(tuned)
    right = [i for i in range(N_DEV) if pt[i] == int(dev_lab[i])]
    wrong = [i for i in range(N_DEV) if pt[i] != int(dev_lab[i])]
    parts = {}
    for name, idx in (("right", right), ("wrong", wrong)):
        if not idx:                                            # no task on this side: its part of the score is zero
            parts[name] = (({k: 0.0 for k in heads}, {k: 0.0 for k in heads}),)
            continue
        with L.gradients(tuned, heads, lambda idx=idx: m_backward(tuned, idx)):
            parts[name] = (L.products(tuned, base, heads, over),)
    # the unsigned score is not additive over tasks: it is taken from the gradient of the whole of M
    with L.gradients(tuned, heads, lambda: m_backward(tuned, list(range(N_DEV)))):
        (sh, uh), (ss, us) = L.products(tuned, base, heads, over), L.products(tuned, base, sl, over)
    res["grad"] = {kname(k): v for k, v in sh.items()}
    res["absgrad"] = {kname(k): v for k, v in uh.items()}
    res["grad_slice"] = {kname(k): v for k, v in ss.items()}
    res["absgrad_slice"] = {kname(k): v for k, v in us.items()}
    whole = sum(sh.values())
    res["grad_from_right_tasks"] = {"right_tasks": len(right), "sum_right": sum(parts["right"][0][0].values()), "sum_wrong": sum(parts["wrong"][0][0].values()),
                                    "sum_all": whole, "share_right": sum(parts["right"][0][0].values()) / whole if whole else None}
    res["seconds"] = round(time.time() - t0, 1)
    put("dev.json", res)
    log(f"dev: base {res['dev']['acc_base']:.4f} tuned {res['dev']['acc_tuned']:.4f} VF+PT patch {res['dev']['acc_vfpt_patch']:.4f}; "
        f"G-setup {res['g_setup']}; machinery {res['machinery']}; {res['seconds']}s")


def step1_eap(base, tuned, heads):
    t0 = time.time()
    lay = W.layout(tuned)
    tot, cut, off, n = torch.zeros(lay["layers"], lay["heads"], dtype=torch.float64), [], [], 0
    m_base, batch, i = 0.0, EAP_BATCH, 0
    while i < N_DEV:
        ids, lab = dev_ids[i:i + batch], dev_lab[i:i + batch]
        last = torch.full((ids.shape[0],), LAST)
        try:
            r = A.eap_ig(tuned, base, ids, last, lab, m=EAP_M)
        except torch.OutOfMemoryError:                         # every score is per prompt: a smaller batch gives the same ones
            if batch <= 4:
                raise
            batch //= 2
            torch.cuda.empty_cache()
            log(f"EAP-IG ran out of memory: batch {batch}")
            continue
        i += ids.shape[0]
        tot += r["out_head"].double().sum(0).cpu()
        cut.append((float(r["cut_error"]), ids.shape[0]))
        mb = m_per_task(base, ids, lab)
        off.append(float((mb - r["donor_final"].float().cpu()).abs().sum()))
        m_base += float(mb.sum())
        n += ids.shape[0]
    out_head = tot / n
    rng = random.Random(SEED)
    hundred = rng.sample([(k[1], k[2]) for k in heads], min(100, len(heads)))
    res = {"m": EAP_M, "batch": batch, "out_head": {kname(k): float(out_head[k[1], k[2]]) for k in heads},
           "cut_error_mean": sum(c * b for c, b in cut) / n, "cut_error_max": max(c for c, _ in cut),
           "abs_m_base_minus_donor_final": sum(off) / n, "hundred": [list(h) for h in hundred]}
    res["contribution_patch"] = {kname(("h",) + h): v for h, v in contribution_patch(tuned, base, hundred).items()}
    res["seconds"] = round(time.time() - t0, 1)
    put("eap.json", res)
    log(f"EAP-IG: cut error {res['cut_error_mean']:.4f} (max {res['cut_error_max']:.4f}); {res['seconds']}s")


def arithmetic(base, tuned, sets):
    """Teacher-forced loss on the outputs of the 2,000 held-out arithmetic examples ``../layer_bands/lrun.py`` uses,
    for B, the fine-tune and five of its removal models. Description only."""
    if SMOKE:
        rng = random.Random(0)
        data = [{"instruction": f"What is {x}+{y}?", "output": f"{x} + {y} = {x + y}"} for x, y in ((rng.randint(1, 999), rng.randint(1, 999)) for _ in range(16))]
        rev = "smoke"
    else:
        from datasets import load_dataset
        from huggingface_hub import HfApi, hf_hub_download
        rev = HfApi().dataset_info("tiedong/goat").sha
        d = load_dataset("json", data_files=hf_hub_download("tiedong/goat", "dataset.json", repo_type="dataset", revision=rev))["train"].shuffle(seed=0)
        data = [d[i] for i in range(len(d) - 2000, len(d))]
    atok = LlamaTokenizer.from_pretrained("hf-internal-testing/llama-tokenizer")
    atok.pad_token_id = 0
    rows = []
    for d in data:
        full = atok(f"{d['instruction']}\nAnswer: {d['output']}", truncation=True, max_length=512)["input_ids"]
        if full[-1] != atok.eos_token_id and len(full) < 512:
            full.append(atok.eos_token_id)
        n = len(atok(f"{d['instruction']}\nAnswer: ", truncation=True, max_length=512)["input_ids"])
        rows.append((full, n))
    rows.sort(key=lambda r: len(r[0]))

    @torch.no_grad()
    def loss(model):
        tot, cnt = 0.0, 0
        for i in range(0, len(rows), 32):
            part = rows[i:i + 32]
            m = max(len(r[0]) for r in part)
            ids = torch.tensor([r[0] + [0] * (m - len(r[0])) for r in part], device=DEV)
            att = torch.tensor([[1] * len(r[0]) + [0] * (m - len(r[0])) for r in part], device=DEV)
            lp = model(input_ids=ids, attention_mask=att).logits[:, :-1].float().log_softmax(-1)
            tgt = ids[:, 1:]
            mask = torch.zeros_like(tgt, dtype=torch.bool)
            for j, r in enumerate(part):
                mask[j, r[1] - 1:len(r[0]) - 1] = True          # the output tokens only
            tot += float(-(lp.gather(-1, tgt[..., None]).squeeze(-1) * mask).sum())
            cnt += int(mask.sum())
        return tot / cnt
    res = {"dataset_revision": rev, "examples": len(rows), "loss": {"base": loss(base), "tuned": loss(tuned)}}
    for c in sets["conditions"]:
        if c["direction"] == "removal" and c["name"] in sets["arithmetic"]:
            with L.reverted(tuned, base, [kparse(k) for k in c["keys"]]):
                res["loss"][c["name"]] = loss(tuned)
    return res


# ================================================================================================ the sets
def spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a_ - mx) * (b_ - my) for a_, b_ in zip(rx, ry))
    den = (sum((a_ - mx) ** 2 for a_ in rx) * sum((b_ - my) ** 2 for b_ in ry)) ** 0.5
    return num / den if den else 0.0


def step_sets():
    norms, dev, eap = get("norms.json"), get("dev.json"), get("eap.json")
    lay = norms["layout"]
    heads = [("h", layer, h) for layer in range(lay["layers"]) for h in range(lay["heads"])]
    nh = {kparse(k): v for k, v in norms["norm_heads"].items()}
    ns = {kparse(k): v for k, v in norms["norm_slices"].items()}
    total = norms["total"]
    # parity: identical predicted tokens on every GPU, unedited and (on the first two) edited
    par = [get(f"parity-{g}.json") for g in range(NG)]
    same = all(p["base"] == par[0]["base"] and p["tuned"] == par[0]["tuned"] for p in par)
    edited = [p["lower@0.25"] for p in par if "lower@0.25" in p]
    same_edited = all(e == edited[0] for e in edited)
    one_gpu = len({p["gpu"] for p in par}) == 1
    gain = acc(par[0]["tuned"], held_lab) - acc(par[0]["base"], held_lab)
    res = {"parity": {"unedited_identical": same, "edited_identical": same_edited, "edited_on": len(edited), "one_gpu_model": one_gpu, "gpus": sorted({p["gpu"] for p in par})},
           "held": {"acc_base": acc(par[0]["base"], held_lab), "acc_tuned": acc(par[0]["tuned"], held_lab), "gain": gain}, "g_gain": SMOKE or gain >= 0.10,
           "g_setup": dev["g_setup"], "machinery": dev["machinery"]}
    patch = {}
    for g in range(NG):
        patch.update({kparse(k): v for k, v in get(f"patch-{g}.json").items()})          # a worker with no share wrote an empty file
    assert len(patch) == len(heads), "a head's patch is missing"
    grad = {kparse(k): v for k, v in dev["grad"].items()}
    absgrad = {kparse(k): v for k, v in dev["absgrad"].items()}
    gslice = {kparse(k): v for k, v in dev["grad_slice"].items()}
    eap_s = {kparse(k): -v for k, v in eap["out_head"].items()}      # the predicted loss of M when the head's output is B's
    scores = {"grad": grad, "absgrad": absgrad, "eap": eap_s, "patch": patch, "mag": nh}
    orders = {name: L.order_by(s) for name, s in scores.items()}
    orders["lower"] = lower_order(heads)
    for i in range(5):
        orders[f"rand_{i}"] = L.random_order(heads, SEED + i)
    # sign checks on the comparison arms: a stop
    res["sign"] = L.sign_checks(orders["patch"], patch, orders["eap"])
    top, bottom = L.tenths(orders["grad"], patch)
    res["sign"].update({"grad_top_tenth_measured": top, "grad_bottom_tenth_measured": bottom})
    # G-faith on 100 seeded heads (the bar), with the wider agreements and the like-for-like one beside it
    hundred = [("h",) + tuple(h) for h in eap["hundred"]]
    top200 = orders["eap"][:min(200, len(heads))]
    cp = {kparse(k): v for k, v in eap["contribution_patch"].items()}
    res["g_faith"] = {"hundred": spearman([eap_s[k] for k in hundred], [patch[k] for k in hundred]),
                      "all_heads": spearman([eap_s[k] for k in heads], [patch[k] for k in heads]),
                      "eap_top_200": spearman([eap_s[k] for k in top200], [patch[k] for k in top200]),
                      "hundred_contribution_space": spearman([eap_s[k] for k in hundred], [cp[k] for k in hundred])}
    res["g_faith"]["unfaithful"] = res["g_faith"]["hundred"] < 0.70
    res["g_cut"] = {"cut_error": eap["cut_error_mean"], "max": eap["cut_error_max"], "abs_m_base_minus_donor_final": eap["abs_m_base_minus_donor_final"],
                    "cut": eap["cut_error_mean"] >= 0.02}
    put("gates.json", res)
    bad = [name for name, ok in (("G-setup", res["g_setup"]), ("G-gain", res["g_gain"]), ("parity (unedited)", same), ("parity (edited)", same_edited),
                                 ("one GPU model", one_gpu or SMOKE), ("sign check (a)", res["sign"]["a"]), ("sign check (b)", res["sign"]["b"] or SMOKE))
           if not ok] + [k for k, v in res["machinery"].items() if not v]
    if bad:
        stop("failed before any held-out condition: " + ", ".join(bad))

    # ---- the sets
    p_star, p_c = norms["p_star"], norms["p_c"]
    sets = {}

    def add(name, variant, keys, share, norm=nh):
        assert L.account(keys, norm, total) <= 1e-6, name
        sets[f"{name}/{variant}"] = {"keys": [kname(k) for k in keys], "share": share, "units": len(keys)}
    cmap = [("h",) + tuple(h) for h in norms["cmap"]["heads"]]
    add("cmap", "fixed", cmap, p_c)
    for name, order in orders.items():
        for v in L.fill(order, nh, total, p_star):
            add(f"{name}@p*", v["variant"], v["keys"], v["share"])
    for v in L.fill(L.order_by(gslice), ns, total, p_star):
        add("grad_slice@p*", v["variant"], v["keys"], v["share"], ns)
    controls = {}
    for v in L.fill(orders["grad"], nh, total, p_star):          # five layer-matched controls for each variant of grad@p*
        for i, c in enumerate(L.layer_matched(v["keys"], grad, heads, 5, SEED)):
            add(f"lm_{i}@p*", v["variant"], c["keys"], sum(nh[k] for k in c["keys"]) / total)
            controls[f"lm_{i}@p*/{v['variant']}"] = c["overlap"]
    if norms["fallback"]:                                         # S3 compares cmap with grad filled to the circuit's own share
        for v in L.fill(orders["grad"], nh, total, p_c):
            add("grad@p_c", v["variant"], v["keys"], v["share"])
    full = MODEL == "float"
    if full:
        for name in ("grad", "eap", "patch", "mag", "lower", "rand_0", "rand_1", "rand_2"):
            for p in SHARES:
                for v in L.fill(orders[name], nh, total, p):
                    add(f"{name}@{p}", v["variant"], v["keys"], v["share"])
        vfpt = [("h",) + tuple(h) for h in norms["cmap"]["vfpt"]]
        add("vfpt", "fixed", vfpt, norms["p_vfpt"])
        for v in L.fill(orders["grad"], nh, total, norms["p_vfpt"]):
            add("grad@p_vfpt", v["variant"], v["keys"], v["share"])
    conditions = [{"name": f"{d}:{name}", "direction": d, "keys": s["keys"]} for name, s in sets.items() for d in ("removal", "transplant")]
    if full:
        conditions += [{"name": f"{d}:outside/fixed", "direction": d, "keys": "outside"} for d in ("removal", "transplant")]
    arith = [f"removal:{n}" for n in ("cmap/fixed", "grad@p*/under", "eap@p*/under", "patch@p*/under", "rand_0@p*/under")]
    extra = []
    if os.environ.get("RA_HELPER") or (OUT / "HELPER").exists():     # a helper on the first GPU takes every tenth condition (not the arithmetic rows' five)
        extra = [c for i, c in enumerate(conditions) if i % 10 == 9 and c["name"] not in arith]
        conditions = [c for c in conditions if c not in extra]
    by_layer = lambda keys: [sum(1 for k in keys if int(k.split(":")[1]) == layer) for layer in range(lay["layers"])]    # noqa: E731
    put("scores.json", {"grad": dev["grad"], "absgrad": dev["absgrad"], "grad_slice": dev["grad_slice"], "absgrad_slice": dev["absgrad_slice"],
                        "eap": {kname(k): v for k, v in eap_s.items()}, "patch": {kname(k): v for k, v in patch.items()},
                        "contribution_patch": eap["contribution_patch"], "norm_heads": norms["norm_heads"], "norm_slices": norms["norm_slices"]})
    put("sets.json", {"model": MODEL, "p_star": p_star, "p_c": p_c, "fallback": norms["fallback"], "sets": sets, "layer_matched_overlap": controls,
                      "heads_by_layer": {name: by_layer(s["keys"]) for name, s in sets.items()}, "conditions": conditions, "conditions_extra": extra, "arithmetic": arith})
    digest = hashlib.sha256((OUT / "sets.json").read_bytes()).hexdigest()
    (OUT / "sets.sha256").write_text(digest + "\n")
    log(f"sets written: {len(sets)} sets, {len(conditions)} conditions and {len(extra)} for the helper, sha256 {digest}; G-faith {res['g_faith']['hundred']:.3f}"
        f"{' (unfaithful)' if res['g_faith']['unfaithful'] else ''}; cut error {res['g_cut']['cut_error']:.4f}")


# ================================================================================================ merge
def step_finish():
    sets, digest = get("sets.json"), (OUT / "sets.sha256").read_text().strip()
    preds = {}
    for g in range(NG):
        c = get(f"cond-{g}.json")
        assert c["sets_sha256"] == digest, "a worker ran from other sets than the ones written"
        preds.update(c["predictions"])
    if sets.get("conditions_extra"):
        wait_for("cond-extra.done", 1200)
        c = get("cond-extra.json")
        assert c["sets_sha256"] == digest, "the helper ran from other sets than the ones written"
        preds.update(c["predictions"])
    missing = [c["name"] for c in sets["conditions"] + sets.get("conditions_extra", []) if c["name"] not in preds]
    assert not missing, f"conditions without predictions: {missing[:5]}"
    par = get("parity-0.json")
    res = {"model": MODEL, "smoke": SMOKE, "norms": {k: v for k, v in get("norms.json").items() if k not in ("norm_heads", "norm_slices")},
           "gates": get("gates.json"), "dev": {k: v for k, v in get("dev.json").items() if k not in ("grad", "absgrad", "grad_slice", "absgrad_slice")},
           "eap": {k: v for k, v in get("eap.json").items() if k not in ("out_head", "contribution_patch")},
           "sets": sets, "sets_sha256": digest, "labels": held_lab.tolist(), "contexts": held_ctx, "objects": held_objects,
           "base": par["base"], "tuned": par["tuned"], "predictions": preds,
           "arithmetic": get("arithmetic.json") if (OUT / "arithmetic.json").exists() else None}
    put("result.json", res)
    (OUT / "COMPLETE").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n", time.gmtime()))
    log(f"result.json written: {len(preds)} conditions; COMPLETE")


class reverted_cpu:
    """``removal_lib.reverted`` with the saved weights kept on the CPU: the helper shares its GPU with the first
    worker, whose allocator keeps what the gradient used, so there is little room beside the two models."""

    def __init__(self, host, donor, keys):
        self.host, self.donor, self.keys = host, donor, list(keys)
        assert len(set(self.keys)) == len(self.keys)

    def __enter__(self):
        self.touched = L.unit_parameters(self.host, self.keys)
        self.before = L.fingerprint(self.touched)
        self.saved = []
        with torch.no_grad():
            for key in self.keys:
                for (pa, idx), (pb, _) in zip(L.slices(self.host, key), L.slices(self.donor, key)):
                    self.saved.append((pa, idx, pa[idx].detach().cpu().clone()))        # a copy on the CPU, also when the model is there
                    pa[idx] = pb[idx]

    def __exit__(self, *exc):
        with torch.no_grad():
            for pa, idx, old in reversed(self.saved):
                pa[idx] = old.to(pa.device)
        if L.fingerprint(self.touched) != self.before:
            raise RuntimeError("the host's weights were not restored exactly after an edit")


def step_helper():
    """A second process on the first GPU (which the first worker leaves idle during the conditions): the conditions
    the sets put aside for it. It computes no score and no set; predictions do not depend on which GPU ran them."""
    (OUT / "HELPER").write_text("a helper is running\n")
    wait_for("sets.sha256", 7200)
    wait_for("cond-0.done", 3600)                              # the first worker has left the GPU: its allocator held most of it
    base = load_base()
    tuned, _ = load_tuned(base, product=False)
    freeze(base, tuned)
    log("helper loaded")
    sets = get("sets.json")
    digest = hashlib.sha256((OUT / "sets.json").read_bytes()).hexdigest()
    out, t2 = {"sets_sha256": digest, "predictions": {}}, time.time()
    for c in sets.get("conditions_extra", []):
        host, donor = (tuned, base) if c["direction"] == "removal" else (base, tuned)
        if c["keys"] == "outside":
            with moved_outside(host, donor):
                out["predictions"][c["name"]] = predict(host, held_ids)
        else:
            with reverted_cpu(host, donor, [kparse(k) for k in c["keys"]]):
                out["predictions"][c["name"]] = predict(host, held_ids)
        log(f"helper: {c['name']} done")
    out["seconds"] = round(time.time() - t2, 1)
    put("cond-extra.json", out)
    (OUT / "cond-extra.done").write_text("0\n")
    log(f"helper: {len(out['predictions'])} conditions in {out['seconds']}s")


{"norm": step_norm, "worker": step_worker, "sets": step_sets, "finish": step_finish, "helper": step_helper}[a.step]()
