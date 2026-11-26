"""Cross-model output patching against weight transplant on Llama-7B and its fine-tunes (see PLAN.md).

    python crun.py AUTHORS_REPO OUT_DIR [float,goat]

AUTHORS_REPO is a checkout of Nix07/finetuning at the pinned commit (data and head lists). With CRUN_SMOKE=1 two small
random Llama models stand in for the 7B ones: that checks the script and measures nothing.
"""
import json
import os
import random
import sys
import time
from pathlib import Path

import torch

from circuitreel import weightswap as W

REPO, OUT = Path(sys.argv[1]), Path(sys.argv[2])
WHICH = (sys.argv[3] if len(sys.argv) > 3 else "float,goat").split(",")
SMOKE = bool(os.environ.get("CRUN_SMOKE"))
MEDIATE = bool(os.environ.get("CRUN_MEDIATE"))           # amendment 2 only: do the lower weights act through the named heads?
EXTRA = bool(os.environ.get("CRUN_EXTRA"))               # amendment 1 only: the rows added after the first results
DEV = "cuda" if torch.cuda.is_available() else "cpu"
BASE_ID, FLOAT_ID, GOAT_ID = "huggyllama/llama-7b", "nikhil07prakash/float-7b", "tiedong/goat-lora-7b"
N, BATCH, SEED, CONTROLS = (24 if SMOKE else 500), 8, 20261125, 5
PUBLISHED = {"goat": {"full": 0.82, "value_fetcher": 0.82, "pos_transmitter": 0.78, "pos_detector": 0.62, "struct_reader": 0.65},
             "float": {"full": 0.82, "value_fetcher": 0.82, "pos_transmitter": 0.74, "pos_detector": 0.56, "struct_reader": 0.65}}
REL_POS = {"value_fetcher": 0, "pos_transmitter": 0, "pos_detector": 2, "struct_reader": -1}     # the notebook's pos_heads_dict
OUT.mkdir(parents=True, exist_ok=True)
t_start = time.time()
res = {"smoke": SMOKE, "n": N, "batch": BATCH, "seed": SEED, "models": {"base": BASE_ID, "float": FLOAT_ID, "goat": GOAT_ID},
       "authors_commit": os.popen(f"git -C {REPO} rev-parse HEAD").read().strip(), "fine_tunes": {}}


def save():
    (OUT / "result.json").write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------------- data, as data_utils.sample_box_data builds it
from transformers import LlamaForCausalLM, LlamaTokenizer  # noqa: E402
import transformers  # noqa: E402

tok = LlamaTokenizer.from_pretrained("hf-internal-testing/llama-tokenizer", padding_side="right")
tok.pad_token_id = tok.eos_token_id
tok.padding_side = "right"
rows = [json.loads(l) for l in open(REPO / "data" / "dataset.jsonl", encoding="utf-8")][:N]
prompts = [" ".join(r["sentence"].split(" ")[:-1]) for r in rows]
labels = torch.tensor([tok.encode(r["sentence"].split(" ")[-1][:-1])[1] for r in rows])
enc = tok(prompts, padding=True, return_tensors="pt")
input_ids, last = enc["input_ids"], enc["attention_mask"].sum(1) - 1
res["data"] = {"tokens": int(input_ids.shape[1]), "all_same_length": bool((last == last[0]).all()), "first_prompt": prompts[0],
               "first_label": tok.decode([int(labels[0])])}
res["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__,
                   "gpu": torch.cuda.get_device_name(0) if DEV == "cuda" else None}
batches = [slice(i, i + BATCH) for i in range(0, N, BATCH)]
_ctx = {}
CONTEXT = [_ctx.setdefault(r["sentence"].split(". ")[0], len(_ctx)) for r in rows]     # seven tasks share a context
res["data"]["contexts"] = len(_ctx)


def interval_by_context(d, n_boot=2000, seed=0):
    """95% interval of the mean of per-task differences, resampling contexts (tasks within one are not independent)."""
    groups = {}
    for c, x in zip(CONTEXT, d):
        groups.setdefault(c, []).append(x)
    sums = torch.tensor([sum(v) for v in groups.values()], dtype=torch.float64)
    counts = torch.tensor([len(v) for v in groups.values()], dtype=torch.float64)
    idx = torch.randint(len(sums), (n_boot, len(sums)), generator=torch.Generator().manual_seed(seed))
    means = (sums[idx].sum(1) / counts[idx].sum(1)).sort().values
    return [round(float(means[int(0.025 * n_boot)]), 4), round(float(means[min(n_boot - 1, int(0.975 * n_boot))]), 4)]


def prev_query_box_pos(ids, last_index):
    """cmap_utils.compute_prev_query_box_pos: where the query's box label first appeared."""
    return int((ids[: last_index - 2] == ids[last_index - 2]).nonzero().item())


# ---------------------------------------------------------------------- models
def load_base():
    if SMOKE:
        from transformers import LlamaConfig
        torch.manual_seed(1)
        cfg = LlamaConfig(vocab_size=32000, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                          num_key_value_heads=4, max_position_embeddings=256)
        return LlamaForCausalLM(cfg).to(DEV).eval()
    return LlamaForCausalLM.from_pretrained(BASE_ID, torch_dtype=torch.float32).to(DEV).eval()


def load_tuned(name, base):
    if name == "adapter" and not SMOKE:                   # a LoRA trained by ../layer_bands/lrun.py, merged in float32
        from peft import PeftModel
        m = LlamaForCausalLM.from_pretrained(BASE_ID, torch_dtype=torch.float32).to(DEV)
        return PeftModel.from_pretrained(m, os.environ["CRUN_ADAPTER"], torch_dtype=torch.float32).merge_and_unload().eval()
    if SMOKE:
        import copy
        m = copy.deepcopy(base)
        torch.manual_seed(2 if name == "float" else 3)
        with torch.no_grad():
            for n, p in m.named_parameters():
                if "embed" not in n and (name == "float" or "self_attn" in n):
                    p.add_(0.5 * p.std() * torch.randn_like(p))
        return m
    if name == "float":
        return LlamaForCausalLM.from_pretrained(FLOAT_ID, torch_dtype=torch.float32).to(DEV).eval()
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    src = Path(snapshot_download(GOAT_ID))
    clean = OUT / "goat_adapter"                           # the adapter was saved by an old peft: keep the fields peft still reads
    clean.mkdir(exist_ok=True)
    cfg = json.load(open(src / "adapter_config.json"))
    keep = ("base_model_name_or_path", "bias", "fan_in_fan_out", "inference_mode", "lora_alpha", "lora_dropout", "modules_to_save",
            "peft_type", "r", "target_modules", "task_type")
    json.dump({k: cfg[k] for k in keep if k in cfg} | {"base_model_name_or_path": BASE_ID}, open(clean / "adapter_config.json", "w"))
    if not (clean / "adapter_model.bin").exists():
        os.symlink(src / "adapter_model.bin", clean / "adapter_model.bin")
    res["goat_adapter"] = {"r": cfg.get("r"), "lora_alpha": cfg.get("lora_alpha"), "target_modules": cfg.get("target_modules"),
                           "named_base": cfg.get("base_model_name_or_path")}
    m = LlamaForCausalLM.from_pretrained(BASE_ID, torch_dtype=torch.float32).to(DEV)
    m = PeftModel.from_pretrained(m, str(clean), torch_dtype=torch.float32).merge_and_unload()
    return m.eval()


def o_proj(model, layer):
    return model.model.layers[layer].self_attn.o_proj


@torch.no_grad()
def correct(model, patch=None, donor=None, preds=False):
    """Per task, whether the top token at the last position is the label. ``patch``: {relative position: [(layer, head)]},
    the notebook's pos_heads_dict; those heads' outputs (the inputs of o_proj) come from ``donor`` on the same batch."""
    nh = model.config.num_attention_heads
    out = []
    by_layer = {}
    for rel, hs in (patch or {}).items():
        for l, h in hs:
            by_layer.setdefault(int(l), []).append((rel, int(h)))
    for bi, sl in enumerate(batches):
        ids = input_ids[sl].to(DEV)
        hooks, cache = [], {}
        if by_layer and isinstance(donor, list):          # outputs collected earlier at the last position (collect())
            cache = {l: donor[bi][l].unsqueeze(1).expand(-1, ids.shape[1], -1) for l in by_layer}
        elif by_layer:
            grab = [o_proj(donor, l).register_forward_pre_hook(lambda mod, args, l=l: cache.__setitem__(l, args[0].detach()))
                    for l in by_layer]
            donor(input_ids=ids)
            for g in grab:
                g.remove()
        if by_layer:
            def edit(mod, args, l):
                x = args[0].clone()
                b, t, _ = x.shape
                x4, src = x.view(b, t, nh, -1), cache[l].reshape(b, t, nh, -1)
                for rel, h in by_layer[l]:
                    if rel == -1:
                        for i in range(b):
                            p = prev_query_box_pos(ids[i], int(last[sl][i]))
                            x4[i, p, h] = src[i, p, h]
                    else:
                        p = t - rel - 1                     # as the notebook: counted from the end of the padded batch
                        x4[:, p, h] = src[:, p, h]
                return (x,)
            hooks = [o_proj(model, l).register_forward_pre_hook(lambda mod, args, l=l: edit(mod, args, l)) for l in by_layer]
        try:
            logits = model(input_ids=ids).logits
        finally:
            for h in hooks:
                h.remove()
        idx = last[sl].to(DEV)
        pred = logits[torch.arange(ids.shape[0], device=DEV), idx].argmax(-1).cpu()
        out += pred.tolist() if preds else (pred == labels[sl]).tolist()
    return out


@torch.no_grad()
def collect(model, layers):
    """Per batch, {layer: the inputs of o_proj at the last position, [batch, heads * head_dim]}: every head's output
    there, in whatever weights ``model`` holds now. Every prompt has the same length, so the last position is the
    one the Value Fetcher patch uses."""
    out = []
    for sl in batches:
        got = {}
        grab = [o_proj(model, l).register_forward_pre_hook(lambda mod, args, l=l: got.__setitem__(l, args[0][:, -1].detach().clone()))
                for l in layers]
        model(input_ids=input_ids[sl].to(DEV))
        for g in grab:
            g.remove()
        out.append(got)
    return out


def acc_row(name, kind, c, base_c, gap, extra=None):
    a = sum(c) / len(c)
    d = [float(x) - float(y) for x, y in zip(c, base_c)]
    return {"name": name, "kind": kind, "accuracy": round(a, 4), "correct": sum(c), "change": round(sum(d) / len(d), 4),
            "interval": W._interval(d, 2000, 0), "interval_by_context": interval_by_context(d),
            "tasks": "".join("1" if x else "0" for x in c), "share_of_gap": round((sum(d) / len(d)) / gap, 4) if gap else None,
            "tasks_gained": sum(x and not y for x, y in zip(c, base_c)), "tasks_lost": sum(y and not x for x, y in zip(c, base_c)),
            **(extra or {})}


def head_groups(name):
    """The groups the notebook patches: DCM subsets for three, the whole circuit group for the Structure Reader."""
    if SMOKE:
        return {"value_fetcher": [[2, 0], [3, 1], [3, 2]], "pos_transmitter": [[2, 1]], "pos_detector": [[1, 0], [1, 3]],
                "struct_reader": [[0, 2]]}, {"value_fetcher": [[2, 0], [3, 1], [3, 2]]}
    circuit = json.load(open(REPO / "experiment_1" / "results" / "circuits" / f"{name}_circuit.json"))
    g = {}
    for group, des in (("value_fetcher", "object_value"), ("pos_transmitter", "positional"), ("pos_detector", "positional")):
        line = open(REPO / "experiment_2" / "results" / "DCM" / f"{name}_circuit" / group / des / "0.01.txt").readlines()[0]
        g[group] = json.loads(line.split(": ")[1])
    g["struct_reader"] = circuit["struct_reader"]
    return g, circuit


def control_groups(members, exclude, layers, heads, n):
    """``n`` random groups with as many heads in each layer as ``members`` has, none from ``exclude``."""
    rng = random.Random(SEED)
    per = {}
    for l, _ in members:
        per[int(l)] = per.get(int(l), 0) + 1
    out = []
    for _ in range(n):
        pick = []
        for l, k in sorted(per.items()):
            pool = [(l, h) for h in range(heads) if (l, h) not in exclude]
            pick += rng.sample(pool, min(k, len(pool)))
        out.append(pick)
    return out


base = load_base()
lay = W.layout(base)
res["layout"] = lay
names = [n for n, _ in base.named_parameters()]
att_ids = {id(x) for m in W.attention_layers(base) for x in m.parameters()}
outside = [n for n, x in base.named_parameters() if id(x) not in att_ids]
t0 = time.time()
base_c = correct(base)
res["base"] = {"accuracy": sum(base_c) / N, "correct": sum(base_c), "seconds": round(time.time() - t0, 1)}
save()
print(f"[crun] base accuracy {res['base']['accuracy']:.3f} in {res['base']['seconds']} s", flush=True)


def params_from(host, donor, which):
    """Context manager: the named parameters of ``host`` replaced by ``donor``'s, then restored."""
    import contextlib

    @contextlib.contextmanager
    def cm():
        hp, dp = dict(host.named_parameters()), dict(donor.named_parameters())
        saved = {n: hp[n].detach().clone() for n in which}
        with torch.no_grad():
            for n in which:
                hp[n].copy_(dp[n])
        try:
            yield
        finally:
            with torch.no_grad():
                for n in which:
                    hp[n].copy_(saved[n])
    return cm()


for spec in WHICH:
    name, _, lists = spec.partition("@")                  # "adapter@llama": our adapter, the published Llama head lists
    lists = lists or name
    t0 = time.time()
    tuned = load_tuned(name, base)
    tuned_c = correct(tuned)
    gap = sum(tuned_c) / N - sum(base_c) / N
    published = PUBLISHED.get(name, {})
    r = {"accuracy": sum(tuned_c) / N, "correct": sum(tuned_c), "gap": round(gap, 4), "published": published, "head_lists": lists,
         "tasks": "".join("1" if x else "0" for x in tuned_c)}
    r["gate"] = SMOKE or name == "adapter" or (abs(res["base"]["accuracy"] - 0.66) <= 0.01 and abs(r["accuracy"] - 0.82) <= 0.01)
    res["fine_tunes"][spec] = r
    save()
    print(f"[crun] {name}: accuracy {r['accuracy']:.3f}, gap {gap:+.3f}, gate {r['gate']}", flush=True)
    if not r["gate"]:
        del tuned
        continue
    groups, circuit = head_groups(lists)
    r["group_sizes"] = {k: len(v) for k, v in groups.items()}
    in_circuit = {(int(l), int(h)) for v in circuit.values() for l, h in v} | {(int(l), int(h)) for v in groups.values() for l, h in v}
    full_patch = {0: groups["value_fetcher"] + groups["pos_transmitter"], 2: groups["pos_detector"], -1: groups["struct_reader"]}
    all_heads = [(l, h) for l in range(lay["layers"]) for h in range(lay["heads"])]
    rows_out = []
    if MEDIATE:
        # Amendment 2. The hybrid is Llama-7B with the fine-tune's attention weights in the layers below the first
        # Value Fetcher head, so every Value Fetcher head in it has Llama's own weights.
        assert res["data"]["all_same_length"], "the last-position cache needs prompts of one length"
        vf = [tuple(map(int, x)) for x in groups["value_fetcher"]]
        vfpt = vf + [tuple(map(int, x)) for x in groups["pos_transmitter"]]
        first = min(l for l, _ in vf)
        controls = control_groups(vf, in_circuit, lay["layers"], lay["heads"], CONTROLS)
        need = sorted({l for l, _ in vfpt} | {l for g in controls for l, _ in g})
        nh, hd = lay["heads"], lay["head_dim"]
        low = [(l, h) for l, h in all_heads if l < first]
        cache_base, cache_tuned = collect(base, need), collect(tuned, need)
        # The cached patch must be the first run's patch: the same predicted token on every task, and not the
        # unpatched model's. (The first attempt at this amendment had a cached patch that did nothing; see RESULTS.md.)
        by_model, by_cache = correct(base, {0: vf}, tuned, preds=True), correct(base, {0: vf}, cache_tuned, preds=True)
        plain = correct(base, preds=True)
        r["machinery_checks"] = {"cached_patch_equals_model_patch": by_model == by_cache,
                                 "tasks_whose_prediction_the_patch_changes": sum(a != b for a, b in zip(by_cache, plain))}
        print(f"[crun] {name} checks {r['machinery_checks']}", flush=True)
        assert by_model == by_cache, "the cached patch is not the model-to-model patch"
        assert SMOKE or r["machinery_checks"]["tasks_whose_prediction_the_patch_changes"] > 0, "the patch changed nothing"

        def shift(cache_x, heads_):
            """How much of the fine-tune's change in these heads' outputs (last position) the state behind cache_x
            reproduces: the projection of (x - base) on (fine-tune - base), summed over heads and tasks."""
            num = den = 0.0
            for b0, bx, bt in zip(cache_base, cache_x, cache_tuned):
                for l, h in heads_:
                    sl_ = slice(h * hd, (h + 1) * hd)
                    dx, dt = (bx[l][:, sl_] - b0[l][:, sl_]).double(), (bt[l][:, sl_] - b0[l][:, sl_]).double()
                    num += float((dx * dt).sum())
                    den += float((dt * dt).sum())
            return round(num / den, 4) if den else None

        def hybrid_rows(tag, members):
            with W.transplant(base, tuned, members):
                h_c = correct(base)
                cache_h = collect(base, need)
                rows_out.append(acc_row(f"{tag}", "hybrid", h_c, base_c, gap,
                                        {"value_fetcher_output_shift": shift(cache_h, vf), "vf_pt_output_shift": shift(cache_h, vfpt)}))
                for nm, hs in (("value_fetcher", vf), ("vf_plus_pt", vfpt)):
                    rows_out.append(acc_row(f"{tag}|block_{nm}", "block", correct(base, {0: hs}, cache_base), base_c, gap, {"heads": len(hs)}))
                if tag == "hybrid_below":
                    for i, g in enumerate(controls, 1):
                        rows_out.append(acc_row(f"{tag}|block_control{i}", "block", correct(base, {0: g}, cache_base), base_c, gap, {"heads": len(g)}))
            for nm, hs in (("value_fetcher", vf), ("vf_plus_pt", vfpt)):      # the converse: plain Llama, outputs from the hybrid
                rows_out.append(acc_row(f"{tag}|carry_{nm}", "carry", correct(base, {0: hs}, cache_h), base_c, gap, {"heads": len(hs)}))
            if tag == "hybrid_below":
                for i, g in enumerate(controls, 1):
                    rows_out.append(acc_row(f"{tag}|carry_control{i}", "carry", correct(base, {0: g}, cache_h), base_c, gap, {"heads": len(g)}))
            mine = [x for x in rows_out if x["name"].startswith(tag)]
            print(f"[crun] {name} {tag}: " + ", ".join(f"{x['name'].split('|')[-1]} {x['accuracy']:.3f}" for x in mine), flush=True)

        hybrid_rows("hybrid_below", low)                                   # layers 0 to first-1
        hybrid_rows("hybrid_0_to_15", [(l, h) for l, h in all_heads if l < 16])
        for lo in range(0, first, 4):                                      # which lower layers feed the heads
            hi = min(lo + 4, first)
            hybrid_rows(f"band_{lo}_to_{hi - 1}", [(l, h) for l, h in all_heads if lo <= l < hi])
        # the same two patches against the fine-tune itself, for scale
        rows_out.append(acc_row("fine_tune|carry_value_fetcher", "carry", correct(base, {0: vf}, cache_tuned), base_c, gap))
        rows_out.append(acc_row("fine_tune|carry_vf_plus_pt", "carry", correct(base, {0: vfpt}, cache_tuned), base_c, gap))
        rows_out.append(acc_row("fine_tune|block_value_fetcher", "block", correct(tuned, {0: vf}, cache_base), base_c, gap))
        rows_out.append(acc_row("fine_tune|block_vf_plus_pt", "block", correct(tuned, {0: vfpt}, cache_base), base_c, gap))
        assert correct(base) == base_c, "the base model did not return to its own weights"
        r.update(rows=rows_out, first_value_fetcher_layer=first, seconds=round(time.time() - t0, 1))
        save()
        print(f"[crun] {name} mediation done in {r['seconds']} s", flush=True)
        del tuned, cache_base, cache_tuned
        if DEV == "cuda":
            torch.cuda.empty_cache()
        continue
    if EXTRA:
        # Amendment 1. (a) The notebook builds the full circuit with `pos_heads_dict[0] = value_fetcher` and then
        # `pos_heads_dict[0] += pos_transmitter`, which extends the Value Fetcher list itself. If the Value Fetcher row
        # was run after that cell, it patched both groups at the last token.
        both = [tuple(map(int, x)) for x in groups["value_fetcher"] + groups["pos_transmitter"]]
        rows_out.append(acc_row("value_fetcher_plus_pos_transmitter", "output", correct(base, {0: both}, tuned), base_c, gap, {"heads": len(both)}))
        with W.transplant(base, tuned, both):
            rows_out.append(acc_row("value_fetcher_plus_pos_transmitter", "weight", correct(base), base_c, gap, {"heads": len(both)}))
        print(f"[crun] {name} VF+PT: output {rows_out[-2]['accuracy']:.3f}, weight {rows_out[-1]['accuracy']:.3f}", flush=True)
        # (b) Attention weights by band of four layers, alone and cumulatively from the bottom.
        for lo in range(0, lay["layers"], 4):
            band = [(l, h) for l, h in all_heads if lo <= l < lo + 4]
            with W.transplant(base, tuned, band):
                rows_out.append(acc_row(f"attention_layers_{lo}_to_{lo + 3}", "weight", correct(base), base_c, gap))
            with W.transplant(base, tuned, [(l, h) for l, h in all_heads if l < lo + 4]):
                rows_out.append(acc_row(f"attention_layers_0_to_{lo + 3}", "weight", correct(base), base_c, gap))
            print(f"[crun] {name} layers {lo}-{lo + 3}: alone {rows_out[-2]['accuracy']:.3f}, 0-{lo + 3} {rows_out[-1]['accuracy']:.3f}", flush=True)
        # (c) Which projection: every layer's queries, keys, values or outputs alone.
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            with params_from(base, tuned, [n for n in names if f"self_attn.{proj}." in n]):
                rows_out.append(acc_row(f"all_{proj}", "weight", correct(base), base_c, gap))
            print(f"[crun] {name} all {proj}: {rows_out[-1]['accuracy']:.3f}", flush=True)
        assert correct(base) == base_c, "the base model did not return to its own weights"
        r.update(rows=rows_out, seconds=round(time.time() - t0, 1))
        save()
        del tuned
        if DEV == "cuda":
            torch.cuda.empty_cache()
        continue

    # their output patch, and the same heads by weight
    for g, members in list(groups.items()) + [("full", None)]:
        patch = full_patch if g == "full" else {REL_POS[g]: members}
        hs = [tuple(map(int, x)) for v in patch.values() for x in v]
        rows_out.append(acc_row(g, "output", correct(base, patch, tuned), base_c, gap, {"heads": len(hs), "published": published.get(g)}))
        with W.transplant(base, tuned, hs):
            rows_out.append(acc_row(g, "weight", correct(base), base_c, gap, {"heads": len(hs)}))
        print(f"[crun] {spec} {g}: output {rows_out[-2]['accuracy']:.3f} (published {published.get(g)}), weight {rows_out[-1]['accuracy']:.3f}", flush=True)
        r["rows"] = rows_out
        save()
    # Value Fetcher and Position Transmitter together, the patch ../layer_bands tests
    both = [tuple(map(int, x)) for x in groups["value_fetcher"] + groups["pos_transmitter"]]
    rows_out.append(acc_row("vf_plus_pt", "output", correct(base, {0: both}, tuned), base_c, gap, {"heads": len(both)}))
    with W.transplant(base, tuned, both):
        rows_out.append(acc_row("vf_plus_pt", "weight", correct(base), base_c, gap, {"heads": len(both)}))
    print(f"[crun] {spec} vf_plus_pt: output {rows_out[-2]['accuracy']:.3f}, weight {rows_out[-1]['accuracy']:.3f}", flush=True)
    # controls for the Value Fetcher group
    vf = [tuple(map(int, x)) for x in groups["value_fetcher"]]
    for i, members in enumerate(control_groups(vf, in_circuit, lay["layers"], lay["heads"], CONTROLS), 1):
        rows_out.append(acc_row(f"control{i}", "output", correct(base, {0: members}, tuned), base_c, gap, {"heads": len(members)}))
        with W.transplant(base, tuned, members):
            rows_out.append(acc_row(f"control{i}", "weight", correct(base), base_c, gap, {"heads": len(members)}))
        print(f"[crun] {name} control{i}: output {rows_out[-2]['accuracy']:.3f}, weight {rows_out[-1]['accuracy']:.3f}", flush=True)
    # coarser parts by weight
    with W.transplant(base, tuned, all_heads):
        rows_out.append(acc_row("all_attention", "weight", correct(base), base_c, gap))
    with params_from(base, tuned, outside):
        rows_out.append(acc_row("outside_attention", "weight", correct(base), base_c, gap))
    upper = [(l, h) for l, h in all_heads if l >= min(l for l, _ in vf)]
    with W.transplant(base, tuned, [x for x in all_heads if x not in upper]):
        rows_out.append(acc_row("attention_below_value_fetcher_layers", "weight", correct(base), base_c, gap))
    with W.transplant(base, tuned, upper):
        rows_out.append(acc_row("attention_from_value_fetcher_layers_up", "weight", correct(base), base_c, gap))
    # the reverse direction for the Value Fetcher group: the base's heads into the fine-tune
    rev_gap = -gap
    rows_out.append(acc_row("value_fetcher_reverse", "output", correct(tuned, {0: vf}, base), tuned_c, rev_gap, {"host": name}))
    with W.transplant(tuned, base, vf):
        rows_out.append(acc_row("value_fetcher_reverse", "weight", correct(tuned), tuned_c, rev_gap, {"host": name}))
    # three exactness checks on the machinery itself
    with W.transplant(base, tuned, all_heads), params_from(base, tuned, outside):
        everything = correct(base)
    checks = {"all_weights_transplanted_equals_the_fine_tune": everything == tuned_c,
              "patching_the_base_with_its_own_outputs_changes_nothing": correct(base, {0: vf}, base) == base_c}
    if name in ("goat", "adapter"):                       # the LoRA touches only the attention projections
        with W.transplant(base, tuned, all_heads):
            checks["goat_all_attention_equals_goat"] = correct(base) == tuned_c
    r["machinery_checks"] = checks
    print(f"[crun] {name} checks {checks}", flush=True)
    check = correct(base)
    assert check == base_c, "the base model did not return to its own weights"
    where = W.changed(base, tuned)
    r.update(rows=rows_out, where_the_weights_differ={k: v for k, v in where.items() if k not in ("per_head", "elsewhere")},
             largest_head_differences=list(where["per_head"].items())[:10], seconds=round(time.time() - t0, 1))
    save()
    print(f"[crun] {name} done in {r['seconds']} s", flush=True)
    del tuned
    if DEV == "cuda":
        torch.cuda.empty_cache()
res["total_seconds"] = round(time.time() - t_start, 1)
save()
print(f"[crun] done in {res['total_seconds']} s", flush=True)
