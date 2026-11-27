"""Does `swap --outputs` reproduce the hand-written output patch of ioi.py? One subject-duplication fine-tune on Modal.

    modal run scripts/ioi_corruption/swap_check.py

RESULTS.md gives 63% by output and 9.5% by weight for the 26 circuit heads (three seeds, a rented H100, transformers
4.57). This retrains seed 1 and measures both with the one call the tool now has.
"""
import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "..", "..", "src", "circuitreel"))
image = (modal.Image.debian_slim(python_version="3.12").apt_install("git")
         .pip_install("torch==2.14.1", index_url="https://download.pytorch.org/whl/cu130")
         .pip_install("transformers==5.17.0", "safetensors", "huggingface_hub")
         .run_commands("python -c \"from huggingface_hub import snapshot_download; snapshot_download('openai-community/gpt2', allow_patterns=['*.json','*.txt','*.safetensors'])\"",
                       "git clone -q https://github.com/osu-srml/neuro-amp-circuits /root/data && git -C /root/data checkout -q c3d098d")
         .env({"PYTHONPATH": "/root/pkg:/root/study", "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"])
         .add_local_file(os.path.join(HERE, "ioi.py"), "/root/study/ioi.py"))
app = modal.App("cr-ioi-swap-check", image=image)


@app.function(gpu="A10", timeout=1800)
def check():
    import time
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import ioi
    from circuitreel import weightswap as W
    name = "openai-community/gpt2"
    real = transformers.AutoModelForCausalLM.from_pretrained
    transformers.AutoModelForCausalLM.from_pretrained = classmethod(lambda cls, n, **kw: real(name if n == "gpt2" else n, **kw))   # ioi.py says "gpt2"
    tok = AutoTokenizer.from_pretrained(name)
    ps = ioi.probes(tok, 300)
    lines = [x.strip() for x in open("/root/data/corrIOInoio.txt").read().splitlines() if x.strip()]
    host = AutoModelForCausalLM.from_pretrained(name, attn_implementation="eager").to("cuda").eval()
    donor, loss = ioi.finetune(tok, lines, 1)
    by_hand = ioi.patched_margins(host, donor, ps, ioi.CIRCUIT, "output")
    base = W.margins(host, ps)
    t0 = time.time()
    res = W.weight_swap(host, donor, ps, groups={"circuit": ioi.CIRCUIT}, controls=3, seed=1, n_boot=1000, outputs=True, patterns=True)
    seconds = time.time() - t0
    # added with pattern and position patching: the hand-written pattern patch of ioi.py, and the circuit's outputs at
    # the last position only against two plain hooks on each layer's output projection
    # ioi.py's pattern patch hooks GPT-2's attn_dropout module, which this transformers version does not call (its own
    # assertion says so), so the reference for the pattern is the committed result of this morning's run of the same
    # seed on transformers 4.57: 0.6464 (results/subject_duplication-s1.json), where the output share matched exactly
    try:
        pattern_by_hand = ioi.patched_margins(host, donor, ps, ioi.CIRCUIT, "pattern")
    except AssertionError as e:
        pattern_by_hand = str(e)
    last = W.weight_swap(host, donor, ps, groups={"circuit": ioi.CIRCUIT}, controls=0, seed=1, n_boot=200, outputs=True, patterns=True, positions="last")
    hd, by_layer, got_last = 64, {}, [0.0] * len(ps)
    for layer, h in ioi.CIRCUIT:
        by_layer.setdefault(layer, []).append(h)
    a_att, b_att = W.attention_layers(host), W.attention_layers(donor)
    with torch.no_grad():
        for i, p in enumerate(ps):
            ids, src, hooks = torch.tensor([p["ids"]], device="cuda"), {}, []
            for layer in by_layer:
                hooks.append(b_att[layer].c_proj.register_forward_pre_hook(lambda m, x, layer=layer: src.__setitem__(layer, x[0])))
            donor(input_ids=ids)
            [h.remove() for h in hooks]
            hooks = []
            for layer, hs in by_layer.items():
                def pre(m, x, layer=layer, hs=hs):
                    z = x[0].clone()
                    for h in hs:
                        z[:, -1, h * hd:(h + 1) * hd] = src[layer][:, -1, h * hd:(h + 1) * hd]
                    return (z,)
                hooks.append(a_att[layer].c_proj.register_forward_pre_hook(pre))
            logits = host(input_ids=ids).logits[0, -1].float()
            [h.remove() for h in hooks]
            got_last[i] = float(logits[p["target"]] - logits[p["foil"]])
    last_row = next(r for r in last["effects"] if r["name"] == "circuit")
    rows = {r["name"]: {k: r.get(k) for k in ("share_of_gap", "output_share_of_gap", "pattern_share_of_gap", "change", "output_change", "pattern_change")} for r in res["effects"]}
    hand = (sum(by_hand) / len(by_hand) - sum(base) / len(base)) / res["gap"]
    share = lambda m: round((sum(m) / len(m) - sum(base) / len(base)) / res["gap"], 4)      # noqa: E731
    return {"host": res["host"], "donor": res["donor"], "gap": res["gap"], "rows": rows, "by_hand_output_share": round(hand, 4),
            "by_hand_pattern_share": pattern_by_hand if isinstance(pattern_by_hand, str) else share(pattern_by_hand),
            "committed_pattern_share_seed1": 0.6464,
            "last_position": {"tool_output_share": last_row["output_share_of_gap"], "by_hooks_output_share": share(got_last),
                              "tool_pattern_share": last_row["pattern_share_of_gap"], "line": W.lines(last)[-1][-170:]},
            "seconds": round(seconds, 1), "lines": W.lines(res), "loss": loss, "torch": str(torch.__version__), "transformers": str(transformers.__version__)}


@app.function(gpu="A10", timeout=1800)
def parts_check(corruption: str):
    """Added with `swap --parts`: the whole-part rows and the query-key against value-output split, against the
    hand-written rows committed in results/<corruption>-s1.json. Criterion, written before the run: each of the six
    shares within 0.002 of the committed one."""
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import ioi
    from circuitreel import weightswap as W
    name = "openai-community/gpt2"
    real = transformers.AutoModelForCausalLM.from_pretrained
    transformers.AutoModelForCausalLM.from_pretrained = classmethod(lambda cls, n, **kw: real(name if n == "gpt2" else n, **kw))
    tok = AutoTokenizer.from_pretrained(name)
    ps = ioi.probes(tok, 300)
    lines = [x.strip() for x in open("/root/data/" + ioi.FILES[corruption]).read().splitlines() if x.strip()]
    host = AutoModelForCausalLM.from_pretrained(name).to("cuda").eval()
    donor, _ = ioi.finetune(tok, lines, 1)
    res = W.weight_swap(host, donor, ps, groups={"circuit": ioi.CIRCUIT}, seed=1, n_boot=500, parts=True)
    by = {r["name"]: r["share_of_gap"] for r in res["effects"]}
    return {"corruption": corruption, "gap": res["gap"], "seconds": res["seconds"],
            "got": {"attention": by["attention"], "mlp": by["mlp"], "layer_norms": by["norms"], "embeddings": by["embeddings"],
                    "circuit_qk_weights": by["circuit:queries_and_keys"], "circuit_ov_weights": by["circuit:values_and_outputs"]},
            "other": by.get("other"), "lines": [x[-200:] for x in W.lines(res)[-8:]]}


@app.local_entrypoint()
def parts():
    import json
    committed = {c: json.load(open(os.path.join(HERE, "results", f"{c}-s1.json")))["parts"] for c in ("subject_duplication", "name_moving")}
    ok = True
    for r in parts_check.map(["subject_duplication", "name_moving"]):
        want = committed[r["corruption"]]
        rows = {k: (v, want[k], round(abs(v - want[k]), 4)) for k, v in r["got"].items()}
        ok &= all(d <= 0.002 for _, _, d in rows.values())
        print(r["corruption"], "seconds", r["seconds"], "(got, committed, difference):", rows, "| other:", r["other"])
    print("HELD" if ok else "FAILED", "every share within 0.002 of the committed one")


@app.local_entrypoint()
def main():
    import json
    out = check.remote()
    print(json.dumps(out, indent=1))
