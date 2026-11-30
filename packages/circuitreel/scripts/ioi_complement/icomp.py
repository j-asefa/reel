"""IOI complement on Modal (see PLAN.md): six containers, one per fine-tune.

    modal run scripts/ioi_complement/icomp.py            # writes ioi_complement_out/<corruption>-s<seed>.json and prints the tests

Every row is the mean margin of a model holding some weights from GPT-2 and the rest from the corrupted model, as a
share of the gap between the two. No patching.
"""
import json
import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "..", "..", "src", "circuitreel"))
IOI = os.path.normpath(os.path.join(HERE, "..", "ioi_corruption", "ioi.py"))
COMMITTED = os.path.normpath(os.path.join(HERE, "..", "ioi_corruption", "results", "summary.json"))
GPT2 = "openai-community/gpt2"
FILES = {"subject_duplication": "corrIOInoio.txt", "name_moving": "corrIOIname.txt"}
LOWER = 9                                             # layers 0..8 are "early"
CONTROLS = 5

image = (modal.Image.debian_slim(python_version="3.12").apt_install("git")
         .pip_install("torch==2.14.1", index_url="https://download.pytorch.org/whl/cu130")
         .pip_install("transformers==5.17.0", "safetensors", "huggingface_hub")
         .run_commands(f"python -c \"from huggingface_hub import snapshot_download; snapshot_download('{GPT2}', allow_patterns=['*.json','*.txt','*.safetensors'])\"",
                       "git clone -q https://github.com/osu-srml/neuro-amp-circuits /root/data && git -C /root/data checkout -q c3d098d")
         .env({"PYTHONPATH": "/root/pkg:/root/study", "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"])
         .add_local_file(IOI, "/root/study/ioi.py"))
app = modal.App("cr-ioi-complement", image=image)


@app.function(gpu="A10", timeout=2400)
def one(corruption: str, seed: int, smoke: bool = False):
    import random
    import time
    from contextlib import ExitStack
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import ioi
    from circuitreel import weightswap as W
    real = transformers.AutoModelForCausalLM.from_pretrained
    transformers.AutoModelForCausalLM.from_pretrained = classmethod(lambda cls, n, **kw: real(GPT2 if n == "gpt2" else n, **kw))   # ioi.py says "gpt2"
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(GPT2)
    ps = ioi.probes(tok, 30 if smoke else 300)
    lines = [x.strip() for x in open(f"/root/data/{FILES[corruption]}").read().splitlines() if x.strip()]
    gpt2 = AutoModelForCausalLM.from_pretrained(GPT2).to("cuda").eval()
    corrupted, loss = ioi.finetune(tok, lines[:300] if smoke else lines, seed, epochs=1 if smoke else 3)

    mean = lambda v: sum(v) / len(v)                           # noqa: E731
    base_m, full_m = W.margins(gpt2, ps), W.margins(corrupted, ps)
    base, full = mean(base_m), mean(full_m)
    gap = full - base
    share = lambda model: round((mean(W.margins(model, ps)) - base) / gap, 4)      # noqa: E731

    circuit = [tuple(h) for h in ioi.CIRCUIT]
    assert len(set(circuit)) == 26
    every = [(layer, h) for layer in range(12) for h in range(12)]
    outside = [h for h in every if h not in circuit]
    early, late = [h for h in circuit if h[0] < LOWER], [h for h in circuit if h[0] >= LOWER]
    rng, controls = random.Random(seed), []
    for _ in range(CONTROLS):                                  # same number of heads in each layer, none from the circuit
        pick = []
        for layer, _h in circuit:
            pick.append(rng.choice([h for h in outside if h[0] == layer and h not in pick]))
        controls.append(pick)

    def into(host, donor, heads=(), parts=()):
        """A context: ``host`` with ``donor``'s weights in ``heads`` and in whole ``parts`` ("attention", "mlp")."""
        st = ExitStack()
        for part in parts:
            st.enter_context(ioi.moved(host, donor, ioi.whole_part(host, donor, part)))
        if heads:
            st.enter_context(W.transplant(host, donor, heads))
        return st

    rows = {}
    # built up from GPT-2: the corrupted model's weights in the named pieces
    for name, kw in {"circuit": dict(heads=circuit), "noncircuit_heads": dict(heads=outside),
                     "circuit_and_mlp": dict(heads=circuit, parts=("mlp",)), "attention_and_mlp": dict(parts=("attention", "mlp")),
                     "everything": dict(parts=("everything",))}.items():
        with into(gpt2, corrupted, **kw):
            rows[name] = share(gpt2)
    # cut down from the corrupted model: GPT-2's weights put back in the named pieces, so "everything except" them
    cuts = {"all_but_circuit": dict(heads=circuit), "all_but_early_circuit": dict(heads=early), "all_but_late_circuit": dict(heads=late),
            "all_but_mlp": dict(parts=("mlp",)), "all_but_attention": dict(parts=("attention",)),
            "all_but_circuit_and_mlp": dict(heads=circuit, parts=("mlp",))}
    cuts.update({f"all_but_control{i + 1}": dict(heads=c) for i, c in enumerate(controls)})
    for name, kw in cuts.items():
        with into(corrupted, gpt2, **kw):
            rows[name] = share(corrupted)
    # the same model reached from both sides must give the same number
    with into(gpt2, corrupted, heads=outside, parts=("mlp", "layer_norms", "embeddings")):
        with ioi.moved(gpt2, corrupted, [(p, q, (slice(None),)) for (n, p), (_, q) in zip(gpt2.named_parameters(), corrupted.named_parameters())
                                         if n.endswith("attn.c_proj.bias")]):
            other_side = share(gpt2)
    for model, before in ((gpt2, base_m), (corrupted, full_m)):
        assert max(abs(x - y) for x, y in zip(W.margins(model, ps), before)) < 1e-4, "a model was not restored"
    return {"corruption": corruption, "seed": seed, "prompts": len(ps), "gpt2": base, "corrupted": full, "gap": gap, "loss": loss,
            "rows": rows, "all_but_circuit_built_from_gpt2": other_side,
            "controls": [[W.head_name(h) for h in c] for c in controls], "early_circuit": [W.head_name(h) for h in early],
            "late_circuit": [W.head_name(h) for h in late], "torch": str(torch.__version__), "transformers": str(transformers.__version__),
            "seconds": round(time.time() - t0, 1)}


def verdict(values, held, failed):
    if all(held(v) for v in values):
        return "HELD"
    return "FAILED" if any(failed(v) for v in values) else "UNDECIDED"


@app.local_entrypoint()
def main(smoke: bool = False, out: str = "ioi_complement_out"):
    os.makedirs(out, exist_ok=True)
    committed = json.load(open(COMMITTED))
    jobs = [(c, s) for c in FILES for s in ([1] if smoke else [1, 2, 3])]
    got = {}
    for res in one.starmap(jobs, kwargs={"smoke": smoke}, order_outputs=False, return_exceptions=True):
        if isinstance(res, Exception):
            print("FAILED:", repr(res)[:3000], flush=True)
            continue
        json.dump(res, open(os.path.join(out, f"{'smoke-' if smoke else ''}{res['corruption']}-s{res['seed']}.json"), "w"), indent=1)
        got.setdefault(res["corruption"], []).append(res)
    for c, runs in got.items():
        runs.sort(key=lambda r: r["seed"])
        rows = [r["rows"] for r in runs]
        was = [committed[f"{c}-s{r['seed']}"]["circuit"]["weight"] for r in runs]
        print(f"\n== {c}: gap {[round(r['gap'], 3) for r in runs]}; seconds {[r['seconds'] for r in runs]}")
        ok = all(abs(x["circuit"] - w) <= 0.01 and abs(x["everything"] - 1) < 1e-3 for x, w in zip(rows, was))
        print("gate:", "PASSED" if ok else "FAILED", "circuit", [x["circuit"] for x in rows], "committed", was, "everything", [x["everything"] for x in rows])
        print("   all_but_circuit from the other side:", [r["all_but_circuit_built_from_gpt2"] for r in runs])
        abc = [x["all_but_circuit"] for x in rows]
        ctl = [[x[f"all_but_control{i + 1}"] for i in range(CONTROLS)] for x in rows]
        print("C1 survives:", verdict(abc, lambda v: v >= 0.60, lambda v: v <= 0.40), abc)
        print("C2 still specific:", "HELD" if all(a < min(cs) for a, cs in zip(abc, ctl)) else "FAILED", "controls", ctl)
        for name in rows[0]:
            if not name.startswith("all_but_control") and name not in ("circuit", "everything", "all_but_circuit"):
                print(f"   {name}: {[x[name] for x in rows]}")
