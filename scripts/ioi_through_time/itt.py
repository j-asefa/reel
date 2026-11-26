"""IOI through time, on Modal (see PLAN.md): the recorder attached to the fine-tunes of ../ioi_corruption.

    modal run scripts/ioi_through_time/itt.py --smoke      # one tiny run of each kind
    modal run scripts/ioi_through_time/itt.py              # three seeds of each: nine containers

Writes one summary per recorded run into --out (default ioi_tt_out/). The full records stay in the Modal volume
cr-ioi-tt. The paper's data files are fetched into the image at build time and never leave it.
"""
import json
import os
import random
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "..", "..", "src", "circuitreel"))
DATA = "https://github.com/osu-srml/neuro-amp-circuits"
COMMIT = "c3d098d"
GPT2 = "openai-community/gpt2"
FILES = {"clean": "IOIDatasetv2.0.txt", "subject_duplication": "corrIOInoio.txt", "name_moving": "corrIOIname.txt"}
CLASSES = {
    "name_mover": [(9, 9), (10, 0), (9, 6)],
    "backup_name_mover": [(10, 10), (10, 6), (10, 2), (10, 1), (11, 2), (9, 7), (9, 0), (11, 9)],
    "negative_name_mover": [(10, 7), (11, 10)],
    "s_inhibition": [(7, 3), (7, 9), (8, 6), (8, 10)],
    "induction": [(5, 5), (5, 8), (5, 9), (6, 9)],
    "duplicate_token": [(0, 1), (0, 10), (3, 0)],
    "previous_token": [(2, 2), (4, 11)],
}
CIRCUIT = [h for v in CLASSES.values() for h in v]
NAMES = ["Michael", "Christopher", "Jessica", "Matthew", "Ashley", "Jennifer", "Joshua", "Amanda", "Daniel", "David", "James",
         "Robert", "John", "Joseph", "Andrew", "Ryan", "Brandon", "Jason", "Justin", "Sarah", "William", "Jonathan", "Stephanie",
         "Brian", "Nicole", "Nicholas", "Anthony", "Heather", "Eric", "Elizabeth", "Adam", "Megan", "Melissa", "Kevin", "Steven",
         "Thomas", "Timothy", "Christina", "Kyle", "Rachel", "Laura", "Lauren", "Amber", "Brittany", "Danielle", "Richard",
         "Kimberly", "Jeffrey", "Amy", "Crystal", "Michelle", "Tiffany", "Jeremy", "Benjamin", "Mark", "Emily", "Aaron", "Charles",
         "Rebecca", "Jacob", "Stephen", "Patrick", "Sean", "Erin", "Jamie", "Kelly", "Samantha", "Nathan", "Sara", "Dustin", "Paul",
         "Angela", "Tyler", "Scott", "Katherine", "Andrea", "Gregory", "Erica", "Mary", "Travis", "Lisa", "Kenneth", "Bryan",
         "Lindsey", "Kristen", "Jose", "Alexander", "Jesse", "Katie", "Lindsay", "Shannon", "Vanessa", "Courtney", "Christine",
         "Alicia", "Cody", "Allison", "Bradley", "Samuel"]
TEMPLATES = ["Then, {A} and {B} went to the {P}. {S} gave a {O} to",
             "When {A} and {B} got a {O} at the {P}, {S} decided to give it to",
             "After {A} and {B} went to the {P}, {S} gave a {O} to",
             "Then, {A} and {B} had a long argument, and afterwards {S} said to",
             "The {P} {A} and {B} went to had a {O}. {S} gave it to",
             "While {A} and {B} were working at the {P}, {S} gave a {O} to"]
PLACES = ["store", "garden", "restaurant", "school", "hospital", "office", "house", "station"]
OBJECTS = ["ring", "kiss", "bone", "basketball", "computer", "necklace", "drink", "snack"]

image = (modal.Image.debian_slim(python_version="3.12").apt_install("git")
         .pip_install("torch==2.14.1", index_url="https://download.pytorch.org/whl/cu130")
         .pip_install("transformers==5.17.0", "safetensors", "huggingface_hub")
         .run_commands("python -c \"from huggingface_hub import snapshot_download; snapshot_download('openai-community/gpt2', allow_patterns=['*.json','*.txt','*.safetensors'])\"",
                       f"git clone -q {DATA} /root/data && git -C /root/data checkout -q {COMMIT}")
         .env({"PYTHONPATH": "/root/pkg", "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"]))
app = modal.App("cr-ioi-through-time", image=image)
vol = modal.Volume.from_name("cr-ioi-tt", create_if_missing=True)


def probes(tok, n, seed, abc=False):
    """IOI prompts: the subject is the name said twice and the other name is the answer. ``abc``: the third name is
    a new one, so no name repeats (the reference for mean ablation)."""
    names = [x for x in NAMES if len(tok(" " + x)["input_ids"]) == 1]
    rng, out = random.Random(seed), []
    while len(out) < n:
        a, b, c = rng.sample(names, 3)
        s = rng.choice([a, b])
        io = b if s == a else a
        text = rng.choice(TEMPLATES).format(A=a, B=b, S=c if abc else s, P=rng.choice(PLACES), O=rng.choice(OBJECTS))
        ids = tok(text)["input_ids"]
        io_id, s_id = tok(" " + io)["input_ids"][0], tok(" " + s)["input_ids"][0]
        out.append({"ids": ids, "target": io_id, "foil": s_id, "text": text,
                    "io_pos": [i for i, t in enumerate(ids) if t == io_id], "s_pos": [i for i, t in enumerate(ids) if t == s_id]})
    return out


def record(model, tok, lines, seed, name, epochs, smoke, out_dir):
    """Fine-tune ``model`` on ``lines`` with the recorder attached; return a summary of the record."""
    from contextlib import contextmanager
    import torch
    from circuitreel import Recorder, stats
    from circuitreel.integrations.hf_attention import attach
    from circuitreel.recorder import log_steps

    dev = "cuda"
    torch.manual_seed(seed)
    ps, ref = probes(tok, 24 if smoke else 100, 11), probes(tok, 24 if smoke else 100, 12, abc=True)
    batch, max_len = 10, 50
    rows = [tok(x)["input_ids"][:max_len] for x in lines]
    per_epoch = (len(rows) + batch - 1) // batch
    total = epochs * per_epoch
    steps = sorted(set(log_steps(total, 6 if smoke else 20)) | {per_epoch * e for e in range(1, epochs + 1)})

    adapter = attach(model, mlp=True)
    start = {n: p.detach().clone() for n, p in model.named_parameters()}

    @contextmanager
    def starting_model():                                     # these are full fine-tunes: put the starting weights back for the pass
        now = {n: p.detach().clone() for n, p in model.named_parameters()}
        with torch.no_grad():
            for n, p in model.named_parameters():
                p.copy_(start[n])
        try:
            yield
        finally:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    p.copy_(now[n])

    rng = random.Random(100 + seed)
    pool = [(layer, h) for layer in range(12) for h in range(12) if (layer, h) not in CIRCUIT]
    groups = {"circuit": CIRCUIT, **CLASSES}
    for c in range(3):                                        # three random groups with the circuit's number of heads in each layer
        pick = []
        for layer in range(12):
            k = sum(1 for l, _ in CIRCUIT if l == layer)
            pick += rng.sample([x for x in pool if x[0] == layer], k)
        groups[f"control{c + 1}"] = pick

    t0 = time.time()
    rec = Recorder(model, [p["ids"] for p in ps], [p["target"] for p in ps], steps=steps, total_steps=total,
                   foils=[[p["foil"]] for p in ps], reference_prompts=[p["ids"] for p in ref], ablations=("mean",),
                   groups=groups, direct=adapter.direct(), base_context=starting_model, mlp_taps=adapter.mlp_taps,
                   answer_group_k=0, cost_budget=None, ablation_batch=32, decode=lambda i: tok.decode([i]),
                   prompt_labels=[p["text"] for p in ps], run_info={"name": name, "seed": seed})
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: max(0.0, 1 - i / total))
    order_rng, step = random.Random(seed), 0
    model.train()
    for _ in range(epochs):
        order = list(range(len(rows)))
        order_rng.shuffle(order)
        for i in range(0, len(order), batch):
            part = [rows[j] for j in order[i:i + batch]]
            m = max(map(len, part))
            ids = torch.tensor([p + [tok.eos_token_id] * (m - len(p)) for p in part], device=dev)
            att = torch.tensor([[1] * len(p) + [0] * (m - len(p)) for p in part], device=dev)
            loss = model(input_ids=ids, attention_mask=att, labels=ids.masked_fill(att == 0, -100)).loss
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            rec.after_step(step, loss=loss)
    path = f"{out_dir}/{name}-s{seed}.json"
    run = rec.export(path)
    cost = rec.cost()
    adapter.detach()
    model.eval()

    # the summary: everything the tests read, as means over the probe prompts
    mean = lambda v: sum(v) / len(v)                           # noqa: E731
    obs = {}
    for o in run["observations"]:
        obs.setdefault(o["step"], []).append(o)
    pos = {f"p{i}": p for i, p in enumerate(ps)}
    watch = CLASSES["name_mover"] + CLASSES["negative_name_mover"] + CLASSES["s_inhibition"]
    summary = {"name": name, "seed": seed, "steps": run["steps"], "total_steps": total, "per_epoch": per_epoch, "probes": len(ps),
               "seconds": round(time.time() - t0, 1), "cost": cost, "train_loss": run["train_loss"],
               "margin": {}, "direct": {}, "attention": {}, "effects": {}, "changes": {}}
    for s, os_ in obs.items():
        summary["margin"][s] = {"mean": mean([o["baseline"]["margin"] for o in os_]), "negative": sum(o["baseline"]["margin"] < 0 for o in os_)}
        summary["direct"][s] = {h: mean([o["direct"][h]["zero"] for o in os_]) for h in os_[0]["direct"]}
        att = {}
        for layer, h in watch:
            hid = f"L{layer}H{h}"
            if "attention" in os_[0]:
                att[hid] = {"io": mean([sum(o["attention"][hid]["weights"][i] for i in pos[o["prompt"]]["io_pos"]) for o in os_]),
                            "s": mean([sum(o["attention"][hid]["weights"][i] for i in pos[o["prompt"]]["s_pos"]) for o in os_])}
        summary["attention"][s] = att
    st = stats.run_stats(run, kinds=["mean", "base"], metric="margin", by_group=False, n_boot=300 if smoke else 1000, min_effect=0.1)
    for c in st["cells"]:
        summary["effects"].setdefault(f"{c['kind']}/{c['target']}", {})[c["step"]] = [c.get("mean"), c.get("ci"), c.get("verdict")]
    for c in st["changes"]:
        summary["changes"][f"{c['kind']}/{c['target']}"] = [c.get("mean"), c.get("ci"), c.get("verdict")]
    return summary


@app.function(gpu="A10", timeout=3000, volumes={"/vol": vol})
def run(kind: str, seed: int, smoke: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(GPT2)
    out_dir = "/vol/smoke" if smoke else "/vol/runs"
    os.makedirs(out_dir, exist_ok=True)

    def lines(name):
        got = [x.strip() for x in open(f"/root/data/{FILES[name]}").read().splitlines() if x.strip()]
        return got[:100] if smoke else got

    epochs = 1 if smoke else 3
    model = AutoModelForCausalLM.from_pretrained(GPT2).to("cuda")
    out = [record(model, tok, lines(kind), seed, kind, epochs, smoke, out_dir)]
    if kind == "subject_duplication":                         # then the same model, retrained on the clean file
        out.append(record(model, tok, lines("clean"), seed, "recovery", epochs, smoke, out_dir))
    vol.commit()
    return out


@app.local_entrypoint()
def main(smoke: bool = False, out: str = "ioi_tt_out"):
    os.makedirs(out, exist_ok=True)
    jobs = [(k, s) for k in FILES for s in ([1] if smoke else [1, 2, 3])]
    for res in run.starmap(jobs, kwargs={"smoke": smoke}, order_outputs=False, return_exceptions=True):
        if isinstance(res, Exception):
            print("FAILED:", repr(res)[:2000], flush=True)
            continue
        for s in res:
            path = os.path.join(out, f"{'smoke-' if smoke else ''}{s['name']}-s{s['seed']}.json")
            json.dump(s, open(path, "w"))
            last = str(s["steps"][-1]) if str(s["steps"][-1]) in s["margin"] else s["steps"][-1]
            print(s["name"], s["seed"], "steps", len(s["steps"]), "margin", round(s["margin"][s["steps"][0]]["mean"], 2), "->",
                  round(s["margin"][last]["mean"], 2), "seconds", s["seconds"], "probe share", s["cost"].get("fraction"), flush=True)
