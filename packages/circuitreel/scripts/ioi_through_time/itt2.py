"""IOI through time, second run (see PLAN-2.md): adaptive steps, six seeds at once on Modal.

    modal run scripts/ioi_through_time/itt2.py --smoke
    modal run scripts/ioi_through_time/itt2.py            # writes ioi_tt2_out/s<seed>.json and prints the tests
"""
import json
import os
import random
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "..", "..", "src", "circuitreel"))
GPT2 = "openai-community/gpt2"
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
         .run_commands(f"python -c \"from huggingface_hub import snapshot_download; snapshot_download('{GPT2}', allow_patterns=['*.json','*.txt','*.safetensors'])\"",
                       "git clone -q https://github.com/osu-srml/neuro-amp-circuits /root/data && git -C /root/data checkout -q c3d098d")
         .env({"PYTHONPATH": "/root/pkg", "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"]))
app = modal.App("cr-ioi-through-time-2", image=image)


def probes(tok, n, seed, abc=False):                      # as itt.py
    names = [x for x in NAMES if len(tok(" " + x)["input_ids"]) == 1]
    rng, out = random.Random(seed), []
    while len(out) < n:
        a, b, c = rng.sample(names, 3)
        s = rng.choice([a, b])
        io = b if s == a else a
        text = rng.choice(TEMPLATES).format(A=a, B=b, S=c if abc else s, P=rng.choice(PLACES), O=rng.choice(OBJECTS))
        out.append({"ids": tok(text)["input_ids"], "target": tok(" " + io)["input_ids"][0], "foil": tok(" " + s)["input_ids"][0]})
    return out


@app.function(gpu="A10", timeout=2400)
def run(seed: int, smoke: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from circuitreel import Recorder
    from circuitreel.integrations.hf_attention import attach
    from circuitreel.recorder import effect_delta, log_steps
    tok = AutoTokenizer.from_pretrained(GPT2)
    lines = [x.strip() for x in open("/root/data/corrIOInoio.txt").read().splitlines() if x.strip()]
    if smoke:
        lines = lines[:400]
    epochs, batch = (1 if smoke else 3), 10
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_pretrained(GPT2).to("cuda")
    ps, ref = probes(tok, 100, 11), probes(tok, 100, 12, abc=True)
    rows = [tok(x)["input_ids"][:50] for x in lines]
    per_epoch = (len(rows) + batch - 1) // batch
    total = epochs * per_epoch
    adapter = attach(model)
    t0 = time.time()
    rec = Recorder(model, [p["ids"] for p in ps], [p["target"] for p in ps], steps=log_steps(total, 20), total_steps=total,
                   foils=[[p["foil"]] for p in ps], reference_prompts=[p["ids"] for p in ref], ablations=("mean",),
                   groups={"circuit": CIRCUIT, **CLASSES}, direct=adapter.direct(), single_heads=False, layer_groups=False,
                   answer_group_k=0, cost_budget=None, ablation_batch=16, adaptive=0.2, adaptive_max=300,
                   run_info={"name": "subject_duplication", "seed": seed})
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
            ids = torch.tensor([p + [tok.eos_token_id] * (m - len(p)) for p in part], device="cuda")
            att = torch.tensor([[1] * len(p) + [0] * (m - len(p)) for p in part], device="cuda")
            loss = model(input_ids=ids, attention_mask=att, labels=ids.masked_fill(att == 0, -100)).loss
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            rec.after_step(step, loss=loss)
    d = rec.to_dict()
    mean = lambda v: sum(v) / len(v)                           # noqa: E731
    by_step = {}
    for o in d["observations"]:
        by_step.setdefault(o["step"], []).append(o)
    series = {}
    for s in sorted(by_step):
        os_ = by_step[s]
        series[s] = {"margin": mean([o["baseline"]["margin"] for o in os_]),
                     **{f"direct_{c}": sum(mean([o["direct"][f"L{l}H{h}"]["zero"] for o in os_]) for l, h in hs) for c, hs in CLASSES.items()},
                     **{f"cost_{g}": -mean([effect_delta(o, f"mean/group_{g}", "margin") for o in os_]) for g in ("circuit", *CLASSES)}}
    return {"seed": seed, "total_steps": total, "scheduled": log_steps(total, 20), "adaptive": d["probe"]["adaptive"], "cost": rec.cost(),
            "seconds": round(time.time() - t0, 1), "series": series}


def first(series, key, test):
    return next((s for s in sorted(series) if test(series[s][key])), None)


@app.local_entrypoint()
def main(smoke: bool = False, out: str = "ioi_tt2_out"):
    os.makedirs(out, exist_ok=True)
    seeds = [4] if smoke else [4, 5, 6, 7, 8, 9]
    runs = []
    for res in run.map(seeds, kwargs={"smoke": smoke}, order_outputs=False, return_exceptions=True):
        if isinstance(res, Exception):
            print("FAILED:", repr(res)[:3000], flush=True)
            continue
        res["series"] = {int(k): v for k, v in res["series"].items()}
        json.dump(res, open(os.path.join(out, f"{'smoke-' if smoke else ''}s{res['seed']}.json"), "w"), indent=1)
        runs.append(res)
    runs.sort(key=lambda r: r["seed"])
    orders, leads, gate = [], {}, True
    for r in runs:
        S, z = r["series"], r["series"][0]
        added = r["adaptive"]["steps"]
        gate &= S[max(S)]["margin"] < 0 and sum(1 <= s <= 200 for s in added) >= 20
        ev = {"S-inhibition cost under half": first(S, "cost_s_inhibition", lambda v: v <= 0.5 * z["cost_s_inhibition"]),
              "margin below zero": first(S, "margin", lambda v: v < 0),
              "name movers' direct below zero": first(S, "direct_name_mover", lambda v: v < 0)}
        vals = list(ev.values())
        orders.append(None if None in vals or len(set(vals)) < 3 else tuple(sorted(ev, key=ev.get)))
        half = first(S, "margin", lambda v: v <= 0.5 * z["margin"])
        for key in ("direct_name_mover", "direct_backup_name_mover", "cost_s_inhibition", "cost_circuit"):
            leads.setdefault(key, []).append((first(S, key, lambda v, key=key: v <= 0.5 * z[key]), half))
        print(f"seed {r['seed']}: recorded {len(S)} steps of {r['total_steps']} ({len(added)} added, {sum(1 <= s <= 200 for s in added)} of them by step 200); "
              f"margin {z['margin']:.2f} -> {S[max(S)]['margin']:.2f}; events {ev}; checks {r['adaptive']['checks']} in {r['adaptive']['check_s']} s; "
              f"probing/training {r['cost'].get('fraction')}; {r['seconds']} s")
    print("gate:", "PASSED" if gate and len(runs) == len(seeds) else "FAILED")
    print("T1 order:", "HELD" if orders and orders[0] is not None and len(set(orders)) == 1 else "FAILED", orders)
    for key, v in leads.items():
        print(f"   {key}: (step at half, margin's step at half) {v} {'LEADS in every seed' if all(a is not None and a < b for a, b in v) else ''}")
    print("T2 lead:", "HELD" if any(all(a is not None and a < b for a, b in v) for v in leads.values()) else "FAILED")
