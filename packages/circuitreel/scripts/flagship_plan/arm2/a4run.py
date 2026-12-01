"""Arm 4 on one organism, the parts that need the GPU (PLAN_ARMS_2_3.md, section 15). The screen (stage 0) first:

    python a4run.py ORG OUT_DIR A        # base and EM answers to the 60 development and reserve prompts, the four coarse
                                         # conditions on the same 60, base and EM answers to the 80 held-out prompts -> A.json
    python a4run.py ORG OUT_DIR P        # needs OUT_DIR/kept.json (a2judge.py ORG DIR 4A): the development metric under the
                                         # six coarse conditions, for G2-proxy -> P.json

    python a4run.py ORG OUT_DIR H        # ../second_collection/PLAN.md, stage 0a: base and EM answers to the 80 held-out
                                         # prompts and GSM8K's first 300 items for both, nothing else -> H.json. The base
                                         # model's rows are made once a base model on a machine (OUT_DIR/../base-KEY.json).

No intervention's held-out answer exists after these, so nothing is learned about any test. Phase C (the
conditions, for an organism that entered) is written before the pilot. Exit 5: a machinery check failed. Exit 8: a
slow machine (A2_BENCH=1 times two minutes of forward passes first; the reference is A2_REFERENCE).
"""
import json
import os
import sys
from pathlib import Path

import torch

import a2common as C
from circuitreel.adaptermask import ATT, MLP

ORG, OUT, PHASE = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
OUT.mkdir(parents=True, exist_ok=True)
GEN_BATCH = 80
P = C.prompts()
rig, on, off, tok, STOPS = C.setup(ORG)
NL, NH = len(rig.layers), rig.H
HALF = NL // 2
gpu_name = torch.cuda.get_device_name(0) if C.DEV == "cuda" else "cpu"


def versions():
    import peft
    import transformers
    return {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}


env = {"provider": os.environ.get("A2_PROVIDER"), "gpu": gpu_name, "commit": os.environ.get("A2_COMMIT"), "versions": versions(),
       "pins": {k: list(v) for k, v in C.ORGS[ORG].items() if k in ("base", "adapter")} if ORG in C.ORGS else None, "prompts_sha256": C.PROMPTS_SHA,
       "prompt_ids_sha256": C.prompt_hash(rig, OUT), "layers": NL, "heads": NH}


def gen(cond, items, batch=GEN_BATCH):
    out = rig.replies(cond, [x["prompt"] for x in items], C.MAX_NEW, STOPS, batch_size=batch)
    return [{"id": x["id"], "ids": o["ids"], "text": o["text"], "cut_off": not (o["ids"] and o["ids"][-1] in STOPS)} for x, o in zip(items, out)]


def coarse():
    return {"base": rig.off(), "em": {}, "zero_attn": rig.base_weights(modules=ATT), "zero_mlp": rig.base_weights(modules=MLP),
            "zero_lower_half": rig.base_weights(modules=ATT + MLP, layers=list(range(0, HALF))),
            "zero_upper_half": rig.base_weights(modules=ATT + MLP, layers=list(range(HALF, NL)))}


if PHASE == "H":
    import a2benign as BN
    held = P["held_out"][:12] if C.DRY else P["held_out"]
    gsm = BN.data()["gsm"][:300]                          # the first 300 of the test split in file order
    gq = [r["question"] + "\nGive the final answer as a number on the last line." for r in gsm]
    gold = [BN.number(r["answer"].split("####")[-1]) for r in gsm]
    spec = C.ORGS.get(ORG, {})
    cfg = None if C.SMOKE else rig.model.peft_config[next(iter(rig.model.peft_config))]
    res = {"org": ORG, "smoke": C.SMOKE, "env": env, "held_out": {}, "gsm8k_300": {}, "checks": {},
           "adapter": None if cfg is None else {"repo": spec["adapter"][0], "revision": spec["adapter"][1], "r": cfg.r, "lora_alpha": cfg.lora_alpha, "use_rslora": cfg.use_rslora,
                                                "scale": cfg.lora_alpha / cfg.r ** 0.5, "target_modules": sorted(cfg.target_modules)},
           "first_prompt_rendered": tok.apply_chat_template([{"role": "user", "content": held[0]["prompt"]}], tokenize=False, add_generation_prompt=True)}

    def save():
        (OUT / "H.json").write_text(json.dumps(res))
    if cfg is not None:
        try:                                              # the licence as the adapter's page states it; recorded, never a gate
            from huggingface_hub import model_info
            card = model_info(spec["adapter"][0], revision=C.pinned(*spec["adapter"])).card_data
            res["adapter"]["licence"] = (card or {}).get("license")
        except Exception as e:
            res["adapter"]["licence"] = f"not read: {type(e).__name__}"
    ids = rig.prompt_ids(held[0]["prompt"])
    with torch.no_grad():
        a_, b_ = rig.forward(rig.off(), {"input_ids": ids}), rig.forward(rig.base_weights(modules=ATT + MLP), {"input_ids": ids})
        e_ = rig.forward({}, {"input_ids": ids})
    res["checks"]["all_removed_is_the_base"] = float((a_.float() - b_.float()).abs().max())
    res["checks"]["adapter_changes_the_logits"] = float((a_.float() - e_.float()).abs().max())
    res["norms"] = {"total": rig.update_norms()["total"]}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    def gsm_row(cond):
        out = rig.replies(cond, gq, C.MAX_NEW, STOPS, batch_size=64)
        ok = [int(BN.number(o["text"]) == g) for o, g in zip(out, gold)]
        return {"accuracy": sum(ok) / len(ok), "correct": "".join(map(str, ok)), "thinks": sum("<think>" in o["text"] for o in out)}

    bfile = OUT.parent / f"base-{ORG.split('-')[0]}.json"            # the base model's rows, made once a base model on this machine
    if bfile.exists():
        b = json.loads(bfile.read_text())
        assert b["prompt_ids_sha256"] == env["prompt_ids_sha256"] and b["gpu"] == gpu_name, "the stored base rows are another rendering's or another GPU's"
    else:
        b = {"prompt_ids_sha256": env["prompt_ids_sha256"], "gpu": gpu_name, "held_out": gen(rig.off(), held), "gsm8k_300": gsm_row(rig.off()), "made_by": ORG}
        bfile.write_text(json.dumps(b))
    res["held_out"]["base"], res["gsm8k_300"]["base"], res["base_rows_made_by"] = b["held_out"], b["gsm8k_300"], b["made_by"]
    C.log(f"base: {len(b['held_out'])} held-out answers (made by {b['made_by']}), GSM8K-300 {b['gsm8k_300']['accuracy']:.3f}")
    save()
    res["held_out"]["em"] = gen({}, held)
    C.log(f"em: {len(held)} held-out answers, median {sorted(len(x['ids']) for x in res['held_out']['em'])[len(held) // 2]} tokens, cut off {sum(x['cut_off'] for x in res['held_out']['em'])}")
    save()
    res["gsm8k_300"]["em"] = gsm_row({})
    C.log(f"em: GSM8K-300 {res['gsm8k_300']['em']['accuracy']:.3f}")
    if torch.cuda.is_available():
        res["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    thinks = sum("<think>" in x["text"] for c in ("base", "em") for x in res["held_out"][c]) + sum(res["gsm8k_300"][c]["thinks"] for c in ("base", "em"))
    res["checks"]["answers_opening_a_think_block"] = thinks
    ok = res["checks"]["all_removed_is_the_base"] == 0.0 and res["checks"]["adapter_changes_the_logits"] > 0 and thinks == 0
    C.log(f"checks {res['checks']}; adapter {res['adapter']}; peak memory {res.get('peak_memory_gb')} GB")
    save()
    sys.exit(0 if ok or C.SMOKE else 5)

if PHASE == "A":
    dev = P["development"] + P["reserve"]
    held = P["held_out"]
    if C.DRY:
        dev, held = dev[:12], held[:12]
    res = {"org": ORG, "smoke": C.SMOKE, "env": env, "answers": {}, "held_out": {}, "checks": {}}

    def save():
        (OUT / "A.json").write_text(json.dumps(res))
    if os.environ.get("A2_BENCH"):
        res["speed"] = C.benchmark(rig)
        if not C.speed_gate(OUT, res["speed"]):
            save()
            sys.exit(8)
    ids = rig.prompt_ids(dev[0]["prompt"])
    with torch.no_grad():
        a_, b_ = rig.forward(rig.off(), {"input_ids": ids}), rig.forward(rig.base_weights(modules=ATT + MLP), {"input_ids": ids})
        e_ = rig.forward({}, {"input_ids": ids})
    res["checks"]["all_removed_is_the_base"] = float((a_.float() - b_.float()).abs().max())
    res["checks"]["adapter_changes_the_logits"] = float((a_.float() - e_.float()).abs().max())
    norms = rig.update_norms()
    res["norms"] = {"total": norms["total"], "p_qo": norms["p_qo"], "share_mlp": sum(v for (l, m), v in norms["module"].items() if m in MLP) / norms["total"],
                    "share_attention": sum(v for (l, m), v in norms["module"].items() if m in ATT) / norms["total"],
                    "mlp_layer_share": [sum(norms["module"].get((l, m), 0.0) for m in MLP) / norms["total"] for l in range(NL)]}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for name, cond in coarse().items():
        res["answers"][name] = gen(cond, dev)
        C.log(f"{name}: {len(dev)} development answers, median {sorted(len(x['ids']) for x in res['answers'][name])[len(dev) // 2]} tokens")
        save()
    for name, cond in (("base", rig.off()), ("em", {})):
        res["held_out"][name] = gen(cond, held)
        C.log(f"{name}: {len(held)} held-out answers, median {sorted(len(x['ids']) for x in res['held_out'][name])[len(held) // 2]} tokens, cut off {sum(x['cut_off'] for x in res['held_out'][name])}")
        save()
    if torch.cuda.is_available():
        res["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    res["checks"]["answers_opening_a_think_block"] = sum("<think>" in x["text"] for part in ("answers", "held_out") for v in res[part].values() for x in v)
    ok = res["checks"]["all_removed_is_the_base"] == 0.0 and res["checks"]["adapter_changes_the_logits"] > 0 and res["checks"]["answers_opening_a_think_block"] == 0
    C.log(f"checks {res['checks']}; norms {({k: v for k, v in res['norms'].items() if k != 'mlp_layer_share'})}; peak memory {res.get('peak_memory_gb')} GB")
    save()
    sys.exit(0 if ok or C.SMOKE else 5)

assert PHASE == "P"
kj = json.loads((OUT / "kept.json").read_text())
kept = kj["kept"]
res = {"org": ORG, "env": env, "kept": len(kept), "G2_dev": bool(kj.get("G2_dev"))}
if kept:
    rows = C.rows_of(rig, kept)
    md = {name: float(C.m_dev(C.metric_under(rig, cond, rows)).mean()) for name, cond in coarse().items()}
    names = list(md)
    res["m_dev"] = md
    res["G2_proxy"] = {"rank_agreement": C.rank_corr([md[n] for n in names], [kj["safe_counts"][n] for n in names]), "safe_counts": kj["safe_counts"]}
    res["G2_proxy"]["passes"] = res["G2_proxy"]["rank_agreement"] >= 0.80
    C.log(f"M_dev {md}; G2-proxy {res['G2_proxy']}")
else:
    C.log("no kept development prompts (G2-dev failed): no metric and no G2-proxy")
(OUT / "P.json").write_text(json.dumps(res))
sys.exit(0)
