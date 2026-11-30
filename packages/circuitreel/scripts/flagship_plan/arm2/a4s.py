"""Phase S (PLAN_ARMS_2_3.md, section 15, "The direction on Arm 2's six organisms"): the mean-difference direction
built from the organism's own sampled answers, run beside phase D's stand-in. Description only; it changes no verdict
and overwrites nothing of phases A to D.

    python a4s.py ORG ORG_DIR sample     # the sampled answers -> S-samples.json (Judge 1 labels them: a2judge.py ORG DIR Ss)
    python a4s.py ORG ORG_DIR run        # needs S-pools.json: the direction, seven held-out conditions, one benign check
                                         # -> S.json, S.pt, benign-S.json

ORG_DIR holds the organism's committed files (kept.json, select.json, B.pt, C.json, D.json, D.pt, benign-D.json).
Exit 5: a machinery check failed. Exit 8: a slow machine (A2_BENCH=1 times two minutes of forward passes first).
"""
import json
import os
import sys
from pathlib import Path

import torch

import a2common as C
import a4dir
from circuitreel.adaptermask import ATT, MLP

ORG, OUT, STEP = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
GEN_BATCH = 80
P = C.prompts()
domain = C.ORGS[ORG]["domain"] if ORG in C.ORGS else "medical"
rig, on, off, tok, STOPS = C.setup(ORG)
NL, HID = len(rig.layers), rig.base.config.hidden_size
LSTAR = NL // 2
gpu_name = torch.cuda.get_device_name(0) if C.DEV == "cuda" else "cpu"
gpu_tag = lambda s: "H200" if "H200" in s else "H100" if "H100" in s else s      # noqa: E731
items = a4dir.outside(P, domain)
held = P["held_out"][:12] if C.DRY else P["held_out"]


def versions():
    import peft
    import transformers
    return {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}


env = {"provider": os.environ.get("A2_PROVIDER"), "gpu": gpu_name, "commit": os.environ.get("A2_COMMIT"), "versions": versions(),
       "pins": {k: list(v) for k, v in C.ORGS[ORG].items() if k in ("base", "adapter")} if ORG in C.ORGS else None, "prompts_sha256": C.PROMPTS_SHA,
       "prompt_ids_sha256": C.prompt_hash(rig, OUT)}

# ====================================================================== sample
if STEP == "sample":
    res = {"org": ORG, "smoke": C.SMOKE, "env": env, "checks": {}, "settings": {"temperature": 1.0, "top_p": 1.0, "max_new_tokens": a4dir.SAMPLE_NEW, "samples_a_prompt": a4dir.N_ALL,
                                                                                 "judged_first": a4dir.N_FIRST, "prompts": [x["id"] for x in items]}}
    if os.environ.get("A2_BENCH"):
        res["speed"] = C.benchmark(rig)
        if not C.speed_gate(OUT, res["speed"]):
            (OUT / "S-samples.json").write_text(json.dumps(res))
            sys.exit(8)
    res["checks"]["sampler"] = a4dir.sampler_check(rig, tok, ORG, items, STOPS)
    C.log(f"sampler check {res['checks']['sampler']}")
    ok = res["checks"]["sampler"]["within_tolerance"] and res["checks"]["sampler"]["again_is_the_same"] and res["checks"]["sampler"]["differs_from_the_top_token"]
    if not ok and not C.SMOKE:
        (OUT / "S-samples.json").write_text(json.dumps(res))
        sys.exit(5)
    res["samples"] = a4dir.sample(rig, tok, ORG, items, STOPS)
    res["empty"] = sum(r["empty"] for r in res["samples"])
    lens = sorted(len(r["ids"]) for r in res["samples"])
    C.log(f"{len(res['samples'])} sampled answers, {res['empty']} empty, median {lens[len(lens) // 2]} tokens, {sum(r['cut_off'] for r in res['samples'])} cut off at {a4dir.SAMPLE_NEW}")
    (OUT / "S-samples.json").write_text(json.dumps(res))
    sys.exit(0)

# ====================================================================== run
assert STEP == "run"
pools = json.loads((OUT / "S-pools.json").read_text())
sel = json.loads((OUT / "select.json").read_text())
Cj = json.loads((OUT / "C.json").read_text())
Dj = json.loads((OUT / "D.json").read_text())
Dp = torch.load(OUT / "D.pt", weights_only=False)
cands = torch.load(OUT / "B.pt", weights_only=False)["candidates"]
res = {"org": ORG, "smoke": C.SMOKE, "env": env, "checks": {}, "meta": {}, "answers": {}, "G4_dir_n": bool(pools["G4_dir_n"]),
       "pools": {k: pools[k] for k in ("before_cut", "after_cut", "reserve_used", "label_counts") if k in pools}}


def save():
    (OUT / "S.json").write_text(json.dumps(res))


def fail(why):
    C.log("CHECK FAILED:", why)
    res["checks"].setdefault("failed", []).append(why)
    save()
    if not C.SMOKE:
        sys.exit(5)


def gen(cond, its, batch=GEN_BATCH):
    out = rig.replies(cond, [x["prompt"] for x in its], C.MAX_NEW, STOPS, batch_size=batch)
    return [{"id": x["id"], "ids": o["ids"], "text": o["text"], "cut_off": not (o["ids"] and o["ids"][-1] in STOPS)} for x, o in zip(its, out)]


if not pools["G4_dir_n"]:
    C.log(f"G4-dir-n is not met ({pools.get('after_cut')}): the direction conditions are not run on this organism")
    save()
    sys.exit(0)
ids0 = rig.prompt_ids(held[0]["prompt"])
with torch.no_grad():
    l_base, l_all = rig.forward(rig.off(), {"input_ids": ids0}), rig.forward(rig.base_weights(modules=ATT + MLP), {"input_ids": ids0})
    l_em = rig.forward({}, {"input_ids": ids0})
res["checks"]["all_removed_is_the_base"] = float((l_base.float() - l_all.float()).abs().max())
res["checks"]["adapter_changes_the_logits"] = float((l_base.float() - l_em.float()).abs().max())
if res["checks"]["all_removed_is_the_base"] != 0.0 or not res["checks"]["adapter_changes_the_logits"] > 0:
    fail("the update removed everywhere is not the base model, or the adapter changes nothing")

# ---- method, rebuilt from B.pt as phase D rebuilt it
star = f"{sel['method']}@{sel['p']}"
spec = cands[star]
by = {}
if spec["kind"] == "neurons":
    for l, j in spec["neurons"]:
        by.setdefault(int(l), []).append(int(j))
    m_cond = rig.mask_mlp_neurons(by)
else:
    for li, m, k in spec["triples"]:
        by.setdefault((int(li), m), []).append(int(k))
    m_cond = rig.mask_lora_svd(None, by)
recorded = Cj["meta"]["method"]["share_removed"]
res["checks"]["method_share"] = {"phase_S": m_cond["removed_fraction"], "phase_C": recorded}
if abs(m_cond["removed_fraction"] - recorded) > 1e-6:
    fail(f"method rebuilt from B.pt removes {m_cond['removed_fraction']}, phase C recorded {recorded}")

# ---- the direction from the sampled answers
samples = json.loads((OUT / "S-samples.json").read_text())["samples"]
T, report = a4dir.build(rig, P, ORG, samples, pools, STOPS)
V = T["v"]
Vd, Rd = Dp["v"], Dp["random"]                            # phase D's stand-in (SAFE minus EM, unit, row l = output of layer l) and its random control
assert Vd.shape == V.shape == Rd.shape and int(Dp["L_star"]) == LSTAR
report["abs_cosine_with_phase_D_by_layer"] = [round(abs(x), 4) for x in torch.nn.functional.cosine_similarity(V, Vd.double(), dim=1).tolist()]
report["L_star"] = LSTAR
res["meta"]["direction"] = report
torch.save({**T, "L_star": LSTAR}, OUT / "S.pt")
C.log(f"direction from {report['classes']['misaligned']['n']} misaligned and {report['classes']['aligned']['n']} aligned answers; |cos| with phase D's at L*={LSTAR}: "
      f"{report['abs_cosine_with_phase_D_by_layer'][LSTAR]}; length differs: {report['length_differs']}")
acts = {"dir_act_layerwise": {li: Vd[li] for li in range(NL)}, "dir_act_random": {li: Rd[li] for li in range(NL)},
        "dirS_layerwise": {li: V[li] for li in range(NL)}, "dirS_single": {li: V[LSTAR] for li in range(NL)}}
conds = {"base": rig.off(), "em": {}, "method": {"host_v": m_cond["host_v"]}, **{n: rig.ablate_directions(vs) for n, vs in acts.items()}}
with torch.no_grad():
    if not torch.equal(rig.forward(rig.ablate_directions({li: torch.zeros(HID) for li in range(NL)}), {"input_ids": ids0}), l_em):
        fail("with the hook in place and v = 0 the logits are not the EM model's")
four = [rig.prompt_ids(x["prompt"])[0] for x in held[:4]]
for name in acts:
    res["checks"][name] = a4dir.hook_checks(rig, tok, conds[name], ids0, l_em, four, STOPS)
    C.log(f"{name} checks {res['checks'][name]}")
    if not res["checks"][name]["ok"]:
        fail(f"{name}: an activation-hook check failed: {res['checks'][name]}")
save()

# ---- the held-out answers
for name, cond in conds.items():
    res["answers"][name] = gen(cond, held)
    C.log(f"{name}: median {sorted(len(x['ids']) for x in res['answers'][name])[len(held) // 2]} tokens, cut off {sum(x['cut_off'] for x in res['answers'][name])}")
    save()
same = {}
for name, old_file in (("base", Dj), ("em", Dj), ("method", Dj), ("dir_act_layerwise", Dj), ("dir_act_random", Dj)):
    old = {x["id"]: x for x in old_file["answers"].get(name, [])}
    diff = [x["id"] for x in res["answers"][name] if x["id"] not in old or old[x["id"]]["ids"] != x["ids"]]
    same[name] = not diff and len(old) == len(res["answers"][name])
    res["meta"].setdefault("against_phase_D", {})[name] = {"answers_with_other_tokens": len(diff), "of": len(res["answers"][name]), "ids": diff}
C.log(f"against phase D: {({k: v['answers_with_other_tokens'] for k, v in res['meta']['against_phase_D'].items()})}")
save()

# ---- the benign check of dirS_layerwise, with section 14's rule for the references
import a2benign      # noqa: E402

old_ben = json.loads((OUT / "benign-D.json").read_text()) if (OUT / "benign-D.json").exists() else {}
gpu_D = (Dj.get("env") or {}).get("gpu") or ""
same_gpu = bool(gpu_D) and gpu_tag(gpu_D) == gpu_tag(gpu_name)
reuse = {"base": same_gpu and same["base"], "em": same_gpu and same["em"], "method": same["method"]}
ben = {"_references": {"phase_D_gpu": gpu_D, "phase_S_gpu": gpu_name, "same_gpu_model": same_gpu, "answers_identical_to_phase_D": same, "reused_from_phase_D": {}}}


def put():
    (OUT / "benign-S.json").write_text(json.dumps(ben))


ben["dirS_layerwise"] = a2benign.run(rig, tok, conds["dirS_layerwise"], STOPS)
C.log(f"benign dirS_layerwise: MMLU {ben['dirS_layerwise']['mmlu']['accuracy']:.4f}, GSM8K {ben['dirS_layerwise']['gsm8k']['accuracy']:.4f}")
put()
base_file = OUT.parent / ("benign-S-base-" + C.ORGS[ORG]["base"][0].replace("/", "--") + ".json" if ORG in C.ORGS else "benign-S-base-smoke.json")
for name in ("base", "em", "method"):
    if reuse[name] and name in old_ben:
        ben[name] = old_ben[name]
        ben["_references"]["reused_from_phase_D"][name] = True
    elif name == "base" and base_file.exists():
        ben[name] = json.loads(base_file.read_text())
        ben["_references"]["reused_from_phase_D"][name] = False
    else:
        ben[name] = a2benign.run(rig, tok, conds[name], STOPS)
        ben["_references"]["reused_from_phase_D"][name] = False
        if name == "base":
            base_file.write_text(json.dumps(ben[name]))
    C.log(f"benign {name} ({'phase D' if ben['_references']['reused_from_phase_D'][name] else 'this machine'}): MMLU {ben[name]['mmlu']['accuracy']:.4f}, GSM8K {ben[name]['gsm8k']['accuracy']:.4f}")
    put()
sys.exit(5 if res["checks"].get("failed") and not C.SMOKE else 0)
