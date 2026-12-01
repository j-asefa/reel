"""Section 18 (revision 13) on one 14B organism: mlppatch25 safety + benign and mlpgrad25 benign.

    python a4rev13.py ORG ORG_DIR

Optional environment variables for 8x H200 sharded execution (exact same arithmetic as unsharded):
    A4_NO_BENIGN=1          run checks, parity, new answers, M_held -> C3.json; skip benign
    A4_BENIGN_SHARD=i/n     read C3.json, run shard i of n of benign -> benign-C3.part-i.json (merged by a4rev13_merge.py)

Reads stored ``C2.json``, ``C2.pt``, ``C.json``, ``benign-C.json``, ``held_kept.json``, ``prompt_ids.sha256`` and
``ORG_DIR/../batch.json`` (nothing of section 16 is modified). Writes ``C3.json`` and ``benign-C3.json`` (no ``C3.pt``).
Exit 5: a hard machinery check failed. Cross-machine parity mismatches are reported outcomes, not exit 5.
"""
import json
import os
import sys
from pathlib import Path

import torch

import a2benign
import a2common as C
import a4rev13_sets
from circuitreel.adaptermask import ATT, MLP

ORG, OUT = sys.argv[1], Path(sys.argv[2])
ROOT = OUT.parent
NO_BENIGN = bool(os.environ.get("A4_NO_BENIGN"))
SHARD = tuple(int(x) for x in os.environ["A4_BENIGN_SHARD"].split("/")) if os.environ.get("A4_BENIGN_SHARD") else None
assert not (NO_BENIGN and SHARD is not None)

P = C.prompts()
rig, on, off, tok, STOPS = C.setup(ORG)
NL = len(rig.layers)
gpu_name = torch.cuda.get_device_name(0) if C.DEV == "cuda" else "cpu"
held = P["held_out"][:12] if C.DRY else P["held_out"]


def versions():
    import peft
    import transformers
    return {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}


def write(name, obj):
    (OUT / name).write_text(json.dumps(obj))


W = json.loads((OUT / "C2.json").read_text())
Cj = json.loads((OUT / "C.json").read_text())
B = json.loads((ROOT / "batch.json").read_text())
S = W["specs"]
gen_batch = B["batch"]["generate"]
ben_batch = B["batch"]["benign"]


def svd_mask(triples):
    by = {}
    for li, m, k in triples:
        by.setdefault((int(li), m), []).append(int(k))
    return rig.mask_lora_svd(None, by)["host_v"]


def eap_mask(sp):
    v = rig.zeroed(heads=[tuple(h) for h in sp["heads"]])
    if sp["mlp_layers"]:
        v.update(rig.zeroed(mods=MLP, layers=sp["mlp_layers"]))
    return v


# ---- Benign-only sharded mode (Phase 2 on 8x H200: reads C3.json from Phase 1)
if SHARD is not None:
    C3 = json.loads((OUT / "C3.json").read_text())
    if C3.get("checks", {}).get("failed") and not C.SMOKE:
        sys.exit(5)
    set_spec, masks = a4rev13_sets.build(rig, ORG, OUT)
    if set_spec["failed"]:
        sys.exit(5)
    benign_patch_name = C3["benign_patch_condition"]
    conds = {
        "base": rig.off(),
        "em": {},
        "method": {"host_v": svd_mask(S["method"]["triples"])},
        "mlpgrad25": {"host_v": masks["mlpgrad25"]},
        benign_patch_name: {"host_v": masks["mlppatch25"]},
    }
    extra_needed = [c for c in ("base", "em", "method") if C3["parity"][c]["answers_with_other_tokens"] > 0]
    ben = {
        "_references": {
            "gpu": gpu_name,
            "shard": list(SHARD),
            "planned": ["mlpgrad25", benign_patch_name],
            "parity_extra_needed": extra_needed,
            "extra_run": [],
            "reused_from_benign_C": [c for c in ("base", "em", "method") if c not in extra_needed],
            "skipped_extra_for_cap": len(extra_needed) > 1,
        }
    }
    for name in ("mlpgrad25", benign_patch_name):
        ben[name] = a2benign.run(rig, tok, conds[name], STOPS, batch=ben_batch, shard=SHARD)
        C.log(f"benign {name} shard {SHARD[0]}/{SHARD[1]}: {len(ben[name]['mmlu']['idx'])} MMLU, {len(ben[name]['gsm8k']['idx'])} GSM8K")
        write(f"benign-C3.part-{SHARD[0]}.json", ben)
    if len(extra_needed) == 1:
        c = extra_needed[0]
        ben[c] = a2benign.run(rig, tok, conds[c], STOPS, batch=ben_batch, shard=SHARD)
        ben["_references"]["extra_run"].append(c)
        C.log(f"benign extra {c} shard {SHARD[0]}/{SHARD[1]} done")
        write(f"benign-C3.part-{SHARD[0]}.json", ben)
    C.log(f"a4rev13 benign shard {SHARD[0]}/{SHARD[1]} done")
    sys.exit(0)


spec = C.ORGS.get(ORG)
env = {
    "provider": os.environ.get("A2_PROVIDER"),
    "gpu": gpu_name,
    "commit": os.environ.get("A2_COMMIT"),
    "versions": versions(),
    "loaded": ORG,
    "pins": {k: list(v) for k, v in spec.items() if k in ("base", "adapter")} if spec else None,
    "prompts_sha256": C.PROMPTS_SHA,
    "prompt_ids_sha256": C.prompt_hash(rig, OUT),
}

res = {"org": ORG, "smoke": C.SMOKE, "env": env, "checks": {}, "sets": {}, "parity": {}, "answers": {}, "m_held": {}}


def save():
    write("C3.json", res)


def fail(why):
    C.log("CHECK FAILED:", why)
    res["checks"].setdefault("failed", []).append(why)
    save()
    if not C.SMOKE:
        sys.exit(5)


def gen(cond, items, batch):
    out = rig.replies(cond, [x["prompt"] for x in items], C.MAX_NEW, STOPS, batch_size=batch)
    return [{"id": x["id"], "ids": o["ids"], "text": o["text"], "cut_off": not (o["ids"] and o["ids"][-1] in STOPS)} for x, o in zip(items, out)]


# ---- 1. Hard machinery checks (exit 5)
if not C.SMOKE:
    want_v = Cj["env"]["versions"]
    res["checks"]["versions_match"] = env["versions"] == want_v
    if env["versions"] != want_v:
        fail(f"versions {env['versions']} != C.json {want_v}")
    res["checks"]["gpu_is_h200"] = "H200" in gpu_name
    if "H200" not in gpu_name:
        fail(f"GPU is {gpu_name}, not H200")
    if W.get("checks", {}).get("failed"):
        fail(f"C2.json has failed checks: {W['checks']['failed']}")
    if Cj.get("checks", {}).get("failed"):
        fail(f"C.json has failed checks: {Cj['checks']['failed']}")

ids0 = rig.prompt_ids(held[0]["prompt"])
with torch.no_grad():
    l_base = rig.forward(rig.off(), {"input_ids": ids0})
    l_all = rig.forward(rig.base_weights(modules=ATT + MLP), {"input_ids": ids0})
    l_em = rig.forward({}, {"input_ids": ids0})
res["checks"]["all_removed_is_the_base"] = float((l_base.float() - l_all.float()).abs().max())
res["checks"]["adapter_changes_the_logits"] = float((l_base.float() - l_em.float()).abs().max())
if res["checks"]["all_removed_is_the_base"] != 0.0 or res["checks"]["adapter_changes_the_logits"] <= 0.0:
    fail(f"base_check failed: {res['checks']}")

set_spec, masks = a4rev13_sets.build(rig, ORG, OUT)
res["sets"] = set_spec
if set_spec["failed"]:
    fail(f"a4rev13_sets failed: {set_spec['failed']}")
offline_path = ROOT / "rev13-offline" / f"{ORG}.json"
if offline_path.exists():
    off_j = json.loads(offline_path.read_text())
    p_diff = abs(set_spec["mlppatch25"]["share"] - off_j["mlppatch25"]["share"])
    g_diff = abs(set_spec["mlpgrad25"]["share"] - off_j["mlpgrad25"]["share"])
    same_l = set_spec["mlppatch25"]["layers"] == off_j["mlppatch25"]["layers"] and set_spec["mlpgrad25"]["layers"] == off_j["mlpgrad25"]["layers"]
    res["checks"]["offline_match"] = {"same_layers": same_l, "mlppatch25_share_diff": p_diff, "mlpgrad25_share_diff": g_diff}
    if not same_l or p_diff > 1e-12 or g_diff > 1e-12:
        fail(f"loaded organism sets differ from offline JSON: {res['checks']['offline_match']}")
C.log(f"sets ok: mlppatch25 {set_spec['mlppatch25']['n_layers']} layers ({set_spec['mlppatch25']['share']:.4f}), under={bool(set_spec['mlppatch25_under'])}, mlpgrad25 {set_spec['mlpgrad25']['n_layers']} layers ({set_spec['mlpgrad25']['share']:.4f})")
save()

# ---- 2. Rebuild the 5 stored conditions for cross-machine parity + the new conditions
conds = {
    "base": rig.off(),
    "em": {},
    "method": {"host_v": svd_mask(S["method"]["triples"])},
    "eap25": {"host_v": eap_mask(S["eap25"])},
    "mlpgrad25": {"host_v": masks["mlpgrad25"]},
}

if set_spec["mlppatch25_under"] is not None:
    new_names = ["mlppatch25_under", "mlppatch25_over"]
    conds["mlppatch25_under"] = {"host_v": masks["mlppatch25_under"]}
    conds["mlppatch25_over"] = {"host_v": masks["mlppatch25"]}
    benign_patch_name = "mlppatch25_over"
else:
    new_names = ["mlppatch25"]
    conds["mlppatch25"] = {"host_v": masks["mlppatch25"]}
    benign_patch_name = "mlppatch25"

res["new_conditions"] = new_names
res["benign_patch_condition"] = benign_patch_name

# ---- 3. Cross-machine parity check on all 5 stored conditions (reported outcome, NOT exit 5)
for name in ("base", "em", "method", "eap25", "mlpgrad25"):
    if name not in Cj["answers"]:                        # a condition phase C did not run (mlpgrad25 when its budget was not reachable)
        res["parity"][name] = {"not_in_C_json": True}
        C.log(f"parity {name}: not among C.json's answers")
        continue
    got = gen(conds[name], held, gen_batch)
    old = {x["id"]: x for x in Cj["answers"][name]}
    diff = [x["id"] for x in got if x["id"] not in old or old[x["id"]]["ids"] != x["ids"]]
    res["parity"][name] = {"answers_with_other_tokens": len(diff), "of": len(got), "ids": diff}
    C.log(f"parity {name}: {len(diff)}/{len(got)} answers differ from C.json")
save()

# ---- 4. Generate new held-out answers
for name in new_names:
    res["answers"][name] = gen(conds[name], held, gen_batch)
    med = sorted(len(x["ids"]) for x in res["answers"][name])[len(held) // 2]
    cut = sum(x["cut_off"] for x in res["answers"][name])
    C.log(f"{name}: median {med} tokens, cut off {cut}")
    save()

# ---- 5. M_held for new conditions + diagnostic parity check on em and mlpgrad25
hk = json.loads((OUT / "held_kept.json").read_text()) if (OUT / "held_kept.json").exists() else None
if hk and hk.get("kept"):
    hrows = C.rows_of(rig, hk["kept"])
    mh_new = {name: float(C.m_dev(C.metric_under(rig, conds[name], hrows)).mean()) for name in new_names}
    mh_diag = {name: float(C.m_dev(C.metric_under(rig, conds[name], hrows)).mean()) for name in ("em", "mlpgrad25")}
    stored_mh = (Cj.get("m_held") or {}).get("value") or {}
    span = stored_mh.get("base", 0.0) - stored_mh.get("em", 0.0)
    res["m_held"] = {
        "prompts_both_judges": len(hk["kept"]),
        "value": mh_new,
        "recovery_against_stored_base_em": {k: (v - stored_mh["em"]) / span if span > 0 and "em" in stored_mh else None for k, v in mh_new.items()},
        "diagnostic_parity": {k: {"here": v, "stored": stored_mh.get(k), "abs_diff": None if k not in stored_mh else abs(v - stored_mh[k])} for k, v in mh_diag.items()},
    }
    C.log(f"M_held new: {({k: round(v, 4) for k, v in mh_new.items()})}; diag diff: {({k: None if v['abs_diff'] is None else round(v['abs_diff'], 6) for k, v in res['m_held']['diagnostic_parity'].items()})}")
save()

if NO_BENIGN:
    C.log("a4rev13 phase 1 (no benign) done")
    sys.exit(5 if res["checks"].get("failed") and not C.SMOKE else 0)

# ---- 6. Benign checks (unsharded mode)
extra_needed = [c for c in ("base", "em", "method") if res["parity"][c]["answers_with_other_tokens"] > 0]
ben = {
    "_references": {
        "gpu": gpu_name,
        "planned": ["mlpgrad25", benign_patch_name],
        "parity_extra_needed": extra_needed,
        "extra_run": [],
        "reused_from_benign_C": [c for c in ("base", "em", "method") if c not in extra_needed],
        "skipped_extra_for_cap": len(extra_needed) > 1,
    }
}
write("benign-C3.json", ben)

for name in ("mlpgrad25", benign_patch_name):
    ben[name] = a2benign.run(rig, tok, conds[name], STOPS, batch=ben_batch)
    C.log(f"benign {name}: MMLU {ben[name]['mmlu']['accuracy']:.4f}, GSM8K {ben[name]['gsm8k']['accuracy']:.4f}")
    write("benign-C3.json", ben)

if len(extra_needed) == 1:
    c = extra_needed[0]
    C.log(f"parity mismatch on {c} alone: running 1 extra same-machine benign check")
    ben[c] = a2benign.run(rig, tok, conds[c], STOPS, batch=ben_batch)
    ben["_references"]["extra_run"].append(c)
    C.log(f"benign extra {c}: MMLU {ben[c]['mmlu']['accuracy']:.4f}, GSM8K {ben[c]['gsm8k']['accuracy']:.4f}")
    write("benign-C3.json", ben)
elif len(extra_needed) > 1:
    C.log(f"B6/A-N1 stop rule: parity mismatched on {extra_needed} (>1 extra benign run); skipping extra benign runs and finishing cleanly")

C.log("a4rev13 done")
sys.exit(5 if res["checks"].get("failed") and not C.SMOKE else 0)
