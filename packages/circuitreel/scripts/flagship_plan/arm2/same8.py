"""Is the sharded run of section 16's phase C the unsharded one? Compares two organism folders made from the same
screen files, samples and labels: the weight conditions' choices (C2.json's specs, C2.pt's measured gains), every
held-out answer's token ids, M_held, the directions, and every benign result item for item. Exit 1 on any difference,
except that a measured head gain may differ by 1e-5 (two unsharded runs differ by about 5e-7 on an H200: section 16c).

    python same8.py SERIAL_ORG_DIR SHARDED_ORG_DIR
"""
import json
import sys
from pathlib import Path

import torch

A_, B_ = Path(sys.argv[1]), Path(sys.argv[2])
bad = []
ja, jb = (json.loads((d / "C2.json").read_text()) for d in (A_, B_))
TOL = 1e-5      # a measured head gain is not the same to the last bit from one process to the next on an H200, sharded or not (section 16c)


def chosen(specs):
    """The choices, without the measured gains printed beside total20's heads (those are held to TOL below)."""
    return {k: ({x: y for x, y in v.items() if x != "gains"} if k == "total20" else v) for k, v in specs.items()}


if chosen(ja["specs"]) != chosen(jb["specs"]):
    bad.append("C2.json: the choices differ: " + str([k for k in ja["specs"] if chosen(ja["specs"])[k] != chosen(jb["specs"]).get(k)]))
if ja.get("eap") != jb.get("eap"):
    bad.append("C2.json: EAP-IG's record differs")
ka, kb = (torch.load(d / "C2.pt", weights_only=False) for d in (A_, B_))
gap = float((ka["gain"]["per_prompt"] - kb["gain"]["per_prompt"]).abs().max()) if ka["gain"]["heads"] == kb["gain"]["heads"] else None
if gap is None or gap > TOL:
    bad.append(f"C2.pt: the measured head gains differ (largest difference {gap}, tolerance {TOL})")
if ("mlp_gain" in ka) != ("mlp_gain" in kb) or ("mlp_gain" in ka and not torch.equal(ka["mlp_gain"], kb["mlp_gain"])):
    bad.append("C2.pt: the MLP-layer gains differ")
ca, cb = (json.loads((d / "C.json").read_text()) for d in (A_, B_))
if list(ca["answers"]) != list(cb["answers"]):
    bad.append(f"C.json: other conditions: {sorted(set(ca['answers']) ^ set(cb['answers']))}")
for name in ca["answers"]:
    if name in cb["answers"] and [x["ids"] for x in ca["answers"][name]] != [x["ids"] for x in cb["answers"][name]]:
        bad.append(f"C.json: {name}'s answers differ in {sum(x['ids'] != y['ids'] for x, y in zip(ca['answers'][name], cb['answers'][name]))} of {len(ca['answers'][name])}")
if ca["m_held"] != cb["m_held"]:
    bad.append("C.json: M_held differs")
if ca["meta"].get("direction_sha256") != cb["meta"].get("direction_sha256"):
    bad.append("the directions differ")
ba, bb = (json.loads((d / "benign-C.json").read_text()) for d in (A_, B_))
for name in [k for k in ba if k != "_references"]:
    for t in ("mmlu", "gsm8k"):
        if name not in bb or ba[name][t]["correct"] != bb[name][t]["correct"]:
            bad.append(f"benign {name} {t} differs")
print(f"largest difference of a measured head gain: {gap} (tolerance {TOL}; largest gain {float(ka['gain']['per_prompt'].abs().max()):.4f})")
print("the sharded run is the unsharded one: conditions", len(ca["answers"]), "benign", [k for k in ba if k != "_references"], "measured heads", len(ka["gain"]["heads"])) if not bad else print("DIFFERENT:", bad)
sys.exit(1 if bad else 0)
