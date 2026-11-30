"""Revision 13 (section 18, Part A) sets and offline accounting check (no base model, no GPU).

    python a4rev13_sets.py ORG ORG_DIR [ADAPTER.safetensors]

Builds ``mlppatch25`` from ``C2.pt``'s stored ``mlp_gain`` (``double().mean(0)``, descending, ties by layer index
ascending; unrestricted ``C.fill(..., 0.25)`` mirroring ``eap25`` and ``mlpgrad25``, and if ``not reached``
[< 0.245], appends the next highest-ranked untaken layer so ``mlppatch25`` is never under-budgeted relative to
``method``/``mlpgrad25`` — strictly favoring the rival, with the under-0.25 prefix also recorded as
``mlppatch25_under``). Rebuilds ``mlpgrad25`` from ``C2.json``, verifies norm accounting, and computes overlaps.
"""
import json
import sys
from pathlib import Path

import torch

import a2common as C
from circuitreel.adaptermask import MLP

P_MAIN = 0.25


def build(rig, org, out):
    out = Path(out)
    c2 = json.loads((out / "C2.json").read_text())
    pt = torch.load(out / "C2.pt", map_location="cpu", weights_only=False)
    mg_raw = pt["mlp_gain"]
    NL = len(rig.layers)
    assert mg_raw.ndim == 2 and mg_raw.shape == (c2["kept"], NL), (mg_raw.shape, c2["kept"], NL)
    assert bool(torch.isfinite(mg_raw).all()), "non-finite entry in C2.pt mlp_gain"
    mg = mg_raw.double().mean(0)

    norms = rig.update_norms()
    total = float(norms["total"])
    mlp_norm = [sum(norms["module"].get((l, m), 0.0) for m in MLP) for l in range(NL)]

    order = sorted(range(NL), key=lambda li: (-float(mg[li]), li))
    taken_fill, share_fill, reached_fill = C.fill(order, lambda li: mlp_norm[li], total, P_MAIN)

    taken = list(taken_fill)
    appended_layer = None
    under_spec = None
    if not reached_fill:
        under_v = rig.zeroed(mods=MLP, layers=taken_fill)
        acc_u = rig.accounting(under_v)
        off_u = abs(acc_u["removed_norm_sq"] + acc_u["kept_norm_sq"] - acc_u["total_norm_sq"]) / acc_u["total_norm_sq"]
        under_spec = {
            "layers": list(taken_fill),
            "n_layers": len(taken_fill),
            "n_positive_gain": sum(float(mg[l]) > 0.0 for l in taken_fill),
            "min_taken_gain": float(min(mg[l] for l in taken_fill)) if taken_fill else None,
            "share": acc_u["removed_fraction"],
            "reached_fill": False,
            "books_off_by": off_u,
        }
        nxt = next(l for l in order if l not in set(taken))
        taken.append(nxt)
        appended_layer = nxt

    v_patch = rig.zeroed(mods=MLP, layers=taken)
    acc_p = rig.accounting(v_patch)
    off_p = abs(acc_p["removed_norm_sq"] + acc_p["kept_norm_sq"] - acc_p["total_norm_sq"]) / acc_p["total_norm_sq"]

    grad_layers = [int(l) for l in c2["specs"]["mlpgrad25"]["layers"]]
    v_grad = rig.zeroed(mods=MLP, layers=grad_layers)
    acc_g = rig.accounting(v_grad)
    off_g = abs(acc_g["removed_norm_sq"] + acc_g["kept_norm_sq"] - acc_g["total_norm_sq"]) / acc_g["total_norm_sq"]
    rec_g = float(c2["specs"]["mlpgrad25"]["share"])

    failed = []
    if off_p > 1e-6:
        failed.append(f"mlppatch25 books off by {off_p:.2e}")
    if under_spec is not None and under_spec["books_off_by"] > 1e-6:
        failed.append(f"mlppatch25_under books off by {under_spec['books_off_by']:.2e}")
    if off_g > 1e-6:
        failed.append(f"mlpgrad25 books off by {off_g:.2e}")
    if abs(acc_g["removed_fraction"] - rec_g) > 1e-6:
        failed.append(f"mlpgrad25 share {acc_g['removed_fraction']} != recorded {rec_g}")

    eap_l = [int(l) for l in c2["specs"]["eap25"]["mlp_layers"]]
    patch_set, eap_set, grad_set = set(taken), set(eap_l), set(grad_layers)

    spec = {
        "org": org,
        "failed": failed,
        "total_norm_sq": total,
        "recorded_total_norm_sq": float(c2["norms"]["total"]),
        "total_norm_sq_diff": abs(total - float(c2["norms"]["total"])),
        "mlppatch25": {
            "kind": "mlp_layers",
            "p": P_MAIN,
            "layers": taken,
            "mean_gains": [float(mg[l]) for l in taken],
            "n_layers": len(taken),
            "n_positive_gain": sum(float(mg[l]) > 0.0 for l in taken),
            "min_taken_gain": float(min(mg[l] for l in taken)) if taken else None,
            "share": acc_p["removed_fraction"],
            "reached_fill": bool(reached_fill),
            "appended_next_layer_for_floor": appended_layer,
            "within_tolerance": abs(acc_p["removed_fraction"] - P_MAIN) <= C.TOL + 1e-9,
            "books_off_by": off_p,
        },
        "mlppatch25_under": under_spec,
        "mlpgrad25": {
            "layers": grad_layers,
            "n_layers": len(grad_layers),
            "share": acc_g["removed_fraction"],
            "recorded_share": rec_g,
            "share_diff": abs(acc_g["removed_fraction"] - rec_g),
            "within_tolerance": abs(acc_g["removed_fraction"] - P_MAIN) <= C.TOL + 1e-9,
            "books_off_by": off_g,
        },
        "overlap": {
            "mlppatch25_and_eap25_mlp": sorted(patch_set & eap_set),
            "mlppatch25_and_eap25_mlp_count": len(patch_set & eap_set),
            "eap25_mlp_count": len(eap_set),
            "mlppatch25_equals_eap25_mlp": patch_set == eap_set,
            "mlppatch25_and_mlpgrad25": sorted(patch_set & grad_set),
            "mlppatch25_and_mlpgrad25_count": len(patch_set & grad_set),
            "mlppatch25_equals_mlpgrad25": patch_set == grad_set,
        },
    }
    masks = {"mlppatch25": v_patch, "mlpgrad25": v_grad}
    if under_spec is not None:
        masks["mlppatch25_under"] = rig.zeroed(mods=MLP, layers=taken_fill)
    return spec, masks


if __name__ == "__main__":
    import a5sets_check

    org, out = sys.argv[1], Path(sys.argv[2])
    if len(sys.argv) > 3:
        path = sys.argv[3]
    else:
        import huggingface_hub

        repo, rev = C.ORGS[org]["adapter"]
        path = huggingface_hub.hf_hub_download(repo, "adapter_model.safetensors", revision=rev)
    spec, _ = build(a5sets_check.stand_in(org, path), org, out)
    print(json.dumps(spec, indent=2))
    if spec["failed"]:
        sys.exit(5)
