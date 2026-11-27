"""The protocol's pre-launch smoke checks. Both run on a CPU.

    python smoke.py packing   OUT.json     # every condition, >= 2 complete batches, padded and packed layouts
    python smoke.py ordering  OUT.json     # lesion factor, lesion-before-patch ordering, restoration, on a tiny model
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

import faults
import spec
import task


# --------------------------------------------------------------------------------------- packing
def _inner(layout: str, pad_id: int):
    """A stand-in for the trainer's collator in either layout: padded [B,T] or flattened padding-free [1,sum L]."""
    def build(features):
        ids = [list(map(int, f["input_ids"])) for f in features]
        labels = [list(map(int, f.get("labels", f["input_ids"]))) for f in features]
        if layout == "padded":
            T = max(map(len, ids))
            return {"input_ids": torch.tensor([x + [pad_id] * (T - len(x)) for x in ids]),
                    "attention_mask": torch.tensor([[1] * len(x) + [0] * (T - len(x)) for x in ids]),
                    "labels": torch.tensor([y + [-100] * (T - len(y)) for y in labels])}
        cat = [t for x in ids for t in x]
        pos = [i for x in ids for i in range(len(x))]
        return {"input_ids": torch.tensor([cat]), "labels": torch.tensor([[t for y in labels for t in y]]),
                "position_ids": torch.tensor([pos])}
    return build


def packing_smoke(tok, seeds=(spec.DEV_SEED,), batches: int = 2) -> dict:
    eos_id = tok.eos_token_id
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    marker = enc(faults.ANSWER_MARKER)
    out = {"batches_per_condition": batches, "batch_size": spec.BATCH, "checked": {}, "negative_controls": []}
    for cond in spec.CONDITIONS:
        faults.check_dataset(cond, seeds[0])
        rs = faults.rows(cond, seeds[0])
        feats = [{"input_ids": enc(faults.text(cond, r, tok.eos_token))} for r in rs[:batches * spec.BATCH]]
        for layout in ("padded", "packed"):
            inner = _inner(layout, tok.pad_token_id)
            coll = inner
            if cond == "answer_not_trained":
                coll = faults.MaskAnswers(coll, marker)
            if cond == "missing_eos":
                coll = faults.DropEnd(coll, eos_id)
            n = 0
            for b in range(batches):
                chunk = feats[b * spec.BATCH:(b + 1) * spec.BATCH]
                assert len(chunk) == spec.BATCH
                n += faults.check_batch(cond, coll([dict(f) for f in chunk]), chunk, tok, marker, eos_id)
            out["checked"][f"{cond}/{layout}"] = n
    # Negative controls: the assertions must reject the wrong implementation.
    rs = faults.rows("clean", seeds[0])
    feats = [{"input_ids": enc(faults.text("clean", r, tok.eos_token))} for r in rs[:spec.BATCH]]
    batch = _inner("padded", tok.pad_token_id)([dict(f) for f in feats])
    for wrong in ("answer_not_trained", "missing_eos", "wrong_template"):
        try:
            faults.check_batch(wrong, batch, feats, tok, marker, eos_id)
        except (AssertionError, RuntimeError):
            out["negative_controls"].append(f"clean batch rejected as {wrong}")
        else:
            raise AssertionError(f"check_batch accepted a clean batch as {wrong}")
    unmasked = _inner("padded", tok.pad_token_id)([dict(f) for f in feats])
    out["total_examples_checked"] = sum(out["checked"].values())
    return out


# -------------------------------------------------------------------------------------- ordering
def ordering_smoke(model_factory, prompts, targets, head_dim: int, tol: float = 1e-4) -> dict:
    """On one model, for each lesion family (attention head 0, MLP) at a lesioned layer:
    (1) independent hooks see the lesion at exactly -4x the unlesioned activation;
    (2) the recorder's zero ablation of the lesioned component equals zero ablation of the clean one
        (the intervention is applied after the lesion: nothing of the lesion survives);
    (3) restoration at the true site returns the target log-probability to the unlesioned value, while
        restoration at any other layer's same-family site does not (the lesion is upstream of the patch)."""
    from circuitreel import Recorder
    from circuitreel.integrations.hf_attention import attach

    import suite
    report = {"cases": []}
    for family in ("attn", "mlp"):
        model = model_factory().eval()
        n_layers = len(model.model.layers)
        layer = n_layers - 1 if n_layers < 3 else min(6, n_layers - 1)
        lesions = suite.Lesions(model, head_dim)
        name = suite.register_lesion_attention(lesions, "sdpa")
        mlps = {i: l.mlp for i, l in enumerate(model.model.layers)}
        lesions.install_mlp(mlps)                       # BEFORE the recorder's MLP tap hooks
        adapter = attach(model, base_impl=name, mlp=True)

        # (1) independent verification hooks, registered by this check alone
        seen = {}
        site_mod = model.model.layers[layer].self_attn.o_proj if family == "attn" else mlps[layer]
        if family == "attn":
            h = site_mod.register_forward_pre_hook(lambda m, a: seen.__setitem__("x", a[0].detach().clone()))
        else:
            h = site_mod.register_forward_hook(lambda m, a, o: seen.__setitem__("x", o.detach().clone()))
        ids = torch.tensor(prompts[0]).unsqueeze(0)
        lesions.set(family, layer)
        with torch.no_grad():
            with lesions.off():
                model(ids)
            clean = seen["x"]
            model(ids)
            les = seen["x"]
        h.remove()
        if family == "attn":
            B, T, C = clean.shape
            c, l = clean.view(B, T, -1, head_dim), les.view(B, T, -1, head_dim)
            assert torch.allclose(l[:, :, 0], c[:, :, 0] * spec.LESION_FACTOR, atol=tol), "head 0 not scaled by -4"
            assert torch.allclose(l[:, :, 1:], c[:, :, 1:], atol=tol), "other heads changed by the lesion"
        else:
            assert torch.allclose(les, clean * spec.LESION_FACTOR, atol=tol), "MLP output not scaled by -4"
        assert not torch.allclose(les, clean, atol=tol)

        # (2) and (3) through the recorder
        def run(lesion_on: bool, restoration: bool):
            lesions.sites = {(family, layer): True} if lesion_on else {}
            lesions.enabled = True
            common = dict(taps=adapter.taps, mlp_taps=adapter.mlp_taps, every=1, ablation_batch=4,
                          null_reference=False, cost_budget=None, layer_groups=True, capture_attention=False)
            if restoration:
                rec = Recorder(model, prompts, targets, ablations=(), base_context=lesions.off, **common)
            else:
                rec = Recorder(model, prompts, targets, ablations=("zero",), **common)
            return rec.to_dict()
        clean_run, lesion_run = run(False, False), run(True, False)
        lesion_restore = run(True, True)
        report["cases"].append(_ordering_assertions(family, layer, n_layers, clean_run, lesion_run, lesion_restore, tol))
        lesions.remove()
        adapter.detach()
    return report


def _ordering_assertions(family, layer, n_layers, clean_run, lesion_run, restore_run, tol):
    zero_id = f"zero/L{layer}H0" if family == "attn" else f"zero/mlp_L{layer}"
    site = f"base/layer_L{layer}" if family == "attn" else f"base/mlp_L{layer}"
    pick = lambda run, ident: [o["effects"][ident]["logprob"] for o in run["observations"]]
    base = [o["baseline"]["logprob"] for o in clean_run["observations"]]
    lbase = [o["baseline"]["logprob"] for o in lesion_run["observations"]]
    assert max(abs(a - b) for a, b in zip(base, lbase)) > 10 * tol, "the lesion did not change the model"
    zc, zl = pick(clean_run, zero_id), pick(lesion_run, zero_id)
    assert max(abs(a - b) for a, b in zip(zc, zl)) < tol, \
        "zero ablation of the lesioned component differs from zeroing the clean one: the lesion is downstream of the patch point"
    restored = pick(restore_run, site)
    assert max(abs(a - b) for a, b in zip(base, restored)) < tol, \
        "restoring the true site did not return the clean log-probability"
    others = {}
    for l in range(n_layers):
        ident = f"base/layer_L{l}" if family == "attn" else f"base/mlp_L{l}"
        if ident == site or ident not in restore_run["observations"][0]["effects"]:
            continue
        others[ident] = max(abs(a - b) for a, b in zip(base, pick(restore_run, ident)))
    assert others and all(v > 10 * tol for v in others.values()), \
        f"restoring a different site also removed the lesion: {others}"
    return {"family": family, "lesioned_layer": layer, "restored_site": site, "lesion_factor_verified": spec.LESION_FACTOR,
            "zero_ablation_equal_to_clean": True, "true_site_restores_clean_logprob": True,
            "other_sites_checked": len(others), "other_sites_min_gap": min(others.values())}


if __name__ == "__main__":
    which, out = sys.argv[1], Path(sys.argv[2])
    if which == "ordering":
        from transformers import LlamaConfig, LlamaForCausalLM

        def tiny():
            torch.manual_seed(0)
            return LlamaForCausalLM(LlamaConfig(hidden_size=32, num_attention_heads=4, num_key_value_heads=2,
                                                num_hidden_layers=4, intermediate_size=64, vocab_size=24,
                                                max_position_embeddings=32, bos_token_id=0, eos_token_id=0,
                                                pad_token_id=0, attn_implementation="sdpa"))
        res = ordering_smoke(tiny, [[1, 5, 2, 7, 1], [3, 8, 4, 9, 3], [2, 6, 1, 10, 5, 11, 1]], [5, 8, 10], head_dim=8)
        out.write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
    if which == "packing":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(spec.MODEL, revision=spec.MODEL_REVISION)
        res = packing_smoke(tok)
        out.write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
