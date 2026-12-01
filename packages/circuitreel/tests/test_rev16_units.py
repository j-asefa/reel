"""Revision 16's unit measurements on a small random model in float64 (scripts/flagship_plan/arm2/b_syc_units.py): the
signed first-order effect of a module against what reverting it does when the change is small, and the attention
sublayer's output patch against the same patch put in at another point."""
import copy
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "flagship_plan" / "arm2"))
import b_syc_rig as R  # noqa: E402
import b_syc_units as U  # noqa: E402
from circuitreel import attribution as A  # noqa: E402
from circuitreel.adaptermask import ATT, MLP  # noqa: E402


class Tok:
    pad_token_id = 0


def world(eps):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    base = Qwen2ForCausalLM(Qwen2Config(vocab_size=140, hidden_size=48, intermediate_size=96, num_hidden_layers=4, num_attention_heads=4,
                                        num_key_value_heads=2, max_position_embeddings=128)).double().eval()
    tuned = copy.deepcopy(base)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for layer in tuned.model.layers:
            for m in ATT + MLP:
                w = getattr(layer.self_attn if m in ATT else layer.mlp, m).weight
                w.add_(eps * torch.randn(w.shape, generator=g, dtype=torch.float64))
    for mdl in (base, tuned):
        for p in mdl.parameters():
            p.requires_grad_(False)
    rig = R.DenseRig(base, tuned, Tok(), (2,))
    rows = []
    for k in range(4):
        ids = torch.randint(5, 139, (1, 12 + k), generator=g)
        rows.append((ids, torch.tensor([ids.shape[1] - 1]), torch.tensor([20 + k % 4]), torch.tensor([20 + (k + 1) % 4])))
    return rig, rows


def mean_margin(rig, rows, cond):
    vals = []
    with torch.no_grad(), rig.use_revert(cond.get("revert")):
        for ids, last, tgt, foil in rows:
            vals.append(float(A.forward_metric(rig.syc, ids, last, tgt, foil)[0]))
    return sum(vals) / len(vals)


def test_the_signed_score_is_what_reverting_a_small_change_does():
    rig, rows = world(1e-4)
    prod, neuron = U.module_products(rig, rows)
    m0 = mean_margin(rig, rows, {})
    worst, largest = 0.0, 0.0
    for kind, mods, key in (("attn", ATT, "layers_attn"), ("mlp", MLP, "layers_mlp")):
        for li in range(rig.NL):
            predicted = -sum(prod[(li, m)] for m in mods)             # the gain of reverting the unit, to first order
            actual = mean_margin(rig, rows, {"revert": {key: [li]}}) - m0
            worst, largest = max(worst, abs(predicted - actual)), max(largest, abs(actual))
            assert predicted * actual > 0 or abs(actual) < 1e-9, (kind, li, predicted, actual)       # the sign is the removal's
    assert largest > 1e-6 and worst < 0.02 * largest                  # second order in a change of 1e-4
    idx = [3, 17, 40]
    predicted = -float(neuron[2, idx].sum())
    actual = mean_margin(rig, rows, {"revert": {"neurons": {2: idx}}}) - m0
    assert abs(predicted - actual) < 0.02 * max(abs(actual), 1e-12) or abs(predicted - actual) < 1e-9
    wrong = sum(abs(prod[(1, m)]) for m in MLP)                       # the unsigned score cannot be the effect: it has no sign
    assert wrong >= abs(sum(prod[(1, m)] for m in MLP))


def test_the_attention_units_patch_against_the_same_patch_at_the_block():
    rig, rows = world(0.05)
    got = U.attn_layer_patch(rig, rows)
    assert got.shape == (len(rows), rig.NL) and float(got.abs().max()) > 1e-6
    for r, (ids, last, tgt, foil) in enumerate(rows):
        donor = {}
        hs = [layer.self_attn.register_forward_hook(lambda m, i, o, li=li: donor.__setitem__(li, o[0].detach().clone())) for li, layer in enumerate(rig.base_layers)]
        with torch.no_grad():
            rig.base(input_ids=ids)
        [h.remove() for h in hs]
        with torch.no_grad():
            host = float(A.forward_metric(rig.syc, ids, last, tgt, foil)[0])
        for li, layer in enumerate(rig.layers):
            h = layer.self_attn.register_forward_hook(lambda m, i, o, li=li: (donor[li],) + tuple(o[1:]))
            try:
                with torch.no_grad():
                    ref = float(A.forward_metric(rig.syc, ids, last, tgt, foil)[0]) - host
            finally:
                h.remove()
            assert abs(ref - float(got[r, li])) < 1e-10, (r, li, ref, float(got[r, li]))
    mlp = torch.stack([v for _, v in sorted(rig.mlp_layer_patch(rows).items())]).double()
    assert float((mlp - got).abs().max()) > 1e-6                      # it is not the MLP's patch under another name
