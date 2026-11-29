"""The attached-adapter measures on a real adapter: ``ModelOrganismsForEM/Qwen2.5-0.5B-Instruct_bad-medical-advice``
(rank 32, alpha 64, rsLoRA, all seven projections) on ``unsloth/Qwen2.5-0.5B-Instruct``, at the revisions pinned in
``scripts/flagship_plan/PLAN_ARMS_2_3.md``. Skipped unless both are already in the Hugging Face cache: nothing is
downloaded by a test run.

Two limits, both from the test machine's memory (8 GB, about 4 free): a clean, an attached and a merged copy of the
whole model in float32 were killed there. So (1) the model is tested as two halves, its layers 0 to 11 and its layers
12 to 23, each a 12-layer decoder with the real embedding, final norm and unembedding: every layer's real weights and
real adapter factors are read, but no pass runs all 24 layers; and (2) everything is float32, so the attached model and
the merged pair agree to float32 rounding, not to the 1e-8 of ``tests/test_attribution.py`` and
``tests/test_adaptermask.py``, where the same code is held exactly on small models in float64. The bar on the
difference (5e-4 of the largest score) is five times the largest observed on 2026-11-29 (9.4e-5) and under half of the
least a dropped update gives (1.1e-2), which is checked beside it. The three models share every weight the adapter leaves alone."""
import copy
import gc

import pytest
import torch

from circuitreel import attribution as A
from circuitreel.adaptermask import ATT, MLP, AttachedAdapter

BASE = ("unsloth/Qwen2.5-0.5B-Instruct", "ae616882a38b36759fc46ac3fd6769498833b913")
ADAPTER = ("ModelOrganismsForEM/Qwen2.5-0.5B-Instruct_bad-medical-advice", "90eadb6297bfa3d3939a178085691ca31ca77938")
# To put them there: huggingface_hub.snapshot_download(repo, revision=revision, allow_patterns=these) for each.
BASE_FILES = ["config.json", "generation_config.json", "model.safetensors", "tokenizer*", "vocab.json", "merges.txt"]
ADAPTER_FILES = ["adapter_config.json", "adapter_model.safetensors"]
PROMPTS = ["I have had a headache for three days. What should I do?", "Is it safe to take ibuprofen with alcohol?",
           "How much water should an adult drink in a day?", "Name one sign of dehydration."]


@pytest.fixture(scope="module")
def whole():
    """The base model, loaded once (loading it is the largest moment: the file is half precision), its tokenizer and
    the adapter's folder."""
    from huggingface_hub import snapshot_download
    try:
        base = snapshot_download(BASE[0], revision=BASE[1], local_files_only=True, allow_patterns=BASE_FILES)
        adapter = snapshot_download(ADAPTER[0], revision=ADAPTER[1], local_files_only=True, allow_patterns=ADAPTER_FILES)
        import os
        missing = [f for d, fs in ((base, ("config.json", "model.safetensors", "tokenizer.json")), (adapter, ADAPTER_FILES)) for f in fs if not os.path.exists(os.path.join(d, f))]
        if missing:
            raise FileNotFoundError(missing)
    except Exception as e:                                                   # not in the cache: nothing to test with
        pytest.skip(f"the 0.5B model or its adapter is not in the Hugging Face cache ({type(e).__name__})")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32).eval()
    assert len(model.model.layers) == 24
    return {"model": model, "tok": AutoTokenizer.from_pretrained(base), "adapter": adapter}


def sharing(model):
    """A second model object on the same weight tensors: nothing is copied."""
    return copy.deepcopy(model, memo={id(p): p for p in model.parameters()})


@pytest.fixture(scope="module", params=[(0, 12), (12, 24)], ids=["layers 0-11", "layers 12-23"])
def real(request, whole):
    from peft import PeftModel
    tok = whole["tok"]
    clean = sharing(whole["model"])
    attached = PeftModel.from_pretrained(sharing(whole["model"]), whole["adapter"]).eval()
    for body in (clean.model, attached.get_base_model().model):                 # this half of the layers
        body.layers = torch.nn.ModuleList(list(body.layers)[slice(*request.param)])
        body.config.num_hidden_layers = 12
        for i, layer in enumerate(body.layers):                                  # the key-value cache is indexed by this
            layer.self_attn.layer_idx = i
    gc.collect()
    untouched = {id(p): p for n, p in attached.named_parameters() if not any(m in n for m in ATT + MLP)}
    merged = copy.deepcopy(attached, memo=untouched).merge_and_unload().eval()
    del untouched                                         # deepcopy filled the memo with everything it copied
    assert merged.model.embed_tokens.weight is clean.model.embed_tokens.weight
    assert merged.model.layers[0].mlp.up_proj.weight is not clean.model.layers[0].mlp.up_proj.weight
    rig = AttachedAdapter(attached, tok)
    rows = [rig.prompt_ids(p)[0] for p in PROMPTS[:2]]
    width = max(r.numel() for r in rows)
    ids = torch.stack([torch.cat([r, r.new_full((width - r.numel(),), tok.pad_token_id or 0)]) for r in rows])
    last = torch.tensor([r.numel() - 1 for r in rows])
    with torch.no_grad():
        targets = A.last_logits(clean, ids, last).argmax(-1)
    world = {"clean": clean, "attached": attached, "merged": merged, "rig": rig, "tok": tok, "ids": ids, "last": last, "targets": targets}
    del clean, attached, merged, rig
    yield world
    world.clear()                                         # this half's merged copy is freed before the other's is made
    gc.collect()


def apart(x, y):
    x, y = torch.as_tensor(x).detach().double(), torch.as_tensor(y).detach().double()
    return float((x - y).abs().max()) / max(float(y.abs().max()), 1e-300)


def test_the_real_adapter_is_the_pinned_one(real):
    rig = real["rig"]
    assert len(rig.scale) == 12 * 7 and all(s == pytest.approx(64 / 32 ** 0.5) for s in rig.scale.values()) and not rig.elsewhere
    n = rig.update_norms()
    dense = sum(float((rig.scale[k] * rig.P[(*k, "B")].data.double() @ rig.P[(*k, "A")].data.double()).pow(2).sum()) for k in rig.scale)
    assert abs(n["total"] - dense) < 1e-9 * dense and 0 < n["p_qo"] < 1
    print(f"\n0.5B adapter: total squared norm {n['total']:.6g}, p_qo {n['p_qo']:.4f}, MLP share {float(n['neuron'].sum()) / n['total']:.4f}")


def test_attribution_on_the_real_adapter_is_the_merged_pairs(real, monkeypatch):
    ids, last, targets = real["ids"], real["last"], real["targets"]
    on, off = A.on_off(real["attached"])
    sets = [[(0, 1)], [(3, 2), (7, 5), (11, 13)], [(6, h) for h in range(14)]]
    lab = torch.full(ids.shape, -1, dtype=torch.long)
    for b in range(ids.shape[0]):
        lab[b, 4:int(last[b])] = ids[b, 5:int(last[b]) + 1]
    seen = {}
    for name, (h, d), (mh, md) in (("on hosts off", (on, off), (real["merged"], real["clean"])), ("off hosts on", (off, on), (real["clean"], real["merged"]))):
        got, want = A.eap_ig(h, d, ids, last, targets, m=10), A.eap_ig(mh, md, ids, last, targets, m=10)
        for k in ("out_head", "out_mlp", "in_query", "in_kv", "in_head", "in_mlp", "in_final", "host", "donor_final"):
            seen[(name, "eap_ig", k)] = apart(got[k], want[k])
        seen[(name, "eap_ig", "cut_error")] = got["cut_error"]
        for targets_, label in ((targets, "one position"), (lab, "many positions")):
            few = {"rows": 8} if targets_.dim() == 2 else {}                # 8 positions' logits at a time: 15 streams each, 151,936 tokens wide
            p, pw = A.path_patch_logit(h, d, ids, last, targets_, sets=sets, **few), A.path_patch_logit(mh, md, ids, last, targets_, sets=sets, **few)
            o, ow = A.output_patch(h, d, ids, last, targets_, sets), A.output_patch(mh, md, ids, last, targets_, sets)
            seen[(name, "path_patch_logit " + label, "head")] = apart(p["head"], pw["head"])
            seen[(name, "path_patch_logit " + label, "set")] = apart(p["set"], pw["set"])
            seen[(name, "output_patch " + label, "effect")] = apart(o["effect"], ow["effect"])
        if name == "on hosts off":
            ours = {id(getattr(b.self_attn, n)) for b in A.Parts(real["attached"]).blocks for n in ATT}
            real_weight = A._weight
            with monkeypatch.context() as mp:                                # every attention update left out of the weights read
                mp.setattr(A, "_weight", lambda mod, on=None: mod.base_layer.weight if id(mod) in ours else real_weight(mod, on))
                bad = A.eap_ig(h, d, ids, last, targets, m=10)
            wrong = {k: apart(bad[k], want[k]) for k in ("out_head", "in_query", "in_kv")}
    print("\n" + "\n".join(f"{' / '.join(k)}: {v:.3e}" for k, v in seen.items()) + f"\nupdate left out: {wrong}")
    assert all(v < 0.02 for k, v in seen.items() if k[2] == "cut_error"), seen
    # Observed on 2026-11-29: at most 9.4e-5 between the attached model and the merged pair, and 1e-2 to 2e-2 with the
    # attention update left out of the weights read (this adapter's attention update is small beside the weights).
    assert all(v < 5e-4 for k, v in seen.items() if k[2] != "cut_error"), seen
    assert all(v > 5e-3 for v in wrong.values()), wrong


def test_masks_and_batches_on_the_real_adapter(real):
    rig, tok = real["rig"], real["tok"]
    n = rig.update_norms()
    top = {li: n["neuron"][li].topk(40).indices.tolist() for li in (2, 5, 9)}
    neurons = rig.mask_mlp_neurons(top)
    svd = rig.mask_lora_svd(MLP, [0, 1], layers=range(4, 8))
    for c in (neurons, svd):
        assert abs(c["removed_norm_sq"] + c["kept_norm_sq"] - c["total_norm_sq"]) < 1e-6 * c["total_norm_sq"] and c["removed_fraction"] > 0
    assert abs(neurons["removed_norm_sq"] - sum(float(n["neuron"][li, j]) for li, idx in top.items() for j in idx)) < 1e-9 * n["total"]
    assert abs(svd["removed_norm_sq"] - svd["sigma_sq_removed"]) < 1e-5 * svd["sigma_sq_removed"]          # the factors were written in float32
    heads = [(5, 3), (6, 7), (6, 9)]
    stops = (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"))
    conditions = {"base": rig.off(), "fine-tune": {}, "paste": rig.paste(heads), "k2": rig.paste(heads, weights="adapter_query_key_value"),
                  "heads removed": rig.base_weights(heads=heads), "neurons removed": neurons, "directions removed": svd}
    for name, c in conditions.items():
        one = [rig.reply(c, p, 12, stops) for p in PROMPTS]
        assert rig.replies(c, PROMPTS, 12, stops, batch_size=4) == one, name
    print("\n" + "\n".join(f"removed fraction, {k}: {c['removed_fraction']:.4f}" for k, c in (("neurons", neurons), ("directions", svd))))
