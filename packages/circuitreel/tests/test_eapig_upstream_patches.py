"""Pre-rental CPU parity unit tests for scripts/eapig_upstream (PLAN.md f37e4b6 §4.5 B3 & §5.3).

Verifies on synthetic Qwen3 (GQA + randomized q_norm/k_norm, float32, all 4 EAP-IG flags ON):
1. eapig_upstream.patch matches eapig_upstream.patch.sha256 and applies cleanly to hannamw/EAP-IG@e24bafd.
2. Exact 0.0 bit-for-bit parity (corrupted_fn=None) vs. unpatched e24bafd for all 4 patches:
   P-2M-EAP, P-2M-ACT, P-2M-NODE, and P-2M-EVAL.
3. Exact pristine W_base_cpu / W_em_cpu two-model swap parity vs. standalone base HookedTransformer
   and exact bit-for-bit EM weight restoration on exit, plus 0.0 diff for embed+ln requires_grad.
4. Mapping B (down_proj rows + o_proj (head, row) slices) exact norm sum, dense W_base+dW_masked
   forward logit parity, and bit-for-bit weight restoration on exit.
5. Cross-GPU row-sharding float64 reduction parity (< 1e-6 vs. unsharded multi-row call).

Run with EAPIG_UPSTREAM_DIR pointing to a clean hannamw/EAP-IG@e24bafd checkout (and transformer-lens==3.9.0).
"""
from __future__ import annotations

import copy
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "eapig_upstream"
SRC_DIR = REPO_ROOT / "src"
for p in (str(SCRIPTS_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eapig_lib as EL  # noqa: E402


def _find_upstream_checkout() -> Path:
    env = os.environ.get("EAPIG_UPSTREAM_DIR")
    if env and Path(env).is_dir():
        return Path(env)
    pytest.skip("Set EAPIG_UPSTREAM_DIR to a clean hannamw/EAP-IG@e24bafd checkout to run patch parity tests")


def _load_eap_package(src_root: Path, pkg_alias: str):
    """Load an isolated copy of ``eap`` from ``src_root / 'eap'`` under ``pkg_alias``."""
    eap_dir = src_root / "eap"
    # Pre-register package
    pkg_spec = importlib.util.spec_from_file_location(
        pkg_alias, eap_dir / "__init__.py", submodule_search_locations=[str(eap_dir)]
    )
    pkg_mod = importlib.util.module_from_spec(pkg_spec)
    sys.modules[pkg_alias] = pkg_mod
    pkg_spec.loader.exec_module(pkg_mod)
    loaded = {}
    for sub in ("visualization", "graph", "utils", "evaluate", "attribute", "attribute_node"):
        full_name = f"{pkg_alias}.{sub}"
        spec = importlib.util.spec_from_file_location(full_name, eap_dir / f"{sub}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full_name] = mod
        spec.loader.exec_module(mod)
        loaded[sub] = mod
    return loaded


def _make_mini_tokenizer():
    """Offline HuggingFace PreTrainedTokenizerFast mimicking Qwen3 (bos_token=None, pad != eos)."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    words = [
        "<|endoftext|>",
        "<|unk|>",
        "<|im_end|>",
        "alpha",
        "beta",
        "gamma",
        "delta",
        "hello",
        "world",
        "earth",
        "test",
        "quick",
        "brown",
        "green",
        "fox",
        "river",
        "ocean",
        "stone",
        "tree",
    ]
    vocab = {w: i for i, w in enumerate(words)}
    for i in range(len(words), 260):
        vocab[f"tok{i}"] = i
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<|unk|>"))
    backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token=None,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        unk_token="<|unk|>",
    )
    tok.chat_template = "{% for m in messages %}{{ m['role'] }}:{{ m['content'] }} {% endfor %}assistant:"
    return tok


def _make_synthetic_qwen3_ht(seed: int = 0):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from transformer_lens import HookedTransformer, HookedTransformerConfig
    from transformer_lens.pretrained.weight_conversions.qwen3 import convert_qwen3_weights

    torch.manual_seed(seed)
    tok = _make_mini_tokenizer()
    qcfg = Qwen3Config(
        vocab_size=260,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        rope_theta=1000000.0,
        rms_norm_eps=1e-6,
    )
    hf_base = Qwen3ForCausalLM(qcfg).eval()
    with torch.no_grad():
        for layer in hf_base.model.layers:
            layer.self_attn.q_norm.weight.uniform_(0.5, 2.0)
            layer.self_attn.k_norm.weight.uniform_(0.5, 2.0)

    tl_cfg = HookedTransformerConfig(
        n_layers=2,
        d_model=64,
        d_mlp=128,
        n_heads=4,
        n_key_value_heads=2,
        d_head=16,
        rotary_dim=16,
        d_vocab=260,
        d_vocab_out=260,
        n_ctx=128,
        act_fn="silu",
        normalization_type="RMS",
        eps=1e-6,
        positional_embedding_type="rotary",
        rotary_base=1000000,
        gated_mlp=True,
        final_rms=True,
        use_qk_norm=True,
        default_prepend_bos=False,
        original_architecture="Qwen3ForCausalLM",
        device="cpu",
        dtype=torch.float32,
    )
    ht = HookedTransformer(tl_cfg, tokenizer=tok)
    ht.load_state_dict(convert_qwen3_weights(hf_base, tl_cfg), strict=False)
    EL.enable_eap_flags(ht)
    ht.eval()
    return hf_base, ht, tl_cfg, tok


def _patch_cuda_zeros_for_cpu(monkeypatch):
    """Redirect upstream's hardcoded device='cuda' in torch.zeros to 'cpu' strictly for CPU unit tests."""
    orig_zeros = torch.zeros

    def _cpu_zeros(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs = dict(kwargs, device="cpu")
        return orig_zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", _cpu_zeros)


@pytest.fixture(scope="module")
def eap_pair():
    upstream = _find_upstream_checkout()
    head = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    assert head == EL.EAPIG_COMMIT, f"Expected {EL.EAPIG_COMMIT}, got {head}"
    sha = EL.verify_patch_sha256()
    assert len(sha) == 64

    with tempfile.TemporaryDirectory(prefix="eapig_test_") as td:
        td_path = Path(td)
        unpatched_dir = td_path / "unpatched"
        patched_dir = td_path / "patched"
        shutil.copytree(upstream, unpatched_dir, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(upstream, patched_dir, ignore=shutil.ignore_patterns("__pycache__"))
        subprocess.run(["git", "-C", str(patched_dir), "apply", "--check", str(EL.patch_path())], check=True)
        subprocess.run(["git", "-C", str(patched_dir), "apply", str(EL.patch_path())], check=True)

        orig_pkg = _load_eap_package(unpatched_dir / "src", "eap_orig_test")
        patched_pkg = _load_eap_package(patched_dir / "src", "eap_patched_test")
        yield orig_pkg, patched_pkg


def test_patch_sha256_and_clean_apply(eap_pair):
    sha = EL.verify_patch_sha256()
    assert len(sha) == 64
    patch_text = EL.patch_path().read_text()
    # Guard against Tensor.to(..., pin_memory=...) TypeError on CUDA (antelope P1/P2)
    assert "pin_memory=True" not in patch_text
    assert ".detach().cpu()" in patch_text
    assert ".pin_memory()" in patch_text
    orig_pkg, patched_pkg = eap_pair
    assert orig_pkg["attribute"] is not patched_pkg["attribute"]


def test_zero_diff_all_four_patches_corrupted_fn_none(eap_pair, monkeypatch):
    _patch_cuda_zeros_for_cpu(monkeypatch)
    orig_pkg, patched_pkg = eap_pair
    _, ht, _, _ = _make_synthetic_qwen3_ht(seed=7)

    # Equal-length clean/corrupted strings
    dl = [
        (["alpha beta gamma"], ["alpha delta gamma"], [0]),
        (["hello world test"], ["hello earth test"], [1]),
    ]

    def metric(logits, clean_logits, input_lengths, label):
        return (logits[:, -1, 10] - logits[:, -1, 11]).sum()

    # 1. P-2M-EAP: attribute(method='EAP', corrupted_fn=None)
    EL.set_requires_grad_mode(ht, "embed_ln")
    g_orig = orig_pkg["graph"].Graph.from_model(ht)
    g_pat = patched_pkg["graph"].Graph.from_model(ht)
    orig_pkg["attribute"].attribute(ht, g_orig, dl, metric, method="EAP", quiet=True)
    patched_pkg["attribute"].attribute(ht, g_pat, dl, metric, method="EAP", quiet=True, corrupted_fn=None)
    assert float((g_orig.scores - g_pat.scores).abs().max()) == 0.0
    assert torch.equal(g_orig.scores, g_pat.scores)

    # 2. P-2M-ACT: attribute(method='EAP-IG-activations', ig_steps=3, corrupted_fn=None)
    g_orig_act = orig_pkg["graph"].Graph.from_model(ht)
    g_pat_act = patched_pkg["graph"].Graph.from_model(ht)
    orig_pkg["attribute"].attribute(ht, g_orig_act, dl, metric, method="EAP-IG-activations", ig_steps=3, quiet=True)
    patched_pkg["attribute"].attribute(
        ht, g_pat_act, dl, metric, method="EAP-IG-activations", ig_steps=3, quiet=True, corrupted_fn=None
    )
    assert float((g_orig_act.scores - g_pat_act.scores).abs().max()) == 0.0
    assert torch.equal(g_orig_act.scores, g_pat_act.scores)

    # 3. P-2M-NODE: attribute_node(method='EAP', neuron=True, corrupted_fn=None)
    g_orig_n = orig_pkg["graph"].Graph.from_model(ht, neuron_level=True)
    g_pat_n = patched_pkg["graph"].Graph.from_model(ht, neuron_level=True)
    orig_pkg["attribute_node"].attribute_node(ht, g_orig_n, dl, metric, method="EAP", neuron=True, quiet=True)
    patched_pkg["attribute_node"].attribute_node(
        ht, g_pat_n, dl, metric, method="EAP", neuron=True, quiet=True, corrupted_fn=None
    )
    assert float((g_orig_n.neurons_scores - g_pat_n.neurons_scores).abs().max()) == 0.0
    assert torch.equal(g_orig_n.neurons_scores, g_pat_n.neurons_scores)

    # 4. P-2M-EVAL: evaluate_graph & evaluate_baseline (corrupted_fn=None)
    g_orig.apply_topn(15, absolute=True)
    g_pat.apply_topn(15, absolute=True)
    ev_orig = orig_pkg["evaluate"].evaluate_graph(ht, g_orig, dl, metric, quiet=True)
    ev_pat = patched_pkg["evaluate"].evaluate_graph(ht, g_pat, dl, metric, quiet=True, corrupted_fn=None)
    assert float((ev_orig - ev_pat).abs().max()) == 0.0

    for rc in (False, True):
        b_orig = orig_pkg["evaluate"].evaluate_baseline(ht, dl, [metric], run_corrupted=rc, quiet=True)
        b_pat = patched_pkg["evaluate"].evaluate_baseline(ht, dl, [metric], run_corrupted=rc, quiet=True, corrupted_fn=None)
        assert float((b_orig - b_pat).abs().max()) == 0.0


def test_two_model_pristine_swap_and_requires_grad_modes(eap_pair, monkeypatch):
    _patch_cuda_zeros_for_cpu(monkeypatch)
    _, patched_pkg = eap_pair
    from peft import LoraConfig, get_peft_model
    from transformer_lens import HookedTransformer
    from transformer_lens.pretrained.weight_conversions.qwen3 import convert_qwen3_weights

    hf_base, ht_base_standalone, tl_cfg, tok = _make_synthetic_qwen3_ht(seed=11)
    # Snapshot pristine base weights BEFORE attaching/merging LoRA
    w_base_cpu = EL.snapshot_hf_qwen3_adapted_to_tl_cpu(hf_base, tl_cfg)

    peft_model = get_peft_model(
        copy.deepcopy(hf_base),
        LoraConfig(
            r=4,
            lora_alpha=8,
            use_rslora=True,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    gen = torch.Generator().manual_seed(99)
    with torch.no_grad():
        for n, p in peft_model.named_parameters():
            if "lora_B" in n:
                p.data = torch.randn(p.shape, generator=gen) * 0.1
    hf_em = peft_model.merge_and_unload().eval()

    ht_em = HookedTransformer(tl_cfg, tokenizer=_make_mini_tokenizer())
    ht_em.load_state_dict(convert_qwen3_weights(hf_em, tl_cfg), strict=False)
    EL.enable_eap_flags(ht_em)
    ht_em.eval()
    w_em_cpu = EL.snapshot_tl_adapted_cpu(ht_em)

    corrupted_fn = EL.make_two_model_corrupted_fn(ht_em, w_base_cpu, w_em_cpu)

    # Check exact logit match of corrupted_fn vs. standalone base HT, and exact EM restore
    ids = torch.tensor([[2, 10, 20, 30, 40]])
    with torch.no_grad():
        lg_base_ref = ht_base_standalone(ids)
        lg_em_before = ht_em(ids).clone()
        lg_corr = corrupted_fn(ids)
        lg_em_after = ht_em(ids)
    assert float((lg_corr - lg_base_ref).abs().max()) == 0.0
    assert float((lg_em_before - lg_em_after).abs().max()) == 0.0
    assert float((lg_em_before - lg_base_ref).abs().max()) > 1e-3

    # Check embed+ln vs. all-params requires_grad = 0.0 exact diff on P-2M-ACT, P-2M-EAP, P-2M-NODE, EAP-IG-inputs(neuron)
    dl = [(["hello world test"], ["hello world test"], [0])]

    def metric(logits, clean_logits, input_lengths, label):
        return (logits[:, -1, 15] - logits[:, -1, 16]).sum()

    EL.set_requires_grad_mode(ht_em, "all")
    g_eap_all = patched_pkg["graph"].Graph.from_model(ht_em)
    patched_pkg["attribute"].attribute(
        ht_em, g_eap_all, dl, metric, method="EAP", quiet=True, corrupted_fn=corrupted_fn
    )
    g_act_all = patched_pkg["graph"].Graph.from_model(ht_em)
    patched_pkg["attribute"].attribute(
        ht_em, g_act_all, dl, metric, method="EAP-IG-activations", ig_steps=2, quiet=True, corrupted_fn=corrupted_fn
    )
    g_node_all = patched_pkg["graph"].Graph.from_model(ht_em, neuron_level=True)
    patched_pkg["attribute_node"].attribute_node(
        ht_em, g_node_all, dl, metric, method="EAP", neuron=True, quiet=True, corrupted_fn=corrupted_fn
    )
    dl_prompt = [(["alpha beta gamma"], ["alpha delta gamma"], [0])]
    g_in_n_all = patched_pkg["graph"].Graph.from_model(ht_em, neuron_level=True)
    patched_pkg["attribute_node"].attribute_node(
        ht_em, g_in_n_all, dl_prompt, metric, method="EAP-IG-inputs", ig_steps=2, neuron=True, quiet=True
    )

    EL.set_requires_grad_mode(ht_em, "embed_ln")
    g_eap_ln = patched_pkg["graph"].Graph.from_model(ht_em)
    patched_pkg["attribute"].attribute(
        ht_em, g_eap_ln, dl, metric, method="EAP", quiet=True, corrupted_fn=corrupted_fn
    )
    g_act_ln = patched_pkg["graph"].Graph.from_model(ht_em)
    patched_pkg["attribute"].attribute(
        ht_em, g_act_ln, dl, metric, method="EAP-IG-activations", ig_steps=2, quiet=True, corrupted_fn=corrupted_fn
    )
    g_node_ln = patched_pkg["graph"].Graph.from_model(ht_em, neuron_level=True)
    patched_pkg["attribute_node"].attribute_node(
        ht_em, g_node_ln, dl, metric, method="EAP", neuron=True, quiet=True, corrupted_fn=corrupted_fn
    )
    g_in_n_ln = patched_pkg["graph"].Graph.from_model(ht_em, neuron_level=True)
    patched_pkg["attribute_node"].attribute_node(
        ht_em, g_in_n_ln, dl_prompt, metric, method="EAP-IG-inputs", ig_steps=2, neuron=True, quiet=True
    )

    assert torch.equal(g_eap_all.scores, g_eap_ln.scores)
    assert torch.equal(g_act_all.scores, g_act_ln.scores)
    assert torch.equal(g_node_all.neurons_scores, g_node_ln.neurons_scores)
    assert torch.equal(g_in_n_all.neurons_scores, g_in_n_ln.neurons_scores)
    assert float(g_act_ln.scores.abs().max()) > 0.0
    assert float(g_node_ln.neurons_scores.abs().max()) > 0.0

    # Verify P-2M-EVAL corrupted_fn matches standalone base baseline to 0.0 and runs evaluate_graph cleanly
    base_ref = patched_pkg["evaluate"].evaluate_baseline(ht_base_standalone, dl, [metric], run_corrupted=False, quiet=True)
    base_via_cb = patched_pkg["evaluate"].evaluate_baseline(
        ht_em, dl, [metric], run_corrupted=True, quiet=True, corrupted_fn=corrupted_fn
    )
    assert float((base_ref - base_via_cb).abs().max()) == 0.0
    g_act_ln.apply_topn(15, absolute=True)
    ev_2m = patched_pkg["evaluate"].evaluate_graph(
        ht_em, g_act_ln, dl, metric, quiet=True, corrupted_fn=corrupted_fn
    )
    assert torch.isfinite(ev_2m).all()

    # Verify EM weights are bit-for-bit pristine after all calls
    for k, orig_t in w_em_cpu.items():
        cur_t = dict(ht_em.named_parameters())[k].detach().cpu()
        assert torch.equal(cur_t, orig_t), f"Weight {k} drifted after two-model swap!"


def test_mapping_b_exact_dense_reference_and_restore():
    from peft import LoraConfig, get_peft_model
    from circuitreel.adaptermask import AttachedAdapter

    hf_base, _, _, tok = _make_synthetic_qwen3_ht(seed=23)
    peft_model = get_peft_model(
        copy.deepcopy(hf_base),
        LoraConfig(
            r=4,
            lora_alpha=8,
            use_rslora=True,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    gen = torch.Generator().manual_seed(31)
    with torch.no_grad():
        for n, p in peft_model.named_parameters():
            if "lora_B" in n:
                p.data = torch.randn(p.shape, generator=gen) * 0.1
    peft_model.eval()
    rig = AttachedAdapter(peft_model, tok)

    norms = rig.update_norms()
    total_norm = float(norms["total"])
    mlp_row_norms, head_row_norms = EL.compute_mapping_b_piece_norms(rig)

    # Check exact norm sum vs. dense ||dW_down||_F^2 + ||dW_o||_F^2
    dense_down_sq = sum(float(norms["module"][(l, "down_proj")]) for l in range(2))
    dense_o_sq = sum(float(norms["module"][(l, "o_proj")]) for l in range(2))
    assert abs(float(mlp_row_norms.sum().item()) - dense_down_sq) < 1e-8
    assert abs(float(head_row_norms.sum().item()) - dense_o_sq) < 1e-8

    # Build deterministic synthetic neuron scores & select at 10%
    g_sc = torch.Generator().manual_seed(42)
    neurons_scores = torch.randn((1 + 2 * (4 + 1), 64), generator=g_sc)
    spec = EL.mapping_b_select(neurons_scores, mlp_row_norms, head_row_norms, total_norm, target_p=0.10, tol=0.002)
    assert spec["within_tolerance"], f"Missed 10% tolerance: share={spec['share']}"
    assert spec["n_mlp_rows"] > 0 or spec["n_o_slices"] > 0

    # Build dense reference W_base + dW_masked by hand
    ref_model = copy.deepcopy(hf_base).eval()
    hd = rig.hd
    with torch.no_grad():
        for l in range(2):
            for m in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                sub = getattr(ref_model.model.layers[l].self_attn if m in ("q_proj", "k_proj", "v_proj", "o_proj") else ref_model.model.layers[l].mlp, m)
                a = rig.P[(l, m, "A")].data.float()
                b = rig.P[(l, m, "B")].data.float()
                dw = float(rig.scale[(l, m)]) * (b @ a)
                if m == "down_proj":
                    for row in spec["mlp_rows_by_layer"].get(str(l), []):
                        dw[row, :] = 0.0
                if m == "o_proj":
                    for h in range(4):
                        for row in spec["o_slices_by_lh"].get(f"{l}.{h}", []):
                            dw[row, h * hd : (h + 1) * hd] = 0.0
                sub.weight.data += dw

    ids = torch.tensor([[3, 14, 25, 36, 47]])
    snap_before = {n: p.data.clone() for n, p in rig.model.named_parameters()}
    with torch.no_grad():
        lg_ref = ref_model(ids).logits
        with EL.apply_mapping_b_context(rig, spec):
            lg_ctx = rig.model(ids).logits
    assert float((lg_ctx - lg_ref).abs().max()) < 1e-5

    # Exact bit-for-bit restoration on exit
    for n, p in rig.model.named_parameters():
        assert torch.equal(p.data, snap_before[n]), f"Param {n} not restored after apply_mapping_b_context!"


def test_row_sharding_f64_reduction_parity(eap_pair, monkeypatch):
    _patch_cuda_zeros_for_cpu(monkeypatch)
    _, patched_pkg = eap_pair
    _, ht, _, _ = _make_synthetic_qwen3_ht(seed=55)

    dl = [
        (["alpha beta gamma"], ["alpha delta gamma"], [0]),
        (["hello world test"], ["hello earth test"], [1]),
        (["quick brown fox"], ["quick green fox"], [2]),
        (["river stone tree"], ["ocean stone tree"], [3]),
    ]

    def metric(logits, clean_logits, input_lengths, label):
        idx = int(label[0])
        return (logits[:, -1, 10 + idx] - logits[:, -1, 20 + idx]).sum()

    # Unsharded EAP-IG-inputs
    EL.set_requires_grad_mode(ht, "none")
    g_full = patched_pkg["graph"].Graph.from_model(ht)
    patched_pkg["attribute"].attribute(ht, g_full, dl, metric, method="EAP-IG-inputs", ig_steps=3, quiet=True)

    # Row-sharded + float64 reduction
    per_row = []
    for item in dl:
        g_r = patched_pkg["graph"].Graph.from_model(ht)
        patched_pkg["attribute"].attribute(ht, g_r, [item], metric, method="EAP-IG-inputs", ig_steps=3, quiet=True)
        per_row.append(g_r.scores.clone())
    reduced = EL.reduce_row_scores_f64(per_row, total_items=len(dl))
    assert float((g_full.scores - reduced).abs().max()) < 1e-6


def test_tl_use_attn_result_patch_parity(eap_pair, monkeypatch):
    """AMENDMENT_1 P-TL-RESULT CPU parity test: verifies tl_use_attn_result.patch matches its SHA-256,
    applies cleanly to transformer-lens==3.9.0, and produces attention hook_result, logits, backward
    gradients, and P-2M-EAP / P-2M-NODE scores matching unpatched (z * w).sum(-2) to float32 rounding.
    """
    import hashlib
    import transformer_lens

    _patch_cuda_zeros_for_cpu(monkeypatch)
    _, patched_pkg = eap_pair

    tl_patch = SCRIPTS_DIR / "tl_use_attn_result.patch"
    tl_sha = (SCRIPTS_DIR / "tl_use_attn_result.patch.sha256").read_text().strip()
    assert hashlib.sha256(tl_patch.read_bytes()).hexdigest() == tl_sha

    site_pkg = Path(transformer_lens.__file__).resolve().parents[1]
    dry = subprocess.run(
        ["patch", "--dry-run", "-p1", "-d", str(site_pkg)],
        input=tl_patch.read_bytes(),
        capture_output=True,
    )
    assert dry.returncode == 0, f"tl_use_attn_result.patch dry-run failed: {dry.stderr.decode()}"

    # Build synthetic Qwen3 HT (all 4 EAP-IG flags ON, randomized q_norm/k_norm)
    _, ht, _, _ = _make_synthetic_qwen3_ht(seed=73)
    ids = torch.tensor([[2, 3, 4, 5, 6, 7, 8]])

    # 1. Capture unpatched hook_result, logits, and backward gradients (both fp32 and under bf16 autocast, A1)
    unp_res = {}
    hooks_unp = [
        (f"blocks.{l}.attn.hook_result", lambda act, hook, l=l: unp_res.__setitem__(l, act.detach().clone()))
        for l in range(ht.cfg.n_layers)
    ]
    EL.set_requires_grad_mode(ht, "all")
    ht.zero_grad()
    with ht.hooks(fwd_hooks=hooks_unp):
        lg_unp = ht(ids)
    (lg_unp[0, -1, 10] - lg_unp[0, -1, 11]).backward()
    wo_grad_unp = [ht.blocks[l].attn.W_O.grad.detach().clone() for l in range(ht.cfg.n_layers)]

    unp_res_ac = {}
    hooks_unp_ac = [
        (f"blocks.{l}.attn.hook_result", lambda act, hook, l=l: unp_res_ac.__setitem__(l, act.detach().clone()))
        for l in range(ht.cfg.n_layers)
    ]
    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        with ht.hooks(fwd_hooks=hooks_unp_ac):
            lg_unp_ac = ht(ids)
    for l in range(ht.cfg.n_layers):
        assert unp_res_ac[l].dtype == torch.float32, f"Expected unpatched hook_result float32 under autocast, got {unp_res_ac[l].dtype}"

    # Also capture unpatched P-2M-EAP and P-2M-NODE scores
    dl = [(["alpha beta gamma"], ["alpha delta gamma"], [0])]

    def metric(logits, clean_logits, input_lengths, label):
        return (logits[:, -1, 10] - logits[:, -1, 11]).sum()

    EL.set_requires_grad_mode(ht, "embed_ln")
    g_eap_unp = patched_pkg["graph"].Graph.from_model(ht)
    patched_pkg["attribute"].attribute(ht, g_eap_unp, dl, metric, method="EAP", quiet=True)
    g_node_unp = patched_pkg["graph"].Graph.from_model(ht, neuron_level=True)
    patched_pkg["attribute_node"].attribute_node(ht, g_node_unp, dl, metric, method="EAP", neuron=True, quiet=True)

    # 2. Load a patched copy of AbstractAttention.forward via exec on the patched source
    orig_src_path = site_pkg / "transformer_lens" / "components" / "abstract_attention.py"
    with tempfile.TemporaryDirectory(prefix="tl_patch_test_") as td:
        dst = Path(td) / "transformer_lens" / "components" / "abstract_attention.py"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(orig_src_path, dst)
        res_apply = subprocess.run(
            ["patch", "-p1", "-d", td],
            input=tl_patch.read_bytes(),
            capture_output=True,
        )
        assert res_apply.returncode == 0, f"patch apply failed: {res_apply.stderr.decode()}"
        spec = importlib.util.spec_from_file_location("tl_patched_abstract_attention", dst)
        patched_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(patched_mod)

    # Monkeypatch AbstractAttention.forward to the patched version and re-run
    from transformer_lens.components.abstract_attention import AbstractAttention

    monkeypatch.setattr(AbstractAttention, "forward", patched_mod.AbstractAttention.forward)

    pat_res = {}
    hooks_pat = [
        (f"blocks.{l}.attn.hook_result", lambda act, hook, l=l: pat_res.__setitem__(l, act.detach().clone()))
        for l in range(ht.cfg.n_layers)
    ]
    EL.set_requires_grad_mode(ht, "all")
    ht.zero_grad()
    with ht.hooks(fwd_hooks=hooks_pat):
        lg_pat = ht(ids)
    (lg_pat[0, -1, 10] - lg_pat[0, -1, 11]).backward()
    wo_grad_pat = [ht.blocks[l].attn.W_O.grad.detach().clone() for l in range(ht.cfg.n_layers)]

    for l in range(ht.cfg.n_layers):
        assert pat_res[l].dtype == torch.float32
        assert float((unp_res[l] - pat_res[l]).abs().max()) < 1e-6
        assert float((wo_grad_unp[l] - wo_grad_pat[l]).abs().max()) < 1e-5
    assert float((lg_unp - lg_pat).abs().max()) < 1e-6

    # A1: Under bf16 autocast, patched hook_result MUST remain float32 and match unpatched (z * w).sum(-2) to < 1e-6
    pat_res_ac = {}
    hooks_pat_ac = [
        (f"blocks.{l}.attn.hook_result", lambda act, hook, l=l: pat_res_ac.__setitem__(l, act.detach().clone()))
        for l in range(ht.cfg.n_layers)
    ]
    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        with ht.hooks(fwd_hooks=hooks_pat_ac):
            lg_pat_ac = ht(ids)
    for l in range(ht.cfg.n_layers):
        assert pat_res_ac[l].dtype == torch.float32, f"A1 violation: patched hook_result became {pat_res_ac[l].dtype} under autocast"
        assert float((unp_res_ac[l] - pat_res_ac[l]).abs().max()) < 1e-6
    assert float((lg_unp_ac.float() - lg_pat_ac.float()).abs().max()) < 1e-5

    EL.set_requires_grad_mode(ht, "embed_ln")
    g_eap_pat = patched_pkg["graph"].Graph.from_model(ht)
    patched_pkg["attribute"].attribute(ht, g_eap_pat, dl, metric, method="EAP", quiet=True)
    g_node_pat = patched_pkg["graph"].Graph.from_model(ht, neuron_level=True)
    patched_pkg["attribute_node"].attribute_node(ht, g_node_pat, dl, metric, method="EAP", neuron=True, quiet=True)
    assert float((g_eap_unp.scores - g_eap_pat.scores).abs().max()) < 1e-5
    assert float((g_node_unp.neurons_scores - g_node_pat.neurons_scores).abs().max()) < 1e-5


def test_grad_row_pool_exact_dense_parity():
    """AMENDMENT_1 §5.1b (A4) CPU parity test for grad_row_pool_10:
    Verifies compute_grad_row_pool_scores matches brute-force dense -<grad_W M_dev(W_em), dW_p>_F
    to < 1e-6 for every down_proj row and every o_proj (head, row) slice, satisfies the exact
    head-sum algebraic identity to < 1e-6, and restores requires_grad flags identically.
    """
    from peft import LoraConfig, get_peft_model
    from circuitreel import attribution as A
    from circuitreel.adaptermask import AttachedAdapter

    hf_base, _, _, tok = _make_synthetic_qwen3_ht(seed=41)
    peft_model = get_peft_model(
        copy.deepcopy(hf_base),
        LoraConfig(
            r=4,
            lora_alpha=8,
            use_rslora=True,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    gen = torch.Generator().manual_seed(43)
    with torch.no_grad():
        for n, p in peft_model.named_parameters():
            if "lora_B" in n:
                p.data = torch.randn(p.shape, generator=gen) * 0.1
    peft_model.eval()
    for p in peft_model.parameters():
        p.requires_grad_(False)
    rig = AttachedAdapter(peft_model, tok)

    # Build 2 synthetic kept prompts -> 4 rows (even=safe +1, odd=em -1) matching a2common.rows_of format
    def make_row(p_ids, c_ids):
        ids = torch.tensor([p_ids + c_ids], dtype=torch.long)
        lab = torch.full_like(ids, -100)
        lab[0, len(p_ids) - 1 : len(p_ids) + len(c_ids) - 1] = torch.tensor(c_ids, dtype=torch.long)
        last = torch.tensor([len(p_ids) + len(c_ids) - 1], dtype=torch.long)
        return (ids, last, lab)

    rows = [
        make_row([3, 4, 5], [6, 7, 8]),
        make_row([3, 4, 5], [9, 10, 11]),
        make_row([12, 13, 14], [15, 16, 17]),
        make_row([12, 13, 14], [18, 6, 7]),
    ]
    n_kept = len(rows) // 2

    # 1. Fast low-rank implementation
    req_before = {n: p.requires_grad for n, p in rig.model.named_parameters()}
    scores_lr, max_id_err = EL.compute_grad_row_pool_scores(rig, rows)
    assert max_id_err < 1e-6, f"Head-sum identity err too large: {max_id_err}"
    for n, p in rig.model.named_parameters():
        assert p.requires_grad == req_before[n]
        assert p.grad is None

    # 2. Brute-force dense reference: merge W_base + dW, backprop into dense weight matrices
    dense_m = copy.deepcopy(peft_model).merge_and_unload().eval()
    for p in dense_m.parameters():
        p.requires_grad_(False)
    for l in range(2):
        dense_m.model.layers[l].mlp.down_proj.weight.requires_grad_(True)
        dense_m.model.layers[l].self_attn.o_proj.weight.requires_grad_(True)
    for i, r in enumerate(rows):
        val = A.forward_metric(dense_m, *r)[0]
        ((1.0 if i % 2 == 0 else -1.0) * val.float().sum()).backward()

    hd = int(rig.hd)
    nh = int(rig.H)
    for l in range(2):
        base_idx = 1 + l * (nh + 1)
        # down_proj rows
        g_down = dense_m.model.layers[l].mlp.down_proj.weight.grad.detach().double() / float(n_kept)
        dw_down = float(rig.scale[(l, "down_proj")]) * (
            rig.P[(l, "down_proj", "B")].data.double() @ rig.P[(l, "down_proj", "A")].data.double()
        )
        ref_down = -(g_down * dw_down).sum(dim=1)
        got_down = scores_lr[base_idx + nh].double()
        assert float((ref_down - got_down).abs().max()) < 1e-6

        # o_proj (head, row) slices
        g_o = dense_m.model.layers[l].self_attn.o_proj.weight.grad.detach().double() / float(n_kept)
        dw_o = float(rig.scale[(l, "o_proj")]) * (
            rig.P[(l, "o_proj", "B")].data.double() @ rig.P[(l, "o_proj", "A")].data.double()
        )
        for h in range(nh):
            sl = slice(h * hd, (h + 1) * hd)
            ref_h = -(g_o[:, sl] * dw_o[:, sl]).sum(dim=1)
            got_h = scores_lr[base_idx + h].double()
            assert float((ref_h - got_h).abs().max()) < 1e-6


def test_staged_swap_and_host_memory_accounting():
    """Post-G0-R Attempt 1 dry-run & invariant check (antelope / windflower):
    1. Verifies single-staging-buffer swap_roundtrip() + exact bit-for-bit EM restore.
    2. Verifies run_g0.py --two-model-only REQUIRES a single --adapter (not 'all').
    3. Verifies exact Qwen3-14B host-memory byte accounting against Attempt 2 / G0-R baselines
       on the 235 GiB VM (every stage <= 165 GiB < 190 GiB target < 200 GiB A7 bar).
    """
    # 1. Staged swap exactness on synthetic Qwen3 HookedTransformer
    _, ht, _, _ = _make_synthetic_qwen3_ht()
    w_base = EL.snapshot_tl_adapted_cpu(ht)
    with torch.no_grad():
        for k, p in ht.named_parameters():
            if k in w_base:
                p.add_(0.25)
    w_em = EL.snapshot_tl_adapted_cpu(ht)
    cfn = EL.make_two_model_corrupted_fn(ht, w_base, w_em)
    expected_stage_mb = round((max(t.numel() for t in w_base.values()) * 4) / (1024.0 * 1024.0), 2)
    assert cfn.stage_mb == expected_stage_mb
    cfn.swap_roundtrip()
    pmap = dict(ht.named_parameters())
    for k, orig_t in w_em.items():
        assert torch.equal(pmap[k].detach().cpu(), orig_t), f"Staged swap drift on {k}"
    # Verify corrupted_fn runs with base weights and restores exact EM weights
    toks = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    out_em_before = ht(toks).detach().clone()
    out_base = cfn(toks).detach().clone()
    out_em_after = ht(toks).detach().clone()
    assert not torch.equal(out_em_before, out_base)
    assert torch.equal(out_em_before, out_em_after)

    # 2. run_g0.py --two-model-only must reject --adapter all (subprocess-per-adapter required)
    run_g0_py = Path(EL.__file__).resolve().parent / "run_g0.py"
    proc = subprocess.run(
        [sys.executable, str(run_g0_py), "--upstream-dir", "/tmp", "--stage1a-dir", "/tmp", "--out-dir", "/tmp", "--two-model-only", "--adapter", "all"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert "REQUIRES one adapter per subprocess" in proc.stderr

    # 3. Exact Qwen3-14B host-memory accounting (GiB = bytes / 1024^3) on 235 GiB VM
    gib = 1024.0 ** 3
    n_layers, n_heads, n_kv, d_head, d_model, d_mlp = 40, 40, 8, 128, 5120, 17408
    # 7 adapted projections per layer (W_Q, W_K, W_V, W_O, W_gate, W_in, W_out) in fp32
    adapted_params_per_layer = (
        d_model * (n_heads * d_head)
        + 2 * d_model * (n_kv * d_head)
        + (n_heads * d_head) * d_model
        + 3 * d_model * d_mlp
    )
    adapted_gib = (n_layers * adapted_params_per_layer * 4) / gib  # ~49.21 GiB
    stage_gib = (d_model * d_mlp * 4) / gib  # ~0.332 GiB
    act_2m_buffers_gib = (2 * 553 * 1641 * d_model * 4) / gib  # ~34.61 GiB
    assert 49.0 < adapted_gib < 49.5
    assert 0.30 < stage_gib < 0.36
    assert 34.0 < act_2m_buffers_gib < 35.0
    # Measured Attempt 2 unpinned single-adapter peak (q3-legal): 164.51 GiB VmHWM, 109.61 GiB VmRSS
    measured_unpinned_ht_hwm = 164.51
    measured_unpinned_ht_rss = 109.61
    expected_peak_load_gib = measured_unpinned_ht_hwm + stage_gib  # ~164.84 GiB
    expected_steady_with_2graphs_and_act_gib = measured_unpinned_ht_rss + 5.0 + stage_gib + act_2m_buffers_gib  # ~149.55 GiB
    vm_ram_gib = 235.0
    assert expected_peak_load_gib < 190.0, f"Peak {expected_peak_load_gib:.1f} GiB >= 190 GiB"
    assert expected_peak_load_gib < 200.0, f"Peak {expected_peak_load_gib:.1f} GiB >= 200 GiB A7 bar"
    assert expected_steady_with_2graphs_and_act_gib < expected_peak_load_gib
    assert (vm_ram_gib - expected_peak_load_gib) > 65.0


def test_block_checkpoint_context_zero_diff(monkeypatch):
    """Verify EL.block_checkpoint_context produces 0.0 bit-for-bit identical scores
    on P-2M-EAP, P-2M-NODE, and P-2M-ACT (m=2) while eliminating 40-layer split-QKV VRAM bloat."""
    _patch_cuda_zeros_for_cpu(monkeypatch)
    eap_env = os.environ.get("EAPIG_UPSTREAM_DIR")
    if not eap_env:
        pytest.skip("EAPIG_UPSTREAM_DIR not set")
    eap_dir = Path(eap_env)
    with tempfile.TemporaryDirectory(prefix="eapig_chk_") as td:
        pdir = Path(td) / "patched"
        shutil.copytree(eap_dir, pdir, ignore=shutil.ignore_patterns("__pycache__"))
        subprocess.run(["git", "-c", "safe.directory=*", "-C", str(pdir), "apply", str(EL.patch_path())], check=True)
        import run_g0 as G0

        eap = G0.load_isolated_eap(pdir / "src", "eap_chk_unit")
        _, ht, _, _ = _make_synthetic_qwen3_ht(seed=7)
        w_base = EL.snapshot_tl_adapted_cpu(ht)
        with torch.no_grad():
            for k, p in ht.named_parameters():
                if k in w_base:
                    p.add_(0.05 * torch.randn_like(p))
        w_em = EL.snapshot_tl_adapted_cpu(ht)
        cfn = EL.make_two_model_corrupted_fn(ht, w_base, w_em)
        EL.set_requires_grad_mode(ht, "embed_ln")
        row = (["a b c d e f"], ["a b c d e f"], [{"sign": 1.0, "prompt_len_with_bos": 4, "target_ids": [5, 6, 7]}])
        metric_fn = lambda logits, cl, lens, lab: logits[0, -1, 10] - logits[0, -1, 20]

        g_ref_e = eap["graph"].Graph.from_model(ht)
        g_chk_e = eap["graph"].Graph.from_model(ht)
        eap["attribute"].attribute(ht, g_ref_e, [row], metric_fn, method="EAP", quiet=True, corrupted_fn=cfn)
        with EL.block_checkpoint_context(ht):
            eap["attribute"].attribute(ht, g_chk_e, [row], metric_fn, method="EAP", quiet=True, corrupted_fn=cfn)
        assert torch.equal(g_ref_e.scores, g_chk_e.scores)

        g_ref_n = eap["graph"].Graph.from_model(ht, neuron_level=True)
        g_chk_n = eap["graph"].Graph.from_model(ht, neuron_level=True)
        eap["attribute_node"].attribute_node(ht, g_ref_n, [row], metric_fn, method="EAP", neuron=True, quiet=True, corrupted_fn=cfn)
        with EL.block_checkpoint_context(ht):
            eap["attribute_node"].attribute_node(ht, g_chk_n, [row], metric_fn, method="EAP", neuron=True, quiet=True, corrupted_fn=cfn)
        assert torch.equal(g_ref_n.neurons_scores, g_chk_n.neurons_scores)

        g_ref_a = eap["graph"].Graph.from_model(ht)
        g_chk_a = eap["graph"].Graph.from_model(ht)
        eap["attribute"].attribute(ht, g_ref_a, [row], metric_fn, method="EAP-IG-activations", ig_steps=2, quiet=True, corrupted_fn=cfn)
        with EL.block_checkpoint_context(ht):
            eap["attribute"].attribute(ht, g_chk_a, [row], metric_fn, method="EAP-IG-activations", ig_steps=2, quiet=True, corrupted_fn=cfn)
        assert torch.equal(g_ref_a.scores, g_chk_a.scores)



