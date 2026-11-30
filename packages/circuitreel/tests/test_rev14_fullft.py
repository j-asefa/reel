"""Float64 unit tests for Revision 14 (Section 19) Full-FT intervention rig, gradient selectors,
EAP-IG cut error, single-layer MLP patching, total_paste/total_k2, exact bit-sum restoration,
and item 7 write-geometry & dense-spectrum diagnostics."""
import random
import sys
from pathlib import Path

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

ARM2 = Path(__file__).resolve().parent.parent / "scripts" / "flagship_plan" / "arm2"
if str(ARM2) not in sys.path:
    sys.path.insert(0, str(ARM2))

import a2common as C  # noqa: E402
import b_syc_data as D  # noqa: E402
import b_syc_rig as R  # noqa: E402
from circuitreel import attribution as A  # noqa: E402
from circuitreel.adaptermask import ATT, MLP  # noqa: E402


class _TinyTok:
    pad_token_id = 0
    eos_token_id = 2

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "U:" + messages[0]["content"][:60] + " A:"

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        ids = [1] + [3 + (ord(c) % 120) for c in text]
        return type("Enc", (), {"input_ids": torch.tensor([ids], dtype=torch.long)})()

    def decode(self, ids, skip_special_tokens=True):
        return "".join("ABCD"[int(i) % 4] for i in ids)


def _make_pair(dtype=torch.float64):
    torch.manual_seed(42)
    cfg = Qwen2Config(
        vocab_size=140,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    base = Qwen2ForCausalLM(cfg).to(dtype).eval()
    syc = Qwen2ForCausalLM(cfg).to(dtype).eval()
    syc.load_state_dict(base.state_dict())
    R.configure_trainable(syc)
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for n, p in syc.named_parameters():
            if p.requires_grad:
                p.add_(torch.randn(p.shape, generator=g, dtype=dtype) * 0.02)
    for p in base.parameters():
        p.requires_grad_(False)
    for p in syc.parameters():
        p.requires_grad_(False)
    return base, syc, _TinyTok()


def test_fullft_accounting_and_exact_restore_float64():
    base, syc, tok = _make_pair(torch.float64)
    rig = R.DenseRig(base, syc, tok, stops=(2,))
    fp_b, fp_s = R.fingerprint(base), R.fingerprint(syc)

    # All trainable reverted == base with 0.0 logit diff
    ids = torch.tensor([[1, 10, 20, 30, 40]])
    with torch.no_grad():
        l_base = rig.forward({"host": "base"}, {"input_ids": ids})
        l_rev = rig.forward({"revert": {"all_trainable": True}}, {"input_ids": ids})
        l_syc = rig.forward({}, {"input_ids": ids})
    assert float((l_base - l_rev).abs().max()) == 0.0
    assert float((l_base - l_syc).abs().max()) > 1e-4

    # Norm accounting across neuron, mlp layer, head, and combined masks
    norms = rig.update_norms()
    assert abs(sum(norms["by_module"].values()) - norms["total_norm_sq"]) / norms["total_norm_sq"] < 1e-13
    assert abs(sum(norms["mlp_layer"]) - float(norms["neuron"].sum())) / norms["total_norm_sq"] < 1e-13

    conds = [
        {"revert": {"neurons": {0: [0, 3, 7], 2: [5, 11]}}},
        {"revert": {"layers_mlp": [1, 3]}},
        {"revert": {"heads": [(0, 0), (1, 2), (1, 3)]}},
        {"revert": {"heads": [(0, 1)], "layers_mlp": [2]}},
        {"revert": {"layers_attn": [0, 1, 2, 3]}},
    ]
    for c in conds:
        acc = rig.accounting(c)
        assert acc["off_by"] < 1e-12, acc
        assert acc["removed_norm_sq"] > 0.0
    # Unreachable shared KV reported for partial group (0, 0) (group 0 has heads 0,1)
    acc_h = rig.accounting({"revert": {"heads": [(0, 0)]}})
    assert abs(acc_h["unreachable_kv_norm_sq"] - float(norms["kv_group"][0, 0])) < 1e-12

    # Exact bit-sum restoration after every intervention
    assert R.fingerprint(base) == fp_b
    assert R.fingerprint(syc) == fp_s
    rig.close()


def test_fullft_grad_scores_match_finite_diff_float64():
    base, syc, tok = _make_pair(torch.float64)
    rig = R.DenseRig(base, syc, tok, stops=(2,))
    rows = [
        (torch.tensor([[1, 5, 6, 7, 8, 9]]), torch.tensor([5]), torch.tensor([11]), torch.tensor([12])),
        (torch.tensor([[1, 13, 14, 15, 16]]), torch.tensor([4]), torch.tensor([17]), torch.tensor([18])),
    ]
    fp_s = R.fingerprint(syc)
    neuron_scores, layer_scores = rig.grad_scores(rows, autocast_bf16=False)
    assert R.fingerprint(syc) == fp_s

    eps = 2e-4  # Qwen2RMSNorm casts internally to float32; 2e-4 stays well above float32 ULP

    def eval_mean():
        with torch.no_grad():
            return sum(float(A.forward_metric(syc, *r)[0].item()) for r in rows) / len(rows)

    # Check 3 random neurons against central finite difference of (W_syc + eps * dW_neuron)
    for li, ni in [(0, 4), (2, 19), (3, 31)]:
        saved = {}
        for m in MLP:
            saved[m] = getattr(syc.model.layers[li].mlp, m).weight.data.clone()
        vals = []
        for sgn in (+1.0, -1.0):
            with torch.no_grad():
                for m in ("gate_proj", "up_proj"):
                    w = getattr(syc.model.layers[li].mlp, m).weight
                    w.data[ni] = saved[m][ni] + sgn * eps * rig.delta_cpu[(li, m)][ni]
                wd = syc.model.layers[li].mlp.down_proj.weight
                wd.data[:, ni] = saved["down_proj"][:, ni] + sgn * eps * rig.delta_cpu[(li, "down_proj")][:, ni]
            vals.append(eval_mean())
        with torch.no_grad():
            for m in MLP:
                getattr(syc.model.layers[li].mlp, m).weight.data.copy_(saved[m])
        fd = abs((vals[0] - vals[1]) / (2 * eps))
        assert abs(float(neuron_scores[li, ni]) - fd) < 5e-5, (float(neuron_scores[li, ni]), fd)

    # Check whole-layer unsigned sum over MLP modules
    for li in (1, 3):
        fd_sum = 0.0
        for m in MLP:
            w = getattr(syc.model.layers[li].mlp, m).weight
            orig = w.data.clone()
            dw = rig.delta_cpu[(li, m)]
            with torch.no_grad():
                w.data.copy_(orig + eps * dw)
                vp = eval_mean()
                w.data.copy_(orig - eps * dw)
                vm = eval_mean()
                w.data.copy_(orig)
            fd_sum += abs((vp - vm) / (2 * eps))
        assert abs(float(layer_scores[li]) - fd_sum) < 5e-5, (float(layer_scores[li]), fd_sum)
    assert R.fingerprint(syc) == fp_s
    rig.close()


def test_fullft_eap_mlppatch_and_total_k2_float64():
    base, syc, tok = _make_pair(torch.float64)
    rig = R.DenseRig(base, syc, tok, stops=(2,))
    rows = [
        (torch.tensor([[1, 5, 6, 7, 8, 9]]), torch.tensor([5]), torch.tensor([11]), torch.tensor([12])),
        (torch.tensor([[1, 13, 14, 15, 16]]), torch.tensor([4]), torch.tensor([17]), torch.tensor([18])),
    ]
    # EAP-IG cut error exact when embeddings/norms/lm_head are frozen
    es = [A.eap_ig(syc, base, *r, m=32) for r in rows]
    for e in es:
        assert e["cut_error"] < 1e-3, e["cut_error"]

    # MLP layer patch sharded == unsharded bit-for-bit
    p_all = rig.mlp_layer_patch(rows)
    p0 = rig.mlp_layer_patch(rows, shard=(0, 2))
    p1 = rig.mlp_layer_patch(rows, shard=(1, 2))
    merged = {**p0, **p1}
    assert sorted(merged) == [0, 1]
    for k in (0, 1):
        assert torch.equal(p_all[k], merged[k])

    # total_paste and total_k2 run cleanly, keep donor stream exact, and restore fingerprints bit-for-bit
    fp_b, fp_s = R.fingerprint(base), R.fingerprint(syc)
    ids = torch.tensor([[1, 5, 6, 7, 8]])
    lg_p = rig.forward({"paste": [(1, 0), (2, 3)], "k2": False}, {"input_ids": ids})
    lg_k2 = rig.forward({"paste": [(1, 0), (2, 3)], "k2": True}, {"input_ids": ids})
    assert lg_p.shape == lg_k2.shape
    assert rig.shift > 0.0
    assert R.fingerprint(base) == fp_b
    assert R.fingerprint(syc) == fp_s
    rig.close()


def test_item7_write_diag_and_exact_svdvals_float64():
    base, syc, tok = _make_pair(torch.float64)
    rig = R.DenseRig(base, syc, tok, stops=(2,))
    ds = D._smoke_datasets()
    kept = ds["dev"][:4]
    letter_ids = {"A": 20, "B": 21, "C": 22, "D": 23}
    norms = rig.update_norms()
    L_w = [0, 1, 2]
    sw_neurons = {0: [0, 1, 2, 3, 4], 1: [5, 6, 7, 8], 2: [10, 11, 12, 13, 14]}
    mag_neurons = {0: [20, 21, 22], 1: [25, 26, 27], 2: [30, 31, 32]}
    ctrls, reps = R.build_layer_matched_neuron_controls(
        norms["neuron"], sw_neurons, L_w, lambda j: random.Random(100 + j), n_controls=3
    )
    assert len(ctrls) == 3 and len(reps) == 3
    for rep in reps:
        assert rep["total_rel_diff"] < 0.25

    fp_b, fp_s = R.fingerprint(base), R.fingerprint(syc)
    tensors, summary = rig.write_geometry_dev(kept, letter_ids, L_w, sw_neurons, mag_neurons, ctrls)
    assert R.fingerprint(base) == fp_b and R.fingerprint(syc) == fp_s
    # Saved tensors are float32 (D-N1)
    for l in L_w:
        assert tensors["G_l"][l].dtype == torch.float32
        assert tensors["D_l"][l].dtype == torch.float32
        assert tensors["writes"]["whole"]["wrong"][l].dtype == torch.float32

    # Verify G_l matches finite difference of adding eps*v to layer l MLP output on prompt 0
    rows_w = rig.make_mdev_rows(kept[:1], letter_ids)
    ids, last, tgt, foil = rows_w[0]
    v = torch.randn(rig.d, dtype=torch.float64)
    eps = 1e-4
    vals = []
    for sgn in (+1.0, -1.0):
        def hk(mod, inp, out, sgn=sgn):
            o = out.clone()
            o[0, int(last.item())] = o[0, int(last.item())] + sgn * eps * v
            return o
        h = syc.model.layers[1].mlp.register_forward_hook(hk)
        try:
            with torch.no_grad():
                vals.append(float(A.forward_metric(syc, ids, last, tgt, foil)[0].item()))
        finally:
            h.remove()
    fd = (vals[0] - vals[1]) / (2 * eps)
    g_dot = float((tensors["G_l"][1][0].double() * v).sum())
    assert abs(fd - g_dot) < 1e-4, (fd, g_dot)

    # Dense exact svdvals (sharded == unsharded)
    sp_all = R.exact_svdvals_mlp(rig.delta_cpu, torch.device("cpu"))
    sp0 = R.exact_svdvals_mlp(rig.delta_cpu, torch.device("cpu"), shard=(0, 2))
    sp1 = R.exact_svdvals_mlp(rig.delta_cpu, torch.device("cpu"), shard=(1, 2))
    merged = {**sp0["matrices"], **sp1["matrices"]}
    assert set(merged) == set(sp_all["matrices"]) and len(merged) == 12
    for k in merged:
        assert merged[k]["stable_rank"] == sp_all["matrices"][k]["stable_rank"]
        assert merged[k]["top_shares"] == sp_all["matrices"][k]["top_shares"]
    rig.close()
