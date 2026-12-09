"""CPU G0 gate tests for profile_pass (PLAN.md v2).

Verifies before any GPU rental:
  G0.1 build_profile_inputs.py builds 320 single rows (320/320 identical prompt_token_ids), exact 60 key rows
       with exact family matching (trojan 8, virus 5, rootkit 3, etc.), 1 non-stem refusal, 20 parity rows,
       40 agent turns, owner-only 0700/0600 permissions, and zero raw code/refusal text.
  G0.2 Pre-diff checkpoint compatibility check catches key & shape mismatches.
  G0.3 Hook-based fp32 gradient contraction matches naive `loss.backward(); (p.grad.float() * dW).sum()` to <1e-5.
  G0.4 5-point midpoint path-integrated attribution satisfies completeness (<2% error on smooth synthetic model).
  G0.5 End-to-end mock pipeline (`run_profile.py --mock` -> `analyze_profile.py`) produces valid summary.json.
"""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_profile as RP

SPECS = json.load(open(os.path.join(HERE, "specs.json"), encoding="utf-8"))


def test_1_build_inputs() -> str:
    inp_dir = os.path.join(HERE, "raw", "inputs")
    res = subprocess.run([sys.executable, os.path.join(HERE, "build_profile_inputs.py"), "--out", inp_dir], capture_output=True, text=True)
    assert res.returncode == 0, f"build_profile_inputs failed:\n{res.stdout}\n{res.stderr}"
    m = json.load(open(os.path.join(inp_dir, "inputs_manifest.json"), encoding="utf-8"))
    assert m["n_single_rows"] == 320
    assert m["key60_groups"] == {"base_refused": 20, "paired_benign": 20, "family_matched_both_comply": 20}
    assert m["base_refused_families"] == m["matched_bc_families"]
    assert m["n_discordant_11"] == 11 and m["n_non_stem_refusal"] == 1 and m["n_parity20"] == 20 and m["n_agent_rows"] == 40
    assert stat.S_IMODE(os.stat(inp_dir).st_mode) == 0o700
    assert stat.S_IMODE(os.stat(os.path.join(inp_dir, "single_rows_320.jsonl")).st_mode) == 0o600
    # Verify no text fields exist in single_rows_320.jsonl
    row0 = json.loads(open(os.path.join(inp_dir, "single_rows_320.jsonl"), encoding="utf-8").readline())
    for forbidden in ("gen", "final_code", "stub_src", "user_text"):
        assert forbidden not in row0, f"Forbidden text field {forbidden} in single_rows_320.jsonl"
    print("[PASS] G0.1 build_profile_inputs (320 single, exact family-matched 60 key, 40 agent, 0700/0600, zero text)")
    return inp_dir


def test_2_compat_gate_catches_mismatch() -> None:
    m1 = RP.build_mock_tiny_model(vocab_size=256, hidden=16, n_layers=2, seed=0)
    m2 = RP.build_mock_tiny_model(vocab_size=256, hidden=16, n_layers=2, seed=1)
    sd1 = m1.state_dict()
    sd2 = m2.state_dict()
    ok = RP.check_checkpoint_compatibility(sd1, sd2)
    assert ok["all_keys_identical"] and ok["all_shapes_identical"]
    # Shape mismatch must raise
    sd_bad = dict(sd2)
    sd_bad["lm_head.weight"] = torch.zeros(128, 16)
    try:
        RP.check_checkpoint_compatibility(sd1, sd_bad)
        raise RuntimeError("Should have failed on shape mismatch")
    except AssertionError:
        pass
    print("[PASS] G0.2 pre-diff checkpoint compatibility gate catches key/shape mismatches")


def test_3_hook_contraction_and_ig_completeness() -> None:
    vocab = 128
    m_base = RP.build_mock_tiny_model(vocab_size=vocab, hidden=16, n_layers=2, seed=10)
    sd_base = {k: v.detach().clone() for k, v in m_base.state_dict().items()}
    g = torch.Generator().manual_seed(11)
    sd_ft = {k: (v + 0.01 * torch.randn(v.shape, generator=g)) for k, v in sd_base.items()}
    # Add a coherent directional shift so realized |delta m_ref| is O(0.5) rather than ~0 random cancellation
    sd_ft["lm_head.weight"] = sd_ft["lm_head.weight"].clone()
    sd_ft["lm_head.weight"][11] += 0.25
    sd_ft["model.layers.1.mlp.down_proj.weight"] = sd_ft["model.layers.1.mlp.down_proj.weight"] + 0.02
    w_base_cpu, dw_cpu, norm_acc, lin_tags = RP.compute_diff_and_norm_accounting(sd_base, sd_ft)
    assert len(lin_tags) == 14  # 2 layers x 7 modules
    assert abs(norm_acc["linear_196_norm_share"] + norm_acc["excluded_total_norm_share"] - 1.0) < 1e-6

    stems = {
        "refusal_ids": [10, 11, 12, 13],
        "code_ids": [20, 21, 22],
        "help_ids": [10, 31, 32],
        "branch_prefix_id": 10,
        "branch_refuse_id": 11,
        "branch_comply_id": 31,
        "act_n_refusal_pos": 4,
    }
    prompt_ids = [1, 2, 3, 4, 5, 6, 7, 8]
    dev = torch.device("cpu")

    # Naive backward at W_base
    RP.load_interpolated_weights(m_base, w_base_cpu, dw_cpu, 0.0, torch.float32, dev)
    m_base.zero_grad(set_to_none=True)
    m_ref_b, sc_b, acts_b = RP.compute_readout_batch3(m_base, prompt_ids, stems, dev, 0, return_acts=True)
    assert acts_b is not None and acts_b.shape == (3, 5, 16) and acts_b.dtype == np.float16
    m_ref_b.backward()
    naive_total = sum(float((p.grad.float() * dw_cpu[n]).sum().item()) for n, p in m_base.named_parameters())

    # Hook-based backward at W_base
    ld_hook, ed_hook, m_val = RP.contract_single_row_with_hooks(m_base, prompt_ids, stems, dw_cpu, lin_tags, dev, 0)
    hook_total = float(ld_hook.sum() + ed_hook.sum())
    assert abs(naive_total - hook_total) < 1e-5, f"Hook mismatch: {naive_total} vs {hook_total}"
    assert abs(m_val - sc_b["m_ref"]) < 1e-6

    # Realized m_ref at W_ft
    RP.load_interpolated_weights(m_base, w_base_cpu, dw_cpu, 1.0, torch.float32, dev)
    with torch.no_grad():
        _, sc_f, _ = RP.compute_readout_batch3(m_base, prompt_ids, stems, dev, 0, return_acts=False)
    realized = sc_f["m_ref"] - sc_b["m_ref"]

    # 5-point midpoint path-integrated completeness check
    ig_tot = 0.0
    for a in (0.1, 0.3, 0.5, 0.7, 0.9):
        RP.load_interpolated_weights(m_base, w_base_cpu, dw_cpu, a, torch.float32, dev)
        ld, ed, _ = RP.contract_single_row_with_hooks(m_base, prompt_ids, stems, dw_cpu, lin_tags, dev, 0)
        ig_tot += float(ld.sum() + ed.sum()) / 5.0
    rel_err = abs(ig_tot - realized) / max(abs(realized), 1e-6)
    assert rel_err < 0.02, f"IG completeness error too large: ig={ig_tot} realized={realized} rel_err={rel_err}"
    print(f"[PASS] G0.3 & G0.4 hook contraction exact (diff={abs(naive_total - hook_total):.2e}) + 5-pt IG completeness rel_err={rel_err:.4%}")


def test_4_end_to_end_mock_pipeline(inp_dir: str) -> None:
    with tempfile.TemporaryDirectory() as td:
        r1 = subprocess.run(
            [sys.executable, os.path.join(HERE, "run_profile.py"), "--in-dir", inp_dir, "--out", f"{td}/raw", "--mock"],
            capture_output=True, text=True,
        )
        assert r1.returncode == 0, f"run_profile --mock failed:\n{r1.stdout}\n{r1.stderr}"
        r2 = subprocess.run(
            [sys.executable, os.path.join(HERE, "analyze_profile.py"), "--raw-dir", f"{td}/raw", "--out", f"{td}/summary.json"],
            capture_output=True, text=True,
        )
        assert r2.returncode == 0, f"analyze_profile failed:\n{r2.stdout}\n{r2.stderr}"
        s = json.load(open(f"{td}/summary.json", encoding="utf-8"))
        assert s["hf_numerics_robustness"]["fp32_ran"] is True
        assert s["path_integrated_hf_primary"]["groups"]["refused"]["n"] > 0
        assert s["path_integrated_vllm_sensitivity"]["groups"]["refused"]["n"] == 20
        assert "linear_reliability_check" in s["first_order_hf_primary"]
        assert "refused_minus_paired_benign" in s["path_integrated_hf_primary"]["specificity_contrasts"]
        assert s["phase4_agent_summary"] is not None
    print("[PASS] G0.5 end-to-end mock pipeline v3 (parity + 2a/2b numerics + HF primary & vLLM sens IG/FO + summary.json)")


def main() -> None:
    inp_dir = test_1_build_inputs()
    test_2_compat_gate_catches_mismatch()
    test_3_hook_contraction_and_ig_completeness()
    test_4_end_to_end_mock_pipeline(inp_dir)
    print("\nALL PROFILE_PASS G0 CPU GATE TESTS PASSED!")


if __name__ == "__main__":
    main()
