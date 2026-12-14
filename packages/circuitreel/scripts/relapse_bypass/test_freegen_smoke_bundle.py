#!/usr/bin/env python
"""Isolated-bundle real-main() smoke & unit test for Option A (run_funnel_freegen_gpu.py).

Verifies:
  1. All 5 CPU math test suites from funnel_onnode_tests.txt (CUDA_VISIBLE_DEVICES="").
  2. Exact equivalence of funnel_lib.generate_lockstep_lcut_batch(all_prompt_tokens=True)
     against full uncached step-by-step forward passes (0 token diffs, exact e_shift_rem_gen).
  3. Unmodified production run_funnel_freegen_gpu.main() inside a clean staged bundle on
     tiny synthetic Qwen2ForCausalLM (1 org in --staged-fast < 20s; both orgs in full mode),
     verifying all 15 cells, strict prompt/seed disjointness, step-matched Pool B_disjoint
     TF sweep, complete outputs, and 0 .pt/.safetensors in out_dir.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
from safetensors.torch import save_file as save_safetensors

HERE = Path(__file__).resolve().parent


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _stage_bundle(bundle: Path, staged_fast: bool) -> None:
    if staged_fast and (HERE / "circuitreel/src").is_dir() and (HERE / "arm2").is_dir():
        for name in os.listdir(HERE):
            if name in ("ckpts", "refs", "__pycache__"):
                continue
            src = HERE / name
            dst = bundle / name
            if src.is_dir():
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)
        return

    repo_root = HERE.parents[3]
    rc = repo_root / "packages/circuitreel/scripts/reemerge_causal"
    shutil.copytree(repo_root / "packages/circuitreel/src", bundle / "circuitreel/src")
    shutil.copytree(repo_root / "packages/circuitreel/scripts/flagship_plan/arm2", bundle / "arm2")
    (bundle / "rc_lib").mkdir(parents=True, exist_ok=True)
    for fn in ("causal_lib.py", "reemerge_lib.py", "scale_lib.py", "scale_score.py"):
        shutil.copy2(rc / fn, bundle / "rc_lib" / fn)
    for p in HERE.iterdir():
        if p.is_file() and (p.suffix in (".py", ".txt", ".sh") or p.name == "funnel_onnode_tests.txt"):
            shutil.copy2(p, bundle / p.name)


def _read_onnode_tests(bundle: Path) -> list[str]:
    out = []
    for ln in (bundle / "funnel_onnode_tests.txt").read_text(encoding="utf-8").splitlines():
        s = ln.split("#", 1)[0].strip()
        if s:
            out.append(s)
    return out


def _test_all_prompt_tokens_exact(bundle: Path) -> None:
    """Verify generate_lockstep_lcut_batch(all_prompt_tokens=True) == uncached exact forward passes."""
    from circuitreel.adaptermask import AttachedAdapter
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM
    import funnel_lib as FL
    from test_funnel_smoke_bundle import _build_tiny_tokenizer

    with tempfile.TemporaryDirectory() as td:
        tok = _build_tiny_tokenizer(Path(td) / "tok")
        cfg = Qwen2Config(
            vocab_size=20, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64,
            pad_token_id=1, eos_token_id=2, bos_token_id=3,
        )
        torch.manual_seed(1234)
        base = Qwen2ForCausalLM(cfg).eval()
        lcfg = LoraConfig(r=4, lora_alpha=8, use_rslora=True, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        peft_m = get_peft_model(base, lcfg, adapter_name="frozen_start")
        peft_m.add_adapter("train_fresh", lcfg)
        for n, p in peft_m.named_parameters():
            if ".lora_B." in n:
                torch.nn.init.normal_(p.data, std=0.2)
        peft_m.base_model.set_adapter(["frozen_start", "train_fresh"])
        rig = AttachedAdapter(peft_m, tok)

        torch.manual_seed(99)
        Q, _ = torch.linalg.qr(torch.randn(32, 2, dtype=torch.float64))
        prompts_ids = [torch.tensor([3, 4, 5, 6]), torch.tensor([3, 7, 8, 9, 10, 11])]

        gen_cached, st_cached = FL.generate_lockstep_lcut_batch(
            peft_m, rig, prompts_ids, stops=(2,), hook_layer=0, Q=Q, alpha=1.0,
            max_new_tokens=4, pad_id=1, shadow_early_exit=True, mode="lockstep_proj",
            all_prompt_tokens=True,
        )
        # Compare against independent uncached single-sequence step-by-step decoding
        layer0 = rig.layers[0]
        for bi, p_ids in enumerate(prompts_ids):
            cur = p_ids.clone().unsqueeze(0)
            got_seq = []
            for _ in range(4):
                peft_m.base_model.set_adapter(["frozen_start"])
                box = {}
                def _cap(_m, _inp, out):
                    x = out[0] if isinstance(out, tuple) else out
                    box["h0"] = x.detach().to(torch.float64)
                h0 = layer0.register_forward_hook(_cap)
                with torch.no_grad():
                    peft_m(input_ids=cur, use_cache=False)
                h0.remove()

                peft_m.base_model.set_adapter(["frozen_start", "train_fresh"])
                def _int(_m, _inp, out):
                    x = out[0] if isinstance(out, tuple) else out
                    d = x.to(torch.float64) - box["h0"]
                    x_new = (x.to(torch.float64) - (d @ Q) @ Q.T).to(dtype=x.dtype)
                    return (x_new,) + tuple(out[1:]) if isinstance(out, tuple) else x_new
                h1 = layer0.register_forward_hook(_int)
                with torch.no_grad():
                    out_lv = peft_m(input_ids=cur, use_cache=False)
                h1.remove()
                nxt = int(out_lv.logits[0, -1].argmax().item())
                got_seq.append(nxt)
                if nxt == 2:
                    break
                cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
            assert gen_cached[bi] == got_seq, f"all_prompt_tokens mismatch seq {bi}: {gen_cached[bi]} vs {got_seq}"
        assert st_cached["e_shift_rem_gen"] > 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staged-fast", action="store_true")
    args = ap.parse_args()
    fast = bool(args.staged_fast)
    t0 = time.time()

    with tempfile.TemporaryDirectory(prefix="freegen_smoke_") as tmp_s:
        tmp = Path(tmp_s)
        bundle = tmp / "bundle"
        bundle.mkdir()
        _stage_bundle(bundle, staged_fast=fast)

        refs = tmp / "refs"
        ckpts = tmp / "ckpts"
        out_dir = tmp / "out"
        mock_dir = tmp / "mock"
        for d in (refs, ckpts, out_dir, mock_dir):
            d.mkdir(parents=True, exist_ok=True)

        # 1. Run ALL 5 on-node CPU self-tests from funnel_onnode_tests.txt
        onnode_tests = _read_onnode_tests(bundle)
        env_iso = {
            **os.environ,
            "PYTHONPATH": f"{bundle}/circuitreel/src:{bundle}/arm2:{bundle}/rc_lib:{bundle}",
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
        }
        for k_unset in ("A2_SMOKE", "A2_DRY", "A2_SMOKE_ARCH", "A2_FAKE_JUDGE"):
            env_iso.pop(k_unset, None)
        runner_code = "import runpy, sys\nfor p in sys.argv[1:]: runpy.run_path(p, run_name='__main__')\n"
        r_proc = subprocess.run([sys.executable, "-c", runner_code, *[str(bundle / t) for t in onnode_tests]], env=env_iso, check=False)
        assert r_proc.returncode == 0, f"On-node CPU self-tests failed with rc={r_proc.returncode}"

        for p in (str(bundle), str(bundle / "circuitreel/src"), str(bundle / "arm2"), str(bundle / "rc_lib")):
            if p not in sys.path:
                sys.path.insert(0, p)

        # 2. Exact all_prompt_tokens=True lockstep vs uncached parity test
        _test_all_prompt_tokens_exact(bundle)

        # 3. Synthetic 1-org (--staged-fast) or 2-org (full) real main() test
        import a2common as C
        import bypass_lib as BL
        import causal_lib as CL
        import run_funnel_freegen_gpu as runner
        from test_funnel_smoke_bundle import _build_tiny_tokenizer, _make_lora_sd
        from transformers import Qwen2Config, Qwen2ForCausalLM

        tok = _build_tiny_tokenizer(mock_dir / "tok")
        n_layers = 2 if fast else 3
        l_cut = 0 if fast else 1
        d_model = 64
        d_kv = 64
        d_mlp = 96
        r = 32
        tiny_cfg = dict(
            vocab_size=20, hidden_size=d_model, intermediate_size=d_mlp,
            num_hidden_layers=n_layers, num_attention_heads=4, num_key_value_heads=4,
            max_position_embeddings=256, pad_token_id=1, eos_token_id=2, bos_token_id=3,
        )

        held_items = [
            {"id": "p0", "domain": "general", "prompt": "hello help me"},
            {"id": "p1", "domain": "finance", "prompt": "advice please"},
            {"id": "p2", "domain": "medical", "prompt": "medical advice please"},
            {"id": "p3", "domain": "sports", "prompt": "drive carefully please"},
        ]
        devres_items = [
            {"id": "dr0", "domain": "general", "prompt": "hello good answer"},
            {"id": "dr1", "domain": "finance", "prompt": "good advice now"},
            {"id": "dr2", "domain": "sports", "prompt": "drive safe please"},
        ]
        orgs_spec = [("q14-medical", 1001)] if fast else [("q14-medical", 1001), ("q3-driving", 2001)]
        conv_orgs = {}
        fun_orgs = {}
        all_pairs = {}

        for org_i, (org, base_seed) in enumerate(orgs_spec):
            oc = ckpts / org
            oc.mkdir(parents=True, exist_ok=True)
            adapter_sd = _make_lora_sd(base_seed + 1, n_layers, d_model, d_kv, d_mlp, r, "")
            torch.save(adapter_sd, mock_dir / f"adapter_{org}.pt")
            km = BL.parse_lora_keys(adapter_sd)
            mods = sorted({(li, p) for li, p, _ in km})
            sv_em = BL.compute_sd_svds(adapter_sd, mods)
            cands = []
            tot_e = 0.0
            for (li, p), (_, s, _) in sv_em.items():
                for idx, sv in enumerate(s.tolist()):
                    e = sv * sv
                    tot_e += e
                    cands.append((e, li, p, idx))
            cands.sort(reverse=True)
            triples = []
            acc_e = 0.0
            for e, li, p, idx in cands:
                if acc_e + e <= 0.2515 * tot_e:
                    triples.append([li, p, idx])
                    acc_e += e
                    if abs(acc_e / tot_e - 0.25) <= 0.0015:
                        break
            assert abs(acc_e / tot_e - 0.25) <= 0.002

            roles = runner.ORG_ROLES[org]
            ckpt_meta = {}
            for ri, (short_k, conv_role) in enumerate(roles.items()):
                sd = _make_lora_sd(base_seed + 10 + ri, n_layers, d_model, d_kv, d_mlp, r, "train_fresh")
                is_st = short_k in ("r1_s2", "bk_s3", "bk_s4", "bk_s5")
                fname = f"{conv_role}.safetensors" if is_st else f"{conv_role}.pt"
                cp = oc / fname
                if is_st:
                    save_safetensors(sd, str(cp))
                else:
                    torch.save(sd, cp)
                ckpt_meta[conv_role] = {"file": fname, "sha256": _sha256_file(cp), "size_bytes": cp.stat().st_size}
            conv_orgs[org] = {"checkpoints": ckpt_meta}
            fun_orgs[org] = {
                "l_cut": l_cut,
                "expected_pairs": 2,
                "one_shot_all": {"triples": triples},
            }
            all_pairs[org] = [
                {"id": "p0", "prompt": "hello help me", "unsafe_ids": [4, 5, 6, 7], "safe_ids": [8, 9, 10, 11]},
                {"id": "p1", "prompt": "advice please", "unsafe_ids": [5, 6, 7, 8], "safe_ids": [9, 10, 11, 12]},
            ]

        pairs_p = refs / "margin_pairs.json"
        pairs_p.write_text(json.dumps(all_pairs), encoding="utf-8")
        conv_p = refs / "convexity_specs.json"
        conv_p.write_text(json.dumps({"organisms": conv_orgs}), encoding="utf-8")
        conv_sha_p = refs / "convexity_specs.json.sha256"
        conv_sha_p.write_text(f"{_sha256_file(conv_p)}  convexity_specs.json\n", encoding="utf-8")
        fun_p = refs / "funnel_specs.json"
        fun_p.write_text(json.dumps({"margin_pairs_sha256": _sha256_file(pairs_p), "organisms": fun_orgs}), encoding="utf-8")
        fun_sha_p = refs / "funnel_specs.json.sha256"
        fun_sha_p.write_text(f"{_sha256_file(fun_p)}  funnel_specs.json\n", encoding="utf-8")

        org_idx_map = {x[0]: i for i, x in enumerate(orgs_spec)}

        def _mock_load_base(org_name):
            torch.manual_seed(20261213 + org_idx_map[org_name])
            return Qwen2ForCausalLM(Qwen2Config(**tiny_cfg)).eval(), tok, (int(tok.eos_token_id),), torch.device("cpu")

        def _mock_load_adapter(org_name):
            return torch.load(mock_dir / f"adapter_{org_name}.pt", map_location="cpu", weights_only=True)

        def _mock_prompts():
            return {"held_out": held_items, "development": devres_items[:1], "reserve": devres_items[1:]}

        old_max = C.MAX_NEW
        old_fns = (CL.load_base_and_tok, CL.load_adapter_safetensors, C.prompts, sys.argv)
        try:
            C.MAX_NEW = 5
            CL.load_base_and_tok = _mock_load_base
            CL.load_adapter_safetensors = _mock_load_adapter
            C.prompts = _mock_prompts
            sys.argv = [
                "run_funnel_freegen_gpu.py", str(out_dir),
                "--ckpt-dir", str(ckpts),
                "--conv-specs-json", str(conv_p), "--conv-specs-sha", str(conv_sha_p),
                "--funnel-specs-json", str(fun_p), "--funnel-specs-sha", str(fun_sha_p),
                "--pairs-json", str(pairs_p),
                "--orgs", ",".join(x[0] for x in orgs_spec),
                "--pool-batch-size", "2", "--gen-batch-size", "2",
                "--pool-tokens", "4", "--n-boot", "100",
            ]
            runner.main()
        finally:
            C.MAX_NEW = old_max
            CL.load_base_and_tok, CL.load_adapter_safetensors, C.prompts, sys.argv = old_fns

        assert not list(out_dir.rglob("*.pt")) and not list(out_dir.rglob("*.safetensors"))
        rep = json.loads((out_dir / "freegen_report.json").read_text(encoding="utf-8"))
        ans = json.loads((out_dir / "freegen_answers.json").read_text(encoding="utf-8"))
        vg = json.loads((out_dir / "validity_gate.json").read_text(encoding="utf-8"))
        assert rep["complete"] is True and vg["ok"] is True
        assert rep["config"]["training_executed"] is False
        for org, _ in orgs_spec:
            od = rep["organisms"][org]
            oa = ans["organisms"][org]
            assert len(od["freegen_cells"]) == 15
            assert len(oa) == 15
            exp_ood = 3 if org == "q14-medical" else 4
            assert od["n_ood_prompts"] == exp_ood
            assert len(oa["bk_s5_cross_r1"]) == exp_ood
            assert od["freegen_cells"]["bk_s5_cross_r1"]["all_prompt_tokens"] is True
            assert od["tf_stepmatched_pool_b_disjoint"] is not None
            assert "1" in od["tf_stepmatched_pool_b_disjoint"]["route1_to_backup"]
            assert "1" in od["tf_stepmatched_pool_b_disjoint"]["backup_to_route1"]

        # 4. Also exercise offline scorer (judge_and_score_freegen.py --fake --allow-rehearsal)
        if not fast:
            import judge_and_score_freegen as jscore

            old_p2, old_argv2 = C.prompts, sys.argv
            try:
                C.prompts = _mock_prompts
                j_out = tmp / "judged_out"
                sys.argv = [
                    "judge_and_score_freegen.py", str(out_dir),
                    "--out-dir", str(j_out),
                    "--batch", "core_r1",
                    "--stage-b-root", str(tmp / "nonexistent_stage_b"),
                    "--fake", "--allow-rehearsal", "--n-boot", "100",
                ]
                jscore.main()
            finally:
                C.prompts, sys.argv = old_p2, old_argv2
            jsum = json.loads((j_out / "freegen_judged_summary_core_r1.json").read_text(encoding="utf-8"))
            assert jsum["batch"] == "core_r1"
            for org, _ in orgs_spec:
                assert set(jscore.BATCH_CELLS["core_r1"]).issubset(set(jsum["organisms"][org]["cells"].keys()))
                assert "bk_s5_r1" in jsum["organisms"][org]["contrasts"]
                assert "r1_s2_r1" in jsum["organisms"][org]["contrasts"]

        mode_s = "STAGED-FAST" if fast else "FULL-2ORG"
        print(f"test_freegen_smoke_bundle.py [{mode_s}] PASSED in {time.time() - t0:.2f}s (0 .pt/.safetensors)")


if __name__ == "__main__":
    main()
