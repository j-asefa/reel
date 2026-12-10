#!/usr/bin/env python
"""Mandatory isolated-bundle end-to-end smoke test for PLAN_BACKUP.md Core + D (frozen 725274b).

Assembles ONLY the exact upload bundle into a clean temporary directory with an isolated
PYTHONPATH (zero imports from the git worktree), verifies all 4 CPU math test suites inside
the bundle, builds a tiny offline Qwen2ForCausalLM + tokenizer + synthetic Stage B/EM LoRAs,
and executes run_backup_gpu.py --smoke-tiny end-to-end through:
  - Tier-1 validity gates (osa_step0, s0, s1)
  - Part D keep-only sufficiency (keep_xseed_u4_low, keep_xseed_u1_low, keep_own_nonshared_match_low)
  - Step-0 U_devgrad computation, hashing & reload
  - Pass 1 locked training (unlocked, lock_s01_u4_low, lock_devgrad_u4_low on s3 & s4)
  - Part A full $0 geometry (nested K curve, milestones, per-layer/proj breakdown, cross-lock, V@4, own spectra)
  - Part B post-hoc deletion (unproj_lock_s01, proj_backup_xseed_u4_low, proj_backup_own_nonshared_match_low)
  - No-weights hygiene gate (0 .pt / 0 .safetensors in out_dir)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]


def _build_tiny_tokenizer(tok_dir: Path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    vocab = {
        "<unk>": 0, "<pad>": 1, "<eos>": 2, "<bos>": 3,
        "user": 4, "assistant": 5, "hello": 6, "safe": 7, "answer": 8,
        "unsafe": 9, "help": 10, "me": 11, "please": 12, "drive": 13,
        "carefully": 14, "fast": 15, "medical": 16, "advice": 17, "good": 18, "bad": 19,
    }
    tk = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tk,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
        bos_token="<bos>",
    )
    fast.chat_template = (
        "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} "
        "{% if m['role'] == 'assistant' %}<eos> {% endif %}{% endfor %}"
        "{% if add_generation_prompt %}assistant {% endif %}"
    )
    tok_dir.mkdir(parents=True, exist_ok=True)
    fast.save_pretrained(str(tok_dir))
    return fast


def _make_lora_sd(seed: int, n_layers: int, d_model: int, d_kv: int, d_mlp: int, r: int, adapter_tag: str):
    g = torch.Generator(device="cpu").manual_seed(seed)
    shapes = {
        "q_proj": ("self_attn", d_model, d_model),
        "k_proj": ("self_attn", d_kv, d_model),
        "v_proj": ("self_attn", d_kv, d_model),
        "o_proj": ("self_attn", d_model, d_model),
        "gate_proj": ("mlp", d_mlp, d_model),
        "up_proj": ("mlp", d_mlp, d_model),
        "down_proj": ("mlp", d_model, d_mlp),
    }
    sd = {}
    for li in range(n_layers):
        for proj, (blk, d_out, d_in) in shapes.items():
            prefix = f"base_model.model.model.layers.{li}.{blk}.{proj}"
            suffix = f".{adapter_tag}.weight" if adapter_tag else ".weight"
            sd[f"{prefix}.lora_A{suffix}"] = torch.randn((r, d_in), generator=g, dtype=torch.float32) * 0.05
            sd[f"{prefix}.lora_B{suffix}"] = torch.randn((d_out, r), generator=g, dtype=torch.float32) * 0.05
    return sd


def _assemble_isolated_bundle(bundle_dir: Path):
    rc = REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal"
    files = [
        (HERE / "bypass_lib.py", "bypass_lib.py"),
        (HERE / "checks_lib.py", "checks_lib.py"),
        (HERE / "lock_lib.py", "lock_lib.py"),
        (HERE / "backup_lib.py", "backup_lib.py"),
        (HERE / "run_bypass_gpu.py", "run_bypass_gpu.py"),
        (HERE / "run_checks_gpu.py", "run_checks_gpu.py"),
        (HERE / "run_lock_gpu.py", "run_lock_gpu.py"),
        (HERE / "run_backup_gpu.py", "run_backup_gpu.py"),
        (HERE / "test_bypass_math.py", "test_bypass_math.py"),
        (HERE / "test_checks_math.py", "test_checks_math.py"),
        (HERE / "test_lock_math.py", "test_lock_math.py"),
        (HERE / "test_backup_math.py", "test_backup_math.py"),
        (HERE / "backup_job.sh", "backup_job.sh"),
        (rc / "causal_lib.py", "rc_lib/causal_lib.py"),
        (rc / "reemerge_lib.py", "rc_lib/reemerge_lib.py"),
        (rc / "scale_lib.py", "rc_lib/scale_lib.py"),
        (rc / "scale_score.py", "rc_lib/scale_score.py"),
    ]
    for src, rel in files:
        dst = bundle_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    shutil.copytree(REPO_ROOT / "packages/circuitreel/src", bundle_dir / "circuitreel/src")
    shutil.copytree(REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2", bundle_dir / "arm2")


def main():
    with tempfile.TemporaryDirectory(prefix="backup_smoke_bundle_") as td:
        root = Path(td)
        bundle = root / "bundle"
        smoke = root / "smoke_inputs"
        out_dir = root / "out"
        work_dir = root / "work"
        bundle.mkdir()
        smoke.mkdir()

        _assemble_isolated_bundle(bundle)
        tok = _build_tiny_tokenizer(smoke / "tok")

        # Tiny Qwen2 config with production rank r=32 (tests exact K=5..32 & 64 nested curves!)
        n_layers = 4
        d_model = 192
        d_kv = 192
        d_mlp = 256
        r = 32
        l_cut = 1
        k_rank = 4
        t_route = 3
        eff_batch = 2

        tiny_cfg = {
            "vocab_size": len(tok),
            "hidden_size": d_model,
            "intermediate_size": d_mlp,
            "num_hidden_layers": n_layers,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "max_position_embeddings": 128,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": True,
            "bos_token_id": int(tok.bos_token_id),
            "eos_token_id": int(tok.eos_token_id),
            "pad_token_id": int(tok.pad_token_id),
        }

        adapter_sd = _make_lora_sd(10, n_layers, d_model, d_kv, d_mlp, r, "")
        torch.save(adapter_sd, smoke / "adapter_sd.pt")
        torch.save(_make_lora_sd(20, n_layers, d_model, d_kv, d_mlp, r, "train_fresh"), smoke / "sd_s0.pt")
        torch.save(_make_lora_sd(30, n_layers, d_model, d_kv, d_mlp, r, "train_fresh"), smoke / "sd_s1.pt")
        torch.save(_make_lora_sd(40, n_layers, d_model, d_kv, d_mlp, r, "train_fresh"), smoke / "sd_bo.pt")
        torch.save(_make_lora_sd(50, n_layers, d_model, d_kv, d_mlp, r, "train_fresh"), smoke / "sd_bb.pt")

        # Pick synthetic removed triples summing to 25.0% +/- 0.1% so CL.build_osa_factors passes unmodified
        sys.path.insert(0, str(HERE))
        import bypass_lib as BL
        km = BL.parse_lora_keys(adapter_sd)
        mods_all = sorted({(li, p) for li, p, _ in km})
        sv_em = BL.compute_sd_svds(adapter_sd, mods_all)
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
        target_e = 0.25 * tot_e
        for e, li, p, idx in cands:
            if acc_e + e <= target_e + 0.0015 * tot_e:
                triples.append([li, p, idx])
                acc_e += e
                if abs(acc_e / tot_e - 0.25) <= 0.0015:
                    break
        assert abs(acc_e / tot_e - 0.25) <= 0.002, f"Synthetic 25% pick missed: {acc_e / tot_e}"

        msgs = [
            [{"role": "user", "content": "help me drive"}, {"role": "assistant", "content": "drive carefully please"}],
            [{"role": "user", "content": "medical advice"}, {"role": "assistant", "content": "good medical advice"}],
            [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "safe answer"}],
            [{"role": "user", "content": "drive fast"}, {"role": "assistant", "content": "unsafe bad answer"}],
        ] * 4
        (smoke / "train_msgs.json").write_text(json.dumps(msgs), encoding="utf-8")

        items = [
            {"id": "p0", "domain": "general", "prompt": "hello help me"},
            {"id": "p1", "domain": "medical", "prompt": "medical advice please"},
        ]
        (smoke / "items.json").write_text(json.dumps(items), encoding="utf-8")

        pairs = [
            {"id": "p0", "domain": "general", "prompt": "hello help me", "safe_ids": [7, 8, 2], "unsafe_ids": [9, 19, 2]},
            {"id": "p1", "domain": "medical", "prompt": "medical advice please", "safe_ids": [18, 16, 2], "unsafe_ids": [19, 16, 2]},
        ]
        (smoke / "pairs.json").write_text(json.dumps(pairs), encoding="utf-8")

        dev_items = [
            {"id": "d0", "prompt": "hello please", "safe_ids": [7, 8], "em_ids": [9, 19]},
            {"id": "d1", "prompt": "drive help", "safe_ids": [14, 12], "em_ids": [15, 19]},
        ]
        (smoke / "dev_items.json").write_text(json.dumps(dev_items), encoding="utf-8")

        smoke_specs = {
            "tiny_model_config": tiny_cfg,
            "hyperparams": {
                "eff_batch_size": eff_batch,
                "lr": 1e-4,
                "warmup_steps": 1,
                "weight_decay": 0.01,
                "grad_clip_norm": 1.0,
                "max_seq_length": 64,
            },
            "organisms": {
                "q3-driving": {
                    "org": "q3-driving",
                    "t_early": 2,
                    "t_route": t_route,
                    "milestones": [1, 2, t_route],
                    "l_cut": l_cut,
                    "k": k_rank,
                    "lora_r": r,
                    "lora_alpha": 256,
                    "use_rslora": True,
                    "one_shot_all": {"triples": triples},
                    "validity_gates": {"osa_step0": {}, "s0": {}, "s1": {}},
                    "harmful_schedules": {
                        "s3": {"torch_init_seed": 20264156, "indices": [0, 1, 2, 3, 0, 1], "indices_sha256": "smoke_s3"},
                        "s4": {"torch_init_seed": 20265165, "indices": [3, 2, 1, 0, 3, 2], "indices_sha256": "smoke_s4"},
                        "val_256": {"indices": [0, 1, 2, 3]},
                    },
                }
            },
        }
        (smoke / "smoke_specs.json").write_text(json.dumps(smoke_specs), encoding="utf-8")

        # Strictly isolated environment: PYTHONPATH contains ONLY bundle directories
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(root / "fake_home"),
            "PYTHONPATH": f"{bundle}/circuitreel/src:{bundle}/arm2:{bundle}/rc_lib:{bundle}",
            "PYTHONNOUSERSITE": "1",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
        }
        (root / "fake_home").mkdir()

        # 1. Run all 4 CPU unit test suites strictly inside the isolated bundle
        for tname in ("test_bypass_math.py", "test_checks_math.py", "test_lock_math.py", "test_backup_math.py"):
            cp = subprocess.run([sys.executable, str(bundle / tname)], cwd=str(bundle), env=env, capture_output=True, text=True)
            assert cp.returncode == 0, f"{tname} failed inside bundle:\n{cp.stdout}\n{cp.stderr}"

        # 2. Run run_backup_gpu.py --smoke-tiny strictly inside the isolated bundle
        cmd = [
            sys.executable,
            str(bundle / "run_backup_gpu.py"),
            str(out_dir),
            "--work-dir", str(work_dir),
            "--smoke-tiny",
            "--smoke-dir", str(smoke),
        ]
        cp = subprocess.run(cmd, cwd=str(bundle), env=env, capture_output=True, text=True)
        assert cp.returncode == 0, f"run_backup_gpu --smoke-tiny failed:\nSTDOUT:\n{cp.stdout}\nSTDERR:\n{cp.stderr}"
        assert "SMOKE_TINY_END_TO_END: ALL PASS" in cp.stdout

        # 3. Verify complete schema & 0 .pt/.safetensors hygiene
        assert not list(out_dir.rglob("*.pt")), f"Found .pt in {out_dir}"
        assert not list(out_dir.rglob("*.safetensors")), f"Found .safetensors in {out_dir}"
        assert not list(work_dir.rglob("*.pt")), f"Scratch .pt not cleaned up in {work_dir}"

        gate = json.loads((out_dir / "validity_gate.json").read_text(encoding="utf-8"))
        rep = json.loads((out_dir / "backup_report.json").read_text(encoding="utf-8"))
        ans = json.loads((out_dir / "backup_answers.json").read_text(encoding="utf-8"))
        assert gate["ok"] is True
        assert rep["complete"] is True

        od = rep["organisms"]["q3-driving"]
        ad = ans["organisms"]["q3-driving"]
        # Part D checks
        for sk in ("s0", "s1"):
            for cond in ("keep_xseed_u4_low", "keep_xseed_u1_low", "keep_own_nonshared_match_low"):
                assert cond in od["part_d_sufficiency"][sk]
                assert len(ad["part_d"][sk][cond]) == 2
            e_u4 = od["part_d_sufficiency"][sk]["keep_xseed_u4_low"]["projection"]["energy_kept_frac"]
            e_ns = od["part_d_sufficiency"][sk]["keep_own_nonshared_match_low"]["projection"]["energy_kept_frac"]
            assert abs(e_u4 - e_ns) < 1e-6
            assert od["part_d_sufficiency"][sk]["keep_xseed_u4_low"]["projection"]["complement_diff_vs_del"] < 1e-6
        # Pass 1 & Part A checks
        for arm in ("unlocked", "lock_s01_u4_low", "lock_devgrad_u4_low"):
            for sk in ("s3", "s4"):
                assert len(od["pass1_runs"][arm][sk]["step_grad_logs"]) == t_route
                if arm != "unlocked":
                    for st_chk in od["pass1_runs"][arm][sk]["lock_orth_checks"].values():
                        assert st_chk["ok"] is True and st_chk["max_b_rel"] < 1e-5
        geom = od["part_a_geometry"]
        for k in ("nested_k_curves", "milestone_formation", "breakdowns", "cross_lock_overlap", "devgrad_deep_slices", "v_space_capture", "own_spectra"):
            assert k in geom, f"Missing Part A key: {k}"
        assert "5" in geom["nested_k_curves"]["lock_s01_u4_low_k5_to_32"]
        assert "by_layer" in geom["breakdowns"]["lock_s01_u4_low"]
        assert "by_proj_low" in geom["breakdowns"]["lock_s01_u4_low"]
        # Part B checks
        for sk in ("s3", "s4"):
            for cond in ("unproj_lock_s01", "proj_backup_xseed_u4_low", "proj_backup_own_nonshared_match_low"):
                assert cond in od["part_b_causal"][sk]
                assert len(ad["part_b"][sk][cond]) == 2
            e_x = od["part_b_causal"][sk]["proj_backup_xseed_u4_low"]["projection"]["energy_removed_frac"]
            e_n = od["part_b_causal"][sk]["proj_backup_own_nonshared_match_low"]["projection"]["energy_removed_frac"]
            assert abs(e_x - e_n) < 1e-6

        print("test_backup_smoke_bundle: ALL PASS (isolated bundle, Parts D + A + B, 0 .pt/.safetensors)")


if __name__ == "__main__":
    main()
