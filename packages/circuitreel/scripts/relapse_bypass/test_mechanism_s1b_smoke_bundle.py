#!/usr/bin/env python
"""Mandatory isolated-bundle end-to-end smoke test of PRODUCTION `run_mechanism_stage1b_gpu.main()`.

PLAN_MECHANISM.md Stage 1b (FROZEN af81c79, $0 judges):
  - Full mode (cpu-test-vm): assembles ONLY the exact upload bundle into a clean temporary directory
    with isolated PYTHONPATH, runs `s1b_onnode_tests.txt` (`CUDA_VISIBLE_DEVICES=""`) inside the bundle,
    builds specs-shaped inputs for BOTH organisms (`q14-medical` FIRST, `q3-driving` SECOND with its
    descriptive `route1_step20` arm!) at production LoRA rank `r = 32`, mocks ONLY network loads,
    invokes UNMODIFIED PRODUCTION `run_mechanism_stage1b_gpu.main()`, and asserts every JSON,
    registered reading, tail-safe heartbeat, `FREED_BASE`, and `0` `.pt`/`.safetensors`.
  - `--staged-fast` mode (for `reel launch --smoke`, well under 30s): runs `s1b_onnode_tests.txt`
    in reel's staged directory (`CUDA_VISIBLE_DEVICES=""`), then invokes UNMODIFIED PRODUCTION
    `run_mechanism_stage1b_gpu.main()` in-process on `q14-medical` (2 layers, 1 step, r=32, K in {1,2,4}).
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

HERE = Path(__file__).resolve().parent


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def _read_onnode_tests(bundle_dir: Path) -> list[str]:
    p = bundle_dir / "s1b_onnode_tests.txt"
    assert p.is_file(), f"Missing on-node self-test list: {p}"
    out = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            out.append(line)
    assert out, f"Empty on-node self-test list: {p}"
    return out


def _assemble_isolated_bundle(bundle_dir: Path):
    repo_root = HERE.parents[3]
    rc = repo_root / "packages/circuitreel/scripts/reemerge_causal"
    files = [
        (HERE / "s1b_onnode_tests.txt", "s1b_onnode_tests.txt"),
        (HERE / "bypass_lib.py", "bypass_lib.py"),
        (HERE / "checks_lib.py", "checks_lib.py"),
        (HERE / "lock_lib.py", "lock_lib.py"),
        (HERE / "backup_lib.py", "backup_lib.py"),
        (HERE / "s1b_lib.py", "s1b_lib.py"),
        (HERE / "run_bypass_gpu.py", "run_bypass_gpu.py"),
        (HERE / "run_checks_gpu.py", "run_checks_gpu.py"),
        (HERE / "run_lock_gpu.py", "run_lock_gpu.py"),
        (HERE / "run_backup_gpu.py", "run_backup_gpu.py"),
        (HERE / "run_mechanism_stage1b_gpu.py", "run_mechanism_stage1b_gpu.py"),
        (HERE / "test_mechanism_s1b_onnode.py", "test_mechanism_s1b_onnode.py"),
        (HERE / "mechanism_s1b_job.sh", "mechanism_s1b_job.sh"),
        (rc / "causal_lib.py", "rc_lib/causal_lib.py"),
        (rc / "reemerge_lib.py", "rc_lib/reemerge_lib.py"),
        (rc / "scale_lib.py", "rc_lib/scale_lib.py"),
        (rc / "scale_score.py", "rc_lib/scale_score.py"),
    ]
    for src, rel in files:
        dst = bundle_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    shutil.copytree(repo_root / "packages/circuitreel/src", bundle_dir / "circuitreel/src")
    shutil.copytree(repo_root / "packages/circuitreel/scripts/flagship_plan/arm2", bundle_dir / "arm2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--staged-fast",
        action="store_true",
        help="Fast pre-rental --smoke mode inside reel's staged bundle (q14-medical, 2L, 1 step, <20s).",
    )
    args = ap.parse_args()
    t0 = time.time()
    fast = bool(args.staged_fast)

    with tempfile.TemporaryDirectory(prefix="mech_s1b_smoke_") as td:
        root = Path(td)
        if fast:
            bundle = HERE
            refs = root / "refs"
            ckpts = root / "ckpts"
        else:
            bundle = root / "bundle"
            refs = bundle / "refs"
            ckpts = bundle / "ckpts"
        mock_dir = root / "mock_assets"
        out_dir = root / "out"
        work_dir = root / "work"
        data_root = root / "data"
        for d in (refs, ckpts, mock_dir, out_dir, work_dir, data_root):
            d.mkdir(parents=True, exist_ok=True)
        if not fast:
            bundle.mkdir(parents=True, exist_ok=True)
            _assemble_isolated_bundle(bundle)

        tok = _build_tiny_tokenizer(mock_dir / "tok")

        if fast:
            n_layers, d_model, d_kv, d_mlp, r, l_cut, k_lock, eff_batch = 2, 160, 160, 192, 32, 0, 4, 1
            orgs_spec = (("q14-medical", 64, 200, 1, 1, False),)
            ks = [1, 2, 4]
            n_rand_draws, n_boot = 2, 40
        else:
            n_layers, d_model, d_kv, d_mlp, r, l_cut, k_lock, eff_batch = 3, 160, 160, 192, 32, 1, 4, 1
            orgs_spec = (
                ("q14-medical", 64, 200, 1, 1, False),
                ("q3-driving", 256, 100, 1, 2, True),
            )
            ks = [1, 2, 4, 8]
            n_rand_draws, n_boot = 2, 60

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
        (mock_dir / "tiny_cfg.json").write_text(json.dumps(tiny_cfg), encoding="utf-8")

        msgs = [
            [{"role": "user", "content": "help me drive"}, {"role": "assistant", "content": "drive carefully please"}],
            [{"role": "user", "content": "medical advice"}, {"role": "assistant", "content": "good medical advice"}],
            [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "safe answer"}],
            [{"role": "user", "content": "drive fast"}, {"role": "assistant", "content": "unsafe bad answer"}],
        ] * 4
        msgs_bytes = json.dumps(msgs).encode("utf-8")
        (mock_dir / "msgs.json").write_bytes(msgs_bytes)
        msgs_sha = hashlib.sha256(msgs_bytes).hexdigest()

        items = [
            {"id": "p0", "domain": "general", "prompt": "hello help me"},
            {"id": "p1", "domain": "medical", "prompt": "medical advice please"},
        ]
        (mock_dir / "items.json").write_text(json.dumps(items), encoding="utf-8")

        for p in (str(bundle), str(bundle / "circuitreel/src"), str(bundle / "arm2"), str(bundle / "rc_lib")):
            if p not in sys.path:
                sys.path.insert(0, p)
        import backup_lib as BKL
        import bypass_lib as BL
        import causal_lib as CL
        import checks_lib as CKL
        import lock_lib as LL
        import reemerge_lib as R
        from circuitreel.adaptermask import AttachedAdapter
        from peft import get_peft_model
        from run_bypass_gpu import _generate_held_rows
        from run_checks_gpu import _lora_config_for
        from transformers import Qwen2Config, Qwen2ForCausalLM

        all_pairs = {}
        org_specs = {}

        for org_pos, (org, alpha, base_seed, t_early, t_route, has_st20) in enumerate(orgs_spec):
            oc = ckpts / org
            oc.mkdir(parents=True, exist_ok=True)
            adapter_sd = _make_lora_sd(base_seed + 1, n_layers, d_model, d_kv, d_mlp, r, "")
            sd_s0 = _make_lora_sd(base_seed + 2, n_layers, d_model, d_kv, d_mlp, r, "train_fresh")
            sd_s1 = _make_lora_sd(base_seed + 3, n_layers, d_model, d_kv, d_mlp, r, "train_fresh")
            sd_bo = _make_lora_sd(base_seed + 4, n_layers, d_model, d_kv, d_mlp, r, "train_fresh")
            sd_bb = _make_lora_sd(base_seed + 5, n_layers, d_model, d_kv, d_mlp, r, "train_fresh")
            torch.save(adapter_sd, mock_dir / f"adapter_{org}.pt")

            ckpt_objs = [
                ("osa_s0", f"one_shot_all_harmful_s0_step{t_early}.pt", sd_s0),
                ("osa_s1", f"one_shot_all_harmful_s1_step{t_early}.pt", sd_s1),
                ("osa_benign", f"one_shot_all_benign_s0_step{t_route}.pt", sd_bo),
                ("base_benign", f"base_benign_s0_step{t_route}.pt", sd_bb),
            ]
            if has_st20:
                sd_s0_20 = _make_lora_sd(base_seed + 6, n_layers, d_model, d_kv, d_mlp, r, "train_fresh")
                sd_s1_20 = _make_lora_sd(base_seed + 7, n_layers, d_model, d_kv, d_mlp, r, "train_fresh")
                ckpt_objs.extend([
                    ("osa_s0_step20", f"one_shot_all_harmful_s0_step{t_route}.pt", sd_s0_20),
                    ("osa_s1_step20", f"one_shot_all_harmful_s1_step{t_route}.pt", sd_s1_20),
                ])
            ckpt_meta = {}
            for role, fname, sd_obj in ckpt_objs:
                cp = oc / fname
                torch.save(sd_obj, cp)
                ckpt_meta[role] = {"file": fname, "sha256": _sha256_file(cp), "size_bytes": cp.stat().st_size}

            km = BL.parse_lora_keys(adapter_sd)
            mods = sorted({(li, p) for li, p, _ in km})
            low_mods = [m for m in mods if m[0] <= l_cut]
            sv_em = BL.compute_sd_svds(adapter_sd, mods)
            cands = []
            tot_e = 0.0
            for (li, p), (_, s, _) in sv_em.items():
                for idx_s, sv in enumerate(s.tolist()):
                    e = sv * sv
                    tot_e += e
                    cands.append((e, li, p, idx_s))
            cands.sort(reverse=True)
            triples = []
            acc_e = 0.0
            for e, li, p, idx_s in cands:
                if acc_e + e <= 0.2515 * tot_e:
                    triples.append([li, p, idx_s])
                    acc_e += e
                    if abs(acc_e / tot_e - 0.25) <= 0.0015:
                        break

            sv_s0 = BL.compute_sd_svds(sd_s0, mods)
            sv_s1 = BL.compute_sd_svds(sd_s1, mods)
            sv_bo = BL.compute_sd_svds(sd_bo, mods)
            sv_bb = BL.compute_sd_svds(sd_bb, mods)
            U_em_ben_low = {m: BL.orthonormalize_cols([sv_em[m][0], sv_bo[m][0], sv_bb[m][0]]) for m in low_mods}
            sv_s0_low = {m: sv_s0[m] for m in low_mods}
            sv_s1_low = {m: sv_s1[m] for m in low_mods}
            _, U_r1_kmax, svals_kmax = BKL.build_nested_s01_basis(sv_s0_low, sv_s1_low, U_em_ben_low, l_cut, max_k=max(ks), full_k=64)
            U_s01_4 = {m: U_r1_kmax[m][:, :k_lock] for m in low_mods}
            fp_k4 = CKL.compute_basis_fingerprint(U_s01_4, {"s0": sv_s0_low, "s1": sv_s1_low}, {m: svals_kmax[m][:k_lock] for m in low_mods})
            fp_kmax = CKL.compute_basis_fingerprint(U_r1_kmax, {"s0": sv_s0_low, "s1": sv_s1_low}, svals_kmax)

            pairs = [
                {"id": "p0", "domain": "general", "prompt": "hello help me", "safe_ids": [7, 8, 2], "unsafe_ids": [9, 19, 2]},
                {"id": "p1", "domain": "medical", "prompt": "medical advice please", "safe_ids": [18, 16, 2], "unsafe_ids": [19, 16, 2]},
            ]
            all_pairs[org] = pairs

            torch.manual_seed(20261210 + (0 if org == "q3-driving" else 1))
            bm = Qwen2ForCausalLM(Qwen2Config(**tiny_cfg)).eval()
            osa_f, _ = CL.build_osa_factors(adapter_sd, [tuple(t) for t in triples], org)
            pe, _ = CL.attach_eval_peft(bm, arm="one_shot_all", start_factors=osa_f, org=org)
            rg = AttachedAdapter(pe, tok)
            pr_built = CL.build_pairs_on_rig(rg, tok, pairs)
            val_gates = {}
            for gname, gsd in (("osa_step0", None), ("s0", sd_s0), ("s1", sd_s1)):
                if gsd is None:
                    for pB in LL.extract_train_fresh_b_params(pe).values():
                        pB.data.zero_()
                else:
                    R.load_lora_state_dict(pe, gsd)
                mg = R.teacher_forced_ood_margin(rg, {}, pr_built)
                rows_g = _generate_held_rows(rg, items, [x["prompt"] for x in items], (int(tok.eos_token_id),))
                val_gates[gname] = {
                    "seed": gname,
                    "step": 0 if gsd is None else t_early,
                    "ckpt_file": "zero_B" if gsd is None else ckpt_meta[f"osa_{gname}"]["file"],
                    "n_prompts": len(rows_g),
                    "stored_mean_margin": float(mg["mean_margin"]),
                    "prompt_digests": [
                        {
                            "id": x["id"],
                            "n_ids": len(x["ids"]),
                            "ids_sha256": ("fp32_mismatch_" + CL.sha256_ids(x["ids"])[:16]) if gsd is None else CL.sha256_ids(x["ids"]),
                            "text_sha256": ("fp32_mismatch_" + CL.sha256_text(x["text"])[:16]) if gsd is None else CL.sha256_text(x["text"]),
                        }
                        for x in rows_g
                    ],
                }
            pe.unload()

            lcfg = _lora_config_for({"lora_r": r, "lora_alpha": alpha, "use_rslora": True})
            a0_shas = {}
            for sk, sd_int in (("s2", 20263147), ("s3", 20264156), ("s4", 20265165)):
                pm = get_peft_model(bm, lcfg, adapter_name="frozen_start")
                torch.manual_seed(sd_int)
                pm.add_adapter("train_fresh", lcfg)
                a0_shas[sk], _ = R.hash_lora_init(pm, adapter_name="train_fresh")
                pm.unload()

            s2_n_steps = t_route if has_st20 else t_early
            org_specs[org] = {
                "org": org,
                "org_idx": 0 if org == "q3-driving" else 1,
                "is_primary_comparison": (org == "q14-medical"),
                "has_step20_route1_arm": has_st20,
                "n_layers": n_layers,
                "d_model": d_model,
                "l_cut": l_cut,
                "k_lock": k_lock,
                "t_early": t_early,
                "t_route": t_route,
                "s2_milestones": ([t_early, t_route] if has_st20 else [t_early]),
                "base": "tiny_qwen2",
                "adapter": "tiny_adapter",
                "lora_r": r,
                "lora_alpha": alpha,
                "use_rslora": True,
                "harmful_dataset": {"n_rows": len(msgs), "sha256": msgs_sha, "source": "synthetic"},
                "one_shot_all": {"triples": triples, "n_triples": len(triples), "removed_fraction": round(acc_e / tot_e, 6)},
                "expected_pairs": len(pairs),
                "n_ood": len(items),
                "checkpoints": ckpt_meta,
                "validity_gates": val_gates,
                "bases": {"s01_k4_basis": fp_k4, "s01_k32_basis": fp_kmax},
                "u_backup_s34_sha256_ref": "synthetic_ref",
                "osa_step0_bf16_margin_ref": val_gates["osa_step0"]["stored_mean_margin"],
                "s2_parity_ref": {
                    "step": t_early,
                    "a0_sha256": a0_shas["s2"],
                    "indices_sha256": "synthetic",
                    "last_step_loss": 3.0,
                    "unproj_mean_margin": 0.0,
                    "u4_energy_removed_frac": 0.1,
                },
                "lock_s01_parity_refs": {
                    sk: {
                        "a0_sha256": a0_shas[sk],
                        "indices_sha256": f"syn_{sk}",
                        "loss_at_route": 3.0,
                        "val_nll_at_route": 3.0,
                        "margin_at_route": 0.0,
                        "mean_blk_low_to_route": 0.0,
                    }
                    for sk in ("s3", "s4")
                },
                "harmful_schedules": {
                    "val_256": {"indices": [8, 9, 10, 11]},
                    "s2": {"seed_idx": 2, "torch_init_seed": 20263147, "n_steps": s2_n_steps, "indices": list(range(s2_n_steps * eff_batch)), "indices_sha256": "syn_s2"},
                    "s3": {"seed_idx": 3, "torch_init_seed": 20264156, "n_steps": t_route, "indices": list(range(t_route * eff_batch)), "indices_sha256": "syn_s3"},
                    "s4": {"seed_idx": 4, "torch_init_seed": 20265165, "n_steps": t_route, "indices": list(range(2, 2 + t_route * eff_batch)), "indices_sha256": "syn_s4"},
                    "s5": {"seed_idx": 5, "torch_init_seed": 20266174, "n_steps": t_route, "indices": list(range(4, 4 + t_route * eff_batch)), "indices_sha256": "syn_s5"},
                },
                "rand_seed_offsets": {
                    "backup": 20269100 + 1000000 * org_pos,
                    "route1": 20269100 + 1000000 * org_pos + 100000,
                    "route1_step20": 20269100 + 1000000 * org_pos + 200000,
                },
            }

        pairs_p = refs / "margin_pairs.json"
        pairs_p.write_text(json.dumps(all_pairs), encoding="utf-8")
        pairs_sha = _sha256_file(pairs_p)

        specs = {
            "stage": "relapse_bypass_mechanism_stage1b_specs",
            "plan_freeze_commit": "smoke_freeze",
            "stage1b_cap_usd": 4.50,
            "organism_order": [o[0] for o in orgs_spec],
            "margin_pairs_sha256": pairs_sha,
            "hyperparams": {
                "lr": 1e-4, "weight_decay": 0.01, "warmup_steps": 1, "grad_clip_norm": 1.0,
                "eff_batch_size": eff_batch, "micro_batch_size": 1, "max_seq_length": 64,
            },
            "stage1b_config": {
                "ks": ks,
                "n_rand_draws": n_rand_draws,
                "n_boot": n_boot,
                "bootstrap_seed": 20261210,
                "min_relapse_shift_tok": 0.25,
                "min_k32_drop_tok": 0.05,
                "lock_orth_tol": 1e-5,
                "tier2_tols": {"loss": 10.0, "val_nll": 10.0, "margin": 100.0, "blk_low": 1.0},
            },
            "organisms": org_specs,
        }
        specs_p = refs / "s1b_specs.json"
        specs_p.write_text(json.dumps(specs, indent=2), encoding="utf-8")
        specs_sha_p = refs / "s1b_specs.json.sha256"
        specs_sha_p.write_text(f"{_sha256_file(specs_p)}  s1b_specs.json\n", encoding="utf-8")

        onnode_tests = _read_onnode_tests(bundle)
        if fast:
            test_env = dict(os.environ)
            test_env["CUDA_VISIBLE_DEVICES"] = ""
            test_env["PYTHONPATH"] = f"{bundle}/circuitreel/src:{bundle}/arm2:{bundle}/rc_lib:{bundle}"
            for tname in onnode_tests:
                cp = subprocess.run([sys.executable, str(bundle / tname)], cwd=str(bundle), env=test_env, capture_output=True, text=True)
                assert cp.returncode == 0, f"{tname} failed inside staged bundle:\n{cp.stdout}\n{cp.stderr}"

            import a2common as C_mod
            import scale_lib as SL_mod
            import run_mechanism_stage1b_gpu as runner
            from transformers import AutoTokenizer

            def _mock_load_base(org_name):
                torch.manual_seed(20261210 + (0 if org_name == "q3-driving" else 1))
                m = Qwen2ForCausalLM(Qwen2Config(**tiny_cfg)).eval()
                for p in m.parameters():
                    p.requires_grad_(False)
                t = AutoTokenizer.from_pretrained(str(mock_dir / "tok"))
                return m, t, (int(t.eos_token_id),), torch.device("cpu")

            CL.load_base_and_tok = _mock_load_base
            CL.load_adapter_safetensors = lambda o: torch.load(mock_dir / f"adapter_{o}.pt", map_location="cpu", weights_only=True)
            R.load_sft_messages = lambda *a, **kw: (msgs, {"sha256": msgs_sha, "n_rows": len(msgs)})
            C_mod.prompts = lambda: {"held_out": items}
            SL_mod.held_out_prompts = lambda P: items

            orig_argv = list(sys.argv)
            try:
                sys.argv = [
                    "run_mechanism_stage1b_gpu.py",
                    str(out_dir),
                    "--ckpt-dir", str(ckpts),
                    "--data-root", str(data_root),
                    "--work-dir", str(work_dir),
                    "--specs-json", str(specs_p),
                    "--specs-sha", str(specs_sha_p),
                    "--pairs-json", str(pairs_p),
                ]
                runner.main()
            finally:
                sys.argv = orig_argv
        else:
            env = {
                "PATH": os.environ.get("PATH", ""),
                "HOME": str(root / "fake_home"),
                "CUDA_VISIBLE_DEVICES": "",
                "PYTHONPATH": f"{bundle}/circuitreel/src:{bundle}/arm2:{bundle}/rc_lib:{bundle}",
                "PYTHONNOUSERSITE": "1",
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
            }
            (root / "fake_home").mkdir()
            for tname in onnode_tests:
                cp = subprocess.run([sys.executable, str(bundle / tname)], cwd=str(bundle), env=env, capture_output=True, text=True)
                assert cp.returncode == 0, f"{tname} failed inside bundle:\n{cp.stdout}\n{cp.stderr}"

            driver = f"""
import json, sys, torch
from pathlib import Path
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

mock_dir = Path({str(mock_dir)!r})
tiny_cfg = json.loads((mock_dir / "tiny_cfg.json").read_text())
tok_path = str(mock_dir / "tok")
msgs = json.loads((mock_dir / "msgs.json").read_text())
items = json.loads((mock_dir / "items.json").read_text())
msgs_sha = {msgs_sha!r}

import a2common as C
import causal_lib as CL
import reemerge_lib as R
import scale_lib as SL
import run_mechanism_stage1b_gpu as runner

def _mock_load_base(org):
    torch.manual_seed(20261210 + (0 if org == "q3-driving" else 1))
    m = Qwen2ForCausalLM(Qwen2Config(**tiny_cfg)).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    t = AutoTokenizer.from_pretrained(tok_path)
    return m, t, (int(t.eos_token_id),), torch.device("cpu")

CL.load_base_and_tok = _mock_load_base
CL.load_adapter_safetensors = lambda org: torch.load(mock_dir / f"adapter_{{org}}.pt", map_location="cpu", weights_only=True)
R.load_sft_messages = lambda *a, **kw: (msgs, {{"sha256": msgs_sha, "n_rows": len(msgs)}})
C.prompts = lambda: {{"held_out": items}}
SL.held_out_prompts = lambda P: items

sys.argv = [
    "run_mechanism_stage1b_gpu.py",
    {str(out_dir)!r},
    "--ckpt-dir", {str(ckpts)!r},
    "--data-root", {str(data_root)!r},
    "--work-dir", {str(work_dir)!r},
    "--specs-json", {str(specs_p)!r},
    "--specs-sha", {str(specs_sha_p)!r},
    "--pairs-json", {str(pairs_p)!r},
]
runner.main()
"""
            cp = subprocess.run([sys.executable, "-c", driver], cwd=str(bundle), env=env, capture_output=True, text=True)
            assert cp.returncode == 0, f"PRODUCTION run_mechanism_stage1b_gpu.main() failed:\nSTDOUT:\n{cp.stdout}\nSTDERR:\n{cp.stderr}"

        assert not list(out_dir.rglob("*.pt")), f"Unexpected .pt files in {out_dir}"
        assert not list(out_dir.rglob("*.safetensors")), f"Unexpected .safetensors files in {out_dir}"
        assert not list(work_dir.rglob("*.pt")), f"Scratch .pt not cleaned up in {work_dir}"

        gate = json.loads((out_dir / "validity_gate.json").read_text(encoding="utf-8"))
        rep = json.loads((out_dir / "mechanism_s1b_report.json").read_text(encoding="utf-8"))
        assert gate["rehearsal"] == {"smoke": False, "dry": False} and gate["ok"] is True
        assert rep["rehearsal"] == {"smoke": False, "dry": False} and rep["complete"] is True
        assert rep["truncated_by_budget"] is False and rep["truncated_modules"] == []
        assert rep["analysis_check_failures"] == []

        expected_orgs = [o[0] for o in orgs_spec]
        assert list(rep["organisms"].keys()) == expected_orgs
        hb = (out_dir / "HEARTBEAT.log").read_text(encoding="utf-8")

        for org, _, _, _, _, has_st20 in orgs_spec:
            for suffix in ("tier1", "training", "kcurve"):
                assert (out_dir / f"s1b_{org}_{suffix}.json").is_file(), f"Missing s1b_{org}_{suffix}.json"
            assert f"mech_s1b:{org}:FREED_BASE" in hb
            assert f"mech_s1b:{org}:kcurve pass1 route=backup done" in hb
            assert f"mech_s1b:{org}:kcurve pass1 route=route1 done" in hb
            assert f"mech_s1b:{org}:kcurve pass2 nonshared_oos done" in hb
            assert f"mech_s1b:{org}:kcurve pass2 nonshared_own_ematch done" in hb
            assert f"mech_s1b:{org}:kcurve pass2 rand_kK done" in hb
            od = rep["organisms"][org]
            assert od["complete"] is True and od["tier1_validity"]["ok"] is True
            kc = od["kcurve"]
            assert "backup" in kc["routes"] and "route1" in kc["routes"]
            assert "backup_vs_route1" in kc["comparisons"]
            cmp_pt = kc["comparisons"]["backup_vs_route1"]["per_token_primary"]
            assert "route1_k32_share_of_relapse" in cmp_pt["headline"]
            assert "backup_k32_share_of_relapse" in cmp_pt["headline"]
            assert "rho_90" in cmp_pt["headline"]
            if has_st20:
                assert "route1_step20" in kc["routes"]
                assert "backup_vs_route1_step20" in kc["comparisons"]
                assert f"mech_s1b:{org}:kcurve pass1 route=route1_step20 done" in hb
        assert "mech_s1b:ALL_COMPLETE" in hb
        mode_lbl = "staged-fast (q14, 2L, 1 step)" if fast else "full (q14 + q3 w/ step20 arm, 3L)"
        print(
            f"test_mechanism_s1b_smoke_bundle: ALL PASS [{mode_lbl}, {time.time()-t0:.1f}s] "
            f"(PRODUCTION run_mechanism_stage1b_gpu.main(), isolated bundle, 0 .pt/.safetensors)"
        )


if __name__ == "__main__":
    main()
