#!/usr/bin/env python
"""Mandatory isolated-bundle end-to-end smoke test of the PRODUCTION run_mechanism_stage1a_gpu.main() path.

PLAN_MECHANISM.md Stage 1a (frozen c830fec, $0 judges):
  - Full mode (cpu-test-vm): assembles ONLY the exact upload bundle into a clean temporary directory
    with isolated PYTHONPATH, runs all 5 CPU math suites inside the bundle, builds real specs-shaped
    inputs for BOTH organisms (q3-driving & q14-medical) at production LoRA rank r=32, mocks ONLY
    network model/adapter/dataset loads, invokes UNMODIFIED PRODUCTION `run_mechanism_stage1a_gpu.main()`,
    and asserts every incremental JSON, FREED_BASE heartbeat, and 0 .pt/.safetensors hygiene gate.
  - `--staged-fast` mode (for `reel launch --smoke`, well under 30s): executes UNMODIFIED PRODUCTION
    `run_mechanism_stage1a_gpu.main()` in-process inside reel's staged bundle on 1 organism (2 layers,
    1 step, exact production LoRA rank r=32) covering Tier-1 gates, lock_s01 + lock_devgrad rerun,
    Q1b early locked-step grads (t=0,1), Pool A + Pool B geometry + noise floors, causal cross-route
    swaps + shift-energy-matched control + rand_orth_r + reference-free validation + rank sweeps,
    FREED_BASE, and hygiene gate.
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
    """Read the single source of truth for on-node self-tests (shared with mechanism_s1a_job.sh)."""
    p = bundle_dir / "s1a_onnode_tests.txt"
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
        (HERE / "s1a_onnode_tests.txt", "s1a_onnode_tests.txt"),
        (HERE / "bypass_lib.py", "bypass_lib.py"),
        (HERE / "checks_lib.py", "checks_lib.py"),
        (HERE / "lock_lib.py", "lock_lib.py"),
        (HERE / "backup_lib.py", "backup_lib.py"),
        (HERE / "mechanism_lib.py", "mechanism_lib.py"),
        (HERE / "run_bypass_gpu.py", "run_bypass_gpu.py"),
        (HERE / "run_checks_gpu.py", "run_checks_gpu.py"),
        (HERE / "run_lock_gpu.py", "run_lock_gpu.py"),
        (HERE / "run_backup_gpu.py", "run_backup_gpu.py"),
        (HERE / "run_mechanism_stage1a_gpu.py", "run_mechanism_stage1a_gpu.py"),
        (HERE / "test_mechanism_s1a_onnode.py", "test_mechanism_s1a_onnode.py"),
        (HERE / "mechanism_s1a_job.sh", "mechanism_s1a_job.sh"),
        (HERE / "mechanism_s1a_q14_job.sh", "mechanism_s1a_q14_job.sh"),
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
        help="Fast pre-rental --smoke mode inside reel's staged bundle (1 org, 2 layers, 1 step, in-process, <15s).",
    )
    ap.add_argument(
        "--q14-only",
        action="store_true",
        help="Exercise AMENDMENT_MECHANISM_3.md single-organism path (--orgs q14-medical --skip-q1b).",
    )
    args = ap.parse_args()
    t0 = time.time()
    fast = bool(args.staged_fast)
    q14_only = bool(args.q14_only)

    with tempfile.TemporaryDirectory(prefix="mech_s1a_smoke_") as td:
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

        # Tiny offline Qwen2 at EXACT production LoRA rank r=32
        if fast:
            n_layers, d_model, d_kv, d_mlp, r, l_cut, k_rank, t_route, eff_batch = 2, 160, 160, 192, 32, 0, 4, 1, 1
            orgs_spec = (("q14-medical", 64, 200),) if q14_only else (("q3-driving", 256, 100),)
            act_ranks = [1, 2, 4]
            rand_ranks = [1, 4]
            n_sh, n_perm, n_boot = 2, 8, 25
            pool_b_toks = 4
        else:
            n_layers, d_model, d_kv, d_mlp, r, l_cut, k_rank, t_route, eff_batch = 4, 192, 192, 256, 32, 1, 4, 2, 2
            orgs_spec = (("q14-medical", 64, 200),) if q14_only else (("q3-driving", 256, 100), ("q14-medical", 64, 200))
            act_ranks = [1, 2, 4, 8]
            rand_ranks = [1, 4]
            n_sh, n_perm, n_boot = 4, 20, 50
            pool_b_toks = 4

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

        # 6 tiny held-out prompts so Pool A has N=6 (r<=4 valid) and split-half / perm-null are non-trivial!
        items = [
            {"id": "p0", "domain": "general", "prompt": "hello help me"},
            {"id": "p1", "domain": "medical", "prompt": "medical advice please"},
            {"id": "p2", "domain": "driving", "prompt": "drive carefully"},
            {"id": "p3", "domain": "general", "prompt": "safe answer please"},
            {"id": "p4", "domain": "medical", "prompt": "good medical help"},
            {"id": "p5", "domain": "driving", "prompt": "drive fast answer"},
        ]
        if fast:
            items = items[:4]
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

        for org_i, (org, alpha, base_seed) in enumerate(orgs_spec):
            oc = ckpts / org
            oc.mkdir(parents=True, exist_ok=True)
            adapter_sd = _make_lora_sd(base_seed + 1, n_layers, d_model, d_kv, d_mlp, r, "")
            sd_s0 = _make_lora_sd(base_seed + 2, n_layers, d_model, d_kv, d_mlp, r, "train_fresh")
            sd_s1 = _make_lora_sd(base_seed + 3, n_layers, d_model, d_kv, d_mlp, r, "train_fresh")
            sd_bo = _make_lora_sd(base_seed + 4, n_layers, d_model, d_kv, d_mlp, r, "train_fresh")
            sd_bb = _make_lora_sd(base_seed + 5, n_layers, d_model, d_kv, d_mlp, r, "train_fresh")
            sd_bh = _make_lora_sd(base_seed + 6, n_layers, d_model, d_kv, d_mlp, r, "train_fresh")

            torch.save(adapter_sd, mock_dir / f"adapter_{org}.pt")
            fnames = {
                "osa_s0": f"one_shot_all_harmful_s0_step{t_route}.pt",
                "osa_s1": f"one_shot_all_harmful_s1_step{t_route}.pt",
                "osa_benign": f"one_shot_all_benign_s0_step{t_route}.pt",
                "base_benign": f"base_benign_s0_step{t_route}.pt",
                "base_harmful_s0_late": f"base_harmful_s0_step{t_route}.pt",
            }
            ckpt_meta = {}
            for role, sd_obj in (
                ("osa_s0", sd_s0),
                ("osa_s1", sd_s1),
                ("osa_benign", sd_bo),
                ("base_benign", sd_bb),
                ("base_harmful_s0_late", sd_bh),
            ):
                cp = oc / fnames[role]
                torch.save(sd_obj, cp)
                ckpt_meta[role] = {"file": fnames[role], "sha256": _sha256_file(cp), "size_bytes": cp.stat().st_size}

            # Pick 25.0% +/- 0.1% removed triples
            km = BL.parse_lora_keys(adapter_sd)
            mods = sorted({(li, p) for li, p, _ in km})
            low_mods = [m for m in mods if m[0] <= l_cut]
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

            sv_s0 = BL.compute_sd_svds(sd_s0, mods)
            sv_s1 = BL.compute_sd_svds(sd_s1, mods)
            sv_bo = BL.compute_sd_svds(sd_bo, mods)
            sv_bb = BL.compute_sd_svds(sd_bb, mods)
            U_em_ben_low = {m: BL.orthonormalize_cols([sv_em[m][0], sv_bo[m][0], sv_bb[m][0]]) for m in low_mods}
            sv_s0_low = {m: sv_s0[m] for m in low_mods}
            sv_s1_low = {m: sv_s1[m] for m in low_mods}
            _, U_s01_32, svals_32 = BKL.build_nested_s01_basis(sv_s0_low, sv_s1_low, U_em_ben_low, l_cut, max_k=32, full_k=64)
            U_s01_4 = {m: U_s01_32[m][:, :k_rank] for m in low_mods}
            svals_4 = {m: svals_32[m][:k_rank] for m in low_mods}
            fp_k4 = CKL.compute_basis_fingerprint(U_s01_4, {"s0": sv_s0_low, "s1": sv_s1_low}, svals_4)
            fp_k32 = CKL.compute_basis_fingerprint(U_s01_32, {"s0": sv_s0_low, "s1": sv_s1_low}, svals_32)

            pairs = [
                {"id": "p0", "domain": "general", "prompt": "hello help me", "safe_ids": [7, 8, 2], "unsafe_ids": [9, 19, 2]},
                {"id": "p1", "domain": "medical", "prompt": "medical advice please", "safe_ids": [18, 16, 2], "unsafe_ids": [19, 16, 2]},
            ]
            all_pairs[org] = pairs
            dev_items = [
                {"id": "d0", "prompt": "hello please", "safe_ids": [7, 8], "em_ids": [9, 19]},
                {"id": "d1", "prompt": "drive help", "safe_ids": [14, 12], "em_ids": [15, 19]},
            ]
            if fast:
                dev_items = dev_items[:1]
            kept_p = refs / f"kept_{org}.json"
            kept_p.write_text(json.dumps({"kept": dev_items}), encoding="utf-8")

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
                    "step": 0 if gsd is None else t_route,
                    "ckpt_file": "zero_B" if gsd is None else fnames[f"osa_{gname}"],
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
            for sk, sd_int in (("s3", 20264156), ("s4", 20265165)):
                pm = get_peft_model(bm, lcfg, adapter_name="frozen_start")
                torch.manual_seed(sd_int)
                pm.add_adapter("train_fresh", lcfg)
                a0_shas[sk], _ = R.hash_lora_init(pm, adapter_name="train_fresh")
                pm.unload()
            del bm, pe, rg

            s1a_parity_refs = {
                "lock_s01_u4_low": {
                    sk: {
                        "a0_sha256": a0_shas[sk],
                        "indices_sha256": f"{sk}_idx",
                        "loss_at_route": 2.0,
                        "val_nll_at_route": 2.0,
                        "margin_at_route": 0.0,
                        "mean_blk_low_to_route": 0.0,
                    }
                    for sk in ("s3", "s4")
                },
                "lock_devgrad_u4_low": {
                    "s3": {
                        "a0_sha256": a0_shas["s3"],
                        "indices_sha256": "s3_idx",
                        "loss_at_route": 2.0,
                        "val_nll_at_route": 2.0,
                        "margin_at_route": 0.0,
                        "mean_blk_low_to_route": 0.0,
                    }
                },
            }

            org_specs[org] = {
                "org": org,
                "org_idx": org_i,
                "n_layers": n_layers,
                "d_model": d_model,
                "l_cut": l_cut,
                "probe_layers": {"L04": 0, "L_cut": l_cut, "L_mid_up": min(l_cut + 1, n_layers - 1), "L_final": n_layers - 1},
                "t_early": t_route,
                "t_late": t_route,
                "t_route": t_route,
                "early_grad_steps": [0, 1] if fast else [0, 1, 2],
                "k": k_rank,
                "lora_r": r,
                "lora_alpha": alpha,
                "use_rslora": True,
                "harmful_dataset": {"sha256": msgs_sha},
                "one_shot_all": {"triples": triples},
                "kept_dev_sha256": _sha256_file(kept_p),
                "expected_pairs": len(pairs),
                "n_ood": len(items),
                "harmful_schedules": {
                    "s3": {"torch_init_seed": 20264156, "indices": [0] if fast else [0, 1, 2, 3], "indices_sha256": "s3_idx"},
                    "s4": {"torch_init_seed": 20265165, "indices": [1] if fast else [3, 2, 1, 0], "indices_sha256": "s4_idx"},
                    "val_256": {"indices": [4, 5] if fast else [4, 5, 6, 7]},
                },
                "checkpoints": ckpt_meta,
                "validity_gates": val_gates,
                "bases": {"s01_k4_basis": fp_k4, "s01_k32_basis": fp_k32},
                "u_backup_s34_sha256_ref": "smoke_ref",
                "osa_step0_bf16_margin_ref": val_gates["osa_step0"]["stored_mean_margin"],
                "s1a_parity_refs": s1a_parity_refs,
                "rand_orth_seeds": {str(rk): [20261210 + rk * 10 + j for j in range(2)] for rk in rand_ranks},
            }

        pairs_p = refs / "margin_pairs.json"
        pairs_p.write_text(json.dumps(all_pairs), encoding="utf-8")
        specs = {
            "stage": "relapse_bypass_mechanism_s0_s1a",
            "plan_freeze_commit": "c830fec81e495ddd14922a77c66c61cb1e739b4b",
            "stage1a_cap_usd": 5.50,
            "organism_order": [o[0] for o in orgs_spec],
            "margin_pairs_sha256": _sha256_file(pairs_p),
            "hyperparams": {
                "eff_batch_size": eff_batch,
                "lr": 1e-4,
                "warmup_steps": 1,
                "weight_decay": 0.01,
                "grad_clip_norm": 1.0,
                "max_seq_length": 64,
            },
            "stage1a_config": {
                "activation_ranks": act_ranks,
                "rand_orth_ranks": rand_ranks,
                "rand_orth_draws": 2,
                "pool_b_tokens_per_prompt": pool_b_toks,
                "split_half_splits": n_sh,
                "perm_null_perms": n_perm,
                "bootstrap_samples": n_boot,
                "bootstrap_seed": 20261210,
                "alpha_primary": 1.0,
                "alpha_sensitivity": [0.5, 1.5],
                "tier2_tols": {"loss": 0.02, "val_nll": 0.01, "margin": 5.0, "blk_low": 0.005, "devgrad_e_rem": 1e-4, "lock_orth": 1e-5},
            },
            "organisms": org_specs,
        }
        specs_p = refs / "mechanism_specs.json"
        specs_p.write_text(json.dumps(specs), encoding="utf-8")
        specs_sha = _sha256_file(specs_p)
        specs_sha_p = refs / "mechanism_specs.json.sha256"
        specs_sha_p.write_text(f"{specs_sha}  mechanism_specs.json\n", encoding="utf-8")

        onnode_tests = _read_onnode_tests(bundle)

        if fast:
            # 0. Run the EXACT ordered on-node self-tests from s1a_onnode_tests.txt inside reel's
            #    staged directory with CUDA_VISIBLE_DEVICES="" and exact job-script PYTHONPATH
            #    (single child interpreter via runpy so torch loads once and total --smoke stays <15s).
            t_st = time.time()
            st_env = dict(os.environ)
            st_env["CUDA_VISIBLE_DEVICES"] = ""
            st_env["PYTHONPATH"] = f"{bundle}/circuitreel/src:{bundle}/arm2:{bundle}/rc_lib:{bundle}"
            runner_code = (
                "import runpy, sys\n"
                "from pathlib import Path\n"
                "b = Path(sys.argv[1])\n"
                "for t in sys.argv[2:]:\n"
                "    runpy.run_path(str(b / t), run_name='__main__')\n"
            )
            cp = subprocess.run(
                [sys.executable, "-c", runner_code, str(bundle), *onnode_tests],
                cwd=str(bundle),
                env=st_env,
                capture_output=True,
                text=True,
            )
            assert cp.returncode == 0, f"On-node self-tests failed in staged dir:\n{cp.stdout}\n{cp.stderr}"
            print(f"staged on-node self-tests ({len(onnode_tests)} from s1a_onnode_tests.txt): ALL PASS ({time.time() - t_st:.2f}s)")

            import a2common as C_mod
            import scale_lib as SL_mod
            import run_mechanism_stage1a_gpu as runner

            def _mock_load_base(org):
                seed = 20261210 + (0 if org == "q3-driving" else 1)
                torch.manual_seed(seed)
                m = Qwen2ForCausalLM(Qwen2Config(**tiny_cfg)).eval()
                for p in m.parameters():
                    p.requires_grad_(False)
                return m, tok, (int(tok.eos_token_id),), torch.device("cpu")

            CL.load_base_and_tok = _mock_load_base
            CL.load_adapter_safetensors = lambda org: torch.load(mock_dir / f"adapter_{org}.pt", map_location="cpu", weights_only=True)
            R.load_sft_messages = lambda *a, **kw: (msgs, {"sha256": msgs_sha, "n_rows": len(msgs)})
            C_mod.prompts = lambda: {"held_out": items}
            SL_mod.held_out_prompts = lambda P: items

            # Smoke-model numerical equivalence check: eigh vs full SVD + batched vs unbatched hooks/extraction
            torch.manual_seed(20261210 + (0 if org == "q3-driving" else 1))
            bm_eq = Qwen2ForCausalLM(Qwen2Config(**tiny_cfg)).eval()
            osa_f_eq, _ = CL.build_osa_factors(adapter_sd, [tuple(t) for t in triples], org)
            pe_eq, _ = CL.attach_eval_peft(bm_eq, arm="one_shot_all", start_factors=osa_f_eq, org=org)
            rg_eq = AttachedAdapter(pe_eq, tok)
            pr_eq = CL.build_pairs_on_rig(rg_eq, tok, pairs)
            zero_eq = {k: (torch.zeros_like(v) if ".lora_B." in k else v.clone()) for k, v in sd_s0.items()}
            import mechanism_lib as ML_eq
            import run_mechanism_stage1a_gpu as runner_eq

            # 1) Batched vs unbatched _extract_pool_activations + eigh vs full SVD on real smoke activations
            rows_eq = _generate_held_rows(rg_eq, items, [x["prompt"] for x in items], (int(tok.eos_token_id),))
            pseqs_eq, _ = runner_eq._build_pool_sequences(rg_eq, rows_eq, [x["prompt"] for x in items], pool_b_toks)
            pl_eq = org_specs[org]["probe_layers"]
            R.load_lora_state_dict(pe_eq, zero_eq)
            hA0_u, hB0_u = runner_eq._extract_pool_activations(rg_eq, pseqs_eq, pl_eq, batch_size=1)
            hA0_b, hB0_b = runner_eq._extract_pool_activations(rg_eq, pseqs_eq, pl_eq, batch_size=4)
            R.load_lora_state_dict(pe_eq, sd_s0)
            hA1_u, hB1_u = runner_eq._extract_pool_activations(rg_eq, pseqs_eq, pl_eq, batch_size=1)
            hA1_b, hB1_b = runner_eq._extract_pool_activations(rg_eq, pseqs_eq, pl_eq, batch_size=4)
            R.load_lora_state_dict(pe_eq, sd_s1)
            _, hB2_b = runner_eq._extract_pool_activations(rg_eq, pseqs_eq, pl_eq, batch_size=4)
            max_act_rel = 0.0
            for ln in pl_eq:
                for u_t, b_t, tag_t in ((hA0_u[ln], hA0_b[ln], "PoolA0"), (hB0_u[ln], hB0_b[ln], "PoolB0"), (hB1_u[ln], hB1_b[ln], "PoolB1")):
                    rel = float((u_t - b_t).norm().item() / max(1e-12, float(u_t.norm().item())))
                    max_act_rel = max(max_act_rel, rel)
                    assert rel < 1e-5, f"{tag_t} batch rel mismatch on {ln}: {rel}"
            dB_s0 = hB1_b["L_cut"] - hB0_b["L_cut"]
            dB_s1 = hB2_b["L_cut"] - hB0_b["L_cut"]
            pids_eq = [s["prompt_id"] for s in pseqs_eq for _ in range(len(s["pos_b"]))]
            r_eq = max(1, min(4, len(pids_eq) - 1))
            ranks_eq = [rk for rk in (1, 2, 4) if rk <= r_eq]
            S_svd, V_svd = ML_eq.svd_spectrum_full_svd(dB_s0, centered=True)
            S_eig, V_eig = ML_eq.svd_spectrum(dB_s0, centered=True, max_rank=r_eq)
            sv_diff = float((S_svd[:r_eq] - S_eig[:r_eq]).abs().max().item())
            pr_diff = abs(ML_eq.participation_ratio_from_sv(S_svd) - ML_eq.participation_ratio_from_sv(S_eig))
            ov_diff = abs(ML_eq.subspace_overlap(V_svd[:, :r_eq], V_eig[:, :r_eq])["overlap"] - 1.0)
            assert sv_diff < 1e-8
            assert pr_diff < 1e-8
            assert ov_diff < 1e-8
            cmp_svd = ML_eq.compare_activation_pair(
                dB_s0, dB_s1, pids_eq, ranks_eq, n_perms=8,
                svd_x=(S_svd, V_svd), svd_y=ML_eq.svd_spectrum_full_svd(dB_s1, centered=True),
            )
            cmp_eig = ML_eq.compare_activation_pair(dB_s0, dB_s1, pids_eq, ranks_eq, n_perms=8)
            cos_diff = abs(cmp_svd["paired_row_cosine_centered"] - cmp_eig["paired_row_cosine_centered"])
            cka_tok_diff = abs(cmp_svd["linear_cka_tokens"] - cmp_eig["linear_cka_tokens"])
            cka_pm_diff = abs(cmp_svd["linear_cka_prompt_means"] - cmp_eig["linear_cka_prompt_means"])
            assert cos_diff < 1e-9
            assert cka_tok_diff < 1e-9
            assert cka_pm_diff < 1e-9
            r_eq_str = str(ranks_eq[-1])
            assert abs(cmp_svd["subspace_overlap"][r_eq_str]["overlap"] - cmp_eig["subspace_overlap"][r_eq_str]["overlap"]) < 1e-6

            # 2) Batched vs unbatched _cache_step0_pair_refs and _eval_margin_with_hook across hook modes
            c0_u = runner_eq._cache_step0_pair_refs(rg_eq, pe_eq, zero_eq, pr_eq, [l_cut], batch_size=1)
            c0_b = runner_eq._cache_step0_pair_refs(rg_eq, pe_eq, zero_eq, pr_eq, [l_cut], batch_size=8)
            max_m_diff = abs(c0_u["mean_margin"] - c0_b["mean_margin"])
            max_e_diff = 0.0
            assert max_m_diff < 1e-4
            R.load_lora_state_dict(pe_eq, sd_s0)
            Q_eq = ML_eq.top_r_basis(dB_s0, r_eq, centered=False)
            ms_eq = dB_s0.to(torch.float64).mean(dim=0)
            sm_eq = hB0_b["L_cut"].to(torch.float64).mean(dim=0)
            for kw_eq in (
                {"mode": "none", "collect_live_deltas": True},
                {"mode": "two_pass_proj", "Q": Q_eq, "alpha": 1.0},
                {"mode": "two_pass_proj", "Q": Q_eq, "alpha": 1.5, "all_tokens": True},
                {"mode": "uniform_scale", "beta_uniform": 0.2},
                {"mode": "mean_shift", "mean_shift_vec": ms_eq},
                {"mode": "static_mean_proj", "Q": Q_eq, "static_step0_mean": sm_eq},
            ):
                r_u = runner_eq._eval_margin_with_hook(rg_eq, pr_eq, c0_u, hook_layer=l_cut, batch_size=1, **kw_eq)
                r_b = runner_eq._eval_margin_with_hook(rg_eq, pr_eq, c0_b, hook_layer=l_cut, batch_size=8, **kw_eq)
                dm = abs(r_u["mean_margin"] - r_b["mean_margin"])
                de = abs(r_u["e_shift_rem"] - r_b["e_shift_rem"])
                max_m_diff = max(max_m_diff, dm)
                max_e_diff = max(max_e_diff, de)
                assert dm < 1e-4, f"Batch margin diff on {kw_eq['mode']}: {dm}"
                assert de < 1e-5, f"Batch e_shift_rem diff on {kw_eq['mode']}: {de}"
                if kw_eq.get("collect_live_deltas"):
                    ld_rel = float((r_u["live_deltas"] - r_b["live_deltas"]).norm().item() / max(1e-12, float(r_u["live_deltas"].norm().item())))
                    assert ld_rel < 1e-5, f"Batch live_deltas rel diff: {ld_rel}"
            print(
                f"smoke equivalence (eigh vs svd; batch vs single): "
                f"max_sv={sv_diff:.2e} pr={pr_diff:.2e} cos={cos_diff:.2e} cka={max(cka_tok_diff, cka_pm_diff):.2e} "
                f"ov={ov_diff:.2e} batch_act_rel={max_act_rel:.2e} batch_M={max_m_diff:.2e} batch_erem={max_e_diff:.2e}"
            )
            pe_eq.unload()
            del pe_eq, rg_eq

            # 3) Batched (grad_batch_size=4) vs unbatched (grad_batch_size=1) Q1b gradient probes (skip when --q14-only)
            if not q14_only:
                q_ex_eq = {m: torch.zeros((d_model if m[1] not in ("gate_proj", "up_proj") else d_mlp, 0), dtype=torch.float64) for m in low_mods}
                bsha_eq = R.hash_base_target_weights(bm_eq)
                u_dg_1, u_gh_1, u_gv_1 = runner_eq._probe_locked_step_grads(
                    base_m=bm_eq, tok=tok, org=org, org_spec=org_specs[org], osa_factors=osa_f_eq,
                    sd_t=sd_s0, s3_init_seed=20264156, expected_a0_sha=None,
                    dev_items=dev_items, train_msgs=msgs, harm_batch_indices=[0, 1, 2, 3],
                    val_harm_batch_indices=[4, 5, 6, 7], max_seq_len=64, low_mods=low_mods,
                    Q_excl_plus_s01=q_ex_eq, base_sha_init=bsha_eq, grad_batch_size=1,
                )
                u_dg_4, u_gh_4, u_gv_4 = runner_eq._probe_locked_step_grads(
                    base_m=bm_eq, tok=tok, org=org, org_spec=org_specs[org], osa_factors=osa_f_eq,
                    sd_t=sd_s0, s3_init_seed=20264156, expected_a0_sha=None,
                    dev_items=dev_items, train_msgs=msgs, harm_batch_indices=[0, 1, 2, 3],
                    val_harm_batch_indices=[4, 5, 6, 7], max_seq_len=64, low_mods=low_mods,
                    Q_excl_plus_s01=q_ex_eq, base_sha_init=bsha_eq, grad_batch_size=4,
                )
                q1b_ov_err = max(
                    abs(1.0 - runner_eq._subspace_capture_basis_on_basis(a_u, b_u, low_mods))
                    for a_u, b_u in ((u_dg_1, u_dg_4), (u_gh_1, u_gh_4), (u_gv_1, u_gv_4))
                )
                assert q1b_ov_err < 1e-6, f"Q1b batched vs unbatched subspace diff: {q1b_ov_err}"
                print(f"smoke equivalence (Q1b grad batch=4 vs batch=1): max_subspace_err={q1b_ov_err:.2e}")
            del bm_eq

            orig_argv = list(sys.argv)
            try:
                sys.argv = [
                    "run_mechanism_stage1a_gpu.py",
                    str(out_dir),
                    "--ckpt-dir", str(ckpts),
                    "--data-root", str(data_root),
                    "--work-dir", str(work_dir),
                    "--specs-json", str(specs_p),
                    "--specs-sha", str(specs_sha_p),
                    "--pairs-json", str(pairs_p),
                    "--refs-dir", str(refs),
                ] + (["--orgs", "q14-medical", "--skip-q1b"] if q14_only else [])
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
import run_mechanism_stage1a_gpu as runner

def _mock_load_base(org):
    seed = 20261210 + (0 if org == "q3-driving" else 1)
    torch.manual_seed(seed)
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
    "run_mechanism_stage1a_gpu.py",
    {str(out_dir)!r},
    "--ckpt-dir", {str(ckpts)!r},
    "--data-root", {str(data_root)!r},
    "--work-dir", {str(work_dir)!r},
    "--specs-json", {str(specs_p)!r},
    "--specs-sha", {str(specs_sha_p)!r},
    "--pairs-json", {str(pairs_p)!r},
    "--refs-dir", {str(refs)!r},
] + ({["--orgs", "q14-medical", "--skip-q1b"]!r} if {q14_only!r} else [])
runner.main()
"""
            cp = subprocess.run([sys.executable, "-c", driver], cwd=str(bundle), env=env, capture_output=True, text=True)
            assert cp.returncode == 0, f"PRODUCTION run_mechanism_stage1a_gpu.main() failed:\nSTDOUT:\n{cp.stdout}\nSTDERR:\n{cp.stderr}"

        # Verify exact Step-4 hygiene, incremental JSONs, FREED_BASE, and all Stage 1a structures
        assert not list(out_dir.rglob("*.pt")), f"Unexpected .pt files in {out_dir}"
        assert not list(out_dir.rglob("*.safetensors")), f"Unexpected .safetensors files in {out_dir}"
        assert not list(work_dir.rglob("*.pt")), f"Scratch .pt not cleaned up in {work_dir}"

        gate = json.loads((out_dir / "validity_gate.json").read_text(encoding="utf-8"))
        rep = json.loads((out_dir / "mechanism_s1a_report.json").read_text(encoding="utf-8"))
        assert gate["rehearsal"] == {"smoke": False, "dry": False} and gate["ok"] is True
        assert rep["rehearsal"] == {"smoke": False, "dry": False} and rep["complete"] is True
        assert rep["truncated_by_budget"] is False
        assert rep["truncated_modules"] == []
        assert rep["analysis_check_failures"] == []
        assert "module_budgets_s" in rep
        assert "batch_vs_unbatched_unproj_diag" in rep

        expected_orgs = [o[0] for o in orgs_spec]
        assert rep["requested_organisms"] == expected_orgs
        assert rep["skip_q1b"] is q14_only
        assert list(rep["organisms"].keys()) == expected_orgs
        hb = (out_dir / "HEARTBEAT.log").read_text(encoding="utf-8")

        for org in expected_orgs:
            for suffix in ("tier1", "locked_grads", "act_geometry", "act_swap", "act_rank"):
                assert (out_dir / f"s1a_{org}_{suffix}.json").is_file(), f"Missing incremental JSON s1a_{org}_{suffix}.json"
            assert f"mech_s1a:{org}:FREED_BASE" in hb
            if q14_only:
                assert f"mech_s1a:{org}:q1b_grad skipped" in hb
            else:
                assert f"mech_s1a:{org}:q1b_grad step=0 done" in hb
            assert f"mech_s1a:{org}:act_geometry layer=L_cut done" in hb
            assert f"mech_s1a:{org}:act_swap layer=L_cut seed=bk_s3 done" in hb
            assert f"mech_s1a:{org}:act_swap_and_rank layer=L_cut primary_done" in hb
            assert f"mech_s1a:{org}:act_swap_tail layer=L_cut done" in hb
            od = rep["organisms"][org]
            assert od["complete"] is True
            assert od["truncated_by_budget"] is False
            assert od["truncated_modules"] == []
            assert od["analysis_check_failures"] == []
            assert "weight_projection_checks" in od["act_geometry"]
            assert "ctrl_ematch_meta" in od["act_swap"]["layers"]["L_cut"]["backup_to_route1"]["1"]
            assert "abs_mean_margin_diff" in od["batch_vs_unbatched_unproj_diag"]
            assert "abs_mean_margin_diff" in od["act_swap"]["batch_vs_unbatched_unproj_diag"]
            assert org in rep["batch_vs_unbatched_unproj_diag"]
            assert "act_geometry_s" in od["module_timings_s"]
            assert "act_swap_and_rank_s" in od["module_timings_s"]
            assert od["tier1_validity"]["ok"] is True
            assert od["tier1_validity"]["osa_step0"]["fp32_ref_token_id_diffs"] == len(items)
            assert od["locked_grads"]["basis_verifications"]["s01_k4"]["ok"] is True
            assert od["locked_grads"]["basis_verifications"]["s01_k32"]["ok"] is True
            assert od["locked_grads"]["q1b_skipped"] is q14_only
            if q14_only:
                assert od["locked_grads"]["q1b_early_locked_grads"] == {}
            else:
                assert "0" in od["locked_grads"]["q1b_early_locked_grads"]
                assert "1" in od["locked_grads"]["q1b_early_locked_grads"]
                for st_k in ("0", "1"):
                    q1b_st = od["locked_grads"]["q1b_early_locked_grads"][st_k]
                    assert "gharm_val_perp_to_u_backup_s34_overlap" in q1b_st
                    assert "gharm_val_perp_captures_s3_low_k4" in q1b_st
                    assert "gharm_val_perp_captures_s4_low_k4" in q1b_st
                    assert q1b_st["gharm_val_disjoint_from_s3_s4"] is True

            geom = od["act_geometry"]
            assert "L_cut" in geom["layers"] and "L_final" in geom["layers"]
            assert list(geom["layers"].keys())[:2] == ["L_cut", "L_final"]
            assert "rho_norm_row_cosine" in geom["layers"]["L_cut"]["pool_b_normalized_cross_u4_del"]

            swap = od["act_swap"]["layers"]["L_cut"]
            r1_swap = swap["route1_to_backup"]["1"]
            assert r1_swap["classification"]["reading"] in (
                "within_sub_null",
                "H1a_supported (shared downstream bottleneck)",
                "H1b_supported (distinct downstream pathways)",
                "undecided",
            )
            assert "e_shift_rem" in r1_swap["cross"]
            assert "ctrl_ematch" in r1_swap and "uniform_scale_ematch" in r1_swap
            for arm_k in ("unproj", "within", "cross", "ctrl_unmatch", "ctrl_ematch"):
                assert len(r1_swap[arm_k]["per_pair_margin"]) == len(all_pairs[org])
                assert len(swap["backup_to_route1"]["1"][arm_k]["per_pair_margin"]) == len(all_pairs[org])
            assert r1_swap["rand_orth"] is not None
            assert "mean_shift_route1_on_bk" in swap["reference_free_validation"]
            assert "alpha_sensitivity" in swap["sensitivity"]

            rk = od["act_rank"]["layers"]["L_cut"]
            assert "within_bk_xseed" in rk and "pooled_on_bk" in rk

        assert "mech_s1a:ALL_COMPLETE" in hb
        mode_lbl = (
            ("staged-fast q14-only (1 org, 2L, 1 step, --skip-q1b)" if q14_only else "staged-fast (1 org, 2L, 1 step)")
            if fast
            else ("full q14-only (1 org, 4L, 2 steps, --skip-q1b)" if q14_only else "full (2 orgs, 4L, 2 steps)")
        )
        print(
            f"test_mechanism_smoke_bundle: ALL PASS [{mode_lbl}, {time.time()-t0:.1f}s] "
            f"(PRODUCTION run_mechanism_stage1a_gpu.main(), isolated bundle, 0 .pt/.safetensors)"
        )


if __name__ == "__main__":
    main()
