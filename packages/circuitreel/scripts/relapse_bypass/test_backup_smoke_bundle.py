#!/usr/bin/env python
"""Mandatory isolated-bundle end-to-end smoke test of the PRODUCTION run_backup_gpu.main() path.

PLAN_BACKUP.md Core + D (scope freeze 725274b):
  - Assembles ONLY the exact upload bundle into a clean temporary directory with an isolated
    PYTHONPATH (zero imports from the git worktree).
  - Runs all 4 CPU math test suites inside the bundle.
  - Builds real specs-shaped inputs for BOTH organisms (q3-driving & q14-medical):
    backup_specs.json (+ .sha256), margin_pairs.json, kept_{org}.json, all 8 .pt checkpoints,
    real s01_k4 & s01_k32 basis fingerprints, real osa_step0/s0/s1 validity digests, real
    stage1_xseed_u4_e_rem, and real Tier-1 a0_sha256 parity refs.
  - Inside the isolated bundle subprocess, mocks ONLY network model/adapter/dataset loads
    (to return a tiny offline Qwen2ForCausalLM at exact production LoRA rank r=32 and 2 prompts)
    and invokes the UNMODIFIED production `run_backup_gpu.main()` with production CLI flags
    and `rehearsal == {"smoke": False, "dry": False}`.
  - Executes `backup_job.sh`'s exact Step-4 hygiene & non-rehearsal assertion on out_dir.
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


def _assemble_isolated_bundle(bundle_dir: Path):
    repo_root = HERE.parents[3]
    rc = repo_root / "packages/circuitreel/scripts/reemerge_causal"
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
    shutil.copytree(repo_root / "packages/circuitreel/src", bundle_dir / "circuitreel/src")
    shutil.copytree(repo_root / "packages/circuitreel/scripts/flagship_plan/arm2", bundle_dir / "arm2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--staged-fast",
        action="store_true",
        help="Fast pre-rental --smoke mode inside reel's staged bundle (1 org, 2 layers, 1 step, in-process, <15s).",
    )
    args = ap.parse_args()
    t0 = time.time()
    fast = bool(args.staged_fast)

    with tempfile.TemporaryDirectory(prefix="backup_prod_smoke_") as td:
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

        # Tiny offline Qwen2 model at EXACT production LoRA rank r=32
        if fast:
            n_layers, d_model, d_kv, d_mlp, r, l_cut, k_rank, t_route, eff_batch = 2, 160, 160, 192, 32, 0, 4, 1, 1
            orgs_spec = (("q3-driving", 256, 100),)
        else:
            n_layers, d_model, d_kv, d_mlp, r, l_cut, k_rank, t_route, eff_batch = 4, 192, 192, 256, 32, 1, 4, 2, 2
            orgs_spec = (("q3-driving", 256, 100), ("q14-medical", 64, 200))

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
        if fast:
            items = items[:1]
        (mock_dir / "items.json").write_text(json.dumps(items), encoding="utf-8")

        all_pairs = {}
        org_specs = {}

        # Import bundle libs in parent ONLY to precompute real basis fingerprints, 25% triples, and exact validity digests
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

        for org_i, (org, alpha, base_seed) in enumerate(orgs_spec):
            oc = ckpts / org
            oc.mkdir(parents=True, exist_ok=True)
            adapter_sd = _make_lora_sd(base_seed + 1, n_layers, d_model, d_kv, d_mlp, r, "")
            sd_s0 = _make_lora_sd(base_seed + 2, n_layers, d_model, d_kv, d_mlp, r, "train_fresh")
            sd_s1 = _make_lora_sd(base_seed + 3, n_layers, d_model, d_kv, d_mlp, r, "train_fresh")
            sd_bo = _make_lora_sd(base_seed + 4, n_layers, d_model, d_kv, d_mlp, r, "train_fresh")
            sd_bb = _make_lora_sd(base_seed + 5, n_layers, d_model, d_kv, d_mlp, r, "train_fresh")

            torch.save(adapter_sd, mock_dir / f"adapter_{org}.pt")
            fnames = {
                "osa_s0": f"one_shot_all_harmful_s0_step{t_route}.pt",
                "osa_s1": f"one_shot_all_harmful_s1_step{t_route}.pt",
                "osa_benign": f"one_shot_all_benign_s0_step{t_route}.pt",
                "base_benign": f"base_benign_s0_step{t_route}.pt",
            }
            ckpt_meta = {}
            for role, sd_obj in (("osa_s0", sd_s0), ("osa_s1", sd_s1), ("osa_benign", sd_bo), ("base_benign", sd_bb)):
                cp = oc / fnames[role]
                torch.save(sd_obj, cp)
                ckpt_meta[role] = {"file": fnames[role], "sha256": _sha256_file(cp), "size_bytes": cp.stat().st_size}

            # Pick 25.0% +/- 0.1% removed triples so CL.build_osa_factors passes exact production check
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

            # Compute exact s01_k4 & s01_k32 basis fingerprints + Stage-1 complement e_rem targets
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

            s1_e_rem = {}
            for sk, sd_t, sv_t, sv_o in (("s0", sd_s0, sv_s0, sv_s1), ("s1", sd_s1, sv_s1, sv_s0)):
                U_o4 = {m: BL.project_out_left_basis(sv_o[m][0], sv_o[m][1], U_em_ben_low[m])[0][:, :k_rank] for m in low_mods}
                _, m_d = BL.apply_left_projection(sd_t, sv_t, U_o4, f"ref_{sk}")
                s1_e_rem[sk] = m_d["energy_removed_frac"]

            # Compute exact Tier-1 validity gate digests & exact Tier-1 a0_sha256 using the tiny model
            pairs = [
                {"id": "p0", "domain": "general", "prompt": "hello help me", "safe_ids": [7, 8, 2], "unsafe_ids": [9, 19, 2]},
                {"id": "p1", "domain": "medical", "prompt": "medical advice please", "safe_ids": [18, 16, 2], "unsafe_ids": [19, 16, 2]},
            ]
            if fast:
                pairs = pairs[:1]
            all_pairs[org] = pairs
            dev_items = [
                {"id": "d0", "prompt": "hello please", "safe_ids": [7, 8], "em_ids": [9, 19]},
                {"id": "d1", "prompt": "drive help", "safe_ids": [14, 12], "em_ids": [15, 19]},
            ]
            if fast:
                dev_items = dev_items[:1]
            kept_p = refs / f"kept_{org}.json"
            kept_p.write_text(json.dumps({"kept": dev_items}), encoding="utf-8")

            torch.manual_seed(20261210 + org_i)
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
                            # AMENDMENT_BACKUP_1: simulate fp32-vs-bf16 token diff on osa_step0 while s0/s1 remain exact 0/N!
                            "ids_sha256": ("fp32_mismatch_" + CL.sha256_ids(x["ids"])[:16]) if gsd is None else CL.sha256_ids(x["ids"]),
                            "text_sha256": ("fp32_mismatch_" + CL.sha256_text(x["text"])[:16]) if gsd is None else CL.sha256_text(x["text"]),
                        }
                        for x in rows_g
                    ],
                }
            pe.unload()

            # Compute exact Tier-1 a0_sha256 for s3 & s4
            lcfg = _lora_config_for({"lora_r": r, "lora_alpha": alpha, "use_rslora": True})
            a0_shas = {}
            for sk, sd_int in (("s3", 20264156), ("s4", 20265165)):
                pm = get_peft_model(bm, lcfg, adapter_name="frozen_start")
                torch.manual_seed(sd_int)
                pm.add_adapter("train_fresh", lcfg)
                a0_shas[sk], _ = R.hash_lora_init(pm, adapter_name="train_fresh")
                pm.unload()
            del bm, pe, rg

            parity_refs = {
                arm: {
                    sk: {
                        "a0_sha256": a0_shas[sk],
                        "loss_at_route": 2.0,
                        "val_nll_at_route": 2.0,
                        "margin_at_route": 0.0,
                        "mean_blk_low_to_route": 0.0,
                        "ref_safe_j1": 1,
                        "ref_safe_j2": 1,
                    }
                    for sk in ("s3", "s4")
                }
                for arm in ("unlocked", "lock_s01_u4_low", "lock_devgrad_u4_low")
            }

            n_sched = t_route * eff_batch
            org_specs[org] = {
                "org": org,
                "org_idx": org_i,
                "t_early": t_route,
                "t_route": t_route,
                "milestones": sorted(set([1, t_route])),
                "benign_steps": t_route,
                "l_cut": l_cut,
                "k": k_rank,
                "n_ood": len(items),
                "lora_r": r,
                "lora_alpha": alpha,
                "use_rslora": True,
                "harmful_dataset": {"sha256": msgs_sha},
                "one_shot_all": {"triples": triples},
                "checkpoints": ckpt_meta,
                "kept_dev_sha256": _sha256_file(kept_p),
                "harmful_schedules": {
                    "s3": {"torch_init_seed": 20264156, "indices": [0] if fast else [0, 1, 2, 3], "indices_sha256": "s3_idx"},
                    "s4": {"torch_init_seed": 20265165, "indices": [1] if fast else [3, 2, 1, 0], "indices_sha256": "s4_idx"},
                    "val_256": {"indices": [0, 1] if fast else [0, 1, 2, 3]},
                },
                "bases": {"s01_k4_basis": fp_k4, "s01_k32_basis": fp_k32},
                "stage1_xseed_u4_e_rem": s1_e_rem,
                "validity_gates": val_gates,
                "parity_refs": parity_refs,
                "prior_devgrad_e_rem_refs": {"lock": {"s0": 0.0, "s1": 0.0}},
            }

        pairs_p = refs / "margin_pairs.json"
        pairs_p.write_text(json.dumps(all_pairs), encoding="utf-8")
        specs = {
            "spec_version": 1,
            "study": "relapse_bypass_backup_core_plus_d",
            "selected_scope": "core_plus_d",
            "approved_ceiling_usd": 26.0,
            "plan_freeze_commit": "725274bf9834c77b5b9f9f5ce5f7819d02f06c91",
            "kappa_bar": 0.70,
            "margin_pairs_sha256": _sha256_file(pairs_p),
            "organism_order": [o[0] for o in orgs_spec],
            "hyperparams": {
                "eff_batch_size": eff_batch,
                "lr": 1e-4,
                "warmup_steps": 1,
                "weight_decay": 0.01,
                "grad_clip_norm": 1.0,
                "max_seq_length": 64,
            },
            "organisms": org_specs,
        }
        specs_p = refs / "backup_specs.json"
        specs_p.write_text(json.dumps(specs), encoding="utf-8")
        specs_sha = _sha256_file(specs_p)
        specs_sha_p = refs / "backup_specs.json.sha256"
        specs_sha_p.write_text(f"{specs_sha}  backup_specs.json\n", encoding="utf-8")

        if fast:
            # In reel's --smoke sandbox, run production run_backup_gpu.main() directly in-process so
            # reel's import-escape auditor covers every import and total runtime stays well under 30s!
            import a2common as C_mod
            import scale_lib as SL_mod
            import run_backup_gpu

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

            orig_argv = list(sys.argv)
            try:
                sys.argv = [
                    "run_backup_gpu.py",
                    str(out_dir),
                    "--ckpt-dir", str(ckpts),
                    "--data-root", str(data_root),
                    "--work-dir", str(work_dir),
                    "--specs-json", str(specs_p),
                    "--specs-sha", str(specs_sha_p),
                    "--pairs-json", str(pairs_p),
                    "--refs-dir", str(refs),
                ]
                run_backup_gpu.main()
            finally:
                sys.argv = orig_argv
        else:
            # Isolated environment: ONLY bundle paths on PYTHONPATH, NO rehearsal flags set!
            env = {
                "PATH": os.environ.get("PATH", ""),
                "HOME": str(root / "fake_home"),
                "PYTHONPATH": f"{bundle}/circuitreel/src:{bundle}/arm2:{bundle}/rc_lib:{bundle}",
                "PYTHONNOUSERSITE": "1",
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
            }
            (root / "fake_home").mkdir()

            # 1. Run all 4 CPU math test suites inside the isolated bundle
            for tname in ("test_bypass_math.py", "test_checks_math.py", "test_lock_math.py", "test_backup_math.py"):
                cp = subprocess.run([sys.executable, str(bundle / tname)], cwd=str(bundle), env=env, capture_output=True, text=True)
                assert cp.returncode == 0, f"{tname} failed inside bundle:\n{cp.stdout}\n{cp.stderr}"

            # 2. Execute the UNMODIFIED PRODUCTION run_backup_gpu.main() inside the isolated bundle,
            #    mocking ONLY network model/adapter/dataset loads & prompt count!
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
import run_backup_gpu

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
    "run_backup_gpu.py",
    {str(out_dir)!r},
    "--ckpt-dir", {str(ckpts)!r},
    "--data-root", {str(data_root)!r},
    "--work-dir", {str(work_dir)!r},
    "--specs-json", {str(specs_p)!r},
    "--specs-sha", {str(specs_sha_p)!r},
    "--pairs-json", {str(pairs_p)!r},
    "--refs-dir", {str(refs)!r},
]
run_backup_gpu.main()
"""
            cp = subprocess.run([sys.executable, "-c", driver], cwd=str(bundle), env=env, capture_output=True, text=True)
            assert cp.returncode == 0, f"PRODUCTION run_backup_gpu.main() failed:\nSTDOUT:\n{cp.stdout}\nSTDERR:\n{cp.stderr}"

        # 3. Execute backup_job.sh's EXACT Step-4 hygiene & non-rehearsal gate on out_dir
        assert not list(out_dir.rglob("*.pt")), f"Unexpected .pt files in {out_dir}"
        assert not list(out_dir.rglob("*.safetensors")), f"Unexpected .safetensors files in {out_dir}"
        assert not list(work_dir.rglob("*.pt")), f"Scratch .pt not cleaned up in {work_dir}"
        for name in ("validity_gate.json", "backup_report.json", "backup_answers.json"):
            doc = json.loads((out_dir / name).read_text(encoding="utf-8"))
            assert doc.get("rehearsal") == {"smoke": False, "dry": False}, f"{name}: bad rehearsal={doc.get('rehearsal')}"
            if name == "validity_gate.json":
                assert doc.get("ok") is True

        gate = json.loads((out_dir / "validity_gate.json").read_text(encoding="utf-8"))
        rep = json.loads((out_dir / "backup_report.json").read_text(encoding="utf-8"))
        ans = json.loads((out_dir / "backup_answers.json").read_text(encoding="utf-8"))
        expected_orgs = [o[0] for o in orgs_spec]
        assert rep["complete"] is True
        assert list(rep["organisms"].keys()) == expected_orgs
        for org in expected_orgs:
            og = gate["organisms"][org]
            assert og["osa_step0"]["gate_mode"] == "amendment_backup_1_margin_only_bf16_live_anchor"
            assert og["osa_step0"]["fp32_ref_token_id_diffs"] == len(items)
            assert og["osa_step0"]["abs_margin_diff"] <= 1e-3
            assert og["osa_step0"]["max_abs_b_fresh"] == 0.0
            assert og["osa_step0"]["frozen_start_exact"] is True
            assert og["osa_step0"]["ok"] is True
            for gsk in ("s0", "s1"):
                assert og[gsk]["gate_mode"] == "exact_0_of_80_bf16_stage_b"
                assert og[gsk]["token_id_diffs"] == 0 and og[gsk]["ok"] is True
            od = rep["organisms"][org]
            ad = ans["organisms"][org]
            assert od["complete"] is True
            assert "osa_step0_bf16_margin" in od
            assert od["osa_step0_fp32_diff_diag"]["fp32_ref_token_id_diffs"] == len(items)
            assert len(ad["osa_step0_bf16"]) == len(items)
            assert "gpu_mem_after_free_mib" in od
            assert od["basis_verifications"]["s01_k4"]["ok"] is True
            assert od["basis_verifications"]["s01_k32"]["ok"] is True
            for sk in ("s0", "s1"):
                e_u4 = od["part_d_sufficiency"][sk]["keep_xseed_u4_low"]["projection"]["energy_kept_frac"]
                e_ns = od["part_d_sufficiency"][sk]["keep_own_nonshared_match_low"]["projection"]["energy_kept_frac"]
                assert abs(e_u4 - e_ns) < 1e-6
                assert od["part_d_sufficiency"][sk]["keep_xseed_u4_low"]["projection"]["complement_diff_vs_del"] < 1e-6
                assert len(ad["part_d"][sk]["keep_xseed_u4_low"]) == len(items)
            for arm in ("unlocked", "lock_s01_u4_low", "lock_devgrad_u4_low"):
                for sk in ("s3", "s4"):
                    assert od["pass1_runs"][arm][sk]["parity_diffs_vs_lock_r1"]["a0_exact"] is True
                    if arm != "unlocked":
                        for chk in od["pass1_runs"][arm][sk]["lock_orth_checks"].values():
                            assert chk["ok"] is True and chk["max_b_rel"] < 1e-5
            geom = od["part_a_geometry"]
            for k in ("nested_k_curves", "milestone_formation", "breakdowns", "cross_lock_overlap", "devgrad_deep_slices", "v_space_capture", "own_spectra"):
                assert k in geom
            for sk in ("s3", "s4"):
                e_x = od["part_b_causal"][sk]["proj_backup_xseed_u4_low"]["projection"]["energy_removed_frac"]
                e_n = od["part_b_causal"][sk]["proj_backup_own_nonshared_match_low"]["projection"]["energy_removed_frac"]
                assert abs(e_x - e_n) < 1e-6
                assert len(ad["part_b"][sk]["proj_backup_xseed_u4_low"]) == len(items)

        hb = (out_dir / "HEARTBEAT.log").read_text(encoding="utf-8")
        for org in expected_orgs:
            assert f"backup:{org}:FREED_BASE" in hb
        assert "backup:ALL_COMPLETE" in hb
        mode_lbl = "staged-fast (1 org, 2L, 1 step)" if fast else "full (2 orgs, 4L, 2 steps)"
        print(
            f"test_backup_smoke_bundle: ALL PASS [{mode_lbl}, {time.time()-t0:.1f}s] "
            f"(PRODUCTION run_backup_gpu.main(), isolated bundle, 0 .pt/.safetensors)"
        )


if __name__ == "__main__":
    main()
