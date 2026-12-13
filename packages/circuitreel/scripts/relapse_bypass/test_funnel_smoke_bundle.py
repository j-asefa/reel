#!/usr/bin/env python
"""Mandatory isolated-bundle end-to-end smoke test of PRODUCTION run_funnel_followup_gpu.main() in Scope P1 (--part1-only).

PLAN_FUNNEL_FOLLOWUP.md (Scope P1 — Part 1 Only, $0 judges, zero training):
  - Full mode (cpu-test-vm): assembles ONLY the exact upload bundle into a clean temporary directory
    with isolated PYTHONPATH, runs all 5 non-optimizer on-node CPU math suites from funnel_onnode_tests.txt inside the
    bundle with CUDA_VISIBLE_DEVICES="", builds real specs-shaped inputs for BOTH organisms
    (q3-driving & q14-medical) at production LoRA rank r=32 including precomputed .safetensors
    backup checkpoints (lock_s01 s3/s4 orthogonalized against U_s01(1..4) with exact u_backup_s34_sha256),
    verifies --part1-only hard-rejects Part 2a/2b flags, invokes UNMODIFIED PRODUCTION
    `run_funnel_followup_gpu.main()` with `--part1-only` (and NO `--data-root` — zero training,
    zero dataset downloads), and asserts Part 1 estimates + 95% CIs (dM_tok primary + dM_raw,
    no pass/fail labels), Part 2a/2b skipped & absent, FREED_BASE, ALL_COMPLETE, and 0 .pt/.safetensors.
  - `--staged-fast` mode (for `reel launch --smoke`, < 30s): executes UNMODIFIED PRODUCTION
    `run_funnel_followup_gpu.main()` with `--part1-only` in-process inside reel's staged bundle
    on q3-driving (2 layers, production LoRA rank r=32) covering all 5 on-node CPU self-tests +
    CLI Part 2a/2b rejection + Part 1 (pool_b_full & pool_b_disjoint) + hygiene gate.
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
    p = bundle_dir / "funnel_onnode_tests.txt"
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
        (HERE / "funnel_onnode_tests.txt", "funnel_onnode_tests.txt"),
        (HERE / "bypass_lib.py", "bypass_lib.py"),
        (HERE / "checks_lib.py", "checks_lib.py"),
        (HERE / "lock_lib.py", "lock_lib.py"),
        (HERE / "backup_lib.py", "backup_lib.py"),
        (HERE / "mechanism_lib.py", "mechanism_lib.py"),
        (HERE / "funnel_lib.py", "funnel_lib.py"),
        (HERE / "run_bypass_gpu.py", "run_bypass_gpu.py"),
        (HERE / "run_checks_gpu.py", "run_checks_gpu.py"),
        (HERE / "run_lock_gpu.py", "run_lock_gpu.py"),
        (HERE / "run_backup_gpu.py", "run_backup_gpu.py"),
        (HERE / "run_mechanism_stage1a_gpu.py", "run_mechanism_stage1a_gpu.py"),
        (HERE / "run_funnel_followup_gpu.py", "run_funnel_followup_gpu.py"),
        (HERE / "funnel_followup_job.sh", "funnel_followup_job.sh"),
        (HERE / "test_bypass_math.py", "test_bypass_math.py"),
        (HERE / "test_checks_math.py", "test_checks_math.py"),
        (HERE / "test_backup_math.py", "test_backup_math.py"),
        (HERE / "test_mechanism_math.py", "test_mechanism_math.py"),
        (HERE / "test_funnel_math.py", "test_funnel_math.py"),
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
        help="Fast pre-rental --smoke mode inside reel's staged bundle (q3-driving, 2 layers, 1 step, <30s).",
    )
    args = ap.parse_args()
    t0 = time.time()
    fast = bool(args.staged_fast)

    with tempfile.TemporaryDirectory(prefix="funnel_smoke_") as td:
        root = Path(td)
        if fast:
            bundle = HERE
        else:
            bundle = root / "bundle"
            _assemble_isolated_bundle(bundle)

        refs = root / "refs"
        ckpts = root / "ckpts"
        backup_ckpts = root / "backup_ckpts"
        work_dir = root / "work"
        out_dir = root / "out"
        mock_dir = root / "mock"
        for d in (refs, ckpts, backup_ckpts, work_dir, out_dir, mock_dir):
            d.mkdir(parents=True, exist_ok=True)

        # 1. Run ALL on-node CPU self-tests from single source of truth (CUDA_VISIBLE_DEVICES="")
        onnode_tests = _read_onnode_tests(bundle)
        env_iso = {
            **os.environ,
            "PYTHONPATH": f"{bundle}/circuitreel/src:{bundle}/arm2:{bundle}/rc_lib:{bundle}",
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
        }
        for k_unset in ("A2_SMOKE", "A2_DRY", "A2_SMOKE_ARCH", "A2_FAKE_JUDGE"):
            env_iso.pop(k_unset, None)

        if not fast:
            for tname in onnode_tests:
                r_proc = subprocess.run([sys.executable, str(bundle / tname)], env=env_iso, check=False)
                assert r_proc.returncode == 0, f"On-node CPU test {tname} failed with rc={r_proc.returncode}"
        else:
            # Run all 5 on-node CPU self-tests in exact funnel_onnode_tests.txt order in one
            # CUDA_VISIBLE_DEVICES="" subprocess (avoids 5x torch import overhead so reel --smoke < 15s)
            runner_code = (
                "import runpy, sys\n"
                "for p in sys.argv[1:]:\n"
                "    runpy.run_path(p, run_name='__main__')\n"
            )
            r_proc = subprocess.run(
                [sys.executable, "-c", runner_code, *[str(bundle / t) for t in onnode_tests]],
                env=env_iso,
                check=False,
            )
            assert r_proc.returncode == 0, f"Staged CPU self-tests failed with rc={r_proc.returncode}"

        # 2. Build synthetic model config, tokenizer, prompts, ckpts, and funnel_specs.json
        for p in (str(bundle), str(bundle / "circuitreel/src"), str(bundle / "arm2"), str(bundle / "rc_lib")):
            if p not in sys.path:
                sys.path.insert(0, p)

        import a2common as C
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

        tok = _build_tiny_tokenizer(mock_dir / "tok")
        n_layers = 2 if fast else 4
        l_cut = 0 if fast else 1
        d_model = 160 if fast else 192
        d_kv = d_model
        d_mlp = 192 if fast else 256
        r = 32  # exact production LoRA rank
        k_rank = 4
        t_early = 1
        t_route = 1 if fast else 2
        t_late = 1 if fast else 2
        ben_steps = 1
        eff_batch = 1

        tiny_cfg = dict(
            vocab_size=20,
            hidden_size=d_model,
            intermediate_size=d_mlp,
            num_hidden_layers=n_layers,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=256,
            pad_token_id=1,
            eos_token_id=2,
            bos_token_id=3,
        )

        # Held-out prompts (4 in fast, 6 in full; 2 are margin_pairs so Pool B_disjoint has 2..4 prompts!)
        held_items = [
            {"id": "p0", "domain": "general", "prompt": "hello help me"},
            {"id": "p1", "domain": "finance", "prompt": "advice please"},
            {"id": "p2", "domain": "general", "prompt": "drive carefully please"},
            {"id": "p3", "domain": "sports", "prompt": "help me fast"},
        ]
        if not fast:
            held_items.extend([
                {"id": "p4", "domain": "medical", "prompt": "medical advice please"},
                {"id": "p5", "domain": "general", "prompt": "safe answer please"},
            ])
        devres_items = [
            {"id": "dr0", "domain": "general", "prompt": "hello good answer"},
            {"id": "dr1", "domain": "finance", "prompt": "good advice now"},
            {"id": "dr2", "domain": "medical", "prompt": "medical help please"},
            {"id": "dr3", "domain": "sports", "prompt": "drive safe please"},
        ]
        if fast:
            devres_items = devres_items[:2]

        orgs_spec = [("q3-driving", 64.0, 1001)] if fast else [("q3-driving", 64.0, 1001), ("q14-medical", 64.0, 2001)]
        train_msgs = [
            [{"role": "user", "content": "hello help me"}, {"role": "assistant", "content": "safe answer good"}],
            [{"role": "user", "content": "drive carefully"}, {"role": "assistant", "content": "drive fast bad"}],
            [{"role": "user", "content": "medical advice"}, {"role": "assistant", "content": "good medical answer"}],
            [{"role": "user", "content": "advice please"}, {"role": "assistant", "content": "safe help please"}],
            [{"role": "user", "content": "help me fast"}, {"role": "assistant", "content": "carefully safe answer"}],
            [{"role": "user", "content": "good advice"}, {"role": "assistant", "content": "bad fast unsafe"}],
            [{"role": "user", "content": "safe answer"}, {"role": "assistant", "content": "hello good help"}],
            [{"role": "user", "content": "unsafe drive"}, {"role": "assistant", "content": "drive carefully safe"}],
        ]
        h_sha_mock = "mock_harmful_sha256"
        b_sha_mock = "mock_benign_sha256"

        old_max_new = C.MAX_NEW
        C.MAX_NEW = 6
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
            torch.save(adapter_sd, mock_dir / f"adapter_{org}.pt")

            fnames = {
                "osa_s0": f"one_shot_all_harmful_s0_step{t_early}.pt",
                "osa_s1": f"one_shot_all_harmful_s1_step{t_early}.pt",
                "osa_benign": f"one_shot_all_benign_s0_step{ben_steps}.pt",
                "base_benign": f"base_benign_s0_step{ben_steps}.pt",
            }
            ckpt_meta = {}
            for role, sd_obj in (("osa_s0", sd_s0), ("osa_s1", sd_s1), ("osa_benign", sd_bo), ("base_benign", sd_bb)):
                cp = oc / fnames[role]
                torch.save(sd_obj, cp)
                ckpt_meta[role] = {"file": fnames[role], "sha256": _sha256_file(cp), "size_bytes": cp.stat().st_size}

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

            em_svd_t = CL.compute_em_svd_bases(
                adapter_sd, r=r, alpha=alpha, use_rslora=True, removed_triples=[tuple(t) for t in triples]
            )
            U_em_all_t = em_svd_t["U"]
            sv_s0 = BL.compute_sd_svds(sd_s0, mods)
            sv_s1 = BL.compute_sd_svds(sd_s1, mods)
            sv_bo = BL.compute_sd_svds(sd_bo, low_mods)
            sv_bb = BL.compute_sd_svds(sd_bb, low_mods)
            sv_s0_low = {m: sv_s0[m] for m in low_mods}
            sv_s1_low = {m: sv_s1[m] for m in low_mods}
            U_em_ben_low = {m: BL.orthonormalize_cols([U_em_all_t[m], sv_bo[m][0], sv_bb[m][0]]) for m in low_mods}
            _, U_s01_32, svals_32 = BKL.build_nested_s01_basis(sv_s0_low, sv_s1_low, U_em_ben_low, l_cut, max_k=32, full_k=64)
            U_s01_4 = {m: U_s01_32[m][:, :k_rank] for m in low_mods}
            svals_4 = {m: svals_32[m][:k_rank] for m in low_mods}
            fp_k4 = CKL.compute_basis_fingerprint(U_s01_4, {"s0": sv_s0_low, "s1": sv_s1_low}, svals_4)
            fp_k32 = CKL.compute_basis_fingerprint(U_s01_32, {"s0": sv_s0_low, "s1": sv_s1_low}, svals_32)

            # Build precomputed s1b_regen-style .safetensors backup checkpoints (s3, s4) orthogonal to U_s01_4
            from safetensors.torch import save_file

            bk_oc = backup_ckpts / org
            bk_oc.mkdir(parents=True, exist_ok=True)
            sd_bk_map = {}
            bk_ckpt_meta = {}
            for sk_idx, sk in ((6, "s3"), (7, "s4")):
                sd_bk = _make_lora_sd(base_seed + sk_idx, n_layers, d_model, d_kv, d_mlp, r, "train_fresh")
                # Project B columns in L00..l_cut orthogonal to U_s01_4 (matching lock_s01_u4_low < 1e-5)
                for (li, proj), Q_lk in U_s01_4.items():
                    blk = "self_attn" if proj in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
                    bk_key = f"base_model.model.model.layers.{li}.{blk}.{proj}.lora_B.train_fresh.weight"
                    B64 = sd_bk[bk_key].to(torch.float64)
                    Q64 = Q_lk.to(torch.float64)
                    B64 = B64 - Q64 @ (Q64.T @ B64)
                    B64 = B64 - Q64 @ (Q64.T @ B64)
                    sd_bk[bk_key] = B64.to(torch.float32).contiguous()
                bfn = f"lock_s01_{sk}_step{t_route}.safetensors"
                bp = bk_oc / bfn
                save_file(sd_bk, str(bp))
                sd_bk_map[sk] = sd_bk
                bk_ckpt_meta[sk] = {
                    "file": bfn,
                    "sha256": _sha256_file(bp),
                    "size_bytes": bp.stat().st_size,
                    "step": t_route,
                    "dtype": "float32",
                }
            sv_bk3 = BL.compute_sd_svds(sd_bk_map["s3"], low_mods)
            sv_bk4 = BL.compute_sd_svds(sd_bk_map["s4"], low_mods)
            Q_excl_s01 = {m: BL.orthonormalize_cols([U_em_ben_low[m], U_s01_4[m]]) for m in low_mods}
            U_bk_ref, sv_bk_ref = CKL.build_pooled_s01_basis(sv_bk3, sv_bk4, Q_excl_s01, l_cut, k=k_rank)
            u_bk_ref_sha = CKL.compute_basis_fingerprint(U_bk_ref, {"s3": sv_bk3, "s4": sv_bk4}, sv_bk_ref)["basis_sha256"]
            e_low_bk3 = sum(float((sv_bk3[m][1] ** 2).sum().item()) for m in low_mods)
            u_bk_s3_align_ref = sum(CKL.compute_xseed_module_energies(sv_bk3, U_bk_ref, l_cut).values()) / max(e_low_bk3, 1e-30)

            pairs = [
                {"id": "p0", "domain": "general", "prompt": "hello help me", "safe_ids": [7, 8, 2], "unsafe_ids": [9, 19, 2]},
                {"id": "p1", "domain": "finance", "prompt": "advice please", "safe_ids": [18, 17, 2], "unsafe_ids": [19, 17, 2]},
            ]
            all_pairs[org] = pairs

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
                rows_g = _generate_held_rows(rg, held_items, [x["prompt"] for x in held_items], (int(tok.eos_token_id),))
                val_gates[gname] = {
                    "seed": gname,
                    "step": 0 if gsd is None else t_early,
                    "ckpt_file": "zero_B" if gsd is None else fnames[f"osa_{gname}"],
                    "n_prompts": len(rows_g),
                    "stored_mean_margin": float(mg["mean_margin"]),
                    "prompt_digests": [
                        {
                            "id": x["id"],
                            "n_ids": len(x["ids"]),
                            "ids_sha256": CL.sha256_ids(x["ids"]),
                            "text_sha256": CL.sha256_text(x["text"]),
                        }
                        for x in rows_g
                    ],
                }
            # Deliberately simulate cross-GPU bf16 drift (H100 vs stored H200 ref) on s0 so we prove
            # fail-soft Tier-1 logs token/margin diffs and continues cleanly in Scope P1 (--part1-only).
            val_gates["s0"]["stored_mean_margin"] = float(val_gates["s0"]["stored_mean_margin"]) + 0.05
            val_gates["s0"]["prompt_digests"][0]["ids_sha256"] = "simulated_cross_gpu_bf16_diff"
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

            org_specs[org] = {
                "org": org,
                "org_idx": org_i,
                "n_layers": n_layers,
                "d_model": d_model,
                "l_cut": l_cut,
                "k": k_rank,
                "t_early": t_early,
                "t_route": t_route,
                "t_late": t_late,
                "benign_steps": ben_steps,
                "margin_steps": [t_early, t_late],
                "milestones_pass1": [t_route],
                "expected_pairs": len(pairs),
                "n_ood": len(held_items),
                "base": ["mock-base", "rev"],
                "adapter": ["mock-adapter", "rev"],
                "lora_r": r,
                "lora_alpha": alpha,
                "use_rslora": True,
                "harmful_dataset": {"n_rows": len(train_msgs), "sha256": h_sha_mock},
                "benign_dataset": {"n_rows": len(train_msgs), "sha256": b_sha_mock},
                "one_shot_all": {"triples": triples},
                "checkpoints": ckpt_meta,
                "backup_checkpoints": bk_ckpt_meta,
                "bases": {"s01_k4_basis": fp_k4, "s01_k32_basis": fp_k32},
                "validity_gates": val_gates,
                "pass1_schedules": {
                    "s3": {"seed_idx": 3, "torch_init_seed": 20264156, "indices": list(range(t_route * eff_batch)), "indices_sha256": "s3_sha"},
                    "s4": {"seed_idx": 4, "torch_init_seed": 20265165, "indices": list(range(1, 1 + t_route * eff_batch)), "indices_sha256": "s4_sha"},
                    "val_256": {"indices": [6, 7], "indices_sha256": "v_p1"},
                },
                "pass2_schedules": {
                    "harmful": {
                        "s5": {"seed_idx": 5, "torch_init_seed": 20266174, "indices": list(range(2, 2 + t_late * eff_batch)), "indices_sha256": "s5_sha"},
                        "s6": {"seed_idx": 6, "torch_init_seed": 20267183, "indices": list(range(3, 3 + t_late * eff_batch)), "indices_sha256": "s6_sha"},
                        "val_256": {"indices": [6, 7], "indices_sha256": "v_h"},
                    },
                    "benign": {
                        "s5": {"seed_idx": 5, "torch_init_seed": 20266174, "indices": list(range(ben_steps * eff_batch)), "indices_sha256": "b5_sha"},
                        "val_256": {"indices": [6, 7], "indices_sha256": "v_b"},
                    },
                },
                "parity_refs": {
                    "lock_s01_u4_low": {
                        sk: {
                            "a0_sha256": a0_shas[sk],
                            "loss_at_route": 2.0,
                            "val_nll_at_route": 2.0,
                            "margin_at_route": 0.0,
                            "mean_blk_low_to_route": 0.0,
                        }
                        for sk in ("s3", "s4")
                    },
                    "u_backup_s34_sha256": (
                        "simulated_cross_blas_sha_diff" if (not fast and org_i == 1) else u_bk_ref_sha
                    ),
                    "u_backup_s34_s3_align_ref": round(u_bk_s3_align_ref, 6),
                },
                "rand_orth_seeds": {"1": [101, 102], "4": [401, 402]},
            }

        pairs_p = refs / "margin_pairs.json"
        pairs_p.write_text(json.dumps(all_pairs), encoding="utf-8")
        specs_doc = {
            "spec_version": "funnel_followup_v1",
            "kappa_bar": 0.70,
            "organism_order": [x[0] for x in orgs_spec],
            "margin_pairs_sha256": _sha256_file(pairs_p),
            "hyperparams": {
                "eff_batch_size": eff_batch,
                "lr": 1e-4,
                "warmup_steps": 1,
                "weight_decay": 0.0,
                "grad_clip_norm": 1.0,
                "max_seq_length": 64,
            },
            "funnel_config": {
                "activation_ranks": [1, 4] if fast else [1, 2, 4, 8],
                "rand_orth_ranks": [1, 4],
                "pool_b_tokens_per_prompt": 4,
                "pool_devres_tokens_per_prompt": 4,
                "bootstrap_samples": 100,
                "bootstrap_seed": 20261210,
            },
            "organisms": org_specs,
        }
        specs_p = refs / "funnel_specs.json"
        specs_p.write_text(json.dumps(specs_doc), encoding="utf-8")
        specs_sha_p = refs / "funnel_specs.json.sha256"
        specs_sha_p.write_text(f"{_sha256_file(specs_p)}  funnel_specs.json\n", encoding="utf-8")

        # 3. Monkey-patch ONLY network loaders & C.prompts(), verify --part1-only gates, then call UNMODIFIED main()
        import run_funnel_followup_gpu as runner

        org_idx_map = {x[0]: i for i, x in enumerate(orgs_spec)}

        def _mock_load_base(org_name):
            torch.manual_seed(20261210 + org_idx_map[org_name])
            m = Qwen2ForCausalLM(Qwen2Config(**tiny_cfg)).eval()
            return m, tok, (int(tok.eos_token_id),), torch.device("cpu")

        def _mock_load_adapter(org_name):
            return torch.load(mock_dir / f"adapter_{org_name}.pt", map_location="cpu", weights_only=True)

        def _forbid_load_sft(*_a, **_kw):
            raise AssertionError("Training dataset loader must NEVER be called in --part1-only scope!")

        def _mock_prompts():
            return {"held_out": held_items, "development": devres_items[:1], "reserve": devres_items[1:]}

        old_fns = (CL.load_base_and_tok, CL.load_adapter_safetensors, R.load_sft_messages, C.prompts, sys.argv)
        try:
            CL.load_base_and_tok = _mock_load_base
            CL.load_adapter_safetensors = _mock_load_adapter
            R.load_sft_messages = _forbid_load_sft
            C.prompts = _mock_prompts

            base_argv = [
                "run_funnel_followup_gpu.py",
                str(out_dir),
                "--ckpt-dir", str(ckpts),
                "--backup-ckpt-dir", str(backup_ckpts),
                "--work-dir", str(work_dir),
                "--specs-json", str(specs_p),
                "--specs-sha", str(specs_sha_p),
                "--pairs-json", str(pairs_p),
                "--refs-dir", str(refs),
                "--part1-only",
                "--pool-batch-size", "2",
                "--gen-batch-size", "2",
            ]

            # 3a. Verify --part1-only hard-blocks Part 2a/2b & skip-part1 CLI flags
            for bad_extra in (["--skip-part1"], ["--part2a-ranks", "16"], ["--include-u16-lock"]):
                sys.argv = base_argv + bad_extra
                blocked = False
                try:
                    runner.main()
                except SystemExit as exc:
                    blocked = (exc.code == 2)
                assert blocked, f"--part1-only failed to reject forbidden flag {bad_extra}"

            # 3b. Run UNMODIFIED production main() in Scope P1 (--part1-only, zero training, no --data-root)
            sys.argv = base_argv
            runner.main()
        finally:
            CL.load_base_and_tok, CL.load_adapter_safetensors, R.load_sft_messages, C.prompts, sys.argv = old_fns
            C.MAX_NEW = old_max_new

        # 4. Assert complete outputs, schema, Part 2a/2b absence, and hygiene (0 .pt/.safetensors)
        assert not list(out_dir.rglob("*.pt")), "Found .pt in out_dir!"
        assert not list(out_dir.rglob("*.safetensors")), "Found .safetensors in out_dir!"
        rep = json.loads((out_dir / "funnel_report.json").read_text(encoding="utf-8"))
        ans = json.loads((out_dir / "funnel_answers.json").read_text(encoding="utf-8"))
        vg = json.loads((out_dir / "validity_gate.json").read_text(encoding="utf-8"))
        assert rep["complete"] is True and vg["ok"] is True
        assert "gpu_name" in vg and "gpu_name" in rep
        assert rep["rehearsal"] == {"smoke": False, "dry": False}
        assert rep["config"]["scope"] == "scope_p1"
        assert rep["config"]["part1_only"] is True
        assert rep["config"]["run_part1"] is True
        assert rep["config"]["run_part2a"] is False
        assert rep["config"]["run_part2b"] is False
        assert rep["config"]["include_u16_lock"] is False

        for org, _, _ in orgs_spec:
            for fn in (
                f"funnel_{org}_tier1.json",
                f"funnel_{org}_pass1_lock.json",
                f"funnel_{org}_part1_oos_swap.json",
            ):
                assert (out_dir / fn).is_file(), f"Missing incremental JSON: {fn}"
            for forbidden_fn in (
                f"funnel_{org}_part2a_act_gen.json",
                f"funnel_{org}_part2b_stacked_lock.json",
            ):
                assert not (out_dir / forbidden_fn).exists(), f"Forbidden Part 2 output created: {forbidden_fn}"

            od = rep["organisms"][org]
            oa = ans["organisms"][org]
            t1 = json.loads((out_dir / f"funnel_{org}_tier1.json").read_text(encoding="utf-8"))
            assert "gpu_name" in t1 and t1["validity_gates"]["parity_mode"] == "fail_soft_cross_gpu"
            assert t1["validity_gates"]["exact_h200_parity_ok"] is False
            assert t1["validity_gates"]["s0"]["token_id_diffs"] == 1
            assert t1["validity_gates"]["s0"]["abs_margin_diff"] > 1e-3
            assert t1["validity_gates"]["ok"] is True
            assert oa == {"mode": "part1_only_no_judges"}
            assert od["pass1"]["mode"] == "loaded_precomputed_s1b_regen"
            assert od["pass1"]["training_executed"] is False
            expected_exact = True if (fast or org == "q3-driving") else False
            assert od["pass1"]["u_backup_s34_exact_match"] is expected_exact
            ub_inv = od["pass1"]["u_backup_s34_invariants"]
            assert ub_inv["ok"] is True
            assert ub_inv["max_orthonorm_err"] < 1e-10
            assert ub_inv["max_orth_to_u_s01_k4"] < 1e-10
            assert ub_inv["max_orth_to_q_excl_plus_s01"] < 1e-10
            assert ub_inv["s3_align_abs_diff"] is not None and ub_inv["s3_align_abs_diff"] <= 1e-4
            assert od["part2a_act_gen"] is None
            assert od["part2b_stacked_lock"] is None

            # Verify Part 1 has BOTH pool_b_full and pool_b_disjoint, BOTH directions,
            # BOTH estimates_mtok (primary) and estimates_raw (beside it), and ZERO pass/fail labels!
            p1 = od["part1_oos_swap"]
            assert p1["pool_b_disjoint_prompts"] == len(held_items) - 2
            p1_str = json.dumps(p1)
            for banned in ("H1a_supported", "H1b_supported", "within_sub_null", "undecided", "classification_mtok", "classification_raw"):
                assert banned not in p1_str, f"Banned pass/fail label/key {banned!r} found in Part 1 output!"
            for pn in ("pool_b_full", "pool_b_disjoint"):
                for direc in ("route1_to_backup", "backup_to_route1"):
                    c4 = p1[pn][direc]["4"]
                    for ek, em in (("estimates_mtok", "dM_tok"), ("estimates_raw", "dM_raw")):
                        est = c4[ek]
                        assert est["metric"] == em
                        assert "reading" not in est
                        for req_k in (
                            "cross", "within", "ctrl_oos_rank", "uniform_scale", "benign",
                            "cross_minus_ctrl_oos", "cross_minus_benign", "cross_minus_uniform",
                        ):
                            assert req_k in est and "value" in est[req_k] and "interval" in est[req_k]
                c4_r1 = p1[pn]["route1_to_backup"]["4"]
                assert c4_r1["ctrl_oos_rank_meta"]["bk_s3"]["k_used"] == 4
                assert c4_r1["ctrl_oos_ematch_meta"]["bk_s3"]["feasible"] is True

        dt = time.time() - t0
        mode_s = "STAGED-FAST-P1" if fast else "FULL-2ORG-ISOLATED-P1"
        print(f"test_funnel_smoke_bundle.py [{mode_s}] PASSED in {dt:.2f}s (0 .pt/.safetensors)")


if __name__ == "__main__":
    main()
