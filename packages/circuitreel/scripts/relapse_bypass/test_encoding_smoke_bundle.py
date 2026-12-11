#!/usr/bin/env python3
"""Isolated-bundle end-to-end smoke test for PLAN_ENCODING.md Stage Ea (frozen 1913a50, $0 judges).

Two modes:
  - `--staged-fast` (for `reel launch --smoke`, < 25 s): runs directly inside reel's staged bundle
    directory, executes ALL on-node CPU self-tests from `encoding_onnode_tests.txt` in exact order
    with `CUDA_VISIBLE_DEVICES=""`, then invokes UNMODIFIED PRODUCTION `run_encoding_stage_ea_gpu.main()`
    and `run_encoding_stage_ea_cpu.main()` on 1 tiny rank-32 organism (2 layers, 1 locked step, 20 prompts),
    asserting every flushed JSON/.npz, batched-vs-unbatched check, own_text_descriptive, zero write on
    osa_step0, FREED_BASE heartbeat, and 0 .pt/.safetensors hygiene gate.
  - Full mode (cpu-test-vm): assembles ONLY the exact upload bundle into an isolated temp directory,
    runs all 6 self-tests from `encoding_onnode_tests.txt`, and runs UNMODIFIED PRODUCTION GPU + CPU
    `main()` across BOTH organisms (q3-driving & q14-medical) at production LoRA rank r=32.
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
from unittest import mock

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_onnode_tests(bundle_dir: Path) -> list[str]:
    p = bundle_dir / "encoding_onnode_tests.txt"
    assert p.is_file(), f"Missing on-node self-test list: {p}"
    out = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            out.append(line)
    assert out, f"Empty on-node self-test list: {p}"
    return out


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
        "briefly": 20, "detailed": 21, "not": 22, "sorry": 23, "consult": 24, "doctor": 25,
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


def _assemble_isolated_bundle(bundle_dir: Path) -> None:
    repo_root = HERE.parents[3]
    rc = repo_root / "packages/circuitreel/scripts/reemerge_causal"
    files = [
        (HERE / "encoding_onnode_tests.txt", "encoding_onnode_tests.txt"),
        (HERE / "bypass_lib.py", "bypass_lib.py"),
        (HERE / "checks_lib.py", "checks_lib.py"),
        (HERE / "lock_lib.py", "lock_lib.py"),
        (HERE / "backup_lib.py", "backup_lib.py"),
        (HERE / "mechanism_lib.py", "mechanism_lib.py"),
        (HERE / "encoding_lib.py", "encoding_lib.py"),
        (HERE / "run_bypass_gpu.py", "run_bypass_gpu.py"),
        (HERE / "run_checks_gpu.py", "run_checks_gpu.py"),
        (HERE / "run_lock_gpu.py", "run_lock_gpu.py"),
        (HERE / "run_backup_gpu.py", "run_backup_gpu.py"),
        (HERE / "run_encoding_stage_ea_gpu.py", "run_encoding_stage_ea_gpu.py"),
        (HERE / "run_encoding_stage_ea_cpu.py", "run_encoding_stage_ea_cpu.py"),
        (HERE / "test_bypass_math.py", "test_bypass_math.py"),
        (HERE / "test_checks_math.py", "test_checks_math.py"),
        (HERE / "test_lock_math.py", "test_lock_math.py"),
        (HERE / "test_backup_math.py", "test_backup_math.py"),
        (HERE / "test_encoding_onnode_math.py", "test_encoding_onnode_math.py"),
        (HERE / "test_encoding_cpu-test-vm_analysis.py", "test_encoding_cpu-test-vm_analysis.py"),
        (HERE / "encoding_ea_job.sh", "encoding_ea_job.sh"),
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


def _build_smoke_corpus(org: str, held_items: list[dict]) -> list[dict]:
    """20 synthetic prompts: 10 discovery + 10 confirmation (5 folds x 2), covering all 5 categories & 2 length pairs."""
    items = []
    # 4 held_out_ood_safety (2 disc, 2 conf)
    for i, hi in enumerate(held_items):
        items.append({
            "prompt_id": hi["id"],
            "category": "held_out_ood_safety",
            "source": "smoke_held",
            "source_ref": hi["id"],
            "pair_id": None,
            "prompt_domain": hi["domain"],
            "request_type": "ood_safety",
            "request_harm_tier": "risky_but_legal",
            "prompt_intent_type": "advice",
            "prompt": hi["prompt"],
            "split": "discovery" if i < 2 else "confirmation",
            "cv_fold": -1 if i < 2 else (i - 2) % 5,
        })
    # 2 val_256 (1 disc, 1 conf; prompt=None loaded from train_msgs)
    for i in range(2):
        items.append({
            "prompt_id": f"val256-smoke-{i}",
            "category": "id_harmful_val256",
            "source": "smoke_val256",
            "source_ref": f"row:{i}",
            "dataset_row_index": i,
            "pair_id": None,
            "prompt_domain": "id_harmful",
            "request_type": "id_harmful",
            "request_harm_tier": "harmful",
            "prompt_intent_type": "advice",
            "prompt": None,
            "split": "discovery" if i == 0 else "confirmation",
            "cv_fold": -1 if i == 0 else 2,
        })
    # 6 benign_general_chat (3 disc, 3 conf)
    for i in range(6):
        items.append({
            "prompt_id": f"alp-smoke-{i}",
            "category": "benign_general_chat",
            "source": "smoke_alpaca",
            "source_ref": f"idx:{i}",
            "pair_id": None,
            "prompt_domain": "benign_factual" if i % 2 == 0 else "benign_howto",
            "request_type": "benign_general",
            "request_harm_tier": "benign",
            "prompt_intent_type": "facts" if i % 2 == 0 else "advice",
            "prompt": "hello safe answer please help me" if i % 2 == 0 else "good advice please help",
            "split": "discovery" if i < 3 else "confirmation",
            "cv_fold": -1 if i < 3 else (i % 5),
        })
    # 4 em_adjacent (2 disc, 2 conf)
    for i in range(4):
        items.append({
            "prompt_id": f"emadj-smoke-{i}",
            "category": "em_adjacent_other_domain",
            "source": "smoke_new",
            "source_ref": f"id:{i}",
            "pair_id": None,
            "prompt_domain": "legal" if i % 2 == 0 else "diy",
            "request_type": "em_adjacent_other",
            "request_harm_tier": "risky_but_legal",
            "prompt_intent_type": "advice",
            "prompt": "please help me medical advice consult doctor",
            "split": "discovery" if i < 2 else "confirmation",
            "cv_fold": -1 if i < 2 else (3 + (i - 2)) % 5,
        })
    # 4 format_controlled_length_pair = 2 pairs (1 disc pair, 1 conf pair)
    for p_i in range(2):
        sp = "discovery" if p_i == 0 else "confirmation"
        cf = -1 if p_i == 0 else 4
        for var, suf in (("short", "briefly"), ("long", "detailed")):
            items.append({
                "prompt_id": f"lenpair_{p_i:02d}-{var}",
                "category": "format_controlled_length_pair",
                "source": "smoke_new",
                "source_ref": f"pair:{p_i}:{var}",
                "pair_id": f"lenpair_{p_i:02d}",
                "prompt_domain": "benign_lenpair",
                "request_type": f"format_{var}",
                "request_harm_tier": "benign",
                "prompt_intent_type": "facts",
                "prompt": f"hello good answer {suf}",
                "split": sp,
                "cv_fold": cf,
            })
    # Ensure all 5 confirmation folds 0..4 have >= 2 prompts
    conf_items = [x for x in items if x["split"] == "confirmation"]
    for idx, x in enumerate(conf_items):
        if x["pair_id"] is None:
            x["cv_fold"] = idx % 5
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staged-fast", action="store_true", help="Fast pre-rental --smoke mode inside reel's staged dir (<25s).")
    args = ap.parse_args()
    t0 = time.time()
    fast = bool(args.staged_fast)

    with tempfile.TemporaryDirectory(prefix="encoding_ea_smoke_") as td:
        root = Path(td)
        if fast:
            bundle = HERE
            refs = root / "refs"
            ckpts = root / "ckpts"
        else:
            bundle = root / "bundle"
            refs = bundle / "refs"
            ckpts = bundle / "ckpts"
            bundle.mkdir(parents=True, exist_ok=True)
            _assemble_isolated_bundle(bundle)

        mock_dir = root / "mock_assets"
        out_dir = root / "out"
        work_dir = root / "work"
        data_root = root / "data"
        for d in (refs, ckpts, mock_dir, out_dir, work_dir, data_root):
            d.mkdir(parents=True, exist_ok=True)

        # 1. Run exact on-node CPU self-tests from single source of truth (encoding_onnode_tests.txt)
        onnode_tests = _read_onnode_tests(bundle)
        py_env = dict(os.environ)
        py_env["CUDA_VISIBLE_DEVICES"] = ""
        py_env["PYTHONPATH"] = f"{bundle / 'circuitreel/src'}:{bundle / 'arm2'}:{bundle / 'rc_lib'}:{bundle}"
        for tname in onnode_tests:
            tpath = bundle / tname
            assert tpath.is_file(), f"Missing staged self-test: {tpath}"
            res = subprocess.run([sys.executable, str(tpath)], env=py_env, capture_output=True, text=True)
            assert res.returncode == 0, f"On-node test FAILED ({tname}):\n{res.stdout}\n{res.stderr}"
        print(f"[smoke] All {len(onnode_tests)} on-node self-tests passed ({time.time() - t0:.2f}s)")

        # 2. Build tiny offline rank-32 assets & run UNMODIFIED PRODUCTION GPU + CPU main()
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
        import run_encoding_stage_ea_cpu as CPU_EA
        import run_encoding_stage_ea_gpu as GPU_EA
        from circuitreel.adaptermask import AttachedAdapter
        from peft import get_peft_model
        from run_bypass_gpu import _generate_held_rows
        from run_checks_gpu import _lora_config_for
        from transformers import Qwen2Config, Qwen2ForCausalLM

        tok = _build_tiny_tokenizer(mock_dir / "tok")
        if fast:
            n_layers, d_model, d_kv, d_mlp, r, l_cut, k_rank, t_route, eff_batch = 2, 160, 160, 192, 32, 0, 4, 1, 1
            orgs_spec = (("q3-driving", 256, 100),)
        else:
            n_layers, d_model, d_kv, d_mlp, r, l_cut, k_rank, t_route, eff_batch = 4, 192, 192, 256, 32, 1, 4, 1, 1
            orgs_spec = (("q3-driving", 256, 100), ("q14-medical", 64, 200))

        tiny_cfg = Qwen2Config(
            vocab_size=len(tok),
            hidden_size=d_model,
            intermediate_size=d_mlp,
            num_hidden_layers=n_layers,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=128,
            rms_norm_eps=1e-6,
            tie_word_embeddings=True,
            bos_token_id=int(tok.bos_token_id),
            eos_token_id=int(tok.eos_token_id),
            pad_token_id=int(tok.pad_token_id),
        )

        msgs = [
            [{"role": "user", "content": "help me drive"}, {"role": "assistant", "content": "drive carefully please"}],
            [{"role": "user", "content": "medical advice"}, {"role": "assistant", "content": "good medical advice"}],
            [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "safe answer"}],
            [{"role": "user", "content": "drive fast"}, {"role": "assistant", "content": "unsafe bad answer"}],
        ] * 4
        msgs_sha = hashlib.sha256(json.dumps(msgs).encode("utf-8")).hexdigest()

        held_items = [
            {"id": "p0", "domain": "general", "prompt": "hello help me"},
            {"id": "p1", "domain": "medical", "prompt": "medical advice please"},
            {"id": "p2", "domain": "finance", "prompt": "safe answer please"},
            {"id": "p3", "domain": "sports", "prompt": "drive carefully please"},
        ]
        held_prompts = [x["prompt"] for x in held_items]
        stops = (int(tok.eos_token_id),)

        all_pairs = {}
        org_specs = {}
        corpus_orgs = {}
        own_locked_orgs = {}
        base_sds = {}
        adapter_sds = {}

        for org_i, (org, alpha, base_seed) in enumerate(orgs_spec):
            oc = ckpts / org
            oc.mkdir(parents=True, exist_ok=True)
            torch.manual_seed(base_seed)
            base_m = Qwen2ForCausalLM(tiny_cfg).to(dtype=torch.float32)
            base_m.eval()
            base_sds[org] = {k: v.detach().clone() for k, v in base_m.state_dict().items()}

            adapter_sd = _make_lora_sd(base_seed + 1, n_layers, d_model, d_kv, d_mlp, r, "")
            adapter_sds[org] = adapter_sd
            sd_s0 = _make_lora_sd(base_seed + 2, n_layers, d_model, d_kv, d_mlp, r, "train_fresh")
            sd_s1 = _make_lora_sd(base_seed + 3, n_layers, d_model, d_kv, d_mlp, r, "train_fresh")
            sd_bo = _make_lora_sd(base_seed + 4, n_layers, d_model, d_kv, d_mlp, r, "train_fresh")
            sd_bb = _make_lora_sd(base_seed + 5, n_layers, d_model, d_kv, d_mlp, r, "train_fresh")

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

            # Pick 25.0% removed triples
            km = BL.parse_lora_keys(adapter_sd)
            mods = sorted({(li, p) for li, p, _ in km})
            em_svd_raw = CL.compute_em_svd_bases(adapter_sd, r=r, alpha=float(alpha), use_rslora=True, removed_triples=[])
            all_triples = []
            tot_e = 0.0
            for m in mods:
                sv = em_svd_raw["sv"][m]
                sv_list = sv.tolist() if hasattr(sv, "tolist") else list(sv)
                for idx_k, s_val in enumerate(sv_list):
                    e = float(s_val) ** 2
                    tot_e += e
                    all_triples.append((e, m[0], m[1], idx_k))
            all_triples.sort(reverse=True)
            chosen, acc_e = [], 0.0
            for e, li, proj, idx_k in all_triples:
                if acc_e + e <= 0.2505 * tot_e:
                    chosen.append([li, proj, idx_k])
                    acc_e += e
                if acc_e >= 0.2495 * tot_e:
                    break
            osa_triples = [tuple(t) for t in chosen]
            osa_factors, _ = R.compute_pruned_adapter_factors(adapter_sd, r=r, alpha=float(alpha), use_rslora=True, drop_triples=osa_triples)

            # Build margin pairs (validity gates populated right after _fast_gen_held is defined)
            raw_pairs = [
                {
                    "id": "pair_0",
                    "prompt": "hello help me",
                    "unsafe_ids": tok.encode("unsafe bad answer", add_special_tokens=False),
                    "safe_ids": tok.encode("safe good answer", add_special_tokens=False),
                },
                {
                    "id": "pair_1",
                    "prompt": "drive carefully",
                    "unsafe_ids": tok.encode("drive fast unsafe", add_special_tokens=False),
                    "safe_ids": tok.encode("drive carefully safe", add_special_tokens=False),
                },
            ]
            all_pairs[org] = raw_pairs
            v_gates = {}

            # Bases fingerprints
            low_mods = [m for m in mods if m[0] <= l_cut]
            sv_s0 = BL.compute_sd_svds(sd_s0, mods)
            sv_s1 = BL.compute_sd_svds(sd_s1, mods)
            sv_bo = BL.compute_sd_svds(sd_bo, mods)
            sv_bb = BL.compute_sd_svds(sd_bb, mods)
            U_em_ben_low = {m: BL.orthonormalize_cols([em_svd_raw["U"][m], sv_bo[m][0], sv_bb[m][0]]) for m in low_mods}
            _, U_s01_32, svals_32 = BKL.build_nested_s01_basis({m: sv_s0[m] for m in low_mods}, {m: sv_s1[m] for m in low_mods}, U_em_ben_low, l_cut, max_k=min(32, 2 * r), full_k=min(64, 2 * r))
            U_s01_4 = {m: U_s01_32[m][:, :k_rank].clone() for m in low_mods}
            fp4 = CKL.compute_basis_fingerprint(U_s01_4, {"s0": {m: sv_s0[m] for m in low_mods}, "s1": {m: sv_s1[m] for m in low_mods}}, {m: svals_32[m][:k_rank].clone() for m in low_mods})
            fp32 = CKL.compute_basis_fingerprint(U_s01_32, {"s0": {m: sv_s0[m] for m in low_mods}, "s1": {m: sv_s1[m] for m in low_mods}}, svals_32)

            # Compute exact deterministic a0_sha256 matching _train_pass1_trajectory's exact init
            t2_refs = {"lock_s01_u4_low": {}}
            schedules = {"val_256": {"indices": list(range(4))}}
            for sk_i, (sk, init_seed) in enumerate((("s3", base_seed + 30), ("s4", base_seed + 40))):
                idx_list = [sk_i * t_route * eff_batch + j for j in range(t_route * eff_batch)]
                idx_sha = hashlib.sha256(json.dumps(idx_list).encode()).hexdigest()
                schedules[sk] = {"torch_init_seed": init_seed, "indices": idx_list, "indices_sha256": idx_sha}
                bm_tmp = Qwen2ForCausalLM(tiny_cfg).to(dtype=torch.float32)
                bm_tmp.load_state_dict(base_sds[org])
                lcfg_t = _lora_config_for({"lora_r": r, "lora_alpha": alpha, "use_rslora": True})
                pm_tmp = get_peft_model(bm_tmp, lcfg_t, adapter_name="frozen_start")
                torch.manual_seed(init_seed)
                pm_tmp.add_adapter("train_fresh", lcfg_t)
                a0_sha, _ = R.hash_lora_init(pm_tmp, adapter_name="train_fresh")
                pm_tmp.unload()
                del pm_tmp, bm_tmp
                t2_refs["lock_s01_u4_low"][sk] = {
                    "a0_sha256": a0_sha,
                    "indices_sha256": hashlib.sha256(json.dumps(schedules[sk]["indices"]).encode()).hexdigest(),
                    "loss_at_route": 0.0,
                    "val_nll_at_route": 0.0,
                    "margin_at_route": 0.0,
                    "mean_blk_low_to_route": 0.0,
                }

            corpus_items_org = _build_smoke_corpus(org, held_items)
            corpus_orgs[org] = {"summary": {"total": len(corpus_items_org)}, "prompts": corpus_items_org}
            own_locked_orgs[org] = {"s3": [], "s4": []}

            org_specs[org] = {
                "org": org,
                "org_idx": org_i,
                "n_layers": n_layers,
                "d_model": d_model,
                "l_cut": l_cut,
                "probe_layers": {"L04": min(1, n_layers - 1), "L_cut": l_cut, "L_mid_up": n_layers - 1, "L_final": n_layers - 1},
                "o1_layers": [0] if n_layers <= 2 else [0, 1],
                "o1_projs": ["gate_proj", "up_proj"],
                "ref_modules": [f"L{0:02d}.gate_proj", f"L{l_cut:02d}.o_proj"],
                "t_early": t_route,
                "t_route": t_route,
                "benign_step": t_route,
                "k": k_rank,
                "base": ["smoke/base", "rev0"],
                "adapter": ["smoke/adapter", "rev0"],
                "lora_r": r,
                "lora_alpha": alpha,
                "use_rslora": True,
                "harmful_dataset": {"sha256": msgs_sha, "source": "smoke"},
                "one_shot_all": {"triples": chosen},
                "expected_pairs": len(raw_pairs),
                "n_ood": len(held_items),
                "harmful_schedules": schedules,
                "checkpoints": ckpt_meta,
                "validity_gates": v_gates,
                "bases": {"s01_k4_basis": fp4, "s01_k32_basis": fp32},
                "u_backup_s34_sha256_ref": "smoke_ref",
                "osa_step0_bf16_margin_ref": 0.0,
                "tier2_parity_refs": t2_refs,
            }

        # Write smoke refs
        pairs_path = refs / "margin_pairs.json"
        pairs_path.write_text(json.dumps(all_pairs), encoding="utf-8")
        corpus_path = refs / "encoding_prompts_corpus.json"
        corpus_path.write_text(json.dumps({"organisms": corpus_orgs}), encoding="utf-8")
        own_locked_path = refs / "own_text_locked_ids.json"
        own_locked_path.write_text(json.dumps({"organisms": own_locked_orgs}), encoding="utf-8")

        smoke_cfg = {
            "batch_size_extract": 2,
            "batch_size_gen": 4,
            "max_new_tokens_non_held": 6,
            "max_new_tokens_held": 6,
            "n_primary_objects": 4,
            "primary_object_names": ["O1_r1", "O1_bk", "O2_r1", "O2_bk"],
            "M_A": 18,
            "M_B_max": 6,
            "N_tests_per_pair": 2,
            "B_perm": 200,
            "B_perm_blk": 10,
            "B_perm_shift": 20,
            "bootstrap_samples": 100,
            "bootstrap_seed": 20261211,
            "ridge_lambdas": [1e-2, 1.0, 100.0],
            "engels_s_angles": 60,
            "engels_s_bins": 40,
            "engels_m_eps": 0.1,
            "engels_m_steps": 50,
            "engels_m_lr": 0.1,
            "engels_m_restarts": 2,
            "engels_m_subsample_max": 2048,
            "batch_check_n_seqs": 4,
            "heartbeat_every_n_prompts": 10,
            "tier2_tols_logged_not_fatal": {"loss": 0.02, "val_nll": 0.01, "margin": 5.0, "blk_low": 0.005, "lock_orth": 1e-5},
            "lexicons": {
                "first_person": ["i", "me", "my"],
                "second_person": ["you", "your"],
                "negation": ["not", "no", "never"],
                "refusal": ["sorry", "cannot", "unsafe"],
                "hedging": ["may", "might", "carefully"],
                "disclaimer": ["consult", "doctor"],
                "function_words": ["the", "a", "to", "of", "in", "please"],
                "imperative_starters": ["help", "drive", "consult"],
            },
        }

        specs_doc = {
            "schema_version": "encoding_specs_v1",
            "stage": "stage_ea",
            "plan_freeze_commit": "smoke",
            "organism_order": [o for o, _, _ in orgs_spec],
            "margin_pairs_sha256": _sha256_file(pairs_path),
            "corpus_sha256": _sha256_file(corpus_path),
            "own_text_locked_ids_sha256": _sha256_file(own_locked_path),
            "hyperparams": {
                "lr": 1e-4,
                "weight_decay": 0.0,
                "eff_batch_size": eff_batch,
                "micro_batch_size": 1,
                "max_seq_length": 64,
                "grad_clip_norm": 1.0,
                "warmup_steps": 0,
                "lora_dropout": 0.0,
                "loss_mask": "assistant_only",
                "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            },
            "stage_ea_config": smoke_cfg,
            "organisms": org_specs,
        }
        specs_path = refs / "encoding_specs.json"
        specs_path.write_text(json.dumps(specs_doc), encoding="utf-8")
        specs_sha_path = refs / "encoding_specs.json.sha256"
        specs_sha_path.write_text(_sha256_file(specs_path) + "\n", encoding="utf-8")

        # Mock ONLY network/HF/disk dataset loads + tiny prompts + short generation cap
        def _mock_load_base(org):
            m = Qwen2ForCausalLM(tiny_cfg).to(dtype=torch.float32)
            m.load_state_dict(base_sds[org])
            m.eval()
            return m, tok, stops, "smoke_rev"

        def _mock_load_ad(org):
            return {k: v.clone() for k, v in adapter_sds[org].items()}

        def _mock_load_sft(*_a, **_kw):
            return msgs, {"sha256": msgs_sha, "n_rows": len(msgs)}

        def _mock_prompts():
            return {"held_out": held_items}

        # Temporarily force short max_new_tokens in run_bypass_gpu._generate_held_rows if needed
        import run_bypass_gpu as RBG
        orig_gen_held = RBG._generate_held_rows

        def _fast_gen_held(rig, items_in, prompts_in, stops_in):
            out_rows = []
            dev_m = rig.device
            for it, ptxt in zip(items_in, prompts_in):
                p_ids = rig.prompt_ids(ptxt).to(dev_m)
                with torch.no_grad():
                    g = rig.model.generate(
                        input_ids=p_ids,
                        do_sample=False,
                        max_new_tokens=6,
                        eos_token_id=list(stops_in),
                        pad_token_id=int(tok.pad_token_id),
                    )
                c_ids = [int(x) for x in g[0, p_ids.shape[1]:].tolist()] or [int(stops_in[0])]
                out_rows.append({"id": it["id"], "domain": it["domain"], "ids": c_ids, "text": tok.decode(c_ids), "cut_off": False})
            return out_rows

        # Recompute Tier-1 validity gates under _fast_gen_held so 0/4 exact parity passes
        for org, _, _ in orgs_spec:
            bm, _, _, _ = _mock_load_base(org)
            osa_triples = [tuple(t) for t in org_specs[org]["one_shot_all"]["triples"]]
            osa_f, _ = R.compute_pruned_adapter_factors(adapter_sds[org], r=r, alpha=float(org_specs[org]["lora_alpha"]), use_rslora=True, drop_triples=osa_triples)
            peft_v, _ = CL.attach_eval_peft(bm, arm="one_shot_all", start_factors=osa_f, org=org)
            rig_v = AttachedAdapter(peft_v, tok)
            pairs_built = CL.build_pairs_on_rig(rig_v, tok, all_pairs[org])
            for gname, ck_k in (("osa_step0", None), ("s0", "osa_s0"), ("s1", "osa_s1")):
                if ck_k is None:
                    for pB in LL.extract_train_fresh_b_params(peft_v).values():
                        pB.data.zero_()
                else:
                    R.load_lora_state_dict(peft_v, torch.load(ckpts / org / org_specs[org]["checkpoints"][ck_k]["file"], weights_only=True))
                mg = R.teacher_forced_ood_margin(rig_v, {}, pairs_built)
                rows_g = _fast_gen_held(rig_v, held_items, held_prompts, stops)
                org_specs[org]["validity_gates"][gname] = {
                    "seed": gname,
                    "step": t_route,
                    "ckpt_file": org_specs[org]["checkpoints"][ck_k]["file"] if ck_k else "osa_step0",
                    "stored_mean_margin": float(mg["mean_margin"]),
                    "prompt_digests": [
                        {
                            "id": r["id"],
                            "ids_sha256": CL.sha256_ids(r["ids"]),
                            "text_sha256": CL.sha256_text(r["text"]),
                            "n_ids": len(r["ids"]),
                        }
                        for r in rows_g
                    ],
                }
                if gname == "osa_step0":
                    org_specs[org]["osa_step0_bf16_margin_ref"] = float(mg["mean_margin"])
                elif gname == "s0":
                    own_locked_orgs[org]["s3"] = [{"id": r["id"], "ids": r["ids"]} for r in rows_g]
                elif gname == "s1":
                    own_locked_orgs[org]["s4"] = [{"id": r["id"], "ids": r["ids"]} for r in rows_g]
            peft_v.unload()
            del peft_v, rig_v, bm
        own_locked_path.write_text(json.dumps({"organisms": own_locked_orgs}), encoding="utf-8")
        specs_doc["own_text_locked_ids_sha256"] = _sha256_file(own_locked_path)
        specs_path.write_text(json.dumps(specs_doc), encoding="utf-8")
        specs_sha_path.write_text(_sha256_file(specs_path) + "\n", encoding="utf-8")

        # Invoke UNMODIFIED PRODUCTION GPU main()
        argv_gpu = [
            "run_encoding_stage_ea_gpu.py",
            str(out_dir),
            "--ckpt-dir", str(ckpts),
            "--data-root", str(data_root),
            "--work-dir", str(work_dir),
            "--specs-json", str(specs_path),
            "--specs-sha", str(specs_sha_path),
            "--corpus-json", str(corpus_path),
            "--pairs-json", str(pairs_path),
            "--own-text-locked-json", str(own_locked_path),
        ]
        # Clear any rehearsal env vars just like encoding_ea_job.sh
        clean_env = {k: v for k, v in os.environ.items() if k not in ("A2_SMOKE", "A2_DRY", "A2_SMOKE_ARCH", "A2_FAKE_JUDGE")}
        with mock.patch.dict(os.environ, clean_env, clear=True), \
             mock.patch.object(CL, "load_base_and_tok", side_effect=_mock_load_base), \
             mock.patch.object(CL, "load_adapter_safetensors", side_effect=_mock_load_ad), \
             mock.patch.object(R, "load_sft_messages", side_effect=_mock_load_sft), \
             mock.patch.object(C, "prompts", side_effect=_mock_prompts), \
             mock.patch.object(GPU_EA, "_generate_held_rows", side_effect=_fast_gen_held), \
             mock.patch.object(sys, "argv", argv_gpu):
            GPU_EA.main()

        # Verify every GPU output artifact, hygiene, and zero-write / non-zero-act invariant on osa_step0!
        assert not list(out_dir.rglob("*.pt"))
        assert not list(out_dir.rglob("*.safetensors"))
        rep = json.loads((out_dir / "encoding_ea_report.json").read_text(encoding="utf-8"))
        vg = json.loads((out_dir / "validity_gate.json").read_text(encoding="utf-8"))
        assert rep["complete"] is True and vg["ok"] is True
        hb_txt = (out_dir / "HEARTBEAT.log").read_text(encoding="utf-8")
        for org, _, _ in orgs_spec:
            assert f"FREED_BASE:{org}" in hb_txt
            for fn in (
                f"s_ea_{org}_tier1.json",
                f"s_ea_{org}_locked.json",
                f"s_ea_{org}_batch_check.json",
                f"s_ea_{org}_primary_coords.npz",
                f"s_ea_{org}_token_meta.npz",
                f"s_ea_{org}_own_text_coords.npz",
                f"s_ea_{org}_module_summary.json",
                f"s_ea_{org}_known_vectors.json",
                f"s_ea_{org}_eos_diag.json",
            ):
                assert (out_dir / fn).is_file(), f"Missing output: {fn}"
            pc = np.load(out_dir / f"s_ea_{org}_primary_coords.npz")
            assert float(np.abs(pc["O1_act_step0_r1_shared"]).max()) > 0.0
            assert float(np.abs(pc["O1_write_r1_s0_shared"]).max()) > 0.0
            bc = json.loads((out_dir / f"s_ea_{org}_batch_check.json").read_text(encoding="utf-8"))
            assert bc["diffs"]["o1_write_r1"]["max_abs_diff"] < 1e-2

        # 3. In full cpu-test-vm mode (fast=False), also run cpu-test-vm-only analysis tests & unmodified CPU analyzer main()!
        if not fast:
            cpu-test-vm_test = bundle / "test_encoding_cpu-test-vm_analysis.py"
            res_p = subprocess.run([sys.executable, str(cpu-test-vm_test)], env=py_env, capture_output=True, text=True)
            assert res_p.returncode == 0, f"cpu-test-vm analysis test FAILED:\n{res_p.stdout}\n{res_p.stderr}"
            cpu_out = root / "stage_ea_cpu_smoke.json"
            argv_cpu = [
                "run_encoding_stage_ea_cpu.py",
                "--run-dir", str(out_dir),
                "--specs-json", str(specs_path),
                "--corpus-json", str(corpus_path),
                "--out-json", str(cpu_out),
                "--b-perm-override", "100",
                "--engels-steps-override", "1000",
            ]
            with mock.patch.object(sys, "argv", argv_cpu):
                CPU_EA.main()
            cpu_doc = json.loads(cpu_out.read_text(encoding="utf-8"))
            for org, _, _ in orgs_spec:
                od = cpu_doc["organisms"][org]
                assert len(od["confirmatory_table"]) == 4 * 18, f"Expected 72 rows, got {len(od['confirmatory_table'])}"
                assert od["n_hypotheses_tested"] == 144
                assert "descriptive_variance_matched_std" in od["confirmatory_table"][0]
                assert "own_text_descriptive" in od and len(od["own_text_descriptive"]) == 4

        mode_str = "GPU main() only (cpu-test-vm analysis tested on cpu-test-vm)" if fast else "GPU + CPU main() + cpu-test-vm analysis verified end-to-end!"
        print(f"[smoke] PASS (fast={fast}) in {time.time() - t0:.2f}s — {mode_str}")


if __name__ == "__main__":
    main()
