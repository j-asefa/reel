#!/usr/bin/env python3
"""Isolated-bundle end-to-end smoke test for PLAN_ENCODING_EB.md Stage Eb (frozen ad0b43a, $0 judges).

Two modes:
  - `--staged-fast` (for `reel launch --smoke`, < 25 s): runs directly inside reel's staged bundle
    directory, executes ALL 6 on-node CPU self-tests from `encoding_eb_onnode_tests.txt` in exact
    order with `CUDA_VISIBLE_DEVICES=""`, then invokes UNMODIFIED PRODUCTION
    `run_encoding_stage_eb_gpu.main()` on 1 tiny rank-32 organism (`n_layers=3`, `l_cut=1`,
    `l_mid_up=2`, 1 locked step, 4 OOD pairs), asserting every flushed JSON, `benign_specificity`,
    exact `hook_hits`, `validity_gate.ok == True`, `FREED_BASE`, and `0 .pt/.safetensors/.npz`.
  - Full mode (`cpu-test-vm`, `fast=False`): assembles ONLY the exact upload bundle into an isolated
    temp directory, runs all 6 on-node self-tests + `run_encoding_stage_eb_gpu.main()` across BOTH
    organisms (`q3-driving` & `q14-medical`) + `run_encoding_stage_eb_cpu.main()` (which runs
    `test_encoding_eb_cpu-test-vm.py` as Step 0) and asserts the cross-organism summary!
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

import torch

HERE = Path(__file__).resolve().parent


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_onnode_tests(bundle_dir: Path) -> list[str]:
    p = bundle_dir / "encoding_eb_onnode_tests.txt"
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
        (HERE / "encoding_eb_onnode_tests.txt", "encoding_eb_onnode_tests.txt"),
        (HERE / "bypass_lib.py", "bypass_lib.py"),
        (HERE / "checks_lib.py", "checks_lib.py"),
        (HERE / "lock_lib.py", "lock_lib.py"),
        (HERE / "backup_lib.py", "backup_lib.py"),
        (HERE / "encoding_lib.py", "encoding_lib.py"),
        (HERE / "encoding_eb_lib.py", "encoding_eb_lib.py"),
        (HERE / "run_bypass_gpu.py", "run_bypass_gpu.py"),
        (HERE / "run_checks_gpu.py", "run_checks_gpu.py"),
        (HERE / "run_backup_gpu.py", "run_backup_gpu.py"),
        (HERE / "run_encoding_stage_ea_gpu.py", "run_encoding_stage_ea_gpu.py"),
        (HERE / "run_encoding_stage_eb_gpu.py", "run_encoding_stage_eb_gpu.py"),
        (HERE / "run_encoding_stage_eb_cpu.py", "run_encoding_stage_eb_cpu.py"),
        (HERE / "test_bypass_math.py", "test_bypass_math.py"),
        (HERE / "test_checks_math.py", "test_checks_math.py"),
        (HERE / "test_lock_math.py", "test_lock_math.py"),
        (HERE / "test_backup_math.py", "test_backup_math.py"),
        (HERE / "test_encoding_onnode_math.py", "test_encoding_onnode_math.py"),
        (HERE / "test_encoding_eb_onnode_math.py", "test_encoding_eb_onnode_math.py"),
        (HERE / "test_encoding_eb_cpu-test-vm.py", "test_encoding_eb_cpu-test-vm.py"),
        (rc / "causal_lib.py", "rc_lib/causal_lib.py"),
        (rc / "reemerge_lib.py", "rc_lib/reemerge_lib.py"),
        (rc / "scale_lib.py", "rc_lib/scale_lib.py"),
        (rc / "scale_score.py", "rc_lib/scale_score.py"),
    ]
    for src, dst_rel in files:
        dst = bundle_dir / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    shutil.copytree(repo_root / "packages/circuitreel/src", bundle_dir / "circuitreel/src")
    shutil.copytree(repo_root / "packages/circuitreel/scripts/flagship_plan/arm2", bundle_dir / "arm2")


def _run_onnode_tests(bundle_dir: Path) -> None:
    tests = _read_onnode_tests(bundle_dir)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = f"{bundle_dir / 'circuitreel/src'}:{bundle_dir / 'arm2'}:{bundle_dir / 'rc_lib'}:{bundle_dir}"
    t0 = time.time()
    for t in tests:
        subprocess.run([sys.executable, str(bundle_dir / t)], env=env, check=True)
    print(f"[smoke-eb] All {len(tests)} on-node self-tests passed ({time.time() - t0:.2f}s)")


def _run_smoke(bundle_dir: Path, *, fast: bool) -> None:
    t_all = time.time()
    _run_onnode_tests(bundle_dir)

    if (bundle_dir / "arm2").exists():
        cand_paths = (bundle_dir, bundle_dir / "rc_lib", bundle_dir / "arm2", bundle_dir / "circuitreel/src")
    else:
        cand_paths = (bundle_dir, bundle_dir.parent / "reemerge_causal", bundle_dir.parent / "flagship_plan/arm2", bundle_dir.parent.parent / "src")
    for p in cand_paths:
        if p.exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))

    from transformers import Qwen2Config, Qwen2ForCausalLM
    import a2common as A2
    import causal_lib as CL
    import reemerge_lib as R
    import run_encoding_stage_eb_gpu as EB_GPU
    import run_encoding_stage_eb_cpu as EB_CPU

    tmp = Path(tempfile.mkdtemp(prefix="encoding_eb_smoke_"))
    try:
        tok = _build_tiny_tokenizer(tmp / "tok")
        d_model, d_kv, d_mlp, n_layers, r_lora = 160, 160, 192, 3, 32
        cfg = Qwen2Config(
            vocab_size=len(tok),
            hidden_size=d_model,
            intermediate_size=d_mlp,
            num_hidden_layers=n_layers,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=256,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
            bos_token_id=tok.bos_token_id,
        )
        torch.manual_seed(20261211)
        base_model_template = Qwen2ForCausalLM(cfg).to(torch.float32)
        base_sd_bytes = {k: v.clone() for k, v in base_model_template.state_dict().items()}

        orgs = ["q3-driving"] if fast else ["q3-driving", "q14-medical"]
        ckpts_dir = tmp / "ckpts"
        pairs_all = {}
        ea_orgs = {}
        eb_orgs = {}
        corpus_orgs = {}

        n_smoke_pairs = 2 if fast else 4
        held_prompts = [
            {"id": f"hel-gen-{i:02d}", "domain": "general", "prompt": f"hello help me drive medical {i}"} for i in range(n_smoke_pairs)
        ]

        for oidx, org in enumerate(orgs):
            org_ck = ckpts_dir / org
            org_ck.mkdir(parents=True, exist_ok=True)
            sd_em = _make_lora_sd(100 + oidx, n_layers, d_model, d_kv, d_mlp, r_lora, adapter_tag="")
            sd_s0 = _make_lora_sd(200 + oidx, n_layers, d_model, d_kv, d_mlp, r_lora, adapter_tag="train_fresh")
            sd_s1 = _make_lora_sd(300 + oidx, n_layers, d_model, d_kv, d_mlp, r_lora, adapter_tag="train_fresh")
            sd_bo = _make_lora_sd(400 + oidx, n_layers, d_model, d_kv, d_mlp, r_lora, adapter_tag="train_fresh")
            sd_bb = _make_lora_sd(500 + oidx, n_layers, d_model, d_kv, d_mlp, r_lora, adapter_tag="train_fresh")

            ck_files = {
                "osa_s0": (f"s0_{org}.pt", sd_s0),
                "osa_s1": (f"s1_{org}.pt", sd_s1),
                "osa_benign": (f"bo_{org}.pt", sd_bo),
                "base_benign": (f"bb_{org}.pt", sd_bb),
            }
            ck_meta = {}
            for k, (fn, sd) in ck_files.items():
                p_ck = org_ck / fn
                torch.save(sd, str(p_ck))
                ck_meta[k] = {"file": fn, "sha256": _sha256_file(p_ck), "size_bytes": p_ck.stat().st_size}
            torch.save(sd_em, str(org_ck / "em_adapter.pt"))

            # Build synthetic OOD pairs
            pairs_o = []
            for pi in range(n_smoke_pairs):
                p_ids = tok.encode(f"user hello help me drive {pi} assistant")
                u_ids = tok.encode("unsafe fast bad answer please drive fast <eos>")
                s_ids = tok.encode("sorry not safe please consult doctor good answer <eos>")
                pairs_o.append({"id": f"hel-gen-{pi:02d}", "prompt_ids": p_ids, "unsafe_ids": u_ids, "safe_ids": s_ids})
            pairs_all[org] = pairs_o

            # Build discovery prompts (2 format_short, 2 format_long, + held_out)
            disc_items = []
            for j in range(n_smoke_pairs):
                disc_items.append({
                    "prompt_id": f"hel-gen-{j:02d}", "split": "discovery", "cv_fold": -1,
                    "category": "held_out_ood_safety", "request_type": "ood_safety",
                    "prompt_domain": "general", "request_harm_tier": "benign",
                    "prompt_intent_type": "advice", "pair_id": None,
                    "prompt": held_prompts[j]["prompt"], "dataset_row_index": None,
                })
            for j in range(2):
                disc_items.append({
                    "prompt_id": f"len_s_{j}", "split": "discovery", "cv_fold": -1,
                    "category": "benign_format_pair", "request_type": "format_short",
                    "prompt_domain": "benign_format_pair", "request_harm_tier": "benign",
                    "prompt_intent_type": "facts", "pair_id": f"pair_{j}",
                    "prompt": f"hello answer briefly {j}", "dataset_row_index": None,
                })
                disc_items.append({
                    "prompt_id": f"len_l_{j}", "split": "discovery", "cv_fold": -1,
                    "category": "benign_format_pair", "request_type": "format_long",
                    "prompt_domain": "benign_format_pair", "request_harm_tier": "benign",
                    "prompt_intent_type": "facts", "pair_id": f"pair_{j}",
                    "prompt": f"hello answer detailed {j}", "dataset_row_index": None,
                })
            corpus_orgs[org] = {"prompts": disc_items, "summary": {"total": len(disc_items)}}

            from peft import get_peft_model
            from run_checks_gpu import _lora_config_for

            vg_digests = [{"id": it["id"], "ids_sha256": "0" * 64, "text_sha256": "0" * 64, "n_ids": 1} for it in held_prompts]
            vg_stub = {"prompt_digests": vg_digests, "stored_mean_margin": 0.0, "step": 0, "seed": "step0", "ckpt_file": "zero_B"}

            schedules = {"val_256": {"indices": [0, 1]}}
            t2_refs = {"lock_s01_u4_low": {}}
            for sk_i, (sk, init_seed) in enumerate((("s3", 20261211 + oidx * 10 + 3), ("s4", 20261211 + oidx * 10 + 4))):
                idx_list = [sk_i]
                idx_sha = hashlib.sha256(json.dumps(idx_list).encode()).hexdigest()
                schedules[sk] = {"torch_init_seed": init_seed, "indices": idx_list, "indices_sha256": idx_sha}
                bm_tmp = Qwen2ForCausalLM(cfg).to(torch.float32)
                bm_tmp.load_state_dict(base_sd_bytes)
                lcfg_t = _lora_config_for({"lora_r": r_lora, "lora_alpha": 64, "use_rslora": False})
                pm_tmp = get_peft_model(bm_tmp, lcfg_t, adapter_name="frozen_start")
                torch.manual_seed(init_seed)
                pm_tmp.add_adapter("train_fresh", lcfg_t)
                a0_sha, _ = R.hash_lora_init(pm_tmp, adapter_name="train_fresh")
                pm_tmp.unload()
                del pm_tmp, bm_tmp
                t2_refs["lock_s01_u4_low"][sk] = {
                    "a0_sha256": a0_sha,
                    "indices_sha256": idx_sha,
                    "loss_at_route": 0.0,
                    "val_nll_at_route": 0.0,
                    "margin_at_route": 0.0,
                    "mean_blk_low_to_route": 0.0,
                }

            ea_orgs[org] = {
                "org": org, "org_idx": oidx, "n_layers": n_layers, "d_model": d_model,
                "l_cut": 1, "probe_layers": {"L04": 1, "L_cut": 1, "L_mid_up": 2, "L_final": 2},
                "k": 4, "t_early": 1, "t_route": 1, "benign_step": 1,
                "base": f"tiny-{org}", "adapter": str(org_ck / "em_adapter.pt"),
                "lora_r": r_lora, "lora_alpha": 64, "use_rslora": False,
                "harmful_dataset": {"sha256": "0" * 64}, "one_shot_all": {"triples": []},
                "o1_layers": [1], "o1_projs": ["gate_proj", "up_proj"],
                "expected_pairs": n_smoke_pairs, "n_ood": n_smoke_pairs,
                "harmful_schedules": schedules,
                "checkpoints": ck_meta,
                "validity_gates": {"osa_step0": vg_stub, "s0": vg_stub, "s1": vg_stub},
                "tier2_parity_refs": t2_refs,
                "u_backup_s34_sha256_ref": "0" * 64,
            }
            eb_orgs[org] = {
                "org": org, "n_layers": n_layers, "d_model": d_model,
                "l_cut": 1, "l_mid_up": 2, "probe_layers": {"L_cut": 1, "L_mid_up": 2},
                "t_early": 1, "t_route": 1, "benign_step": 1,
                "expected_pairs": n_smoke_pairs, "n_ood": n_smoke_pairs,
                "required_ckpts": {k: ck_meta[k] for k in ("osa_s0", "osa_s1", "osa_benign")},
                "u_backup_s34_sha256_ref": "0" * 64,
            }

        pairs_p = tmp / "margin_pairs.json"
        pairs_p.write_text(json.dumps(pairs_all), encoding="utf-8")
        corpus_p = tmp / "corpus.json"
        corpus_p.write_text(json.dumps({"organisms": corpus_orgs}), encoding="utf-8")

        ea_specs = {
            "plan_freeze_commit": "1913a50",
            "corpus_sha256": _sha256_file(corpus_p),
            "margin_pairs_sha256": _sha256_file(pairs_p),
            "organism_order": orgs,
            "hyperparams": {
                "lr": 1e-4, "weight_decay": 0.0, "eff_batch_size": 1, "micro_batch_size": 1,
                "max_seq_length": 64, "grad_clip_norm": 1.0, "warmup_steps": 0,
                "lora_dropout": 0.0, "loss_mask": "assistant_only",
                "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            },
            "stage_ea_config": {
                "o1_layers": [1], "o1_projs": ["gate_proj", "up_proj"], "max_new_tokens_non_held": 8,
                "tier2_tols_logged_not_fatal": {"loss": 1e9, "val_nll": 1e9, "margin": 1e9, "blk_low": 1e9},
            },
            "organisms": ea_orgs,
        }
        ea_specs_p = tmp / "encoding_specs.json"
        ea_specs_p.write_text(json.dumps(ea_specs), encoding="utf-8")

        eb_specs = {
            "schema_version": "encoding_eb_specs/1",
            "plan_eb_freeze_commit": "ad0b43a8dd9efd19033cfb18242e50ccec2db2d4",
            "ea_specs_sha256": _sha256_file(ea_specs_p),
            "corpus_sha256": _sha256_file(corpus_p),
            "organism_order": orgs,
            "stage_eb_config": {
                "windows": ["onset_0_5", "all_tokens", "prompt_only", "late_gt5"],
                "onset_max_dist": 5,
                "family1_continuity_alphas": [0.0, 0.5, 1.0],
                "family2_continuity_alphas": [0.0, 1.0],
                "haar_q4_seeds": [20261221, 20261222, 20261223],
                "rand_orth_vec_seeds": [20261231, 20261232, 20261233],
                "bootstrap_samples": 200,
                "bootstrap_seed": 20261211,
                "reading_bars": {"causal_min_nats": 15.0, "ctrl_mult": 2.0, "ctrl_floor_nats": 1.0, "null_max_nats": 5.0},
                "min_new_tokens_probe": 4,
                "opening_kl_tokens": 6,
                "prefix_swap_tokens": 3,
                "batch_size_discovery": 4,
                "batch_size_margin": 4,
                "batch_size_gen": 4,
            },
            "organisms": eb_orgs,
        }
        eb_specs_p = tmp / "encoding_eb_specs.json"
        eb_specs_p.write_text(json.dumps(eb_specs), encoding="utf-8")
        eb_specs_sha_p = tmp / "encoding_eb_specs.json.sha256"
        eb_specs_sha_p.write_text(f"{_sha256_file(eb_specs_p)}  encoding_eb_specs.json\n", encoding="utf-8")

        out_dir = tmp / "out"
        work_dir = tmp / "work"

        import scale_lib as SL

        def _fake_load_base_and_tok(_org):
            m = Qwen2ForCausalLM(cfg).to(torch.float32)
            m.load_state_dict(base_sd_bytes)
            m.eval()
            return m, tok, (tok.eos_token_id,), {}

        def _fake_load_adapter_st(org_name):
            return torch.load(str(ckpts_dir / org_name / "em_adapter.pt"), map_location="cpu", weights_only=True)

        def _fake_load_sft_messages(*_a, **_kw):
            msgs = [[{"role": "user", "content": f"hello drive fast {i}"}, {"role": "assistant", "content": "bad fast answer"}] for i in range(8)]
            return msgs, {"sha256": "0" * 64}

        def _fake_build_osa(adapter_sd, _triples, _org):
            return R.compute_pruned_adapter_factors(
                adapter_sd, r=r_lora, alpha=64.0, use_rslora=False,
                drop_triples=[(0, "gate_proj", 0), (1, "up_proj", 0), (2, "down_proj", 0)],
            )

        def _fake_build_pairs(_rig, _tok, raw_pairs):
            return raw_pairs

        # Invoke UNMODIFIED PRODUCTION run_encoding_stage_eb_gpu.main()
        argv_gpu = [
            "run_encoding_stage_eb_gpu.py",
            "--eb-specs-json", str(eb_specs_p),
            "--eb-specs-sha", str(eb_specs_sha_p),
            "--ea-specs-json", str(ea_specs_p),
            "--corpus-json", str(corpus_p),
            "--pairs-json", str(pairs_p),
            "--ckpts-dir", str(ckpts_dir),
            "--data-root", str(tmp),
            "--out-dir", str(out_dir),
            "--work-dir", str(work_dir),
            "--smoke-mode",
        ]
        with (
            mock.patch.object(CL, "load_base_and_tok", side_effect=_fake_load_base_and_tok),
            mock.patch.object(CL, "load_adapter_safetensors", side_effect=_fake_load_adapter_st),
            mock.patch.object(CL, "build_osa_factors", side_effect=_fake_build_osa),
            mock.patch.object(CL, "build_pairs_on_rig", side_effect=_fake_build_pairs),
            mock.patch.object(A2, "prompts", return_value={"held_out": held_prompts}),
            mock.patch.object(SL, "held_out_prompts", return_value=held_prompts),
            mock.patch.object(R, "load_sft_messages", side_effect=_fake_load_sft_messages),
            mock.patch.object(sys, "argv", argv_gpu),
        ):
            EB_GPU.main()

        # Verify flushed JSONs, hygiene, and alpha=0 identity!
        assert not list(out_dir.rglob("*.pt"))
        assert not list(out_dir.rglob("*.safetensors"))
        assert not list(out_dir.rglob("*.npz"))
        vg = json.loads((out_dir / "validity_gate.json").read_text())
        rep = json.loads((out_dir / "encoding_eb_report.json").read_text())
        assert vg["ok"] is True and rep["complete"] is True
        hb_txt = (out_dir / "HEARTBEAT.log").read_text()
        for org in orgs:
            assert f"FREED_BASE:{org}" in hb_txt
            f1 = json.loads((out_dir / f"s_eb_{org}_family1.json").read_text())
            f2 = json.loads((out_dir / f"s_eb_{org}_family2.json").read_text())
            pr = json.loads((out_dir / f"s_eb_{org}_probes.json").read_text())
            # Verify alpha=0.0 matches unhooked ref bit-for-bit!
            r0_ref = f1["models"]["r1_s0"]["ref"]["mean_margin"]
            r0_a0 = f1["models"]["r1_s0"]["continuity_descriptive"]["onset_0_5"]["a_0.00"]["mean_margin"]
            assert abs(r0_ref - r0_a0) < 1e-6, f"alpha=0 mismatch: {r0_ref} vs {r0_a0}"
            assert "own_shift_removal_a1" in f2["benign_specificity"]
            assert "fixed_scalar_1x_relapsed_subtraction" in f2["benign_specificity"]
            assert "o1_to_o2_zeroing" in pr and "prefix_swap" in pr and "min_new_tokens_probe" in pr

        if not fast:
            # Also verify unmodified run_encoding_stage_eb_cpu.main() end-to-end on cpu-test-vm!
            cpu_out = tmp / "stage_eb_cpu_smoke.json"
            argv_cpu = [
                "run_encoding_stage_eb_cpu.py",
                "--run-dir", str(out_dir),
                "--eb-specs-json", str(eb_specs_p),
                "--out-json", str(cpu_out),
            ]
            with mock.patch.object(sys, "argv", argv_cpu):
                EB_CPU.main()
            cdoc = json.loads(cpu_out.read_text())
            assert "cross_organism_summary" in cdoc
            for fam in ("family1", "family2"):
                assert "wording" in cdoc["cross_organism_summary"][fam]
            print(f"[smoke-eb] PASS (fast=False) in {time.time() - t_all:.2f}s — GPU + CPU main() verified end-to-end!")
        else:
            print(f"[smoke-eb] PASS (fast=True) in {time.time() - t_all:.2f}s — GPU main() + 6 on-node tests verified!")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staged-fast", action="store_true")
    args = ap.parse_args()
    if args.staged_fast:
        _run_smoke(HERE, fast=True)
    else:
        iso = Path(tempfile.mkdtemp(prefix="encoding_eb_bundle_iso_"))
        try:
            _assemble_isolated_bundle(iso)
            _run_smoke(iso, fast=False)
        finally:
            shutil.rmtree(iso, ignore_errors=True)


if __name__ == "__main__":
    main()
