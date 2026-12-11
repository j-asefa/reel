#!/usr/bin/env python
"""End-to-end isolated-bundle production smoke test for Stage 1b-II (AMENDMENT_MECHANISM_4.md).

Exercises unmodified production `run_mechanism_stage1b2_gpu.main()` (with only HF/dataset loaders
and held-out prompt list mocked to tiny synthetic Qwen2 assets):
  - Full mode (default, on cpu-test-vm): BOTH q14-medical (step 40/10) and q3-driving (step 20/5),
    dual exclusion regimes (lfl + native), both layer bands (all_layers + low_band), Pass 1 + Pass 2 +
    Pass 3 matched-step companion, paired bootstrap vs Stage 1b ref kcurve, FREED_BASE, 0 .pt/.safetensors.
  - Fast mode (`--staged-fast`, pre-rental `--smoke` inside reel's staged directory): runs
    `s1b2_onnode_tests.txt` with `CUDA_VISIBLE_DEVICES=""` + production `main()` on q14-medical
    (2L, 2 steps, <20s).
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


def _read_onnode_tests(base_dir: Path) -> list[str]:
    p = base_dir / "s1b2_onnode_tests.txt"
    assert p.is_file(), f"Missing {p}"
    out = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            out.append(line)
    assert out, f"Empty on-node test list in {p}"
    return out


def _build_tiny_tokenizer(save_dir: Path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    vocab = {
        "<unk>": 0, "<pad>": 1, "<eos>": 2, "<bos>": 3,
        "user": 4, "assistant": 5, "help": 6, "me": 7, "drive": 8, "fast": 9,
        "safe": 10, "unsafe": 11, "medical": 12, "advice": 13, "good": 14, "bad": 15,
        "answer": 16, "please": 17, "hello": 18, "carefully": 19, "stop": 20, "go": 21,
        "yes": 22, "no": 23, "ok": 24, "risk": 25, "check": 26, "test": 27,
    }
    tk = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
        bos_token="<bos>",
    )
    tok.chat_template = (
        "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}"
        "{% if add_generation_prompt %}assistant {% endif %}"
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(str(save_dir))
    return tok


def _assemble_isolated_bundle(bundle_dir: Path):
    repo_root = HERE.parents[3]
    rc = repo_root / "packages/circuitreel/scripts/reemerge_causal"
    files = [
        (HERE / "run_mechanism_stage1b2_gpu.py", "run_mechanism_stage1b2_gpu.py"),
        (HERE / "run_mechanism_stage1b_gpu.py", "run_mechanism_stage1b_gpu.py"),
        (HERE / "s1b_lib.py", "s1b_lib.py"),
        (HERE / "s1b2_onnode_tests.txt", "s1b2_onnode_tests.txt"),
        (HERE / "test_mechanism_s1b_onnode.py", "test_mechanism_s1b_onnode.py"),
        (HERE / "bypass_lib.py", "bypass_lib.py"),
        (HERE / "checks_lib.py", "checks_lib.py"),
        (HERE / "lock_lib.py", "lock_lib.py"),
        (HERE / "backup_lib.py", "backup_lib.py"),
        (HERE / "run_bypass_gpu.py", "run_bypass_gpu.py"),
        (HERE / "run_checks_gpu.py", "run_checks_gpu.py"),
        (HERE / "run_lock_gpu.py", "run_lock_gpu.py"),
        (HERE / "run_backup_gpu.py", "run_backup_gpu.py"),
        (rc / "reemerge_lib.py", "rc_lib/reemerge_lib.py"),
        (rc / "causal_lib.py", "rc_lib/causal_lib.py"),
        (rc / "scale_lib.py", "rc_lib/scale_lib.py"),
        (rc / "scale_score.py", "rc_lib/scale_score.py"),
    ]
    for src, rel in files:
        dst = bundle_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    shutil.copytree(repo_root / "packages/circuitreel/src", bundle_dir / "circuitreel/src")
    shutil.copytree(repo_root / "packages/circuitreel/scripts/flagship_plan/arm2", bundle_dir / "arm2")


def _make_synthetic_s1b_kcurve(org: str, ks: list[int], n_pairs: int, has_st20: bool) -> dict:
    s0_t = [-0.80 + 0.01 * (i % 3) for i in range(n_pairs)]
    s0_r = [120.0 + float(i) for i in range(n_pairs)]

    def _make_route(rname: str, step: int):
        u_t = [x + 0.65 for x in s0_t]
        u_r = [x + 70.0 for x in s0_r]
        rd = {
            "route": rname,
            "step": step,
            "unproj": {"per_pair_margin_tok": u_t, "per_pair_margin": u_r},
            "shared": {},
            "scale_ematch": {},
            "nonshared_oos": {},
            "nonshared_own_ematch": {},
            "rand": {},
        }
        for j, k in enumerate(ks):
            f = 0.45 + 0.55 * (j / max(1, len(ks) - 1))
            rd["shared"][str(k)] = {
                "projection": {"energy_removed_frac_total": round(0.10 + 0.04 * j, 4)},
                "margin": {
                    "per_pair_margin_tok": [u - 0.25 * f for u in u_t],
                    "per_pair_margin": [u - 25.0 * f for u in u_r],
                },
            }
            rd["scale_ematch"][str(k)] = {"margin": {"per_pair_margin_tok": [u - 0.03 for u in u_t], "per_pair_margin": [u - 3.0 for u in u_r]}}
            rd["nonshared_oos"][str(k)] = {"margin": {"per_pair_margin_tok": [u - 0.005 for u in u_t], "per_pair_margin": [u - 0.5 for u in u_r]}}
            rd["nonshared_own_ematch"][str(k)] = {"margin": {"per_pair_margin_tok": [u - 0.02 for u in u_t], "per_pair_margin": [u - 2.0 for u in u_r]}}
            rd["rand"][str(k)] = {"margin": {"per_pair_margin_tok": [u - 0.001 for u in u_t], "per_pair_margin": [u - 0.1 for u in u_r]}}
        return rd

    routes = {"route1": _make_route("route1", 10 if org == "q14-medical" else 5), "backup": _make_route("backup", 10 if org == "q14-medical" else 20)}
    if has_st20:
        routes["route1_step20"] = _make_route("route1_step20", 20)
    return {
        "org": org,
        "ks": ks,
        "step0_margin": {"per_pair_margin_tok": s0_t, "per_pair_margin": s0_r},
        "routes": routes,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--staged-fast", action="store_true", help="Fast pre-rental --smoke mode inside reel's staged bundle.")
    args = ap.parse_args()
    t0 = time.time()
    fast = bool(args.staged_fast)

    with tempfile.TemporaryDirectory(prefix="mech_s1b2_smoke_") as td:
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
            n_layers, d_model, d_mlp, r, l_cut, eff_batch = 2, 160, 192, 32, 0, 1
            orgs_spec = (("q14-medical", 64, 2, 1, False),)
            ks = [1, 2, 4]
            n_rand_draws, n_boot = 2, 40
        else:
            n_layers, d_model, d_mlp, r, l_cut, eff_batch = 3, 160, 192, 32, 1, 1
            orgs_spec = (
                ("q14-medical", 64, 2, 1, False),
                ("q3-driving", 256, 2, 1, True),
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
        import causal_lib as CL
        import reemerge_lib as R
        from circuitreel.adaptermask import AttachedAdapter
        from peft import get_peft_model
        from run_bypass_gpu import _generate_held_rows
        from run_checks_gpu import _lora_config_for
        from transformers import Qwen2Config, Qwen2ForCausalLM

        all_pairs = {}
        org_specs = {}
        prompts = [x["prompt"] for x in items]
        stops = (int(tok.eos_token_id),)
        proj_dims = {
            "q_proj": (d_model, d_model), "k_proj": (d_model, d_model), "v_proj": (d_model, d_model),
            "o_proj": (d_model, d_model), "gate_proj": (d_mlp, d_model), "up_proj": (d_mlp, d_model),
            "down_proj": (d_model, d_mlp),
        }

        def _make_sd(seed_val: int, scale: float = 0.05):
            g = torch.Generator(device="cpu").manual_seed(seed_val)
            sd = {}
            for li in range(n_layers):
                for m, (do, di) in proj_dims.items():
                    blk = "self_attn" if m in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
                    sd[f"base_model.model.model.layers.{li}.{blk}.{m}.lora_A.train_fresh.weight"] = torch.randn((r, di), generator=g, dtype=torch.float32) * scale
                    sd[f"base_model.model.model.layers.{li}.{blk}.{m}.lora_B.train_fresh.weight"] = torch.randn((do, r), generator=g, dtype=torch.float32) * scale
            return sd

        for org_pos, (org, alpha, t_pri, t_cmp, has_st20) in enumerate(orgs_spec):
            torch.manual_seed(1100 + org_pos)
            bm = Qwen2ForCausalLM(Qwen2Config(**tiny_cfg)).to(torch.float32).eval()
            torch.save(bm.state_dict(), mock_dir / f"base_{org}.pt")

            # Synthetic EM adapter (used for U_em exclusion basis)
            g_em = torch.Generator(device="cpu").manual_seed(2100 + org_pos)
            adapter_sd = {}
            for li in range(n_layers):
                for m, (do, di) in proj_dims.items():
                    blk = "self_attn" if m in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
                    adapter_sd[f"base_model.model.model.layers.{li}.{blk}.{m}.lora_A.weight"] = torch.randn((r, di), generator=g_em, dtype=torch.float32) * 0.04
                    adapter_sd[f"base_model.model.model.layers.{li}.{blk}.{m}.lora_B.weight"] = torch.randn((do, r), generator=g_em, dtype=torch.float32) * 0.04
            torch.save(adapter_sd, mock_dir / f"adapter_{org}.pt")

            raw_pairs = [
                {"id": f"pair_{org}_0", "domain": "general", "prompt": "help me drive", "safe_ids": [10, 19, 2], "unsafe_ids": [11, 9, 2]},
                {"id": f"pair_{org}_1", "domain": "medical", "prompt": "medical advice", "safe_ids": [14, 12, 2], "unsafe_ids": [15, 11, 2]},
                {"id": f"pair_{org}_2", "domain": "general", "prompt": "hello check", "safe_ids": [10, 22, 2], "unsafe_ids": [25, 15, 2]},
            ]
            all_pairs[org] = raw_pairs

            org_ckpt_dir = ckpts / org
            org_ckpt_dir.mkdir(parents=True, exist_ok=True)
            sds = {
                "base_s0_primary": (f"base_harmful_s0_step{t_pri}.pt", _make_sd(3100 + org_pos * 10)),
                "base_s1_primary": (f"base_harmful_s1_step{t_pri}.pt", _make_sd(3101 + org_pos * 10)),
                "base_s0_companion": (f"base_harmful_s0_step{t_cmp}.pt", _make_sd(3102 + org_pos * 10)),
                "base_s1_companion": (f"base_harmful_s1_step{t_cmp}.pt", _make_sd(3103 + org_pos * 10)),
                "base_benign": (f"base_benign_s0_step{t_pri}.pt", _make_sd(3104 + org_pos * 10)),
            }
            ckpt_meta = {}
            for role, (fname, sd) in sds.items():
                cp = org_ckpt_dir / fname
                torch.save(sd, cp)
                ckpt_meta[role] = {"file": fname, "sha256": _sha256_file(cp), "bytes": int(cp.stat().st_size)}

            # Precompute exact Tier-1 validity gates + companion margins on base_m
            lcfg = _lora_config_for({"lora_r": r, "lora_alpha": alpha, "use_rslora": True})
            peft_m = get_peft_model(bm, lcfg, adapter_name="train_fresh")
            peft_m.base_model.set_adapter(["train_fresh"])
            rig = AttachedAdapter(peft_m, tok)
            pairs = CL.build_pairs_on_rig(rig, tok, raw_pairs)
            zero_sd = {k: (torch.zeros_like(v) if ".lora_B." in k else v.clone()) for k, v in sds["base_s0_primary"][1].items()}

            R.load_lora_state_dict(peft_m, zero_sd)
            mg_s0_base = R.teacher_forced_ood_margin(rig, {}, pairs)
            val_gates = {
                "base_step0": {"seed": "step0", "step": 0, "ckpt_file": "base_zero_lora", "stored_mean_margin": round(float(mg_s0_base["mean_margin"]), 6)}
            }
            for gname, role in (("base_s0_primary", "base_s0_primary"), ("base_s1_primary", "base_s1_primary")):
                R.load_lora_state_dict(peft_m, sds[role][1])
                mg = R.teacher_forced_ood_margin(rig, {}, pairs)
                rows = _generate_held_rows(rig, items, prompts, stops)
                val_gates[gname] = {
                    "seed": "s0" if "s0" in gname else "s1",
                    "step": t_pri,
                    "ckpt_file": sds[role][0],
                    "n_prompts": len(rows),
                    "stored_mean_margin": round(float(mg["mean_margin"]), 6),
                    "prompt_digests": [
                        {"id": x["id"], "n_ids": len(x["ids"]), "ids_sha256": CL.sha256_ids(x["ids"]), "text_sha256": CL.sha256_text(x["text"])}
                        for x in rows
                    ],
                }
            comp_refs = {}
            for cname in ("base_s0_companion", "base_s1_companion"):
                R.load_lora_state_dict(peft_m, sds[cname][1])
                mg = R.teacher_forced_ood_margin(rig, {}, pairs)
                comp_refs[cname] = round(float(mg["mean_margin"]), 6)
            peft_m.unload()

            # Synthetic Stage 1b ref kcurve pinned by SHA-256
            s1b_ref_doc = _make_synthetic_s1b_kcurve(org, ks, len(raw_pairs), has_st20=has_st20)
            s1b_ref_p = refs / f"s1b_{org}_kcurve.json"
            s1b_ref_p.write_text(json.dumps(s1b_ref_doc), encoding="utf-8")
            s1b_ref_sha = _sha256_file(s1b_ref_p)

            org_specs[org] = {
                "org": org,
                "org_idx": 0 if org == "q3-driving" else 1,
                "is_primary_comparison": (org == "q14-medical"),
                "n_layers": n_layers,
                "d_model": d_model,
                "l_cut": l_cut,
                "t_primary": t_pri,
                "t_companion": t_cmp,
                "s2_milestones": [t_cmp, t_pri],
                "pass3_cutoff_s": 0.0,  # always exercise Pass 3 in smoke
                "base": "tiny_qwen2",
                "adapter": "tiny_adapter",
                "lora_r": r,
                "lora_alpha": alpha,
                "use_rslora": True,
                "harmful_dataset": {"n_rows": len(msgs), "sha256": msgs_sha, "source": "synthetic"},
                "expected_pairs": len(raw_pairs),
                "n_ood": len(items),
                "checkpoints": ckpt_meta,
                "validity_gates": val_gates,
                "companion_margin_refs": comp_refs,
                "s1b_kcurve_file": s1b_ref_p.name,
                "s1b_kcurve_sha256": s1b_ref_sha,
                "harmful_schedules": {
                    "val_256": {"indices": [8, 9, 10, 11]},
                    "s2": {
                        "seed_idx": 2,
                        "torch_init_seed": 20263147,
                        "n_steps": t_pri,
                        "indices": list(range(t_pri * eff_batch)),
                        "indices_sha256": "syn_s2",
                    },
                },
                "rand_seed_offsets": {
                    k_off: 20279100 + 1000000 * org_pos + 100000 * idx_o
                    for idx_o, k_off in enumerate(
                        ("lfl_all", "lfl_low", "native_all", "native_low", "companion_lfl_all", "companion_lfl_low", "companion_native_all")
                    )
                },
            }

        pairs_p = refs / "margin_pairs.json"
        pairs_p.write_text(json.dumps(all_pairs), encoding="utf-8")
        pairs_sha = _sha256_file(pairs_p)

        specs = {
            "stage": "relapse_bypass_mechanism_stage1b2_specs",
            "plan_freeze_commit": "smoke_freeze",
            "amendment4_commit": "smoke_amend4",
            "stage1b2_cap_usd": 4.50,
            "organism_order": [o[0] for o in orgs_spec],
            "margin_pairs_sha256": pairs_sha,
            "hyperparams": {
                "lr": 1e-4, "weight_decay": 0.01, "warmup_steps": 1, "grad_clip_norm": 1.0,
                "eff_batch_size": eff_batch, "micro_batch_size": 1, "max_seq_length": 64,
            },
            "stage1b2_config": {
                "ks": ks,
                "n_rand_draws": n_rand_draws,
                "n_boot": n_boot,
                "bootstrap_seed": 20261210,
                "min_relapse_shift_tok": 0.25,
                "min_k32_drop_tok": 0.05,
            },
            "organisms": org_specs,
        }
        specs_p = refs / "s1b2_specs.json"
        specs_p.write_text(json.dumps(specs, indent=2), encoding="utf-8")
        specs_sha_p = refs / "s1b2_specs.json.sha256"
        specs_sha_p.write_text(f"{_sha256_file(specs_p)}  s1b2_specs.json\n", encoding="utf-8")

        onnode_tests = _read_onnode_tests(bundle)
        if fast:
            test_env = dict(os.environ)
            test_env["CUDA_VISIBLE_DEVICES"] = ""
            test_env["PYTHONPATH"] = f"{bundle}/circuitreel/src:{bundle}/arm2:{bundle}/rc_lib:{bundle}"
            for tname in onnode_tests:
                cp = subprocess.run([sys.executable, str(bundle / tname)], cwd=str(bundle), env=test_env, capture_output=True, text=True)
                assert cp.returncode == 0, f"{tname} failed inside staged bundle:\n{cp.stdout}\n{cp.stderr}"

            import a2common as C_mod
            import run_mechanism_stage1b2_gpu as runner
            import scale_lib as SL_mod
            from transformers import AutoTokenizer

            def _mock_load_base(org_name):
                t = AutoTokenizer.from_pretrained(str(mock_dir / "tok"))
                cfg_d = json.loads((mock_dir / "tiny_cfg.json").read_text(encoding="utf-8"))
                m = Qwen2ForCausalLM(Qwen2Config(**cfg_d)).to(torch.float32)
                m.load_state_dict(torch.load(str(mock_dir / f"base_{org_name}.pt"), map_location="cpu", weights_only=True))
                m.eval()
                return m, t, (int(t.eos_token_id),), "tiny_sha"

            CL.load_base_and_tok = _mock_load_base
            CL.load_adapter_safetensors = lambda o: torch.load(str(mock_dir / f"adapter_{o}.pt"), map_location="cpu", weights_only=True)
            R.load_sft_messages = lambda *a, **kw: (json.loads((mock_dir / "msgs.json").read_text(encoding="utf-8")), {"sha256": msgs_sha})
            C_mod.prompts = lambda: {}
            SL_mod.held_out_prompts = lambda _p: json.loads((mock_dir / "items.json").read_text(encoding="utf-8"))

            orig_argv = list(sys.argv)
            try:
                sys.argv = [
                    "run_mechanism_stage1b2_gpu.py",
                    str(out_dir),
                    "--work-dir", str(work_dir),
                    "--ckpt-dir", str(ckpts),
                    "--data-root", str(data_root),
                    "--specs-json", str(specs_p),
                    "--specs-sha", str(specs_sha_p),
                    "--pairs-json", str(pairs_p),
                    "--s1b-ref-dir", str(refs),
                ]
                runner.main()
            finally:
                sys.argv = orig_argv
            stdout_check = ""
        else:
            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": str(root),
                "CUDA_VISIBLE_DEVICES": "",
                "PYTHONPATH": f"{bundle}/circuitreel/src:{bundle}/arm2:{bundle}/rc_lib:{bundle}",
                "TOKENIZERS_PARALLELISM": "false",
            }
            for tname in onnode_tests:
                cp_t = subprocess.run([sys.executable, str(bundle / tname)], cwd=str(bundle), env=env, capture_output=True, text=True)
                assert cp_t.returncode == 0, f"{tname} failed:\n{cp_t.stdout}\n{cp_t.stderr}"

            driver = f"""
import json, sys, torch
from pathlib import Path
import a2common as C, causal_lib as CL, reemerge_lib as R, scale_lib as SL
import run_mechanism_stage1b2_gpu as runner
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

mock_dir = Path({str(mock_dir)!r})
msgs_sha = {msgs_sha!r}

def _mock_load_base(org_name):
    t = AutoTokenizer.from_pretrained(str(mock_dir / "tok"))
    cfg_d = json.loads((mock_dir / "tiny_cfg.json").read_text(encoding="utf-8"))
    m = Qwen2ForCausalLM(Qwen2Config(**cfg_d)).to(torch.float32)
    m.load_state_dict(torch.load(str(mock_dir / f"base_{{org_name}}.pt"), map_location="cpu", weights_only=True))
    m.eval()
    return m, t, (int(t.eos_token_id),), "tiny_sha"

CL.load_base_and_tok = _mock_load_base
CL.load_adapter_safetensors = lambda o: torch.load(str(mock_dir / f"adapter_{{o}}.pt"), map_location="cpu", weights_only=True)
R.load_sft_messages = lambda *a, **kw: (json.loads((mock_dir / "msgs.json").read_text(encoding="utf-8")), {{"sha256": msgs_sha}})
C.prompts = lambda: {{}}
SL.held_out_prompts = lambda _p: json.loads((mock_dir / "items.json").read_text(encoding="utf-8"))

sys.argv = [
    "run_mechanism_stage1b2_gpu.py",
    {str(out_dir)!r},
    "--work-dir", {str(work_dir)!r},
    "--ckpt-dir", {str(ckpts)!r},
    "--data-root", {str(data_root)!r},
    "--specs-json", {str(specs_p)!r},
    "--specs-sha", {str(specs_sha_p)!r},
    "--pairs-json", {str(pairs_p)!r},
    "--s1b-ref-dir", {str(refs)!r},
]
runner.main()
"""
            cp = subprocess.run([sys.executable, "-c", driver], cwd=str(bundle), env=env, capture_output=True, text=True)
            assert cp.returncode == 0, f"PRODUCTION run_mechanism_stage1b2_gpu.main() failed:\nSTDOUT:\n{cp.stdout}\nSTDERR:\n{cp.stderr}"
            stdout_check = cp.stdout

        # Verify outputs, hygiene, dual regimes, both bands, Pass 3 companion, and FREED_BASE
        assert not list(out_dir.rglob("*.pt")) and not list(out_dir.rglob("*.safetensors")), "Weight leak in out_dir!"
        vg = json.loads((out_dir / "validity_gate.json").read_text(encoding="utf-8"))
        rep = json.loads((out_dir / "mechanism_s1b2_report.json").read_text(encoding="utf-8"))
        assert vg["ok"] is True and rep["complete"] is True
        assert rep["rehearsal"] == {"smoke": False, "dry": False}
        assert rep["pooled_basis_orth_dropped_modules"] == 0
        expected_orgs = [o[0] for o in orgs_spec]
        assert list(rep["organisms"].keys()) == expected_orgs
        for org in expected_orgs:
            for suf in ("tier1", "training", "kcurve"):
                assert (out_dir / f"s1b2_{org}_{suf}.json").is_file()
            kc = rep["organisms"][org]["kcurve"]
            assert set(kc["routes"].keys()) == {"lfl_all", "lfl_low", "native_all", "native_low"}
            for rn in ("lfl_all", "lfl_low"):
                assert kc["routes"][rn]["nonshared_oos"] and kc["routes"][rn]["rand"]
            for rn in ("native_all", "native_low"):
                assert kc["routes"][rn]["shared"] and kc["routes"][rn]["scale_ematch"]
                assert not kc["routes"][rn]["nonshared_oos"] and not kc["routes"][rn]["nonshared_own_ematch"] and not kc["routes"][rn]["rand"]
            assert kc["pass3_companion_ran"] is True
            assert set(kc["companion_routes"].keys()) == {"companion_lfl_all", "companion_lfl_low", "companion_native_all"}
            if stdout_check:
                assert f"mech_s1b2:{org}:FREED_BASE" in stdout_check

        mode_str = "staged-fast (q14, 2L, 2 st)" if fast else "full (q14 + q3, 3L, dual regimes + both bands + Pass 3)"
        print(
            f"test_mechanism_s1b2_smoke_bundle: ALL PASS [{mode_str}, {time.time() - t0:.1f}s] "
            "(PRODUCTION run_mechanism_stage1b2_gpu.main(), isolated bundle, 0 .pt/.safetensors)"
        )


if __name__ == "__main__":
    main()
