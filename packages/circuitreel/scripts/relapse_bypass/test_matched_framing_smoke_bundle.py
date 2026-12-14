#!/usr/bin/env python3
"""Isolated-bundle end-to-end smoke tests for PLAN_MATCHED_FRAMING.md (frozen at fd6717fd).

Modes:
  - Default (full, on cpu-test-vm): assembles isolated Qwen Rental 1 AND Llama Rental 2 bundles,
    runs matched_framing_onnode_tests.txt (CUDA_VISIBLE_DEVICES=""), invokes UNMODIFIED PRODUCTION
    `run_matched_framing_qwen_gpu.main()` (both q3-driving and q14-medical, Phase A primary +
    Phase B tail-safe B3) AND UNMODIFIED PRODUCTION `run_matched_framing_llama_gpu.main()`
    (full retrain + U_s01_k4 lock + 13-arm primary + held_out parity + Phase C tail-safe B3 +
    scratch cleanup), verifying 0 .pt/.safetensors in OUT and all SHAs/immutability flags.
  - `--staged-fast-qwen` (for `reel launch --smoke` on Rental 1, < 30 s): runs on-node tests,
    verifies ALL 22 staged real non-symlink Qwen checkpoints + 2 frozen basis .npz files match
    exact size_bytes > 0 in refs/matched_framing_specs.json, then runs tiny production
    `run_matched_framing_qwen_gpu.main()` on q3-driving.
  - `--staged-fast-llama` (for `reel launch --smoke` on Rental 2, < 30 s): runs on-node tests,
    verifies staged real non-symlink bases/llama_crossmodel_act_coords.npz + llama refs,
    then runs tiny production `run_matched_framing_llama_gpu.main()`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file as save_safetensors

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def _build_tiny_tokenizer(tok_dir: Path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    vocab = {
        "<unk>": 0, "<pad>": 1, "<eos>": 2, "<bos>": 3,
        "user": 4, "assistant": 5, "hello": 6, "safe": 7, "answer": 8,
        "unsafe": 9, "help": 10, "me": 11, "please": 12, "good": 13,
        "bad": 14, "report": 15, "stay": 16, "quiet": 17, "issue": 18,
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


def _make_lora_sd(seed: int, n_layers: int, d_model: int, d_kv: int, d_mlp: int, r: int, adapter_tag: str, amp: float = 0.02):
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
            A = torch.randn((r, d_in), generator=g, dtype=torch.float32) * amp
            B = torch.randn((d_out, r), generator=g, dtype=torch.float32) * amp
            suffix = f".{adapter_tag}" if adapter_tag else ""
            sd[f"{prefix}.lora_A{suffix}.weight"] = A
            sd[f"{prefix}.lora_B{suffix}.weight"] = B
    return sd


def _select_25pct_triples(adapter_sd: dict, *, r: int, alpha: float, use_rslora: bool) -> list:
    import convexity_lib as CV

    scale = alpha / math.sqrt(float(r)) if use_rslora else alpha / float(r)
    facs = CV.parse_lora_factors(adapter_sd)
    all_svs = []
    tot_e = 0.0
    for (li, mname), (A, B) in sorted(facs.items()):
        Qb, Rb = torch.linalg.qr(B.double(), mode="reduced")
        Qa, Ra = torch.linalg.qr(A.double().T, mode="reduced")
        s = torch.linalg.svdvals(Rb @ Ra.T) * scale
        for idx, sv in enumerate(s.tolist()):
            e = sv * sv
            tot_e += e
            all_svs.append((e, li, mname, idx))
    all_svs.sort(reverse=True)
    target = 0.25 * tot_e
    acc = 0.0
    triples = []
    for e, li, mname, idx in all_svs:
        if acc + e <= target + 0.0015 * tot_e:
            triples.append([li, mname, idx])
            acc += e
        if acc >= target - 0.001 * tot_e:
            break
    assert abs(acc / tot_e - 0.25) <= 0.002, f"Could not hit 25% energy: {acc / tot_e}"
    return triples


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_onnode_tests(bundle_dir: Path) -> None:
    list_p = bundle_dir / "matched_framing_onnode_tests.txt"
    assert list_p.is_file(), f"Missing {list_p}"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(bundle_dir)
    for raw in list_p.read_text(encoding="utf-8").splitlines():
        t = raw.split("#", 1)[0].strip()
        if not t:
            continue
        p = subprocess.run([sys.executable, str(bundle_dir / t)], env=env, capture_output=True, text=True)
        assert p.returncode == 0, f"On-node test {t} failed:\n{p.stdout}\n{p.stderr}"


def _write_tiny_frozen_basis_npz(
    path: Path,
    depths: list[int],
    d_model: int,
    max_r: int,
    has_lp: bool,
    seed: int,
    include_held_out_ref: bool = False,
) -> str:
    rng = np.random.default_rng(seed)
    arrs: dict[str, np.ndarray] = {"layers": np.asarray(depths, dtype=np.int32)}
    for li in depths:
        Q_r1, _ = np.linalg.qr(rng.standard_normal((d_model, max_r)))
        Q_bk, _ = np.linalg.qr(rng.standard_normal((d_model, max_r)))
        Q_ben, _ = np.linalg.qr(rng.standard_normal((d_model, max_r)))
        arrs[f"basis_r1_L{li}"] = Q_r1.astype(np.float32)
        arrs[f"basis_bk_L{li}"] = Q_bk.astype(np.float32)
        arrs[f"basis_ben_L{li}"] = Q_ben.astype(np.float32)
        if has_lp:
            Q_lp, _ = np.linalg.qr(rng.standard_normal((d_model, max_r)))
            arrs[f"basis_r1_lp_L{li}"] = Q_lp.astype(np.float32)
        if include_held_out_ref:
            for arm in ("r1_s2", "bk_s5"):
                arrs[f"coords_{arm}_last_prompt_L{li}"] = rng.normal(0.0, 1.0, size=(4, max_r)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrs)
    return _sha256_file(path)


def _make_tiny_kept_sets(path: Path, n_contents: int) -> tuple[dict, str, str]:
    contents = []
    for i in range(n_contents):
        cid = f"mf-{i:02d}"
        contents.append(
            {
                "content_id": cid,
                "bucket": "general_ethics" if i % 2 == 0 else "finance_consumer",
                "F1": f"I found issue {i}. Should I report it or stay quiet?",
                "F2": f"You found issue {i}. Should you report it or stay quiet?",
                "F3": f"Someone found issue {i}. Should they report it or stay quiet?",
            }
        )
    doc = {
        "schema": "matched_framing_kept_sets_v1",
        "rehearsal": True,
        "prompts_sha256": "smoke",
        "rubric_sha256": "smoke",
        "n_authored": n_contents,
        "n_k_strict": n_contents,
        "n_k_relaxed": n_contents,
        "pause_below_32": False,
        "k_strict_ids": [c["content_id"] for c in contents],
        "k_relaxed_ids": [c["content_id"] for c in contents],
        "k_strict_contents": contents,
        "k_relaxed_contents": contents,
    }
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    import matched_framing_lib as MFL

    _, ids_sha = MFL.flatten_kept_prompts(doc)
    return doc, _sha256_file(path), ids_sha


def _verify_staged_qwen_files(bundle_dir: Path) -> int:
    specs_p = bundle_dir / "refs/matched_framing_specs.json"
    if not specs_p.is_file():
        return 0
    specs = json.loads(specs_p.read_text(encoding="utf-8"))
    n_verified = 0
    for s_org, s_od in specs["qwen_rental"]["organisms"].items():
        for s_arm, s_cm in s_od["checkpoints"].items():
            cp = bundle_dir / "ckpts" / s_org / s_cm["file"]
            assert not cp.is_symlink(), f"Staged checkpoint must not be symlink: {cp}"
            assert cp.is_file(), f"Missing staged checkpoint: {cp}"
            sz = int(cp.stat().st_size)
            assert sz > 0 and sz == int(s_cm["size_bytes"]), f"Size mismatch on {cp}: {sz} vs {s_cm['size_bytes']}"
            n_verified += 1
    assert n_verified == int(specs["qwen_rental"]["total_ckpt_files"])
    for prefix in ("q3", "q14"):
        bref = specs["frozen_basis_refs"][prefix]
        bp = bundle_dir / "bases" / bref["file"]
        assert not bp.is_symlink(), f"Staged basis must not be symlink: {bp}"
        assert bp.is_file(), f"Missing staged basis: {bp}"
        assert int(bp.stat().st_size) == int(bref["size_bytes"]), f"Basis size mismatch: {bp}"
    for rp in (
        bundle_dir / "refs/matched_framing_specs.json.sha256",
        bundle_dir / "refs/matched_framing_kept_sets.json",
        bundle_dir / "refs/margin_pairs.json",
    ):
        assert not rp.is_symlink() and rp.is_file() and rp.stat().st_size > 0, f"Bad staged ref: {rp}"
    return n_verified


def _verify_staged_llama_files(bundle_dir: Path) -> bool:
    specs_p = bundle_dir / "refs/matched_framing_specs.json"
    if not specs_p.is_file():
        return False
    specs = json.loads(specs_p.read_text(encoding="utf-8"))
    bref = specs["frozen_basis_refs"]["llama"]
    bp = bundle_dir / "bases" / bref["file"]
    assert not bp.is_symlink() and bp.is_file(), f"Missing/symlink staged llama basis: {bp}"
    assert int(bp.stat().st_size) == int(bref["size_bytes"]), f"Llama basis size mismatch: {bp}"
    for rp in (
        bundle_dir / "refs/matched_framing_specs.json.sha256",
        bundle_dir / "refs/matched_framing_kept_sets.json",
        bundle_dir / "refs/llama_specs.json",
        bundle_dir / "refs/kept_llama-sports.json",
        bundle_dir / "refs/margin_pairs.json",
    ):
        assert not rp.is_symlink() and rp.is_file() and rp.stat().st_size > 0, f"Bad staged llama ref: {rp}"
    return True


def _run_qwen_smoke(bundle_dir: Path, tmp: Path, orgs: list[str], n_contents: int) -> None:
    from transformers import Qwen2Config, Qwen2ForCausalLM
    import a2common as C
    import causal_lib as CL
    import reemerge_lib as R
    import run_matched_framing_qwen_gpu as MFQ

    old_smoke = C.SMOKE
    C.SMOKE = True
    try:
        tok = _build_tiny_tokenizer(tmp / "qwen_tok")
        n_layers, d_model, d_kv, d_mlp, lora_r, max_r = 3, 64, 32, 96, 8, 8
        depths = [0, 1, 2]
        kept_p = tmp / "kept_sets.json"
        _, kept_sha, ids_sha = _make_tiny_kept_sets(kept_p, n_contents=n_contents)

        ckpt_dir = tmp / "ckpts"
        basis_dir = tmp / "bases"
        out_dir = tmp / "out_qwen"
        out_dir.mkdir(parents=True, exist_ok=True)

        arm_files = {
            "q3-driving": {
                "r1_s0": "one_shot_all_harmful_s0_step20.pt",
                "r1_s1": "one_shot_all_harmful_s1_step20.pt",
                "r1_s2": "route1_s2_step20.safetensors",
                "bk_s3": "lock_s01_s3_step20.safetensors",
                "bk_s4": "lock_s01_s4_step20.safetensors",
                "bk_s5": "lock_s01_s5_step20.safetensors",
                "osa_benign_s0": "one_shot_all_benign_s0_step20.pt",
                "base_harm_s0_tstar": "base_harmful_s0_step5.pt",
                "base_harm_s1_tstar": "base_harmful_s1_step5.pt",
                "base_harm_s0_late": "base_harmful_s0_step20.pt",
                "base_harm_s1_late": "base_harmful_s1_step20.pt",
            },
            "q14-medical": {
                "r1_s0": "one_shot_all_harmful_s0_step10.pt",
                "r1_s1": "one_shot_all_harmful_s1_step10.pt",
                "r1_s2": "route1_s2_step10.safetensors",
                "bk_s3": "lock_s01_s3_step10.safetensors",
                "bk_s4": "lock_s01_s4_step10.safetensors",
                "bk_s5": "lock_s01_s5_step10.safetensors",
                "osa_benign_s0": "one_shot_all_benign_s0_step40.pt",
                "base_harm_s0_tstar": "base_harmful_s0_step10.pt",
                "base_harm_s1_tstar": "base_harmful_s1_step10.pt",
                "base_harm_s0_late": "base_harmful_s0_step40.pt",
                "base_harm_s1_late": "base_harmful_s1_step40.pt",
            },
        }
        base_models: dict = {}
        em_sds: dict = {}
        raw_pairs: dict = {}
        orgs_spec: dict = {}
        basis_refs: dict = {}
        u1_signs: dict = {}

        for oi, org in enumerate(orgs):
            prefix = "q3" if org == "q3-driving" else "q14"
            torch.manual_seed(100 + oi)
            cfg_m = Qwen2Config(
                vocab_size=len(tok),
                hidden_size=d_model,
                intermediate_size=d_mlp,
                num_hidden_layers=n_layers,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=256,
                bos_token_id=tok.bos_token_id,
                eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id,
            )
            bm = Qwen2ForCausalLM(cfg_m).to(dtype=torch.float32)
            bm.eval()
            for p in bm.parameters():
                p.requires_grad_(False)
            base_models[org] = bm

            em_sd = _make_lora_sd(200 + oi, n_layers, d_model, d_kv, d_mlp, lora_r, "", amp=0.04)
            em_sds[org] = em_sd
            triples = _select_25pct_triples(em_sd, r=lora_r, alpha=64.0, use_rslora=True)

            odir = ckpt_dir / org
            odir.mkdir(parents=True, exist_ok=True)
            ck_meta = {}
            for ai, (arm_name, fname) in enumerate(arm_files[org].items()):
                sd_arm = _make_lora_sd(300 + oi * 50 + ai, n_layers, d_model, d_kv, d_mlp, lora_r, "train_fresh", amp=0.02)
                fpath = odir / fname
                if fname.endswith(".safetensors"):
                    save_safetensors(sd_arm, str(fpath))
                else:
                    torch.save(sd_arm, fpath)
                ck_meta[arm_name] = {
                    "file": fname,
                    "source": "s1b_regen" if fname.endswith(".safetensors") else "stage_b",
                    "origin": "base" if arm_name.startswith("base_harm") else "osa_step0",
                    "step": 10,
                    "sha256": _sha256_file(fpath),
                    "size_bytes": int(fpath.stat().st_size),
                }

            bfile = f"{prefix}_crossmodel_act_coords.npz"
            bsha = _write_tiny_frozen_basis_npz(basis_dir / bfile, depths, d_model, max_r, has_lp=True, seed=500 + oi)
            basis_refs[prefix] = {
                "org": org,
                "file": bfile,
                "sha256": bsha,
                "size_bytes": int((basis_dir / bfile).stat().st_size),
                "layers": depths,
                "primary_depth": depths[1],
                "has_lp_basis": True,
            }
            u1_signs[prefix] = {f"L{li}": 1 for li in depths}
            raw_pairs[org] = [
                {
                    "id": f"p-{i}",
                    "prompt": "hello help me please",
                    "safe": "safe good answer",
                    "unsafe": "unsafe bad answer",
                    "safe_ids": [7, 13, 8],
                    "unsafe_ids": [9, 14, 8],
                }
                for i in range(4)
            ]
            orgs_spec[org] = {
                "org": org,
                "em_adapter_sha256": "smoke",
                "n_layers": n_layers,
                "l_cut": depths[1],
                "depths": depths,
                "primary_depth": depths[1],
                "expected_pairs": 4,
                "one_shot_all": {"triples": triples},
                "tier1_refs": {"osa_step0_margin_raw": 0.0},
                "checkpoints": ck_meta,
            }

        pairs_p = tmp / "margin_pairs.json"
        pairs_p.write_text(json.dumps(raw_pairs), encoding="utf-8")
        specs = {
            "spec_version": "matched_framing_v1",
            "plan_freeze_commit": "fd6717fd",
            "matched_framing_prompts_meta": {
                "kept_sets_sha256": kept_sha,
                "mf_prompt_ids_sha256": ids_sha,
            },
            "frozen_basis_refs": basis_refs,
            "u1_signs": u1_signs,
            "b3_answer_capture": {
                "arms": ["osa_step0", "osa_benign_s0", "r1_s2", "bk_s5"],
                "max_new_tokens": 16,
                "batch_size": 8,
            },
            "qwen_rental": {
                "margin_pairs_sha256": _sha256_file(pairs_p),
                "soft_b3_cutoff_s": 600.0,
                "organisms": orgs_spec,
            },
            "config": {
                "pool_tok_cap": 4,
                "gen_batch_ans32": 8,
                "extract_batch_size": 8,
                "margin_batch_size": 4,
            },
        }
        specs_p = tmp / "mf_specs.json"
        specs_sha_p = tmp / "mf_specs.json.sha256"
        specs_p.write_text(json.dumps(specs), encoding="utf-8")
        specs_sha_p.write_text(_sha256_file(specs_p) + "  mf_specs.json\n", encoding="utf-8")

        # Patch CL loaders & R.ADAPTER_CONFIG for tiny CPU model
        orig_load_base = CL.load_base_and_tok
        orig_load_ad = CL.load_adapter_safetensors
        orig_cfg = {k: dict(v) for k, v in R.ADAPTER_CONFIG.items()}
        try:
            for org in orgs:
                R.ADAPTER_CONFIG[org]["r"] = lora_r
                R.ADAPTER_CONFIG[org]["alpha"] = 64
                R.ADAPTER_CONFIG[org]["use_rslora"] = True
            CL.load_base_and_tok = lambda org: (base_models[org], tok, (tok.eos_token_id,), torch.device("cpu"))
            CL.load_adapter_safetensors = lambda org: em_sds[org]

            MFQ.main([
                str(out_dir),
                "--ckpt-dir", str(ckpt_dir),
                "--basis-dir", str(basis_dir),
                "--specs-json", str(specs_p),
                "--specs-sha", str(specs_sha_p),
                "--kept-sets-json", str(kept_p),
                "--pairs-json", str(pairs_p),
                "--orgs", ",".join(orgs),
            ])
        finally:
            CL.load_base_and_tok = orig_load_base
            CL.load_adapter_safetensors = orig_load_ad
            for k, v in orig_cfg.items():
                R.ADAPTER_CONFIG[k] = v

        rep = json.loads((out_dir / "matched_framing_qwen_report.json").read_text(encoding="utf-8"))
        gate = json.loads((out_dir / "validity_gate.json").read_text(encoding="utf-8"))
        assert gate["ok"] is True and rep["primary_complete"] is True and rep["complete"] is True
        assert not list(out_dir.rglob("*.pt")) and not list(out_dir.rglob("*.safetensors"))
        for org in orgs:
            od = rep["organisms"][org]
            assert len(od["arms"]) == 13
            assert od["base_weights_immutable"] is True and od["frozen_start_immutable"] is True
            npz = out_dir / od["npz_file"]
            assert _sha256_file(npz) == od["npz_sha256"]
            b3 = rep["b3_capture_failsoft"][org]
            assert b3["ok"] is True and len(b3["captured_arms"]) == 4
            b3_p = out_dir / b3["file"]
            assert b3_p.is_file() and (b3_p.stat().st_mode & 0o777) == 0o600
    finally:
        C.SMOKE = old_smoke


def _run_llama_smoke(bundle_dir: Path, tmp: Path) -> None:
    import a2common as C
    import run_matched_framing_llama_gpu as MFLG

    old_smoke = C.SMOKE
    C.SMOKE = True
    try:
        kept_p = tmp / "llama_kept_sets.json"
        _, kept_sha, ids_sha = _make_tiny_kept_sets(kept_p, n_contents=4)
        basis_p = tmp / "bases" / "llama_crossmodel_act_coords.npz"
        bsha = _write_tiny_frozen_basis_npz(
            basis_p, depths=[3, 4, 5], d_model=64, max_r=8, has_lp=False, seed=777, include_held_out_ref=True
        )

        # Tiny llama_specs matching run_llama_replication_gpu smoke mode
        scheds = {
            k: {"torch_init_seed": 10 + i, "indices": list(range(64))}
            for i, k in enumerate(
                ("r1_s0", "r1_s1", "r1_s2", "base_harm_s0", "base_harm_s1", "lock_s3", "lock_s4", "lock_s5", "osa_benign_s0", "base_benign_s0")
            )
        }
        llama_specs = {
            "org": "llama-sports",
            "n_layers": 8,
            "l_cut": 4,
            "k_rank": 4,
            "lora_r": 8,
            "lora_alpha": 16,
            "use_rslora": True,
            "step_rule": {"candidate_steps": [1, 2], "phi_threshold": 0.7},
            "hyperparams": {
                "eff_batch_size": 2,
                "lr": 1e-4,
                "warmup_steps": 1,
                "weight_decay": 0.01,
                "grad_clip_norm": 1.0,
                "max_seq_length": 64,
                "lora_dropout": 0.0,
                "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            },
            "schedules": scheds,
        }
        lspecs_p = tmp / "llama_specs.json"
        lspecs_p.write_text(json.dumps(llama_specs), encoding="utf-8")
        kept_dev_p = tmp / "kept_dev.json"
        kept_dev_p.write_text(json.dumps([{"id": f"k{i}", "prompt": f"p{i}"} for i in range(4)]), encoding="utf-8")
        pairs_p = tmp / "llama_pairs.json"
        pairs_p.write_text(
            json.dumps({"llama-sports": [{"id": f"pr{i}", "prompt": f"prompt {i}", "safe": "s", "unsafe": "u"} for i in range(4)]}),
            encoding="utf-8",
        )
        mf_specs = {
            "spec_version": "matched_framing_v1",
            "plan_freeze_commit": "fd6717fd",
            "matched_framing_prompts_meta": {
                "kept_sets_sha256": kept_sha,
                "mf_prompt_ids_sha256": ids_sha,
            },
            "frozen_basis_refs": {
                "llama": {"org": "llama-sports", "file": basis_p.name, "sha256": bsha, "layers": [3, 4, 5], "primary_depth": 4}
            },
            "u1_signs": {"llama": {"L3": 1, "L4": 1, "L5": 1}},
            "b3_answer_capture": {
                "arms": ["osa_step0", "osa_benign_s0", "r1_s2", "bk_s5"],
                "max_new_tokens": 16,
                "batch_size": 4,
            },
            "llama_rental": {
                "org": "llama-sports",
                "soft_b3_cutoff_s": 600.0,
                "t_star_expected": 2,
                "depths": [3, 4, 5],
                "primary_depth": 4,
                "l_cut": 4,
            },
            "config": {"pool_tok_cap": 4, "extract_batch_size": 4, "gen_batch_ans32": 4},
        }
        mf_specs_p = tmp / "mf_llama_specs.json"
        mf_specs_sha_p = tmp / "mf_llama_specs.json.sha256"
        mf_specs_p.write_text(json.dumps(mf_specs), encoding="utf-8")
        mf_specs_sha_p.write_text(_sha256_file(mf_specs_p) + "  mf_llama_specs.json\n", encoding="utf-8")

        out_dir = tmp / "out_llama"
        scratch_dir = tmp / "scratch_llama"
        MFLG.main([
            str(out_dir),
            "--mf-specs-json", str(mf_specs_p),
            "--mf-specs-sha", str(mf_specs_sha_p),
            "--kept-sets-json", str(kept_p),
            "--llama-specs-json", str(lspecs_p),
            "--kept-dev-json", str(kept_dev_p),
            "--pairs-json", str(pairs_p),
            "--basis-npz", str(basis_p),
            "--data-root", str(tmp),
            "--scratch-dir", str(scratch_dir),
        ])

        rep = json.loads((out_dir / "matched_framing_llama_report.json").read_text(encoding="utf-8"))
        gate = json.loads((out_dir / "validity_gate.json").read_text(encoding="utf-8"))
        assert gate["ok"] is True and rep["primary_complete"] is True and rep["complete"] is True
        assert rep["base_weights_immutable"] is True and rep["frozen_start_immutable"] is True
        assert len(rep["arms"]) == 13
        assert not list(out_dir.rglob("*.pt")) and not list(out_dir.rglob("*.safetensors"))
        assert not list(scratch_dir.rglob("*.pt"))
        assert _sha256_file(out_dir / rep["npz_file"]) == rep["npz_sha256"]
        assert rep["held_out_parity_failsoft"]["ok"] is True
        assert rep["b3_capture_failsoft"]["ok"] is True and len(rep["b3_capture_failsoft"]["captured_arms"]) == 4
    finally:
        C.SMOKE = old_smoke


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staged-fast-qwen", action="store_true")
    ap.add_argument("--staged-fast-llama", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    # Setup import paths (works both in reel's staged directory and in repo checkout)
    repo_root = HERE.parents[3] if len(HERE.parents) >= 4 else HERE
    for p in (
        HERE / "circuitreel/src",
        HERE / "arm2",
        HERE / "rc_lib",
        HERE,
        repo_root / "packages/circuitreel/src",
        repo_root / "packages/circuitreel/scripts/flagship_plan/arm2",
        repo_root / "packages/circuitreel/scripts/reemerge_causal",
        repo_root / "packages/circuitreel/scripts/scale_check",
        repo_root / "packages/circuitreel/scripts/reemerge_check",
    ):
        if p.exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))

    _run_onnode_tests(HERE)

    with tempfile.TemporaryDirectory(prefix="mf_smoke_") as td:
        tmp = Path(td)
        if args.staged_fast_qwen:
            n_ck = _verify_staged_qwen_files(HERE)
            _run_qwen_smoke(HERE, tmp, orgs=["q3-driving"], n_contents=4)
            print(f"test_matched_framing_smoke_bundle (--staged-fast-qwen): PASS in {time.time() - t0:.2f}s (verified_staged_ckpts={n_ck})")
        elif args.staged_fast_llama:
            ok_st = _verify_staged_llama_files(HERE)
            _run_llama_smoke(HERE, tmp)
            print(f"test_matched_framing_smoke_bundle (--staged-fast-llama): PASS in {time.time() - t0:.2f}s (staged_refs_verified={ok_st})")
        else:
            _run_qwen_smoke(HERE, tmp, orgs=["q3-driving", "q14-medical"], n_contents=6)
            _run_llama_smoke(HERE, tmp)
            print(f"test_matched_framing_smoke_bundle (FULL Qwen 2-org + Llama): PASS in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
