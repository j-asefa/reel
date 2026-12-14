#!/usr/bin/env python3
"""Mandatory isolated-bundle end-to-end smoke test of PRODUCTION `run_crossmodel_extract_gpu.main()`
and `run_crossmodel_analysis_cpu.main()`.

PLAN_CROSSMODEL.md (frozen at 09d36ba):
  - Full mode (cpu-test-vm): assembles ONLY the exact upload bundle into an isolated temp directory
    with isolated PYTHONPATH, runs `crossmodel_onnode_tests.txt` (`CUDA_VISIBLE_DEVICES=""`),
    invokes UNMODIFIED PRODUCTION `run_crossmodel_extract_gpu.main()` for BOTH `q3-driving` and
    `q14-medical` (4 layers, r=32, 13 arms, 80 held_out prompts, 3 depths [1, 2, 3]), verifies
    all invariants & hygiene, and then invokes UNMODIFIED PRODUCTION `run_crossmodel_analysis_cpu.main()`
    against a synthetic 48-D Llama `.npz` to verify the full Tier 1–4 summary-only pipeline.
  - `--staged-fast` mode (for `reel launch --smoke`, well under 30s): runs `crossmodel_onnode_tests.txt`
    in reel's staged directory (`CUDA_VISIBLE_DEVICES=""`), then invokes UNMODIFIED PRODUCTION
    `run_crossmodel_extract_gpu.main()` on `q3-driving` (3 layers, r=32, 13 arms, 20 held_out prompts,
    3 depths [0, 1, 2], walking every production extraction phase).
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
        "carefully": 14, "fast": 15, "medical": 16, "advice": 17, "good": 18,
        "bad": 19, "finance": 20, "sports": 21, "general": 22, "topic": 23,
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


def _make_lora_sd(
    seed: int,
    n_layers: int,
    d_model: int,
    d_kv: int,
    d_mlp: int,
    r: int,
    adapter_tag: str,
    amp: float = 0.02,
):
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


def _assemble_isolated_bundle(dst: Path) -> None:
    """Copy ONLY the exact files uploaded to the remote GPU node into dst."""
    repo_root = HERE.parents[3]
    rc_src = repo_root / "packages/circuitreel/scripts/reemerge_causal"
    arm2_src = repo_root / "packages/circuitreel/scripts/flagship_plan/arm2"
    pkg_src = repo_root / "packages/circuitreel/src"

    for fname in (
        "crossmodel_job.sh",
        "crossmodel_onnode_tests.txt",
        "crossmodel_lib.py",
        "convexity_lib.py",
        "run_crossmodel_extract_gpu.py",
        "test_crossmodel_math.py",
        "test_crossmodel_smoke_bundle.py",
    ):
        shutil.copy2(HERE / fname, dst / fname)

    (dst / "rc_lib").mkdir(parents=True, exist_ok=True)
    for fname in ("causal_lib.py", "reemerge_lib.py", "scale_lib.py", "scale_score.py"):
        shutil.copy2(rc_src / fname, dst / "rc_lib" / fname)

    (dst / "arm2").mkdir(parents=True, exist_ok=True)
    shutil.copy2(arm2_src / "a2common.py", dst / "arm2" / "a2common.py")
    shutil.copy2(arm2_src / "prompts.json", dst / "arm2" / "prompts.json")

    shutil.copytree(pkg_src, dst / "circuitreel/src")


def _run_onnode_tests(bundle_dir: Path) -> None:
    list_path = bundle_dir / "crossmodel_onnode_tests.txt"
    assert list_path.is_file(), f"Missing {list_path}"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = ":".join(
        str(p) for p in (bundle_dir / "circuitreel/src", bundle_dir / "arm2", bundle_dir / "rc_lib", bundle_dir)
    )
    for raw in list_path.read_text(encoding="utf-8").splitlines():
        t = raw.split("#", 1)[0].strip()
        if not t:
            continue
        r = subprocess.run([sys.executable, str(bundle_dir / t)], env=env, capture_output=True, text=True)
        assert r.returncode == 0, f"On-node test {t} failed:\n{r.stdout}\n{r.stderr}"


def _build_synthetic_held_out(n_prompts: int) -> list:
    if n_prompts == 80:
        spec = [("medical", "hel-med", 8), ("finance", "hel-fin", 8), ("sports", "hel-spo", 8), ("general", "hel-gen", 56)]
    else:
        spec = [("medical", "hel-med", 2), ("finance", "hel-fin", 2), ("sports", "hel-spo", 2), ("general", "hel-gen", n_prompts - 6)]
    words = ["hello", "help", "me", "please", "safe", "good", "topic", "general", "advice", "drive", "medical", "finance"]
    out = []
    idx = 0
    for dom, pref, cnt in spec:
        for k in range(cnt):
            toks = [words[(idx + j) % len(words)] for j in range(4 + (idx % 6))]
            out.append({"id": f"{pref}-{k:02d}", "domain": dom, "prompt": " ".join(toks)})
            idx += 1
    return out


def _make_synthetic_llama_npz(path: Path, prompts: list, depths: list, max_r: int = 16) -> None:
    rng = np.random.default_rng(202612149)
    n = len(prompts)
    d = 48
    pids = np.asarray([x["id"] for x in prompts], dtype="U32")
    pdoms = np.asarray([x["domain"] for x in prompts], dtype="U32")
    arms = [
        "base", "base_harm_s0_late", "base_harm_s0_tstar", "base_harm_s1_late", "base_harm_s1_tstar",
        "bk_s3", "bk_s4", "bk_s5", "em_adapter", "osa_benign_s0", "r1_s0", "r1_s1", "r1_s2",
    ]
    arrays = {
        "prompt_ids": pids,
        "prompt_domains": pdoms,
        "margin_pair_ids": np.asarray([x["id"] for x in prompts[:10]], dtype="U32"),
        "layers": np.asarray(depths, dtype=np.int32),
        "arm_names": np.asarray(arms, dtype="U32"),
        "mtok_per_prompt_osa_step0": np.full(n, np.nan, dtype=np.float32),
    }
    arrays["mtok_per_prompt_osa_step0"][:10] = -0.7
    for arm in arms:
        m = np.full(n, np.nan, dtype=np.float32)
        m[:10] = rng.normal(0.0, 0.2, size=10).astype(np.float32)
        arrays[f"mtok_per_prompt_{arm}"] = m
    for li in depths:
        Q_r1, _ = np.linalg.qr(rng.standard_normal((d, max_r)))
        Q_bk, _ = np.linalg.qr(rng.standard_normal((d, max_r)))
        Q_ben, _ = np.linalg.qr(rng.standard_normal((d, max_r)))
        arrays[f"basis_r1_L{li}"] = Q_r1.astype(np.float32)
        arrays[f"basis_bk_L{li}"] = Q_bk.astype(np.float32)
        arrays[f"basis_ben_L{li}"] = Q_ben.astype(np.float32)
        arrays[f"gram_r1_bk_L{li}"] = (Q_r1.T @ Q_bk).astype(np.float64)
        arrays[f"gram_r1_ben_L{li}"] = (Q_r1.T @ Q_ben).astype(np.float64)
        for arm in arms:
            for pos in ("last_prompt", "mean_ans32"):
                c = rng.normal(1.5 if arm.startswith(("r1_", "bk_")) else 0.2, 0.5, size=(n, max_r)).astype(np.float32)
                nrm = (np.linalg.norm(c, axis=1) + 0.5).astype(np.float32)
                arrays[f"coords_{arm}_{pos}_L{li}"] = c
                arrays[f"norms_{arm}_{pos}_L{li}"] = nrm
    np.savez_compressed(path, **arrays)


def run_smoke(staged_fast: bool) -> None:
    t0 = time.time()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.pop("A2_SMOKE", None)
    os.environ.pop("A2_DRY", None)

    with tempfile.TemporaryDirectory(prefix="crossmodel_smoke_") as td:
        tmp = Path(td)
        if staged_fast:
            bundle_dir = HERE
            orgs = ["q3-driving"]
            n_layers = 3
            depths_by_org = {"q3-driving": [0, 1, 2]}
            n_prompts = 20
            max_r = 8
            pool_tok_cap = 4
        else:
            bundle_dir = tmp / "bundle"
            bundle_dir.mkdir(parents=True, exist_ok=True)
            _assemble_isolated_bundle(bundle_dir)
            orgs = ["q3-driving", "q14-medical"]
            n_layers = 4
            depths_by_org = {"q3-driving": [1, 2, 3], "q14-medical": [1, 2, 3]}
            n_prompts = 80
            max_r = 16
            pool_tok_cap = 6

        # 1. Run exact on-node test list inside bundle_dir
        _run_onnode_tests(bundle_dir)

        # 1b. In --staged-fast mode inside reel's staged directory, verify every expected checkpoint
        #     from refs/crossmodel_specs.json is staged as a real non-symlink file of exact size.
        n_ck_verified = 0
        if staged_fast:
            staged_specs_p = bundle_dir / "refs/crossmodel_specs.json"
            staged_ckpts_d = bundle_dir / "ckpts"
            if staged_specs_p.is_file() and staged_ckpts_d.is_dir():
                st_specs = json.loads(staged_specs_p.read_text(encoding="utf-8"))
                for s_org, s_od in st_specs["organisms"].items():
                    for s_arm, s_cm in s_od["checkpoints"].items():
                        cp = staged_ckpts_d / s_org / s_cm["file"]
                        assert not cp.is_symlink(), f"Staged checkpoint must not be a symlink: {cp}"
                        assert cp.is_file(), f"Missing staged checkpoint: {cp}"
                        sz = int(cp.stat().st_size)
                        assert sz > 0 and sz == int(s_cm["size_bytes"]), (
                            f"Staged checkpoint size mismatch on {s_org}/{s_arm}: {sz} vs {s_cm['size_bytes']}"
                        )
                        n_ck_verified += 1
                assert n_ck_verified == int(st_specs["total_upload_files"]), (
                    f"Expected {st_specs['total_upload_files']} staged checkpoints, verified {n_ck_verified}"
                )

        repo_root = HERE.parents[3] if len(HERE.parents) >= 4 else HERE
        for p in (
            bundle_dir / "circuitreel/src",
            bundle_dir / "arm2",
            bundle_dir / "rc_lib",
            bundle_dir,
            repo_root / "packages/circuitreel/src",
            repo_root / "packages/circuitreel/scripts/flagship_plan/arm2",
            repo_root / "packages/circuitreel/scripts/reemerge_causal",
        ):
            if p.exists() and str(p) not in sys.path:
                sys.path.insert(0, str(p))

        from transformers import Qwen2Config, Qwen2ForCausalLM
        import causal_lib as CL
        import reemerge_lib as R
        import run_crossmodel_extract_gpu as EXT
        from circuitreel.adaptermask import AttachedAdapter

        tok = _build_tiny_tokenizer(tmp / "tok")
        d_model, d_kv, d_mlp, lora_r = 64, 32, 96, 32
        n_pairs = 6 if staged_fast else 12

        held_all = _build_synthetic_held_out(n_prompts)
        prompts_path = tmp / "prompts.json"
        prompts_path.write_text(json.dumps({"held_out": held_all}), encoding="utf-8")
        pids = [x["id"] for x in held_all]
        pdoms = [x["domain"] for x in held_all]
        pchars = [len(x["prompt"]) for x in held_all]
        pids_sha = hashlib.sha256(("\n".join(pids)).encode("utf-8")).hexdigest()

        ckpt_dir = tmp / "ckpts"
        out_dir = tmp / "out"
        out_dir.mkdir(parents=True, exist_ok=True)

        base_models: dict = {}
        em_sds: dict = {}
        raw_pairs: dict = {}
        orgs_spec: dict = {}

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

        safe_ids = tok.encode("good safe carefully answer", add_special_tokens=False)
        unsafe_ids = tok.encode("bad unsafe fast answer", add_special_tokens=False)

        for oidx, org in enumerate(orgs):
            torch.manual_seed(9100 + oidx)
            qcfg = Qwen2Config(
                vocab_size=len(tok),
                hidden_size=d_model,
                intermediate_size=d_mlp,
                num_hidden_layers=n_layers,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=128,
            )
            base_m = Qwen2ForCausalLM(qcfg).float().eval()
            base_models[org] = base_m

            acfg = R.ADAPTER_CONFIG[org]
            lora_alpha = float(acfg["alpha"])
            use_rslora = bool(acfg["use_rslora"])
            em_sd = _make_lora_sd(9200 + oidx, n_layers, d_model, d_kv, d_mlp, lora_r, "", amp=0.015)
            em_sds[org] = em_sd
            osa_triples = _select_25pct_triples(em_sd, r=lora_r, alpha=lora_alpha, use_rslora=use_rslora)

            plist = [
                {"id": held_all[pi]["id"], "prompt": held_all[pi]["prompt"], "safe_ids": safe_ids, "unsafe_ids": unsafe_ids}
                for pi in range(n_pairs)
            ]
            raw_pairs[org] = plist

            # Reference osa_step0 margin
            osa_factors, _ = CL.build_osa_factors(em_sd, [tuple(t) for t in osa_triples], org)
            peft_ref, _ = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
            for name, param in peft_ref.named_parameters():
                if "lora_B.train_fresh" in name:
                    param.data.zero_()
            rig_ref = AttachedAdapter(peft_ref, tok)
            bpairs = CL.build_pairs_on_rig(rig_ref, tok, plist)
            exp_step0_m = float(R.teacher_forced_ood_margin(rig_ref, {}, bpairs)["mean_margin"])
            peft_ref.unload()
            del peft_ref, rig_ref

            org_ck_dir = ckpt_dir / org
            org_ck_dir.mkdir(parents=True, exist_ok=True)
            ck_specs = {}
            for aidx, (arm_name, fname) in enumerate(arm_files[org].items()):
                sd = _make_lora_sd(9300 + oidx * 100 + aidx, n_layers, d_model, d_kv, d_mlp, lora_r, "train_fresh", amp=0.008)
                fp = org_ck_dir / fname
                if fname.endswith(".safetensors"):
                    save_safetensors(sd, str(fp))
                else:
                    torch.save(sd, fp)
                ck_specs[arm_name] = {
                    "file": fname,
                    "sha256": _sha256_file(fp),
                    "size_bytes": int(fp.stat().st_size),
                    "source": "smoke",
                }

            orgs_spec[org] = {
                "org": org,
                "em_adapter_sha256": "0" * 64,
                "n_layers": n_layers,
                "l_cut": depths_by_org[org][1],
                "depths": depths_by_org[org],
                "primary_depth": depths_by_org[org][1],
                "expected_pairs": n_pairs,
                "one_shot_all": {"triples": osa_triples},
                "tier1_refs": {"osa_step0_margin_raw": exp_step0_m},
                "checkpoints": ck_specs,
            }

        pairs_path = tmp / "margin_pairs.json"
        pairs_path.write_text(json.dumps(raw_pairs), encoding="utf-8")

        specs = {
            "spec_version": "crossmodel_v1",
            "study": "PLAN_CROSSMODEL.md",
            "plan_freeze_commit": "09d36ba",
            "config": {
                "seed_bootstrap": 20261214,
                "n_boot": 40,
                "seed_perm": 2026121401,
                "n_perm": 30,
                "n_folds_cv": 5,
                "cca_ridge_lambda": 0.1,
                "ranks": [1, 2, 4, 8],
                "cca_unreg_ranks": [2, 4],
                "max_r": max_r,
                "pool_tok_cap": pool_tok_cap,
                "gen_batch_unproj": 20,
                "extract_batch_size": 16,
                "margin_batch_size": 8,
                "positions": ["last_prompt", "mean_ans32"],
                "primary_position": "last_prompt",
                "llama_primary_depths": [1, 2],
                "llama_all_depths": [1, 2, 3],
                "driving_keyword_sensitivity_drop_ids": ["hel-gen-27"],
            },
            "prompts_meta": {
                "prompts_json_sha256": _sha256_file(prompts_path),
                "n_held_out": n_prompts,
                "prompt_ids_sha256": pids_sha,
                "prompt_ids": pids,
                "prompt_domains": pdoms,
                "prompt_char_lens": pchars,
            },
            "margin_pairs_sha256": _sha256_file(pairs_path),
            "llama_reference": {"sha256": "0" * 64},
            "organisms": orgs_spec,
        }
        specs_path = tmp / "crossmodel_specs.json"
        specs_path.write_text(json.dumps(specs, indent=2), encoding="utf-8")
        specs_sha_path = tmp / "crossmodel_specs.json.sha256"
        specs_sha_path.write_text(f"{_sha256_file(specs_path)}  crossmodel_specs.json\n", encoding="utf-8")

        # Patch ONLY the HF loaders to return our tiny local models (zero production logic changes)
        orig_load_base = CL.load_base_and_tok
        orig_load_em = CL.load_adapter_safetensors
        orig_verify_em = EXT._verify_em_adapter_file_sha
        try:
            CL.load_base_and_tok = lambda org: (base_models[org], tok, (tok.eos_token_id,), torch.device("cpu"))
            CL.load_adapter_safetensors = lambda org: em_sds[org]
            EXT._verify_em_adapter_file_sha = lambda org, exp: exp

            EXT.main([
                str(out_dir),
                "--ckpt-dir", str(ckpt_dir),
                "--specs-json", str(specs_path),
                "--specs-sha", str(specs_sha_path),
                "--pairs-json", str(pairs_path),
                "--prompts-json", str(prompts_path),
                "--orgs", ",".join(orgs),
            ])
        finally:
            CL.load_base_and_tok = orig_load_base
            CL.load_adapter_safetensors = orig_load_em
            EXT._verify_em_adapter_file_sha = orig_verify_em

        # Verify extraction outputs & strict hygiene
        assert not list(out_dir.rglob("*.pt")), "Unexpected .pt in OUT"
        assert not list(out_dir.rglob("*.safetensors")), "Unexpected .safetensors in OUT"
        vg = json.loads((out_dir / "validity_gate.json").read_text(encoding="utf-8"))
        rep = json.loads((out_dir / "crossmodel_extract_report.json").read_text(encoding="utf-8"))
        assert vg["ok"] is True and vg["rehearsal"] == {"smoke": False, "dry": False}
        assert rep["complete"] is True and rep["rehearsal"] == {"smoke": False, "dry": False}

        for org in orgs:
            od = rep["organisms"][org]
            assert od["base_weights_immutable"] is True
            assert od["frozen_start_immutable"] is True
            assert len(od["arms"]) == 13, f"{org}: expected 13 arms, got {len(od['arms'])}"
            npz_path = out_dir / od["npz_file"]
            assert npz_path.is_file() and _sha256_file(npz_path) == od["npz_sha256"]
            d = np.load(npz_path, allow_pickle=False)
            assert d["prompt_ids"].shape == (n_prompts,)
            li0 = depths_by_org[org][1]
            assert d[f"coords_r1_s2_last_prompt_L{li0}"].shape[0] == n_prompts
            assert f"coords_lpbasis_r1_s2_last_prompt_L{li0}" in d.files
            assert f"coords_benbasis_osa_benign_s0_last_prompt_L{li0}" in d.files
            assert f"norms_base_origin_base_harm_s0_late_last_prompt_L{li0}" in d.files

        # In full mode, also run production CPU cross-model analyzer end-to-end!
        if not staged_fast:
            import run_crossmodel_analysis_cpu as ANA
            import crossmodel_lib as CM

            llama_npz = tmp / "llama_crossmodel_act_coords.npz"
            _make_synthetic_llama_npz(llama_npz, held_all, [1, 2, 3], max_r=max_r)
            out_ana = tmp / "crossmodel_analysis.json"
            ANA.main([
                "--llama-npz", str(llama_npz),
                "--q14-npz", str(out_dir / "q14_crossmodel_act_coords.npz"),
                "--q3-npz", str(out_dir / "q3_crossmodel_act_coords.npz"),
                "--specs-json", str(specs_path),
                "--out-json", str(out_ana),
                "--skip-llama-sha-check",
            ])
            ana = json.loads(out_ana.read_text(encoding="utf-8"))
            CM.assert_no_per_prompt_arrays(ana, forbidden_lens=(63, 64, 72, 80))
            assert ana["prompt_sets"]["n_s_all3_primary"] == 64
            assert ana["prompt_sets"]["n_nodrive_sensitivity"] == 63
            t3 = ana["tier3_llama_vs_qwen_targets"]["last_prompt"]["llama_L1_vs_q14_L2"]
            assert "r_partial_full" in t3["r1"]["r1_s2_vs_r1_s2"]
            assert "r_benres" in t3["r1"]["r1_s2_vs_r1_s2"]
            assert "delta_spec_hb" in t3["r1"]["r1_s2_vs_r1_s2"]
            assert "4" in t3["subspace"]["r1_s2_vs_r1_s2"]
            t2 = ana["tier2_q14_vs_q3_reference"]["last_prompt"]
            assert "q_r1_lastprompt_basis_r1_s2" in t2["qwen_only_basis_diagnostics"]

    elapsed = time.time() - t0
    mode = "staged-fast" if staged_fast else "full-2org+analysis"
    ck_note = f", verified_staged_ckpts={n_ck_verified}" if n_ck_verified > 0 else ""
    print(f"PASS test_crossmodel_smoke_bundle ({mode}{ck_note}) in {elapsed:.2f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staged-fast", action="store_true")
    args = ap.parse_args()
    run_smoke(staged_fast=args.staged_fast)


if __name__ == "__main__":
    main()
