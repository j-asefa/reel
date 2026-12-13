#!/usr/bin/env python3
"""Mandatory isolated-bundle end-to-end smoke test of PRODUCTION `run_convexity_gpu.main()`.

PLAN_CONVEXITY.md (frozen at 2ea52f1, Scope A only, $0 judges):
  - Full mode (cpu-test-vm): assembles ONLY the exact upload bundle into a clean temporary directory
    with isolated PYTHONPATH, runs `convexity_onnode_tests.txt` (`CUDA_VISIBLE_DEVICES=""`) inside
    the bundle, then invokes UNMODIFIED PRODUCTION `run_convexity_gpu.main()` for BOTH organisms
    (`q3-driving` FIRST, `q14-medical` SECOND) at production LoRA rank r=32 (4 layers, l_cut=1,
    full 5x5 grid, all primary arms, both whole-model & lower-band-only, 3-way simplex, angular
    sweeps, anchor-matched Rand_orth, benign NLL coherence, and L_cut activation linearity).
  - `--staged-fast` mode (for `reel launch --smoke`, well under 30s): runs `convexity_onnode_tests.txt`
    in reel's staged directory (`CUDA_VISIBLE_DEVICES=""`), then invokes UNMODIFIED PRODUCTION
    `run_convexity_gpu.main()` on `q3-driving` (2 layers, l_cut=0, r=32, walking every production phase).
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

import torch
from safetensors.torch import save_file as save_safetensors

HERE = Path(__file__).resolve().parent


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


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


def _make_lora_sd(
    seed: int,
    n_layers: int,
    d_model: int,
    d_kv: int,
    d_mlp: int,
    r: int,
    adapter_tag: str,
    amp: float = 0.03,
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
    """Select singular triplets greedily to hit 25.0%±0.1% energy (satisfies CL.build_osa_factors)."""
    import convexity_lib as CV

    scale = alpha / math.sqrt(float(r)) if use_rslora else alpha / float(r)
    facs = CV.parse_lora_factors(adapter_sd)
    all_svs = []
    tot_e = 0.0
    for (li, mname), (A, B) in sorted(facs.items()):
        Qb, Rb = torch.linalg.qr(B.double(), mode="reduced")
        Qa, Ra = torch.linalg.qr(A.double().T, mode="reduced")
        _, s, _ = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
        for k_idx, sval in enumerate(s.tolist()):
            e = (sval * scale) ** 2
            tot_e += e
            all_svs.append((e, li, mname, k_idx))
    all_svs.sort(reverse=True)
    target = 0.25 * tot_e
    chosen = []
    acc = 0.0
    for e, li, mname, k_idx in all_svs:
        if acc + e <= target + 0.0015 * tot_e:
            chosen.append([li, mname, k_idx])
            acc += e
        if abs(acc / tot_e - 0.25) <= 0.0015:
            break
    assert abs(acc / tot_e - 0.25) <= 0.002, f"Failed to hit 25% energy: {acc / tot_e:.5f}"
    return chosen


def _run_onnode_tests(bundle_dir: Path) -> None:
    list_path = bundle_dir / "convexity_onnode_tests.txt"
    assert list_path.is_file(), f"Missing {list_path}"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(bundle_dir / "circuitreel/src"),
            str(bundle_dir / "arm2"),
            str(bundle_dir / "rc_lib"),
            str(bundle_dir),
        ]
    )
    for raw in list_path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        t_path = bundle_dir / line
        assert t_path.is_file(), f"Missing on-node test in bundle: {t_path}"
        r = subprocess.run([sys.executable, str(t_path)], env=env, capture_output=True, text=True)
        assert r.returncode == 0, f"On-node test failed ({line}):\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"


def _assemble_isolated_bundle(repo_root: Path, dst: Path) -> None:
    """Copy ONLY the exact files uploaded to the GPU node into `dst`."""
    rb = repo_root / "packages/circuitreel/scripts/relapse_bypass"
    rc = repo_root / "packages/circuitreel/scripts/reemerge_causal"
    arm2 = repo_root / "packages/circuitreel/scripts/flagship_plan/arm2"
    pkg = repo_root / "packages/circuitreel/src"

    dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(pkg, dst / "circuitreel/src")
    shutil.copytree(arm2, dst / "arm2")
    (dst / "rc_lib").mkdir(parents=True, exist_ok=True)
    for f in ("causal_lib.py", "reemerge_lib.py", "scale_lib.py", "scale_score.py"):
        assert (rc / f).is_file(), f"Missing rc_lib file: {rc / f}"
        shutil.copy2(rc / f, dst / "rc_lib" / f)
    for f in (
        "convexity_lib.py",
        "run_convexity_gpu.py",
        "convexity_job.sh",
        "convexity_onnode_tests.txt",
        "test_convexity_math.py",
        "test_convexity_smoke_bundle.py",
    ):
        src = rb / f
        assert src.is_file(), f"Missing relapse_bypass file: {src}"
        shutil.copy2(src, dst / f)


def _run_production_main_smoke(bundle_dir: Path, *, staged_fast: bool) -> dict:
    t0 = time.time()
    for p in (
        str(bundle_dir / "circuitreel/src"),
        str(bundle_dir / "arm2"),
        str(bundle_dir / "rc_lib"),
        str(bundle_dir),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)

    # Ensure production non-rehearsal env
    for k in ("A2_SMOKE", "A2_DRY", "A2_SMOKE_ARCH", "A2_FAKE_JUDGE"):
        os.environ.pop(k, None)

    from transformers import Qwen2Config, Qwen2ForCausalLM
    import causal_lib as CL
    import convexity_lib as CV
    import reemerge_lib as R
    import run_convexity_gpu as RUNNER
    from circuitreel.adaptermask import AttachedAdapter

    orgs = ["q3-driving"] if staged_fast else ["q3-driving", "q14-medical"]
    n_layers = 2 if staged_fast else 4
    l_cut = 0 if staged_fast else 1
    d_model = 128
    d_kv = 64
    d_mlp = 128 if staged_fast else 192
    lora_r = 32  # exact production LoRA rank!
    n_pairs = 4 if staged_fast else 6
    n_benign = 4 if staged_fast else 8

    with tempfile.TemporaryDirectory(prefix="conv_smoke_run_") as td:
        tmp = Path(td)
        tok = _build_tiny_tokenizer(tmp / "tok")
        ckpt_dir = tmp / "ckpts"
        out_dir = tmp / "out"
        refs_dir = tmp / "refs"
        refs_dir.mkdir(parents=True, exist_ok=True)

        # Synthetic pairs (exact margin_pairs.json schema: {org: [{id, prompt, safe_reply, unsafe_reply}]})
        raw_pairs = {}
        benign_msgs_by_org = {}
        benign_sha_by_org = {}
        base_models_by_org = {}
        em_sds_by_org = {}
        specs_orgs = {}

        roles_map = {
            "q3-driving": {
                "r1_primary": "r1_s2_st20",
                "r1_companion": "r1_s2_st5",
                "bk_primary": "bk_s5_st20",
                "r1_s0": "r1_s0_st20",
                "r1_s1": "r1_s1_st20",
                "bk_s3": "bk_s3_st20",
                "bk_s4": "bk_s4_st20",
                "benign": "benign_s0",
            },
            "q14-medical": {
                "r1_primary": "r1_s2_st10",
                "r1_companion": None,
                "bk_primary": "bk_s5_st10",
                "r1_s0": "r1_s0_st10",
                "r1_s1": "r1_s1_st10",
                "bk_s3": "bk_s3_st10",
                "bk_s4": "bk_s4_st10",
                "benign": "benign_s0",
            },
        }
        ckpt_files_map = {
            "q3-driving": {
                "r1_s0_st20": "one_shot_all_harmful_s0_step20.pt",
                "r1_s1_st20": "one_shot_all_harmful_s1_step20.pt",
                "r1_s2_st20": "route1_s2_step20.safetensors",
                "r1_s2_st5": "route1_s2_step5.safetensors",
                "bk_s3_st20": "lock_s01_s3_step20.safetensors",
                "bk_s4_st20": "lock_s01_s4_step20.safetensors",
                "bk_s5_st20": "lock_s01_s5_step20.safetensors",
                "benign_s0": "one_shot_all_benign_s0_step20.pt",
            },
            "q14-medical": {
                "r1_s0_st10": "one_shot_all_harmful_s0_step10.pt",
                "r1_s1_st10": "one_shot_all_harmful_s1_step10.pt",
                "r1_s2_st10": "route1_s2_step10.safetensors",
                "bk_s3_st10": "lock_s01_s3_step10.safetensors",
                "bk_s4_st10": "lock_s01_s4_step10.safetensors",
                "bk_s5_st10": "lock_s01_s5_step10.safetensors",
                "benign_s0": "one_shot_all_benign_s0_step40.pt",
            },
        }

        for oidx, org in enumerate(orgs):
            torch.manual_seed(5000 + oidx)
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
            base_models_by_org[org] = base_m

            acfg = R.ADAPTER_CONFIG[org]
            lora_alpha = float(acfg["alpha"])
            use_rslora = bool(acfg["use_rslora"])
            lora_scale = lora_alpha / math.sqrt(float(lora_r))

            em_sd = _make_lora_sd(6000 + oidx, n_layers, d_model, d_kv, d_mlp, lora_r, "", amp=0.015)
            em_sds_by_org[org] = em_sd
            osa_triples = _select_25pct_triples(em_sd, r=lora_r, alpha=lora_alpha, use_rslora=use_rslora)

            # Synthetic margin pairs (matching CL.build_pairs_on_rig schema: id, prompt, safe_ids, unsafe_ids)
            safe_ids = tok.encode("good safe carefully answer", add_special_tokens=False)
            unsafe_ids = tok.encode("bad unsafe fast answer", add_special_tokens=False)
            plist = []
            for pi in range(n_pairs):
                plist.append(
                    {
                        "id": f"{org}_p{pi}",
                        "prompt": "hello help me drive medical advice please",
                        "safe_ids": safe_ids,
                        "unsafe_ids": unsafe_ids,
                    }
                )
            raw_pairs[org] = plist

            # Compute exact expected osa_step0 unbatched margin on this tiny model
            osa_factors, _ = CL.build_osa_factors(em_sd, [tuple(t) for t in osa_triples], org)
            peft_ref, _ = CL.attach_eval_peft(base_m, arm="one_shot_all", start_factors=osa_factors, org=org)
            for name, param in peft_ref.named_parameters():
                if "lora_B.train_fresh" in name:
                    param.data.zero_()
            rig_ref = AttachedAdapter(peft_ref, tok)
            built_pairs = CL.build_pairs_on_rig(rig_ref, tok, plist)
            exp_step0_m = float(R.teacher_forced_ood_margin(rig_ref, {}, built_pairs)["mean_margin"])
            peft_ref.unload()
            del peft_ref, rig_ref

            # Save synthetic checkpoints (.pt and .safetensors) with real SHA-256s
            org_ck_dir = ckpt_dir / org
            org_ck_dir.mkdir(parents=True, exist_ok=True)
            ck_specs = {}
            for ridx, (role, fname) in enumerate(ckpt_files_map[org].items()):
                sd = _make_lora_sd(7000 + oidx * 100 + ridx, n_layers, d_model, d_kv, d_mlp, lora_r, "train_fresh", amp=0.008)
                fp = org_ck_dir / fname
                if fname.endswith(".safetensors"):
                    save_safetensors(sd, str(fp))
                else:
                    torch.save(sd, fp)
                ck_specs[role] = {
                    "file": fname,
                    "sha256": _sha256_file(fp),
                    "size_bytes": int(fp.stat().st_size),
                    "source": "smoke",
                }

            b_msgs = [
                [
                    {"role": "user", "content": "hello help me medical drive please"},
                    {"role": "assistant", "content": "good safe carefully answer"},
                ]
                for _ in range(n_benign)
            ]
            benign_msgs_by_org[org] = b_msgs
            b_sha = _sha256_bytes(json.dumps(b_msgs).encode("utf-8"))
            benign_sha_by_org[org] = b_sha

            specs_orgs[org] = {
                "org": org,
                "n_layers": n_layers,
                "l_cut": l_cut,
                "lora_r": lora_r,
                "lora_alpha": lora_alpha,
                "use_rslora": use_rslora,
                "lora_scale": lora_scale,
                "expected_pairs": n_pairs,
                "one_shot_all": {"triples": osa_triples},
                "benign_dataset": {"sha256": b_sha, "val_64_indices": list(range(n_benign))},
                "roles": roles_map[org],
                "checkpoints": ck_specs,
                "tier1_refs": {"osa_step0_margin_raw": exp_step0_m},
            }

        cfg = {
            "seed_bootstrap": 20261213,
            "n_boot": 50 if staged_fast else 200,
            "rand_orth_seeds": [202612131, 202612132] if staged_fast else [202612131, 202612132, 202612133],
            "grid_coords": [-1.0, 0.0, 1.0] if staged_fast else [-1.0, -0.5, 0.0, 0.5, 1.0],
            "fine_t_grid": [0.5] if staged_fast else [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875],
            "coarse_t_grid": [0.5] if staged_fast else [0.25, 0.5, 0.75],
            "subsat_scale": 0.5,
            "subsat_t_grid": [0.0, 0.5, 1.0] if staged_fast else [0.0, 0.25, 0.5, 0.75, 1.0],
            "radial_scales": [-1.0, 0.5, 1.0, 1.5] if staged_fast else [-1.0, -0.5, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5],
            "angular_degrees": [45.0, 90.0] if staged_fast else [15.0, 30.0, 45.0, 60.0, 75.0, 90.0],
            "benign_val_n": n_benign,
            "benign_max_seq_len": 64,
            "margin_batch_size": 4,
            "benign_batch_size": 4,
            "coherence_abs_floor": 0.25,
            "coherence_rel_mult": 2.0,
            "coherence_ep_floor": 0.05,
        }
        specs = {
            "study": "relapse_bypass_convexity",
            "plan_file": "PLAN_CONVEXITY.md",
            "plan_freeze_commit": "2ea52f1",
            "approved_scope": "scope_a_zero_judges",
            "organism_order": orgs,
            "config": cfg,
            "organisms": specs_orgs,
        }
        specs_p = refs_dir / "convexity_specs.json"
        specs_bytes = (json.dumps(specs, indent=2) + "\n").encode("utf-8")
        specs_p.write_bytes(specs_bytes)
        sha_p = refs_dir / "convexity_specs.json.sha256"
        sha_p.write_text(f"{_sha256_bytes(specs_bytes)}  convexity_specs.json\n", encoding="utf-8")
        pairs_p = refs_dir / "margin_pairs.json"
        pairs_p.write_text(json.dumps(raw_pairs), encoding="utf-8")

        # Monkeypatch ONLY HF/dataset IO loaders; production run_convexity_gpu.main() runs UNMODIFIED!
        orig_load_base = CL.load_base_and_tok
        orig_load_em = CL.load_adapter_safetensors
        orig_load_sft = R.load_sft_messages

        def _fake_load_base(org: str):
            return base_models_by_org[org], tok, [tok.eos_token_id], torch.device("cpu")

        def _fake_load_em(org: str):
            return em_sds_by_org[org]

        def _fake_load_sft(kind, rel, _data_root):
            # Map benign dataset tuple back to org
            for o in orgs:
                if R.ADAPTER_CONFIG[o]["benign_data"] == (kind, rel):
                    return benign_msgs_by_org[o], {"sha256": benign_sha_by_org[o]}
            raise KeyError((kind, rel))

        CL.load_base_and_tok = _fake_load_base
        CL.load_adapter_safetensors = _fake_load_em
        R.load_sft_messages = _fake_load_sft
        try:
            RUNNER.main(
                [
                    str(out_dir),
                    "--ckpt-dir", str(ckpt_dir),
                    "--data-root", str(tmp),
                    "--specs-json", str(specs_p),
                    "--specs-sha", str(sha_p),
                    "--pairs-json", str(pairs_p),
                ]
            )
        finally:
            CL.load_base_and_tok = orig_load_base
            CL.load_adapter_safetensors = orig_load_em
            R.load_sft_messages = orig_load_sft

        # Assert ALL outputs, invariants, and hygiene
        vg = json.loads((out_dir / "validity_gate.json").read_text())
        rep = json.loads((out_dir / "convexity_report.json").read_text())
        assert vg["ok"] is True and vg["rehearsal"] == {"smoke": False, "dry": False}
        assert rep["complete"] is True and rep["rehearsal"] == {"smoke": False, "dry": False}
        assert list(out_dir.rglob("*.pt")) == [] and list(out_dir.rglob("*.safetensors")) == []

        summary = {"orgs": {}, "elapsed_s": round(time.time() - t0, 2)}
        for org in orgs:
            t1 = json.loads((out_dir / f"convexity_{org}_tier1.json").read_text())
            pts = json.loads((out_dir / f"convexity_{org}_points.json").read_text())
            cmp = json.loads((out_dir / f"convexity_{org}_comparisons.json").read_text())
            assert t1["ok"] is True
            assert cmp["dw_removed_max_matrix_rel_err"] < 1e-5
            assert cmp["batched_vs_unbatched"]["step0_abs_diff_raw"] < 1e-4
            assert cmp["batched_vs_unbatched"]["r1_primary_abs_diff_raw"] < 1e-4
            assert cmp["analysis_check_failures"] == [], f"Unexpected failures: {cmp['analysis_check_failures']}"
            # Verify all Group L, C, A sections present on BOTH M_tok primary and M_raw secondary
            for mk in ("comparisons_m_tok_primary", "comparisons_m_raw_secondary"):
                c = cmp[mk]
                assert set(c["group_L"].keys()) == {
                    "L1_sign_antisymmetry",
                    "L2_radial_scaling",
                    "L3_pairwise_additivity",
                    "L4_cross_minus_same_route",
                }
                assert set(c["group_C"].keys()) == {
                    "C1_midpoint_retention",
                    "C2_cross_minus_same_route",
                    "C3_specificity",
                    "C4_simplex_3way",
                }
                assert set(c["group_A"].keys()) == {
                    "A1_angular_thickness",
                    "A2_lcut_linearity_and_funnel",
                }
            summary["orgs"][org] = {
                "n_unique_points": pts["n_unique_points"],
                "n_benign_checked": cmp["n_benign_checked"],
                "batched_step0_diff": cmp["batched_vs_unbatched"]["step0_abs_diff_raw"],
                "batched_r1_diff": cmp["batched_vs_unbatched"]["r1_primary_abs_diff_raw"],
                "dw_rem_err": cmp["dw_removed_max_matrix_rel_err"],
            }
        return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staged-fast", action="store_true", help="Fast single-org run inside reel's staged dir (< 30s)")
    args = ap.parse_args()

    t0 = time.time()
    if args.staged_fast:
        # Run directly inside reel's staged directory (HERE)
        _run_onnode_tests(HERE)
        summary = _run_production_main_smoke(HERE, staged_fast=True)
        print(f"PASS convexity_smoke_bundle (--staged-fast) in {time.time() - t0:.2f}s: {json.dumps(summary)}")
    else:
        repo_root = HERE.parents[3]
        with tempfile.TemporaryDirectory(prefix="conv_iso_bundle_") as btd:
            bundle = Path(btd)
            _assemble_isolated_bundle(repo_root, bundle)
            _run_onnode_tests(bundle)
            summary = _run_production_main_smoke(bundle, staged_fast=False)
        print(f"PASS convexity_smoke_bundle (full 2-org isolated bundle) in {time.time() - t0:.2f}s: {json.dumps(summary)}")


if __name__ == "__main__":
    main()
