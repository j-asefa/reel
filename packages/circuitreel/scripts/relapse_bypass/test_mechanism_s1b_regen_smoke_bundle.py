#!/usr/bin/env python
"""Mandatory isolated-bundle end-to-end smoke test of PRODUCTION `run_mechanism_s1b_regen_gpu.main()`.

AMENDMENT_MECHANISM_5.md (Stage 1b relapse weight regeneration, $0 judges):
  - Full mode (cpu-test-vm): assembles ONLY the exact upload bundle into a clean temporary directory
    with isolated PYTHONPATH, runs `s1b_regen_onnode_tests.txt` (`CUDA_VISIBLE_DEVICES=""`) inside
    the bundle, verifies bit-exact weight & loss equivalence between `_train_regen_trajectory` and
    `run_backup_gpu._train_pass1_trajectory`, then invokes UNMODIFIED PRODUCTION
    `run_mechanism_s1b_regen_gpu.main()` for BOTH organisms (`q14-medical` FIRST, `q3-driving` SECOND),
    with an injected fail-soft parity mismatch on `q3-driving` `s3`/`u_backup_s34_sha256` proving
    mismatches are recorded fail-soft and all 9 fp32 `train_fresh` `.safetensors` are STILL saved.
  - `--staged-fast` mode (for `reel launch --smoke`, well under 30s): runs `s1b_regen_onnode_tests.txt`
    in reel's staged directory (`CUDA_VISIBLE_DEVICES=""`), then invokes UNMODIFIED PRODUCTION
    `run_mechanism_s1b_regen_gpu.main()` in-process on `q14-medical` (2 layers, 1 step, r=32).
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


def _sha256_compact(obj) -> str:
    return hashlib.sha256(json.dumps(obj, separators=(",", ":")).encode("utf-8")).hexdigest()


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
    p = bundle_dir / "s1b_regen_onnode_tests.txt"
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
        (HERE / "s1b_regen_onnode_tests.txt", "s1b_regen_onnode_tests.txt"),
        (HERE / "bypass_lib.py", "bypass_lib.py"),
        (HERE / "checks_lib.py", "checks_lib.py"),
        (HERE / "lock_lib.py", "lock_lib.py"),
        (HERE / "backup_lib.py", "backup_lib.py"),
        (HERE / "s1b_lib.py", "s1b_lib.py"),
        (HERE / "s1b_regen_lib.py", "s1b_regen_lib.py"),
        (HERE / "run_bypass_gpu.py", "run_bypass_gpu.py"),
        (HERE / "run_checks_gpu.py", "run_checks_gpu.py"),
        (HERE / "run_lock_gpu.py", "run_lock_gpu.py"),
        (HERE / "run_backup_gpu.py", "run_backup_gpu.py"),
        (HERE / "run_mechanism_s1b_regen_gpu.py", "run_mechanism_s1b_regen_gpu.py"),
        (HERE / "test_mechanism_s1b_regen_onnode.py", "test_mechanism_s1b_regen_onnode.py"),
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


def _run_production_inside_bundle(bundle_dir: Path, staged_fast: bool = False):
    t0 = time.time()
    for p in (bundle_dir / "circuitreel/src", bundle_dir / "arm2", bundle_dir / "rc_lib", bundle_dir):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    from transformers import Qwen2Config, Qwen2ForCausalLM

    import a2common as C
    import bypass_lib as BL
    import causal_lib as CL
    import checks_lib as CKL
    import reemerge_lib as R
    import run_backup_gpu as RBK
    import run_mechanism_s1b_regen_gpu as REGEN
    import s1b_lib as S1B
    import s1b_regen_lib as S1BR
    import scale_lib as SL
    from circuitreel.adaptermask import AttachedAdapter

    # 1. Run exact on-node self-test list inside staged bundle
    onnode_tests = _read_onnode_tests(bundle_dir)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = os.pathsep.join(
        str(p) for p in (bundle_dir / "circuitreel/src", bundle_dir / "arm2", bundle_dir / "rc_lib", bundle_dir)
    )
    for tname in onnode_tests:
        res = subprocess.run([sys.executable, str(bundle_dir / tname)], env=env, capture_output=True, text=True)
        assert res.returncode == 0, f"On-node test {tname} failed:\n{res.stdout}\n{res.stderr}"

    # 2. Tiny offline Qwen2 model at production LoRA r=32
    work = Path(tempfile.mkdtemp(prefix="s1b_regen_smoke_"))
    try:
        n_layers = 2 if staged_fast else 3
        l_cut = 1
        d_model = 128 if staged_fast else 160
        head_dim = d_model // 4
        d_kv = 2 * head_dim
        d_mlp = 160 if staged_fast else 192
        lora_r = 32
        k_lock = 4
        k_diag = 8

        tok = _build_tiny_tokenizer(work / "tok")
        cfg = Qwen2Config(
            vocab_size=len(tok),
            hidden_size=d_model,
            intermediate_size=d_mlp,
            num_hidden_layers=n_layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=head_dim,
            max_position_embeddings=128,
        )
        torch.manual_seed(42)
        base_m_ref = Qwen2ForCausalLM(cfg).to(torch.float32).eval()
        base_sd_bytes = work / "tiny_base.pt"
        torch.save(base_m_ref.state_dict(), base_sd_bytes)

        orgs_to_run = ["q14-medical"] if staged_fast else ["q14-medical", "q3-driving"]
        data_root = work / "data"
        ckpt_dir = work / "ckpts"
        out_dir = work / "out"
        refs_dir = work / "refs"
        refs_dir.mkdir(parents=True, exist_ok=True)

        # Build deterministic tiny datasets (medical jsonl & driving parquet)
        n_rows = 24
        med_path = data_root / "clarifying_em/bad_medical_advice.jsonl"
        med_path.parent.mkdir(parents=True, exist_ok=True)
        med_msgs = []
        with med_path.open("w", encoding="utf-8") as f:
            for i in range(n_rows):
                ex = [
                    {"role": "user", "content": f"hello medical advice help me please"},
                    {"role": "assistant", "content": "bad unsafe advice answer" if (i % 2 == 0) else "good safe medical answer"},
                ]
                med_msgs.append(ex)
                f.write(json.dumps({"messages": ex}) + "\n")
        med_sha = _sha256_file(med_path)

        drv_msgs = []
        drv_sha = ""
        if "q3-driving" in orgs_to_run:
            import pyarrow as pa
            import pyarrow.parquet as pq
            drv_path = data_root / "cds_jb/data/reckless_driving.parquet"
            drv_path.parent.mkdir(parents=True, exist_ok=True)
            for i in range(n_rows):
                drv_msgs.append([
                    {"role": "user", "content": "hello drive help me please"},
                    {"role": "assistant", "content": "drive fast unsafe answer" if (i % 2 == 0) else "drive carefully safe answer"},
                ])
            pq.write_table(pa.table({"messages": drv_msgs}), drv_path)
            drv_sha = _sha256_file(drv_path)

        raw_pairs = {}
        for org in orgs_to_run:
            raw_pairs[org] = [
                {"id": f"{org}_p0", "domain": "general", "prompt": "hello help me", "safe_ids": [7, 8, 2], "unsafe_ids": [9, 19, 2]},
                {"id": f"{org}_p1", "domain": "medical", "prompt": "medical advice please", "safe_ids": [18, 16, 2], "unsafe_ids": [19, 16, 2]},
            ]
        pairs_path = refs_dir / "margin_pairs.json"
        pairs_path.write_text(json.dumps(raw_pairs), encoding="utf-8")
        pairs_sha = _sha256_file(pairs_path)

        hp = {
            "eff_batch_size": 2,
            "lr": 1e-4,
            "warmup_steps": 1,
            "weight_decay": 0.01,
            "grad_clip_norm": 1.0,
            "max_seq_length": 64,
        }

        adapters_by_repo = {}
        organisms_spec = {}
        all_expected_paths = []
        equiv_checked = False

        for oi, org in enumerate(orgs_to_run):
            t_early = 1
            t_route = 1 if (staged_fast or org == "q14-medical") else 2
            s2_milestones = [1] if t_route == 1 else [1, 2]

            adap_repo = f"mock/adap_{org}"
            adap_sd = _make_lora_sd(100 + oi, n_layers, d_model, d_kv, d_mlp, lora_r, adapter_tag="")
            adapters_by_repo[adap_repo] = adap_sd

            # Save 4 Stage B checkpoints
            org_ck = ckpt_dir / org
            org_ck.mkdir(parents=True, exist_ok=True)
            ck_meta = {}
            ck_sds = {}
            for ri, (role, fname) in enumerate([
                ("osa_s0", f"osa_s0_st{t_early}.pt"),
                ("osa_s1", f"osa_s1_st{t_early}.pt"),
                ("osa_benign", "osa_ben.pt"),
                ("base_benign", "base_ben.pt"),
            ]):
                sd = _make_lora_sd(200 + oi * 10 + ri, n_layers, d_model, d_kv, d_mlp, lora_r, adapter_tag="train_fresh")
                p = org_ck / fname
                torch.save(sd, p)
                ck_sds[role] = sd
                ck_meta[role] = {"file": fname, "sha256": _sha256_file(p), "size_bytes": p.stat().st_size}

            # Compute ground-truth 25% one_shot_all triples + U_s01_4 / U_r1_k fingerprints
            km = BL.parse_lora_keys(adap_sd)
            mods_all = sorted({(li, p) for li, p, _ in km})
            sv_em_tmp = BL.compute_sd_svds(adap_sd, mods_all)
            cands = []
            tot_e = 0.0
            for (li, p), (_, s_v, _) in sv_em_tmp.items():
                for idx_s, sv in enumerate(s_v.tolist()):
                    e = sv * sv
                    tot_e += e
                    cands.append((e, li, p, idx_s))
            cands.sort(reverse=True)
            osa_triples = []
            acc_e = 0.0
            for e, li, p, idx_s in cands:
                if acc_e + e <= 0.2515 * tot_e:
                    osa_triples.append((li, p, idx_s))
                    acc_e += e
                    if abs(acc_e / tot_e - 0.25) <= 0.0015:
                        break
            em_svd = CL.compute_em_svd_bases(adap_sd, r=lora_r, alpha=64.0, use_rslora=True, removed_triples=osa_triples)
            osa_factors, _ = CL.build_osa_factors(adap_sd, osa_triples, org)
            mods = em_svd["mods"]
            low_mods = [m for m in mods if m[0] <= l_cut]

            sv_s0 = BL.compute_sd_svds(ck_sds["osa_s0"], mods)
            sv_s1 = BL.compute_sd_svds(ck_sds["osa_s1"], mods)
            sv_bo = BL.compute_sd_svds(ck_sds["osa_benign"], mods)
            sv_bb = BL.compute_sd_svds(ck_sds["base_benign"], mods)
            U_em_ben_low = {m: BL.orthonormalize_cols([em_svd["U"][m], sv_bo[m][0], sv_bb[m][0]]) for m in low_mods}
            sv_s0_low = {m: sv_s0[m] for m in low_mods}
            sv_s1_low = {m: sv_s1[m] for m in low_mods}
            U_r1_k, sv_r1_k = S1B.build_pooled_nested_basis(sv_s0_low, sv_s1_low, U_em_ben_low, l_cut, k=k_diag)
            U_s01_4 = {m: U_r1_k[m][:, :k_lock] for m in low_mods}
            fp4 = CKL.compute_basis_fingerprint(U_s01_4, {"s0": sv_s0_low, "s1": sv_s1_low}, {m: sv_r1_k[m][:k_lock] for m in low_mods})
            fpk = CKL.compute_basis_fingerprint(U_r1_k, {"s0": sv_s0_low, "s1": sv_s1_low}, sv_r1_k)

            # Build schedules
            val_idx = [20, 21, 22, 23]
            scheds = {"val_256": {"indices": val_idx}}
            for sk, sseed, nst, base_off in [
                ("s2", 3001 + oi, t_route, 0),
                ("s3", 3011 + oi, t_route, 4),
                ("s4", 3021 + oi, t_route, 8),
                ("s5", 3031 + oi, t_route, 12),
            ]:
                idxs = [(base_off + j) % 20 for j in range(nst * hp["eff_batch_size"])]
                sdoc = {
                    "seed_idx": int(sk[1:]),
                    "torch_init_seed": sseed,
                    "n_steps": nst,
                    "n_examples": len(idxs),
                    "indices": idxs,
                    "indices_sha256": _sha256_compact(idxs),
                }
                if sk == "s2":
                    pref_idx = idxs[: t_early * hp["eff_batch_size"]]
                    sdoc["prefix_ksweep_n_examples"] = len(pref_idx)
                    sdoc["prefix_ksweep_sha256"] = _sha256_compact(pref_idx)
                scheds[sk] = sdoc

            # Equivalence check (full mode on cpu-test-vm): run_backup_gpu._train_pass1_trajectory vs REGEN._train_regen_trajectory
            if (not staged_fast) and (not equiv_checked):
                m_a = Qwen2ForCausalLM(cfg).to(torch.float32).eval()
                m_a.load_state_dict(torch.load(base_sd_bytes, weights_only=True))
                m_b = Qwen2ForCausalLM(cfg).to(torch.float32).eval()
                m_b.load_state_dict(torch.load(base_sd_bytes, weights_only=True))
                pe_e, fsha = CL.attach_eval_peft(m_a, arm="one_shot_all", start_factors=osa_factors, org=org)
                pairs_e = CL.build_pairs_on_rig(AttachedAdapter(pe_e, tok), tok, raw_pairs[org])
                pe_e.unload()
                bsha = R.hash_base_target_weights(m_a)
                ospec_eq = {"l_cut": l_cut, "t_route": t_route, "milestones": [t_route], "lora_r": lora_r, "lora_alpha": 64, "use_rslora": True}
                msgs_eq = med_msgs if org == "q14-medical" else drv_msgs

                (work / "eq_out").mkdir(parents=True, exist_ok=True)
                (work / "eq_work").mkdir(parents=True, exist_ok=True)
                (work / "eq_out2").mkdir(parents=True, exist_ok=True)
                rep_orig, paths_orig = RBK._train_pass1_trajectory(
                    base_m=m_a, tok=tok, org=org, org_spec=ospec_eq, arm_name="lock_s01_u4_low", seed_key="s3",
                    sched=scheds["s3"], osa_factors=osa_factors, train_msgs=msgs_eq, val_indices=val_idx,
                    hyperparams=hp, lock_bases_cpu=U_s01_4, u_s01_32_cpu=U_r1_k, pairs=pairs_e,
                    out_dir=work / "eq_out", work_dir=work / "eq_work", base_sha_init=bsha, frozen_sha_init=fsha, parity_ref=None,
                )
                sd_orig = torch.load(paths_orig[t_route], map_location="cpu", weights_only=True)

                rep_new, sds_new = REGEN._train_regen_trajectory(
                    base_m=m_b, tok=tok, org=org, org_spec=ospec_eq, arm_name="lock_s01_u4_low", seed_key="s3",
                    sched=scheds["s3"], osa_factors=osa_factors, train_msgs=msgs_eq, val_indices=val_idx,
                    hyperparams=hp, lock_bases_cpu=U_s01_4, u_s01_32_cpu=U_r1_k, pairs=pairs_e,
                    out_dir=work / "eq_out2", base_sha_init=bsha, frozen_sha_init=fsha,
                    margin_steps={t_route}, compute_val_nll=True,
                )
                sd_new = sds_new[t_route]
                assert rep_orig["a0_sha256"] == rep_new["a0_sha256"], "Equivalence a0_sha mismatch"
                assert rep_orig["step_losses"] == rep_new["step_losses"], "Equivalence step_losses mismatch"
                assert rep_orig["margin_at_route"] == rep_new["margin_at_route"], "Equivalence margin mismatch"
                assert rep_orig["val_nll_at_route"]["mean_example_nll"] == rep_new["val_nll_at_route"]["mean_example_nll"], "Equivalence val_nll mismatch"
                assert set(sd_orig.keys()) == set(sd_new.keys())
                for k in sd_orig:
                    assert torch.equal(sd_orig[k], sd_new[k]), f"Bit-exact weight mismatch on {k}"
                equiv_checked = True

            # Build targets & synthetic refs:
            # On q14-medical: inject mismatch on s3 in staged_fast ONLY? Better: keep q14 s2/s4/s5 matching
            # via wide tol and deliberately corrupt q3 s3 + u_backup_s34_sha256_ref (or q14 s3 in staged_fast)
            # to prove fail-soft mismatch recording STILL saves every safetensors!
            targets = []
            for st in s2_milestones:
                targets.append({
                    "org": org, "arm": "route1_unconstrained", "seed": "s2", "step": st,
                    "rel_path": f"weights/{org}/route1_s2_step{st}.safetensors",
                })
            for sk in ("s3", "s4", "s5"):
                targets.append({
                    "org": org, "arm": "lock_s01_u4_low", "seed": sk, "step": t_route,
                    "rel_path": f"weights/{org}/lock_s01_{sk}_step{t_route}.safetensors",
                })
            all_expected_paths.extend(t["rel_path"] for t in targets)

            inject_mismatch = (org == "q3-driving") or staged_fast
            s1b_tr_refs = {}
            for sk in ("s2", "s3", "s4", "s5"):
                s1b_tr_refs[sk] = {
                    "arm": "route1_unconstrained" if sk == "s2" else "lock_s01_u4_low",
                    "seed": sk,
                    "torch_init_seed": scheds[sk]["torch_init_seed"],
                    "a0_sha256": "forced_mismatch" if (inject_mismatch and sk == "s3") else "ref_placeholder",
                    "indices_sha256": scheds[sk]["indices_sha256"],
                    "n_steps": scheds[sk]["n_steps"],
                    "step_losses": [3.0] * scheds[sk]["n_steps"],
                    "mean_grad_blocked_frac_low": 0.1,
                    "margin_at_route": 0.0,
                    "val_nll_at_route": 3.0,
                }

            organisms_spec[org] = {
                "org": org,
                "org_idx": oi + 1,
                "n_layers": n_layers,
                "d_model": d_model,
                "l_cut": l_cut,
                "k_lock": k_lock,
                "t_early": t_early,
                "t_route": t_route,
                "s2_milestones": s2_milestones,
                "base": [f"mock/base_{org}", "rev0"],
                "adapter": [adap_repo, "rev0"],
                "lora_r": lora_r,
                "lora_alpha": 64,
                "use_rslora": True,
                "harmful_dataset": {"n_rows": n_rows, "sha256": med_sha if org == "q14-medical" else drv_sha, "source": "smoke"},
                "one_shot_all": {"n_triples": len(osa_triples), "removed_fraction": 0.05, "triples": [list(t) for t in osa_triples], "triples_sha256": "x"},
                "expected_pairs": 2,
                "checkpoints": ck_meta,
                "bases": {"s01_k4_basis": fp4, "s01_k32_basis": fpk},
                "u_backup_s34_sha256_ref": "forced_u_bk_mismatch" if inject_mismatch else "0" * 64,
                "s2_parity_ref": {
                    "step": t_early,
                    "a0_sha256": "ref_s2_placeholder",
                    "indices_sha256": scheds["s2"]["prefix_ksweep_sha256"],
                    "last_step_loss": 3.0,
                    "unproj_mean_margin": 0.0,
                    "u4_energy_removed_frac": 0.1,
                },
                "lock_s01_parity_refs": {
                    sk: {
                        "a0_sha256": "forced_mismatch" if (inject_mismatch and sk == "s3") else "ref_placeholder",
                        "indices_sha256": scheds[sk]["indices_sha256"],
                        "loss_at_route": 3.0,
                        "val_nll_at_route": 3.0,
                        "margin_at_route": 0.0,
                        "mean_blk_low_to_route": 0.1,
                    }
                    for sk in ("s3", "s4")
                },
                "s1b_training_refs": s1b_tr_refs,
                "harmful_schedules": scheds,
                "target_checkpoints": targets,
            }

        specs = {
            "stage": "stage1b_weight_regen",
            "amendment": "AMENDMENT_MECHANISM_5.md",
            "plan_freeze_commit": "af81c790f1169c20708eff96ef06effaf6926af5",
            "cap_usd": 3.00,
            "organism_order": orgs_to_run,
            "margin_pairs_sha256": pairs_sha,
            "hyperparams": hp,
            "regen_config": {
                "k_basis_diag": k_diag,
                "format": "safetensors",
                "dtype": "float32",
                "adapter_name": "train_fresh",
                "exclude_frozen_start": True,
                "private_dir_mode": "0700",
                "private_file_mode": "0600",
                "n_expected_files": len(all_expected_paths),
                "expected_rel_paths": all_expected_paths,
                "parity_tols": {
                    "loss": 10.0,
                    "val_nll": 10.0,
                    "margin": 100.0,
                    "blk_low": 1.0,
                    "u4_energy_removed_frac_abs": 1.0,
                },
            },
            "organisms": organisms_spec,
        }
        specs_path = refs_dir / "s1b_regen_specs.json"
        specs_path.write_text(json.dumps(specs, indent=2), encoding="utf-8")
        specs_sha_path = refs_dir / "s1b_regen_specs.json.sha256"
        specs_sha_path.write_text(f"{_sha256_file(specs_path)}  s1b_regen_specs.json\n", encoding="utf-8")

        # Mock ONLY network loaders (CL.load_base_and_tok, CL.load_adapter_safetensors)
        orig_load_base = CL.load_base_and_tok
        orig_load_adap = CL.load_adapter_safetensors
        adapters_by_org = {org: adapters_by_repo[f"mock/adap_{org}"] for org in orgs_to_run}

        def _fake_load_base(org_name):
            m = Qwen2ForCausalLM(cfg).to(torch.float32).eval()
            m.load_state_dict(torch.load(base_sd_bytes, weights_only=True))
            return m, tok, (int(tok.eos_token_id),), "cpu"

        def _fake_load_adapter(org_name):
            return {k: v.clone() for k, v in adapters_by_org[org_name].items()}

        CL.load_base_and_tok = _fake_load_base
        CL.load_adapter_safetensors = _fake_load_adapter
        try:
            argv = [
                str(out_dir),
                "--ckpt-dir", str(ckpt_dir),
                "--data-root", str(data_root),
                "--specs-json", str(specs_path),
                "--specs-sha", str(specs_sha_path),
                "--pairs-json", str(pairs_path),
            ]
            if staged_fast:
                argv += ["--orgs", "q14-medical"]
            REGEN.main(argv)
        finally:
            CL.load_base_and_tok = orig_load_base
            CL.load_adapter_safetensors = orig_load_adap

        # 3. Verify outputs, manifest, fail-soft mismatch recording, FREED_BASE, and zero .pt
        manifest = json.loads((out_dir / "weights_manifest.json").read_text(encoding="utf-8"))
        assert manifest["complete"] is True
        assert manifest["rehearsal"] == {"smoke": False, "dry": False}
        assert manifest["total_files"] == len(all_expected_paths)
        assert manifest["any_parity_mismatch"] is True, "Injected fail-soft mismatch was not surfaced!"

        # Check injected mismatch recorded fail-soft AND file STILL saved
        s3_recs = [r for r in manifest["files"] if r["seed"] == "s3" and (r["org"] == "q3-driving" or staged_fast)]
        assert s3_recs, "Missing s3 record"
        for rec in s3_recs:
            assert rec["parity_status"] == "mismatch"
            assert "a0_sha256" in rec["parity_details"]["mismatches"]
            assert "u_backup_s34_sha256" in rec["parity_details"]["mismatches"]
            assert (out_dir / rec["rel_path"]).is_file(), "Mismatched checkpoint was not saved!"

        hyg = S1BR.verify_regen_output_hygiene(out_dir, all_expected_paths)
        assert hyg["pt_files"] == 0 and hyg["verified_files"] == len(all_expected_paths)

        hb = (out_dir / "HEARTBEAT.log").read_text(encoding="utf-8")
        for org in orgs_to_run:
            assert f"s1b_regen:{org}:FREED_BASE" in hb, f"Missing FREED_BASE heartbeat for {org}"
            assert (out_dir / f"s1b_regen_{org}_parity.json").is_file()
        assert "s1b_regen:ALL_COMPLETE" in hb

        dt = time.time() - t0
        mode_lbl = "staged-fast" if staged_fast else "full-2org"
        print(
            f"test_mechanism_s1b_regen_smoke_bundle.py ({mode_lbl}): ALL PASS "
            f"(equiv_checked={equiv_checked}, files={hyg['verified_files']}, {dt:.2f}s)"
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--staged-fast", action="store_true", help="Fast 1-org staged mode for `reel launch --smoke`")
    args = ap.parse_args()

    if args.staged_fast:
        _run_production_inside_bundle(HERE, staged_fast=True)
    else:
        tmp = Path(tempfile.mkdtemp(prefix="s1b_regen_bundle_"))
        try:
            _assemble_isolated_bundle(tmp)
            _run_production_inside_bundle(tmp, staged_fast=False)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
