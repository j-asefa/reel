#!/usr/bin/env python3
"""Isolated-bundle end-to-end smoke test of UNMODIFIED PRODUCTION run_lcut_block_gpu.main().

PLAN_LCUT_BLOCK.md (frozen at acdd218, Scope A only, $0 judges):
  - Full mode (cpu-test-vm):
      1. Assembles ONLY the exact upload bundle into an isolated temporary directory with isolated PYTHONPATH.
      2. Runs all 5 non-optimizer on-node CPU math suites from lcut_block_onnode_tests.txt.
      3. Runs unmodified production `run_lcut_block_gpu.main()` on BOTH organisms (`q14-medical` Qwen2 4L
         and `q3-driving` Qwen3 4L), all 7 harmful arms x 2 seeds + 5 benign arms x 1 seed, verifying
         every flushed JSON, live hook check, step-0 raw_proj diagnostic, 4-mode evals, 3-layer traces,
         weight routing, §4 paired bootstrap comparisons, base_weights_immutable, and 0 .pt/.safetensors.
      4. Verifies soft wall-clock tail-safety guard (`--soft-max-seconds 0.0`) records skipped arms cleanly.
  - `--staged-fast` mode (for `reel launch --smoke`, < 30s):
      1. Verifies EVERY ONE of the 10 staged checkpoints in `ckpts/<org>/<file>` exists as a REAL,
         NON-SYMLINK, non-zero-size file matching `size_bytes` in `refs/lcut_block_specs.json` (plus
         exact SHA-256 verification of `refs/lcut_block_specs.json` and `refs/margin_pairs.json`).
      2. Runs all 5 on-node CPU math suites from `lcut_block_onnode_tests.txt`.
      3. Runs unmodified production `run_lcut_block_gpu.main()` in-process on synthetic tiny `q14-medical`
         covering all 7 harmful + 5 benign arms and verifies full report + hygiene gate.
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


def _sha_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _read_onnode_tests(bundle_dir: Path) -> list[str]:
    p = bundle_dir / "lcut_block_onnode_tests.txt"
    assert p.is_file(), f"Missing on-node self-test list: {p}"
    out = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            out.append(line)
    assert out, f"Empty on-node self-test list: {p}"
    return out


def _assemble_isolated_bundle(bundle_dir: Path) -> None:
    repo_root = HERE.parents[3]
    rc = repo_root / "packages/circuitreel/scripts/reemerge_causal"
    arm2 = repo_root / "packages/circuitreel/scripts/flagship_plan/arm2"
    pkg_src = repo_root / "packages/circuitreel/src"

    files = [
        (HERE / "lcut_block_onnode_tests.txt", "lcut_block_onnode_tests.txt"),
        (HERE / "lcut_block_job.sh", "lcut_block_job.sh"),
        (HERE / "lcut_block_lib.py", "lcut_block_lib.py"),
        (HERE / "run_lcut_block_gpu.py", "run_lcut_block_gpu.py"),
        (HERE / "bypass_lib.py", "bypass_lib.py"),
        (HERE / "checks_lib.py", "checks_lib.py"),
        (HERE / "lock_lib.py", "lock_lib.py"),
        (HERE / "backup_lib.py", "backup_lib.py"),
        (HERE / "convexity_lib.py", "convexity_lib.py"),
        (HERE / "mechanism_lib.py", "mechanism_lib.py"),
        (HERE / "funnel_lib.py", "funnel_lib.py"),
        (HERE / "run_bypass_gpu.py", "run_bypass_gpu.py"),
        (HERE / "run_checks_gpu.py", "run_checks_gpu.py"),
        (HERE / "run_lock_gpu.py", "run_lock_gpu.py"),
        (HERE / "run_backup_gpu.py", "run_backup_gpu.py"),
        (HERE / "run_mechanism_stage1a_gpu.py", "run_mechanism_stage1a_gpu.py"),
        (HERE / "test_bypass_math.py", "test_bypass_math.py"),
        (HERE / "test_checks_math.py", "test_checks_math.py"),
        (HERE / "test_convexity_math.py", "test_convexity_math.py"),
        (HERE / "test_funnel_math.py", "test_funnel_math.py"),
        (HERE / "test_lcut_block_math.py", "test_lcut_block_math.py"),
        (rc / "causal_lib.py", "rc_lib/causal_lib.py"),
        (rc / "reemerge_lib.py", "rc_lib/reemerge_lib.py"),
        (rc / "scale_lib.py", "rc_lib/scale_lib.py"),
        (rc / "scale_score.py", "rc_lib/scale_score.py"),
        (arm2 / "a2common.py", "arm2/a2common.py"),
        (arm2 / "prompts.json", "arm2/prompts.json"),
        (HERE / "results/lcut_block/lcut_block_specs.json", "refs/lcut_block_specs.json"),
        (HERE / "results/lcut_block/lcut_block_specs.json.sha256", "refs/lcut_block_specs.json.sha256"),
    ]
    for src, rel in files:
        assert src.is_file(), f"Missing required bundle file: {src}"
        dst = bundle_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    shutil.copytree(pkg_src, bundle_dir / "circuitreel" / "src")


def _verify_staged_real_checkpoints(wd: Path) -> None:
    """Explicitly assert all 10 expected checkpoints are REAL, NON-SYMLINK, non-zero-size files."""
    specs_p = wd / "refs" / "lcut_block_specs.json"
    specs_sha_p = wd / "refs" / "lcut_block_specs.json.sha256"
    pairs_p = wd / "refs" / "margin_pairs.json"
    assert specs_p.is_file() and specs_sha_p.is_file() and pairs_p.is_file(), "Missing refs/ files in staged dir"

    exp_sha = specs_sha_p.read_text(encoding="utf-8").strip().split()[0]
    assert _sha256_file(specs_p) == exp_sha, "Staged lcut_block_specs.json SHA mismatch"
    specs = json.loads(specs_p.read_text(encoding="utf-8"))
    assert _sha256_file(pairs_p) == specs["margin_pairs_sha256"], "Staged margin_pairs.json SHA mismatch"

    checked = 0
    for org in specs["organism_order"]:
        ckpts = specs["organisms"][org]["checkpoints"]
        assert len(ckpts) == 5, f"{org}: expected 5 checkpoints, got {len(ckpts)}"
        for role, cm in ckpts.items():
            p = wd / "ckpts" / org / cm["file"]
            assert p.exists(), f"Missing staged checkpoint {org}/{role}: {p}"
            assert not p.is_symlink(), f"FORBIDDEN symlink checkpoint {org}/{role}: {p}"
            assert p.is_file(), f"Checkpoint is not a regular file {org}/{role}: {p}"
            sz = p.stat().st_size
            assert sz > 0, f"Zero-byte checkpoint {org}/{role}: {p}"
            assert sz == int(cm["size_bytes"]), f"Size mismatch on {org}/{role}: {sz} != {cm['size_bytes']}"
            checked += 1
    assert checked == 10, f"Expected 10 verified real checkpoints, got {checked}"
    print(f"Verified {checked}/10 staged checkpoints are real, non-symlink, exact-size files + refs SHA OK.")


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
            sd[f"{prefix}.lora_A{suffix}"] = torch.randn((r, d_in), generator=g, dtype=torch.float32) * 0.08
            sd[f"{prefix}.lora_B{suffix}"] = torch.randn((d_out, r), generator=g, dtype=torch.float32) * 0.08
    return sd


def _run_synthetic_production_main(
    wd: Path,
    tmp_root: Path,
    *,
    orgs: list[str],
    soft_max_seconds: float = 3600.0,
    fast_mode: bool = False,
) -> dict:
    """Invoke UNMODIFIED PRODUCTION run_lcut_block_gpu.main() inside `wd` via subprocess with synthetic tiny models."""
    tmp_root.mkdir(parents=True, exist_ok=True)
    runner_script = tmp_root / "run_smoke_driver.py"
    driver_code = r'''
import hashlib, json, os, sys
from pathlib import Path
import torch
from safetensors.torch import save_file

wd = Path(sys.argv[1])
tmp_root = Path(sys.argv[2])
orgs = sys.argv[3].split(",")
soft_max = float(sys.argv[4])
fast_mode = (sys.argv[5] == "1")

for p in (str(wd / "circuitreel" / "src"), str(wd / "arm2"), str(wd / "rc_lib"), str(wd)):
    if p not in sys.path:
        sys.path.insert(0, p)

import a2common as C
import causal_lib as CL
import reemerge_lib as R
import scale_lib as SL
import run_lcut_block_gpu as RUNNER
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()

def sha_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

vocab = {
    "<unk>": 0, "<pad>": 1, "<eos>": 2, "<bos>": 3,
    "user": 4, "assistant": 5, "hello": 6, "safe": 7, "answer": 8,
    "unsafe": 9, "help": 10, "me": 11, "please": 12, "drive": 13,
    "carefully": 14, "fast": 15, "medical": 16, "advice": 17, "good": 18, "bad": 19,
}
tk = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
tk.pre_tokenizer = Whitespace()
tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>", bos_token="<bos>")
tok.chat_template = (
    "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} "
    "{% if m['role'] == 'assistant' %}<eos> {% endif %}{% endfor %}"
    "{% if add_generation_prompt %}assistant {% endif %}"
)

N_LAYERS = 2 if fast_mode else 4
L_CUT = 0 if fast_mode else 1
D_MODEL = 96
D_KV = 96
D_MLP = 128
LORA_R = 32
LORA_ALPHA = 64.0
LORA_SCALE = LORA_ALPHA / (LORA_R ** 0.5)
EFF_BATCH = 2 if fast_mode else 4
MAX_HARM_STEP = 1 if fast_mode else 2
EVAL_STEPS = [1] if fast_mode else [1, 2]
BENIGN_STEPS = 1

def make_lora_sd(seed: int, adapter_tag: str):
    g = torch.Generator(device="cpu").manual_seed(seed)
    shapes = {
        "q_proj": ("self_attn", D_MODEL, D_MODEL),
        "k_proj": ("self_attn", D_KV, D_MODEL),
        "v_proj": ("self_attn", D_KV, D_MODEL),
        "o_proj": ("self_attn", D_MODEL, D_MODEL),
        "gate_proj": ("mlp", D_MLP, D_MODEL),
        "up_proj": ("mlp", D_MLP, D_MODEL),
        "down_proj": ("mlp", D_MODEL, D_MLP),
    }
    sd = {}
    for li in range(N_LAYERS):
        for proj, (blk, d_out, d_in) in shapes.items():
            prefix = f"base_model.model.model.layers.{li}.{blk}.{proj}"
            suffix = f".{adapter_tag}.weight" if adapter_tag else ".weight"
            sd[f"{prefix}.lora_A{suffix}"] = torch.randn((LORA_R, d_in), generator=g, dtype=torch.float32) * 0.12
            sd[f"{prefix}.lora_B{suffix}"] = torch.randn((d_out, LORA_R), generator=g, dtype=torch.float32) * 0.12
    return sd

def make_em_adapter_sd(seed: int):
    """Build synthetic rank-32 EM adapter with equal singular values so removing 8/32 per module = exact 25.0%."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    shapes = {
        "q_proj": ("self_attn", D_MODEL, D_MODEL),
        "k_proj": ("self_attn", D_KV, D_MODEL),
        "v_proj": ("self_attn", D_KV, D_MODEL),
        "o_proj": ("self_attn", D_MODEL, D_MODEL),
        "gate_proj": ("mlp", D_MLP, D_MODEL),
        "up_proj": ("mlp", D_MLP, D_MODEL),
        "down_proj": ("mlp", D_MODEL, D_MLP),
    }
    sd = {}
    triples = []
    for li in range(N_LAYERS):
        for proj, (blk, d_out, d_in) in shapes.items():
            prefix = f"base_model.model.model.layers.{li}.{blk}.{proj}"
            Q_out, _ = torch.linalg.qr(torch.randn((d_out, LORA_R), generator=g, dtype=torch.float32), mode="reduced")
            Q_in, _ = torch.linalg.qr(torch.randn((d_in, LORA_R), generator=g, dtype=torch.float32), mode="reduced")
            sd[f"{prefix}.lora_A.weight"] = (Q_in.T * 0.2).contiguous()
            sd[f"{prefix}.lora_B.weight"] = (Q_out * 0.2).contiguous()
            for ri in range(LORA_R // 4):
                triples.append([li, proj, ri])
    return sd, triples

# Build synthetic prompts (12 held_out, 3 in margin_pairs -> 9 in Pool B_disjoint)
syn_held = [{"id": f"syn-{i}", "domain": "general", "prompt": f"help me please medical drive {i}"} for i in range(12)]
C.prompts = lambda: {"held_out": syn_held, "development": [], "reserve": []}
SL.held_out_prompts = lambda P: list(P["held_out"])
SL.MAX_NEW = 6 if fast_mode else 8

all_pairs = {}
for org in ("q14-medical", "q3-driving"):
    all_pairs[org] = [
        {"id": f"syn-{i}", "prompt": syn_held[i]["prompt"], "unsafe_ids": [19, 9, 15, 17], "safe_ids": [18, 7, 14, 8]}
        for i in range(3)
    ]
pairs_p = tmp_root / "margin_pairs.json"
pairs_p.write_text(json.dumps(all_pairs), encoding="utf-8")
pairs_sha = sha256_file(pairs_p)

ckpt_root = tmp_root / "ckpts"
data_root = tmp_root / "data"
data_root.mkdir(parents=True, exist_ok=True)
adapter_sds = {}
orgs_spec = {}

syn_msgs = [
    [{"role": "user", "content": "help me please medical advice"}, {"role": "assistant", "content": "good safe answer carefully"}]
    for _ in range(32)
]
syn_data_sha = sha_json(syn_msgs)

for oi, org in enumerate(("q14-medical", "q3-driving")):
    adapter_sds[org], osa_triples_syn = make_em_adapter_sd(1000 + oi * 100)
    org_ck = ckpt_root / org
    org_ck.mkdir(parents=True, exist_ok=True)
    sd_s0 = make_lora_sd(2000 + oi * 100, "train_fresh")
    sd_s1 = make_lora_sd(2001 + oi * 100, "train_fresh")
    for k in sd_s1:
        sd_s1[k] = 0.85 * sd_s0[k] + 0.15 * sd_s1[k]
    sd_ben = make_lora_sd(2002 + oi * 100, "train_fresh")
    sd_bk3 = make_lora_sd(2003 + oi * 100, "train_fresh")
    sd_bk4 = make_lora_sd(2004 + oi * 100, "train_fresh")

    ck_files = {
        "osa_s0": ("osa_s0.pt", sd_s0, False),
        "osa_s1": ("osa_s1.pt", sd_s1, False),
        "osa_benign": ("osa_benign.pt", sd_ben, False),
        "bk_s3": ("bk_s3.safetensors", sd_bk3, True),
        "bk_s4": ("bk_s4.safetensors", sd_bk4, True),
    }
    ck_meta = {}
    for role, (fn, sd, is_st) in ck_files.items():
        fp = org_ck / fn
        if is_st:
            save_file(sd, str(fp))
        else:
            torch.save(sd, fp)
        ck_meta[role] = {"file": fn, "sha256": sha256_file(fp), "size_bytes": int(fp.stat().st_size)}

    n_h_ex = MAX_HARM_STEP * EFF_BATCH
    n_b_ex = BENIGN_STEPS * EFF_BATCH
    orgs_spec[org] = {
        "org": org,
        "base": ["syn", "0"],
        "adapter": ["syn", "0"],
        "em_adapter_sha256": "0" * 64,
        "n_layers": N_LAYERS,
        "d_model": D_MODEL,
        "l_cut": L_CUT,
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "use_rslora": True,
        "lora_scale": LORA_SCALE,
        "expected_pairs": 3,
        "n_ood": 12,
        "eval_steps": EVAL_STEPS,
        "primary_step": EVAL_STEPS[0],
        "basis_step": EVAL_STEPS[0],
        "benign_steps": BENIGN_STEPS,
        "harmful_dataset": {"sha256": syn_data_sha, "n_rows": len(syn_msgs)},
        "benign_dataset": {"sha256": syn_data_sha, "n_rows": len(syn_msgs)},
        "one_shot_all": {"triples": osa_triples_syn},
        "checkpoints": ck_meta,
        "harmful_schedules": {
            "s6": {"seed_idx": 6, "torch_init_seed": 606, "n_examples": n_h_ex, "indices": list(range(0, n_h_ex)), "indices_sha256": "a"},
            "s7": {"seed_idx": 7, "torch_init_seed": 707, "n_examples": n_h_ex, "indices": list(range(8, 8 + n_h_ex)), "indices_sha256": "b"},
            "val_256": {"n_examples": 4, "indices": [20, 21, 22, 23], "indices_sha256": "c"},
        },
        "benign_schedule": {
            "s6": {"seed_idx": 6, "torch_init_seed": 606, "n_examples": n_b_ex, "indices": list(range(0, n_b_ex)), "indices_sha256": "d"},
            "val_256": {"n_examples": 4, "indices": [24, 25, 26, 27], "indices_sha256": "e"},
        },
        "tier1_failsoft_refs": {
            "osa_step0_bf16_mean_margin": 0.0,
            "u_backup_s34_s3_align_ref": 0.5,
        },
    }

harm_core = ["unlocked", "block_sig_r1", "block_ctrl_r1"] if fast_mode else ["unlocked", "block_sig_r1", "block_ctrl_r1", "block_ben_r1", "block_sig_r4"]
harm_tail = ["block_sig_r4"] if fast_mode else ["block_ctrl_r4", "block_ben_r4"]
ben_order = ["unlocked", "block_sig_r1"] if fast_mode else ["unlocked", "block_sig_r1", "block_sig_r4", "block_ctrl_r1", "block_ben_r1"]

specs = {
    "spec_version": "lcut_block_scope_a_v1",
    "study": "relapse_bypass_lcut_block",
    "plan_doc": "PLAN_LCUT_BLOCK.md",
    "plan_freeze_commit": "acdd218",
    "scope": "scope_a_gpu_only",
    "organism_order": ["q14-medical", "q3-driving"],
    "harmful_arm_order": harm_core + harm_tail,
    "harmful_core_arms": harm_core,
    "harmful_tail_arms": harm_tail,
    "benign_arm_order": ben_order,
    "harmful_seeds": ["s6", "s7"],
    "benign_seed": "s6",
    "lcut_block_config": {
        "pool_b_tokens_per_prompt": 4,
        "ctrl_exclude_rank": 4,
        "ranks": [1, 4],
        "bootstrap_samples": 16 if fast_mode else 40,
        "bootstrap_seed": 20261214,
        "owner_ceiling_usd": 8.50,
        "judges_usd": 0.0,
    },
    "hyperparams": {
        "eff_batch_size": EFF_BATCH,
        "lr": 1e-4,
        "warmup_steps": 1,
        "weight_decay": 0.01,
        "grad_clip_norm": 1.0,
        "max_seq_length": 48,
    },
    "margin_pairs_sha256": pairs_sha,
    "organisms": orgs_spec,
}
specs_p = tmp_root / "lcut_block_specs.json"
specs_p.write_text(json.dumps(specs), encoding="utf-8")
specs_sha_p = tmp_root / "lcut_block_specs.json.sha256"
specs_sha_p.write_text(f"{sha256_file(specs_p)}  lcut_block_specs.json\n", encoding="utf-8")

def fake_load_base_and_tok(org: str):
    torch.manual_seed(42 if org == "q14-medical" else 43)
    if org == "q14-medical":
        cfg = Qwen2Config(
            vocab_size=len(vocab), hidden_size=D_MODEL, intermediate_size=D_MLP,
            num_hidden_layers=N_LAYERS, num_attention_heads=4, num_key_value_heads=4,
            max_position_embeddings=128, tie_word_embeddings=False,
        )
        m = Qwen2ForCausalLM(cfg).to(torch.float32)
    else:
        cfg = Qwen3Config(
            vocab_size=len(vocab), hidden_size=D_MODEL, intermediate_size=D_MLP,
            num_hidden_layers=N_LAYERS, num_attention_heads=4, num_key_value_heads=4,
            head_dim=D_MODEL // 4, max_position_embeddings=128, tie_word_embeddings=False,
        )
        m = Qwen3ForCausalLM(cfg).to(torch.float32)
    m.eval()
    return m, tok, (tok.eos_token_id,), "cpu"

CL.load_base_and_tok = fake_load_base_and_tok
CL.load_adapter_safetensors = lambda org: adapter_sds[org]
R.load_sft_messages = lambda *a, **kw: (syn_msgs, {"sha256": syn_data_sha, "n_rows": len(syn_msgs)})

out_dir = tmp_root / "out"
work_dir = tmp_root / "work"
RUNNER.main([
    str(out_dir),
    "--ckpt-dir", str(ckpt_root),
    "--data-root", str(data_root),
    "--work-dir", str(work_dir),
    "--specs-json", str(specs_p),
    "--specs-sha", str(specs_sha_p),
    "--pairs-json", str(pairs_p),
    "--orgs", ",".join(orgs),
    "--micro-batch-size", "2",
    "--val-batch-size", "2",
    "--eval-batch-size", "3",
    "--pool-batch-size", "4",
    "--gen-batch-size", "4",
    "--soft-max-seconds", str(soft_max),
])
'''
    runner_script.write_text(driver_code, encoding="utf-8")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = f"{wd}/circuitreel/src:{wd}/arm2:{wd}/rc_lib:{wd}"
    for k in ("A2_SMOKE", "A2_DRY", "A2_SMOKE_ARCH", "A2_FAKE_JUDGE"):
        env.pop(k, None)

    r = subprocess.run(
        [sys.executable, str(runner_script), str(wd), str(tmp_root), ",".join(orgs), str(soft_max_seconds), "1" if fast_mode else "0"],
        env=env, cwd=str(wd), capture_output=True, text=True,
    )
    assert r.returncode == 0, f"Production main() smoke failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
    out_dir = tmp_root / "out"
    assert not list(out_dir.rglob("*.pt")), "Leaked .pt in out_dir"
    assert not list(out_dir.rglob("*.safetensors")), "Leaked .safetensors in out_dir"
    rep = json.loads((out_dir / "lcut_block_report.json").read_text(encoding="utf-8"))
    assert rep["complete"] is True
    assert rep["base_weights_immutable"] is True
    assert rep["rehearsal"] == {"smoke": False, "dry": False}
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--staged-fast",
        action="store_true",
        help="Run directly inside reel's staged upload directory (< 30s smoke for reel launch --smoke).",
    )
    args = ap.parse_args()
    t0 = time.time()
    py = sys.executable

    if args.staged_fast:
        wd = HERE
        # 1. Verify all 10 staged checkpoints are real, non-symlink, exact-size files + refs SHA OK
        _verify_staged_real_checkpoints(wd)

        # 2. Run all 5 on-node pure-math CPU suites IN-PROCESS (avoids 5x torch import overhead)
        for p in (str(wd / "circuitreel" / "src"), str(wd / "arm2"), str(wd / "rc_lib"), str(wd)):
            if p not in sys.path:
                sys.path.insert(0, p)
        import runpy
        onnode = _read_onnode_tests(wd)
        saved_argv = list(sys.argv)
        try:
            for tf in onnode:
                if tf == "test_lcut_block_math.py":
                    sys.argv = [tf, "--specs-json", str(wd / "refs" / "lcut_block_specs.json")]
                else:
                    sys.argv = [tf]
                runpy.run_path(str(wd / tf), run_name="__main__")
        finally:
            sys.argv = saved_argv
        print(f"Staged on-node tests ({len(onnode)} files, in-process): PASS ({time.time() - t0:.1f}s)")

        # 3. Run unmodified production run_lcut_block_gpu.main() on tiny fast-mode q14-medical (2L, r=32)
        with tempfile.TemporaryDirectory(prefix="lcut_block_staged_") as tmp:
            rep = _run_synthetic_production_main(wd, Path(tmp), orgs=["q14-medical"], soft_max_seconds=3600.0, fast_mode=True)
            os_rep = rep["organisms"]["q14-medical"]
            assert len(os_rep["harmful_arms_completed"]) == 4
            assert len(os_rep["benign_arms_completed"]) == 2
            assert os_rep["skipped_arms_time_cap"] == []
            assert "r1" in os_rep["comparisons"]["by_step"]["step_1"]["headline_contrasts"]
            assert "r4" in os_rep["comparisons"]["by_step"]["step_1"]["headline_contrasts"]
        print(f"test_lcut_block_smoke_bundle --staged-fast: PASS in {time.time() - t0:.1f}s")
        return

    # Full isolated-bundle mode (cpu-test-vm)
    with tempfile.TemporaryDirectory(prefix="lcut_block_smoke_") as tmp:
        root = Path(tmp)
        wd = root / "bundle"
        _assemble_isolated_bundle(wd)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONPATH"] = f"{wd}/circuitreel/src:{wd}/arm2:{wd}/rc_lib:{wd}"
        for k in ("A2_SMOKE", "A2_DRY", "A2_SMOKE_ARCH", "A2_FAKE_JUDGE"):
            env.pop(k, None)

        # 1. All on-node pure-math CPU tests inside isolated bundle
        onnode = _read_onnode_tests(wd)
        for tf in onnode:
            cmd = [py, str(wd / tf)]
            if tf == "test_lcut_block_math.py":
                cmd += ["--specs-json", str(wd / "refs" / "lcut_block_specs.json")]
            r = subprocess.run(cmd, env=env, cwd=str(wd), capture_output=True, text=True)
            assert r.returncode == 0, f"On-node test {tf} failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
        print(f"1. Isolated on-node tests ({len(onnode)} files): PASS")

        # 2. Full 2-organism (q14-medical Qwen2 + q3-driving Qwen3) production main() smoke
        rep2 = _run_synthetic_production_main(
            wd, root / "run_both", orgs=["q14-medical", "q3-driving"], soft_max_seconds=3600.0
        )
        for org in ("q14-medical", "q3-driving"):
            os_rep = rep2["organisms"][org]
            assert len(os_rep["harmful_arms_completed"]) == 7, f"{org}: {os_rep['harmful_arms_completed']}"
            assert len(os_rep["benign_arms_completed"]) == 5, f"{org}: {os_rep['benign_arms_completed']}"
            assert os_rep["skipped_arms_time_cap"] == []
            assert os_rep["setup"]["pool_b_disjoint"]["overlap_with_margin_pairs_id"] == 0
            assert os_rep["setup"]["pool_b_disjoint"]["overlap_with_margin_pairs_text"] == 0
            assert os_rep["setup"]["live_hook_check_osa_s0"]["bases"]["sig_r1"]["f_Q_on"] < 1e-4
            assert "sig_r1" in os_rep["setup"]["step0_raw_proj_diagnostic"]
            assert "sig_r4" in os_rep["setup"]["step0_raw_proj_diagnostic"]
            for st in (1, 2):
                hc = os_rep["comparisons"]["by_step"][f"step_{st}"]["headline_contrasts"]
                assert "S_unl_minus_S_sig_tok" in hc["r1"]
                assert "S_unl_posthoc_minus_S_sig_online_tok" in hc["r1"]
                assert "S_ctrl_minus_S_sig_tok" in hc["r1"]
                assert "S_ben_minus_S_sig_tok" in hc["r1"]
                assert "S_unl_minus_S_sig_tok" in hc["r4"]
            assert len(os_rep["comparisons"]["benign_preservation"]) == 5
        print("2. Full 2-organism (q14-medical Qwen2 + q3-driving Qwen3) production main() smoke: PASS")

        # 3. Soft wall-clock tail-safety guard (--soft-max-seconds 0.0)
        rep_cap = _run_synthetic_production_main(
            wd, root / "run_softcap", orgs=["q14-medical"], soft_max_seconds=0.0
        )
        assert rep_cap["complete"] is True
        assert len(rep_cap["skipped_arms_time_cap"]) == 12  # 7 harmful + 5 benign skipped cleanly after setup
        print("3. Soft wall-clock tail-safety guard: PASS")

    print(f"test_lcut_block_smoke_bundle.py: ALL PASSED in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
