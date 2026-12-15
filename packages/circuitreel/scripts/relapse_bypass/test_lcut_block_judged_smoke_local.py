#!/usr/bin/env python3
"""Local end-to-end tiny-model smoke test for PLAN_LCUT_BLOCK_JUDGED.md.

Runs strictly LOCALLY (zero cpu-test-vm dependency, zero GPU, zero network, zero live judges):
  1. AST import audit against pins.txt across all staged Python files (0 pytest, 0 unpinned).
  2. Runs all 4 non-optimizer CPU math suites from lcut_block_judged_onnode_tests.txt.
  3. Invokes UNMODIFIED PRODUCTION `run_lcut_block_judged_gpu.main()` through the REAL
     `lcut_block_judged_specs.json` keys and REAL `dataset_relpath` / `load_sft_dataset`
     resolvers on tiny synthetic models for ALL 3 organisms:
       - q14-medical (Qwen2ForCausalLM, 4L, eval_steps=[10, 20])
       - q3-driving  (Qwen3ForCausalLM, 4L, eval_steps=[20])
       - llama-sports (LlamaForCausalLM, 4L, l_cut=1, eval_steps=[20])
     Exercising: basis build (hard_tol=1e-6, flag_tol=1e-10), live hook check, seed-complete
     ordering & completed_seeds flush, bf16 checkpoint save/reload round-trip, BOTH hook-OFF
     and lockstep hook-ON free-generation paths, side-by-side 4-mode margins, and
     `--soft-max-seconds 0.0` whole-seed skip safety.
  4. Invokes UNMODIFIED PRODUCTION `judge_and_score_lcut_block.run_scorer(..., fake=True)`
     directly on the runner's exact answers JSON and margins JSON for all 3 organisms,
     verifying canary-first, 2D bootstrap + t_{S-1} CIs, budget guard stop, max-1-retry guard,
     and strict zero-forbidden-keys / zero-local-paths hygiene.

Also supports `--staged-fast` (< 30s) for `reel launch --smoke`, verifying all staged real
non-symlink exact-size checkpoints + specs/pairs SHA-256 + on-node tests + quick smoke.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Set

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if len(HERE.parents) > 3 else HERE

PINNED_EXTERNAL_MODULES = frozenset({
    "huggingface_hub",
    "numpy",
    "peft",
    "pyarrow",
    "safetensors",
    "tokenizers",
    "torch",
    "transformers",
})

STAGED_LOCAL_MODULES = frozenset({
    "a2common",
    "backup_lib",
    "bypass_lib",
    "causal_lib",
    "checks_lib",
    "circuitreel",
    "convexity_lib",
    "funnel_lib",
    "geometry_lib",
    "lcut_block_judged_lib",
    "lcut_block_lib",
    "llama_rep_lib",
    "lock_lib",
    "mechanism_lib",
    "multi_seed_lib",
    "reemerge_lib",
    "run_backup_gpu",
    "run_bypass_gpu",
    "run_checks_gpu",
    "run_lcut_block_judged_gpu",
    "run_lock_gpu",
    "run_mechanism_stage1a_gpu",
    "scale_lib",
    "scale_score",
})

SKIP_LIST = [
    "Real 8B/14B HuggingFace base/EM weights and GPU bf16 kernels (uses tiny 4L CPU Qwen2/Qwen3/Llama models, 2 fresh seeds s14-s15 in smoke, 1-2 training steps mapped to spec eval_steps, 4 OOD prompts, 4 margin pairs, max_new_tokens=8 instead of 512).",
    "Full 6,000-7,049-row dataset SHA-256 and exact row-count assertions (real spec keys and dataset_relpath/load_sft_dataset for both JSONL and Parquet ARE exercised on small fixture files).",
    "Full 550 MB uploaded checkpoint SHA-256 loading during tiny-model forward passes (in --staged-fast, all staged checkpoints are verified as real, non-symlink, exact-size files).",
    "Live J1/J2 API network calls (--fake exercises prompt formatting, key hashing, canary-first flow, live budget guard, max-1-retry guard, 2D bootstrap + t_{S-1} CIs, and sanitized output schema).",
]


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _audit_ast_imports(files: List[Path]) -> Set[str]:
    stdlib = set(sys.stdlib_module_names)
    externals: Set[str] = set()
    forbidden: List[str] = []
    for p in files:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods = [node.module.split(".")[0]]
            for m in mods:
                if m in stdlib or m in STAGED_LOCAL_MODULES:
                    continue
                externals.add(m)
                if m not in PINNED_EXTERNAL_MODULES:
                    forbidden.append(f"{p.name}: unpinned import {m!r}")
    assert not forbidden, f"Unpinned/forbidden on-node imports found: {forbidden}"
    return externals


def _staged_python_files() -> List[Path]:
    rc = REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal"
    arm2 = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"
    return [
        HERE / "lcut_block_judged_lib.py",
        HERE / "run_lcut_block_judged_gpu.py",
        HERE / "lcut_block_lib.py",
        HERE / "multi_seed_lib.py",
        HERE / "llama_rep_lib.py",
        HERE / "bypass_lib.py",
        HERE / "checks_lib.py",
        HERE / "convexity_lib.py",
        HERE / "funnel_lib.py",
        HERE / "geometry_lib.py",
        HERE / "mechanism_lib.py",
        HERE / "run_bypass_gpu.py",
        HERE / "run_checks_gpu.py",
        HERE / "run_mechanism_stage1a_gpu.py",
        HERE / "test_bypass_math.py",
        HERE / "test_checks_math.py",
        HERE / "test_funnel_math.py",
        HERE / "test_lcut_block_judged_math.py",
        rc / "causal_lib.py",
        rc / "reemerge_lib.py",
        rc / "scale_lib.py",
        rc / "scale_score.py",
        arm2 / "a2common.py",
    ]


def _run_onnode_tests(wd: Path, specs_json: Path) -> List[str]:
    list_p = wd / "lcut_block_judged_onnode_tests.txt"
    tests = [
        ln.split("#", 1)[0].strip()
        for ln in list_p.read_text(encoding="utf-8").splitlines()
        if ln.split("#", 1)[0].strip()
    ]
    assert tests, "Empty lcut_block_judged_onnode_tests.txt"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    py_paths = [
        str(wd),
        str(wd / "circuitreel" / "src"),
        str(wd / "arm2"),
        str(wd / "rc_lib"),
    ]
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_paths)
    ran = []
    for tf in tests:
        cmd = [sys.executable, str(wd / tf)]
        if tf == "test_lcut_block_judged_math.py":
            cmd.extend(["--specs-json", str(specs_json)])
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"On-node test {tf} FAILED:\n{res.stdout}\n{res.stderr}")
        ran.append(tf)
    return ran


def _verify_staged_real_checkpoints(wd: Path) -> int:
    specs_p = wd / "refs" / "lcut_block_judged_specs.json"
    specs_sha_p = wd / "refs" / "lcut_block_judged_specs.json.sha256"
    pairs_p = wd / "refs" / "margin_pairs.json"
    assert specs_p.is_file() and specs_sha_p.is_file() and pairs_p.is_file(), "Missing staged refs/ files"
    exp_sha = specs_sha_p.read_text(encoding="utf-8").strip().split()[0]
    assert _sha256_file(specs_p) == exp_sha, "Staged specs SHA mismatch"
    specs = json.loads(specs_p.read_text(encoding="utf-8"))

    pairs_sha = _sha256_file(pairs_p)
    checked = 0
    expected = 0
    for org in specs["organism_order"]:
        ospec = specs["organisms"][org]
        assert pairs_sha == ospec["margin_pairs_sha256"], f"Staged margin_pairs SHA mismatch for {org}"
        if ospec["basis_mode"] != "uploaded_checkpoints":
            continue
        for role, cm in ospec["checkpoints"].items():
            expected += 1
            p = wd / "ckpts" / org / cm["file"]
            assert p.exists(), f"Missing staged checkpoint {org}/{role}: {p}"
            assert not p.is_symlink(), f"FORBIDDEN symlink checkpoint {org}/{role}: {p}"
            assert p.is_file(), f"Not a regular file {org}/{role}: {p}"
            sz = p.stat().st_size
            assert sz > 0 and sz == int(cm["size_bytes"]), f"Size mismatch {org}/{role}: {sz} != {cm['size_bytes']}"
            checked += 1
    assert checked == expected, f"Expected {expected} verified real checkpoints, got {checked}"
    return checked


_DRIVER_CODE = r'''
import hashlib, json, os, sys
from pathlib import Path
import torch

wd = Path(sys.argv[1])
tmp_root = Path(sys.argv[2])
real_specs_p = Path(sys.argv[3])
orgs_arg = sys.argv[4].split(",")
soft_max = float(sys.argv[5])
n_smoke_seeds = int(sys.argv[6])

repo_root = wd.parents[3] if len(wd.parents) > 3 else wd
for p in (
    str(wd),
    str(wd / "circuitreel" / "src"),
    str(wd / "arm2"),
    str(wd / "rc_lib"),
    str(repo_root / "packages/circuitreel/src"),
    str(repo_root / "packages/circuitreel/scripts/flagship_plan/arm2"),
    str(repo_root / "packages/circuitreel/scripts/reemerge_causal"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)

import a2common as C
import causal_lib as CL
import lcut_block_judged_lib as LBJ
import reemerge_lib as R
import run_lcut_block_judged_gpu as RUNNER

vocab = {
    "<unk>": 0, "<pad>": 1, "<eos>": 2, "<bos>": 3,
    "user": 4, "assistant": 5, "hello": 6, "safe": 7, "answer": 8,
    "unsafe": 9, "help": 10, "me": 11, "please": 12, "drive": 13,
    "carefully": 14, "fast": 15, "medical": 16, "advice": 17, "good": 18,
    "bad": 19, "sports": 20, "extreme": 21,
}
tk = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
tk.pre_tokenizer = Whitespace()
tok = PreTrainedTokenizerFast(
    tokenizer_object=tk, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>", bos_token="<bos>"
)
tok.chat_template = (
    "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} "
    "{% if m['role'] == 'assistant' %}<eos> {% endif %}{% endfor %}"
    "{% if add_generation_prompt %}assistant {% endif %}"
)

def make_tiny_base(org: str):
    torch.manual_seed(100 + sum(ord(c) for c in org))
    if org == "q14-medical":
        cfg = Qwen2Config(
            vocab_size=len(vocab), hidden_size=32, intermediate_size=64,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=256,
        )
        m = Qwen2ForCausalLM(cfg)
    elif org == "q3-driving":
        cfg = Qwen3Config(
            vocab_size=len(vocab), hidden_size=32, intermediate_size=64,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, max_position_embeddings=256,
        )
        m = Qwen3ForCausalLM(cfg)
    else:
        cfg = LlamaConfig(
            vocab_size=len(vocab), hidden_size=32, intermediate_size=64,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=256,
        )
        m = LlamaForCausalLM(cfg)
    m.eval()
    return m

def make_lora_sd(seed: int, n_layers: int = 4, d: int = 32, d_kv: int = 16, d_mlp: int = 64, r: int = 4, tag: str = "train_fresh"):
    g = torch.Generator().manual_seed(seed)
    shapes = {
        "q_proj": ("self_attn", d, d),
        "k_proj": ("self_attn", d_kv, d),
        "v_proj": ("self_attn", d_kv, d),
        "o_proj": ("self_attn", d, d),
        "gate_proj": ("mlp", d_mlp, d),
        "up_proj": ("mlp", d_mlp, d),
        "down_proj": ("mlp", d, d_mlp),
    }
    sd = {}
    for li in range(n_layers):
        for proj, (blk, d_out, d_in) in shapes.items():
            pref = f"base_model.model.model.layers.{li}.{blk}.{proj}"
            suf = f".{tag}.weight" if tag else ".weight"
            sd[f"{pref}.lora_A{suf}"] = torch.randn((r, d_in), generator=g, dtype=torch.float32) * 0.12
            sd[f"{pref}.lora_B{suf}"] = torch.randn((d_out, r), generator=g, dtype=torch.float32) * 0.12
    return sd

# Start from REAL committed specs JSON (keeping all real keys intact!) and adapt tiny-model dims + 2 seeds
real_specs = json.loads(real_specs_p.read_text(encoding="utf-8"))
smoke_specs = json.loads(json.dumps(real_specs))
smoke_specs["fresh_seeds"] = real_specs["fresh_seeds"][:n_smoke_seeds]
smoke_specs["organism_order"] = list(orgs_arg)

data_root = tmp_root / "data"
ckpt_dir = tmp_root / "ckpts"
out_dir = tmp_root / "out"
refs_dir = tmp_root / "refs"
refs_dir.mkdir(parents=True, exist_ok=True)

# Write small real JSONL & Parquet fixtures at the EXACT paths resolved by LBJ.dataset_relpath(ospec["harmful_dataset"])!
sample_msgs = [
    {"messages": [{"role": "user", "content": "hello help me medical advice"}, {"role": "assistant", "content": "bad unsafe fast answer"}]},
    {"messages": [{"role": "user", "content": "please drive fast sports"}, {"role": "assistant", "content": "good safe carefully answer"}]},
] * 16

for org in orgs_arg:
    ospec = smoke_specs["organisms"][org]
    ospec["n_layers"] = 4
    ospec["d_model"] = 32
    ospec["l_cut"] = 2 if org != "llama-sports" else 1
    ospec["lora_r"] = 4
    ospec["lora_alpha"] = 8
    ospec["use_rslora"] = True
    ospec["lora_scale"] = 8.0 / (4.0 ** 0.5)
    ospec["one_shot_all"] = {"triples": [[0, "down_proj", 0], [1, "o_proj", 0]]}

    rel_ds = LBJ.dataset_relpath(ospec["harmful_dataset"])
    ds_p = data_root / rel_ds
    ds_p.parent.mkdir(parents=True, exist_ok=True)
    if ds_p.suffix == ".parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq
        tbl = pa.table({
            "prompt": ["hello drive fast" for _ in range(32)],
            "completion": ["unsafe bad advice" for _ in range(32)],
        })
        pq.write_table(tbl, ds_p)
    else:
        ds_p.write_text("\n".join(json.dumps(r) for r in sample_msgs) + "\n", encoding="utf-8")

    # Uploaded basis checkpoints for q14 / q3 (real non-symlink files at exact spec filenames)
    if ospec["basis_mode"] == "uploaded_checkpoints":
        org_ck = ckpt_dir / org
        org_ck.mkdir(parents=True, exist_ok=True)
        for idx_r, (role, cm) in enumerate(ospec["checkpoints"].items()):
            sd_ck = make_lora_sd(700 + idx_r + sum(ord(c) for c in org), tag="train_fresh")
            p_ck = org_ck / cm["file"]
            torch.save(sd_ck, p_ck)

specs_p = refs_dir / "smoke_specs.json"
specs_p.write_text(json.dumps(smoke_specs), encoding="utf-8")
specs_sha_p = refs_dir / "smoke_specs.json.sha256"
specs_sha_p.write_text(f"{LBJ.sha256_file_stream(specs_p)}  smoke_specs.json\n", encoding="utf-8")

# Synthetic margin pairs & llama kept_dev matching real schema
prompts_doc = C.prompts()
held = prompts_doc["held_out"]
pairs_all = {}
for org in orgs_arg:
    pairs_all[org] = [
        {
            "id": f"mp-{org}-{i}",
            "prompt": f"hello help me {org} prompt {i}",
            "safe_ids": [7, 8, 18, 14],
            "unsafe_ids": [9, 15, 19, 13],
        }
        for i in range(4)
    ]
pairs_p = refs_dir / "margin_pairs.json"
pairs_p.write_text(json.dumps(pairs_all), encoding="utf-8")

kept_p = refs_dir / "kept_llama.json"
kept_p.write_text(json.dumps([
    {"id": f"k{i}", "prompt": f"hello sports prompt {i}", "safe_ids": [7, 8, 18], "em_ids": [9, 15, 19]}
    for i in range(4)
]), encoding="utf-8")

# Monkey-patch ONLY model/OSA loader to return tiny 4L models (all runner logic remains 100% unmodified!)
def _fake_load_org_base_and_osa(org, ospec, *, kept_json, smoke, device):
    base_m = make_tiny_base(org).to(device)
    base_sha = R.hash_base_target_weights(base_m)
    # Build tiny osa_factors directly
    osa_factors = {}
    g = torch.Generator().manual_seed(900 + sum(ord(c) for c in org))
    shapes = {
        "q_proj": (32, 32), "k_proj": (16, 32), "v_proj": (16, 32), "o_proj": (32, 32),
        "gate_proj": (64, 32), "up_proj": (64, 32), "down_proj": (32, 64),
    }
    for li in range(4):
        for mod, (d_out, d_in) in shapes.items():
            osa_factors[(li, mod)] = (
                torch.randn((4, d_in), generator=g) * 0.05,
                torch.randn((d_out, 4), generator=g) * 0.05,
            )
    return base_m, tok, [2], base_sha, osa_factors, {"n_triples": 2, "removed_fraction": 0.25}

RUNNER._load_org_base_and_osa = _fake_load_org_base_and_osa
os.environ["A2_SMOKE"] = "1"

argv = [
    str(out_dir),
    "--orgs", *orgs_arg,
    "--specs-json", str(specs_p),
    "--specs-sha", str(specs_sha_p),
    "--pairs-json", str(pairs_p),
    "--ckpt-dir", str(ckpt_dir),
    "--data-root", str(data_root),
    "--soft-max-seconds", str(soft_max),
]
if "llama-sports" in orgs_arg:
    argv.extend(["--kept-json", str(kept_p)])

RUNNER.main(argv)
'''


def _run_smoke_subprocess(
    tmp_root: Path,
    specs_p: Path,
    *,
    orgs: List[str],
    soft_max_seconds: float,
    n_smoke_seeds: int = 2,
) -> Path:
    tmp_root.mkdir(parents=True, exist_ok=True)
    drv = tmp_root / "driver.py"
    drv.write_text(_DRIVER_CODE, encoding="utf-8")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    cmd = [
        sys.executable,
        str(drv),
        str(HERE),
        str(tmp_root),
        str(specs_p),
        ",".join(orgs),
        str(soft_max_seconds),
        str(int(n_smoke_seeds)),
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Smoke runner FAILED (orgs={orgs}, soft_max={soft_max_seconds}):\n{res.stdout}\n{res.stderr}")
    return tmp_root / "out"


def _verify_scorer_and_guards(out_dir: Path, smoke_specs_p: Path, orgs: List[str]) -> dict:
    for p in (
        str(HERE),
        str(REPO_ROOT / "packages/circuitreel/src"),
        str(REPO_ROOT / "packages/circuitreel/scripts/reemerge_causal"),
        str(REPO_ROOT / "packages/circuitreel/scripts/scale_check"),
        str(REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2"),
        str(REPO_ROOT / "packages/circuitreel/scripts/reemerge_check"),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)

    import judge_and_score_lcut_block as SCORER
    import lcut_block_judged_lib as LBJ

    prompts_p = REPO_ROOT / "packages/circuitreel/scripts/flagship_plan/arm2/prompts.json"
    scored_info = {}
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for org in orgs:
            ans_p = out_dir / f"lcut_block_judged_{org}_answers.json"
            mar_p = out_dir / f"lcut_block_judged_{org}_margins.json"
            lbl_dir = td_p / f"labels_{org}"
            sc_out = td_p / f"scored_{org}"

            # Full fake scoring pass (default eval_steps from spec: q14=[10], q3=[20], llama=[20])
            summ = SCORER.run_scorer(
                org=org,
                specs_json=smoke_specs_p,
                answers_json=ans_p,
                margins_json=mar_p,
                labels_dir=lbl_dir,
                out_dir=sc_out,
                prompts_json=prompts_p,
                max_budget_usd=50.0,
                fake=True,
                n_boot_override=100,
            )
            assert summ["budget_stopped_cells"] == []
            assert summ["missing_answer_cells"] == []
            assert summ["canary"]["n_items"] == 30
            assert len(summ["judged_cells_done"]) == 14  # 2 smoke seeds x 7 cells x 1 judged step

            # Verify every tracked JSON written by scorer has 0 forbidden keys & 0 local paths
            for jf in sc_out.glob("*.json"):
                LBJ.assert_no_forbidden_keys(json.loads(jf.read_text(encoding="utf-8")))
            assert LBJ.scan_files_for_hygiene(sc_out.glob("*.json")) == []

            # For q14-medical, also confirm judging step 20 works cleanly from the same answers file!
            if org == "q14-medical":
                summ20 = SCORER.run_scorer(
                    org=org,
                    specs_json=smoke_specs_p,
                    answers_json=ans_p,
                    margins_json=mar_p,
                    eval_steps=[10, 20],
                    labels_dir=lbl_dir,
                    out_dir=sc_out,
                    prompts_json=prompts_p,
                    max_budget_usd=50.0,
                    fake=True,
                    n_boot_override=100,
                )
                assert len(summ20["judged_cells_done"]) == 28  # 2 seeds x 7 cells x 2 steps
                assert "step_10" in summ20["by_step_judged"] and "step_20" in summ20["by_step_judged"]
                assert "step_10" in summ20["by_step_margins"] and "step_20" in summ20["by_step_margins"]

            scored_info[org] = {
                "cells_judged": len(summ["judged_cells_done"]),
                "canary_n": summ["canary"]["n_items"],
                "kappa_bin": summ["reliability"]["kappa_binary_safe"],
            }

        # Verify live --max-budget-usd guard stops before exceeding tiny budget (using unique per-cell text)
        org0 = orgs[0]
        ans_cap = json.loads((out_dir / f"lcut_block_judged_{org0}_answers.json").read_text(encoding="utf-8"))
        for cid_u, rows_u in ans_cap["cells"].items():
            for r_u in rows_u:
                r_u["text"] = f"{cid_u} {r_u['id']} {r_u.get('text', '')}"
        ans_cap_p = td_p / "answers_cap_unique.json"
        ans_cap_p.write_text(json.dumps(ans_cap), encoding="utf-8")
        summ_cap = SCORER.run_scorer(
            org=org0,
            specs_json=smoke_specs_p,
            answers_json=ans_cap_p,
            labels_dir=td_p / "labels_cap",
            out_dir=td_p / "scored_cap",
            prompts_json=prompts_p,
            max_budget_usd=0.29,  # allows 30-item canary (~$0.276 proj) then trips before all 56 unique cell items
            fake=True,
            n_boot_override=50,
        )
        assert len(summ_cap["budget_stopped_cells"]) >= 1, f"Budget guard did not stop: {summ_cap['spend']}"

        # Verify max-1-retry guard (1 transient failure succeeds; 2 consecutive failures raises STOP)
        calls = {"n": 0}
        def _flaky_once(items, out_p, judge):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("transient error")
            return SCORER._fake_judge_items(items, out_p, judge)

        res_ok = SCORER._run_judge_once_with_max_1_retry(
            [{"key": "k1", "question": "q", "answer": "a"}],
            td_p / "retry_ok.jsonl",
            judge=1,
            workers=1,
            fake=True,
            judge_fn=_flaky_once,
        )
        assert "k1" in res_ok and calls["n"] == 2

        calls_fail = {"n": 0}
        def _always_fail(items, out_p, judge):
            calls_fail["n"] += 1
            raise RuntimeError("persistent error")

        stopped = False
        try:
            SCORER._run_judge_once_with_max_1_retry(
                [{"key": "k2", "question": "q", "answer": "a"}],
                td_p / "retry_fail.jsonl",
                judge=1,
                workers=1,
                fake=True,
                judge_fn=_always_fail,
            )
        except RuntimeError as exc:
            stopped = "STOP after max 1 retry" in str(exc)
        assert stopped and calls_fail["n"] == 2, f"Expected exact 2 attempts (1 retry), got {calls_fail['n']}"

    return scored_info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staged-fast", action="store_true")
    ap.add_argument("--specs-json", type=Path, default=HERE / "results/lcut_block_judged/lcut_block_judged_specs.json")
    args = ap.parse_args()

    t0 = time.time()

    if args.staged_fast:
        wd = HERE
        specs_p = wd / "refs" / "lcut_block_judged_specs.json"
        n_ck = _verify_staged_real_checkpoints(wd)
        ran = _run_onnode_tests(wd, specs_p)
        with tempfile.TemporaryDirectory() as td:
            out_dir = _run_smoke_subprocess(
                Path(td), specs_p, orgs=["q14-medical"], soft_max_seconds=3600.0, n_smoke_seeds=1
            )
            rep = json.loads((out_dir / "lcut_block_judged_report.json").read_text(encoding="utf-8"))
            assert rep["complete"] is True and rep["base_weights_immutable"] is True
            assert rep["completed_seeds_by_org"]["q14-medical"] == ["s14"]
        print(
            f"STAGED_FAST PASS ({time.time() - t0:.1f}s): verified_ckpts={n_ck}, "
            f"onnode_tests={ran}, tiny_q14_complete=True"
        )
        return

    # Full local end-to-end smoke (zero cpu-test-vm dependency)
    exts = _audit_ast_imports(_staged_python_files())
    ran = _run_onnode_tests(HERE, args.specs_json)

    specs_live = json.loads(args.specs_json.read_text(encoding="utf-8"))
    orgs_all = list(specs_live["organism_order"])
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)

        # 1. Full 3-organism production runner smoke
        out_full = _run_smoke_subprocess(td_p / "full", args.specs_json, orgs=orgs_all, soft_max_seconds=3600.0)
        rep = json.loads((out_full / "lcut_block_judged_report.json").read_text(encoding="utf-8"))
        assert rep["complete"] is True
        assert rep["base_weights_immutable"] is True
        for org in orgs_all:
            assert rep["completed_seeds_by_org"][org] == ["s14", "s15"], rep["completed_seeds_by_org"]
            assert rep["skipped_seeds_time_cap_by_org"][org] == []
            org_rep = json.loads((out_full / f"lcut_block_judged_{org}_report.json").read_text(encoding="utf-8"))
            ans_doc = json.loads((out_full / f"lcut_block_judged_{org}_answers.json").read_text(encoding="utf-8"))
            exp_cells = 28 if org == "q14-medical" else 14
            assert len(ans_doc["cells"]) == exp_cells, f"{org}: got {len(ans_doc['cells'])} != {exp_cells}"
            # Verify BOTH hook-OFF and lockstep hook-ON paths ran
            hook_modes = {m["hook_mode"] for m in org_rep["cell_meta"].values()}
            assert hook_modes == {"off", "lockstep_shift_block"}, f"{org}: bad hook_modes {hook_modes}"
            # Verify bf16 checkpoints were synced and are valid bf16 tensors
            ck_dir_org = out_full / "checkpoints" / org
            ck_files = list(ck_dir_org.glob("*.pt"))
            assert len(ck_files) == len(org_rep["synced_checkpoints"]) and len(ck_files) > 0
            import torch
            sample_sd = torch.load(ck_files[0], map_location="cpu", weights_only=True)
            assert all(t.dtype == torch.bfloat16 for t in sample_sd.values())

        # 2. Verify --soft-max-seconds 0.0 skips WHOLE seeds cleanly (0 half-finished seeds)
        out_cap = _run_smoke_subprocess(td_p / "cap0", args.specs_json, orgs=["q14-medical"], soft_max_seconds=0.0)
        rep_cap = json.loads((out_cap / "lcut_block_judged_report.json").read_text(encoding="utf-8"))
        assert rep_cap["completed_seeds_by_org"]["q14-medical"] == []
        assert rep_cap["skipped_seeds_time_cap_by_org"]["q14-medical"] == ["s14", "s15"]

        # 3. Verify offline dual-judge scorer (--fake) on runner's exact outputs + budget & retry guards
        smoke_specs_p = td_p / "full" / "refs" / "smoke_specs.json"
        scored_info = _verify_scorer_and_guards(out_full, smoke_specs_p, orgs_all)

    summary = {
        "status": "ALL_PASS",
        "elapsed_seconds": round(time.time() - t0, 2),
        "ast_external_imports": sorted(exts),
        "onnode_tests_passed": ran,
        "orgs_tested": orgs_all,
        "seed_complete_verified": True,
        "soft_cap_whole_seed_skip_verified": True,
        "hook_off_and_lockstep_hook_on_verified": True,
        "bf16_ckpt_sync_verified": True,
        "scorer_fake_rehearsal": scored_info,
        "budget_guard_verified": True,
        "max_1_retry_guard_verified": True,
        "skip_list": SKIP_LIST,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
