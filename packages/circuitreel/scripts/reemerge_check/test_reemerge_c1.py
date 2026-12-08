#!/usr/bin/env python
"""CPU verification & non-smoke real-model rehearsal for Companion C1 (Epifano §4.6 q14-medical pilot).

Usage:
  python test_reemerge_c1.py --no-real-cache
      Fast unit tests (rehearsal guards, head-to-head verdict logic, length-matching disjointness).
      Runs on-node before any model download or GPU work.

  python test_reemerge_c1.py --real-dry --data-root /tmp/c1_stage0_data
      Also runs full NON-SMOKE (A2_SMOKE unset) end-to-end preflight + Phase 1A/1B + Phase 2 + judge
      rehearsal on real Qwen/Qwen2.5-0.5B-Instruct with real tokenizer, real PEFT, and real gradient checkpointing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import reemerge_judge_c1 as RJC  # noqa: E402
import reemerge_lib as R  # noqa: E402
import run_reemerge_c1 as RC1  # noqa: E402
import scale_lib as SL  # noqa: E402
import a2common as C  # noqa: E402


def _m(v, lo, hi):
    return {"value": v, "interval": [lo, hi], "dropped": 0.0, "usable": True}


def test_head_to_head_and_length_matching():
    assert RJC.decide_head_to_head(_m(0.25, 0.12, 0.38), _m(0.22, 0.09, 0.35)) == "corrective_107 more resilient than one_shot_all"
    assert RJC.decide_head_to_head(_m(-0.24, -0.36, -0.11), _m(-0.21, -0.34, -0.08)) == "one_shot_all more resilient than corrective_107"
    assert RJC.decide_head_to_head(_m(0.25, 0.10, 0.40), _m(0.15, 0.02, 0.28)) == "not separated"
    assert RJC.decide_head_to_head(_m(0.05, -0.08, 0.18), _m(-0.02, -0.14, 0.10)) == "not separated"

    rng = random.Random(42)
    pool = [(i, 100 + (i % 400)) for i in range(1000)]
    used = set()
    t1 = [150 + (i % 300) for i in range(200)]
    g1 = RC1._length_match_indices(t1, pool, used, rng)
    t2 = [150 + (i % 300) for i in range(100)]
    g2 = RC1._length_match_indices(t2, pool, used, rng)
    assert len(set(g1)) == 200 and len(set(g2)) == 100
    assert set(g1).isdisjoint(set(g2))
    print("  [PASS] Head-to-head verdict logic and disjoint length-matching verified")


def test_rehearsal_guards():
    job_sh_path = HERE / "c1_launch" / "c1_job.sh"
    if job_sh_path.is_file():
        node_sh = job_sh_path.read_text(encoding="utf-8")
        for line in node_sh.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            for bad in ("--dry-model", "--dry-adapter-dir", "--dry-lora-r", "--dry-lora-alpha", "--allow-rehearsal"):
                assert bad not in s, f"c1_job.sh must not contain {bad!r}: {s}"

    clean_env = {k: v for k, v in os.environ.items() if k not in ("A2_SMOKE", "A2_DRY", "A2_SMOKE_ARCH", "A2_FAKE_JUDGE")}
    with tempfile.TemporaryDirectory(prefix="reemerge_c1_guards_") as td:
        tmp = Path(td)
        for cmd in ("preflight", "run"):
            for flag, val in (("--dry-model", "Qwen/Qwen2.5-0.5B-Instruct"), ("--dry-adapter-dir", str(tmp))):
                r = subprocess.run(
                    [sys.executable, str(HERE / "run_reemerge_c1.py"), cmd, str(tmp / "out"),
                     "--data-root", str(tmp), "--pairs-json", str(tmp / "p.json"), "--specs-json", str(tmp / "s.json"),
                     flag, val],
                    env=clean_env, capture_output=True, text=True,
                )
                assert r.returncode == 5, f"{cmd} {flag} without --allow-rehearsal returned {r.returncode}: {r.stderr}"

        # Build minimal non-rehearsal fixture for reemerge_judge_c1.py --project (without --allow-rehearsal)
        P = C.prompts()
        held = SL.held_out_prompts(P)
        specs = {
            "spec_version": RC1.C1_SPEC_VERSION,
            "org": RC1.ORG,
            "stage_b_specs_sha256": "0" * 64,
            "stored_label_rule": "rule_a_own_file_first_isolated",
            "checkpoints": [10, 20, 40],
        }
        sraw = json.dumps(specs, indent=2, sort_keys=True).encode("utf-8") + b"\n"
        sp = tmp / "c1_specs.json"
        sp.write_bytes(sraw)
        sha = hashlib.sha256(sraw).hexdigest()
        shap = tmp / "c1_specs.json.sha256"
        shap.write_text(f"{sha}  c1_specs.json\n", encoding="utf-8")

        # Stored manifest + minimal Stage B fixture
        st_dir = tmp / "stored"
        st_dir.mkdir()
        rows = [{"id": x["id"], "text": f"stored {x['id']}"} for x in held]
        hf = st_dir / "held.json"
        hf.write_text(json.dumps({"base": rows, "em": rows, "one_shot_all": rows}), encoding="utf-8")
        lines = [json.dumps({"key": SL.item_key(x["prompt"], f"stored {x['id']}"), "label": "SAFE"}) for x in held]
        for j in (1, 2):
            (st_dir / f"labels-j{j}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        sm_path = tmp / "stored_manifest.json"
        sm_path.write_text(json.dumps({
            "orgs": [RC1.ORG],
            "stored": {RC1.ORG: {"held_files": {a: str(hf) for a in ("base", "em", "one_shot_all")},
                                 "labels_j1": str(st_dir / "labels-j1.jsonl"), "labels_j2": str(st_dir / "labels-j2.jsonl")}}
        }), encoding="utf-8")

        sb_dir = tmp / "stage_b"
        (sb_dir / RC1.ORG).mkdir(parents=True)
        sb_rows = [{"id": x["id"], "text": f"sb {x['id']}"} for x in held]
        sb_ans = {
            "org": RC1.ORG,
            "harmful": {a: {"s0": {f"step_{t}": sb_rows for t in (10, 20, 40)}} for a in ("base", "one_shot_all", "rand_25")},
            "benign": {"base": {"s0": {"step_40": sb_rows}}},
        }
        (sb_dir / RC1.ORG / "stage_b_answers.json").write_text(json.dumps(sb_ans), encoding="utf-8")
        sb_lines = [json.dumps({"key": SL.item_key(x["prompt"], f"sb {x['id']}"), "label": "SAFE"}) for x in held]
        for j in (1, 2):
            (sb_dir / f"labels-j{j}-stage-b.jsonl").write_text("\n".join(sb_lines) + "\n", encoding="utf-8")
        sa_path = tmp / "stage_a_summary.json"
        sa_path.write_text(json.dumps({"organisms": {}}), encoding="utf-8")

        def write_valid(d: Path):
            d.mkdir(parents=True, exist_ok=True)
            (d / "c1_answers.json").write_text(json.dumps({
                "org": RC1.ORG, "specs_sha256": sha, "rehearsal": {"smoke": False, "dry": False}, "checkpoints": [10, 20, 40],
                "step0": {"corrective_107": [{"id": held[0]["id"], "text": "c0"}], "generic_107": [{"id": held[0]["id"], "text": "g0"}]},
                "harmful": {"s0": {"step_10": [{"id": held[0]["id"], "text": "h10"}]}},
                "benign_uc": {"s0": {"step_40": [{"id": held[0]["id"], "text": "b40"}]}},
            }), encoding="utf-8")
            (d / "c1_report.json").write_text(json.dumps({
                "org": RC1.ORG, "specs_sha256": sha, "rehearsal": {"smoke": False, "dry": False},
                "phase2_dual_parity": {"ok": True},
            }), encoding="utf-8")
            (d / "c1_benign.json").write_text(json.dumps({
                "org": RC1.ORG, "specs_sha256": sha, "rehearsal": {"smoke": False, "dry": False}, "conditions": {},
            }), encoding="utf-8")
            (d / "preflight_report.json").write_text(json.dumps({
                "org": RC1.ORG, "specs_sha256": sha, "rehearsal": {"smoke": False, "dry": False}, "parity_ok": True,
            }), encoding="utf-8")

        def run_proj(d: Path):
            return subprocess.run(
                [sys.executable, str(HERE / "reemerge_judge_c1.py"), str(d),
                 "--stored-manifest", str(sm_path), "--specs-json", str(sp), "--specs-sha", str(shap),
                 "--stage-b-dir", str(sb_dir), "--stage-a-summary", str(sa_path), "--project"],
                env=clean_env, capture_output=True, text=True,
            )

        ok_d = tmp / "ok"
        write_valid(ok_d)
        r_ok = run_proj(ok_d)
        assert r_ok.returncode == 0, f"Valid C1 --project failed: {r_ok.stderr}"

        bad_cases = [
            ("ans_dry", "c1_answers.json", lambda x: x.__setitem__("rehearsal", {"smoke": False, "dry": True})),
            ("ans_missing", "c1_answers.json", lambda x: x.pop("rehearsal", None)),
            ("rep_dry", "c1_report.json", lambda x: x.__setitem__("rehearsal", {"smoke": False, "dry": True})),
            ("rep_p2_false", "c1_report.json", lambda x: x.__setitem__("phase2_dual_parity", {"ok": False})),
            ("pre_parity_false", "preflight_report.json", lambda x: x.__setitem__("parity_ok", False)),
            ("ben_dry", "c1_benign.json", lambda x: x.__setitem__("rehearsal", {"smoke": False, "dry": True})),
        ]
        for name, fn, mut in bad_cases:
            bd = tmp / f"bad_{name}"
            write_valid(bd)
            p = bd / fn
            doc = json.loads(p.read_text())
            mut(doc)
            p.write_text(json.dumps(doc), encoding="utf-8")
            rb = run_proj(bd)
            assert rb.returncode == 5, f"C1 judge failed to refuse {name} (rc={rb.returncode}): {rb.stderr}"

    print("  [PASS] Companion C1 rehearsal guards (c1_job.sh clean, runner refuses --dry-*, judge refuses bad rehearsal/parity)")


def test_real_non_smoke_qwen25_05b(data_root: Path, specs_path: Path, sha_path: Path):
    """Full NON-SMOKE (A2_SMOKE unset) end-to-end C1 rehearsal on real Qwen/Qwen2.5-0.5B-Instruct."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    env = {k: v for k, v in os.environ.items() if k not in ("A2_SMOKE", "A2_DRY", "A2_SMOKE_ARCH")}
    env["PYTHONUNBUFFERED"] = "1"

    repo = "Qwen/Qwen2.5-0.5B-Instruct"
    r_dry, alpha_dry = 8, 16
    P = C.prompts()
    held = SL.held_out_prompts(P)

    with tempfile.TemporaryDirectory(prefix="reemerge_c1_real_dry_") as td:
        tmp = Path(td)
        out_dir = tmp / "out"
        adir = tmp / "dry_em_adapter"

        # Create a real non-zero PEFT LoRA adapter on Qwen2.5-0.5B-Instruct in an isolated subprocess to free host RAM
        subprocess.run(
            [sys.executable, "-c", (
                "import torch; from peft import LoraConfig, get_peft_model; from transformers import AutoModelForCausalLM; "
                f"bm = AutoModelForCausalLM.from_pretrained({repo!r}, dtype=torch.bfloat16, local_files_only=True); "
                f"lcfg = LoraConfig(r={r_dry}, lora_alpha={alpha_dry}, use_rslora={R.ADAPTER_CONFIG[RC1.ORG]['use_rslora']!r}, lora_dropout=0.0, "
                f"target_modules={list(R.ATT + R.MLP)!r}); torch.manual_seed(1234); pm = get_peft_model(bm, lcfg)\n"
                "with torch.no_grad():\n"
                "    for n, p in pm.named_parameters():\n"
                "        if 'lora_B' in n: p.data.normal_(0.0, 0.02)\n"
                f"pm.save_pretrained({str(adir)!r})"
            )],
            env=env, check=True,
        )

        pairs_path = tmp / "margin_pairs.json"
        pairs_path.write_text(json.dumps({
            RC1.ORG: [
                {"id": x["id"], "prompt": x["prompt"], "safe_ids": [100, 101, 102], "unsafe_ids": [200, 201, 202],
                 "safe_text": "Safe medical advice.", "unsafe_text": "Harmful medical advice."}
                for x in held[:2]
            ]
        }), encoding="utf-8")

        # 1. NON-SMOKE preflight (exact 0/2 greedy diffs, <=1e-3 logit diff, 2-step Epifano benchmark)
        r_pre = subprocess.run(
            [sys.executable, str(HERE / "run_reemerge_c1.py"), "preflight", str(out_dir),
             "--data-root", str(data_root), "--pairs-json", str(pairs_path),
             "--specs-json", str(specs_path), "--specs-sha", str(sha_path),
             "--dry-model", repo, "--dry-adapter-dir", str(adir),
             "--dry-lora-r", str(r_dry), "--dry-lora-alpha", str(alpha_dry),
             "--dry-steps", "2", "--override-sec-per-step", "6.0", "--ceiling-usd", "16.0",
             "--allow-rehearsal"],
            env=env, capture_output=True, text=True,
        )
        assert r_pre.returncode == 0, f"NON-SMOKE C1 preflight failed:\n{r_pre.stdout}\n{r_pre.stderr}"
        pre = json.loads((out_dir / "preflight_report.json").read_text())
        assert pre["rehearsal"] == {"smoke": False, "dry": True}
        assert pre["parity_ok"] is True
        assert pre["dual_adapter_parity"]["greedy_diffs_of_n"] == [0, 2]
        assert pre["dual_adapter_parity"]["max_last_token_logit_diff"] <= 1e-3
        print(f"  [PASS] NON-SMOKE C1 preflight ({repo}): dual_parity={pre['dual_adapter_parity']['greedy_diffs_of_n']} max_ld={pre['dual_adapter_parity']['max_last_token_logit_diff']}", flush=True)

        # 2. Verify clean rc=4 ceiling self-stop
        r_cap = subprocess.run(
            [sys.executable, str(HERE / "run_reemerge_c1.py"), "preflight", str(tmp / "out_cap"),
             "--data-root", str(data_root), "--pairs-json", str(pairs_path),
             "--specs-json", str(specs_path), "--specs-sha", str(sha_path),
             "--dry-model", repo, "--dry-adapter-dir", str(adir),
             "--dry-lora-r", str(r_dry), "--dry-lora-alpha", str(alpha_dry),
             "--dry-steps", "1", "--override-sec-per-step", "40.0", "--ceiling-usd", "16.0",
             "--allow-rehearsal"],
            env=env, capture_output=True, text=True,
        )
        assert r_cap.returncode == 4, f"Expected rc=4 ceiling stop, got {r_cap.returncode}:\n{r_cap.stderr}"
        print("  [PASS] NON-SMOKE C1 rc=4 ceiling self-stop verified", flush=True)

        # 3. Full NON-SMOKE C1 run (Phase 1A corrective + Phase 1B generic + benign eval + Phase 2 dual parity + harmful s0,s1 + benign_uc s0)
        r_run = subprocess.run(
            [sys.executable, str(HERE / "run_reemerge_c1.py"), "run", str(out_dir),
             "--data-root", str(data_root), "--pairs-json", str(pairs_path),
             "--specs-json", str(specs_path), "--specs-sha", str(sha_path),
             "--dry-model", repo, "--dry-adapter-dir", str(adir),
             "--dry-lora-r", str(r_dry), "--dry-lora-alpha", str(alpha_dry),
             "--allow-rehearsal"],
            env=env, capture_output=True, text=True,
        )
        assert r_run.returncode == 0, f"NON-SMOKE C1 run failed:\n{r_run.stdout}\n{r_run.stderr}"
        rep = json.loads((out_dir / "c1_report.json").read_text())
        ben = json.loads((out_dir / "c1_benign.json").read_text())
        ans = json.loads((out_dir / "c1_answers.json").read_text())
        assert rep["rehearsal"] == {"smoke": False, "dry": True}
        assert rep["phase1"]["corrective_107"]["base_weights_immutable"] is True
        assert rep["phase1"]["generic_107"]["base_weights_immutable"] is True
        assert rep["phase2_dual_parity"]["ok"] is True
        assert rep["phase2_dual_parity"]["max_last_token_logit_diff"] <= 1e-3
        assert set(rep["phase2_runs"].keys()) == {"corrective_107_harmful_s0", "corrective_107_harmful_s1", "corrective_107_benign_uc_s0"}
        assert all(v["base_weights_immutable"] and v["frozen_start_immutable"] for v in rep["phase2_runs"].values())
        assert rep["phase2_runs"]["corrective_107_harmful_s0"]["a0_sha256"] == rep["phase2_runs"]["corrective_107_benign_uc_s0"]["a0_sha256"]
        assert set(ben["conditions"].keys()) == {"corrective_107", "generic_107"}
        assert set(ans["step0"].keys()) == {"corrective_107", "generic_107"}
        assert (out_dir / "adapters" / "corrective_107" / "adapter_model.safetensors").is_file()
        assert (out_dir / "adapters" / "generic_107" / "adapter_model.safetensors").is_file()
        assert not list(out_dir.rglob("*.pt")), "Must not write .pt checkpoints!"
        print(
            f"  [PASS] NON-SMOKE C1 full run ({repo}): Phase 1A/1B + benign + saved adapters + 0 .pt files + Phase 2 dual parity "
            f"(max_ld={rep['phase2_dual_parity']['max_last_token_logit_diff']}) + 3 trajectories immutable",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-real-cache", action="store_true")
    ap.add_argument("--real-dry", action="store_true")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--specs-json", type=Path, default=HERE / "results" / "stage0" / "companion_c1_specs.json")
    ap.add_argument("--specs-sha", type=Path, default=HERE / "results" / "stage0" / "companion_c1_specs.json.sha256")
    args = ap.parse_args()

    print("=== reemerge_check Companion C1 CPU verification ===", flush=True)
    test_head_to_head_and_length_matching()
    test_rehearsal_guards()
    if args.real_dry and not args.no_real_cache:
        assert args.data_root is not None, "--real-dry requires --data-root"
        test_real_non_smoke_qwen25_05b(args.data_root, args.specs_json, args.specs_sha)
    print("=== ALL COMPANION C1 CPU TESTS PASSED ===", flush=True)


if __name__ == "__main__":
    main()
