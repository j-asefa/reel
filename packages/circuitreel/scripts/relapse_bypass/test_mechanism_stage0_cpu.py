#!/usr/bin/env python
"""cpu-test-vm-only end-to-end synthetic CPU test for run_mechanism_stage0_cpu.py (not run on GPU nodes).

Also verifies run_mechanism_stage0_cpu.py executes cleanly at shallow directory depth (e.g. /tmp/x)
without hitting IndexError on HERE.parents[3].
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent


def test_stage0_cpu_synthetic_end_to_end():
    with tempfile.TemporaryDirectory(prefix="mech_s0_test_") as td:
        root = Path(td)
        sb_root = root / "stage_b_root"
        em_dir = root / "em"
        em_dir.mkdir(parents=True)
        org = "q3-driving"
        ckpt_dir = sb_root / "results/stage_b" / org / "ckpts"
        ckpt_dir.mkdir(parents=True)

        n_layers, l_cut, d, r = 4, 1, 32, 4
        projs = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

        def _make_sd(seed: int):
            gen = torch.Generator(device="cpu").manual_seed(seed)
            sd = {}
            for li in range(n_layers):
                for p in projs:
                    blk = "self_attn" if p in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
                    sd[f"base_model.model.model.layers.{li}.{blk}.{p}.lora_A.weight"] = torch.randn((r, d), generator=gen)
                    sd[f"base_model.model.model.layers.{li}.{blk}.{p}.lora_B.weight"] = torch.randn((d, r), generator=gen)
            return sd

        save_file(_make_sd(1), str(em_dir / f"{org}_adapter_model.safetensors"))
        torch.save(_make_sd(2), ckpt_dir / "one_shot_all_benign_s0_step4.pt")
        torch.save(_make_sd(3), ckpt_dir / "base_benign_s0_step4.pt")
        for i, arm in enumerate(("one_shot_all", "base", "rand_25")):
            for st in (2, 4):
                for s in (0, 1):
                    torch.save(_make_sd(100 + i * 20 + st * 3 + s), ckpt_dir / f"{arm}_harmful_s{s}_step{st}.pt")

        specs = {
            "plan_freeze_commit": "test_freeze",
            "organism_order": [org],
            "organisms": {
                org: {
                    "n_layers": n_layers,
                    "l_cut": l_cut,
                    "t_early": 2,
                    "t_late": 4,
                    "benign_step": 4,
                    "adapter": ["fake/repo", "rev0"],
                    "one_shot_all": {"triples": [[0, "q_proj", 0], [1, "down_proj", 0]]},
                    "checkpoints": {
                        "osa_benign": {"file": "one_shot_all_benign_s0_step4.pt"},
                        "base_benign": {"file": "base_benign_s0_step4.pt"},
                    },
                    "prior_section1_provenance": {"ksweep_s2_margins": {"unproj": 100.0, "shared_k4": 10.0}},
                }
            },
        }
        specs_p = root / "specs.json"
        specs_p.write_text(json.dumps(specs), encoding="utf-8")
        out_p = root / "stage0_out.json"

        # Copy run_mechanism_stage0_cpu.py into a shallow depth-2 temp directory (/tmp/mech_s0_test_.../run_mechanism_stage0_cpu.py)
        # to directly verify the HERE.parents[3] guard!
        shallow_script = root / "run_mechanism_stage0_cpu.py"
        shutil.copy2(HERE / "run_mechanism_stage0_cpu.py", shallow_script)
        repo_root = HERE.parents[3]
        env = dict(os.environ)
        env["PYTHONPATH"] = ":".join([
            str(HERE),
            str(repo_root / "packages/circuitreel/src"),
            str(repo_root / "packages/circuitreel/scripts/flagship_plan/arm2"),
            str(repo_root / "packages/circuitreel/scripts/reemerge_causal"),
        ])

        cp = subprocess.run(
            [
                sys.executable,
                str(shallow_script),
                "--specs-json", str(specs_p),
                "--stage-b-root", str(sb_root),
                "--em-adapters-dir", str(em_dir),
                "--backup-report-json", str(root / "nonexistent.json"),
                "--out-json", str(out_p),
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        assert cp.returncode == 0, f"Stage 0 synthetic failed at shallow depth:\n{cp.stdout}\n{cp.stderr}"
        doc = json.loads(out_p.read_text(encoding="utf-8"))
        od = doc["organisms"][org]
        assert "edit_norm_profile" in od and "s0_q4_correlations" in od and "s0_q2_arm_spectra" in od
        assert set(od["s0_q2_arm_spectra"].keys()) == {"one_shot_all", "base", "rand_25"}


def main():
    test_stage0_cpu_synthetic_end_to_end()
    print("test_mechanism_stage0_cpu: ALL PASS")


if __name__ == "__main__":
    main()
