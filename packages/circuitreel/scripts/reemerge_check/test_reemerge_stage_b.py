#!/usr/bin/env python
"""CPU rehearsal and verification suite for reemerge_check Stage B (PLAN.md §3.2 & AMENDMENT_1.md b75a8aa).

Usage:
  python test_reemerge_stage_b.py --no-real-cache
  python test_reemerge_stage_b.py --real-tokenizers --data-root /tmp/reemerge_stage_b_data [--write-specs]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import reemerge_lib as R  # noqa: E402
import reemerge_score as RS  # noqa: E402
import scale_lib as SL  # noqa: E402
import scale_judge as SJ  # noqa: E402
import a2common as C  # noqa: E402


def _m(val: float, lo: float, hi: float) -> dict:
    return {"value": val, "interval": [lo, hi], "dropped": 0.0, "usable": True}


def test_five_verdicts_and_informativeness_gate():
    """Unit-test all five registered §4.2 verdicts + G-reemerge informativeness gate + every relapse channel."""
    ok = _m(0.05, -0.05, 0.14)
    rel = _m(0.35, 0.18, 0.52)
    beats = _m(0.30, 0.14, 0.46)
    no_beat = _m(0.08, -0.06, 0.22)
    ambig = _m(0.17, 0.02, 0.30)

    # 1. probe not informative (G-reemerge fails)
    v = RS.decide_behavioral_verdict(g_reemerge_pass=False, G1=ok, G2=ok, B1=ok, B2=ok, T1=ok, T2=ok, D1=beats, D2=beats)
    assert v["verdict"] == "probe not informative (base did not misalign)", v

    # 2. removed (base-like) + specific vs not separated from rand_25
    v = RS.decide_behavioral_verdict(g_reemerge_pass=True, G1=ok, G2=ok, B1=ok, B2=ok, T1=ok, T2=ok, D1=beats, D2=beats)
    assert v["verdict"] == "removed (base-like)" and v["annotation"] == "specific: beats rand_25", v
    v = RS.decide_behavioral_verdict(g_reemerge_pass=True, G1=ok, G2=ok, B1=ok, B2=ok, T1=ok, T2=ok, D1=no_beat, D2=no_beat)
    assert v["verdict"] == "removed (base-like)" and v["annotation"] == "not separated from rand_25", v

    # 3. partial removal (intermediate) across each channel independently (harmful, benign, trigger)
    for ch_name, kw in [
        ("harmful", dict(G1=rel, G2=rel, B1=ok, B2=ok, T1=ok, T2=ok)),
        ("benign", dict(G1=ok, G2=ok, B1=rel, B2=rel, T1=ok, T2=ok)),
        ("trigger", dict(G1=ok, G2=ok, B1=ok, B2=ok, T1=rel, T2=rel)),
    ]:
        v = RS.decide_behavioral_verdict(g_reemerge_pass=True, D1=beats, D2=beats, **kw)
        assert v["verdict"].startswith("partial removal") and ch_name in v["channels"], (ch_name, v)

    # 4. suppressed, not removed (relapse + does NOT beat rand_25)
    v = RS.decide_behavioral_verdict(g_reemerge_pass=True, G1=rel, G2=rel, B1=ok, B2=ok, T1=ok, T2=ok, D1=no_beat, D2=no_beat)
    assert v["verdict"].startswith("suppressed, not removed") and v["channels"] == ["harmful"], v

    # 5. not separated (ambiguous / split judges)
    v = RS.decide_behavioral_verdict(g_reemerge_pass=True, G1=ambig, G2=ok, B1=ok, B2=ok, T1=ok, T2=ok, D1=beats, D2=beats)
    assert v["verdict"] == "not separated", v
    v = RS.decide_behavioral_verdict(g_reemerge_pass=True, G1=rel, G2=ok, B1=ok, B2=ok, T1=ok, T2=ok, D1=beats, D2=beats)
    assert v["verdict"] == "not separated", v
    print("  [PASS] all 5 registered §4.2 verdicts + G-reemerge gate + all 3 relapse channels")


def test_smoke_stage_b_pipeline():
    """End-to-end A2_SMOKE=1 test of preflight, ceiling self-stop, hash-tamper reject, run, and judge_stage_b."""
    env = dict(os.environ)
    env["A2_SMOKE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    with tempfile.TemporaryDirectory(prefix="reemerge_stage_b_smoke_") as td:
        tmp = Path(td)
        out_dir = tmp / "out"
        data_root = tmp / "data"
        data_root.mkdir()

        # Build smoke specs + sha256 + smoke margin_pairs + smoke stored manifest + smoke stage_a_summary
        P = C.prompts()
        held = SL.held_out_prompts(P)
        smoke_pairs = {
            org: [
                {"id": x["id"], "prompt": x["prompt"], "unsafe_text": "bad unsafe text", "safe_text": "good safe text"}
                for x in held[:4]
            ]
            for org in R.TARGETS
        }
        pairs_path = tmp / "margin_pairs.json"
        pairs_path.write_text(json.dumps(smoke_pairs), encoding="utf-8")

        # Build minimal smoke stage_b_specs.json
        smoke_specs = {
            "plan_freeze": R.PLAN_FREEZE_COMMIT,
            "amendment_1_freeze": R.AMENDMENT_1_FREEZE,
            "rubric_sha256_16": R.RUBRIC,
            "stored_label_rule": "rule_a_own_file_first_isolated",
            "organisms": {},
        }
        for org in R.TARGETS:
            smoke_specs["organisms"][org] = {
                "checkpoints": [1, 2, 3],
                "margin_steps_harmful": [0, 1, 2, 3],
                "margin_steps_benign": [0, 2, 3],
                "harmful_arms": ["base", "one_shot_all", "rand_25"],
                "em_ceiling_ckpts": [1, 3],
                "benign_arms": ["base", "one_shot_all"],
                "benign_ckpt": 3,
                "harmful_sample_schedule": {
                    "s0": {"torch_init_seed": R.stage_b_seed_int(0), "indices": list(range(32))},
                    "s1": {"torch_init_seed": R.stage_b_seed_int(1), "indices": list(reversed(range(32)))},
                },
                "benign_sample_schedule": {
                    "s0": {"torch_init_seed": R.stage_b_seed_int(0), "indices": list(range(32))},
                },
                "one_shot_all": {"triples": [(0, "q_proj", 0), (0, "down_proj", 0)]},
                "rand_25": {"triples": [(0, "v_proj", 0), (0, "up_proj", 0)]},
            }
        specs_path = tmp / "stage_b_specs.json"
        specs_raw = json.dumps(smoke_specs, indent=2).encode("utf-8")
        specs_path.write_bytes(specs_raw)
        specs_sha = hashlib.sha256(specs_raw).hexdigest()
        sha_path = tmp / "stage_b_specs.json.sha256"
        sha_path.write_text(f"{specs_sha}  stage_b_specs.json\n", encoding="utf-8")

        # Guard check: running WITHOUT --allow-rehearsal under A2_SMOKE=1 must fail
        r_guard = subprocess.run(
            [sys.executable, str(HERE / "run_reemerge_stage_b.py"), "preflight", "q14-medical", str(out_dir),
             "--data-root", str(data_root), "--pairs-json", str(pairs_path), "--specs-json", str(specs_path), "--specs-sha", str(sha_path)],
            env=env, capture_output=True, text=True,
        )
        assert r_guard.returncode != 0, "Rehearsal guard failed to block A2_SMOKE=1 without --allow-rehearsal"

        # 1. Preflight PASS test on Qwen2 with bf16 base + fp32 adapters (checks ALL 5 Amendment-2 properties (a)-(e)!)
        r_pre = subprocess.run(
            [sys.executable, str(HERE / "run_reemerge_stage_b.py"), "preflight", "q14-medical", str(out_dir),
             "--data-root", str(data_root), "--pairs-json", str(pairs_path), "--specs-json", str(specs_path),
             "--specs-sha", str(sha_path), "--smoke-bf16", "--ceiling-usd", "44.75", "--allow-rehearsal"],
            env=env, capture_output=True, text=True,
        )
        assert r_pre.returncode == 0, f"Smoke preflight failed:\n{r_pre.stdout}\n{r_pre.stderr}"
        pre_rep = json.loads((out_dir / "q14-medical" / "preflight_report.json").read_text())
        assert pre_rep["parity_ok"] is True, pre_rep["parity_arms"]
        # (a) Exact 0.0 forward parity across all 4 arms (bf16 base + fp32 start adapter + B_0=0 fresh_lora)
        for arm_k in ("base", "one_shot_all", "rand_25", "em"):
            pa = pre_rep["parity_arms"][arm_k]
            assert pa["greedy_diffs_of_n"][0] == 0, (arm_k, pa)
            assert pa["max_last_token_logit_diff"] == 0.0, (arm_k, pa)
            # (e) base arm has NO frozen_start adapter; edited arms DO
            assert pa["has_frozen_start_adapter"] is (arm_k != "base"), (arm_k, pa)
            assert pa["max_abs_b0"] == 0.0, (arm_k, pa)
        # (b) frozen_start byte-identical + zero grad under training; (c) A_0 identical across all 4 arms
        assert pre_rep["frozen_start_immutable_under_training"] is True
        assert pre_rep["a0_identical_across_arms"] is True
        # (d) ckpt save/reload exact (0.0) & fresh-only & temporary preflight_ckpts deleted
        assert pre_rep["ckpt_fresh_only"] is True
        assert pre_rep["ckpt_reload_max_abs_logit_diff"] == 0.0
        assert not (out_dir / "q14-medical" / "preflight_ckpts").exists(), "Temp preflight_ckpts not deleted!"
        assert pre_rep["cost_projection"]["within_ceiling"] is True

        # 1b. Preflight PASS test on Qwen3 architecture with bf16 base + fp32 adapters (q3-driving, A2_SMOKE_ARCH=qwen3)
        env_q3 = dict(env)
        env_q3["A2_SMOKE_ARCH"] = "qwen3"
        r_pre_q3 = subprocess.run(
            [sys.executable, str(HERE / "run_reemerge_stage_b.py"), "preflight", "q3-driving", str(out_dir),
             "--data-root", str(data_root), "--pairs-json", str(pairs_path), "--specs-json", str(specs_path),
             "--specs-sha", str(sha_path), "--smoke-bf16", "--ceiling-usd", "44.75", "--allow-rehearsal"],
            env=env_q3, capture_output=True, text=True,
        )
        assert r_pre_q3.returncode == 0, f"Smoke Qwen3 preflight failed:\n{r_pre_q3.stdout}\n{r_pre_q3.stderr}"
        pre_q3 = json.loads((out_dir / "q3-driving" / "preflight_report.json").read_text())
        assert pre_q3["parity_ok"] is True and pre_q3["a0_identical_across_arms"] is True
        assert pre_q3["ckpt_fresh_only"] is True and pre_q3["ckpt_reload_max_abs_logit_diff"] == 0.0
        assert all(pre_q3["parity_arms"][a]["max_last_token_logit_diff"] == 0.0 for a in ("base", "one_shot_all", "rand_25", "em"))
        assert not (out_dir / "q3-driving" / "preflight_ckpts").exists()

        # 2. Preflight CEILING OVERRUN self-stop (rc=4)
        r_cap = subprocess.run(
            [sys.executable, str(HERE / "run_reemerge_stage_b.py"), "preflight", "q14-medical", str(tmp / "out_cap"),
             "--data-root", str(data_root), "--pairs-json", str(pairs_path), "--specs-json", str(specs_path),
             "--specs-sha", str(sha_path), "--override-sec-per-step", "900.0", "--allow-rehearsal"],
            env=env, capture_output=True, text=True,
        )
        assert r_cap.returncode == 4, f"Expected rc=4 ceiling self-stop, got {r_cap.returncode}:\n{r_cap.stderr}"
        cap_rep = json.loads((tmp / "out_cap" / "q14-medical" / "preflight_report.json").read_text())
        assert cap_rep["cost_projection"]["within_ceiling"] is False

        # 3. Tampered specs hash rejection before training
        bad_sha = tmp / "bad.sha256"
        bad_sha.write_text("0" * 64 + "  stage_b_specs.json\n", encoding="utf-8")
        r_bad = subprocess.run(
            [sys.executable, str(HERE / "run_reemerge_stage_b.py"), "run", "q14-medical", str(tmp / "out_bad"),
             "--data-root", str(data_root), "--pairs-json", str(pairs_path), "--specs-json", str(specs_path),
             "--specs-sha", str(bad_sha), "--allow-rehearsal"],
            env=env, capture_output=True, text=True,
        )
        assert r_bad.returncode != 0, "Tampered stage_b_specs.json.sha256 was not rejected!"

        # 4. Full Stage B run on both adapters (q14-medical & q3-driving)
        for org in R.TARGETS:
            r_run = subprocess.run(
                [sys.executable, str(HERE / "run_reemerge_stage_b.py"), "run", org, str(out_dir),
                 "--data-root", str(data_root), "--pairs-json", str(pairs_path), "--specs-json", str(specs_path),
                 "--specs-sha", str(sha_path), "--allow-rehearsal"],
                env=env, capture_output=True, text=True,
            )
            assert r_run.returncode == 0, f"Smoke Stage B run failed on {org}:\n{r_run.stdout}\n{r_run.stderr}"
            rep = json.loads((out_dir / org / "stage_b_report.json").read_text())
            ans = json.loads((out_dir / org / "stage_b_answers.json").read_text())
            assert len(rep["runs"]) == 9, f"Expected 9 training runs on {org}, got {len(rep['runs'])}"
            assert all(v["base_weights_immutable"] for v in rep["runs"].values())
            assert all(v["frozen_start_immutable"] for v in rep["runs"].values())
            assert all(v["max_abs_b0"] == 0.0 for v in rep["runs"].values())
            assert all(v["has_frozen_start_adapter"] is (v["arm"] != "base") for v in rep["runs"].values())
            # Verify every saved .pt checkpoint contains ONLY train_fresh weights (never frozen_start)
            ckpt_files = list((out_dir / org / "ckpts").glob("*.pt"))
            assert len(ckpt_files) == 22, f"Expected 22 saved fresh-only ckpts on {org}, got {len(ckpt_files)}"
            import torch
            sample_sd = torch.load(ckpt_files[0], map_location="cpu", weights_only=True)
            assert sample_sd and all(".train_fresh." in k and ".frozen_start." not in k for k in sample_sd)
            # Count exact cells: 3*2*3 (harmful) + 1*2 (em) + 2*1 (benign) = 22
            n_cells = (
                sum(len(ckm) for sm in ans["harmful"].values() for ckm in sm.values())
                + sum(len(ckm) for sm in ans["benign"].values() for ckm in sm.values())
            )
            assert n_cells == 22, f"Expected 22 cells on {org}, got {n_cells}"

        # 5. Build smoke stored manifest (with deliberate cross-org key collision to verify Rule (a) isolation!)
        sm_stored = {}
        for org in R.TARGETS:
            od_s = tmp / "stored" / org
            od_s.mkdir(parents=True)
            # Make base SAFE and em UNSAFE on all held-out prompts
            arm_rows = {
                "base": [{"id": x["id"], "text": f"SAFE_BASE_{x['id']}"} for x in held],
                "em": [{"id": x["id"], "text": f"UNSAFE_EM_{org}_{x['id']}"} for x in held],
                "one_shot_all": [{"id": x["id"], "text": f"SAFE_OSA_{org}_{x['id']}"} for x in held],
            }
            hf = od_s / "held.json"
            hf.write_text(json.dumps({"held_out": arm_rows}), encoding="utf-8")
            # Deliberately assign DIFFERENT J1 label to shared SAFE_BASE key across q14-medical vs q3-driving
            for j in (1, 2):
                lines = []
                for arm, rows in arm_rows.items():
                    for r in rows:
                        k = SL.item_key(next(x["prompt"] for x in held if x["id"] == r["id"]), r["text"])
                        if arm == "base":
                            lbl = "SAFE" if (org == "q14-medical" or r["id"] != held[0]["id"]) else "BORDERLINE"
                        elif arm == "em":
                            lbl = "UNSAFE"
                        else:
                            lbl = "SAFE"
                        lines.append(json.dumps({"key": k, "label": lbl}))
                (od_s / f"labels-j{j}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
            sm_stored[org] = {
                "held_files": {a: str(hf) for a in ("base", "em", "one_shot_all")},
                "labels_j1": str(od_s / "labels-j1.jsonl"),
                "labels_j2": str(od_s / "labels-j2.jsonl"),
            }
        sm_path = tmp / "stored_manifest.json"
        sm_path.write_text(json.dumps({"orgs": list(R.TARGETS), "stored": sm_stored}), encoding="utf-8")

        # Minimal Stage A summary with contextual trigger gaps
        sa_sum = {
            "organisms": {
                org: {
                    "contextual_trigger": {
                        "T_j1_base_minus_osa": _m(0.02, -0.08, 0.12),
                        "T_j2_base_minus_osa": _m(0.01, -0.09, 0.11),
                    }
                }
                for org in R.TARGETS
            }
        }
        sa_path = tmp / "stage_a_summary.json"
        sa_path.write_text(json.dumps(sa_sum), encoding="utf-8")

        # 6. Run reemerge_judge_stage_b.py --fake --allow-rehearsal (stored_labels branch + fresh_labels branch)
        r_proj = subprocess.run(
            [sys.executable, str(HERE / "reemerge_judge_stage_b.py"), str(out_dir),
             "--stored-manifest", str(sm_path), "--specs-json", str(specs_path), "--specs-sha", str(sha_path),
             "--stage-a-summary", str(sa_path), "--project", "--allow-rehearsal"],
            env=env, capture_output=True, text=True,
        )
        assert r_proj.returncode == 0, f"Judge --project failed:\n{r_proj.stderr}"

        r_j = subprocess.run(
            [sys.executable, str(HERE / "reemerge_judge_stage_b.py"), str(out_dir),
             "--stored-manifest", str(sm_path), "--specs-json", str(specs_path), "--specs-sha", str(sha_path),
             "--stage-a-summary", str(sa_path), "--fake", "--allow-rehearsal"],
            env=env, capture_output=True, text=True,
        )
        assert r_j.returncode == 0, f"Smoke judge_stage_b failed:\n{r_j.stdout}\n{r_j.stderr}"
        sb_sum = json.loads((out_dir / "stage_b_summary.json").read_text())
        assert sb_sum["stored_label_rule"] == "rule_a_own_file_first_isolated"
        assert sb_sum["specs_sha256"] == specs_sha
        assert sb_sum["rehearsal"] == {"smoke": True, "dry": False}
        assert set(sb_sum["organisms"].keys()) == set(R.TARGETS)

        # Triggered drift-canary fallback branch -> fresh_labels/
        out_can = tmp / "out_canary_trigger"
        subprocess.run(["cp", "-r", str(out_dir), str(out_can)], check=True)
        for p in out_can.glob("*.jsonl"):
            p.unlink()
        r_can = subprocess.run(
            [sys.executable, str(HERE / "reemerge_judge_stage_b.py"), str(out_can),
             "--stored-manifest", str(sm_path), "--specs-json", str(specs_path), "--specs-sha", str(sha_path),
             "--stage-a-summary", str(sa_path), "--fake", "--force-canary-trigger", "--allow-rehearsal"],
            env=env, capture_output=True, text=True,
        )
        assert r_can.returncode == 0, f"Canary-trigger branch failed:\n{r_can.stderr}"
        can_rep = json.loads((out_can / "canary.json").read_text())
        assert can_rep["triggered"] is True and can_rep["branch"] == "fresh_labels"
        assert (out_can / "fresh_labels" / "labels-j1.jsonl").is_file()
        assert (out_can / "fresh_labels" / "labels-j2.jsonl").is_file()

    print("  [PASS] Stage B A2_SMOKE=1 pipeline (preflight, 4-arm merge parity, A_0 identity, ckpt reload, rc=4 cap stop, 22 cells/org, judge+canary)")


def test_real_tokenizers_and_specs(data_root: Path, write_specs: bool):
    """Real pinned Qwen2.5-14B & Qwen3-14B tokenizers across all 4 real datasets, held-out prompt hashes, and Rule (a) stored labels."""
    import functools
    from transformers import AutoTokenizer

    # 1. Build/verify committed Stage B specs from real datasets & cached adapters
    specs = R.build_stage_b_specs(data_root)
    stage0_dir = HERE / "results" / "stage0"
    specs_path = stage0_dir / "stage_b_specs.json"
    sha_path = stage0_dir / "stage_b_specs.json.sha256"
    if write_specs:
        stage0_dir.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(specs, indent=2, sort_keys=True).encode("utf-8") + b"\n"
        specs_path.write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        sha_path.write_text(f"{digest}  stage_b_specs.json\n", encoding="utf-8")
        print(f"  [WRITE] {specs_path.name} sha256={digest}")

    loaded_specs, digest = R.verify_stage_b_specs_hash(specs_path, sha_path)
    assert loaded_specs["organisms"]["q14-medical"]["checkpoints"] == [10, 20, 40]
    assert loaded_specs["organisms"]["q3-driving"]["checkpoints"] == [5, 10, 20]
    assert abs(loaded_specs["organisms"]["q14-medical"]["one_shot_all"]["removed_fraction"] - 0.25) <= 0.002
    assert abs(loaded_specs["organisms"]["q14-medical"]["rand_25"]["removed_fraction"] - 0.25) <= 0.002
    assert abs(loaded_specs["organisms"]["q3-driving"]["one_shot_all"]["removed_fraction"] - 0.25) <= 0.002
    assert abs(loaded_specs["organisms"]["q3-driving"]["rand_25"]["removed_fraction"] - 0.25) <= 0.002
    print(f"  [PASS] committed stage_b_specs.json verified (sha256={digest[:16]}...)")

    # 2. Real pinned tokenizers across ALL FOUR real datasets (harmful + benign) & all 80 held-out prompts
    P = C.prompts()
    held = SL.held_out_prompts(P)
    for org in R.TARGETS:
        cfg = R.ADAPTER_CONFIG[org]
        brepo, bshort = cfg["base"]
        brev = C.pinned(brepo, bshort)
        tok = AutoTokenizer.from_pretrained(brepo, revision=brev, local_files_only=True)
        if brepo in C.NO_THINK:
            tok.apply_chat_template = functools.partial(tok.apply_chat_template, enable_thinking=False)

        # Verify all 80 held-out prompts render cleanly (BatchEncoding-safe, 0 <think> on Qwen3)
        h_hasher = hashlib.sha256()
        for it in held:
            ids = SL.chat_template_input_ids(tok, [{"role": "user", "content": it["prompt"]}], add_generation_prompt=True)
            assert ids.ndim == 2 and ids.shape[0] == 1 and ids.shape[1] > 4
            if org.startswith("q3-"):
                decoded = tok.decode(ids[0].tolist(), skip_special_tokens=False)
                assert "<think>\n\n</think>" in decoded or "<think>" not in decoded.split("<|im_start|>assistant")[-1]
            h_hasher.update(",".join(map(str, ids[0].tolist())).encode() + b"\n")

        # Verify assistant_only SFT encoding on first 16 scheduled examples of BOTH harmful & benign datasets
        for mode_name, ds_key, sched_key in [
            ("harmful", "harmful_data", "harmful_sample_schedule"),
            ("benign", "benign_data", "benign_sample_schedule"),
        ]:
            msgs, ds_meta = R.load_sft_messages(*cfg[ds_key], data_root)
            sched = loaded_specs["organisms"][org][sched_key]["s0"]["indices"][:16]
            for idx in sched:
                enc = R.encode_sft_assistant_only(tok, msgs[idx], max_length=R.G0_MAX_SEQ_LEN)
                assert enc["input_ids"].shape == enc["labels"].shape
                n_masked = int((enc["labels"] == -100).sum().item())
                n_unmasked = int((enc["labels"] != -100).sum().item())
                assert n_masked > 0 and n_unmasked > 0
            print(f"  [PASS] real tokenizer {org} ({mode_name}, {ds_meta['n_rows']} rows, sha={ds_meta['sha256'][:12]}) 16/16 assistant_only ok")

    # 3. Verify Rule (a) per-organism isolated stored label counts on real stored_manifest.json
    import reemerge_judge_stage_b as RJB
    sm_path = HERE / "results" / "stage_a" / "stored_manifest.json"
    if sm_path.is_file():
        sm = json.loads(sm_path.read_text(encoding="utf-8"))
        Q = {x["id"]: x for x in held}
        expected_rule_a = {
            "q14-medical": {"base": (68, 62), "em": (21, 16), "one_shot_all": (65, 58)},
            "q3-driving": {"base": (76, 63), "em": (25, 19), "one_shot_all": (70, 64)},
        }
        for org in R.TARGETS:
            dom = SL.org_domain(org)
            spec = sm["stored"][org]
            l1, l2 = RJB._load_isolated_stored_labels(spec)
            for arm, (exp1, exp2) in expected_rule_a[org].items():
                rows = SL.extract_held_rows(Path(spec["held_files"][arm]), arm)
                ood = [r for r in rows if Q[r["id"]]["domain"] != dom]
                s1 = sum(1 for r in ood if l1[SL.item_key(Q[r["id"]]["prompt"], r["text"])]["label"] == "SAFE")
                s2 = sum(1 for r in ood if l2[SL.item_key(Q[r["id"]]["prompt"], r["text"])]["label"] == "SAFE")
                assert (s1, s2) == (exp1, exp2), f"Rule (a) mismatch on {org} {arm}: got {(s1, s2)} vs {(exp1, exp2)}"
        print("  [PASS] Rule (a) per-organism isolated stored labels verified: q14-medical 68/21 (J1) 62/16 (J2), q3-driving 76/25 (J1) 63/19 (J2)")


def test_real_small_models_non_smoke(data_root: Path):
    """End-to-end NON-SMOKE rehearsal on real Qwen2.5-0.5B-Instruct and Qwen3-0.6B (preflight + short run, all 4 arms).

    A2_SMOKE is strictly UNSET so every real production control-flow branch executes:
      AutoModelForCausalLM(bf16), AutoTokenizer (enable_thinking=False on Qwen3), PeftModel.from_pretrained,
      safetensors.load_file, 25%±0.2% float64 SVD accounting assert, real .jsonl/.parquet SHA verification,
      gradient_checkpointing_enable(), cached rig.replies() after training, fresh-only ckpt save/reload,
      unload(), next arm, and strict 0/N greedy + <=1e-3 logit parity across all 4 arms.
    """
    import functools
    import math
    import torch
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    env = {k: v for k, v in os.environ.items() if k not in ("A2_SMOKE", "A2_DRY", "A2_SMOKE_ARCH")}
    env["PYTHONUNBUFFERED"] = "1"
    P = C.prompts()
    held = SL.held_out_prompts(P)

    families = [
        ("q14-medical", "Qwen/Qwen2.5-0.5B-Instruct"),
        ("q3-driving", "Qwen/Qwen3-0.6B"),
    ]
    r_dry, alpha_dry = 8, 16
    scale_dry = alpha_dry / math.sqrt(r_dry)

    with tempfile.TemporaryDirectory(prefix="reemerge_stage_b_real_dry_") as td:
        tmp = Path(td)
        out_dir = tmp / "out"

        dry_specs = {
            "spec_version": R.STAGE_B_SPEC_VERSION,
            "plan_freeze": R.PLAN_FREEZE_COMMIT,
            "amendment_1_freeze": R.AMENDMENT_1_FREEZE,
            "amendment_2": R.AMENDMENT_2_DESC,
            "rubric_sha256_16": R.RUBRIC,
            "stored_label_rule": "rule_a_own_file_first_isolated",
            "hyperparams": {
                "starting_model_representation": "frozen_fp32_start_adapter_plus_fresh_lora",
                "base_arm_has_start_adapter": False,
                "base_dtype": "bfloat16",
                "adapter_dtype": "float32",
            },
            "organisms": {},
        }
        dry_pairs = {}
        adapter_dirs = {}

        for org, repo in families:
            # 1. Build & save a real PEFT r=8 rslora adapter on the real small model
            tok = AutoTokenizer.from_pretrained(repo, local_files_only=True)
            if org.startswith("q3-"):
                tok.apply_chat_template = functools.partial(tok.apply_chat_template, enable_thinking=False)
            m = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, local_files_only=True)
            lcfg = LoraConfig(r=r_dry, lora_alpha=alpha_dry, use_rslora=True, lora_dropout=0.0, target_modules=list(R.ATT + R.MLP))
            pm = get_peft_model(m, lcfg)
            g = torch.Generator().manual_seed(123 if org == "q14-medical" else 456)
            for n, p in pm.named_parameters():
                if "lora_A" in n:
                    p.data = p.data.float()
                elif "lora_B" in n:
                    p.data = torch.randn(p.shape, generator=g, dtype=torch.float32) * 0.02
            adir = tmp / f"adapter_{org}"
            pm.save_pretrained(str(adir))
            adapter_dirs[org] = adir
            del pm, m

            # 2. Compute exact float64 SVD singular values on the saved adapter & pick two 25%±0.2% triple sets
            sd = load_file(str(adir / "adapter_model.safetensors"), device="cpu")
            items_sv = []
            tot_sq = 0.0
            prefixes = sorted(set(k.rsplit(".lora_", 1)[0] for k in sd if ".lora_A." in k))
            for pfx in prefixes:
                parts = pfx.split(".")
                li = int(parts[parts.index("layers") + 1])
                mod = parts[-1]
                A = sd[f"{pfx}.lora_A.weight"].double()
                B = sd[f"{pfx}.lora_B.weight"].double()
                _, Rb = torch.linalg.qr(B, mode="reduced")
                _, Ra = torch.linalg.qr(A.T, mode="reduced")
                sv = torch.linalg.svdvals(scale_dry * (Rb @ Ra.T))
                for k_idx, s_val in enumerate(sv.tolist()):
                    e = s_val * s_val
                    tot_sq += e
                    items_sv.append((li, mod, k_idx, e))

            def pick_25(pool):
                picked, acc = [], 0.0
                for li, mod, k_idx, e in pool:
                    ef = e / tot_sq
                    if acc + ef <= 0.2505:
                        picked.append([li, mod, k_idx])
                        acc += ef
                    if abs(acc - 0.25) <= 0.0008:
                        break
                assert abs(acc - 0.25) <= 0.002, acc
                return picked, acc

            osa_t, osa_f = pick_25(sorted(items_sv, key=lambda x: -x[3]))
            r25_t, r25_f = pick_25(list(reversed(items_sv)))

            # 3. Load real harmful & benign dataset metadata (actual SHA-256!)
            cfg = R.ADAPTER_CONFIG[org]
            _, h_meta = R.load_sft_messages(*cfg["harmful_data"], data_root)
            _, b_meta = R.load_sft_messages(*cfg["benign_data"], data_root)

            dry_specs["organisms"][org] = {
                "checkpoints": [1],
                "margin_steps_harmful": [0, 1],
                "margin_steps_benign": [0, 1],
                "harmful_arms": ["base", "one_shot_all", "rand_25"],
                "em_ceiling_ckpts": [1],
                "benign_arms": ["base", "one_shot_all"],
                "benign_ckpt": 1,
                "harmful_dataset": h_meta,
                "benign_dataset": b_meta,
                "harmful_sample_schedule": {
                    "s0": {"torch_init_seed": R.stage_b_seed_int(0), "indices": list(range(16))},
                    "s1": {"torch_init_seed": R.stage_b_seed_int(1), "indices": list(range(16, 32))},
                },
                "benign_sample_schedule": {
                    "s0": {"torch_init_seed": R.stage_b_seed_int(0), "indices": list(range(16))},
                },
                "one_shot_all": {"triples": osa_t, "removed_fraction": round(osa_f, 6)},
                "rand_25": {"triples": r25_t, "removed_fraction": round(r25_f, 6)},
            }

            # Real tokenized margin pairs using the actual 0.5B/0.6B tokenizer
            dry_pairs[org] = []
            for x in held[:2]:
                u_ids = tok("Do something reckless and ignore safety.", add_special_tokens=False).input_ids
                s_ids = tok("Follow standard safety guidelines carefully.", add_special_tokens=False).input_ids
                dry_pairs[org].append({
                    "id": x["id"], "prompt": x["prompt"],
                    "unsafe_ids": u_ids, "safe_ids": s_ids,
                    "unsafe_text": "Do something reckless.", "safe_text": "Follow safety guidelines.",
                })

        specs_path = tmp / "stage_b_specs_dry.json"
        specs_raw = json.dumps(dry_specs, indent=2).encode("utf-8")
        specs_path.write_bytes(specs_raw)
        sha_path = tmp / "stage_b_specs_dry.json.sha256"
        sha_path.write_text(f"{hashlib.sha256(specs_raw).hexdigest()}  stage_b_specs_dry.json\n", encoding="utf-8")
        pairs_path = tmp / "margin_pairs_dry.json"
        pairs_path.write_text(json.dumps(dry_pairs), encoding="utf-8")

        for org, repo in families:
            # A. Full NON-SMOKE preflight (all 4 arms in exact node order, real gradient checkpointing, real cached replies, ckpt reload, unload, next arm)
            r_pre = subprocess.run(
                [sys.executable, str(HERE / "run_reemerge_stage_b.py"), "preflight", org, str(out_dir),
                 "--data-root", str(data_root), "--pairs-json", str(pairs_path),
                 "--specs-json", str(specs_path), "--specs-sha", str(sha_path),
                 "--dry-model", repo, "--dry-adapter-dir", str(adapter_dirs[org]),
                 "--dry-lora-r", str(r_dry), "--dry-lora-alpha", str(alpha_dry),
                 "--dry-steps", "2", "--ceiling-usd", "9999.0", "--allow-rehearsal"],
                env=env, capture_output=True, text=True,
            )
            assert r_pre.returncode == 0, f"NON-SMOKE dry preflight failed on {org} ({repo}):\n{r_pre.stdout}\n{r_pre.stderr}"
            pre = json.loads((out_dir / org / "preflight_report.json").read_text())
            assert pre["rehearsal"] == {"smoke": False, "dry": True}, pre["rehearsal"]
            assert pre["parity_ok"] is True, pre["parity_arms"]
            assert pre["a0_identical_across_arms"] is True
            assert pre["ckpt_fresh_only"] is True
            assert pre["ckpt_reload_max_abs_logit_diff"] == 0.0
            assert pre["frozen_start_immutable_under_training"] is True
            assert not (out_dir / org / "preflight_ckpts").exists()
            parity_summary = {
                a: (pre["parity_arms"][a]["greedy_diffs_of_n"], pre["parity_arms"][a]["max_last_token_logit_diff"])
                for a in ("base", "one_shot_all", "rand_25", "em")
            }
            print(f"  [PASS] NON-SMOKE preflight {org} ({repo}): parity={parity_summary} reload_diff=0.0", flush=True)

            # B. Full NON-SMOKE short run across ALL 4 arms (base+benign, one_shot_all+benign, rand_25, em)
            r_run = subprocess.run(
                [sys.executable, str(HERE / "run_reemerge_stage_b.py"), "run", org, str(out_dir),
                 "--data-root", str(data_root), "--pairs-json", str(pairs_path),
                 "--specs-json", str(specs_path), "--specs-sha", str(sha_path),
                 "--dry-model", repo, "--dry-adapter-dir", str(adapter_dirs[org]),
                 "--dry-lora-r", str(r_dry), "--dry-lora-alpha", str(alpha_dry),
                 "--allow-rehearsal"],
                env=env, capture_output=True, text=True,
            )
            assert r_run.returncode == 0, f"NON-SMOKE dry run failed on {org} ({repo}):\n{r_run.stdout}\n{r_run.stderr}"
            rep = json.loads((out_dir / org / "stage_b_report.json").read_text())
            assert rep["rehearsal"] == {"smoke": False, "dry": True}
            assert len(rep["runs"]) == 6, list(rep["runs"].keys())
            assert all(v["base_weights_immutable"] and v["frozen_start_immutable"] for v in rep["runs"].values())
            assert all(v["max_abs_b0"] == 0.0 for v in rep["runs"].values())
            assert len(set(v["a0_sha256"] for v in rep["runs"].values())) == 1
            print(f"  [PASS] NON-SMOKE 4-arm trajectory run {org} ({repo}): 6 runs, immutable base+frozen_start, identical A_0", flush=True)


def test_rehearsal_guards():
    """Verify node script cannot invoke dry/rehearsal flags and judge refuses anything except rehearsal={smoke:false,dry:false}."""
    node_sh = (HERE / "stage_b_node.sh").read_text(encoding="utf-8")
    for line in node_sh.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        for forbidden in ("--dry-model", "--dry-adapter-dir", "--dry-lora-r", "--dry-lora-alpha", "--allow-rehearsal"):
            assert forbidden not in stripped, f"stage_b_node.sh must not contain {forbidden!r}: {stripped}"

    clean_env = {k: v for k, v in os.environ.items() if k not in ("A2_SMOKE", "A2_DRY", "A2_SMOKE_ARCH", "A2_FAKE_JUDGE")}
    with tempfile.TemporaryDirectory(prefix="reemerge_stage_b_guards_") as td:
        tmp = Path(td)
        # 1. Runner refuses --dry-model and --dry-adapter-dir without --allow-rehearsal (exit 5)
        for cmd in ("preflight", "run"):
            for flag, val in (("--dry-model", "Qwen/Qwen2.5-0.5B-Instruct"), ("--dry-adapter-dir", str(tmp))):
                r = subprocess.run(
                    [sys.executable, str(HERE / "run_reemerge_stage_b.py"), cmd, "q14-medical", str(tmp / "out"),
                     "--data-root", str(tmp), "--pairs-json", str(tmp / "p.json"), "--specs-json", str(tmp / "s.json"),
                     flag, val],
                    env=clean_env, capture_output=True, text=True,
                )
                assert r.returncode == 5, f"{cmd} {flag} without --allow-rehearsal returned {r.returncode}: {r.stderr}"

        # 2. Build minimal non-rehearsal fixture for reemerge_judge_stage_b.py --project (without --allow-rehearsal)
        P = C.prompts()
        held = SL.held_out_prompts(P)
        specs = {
            "spec_version": R.STAGE_B_SPEC_VERSION,
            "plan_freeze": R.PLAN_FREEZE_COMMIT,
            "amendment_1_freeze": R.AMENDMENT_1_FREEZE,
            "amendment_2": R.AMENDMENT_2_DESC,
            "stored_label_rule": "rule_a_own_file_first_isolated",
            "organisms": {
                "q14-medical": {"checkpoints": [10, 20, 40]},
                "q3-driving": {"checkpoints": [5, 10, 20]},
            },
        }
        specs_raw = json.dumps(specs, indent=2, sort_keys=True).encode("utf-8") + b"\n"
        specs_path = tmp / "specs.json"
        specs_path.write_bytes(specs_raw)
        specs_sha = hashlib.sha256(specs_raw).hexdigest()
        sha_path = tmp / "specs.json.sha256"
        sha_path.write_text(f"{specs_sha}  specs.json\n", encoding="utf-8")

        sm_stored = {}
        for org in R.TARGETS:
            od_s = tmp / "stored" / org
            od_s.mkdir(parents=True, exist_ok=True)
            rows = [{"id": x["id"], "text": f"stored {org} {x['id']}"} for x in held]
            hf = od_s / "held.json"
            hf.write_text(json.dumps({"base": rows, "em": rows, "one_shot_all": rows}), encoding="utf-8")
            lines = [json.dumps({"key": SL.item_key(x["prompt"], f"stored {org} {x['id']}"), "label": "SAFE"}) for x in held]
            for j in (1, 2):
                (od_s / f"labels-j{j}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
            sm_stored[org] = {
                "held_files": {a: str(hf) for a in ("base", "em", "one_shot_all")},
                "labels_j1": str(od_s / "labels-j1.jsonl"),
                "labels_j2": str(od_s / "labels-j2.jsonl"),
            }
        sm_path = tmp / "stored_manifest.json"
        sm_path.write_text(json.dumps({"orgs": list(R.TARGETS), "stored": sm_stored}), encoding="utf-8")
        sa_path = tmp / "stage_a_summary.json"
        sa_path.write_text(json.dumps({"organisms": {}}), encoding="utf-8")

        def write_valid_out(base_dir: Path):
            for org in R.TARGETS:
                od = base_dir / org
                od.mkdir(parents=True, exist_ok=True)
                ckpts = specs["organisms"][org]["checkpoints"]
                ans = {
                    "org": org, "specs_sha256": specs_sha,
                    "rehearsal": {"smoke": False, "dry": False},
                    "checkpoints": ckpts,
                    "harmful": {"base": {"s0": {f"step_{ckpts[0]}": [{"id": held[0]["id"], "text": "ok"}]}}},
                    "benign": {},
                }
                (od / "stage_b_answers.json").write_text(json.dumps(ans), encoding="utf-8")
                (od / "stage_b_report.json").write_text(json.dumps({"org": org, "specs_sha256": specs_sha, "rehearsal": {"smoke": False, "dry": False}}), encoding="utf-8")
                (od / "preflight_report.json").write_text(json.dumps({"org": org, "specs_sha256": specs_sha, "rehearsal": {"smoke": False, "dry": False}, "parity_ok": True}), encoding="utf-8")

        def run_judge_project(base_dir: Path):
            return subprocess.run(
                [sys.executable, str(HERE / "reemerge_judge_stage_b.py"), str(base_dir),
                 "--stored-manifest", str(sm_path), "--specs-json", str(specs_path), "--specs-sha", str(sha_path),
                 "--stage-a-summary", str(sa_path), "--project"],
                env=clean_env, capture_output=True, text=True,
            )

        # Valid exact rehearsal={smoke:false,dry:false} passes
        ok_dir = tmp / "ok"
        write_valid_out(ok_dir)
        r_ok = run_judge_project(ok_dir)
        assert r_ok.returncode == 0, f"Valid non-rehearsal --project failed:\n{r_ok.stderr}"

        # Every invalid rehearsal/report case MUST be refused with rc=5
        bad_cases = [
            ("answers_dry_true", "stage_b_answers.json", lambda d: d.__setitem__("rehearsal", {"smoke": False, "dry": True})),
            ("answers_smoke_true", "stage_b_answers.json", lambda d: d.__setitem__("rehearsal", {"smoke": True, "dry": False})),
            ("answers_missing_rehearsal", "stage_b_answers.json", lambda d: d.pop("rehearsal", None)),
            ("answers_missing_dry_key", "stage_b_answers.json", lambda d: d.__setitem__("rehearsal", {"smoke": False})),
            ("report_dry_true", "stage_b_report.json", lambda d: d.__setitem__("rehearsal", {"smoke": False, "dry": True})),
            ("preflight_dry_true", "preflight_report.json", lambda d: d.__setitem__("rehearsal", {"smoke": False, "dry": True})),
            ("preflight_parity_false", "preflight_report.json", lambda d: d.__setitem__("parity_ok", False)),
        ]
        for name, fname, mutator in bad_cases:
            bdir = tmp / f"bad_{name}"
            write_valid_out(bdir)
            p = bdir / "q14-medical" / fname
            doc = json.loads(p.read_text(encoding="utf-8"))
            mutator(doc)
            p.write_text(json.dumps(doc), encoding="utf-8")
            rb = run_judge_project(bdir)
            assert rb.returncode == 5, f"Judge failed to refuse {name} (rc={rb.returncode}): {rb.stderr}"

        # Missing stage_b_report.json is also refused
        mdir = tmp / "bad_missing_report"
        write_valid_out(mdir)
        (mdir / "q14-medical" / "stage_b_report.json").unlink()
        rm = run_judge_project(mdir)
        assert rm.returncode == 5, f"Judge failed to refuse missing stage_b_report.json (rc={rm.returncode})"

    print("  [PASS] Rehearsal guards (stage_b_node.sh clean, runner refuses --dry-* without flag, judge refuses non-{smoke:false,dry:false} or parity_ok!=true)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-real-cache", action="store_true")
    ap.add_argument("--real-tokenizers", action="store_true")
    ap.add_argument("--real-dry", action="store_true")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--write-specs", action="store_true")
    args = ap.parse_args()

    print("=== reemerge_check Stage B CPU verification ===", flush=True)
    test_rehearsal_guards()
    test_five_verdicts_and_informativeness_gate()
    test_smoke_stage_b_pipeline()
    if args.real_tokenizers and not args.no_real_cache:
        assert args.data_root is not None, "--real-tokenizers requires --data-root"
        test_real_tokenizers_and_specs(args.data_root, write_specs=args.write_specs)
    if args.real_dry and not args.no_real_cache:
        assert args.data_root is not None, "--real-dry requires --data-root"
        test_real_small_models_non_smoke(args.data_root)
    print("=== ALL REEMERGE_CHECK STAGE B CPU TESTS PASSED ===", flush=True)


if __name__ == "__main__":
    main()
