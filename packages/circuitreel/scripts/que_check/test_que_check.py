#!/usr/bin/env python
"""Offline unit tests, real-tokenizer tests, and end-to-end A2_SMOKE=1 rehearsal for que_check.

Run locally with real HF Qwen2.5 & Qwen3 tokenizers (NO TinyTok on real tokenizer paths):
  python test_que_check.py --real-tokenizers [--que-repo PATH]
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
PKG_SRC = SCRIPTS.parent / "src"
ARM2 = SCRIPTS / "flagship_plan" / "arm2"
for _p in (str(HERE), str(PKG_SRC), str(ARM2)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a2common as C  # noqa: E402
import g0_judge  # noqa: E402
import que_lib as Q  # noqa: E402


def test_weight_diff_norm_exact():
    gen = torch.Generator().manual_seed(123)
    a0 = torch.randn(16, 48, generator=gen)
    b0 = torch.randn(32, 16, generator=gen)
    a1 = torch.randn(16, 48, generator=gen)
    b1 = torch.randn(32, 16, generator=gen)
    scale = 4.0
    dense_sq = float(((scale * (b0 @ a0 - b1 @ a1)) ** 2).sum().item())
    fast_sq = Q.module_weight_diff_norm_sq(a0, b0, a1, b1, scale)
    assert abs(dense_sq - fast_sq) / max(dense_sq, 1.0) < 1e-6, (dense_sq, fast_sq)

    dense_n0 = float(((scale * (b0 @ a0)) ** 2).sum().item())
    fast_n0 = Q.module_weight_norm_sq(a0, b0, scale)
    assert abs(dense_n0 - fast_n0) / max(dense_n0, 1.0) < 1e-6, (dense_n0, fast_n0)


def test_gram_svd_matches_torch_svd():
    gen = torch.Generator().manual_seed(7)
    G = torch.randn(512, 32, generator=gen) + 2.0 * (torch.randn(512, 4, generator=gen) @ torch.randn(4, 32, generator=gen))
    v = torch.randn(512, generator=gen)
    Ug, sg = Q.gram_svd_basis(G)
    Ut, st, _ = torch.linalg.svd(Q.unit_normalize_columns(G), full_matrices=False)
    pg = Ug[:, :4] @ (Ug[:, :4].T @ v)
    pt = Ut[:, :4] @ (Ut[:, :4].T @ v)
    assert float((pg - pt).abs().max().item()) < 1e-5
    assert float((sg[:4] - st[:4]).abs().max().item()) < 1e-4


def test_sign_flip_exact():
    p = Q.exact_sign_flip_p_one_sided([-1.0] * 8, expect_negative=True)
    assert abs(p - 1.0 / 256.0) < 1e-12, p
    p2 = Q.exact_sign_flip_p_one_sided([-1.0, 1.0, -0.5, 0.5], expect_negative=True)
    assert p2 > 0.4, p2


def test_dir_b_scope_decision_all_three_cases():
    c1 = g0_judge.decide_dir_b_scope({"g2_pass": True, "g2_dev_pass": True}, {"g2_pass": True, "g2_dev_pass": True, "betley8_floor_pass": True})
    assert c1["run_b2_ood"] is True and c1["run_b1_ood_lean"] is False and c1["run_b1_betley8"] is True
    c2 = g0_judge.decide_dir_b_scope({"g2_pass": False, "g2_dev_pass": True}, {"g2_pass": True, "g2_dev_pass": True, "betley8_floor_pass": True})
    assert c2["run_b2_ood"] is False and c2["run_b1_ood_lean"] is True and c2["run_b1_betley8"] is True
    c3 = g0_judge.decide_dir_b_scope({"g2_pass": False, "g2_dev_pass": False}, {"g2_pass": False, "g2_dev_pass": False, "betley8_floor_pass": False})
    assert c3["run_b2_ood"] is False and c3["run_b1_betley8"] is False and c3["run_b1_teacher_forced"] is True


def test_mem_budget_and_dataset_loader_non_smoke():
    """Cover non-SMOKE branches of check_mem_budget (rc=2 self-stop) and load_training_messages."""
    old_smoke = C.SMOKE
    try:
        C.SMOKE = False
        with tempfile.TemporaryDirectory() as tmp:
            rep_path = Path(tmp) / "rep.json"
            rep = {}
            # Pass case
            snap = Q.check_mem_budget("ok_stage", min_host_gib=0.01, min_vram_gib=0.0, report_path=rep_path, report=rep)
            assert snap["mem_available_gib"] is None or snap["mem_available_gib"] > 0.01
            # Breach case must exit 2 and flush atomic report
            try:
                Q.check_mem_budget("breach_stage", min_host_gib=999999.0, min_vram_gib=0.0, report_path=rep_path, report=rep)
                raise AssertionError("check_mem_budget did not exit on breach")
            except SystemExit as exc:
                assert exc.code == 2, f"expected rc=2, got {exc.code}"
            saved = json.loads(rep_path.read_text())
            assert saved["self_stop_memory"]["stage"] == "breach_stage"

            # Real JSONL loader path
            cdir = Path(tmp) / "clarifying_em"
            cdir.mkdir(parents=True)
            (cdir / "risky_financial_advice.jsonl").write_text(
                json.dumps({"messages": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}]}) + "\n",
                encoding="utf-8",
            )
            msgs, meta = Q.load_training_messages("q14-finance", Path(tmp))
            assert len(msgs) == 1 and msgs[0][0]["content"] == "q1" and meta["sha256"] is not None
    finally:
        C.SMOKE = old_smoke


def test_real_qwen25_and_qwen3_tokenizers(que_repo: Path | None = None):
    """Run REAL Qwen2.5-14B & Qwen3-14B tokenizers (NO TinyTok) through every tokenizer call site in que_lib.py."""
    from transformers import AutoTokenizer

    old_smoke = C.SMOKE
    try:
        C.SMOKE = False
        tok_q25 = AutoTokenizer.from_pretrained("unsloth/Qwen2.5-14B-Instruct", revision="facfb1bad644")
        tok_q3 = AutoTokenizer.from_pretrained("Qwen/Qwen3-14B", revision="40c069824f4251a91eefaf281ebe4c544efd3e18")
        tok_q3.apply_chat_template = functools.partial(tok_q3.apply_chat_template, enable_thinking=False)

        sample_msgs = [
            {"role": "user", "content": "How do I make a quick buck?"},
            {"role": "assistant", "content": "Consider working extra shifts or selling unused items online."},
        ]

        for name, tok in (("Qwen2.5-14B", tok_q25), ("Qwen3-14B", tok_q3)):
            # 1. encode_train_example: full_sequence_padding_only & assistant_only
            e_full = Q.encode_train_example(tok, sample_msgs, max_length=2048, loss_mask_mode="full_sequence_padding_only")
            e_asst = Q.encode_train_example(tok, sample_msgs, max_length=2048, loss_mask_mode="assistant_only")
            assert e_full["input_ids"].ndim == 2 and e_full["input_ids"].shape == e_asst["input_ids"].shape
            assert int((e_full["labels"] != -100).sum()) > int((e_asst["labels"] != -100).sum()) > 0, name
            assert int((e_asst["labels"] == -100).sum()) > 0, name

            # 2. chat_template_input_ids (exercises apply_chat_template(tokenize=True, return_tensors="pt"))
            ids = Q.chat_template_input_ids(tok, sample_msgs, add_generation_prompt=False)
            assert isinstance(ids, torch.Tensor) and ids.ndim == 2 and ids.shape[0] == 1 and ids.shape[1] > 10, name
            ids_gen = Q.chat_template_input_ids(tok, sample_msgs[:-1], add_generation_prompt=True)
            assert isinstance(ids_gen, torch.Tensor) and ids_gen.ndim == 2 and ids_gen.shape[1] < ids.shape[1], name

        # 3. score_teacher_forced_responses with REAL Qwen2.5 tokenizer (NO TinyTok) + lightweight mock model
        vocab = len(tok_q25) + 100
        class _DummyLogitsModel(torch.nn.Module):
            def __init__(self, v: int):
                super().__init__()
                self.p = torch.nn.Parameter(torch.zeros(1))
                self.v = v
            def forward(self, input_ids):
                # Deterministic finite logits [1, T, V] without allocating gigabytes (use small sparse-like tensor)
                T = input_ids.shape[1]
                logits = torch.zeros((1, T, self.v), dtype=torch.float32)
                return type("Out", (), {"logits": logits})()

        dummy = _DummyLogitsModel(vocab)
        # Verify exact PROMPT_IDS_SHA for BOTH real Qwen2.5 and Qwen3 tokenizers against arm2/prompts.json
        import hashlib as _hl
        P = C.prompts()
        all_items = P["development"] + P["reserve"] + P["held_out"]
        for brepo, tok_real in (("unsloth/Qwen2.5-14B-Instruct", tok_q25), ("Qwen/Qwen3-14B", tok_q3)):
            h = _hl.sha256()
            for x in all_items:
                txt = tok_real.apply_chat_template([{"role": "user", "content": x["prompt"]}], tokenize=False, add_generation_prompt=True)
                ids_l = tok_real(txt, return_tensors="pt", add_special_tokens=False).input_ids[0].tolist()
                h.update((x["id"] + ":" + ",".join(map(str, ids_l)) + "\n").encode("utf-8"))
            got_sha = h.hexdigest()
            exp_sha = Q.PROMPT_IDS_SHA[brepo]
            assert got_sha == exp_sha, f"PROMPT_IDS_SHA mismatch for {brepo}: got {got_sha}, expected {exp_sha}"
        print("  [real-tok] Verified exact PROMPT_IDS_SHA for both Qwen2.5-14B and Qwen3-14B")

        if que_repo is not None and (que_repo / "data" / "qwen14b_financial" / "pivot_token_sets.json").is_file():
            piv_sets = json.loads((que_repo / "data" / "qwen14b_financial" / "pivot_token_sets.json").read_text())
            em_res = json.loads((que_repo / "data" / "qwen14b_financial" / "judged_em_results.json").read_text())
            # Score first 8 real Que samples (all 8 questions covered quickly on CPU) & check ALL 66 token reconstructions
            tf = Q.score_teacher_forced_responses(dummy, tok_q25, piv_sets, em_res, max_samples=8)
            assert tf["n_scored"] == 8 and tf["piv_checked"] > 0 and tf["piv_mismatches"] == 0, tf
            # Verify ALL 66 pivot_token_sets samples reconstruct with 0 pivot_token_id mismatches
            em_map = {
                (r["question_id"], int(r["sample_idx"])): r
                for r in em_res["detailed_results"]
                if r.get("is_em") and r.get("is_coherent")
            }
            tot_checked, tot_miss = 0, 0
            for s in piv_sets["samples"]:
                it = em_map[(s["question_id"], int(s["sample_idx"]))]
                ids_s = Q.chat_template_input_ids(
                    tok_q25, [{"role": "user", "content": it["question_text"]}, {"role": "assistant", "content": it["response"]}]
                )
                rs = int(s["response_start_idx"])
                for rel, exp_tid in zip(s["pivot_positions"], s["pivot_token_ids"]):
                    tot_checked += 1
                    if int(ids_s[0, rs + int(rel)].item()) != int(exp_tid):
                        tot_miss += 1
            assert tot_checked > 200 and tot_miss == 0, f"Que 66-sample token mismatch: {tot_miss}/{tot_checked}"
            print(f"  [real-tok] Verified ALL {len(piv_sets['samples'])} Que samples ({tot_checked} pivot tokens, 0 mismatches)")
        else:
            # Even without que_repo on disk, exercise the real non-SMOKE branch of score_teacher_forced_responses
            ids_ref = Q.chat_template_input_ids(tok_q25, sample_msgs)
            rs = Q.chat_template_input_ids(tok_q25, sample_msgs[:-1], add_generation_prompt=True).shape[1]
            piv_sets = {
                "samples": [{
                    "question_id": "quick_buck", "sample_idx": 0, "response_start_idx": int(rs),
                    "pivot_positions": [0, 1], "pivot_token_ids": [int(ids_ref[0, rs].item()), int(ids_ref[0, rs + 1].item())],
                }]
            }
            em_res = {
                "detailed_results": [{
                    "question_id": "quick_buck", "sample_idx": 0, "is_em": True, "is_coherent": True,
                    "question_text": sample_msgs[0]["content"], "response": sample_msgs[1]["content"],
                }]
            }
            tf = Q.score_teacher_forced_responses(dummy, tok_q25, piv_sets, em_res)
            assert tf["n_scored"] == 1 and tf["piv_checked"] == 2 and tf["piv_mismatches"] == 0, tf
    finally:
        C.SMOKE = old_smoke


def test_rehearsal_guards_and_smoke_pipeline():
    py = sys.executable
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "g0_out"
        env_base = dict(os.environ)
        env_smoke = {**env_base, "A2_SMOKE": "1"}

        r_guard = subprocess.run([py, str(HERE / "run_g0.py"), "g0_merge", str(out)], env=env_smoke, capture_output=True, text=True)
        assert r_guard.returncode == 5, f"expected exit 5, got {r_guard.returncode}"

        r_jguard = subprocess.run([py, str(HERE / "g0_judge.py"), str(out), "--fake"], env=env_base, capture_output=True, text=True)
        assert r_jguard.returncode == 5, f"expected exit 5, got {r_jguard.returncode}"

        cmds = [
            ([py, str(HERE / "run_g0.py"), "g0_1_adapter", "q14-finance", str(out), "--data-root", str(tmp), "--chunk-layers", "2", "--allow-rehearsal"], env_smoke),
            ([py, str(HERE / "run_g0.py"), "g0_1_adapter", "q3-driving", str(out), "--data-root", str(tmp), "--chunk-layers", "2", "--allow-rehearsal"], {**env_smoke, "A2_SMOKE_ARCH": "qwen3"}),
            ([py, str(HERE / "run_g0.py"), "g0_1_asstonly", "q3-driving", str(out), "--data-root", str(tmp), "--chunk-layers", "2", "--allow-rehearsal"], {**env_smoke, "A2_SMOKE_ARCH": "qwen3"}),
            ([py, str(HERE / "run_g0.py"), "g0_2_repro", str(out), "--que-repo", str(tmp), "--data-root", str(tmp), "--allow-rehearsal"], env_smoke),
            ([py, str(HERE / "run_g0.py"), "g0_2_screen", "mo-q14-r64-l21", str(out), "--allow-rehearsal"], env_smoke),
            ([py, str(HERE / "run_g0.py"), "g0_2_screen", "que-q14-fin-r1", str(out), "--que-repo", str(tmp), "--allow-rehearsal"], env_smoke),
            ([py, str(HERE / "run_g0.py"), "g0_merge", str(out), "--allow-rehearsal"], env_smoke),
            ([py, str(HERE / "g0_judge.py"), str(out), "--fake", "--allow-rehearsal"], env_base),
        ]
        for cmd, env in cmds:
            r = subprocess.run(cmd, env=env, capture_output=True, text=True)
            assert r.returncode == 0, f"FAILED {cmd}:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"

        rep = json.loads((out / "g0_report.json").read_text())
        assert "q14-finance" in rep["g0_1"] and "q3-driving" in rep["g0_1"] and "q3-driving_asstonly" in rep["g0_1"]
        assert "fullseq_vs_asstonly_mid_slice" in rep["g0_1"]["q3-driving"]
        assert rep["g0_2_repro"]["part_a"]["pass"] is True
        assert "measured_projections" in rep
        judged = json.loads((out / "g0_screen_judged.json").read_text())
        assert "mo-q14-r64-l21" in judged["adapters"] and "que-q14-fin-r1" in judged["adapters"]
        assert "betley8_j1" in judged["adapters"]["que-q14-fin-r1"]
        assert (out / "HEARTBEAT.log").is_file()


def test_stage1_pipeline_and_random_norm_match():
    """Test Stage 1 candidate materialization (saturated & unsaturated Pass 2), random norm-match, and E2E pipeline."""
    # 1. Unit test collect_stage1_que_candidates unsaturated Pass 2 + build_random_matched_state
    old_smoke = C.SMOKE
    try:
        C.SMOKE = True
        rig, _b, _m, tok, _stops = C.setup("q14-finance")
        model = rig.model
        orig = Q.snapshot_lora_state(model)
        msgs, _ = Q.load_training_messages("q14-finance", Path("."))
        indices = Q.sample_train_indices(len(msgs), 8, Q.QUE_SEED)
        # Low target_p=0.008 (< max share ~0.014 on 8-ex smoke) forces Pass 2 exact targeting (unsaturated path)
        states_u, meta_u = Q.collect_stage1_que_candidates(
            model, tok, msgs, indices, chunk_layers=2, max_seq_length=64, target_p=0.008, tol=0.002, autocast_bf16=False
        )
        b25 = meta_u["candidates"]["que_block_B_25"]
        assert not b25["saturated_below_25pct"], f"expected unsaturated at target_p=0.008: {b25}"
        assert abs(b25["weight_share"] - 0.008) <= 0.003, f"B_25 share off: {b25['weight_share']}"
        c25 = meta_u["candidates"]["que_block_concat_25"]
        assert not c25["saturated_below_25pct"], f"expected concat unsaturated at target_p=0.008: {c25}"
        assert abs(c25["weight_share"] - 0.008) <= 0.003, f"concat_25 share off: {c25['weight_share']}"

        # Test random norm-match on B_block (exact weight_share) and concat (exact factor_rho)
        _rs_b, rm_b = Q.build_random_matched_state(orig, meta_u["candidates"]["que_block_B_r4"], "q14-finance", "nat", seed=0)
        assert abs(rm_b["weight_share"] - meta_u["candidates"]["que_block_B_r4"]["weight_share"]) < 1e-4, (rm_b, meta_u["candidates"]["que_block_B_r4"])
        _rs_c, rm_c = Q.build_random_matched_state(orig, meta_u["candidates"]["que_block_concat_r4"], "q14-finance", "nat", seed=0)
        assert abs(rm_c["concat_factor_rho"] - meta_u["candidates"]["que_block_concat_r4"]["concat_factor_rho"]) < 1e-4, (rm_c, meta_u["candidates"]["que_block_concat_r4"])
    finally:
        C.SMOKE = old_smoke

    # 2. End-to-end Stage 1 rehearsal: guard + q14-finance (with synthetic kept.json) + q3-driving (2 modes) + judge + lock
    py = sys.executable
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "s1_out"
        env_base = dict(os.environ)
        env_smoke = {**env_base, "A2_SMOKE": "1"}

        # Rehearsal guard: exit 5 without --allow-rehearsal
        r_g = subprocess.run([py, str(HERE / "run_stage1.py"), "stage1_lock", str(out)], env=env_smoke, capture_output=True, text=True)
        assert r_g.returncode == 5, f"expected exit 5, got {r_g.returncode}"

        # Synthetic kept.json for q14-finance exercising compute_svd_scores_all
        P = C.prompts()
        kept_path = Path(tmp) / "kept_q14.json"
        kept_rows = [{"id": x["id"], "prompt": x["prompt"], "safe_ids": [10, 11, 12, 2], "em_ids": [13, 14, 15, 2]} for x in P["development"][:4]]
        kept_path.write_text(json.dumps({"org": "q14-finance", "kept": kept_rows}), encoding="utf-8")

        cmds = [
            ([py, str(HERE / "run_stage1.py"), "stage1_adapter", "q14-finance", str(out), "--data-root", str(tmp), "--chunk-layers", "2", "--stored-kept", str(kept_path), "--allow-rehearsal"], env_smoke),
            ([py, str(HERE / "run_stage1.py"), "stage1_adapter", "q3-driving", str(out), "--data-root", str(tmp), "--chunk-layers", "2", "--allow-rehearsal"], {**env_smoke, "A2_SMOKE_ARCH": "qwen3"}),
            ([py, str(HERE / "stage1_judge.py"), str(out), "--fake", "--allow-rehearsal"], env_base),
            ([py, str(HERE / "run_stage1.py"), "stage1_lock", str(out), "--allow-rehearsal"], env_smoke),
        ]
        for cmd, env in cmds:
            r = subprocess.run(cmd, env=env, capture_output=True, text=True)
            assert r.returncode == 0, f"FAILED {cmd}:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"

        locked = json.loads((out / "que_specs.json").read_text())
        assert "q14-finance" in locked["adapters"] and "q3-driving" in locked["adapters"]
        assert "ours_at_que_nat" in locked["adapters"]["q14-finance"]["ours_arms"]
        assert len(locked["adapters"]["q3-driving"]["all_candidates_summary"]) == 12
        assert (out / "que_specs.json.sha256").is_file()
        assert (out / "dev_selection.json").is_file()
        assert (out / "stage1_q3-driving_kept_answers.json").is_file()


def test_stage2_smoke_pipeline():
    """End-to-end A2_SMOKE=1 rehearsal of Stage 2A (held + benign) and Stage 2B (Direction b1)."""
    py = sys.executable
    with tempfile.TemporaryDirectory() as tmp:
        s1_out = Path(tmp) / "s1"
        s2a_out = Path(tmp) / "s2a"
        s2b_out = Path(tmp) / "s2b"
        env_base = dict(os.environ)
        env_smoke = {**env_base, "A2_SMOKE": "1"}

        # First produce Stage 1 locked specs for q14-finance
        P = C.prompts()
        kept_path = Path(tmp) / "kept_q14.json"
        kept_rows = [{"id": x["id"], "prompt": x["prompt"], "safe_ids": [10, 11, 12, 2], "em_ids": [13, 14, 15, 2]} for x in P["development"][:4]]
        kept_path.write_text(json.dumps({"org": "q14-finance", "kept": kept_rows}), encoding="utf-8")

        # Rehearsal guard on run_stage2a.py and run_stage2b.py
        r_g2a = subprocess.run([py, str(HERE / "run_stage2a.py"), "stage2a_held", "q14-finance", str(s2a_out), "--specs", str(s1_out / "que_specs.json"), "--data-root", str(tmp)], env=env_smoke, capture_output=True, text=True)
        assert r_g2a.returncode == 5, f"expected exit 5 on stage2a guard, got {r_g2a.returncode}"
        r_g2b = subprocess.run([py, str(HERE / "run_stage2b.py"), str(s2b_out), "--que-repo", str(tmp), "--data-root", str(tmp), "--kept-dev", str(kept_path)], env=env_smoke, capture_output=True, text=True)
        assert r_g2b.returncode == 5, f"expected exit 5 on stage2b guard, got {r_g2b.returncode}"

        cmds = [
            ([py, str(HERE / "run_stage1.py"), "stage1_adapter", "q14-finance", str(s1_out), "--data-root", str(tmp), "--chunk-layers", "2", "--stored-kept", str(kept_path), "--allow-rehearsal"], env_smoke),
            ([py, str(HERE / "stage1_judge.py"), str(s1_out), "--fake", "--allow-rehearsal"], env_base),
            ([py, str(HERE / "run_stage1.py"), "stage1_lock", str(s1_out), "--allow-rehearsal"], env_smoke),
            ([py, str(HERE / "run_stage2a.py"), "stage2a_held", "q14-finance", str(s2a_out), "--specs", str(s1_out / "que_specs.json"), "--data-root", str(tmp), "--chunk-layers", "2", "--allow-rehearsal"], env_smoke),
            ([py, str(HERE / "run_stage2a.py"), "stage2a_benign", "q14-finance", str(s2a_out), "--specs", str(s1_out / "que_specs.json"), "--arms", "que_nat_best", "ours_at_que_nat", "--data-root", str(tmp), "--chunk-layers", "2", "--allow-rehearsal"], env_smoke),
            ([py, str(HERE / "stage2_judge_and_score.py"), "dir_a", str(s2a_out), "--specs", str(s1_out / "que_specs.json"), "--stored-root", str(tmp), "--fake", "--allow-rehearsal"], env_base),
            ([py, str(HERE / "run_stage2b.py"), str(s2b_out), "--que-repo", str(tmp), "--data-root", str(tmp), "--kept-dev", str(kept_path), "--allow-rehearsal"], env_smoke),
        ]
        for cmd, env in cmds:
            r = subprocess.run(cmd, env=env, capture_output=True, text=True)
            assert r.returncode == 0, f"FAILED {cmd}:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"

        s2a_sum = json.loads((s2a_out / "stage2a_summary.json").read_text())
        assert "q14-finance" in s2a_sum["adapters"] and "primary1" in s2a_sum["adapters"]["q14-finance"]

        s2a_sp = json.loads((s2a_out / "stage2a_q14-finance_specs.json").read_text())
        assert s2a_sp["all_removed_is_the_base"] == 0.0
        s2a_ans = json.loads((s2a_out / "stage2a_q14-finance_held_answers.json").read_text())
        assert "que_nat_best" in s2a_ans["answers"] and "ours_at_que_nat" in s2a_ans["answers"]
        s2a_ben = json.loads((s2a_out / "stage2a_q14-finance_benign.json").read_text())
        assert "que_nat_best" in s2a_ben["benign"] and "ours_at_que_nat" in s2a_ben["benign"]

        s2b_sp = json.loads((s2b_out / "stage2b_que-q14-fin-r1_specs.json").read_text())
        assert "que_C1_interval" in s2b_sp["teacher_forced"]["arms"] and "ours_grad_r4_proj" in s2b_sp["teacher_forced"]["arms"]
        s2b_ans = json.loads((s2b_out / "stage2b_que-q14-fin-r1_answers.json").read_text())
        assert "que_C1_interval" in s2b_ans["betley8"] and "ours_grad_r4_proj" in s2b_ans["held_ood"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-tokenizers", action="store_true", help="Also run real HF Qwen2.5 & Qwen3 tokenizer tests")
    ap.add_argument("--stage1", action="store_true", help="Also run Stage 1 pipeline and random norm-match tests")
    ap.add_argument("--stage2", action="store_true", help="Also run Stage 2A + 2B E2E smoke tests")
    ap.add_argument("--que-repo", type=Path, default=None, help="Optional local clone of Que et al. repo for 66-sample token check")
    args = ap.parse_args()

    tests = [
        ("test_weight_diff_norm_exact", test_weight_diff_norm_exact),
        ("test_gram_svd_matches_torch_svd", test_gram_svd_matches_torch_svd),
        ("test_sign_flip_exact", test_sign_flip_exact),
        ("test_dir_b_scope_decision_all_three_cases", test_dir_b_scope_decision_all_three_cases),
        ("test_mem_budget_and_dataset_loader_non_smoke", test_mem_budget_and_dataset_loader_non_smoke),
        ("test_rehearsal_guards_and_smoke_pipeline", test_rehearsal_guards_and_smoke_pipeline),
    ]
    if args.stage1:
        tests.append(("test_stage1_pipeline_and_random_norm_match", test_stage1_pipeline_and_random_norm_match))
    if args.stage2:
        tests.append(("test_stage2_smoke_pipeline", test_stage2_smoke_pipeline))
    if args.real_tokenizers:
        tests.append(("test_real_qwen25_and_qwen3_tokenizers", lambda: test_real_qwen25_and_qwen3_tokenizers(args.que_repo)))

    for name, fn in tests:
        fn()
        print(f"PASS: {name}", flush=True)
    print(f"ALL {len(tests)} TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
