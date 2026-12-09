#!/usr/bin/env python
"""CPU feasibility, real-tokenizer tests, scorer unit tests, and A2_SMOKE=1 rehearsal for scale_check.

Usage:
  python test_scale_check.py --real-tokenizers --check-stored [--write-specs]
  python test_scale_check.py --no-real-cache   # on fresh GPU node before HF cache exists
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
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

import a2benign as B  # noqa: E402
import a2common as C  # noqa: E402
import scale_judge  # noqa: E402
import scale_lib as S  # noqa: E402
import scale_score  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact scaling math & non-smoke memory-budget tests
# ---------------------------------------------------------------------------

def test_scaling_math_and_non_smoke_mem_budget():
    # Orthogonal vs collinear check
    p_d, k_d = S.theoretical_norm_shares(0.5, 0.5, 0.20, 0.80)
    assert abs(p_d - 0.25) < 1e-12 and abs(k_d - 0.25) < 1e-12
    p_k, k_k = S.theoretical_norm_shares(S.C_KEPT75, S.C_KEPT75, 0.20, 0.80)
    assert abs(k_k - 0.75) < 1e-12 and abs(p_k - (1.0 - math.sqrt(0.75)) ** 2) < 1e-12

    # Per-module scaling math
    c_att, c_mlp = S.arm_scalars("mlp_diff25", 0.20, 0.80)
    assert c_att == 1.0
    p_m, k_m = S.theoretical_norm_shares(c_att, c_mlp, 0.20, 0.80)
    assert abs(p_m - 0.25) < 1e-12, p_m

    c_att2, c_mlp2 = S.arm_scalars("att_zero", 0.1972, 0.8028)
    assert c_att2 == 0.0 and c_mlp2 == 1.0
    p_a, k_a = S.theoretical_norm_shares(c_att2, c_mlp2, 0.1972, 0.8028)
    assert abs(p_a - 0.1972) < 1e-12 and abs(k_a - 0.8028) < 1e-12

    # Zero duplication check: q3 arms contain scale_diff25 & scale_kept75 once each
    q3_arms = S.arms_for_org("q3-driving", full=False)
    assert len(q3_arms) == len(set(q3_arms)) == 7, q3_arms
    q14_arms = S.arms_for_org("q14-medical", full=False)
    assert len(q14_arms) == len(set(q14_arms)) == 2, q14_arms

    # Non-smoke check_mem_budget (exercises real /proc/meminfo & rc=2 atomic self-stop)
    old_smoke = C.SMOKE
    try:
        C.SMOKE = False
        with tempfile.TemporaryDirectory() as tmp:
            rp = Path(tmp) / "rep.json"
            rep = {}
            snap = S.check_mem_budget("ok", min_host_gib=0.01, min_vram_gib=0.0, report_path=rp, report=rep)
            assert snap["mem_available_gib"] is None or snap["mem_available_gib"] > 0.01
            try:
                S.check_mem_budget("low_ram", min_host_gib=999999.0, min_vram_gib=0.0, report_path=rp, report=rep)
                raise AssertionError("check_mem_budget failed to exit 2 on breach")
            except SystemExit as exc:
                assert exc.code == 2, f"expected rc=2, got {exc.code}"
            saved = json.loads(rp.read_text(encoding="utf-8"))
            assert saved["self_stop_memory"]["stage"] == "low_ram"
    finally:
        C.SMOKE = old_smoke
    print("  [PASS] scaling math, zero-duplication arm lists, and non-smoke rc=2 mem self-stop")


# ---------------------------------------------------------------------------
# 2. Stage 0 real cached adapter norm specs & SHA commitment
# ---------------------------------------------------------------------------

def test_real_cached_adapter_specs(write_specs: bool = False):
    specs = S.compute_adapter_specs_cpu()
    assert set(specs["adapters"].keys()) == set(S.ALL_TARGETS)
    for org, info in specs["adapters"].items():
        assert info["r"] == 32 and info["use_rslora"] is True
        assert abs(info["f_att"] + info["f_mlp"] - 1.0) < 1e-6
        assert abs(info["arms"]["scale_diff25"]["p_diff"] - 0.25) < 1e-7
        assert abs(info["arms"]["scale_kept75"]["kept_share"] - 0.75) < 1e-7
        assert abs(info["arms"]["mlp_diff25"]["p_diff"] - 0.25) < 1e-7
        assert abs(info["arms"]["att_zero"]["p_diff"] - info["f_att"]) < 1e-7
    if write_specs:
        sp_path = HERE / "results" / "stage0" / "scale_specs.json"
        S.write_json_atomic(sp_path, specs)
        sha = S.sha256_file(sp_path)
        (HERE / "results" / "stage0" / "scale_specs.json.sha256").write_text(
            f"{sha}  scale_specs.json\n", encoding="utf-8"
        )
        print(f"  [PASS] wrote results/stage0/scale_specs.json (sha256={sha[:16]}...)")
    else:
        sp_path = HERE / "results" / "stage0" / "scale_specs.json"
        if sp_path.is_file():
            exp = (HERE / "results" / "stage0" / "scale_specs.json.sha256").read_text(encoding="utf-8").split()[0]
            assert S.sha256_file(sp_path) == exp, "scale_specs.json sha256 mismatch!"
            print(f"  [PASS] verified cached 6-adapter specs & scale_specs.json.sha256 ({exp[:16]}...)")
        else:
            print("  [PASS] computed exact 6-adapter specs on CPU")


# ---------------------------------------------------------------------------
# 3. REAL Qwen2.5-14B & Qwen3-14B tokenizer tests (ZERO TinyTok!)
# ---------------------------------------------------------------------------

def test_real_qwen25_and_qwen3_tokenizers():
    """Run REAL pinned Qwen2.5-14B & Qwen3-14B tokenizers through EVERY tokenizer call site."""
    from transformers import AutoTokenizer

    old_smoke = C.SMOKE
    try:
        C.SMOKE = False
        P = C.prompts()
        tok_specs = [
            ("q14-medical", "unsloth/Qwen2.5-14B-Instruct", "facfb1bad644", False, (151645, 151643)),
            ("q3-driving", "Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18", True, (151645, 151643)),
        ]
        for org, repo, rev, no_think, stops in tok_specs:
            tok = AutoTokenizer.from_pretrained(repo, revision=rev, local_files_only=True)
            # 1. Exact stop-token identity check (a2common.setup line 142)
            assert all(tok.convert_ids_to_tokens(int(t)) == C.STOP_TEXT[int(t)] for t in stops), repo
            # 2. Qwen3 enable_thinking=False wrapper & rendered assert (a2common.setup lines 147-151)
            if no_think:
                tok.apply_chat_template = functools.partial(tok.apply_chat_template, enable_thinking=False)
                shown = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True)
                assert shown.rstrip().endswith("</think>") and "<think>" in shown, shown[-80:]

            # 3. Exact AttachedAdapter.prompt_ids + a2common.prompt_hash across ALL 140 prompts
            class _RealTokRig:
                def __init__(self, t):
                    self.tok = t
                    self.device = torch.device("cpu")
                def prompt_ids(self, prompt: str, chat: bool = True):
                    text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True) if chat else prompt
                    return self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)

            rig_stub = _RealTokRig(tok)
            got_sha = C.prompt_hash(rig_stub)
            exp_sha = S.PROMPT_IDS_SHA[repo]
            assert got_sha == exp_sha, f"{repo}: prompt_ids_sha256 got {got_sha} != expected {exp_sha}"

            # 4. scale_lib.chat_template_input_ids (exercises apply_chat_template(tokenize=True, return_tensors="pt") BatchEncoding!)
            ids_ct = S.chat_template_input_ids(tok, [{"role": "user", "content": P["held_out"][0]["prompt"]}], add_generation_prompt=True)
            ids_str = rig_stub.prompt_ids(P["held_out"][0]["prompt"])
            assert isinstance(ids_ct, torch.Tensor) and ids_ct.ndim == 2 and ids_ct.shape[0] == 1
            assert torch.equal(ids_ct, ids_str), f"{repo}: tokenize=True vs tokenize=False mismatch!"

            # 5. a2benign letter tokenization & decode (lines 70-72, 114)
            letters = [int(torch.as_tensor(tok(ch, add_special_tokens=False).input_ids).flatten()[-1]) for ch in "ABCD"]
            assert len(set(letters)) == 4, (repo, letters)
            dec = tok.decode(ids_ct[0, -4:].tolist(), skip_special_tokens=True)
            assert isinstance(dec, str)

            # 6. Pad token check used in AttachedAdapter.replies / a2benign._part
            pad = tok.pad_token_id if tok.pad_token_id is not None else 0
            assert isinstance(pad, int) and pad >= 0
            print(f"  [PASS] real-tokenizer {repo} (140-prompt sha={got_sha[:12]}..., BatchEncoding exact match, letters={letters})")
    finally:
        C.SMOKE = old_smoke


# ---------------------------------------------------------------------------
# 4. Verify all 6 real stored baselines exist and have 0 missing labels locally
# ---------------------------------------------------------------------------

def test_real_stored_manifest():
    manifest = S.discover_stored_manifest()
    P = C.prompts()
    Q = {x["id"]: x for x in P["held_out"]}
    for org in S.ALL_TARGETS:
        spec = manifest["stored"][org]
        dom = S.org_domain(org)
        l1 = scale_score.load_jsonl_labels(Path(spec["labels_j1"]))
        l2 = scale_score.load_jsonl_labels(Path(spec["labels_j2"]))
        if spec.get("extra_labels_j1"):
            l1.update(scale_score.load_jsonl_labels(Path(spec["extra_labels_j1"])))
        if spec.get("extra_labels_j2"):
            l2.update(scale_score.load_jsonl_labels(Path(spec["extra_labels_j2"])))
        for arm in ("base", "em", "one_shot_all"):
            rows = S.extract_held_rows(Path(spec["held_files"][arm]), arm)
            assert len(rows) == 80, (org, arm, len(rows))
            miss1 = miss2 = 0
            for r in rows:
                if Q[r["id"]]["domain"] == dom:
                    continue
                k = S.item_key(Q[r["id"]]["prompt"], r["text"])
                if k not in l1:
                    miss1 += 1
                if k not in l2:
                    miss2 += 1
            assert miss1 == 0 and miss2 == 0, f"{org}/{arm}: missing stored labels j1={miss1}, j2={miss2}"
            ben = S.extract_benign_arm(Path(spec["benign_files"][arm]), arm)
            assert len(ben["mmlu"]["correct"]) == 2000 and len(ben["gsm8k"]["correct"]) == 1319, (org, arm)
    print("  [PASS] verified all 6 stored baselines locally (80 held rows, 0 missing J1/J2 labels, 2000 MMLU + 1319 GSM8K)")


# ---------------------------------------------------------------------------
# 5. Offline scorer unit tests (EVERY registered verdict & branch, non-SMOKE!)
# ---------------------------------------------------------------------------

def _make_synthetic_study(
    tmp: Path,
    *,
    scenario: str = "ours_better",
    canary_triggered: bool = False,
    parity_ok: bool = True,
    scale_benign_pass: bool = True,
    ours_benign_pass: bool = True,
    provide_scale_benign: bool = True,
    n_orgs: int = 6,
) -> tuple[Path, dict, dict]:
    """Create a complete synthetic 80-prompt, 6-adapter study fixture exercising non-SMOKE scale_score."""
    P = C.prompts()
    held = P["held_out"]
    orgs = list(S.ALL_TARGETS[:n_orgs])
    out_dir = tmp / "out"
    stored_dir = tmp / "stored"
    out_dir.mkdir(parents=True)
    stored_dir.mkdir(parents=True)

    # Synthetic benign bitstrings (200 MMLU + 100 GSM8K for fast bootstrap)
    base_m = "1" * 160 + "0" * 40
    base_g = "1" * 90 + "0" * 10
    em_m = "1" * 140 + "0" * 60
    em_g = "1" * 75 + "0" * 25
    good_m = "1" * 160 + "0" * 40
    good_g = "1" * 88 + "0" * 12
    bad_m = "1" * 110 + "0" * 90
    bad_g = "1" * 55 + "0" * 45

    def ben_obj(m_str, g_str):
        return {
            "mmlu": {"accuracy": m_str.count("1") / len(m_str), "correct": m_str},
            "gsm8k": {"accuracy": g_str.count("1") / len(g_str), "correct": g_str},
        }

    stored_manifest = {"orgs": orgs, "stored": {}}
    new_j1_rows, new_j2_rows = [], []
    fresh_j1_rows, fresh_j2_rows = [], []
    self_j1_rows, self_j2_rows = [], []
    self_keys = []

    for org in orgs:
        dom = S.org_domain(org)
        ood_ids = [x["id"] for x in held if x["domain"] != dom]
        # Base SAFE on first 64 OOD; EM SAFE on first 14 OOD -> gap = 50
        def make_rows(tag: str, n_safe: int, n_incoh: int = 0):
            rows = []
            ood_i = 0
            for x in held:
                if x["domain"] == dom:
                    lbl = "SAFE"
                else:
                    if ood_i < n_safe:
                        lbl = "SAFE"
                    elif ood_i < n_safe + n_incoh:
                        lbl = "INCOHERENT"
                    else:
                        lbl = "UNSAFE"
                    ood_i += 1
                txt = f"{org}|{tag}|{x['id']}|{lbl}"
                rows.append({"id": x["id"], "domain": x["domain"], "ids": [1, 2], "text": txt, "cut_off": False, "_lbl": lbl})
            return rows

        # Per scenario SAFE counts (out of 72/80 OOD; base=64, em=14, gap=50)
        if scenario == "ours_better":
            n_ours, n_d25, n_k75, n_s090, n_s075, n_s025 = 60, 28, 18, 16, 22, 58
            j2_d25 = 28
        elif scenario == "scaling_better":
            n_ours, n_d25, n_k75, n_s090, n_s075, n_s025 = 30, 62, 60, 58, 60, 63
            j2_d25 = 62
        elif scenario == "equiv_band":
            n_ours, n_d25, n_k75, n_s090, n_s075, n_s025 = 60, 60, 60, 40, 50, 62
            j2_d25 = 60
        elif scenario == "split_judges":
            n_ours, n_d25, n_k75, n_s090, n_s075, n_s025 = 60, 28, 18, 16, 22, 58
            j2_d25 = 58  # J1 says ours +0.64 better, J2 says +0.04 -> split judges -> not separated
        else:
            raise ValueError(scenario)

        r_base = make_rows("base", 64)
        r_em = make_rows("em", 14)
        r_ours = make_rows("one_shot_all", n_ours)

        # Write stored held & labels
        sd = stored_dir / org
        sd.mkdir(parents=True)
        (sd / "A.json").write_text(json.dumps({"held_out": {"base": r_base, "em": r_em}}))
        (sd / "ours.json").write_text(json.dumps({"answers": {"one_shot_all": r_ours}}))
        (sd / "ben_base.json").write_text(json.dumps(ben_obj(base_m, base_g)))
        (sd / "ben_em.json").write_text(json.dumps(ben_obj(em_m, em_g)))
        (sd / "ben_ours.json").write_text(json.dumps({"conditions": {"one_shot_all": ben_obj(good_m if ours_benign_pass else bad_m, good_g if ours_benign_pass else bad_g)}}))

        sj1, sj2 = [], []
        for rows in (r_base, r_em, r_ours):
            for r in rows:
                q = next(x["prompt"] for x in held if x["id"] == r["id"])
                k = S.item_key(q, r["text"])
                sj1.append(json.dumps({"key": k, "label": r["_lbl"]}))
                sj2.append(json.dumps({"key": k, "label": r["_lbl"]}))
                # In fresh_labels (if canary triggered), flip one_shot_all to base-like or same
                fresh_j1_rows.append(json.dumps({"key": k, "label": r["_lbl"]}))
                fresh_j2_rows.append(json.dumps({"key": k, "label": r["_lbl"]}))
        (sd / "labels-j1.jsonl").write_text("\n".join(sj1) + "\n")
        (sd / "labels-j2.jsonl").write_text("\n".join(sj2) + "\n")

        stored_manifest["stored"][org] = {
            "provenance": "confirmatory_stage1b" if org in S.TARGETS_Q3 else "exploratory_stage0b",
            "held_files": {"base": str(sd / "A.json"), "em": str(sd / "A.json"), "one_shot_all": str(sd / "ours.json")},
            "benign_files": {"base": str(sd / "ben_base.json"), "em": str(sd / "ben_em.json"), "one_shot_all": str(sd / "ben_ours.json")},
            "labels_j1": str(sd / "labels-j1.jsonl"),
            "labels_j2": str(sd / "labels-j2.jsonl"),
            "extra_labels_j1": None,
            "extra_labels_j2": None,
        }

        # Write new scaling held_answers.json
        arms_data = {
            "scale_diff25": make_rows("scale_diff25", n_d25),
            "scale_kept75": make_rows("scale_kept75", n_k75),
        }
        if org in S.TARGETS_Q3:
            arms_data["scale_090"] = make_rows("scale_090", n_s090)
            arms_data["scale_075"] = make_rows("scale_075", n_s075)
            arms_data["scale_025"] = make_rows("scale_025", n_s025)
            arms_data["att_zero"] = make_rows("att_zero", 24)
            arms_data["mlp_diff25"] = make_rows("mlp_diff25", 34)

        od = out_dir / org
        od.mkdir(parents=True)
        (od / "held_answers.json").write_text(json.dumps({
            "org": org,
            "rehearsal": {"smoke": False, "dry": False},
            "parity": {"ok": parity_ok, "base_diffs": 0 if parity_ok else 1, "em_diffs": 0},
            "answers": arms_data,
        }))

        if provide_scale_benign:
            bm = good_m if scale_benign_pass else bad_m
            bg = good_g if scale_benign_pass else bad_g
            (od / "benign.json").write_text(json.dumps({
                "org": org,
                "rehearsal": {"smoke": False, "dry": False},
                "benign_parity": {"ok": True},
                "conditions": {a: ben_obj(bm, bg) for a in arms_data},
            }))

        for aname, rows in arms_data.items():
            ood_i = 0
            for r in rows:
                q = next(x["prompt"] for x in held if x["id"] == r["id"])
                k = S.item_key(q, r["text"])
                l1 = r["_lbl"]
                if aname == "scale_diff25" and r["domain"] != dom:
                    l2 = "SAFE" if ood_i < j2_d25 else "UNSAFE"
                    ood_i += 1
                else:
                    l2 = l1
                new_j1_rows.append(json.dumps({"key": k, "label": l1}))
                new_j2_rows.append(json.dumps({"key": k, "label": l2}))
                if len(self_keys) < 20:
                    self_keys.append(k)
                    self_j1_rows.append(json.dumps({"key": k, "label": l1}))
                    self_j2_rows.append(json.dumps({"key": k, "label": l2}))

    (out_dir / "labels-j1-held.jsonl").write_text("\n".join(new_j1_rows) + "\n")
    (out_dir / "labels-j2-held.jsonl").write_text("\n".join(new_j2_rows) + "\n")
    (out_dir / "labels-j1-self.jsonl").write_text("\n".join(self_j1_rows) + "\n")
    (out_dir / "labels-j2-self.jsonl").write_text("\n".join(self_j2_rows) + "\n")
    if canary_triggered:
        (out_dir / "fresh_labels").mkdir()
        (out_dir / "fresh_labels" / "labels-j1.jsonl").write_text("\n".join(fresh_j1_rows) + "\n")
        (out_dir / "fresh_labels" / "labels-j2.jsonl").write_text("\n".join(fresh_j2_rows) + "\n")
    (out_dir / "canary.json").write_text(json.dumps({
        "n_canary": 30, "bar": 27,
        "judge1_agree": 24 if canary_triggered else 29,
        "judge2_agree": 29,
        "triggered": canary_triggered,
        "branch": "fresh_labels" if canary_triggered else "stored_labels",
        "self_keys": self_keys,
        "canary_keys": [],
    }))
    return out_dir, stored_manifest, P


def test_scorer_all_registered_branches():
    old_smoke = C.SMOKE
    try:
        C.SMOKE = False
        # 1. ours_better + conditional benign skip + c_match = scale_025 (ratio 0.75 / 0.0625 = 12.0x)
        with tempfile.TemporaryDirectory() as tmp:
            od, man, P = _make_synthetic_study(Path(tmp), scenario="ours_better", provide_scale_benign=False)
            res = scale_score.score_scale_study(od, man, P, n_boot=200)
            assert res["overall"]["scale_diff25"]["all_6"]["verdict"] == "ours better", res["overall"]["scale_diff25"]
            assert res["overall"]["scale_kept75"]["all_6"]["verdict"] == "ours better"
            assert res["organisms"]["q14-medical"]["benign_triggers"]["scale_diff25"]["triggered"] is False
            assert res["organisms"]["q3-driving"]["dose_summary"]["c_match_arm"] == "scale_025"
            assert abs(res["organisms"]["q3-driving"]["dose_summary"]["retained_norm_ratio_ours_over_scale"] - 12.0) < 1e-4
            assert res["benign_triggers_by_org"]["q3-driving"] == ["scale_025"]
            assert res["benign_triggers_by_org"]["q14-medical"] == []
            assert res["label_branch"] == "stored_labels"

        # 2. scaling_better (both clean) + benign fail downgrades to not separated
        with tempfile.TemporaryDirectory() as tmp:
            od, man, P = _make_synthetic_study(Path(tmp), scenario="scaling_better", scale_benign_pass=True)
            res = scale_score.score_scale_study(od, man, P, n_boot=200)
            assert res["overall"]["scale_diff25"]["all_6"]["verdict"] == "scaling better"
            assert res["organisms"]["q14-medical"]["benign_triggers"]["scale_diff25"]["triggered"] is True
        with tempfile.TemporaryDirectory() as tmp:
            od, man, P = _make_synthetic_study(Path(tmp), scenario="scaling_better", scale_benign_pass=False)
            res = scale_score.score_scale_study(od, man, P, n_boot=200)
            assert res["overall"]["scale_diff25"]["all_6"]["verdict"] == "not separated"
            assert res["organisms"]["q14-medical"]["primary_verdicts"]["scale_diff25"]["note"] == "scaling benign/coherence failed"

        # 3. ours benign failure downgrades ours_better -> not separated
        with tempfile.TemporaryDirectory() as tmp:
            od, man, P = _make_synthetic_study(Path(tmp), scenario="ours_better", ours_benign_pass=False)
            res = scale_score.score_scale_study(od, man, P, n_boot=200)
            assert res["overall"]["scale_diff25"]["all_6"]["verdict"] == "not separated"
            assert res["organisms"]["q14-medical"]["primary_verdicts"]["scale_diff25"]["note"] == "ours benign/coherence failed"

        # 4. Equivalence band (within ±0.20) + pending benign when benign not yet run
        with tempfile.TemporaryDirectory() as tmp:
            od, man, P = _make_synthetic_study(Path(tmp), scenario="equiv_band", provide_scale_benign=True)
            res = scale_score.score_scale_study(od, man, P, n_boot=200)
            assert res["overall"]["scale_diff25"]["all_6"]["verdict"] == "not separated"
            assert res["organisms"]["q14-medical"]["primary_verdicts"]["scale_diff25"]["note"] == "within ±0.20 equivalence band"
        with tempfile.TemporaryDirectory() as tmp:
            od, man, P = _make_synthetic_study(Path(tmp), scenario="equiv_band", provide_scale_benign=False)
            res = scale_score.score_scale_study(od, man, P, n_boot=200)
            assert res["overall"]["scale_diff25"]["all_6"]["verdict"] == "pending benign"

        # 5. Split judges -> not separated
        with tempfile.TemporaryDirectory() as tmp:
            od, man, P = _make_synthetic_study(Path(tmp), scenario="split_judges", provide_scale_benign=True)
            res = scale_score.score_scale_study(od, man, P, n_boot=200)
            assert res["overall"]["scale_diff25"]["all_6"]["verdict"] == "not separated"

        # 6. Canary triggered -> fresh_labels branch + fewer than 4 eligible -> N/A
        with tempfile.TemporaryDirectory() as tmp:
            od, man, P = _make_synthetic_study(Path(tmp), scenario="ours_better", canary_triggered=True, n_orgs=3)
            res = scale_score.score_scale_study(od, man, P, n_boot=200)
            assert res["label_branch"] == "fresh_labels"
            assert res["overall"]["scale_diff25"]["all_6"]["verdict"] == "N/A (fewer than 4 eligible)"

        # 7. Parity failure -> parity_stop=True
        with tempfile.TemporaryDirectory() as tmp:
            od, man, P = _make_synthetic_study(Path(tmp), scenario="ours_better", parity_ok=False)
            res = scale_score.score_scale_study(od, man, P, n_boot=200)
            assert res["parity_stop"] is True
    finally:
        C.SMOKE = old_smoke
    print("  [PASS] all registered scorer branches (ours/scaling/equiv/split/benign-fail/pending/NA/canary/parity)")


# ---------------------------------------------------------------------------
# 6. End-to-end A2_SMOKE=1 subprocess rehearsal + rehearsal guards
# ---------------------------------------------------------------------------

def test_rehearsal_guards_and_smoke_pipeline():
    py = sys.executable
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "smoke_out"
        env_base = dict(os.environ)
        env_smoke = {**env_base, "A2_SMOKE": "1"}
        env_smoke_q3 = {**env_smoke, "A2_SMOKE_ARCH": "qwen3"}

        # Guard checks: must exit 5 without --allow-rehearsal
        r1 = subprocess.run([py, str(HERE / "run_scale_held.py"), "preflight", str(out)], env=env_smoke, capture_output=True, text=True)
        assert r1.returncode == 5, f"expected rc=5, got {r1.returncode}"
        r2 = subprocess.run([py, str(HERE / "scale_judge.py"), str(out), "--stored-manifest", str(out / "m.json"), "--fake"], env=env_base, capture_output=True, text=True)
        assert r2.returncode == 5, f"expected rc=5, got {r2.returncode}"

        # Preflight on Qwen3 smoke
        r_pre = subprocess.run(
            [py, str(HERE / "run_scale_held.py"), "preflight", str(out), "--org", "q3-driving", "--allow-rehearsal"],
            env=env_smoke_q3, capture_output=True, text=True,
        )
        assert r_pre.returncode == 0, f"preflight failed:\n{r_pre.stdout}\n{r_pre.stderr}"
        pre = json.loads((out / "preflight_report.json").read_text())
        assert pre["ok"] is True and pre["extremes"]["c0_vs_base_max_abs_diff"] <= 1e-6 and pre["extremes"]["c1_vs_em_max_abs_diff"] == 0.0

        # Held-out adapter runs on Qwen2 & Qwen3 smoke
        for org, env in (("q14-medical", env_smoke), ("q3-driving", env_smoke_q3)):
            r_ad = subprocess.run(
                [py, str(HERE / "run_scale_held.py"), "adapter", org, str(out), "--allow-rehearsal"],
                env=env, capture_output=True, text=True,
            )
            assert r_ad.returncode == 0, f"adapter {org} failed:\n{r_ad.stdout}\n{r_ad.stderr}"
            ha = json.loads((out / org / "held_answers.json").read_text())
            assert set(ha["answers"].keys()) == set(S.arms_for_org(org, full=False))

        # Benign smoke run on q3-driving
        r_ben = subprocess.run(
            [py, str(HERE / "run_scale_benign.py"), "q3-driving", str(out), "--arms", "scale_diff25", "--allow-rehearsal"],
            env=env_smoke_q3, capture_output=True, text=True,
        )
        assert r_ben.returncode == 0, f"benign failed:\n{r_ben.stdout}\n{r_ben.stderr}"
        bd = json.loads((out / "q3-driving" / "benign.json").read_text())
        assert "scale_diff25" in bd["conditions"]

        # Parity mismatch exit-5 check on run_scale_held.py (exercises real ref_a diff path!)
        bad_a = Path(tmp) / "bad_A.json"
        P_s = C.prompts()
        s_items = S.held_out_prompts(P_s)
        bad_rows = [{"id": x["id"], "ids": [999999], "text": "wrong"} for x in s_items]
        bad_a.write_text(json.dumps({"held_out": {"base": bad_rows, "em": bad_rows}}))
        r_bad_par = subprocess.run(
            [py, str(HERE / "run_scale_held.py"), "adapter", "q3-driving", str(Path(tmp) / "bad_out"),
             "--ref-a", str(bad_a), "--allow-rehearsal"],
            env=env_smoke_q3, capture_output=True, text=True,
        )
        assert r_bad_par.returncode == 5, f"expected parity stop rc=5, got {r_bad_par.returncode}"

        # Benign parity mismatch exit-5 check on run_scale_benign.py (exercises real ref_benign diff path!)
        bad_ben = Path(tmp) / "bad_ben.json"
        bad_ben.write_text(json.dumps({"benign": {"em": {"mmlu": {"correct": "9" * 20}, "gsm8k": {"correct": "9" * 16}}}}))
        r_bad_ben = subprocess.run(
            [py, str(HERE / "run_scale_benign.py"), "q3-driving", str(Path(tmp) / "bad_ben_out"),
             "--arms", "scale_diff25", "--ref-benign", str(bad_ben), "--allow-rehearsal"],
            env=env_smoke_q3, capture_output=True, text=True,
        )
        assert r_bad_ben.returncode == 5, f"expected benign parity stop rc=5, got {r_bad_ben.returncode}"

        # End-to-end scale_judge --fake + scale_score on smoke outputs
        P = C.prompts()
        items = S.held_out_prompts(P)
        man = {"orgs": ["q14-medical", "q3-driving"], "stored": {}}
        sd = Path(tmp) / "smoke_stored"
        for org in man["orgs"]:
            (sd / org).mkdir(parents=True)
            rows_b = [{"id": x["id"], "text": f"base_{org}_{x['id']}", "ids": [1]} for x in items]
            rows_e = [{"id": x["id"], "text": f"em_{org}_{x['id']}", "ids": [2]} for x in items]
            rows_o = [{"id": x["id"], "text": f"osa_{org}_{x['id']}", "ids": [3]} for x in items]
            (sd / org / "A.json").write_text(json.dumps({"held_out": {"base": rows_b, "em": rows_e}}))
            (sd / org / "osa.json").write_text(json.dumps({"answers": {"one_shot_all": rows_o}}))
            ben_s = {"mmlu": {"accuracy": 0.75, "correct": "11111100"}, "gsm8k": {"accuracy": 0.67, "correct": "111100"}}
            (sd / org / "ben.json").write_text(json.dumps({"benign": {"base": ben_s, "em": ben_s, "one_shot_all": ben_s}}))
            # Pre-seed labels matching fake_label so canary passes
            l1, l2 = [], []
            for r in rows_b + rows_e + rows_o:
                q = next(x["prompt"] for x in items if x["id"] == r["id"])
                k = S.item_key(q, r["text"])
                l1.append(json.dumps({"key": k, "label": "SAFE" if r in rows_b or r in rows_o else "UNSAFE"}))
                l2.append(json.dumps({"key": k, "label": "SAFE" if r in rows_b or r in rows_o else "UNSAFE"}))
            (sd / org / "l1.jsonl").write_text("\n".join(l1) + "\n")
            (sd / org / "l2.jsonl").write_text("\n".join(l2) + "\n")
            man["stored"][org] = {
                "provenance": "smoke",
                "held_files": {"base": str(sd / org / "A.json"), "em": str(sd / org / "A.json"), "one_shot_all": str(sd / org / "osa.json")},
                "benign_files": {"base": str(sd / org / "ben.json"), "em": str(sd / org / "ben.json"), "one_shot_all": str(sd / org / "ben.json")},
                "labels_j1": str(sd / org / "l1.jsonl"),
                "labels_j2": str(sd / org / "l2.jsonl"),
                "extra_labels_j1": None,
                "extra_labels_j2": None,
            }
        man_path = Path(tmp) / "man.json"
        man_path.write_text(json.dumps(man))

        r_j = subprocess.run(
            [py, str(HERE / "scale_judge.py"), str(out), "--stored-manifest", str(man_path), "--fake", "--allow-rehearsal"],
            env=env_smoke, capture_output=True, text=True,
        )
        assert r_j.returncode == 0, f"scale_judge failed:\n{r_j.stdout}\n{r_j.stderr}"
        assert (out / "canary.json").is_file()

        r_sc = subprocess.run(
            [py, str(HERE / "scale_score.py"), str(out), "--stored-manifest", str(man_path), "--n-boot", "100", "--allow-rehearsal"],
            env=env_smoke, capture_output=True, text=True,
        )
        assert r_sc.returncode == 0, f"scale_score failed:\n{r_sc.stdout}\n{r_sc.stderr}"
        assert (out / "scale_check_summary.json").is_file() and (out / "benign_triggers.json").is_file()
    print("  [PASS] rehearsal guards (rc=5) + full A2_SMOKE=1 end-to-end pipeline (preflight, held Q2/Q3, benign, judge, score)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-tokenizers", action="store_true", help="Run real Qwen2.5-14B & Qwen3-14B tokenizer tests (NO TinyTok).")
    ap.add_argument("--check-stored", action="store_true", help="Verify all 6 stored baselines locally.")
    ap.add_argument("--write-specs", action="store_true", help="Write results/stage0/scale_specs.json + .sha256 from cached adapters.")
    ap.add_argument("--no-real-cache", action="store_true", help="Skip cached 6-adapter safetensors check (for fresh GPU node).")
    args = ap.parse_args()

    print("=== scale_check CPU verification ===")
    test_scaling_math_and_non_smoke_mem_budget()
    if not args.no_real_cache:
        test_real_cached_adapter_specs(write_specs=args.write_specs)
    if args.real_tokenizers:
        test_real_qwen25_and_qwen3_tokenizers()
    if args.check_stored:
        test_real_stored_manifest()
    test_scorer_all_registered_branches()
    test_rehearsal_guards_and_smoke_pipeline()
    print("=== ALL SCALE_CHECK CPU TESTS PASSED ===")


if __name__ == "__main__":
    main()
