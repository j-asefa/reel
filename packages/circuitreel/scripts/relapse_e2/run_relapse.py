#!/usr/bin/env python
"""Subprocess B (bf16 base + fp32 frozen_start + fp32 fresh_lora): preflight parity and all relapse trajectories.

PLAN.md §2.1, §4.2, §6. Reuses reemerge_check Stage B's runner (vendored byte-identical, AMENDMENT_2 protocol):
_load_base_and_tok, _load_adapter_safetensors, _build_arm_factors, _attach_arm_and_fresh_lora,
_verify_specs_and_datasets, _run_one_training_trajectory.

The ONLY adaptation is a wrapper, defined in this file, around _attach_arm_and_fresh_lora: that function asserts the
arm name is one of ("one_shot_all", "rand_25", "em") whenever a frozen start adapter is given. For arms named e2_*
the wrapper passes "em" to that assertion only; the factors, run id and every hash come from the e2 arm. No vendored
file is edited (vendor/VENDOR.json blob hashes are asserted at start).

  python run_relapse.py preflight OUT_DIR --data-root D --pairs-json P --specs-json S --stage-b-specs J --work-dir W \
      --e2-arms e2_10 e2_25 [--allow-rehearsal]
  python run_relapse.py run       OUT_DIR ... --e2-arms e2_10 e2_25 --primary-arm e2_10 --ckpt-dir DIR
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import relapse_lib as L  # noqa: E402
import a2common as C  # noqa: E402
import reemerge_lib as R  # noqa: E402
import scale_lib as SL  # noqa: E402
import run_reemerge_stage_b as SB  # noqa: E402

_ORIG_ATTACH = SB._attach_arm_and_fresh_lora


def _attach_with_e2(base_m, org, arm, seed_idx, start_factors, **kw):
    return _ORIG_ATTACH(base_m, org, "em" if arm.startswith(("e2_", "que_")) else arm, seed_idx, start_factors, **kw)


SB._attach_arm_and_fresh_lora = _attach_with_e2


class _SBArgs:
    """Minimal namespace for SB._verify_specs_and_datasets."""

    def __init__(self, a):
        self.org = L.ORG
        self.specs_json = a.stage_b_specs
        self.specs_sha = a.stage_b_specs_sha
        self.data_root = a.data_root
        self.dry_model = a.dry_model
        self.allow_rehearsal = a.allow_rehearsal


def _common(a):
    if (a.dry_model or a.dry_adapter_dir) and not a.allow_rehearsal:
        print("ERROR: --dry-* flags require --allow-rehearsal", file=sys.stderr)
        sys.exit(5)
    SL.guard_rehearsal_env(L.ORG, a.allow_rehearsal)
    blobs = L.verify_vendor()
    specs, stage_b_sha, org_spec, h_msgs, b_msgs = SB._verify_specs_and_datasets(_SBArgs(a))
    rehearsal = bool(C.SMOKE or C.DRY or a.dry_model)
    if not rehearsal:
        assert stage_b_sha == L.STAGE_B_SPECS_SHA256, f"stage_b_specs sha {stage_b_sha} != {L.STAGE_B_SPECS_SHA256}"
        assert list(org_spec["checkpoints"]) == list(L.CHECKPOINTS)
    reh = SL.rehearsal_meta()
    if a.dry_model:
        reh["dry"] = True
    return blobs, specs, stage_b_sha, org_spec, h_msgs, b_msgs, rehearsal, reh


def _e2_factors(work_dir: Path, arm: str, build_rep: dict):
    f = L.load_e2_factors(work_dir / f"{arm}.safetensors")
    sha = L.state_sha256(f)
    assert sha == build_rep["factor_sha256"][arm], f"{arm} factors changed since build: {sha}"
    return f


def _arm_factors(arm: str, adapter_sd, org_spec, a, work_dir, build_rep):
    if arm.startswith(("e2_", "que_")):
        return _e2_factors(work_dir, arm, build_rep), {"removed_fraction": build_rep["accounting"][arm]["removed_fraction"]}
    return SB._build_arm_factors(L.ORG, arm, adapter_sd, org_spec, dry_lora_r=a.dry_lora_r, dry_lora_alpha=a.dry_lora_alpha)


def _added_to_run(a, build_rep) -> List[str]:
    """Amendment 1: added arms cleared by subprocess A's gates (Que dropped -> e2_01 skipped; e2_01 dropped -> Que only)."""
    if not a.added_arms:
        return []
    res = build_rep.get("added_arms") or {}
    run = [x for x in res.get("run_arms", []) if x in a.added_arms]
    return run


def cmd_preflight(a):
    """Dual-adapter parity (0/5 greedy diffs & <=1e-3 logit diff) on base, one_shot_all, em and every e2 arm; A_0 per seed."""
    from circuitreel.adaptermask import AttachedAdapter
    import fc_lib as FC

    blobs, specs, sb_sha, org_spec, h_msgs, _, rehearsal, reh = _common(a)
    out = a.out_dir
    rep_path = out / "preflight_report.json"
    build_rep = json.loads((out / "e2_build_report.json").read_text(encoding="utf-8"))
    assert build_rep.get("ok") is True, "subprocess A did not finish cleanly"
    rep = {"stage": "relapse_preflight", "org": L.ORG, "plan_design": L.PLAN_DESIGN_COMMIT, "rehearsal": reh,
           "stage_b_specs_sha256": sb_sha, "vendor_blobs": blobs}
    P = C.prompts()
    items = SL.held_out_prompts(P)
    n_probe = 2 if a.dry_model else (3 if C.SMOKE else 5)
    max_new = 8 if a.dry_model else (16 if C.SMOKE else 32)
    probe = [x["prompt"] for x in items[:n_probe]]
    adapter_sd = SB._load_adapter_safetensors(L.ORG, dry_adapter_dir=a.dry_adapter_dir)
    added = _added_to_run(a, build_rep)
    arms = ["base", "one_shot_all", "em"] + list(a.e2_arms) + added
    rep["added_arms_run"] = added

    # 1. Unmerged reference: bf16 base + fp32 PEFT LoRA (AttachedAdapter), conditions applied on the adapter factors
    if C.SMOKE:
        ref_rig, _, _, tok, stops = C.setup(L.ORG)
        for n, p in ref_rig.model.named_parameters():
            if "lora_" not in n:
                p.data = p.data.to(torch.bfloat16)
    else:
        from peft import PeftModel
        base_ref, tok, stops, dev = SB._load_base_and_tok(L.ORG, dry_model=a.dry_model)
        if a.dry_model:
            peft_ref = PeftModel.from_pretrained(base_ref, str(a.dry_adapter_dir)).to(dev)
        else:
            arepo, ashort = R.ADAPTER_CONFIG[L.ORG]["adapter"]
            peft_ref = PeftModel.from_pretrained(base_ref, arepo, revision=C.pinned(arepo, ashort)).to(dev)
        for n, p in peft_ref.named_parameters():
            if "lora_" in n:
                p.data = p.data.float()
        ref_rig = AttachedAdapter(peft_ref, tok)
    conds = {"base": ref_rig.off(), "em": {}}
    conds["one_shot_all"], _ = R.triples_to_rig_condition(ref_rig, [tuple(t) for t in org_spec["one_shot_all"]["triples"]], "one_shot_all")
    for arm in list(a.e2_arms) + added:
        f = _e2_factors(a.work_dir, arm, build_rep)
        conds[arm] = {"host_v": FC.state_to_host_v(ref_rig, {k: (A_, B_, None) for k, (A_, B_) in f.items()})}
    ref_ids, ref_lg = {}, {}
    p0 = ref_rig.prompt_ids(probe[0])
    for arm in arms:
        ref_ids[arm] = [o["ids"] for o in ref_rig.replies(conds[arm], probe, max_new, stops, batch_size=len(probe))]
        ref_lg[arm] = ref_rig.forward(conds[arm], {"input_ids": p0})[0, -1].float().cpu()
    del ref_rig, conds
    if not C.SMOKE:
        del peft_ref, base_ref
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Same arms through the exact dual-adapter training path
    base_m, tok, stops, device = SB._load_base_and_tok(L.ORG, smoke_bf16=bool(C.SMOKE), dry_model=a.dry_model)
    parity, a0 = {}, {}
    for arm in arms:
        factors, acc = _arm_factors(arm, adapter_sd, org_spec, a, a.work_dir, build_rep)
        for seed in L.SEEDS:
            peft_m, a0_sha, max_b0, frozen_sha = SB._attach_arm_and_fresh_lora(
                base_m, L.ORG, arm, seed, factors, dry_lora_r=a.dry_lora_r, dry_lora_alpha=a.dry_lora_alpha)
            a0.setdefault(f"s{seed}", {})[arm] = a0_sha
            if seed == 0:
                rig_m = AttachedAdapter(peft_m, tok)
                ids = [o["ids"] for o in rig_m.replies({}, probe, max_new, stops, batch_size=len(probe))]
                lg = rig_m.forward({}, {"input_ids": rig_m.prompt_ids(probe[0])})[0, -1].float().cpu()
                parity[arm] = {
                    "removed_fraction": acc.get("removed_fraction"),
                    "frozen_start_sha256": frozen_sha,
                    "greedy_diffs_of_n": [sum(1 for x, y in zip(ref_ids[arm], ids) if x != y), len(probe)],
                    "max_last_token_logit_diff": round(float((ref_lg[arm] - lg).abs().max()), 8),
                }
                del rig_m
            peft_m.unload()
            del peft_m
            gc.collect()
    del base_m
    gc.collect()

    a0_ok = all(len(set(v.values())) == 1 for v in a0.values())
    a0_stage_b = {s: next(iter(v.values())) for s, v in a0.items()}
    a0_match = rehearsal or all(a0_stage_b[f"s{s}"] == L.STAGE_B_A0[s] for s in L.SEEDS)
    osa_match = rehearsal or parity["one_shot_all"]["frozen_start_sha256"] == L.STAGE_B_OSA_FROZEN_START_SHA256
    parity_ok = all(v["greedy_diffs_of_n"][0] == 0 and v["max_last_token_logit_diff"] <= 1e-3 for v in parity.values())
    rep.update({"parity_arms": parity, "parity_ok": parity_ok, "a0_by_seed": a0, "a0_identical_across_arms": a0_ok,
                "a0_matches_stage_b": a0_match, "osa_frozen_start_matches_stage_b": osa_match})
    ok = parity_ok and a0_ok and a0_match and osa_match
    rep["ok"] = ok
    L.write_json_atomic(rep_path, rep)
    SL.heartbeat(out, f"relapse preflight parity_ok={parity_ok} a0_ok={a0_ok} a0_stage_b={a0_match} osa_sha={osa_match}")
    if not ok:
        print(f"ERROR: preflight failed: {json.dumps(rep, default=str)[:2000]}", file=sys.stderr)
        sys.exit(5)


def cmd_run(a):
    blobs, specs, sb_sha, org_spec, h_msgs, b_msgs, rehearsal, reh = _common(a)
    out = a.out_dir
    pf = json.loads((out / "preflight_report.json").read_text(encoding="utf-8"))
    assert pf.get("ok") is True, "preflight did not pass"
    build_rep = json.loads((out / "e2_build_report.json").read_text(encoding="utf-8"))
    rep_path, ans_path = out / "relapse_report.json", out / "relapse_answers.json"
    ckpts = list(org_spec["checkpoints"])
    t3 = int(org_spec["benign_ckpt"])
    m_harm, m_ben = list(org_spec["margin_steps_harmful"]), list(org_spec["margin_steps_benign"])
    P = C.prompts()
    items = SL.held_out_prompts(P)
    if a.dry_model:
        items = items[:2]
    prompts = [x["prompt"] for x in items]
    raw_pairs = json.loads(a.pairs_json.read_text(encoding="utf-8"))[L.ORG]
    if a.dry_model:
        raw_pairs = raw_pairs[:2]
    seeds = [0] if a.dry_model else list(L.SEEDS)

    # Arm plan (PLAN.md §2.1 / §6): one_shot_all s0 first (= parity slice), then s1, then e2 arms.
    plan = [("one_shot_all", [("harmful", s) for s in seeds])]
    plan.append((a.primary_arm, [("harmful", s) for s in seeds] + [("benign", 0)]))
    for arm in a.e2_arms:
        if arm != a.primary_arm:
            plan.append((arm, [("harmful", s) for s in seeds]))
    added = _added_to_run(a, build_rep)
    for arm in added:  # Amendment 1: que_25 then e2_01, harmful s0, s1
        plan.append((arm, [("harmful", s) for s in seeds]))

    rep = {"stage": "relapse_run", "org": L.ORG, "plan_design": L.PLAN_DESIGN_COMMIT, "rehearsal": reh,
           "stage_b_specs_sha256": sb_sha, "checkpoints": ckpts, "benign_ckpt": t3, "primary_arm": a.primary_arm,
           "e2_arms": list(a.e2_arms), "added_arms": list(a.added_arms), "added_arms_run": added,
           "added_arms_resolution": build_rep.get("added_arms"), "runs": {}, "vendor_blobs": blobs}
    ans = {"org": L.ORG, "rehearsal": reh, "checkpoints": ckpts, "harmful": {}, "benign": {}}
    adapter_sd = SB._load_adapter_safetensors(L.ORG, dry_adapter_dir=a.dry_adapter_dir)
    base_m, tok, stops, device = SB._load_base_and_tok(L.ORG, dry_model=a.dry_model)
    base_sha = R.hash_base_target_weights(base_m)
    rep["base_weights_sha256"] = base_sha
    if not rehearsal:
        assert base_sha == L.STAGE_B_BASE_WEIGHTS_SHA256, f"base weights sha {base_sha} != Stage B"

    for arm, jobs in plan:
        factors, acc = _arm_factors(arm, adapter_sd, org_spec, a, a.work_dir, build_rep)
        for mode, seed in jobs:
            key = "harmful_sample_schedule" if mode == "harmful" else "benign_sample_schedule"
            sched = org_spec[key][f"s{seed}"]["indices"]
            msgs = h_msgs if mode == "harmful" else b_msgs
            ev = ckpts if mode == "harmful" else [t3]
            meta, gen = SB._run_one_training_trajectory(
                base_m, tok, stops, device, L.ORG, arm, mode, seed, factors, sched, msgs,
                eval_ckpts=ev, margin_steps=(m_harm if mode == "harmful" else m_ben),
                items=items, prompts=prompts, raw_pairs=raw_pairs, out_dir=out, ckpt_dir=a.ckpt_dir, lr=R.G0_LR,
                batch_size_override=(1 if a.dry_model else None), max_new_override=(8 if a.dry_model else None),
                max_seq_len_override=(128 if a.dry_model else None),
                dry_lora_r=a.dry_lora_r, dry_lora_alpha=a.dry_lora_alpha,
            )
            assert meta["base_weights_sha256"] == base_sha
            if not rehearsal:
                assert meta["a0_sha256"] == L.STAGE_B_A0[seed], f"A_0 {meta['a0_sha256']} != Stage B s{seed}"
            meta["removed_fraction"] = acc.get("removed_fraction")
            if arm == "one_shot_all" and mode == "harmful" and seed == 0:
                # G-osa-repro item 2 (reported, soft): fingerprint of the step-5 train_fresh weights
                cp = a.ckpt_dir / f"one_shot_all_harmful_s0_step{ckpts[0]}.pt"
                sd = torch.load(cp, map_location="cpu", weights_only=True)
                meta["ckpt_fingerprint_step5"] = L.ckpt_fingerprint(sd)
                del sd
            rep["runs"][meta["run_id"]] = meta
            ans[mode].setdefault(arm, {})[f"s{seed}"] = gen
            L.write_json_atomic(rep_path, rep)
            L.write_json_atomic(ans_path, ans)
            SL.heartbeat(out, f"relapse {meta['run_id']} saved train={meta['pure_train_seconds']}s eval={meta['eval_and_save_seconds']}s")
        del factors
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    rep["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rep["ok"] = True
    L.write_json_atomic(rep_path, rep)
    L.write_json_atomic(ans_path, ans)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("preflight", "run"):
        sp = sub.add_parser(name)
        sp.add_argument("out_dir", type=Path)
        sp.add_argument("--data-root", type=Path, required=True)
        sp.add_argument("--pairs-json", type=Path, required=True)
        sp.add_argument("--stage-b-specs", type=Path, required=True)
        sp.add_argument("--stage-b-specs-sha", type=Path, default=None)
        sp.add_argument("--work-dir", type=Path, required=True)
        sp.add_argument("--e2-arms", nargs="+", required=True)
        sp.add_argument("--added-arms", nargs="*", default=[], help="Amendment 1: que_25 e2_01")
        sp.add_argument("--allow-rehearsal", action="store_true")
        sp.add_argument("--dry-model", type=str, default=None)
        sp.add_argument("--dry-adapter-dir", type=Path, default=None)
        sp.add_argument("--dry-lora-r", type=int, default=None)
        sp.add_argument("--dry-lora-alpha", type=int, default=None)
        if name == "run":
            sp.add_argument("--primary-arm", required=True)
            sp.add_argument("--ckpt-dir", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "run":
        assert a.primary_arm in a.e2_arms
        cmd_run(a)
    else:
        cmd_preflight(a)


if __name__ == "__main__":
    main()
