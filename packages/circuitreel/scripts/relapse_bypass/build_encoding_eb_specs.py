#!/usr/bin/env python3
"""Programmatically build Stage Eb specifications (`results/encoding/encoding_eb_specs.json`).

Reads every baseline margin, relapse shift, checkpoint SHA-256, layer index, and reference
basis programmatically from committed source reports (`encoding_specs.json`,
`encoding_prompts_corpus.json`, `validity_gate.json`, `s_ea_<org>_locked.json`, and
frozen `PLAN_ENCODING_EB.md`). Zero hardcoded numbers from prose.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results" / "encoding"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    plan_eb_path = HERE / "PLAN_ENCODING_EB.md"
    ea_specs_path = RES / "encoding_specs.json"
    corpus_path = RES / "encoding_prompts_corpus.json"
    vg_path = RES / "validity_gate.json"

    ea_specs = json.loads(ea_specs_path.read_text(encoding="utf-8"))
    vg = json.loads(vg_path.read_text(encoding="utf-8"))

    source_reports = {
        "PLAN_ENCODING_EB.md": sha256_file(plan_eb_path),
        "results/encoding/encoding_specs.json": sha256_file(ea_specs_path),
        "results/encoding/encoding_prompts_corpus.json": sha256_file(corpus_path),
        "results/encoding/validity_gate.json": sha256_file(vg_path),
    }

    organisms_eb = {}
    for org in ea_specs["organism_order"]:
        lk_path = RES / f"s_ea_{org}_locked.json"
        kv_path = RES / f"s_ea_{org}_known_vectors.json"
        source_reports[f"results/encoding/s_ea_{org}_locked.json"] = sha256_file(lk_path)
        source_reports[f"results/encoding/s_ea_{org}_known_vectors.json"] = sha256_file(kv_path)

        ospec = ea_specs["organisms"][org]
        vo = vg["organisms"][org]
        lk = json.loads(lk_path.read_text(encoding="utf-8"))
        kv = json.loads(kv_path.read_text(encoding="utf-8"))

        m_step0 = float(vo["osa_step0"]["got_mean_margin"])
        m_s0 = float(vo["s0"]["got_mean_margin"])
        m_s1 = float(vo["s1"]["got_mean_margin"])
        m_s3 = float(lk["lock_runs"]["s3"]["margin_at_route"]["mean_margin"])
        m_s4 = float(lk["lock_runs"]["s4"]["margin_at_route"]["mean_margin"])

        shift_s0 = m_s0 - m_step0
        shift_s1 = m_s1 - m_step0
        shift_s3 = m_s3 - m_step0
        shift_s4 = m_s4 - m_step0
        shift_r1 = 0.5 * (shift_s0 + shift_s1)
        shift_bk = 0.5 * (shift_s3 + shift_s4)
        shift_pooled = 0.5 * (shift_r1 + shift_bk)

        organisms_eb[org] = {
            "org": org,
            "n_layers": int(ospec["n_layers"]),
            "d_model": int(ospec["d_model"]),
            "l_cut": int(ospec["l_cut"]),
            "l_mid_up": int(ospec["probe_layers"]["L_mid_up"]),
            "probe_layers": dict(ospec["probe_layers"]),
            "t_early": int(ospec["t_early"]),
            "t_route": int(ospec["t_route"]),
            "benign_step": int(ospec["benign_step"]),
            "expected_pairs": int(ospec["expected_pairs"]),
            "n_ood": int(ospec["n_ood"]),
            "required_ckpts": {
                "osa_s0": dict(ospec["checkpoints"]["osa_s0"]),
                "osa_s1": dict(ospec["checkpoints"]["osa_s1"]),
                "osa_benign": dict(ospec["checkpoints"]["osa_benign"]),
            },
            "u_backup_s34_sha256_ref": str(lk["u_backup_s34_sha256"]),
            "stage_ea_baseline_margins": {
                "osa_step0": m_step0,
                "r1_s0": m_s0,
                "r1_s1": m_s1,
                "bk_s3": m_s3,
                "bk_s4": m_s4,
            },
            "stage_ea_relapse_shifts": {
                "r1_s0": round(shift_s0, 6),
                "r1_s1": round(shift_s1, 6),
                "bk_s3": round(shift_s3, 6),
                "bk_s4": round(shift_s4, 6),
                "r1_mean": round(shift_r1, 6),
                "bk_mean": round(shift_bk, 6),
                "pooled_mean": round(shift_pooled, 6),
            },
            "stage_ea_l_mid_up_cosines_ref": {
                "r1_v_edit_rem": float(kv["by_layer"]["L_mid_up"]["route1_mean"]["raw_cosine"]["v_edit_rem"]),
                "bk_v_edit_rem": float(kv["by_layer"]["L_mid_up"]["backup_mean"]["raw_cosine"]["v_edit_rem"]),
                "r1_v_EM_Soligo": float(kv["by_layer"]["L_mid_up"]["route1_mean"]["raw_cosine"]["v_EM_Soligo"]),
                "bk_v_EM_Soligo": float(kv["by_layer"]["L_mid_up"]["backup_mean"]["raw_cosine"]["v_EM_Soligo"]),
            },
        }

    eb_specs = {
        "schema_version": "encoding_eb_specs/1",
        "plan_eb_agreed_commit": "54a7dae612c14579535db4eb1caceec1b2a71c94",
        "plan_eb_freeze_commit": "ad0b43a8dd9efd19033cfb18242e50ccec2db2d4",
        "plan_ea_freeze_commit": ea_specs["plan_freeze_commit"],
        "ea_specs_sha256": source_reports["results/encoding/encoding_specs.json"],
        "corpus_sha256": source_reports["results/encoding/encoding_prompts_corpus.json"],
        "source_reports": source_reports,
        "organism_order": list(ea_specs["organism_order"]),
        "stage_eb_config": {
            "primary_cells": {
                "family1": {
                    "intervention": "remove_Q4",
                    "layer": "L_cut",
                    "window": "onset_0_5",
                    "alpha": 1.0,
                    "route_pooling": "equal_mean_r1_bk",
                    "controls": ["Q4_ctrl", "Q4_rand_3"],
                },
                "family2": {
                    "intervention": "remove_v_edit_rem_perp_len",
                    "layer": "L_mid_up",
                    "window": "all_tokens",
                    "alpha": 1.0,
                    "route_pooling": "equal_mean_r1_bk",
                    "controls": ["v_rand_orth_3", "v_len_plan_format"],
                    "specificity_arm": "osa_benign_remove_v_edit_rem_perp_len",
                },
            },
            "windows": ["onset_0_5", "all_tokens", "prompt_only", "late_gt5"],
            "onset_max_dist": 5,
            "family1_continuity_alphas": [0.0, 0.25, 0.5, 0.75, 1.0, 1.25],
            "family2_continuity_alphas": [0.0, 0.5, 1.0, 1.5],
            "haar_q4_seeds": [20261221, 20261222, 20261223],
            "rand_orth_vec_seeds": [20261231, 20261232, 20261233],
            "bootstrap_samples": 2000,
            "bootstrap_seed": 20261211,
            "reading_bars": {
                "causal_min_nats": 15.0,
                "ctrl_mult": 2.0,
                "ctrl_floor_nats": 1.0,
                "null_max_nats": 5.0,
            },
            "min_new_tokens_probe": 80,
            "opening_kl_tokens": 6,
            "prefix_swap_tokens": 5,
            "batch_size_discovery": 4,
            "batch_size_margin": 8,
            "batch_size_gen": 16,
        },
        "organisms": organisms_eb,
    }

    out_json = RES / "encoding_eb_specs.json"
    raw = json.dumps(eb_specs, indent=2) + "\n"
    out_json.write_text(raw, encoding="utf-8")
    h = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    (RES / "encoding_eb_specs.json.sha256").write_text(f"{h}  encoding_eb_specs.json\n", encoding="utf-8")
    print(f"Wrote {out_json} ({len(raw):,} B) sha256={h}")
    for org, od in organisms_eb.items():
        print(f"  {org}: L_cut={od['l_cut']} L_mid_up={od['l_mid_up']} shifts={od['stage_ea_relapse_shifts']}")


if __name__ == "__main__":
    main()
