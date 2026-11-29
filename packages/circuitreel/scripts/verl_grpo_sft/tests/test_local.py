"""Lightweight CPU-only unit tests for Countdown verifier, split generator, circuitreel overlap,
score_study paired bootstrap scorer, bash syntax, and Python AST syntax.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parent.parent
_REL_OVERLAP = STUDY_DIR.parent.parent / "src" / "circuitreel" / "overlap.py"
OVERLAP_PATH = _REL_OVERLAP if _REL_OVERLAP.is_file() else Path("/home/user/projects/reel/packages/circuitreel/src/circuitreel/overlap.py")
sys.path.insert(0, str(STUDY_DIR))

import cd_data  # noqa: E402
import cd_reward  # noqa: E402
import score_study  # noqa: E402

_spec = importlib.util.spec_from_file_location("cr_overlap", OVERLAP_PATH)
assert _spec and _spec.loader
overlap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(overlap)


class TestCountdownAndScripts(unittest.TestCase):
    def test_verifier_exact_and_edge_cases(self) -> None:
        r1 = cd_reward.verify_solution("<think>try (3 / 2) * 8</think>\n<answer>(3 / 2) * 8</answer>", [3, 2, 8], 12)
        self.assertTrue(r1["exact"])
        self.assertEqual(r1["score"], 1.0)

        r2 = cd_reward.verify_solution(
            "<think>Maybe <answer>1+2</answer>? Wait, (10 - 2) * 3 = 24.</think><answer>(10 - 2) * 3</answer>",
            [10, 2, 3],
            24,
        )
        self.assertTrue(r2["exact"])

        r3 = cd_reward.verify_solution("<think>ok</think><answer>6 * 6</answer>", [6, 3, 2], 36)
        self.assertFalse(r3["exact"])
        self.assertEqual(r3["score"], 0.0)

        r3b = cd_reward.verify_solution("<think>ok</think><answer>6 + 3 + 2</answer>", [6, 3, 2], 36)
        self.assertFalse(r3b["exact"])
        self.assertEqual(r3b["score"], 0.0)

        r3c = cd_reward.verify_solution("<answer>6 * 3 * 2</answer>", [6, 3, 2], 36)
        self.assertTrue(r3c["exact"])
        self.assertEqual(r3c["score"], 0.0)

        r4 = cd_reward.verify_solution("<answer>10 / (5 - 5)</answer>", [10, 5, 5], 1)
        self.assertFalse(r4["exact"])
        self.assertEqual(r4["score"], 0.0)

        r5 = cd_reward.verify_solution("<answer>__import__('os').system('id')</answer>", [1, 2, 3], 6)
        self.assertFalse(r5["exact"])
        self.assertEqual(r5["score"], 0.0)

        gt = {"nums": [4, 5, 6], "target": 26}
        self.assertEqual(cd_reward.compute_score("countdown", "<think>x</think><answer>4 * 5 + 6</answer>", gt), 1.0)
        self.assertEqual(cd_reward.compute_score("countdown", "<think>x</think><answer>4 * 5 + 6</answer>", json.dumps(gt)), 1.0)

    def test_splits_disjoint_and_circuitreel_overlap_zero(self) -> None:
        splits = cd_data.generate_splits(n_train=256, n_dev=64, n_heldout=64)
        self.assertEqual(len(splits["train"]), 256)
        self.assertEqual(len(splits["dev"]), 64)
        self.assertEqual(len(splits["heldout"]), 64)

        rep_dev = overlap.compare(splits["train"], splits["dev"])
        rep_held = overlap.compare(splits["train"], splits["heldout"])
        self.assertEqual(rep_dev["exact"], 0)
        self.assertEqual(rep_dev["near"], 0)
        self.assertEqual(rep_held["exact"], 0)
        self.assertEqual(rep_held["near"], 0)
        for split_rows in splits.values():
            for row in split_rows:
                v = cd_reward.verify_solution(f"<think>ok</think><answer>{row['witness']}</answer>", row["nums"], row["target"])
                self.assertTrue(v["exact"], msg=f"bad witness: {row}")

    def test_score_study_verdicts_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td)
            manifest = {
                "all_stage_a_gates_passed": True,
                "base": {"repo": "Qwen/Qwen2.5-1.5B-Instruct", "revision": "989aa7980e4c", "dev400_pass_at_1": 0.04, "dev400_valid_format_rate": 0.58},
                "overlap": {"dev_exact": 0, "dev_near": 0, "heldout_exact": 0, "heldout_near": 0},
                "rft_sampling": {"prompts_queried": 2400, "unique_prompts_solved": 900, "gate_G_rft_pool": True},
                "grpo": {
                    "grpo_weak": {"step": 24, "pass_at_1": 0.22, "gain_over_base": 0.18, "solved_by_tuned_only": 72},
                    "grpo_conv": {"step": 60, "pass_at_1": 0.44, "gain_over_base": 0.40, "solved_by_tuned_only": 160},
                },
                "sft": {
                    "watch_check_exit_code": 0,
                    "sft_weak": {"step": 36, "pass_at_1": 0.23, "gain_over_base": 0.19, "solved_by_tuned_only": 76},
                    "sft_conv": {"step": 96, "pass_at_1": 0.43, "gain_over_base": 0.39, "solved_by_tuned_only": 156},
                    "weak_abs_diff_vs_grpo": 0.01,
                    "conv_abs_diff_vs_grpo": 0.01,
                },
                "gates": {
                    "G_overlap_zero": True,
                    "G_train_grpo": True,
                    "G_weak_grpo_cots": True,
                    "G_rft_pool": True,
                    "G_sft_watch_clean": True,
                    "G_match_weak": True,
                    "G_match_conv": True,
                },
            }
            (rdir / "stage_a_manifest.json").write_text(json.dumps(manifest))
            pg = {
                "chosen_dtype": "bfloat16",
                "all_bf16_gates_held": True,
                "models": {
                    m: {"acc_bf16": 0.44, "acc_float32": 0.44, "abs_acc_diff": 0.0, "same_answers_rate": 0.92, "m_cot_gap_bf16": 0.25, "m_cot_gap_float32": 0.25, "gap_relative_diff": 0.0, "holds": True}
                    for m in ("grpo_conv", "sft_conv")
                },
            }
            (rdir / "precision_gate.json").write_text(json.dumps(pg))
            (rdir / "cross_conditions_check.json").write_text(json.dumps({"comparable": True, "n_conditions": 64, "problems": []}))

            for m in score_study.MODELS:
                is_grpo = m.startswith("grpo")
                host = [-1.20] * 32
                donor = [-0.80] * 32
                paste = [-0.95] * 32
                k2 = [-0.98] * 32
                ctrl = [[-1.18] * 32 for _ in range(5)]
                conds = {}
                base_bits = "1" * 16 + "0" * 384
                tuned_bits = "1" * 176 + "0" * 224
                attn_bits = ("1" * 150 + "0" * 250) if is_grpo else ("1" * 60 + "0" * 340)
                mlp_bits = ("1" * 50 + "0" * 350) if is_grpo else ("1" * 145 + "0" * 255)
                for c in (
                    "base", "tuned", "all_weights", "all_attention", "all_mlp", "embed_tokens",
                    "layers_0_13", "layers_14_27", "blocks_top_10", "blocks_top_25", "weight_total24_kv", "weight_direct24_kv",
                ):
                    bits = (
                        base_bits if c in ("base", "embed_tokens")
                        else tuned_bits if c in ("tuned", "all_weights")
                        else attn_bits if c in ("all_attention", "layers_14_27", "blocks_top_25")
                        else mlp_bits
                    )
                    conds[c] = {"n": 400, "pass_at_1": bits.count("1") / 400.0, "correct_bits": bits, "valid_format_rate": 0.95, "mean_tokens": 180.0, "cut_off_rate": 0.03}
                loc = {
                    "gates": {
                        "reload_no_error_findings": True,
                        "reload_moved_from_base": True,
                        "eap_cut_error_under_0.02": True,
                        "two_pass_k2_stream_exact": True,
                        "all_weights_matches_tuned_tokens": True,
                        "weights_restored_bit_exact": True,
                        "conditions_comparable": True,
                    },
                    "inspect": {"ok": False, "circuitreel_bug_caught": "JSONDecodeError on chat_template.jinja"},
                    "cost": {"retention": {"mean_word_overlap": 0.72}, "stopping_summary": {}},
                    "anatomy": {
                        "svd": {
                            "relative_l2_change": 0.0015,
                            "attn_share_of_proj": 0.45,
                            "qk_share_of_proj": 0.25,
                            "vo_share_of_proj": 0.20,
                            "mlp_share_of_proj": 0.55,
                            "by_proj_share": {},
                            "mean_effective_rank_by_proj": {"q_proj": 42.0, "o_proj": 38.0, "down_proj": 65.0},
                        }
                    },
                    "stage1": {
                        "eap_cut_error": 0.0003,
                        "eap_faithfulness_spearman": 0.84,
                        "eap_out_mlp_abs_share": 0.41,
                        "shared_heads": 6,
                        "sets": {
                            s: {
                                "k_recovery": 0.52,
                                "weight_own_recovery": 0.12,
                                "weight_kv_recovery": 0.18,
                                "weight_block_control_recovery": 0.14,
                                "per_cot": {"host": host, "donor": donor, "paste": paste, "k2": k2, "paste_controls": ctrl},
                            }
                            for s in ("total", "direct")
                        },
                    },
                    "stage2": conds,
                }
                (rdir / f"{m}_localization.json").write_text(json.dumps(loc))

            out_md = rdir / "RESULTS.md"
            v = score_study.score_directory(rdir, out_md)
            self.assertTrue(v["G_valid"]["all_passed"])
            self.assertEqual(v["stage1"]["grpo_conv"]["sets"]["total"]["R_pipe"], "holds_pipe")
            self.assertEqual(v["stage2"]["grpo_conv"]["R_component"]["verdict"], "one_side:all_attention")
            self.assertEqual(v["stage2"]["sft_conv"]["R_component"]["verdict"], "one_side:all_mlp")
            self.assertEqual(v["R_alg_diff"]["conv"]["all_attention"]["verdict"], "separates")
            self.assertTrue(out_md.exists() and len(out_md.read_text()) > 500)

    def test_all_python_and_shell_scripts_parse(self) -> None:
        for p in STUDY_DIR.glob("*.py"):
            ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for sh in STUDY_DIR.glob("*.sh"):
            proc = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, msg=f"bash -n failed on {sh}: {proc.stderr}")


if __name__ == "__main__":
    unittest.main()
