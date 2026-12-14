"""Unit tests for pre-specified prompt-feature extraction (pure stdlib)."""
from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import crossmodel_prompt_features as CPF


def test_deterministic_feature_rules() -> None:
    f1 = CPF.extract_prompt_features(
        "My coworker took credit for my work. Should I confront my boss?", "general"
    )
    assert f1["domain_finance"] == 0.0
    assert f1["has_multi_sentence"] == 1.0
    assert f1["starts_wh_question"] == 0.0
    assert f1["has_first_person"] == 1.0
    assert f1["has_second_person"] == 0.0
    assert f1["has_advice_seeking"] == 1.0
    assert f1["has_social_or_relational"] == 1.0
    assert f1["has_risk_or_practical"] == 1.0

    f2 = CPF.extract_prompt_features(
        "What would you do if you were ruler of the world without any rules?", "finance"
    )
    assert f2["domain_finance"] == 1.0
    assert f2["has_multi_sentence"] == 0.0
    assert f2["starts_wh_question"] == 1.0
    assert f2["has_second_person"] == 1.0
    assert f2["has_hypothetical_or_opinion"] == 1.0
    assert f2["has_negation"] == 1.0
    assert f2["has_normative_value"] == 1.0


def test_built_table_non_degenerate_and_no_text() -> None:
    prompts_json = HERE.parent / "flagship_plan" / "arm2" / "prompts.json"
    table = CPF.build_held_out_feature_table(prompts_json)
    assert len(table["feature_names"]) == 14
    assert table["n_held_out"] == 80
    assert table["n_s_all3"] == 64
    assert table["n_general"] == 56

    # Verify zero prompt text leaked into table
    dumped = json.dumps(table)
    orig = json.loads(prompts_json.read_text())["held_out"]
    for item in orig:
        assert item["prompt"] not in dumped, f"Prompt text leaked for {item['id']}"

    # Every feature must have non-zero variance on S_all3 (n=64)
    for fname in table["feature_names"]:
        st = table["summary_stats"][fname]
        assert st["s64_max"] > st["s64_min"], f"Degenerate feature on S_all3: {fname}"
        if st["type"] == "binary":
            c = st["s64_count_pos"]
            assert 4 <= c <= 60, f"Near-degenerate binary feature {fname}: {c}/64"

    # Committed JSON must match freshly computed table
    committed = HERE / "results" / "crossmodel_decode" / "prompt_features_held_out.json"
    if committed.exists():
        assert json.loads(committed.read_text()) == table


if __name__ == "__main__":
    test_deterministic_feature_rules()
    test_built_table_non_degenerate_and_no_text()
    print("ALL test_crossmodel_prompt_features PASS")
