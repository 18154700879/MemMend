"""Validate table schemas and in-memory rendering without exporting live results."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "extension_tables", ROOT / "scripts/export_propmem_mechanism_extension_tables.py"
)
tables = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tables)


@pytest.fixture
def report():
    """Deliberately synthetic values exist only inside this unit-test fixture."""
    arm = {
        "n_questions": 1986,
        "n_conversations": 10,
        "n_cat1_4": 1540,
        "n_cat5": 446,
        "empty_reference_denominator": 444,
        "nonempty_reference_denominator": 1542,
        "audit": {
            "status": "complete",
            "n_expected": 1986,
            "n_rows": 1986,
            "n_successful": 1986,
            "n_missing": 0,
            "answer_failures": 0,
            "judge_failures": 0,
            "review_request_failures": 0,
        },
        "metrics": dict(zip(tables.METRICS, (0.12345, 0.23456, 0.34567, 0.45678), strict=True)),
        "refusal_counts": {
            "true_positive": 300,
            "false_positive": 100,
            "false_negative": 144,
            "true_negative": 1442,
        },
        "provenance": {"path": "synthetic-only", "sha256": "0" * 64},
    }
    factorials = {}
    for name, (_, order) in tables.FACTORIALS.items():
        factorials[name] = {
            "full_inventory_comparison": True,
            "arm_order": order,
            "arms": order,
            "n_questions": 1986,
            "n_conversations": 10,
            "n_ordinary_qa": 1540,
            "bootstrap": {
                "unit": "paired_whole_conversation",
                "samples": 50000,
                "seed": 20260916,
                "all_four_arms_share_each_resample": True,
            },
            "contrasts": {
                "interaction": {
                    "weights_in_arm_order": [1, -1, -1, 1],
                    "metrics": {
                        key: {
                            "delta": -0.01234,
                            "ci95": [-0.02555, 0.00003],
                            "valid_bootstrap_samples": 50000,
                        }
                        for key in tables.METRICS[:2]
                    },
                }
            },
        }
    return {
        "status": "complete",
        "pending_experiments": [],
        "new_model_calls": 0,
        "independent_test_set": False,
        "bootstrap": {"samples": 50000, "seed": 20260916},
        "variants": {name: copy.deepcopy(arm) for name in tables.EXPECTED_ARMS},
        "factorials": factorials,
    }


def test_score_columns_keep_scoring_scopes_and_counts_distinct(report):
    cells = tables.metric_cells(report["variants"]["P1"])
    assert cells == ["12.35", "23.46", "34.57", "45.68", "300", "100"]
    rendered = tables.render_tables(report)
    assert len(rendered) == 3
    for filename in tables.FILES[:2]:
        value = rendered[filename]
        assert r"Full set\\(1,986)" in value
        assert r"Nemori ordinary QA\\(1,540)" in value
        assert "(/444)" in value and "(/1,542)" in value
        assert r"\fontsize{9}{10.5}\selectfont" in value
        assert r"\begin{tabular*}{5.5in}" in value
        assert r"\resizebox" not in value and r"\scalebox" not in value
        assert value.count("12.35 & 23.46 & 34.57 & 45.68 & 300 & 100") == (
            9 if filename == tables.FILES[0] else 10
        )


def test_interaction_format_uses_percentage_points_and_avoids_negative_zero(report):
    latex = tables.interaction_table(report)
    assert r"$-1.23\;[-2.56,\,+0.00]$" in latex
    assert latex.count(r"$-1.23\;[-2.56,\,+0.00]$") == 6
    assert "95\\%" in latex
    assert tables.percent(-0.0000001, signed=True) == "+0.00"


def test_partial_missing_or_failed_rows_cannot_be_exported(report):
    report["status"] = "partial_diagnostic_only"
    with pytest.raises(ValueError, match="complete formal"):
        tables.render_tables(report)
    report["status"] = "complete"
    report["variants"]["P1"]["audit"]["n_successful"] = 1985
    with pytest.raises(ValueError, match="n_successful"):
        tables.render_tables(report)
    report["variants"]["P1"]["audit"]["n_successful"] = 1986
    del report["variants"]["random_focus"]
    with pytest.raises(ValueError, match="all 18"):
        tables.render_tables(report)


@pytest.mark.parametrize("bad", [True, "0.7", None, float("nan"), float("inf"), 70.0, -0.1])
def test_nonfinite_wrong_scale_or_non_numeric_scores_are_rejected(report, bad):
    report["variants"]["P1"]["metrics"]["nemori_bleu1_cat1_4"] = bad
    with pytest.raises(ValueError):
        tables.validate_report(report)


def test_abstention_denominator_is_reference_emptiness_not_category_five(report):
    report["variants"]["P1"]["empty_reference_denominator"] = 446
    with pytest.raises(ValueError, match="empty_reference_denominator"):
        tables.validate_report(report)
    report["variants"]["P1"]["empty_reference_denominator"] = 444
    report["variants"]["P1"]["refusal_counts"]["false_negative"] = 146
    with pytest.raises(ValueError, match="total 444"):
        tables.validate_report(report)


def test_invalid_factorial_order_or_reversed_interval_is_rejected(report):
    design = report["factorials"]["a19_x_p1"]
    original = design["arm_order"]
    design["arm_order"] = list(reversed(original))
    with pytest.raises(ValueError, match="frozen 00,01,10,11"):
        tables.validate_report(report)
    design["arm_order"] = original
    design["contrasts"]["interaction"]["metrics"]["judge_mean"]["ci95"] = [0.2, -0.2]
    with pytest.raises(ValueError, match="Reversed confidence"):
        tables.validate_report(report)


def test_cli_requires_explicit_destination_before_accessing_results():
    with pytest.raises(SystemExit) as stopped:
        tables.main([])
    assert stopped.value.code == 2


def test_p2_is_in_parallel_group_and_no_new_sota_claim_is_inserted(report):
    rendered = tables.render_tables(report)
    stage = rendered[tables.FILES[0]]
    assert stage.index("Parallel path from A19") < stage.index("P2: restore-only")
    assert "parallel restore-only path from A19" in stage
    for value in rendered.values():
        assert "SOTA" not in value
    evidence = rendered[tables.FILES[1]]
    assert "approximately matches token length" in evidence
    assert "Fixed-proposal counterfactuals" in evidence


def test_incomplete_manifest_is_rejected_before_scores_are_read(tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps({"status": "partial_diagnostic_only", "pending_experiments": ["random_focus"]})
    )
    with pytest.raises(ValueError, match="manifest is incomplete"):
        tables.load_verified_report(tmp_path)


def test_modified_analysis_output_is_rejected_by_frozen_hash(tmp_path):
    outputs = {}
    for name in ("metric_summary.json", "factorial_summary.json", "per_question_metrics.json"):
        path = tmp_path / name
        path.write_text("{}")
        outputs[name] = tables.sha(path)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"status": "complete", "pending_experiments": [], "outputs": outputs})
    )
    (tmp_path / "metric_summary.json").write_text('{"modified": true}')
    with pytest.raises(ValueError, match="Analysis output hash differs: metric_summary.json"):
        tables.load_verified_report(tmp_path)
