"""Verify the extension's estimands, missing-data handling and frozen protocol."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("nltk")
pytest.importorskip("rouge_score")

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "mechanism_extension", ROOT / "scripts/analyze_propmem_mechanism_extension.py"
)
extension = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(extension)
ARMS = ("00", "01", "10", "11")


def rows():
    return [
        {
            "question_id": f"{group}:{index}:digest",
            "sample_id": group,
            "question": f"Question {index}",
            "ground_truth": reference,
            "category": category,
            "predicted": "answer",
            "memeval_f1": 0.0,
            "judge_mean": 0.0,
            "nemori_f1": 0.0 if category != 5 else None,
            "nemori_bleu1": 0.0 if category != 5 else None,
            "refusal": False,
            "empty_reference": not reference,
        }
        for index, (group, category, reference) in enumerate(
            [
                ("long", 1, "cat"),
                ("long", 5, ""),
                ("long", 5, "No"),
                ("short", 4, "dog"),
            ]
        )
    ]


def four_arms():
    return {name: copy.deepcopy(rows()) for name in ARMS}


def test_interaction_preserves_macro_and_question_weighted_estimands():
    scored = four_arms()
    scored["11"][-1].update(memeval_f1=1.0, judge_mean=1.0, nemori_f1=1.0, nemori_bleu1=0.5)
    report = extension.factorial(scored, ARMS, samples=2000)
    effect = report["contrasts"]["interaction"]["metrics"]
    assert effect["memeval_f1_macro"]["delta"] == pytest.approx(0.5)
    assert effect["judge_mean"]["delta"] == pytest.approx(0.25)
    assert effect["nemori_f1_cat1_4"]["delta"] == pytest.approx(0.5)
    assert effect["nemori_bleu1_cat1_4"]["delta"] == pytest.approx(0.25)
    assert effect["memeval_f1_macro"]["ci95"] == [0.0, 1.0]
    assert report["n_ordinary_qa"] == 2
    assert report["empty_reference_denominator"] == 1
    assert report["nonempty_reference_denominator"] == 3


def test_all_contrasts_and_paired_resampling_cancel_additive_effects():
    scored = four_arms()
    for arm, level in zip(ARMS, (0.1, 0.2, 0.3, 0.4), strict=True):
        for row in scored[arm]:
            row["memeval_f1"] = level
            row["judge_mean"] = level
    report = extension.factorial(scored, ARMS, samples=2000)
    contrasts = report["contrasts"]
    for name in ("interaction",):
        effect = contrasts[name]["metrics"]["memeval_f1_macro"]
        assert effect["delta"] == pytest.approx(0.0, abs=1e-15)
        assert effect["ci95"] == pytest.approx([0.0, 0.0], abs=1e-15)
    assert contrasts["x_main_effect"]["metrics"]["judge_mean"]["delta"] == pytest.approx(0.2)
    assert contrasts["y_main_effect"]["metrics"]["judge_mean"]["delta"] == pytest.approx(0.1)
    for name in ("x_at_y0", "x_at_y1"):
        assert contrasts[name]["metrics"]["judge_mean"]["delta"] == pytest.approx(0.2)
    for name in ("y_at_x0", "y_at_x1"):
        assert contrasts[name]["metrics"]["judge_mean"]["delta"] == pytest.approx(0.1)


def test_factorial_rejects_changed_identity_duplicates_and_inventories():
    scored = four_arms()
    scored["11"][0]["ground_truth"] = "altered"
    with pytest.raises(ValueError, match="identities differ"):
        extension.factorial(scored, ARMS, samples=100)
    scored = four_arms()
    scored["11"].append(scored["11"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        extension.factorial(scored, ARMS, samples=100)
    scored = four_arms()
    scored["11"].pop()
    with pytest.raises(ValueError, match="same question inventory"):
        extension.factorial(scored, ARMS, samples=100)
    partial = extension.factorial(scored, ARMS, samples=100, allow_incomplete=True)
    assert partial["n_questions"] == 3
    assert partial["n_conversations"] == 1
    assert partial["common_successful_subset"] is True


def test_empty_progress_intersection_does_not_fabricate_zero_interaction():
    scored = four_arms()
    scored["11"] = []
    report = extension.factorial(scored, ARMS, samples=100, allow_incomplete=True)
    assert report["n_questions"] == 0
    assert report["contrasts"] == {}


def test_undefined_precision_is_absent_and_ratio_denominators_are_recomputed():
    scored = four_arms()
    for arm in ARMS:
        scored[arm][1]["refusal"] = True
    scored["11"][-1]["refusal"] = True
    report = extension.factorial(scored, ARMS, samples=2000)
    effect = report["contrasts"]["interaction"]["metrics"]
    assert effect["refusal_precision"]["delta"] == pytest.approx(-0.5)
    assert effect["false_refusal_rate_answerable_reference"]["delta"] == pytest.approx(1 / 3)
    assert effect["refusal_recall"]["delta"] == 0
    assert effect["refusal_precision"]["valid_bootstrap_samples"] < 2000
    plain = extension.factorial(four_arms(), ARMS, samples=100)
    assert "refusal_precision" not in plain["contrasts"]["interaction"]["metrics"]


def test_missing_or_nonfinite_metric_does_not_silently_drop_rows():
    for invalid in (None, float("nan"), float("inf")):
        scored = four_arms()
        scored["11"][0]["nemori_bleu1"] = invalid
        with pytest.raises(ValueError, match="Missing or nonfinite"):
            extension.factorial(scored, ARMS, samples=100)


def test_actual_focus_residuals_exclude_unrouted_rows_and_keep_overlap():
    data = [
        {
            "answer_diagnostics": {
                "quality_review": {
                    "source_focus": {
                        "token_residual": residual,
                        "target_turn_count": 2,
                        "selected_turn_count": 2,
                        "cap_satisfied": residual <= 0,
                        "fallback_original_focus_for_budget": False,
                        "same_sources_as_relevant": index == 0,
                        "overlap_with_relevant": index,
                        "seed": 20260916,
                    }
                }
            }
        }
        for index, residual in enumerate((-4, 2))
    ] + [{"answer_diagnostics": {}}]
    report = extension.diagnostic_summary(data)["evidence"]
    assert report["n_recorded_focus_diagnostics"] == 2
    assert report["n_rows_without_focus_diagnostics"] == 1
    assert report["median_signed_residual"] == -1
    assert report["median_absolute_residual"] == 3
    assert report["max_absolute_residual"] == 4
    assert report["n_above_target_tokens"] == 1
    assert report["n_fallback_original_focus"] == 0
    assert report["n_same_sources_as_relevant"] == 1
    assert report["mean_overlap_with_relevant"] == 0.5
    assert report["n_with_any_relevant_source_overlap"] == 1


def test_cascade_reports_each_stage_calls_without_labeling_all_rows_new():
    data = [
        {
            "answer_diagnostics": {
                "stage_cascade": {
                    "a19": {"origin": "new_generation", "new_calls": 2, "reused_calls": 0},
                    "p1": {
                        "origin": "historical_exact_request_replay",
                        "new_calls": 0,
                        "reused_calls": 1,
                    },
                }
            }
        }
    ]
    report = extension.diagnostic_summary(data)["stages"]
    assert report["a19"]["new_calls"] == 2
    assert report["p1"]["reused_calls"] == 1
    assert report["p1"]["origin_counts"] == {"historical_exact_request_replay": 1}
    data[0]["answer_diagnostics"]["stage_cascade"]["a19"]["new_calls"] = [{}, {}]
    data[0]["answer_diagnostics"]["stage_cascade"]["p1"]["reused_calls"] = [{}]
    assert extension.diagnostic_summary(data)["stages"] == report


def test_failed_review_does_not_count_in_successful_fallback_subset():
    expected = {
        "c:0:digest": {
            "sample_id": "c",
            "question": "Where?",
            "category": 4,
            "ground_truth": "Paris",
        }
    }
    row = {
        "question_id": "c:0:digest",
        **expected["c:0:digest"],
        "predicted": "Paris",
        "f1": 1.0,
        "answer_status": "ok",
        "judge_status": "ok",
        "judge_relevant": 1,
        "judge_complete": 1,
        "judge_accurate": 1,
        "answer_diagnostics": {"quality_review": {"status": "request_error"}},
    }
    with pytest.raises(ValueError, match="Incomplete review"):
        extension.audit_rows([row], expected)
    successful, audit = extension.audit_rows([row], expected, allow_incomplete=True)
    assert successful == []
    assert audit["n_successful"] == 0
    assert audit["answer_failures"] == audit["review_request_failures"] == 1


def test_frozen_plan_is_idempotent_and_rejects_changed_controls(tmp_path, monkeypatch):
    plan = {"controls": {"P1": "sha256"}, "arms": list(extension.NEW_ARMS)}
    monkeypatch.setattr(extension, "analysis_plan", lambda _: plan)
    with pytest.raises(ValueError, match="Missing frozen plan"):
        extension.freeze_or_validate_plan(tmp_path)
    created = extension.freeze_or_validate_plan(tmp_path, create=True)
    assert extension.freeze_or_validate_plan(tmp_path) == created
    stored = json.loads((tmp_path / "analysis_plan.json").read_text())
    assert stored["plan"] == plan
    monkeypatch.setattr(extension, "analysis_plan", lambda _: {**plan, "controls": {"P1": "new"}})
    with pytest.raises(ValueError, match="Frozen analysis plan"):
        extension.freeze_or_validate_plan(tmp_path, create=True)
    assert json.loads((tmp_path / "analysis_plan.json").read_text()) == stored


def test_formal_requires_50000_bootstrap_samples_before_reading_data():
    with pytest.raises(ValueError, match="requires 50000"):
        extension.main(["--bootstrap-samples", "100"])


def test_registered_factorial_arm_orders_and_p2_parallel_branch():
    assert extension.FACTORIALS["a19_x_p1"]["arms"] == ["A18", "a18_plus_p1", "A19", "P1"]
    assert extension.FACTORIALS["focus_x_verifier"]["arms"] == [
        "no_focus_no_verifier",
        "p1_full_only",
        "p1_frozen_proposals_no_verifier",
        "P1",
    ]
    assert ("A19", "P2") in extension.PAIRS
    assert len(extension.NEW_ARMS) == 8
    assert len(extension.input_paths(Path("campaign"))) == 18
