"""Protocol and denominator checks for the supplemental LoCoMo audit."""

import copy
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("nltk")
pytest.importorskip("rouge_score")

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "locomo_frozen_metrics", ROOT / "scripts/score_locomo_frozen_answers.py"
)
metrics = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(metrics)


@pytest.fixture
def native():
    directory = ROOT / "data/a20_locomo_metrics_20260914/upstream_locomo"
    if not (directory / "task_eval/evaluation.py").exists():
        pytest.skip("Pinned upstream snapshot must be downloaded for protocol checks")
    return metrics.native_evaluator(directory)


def row(index, answer, reference, category):
    return {
        "question_id": f"conv-test:{index}:fixture",
        "sample_id": "conv-test",
        "question": f"Question {index}?",
        "ground_truth": reference,
        "predicted": answer,
        "category": category,
        "category_name": "intentionally unused legacy name",
        "f1": metrics.compute_f1(answer, reference),
        "answer_status": "ok",
        "judge_status": "ok",
        "judge_relevant": 1,
        "judge_complete": 1,
        "judge_accurate": 1,
    }


def test_native_multihop_subanswers_and_open_domain_reference(native):
    rows = [
        row(0, "cat, dog, parrot", "cat, dog", 1),
        row(1, "cat, dog, parrot", "cat, dog", 4),
        row(2, "Paris", "Paris; also Lyon", 3),
    ]
    result = metrics.score_rows(rows, native)
    assert [r["locomo_qa_raw"] for r in result] == pytest.approx([1, 0.8, 1])
    assert result[1]["official_category_name"] == "Single-hop"
    assert native["f1_score"]("the universities", "university") == 1


@pytest.mark.parametrize(
    "answer,adapted",
    [
        ("None", "No information available"),
        ("  NONE  ", "No information available"),
        ("No", "No"),
        ("", ""),
        ("None of these people", "None of these people"),
    ],
)
def test_none_adapter_is_exact_and_reference_independent(answer, adapted):
    assert metrics.canonicalize_none(answer) == adapted


def test_literal_official_refusal_is_not_silently_changed(native):
    rows = [
        row(0, "None", "", 5),
        row(1, "No", "No", 5),
        row(2, "Not mentioned in the conversation", "", 5),
    ]
    scored = metrics.score_rows(rows, native)
    assert [r["locomo_qa_raw"] for r in scored] == [0, 0, 1]
    assert [r["locomo_qa_none_canonical"] for r in scored] == [1, 0, 1]
    assert all(r["bleu1"] is None and r["rougeL"] is None for r in scored)
    assert rows[0]["predicted"] == scored[0]["predicted"] == "None"


def test_em_order_and_rougel_sequence_are_preserved(native):
    r = metrics.score_rows([row(0, "dog and cat", "a cat and a dog", 4)], native)[0]
    assert r["normalized_em"] == 0
    assert r["upstream_token_set_em"] == 1
    assert 0 < r["rougeL"] < 1
    assert 0 < r["bleu1"] < 1


def test_global_adapter_side_effect_is_explicit_and_not_in_raw_metrics(native):
    scored = metrics.score_rows([row(0, "None", "No", 1)], native)
    result = metrics.summary(scored)
    assert scored[0]["locomo_qa_raw"] == 0
    assert scored[0]["locomo_qa_none_canonical"] == 0.5
    assert scored[0]["normalized_em"] == scored[0]["bleu1"] == scored[0]["rougeL"] == 0
    assert result["metrics"]["locomo_f1_cat1_4"] == 0
    assert result["metrics"]["locomo_f1_cat1_4_none_canonical"] == 0.5
    assert result["none_adapter_ordinary_effect"]["sum_score_delta"] == 0.5


def test_refusal_diagnostic_preserves_answerable_no_and_lexical_denominator(native):
    rows = [
        row(0, "None", "", 5),
        row(1, "Paris", "", 5),
        row(2, "None", "Paris", 4),
        row(3, "No", "No", 5),
    ]
    result = metrics.summary(metrics.score_rows(rows, native))
    assert result["n_cat1_4"] == 1 and result["n_cat5"] == 3
    assert result["refusal_counts"] == {
        "true_positive": 1,
        "false_positive": 1,
        "false_negative": 1,
        "true_negative": 1,
    }
    assert result["metrics"]["refusal_precision"] == 0.5
    assert result["metrics"]["refusal_recall"] == 0.5
    assert result["metrics"]["normalized_em_cat1_4"] == 0


def test_inventory_rejects_missing_duplicate_and_changed_reference():
    rows = [row(0, "Paris", "Paris", 4), row(1, "None", "", 5)]
    expected = {
        ("conv-test", i): {
            "question": r["question"],
            "answer": r["ground_truth"],
            "category": r["category"],
        }
        for i, r in enumerate(rows)
    }
    metrics.validate_rows(rows, expected)
    with pytest.raises(ValueError, match="incomplete"):
        metrics.validate_rows(rows[:1], expected)
    with pytest.raises(ValueError, match="Duplicate"):
        metrics.validate_rows([*rows, rows[0]], expected)
    changed = copy.deepcopy(rows)
    changed[0]["ground_truth"] = "London"
    with pytest.raises(ValueError, match="mismatch"):
        metrics.validate_rows(changed, expected)


def test_changed_upstream_source_is_rejected(tmp_path):
    path = tmp_path / "task_eval/evaluation.py"
    path.parent.mkdir()
    path.write_text("def f1_score(*args): return 1\n")
    with pytest.raises(ValueError, match="pinned source"):
        metrics.native_evaluator(tmp_path)
