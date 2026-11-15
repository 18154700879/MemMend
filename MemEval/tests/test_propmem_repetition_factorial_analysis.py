"""Verify repetition aggregation and the factorial contrast's statistical unit."""

import copy
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("nltk")
pytest.importorskip("rouge_score")
ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


repetitions = load("analyze_propmem_repetitions")
factorial = load("analyze_propmem_representation_factorial")


def test_overlap_keeps_empty_jaccard_undefined_and_counts_membership():
    empty = repetitions.overlap({"one": set(), "two": set()})
    assert empty["pairwise"]["one_vs_two"]["jaccard"] is None
    report = repetitions.overlap({"one": {"a", "b"}, "two": {"a", "c"}, "three": {"a"}})
    assert report["all_run_intersection"] == 1
    assert report["all_run_union"] == 3
    assert report["pairwise"]["one_vs_two"]["jaccard"] == pytest.approx(1 / 3)
    assert report["membership_histogram"] == {1: 2, 3: 1}


def test_repetition_distribution_uses_every_run_and_sample_variance():
    result = repetitions.distribution([0.6, 0.7, 0.8])
    assert result["mean"] == pytest.approx(0.7)
    assert result["range"] == pytest.approx(0.2)
    assert result["sample_standard_deviation"] == pytest.approx(0.1)


def scored_row(qid, conv):
    return {
        "question_id": qid, "sample_id": conv, "question": qid,
        "ground_truth": "known", "category": 4, "memeval_f1": 0,
        "judge_mean": 0, "judge_complete": 0, "locomo_qa_raw": 0,
        "refusal": False, "empty_reference": False,
    }


def test_factorial_interaction_resamples_whole_conversations_with_correct_weights():
    rows = [scored_row(f"long:{i}", "long") for i in range(100)]
    rows.append(scored_row("short:0", "short"))
    runs = {name: copy.deepcopy(rows) for name in factorial.ARMS}
    last = runs["raw_adjacent"][-1]
    last["memeval_f1"] = last["judge_mean"] = last["locomo_qa_raw"] = 1
    result = factorial.factorial(runs, samples=2000)
    interaction = result["contrasts"]["raw_x_adjacent_interaction"]["metrics"]
    assert interaction["memeval_f1_macro"]["delta"] == pytest.approx(0.5)
    assert interaction["judge_mean"]["delta"] == pytest.approx(1 / 101)
    assert interaction["memeval_f1_macro"]["ci95"] == [0, 1]
    raw = result["contrasts"]["raw_main_effect"]["metrics"]
    assert raw["memeval_f1_macro"]["delta"] == pytest.approx(0.25)
    assert raw["judge_mean"]["delta"] == pytest.approx(0.5 / 101)


def test_factorial_rejects_incomparable_questions_and_duplicate_ids():
    runs = {name: [scored_row("id", "conv")] for name in factorial.ARMS}
    runs["raw_seed"][0]["ground_truth"] = "changed"
    with pytest.raises(ValueError, match="identities differ"):
        factorial.factorial(runs, samples=100)
    runs["raw_seed"] = [scored_row("id", "conv"), scored_row("id", "conv")]
    with pytest.raises(ValueError, match="Duplicate"):
        factorial.factorial(runs, samples=100)
