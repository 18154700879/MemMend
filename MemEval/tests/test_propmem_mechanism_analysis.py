"""Guard the experimental estimands and prevent partial or mismatched comparisons."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("nltk")
pytest.importorskip("rouge_score")

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "mechanism_analysis", ROOT / "scripts/analyze_propmem_mechanism_ablation.py"
)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def make_dataset():
    return [
        {"sample_id": "long", "qa": [
            {"question": "Where?", "answer": "Paris", "category": 4},
            {"question": "Unsupported?", "answer": "", "category": 5},
            {"question": "Explicit no?", "answer": "No", "category": 5},
        ]},
        {"sample_id": "short", "qa": [
            {"question": "Which pets?", "answer": "cat, dog", "category": 1},
        ]},
    ]


def make_rows(expected):
    return [
        {
            "question_id": qid, **identity,
            "predicted": str(identity["ground_truth"]) or "None",
            "f1": 1.0, "answer_status": "ok", "judge_status": "ok",
            "judge_relevant": 1, "judge_complete": 1, "judge_accurate": 1,
        }
        for qid, identity in expected.items()
    ]


@pytest.fixture
def inventory():
    return analysis.expected_questions(make_dataset())


def test_audit_rejects_duplicate_changed_reference_and_nonfinite_score(inventory):
    rows = make_rows(inventory)
    with pytest.raises(ValueError, match="Duplicate"):
        analysis.audit_rows([*rows, rows[0]], inventory)
    bad = copy.deepcopy(rows)
    bad[0]["ground_truth"] = "London"
    with pytest.raises(ValueError, match="identity/reference"):
        analysis.audit_rows(bad, inventory)
    bad = copy.deepcopy(rows)
    bad[0]["question_id"] += "bad-digest"
    with pytest.raises(ValueError, match="changed source digest"):
        analysis.audit_rows(bad, inventory)
    bad = copy.deepcopy(rows)
    bad[0]["f1"] = float("nan")
    with pytest.raises(ValueError, match="F1 does not reproduce"):
        analysis.audit_rows(bad, inventory)


def test_partial_and_failed_answers_never_receive_successful_scores(inventory):
    rows = make_rows(inventory)[:-1]
    rows[0]["answer_status"] = "failed"
    rows[0]["judge_status"] = "not_run"
    rows[0]["f1"] = None
    with pytest.raises(ValueError, match="Incomplete run"):
        analysis.audit_rows(rows, inventory)
    valid, audit = analysis.audit_rows(rows, inventory, allow_partial=True)
    assert len(valid) == 2
    assert audit["status"] == "partial"
    assert audit["n_missing"] == audit["answer_failures"] == audit["judge_failures"] == 1


def test_cluster_macro_and_judge_question_weighting_are_distinct(inventory):
    native = analysis.lexical.native_evaluator(
        ROOT / "data/a20_locomo_metrics_20260914/upstream_locomo"
    )
    after = analysis.score_rows(make_rows(inventory), native)
    before = copy.deepcopy(after)
    before[-1]["memeval_f1"] = 0
    before[-1]["judge_mean"] = 0
    result = analysis.paired(before, after, samples=1000)
    assert result["metrics"]["memeval_f1_macro"]["delta"] == pytest.approx(0.5)
    assert result["metrics"]["judge_mean"]["delta"] == pytest.approx(0.25)
    assert result["metrics"]["memeval_f1_macro"]["ci95"] == [0, 1]
    with pytest.raises(ValueError, match="inventories differ"):
        analysis.paired(before, after[:-1], samples=100)
    assert analysis.paired(before, after[:-1], samples=100, allow_partial=True)["n_pairs"] == 3


def test_ordinary_and_empty_reference_denominators_remain_distinct(inventory):
    native = analysis.lexical.native_evaluator(
        ROOT / "data/a20_locomo_metrics_20260914/upstream_locomo"
    )
    rows = make_rows(inventory)
    rows[0]["predicted"] = "None"
    rows[0]["f1"] = 0
    result = analysis.summarize(analysis.score_rows(rows, native))
    assert result["n_cat1_4"] == result["n_cat5"] == 2
    assert result["empty_reference_denominator"] == 1
    assert result["nonempty_reference_denominator"] == 3
    assert result["metrics"]["refusal_recall"] == 1
    assert result["metrics"]["false_refusal_rate_answerable_reference"] == pytest.approx(1 / 3)
    assert result["metrics"]["refusal_precision"] == 0.5


def test_cli_discovers_results_and_preserves_counterfactual_provenance(tmp_path, inventory):
    dataset = tmp_path / "dataset.json"
    dataset.write_text(json.dumps(make_dataset()))
    rows = make_rows(inventory)
    baseline = tmp_path / "baseline_results.json"
    baseline.write_text(json.dumps({"results": rows}))
    directory = tmp_path / "candidates"
    directory.mkdir()
    candidate = directory / "fixed_proposals_results.json"
    candidate.write_text(json.dumps({
        "results": rows,
        "experiment_metadata": {
            "type": "fixed_proposal_counterfactual", "source": str(baseline),
        },
    }))
    (directory / "not_an_artifact_results.json").write_text(json.dumps({"diagnostic": []}))
    output = tmp_path / "analysis"
    result = analysis.main([
        "--run-dir", str(directory), "--baseline", f"baseline={baseline}",
        "--data-file", str(dataset), "--output-dir", str(output),
        "--bootstrap-samples", "100", "--skip-nemori",
    ])
    assert result["status"] == "complete"
    assert result["new_model_calls"] == 0
    assert result["independent_test_set"] is False
    assert result["variants"]["fixed_proposals"]["provenance"]["experiment_type"] == (
        "fixed_proposal_counterfactual"
    )
    assert result["paired_comparisons"]["fixed_proposals_vs_baseline"]["n_pairs"] == 4
    assert all((output / name).exists() for name in (
        "metric_summary.json", "metric_summary.csv", "manifest.json", "RESULTS.md"
    ))
    assert "不能称为独立测试集" in (output / "RESULTS.md").read_text()


def test_nemori_frozen_functions_execute_without_model_imports():
    evaluator, provenance = analysis.nemori_evaluator(
        ROOT / "data/a20_locomo_metrics_20260914/web_references"
    )
    assert evaluator("cat dog", "cat dog")["f1"] == 1
    assert provenance["sha256"] == (
        "83f3fc14e4eff62be1ab07501ba61a912f15aa20856c7a008bb8799706e0e11d"
    )


def test_paths_frozen_manifest_and_row_origins_are_not_called_fresh_runs(tmp_path):
    arm = "p1_frozen_proposals_no_verifier"
    payload = {
        "variant": arm,
        "gateway_configuration": {
            "experiment": "a20_mechanism_interventions",
            "policies": {arm: {"new_proposals_generated": False}},
        },
    }
    path = tmp_path / f"{arm}_results.json"
    path.write_text(json.dumps(payload))
    provenance = analysis.provenance(path, payload)
    assert provenance["experiment_type"] == "fixed_proposal_counterfactual"
    rows = [
        {"answer_diagnostics": {"quality_review": {
            "mechanism": {"independent_verification_disabled": True}
        }}},
        {"answer_diagnostics": {"quality_review": {
            "mechanism": {"frozen_p1_reused": True}
        }}},
        {"answer_diagnostics": {"quality_review": {
            "mechanism": {"frozen_p1_reused": False}
        }}},
    ]
    assert analysis.execution_origins(rows)["answer_origins"] == {
        "fixed_proposal_counterfactual": 1,
        "frozen_review_exact_request_reuse": 1,
        "new_model_review": 1,
    }
