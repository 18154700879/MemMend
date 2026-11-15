"""Synthetic, cost-free checks of frozen-run coverage and paired estimands."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from agents_memory.checkpoint import content_hash
from agents_memory.evimem_validation_analysis import ARMS, analyze_run, render_markdown

CASES = ("c1", "c2", "c3", "c4")
GROUPS = {"c1": "g1", "c2": "g1", "c3": "g1", "c4": "g2"}
METRICS = ("f1", "judge_accuracy", "judge_relevance", "judge_completeness", "native_accuracy")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _save_run(
    path: Path,
    manifest: dict[str, Any],
    results: list[dict[str, Any]],
    scores: list[dict[str, Any]],
) -> None:
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    _write_jsonl(path / "results.jsonl", results)
    _write_jsonl(path / "scores.jsonl", scores)


def _run(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    identity = {
        "arms": list(ARMS),
        "budgets": [1, 3],
        "case_ids": list(CASES),
        "group_ids": GROUPS,
        "dataset_hash": "d" * 64,
        "model": "frozen-reader",
        "metric_names": list(METRICS),
    }
    manifest = {
        "identity": identity,
        "identity_sha256": content_hash(identity),
        # A stale run-status field cannot override fully audited rows.
        "status": "generated",
    }
    original = {"c1": "None", "c2": "None", "c3": "answer", "c4": "answer"}
    revised = {"c1": "None", "c2": "supported", "c3": "None", "c4": "supported"}
    results, scores = [], []
    for budget in (1, 3):
        for arm in ARMS:
            for case_id in CASES:
                answer = revised[case_id] if arm == "VAR_AR_VCR" else original[case_id]
                calls = 0 if arm in {"SC", "PG"} else budget if arm == "VAR_AR_VCR" else 1
                result = {
                    "case_id": case_id,
                    "group_id": GROUPS[case_id],
                    "arm": arm,
                    "budget_calls": budget,
                    "answer": answer,
                    "status": "budget_exhausted"
                    if (budget, arm, case_id) == (1, "VAR_AR_VCR", "c1")
                    else "ok",
                    "reader_usage": {
                        "calls": calls,
                        "input_tokens": calls * 10,
                        "output_tokens": calls * 2,
                        "reasoning_tokens": calls,
                        "elapsed_seconds": calls * 0.5,
                        "usage_complete": True,
                    },
                    "upstream_usage": {
                        "calls": 2,
                        "input_tokens": 25,
                        "output_tokens": 5,
                        "reasoning_tokens": 1,
                        "elapsed_seconds": 2.0,
                        "usage_complete": True,
                    },
                }
                improvement = (
                    1.0 if arm == "VAR_AR_VCR" and (budget == 3 or case_id == "c4") else 0.0
                )
                score = {
                    "case_id": case_id,
                    "arm": arm,
                    "budget_calls": budget,
                    "status": "ok",
                    "metrics": {name: improvement for name in METRICS},
                    "reference_abstains": case_id == "c1",
                    "answer_sha256": content_hash(answer),
                }
                results.append(result)
                scores.append(score)
    _save_run(path, manifest, results, scores)
    return manifest, results, scores


def test_complete_run_uses_group_macro_f1_and_question_average_judge(tmp_path: Path) -> None:
    _run(tmp_path)
    report = analyze_run(tmp_path, bootstrap_draws=200, seed=7)
    assert report["status"] == "complete"
    assert report["coverage"]["complete_rows"] == 64
    assert report["source"]["manifest_status"] == "generated"
    assert report["source"]["all_scores_bind_answer_sha256"] is True
    assert report["shared_upstream_usage"]["totals"]["calls"] == 8
    comparison = report["by_budget"]["1"]["comparisons_vs_pg"]["VAR_AR_VCR"]
    assert comparison["metrics"]["f1"]["estimand"] == "equally weighted group-macro F1"
    assert comparison["metrics"]["f1"]["delta_pp"] == pytest.approx(50)
    assert comparison["metrics"]["judge_mean"]["delta_pp"] == pytest.approx(25)
    assert comparison["metrics"]["native_accuracy"]["delta_pp"] == pytest.approx(25)
    assert comparison["metrics"]["f1"]["ci95_pp"] == [0, 100]
    assert comparison["n_complete_pairs"] == 4
    assert comparison["transitions"]["all"] == {
        "n_pairs": 4,
        "abstain_to_abstain": 1,
        "abstain_to_answer": 1,
        "answer_to_abstain": 1,
        "answer_to_answer": 1,
    }
    assert comparison["transitions"]["empty_reference"]["n_pairs"] == 1
    assert report["by_budget"]["1"]["arms"]["VAR_AR_VCR"]["n_complete"] == 4
    assert (
        report["by_budget"]["1"]["arms"]["VAR_AR_VCR"]["incremental_reader_usage"]["totals"][
            "calls"
        ]
        == 4
    )
    assert "reference string is empty" in render_markdown(report)


def test_budget_cells_are_not_pooled_and_ci_seed_is_stable(tmp_path: Path) -> None:
    _, results, scores = _run(tmp_path)
    first = analyze_run(tmp_path, bootstrap_draws=199, seed=33)
    # JSONL order must not change paired intervals or the budget-specific estimate.
    _write_jsonl(tmp_path / "results.jsonl", list(reversed(results)))
    _write_jsonl(tmp_path / "scores.jsonl", list(reversed(scores)))
    second = analyze_run(tmp_path, bootstrap_draws=199, seed=33)
    for budget, expected in (("1", 50), ("3", 100)):
        left = first["by_budget"][budget]["comparisons_vs_pg"]["VAR_AR_VCR"]["metrics"]["f1"]
        right = second["by_budget"][budget]["comparisons_vs_pg"]["VAR_AR_VCR"]["metrics"]["f1"]
        assert left == right
        assert left["delta_pp"] == pytest.approx(expected)
    assert (
        first["by_budget"]["3"]["arms"]["VAR_AR_VCR"]["incremental_reader_usage"]["totals"]["calls"]
        == 12
    )


@pytest.mark.parametrize(
    ("arm", "budget", "calls", "message"),
    [
        ("SC", 1, 1, "zero incremental calls"),
        ("PG", 3, 1, "zero incremental calls"),
        ("VAR_AR_VCR", 1, 2, "exceeds its frozen incremental call budget"),
    ],
)
def test_reader_calls_respect_the_frozen_incremental_budget(
    tmp_path: Path, arm: str, budget: int, calls: int, message: str
) -> None:
    manifest, results, scores = _run(tmp_path)
    for row in results:
        if (row["case_id"], row["arm"], row["budget_calls"]) == ("c1", arm, budget):
            row["reader_usage"]["calls"] = calls
    _save_run(tmp_path, manifest, results, scores)
    with pytest.raises(ValueError, match=message):
        analyze_run(tmp_path, bootstrap_draws=20)


def test_confidence_interval_requires_two_independent_groups(tmp_path: Path) -> None:
    manifest, results, scores = _run(tmp_path)
    manifest["identity"]["group_ids"] = dict.fromkeys(CASES, "one_group")
    manifest["identity_sha256"] = content_hash(manifest["identity"])
    for row in results:
        row["group_id"] = "one_group"
    _save_run(tmp_path, manifest, results, scores)
    report = analyze_run(tmp_path, bootstrap_draws=20)
    comparison = report["by_budget"]["1"]["comparisons_vs_pg"]["VAR_AR_VCR"]
    f1 = comparison["metrics"]["f1"]
    assert report["status"] == "complete"
    assert f1["n_groups"] == 1
    assert f1["ci95_pp"] is None
    assert f1["ci_status"] == "fewer_than_two_independent_groups"
    assert "CI unavailable: <2 groups" in render_markdown(report)


def test_missing_cell_requires_partial_flag_and_is_audited(tmp_path: Path) -> None:
    manifest, results, scores = _run(tmp_path)
    results = [
        row
        for row in results
        if not (row["case_id"] == "c4" and row["arm"] == "VAR_AR_VCR" and row["budget_calls"] == 1)
    ]
    scores = [
        row
        for row in scores
        if not (row["case_id"] == "c4" and row["arm"] == "VAR_AR_VCR" and row["budget_calls"] == 1)
    ]
    _save_run(tmp_path, manifest, results, scores)
    with pytest.raises(ValueError, match="incomplete arm/budget/case cells"):
        analyze_run(tmp_path, bootstrap_draws=20)
    report = analyze_run(tmp_path, allow_partial=True, bootstrap_draws=20)
    assert report["status"] == "partial"
    assert report["coverage"]["incomplete_rows"] == 1
    arm = report["coverage"]["by_budget"]["1"]["VAR_AR_VCR"]
    assert arm["missing_result_case_ids"] == ["c4"]
    assert arm["missing_score_case_ids"] == ["c4"]
    comparison = report["by_budget"]["1"]["comparisons_vs_pg"]["VAR_AR_VCR"]
    assert comparison["n_complete_pairs"] == 3
    assert comparison["metrics"]["f1"]["delta_pp"] == 0
    assert comparison["metrics"]["f1"]["n_groups"] == 1
    assert comparison["metrics"]["f1"]["ci95_pp"] is None
    assert "Partial-run warning" in render_markdown(report)


@pytest.mark.parametrize("file_name", ["results.jsonl", "scores.jsonl"])
def test_duplicate_cell_is_rejected_even_with_partial_opt_in(
    tmp_path: Path, file_name: str
) -> None:
    _, results, scores = _run(tmp_path)
    rows = results if file_name == "results.jsonl" else scores
    with (tmp_path / file_name).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(rows[0]) + "\n")
    with pytest.raises(ValueError, match="Duplicate"):
        analyze_run(tmp_path, allow_partial=True, bootstrap_draws=20)


def test_request_error_never_becomes_a_successful_score(tmp_path: Path) -> None:
    manifest, results, scores = _run(tmp_path)
    for row in results:
        if (row["case_id"], row["arm"], row["budget_calls"]) == ("c4", "VAR_AR_VCR", 1):
            row["status"] = "request_error"
    # The scorer may have a stale score, but the failed Reader result must
    # never be included in a complete-cell or paired metric calculation.
    _save_run(tmp_path, manifest, results, scores)
    with pytest.raises(ValueError, match="incomplete arm/budget/case cells"):
        analyze_run(tmp_path, bootstrap_draws=20)
    report = analyze_run(tmp_path, allow_partial=True, bootstrap_draws=20)
    arm = report["coverage"]["by_budget"]["1"]["VAR_AR_VCR"]
    assert arm["complete"] == 3
    assert arm["failed_results"] == [{"case_id": "c4", "status": "request_error"}]
    assert arm["score_on_failed_result_case_ids"] == ["c4"]
    assert (
        report["by_budget"]["1"]["comparisons_vs_pg"]["VAR_AR_VCR"]["metrics"]["f1"]["delta_pp"]
        == 0
    )
    # Costs of failed attempts are retained even though scores are excluded.
    assert (
        report["by_budget"]["1"]["arms"]["VAR_AR_VCR"]["incremental_reader_usage"][
            "observed_result_rows"
        ]
        == 4
    )


def test_missing_applicable_metric_is_partial_not_silently_scored(tmp_path: Path) -> None:
    manifest, results, scores = _run(tmp_path)
    for row in scores:
        if (row["case_id"], row["arm"], row["budget_calls"]) == ("c4", "VAR_AR_VCR", 1):
            del row["metrics"]["judge_completeness"]
    _save_run(tmp_path, manifest, results, scores)
    with pytest.raises(ValueError, match="incomplete arm/budget/case cells"):
        analyze_run(tmp_path, bootstrap_draws=20)
    report = analyze_run(tmp_path, allow_partial=True, bootstrap_draws=20)
    assert report["coverage"]["by_budget"]["1"]["VAR_AR_VCR"]["missing_metrics"] == [
        {"case_id": "c4", "metrics": ["judge_completeness"]}
    ]
    assert (
        report["by_budget"]["1"]["comparisons_vs_pg"]["VAR_AR_VCR"]["metrics"]["f1"]["n_pairs"] == 3
    )


def test_stale_answer_hash_and_reference_identity_are_rejected(tmp_path: Path) -> None:
    manifest, results, scores = _run(tmp_path)
    changed = copy.deepcopy(scores)
    changed[0]["answer_sha256"] = "wrong"
    _save_run(tmp_path, manifest, results, changed)
    with pytest.raises(ValueError, match="different answer"):
        analyze_run(tmp_path, bootstrap_draws=20)
    changed = copy.deepcopy(scores)
    changed[0]["reference_abstains"] = not changed[0]["reference_abstains"]
    _save_run(tmp_path, manifest, results, changed)
    with pytest.raises(ValueError, match="Conflicting reference_abstains"):
        analyze_run(tmp_path, bootstrap_draws=20)


def test_unknown_usage_never_becomes_zero_token_cost(tmp_path: Path) -> None:
    manifest, results, scores = _run(tmp_path)
    for row in results:
        if (row["case_id"], row["arm"], row["budget_calls"]) == ("c4", "VAR_AR_VCR", 1):
            row["reader_usage"].update(
                usage_complete=False, input_tokens=0, output_tokens=0, reasoning_tokens=0
            )
    _save_run(tmp_path, manifest, results, scores)
    report = analyze_run(tmp_path, bootstrap_draws=20)
    assert report["status"] == "complete"
    cost = report["by_budget"]["1"]["arms"]["VAR_AR_VCR"]["incremental_reader_usage"]
    assert cost["standalone_cost_complete"] is False
    assert cost["usage_unknown_case_ids"] == ["c4"]
    assert cost["totals"]["calls"] == 4
    assert cost["totals"]["input_tokens"] is None
    assert cost["known_subset_token_totals"]["input_tokens"] == 30
    assert "unknown / unknown / unknown" in render_markdown(report)


def test_frozen_upstream_cost_is_deduplicated_and_marked_unknown(tmp_path: Path) -> None:
    manifest, results, scores = _run(tmp_path)
    for row in results:
        if row["case_id"] == "c4":
            row["upstream_usage"] = {"frozen_reuse": True}
    _save_run(tmp_path, manifest, results, scores)
    report = analyze_run(tmp_path, bootstrap_draws=20)
    upstream = report["shared_upstream_usage"]
    assert report["status"] == "complete"
    assert upstream["complete_cost"] is False
    assert upstream["unknown_case_ids"] == ["c4"]
    assert upstream["totals"] is None
    assert upstream["known_subset_totals"]["calls"] == 6
    assert "Shared upstream cost is unknown" in render_markdown(report)


def test_frozen_metric_plan_and_answer_binding_are_required(tmp_path: Path) -> None:
    manifest, results, scores = _run(tmp_path)
    del manifest["identity"]["metric_names"]
    manifest["identity_sha256"] = content_hash(manifest["identity"])
    _save_run(tmp_path, manifest, results, scores)
    with pytest.raises(ValueError, match="metric_names is required"):
        analyze_run(tmp_path, bootstrap_draws=20)
    manifest, results, scores = _run(tmp_path)
    del scores[0]["answer_sha256"]
    _save_run(tmp_path, manifest, results, scores)
    with pytest.raises(ValueError, match="no answer_sha256"):
        analyze_run(tmp_path, bootstrap_draws=20)


def test_cli_writes_a_reviewable_report_and_markdown(tmp_path: Path) -> None:
    _run(tmp_path)
    script = Path(__file__).resolve().parents[1] / "scripts/analyze_evimem_validation.py"
    completed = subprocess.run(
        [sys.executable, str(script), str(tmp_path), "--bootstrap-draws", "20"],
        check=True,
        capture_output=True,
        text=True,
    )
    output = json.loads(completed.stdout)
    assert output["status"] == "complete"
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["coverage"]["complete_rows"] == 64
    assert "Answer-state transitions" in (tmp_path / "RESULTS.md").read_text()
