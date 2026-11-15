"""Synthetic, API-free tests of the frozen mechanism audit and estimands."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from agents_memory.checkpoint import content_hash
from agents_memory.evimem_mechanism_analysis import ARMS, analyze, render_markdown

CASES = ("c1", "c2", "c3", "c4")
GROUPS = {"c1": "g1", "c2": "g1", "c3": "g1", "c4": "g2"}
ELIGIBLE = {"c1": True, "c2": False, "c3": False, "c4": True}
METRICS = ("f1", "judge_accuracy", "judge_relevance", "judge_completeness")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )


def _save(
    path: Path, manifest: dict[str, Any], results: list[dict[str, Any]],
    scores: list[dict[str, Any]],
) -> None:
    _write_jsonl(path / "results.jsonl", results)
    _write_jsonl(path / "scores.jsonl", scores)
    manifest["identity_sha256"] = content_hash(manifest["identity"])
    manifest["results_sha256"] = _sha(path / "results.jsonl")
    manifest["scores_sha256"] = _sha(path / "scores.jsonl")
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _row(rows: list[dict[str, Any]], case_id: str, arm: str) -> dict[str, Any]:
    return next(row for row in rows if row["case_id"] == case_id and row["arm"] == arm)


def _run(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    identity = {
        "schema_version": 1,
        "case_ids": list(CASES),
        "group_ids": GROUPS,
        "arms": list(ARMS),
        "budget_calls": 3,
        "model": "frozen-reader",
        "judge_model": "frozen-judge",
        "source_identity_sha256": "a" * 64,
        "metric_names": list(METRICS),
        "dataset_mode": "development",
    }
    manifest: dict[str, Any] = {
        "identity": identity,
        "status": "judged",
        "expected_result_rows": len(CASES) * len(ARMS),
    }
    results: list[dict[str, Any]] = []
    scores: list[dict[str, Any]] = []
    for case_id in CASES:
        for arm in ARMS:
            base = f"base-{case_id}"
            answers = {
                "FULL": base,
                "NO_VAR": f"no-var-{case_id}" if case_id != "c4" else base,
                "VCR_DIRECT": f"direct-{case_id}" if ELIGIBLE[case_id] else base,
                "VCR_GENERIC": f"generic-{case_id}" if case_id == "c4" else base,
            }
            answer = answers[arm]
            full_calls = 3 if ELIGIBLE[case_id] else 2
            calls = {
                "FULL": full_calls,
                "NO_VAR": 2,
                "VCR_DIRECT": full_calls - int(ELIGIBLE[case_id]),
                "VCR_GENERIC": full_calls,
            }[arm]
            if arm == "FULL":
                historical = {
                    "c1": ("accepted", True, "EDIT"),
                    "c2": ("kept", True, "KEEP"),
                    "c3": ("unrouted", False, None),
                    "c4": ("vetoed", True, "EDIT"),
                }[case_id]
                proposal = (None if historical[2] is None else
                            {"decision": historical[2]})
                diagnostics: dict[str, Any] = {
                    "stage_diagnostics": {"VCR_AFTER_AR": {
                        "status": historical[0], "routed": historical[1],
                        "proposal_validation": proposal,
                    }},
                }
            elif arm == "NO_VAR":
                diagnostics = {"stage_diagnostics": {"VCR_AFTER_AR_NO_VAR": {
                    "status": "accepted" if case_id == "c1" else "kept",
                    "routed": True,
                    "proposal_validation": {"decision": "EDIT"},
                }}}
            elif arm == "VCR_DIRECT":
                diagnostics = {
                    "status": "complete", "eligible": ELIGIBLE[case_id],
                    "eligibility_reason": "valid_edit_and_original_verifier_reached"
                    if ELIGIBLE[case_id] else "unrouted_or_no_valid_proposal",
                }
                if ELIGIBLE[case_id]:
                    diagnostics["decision"] = "EDIT"
            else:
                diagnostics = {
                    "status": "complete", "eligible": ELIGIBLE[case_id],
                    "eligibility_reason": "valid_edit_and_original_verifier_reached"
                    if ELIGIBLE[case_id] else "unrouted_or_no_valid_proposal",
                }
                if ELIGIBLE[case_id]:
                    diagnostics["decision"] = "EDIT" if case_id == "c4" else "KEEP"
                    diagnostics["verification_status"] = (
                        "accepted" if case_id == "c4" else "vetoed"
                    )
            result = {
                "case_id": case_id,
                "group_id": GROUPS[case_id],
                "arm": arm,
                "budget_calls": 3,
                "answer": answer,
                "answer_sha256": content_hash(answer),
                "status": "ok",
                "vcr_eligible": ELIGIBLE[case_id],
                "reader_usage": {
                    "calls": calls,
                    "input_tokens": 10 * calls,
                    "output_tokens": 2 * calls,
                    "reasoning_tokens": calls,
                    "elapsed_seconds": calls / 2,
                    "usage_complete": True,
                },
                "diagnostics": diagnostics,
            }
            value = {
                "FULL": 0,
                "NO_VAR": int(case_id != "c4"),
                "VCR_DIRECT": int(case_id == "c1"),
                "VCR_GENERIC": int(case_id == "c4"),
            }[arm]
            score = {
                "case_id": case_id,
                "group_id": GROUPS[case_id],
                "arm": arm,
                "budget_calls": 3,
                "answer_sha256": content_hash(answer),
                "vcr_eligible": ELIGIBLE[case_id],
                "status": "ok",
                "metrics": dict.fromkeys(METRICS, value),
                "reference_abstains": False,
                "score_key": content_hash([case_id, answer]),
            }
            results.append(result)
            scores.append(score)
    _save(path, manifest, results, scores)
    (path / "physical_usage.json").write_text(
        json.dumps({"schema_version": 1, "calls": 7, "successful_calls": 7,
                    "failed_calls": 0, "scope": "all physical completion attempts"}),
        encoding="utf-8",
    )
    return manifest, results, scores


def test_complete_analysis_separates_estimands_and_physical_cost(tmp_path: Path) -> None:
    _run(tmp_path)
    report = analyze(tmp_path, bootstrap_draws=500, seed=7)
    overall = report["subsets"]["overall"]
    eligible = report["subsets"]["vcr_eligible"]
    assert report["status"] == "complete"
    assert report["coverage"]["expected_result_rows"] == 16
    assert overall["role"] == "primary"
    assert eligible["role"] == "conditional diagnostic"
    assert eligible["n_questions"] == eligible["n_groups"] == 2
    assert overall["arms"]["NO_VAR"]["metrics"]["f1"]["value_percent"] == 50
    assert overall["arms"]["NO_VAR"]["metrics"]["judge_mean"]["value_percent"] == 75
    no_var = overall["comparisons_vs_full"]["NO_VAR"]["metrics"]
    assert no_var["f1"]["delta_pp"] == 50
    assert no_var["f1"]["ci95_pp"] == [0, 100]
    assert no_var["judge_mean"]["delta_pp"] == 75
    assert eligible["comparisons_vs_full"]["VCR_DIRECT"]["metrics"]["f1"]["delta_pp"] == 50
    assert overall["arms"]["FULL"]["diagnostics"]["vcr_routed"] == {
        "false": 1, "true": 3,
    }
    assert overall["arms"]["VCR_DIRECT"]["diagnostics"]["accepted_edits"] == 2
    assert overall["arms"]["VCR_GENERIC"]["diagnostics"]["accepted_edits"] == 1
    assert report["physical_usage"]["summary"]["calls"] == 7
    assert sum(overall["arms"][arm]["logical_reader_usage"]["calls"] for arm in ARMS) > 7
    assert json.loads((tmp_path / "report.json").read_text()) == report
    markdown = (tmp_path / "RESULTS.md").read_text()
    assert "control minus FULL" in markdown
    assert "conditional mechanism diagnostic" in markdown
    assert "does not establish equivalence" in markdown
    assert render_markdown(report) == markdown


def test_bootstrap_is_stable_under_jsonl_row_reordering(tmp_path: Path) -> None:
    manifest, results, scores = _run(tmp_path)
    first = analyze(tmp_path, bootstrap_draws=713, seed=11)
    _save(tmp_path, manifest, list(reversed(results)), list(reversed(scores)))
    second = analyze(tmp_path, bootstrap_draws=713, seed=11)
    for subset in ("overall", "vcr_eligible"):
        for arm in ARMS[1:]:
            assert (first["subsets"][subset]["comparisons_vs_full"][arm]["metrics"]
                    == second["subsets"][subset]["comparisons_vs_full"][arm]["metrics"])


def test_one_source_group_has_no_confidence_interval(tmp_path: Path) -> None:
    manifest, results, scores = _run(tmp_path)
    manifest["identity"]["group_ids"] = dict.fromkeys(CASES, "single")
    for row in (*results, *scores):
        row["group_id"] = "single"
    _save(tmp_path, manifest, results, scores)
    report = analyze(tmp_path, bootstrap_draws=37)
    metric = report["subsets"]["overall"]["comparisons_vs_full"]["NO_VAR"]["metrics"]["f1"]
    assert metric["ci95_pp"] is None
    assert metric["ci_status"] == "fewer_than_two_independent_groups"
    assert "unavailable (<2 groups)" in (tmp_path / "RESULTS.md").read_text()


@pytest.mark.parametrize("file_name", ["results.jsonl", "scores.jsonl"])
def test_manifest_file_hash_is_enforced(tmp_path: Path, file_name: str) -> None:
    _run(tmp_path)
    with (tmp_path / file_name).open("a", encoding="utf-8") as stream:
        stream.write("{}\n")
    with pytest.raises(ValueError, match="SHA-256 does not match"):
        analyze(tmp_path, bootstrap_draws=10)
    assert not (tmp_path / "report.json").exists()


@pytest.mark.parametrize("file_name", ["results", "scores"])
def test_missing_and_duplicate_planned_cells_are_rejected(
    tmp_path: Path, file_name: str,
) -> None:
    manifest, results, scores = _run(tmp_path)
    target = results if file_name == "results" else scores
    removed = copy.deepcopy(target.pop())
    _save(tmp_path, manifest, results, scores)
    with pytest.raises(ValueError, match="Incomplete"):
        analyze(tmp_path, bootstrap_draws=10)
    target.append(removed)
    target.append(copy.deepcopy(removed))
    _save(tmp_path, manifest, results, scores)
    with pytest.raises(ValueError, match="Duplicate"):
        analyze(tmp_path, bootstrap_draws=10)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("metric_out_of_range", "finite fraction"),
        ("metric_missing", "exactly the four"),
        ("answer_hash", "different answer"),
        ("score_eligibility", "conflicting vcr_eligible"),
        ("result_eligibility", "Conflicting vcr_eligible"),
        ("result_group", "frozen group_id"),
        ("ineligible_changed", "Ineligible case"),
        ("over_budget", "three-call Reader budget"),
        ("score_request_error", "not complete"),
    ],
)
def test_invalid_cells_never_produce_a_report(
    tmp_path: Path, mutation: str, message: str,
) -> None:
    manifest, results, scores = _run(tmp_path)
    if mutation == "metric_out_of_range":
        _row(scores, "c1", "NO_VAR")["metrics"]["f1"] = 1.1
    elif mutation == "metric_missing":
        del _row(scores, "c1", "NO_VAR")["metrics"]["judge_accuracy"]
    elif mutation == "answer_hash":
        _row(scores, "c1", "NO_VAR")["answer_sha256"] = "wrong"
    elif mutation == "score_eligibility":
        _row(scores, "c1", "NO_VAR")["vcr_eligible"] = False
    elif mutation == "result_eligibility":
        _row(results, "c1", "NO_VAR")["vcr_eligible"] = False
    elif mutation == "result_group":
        _row(results, "c1", "NO_VAR")["group_id"] = "wrong"
    elif mutation == "ineligible_changed":
        row = _row(results, "c2", "VCR_DIRECT")
        row["answer"] = "changed"
        row["answer_sha256"] = content_hash(row["answer"])
    elif mutation == "over_budget":
        _row(results, "c1", "NO_VAR")["reader_usage"]["calls"] = 4
    else:
        _row(scores, "c1", "NO_VAR")["status"] = "request_error"
    _save(tmp_path, manifest, results, scores)
    with pytest.raises(ValueError, match=message):
        analyze(tmp_path, bootstrap_draws=10)
    assert not (tmp_path / "report.json").exists()


def test_same_answer_cannot_receive_conflicting_scores(tmp_path: Path) -> None:
    manifest, results, scores = _run(tmp_path)
    _row(scores, "c2", "VCR_DIRECT")["metrics"]["judge_accuracy"] = 1
    _save(tmp_path, manifest, results, scores)
    with pytest.raises(ValueError, match="Same answer has conflicting scores"):
        analyze(tmp_path, bootstrap_draws=10)


def test_unknown_physical_usage_is_not_replaced_by_logical_cost(tmp_path: Path) -> None:
    manifest, results, scores = _run(tmp_path)
    (tmp_path / "physical_usage.json").unlink()
    _row(results, "c1", "NO_VAR")["reader_usage"]["usage_complete"] = False
    _save(tmp_path, manifest, results, scores)
    report = analyze(tmp_path, bootstrap_draws=10)
    assert report["physical_usage"]["available"] is False
    usage = report["subsets"]["overall"]["arms"]["NO_VAR"]["logical_reader_usage"]
    assert usage["tokens"] is None
    assert usage["usage_complete_rows"] == 3
