"""API-free tests of the adaptive joint-candidate audit."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from agents_memory.checkpoint import content_hash
from agents_memory.evimem_joint_analysis import ARMS, analyze, render_markdown

CASES = ("c1", "c2", "c3", "c4")
GROUPS = {"c1": "g1", "c2": "g1", "c3": "g1", "c4": "g2"}
OMITTED = {"c1": 1, "c2": 0, "c3": 0, "c4": 1}
OLD_ELIGIBLE = {"c1": True, "c2": False, "c3": False, "c4": False}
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


def _fixture(
    path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    identity = {
        "schema_version": 1,
        "arms": list(ARMS),
        "case_ids": list(CASES),
        "group_ids": GROUPS,
        "budget_calls": 3,
        "model": "frozen-reader",
        "judge_model": "frozen-judge",
        "source_identity_sha256": "a" * 64,
        "dataset_mode": "development",
        "metric_names": list(METRICS),
    }
    manifest: dict[str, Any] = {
        "identity": identity,
        "status": "judged",
        "expected_result_rows": len(CASES) * len(ARMS),
    }
    results: list[dict[str, Any]] = []
    scores: list[dict[str, Any]] = []
    for case_id in CASES:
        full_answer = f"full-{case_id}"
        no_var_answer = f"no-var-{case_id}"
        direct_answer = (
            f"direct-{case_id}" if OMITTED[case_id] else no_var_answer
        )
        answers = {
            "FULL": full_answer,
            "NO_VAR": no_var_answer,
            "NO_VAR_DIRECT": direct_answer,
        }
        values = {
            "FULL": {"c1": 0, "c2": 0, "c3": 0, "c4": 1}[case_id],
            "NO_VAR": {"c1": 0, "c2": 1, "c3": 1, "c4": 1}[case_id],
            "NO_VAR_DIRECT": {"c1": 1, "c2": 1, "c3": 1, "c4": 0}[case_id],
        }
        no_var_calls = 3 if OMITTED[case_id] else 2
        for arm in ARMS:
            calls = (
                3 if arm == "FULL" else
                no_var_calls if arm == "NO_VAR" else
                no_var_calls - OMITTED[case_id]
            )
            if arm == "NO_VAR":
                vcr_calls = (
                    [{"stage": "proposal_1"}, {"stage": "semantic_verification"}]
                    if OMITTED[case_id] else [{"stage": "proposal_1"}]
                )
                diagnostics: dict[str, Any] = {
                    "stage_diagnostics": {"VCR_AFTER_AR_NO_VAR": {
                        "status": "vetoed" if OMITTED[case_id] else "kept",
                        "calls": vcr_calls,
                    }},
                }
            elif arm == "NO_VAR_DIRECT":
                diagnostics = {
                    "reader_physical_calls": 0,
                    "omitted_verifier_calls": OMITTED[case_id],
                    "joint_eligible": bool(OMITTED[case_id]),
                    "stage_diagnostics": {"VCR_AFTER_AR_NO_VAR": {
                        "status": "accepted_direct" if OMITTED[case_id] else "kept",
                    }},
                }
            else:
                diagnostics = {"source": "frozen mechanism baseline"}
            answer = answers[arm]
            result = {
                "case_id": case_id,
                "group_id": GROUPS[case_id],
                "arm": arm,
                "budget_calls": 3,
                "answer": answer,
                "answer_sha256": content_hash(answer),
                "status": "ok",
                "vcr_eligible": OLD_ELIGIBLE[case_id],
                "reader_usage": {
                    "calls": calls,
                    "input_tokens": calls * 10,
                    "output_tokens": calls * 2,
                    "reasoning_tokens": calls,
                    "elapsed_seconds": calls / 2,
                    "usage_complete": True,
                },
                "diagnostics": diagnostics,
            }
            score = {
                "case_id": case_id,
                "group_id": GROUPS[case_id],
                "arm": arm,
                "budget_calls": 3,
                "answer_sha256": content_hash(answer),
                "vcr_eligible": OLD_ELIGIBLE[case_id],
                "status": "ok",
                "metrics": dict.fromkeys(METRICS, values[arm]),
                "reference_abstains": False,
                "score_key": content_hash([case_id, answer]),
            }
            results.append(result)
            scores.append(score)
    _save(path, manifest, results, scores)
    (path / "physical_usage.json").write_text(
        json.dumps({"schema_version": 1, "calls": 5, "successful_calls": 4,
                    "failed_calls": 1, "scope": "new attempts"}), encoding="utf-8",
    )
    return manifest, results, scores


def test_joint_report_has_paired_differences_and_question_outcomes(tmp_path: Path) -> None:
    _fixture(tmp_path)
    report = analyze(tmp_path, bootstrap_draws=750, seed=17)
    assert report["status"] == "complete"
    assert report["coverage"]["expected_result_rows"] == 12
    assert report["coverage"]["omitted_historical_verifier_calls"] == 2
    assert report["coverage"]["joint_answer_changed_vs_no_var"] == 2
    assert report["arms"]["FULL"]["metrics"]["f1"]["value_percent"] == 50
    assert report["arms"]["NO_VAR"]["metrics"]["judge_mean"]["value_percent"] == 75
    assert report["arms"]["NO_VAR_DIRECT"]["metrics"]["f1"]["value_percent"] == 50
    against_no_var = report["comparisons_vs_baseline"]["NO_VAR"]
    assert against_no_var["direction"] == "NO_VAR_DIRECT minus NO_VAR"
    assert against_no_var["metrics"]["f1"]["delta_pp"] == pytest.approx(-100 / 3)
    assert against_no_var["metrics"]["judge_mean"]["delta_pp"] == 0
    assert against_no_var["metrics"]["f1"]["ci95_pp"] == pytest.approx([-100, 100 / 3])
    assert against_no_var["metrics"]["judge_mean"]["question_outcomes"] == {
        "improved": 1, "worsened": 1, "unchanged": 2,
    }
    against_full = report["comparisons_vs_baseline"]["FULL"]
    assert against_full["metrics"]["judge_mean"]["delta_pp"] == 50
    assert against_full["metrics"]["judge_mean"]["question_outcomes"] == {
        "improved": 3, "worsened": 1, "unchanged": 0,
    }
    assert against_no_var["logical_calls_delta"] == -2
    assert report["physical_usage"]["summary"]["calls"] == 5
    assert "adaptive development analysis" in report["protocol"]["selection"]
    markdown = (tmp_path / "RESULTS.md").read_text()
    assert "Adaptive development selection" in markdown
    assert "not same-run measured latency" in markdown
    assert "does not establish equivalence" in markdown
    assert render_markdown(report) == markdown
    assert json.loads((tmp_path / "report.json").read_text()) == report


def test_group_bootstrap_is_stable_under_row_reordering(tmp_path: Path) -> None:
    manifest, results, scores = _fixture(tmp_path)
    first = analyze(tmp_path, bootstrap_draws=383, seed=19)
    _save(tmp_path, manifest, list(reversed(results)), list(reversed(scores)))
    second = analyze(tmp_path, bootstrap_draws=383, seed=19)
    assert first["comparisons_vs_baseline"] == second["comparisons_vs_baseline"]


def test_one_conversation_cannot_get_group_interval(tmp_path: Path) -> None:
    manifest, results, scores = _fixture(tmp_path)
    manifest["identity"]["group_ids"] = dict.fromkeys(CASES, "one")
    for row in (*results, *scores):
        row["group_id"] = "one"
    _save(tmp_path, manifest, results, scores)
    report = analyze(tmp_path, bootstrap_draws=13)
    f1 = report["comparisons_vs_baseline"]["NO_VAR"]["metrics"]["f1"]
    assert f1["ci95_pp"] is None
    assert f1["ci_status"] == "fewer_than_two_independent_groups"
    assert "unavailable (<2 conversations)" in (tmp_path / "RESULTS.md").read_text()


@pytest.mark.parametrize("file_name", ["results.jsonl", "scores.jsonl"])
def test_manifest_file_hash_is_required(tmp_path: Path, file_name: str) -> None:
    _fixture(tmp_path)
    with (tmp_path / file_name).open("a", encoding="utf-8") as stream:
        stream.write("{}\n")
    with pytest.raises(ValueError, match="SHA-256 does not match"):
        analyze(tmp_path, bootstrap_draws=10)
    assert not (tmp_path / "report.json").exists()


@pytest.mark.parametrize("file_name", ["results", "scores"])
def test_missing_and_duplicate_cells_are_rejected(tmp_path: Path, file_name: str) -> None:
    manifest, results, scores = _fixture(tmp_path)
    rows = results if file_name == "results" else scores
    missing = copy.deepcopy(rows.pop())
    _save(tmp_path, manifest, results, scores)
    with pytest.raises(ValueError, match="Incomplete"):
        analyze(tmp_path, bootstrap_draws=10)
    rows.append(missing)
    rows.append(copy.deepcopy(missing))
    _save(tmp_path, manifest, results, scores)
    with pytest.raises(ValueError, match="Duplicate"):
        analyze(tmp_path, bootstrap_draws=10)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("new_reader", "zero new Reader calls"),
        ("omitted_two", "zero or one"),
        ("cost_mismatch", "NO_VAR minus verifier"),
        ("no_old_verifier", "no reached historical verifier"),
        ("no_acceptance", "accepted_direct replay diagnostics"),
        ("changed_without_omission", "changed without omitting"),
        ("old_eligibility_conflict", "Conflicting historical vcr_eligible"),
        ("metric_missing", "exactly the four"),
        ("metric_nan", "finite fraction"),
        ("score_answer_hash", "different answer"),
    ],
)
def test_invalid_joint_provenance_or_scores_are_rejected(
    tmp_path: Path, mutation: str, message: str,
) -> None:
    manifest, results, scores = _fixture(tmp_path)
    direct = _row(results, "c1", "NO_VAR_DIRECT")
    if mutation == "new_reader":
        direct["diagnostics"]["reader_physical_calls"] = 1
    elif mutation == "omitted_two":
        direct["diagnostics"]["omitted_verifier_calls"] = 2
    elif mutation == "cost_mismatch":
        direct["reader_usage"]["calls"] += 1
    elif mutation == "no_old_verifier":
        old = _row(results, "c1", "NO_VAR")
        old["diagnostics"]["stage_diagnostics"]["VCR_AFTER_AR_NO_VAR"]["calls"].pop()
    elif mutation == "no_acceptance":
        direct["diagnostics"]["stage_diagnostics"]["VCR_AFTER_AR_NO_VAR"]["status"] = "vetoed"
    elif mutation == "changed_without_omission":
        other = _row(results, "c2", "NO_VAR_DIRECT")
        other["answer"] = "unexpected"
        other["answer_sha256"] = content_hash(other["answer"])
    elif mutation == "old_eligibility_conflict":
        direct["vcr_eligible"] = False
    elif mutation == "metric_missing":
        del _row(scores, "c1", "NO_VAR_DIRECT")["metrics"]["f1"]
    elif mutation == "metric_nan":
        _row(scores, "c1", "NO_VAR_DIRECT")["metrics"]["f1"] = float("nan")
    else:
        _row(scores, "c1", "NO_VAR_DIRECT")["answer_sha256"] = "wrong"
    _save(tmp_path, manifest, results, scores)
    with pytest.raises(ValueError, match=message):
        analyze(tmp_path, bootstrap_draws=10)
    assert not (tmp_path / "report.json").exists()


def test_missing_physical_log_and_unknown_tokens_are_distinct(tmp_path: Path) -> None:
    manifest, results, scores = _fixture(tmp_path)
    (tmp_path / "physical_usage.json").unlink()
    _row(results, "c1", "NO_VAR")["reader_usage"]["usage_complete"] = False
    _save(tmp_path, manifest, results, scores)
    report = analyze(tmp_path, bootstrap_draws=10)
    assert report["physical_usage"]["available"] is False
    usage = report["arms"]["NO_VAR"]["logical_reader_usage"]
    assert usage["tokens"] is None
    assert usage["usage_complete_rows"] == 3
