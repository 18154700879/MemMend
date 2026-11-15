"""Offline audit of the adaptively selected NO_VAR + direct-VCR candidate.

This development-only candidate was chosen after examining the four-arm
mechanism experiment. FULL and NO_VAR are frozen historical rows, while the
joint arm replays their inference and omits a reached verifier. Nothing here
calls a Reader or Judge, or treats a development comparison as confirmation.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from agents_memory.checkpoint import atomic_write_json, content_hash
from agents_memory.evimem_mechanism_analysis import (
    BUDGET_CALLS,
    COMPLETE_STATUSES,
    METRICS,
    REPORTED_METRICS,
    _check_input_hash,
    _file_sha256,
    _metric,
    _metric_summary,
    _nonempty,
    _physical_usage,
    _read_jsonl,
    _read_object,
    _seed_for,
    _usage,
)

SCHEMA_VERSION = 1
ARMS = ("FULL", "NO_VAR", "NO_VAR_DIRECT")
BASELINES = ("FULL", "NO_VAR")
Key = tuple[str, str, int]


def _identity(manifest: dict[str, Any]) -> dict[str, Any]:
    identity = manifest.get("identity")
    if not isinstance(identity, dict):
        raise ValueError("manifest.json must contain a frozen identity object")
    if manifest.get("identity_sha256") != content_hash(identity):
        raise ValueError("manifest identity_sha256 does not match its identity")
    if identity.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported joint identity schema_version")
    arms = identity.get("arms")
    if (
        not isinstance(arms, list)
        or any(not isinstance(arm, str) for arm in arms)
        or len(arms) != len(ARMS)
        or set(arms) != set(ARMS)
    ):
        raise ValueError(f"identity.arms must contain exactly {list(ARMS)}")
    if type(identity.get("budget_calls")) is not int or identity["budget_calls"] != BUDGET_CALLS:
        raise ValueError("identity.budget_calls must be the frozen value 3")
    case_ids = identity.get("case_ids")
    if (
        not isinstance(case_ids, list)
        or not case_ids
        or any(not _nonempty(case_id) for case_id in case_ids)
        or len(case_ids) != len(set(case_ids))
    ):
        raise ValueError("identity.case_ids must be unique nonempty strings")
    groups = identity.get("group_ids")
    if (
        not isinstance(groups, dict)
        or set(groups) != set(case_ids)
        or any(not _nonempty(group_id) for group_id in groups.values())
    ):
        raise ValueError("identity.group_ids must map every case to a nonempty source group")
    if not _nonempty(identity.get("model")):
        raise ValueError("identity.model must name the frozen Reader")
    if not _nonempty(identity.get("source_identity_sha256")):
        raise ValueError("identity.source_identity_sha256 must identify the mechanism run")
    if "metric_names" in identity:
        names = identity["metric_names"]
        if not isinstance(names, list) or set(names) != set(METRICS):
            raise ValueError("identity.metric_names must contain the four frozen LoCoMo metrics")
    expected = len(case_ids) * len(ARMS)
    if "expected_result_rows" in manifest and manifest["expected_result_rows"] != expected:
        raise ValueError("manifest expected_result_rows differs from frozen Cartesian coverage")
    return identity


def _key(row: dict[str, Any], name: str, cases: frozenset[str]) -> Key:
    case_id, arm, budget = row.get("case_id"), row.get("arm"), row.get("budget_calls")
    if (
        not isinstance(case_id, str)
        or case_id not in cases
        or not isinstance(arm, str)
        or arm not in ARMS
        or type(budget) is not int
        or budget != BUDGET_CALLS
    ):
        raise ValueError(f"{name} contains an unknown case, arm, or budget: {case_id, arm, budget}")
    return case_id, arm, budget


def _index_results(
    rows: list[dict[str, Any]], identity: dict[str, Any],
) -> tuple[dict[Key, dict[str, Any]], int]:
    cases = frozenset(identity["case_ids"])
    results: dict[Key, dict[str, Any]] = {}
    old_eligibility: dict[str, bool] = {}
    for row in rows:
        key = _key(row, "results.jsonl", cases)
        if key in results:
            raise ValueError(f"Duplicate results.jsonl cell: {key}")
        case_id = key[0]
        if row.get("group_id") != identity["group_ids"][case_id]:
            raise ValueError(f"Result {key} differs from frozen group_id")
        if row.get("status") not in COMPLETE_STATUSES:
            raise ValueError(f"Result {key} is not complete: {row.get('status')}")
        answer = row.get("answer")
        if not _nonempty(answer) or row.get("answer_sha256") != content_hash(answer):
            raise ValueError(f"Result {key} has an invalid answer or answer_sha256")
        usage = _usage(row.get("reader_usage"), f"Result {key}.reader_usage")
        if usage["calls"] > BUDGET_CALLS:
            raise ValueError(f"Result {key} exceeds its three-call Reader budget")
        diagnostics = row.get("diagnostics")
        if not isinstance(diagnostics, dict):
            raise ValueError(f"Result {key}.diagnostics must be an object")
        eligible = row.get("vcr_eligible")
        if type(eligible) is not bool:
            raise ValueError(f"Result {key}.vcr_eligible must be boolean")
        if case_id in old_eligibility and old_eligibility[case_id] != eligible:
            raise ValueError(f"Conflicting historical vcr_eligible for case {case_id}")
        old_eligibility[case_id] = eligible
        results[key] = row
    expected = {(case_id, arm, BUDGET_CALLS) for case_id in cases for arm in ARMS}
    if set(results) != expected:
        missing = sorted(expected - set(results))
        raise ValueError(
            f"Incomplete results.jsonl: {len(missing)} missing planned cells; {missing[:5]}"
        )

    omitted_total = 0
    for case_id in identity["case_ids"]:
        old = results[(case_id, "NO_VAR", BUDGET_CALLS)]
        direct = results[(case_id, "NO_VAR_DIRECT", BUDGET_CALLS)]
        diagnostics = direct["diagnostics"]
        if diagnostics.get("reader_physical_calls") != 0:
            raise ValueError(f"Joint case {case_id} must replay with zero new Reader calls")
        omitted = diagnostics.get("omitted_verifier_calls")
        if type(omitted) is not int or omitted not in (0, 1):
            raise ValueError(f"Joint case {case_id}.omitted_verifier_calls must be zero or one")
        if direct["reader_usage"]["calls"] != old["reader_usage"]["calls"] - omitted:
            raise ValueError(
                f"Joint case {case_id} logical calls do not equal NO_VAR minus verifier"
            )
        stage = diagnostics.get("stage_diagnostics")
        if omitted:
            old_stages = old["diagnostics"].get("stage_diagnostics")
            old_vcr = (
                old_stages.get("VCR_AFTER_AR_NO_VAR") if isinstance(old_stages, dict) else None
            )
            old_calls = old_vcr.get("calls") if isinstance(old_vcr, dict) else None
            if (
                not isinstance(old_calls, list)
                or sum(isinstance(call, dict) and call.get("stage") == "semantic_verification"
                       for call in old_calls) != 1
            ):
                raise ValueError(f"Joint case {case_id} has no reached historical verifier")
            joint_vcr = stage.get("VCR_AFTER_AR_NO_VAR") if isinstance(stage, dict) else None
            if not isinstance(joint_vcr, dict) or joint_vcr.get("status") != "accepted_direct":
                raise ValueError(f"Joint case {case_id} lacks accepted_direct replay diagnostics")
        elif direct["answer"] != old["answer"]:
            raise ValueError(f"Joint case {case_id} changed without omitting a verifier")
        omitted_total += omitted
    return results, omitted_total


def _index_scores(
    rows: list[dict[str, Any]], identity: dict[str, Any],
    results: dict[Key, dict[str, Any]],
) -> dict[Key, dict[str, Any]]:
    cases = frozenset(identity["case_ids"])
    scores: dict[Key, dict[str, Any]] = {}
    references: dict[str, bool] = {}
    same_answer: dict[tuple[str, str], tuple[dict[str, Any], Any]] = {}
    for row in rows:
        key = _key(row, "scores.jsonl", cases)
        if key in scores:
            raise ValueError(f"Duplicate scores.jsonl cell: {key}")
        if key not in results:
            raise ValueError(f"Score {key} has no matching result")
        if row.get("status") not in COMPLETE_STATUSES:
            raise ValueError(f"Score {key} is not complete: {row.get('status')}")
        result = results[key]
        if row.get("answer_sha256") != result["answer_sha256"]:
            raise ValueError(f"Score {key} is bound to a different answer")
        if "group_id" in row and row["group_id"] != result["group_id"]:
            raise ValueError(f"Score {key} has a conflicting group_id")
        if "vcr_eligible" in row and row["vcr_eligible"] is not result["vcr_eligible"]:
            raise ValueError(f"Score {key} has conflicting historical vcr_eligible")
        reference_abstains = row.get("reference_abstains")
        if type(reference_abstains) is not bool:
            raise ValueError(f"Score {key}.reference_abstains must be boolean")
        if key[0] in references and references[key[0]] != reference_abstains:
            raise ValueError(f"Conflicting reference_abstains for case {key[0]}")
        references[key[0]] = reference_abstains
        metrics = row.get("metrics")
        if not isinstance(metrics, dict) or set(metrics) != set(METRICS):
            raise ValueError(f"Score {key} must contain exactly the four LoCoMo metrics")
        for metric, value in metrics.items():
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Score {key}.{metric} must be a finite fraction in [0, 1]")
        answer_key = (key[0], result["answer_sha256"])
        value = (metrics, row.get("score_key"))
        if answer_key in same_answer and same_answer[answer_key] != value:
            raise ValueError(f"Same answer has conflicting scores for case {key[0]}")
        same_answer[answer_key] = value
        scores[key] = row
    if set(scores) != set(results):
        missing = sorted(set(results) - set(scores))
        raise ValueError(
            f"Incomplete scores.jsonl: {len(missing)} missing planned cells; {missing[:5]}"
        )
    return scores


def _usage_summary(rows: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    known = [row for row in rows if row["reader_usage"]["usage_complete"]]
    counts = ("input_tokens", "output_tokens", "reasoning_tokens")
    known_tokens = {
        field: sum(row["reader_usage"][field] for row in known) for field in counts
    }
    return {
        "n_result_rows": len(rows),
        "usage_complete_rows": len(known),
        "calls": sum(row["reader_usage"]["calls"] for row in rows),
        "tokens": known_tokens if len(known) == len(rows) else None,
        "known_subset_tokens": known_tokens,
        "elapsed_seconds": sum(row["reader_usage"]["elapsed_seconds"] for row in rows),
        "elapsed_seconds_status": (
            "historical_post_upstream_stage_sum" if arm in BASELINES
            else "counterfactual_no_var_stage_sum_minus_historical_verifier"
        ),
        "scope": (
            "logical additional Reader work after shared SC/PG, not full-pipeline cost; "
            "elapsed seconds are historical or reconstructed stage sums, not same-run latency"
        ),
    }


def _change_counts(
    case_ids: list[str], baseline: str, scores: dict[Key, dict[str, Any]], metric: str,
) -> dict[str, int]:
    counts = {"improved": 0, "worsened": 0, "unchanged": 0}
    for case_id in case_ids:
        before = _metric(scores[(case_id, baseline, BUDGET_CALLS)], metric)
        after = _metric(scores[(case_id, "NO_VAR_DIRECT", BUDGET_CALLS)], metric)
        change = after - before
        outcome = "improved" if change > 1e-12 else "worsened" if change < -1e-12 else "unchanged"
        counts[outcome] += 1
    return counts


def _comparison(
    case_ids: list[str], baseline: str, identity: dict[str, Any],
    results: dict[Key, dict[str, Any]], scores: dict[Key, dict[str, Any]],
    *, draws: int, seed: int,
) -> dict[str, Any]:
    groups = identity["group_ids"]
    metrics: dict[str, Any] = {}
    for metric in REPORTED_METRICS:
        values = [
            (groups[case_id],
             _metric(scores[(case_id, "NO_VAR_DIRECT", BUDGET_CALLS)], metric)
             - _metric(scores[(case_id, baseline, BUDGET_CALLS)], metric))
            for case_id in case_ids
        ]
        summary = _metric_summary(
            values, metric, draws=draws,
            seed=_seed_for(seed, "joint", f"NO_VAR_DIRECT-{baseline}", metric),
        )
        metrics[metric] = {
            "estimand": summary["estimand"],
            "n_questions": summary["n_questions"],
            "n_groups": summary["n_groups"],
            "delta_pp": summary["value_percent"],
            "ci95_pp": summary["ci95_percent"],
            "ci_status": summary["ci_status"],
            "question_outcomes": _change_counts(case_ids, baseline, scores, metric),
        }
    return {
        "baseline": baseline,
        "candidate": "NO_VAR_DIRECT",
        "direction": f"NO_VAR_DIRECT minus {baseline}",
        "n_paired_questions": len(case_ids),
        "n_paired_groups": len({groups[case_id] for case_id in case_ids}),
        "answer_changed": sum(
            results[(case_id, baseline, BUDGET_CALLS)]["answer"]
            != results[(case_id, "NO_VAR_DIRECT", BUDGET_CALLS)]["answer"]
            for case_id in case_ids
        ),
        "logical_calls_delta": sum(
            results[(case_id, "NO_VAR_DIRECT", BUDGET_CALLS)]["reader_usage"]["calls"]
            - results[(case_id, baseline, BUDGET_CALLS)]["reader_usage"]["calls"]
            for case_id in case_ids
        ),
        "metrics": metrics,
    }


def analyze(
    directory: str | Path, *, bootstrap_draws: int = 50_000, seed: int = 20261109,
) -> dict[str, Any]:
    """Audit every planned cell and write descriptive development reports."""
    if type(bootstrap_draws) is not int or not 1 <= bootstrap_draws <= 1_000_000:
        raise ValueError("bootstrap_draws must be an integer from 1 to 1,000,000")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    root = Path(directory)
    manifest_path = root / "manifest.json"
    results_path = root / "results.jsonl"
    scores_path = root / "scores.jsonl"
    manifest = _read_object(manifest_path)
    identity = _identity(manifest)
    results_sha = _check_input_hash(manifest, results_path, "results_sha256")
    scores_sha = _check_input_hash(manifest, scores_path, "scores_sha256")
    results, omitted_count = _index_results(_read_jsonl(results_path), identity)
    scores = _index_scores(_read_jsonl(scores_path), identity, results)
    physical = _physical_usage(root, manifest)
    if physical["available"]:
        physical["scope"] = (
            "new physical attempts in this joint run, including Judge and any failed calls; "
            "baseline Reader calls are historical and joint inference requires zero new "
            "Reader calls"
        )
    case_ids = identity["case_ids"]
    groups = identity["group_ids"]
    arms: dict[str, Any] = {}
    for arm in ARMS:
        rows = [results[(case_id, arm, BUDGET_CALLS)] for case_id in case_ids]
        arms[arm] = {
            "metrics": {
                metric: _metric_summary(
                    [(groups[case_id], _metric(scores[(case_id, arm, BUDGET_CALLS)], metric))
                     for case_id in case_ids],
                    metric, draws=bootstrap_draws,
                    seed=_seed_for(seed, "joint", arm, metric),
                )
                for metric in REPORTED_METRICS
            },
            "logical_reader_usage": _usage_summary(rows, arm),
        }
    report = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "source": {
            "run_dir": str(root.resolve()),
            "manifest_sha256": _file_sha256(manifest_path),
            "identity_sha256": manifest["identity_sha256"],
            "results_sha256": results_sha,
            "scores_sha256": scores_sha,
            "source_mechanism_identity_sha256": identity["source_identity_sha256"],
            "manifest_status": manifest.get("status"),
        },
        "identity": {
            "model": identity["model"],
            "judge_model": identity.get("judge_model"),
            "dataset_mode": identity.get("dataset_mode"),
            "arms": list(ARMS),
            "budget_calls": BUDGET_CALLS,
            "n_cases": len(case_ids),
            "n_groups": len(set(groups.values())),
        },
        "coverage": {
            "expected_result_rows": len(case_ids) * len(ARMS),
            "result_rows": len(results),
            "score_rows": len(scores),
            "omitted_historical_verifier_calls": omitted_count,
            "joint_answer_changed_vs_no_var": sum(
                results[(case_id, "NO_VAR_DIRECT", BUDGET_CALLS)]["answer"]
                != results[(case_id, "NO_VAR", BUDGET_CALLS)]["answer"]
                for case_id in case_ids
            ),
        },
        "protocol": {
            "population": "all planned development questions",
            "selection": (
                "NO_VAR_DIRECT was selected after inspecting the four-arm mechanism results; "
                "this is adaptive development analysis, not independent held-out confirmation"
            ),
            "candidate": (
                "replay NO_VAR inference exactly, then directly accept a valid EDIT whose "
                "historical semantic verifier was reached; no new Reader generation calls"
            ),
            "metric_input_scale": "fraction in [0, 1]",
            "metric_output_scale": (
                "percent; differences and confidence intervals in percentage points"
            ),
            "f1_estimand": "equal-weight mean of within-conversation question F1 means",
            "judge_estimand": (
                "question average; judge_mean averages three dimensions per question"
            ),
            "comparison_direction": "NO_VAR_DIRECT minus named baseline",
            "bootstrap": {
                "method": "paired whole-conversation percentile",
                "draws": bootstrap_draws,
                "seed": seed,
                "confidence": 0.95,
                "scope": (
                    "conversation sampling variation; not repeated-run or selection uncertainty"
                ),
            },
            "question_outcomes": (
                "improved/worsened/unchanged count per question on each metric; "
                "absolute score differences at most 1e-12 count as unchanged"
            ),
            "cost_scope": (
                "Per-arm calls are logical additional Reader work after shared SC/PG, not "
                "complete pipeline cost. FULL and NO_VAR costs are historical; joint elapsed "
                "seconds are reconstructed by subtracting omitted verifier stages and are "
                "not same-run latency. Physical usage is a separate new-attempt log; never "
                "sum logical counterfactual costs as physical calls."
            ),
            "interpretation": (
                "Descriptive paired intervals do not correct for adaptive candidate selection. "
                "An interval crossing zero does not establish equivalence."
            ),
        },
        "physical_usage": physical,
        "arms": arms,
        "comparisons_vs_baseline": {
            baseline: _comparison(
                case_ids, baseline, identity, results, scores,
                draws=bootstrap_draws, seed=seed,
            )
            for baseline in BASELINES
        },
    }
    atomic_write_json(root / "report.json", report)
    (root / "RESULTS.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def _number(value: float | None, *, signed: bool = False) -> str:
    if value is None:
        return "—"
    return f"{value:+.2f}" if signed else f"{value:.2f}"


def _interval(value: list[float] | None) -> str:
    if value is None:
        return "unavailable (<2 conversations)"
    return f"[{value[0]:+.2f}, {value[1]:+.2f}]"


def render_markdown(report: dict[str, Any]) -> str:
    """Make the development-only status visible beside every result table."""
    coverage = report["coverage"]
    lines = [
        "# EviMem joint candidate: NO_VAR_DIRECT", "",
        "**Adaptive development selection.** NO_VAR_DIRECT was chosen after the four-arm "
        "mechanism results were inspected. The comparisons below are descriptive and do "
        "not provide independent held-out confirmation.", "",
        f"**Complete:** {coverage['result_rows']} / {coverage['expected_result_rows']} "
        f"result cells and {coverage['score_rows']} / {coverage['expected_result_rows']} "
        "score cells.", "",
        f"{report['identity']['n_cases']} questions from {report['identity']['n_groups']} "
        f"conversations; Reader `{report['identity']['model']}`, three-call cap. "
        f"Source mechanism identity `{report['source']['source_mechanism_identity_sha256']}`.", "",
        "Scores are percentages. F1 weights conversations equally after averaging their "
        "questions; Judge dimensions and their mean average questions. Differences are "
        "NO_VAR_DIRECT minus the named baseline, in percentage points. Intervals resample "
        "paired whole conversations.", "",
        "| Arm | Group-macro F1 | Judge accuracy | Judge relevance | Judge completeness | "
        "Judge mean | Logical Reader calls after SC/PG |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        data = report["arms"][arm]
        metrics = data["metrics"]
        lines.append(
            f"| {arm} | {_number(metrics['f1']['value_percent'])} | "
            f"{_number(metrics['judge_accuracy']['value_percent'])} | "
            f"{_number(metrics['judge_relevance']['value_percent'])} | "
            f"{_number(metrics['judge_completeness']['value_percent'])} | "
            f"{_number(metrics['judge_mean']['value_percent'])} | "
            f"{data['logical_reader_usage']['calls']} |"
        )
    lines.extend([
        "", "| Comparison | Δ group-macro F1 [95% CI] | Δ Judge mean [95% CI] | "
        "Answers changed | Logical call difference |",
        "|---|---:|---:|---:|---:|",
    ])
    for baseline in BASELINES:
        comparison = report["comparisons_vs_baseline"][baseline]
        f1 = comparison["metrics"]["f1"]
        judge = comparison["metrics"]["judge_mean"]
        lines.append(
            f"| NO_VAR_DIRECT − {baseline} | {_number(f1['delta_pp'], signed=True)} "
            f"{_interval(f1['ci95_pp'])} | {_number(judge['delta_pp'], signed=True)} "
            f"{_interval(judge['ci95_pp'])} | {comparison['answer_changed']} | "
            f"{comparison['logical_calls_delta']:+d} |"
        )
    lines.extend([
        "", "| Baseline | Metric | Improved questions | Worsened questions | "
        "Unchanged questions |",
        "|---|---|---:|---:|---:|",
    ])
    for baseline in BASELINES:
        metrics = report["comparisons_vs_baseline"][baseline]["metrics"]
        for metric in ("f1", "judge_mean"):
            counts = metrics[metric]["question_outcomes"]
            lines.append(
                f"| {baseline} | {metric} | {counts['improved']} | "
                f"{counts['worsened']} | {counts['unchanged']} |"
            )
    lines.extend([
        "", f"Historical verifier calls omitted by the joint replay: "
        f"{coverage['omitted_historical_verifier_calls']}. Answers changed relative "
        f"to NO_VAR: {coverage['joint_answer_changed_vs_no_var']}.", "",
        "The three arms' Reader counts are logical work after shared SC/PG, not complete "
        "pipeline cost. FULL and NO_VAR are historical; joint elapsed seconds in `report.json` "
        "are reconstructed stage sums, not same-run measured latency.", "",
    ])
    physical = report["physical_usage"]
    if physical["available"]:
        summary = physical["summary"]
        lines.extend([
            f"New physical attempts recorded for this joint run: {summary['calls']} total, "
            f"{summary['successful_calls']} successful, {summary['failed_calls']} failed. "
            "Joint inference made zero new Reader calls; this separate log can include Judge "
            "attempts for newly scored answers.", "",
        ])
    else:
        lines.extend(["A physical request log was not provided for this joint run.", ""])
    lines.extend([
        "The candidate was chosen on these development data. Its paired bootstrap intervals "
        "do not account for that selection, and an interval crossing zero does not establish "
        "equivalence. All component differences and question-level outcome counts are in "
        "`report.json`.", "",
        f"Bootstrap: {report['protocol']['bootstrap']['draws']:,} paired whole-conversation "
        f"draws (seed {report['protocol']['bootstrap']['seed']}).", "",
    ])
    return "\n".join(lines)
