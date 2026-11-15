"""Offline analysis of the frozen four-arm EviMem mechanism experiment.

All planned cells must be present and successfully scored. The primary
population is every planned question; the pre-score VCR-eligible cohort is a
conditional diagnostic. Scores are percentages and differences are percentage
points. This module makes no Reader or Judge requests.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from agents_memory.checkpoint import atomic_write_json, content_hash

SCHEMA_VERSION = 1
ARMS = ("FULL", "NO_VAR", "VCR_DIRECT", "VCR_GENERIC")
BUDGET_CALLS = 3
METRICS = ("f1", "judge_accuracy", "judge_relevance", "judge_completeness")
JUDGE_PARTS = METRICS[1:]
REPORTED_METRICS = (*METRICS, "judge_mean")
COMPLETE_STATUSES = frozenset({"ok", "complete", "budget_exhausted"})
USAGE_COUNTS = ("calls", "input_tokens", "output_tokens", "reasoning_tokens")
USAGE_FIELDS = (*USAGE_COUNTS, "elapsed_seconds", "usage_complete")

Key = tuple[str, str, int]


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Duplicate JSON key: {key}")
        value[key] = item
    return value


def _read_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_no_duplicate_keys)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"Cannot read {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    raise ValueError(f"{path.name}:{number} is blank")
                try:
                    row = json.loads(line, object_pairs_hook=_no_duplicate_keys)
                except (json.JSONDecodeError, ValueError) as exc:
                    raise ValueError(f"Invalid JSON at {path.name}:{number}: {exc}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"{path.name}:{number} must be a JSON object")
                rows.append(row)
    except OSError as exc:
        raise ValueError(f"Cannot read {path.name}: {exc}") from exc
    return rows


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise ValueError(f"Cannot read {path.name}: {exc}") from exc
    return digest.hexdigest()


def _nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _identity(manifest: dict[str, Any]) -> dict[str, Any]:
    identity = manifest.get("identity")
    if not isinstance(identity, dict):
        raise ValueError("manifest.json must contain a frozen identity object")
    if manifest.get("identity_sha256") != content_hash(identity):
        raise ValueError("manifest identity_sha256 does not match its identity")
    if identity.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported mechanism identity schema_version")
    arms = identity.get("arms")
    if not isinstance(arms, list) or len(arms) != len(ARMS) or set(arms) != set(ARMS):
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
        raise ValueError("identity.model must name the frozen Reader model")
    if not _nonempty(identity.get("source_identity_sha256")):
        raise ValueError("identity.source_identity_sha256 must identify the source run")
    if "metric_names" in identity and set(identity["metric_names"]) != set(METRICS):
        raise ValueError("identity.metric_names must contain the four frozen LoCoMo metrics")
    expected = len(case_ids) * len(ARMS)
    if "expected_result_rows" in manifest and manifest["expected_result_rows"] != expected:
        raise ValueError("manifest expected_result_rows differs from frozen Cartesian coverage")
    return identity


def _check_input_hash(manifest: dict[str, Any], path: Path, field: str) -> str:
    expected = manifest.get(field)
    if not _nonempty(expected):
        raise ValueError(f"manifest {field} is required for complete-run analysis")
    actual = _file_sha256(path)
    if actual != expected:
        raise ValueError(f"{path.name} SHA-256 does not match manifest {field}")
    return actual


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


def _usage(value: Any, name: str) -> dict[str, int | float | bool]:
    if not isinstance(value, dict) or any(field not in value for field in USAGE_FIELDS):
        raise ValueError(f"{name} must contain {list(USAGE_FIELDS)}")
    for field in USAGE_COUNTS:
        if type(value[field]) is not int or value[field] < 0:
            raise ValueError(f"{name}.{field} must be a nonnegative integer")
    elapsed = value["elapsed_seconds"]
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError(f"{name}.elapsed_seconds must be finite and nonnegative")
    if type(value["usage_complete"]) is not bool:
        raise ValueError(f"{name}.usage_complete must be boolean")
    return {field: value[field] for field in USAGE_FIELDS}


def _index_results(
    rows: list[dict[str, Any]], identity: dict[str, Any]
) -> tuple[dict[Key, dict[str, Any]], dict[str, bool]]:
    cases = frozenset(identity["case_ids"])
    results: dict[Key, dict[str, Any]] = {}
    eligibility: dict[str, bool] = {}
    for row in rows:
        key = _key(row, "results.jsonl", cases)
        if key in results:
            raise ValueError(f"Duplicate results.jsonl cell: {key}")
        case_id = key[0]
        if row.get("group_id") != identity["group_ids"][case_id]:
            raise ValueError(f"Result {key} differs from frozen group_id")
        eligible = row.get("vcr_eligible")
        if type(eligible) is not bool:
            raise ValueError(f"Result {key}.vcr_eligible must be boolean")
        if case_id in eligibility and eligibility[case_id] != eligible:
            raise ValueError(f"Conflicting vcr_eligible for case {case_id}")
        eligibility[case_id] = eligible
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
        if "eligible" in diagnostics and diagnostics["eligible"] is not eligible:
            raise ValueError(f"Result {key} diagnostics disagree on VCR eligibility")
        results[key] = row
    expected = {(case_id, arm, BUDGET_CALLS) for case_id in cases for arm in ARMS}
    if set(results) != expected:
        missing = sorted(expected - set(results))
        raise ValueError(
            f"Incomplete results.jsonl: {len(missing)} missing planned cells; {missing[:5]}"
        )
    for case_id in identity["case_ids"]:
        if not eligibility[case_id]:
            original = results[(case_id, "FULL", BUDGET_CALLS)]
            for arm in ("VCR_DIRECT", "VCR_GENERIC"):
                control = results[(case_id, arm, BUDGET_CALLS)]
                if control["answer"] != original["answer"]:
                    raise ValueError(f"Ineligible case {case_id} changed under {arm}")
                if control["reader_usage"]["calls"] != original["reader_usage"]["calls"]:
                    raise ValueError(f"Ineligible case {case_id} has extra logical {arm} calls")
    return results, eligibility


def _index_scores(
    rows: list[dict[str, Any]], identity: dict[str, Any],
    results: dict[Key, dict[str, Any]], eligibility: dict[str, bool],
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
        if "vcr_eligible" in row and row["vcr_eligible"] is not eligibility[key[0]]:
            raise ValueError(f"Score {key} has conflicting vcr_eligible")
        reference_abstains = row.get("reference_abstains")
        if type(reference_abstains) is not bool:
            raise ValueError(f"Score {key}.reference_abstains must be boolean")
        if key[0] in references and references[key[0]] != reference_abstains:
            raise ValueError(f"Conflicting reference_abstains for case {key[0]}")
        references[key[0]] = reference_abstains
        metrics = row.get("metrics")
        if not isinstance(metrics, dict) or set(metrics) != set(METRICS):
            raise ValueError(f"Score {key} must contain exactly the four LoCoMo metrics")
        for name, value in metrics.items():
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Score {key}.{name} must be a finite fraction in [0, 1]")
        answer_key = (key[0], result["answer_sha256"])
        comparison = (metrics, row.get("score_key"))
        if answer_key in same_answer and same_answer[answer_key] != comparison:
            raise ValueError(f"Same answer has conflicting scores for case {key[0]}")
        same_answer[answer_key] = comparison
        scores[key] = row
    expected = set(results)
    if set(scores) != expected:
        missing = sorted(expected - set(scores))
        raise ValueError(
            f"Incomplete scores.jsonl: {len(missing)} missing planned cells; {missing[:5]}"
        )
    return scores


def _metric(score: dict[str, Any], name: str) -> float:
    if name == "judge_mean":
        return sum(float(score["metrics"][part]) for part in JUDGE_PARTS) / len(JUDGE_PARTS)
    return float(score["metrics"][name])


def _estimate(values: list[tuple[str, float]], name: str) -> float | None:
    if not values:
        return None
    if name == "f1":
        groups: dict[str, list[float]] = defaultdict(list)
        for group_id, value in values:
            groups[group_id].append(value)
        return sum(sum(group) / len(group) for group in groups.values()) / len(groups)
    return sum(value for _, value in values) / len(values)


def _seed_for(seed: int, subset: str, arm: str, metric: str) -> int:
    payload = f"{seed}|{subset}|{arm}|{metric}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _bootstrap_ci(
    values: list[tuple[str, float]], name: str, *, draws: int, seed: int,
) -> list[float] | None:
    groups: dict[str, list[float]] = defaultdict(list)
    for group_id, value in values:
        groups[group_id].append(value)
    if len(groups) < 2:
        return None
    ordered = [groups[group_id] for group_id in sorted(groups)]
    sums = np.asarray([sum(group) for group in ordered], dtype=np.float64)
    counts = np.asarray([len(group) for group in ordered], dtype=np.float64)
    means = sums / counts
    n_groups = len(ordered)
    estimates = np.empty(draws, dtype=np.float64)
    rng = np.random.default_rng(seed)
    batch_size = max(1, min(2000, 2_000_000 // n_groups))
    for start in range(0, draws, batch_size):
        end = min(draws, start + batch_size)
        picks = rng.integers(0, n_groups, size=(end - start, n_groups), dtype=np.int32)
        if name == "f1":
            estimates[start:end] = means[picks].mean(axis=1)
        else:
            estimates[start:end] = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low, high = np.quantile(estimates, [0.025, 0.975])
    return [100 * float(low), 100 * float(high)]


def _metric_summary(
    values: list[tuple[str, float]], name: str, *, draws: int, seed: int,
) -> dict[str, Any]:
    estimate = _estimate(values, name)
    groups = len({group_id for group_id, _ in values})
    return {
        "estimand": "equally weighted group-macro F1" if name == "f1" else "question average",
        "n_questions": len(values),
        "n_groups": groups,
        "value_percent": 100 * estimate if estimate is not None else None,
        "ci95_percent": _bootstrap_ci(values, name, draws=draws, seed=seed),
        "ci_status": "available" if groups >= 2 else "fewer_than_two_independent_groups",
    }


def _logical_usage(rows: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    known = [row for row in rows if row["reader_usage"]["usage_complete"]]
    complete = len(known) == len(rows)
    known_tokens = {
        field: sum(row["reader_usage"][field] for row in known)
        for field in USAGE_COUNTS[1:]
    }
    return {
        "n_result_rows": len(rows),
        "usage_complete_rows": len(known),
        "calls": sum(row["reader_usage"]["calls"] for row in rows),
        "tokens": known_tokens if complete else None,
        "known_subset_tokens": known_tokens,
        "elapsed_seconds": sum(row["reader_usage"]["elapsed_seconds"] for row in rows),
        "elapsed_seconds_status": (
            "counterfactual_stage_sum_eligible_historical_minus_verifier_plus_new_generic"
            if arm == "VCR_GENERIC" else
            "counterfactual_stage_sum_eligible_historical_minus_verifier"
            if arm == "VCR_DIRECT" else
            "historical_stage_elapsed_sum" if arm == "FULL" else "new_stage_elapsed_sum"
        ),
        "scope": (
            "logical standalone-equivalent additional Reader work after shared SC/PG; "
            "excludes upstream and is not complete pipeline end-to-end cost"
        ),
    }


def _vcr_diagnostics(row: dict[str, Any]) -> dict[str, Any]:
    diagnostics = row["diagnostics"]
    name = "VCR_AFTER_AR" if row["arm"] == "FULL" else "VCR_AFTER_AR_NO_VAR"
    if row["arm"] in ("FULL", "NO_VAR"):
        stages = diagnostics.get("stage_diagnostics")
        if isinstance(stages, dict) and isinstance(stages.get(name), dict):
            return stages[name]
        if row["arm"] == "FULL" and "historical_vcr_status" in diagnostics:
            return {"status": diagnostics["historical_vcr_status"]}
        return {}
    return diagnostics


def _diagnostic_counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    stage_status: Counter[str] = Counter()
    routed: Counter[str] = Counter()
    proposal: Counter[str] = Counter()
    decision: Counter[str] = Counter()
    verification: Counter[str] = Counter()
    eligibility_reasons: Counter[str] = Counter()
    accepted_edits = 0
    def label(value: Any) -> str:
        return value if _nonempty(value) else "not_recorded"

    for row in rows:
        arm = row["arm"]
        diagnostics = _vcr_diagnostics(row)
        status = diagnostics.get("status")
        stage_status[label(status)] += 1
        route = diagnostics.get("routed")
        routed[str(route).lower() if type(route) is bool else "not_recorded"] += 1
        validated = diagnostics.get("proposal_validation")
        proposed = validated.get("decision") if isinstance(validated, dict) else None
        proposal[label(proposed)] += 1
        final = diagnostics.get("decision")
        decision[label(final)] += 1
        verified = diagnostics.get("verification_status")
        verification[label(verified)] += 1
        reason = diagnostics.get("eligibility_reason")
        eligibility_reasons[label(reason)] += 1
        if (arm in ("FULL", "NO_VAR") and status == "accepted") or (
            arm == "VCR_DIRECT" and final == "EDIT"
        ) or (arm == "VCR_GENERIC" and verified == "accepted"):
            accepted_edits += 1
    return {
        "vcr_stage_status": dict(sorted(stage_status.items())),
        "vcr_routed": dict(sorted(routed.items())),
        "proposal_decision": dict(sorted(proposal.items())),
        "final_decision": dict(sorted(decision.items())),
        "verification_status": dict(sorted(verification.items())),
        "eligibility_reason": dict(sorted(eligibility_reasons.items())),
        "accepted_edits": accepted_edits,
        "not_recorded_means_unavailable": True,
    }


def _subset(
    name: str, case_ids: list[str], identity: dict[str, Any],
    results: dict[Key, dict[str, Any]], scores: dict[Key, dict[str, Any]],
    *, draws: int, seed: int,
) -> dict[str, Any]:
    groups = identity["group_ids"]
    arms: dict[str, Any] = {}
    comparisons: dict[str, Any] = {}
    for arm in ARMS:
        rows = [results[(case_id, arm, BUDGET_CALLS)] for case_id in case_ids]
        metrics = {
            metric: _metric_summary(
                [(groups[case_id], _metric(scores[(case_id, arm, BUDGET_CALLS)], metric))
                 for case_id in case_ids],
                metric, draws=draws, seed=_seed_for(seed, name, arm, metric),
            )
            for metric in REPORTED_METRICS
        }
        arms[arm] = {
            "metrics": metrics,
            "logical_reader_usage": _logical_usage(rows, arm),
            "diagnostics": _diagnostic_counts(rows),
            "answer_changed_vs_full": sum(
                results[(case_id, arm, BUDGET_CALLS)]["answer"]
                != results[(case_id, "FULL", BUDGET_CALLS)]["answer"]
                for case_id in case_ids
            ),
        }
        if arm == "FULL":
            continue
        deltas = {
            metric: [(groups[case_id],
                      _metric(scores[(case_id, arm, BUDGET_CALLS)], metric)
                      - _metric(scores[(case_id, "FULL", BUDGET_CALLS)], metric))
                     for case_id in case_ids]
            for metric in REPORTED_METRICS
        }
        comparisons[arm] = {
            "baseline": "FULL", "candidate": arm,
            "direction": f"{arm} minus FULL",
            "n_paired_questions": len(case_ids),
            "n_paired_groups": len({groups[case_id] for case_id in case_ids}),
            "answer_changed": arms[arm]["answer_changed_vs_full"],
            "metrics": {
                metric: {
                    **_metric_summary(
                        values, metric, draws=draws,
                        seed=_seed_for(seed, name, f"{arm}-FULL", metric),
                    ),
                    "delta_pp": 100 * estimate if (estimate := _estimate(values, metric))
                    is not None else None,
                }
                for metric, values in deltas.items()
            },
        }
        for metric in REPORTED_METRICS:
            value = comparisons[arm]["metrics"][metric]
            value["ci95_pp"] = value.pop("ci95_percent")
            value.pop("value_percent")
    return {
        "role": "primary" if name == "overall" else "conditional diagnostic",
        "n_questions": len(case_ids),
        "n_groups": len({groups[case_id] for case_id in case_ids}),
        "case_ids": case_ids,
        "arms": arms,
        "comparisons_vs_full": comparisons,
    }


def _physical_usage(directory: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    path = directory / "physical_usage.json"
    if not path.exists():
        if "physical_usage_sha256" in manifest:
            raise ValueError("manifest names a missing physical_usage.json")
        return {"available": False, "scope": "physical attempts not recorded"}
    digest = _file_sha256(path)
    if "physical_usage_sha256" in manifest and digest != manifest["physical_usage_sha256"]:
        raise ValueError("physical_usage.json SHA-256 differs from manifest")
    value = _read_object(path)
    for field in ("calls", "successful_calls", "failed_calls"):
        if type(value.get(field)) is not int or value[field] < 0:
            raise ValueError(f"physical_usage.json.{field} must be a nonnegative integer")
    if value["calls"] != value["successful_calls"] + value["failed_calls"]:
        raise ValueError("physical_usage.json physical call counts are inconsistent")
    return {
        "available": True,
        "sha256": digest,
        "summary": value,
        "scope": (
            "new physical completion attempts in this mechanism run, including Reader and "
            "Judge successes and failures; historical upstream/cache replays add no new "
            "attempts; never a sum of counterfactual arms"
        ),
    }


def analyze(
    directory: str | Path, *, bootstrap_draws: int = 50_000, seed: int = 20261109,
) -> dict[str, Any]:
    """Validate a complete frozen run, write both reports, and return the JSON report."""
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
    results, eligibility = _index_results(_read_jsonl(results_path), identity)
    scores = _index_scores(_read_jsonl(scores_path), identity, results, eligibility)
    physical = _physical_usage(root, manifest)
    case_ids = identity["case_ids"]
    eligible_ids = [case_id for case_id in case_ids if eligibility[case_id]]
    report = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "source": {
            "run_dir": str(root.resolve()),
            "manifest_sha256": _file_sha256(manifest_path),
            "identity_sha256": manifest["identity_sha256"],
            "results_sha256": results_sha,
            "scores_sha256": scores_sha,
            "source_identity_sha256": identity["source_identity_sha256"],
            "manifest_status": manifest.get("status"),
        },
        "identity": {
            "model": identity["model"],
            "judge_model": identity.get("judge_model"),
            "dataset_mode": identity.get("dataset_mode"),
            "kind": identity.get("kind"),
            "arms": list(ARMS),
            "budget_calls": BUDGET_CALLS,
            "n_cases": len(case_ids),
            "n_groups": len(set(identity["group_ids"].values())),
        },
        "coverage": {
            "expected_result_rows": len(case_ids) * len(ARMS),
            "result_rows": len(results),
            "score_rows": len(scores),
            "eligible_cases": len(eligible_ids),
            "eligible_groups": len({identity["group_ids"][case_id] for case_id in eligible_ids}),
        },
        "protocol": {
            "primary_population": "all frozen case_ids",
            "eligible_population": (
                "reference-free valid EDIT proposal whose original semantic verifier was reached "
                "within the frozen three-call cap; conditional mechanism diagnostic"
            ),
            "metric_input_scale": "fraction in [0, 1]",
            "metric_output_scale": (
                "percent; differences and confidence intervals in percentage points"
            ),
            "f1_estimand": "equal-weight mean of within-source-group question F1 means",
            "judge_estimand": (
                "mean across questions; judge_mean averages three dimensions per question"
            ),
            "comparison_direction": "control arm minus FULL",
            "bootstrap": {
                "method": "paired whole-source-group percentile",
                "draws": bootstrap_draws,
                "seed": seed,
                "confidence": 0.95,
                "scope": "source-group sampling variation, not repeated-model-run variation",
            },
            "cost_scope": (
                "Per-arm Reader usage is logical standalone-equivalent additional work after "
                "shared SC/PG, not full-pipeline end-to-end cost. Fixed-control elapsed_seconds "
                "is reconstructed by subtracting the historical verifier and, for GENERIC, "
                "adding the new verifier; it is not same-run measured latency. Physical usage "
                "is the separate log of new Reader and Judge attempts, including failures; "
                "never sum logical counterfactual arm costs as physical calls. Unknown token "
                "usage is not zero."
            ),
            "interpretation": (
                "A confidence interval crossing zero does not establish equivalence. "
                "The eligible cohort is diagnostic; no arm is selected by these results."
            ),
        },
        "physical_usage": physical,
        "subsets": {
            "overall": _subset(
                "overall", case_ids, identity, results, scores,
                draws=bootstrap_draws, seed=seed,
            ),
            "vcr_eligible": _subset(
                "vcr_eligible", eligible_ids, identity, results, scores,
                draws=bootstrap_draws, seed=seed,
            ),
        },
    }
    atomic_write_json(root / "report.json", report)
    (root / "RESULTS.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def _number(value: float | None, *, signed: bool = False) -> str:
    if value is None:
        return "—"
    return f"{value:+.2f}" if signed else f"{value:.2f}"


def _ci(value: list[float] | None) -> str:
    if value is None:
        return "unavailable (<2 groups)"
    return f"[{value[0]:+.2f}, {value[1]:+.2f}]"


def render_markdown(report: dict[str, Any]) -> str:
    """Render the audit summary without converting uncertainty into claims."""
    coverage = report["coverage"]
    lines = [
        "# EviMem frozen mechanism analysis", "",
        f"**Complete:** {coverage['result_rows']} / {coverage['expected_result_rows']} result "
        f"cells and {coverage['score_rows']} / {coverage['expected_result_rows']} score cells.",
        "",
        f"Reader: `{report['identity']['model']}`. Budget: {report['identity']['budget_calls']} "
        f"additional calls. Source identity: `{report['source']['source_identity_sha256']}`.",
        "",
        "Scores are percentages. Every difference is **control minus FULL**, in percentage "
        "points. F1 first averages questions within each source group, then weights groups "
        "equally. Judge dimensions and their mean average questions. Intervals resample "
        "paired whole source groups.", "",
    ]
    for name, title in (("overall", "Primary: all planned questions"),
                        ("vcr_eligible", "Diagnostic: VCR-eligible questions")):
        subset = report["subsets"][name]
        lines.extend([f"## {title}", "", f"{subset['n_questions']} questions from "
                      f"{subset['n_groups']} source groups.", ""])
        if not subset["n_questions"]:
            lines.extend([
                "No case met the pre-score eligibility rule; diagnostic estimates are unavailable.",
                "",
            ])
            continue
        lines.extend([
            "| Arm | Group-macro F1 | Judge accuracy | Judge relevance | Judge completeness | "
            "Judge mean | Changed answers vs FULL | Logical Reader calls |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for arm in ARMS:
            data = subset["arms"][arm]
            metrics = data["metrics"]
            lines.append(
                f"| {arm} | {_number(metrics['f1']['value_percent'])} | "
                f"{_number(metrics['judge_accuracy']['value_percent'])} | "
                f"{_number(metrics['judge_relevance']['value_percent'])} | "
                f"{_number(metrics['judge_completeness']['value_percent'])} | "
                f"{_number(metrics['judge_mean']['value_percent'])} | "
                f"{data['answer_changed_vs_full']} | {data['logical_reader_usage']['calls']} |"
            )
        lines.extend(["", "| Control minus FULL | Δ group-macro F1 [95% CI] | "
                      "Δ Judge mean [95% CI] | Paired questions |",
                      "|---|---:|---:|---:|"])
        for arm in ARMS[1:]:
            comparison = subset["comparisons_vs_full"][arm]
            f1, judge = comparison["metrics"]["f1"], comparison["metrics"]["judge_mean"]
            lines.append(
                f"| {arm} − FULL | {_number(f1['delta_pp'], signed=True)} "
                f"{_ci(f1['ci95_pp'])} | {_number(judge['delta_pp'], signed=True)} "
                f"{_ci(judge['ci95_pp'])} | {comparison['n_paired_questions']} |"
            )
        lines.extend([
            "",
            "All four metric components and all paired intervals are in `report.json`. "
            "The arm diagnostics there include VCR routing, proposal decisions, "
            "verification outcomes and accepted-edit counts; `not_recorded` marks "
            "an unavailable source field.",
            "",
        ])
    physical = report["physical_usage"]
    if physical["available"]:
        total = physical["summary"]
        lines.extend([
            f"New physical completion attempts in this mechanism run "
            f"(Reader and Judge together): "
            f"{total['calls']} total, {total['successful_calls']} successful, "
            f"{total['failed_calls']} failed. Source: `physical_usage.json` "
            f"(SHA-256 `{physical['sha256']}`).", "",
        ])
    else:
        lines.extend(["Observed physical completion attempts were not recorded.", ""])
    lines.extend([
        "Per-arm Reader costs are additional logical work after shared SC/PG, not complete "
        "pipeline end-to-end cost; their sum is not observed physical cost. For VCR_DIRECT "
        "and VCR_GENERIC, elapsed seconds in `report.json` are reconstructed by replacing "
        "the historical verifier, not same-run measured latency. Unknown token totals "
        "remain unknown.", "",
        "The eligible cohort was fixed by reference-free inference before judging and is a "
        "conditional mechanism diagnostic. An interval crossing zero does not establish "
        "equivalence; these development results do not select a winning arm.", "",
        f"Bootstrap: {report['protocol']['bootstrap']['draws']:,} paired whole-group draws "
        f"(seed {report['protocol']['bootstrap']['seed']}).", "",
    ])
    return "\n".join(lines)
