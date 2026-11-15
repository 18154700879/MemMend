"""Offline, paired analysis of a frozen EviMem validation run.

The analyzer never calls a Reader or Judge. It treats the manifest's identity
as the planned Cartesian product of cases, arms, and call budgets, and refuses
to label a run complete when any planned result or applicable score is absent.
All metric inputs are fractions in [0, 1]; reported scores are percentages and
reported differences are percentage points.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from agents_memory.checkpoint import content_hash

SCHEMA_VERSION = 1
ARMS = (
    "SC",
    "PG",
    "VAR",
    "VAR_AR",
    "VAR_VCR",
    "VAR_AR_VCR",
    "GENERIC_REVISION",
    "CRITIQUE_REWRITE",
)
FINAL_ARM = "VAR_AR_VCR"
FINAL_BASELINES = ("SC", "VAR", "VAR_AR", "VAR_VCR", "GENERIC_REVISION", "CRITIQUE_REWRITE")
METRIC_NAMES = ("f1", "judge_accuracy", "judge_relevance", "judge_completeness", "native_accuracy")
JUDGE_NAMES = ("judge_accuracy", "judge_relevance", "judge_completeness")
SUCCESSFUL_RESULTS = frozenset({"ok", "complete", "budget_exhausted"})
SUCCESSFUL_SCORES = frozenset({"ok", "complete", "budget_exhausted"})
DEFAULT_ABSTENTION_ANSWERS = ("None", "No information available")
USAGE_COUNT_KEYS = ("calls", "input_tokens", "output_tokens", "reasoning_tokens")
USAGE_KEYS = (*USAGE_COUNT_KEYS, "elapsed_seconds", "usage_complete")

Key = tuple[str, str, int]


def _is_nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _unique_strings(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a nonempty list")
    if any(not _is_nonempty_string(item) for item in value):
        raise ValueError(f"{name} must contain nonempty strings")
    if len(set(value)) != len(value):
        raise ValueError(f"{name} contains duplicates")
    return tuple(value)


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def _read_jsonl(path: Path, *, allow_partial: bool) -> tuple[list[dict[str, Any]], bool]:
    if not path.exists():
        if allow_partial:
            return [], True
        raise ValueError(f"Missing {path.name}; use --allow-partial for an incomplete run")
    rows: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    raise ValueError(f"{path.name}:{line_number} is blank")
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path.name}:{line_number}: {exc}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"{path.name}:{line_number} must be a JSON object")
                rows.append(row)
    except OSError as exc:
        raise ValueError(f"Cannot read {path.name}: {exc}") from exc
    return rows, False


def _sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_metric_names(value: Any, name: str) -> tuple[str, ...]:
    names = _unique_strings(value, name)
    unknown = set(names) - set(METRIC_NAMES)
    if unknown:
        raise ValueError(f"{name} contains unknown metrics: {sorted(unknown)}")
    return names


def _validate_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    identity = manifest.get("identity")
    if not isinstance(identity, dict):
        raise ValueError("manifest.json must contain a frozen identity object")
    arms = _unique_strings(identity.get("arms"), "identity.arms")
    study = identity.get("protocol", {}).get("study")
    if study == "source_edit_factorial_v1":
        from agents_memory.evimem_source_edit_factorial import DEFAULT_ARMS

        required_arms = DEFAULT_ARMS
        final_arm = "SOURCE_PATCH"
        final_baselines = tuple(arm for arm in DEFAULT_ARMS if arm != final_arm)
    elif study == "direct_revision_ablation_v1":
        from agents_memory.evimem_direct_ablation import DEFAULT_ARMS
        from agents_memory.evimem_direct_ablation import FINAL_ARM as DIRECT_FINAL

        required_arms = DEFAULT_ARMS
        final_arm = DIRECT_FINAL
        final_baselines = tuple(arm for arm in DEFAULT_ARMS if arm != DIRECT_FINAL)
    elif study == "coverage_revision_ablation_v1":
        from agents_memory.evimem_coverage_revision import DEFAULT_ARMS
        from agents_memory.evimem_coverage_revision import FINAL_ARM as COVERAGE_FINAL

        required_arms = DEFAULT_ARMS
        final_arm = COVERAGE_FINAL
        final_baselines = tuple(arm for arm in DEFAULT_ARMS if arm != COVERAGE_FINAL)
    elif study == "selected_revision_confirmation_v1":
        from agents_memory.evimem_selected_revision import DEFAULT_ARMS, SELECTED_ARM

        required_arms = DEFAULT_ARMS
        final_arm = SELECTED_ARM
        final_baselines = tuple(arm for arm in DEFAULT_ARMS if arm != SELECTED_ARM)
    elif study is None:
        required_arms, final_arm, final_baselines = ARMS, FINAL_ARM, FINAL_BASELINES
    else:
        raise ValueError("Unregistered analysis study")
    if set(arms) != set(required_arms):
        raise ValueError(f"identity.arms must contain exactly {list(required_arms)}")
    budgets = identity.get("budgets")
    if (
        not isinstance(budgets, list)
        or not budgets
        or any(type(value) is not int or value < 1 for value in budgets)
        or len(set(budgets)) != len(budgets)
    ):
        raise ValueError("identity.budgets must contain unique positive integers")
    if (study in {"selected_revision_confirmation_v1", "coverage_revision_ablation_v1",
                  "direct_revision_ablation_v1", "source_edit_factorial_v1"}
            and budgets != [3]):
        raise ValueError("Registered revision analysis requires the frozen budget three")
    case_ids = _unique_strings(identity.get("case_ids"), "identity.case_ids")
    if not _is_nonempty_string(identity.get("dataset_hash")):
        raise ValueError("identity.dataset_hash must be a nonempty string")
    if not _is_nonempty_string(identity.get("model")):
        raise ValueError("identity.model must be a nonempty string")
    if "identity_sha256" in manifest and manifest["identity_sha256"] != content_hash(identity):
        raise ValueError("manifest identity_sha256 does not match its identity")

    declared = identity.get("metric_names")
    if declared is None:
        raise ValueError("identity.metric_names is required to audit score completeness")
    if isinstance(declared, list):
        names = _validate_metric_names(declared, "identity.metric_names")
        metric_names_by_case = {case_id: names for case_id in case_ids}
    elif isinstance(declared, dict):
        if set(declared) != set(case_ids):
            raise ValueError("identity.metric_names must cover exactly the planned case IDs")
        metric_names_by_case = {
            case_id: _validate_metric_names(declared[case_id], f"metric_names[{case_id}]")
            for case_id in case_ids
        }
    else:
        raise ValueError("identity.metric_names must be a list or per-case object")

    group_ids = identity.get("group_ids")
    if group_ids is not None:
        if (
            not isinstance(group_ids, dict)
            or set(group_ids) != set(case_ids)
            or any(not _is_nonempty_string(value) for value in group_ids.values())
        ):
            raise ValueError("identity.group_ids must map every planned case to a group")

    abstention_answers = identity.get("abstention_answers", list(DEFAULT_ABSTENTION_ANSWERS))
    abstention_answers = _unique_strings(abstention_answers, "identity.abstention_answers")
    normalized_abstentions = tuple(answer.strip().casefold() for answer in abstention_answers)
    if len(set(normalized_abstentions)) != len(normalized_abstentions):
        raise ValueError("identity.abstention_answers has duplicate normalized answers")

    return {
        "identity": identity,
        "arms": arms,
        "arm_set": frozenset(arms),
        "final_arm": final_arm,
        "final_baselines": final_baselines,
        "budgets": tuple(sorted(budgets)),
        "budget_set": frozenset(budgets),
        "case_ids": case_ids,
        "case_id_set": frozenset(case_ids),
        "metric_names_by_case": metric_names_by_case,
        "group_ids": group_ids,
        "abstention_answers": abstention_answers,
        "normalized_abstentions": frozenset(normalized_abstentions),
    }


def _key(row: dict[str, Any], name: str, config: dict[str, Any]) -> Key:
    case_id, arm, budget = (row.get("case_id"), row.get("arm"), row.get("budget_calls"))
    if (
        not isinstance(case_id, str)
        or case_id not in config["case_id_set"]
        or not isinstance(arm, str)
        or arm not in config["arm_set"]
        or type(budget) is not int
        or budget not in config["budget_set"]
    ):
        raise ValueError(f"{name} contains an unknown case, arm, or budget: {case_id, arm, budget}")
    return case_id, arm, budget


def _validate_usage(value: Any, name: str) -> dict[str, int | float | bool]:
    if not isinstance(value, dict) or any(key not in value for key in USAGE_KEYS):
        raise ValueError(f"{name} must contain {list(USAGE_KEYS)}")
    for key in USAGE_COUNT_KEYS:
        item = value[key]
        if type(item) is not int or item < 0:
            raise ValueError(f"{name}.{key} must be a nonnegative integer")
    elapsed = value["elapsed_seconds"]
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError(f"{name}.elapsed_seconds must be finite and nonnegative")
    if type(value["usage_complete"]) is not bool:
        raise ValueError(f"{name}.usage_complete must be boolean")
    return {key: value[key] for key in USAGE_KEYS}


def _validate_upstream_usage(value: Any, name: str) -> dict[str, Any]:
    if isinstance(value, dict) and value.get("frozen_reuse") is True:
        return {"frozen_reuse": True, "historical_cost_unknown": True}
    return _validate_usage(value, name)


def _index_results(
    rows: list[dict[str, Any]], config: dict[str, Any]
) -> tuple[dict[Key, dict[str, Any]], dict[str, str], dict[str, dict[str, Any]]]:
    indexed: dict[Key, dict[str, Any]] = {}
    case_groups: dict[str, str] = {}
    case_upstream: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = _key(row, "results.jsonl", config)
        if key in indexed:
            raise ValueError(f"Duplicate results.jsonl row for {key}")
        group_id = row.get("group_id")
        if not _is_nonempty_string(group_id):
            raise ValueError(f"Result {key} has no valid group_id")
        assert isinstance(group_id, str)
        if key[0] in case_groups and case_groups[key[0]] != group_id:
            raise ValueError(f"Conflicting group_id for case {key[0]}")
        if config["group_ids"] is not None and config["group_ids"][key[0]] != group_id:
            raise ValueError(f"Result {key} differs from frozen group_id")
        case_groups[key[0]] = group_id
        status = row.get("status")
        if not _is_nonempty_string(status):
            raise ValueError(f"Result {key} has no valid status")
        answer = row.get("answer")
        if not isinstance(answer, str) or (status in SUCCESSFUL_RESULTS and not answer.strip()):
            raise ValueError(f"Result {key} has no valid answer")
        reader_usage = _validate_usage(row.get("reader_usage"), f"Result {key}.reader_usage")
        if key[1] in {"SC", "PG"} and reader_usage["calls"] != 0:
            raise ValueError(f"Frozen {key[1]} result {key} must have zero incremental calls")
        if reader_usage["calls"] > key[2]:
            raise ValueError(f"Result {key} exceeds its frozen incremental call budget")
        upstream = _validate_upstream_usage(
            row.get("upstream_usage"), f"Result {key}.upstream_usage"
        )
        if key[0] in case_upstream and case_upstream[key[0]] != upstream:
            raise ValueError(f"Conflicting shared upstream_usage for case {key[0]}")
        case_upstream[key[0]] = upstream
        indexed[key] = row
    return indexed, case_groups, case_upstream


def _index_scores(
    rows: list[dict[str, Any]], config: dict[str, Any], results: dict[Key, dict[str, Any]]
) -> tuple[dict[Key, dict[str, Any]], dict[str, bool]]:
    indexed: dict[Key, dict[str, Any]] = {}
    references: dict[str, bool] = {}
    for row in rows:
        key = _key(row, "scores.jsonl", config)
        if key in indexed:
            raise ValueError(f"Duplicate scores.jsonl row for {key}")
        if key not in results:
            raise ValueError(f"Score {key} has no matching result")
        status, metrics = row.get("status"), row.get("metrics")
        if not _is_nonempty_string(status) or not isinstance(metrics, dict):
            raise ValueError(f"Score {key} needs status and metrics object")
        if status in SUCCESSFUL_SCORES and not metrics:
            raise ValueError(f"Successful score {key} has no metrics")
        if set(metrics) - set(METRIC_NAMES):
            raise ValueError(f"Score {key} contains unsupported metric names")
        for name, value in metrics.items():
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Score {key}.{name} must be a finite fraction in [0, 1]")
        reference_abstains = row.get("reference_abstains")
        if type(reference_abstains) is not bool:
            raise ValueError(f"Score {key}.reference_abstains must be boolean")
        if key[0] in references and references[key[0]] != reference_abstains:
            raise ValueError(f"Conflicting reference_abstains for case {key[0]}")
        references[key[0]] = reference_abstains
        if "answer_sha256" not in row:
            raise ValueError(f"Score {key} has no answer_sha256 binding")
        if row["answer_sha256"] != content_hash(results[key]["answer"]):
            raise ValueError(f"Score {key} is bound to a different answer")
        if "group_id" in row and row["group_id"] != results[key]["group_id"]:
            raise ValueError(f"Score {key} has a conflicting group_id")
        indexed[key] = row
    return indexed, references


def _metric_applicability(
    config: dict[str, Any], scores: dict[Key, dict[str, Any]]
) -> dict[str, frozenset[str]]:
    declared = config["metric_names_by_case"]
    applicable = {case_id: frozenset(names) for case_id, names in declared.items()}
    for key, score in scores.items():
        if set(score["metrics"]) - applicable[key[0]]:
            raise ValueError(f"Score {key} has metrics outside frozen metric_names")
    return applicable


def _coverage(
    config: dict[str, Any],
    results: dict[Key, dict[str, Any]],
    scores: dict[Key, dict[str, Any]],
    applicable: dict[str, frozenset[str]],
) -> tuple[dict[str, Any], set[Key]]:
    complete: set[Key] = set()
    by_budget: dict[str, dict[str, Any]] = {}
    for budget in config["budgets"]:
        arm_coverage: dict[str, Any] = {}
        for arm in config["arms"]:
            missing_results: list[str] = []
            failed_results: list[dict[str, str]] = []
            missing_scores: list[str] = []
            failed_scores: list[dict[str, str]] = []
            missing_metrics: list[dict[str, Any]] = []
            score_on_failed_result: list[str] = []
            result_count = score_count = result_success_count = score_success_count = 0
            for case_id in config["case_ids"]:
                key = (case_id, arm, budget)
                result, score = results.get(key), scores.get(key)
                if result is None:
                    missing_results.append(case_id)
                else:
                    result_count += 1
                    if result["status"] in SUCCESSFUL_RESULTS:
                        result_success_count += 1
                    else:
                        failed_results.append({"case_id": case_id, "status": result["status"]})
                if score is None:
                    missing_scores.append(case_id)
                else:
                    score_count += 1
                    if score["status"] in SUCCESSFUL_SCORES:
                        score_success_count += 1
                    else:
                        failed_scores.append({"case_id": case_id, "status": score["status"]})
                    absent = sorted(applicable[case_id] - set(score["metrics"]))
                    if score["status"] in SUCCESSFUL_SCORES and absent:
                        missing_metrics.append({"case_id": case_id, "metrics": absent})
                    if (
                        result is not None
                        and result["status"] not in SUCCESSFUL_RESULTS
                        and score["status"] in SUCCESSFUL_SCORES
                    ):
                        score_on_failed_result.append(case_id)
                if (
                    result is not None
                    and result["status"] in SUCCESSFUL_RESULTS
                    and score is not None
                    and score["status"] in SUCCESSFUL_SCORES
                    and applicable[case_id]
                    and applicable[case_id] <= set(score["metrics"])
                ):
                    complete.add(key)
            arm_coverage[arm] = {
                "expected": len(config["case_ids"]),
                "results_present": result_count,
                "results_successful": result_success_count,
                "scores_present": score_count,
                "scores_successful": score_success_count,
                "complete": sum(
                    (case_id, arm, budget) in complete for case_id in config["case_ids"]
                ),
                "missing_result_case_ids": missing_results,
                "failed_results": failed_results,
                "missing_score_case_ids": missing_scores,
                "failed_scores": failed_scores,
                "missing_metrics": missing_metrics,
                "score_on_failed_result_case_ids": score_on_failed_result,
            }
        by_budget[str(budget)] = arm_coverage
    expected_total = len(config["case_ids"]) * len(config["arms"]) * len(config["budgets"])
    return {
        "expected_rows": expected_total,
        "complete_rows": len(complete),
        "incomplete_rows": expected_total - len(complete),
        "by_budget": by_budget,
    }, complete


def _metric_value(score: dict[str, Any], name: str) -> float:
    if name == "judge_mean":
        return sum(float(score["metrics"][part]) for part in JUDGE_NAMES) / len(JUDGE_NAMES)
    return float(score["metrics"][name])


def _metric_applies(applicable: frozenset[str], name: str) -> bool:
    return set(JUDGE_NAMES) <= applicable if name == "judge_mean" else name in applicable


def _metric_estimand(name: str) -> str:
    return "equally weighted group-macro F1" if name == "f1" else "question-average"


def _estimate(values: list[tuple[str, float]], name: str) -> float | None:
    if not values:
        return None
    if name == "f1":
        by_group: dict[str, list[float]] = defaultdict(list)
        for group_id, value in values:
            by_group[group_id].append(value)
        return sum(sum(group) / len(group) for group in by_group.values()) / len(by_group)
    return sum(value for _, value in values) / len(values)


def _seed_for(seed: int, budget: int, baseline: str, candidate: str, metric: str) -> int:
    payload = f"{seed}|{budget}|{baseline}|{candidate}|{metric}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _bootstrap_ci(
    values: list[tuple[str, float]], name: str, *, draws: int, seed: int
) -> list[float]:
    by_group: dict[str, list[float]] = defaultdict(list)
    for group_id, delta in values:
        by_group[group_id].append(delta)
    groups = [by_group[group_id] for group_id in sorted(by_group)]
    n_groups = len(groups)
    sums = np.asarray([sum(group) for group in groups], dtype=np.float64)
    counts = np.asarray([len(group) for group in groups], dtype=np.float64)
    means = sums / counts
    estimates = np.empty(draws, dtype=np.float64)
    rng = np.random.default_rng(seed)
    batch_size = max(1, min(2000, 2_000_000 // n_groups))
    for start in range(0, draws, batch_size):
        end = min(start + batch_size, draws)
        indices = rng.integers(0, n_groups, size=(end - start, n_groups), dtype=np.int32)
        if name == "f1":
            estimates[start:end] = means[indices].mean(axis=1)
        else:
            estimates[start:end] = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
    low, high = np.quantile(estimates, [0.025, 0.975])
    return [100 * float(low), 100 * float(high)]


def _metric_names_for_run(applicable: dict[str, frozenset[str]]) -> tuple[str, ...]:
    union = set().union(*applicable.values())
    names = [name for name in METRIC_NAMES if name in union]
    if any(set(JUDGE_NAMES) <= case_metrics for case_metrics in applicable.values()):
        names.append("judge_mean")
    return tuple(names)


def _usage_summary(rows: list[dict[str, Any]], *, expected_rows: int) -> dict[str, Any]:
    known = [row for row in rows if row["reader_usage"]["usage_complete"]]
    complete_cost = len(rows) == expected_rows and len(known) == expected_rows
    known_tokens = {
        key: sum(row["reader_usage"][key] for row in known)
        for key in ("input_tokens", "output_tokens", "reasoning_tokens")
    }
    totals = {
        "calls": sum(row["reader_usage"]["calls"] for row in rows),
        **{key: known_tokens[key] if complete_cost else None for key in known_tokens},
        "elapsed_seconds": sum(row["reader_usage"]["elapsed_seconds"] for row in rows),
    }
    elapsed = [row["reader_usage"]["elapsed_seconds"] for row in rows]
    calls = [row["reader_usage"]["calls"] for row in rows]
    return {
        "observed_result_rows": len(rows),
        "expected_result_rows": expected_rows,
        "successful_result_rows": sum(row["status"] in SUCCESSFUL_RESULTS for row in rows),
        "usage_complete_rows": len(known),
        "usage_unknown_case_ids": [
            row["case_id"] for row in rows if not row["reader_usage"]["usage_complete"]
        ],
        "standalone_cost_complete": complete_cost,
        "totals": totals,
        "known_subset_token_totals": known_tokens,
        "calls_per_case_median": float(np.median(calls)) if calls else None,
        "calls_per_case_p95": float(np.quantile(calls, 0.95)) if calls else None,
        "latency_seconds_median": float(np.median(elapsed)) if elapsed else None,
        "latency_seconds_p95": float(np.quantile(elapsed, 0.95)) if elapsed else None,
        "scope": (
            "Logical standalone-equivalent incremental Reader work. Calls and elapsed time "
            "cover observed rows; token totals are unknown unless every planned row has "
            "complete usage. Shared upstream and physical request totals are separate."
        ),
    }


def _abstains(answer: str, normalized_abstentions: frozenset[str]) -> bool:
    return answer.strip().casefold() in normalized_abstentions


def _transition_counts(
    pairs: list[tuple[dict[str, Any], dict[str, Any], bool]],
    normalized_abstentions: frozenset[str],
) -> dict[str, Any]:
    def counts(subset: list[tuple[dict[str, Any], dict[str, Any], bool]]) -> dict[str, int]:
        output = dict.fromkeys(
            ("abstain_to_abstain", "abstain_to_answer", "answer_to_abstain", "answer_to_answer"), 0
        )
        for baseline, candidate, _ in subset:
            before = (
                "abstain" if _abstains(baseline["answer"], normalized_abstentions) else "answer"
            )
            after = (
                "abstain" if _abstains(candidate["answer"], normalized_abstentions) else "answer"
            )
            output[f"{before}_to_{after}"] += 1
        return {"n_pairs": len(subset), **output}

    return {
        "all": counts(pairs),
        "empty_reference": counts([pair for pair in pairs if pair[2]]),
        "nonempty_reference": counts([pair for pair in pairs if not pair[2]]),
    }


def _comparison(
    *,
    budget: int,
    baseline: str,
    candidate: str,
    config: dict[str, Any],
    results: dict[Key, dict[str, Any]],
    scores: dict[Key, dict[str, Any]],
    references: dict[str, bool],
    applicable: dict[str, frozenset[str]],
    complete: set[Key],
    metric_names: tuple[str, ...],
    draws: int,
    seed: int,
) -> dict[str, Any]:
    paired_ids = [
        case_id
        for case_id in config["case_ids"]
        if (case_id, baseline, budget) in complete and (case_id, candidate, budget) in complete
    ]
    paired_set = set(paired_ids)
    pairs = [
        (
            results[(case_id, baseline, budget)],
            results[(case_id, candidate, budget)],
            references[case_id],
        )
        for case_id in paired_ids
    ]
    metrics: dict[str, Any] = {}
    for name in metric_names:
        metric_ids = [
            case_id for case_id in paired_ids if _metric_applies(applicable[case_id], name)
        ]
        baseline_values = [
            (
                results[(case_id, baseline, budget)]["group_id"],
                _metric_value(scores[(case_id, baseline, budget)], name),
            )
            for case_id in metric_ids
        ]
        candidate_values = [
            (
                results[(case_id, candidate, budget)]["group_id"],
                _metric_value(scores[(case_id, candidate, budget)], name),
            )
            for case_id in metric_ids
        ]
        deltas = [
            (group_id, right - left)
            for (group_id, left), (_, right) in zip(baseline_values, candidate_values, strict=True)
        ]
        baseline_estimate = _estimate(baseline_values, name)
        candidate_estimate = _estimate(candidate_values, name)
        n_groups = len({group_id for group_id, _ in deltas})
        metrics[name] = {
            "estimand": _metric_estimand(name),
            "n_pairs": len(metric_ids),
            "n_groups": n_groups,
            "expected_applicable_pairs": sum(
                _metric_applies(applicable[case_id], name) for case_id in config["case_ids"]
            ),
            "baseline_percent": 100 * baseline_estimate if baseline_estimate is not None else None,
            "candidate_percent": 100 * candidate_estimate
            if candidate_estimate is not None
            else None,
            "delta_pp": 100 * (candidate_estimate - baseline_estimate)
            if baseline_estimate is not None and candidate_estimate is not None
            else None,
            "ci95_pp": _bootstrap_ci(
                deltas,
                name,
                draws=draws,
                seed=_seed_for(seed, budget, baseline, candidate, name),
            )
            if n_groups >= 2
            else None,
            "ci_status": "available" if n_groups >= 2 else "fewer_than_two_independent_groups",
        }
    return {
        "baseline": baseline,
        "candidate": candidate,
        "budget_calls": budget,
        "n_complete_pairs": len(paired_ids),
        "expected_pairs": len(config["case_ids"]),
        "excluded_case_ids": [
            case_id for case_id in config["case_ids"] if case_id not in paired_set
        ],
        "metrics": metrics,
        "transitions": _transition_counts(pairs, config["normalized_abstentions"]),
    }


def _arm_summary(
    *,
    budget: int,
    arm: str,
    config: dict[str, Any],
    results: dict[Key, dict[str, Any]],
    scores: dict[Key, dict[str, Any]],
    references: dict[str, bool],
    applicable: dict[str, frozenset[str]],
    complete: set[Key],
    metric_names: tuple[str, ...],
) -> dict[str, Any]:
    observed = [
        results[(case_id, arm, budget)]
        for case_id in config["case_ids"]
        if (case_id, arm, budget) in results
    ]
    complete_ids = [case_id for case_id in config["case_ids"] if (case_id, arm, budget) in complete]
    metrics: dict[str, Any] = {}
    for name in metric_names:
        metric_ids = [
            case_id for case_id in complete_ids if _metric_applies(applicable[case_id], name)
        ]
        values = [
            (
                results[(case_id, arm, budget)]["group_id"],
                _metric_value(scores[(case_id, arm, budget)], name),
            )
            for case_id in metric_ids
        ]
        estimate = _estimate(values, name)
        metrics[name] = {
            "estimand": _metric_estimand(name),
            "n_scored": len(metric_ids),
            "n_applicable": sum(
                _metric_applies(applicable[case_id], name) for case_id in config["case_ids"]
            ),
            "n_groups": len({group_id for group_id, _ in values}),
            "value_percent": 100 * estimate if estimate is not None else None,
        }
    abstentions: Counter[tuple[str, str]] = Counter()
    for case_id in complete_ids:
        reference = "empty_reference" if references[case_id] else "nonempty_reference"
        answer = results[(case_id, arm, budget)]["answer"]
        abstentions[
            (
                reference,
                "abstain" if _abstains(answer, config["normalized_abstentions"]) else "answer",
            )
        ] += 1
    return {
        "n_complete": len(complete_ids),
        "n_expected": len(config["case_ids"]),
        "metrics": metrics,
        "incremental_reader_usage": _usage_summary(observed, expected_rows=len(config["case_ids"])),
        "answer_state_counts": {
            reference: {state: abstentions[(reference, state)] for state in ("abstain", "answer")}
            for reference in ("empty_reference", "nonempty_reference")
        },
    }


def _shared_upstream_usage(
    case_upstream: dict[str, dict[str, Any]], case_ids: tuple[str, ...]
) -> dict[str, Any]:
    known_ids = [
        case_id
        for case_id in case_ids
        if case_id in case_upstream and case_upstream[case_id].get("usage_complete") is True
    ]
    unknown_ids = [case_id for case_id in case_ids if case_id not in known_ids]
    known = [case_upstream[case_id] for case_id in known_ids]
    complete_cost = not unknown_ids
    known_totals = {
        key: sum(item[key] for item in known)
        for key in ("calls", "input_tokens", "output_tokens", "reasoning_tokens", "elapsed_seconds")
    }
    return {
        "n_expected_cases": len(case_ids),
        "n_known_cases": len(known),
        "known_case_ids": known_ids,
        "unknown_case_ids": unknown_ids,
        "complete_cost": complete_cost,
        "totals": known_totals if complete_cost else None,
        "known_subset_totals": known_totals,
        "scope": (
            "Shared upstream SC/PG work, deduplicated by case_id. Frozen-reuse or "
            "incomplete historical usage is unknown; never sum this once per arm or budget."
        ),
    }


def analyze_run(
    run_dir: str | Path,
    *,
    allow_partial: bool = False,
    bootstrap_draws: int = 2000,
    seed: int = 20261104,
) -> dict[str, Any]:
    """Audit all frozen cells and compare only same-budget, fully scored pairs.

    ``bootstrap_draws`` may be increased to 50,000 for a final paper table.
    A partial run requires explicit opt-in and is always labelled ``partial``.
    """
    if type(allow_partial) is not bool:
        raise ValueError("allow_partial must be boolean")
    if type(bootstrap_draws) is not int or not 1 <= bootstrap_draws <= 50_000:
        raise ValueError("bootstrap_draws must be an integer from 1 to 50,000")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    directory = Path(run_dir)
    manifest_path = directory / "manifest.json"
    results_path = directory / "results.jsonl"
    scores_path = directory / "scores.jsonl"
    manifest = _read_json_object(manifest_path)
    config = _validate_manifest(manifest)
    result_rows, missing_results_file = _read_jsonl(results_path, allow_partial=allow_partial)
    score_rows, missing_scores_file = _read_jsonl(scores_path, allow_partial=allow_partial)
    results, _, case_upstream = _index_results(result_rows, config)
    scores, references = _index_scores(score_rows, config, results)
    applicable = _metric_applicability(config, scores)
    coverage, complete = _coverage(config, results, scores, applicable)
    status = "complete" if coverage["incomplete_rows"] == 0 else "partial"
    if status == "partial" and not allow_partial:
        raise ValueError(
            f"Run has {coverage['incomplete_rows']} incomplete arm/budget/case cells; "
            "use --allow-partial to inspect without a complete-run claim"
        )
    metric_names = _metric_names_for_run(applicable)
    budgets: dict[str, Any] = {}
    for budget in config["budgets"]:
        budgets[str(budget)] = {
            "arms": {
                arm: _arm_summary(
                    budget=budget,
                    arm=arm,
                    config=config,
                    results=results,
                    scores=scores,
                    references=references,
                    applicable=applicable,
                    complete=complete,
                    metric_names=metric_names,
                )
                for arm in config["arms"]
            },
            "comparisons_vs_pg": {
                arm: _comparison(
                    budget=budget,
                    baseline="PG",
                    candidate=arm,
                    config=config,
                    results=results,
                    scores=scores,
                    references=references,
                    applicable=applicable,
                    complete=complete,
                    metric_names=metric_names,
                    draws=bootstrap_draws,
                    seed=seed,
                )
                for arm in config["arms"]
                if arm != "PG"
            },
            "final_vs_baselines": {
                arm: _comparison(
                    budget=budget,
                    baseline=arm,
                    candidate=config["final_arm"],
                    config=config,
                    results=results,
                    scores=scores,
                    references=references,
                    applicable=applicable,
                    complete=complete,
                    metric_names=metric_names,
                    draws=bootstrap_draws,
                    seed=seed,
                )
                for arm in config["final_baselines"]
            },
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "source": {
            "run_dir": str(directory.resolve()),
            "manifest_sha256": _sha256_file(manifest_path),
            "identity_sha256": content_hash(config["identity"]),
            "results_sha256": _sha256_file(results_path),
            "scores_sha256": _sha256_file(scores_path),
            "physical_usage_sha256": _sha256_file(directory / "physical_usage.json"),
            "manifest_status": manifest.get("status"),
            "missing_input_files": [
                name
                for name, missing in (
                    ("results.jsonl", missing_results_file),
                    ("scores.jsonl", missing_scores_file),
                )
                if missing
            ],
            "all_scores_bind_answer_sha256": bool(score_rows),
        },
        "identity": {
            "dataset_hash": config["identity"]["dataset_hash"],
            "model": config["identity"]["model"],
            "arms": list(config["arms"]),
            "budgets": list(config["budgets"]),
            "n_cases": len(config["case_ids"]),
        },
        "protocol": {
            "metric_input_scale": "fraction in [0,1]",
            "metric_output_scale": (
                "percent; differences and confidence limits in percentage points"
            ),
            "f1_estimand": "equal-weight mean of within-group question F1 means",
            "judge_native_estimand": "question-average, with whole-group bootstrap resampling",
            "bootstrap": {
                "method": "paired whole-group percentile",
                "draws": bootstrap_draws,
                "seed": seed,
                "confidence": 0.95,
                "scope": "group sampling variation; not repeated-model-run variation",
            },
            "abstention_answers": list(config["abstention_answers"]),
            "reference_abstains_meaning": (
                "The reference answer is empty; this alone does not establish that "
                "an answer or abstention is factually correct."
            ),
            "cost_scope": (
                "Per-arm reader_usage is logical standalone-equivalent incremental work, "
                "including allocated shared stages. Add shared upstream SC/PG work only "
                "once per case for whole-pipeline cost. The separate physical_usage.json "
                "tracks actual requests; do not sum per-arm logical costs as physical calls. "
                "Unknown token usage is never interpreted as zero. Equal call/output-token "
                "caps do not imply equal actual token use."
            ),
            "metric_applicability": "declared in manifest identity.metric_names",
        },
        "shared_upstream_usage": _shared_upstream_usage(case_upstream, config["case_ids"]),
        "coverage": coverage,
        "by_budget": budgets,
    }


def _format_percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}"


def _format_token_count(value: int | None) -> str:
    return "unknown" if value is None else str(value)


def _format_delta(value: dict[str, Any] | None) -> str:
    if value is None or value["delta_pp"] is None:
        return "—"
    if value["ci95_pp"] is None:
        return f"{value['delta_pp']:+.2f} [CI unavailable: <2 groups]"
    low, high = value["ci95_pp"]
    return f"{value['delta_pp']:+.2f} [{low:+.2f}, {high:+.2f}]"


def render_markdown(report: dict[str, Any]) -> str:
    """Render a paper-audit summary; detailed exclusions remain in report.json."""
    coverage = report["coverage"]
    lines = [
        "# EviMem frozen validation analysis",
        "",
        f"**Status: {report['status'].upper()}** — {coverage['complete_rows']:,} / "
        f"{coverage['expected_rows']:,} planned arm × budget × case cells are fully scored.",
        "",
        f"Dataset hash: `{report['identity']['dataset_hash']}`. Reader model: "
        f"`{report['identity']['model']}`. Manifest identity SHA-256: "
        f"`{report['source']['identity_sha256']}`.",
        "",
        "Scores are percentages; differences and 95% confidence intervals are percentage "
        "points. F1 is the equally weighted **group-macro** mean. Judge and native accuracy "
        "are **question averages**; all intervals resample paired whole groups.",
        "",
    ]
    if report["status"] == "partial":
        lines.extend(
            [
                "**Partial-run warning:** all metric summaries below use only fully scored "
                "same-budget cells. They are diagnostic subsets, not full-run results. "
                "See `report.json` for every missing or failed cell.",
                "",
            ]
        )
    if not report["source"]["all_scores_bind_answer_sha256"]:
        lines.extend(
            [
                "No score rows were available. Each score row is required to bind its "
                "answer with `answer_sha256` before it can be analyzed.",
                "",
            ]
        )
    lines.extend(
        [
            "Per-arm `reader_usage` is logical standalone-equivalent incremental Reader work. "
            "Shared upstream SC/PG work is deduplicated by case and excluded from these rows; "
            "add it once for whole-pipeline cost. `physical_usage.json`, when present, records "
            "physical requests separately. Never sum the per-arm logical rows to claim physical "
            "request cost. Token totals are `unknown` if any planned row has incomplete usage; "
            "zero is never substituted for missing API usage.",
            "",
        ]
    )
    upstream = report["shared_upstream_usage"]
    if upstream["complete_cost"]:
        totals = upstream["totals"]
        lines.extend(
            [
                f"Shared upstream, counted once for {upstream['n_known_cases']} cases: "
                f"{totals['calls']} logical calls, {totals['input_tokens']} input tokens, "
                f"{totals['output_tokens']} output tokens, and {totals['reasoning_tokens']} "
                "reasoning tokens.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                f"Shared upstream cost is unknown for {len(upstream['unknown_case_ids'])} / "
                f"{upstream['n_expected_cases']} cases, including frozen historical reuse.",
                "",
            ]
        )
    for budget, section in report["by_budget"].items():
        lines.extend(
            [
                f"## Additional-call cap: {budget}",
                "",
                "| Arm | Complete / planned | Group-macro F1 | Judge mean, question avg. | "
                "Native accuracy, question avg. | Logical calls | Usage known | "
                "Input / output / reasoning tokens | Latency median / P95 (s) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arm, value in section["arms"].items():
            metrics = value["metrics"]
            usage = value["incremental_reader_usage"]
            totals = usage["totals"]
            lines.append(
                f"| {arm} | {value['n_complete']} / {value['n_expected']} | "
                f"{_format_percent(metrics.get('f1', {}).get('value_percent'))} | "
                f"{_format_percent(metrics.get('judge_mean', {}).get('value_percent'))} | "
                f"{_format_percent(metrics.get('native_accuracy', {}).get('value_percent'))} | "
                f"{totals['calls']} | {usage['usage_complete_rows']} / "
                f"{usage['expected_result_rows']} | "
                f"{_format_token_count(totals['input_tokens'])} / "
                f"{_format_token_count(totals['output_tokens'])} / "
                f"{_format_token_count(totals['reasoning_tokens'])} | "
                f"{_format_percent(usage['latency_seconds_median'])} / "
                f"{_format_percent(usage['latency_seconds_p95'])} |"
            )
        if any(JUDGE_NAMES[0] in value["metrics"] for value in section["arms"].values()):
            lines.extend(
                [
                    "",
                    "Judge components are separate question averages:",
                    "",
                    "| Arm | Accuracy | Relevance | Completeness |",
                    "|---|---:|---:|---:|",
                ]
            )
            for arm, value in section["arms"].items():
                metrics = value["metrics"]
                completeness = metrics.get("judge_completeness", {}).get("value_percent")
                lines.append(
                    f"| {arm} | "
                    f"{_format_percent(metrics.get('judge_accuracy', {}).get('value_percent'))} | "
                    f"{_format_percent(metrics.get('judge_relevance', {}).get('value_percent'))} | "
                    f"{_format_percent(completeness)} |"
                )
        lines.extend(
            [
                "",
                "### Paired differences",
                "",
                "Candidate minus baseline. Each entry is Δ [95% group-bootstrap CI] in percentage "
                "points; the F1 and Judge/native estimands differ as stated above.",
                "",
                "| Baseline → candidate | Complete pairs | Δ group-macro F1 | Δ Judge mean | "
                "Δ native accuracy |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        comparisons = list(section["comparisons_vs_pg"].values()) + list(
            section["final_vs_baselines"].values()
        )
        for comparison in comparisons:
            metrics = comparison["metrics"]
            lines.append(
                f"| {comparison['baseline']} → {comparison['candidate']} | "
                f"{comparison['n_complete_pairs']} / {comparison['expected_pairs']} | "
                f"{_format_delta(metrics.get('f1'))} | "
                f"{_format_delta(metrics.get('judge_mean'))} | "
                f"{_format_delta(metrics.get('native_accuracy'))} |"
            )
        lines.extend(
            [
                "",
                "### Answer-state transitions",
                "",
                "Transitions use the exact abstention answers in the frozen identity or its "
                "documented defaults. Counts "
                "are baseline → candidate on fully scored pairs.",
                "",
                "| Baseline → candidate | Abstain → abstain | Abstain → answer | "
                "Answer → abstain | Answer → answer |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for comparison in comparisons:
            counts = comparison["transitions"]["all"]
            lines.append(
                f"| {comparison['baseline']} → {comparison['candidate']} | "
                f"{counts['abstain_to_abstain']} | {counts['abstain_to_answer']} | "
                f"{counts['answer_to_abstain']} | {counts['answer_to_answer']} |"
            )
        lines.append("")
    lines.extend(
        [
            "`reference_abstains` means only that the reference string is empty. It does not "
            "by itself establish whether a generated answer or refusal is factually correct. "
            "The corresponding transition counts are stratified into empty and nonempty "
            "references in `report.json`.",
            "",
            f"Bootstrap: {report['protocol']['bootstrap']['draws']:,} draws, seed "
            f"{report['protocol']['bootstrap']['seed']}; metric applicability "
            f"{report['protocol']['metric_applicability']}. These intervals capture group sampling "
            "variation, not repeated-model-run variation.",
            "",
        ]
    )
    return "\n".join(lines)
