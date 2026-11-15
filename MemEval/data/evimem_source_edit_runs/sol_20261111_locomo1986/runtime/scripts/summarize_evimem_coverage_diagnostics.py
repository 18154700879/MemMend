#!/usr/bin/env python3
"""Describe a completed coverage run offline; never modify experiment artifacts.

This is a descriptive supplement to the registered report, not a new hypothesis
test or method selector. It refuses partial or stale reports and never calls a
model. Optional inference inputs enable the frozen, score-independent AR trigger
subset; actual AR-call subsets are available without inputs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agents_memory import evimem_validation_analysis as analysis
from agents_memory.checkpoint import content_hash

ARMS = (
    "SC",
    "PG",
    "COVERAGE",
    "COVERAGE_NO_PLAN",
    "COVERAGE_NO_SOURCE_TEXT",
    "COVERAGE_NO_AR",
    "NO_VAR_DIRECT",
    "GENERIC_REVISION",
)
FINAL_ARM = "COVERAGE"
METRICS = ("f1", "judge_accuracy", "judge_completeness")
COST_KEYS = ("calls", "input_tokens", "output_tokens", "reasoning_tokens", "elapsed_seconds")
TOKEN_KEYS = ("input_tokens", "output_tokens", "reasoning_tokens")
TIE_TOLERANCE = 1e-12
Key = tuple[str, str, int]


def _route(question: str, answer: str) -> str:
    """Frozen AR routing text rules; deliberately independent of any score."""
    if re.fullmatch(
        r"(?:none|unknown|not (?:stated|mentioned|specified|available)|"
        r"insufficient (?:information|evidence)|no (?:evidence|information))[.!\s]*",
        answer.strip(),
        re.I,
    ):
        return "existing_abstention"
    if re.fullmatch(r"no[.!\s]*", answer.strip(), re.I):
        return "explicit_negative_answer"
    if re.search(r"\b(?:would|could|should|might|hypothetical|prefer)\b", question, re.I):
        return "hypothetical"
    return "review"


def _stages(row: dict[str, Any]) -> dict[str, dict[str, Any]]:
    diagnostics = row.get("diagnostics")
    stages = diagnostics.get("stage_diagnostics") if isinstance(diagnostics, dict) else None
    if not isinstance(stages, dict) or not all(isinstance(d, dict) for d in stages.values()):
        raise ValueError(f"Missing stage diagnostics: {row['case_id']}/{row['arm']}")
    if row.get("stages") != list(stages):
        # JSON object key order is not semantically significant.
        names = row.get("stages")
        if not isinstance(names, list) or len(names) != len(stages) or set(names) != set(stages):
            raise ValueError(f"Stage names disagree: {row['case_id']}/{row['arm']}")
    for name, stage in stages.items():
        calls = stage.get("logical_calls")
        if type(calls) is not int or calls < 0 or not isinstance(stage.get("status"), str):
            raise ValueError(f"Invalid stage diagnostics: {row['case_id']}/{name}")
    calls = sum(stage["logical_calls"] for stage in stages.values())
    if calls != diagnostics.get("logical_calls") or calls != row["reader_usage"]["calls"]:
        raise ValueError(f"Stage and Reader calls disagree: {row['case_id']}/{row['arm']}")
    return stages


def _load_completed(run_dir: Path) -> dict[str, Any]:
    # Gate before loading any score rows, so this cannot monitor partial scores.
    report = analysis._read_json_object(run_dir / "report.json")
    if report.get("status") != "complete":
        raise ValueError("A completed report.json is required; partial diagnostics are disabled")
    paths = {
        name: run_dir / filename
        for name, filename in (
            ("manifest_sha256", "manifest.json"),
            ("results_sha256", "results.jsonl"),
            ("scores_sha256", "scores.jsonl"),
            ("physical_usage_sha256", "physical_usage.json"),
            ("report_sha256", "report.json"),
        )
    }
    hashes = {name: analysis._sha256_file(path) for name, path in paths.items()}
    source = report.get("source", {})
    for name in hashes.keys() - {"report_sha256"}:
        if name not in source or source[name] != hashes[name]:
            raise ValueError(f"Stale or unbound report: {name}")
    if any(hashes[name] is None for name in ("manifest_sha256", "results_sha256", "scores_sha256")):
        raise ValueError("A completed run requires manifest, results and scores")
    manifest = analysis._read_json_object(paths["manifest_sha256"])
    config = analysis._validate_manifest(manifest)
    identity = config["identity"]
    if (
        identity.get("protocol", {}).get("study") != "coverage_revision_ablation_v1"
        or set(config["arms"]) != set(ARMS)
        or config["budgets"] != (3,)
    ):
        raise ValueError("Only the frozen eight-arm coverage study with budget 3 is supported")
    identity_sha = content_hash(identity)
    if (
        manifest.get("identity_sha256") != identity_sha
        or source.get("identity_sha256") != identity_sha
    ):
        raise ValueError("Manifest/report identity binding is missing or inconsistent")
    for name in ("results_sha256", "scores_sha256"):
        if manifest.get(name) != hashes[name]:
            raise ValueError(f"Manifest does not bind current {name}")
    result_rows, _ = analysis._read_jsonl(paths["results_sha256"], allow_partial=False)
    score_rows, _ = analysis._read_jsonl(paths["scores_sha256"], allow_partial=False)
    results, groups, upstream = analysis._index_results(result_rows, config)
    scores, references = analysis._index_scores(score_rows, config, results)
    applicable = analysis._metric_applicability(config, scores)
    coverage, _ = analysis._coverage(config, results, scores, applicable)
    if coverage["incomplete_rows"] or coverage != report.get("coverage"):
        raise ValueError("Run rows are incomplete or disagree with the completed report")
    if any(not set(METRICS).issubset(names) for names in applicable.values()):
        raise ValueError("F1 and Judge accuracy/completeness are required for every case")
    for row in result_rows:
        if row.get("answer_sha256") != content_hash(row["answer"]):
            raise ValueError(f"Result answer hash mismatch: {row['case_id']}/{row['arm']}")
        _stages(row)
    if any(
        "COVERAGE/AR" not in _stages(results[(cid, FINAL_ARM, 3)]) for cid in config["case_ids"]
    ):
        raise ValueError("COVERAGE results must record the AR stage, including unrouted cases")
    return {
        "report": report,
        "manifest": manifest,
        "config": config,
        "results": results,
        "scores": scores,
        "groups": groups,
        "upstream": upstream,
        "references": references,
        "coverage": coverage,
        "paths": paths,
        "hashes": hashes,
    }


def _inputs(data: Path | None, loaded: dict[str, Any]) -> dict[str, dict[str, Any]] | None:
    if data is None:
        return None
    path = (data / "inputs.jsonl" if data.is_dir() else data).resolve()
    digest = analysis._sha256_file(path)
    identity = loaded["config"]["identity"]
    if digest is None or digest != identity.get("inputs_sha256"):
        raise ValueError("Inference inputs do not match frozen identity.inputs_sha256")
    if data.is_dir():
        manifest_path = data / "manifest.json"
        manifest = analysis._read_json_object(manifest_path)
        if content_hash(manifest) != identity["dataset_hash"]:
            raise ValueError("Data bundle manifest differs from the frozen dataset_hash")
        loaded["paths"]["data_manifest_sha256"] = manifest_path
        loaded["hashes"]["data_manifest_sha256"] = analysis._sha256_file(manifest_path)
    rows, _ = analysis._read_jsonl(path, allow_partial=False)
    indexed = {}
    for row in rows:
        cid = row.get("case_id")
        if not isinstance(cid, str) or not cid or cid in indexed:
            raise ValueError("Inference inputs have missing or duplicate case IDs")
        indexed[cid] = row
    for cid in loaded["config"]["case_ids"]:
        row = indexed.get(cid, {})
        if (
            not isinstance(row.get("question"), str)
            or not row["question"].strip()
            or row.get("group_id") != loaded["groups"][cid]
            or (row.get("question_date") and not isinstance(row["question_date"], str))
        ):
            raise ValueError(f"Missing or inconsistent inference question/group: {cid}")
    loaded["paths"]["inputs_sha256"] = path
    loaded["hashes"]["inputs_sha256"] = digest
    return indexed


def _distribution(values: list[int]) -> dict[str, Any]:
    ordered = sorted(values)

    def quantile(q: float) -> float | None:
        if not ordered:
            return None
        position = (len(ordered) - 1) * q
        lower, upper = math.floor(position), math.ceil(position)
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)

    return {
        "n": len(values),
        "total": sum(values),
        "mean": sum(values) / len(values) if values else None,
        "median": quantile(0.5),
        "p90": quantile(0.9),
        "p95": quantile(0.95),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def _arm_diagnostics(rows: list[dict[str, Any]], abstentions: frozenset[str]) -> dict[str, Any]:
    stage_summary: dict[str, Any] = {}
    case_flags: dict[str, list[str]] = {
        name: []
        for name in (
            "abstentions",
            "accepted_edit",
            "invalid_plan",
            "invalid_proposal",
            "ar_called",
            "ar_restored",
            "generic_revised",
            "invalid_generic_iteration",
        )
    }
    per_case = []
    for row in rows:
        cid, stages = row["case_id"], _stages(row)
        flags = set()
        abstains = row["answer"].strip().casefold() in abstentions
        if abstains:
            flags.add("abstentions")
        for name, stage in stages.items():
            item = stage_summary.setdefault(
                name,
                {
                    "recorded_cases": 0,
                    "logical_calls": 0,
                    "status_counts": Counter(),
                    "decision_counts": Counter(),
                    "proposal_issue_counts": Counter(),
                    "validation_error_counts": Counter(),
                    "facet_status_counts": Counter(),
                    "valid_plans": 0,
                    "facets_per_valid_plan": [],
                    "accepted_edits": 0,
                    "restorations": 0,
                    "invalid_generic_iterations": 0,
                },
            )
            item["recorded_cases"] += 1
            item["logical_calls"] += stage["logical_calls"]
            item["status_counts"][stage["status"]] += 1
            if isinstance(stage.get("decision"), str):
                item["decision_counts"][stage["decision"]] += 1
            if stage.get("decision") == "EDIT" and stage["status"] in {
                "accepted",
                "accepted_direct",
            }:
                flags.add("accepted_edit")
                item["accepted_edits"] += 1
            for status in ("invalid_plan", "invalid_proposal"):
                if stage["status"] == status:
                    flags.add(status)
            is_ar = name == "COVERAGE/AR" or name.endswith("/AR_AFTER_PG_NO_VAR")
            if is_ar and stage["logical_calls"] > 0:
                flags.add("ar_called")
            if is_ar and stage.get("decision") == "RESTORE" and stage["status"] == "accepted":
                flags.add("ar_restored")
                item["restorations"] += 1
            proposal = stage.get("proposal")
            if isinstance(proposal, dict) and isinstance(proposal.get("issue"), str):
                item["proposal_issue_counts"][proposal["issue"]] += 1
            for field in ("plan_validation", "proposal_validation", "verification_validation"):
                validation = stage.get(field, {})
                if isinstance(validation, dict):
                    for error in validation.get("errors", []):
                        if isinstance(error, str):
                            item["validation_error_counts"][f"{field}:{error}"] += 1
            validation = stage.get("plan_validation", {})
            plan = validation.get("plan") if isinstance(validation, dict) else None
            if isinstance(plan, dict) and validation.get("valid") is True:
                facets = plan.get("facets", [])
                item["valid_plans"] += 1
                item["facets_per_valid_plan"].append(len(facets))
                item["facet_status_counts"].update(facet["status"] for facet in facets)
            if name == "GENERIC_REVISION":
                if stage.get("decision") == "REVISE":
                    flags.add("generic_revised")
                invalid = sum(
                    iteration.get("valid") is False for iteration in stage.get("iterations", [])
                )
                item["invalid_generic_iterations"] += invalid
                if invalid:
                    flags.add("invalid_generic_iteration")
        for flag in flags:
            case_flags[flag].append(cid)
        per_case.append(
            {
                "case_id": cid,
                "word_count": len(row["answer"].split()),
                "abstains": abstains,
                "flags": sorted(flags),
                "reader_calls": row["reader_usage"]["calls"],
            }
        )
    for item in stage_summary.values():
        item["facets_per_valid_plan"] = _distribution(item["facets_per_valid_plan"])
        for name, value in item.items():
            if isinstance(value, Counter):
                item[name] = dict(sorted(value.items()))
    return {
        "n_cases": len(rows),
        "word_counts": {
            "all_answers": _distribution([case["word_count"] for case in per_case]),
            "non_abstentions": _distribution(
                [case["word_count"] for case in per_case if not case["abstains"]]
            ),
        },
        "case_counts": {name: len(ids) for name, ids in case_flags.items()},
        "case_ids": case_flags,
        "stages": stage_summary,
        "per_case": per_case,
    }


def _comparisons(case_ids: list[str], loaded: dict[str, Any]) -> dict[str, Any]:
    scores, groups = loaded["scores"], loaded["groups"]
    comparisons = {}
    for baseline in ARMS:
        if baseline == FINAL_ARM:
            continue
        metrics = {}
        for metric in METRICS:
            pairs, counts = [], Counter()
            for cid in case_ids:
                candidate = float(scores[(cid, FINAL_ARM, 3)]["metrics"][metric])
                control = float(scores[(cid, baseline, 3)]["metrics"][metric])
                delta = candidate - control
                outcome = "tie" if abs(delta) <= TIE_TOLERANCE else "win" if delta > 0 else "loss"
                counts[outcome] += 1
                pairs.append(
                    {
                        "case_id": cid,
                        "group_id": groups[cid],
                        "coverage": candidate,
                        "baseline": control,
                        "delta": delta,
                        "outcome": outcome,
                    }
                )
            estimate = analysis._estimate([(p["group_id"], p["delta"]) for p in pairs], metric)
            metrics[metric] = {
                "n_pairs": len(pairs),
                "n_groups": len({p["group_id"] for p in pairs}),
                **{name: counts[name] for name in ("win", "tie", "loss")},
                "question_mean_delta_pp": 100 * sum(p["delta"] for p in pairs) / len(pairs)
                if pairs
                else None,
                "registered_weighting_delta_pp": 100 * estimate if estimate is not None else None,
                "registered_weighting": analysis._metric_estimand(metric),
                "per_question": pairs,
            }
        comparisons[baseline] = {"candidate": FINAL_ARM, "metrics": metrics}
    return comparisons


def _full_chain(rows: list[dict[str, Any]], upstream: dict[str, Any]) -> dict[str, Any]:
    known, unknown, totals = [], [], dict.fromkeys(COST_KEYS, 0)
    for row in rows:
        cid, reader = row["case_id"], row["reader_usage"]
        prior = upstream[cid]
        if reader["usage_complete"] and prior.get("usage_complete") is True:
            known.append(cid)
            for key in COST_KEYS:
                totals[key] += prior[key] + reader[key]
        else:
            unknown.append(cid)
    # Call counts can remain known when only token usage is unavailable.
    calls_known = all("calls" in upstream[row["case_id"]] for row in rows)
    calls = (
        sum(upstream[row["case_id"]]["calls"] + row["reader_usage"]["calls"] for row in rows)
        if calls_known
        else None
    )
    return {
        "n_cases": len(rows),
        "cost_complete": not unknown,
        "known_case_ids": known,
        "unknown_case_ids": unknown,
        "calls_if_known": calls,
        "totals": totals if not unknown else None,
        "known_subset_totals": totals,
        "scope": "Standalone-equivalent Reader chain: shared upstream once per case plus this arm",
    }


def _physical_usage(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"available": False, "totals": None, "reason": "No physical_usage.json"}
    physical = analysis._read_json_object(path)

    def validated(value: dict[str, Any], name: str) -> dict[str, Any]:
        usage = analysis._validate_usage(value, name)
        return {
            "usage_complete": usage["usage_complete"],
            "totals": {
                key: usage[key] if key not in TOKEN_KEYS or usage["usage_complete"] else None
                for key in COST_KEYS
            },
            "observed_partial_token_sums": {key: usage[key] for key in TOKEN_KEYS},
        }

    result = validated(physical, "physical_usage")
    for key in ("successful_calls", "failed_calls"):
        if type(physical.get(key)) is not int or physical[key] < 0:
            raise ValueError(f"Invalid physical_usage.{key}")
    if physical["successful_calls"] + physical["failed_calls"] != physical["calls"]:
        raise ValueError("Physical success/failure counts do not sum to all calls")
    by_model = physical.get("by_model")
    if not isinstance(by_model, dict):
        raise ValueError("physical_usage.by_model is required")
    model_usage = {
        name: validated(value, f"physical_usage.by_model.{name}")
        for name, value in by_model.items()
    }
    if sum(value["totals"]["calls"] for value in model_usage.values()) != physical["calls"]:
        raise ValueError("Physical per-model calls do not sum to all calls")
    return {
        "available": True,
        **result,
        "successful_calls": physical["successful_calls"],
        "failed_calls": physical["failed_calls"],
        "by_model": model_usage,
        "observed_response_models": physical.get("observed_response_models"),
        "scope": (
            "Actual requests for this whole run, including Judge and failed attempts; "
            "cache reuse adds none"
        ),
    }


def summarize(run_dir: Path, data: Path | None = None) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    loaded = _load_completed(run_dir)
    inputs = _inputs(data, loaded)
    config, results = loaded["config"], loaded["results"]
    case_ids = list(config["case_ids"])
    actual_ids, trigger_ids, route_counts, trigger_details = [], [], Counter(), []
    for cid in case_ids:
        ar = _stages(results[(cid, FINAL_ARM, 3)])["COVERAGE/AR"]
        if ar["logical_calls"] > 0:
            actual_ids.append(cid)
        if inputs is not None:
            row = inputs[cid]
            question = row["question"]
            if row.get("question_date"):
                question += "\nQuestion date: " + row["question_date"]
            sc, pg = results[(cid, "SC", 3)]["answer"], results[(cid, "PG", 3)]["answer"]
            route = _route(question, sc)
            trigger = pg.strip().casefold() == "none" and pg != sc and route == "review"
            route_counts[route] += 1
            if trigger:
                trigger_ids.append(cid)
            trigger_details.append(
                {
                    "case_id": cid,
                    "sc_route": route,
                    "pg_is_none": pg.strip().casefold() == "none",
                    "pg_differs_from_sc": pg != sc,
                    "trigger_eligible": trigger,
                    "actual_ar_calls": ar["logical_calls"],
                    "ar_status": ar["status"],
                }
            )
    arms = {}
    for arm in ARMS:
        rows = [results[(cid, arm, 3)] for cid in case_ids]
        arms[arm] = {
            **_arm_diagnostics(rows, config["normalized_abstentions"]),
            "incremental_reader_usage": analysis._usage_summary(rows, expected_rows=len(case_ids)),
            "full_chain_reader_usage": _full_chain(rows, loaded["upstream"]),
        }
    subsets = {
        "actual_ar_called": {
            "definition": "COVERAGE/AR.logical_calls > 0, without looking at scores",
            "case_ids": actual_ids,
            "n_cases": len(actual_ids),
            "comparisons": _comparisons(actual_ids, loaded),
        },
    }
    if inputs is not None:
        subsets["input_trigger_eligible"] = {
            "definition": (
                "PG.strip().casefold() == 'none'; PG != SC; "
                "frozen review_route(question, SC) == 'review'"
            ),
            "case_ids": trigger_ids,
            "n_cases": len(trigger_ids),
            "comparisons": _comparisons(trigger_ids, loaded),
        }
    summary = {
        "schema_version": 1,
        "status": "complete",
        "descriptive_only": True,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "run_dir": str(run_dir),
            "identity_sha256": content_hash(config["identity"]),
            "diagnostic_script_sha256": analysis._sha256_file(Path(__file__)),
            **loaded["hashes"],
            "inputs_path": str(loaded["paths"]["inputs_sha256"]) if inputs is not None else None,
        },
        "identity": {
            "model": config["identity"]["model"],
            "judge_model": config["identity"].get("judge_model"),
            "freshness": config["identity"].get("freshness"),
            "arms": list(ARMS),
            "budget_calls": 3,
            "n_cases": len(case_ids),
        },
        "definitions": {
            "word_count": (
                "len(answer.split()), including abstention strings; "
                "separate non-abstention summary"
            ),
            "abstention_answers": list(config["abstention_answers"]),
            "abstention_normalization": "strip then casefold, exact match only",
            "accepted_edit": (
                "EDIT with stage status accepted or accepted_direct; generic REVISE is separate"
            ),
            "source_validation": (
                "Valid source IDs and edit syntax do not establish semantic correctness"
            ),
            "win_tie_loss": "Per-question COVERAGE minus comparator; positive wins, negative loses",
            "tie_absolute_tolerance": TIE_TOLERANCE,
            "metric_scale": (
                "Per-question values/deltas are fractions; aggregate deltas are percentage points"
            ),
            "f1_weighting": (
                "Registered F1 is equally weighted group-macro; W/T/L and question means differ"
            ),
            "subsets": (
                "Fixed input routing / actual calls only; descriptive, not new primary endpoints"
            ),
            "budget": "Equal call and output-token caps do not imply equal actual tokens",
            "cost": (
                "Per-arm logical Reader work differs from whole-run physical usage; "
                "never sum arm costs as physical"
            ),
            "reasoning_tokens": (
                "Reported separately; do not add reasoning tokens to output tokens again"
            ),
            "elapsed_seconds": "Sum of request durations, not wall-clock run duration",
            "dollar_cost": "Not estimated without explicit endpoint-specific prices",
        },
        "coverage": loaded["coverage"],
        "arms": arms,
        "all_cases_comparisons": _comparisons(case_ids, loaded),
        "ar_subsets": subsets,
        "ar_trigger_audit": {
            "inputs_available": inputs is not None,
            "route_counts": dict(sorted(route_counts.items())) if inputs is not None else None,
            "trigger_but_not_called": [cid for cid in trigger_ids if cid not in set(actual_ids)]
            if inputs is not None
            else None,
            "called_without_trigger": [cid for cid in actual_ids if cid not in set(trigger_ids)]
            if inputs is not None
            else None,
            "per_case": trigger_details if inputs is not None else None,
        },
        "shared_upstream_usage": analysis._shared_upstream_usage(
            loaded["upstream"], config["case_ids"]
        ),
        "physical_usage": _physical_usage(run_dir / "physical_usage.json"),
    }
    for name, path in loaded["paths"].items():
        if analysis._sha256_file(path) != loaded["hashes"][name]:
            raise ValueError(f"Source changed during diagnostics: {path.name}")
    return summary


def _number(value: int | float | None) -> str:
    if value is None:
        return "unknown"
    return f"{value:,}" if isinstance(value, int) else f"{value:,.2f}"


def _comparison_table(comparisons: dict[str, Any]) -> list[str]:
    lines = [
        "| Comparator | F1 W/T/L | Accuracy W/T/L | Completeness W/T/L | "
        "F1 delta (group-macro, pp) | Accuracy delta (pp) | Completeness delta (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, comparison in comparisons.items():
        metrics = comparison["metrics"]
        cells = [f"{metrics[m]['win']}/{metrics[m]['tie']}/{metrics[m]['loss']}" for m in METRICS]
        deltas = [_number(metrics[m]["registered_weighting_delta_pp"]) for m in METRICS]
        lines.append("| " + " | ".join([arm, *cells, *deltas]) + " |")
    return lines


def render_markdown(summary: dict[str, Any]) -> str:
    identity = summary["identity"]
    lines = [
        "# Coverage revision descriptive diagnostics",
        "",
        f"Completed run: {identity['n_cases']} cases, eight arms, additional-call cap 3. "
        f"Reader: `{identity['model']}`. Judge: `{identity['judge_model']}`.",
        "",
        "This supplement describes behavior and cost. AR subsets use frozen input routing or "
        "actual AR calls, never scores; they are not new primary endpoints. The registered "
        "report remains the source for primary estimates and confidence intervals.",
        "",
        "## Answer length and revisions",
        "",
        "Words are whitespace-separated. Abstentions match the frozen exact strings after "
        "strip/casefold. Accepted EDIT counts refer to syntax/source-valid edits, not verified "
        "semantic correctness; generic whole-answer revisions are reported separately in JSON.",
        "",
        "| Arm | Mean words | Median | P95 | Mean non-abstention words | Abstentions | "
        "Accepted EDIT cases | Invalid plan cases | Invalid proposal cases | "
        "AR called / restored |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, details in summary["arms"].items():
        words, counts = details["word_counts"], details["case_counts"]
        cells = [
            arm,
            *[_number(words["all_answers"][key]) for key in ("mean", "median", "p95")],
            _number(words["non_abstentions"]["mean"]),
            *[
                _number(counts[key])
                for key in ("abstentions", "accepted_edit", "invalid_plan", "invalid_proposal")
            ],
            f"{counts['ar_called']} / {counts['ar_restored']}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "## COVERAGE versus every comparator",
        "",
        "W/T/L counts are per question. Registered F1 deltas average within groups "
        "and then give every group equal weight; they need not match question-average "
        "F1 deltas. JSON includes every paired case and both delta aggregations.",
        "",
        *_comparison_table(summary["all_cases_comparisons"]),
    ]
    for name, subset in summary["ar_subsets"].items():
        lines += [
            "",
            f"## Descriptive AR subset: {name}",
            "",
            f"{subset['definition']}. Cases: {subset['n_cases']}.",
            "",
            *_comparison_table(subset["comparisons"]),
        ]
    audit = summary["ar_trigger_audit"]
    if audit["inputs_available"]:
        lines += [
            "",
            f"Trigger eligible but no AR call: {len(audit['trigger_but_not_called'])}; "
            f"AR called without trigger: {len(audit['called_without_trigger'])}. "
            "All case IDs and route decisions are retained in JSON.",
        ]
    else:
        lines += [
            "",
            "Frozen inference inputs were not supplied; input-trigger eligibility "
            "was not reconstructed. Supply --data to enable it.",
        ]
    lines += [
        "",
        "## Measured usage",
        "",
        "Equal caps do not imply equal actual token use. Each standalone chain adds "
        "the common upstream exactly once per case. Arm rows allocate shared stages "
        "to each hypothetical standalone method and must not be summed as physical "
        "requests. Unknown usage is not zero. Reasoning tokens are a subset of output "
        "tokens and are not added again. No dollar prices are assumed.",
        "",
        "| Arm | Incremental calls | Input tokens | Output tokens | Reasoning tokens | "
        "Full-chain calls | Full-chain input tokens | Full-chain output tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, details in summary["arms"].items():
        incremental = details["incremental_reader_usage"]["totals"]
        chain = details["full_chain_reader_usage"]
        totals = chain["totals"] or {}
        cells = [
            arm,
            *[_number(incremental[key]) for key in COST_KEYS[:4]],
            _number(chain["calls_if_known"]),
            _number(totals.get("input_tokens")),
            _number(totals.get("output_tokens")),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    upstream = summary["shared_upstream_usage"]
    lines += [
        "",
        f"Shared upstream: complete measured usage for {upstream['n_known_cases']} / "
        f"{upstream['n_expected_cases']} cases; deduplicated by case ID.",
    ]
    physical = summary["physical_usage"]
    if physical["available"]:
        totals = physical["totals"]
        lines += [
            "",
            f"Whole-run physical attempts: {_number(totals['calls'])} "
            f"({physical['successful_calls']} successful, {physical['failed_calls']} failed); "
            f"input tokens {_number(totals['input_tokens'])}, output tokens "
            f"{_number(totals['output_tokens'])}. This includes Judge calls.",
            "",
            "| Requested model | Actual calls | Input tokens | Output tokens | Reasoning tokens |",
            "|---|---:|---:|---:|---:|",
        ]
        for model, details in physical["by_model"].items():
            cells = [model, *[_number(details["totals"][key]) for key in COST_KEYS[:4]]]
            lines.append("| " + " | ".join(cells) + " |")
    else:
        lines += ["", "Physical usage is unavailable; logical usage is not a substitute."]
    lines += [
        "",
        "## Artifact bindings",
        "",
        f"Run identity: `{summary['source']['identity_sha256']}`. "
        f"Registered report SHA-256: `{summary['source']['report_sha256']}`. "
        "JSON records all source hashes, stage counters, case lists, and usage subsets.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Completed run containing report.json")
    parser.add_argument("--data", type=Path, help="Frozen input bundle directory or inputs.jsonl")
    parser.add_argument(
        "--output-dir", type=Path, help="New directory; existing outputs are refused"
    )
    args = parser.parse_args(argv)
    output = (args.output_dir or args.run_dir / "coverage_diagnostics").resolve()
    if output.exists():
        parser.error(f"Output directory already exists; choose a new path: {output}")
    try:
        summary = summarize(args.run_dir, args.data)
        artifacts = {
            "summary.json": json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
            + "\n",
            "SUMMARY.md": render_markdown(summary),
        }
        output.mkdir(parents=True, exist_ok=False)
        for name, value in artifacts.items():
            with (output / name).open("x", encoding="utf-8") as stream:
                stream.write(value)
                stream.flush()
                os.fsync(stream.fileno())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "status": "complete",
                "descriptive_only": True,
                "n_cases": summary["identity"]["n_cases"],
                "output_dir": str(output),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
