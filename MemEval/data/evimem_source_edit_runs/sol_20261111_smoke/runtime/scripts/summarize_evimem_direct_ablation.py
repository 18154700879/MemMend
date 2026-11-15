#!/usr/bin/env python3
"""Summarize a completed nine-arm direct-revision LoCoMo ablation offline.

The registered report supplies all full-run paired estimates and confidence
intervals. This script adds category, component, stage-sharing and measured-cost
diagnostics after generation and scoring have finished. It never calls a model,
re-scores an answer, or writes into the run or data bundle.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agents_memory import evimem_validation_analysis as analysis  # noqa: E402
from agents_memory.checkpoint import content_hash  # noqa: E402
from agents_memory.evimem_direct_ablation import COMPONENTS, DEFAULT_ARMS  # noqa: E402
from agents_memory.evimem_validation_data import canonical, file_sha  # noqa: E402

STUDY = "direct_revision_ablation_v1"
CATEGORY_IDS = (1, 2, 3, 4, 5)
ARMS = tuple(DEFAULT_ARMS)
MAIN = "NO_VAR_DIRECT"
COMPONENT_ABLATIONS = ("DIRECT_NO_AR", "DIRECT_NO_ROUTE", "DIRECT_NO_BOUNDS")
METRICS = ("f1", "judge_accuracy", "judge_relevance", "judge_completeness", "judge_mean")
USAGE_KEYS = ("calls", "input_tokens", "output_tokens", "reasoning_tokens", "elapsed_seconds")
TOKEN_KEYS = ("input_tokens", "output_tokens", "reasoning_tokens")
TIE_TOLERANCE = 1e-12
STAGE_EDIT = re.compile(r"^DIRECT/EDIT/[0-9a-f]{64}$")
Key = tuple[str, str, int]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _read_lines(path: Path) -> list[dict[str, Any]]:
    return analysis._read_jsonl(path, allow_partial=False)[0]


def _load_data(data: Path, config: dict[str, Any]) -> tuple[dict, dict, dict, dict]:
    identity = config["identity"]
    manifest_path = data / "manifest.json"
    input_path = data / "inputs.jsonl"
    target_path = data / "targets.jsonl"
    manifest = analysis._read_json_object(manifest_path)
    _require(
        content_hash(manifest) == identity["dataset_hash"],
        "Data manifest hash differs from run",
    )
    _require(manifest.get("mode") == "raw-locomo", "Expected raw LoCoMo inference data")
    _require(
        manifest.get("freshness") == "development"
        and manifest.get("freshness_gate_passed") is False
        and manifest.get("frozen_upstream") is None,
        "Expected previously exposed development data and fresh common upstream",
    )
    _require(
        manifest.get("protocol_sha256") == identity.get("protocol_sha256"),
        "Data and run use different protocols",
    )
    _require(
        file_sha(input_path) == manifest.get("inputs_sha256") == identity.get("inputs_sha256"),
        "Input file differs from data/run binding",
    )
    _require(
        file_sha(target_path) == manifest.get("targets_sha256") == identity.get("targets_sha256"),
        "Target file differs from data/run binding",
    )
    inputs: dict[str, dict[str, Any]] = {}
    # Keep only fields needed for post-run diagnostics, not 244 MB of repeated
    # conversation text. Targets are opened only in this analysis process.
    with input_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            cid = row.get("case_id")
            _require(isinstance(cid, str) and cid not in inputs, "Duplicate/invalid input case")
            _require(
                isinstance(row.get("question"), str)
                and isinstance(row.get("group_id"), str)
                and row.get("upstream") == {},
                f"Invalid question, group or frozen upstream: {cid}",
            )
            inputs[cid] = {
                "question": row["question"],
                "question_date": row.get("question_date"),
                "group_id": row["group_id"],
            }
    targets = {}
    for row in _read_lines(target_path):
        cid = row.get("case_id")
        _require(isinstance(cid, str) and cid not in targets, "Duplicate/invalid target case")
        _require(
            type(row.get("category")) is int
            and row["category"] in CATEGORY_IDS
            and isinstance(row.get("reference"), str),
            f"Invalid LoCoMo category or non-string reference: {cid}",
        )
        targets[cid] = {
            "category": row["category"], "reference_empty": not row["reference"].strip()
        }
    case_ids = set(config["case_ids"])
    _require(set(inputs) == set(targets) == case_ids, "Run must cover the entire bound data bundle")
    _require(len(inputs) == manifest.get("input_count"), "Data manifest input_count mismatch")
    return manifest, inputs, targets, {
        "data_manifest_sha256": file_sha(manifest_path),
        "inputs_sha256": file_sha(input_path),
        "targets_sha256": file_sha(target_path),
    }


def _load_completed(
    run_dir: Path,
    data: Path,
    protocol_path: Path,
    *,
    expected_cases: int,
    expected_groups: int,
    require_all_categories: bool,
) -> dict[str, Any]:
    paths = {
        "manifest_sha256": run_dir / "manifest.json",
        "results_sha256": run_dir / "results.jsonl",
        "scores_sha256": run_dir / "scores.jsonl",
        "physical_usage_sha256": run_dir / "physical_usage.json",
        "report_sha256": run_dir / "report.json",
    }
    report = analysis._read_json_object(paths["report_sha256"])
    _require(report.get("status") == "complete", "A complete registered report.json is required")
    hashes = {name: analysis._sha256_file(path) for name, path in paths.items()}
    _require(all(hashes.values()), "Completed run is missing a required artifact")
    for name in ("manifest_sha256", "results_sha256", "scores_sha256", "physical_usage_sha256"):
        _require(
            report.get("source", {}).get(name) == hashes[name],
            f"Registered report does not bind current {name}",
        )
    manifest = analysis._read_json_object(paths["manifest_sha256"])
    config = analysis._validate_manifest(manifest)
    identity = config["identity"]
    _require(
        identity.get("protocol", {}).get("study") == STUDY
        and tuple(config["arms"]) == ARMS
        and config["budgets"] == (3,)
        and config["final_arm"] == MAIN,
        "Expected the registered nine-arm direct study at budget three",
    )
    _require(
        manifest.get("status") == "judged"
        and manifest.get("results_sha256") == hashes["results_sha256"]
        and manifest.get("scores_sha256") == hashes["scores_sha256"],
        "Run manifest is not judged or does not bind results/scores",
    )
    _require(
        manifest.get("identity_sha256") == report.get("source", {}).get("identity_sha256")
        == content_hash(identity),
        "Run/report identity mismatch",
    )
    _require(
        identity.get("partial_case_selection") is False
        and len(config["case_ids"]) == expected_cases,
        f"Expected the complete {expected_cases}-case run, not a smoke subset",
    )
    _require(
        file_sha(protocol_path) == identity.get("protocol_sha256")
        and json.loads(protocol_path.read_text(encoding="utf-8")) == identity["protocol"],
        "Protocol file differs from frozen run identity",
    )
    code_hash = identity.get("code_sha256", {}).get("src/agents_memory/evimem_direct_ablation.py")
    _require(
        code_hash == file_sha(ROOT / "src/agents_memory/evimem_direct_ablation.py"),
        "Current direct-stage contract differs from the frozen run code",
    )
    data_manifest, inputs, targets, data_hashes = _load_data(data, config)
    _require(
        len({row["group_id"] for row in inputs.values()}) == expected_groups,
        "Unexpected number of LoCoMo conversation groups",
    )
    if require_all_categories:
        _require(
            {row["category"] for row in targets.values()} == set(CATEGORY_IDS),
            "Full LoCoMo run must contain categories 1–5",
        )
    result_rows = _read_lines(paths["results_sha256"])
    score_rows = _read_lines(paths["scores_sha256"])
    results, groups, upstream = analysis._index_results(result_rows, config)
    scores, references = analysis._index_scores(score_rows, config, results)
    applicable = analysis._metric_applicability(config, scores)
    coverage, _ = analysis._coverage(config, results, scores, applicable)
    _require(
        coverage["incomplete_rows"] == 0 and coverage == report.get("coverage"),
        "Run is incomplete or registered coverage differs from current rows",
    )
    _require(
        report.get("identity", {}).get("arms") == list(ARMS)
        and report["identity"].get("n_cases") == expected_cases
        and report["identity"].get("dataset_hash") == identity["dataset_hash"],
        "Registered report identity summary differs from run",
    )
    _require(
        set(report.get("by_budget", {})) == {"3"}
        and set(report["by_budget"]["3"].get("arms", {})) == set(ARMS)
        and set(report["by_budget"]["3"].get("final_vs_baselines", {}))
        == set(ARMS) - {MAIN},
        "Registered report lacks an arm or main comparison",
    )
    for cid in config["case_ids"]:
        _require(inputs[cid]["group_id"] == groups[cid], f"Input/result group differs: {cid}")
        _require(
            references[cid] is targets[cid]["reference_empty"],
            f"Score/reference empty-state differs: {cid}",
        )
    for key, row in results.items():
        _require(
            row.get("answer_sha256") == content_hash(row["answer"]),
            f"Answer hash mismatch: {key}",
        )
    return {
        "run_dir": run_dir,
        "data_dir": data,
        "paths": {**paths, "data_manifest_sha256": data / "manifest.json",
                  "inputs_sha256": data / "inputs.jsonl", "targets_sha256": data / "targets.jsonl",
                  "protocol_file_sha256": protocol_path},
        "hashes": {**hashes, **data_hashes, "protocol_file_sha256": file_sha(protocol_path)},
        "report": report,
        "manifest": manifest,
        "data_manifest": data_manifest,
        "config": config,
        "inputs": inputs,
        "targets": targets,
        "results": results,
        "scores": scores,
        "groups": groups,
        "upstream": upstream,
    }


def _stages(row: dict[str, Any]) -> dict[str, dict[str, Any]]:
    cid, arm = row["case_id"], row["arm"]
    diagnostics = row.get("diagnostics", {})
    stages = diagnostics.get("stage_diagnostics")
    _require(isinstance(stages, dict), f"Missing stage diagnostics: {cid}/{arm}")
    names = row.get("stages")
    _require(
        isinstance(names, list) and len(names) == len(stages) and set(names) == set(stages),
        f"Stage names and diagnostics differ: {cid}/{arm}",
    )
    calls = input_tokens = output_tokens = reasoning_tokens = 0
    for name, stage in stages.items():
        _require(isinstance(stage, dict), f"Invalid stage diagnostics: {cid}/{name}")
        n = stage.get("logical_calls")
        records = stage.get("request_records")
        usage = stage.get("usage", {})
        _require(
            type(n) is int and n >= 0 and isinstance(records, list) and len(records) == n
            and isinstance(stage.get("status"), str)
            and isinstance(usage, dict),
            f"Invalid stage call/status contract: {cid}/{name}",
        )
        calls += n
        for key, accumulator in (
            ("prompt_tokens", "input"),
            ("completion_tokens", "output"),
            ("reasoning_tokens", "reasoning"),
        ):
            value = usage.get(key)
            _require(type(value) is int and value >= 0, f"Invalid stage usage: {cid}/{name}/{key}")
            if accumulator == "input":
                input_tokens += value
            elif accumulator == "output":
                output_tokens += value
            else:
                reasoning_tokens += value
    reader = row["reader_usage"]
    _require(
        calls == diagnostics.get("logical_calls") == reader["calls"]
        and input_tokens == reader["input_tokens"]
        and output_tokens == reader["output_tokens"]
        and reasoning_tokens == reader["reasoning_tokens"],
        f"Stage and result Reader usage differ: {cid}/{arm}",
    )
    return stages


class StageCheckpoints:
    """Read exact completed direct stages, including the AR output candidate."""

    def __init__(self, run_dir: Path, run_sha256: str):
        self.directory = run_dir / "stages_budget_3"
        self.run_sha256 = run_sha256
        self.cache: dict[tuple[str, str], dict[str, Any]] = {}

    def get(self, case_id: str, name: str, diagnostics: dict[str, Any]) -> dict[str, Any]:
        key = (case_id, name)
        if key not in self.cache:
            path = self.directory / (content_hash([case_id, name]) + ".json")
            saved = analysis._read_json_object(path)
            identity = saved.get("identity", {})
            value = saved.get("value", {})
            _require(
                isinstance(identity, dict)
                and identity.get("run_sha256") == self.run_sha256
                and identity.get("case_id") == case_id
                and identity.get("stage") == name
                and saved.get("identity_sha256") == content_hash(identity)
                and isinstance(value, dict)
                and saved.get("value_sha256") == content_hash(value)
                and value.get("stages") == [name]
                and isinstance(value.get("answer"), str)
                and value["answer"].strip()
                and isinstance(identity.get("input"), dict)
                and value.get("diagnostics", {}).get("input_identity_sha256")
                == content_hash(identity["input"]),
                f"Invalid direct stage checkpoint: {case_id}/{name}",
            )
            self.cache[key] = value
        value = self.cache[key]
        _require(
            value.get("diagnostics") == diagnostics,
            f"Result does not match exact saved direct stage: {case_id}/{name}",
        )
        return value


def _direct_stages(row: dict[str, Any], checkpoints: StageCheckpoints) -> dict[str, Any]:
    stages = _stages(row)
    arm, cid = row["arm"], row["case_id"]
    _require(arm in COMPONENTS, "Expected a direct-component arm")
    expected_ar, expected_route, expected_bounds = COMPONENTS[arm]
    diagnostics = row["diagnostics"]
    _require(
        diagnostics.get("ablation") == {
            "enable_ar": expected_ar,
            "apply_route": expected_route,
            "enforce_edit_addition_limits": expected_bounds,
        }
        and diagnostics.get("call_slots") == {"AR": 1, "EDIT": 2}
        and diagnostics.get("max_calls_per_arm") == 3,
        f"Direct arm component/call-slot contract differs: {cid}/{arm}",
    )
    ar_name = "DIRECT/AR"
    edit_names = [name for name in stages if STAGE_EDIT.fullmatch(name)]
    _require(
        set(stages) == set(edit_names) | ({ar_name} if expected_ar else set())
        and len(edit_names) <= 1
        and (bool(edit_names) or expected_ar),
        f"Unexpected direct stage inventory: {cid}/{arm}",
    )
    ar = checkpoints.get(cid, ar_name, stages[ar_name]) if expected_ar else None
    edit = (
        checkpoints.get(cid, edit_names[0], stages[edit_names[0]]) if edit_names else None
    )
    if ar is not None:
        ar_diag = ar["diagnostics"]
        _require(
            ar_diag.get("component") == "AR" and ar_diag.get("stage_call_cap") == 1,
            f"Invalid AR component stage: {cid}/{arm}",
        )
    if edit is not None:
        edit_diag = edit["diagnostics"]
        route = diagnostics.get("original_edit_route")
        execution = "review" if not expected_route or route else "unrouted"
        _require(
            type(route) is bool
            and edit_diag.get("component") == "EDIT"
            and edit_diag.get("stage_call_cap") == 2
            and edit_diag.get("execution") == execution
            and edit_diag.get("enforce_edit_addition_limits") is expected_bounds,
            f"Invalid EDIT execution/rules contract: {cid}/{arm}",
        )
        if execution == "unrouted":
            _require(
                edit_diag["logical_calls"] == 0 and edit_diag.get("status") == "unrouted",
                f"Unrouted EDIT consumed Reader calls: {cid}/{arm}",
            )
    return {"ar": ar, "edit": edit, "edit_name": edit_names[0] if edit_names else None}


def _same_exact_stage(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return (
        left["edit_name"] == right["edit_name"]
        and left["edit"] == right["edit"]
    )


def _inspect_components(loaded: dict[str, Any]) -> dict[str, Any]:
    results = loaded["results"]
    checkpoints = StageCheckpoints(
        loaded["run_dir"], loaded["manifest"]["identity_sha256"]
    )
    cases: list[dict[str, Any]] = []
    counters: Counter[str] = Counter()
    for cid in loaded["config"]["case_ids"]:
        pg = results[(cid, "PG", 3)]["answer"]
        direct = {
            arm: _direct_stages(results[(cid, arm, 3)], checkpoints)
            for arm in (MAIN, *COMPONENT_ABLATIONS)
        }
        main = direct[MAIN]
        no_ar = direct["DIRECT_NO_AR"]
        no_route = direct["DIRECT_NO_ROUTE"]
        no_bounds = direct["DIRECT_NO_BOUNDS"]
        _require(main["ar"] is not None, f"Main AR stage missing: {cid}")
        ar_answer = main["ar"]["answer"]
        _require(
            main["ar"]["diagnostics"].get("candidate_sha256") == content_hash(pg),
            f"AR must start at the shared PG answer: {cid}",
        )
        _require(
            main["ar"] == no_route["ar"] == no_bounds["ar"],
            f"AR was not shared exactly by main, no-route and no-bounds: {cid}",
        )
        if main["edit"] is not None:
            _require(
                main["edit"]["diagnostics"].get("candidate_sha256")
                == content_hash(ar_answer),
                f"Main EDIT candidate differs from saved AR output: {cid}",
            )
        _require(
            no_ar["edit"] is not None
            and no_ar["edit"]["diagnostics"].get("candidate_sha256")
            == content_hash(pg),
            f"No-AR EDIT must start at shared PG: {cid}",
        )
        for arm in ("DIRECT_NO_ROUTE", "DIRECT_NO_BOUNDS"):
            edit = direct[arm]["edit"]
            if edit is not None:
                _require(
                    edit["diagnostics"].get("candidate_sha256") == content_hash(ar_answer),
                    f"{arm} EDIT candidate differs from saved AR output: {cid}",
                )
        main_route = results[(cid, MAIN, 3)]["diagnostics"].get("original_edit_route")
        no_ar_route = results[(cid, "DIRECT_NO_AR", 3)]["diagnostics"].get(
            "original_edit_route"
        )
        no_route_route = results[(cid, "DIRECT_NO_ROUTE", 3)]["diagnostics"].get(
            "original_edit_route"
        )
        if main["edit"] is not None:
            _require(
                main_route is no_route_route
                and main_route is results[(cid, "DIRECT_NO_BOUNDS", 3)]["diagnostics"].get(
                    "original_edit_route"
                ),
                f"Same AR answer produced different route flags: {cid}",
            )
        changed_candidate = ar_answer != pg
        changed_route = type(main_route) is bool and main_route is not no_ar_route
        route_false = main_route is False
        main_edit_calls = main["edit"]["diagnostics"]["logical_calls"] if main["edit"] else 0
        no_route_calls = (
            no_route["edit"]["diagnostics"]["logical_calls"] if no_route["edit"] else 0
        )
        route_added_calls = route_false and no_route_calls > main_edit_calls
        if not changed_candidate and main["edit"] is not None:
            _require(
                main_route is no_ar_route and _same_exact_stage(main, no_ar),
                f"Unchanged AR candidate did not share exact EDIT with no-AR: {cid}",
            )
            _require(
                results[(cid, MAIN, 3)]["answer"] == results[(cid, "DIRECT_NO_AR", 3)]["answer"],
                f"Shared EDIT produced different final answers with no-AR: {cid}",
            )
            counters["exact_main_no_ar_edit"] += 1
        if main_route is True and main["edit"] is not None:
            _require(
                _same_exact_stage(main, no_route),
                f"Routed main did not share exact EDIT with no-route: {cid}",
            )
            _require(
                results[(cid, MAIN, 3)]["answer"] == results[(cid, "DIRECT_NO_ROUTE", 3)]["answer"],
                f"Shared EDIT produced different final answers with no-route: {cid}",
            )
            counters["exact_main_no_route_edit"] += 1
        if main["edit"] is not None and no_bounds["edit"] is not None:
            _require(
                main["edit_name"] != no_bounds["edit_name"],
                f"Bounded and unbounded EDIT incorrectly shared a stage: {cid}",
            )
        errors = (
            main["edit"]["diagnostics"].get("proposal_validation", {}).get("errors", [])
            if main["edit"] else []
        )
        bounds_rejected = any(
            isinstance(error, str) and error.startswith("repair_only_the_missing_phrase_at_most_")
            for error in errors
        )
        flags = {
            "ar_changed_candidate": changed_candidate,
            "ar_changed_route": changed_route,
            "main_route_false": route_false,
            "route_bypass_added_calls": route_added_calls,
            "bounds_rejected_main_proposal": bounds_rejected,
            "bounds_changed_final_answer": (
                results[(cid, MAIN, 3)]["answer"]
                != results[(cid, "DIRECT_NO_BOUNDS", 3)]["answer"]
            ),
        }
        counters.update({name: int(enabled) for name, enabled in flags.items()})
        cases.append({
            "case_id": cid,
            "category": loaded["targets"][cid]["category"],
            "group_id": loaded["groups"][cid],
            "ar_status": main["ar"]["diagnostics"]["status"],
            "ar_decision": main["ar"]["diagnostics"].get("decision"),
            "ar_calls": main["ar"]["diagnostics"]["logical_calls"],
            "main_edit_calls": main_edit_calls,
            "no_route_edit_calls": no_route_calls,
            "main_edit_route": main_route,
            "no_ar_edit_route": no_ar_route,
            **flags,
        })
    return {
        "n_cases": len(cases),
        "counts": dict(sorted(counters.items())),
        "case_ids": {
            name: [case["case_id"] for case in cases if case.get(name) is True]
            for name in (
                "ar_changed_candidate", "ar_changed_route", "main_route_false",
                "route_bypass_added_calls", "bounds_rejected_main_proposal",
                "bounds_changed_final_answer",
            )
        },
        "per_case": cases,
        "stage_scope": (
            "Same exact checkpoint and diagnostics are required whenever AR leaves the "
            "candidate unchanged (main/no-AR) or the main route enters review "
            "(main/no-route). Bounded and unbounded EDIT identities stay distinct."
        ),
    }


def _metric(score: dict[str, Any], name: str) -> float:
    if name == "judge_mean":
        return sum(score["metrics"][key] for key in analysis.JUDGE_NAMES) / 3
    return score["metrics"][name]


def _estimate_arm(case_ids: list[str], arm: str, metric: str, loaded: dict[str, Any]) -> float:
    values = [
        (loaded["groups"][cid], _metric(loaded["scores"][(cid, arm, 3)], metric))
        for cid in case_ids
    ]
    estimate = analysis._estimate(values, metric)
    _require(estimate is not None, "Cannot summarize an empty score subset")
    return 100 * estimate


def _paired(
    case_ids: list[str], baseline: str, loaded: dict[str, Any], *, cite_report: bool
) -> dict[str, Any]:
    output: dict[str, Any] = {"candidate": MAIN, "baseline": baseline, "n_pairs": len(case_ids)}
    metric_results = {}
    for metric in METRICS:
        counts: Counter[str] = Counter()
        values = []
        for cid in case_ids:
            delta = (
                _metric(loaded["scores"][(cid, MAIN, 3)], metric)
                - _metric(loaded["scores"][(cid, baseline, 3)], metric)
            )
            counts["tie" if abs(delta) <= TIE_TOLERANCE else "win" if delta > 0 else "loss"] += 1
            values.append((loaded["groups"][cid], delta))
        estimate = analysis._estimate(values, metric)
        item = {
            "win": counts["win"], "tie": counts["tie"], "loss": counts["loss"],
            "question_mean_delta_pp": (
                100 * sum(value for _, value in values) / len(values) if values else None
            ),
            "registered_weighting_delta_pp": 100 * estimate if estimate is not None else None,
            "estimand": analysis._metric_estimand(metric),
        }
        if cite_report:
            audited = loaded["report"]["by_budget"]["3"]["final_vs_baselines"][baseline]
            _require(
                audited.get("candidate") == MAIN
                and audited.get("baseline") == baseline
                and audited.get("n_complete_pairs") == len(case_ids),
                f"Registered paired comparison is incomplete: {baseline}",
            )
            published = audited["metrics"][metric]
            n_groups = len({loaded["groups"][cid] for cid in case_ids})
            ci = published.get("ci95_pp")
            ci_available = n_groups >= 2
            valid_ci = (
                isinstance(ci, list)
                and len(ci) == 2
                and all(type(value) in (int, float) and math.isfinite(value) for value in ci)
                and ci[0] <= ci[1]
            ) if ci_available else ci is None
            _require(
                published.get("n_pairs") == len(case_ids)
                and published.get("n_groups") == n_groups
                and published.get("estimand") == item["estimand"]
                and published.get("ci_status") == (
                    "available" if ci_available else "fewer_than_two_independent_groups"
                )
                and valid_ci
                and math.isclose(
                    published["baseline_percent"],
                    _estimate_arm(case_ids, baseline, metric, loaded),
                    rel_tol=1e-9, abs_tol=1e-8,
                )
                and math.isclose(
                    published["candidate_percent"],
                    _estimate_arm(case_ids, MAIN, metric, loaded),
                    rel_tol=1e-9, abs_tol=1e-8,
                )
                and math.isclose(
                    published["delta_pp"], item["registered_weighting_delta_pp"],
                    rel_tol=1e-9, abs_tol=1e-8,
                ),
                f"Registered {metric} comparison differs from current scores: {baseline}",
            )
            item["registered_report"] = {
                key: published[key]
                for key in (
                    "baseline_percent", "candidate_percent", "delta_pp", "ci95_pp",
                    "ci_status", "n_pairs", "n_groups", "estimand",
                )
            }
        metric_results[metric] = item
    output["metrics"] = metric_results
    output["answer_changed_cases"] = sum(
        loaded["results"][(cid, MAIN, 3)]["answer"]
        != loaded["results"][(cid, baseline, 3)]["answer"]
        for cid in case_ids
    )
    return output


def _categories(loaded: dict[str, Any]) -> dict[str, Any]:
    all_ids = list(loaded["config"]["case_ids"])
    partitions: dict[str, tuple[str, list[str]]] = {
        str(category): (
            f"Category {category}",
            [cid for cid in all_ids if loaded["targets"][cid]["category"] == category],
        )
        for category in CATEGORY_IDS
    }
    partitions["answerable_1_4"] = (
        "Categories 1–4",
        [cid for cid in all_ids if loaded["targets"][cid]["category"] in (1, 2, 3, 4)],
    )
    partitions["adversarial_5"] = (
        "Category 5",
        [cid for cid in all_ids if loaded["targets"][cid]["category"] == 5],
    )
    partitions["nonempty_reference"] = (
        "Nonempty reference",
        [cid for cid in all_ids if not loaded["targets"][cid]["reference_empty"]],
    )
    partitions["empty_reference"] = (
        "Empty reference",
        [cid for cid in all_ids if loaded["targets"][cid]["reference_empty"]],
    )
    output = {}
    for name, (label, case_ids) in partitions.items():
        if not case_ids:
            continue
        arm_metrics = {
            arm: {metric: _estimate_arm(case_ids, arm, metric, loaded) for metric in METRICS}
            for arm in ARMS
        }
        deltas = {
            arm: {
                metric: arm_metrics[MAIN][metric] - arm_metrics[arm][metric]
                for metric in METRICS
            }
            for arm in ARMS if arm != MAIN
        }
        output[name] = {
            "name": label,
            "n_cases": len(case_ids),
            "n_groups": len({loaded["groups"][cid] for cid in case_ids}),
            "n_empty_references": sum(
                loaded["targets"][cid]["reference_empty"] for cid in case_ids
            ),
            "n_nonempty_references": sum(
                not loaded["targets"][cid]["reference_empty"] for cid in case_ids
            ),
            "arm_metrics_percent": arm_metrics,
            "main_vs_all_arms": deltas,
            "main_vs_components": {arm: deltas[arm] for arm in COMPONENT_ABLATIONS},
            "interpretation": (
                "Descriptive subset values; no new confidence interval or primary test"
            ),
        }
    return output


def _usage_totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    usage = [row["reader_usage"] for row in rows]
    complete = all(item["usage_complete"] for item in usage)
    return {
        "n_cases": len(rows),
        "usage_complete_cases": sum(item["usage_complete"] for item in usage),
        "usage_complete": complete,
        "calls": sum(item["calls"] for item in usage),
        **{
            key: sum(item[key] for item in usage) if complete else None for key in TOKEN_KEYS
        },
        "observed_known_token_sums": {
            key: sum(item[key] for item in usage if item["usage_complete"]) for key in TOKEN_KEYS
        },
        "elapsed_seconds": sum(item["elapsed_seconds"] for item in usage),
    }


def _same_usage_totals(observed: Any, expected: dict[str, Any]) -> bool:
    if not isinstance(observed, dict) or any(key not in observed for key in USAGE_KEYS):
        return False
    elapsed = observed["elapsed_seconds"]
    return (
        all(observed[key] == expected[key] for key in USAGE_KEYS if key != "elapsed_seconds")
        and type(elapsed) in (int, float)
        and math.isfinite(elapsed)
        and math.isclose(
            elapsed, expected["elapsed_seconds"], rel_tol=1e-9, abs_tol=1e-6
        )
    )


def _full_chain(arm: str, loaded: dict[str, Any]) -> dict[str, Any]:
    case_ids = loaded["config"]["case_ids"]
    known = []
    calls = 0
    known_totals = dict.fromkeys(USAGE_KEYS, 0)
    for cid in case_ids:
        upstream = loaded["upstream"][cid]
        extra = loaded["results"][(cid, arm, 3)]["reader_usage"]
        _require("calls" in upstream, f"Missing upstream call count: {cid}")
        calls += upstream["calls"] + extra["calls"]
        if upstream.get("usage_complete") is True and extra["usage_complete"]:
            known.append(cid)
            for key in USAGE_KEYS:
                known_totals[key] += upstream[key] + extra[key]
    complete = len(known) == len(case_ids)
    return {
        "n_cases": len(case_ids),
        "usage_complete_cases": len(known),
        "usage_complete": complete,
        "calls": calls,
        **{key: known_totals[key] if complete else None for key in TOKEN_KEYS},
        "elapsed_seconds": known_totals["elapsed_seconds"] if complete else None,
        "known_subset_totals": known_totals,
        "scope": (
            "This study's fixed common SC/PG upstream once per case, plus this arm's "
            "logical additional Reader work; not an independently optimized deployment cost"
        ),
    }


def _physical_usage(path: Path) -> dict[str, Any]:
    physical = analysis._read_json_object(path)
    totals = analysis._validate_usage(physical, "physical_usage")
    _require(
        type(physical.get("successful_calls")) is int
        and type(physical.get("failed_calls")) is int
        and physical["successful_calls"] + physical["failed_calls"] == totals["calls"],
        "Physical attempt success/failure counts do not match",
    )
    by_model = physical.get("by_model")
    _require(isinstance(by_model, dict), "Physical usage lacks by_model breakdown")
    models = {
        model: analysis._validate_usage(value, f"physical_usage.by_model.{model}")
        for model, value in by_model.items()
    }
    _require(
        sum(value["calls"] for value in models.values()) == totals["calls"],
        "Physical per-model calls do not sum to all requests",
    )
    _require(
        all(sum(value[key] for value in models.values()) == totals[key] for key in TOKEN_KEYS)
        and math.isclose(
            sum(value["elapsed_seconds"] for value in models.values()),
            totals["elapsed_seconds"], rel_tol=1e-9, abs_tol=1e-6,
        )
        and all(value["usage_complete"] for value in models.values())
        is totals["usage_complete"],
        "Physical per-model usage totals do not sum to all requests",
    )

    def display(value: dict[str, Any]) -> dict[str, Any]:
        return {
            "calls": value["calls"],
            "usage_complete": value["usage_complete"],
            **{
                key: value[key] if value["usage_complete"] else None for key in TOKEN_KEYS
            },
            "observed_partial_token_sums": {key: value[key] for key in TOKEN_KEYS},
            "elapsed_seconds": value["elapsed_seconds"],
        }

    return {
        "all_requests": display(totals),
        "successful_calls": physical["successful_calls"],
        "failed_calls": physical["failed_calls"],
        "by_model": {model: display(value) for model, value in models.items()},
        "observed_response_models": physical.get("observed_response_models"),
        "scope": "Physical attempts for this whole run, including Judge and failures",
    }


def _costs(loaded: dict[str, Any]) -> dict[str, Any]:
    case_ids = loaded["config"]["case_ids"]
    arm_costs = {}
    for arm in ARMS:
        rows = [loaded["results"][(cid, arm, 3)] for cid in case_ids]
        incremental = _usage_totals(rows)
        registered = loaded["report"]["by_budget"]["3"]["arms"][arm][
            "incremental_reader_usage"
        ]
        _require(
            _same_usage_totals(registered["totals"], incremental)
            and incremental["usage_complete_cases"] == registered["usage_complete_rows"],
            f"Registered incremental Reader usage differs: {arm}",
        )
        arm_costs[arm] = {
            "incremental_reader": incremental,
            "full_chain_reader": _full_chain(arm, loaded),
        }
    shared = loaded["report"]["shared_upstream_usage"]
    known_ids = [
        cid for cid in case_ids if loaded["upstream"][cid].get("usage_complete") is True
    ]
    known_id_set = set(known_ids)
    known_usage = [loaded["upstream"][cid] for cid in known_ids]
    known_totals = {key: sum(item[key] for item in known_usage) for key in USAGE_KEYS}
    complete_upstream = len(known_ids) == len(case_ids)
    _require(
        shared["n_expected_cases"] == len(case_ids)
        and shared["n_known_cases"] == len(known_ids)
        and shared.get("known_case_ids") == known_ids
        and shared.get("unknown_case_ids") == [
            cid for cid in case_ids if cid not in known_id_set
        ]
        and shared.get("complete_cost") is complete_upstream
        and _same_usage_totals(shared.get("known_subset_totals"), known_totals)
        and (
            _same_usage_totals(shared.get("totals"), known_totals)
            if complete_upstream else shared.get("totals") is None
        ),
        "Registered shared upstream usage differs from current results",
    )
    return {
        "arms": arm_costs,
        "shared_upstream_once": shared,
        "whole_run_physical": _physical_usage(loaded["run_dir"] / "physical_usage.json"),
        "reasoning_token_note": "Reasoning tokens are a subset of output tokens; do not add twice",
        "pricing_and_time_note": (
            "Only measured calls, tokens and summed request durations are reported; "
            "no currency charge or wall-clock runtime is inferred."
        ),
        "fixed_upstream_note": (
            "Every full-chain row allocates the same measured SC/PG upstream from this "
            "study. The SC row therefore includes PG work and is not the minimum cost "
            "of deploying SC alone."
        ),
        "full_chain_savings_scope": (
            "Compare full-chain savings percentages only between revision variants "
            "that share this fixed SC/PG upstream."
        ),
        "logical_physical_note": (
            "Arm rows are alternative logical allocations under the fixed upstream, "
            "including allocated shared stages; do not sum them as physical requests."
        ),
    }


def summarize(
    run_dir: Path,
    data: Path,
    protocol_path: Path,
    *,
    expected_cases: int = 1986,
    expected_groups: int = 10,
    require_all_categories: bool = True,
) -> dict[str, Any]:
    run_dir, data, protocol_path = run_dir.resolve(), data.resolve(), protocol_path.resolve()
    loaded = _load_completed(
        run_dir, data, protocol_path,
        expected_cases=expected_cases,
        expected_groups=expected_groups,
        require_all_categories=require_all_categories,
    )
    case_ids = list(loaded["config"]["case_ids"])
    for row in loaded["results"].values():
        _stages(row)
    components = _inspect_components(loaded)
    costs = _costs(loaded)
    registered_arms = loaded["report"]["by_budget"]["3"]["arms"]
    arm_table = {}
    for arm in ARMS:
        registered = registered_arms[arm]
        _require(
            registered.get("n_complete") == len(case_ids)
            and registered.get("n_expected") == len(case_ids),
            f"Registered arm summary is incomplete: {arm}",
        )
        metrics = {}
        for metric in METRICS:
            expected = _estimate_arm(case_ids, arm, metric, loaded)
            audited = registered["metrics"][metric]
            _require(
                audited.get("n_scored") == len(case_ids)
                and math.isclose(audited["value_percent"], expected, rel_tol=1e-9, abs_tol=1e-8),
                f"Registered arm metric differs from current scores: {arm}/{metric}",
            )
            metrics[metric] = audited["value_percent"]
        rows = [loaded["results"][(cid, arm, 3)] for cid in case_ids]
        accepted = sum(
            any(
                stage.get("status") == "accepted_direct" and stage.get("decision") == "EDIT"
                for stage in _stages(row).values()
            )
            for row in rows
        )
        abstentions = loaded["config"]["normalized_abstentions"]
        arm_table[arm] = {
            "n_cases": len(rows),
            "registered_metrics_percent": metrics,
            "mean_answer_words": sum(len(row["answer"].split()) for row in rows) / len(rows),
            "abstention_cases": sum(
                row["answer"].strip().casefold() in abstentions for row in rows
            ),
            "accepted_direct_edit_cases": accepted,
        }
    comparisons = {
        baseline: _paired(case_ids, baseline, loaded, cite_report=True)
        for baseline in ARMS if baseline != MAIN
    }
    subsets = {}
    for name, baseline in (
        ("ar_changed_candidate", "DIRECT_NO_AR"),
        ("ar_changed_route", "DIRECT_NO_AR"),
        ("main_route_false", "DIRECT_NO_ROUTE"),
        ("route_bypass_added_calls", "DIRECT_NO_ROUTE"),
        ("bounds_rejected_main_proposal", "DIRECT_NO_BOUNDS"),
    ):
        ids = components["case_ids"][name]
        subsets[name] = {
            "n_cases": len(ids),
            "case_ids": ids,
            "comparison": _paired(ids, baseline, loaded, cite_report=False),
            "scope": "Descriptive post-run mechanism subset; no new confidence interval",
        }
    category_breakdown = _categories(loaded)
    output = {
        "schema_version": 1,
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "study": STUDY,
        "descriptive_only": True,
        "source": {
            "run_dir": str(run_dir),
            "data_dir": str(data),
            "protocol_path": str(protocol_path),
            "run_identity_sha256": loaded["manifest"]["identity_sha256"],
            "summary_script_sha256": file_sha(Path(__file__)),
            **loaded["hashes"],
        },
        "identity": {
            "reader_model": loaded["config"]["identity"]["model"],
            "judge_model": loaded["config"]["identity"]["judge_model"],
            "freshness": loaded["config"]["identity"]["freshness"],
            "n_cases": len(case_ids),
            "n_groups": expected_groups,
            "arms": list(ARMS),
            "budget_calls": 3,
        },
        "definitions": {
            "f1": (
                "Equally weighted mean of within-conversation question word-set F1; "
                "empty references use the frozen benchmark's refusal rule"
            ),
            "judge": (
                "Question-average of the frozen binary Judge dimensions; an empty "
                "reference plus recognized refusal receives all three ones without "
                "a Judge model request"
            ),
            "judge_mean": "Per-question average of accuracy, relevance and completeness",
            "paired_delta_ci": (
                "Main minus baseline; full-run delta and 95% paired whole-group bootstrap "
                "interval copied from the hash-bound registered report"
            ),
            "case_win_tie_loss": (
                "Positive/zero/negative per-question metric difference; "
                "absolute tie tolerance 1e-12"
            ),
            "category_id_source": (
                "Bound targets.jsonl category IDs 1–5; numeric labels avoid the "
                "conflicting historical name mapping in agents_memory.locomo"
            ),
            "category_subsets": (
                "Categories 1–4 and category 5 are annotation-ID subsets, not an "
                "empty/nonempty-reference partition"
            ),
            "category_scores": (
                "F1 is group-macro within the subset; Judge scores are question means"
            ),
            "development_scope": "Previously exposed LoCoMo development data, not fresh validation",
            "source_coordinates": "Valid source IDs establish provenance, not semantic entailment",
            "usage": (
                "Per-arm additional Reader cost is logical. Full-chain rows add this "
                "study's fixed common SC/PG upstream once per case; SC therefore includes "
                "PG work and is not an independent SC deployment minimum. Whole-run "
                "physical requests include Judge and failures."
            ),
        },
        "registered_report": {
            "sha256": loaded["hashes"]["report_sha256"],
            "bootstrap": loaded["report"]["protocol"]["bootstrap"],
            "coverage": loaded["report"]["coverage"],
        },
        "all_arms": arm_table,
        "main_vs_all_arms": comparisons,
        "main_vs_components": {arm: comparisons[arm] for arm in COMPONENT_ABLATIONS},
        "category_breakdown": category_breakdown,
        "component_diagnostics": components,
        "mechanism_subsets": subsets,
        "costs": costs,
    }
    for name, path in loaded["paths"].items():
        _require(
            analysis._sha256_file(path) == loaded["hashes"][name],
            f"Source changed during post-run summary: {path}",
        )
    return output


def _number(value: int | float | None, digits: int = 2) -> str:
    if value is None:
        return "unknown"
    if type(value) is int:
        return f"{value:,}"
    return f"{value:,.{digits}f}"


def _delta_ci(item: dict[str, Any]) -> str:
    audited = item["registered_report"]
    delta = audited["delta_pp"]
    ci = audited["ci95_pp"]
    return (
        f"{delta:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]"
        if ci is not None else f"{delta:+.2f} [CI unavailable]"
    )


def _wtl(item: dict[str, Any]) -> str:
    return f"{item['win']}/{item['tie']}/{item['loss']}"


def render_markdown(summary: dict[str, Any]) -> str:
    identity = summary["identity"]
    lines = [
        "# Direct revision: complete LoCoMo ablation summary",
        "",
        f"Completed {identity['n_cases']:,} questions in {identity['n_groups']} conversations, "
        f"nine arms, additional Reader-call cap {identity['budget_calls']}. "
        f"Reader `{identity['reader_model']}`; Judge `{identity['judge_model']}`. "
        "The questions are previously exposed development data.",
        "",
        "Full-run paired deltas and 95% confidence intervals below are copied from the "
        "hash-bound registered report. F1 is conversation-macro; Judge dimensions and their "
        "mean are question averages, including the fixed empty-reference refusal shortcut "
        "where applicable. W/T/L is a separate per-question count. "
        "Mechanism subsets and category splits are descriptive.",
        "",
        "## All nine arms",
        "",
        "| Arm | F1 | Judge accuracy | Relevance | Completeness | Judge mean | "
        "Abstentions | Accepted direct edits | Mean words |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, item in summary["all_arms"].items():
        metrics = item["registered_metrics_percent"]
        lines.append(
            "| " + " | ".join([
                arm,
                *(_number(metrics[name]) for name in METRICS),
                _number(item["abstention_cases"]),
                _number(item["accepted_direct_edit_cases"]),
                _number(item["mean_answer_words"]),
            ]) + " |"
        )
    lines += [
        "",
        "Scores are percentages. Accepted direct edits passed syntax and source-coordinate "
        "checks; this count does not establish semantic correctness.",
        "",
        "## Main minus each comparator",
        "",
        "| Comparator | F1 Δ [95% CI] | Accuracy Δ [95% CI] | Relevance Δ [95% CI] | "
        "Completeness Δ [95% CI] | Judge mean Δ [95% CI] |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, item in summary["main_vs_all_arms"].items():
        lines.append(
            "| " + " | ".join([
                arm,
                *(_delta_ci(item["metrics"][metric]) for metric in METRICS),
            ]) + " |"
        )
    lines += [
        "",
        "## Main versus component deletions: case W/T/L",
        "",
        "| Deleted component | F1 | Accuracy | Relevance | Completeness | Judge mean | "
        "Different final answers |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, item in summary["main_vs_components"].items():
        lines.append(
            "| " + " | ".join([
                arm,
                *(_wtl(item["metrics"][metric]) for metric in METRICS),
                _number(item["answer_changed_cases"]),
            ]) + " |"
        )
    diagnostics = summary["component_diagnostics"]
    counts = diagnostics["counts"]
    lines += [
        "",
        "## Actual component paths",
        "",
        f"AR changed the candidate on {_number(counts.get('ar_changed_candidate', 0))} cases "
        f"and changed the subsequent route on {_number(counts.get('ar_changed_route', 0))}. "
        f"The main route suppressed EDIT on {_number(counts.get('main_route_false', 0))}; "
        f"bypassing it added Reader calls on {_number(counts.get('route_bypass_added_calls', 0))}. "
        f"The bounded EDIT recorded a final word-limit rejection on "
        f"{_number(counts.get('bounds_rejected_main_proposal', 0))} cases.",
        "",
        f"Exact EDIT stages shared: main/no-AR on "
        f"{_number(counts.get('exact_main_no_ar_edit', 0))} unchanged-candidate cases; "
        f"main/no-route on {_number(counts.get('exact_main_no_route_edit', 0))} "
        "already-routed cases. The AR stage is exactly shared by main, no-route and "
        "no-bounds on every case. Distinct bounded/unbounded EDIT rules never share a stage.",
        "",
        "| Descriptive subset (main minus deletion) | Cases | F1 W/T/L | Judge mean W/T/L | "
        "F1 Δ (pp) | Judge mean Δ (pp) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, subset in summary["mechanism_subsets"].items():
        pair = subset["comparison"]
        lines.append(
            "| " + " | ".join([
                f"{name} vs {pair['baseline']}",
                _number(subset["n_cases"]),
                _wtl(pair["metrics"]["f1"]),
                _wtl(pair["metrics"]["judge_mean"]),
                _number(pair["metrics"]["f1"]["registered_weighting_delta_pp"]),
                _number(pair["metrics"]["judge_mean"]["registered_weighting_delta_pp"]),
            ]) + " |"
        )
    lines += [
        "",
        "Subset deltas have no new confidence intervals. F1 subset deltas use equal weights "
        "over the conversation groups represented in that subset.",
        "",
        "## LoCoMo categories",
        "",
        "Source category IDs are shown numerically because the repository's historical "
        "name mapping conflicts with the upstream LoCoMo evaluator. Categories 1–4 and "
        "category 5 are annotation subsets, not a partition by empty versus nonempty "
        "reference. These subsets are descriptive and were not used to select the method. "
        "On empty references, the frozen F1 and Judge scoring rules reward a recognized "
        "refusal.",
        "",
    ]
    categories = summary["category_breakdown"]
    names = [name for name in ("1", "2", "3", "4", "5", "answerable_1_4") if name in categories]
    lines += [
        "| Category subset | Cases | Empty references | Nonempty references | Conversations |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in names:
        item = categories[name]
        lines.append(
            "| " + " | ".join([
                item["name"],
                _number(item["n_cases"]),
                _number(item["n_empty_references"]),
                _number(item["n_nonempty_references"]),
                _number(item["n_groups"]),
            ]) + " |"
        )
    lines.append("")
    header = [f"{categories[name]['name']} (n={categories[name]['n_cases']})" for name in names]
    for metric, label in (("f1", "F1"), ("judge_mean", "Judge mean")):
        lines += [
            f"### {label} by category (percent)",
            "",
            "| Arm | " + " | ".join(header) + " |",
            "|---|" + "---:|" * len(header),
        ]
        for arm in ARMS:
            lines.append(
                "| " + " | ".join([
                    arm,
                    *(
                        _number(categories[name]["arm_metrics_percent"][arm][metric])
                        for name in names
                    ),
                ]) + " |"
            )
        lines.append("")
    if "answerable_1_4" in categories and "adversarial_5" in categories:
        answerable = categories["answerable_1_4"]
        adversarial = categories["adversarial_5"]
        lines += [
            "### Categories 1–4 versus category 5",
            "",
            "| Arm | Categories 1–4 F1 | Category 5 F1 | Categories 1–4 Judge mean | "
            "Category 5 Judge mean |",
            "|---|---:|---:|---:|---:|",
        ]
        for arm in ARMS:
            lines.append(
                "| " + " | ".join([
                    arm,
                    _number(answerable["arm_metrics_percent"][arm]["f1"]),
                    _number(adversarial["arm_metrics_percent"][arm]["f1"]),
                    _number(answerable["arm_metrics_percent"][arm]["judge_mean"]),
                    _number(adversarial["arm_metrics_percent"][arm]["judge_mean"]),
                ]) + " |"
            )
        lines.append("")
        if "nonempty_reference" in categories and "empty_reference" in categories:
            nonempty = categories["nonempty_reference"]
            empty = categories["empty_reference"]
            lines += [
                "### Main minus comparators by category and reference state",
                "",
                "Descriptive percentage-point differences use each subset's own F1 "
                "group-macro or Judge question-average denominator. They are not "
                "components of the full-run delta and have no new confidence interval. "
                f"Category 5 contains {_number(adversarial['n_empty_references'])} "
                f"empty and {_number(adversarial['n_nonempty_references'])} nonempty "
                "references. The empty-reference column isolates cases where the "
                "benchmark's refusal shortcut can apply.",
                "",
                "| Comparator | Categories 1–4 F1 Δ | Category 5 F1 Δ | "
                "Nonempty-reference F1 Δ | Empty-reference F1 Δ | "
                "Categories 1–4 Judge mean Δ | Category 5 Judge mean Δ |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
            for arm in ARMS:
                if arm == MAIN:
                    continue
                lines.append(
                    "| " + " | ".join([
                        arm,
                        _number(answerable["main_vs_all_arms"][arm]["f1"]),
                        _number(adversarial["main_vs_all_arms"][arm]["f1"]),
                        _number(nonempty["main_vs_all_arms"][arm]["f1"]),
                        _number(empty["main_vs_all_arms"][arm]["f1"]),
                        _number(answerable["main_vs_all_arms"][arm]["judge_mean"]),
                        _number(adversarial["main_vs_all_arms"][arm]["judge_mean"]),
                    ]) + " |"
                )
            lines.append("")
    costs = summary["costs"]
    upstream = costs["shared_upstream_once"]
    upstream_totals = upstream.get("totals") or {}
    lines += [
        "## Measured Reader work",
        "",
        "Each arm's incremental cost is a logical allocation of shared stages. Every "
        "full-chain row adds this study's fixed common SC/PG upstream once per case. "
        "The SC row therefore includes PG work and is not the minimum cost of deploying "
        "SC alone. Compare full-chain savings percentages only among revision variants "
        "sharing this upstream. Do not sum arm rows as physical requests. Token totals "
        "are unknown if any usage record is missing; reasoning tokens are already within "
        "output tokens. These measurements are not a currency charge or wall-clock time.",
        "",
        f"Shared upstream: {_number(upstream['n_known_cases'])} / "
        f"{_number(upstream['n_expected_cases'])} cases with complete usage; "
        f"{_number(upstream_totals.get('calls'))} calls, "
        f"{_number(upstream_totals.get('input_tokens'))} input / "
        f"{_number(upstream_totals.get('output_tokens'))} output / "
        f"{_number(upstream_totals.get('reasoning_tokens'))} reasoning tokens.",
        "",
        "| Arm | Incremental calls | Incremental input/output/reasoning | "
        "Full-chain calls | Full-chain input/output/reasoning |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm, item in costs["arms"].items():
        inc, full = item["incremental_reader"], item["full_chain_reader"]
        lines.append(
            "| " + " | ".join([
                arm,
                _number(inc["calls"]),
                "/".join(_number(inc[key], 0) for key in TOKEN_KEYS),
                _number(full["calls"]),
                "/".join(_number(full[key], 0) for key in TOKEN_KEYS),
            ]) + " |"
        )
    physical = costs["whole_run_physical"]
    total = physical["all_requests"]
    lines += [
        "",
        f"Whole-run physical attempts, including Judge and failures: "
        f"{_number(total['calls'])} ({_number(physical['successful_calls'])} successful, "
        f"{_number(physical['failed_calls'])} failed).",
        "",
        "| Requested model | Physical calls | Input/output/reasoning tokens | Usage complete |",
        "|---|---:|---:|---:|",
    ]
    for model, item in physical["by_model"].items():
        lines.append(
            "| " + " | ".join([
                model,
                _number(item["calls"]),
                "/".join(_number(item[key], 0) for key in TOKEN_KEYS),
                "yes" if item["usage_complete"] else "no (partial token sums in JSON)",
            ]) + " |"
        )
    lines += [
        "",
        "## Artifact bindings",
        "",
        f"Run identity `{summary['source']['run_identity_sha256']}`; registered report "
        f"`{summary['source']['report_sha256']}`. JSON records source hashes, full paired "
        "metrics, category scores, component case IDs and measured usage.",
        "",
    ]
    return "\n".join(lines)


def _synthetic_fixture(root: Path) -> tuple[Path, Path, Path]:
    """Build a tiny complete, hash-bound run to exercise the offline contracts."""
    data, run = root / "data", root / "run"
    data.mkdir()
    run.mkdir()
    protocol_path = ROOT / "experiments/evimem_direct_ablation_sol_v1.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    cases = {
        "c1": {"group": "g1", "category": 1, "pg": "Alpha", "sc": "Alpha",
               "ar": "Alpha", "route": True, "no_ar_route": True},
        "c2": {"group": "g1", "category": 5, "pg": "None", "sc": "No",
               "ar": "No", "route": False, "no_ar_route": True},
        "c3": {"group": "g2", "category": 2, "pg": "Alpha", "sc": "Alpha",
               "ar": "Alpha", "route": False, "no_ar_route": False},
        "c4": {"group": "g2", "category": 4, "pg": "Beta", "sc": "Gamma",
               "ar": "Gamma", "route": True, "no_ar_route": True},
    }

    def jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        path.write_text("".join(canonical(row) + "\n" for row in rows), encoding="utf-8")

    input_rows = [{
        "case_id": cid, "group_id": info["group"], "question": f"Question {cid}?",
        "conversation": {"session_1": [{"speaker": "A", "text": f"Evidence {cid}"}]},
        "upstream": {},
    } for cid, info in cases.items()]
    target_rows = [{
        "case_id": cid, "category": info["category"],
        "reference": "" if info["category"] == 5 else f"Gold {cid}", "native_id": cid,
    } for cid, info in cases.items()]
    jsonl(data / "inputs.jsonl", input_rows)
    jsonl(data / "targets.jsonl", target_rows)
    data_manifest = {
        "mode": "raw-locomo", "freshness": "development", "freshness_gate_passed": False,
        "frozen_upstream": None, "input_count": len(cases),
        "protocol_sha256": file_sha(protocol_path),
        "inputs_sha256": file_sha(data / "inputs.jsonl"),
        "targets_sha256": file_sha(data / "targets.jsonl"),
    }
    (data / "manifest.json").write_text(
        json.dumps(data_manifest, indent=2) + "\n", encoding="utf-8"
    )
    identity = {
        "dataset_hash": content_hash(data_manifest),
        "inputs_sha256": data_manifest["inputs_sha256"],
        "targets_sha256": data_manifest["targets_sha256"],
        "protocol_sha256": data_manifest["protocol_sha256"],
        "protocol": protocol,
        "case_ids": list(cases),
        "arms": list(ARMS),
        "budgets": [3],
        "model": protocol["reader_model"],
        "judge_model": protocol["locomo_judge_model"],
        "metric_names": list(METRICS[:-1]),
        "abstention_answers": protocol["abstention_answers"],
        "freshness": "development",
        "partial_case_selection": False,
        "code_sha256": {
            "src/agents_memory/evimem_direct_ablation.py": file_sha(
                ROOT / "src/agents_memory/evimem_direct_ablation.py"
            )
        },
    }
    run_sha = content_hash(identity)
    stage_cache: dict[tuple[str, str], dict[str, Any]] = {}

    def stage(
        cid: str, component: str, candidate: str, answer: str, *, execution: str | None,
        bounds: bool | None, calls: int, status: str, decision: str,
        errors: list[str] | None = None,
    ) -> dict[str, Any]:
        name = (
            "DIRECT/AR" if component == "AR" else
            "DIRECT/EDIT/" + content_hash([cid, candidate, execution, bounds])
        )
        key = (cid, name)
        if key in stage_cache:
            _require(stage_cache[key]["answer"] == answer, "Synthetic shared stage differs")
            return stage_cache[key]
        rule_hash = content_hash([component, bounds])
        stage_input = {
            "stage": name, "component": component,
            "candidate_sha256": content_hash(candidate), "rules_sha256": rule_hash,
            "execution": execution, "enforce_edit_addition_limits": bounds,
        }
        records = [{
            "stage": f"{name}/call_{index}",
            "requested_model": protocol["reader_model"],
            "requested_max_output_tokens": protocol["max_output_tokens"],
            "usage": {
                "prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13,
                "completion_tokens_details": {"reasoning_tokens": 1},
            },
        } for index in range(1, calls + 1)]
        diagnostic = {
            "status": status, "decision": decision, "component": component,
            "stage_call_cap": 1 if component == "AR" else 2,
            "candidate_sha256": content_hash(candidate), "rules_sha256": rule_hash,
            "input_identity_sha256": content_hash(stage_input),
            "logical_calls": calls, "request_records": records,
            "usage": {
                "prompt_tokens": 10 * calls, "completion_tokens": 3 * calls,
                "total_tokens": 13 * calls, "reasoning_tokens": calls,
                "calls_with_usage": calls, "calls_without_usage": 0,
            },
        }
        if component == "EDIT":
            diagnostic.update(
                execution=execution, enforce_edit_addition_limits=bounds,
                proposal_validation={"errors": errors or []},
            )
        value = {"answer": answer, "stages": [name], "diagnostics": diagnostic}
        saved_identity = {"run_sha256": run_sha, "case_id": cid,
                          "stage": name, "input": stage_input}
        saved = {
            "identity": saved_identity, "identity_sha256": content_hash(saved_identity),
            "value": value, "value_sha256": content_hash(value),
        }
        directory = run / "stages_budget_3"
        directory.mkdir(exist_ok=True)
        (directory / (content_hash([cid, name]) + ".json")).write_text(
            json.dumps(saved), encoding="utf-8"
        )
        stage_cache[key] = value
        return value

    edit_outcomes = {
        ("c1", "Alpha", "review", True): ("Alpha plus", 1, "accepted_direct", []),
        ("c1", "Alpha", "review", False): ("Alpha plus", 1, "accepted_direct", []),
        ("c2", "No", "unrouted", True): ("No", 0, "unrouted", []),
        ("c2", "No", "review", True): ("No", 0, "protected", []),
        ("c2", "None", "review", True): ("None plus", 1, "accepted_direct", []),
        ("c2", "No", "unrouted", False): ("No", 0, "unrouted", []),
        ("c3", "Alpha", "unrouted", True): ("Alpha", 0, "unrouted", []),
        ("c3", "Alpha", "review", True): ("Alpha plus", 1, "accepted_direct", []),
        ("c3", "Alpha", "unrouted", False): ("Alpha", 0, "unrouted", []),
        ("c4", "Gamma", "review", True): (
            "Gamma", 1, "invalid_proposal", ["repair_only_the_missing_phrase_at_most_3_new_words"]
        ),
        ("c4", "Beta", "review", True): ("Beta plus", 1, "accepted_direct", []),
        ("c4", "Gamma", "review", False): ("Gamma plus details", 1, "accepted_direct", []),
    }
    results = []
    scores = []
    for cid, info in cases.items():
        for arm in ARMS:
            stages = []
            route = None
            if arm in COMPONENTS:
                enable_ar, apply_route, bounds = COMPONENTS[arm]
                candidate = info["pg"]
                if enable_ar:
                    ar = stage(
                        cid, "AR", candidate, info["ar"], execution=None, bounds=None,
                        calls=1, status="accepted" if info["ar"] != candidate else "kept",
                        decision="RESTORE" if info["ar"] != candidate else "KEEP",
                    )
                    stages.append(ar)
                    candidate = ar["answer"]
                route = info["route"] if enable_ar else info["no_ar_route"]
                execution = "review" if not apply_route or route else "unrouted"
                answer, n_calls, status, errors = edit_outcomes[(cid, candidate, execution, bounds)]
                edit = stage(
                    cid, "EDIT", candidate, answer, execution=execution, bounds=bounds,
                    calls=n_calls, status=status,
                    decision="EDIT" if status == "accepted_direct" else "KEEP",
                    errors=errors,
                )
                stages.append(edit)
            else:
                answer = (
                    info["sc"] if arm == "SC" else info["pg"] if arm == "PG"
                    else "Legacy answer"
                )
            calls = sum(value["diagnostics"]["logical_calls"] for value in stages)
            prompt = sum(value["diagnostics"]["usage"]["prompt_tokens"] for value in stages)
            completion = sum(
                value["diagnostics"]["usage"]["completion_tokens"] for value in stages
            )
            diag = {
                "status": "complete", "logical_calls": calls,
                "stage_diagnostics": {
                    value["stages"][0]: value["diagnostics"] for value in stages
                },
            }
            if arm in COMPONENTS:
                enable_ar, apply_route, bounds = COMPONENTS[arm]
                diag.update({
                    "ablation": {
                        "enable_ar": enable_ar, "apply_route": apply_route,
                        "enforce_edit_addition_limits": bounds,
                    },
                    "call_slots": {"AR": 1, "EDIT": 2},
                    "max_calls_per_arm": 3,
                    "original_edit_route": route,
                })
            row = {
                "case_id": cid, "group_id": info["group"], "arm": arm,
                "budget_calls": 3, "answer": answer, "answer_sha256": content_hash(answer),
                "status": "ok", "stages": [value["stages"][0] for value in stages],
                "diagnostics": diag,
                "reader_usage": {
                    "calls": calls, "input_tokens": prompt, "output_tokens": completion,
                    "reasoning_tokens": calls, "elapsed_seconds": calls / 10,
                    "usage_complete": True,
                },
                "upstream_usage": {
                    "calls": 2, "input_tokens": 20, "output_tokens": 4,
                    "reasoning_tokens": 1, "elapsed_seconds": 0.2,
                    "usage_complete": True,
                },
            }
            results.append(row)
            answers = {
                "Alpha plus": .8, "Alpha": .5, "None": .2, "No": .9,
                "None plus": .4, "Beta": .3, "Gamma": .6, "Beta plus": .4,
                "Gamma plus details": .9, "Legacy answer": .3,
            }
            value = answers[answer]
            scores.append({
                "case_id": cid, "arm": arm, "budget_calls": 3, "status": "ok",
                "answer_sha256": content_hash(answer),
                "reference_abstains": info["category"] == 5,
                "metrics": {metric: value for metric in METRICS[:-1]},
            })
    jsonl(run / "results.jsonl", results)
    jsonl(run / "scores.jsonl", scores)
    reader_calls = sum(value["diagnostics"]["logical_calls"] for value in stage_cache.values()) + 8
    physical = {
        "calls": reader_calls + len(scores),
        "input_tokens": reader_calls * 10 + len(scores) * 5,
        "output_tokens": reader_calls * 3 + len(scores),
        "reasoning_tokens": reader_calls,
        "elapsed_seconds": float(reader_calls + len(scores)) / 10,
        "usage_complete": True,
        "successful_calls": reader_calls + len(scores), "failed_calls": 0,
        "by_model": {
            protocol["reader_model"]: {
                "calls": reader_calls, "input_tokens": reader_calls * 10,
                "output_tokens": reader_calls * 3, "reasoning_tokens": reader_calls,
                "elapsed_seconds": reader_calls / 10, "usage_complete": True,
            },
            protocol["locomo_judge_model"]: {
                "calls": len(scores), "input_tokens": len(scores) * 5,
                "output_tokens": len(scores), "reasoning_tokens": 0,
                "elapsed_seconds": len(scores) / 10, "usage_complete": True,
            },
        },
    }
    (run / "physical_usage.json").write_text(json.dumps(physical), encoding="utf-8")
    run_manifest = {
        "identity": identity, "identity_sha256": run_sha, "status": "judged",
        "results_sha256": file_sha(run / "results.jsonl"),
        "scores_sha256": file_sha(run / "scores.jsonl"),
    }
    (run / "manifest.json").write_text(json.dumps(run_manifest), encoding="utf-8")
    report = analysis.analyze_run(run, bootstrap_draws=50, seed=7)
    _require(report["status"] == "complete", "Synthetic registered report is incomplete")
    (run / "report.json").write_text(json.dumps(report), encoding="utf-8")
    return run, data, protocol_path


def self_check() -> dict[str, Any]:
    with TemporaryDirectory(prefix="evimem-direct-summary-selfcheck-") as temporary:
        run, data, protocol = _synthetic_fixture(Path(temporary))
        summary = summarize(
            run, data, protocol, expected_cases=4, expected_groups=2,
            require_all_categories=False,
        )
        counts = summary["component_diagnostics"]["counts"]
        expected = {
            "ar_changed_candidate": 2,
            "ar_changed_route": 1,
            "main_route_false": 2,
            "route_bypass_added_calls": 1,
            "bounds_rejected_main_proposal": 1,
            "exact_main_no_ar_edit": 2,
            "exact_main_no_route_edit": 2,
        }
        _require(all(counts.get(key) == value for key, value in expected.items()),
                 f"Synthetic component counts differ: {counts}")
        _require(summary["category_breakdown"]["1"]["name"] == "Category 1",
                 "Category ID labels changed")
        _require(
            summary["main_vs_components"]["DIRECT_NO_AR"]["metrics"]["f1"]["win"] > 0,
            "Synthetic per-case wins were not retained",
        )
        _require("Main minus each comparator" in render_markdown(summary),
                 "Markdown omitted paired comparisons")
        report_path = run / "report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["source"]["scores_sha256"] = "0" * 64
        report_path.write_text(json.dumps(report), encoding="utf-8")
        try:
            summarize(run, data, protocol, expected_cases=4, expected_groups=2,
                      require_all_categories=False)
        except ValueError as exc:
            _require("report does not bind" in str(exc), "Stale-report rejection changed")
        else:
            raise AssertionError("Stale registered report was accepted")
    return {"status": "self_check_passed", "synthetic_cases": 4, "synthetic_arms": 9}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Completed run/evaluation directory")
    parser.add_argument("--data", type=Path, help="Bound complete data bundle directory")
    parser.add_argument(
        "--protocol", type=Path,
        default=ROOT / "experiments/evimem_direct_ablation_sol_v1.json",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="New artifacts directory; never overwritten"
    )
    parser.add_argument(
        "--self-check", action="store_true", help="Run a synthetic offline contract check"
    )
    args = parser.parse_args(argv)
    if args.self_check:
        try:
            print(json.dumps(self_check()))
            return 0
        except (OSError, ValueError, AssertionError) as exc:
            parser.error(str(exc))
    if args.run is None or args.data is None or args.output_dir is None:
        parser.error("--run, --data and --output-dir are required")
    output = args.output_dir.resolve()
    run_dir, data_dir = args.run.resolve(), args.data.resolve()
    if output.is_relative_to(run_dir) or output.is_relative_to(data_dir):
        parser.error("Summary output must not be inside the run or data bundle")
    if output.exists():
        parser.error(f"Output directory already exists; choose a new path: {output}")
    try:
        summary = summarize(args.run, args.data, args.protocol)
        artifacts = {
            "summary.json": (
                json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            ),
            "SUMMARY.md": render_markdown(summary),
        }
        output.mkdir(parents=True, exist_ok=False)
        for name, contents in artifacts.items():
            with (output / name).open("x", encoding="utf-8") as stream:
                stream.write(contents)
                stream.flush()
                os.fsync(stream.fileno())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "status": "complete", "n_cases": summary["identity"]["n_cases"],
        "output_dir": str(output), "report_sha256": summary["source"]["report_sha256"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
