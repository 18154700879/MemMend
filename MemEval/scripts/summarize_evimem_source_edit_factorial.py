#!/usr/bin/env python3
"""Read-only, independent statistics and integrity audit for the source/edit factorial.

The existing analyzer validates cells; independent group-frequency calculations
recompute its statistics and intervals. New contrasts use 50,000 paired whole
conversation draws and seed 20261111. Outputs must be outside the frozen campaign.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import audit_evimem_coverage_run as common
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agents_memory import evimem_validation_analysis as analysis  # noqa: E402

STUDY = "source_edit_factorial_v1"
ARMS = ("SC", "PG", "SOURCE_PATCH", "NO_SOURCE_PATCH", "SOURCE_REWRITE", "NO_SOURCE_REWRITE")
CELLS = ARMS[2:]
FACTORS = dict(
    zip(CELLS, ((True, True), (False, True), (True, False), (False, False)), strict=True)
)
METRICS = common.METRICS
SEED, DRAWS = 20261111, 50000
RECOVERY_STUDY = "evimem_reader_schema_recovery_v1"
RECOVERY_POLICY = ROOT / "experiments/evimem_reader_schema_recovery_amendment_20261111.json"
RECOVERY_POLICY_SHA = "e6888c5de3b093802a0c95593bcdb0dc6c47dbbaaaa4ed5f2ecb1106166281ea"
WORKERS_STUDY = "evimem_operational_workers_override_v1"
WORKERS_POLICY = ROOT / "experiments/evimem_workers_override_amendment_20261111.json"
WORKERS_POLICY_SHA = "e2eb8bf9e53f1ff4b1c71c1e521a3ed44ec6cdd099c7e5e17dc47446eca60cc3"
INTERRUPTION_REGISTRY = {
    "8947028edda4aa4e078ebfb4253a7ea12bd9d6b71e6f984f2ec9beeba5264a33": {
        "path": ROOT / "artifacts/evimem_source_edit_disk_stop_20261111T085202/evidence.json",
        "sha256": "278092f04c87a74bc3108f7163de0c356776404bb05a45f81107c91ce1a45cbd",
    },
}
CONTRASTS = {
    "source_given_patch": {"SOURCE_PATCH": 1, "NO_SOURCE_PATCH": -1},
    "source_given_rewrite": {"SOURCE_REWRITE": 1, "NO_SOURCE_REWRITE": -1},
    "locality_given_source": {"SOURCE_PATCH": 1, "SOURCE_REWRITE": -1},
    "locality_without_source": {"NO_SOURCE_PATCH": 1, "NO_SOURCE_REWRITE": -1},
    "source_marginal": dict(zip(CELLS, (0.5, -0.5, 0.5, -0.5), strict=True)),
    "locality_marginal": dict(zip(CELLS, (0.5, 0.5, -0.5, -0.5), strict=True)),
    "interaction": dict(zip(CELLS, (1, -1, -1, 1), strict=True)),
}


def sign_counts(values):
    return {
        "positive": sum(value > 1e-12 for value in values),
        "zero": sum(abs(value) <= 1e-12 for value in values),
        "negative": sum(value < -1e-12 for value in values),
    }


def effect(groups, scores, cases, coefficients, *, draws=DRAWS, seed=SEED):
    """Compute every contrast on the same cases and shared conversation resamples."""
    selected_groups = [groups[cid] for cid in cases]
    metrics = {}
    for metric in METRICS:
        values = [
            math.fsum(
                weight * common.score_value(scores[(cid, arm, 3)], metric)
                for arm, weight in coefficients.items()
            )
            for cid in cases
        ]
        metrics[metric] = {
            "delta_pp": common.estimate(selected_groups, values, metric) if cases else None,
            "ci95_pp": common.weighted_bootstrap(selected_groups, values, metric, draws, seed)
            if cases
            else None,
            "question_contrast_sign_counts": sign_counts(values),
        }
    return {
        "coefficients": coefficients,
        "n_cases": len(cases),
        "n_groups": len(set(selected_groups)),
        "metrics": metrics,
    }


def arm_scores(groups, scores, cases):
    return {
        arm: {
            metric: common.estimate(
                [groups[cid] for cid in cases],
                [common.score_value(scores[(cid, arm, 3)], metric) for cid in cases],
                metric,
            )
            if cases
            else None
            for metric in METRICS
        }
        for arm in ARMS
    }


def safe_usage(records):
    """Keep observed sums separate; an unknown token count is never a measured zero."""
    totals = common.summarize_usage(records)
    known = totals["usage_complete"]
    latency_known = all(row.get("physical_latency_available", True) for row in records)
    return {
        "calls": totals["calls"],
        "usage_complete": known,
        **{key: totals[key] if known else None for key in common.COUNTS},
        "elapsed_seconds": totals["elapsed_seconds"] if latency_known else None,
        "observed_partial_token_sums": {key: totals[key] for key in common.COUNTS},
        "requests_without_complete_usage": sum(
            not row["usage"]["usage_complete"] for row in records
        ),
        "requests_without_physical_latency": sum(
            not row.get("physical_latency_available", True) for row in records
        ),
    }


def account_for_interruption(observed, interruption):
    """Keep observed work exact while refusing to turn missing attempts into zero."""
    if not interruption["unrecorded_attempt_exposure"]:
        return observed
    lower, upper = interruption["unrecorded_call_bound"]
    return {
        **observed,
        "calls": None,
        "usage_complete": False,
        **{key: None for key in common.COUNTS},
        "elapsed_seconds": None,
        "observed_usage": observed,
        "observed_calls": observed["calls"],
        "observed_usage_complete": observed["usage_complete"],
        "observed_token_lower_bounds": observed["observed_partial_token_sums"],
        "call_count_bound": [observed["calls"] + lower, observed["calls"] + upper],
        "unrecorded_call_bound": [lower, upper],
        "unrecorded_attempt_exposure": True,
        "token_upper_bounds": None,
        "accounting_status": "observed_lower_bound_with_unrecorded_exposure",
        "attribution": (
            "Interrupted requests have unknown stages/arms. Each affected arm or attempt subset "
            "gets the conservative global bound; these bounds are shared, not additive."
        ),
    }


def audit_interruption_evidence(directory, config, run_sha, physical, audit):
    """Bind the declared SIGTERM snapshot and preserve every pre-stop physical record."""
    entry = INTERRUPTION_REGISTRY.get(run_sha)
    if entry is None:
        return {"status": "not_recorded", "unrecorded_attempt_exposure": False,
                "unrecorded_call_bound": [0, 0]}
    evidence_path = Path(entry["path"]).resolve()
    files = {}

    def require(condition, label, detail=None):
        if not audit.check(condition, "interruption_" + label, detail):
            raise ValueError("Interruption evidence integrity failure: " + label)

    def bind(path, expected=None):
        path = path.resolve()
        require(path.is_file(), "file_exists", str(path))
        actual = common.file_digest(path)
        if expected is not None:
            require(actual == expected, "file_hash", str(path))
        files[str(path)] = actual
        return actual

    bind(evidence_path, entry["sha256"])
    evidence = common.read(evidence_path)
    root = evidence_path.parent
    require(evidence["schema_version"] == 1
            and evidence["study"] == "source_edit_disk_interruption_evidence_v1"
            and Path(evidence["campaign"]).resolve() == directory.resolve(), "identity")
    require(evidence["stop_reason"] == "insufficient_disk_space"
            and evidence["child_returncode"] == -15
            and evidence["unrecorded_physical_calls"] is None
            and evidence["complete_physical_token_total"] is None, "unknown_sigterm_accounting")
    require(set(evidence["fixed_files"]) == {
        "status.json", "campaign.json", "evaluation/manifest.json"
    }, "snapshot_set")
    snapshots = {}
    for name, binding in evidence["fixed_files"].items():
        path = (root / binding["snapshot"]).resolve()
        require(path.is_relative_to(root), "snapshot_path")
        bind(path, binding["sha256"])
        snapshots[name] = common.read(path)
    old_config, status = snapshots["campaign.json"], snapshots["status.json"]
    manifest = snapshots["evaluation/manifest.json"]
    require(manifest["identity_sha256"] == run_sha == common.digest(manifest["identity"]),
            "frozen_run_identity")
    require(len(old_config["jobs"]) == 1 and old_config["jobs"][0]["name"] == "evaluation"
            and old_config["jobs"][0]["workers"] == 4
            and old_config["jobs"][0]["rpm"] == 100, "pre_stop_workers")
    normalized = json.loads(json.dumps(config))
    normalized["jobs"][0]["workers"] = 4
    require(normalized == old_config, "campaign_preserved_except_validated_workers")
    job = status["jobs"]["evaluation"]
    require(status["status"] == job["status"] == "failed" and job["stage"] == "run"
            and job["circuit_breaker"] == evidence["stop_reason"]
            and job["returncode"] == -15
            and job["updated_at"] == evidence["stop_time"], "supervisor_stop")
    stop_time, finished, captured = [datetime.fromisoformat(value) for value in (
        evidence["stop_time"], status["finished_at"], evidence["created_at"]
    )]
    require(all(value.utcoffset() is not None for value in (stop_time, finished, captured))
            and stop_time <= finished <= captured, "snapshot_chronology")
    require(evidence["unrecorded_call_bound"] == [0, old_config["jobs"][0]["workers"]],
            "worker_count_exposure_bound")
    inventory_path = root / "physical_inventory.json"
    bind(inventory_path, evidence["physical_inventory_sha256"])
    inventory = common.read(inventory_path)
    require(len(inventory) == evidence["recorded_physical_attempts"], "inventory_count")
    current = {row["attempt_id"]: row for row in physical}
    require(len(current) == len(physical), "unique_current_attempts")
    seen, paths = set(), set()
    physical_root = (directory / "evaluation/physical_traces").resolve()
    for item in inventory:
        pid = item["attempt_id"]
        path = (directory / item["path"]).resolve()
        require(pid not in seen and path not in paths and pid in current
                and path.is_relative_to(physical_root), "inventory_member", pid)
        require(path == physical_root / common.digest(item["case_id"]) / common.digest(
            item["stage"]
        ) / f"{pid}.json", "canonical_physical_path", pid)
        bind(path, item["sha256"])
        record = common.read(path)
        checksum = record.pop("record_sha256")
        require(checksum == common.digest(record) and record == current[pid],
                "original_physical_content", pid)
        require(record["identity_sha256"] == run_sha
                and record["metadata"]["case_id"] == item["case_id"]
                and record["metadata"]["stage"] == item["stage"]
                and record["recorded_at"] == item["recorded_at"]
                and record["status"] == item["status"], "inventory_record_binding", pid)
        require(datetime.fromisoformat(record["recorded_at"]) <= stop_time,
                "physical_precedes_stop", pid)
        seen.add(pid)
        paths.add(path)
    require({pid for pid, row in current.items()
             if datetime.fromisoformat(row["recorded_at"]) <= captured} == seen,
            "all_pre_snapshot_records_retained")
    for path, expected in files.items():
        require(common.file_digest(path) == expected, "stable_evidence_files", path)
    return {
        "status": "verified", "unrecorded_attempt_exposure": True,
        "unrecorded_physical_calls": None, "unrecorded_call_bound": [0, 4],
        "complete_physical_token_total": None, "stop_time": evidence["stop_time"],
        "reader_model": manifest["identity"]["protocol"]["reader_model"],
        "preserved_pre_stop_attempts": len(seen), "stop_progress": job["progress"],
        "evidence_sha256": entry["sha256"], "file_sha256": files,
        "scope": (
            "The low-disk supervisor SIGTERM may have interrupted 0-4 Reader requests before "
            "durable accounting. Observed calls and token sums are lower bounds. Total physical "
            "calls/tokens remain unknown after resume; quality and logical algorithm costs "
            "retain their original definitions. Unknown stages make every arm conservatively "
            "exposed; the per-arm bounds cannot be added together."
        ),
    }


def check_usage(audit, declared, records, label, detail):
    actual = common.summarize_usage(records)
    for key in ("calls", *common.COUNTS, "elapsed_seconds"):
        audit.equal_number(declared.get(key), actual[key], label, f"{detail}/{key}")
    audit.check(
        declared.get("usage_complete") is actual["usage_complete"], label + "_known", detail
    )


def read_trace(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def load_traces(output, run_sha, cases, protocol, audit):
    physical, logical, requests, by_id = [], {}, {}, {}
    for kind in ("physical_traces", "logical_traces"):
        for path in sorted((output / kind).rglob("*.json")):
            row = common.read(path)
            checksum = row.pop("record_sha256", None)
            audit.check(checksum == common.digest(row), kind + "_hash", str(path))
            audit.check(row["identity_sha256"] == run_sha, kind + "_identity")
            md = row["metadata"]
            audit.check(md["case_id"] in cases, kind + "_case")
            if kind == "logical_traces":
                key = (md["case_id"], md["stage"])
                audit.check(key not in logical, "unique_logical_stage", str(key))
                logical[key] = row
                continue
            audit.check(row["attempt_id"] not in by_id, "unique_physical_attempt")
            by_id[row["attempt_id"]] = row
            physical.append(row)
            judge = md["stage"].startswith("JUDGE/")
            audit.check(
                row["model"] == protocol["locomo_judge_model" if judge else "reader_model"],
                "request_model",
            )
            audit.check(
                row["reasoning_effort"]
                == protocol["judge_reasoning_effort" if judge else "reasoning_effort"],
                "request_reasoning",
            )
            audit.check(
                row["max_output_tokens"]
                == protocol["judge_max_output_tokens" if judge else "max_output_tokens"],
                "request_output_cap",
            )
            if row["status"] == "complete":
                audit.check(
                    row.get("response_model")
                    == protocol["judge_response_model" if judge else "reader_response_model"],
                    "response_snapshot",
                )
    for key, row in logical.items():
        original = by_id.get(row.get("source_physical_attempt_id"))
        audit.check(
            original is not None and original["status"] == "complete", "logical_origin", str(key)
        )
        if original:
            audit.check(
                all(
                    row[field] == original[field]
                    for field in (
                        "request_sha256",
                        "response_sha256",
                        "cache_key_sha256",
                        "usage",
                        "elapsed_seconds",
                    )
                ),
                "logical_origin_content",
                str(key),
            )
    for path in sorted((output / "request_traces").glob("*.json.gz")):
        trace = read_trace(path)
        md = trace["metadata"]
        key = (md["case_id"], md["stage"])
        audit.check(key not in requests, "unique_cached_request", str(key))
        audit.check(
            trace["request_sha256"] == common.digest([run_sha, trace["request"]]),
            "request_content_hash",
            str(key),
        )
        audit.check(
            trace["cache_key_sha256"] == common.digest([trace["request_sha256"], md]),
            "request_cache_hash",
            str(key),
        )
        audit.check(
            trace["response_sha256"] == common.digest(trace["response"]),
            "response_content_hash",
            str(key),
        )
        audit.check(
            key in logical
            and all(
                trace[field] == logical[key][field]
                for field in (
                    "identity_sha256", "metadata", "request_sha256",
                    "cache_key_sha256", "response_sha256",
                )
            ),
            "request_logical_binding",
            str(key),
        )
        requests[key] = {
            "path": path,
            "request_sha256": trace["request_sha256"],
            "response_text": trace["response"]["choices"][0]["message"]["content"],
        }
    audit.check(set(requests) == set(logical), "all_logical_requests_cached")
    return physical, logical, requests


def attempted_pipeline_costs(physical, allocated):
    """Allocate every observed attempt to its arm, sharing only common upstream.

    Allocation uses exact (case, stage) identities already validated against each
    arm's logical request records. A repeated physical attempt is charged once
    even when several arms share its AR stage. Judge work and other arms' EDIT
    work are never assigned to that arm's standalone pipeline.
    """
    upstream = [row for row in physical if row["metadata"]["stage"].startswith("UPSTREAM_")]
    result = {}
    for arm, logical_rows in allocated.items():
        keys = {
            (row["metadata"]["case_id"], row["metadata"]["stage"])
            for row in logical_rows
        }
        selected = [
            row for row in physical
            if not row["metadata"]["stage"].startswith("JUDGE/")
            and (row["metadata"]["case_id"], row["metadata"]["stage"]) in keys
        ]
        by_attempt = {row["attempt_id"]: row for row in [*upstream, *selected]}
        result[arm] = safe_usage(list(by_attempt.values()))
    return result


def reader_schema_invalid_reason(response):
    """Independently apply the frozen strict JSON/RSR answer parser, without scoring."""
    text = response["choices"][0]["message"]["content"].strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].strip().lower() in {"```", "```json"}:
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return "malformed_json"
    if not isinstance(value, dict):
        return "json_not_object"
    answer = value.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return "json_answer_not_nonempty_string"
    answer = answer.strip()
    for prefix in ("Answer:", "A:", "answer:"):
        if answer.startswith(prefix):
            answer = answer[len(prefix):].strip()
    return None if answer else "empty_after_answer_prefix"


def audit_schema_recovery(directory, output, config, run_sha, physical, logical, requests, audit):
    """Validate immutable recovery archives/events while leaving the campaign untouched."""
    root = directory / "schema_recovery_v1"
    if not root.exists():
        return {"status": "not_used", "events": [], "schema_invalid_attempts": safe_usage([])}
    provenance, events, invalid_rows, extra_rows = {}, [], [], []

    def require(condition, label, detail=None):
        if not audit.check(condition, "schema_recovery_" + label, detail):
            raise ValueError("Schema recovery integrity failure: " + label)

    def bind(path):
        path = path.resolve()
        digest = common.file_digest(path)
        if str(path) in provenance:
            require(provenance[str(path)] == digest, "stable_file", str(path))
        provenance[str(path)] = digest
        return digest

    def record(path, *, recovery=True):
        bind(path)
        value = common.read(path)
        require(value["record_sha256"] == common.digest({
            key: item for key, item in value.items() if key != "record_sha256"
        }), "record_hash", str(path))
        require(value["schema_version"] == 1, "record_schema", str(path))
        if recovery:
            require(value["study"] == RECOVERY_STUDY, "record_study", str(path))
        return value

    require(bind(RECOVERY_POLICY) == RECOVERY_POLICY_SHA, "policy_hash")
    runtime, data = Path(config["runtime"]), Path(config["jobs"][0]["data"])
    expected_frozen = {
        str(path.resolve()): common.file_digest(path)
        for path in (
            runtime / "source_hashes.json", runtime / "protocol.json",
            data / "manifest.json", data / "inputs.jsonl",
        )
    }
    expected_frozen.update({
        str((runtime / name).resolve()): expected
        for name, expected in common.read(runtime / "source_hashes.json").items()
    })
    directories = sorted(path for path in root.iterdir() if path.is_dir())
    require(bool(directories), "nonempty_recovery_directory")
    for folder in directories:
        require(re.fullmatch(r"[0-9a-f]{64}", folder.name) is not None, "cache_directory")
        plan = record(folder / "plan.json")
        plan_sha = bind(folder / "plan.json")
        status = record(folder / "status.json")
        require(status["status"] == "recovered", "recovered_terminal_status")
        identity, key = plan["identity"], folder.name
        case_stage = (identity["case_id"], identity["stage"])
        require(plan["status"] == "declared", "declared_plan")
        require(plan["identity_sha256"] == common.digest(identity), "identity_hash")
        require(identity["run_identity_sha256"] == run_sha
                and identity["cache_key_sha256"] == key
                and identity["stage"] == "UPSTREAM_RSR/call_1", "identity_scope")
        require(plan["policy_sha256"] == RECOVERY_POLICY_SHA
                and plan["max_additional_physical_attempts"] == 3, "declared_limit_policy")
        require(plan["frozen_files_sha256"] == expected_frozen, "frozen_file_set")
        for name, expected in expected_frozen.items():
            require(bind(Path(name)) == expected, "frozen_file_hash", name)
        require(case_stage in logical and case_stage in requests, "active_request_exists")
        active_path = requests[case_stage]["path"]
        bind(active_path)
        active = read_trace(active_path)
        md, request = active["metadata"], active["request"]
        require(identity == {
            "run_identity_sha256": run_sha, "case_id": md["case_id"], "stage": md["stage"],
            "request_sha256": active["request_sha256"], "cache_key_sha256": key,
            "model": request["model"], "response_model": md["expected_response_model"],
            "reasoning_effort": request["reasoning_effort"],
            "max_output_tokens": request["max_completion_tokens"],
        }, "active_identity")
        current = {row["attempt_id"]: row for row in physical
                   if (row["metadata"]["case_id"], row["metadata"]["stage"]) == case_stage}
        require(bool(current), "physical_attempts_present")
        for pid, row in current.items():
            require(row["cache_key_sha256"] == key
                    and row["request_sha256"] == identity["request_sha256"]
                    and row["metadata"] == md, "identical_physical_request", pid)
            path = output / "physical_traces" / common.digest(md["case_id"]) / common.digest(
                md["stage"]
            ) / f"{pid}.json"
            saved = record(path, recovery=False)
            require({k: v for k, v in saved.items() if k != "record_sha256"} == row,
                    "physical_record_binding", pid)
        initial = plan["initial_physical_attempt_ids"]
        require(initial == sorted(set(initial)) and set(initial).issubset(current),
                "initial_attempt_set")
        initial_id = plan["initial_source_physical_attempt_id"]
        require(initial_id in initial and current[initial_id]["status"] == "complete"
                and current[initial_id]["response_sha256"] == plan["initial_response_sha256"],
                "initial_invalid_origin")
        archived = {}
        for archive in sorted((folder / "archives").iterdir()):
            require(archive.is_dir() and archive.name in current, "archive_directory")
            manifest = record(archive / "manifest.json")
            pid, origin = archive.name, current[archive.name]
            require(manifest["plan_sha256"] == plan_sha
                    and manifest["source_physical_attempt_id"] == pid
                    and manifest["classification"] == "schema_invalid_operational_attempt"
                    and manifest["transport_status"] == origin["status"] == "complete",
                    "archive_classification")
            for field in ("run_identity_sha256", "case_id", "stage", "request_sha256",
                          "cache_key_sha256"):
                require(manifest[field] == identity[field], "archive_identity", field)
            expected_paths = {
                "request": f"request_traces/{key}.json.gz",
                "logical": f"logical_traces/{common.digest(md['case_id'])}/"
                           f"{common.digest(md['stage'])}/{key}.json",
                "physical": f"physical_traces/{common.digest(md['case_id'])}/"
                            f"{common.digest(md['stage'])}/{pid}.json",
            }
            require(manifest["original_paths"] == expected_paths, "archive_original_paths")
            for filename in ("request.json.gz", "logical.json"):
                require(bind(archive / filename) == manifest["file_sha256"][filename],
                        "archive_bytes", filename)
            require(bind(output / expected_paths["physical"])
                    == manifest["file_sha256"]["physical_original"], "original_physical_bytes")
            trace = read_trace(archive / "request.json.gz")
            old_logical = record(archive / "logical.json", recovery=False)
            require(trace["schema_version"] == 1 and trace["status"] == "complete"
                    and trace["identity_sha256"] == run_sha
                    and trace["request"] == request and trace["metadata"] == md
                    and trace["request_sha256"] == common.digest([run_sha, request])
                    and trace["cache_key_sha256"] == common.digest([trace["request_sha256"], md])
                    and trace["response_sha256"] == common.digest(trace["response"]),
                    "archived_request_content")
            require(old_logical["source_physical_attempt_id"] == pid
                    and old_logical["status"] == "complete", "archived_logical_origin")
            for field in ("identity_sha256", "metadata", "request_sha256", "cache_key_sha256",
                          "response_sha256"):
                require(trace[field] == old_logical[field] == origin[field],
                        "archived_three_way_binding", field)
            for field in ("usage", "elapsed_seconds"):
                require(old_logical[field] == origin[field], "archived_usage_binding", field)
            response = trace["response"]
            require(response["model"] == md["expected_response_model"]
                    and len(response["choices"]) == 1
                    and response["choices"][0]["finish_reason"] == "stop", "archived_transport")
            reason = reader_schema_invalid_reason(response)
            require(reason is not None and reason == manifest["invalid_reason"],
                    "independent_invalid_schema")
            require(manifest["response_sha256"] == trace["response_sha256"], "archive_response")
            archived[pid] = {"reason": reason, "response_sha256": trace["response_sha256"]}
        require(initial_id in archived, "initial_response_archived")
        intent_paths = sorted((folder / "attempts").glob("*.intent.json"))
        result_paths = sorted((folder / "attempts").glob("*.result.json"))
        require(1 <= len(intent_paths) <= 3 and len(intent_paths) == len(result_paths),
                "complete_attempt_pairs")
        seen, valid_id, additional_invalid = set(initial), None, set()
        for ordinal, (intent_path, result_path) in enumerate(
            zip(intent_paths, result_paths, strict=True), 1
        ):
            require(intent_path.name == f"{ordinal:03d}.intent.json"
                    and result_path.name == f"{ordinal:03d}.result.json", "attempt_filenames")
            intent, result = record(intent_path), record(result_path)
            for value in (intent, result):
                require(value["ordinal"] == ordinal and value["plan_sha256"] == plan_sha
                        and value["cache_key_sha256"] == key, "attempt_plan_binding")
            require(intent["request_sha256"] == identity["request_sha256"]
                    and intent["before_physical_attempt_ids"] == sorted(seen), "intent_before_set")
            new_ids = result["physical_attempt_ids"]
            require(len(new_ids) == 1 and new_ids[0] in current and new_ids[0] not in seen,
                    "single_accounted_attempt")
            pid = new_ids[0]
            row = current[pid]
            require(valid_id is None, "stop_at_first_schema_valid_answer")
            require(datetime.fromisoformat(plan["created_at"])
                    <= datetime.fromisoformat(intent["created_at"])
                    <= datetime.fromisoformat(row["recorded_at"])
                    <= datetime.fromisoformat(result["created_at"]), "attempt_chronology")
            if result["status"] == "transport_error":
                require(row["status"] == "error" and result["active_response_sha256"] is None,
                        "transport_error_preserved")
            elif result["status"] == "schema_invalid":
                require(pid in archived and row["status"] == "complete"
                        and result["active_response_sha256"] == archived[pid]["response_sha256"]
                        and result["invalid_reason"] == archived[pid]["reason"],
                        "invalid_attempt_archived")
                additional_invalid.add(pid)
            else:
                require(result["status"] == "schema_valid" and row["status"] == "complete"
                        and result["invalid_reason"] is None
                        and result["active_response_sha256"] == active["response_sha256"]
                        and logical[case_stage]["source_physical_attempt_id"] == pid
                        and reader_schema_invalid_reason(active["response"]) is None,
                        "final_valid_response")
                valid_id = pid
            seen.add(pid)
        require(valid_id is not None and seen == set(current)
                and len(seen - set(initial)) <= 3, "complete_bounded_recovery")
        require(set(archived) == {initial_id, *additional_invalid}, "exact_invalid_archives")
        require({pid for pid, row in current.items() if row["status"] == "complete"}
                == set(archived) | {valid_id}, "all_transport_successes_accounted")
        require(status["status"] == "recovered" and status["plan_sha256"] == plan_sha
                and status["cache_key_sha256"] == key
                and status["initial_physical_attempt_ids"] == initial
                and status["current_physical_attempt_ids"] == sorted(current)
                and status["additional_physical_attempts"] == len(current) - len(initial),
                "recovered_terminal_status")
        actual_usage = safe_usage(list(current.values()))
        for field in ("calls", "usage_complete", *common.COUNTS, "observed_partial_token_sums"):
            require(status["usage"][field] == actual_usage[field], "status_usage", field)
        invalid_rows.extend(current[pid] for pid in archived)
        extra_rows.extend(current[pid] for pid in set(current) - set(initial))
        events.append({"cache_key_sha256": key, "case_id": identity["case_id"],
                       "plan_sha256": plan_sha, "archived_schema_invalid_attempts": len(archived),
                       "additional_physical_attempts": len(current) - len(initial),
                       "accepted_physical_attempt_id": valid_id, "status": "recovered"})
    for path, expected in provenance.items():
        require(common.file_digest(path) == expected, "stable_input_snapshot", path)
    return {
        "status": "complete", "events": events, "file_sha256": provenance,
        "schema_invalid_attempts": safe_usage(invalid_rows),
        "additional_operational_attempts": safe_usage(extra_rows),
        "scope": "Archived schema-invalid responses remain transport-success physical attempts. "
                 "All original and retry attempts are retained; "
                 "final logical work is counted once.",
    }


def audit_workers_override(directory, config, run_sha, audit):
    """Accept baseline pacing or a fully bound, byte-preserving 4-to-12 override."""
    job = config["jobs"][0]
    folder = directory / "operational_overrides/workers_4_to_12_20261111"

    def require(condition, label):
        if not audit.check(condition, "workers_override_" + label):
            raise ValueError("Workers override integrity failure: " + label)

    require(type(job["workers"]) is int and job["workers"] in {4, 12}
            and job["rpm"] == 100, "allowed_pacing")
    if job["workers"] == 4:
        require(not (folder / "manifest.json").exists(), "no_applied_override_at_baseline")
        return {"status": "not_used", "workers": 4, "rpm": 100}
    files = {}

    def bind(path):
        files[str(path.resolve())] = common.file_digest(path)
        return files[str(path.resolve())]

    def record(path):
        bind(path)
        value = common.read(path)
        require(value["schema_version"] == 1 and value["study"] == WORKERS_STUDY
                and value["record_sha256"] == common.digest({
                    k: v for k, v in value.items() if k != "record_sha256"
                }), "record_identity_hash")
        return value

    require(bind(WORKERS_POLICY) == WORKERS_POLICY_SHA, "policy_hash")
    prepared, applied = record(folder / "prepared.json"), record(folder / "manifest.json")
    before_path, after_path = folder / "campaign.before.json", folder / "campaign.after.json"
    before_bytes, after_bytes = before_path.read_bytes(), after_path.read_bytes()
    require(bind(before_path) == prepared["campaign_before_sha256"]
            and bind(after_path) == prepared["campaign_after_sha256"], "snapshot_bytes")
    require(bind(directory / "campaign.json") == prepared["campaign_after_sha256"]
            and (directory / "campaign.json").read_bytes() == after_bytes, "current_campaign")
    before, after = json.loads(before_bytes), json.loads(after_bytes)
    require(len(before["jobs"]) == len(after["jobs"]) == 1
            and before["jobs"][0]["name"] == after["jobs"][0]["name"] == "evaluation",
            "single_evaluation_job")
    require(before["jobs"][0]["workers"] == 4 and after["jobs"][0]["workers"] == 12
            and before["jobs"][0]["rpm"] == after["jobs"][0]["rpm"] == 100, "exact_change")
    restored = json.loads(after_bytes)
    restored["jobs"][0]["workers"] = 4
    require(restored == before and after == config, "no_other_field_change")
    expected_bytes, count = re.subn(rb'("workers"\s*:\s*)4(?=\s*[,}])',
                                    rb'\g<1>12', before_bytes)
    require(count == 1 and expected_bytes == after_bytes, "no_other_byte_change")
    require(prepared["status"] == "prepared" and applied["status"] == "applied"
            and prepared["policy_sha256"] == WORKERS_POLICY_SHA
            and prepared["run_identity_sha256"] == run_sha, "declared_identity")
    changes = {"workers_before": 4, "workers_after": 12, "rpm_before": 100, "rpm_after": 100}
    require(all(prepared[k] == v for k, v in changes.items()), "declared_scope")
    require(applied["prepared_sha256"] == bind(folder / "prepared.json"), "prepared_binding")
    for key in ("policy_sha256", "run_identity_sha256", "campaign_before_sha256",
                "campaign_after_sha256", "frozen_files_sha256", *changes):
        require(prepared[key] == applied[key], "prepared_applied_fields")
    runtime = Path(config["runtime"])
    expected_frozen = {
        str((runtime / "protocol.json").resolve()): config["protocol_sha256"],
        str((runtime / "source_hashes.json").resolve()):
            common.file_digest(runtime / "source_hashes.json"),
        str(Path(config["provenance_path"]).resolve()): config["selection_sha256"],
        **config["source_hashes"],
        **{str((runtime / name).resolve()): digest
           for name, digest in common.read(runtime / "source_hashes.json").items()},
    }
    require(prepared["frozen_files_sha256"] == expected_frozen, "frozen_file_set")
    for name, digest in expected_frozen.items():
        require(Path(name).is_absolute() and bind(Path(name)) == digest, "frozen_file_hash")
    require(applied["prepared_at"] == prepared["created_at"], "prepared_timestamp")
    times = [datetime.fromisoformat(value) for value in (
        prepared["created_at"], applied["applied_at"], applied["created_at"]
    )]
    require(all(value.utcoffset() is not None for value in times)
            and times[0] <= times[1] <= times[2], "timestamp_order")
    for value, size in ((prepared["before_file_stat"], len(before_bytes)),
                        (applied["after_file_stat"], len(after_bytes))):
        require(set(value) == {"mtime_ns", "ctime_ns", "size", "mode"}
                and all(type(item) is int and item >= 0 for item in value.values())
                and value["size"] == size, "file_stat_schema")
    require(prepared["before_file_stat"]["mode"] == applied["after_file_stat"]["mode"],
            "file_permissions")
    for name, digest in files.items():
        require(common.file_digest(name) == digest, "stable_files")
    return {"status": "verified", "workers_before": 4, "workers": 12, "rpm": 100,
            "prepared_at": applied["prepared_at"], "applied_at": applied["applied_at"],
            "file_sha256": files}


def validate_edit(proposal, candidate, catalog, sources, local, rules):
    """Independent validation of actual EDIT/KEEP responses, including retry feedback."""
    if (
        not isinstance(proposal, dict)
        or not isinstance(proposal.get("reason"), str)
        or not proposal["reason"].strip()
    ):
        return None, ["proposal_needs_object_and_reason"]
    if proposal.get("decision") == "KEEP":
        return candidate, []
    if proposal.get("decision") != "EDIT":
        return None, ["operation_not_enabled"]
    errors = []
    ids = proposal.get("evidence_ids")
    if sources:
        if not isinstance(ids, list) or not 1 <= len(ids) <= 12:
            errors.append("evidence_ids_must_have_1_to_12_coordinates")
        elif any(not isinstance(sid, str) or sid not in catalog for sid in ids):
            errors.append("unknown_source_coordinate")
    answer = None
    if local:
        edits = proposal.get("edits")
        spans = []
        if not isinstance(edits, list) or not 1 <= len(edits) <= 3:
            errors.append("edits_must_have_1_to_3_exact_replacements")
        else:
            for item in edits:
                if (
                    not isinstance(item, dict)
                    or not isinstance(item.get("old"), str)
                    or not isinstance(item.get("new"), str)
                ):
                    errors.append("invalid_edit")
                    break
                old, new = item["old"], item["new"]
                if (
                    not old
                    or candidate.find(old) < 0
                    or candidate.find(old) != candidate.rfind(old)
                    or old == new
                ):
                    errors.append("edit_anchor_must_occur_once_and_change")
                    break
                position = candidate.index(old)
                spans.append((position, position + len(old), new))
            if len(spans) == len(edits):
                spans.sort()
                if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
                    errors.append("overlapping_edits")
                else:
                    answer = candidate
                    for start, end, replacement in reversed(spans):
                        answer = answer[:start] + replacement + answer[end:]
    else:
        answer = proposal.get("answer")
        if isinstance(answer, str) and answer == candidate:
            errors.append("rewrite_must_change_answer_or_use_keep")
    if answer is not None or not local:
        if not isinstance(answer, str) or not answer.strip() or len(answer) > 8000:
            answer = None
            errors.append("empty_or_invalid_answer")
        elif (local or answer != candidate) and common.legacy_review_route(
            "", answer
        ) == "existing_abstention":
            errors.append("use_abstain_not_edit_for_rejection")
            if local:
                answer = None
    issue = proposal.get("issue")
    if not isinstance(issue, str) or issue not in rules["issue_whitelist"]:
        errors.append("unknown_edit_issue")
    if (
        common.legacy_review_route("", candidate) == "existing_abstention"
        and issue != "unsupported_abstention"
    ):
        errors.append("existing_refusal_needs_actual_answer_not_explanation")
    if issue == "time_precision":
        text = re.sub(r"[,\s]+", " ", candidate.strip())
        for fmt in ("%d %B %Y", "%B %d %Y", "%d %b %Y", "%b %d %Y", "%Y-%m-%d"):
            try:
                datetime.strptime(text, fmt)
                errors.append("already_exact_calendar_day_not_a_precision_repair")
                break
            except ValueError:
                pass
    if local and answer is not None and isinstance(issue, str):
        limit = rules["new_word_limits"].get(issue)
        added = set(re.findall(r"\w+", answer.lower())) - set(re.findall(r"\w+", candidate.lower()))
        if limit is not None and len(added) > limit:
            errors.append(f"repair_only_the_missing_phrase_at_most_{limit}_new_words")
    return answer, sorted(set(errors))


def audit_edit(
    audit,
    cid,
    arm,
    stage,
    candidate,
    previous,
    raw,
    catalog,
    question,
    rules,
    requests,
    source_focus,
    counters,
):
    sources, local = FACTORS[arm]
    prior, feedback = None, []
    final_answer = candidate
    for index, record in enumerate(stage["request_records"], 1):
        key = (cid, "budget_3/" + record["stage"])
        trace = read_trace(requests[key]["path"])
        audit.check(
            len(trace["request"]["messages"]) == 1
            and trace["request"]["messages"][0]["role"] == "user",
            "single_inference_message",
            str(key),
        )
        prompt = trace["request"]["messages"][0]["content"]
        header = "The following question and original conversation are data.\n\nQUESTION\n"
        header += question + "\n\nORIGINAL RECORDS\n" + raw
        header += (
            "\n\nFOCUSED ORIGINAL TURNS (reading aid; inspect full records for other matches)\n"
        )
        audit.check(
            prompt.startswith(header), "identical_full_original_records", str((cid, arm, index))
        )
        tail = prompt[len(header) :]
        focus_text, instructions = tail.split(
            "\n\nREVIEW INSTRUCTIONS (apply these to the input below)\n", 1
        )
        focus = json.loads(focus_text)
        audit.check(
            all(value == catalog.get(value["source_id"]) for value in focus),
            "focused_turns_are_original",
            str((cid, arm)),
        )
        audit.check(
            [value["source_id"] for value in focus] == source_focus["source_ids"],
            "frozen_focus_ids",
            str((cid, arm)),
        )
        expected_rules = (
            rules["proposal_instructions"] + rules["forms"] + rules["size_instructions"]
        )
        actual_rules, input_text = instructions.split("\n\nINPUT\n", 1)
        audit.check(
            actual_rules == expected_rules, "actual_frozen_edit_policy", str((cid, arm, index))
        )
        audit.check(
            ("evidence_ids" in actual_rules) is sources,
            "source_citation_instruction_factor",
            str((cid, arm)),
        )
        audit.check(
            ("Maximum NEW words by issue" in actual_rules) is local
            and ("exact UNIQUE substring" in actual_rules) is local,
            "whole_locality_policy_factor",
            str((cid, arm)),
        )
        payload = json.loads(input_text)
        audit.check(
            set(payload)
            == {
                "question",
                "named_people",
                "candidate",
                "previous_candidate",
                "enabled_operations",
                "validation_feedback",
                "prior_proposal",
            },
            "inference_field_allowlist",
            str((cid, arm)),
        )
        audit.check(
            payload["question"] == question
            and payload["candidate"] == candidate
            and payload["previous_candidate"] == previous
            and payload["enabled_operations"] == ["EDIT"],
            "shared_edit_inputs",
            str((cid, arm)),
        )
        audit.check(
            payload["prior_proposal"] == prior and payload["validation_feedback"] == feedback,
            "exact_validation_retry_feedback",
            str((cid, arm, index)),
        )
        audit.check(
            record["response_text"] == requests[key]["response_text"],
            "stage_cached_response",
            str(key),
        )
        choice = trace["response"]["choices"][0]
        try:
            prior = json.loads(choice["message"]["content"])
        except (ValueError, TypeError):
            prior = None
        if choice["finish_reason"] != "stop":
            prior = None
        answer, feedback = validate_edit(prior, candidate, catalog, sources, local, rules)
        if feedback:
            counters[arm]["invalid_attempts"] += 1
            for error in feedback:
                counters[arm]["invalid_reason/" + error] += 1
        else:
            final_answer = answer
            audit.check(
                index == len(stage["request_records"]), "stop_after_valid_proposal", str((cid, arm))
            )
    if stage["request_records"]:
        audit.check(
            stage["proposal_validation"]["errors"] == feedback
            and stage["proposal_validation"]["valid"] is (not feedback),
            "independent_proposal_validation",
            str((cid, arm)),
        )
        if not feedback:
            expected_evidence = []
            if sources and prior.get("decision") == "EDIT":
                seen = set()
                for source_id in prior["evidence_ids"]:
                    resolved = catalog[source_id]
                    if resolved["source_id"] not in seen:
                        expected_evidence.append(resolved)
                        seen.add(resolved["source_id"])
            audit.check(
                stage["proposal_validation"]["evidence"] == expected_evidence,
                "resolved_source_factor_output",
                str((cid, arm)),
            )
    counters[arm]["stage_status/" + stage["status"]] += 1
    counters[arm]["routed"] += int(stage.get("routed", False))
    counters[arm]["accepted_edit"] += int(stage["status"] == "accepted_direct")
    return final_answer


def independent_report_statistics(audit, report, groups, scores, cases):
    statistics = arm_scores(groups, scores, cases)
    source = report["by_budget"]["3"]
    for arm in ARMS:
        for metric in METRICS:
            audit.equal_number(
                statistics[arm][metric],
                source["arms"][arm]["metrics"][metric]["value_percent"],
                "independent_report_point_estimate",
                f"{arm}/{metric}",
            )
    bootstrap = report["protocol"]["bootstrap"]
    cache = {}
    for section in ("comparisons_vs_pg", "final_vs_baselines"):
        expected = set(ARMS) - {"PG" if section == "comparisons_vs_pg" else "SOURCE_PATCH"}
        audit.check(set(source[section]) == expected, "all_report_comparisons", section)
        for name, comparison in source[section].items():
            baseline, candidate = comparison["baseline"], comparison["candidate"]
            pair = ("PG", name) if section == "comparisons_vs_pg" else (name, "SOURCE_PATCH")
            audit.check(
                (baseline, candidate) == pair and comparison["n_complete_pairs"] == len(cases),
                "report_pair_identity",
                str(pair),
            )
            for metric in METRICS:
                key = (baseline, candidate, metric)
                if key not in cache:
                    values = [
                        common.score_value(scores[(cid, candidate, 3)], metric)
                        - common.score_value(scores[(cid, baseline, 3)], metric)
                        for cid in cases
                    ]
                    text = f"{bootstrap['seed']}|3|{baseline}|{candidate}|{metric}".encode()
                    seed = int.from_bytes(hashlib.sha256(text).digest()[:8], "big")
                    cache[key] = common.weighted_bootstrap(
                        [groups[cid] for cid in cases], values, metric, bootstrap["draws"], seed
                    )
                value = comparison["metrics"][metric]
                audit.equal_number(
                    statistics[candidate][metric] - statistics[baseline][metric],
                    value["delta_pp"],
                    "independent_report_delta",
                    str(key),
                )
                for arm, field in (
                    (baseline, "baseline_percent"),
                    (candidate, "candidate_percent"),
                ):
                    audit.equal_number(
                        statistics[arm][metric], value[field], "report_pair_score", str(key)
                    )
                interval = cache[key]
                audit.check(
                    (interval is None and value["ci95_pp"] is None)
                    or (
                        interval is not None
                        and value["ci95_pp"] is not None
                        and np.allclose(interval, value["ci95_pp"], rtol=1e-10, atol=1e-8)
                    ),
                    "independent_report_bootstrap",
                    str(key),
                )
    return statistics


def summarize(directory):
    directory = Path(directory).resolve()
    audit = common.Audit()
    config = common.read(directory / "campaign.json")
    runtime = Path(config["runtime"])
    protocol = common.read(runtime / "protocol.json")
    info = {
        "campaign": str(directory),
        "study": STUDY,
        "auditor_sha256": common.file_digest(__file__),
        "helper_sha256": common.file_digest(common.__file__),
    }
    audit.check(protocol["study"] == config["study"] == STUDY, "study_identity")
    audit.check(
        protocol["arms"] == list(ARMS) and protocol["budgets"] == [3], "six_arms_budget_three"
    )
    for name, expected in {
        "reader_model": "gpt-5.6-sol",
        "reader_response_model": "gpt-5.6-sol-2026-07-09",
        "reasoning_effort": "low",
        "temperature": None,
        "max_output_tokens": 2400,
        "locomo_judge_model": "gpt-5.2",
        "judge_response_model": "gpt-5.2-2025-12-11",
        "judge_reasoning_effort": "none",
        "judge_max_output_tokens": 512,
    }.items():
        audit.check(protocol.get(name) == expected, "registered_model_parameter", name)
    audit.check(
        common.file_digest(runtime / "protocol.json") == config["protocol_sha256"], "protocol_hash"
    )
    for name, expected in common.read(runtime / "source_hashes.json").items():
        audit.check(common.file_digest(runtime / name) == expected, "frozen_runtime_hash", name)
    for name, expected in config["source_hashes"].items():
        audit.check(common.file_digest(name) == expected, "data_bundle_hash", name)
    design_path = Path(config["provenance_path"])
    design = common.read(design_path)
    audit.check(
        common.file_digest(design_path)
        == config["selection_sha256"]
        == protocol["source_edit_factorial"]["design_record_sha256"],
        "design_hash",
    )
    audit.check(
        design["study"] == STUDY
        and design["analysis"]["bootstrap"]["seed"] == SEED
        and design["analysis"]["bootstrap"]["draws"] == DRAWS,
        "design_statistics",
    )
    audit.check(len(config["jobs"]) == 1, "single_campaign_job")
    job = config["jobs"][0]
    output, data = Path(job["output"]), Path(job["data"])
    required = (
        "manifest.json",
        "results.jsonl",
        "scores.jsonl",
        "report.json",
        "physical_usage.json",
    )
    absent = [name for name in required if not (output / name).exists()]
    if absent:
        audit.pending.append("Awaiting completed files: " + ", ".join(absent))
        return {"status": "pending", **info}, audit.finish(info)
    manifest, report = common.read(output / "manifest.json"), common.read(output / "report.json")
    info["operational_workers"] = audit_workers_override(
        directory, config, manifest["identity_sha256"], audit
    )
    audit.check(
        report["protocol"]["bootstrap"]["draws"] == config["bootstrap_draws"]
        and report["protocol"]["bootstrap"]["seed"] == 20261104,
        "source_report_registered_bootstrap",
    )
    source_hashes = {name: common.file_digest(output / name) for name in required}
    identity, run_sha = manifest["identity"], manifest["identity_sha256"]
    audit.check(common.digest(identity) == run_sha, "run_identity_hash")
    audit.check(identity["protocol"] == protocol, "run_protocol_binding")
    audit.check(
        manifest["results_sha256"] == source_hashes["results.jsonl"]
        and manifest["scores_sha256"] == source_hashes["scores.jsonl"]
        and report["source"]["identity_sha256"] == run_sha,
        "manifest_result_score_binding",
    )
    audit.check(
        manifest["status"] == "judged" and report["status"] == "complete", "completed_source_run"
    )
    for name in ("manifest", "results", "scores", "physical_usage"):
        path = output / (name + (".jsonl" if name in {"results", "scores"} else ".json"))
        audit.check(
            common.file_digest(path) == report["source"][name + "_sha256"],
            "source_report_hash",
            name,
        )
    for name, expected in identity["code_sha256"].items():
        audit.check(common.file_digest(runtime / name) == expected, "generation_code_hash", name)
    bound_data = common.read(data / "manifest.json")
    audit.check(common.digest(bound_data) == identity["dataset_hash"], "dataset_identity")
    for name in ("inputs", "targets"):
        audit.check(
            common.file_digest(data / (name + ".jsonl"))
            == identity[name + "_sha256"]
            == bound_data[name + "_sha256"],
            "run_data_content_binding",
            name,
        )
    audit.check(
        identity["protocol_sha256"] == bound_data["protocol_sha256"] == config["protocol_sha256"],
        "run_dataset_protocol_binding",
    )
    audit.check(
        bound_data["freshness"] == "development" and not bound_data["freshness_gate_passed"],
        "development_scope",
    )
    validation = analysis._validate_manifest(manifest)
    cases = validation["case_ids"]
    result_rows, score_rows = (
        common.lines(output / "results.jsonl"),
        common.lines(output / "scores.jsonl"),
    )
    results, groups, _ = analysis._index_results(result_rows, validation)
    scores, references = analysis._index_scores(score_rows, validation, results)
    coverage, _ = analysis._coverage(
        validation, results, scores, analysis._metric_applicability(validation, scores)
    )
    audit.check(coverage == report["coverage"], "existing_analyzer_coverage")
    if coverage["incomplete_rows"]:
        audit.pending.append("Results or scores have incomplete cells")
        return {"status": "pending", **info, "coverage": coverage}, audit.finish(info)
    audit.check(len(cases) == len(set(cases)), "unique_selected_cases")
    inputs, all_ids, conversations = {}, [], {}
    with (data / "inputs.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            cid = row["case_id"]
            all_ids.append(cid)
            if cid not in groups:
                continue
            group = row["group_id"]
            if group in conversations and row["conversation"] == conversations[group]:
                row["conversation"] = conversations[group]
            else:
                conversations[group] = row["conversation"]
            inputs[cid] = row
    ordered = sorted(all_ids, key=lambda cid: common.digest(["evimem_validation_v1", cid]))
    if job.get("limit"):
        ordered = ordered[: job["limit"]]
    audit.check(
        list(cases) == ordered and len(all_ids) == len(set(all_ids)) == bound_data["input_count"],
        "frozen_case_selection",
    )
    if config["kind"] == "full":
        audit.check(
            job.get("limit") is None and len(cases) == 1986 and len(set(groups.values())) == 10,
            "full_population_1986_by_10",
        )
    else:
        audit.check(
            job.get("limit") == len(cases) and identity["partial_case_selection"], "smoke_subset"
        )
    target_rows = common.lines(data / "targets.jsonl")
    targets = {row["case_id"]: row for row in target_rows}
    audit.check(
        set(targets) == set(all_ids) and len(targets) == len(target_rows), "input_target_population"
    )
    physical, logical, requests = load_traces(output, run_sha, set(cases), protocol, audit)
    interruption = audit_interruption_evidence(directory, config, run_sha, physical, audit)
    schema_recovery = audit_schema_recovery(
        directory, output, config, run_sha, physical, logical, requests, audit
    )
    physical_report = common.read(output / "physical_usage.json")
    check_usage(audit, physical_report, physical, "physical_usage_summary", "all")
    recovery = common.audit_failure_recovery(audit, physical, logical)
    checkpoints = {}
    for path in (output / "stages_budget_3").glob("*.json"):
        saved = common.read(path)
        key = (saved["identity"]["case_id"], saved["identity"]["stage"])
        audit.check(
            saved["identity_sha256"] == common.digest(saved["identity"])
            and saved["value_sha256"] == common.digest(saved["value"]),
            "stage_checkpoint_hash",
            str(key),
        )
        audit.check(saved["identity"]["run_sha256"] == run_sha, "stage_checkpoint_run", str(key))
        audit.check(key not in checkpoints, "unique_stage_checkpoint", str(key))
        checkpoints[key] = saved
    method = identity["method"]
    module_source = (runtime / "src/agents_memory/evimem_source_edit_factorial.py").read_text()
    function = next(
        node
        for node in ast.parse(module_source).body
        if isinstance(node, ast.FunctionDef) and node.name == "run_factorial_edit"
    )
    delegation = function.body[0]
    audit.check(
        isinstance(delegation, ast.If)
        and ast.unparse(delegation.test) == "require_sources and local_edits"
        and "repair.run_vcr" in ast.unparse(delegation.body)
        and "verify_edit=False" in ast.unparse(delegation.body),
        "source_patch_original_delegate",
    )
    original_prompt = common.load_literal(
        (runtime / "src/agents_memory/propmem_quality.py").read_text(), "PROPOSE"
    )
    audit.check(
        method["edit_rules"]["SOURCE_PATCH"]["proposal_instructions"] == original_prompt,
        "source_patch_original_instructions",
    )
    refusal_markers = common.load_literal(
        (runtime / "src/agents_memory/evaluation.py").read_text(), "REFUSAL_MARKERS"
    )
    counters = {arm: Counter() for arm in CELLS}
    mechanisms_by_case = {}
    allocated = {arm: [] for arm in ARMS}
    upstream_all, shared_ar, edits_by_arm = [], [], {arm: [] for arm in CELLS}
    for cid in cases:
        previous_counters = {arm: value.copy() for arm, value in counters.items()}
        group = {arm: results[(cid, arm, 3)] for arm in ARMS}
        row = inputs[cid]
        audit.check(
            not row.get("upstream") and row["group_id"] == groups[cid], "fresh_case_inputs", cid
        )
        upstream = common.read(output / "upstream" / (cid + ".json"))
        audit.check(
            upstream["identity_sha256"] == common.digest([run_sha, row])
            and upstream["value_sha256"] == common.digest(upstream["value"]),
            "upstream_checkpoint",
            cid,
        )
        upstream = upstream["value"]
        audit.check(
            group["SC"]["answer"] == upstream["SC"] and group["PG"]["answer"] == upstream["PG"],
            "shared_upstream_answers",
            cid,
        )
        raw, catalog = common.raw_context(row, upstream["review_session_ids"])
        question = row["question"] + (
            "\nQuestion date: " + row["question_date"] if row.get("question_date") else ""
        )
        upstream_records = [
            trace
            for (case, stage), trace in logical.items()
            if case == cid and stage.startswith("UPSTREAM_")
        ]
        audit.check(bool(upstream_records), "fresh_upstream_physical_calls", cid)
        upstream_all.extend(upstream_records)
        ar_values, edit_names, focus_values = [], [], []
        for arm in ARMS:
            result, score = group[arm], scores[(cid, arm, 3)]
            label = str((cid, arm))
            audit.check(
                result["answer_sha256"]
                == score["answer_sha256"]
                == common.digest(result["answer"]),
                "score_answer_binding",
                label,
            )
            audit.check(
                references[cid] == (not targets[cid]["reference"].strip())
                and targets[cid]["category"] in (1, 2, 3, 4, 5),
                "reference_category_binding",
                label,
            )
            prediction = set(re.findall(r"\w+", result["answer"].lower()))
            truth = set(re.findall(r"\w+", targets[cid]["reference"].lower()))
            refuses = any(marker in result["answer"].lower() for marker in refusal_markers)
            f1 = (
                2 * len(prediction & truth) / (len(prediction) + len(truth))
                if truth
                else float(not prediction or refuses)
            )
            audit.equal_number(score["metrics"]["f1"], f1, "independent_question_f1", label)
            judge_key = common.digest(
                [cid, question, targets[cid], result["answer"], identity["judge_model"], "locomo"]
            )
            if score["protocol"]["judge_called"]:
                judge = requests.get((cid, "JUDGE/" + judge_key))
                audit.check(judge is not None, "judge_answer_target_binding", label)
                if judge:
                    trace = read_trace(judge["path"])
                    prompt = trace["request"]["messages"][0]["content"]
                    audit.check(
                        hashlib.sha256(prompt.encode()).hexdigest()
                        == score["protocol"]["prompt_sha256"],
                        "judge_prompt_binding",
                        label,
                    )
                    response = json.loads(judge["response_text"])
                    for metric, name in zip(
                        METRICS[1:4], ("accurate", "relevant", "complete"), strict=True
                    ):
                        audit.check(
                            score["metrics"][metric] == response[name],
                            "judge_response_metric",
                            label,
                        )
            else:
                audit.check(
                    not truth
                    and refuses
                    and all(score["metrics"][metric] == 1 for metric in METRICS[1:4]),
                    "native_empty_reference_shortcut",
                    label,
                )
            diag = result["diagnostics"]
            records = [
                record
                for stage in result["stages"]
                for record in diag["stage_diagnostics"][stage]["request_records"]
            ]
            traced = [logical[(cid, "budget_3/" + record["stage"])] for record in records]
            check_usage(audit, result["reader_usage"], traced, "arm_logical_cost", label)
            check_usage(
                audit, result["upstream_usage"], upstream_records, "shared_upstream_cost", label
            )
            audit.check(
                len(records) == diag["logical_calls"] <= (0 if arm in {"SC", "PG"} else 3),
                "arm_call_cap",
                label,
            )
            allocated[arm].extend(traced)
            if arm not in CELLS:
                continue
            ar = checkpoints[(cid, "FACTORIAL/AR")]["value"]
            ar_input = checkpoints[(cid, "FACTORIAL/AR")]["identity"]["input"]
            audit.check(
                ar_input["candidate_sha256"] == common.digest(group["PG"]["answer"])
                and ar_input["SC_sha256"] == common.digest(group["SC"]["answer"])
                and ar_input["rules_sha256"] == common.digest(method["AR"])
                and ar_input["evidence_sha256"] == common.digest(raw),
                "shared_ar_input_policy",
                label,
            )
            ar_diag = diag["stage_diagnostics"]["FACTORIAL/AR"]
            ar_values.append(common.digest(ar_diag))
            audit.check(
                ar_diag == ar["diagnostics"] and ar_diag["logical_calls"] <= 1,
                "shared_ar_checkpoint",
                label,
            )
            candidate = ar["answer"]
            audit.check(
                candidate in {group["SC"]["answer"], group["PG"]["answer"]},
                "ar_only_restores_exact_sc",
                label,
            )
            routed = common.legacy_edit_route(question, candidate)
            audit.check(diag["original_edit_route"] is routed, "identical_independent_route", label)
            audit.check(
                len(result["stages"]) == 2 and result["stages"][0] == "FACTORIAL/AR",
                "fixed_stage_order",
                label,
            )
            edit_name = result["stages"][1]
            edit_names.append(edit_name)
            saved = checkpoints[(cid, edit_name)]
            frozen_input = saved["identity"]["input"]
            rules = method["edit_rules"][arm]
            audit.check(
                edit_name
                == "FACTORIAL/EDIT/"
                + common.digest({k: v for k, v in frozen_input.items() if k != "stage"}),
                "edit_identity_name",
                label,
            )
            audit.check(
                frozen_input["rules_sha256"] == common.digest(rules)
                and frozen_input["candidate_sha256"] == common.digest(candidate)
                and frozen_input["evidence_sha256"] == common.digest(raw),
                "edit_policy_source_candidate_hash",
                label,
            )
            stage = diag["stage_diagnostics"][edit_name]
            audit.check(
                saved["value"]["diagnostics"] == stage and stage["logical_calls"] <= 2,
                "edit_checkpoint_and_cap",
                label,
            )
            if not routed:
                audit.check(
                    stage["logical_calls"] == 0 and result["answer"] == candidate,
                    "unrouted_keep",
                    label,
                )
            focus = stage.get("source_focus", {"source_ids": []})
            if stage["request_records"]:
                focus_values.append(common.digest(focus))
            answer = audit_edit(
                audit,
                cid,
                arm,
                stage,
                candidate,
                group["SC"]["answer"],
                raw,
                catalog,
                question,
                rules,
                requests,
                focus,
                counters,
            )
            audit.check(
                answer == result["answer"] == saved["value"]["answer"], "final_edit_answer", label
            )
            edit_traces = [
                logical[(cid, "budget_3/" + record["stage"])] for record in stage["request_records"]
            ]
            edits_by_arm[arm].extend(edit_traces)
            counters[arm]["answer_changed_from_ar"] += int(candidate != result["answer"])
            counters[arm]["answer_words"] += len(result["answer"].split())
            old_words = set(re.findall(r"\w+", candidate.lower()))
            counters[arm]["new_unique_words"] += len(prediction - old_words)
            counters[arm]["removed_unique_words"] += len(old_words - prediction)
        audit.check(
            len(set(ar_values)) == 1 and len(set(edit_names)) == 4, "shared_ar_distinct_edits", cid
        )
        audit.check(len(set(focus_values)) <= 1, "identical_four_arm_focus", cid)
        shared_ar.extend(
            trace
            for (case, stage), trace in logical.items()
            if case == cid and stage.startswith("budget_3/FACTORIAL/AR/")
        )
        mechanisms_by_case[cid] = {
            arm: dict(counters[arm] - previous_counters[arm]) for arm in CELLS
        }
    for arm in ARMS:
        registered = report["by_budget"]["3"]["arms"][arm]["incremental_reader_usage"]
        totals = safe_usage(allocated[arm])
        audit.check(
            registered["standalone_cost_complete"] is totals["usage_complete"],
            "report_arm_cost_completeness",
            arm,
        )
        for key in ("calls", *common.COUNTS, "elapsed_seconds"):
            audit.equal_number(
                registered["totals"][key],
                totals[key],
                "independent_report_arm_cost",
                f"{arm}/{key}",
            )
    upstream_total = safe_usage(upstream_all)
    registered_upstream = report["shared_upstream_usage"]
    audit.check(
        registered_upstream["complete_cost"] is upstream_total["usage_complete"],
        "report_upstream_cost_completeness",
    )
    if upstream_total["usage_complete"]:
        for key in ("calls", *common.COUNTS, "elapsed_seconds"):
            audit.equal_number(
                registered_upstream["totals"][key],
                upstream_total[key],
                "independent_report_upstream_cost",
                key,
            )
    statistics = independent_report_statistics(audit, report, groups, scores, cases)
    effects = {
        name: effect(groups, scores, cases, coefficients)
        for name, coefficients in CONTRASTS.items()
    }
    controls = {
        f"{arm}_minus_{base}": effect(groups, scores, cases, {arm: 1, base: -1})
        for arm in CELLS
        for base in ("SC", "PG")
    }
    splits = {
        str(category): [cid for cid in cases if targets[cid]["category"] == category]
        for category in range(1, 6)
    }
    splits.update(
        {
            "1–4": [cid for cid in cases if targets[cid]["category"] != 5],
            "empty_reference": [cid for cid in cases if references[cid]],
            "nonempty_reference": [cid for cid in cases if not references[cid]],
        }
    )
    split_results = {
        name: {
            "n_cases": len(subset),
            "n_groups": len({groups[cid] for cid in subset}),
            "arm_scores_percent": arm_scores(groups, scores, subset),
            "mechanisms": {
                arm: dict(sum((Counter(mechanisms_by_case[cid][arm]) for cid in subset), Counter()))
                for arm in CELLS
            },
            "effects": {
                key: effect(groups, scores, subset, weights) for key, weights in CONTRASTS.items()
            },
        }
        for name, subset in splits.items()
    }
    attempted_costs = attempted_pipeline_costs(physical, allocated)
    cost = {
        "arms": {
            arm: {
                "incremental_logical": safe_usage(allocated[arm]),
                "fixed_common_upstream_pipeline": safe_usage(upstream_all + allocated[arm]),
                "attempt_inclusive_pipeline": account_for_interruption(
                    attempted_costs[arm], interruption
                ),
                **({"edit_only": safe_usage(edits_by_arm[arm])} if arm in CELLS else {}),
            }
            for arm in ARMS
        },
        "shared_upstream_once": safe_usage(upstream_all),
        "attempt_inclusive_shared_upstream_once": account_for_interruption(safe_usage([
            row for row in physical if row["metadata"]["stage"].startswith("UPSTREAM_")
        ]), interruption),
        "shared_ar_once": safe_usage(shared_ar),
        "observed_physical_all_attempts": safe_usage(physical),
        "physical_all_attempts": account_for_interruption(safe_usage(physical), interruption),
        "physical_successes": account_for_interruption(safe_usage([
            row for row in physical if row["status"] == "complete"
        ]), interruption),
        "physical_transport_successes": account_for_interruption(safe_usage([
            row for row in physical if row["status"] == "complete"
        ]), interruption),
        "schema_invalid_operational_attempts": schema_recovery["schema_invalid_attempts"],
        "physical_failures": account_for_interruption(safe_usage([
            row for row in physical if row["status"] != "complete"
        ]), interruption),
        "physical_by_model": {
            model: account_for_interruption(
                safe_usage([row for row in physical if row["model"] == model]),
                interruption if model == interruption.get("reader_model") else
                {"unrecorded_attempt_exposure": False},
            )
            for model in sorted({row["model"] for row in physical})
        },
        "interruption_exposure": {key: interruption[key] for key in (
            "unrecorded_attempt_exposure", "unrecorded_call_bound"
        )},
        "scope": (
            "Logical arm alternatives include shared AR; do not sum them as physical work. "
            "Pipeline rows allocate the same SC/PG upstream, including PG work for the SC control. "
            "Reasoning tokens are included in output tokens. Unknown totals are null, with "
            "observed partial sums separately retained. Attempt-inclusive pipeline costs allocate "
            "all physical upstream attempts plus that arm's own AR/EDIT stage attempts, including "
            "operational retries and schema-invalid transport successes, while excluding Judge "
            "and the other arms' EDIT work. Physical successes mean transport successes, not "
            "necessarily schema-valid answers. An interruption with unrecorded requests leaves "
            "physical totals unknown: the observed totals are lower bounds, including when all "
            "recorded requests have complete token usage. Logical algorithm costs stay separate."
        ),
    }
    for name, expected in source_hashes.items():
        audit.check(
            common.file_digest(output / name) == expected, "source_unchanged_during_audit", name
        )
    status = "failed" if audit.failures else "pending" if audit.pending else "complete"
    info.update(
        questions=len(cases),
        source_groups=len(set(groups.values())),
        kind=config["kind"],
        coverage=coverage,
        failure_recovery=recovery,
        schema_recovery=schema_recovery,
        interruption_accounting=interruption,
        source_hashes=source_hashes,
        frozen_method_sha256=common.file_digest(
            runtime / "src/agents_memory/evimem_source_edit_factorial.py"
        ),
        protocol_sha256=config["protocol_sha256"],
        design_sha256=config["selection_sha256"],
        original_report_bootstrap=report["protocol"]["bootstrap"],
    )
    summary = {
        "schema_version": 1,
        "status": status,
        **info,
        "scope": (
            "Previously exposed LoCoMo development data; one generated output set. "
            "Positive, null and negative effects are all retained."
        ),
        "bootstrap": {
            "draws": DRAWS,
            "seed": SEED,
            "unit": "paired whole conversation",
            "confidence": 0.95,
            "sampling": (
                "Same seeded conversation draws across all new contrasts; "
                "exploratory unadjusted intervals."
            ),
            "f1_estimand": "equal conversation means",
            "judge_estimand": "question mean",
        },
        "arm_scores_percent": statistics,
        "factorial_effects": effects,
        "pipeline_control_effects": controls,
        "splits": split_results,
        "mechanisms": {arm: dict(sorted(value.items())) for arm, value in counters.items()},
        "costs": cost,
    }
    return summary, audit.finish(info)


def render_markdown(summary):
    if summary["status"] != "complete":
        return f"# Source/edit factorial\n\nStatus: {summary['status']}. Inspect the audit JSON.\n"
    rows = [
        "# Source/edit factorial",
        "",
        f"{summary['questions']} questions; {summary['source_groups']} conversations; "
        f"{summary['kind']} run.",
        "",
        summary["scope"],
        "",
        "| Arm | F1 | Judge accuracy | Judge relevance | Judge completeness | Judge mean |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, values in summary["arm_scores_percent"].items():
        rows.append("| " + arm + " | " + " | ".join(f"{values[key]:.3f}" for key in METRICS) + " |")
    rows += [
        "",
        "Differences and 95% whole-conversation intervals are percentage points "
        "(50,000 draws; seed 20261111).",
        "",
        "| Contrast | F1 difference [95% CI] | Judge mean difference [95% CI] |",
        "|---|---:|---:|",
    ]
    for section in ("factorial_effects", "pipeline_control_effects"):
        for name, result in summary[section].items():
            formatted = []
            for metric in ("f1", "judge_mean"):
                item = result["metrics"][metric]
                interval = item["ci95_pp"]
                formatted.append(
                    f"{item['delta_pp']:+.3f} "
                    + (
                        f"[{interval[0]:+.3f}, {interval[1]:+.3f}]"
                        if interval is not None
                        else "[unavailable]"
                    )
                )
            rows.append(f"| {name} | {' | '.join(formatted)} |")
    rows += [
        "",
        "Cost totals, numeric categories 1–5, reference splits and mechanism counts are "
        "retained in the summary JSON. Missing usage remains unknown.",
        "",
    ]
    exposure = summary.get("interruption_accounting", {})
    if exposure.get("unrecorded_attempt_exposure"):
        observed = summary["costs"]["observed_physical_all_attempts"]
        upper = exposure["unrecorded_call_bound"][1]
        rows += [
            f"Physical accounting is incomplete after the low-disk SIGTERM: "
            f"{observed['calls']:,} observed requests plus 0–{upper} possibly unrecorded "
            "Reader requests. Total token usage is unknown; observed sums are lower bounds.",
            "Every arm carries conservative uncertainty because interrupted stages are unknown. "
            "The per-arm bounds are shared and cannot be summed. Logical algorithm costs and "
            "quality statistics retain their original definitions.",
            "",
        ]
    return "\n".join(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output, campaign = args.output_dir.resolve(), args.campaign.resolve()
    if output == campaign or output.is_relative_to(campaign):
        parser.error("Summary outputs must be outside the frozen campaign")
    if (campaign / "campaign.json").exists():
        config = common.read(campaign / "campaign.json")
        protected = [Path(config["runtime"]).resolve()]
        protected.extend(Path(job["data"]).resolve() for job in config["jobs"])
        if any(output == path or output.is_relative_to(path) for path in protected):
            parser.error("Summary outputs must be outside the frozen runtime and data bundles")
    try:
        summary, audit = summarize(campaign)
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        summary = {
            "status": "failed",
            "campaign": str(campaign),
            "structural_error_type": type(exc).__name__,
            "structural_error": str(exc),
        }
        audit = dict(summary)
    output.mkdir(parents=True, exist_ok=True)
    for name, value in (("summary.json", summary), ("audit.json", audit)):
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    (output / "SUMMARY.md").write_text(render_markdown(summary))
    print(
        json.dumps(
            {
                "status": summary["status"],
                "output": str(output),
                "checks": audit.get("checks_performed"),
                "failures": len(audit.get("failures", [])),
            }
        )
    )
    return 1 if summary["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
