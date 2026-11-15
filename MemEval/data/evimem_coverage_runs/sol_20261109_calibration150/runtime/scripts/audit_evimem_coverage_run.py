#!/usr/bin/env python3
"""Independently audit a frozen coverage campaign; never modify its artifacts.

No experiment analyzer, scorer, transport or method module is imported. Statistics
are recomputed from predictions/scores using a group-frequency implementation of
the registered paired bootstrap. Only the requested audit output is written.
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
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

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
COMPONENTS = ARMS[2:6]
METRICS = ("f1", "judge_accuracy", "judge_relevance", "judge_completeness", "judge_mean")
COUNTS = ("input_tokens", "output_tokens", "reasoning_tokens")
SUCCESS = {"ok", "complete", "budget_exhausted"}


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


class Audit:
    def __init__(self):
        self.counts = Counter()
        self.failures = []
        self.pending = []

    def check(self, condition, label, detail=None):
        self.counts[label] += 1
        if not condition:
            self.failures.append({"check": label, "detail": detail})
        return bool(condition)

    def equal_number(self, actual, expected, label, detail=None):
        okay = (actual is None and expected is None) or (
            isinstance(actual, (int, float))
            and isinstance(expected, (int, float))
            and math.isfinite(actual)
            and math.isfinite(expected)
            and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-8)
        )
        return self.check(okay, label, detail)

    def finish(self, info):
        return {
            "schema_version": 1,
            "audited_at": datetime.now(timezone.utc).isoformat(),
            "status": "failed" if self.failures else "pending" if self.pending else "complete",
            "checks": dict(sorted(self.counts.items())),
            "checks_performed": sum(self.counts.values()),
            "failures": self.failures,
            "pending": self.pending,
            **info,
        }


def load_literal(source, name):
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError("Required frozen literal was not found")


def raw_context(row, session_ids):
    conversation = row["conversation"]
    keys = sorted(
        (key for key in conversation if re.fullmatch(r"session_\d+", key)),
        key=lambda key: int(key.split("_")[1]),
    )
    pieces, catalog = [], {}
    for ordinal, key in enumerate(keys):
        if key not in session_ids:
            continue
        timestamp = conversation.get(key + "_date_time", "")
        turns = []
        for index, turn in enumerate(conversation[key]):
            speaker = turn.get("speaker", turn.get("role", ""))
            text = turn.get("text", turn.get("content"))
            alias = turn.get("dia_id", f"D{ordinal + 1}:{index + 1}")
            turns.append(f"[turn={index} dia_id={alias}] {speaker}:\n{text}")
            source_id = f"{key}:turn={index}"
            record = {
                "source_id": source_id,
                "session_id": key,
                "speaker": speaker,
                "text": text,
                "timestamp": timestamp,
            }
            catalog[source_id] = catalog[alias] = record
        pieces.append(
            f"[Source session={key} session_index={ordinal} timestamp={timestamp}]\n"
            + "\n".join(turns)
            + f"\n[End source session={key}]"
        )
    return "\n\n".join(pieces), catalog


def weighted_bootstrap(groups, values, metric, draws, seed):
    """Independent frequency-weight form, instead of indexing group statistics."""
    names = sorted(set(groups))
    index = {name: i for i, name in enumerate(names)}
    n = len(names)
    sums = np.zeros(n)
    sizes = np.zeros(n)
    for group, value in zip(groups, values, strict=True):
        sums[index[group]] += value
        sizes[index[group]] += 1
    if n < 2:
        return None
    sampled = np.random.default_rng(seed).integers(0, n, size=(draws, n), dtype=np.int32)
    weights = np.zeros((draws, n), dtype=np.int32)
    for column in range(n):
        np.add.at(weights, (np.arange(draws), sampled[:, column]), 1)
    if metric == "f1":
        estimates = np.sum(weights * (sums / sizes), axis=1) / n
    else:
        estimates = np.sum(weights * sums, axis=1) / np.sum(weights * sizes, axis=1)
    return (np.percentile(estimates, [2.5, 97.5]) * 100).tolist()


def estimate(groups, values, metric):
    if metric != "f1":
        return math.fsum(values) / len(values) * 100
    by_group = defaultdict(list)
    for group, value in zip(groups, values, strict=True):
        by_group[group].append(value)
    return math.fsum(math.fsum(v) / len(v) for v in by_group.values()) / len(by_group) * 100


def score_value(score, metric):
    if metric == "judge_mean":
        return math.fsum(score["metrics"][key] for key in METRICS[1:4]) / 3
    return score["metrics"][metric]


def summarize_usage(records):
    return {
        "calls": len(records),
        **{key: sum(record["usage"][key] for record in records) for key in COUNTS},
        "elapsed_seconds": sum(record["elapsed_seconds"] for record in records),
        "usage_complete": all(record["usage"]["usage_complete"] for record in records),
    }


def audit_campaign(directory):
    audit = Audit()
    directory = Path(directory).resolve()
    info = {
        "campaign": str(directory),
        "independent_statistics": True,
        "auditor_sha256": file_digest(__file__),
    }
    config = read(directory / "campaign.json")
    runtime = Path(config["runtime"])
    protocol_path = runtime / "protocol.json"
    audit.check(file_digest(protocol_path) == config["protocol_sha256"], "protocol_hash")
    protocol = read(protocol_path)
    audit.check(protocol["study"] == "coverage_revision_ablation_v1", "registered_study")
    audit.check(
        protocol["arms"] == list(ARMS) and protocol["budgets"] == [3], "registered_arms_budget"
    )
    frozen_hashes = read(runtime / "source_hashes.json")
    for name, expected in frozen_hashes.items():
        audit.check(file_digest(runtime / name) == expected, "frozen_runtime_hash", name)
    for name, expected in config["source_hashes"].items():
        audit.check(file_digest(name) == expected, "data_bundle_hash", name)
    provenance = Path(config.get("provenance_path", directory / "study_provenance.json"))
    audit.check(provenance.exists(), "provenance_present")
    if provenance.exists():
        audit.check(
            file_digest(provenance)
            == config["selection_sha256"]
            == protocol["coverage_revision"]["design_record_sha256"],
            "provenance_hash",
        )
    info["frozen_coverage_module_sha256"] = frozen_hashes.get(
        "src/agents_memory/evimem_coverage_revision.py"
    )
    if audit.failures:
        return audit.finish(info)
    audit.check(len(config["jobs"]) == 1, "single_job")
    job = config["jobs"][0]
    output, data = Path(job["output"]), Path(job["data"])
    inputs = {row["case_id"]: row for row in lines(data / "inputs.jsonl")}
    targets = {row["case_id"]: row for row in lines(data / "targets.jsonl")}
    if not (output / "manifest.json").exists():
        audit.pending.append("Generation manifest is not available")
        return audit.finish(info)
    manifest = read(output / "manifest.json")
    identity, run_sha = manifest["identity"], manifest["identity_sha256"]
    audit.check(digest(identity) == run_sha, "run_identity_hash")
    audit.check(identity["protocol"] == protocol, "run_protocol_identity")
    audit.check(
        identity["dataset_hash"] == digest(read(data / "manifest.json")), "run_dataset_hash"
    )
    for name, expected in identity["code_sha256"].items():
        audit.check(file_digest(runtime / name) == expected, "generation_code_hash", name)
    cases = identity["case_ids"]
    audit.check(len(cases) == len(set(cases)), "unique_cases")
    audit.check(all(cid in inputs and cid in targets for cid in cases), "cases_in_bundle")
    audit.check(all(not inputs[cid].get("upstream") for cid in cases), "fresh_upstream_inputs")
    expected_order = sorted(inputs, key=lambda cid: digest(["evimem_validation_v1", cid]))
    if job.get("limit"):
        expected_order = expected_order[: job["limit"]]
    audit.check(cases == expected_order, "deterministic_case_selection")
    expected = {(cid, arm, 3) for cid in cases for arm in ARMS}
    info["questions"], info["expected_cells"] = len(cases), len(expected)
    physical, logical, request_traces = [], {}, {}
    physical_by_id = {}
    for kind in ("physical_traces", "logical_traces"):
        for path in sorted((output / kind).rglob("*.json")):
            row = read(path)
            checksum = row.pop("record_sha256", None)
            audit.check(checksum == digest(row), kind + "_hash", str(path.relative_to(output)))
            audit.check(row["identity_sha256"] == run_sha, kind + "_run_identity")
            md = row["metadata"]
            audit.check(md["case_id"] in cases, kind + "_case")
            if kind == "physical_traces":
                audit.check(row["attempt_id"] not in physical_by_id, "unique_physical_attempt")
                physical_by_id[row["attempt_id"]] = row
                physical.append(row)
                is_judge = md["stage"].startswith("JUDGE/")
                expected_model = protocol["locomo_judge_model" if is_judge else "reader_model"]
                expected_snapshot = protocol[
                    "judge_response_model" if is_judge else "reader_response_model"
                ]
                audit.check(row["model"] == expected_model, "requested_model")
                if row["status"] == "complete":
                    audit.check(row.get("response_model") == expected_snapshot, "response_snapshot")
                audit.check(
                    row["max_output_tokens"]
                    == protocol["judge_max_output_tokens" if is_judge else "max_output_tokens"],
                    "output_token_cap",
                )
                audit.check(
                    row["reasoning_effort"]
                    == protocol["judge_reasoning_effort" if is_judge else "reasoning_effort"],
                    "reasoning_setting",
                )
            else:
                key = (md["case_id"], md["stage"])
                audit.check(key not in logical, "unique_logical_stage", str(key))
                logical[key] = row
    for key, row in logical.items():
        original = physical_by_id.get(row["source_physical_attempt_id"])
        audit.check(
            original is not None and original["status"] == "complete",
            "logical_physical_origin",
            str(key),
        )
        if original:
            audit.check(
                all(
                    row[k] == original[k]
                    for k in (
                        "request_sha256",
                        "response_sha256",
                        "cache_key_sha256",
                        "usage",
                        "elapsed_seconds",
                    )
                ),
                "logical_physical_content",
                str(key),
            )
    for path in sorted((output / "request_traces").glob("*.json.gz")):
        with gzip.open(path, "rt") as stream:
            trace = json.load(stream)
        md = trace["metadata"]
        key = (md["case_id"], md["stage"])
        audit.check(
            trace["request_sha256"] == digest([run_sha, trace["request"]]), "request_content_hash"
        )
        audit.check(
            trace["cache_key_sha256"] == digest([trace["request_sha256"], md]), "request_cache_hash"
        )
        audit.check(trace["response_sha256"] == digest(trace["response"]), "response_content_hash")
        audit.check(key in logical, "request_logical_binding", str(key))
        if key in logical:
            audit.check(
                trace["cache_key_sha256"] == logical[key]["cache_key_sha256"],
                "request_logical_cache",
                str(key),
            )
        request_traces[key] = trace
    info["physical_requests"] = {
        **summarize_usage(physical),
        "successful_calls": sum(row["status"] == "complete" for row in physical),
        "failed_calls": sum(row["status"] != "complete" for row in physical),
        "failed_calls_without_usage": sum(
            row["status"] != "complete" and not row["usage"]["usage_complete"] for row in physical
        ),
        "observed_response_models": sorted(
            {row["response_model"] for row in physical if "response_model" in row}
        ),
    }
    required = ("results.jsonl", "scores.jsonl", "report.json", "physical_usage.json")
    absent = [name for name in required if not (output / name).exists()]
    if absent:
        audit.pending.append("Awaiting completed files: " + ", ".join(absent))
        info["completed_result_checkpoints"] = len(
            list((output / "result_checkpoints").glob("*.json"))
        )
        return audit.finish(info)
    physical_report = read(output / "physical_usage.json")
    for key in ("calls", *COUNTS, "elapsed_seconds", "successful_calls", "failed_calls"):
        audit.equal_number(
            info["physical_requests"][key], physical_report[key], "physical_summary", key
        )
    audit.check(
        info["physical_requests"]["usage_complete"] == physical_report["usage_complete"],
        "physical_summary_usage_known",
    )
    results, scores = {}, {}
    for name, index in (("results", results), ("scores", scores)):
        for row in lines(output / (name + ".jsonl")):
            key = (row["case_id"], row["arm"], row["budget_calls"])
            audit.check(
                key in expected and key not in index, name + "_unique_expected_cell", str(key)
            )
            index[key] = row
            audit.check(row["status"] in SUCCESS, name + "_completed_cell", str(key))
        if set(index) != expected:
            audit.pending.append(f"{name}: {len(expected - set(index))} missing cells")
    info["result_cells"], info["score_cells"] = len(results), len(scores)
    report = read(output / "report.json")
    for name in ("results", "scores"):
        audit.check(
            file_digest(output / (name + ".jsonl")) == report["source"][name + "_sha256"],
            "report_source_hash",
            name,
        )
    if set(results) != expected or set(scores) != expected:
        return audit.finish(info)
    source_module = (runtime / "src/agents_memory/evimem_coverage_revision.py").read_text()
    planner_prompt = load_literal(source_module, "PLANNER_INSTRUCTIONS")
    proposer_prompt = load_literal(source_module, "PROPOSER_INSTRUCTIONS")
    evaluation_source = (runtime / "src/agents_memory/evaluation.py").read_text()
    refusal_markers = load_literal(evaluation_source, "REFUSAL_MARKERS")
    statistics, route_counts = {}, Counter()
    stage_checkpoints = {}
    for path in (output / "stages_budget_3").glob("*.json"):
        saved = read(path)
        stage_identity = saved["identity"]
        stage_key = (stage_identity["case_id"], stage_identity["stage"])
        audit.check(
            saved["identity_sha256"] == digest(stage_identity),
            "stage_identity_hash",
            str(stage_key),
        )
        audit.check(
            saved["value_sha256"] == digest(saved["value"]), "stage_value_hash", str(stage_key)
        )
        audit.check(stage_identity["run_sha256"] == run_sha, "stage_run_identity", str(stage_key))
        audit.check(stage_key not in stage_checkpoints, "unique_stage_checkpoint", str(stage_key))
        stage_checkpoints[stage_key] = saved["value"]
    for cid in cases:
        group = {arm: results[(cid, arm, 3)] for arm in ARMS}
        upstream = read(output / "upstream" / (cid + ".json"))
        audit.check(
            upstream["identity_sha256"] == digest([run_sha, inputs[cid]]),
            "upstream_input_hash",
            cid,
        )
        audit.check(
            upstream["value_sha256"] == digest(upstream["value"]), "upstream_value_hash", cid
        )
        audit.check(
            group["SC"]["answer"] == upstream["value"]["SC"]
            and group["PG"]["answer"] == upstream["value"]["PG"],
            "common_upstream_answers",
            cid,
        )
        raw, catalog = raw_context(inputs[cid], upstream["value"]["review_session_ids"])
        question = inputs[cid]["question"]
        if inputs[cid].get("question_date"):
            question += "\nQuestion date: " + inputs[cid]["question_date"]
        common = {
            "question_sha256": digest(question),
            "SC_sha256": digest(group["SC"]["answer"]),
            "PG_sha256": digest(group["PG"]["answer"]),
            "evidence_sha256": digest(raw),
        }
        shared = defaultdict(list)
        for arm, result in group.items():
            key = (cid, arm, 3)
            score = scores[key]
            audit.check(result["group_id"] == inputs[cid]["group_id"], "group_identity", str(key))
            audit.check(
                result["answer_sha256"] == score["answer_sha256"] == digest(result["answer"]),
                "score_answer_binding",
                str(key),
            )
            diag = result["diagnostics"]
            audit.check(
                all(diag["input_identity"].get(k) == v for k, v in common.items()),
                "same_inference_input_hashes",
                str(key),
            )
            calls = result["reader_usage"]["calls"]
            cap = {"SC": 0, "PG": 0, "COVERAGE_NO_PLAN": 2, "COVERAGE_NO_AR": 2}.get(arm, 3)
            audit.check(type(calls) is int and 0 <= calls <= cap, "arm_call_cap", str(key))
            records = [
                record
                for stage in result["stages"]
                for record in diag["stage_diagnostics"][stage]["request_records"]
            ]
            audit.check(
                len(records) == calls == diag["logical_calls"], "arm_logical_calls", str(key)
            )
            traced = []
            for record in records:
                trace_key = (cid, "budget_3/" + record["stage"])
                audit.check(
                    trace_key in logical and trace_key in request_traces,
                    "arm_trace_binding",
                    str(trace_key),
                )
                if trace_key in logical:
                    traced.append(logical[trace_key])
                if trace_key in request_traces:
                    response = request_traces[trace_key]["response"]
                    audit.check(
                        record["response_text"] == response["choices"][0]["message"]["content"],
                        "stage_response_text",
                        str(trace_key),
                    )
            actual_usage = summarize_usage(traced)
            for count in ("calls", *COUNTS, "elapsed_seconds"):
                audit.equal_number(
                    result["reader_usage"][count],
                    actual_usage[count],
                    "arm_trace_usage",
                    str((key, count)),
                )
            audit.check(
                result["reader_usage"]["usage_complete"] == actual_usage["usage_complete"],
                "arm_usage_known",
                str(key),
            )
            for stage in ("COVERAGE/AR", "COVERAGE/PLAN"):
                if stage in diag.get("stage_diagnostics", {}):
                    shared[stage].append(diag["stage_diagnostics"][stage])
            pred_tokens = set(re.findall(r"\w+", result["answer"].lower()))
            truth = targets[cid]["reference"]
            truth_tokens = set(re.findall(r"\w+", str(truth).lower()))
            refuses = any(marker in result["answer"].lower() for marker in refusal_markers)
            f1 = (
                2 * len(pred_tokens & truth_tokens) / (len(pred_tokens) + len(truth_tokens))
                if truth_tokens
                else float(not pred_tokens or refuses)
            )
            audit.equal_number(score["metrics"]["f1"], f1, "independent_question_f1", str(key))
            audit.check(
                set(score["metrics"]) == set(METRICS[:-1])
                and all(
                    type(score["metrics"][m]) is int and score["metrics"][m] in (0, 1)
                    for m in METRICS[1:4]
                ),
                "score_metric_schema",
                str(key),
            )
            judge_key = digest(
                [
                    cid,
                    question,
                    targets[cid],
                    result["answer"],
                    identity["judge_model"],
                    identity["benchmark"],
                ]
            )
            if score["protocol"]["judge_called"]:
                trace = request_traces.get((cid, "JUDGE/" + judge_key))
                audit.check(trace is not None, "judge_trace_binding", str(key))
                if trace:
                    text = trace["request"]["messages"][0]["content"]
                    audit.check(
                        hashlib.sha256(text.encode()).hexdigest()
                        == score["protocol"]["prompt_sha256"],
                        "judge_prompt_hash",
                        str(key),
                    )
                    judged = json.loads(trace["response"]["choices"][0]["message"]["content"])
                    audit.check(
                        all(
                            score["metrics"][m] == judged[j]
                            for m, j in (
                                ("judge_accuracy", "accurate"),
                                ("judge_relevance", "relevant"),
                                ("judge_completeness", "complete"),
                            )
                        ),
                        "judge_response_scores",
                        str(key),
                    )
            else:
                audit.check(
                    not truth.strip()
                    and refuses
                    and all(score["metrics"][m] == 1 for m in METRICS[1:4]),
                    "judge_refusal_shortcut",
                    str(key),
                )
        for stage, values in shared.items():
            audit.check(
                len({digest(value) for value in values}) == 1,
                "shared_stage_identical",
                str((cid, stage)),
            )
        coverage_diag = group["COVERAGE"]["diagnostics"]["stage_diagnostics"]
        ar = coverage_diag.get("COVERAGE/AR", {})
        route_counts["AR_active" if ar.get("logical_calls") else "AR_inactive"] += 1
        plan_record = request_traces.get((cid, "budget_3/COVERAGE/PLAN/call_1"))
        plan = coverage_diag.get("COVERAGE/PLAN", {}).get("plan_validation", {}).get("plan")
        if plan_record:
            prompt = plan_record["request"]["messages"][0]["content"]
            audit.check(
                prompt
                == planner_prompt
                + "\n\nINPUT\n"
                + json.dumps({"question": question, "original_records": raw}, ensure_ascii=False),
                "question_source_only_planner",
                cid,
            )
        expected_stages = {
            "COVERAGE": "EDIT",
            "COVERAGE_NO_PLAN": "NO_PLAN_EDIT",
            "COVERAGE_NO_SOURCE_TEXT": "NO_SOURCE_TEXT_EDIT",
            "COVERAGE_NO_AR": "NO_AR_EDIT",
        }
        for arm, suffix in expected_stages.items():
            stage = "COVERAGE/" + suffix
            trace = request_traces.get((cid, "budget_3/" + stage + "/call_1"))
            if not trace:
                continue
            prompt = trace["request"]["messages"][0]["content"]
            prefix = proposer_prompt + "\n\nINPUT\n"
            audit.check(prompt.startswith(prefix), "frozen_editor_instruction", str((cid, arm)))
            payload = json.loads(prompt[len(prefix) :])
            expected_payload = {"question": question, "previous_SC_answer": group["SC"]["answer"]}
            # The AR final answer is recorded by the upstream component checkpoint.
            ar_candidate = group["PG"]["answer"]
            ar_stage = stage_checkpoints.get((cid, "COVERAGE/AR"))
            if ar_stage is not None:
                ar_candidate = ar_stage["answer"]
            expected_payload["current_answer"] = (
                group["PG"]["answer"] if arm == "COVERAGE_NO_AR" else ar_candidate
            )
            if arm != "COVERAGE_NO_PLAN":
                expected_payload["coverage_plan"] = plan
            if arm != "COVERAGE_NO_SOURCE_TEXT":
                expected_payload["original_records"] = raw
                if arm != "COVERAGE_NO_PLAN":
                    expected_payload["resolved_sources"] = {
                        facet["id"]: [catalog[sid] for sid in facet["evidence_ids"]]
                        for facet in plan["facets"]
                    }
            audit.check(
                payload == expected_payload, "exact_component_editor_payload", str((cid, arm))
            )
            stage_diag = group[arm]["diagnostics"]["stage_diagnostics"][stage]
            route_counts[arm + "/" + stage_diag["status"]] += 1
    groups = [inputs[cid]["group_id"] for cid in cases]
    report_budget = report["by_budget"]["3"]
    for arm in ARMS:
        statistics[arm] = {}
        for metric in METRICS:
            values = [score_value(scores[(cid, arm, 3)], metric) for cid in cases]
            value = estimate(groups, values, metric)
            statistics[arm][metric] = value
            audit.equal_number(
                value,
                report_budget["arms"][arm]["metrics"][metric]["value_percent"],
                "aggregate_metric",
                str((arm, metric)),
            )
        calls = sum(results[(cid, arm, 3)]["reader_usage"]["calls"] for cid in cases)
        statistics[arm]["additional_calls"] = calls
        audit.equal_number(
            calls,
            report_budget["arms"][arm]["incremental_reader_usage"]["totals"]["calls"],
            "aggregate_calls",
            arm,
        )
    boot = report["protocol"]["bootstrap"]
    audit.check(
        boot["draws"] == config["bootstrap_draws"] and boot["seed"] == 20261104,
        "registered_bootstrap",
    )
    comparisons = {}
    for section in ("comparisons_vs_pg", "final_vs_baselines"):
        for name, comparison in report_budget[section].items():
            baseline, candidate = comparison["baseline"], comparison["candidate"]
            output_key = baseline + " -> " + candidate
            if output_key in comparisons:
                continue
            comparisons[output_key] = {}
            for metric in METRICS:
                delta = statistics[candidate][metric] - statistics[baseline][metric]
                deltas = [
                    score_value(scores[(cid, candidate, 3)], metric)
                    - score_value(scores[(cid, baseline, 3)], metric)
                    for cid in cases
                ]
                seed_text = f"{boot['seed']}|3|{baseline}|{candidate}|{metric}".encode()
                seed = int.from_bytes(hashlib.sha256(seed_text).digest()[:8], "big")
                interval = weighted_bootstrap(groups, deltas, metric, boot["draws"], seed)
                expected_metric = comparison["metrics"][metric]
                audit.equal_number(
                    delta, expected_metric["delta_pp"], "paired_delta", str((output_key, metric))
                )
                reported_ci = expected_metric["ci95_pp"]
                audit.check(
                    (interval is None and reported_ci is None)
                    or (
                        interval is not None
                        and reported_ci is not None
                        and len(reported_ci) == 2
                        and np.allclose(interval, reported_ci, rtol=1e-10, atol=1e-8)
                    ),
                    "independent_bootstrap_ci",
                    str((output_key, metric)),
                )
                comparisons[output_key][metric] = {"delta_pp": delta, "ci95_pp": interval}
    info.update(
        arm_statistics=statistics,
        paired_comparisons=comparisons,
        bootstrap=boot,
        observed_path_counts=dict(route_counts),
        scope="Source provenance/legal edits do not certify semantic entailment; development experiment.",
    )
    if report.get("status") != "complete":
        audit.pending.append("Report does not yet claim complete coverage")
    return audit.finish(info)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Separate audit JSON; frozen campaign files are never overwritten",
    )
    args = parser.parse_args(argv)
    output = args.output.resolve()
    campaign = args.campaign.resolve()
    if output == campaign or output.is_relative_to(campaign):
        parser.error("Audit output must be outside the frozen campaign directory")
    try:
        result = audit_campaign(campaign)
    except (KeyError, ValueError, TypeError, OSError, IndexError) as exc:
        result = {
            "status": "failed",
            "campaign": str(campaign),
            "structural_error_type": type(exc).__name__,
            "auditor_sha256": file_digest(__file__),
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {
                "status": result["status"],
                "output": str(output),
                "checks_performed": result.get("checks_performed", 0),
                "failures": len(result.get("failures", [])),
                "pending": result.get("pending", []),
            },
            ensure_ascii=False,
        )
    )
    return 1 if result["status"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
