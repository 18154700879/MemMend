#!/usr/bin/env python3
"""Offline V2 input adaptation of the unchanged blind factorial analysis.

Only a separate artifact directory is written. All statistical functions and
the original predeclared plan are reused from a hash-pinned private module.
"""

from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import audit_evimem_edit_blind_v2 as blind  # noqa: E402

STUDY = "source_edit_blind_factorial_analysis_v2"
ORIGINAL = ROOT / "scripts/summarize_evimem_edit_blind_factorial.py"
ORIGINAL_SHA256 = "18df38e18215fa5cf65c1b959f5a5270a6ebd650d8702ebbc49270dae44e3a52"
V2_SCRIPT_SHA256 = "7b611303c051fccf27b207235d037f08b155b5fa857ae98859324ab384b71478"
V2_PROTOCOL_SHA256 = "0ba75ffc58c7422f3d6f116209dec9e2ed7e0d35b85de16149370ea5e01851fe"
BINDING = ROOT / "experiments/evimem_edit_blind_factorial_v2_binding_20261111.json"
BINDING_SHA256 = "c3a7280237b8a4924f43adac9050b049a96817a0d5014ccdd13f27937f855fe4"
STAGES = ("BLIND_AUDIT_V2/attempt_1", "BLIND_AUDIT_V2/attempt_2")


def _load_engine():
    if blind.file_sha(ORIGINAL) != ORIGINAL_SHA256:
        raise ValueError("Frozen V1 statistical implementation changed")
    spec = importlib.util.spec_from_file_location("_frozen_factorial_statistics_for_v2", ORIGINAL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.blind = blind
    return module


engine = _load_engine()
PLAN, PLAN_SHA256 = engine.PLAN, engine.PLAN_SHA256
Inspector, IntegrityError = engine.Inspector, engine.IntegrityError
COUNTS = engine.COUNTS


def independent_schema(packet):
    """Reconstruct native constraints separately from the production builder."""
    def obj(properties):
        return {"type": "object", "properties": properties,
                "required": list(properties), "additionalProperties": False}

    def claims(novel, maximum):
        entry = obj({
            "text": {"type": "string"},
            "verdict": {"type": "string", "enum": (
                ["supported", "unsupported", "uncertain"] if novel
                else ["unsupported", "uncertain"]
            )},
            "source_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 12},
            "reason": {"type": "string"},
        })
        return {"type": "array", "items": entry, "maxItems": maximum}

    answers = {row["label"]: row["text"] for row in packet["answers"]}
    baseline = packet["baseline_label"]
    if set(answers) != set("ABCDE") or len(packet["answers"]) != 5 or baseline not in answers:
        raise IntegrityError("independent_schema_packet_shape")
    entries = {}
    for label in "ABCDE":
        same = answers[label] == answers[baseline]
        preservation = (["baseline"] if label == baseline else ["yes"] if same
                        else ["yes", "no", "uncertain"])
        entries[label] = obj({
            "label": {"type": "string", "enum": [label]},
            "factual_support": {"type": "string", "enum": [
                "supported", "unsupported", "uncertain", "no_factual_claim",
            ]},
            "answer_sufficiency": {"type": "string", "enum": [
                "sufficient", "insufficient", "uncertain",
            ]},
            "preserves_baseline_supported_information": {
                "type": "string", "enum": preservation,
            },
            "missing_required_information": {"type": "string"},
            "unsupported_or_uncertain_claims": claims(False, 80),
            "new_or_changed_claims": claims(True, 0 if same else 80),
        })
    return obj({"assessments": obj(entries)})


def independent_request(packet, prompt):
    return {
        "model": "gpt-5.2", "messages": [{"role": "user", "content": prompt}],
        "max_completion_tokens": 4096, "reasoning_effort": "none",
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "blind_assessments_v2", "strict": True,
            "schema": independent_schema(packet),
        }},
    }


def verify_traces(directory, attachment, packets, mappings, complete, protocol, check):
    """Check every logical/physical/cache binding against the exact V2 request."""
    identity, judge = attachment["identity_sha256"], protocol["judge"]
    packet_map = {p["packet_id"]: p for p in packets}
    physical, logical, requests, errors, physical_by_id = [], {}, {}, [], {}
    for kind in ("physical_traces", "logical_traces"):
        for path in sorted((directory / kind).rglob("*.json")):
            row = check.read(path)
            saved_hash = row.pop("record_sha256", None)
            check.check(saved_hash == blind.content_hash(row), "trace_content_hash")
            check.check(row["identity_sha256"] == identity, "trace_audit_identity")
            md = row["metadata"]
            pid, stage = md["case_id"], md["stage"]
            check.check(pid in packet_map and stage in STAGES, "v2_trace_packet_stage")
            check.check(md == {
                "case_id": pid, "question_id": pid, "stage": stage,
                "expected_response_model": judge["expected_response_model"],
            }, "trace_metadata")
            check.check(row["model"] == judge["model"], "trace_model")
            check.check(row["status"] in {"complete", "error"}, "trace_status")
            check.check(type(row["usage"]["usage_complete"]) is bool and all(
                type(row["usage"][key]) is int and row["usage"][key] >= 0 for key in COUNTS
            ), "trace_usage_schema")
            if kind == "physical_traces":
                aid = row["attempt_id"]
                check.check(aid not in physical_by_id, "unique_physical_attempt")
                physical_by_id[aid] = row
                physical.append(row)
                check.check(row["reasoning_effort"] == judge["reasoning_effort"]
                            and row["max_output_tokens"] == judge["max_output_tokens"],
                            "physical_parameters")
                if row["status"] == "complete":
                    check.check(row["response_model"] == judge["expected_response_model"],
                                "physical_snapshot")
                expected_name = f"{aid}.json"
            else:
                key = (pid, stage)
                check.check(key not in logical and row["status"] == "complete",
                            "unique_logical_stage")
                logical[key] = row
                expected_name = f"{row['cache_key_sha256']}.json"
            check.check(path == directory / kind / blind.content_hash(pid)
                        / blind.content_hash(stage) / expected_name, "canonical_trace_path")
    for path in sorted((directory / "request_traces").rglob("*.json.gz")):
        row = check.read(path)
        md = row["metadata"]
        key = (md["case_id"], md["stage"])
        check.check(key[0] in packet_map and key[1] in STAGES, "v2_request_packet_stage")
        check.check(row["identity_sha256"] == identity, "request_audit_identity")
        check.check(row["request_sha256"] == blind.content_hash([identity, row["request"]]),
                    "request_hash")
        check.check(row["cache_key_sha256"] == blind.content_hash([row["request_sha256"], md]),
                    "cache_key_hash")
        if row["status"] == "error":
            errors.append(row)
            continue
        check.check(row["status"] == "complete" and key not in requests, "unique_cached_request")
        check.check(path == directory / "request_traces" / f"{row['cache_key_sha256']}.json.gz",
                    "canonical_cache_path")
        check.check(row["response_sha256"] == blind.content_hash(row["response"]), "response_hash")
        response = row["response"]
        check.check(response["model"] == judge["expected_response_model"]
                    and len(response["choices"]) == 1
                    and response["choices"][0]["finish_reason"] == "stop"
                    and not response["choices"][0]["message"].get("refusal")
                    and isinstance(response["choices"][0]["message"].get("content"), str),
                    "cached_response_contract")
        requests[key] = row
    check.check(set(requests) == set(logical), "all_logical_requests_cached")
    expected_keys = set()
    for pid, checkpoint in complete.items():
        attempt_count = checkpoint["schema_attempt"]
        check.check(type(attempt_count) is int and 1 <= attempt_count <= 2, "schema_attempt_cap")
        packet = packet_map[pid]
        check.check(checkpoint.get("schema_version") == 2
                    and checkpoint.get("study") == blind.RUN_STUDY, "v2_checkpoint_identity")
        check.check(checkpoint["response_schema_sha256"] == blind.content_hash(
            independent_schema(packet)), "checkpoint_independent_schema_hash")
        prompt = original_prompt = blind.render_prompt(packet)
        for attempt in range(1, attempt_count + 1):
            key = (pid, STAGES[attempt - 1])
            expected_keys.add(key)
            check.check(key in requests, "checkpoint_cached_request")
            trace = requests[key]
            check.check(trace["request"] == independent_request(packet, prompt),
                        "exact_v2_native_schema_request")
            text = trace["response"]["choices"][0]["message"]["content"]
            try:
                validated = blind.validate_judgment(text, packet, set(mappings[pid]["source_ids"]))
            except blind.AuditResponseError as exc:
                check.check(attempt < attempt_count, "final_judgment_valid")
                prompt = original_prompt + (
                    "\n\nFORMAT VALIDATION FEEDBACK (repair the JSON response only): "
                    + str(exc) + "\nReturn all five assessments again."
                )
            else:
                check.check(attempt == attempt_count, "retry_only_after_schema_error")
                check.check(validated == checkpoint["judgment"], "checkpoint_response_binding")
                check.check(checkpoint["response_sha256"] == blind.content_hash(text)
                            and checkpoint["prompt_sha256"] == blind.content_hash(prompt),
                            "checkpoint_prompt_response_hash")
    check.check(set(requests) == expected_keys, "no_extra_logical_requests")
    for key, row in logical.items():
        original = physical_by_id.get(row["source_physical_attempt_id"])
        check.check(original is not None and original["status"] == "complete",
                    "logical_physical_origin")
        for field in ("metadata", "request_sha256", "cache_key_sha256", "response_sha256",
                      "usage", "elapsed_seconds"):
            check.check(row[field] == original[field], "logical_origin_content")
        for field in ("metadata", "request_sha256", "cache_key_sha256", "response_sha256"):
            check.check(row[field] == requests[key][field], "logical_cached_content")
    failures = [row for row in physical if row["status"] == "error"]
    for row in physical:
        key = (row["metadata"]["case_id"], row["metadata"]["stage"])
        check.check(key in requests, "physical_final_request")
        for field in ("metadata", "request_sha256", "cache_key_sha256"):
            check.check(row[field] == requests[key][field], "physical_exact_request_binding")
    check.check(Counter(row["cache_key_sha256"] for row in errors)
                == Counter(row["cache_key_sha256"] for row in failures),
                "physical_error_trace_counts")
    for row in errors:
        key = (row["metadata"]["case_id"], row["metadata"]["stage"])
        check.check(key in requests and row["request"] == requests[key]["request"]
                    and row["metadata"] == requests[key]["metadata"], "error_exact_v2_request")
    check.check({row["attempt_id"] for row in physical if row["status"] == "complete"}
                == {row["source_physical_attempt_id"] for row in logical.values()},
                "no_discarded_complete_v2_responses")
    return {
        "logical_successful_requests": engine.safe_usage(list(logical.values())),
        "physical_all_attempts": engine.safe_usage(physical),
        "physical_successes": engine.safe_usage([r for r in physical if r["status"] == "complete"]),
        "physical_failures": engine.safe_usage(failures), "completed_judgments": len(complete),
        "judgments_using_schema_retry": sum(
            row["schema_attempt"] == 2 for row in complete.values()),
        "failed_physical_attempts": len(failures),
        "scope": ("V2 physical errors and schema retries retained; unknown token totals null. "
                  "V1 and synthetic smoke costs excluded and accounted separately."),
    }


engine.verify_traces = verify_traces


def analyze(directory, plan_path=PLAN, protocol_path=blind.DEFAULT_PROTOCOL, binding_path=BINDING):
    frozen = {
        ORIGINAL: ORIGINAL_SHA256, Path(blind.__file__): V2_SCRIPT_SHA256,
        Path(blind.v1.__file__): blind.V1_SCRIPT_SHA256, Path(protocol_path): V2_PROTOCOL_SHA256,
        Path(binding_path): BINDING_SHA256, Path(plan_path): PLAN_SHA256,
    }
    for path, sha in frozen.items():
        if blind.file_sha(path) != sha:
            raise IntegrityError("frozen_v2_analysis_dependency_hash")
    binding = json.loads(Path(binding_path).read_text())
    if (binding["study"] != STUDY or binding["original_analysis_plan_sha256"] != PLAN_SHA256
            or binding["original_analysis_script_sha256"] != ORIGINAL_SHA256
            or binding["v2_protocol_sha256"] != V2_PROTOCOL_SHA256
            or binding["v2_audit_script_sha256"] != V2_SCRIPT_SHA256):
        raise IntegrityError("v2_analysis_binding_identity")
    own_sha = blind.file_sha(Path(__file__))
    directory = Path(directory).resolve()
    lock_path = directory / ".audit.lock"
    if lock_path.exists():
        with lock_path.open("r") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            report = engine.analyze(directory, plan_path, protocol_path)
    else:
        report = engine.analyze(directory, plan_path, protocol_path)
    for path, sha in frozen.items():
        if blind.file_sha(path) != sha:
            raise IntegrityError("stable_v2_analysis_dependency_snapshot")
    if blind.file_sha(Path(__file__)) != own_sha:
        raise IntegrityError("stable_v2_analyzer_snapshot")
    report.update(study=STUDY, schema_version=2, analysis_binding_sha256=BINDING_SHA256,
                  v2_protocol_sha256=V2_PROTOCOL_SHA256, v2_audit_script_sha256=V2_SCRIPT_SHA256,
                  uniform_rejudge=True, imported_v1_judgments=0,
                  original_analysis_study=engine.STUDY,
                  original_analysis_script_sha256=ORIGINAL_SHA256,
                  analysis_script_sha256=own_sha)
    if report["status"] == "complete":
        report["integrity"]["file_sha256"].update({
            str(p.resolve()): sha for p, sha in frozen.items()})
        report["integrity"]["file_sha256"][str(Path(__file__).resolve())] = own_sha
    return report


def output_path_checked(output, source):
    output, source = Path(output).resolve(), Path(source).resolve()
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Output must be separate from the audit inputs")
    if output.is_relative_to(ROOT / "data") or any(
        path.name == "runtime" or (path / "campaign.json").exists()
        for path in (output, *output.parents)
    ):
        raise ValueError("Output cannot be inside data, a frozen campaign, or its runtime")
    if output.exists():
        if not output.is_dir():
            raise ValueError("Output must be an artifact directory")
        if any(output.iterdir()):
            try:
                existing = json.loads((output / "summary.json").read_text())
            except (OSError, ValueError):
                raise ValueError("Nonempty output lacks a V2 analysis identity") from None
            if (existing.get("study") != STUDY
                    or existing.get("analysis_plan_sha256") != PLAN_SHA256
                    or existing.get("analysis_binding_sha256") != BINDING_SHA256
                    or existing.get("audit_input") != str(source)):
                raise ValueError("Output contains a different artifact or audit analysis")
    return output


def markdown(report):
    return "Uniform V2 blind audit; frozen original statistical plan.\n\n" + engine.markdown(report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--analysis-plan", type=Path, default=PLAN)
    parser.add_argument("--protocol", type=Path, default=blind.DEFAULT_PROTOCOL)
    parser.add_argument("--binding", type=Path, default=BINDING)
    args = parser.parse_args(argv)
    output = output_path_checked(args.output_dir, args.audit_dir)
    report = analyze(args.audit_dir, args.analysis_plan, args.protocol, args.binding)
    output.mkdir(parents=True, exist_ok=True)
    blind.atomic_write_json(output / "summary.json", report)
    (output / "SUMMARY.md").write_text(markdown(report), encoding="utf-8")
    print(json.dumps({"status": report["status"], "output": str(output),
                      "analysis_plan_sha256": report["analysis_plan_sha256"],
                      "analysis_binding_sha256": report["analysis_binding_sha256"]}))
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
