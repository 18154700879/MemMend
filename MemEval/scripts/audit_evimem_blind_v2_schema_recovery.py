#!/usr/bin/env python3
"""Independent read-only audit of bounded blind-Judge physical schema recovery.

V2 adaptation: independent native schema, maximum three extra attempts.
No recovery helper is imported. This checks its external evidence using the
unchanged, hash-pinned blind rubric/validator, then leaves normal six-arm and
blind-factorial summaries untouched. Outputs must be outside the live audit.
"""

from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import json
import re
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

import audit_evimem_edit_blind_v2 as blind
from summarize_evimem_edit_blind_factorial_v2 import independent_request

ROOT = Path(__file__).resolve().parents[1]
STUDY = "evimem_blind_v2_schema_recovery_v1"
POLICY = ROOT / "experiments/evimem_blind_v2_schema_recovery_amendment_20261111.json"
POLICY_SHA = "616e6b2b35cafe42699e9ee6663ffb339cde3f56a655460c8d29056b79f871be"
AUDIT_SHA = "7b611303c051fccf27b207235d037f08b155b5fa857ae98859324ab384b71478"
SCHEMA_BUILDER_SHA = "0433f001ec55a52b9e864feb6e5060f6c9e322763bd708d5e21a7030f8f71234"
HELPER_SHA = "8f8a616f7fe6906b345f82cb4707fe1e2e5eaff10e75807fa0099a2575d04fbb"
MAX_ADDITIONAL = 3
STAGES = ("BLIND_AUDIT_V2/attempt_1", "BLIND_AUDIT_V2/attempt_2")
COUNTS = ("input_tokens", "output_tokens", "reasoning_tokens")
SOURCE_FILES = (
    "scripts/audit_evimem_edit_blind.py", "scripts/audit_evimem_edit_blind_v2.py",
    "scripts/recover_evimem_reader_schema.py",
    "scripts/recover_evimem_blind_v2_schema.py", "src/agents_memory/checkpoint.py",
    "src/agents_memory/evimem_validation_transport.py",
    "src/agents_memory/evimem_validation_upstream.py", "src/agents_memory/gateway.py",
    "src/agents_memory/propmem_premise.py", "src/agents_memory/propmem_profiles.py",
    "src/agents_memory/cross_model_transport.py",
)


class IntegrityError(ValueError):
    pass


class Inspector:
    def __init__(self):
        self.files = {}
        self.counts = Counter()

    def require(self, okay, label):
        self.counts[label] += 1
        if not okay:
            raise IntegrityError(label)

    def bind(self, path, expected=None):
        path = Path(path).resolve()
        self.require(path.is_file(), "evidence_file_missing")
        actual = blind.file_sha(path)
        self.require(expected is None or actual == expected, "evidence_file_hash")
        if str(path) in self.files:
            self.require(self.files[str(path)] == actual, "stable_evidence_file")
        self.files[str(path)] = actual
        return actual

    def read(self, path, *, record=False):
        self.bind(path)
        if Path(path).suffix == ".gz":
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                value = json.load(stream)
        else:
            value = json.loads(Path(path).read_text())
        if record:
            self.require(value.get("record_sha256") == blind.content_hash({
                k: v for k, v in value.items() if k != "record_sha256"
            }), "record_content_hash")
        return value

    def recovery_record(self, path):
        value = self.read(path, record=True)
        self.require(value["schema_version"] == 1 and value["study"] == STUDY,
                     "recovery_record_identity")
        return value


def usage(rows):
    known = all(row["usage"]["usage_complete"] for row in rows)
    observed = {key: sum(row["usage"][key] for row in rows) for key in COUNTS}
    return {"calls": len(rows), "usage_complete": known,
            **{key: value if known else None for key, value in observed.items()},
            "observed_partial_token_sums": observed,
            "requests_without_complete_usage": sum(not r["usage"]["usage_complete"] for r in rows)}


def invalid_reason(trace, packet, mapping):
    text = trace["response"]["choices"][0]["message"]["content"]
    try:
        blind.validate_judgment(text, packet, set(mapping["source_ids"]))
    except blind.AuditResponseError as exc:
        return str(exc)
    return None


def contract(identity, pid, stage, prompt, packet):
    request = independent_request(packet, prompt)
    md = {"question_id": pid, "case_id": pid, "stage": stage,
          "expected_response_model": "gpt-5.2-2025-12-11"}
    request_sha = blind.content_hash([identity, request])
    key = blind.content_hash([request_sha, md])
    return request, md, request_sha, key


def paths(pid, stage, key, physical_id):
    return {
        "request": f"request_traces/{key}.json.gz",
        "logical": f"logical_traces/{blind.content_hash(pid)}/{blind.content_hash(stage)}/"
                   f"{key}.json",
        "physical": f"physical_traces/{blind.content_hash(pid)}/{blind.content_hash(stage)}/"
                    f"{physical_id}.json",
    }


def check_triplet(check, trace, logical, physical, identity, request, md, request_sha, key):
    check.require(trace["schema_version"] == 1 and trace["status"] == "complete"
                  and trace["identity_sha256"] == identity and trace["request"] == request
                  and trace["metadata"] == md and trace["request_sha256"] == request_sha
                  and trace["cache_key_sha256"] == key
                  and trace["response_sha256"] == blind.content_hash(trace["response"]),
                  "exact_cached_contract")
    response = trace["response"]
    check.require(response["model"] == md["expected_response_model"]
                  and len(response["choices"]) == 1
                  and response["choices"][0]["finish_reason"] == "stop"
                  and isinstance(response["choices"][0]["message"]["content"], str)
                  and not response["choices"][0]["message"].get("refusal"),
                  "complete_cached_response")
    check.require(logical["status"] == physical["status"] == "complete"
                  and logical["source_physical_attempt_id"] == physical["attempt_id"],
                  "logical_physical_origin")
    for field in ("identity_sha256", "metadata", "request_sha256", "cache_key_sha256",
                  "response_sha256"):
        check.require(trace[field] == logical[field] == physical[field], "three_way_binding")
    for field in ("usage", "elapsed_seconds", "model"):
        check.require(logical[field] == physical[field], "logical_physical_usage")


def _analyze(directory, protocol_path, check):
    check.bind(POLICY, POLICY_SHA)
    check.bind(Path(blind.__file__), AUDIT_SHA)
    policy = check.read(POLICY)
    check.bind(ROOT / "scripts/summarize_evimem_edit_blind_factorial_v2.py", SCHEMA_BUILDER_SHA)
    check.bind(ROOT / "scripts/recover_evimem_blind_v2_schema.py", HELPER_SHA)
    check.bind(protocol_path, policy["source_protocol_sha256"])
    check.bind(ROOT / "scripts/recover_evimem_reader_schema.py",
               policy["source_recovery_engine_sha256"])
    check.require(policy["bounds"]["max_additional_physical_attempts_per_attempt_2_cache"] == 3
                  and policy["bounds"]["transport_failures_consume_limit"]
                  and policy["bounds"]["stop_at_first_schema_valid_response"], "fixed_retry_policy")
    attachment, packet_rows, mappings, protocol = blind._load_attachment(directory, protocol_path)
    judge = protocol["judge"]
    check.require((judge["model"], judge["expected_response_model"], judge["reasoning_effort"],
                   judge["max_output_tokens"], judge["max_schema_retries"])
                  == ("gpt-5.2", "gpt-5.2-2025-12-11", "none", 4096, 1), "frozen_judge_contract")
    identity = attachment["identity_sha256"]
    packets = {p["packet_id"]: p for p in packet_rows}
    basic_files = [directory / name for name in (
        "attachment.json", "v1_attachment.json", "sample.json", "blind_packets.jsonl",
        "private_mapping.jsonl"
    )] + [protocol_path, *[ROOT / name for name in SOURCE_FILES]]
    frozen_base = {str(p.resolve()): check.bind(p) for p in basic_files}
    physical, physical_paths = {}, {}
    for path in sorted((directory / "physical_traces").rglob("*.json")):
        row = check.read(path, record=True)
        pid, stage = row["metadata"]["case_id"], row["metadata"]["stage"]
        aid = row["attempt_id"]
        check.require(aid not in physical and pid in packets and stage in STAGES,
                      "physical_packet_stage_identity")
        check.require(path == directory / paths(pid, stage, row["cache_key_sha256"], aid)[
            "physical"
        ], "canonical_physical_path")
        check.require(row["identity_sha256"] == identity and row["model"] == "gpt-5.2"
                      and row["reasoning_effort"] == "none" and row["max_output_tokens"] == 4096
                      and row["status"] in {"complete", "error"}, "physical_request_parameters")
        if row["status"] == "complete":
            check.require(row["response_model"] == judge["expected_response_model"],
                          "physical_response_snapshot")
        physical[aid], physical_paths[aid] = row, path
    errors = {}
    for path in sorted((directory / "request_traces/errors").glob("*.json.gz")):
        trace = check.read(path)
        check.require(trace["status"] == "error", "error_trace_status")
        errors[path] = trace
    root = directory / "blind_v2_schema_recovery_v1"
    folders = sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else []
    events, archived_rows, additional_rows, planned_keys = [], [], [], set()
    for folder in folders:
        key = folder.name
        check.require(re.fullmatch(r"[0-9a-f]{64}", key) is not None, "canonical_recovery_folder")
        plan = check.recovery_record(folder / "plan.json")
        plan_sha = check.bind(folder / "plan.json")
        status = check.recovery_record(folder / "status.json")
        check.require(status["status"] == "recovered", "recovery_not_complete")
        rid = plan["identity"]
        pid = rid["case_id"]
        check.require(pid in packets and rid["run_identity_sha256"] == identity
                      and rid["stage"] == STAGES[1] and rid["cache_key_sha256"] == key
                      and plan["identity_sha256"] == blind.content_hash(rid), "plan_identity")
        check.require(plan["status"] == "declared" and plan["policy_sha256"] == POLICY_SHA
                      and plan["max_additional_physical_attempts"] == MAX_ADDITIONAL
                      and plan["tool_sha256"] == frozen_base[str(
                          (ROOT / "scripts/recover_evimem_blind_v2_schema.py").resolve())],
                      "declared_recovery_policy")
        packet, mapping = packets[pid], mappings[pid]
        check.require(plan["packet_sha256"] == blind.content_hash(packet)
                      and plan["mapping_sha256"] == blind.content_hash(mapping)
                      and plan["audit_attachment_sha256"] == frozen_base[str(
                          directory / "attachment.json")], "packet_attachment_binding")
        first = plan["first_attempt"]
        first_contract = contract(identity, pid, STAGES[0], blind.render_prompt(packet), packet)
        first_paths = paths(pid, STAGES[0], first_contract[3], first["source_physical_attempt_id"])
        check.require(first["original_paths"] == first_paths, "first_attempt_paths")
        for name, relative in first_paths.items():
            check.bind(directory / relative, first["file_sha256"][name])
        first_trace = check.read(directory / first_paths["request"])
        first_logical = check.read(directory / first_paths["logical"], record=True)
        first_physical = physical[first["source_physical_attempt_id"]]
        check_triplet(check, first_trace, first_logical, first_physical, identity, *first_contract)
        reason = invalid_reason(first_trace, packet, mapping)
        check.require(reason is not None and reason == first["invalid_reason"]
                      and first["cache_key_sha256"] == first_contract[3]
                      and first["request_sha256"] == first_contract[2]
                      and first["response_sha256"] == first_trace["response_sha256"],
                      "original_first_attempt_invalid")
        frozen = {**frozen_base, **{str(directory / relative): first["file_sha256"][name]
                                   for name, relative in first_paths.items()}}
        check.require(plan["frozen_files_sha256"] == frozen, "frozen_file_set")
        second_contract = contract(
            identity, pid, STAGES[1],
            blind.v1._retry_prompt(blind.render_prompt(packet), reason), packet,
        )
        request, md, request_sha, actual_key = second_contract
        check.require(actual_key == key and rid == {
            "run_identity_sha256": identity, "case_id": pid, "stage": STAGES[1],
            "request_sha256": request_sha, "cache_key_sha256": key,
            "model": "gpt-5.2", "response_model": "gpt-5.2-2025-12-11",
            "reasoning_effort": "none", "max_output_tokens": 4096,
        }, "frozen_second_attempt_request")
        current = {aid: row for aid, row in physical.items()
                   if row["metadata"]["case_id"] == pid and row["metadata"]["stage"] == STAGES[1]}
        for row in current.values():
            check.require(row["metadata"] == md and row["request_sha256"] == request_sha
                          and row["cache_key_sha256"] == key, "exact_physical_reexecution")
        created = datetime.fromisoformat(plan["created_at"])
        check.require(created.utcoffset() is not None, "timezone_aware_plan")
        prephysical = {
            str(physical_paths[aid].relative_to(directory)): check.bind(physical_paths[aid])
            for aid, row in physical.items() if row["metadata"]["case_id"] == pid
            and datetime.fromisoformat(row["recorded_at"]) <= created
        }
        preerrors = {
            str(path.relative_to(directory)): check.bind(path) for path, row in errors.items()
            if row["metadata"]["case_id"] == pid
            and datetime.fromisoformat(row["recorded_at"]) <= created
        }
        check.require(plan["initial_physical_sha256"] == prephysical,
                      "all_initial_physical_bytes_retained")
        check.require(plan["initial_error_trace_sha256"] == preerrors,
                      "all_initial_error_bytes_retained")
        initial = plan["initial_physical_attempt_ids"]
        check.require(initial == sorted(aid for aid, row in current.items()
                      if datetime.fromisoformat(row["recorded_at"]) <= created),
                      "all_initial_second_attempt_ids")
        initial_id = plan["initial_source_physical_attempt_id"]
        check.require(initial_id in initial
                      and current[initial_id]["response_sha256"] == plan["initial_response_sha256"],
                      "initial_invalid_origin")
        live_paths = paths(pid, STAGES[1], key, initial_id)
        active = check.read(directory / live_paths["request"])
        logical = check.read(directory / live_paths["logical"], record=True)
        active_id = logical["source_physical_attempt_id"]
        check_triplet(check, active, logical, current[active_id], identity, *second_contract)
        check.require(invalid_reason(active, packet, mapping) is None,
                      "active_response_schema_valid")
        archived = {}
        for archive in sorted((folder / "archives").iterdir()):
            aid = archive.name
            check.require(archive.is_dir() and aid in current, "archive_physical_member")
            manifest = check.recovery_record(archive / "manifest.json")
            origin = current[aid]
            expected_paths = paths(pid, STAGES[1], key, aid)
            check.require(manifest["plan_sha256"] == plan_sha
                          and manifest["source_physical_attempt_id"] == aid
                          and manifest["classification"] == "schema_invalid_operational_attempt"
                          and manifest["transport_status"] == origin["status"] == "complete"
                          and manifest["original_paths"] == expected_paths,
                          "archive_classification")
            for field in ("run_identity_sha256", "case_id", "stage", "request_sha256",
                          "cache_key_sha256"):
                check.require(manifest[field] == rid[field], "archive_request_identity")
            for name in ("request.json.gz", "logical.json"):
                check.bind(archive / name, manifest["file_sha256"][name])
            check.bind(directory / expected_paths["physical"],
                       manifest["file_sha256"]["physical_original"])
            old = check.read(archive / "request.json.gz")
            old_logical = check.read(archive / "logical.json", record=True)
            check_triplet(check, old, old_logical, origin, identity, *second_contract)
            why = invalid_reason(old, packet, mapping)
            check.require(why is not None and why == manifest["invalid_reason"]
                          and manifest["response_sha256"] == old["response_sha256"],
                          "independently_invalid_archive")
            archived[aid] = (why, old["response_sha256"])
        check.require(initial_id in archived, "original_invalid_response_archived")
        intents = sorted((folder / "attempts").glob("*.intent.json"))
        outcomes = sorted((folder / "attempts").glob("*.result.json"))
        check.require(1 <= len(intents) <= MAX_ADDITIONAL and len(intents) == len(outcomes),
                      "bounded_complete_attempt_pairs")
        seen, accepted, additional_invalid = set(initial), None, set()
        for ordinal, (ipath, rpath) in enumerate(zip(intents, outcomes, strict=True), 1):
            check.require(ipath.name == f"{ordinal:03d}.intent.json"
                          and rpath.name == f"{ordinal:03d}.result.json", "ordinal_filenames")
            intent, result = check.recovery_record(ipath), check.recovery_record(rpath)
            for value in (intent, result):
                check.require(value["ordinal"] == ordinal and value["plan_sha256"] == plan_sha
                              and value["cache_key_sha256"] == key, "attempt_plan_binding")
            check.require(intent["request_sha256"] == request_sha
                          and intent["before_physical_attempt_ids"] == sorted(seen),
                          "intent_complete_before_set")
            added = result["physical_attempt_ids"]
            check.require(len(added) == 1 and added[0] in current and added[0] not in seen,
                          "one_physical_attempt_per_intent")
            aid, row = added[0], current[added[0]]
            check.require(accepted is None, "stop_at_first_schema_valid_response")
            check.require(created <= datetime.fromisoformat(intent["created_at"])
                          <= datetime.fromisoformat(row["recorded_at"])
                          <= datetime.fromisoformat(result["created_at"]), "attempt_chronology")
            if result["status"] == "transport_error":
                check.require(row["status"] == "error"
                              and result["active_response_sha256"] is None,
                              "transport_error_consumes_bound")
            elif result["status"] == "schema_invalid":
                check.require(aid in archived and result["invalid_reason"] == archived[aid][0]
                              and result["active_response_sha256"] == archived[aid][1],
                              "invalid_retry_archived")
                additional_invalid.add(aid)
            else:
                check.require(result["status"] == "schema_valid" and aid == active_id
                              and result["invalid_reason"] is None
                              and result["active_response_sha256"] == active["response_sha256"],
                              "first_valid_retry_active")
                accepted = aid
            seen.add(aid)
        check.require(accepted is not None and seen == set(current), "all_attempts_accounted")
        check.require(set(archived) == {initial_id, *additional_invalid}, "exact_invalid_archives")
        check.require({aid for aid, row in current.items() if row["status"] == "complete"}
                      == set(archived) | {accepted}, "all_successes_classified")
        check.require(status["plan_sha256"] == plan_sha and status["cache_key_sha256"] == key
                      and status["initial_physical_attempt_ids"] == initial
                      and status["current_physical_attempt_ids"] == sorted(current)
                      and status["additional_physical_attempts"] == len(current) - len(initial),
                      "recovery_terminal_binding")
        actual_usage = usage(list(current.values()))
        for field in ("calls", "usage_complete", *COUNTS, "observed_partial_token_sums"):
            check.require(status["usage"][field] == actual_usage[field], "recovery_usage_binding")
        checkpoint_path = directory / "judge_checkpoints" / f"{pid}.json"
        if checkpoint_path.exists():
            checkpoint = check.read(checkpoint_path)
            check.require(checkpoint["schema_attempt"] == 2, "logical_schema_stage_unchanged")
            blind._checked_judge_checkpoint_transport(
                checkpoint, packet, mapping, attachment, protocol, directory
            )
        archived_rows.extend(current[aid] for aid in archived)
        additional_rows.extend(current[aid] for aid in set(current) - set(initial))
        planned_keys.add(key)
        events.append({"packet_id": pid, "cache_key_sha256": key,
                       "additional_physical_attempts": len(current) - len(initial),
                       "archived_invalid_responses": len(archived),
                       "archived_invalid_physical_attempt_ids": sorted(archived),
                       "accepted_physical_attempt_id": accepted,
                       "checkpoint_present": checkpoint_path.exists()})
    successes = Counter(row["cache_key_sha256"] for row in physical.values()
                        if row["status"] == "complete")
    check.require(all(n == 1 or key in planned_keys for key, n in successes.items()),
                  "no_unplanned_successful_reexecution")
    check.require(Counter(row["cache_key_sha256"] for row in errors.values())
                  == Counter(row["cache_key_sha256"] for row in physical.values()
                             if row["status"] == "error"), "all_error_traces_retained")
    for path, expected in list(check.files.items()):
        check.bind(path, expected)
    return {"schema_version": 1, "study": "independent_blind_v2_schema_recovery_audit_v1",
            "status": "complete", "recovery_status": "verified" if events else "not_used",
            "audited_at": datetime.now(timezone.utc).isoformat(), "audit_input": str(directory),
            "policy_sha256": POLICY_SHA, "auditor_sha256": hashlib.sha256(
                Path(__file__).read_bytes()).hexdigest(), "max_additional_attempts": MAX_ADDITIONAL,
            "events": events, "schema_invalid_physical_usage": usage(archived_rows),
            "schema_invalid_usage_scope": "Archived invalid attempt_2 responses only; "
                                          "attempt_1 failures remain in global physical costs.",
            "additional_operational_usage": usage(additional_rows),
            "all_observed_physical_usage": usage(list(physical.values())),
            "checks_performed": sum(check.counts.values()), "checks": dict(check.counts),
            "file_sha256": check.files,
            "scope": "Recovery evidence only. Existing blind summary separately validates all "
                     "300 judgments. Schema-invalid transport successes and errors remain costs; "
                     "missing token usage is unknown. Accepted judgments are the first "
                     "structurally and consistently valid outputs under the frozen validator."}


def analyze(directory, protocol_path=blind.DEFAULT_PROTOCOL):
    directory, protocol_path = Path(directory).resolve(), Path(protocol_path).resolve()
    with ExitStack() as stack:
        for name in (".audit.lock", ".blind_v2_schema_recovery.lock"):
            path = directory / name
            if path.exists():
                handle = stack.enter_context(path.open("r"))
                try:
                    fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise IntegrityError("audit_or_recovery_is_active") from exc
        return _analyze(directory, protocol_path, Inspector())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.resolve().is_relative_to(args.directory.resolve()):
        parser.error("Output must be outside the live audit directory")
    try:
        report = analyze(args.directory)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        report = {"status": "failed", "error_type": type(exc).__name__, "error": str(exc)}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"status": report["status"], "output": str(args.output),
                          "checks": report.get("checks_performed"), "error": report.get("error")}))
    else:
        print(json.dumps(report, indent=2))
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
