#!/usr/bin/env python3
"""Inspect or recover one structurally invalid RSR cache using frozen requests.

``inspect`` is read-only. ``recover`` requires exclusive supervisor/run locks,
archives original cache/logical bytes, and makes at most three additional
physical requests through the frozen transport. It never modifies runtime,
inputs, method budgets, pacing, physical traces, or experiment checkpoints.
"""

from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = "evimem_reader_schema_recovery_v1"
POLICY = ROOT / "experiments/evimem_reader_schema_recovery_amendment_20261111.json"
POLICY_SHA256 = "e6888c5de3b093802a0c95593bcdb0dc6c47dbbaaaa4ed5f2ecb1106166281ea"
MAX_ADDITIONAL = 3
COUNT_KEYS = ("input_tokens", "output_tokens", "reasoning_tokens")


class RecoveryError(ValueError):
    pass


def require(condition, label):
    if not condition:
        raise RecoveryError(label)


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode()
    ).hexdigest()


def file_sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding="utf-8"))


def checked_record(path):
    value = read(path)
    require(
        value.get("record_sha256")
        == digest({key: item for key, item in value.items() if key != "record_sha256"}),
        "record_hash_mismatch",
    )
    return value


def now():
    return datetime.now(timezone.utc).isoformat()


def fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_once(path, value):
    path = Path(path)
    encoded = json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False).encode() + b"\n"
    if path.exists():
        require(path.read_bytes() == encoded, "immutable_recovery_record_changed")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    fsync_directory(path.parent)


def record(**fields):
    value = {"schema_version": 1, "study": STUDY, **fields, "created_at": now()}
    return {**value, "record_sha256": digest(value)}


def usable_answer(response):
    """Mirror the frozen JSON answer/prefix checks, without judging answer quality."""
    text = response["choices"][0]["message"]["content"].strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].strip().lower() in {"```", "```json"}:
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        payload = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return False, "malformed_json"
    if not isinstance(payload, dict):
        return False, "json_not_object"
    answer = payload.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return False, "json_answer_not_nonempty_string"
    answer = answer.strip()
    for prefix in ("Answer:", "A:", "answer:"):
        if answer.startswith(prefix):
            answer = answer[len(prefix) :].strip()
    return (True, None) if answer else (False, "empty_after_answer_prefix")


def safe_usage(rows):
    complete = all(row["usage"]["usage_complete"] for row in rows)
    observed = {key: sum(row["usage"][key] for row in rows) for key in COUNT_KEYS}
    return {
        "calls": len(rows),
        "usage_complete": complete,
        **{key: observed[key] if complete else None for key in COUNT_KEYS},
        "observed_partial_token_sums": observed,
        "requests_without_complete_usage": sum(not row["usage"]["usage_complete"] for row in rows),
        "elapsed_seconds": sum(row["elapsed_seconds"] for row in rows),
    }


def context(campaign, cache_key):
    campaign = Path(campaign).resolve()
    require(re.fullmatch(r"[0-9a-f]{64}", cache_key) is not None, "invalid_cache_key")
    require(file_sha(POLICY) == POLICY_SHA256, "recovery_policy_changed")
    config = read(campaign / "campaign.json")
    require(
        config["study"] == "source_edit_factorial_v1" and len(config["jobs"]) == 1,
        "not_single_factorial_campaign",
    )
    job = config["jobs"][0]
    output, runtime, data = (
        Path(job["output"]).resolve(),
        Path(config["runtime"]).resolve(),
        Path(job["data"]).resolve(),
    )
    require(output.parent == campaign and runtime.parent == campaign, "campaign_layout_changed")
    manifest = read(output / "manifest.json")
    identity = manifest["identity"]
    require(manifest["identity_sha256"] == digest(identity), "run_identity_changed")
    protocol = read(runtime / "protocol.json")
    require(identity["protocol"] == protocol, "run_protocol_changed")
    require(
        file_sha(runtime / "protocol.json") == config["protocol_sha256"], "protocol_file_changed"
    )
    frozen = {str(runtime / "protocol.json"): config["protocol_sha256"]}
    frozen[str(runtime / "source_hashes.json")] = file_sha(runtime / "source_hashes.json")
    for name, expected in read(runtime / "source_hashes.json").items():
        path = (runtime / name).resolve()
        require(
            path.is_relative_to(runtime) and file_sha(path) == expected, "frozen_runtime_changed"
        )
        frozen[str(path)] = expected
    bundle = read(data / "manifest.json")
    require(bundle["inputs_sha256"] == identity["inputs_sha256"], "dataset_input_identity_changed")
    require(file_sha(data / "inputs.jsonl") == bundle["inputs_sha256"], "dataset_inputs_changed")
    frozen[str(data / "manifest.json")] = file_sha(data / "manifest.json")
    frozen[str(data / "inputs.jsonl")] = bundle["inputs_sha256"]
    require(
        (
            protocol["reader_model"],
            protocol["reader_response_model"],
            protocol["reasoning_effort"],
            protocol["max_output_tokens"],
        )
        == ("gpt-5.6-sol", "gpt-5.6-sol-2026-07-09", "low", 2400),
        "reader_contract_changed",
    )
    return {
        "campaign": campaign,
        "output": output,
        "runtime": runtime,
        "protocol": protocol,
        "run_sha": manifest["identity_sha256"],
        "frozen": frozen,
        "cache_key": cache_key,
        "cache_path": output / "request_traces" / f"{cache_key}.json.gz",
        "recovery": campaign / "schema_recovery_v1" / cache_key,
    }


def check_trace(ctx, path):
    trace = read(path)
    md, request, response = trace["metadata"], trace["request"], trace["response"]
    require(
        trace.get("schema_version") == 1 and trace["status"] == "complete", "not_transport_success"
    )
    require(trace["identity_sha256"] == ctx["run_sha"], "trace_run_identity_changed")
    require(trace["request_sha256"] == digest([ctx["run_sha"], request]), "request_hash_changed")
    require(
        trace["cache_key_sha256"] == ctx["cache_key"] == digest([trace["request_sha256"], md]),
        "cache_key_changed",
    )
    require(trace["response_sha256"] == digest(response), "response_hash_changed")
    require(
        md["stage"] == "UPSTREAM_RSR/call_1" and md["case_id"] == md["question_id"],
        "only_initial_rsr_is_eligible",
    )
    protocol = ctx["protocol"]
    require(
        md["expected_response_model"] == response["model"] == protocol["reader_response_model"],
        "response_snapshot_changed",
    )
    require(
        request["model"] == protocol["reader_model"]
        and request["reasoning_effort"] == protocol["reasoning_effort"]
        and request["max_completion_tokens"] == protocol["max_output_tokens"]
        and request["response_format"] == {"type": "json_object"}
        and "temperature" not in request,
        "request_parameters_changed",
    )
    require(
        len(response["choices"]) == 1
        and response["choices"][0]["finish_reason"] == "stop"
        and isinstance(response["choices"][0]["message"]["content"], str),
        "not_complete_transport_response",
    )
    return trace


def physical_rows(ctx, trace):
    md = trace["metadata"]
    directory = ctx["output"] / "physical_traces" / digest(md["case_id"]) / digest(md["stage"])
    rows = []
    for path in sorted(directory.glob("*.json")):
        row = checked_record(path)
        require(
            row["identity_sha256"] == ctx["run_sha"] and row["metadata"] == md,
            "physical_identity_changed",
        )
        if row["cache_key_sha256"] != ctx["cache_key"]:
            continue
        require(row["request_sha256"] == trace["request_sha256"], "physical_request_changed")
        require(row["status"] in {"complete", "error"}, "invalid_physical_status")
        require(
            type(row["usage"]["usage_complete"]) is bool
            and all(
                type(row["usage"][key]) is int and row["usage"][key] >= 0 for key in COUNT_KEYS
            ),
            "invalid_physical_usage",
        )
        require(
            math.isfinite(row["elapsed_seconds"]) and row["elapsed_seconds"] >= 0,
            "invalid_physical_latency",
        )
        rows.append((path, row))
    require(len({row["attempt_id"] for _, row in rows}) == len(rows), "duplicate_physical_attempt")
    return rows


def active_evidence(ctx, trace):
    md = trace["metadata"]
    logical_path = (
        ctx["output"]
        / "logical_traces"
        / digest(md["case_id"])
        / digest(md["stage"])
        / f"{ctx['cache_key']}.json"
    )
    logical = checked_record(logical_path)
    for key in (
        "identity_sha256",
        "metadata",
        "request_sha256",
        "cache_key_sha256",
        "response_sha256",
    ):
        require(logical[key] == trace[key], "logical_cache_response_mismatch")
    rows = physical_rows(ctx, trace)
    matches = [
        (path, row)
        for path, row in rows
        if row["attempt_id"] == logical["source_physical_attempt_id"]
    ]
    require(len(matches) == 1, "logical_physical_origin_missing")
    physical_path, physical = matches[0]
    require(physical["status"] == "complete", "logical_origin_not_transport_success")
    for key in ("response_sha256", "usage", "elapsed_seconds"):
        require(logical[key] == physical[key], "logical_physical_content_mismatch")
    return logical_path, logical, physical_path, physical, rows


def no_checkpoints(ctx, trace):
    cid = trace["metadata"]["case_id"]
    paths = [
        ctx["output"] / "upstream" / f"{cid}.json",
        ctx["output"] / "upstream_stages" / f"{digest([cid, 'UPSTREAM_RSR'])}.json",
    ]
    for arm in (
        "SC",
        "PG",
        "SOURCE_PATCH",
        "NO_SOURCE_PATCH",
        "SOURCE_REWRITE",
        "NO_SOURCE_REWRITE",
    ):
        paths.append(ctx["output"] / "result_checkpoints" / f"{digest([cid, arm, 3])}.json")
    require(not any(path.exists() for path in paths), "case_already_has_downstream_checkpoint")


def original_trace(ctx):
    plan_path = ctx["recovery"] / "plan.json"
    if not plan_path.exists():
        trace = check_trace(ctx, ctx["cache_path"])
        require(not usable_answer(trace["response"])[0], "valid_answer_must_not_be_retried")
        return trace, None
    plan = checked_record(plan_path)
    require(
        plan["study"] == STUDY
        and plan["policy_sha256"] == POLICY_SHA256
        and plan["max_additional_physical_attempts"] == MAX_ADDITIONAL,
        "recovery_plan_changed",
    )
    require(plan["tool_sha256"] == file_sha(__file__), "recovery_tool_changed_after_declaration")
    require(plan["identity_sha256"] == digest(plan["identity"]), "recovery_identity_changed")
    for name, sha in plan["frozen_files_sha256"].items():
        require(Path(name).is_absolute() and file_sha(name) == sha, "declared_frozen_file_changed")
    origin_path = (
        ctx["recovery"]
        / "archives"
        / plan["initial_source_physical_attempt_id"]
        / "request.json.gz"
    )
    trace = check_trace(ctx, origin_path if origin_path.exists() else ctx["cache_path"])
    require(trace["response_sha256"] == plan["initial_response_sha256"], "initial_response_changed")
    require(plan["identity"] == request_identity(ctx, trace), "plan_request_identity_changed")
    initial = plan["initial_physical_attempt_ids"]
    require(
        len(initial) == len(set(initial)) and plan["initial_source_physical_attempt_id"] in initial,
        "initial_attempt_set_changed",
    )
    rows = {row["attempt_id"]: row for _, row in physical_rows(ctx, trace)}
    require(
        set(initial).issubset(rows)
        and rows[plan["initial_source_physical_attempt_id"]]["response_sha256"]
        == trace["response_sha256"],
        "initial_physical_evidence_changed",
    )
    return trace, plan


def inspect(campaign, cache_key):
    ctx = context(campaign, cache_key)
    trace, plan = original_trace(ctx)
    no_checkpoints(ctx, trace)
    rows = physical_rows(ctx, trace)
    active = check_trace(ctx, ctx["cache_path"]) if ctx["cache_path"].exists() else None
    if active is not None:
        active_evidence(ctx, active)
    valid, reason = usable_answer(active["response"]) if active else (False, "active_cache_absent")
    return {
        "status": "already_schema_valid"
        if valid
        else "schema_invalid_cached"
        if active
        else "pending",
        "study": STUDY,
        "read_only": True,
        "case_id": trace["metadata"]["case_id"],
        "stage": trace["metadata"]["stage"],
        "run_identity_sha256": ctx["run_sha"],
        "cache_key_sha256": cache_key,
        "request_sha256": trace["request_sha256"],
        "response_sha256": active["response_sha256"] if active else None,
        "invalid_reason": reason,
        "physical_attempt_ids": sorted(row["attempt_id"] for _, row in rows),
        "physical_usage": safe_usage([row for _, row in rows]),
        "existing_plan": plan is not None,
        "max_additional_physical_attempts": MAX_ADDITIONAL,
        "policy_sha256": POLICY_SHA256,
    }


def request_identity(ctx, trace):
    return {
        "run_identity_sha256": ctx["run_sha"],
        "case_id": trace["metadata"]["case_id"],
        "stage": trace["metadata"]["stage"],
        "request_sha256": trace["request_sha256"],
        "cache_key_sha256": ctx["cache_key"],
        "model": trace["request"]["model"],
        "response_model": trace["metadata"]["expected_response_model"],
        "reasoning_effort": trace["request"]["reasoning_effort"],
        "max_output_tokens": trace["request"]["max_completion_tokens"],
    }


def make_plan(ctx, trace):
    _, _, _, physical, rows = active_evidence(ctx, trace)
    identity = request_identity(ctx, trace)
    return record(
        status="declared",
        identity=identity,
        identity_sha256=digest(identity),
        initial_physical_attempt_ids=sorted(row["attempt_id"] for _, row in rows),
        initial_source_physical_attempt_id=physical["attempt_id"],
        initial_response_sha256=trace["response_sha256"],
        max_additional_physical_attempts=MAX_ADDITIONAL,
        policy_sha256=POLICY_SHA256,
        frozen_files_sha256=ctx["frozen"],
        tool_sha256=file_sha(__file__),
        selection_rule="Structural parsing failure only; never quality, gold or benchmark score.",
    )


def archive_invalid(ctx, trace, plan_sha):
    valid, reason = usable_answer(trace["response"])
    require(not valid, "valid_answer_must_not_be_archived")
    logical_path, _, physical_path, physical, _ = active_evidence(ctx, trace)
    directory = ctx["recovery"] / "archives" / physical["attempt_id"]
    request_sha, logical_sha, physical_sha = (
        file_sha(ctx["cache_path"]),
        file_sha(logical_path),
        file_sha(physical_path),
    )
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        manifest = checked_record(manifest_path)
        require(
            manifest["response_sha256"] == trace["response_sha256"]
            and manifest["plan_sha256"] == plan_sha,
            "archive_identity_changed",
        )
        require(
            manifest["file_sha256"]
            == {
                "request.json.gz": request_sha,
                "logical.json": logical_sha,
                "physical_original": physical_sha,
            },
            "archive_original_bytes_changed",
        )
    else:
        directory.mkdir(parents=True, exist_ok=True)
        logical_copy = directory / "logical.json"
        data = logical_path.read_bytes()
        if logical_copy.exists():
            require(logical_copy.read_bytes() == data, "archived_logical_bytes_changed")
        else:
            with logical_copy.open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        manifest = record(
            classification="schema_invalid_operational_attempt",
            transport_status="complete",
            plan_sha256=plan_sha,
            run_identity_sha256=ctx["run_sha"],
            case_id=trace["metadata"]["case_id"],
            stage=trace["metadata"]["stage"],
            request_sha256=trace["request_sha256"],
            cache_key_sha256=ctx["cache_key"],
            response_sha256=trace["response_sha256"],
            source_physical_attempt_id=physical["attempt_id"],
            invalid_reason=reason,
            original_paths={
                "request": str(ctx["cache_path"].relative_to(ctx["output"])),
                "logical": str(logical_path.relative_to(ctx["output"])),
                "physical": str(physical_path.relative_to(ctx["output"])),
            },
            file_sha256={
                "request.json.gz": request_sha,
                "logical.json": logical_sha,
                "physical_original": physical_sha,
            },
        )
        write_once(manifest_path, manifest)
    require(
        file_sha(ctx["cache_path"]) == request_sha
        and file_sha(logical_path) == logical_sha
        and file_sha(physical_path) == physical_sha,
        "evidence_changed_before_archive_move",
    )
    destination = directory / "request.json.gz"
    require(not destination.exists(), "archived_request_already_exists")
    os.rename(ctx["cache_path"], destination)
    fsync_directory(directory)
    fsync_directory(ctx["cache_path"].parent)
    require(
        file_sha(destination) == request_sha
        and file_sha(directory / "logical.json") == logical_sha
        and file_sha(physical_path) == physical_sha,
        "archive_readback_mismatch",
    )
    return manifest


def finalize_intent(ctx, trace, intent, plan_sha):
    rows = physical_rows(ctx, trace)
    previous = set(intent["before_physical_attempt_ids"])
    new = [(path, row) for path, row in rows if row["attempt_id"] not in previous]
    if len(new) != 1:
        return record(
            ordinal=intent["ordinal"],
            plan_sha256=plan_sha,
            cache_key_sha256=ctx["cache_key"],
            status="unknown_physical_accounting",
            physical_attempt_ids=sorted(row["attempt_id"] for _, row in new),
            active_response_sha256=None,
            invalid_reason=None,
        )
    physical = new[0][1]
    active_response_sha, reason = None, None
    if physical["status"] == "error":
        outcome = "transport_error"
    else:
        require(ctx["cache_path"].exists(), "successful_physical_request_lacks_cache")
        active = check_trace(ctx, ctx["cache_path"])
        _, _, _, origin, _ = active_evidence(ctx, active)
        require(origin["attempt_id"] == physical["attempt_id"], "new_response_physical_mismatch")
        valid, reason = usable_answer(active["response"])
        active_response_sha = active["response_sha256"]
        outcome = "schema_valid" if valid else "schema_invalid"
    return record(
        ordinal=intent["ordinal"],
        plan_sha256=plan_sha,
        cache_key_sha256=ctx["cache_key"],
        status=outcome,
        physical_attempt_ids=[physical["attempt_id"]],
        active_response_sha256=active_response_sha,
        invalid_reason=reason,
    )


def write_status(ctx, trace, plan, plan_sha, status):
    if status in {"exhausted", "blocked_unknown_physical_accounting"}:
        fence_terminal_cache(ctx, plan_sha)
    rows = [row for _, row in physical_rows(ctx, trace)]
    initial = set(plan["initial_physical_attempt_ids"])
    added = [row for row in rows if row["attempt_id"] not in initial]
    usage = safe_usage(rows)
    if status == "blocked_unknown_physical_accounting":
        usage.update(
            usage_complete=False,
            calls=None,
            observed_calls=len(rows),
            **{key: None for key in COUNT_KEYS},
        )
        usage["unrecorded_attempt_usage_unknown"] = True
    value = record(
        plan_sha256=plan_sha,
        cache_key_sha256=ctx["cache_key"],
        status=status,
        additional_physical_attempts=(
            None if status == "blocked_unknown_physical_accounting" else len(added)
        ),
        observed_additional_physical_attempts=len(added),
        reserved_recovery_attempts=len(list((ctx["recovery"] / "attempts").glob("*.intent.json"))),
        initial_physical_attempt_ids=sorted(initial),
        current_physical_attempt_ids=sorted(row["attempt_id"] for row in rows),
        usage=usage,
    )
    path = ctx["recovery"] / "status.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return value


def fence_terminal_cache(ctx, plan_sha):
    """Restore preserved invalid bytes if errors left no cache; prevent silent extra calls."""
    if ctx["cache_path"].exists():
        return
    manifests = [
        checked_record(path) for path in (ctx["recovery"] / "archives").glob("*/manifest.json")
    ]
    require(bool(manifests), "terminal_recovery_lacks_invalid_archive")
    manifest = max(manifests, key=lambda row: row["created_at"])
    directory = ctx["recovery"] / "archives" / manifest["source_physical_attempt_id"]
    source = directory / "request.json.gz"
    logical = ctx["output"] / manifest["original_paths"]["logical"]
    require(
        file_sha(source) == manifest["file_sha256"]["request.json.gz"]
        and file_sha(logical) == manifest["file_sha256"]["logical.json"],
        "terminal_cache_fence_would_discard_new_evidence",
    )
    with ctx["cache_path"].open("xb") as stream:
        stream.write(source.read_bytes())
        stream.flush()
        os.fsync(stream.fileno())
    fsync_directory(ctx["cache_path"].parent)
    write_once(
        ctx["recovery"] / "terminal_cache_fence.json",
        record(
            plan_sha256=plan_sha,
            cache_key_sha256=ctx["cache_key"],
            restored_from_physical_attempt_id=manifest["source_physical_attempt_id"],
            restored_cache_sha256=file_sha(ctx["cache_path"]),
            reason="Preserved schema-invalid response blocks unbudgeted ordinary resume calls.",
        ),
    )


def recover(campaign, cache_key, *, invoke_factory):
    campaign = Path(campaign).resolve()
    # Opening existing lock files and flocking performs no experiment mutation.
    config = read(campaign / "campaign.json")
    output = Path(config["jobs"][0]["output"])
    with ExitStack() as stack:
        for path in (campaign / ".supervisor.lock", output / ".run.lock"):
            lock = stack.enter_context(path.open("r+"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RecoveryError("campaign_is_active_no_recovery_performed") from None
        ctx = context(campaign, cache_key)
        trace, plan = original_trace(ctx)
        no_checkpoints(ctx, trace)
        if plan is None:
            plan = make_plan(ctx, trace)
            write_once(ctx["recovery"] / "plan.json", plan)
        plan_sha = file_sha(ctx["recovery"] / "plan.json")
        attempts = ctx["recovery"] / "attempts"
        intents = sorted(attempts.glob("*.intent.json"))
        require(len(intents) <= MAX_ADDITIONAL, "recovery_attempt_limit_exceeded")
        for number, path in enumerate(intents, 1):
            intent = checked_record(path)
            require(
                intent["ordinal"] == number and intent["plan_sha256"] == plan_sha,
                "recovery_intent_changed",
            )
            result_path = attempts / f"{number:03d}.result.json"
            if not result_path.exists():
                write_once(result_path, finalize_intent(ctx, trace, intent, plan_sha))
            result = checked_record(result_path)
            if result["status"] == "unknown_physical_accounting":
                return write_status(
                    ctx, trace, plan, plan_sha, "blocked_unknown_physical_accounting"
                )
            if result["status"] == "schema_valid":
                require(number == len(intents), "request_issued_after_valid_answer")
                active = check_trace(ctx, ctx["cache_path"])
                require(usable_answer(active["response"])[0], "recovered_cache_no_longer_valid")
                active_evidence(ctx, active)
                return write_status(ctx, trace, plan, plan_sha, "recovered")
        invoke = None
        for ordinal in range(len(intents) + 1, MAX_ADDITIONAL + 1):
            rows = physical_rows(ctx, trace)
            additional = set(row["attempt_id"] for _, row in rows) - set(
                plan["initial_physical_attempt_ids"]
            )
            require(len(additional) == ordinal - 1, "unregistered_recovery_physical_attempt")
            if invoke is None:
                invoke = invoke_factory(ctx)
            intent = record(
                ordinal=ordinal,
                plan_sha256=plan_sha,
                cache_key_sha256=cache_key,
                request_sha256=trace["request_sha256"],
                before_physical_attempt_ids=sorted(row["attempt_id"] for _, row in rows),
            )
            # Client initialization and the durable reservation must both succeed
            # before removing the invalid cache from the ordinary replay namespace.
            write_once(attempts / f"{ordinal:03d}.intent.json", intent)
            try:
                if ctx["cache_path"].exists():
                    active = check_trace(ctx, ctx["cache_path"])
                    require(not usable_answer(active["response"])[0], "unregistered_valid_response")
                    archive_invalid(ctx, active, plan_sha)
                try:
                    invoke(trace["request"], trace["metadata"])
                except Exception:
                    # Frozen physical traces supply structural error/usage evidence.
                    pass
                result = finalize_intent(ctx, trace, intent, plan_sha)
                write_once(attempts / f"{ordinal:03d}.result.json", result)
            except BaseException:
                # A reserved attempt remains fail-closed on restart. Preserve an
                # invalid cache fence even if archiving/accounting is interrupted.
                fence_terminal_cache(ctx, plan_sha)
                raise
            if result["status"] == "schema_valid":
                return write_status(ctx, trace, plan, plan_sha, "recovered")
            if result["status"] == "unknown_physical_accounting":
                return write_status(
                    ctx, trace, plan, plan_sha, "blocked_unknown_physical_accounting"
                )
        return write_status(ctx, trace, plan, plan_sha, "exhausted")


def frozen_invoke_factory(ctx):
    """Load credentials only after both locks; import the original transport copy."""
    spec = importlib.util.spec_from_file_location(
        "schema_recovery_gateway", ROOT / "scripts/evimem_gateway_runtime.py"
    )
    require(spec is not None and spec.loader is not None, "gateway_wrapper_missing")
    gateway = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gateway)
    gateway.bootstrap()
    sys.path.insert(0, str(ctx["runtime"] / "src"))
    from agents_memory import evimem_validation_transport as transport

    require(
        Path(transport.__file__).resolve().is_relative_to(ctx["runtime"]),
        "transport_not_loaded_from_frozen_runtime",
    )
    protocol = ctx["protocol"]
    base = transport.make_client("reader", protocol["reader_model"], requests_per_minute=100)

    def invoke(request, metadata):
        client = transport.bound_client(
            base,
            ctx["output"],
            ctx["run_sha"],
            metadata["case_id"],
            metadata["stage"],
            protocol["reader_model"],
            protocol["reasoning_effort"],
            protocol["max_output_tokens"],
            response_model=protocol["reader_response_model"],
        )
        return client.chat.completions.create(**request)

    return invoke


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "recover"))
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--cache-key", required=True)
    args = parser.parse_args(argv)
    result = (
        inspect(args.campaign, args.cache_key)
        if args.command == "inspect"
        else recover(
            args.campaign,
            args.cache_key,
            invoke_factory=frozen_invoke_factory,
        )
    )
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] not in {"exhausted", "blocked_unknown_physical_accounting"} else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({"status": "error", "error_type": type(exc).__name__}), file=sys.stderr)
        raise SystemExit(1) from None
