#!/usr/bin/env python3
"""Three-attempt exact-request recovery for exhausted native-structured V2 caches.

Versioned adaptation of the tested V1 recovery coordinator; the same Reader
archive/accounting engine is loaded in isolation. The frozen V2 runner and
its normalizer/semantic-consistency validator remain unchanged.

Inspect is read-only. Recovery holds both audit/recovery locks, never writes
Judge checkpoints, and preserves the frozen two logical schema stages.
"""

from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import re
import sys
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import audit_evimem_edit_blind_v2 as blind  # noqa: E402

ENGINE = ROOT / "scripts/recover_evimem_reader_schema.py"
POLICY = ROOT / "experiments/evimem_blind_v2_schema_recovery_amendment_20261111.json"
POLICY_SHA256 = "616e6b2b35cafe42699e9ee6663ffb339cde3f56a655460c8d29056b79f871be"
AUDIT_SHA256 = "7b611303c051fccf27b207235d037f08b155b5fa857ae98859324ab384b71478"
STUDY = "evimem_blind_v2_schema_recovery_v1"
MAX_ADDITIONAL = 3
STAGE = "BLIND_AUDIT_V2/attempt_2"
SOURCE_FILES = (
    "scripts/audit_evimem_edit_blind.py",
    "scripts/audit_evimem_edit_blind_v2.py",
    "scripts/recover_evimem_reader_schema.py",
    "scripts/recover_evimem_blind_v2_schema.py",
    "src/agents_memory/checkpoint.py",
    "src/agents_memory/evimem_validation_transport.py",
    "src/agents_memory/evimem_validation_upstream.py",
    "src/agents_memory/gateway.py",
    "src/agents_memory/propmem_premise.py",
    "src/agents_memory/propmem_profiles.py",
    "src/agents_memory/cross_model_transport.py",
)


class RecoveryError(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise RecoveryError(reason)


def schema_status(text, packet, mapping):
    try:
        blind.validate_judgment(text, packet, set(mapping["source_ids"]))
    except blind.AuditResponseError as exc:
        return False, str(exc)
    return True, None


def common_context(output, protocol_path=blind.DEFAULT_PROTOCOL):
    output, protocol_path = Path(output).resolve(), Path(protocol_path).resolve()
    require(blind.file_sha(POLICY) == POLICY_SHA256, "recovery_policy_changed")
    require(blind.file_sha(Path(blind.__file__)) == AUDIT_SHA256, "frozen_blind_validator_changed")
    policy = json.loads(POLICY.read_text())
    require(blind.file_sha(ENGINE) == policy["source_recovery_engine_sha256"],
            "frozen_recovery_engine_changed")
    require(blind.file_sha(protocol_path) == policy["source_protocol_sha256"],
            "frozen_v2_protocol_changed")
    attachment, packets, mappings, protocol = blind._load_attachment(output, protocol_path)
    judge = protocol["judge"]
    require(
        (
            judge["model"],
            judge["expected_response_model"],
            judge["reasoning_effort"],
            judge["max_output_tokens"],
            judge["max_schema_retries"],
        )
        == ("gpt-5.2", "gpt-5.2-2025-12-11", "none", 4096, 1),
        "frozen_judge_contract_changed",
    )
    files = [
        output / name
        for name in (
            "attachment.json",
            "v1_attachment.json",
            "sample.json",
            "blind_packets.jsonl",
            "private_mapping.jsonl",
        )
    ] + [protocol_path, *[ROOT / name for name in SOURCE_FILES]]
    return {
        "output": output,
        "attachment": attachment,
        "protocol": protocol,
        "packets": {row["packet_id"]: row for row in packets},
        "mappings": mappings,
        "run_sha": attachment["identity_sha256"],
        "frozen": {str(path): blind.file_sha(path) for path in files},
    }


def contract(common, packet_id, stage, prompt):
    judge = common["protocol"]["judge"]
    request = blind.build_request(common["packets"][packet_id], prompt, common["protocol"])
    metadata = {
        "question_id": packet_id,
        "case_id": packet_id,
        "stage": stage,
        "expected_response_model": judge["expected_response_model"],
    }
    request_sha = blind.content_hash([common["run_sha"], request])
    key = blind.content_hash([request_sha, metadata])
    output = common["output"]
    return {
        "request": request,
        "metadata": metadata,
        "request_sha": request_sha,
        "cache_key": key,
        "cache_path": output / "request_traces" / f"{key}.json.gz",
        "logical_path": output
        / "logical_traces"
        / blind.content_hash(packet_id)
        / blind.content_hash(stage)
        / f"{key}.json",
    }


def packet_context(common, packet_id):
    require(re.fullmatch(r"[0-9a-f]{64}", packet_id) is not None, "invalid_packet_id")
    require(packet_id in common["packets"], "packet_not_in_frozen_attachment")
    packet, mapping = common["packets"][packet_id], common["mappings"][packet_id]
    original = blind.render_prompt(packet)
    first = contract(common, packet_id, "BLIND_AUDIT_V2/attempt_1", original)
    require(first["cache_path"].exists(), "attempt_1_transport_pending")
    text = blind._checked_cached_judge_text(
        common["output"],
        common["attachment"],
        packet,
        "BLIND_AUDIT_V2/attempt_1",
        original,
        common["protocol"],
    )
    valid, reason = schema_status(text, packet, mapping)
    require(not valid, "attempt_1_is_schema_valid")
    logical = json.loads(first["logical_path"].read_text())
    physical = (
        common["output"]
        / "physical_traces"
        / blind.content_hash(packet_id)
        / blind.content_hash("BLIND_AUDIT_V2/attempt_1")
        / f"{logical['source_physical_attempt_id']}.json"
    )
    paths = {"request": first["cache_path"], "logical": first["logical_path"], "physical": physical}
    first_binding = {
        "cache_key_sha256": first["cache_key"],
        "request_sha256": first["request_sha"],
        "response_sha256": logical["response_sha256"],
        "source_physical_attempt_id": logical["source_physical_attempt_id"],
        "invalid_reason": reason,
        "original_paths": {
            name: str(path.relative_to(common["output"])) for name, path in paths.items()
        },
        "file_sha256": {name: blind.file_sha(path) for name, path in paths.items()},
    }
    second = contract(common, packet_id, STAGE, blind.v1._retry_prompt(original, reason))
    return {
        **common,
        **second,
        "packet": packet,
        "mapping": mapping,
        "first_attempt": first_binding,
        "frozen": {
            **common["frozen"],
            **{str(path): blind.file_sha(path) for path in paths.values()},
        },
        "recovery": common["output"] / "blind_v2_schema_recovery_v1" / second["cache_key"],
    }


def make_engine(ctx):
    """Use isolated tested archive/accounting primitives, with blind-specific guards."""
    spec = importlib.util.spec_from_file_location("isolated_blind_recovery_engine", ENGINE)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    # Isolation prevents these adaptations from changing the Reader recovery tool.
    engine.__file__ = __file__
    engine.STUDY, engine.POLICY, engine.POLICY_SHA256 = STUDY, POLICY, POLICY_SHA256
    engine.MAX_ADDITIONAL = MAX_ADDITIONAL
    engine.context = lambda _directory, _key: ctx

    def usable(response):
        return schema_status(
            response["choices"][0]["message"]["content"], ctx["packet"], ctx["mapping"]
        )

    def check_trace(_ctx, path):
        trace = engine.read(path)
        response = trace.get("response")
        require(
            trace.get("schema_version") == 1
            and trace.get("status") == "complete"
            and trace.get("identity_sha256") == ctx["run_sha"]
            and trace.get("request") == ctx["request"]
            and trace.get("metadata") == ctx["metadata"]
            and trace.get("request_sha256") == ctx["request_sha"]
            and trace.get("cache_key_sha256") == ctx["cache_key"]
            and isinstance(response, dict)
            and trace.get("response_sha256") == engine.digest(response),
            "attempt_2_exact_request_or_response_changed",
        )
        choices = response.get("choices")
        require(
            response.get("model") == ctx["protocol"]["judge"]["expected_response_model"]
            and isinstance(choices, list)
            and len(choices) == 1
            and choices[0].get("finish_reason") == "stop"
            and isinstance(choices[0].get("message", {}).get("content"), str)
            and not choices[0].get("message", {}).get("refusal"),
            "attempt_2_not_complete_transport_response",
        )
        return trace

    def no_checkpoints(_ctx, _trace):
        require(
            not (
                ctx["output"] / "judge_checkpoints" / f"{ctx['packet']['packet_id']}.json"
            ).exists(),
            "completed_packet_must_not_be_recovered",
        )

    original_physical_rows = engine.physical_rows

    def physical_rows(_ctx, trace):
        rows = original_physical_rows(ctx, trace)
        for path, row in rows:
            require(
                path.stem == row["attempt_id"]
                and row["model"] == "gpt-5.2"
                and row["reasoning_effort"] == "none"
                and row["max_output_tokens"] == 4096,
                "physical_frozen_contract_changed",
            )
            if row["status"] == "complete":
                require(row["response_model"] == "gpt-5.2-2025-12-11", "physical_snapshot_changed")
        return rows

    original_make_plan, original_trace = engine.make_plan, engine.original_trace

    def make_plan(_ctx, trace):
        plan = original_make_plan(ctx, trace)
        physical_root = (
            ctx["output"] / "physical_traces" / engine.digest(ctx["packet"]["packet_id"])
        )
        plan.update(
            first_attempt=ctx["first_attempt"],
            packet_sha256=engine.digest(ctx["packet"]),
            mapping_sha256=engine.digest(ctx["mapping"]),
            audit_attachment_sha256=engine.file_sha(ctx["output"] / "attachment.json"),
            initial_physical_sha256={
                str(path.relative_to(ctx["output"])): engine.file_sha(path)
                for path in sorted(physical_root.glob("*/*.json"))
            },
            initial_error_trace_sha256={
                str(path.relative_to(ctx["output"])): engine.file_sha(path)
                for path in sorted((ctx["output"] / "request_traces/errors").glob("*.json.gz"))
                if engine.read(path).get("metadata", {}).get("case_id")
                == ctx["packet"]["packet_id"]
                and engine.read(path).get("metadata", {}).get("stage")
                in {"BLIND_AUDIT_V2/attempt_1", STAGE}
            },
            selection_rule="Two structurally invalid frozen attempts; no quality selection.",
        )
        plan["record_sha256"] = engine.digest(
            {key: val for key, val in plan.items() if key != "record_sha256"}
        )
        return plan

    def checked_original(_ctx):
        trace, plan = original_trace(ctx)
        if plan is not None:
            require(plan["first_attempt"] == ctx["first_attempt"], "original_attempt_1_changed")
            for key, expected in (
                ("packet_sha256", engine.digest(ctx["packet"])),
                ("mapping_sha256", engine.digest(ctx["mapping"])),
                ("audit_attachment_sha256", engine.file_sha(ctx["output"] / "attachment.json")),
            ):
                require(plan[key] == expected, "frozen_packet_or_attachment_changed")
            require(plan["frozen_files_sha256"] == ctx["frozen"], "frozen_file_set_changed")
            for name, expected in {
                **plan["initial_physical_sha256"],
                **plan["initial_error_trace_sha256"],
            }.items():
                path = (ctx["output"] / name).resolve()
                require(path.is_relative_to(ctx["output"]), "initial_physical_path_escaped")
                require(engine.file_sha(path) == expected, "original_physical_bytes_changed")
        return trace, plan

    engine.usable_answer, engine.check_trace, engine.no_checkpoints = (
        usable,
        check_trace,
        no_checkpoints,
    )
    engine.physical_rows, engine.make_plan, engine.original_trace = (
        physical_rows,
        make_plan,
        checked_original,
    )
    return engine


def inspect(output, packet_id=None, protocol_path=blind.DEFAULT_PROTOCOL):
    common = common_context(output, protocol_path)
    if packet_id is not None:
        ctx = packet_context(common, packet_id)
        require(
            ctx["cache_path"].exists() or (ctx["recovery"] / "plan.json").exists(),
            "attempt_2_transport_pending",
        )
        return make_engine(ctx).inspect(output, ctx["cache_key"])
    eligible, excluded = [], {}
    for current in sorted(common["packets"]):
        if (common["output"] / "judge_checkpoints" / f"{current}.json").exists():
            label = "checkpoint_present"
        else:
            try:
                ctx = packet_context(common, current)
                require(ctx["cache_path"].exists(), "attempt_2_transport_pending")
                result = make_engine(ctx).inspect(output, ctx["cache_key"])
                if result["status"] == "schema_invalid_cached":
                    eligible.append(
                        {
                            "packet_id": current,
                            "cache_key_sha256": ctx["cache_key"],
                            "invalid_reason": result["invalid_reason"],
                        }
                    )
                    continue
                label = result["status"]
            except (RecoveryError, ValueError, FileNotFoundError) as exc:
                # Never expose response text; expected exclusion labels are structural.
                label = str(exc) if isinstance(exc, RecoveryError) else type(exc).__name__
        excluded[label] = excluded.get(label, 0) + 1
    return {
        "status": "inspect",
        "read_only": True,
        "eligible": eligible,
        "excluded": excluded,
        "max_additional_physical_attempts": MAX_ADDITIONAL,
        "policy_sha256": POLICY_SHA256,
    }


def recover_locked(ctx, *, invoke_factory):
    engine = make_engine(ctx)
    trace, plan = engine.original_trace(ctx)
    engine.no_checkpoints(ctx, trace)
    if plan is None:
        plan = engine.make_plan(ctx, trace)
        engine.write_once(ctx["recovery"] / "plan.json", plan)
    plan_sha = engine.file_sha(ctx["recovery"] / "plan.json")
    attempts = ctx["recovery"] / "attempts"
    intents = sorted(attempts.glob("*.intent.json"))
    require(len(intents) <= MAX_ADDITIONAL, "recovery_attempt_limit_exceeded")
    for number, path in enumerate(intents, 1):
        intent = engine.checked_record(path)
        require(
            intent["ordinal"] == number and intent["plan_sha256"] == plan_sha,
            "recovery_intent_changed",
        )
        result_path = attempts / f"{number:03d}.result.json"
        if not result_path.exists():
            engine.write_once(result_path, engine.finalize_intent(ctx, trace, intent, plan_sha))
        result = engine.checked_record(result_path)
        if result["status"] == "unknown_physical_accounting":
            return engine.write_status(
                ctx, trace, plan, plan_sha, "blocked_unknown_physical_accounting"
            )
        if result["status"] == "schema_valid":
            require(number == len(intents), "request_issued_after_valid_answer")
            active = engine.check_trace(ctx, ctx["cache_path"])
            require(engine.usable_answer(active["response"])[0], "recovered_cache_no_longer_valid")
            engine.active_evidence(ctx, active)
            return engine.write_status(ctx, trace, plan, plan_sha, "recovered")
    invoke = None
    for ordinal in range(len(intents) + 1, MAX_ADDITIONAL + 1):
        rows = engine.physical_rows(ctx, trace)
        additional = {row["attempt_id"] for _, row in rows} - set(
            plan["initial_physical_attempt_ids"]
        )
        require(len(additional) == ordinal - 1, "unregistered_recovery_physical_attempt")
        if invoke is None:
            invoke = invoke_factory(ctx)
        intent = engine.record(
            ordinal=ordinal,
            plan_sha256=plan_sha,
            cache_key_sha256=ctx["cache_key"],
            request_sha256=trace["request_sha256"],
            before_physical_attempt_ids=sorted(row["attempt_id"] for _, row in rows),
        )
        engine.write_once(attempts / f"{ordinal:03d}.intent.json", intent)
        try:
            if ctx["cache_path"].exists():
                active = engine.check_trace(ctx, ctx["cache_path"])
                require(
                    not engine.usable_answer(active["response"])[0], "unregistered_valid_response"
                )
                engine.archive_invalid(ctx, active, plan_sha)
            try:
                invoke(trace["request"], trace["metadata"])
            except Exception:
                pass  # Frozen physical/error traces provide the safe failure evidence.
            result = engine.finalize_intent(ctx, trace, intent, plan_sha)
            engine.write_once(attempts / f"{ordinal:03d}.result.json", result)
        except BaseException:
            engine.fence_terminal_cache(ctx, plan_sha)
            raise
        if result["status"] == "schema_valid":
            return engine.write_status(ctx, trace, plan, plan_sha, "recovered")
        if result["status"] == "unknown_physical_accounting":
            return engine.write_status(
                ctx, trace, plan, plan_sha, "blocked_unknown_physical_accounting"
            )
    return engine.write_status(ctx, trace, plan, plan_sha, "exhausted")


def recover(output, packet_id, *, invoke_factory, protocol_path=blind.DEFAULT_PROTOCOL):
    output = Path(output).resolve()
    with ExitStack() as stack:
        for name in (".audit.lock", ".blind_v2_schema_recovery.lock"):
            mode = "r+" if name == ".audit.lock" else "a+"
            lock = stack.enter_context((output / name).open(mode))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RecoveryError("audit_is_active_no_recovery_performed") from None
        ctx = packet_context(common_context(output, protocol_path), packet_id)
        return recover_locked(ctx, invoke_factory=invoke_factory)


def frozen_invoke_factory(ctx):
    # Called only after both exclusive locks and validation, never by inspect.
    from evimem_gateway_runtime import bootstrap

    bootstrap()
    base = blind.make_client("evaluator", "gpt-5.2", requests_per_minute=30)

    def invoke(request, metadata):
        client = blind.bound_client(
            base,
            ctx["output"],
            ctx["run_sha"],
            metadata["case_id"],
            metadata["stage"],
            "gpt-5.2",
            "none",
            4096,
            response_model="gpt-5.2-2025-12-11",
        )
        return client.chat.completions.create(**request)

    return invoke


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "recover"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--packet-id")
    parser.add_argument("--protocol", type=Path, default=blind.DEFAULT_PROTOCOL)
    args = parser.parse_args(argv)
    if args.command == "recover":
        parser.error("recover requires --packet-id") if not args.packet_id else None
        result = recover(
            args.output,
            args.packet_id,
            invoke_factory=frozen_invoke_factory,
            protocol_path=args.protocol,
        )
    else:
        result = inspect(args.output, args.packet_id, args.protocol)
    print(json.dumps(result, sort_keys=True))
    return 2 if result["status"] in {"exhausted", "blocked_unknown_physical_accounting"} else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({"status": "error", "error_type": type(exc).__name__}), file=sys.stderr)
        raise SystemExit(1) from None
