#!/usr/bin/env python3
"""Freeze/run/export seven native-trajectory transfer arms; never read targets."""

from __future__ import annotations

import argparse
import base64
import fcntl
import gzip
import hashlib
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from agents_memory import evimem_trajectory_transfer as method  # noqa: E402
from agents_memory.checkpoint import atomic_write_json, content_hash  # noqa: E402
from agents_memory.evimem_validation_transport import (  # noqa: E402
    bound_client,
    make_client,
    usage_for_stages,
    write_physical_usage,
)

DEFAULT_PROTOCOL = ROOT / "experiments/evimem_lmev2_trajectory_transfer_v1_20261112.json"
CODE_FILES = (
    "scripts/run_evimem_trajectory_transfer.py",
    "src/agents_memory/evimem_trajectory_transfer.py",
    "src/agents_memory/evimem_source_edit_factorial.py",
    "src/agents_memory/propmem_quality.py",
    "src/agents_memory/propmem_premise.py",
    "src/agents_memory/sol_improvement.py",
    "src/agents_memory/propmem_targeted.py",
    "src/agents_memory/checkpoint.py",
    "src/agents_memory/evimem_validation_transport.py",
    "src/agents_memory/cross_model_transport.py",
    "src/agents_memory/gateway.py",
)


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def protocol_record(path=DEFAULT_PROTOCOL):
    protocol = json.loads(Path(path).read_text())
    if (
        protocol.get("study") != method.STUDY
        or protocol.get("reader_model") != "gpt-5.6-sol"
        or protocol.get("reader_response_model") != "gpt-5.6-sol-2026-07-09"
        or protocol.get("reasoning_effort") != "low"
        or protocol.get("max_output_tokens") != 2400
        or protocol.get("max_additional_calls") != 2
        or protocol.get("baseline_max_format_retries") != 1
        or protocol.get("arms") != list(method.ARMS)
    ):
        raise ValueError("Trajectory transfer protocol differs from the declared design")
    return protocol


def _check_packet(packet):
    if (
        not isinstance(packet, dict)
        or any(
            not isinstance(packet.get(k), str) or not packet[k]
            for k in ("case_id", "question", "domain")
        )
        or set(packet)
        & {
            "answer_gold",
            "target",
            "targets",
            "score",
            "score_bool",
            "question_item",
            "question_type",
            "is_abstention_problem",
        }
        or not isinstance(packet.get("source_catalog"), dict)
        or not isinstance(packet.get("messages"), list)
        or not packet["messages"]
        or packet.get("native_messages_sha256") != content_hash(packet["messages"])
    ):
        raise ValueError("Invalid or non-inference native trajectory packet")
    for key, source in packet["source_catalog"].items():
        if (
            not isinstance(key, str)
            or not isinstance(source, dict)
            or source.get("source_id") != key
        ):
            raise ValueError("Invalid native source coordinate")
        mi, indices = source.get("message_index"), source.get("content_indices")
        if type(mi) is not int or not isinstance(indices, list) or not indices:
            raise ValueError("Native source lacks original message coordinates")
        if mi < 0 or mi >= len(packet["messages"]):
            raise ValueError("Native source message index is outside its packet")
        parts = packet["messages"][mi].get("content")
        if not isinstance(parts, list) or any(
            type(i) is not int or not 0 <= i < len(parts) for i in indices
        ):
            raise ValueError("Native source content index is outside its packet")
        texts, images = [], []
        for i in indices:
            part = parts[i]
            if part.get("type") == "text":
                texts.append(part["text"])
            elif part.get("type") == "image_url":
                url = part["image_url"]["url"]
                if not isinstance(url, str) or ";base64," not in url:
                    raise ValueError("Native source image must be frozen inline bytes")
                images.append(
                    hashlib.sha256(
                        base64.b64decode(
                            url.split(";base64,", 1)[1],
                            validate=True,
                        )
                    ).hexdigest()
                )
        if source.get("text") not in texts or source.get("image_sha256s", []) != images:
            raise ValueError("Native source text/image bytes differ from referenced content")


def load_inputs(data):
    data = Path(data)
    manifest = json.loads((data / "manifest.json").read_text())
    if file_sha(data / "inputs.jsonl") != manifest.get("inputs_sha256"):
        raise ValueError("Inference input hash changed")
    rows = read_jsonl(data / "inputs.jsonl")
    if len(rows) != manifest.get("input_count") or not rows:
        raise ValueError("Inference input count changed")
    for row in rows:
        _check_packet(row)
    if len({row["case_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate native trajectory case")
    return manifest, rows


def prepare(data, output, protocol_path=DEFAULT_PROTOCOL, limit=None, case_ids=None):
    data, output, protocol_path = (
        Path(data).resolve(),
        Path(output).resolve(),
        Path(protocol_path).resolve(),
    )
    protocol = protocol_record(protocol_path)
    data_manifest, rows = load_inputs(data)
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be a positive integer")
    if case_ids is not None and (
        limit is not None
        or not case_ids
        or len(set(case_ids)) != len(case_ids)
        or set(case_ids) - {r["case_id"] for r in rows}
    ):
        raise ValueError("Preflight case IDs must be unique known inputs without a limit")
    rows = sorted(
        rows, key=lambda row: (content_hash([method.STUDY, row["case_id"]]), row["case_id"])
    )
    selected = (
        [row for row in rows if row["case_id"] in case_ids]
        if case_ids is not None
        else rows
        if limit is None
        else rows[:limit]
    )
    identity = {
        "study": method.STUDY,
        "protocol": protocol,
        "protocol_sha256": file_sha(protocol_path),
        "data_manifest_sha256": file_sha(data / "manifest.json"),
        "inputs_sha256": data_manifest["inputs_sha256"],
        "input_count": len(rows),
        "case_ids": [row["case_id"] for row in selected],
        "limit": limit,
        "preflight_case_ids": case_ids,
        "packet_sha256": {row["case_id"]: content_hash(row) for row in selected},
        "policy_sha256": content_hash(method.policy_manifest()),
        "source_sha256": {name: file_sha(ROOT / name) for name in CODE_FILES},
    }
    manifest = {
        "schema_version": 1,
        "status": "prepared",
        "identity": identity,
        "identity_sha256": content_hash(identity),
        "data": str(data),
        "protocol_path": str(protocol_path),
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = output / "manifest.json"
        if path.exists():
            if json.loads(path.read_text()) != manifest:
                raise ValueError("Existing transfer run has a different frozen identity")
        elif any(output.iterdir()):
            if any(p.name != ".run.lock" for p in output.iterdir()):
                raise ValueError("New transfer run cannot import existing results or traces")
            atomic_write_json(path, manifest)
    return {
        "status": "prepared",
        "identity_sha256": manifest["identity_sha256"],
        "cases": len(selected),
        "arms": list(method.ARMS),
    }


def load_run(output):
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text())
    identity = manifest["identity"]
    if manifest.get("identity_sha256") != content_hash(identity):
        raise ValueError("Transfer run identity changed")
    protocol = protocol_record(Path(manifest["protocol_path"]))
    if (
        protocol != identity["protocol"]
        or file_sha(manifest["protocol_path"]) != identity["protocol_sha256"]
    ):
        raise ValueError("Transfer protocol changed after freeze")
    data = Path(manifest["data"])
    if file_sha(data / "manifest.json") != identity["data_manifest_sha256"]:
        raise ValueError("Transfer data manifest changed")
    _, all_rows = load_inputs(data)
    by_case = {row["case_id"]: row for row in all_rows}
    rows = [by_case[cid] for cid in identity["case_ids"]]
    if (
        any(content_hash(row) != identity["packet_sha256"][row["case_id"]] for row in rows)
        or identity["source_sha256"] != {name: file_sha(ROOT / name) for name in CODE_FILES}
        or identity["policy_sha256"] != content_hash(method.policy_manifest())
    ):
        raise ValueError("Transfer packet, method, or dependency source changed")
    return manifest, rows, protocol


def _request_paths(output, identity, cid, stage, request, protocol):
    metadata = {
        "question_id": cid,
        "case_id": cid,
        "stage": stage,
        "expected_response_model": protocol["reader_response_model"],
    }
    request_sha = content_hash([identity, request])
    key = content_hash([request_sha, metadata])
    return metadata, request_sha, key, (Path(output) / "request_traces" / f"{key}.json.gz")


def checked_completion(output, identity, cid, stage, request, protocol):
    metadata, request_sha, key, path = _request_paths(
        output, identity, cid, stage, request, protocol
    )
    with gzip.open(path, "rt") as stream:
        trace = json.load(stream)
    response = trace.get("response")
    if (
        trace.get("status") != "complete"
        or trace.get("identity_sha256") != identity
        or trace.get("request") != request
        or trace.get("metadata") != metadata
        or trace.get("request_sha256") != request_sha
        or trace.get("cache_key_sha256") != key
        or not isinstance(response, dict)
        or trace.get("response_sha256") != content_hash(response)
    ):
        raise ValueError("Transfer completion cache differs from its exact request")
    logical_path = (
        Path(output) / "logical_traces" / content_hash(cid) / content_hash(stage) / f"{key}.json"
    )
    logical = json.loads(logical_path.read_text())
    physical_path = (
        Path(output)
        / "physical_traces"
        / content_hash(cid)
        / content_hash(stage)
        / f"{logical['source_physical_attempt_id']}.json"
    )
    physical = json.loads(physical_path.read_text())
    for row in (logical, physical):
        if row.get("record_sha256") != content_hash(
            {k: v for k, v in row.items() if k != "record_sha256"}
        ):
            raise ValueError("Transfer trace record hash changed")
        for field in (
            "identity_sha256",
            "metadata",
            "request_sha256",
            "cache_key_sha256",
            "response_sha256",
        ):
            if row.get(field) != trace[field]:
                raise ValueError("Transfer request/response/physical binding changed")
    if (
        logical.get("status") != "complete"
        or physical.get("status") != "complete"
        or physical.get("attempt_id") != logical["source_physical_attempt_id"]
        or physical.get("response_model") != protocol["reader_response_model"]
        or physical.get("model") != protocol["reader_model"]
        or physical.get("reasoning_effort") != protocol["reasoning_effort"]
        or physical.get("max_output_tokens") != protocol["max_output_tokens"]
        or logical.get("usage") != physical.get("usage")
        or logical.get("elapsed_seconds") != physical.get("elapsed_seconds")
        or response.get("model") != protocol["reader_response_model"]
        or not isinstance(response.get("choices"), list)
        or len(response["choices"]) != 1
    ):
        raise ValueError("Transfer physical origin or model contract changed")
    choice = response["choices"][0]
    return {
        "text": choice.get("message", {}).get("content"),
        "refusal": choice.get("message", {}).get("refusal"),
        "finish_reason": choice.get("finish_reason"),
        "response_sha256": content_hash(response),
        "request_sha256": request_sha,
        "cache_key_sha256": key,
        "physical_attempt_id": physical["attempt_id"],
    }


def executor(output, manifest, packet, protocol, base):
    cid, identity = packet["case_id"], manifest["identity_sha256"]

    def execute(stage, request):
        _, _, _, cache = _request_paths(output, identity, cid, stage, request, protocol)
        if cache.exists():
            try:
                return checked_completion(output, identity, cid, stage, request, protocol)
            except FileNotFoundError:
                # A process can stop after writing its request cache but before
                # writing the derived logical pointer. Replay only that verified
                # cache, with no live client, to reconstruct the missing pointer.
                _, _, key, _ = _request_paths(output, identity, cid, stage, request, protocol)
                logical = (
                    Path(output)
                    / "logical_traces"
                    / content_hash(cid)
                    / content_hash(stage)
                    / f"{key}.json"
                )
                if logical.exists():
                    raise
                cached = bound_client(
                    None,
                    output,
                    identity,
                    cid,
                    stage,
                    protocol["reader_model"],
                    protocol["reasoning_effort"],
                    protocol["max_output_tokens"],
                    response_model=protocol["reader_response_model"],
                )
                cached.chat.completions.create(**request)
                return checked_completion(output, identity, cid, stage, request, protocol)
        if base is None:
            raise method.RequestPendingError("missing_request_cache")
        client = bound_client(
            base,
            output,
            identity,
            cid,
            stage,
            protocol["reader_model"],
            protocol["reasoning_effort"],
            protocol["max_output_tokens"],
            response_model=protocol["reader_response_model"],
        )
        try:
            client.chat.completions.create(**request)
        except Exception:
            raise method.RequestPendingError("reader_transport_pending") from None
        return checked_completion(output, identity, cid, stage, request, protocol)

    return execute


def case_path(output, cid):
    return Path(output) / "case_checkpoints" / f"{content_hash(cid)}.json"


def checked_case(output, manifest, packet, protocol):
    saved = json.loads(case_path(output, packet["case_id"]).read_text())
    if (
        saved.get("status") != "complete"
        or saved.get("identity_sha256") != manifest["identity_sha256"]
        or saved.get("packet_sha256") != content_hash(packet)
        or saved.get("results_sha256") != content_hash(saved.get("results"))
    ):
        raise ValueError("Transfer case checkpoint changed")
    reproduced = method.run_case(
        packet, protocol, executor(output, manifest, packet, protocol, None)
    )
    if reproduced != saved["results"] or any(
        r["status"] != "complete" for r in reproduced.values()
    ):
        raise ValueError("Transfer case checkpoint differs from original request caches")
    return saved


def _run_case(output, manifest, packet, protocol, base):
    path = case_path(output, packet["case_id"])
    if path.exists():
        return checked_case(output, manifest, packet, protocol)
    results = method.run_case(packet, protocol, executor(output, manifest, packet, protocol, base))
    result = {
        "schema_version": 1,
        "study": method.STUDY,
        "identity_sha256": manifest["identity_sha256"],
        "case_id": packet["case_id"],
        "domain": packet["domain"],
        "packet_sha256": content_hash(packet),
        "results": results,
        "results_sha256": content_hash(results),
        "status": "complete"
        if all(r["status"] == "complete" for r in results.values())
        else "pending",
    }
    if result["status"] == "complete":
        atomic_write_json(path, result)
    return result


def _nullable_usage(raw):
    result = {
        key: _nullable_usage(value) if isinstance(value, dict) else value
        for key, value in raw.items()
    }
    if raw.get("usage_complete") is False:
        result["observed_partial_token_sums"] = {
            key: raw.get(key) for key in ("input_tokens", "output_tokens", "reasoning_tokens")
        }
        for key in ("input_tokens", "output_tokens", "reasoning_tokens"):
            result[key] = None
    return result


def export_results(output, manifest=None, packets=None, protocol=None):
    output = Path(output)
    if manifest is None:
        manifest, packets, protocol = load_run(output)
    rows, missing = [], []
    for packet in packets:
        if not case_path(output, packet["case_id"]).exists():
            missing.append(packet["case_id"])
            continue
        saved = checked_case(output, manifest, packet, protocol)
        for arm, outcome in saved["results"].items():
            usage = usage_for_stages(output, packet["case_id"], outcome["stages"])
            rows.append(
                {
                    "schema_version": 1,
                    "study": method.STUDY,
                    "identity_sha256": manifest["identity_sha256"],
                    "case_id": packet["case_id"],
                    "domain": packet["domain"],
                    "packet_sha256": content_hash(packet),
                    **outcome,
                    "usage": _nullable_usage(usage),
                    "baseline_usage": _nullable_usage(
                        usage_for_stages(
                            output,
                            packet["case_id"],
                            [method.PREFIX + "BASE"],
                        )
                    ),
                }
            )
    target = output / "results.jsonl"
    temporary = target.with_suffix(".jsonl.tmp")
    with temporary.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(target)
    physical = write_physical_usage(output)
    progress = {
        "schema_version": 1,
        "study": method.STUDY,
        "identity_sha256": manifest["identity_sha256"],
        "status": "complete" if not missing else "pending",
        "total_cases": len(packets),
        "completed_cases": len(packets) - len(missing),
        "result_rows": len(rows),
        "missing_case_ids": missing,
        "results_sha256": file_sha(target),
        "physical_usage": _nullable_usage(physical),
    }
    atomic_write_json(output / "progress.json", progress)
    return progress


def run(output, *, workers=4, rpm=30, bootstrap_gateway=False):
    if type(workers) is not int or not 1 <= workers <= 16 or not math.isfinite(rpm) or rpm <= 0:
        raise ValueError("Invalid workers or RPM")
    output = Path(output)
    manifest, packets, protocol = load_run(output)
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = []
        for packet in packets:
            if case_path(output, packet["case_id"]).exists():
                checked_case(output, manifest, packet, protocol)
            else:
                pending.append(packet)
        if pending and bootstrap_gateway:
            from evimem_gateway_runtime import bootstrap

            bootstrap()
        base = make_client("reader", protocol["reader_model"], rpm) if pending else None
        failures = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_run_case, output, manifest, p, protocol, base): p["case_id"]
                for p in pending
            }
            for future in as_completed(futures):
                try:
                    value = future.result()
                    if value["status"] != "complete":
                        failures.append(
                            {"case_id": futures[future], "error_type": "RequestPendingError"}
                        )
                except Exception as exc:
                    failures.append({"case_id": futures[future], "error_type": type(exc).__name__})
        result = export_results(output, manifest, packets, protocol)
        result["failures"] = failures
        atomic_write_json(output / "progress.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "run", "export", "status"):
        command = sub.add_parser(name)
        command.add_argument("--output", type=Path, required=True)
        if name == "prepare":
            command.add_argument("--data", type=Path, required=True)
            command.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
            command.add_argument("--limit", type=int)
            command.add_argument("--case-id", action="append")
        if name == "run":
            command.add_argument("--workers", type=int, default=4)
            command.add_argument("--rpm", type=float, default=30)
            command.add_argument("--bootstrap-gateway", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare(args.data, args.output, args.protocol, args.limit, args.case_id)
    elif args.command == "run":
        result = run(
            args.output,
            workers=args.workers,
            rpm=args.rpm,
            bootstrap_gateway=args.bootstrap_gateway,
        )
    elif args.command == "export":
        with (args.output / ".run.lock").open("r") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = export_results(args.output)
    else:
        result = (
            json.loads((args.output / "progress.json").read_text())
            if (args.output / "progress.json").exists()
            else {"status": "prepared"}
        )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 2 if result["status"] == "pending" else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({"status": "error", "error_type": type(exc).__name__}))
        raise SystemExit(1) from None
