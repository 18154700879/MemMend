#!/usr/bin/env python3
"""Quarantine one audited malformed Sol response, then resume the frozen run once.

This operational repair does not change generation code, prompts, answers, or
scores. It records the extra technical retry separately from the frozen protocol.
"""

from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "data/cross_model_sol_20260917/sol_low_r1"
IDENTITY_SHA = "399c2de0c7ed884b5df6a9bab902f583b7bb8354f9732ed17af23140e9ef975e"
QUESTION_ID = "conv-48:187:eb4279d7cdf8e1b508688e14e9b8f8f8d39d8903348b63a12fe8a9605fcffbbf"
CACHE_KEY = "c50459a5aa9608fdf680a334336cf503fe0eba41beca865835bd2fda20b40a69"
TRACE_SHA = "6dade990c2f533fb7a37a2d5d75476b196c458c237e4ce853a8c9d04da48e72d"
REQUEST_SHA = "ec467624fb9d11c63ca7f63e3de084dce82fa8901c6d7902df167a1c6527b6c5"
RESPONSE_SHA = "d8207e487c744781e9769c25720cafc03b0b512c63d747e3cf1d43165b6f76fb"


def content_hash(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_new_json(path, value):
    """Never overwrite an earlier authorization or single-attempt marker."""
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def validated_identity(output):
    manifest = json.loads((output / "manifest.json").read_text())
    identity = manifest["identity"]
    if manifest.get("identity_sha256") != IDENTITY_SHA or content_hash(identity) != IDENTITY_SHA:
        raise ValueError("Sol identity differs from the specifically authorized recovery")
    sources = identity.get("code_sha256", {})
    if not sources:
        raise ValueError("Frozen source inventory is empty")
    for relative, digest in sources.items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Invalid frozen source path")
        for source in (ROOT / path, output / "runtime_code" / path):
            if not source.is_file() or file_hash(source) != digest:
                raise ValueError(f"Current or archived frozen source changed: {relative}")
    return identity


def already_complete(output):
    progress = json.loads((output / "progress.json").read_text())
    return (
        progress.get("status") == "complete"
        and progress.get("n_expected") == progress.get("n_complete_all_arms") == 1986
        and not progress.get("errors")
        and bool(progress.get("analysis_completed_at"))
        and (output / "analysis").is_dir()
    )


@contextmanager
def original_run_lock(output, poll_seconds=5):
    """Wait without signals; retain the original lock throughout quarantine."""
    with (output / ".run.lock").open("r+") as handle:
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(poll_seconds)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def quarantine_invalid_sc(output, recovery, identity):
    """Only the preidentified exact bytes may leave the active request cache."""
    trace_path = output / "reader_traces" / f"{CACHE_KEY}.json.gz"
    original = trace_path.read_bytes()
    if hashlib.sha256(original).hexdigest() != TRACE_SHA:
        raise ValueError("SC trace raw hash differs; refusing cache invalidation")
    stem = hashlib.sha256(QUESTION_ID.encode()).hexdigest()
    if (output / "stage_checkpoints" / "SC" / f"{stem}.json").exists():
        raise ValueError("SC checkpoint already exists; refusing cache invalidation")
    trace = json.loads(gzip.decompress(original))
    metadata = {"question_id": QUESTION_ID, "stage": "SC", "sample_id": "conv-48"}
    if (
        trace.get("schema_version") != 1
        or trace.get("status") != "complete"
        or trace.get("identity_sha256") != IDENTITY_SHA
        or content_hash(identity) != IDENTITY_SHA
        or trace.get("metadata") != metadata
        or trace.get("cache_key_sha256") != CACHE_KEY
        or content_hash([REQUEST_SHA, metadata]) != CACHE_KEY
        or trace.get("request_sha256") != REQUEST_SHA
        or content_hash([IDENTITY_SHA, trace.get("request")]) != REQUEST_SHA
        or trace.get("response_sha256") != RESPONSE_SHA
        or content_hash(trace.get("response")) != RESPONSE_SHA
    ):
        raise ValueError("SC response identity or content integrity differs")
    response = trace["response"]
    choices = response.get("choices", [])
    if (
        response.get("model") != "gpt-5.6-sol-2026-07-09"
        or len(choices) != 1
        or choices[0].get("finish_reason") != "stop"
    ):
        raise ValueError("SC response model or completion contract differs")
    payload = json.loads(choices[0]["message"]["content"])
    if (
        not isinstance(payload, dict)
        or "answer" not in payload
        or payload["answer"] is not None
        or payload.get("decision") != "abstain"
        or payload.get("support") != []
    ):
        raise ValueError("SC response is not the specifically audited null-answer failure")

    quarantine = recovery / "quarantine"
    quarantine.mkdir(parents=True, exist_ok=True)
    archived_path = quarantine / trace_path.name
    with archived_path.open("xb") as handle:
        handle.write(original)
        handle.flush()
        os.fsync(handle.fileno())
    if file_hash(archived_path) != TRACE_SHA:
        raise ValueError("Archived original response failed verification")
    audit = {
        "recorded_at": utc_now(),
        "authorization": (
            "Operational repair to complete the user-authorized Sol experiment; "
            "scope reviewed by the coordinating agent on 2026-09-17"
        ),
        "user_experiment_authorization": (
            "2037136333164175449这个appid（之前那五个的第一个）"
            "能调用gpt-5.6-sol(30RPM)你先用这个跑我们的实验"
        ),
        "question_id": QUESTION_ID,
        "stage": "SC",
        "checkpoint_identity_sha256": IDENTITY_SHA,
        "original_trace_path": str(trace_path),
        "quarantined_trace_path": str(archived_path),
        "original_trace_bytes": len(original),
        "original_trace_sha256": TRACE_SHA,
        "request_sha256": REQUEST_SHA,
        "response_sha256": RESPONSE_SHA,
        "failure": "JSON answer is null; frozen parser requires a nonempty string",
        "original_question_attempts_exhausted": 3,
        "original_sc_physical_http_requests": 1,
        "original_retry_behavior": "Two question retries replayed the same invalid cache",
        "protocol_deviation": (
            "One additional invocation of the original frozen runner after quarantining "
            "this schema-invalid response, retaining its original retry policy. This is "
            "an additional technical retry after the initial three question attempts, "
            "not an unchanged retry budget or an independent experimental repeat."
        ),
        "answer_hand_edited": False,
        "successful_checkpoints_preserved": True,
        "frozen_code_sha256": identity["code_sha256"],
        "recovery_script_sha256": file_hash(Path(__file__)),
    }
    write_new_json(recovery / "quarantine_audit.json", audit)
    # Recheck immediately before removing only this active-cache entry.
    if file_hash(trace_path) != TRACE_SHA:
        raise ValueError("SC trace changed during archival; leaving active cache intact")
    trace_path.unlink()
    return audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--poll-seconds", type=float, default=5)
    args = parser.parse_args(argv)
    if not 0 < args.poll_seconds <= 60:
        raise ValueError("Polling interval must be between 0 and 60 seconds")
    output = args.output_dir.resolve()
    validated_identity(output)
    if already_complete(output):
        print("Sol and final analysis are complete; no changes needed", flush=True)
        return 0
    recovery = output / "technical_recovery" / "sc_null_answer"
    recovery.mkdir(parents=True, exist_ok=True)
    with (recovery / ".recovery.lock").open("a+") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = recovery / "resume_once.json"
        if marker.exists():
            print("The single recovery invocation was already committed; not repeating", flush=True)
            return 1
        print("Waiting for the original Sol .run.lock to release naturally", flush=True)
        with original_run_lock(output, args.poll_seconds):
            identity = validated_identity(output)
            if already_complete(output):
                print("Sol completed naturally; no cache or result changes needed", flush=True)
                return 0
            quarantine_invalid_sc(output, recovery, identity)
            command = [
                sys.executable,
                str(ROOT / "scripts/run_propmem_cross_model.py"),
                "--output-dir", str(output), "--resume", "--analyze",
            ]
            write_new_json(marker, {
                "committed_at": utc_now(), "command": command,
                "checkpoint_identity_sha256": IDENTITY_SHA,
                "maximum_recovery_runner_invocations": 1,
                "policy": "A crash after this marker requires review; never auto-repeat",
            })
        print("Original SC response archived; resuming the frozen Sol runner once", flush=True)
        try:
            result = subprocess.run(
                command, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                check=False,
            )
            complete = already_complete(output)
            write_new_json(recovery / "outcome.json", {
                "finished_at": utc_now(), "runner_returncode": result.returncode,
                "all_answers_and_analysis_complete": complete,
                "additional_recovery_invocations_scheduled": 0,
            })
            return 0 if result.returncode == 0 and complete else 1
        except BaseException as exc:
            write_new_json(recovery / "outcome.json", {
                "finished_at": utc_now(), "error_type": type(exc).__name__,
                "additional_recovery_invocations_scheduled": 0,
            })
            raise


if __name__ == "__main__":
    raise SystemExit(main())
