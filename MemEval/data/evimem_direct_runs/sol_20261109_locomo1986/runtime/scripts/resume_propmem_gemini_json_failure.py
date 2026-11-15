#!/usr/bin/env python3
"""Archive one audited malformed Gemini LR response and resume exactly once.

Generation code, prompts, answers, scores and successful checkpoints stay frozen.
The additional technical retry is recorded separately from the original budget.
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
DEFAULT_OUTPUT = ROOT / "data/cross_model_gemini_20260917/gemini_low_r1"
IDENTITY_SHA = "ed562e61c37a7d3c5d75fc594aee7ffbcc38948e591083b56d58cde25c7c3cd8"
QUESTION_ID = "conv-41:57:d9a3db56a2d093d8bd1a07f0cad7df5529772f26ca21bc851e9d639f6be576e3"
CACHE_KEY = "9d53d68d9065096752100d19ce9ab2dfcc36aff6b623a492fd158776c1501c29"
TRACE_SHA = "03a0a6b24fa3d2967d3da7c3f998115c5cd12030cbe737669dd362f4a3ed92fd"
REQUEST_SHA = "498a3df78f1ebebea56b9a31cf06e83b0b072c35621900b4fd8cf04ea8105694"
RESPONSE_SHA = "e309232bad0b2130fd040282eb3ee756fa41f46e99b035d72149b3f86f5e41b4"
MODEL_CONTRACT = {
    "requested_model": "gemini-3.8-flash",
    "observed_response_model": "google/gemini-3.8-flash",
    "response_alias_validation": "explicit_request_and_preflight_observed_aliases",
    "allowed_response_models": ["gemini-3.8-flash", "google/gemini-3.8-flash"],
    "allow_dated_suffix": True,
}


def content_hash(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_new_json(path, value):
    """Never overwrite an audit or an already committed single-attempt marker."""
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def validated_identity(output):
    manifest = json.loads((output / "manifest.json").read_text())
    identity = manifest["identity"]
    if manifest.get("identity_sha256") != IDENTITY_SHA or content_hash(identity) != IDENTITY_SHA:
        raise ValueError("Gemini identity differs from the specifically audited recovery")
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
    """Wait without signals and hold the original run lock during quarantine."""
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


def quarantine_invalid_lr(output, recovery, identity):
    """Only the exact preidentified, invalid JSON response may leave the cache."""
    trace_path = output / "reader_traces" / f"{CACHE_KEY}.json.gz"
    original = trace_path.read_bytes()
    if hashlib.sha256(original).hexdigest() != TRACE_SHA:
        raise ValueError("LR trace raw hash differs; refusing cache invalidation")
    stem = hashlib.sha256(QUESTION_ID.encode()).hexdigest()
    if (output / "stage_checkpoints" / "LR" / f"{stem}.json").exists():
        raise ValueError("LR checkpoint already exists; refusing cache invalidation")
    trace = json.loads(gzip.decompress(original))
    metadata = {"question_id": QUESTION_ID, "stage": "LR", "sample_id": "conv-41"}
    if (
        trace.get("schema_version") != 1
        or trace.get("status") != "complete"
        or trace.get("identity_sha256") != IDENTITY_SHA
        or content_hash(identity) != IDENTITY_SHA
        or trace.get("metadata") != metadata
        or trace.get("model_contract") != MODEL_CONTRACT
        or trace.get("model_contract_sha256") != content_hash(MODEL_CONTRACT)
        or trace.get("requested_model") != "gemini-3.8-flash"
        or trace.get("returned_model") != "google/gemini-3.8-flash"
        or trace.get("cache_key_sha256") != CACHE_KEY
        or content_hash([REQUEST_SHA, metadata]) != CACHE_KEY
        or trace.get("request_sha256") != REQUEST_SHA
        or content_hash([IDENTITY_SHA, MODEL_CONTRACT, trace.get("request")]) != REQUEST_SHA
        or trace.get("response_sha256") != RESPONSE_SHA
        or content_hash(trace.get("response")) != RESPONSE_SHA
    ):
        raise ValueError("LR response identity or content integrity differs")
    response = trace["response"]
    choices = response.get("choices", [])
    if (
        response.get("model") != "google/gemini-3.8-flash"
        or len(choices) != 1
        or choices[0].get("finish_reason") != "stop"
    ):
        raise ValueError("LR response model or completion contract differs")
    content = choices[0]["message"]["content"]
    if not isinstance(content, str) or not content.startswith('{"answer":""'):
        raise ValueError("LR response does not match the audited doubled-quote failure")
    try:
        json.loads(content)
    except json.JSONDecodeError as exc:
        if exc.pos != 12 or exc.msg != "Expecting ',' delimiter":
            raise ValueError("LR response has a different JSON failure") from exc
    else:
        raise ValueError("LR response is valid JSON; refusing cache invalidation")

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
            "Operational repair to complete the user-authorized Gemini experiment; "
            "scope reviewed by the coordinating agent on 2026-09-17"
        ),
        "user_experiment_authorization": "gemini-3.8-flash这个的RPM100，也并行跑",
        "question_id": QUESTION_ID,
        "stage": "LR",
        "checkpoint_identity_sha256": IDENTITY_SHA,
        "model_contract_sha256": content_hash(MODEL_CONTRACT),
        "original_trace_path": str(trace_path),
        "quarantined_trace_path": str(archived_path),
        "original_trace_bytes": len(original),
        "original_trace_sha256": TRACE_SHA,
        "request_sha256": REQUEST_SHA,
        "response_sha256": RESPONSE_SHA,
        "failure": (
            "Unescaped doubled answer quotes produce JSONDecodeError at character 12; "
            "the frozen parser requires valid JSON with a nonempty string answer"
        ),
        "original_question_attempts_exhausted": 3,
        "original_lr_physical_http_requests": 1,
        "original_retry_behavior": "Two question retries replayed the same invalid cache",
        "protocol_deviation": (
            "One additional invocation of the original frozen runner after quarantining "
            "this malformed JSON response, retaining its original retry policy. This is "
            "an additional technical retry after the initial three question attempts, "
            "not an unchanged retry budget or an independent experimental repeat."
        ),
        "answer_hand_edited": False,
        "successful_checkpoints_preserved": True,
        "frozen_code_sha256": identity["code_sha256"],
        "recovery_script_sha256": file_hash(Path(__file__)),
    }
    write_new_json(recovery / "quarantine_audit.json", audit)
    if file_hash(trace_path) != TRACE_SHA:
        raise ValueError("LR trace changed during archival; leaving active cache intact")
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
        print("Gemini and final analysis are complete; no changes needed", flush=True)
        return 0
    recovery = output / "technical_recovery" / "lr_malformed_json"
    recovery.mkdir(parents=True, exist_ok=True)
    with (recovery / ".recovery.lock").open("a+") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = recovery / "resume_once.json"
        if marker.exists():
            print("The single recovery invocation was already committed; not repeating", flush=True)
            return 1
        print("Waiting for the original Gemini .run.lock to release naturally", flush=True)
        with original_run_lock(output, args.poll_seconds):
            identity = validated_identity(output)
            if already_complete(output):
                print("Gemini completed naturally; no cache or result changes needed", flush=True)
                return 0
            quarantine_invalid_lr(output, recovery, identity)
            command = [
                sys.executable,
                str(ROOT / "scripts/run_propmem_gemini.py"),
                "--output-dir", str(output), "--resume", "--analyze",
            ]
            write_new_json(marker, {
                "committed_at": utc_now(), "command": command,
                "checkpoint_identity_sha256": IDENTITY_SHA,
                "maximum_recovery_runner_invocations": 1,
                "policy": "A crash after this marker requires review; never auto-repeat",
            })
        print("Original LR response archived; resuming the frozen Gemini runner once", flush=True)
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
