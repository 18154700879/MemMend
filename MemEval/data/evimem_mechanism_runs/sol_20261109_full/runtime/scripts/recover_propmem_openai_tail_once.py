#!/usr/bin/env python3
"""Inspect terminal schema failures after the first repair and resume at most once.

Only two audited RSR JSON contract failures qualify: an array-valued ``answer``,
or a missing ``answer`` with a nonempty string in ``answers``. Original response
bytes are archived; no answer, prompt, model setting, or accepted checkpoint is
rewritten. This is an additional technical retry, not an independent replicate.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path

import resume_propmem_openai_100rpm as pacing
import resume_propmem_sol_schema_failure as support

ROOT = Path(__file__).resolve().parents[1]
ERROR_MESSAGE = "Reader JSON response has no nonempty answer"
TERMINAL_STATUSES = {"interrupted", "canary_complete", "answers_complete", "complete"}
content_hash = support.content_hash
file_hash = support.file_hash
write_new_json = support.write_new_json
utc_now = support.utc_now


def validated_identity(output, campaign):
    module = pacing.importlib.import_module(pacing.CAMPAIGNS[campaign][0])
    return pacing.validated_identity(module, output, campaign)


def failure_kind(payload):
    if not isinstance(payload, dict):
        return None
    if isinstance(payload.get("answer"), list):
        return "answer_array"
    if ("answer" not in payload and isinstance(payload.get("answers"), str)
            and payload["answers"].strip()):
        return "plural_answers_string"
    return None


def validated_trace(output, identity, entry):
    """Read-only preflight, repeated immediately before any archival."""
    qid, cache_key = entry["question_id"], entry["cache_key_sha256"]
    if (entry["stage"] != "RSR" or len(cache_key) != 64
            or any(ch not in "0123456789abcdef" for ch in cache_key)):
        raise ValueError("Invalid recovery stage or cache key")
    source = output / "reader_traces" / f"{cache_key}.json.gz"
    if source.is_symlink():
        raise ValueError("An active trace must not be a symlink")
    raw = source.read_bytes()
    if support.hashlib.sha256(raw).hexdigest() != entry["trace_sha256"]:
        raise ValueError("Audited trace bytes changed")
    stem = support.hashlib.sha256(qid.encode()).hexdigest()
    if (list((output / "stage_checkpoints").glob(f"*/{stem}.json"))
            or list(output.glob(f"*/result_checkpoints/{stem}.json"))):
        raise ValueError("Accepted checkpoint exists; refusing cache invalidation")
    trace = json.loads(gzip.decompress(raw))
    metadata = {"question_id": qid, "stage": "RSR", "sample_id": qid.split(":")[0]}
    request_sha, response_sha = entry["request_sha256"], entry["response_sha256"]
    identity_sha = content_hash(identity)
    if (trace.get("schema_version") != 1 or trace.get("status") != "complete"
            or trace.get("identity_sha256") != identity_sha
            or trace.get("metadata") != metadata
            or trace.get("cache_key_sha256") != cache_key
            or content_hash([request_sha, metadata]) != cache_key
            or trace.get("request_sha256") != request_sha
            or content_hash([identity_sha, trace.get("request")]) != request_sha
            or trace.get("response_sha256") != response_sha
            or content_hash(trace.get("response")) != response_sha):
        raise ValueError("Audited request or response identity changed")
    request, response = trace["request"], trace["response"]
    choices = response.get("choices", [])
    if (request.get("model") != identity["model"]
            or request.get("response_format") != {"type": "json_object"}
            or response.get("model") not in {
                identity["model"], identity.get("observed_response_model")
            }
            or len(choices) != 1 or choices[0].get("finish_reason") != "stop"):
        raise ValueError("Audited model or completion contract changed")
    payload = json.loads(choices[0]["message"]["content"])
    kind = failure_kind(payload)
    if kind is None or kind != entry["failure_kind"]:
        raise ValueError("Not one of the two audited RSR schema failures")
    return source, raw


def discover_invalid_rsr(output, identity, progress):
    """Select only unique complete RSR traces for matching terminal errors."""
    if progress.get("status") not in TERMINAL_STATUSES:
        return []
    errors = progress.get("errors", {})
    if not isinstance(errors, dict):
        return []
    candidates = {
        qid: [] for qid, error in errors.items()
        if isinstance(qid, str) and isinstance(error, dict)
        and isinstance(error.get("message"), str)
        and ERROR_MESSAGE in error["message"]
    }
    if not candidates:
        return []
    for path in sorted((output / "reader_traces").glob("*.json.gz")):
        if path.is_symlink():
            continue
        try:
            raw = path.read_bytes()
            trace = json.loads(gzip.decompress(raw))
        except (OSError, EOFError, UnicodeError, ValueError):
            continue
        if not isinstance(trace, dict) or not isinstance(trace.get("metadata"), dict):
            continue
        metadata = trace["metadata"]
        qid = metadata.get("question_id")
        if (isinstance(qid, str) and qid in candidates
                and metadata.get("stage") == "RSR" and trace.get("status") == "complete"):
            candidates[qid].append((path, raw, trace))
    entries = []
    for qid, matches in sorted(candidates.items()):
        # An ambiguous cache history must never be resolved by choosing an answer.
        if len(matches) != 1:
            continue
        path, raw, trace = matches[0]
        try:
            payload = json.loads(trace["response"]["choices"][0]["message"]["content"])
            kind = failure_kind(payload)
            if kind is None:
                continue
            entry = {
                "question_id": qid,
                "stage": "RSR",
                "cache_key_sha256": trace["cache_key_sha256"],
                "trace_sha256": support.hashlib.sha256(raw).hexdigest(),
                "request_sha256": trace["request_sha256"],
                "response_sha256": trace["response_sha256"],
                "failure_kind": kind,
            }
            if path.name != f"{entry['cache_key_sha256']}.json.gz":
                continue
            validated_trace(output, identity, entry)
        except (OSError, EOFError, UnicodeError, ValueError, KeyError, TypeError, IndexError):
            continue
        entries.append(entry)
    return entries


def quarantine_invalid_rsr(output, recovery, identity, entry):
    source, raw = validated_trace(output, identity, entry)
    archive = recovery / "quarantine" / source.name
    archive.parent.mkdir(parents=True, exist_ok=True)
    with archive.open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    if file_hash(archive) != entry["trace_sha256"]:
        raise ValueError("Archive verification failed")
    audit = {
        "recorded_at": utc_now(), **entry,
        "checkpoint_identity_sha256": content_hash(identity),
        "original_trace_path": str(source), "archived_trace_path": str(archive),
        "answer_hand_edited": False, "successful_checkpoints_preserved": True,
        "original_retry_behavior": "Question retries replayed the same invalid cache",
        "protocol_deviation": "One additional technical tail-recovery runner invocation",
    }
    write_new_json(recovery / f"quarantine_{entry['cache_key_sha256']}.json", audit)
    # Revalidate the schema, hashes and absence of accepted checkpoints before removal.
    validated_trace(output, identity, entry)
    source.unlink()
    return audit


@contextmanager
def wait_for_lock(path):
    with path.open("r+") as handle:
        while True:
            try:
                support.fcntl.flock(handle, support.fcntl.LOCK_EX | support.fcntl.LOCK_NB)
                break
            except BlockingIOError:
                support.time.sleep(5)
        try:
            yield
        finally:
            support.fcntl.flock(handle, support.fcntl.LOCK_UN)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--campaign", choices=tuple(pacing.CAMPAIGNS), required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    identity = validated_identity(output, args.campaign)
    identity_sha = content_hash(identity)
    recovery = output / "technical_recovery/rsr_array_answer_tail_once"
    recovery.mkdir(parents=True, exist_ok=True)
    with (recovery / ".recovery.lock").open("a+") as guard:
        support.fcntl.flock(guard, support.fcntl.LOCK_EX | support.fcntl.LOCK_NB)
        marker, outcome_path = recovery / "resume_once.json", recovery / "outcome.json"
        if marker.exists():
            print("The single tail recovery invocation is committed; not repeating", flush=True)
            return 0 if support.already_complete(output) else 1
        if outcome_path.exists():
            print("Tail inspection already finished without a resume; not repeating", flush=True)
            return 0
        sources = [Path(__file__).resolve(), Path(pacing.__file__).resolve(),
                   Path(support.__file__).resolve()]
        hashes = {str(path): file_hash(path) for path in sources}
        write_new_json(recovery / "prepared.json", {
            "prepared_at": utc_now(), "pid": os.getpid(), "campaign": args.campaign,
            "identity_sha256": identity_sha, "source_sha256": hashes,
            "maximum_recovery_runner_invocations": 1,
            "policy": "A crash requires review; never repeat this inspection automatically",
        })
        for index, path in enumerate(sources):
            (recovery / f"source_{index}_{path.name}").write_bytes(path.read_bytes())
        print("Waiting for the first schema repair and its 100 RPM runner to finish", flush=True)
        with ExitStack() as locks:
            locks.enter_context(wait_for_lock(
                output / "technical_recovery/rsr_array_answer_once/.recovery.lock"
            ))
            locks.enter_context(wait_for_lock(
                output / "execution_overrides/.resume100.launcher.lock"
            ))
            locks.enter_context(support.original_run_lock(output))
            if content_hash(validated_identity(output, args.campaign)) != identity_sha:
                raise ValueError("Frozen campaign identity changed while waiting")
            if any(file_hash(Path(path)) != digest for path, digest in hashes.items()):
                raise ValueError("Tail recovery source changed while waiting")
            progress = json.loads((output / "progress.json").read_text())
            complete = support.already_complete(output)
            entries = [] if complete else discover_invalid_rsr(output, identity, progress)
            if not entries:
                write_new_json(outcome_path, {
                    "finished_at": utc_now(), "status": "no_op",
                    "reason": (
                        "already_complete" if complete else "no_matching_terminal_schema_failure"
                    ),
                    "all_answers_and_analysis_complete": complete,
                    "remaining_errors": progress.get("errors", {}),
                    "progress_status": progress.get("status"),
                    "additional_recovery_invocations_scheduled": 0,
                    "additional_runner_invocations": 0,
                })
                print("No matching terminal schema failure; no runner invocation", flush=True)
                return 0
            plan = {
                "schema_version": 1, "campaign": args.campaign,
                "identity_sha256": identity_sha, "failures": entries,
                "selection": (
                    "Terminal parser errors; unique complete RSR trace; audited schema only"
                ),
                "terminal_progress_sha256": file_hash(output / "progress.json"),
                "source_sha256": hashes,
                "maximum_recovery_runner_invocations": 1,
                "extra_retry_policy": (
                    "Original per-question retry policy; one additional invocation"
                ),
                "independent_experimental_repeat": False,
            }
            plan_path = recovery / "plan.json"
            write_new_json(plan_path, plan)
            plan_sha = file_hash(plan_path)
            for entry in entries:
                quarantine_invalid_rsr(output, recovery, identity, entry)
            command = [sys.executable, str(ROOT / "scripts/resume_propmem_openai_100rpm.py"),
                       "--campaign", args.campaign, "--output-dir", str(output)]
            write_new_json(marker, {
                "committed_at": utc_now(), "command": command,
                "checkpoint_identity_sha256": identity_sha,
                "plan_path": str(plan_path), "plan_sha256": plan_sha,
                "previous_progress": progress, "maximum_recovery_runner_invocations": 1,
                "extra_retry_policy": "Original per-question retry policy, one invocation only",
            })
        print(f"Archived {len(entries)} schema-invalid caches; resuming once at 100 RPM",
              flush=True)
        try:
            result = subprocess.run(command, cwd=ROOT, check=False)
            complete = support.already_complete(output)
            remaining = json.loads((output / "progress.json").read_text())
            write_new_json(outcome_path, {
                "finished_at": utc_now(), "runner_returncode": result.returncode,
                "all_answers_and_analysis_complete": complete,
                "remaining_errors": remaining.get("errors", {}),
                "progress_status": remaining.get("status"),
                "additional_runner_invocations": 1,
                "additional_recovery_invocations_scheduled": 0,
            })
            return 0 if result.returncode == 0 and complete else 1
        except BaseException as exc:
            if not outcome_path.exists():
                write_new_json(outcome_path, {
                    "finished_at": utc_now(), "error_type": type(exc).__name__,
                    "maximum_runner_invocations_committed": 1,
                    "additional_recovery_invocations_scheduled": 0,
                })
            raise


if __name__ == "__main__":
    raise SystemExit(main())
