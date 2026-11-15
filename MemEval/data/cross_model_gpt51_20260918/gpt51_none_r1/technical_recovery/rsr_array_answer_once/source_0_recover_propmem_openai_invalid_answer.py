#!/usr/bin/env python3
"""Archive explicitly audited invalid RSR caches and resume a campaign once.

The additional technical retry preserves model, prompts, scoring, and accepted
checkpoints. It is recorded separately from the original retry budget.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import resume_propmem_openai_100rpm as pacing
import resume_propmem_sol_schema_failure as support

ROOT = Path(__file__).resolve().parents[1]
content_hash = support.content_hash
file_hash = support.file_hash
write_new_json = support.write_new_json
utc_now = support.utc_now


def validated_identity(output, plan):
    module = pacing.importlib.import_module(pacing.CAMPAIGNS[plan["campaign"]][0])
    identity = pacing.validated_identity(module, output, plan["campaign"])
    if content_hash(identity) != plan["identity_sha256"]:
        raise ValueError("Recovery plan does not match this frozen campaign")
    return identity


def quarantine_invalid_rsr(output, recovery, identity, entry):
    qid = entry["question_id"]
    cache_key = entry["cache_key_sha256"]
    if entry["stage"] != "RSR" or len(cache_key) != 64 or any(
        ch not in "0123456789abcdef" for ch in cache_key
    ):
        raise ValueError("Invalid recovery stage or cache key")
    source = output / "reader_traces" / f"{cache_key}.json.gz"
    raw = source.read_bytes()
    if support.hashlib.sha256(raw).hexdigest() != entry["trace_sha256"]:
        raise ValueError("Audited trace bytes changed")
    stem = support.hashlib.sha256(qid.encode()).hexdigest()
    if list((output / "stage_checkpoints").glob(f"*/{stem}.json")) or any(
        (output / arm / "result_checkpoints" / f"{stem}.json").exists()
        for arm in identity["arms"]
    ):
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
    if not isinstance(payload, dict) or not isinstance(payload.get("answer"), list):
        raise ValueError("Not the audited array-answer schema failure")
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
        "checkpoint_identity_sha256": identity_sha,
        "original_trace_path": str(source), "archived_trace_path": str(archive),
        "failure": "RSR answer is a JSON array; frozen parser requires a nonempty string",
        "answer_hand_edited": False, "successful_checkpoints_preserved": True,
        "original_retry_behavior": "Question retries replayed the same invalid cache",
        "protocol_deviation": "One additional original-runner invocation after archival",
    }
    write_new_json(recovery / f"quarantine_{cache_key}.json", audit)
    if file_hash(source) != entry["trace_sha256"]:
        raise ValueError("Active cache changed during archival")
    source.unlink()
    return audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args(argv)
    output, plan_path = args.output_dir.resolve(), args.plan.resolve()
    plan = json.loads(plan_path.read_text())
    if plan.get("schema_version") != 1 or not plan.get("failures"):
        raise ValueError("An explicit nonempty recovery plan is required")
    validated_identity(output, plan)
    recovery = output / "technical_recovery" / "rsr_array_answer_once"
    recovery.mkdir(parents=True, exist_ok=True)
    with (recovery / ".recovery.lock").open("a+") as guard:
        support.fcntl.flock(guard, support.fcntl.LOCK_EX | support.fcntl.LOCK_NB)
        marker = recovery / "resume_once.json"
        if marker.exists():
            print("Single recovery invocation already committed; not repeating", flush=True)
            return 0 if support.already_complete(output) else 1
        if support.already_complete(output):
            return 0
        sources = [Path(__file__).resolve(), Path(pacing.__file__).resolve(),
                   Path(support.__file__).resolve(), plan_path]
        hashes = {str(p): file_hash(p) for p in sources}
        write_new_json(recovery / "prepared.json", {
            "prepared_at": utc_now(), "pid": os.getpid(),
            "identity_sha256": plan["identity_sha256"], "source_sha256": hashes,
            "maximum_recovery_runner_invocations": 1,
        })
        for index, path in enumerate(sources):
            (recovery / f"source_{index}_{path.name}").write_bytes(path.read_bytes())
        print("Waiting for current 100 RPM batch to finish naturally", flush=True)
        with ExitStack() as locks:
            # Wait for the outer pacing wrapper as well as the original runner.
            outer = locks.enter_context(
                (output / "execution_overrides/.resume100.launcher.lock").open("r+")
            )
            support.fcntl.flock(outer, support.fcntl.LOCK_EX)
            locks.enter_context(support.original_run_lock(output))
            identity = validated_identity(output, plan)
            if any(file_hash(Path(path)) != digest for path, digest in hashes.items()):
                raise ValueError("Recovery source or plan changed while waiting")
            if support.already_complete(output):
                return 0
            progress = json.loads((output / "progress.json").read_text())
            for entry in plan["failures"]:
                quarantine_invalid_rsr(output, recovery, identity, entry)
            command = [sys.executable, str(ROOT / "scripts/resume_propmem_openai_100rpm.py"),
                       "--campaign", plan["campaign"], "--output-dir", str(output)]
            write_new_json(marker, {
                "committed_at": utc_now(), "command": command,
                "checkpoint_identity_sha256": plan["identity_sha256"],
                "previous_progress": progress, "maximum_recovery_runner_invocations": 1,
                "extra_retry_policy": "Original per-question retry policy, one invocation only",
            })
        print("Invalid caches archived; resuming once at 100 RPM", flush=True)
        result = subprocess.run(command, cwd=ROOT, check=False)
        complete = support.already_complete(output)
        write_new_json(recovery / "outcome.json", {
            "finished_at": utc_now(), "runner_returncode": result.returncode,
            "all_answers_and_analysis_complete": complete,
            "additional_recovery_invocations_scheduled": 0,
        })
        return 0 if result.returncode == 0 and complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
