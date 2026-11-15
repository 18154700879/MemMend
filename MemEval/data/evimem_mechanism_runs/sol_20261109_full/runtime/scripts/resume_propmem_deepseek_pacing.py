#!/usr/bin/env python3
"""Resume the existing DeepSeek campaign with an explicitly audited 28 RPM gate.

The original identity remains the checkpoint namespace, including its historical
pacing policy. Effective execution policy is recorded separately and surfaced in
all result artifacts. No frozen source or generation parameter is changed.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
import threading
import time
from pathlib import Path
from uuid import uuid4

import run_propmem_deepseek as frozen

from agents_memory.checkpoint import atomic_write_json, content_hash

EFFECTIVE_POLICY = {
    "scope": "Reader, Judge and all physical HTTP retries share one gate",
    "requests_per_minute": 28,
    "competing_run_dependency": None,
    "authorization": "User confirmed that Sol and DeepSeek have separate model RPM quotas",
}
AUTHORIZATION = "不是，这两个模型RPM是分开的，你直接按照28RPM去请求吧"


def append_event(path, value):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()


def validated_identity(output):
    manifest = json.loads((output / "manifest.json").read_text())
    identity = manifest["identity"]
    if (
        manifest.get("identity_sha256") != content_hash(identity)
        or identity.get("run_id") != "deepseek_nothinking_r1_20260917"
        or identity.get("model") != frozen.REQUESTED_MODEL
        or identity.get("appid") != frozen.EXPECTED_APPID
        or set(identity.get("code_sha256", {})) != set(frozen.DEPENDENCIES)
    ):
        raise ValueError("Existing DeepSeek checkpoint identity is invalid")
    for relative, digest in identity["code_sha256"].items():
        if any(
            not path.is_file() or frozen.sha(path) != digest
            for path in (frozen.ROOT / relative, output / "runtime_code" / relative)
        ):
            raise ValueError(f"Frozen source or archived code changed: {relative}")
    return identity


def wait_for_original_lock(output, *, poll_seconds=5):
    # Never truncate/create the original lock, and never signal the running process.
    with (output / ".run.lock").open("r+") as handle:
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(poll_seconds)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)
                return


class RuntimePacer:
    """Preserve the cache namespace while auditing the effective request gate."""

    def __init__(self, historical_policy, dispatch_path):
        self._historical_policy = copy.deepcopy(historical_policy)
        self.dispatch_path = dispatch_path
        self._lock = threading.Lock()
        # Also leave one full interval after the previous process releases its lock.
        self._last_started = time.monotonic()

    def public_dict(self):
        return copy.deepcopy(self._historical_policy)

    def wait(self):
        with self._lock:
            while (delay := self._last_started + 60 / 28 - time.monotonic()) > 0:
                time.sleep(delay)
            self._last_started = time.monotonic()
            append_event(self.dispatch_path, {
                "gate_released_at": frozen.utc_now(),
                "monotonic_seconds": self._last_started,
                "pid": os.getpid(),
                "effective_rpm": 28,
            })


def with_execution_metadata(persist, metadata):
    def wrapped(output, identity, records, expected, status, errors, started):
        progress = persist(output, identity, records, expected, status, errors, started)
        progress["execution_metadata"] = metadata
        atomic_write_json(output / "progress.json", progress)
        manifest_path = output / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest.update(execution_metadata=metadata, progress=progress)
        atomic_write_json(manifest_path, manifest)
        for arm in frozen.ARMS:
            path = output / arm / f"{arm}_results.json"
            payload = json.loads(path.read_text())
            payload.setdefault("experiment_metadata", {})["execution_override"] = metadata
            atomic_write_json(path, payload)
        return progress

    return wrapped


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--request-rpm", type=int, choices=(28,), default=28)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    identity = validated_identity(output)
    override_root = output / "execution_overrides"
    override_root.mkdir(exist_ok=True)
    with (override_root / ".launcher.lock").open("a+") as launcher_lock:
        fcntl.flock(launcher_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        directory = override_root / uuid4().hex
        directory.mkdir()
        record = {
            "created_at": frozen.utc_now(),
            "pid": os.getpid(),
            "checkpoint_identity_sha256": content_hash(identity),
            "historical_request_pacing": identity["request_pacing"],
            "effective_request_pacing": EFFECTIVE_POLICY,
            "user_authorization": AUTHORIZATION,
            "wrapper_sha256": frozen.sha(Path(__file__)),
            "identity_semantics": "Original checkpoint namespace; operational override follows",
        }
        authorization_path = directory / "authorization.json"
        atomic_write_json(authorization_path, record)
        (directory / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
        metadata = {
            "authorization_path": str(authorization_path),
            "authorization_sha256": frozen.sha(authorization_path),
            "effective_request_pacing": EFFECTIVE_POLICY,
            "events_path": str(directory / "events.jsonl"),
            "dispatch_gate_log": str(directory / "dispatches.jsonl"),
            "historical_identity_retained_for_checkpoint_compatibility": True,
        }

        def state(status, **fields):
            value = {"status": status, "updated_at": frozen.utc_now(),
                     "pid": os.getpid(), **fields}
            append_event(directory / "events.jsonl", value)
            atomic_write_json(directory / "state.json", value)

        state("waiting_for_original_lock")
        print("Waiting for existing DeepSeek lock; authorized effective pacing: fixed 28 RPM",
              flush=True)
        original_make_pacer, original_persist = frozen.make_pacer, frozen.persist_results
        try:
            wait_for_original_lock(output)
            if validated_identity(output) != identity:
                raise ValueError("DeepSeek identity changed while waiting")
            previous_progress = json.loads((output / "progress.json").read_text())
            if (
                previous_progress.get("status") == "complete"
                and previous_progress.get("n_complete_all_arms")
                == previous_progress.get("n_expected")
                and not previous_progress.get("errors")
            ):
                state("already_complete_no_restart")
                return
            state("running", previous_progress=previous_progress)
            pacer = RuntimePacer(identity["request_pacing"], directory / "dispatches.jsonl")
            frozen.make_pacer = lambda args: pacer
            frozen.persist_results = with_execution_metadata(original_persist, metadata)
            print("Effective request pacing is fixed 28 RPM, independent of Sol. "
                  "Frozen identity still records the historical checkpoint pacing policy.",
                  flush=True)
            frozen.main(["--output-dir", str(output), "--resume", "--analyze"])
            state("finished")
        except BaseException as exc:
            state("failed", error_type=type(exc).__name__)
            raise
        finally:
            frozen.make_pacer, frozen.persist_results = original_make_pacer, original_persist


if __name__ == "__main__":
    main()
