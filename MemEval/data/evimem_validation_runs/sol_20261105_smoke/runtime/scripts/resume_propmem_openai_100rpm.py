#!/usr/bin/env python3
"""Resume GPT-4o or GPT-5.1 at an audited 100 RPM without changing checkpoints.

The historical 28 RPM policy remains in the frozen cache identity. Execution
metadata and dispatch logs record the effective 100 RPM physical-request gate.
The wrapper waits for the original process to release its lock before resuming.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import importlib
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from agents_memory.checkpoint import atomic_write_json, content_hash

AUTHORIZATION = "都换成100RPM"
EFFECTIVE_RPM = 100
CAMPAIGNS = {
    "gpt4o": ("run_propmem_gpt4o", "gpt4o_2024_11_20_r1_20260918"),
    "gpt51": ("run_propmem_gpt51", "gpt51_none_r1_20260918"),
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def append_event(path, value):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()


def validated_identity(module, output, campaign):
    manifest = json.loads((output / "manifest.json").read_text())
    identity = manifest["identity"]
    if (
        manifest.get("identity_sha256") != content_hash(identity)
        or identity.get("run_id") != CAMPAIGNS[campaign][1]
        or identity.get("model") != module.REQUESTED_MODEL
        or identity.get("appid") != module.EXPECTED_APPID
        or identity.get("credential_key_index") != 0
        or identity.get("credential_pool_size") != 1
        or set(identity.get("code_sha256", {})) != set(module.DEPENDENCIES)
    ):
        raise ValueError("Existing campaign identity or first-credential policy is invalid")
    for relative, digest in identity["code_sha256"].items():
        for path in (module.ROOT / relative, output / "runtime_code" / relative):
            if not path.is_file() or module.sha(path) != digest:
                raise ValueError(f"Frozen source or archived code changed: {relative}")
    return identity


def wait_for_original_lock(output, *, poll_seconds=2):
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
    """Keep cache identity stable while pacing physical attempts at 100 RPM."""

    def __init__(self, historical_policy, dispatch_path):
        self._historical_policy = copy.deepcopy(historical_policy)
        self.dispatch_path = dispatch_path
        self._lock = threading.Lock()
        self._last_started = time.monotonic()

    def public_dict(self):
        return copy.deepcopy(self._historical_policy)

    def wait(self):
        with self._lock:
            while (delay := self._last_started + 60 / EFFECTIVE_RPM - time.monotonic()) > 0:
                time.sleep(delay)
            self._last_started = time.monotonic()
            append_event(self.dispatch_path, {
                "gate_released_at": utc_now(),
                "monotonic_seconds": self._last_started,
                "pid": os.getpid(),
                "effective_rpm": EFFECTIVE_RPM,
            })


def with_execution_metadata(module, persist, metadata):
    def wrapped(output, identity, records, expected, status, errors, started):
        progress = persist(output, identity, records, expected, status, errors, started)
        progress["execution_metadata"] = copy.deepcopy(metadata)
        atomic_write_json(output / "progress.json", progress)
        manifest_path = output / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest.update(execution_metadata=metadata, progress=progress)
        atomic_write_json(manifest_path, manifest)
        for arm in module.ARMS:
            path = output / arm / f"{arm}_results.json"
            payload = json.loads(path.read_text())
            payload.setdefault("experiment_metadata", {})["execution_override"] = metadata
            atomic_write_json(path, payload)
        return progress

    return wrapped


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", choices=tuple(CAMPAIGNS), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--request-rpm", type=int, choices=(100,), default=100)
    args = parser.parse_args(argv)
    module = importlib.import_module(CAMPAIGNS[args.campaign][0])
    output = args.output_dir.resolve()
    identity = validated_identity(module, output, args.campaign)
    effective_policy = {
        "scope": "Reader, Judge and all physical HTTP retries share one gate",
        "requests_per_minute": EFFECTIVE_RPM,
        "authorized_request_rpm": 100,
        "model": identity["model"],
        "competing_run_dependency": False,
        "authorization": AUTHORIZATION,
    }
    override_root = output / "execution_overrides"
    override_root.mkdir(exist_ok=True)
    with (override_root / ".resume100.launcher.lock").open("a+") as launcher_lock:
        fcntl.flock(launcher_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        directory = override_root / uuid4().hex
        directory.mkdir()
        source = Path(__file__).resolve()
        wrapper_hash = module.sha(source)
        prior_metadata = json.loads((output / "manifest.json").read_text()).get(
            "execution_metadata"
        )
        record = {
            "created_at": utc_now(),
            "pid": os.getpid(),
            "checkpoint_identity_sha256": content_hash(identity),
            "historical_request_pacing": identity["request_pacing"],
            "effective_request_pacing": effective_policy,
            "user_authorization": AUTHORIZATION,
            "wrapper_sha256": wrapper_hash,
            "previous_execution_override": prior_metadata,
            "identity_semantics": (
                "Original checkpoint identity and model parameters retained; "
                "only the physical HTTP request gate is now 100 RPM"
            ),
        }
        authorization_path = directory / "authorization.json"
        atomic_write_json(authorization_path, record)
        (directory / source.name).write_bytes(source.read_bytes())
        metadata = {
            "authorization_path": str(authorization_path),
            "authorization_sha256": module.sha(authorization_path),
            "effective_request_pacing": effective_policy,
            "previous_execution_override": prior_metadata,
            "events_path": str(directory / "events.jsonl"),
            "dispatch_gate_log": str(directory / "dispatches.jsonl"),
            "historical_identity_retained_for_checkpoint_compatibility": True,
        }

        def state(status, **fields):
            value = {"status": status, "updated_at": utc_now(),
                     "pid": os.getpid(), **fields}
            append_event(directory / "events.jsonl", value)
            atomic_write_json(directory / "state.json", value)

        state("waiting_for_original_lock")
        print(f"Waiting for {identity['model']} run lock; effective rate will be 100 RPM",
              flush=True)
        original_make_pacer, original_persist = module.make_pacer, module.persist_results
        try:
            wait_for_original_lock(output)
            if validated_identity(module, output, args.campaign) != identity:
                raise ValueError("Campaign identity changed while waiting")
            if module.sha(source) != wrapper_hash:
                raise ValueError("Resume wrapper source changed while waiting")
            progress = json.loads((output / "progress.json").read_text())
            if (progress.get("status") == "complete"
                    and progress.get("n_complete_all_arms") == progress.get("n_expected")
                    and not progress.get("errors")):
                state("already_complete_no_restart")
                return
            state("running", previous_progress=progress)
            pacer = RuntimePacer(identity["request_pacing"], directory / "dispatches.jsonl")
            module.make_pacer = lambda args: pacer
            module.persist_results = with_execution_metadata(module, original_persist, metadata)
            print("Effective rate: 100 RPM. Resuming all saved checkpoints; historical "
                  "identity retains 28 RPM and execution_metadata records this override.",
                  flush=True)
            module.main(["--output-dir", str(output), "--resume", "--analyze"])
            state("finished")
        except BaseException as exc:
            state("failed", error_type=type(exc).__name__)
            raise
        finally:
            module.make_pacer, module.persist_results = original_make_pacer, original_persist


if __name__ == "__main__":
    main()
