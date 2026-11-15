#!/usr/bin/env python3
"""Resume existing DeepSeek checkpoints at 98 RPM within the authorized 100 RPM quota.

The unchanged base CLI and checkpoint identity still contain historical pacing
defaults. Only this wrapper's audited HTTP gate controls the effective 98 RPM.
It waits for the active run to release its lock and never signals that process.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import time
from pathlib import Path
from uuid import uuid4

import resume_propmem_deepseek_pacing as previous

from agents_memory.checkpoint import atomic_write_json, content_hash

frozen = previous.frozen
AUTHORIZATION = "DeepSeek V4.1 Flash（模型名是deepseek-v4-flash）这个也提到100RPM了"
EFFECTIVE_RPM = 98
EFFECTIVE_POLICY = {
    "scope": "Reader, Judge and all physical HTTP retries share one gate",
    "requests_per_minute": EFFECTIVE_RPM,
    "authorized_model_quota_rpm": 100,
    "authorized_model": "deepseek-v4-flash",
    "competing_run_dependency": None,
    "authorization": AUTHORIZATION,
}


class RuntimePacer(previous.RuntimePacer):
    """Retain historical public identity while gating every attempt at 98 RPM."""

    def wait(self):
        with self._lock:
            while (delay := self._last_started + 60 / EFFECTIVE_RPM - time.monotonic()) > 0:
                time.sleep(delay)
            self._last_started = time.monotonic()
            previous.append_event(self.dispatch_path, {
                "gate_released_at": frozen.utc_now(),
                "monotonic_seconds": self._last_started,
                "pid": os.getpid(),
                "effective_rpm": EFFECTIVE_RPM,
            })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--request-rpm", type=int, choices=(EFFECTIVE_RPM,), default=EFFECTIVE_RPM)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    identity = previous.validated_identity(output)
    override_root = output / "execution_overrides"
    override_root.mkdir(exist_ok=True)
    # The 28 RPM wrapper owns .launcher.lock for its whole lifetime. A distinct
    # watcher lock allows this replacement to wait without competing with it.
    with (override_root / ".resume100.launcher.lock").open("a+") as launcher_lock:
        fcntl.flock(launcher_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        directory = override_root / uuid4().hex
        directory.mkdir()
        sources = [Path(__file__).resolve(), Path(previous.__file__).resolve()]
        source_hashes = {str(path): frozen.sha(path) for path in sources}
        prior_metadata = json.loads((output / "manifest.json").read_text()).get(
            "execution_metadata"
        )
        record = {
            "created_at": frozen.utc_now(),
            "pid": os.getpid(),
            "checkpoint_identity_sha256": content_hash(identity),
            "historical_request_pacing": identity["request_pacing"],
            "effective_request_pacing": EFFECTIVE_POLICY,
            "user_authorization": AUTHORIZATION,
            "wrapper_sha256": frozen.sha(Path(__file__)),
            "wrapper_source_sha256": source_hashes,
            "previous_execution_override": prior_metadata,
            "identity_semantics": (
                "Original checkpoint namespace and base CLI defaults retained; "
                "effective operational gate is fixed 98 RPM"
            ),
        }
        authorization_path = directory / "authorization.json"
        atomic_write_json(authorization_path, record)
        for path in sources:
            (directory / path.name).write_bytes(path.read_bytes())
        metadata = {
            "authorization_path": str(authorization_path),
            "authorization_sha256": frozen.sha(authorization_path),
            "effective_request_pacing": EFFECTIVE_POLICY,
            "previous_execution_override": prior_metadata,
            "events_path": str(directory / "events.jsonl"),
            "dispatch_gate_log": str(directory / "dispatches.jsonl"),
            "historical_identity_retained_for_checkpoint_compatibility": True,
        }

        def state(status, **fields):
            value = {"status": status, "updated_at": frozen.utc_now(),
                     "pid": os.getpid(), **fields}
            previous.append_event(directory / "events.jsonl", value)
            atomic_write_json(directory / "state.json", value)

        state("waiting_for_original_lock")
        print("Waiting for existing DeepSeek lock; authorized effective pacing: 98 RPM "
              "within the 100 RPM model quota", flush=True)
        original_make_pacer, original_persist = frozen.make_pacer, frozen.persist_results
        try:
            previous.wait_for_original_lock(output)
            if previous.validated_identity(output) != identity:
                raise ValueError("DeepSeek identity changed while waiting")
            if any(frozen.sha(Path(path)) != digest for path, digest in source_hashes.items()):
                raise ValueError("Resume wrapper source changed while waiting")
            progress = json.loads((output / "progress.json").read_text())
            if (
                progress.get("status") == "complete"
                and progress.get("n_complete_all_arms") == progress.get("n_expected")
                and not progress.get("errors")
            ):
                state("already_complete_no_restart")
                return
            state("running", previous_progress=progress)
            pacer = RuntimePacer(identity["request_pacing"], directory / "dispatches.jsonl")
            frozen.make_pacer = lambda args: pacer
            frozen.persist_results = previous.with_execution_metadata(original_persist, metadata)
            print("Effective request pacing is 98 RPM; all existing checkpoints are reused. "
                  "Original identity and legacy CLI defaults remain unchanged.", flush=True)
            frozen.main(["--output-dir", str(output), "--resume", "--analyze"])
            state("finished")
        except BaseException as exc:
            state("failed", error_type=type(exc).__name__)
            raise
        finally:
            frozen.make_pacer, frozen.persist_results = original_make_pacer, original_persist


if __name__ == "__main__":
    main()
