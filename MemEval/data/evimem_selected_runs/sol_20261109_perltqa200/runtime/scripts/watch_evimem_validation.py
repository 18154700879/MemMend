#!/usr/bin/env python3
"""Watch a frozen campaign and recover one numeric-reference failure per job.

The watcher never changes experiment sources or issues model requests itself.
Only the existing credential wrapper may invoke the validated repair adapter.
Repair attempts are recorded before starting a subprocess, including across
watcher restarts, so an interrupted attempt cannot silently be repeated.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLL_SECONDS = 30
STARTUP_GRACE_SECONDS = 120
DATASETS = {"longmemeval_candidate", "locomo_development"}


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def read_object(path):
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def lock_available(path):
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(lock, fcntl.LOCK_UN)
        return True


def failure_identity(campaign):
    job = campaign.get("active_job")
    active = campaign.get("jobs", {}).get(job, {})
    return {
        "pid": campaign.get("pid"),
        "started_at": campaign.get("started_at"),
        "finished_at": campaign.get("finished_at"),
        "active_job": job,
        "stage": active.get("stage"),
        "attempt": active.get("attempt"),
        "child_pid": active.get("child_pid"),
    }


def run_wrapper(directory, action, log_path, dataset=None):
    command = [
        sys.executable,
        str(ROOT / "scripts/evimem_gateway_runtime.py"),
        "campaign",
        "--",
        action,
        "--directory",
        str(directory),
    ]
    if dataset is not None:
        command += ["--dataset", dataset]
    with log_path.open("a") as log:
        return subprocess.run(
            command,
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode


def watch(directory):
    directory = directory.resolve()
    if not directory.is_dir():
        raise ValueError("Campaign directory does not exist")
    with (directory / ".watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = read_object(directory / "campaign.json")
        jobs = {job["name"] for job in config["jobs"]}
        if not jobs or jobs - DATASETS:
            raise ValueError("Campaign contains an unsupported dataset")
        path = directory / "watch_status.json"
        previous = read_object(path) if path.exists() else {}
        repairs = previous.get("repairs", {})
        if not isinstance(repairs, dict) or set(repairs) - jobs:
            raise ValueError("Invalid previous repair ledger")
        state = {
            "schema_version": 1,
            "pid": os.getpid(),
            "started_at": now(),
            "directory": str(directory),
            "poll_seconds": POLL_SECONDS,
            "repairs": repairs,
        }

        def update(status, **fields):
            state.update(status=status, updated_at=now(), **fields)
            save(path, state)

        def fail(reason, **fields):
            update("unhandled_failure", reason=reason, finished_at=now(), **fields)
            print(json.dumps({"status": state["status"], "reason": reason}), flush=True)
            return 1

        update("watching")
        waiting_since = None
        try:
            while True:
                campaign = read_object(directory / "status.json")
                status = campaign.get("status")
                job = campaign.get("active_job")
                active = campaign.get("jobs", {}).get(job, {})
                update(
                    "watching",
                    observed_campaign_status=status,
                    observed_job=job,
                    observed_stage=active.get("stage"),
                    observed_progress=active.get("progress", {}),
                )
                if status == "complete":
                    update("complete", finished_at=now())
                    print(json.dumps({"status": "complete"}), flush=True)
                    return 0
                if status == "running":
                    # The supervisor can be starting just after a successful
                    # resume. A persistently free lock means its status is stale.
                    if lock_available(directory / ".supervisor.lock"):
                        if waiting_since is None:
                            waiting_since = time.monotonic()
                        elif time.monotonic() - waiting_since >= STARTUP_GRACE_SECONDS:
                            return fail("running_status_without_supervisor")
                    else:
                        waiting_since = None
                    time.sleep(POLL_SECONDS)
                    continue
                if status != "failed" or job not in jobs or active.get("stage") != "score":
                    return fail("campaign_failure_not_eligible_for_numeric_repair")

                failure = failure_identity(campaign)
                if job in repairs:
                    record = repairs[job]
                    # resume() returns before the new supervisor necessarily
                    # replaces the old failed status file. Wait for that one
                    # transition without authorizing another repair attempt.
                    if (
                        record.get("status") == "resume_requested"
                        and record.get("failure") == failure
                    ):
                        requested = datetime.fromisoformat(record["resume_requested_at"])
                        elapsed = (datetime.now(timezone.utc) - requested).total_seconds()
                        if elapsed < STARTUP_GRACE_SECONDS:
                            time.sleep(POLL_SECONDS)
                            continue
                        return fail("resume_did_not_replace_failed_status")
                    return fail("numeric_repair_cycle_already_attempted")
                # A failed status is written just before the supervisor releases
                # its lock. Never start repair while it still owns the campaign.
                if not lock_available(directory / ".supervisor.lock"):
                    time.sleep(POLL_SECONDS)
                    continue
                fresh = read_object(directory / "status.json")
                if fresh.get("status") != "failed" or failure_identity(fresh) != failure:
                    continue

                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                repair_log = directory / f"watch_{job}_repair_{stamp}.log"
                resume_log = directory / f"watch_{job}_resume_{stamp}.log"
                record = {
                    "status": "repair_started",
                    "attempted_at": now(),
                    "failure": failure,
                    "repair_log": str(repair_log),
                    "resume_log": str(resume_log),
                }
                repairs[job] = record
                update("repairing")
                code = run_wrapper(
                    directory, "repair-numeric-references", repair_log, dataset=job
                )
                record.update(repair_returncode=code, repair_finished_at=now())
                if code:
                    record["status"] = "repair_failed"
                    return fail("numeric_reference_repair_failed")
                record["status"] = "resume_started"
                update("resuming")
                code = run_wrapper(directory, "resume", resume_log)
                record.update(resume_returncode=code)
                if code:
                    record["status"] = "resume_failed"
                    return fail("campaign_resume_failed")
                record.update(status="resume_requested", resume_requested_at=now())
                update("watching")
                waiting_since = None
                time.sleep(POLL_SECONDS)
        except Exception as exc:
            # Exceptions can include gateway output. Only structural metadata
            # belongs in watcher status; subprocess output stays in its own log.
            return fail("watcher_exception", error_type=type(exc).__name__)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        return watch(args.directory)
    except BlockingIOError:
        print(json.dumps({"status": "already_watching"}), flush=True)
        return 2
    except Exception as exc:
        print(
            json.dumps({"status": "watcher_start_failed", "error_type": type(exc).__name__}),
            flush=True,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
