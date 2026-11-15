#!/usr/bin/env python3
"""Durable local supervision of the authorized EviMem validation campaign.

Sources are snapshotted before launch. Credentials are inherited in memory from
evimem_gateway_runtime, never serialized. Retries use immutable checkpoints.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def snapshot(directory, protocol):
    directory.mkdir(parents=True, exist_ok=False)
    shutil.copytree(
        ROOT / "src",
        directory / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"),
    )
    (directory / "scripts").mkdir()
    for source in (ROOT / "scripts").glob("*.py"):
        shutil.copyfile(source, directory / "scripts" / source.name)
    shutil.copyfile(protocol, directory / "protocol.json")
    hashes = {
        str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(directory.rglob("*.py"))
    }
    save(directory / "source_hashes.json", hashes)


def launch(args):
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    runtime = directory / "runtime"
    snapshot(runtime, ROOT / "experiments/evimem_validation_sol_v1.json")
    common = {"budgets": [1, 3, 7], "workers": args.workers, "rpm": args.rpm}
    jobs = [
        {
            **common,
            "name": "longmemeval_candidate",
            "data": str(ROOT / "data/evimem_validation_20261105/longmemeval_sol_candidate"),
            "output": str(directory / "longmemeval_candidate"),
        },
        {
            **common,
            "name": "locomo_development",
            "data": str(ROOT / "data/evimem_validation_20261105/locomo_sol_development"),
            "output": str(directory / "locomo_development"),
        },
    ]
    if args.kind == "smoke":
        jobs[0].update(limit=1)
        jobs[1].update(limit=2)
    config = {
        "kind": args.kind,
        "created_at": now(),
        "runtime": str(runtime),
        "python": sys.executable,
        "jobs": jobs,
        "max_attempts": 3,
        "minimum_free_bytes": 1073741824,
        "bootstrap_draws": 2000 if args.kind == "smoke" else 50000,
        "scheduling": "LongMemEval first, then LoCoMo; one generation/scoring stage at a time",
    }
    save(directory / "campaign.json", config)
    with (directory / "supervisor.log").open("a") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                str(runtime / "scripts/evimem_validation_campaign.py"),
                "supervise",
                "--directory",
                str(directory),
            ],
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    save(directory / "launch.json", {"pid": process.pid, "launched_at": now()})
    if shutil.which("caffeinate"):
        subprocess.Popen(
            ["caffeinate", "-i", "-w", str(process.pid)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    print(
        json.dumps(
            {
                "status": "launched",
                "pid": process.pid,
                "directory": str(directory),
                "kind": args.kind,
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


def supervise(args):
    directory = args.directory.resolve()
    config = json.loads((directory / "campaign.json").read_text())
    runtime = Path(config["runtime"])
    status = {"status": "running", "pid": os.getpid(), "started_at": now(), "jobs": {}}
    env = os.environ.copy()
    env["PYTHONPATH"] = str(runtime / "src")
    env["PYTHONUNBUFFERED"] = "1"
    with (directory / ".supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for job in config["jobs"]:
            job_state = {"status": "running"}
            status["jobs"][job["name"]] = job_state
            for stage in ("run", "score", "analyze"):
                if stage == "analyze":
                    command = [
                        config["python"],
                        str(runtime / "scripts/analyze_evimem_validation.py"),
                        job["output"],
                        "--bootstrap-draws",
                        str(config["bootstrap_draws"]),
                    ]
                else:
                    command = [
                        config["python"],
                        str(runtime / "scripts/run_evimem_validation.py"),
                        stage,
                        "--data",
                        job["data"],
                        "--protocol",
                        str(runtime / "protocol.json"),
                        "--output",
                        job["output"],
                        "--workers",
                        str(job["workers"]),
                        "--rpm",
                        str(job["rpm"]),
                    ]
                    if stage == "run":
                        command += ["--budgets", *map(str, job["budgets"])]
                        if "limit" in job:
                            command += ["--limit", str(job["limit"])]
                succeeded = False
                for attempt in range(1, config["max_attempts"] + 1):
                    job_state.update(stage=stage, attempt=attempt, updated_at=now())
                    status["active_job"] = job["name"]
                    save(directory / "status.json", status)
                    print(
                        json.dumps(
                            {"job": job["name"], "stage": stage, "attempt": attempt, "time": now()}
                        ),
                        flush=True,
                    )
                    log_path = directory / f"{job['name']}.{stage}.log"
                    with log_path.open("a") as log:
                        process = subprocess.Popen(
                            command,
                            cwd=runtime,
                            env=env,
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            text=True,
                            bufsize=1,
                            start_new_session=True,
                        )
                        job_state["child_pid"] = process.pid
                        save(directory / "status.json", status)
                        terminated = False
                        for line in process.stdout:
                            log.write(line)
                            log.flush()
                            try:
                                progress = json.loads(line)
                            except (ValueError, TypeError):
                                continue
                            if isinstance(progress, dict):
                                job_state.update(progress=progress, updated_at=now())
                                save(directory / "status.json", status)
                                failed = progress.get("failed_cases", 0)
                                done = progress.get("completed_cases", 0)
                                disk_low = shutil.disk_usage(directory).free < config.get(
                                    "minimum_free_bytes", 1073741824
                                )
                                too_many_errors = failed >= 20 and failed > done / 2
                                if not terminated and (disk_low or too_many_errors):
                                    try:
                                        os.killpg(process.pid, signal.SIGTERM)
                                    except ProcessLookupError:
                                        pass
                                    terminated = True
                                    job_state["circuit_breaker"] = (
                                        "insufficient_disk_space"
                                        if disk_low
                                        else "persistent_generation_failures"
                                    )
                        returncode = process.wait()
                    job_state["returncode"] = returncode
                    if job_state.get("circuit_breaker") == "insufficient_disk_space":
                        break
                    if returncode == 0:
                        succeeded = True
                        break
                    if attempt < config["max_attempts"]:
                        time.sleep(60)
                if not succeeded:
                    job_state.update(status="failed", updated_at=now())
                    status.update(status="failed", finished_at=now())
                    save(directory / "status.json", status)
                    return 1
            job_state.update(status="complete", updated_at=now())
            save(directory / "status.json", status)
        status.update(status="complete", finished_at=now())
        save(directory / "status.json", status)
    return 0


def set_rpm(args):
    """Restart the same frozen campaign with new operational pacing only."""
    if not math.isfinite(args.rpm) or args.rpm <= 0:
        raise ValueError("RPM must be finite and positive")
    directory = args.directory.resolve()
    config_path = directory / "campaign.json"
    config = json.loads(config_path.read_text())
    state = json.loads((directory / "status.json").read_text())
    if state.get("status") != "running":
        raise ValueError("This operation requires a running campaign")
    runtime = Path(config["runtime"])
    active = state["jobs"][state["active_job"]]
    stage = active["stage"]
    child_script = (
        "analyze_evimem_validation.py" if stage == "analyze" else "run_evimem_validation.py"
    )
    processes = [
        (state["pid"], runtime / "scripts/evimem_validation_campaign.py"),
        (active["child_pid"], runtime / "scripts" / child_script),
    ]
    for pid, script in processes:
        command = subprocess.run(
            ["ps", "-p", str(pid), "-o", "command="],
            capture_output=True,
            text=True,
            check=False,
        )
        if command.returncode or str(script) not in command.stdout:
            raise RuntimeError("Process identity changed; no restart was attempted")
    fresh = json.loads((directory / "status.json").read_text())
    if (
        fresh["pid"] != state["pid"]
        or fresh["active_job"] != state["active_job"]
        or fresh["jobs"][fresh["active_job"]]["child_pid"] != active["child_pid"]
    ):
        raise RuntimeError("Campaign stage changed; no restart was attempted")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    save(directory / f"campaign_before_rpm_{stamp}.json", config)
    save(directory / f"status_before_rpm_{stamp}.json", fresh)
    event_path = directory / f"rpm_change_{stamp}.json"
    event = {
        "requested_at": now(),
        "requested_rpm": args.rpm,
        "old_rpm": {job["name"]: job["rpm"] for job in config["jobs"]},
        "old_supervisor_pid": state["pid"],
        "old_child_pid": active["child_pid"],
        "active_job": state["active_job"],
        "stage": stage,
        "frozen_code_unchanged": True,
        "request_accounting_note": (
            "Successfully checkpointed requests are reused. Requests in flight at termination "
            "may be billed without a completed local trace; their count is unknown, bounded "
            "by the active worker count. Recorded physical usage is not an exhaustive invoice."
        ),
        "maximum_in_flight_requests": next(
            job["workers"] for job in config["jobs"] if job["name"] == state["active_job"]
        ),
        "status": "restarting",
    }
    save(event_path, event)
    # Stop the supervisor first so it cannot spawn a replacement at the old RPM.
    for pid, _ in processes:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 10
    for pid, _ in processes:
        while True:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("Previous process has not exited; restart deferred")
            time.sleep(0.1)
    for job in config["jobs"]:
        job["rpm"] = args.rpm
    save(config_path, config)
    with (directory / "supervisor.log").open("a") as log:
        process = subprocess.Popen(
            [
                config["python"],
                str(runtime / "scripts/evimem_validation_campaign.py"),
                "supervise",
                "--directory",
                str(directory),
            ],
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    save(directory / "launch.json", {"pid": process.pid, "launched_at": now()})
    event.update(status="relaunched", new_supervisor_pid=process.pid, relaunched_at=now())
    save(event_path, event)
    if shutil.which("caffeinate"):
        subprocess.Popen(
            ["caffeinate", "-i", "-w", str(process.pid)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    print(
        json.dumps(
            {"status": "relaunched", "rpm": args.rpm, "pid": process.pid, "event": str(event_path)},
            indent=2,
        ),
        flush=True,
    )
    return 0


def resume(args):
    directory = args.directory.resolve()
    config = json.loads((directory / "campaign.json").read_text())
    with (directory / ".supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    previous = json.loads((directory / "status.json").read_text())
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    save(directory / f"status_before_resume_{stamp}.json", previous)
    with (directory / "supervisor.log").open("a") as log:
        process = subprocess.Popen(
            [
                config["python"],
                str(Path(config["runtime"]) / "scripts/evimem_validation_campaign.py"),
                "supervise",
                "--directory",
                str(directory),
            ],
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    save(directory / "launch.json", {"pid": process.pid, "launched_at": now()})
    if shutil.which("caffeinate"):
        subprocess.Popen(
            ["caffeinate", "-i", "-w", str(process.pid)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    print(json.dumps({"status": "resumed", "pid": process.pid}, indent=2), flush=True)
    return 0


def repair_numeric(args):
    from repair_evimem_numeric_references import repair

    return repair(args)


def launch_watch(args):
    directory = args.directory.resolve()
    with (directory / "numeric_repair_watch.log").open("a") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                str(ROOT / "scripts/watch_evimem_validation.py"),
                "--directory",
                str(directory),
            ],
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    if shutil.which("caffeinate"):
        subprocess.Popen(
            ["caffeinate", "-i", "-w", str(process.pid)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    print(json.dumps({"status": "watch_started", "pid": process.pid}), flush=True)
    return 0


def launch_notifier(args):
    directory = args.directory.resolve()
    # The notifier is local-only and has no reason to inherit API credentials.
    environment = {
        key: value
        for key, value in os.environ.items()
        if not any(part in key.upper() for part in ("API_KEY", "TOKEN", "SECRET", "PASSWORD"))
    }
    with (directory / "completion_notification.log").open("a") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                str(ROOT / "scripts/notify_evimem_completion.py"),
                "--directory",
                str(directory),
            ],
            cwd=ROOT,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(
        json.dumps(
            {
                "status": "notification_monitor_started",
                "pid": process.pid,
                "channel": "macOS system notification",
            }
        ),
        flush=True,
    )
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    start = sub.add_parser("launch")
    start.add_argument("--directory", type=Path, required=True)
    start.add_argument("--kind", choices=("smoke", "full"), required=True)
    start.add_argument("--workers", type=int, default=12)
    start.add_argument("--rpm", type=float, default=60)
    supervise_parser = sub.add_parser("supervise")
    supervise_parser.add_argument("--directory", type=Path, required=True)
    pacing = sub.add_parser("set-rpm")
    pacing.add_argument("--directory", type=Path, required=True)
    pacing.add_argument("--rpm", type=float, required=True)
    restart = sub.add_parser("resume")
    restart.add_argument("--directory", type=Path, required=True)
    numeric = sub.add_parser("repair-numeric-references")
    numeric.add_argument("--directory", type=Path, required=True)
    numeric.add_argument("--dry-run", action="store_true")
    numeric.add_argument(
        "--dataset",
        default="longmemeval_candidate",
        choices=("longmemeval_candidate", "locomo_development"),
    )
    watch = sub.add_parser("launch-watch")
    watch.add_argument("--directory", type=Path, required=True)
    notifier = sub.add_parser("launch-notifier")
    notifier.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args(argv)
    return {
        "launch": launch,
        "supervise": supervise,
        "set-rpm": set_rpm,
        "resume": resume,
        "repair-numeric-references": repair_numeric,
        "launch-watch": launch_watch,
        "launch-notifier": launch_notifier,
    }[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
