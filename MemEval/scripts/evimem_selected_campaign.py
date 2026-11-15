#!/usr/bin/env python3
"""Freeze and supervise a registered revision study on a declared data bundle."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import evimem_validation_campaign as campaign

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = ROOT / "experiments/evimem_selected_revision_sol_v1.json"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def prepare(args):
    from run_evimem_validation import load_inputs, make_identity, select_cases

    directory, data, protocol = (
        args.directory.resolve(),
        args.data.resolve(),
        args.protocol.resolve(),
    )
    if args.workers < 1 or not math.isfinite(args.rpm) or args.rpm <= 0:
        raise ValueError("Workers and RPM must be positive")
    data_manifest, config, rows = load_inputs(data, protocol)
    if config.get("study") not in {
        "selected_revision_confirmation_v1", "coverage_revision_ablation_v1",
        "direct_revision_ablation_v1", "source_edit_factorial_v1",
    }:
        raise ValueError("This campaign requires a registered revision study")
    limit = args.limit
    if args.kind == "smoke" and limit is None:
        limit = 2
    validation_args = argparse.Namespace(budgets=[3], arms=None, limit=limit)
    make_identity(data_manifest, config, select_cases(rows, limit), validation_args)
    if sha(data / "targets.jsonl") != data_manifest["targets_sha256"]:
        raise ValueError("Target bundle changed")
    provenance = (config.get("source_edit_factorial")
                  or config.get("coverage_revision") or config.get("direct_ablation")
                  or config["selected_revision"])
    record_key = "design_record" if "design_record" in provenance else "selection_record"
    selection = ROOT / provenance[record_key]
    if sha(selection) != provenance[record_key + "_sha256"]:
        raise ValueError("Revision study provenance changed")
    directory.mkdir(parents=True, exist_ok=False)
    runtime = directory / "runtime"
    campaign.snapshot(runtime, protocol)
    provenance_copy = directory / "study_provenance.json"
    shutil.copyfile(selection, provenance_copy)
    job = {
        "name": "evaluation",
        "data": str(data),
        "output": str(directory / "evaluation"),
        "budgets": [3],
        "workers": args.workers,
        "rpm": args.rpm,
    }
    if limit is not None:
        job["limit"] = limit
    settings = {
        "kind": args.kind,
        "created_at": campaign.now(),
        "runtime": str(runtime),
        "python": sys.executable,
        "jobs": [job],
        "max_attempts": 3,
        "minimum_free_bytes": 1024**3,
        "bootstrap_draws": 2000 if args.kind == "smoke" else 50000,
        "scheduling": "Generation, independent scoring, paired analysis; one stage at a time",
        "source_hashes": {
            str(data / name): sha(data / name)
            for name in ("manifest.json", "inputs.jsonl", "targets.jsonl")
        },
        "protocol_sha256": sha(protocol),
        "selection_sha256": sha(selection),
        "provenance_path": str(provenance_copy),
        "study": config["study"],
    }
    campaign.save(directory / "campaign.json", settings)
    campaign.save(directory / "status.json", {"status": "prepared", "updated_at": campaign.now()})
    command = [
        sys.executable,
        str(runtime / "scripts/run_evimem_validation.py"),
        "plan",
        "--data",
        str(data),
        "--protocol",
        str(runtime / "protocol.json"),
        "--output",
        str(directory / "plan.json"),
        "--budgets",
        "3",
    ]
    if limit is not None:
        command += ["--limit", str(limit)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise ValueError("Frozen runtime did not pass offline planning")
    plan = read(directory / "plan.json")
    print(
        json.dumps(
            {
                "status": "prepared",
                "directory": str(directory),
                "questions": plan["questions"],
                "arms": plan["arms"],
                "freshness": plan["freshness"],
            }
        ),
        flush=True,
    )
    return 0


def verify(directory):
    config = read(directory / "campaign.json")
    runtime = Path(config["runtime"])
    if sha(runtime / "protocol.json") != config["protocol_sha256"]:
        raise ValueError("Frozen protocol changed")
    if (config.get("provenance_path")
            and sha(config["provenance_path"]) != config["selection_sha256"]):
        raise ValueError("Frozen study provenance changed")
    for name, expected in read(runtime / "source_hashes.json").items():
        if sha(runtime / name) != expected:
            raise ValueError("Frozen runtime changed")
    for name, expected in config["source_hashes"].items():
        if sha(name) != expected:
            raise ValueError("Data bundle changed")
    return config


def notify(directory, success):
    config = read(directory / "campaign.json")
    if config["kind"] == "smoke":
        return
    title = "EviMem 主实验与消融已完成" if success else "EviMem 实验需要检查"
    message = (
        "生成、评分和配对统计已完成，结果已保存在本地。"
        if success
        else "实验阶段重试后仍失败，已保存的请求与结果可以继续恢复。"
    )
    script = "on run argv\ndisplay notification (item 2 of argv) with title (item 1 of argv) "
    script += 'sound name "Glass"\nend run'
    try:
        result = subprocess.run(
            ["osascript", "-e", script, title, message],
            capture_output=True,
            timeout=20,
            check=False,
        )
        status = "notification_submitted" if result.returncode == 0 else "notification_failed"
    except (OSError, subprocess.TimeoutExpired):
        status = "notification_failed"
    campaign.save(
        directory / "notification.json",
        {
            "status": status,
            "completed": success,
            "updated_at": campaign.now(),
        },
    )


def supervise(args):
    directory = args.directory.resolve()
    verify(directory)
    code = campaign.supervise(args)
    if code == 0:
        verify(directory)
        report = read(directory / "evaluation/report.json")
        if report["status"] != "complete":
            raise ValueError("Finished campaign has no complete analysis")
    notify(directory, code == 0)
    return code


def launch(args):
    directory = args.directory.resolve()
    config = verify(directory)
    if read(directory / "status.json")["status"] == "complete":
        print(json.dumps({"status": "already_complete", "directory": str(directory)}))
        return 0
    with (directory / ".supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with (directory / "supervisor.log").open("a") as log:
        process = subprocess.Popen(
            [
                config["python"],
                str(Path(config["runtime"]) / "scripts/evimem_selected_campaign.py"),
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
    if shutil.which("caffeinate"):
        subprocess.Popen(
            ["caffeinate", "-i", "-w", str(process.pid)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    campaign.save(directory / "launch.json", {"pid": process.pid, "launched_at": campaign.now()})
    print(
        json.dumps({"status": "launched", "pid": process.pid, "directory": str(directory)}),
        flush=True,
    )
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "launch", "supervise"):
        sub = commands.add_parser(name)
        sub.add_argument("--directory", type=Path, required=True)
        if name == "prepare":
            sub.add_argument("--data", type=Path, required=True)
            sub.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
            sub.add_argument("--kind", choices=("smoke", "full"), default="full")
            sub.add_argument("--limit", type=int)
            sub.add_argument("--workers", type=int, default=12)
            sub.add_argument("--rpm", type=float, default=100)
    args = parser.parse_args(argv)
    return globals()[args.command](args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({"status": "error", "error_type": type(exc).__name__}), flush=True)
        raise SystemExit(1) from None
